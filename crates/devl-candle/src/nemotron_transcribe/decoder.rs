//! Nemotron-H language model: prefill, single-token step, decoder state, and replay inputs.
//!
//! Structure (upstream `NemotronHModel`, Transformers 5.24.1, `docs/ARCHITECTURE.md` Section 8.3):
//! token embeddings, pre-norm residual blocks with one mixer each (Mamba-2, mixture of experts,
//! or causal grouped-query attention without positions), a final RMSNorm, and an untied head.
//!
//! Two Mamba-2 paths exist upstream and both are reproduced with their dtype order:
//!
//! - **Chunked scan** for a first forward or any forward of more than one token. `dt` is
//!   `softplus(dt + dt_bias)` in the model dtype, clamped below at `time_step_min`; the scan
//!   runs in F32 over chunks of `chunk_size` positions; the gated RMSNorm takes the F32 scan
//!   output and its weight product stays F32 until the cast before `out_proj`.
//! - **Recurrent step** for one token with an existing state, and for every position of
//!   [`NemotronDecoder::forward_steps`]. `dt` is not clamped; `dt * B`
//!   and `dt * B * x` are rounded to the model dtype; the F32 state is updated as
//!   `state * exp(dt A) + dBx`, rounded to the model dtype for the `C` contraction; the `D`
//!   skip term and the gated-norm weight product are in the model dtype.
//!
//! The Mamba-2 `A_log`, `D`, and `dt_bias` parameters are stored as F32 but upstream loads them
//! in the model dtype (BF16), and that rounding is reproduced. The router runs in F32.
//! Activations of BF16 tensors (SiLU, softplus, squared ReLU) are evaluated in F32 and rounded
//! once, as PyTorch does. Attention scores are F32 and probabilities are rounded to the model
//! dtype before the value product, close to the fused SDPA kernels upstream selected. No claim of
//! bit equality with the upstream CUDA kernels is made; Section 8.13 records measured differences.
//!
//! Stepped path: a single-token forward and [`NemotronDecoder::forward_steps`] share one
//! implementation. Every matrix product with weights (projections, router, routed and shared
//! experts, head) runs in tiles of exactly [`ROW_TILE`] rows, because GEMM kernels select their
//! reduction order from the row count; the Mamba-2 recurrence and the attention scores run
//! position by position. A row's result therefore does not depend on how many positions are fed
//! together or on their contents, and `forward_steps` over `n` positions equals `n`
//! single-token forwards bit for bit (Section 8.14). The chunked path (prompt prefill) keeps
//! upstream's whole-sequence products.
//!
//! State: every Mamba-2 block keeps the last `conv_kernel` pre-convolution `xBC` rows and the F32
//! recurrent state; attention blocks keep keys and values. Candle tensors are immutable, so a
//! [`DecoderState`] clone is a snapshot. Each forward also returns the per-position replay inputs
//! ([`StepInputs`]: the pre-convolution `xBC` row and the raw `dt` row of every Mamba-2 block).
//! [`NemotronDecoder::advance_mamba`] reapplies them with the recurrent step, which is the same
//! code the stepped path runs, so a replayed state equals a stepped state bit for bit when the
//! rows come from the stepped path.

use candle_core::{D, DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module};

use super::NemotronError;
use super::config::{NemotronTextConfig, TextBlockKind};
use super::weights::WeightSource;

/// Checkpoint prefix of the language model.
pub const LLM_PREFIX: &str = "llm";

fn f32_act(
    x: &Tensor,
    f: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
) -> candle_core::Result<Tensor> {
    f(&x.to_dtype(DType::F32)?)?.to_dtype(x.dtype())
}

fn softplus_f32(x: &Tensor) -> candle_core::Result<Tensor> {
    // PyTorch softplus with beta 1 and threshold 20.
    let soft = (x.exp()? + 1.0)?.log()?;
    x.gt(20.0)?.where_cond(x, &soft)
}

fn relu_squared_f32(x: &Tensor) -> candle_core::Result<Tensor> {
    x.relu()?.sqr()
}

/// RMSNorm in F32 with the weight product in F32, cast back to the input dtype.
fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> candle_core::Result<Tensor> {
    let x32 = x.to_dtype(DType::F32)?;
    let ms = x32.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = x32.broadcast_mul(&(ms + eps)?.sqrt()?.recip()?)?;
    normed
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .to_dtype(x.dtype())
}

/// Rows per matrix product on the stepped path (see [`NemotronDecoder::forward_steps`]).
///
/// GEMM kernels choose their tiling and reduction order from the problem shape, so the bits of
/// one output row depend on how many rows are multiplied together (Section 8.14). Feeding every
/// product on the stepped path in tiles of exactly this many rows (the last tile zero-padded)
/// makes each row's result independent of the other rows and of the number of positions fed.
pub const ROW_TILE: usize = 16;

/// Apply the row-wise product `f` to `x` (`[rows, ...]`) in zero-padded tiles of [`ROW_TILE`]
/// rows and concatenate the results.
fn row_tiles(
    x: &Tensor,
    f: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
) -> candle_core::Result<Tensor> {
    let rows = x.dim(0)?;
    let mut outs = Vec::with_capacity(rows.div_ceil(ROW_TILE));
    let mut start = 0;
    while start < rows {
        let n = ROW_TILE.min(rows - start);
        let tile = if n == ROW_TILE {
            x.narrow(0, start, n)?
        } else {
            let mut pad = x.dims().to_vec();
            pad[0] = ROW_TILE - n;
            Tensor::cat(
                &[
                    &x.narrow(0, start, n)?,
                    &Tensor::zeros(pad, x.dtype(), x.device())?,
                ],
                0,
            )?
        };
        outs.push(f(&tile)?.narrow(0, 0, n)?);
        start += n;
    }
    Tensor::cat(&outs, 0)
}

/// A row-wise product, tiled with [`row_tiles`] on the stepped path and applied to all rows at
/// once on the chunked path.
fn rows_maybe_tiled(
    tiled: bool,
    x: &Tensor,
    f: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
) -> candle_core::Result<Tensor> {
    if tiled { row_tiles(x, f) } else { f(x) }
}

/// Recurrent and convolution state of one Mamba-2 block.
#[derive(Debug, Clone)]
pub struct MambaState {
    /// Last `conv_kernel` pre-convolution `xBC` rows, `[conv_kernel, conv_dim]`, model dtype.
    pub conv: Tensor,
    /// Recurrent state `[heads, head_dim, state_size]`, F32.
    pub ssm: Tensor,
}

/// State of one block.
#[derive(Debug, Clone)]
pub enum LayerState {
    /// Mamba-2 block.
    Mamba(MambaState),
    /// Attention block with keys and values `[kv_heads, len, head_dim]`, or nothing yet.
    Attention(Option<(Tensor, Tensor)>),
    /// Experts block (stateless).
    Moe,
}

/// Decoder state after `len` positions: a snapshot when cloned.
#[derive(Debug, Clone)]
pub struct DecoderState {
    layers: Vec<LayerState>,
    len: usize,
}

impl DecoderState {
    /// Positions processed so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no position has been processed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Per-block states.
    pub fn layers(&self) -> &[LayerState] {
        &self.layers
    }

    /// Mamba-2 states in block order (the replay checkpoint type).
    pub fn mamba_states(&self) -> Vec<MambaState> {
        self.layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Mamba(s) => Some(s.clone()),
                _ => None,
            })
            .collect()
    }

    /// Replace the Mamba-2 states and truncate attention keys and values to `len` positions.
    ///
    /// This is the restoration step of replay rollback: `mamba` must be the states after
    /// exactly `len` positions (for example from [`NemotronDecoder::advance_mamba`]), and
    /// `len` may not exceed the current length. On error the state is unchanged.
    pub fn restore(&mut self, mamba: Vec<MambaState>, len: usize) -> Result<(), NemotronError> {
        if len > self.len {
            return Err(NemotronError::InvalidState(format!(
                "cannot restore to {len} positions from {}",
                self.len
            )));
        }
        let expected = self
            .layers
            .iter()
            .filter(|l| matches!(l, LayerState::Mamba(_)))
            .count();
        if mamba.len() != expected {
            return Err(NemotronError::InvalidState(format!(
                "{} Mamba states for {expected} Mamba blocks",
                mamba.len()
            )));
        }
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut mamba = mamba.into_iter();
        for layer in &self.layers {
            layers.push(match layer {
                LayerState::Mamba(old) => {
                    let new = mamba
                        .next()
                        .ok_or_else(|| NemotronError::InvalidState("missing Mamba state".into()))?;
                    let compatible = |new: &Tensor, old: &Tensor| {
                        new.dims() == old.dims()
                            && new.dtype() == old.dtype()
                            && new.device().same_device(old.device())
                    };
                    if !compatible(&new.conv, &old.conv) || !compatible(&new.ssm, &old.ssm) {
                        return Err(NemotronError::InvalidState(
                            "Mamba state shapes, dtypes, or devices differ".into(),
                        ));
                    }
                    LayerState::Mamba(new)
                }
                LayerState::Attention(None) => LayerState::Attention(None),
                LayerState::Attention(Some((k, v))) => {
                    if len == 0 {
                        LayerState::Attention(None)
                    } else {
                        LayerState::Attention(Some((k.narrow(1, 0, len)?, v.narrow(1, 0, len)?)))
                    }
                }
                LayerState::Moe => LayerState::Moe,
            });
        }
        self.layers = layers;
        self.len = len;
        Ok(())
    }
}

/// Replay inputs of one Mamba-2 block at one position.
#[derive(Debug, Clone)]
pub struct MambaInputs {
    /// Pre-convolution `xBC` row `[1, conv_dim]`, model dtype.
    pub xbc: Tensor,
    /// Raw `dt` row before the bias `[1, heads]`, model dtype.
    pub dt: Tensor,
}

/// Replay inputs of all Mamba-2 blocks at one position, in block order.
#[derive(Debug, Clone)]
pub struct StepInputs(pub Vec<MambaInputs>);

/// Output of [`NemotronDecoder::forward`].
#[derive(Debug, Clone)]
pub struct ForwardOutput {
    /// Output of the last block (before the final norm), `[len, hidden]`, model dtype.
    pub hidden: Tensor,
    /// Replay inputs of each fed position.
    pub inputs: Vec<StepInputs>,
}

struct Mamba {
    in_proj: Linear,
    conv_weight: Tensor,
    conv_bias: Tensor,
    dt_bias: Tensor,
    a: Tensor,
    d: Tensor,
    norm_weight: Tensor,
    out_proj: Linear,
}

struct Moe {
    router: Tensor,
    correction_bias: Vec<f32>,
    up: Tensor,
    down: Tensor,
    shared_up: Linear,
    shared_down: Linear,
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

enum Mixer {
    Mamba(Mamba),
    Moe(Moe),
    Attention(Attention),
}

struct Block {
    norm: Tensor,
    mixer: Mixer,
}

/// Nemotron-H language model on one device in one model dtype.
pub struct NemotronDecoder {
    cfg: NemotronTextConfig,
    dtype: DType,
    device: Device,
    embed: Tensor,
    blocks: Vec<Block>,
    norm_f: Tensor,
    lm_head: Linear,
}

impl NemotronDecoder {
    /// Load the language model from NeMo checkpoint names in model dtype `dtype` (BF16 for the
    /// pinned checkpoint). Router weights and biases are kept in F32.
    pub fn load(
        cfg: &NemotronTextConfig,
        w: &dyn WeightSource,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, NemotronError> {
        cfg.validate()?;
        let h = cfg.hidden_size;
        let p = format!("{LLM_PREFIX}.model");
        let lin = |name: &str, out_dim: usize, in_dim: usize| -> Result<Linear, NemotronError> {
            Ok(Linear::new(
                w.tensor(name, &[out_dim, in_dim], dtype, device)?,
                None,
            ))
        };
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for (i, kind) in cfg.blocks.iter().enumerate() {
            let b = format!("{p}.layers.{i}");
            let m = format!("{b}.mixer");
            let mixer = match kind {
                TextBlockKind::Mamba => {
                    let heads = cfg.mamba_num_heads;
                    let conv = cfg.conv_dim();
                    // Stored F32, loaded upstream in the model dtype.
                    let param = |name: &str| -> Result<Tensor, NemotronError> {
                        w.tensor(
                            &format!("{m}._fp32_params.{name}"),
                            &[heads],
                            DType::F32,
                            device,
                        )?
                        .to_dtype(dtype)
                        .map_err(Into::into)
                    };
                    let a_log = param("A_log")?;
                    Mixer::Mamba(Mamba {
                        in_proj: lin(&format!("{m}.in_proj.weight"), cfg.in_proj_dim(), h)?,
                        conv_weight: w
                            .tensor(
                                &format!("{m}.conv1d.weight"),
                                &[conv, 1, cfg.conv_kernel],
                                dtype,
                                device,
                            )?
                            .reshape((conv, cfg.conv_kernel))?
                            .t()?
                            .to_dtype(DType::F32)?
                            .contiguous()?,
                        conv_bias: w
                            .tensor(&format!("{m}.conv1d.bias"), &[conv], dtype, device)?
                            .to_dtype(DType::F32)?,
                        dt_bias: param("dt_bias")?,
                        a: a_log.to_dtype(DType::F32)?.exp()?.neg()?,
                        d: param("D")?,
                        norm_weight: w.tensor(
                            &format!("{m}.norm.weight"),
                            &[cfg.mamba_inner()],
                            dtype,
                            device,
                        )?,
                        out_proj: lin(&format!("{m}.out_proj.weight"), h, cfg.mamba_inner())?,
                    })
                }
                TextBlockKind::Moe => {
                    let (e, inter) = (cfg.n_routed_experts, cfg.moe_intermediate_size);
                    let correction_bias = w
                        .tensor(
                            &format!("{m}.gate.e_score_correction_bias"),
                            &[e],
                            DType::F32,
                            &Device::Cpu,
                        )?
                        .to_vec1::<f32>()?;
                    Mixer::Moe(Moe {
                        router: w.tensor(
                            &format!("{m}.gate.weight"),
                            &[e, h],
                            DType::F32,
                            device,
                        )?,
                        correction_bias,
                        // Stored `(experts, in, out)`: used directly as `x @ W`.
                        up: w.tensor(
                            &format!("{m}.experts.gate_and_up_projs"),
                            &[e, h, inter],
                            dtype,
                            device,
                        )?,
                        down: w.tensor(
                            &format!("{m}.experts.down_projs"),
                            &[e, inter, h],
                            dtype,
                            device,
                        )?,
                        shared_up: lin(
                            &format!("{m}.shared_experts.up_proj.weight"),
                            cfg.shared_intermediate_size,
                            h,
                        )?,
                        shared_down: lin(
                            &format!("{m}.shared_experts.down_proj.weight"),
                            h,
                            cfg.shared_intermediate_size,
                        )?,
                    })
                }
                TextBlockKind::Attention => {
                    let (nh, nkv, hd) = (
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    );
                    Mixer::Attention(Attention {
                        q: lin(&format!("{m}.q_proj.weight"), nh * hd, h)?,
                        k: lin(&format!("{m}.k_proj.weight"), nkv * hd, h)?,
                        v: lin(&format!("{m}.v_proj.weight"), nkv * hd, h)?,
                        o: lin(&format!("{m}.o_proj.weight"), h, nh * hd)?,
                    })
                }
            };
            blocks.push(Block {
                norm: w.tensor(&format!("{b}.norm.weight"), &[h], dtype, device)?,
                mixer,
            });
        }
        Ok(Self {
            embed: w.tensor(
                &format!("{p}.embed_tokens.weight"),
                &[cfg.vocab_size, h],
                dtype,
                device,
            )?,
            norm_f: w.tensor(&format!("{p}.norm.weight"), &[h], dtype, device)?,
            lm_head: lin(&format!("{LLM_PREFIX}.lm_head.weight"), cfg.vocab_size, h)?,
            blocks,
            cfg: cfg.clone(),
            dtype,
            device: device.clone(),
        })
    }

    /// Configuration in use.
    pub fn config(&self) -> &NemotronTextConfig {
        &self.cfg
    }

    /// Model dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Device of the weights.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Empty state: zero convolution history, zero recurrent state, no keys or values.
    pub fn new_state(&self) -> Result<DecoderState, NemotronError> {
        let c = &self.cfg;
        let layers = c
            .blocks
            .iter()
            .map(|kind| {
                Ok(match kind {
                    TextBlockKind::Mamba => LayerState::Mamba(MambaState {
                        conv: Tensor::zeros(
                            (c.conv_kernel, c.conv_dim()),
                            self.dtype,
                            &self.device,
                        )?,
                        ssm: Tensor::zeros(
                            (c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size),
                            DType::F32,
                            &self.device,
                        )?,
                    }),
                    TextBlockKind::Moe => LayerState::Moe,
                    TextBlockKind::Attention => LayerState::Attention(None),
                })
            })
            .collect::<Result<_, NemotronError>>()?;
        Ok(DecoderState { layers, len: 0 })
    }

    /// Token embeddings `[ids.len(), hidden]` in the model dtype.
    pub fn embed(&self, ids: &[u32]) -> Result<Tensor, NemotronError> {
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab_size) {
            return Err(NemotronError::InvalidInput(format!(
                "token id {bad} outside the vocabulary of {}",
                self.cfg.vocab_size
            )));
        }
        let idx = Tensor::from_slice(ids, ids.len(), &self.device)?;
        Ok(self.embed.index_select(&idx, 0)?)
    }

    /// Final norm and head on `[rows, hidden]` block output, giving `[rows, vocab]` logits in
    /// the model dtype. The head runs in [`ROW_TILE`]-row tiles, so a row's logits do not
    /// depend on how many rows are evaluated together.
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor, NemotronError> {
        Ok(row_tiles(&self.final_norm(hidden)?, |t| {
            self.lm_head.forward(t)
        })?)
    }

    /// Feed `embeds` (`[len, hidden]`) after the positions already in `state`.
    ///
    /// One token with an existing state takes the stepped path (as
    /// [`forward_steps`](Self::forward_steps)); anything else takes the chunked path, as
    /// upstream. `state` is replaced only on success.
    pub fn forward(
        &self,
        embeds: &Tensor,
        state: &mut DecoderState,
    ) -> Result<ForwardOutput, NemotronError> {
        let stepped = embeds.dim(0)? == 1 && state.len > 0;
        self.forward_inner(embeds, state, stepped, None)
    }

    /// Feed `embeds` (`[len, hidden]`) after the positions already in `state` (at least one)
    /// with the numerics of `len` consecutive single-token steps.
    ///
    /// The result equals `len` calls of [`forward`](Self::forward) with one row each, bit for
    /// bit (outputs, state, and replay inputs), and a row's output does not depend on the rows
    /// after it. Matrix products with weights (projections, router, experts) still run once
    /// over all rows, in [`ROW_TILE`]-row tiles; the Mamba-2 recurrence and the attention scores
    /// run position by position on the batched projections. `state` is replaced only on
    /// success.
    pub fn forward_steps(
        &self,
        embeds: &Tensor,
        state: &mut DecoderState,
    ) -> Result<ForwardOutput, NemotronError> {
        if state.len == 0 {
            return Err(NemotronError::InvalidState(
                "stepped forward needs a prefilled state".into(),
            ));
        }
        self.forward_inner(embeds, state, true, None)
    }

    /// [`forward`](Self::forward) that also returns the output of every block (`[len, hidden]`
    /// each, before the final norm), for layer-by-layer comparison with a reference.
    pub fn forward_traced(
        &self,
        embeds: &Tensor,
        state: &mut DecoderState,
    ) -> Result<(ForwardOutput, Vec<Tensor>), NemotronError> {
        let mut trace = Vec::with_capacity(self.blocks.len());
        let stepped = embeds.dim(0)? == 1 && state.len > 0;
        let out = self.forward_inner(embeds, state, stepped, Some(&mut trace))?;
        Ok((out, trace))
    }

    /// Run block `index` alone on `input` (`[len, hidden]`) from an empty state, as in a first
    /// prefill, and return its output (residual included). Used to compare single blocks with
    /// reference block inputs and outputs.
    pub fn forward_block(&self, index: usize, input: &Tensor) -> Result<Tensor, NemotronError> {
        let block = self.blocks.get(index).ok_or_else(|| {
            NemotronError::InvalidInput(format!("block {index} of {}", self.blocks.len()))
        })?;
        let (len, width) = input.dims2()?;
        if len == 0 || width != self.cfg.hidden_size {
            return Err(NemotronError::InvalidInput(format!(
                "block input {:?} must be [len > 0, {}]",
                input.dims(),
                self.cfg.hidden_size
            )));
        }
        let x = input.to_dtype(self.dtype)?;
        let h = rms_norm(&x, &block.norm, self.cfg.norm_eps)?;
        let empty = self.new_state()?;
        let out = match (&block.mixer, &empty.layers[index]) {
            (Mixer::Mamba(m), LayerState::Mamba(s)) => {
                self.mamba_chunked(m, s, &m.in_proj.forward(&h)?)?.0
            }
            (Mixer::Moe(m), _) => self.moe(m, &h, false)?,
            (Mixer::Attention(a), _) => self.attention(a, &h, None, 0)?.0,
            _ => return Err(NemotronError::InvalidState("block kind mismatch".into())),
        };
        Ok((x + out)?)
    }

    /// Final RMSNorm of `[rows, hidden]` block output, in the model dtype.
    pub fn final_norm(&self, hidden: &Tensor) -> Result<Tensor, NemotronError> {
        Ok(rms_norm(hidden, &self.norm_f, self.cfg.norm_eps)?)
    }

    fn forward_inner(
        &self,
        embeds: &Tensor,
        state: &mut DecoderState,
        stepped: bool,
        mut trace: Option<&mut Vec<Tensor>>,
    ) -> Result<ForwardOutput, NemotronError> {
        let (len, width) = embeds.dims2()?;
        if len == 0 || width != self.cfg.hidden_size {
            return Err(NemotronError::InvalidInput(format!(
                "embeddings {:?} must be [len > 0, {}]",
                embeds.dims(),
                self.cfg.hidden_size
            )));
        }
        if state.layers.len() != self.blocks.len() {
            return Err(NemotronError::InvalidState(
                "state does not belong to this decoder".into(),
            ));
        }
        let mut x = embeds.to_dtype(self.dtype)?;
        let mut layers = Vec::with_capacity(self.blocks.len());
        let mut per_layer_inputs = Vec::new();
        for (block, layer) in self.blocks.iter().zip(&state.layers) {
            let h = rms_norm(&x, &block.norm, self.cfg.norm_eps)?;
            let (out, new_layer) = match (&block.mixer, layer) {
                (Mixer::Mamba(m), LayerState::Mamba(s)) => {
                    let (projected, out, new) = if stepped {
                        let projected = row_tiles(&h, |t| m.in_proj.forward(t))?;
                        let (normed, new) = self.mamba_stepped(m, s, &projected)?;
                        let out = row_tiles(&normed, |t| m.out_proj.forward(t))?;
                        (projected, out, new)
                    } else {
                        let projected = m.in_proj.forward(&h)?;
                        let (out, new) = self.mamba_chunked(m, s, &projected)?;
                        (projected, out, new)
                    };
                    let c = &self.cfg;
                    // Keep only the replay columns, without retaining the gate
                    // projection or the padded storage of single-token tiles.
                    let recorded = projected
                        .narrow(1, c.mamba_inner(), c.conv_dim() + c.mamba_num_heads)?
                        .force_contiguous()?;
                    per_layer_inputs.push((
                        recorded.narrow(1, 0, c.conv_dim())?,
                        recorded.narrow(1, c.conv_dim(), c.mamba_num_heads)?,
                    ));
                    (out, LayerState::Mamba(new))
                }
                (Mixer::Moe(m), LayerState::Moe) => (self.moe(m, &h, stepped)?, LayerState::Moe),
                (Mixer::Attention(a), LayerState::Attention(kv)) => {
                    let (out, kv) = if stepped {
                        self.attention_stepped(a, &h, kv.as_ref(), state.len)?
                    } else {
                        self.attention(a, &h, kv.as_ref(), state.len)?
                    };
                    (out, LayerState::Attention(Some(kv)))
                }
                _ => {
                    return Err(NemotronError::InvalidState(
                        "state layer kinds differ from the decoder".into(),
                    ));
                }
            };
            x = (x + out)?;
            if let Some(trace) = trace.as_deref_mut() {
                trace.push(x.clone());
            }
            layers.push(new_layer);
        }
        let inputs = (0..len)
            .map(|t| {
                per_layer_inputs
                    .iter()
                    .map(|(xbc, dt)| {
                        Ok(MambaInputs {
                            xbc: xbc.narrow(0, t, 1)?,
                            dt: dt.narrow(0, t, 1)?,
                        })
                    })
                    .collect::<candle_core::Result<Vec<_>>>()
                    .map(StepInputs)
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        state.layers = layers;
        state.len += len;
        Ok(ForwardOutput { hidden: x, inputs })
    }

    /// Feed token ids; returns the logits of the last position (`[vocab]`, model dtype).
    pub fn forward_ids(
        &self,
        ids: &[u32],
        state: &mut DecoderState,
    ) -> Result<(Tensor, Vec<StepInputs>), NemotronError> {
        let out = self.forward(&self.embed(ids)?, state)?;
        let last = out.hidden.narrow(0, out.hidden.dim(0)? - 1, 1)?;
        Ok((self.logits(&last)?.squeeze(0)?, out.inputs))
    }

    /// Reapply replay inputs to Mamba-2 states with the recurrent step, in position order.
    ///
    /// `states` are the states after some position `P` (for example [`DecoderState::mamba_states`]
    /// of a snapshot) and `inputs` the replay inputs of positions `P..P + inputs.len()`.
    pub fn advance_mamba(
        &self,
        states: &[MambaState],
        inputs: &[StepInputs],
    ) -> Result<Vec<MambaState>, NemotronError> {
        let mambas: Vec<&Mamba> = self
            .blocks
            .iter()
            .filter_map(|b| match &b.mixer {
                Mixer::Mamba(m) => Some(m),
                _ => None,
            })
            .collect();
        if states.len() != mambas.len() {
            return Err(NemotronError::InvalidState(format!(
                "{} Mamba states for {} Mamba blocks",
                states.len(),
                mambas.len()
            )));
        }
        for (pos, step) in inputs.iter().enumerate() {
            if step.0.len() != mambas.len() {
                return Err(NemotronError::InvalidState(format!(
                    "replay input {pos} has {} rows for {} Mamba blocks",
                    step.0.len(),
                    mambas.len()
                )));
            }
        }
        if inputs.is_empty() {
            return Ok(states.to_vec());
        }
        // Blocks are independent given their inputs; each replays all positions at once with the
        // recurrence the stepped path runs.
        let mut current = Vec::with_capacity(states.len());
        for (i, (m, s)) in mambas.iter().zip(states).enumerate() {
            let xbc: Vec<&Tensor> = inputs.iter().map(|step| &step.0[i].xbc).collect();
            let dt: Vec<&Tensor> = inputs.iter().map(|step| &step.0[i].dt).collect();
            let xbc = Tensor::cat(&xbc, 0)?;
            let dt = Tensor::cat(&dt, 0)?;
            current.push(self.mamba_recurrence(m, s, &xbc, &dt, false)?.0);
        }
        Ok(current)
    }

    /// Depthwise causal convolution over `history ++ xbc` with SiLU, returning the outputs of
    /// the `xbc` rows and the new history (last `conv_kernel` rows).
    fn conv(
        &self,
        m: &Mamba,
        history: &Tensor,
        xbc: &Tensor,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let k = self.cfg.conv_kernel;
        let len = xbc.dim(0)?;
        let full = Tensor::cat(&[history, xbc], 0)?;
        let full32 = full.to_dtype(DType::F32)?;
        // Output row t (full row k + t) sees full rows t + 1 ..= t + k, oldest first.
        let mut acc = full32
            .narrow(0, 1, len)?
            .broadcast_mul(&m.conv_weight.narrow(0, 0, 1)?)?;
        for j in 1..k {
            let window = full32.narrow(0, 1 + j, len)?;
            acc = (acc + window.broadcast_mul(&m.conv_weight.narrow(0, j, 1)?)?)?;
        }
        let acc = acc.broadcast_add(&m.conv_bias)?;
        let out = f32_act(&acc.to_dtype(self.dtype)?, |v| v.silu())?;
        let total = full.dim(0)?;
        Ok((out, full.narrow(0, total - k, k)?))
    }

    /// Recurrent update of one Mamba-2 block over `len` positions (`xbc` `[len, conv_dim]`,
    /// `dt_raw` `[len, heads]`). Returns the state after the last position, the post-convolution
    /// `x` rows `[len, heads, head_dim]`, and, if `want_y`, the `C` contractions
    /// `[len, heads, head_dim]`.
    ///
    /// Everything except the state recurrence and the `C` contraction is elementwise and is
    /// evaluated for all rows at once; those two run position by position with the same
    /// operations and shapes for any `len`, so a row's result does not depend on `len`.
    fn mamba_recurrence(
        &self,
        m: &Mamba,
        state: &MambaState,
        xbc: &Tensor,
        dt_raw: &Tensor,
        want_y: bool,
    ) -> candle_core::Result<(MambaState, Tensor, Option<Tensor>)> {
        let c = &self.cfg;
        let (heads, hd, n, groups) = (
            c.mamba_num_heads,
            c.mamba_head_dim,
            c.ssm_state_size,
            c.n_groups,
        );
        let rep = heads / groups;
        let len = xbc.dim(0)?;
        let (conv_out, conv) = self.conv(m, &state.conv, xbc)?;
        let x = conv_out
            .narrow(1, 0, c.mamba_inner())?
            .reshape((len, heads, hd))?;
        let per_head = |t: Tensor| -> candle_core::Result<Tensor> {
            t.reshape((len, groups, 1, n))?
                .broadcast_as((len, groups, rep, n))?
                .reshape((len, heads, n))
        };
        let b = per_head(conv_out.narrow(1, c.mamba_inner(), groups * n)?)?;
        let cm = per_head(conv_out.narrow(1, c.mamba_inner() + groups * n, groups * n)?)?;
        let dt = dt_raw.broadcast_add(&m.dt_bias)?;
        let dt = f32_act(&dt, softplus_f32)?;
        let da = dt.to_dtype(DType::F32)?.broadcast_mul(&m.a)?.exp()?;
        let db = b.broadcast_mul(&dt.unsqueeze(2)?)?;
        let dbx = db
            .unsqueeze(2)?
            .broadcast_mul(&x.unsqueeze(3)?)?
            .to_dtype(DType::F32)?;
        let mut ssm = state.ssm.clone();
        let mut ys = Vec::with_capacity(if want_y { len } else { 0 });
        for t in 0..len {
            ssm = (ssm.broadcast_mul(&da.get(t)?.reshape((heads, 1, 1))?)? + dbx.get(t)?)?;
            if want_y {
                // State rounded to the model dtype for the C contraction.
                ys.push(
                    ssm.to_dtype(self.dtype)?
                        .matmul(&cm.get(t)?.unsqueeze(2)?)?
                        .squeeze(2)?,
                );
            }
        }
        let y = if want_y {
            Some(Tensor::stack(&ys, 0)?)
        } else {
            None
        };
        Ok((MambaState { conv, ssm }, x, y))
    }

    /// Stepped Mamba-2 mixer on `projected` (`[len, in_proj_dim]`): returns the gated, normed
    /// rows `[len, inner]` that enter `out_proj`, and the new state.
    fn mamba_stepped(
        &self,
        m: &Mamba,
        state: &MambaState,
        projected: &Tensor,
    ) -> candle_core::Result<(Tensor, MambaState)> {
        let c = &self.cfg;
        let inner = c.mamba_inner();
        let len = projected.dim(0)?;
        let gate = projected.narrow(1, 0, inner)?;
        let xbc = projected.narrow(1, inner, c.conv_dim())?;
        let dt = projected.narrow(1, inner + c.conv_dim(), c.mamba_num_heads)?;
        let (new, x, y) = self.mamba_recurrence(m, state, &xbc, &dt, true)?;
        let y = y.expect("requested");
        let y = (y + x.broadcast_mul(&m.d.reshape((1, c.mamba_num_heads, 1))?)?)?
            .reshape((len, inner))?;
        // Gated norm on model-dtype input: normalized values and the weight product are both
        // rounded to the model dtype.
        let normed = self.gated_norm(&y, &gate)?.to_dtype(self.dtype)?;
        Ok((normed.broadcast_mul(&m.norm_weight)?, new))
    }

    /// Group-wise RMSNorm of `y * silu(gate)` in F32 (no weight).
    fn gated_norm(&self, y: &Tensor, gate: &Tensor) -> candle_core::Result<Tensor> {
        let c = &self.cfg;
        let len = y.dim(0)?;
        let h = (y.to_dtype(DType::F32)? * gate.to_dtype(DType::F32)?.silu()?)?;
        let group = c.mamba_inner() / c.n_groups;
        let h = h.reshape((len, c.n_groups, group))?;
        let ms = h.sqr()?.mean_keepdim(D::Minus1)?;
        h.broadcast_mul(&(ms + c.norm_eps)?.sqrt()?.recip()?)?
            .reshape((len, c.mamba_inner()))
    }

    fn mamba_chunked(
        &self,
        m: &Mamba,
        state: &MambaState,
        projected: &Tensor,
    ) -> candle_core::Result<(Tensor, MambaState)> {
        let c = &self.cfg;
        let (heads, hd, n, groups) = (
            c.mamba_num_heads,
            c.mamba_head_dim,
            c.ssm_state_size,
            c.n_groups,
        );
        let rep = heads / groups;
        let inner = c.mamba_inner();
        let len = projected.dim(0)?;
        let dev = projected.device();
        let gate = projected.narrow(1, 0, inner)?;
        let xbc = projected.narrow(1, inner, c.conv_dim())?;
        let dt = projected.narrow(1, inner + c.conv_dim(), heads)?;
        let (conv_out, conv) = self.conv(m, &state.conv, &xbc)?;

        let dt = dt.broadcast_add(&m.dt_bias)?;
        let dt = f32_act(&dt, softplus_f32)?;
        let dt = f32_act(&dt, |v| v.maximum(c.time_step_min))?.to_dtype(DType::F32)?;

        let x = conv_out
            .narrow(1, 0, inner)?
            .to_dtype(DType::F32)?
            .reshape((len, heads, hd))?;
        let per_head = |t: Tensor| -> candle_core::Result<Tensor> {
            t.to_dtype(DType::F32)?
                .reshape((len, groups, 1, n))?
                .broadcast_as((len, groups, rep, n))?
                .reshape((len, heads, n))
        };
        let b = per_head(conv_out.narrow(1, inner, groups * n)?)?;
        let cm = per_head(conv_out.narrow(1, inner + groups * n, groups * n)?)?;

        let d_residual = x.broadcast_mul(&m.d.to_dtype(DType::F32)?.reshape((1, heads, 1))?)?;
        let xdt = x.broadcast_mul(&dt.unsqueeze(2)?)?;
        let adt = dt.broadcast_mul(&m.a.unsqueeze(0)?)?;

        let cs = c.chunk_size;
        let padded = len.next_multiple_of(cs);
        let chunks = padded / cs;
        let pad = |t: Tensor| -> candle_core::Result<Tensor> {
            if padded == len {
                return Ok(t);
            }
            let mut shape = t.dims().to_vec();
            shape[0] = padded - len;
            Tensor::cat(&[&t, &Tensor::zeros(shape, DType::F32, dev)?], 0)
        };
        // Layout [heads, chunks, l, ...].
        let to_chunks = |t: Tensor, last: usize| -> candle_core::Result<Tensor> {
            pad(t)?
                .reshape((padded, heads, last))?
                .permute((1, 0, 2))?
                .reshape((heads, chunks, cs, last))?
                .contiguous()
        };
        let xdt_c = to_chunks(xdt, hd)?;
        let b_c = to_chunks(b, n)?;
        let c_c = to_chunks(cm, n)?;
        let a_c = pad(adt)?.t()?.reshape((heads, chunks, cs))?.contiguous()?;

        let a_cumsum = a_c.cumsum(2)?;
        let seg = segment_sum(&a_c)?;
        let l_mat = seg.exp()?;
        let g = c_c.matmul(&b_c.transpose(2, 3)?.contiguous()?)?;
        let y_diag = (g * l_mat)?.matmul(&xdt_c)?;

        let last = a_cumsum.narrow(2, cs - 1, 1)?;
        let decay_states = last.broadcast_sub(&a_cumsum)?.exp()?;
        let b_decay = b_c.broadcast_mul(&decay_states.unsqueeze(3)?)?;
        let states = xdt_c.transpose(2, 3)?.contiguous()?.matmul(&b_decay)?;

        let initial = state.ssm.unsqueeze(1)?;
        let all_states = Tensor::cat(&[&initial, &states], 1)?;
        let chunk_ends = Tensor::cat(
            &[
                &Tensor::zeros((heads, 1), DType::F32, dev)?,
                &last.squeeze(2)?,
            ],
            1,
        )?;
        let decay_chunk = segment_sum(&chunk_ends.unsqueeze(1)?)?.squeeze(1)?.exp()?;
        let new_states = decay_chunk
            .matmul(&all_states.reshape((heads, chunks + 1, hd * n))?)?
            .reshape((heads, chunks + 1, hd, n))?;
        let carried = new_states.narrow(1, 0, chunks)?;
        let final_state = new_states.i((.., chunks))?.contiguous()?;

        let state_decay_out = a_cumsum.exp()?;
        let c_states = c_c.matmul(&carried.transpose(2, 3)?.contiguous()?)?;
        let y_off = c_states.broadcast_mul(&state_decay_out.unsqueeze(3)?)?;
        let y = (y_diag + y_off)?
            .reshape((heads, padded, hd))?
            .permute((1, 0, 2))?
            .narrow(0, 0, len)?;
        let y = (y + d_residual)?.reshape((len, inner))?;

        // Gated norm on F32 input: the weight product stays F32, then one cast.
        let normed = self.gated_norm(&y, &gate)?;
        let out = normed
            .broadcast_mul(&m.norm_weight.to_dtype(DType::F32)?)?
            .to_dtype(self.dtype)?;
        Ok((
            m.out_proj.forward(&out)?,
            MambaState {
                conv,
                ssm: final_state,
            },
        ))
    }

    /// Experts mixer. With `tiled`, every product runs in [`ROW_TILE`]-row tiles: routed
    /// experts per expert over the rows routed to it, so a row's result does not depend on which
    /// other rows share its experts.
    fn moe(&self, m: &Moe, h: &Tensor, tiled: bool) -> Result<Tensor, NemotronError> {
        let c = &self.cfg;
        let (len, hidden) = h.dims2()?;
        let k = c.num_experts_per_tok;
        let router = m.router.t()?;
        let logits = rows_maybe_tiled(tiled, &h.to_dtype(DType::F32)?, |t| t.matmul(&router))?;
        let scores = candle_nn::ops::sigmoid(&logits)?;
        let host = scores.to_vec2::<f32>()?;
        // Per expert: (token, slot, weight).
        let mut assigned: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); c.n_routed_experts];
        for (t, row) in host.iter().enumerate() {
            let mut order: Vec<usize> = (0..row.len()).collect();
            let choice: Vec<f32> = row
                .iter()
                .zip(&m.correction_bias)
                .map(|(s, b)| s + b)
                .collect();
            order.sort_by(|&a, &b| choice[b].total_cmp(&choice[a]).then(a.cmp(&b)));
            let picked = &order[..k];
            let mut weights: Vec<f32> = picked.iter().map(|&e| row[e]).collect();
            if c.norm_topk_prob {
                let denom = weights.iter().sum::<f32>() + 1e-20;
                weights.iter_mut().for_each(|w| *w /= denom);
            }
            let scale = c.routed_scaling_factor as f32;
            for (slot, (&e, w)) in picked.iter().zip(weights).enumerate() {
                assigned[e].push((t as u32, (t * k + slot) as u32, w * scale));
            }
        }
        let mut acc = Tensor::zeros((len * k, hidden), DType::F32, &self.device)?;
        for (e, rows) in assigned.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let tokens: Vec<u32> = rows.iter().map(|r| r.0).collect();
            let slots: Vec<u32> = rows.iter().map(|r| r.1).collect();
            let weights: Vec<f32> = rows.iter().map(|r| r.2).collect();
            let idx = Tensor::from_vec(tokens, rows.len(), &self.device)?;
            let xe = h.index_select(&idx, 0)?;
            let (w_up, w_down) = (m.up.i(e)?, m.down.i(e)?);
            let down = rows_maybe_tiled(tiled, &xe, |t| {
                f32_act(&t.matmul(&w_up)?, relu_squared_f32)?.matmul(&w_down)
            })?;
            let w = Tensor::from_vec(weights, (rows.len(), 1), &self.device)?;
            let weighted = down.to_dtype(DType::F32)?.broadcast_mul(&w)?;
            let slots = Tensor::from_vec(slots, rows.len(), &self.device)?;
            acc = acc.index_add(&slots, &weighted, 0)?;
        }
        let routed = acc
            .reshape((len, k, hidden))?
            .sum(1)?
            .to_dtype(self.dtype)?;
        let shared = rows_maybe_tiled(tiled, h, |t| {
            m.shared_down
                .forward(&f32_act(&m.shared_up.forward(t)?, relu_squared_f32)?)
        })?;
        Ok((routed + shared)?)
    }

    /// Stepped attention: projections over all rows in [`ROW_TILE`]-row tiles, then the scores
    /// and value product of each position over the keys up to and including it, with the shapes
    /// of a single-token step.
    fn attention_stepped(
        &self,
        a: &Attention,
        h: &Tensor,
        past: Option<&(Tensor, Tensor)>,
        past_len: usize,
    ) -> Result<(Tensor, (Tensor, Tensor)), NemotronError> {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let rep = nh / nkv;
        let len = h.dim(0)?;
        let heads = |y: Tensor, count: usize| -> candle_core::Result<Tensor> {
            y.reshape((len, count, hd))?.transpose(0, 1)?.contiguous()
        };
        let q = heads(row_tiles(h, |t| a.q.forward(t))?, nh)?;
        let k = heads(row_tiles(h, |t| a.k.forward(t))?, nkv)?;
        let v = heads(row_tiles(h, |t| a.v.forward(t))?, nkv)?;
        let (k, v) = match past {
            Some((pk, pv)) => (Tensor::cat(&[pk, &k], 1)?, Tensor::cat(&[pv, &v], 1)?),
            None => (k, v),
        };
        let total = k.dim(1)?;
        if total != past_len + len {
            return Err(NemotronError::InvalidState(format!(
                "attention cache holds {} positions, state length is {past_len}",
                total - len
            )));
        }
        let scale = (hd as f64).powf(-0.5);
        let mut ctx = Vec::with_capacity(len);
        for t in 0..len {
            let visible = past_len + t + 1;
            // Query head `kv * rep + r` uses key/value head `kv`.
            let qt = q
                .narrow(1, t, 1)?
                .contiguous()?
                .reshape((nkv, rep, hd))?
                .to_dtype(DType::F32)?;
            let kt = k
                .narrow(1, 0, visible)?
                .to_dtype(DType::F32)?
                .transpose(1, 2)?
                .contiguous()?;
            let scores = (qt.matmul(&kt)? * scale)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(self.dtype)?;
            let vt = v.narrow(1, 0, visible)?.contiguous()?;
            ctx.push(probs.matmul(&vt)?.reshape((1, nh * hd))?);
        }
        let ctx = Tensor::cat(&ctx, 0)?;
        Ok((row_tiles(&ctx, |t| a.o.forward(t))?, (k, v)))
    }

    fn attention(
        &self,
        a: &Attention,
        h: &Tensor,
        past: Option<&(Tensor, Tensor)>,
        past_len: usize,
    ) -> Result<(Tensor, (Tensor, Tensor)), NemotronError> {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let rep = nh / nkv;
        let len = h.dim(0)?;
        let heads = |y: Tensor, count: usize| -> candle_core::Result<Tensor> {
            y.reshape((len, count, hd))?.transpose(0, 1)?.contiguous()
        };
        let q = heads(a.q.forward(h)?, nh)?;
        let k = heads(a.k.forward(h)?, nkv)?;
        let v = heads(a.v.forward(h)?, nkv)?;
        let (k, v) = match past {
            Some((pk, pv)) => (Tensor::cat(&[pk, &k], 1)?, Tensor::cat(&[pv, &v], 1)?),
            None => (k, v),
        };
        let total = k.dim(1)?;
        if total != past_len + len {
            return Err(NemotronError::InvalidState(format!(
                "attention cache holds {} positions, state length is {past_len}",
                total - len
            )));
        }
        // Query head `kv * rep + r` uses key/value head `kv`: rows [kv, r * len + t].
        let q = q.reshape((nkv, rep * len, hd))?.to_dtype(DType::F32)?;
        let scale = (hd as f64).powf(-0.5);
        let mut scores =
            (q.matmul(&k.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?)? * scale)?;
        if len > 1 {
            let mut mask = vec![0.0f32; len * total];
            for t in 0..len {
                for j in past_len + t + 1..total {
                    mask[t * total + j] = f32::NEG_INFINITY;
                }
            }
            let mask = Tensor::from_vec(mask, (len, total), &self.device)?;
            let mask = Tensor::cat(&vec![&mask; rep], 0)?;
            scores = scores.broadcast_add(&mask)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(self.dtype)?;
        let ctx = probs
            .matmul(&v)?
            .reshape((nh, len, hd))?
            .transpose(0, 1)?
            .reshape((len, nh * hd))?;
        Ok((a.o.forward(&ctx)?, (k, v)))
    }
}

/// `exp`-ready segment sums of `a` (`[..., l]`): `out[..., i, j] = a[j + 1] + ... + a[i]` for
/// `i >= j` and `-inf` above the diagonal, accumulated as upstream's masked cumulative sum.
fn segment_sum(a: &Tensor) -> candle_core::Result<Tensor> {
    let l = a.dim(D::Minus1)?;
    let dev = a.device();
    let mut dims = a.dims().to_vec();
    dims.push(l);
    // expanded[..., i, j] = a[i]
    let expanded = a.unsqueeze(D::Minus1)?.broadcast_as(dims.as_slice())?;
    let strict: Vec<u8> = (0..l * l).map(|p| u8::from(p / l > p % l)).collect();
    let strict = Tensor::from_vec(strict, (l, l), dev)?.broadcast_as(dims.as_slice())?;
    let zeros = Tensor::zeros(dims.as_slice(), DType::F32, dev)?;
    let masked = strict.where_cond(&expanded, &zeros)?;
    let summed = masked.cumsum(D::Minus2)?;
    let lower: Vec<u8> = (0..l * l).map(|p| u8::from(p / l >= p % l)).collect();
    let lower = Tensor::from_vec(lower, (l, l), dev)?.broadcast_as(dims.as_slice())?;
    let neg = Tensor::full(f32::NEG_INFINITY, dims.as_slice(), dev)?;
    lower.where_cond(&summed, &neg)
}

/// Index of the largest value (first on ties) of a `[vocab]` logits vector.
pub fn argmax(logits: &Tensor) -> Result<u32, NemotronError> {
    let row = logits
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in row.iter().enumerate() {
        if v.is_nan() {
            return Err(NemotronError::InvalidInput("logits contain NaN".into()));
        }
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i as u32)
        .ok_or_else(|| NemotronError::InvalidInput("empty logits".into()))
}
