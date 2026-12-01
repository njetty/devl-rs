//! Audio model: ASR encoder, diarization model, speaker activity, and projector.
//!
//! Structure (upstream `Nemotron3_5TranscribeAudioModel` and `Nemotron3DiarizationForAudioFrameClassification`,
//! `docs/ARCHITECTURE.md` Sections 8.3 to 8.5), for one clip of at most one 500-frame chunk:
//!
//! 1. The ASR encoder receives the log-mel features normalized per mel bin over the valid frames
//!    (mean, unbiased standard deviation plus `1e-5`, padding frames zero). The diarization
//!    encoder receives the unnormalized features.
//! 2. Both encoders stack 8 frames (1024 values), project without bias, apply an input
//!    LayerNorm, run pre-norm bidirectional layers (fused `w_qkv` split into equal query, key,
//!    and value rows; rotate-half RoPE on the first `rotary_dim` values of each head; exact GELU
//!    MLP), and a final LayerNorm. Encoder frames past the valid ones are masked as keys.
//!    The ASR encoder additionally LayerNorms queries and keys per head before the rotation.
//! 3. The diarization head projects to 192, upsamples each encoder frame to 8 frames with a
//!    kernel-3 convolution, and classifies `relu -> dense -> relu -> out_proj` into 8 speakers.
//! 4. Speaker probabilities are sigmoids averaged over each group of 8 frames. A slot is active
//!    when its probability is strictly greater than 0.5. The activity vector is LayerNorm-ed,
//!    multiplied by a fixed sinusoidal `[8, 1280]` table, and added to the LayerNorm-ed ASR
//!    output; the projector maps the sum to 2688.
//!
//! Upstream holds this whole model in F32 (`_keep_in_fp32_modules_strict`), with the stored BF16
//! weights widened exactly. This module does the same. The speaker threshold is a discontinuity,
//! so [`AudioOutput::min_threshold_distance`] reports how close any probability came to it.

use candle_core::{D, DType, Device, Tensor};
use candle_nn::{LayerNorm, Linear, Module};

use super::NemotronError;
use super::config::{AudioEncoderConfig, NemotronAudioConfig, SUBSAMPLING_FACTOR};
use super::frontend::NemotronFeatures;
use super::weights::WeightSource;

/// Epsilon of every LayerNorm in the audio model (PyTorch default).
const LAYER_NORM_EPS: f64 = 1e-5;
/// Epsilon added to the standard deviation in the per-bin normalization.
const NORMALIZE_EPS: f64 = 1e-5;

/// Checkpoint prefix of the ASR encoder.
pub const ASR_ENCODER_PREFIX: &str = "perception.encoder.asr_encoder";
/// Checkpoint prefix of the diarization encoder.
pub const DIARIZATION_ENCODER_PREFIX: &str = "perception.encoder.diarization_model.encoder";
/// Checkpoint prefix of the diarization head modules.
pub const DIARIZATION_HEAD_PREFIX: &str = "perception.encoder.diarization_model.sortformer_modules";

fn layer_norm(
    w: &dyn WeightSource,
    prefix: &str,
    size: usize,
    device: &Device,
) -> Result<LayerNorm, NemotronError> {
    Ok(LayerNorm::new(
        w.tensor(&format!("{prefix}.weight"), &[size], DType::F32, device)?,
        w.tensor(&format!("{prefix}.bias"), &[size], DType::F32, device)?,
        LAYER_NORM_EPS,
    ))
}

fn linear(
    w: &dyn WeightSource,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    bias: bool,
    device: &Device,
) -> Result<Linear, NemotronError> {
    let weight = w.tensor(
        &format!("{prefix}.weight"),
        &[out_dim, in_dim],
        DType::F32,
        device,
    )?;
    let bias = if bias {
        Some(w.tensor(&format!("{prefix}.bias"), &[out_dim], DType::F32, device)?)
    } else {
        None
    };
    Ok(Linear::new(weight, bias))
}

/// Rotate-half RoPE tables for positions `0..len`, `[len, rotary_dim]` each.
fn rope_tables(
    len: usize,
    rotary_dim: usize,
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor), NemotronError> {
    // inv_freq = 1 / theta^(2i / dim), as `compute_default_rope_parameters` in F32.
    let half = rotary_dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / rotary_dim as f32))
        .collect();
    let mut cos = Vec::with_capacity(len * rotary_dim);
    let mut sin = Vec::with_capacity(len * rotary_dim);
    for pos in 0..len {
        for _ in 0..2 {
            for &f in &inv {
                let angle = pos as f32 * f;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
    }
    Ok((
        Tensor::from_vec(cos, (len, rotary_dim), device)?,
        Tensor::from_vec(sin, (len, rotary_dim), device)?,
    ))
}

/// Apply rotate-half RoPE to the first `rot` values of `x` (`[heads, len, head_dim]`).
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let head_dim = x.dim(D::Minus1)?;
    let rot = cos.dim(D::Minus1)?;
    let half = rot / 2;
    let x_rot = x.narrow(D::Minus1, 0, rot)?;
    let x1 = x_rot.narrow(D::Minus1, 0, half)?;
    let x2 = x_rot.narrow(D::Minus1, half, half)?;
    let rotated = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
    let embedded = (x_rot.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?)?;
    if rot == head_dim {
        Ok(embedded)
    } else {
        Tensor::cat(
            &[&embedded, &x.narrow(D::Minus1, rot, head_dim - rot)?],
            D::Minus1,
        )
    }
}

struct EncoderLayer {
    norm1: LayerNorm,
    norm2: LayerNorm,
    w_qkv: Linear,
    out_proj: Linear,
    qk_norm: Option<(LayerNorm, LayerNorm)>,
    fc1: Linear,
    fc2: Linear,
}

/// One bidirectional audio transformer over stacked log-mel frames.
pub struct AudioEncoder {
    cfg: AudioEncoderConfig,
    embed: Linear,
    embed_norm: LayerNorm,
    layers: Vec<EncoderLayer>,
    final_norm: LayerNorm,
}

impl AudioEncoder {
    /// Load an encoder stored under `prefix` (NeMo names) as F32 on `device`.
    pub fn load(
        cfg: &AudioEncoderConfig,
        w: &dyn WeightSource,
        prefix: &str,
        device: &Device,
    ) -> Result<Self, NemotronError> {
        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let stacked = SUBSAMPLING_FACTOR * cfg.num_mel_bins;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("{prefix}.layers.{i}");
            let qk_norm = if cfg.qk_norm {
                Some((
                    layer_norm(w, &format!("{p}.attn.q_norm"), hd, device)?,
                    layer_norm(w, &format!("{p}.attn.k_norm"), hd, device)?,
                ))
            } else {
                None
            };
            layers.push(EncoderLayer {
                norm1: layer_norm(w, &format!("{p}.norm1"), h, device)?,
                norm2: layer_norm(w, &format!("{p}.norm2"), h, device)?,
                w_qkv: linear(w, &format!("{p}.attn.w_qkv"), 3 * h, h, false, device)?,
                out_proj: linear(w, &format!("{p}.attn.out_proj"), h, h, true, device)?,
                qk_norm,
                fc1: linear(
                    w,
                    &format!("{p}.ffn.net.0"),
                    cfg.intermediate_size,
                    h,
                    true,
                    device,
                )?,
                fc2: linear(
                    w,
                    &format!("{p}.ffn.net.3"),
                    h,
                    cfg.intermediate_size,
                    true,
                    device,
                )?,
            });
        }
        Ok(Self {
            cfg: cfg.clone(),
            embed: linear(
                w,
                &format!("{prefix}.pre_encode.proj"),
                h,
                stacked,
                false,
                device,
            )?,
            embed_norm: layer_norm(w, &format!("{prefix}.embed_norm"), h, device)?,
            layers,
            final_norm: layer_norm(w, &format!("{prefix}.final_norm"), h, device)?,
        })
    }

    /// Encode `[frames, num_mel_bins]` F32 features (frames a multiple of 8) into
    /// `[frames / 8, hidden]`, masking encoder frames from `valid` on as attention keys.
    pub fn forward(&self, features: &Tensor, valid: usize) -> Result<Tensor, NemotronError> {
        let (frames, bins) = features.dims2()?;
        if bins != self.cfg.num_mel_bins || frames == 0 || frames % SUBSAMPLING_FACTOR != 0 {
            return Err(NemotronError::InvalidInput(format!(
                "features {:?} must be [8k, {}] with k > 0",
                features.dims(),
                self.cfg.num_mel_bins
            )));
        }
        let n = frames / SUBSAMPLING_FACTOR;
        if valid == 0 || valid > n {
            return Err(NemotronError::InvalidInput(format!(
                "{valid} valid encoder frames out of {n}"
            )));
        }
        let device = features.device();
        let (heads, hd) = (self.cfg.num_heads, self.cfg.head_dim());
        let stacked = features.reshape((n, SUBSAMPLING_FACTOR * bins))?;
        let mut x = self.embed_norm.forward(&self.embed.forward(&stacked)?)?;
        let (cos, sin) = rope_tables(n, self.cfg.rotary_dim(), self.cfg.rope_theta, device)?;
        let mask = if valid < n {
            let row: Vec<f32> = (0..n)
                .map(|j| if j < valid { 0.0 } else { f32::NEG_INFINITY })
                .collect();
            Some(Tensor::from_vec(row, (1, 1, n), device)?)
        } else {
            None
        };
        let scale = (hd as f64).powf(-0.5);
        for layer in &self.layers {
            let h = layer.norm1.forward(&x)?;
            let qkv = layer.w_qkv.forward(&h)?;
            let split = |i: usize| -> candle_core::Result<Tensor> {
                qkv.narrow(1, i * heads * hd, heads * hd)?
                    .reshape((n, heads, hd))?
                    .transpose(0, 1)?
                    .contiguous()
            };
            let (mut q, mut k, v) = (split(0)?, split(1)?, split(2)?);
            if let Some((qn, kn)) = &layer.qk_norm {
                q = qn.forward(&q)?;
                k = kn.forward(&k)?;
            }
            let q = apply_rope(&q, &cos, &sin)?;
            let k = apply_rope(&k, &cos, &sin)?;
            let mut scores = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * scale)?;
            if let Some(m) = &mask {
                scores = scores.broadcast_add(m)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            let ctx = probs
                .matmul(&v)?
                .transpose(0, 1)?
                .reshape((n, heads * hd))?;
            x = (x + layer.out_proj.forward(&ctx)?)?;
            let h = layer.norm2.forward(&x)?;
            let h = layer.fc2.forward(&layer.fc1.forward(&h)?.gelu_erf()?)?;
            x = (x + h)?;
        }
        Ok(self.final_norm.forward(&x)?)
    }
}

/// Fixed sinusoidal speaker table `[num_speakers, hidden]` (`Nemotron3_5TranscribeSpeakerEmbedding`).
///
/// Even columns hold `sin(s * f_i)`, odd columns `cos(s * f_i)`, with
/// `f_i = exp(-(2i) ln(10000) / hidden)`, computed in F32.
pub fn speaker_embedding_table(
    num_speakers: usize,
    hidden: usize,
    device: &Device,
) -> Result<Tensor, NemotronError> {
    let step = -(10_000f64.ln() / hidden as f64) as f32;
    let mut table = vec![0.0f32; num_speakers * hidden];
    for s in 0..num_speakers {
        for i in 0..hidden / 2 {
            let freq = ((2 * i) as f32 * step).exp();
            let angle = s as f32 * freq;
            table[s * hidden + 2 * i] = angle.sin();
            table[s * hidden + 2 * i + 1] = angle.cos();
        }
    }
    Ok(Tensor::from_vec(table, (num_speakers, hidden), device)?)
}

/// Normalize each mel bin over the first `valid` frames; padding frames become zero.
pub fn normalize_per_feature(features: &Tensor, valid: usize) -> Result<Tensor, NemotronError> {
    let (frames, bins) = features.dims2()?;
    if valid == 0 || valid > frames {
        return Err(NemotronError::InvalidInput(format!(
            "{valid} valid frames out of {frames}"
        )));
    }
    let device = features.device();
    let scalar = |v: f64| Tensor::new(&[v as f32], device);
    let x = features.narrow(0, 0, valid)?;
    let mean = x.sum_keepdim(0)?.broadcast_div(&scalar(valid as f64)?)?;
    let centered = x.broadcast_sub(&mean)?;
    let denom = valid.saturating_sub(1).max(1) as f64;
    let std = (centered
        .sqr()?
        .sum_keepdim(0)?
        .broadcast_div(&scalar(denom)?)?
        .sqrt()?
        + NORMALIZE_EPS)?;
    let normalized = centered.broadcast_div(&std)?;
    if valid == frames {
        Ok(normalized)
    } else {
        let pad = Tensor::zeros((frames - valid, bins), DType::F32, device)?;
        Ok(Tensor::cat(&[&normalized, &pad], 0)?)
    }
}

/// Output of the audio model for one clip.
#[derive(Debug, Clone)]
pub struct AudioOutput {
    /// Projected audio embeddings of the valid encoder frames, F32 `[audio_tokens, output_size]`.
    pub embeds: Tensor,
    /// ASR encoder output before its LayerNorm and the speaker term, `[encoder_frames, hidden]`.
    pub asr_hidden: Tensor,
    /// Diarization logits per feature frame, `[frames, num_speakers]`.
    pub speaker_logits: Tensor,
    /// Speaker probabilities per encoder frame, `[encoder_frames, num_speakers]`.
    pub speaker_probabilities: Tensor,
    /// Number of audio tokens (valid encoder frames).
    pub audio_tokens: usize,
    /// Smallest `|p - threshold|` over the valid encoder frames, with its frame and speaker.
    pub min_threshold_distance: (f32, usize, usize),
}

/// Full audio model of the pinned checkpoint, F32 on one device.
pub struct NemotronAudioModel {
    cfg: NemotronAudioConfig,
    asr: AudioEncoder,
    diarization: AudioEncoder,
    diar_proj: Linear,
    upsample_weight: Tensor,
    upsample_bias: Tensor,
    dense: Linear,
    out_proj: Linear,
    speaker_norm: LayerNorm,
    asr_norm: LayerNorm,
    speaker_table: Tensor,
    projector: Linear,
    device: Device,
}

impl NemotronAudioModel {
    /// Load every audio-model tensor as F32 on `device`.
    pub fn load(
        cfg: &NemotronAudioConfig,
        w: &dyn WeightSource,
        device: &Device,
    ) -> Result<Self, NemotronError> {
        cfg.validate()?;
        let dh = cfg.diarization.hidden_size;
        let hs = cfg.diarization_head_size;
        let spk = cfg.num_speakers;
        let p = DIARIZATION_HEAD_PREFIX;
        // Conv1d weight [out, in, k] -> [out, k * in] for an im2col of k shifted copies.
        let upsample_weight = w
            .tensor(
                &format!("{p}.subpixel_upsample.weight"),
                &[hs * SUBSAMPLING_FACTOR, hs, 3],
                DType::F32,
                device,
            )?
            .permute((0, 2, 1))?
            .reshape((hs * SUBSAMPLING_FACTOR, 3 * hs))?
            .contiguous()?;
        Ok(Self {
            asr: AudioEncoder::load(&cfg.asr, w, ASR_ENCODER_PREFIX, device)?,
            diarization: AudioEncoder::load(
                &cfg.diarization,
                w,
                DIARIZATION_ENCODER_PREFIX,
                device,
            )?,
            diar_proj: linear(w, &format!("{p}.encoder_proj"), hs, dh, true, device)?,
            upsample_weight,
            upsample_bias: w.tensor(
                &format!("{p}.subpixel_upsample.bias"),
                &[hs * SUBSAMPLING_FACTOR],
                DType::F32,
                device,
            )?,
            dense: linear(
                w,
                &format!("{p}.first_hidden_to_hidden"),
                hs,
                hs,
                true,
                device,
            )?,
            out_proj: linear(
                w,
                &format!("{p}.single_hidden_to_spks"),
                spk,
                hs,
                true,
                device,
            )?,
            speaker_norm: layer_norm(w, "perception.encoder.diar_norm", spk, device)?,
            asr_norm: layer_norm(
                w,
                "perception.encoder.asr_norm",
                cfg.asr.hidden_size,
                device,
            )?,
            speaker_table: speaker_embedding_table(spk, cfg.asr.hidden_size, device)?,
            projector: linear(
                w,
                "perception.proj",
                cfg.output_size,
                cfg.asr.hidden_size,
                true,
                device,
            )?,
            cfg: cfg.clone(),
            device: device.clone(),
        })
    }

    /// Configuration in use.
    pub fn config(&self) -> &NemotronAudioConfig {
        &self.cfg
    }

    /// Diarization logits `[frames, num_speakers]` for raw features `[frames, bins]`.
    fn speaker_logits(&self, features: &Tensor, valid: usize) -> Result<Tensor, NemotronError> {
        let h = self.diarization.forward(features, valid)?;
        let h = self.diar_proj.forward(&h)?;
        let (n, c) = h.dims2()?;
        let zero = Tensor::zeros((1, c), DType::F32, h.device())?;
        let padded = Tensor::cat(&[&zero, &h, &zero], 0)?;
        let cols = Tensor::cat(
            &[
                &padded.narrow(0, 0, n)?,
                &padded.narrow(0, 1, n)?,
                &padded.narrow(0, 2, n)?,
            ],
            1,
        )?;
        let up = cols
            .matmul(&self.upsample_weight.t()?)?
            .broadcast_add(&self.upsample_bias)?
            .reshape((n * SUBSAMPLING_FACTOR, c))?;
        let h = self.dense.forward(&up.relu()?)?.relu()?;
        Ok(self.out_proj.forward(&h)?)
    }

    /// Run the audio model on one clip's features.
    pub fn forward(&self, features: &NemotronFeatures) -> Result<AudioOutput, NemotronError> {
        if features.num_mel_bins() != self.cfg.asr.num_mel_bins {
            return Err(NemotronError::InvalidInput(format!(
                "features have {} mel bins, expected {}",
                features.num_mel_bins(),
                self.cfg.asr.num_mel_bins
            )));
        }
        let x = features.to_tensor(&self.device)?;
        let tokens = features.audio_tokens();
        let n = features.encoder_frames();
        // Encoder frame `g` is valid when its first spectrogram frame is (mask[:, ::8]).
        let asr_hidden = self
            .asr
            .forward(&normalize_per_feature(&x, features.valid_frames())?, tokens)?;
        let speaker_logits = self.speaker_logits(&x, tokens)?;
        let spk = self.cfg.num_speakers;
        let probs = candle_nn::ops::sigmoid(&speaker_logits)?
            .reshape((n, SUBSAMPLING_FACTOR, spk))?
            .mean(1)?;
        let threshold = self.cfg.speaker_activity_threshold;
        let host = probs.narrow(0, 0, tokens)?.to_vec2::<f32>()?;
        let mut min = (f32::INFINITY, 0, 0);
        let mut activity = Vec::with_capacity(n * spk);
        for (frame, row) in host.iter().enumerate() {
            for (s, &p) in row.iter().enumerate() {
                let d = (p - threshold).abs();
                if d < min.0 {
                    min = (d, frame, s);
                }
            }
        }
        for &p in probs.flatten_all()?.to_vec1::<f32>()?.iter() {
            activity.push(if p > threshold { 1.0f32 } else { 0.0 });
        }
        let activity = Tensor::from_vec(activity, (n, spk), &self.device)?;
        let speaker_states = self
            .speaker_norm
            .forward(&activity)?
            .matmul(&self.speaker_table)?;
        let fused = (self.asr_norm.forward(&asr_hidden)? + speaker_states)?;
        let embeds = self.projector.forward(&fused.narrow(0, 0, tokens)?)?;
        Ok(AudioOutput {
            embeds,
            asr_hidden,
            speaker_logits,
            speaker_probabilities: probs,
            audio_tokens: tokens,
            min_threshold_distance: min,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use super::*;

    /// Deterministic pseudo-random values in `[-scale, scale)`.
    pub(crate) fn values(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn tiny_config() -> NemotronAudioConfig {
        let enc = |h, qk_norm, frac| AudioEncoderConfig {
            hidden_size: h,
            num_layers: 2,
            num_heads: 2,
            intermediate_size: 2 * h,
            rotary_fraction: frac,
            rope_theta: 10_000.0,
            qk_norm,
            num_mel_bins: 4,
        };
        NemotronAudioConfig {
            asr: enc(16, true, 0.5),
            diarization: enc(8, false, 1.0),
            diarization_head_size: 6,
            num_speakers: 3,
            speaker_activity_threshold: 0.5,
            output_size: 12,
        }
    }

    fn insert(map: &mut HashMap<String, Tensor>, name: String, shape: &[usize], seed: &mut u64) {
        let len = shape.iter().product();
        *seed += 1;
        let t = Tensor::from_vec(values(*seed, len, 0.3), shape, &Device::Cpu).unwrap();
        map.insert(name, t);
    }

    fn encoder_weights(
        map: &mut HashMap<String, Tensor>,
        cfg: &AudioEncoderConfig,
        p: &str,
        seed: &mut u64,
    ) {
        let h = cfg.hidden_size;
        insert(
            map,
            format!("{p}.pre_encode.proj.weight"),
            &[h, 8 * cfg.num_mel_bins],
            seed,
        );
        for n in ["embed_norm", "final_norm"] {
            insert(map, format!("{p}.{n}.weight"), &[h], seed);
            insert(map, format!("{p}.{n}.bias"), &[h], seed);
        }
        for i in 0..cfg.num_layers {
            let l = format!("{p}.layers.{i}");
            for n in ["norm1", "norm2"] {
                insert(map, format!("{l}.{n}.weight"), &[h], seed);
                insert(map, format!("{l}.{n}.bias"), &[h], seed);
            }
            if cfg.qk_norm {
                for n in ["q_norm", "k_norm"] {
                    insert(map, format!("{l}.attn.{n}.weight"), &[cfg.head_dim()], seed);
                    insert(map, format!("{l}.attn.{n}.bias"), &[cfg.head_dim()], seed);
                }
            }
            insert(map, format!("{l}.attn.w_qkv.weight"), &[3 * h, h], seed);
            insert(map, format!("{l}.attn.out_proj.weight"), &[h, h], seed);
            insert(map, format!("{l}.attn.out_proj.bias"), &[h], seed);
            insert(
                map,
                format!("{l}.ffn.net.0.weight"),
                &[cfg.intermediate_size, h],
                seed,
            );
            insert(
                map,
                format!("{l}.ffn.net.0.bias"),
                &[cfg.intermediate_size],
                seed,
            );
            insert(
                map,
                format!("{l}.ffn.net.3.weight"),
                &[h, cfg.intermediate_size],
                seed,
            );
            insert(map, format!("{l}.ffn.net.3.bias"), &[h], seed);
        }
    }

    fn tiny_weights(cfg: &NemotronAudioConfig) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        let mut seed = 0;
        encoder_weights(&mut map, &cfg.asr, ASR_ENCODER_PREFIX, &mut seed);
        encoder_weights(
            &mut map,
            &cfg.diarization,
            DIARIZATION_ENCODER_PREFIX,
            &mut seed,
        );
        let p = DIARIZATION_HEAD_PREFIX;
        let (hs, dh, spk) = (
            cfg.diarization_head_size,
            cfg.diarization.hidden_size,
            cfg.num_speakers,
        );
        insert(
            &mut map,
            format!("{p}.encoder_proj.weight"),
            &[hs, dh],
            &mut seed,
        );
        insert(&mut map, format!("{p}.encoder_proj.bias"), &[hs], &mut seed);
        insert(
            &mut map,
            format!("{p}.subpixel_upsample.weight"),
            &[hs * 8, hs, 3],
            &mut seed,
        );
        insert(
            &mut map,
            format!("{p}.subpixel_upsample.bias"),
            &[hs * 8],
            &mut seed,
        );
        insert(
            &mut map,
            format!("{p}.first_hidden_to_hidden.weight"),
            &[hs, hs],
            &mut seed,
        );
        insert(
            &mut map,
            format!("{p}.first_hidden_to_hidden.bias"),
            &[hs],
            &mut seed,
        );
        insert(
            &mut map,
            format!("{p}.single_hidden_to_spks.weight"),
            &[spk, hs],
            &mut seed,
        );
        insert(
            &mut map,
            format!("{p}.single_hidden_to_spks.bias"),
            &[spk],
            &mut seed,
        );
        for (n, size) in [
            ("perception.encoder.diar_norm", spk),
            ("perception.encoder.asr_norm", cfg.asr.hidden_size),
        ] {
            insert(&mut map, format!("{n}.weight"), &[size], &mut seed);
            insert(&mut map, format!("{n}.bias"), &[size], &mut seed);
        }
        insert(
            &mut map,
            "perception.proj.weight".into(),
            &[cfg.output_size, cfg.asr.hidden_size],
            &mut seed,
        );
        insert(
            &mut map,
            "perception.proj.bias".into(),
            &[cfg.output_size],
            &mut seed,
        );
        map
    }

    fn features(valid: usize, frames: usize, bins: usize) -> NemotronFeatures {
        let mut data = values(99, frames * bins, 2.0);
        data[valid * bins..].iter_mut().for_each(|v| *v = 0.0);
        NemotronFeatures::from_parts(bins, valid, data).unwrap()
    }

    #[test]
    fn output_shapes_and_threshold_distance() {
        let cfg = tiny_config();
        let model = NemotronAudioModel::load(&cfg, &tiny_weights(&cfg), &Device::Cpu).unwrap();
        // 21 valid frames, padded to 24: 3 encoder frames, all valid.
        let out = model.forward(&features(21, 24, 4)).unwrap();
        assert_eq!(out.embeds.dims(), &[3, 12]);
        assert_eq!(out.asr_hidden.dims(), &[3, 16]);
        assert_eq!(out.speaker_logits.dims(), &[24, 3]);
        assert_eq!(out.speaker_probabilities.dims(), &[3, 3]);
        let probs = out.speaker_probabilities.to_vec2::<f32>().unwrap();
        let min = probs
            .iter()
            .flatten()
            .map(|p| (p - 0.5).abs())
            .fold(f32::INFINITY, f32::min);
        assert_eq!(out.min_threshold_distance.0, min);
        let embeds = out.embeds.to_vec2::<f32>().unwrap();
        assert!(embeds.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn masked_padding_encoder_frame_does_not_change_valid_asr_outputs() {
        let cfg = tiny_config();
        let w = tiny_weights(&cfg);
        let enc = AudioEncoder::load(&cfg.asr, &w, ASR_ENCODER_PREFIX, &Device::Cpu).unwrap();
        let x = features(16, 24, 4).to_tensor(&Device::Cpu).unwrap();
        let masked = enc.forward(&x, 2).unwrap().narrow(0, 0, 2).unwrap();
        let alone = enc.forward(&x.narrow(0, 0, 16).unwrap(), 2).unwrap();
        let diff = (masked - alone)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-5, "{diff}");
        assert!(enc.forward(&x, 0).is_err());
        assert!(enc.forward(&x, 4).is_err());
        assert!(enc.forward(&x.narrow(0, 0, 12).unwrap(), 1).is_err());
    }

    #[test]
    fn normalization_uses_unbiased_std_over_valid_frames() {
        let x =
            Tensor::from_vec(vec![1.0f32, 3.0, 5.0, 9.0, 0.0, 0.0], (3, 2), &Device::Cpu).unwrap();
        let n = normalize_per_feature(&x, 2)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        // bin 0: mean 3, unbiased std sqrt(8).
        let s = 8f32.sqrt() + 1e-5;
        assert!((n[0][0] + 2.0 / s).abs() < 1e-6 && (n[1][0] - 2.0 / s).abs() < 1e-6);
        assert_eq!(n[2], vec![0.0, 0.0]);
        // A single valid frame divides by 1, giving zeros.
        let one = normalize_per_feature(&x, 1)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(one[0], vec![0.0, 0.0]);
        assert!(normalize_per_feature(&x, 0).is_err());
    }

    #[test]
    fn speaker_table_matches_sinusoid_layout() {
        let t = speaker_embedding_table(3, 4, &Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(t[0], vec![0.0, 1.0, 0.0, 1.0]);
        let f1 = (-(2.0f32) * 10_000f64.ln() as f32 / 4.0).exp();
        assert!((t[2][0] - 2f32.sin()).abs() < 1e-7);
        assert!((t[2][2] - (2.0 * f1).sin()).abs() < 1e-6);
    }
}
