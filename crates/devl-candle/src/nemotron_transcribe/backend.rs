//! [`DevlBackend`] implementation for Nemotron 3.5 Transcribe with replay rollback.
//!
//! The backend wires the scalar primitives of this module ([`NemotronTranscribeModel`]) into
//! the DEVL protocol (`docs/ARCHITECTURE.md` Sections 2, 3, 8.7, and 8.8). It contains no
//! verification policy, prefix matching, rollback selection, or stop decisions: those stay in
//! `devl-core`. Replay bookkeeping uses [`devl_core::ReplayHistory`]; this module only supplies
//! the model transitions.
//!
//! # Passes
//!
//! - [`DevlBackend::encode_audio`] ignores `prior_encoding` (the per-bin feature normalization
//!   changes every frame when audio is appended, Section 8.4). It runs the frontend and the
//!   audio model on the whole buffer and stores the prompt embeddings
//!   `prefix ++ audio ++ suffix` (`P` rows) in the model dtype.
//! - [`DevlBackend::verify_draft`] prefills the `P` prompt rows in one forward (the same call
//!   the offline driver makes, so the state at `P` and `argmax_tokens[0]` equal the offline
//!   ones), records the Mamba-2 states at `P` as the replay checkpoint, then feeds
//!   `draft[..k - 1]` in a second, stepped forward ([`NemotronDecoder::forward_steps`]) and
//!   records each position's replay inputs. The stepped forward batches the weight products of
//!   all positions and computes each position as `decode_step` would, so verification row `i`
//!   equals the corresponding offline step bit for bit and does not depend on `draft[i..]`.
//! - [`DevlBackend::rollback_kv`] rebuilds the Mamba-2 recurrent and convolution states at
//!   `P + accepted_len` by replaying the retained inputs onto the checkpoint, and truncates the
//!   attention keys and values of every attention block to `P + accepted_len`.
//! - [`DevlBackend::decode_step`] feeds one token through the recurrent update and appends that
//!   position's replay inputs.
//!
//! Every method builds its result on clones (Candle tensors are immutable, so a clone is a
//! cheap snapshot) and installs it only on success. A returned error leaves the decoder state
//! as it was.
//!
//! # Binding
//!
//! An encoding is valid only for the backend instance that created it, and a decoder state
//! only for the encoding it was verified with (identity, not equality). `decode_step` with any
//! other encoding, or before `verify_draft`, fails with [`NemotronError::InvalidState`].
//!
//! # Input bounds
//!
//! Clips must hold between [`MIN_SAMPLES`] (160, one feature frame) and
//! [`NemotronBackendConfig::max_audio_samples`] samples (default and upper limit
//! [`MAX_SAMPLES`], 639999 samples, just under 40 s: one encoder chunk, Section 8.5). Samples
//! must be finite and within `[-1, 1]`. Longer audio is rejected, never truncated.
//!
//! Generated positions are bounded by [`NemotronBackendConfig::max_generated_tokens`], the
//! capacity of the replay history. It must be at least `SessionConfig::max_tokens - 1`; a
//! verification or decode step that would exceed it fails before any model call.
//!
//! # Memory (Projection from shapes, not a measurement)
//!
//! For the pinned checkpoint, one verified decoder state holds the 23 Mamba-2 states (F32
//! recurrent `64 x 64 x 128` plus BF16 convolution `4 x 6144` per block, about 47 MiB) twice
//! (checkpoint and current; unchanged blocks share storage), attention keys and values of
//! 6 blocks (6 KiB per position in BF16), and 23 replay rows of 6208 BF16 values per generated
//! position (about 279 KiB). Replay rows share compact storage for each verification pass.
//! Keeping any of those rows retains that pass's replay buffer.
//! An encoding holds `P x 2688` model-dtype prompt embeddings (about 1.2 MiB at `P = 223`).
//!
//! # Numerical limits
//!
//! Within this backend, verification, rollback, and decoding are bitwise consistent with the
//! offline driver (prompt prefill, then one step per token): verification rows equal decode
//! steps, and replayed states equal stepped states (Section 8.14). Parity with upstream is a
//! separate, per-fixture observation (Sections 8.13 and 8.14):
//!
//! - The Rust kernels round differently from the upstream kernels, so an offline argmax can
//!   differ from upstream at a near-tie.
//! - The speaker-activity threshold is a discontinuity; [`NemotronAudioEncoding::min_threshold_distance`]
//!   reports how close the clip came to it.
//!
//! # Example
//!
//! Load the pinned checkpoint and drive one [`devl_core::DevlSession`] over a clip. Only the
//! CUDA BF16 configuration has been compared with the upstream reference (Section 8.14). The
//! backend returns token ids; this crate has no Nemotron detokenizer.
//!
//! ```no_run
//! use std::path::Path;
//!
//! use candle_core::{DType, Device};
//! use devl_candle::nemotron_transcribe::{NemotronBackendConfig, NemotronTranscribeBackend};
//! use devl_core::{DevlSession, SessionConfig};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // 16 kHz mono samples in [-1, 1], at most 639999 samples.
//! let pcm: Vec<f32> = vec![0.0; 3 * 16_000];
//! let device = Device::new_cuda(0)?;
//! let backend = NemotronTranscribeBackend::load(
//!     Path::new("/path/to/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"),
//!     DType::BF16,
//!     &device,
//!     NemotronBackendConfig::default(),
//! )?;
//! let config = SessionConfig {
//!     max_tokens: 512,
//!     enable_checkpoint_promotion: false,
//! };
//! let mut session = DevlSession::new(&backend, config)?;
//! let (head, tail) = pcm.split_at(2 * 16_000);
//! session.push_audio(head)?;
//! let _draft = session.run_draft()?;
//! session.push_audio(tail)?;
//! let result = session.commit()?;
//! println!("{:?}", result.tokens);
//! # Ok(())
//! # }
//! ```

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Tensor};
use devl_core::{DevlBackend, ReplayError, ReplayHistory, StepOutput, TokenId, VerifyOutput};

use super::NemotronError;
use super::decoder::{DecoderState, MambaState, NemotronDecoder, StepInputs, argmax};
use super::frontend::{MAX_SAMPLES, MIN_SAMPLES, SAMPLE_RATE_HZ};
use super::model::NemotronTranscribeModel;
use super::prompt::{EOS_TOKEN_ID, PROMPT_PREFIX_IDS, PROMPT_SUFFIX_IDS};

/// Default replay capacity in generated positions (the reference `max_new_tokens`).
pub const DEFAULT_MAX_GENERATED_TOKENS: usize = 512;

/// Configuration of [`NemotronTranscribeBackend`].
///
/// [`Default`] is the pinned checkpoint's default transcription prompt (Section 8.6). The
/// prompt fields are public so that tests can use a small vocabulary; other prompts for the
/// real checkpoint are unsupported and unverified.
#[derive(Debug, Clone, PartialEq)]
pub struct NemotronBackendConfig {
    /// Prompt ids before the audio embeddings. Must be nonempty.
    pub prompt_prefix: Vec<u32>,
    /// Prompt ids after the audio embeddings. Must be nonempty.
    pub prompt_suffix: Vec<u32>,
    /// The single stop id returned by [`DevlBackend::eos_token`].
    pub eos_token: u32,
    /// Largest accepted clip in samples, in `MIN_SAMPLES..=MAX_SAMPLES`.
    pub max_audio_samples: usize,
    /// Replay capacity: the most generated positions one decoder state retains. Must be
    /// nonzero and at least `SessionConfig::max_tokens - 1`.
    pub max_generated_tokens: usize,
    /// Whether to copy per-position logits (F32) to the host in [`VerifyOutput`] and
    /// [`StepOutput`].
    pub return_logits: bool,
}

impl Default for NemotronBackendConfig {
    fn default() -> Self {
        Self {
            prompt_prefix: PROMPT_PREFIX_IDS.to_vec(),
            prompt_suffix: PROMPT_SUFFIX_IDS.to_vec(),
            eos_token: EOS_TOKEN_ID,
            max_audio_samples: MAX_SAMPLES,
            max_generated_tokens: DEFAULT_MAX_GENERATED_TOKENS,
            return_logits: false,
        }
    }
}

impl NemotronBackendConfig {
    fn validate(&self, vocab_size: usize) -> Result<(), NemotronError> {
        let bad = |msg: String| Err(NemotronError::InvalidConfig(msg));
        if self.prompt_prefix.is_empty() || self.prompt_suffix.is_empty() {
            return bad("prompt_prefix and prompt_suffix must be nonempty".into());
        }
        if let Some(t) = self
            .prompt_prefix
            .iter()
            .chain(&self.prompt_suffix)
            .chain([&self.eos_token])
            .find(|&&t| t as usize >= vocab_size)
        {
            return bad(format!(
                "token id {t} is outside the vocabulary of {vocab_size}"
            ));
        }
        if !(MIN_SAMPLES..=MAX_SAMPLES).contains(&self.max_audio_samples) {
            return bad(format!(
                "max_audio_samples must be in {MIN_SAMPLES}..={MAX_SAMPLES}"
            ));
        }
        if self.max_generated_tokens == 0 {
            return bad("max_generated_tokens must be nonzero".into());
        }
        Ok(())
    }
}

/// Encoded audio of one whole clip: the prompt embeddings around the audio embeddings.
///
/// Immutable. Created by [`DevlBackend::encode_audio`] and valid only for the
/// [`NemotronTranscribeBackend`] that created it.
#[derive(Debug, Clone)]
pub struct NemotronAudioEncoding {
    backend_id: u64,
    identity: Arc<()>,
    samples: usize,
    audio_tokens: usize,
    /// `[P, hidden]` prompt embeddings in the decoder dtype and device.
    prompt_embeds: Tensor,
    min_threshold_distance: (f32, usize, usize),
}

impl NemotronAudioEncoding {
    /// Number of samples encoded.
    pub fn samples(&self) -> usize {
        self.samples
    }

    /// Number of audio tokens `N` in the prompt.
    pub fn audio_tokens(&self) -> usize {
        self.audio_tokens
    }

    /// Prompt length `P` (prefix, audio tokens, and suffix).
    pub fn prompt_len(&self) -> usize {
        self.prompt_embeds.dims()[0]
    }

    /// Prompt embeddings `[P, hidden]` in the decoder dtype.
    pub fn prompt_embeddings(&self) -> &Tensor {
        &self.prompt_embeds
    }

    /// Smallest distance of a speaker probability to the activity threshold, with its encoder
    /// frame and speaker slot.
    pub fn min_threshold_distance(&self) -> (f32, usize, usize) {
        self.min_threshold_distance
    }
}

type History = ReplayHistory<Vec<MambaState>, StepInputs>;

#[derive(Debug, Clone)]
struct Verified {
    backend_id: u64,
    encoding_identity: Arc<()>,
    prompt_len: usize,
    /// Full decoder state after `P + history.len()` positions. Its Mamba-2 states equal
    /// `history.state()`.
    decoder: DecoderState,
    /// Mamba-2 checkpoint at `P` and the replay inputs of every generated position.
    history: History,
}

/// Decoder state of one verification pass with replay history.
///
/// Created empty by [`DevlBackend::new_kv_cache`] and filled by [`DevlBackend::verify_draft`].
#[derive(Debug, Clone, Default)]
pub struct NemotronDecodeState {
    verified: Option<Verified>,
}

impl NemotronDecodeState {
    /// Whether `verify_draft` has filled this state.
    pub fn is_verified(&self) -> bool {
        self.verified.is_some()
    }

    /// Prompt length `P`, or `0` before `verify_draft`.
    pub fn prompt_len(&self) -> usize {
        self.verified.as_ref().map_or(0, |v| v.prompt_len)
    }

    /// Generated positions held after `P`, `0` before `verify_draft`.
    pub fn generated_len(&self) -> usize {
        self.verified.as_ref().map_or(0, |v| v.history.len())
    }

    /// Full decoder state (`P + generated_len()` positions), `None` before `verify_draft`.
    pub fn decoder_state(&self) -> Option<&DecoderState> {
        self.verified.as_ref().map(|v| &v.decoder)
    }

    /// Mamba-2 states at the prompt boundary `P` (the replay checkpoint).
    pub fn checkpoint_states(&self) -> Option<&[MambaState]> {
        self.verified
            .as_ref()
            .map(|v| v.history.checkpoint_state().as_slice())
    }

    /// Number of retained replay inputs (equal to `generated_len()`, since the floor stays
    /// at `P`).
    pub fn retained_inputs(&self) -> usize {
        self.verified
            .as_ref()
            .map_or(0, |v| v.history.inputs().len())
    }
}

static NEXT_BACKEND_ID: AtomicU64 = AtomicU64::new(1);

/// Nemotron 3.5 Transcribe [`DevlBackend`] over Candle (scalar path only).
///
/// All methods take `&self`, so one loaded backend can be shared through an `Arc` or a
/// reference by several sessions. The batched hooks of `DevlBackend` keep their scalar
/// defaults.
pub struct NemotronTranscribeBackend {
    id: u64,
    model: NemotronTranscribeModel,
    config: NemotronBackendConfig,
    capacity: NonZeroUsize,
}

impl std::fmt::Debug for NemotronTranscribeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NemotronTranscribeBackend")
            .field("id", &self.id)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

fn replay_error(e: ReplayError<NemotronError>) -> NemotronError {
    match e {
        ReplayError::Transition(e) => e,
        other => NemotronError::InvalidState(other.to_string()),
    }
}

impl NemotronTranscribeBackend {
    /// Wrap a loaded model.
    ///
    /// Fails when `config` is inconsistent with the decoder vocabulary or out of bounds.
    pub fn new(
        model: NemotronTranscribeModel,
        config: NemotronBackendConfig,
    ) -> Result<Self, NemotronError> {
        config.validate(model.decoder().config().vocab_size)?;
        let capacity = NonZeroUsize::new(config.max_generated_tokens)
            .ok_or_else(|| NemotronError::InvalidConfig("zero replay capacity".into()))?;
        Ok(Self {
            id: NEXT_BACKEND_ID.fetch_add(1, Ordering::Relaxed),
            model,
            config,
            capacity,
        })
    }

    /// Load the pinned checkpoint (see [`NemotronTranscribeModel::load`]) with the language
    /// model in `dtype` (BF16 for parity with the upstream reference).
    pub fn load(
        checkpoint_dir: &std::path::Path,
        dtype: DType,
        device: &candle_core::Device,
        config: NemotronBackendConfig,
    ) -> Result<Self, NemotronError> {
        Self::new(
            NemotronTranscribeModel::load(checkpoint_dir, dtype, device)?,
            config,
        )
    }

    /// Backend configuration.
    pub fn config(&self) -> &NemotronBackendConfig {
        &self.config
    }

    /// Underlying model, for example for the offline reference driver
    /// [`NemotronTranscribeModel::greedy`].
    pub fn model(&self) -> &NemotronTranscribeModel {
        &self.model
    }

    fn decoder(&self) -> &NemotronDecoder {
        self.model.decoder()
    }

    fn check_encoding(&self, encoding: &NemotronAudioEncoding) -> Result<(), NemotronError> {
        if encoding.backend_id != self.id {
            return Err(NemotronError::InvalidState(
                "audio encoding was created by a different backend instance".into(),
            ));
        }
        Ok(())
    }

    fn check_ids(&self, ids: &[TokenId]) -> Result<(), NemotronError> {
        let vocab = self.decoder().config().vocab_size;
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= vocab) {
            return Err(NemotronError::InvalidInput(format!(
                "token id {bad} outside the vocabulary of {vocab}"
            )));
        }
        Ok(())
    }

    fn host_rows(&self, logits: &Tensor) -> Result<Option<Vec<Vec<f32>>>, NemotronError> {
        if !self.config.return_logits {
            return Ok(None);
        }
        Ok(Some(logits.to_dtype(DType::F32)?.to_vec2::<f32>()?))
    }
}

impl DevlBackend for NemotronTranscribeBackend {
    type Error = NemotronError;
    type AudioEncoding = NemotronAudioEncoding;
    type KvCache = NemotronDecodeState;

    fn eos_token(&self) -> TokenId {
        self.config.eos_token
    }

    fn sample_rate_hz(&self) -> u32 {
        SAMPLE_RATE_HZ as u32
    }

    fn new_kv_cache(&self) -> Result<Self::KvCache, Self::Error> {
        Ok(NemotronDecodeState::default())
    }

    fn encode_audio(
        &self,
        pcm: &[f32],
        _prior_encoding: Option<&Self::AudioEncoding>,
    ) -> Result<Self::AudioEncoding, Self::Error> {
        if pcm.len() > self.config.max_audio_samples {
            return Err(NemotronError::AudioTooLong {
                samples: pcm.len(),
                max_samples: self.config.max_audio_samples,
            });
        }
        // The frontend validates the lower bound and the sample values.
        let (_, audio) = self.model.encode(pcm)?;
        let d = self.decoder();
        let prefix = d.embed(&self.config.prompt_prefix)?;
        let suffix = d.embed(&self.config.prompt_suffix)?;
        let embeds = audio.embeds.to_device(d.device())?.to_dtype(d.dtype())?;
        let prompt_embeds = Tensor::cat(&[&prefix, &embeds, &suffix], 0)?;
        Ok(NemotronAudioEncoding {
            backend_id: self.id,
            identity: Arc::new(()),
            samples: pcm.len(),
            audio_tokens: audio.audio_tokens,
            prompt_embeds,
            min_threshold_distance: audio.min_threshold_distance,
        })
    }

    fn verify_draft(
        &self,
        encoding: &Self::AudioEncoding,
        kv: &mut Self::KvCache,
        draft: &[TokenId],
    ) -> Result<VerifyOutput, Self::Error> {
        self.check_encoding(encoding)?;
        let fed = &draft[..draft.len().saturating_sub(1)];
        if fed.len() > self.capacity.get() {
            return Err(NemotronError::InvalidInput(format!(
                "draft feeds {} positions, the replay capacity is {}",
                fed.len(),
                self.capacity
            )));
        }
        self.check_ids(fed)?;
        let d = self.decoder();

        // Prompt prefill alone, as the offline driver does: the state at P is the offline one.
        let mut state = d.new_state()?;
        let prompt = d.forward(&encoding.prompt_embeds, &mut state)?;
        let prompt_len = state.len();
        let last = prompt.hidden.narrow(0, prompt_len - 1, 1)?;
        let mut logits = vec![d.logits(&last)?];
        drop(prompt);

        let mut history = History::new(state.mamba_states(), self.capacity);
        if !fed.is_empty() {
            history
                .extend(fed.len(), |_| {
                    // Stepped numerics: each row equals the decode step that feeds the same
                    // ids, and does not depend on the rows after it.
                    let out = d.forward_steps(&d.embed(fed)?, &mut state)?;
                    logits.push(d.logits(&out.hidden)?);
                    Ok::<_, NemotronError>((state.mamba_states(), out.inputs))
                })
                .map_err(replay_error)?;
        }
        let logits = Tensor::cat(&logits, 0)?;
        let argmax_tokens = (0..logits.dim(0)?)
            .map(|i| argmax(&logits.get(i)?))
            .collect::<Result<Vec<_>, _>>()?;
        let host = self.host_rows(&logits)?;
        debug_assert_eq!(argmax_tokens.len(), draft.len().max(1));
        *kv = NemotronDecodeState {
            verified: Some(Verified {
                backend_id: self.id,
                encoding_identity: Arc::clone(&encoding.identity),
                prompt_len,
                decoder: state,
                history,
            }),
        };
        Ok(VerifyOutput {
            argmax_tokens,
            logits: host,
        })
    }

    fn rollback_kv(&self, kv: &mut Self::KvCache, accepted_len: usize) -> Result<(), Self::Error> {
        let v = kv
            .verified
            .as_ref()
            .ok_or_else(|| NemotronError::InvalidState("rollback before verify_draft".into()))?;
        if v.backend_id != self.id {
            return Err(NemotronError::InvalidState(
                "decoder state was verified by a different backend instance".into(),
            ));
        }
        if accepted_len > v.history.len() {
            return Err(NemotronError::InvalidState(format!(
                "cannot roll back to {accepted_len} generated positions, {} are held",
                v.history.len()
            )));
        }
        if accepted_len == v.history.len() {
            return Ok(());
        }
        let d = self.decoder();
        let mut history = v.history.clone();
        history
            .rollback(accepted_len, |states, inputs| {
                *states = d.advance_mamba(states, inputs)?;
                Ok::<_, NemotronError>(())
            })
            .map_err(replay_error)?;
        let mut decoder = v.decoder.clone();
        decoder.restore(history.state().clone(), v.prompt_len + accepted_len)?;
        let v = kv.verified.as_mut().expect("checked above");
        v.history = history;
        v.decoder = decoder;
        Ok(())
    }

    fn decode_step(
        &self,
        encoding: &Self::AudioEncoding,
        kv: &mut Self::KvCache,
        input_token: TokenId,
    ) -> Result<StepOutput, Self::Error> {
        self.check_encoding(encoding)?;
        let v = kv
            .verified
            .as_mut()
            .ok_or_else(|| NemotronError::InvalidState("decode_step before verify_draft".into()))?;
        if !Arc::ptr_eq(&v.encoding_identity, &encoding.identity) {
            return Err(NemotronError::InvalidState(
                "decoder state was not verified with this audio encoding".into(),
            ));
        }
        self.check_ids(&[input_token])?;
        let d = self.decoder();
        let mut decoder = v.decoder.clone();
        let mut output = None;
        v.history
            .advance(|_| {
                let (logits, mut inputs) = d.forward_ids(&[input_token], &mut decoder)?;
                let token = argmax(&logits)?;
                let host = if self.config.return_logits {
                    Some(logits.to_dtype(DType::F32)?.to_vec1::<f32>()?)
                } else {
                    None
                };
                let input = inputs.pop().ok_or_else(|| {
                    NemotronError::InvalidState("step produced no replay input".into())
                })?;
                output = Some(StepOutput {
                    token,
                    logits: host,
                });
                Ok::<_, NemotronError>((decoder.mamba_states(), input))
            })
            .map_err(replay_error)?;
        v.decoder = decoder;
        Ok(output.expect("set by a successful transition"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_the_pinned_prompt() {
        let c = NemotronBackendConfig::default();
        assert_eq!(c.prompt_prefix.len() + c.prompt_suffix.len(), 51);
        assert_eq!(c.eos_token, 11);
        assert_eq!(c.max_audio_samples, 639_999);
        assert!(c.validate(131_072).is_ok());
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let ok = NemotronBackendConfig::default();
        let cases = [
            NemotronBackendConfig {
                prompt_prefix: vec![],
                ..ok.clone()
            },
            NemotronBackendConfig {
                prompt_suffix: vec![],
                ..ok.clone()
            },
            NemotronBackendConfig {
                eos_token: 131_072,
                ..ok.clone()
            },
            NemotronBackendConfig {
                max_audio_samples: MIN_SAMPLES - 1,
                ..ok.clone()
            },
            NemotronBackendConfig {
                max_audio_samples: MAX_SAMPLES + 1,
                ..ok.clone()
            },
            NemotronBackendConfig {
                max_generated_tokens: 0,
                ..ok.clone()
            },
        ];
        for c in cases {
            assert!(
                matches!(c.validate(131_072), Err(NemotronError::InvalidConfig(_))),
                "{c:?}"
            );
        }
        // Pinned prompt ids exceed a small vocabulary.
        assert!(ok.validate(40).is_err());
    }
}
