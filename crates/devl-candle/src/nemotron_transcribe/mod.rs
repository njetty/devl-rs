//! Nemotron 3.5 Transcribe audio model and Nemotron-H decoder primitives.
//!
//! Model-specific building blocks for the pinned
//! `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` checkpoint (`docs/ARCHITECTURE.md` Section 8).
//! The scalar primitives are wired into the DEVL protocol by [`NemotronTranscribeBackend`]
//! ([`backend`]), which implements [`devl_core::DevlBackend`] with replay rollback on the scalar
//! path. Batching and server routing are not implemented.
//!
//! - [`weights`]: safetensors header index with bounded per-tensor reads, checkpoint name mapping.
//! - [`config`]: audio and language-model hyperparameters, single-chunk limits.
//! - [`frontend`]: pre-emphasis, centered STFT, BF16-rounded mel filters, log guard, padding.
//! - [`audio`]: ASR encoder, diarization encoder and head, speaker activity, projector.
//! - [`decoder`]: Nemotron-H blocks (Mamba-2, mixture of experts, attention), chunked prefill,
//!   single-token recurrent step, per-token replay inputs, and the decoder state.
//! - [`prompt`]: default transcription prompt ids around the audio placeholders.
//! - [`model`]: full-model loading and greedy decoding over the primitives above.
//! - [`backend`]: [`devl_core::DevlBackend`] adapter with [`devl_core::ReplayHistory`] rollback.
//!
//! Numerics follow the upstream Transformers 5.24.1 code path that produced the Section 8.12
//! reference: the audio model and projector in F32, the language model in BF16 with Mamba-2
//! `A_log`, `D`, and `dt_bias` rounded to BF16, the router in F32, and the Mamba-2 recurrent
//! state in F32. Bit-for-bit equality with the upstream CUDA kernels is not claimed.

pub mod audio;
pub mod backend;
pub mod config;
pub mod decoder;
pub mod frontend;
pub mod model;
pub mod prompt;
pub mod weights;

pub use audio::{
    AudioEncoder, AudioOutput, NemotronAudioModel, normalize_per_feature, speaker_embedding_table,
};
pub use backend::{
    DEFAULT_MAX_GENERATED_TOKENS, NemotronAudioEncoding, NemotronBackendConfig,
    NemotronDecodeState, NemotronTranscribeBackend,
};
pub use config::{
    AudioEncoderConfig, NemotronAudioConfig, NemotronTextConfig, TextBlockKind,
    encoder_frame_count, feature_frame_count, padded_feature_frames,
};
pub use decoder::{
    DecoderState, ForwardOutput, LayerState, MambaInputs, MambaState, NemotronDecoder, ROW_TILE,
    StepInputs, argmax,
};
pub use frontend::{MAX_SAMPLES, MIN_SAMPLES, NemotronFeatures, NemotronFrontend, SAMPLE_RATE_HZ};
pub use model::{GreedyOutput, NemotronTranscribeModel, top_two_margin};
pub use prompt::{AUDIO_TOKEN_ID, EOS_TOKEN_ID, PROMPT_PREFIX_IDS, PROMPT_SUFFIX_IDS, prompt_ids};
pub use weights::{CheckpointIndex, PINNED_WEIGHTS_SIZE, TensorInfo, WeightSource};

use thiserror::Error;

/// Errors from the Nemotron 3.5 Transcribe loader, audio model, and decoder.
#[derive(Debug, Error)]
pub enum NemotronError {
    /// Underlying Candle tensor or device error.
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),

    /// Filesystem error while reading checkpoint files.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// No PCM samples were supplied, or too few to form one feature frame.
    #[error("input audio has {samples} samples, at least {min_samples} are required")]
    AudioTooShort {
        /// Number of samples supplied.
        samples: usize,
        /// Minimum supported samples.
        min_samples: usize,
    },

    /// Input exceeds the single-chunk limit of the encoders.
    #[error(
        "input audio length {samples} exceeds the single-chunk maximum of {max_samples} samples"
    )]
    AudioTooLong {
        /// Number of samples supplied.
        samples: usize,
        /// Maximum supported samples.
        max_samples: usize,
    },

    /// A sample is not finite or lies outside `[-1.0, 1.0]`.
    #[error("invalid PCM sample {value} at index {index} (expected finite value in [-1.0, 1.0])")]
    InvalidSample {
        /// Index of the first offending sample.
        index: usize,
        /// Offending value.
        value: f32,
    },

    /// Decoder or audio-model input does not match the model or the state.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Decoder state operation outside the retained range.
    #[error("invalid decoder state: {0}")]
    InvalidState(String),

    /// Invalid or unsupported model configuration.
    #[error("invalid Nemotron configuration: {0}")]
    InvalidConfig(String),

    /// Checkpoint file is missing, malformed, or inconsistent.
    #[error("invalid Nemotron checkpoint: {0}")]
    InvalidCheckpoint(String),
}
