//! Whole-model loading and greedy decoding over the scalar primitives.
//!
//! [`NemotronTranscribeModel`] loads the frontend constants and the audio model (F32) and the
//! language model (BF16 for the pinned checkpoint) from one checkpoint directory, reading each
//! tensor once with a bounded positioned read. It builds the default prompt around the audio
//! embeddings, prefills it, and decodes greedily until the stop id. It is a reference driver,
//! not a [`devl_core::DevlBackend`].

use std::path::Path;

use candle_core::{DType, Device, Tensor};

use super::NemotronError;
use super::audio::{AudioOutput, NemotronAudioModel};
use super::config::{NemotronAudioConfig, NemotronTextConfig};
use super::decoder::{DecoderState, NemotronDecoder, StepInputs, argmax};
use super::frontend::{NemotronFeatures, NemotronFrontend};
use super::prompt::{EOS_TOKEN_ID, PROMPT_PREFIX_IDS, PROMPT_SUFFIX_IDS};
use super::weights::CheckpointIndex;

/// Result of [`NemotronTranscribeModel::greedy`].
#[derive(Debug, Clone)]
pub struct GreedyOutput {
    /// Generated ids, including the stop id when it was reached.
    pub ids: Vec<u32>,
    /// Prompt length `P`.
    pub prompt_len: usize,
    /// Largest minus second-largest logit at each generated position (F32 of model-dtype logits).
    pub top_two_margins: Vec<f32>,
    /// Audio model output.
    pub audio: AudioOutput,
}

/// Frontend, audio model, and language model of one checkpoint.
pub struct NemotronTranscribeModel {
    frontend: NemotronFrontend,
    audio: NemotronAudioModel,
    decoder: NemotronDecoder,
}

/// Largest minus second-largest value of a logits vector.
pub fn top_two_margin(logits: &Tensor) -> Result<f32, NemotronError> {
    let row = logits
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for v in row {
        if v > a {
            b = a;
            a = v;
        } else if v > b {
            b = v;
        }
    }
    Ok(a - b)
}

impl NemotronTranscribeModel {
    /// Load the pinned checkpoint from `checkpoint_dir` onto `device`, with the language model in
    /// `dtype` (BF16 for parity with the upstream reference).
    ///
    /// `config.json` is parsed and must describe the supported architecture. `model.safetensors`
    /// must have the pinned byte size.
    pub fn load(
        checkpoint_dir: &Path,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, NemotronError> {
        let config = std::fs::read_to_string(checkpoint_dir.join("config.json"))?;
        let audio_cfg = NemotronAudioConfig::from_config_json(&config)?;
        let text_cfg = NemotronTextConfig::from_config_json(&config)?;
        let index = CheckpointIndex::open_pinned(checkpoint_dir)?;
        Self::from_index(&index, &audio_cfg, &text_cfg, dtype, device)
    }

    /// Build from an open checkpoint index and parsed configurations.
    pub fn from_index(
        index: &CheckpointIndex,
        audio_cfg: &NemotronAudioConfig,
        text_cfg: &NemotronTextConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self, NemotronError> {
        let frontend = NemotronFrontend::from_checkpoint(index)?;
        let audio = NemotronAudioModel::load(audio_cfg, index, device)?;
        let decoder = NemotronDecoder::load(text_cfg, index, dtype, device)?;
        Self::from_parts(frontend, audio, decoder)
    }

    /// Assemble from loaded components.
    pub fn from_parts(
        frontend: NemotronFrontend,
        audio: NemotronAudioModel,
        decoder: NemotronDecoder,
    ) -> Result<Self, NemotronError> {
        if audio.config().output_size != decoder.config().hidden_size {
            return Err(NemotronError::InvalidConfig(format!(
                "audio output width {} differs from the decoder width {}",
                audio.config().output_size,
                decoder.config().hidden_size
            )));
        }
        if frontend.num_mel_bins() != audio.config().asr.num_mel_bins {
            return Err(NemotronError::InvalidConfig(
                "frontend and audio model mel bins differ".into(),
            ));
        }
        Ok(Self {
            frontend,
            audio,
            decoder,
        })
    }

    /// Log-mel frontend.
    pub fn frontend(&self) -> &NemotronFrontend {
        &self.frontend
    }

    /// Audio model.
    pub fn audio(&self) -> &NemotronAudioModel {
        &self.audio
    }

    /// Language model.
    pub fn decoder(&self) -> &NemotronDecoder {
        &self.decoder
    }

    /// Features and audio-model output of one clip.
    pub fn encode(&self, pcm: &[f32]) -> Result<(NemotronFeatures, AudioOutput), NemotronError> {
        let features = self.frontend.compute(pcm)?;
        let audio = self.audio.forward(&features)?;
        Ok((features, audio))
    }

    /// Prompt embeddings `[51 + audio_tokens, hidden]`: prefix, audio embeddings cast to the
    /// model dtype, suffix.
    pub fn prompt_embeddings(&self, audio: &AudioOutput) -> Result<Tensor, NemotronError> {
        let d = &self.decoder;
        let prefix = d.embed(&PROMPT_PREFIX_IDS)?;
        let suffix = d.embed(&PROMPT_SUFFIX_IDS)?;
        let audio = audio.embeds.to_device(d.device())?.to_dtype(d.dtype())?;
        Ok(Tensor::cat(&[&prefix, &audio, &suffix], 0)?)
    }

    /// Prefill the prompt; returns the state after `P` positions, the logits of the last prompt
    /// position, and the prompt's replay inputs.
    pub fn prefill(
        &self,
        audio: &AudioOutput,
    ) -> Result<(DecoderState, Tensor, Vec<StepInputs>), NemotronError> {
        let embeds = self.prompt_embeddings(audio)?;
        let mut state = self.decoder.new_state()?;
        let out = self.decoder.forward(&embeds, &mut state)?;
        let last = out.hidden.narrow(0, out.hidden.dim(0)? - 1, 1)?;
        Ok((state, self.decoder.logits(&last)?.squeeze(0)?, out.inputs))
    }

    /// Greedy transcription: prefill, then one recurrent step per token until the stop id or
    /// `max_new_tokens` ids.
    pub fn greedy(
        &self,
        pcm: &[f32],
        max_new_tokens: usize,
    ) -> Result<GreedyOutput, NemotronError> {
        let (_, audio) = self.encode(pcm)?;
        let (mut state, mut logits, _) = self.prefill(&audio)?;
        let prompt_len = state.len();
        let mut ids = Vec::new();
        let mut top_two_margins = Vec::new();
        while ids.len() < max_new_tokens {
            let id = argmax(&logits)?;
            top_two_margins.push(top_two_margin(&logits)?);
            ids.push(id);
            if id == EOS_TOKEN_ID || ids.len() == max_new_tokens {
                break;
            }
            logits = self.decoder.forward_ids(&[id], &mut state)?.0;
        }
        Ok(GreedyOutput {
            ids,
            prompt_len,
            top_two_margins,
            audio,
        })
    }
}
