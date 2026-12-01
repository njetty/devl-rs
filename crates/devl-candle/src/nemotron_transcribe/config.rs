//! Hyperparameters of the pinned checkpoint and the frame arithmetic of the single-chunk path.
//!
//! Values come from `config.json` at the pinned revision (`text_config` and `audio_config`,
//! `docs/ARCHITECTURE.md` Section 8.3). [`NemotronTextConfig::from_config_json`] and
//! [`NemotronAudioConfig::from_config_json`] parse the file and reject options the Rust code does
//! not implement, so a different checkpoint fails at load time instead of computing silently.

use serde_json::Value;

use super::NemotronError;

/// Hop between feature frames in samples.
pub const HOP_LENGTH: usize = 160;
/// Spectrogram frames stacked into one encoder frame and one audio token.
pub const SUBSAMPLING_FACTOR: usize = 8;
/// Encoder frames of one attention chunk. Longer input needs chunking, which is not implemented.
pub const MAX_ENCODER_FRAMES: usize = 500;

/// Valid feature frames `F = floor(samples / 160)`.
pub fn feature_frame_count(samples: usize) -> usize {
    samples / HOP_LENGTH
}

/// Feature frames after padding: the centered STFT yields `F + 1` frames, the last one masked,
/// and the processor pads them with zeros to a multiple of 8.
pub fn padded_feature_frames(samples: usize) -> usize {
    (feature_frame_count(samples) + 1).next_multiple_of(SUBSAMPLING_FACTOR)
}

/// Audio tokens (valid encoder frames) `N = ceil(F / 8)`.
pub fn encoder_frame_count(samples: usize) -> usize {
    feature_frame_count(samples).div_ceil(SUBSAMPLING_FACTOR)
}

/// Settings of one bidirectional audio transformer (ASR encoder or diarization encoder).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioEncoderConfig {
    /// Model width.
    pub hidden_size: usize,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Attention heads per layer. Keys and values use the same count.
    pub num_heads: usize,
    /// Feed-forward width.
    pub intermediate_size: usize,
    /// Fraction of each head that is rotated.
    pub rotary_fraction: f64,
    /// RoPE base.
    pub rope_theta: f64,
    /// Whether queries and keys are LayerNorm-ed per head before the rotation.
    pub qk_norm: bool,
    /// Mel bins per feature frame.
    pub num_mel_bins: usize,
}

impl AudioEncoderConfig {
    /// Width of one attention head.
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Rotated dimensions of one head.
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim() as f64 * self.rotary_fraction) as usize
    }

    fn validate(&self, what: &str) -> Result<(), NemotronError> {
        let bad = |m: &str| Err(NemotronError::InvalidConfig(format!("{what}: {m}")));
        if self.num_heads == 0 || !self.hidden_size.is_multiple_of(self.num_heads) {
            return bad("hidden size must be a multiple of the head count");
        }
        let rot = self.rotary_dim();
        if rot == 0 || !rot.is_multiple_of(2) || rot > self.head_dim() {
            return bad("rotary dimension must be even and within the head");
        }
        if self.num_layers == 0 || self.intermediate_size == 0 || self.num_mel_bins == 0 {
            return bad("sizes must be nonzero");
        }
        Ok(())
    }
}

/// Audio model: ASR encoder, diarization model, speaker embedding, and projector.
#[derive(Debug, Clone, PartialEq)]
pub struct NemotronAudioConfig {
    /// Speech recognition encoder.
    pub asr: AudioEncoderConfig,
    /// Diarization encoder.
    pub diarization: AudioEncoderConfig,
    /// Width of the diarization head (`head_config.hidden_size`).
    pub diarization_head_size: usize,
    /// Speaker slots.
    pub num_speakers: usize,
    /// Speaker probability above which a slot is active.
    pub speaker_activity_threshold: f32,
    /// Output width of the projector (language-model hidden size).
    pub output_size: usize,
}

impl NemotronAudioConfig {
    /// Values of the pinned checkpoint.
    pub fn pinned() -> Self {
        Self {
            asr: AudioEncoderConfig {
                hidden_size: 1280,
                num_layers: 32,
                num_heads: 10,
                intermediate_size: 5120,
                rotary_fraction: 0.5,
                rope_theta: 10_000.0,
                qk_norm: true,
                num_mel_bins: 128,
            },
            diarization: AudioEncoderConfig {
                hidden_size: 512,
                num_layers: 31,
                num_heads: 8,
                intermediate_size: 2048,
                rotary_fraction: 1.0,
                rope_theta: 10_000.0,
                qk_norm: false,
                num_mel_bins: 128,
            },
            diarization_head_size: 192,
            num_speakers: 8,
            speaker_activity_threshold: 0.5,
            output_size: 2688,
        }
    }

    /// Validate internal consistency.
    pub fn validate(&self) -> Result<(), NemotronError> {
        self.asr.validate("asr encoder")?;
        self.diarization.validate("diarization encoder")?;
        if self.asr.num_mel_bins != self.diarization.num_mel_bins {
            return Err(NemotronError::InvalidConfig(
                "encoders must share the mel bin count".into(),
            ));
        }
        if self.num_speakers == 0 || self.diarization_head_size == 0 || self.output_size == 0 {
            return Err(NemotronError::InvalidConfig(
                "audio head sizes must be nonzero".into(),
            ));
        }
        if !self.asr.hidden_size.is_multiple_of(2) {
            return Err(NemotronError::InvalidConfig(
                "speaker embedding needs an even ASR width".into(),
            ));
        }
        Ok(())
    }

    /// Parse `audio_config` (and the projector width from `text_config.hidden_size`) from a
    /// checkpoint `config.json` string.
    pub fn from_config_json(json: &str) -> Result<Self, NemotronError> {
        let root = parse_root(json)?;
        let audio = section(&root, &["audio_config"])?;
        let asr = section(audio, &["asr_config"])?;
        let diar = section(audio, &["diarization_config"])?;
        let diar_audio = section(diar, &["audio_config"])?;
        let head = section(diar, &["head_config"])?;
        let text = section(&root, &["text_config"])?;
        let encoder = |v: &Value, what: &str, qk_norm: bool| -> Result<_, NemotronError> {
            expect_str(v, "hidden_act", "gelu", what)?;
            let rope = section(v, &["rope_parameters"])?;
            expect_str(rope, "rope_type", "default", what)?;
            if usize_field(v, "num_key_value_heads")? != usize_field(v, "num_attention_heads")? {
                return Err(NemotronError::InvalidConfig(format!(
                    "{what}: grouped key/value heads are not supported"
                )));
            }
            if usize_field(v, "subsampling_factor")? != SUBSAMPLING_FACTOR {
                return Err(NemotronError::InvalidConfig(format!(
                    "{what}: subsampling factor must be {SUBSAMPLING_FACTOR}"
                )));
            }
            Ok(AudioEncoderConfig {
                hidden_size: usize_field(v, "hidden_size")?,
                num_layers: usize_field(v, "num_hidden_layers")?,
                num_heads: usize_field(v, "num_attention_heads")?,
                intermediate_size: usize_field(v, "intermediate_size")?,
                rotary_fraction: f64_field(rope, "partial_rotary_factor")?,
                rope_theta: f64_field(rope, "rope_theta")?,
                qk_norm,
                num_mel_bins: usize_field(v, "num_mel_bins")?,
            })
        };
        let config = Self {
            // The ASR encoder normalizes queries and keys, the diarization encoder does not
            // (upstream `Nemotron3_5TranscribeAttention` versus `Nemotron3DiarizationAttention`).
            asr: encoder(asr, "asr_config", true)?,
            diarization: encoder(diar_audio, "diarization_config.audio_config", false)?,
            diarization_head_size: usize_field(head, "hidden_size")?,
            num_speakers: usize_field(head, "num_speakers")?,
            speaker_activity_threshold: f64_field(audio, "speaker_activity_threshold")? as f32,
            output_size: usize_field(text, "hidden_size")?,
        };
        if usize_field(head, "audio_hidden_size")? != config.diarization.hidden_size {
            return Err(NemotronError::InvalidConfig(
                "diarization head input width differs from the encoder width".into(),
            ));
        }
        if usize_field(diar, "chunk_length")? != MAX_ENCODER_FRAMES {
            return Err(NemotronError::InvalidConfig(format!(
                "diarization chunk length must be {MAX_ENCODER_FRAMES}"
            )));
        }
        config.validate()?;
        Ok(config)
    }
}

/// Mixer of one language-model block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextBlockKind {
    /// Mamba-2 mixer (`linear_attention`).
    Mamba,
    /// Routed and shared experts (`moe`).
    Moe,
    /// Causal grouped-query attention without positions (`full_attention`).
    Attention,
}

/// Nemotron-H language model hyperparameters.
#[derive(Debug, Clone, PartialEq)]
pub struct NemotronTextConfig {
    /// Model width.
    pub hidden_size: usize,
    /// Vocabulary size of the embedding and the head.
    pub vocab_size: usize,
    /// Mixer of each block, in order.
    pub blocks: Vec<TextBlockKind>,
    /// RMSNorm epsilon (block norms, final norm, gated norm).
    pub norm_eps: f64,
    /// Mamba-2 heads.
    pub mamba_num_heads: usize,
    /// Mamba-2 head width.
    pub mamba_head_dim: usize,
    /// Mamba-2 `B`/`C` groups.
    pub n_groups: usize,
    /// Mamba-2 state size per group.
    pub ssm_state_size: usize,
    /// Depthwise convolution kernel width.
    pub conv_kernel: usize,
    /// Chunk length of the chunked scan.
    pub chunk_size: usize,
    /// Lower clamp of `dt` in the chunked scan. Upstream does not clamp in the recurrent step.
    pub time_step_min: f64,
    /// Routed experts per MoE block.
    pub n_routed_experts: usize,
    /// Experts selected per token.
    pub num_experts_per_tok: usize,
    /// Routed expert width.
    pub moe_intermediate_size: usize,
    /// Shared expert width.
    pub shared_intermediate_size: usize,
    /// Scale applied to the renormalized routing weights.
    pub routed_scaling_factor: f64,
    /// Whether routing weights are renormalized over the selected experts.
    pub norm_topk_prob: bool,
    /// Attention query heads.
    pub num_attention_heads: usize,
    /// Attention key/value heads.
    pub num_key_value_heads: usize,
    /// Attention head width.
    pub head_dim: usize,
}

impl NemotronTextConfig {
    /// Values of the pinned checkpoint.
    pub fn pinned() -> Self {
        // `M` Mamba-2, `E` experts, `A` attention, as `text_config.layers_block_type`.
        let blocks = "MEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMEMAEMEMEMEME"
            .chars()
            .map(|c| match c {
                'M' => TextBlockKind::Mamba,
                'E' => TextBlockKind::Moe,
                _ => TextBlockKind::Attention,
            })
            .collect();
        Self {
            hidden_size: 2688,
            vocab_size: 131_072,
            blocks,
            norm_eps: 1e-5,
            mamba_num_heads: 64,
            mamba_head_dim: 64,
            n_groups: 8,
            ssm_state_size: 128,
            conv_kernel: 4,
            chunk_size: 128,
            time_step_min: 0.001,
            n_routed_experts: 128,
            num_experts_per_tok: 6,
            moe_intermediate_size: 1856,
            shared_intermediate_size: 3712,
            routed_scaling_factor: 2.5,
            norm_topk_prob: true,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
        }
    }

    /// Mamba-2 inner width (`heads * head_dim`).
    pub fn mamba_inner(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    /// Channels of the depthwise convolution (`x`, `B`, and `C`).
    pub fn conv_dim(&self) -> usize {
        self.mamba_inner() + 2 * self.n_groups * self.ssm_state_size
    }

    /// Output width of the Mamba-2 input projection (gate, `xBC`, `dt`).
    pub fn in_proj_dim(&self) -> usize {
        self.mamba_inner() + self.conv_dim() + self.mamba_num_heads
    }

    /// Validate internal consistency.
    pub fn validate(&self) -> Result<(), NemotronError> {
        let bad = |m: &str| Err(NemotronError::InvalidConfig(format!("text config: {m}")));
        if self.blocks.is_empty() || self.hidden_size == 0 || self.vocab_size == 0 {
            return bad("empty model");
        }
        if self.n_groups == 0 || !self.mamba_num_heads.is_multiple_of(self.n_groups) {
            return bad("Mamba heads must be a multiple of the group count");
        }
        if !self.mamba_inner().is_multiple_of(self.n_groups) {
            return bad("Mamba inner width must be a multiple of the group count");
        }
        if self.conv_kernel < 2 || self.chunk_size == 0 || self.ssm_state_size == 0 {
            return bad("convolution kernel, chunk size, and state size must be positive");
        }
        if self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            return bad("query heads must be a multiple of key/value heads");
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.n_routed_experts {
            return bad("experts per token must be within the routed expert count");
        }
        Ok(())
    }

    /// Parse `text_config` from a checkpoint `config.json` string.
    pub fn from_config_json(json: &str) -> Result<Self, NemotronError> {
        let root = parse_root(json)?;
        let text = section(&root, &["text_config"])?;
        let what = "text_config";
        expect_str(text, "mamba_hidden_act", "silu", what)?;
        expect_str(text, "mlp_hidden_act", "relu2", what)?;
        expect_str(text, "mamba_ssm_cache_dtype", "float32", what)?;
        for (name, want) in [
            ("use_conv_bias", true),
            ("mamba_proj_bias", false),
            ("use_bias", false),
            ("mlp_bias", false),
            ("attention_bias", false),
            ("tie_word_embeddings", false),
        ] {
            if text.get(name).and_then(Value::as_bool) != Some(want) {
                return Err(NemotronError::InvalidConfig(format!(
                    "{what}.{name} must be {want}"
                )));
            }
        }
        if !text.get("moe_latent_size").is_some_and(Value::is_null) {
            return Err(NemotronError::InvalidConfig(
                "MoE latent projections are not supported".into(),
            ));
        }
        if usize_field(text, "n_group")? != 1 || usize_field(text, "topk_group")? != 1 {
            return Err(NemotronError::InvalidConfig(
                "grouped expert routing is not supported".into(),
            ));
        }
        if usize_field(text, "n_shared_experts")? != 1 {
            return Err(NemotronError::InvalidConfig(
                "exactly one shared expert is supported".into(),
            ));
        }
        let blocks = text
            .get("layers_block_type")
            .and_then(Value::as_array)
            .ok_or_else(|| NemotronError::InvalidConfig("missing layers_block_type".into()))?
            .iter()
            .map(|v| match v.as_str() {
                Some("linear_attention") | Some("mamba") => Ok(TextBlockKind::Mamba),
                Some("moe") => Ok(TextBlockKind::Moe),
                Some("full_attention") | Some("attention") => Ok(TextBlockKind::Attention),
                other => Err(NemotronError::InvalidConfig(format!(
                    "unsupported block type {other:?}"
                ))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let config = Self {
            hidden_size: usize_field(text, "hidden_size")?,
            vocab_size: usize_field(text, "vocab_size")?,
            blocks,
            norm_eps: f64_field(text, "layer_norm_epsilon")?,
            mamba_num_heads: usize_field(text, "mamba_num_heads")?,
            mamba_head_dim: usize_field(text, "mamba_head_dim")?,
            n_groups: usize_field(text, "n_groups")?,
            ssm_state_size: usize_field(text, "ssm_state_size")?,
            conv_kernel: usize_field(text, "conv_kernel")?,
            chunk_size: usize_field(text, "chunk_size")?,
            time_step_min: f64_field(text, "time_step_min")?,
            n_routed_experts: usize_field(text, "n_routed_experts")?,
            num_experts_per_tok: usize_field(text, "num_experts_per_tok")?,
            moe_intermediate_size: usize_field(text, "moe_intermediate_size")?,
            shared_intermediate_size: usize_field(text, "moe_shared_expert_intermediate_size")?,
            routed_scaling_factor: f64_field(text, "routed_scaling_factor")?,
            norm_topk_prob: text
                .get("norm_topk_prob")
                .and_then(Value::as_bool)
                .ok_or_else(|| NemotronError::InvalidConfig("missing norm_topk_prob".into()))?,
            num_attention_heads: usize_field(text, "num_attention_heads")?,
            num_key_value_heads: usize_field(text, "num_key_value_heads")?,
            head_dim: usize_field(text, "head_dim")?,
        };
        config.validate()?;
        Ok(config)
    }
}

fn parse_root(json: &str) -> Result<Value, NemotronError> {
    serde_json::from_str(json)
        .map_err(|e| NemotronError::InvalidConfig(format!("config.json is not JSON: {e}")))
}

fn section<'a>(v: &'a Value, path: &[&str]) -> Result<&'a Value, NemotronError> {
    path.iter().try_fold(v, |v, key| {
        v.get(key)
            .filter(|v| v.is_object())
            .ok_or_else(|| NemotronError::InvalidConfig(format!("missing section {key}")))
    })
}

fn usize_field(v: &Value, name: &str) -> Result<usize, NemotronError> {
    v.get(name)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| NemotronError::InvalidConfig(format!("missing integer field {name}")))
}

fn f64_field(v: &Value, name: &str) -> Result<f64, NemotronError> {
    v.get(name)
        .and_then(Value::as_f64)
        .ok_or_else(|| NemotronError::InvalidConfig(format!("missing number field {name}")))
}

fn expect_str(v: &Value, name: &str, want: &str, what: &str) -> Result<(), NemotronError> {
    match v.get(name).and_then(Value::as_str) {
        Some(s) if s == want => Ok(()),
        other => Err(NemotronError::InvalidConfig(format!(
            "{what}.{name} is {other:?}, expected {want:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_arithmetic_matches_processor() {
        // Fixture of Section 8.11: 219040 samples, F = 1369, padded to 1376, N = 172.
        assert_eq!(feature_frame_count(219_040), 1369);
        assert_eq!(padded_feature_frames(219_040), 1376);
        assert_eq!(encoder_frame_count(219_040), 172);
        // F a multiple of 8: the masked STFT frame opens one more padded encoder frame.
        assert_eq!(feature_frame_count(1280), 8);
        assert_eq!(padded_feature_frames(1280), 16);
        assert_eq!(encoder_frame_count(1280), 1);
        assert_eq!(feature_frame_count(159), 0);
        assert_eq!(encoder_frame_count(160), 1);
        assert_eq!(padded_feature_frames(160), 8);
    }

    #[test]
    fn pinned_configs_are_consistent() {
        let text = NemotronTextConfig::pinned();
        text.validate().unwrap();
        assert_eq!(text.blocks.len(), 52);
        let count = |k| text.blocks.iter().filter(|b| **b == k).count();
        assert_eq!(count(TextBlockKind::Mamba), 23);
        assert_eq!(count(TextBlockKind::Moe), 23);
        assert_eq!(count(TextBlockKind::Attention), 6);
        assert_eq!(text.in_proj_dim(), 10_304);
        assert_eq!(text.conv_dim(), 6144);
        let audio = NemotronAudioConfig::pinned();
        audio.validate().unwrap();
        assert_eq!(audio.asr.head_dim(), 128);
        assert_eq!(audio.asr.rotary_dim(), 64);
        assert_eq!(audio.diarization.rotary_dim(), 64);
    }

    #[test]
    fn rejects_unsupported_text_options() {
        let json = r#"{"text_config":{"mamba_hidden_act":"gelu"}}"#;
        assert!(matches!(
            NemotronTextConfig::from_config_json(json),
            Err(NemotronError::InvalidConfig(_))
        ));
        assert!(NemotronTextConfig::from_config_json("not json").is_err());
        assert!(NemotronAudioConfig::from_config_json("{}").is_err());
    }
}
