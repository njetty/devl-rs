//! Deterministic tests of `NemotronTranscribeBackend` on a tiny model with pseudo-random weights.
//!
//! The tiny model has the block mix of the pinned checkpoint (Mamba-2, mixture of experts,
//! attention), a 4-bin frontend, and a two-layer audio model, all in CPU F32. The reference is
//! an offline greedy driver built directly on the decoder primitives (prompt prefill, then one
//! recurrent step per token), independent of the backend.
//!
//! Covered: empty draft, `k - 1` fed positions, the prompt-boundary checkpoint, rollback of
//! recurrent, convolution, and attention state to `P + accepted_len`, rejected suffixes,
//! verification rows that equal decode steps bit for bit and do not depend on the draft suffix,
//! bitwise replay of verification- and step-recorded inputs, unchanged state on every error, encoding binding,
//! audio bounds, and production `DevlSession` runs (streaming drafts, seeded rejected suffix,
//! empty draft, reset, interleaved sessions).

mod nemotron_common;

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use devl_candle::nemotron_transcribe::frontend::{NUM_FREQUENCY_BINS, symmetric_hann_bf16};
use devl_candle::nemotron_transcribe::{
    AudioEncoderConfig, DecoderState, LayerState, MAX_SAMPLES, NemotronAudioConfig,
    NemotronAudioModel, NemotronBackendConfig, NemotronDecodeState, NemotronDecoder, NemotronError,
    NemotronFrontend, NemotronTextConfig, NemotronTranscribeBackend, NemotronTranscribeModel,
    ROW_TILE, TextBlockKind, argmax,
};
use devl_core::{DevlBackend, DevlSession, SessionConfig, TokenId};
use nemotron_common::Probe;

const PREFIX: [u32; 3] = [1, 2, 3];
const SUFFIX: [u32; 2] = [4, 5];
const EOS: u32 = 18;
const MAX_TOKENS: usize = 12;

fn values(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn text_config() -> NemotronTextConfig {
    use TextBlockKind::{Attention, Mamba, Moe};
    NemotronTextConfig {
        hidden_size: 16,
        vocab_size: 40,
        blocks: vec![Mamba, Moe, Attention, Mamba, Moe, Attention],
        norm_eps: 1e-5,
        mamba_num_heads: 4,
        mamba_head_dim: 4,
        n_groups: 2,
        ssm_state_size: 8,
        conv_kernel: 4,
        chunk_size: 4,
        time_step_min: 0.001,
        n_routed_experts: 6,
        num_experts_per_tok: 2,
        moe_intermediate_size: 8,
        shared_intermediate_size: 12,
        routed_scaling_factor: 2.5,
        norm_topk_prob: true,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
    }
}

fn audio_config() -> NemotronAudioConfig {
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
        output_size: 16,
    }
}

struct Weights {
    map: HashMap<String, Tensor>,
    seed: u64,
}

impl Weights {
    fn put(&mut self, name: impl Into<String>, shape: &[usize], scale: f32, offset: f32) {
        self.seed += 1;
        let len = shape.iter().product();
        let data = values(self.seed, len, scale)
            .into_iter()
            .map(|v| v + offset)
            .collect();
        self.map.insert(
            name.into(),
            Tensor::from_vec(data, shape, &Device::Cpu).unwrap(),
        );
    }

    fn layer_norm(&mut self, prefix: &str, size: usize) {
        self.put(format!("{prefix}.weight"), &[size], 0.2, 1.0);
        self.put(format!("{prefix}.bias"), &[size], 0.1, 0.0);
    }

    fn audio_encoder(&mut self, cfg: &AudioEncoderConfig, p: &str) {
        let h = cfg.hidden_size;
        self.put(
            format!("{p}.pre_encode.proj.weight"),
            &[h, 8 * cfg.num_mel_bins],
            0.3,
            0.0,
        );
        self.layer_norm(&format!("{p}.embed_norm"), h);
        self.layer_norm(&format!("{p}.final_norm"), h);
        for i in 0..cfg.num_layers {
            let l = format!("{p}.layers.{i}");
            self.layer_norm(&format!("{l}.norm1"), h);
            self.layer_norm(&format!("{l}.norm2"), h);
            if cfg.qk_norm {
                self.layer_norm(&format!("{l}.attn.q_norm"), cfg.head_dim());
                self.layer_norm(&format!("{l}.attn.k_norm"), cfg.head_dim());
            }
            self.put(format!("{l}.attn.w_qkv.weight"), &[3 * h, h], 0.3, 0.0);
            self.put(format!("{l}.attn.out_proj.weight"), &[h, h], 0.3, 0.0);
            self.put(format!("{l}.attn.out_proj.bias"), &[h], 0.1, 0.0);
            let i_ = cfg.intermediate_size;
            self.put(format!("{l}.ffn.net.0.weight"), &[i_, h], 0.3, 0.0);
            self.put(format!("{l}.ffn.net.0.bias"), &[i_], 0.1, 0.0);
            self.put(format!("{l}.ffn.net.3.weight"), &[h, i_], 0.3, 0.0);
            self.put(format!("{l}.ffn.net.3.bias"), &[h], 0.1, 0.0);
        }
    }

    fn audio(&mut self, cfg: &NemotronAudioConfig) {
        self.audio_encoder(&cfg.asr, "perception.encoder.asr_encoder");
        self.audio_encoder(
            &cfg.diarization,
            "perception.encoder.diarization_model.encoder",
        );
        let p = "perception.encoder.diarization_model.sortformer_modules";
        let (hs, dh, spk) = (
            cfg.diarization_head_size,
            cfg.diarization.hidden_size,
            cfg.num_speakers,
        );
        self.put(format!("{p}.encoder_proj.weight"), &[hs, dh], 0.3, 0.0);
        self.put(format!("{p}.encoder_proj.bias"), &[hs], 0.1, 0.0);
        self.put(
            format!("{p}.subpixel_upsample.weight"),
            &[hs * 8, hs, 3],
            0.3,
            0.0,
        );
        self.put(format!("{p}.subpixel_upsample.bias"), &[hs * 8], 0.1, 0.0);
        self.put(
            format!("{p}.first_hidden_to_hidden.weight"),
            &[hs, hs],
            0.3,
            0.0,
        );
        self.put(format!("{p}.first_hidden_to_hidden.bias"), &[hs], 0.1, 0.0);
        self.put(
            format!("{p}.single_hidden_to_spks.weight"),
            &[spk, hs],
            0.3,
            0.0,
        );
        self.put(format!("{p}.single_hidden_to_spks.bias"), &[spk], 0.1, 0.0);
        self.layer_norm("perception.encoder.diar_norm", spk);
        self.layer_norm("perception.encoder.asr_norm", cfg.asr.hidden_size);
        self.put(
            "perception.proj.weight",
            &[cfg.output_size, cfg.asr.hidden_size],
            0.3,
            0.0,
        );
        self.put("perception.proj.bias", &[cfg.output_size], 0.1, 0.0);
    }

    fn text(&mut self, cfg: &NemotronTextConfig) {
        let h = cfg.hidden_size;
        self.put(
            "llm.model.embed_tokens.weight",
            &[cfg.vocab_size, h],
            1.0,
            0.0,
        );
        self.put("llm.model.norm.weight", &[h], 0.2, 1.0);
        self.put("llm.lm_head.weight", &[cfg.vocab_size, h], 0.5, 0.0);
        for (i, kind) in cfg.blocks.iter().enumerate() {
            let b = format!("llm.model.layers.{i}");
            let m = format!("{b}.mixer");
            self.put(format!("{b}.norm.weight"), &[h], 0.2, 1.0);
            match kind {
                TextBlockKind::Mamba => {
                    let heads = cfg.mamba_num_heads;
                    self.put(
                        format!("{m}.in_proj.weight"),
                        &[cfg.in_proj_dim(), h],
                        0.3,
                        0.0,
                    );
                    self.put(
                        format!("{m}.conv1d.weight"),
                        &[cfg.conv_dim(), 1, cfg.conv_kernel],
                        0.5,
                        0.0,
                    );
                    self.put(format!("{m}.conv1d.bias"), &[cfg.conv_dim()], 0.1, 0.0);
                    self.put(format!("{m}._fp32_params.A_log"), &[heads], 0.5, 0.0);
                    self.put(format!("{m}._fp32_params.D"), &[heads], 0.5, 1.0);
                    self.put(format!("{m}._fp32_params.dt_bias"), &[heads], 0.5, 0.0);
                    self.put(format!("{m}.norm.weight"), &[cfg.mamba_inner()], 0.2, 1.0);
                    self.put(
                        format!("{m}.out_proj.weight"),
                        &[h, cfg.mamba_inner()],
                        0.3,
                        0.0,
                    );
                }
                TextBlockKind::Moe => {
                    let (e, inter) = (cfg.n_routed_experts, cfg.moe_intermediate_size);
                    self.put(format!("{m}.gate.weight"), &[e, h], 0.5, 0.0);
                    self.put(format!("{m}.gate.e_score_correction_bias"), &[e], 0.1, 0.0);
                    self.put(
                        format!("{m}.experts.gate_and_up_projs"),
                        &[e, h, inter],
                        0.4,
                        0.0,
                    );
                    self.put(format!("{m}.experts.down_projs"), &[e, inter, h], 0.4, 0.0);
                    self.put(
                        format!("{m}.shared_experts.up_proj.weight"),
                        &[cfg.shared_intermediate_size, h],
                        0.4,
                        0.0,
                    );
                    self.put(
                        format!("{m}.shared_experts.down_proj.weight"),
                        &[h, cfg.shared_intermediate_size],
                        0.4,
                        0.0,
                    );
                }
                TextBlockKind::Attention => {
                    let (nh, nkv, hd) = (
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    );
                    self.put(format!("{m}.q_proj.weight"), &[nh * hd, h], 0.4, 0.0);
                    self.put(format!("{m}.k_proj.weight"), &[nkv * hd, h], 0.4, 0.0);
                    self.put(format!("{m}.v_proj.weight"), &[nkv * hd, h], 0.4, 0.0);
                    self.put(format!("{m}.o_proj.weight"), &[h, nh * hd], 0.4, 0.0);
                }
            }
        }
    }
}

fn frontend() -> NemotronFrontend {
    // Synthetic rectangular filters over four frequency bands.
    let bins = 4;
    let mut filters = vec![0.0f32; bins * NUM_FREQUENCY_BINS];
    for b in 0..bins {
        for k in 0..NUM_FREQUENCY_BINS {
            if k / 64 == b {
                filters[b * NUM_FREQUENCY_BINS + k] = 1.0 / 64.0;
            }
        }
    }
    NemotronFrontend::new(bins, filters, &symmetric_hann_bf16().unwrap()).unwrap()
}

fn model() -> NemotronTranscribeModel {
    let (acfg, tcfg) = (audio_config(), text_config());
    let mut w = Weights {
        map: HashMap::new(),
        seed: 0,
    };
    w.audio(&acfg);
    w.text(&tcfg);
    let audio = NemotronAudioModel::load(&acfg, &w.map, &Device::Cpu).unwrap();
    let decoder = NemotronDecoder::load(&tcfg, &w.map, DType::F32, &Device::Cpu).unwrap();
    NemotronTranscribeModel::from_parts(frontend(), audio, decoder).unwrap()
}

fn config() -> NemotronBackendConfig {
    NemotronBackendConfig {
        prompt_prefix: PREFIX.to_vec(),
        prompt_suffix: SUFFIX.to_vec(),
        eos_token: EOS,
        max_generated_tokens: 32,
        ..NemotronBackendConfig::default()
    }
}

fn backend() -> NemotronTranscribeBackend {
    NemotronTranscribeBackend::new(model(), config()).unwrap()
}

/// Deterministic test clip: a sum of two tones with a slow amplitude ramp and noise.
fn clip(samples: usize, seed: u64) -> Vec<f32> {
    let noise = values(seed, samples, 0.05);
    let (f1, f2) = (180.0 + 40.0 * seed as f32, 1_250.0 + 90.0 * seed as f32);
    (0..samples)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let amp = 0.2 + 0.5 * (i as f32 / samples as f32);
            let two_pi = 2.0 * std::f32::consts::PI;
            (amp * (0.6 * (two_pi * f1 * t).sin() + 0.3 * (two_pi * f2 * t).sin()) + noise[i])
                .clamp(-1.0, 1.0)
        })
        .collect()
}

/// Offline greedy on the decoder primitives: prompt prefill, then one recurrent step per token.
/// Returns the ids, the state after the prompt, and the state after each fed token.
struct Offline {
    ids: Vec<TokenId>,
    prompt_state: DecoderState,
    stepped: Vec<DecoderState>,
}

fn offline(m: &NemotronTranscribeModel, pcm: &[f32], max_tokens: usize) -> Offline {
    let d = m.decoder();
    let (_, audio) = m.encode(pcm).unwrap();
    let embeds = Tensor::cat(
        &[
            &d.embed(&PREFIX).unwrap(),
            &audio.embeds.to_dtype(d.dtype()).unwrap(),
            &d.embed(&SUFFIX).unwrap(),
        ],
        0,
    )
    .unwrap();
    let mut state = d.new_state().unwrap();
    let out = d.forward(&embeds, &mut state).unwrap();
    let last = out
        .hidden
        .narrow(0, out.hidden.dim(0).unwrap() - 1, 1)
        .unwrap();
    let mut logits = d.logits(&last).unwrap().squeeze(0).unwrap();
    let prompt_state = state.clone();
    let mut ids = Vec::new();
    let mut stepped = Vec::new();
    loop {
        let id = argmax(&logits).unwrap();
        ids.push(id);
        if id == EOS || ids.len() == max_tokens {
            break;
        }
        logits = d.forward_ids(&[id], &mut state).unwrap().0;
        stepped.push(state.clone());
    }
    Offline {
        ids,
        prompt_state,
        stepped,
    }
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// Bitwise fingerprint of a decoder state: length plus every tensor's bits, in block order.
fn fingerprint(s: &DecoderState) -> (usize, Vec<Vec<u32>>) {
    let mut out = Vec::new();
    for l in s.layers() {
        match l {
            LayerState::Mamba(m) => {
                out.push(bits(&m.conv));
                out.push(bits(&m.ssm));
            }
            LayerState::Attention(Some((k, v))) => {
                out.push(bits(k));
                out.push(bits(v));
            }
            LayerState::Attention(None) => out.push(Vec::new()),
            LayerState::Moe => {}
        }
    }
    (s.len(), out)
}

/// Prompt length, generated length, retained inputs, and the decoder state fingerprint.
type KvFingerprint = (usize, usize, usize, (usize, Vec<Vec<u32>>));

fn kv_fingerprint(kv: &NemotronDecodeState) -> Option<KvFingerprint> {
    kv.decoder_state().map(|s| {
        (
            kv.prompt_len(),
            kv.generated_len(),
            kv.retained_inputs(),
            fingerprint(s),
        )
    })
}

/// Attention key/value lengths of every attention block.
fn attention_lens(s: &DecoderState) -> Vec<usize> {
    s.layers()
        .iter()
        .filter_map(|l| match l {
            LayerState::Attention(Some((k, v))) => {
                assert_eq!(k.dims()[1], v.dims()[1]);
                Some(k.dims()[1])
            }
            LayerState::Attention(None) => Some(0),
            _ => None,
        })
        .collect()
}

/// Drive the backend directly from a verified state: resume from `seed`, as `devl-core` does.
fn resume(
    b: &NemotronTranscribeBackend,
    enc: &devl_candle::nemotron_transcribe::NemotronAudioEncoding,
    kv: &mut NemotronDecodeState,
    mut tokens: Vec<TokenId>,
) -> Vec<TokenId> {
    while *tokens.last().unwrap() != EOS && tokens.len() < MAX_TOKENS {
        let step = b.decode_step(enc, kv, *tokens.last().unwrap()).unwrap();
        tokens.push(step.token);
    }
    tokens
}

fn session_config(promotion: bool) -> SessionConfig {
    SessionConfig {
        max_tokens: MAX_TOKENS,
        enable_checkpoint_promotion: promotion,
    }
}

#[test]
fn fixture_produces_a_nontrivial_offline_transcript() {
    let m = model();
    for seed in [1, 2, 3] {
        let o = offline(&m, &clip(4_000, seed), MAX_TOKENS);
        eprintln!("clip {seed}: offline ids {:?}", o.ids);
        // Long enough that drafts, rejected suffixes, and rollbacks have room.
        assert!(o.ids.len() >= 6, "{:?}", o.ids);
        assert_eq!(o.stepped.len(), o.ids.len() - 1);
    }
}

#[test]
fn empty_draft_feeds_nothing_and_matches_the_offline_prefill() {
    let b = backend();
    let pcm = clip(4_000, 1);
    let o = offline(b.model(), &pcm, MAX_TOKENS);
    let enc = b.encode_audio(&pcm, None).unwrap();
    assert_eq!(
        enc.prompt_len(),
        PREFIX.len() + enc.audio_tokens() + SUFFIX.len()
    );
    assert_eq!(enc.samples(), pcm.len());
    let mut kv = b.new_kv_cache().unwrap();
    assert!(!kv.is_verified());
    let out = b.verify_draft(&enc, &mut kv, &[]).unwrap();
    assert_eq!(out.argmax_tokens, vec![o.ids[0]]);
    assert!(out.logits.is_none());
    assert_eq!(kv.prompt_len(), enc.prompt_len());
    assert_eq!(kv.generated_len(), 0);
    assert_eq!(kv.retained_inputs(), 0);
    assert_eq!(
        fingerprint(kv.decoder_state().unwrap()),
        fingerprint(&o.prompt_state)
    );
    // Rolling back to 0 on an empty history is a no-op.
    b.rollback_kv(&mut kv, 0).unwrap();
    assert_eq!(
        fingerprint(kv.decoder_state().unwrap()),
        fingerprint(&o.prompt_state)
    );
    // Offline decoding through the backend: one step per token from the empty-draft state.
    let tokens = resume(&b, &enc, &mut kv, vec![out.argmax_tokens[0]]);
    assert_eq!(tokens, o.ids);
}

#[test]
fn verification_feeds_k_minus_one_and_rollback_restores_the_prompt_boundary() {
    let b = backend();
    let pcm = clip(4_000, 1);
    let o = offline(b.model(), &pcm, MAX_TOKENS);
    let enc = b.encode_audio(&pcm, None).unwrap();
    let p = enc.prompt_len();
    for k in 1..=5 {
        let mut kv = b.new_kv_cache().unwrap();
        let out = b.verify_draft(&enc, &mut kv, &o.ids[..k]).unwrap();
        assert_eq!(out.argmax_tokens.len(), k);
        assert_eq!(out.argmax_tokens, o.ids[..k], "k = {k}");
        assert_eq!(kv.generated_len(), k - 1);
        assert_eq!(kv.retained_inputs(), k - 1);
        let state = kv.decoder_state().unwrap();
        assert_eq!(state.len(), p + k - 1);
        assert!(attention_lens(state).iter().all(|&n| n == p + k - 1));
        // The checkpoint is the offline state at P, bit for bit.
        let checkpoint: Vec<_> = kv.checkpoint_states().unwrap().to_vec();
        let prompt_mamba = o.prompt_state.mamba_states();
        assert_eq!(checkpoint.len(), prompt_mamba.len());
        for (c, r) in checkpoint.iter().zip(&prompt_mamba) {
            assert_eq!(bits(&c.conv), bits(&r.conv));
            assert_eq!(bits(&c.ssm), bits(&r.ssm));
        }
        b.rollback_kv(&mut kv, 0).unwrap();
        assert_eq!(kv.generated_len(), 0);
        assert_eq!(
            fingerprint(kv.decoder_state().unwrap()),
            fingerprint(&o.prompt_state),
            "k = {k}"
        );
    }
}

#[test]
fn rejected_suffix_rolls_back_all_state_and_resumes_offline_greedy() {
    let b = backend();
    let pcm = clip(4_000, 2);
    let o = offline(b.model(), &pcm, MAX_TOKENS);
    let enc = b.encode_audio(&pcm, None).unwrap();
    let p = enc.prompt_len();
    let accepted = 3;
    let wrong = (o.ids[accepted] + 1) % 40;
    let mut draft = o.ids[..accepted].to_vec();
    draft.extend([wrong, (wrong + 5) % 40, (wrong + 9) % 40]);
    let mut kv = b.new_kv_cache().unwrap();
    let out = b.verify_draft(&enc, &mut kv, &draft).unwrap();
    assert_eq!(out.argmax_tokens[..=accepted], o.ids[..=accepted]);
    assert_eq!(kv.generated_len(), draft.len() - 1);

    b.rollback_kv(&mut kv, accepted).unwrap();
    assert_eq!(kv.generated_len(), accepted);
    assert_eq!(kv.retained_inputs(), accepted);
    let state = kv.decoder_state().unwrap();
    assert_eq!(state.len(), p + accepted);
    assert!(attention_lens(state).iter().all(|&n| n == p + accepted));
    // Verification computes each position as a decode step does, so its recorded rows replay to
    // the stepped offline state bit for bit.
    assert_eq!(fingerprint(state), fingerprint(&o.stepped[accepted - 1]));

    let mut seeded = o.ids[..accepted].to_vec();
    seeded.push(out.argmax_tokens[accepted]);
    assert_eq!(resume(&b, &enc, &mut kv, seeded), o.ids);
}

#[test]
fn verification_rows_equal_decode_steps_and_ignore_the_draft_suffix() {
    let b = NemotronTranscribeBackend::new(
        model(),
        NemotronBackendConfig {
            max_generated_tokens: 3 * ROW_TILE,
            return_logits: true,
            ..config()
        },
    )
    .unwrap();
    let pcm = clip(4_000, 2);
    let enc = b.encode_audio(&pcm, None).unwrap();
    let p = enc.prompt_len();
    // Long enough to span several row tiles; ids need not be a plausible transcript.
    let draft: Vec<TokenId> = values(7, 2 * ROW_TILE + 3, 1.0)
        .iter()
        .map(|v| ((v + 1.0) * 19.99) as TokenId)
        .collect();
    let k = draft.len();
    let verify = |d: &[TokenId]| {
        let mut kv = b.new_kv_cache().unwrap();
        let out = b.verify_draft(&enc, &mut kv, d).unwrap();
        (out.argmax_tokens, out.logits.unwrap(), kv)
    };
    let row_bits = |rows: &[Vec<f32>]| -> Vec<Vec<u32>> {
        rows.iter()
            .map(|r| r.iter().map(|v| v.to_bits()).collect())
            .collect()
    };
    let (argmax, logits, mut kv) = verify(&draft);
    assert_eq!(argmax.len(), k);

    // Drafts that share a prefix and differ after it, with equal and different lengths, give
    // the same rows over the shared prefix (row i depends on draft[..i] only).
    for (split, len) in [
        (3, k),
        (ROW_TILE, k),
        (ROW_TILE + 2, k),
        (5, ROW_TILE + 1),
        (9, 12),
    ] {
        let mut other = draft[..len].to_vec();
        for (i, t) in other.iter_mut().enumerate().skip(split) {
            *t = (*t + 1 + i as TokenId % 3) % 40;
        }
        let (a, l, _) = verify(&other);
        assert_eq!(a.len(), len);
        assert_eq!(a[..=split], argmax[..=split], "split {split}, len {len}");
        assert_eq!(
            row_bits(&l[..=split]),
            row_bits(&logits[..=split]),
            "split {split}, len {len}"
        );
    }

    // Each verification row equals the decode step that feeds the same ids, bit for bit.
    let mut stepped_kv = b.new_kv_cache().unwrap();
    let first = b.verify_draft(&enc, &mut stepped_kv, &draft[..1]).unwrap();
    let mut step_rows = first.logits.unwrap();
    let mut step_states = vec![fingerprint(stepped_kv.decoder_state().unwrap())];
    for &t in &draft[..k - 1] {
        step_rows.push(
            b.decode_step(&enc, &mut stepped_kv, t)
                .unwrap()
                .logits
                .unwrap(),
        );
        step_states.push(fingerprint(stepped_kv.decoder_state().unwrap()));
    }
    assert_eq!(row_bits(&logits), row_bits(&step_rows));
    assert_eq!(fingerprint(kv.decoder_state().unwrap()), step_states[k - 1]);
    // Rows recorded by the verification replay to the stepped states bit for bit.
    for m in [k - 2, ROW_TILE + 1, ROW_TILE, ROW_TILE - 1, 3, 0] {
        b.rollback_kv(&mut kv, m).unwrap();
        let state = kv.decoder_state().unwrap();
        assert_eq!(state.len(), p + m);
        assert_eq!(fingerprint(state), step_states[m], "m = {m}");
    }
}

#[test]
fn step_recorded_inputs_replay_bit_for_bit() {
    let b = backend();
    let pcm = clip(4_000, 3);
    let o = offline(b.model(), &pcm, MAX_TOKENS);
    let enc = b.encode_audio(&pcm, None).unwrap();
    let mut kv = b.new_kv_cache().unwrap();
    // k = 1 feeds nothing; every later position comes from decode_step.
    b.verify_draft(&enc, &mut kv, &o.ids[..1]).unwrap();
    for &t in &o.ids[..5] {
        b.decode_step(&enc, &mut kv, t).unwrap();
    }
    assert_eq!(
        fingerprint(kv.decoder_state().unwrap()),
        fingerprint(&o.stepped[4])
    );
    for m in (1..5).rev() {
        b.rollback_kv(&mut kv, m).unwrap();
        assert_eq!(
            fingerprint(kv.decoder_state().unwrap()),
            fingerprint(&o.stepped[m - 1]),
            "m = {m}"
        );
    }
    // A branch after rollback, then rollback below the branch point again.
    b.decode_step(&enc, &mut kv, 9).unwrap();
    b.decode_step(&enc, &mut kv, 17).unwrap();
    assert_eq!(kv.generated_len(), 3);
    b.rollback_kv(&mut kv, 1).unwrap();
    assert_eq!(
        fingerprint(kv.decoder_state().unwrap()),
        fingerprint(&o.stepped[0])
    );
    assert_eq!(resume(&b, &enc, &mut kv, o.ids[..2].to_vec()), o.ids);
}

#[test]
fn errors_leave_the_decoder_state_unchanged() {
    let b = backend();
    let other = backend();
    let pcm = clip(4_000, 1);
    let o = offline(b.model(), &pcm, MAX_TOKENS);
    let enc = b.encode_audio(&pcm, None).unwrap();
    let enc_again = b.encode_audio(&pcm, None).unwrap();
    let foreign = other.encode_audio(&pcm, None).unwrap();

    // Before verification.
    let mut kv = b.new_kv_cache().unwrap();
    assert!(matches!(
        b.rollback_kv(&mut kv, 0),
        Err(NemotronError::InvalidState(_))
    ));
    assert!(matches!(
        b.decode_step(&enc, &mut kv, o.ids[0]),
        Err(NemotronError::InvalidState(_))
    ));
    assert!(!kv.is_verified());

    b.verify_draft(&enc, &mut kv, &o.ids[..4]).unwrap();
    let before = kv_fingerprint(&kv);
    let unchanged = |kv: &NemotronDecodeState| assert_eq!(kv_fingerprint(kv), before);

    assert!(matches!(
        other.rollback_kv(&mut kv, 1),
        Err(NemotronError::InvalidState(_))
    ));
    unchanged(&kv);
    assert!(b.rollback_kv(&mut kv, 4).is_err());
    unchanged(&kv);
    assert!(matches!(
        b.decode_step(&enc, &mut kv, 40),
        Err(NemotronError::InvalidInput(_))
    ));
    unchanged(&kv);
    // An equal encoding that is not the one this state was verified with.
    assert!(matches!(
        b.decode_step(&enc_again, &mut kv, o.ids[3]),
        Err(NemotronError::InvalidState(_))
    ));
    unchanged(&kv);
    assert!(matches!(
        b.decode_step(&foreign, &mut kv, o.ids[3]),
        Err(NemotronError::InvalidState(_))
    ));
    unchanged(&kv);
    assert!(matches!(
        b.verify_draft(&foreign, &mut kv, &[]),
        Err(NemotronError::InvalidState(_))
    ));
    unchanged(&kv);
    assert!(matches!(
        b.verify_draft(&enc, &mut kv, &[1, 2, 40, 3]),
        Err(NemotronError::InvalidInput(_))
    ));
    unchanged(&kv);
    // The last draft id is never fed, so it is not checked against the vocabulary.
    let mut probe_kv = b.new_kv_cache().unwrap();
    assert_eq!(
        b.verify_draft(&enc, &mut probe_kv, &[o.ids[0], 99])
            .unwrap()
            .argmax_tokens
            .len(),
        2
    );

    // The state still works after the rejected calls.
    b.rollback_kv(&mut kv, 3).unwrap();
    assert_eq!(resume(&b, &enc, &mut kv, o.ids[..4].to_vec()), o.ids);
}

#[test]
fn replay_capacity_bounds_fed_positions() {
    let small = NemotronTranscribeBackend::new(
        model(),
        NemotronBackendConfig {
            max_generated_tokens: 3,
            ..config()
        },
    )
    .unwrap();
    let pcm = clip(4_000, 1);
    let o = offline(small.model(), &pcm, MAX_TOKENS);
    let enc = small.encode_audio(&pcm, None).unwrap();
    let mut kv = small.new_kv_cache().unwrap();
    // k = 5 feeds 4 positions, one more than the capacity.
    assert!(matches!(
        small.verify_draft(&enc, &mut kv, &o.ids[..5]),
        Err(NemotronError::InvalidInput(_))
    ));
    assert!(!kv.is_verified());
    small.verify_draft(&enc, &mut kv, &o.ids[..4]).unwrap();
    let before = kv_fingerprint(&kv);
    assert!(matches!(
        small.decode_step(&enc, &mut kv, o.ids[3]),
        Err(NemotronError::InvalidState(_))
    ));
    assert_eq!(kv_fingerprint(&kv), before);
    small.rollback_kv(&mut kv, 2).unwrap();
    small.decode_step(&enc, &mut kv, o.ids[2]).unwrap();
    assert_eq!(kv.generated_len(), 3);
}

#[test]
fn audio_bounds_are_validated() {
    let b = backend();
    assert!(matches!(
        b.encode_audio(&[0.1; 159], None),
        Err(NemotronError::AudioTooShort { .. })
    ));
    assert!(b.encode_audio(&[0.1; 160], None).is_ok());
    assert!(matches!(
        b.encode_audio(&vec![0.0; MAX_SAMPLES + 1], None),
        Err(NemotronError::AudioTooLong { .. })
    ));
    let mut pcm = clip(1_600, 1);
    pcm[7] = f32::NAN;
    assert!(matches!(
        b.encode_audio(&pcm, None),
        Err(NemotronError::InvalidSample { index: 7, .. })
    ));
    pcm[7] = 1.5;
    assert!(matches!(
        b.encode_audio(&pcm, None),
        Err(NemotronError::InvalidSample { index: 7, .. })
    ));
    let capped = NemotronTranscribeBackend::new(
        model(),
        NemotronBackendConfig {
            max_audio_samples: 1_000,
            ..config()
        },
    )
    .unwrap();
    assert!(matches!(
        capped.encode_audio(&clip(1_001, 1), None),
        Err(NemotronError::AudioTooLong {
            samples: 1_001,
            max_samples: 1_000
        })
    ));
    assert!(NemotronTranscribeBackend::new(model(), NemotronBackendConfig::default()).is_err());
}

#[test]
fn streaming_session_commits_offline_greedy_with_exercised_rollback() {
    let b = backend();
    let pcm = clip(6_400, 2);
    let o = offline(b.model(), &pcm, MAX_TOKENS);
    for promotion in [false, true] {
        let probe = Probe::new(&b);
        let mut s = DevlSession::new(&probe, session_config(promotion)).unwrap();
        for chunk in pcm.chunks(800) {
            s.push_audio(chunk).unwrap();
            s.run_draft().unwrap();
        }
        let r = s.commit().unwrap().clone();
        drop(s);
        let log = probe.log();
        eprintln!(
            "promotion {promotion}: verifies {}, mismatches {}, rollbacks {:?}, decode steps {}",
            log.verifies.len(),
            log.mismatches(),
            log.rollbacks,
            log.decode_steps
        );
        assert_eq!(r.tokens, o.ids, "promotion {promotion}");
        for v in &log.verifies {
            assert_eq!(v.fed, v.draft.len().saturating_sub(1));
        }
        assert!(log.mismatches() > 0, "no draft was rejected");
        assert!(
            log.truncating_rollbacks() > 0,
            "no rollback discarded state"
        );
        assert!(log.replayed_rollbacks() > 0, "no rollback replayed inputs");
    }
}

#[test]
fn seeded_rejected_suffix_through_the_session_replays_and_matches_offline() {
    let b = backend();
    let pcm = clip(4_000, 3);
    let o = offline(b.model(), &pcm, MAX_TOKENS);
    let wrong = (o.ids[3] + 11) % 40;
    let mut draft = o.ids[..3].to_vec();
    draft.extend([wrong, wrong, wrong]);
    let probe = Probe::new(&b);
    let mut s = DevlSession::new(&probe, session_config(true)).unwrap();
    s.push_audio(&pcm).unwrap();
    s.seed_draft_for_test(draft.clone(), pcm.len());
    let r = s.commit().unwrap().clone();
    let log = probe.log();
    assert_eq!(r.tokens, o.ids);
    assert_eq!(r.accepted_prefix_len, 3);
    assert_eq!(r.draft_len, draft.len());
    assert!(!r.was_promoted);
    assert_eq!(log.verifies.len(), 1);
    assert_eq!(log.verifies[0].fed, draft.len() - 1);
    assert_eq!(
        log.rollbacks,
        vec![nemotron_common::RollbackRecord {
            held: draft.len() - 1,
            accepted_len: 3
        }]
    );
    assert_eq!(log.replayed_rollbacks(), 1);
    assert_eq!(r.decode_steps, o.ids.len() - 4);
}

#[test]
fn empty_draft_commit_and_reset_match_fresh_sessions() {
    let b = backend();
    let first = clip(4_000, 1);
    let second = clip(3_200, 3);
    let o1 = offline(b.model(), &first, MAX_TOKENS);
    let o2 = offline(b.model(), &second, MAX_TOKENS);

    let probe = Probe::new(&b);
    let mut s = DevlSession::new(&probe, session_config(true)).unwrap();
    s.push_audio(&first).unwrap();
    let r = s.commit().unwrap().clone();
    assert_eq!(r.tokens, o1.ids);
    assert_eq!((r.draft_len, r.accepted_prefix_len), (0, 0));
    assert_eq!(probe.log().verifies[0].fed, 0);
    assert_eq!(probe.log().rollbacks[0].accepted_len, 0);

    s.reset();
    s.push_audio(&second[..1_600]).unwrap();
    s.run_draft().unwrap();
    s.push_audio(&second[1_600..]).unwrap();
    assert_eq!(s.commit().unwrap().tokens, o2.ids);

    // A failed encode (too short) during a draft is not fatal; reset clears everything.
    s.reset();
    s.push_audio(&first[..100]).unwrap();
    assert!(s.run_draft().is_err());
    s.push_audio(&first[100..]).unwrap();
    assert_eq!(s.commit().unwrap().tokens, o1.ids);
}

#[test]
fn interleaved_sessions_on_one_backend_stay_isolated() {
    let b = backend();
    let a_pcm = clip(4_800, 1);
    let c_pcm = clip(5_600, 2);
    let oa = offline(b.model(), &a_pcm, MAX_TOKENS);
    let oc = offline(b.model(), &c_pcm, MAX_TOKENS);
    assert_ne!(oa.ids, oc.ids);

    let mut a = DevlSession::new(&b, session_config(false)).unwrap();
    let mut c = DevlSession::new(&b, session_config(true)).unwrap();
    let (mut ia, mut ic) = (a_pcm.chunks(1_200), c_pcm.chunks(800));
    loop {
        let na = ia.next();
        let nc = ic.next();
        if na.is_none() && nc.is_none() {
            break;
        }
        if let Some(chunk) = na {
            a.push_audio(chunk).unwrap();
            a.run_draft().unwrap();
        }
        if let Some(chunk) = nc {
            c.push_audio(chunk).unwrap();
            c.run_draft().unwrap();
        }
    }
    let rc = c.commit().unwrap().clone();
    let ra = a.commit().unwrap().clone();
    assert_eq!(ra.tokens, oa.ids);
    assert_eq!(rc.tokens, oc.ids);

    // Interleave raw backend states too: decoding one state never moves the other.
    let ea = b.encode_audio(&a_pcm, None).unwrap();
    let ec = b.encode_audio(&c_pcm, None).unwrap();
    let (mut ka, mut kc) = (b.new_kv_cache().unwrap(), b.new_kv_cache().unwrap());
    b.verify_draft(&ea, &mut ka, &oa.ids[..1]).unwrap();
    b.verify_draft(&ec, &mut kc, &oc.ids[..1]).unwrap();
    let (mut ta, mut tc) = (vec![oa.ids[0]], vec![oc.ids[0]]);
    while ta.len() < oa.ids.len() || tc.len() < oc.ids.len() {
        if ta.len() < oa.ids.len() {
            ta.push(
                b.decode_step(&ea, &mut ka, *ta.last().unwrap())
                    .unwrap()
                    .token,
            );
        }
        if tc.len() < oc.ids.len() {
            tc.push(
                b.decode_step(&ec, &mut kc, *tc.last().unwrap())
                    .unwrap()
                    .token,
            );
        }
    }
    assert_eq!((ta, tc), (oa.ids.clone(), oc.ids.clone()));
    // Cross-binding is rejected.
    assert!(b.decode_step(&ea, &mut kc, 1).is_err());
}

#[test]
fn backend_is_send_and_sync_and_reports_its_contract() {
    fn assert_backend<B: DevlBackend + Send + Sync>() {}
    assert_backend::<NemotronTranscribeBackend>();
    fn assert_send<T: Send>() {}
    assert_send::<devl_candle::nemotron_transcribe::NemotronAudioEncoding>();
    assert_send::<NemotronDecodeState>();
    let b = backend();
    assert_eq!(b.eos_token(), EOS);
    assert!(b.is_eos_token(EOS) && !b.is_eos_token(EOS + 1));
    assert_eq!(b.sample_rate_hz(), 16_000);
    let logged = NemotronTranscribeBackend::new(
        model(),
        NemotronBackendConfig {
            return_logits: true,
            ..config()
        },
    )
    .unwrap();
    let enc = logged.encode_audio(&clip(4_000, 1), None).unwrap();
    let mut kv = logged.new_kv_cache().unwrap();
    let out = logged.verify_draft(&enc, &mut kv, &[1, 2, 3]).unwrap();
    let rows = out.logits.unwrap();
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.len() == 40));
    let step = logged.decode_step(&enc, &mut kv, 3).unwrap();
    assert_eq!(step.logits.unwrap().len(), 40);
}
