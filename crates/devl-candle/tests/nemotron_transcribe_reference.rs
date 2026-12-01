//! Opt-in real-checkpoint check of the Nemotron 3.5 Transcribe primitives against the upstream
//! BF16 reference (`docs/ARCHITECTURE.md` Section 8.13).
//!
//! Skipped unless `DEVL_NEMOTRON_CKPT` names the checkpoint directory of Section 8.12. That
//! directory must also hold the outputs of `tests/tools/nemotron_transcribe_reference.py`:
//! `sample1.wav`, `parity-reference.json`, and `parity-reference.safetensors`. The test needs the
//! `cuda` feature, a CUDA device with BF16 support, and at least 80 GiB of available memory at
//! start (`MemAvailable`); it refuses to load the weights otherwise.
//!
//! Stages, each printed with its numeric differences:
//!
//! 1. configuration parsing and frontend constants;
//! 2. log-mel features against the upstream processor;
//! 3. audio model (ASR encoder, diarization, speaker activity, projector) on the upstream
//!    features and on the Rust features, with the smallest speaker-threshold distance;
//! 4. prompt ids, prefill block outputs, and greedy decoding against the recorded ids, logits,
//!    and decode-step hidden states;
//! 5. replay restoration on the real model: the state at `P` plus replayed inputs equals the
//!    stepped state bit for bit, and the next logits are identical.
//!
//! Run with
//! `cargo test -p devl-candle --release --features cuda --test nemotron_transcribe_reference -- --nocapture`.
//! Weights, audio, and reference files are never committed.

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use devl_candle::nemotron_transcribe::{
    AUDIO_TOKEN_ID, CheckpointIndex, DecoderState, EOS_TOKEN_ID, LayerState, NemotronAudioConfig,
    NemotronAudioModel, NemotronDecoder, NemotronFeatures, NemotronFrontend, NemotronTextConfig,
    NemotronTranscribeModel, StepInputs, TextBlockKind, argmax, frontend::symmetric_hann_bf16,
    prompt_ids, top_two_margin,
};
use serde_json::Value;

const MIN_AVAILABLE_KIB: u64 = 80 * 1024 * 1024;
const MAX_NEW_TOKENS: usize = 512;
/// Generated position at which replay restoration is checked.
const RESTORE_AT: usize = 20;

fn read_wav_i16(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    let mut at = 12;
    let mut data = None;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &bytes[at + 8..(at + 8 + len).min(bytes.len())];
        if id == b"fmt " {
            let tag = u16::from_le_bytes(body[0..2].try_into().unwrap());
            let ch = u16::from_le_bytes(body[2..4].try_into().unwrap());
            let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes(body[14..16].try_into().unwrap());
            assert_eq!(
                (tag, ch, rate, bits),
                (1, 1, 16_000, 16),
                "need mono 16 kHz s16"
            );
        } else if id == b"data" {
            data = Some(body);
        }
        at += 8 + len + (len & 1);
    }
    let (pairs, _) = data.expect("data chunk").as_chunks::<2>();
    pairs
        .iter()
        .map(|b| i16::from_le_bytes(*b) as f32 / 32768.0)
        .collect()
}

fn available_kib() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .unwrap()
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|v| v.split_whitespace().next()?.parse().ok())
        .unwrap()
}

/// Max absolute difference, max reference magnitude, and count of differing elements.
fn compare(name: &str, ours: &Tensor, reference: &Tensor) -> f32 {
    let a = ours
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let b = reference
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(a.len(), b.len(), "{name}: element counts differ");
    let mut max = 0f32;
    let mut differing = 0usize;
    let mut scale = 0f32;
    for (x, y) in a.iter().zip(&b) {
        let d = (x - y).abs();
        max = max.max(d);
        scale = scale.max(y.abs());
        differing += usize::from(x != y);
    }
    println!(
        "  {name}: max |diff| {max:.6e} (reference max |x| {scale:.4e}), {differing} of {} elements differ",
        a.len()
    );
    max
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

fn states_bitwise_equal(a: &DecoderState, b: &DecoderState) -> bool {
    a.len() == b.len()
        && a.layers()
            .iter()
            .zip(b.layers())
            .all(|(x, y)| match (x, y) {
                (LayerState::Mamba(x), LayerState::Mamba(y)) => {
                    bits(&x.conv) == bits(&y.conv) && bits(&x.ssm) == bits(&y.ssm)
                }
                (LayerState::Attention(Some((ka, va))), LayerState::Attention(Some((kb, vb)))) => {
                    bits(ka) == bits(kb) && bits(va) == bits(vb)
                }
                (LayerState::Moe, LayerState::Moe) => true,
                _ => false,
            })
}

fn ids_of(v: &Value, key: &str) -> Vec<u32> {
    v[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn pinned_checkpoint_matches_upstream_bf16_reference() {
    let Some(dir) = std::env::var_os("DEVL_NEMOTRON_CKPT").map(PathBuf::from) else {
        eprintln!("skipping: DEVL_NEMOTRON_CKPT is not set");
        return;
    };
    let available = available_kib();
    assert!(
        available >= MIN_AVAILABLE_KIB,
        "refusing to load: {available} KiB available, {MIN_AVAILABLE_KIB} KiB required"
    );
    let device = Device::new_cuda(0).expect("this test needs the cuda feature and a CUDA device");
    let reference: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("parity-reference.json")).unwrap())
            .unwrap();
    let tensors = CheckpointIndex::open(&dir.join("parity-reference.safetensors")).unwrap();
    let rt = |name: &str| -> Tensor {
        let shape = tensors.info(name).unwrap().shape.clone();
        tensors.read(name, &shape, &Device::Cpu).unwrap()
    };
    println!("MemAvailable at start: {available} KiB");

    // 1. Configuration and frontend constants.
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let audio_cfg = NemotronAudioConfig::from_config_json(&config).unwrap();
    let text_cfg = NemotronTextConfig::from_config_json(&config).unwrap();
    assert_eq!(audio_cfg, NemotronAudioConfig::pinned());
    assert_eq!(text_cfg, NemotronTextConfig::pinned());
    let index = CheckpointIndex::open_pinned(&dir).unwrap();
    let frontend = NemotronFrontend::from_checkpoint(&index).unwrap();
    let window = index
        .read_as(
            "perception.preprocessor.featurizer.window",
            &[400],
            DType::F32,
            &Device::Cpu,
        )
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(
        window,
        symmetric_hann_bf16().unwrap(),
        "checkpoint window differs from upstream formula"
    );
    println!(
        "[1] configs parsed and equal to the pinned values; checkpoint window equals the BF16 Hann window"
    );

    // 2. Features.
    let pcm = read_wav_i16(&dir.join("sample1.wav"));
    assert_eq!(pcm.len(), 219_040);
    let features = frontend.compute(&pcm).unwrap();
    let ref_mask = rt("input_features_mask").to_vec1::<i64>().unwrap();
    let ref_valid = ref_mask.iter().filter(|&&m| m != 0).count();
    assert_eq!(
        (features.valid_frames(), features.frames()),
        (ref_valid, ref_mask.len())
    );
    let ref_features = rt("input_features");
    println!(
        "[2] features: valid {} padded {}",
        features.valid_frames(),
        features.frames()
    );
    compare(
        "log-mel features",
        &features.to_tensor(&Device::Cpu).unwrap(),
        &ref_features,
    );

    // 3. Audio model.
    let t = Instant::now();
    let audio = NemotronAudioModel::load(&audio_cfg, &index, &device).unwrap();
    println!(
        "[3] audio model loaded (F32) in {:.1} s",
        t.elapsed().as_secs_f32()
    );
    let upstream_features = NemotronFeatures::from_parts(
        128,
        ref_valid,
        ref_features
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap(),
    )
    .unwrap();
    let ref_probs = rt("speaker_probabilities");
    let ref_activity: Vec<bool> = ref_probs
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .map(|&p| p > 0.5)
        .collect();
    let speaker = &reference["speaker_activity"];
    println!(
        "  upstream min |p - 0.5|: {} at frame {} speaker {}",
        speaker["min_distance"], speaker["min_distance_frame"], speaker["min_distance_speaker"]
    );
    for (label, input) in [
        ("upstream features", &upstream_features),
        ("Rust features", &features),
    ] {
        let out = audio.forward(input).unwrap();
        println!("  audio model on {label}:");
        compare(
            "asr_last_hidden_state",
            &out.asr_hidden,
            &rt("asr_last_hidden_state"),
        );
        compare("speaker_logits", &out.speaker_logits, &rt("speaker_logits"));
        compare(
            "speaker_probabilities",
            &out.speaker_probabilities,
            &ref_probs,
        );
        compare("audio_embeds", &out.embeds, &rt("audio_embeds"));
        let (d, frame, s) = out.min_threshold_distance;
        println!("  Rust min |p - 0.5|: {d} at frame {frame} speaker {s}");
        let activity: Vec<bool> = out
            .speaker_probabilities
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .map(|&p| p > 0.5)
            .collect();
        assert_eq!(
            activity, ref_activity,
            "speaker activity differs on {label}"
        );
    }
    println!("  speaker activity identical to upstream on both inputs");

    // 4. Language model: prompt, prefill, greedy decode.
    let before = available_kib();
    let t = Instant::now();
    let decoder = NemotronDecoder::load(&text_cfg, &index, DType::BF16, &device).unwrap();
    println!(
        "[4] decoder loaded (BF16) in {:.1} s; MemAvailable {} -> {} KiB",
        t.elapsed().as_secs_f32(),
        before,
        available_kib()
    );
    let model = NemotronTranscribeModel::from_parts(frontend, audio, decoder).unwrap();
    let (_, audio_out) = model.encode(&pcm).unwrap();
    let ref_prompt = ids_of(&reference, "prompt_ids");
    assert_eq!(prompt_ids(audio_out.audio_tokens), ref_prompt);
    assert_eq!(
        ref_prompt.iter().filter(|&&i| i == AUDIO_TOKEN_ID).count(),
        172
    );
    println!("  prompt ids equal to upstream ({} ids)", ref_prompt.len());

    let d = model.decoder();
    let embeds = model.prompt_embeddings(&audio_out).unwrap();
    let ref_prefill = rt("prefill_hidden_states");
    compare(
        "prefill input embeddings",
        &embeds,
        &ref_prefill.get(0).unwrap(),
    );
    let mut state = d.new_state().unwrap();
    let t = Instant::now();
    let (prefill, blocks) = d.forward_traced(&embeds, &mut state).unwrap();
    let last = prefill
        .hidden
        .narrow(0, prefill.hidden.dim(0).unwrap() - 1, 1)
        .unwrap();
    let mut logits = d.logits(&last).unwrap().squeeze(0).unwrap();
    println!(
        "  prefill of {} positions in {:.2} s",
        state.len(),
        t.elapsed().as_secs_f32()
    );
    let n_blocks = blocks.len();
    for (i, b) in blocks.iter().enumerate().take(n_blocks - 1) {
        if i < 4 || i % 8 == 7 || i == n_blocks - 2 {
            compare(
                &format!("prefill block {i} output"),
                b,
                &ref_prefill.get(i + 1).unwrap(),
            );
        }
    }
    compare(
        "prefill final norm",
        &d.final_norm(&blocks[n_blocks - 1]).unwrap(),
        &ref_prefill.get(n_blocks).unwrap(),
    );

    // Each block alone on the upstream input of that block, against the upstream output.
    let mut worst = [0f32; 3];
    let kinds = text_cfg.blocks.clone();
    for (i, kind) in kinds.iter().enumerate() {
        let out = d
            .forward_block(i, &ref_prefill.get(i).unwrap().to_device(&device).unwrap())
            .unwrap();
        let (out, reference) = if i + 1 == n_blocks {
            (
                d.final_norm(&out).unwrap(),
                ref_prefill.get(n_blocks).unwrap(),
            )
        } else {
            (out, ref_prefill.get(i + 1).unwrap())
        };
        let diff = compare(&format!("isolated block {i} ({kind:?})"), &out, &reference);
        let slot = match kind {
            TextBlockKind::Mamba => 0,
            TextBlockKind::Moe => 1,
            TextBlockKind::Attention => 2,
        };
        worst[slot] = worst[slot].max(diff);
    }
    println!(
        "  isolated blocks, worst max |diff|: Mamba {:.4e}, MoE {:.4e}, attention {:.4e}",
        worst[0], worst[1], worst[2]
    );

    let prompt_len = state.len();
    let snapshot = state.clone();
    let ref_ids = ids_of(&reference, "generated_ids");
    let ref_margins: Vec<f64> = reference["top_two_logit_margins"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let ref_logits = rt("logits");
    let ref_decode = rt("decode_hidden_states");
    let mut ids = Vec::new();
    let mut margins = Vec::new();
    let mut inputs: Vec<StepInputs> = Vec::new();
    let mut state_at_restore = None;
    let mut max_logit_diff = 0f32;
    let t = Instant::now();
    while ids.len() < MAX_NEW_TOKENS {
        let step = ids.len();
        if step < ref_ids.len() && ids.as_slice() == &ref_ids[..step] {
            let diff = compare(
                &format!("step {step} logits"),
                &logits,
                &ref_logits.get(step).unwrap(),
            );
            max_logit_diff = max_logit_diff.max(diff);
        }
        let id = argmax(&logits).unwrap();
        margins.push(top_two_margin(&logits).unwrap());
        ids.push(id);
        if id == EOS_TOKEN_ID {
            break;
        }
        if ids.len() == RESTORE_AT {
            state_at_restore = Some(state.clone());
        }
        let (out, blocks) = d
            .forward_traced(&d.embed(&[id]).unwrap(), &mut state)
            .unwrap();
        if step + 1 < ref_ids.len() && ids.as_slice() == &ref_ids[..=step] && step % 13 == 0 {
            let r = ref_decode.get(step).unwrap();
            compare(
                &format!("step {} block 0 output", step + 1),
                &blocks[0],
                &r.get(1).unwrap().unsqueeze(0).unwrap(),
            );
            compare(
                &format!("step {} final norm", step + 1),
                &d.final_norm(&blocks[n_blocks - 1]).unwrap(),
                &r.get(n_blocks).unwrap().unsqueeze(0).unwrap(),
            );
        }
        inputs.extend(out.inputs);
        let last = out.hidden;
        logits = d.logits(&last).unwrap().squeeze(0).unwrap();
    }
    let elapsed = t.elapsed().as_secs_f32();
    println!("  greedy decode: {} ids in {elapsed:.2} s", ids.len());
    println!("  Rust ids: {ids:?}");
    println!("  Rust top-2 margins: {margins:?}");
    println!("  max |logit diff| over matching steps: {max_logit_diff:.6e}");
    let first_diff = ids.iter().zip(&ref_ids).position(|(a, b)| a != b);
    match first_diff {
        None if ids.len() == ref_ids.len() => {
            println!(
                "  greedy ids equal to the upstream reference ({} ids)",
                ids.len()
            )
        }
        None => println!(
            "  ids agree on the common prefix; lengths {} vs {}",
            ids.len(),
            ref_ids.len()
        ),
        Some(i) => println!(
            "  first differing generated index {i}: Rust {} upstream {} (upstream top-2 margin {})",
            ids[i], ref_ids[i], ref_margins[i]
        ),
    }

    // 5. Replay restoration on the real model.
    let stepped = state_at_restore.expect("decode reached the restore position");
    let replayed = d
        .advance_mamba(&snapshot.mamba_states(), &inputs[..RESTORE_AT - 1])
        .unwrap();
    let mut restored = state.clone();
    restored
        .restore(replayed, prompt_len + RESTORE_AT - 1)
        .unwrap();
    let equal = states_bitwise_equal(&restored, &stepped);
    let next = ids[RESTORE_AT - 1];
    let (a, _) = d.forward_ids(&[next], &mut restored).unwrap();
    let (b, _) = d.forward_ids(&[next], &mut stepped.clone()).unwrap();
    println!(
        "[5] restore to P + {}: state bitwise equal {equal}; next logits bitwise equal {}",
        RESTORE_AT - 1,
        bits(&a) == bits(&b)
    );
    assert!(equal);
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(
        ids, ref_ids,
        "greedy ids differ from the upstream BF16 reference"
    );
}
