//! Deterministic fixture tests of the Nemotron-H decoder primitives.
//!
//! A tiny model with the block mix of the pinned checkpoint (Mamba-2, experts, attention) and
//! deterministic pseudo-random F32 weights runs on the CPU. The tests check:
//!
//! - the chunked scan against the recurrent step for prompt lengths around the chunk size,
//! - a prefill split into two multi-token forwards against one forward,
//! - replay restoration: snapshot at `P`, step, replay the recorded inputs, and compare with a
//!   stepped state bit for bit, also through `devl_core::ReplayHistory`,
//! - the stepped multi-position forward against single-token steps, bit for bit, across
//!   row-tile boundaries, and its independence of the rows after a position,
//! - input and state boundary errors.
//!
//! In F32 the chunked scan and the recurrent step are equal in exact arithmetic, so they are
//! compared with a tolerance. Replay uses the same code as the step and is compared exactly.

use std::collections::HashMap;
use std::num::NonZeroUsize;

use candle_core::{DType, Device, Tensor};
use devl_candle::nemotron_transcribe::{
    DecoderState, LayerState, MambaState, NemotronDecoder, NemotronError, NemotronTextConfig,
    ROW_TILE, StepInputs, TextBlockKind,
};
use devl_core::ReplayHistory;

fn tiny_config() -> NemotronTextConfig {
    use TextBlockKind::{Attention, Mamba, Moe};
    NemotronTextConfig {
        hidden_size: 16,
        vocab_size: 40,
        blocks: vec![Mamba, Moe, Attention, Mamba, Moe],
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

fn tiny_weights(cfg: &NemotronTextConfig) -> HashMap<String, Tensor> {
    let mut map = HashMap::new();
    let mut seed = 0u64;
    let mut put = |name: String, shape: &[usize], scale: f32, offset: f32| {
        seed += 1;
        let len = shape.iter().product();
        let data = values(seed, len, scale)
            .into_iter()
            .map(|v| v + offset)
            .collect();
        map.insert(name, Tensor::from_vec(data, shape, &Device::Cpu).unwrap());
    };
    let h = cfg.hidden_size;
    put(
        "llm.model.embed_tokens.weight".into(),
        &[cfg.vocab_size, h],
        1.0,
        0.0,
    );
    put("llm.model.norm.weight".into(), &[h], 0.2, 1.0);
    put("llm.lm_head.weight".into(), &[cfg.vocab_size, h], 0.5, 0.0);
    for (i, kind) in cfg.blocks.iter().enumerate() {
        let b = format!("llm.model.layers.{i}");
        let m = format!("{b}.mixer");
        put(format!("{b}.norm.weight"), &[h], 0.2, 1.0);
        match kind {
            TextBlockKind::Mamba => {
                let heads = cfg.mamba_num_heads;
                put(
                    format!("{m}.in_proj.weight"),
                    &[cfg.in_proj_dim(), h],
                    0.3,
                    0.0,
                );
                put(
                    format!("{m}.conv1d.weight"),
                    &[cfg.conv_dim(), 1, cfg.conv_kernel],
                    0.5,
                    0.0,
                );
                put(format!("{m}.conv1d.bias"), &[cfg.conv_dim()], 0.1, 0.0);
                put(format!("{m}._fp32_params.A_log"), &[heads], 0.5, 0.0);
                put(format!("{m}._fp32_params.D"), &[heads], 0.5, 1.0);
                put(format!("{m}._fp32_params.dt_bias"), &[heads], 0.5, 0.0);
                put(format!("{m}.norm.weight"), &[cfg.mamba_inner()], 0.2, 1.0);
                put(
                    format!("{m}.out_proj.weight"),
                    &[h, cfg.mamba_inner()],
                    0.3,
                    0.0,
                );
            }
            TextBlockKind::Moe => {
                let (e, inter) = (cfg.n_routed_experts, cfg.moe_intermediate_size);
                put(format!("{m}.gate.weight"), &[e, h], 0.5, 0.0);
                put(format!("{m}.gate.e_score_correction_bias"), &[e], 0.1, 0.0);
                put(
                    format!("{m}.experts.gate_and_up_projs"),
                    &[e, h, inter],
                    0.4,
                    0.0,
                );
                put(format!("{m}.experts.down_projs"), &[e, inter, h], 0.4, 0.0);
                put(
                    format!("{m}.shared_experts.up_proj.weight"),
                    &[cfg.shared_intermediate_size, h],
                    0.4,
                    0.0,
                );
                put(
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
                put(format!("{m}.q_proj.weight"), &[nh * hd, h], 0.4, 0.0);
                put(format!("{m}.k_proj.weight"), &[nkv * hd, h], 0.4, 0.0);
                put(format!("{m}.v_proj.weight"), &[nkv * hd, h], 0.4, 0.0);
                put(format!("{m}.o_proj.weight"), &[h, nh * hd], 0.4, 0.0);
            }
        }
    }
    map
}

fn decoder() -> NemotronDecoder {
    let cfg = tiny_config();
    NemotronDecoder::load(&cfg, &tiny_weights(&cfg), DType::F32, &Device::Cpu).unwrap()
}

fn ids(len: usize) -> Vec<u32> {
    (0..len).map(|i| ((i * 7 + 3) % 40) as u32).collect()
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims());
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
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

fn assert_states_bitwise_equal(a: &DecoderState, b: &DecoderState) {
    assert_eq!(a.len(), b.len());
    for (la, lb) in a.layers().iter().zip(b.layers()) {
        match (la, lb) {
            (LayerState::Mamba(x), LayerState::Mamba(y)) => {
                assert_eq!(bits(&x.conv), bits(&y.conv));
                assert_eq!(bits(&x.ssm), bits(&y.ssm));
            }
            (LayerState::Attention(Some((ka, va))), LayerState::Attention(Some((kb, vb)))) => {
                assert_eq!(bits(ka), bits(kb));
                assert_eq!(bits(va), bits(vb));
            }
            (LayerState::Attention(None), LayerState::Attention(None)) => {}
            (LayerState::Moe, LayerState::Moe) => {}
            _ => panic!("layer kinds differ"),
        }
    }
}

fn assert_states_close(a: &DecoderState, b: &DecoderState, tol: f32) {
    assert_eq!(a.len(), b.len());
    for (la, lb) in a.layers().iter().zip(b.layers()) {
        match (la, lb) {
            (LayerState::Mamba(x), LayerState::Mamba(y)) => {
                assert!(max_diff(&x.conv, &y.conv) <= tol);
                assert!(
                    max_diff(&x.ssm, &y.ssm) <= tol,
                    "{}",
                    max_diff(&x.ssm, &y.ssm)
                );
            }
            (LayerState::Attention(Some((ka, va))), LayerState::Attention(Some((kb, vb)))) => {
                assert!(max_diff(ka, kb) <= tol && max_diff(va, vb) <= tol);
            }
            (LayerState::Moe, LayerState::Moe) => {}
            _ => panic!("layer kinds differ"),
        }
    }
}

/// Feed `tokens` one forward call per token: the first through the chunked scan (empty state),
/// the rest through the recurrent step.
fn step_all(d: &NemotronDecoder, tokens: &[u32]) -> (DecoderState, Vec<Tensor>) {
    let mut state = d.new_state().unwrap();
    let mut hidden = Vec::new();
    for &t in tokens {
        let out = d.forward(&d.embed(&[t]).unwrap(), &mut state).unwrap();
        hidden.push(out.hidden);
    }
    (state, hidden)
}

#[test]
fn chunked_scan_matches_recurrent_steps_around_chunk_boundaries() {
    let d = decoder();
    for len in [1, 2, 3, 4, 5, 8, 9, 11] {
        let tokens = ids(len);
        let mut prefilled = d.new_state().unwrap();
        let out = d
            .forward(&d.embed(&tokens).unwrap(), &mut prefilled)
            .unwrap();
        assert_eq!(out.hidden.dims(), &[len, 16]);
        assert_eq!(out.inputs.len(), len);
        assert_eq!(prefilled.len(), len);
        let (stepped, hidden) = step_all(&d, &tokens);
        for (t, h) in hidden.iter().enumerate() {
            let diff = max_diff(&out.hidden.narrow(0, t, 1).unwrap(), h);
            assert!(diff < 1e-4, "len {len} position {t}: {diff}");
        }
        assert_states_close(&prefilled, &stepped, 1e-4);
    }
}

#[test]
fn split_prefill_matches_single_prefill() {
    let d = decoder();
    let tokens = ids(10);
    let mut whole = d.new_state().unwrap();
    let full = d.forward(&d.embed(&tokens).unwrap(), &mut whole).unwrap();
    for split in [1, 3, 4, 7] {
        let mut state = d.new_state().unwrap();
        let a = d
            .forward(&d.embed(&tokens[..split]).unwrap(), &mut state)
            .unwrap();
        // A second multi-token forward continues the convolution history and recurrent state.
        let rest = &tokens[split..];
        let b = d.forward(&d.embed(rest).unwrap(), &mut state).unwrap();
        let joined = Tensor::cat(&[&a.hidden, &b.hidden], 0).unwrap();
        assert!(max_diff(&joined, &full.hidden) < 1e-4, "split {split}");
        assert_states_close(&state, &whole, 1e-4);
    }
}

#[test]
fn replay_restores_the_stepped_state_bit_for_bit() {
    let d = decoder();
    let prompt = ids(6);
    let generated = [5u32, 17, 2, 33, 9];
    let mut state = d.new_state().unwrap();
    d.forward_ids(&prompt, &mut state).unwrap();
    let snapshot = state.clone();
    let mut inputs: Vec<StepInputs> = Vec::new();
    let mut stepped = vec![state.clone()];
    for &t in &generated {
        let (_, step_inputs) = d.forward_ids(&[t], &mut state).unwrap();
        assert_eq!(step_inputs.len(), 1);
        inputs.extend(step_inputs);
        stepped.push(state.clone());
    }
    // The snapshot is unaffected by later steps (immutable tensors).
    assert_eq!(snapshot.len(), 6);
    for m in 0..=generated.len() {
        let replayed = d
            .advance_mamba(&snapshot.mamba_states(), &inputs[..m])
            .unwrap();
        let mut restored = state.clone();
        restored.restore(replayed, 6 + m).unwrap();
        assert_states_bitwise_equal(&restored, &stepped[m]);
        // Decoding continues identically from the restored state.
        let mut fresh = stepped[m].clone();
        let (a, _) = d.forward_ids(&[11], &mut restored).unwrap();
        let (b, _) = d.forward_ids(&[11], &mut fresh).unwrap();
        assert_eq!(bits(&a), bits(&b));
    }
}

/// Bits of every replay input row, in position and block order.
fn input_bits(inputs: &[StepInputs]) -> Vec<Vec<u32>> {
    inputs
        .iter()
        .flat_map(|s| s.0.iter().flat_map(|r| [bits(&r.xbc), bits(&r.dt)]))
        .collect()
}

/// `forward_steps` over `n` positions equals `n` single-token forwards bit for bit (outputs,
/// state, replay inputs), and a row does not depend on the rows fed after it.
fn check_forward_steps(d: &NemotronDecoder) {
    let prompt = ids(6);
    let mut prefilled = d.new_state().unwrap();
    d.forward(&d.embed(&prompt).unwrap(), &mut prefilled)
        .unwrap();
    let tokens: Vec<u32> = (0..2 * ROW_TILE + 3)
        .map(|i| ((i * 7 + 3) % 40) as u32)
        .collect();
    let mut stepped = prefilled.clone();
    let mut step_hidden = Vec::new();
    let mut step_inputs = Vec::new();
    for &t in &tokens {
        let out = d.forward(&d.embed(&[t]).unwrap(), &mut stepped).unwrap();
        step_hidden.push(bits(&out.hidden));
        step_inputs.extend(out.inputs);
    }
    for n in [1, 2, ROW_TILE - 1, ROW_TILE, ROW_TILE + 1, tokens.len()] {
        let mut state = prefilled.clone();
        let out = d
            .forward_steps(&d.embed(&tokens[..n]).unwrap(), &mut state)
            .unwrap();
        for (t, step) in step_hidden.iter().enumerate().take(n) {
            assert_eq!(
                &bits(&out.hidden.narrow(0, t, 1).unwrap()),
                step,
                "n {n} position {t}"
            );
        }
        assert_eq!(
            input_bits(&out.inputs),
            input_bits(&step_inputs[..n]),
            "n {n}"
        );
        let mut reference = prefilled.clone();
        for &t in &tokens[..n] {
            d.forward(&d.embed(&[t]).unwrap(), &mut reference).unwrap();
        }
        assert_states_bitwise_equal(&state, &reference);
        // A different suffix after position 3 leaves rows 0..=3 unchanged.
        if n > 4 {
            let mut other = tokens[..n].to_vec();
            for (i, t) in other.iter_mut().enumerate().skip(4) {
                *t = ((i * 11 + 5) % 40) as u32;
            }
            assert_ne!(other, tokens[..n]);
            let mut state = prefilled.clone();
            let alt = d
                .forward_steps(&d.embed(&other).unwrap(), &mut state)
                .unwrap();
            assert_eq!(
                bits(&alt.hidden.narrow(0, 0, 4).unwrap()),
                bits(&out.hidden.narrow(0, 0, 4).unwrap()),
                "n {n}"
            );
        }
    }
    let mut empty = d.new_state().unwrap();
    assert!(matches!(
        d.forward_steps(&d.embed(&[1]).unwrap(), &mut empty),
        Err(NemotronError::InvalidState(_))
    ));
    assert!(empty.is_empty());
}

#[test]
fn stepped_forward_equals_single_token_steps_bit_for_bit() {
    check_forward_steps(&decoder());
}

#[test]
fn replay_of_stepped_forward_inputs_is_bitwise() {
    let d = decoder();
    let mut state = d.new_state().unwrap();
    d.forward_ids(&ids(6), &mut state).unwrap();
    let snapshot = state.clone();
    let tokens = [5u32, 17, 2, 33, 9, 30, 1];
    let mut stepped = vec![state.clone()];
    let mut s = state.clone();
    for &t in &tokens {
        d.forward_ids(&[t], &mut s).unwrap();
        stepped.push(s.clone());
    }
    let out = d
        .forward_steps(&d.embed(&tokens).unwrap(), &mut state)
        .unwrap();
    for m in 0..=tokens.len() {
        let mut restored = state.clone();
        restored
            .restore(
                d.advance_mamba(&snapshot.mamba_states(), &out.inputs[..m])
                    .unwrap(),
                6 + m,
            )
            .unwrap();
        assert_states_bitwise_equal(&restored, &stepped[m]);
    }
}

#[test]
fn replay_history_rollback_and_branch_match_fresh_decoding() {
    let d = decoder();
    let prompt = ids(9);
    let mut state = d.new_state().unwrap();
    d.forward_ids(&prompt, &mut state).unwrap();
    let p = state.len();
    let mut history: ReplayHistory<Vec<MambaState>, StepInputs> =
        ReplayHistory::new(state.mamba_states(), NonZeroUsize::new(16).unwrap());
    let first = [4u32, 8, 15, 16, 23, 42 % 40];
    for &t in &first {
        history
            .advance(|_| {
                let (_, mut inputs) = d.forward_ids(&[t], &mut state)?;
                Ok::<_, NemotronError>((state.mamba_states(), inputs.remove(0)))
            })
            .unwrap();
    }
    assert_eq!(history.len(), first.len());
    // Keep two generated tokens, then branch.
    history
        .rollback(2, |s, inputs| {
            *s = d.advance_mamba(s, inputs)?;
            Ok::<_, NemotronError>(())
        })
        .unwrap();
    state.restore(history.state().clone(), p + 2).unwrap();
    let branch = [30u32, 1, 12];
    let mut rolled_logits = Vec::new();
    for &t in &branch {
        rolled_logits.push(d.forward_ids(&[t], &mut state).unwrap().0);
    }

    let mut fresh = d.new_state().unwrap();
    d.forward_ids(&prompt, &mut fresh).unwrap();
    for &t in &first[..2] {
        d.forward_ids(&[t], &mut fresh).unwrap();
    }
    for (&t, rolled) in branch.iter().zip(&rolled_logits) {
        let (logits, _) = d.forward_ids(&[t], &mut fresh).unwrap();
        assert_eq!(bits(&logits), bits(rolled));
    }
    assert_states_bitwise_equal(&state, &fresh);

    // Rewind to the prompt boundary needs no replay.
    history.rewind();
    let mut at_p = state.clone();
    at_p.restore(history.state().clone(), p).unwrap();
    let mut prefilled = d.new_state().unwrap();
    d.forward_ids(&prompt, &mut prefilled).unwrap();
    assert_states_bitwise_equal(&at_p, &prefilled);
}

#[test]
fn input_and_state_boundaries_are_rejected_without_side_effects() {
    let d = decoder();
    let mut state = d.new_state().unwrap();
    assert!(matches!(
        d.embed(&[40]),
        Err(NemotronError::InvalidInput(_))
    ));
    let empty = Tensor::zeros((0, 16), DType::F32, &Device::Cpu).unwrap();
    assert!(matches!(
        d.forward(&empty, &mut state),
        Err(NemotronError::InvalidInput(_))
    ));
    let narrow = Tensor::zeros((2, 15), DType::F32, &Device::Cpu).unwrap();
    assert!(matches!(
        d.forward(&narrow, &mut state),
        Err(NemotronError::InvalidInput(_))
    ));
    assert_eq!(state.len(), 0);

    d.forward_ids(&ids(5), &mut state).unwrap();
    let before = state.clone();
    let mamba = state.mamba_states();
    assert_eq!(mamba.len(), 2);
    assert!(matches!(
        state.restore(mamba.clone(), 6),
        Err(NemotronError::InvalidState(_))
    ));
    assert!(matches!(
        state.restore(mamba[..1].to_vec(), 3),
        Err(NemotronError::InvalidState(_))
    ));
    let mut wrong_dtype = mamba.clone();
    wrong_dtype[0].ssm = wrong_dtype[0].ssm.to_dtype(DType::F64).unwrap();
    assert!(matches!(
        state.restore(wrong_dtype, 3),
        Err(NemotronError::InvalidState(_))
    ));
    assert_states_bitwise_equal(&state, &before);
    let (_, inputs) = d.forward_ids(&[1], &mut state.clone()).unwrap();
    let mut short = inputs[0].clone();
    short.0.pop();
    assert!(matches!(
        d.advance_mamba(&mamba, &[short]),
        Err(NemotronError::InvalidState(_))
    ));
    assert!(matches!(
        d.advance_mamba(&mamba[..1], &inputs),
        Err(NemotronError::InvalidState(_))
    ));

    // Restoring to zero positions empties the attention cache.
    let mut zero = state.clone();
    zero.restore(d.new_state().unwrap().mamba_states(), 0)
        .unwrap();
    assert!(zero.is_empty());
    assert_states_bitwise_equal(&zero, &d.new_state().unwrap());

    // A state from a decoder with another block layout is rejected.
    let mut cfg = tiny_config();
    cfg.blocks.pop();
    let other = NemotronDecoder::load(&cfg, &tiny_weights(&cfg), DType::F32, &Device::Cpu).unwrap();
    let mut foreign = other.new_state().unwrap();
    assert!(matches!(
        d.forward(&d.embed(&[1]).unwrap(), &mut foreign),
        Err(NemotronError::InvalidState(_))
    ));
}

#[test]
fn missing_or_misshapen_weights_fail_to_load() {
    let cfg = tiny_config();
    let mut w = tiny_weights(&cfg);
    w.remove("llm.model.layers.2.mixer.q_proj.weight");
    assert!(matches!(
        NemotronDecoder::load(&cfg, &w, DType::F32, &Device::Cpu),
        Err(NemotronError::InvalidCheckpoint(_))
    ));
    let mut w = tiny_weights(&cfg);
    w.insert(
        "llm.model.layers.0.mixer._fp32_params.D".into(),
        Tensor::zeros(3, DType::F32, &Device::Cpu).unwrap(),
    );
    assert!(matches!(
        NemotronDecoder::load(&cfg, &w, DType::F32, &Device::Cpu),
        Err(NemotronError::InvalidCheckpoint(_))
    ));
}

/// The same fixture in BF16 on CUDA: both Mamba-2 paths run with the upstream dtype order, the
/// replayed state equals the stepped state bit for bit, and the two paths stay close.
#[cfg(feature = "cuda")]
#[test]
fn bf16_cuda_paths_run_and_replay_is_bitwise() {
    let device = Device::new_cuda(0).expect("CUDA device");
    let cfg = tiny_config();
    let d = NemotronDecoder::load(&cfg, &tiny_weights(&cfg), DType::BF16, &device).unwrap();
    let prompt = ids(7);
    let mut state = d.new_state().unwrap();
    let out = d.forward(&d.embed(&prompt).unwrap(), &mut state).unwrap();
    assert_eq!(out.hidden.dtype(), DType::BF16);
    let (stepped_state, hidden) = step_all(&d, &prompt);
    let mut worst = 0f32;
    for (t, h) in hidden.iter().enumerate() {
        worst = worst.max(max_diff(
            &out.hidden
                .narrow(0, t, 1)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap(),
            &h.to_dtype(DType::F32).unwrap(),
        ));
    }
    println!("BF16 chunked scan vs recurrent step, max |hidden diff| {worst}");
    assert!(worst < 0.25, "{worst}");
    assert_eq!(stepped_state.len(), state.len());

    let snapshot = state.clone();
    let mut inputs = Vec::new();
    let mut stepped = vec![state.clone()];
    for t in [3u32, 14, 15, 9] {
        inputs.extend(d.forward_ids(&[t], &mut state).unwrap().1);
        stepped.push(state.clone());
    }
    for m in 0..=4 {
        let mut restored = state.clone();
        restored
            .restore(
                d.advance_mamba(&snapshot.mamba_states(), &inputs[..m])
                    .unwrap(),
                7 + m,
            )
            .unwrap();
        assert_states_bitwise_equal(&restored, &stepped[m]);
        let (a, _) = d.forward_ids(&[21], &mut restored).unwrap();
        let (b, _) = d.forward_ids(&[21], &mut stepped[m].clone()).unwrap();
        assert_eq!(bits(&a), bits(&b));
    }
    check_forward_steps(&d);
}
