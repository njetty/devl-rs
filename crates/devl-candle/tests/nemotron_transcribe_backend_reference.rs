//! Opt-in real-checkpoint token parity of `NemotronTranscribeBackend` through `DevlSession`
//! (`docs/ARCHITECTURE.md` Section 8.14).
//!
//! Skipped unless `DEVL_NEMOTRON_CKPT` names the checkpoint directory of Section 8.12. That
//! directory must also hold `sample1.wav` and `reference.json` (the upstream BF16 greedy
//! reference). The test needs the `cuda` feature, a CUDA device with BF16 support, and at least
//! 80 GiB of available memory at start (`MemAvailable`); it refuses to load the weights
//! otherwise. The model is loaded once.
//!
//! Optional: `DEVL_NEMOTRON_CHUNK_SECONDS` (draft cadence of the streaming sessions, default 2).
//!
//! Every sequence below is compared with the upstream generated ids, including the stop id:
//!
//! 1. Rust offline greedy (`NemotronTranscribeModel::greedy`);
//! 2. offline greedy through the backend (`verify_draft(&[])`, then `decode_step`);
//! 3. streaming `DevlSession`s that draft on a growing buffer and commit, with and without
//!    checkpoint promotion;
//! 4. commits whose seeded draft is the reference with one token replaced, which forces a
//!    rejected suffix and a replay rollback at a known position, plus a seeded complete draft
//!    and a seeded prefix without the stop id.
//!
//! Then the verification rows themselves are checked bit for bit (5): the logits of a
//! verification of the reference draft equal the logits of the `decode_step`s of (2), and
//! drafts that share a prefix with it but differ after it (a wrong id, or a shorter draft)
//! give identical logits over the shared prefix.
//!
//! Rollbacks are read from a recording wrapper and printed, so a passing run shows which
//! paths ran. On a mismatch the first differing index, both ids, the Rust top-2 margin, and the
//! upstream top-2 margin are printed before the test fails. Weights, audio, and reference files
//! are never committed.
//!
//! Run with
//! `cargo test -p devl-candle --release --features cuda --test nemotron_transcribe_backend_reference -- --nocapture`.

mod nemotron_common;

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{DType, Device};
use devl_candle::nemotron_transcribe::{
    EOS_TOKEN_ID, NemotronBackendConfig, NemotronTranscribeBackend,
};
use devl_core::{DevlBackend, DevlSession, SessionConfig, TokenId};
use nemotron_common::{Log, Probe, top_two_margin as margin};
use serde_json::Value;

const MIN_AVAILABLE_KIB: u64 = 80 * 1024 * 1024;
const MAX_NEW_TOKENS: usize = 512;
const FIXTURE_SAMPLES: usize = 219_040;
/// Positions at which a seeded draft carries a wrong id.
const REJECT_AT: [usize; 3] = [1, 20, 40];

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

struct Reference {
    ids: Vec<TokenId>,
    margins: Vec<f64>,
}

fn first_difference(a: &[TokenId], b: &[TokenId]) -> Option<usize> {
    let n = a.len().min(b.len());
    (0..n)
        .find(|&i| a[i] != b[i])
        .or((a.len() != b.len()).then_some(n))
}

/// Prints how `got` differs from the reference and returns whether it is equal.
fn report(label: &str, got: &[TokenId], r: &Reference, rust_margins: Option<&[f32]>) -> bool {
    let Some(i) = first_difference(got, &r.ids) else {
        println!("  {label}: equal to upstream ({} ids)", got.len());
        return true;
    };
    println!(
        "  {label}: FIRST DIFFERENCE at index {i} (rust {} ids, upstream {} ids)",
        got.len(),
        r.ids.len()
    );
    println!(
        "    rust id {:?}, upstream id {:?}, upstream top-2 margin {:?}, rust offline top-2 margin {:?}",
        got.get(i),
        r.ids.get(i),
        r.margins.get(i),
        rust_margins.and_then(|m| m.get(i))
    );
    false
}

fn describe(log: &Log) {
    println!(
        "    encodes {} (samples {:?}), verifies {} (rejected drafts {}), rollbacks {} \
         (truncating {}, replayed {}), decode steps {}",
        log.encodes.len(),
        log.encodes,
        log.verifies.len(),
        log.mismatches(),
        log.rollbacks.len(),
        log.truncating_rollbacks(),
        log.replayed_rollbacks(),
        log.decode_steps
    );
    for (v, r) in log.verifies.iter().zip(&log.rollbacks) {
        println!(
            "      draft {:>3} ids, fed {:>3}, accepted {:>3}, rollback {} -> {}",
            v.draft.len(),
            v.fed,
            v.accepted(),
            r.held,
            r.accepted_len
        );
    }
    for v in &log.verifies {
        assert_eq!(
            v.fed,
            v.draft.len().saturating_sub(1),
            "k - 1 fed positions"
        );
        let a = v.accepted();
        if a < v.draft.len()
            && let (Some(m), Some(g)) = (&v.margins, &v.draft_gaps)
        {
            println!(
                "      first rejected draft position {a}: draft id {}, verification argmax {}, \
                 verification top-2 margin {}, logit[argmax] - logit[draft] {}",
                v.draft[a], v.argmax[a], m[a], g[a]
            );
        }
    }
}

#[test]
fn pinned_checkpoint_backend_matches_upstream_on_offline_streaming_and_rollback_paths() {
    let Some(dir) = std::env::var_os("DEVL_NEMOTRON_CKPT").map(PathBuf::from) else {
        eprintln!("skipping: DEVL_NEMOTRON_CKPT is not set");
        return;
    };
    let chunk_seconds: usize = std::env::var("DEVL_NEMOTRON_CHUNK_SECONDS")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(2);
    let step = chunk_seconds
        .checked_mul(16_000)
        .filter(|&s| s > 0)
        .expect("DEVL_NEMOTRON_CHUNK_SECONDS must be positive");
    let available = available_kib();
    assert!(
        available >= MIN_AVAILABLE_KIB,
        "refusing to load: {available} KiB available, {MIN_AVAILABLE_KIB} KiB required"
    );
    let device = Device::new_cuda(0).expect("this test needs the cuda feature and a CUDA device");
    let reference: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap())
            .unwrap();
    let r = Reference {
        ids: reference["generated_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect(),
        margins: reference["top_two_logit_margins"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect(),
    };
    assert_eq!(r.ids.last(), Some(&EOS_TOKEN_ID));
    assert_eq!(r.ids.len(), r.margins.len());
    let pcm = read_wav_i16(&dir.join("sample1.wav"));
    assert_eq!(pcm.len(), FIXTURE_SAMPLES);
    println!("MemAvailable at start: {available} KiB");

    let t = Instant::now();
    let backend = NemotronTranscribeBackend::load(
        &dir,
        DType::BF16,
        &device,
        NemotronBackendConfig {
            max_generated_tokens: MAX_NEW_TOKENS,
            return_logits: true,
            ..NemotronBackendConfig::default()
        },
    )
    .unwrap();
    println!(
        "loaded in {:.1} s (language model BF16, audio model F32, CUDA); MemAvailable {} KiB; \
         draft cadence {chunk_seconds} s, max tokens {MAX_NEW_TOKENS}",
        t.elapsed().as_secs_f32(),
        available_kib()
    );
    println!("upstream ids: {:?}", r.ids);
    let mut failures = Vec::new();

    // 1. Rust offline greedy.
    let t = Instant::now();
    let offline = backend.model().greedy(&pcm, MAX_NEW_TOKENS).unwrap();
    println!(
        "[1] rust offline greedy: {} ids in {:.1} s, prompt length {}, smallest speaker distance {:?}",
        offline.ids.len(),
        t.elapsed().as_secs_f32(),
        offline.prompt_len,
        offline.audio.min_threshold_distance
    );
    if !report(
        "rust offline greedy",
        &offline.ids,
        &r,
        Some(&offline.top_two_margins),
    ) {
        failures.push("offline");
    }
    let (min_i, min_m) =
        offline
            .top_two_margins
            .iter()
            .enumerate()
            .fold(
                (0, f32::INFINITY),
                |a, (i, &m)| if m < a.1 { (i, m) } else { a },
            );
    println!("    smallest rust top-2 margin {min_m} at index {min_i}");

    // 2. Offline greedy through the backend contract.
    let t = Instant::now();
    let enc = backend.encode_audio(&pcm, None).unwrap();
    assert_eq!(enc.prompt_len(), offline.prompt_len);
    let mut kv = backend.new_kv_cache().unwrap();
    let first = backend.verify_draft(&enc, &mut kv, &[]).unwrap();
    assert_eq!(kv.generated_len(), 0);
    let mut ids = vec![first.argmax_tokens[0]];
    let mut step_logits = first.logits.unwrap();
    while !backend.is_eos_token(*ids.last().unwrap()) && ids.len() < MAX_NEW_TOKENS {
        let s = backend
            .decode_step(&enc, &mut kv, *ids.last().unwrap())
            .unwrap();
        ids.push(s.token);
        step_logits.push(s.logits.unwrap());
    }
    let margins: Vec<f32> = step_logits.iter().map(|l| margin(l)).collect();
    println!(
        "[2] backend offline (empty draft, then decode_step): {} ids in {:.1} s",
        ids.len(),
        t.elapsed().as_secs_f32()
    );
    if !report("backend offline", &ids, &r, Some(&margins)) {
        failures.push("backend offline");
    }
    assert_eq!(
        ids, offline.ids,
        "backend offline differs from the Rust driver"
    );
    drop(kv);

    // 3. Streaming sessions.
    for promotion in [false, true] {
        let probe = Probe::new(&backend);
        let t = Instant::now();
        let mut s = DevlSession::new(
            &probe,
            SessionConfig {
                max_tokens: MAX_NEW_TOKENS,
                enable_checkpoint_promotion: promotion,
            },
        )
        .unwrap();
        let mut drafts = Vec::new();
        for chunk in pcm.chunks(step) {
            s.push_audio(chunk).unwrap();
            let d = s.run_draft().unwrap();
            drafts.push((
                d.audio_samples,
                d.accepted_prefix_len,
                d.prior_draft_len,
                d.tokens.len(),
            ));
        }
        let c = s.commit().unwrap().clone();
        drop(s);
        let log = probe.log();
        println!(
            "[3] streaming session, promotion {promotion}: {:.1} s; drafts (samples, accepted, \
             prior len, len) {drafts:?}; commit accepted {}/{} draft ids, decode steps {}, promoted {}",
            t.elapsed().as_secs_f32(),
            c.accepted_prefix_len,
            c.draft_len,
            c.decode_steps,
            c.was_promoted
        );
        describe(&log);
        if !report(
            "streaming commit",
            &c.tokens,
            &r,
            Some(&offline.top_two_margins),
        ) {
            failures.push(if promotion {
                "streaming, promotion"
            } else {
                "streaming"
            });
        }
    }

    // 4. Seeded drafts through the session commit path.
    let mut seeded: Vec<(String, Option<usize>, Vec<TokenId>)> = REJECT_AT
        .iter()
        .map(|&at| {
            let mut d = r.ids.clone();
            d[at] = if d[at] == 1_000 { 1_001 } else { 1_000 };
            (format!("wrong id at {at}"), Some(at), d)
        })
        .collect();
    seeded.push(("complete reference".into(), None, r.ids.clone()));
    seeded.push(("reference prefix of 30".into(), None, r.ids[..30].to_vec()));
    for (label, reject_at, draft) in seeded {
        let probe = Probe::new(&backend);
        let t = Instant::now();
        let mut s = DevlSession::new(
            &probe,
            SessionConfig {
                max_tokens: MAX_NEW_TOKENS,
                enable_checkpoint_promotion: true,
            },
        )
        .unwrap();
        s.push_audio(&pcm).unwrap();
        // An audio length different from the buffer disables promotion, so every seeded draft
        // goes through verify_draft.
        s.seed_draft_for_test(draft.clone(), pcm.len() - 1);
        let c = s.commit().unwrap().clone();
        drop(s);
        let log = probe.log();
        println!(
            "[4] seeded {label}: {:.1} s; accepted {}/{} draft ids, decode steps {}, promoted {}",
            t.elapsed().as_secs_f32(),
            c.accepted_prefix_len,
            c.draft_len,
            c.decode_steps,
            c.was_promoted
        );
        describe(&log);
        assert!(!c.was_promoted);
        if !report(
            &format!("seeded {label}"),
            &c.tokens,
            &r,
            Some(&offline.top_two_margins),
        ) {
            failures.push("seeded");
            continue;
        }
        if let Some(at) = reject_at {
            assert_eq!(c.accepted_prefix_len, at);
            assert_eq!(log.rollbacks.len(), 1);
            assert_eq!(log.rollbacks[0].held, draft.len() - 1);
            assert_eq!(log.rollbacks[0].accepted_len, at);
            assert!(log.rollbacks[0].replayed());
        }
    }

    // 5. Verification rows: equal to decode steps, independent of the draft suffix.
    let row_bits = |rows: &[Vec<f32>]| -> Vec<Vec<u32>> {
        rows.iter()
            .map(|r| r.iter().map(|v| v.to_bits()).collect())
            .collect()
    };
    let verify_rows = |draft: &[TokenId]| {
        let mut kv = backend.new_kv_cache().unwrap();
        let t = Instant::now();
        let out = backend.verify_draft(&enc, &mut kv, draft).unwrap();
        (out.logits.unwrap(), t.elapsed().as_secs_f32())
    };
    if ids == r.ids {
        let (full, secs) = verify_rows(&r.ids);
        let equal = row_bits(&full) == row_bits(&step_logits);
        println!(
            "[5] verification of the {}-id reference draft ({secs:.2} s including the prompt \
             prefill): logits equal to the decode steps of [2] bit for bit: {equal}",
            r.ids.len()
        );
        if !equal {
            failures.push("verification rows differ from decode steps");
        }
        let mut variants: Vec<(String, usize, Vec<TokenId>)> = REJECT_AT
            .iter()
            .map(|&at| {
                let mut d = r.ids.clone();
                d[at] = if d[at] == 1_000 { 1_001 } else { 1_000 };
                (format!("wrong id at {at}"), at, d)
            })
            .collect();
        for len in [19, 30] {
            variants.push((format!("prefix of {len}"), len - 1, r.ids[..len].to_vec()));
        }
        for (label, shared, draft) in variants {
            let (rows, secs) = verify_rows(&draft);
            // Row i depends on draft[..i]: rows 0..=shared see identical inputs.
            let equal = row_bits(&rows[..=shared]) == row_bits(&full[..=shared]);
            println!(
                "    {label}: {} rows in {secs:.2} s, rows 0..={shared} equal to the reference \
                 draft bit for bit: {equal}",
                rows.len()
            );
            if !equal {
                failures.push("verification rows depend on the draft suffix");
            }
        }
    } else {
        failures.push("verification rows not compared: backend offline differs");
    }
    drop(enc);

    println!("MemAvailable at end: {} KiB", available_kib());
    assert!(failures.is_empty(), "token mismatches: {failures:?}");
}
