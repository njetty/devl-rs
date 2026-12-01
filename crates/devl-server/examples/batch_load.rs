//! Local load comparison of scalar and batched coordinator execution.
//!
//! Runs the same workload through a `Coordinator` once per batch size and
//! prints latency, throughput, achieved batch sizes, scalar fallback counts,
//! and final-token parity against the first configuration, followed by the
//! run's provenance. Streams are driven in process through `StreamSession`,
//! the same entry point the HTTP and WebSocket adapters use.
//!
//! The backend is Qwen3-ASR on the CPU in `f32`: the pinned checkpoint with
//! `--model <dir>`, otherwise a synthetic topology with deterministic random
//! weights. Synthetic results measure scheduling and kernel cost only. Their
//! tokens are not speech and say nothing about recognition accuracy.
//!
//! ```text
//! cargo run --release -p devl-server --features candle --example batch_load -- \
//!     --streams 8 --sizes 1,4,8 --pace 0
//! ```

#[path = "../src/bin/devl-server/models.rs"]
mod models;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use devl_candle::qwen3_asr::{
    Qwen3AsrAudioConfig, Qwen3AsrAudioEncoder, Qwen3AsrBackend, Qwen3AsrBackendConfig,
    Qwen3AsrDecoder, Qwen3AsrTextConfig,
};
use devl_core::{
    BatchResult, DecodeRow, DevlBackend, SessionConfig, StepOutput, TokenId, VerifyOutput,
    VerifyRow,
};
use devl_server::{
    AudioFormat, AudioFrame, BatchingConfig, ClientMessage, Coordinator, PROTOCOL_VERSION,
    ServerEvent,
};

type Error = Box<dyn std::error::Error + Send + Sync>;

const USAGE: &str = "\
usage: batch_load [options]

  --model <dir>          pinned Qwen3-ASR snapshot (default: synthetic random-weight topology)
  --streams <n>          concurrent streams per round, default 8
  --lengths-ms <list>    per-stream audio lengths, cycled, default 3000,4500,6000,2500
  --sizes <list>         max batch sizes to compare, default 1,4,8 (1 = scalar)
  --wait-ms <ms>         draft collection delay for batched sizes, default 0
  --workers <n>          coordinator workers, default 1
  --drafts <n>           maximum concurrent drafts, default 8
  --cadence-ms <ms>      checkpoint draft cadence, default 1000
  --pace <x>             audio send rate relative to real time; 0 sends without pacing, default 0
  --frame-ms <ms>        audio frame length, default 100
  --max-tokens <n>       session token limit, default 48 (synthetic) or 512 (checkpoint)
  --rounds <n>           measured rounds per size after one warm-up round, default 2
";

struct Args {
    model: Option<String>,
    streams: usize,
    lengths_ms: Vec<u64>,
    sizes: Vec<usize>,
    wait_ms: u64,
    workers: usize,
    drafts: usize,
    cadence_ms: u64,
    pace: f64,
    frame_ms: u64,
    max_tokens: Option<usize>,
    rounds: usize,
}

fn list<T: std::str::FromStr>(v: &str) -> Result<Vec<T>, Error>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    v.split(',')
        .map(|x| x.trim().parse::<T>().map_err(Into::into))
        .collect()
}

fn parse_args() -> Result<Args, Error> {
    let mut a = Args {
        model: None,
        streams: 8,
        lengths_ms: vec![3_000, 4_500, 6_000, 2_500],
        sizes: vec![1, 4, 8],
        wait_ms: 0,
        workers: 1,
        drafts: 8,
        cadence_ms: 1_000,
        pace: 0.0,
        frame_ms: 100,
        max_tokens: None,
        rounds: 2,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "-h" || flag == "--help" {
            print!("{USAGE}");
            std::process::exit(0);
        }
        let v = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n\n{USAGE}"))?;
        match flag.as_str() {
            "--model" => a.model = Some(v),
            "--streams" => a.streams = v.parse()?,
            "--lengths-ms" => a.lengths_ms = list(&v)?,
            "--sizes" => a.sizes = list(&v)?,
            "--wait-ms" => a.wait_ms = v.parse()?,
            "--workers" => a.workers = v.parse()?,
            "--drafts" => a.drafts = v.parse()?,
            "--cadence-ms" => a.cadence_ms = v.parse()?,
            "--pace" => a.pace = v.parse()?,
            "--frame-ms" => a.frame_ms = v.parse()?,
            "--max-tokens" => a.max_tokens = Some(v.parse()?),
            "--rounds" => a.rounds = v.parse()?,
            other => return Err(format!("unknown option {other}\n\n{USAGE}").into()),
        }
    }
    if a.streams == 0 || a.sizes.is_empty() || a.lengths_ms.is_empty() || a.frame_ms == 0 {
        return Err("streams, sizes, lengths, and frame length must be nonempty".into());
    }
    Ok(a)
}

// ---------------------------------------------------------------------------
// Backend call accounting

#[derive(Default)]
struct Counters {
    scalar_verify: AtomicU64,
    scalar_decode: AtomicU64,
    batch_verify: AtomicU64,
    batch_verify_rows: AtomicU64,
    batch_decode: AtomicU64,
    batch_decode_rows: AtomicU64,
    encode: AtomicU64,
    model_nanos: AtomicU64,
}

impl Counters {
    fn snapshot(&self) -> [u64; 8] {
        [
            &self.scalar_verify,
            &self.scalar_decode,
            &self.batch_verify,
            &self.batch_verify_rows,
            &self.batch_decode,
            &self.batch_decode_rows,
            &self.encode,
            &self.model_nanos,
        ]
        .map(|c| c.load(Ordering::Relaxed))
    }
}

/// Forwards every method and records call counts, rows, and time in the model.
#[derive(Clone)]
struct Counting<B> {
    inner: B,
    counters: Arc<Counters>,
}

impl<B> Counting<B> {
    fn timed<T>(&self, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = f();
        self.counters
            .model_nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }
}

impl<B: DevlBackend> DevlBackend for Counting<B> {
    type Error = B::Error;
    type AudioEncoding = B::AudioEncoding;
    type KvCache = B::KvCache;

    fn eos_token(&self) -> TokenId {
        self.inner.eos_token()
    }
    fn is_eos_token(&self, t: TokenId) -> bool {
        self.inner.is_eos_token(t)
    }
    fn new_kv_cache(&self) -> Result<Self::KvCache, Self::Error> {
        self.inner.new_kv_cache()
    }
    fn encode_audio(
        &self,
        pcm: &[f32],
        prior: Option<&Self::AudioEncoding>,
    ) -> Result<Self::AudioEncoding, Self::Error> {
        self.counters.encode.fetch_add(1, Ordering::Relaxed);
        self.timed(|| self.inner.encode_audio(pcm, prior))
    }
    fn verify_draft(
        &self,
        e: &Self::AudioEncoding,
        kv: &mut Self::KvCache,
        d: &[TokenId],
    ) -> Result<VerifyOutput, Self::Error> {
        self.counters.scalar_verify.fetch_add(1, Ordering::Relaxed);
        self.timed(|| self.inner.verify_draft(e, kv, d))
    }
    fn rollback_kv(&self, kv: &mut Self::KvCache, n: usize) -> Result<(), Self::Error> {
        self.inner.rollback_kv(kv, n)
    }
    fn decode_step(
        &self,
        e: &Self::AudioEncoding,
        kv: &mut Self::KvCache,
        t: TokenId,
    ) -> Result<StepOutput, Self::Error> {
        self.counters.scalar_decode.fetch_add(1, Ordering::Relaxed);
        self.timed(|| self.inner.decode_step(e, kv, t))
    }
    fn verify_batch_prefix(
        &self,
        rows: &[VerifyRow<'_, Self::AudioEncoding, Self::KvCache>],
    ) -> usize {
        self.inner.verify_batch_prefix(rows)
    }
    fn verify_batch(
        &self,
        rows: &mut [VerifyRow<'_, Self::AudioEncoding, Self::KvCache>],
    ) -> BatchResult<VerifyOutput, Self::Error> {
        let c = &self.counters;
        c.batch_verify.fetch_add(1, Ordering::Relaxed);
        c.batch_verify_rows
            .fetch_add(rows.len() as u64, Ordering::Relaxed);
        self.timed(|| self.inner.verify_batch(rows))
    }
    fn decode_batch_prefix(
        &self,
        rows: &[DecodeRow<'_, Self::AudioEncoding, Self::KvCache>],
    ) -> usize {
        self.inner.decode_batch_prefix(rows)
    }
    fn decode_batch(
        &self,
        rows: &mut [DecodeRow<'_, Self::AudioEncoding, Self::KvCache>],
    ) -> BatchResult<StepOutput, Self::Error> {
        let c = &self.counters;
        c.batch_decode.fetch_add(1, Ordering::Relaxed);
        c.batch_decode_rows
            .fetch_add(rows.len() as u64, Ordering::Relaxed);
        self.timed(|| self.inner.decode_batch(rows))
    }
}

// ---------------------------------------------------------------------------
// Synthetic Qwen3-ASR topology

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

struct Weights {
    map: HashMap<String, Tensor>,
    rng: Lcg,
}

impl Weights {
    fn put(&mut self, name: String, shape: &[usize], scale: f32, bias: f32) -> Result<(), Error> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| bias + self.rng.unit() * scale).collect();
        self.map
            .insert(name, Tensor::from_vec(data, shape, &Device::Cpu)?);
        Ok(())
    }
}

const SYNTHETIC_SEED: u64 = 0x5eed;
const SYNTHETIC_VOCAB: usize = 4_096;
const SYNTHETIC_EOS: u32 = 4_095;

fn synthetic_configs() -> (Qwen3AsrAudioConfig, Qwen3AsrTextConfig) {
    let audio = Qwen3AsrAudioConfig {
        num_mel_bins: 128,
        d_model: 256,
        encoder_layers: 2,
        encoder_attention_heads: 4,
        encoder_ffn_dim: 512,
        downsample_hidden_size: 32,
        output_dim: 512,
        n_window: 50,
        n_window_infer: 400,
    };
    let text = Qwen3AsrTextConfig {
        vocab_size: SYNTHETIC_VOCAB,
        hidden_size: 512,
        intermediate_size: 1_536,
        num_hidden_layers: 8,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        max_position_embeddings: 4_096,
    };
    (audio, text)
}

fn synthetic_backend() -> Result<Qwen3AsrBackend, Error> {
    let (a, t) = synthetic_configs();
    let mut w = Weights {
        map: HashMap::new(),
        rng: Lcg(SYNTHETIC_SEED),
    };
    let (d, c) = (a.d_model, a.downsample_hidden_size);
    let f_out = a.num_mel_bins.div_ceil(2).div_ceil(2).div_ceil(2);
    w.put("conv2d1.weight".into(), &[c, 1, 3, 3], 0.3, 0.0)?;
    w.put("conv2d1.bias".into(), &[c], 0.1, 0.0)?;
    for conv in ["conv2d2", "conv2d3"] {
        w.put(format!("{conv}.weight"), &[c, c, 3, 3], 0.2, 0.0)?;
        w.put(format!("{conv}.bias"), &[c], 0.1, 0.0)?;
    }
    w.put("conv_out.weight".into(), &[d, c * f_out], 0.05, 0.0)?;
    for i in 0..a.encoder_layers {
        let p = format!("layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            w.put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.06, 0.0)?;
            w.put(format!("{p}.self_attn.{n}.bias"), &[d], 0.02, 0.0)?;
        }
        w.put(
            format!("{p}.fc1.weight"),
            &[a.encoder_ffn_dim, d],
            0.06,
            0.0,
        )?;
        w.put(format!("{p}.fc1.bias"), &[a.encoder_ffn_dim], 0.02, 0.0)?;
        w.put(
            format!("{p}.fc2.weight"),
            &[d, a.encoder_ffn_dim],
            0.04,
            0.0,
        )?;
        w.put(format!("{p}.fc2.bias"), &[d], 0.02, 0.0)?;
        for ln in ["self_attn_layer_norm", "final_layer_norm"] {
            w.put(format!("{p}.{ln}.weight"), &[d], 0.0, 1.0)?;
            w.put(format!("{p}.{ln}.bias"), &[d], 0.0, 0.0)?;
        }
    }
    w.put("ln_post.weight".into(), &[d], 0.0, 1.0)?;
    w.put("ln_post.bias".into(), &[d], 0.0, 0.0)?;
    w.put("proj1.weight".into(), &[d, d], 0.06, 0.0)?;
    w.put("proj1.bias".into(), &[d], 0.02, 0.0)?;
    w.put("proj2.weight".into(), &[a.output_dim, d], 0.06, 0.0)?;
    w.put("proj2.bias".into(), &[a.output_dim], 0.02, 0.0)?;
    let encoder_vb = VarBuilder::from_tensors(std::mem::take(&mut w.map), DType::F32, &Device::Cpu);
    let encoder = Qwen3AsrAudioEncoder::load(a, encoder_vb)?;

    let (h, i, hd) = (t.hidden_size, t.intermediate_size, t.head_dim);
    let (nh, nkv) = (t.num_attention_heads, t.num_key_value_heads);
    w.put(
        "thinker.model.embed_tokens.weight".into(),
        &[t.vocab_size, h],
        1.0,
        0.0,
    )?;
    for l in 0..t.num_hidden_layers {
        let p = format!("thinker.model.layers.{l}");
        for (n, len) in [
            ("input_layernorm", h),
            ("post_attention_layernorm", h),
            ("self_attn.q_norm", hd),
            ("self_attn.k_norm", hd),
        ] {
            w.put(format!("{p}.{n}.weight"), &[len], 0.3, 1.0)?;
        }
        for (n, shape) in [
            ("self_attn.q_proj", [nh * hd, h]),
            ("self_attn.k_proj", [nkv * hd, h]),
            ("self_attn.v_proj", [nkv * hd, h]),
            ("self_attn.o_proj", [h, nh * hd]),
            ("mlp.gate_proj", [i, h]),
            ("mlp.up_proj", [i, h]),
            ("mlp.down_proj", [h, i]),
        ] {
            w.put(format!("{p}.{n}.weight"), &shape, 0.05, 0.0)?;
        }
    }
    w.put("thinker.model.norm.weight".into(), &[h], 0.3, 1.0)?;
    w.put(
        "thinker.lm_head.weight".into(),
        &[t.vocab_size, h],
        1.0,
        0.0,
    )?;
    let decoder_vb = VarBuilder::from_tensors(w.map, DType::F32, &Device::Cpu);
    let decoder = Qwen3AsrDecoder::load(t, decoder_vb.pp("thinker"))?;
    let config = Qwen3AsrBackendConfig {
        prompt_prefix: vec![1, 2, 3],
        audio_pad_id: 7,
        prompt_suffix: vec![4, 5],
        eos_token: SYNTHETIC_EOS,
        stop_tokens: vec![SYNTHETIC_EOS],
        max_audio_samples: 30 * 16_000,
        return_logits: false,
    };
    Ok(Qwen3AsrBackend::new(encoder, decoder, config)?)
}

/// Deterministic per-stream audio: a tone whose pitch depends on the stream,
/// plus low-level noise.
fn audio(stream: usize, samples: usize) -> Vec<i16> {
    let mut rng = Lcg(0xa0d1 + stream as u64);
    let hz = 180.0 + 37.0 * stream as f32;
    (0..samples)
        .map(|n| {
            let t = n as f32 / 16_000.0;
            let v = 0.3 * (t * hz * std::f32::consts::TAU).sin() + 0.02 * rng.unit();
            (v * 32_767.0) as i16
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Workload

struct StreamRun {
    first_partial: Option<Duration>,
    ttfs: Duration,
    tokens: Vec<TokenId>,
}

fn ids(tokens: &[TokenId]) -> String {
    tokens
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn drive<B>(c: &Coordinator<B>, pcm: &[i16], frame: usize, pace: f64) -> Result<StreamRun, Error>
where
    B: DevlBackend + Clone + Send + Sync + 'static,
    B::AudioEncoding: Send,
{
    let s = c.open_stream()?;
    let started = Instant::now();
    s.send(&ClientMessage::Start {
        version: PROTOCOL_VERSION,
        format: AudioFormat::mono_16k_s16(),
    })?;
    let mut credit = 0u64;
    let mut first_partial = None;
    let mut handle = |e: ServerEvent, credit: &mut u64| -> Result<Option<String>, Error> {
        match e {
            ServerEvent::Started { limits, .. } => *credit += limits.initial_credit_samples,
            ServerEvent::Credit { samples } => *credit += samples,
            ServerEvent::Partial { .. } => {
                first_partial.get_or_insert_with(|| started.elapsed());
            }
            ServerEvent::Final { text, .. } => return Ok(Some(text)),
            other => return Err(format!("unexpected event {other:?}").into()),
        }
        Ok(None)
    };
    let frames: Vec<&[i16]> = pcm.chunks(frame).collect();
    for (seq, chunk) in frames.iter().enumerate() {
        // Pacing relative to real time from the stream's start.
        let due = (pace > 0.0)
            .then(|| started + Duration::from_secs_f64((seq * frame) as f64 / 16_000.0 / pace));
        loop {
            let now = Instant::now();
            let wait_pace = due.is_some_and(|due| now < due);
            if !wait_pace && credit >= chunk.len() as u64 {
                break;
            }
            let timeout = match due {
                Some(due) if wait_pace => due - now,
                _ => Duration::from_secs(60),
            };
            if let Some(e) = s.recv_event_timeout(timeout) {
                handle(e, &mut credit)?;
            } else if !wait_pace {
                return Err("timed out waiting for credit".into());
            }
        }
        credit -= chunk.len() as u64;
        s.send(&ClientMessage::Audio(AudioFrame::from_s16(
            seq as u64, chunk,
        )))?;
    }
    let committed = Instant::now();
    s.send(&ClientMessage::Commit {
        frames: frames.len() as u64,
    })?;
    loop {
        let e = s
            .recv_event_timeout(Duration::from_secs(600))
            .ok_or("timed out waiting for final")?;
        if let Some(text) = handle(e, &mut credit)? {
            let tokens = text
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<TokenId>, _>>()?;
            return Ok(StreamRun {
                first_partial,
                ttfs: committed.elapsed(),
                tokens,
            });
        }
    }
}

struct Round {
    wall: Duration,
    runs: Vec<StreamRun>,
    calls: [u64; 8],
}

fn round<B>(
    backend: &B,
    session: SessionConfig,
    args: &Args,
    size: usize,
    audio: &[Vec<i16>],
) -> Result<Round, Error>
where
    B: DevlBackend + Clone + Send + Sync + 'static,
    B::AudioEncoding: Send,
{
    let counters = Arc::new(Counters::default());
    let counting = Counting {
        inner: backend.clone(),
        counters: Arc::clone(&counters),
    };
    let mut config = models::coordinator_config(
        session,
        Some(30 * 16_000),
        args.workers,
        args.streams.max(1),
        args.cadence_ms,
    );
    config.scheduler.max_concurrent_drafts = args.drafts;
    config.batching = BatchingConfig {
        max_batch_size: size,
        draft_wait: Duration::from_millis(args.wait_ms),
    };
    let c = Coordinator::new(counting, ids, config)?;
    let frame = (args.frame_ms * 16) as usize;
    let epoch = Instant::now();
    let runs = thread::scope(|scope| {
        let handles: Vec<_> = audio
            .iter()
            .map(|pcm| scope.spawn(|| drive(&c, pcm, frame, args.pace)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("stream thread panicked"))
            .collect::<Result<Vec<_>, Error>>()
    })?;
    let wall = epoch.elapsed();
    c.shutdown();
    Ok(Round {
        wall,
        runs,
        calls: counters.snapshot(),
    })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1_000.0
}

fn run() -> Result<(), Error> {
    let args = parse_args()?;
    let (backend, model_id, default_tokens) = match &args.model {
        Some(dir) => {
            let (backend, _) = models::load_qwen3_asr(std::path::Path::new(dir))?;
            (backend, format!("Qwen3-ASR checkpoint at {dir}"), 512)
        }
        None => (
            Arc::new(synthetic_backend()?),
            format!(
                "synthetic Qwen3-ASR topology (random weights, seed {SYNTHETIC_SEED:#x}; \
                 decoder 8x512, vocab {SYNTHETIC_VOCAB}; encoder 2x256)"
            ),
            48,
        ),
    };
    let session = SessionConfig {
        max_tokens: args.max_tokens.unwrap_or(default_tokens),
        enable_checkpoint_promotion: false,
    };
    let audio: Vec<Vec<i16>> = (0..args.streams)
        .map(|i| {
            let ms = args.lengths_ms[i % args.lengths_ms.len()];
            self::audio(i, (ms * 16) as usize)
        })
        .collect();

    println!(
        "| max batch | round | wall s | streams/s | tokens/s | TTFS p50 / p90 / max ms | first partial p50 ms | batched verify calls (rows/call) | batched decode calls (rows/call) | scalar verify / decode calls | model time s | divergent streams |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut reference: Option<Vec<Vec<TokenId>>> = None;
    let mut divergences = Vec::new();
    for &size in &args.sizes {
        // Warm-up round, not reported.
        round(&backend, session, &args, size, &audio)?;
        for r in 0..args.rounds {
            let out = round(&backend, session, &args, size, &audio)?;
            let tokens: Vec<_> = out.runs.iter().map(|s| s.tokens.clone()).collect();
            let reference = reference.get_or_insert_with(|| tokens.clone());
            let mut divergent = 0;
            for (i, (a, b)) in reference.iter().zip(&tokens).enumerate() {
                if a != b {
                    divergent += 1;
                    let at = a.iter().zip(b).take_while(|(x, y)| x == y).count();
                    divergences.push(format!(
                        "size {size} round {r} stream {i}: first differing position {at} of {} / {}",
                        a.len(),
                        b.len()
                    ));
                }
            }
            let mut ttfs: Vec<f64> = out.runs.iter().map(|s| ms(s.ttfs)).collect();
            ttfs.sort_by(f64::total_cmp);
            let mut partial: Vec<f64> = out
                .runs
                .iter()
                .filter_map(|s| s.first_partial.map(ms))
                .collect();
            partial.sort_by(f64::total_cmp);
            let generated: usize = tokens.iter().map(Vec::len).sum();
            let secs = out.wall.as_secs_f64();
            let [sv, sd, bv, bvr, bd, bdr, _enc, nanos] = out.calls;
            let per = |rows: u64, calls: u64| {
                if calls == 0 {
                    "0".to_string()
                } else {
                    format!("{calls} ({:.2})", rows as f64 / calls as f64)
                }
            };
            println!(
                "| {size} | {r} | {secs:.2} | {:.2} | {:.1} | {:.0} / {:.0} / {:.0} | {} | {} | {} | {sv} / {sd} | {:.2} | {divergent} |",
                out.runs.len() as f64 / secs,
                generated as f64 / secs,
                percentile(&ttfs, 50.0),
                percentile(&ttfs, 90.0),
                percentile(&ttfs, 100.0),
                if partial.is_empty() {
                    "none".to_string()
                } else {
                    format!("{:.0}", percentile(&partial, 50.0))
                },
                per(bvr, bv),
                per(bdr, bd),
                nanos as f64 / 1e9,
            );
        }
    }
    println!();
    if divergences.is_empty() {
        println!(
            "Final token parity: every stream in every round matched the first configuration."
        );
    } else {
        println!("Final token divergences against the first configuration:");
        for d in &divergences {
            println!("- {d}");
        }
    }
    println!();
    println!("Provenance:");
    println!("- model: {model_id}");
    println!("- device and dtype: CPU, f32");
    println!(
        "- host: {} {}, {} logical CPUs",
        std::env::consts::OS,
        std::env::consts::ARCH,
        thread::available_parallelism().map_or(0, |n| n.get())
    );
    let sha = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".into());
    println!("- commit: {sha}");
    println!(
        "- workload: {} streams, lengths {:?} ms, frame {} ms, pace {}, cadence {} ms, max tokens {}, workers {}, max drafts {}, wait {} ms, {} measured rounds after one warm-up",
        args.streams,
        args.lengths_ms,
        args.frame_ms,
        args.pace,
        args.cadence_ms,
        session.max_tokens,
        args.workers,
        args.drafts,
        args.wait_ms,
        args.rounds,
    );
    println!(
        "- command: {}",
        std::env::args().collect::<Vec<_>>().join(" ")
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("batch_load: {e}");
        std::process::exit(1);
    }
}
