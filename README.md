<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/njetty/devl-rs/main/assets/icon-ink.svg">
  <img src="https://raw.githubusercontent.com/njetty/devl-rs/main/assets/icon-paper.svg" width="48" height="48" alt="">
</picture>

# devl-rs

An independent, unofficial Rust implementation of **DEVL: Decode Early, Verify Late** by Doyeob Kim ([arXiv:2611.20064](https://arxiv.org/abs/2611.20064)). This project has no affiliation with, and is not endorsed by, the paper author or Nari Labs.

Offline speech recognition models typically achieve lower error rates than streaming-trained models, but running them only after turn end places the entire decode time on the critical path before a response can begin. `devl-rs` bridges this gap by running periodic speculative drafts over incoming audio and verifying the latest draft against the complete utterance in a single parallel forward pass at commit time to reduce time-to-final-segment (TTFS). With equivalent deterministic inference, the final tokens match offline greedy decoding.

## Workspace Architecture

```text
                       +-------------------+
                       |       devl        |
                       |   (facade crate)  |
                       +-------------------+
                          /             \
                         v               v (optional: candle / metal / cuda)
          +-------------------+     +-------------------+
          |     devl-core     | <-- |    devl-candle    |
          | (trait, session,  |     | (Candle Whisper,  |
          |  scheduler, mock) |     |  Qwen3-ASR,       |
          +-------------------+     |  Nemotron)        |
                    ^               +-------------------+
                    |                         ^
                    |                         | (optional: candle)
          +-------------------------------------------+
          |          devl-server (source only)        |
          | (contract, coordinator, HTTP, WebSocket)  |
          +-------------------------------------------+
```

| Crate | Responsibility | Features |
| :--- | :--- | :--- |
| `devl` | Top-level facade re-exporting `devl-core` (`devl::*`, `devl::core`) and optional backends (`devl::candle`). | `candle`, `metal`, `cuda`, `test-utils` |
| `devl-core` | Runtime- and transport-agnostic core crate (zero ML or networking dependencies). Owns `DevlBackend`, `DevlSession`, single-pass verification and KV rollback, `PriorityScheduler`, and `MockBackend`. | `test-utils` |
| `devl-candle` | Local inference backend over `candle-core`, `candle-nn`, and `candle-transformers` for Whisper and Qwen3-ASR, and on `main` (unreleased) Nemotron 3.5 Transcribe. | `metal`, `cuda` |
| `devl-server` | Streaming contract, session coordinator, HTTP and WebSocket adapters, and a local server binary. Source-distributed, not on crates.io. | `mock` (default), `candle` |

See [docs/ARCHITECTURE.md](https://github.com/njetty/devl-rs/blob/main/docs/ARCHITECTURE.md) for trait signatures, exactness invariants, session states, and scheduler preemption rules, and [docs/ROADMAP.md](https://github.com/njetty/devl-rs/blob/main/docs/ROADMAP.md) for the multi-release plan.

## Usage

### Distribution

| Path | What it contains | How to get it |
| :--- | :--- | :--- |
| crates.io `0.2.0` | `devl-core`, `devl-candle` (Whisper, Qwen3-ASR), `devl` | `devl = "0.2.0"` |
| Release tag `v0.2.0` | The same crates plus `devl-server` (mock, Whisper, Qwen3-ASR backends; no batching, no observer) | `git clone --branch v0.2.0`, see [Local server](#local-server) |
| `main` (unreleased) | Additionally: opt-in batched execution in `devl-core` and `devl-server`, `ReplayHistory`, the coordinator observer, and the Nemotron 3.5 Transcribe backend in `devl-candle` | Git dependency or checkout pinned to a commit |

Unreleased APIs can change before the next release. Depend on the top-level
`devl` facade crate (optionally enabling `candle`, `metal`, `cuda`, or
`test-utils`), or depend directly on `devl-core` when implementing a custom
inference backend:

```toml
# Facade crate (core only by default)
[dependencies]
devl = "0.2.0"

# Facade crate with Candle backend (or features = ["metal"] / ["cuda"])
# devl = { version = "0.2.0", features = ["candle"] }

# Core protocol only (zero ML dependencies)
# devl-core = "0.2.0"

# Unreleased features from main, pinned to a commit
# devl = { git = "https://github.com/njetty/devl-rs", rev = "<commit>", features = ["candle"] }
```

`devl-server` is not published to crates.io. Use it from a checkout or with
`cargo install --git` as described in [Local server](#local-server); a library
dependency on it also needs a `git` source.

### Supported models and devices

Only the configurations below have recorded results in this repository. Other
devices, dtypes, and checkpoints may compile but are not covered by a recorded
run.

| Backend | Checkpoint | Recorded configuration | Notes |
| :--- | :--- | :--- | :--- |
| Whisper | Hugging Face Whisper layout; `openai/whisper-tiny.en` was measured | CPU, F32 (see [Measured Whisper TTFS](#measured-whisper-ttfs)) | Up to 30 s per utterance. `--features metal` is compile-checked in CI. Scalar execution only. |
| Qwen3-ASR | `Qwen/Qwen3-ASR-1.7B` at the pinned revision only | CPU, F32, greedy parity on five clips | Up to 120 s by default. Batched execution on CPU F32 only; real-checkpoint batched parity is not measured. |
| Nemotron 3.5 Transcribe (`main` only) | `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` at revision `c176676` only | CUDA (GB10), BF16 language model and F32 audio model, one fixture | Single chunk, at most 639999 samples (just under 40 s). Scalar only. Not routed through `devl-server`. See [Nemotron 3.5 Transcribe](#nemotron-35-transcribe). |

Model weights, audio fixtures, and reference outputs are never committed or
packaged. Tests that need them are opt-in and skip or are `#[ignore]`d without
them.

On ARM64 Linux, add the following to your application's workspace root
`Cargo.toml` if you enable Candle. It avoids an upstream FP16 assembly build
error in unoptimized dev builds.

```toml
[profile.dev.package.gemm-f16]
opt-level = 3

[profile.dev.package.gemm-common]
opt-level = 3
```

## Local Whisper examples

Use a local Hugging Face Whisper checkpoint directory with `config.json` and
a single `model.safetensors` file. For example, use `openai/whisper-tiny.en` for
English audio. The examples use F32 inference, a built-in Slaney mel filter
bank, and an English transcription prompt. Each input must be a nonempty
16 kHz mono PCM16 or IEEE Float32 WAV, at most 30 seconds long.

Run from the repository root with paths to your local files:

```bash
model=/path/to/whisper-tiny.en
wav=/path/to/sample_16k_mono.wav
other_wav=/path/to/another_16k_mono.wav

cargo run --release -p devl --features candle --example file_stream -- cpu "$model" "$wav"
cargo run --release -p devl --features candle --example multi_stream -- cpu "$model" "$wav" "$other_wav"
cargo run --release -p devl --features candle --example bench_ttfs -- cpu "$model" "$wav" "$other_wav" > ../ttfs.json
```

On Apple Silicon, use `--features metal` and pass `metal` in place of `cpu`
to run on the first Metal device.

- `file_stream` replays 100 ms chunks as fast as the session can process them.
  It drafts every two seconds of audio before the final chunk, with an earlier
  checkpoint for shorter inputs spanning multiple chunks. It emits JSON lines
  containing draft tokens and final tokens with verified prefix statistics.
- `multi_stream` shares the model across two or more sessions and uses one
  inference worker. The replay producer submits commits while the first draft
  is at a decode-step boundary, allowing the running draft to yield and pending
  drafts for ending streams to be evicted. A draft that reaches EOS in prefill
  can complete before the producer submits the commits. Each stream's TTFS
  includes its queue wait and delivery of its remaining audio to its session.
- `bench_ttfs` measures one trial per WAV argument in order. Repeat paths to
  collect repeated trials. It runs the uncached offline greedy reference first
  on each fixture, then replays the same PCM through DEVL with checkpoint
  promotion disabled. Offline timing starts with full PCM available. DEVL
  timing starts after the final chunk has been pushed. Both stop when the final
  tokens are available and the device has synchronized. Model and WAV loading
  are outside the measurements. The harness reports draft work separately.

Both `file_stream` and `bench_ttfs` accept an optional
`--tokenizer <path>` flag pointing at a Whisper `tokenizer.json`. With it,
the emitted JSON adds a `transcript` field alongside the tokens: `file_stream`
adds it to each draft event and to the final event, and `bench_ttfs` adds
`offline_transcript` and `devl_transcript` to each per-fixture sample. Each
hypothesis is decoded once and the same text is reused for emission and WER
scoring. Token-only invocations are unchanged.

The scoped flags are command-specific: `file_stream` accepts `--tokenizer` only,
`multi_stream` accepts neither flag, and `bench_ttfs` accepts both. A command
that does not accept a flag rejects it; unknown options, repeated flags, and
flags with a missing value are rejected as well. Legacy positional
invocations (`<cpu|metal> <model-dir> <audio.wav>...`) are unchanged.

`bench_ttfs` also accepts an optional `--references <path>` flag pointing at a
JSON object mapping WAV file basenames to reference transcripts (for example
`{"sample.wav": "the reference transcript"}`). It requires `--tokenizer`.
When both flags are given, each per-fixture sample additionally reports
`reference_words`, `offline_wer`, and `devl_wer`, and the summary reports
`reference_words`, `offline_wer_errors`, `devl_wer_errors`, `offline_wer`,
and `devl_wer` across the corpus.

WER is normalized and aggregated as follows. Reference and hypothesis text are
lowercased and split on any non-alphanumeric character into word tokens (so
punctuation and case differences do not affect the score). Per fixture, the
word error rate is the word-level Levenshtein distance (substitutions +
deletions + insertions) divided by the reference word count. The corpus score
is the total word error count over the total reference word count across all
fixtures (micro averaging), not a macro average of per-fixture scores. A
reference missing for a fixture, a reference that normalizes to no words, or
two distinct fixture paths sharing one WAV basename are all hard errors rather
than skipped samples; deliberate repeats of the same path are allowed.

The benchmark emits one JSON object with the executable argument vector,
working directory, selected environment settings, checkout SHA and status,
hardware, model, device, dtype, content identifiers (Git blob hashes) for
model files and fixtures — plus the `tokenizer.json` and the references file
when those flags are used — and per-trial results. Run the Cargo command
above from a clean checkout to tie the binary to the recorded SHA. The summary
reports the median (averaging the two middle observations for an even sample
count), nearest-rank p99, accepted tokens divided by total verified draft
tokens (`null` when no draft tokens were verified), and exact token-match
rate. A parity mismatch produces the JSON report and a nonzero exit status.

## Nemotron 3.5 Transcribe

`devl_candle::nemotron_transcribe::NemotronTranscribeBackend` (also
`devl::candle::nemotron_transcribe` with the `candle` feature) implements
`DevlBackend` for `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` with replay
rollback of the Mamba-2 decoder state. It is on `main` only, not in the `0.2.0`
crates, and it is a library backend: `devl-server` does not route to it and it
has no batched path.

- **Checkpoint:** revision `c17667641642c4265ff2b7037dd101b7d4567634` only, a
  directory with its `config.json` and the single 67496013734-byte
  `model.safetensors` (sha256 in `docs/ARCHITECTURE.md` Section 8.2). The
  loader checks the byte size and rejects unsupported configuration options.
  FP8, NVFP4, and converted variants are unsupported.
- **Input:** one clip of 16 kHz mono samples in `[-1, 1]`, from 160 to 639999
  samples (just under 40 s). Longer audio is rejected, not truncated. Every
  draft re-encodes the whole clip.
- **Output:** token ids with stop id 11. This crate has no Nemotron
  detokenizer; convert ids with the checkpoint's tokenizer.
- **Devices:** the real checkpoint was run only on an NVIDIA GB10 with
  `--features cuda`, BF16 language model and F32 audio model. CPU and other
  dtypes are covered only by tests on a tiny synthetic model.
- **Memory:** the opt-in tests refuse to start below 80 GiB `MemAvailable`. On
  the GB10 (121 GiB shared memory), `MemAvailable` fell to about 52 GB while the
  checkpoint was loaded.
- **Parity:** on one fixture, offline, streaming-session, and forced-rollback
  runs reproduced all 53 upstream BF16 greedy ids. Parity with upstream is
  established for that fixture only (`docs/ARCHITECTURE.md` Sections 8.13
  and 8.14).

```rust
use std::path::Path;

use candle_core::{DType, Device};
use devl_candle::nemotron_transcribe::{NemotronBackendConfig, NemotronTranscribeBackend};
use devl_core::{DevlSession, SessionConfig};

// 16 kHz mono samples in [-1, 1], at most 639999 samples.
let pcm: Vec<f32> = load_clip()?;
let device = Device::new_cuda(0)?;
let backend = NemotronTranscribeBackend::load(
    Path::new("/path/to/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"),
    DType::BF16,
    &device,
    NemotronBackendConfig::default(),
)?;
let config = SessionConfig {
    max_tokens: 512,
    enable_checkpoint_promotion: false,
};
let mut session = DevlSession::new(&backend, config)?;
let (head, tail) = pcm.split_at(2 * 16_000);
session.push_audio(head)?;
let _draft = session.run_draft()?;
session.push_audio(tail)?;
let result = session.commit()?;
println!("{:?}", result.tokens);
```

A compile-checked version of this example is in the rustdoc of
`devl_candle::nemotron_transcribe::backend`.
`max_tokens` must not exceed `NemotronBackendConfig::max_generated_tokens + 1`
(default 512).

The real-checkpoint comparisons are opt-in and skip unless
`DEVL_NEMOTRON_CKPT` is set. Besides the checkpoint, the directory must contain
the upstream reference outputs: `sample1.wav` for both tests, `reference.json`
(Section 8.12) for the backend test, and `parity-reference.json` and
`parity-reference.safetensors` from
`crates/devl-candle/tests/tools/nemotron_transcribe_reference.py` (Section 8.13)
for the primitives test. The procedure is in `docs/ARCHITECTURE.md` Sections
8.11 to 8.13. Run the tests one at a time:

```bash
DEVL_NEMOTRON_CKPT=/path/to/checkpoint cargo test -p devl-candle --release --features cuda \
  --test nemotron_transcribe_reference -- --nocapture
DEVL_NEMOTRON_CKPT=/path/to/checkpoint cargo test -p devl-candle --release --features cuda \
  --test nemotron_transcribe_backend_reference -- --nocapture
```

## Local server

`devl-server` (in `crates/devl-server`) is distributed as source for v0.2.0.
It is not published to crates.io (`publish = false`); `devl-core`, `devl-candle`,
and `devl` are the published crates. Run it from a checkout of the release tag:

```bash
git clone --branch v0.2.0 https://github.com/njetty/devl-rs.git
cd devl-rs
cargo run -p devl-server
```

`Cargo.lock` is not committed, so dependencies resolve to the newest versions
allowed by the manifests when you build. Use `cargo install --git
https://github.com/njetty/devl-rs --tag v0.2.0 devl-server` to install the
binary instead; `--locked` is not usable. `devl-server` serves the streaming
contract in [docs/SERVER_CONTRACT.md](https://github.com/njetty/devl-rs/blob/main/docs/SERVER_CONTRACT.md)
over HTTP and WebSocket from one process. Both listeners share one
coordinator, so they share one worker pool and one `PriorityScheduler`. It is a
local development and smoke-test server: no TLS, authentication, or rate
limiting, and no hosted deployment or availability guarantee.

The `--max-batch-size` and `--batch-wait-ms` options, the `observer_log` and
`batch_load` examples, and the observer API are on `main` after `v0.2.0`.
Run them from a `main` checkout (or `cargo install --git
https://github.com/njetty/devl-rs --rev <commit> devl-server`). The examples
do not exist at the `v0.2.0` tag, and its binary rejects the two options.

### Quick start with the mock backend

The default backend is the deterministic `MockBackend`. Its tokens are
synthetic, so the transcript is a list of token ids, not speech. It needs no
model files and runs in CI.

```bash
# Terminal 1: HTTP on :8080, WebSocket on :8081. Close stdin (Ctrl-D) to stop.
cargo run -p devl-server

# Terminal 2: any mono 16 kHz signed 16-bit WAV, or raw little-endian s16 samples.
cargo run -p devl-server --example stream_client -- \
  --transport http --addr 127.0.0.1:8080 clip.wav
cargo run -p devl-server --example stream_client -- \
  --transport ws --addr 127.0.0.1:8081 clip.wav
```

After replay, `stream_client` prints the collected server events as JSON lines (`started`,
`credit`, `partial`, then one `final`, `cancelled`, or `error`) and exits
nonzero unless the stream ends with `final`. It respects audio credit.
`--realtime` paces frames at real time, `--frame-ms <ms>` sets the frame size
(default 500), and `--no-commit` leaves the end of the turn to server
endpointing. Pass port `0` to `--http` and `--ws` to let the OS pick ports; the
server prints the bound addresses (`ready`, `http`, and `ws` lines) on stdout.

### Real models

Real backends need the `candle` feature and local checkpoints. Weights and
audio are never committed or packaged.

```bash
# Whisper (openai/whisper-tiny.en layout: config.json, model.safetensors, tokenizer.json)
cargo run --release -p devl-server --features candle -- \
  --backend whisper --model /path/to/whisper-tiny.en

# Qwen3-ASR: the pinned revision only (see docs/ARCHITECTURE.md Section 6.1 and 6.7)
cargo run --release -p devl-server --features candle -- \
  --backend qwen3-asr --model /path/to/Qwen3-ASR-1.7B
```

Both run F32 on the CPU. Whisper reads `--tokenizer` (default
`<model>/tokenizer.json`) for transcript text and accepts at most 30 s of
audio per stream; the server enforces that as the stream sample limit. The
Qwen3-ASR snapshot must be `Qwen/Qwen3-ASR-1.7B` at revision
`7278e1e70fe206f11671096ffdd38061171dd6e5`, downloaded with
`huggingface_hub.snapshot_download(..., revision=..., local_dir=...)`. The
loader rejects other shard sizes, and the shard sha256 values are listed in
`docs/ARCHITECTURE.md` Section 6.1. Its text comes from the snapshot's
`vocab.json` and `merges.txt`, decodes only the ids after the checkpoint's
`<asr_text>` marker, and drops the `language ...` header. The stream sample
limit is the backend's 120 s default (`DEFAULT_MAX_AUDIO_SAMPLES`). Other
Qwen3-ASR checkpoints and revisions are unsupported. The Qwen3-ASR tokenizer
path was checked only on the clips listed in the pull request that added it.

### Server options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--backend` | `mock` | `mock`, `whisper`, or `qwen3-asr` (the last two need `--features candle`). |
| `--model`, `--tokenizer` | none | Checkpoint directory and optional Whisper `tokenizer.json`. |
| `--http`, `--ws` | `127.0.0.1:8080`, `127.0.0.1:8081` | Listen addresses; `off` disables a listener. |
| `--workers`, `--max-streams` | 2, 8 | Inference workers and simultaneous streams. Extra streams get an `internal` error ("stream limit reached"); HTTP answers 503. |
| `--draft-cadence-ms` | 2000 | Audio between checkpoint drafts. |
| `--max-batch-size`, `--batch-wait-ms` | 1, 0 | Opt-in batched inference (`main` only): rows per model call (1 keeps scalar execution) and the maximum draft collection delay. Batched Qwen3-ASR execution is CPU `f32` only; see `docs/SERVER_CONTRACT.md`, Batching. |

### Opt-in batching

Batching is off by default (`--max-batch-size 1`). With a larger value the
coordinator admits up to that many draft or commit rows per model call and
waits at most `--batch-wait-ms` to collect drafts; commits never wait. The wire
protocol is unchanged. Only backends with batched hooks batch: the mock
backend (up to 8 rows) and Qwen3-ASR on CPU `f32` (up to 8 rows). Whisper runs
every row through its scalar methods. Batched rows can round differently from
scalar rows near logit ties, so use `--max-batch-size 1` when scalar token
parity is required. Semantics are in `docs/SERVER_CONTRACT.md`, Batching.

```bash
# Mock backend, batches of up to 4 rows, 5 ms draft collection delay
cargo run -p devl-server -- --max-batch-size 4 --batch-wait-ms 5

# Pinned Qwen3-ASR checkpoint, batched on the CPU
cargo run --release -p devl-server --features candle -- \
  --backend qwen3-asr --model /path/to/Qwen3-ASR-1.7B --max-batch-size 4 --batch-wait-ms 5
```

`batch_load` compares batch sizes in one process without a server or a
checkpoint. Without `--model` it builds a synthetic Qwen3-ASR topology with
deterministic random weights; its tokens are not speech and its timings
reflect scheduling and CPU kernel cost for that shape only. Recorded runs and
their provenance are in `docs/SERVER_CONTRACT.md`, Batching load comparison.

```bash
cargo run --release -p devl-server --features candle --example batch_load -- \
  --streams 8 --sizes 1,4,8 --pace 0
```

### Observer and telemetry

The coordinator reports per-stream lifecycle and per-job timing events to an
optional `CoordinatorObserver`. None is installed by default, and the
`devl-server` binary installs none, so observation is a library integration:

```rust
use std::sync::Arc;
use std::sync::mpsc::sync_channel;

use devl_server::{Coordinator, CoordinatorHooks, ObserverEvent};

let (tx, rx) = sync_channel::<ObserverEvent>(4096);
let hooks = CoordinatorHooks::new().observer(Arc::new(move |event: &ObserverEvent| {
    // Never block on the inference path: drop the event if the channel is full.
    let _ = tx.try_send(*event);
}));
let coordinator = Coordinator::with_hooks(backend, detokenize, config, hooks)?;
// Read `rx` on another thread and export events as needed.
```

Events carry the coordinator's stream id, the scheduler job sequence number,
counts, reasons, monotonic `Instant`s, and `Duration`s. They never carry
audio, token ids, or transcript text. `on_event` runs synchronously on
connection and worker threads, so it should only forward the event. Event
kinds, ordering, and cancellation rules are in `docs/SERVER_CONTRACT.md`,
Observation, and the `devl_server::observer` rustdoc.

`observer_log` runs this setup end to end with the mock backend. It serves
HTTP and WebSocket on loopback ports chosen by the OS, drives concurrent
streams through them with the reference client, shuts down, and prints JSON
lines: one `client` line per stream with its terminal event, one `observer`
line per event (`t_us` from process start; durations in microseconds), and a
`summary` line. It exits nonzero unless every stream ends with `final`, every
admitted stream is released, and no event was dropped. No model files are
needed.

```bash
cargo run -p devl-server --example observer_log
cargo run -p devl-server --example observer_log -- \
  --streams 4 --max-batch-size 4 --batch-wait-ms 5
cargo run -p devl-server --example observer_log -- \
  --transport ws --streams 1 clip.wav
```

Output of `observer_log --transport ws --streams 1` (the `client` line is omitted):

```text
{"event":"stream_opened","source":"observer","stream":1,"t_us":11281}
{"batch_jobs":1,"event":"job_started","job":"draft","queued_us":27,"seq":1,"source":"observer","stream":1,"t_us":13015}
{"elapsed_us":19,"event":"job_finished","job":"draft","outcome":"completed","seq":1,"source":"observer","stream":1,"t_us":13035}
{"audio_samples":16000,"event":"partial_queued","revision":0,"source":"observer","stream":1,"t_us":13054}
{"batch_jobs":1,"event":"job_started","job":"draft","queued_us":13,"seq":2,"source":"observer","stream":1,"t_us":14259}
{"elapsed_us":4,"event":"job_finished","job":"draft","outcome":"completed","seq":2,"source":"observer","stream":1,"t_us":14263}
{"audio_samples":32000,"event":"partial_queued","revision":1,"source":"observer","stream":1,"t_us":14268}
{"automatic":false,"event":"commit_accepted","source":"observer","stream":1,"t_us":14949}
{"batch_jobs":1,"event":"job_started","job":"commit","queued_us":10,"seq":3,"source":"observer","stream":1,"t_us":14960}
{"elapsed_us":19,"event":"job_finished","job":"commit","outcome":"completed","seq":3,"source":"observer","stream":1,"t_us":14979}
{"event":"stream_ended","open_for_us":3710,"reason":"final","source":"observer","stream":1,"t_us":14991}
{"event":"stream_released","since_end_us":60,"source":"observer","stream":1,"t_us":15051}
{"commit_jobs":1,"draft_jobs":2,"dropped_events":0,"finals":1,"max_batch_jobs":1,"max_batch_size":1,"opened":1,"released":1,"source":"summary","streams":1}
```

The values vary from run to run and describe the mock backend only; they are
not latency measurements.

### Feature flags

Feature flags of the `devl-server` crate: `mock` (default; enables
`devl-core/test-utils` for the mock backend) and `candle` (Whisper and
Qwen3-ASR backends, tokenizers). The library itself needs neither.
`metal` and `cuda` are not exposed by `devl-server`; the smoke path was run on
the CPU only.

### Transports

- **HTTP:** `POST /v1/stream`, `Content-Type: application/vnd.devl.stream`,
  one stream per request. The request body is chunked length-prefixed records
  (JSON control messages and binary audio frames); the response is a chunked
  `application/x-ndjson` event stream that starts before the upload ends. HTTP/1.1
  only, one stream per connection. Use `stream_client` or the record encoders in
  `devl_server::http`; hand-building the length-prefixed body is impractical.
- **WebSocket:** `ws://host:port`, JSON text frames for control messages and
  events, binary frames for audio (`docs/SERVER_CONTRACT.md`, "Audio frame
  envelope"). One stream per connection.

Audio is 16 kHz mono, signed 16-bit (`s16le`) or `f32le`. A client sends
`start`, audio frames within the granted credit, then `commit` with the frame
count, and receives one `final`. A dropped connection releases the stream
without events.

### Endpointing

By default the client decides when to `commit`. With `--end-silence-ms <ms>`
the server installs `SilenceEndpointPolicy` per stream: after speech, that much
trailing silence ends the turn and produces the final without a client commit.
Related options: `--speech-threshold <peak>` (default 0.01, peak absolute
sample in 0 to 1 that counts as speech), `--checkpoint-silence-ms <ms>` (request
an extra draft after a pause), and `--max-turn-ms <ms>` (end the turn after that
much audio). Resolution is one audio frame, so the end of the turn is detected
at a frame boundary. This reference policy is not a production voice activity
detector. Example, using `--no-commit` on the client:

```bash
cargo run -p devl-server -- --end-silence-ms 700
cargo run -p devl-server --example stream_client -- \
  --transport ws --addr 127.0.0.1:8081 --no-commit clip_with_trailing_silence.wav
```

### Supported limits

- One utterance per stream and one stream per connection. Multiple utterances
  need multiple streams.
- Per-stream defaults: 2 s frames, 10 s of audio credit, 300 s of audio.
  Whisper is capped at 30 s and Qwen3-ASR at 120 s by the server.
- Backends: Whisper (`tiny.en` was exercised) and the pinned Qwen3-ASR-1.7B
  revision, F32 on the CPU. Metal, CUDA, and other dtypes are not covered by
  the server smoke path.
- Loopback and trusted networks only. TLS, authentication, and rate limiting
  are not implemented.
- Real-model transcripts through the server were checked on the clips named in
  the pull request that added the smoke test, not on a corpus. This is not an
  accuracy or latency claim.

### CI and real-model smoke checks

CI runs `crates/devl-server/tests/e2e_smoke.rs`, which starts the real
`devl-server` binary with the mock backend and drives both transports with the
reference client: finalization against the backend's offline decode, split
frames, disconnect and slot reuse, a protocol error, endpointing without a
client commit, and clean shutdown. Per-adapter edge cases stay in
`tests/http.rs` and `tests/websocket.rs`.

The real-model checks are opt-in and `#[ignore]`d. Each loads one checkpoint,
computes the final tokens of a direct `DevlSession` over a clip, streams the
identical PCM and session settings through loopback `HttpServer` and
`WsServer`, and requires identical final token ids. The wire carries text, so
the ids are observed at the coordinator's detokenizer, which receives the
verified final ids immediately before the `final` event. The clip must be mono
16 kHz signed 16-bit PCM.

```bash
export DEVL_SMOKE_AUDIO=/path/to/clip_16k_mono_s16.wav

DEVL_SMOKE_WHISPER_DIR=/path/to/whisper-tiny.en \
  cargo test --release -p devl-server --features candle --test real_model_smoke \
  whisper -- --ignored --nocapture

DEVL_SMOKE_QWEN3_ASR_DIR=/path/to/Qwen3-ASR-1.7B \
  cargo test --release -p devl-server --features candle --test real_model_smoke \
  qwen3_asr -- --ignored --nocapture
```

`DEVL_SMOKE_WHISPER_TOKENIZER` overrides the Whisper tokenizer path.

## Build and Test

```bash
# Check formatting
cargo fmt --check

# Lint all workspace targets
cargo clippy --workspace --all-targets -- -D warnings

# Run workspace unit, integration, and doc tests
cargo test --workspace

# Test facade crate with deterministic mock utilities enabled
cargo test -p devl --features test-utils

# Verify facade crate compiles with the Candle backend feature enabled
cargo check -p devl --features candle

# Inspect crates.io package contents
cargo package --list -p devl
cargo package --list -p devl-core
cargo package --list -p devl-candle
```

### Package checks

These commands need no model files or fixtures. Add `--allow-dirty` when
running them from a modified checkout.

```bash
# Build the three .crate archives without compiling them and list their entries
cargo package -p devl-core -p devl-candle -p devl --no-verify
for f in target/package/*.crate; do
  echo "$f"
  tar -tzf "$f"
done

# Package, verify, and select the crates a release would publish (no upload)
cargo publish --workspace --dry-run
```

The archives contain Rust sources, manifests, `README.md`, `LICENSE`, and
`NOTICE`; `devl-candle` also ships the two Python scripts under `tests/tools/`
that generate upstream reference data. No weights, audio, or reference outputs
are packaged. The dry run packages and verifies `devl-core`, `devl-candle`, and
`devl` in that order and skips `devl-server` (`publish = false`). It warns when
the workspace version already exists on crates.io. On
`aarch64-unknown-linux-gnu`, set `RUSTFLAGS="-C target-feature=+fp16"` for the
dry run (see `CONTRIBUTING.md`).

## Measured Whisper TTFS

Measured with `bench_ttfs` on 12 OpenSLR LibriSpeech test-clean clips (the
first sorted utterance for each of the first 12 sorted speakers). Source: the
official OpenSLR LibriSpeech corpus (<https://www.openslr.org/12/>,
`test-clean.tar.gz`). Conversion: the selected utterances were decoded from the official test-clean
audio into 16 kHz mono PCM16 16-bit WAVs (LibriSpeech audio is already 16 kHz;
the clips were kept at most 30 seconds long), with one `references.json`
mapping WAV basenames to the LibriSpeech reference transcripts. The 12 fixtures (WAV basenames) are
`1089-134686-0000.wav`, `1188-133604-0000.wav`, `121-121726-0000.wav`,
`1221-135766-0000.wav`, `1284-1180-0000.wav`, `1320-122612-0000.wav`,
`1580-141083-0000.wav`, `1995-1826-0000.wav`, `2094-142345-0000.wav`,
`2300-131720-0000.wav`, `237-126133-0000.wav`, and `260-123286-0000.wav`.
The prepared corpus lives in a temporary fixture directory
`/tmp/devl20-fixtures.RnKUTI` (12 WAVs, `references.json`, and `model/`
containing the `openai/whisper-tiny.en` config, weights, and tokenizer) so
the exact command below is reproducible; the clips, selection, and conversion
are documented above rather than taken from the path alone. Model identifier
`openai/whisper-tiny.en` (`config.json` git blob `31c9f36`,
`model.safetensors` git blob `29e1288`, `tokenizer.json` git blob `b5bd266`).
The clips are 16 kHz mono PCM16, at most 30 seconds long. The command was run
from the repository root, against a clean checkout, on a fixed ARM64 Linux
host (20 logical CPUs reported as `Cortex-A725`/`Cortex-X925`, kernel
`7.0.0-1025-nvidia`, F32 inference, no Metal, no CUDA). Measured at commit
`d1b64e3451d476aa380eafac61311bb03d2c24fa` (HEAD at measure time; `git status`
clean). Median and p99 are over the 12 clips (median averaging the two
middle observations for an even sample count; nearest-rank p99, which for 12
samples is the maximum observation).

```bash
cargo run --release -p devl --features candle --example bench_ttfs -- \
  cpu /tmp/devl20-fixtures.RnKUTI/model \
  /tmp/devl20-fixtures.RnKUTI/wav/*.wav \
  --tokenizer /tmp/devl20-fixtures.RnKUTI/model/tokenizer.json \
  --references /tmp/devl20-fixtures.RnKUTI/references.json
```

`file_stream` transcripts from the same model are also available with the
optional `--tokenizer` flag:

```bash
cargo run --release -p devl --features candle --example file_stream -- \
  cpu /tmp/devl20-fixtures.RnKUTI/model \
  /tmp/devl20-fixtures.RnKUTI/wav/2300-131720-0000.wav \
  --tokenizer /tmp/devl20-fixtures.RnKUTI/model/tokenizer.json
```

For the `2300-131720-0000.wav` clip, `file_stream` emits the final transcript
`"The Paris plant, like that at the Crystal Palace, was a temporary
exhibit."`, matching its reference transcript.

| Metric | Offline greedy | DEVL |
| :--- | :--- | :--- |
| TTFS median (ms) | 1479.0 | 334.9 |
| TTFS p99 (ms) | 2787.1 | 887.9 |

Speedup is **4.42x** on median TTFS (`1479.0 / 334.9`) and **3.14x** on p99
(`2787.1 / 887.9`).

| Summary metric | Value |
| :--- | :--- |
| Sample count | 12 |
| Accepted prefix ratio (accepted / draft tokens) | 311 / 404 = 0.770 (77.0%) |
| Exact token-match rate | 12 / 12 = 100.0% |
| Offline WER | 0.0506 (17 errors / 336 reference words) |
| DEVL WER | 0.0506 (17 errors / 336 reference words) |

The benchmark runs drafts synchronously during audio replay and records their
cost separately. TTFS measures only the wait after the final chunk is
available. With 12 clips, the nearest-rank p99 is the slowest observation.
Both paths produce identical tokens on this sample, so their WER is also
identical.

`openai/whisper-large-v3-turbo` was not run: no compatible weights were
prepared in the fixture directory at measurement time.

## Status

- **Implemented:** `devl-core` (`DevlBackend` trait, `DevlSession` state machine, single-pass verify/rollback/resume loop, `PriorityScheduler` with step-level cooperative preemption, and deterministic `MockBackend` test suite) and the `devl` facade crate.
- **Implemented:** Local Whisper inference over Candle, deterministic mel extraction, per-layer KV-cache truncation, and local streaming examples.
- **Implemented (`v0.2.0`):** Qwen3-ASR over Candle. The windowed audio encoder, decoder, and `DevlBackend` integration with reusable audio windows and prefix KV are implemented. Exact greedy token parity with the pinned upstream checkpoint is validated locally on five clips (`f32`, CPU), see `docs/ARCHITECTURE.md` Section 6.16 for scope and limits.
- **Implemented (`v0.2.0`, source-distributed):** `devl-server`. The transport-neutral streaming contract, per-stream state machine, and the session coordinator that drives per-stream sessions through `PriorityScheduler` and WebSocket and HTTP streaming adapters over that coordinator are implemented (see `docs/SERVER_CONTRACT.md`). Pluggable per-stream VAD/endpointing hooks with a deterministic reference policy are implemented. A local `devl-server` binary selects the mock, Whisper, or Qwen3-ASR backend, and CI plus opt-in real-model smoke tests exercise both transports (see Local server). Hosted deployment, TLS, and authentication are not implemented.
- **On `main`, unreleased:** opt-in batched execution (`devl-core` batch scheduler and stage API, batched Qwen3-ASR verification and decode on CPU `f32`, `--max-batch-size` and `--batch-wait-ms` in `devl-server`), `ReplayHistory`, the opt-in coordinator observer, and the scalar Nemotron 3.5 Transcribe backend (see [Nemotron 3.5 Transcribe](#nemotron-35-transcribe)). Nemotron server routing and batching are not implemented.

## Contributing

See [CONTRIBUTING.md](https://github.com/njetty/devl-rs/blob/main/CONTRIBUTING.md) for setup, local verification, pull request rules, and signed-commit requirements. Contributors and coding agents must also follow [AGENTS.md](https://github.com/njetty/devl-rs/blob/main/AGENTS.md) for workspace boundaries, issue execution workflow, and clean-room documentation rules.

## License

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). See [NOTICE](NOTICE) for attribution.
