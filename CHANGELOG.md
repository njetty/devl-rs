# Changelog

All notable changes to this workspace are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0]

### Added
- `devl-core`: synchronous cross-stream batch execution for independent sessions (`BatchError`), with defaulted `DevlBackend` batch hooks (`verify_batch_prefix`, `verify_batch`, `decode_batch_prefix`, `decode_batch`) over `VerifyRow` and `DecodeRow` rows and `BatchResult`. Rows a backend does not accept run through the scalar methods. Prefix selection, KV rollback, stopping, limits, and checkpoint promotion are shared with the scalar path (`docs/ARCHITECTURE.md` Section 7).
- `devl-core`: `BatchScheduler` (`BatchSchedulerConfig`, `BatchJobStatus`, `BatchSubmitError`), an opt-in bounded admission queue that dispatches runnable commits ahead of drafts, coalesces queued drafts per stream, and keeps exclusive stream ownership through RAII permits.
- `devl-core`: stage-level pass API (`SessionPass`, `run_pass_step`, `PassKind`, `PassStep`, `CommitStart`, and `DevlSession` begin, finish, and abort methods for draft and commit passes). Each `run_pass_step` call issues one backend call.
- `devl-core`: `ReplayHistory` and `ReplayError`, a bounded accepted-prefix state history for decoders whose state cannot be truncated. The backend supplies the transition and replay closures; `devl-core` runs no model code.
- `devl-core`: `MockBackend::with_batch_limit` (`test-utils`) for exact batched mock calls with call metrics.
- `devl-candle`: batched Qwen3-ASR verification and resumed greedy decode on CPU `f32` (at most 8 rows, bounded workspace), with per-row causal masks and RoPE offsets. Other devices, dtypes, and shapes use the scalar methods. Batched rows can differ from scalar rows near logit ties; real-checkpoint batched parity is not measured.
- `devl-candle`: Nemotron 3.5 Transcribe primitives (`nemotron_transcribe` module) for the pinned `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` revision: bounded per-tensor checkpoint loader, log-mel frontend, F32 ASR and diarization encoders with speaker activity and projector, and a Nemotron-H decoder (Mamba-2 chunked scan and recurrent step, mixture of experts, attention) with prompt prefill, greedy step, snapshot state, and replay restoration. Single-chunk clips only. Greedy ids match the upstream BF16 reference on the CUDA fixture (`docs/ARCHITECTURE.md` Section 8.13).
- `devl-candle`: `NemotronTranscribeBackend` implementing `DevlBackend` for Nemotron 3.5 Transcribe on the scalar path, with replay rollback of Mamba-2 recurrent and convolution state through `devl_core::ReplayHistory`, attention key/value truncation, encoding binding, explicit audio and replay-capacity bounds, and deterministic tiny-model tests through `DevlSession`. Verification feeds the draft through a stepped forward that batches weight products in fixed 16-row tiles and runs the Mamba-2 recurrence and attention scores per position, so verification rows equal decode steps bit for bit and do not depend on the draft suffix. On the CUDA fixture, offline, streaming-session, and all forced-rollback runs match the upstream BF16 reference (`docs/ARCHITECTURE.md` Section 8.14). No server routing or batching.
- `devl-server`: opt-in bounded batching (`CoordinatorConfig::batching`, `BatchingConfig`; binary options `--max-batch-size` and `--batch-wait-ms`). Disabled by default; a batch size of 0 or 1 keeps scalar `PriorityScheduler` execution. The wire contract is unchanged. A synthetic `batch_load` example compares batch sizes (`docs/SERVER_CONTRACT.md`, Batching).
- `devl-server`: opt-in coordinator observer (`observer` module, `CoordinatorObserver`, `ObserverEvent`, `EventKind`) for per-stream lifecycle and per-job timing events without audio, token, or text payloads, installed through `CoordinatorHooks` and `Coordinator::with_hooks`. The binary installs no observer. An `observer_log` example prints events as JSON lines (`docs/SERVER_CONTRACT.md`, Observation).
- `docs/ARCHITECTURE.md` Section 7 (dynamic verification and resumed decode) and Section 8 (Nemotron 3.5 Transcribe compatibility contract and parity records).

### Changed
- `devl-candle` crate description now names Nemotron 3.5 Transcribe.
- `devl-server` remains source-distributed (`publish = false`); run it from the `v0.3.0` tag. The release workflow publishes `devl-core`, `devl-candle`, and `devl` only.
- `devl-server`: `CoordinatorConfig` has a new public field `batching`. Code that builds `CoordinatorConfig` with a struct literal must set it or use `..CoordinatorConfig::default()`.

### Compatibility
- The new `DevlBackend` methods have default implementations, so existing backends compile unchanged and keep scalar behavior. Apart from the item below, `cargo semver-checks` against the published 0.2.0 crates reports only additions for `devl-core` (all features), `devl-candle` (default features), and `devl` (`candle`, `test-utils`).
- `devl-core` (`test-utils`): `MockMetrics` has new public fields (`verify_batch_calls`, `decode_batch_calls`, `batched_rows`, `max_batch_rows`). Code that builds `MockMetrics` with a struct literal must set them or use `..MockMetrics::default()`.
- Nemotron 3.5 Transcribe is a library backend only: pinned revision, single clip of at most 639999 samples, no detokenizer, no `devl-server` routing, no batched path. The real checkpoint was run only on CUDA (NVIDIA GB10) with BF16 language model and F32 audio model, on one fixture.
- Observer events report coordinator-side timing only; the repository records no latency measurement from them.

## [0.2.0]

### Added
- `devl-core`: defaulted `DevlBackend::is_eos_token` predicate so models with more than one stop id stop correctly; all stop comparisons in `devl-core` use it.
- `devl-candle`: Qwen3-ASR backend (`qwen3_asr` module) with the audio frontend, fixed-window encoder, `Qwen3AsrBackend` implementing `DevlBackend` with reusable audio windows and prefix KV, a configurable input cap (120 s by default), and offline greedy parity validation against the pinned `Qwen/Qwen3-ASR-1.7B` revision (F32, CPU; scope and limits in `docs/ARCHITECTURE.md` Section 6).
- `devl-candle`: Qwen3-ASR causal text decoder with prefill, incremental greedy step, absolute RoPE positions, a forkable and truncatable KV cache, and selective pinned local loading of the decoder weights.
- `devl-server`: pluggable per-stream VAD and endpointing hooks (`EndpointPolicy`, `Coordinator::with_endpointing`) that can request checkpoint drafts and end the turn, a deterministic `SilenceEndpointPolicy`, and a shared contract transition so manual and automatic commit cannot finalize the same turn twice.
- `devl-server`: a local `devl-server` binary (mock, Whisper, and Qwen3-ASR backends; HTTP and WebSocket on one coordinator; optional silence endpointing), a `stream_client` reference example, a CI process-level smoke test with the mock backend, and opt-in real-model smoke tests that compare final token ids with a direct session over both transports.
- `devl-server`: versioned streaming contract (`docs/SERVER_CONTRACT.md`), a validating per-stream state machine, a session coordinator that drives one `DevlSession` per stream through `PriorityScheduler` on a bounded worker pool, and WebSocket and HTTP adapters over that coordinator.

### Changed
- `devl-candle` crate description now names Qwen3-ASR.
- `devl-server` is source-distributed for this release (`publish = false`): run it from the `v0.2.0` tag as described in the README. The release workflow publishes `devl-core`, `devl-candle`, and `devl` only.
- `Cargo.lock` is not committed, so builds resolve dependencies to the newest versions the manifests allow.

## [0.1.0]

### Added
- Deterministic Whisper log-mel extraction with 80- and 128-bin filter banks and a 30-second input limit.
- Local Candle Whisper inference from Hugging Face weights, with causal draft verification, configurable token suppression, and per-layer KV cache rollback.
- Synthetic-weight and opt-in real-audio greedy parity tests, plus concurrent scheduler stress tests.
- Single-stream and multi-stream WAV replay examples, and a TTFS and token-parity benchmark that records run provenance.
- DEVL marks in the repository README and crate documentation, with license and attribution files in all three crate archives.
- Multi-platform GitHub Actions CI covering `linux-x86_64`, `linux-arm64`, `macos-arm64` (including `--features metal`), and `windows-x86_64`.
- Tag-triggered crates.io Trusted Publishing release workflow (`.github/workflows/release.yml`) and Dependabot configuration.
- `docs.rs` feature metadata, stricter workspace lints (`unsafe_code = "forbid"`, `missing_docs = "warn"`), `rustfmt.toml`, and `CONTRIBUTING.md`.

## [0.1.0-alpha.1] - 2026-11-26

### Added
- `devl-core`: `DevlBackend` trait, `DevlSession` state machine (`Idle`, `Drafting`, `Committing`, `Finalized`, `Failed`), single-pass draft verification with longest-prefix acceptance and KV-cache rollback, final-over-draft `PriorityScheduler` with step-level cooperative preemption, and deterministic `MockBackend` (`test-utils` feature).
- `devl-candle`: Crate scaffolding, `CandleWhisperBackend` trait skeleton, and optional `metal`/`cuda` feature flags.
- `devl`: Top-level facade crate re-exporting `devl-core` and feature-gated `devl-candle`.
- `docs/ARCHITECTURE.md`: Protocol specification, exactness invariants, scheduler rules, and backend design notes.
