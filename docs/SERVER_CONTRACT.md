# `devl-server` Streaming Contract

Status: contract version `1.0`, implemented in `crates/devl-server` as types, binary audio framing, limits, and a validating per-stream state machine. The session coordinator (`Coordinator`, `StreamSession`) drives per-stream sessions through `PriorityScheduler`. A synchronous WebSocket adapter (`WsServer`) and an HTTP/1.1 streaming adapter (`HttpServer`) map the contract onto connections. Optional server-side endpointing is implemented as hooks (see [Endpointing](#endpointing)). An optional coordinator observer reports lifecycle and timing events (see [Observation](#observation)). A local `devl-server` binary selects the backend and serves both adapters (see [Local server](#local-server)). Authentication, TLS, and hosted deployment are not implemented; see [Boundaries](#boundaries).

The contract is transport-neutral. It defines what a client and server may say to each other for one stream, not how bytes travel. Control message serialization is chosen by endpoint adapters; the WebSocket adapter uses JSON (see [WebSocket adapter](#websocket-adapter)). Audio has a defined byte layout.

## Stream model

One stream is one utterance: audio is sent in order, then committed once, and the server returns one final transcript. This mirrors `DevlSession` (`push_audio`, periodic drafts, `commit`). A client wanting multiple utterances opens multiple streams. Multiplexing many streams over one connection is an adapter concern; the contract only requires a `StreamId` per stream.

```text
client                                   server
  | Start{version, format} ------------>  |
  | <------------ Started{version, limits}|   initial credit granted
  | Audio{seq=0} ---------------------->  |
  | <------------------ Partial{rev, ..}  |   zero or more, advisory
  | Audio{seq=1} ---------------------->  |
  | <------------------------ Credit{n}   |   backpressure release
  | Commit{frames=2} ------------------>  |
  | <---------------------- Final{text}   |   terminal
  | Close ----------------------------->  |
```

## Versioning

- Version is `major.minor`. This document defines `1.0`.
- A different major is rejected with `unsupported_version`. A client minor greater than the server minor is also rejected. Minor bumps only add optional behavior.
- The binary audio envelope carries the major in its first byte so a misrouted or stale frame is detected without parsing control messages.

## Audio format

Declared once in `Start`; every audio frame uses it.

| Property | Version 1 |
| :--- | :--- |
| Sample rate | 16000 Hz. Other rates are rejected with `unsupported_format`; clients resample. |
| Channels | 1 (mono). |
| Encodings | `S16Le` (signed 16-bit, little-endian, decoded as `value / 32768.0`) or `F32Le` (finite IEEE 754 binary32, little-endian, used as-is). |

Decoded samples are mono `f32`, the input type of `DevlSession::push_audio`. The server performs no normalization or resampling.

### Audio frame envelope

All integers little-endian. The envelope assumes the transport delivers whole messages; stream transports add their own length prefix.

| Offset | Size | Field |
| :--- | :--- | :--- |
| 0 | 1 | Layout version (the protocol major) |
| 1 | 1 | Kind: `1` = audio |
| 2 | 8 | `seq` (`u64`) |
| 10 | n | PCM payload |

Payload rules: nonempty, a whole number of samples, at most `max_frame_samples` samples, and no NaN or infinite `F32Le` values.

## Messages

Client to server:

| Message | Rule |
| :--- | :--- |
| `Start{version, format}` | First message, exactly once. |
| `Audio{seq, payload}` | Only after `Started` is received. |
| `Commit{frames}` | End of audio after `Started`. `frames` is the number of audio frames sent. Zero frames is legal. |
| `Cancel` | Abandon the stream. |
| `Close` | Graceful goodbye, legal in any phase. |

Server to client:

| Event | Rule |
| :--- | :--- |
| `Started{version, limits}` | Once, after `Start` is accepted. Reports the server protocol version and grants `initial_credit_samples`. |
| `Credit{samples}` | Grants more audio credit. Nonzero; held credit never exceeds `max_outstanding_credit_samples`. |
| `Partial{revision, audio_samples, text}` | Only before `Commit`. `revision` strictly increases (gaps allowed); `audio_samples` never exceeds the audio received. |
| `Final{audio_samples, text}` | Only after `Commit`; `audio_samples` equals the audio received. Terminal. |
| `Cancelled` | Acknowledges cancellation. Terminal. |
| `Error{code, message}` | Stream failed. Terminal. |

Exactly one terminal event is emitted per stream.

## Partial semantics

Partials are advisory speculative transcripts. The server may drop or coalesce them under load, consistent with `PriorityScheduler` draft coalescing, so clients must not assume a partial per audio frame. A later partial may revise earlier text. Only `Final` is authoritative.

## Sequencing

- Audio `seq` starts at 0 and increases by exactly 1. A gap, duplicate, or reorder is a `sequence_violation`.
- `Commit.frames` must equal the number of frames accepted, so lost trailing frames are detected.
- Transports must deliver one stream's messages in order.

## Limits

Advertised in `Started`, counted in mono samples:

| Limit | Effect when exceeded |
| :--- | :--- |
| `max_frame_samples` | `frame_too_large` |
| `max_stream_samples` | `stream_too_long` |
| credit (see below) | `backpressure_violation` |

`StreamLimits::default()` is 2 s frames, 5 min per stream, and 10 s of credit at 16 kHz. These are server defaults, not model limits; backend duration bounds are enforced by the backend and surfaced by the integration issue.

## Backpressure

Backpressure is credit-based and counted in samples. The server grants initial credit in `Started`; each accepted frame consumes credit equal to its sample count; the server replenishes with `Credit` as it consumes buffered audio. A client must not send a frame larger than its remaining credit and should wait for `Credit` when out. Overrunning credit is a violation, not an implicit queue: the server never buffers unbounded audio on behalf of a fast client. The coordinator decides when to release credit (for example as `push_audio` drains the stream buffer); that policy is outside this contract.

## Cancellation

- `Cancel` is valid while streaming or committing. The server stops work for the stream (a commit-phase cancel discards the pending final), suppresses further partials, and emits `Cancelled`.
- Messages that arrive after a cancel request are ignored, not errors, because they were in flight.
- A `Cancel` or duplicate `Cancel` after a terminal event is ignored, so a cancel that crosses a `Final` on the wire is harmless.
- `Close` before a terminal event behaves like `Cancel`; after one, it ends the stream. `Close` before `Start` is accepted.

## Errors

Every error is terminal for its stream: the server emits one `Error` event and then accepts only `Close`. Codes: `unsupported_version`, `unsupported_format`, `invalid_message_order`, `malformed_frame`, `sequence_violation`, `frame_too_large`, `stream_too_long`, `backpressure_violation`, `internal`. Codes are stable; messages are not.

## Boundaries

In this crate (`devl-server`):

- Message, format, limit, and error types; audio envelope encode/decode; PCM to `f32` conversion.
- `StreamContract`, a state machine with no I/O that validates client messages (`receive`) and server events (`emit`).
- `Coordinator` and `StreamSession`: a worker pool that owns one `DevlSession` per stream, submits drafts and commits to `PriorityScheduler`, and releases credit. See [Coordinator](#coordinator).

- `EndpointPolicy` hooks and a deterministic reference policy. See [Endpointing](#endpointing).
- `CoordinatorObserver`, an opt-in lifecycle and timing callback. See [Observation](#observation).
- `WsServer` and the JSON control encoding in `wire`: a WebSocket adapter over the coordinator. See [WebSocket adapter](#websocket-adapter).
- `HttpServer`: an HTTP/1.1 adapter over the same coordinator. See [HTTP adapter](#http-adapter).

- A local `devl-server` binary and a reference `stream_client` example. See [Local server](#local-server).

Not in this crate:

- Authentication, TLS, rate limiting, and hosted deployment.
- Logging, metrics export, and tracing backends. The observer is a callback; forwarding its events is the embedder's concern.

Dependencies: `devl-server` depends on `devl-core` (for `StreamId`), `thiserror`, `serde`, `serde_json`, `tungstenite` (handshake feature only, blocking I/O) for the WebSocket adapter, and `hyper`, `hyper-util`, and `tokio` for the HTTP adapter, which owns a private runtime. With the optional `candle` feature the binary and the opt-in smoke test also use `devl-candle`, `candle-*`, and `tokenizers`; the library does not. The coordinator and the WebSocket adapter are synchronous and `devl-core` is unchanged: protocol ownership, verification, rollback, and commit-over-draft scheduling remain there.

## Intended integration

An adapter owns the transport and one `StreamContract` per stream. For each inbound message it calls `receive`:

- `Started{format}`: reply `Started` through `emit`.
- `Audio{samples}`: hand samples to the coordinator, which calls `DevlSession::push_audio` and, on its checkpoint cadence, submits a draft job; the resulting tokens become a `Partial` after detokenization, which belongs to the backend side.
- `Commit`: submit a commit job (`submit_commit` evicts queued drafts for the stream); the result becomes `Final`.
- `Cancel`: cancel the stream's jobs and reply `Cancelled`.
- `Err(e)`: emit `Error(e)` and stop accepting input.

Checkpoint cadence matters because encoding and verification run before the first preemption check (see `docs/ARCHITECTURE.md`, Section 6.10 D6). The coordinator submits a draft every `draft_cadence_samples` accepted samples (default 32000, 2 s at 16 kHz).

## Coordinator

`Coordinator::new(backend, detokenizer, config)` starts a fixed worker pool over one `PriorityScheduler`. `open_stream` returns a `StreamSession`, the connection-side handle for one stream: `send(&ClientMessage)` runs the contract and the coordinator, and `try_recv_event` / `recv_event_timeout` read `ServerEvent`s. The API is synchronous and std-only; adapters bridge it to their runtime. Scheduling and verification are not reimplemented: drafts run `DevlSession::run_draft_cancellable` with `PriorityScheduler::should_preempt_draft`, finals run `DevlSession::commit`, and job order is `PriorityScheduler::next_job`. Opt-in batching replaces these with the core `BatchScheduler` and stage API; see [Batching](#batching).

- **Isolation.** Each stream owns its `DevlSession`, contract, pending audio, and event queue. Stream ids are assigned by the coordinator.
- **Final over draft.** `Commit` calls `submit_commit`, which evicts the stream's queued draft and flags its running draft for preemption. A running draft yields at the next step boundary; encoding and verification before the first check are not interruptible.
- **Stale partials.** A partial is dropped if the stream has committed, was cancelled or failed, covers less audio than an earlier partial, or repeats the previous text. A draft preempted by another stream's commit still publishes its verified prefix.
- **Backpressure.** Audio waits in a pending buffer only while a worker holds the session. `Credit` is granted when the buffer is drained into the session, so pending audio never exceeds granted credit and overrunning credit is `backpressure_violation`. Outbound events use a bounded queue that keeps one pending partial and one pending credit grant. Queued jobs are at most one draft and one commit per stream, and open streams are capped by `max_streams`.
- **Teardown.** Cancel, close, disconnect (dropping the handle), final, error, and shutdown clear pending audio, remove the stream's queued jobs with `PriorityScheduler::cancel_stream`, drop the session (the worker does so if mid-job), and only then free the stream slot. A stream whose job is executing keeps its slot until the worker retires, so open-stream admission bounds queued and running work: with a worker gated on one stream, repeated open, commit, cancel, and reopen cannot grow the queues beyond the cap. An uncancellable running commit can therefore delay slot reuse until it returns. Pending `Partial` events are discarded when a terminal event is queued, and messages sent after the terminal event schedule nothing. Job permits are RAII and release on every path including panics, which fail only the affected stream with `internal`. Scheduler metadata for a stream is dropped when its last draft stops.
- **Shutdown.** `Coordinator::shutdown` stops admission, fails open streams with `internal`, and joins the workers. `DevlSession::commit` has no preemption hook, so a commit already running finishes and its result is discarded. The same applies to a commit-phase `Cancel`.
- **Draft errors.** A backend error inside a draft is non-fatal and emits nothing; the commit pass re-runs the work and reports any persistent failure.

## Batching

`CoordinatorConfig::batching` (`BatchingConfig { max_batch_size, draft_wait }`) is disabled by default. With `max_batch_size` 0 or 1 the coordinator uses `PriorityScheduler` and whole scalar passes as described above. The binary exposes the setting as `--max-batch-size` and `--batch-wait-ms`. The wire contract does not change: events, credit, limits, sequencing, cancellation, and error codes are the same with batching enabled.

With `max_batch_size` greater than one:

- **Admission.** `devl-core`'s `BatchScheduler` replaces `PriorityScheduler`. Commits are admitted ahead of drafts in submission order and never wait for collection. Drafts coalesce per stream, are capped by `scheduler.max_concurrent_drafts`, and collect for at most `draft_wait` from the oldest ready draft. A queued commit blocks new draft admission. Queued jobs are bounded by `2 * max_streams` (a full queue fails a commit with `internal` and drops a draft), and admitted passes by `workers * max_batch_size`. All streams share one backend, so every job uses one compatibility key.
- **Execution.** Each worker is one lane. It takes one admitted batch of one priority, moves each stream's session out of the stream under a short guard, and drives the passes with the core stage API (`DevlSession::begin_draft_pass` and `begin_commit_pass`, `run_pass_step`, `finish_draft_pass` and `finish_commit_pass`). Each `run_pass_step` is one backend call: one verification group, or one resumed decode token per row. Audio encoding runs per row. The backend's `verify_batch_prefix` and `decode_batch_prefix` hooks select the eligible rows, and the remaining rows use the scalar method in the same lane. Prefix selection, rollback, stop tokens, token limits, and promotion are decided in `devl-core` for each row.
- **Operation boundaries.** At every boundary the lane reads each row's scheduler status and retires rows, then reads the status of the rows it selected again immediately before the call, so a commit or cancellation accepted while retiring rows (including during detokenization) prevents the call. An accepted commit asks every admitted draft to yield. A draft that has not finished verification retires and keeps its prior checkpoint. A verified draft retires with its prefix, which is published as a `Partial` unless stale and is never promoted. A commit therefore waits for at most the in-flight call before drafts leave its lane. A draft also checks before encoding. A commit batch runs to completion, and commits that arrive during it wait for another worker or for that batch to finish.
- **Isolation.** Each row owns its encoding, working KV cache, capped prior draft, and selected prefix. Rows share only immutable model weights.
- **Cancellation and teardown.** Cancel, close, disconnect, and shutdown invalidate the stream's admitted row. A row already in a call finishes that call and its result is discarded; a cancelled commit emits nothing after `Cancelled`. A loaned session is returned, or released if the stream ended, before the row's job permit drops, on every path including unwind, and the stream keeps its admission slot until then. A panic inside a lane fails every stream that still owns a row in that lane with `internal`, removes its queued jobs, and drops its pass and session, all before that row's permit drops, so no queued job for the stream can be admitted on another lane and no model call or `Final` follows the failure; other lanes and later streams continue. `Coordinator::shutdown` closes admission, fails open streams, lets in-flight calls return, and joins the workers.
- **Numerical behavior.** Batched rows can round differently from scalar rows near logit ties (`docs/ARCHITECTURE.md`, Section 7.6). Use a batch size of one when scalar token parity is required. Qwen3-ASR batches only on CPU `f32`, up to 8 rows within its 256 MiB estimated workspace; other devices and dtypes, and Whisper, use the scalar methods. Parity of batched execution with the pinned Qwen3-ASR checkpoint has not been measured; see [Batching load comparison](#batching-load-comparison).

### Batching load comparison

`examples/batch_load.rs` (feature `candle`) runs one workload through a `Coordinator` once per batch size, after one unreported warm-up round per size, and prints latency, throughput, achieved rows per batched call, single-row calls, time inside the backend, final token parity against the first configuration in the run, and provenance. Streams are driven in process through `StreamSession`, the entry point both adapters use. With `--model <dir>` it loads the pinned Qwen3-ASR snapshot; otherwise it builds a synthetic Qwen3-ASR topology with deterministic random weights. Columns: TTFS is the time from sending `Commit` to receiving `Final`; first partial is from `Start` to the first `Partial`; tokens/s counts final tokens over the round's wall time; "scalar verify / decode calls" counts single-row calls through the scalar backend methods, including scalar fallback inside a batched lane.

The results below are synthetic. No Qwen3-ASR checkpoint was available on the measuring host, so batched execution with real weights, its token parity with scalar execution, and its latency remain unmeasured. The synthetic decoder (8 layers, width 512, 4096-token vocabulary) emits no stop token in these runs, so every stream decodes to its 48-token limit; the numbers reflect scheduling and CPU kernel cost for that shape only, not recognition quality or the pinned checkpoint's cost.

Provenance for all three runs: commit `5e42a9b60df0f2a60caa304b371aa0de0e7cd140`; built with `cargo build --release -p devl-server --features candle --example batch_load` and run as `./target/release/examples/batch_load` with the arguments shown; CPU, `f32`; Linux `aarch64` host with 20 logical CPUs (`lscpu`: Cortex-X925 and Cortex-A725 cores); `rustc 1.100.0`; one coordinator worker; 8 streams with audio lengths cycling 3000, 4500, 6000, and 2500 ms; 100 ms frames. The host was shared with other processes (1-minute load average between 4.0 and 6.5 during the runs).

Commit burst, all streams send audio without pacing and commit at once (`--streams 8 --sizes 1,4,8 --rounds 3 --pace 0`). No partials were published; each stream's commit evicts its queued draft, and the scalar rounds show at most one extra verification call from a draft:

| max batch | round | wall s | streams/s | tokens/s | TTFS p50 / p90 / max ms | first partial p50 ms | batched verify calls (rows/call) | batched decode calls (rows/call) | scalar verify / decode calls | model time s | divergent streams |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 2.65 | 3.02 | 145.2 | 1705 / 2305 / 2645 | none | 0 | 0 | 9 / 376 | 2.64 | 0 |
| 1 | 1 | 2.59 | 3.09 | 148.2 | 1710 / 2298 / 2590 | none | 0 | 0 | 8 / 376 | 2.59 | 0 |
| 1 | 2 | 2.59 | 3.09 | 148.2 | 1605 / 2241 / 2591 | none | 0 | 0 | 8 / 376 | 2.59 | 0 |
| 4 | 0 | 1.82 | 4.40 | 211.2 | 1817 / 1817 / 1818 | none | 2 (4.00) | 94 (4.00) | 0 / 0 | 1.82 | 0 |
| 4 | 1 | 1.86 | 4.30 | 206.6 | 1858 / 1858 / 1859 | none | 2 (4.00) | 94 (4.00) | 0 / 0 | 1.86 | 0 |
| 4 | 2 | 1.85 | 4.33 | 207.7 | 1848 / 1848 / 1849 | none | 2 (4.00) | 94 (4.00) | 0 / 0 | 1.85 | 0 |
| 8 | 0 | 2.16 | 3.71 | 178.1 | 2156 / 2156 / 2156 | none | 1 (8.00) | 47 (8.00) | 0 / 0 | 2.16 | 0 |
| 8 | 1 | 2.14 | 3.74 | 179.6 | 2138 / 2138 / 2138 | none | 1 (8.00) | 47 (8.00) | 0 / 0 | 2.14 | 0 |
| 8 | 2 | 2.16 | 3.71 | 178.1 | 2155 / 2155 / 2156 | none | 1 (8.00) | 47 (8.00) | 0 / 0 | 2.15 | 0 |

Real-time paced audio with 1 s draft cadence (`--streams 8 --sizes 1,4,8 --rounds 3 --pace 1 --cadence-ms 1000`):

| max batch | round | wall s | streams/s | tokens/s | TTFS p50 / p90 / max ms | first partial p50 ms | batched verify calls (rows/call) | batched decode calls (rows/call) | scalar verify / decode calls | model time s | divergent streams |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 6.58 | 1.22 | 58.4 | 596 / 678 / 732 | 2042 | 0 | 0 | 19 / 790 | 5.46 | 0 |
| 1 | 1 | 6.56 | 1.22 | 58.6 | 554 / 679 / 699 | 2015 | 0 | 0 | 19 / 805 | 5.49 | 0 |
| 1 | 2 | 6.57 | 1.22 | 58.5 | 556 / 665 / 719 | 1736 | 0 | 0 | 19 / 794 | 5.42 | 0 |
| 4 | 0 | 6.56 | 1.22 | 58.5 | 645 / 709 / 710 | 2040 | 9 (2.78) | 368 (2.73) | 0 / 22 | 5.55 | 0 |
| 4 | 1 | 6.54 | 1.22 | 58.7 | 642 / 701 / 712 | 2198 | 9 (2.89) | 355 (2.77) | 0 / 14 | 5.47 | 0 |
| 4 | 2 | 6.58 | 1.22 | 58.4 | 667 / 705 / 705 | 2215 | 8 (3.00) | 312 (2.87) | 2 / 100 | 5.52 | 0 |
| 8 | 0 | 6.59 | 1.21 | 58.3 | 668 / 701 / 701 | 2396 | 7 (2.86) | 301 (2.90) | 2 / 111 | 5.51 | 0 |
| 8 | 1 | 6.55 | 1.22 | 58.6 | 651 / 666 / 693 | 1973 | 7 (4.00) | 271 (3.45) | 2 / 103 | 5.51 | 0 |
| 8 | 2 | 6.57 | 1.22 | 58.5 | 662 / 746 / 746 | 1781 | 7 (2.86) | 307 (2.87) | 2 / 100 | 5.46 | 0 |

The same paced workload with a 20 ms draft collection delay (`--streams 8 --sizes 4,8 --rounds 2 --pace 1 --cadence-ms 1000 --wait-ms 20`). Parity in this run is against batch size 4, not scalar:

| max batch | round | wall s | streams/s | tokens/s | TTFS p50 / p90 / max ms | first partial p50 ms | batched verify calls (rows/call) | batched decode calls (rows/call) | scalar verify / decode calls | model time s | divergent streams |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0 | 6.56 | 1.22 | 58.5 | 672 / 700 / 700 | 2195 | 8 (3.00) | 315 (2.90) | 2 / 105 | 5.52 | 0 |
| 4 | 1 | 6.56 | 1.22 | 58.5 | 612 / 711 / 711 | 2186 | 8 (3.00) | 313 (2.91) | 2 / 105 | 5.54 | 0 |
| 8 | 0 | 6.58 | 1.22 | 58.4 | 626 / 773 / 774 | 1962 | 7 (4.00) | 277 (3.51) | 2 / 101 | 5.61 | 0 |
| 8 | 1 | 6.55 | 1.22 | 58.6 | 652 / 717 / 717 | 1962 | 8 (3.75) | 321 (3.28) | 0 / 12 | 5.53 | 0 |

Observations from these runs only: in the commit burst, batch size 4 completed the round in 1.82 to 1.86 s against 2.59 to 2.65 s for scalar execution, and size 8 in 2.14 to 2.16 s. Median TTFS was higher with batching (1817 to 1858 ms at size 4, 2138 to 2156 ms at size 8, against 1605 to 1710 ms scalar), and the slowest stream finished sooner (maximum 1818 to 1859 ms at size 4 against 2590 to 2645 ms scalar), because batched rows finish together. In the paced runs throughput was bounded by the audio rate and was equal across sizes, and median TTFS was 554 to 596 ms scalar against 612 to 672 ms batched. Every final token sequence matched across sizes in every round. Shapes, model sizes, worker counts, and hardware other than those listed were not measured.

## Endpointing

`Coordinator::with_endpointing(backend, detokenizer, config, factory)` installs a per-stream `EndpointPolicy`. `Coordinator::new` installs none: the client decides when to `Commit` and drafts follow `draft_cadence_samples`, unchanged. The hook lives in `devl-server`; `devl-core` is unaffected, and adapters need no change because they forward events and observe the phase as before.

```rust
pub trait EndpointPolicy: Send {
    fn on_audio(&mut self, frame: &[f32], total_samples: u64) -> EndpointDecision;
}
enum EndpointDecision { Continue, Checkpoint, EndTurn }
```

- **Per-stream state.** The factory is called once per opened stream (with its `StreamId`) and the instance is owned by that stream. It is dropped on final, cancel, error, disconnect, and shutdown. There is no reset; a new turn is a new stream.
- **Invocation.** `on_audio` runs once per accepted audio frame, in order, under the stream's state lock on the sending thread. It must not block. A panic fails the stream with `internal`. Resolution is one frame: a turn cannot end mid-frame, and the frame that ends it belongs to the turn. Policies see decoded mono `f32` samples at 16 kHz and may count samples but have no clock, which keeps them deterministic.
- **Checkpoint.** `Checkpoint` submits a draft in addition to cadence drafts and resets the cadence counter. Drafts remain advisory: the scheduler coalesces them and the partial staleness rules apply.
- **EndTurn.** The coordinator moves the contract from `Streaming` to `Committing`, the same transition an accepted client `Commit` makes, then submits the final through `submit_commit`, so queued drafts are evicted and a running draft is preempted and its partial suppressed. `EndTurn` wins over `Checkpoint` for a frame.
- **Exactly one final.** Every trigger goes through the contract's phase transition under one lock, so only one can move `Streaming` to `Committing`. A manual `Commit` that arrives after an automatic end of turn, and any `Audio` that was in flight, are ignored rather than errors, because the client could not have known. The final covers exactly the audio accepted before the end of turn, and `Final.audio_samples` still equals the audio received. Audio or `Commit` after a manual commit remain `invalid_message_order`, as before. Concurrent triggers from different threads therefore yield at most one `Final`; a client whose own messages race its own commit can still receive `Error` instead.
- **Cancel.** `Cancel` and `Close` during an automatic commit behave as in [Cancellation](#cancellation).
- **Event order.** `Started`, then `Credit` and `Partial` events (partials only before the commit), then one terminal event.

`SilenceEndpointPolicy` is the reference policy: a frame is speech if its peak absolute sample is at least `speech_threshold`. Silence before the first speech is ignored, so silence-only audio never ends the turn. After speech, silence reaching `checkpoint_silence_samples` requests one checkpoint per pause (speech re-arms it) and silence reaching `end_silence_samples` ends the turn. `max_turn_samples` ends the turn from stream start, speech or not, which bounds long turns before `max_stream_samples`. It is a test and reference implementation, not a production VAD; production models are out of scope.

Limits: one turn per stream and one automatic end of turn; resolution is a frame (up to `max_frame_samples`); policies cannot emit text or alter audio; an automatic end of turn that races the client may still reach a client that sends more audio, which the server then ignores until the terminal event is delivered.

## Observation

`Coordinator::with_hooks(backend, detokenizer, config, hooks)` accepts `CoordinatorHooks { endpointing, observer }`. `Coordinator::new` and `with_endpointing` install no observer, and `CoordinatorHooks::default()` behaves exactly like `Coordinator::new`. Without an observer the coordinator takes no timestamps for observation. `CoordinatorConfig` is unchanged. The wire contract does not change, and the `devl-server` binary installs no observer.

`examples/observer_log.rs` (feature `mock`, the default) installs an observer that forwards each event into a bounded `std::sync::mpsc::sync_channel` with `try_send` and counts events it had to drop, serves both adapters on one coordinator with the mock backend, drives concurrent streams through them with the reference client, and prints the events as JSON lines (durations in microseconds). It accepts `--max-batch-size` and `--batch-wait-ms` to show the batched path. Usage is in the repository README.

```rust
pub trait CoordinatorObserver: Send + Sync {
    fn on_event(&self, event: &ObserverEvent);
}
pub struct ObserverEvent { pub stream: StreamId, pub at: Instant, pub kind: EventKind }
```

Events (`EventKind`) for one stream:

| Event | Recorded when | Fields |
|---|---|---|
| `StreamOpened` | `open_stream` admits the stream | |
| `CommitAccepted` | the stream moves to committing and the commit is submitted | `automatic` (endpoint policy) |
| `JobStarted` | a job holds the session and is about to run model work (before encoding) | `job` (`kind`, `seq`), `queued`, `batch_jobs` |
| `JobFinished` | a started job ends | `job`, `outcome`, `elapsed` |
| `PartialQueued` | a `Partial` enters the outbound queue | `revision`, `audio_samples` |
| `StreamEnded` | the stream becomes terminal | `reason`, `open_for` |
| `StreamReleased` | the session is dropped and the admission slot freed | `since_end` |

- **Content.** Events carry identifiers, counts, reasons, and timings. They contain no audio, token ids, transcript text, or client messages.
- **Identifiers.** `stream` is the coordinator-assigned `StreamId` (`StreamSession::stream_id`), unique per coordinator. `job.seq` is the scheduler sequence number, unique per coordinator and increasing with submission order; a draft that replaces a queued draft has a new number.
- **Clock and units.** `at` is a monotonic `std::time::Instant` taken when the coordinator records the transition, not when the observer runs. `queued` is from the job's submission to `JobStarted`, `elapsed` from `JobStarted` to `JobFinished`, `open_for` from `StreamOpened` to `StreamEnded`, and `since_end` from `StreamEnded` to `StreamReleased`; all are `Duration`s computed from the same instants as the events' `at`. `audio_samples` counts mono samples at 16 kHz. `batch_jobs` is the number of jobs admitted together into the executing lane, 1 on the scalar path.
- **Outcomes.** `Completed` (a draft reached a stop token or token limit; a commit produced a result), `Preempted` (a draft yielded to a waiting commit; its verified prefix may still be published), `Cancelled` (the stream ended while the job ran; the result is discarded), `Failed` (backend error; non-fatal for drafts), `Panicked`.
- **End reasons.** `Final`, `Cancelled` (`Cancel`, or `Close` while streaming or committing), `Closed` (`Close` before `Start`), `Disconnected` (handle dropped), `Failed(code)` (an `Error` event with that code), `Shutdown` (`Coordinator::shutdown`).
- **Ordering.** Per stream, events are delivered in recording order and their `at` never decreases. `StreamOpened` is first and `StreamReleased` last; `StreamEnded` and `StreamReleased` occur exactly once. `JobStarted` and `JobFinished` alternate with matching `job`. A draft's `JobFinished` precedes the `PartialQueued` it produces, and a commit's `JobFinished` precedes `StreamEnded` with `Final`. `CommitAccepted` precedes the commit's `JobStarted`. No `CommitAccepted`, `PartialQueued`, or `JobStarted` follows `StreamEnded`. Different streams have no relative order.
- **Jobs.** Only jobs that start model work are reported. A queued job removed by cancellation or by commit eviction, and a dequeued job that finds its stream terminal (or, for a draft, committing), produce no events. Scalar and batched execution record the same events at the same points.
- **Cancellation and shutdown.** Cancel, close, disconnect, errors, and shutdown record `StreamEnded` at once. A job running at that moment finishes its in-flight call and then records `JobFinished` with `Cancelled`, followed by `StreamReleased`. A running scalar commit cannot be interrupted, so its `JobFinished` and the stream's `StreamReleased` wait for the commit to return; `since_end` measures that hold.
- **Panics.** A panicking job records `JobFinished` with `Panicked`, then `StreamEnded` with `Failed(internal)` unless the stream had already ended. In a batch lane this applies to every stream that still owned a row in the lane. A panic inside `on_event` is caught and drops only that event; inference, cleanup, and later events continue.
- **Concurrency and overhead.** `on_event` runs synchronously on coordinator threads: connection threads (inside `send`, handle drop, `open_stream`, and `shutdown`) and inference workers. Calls for different streams can run concurrently; calls for one stream never overlap. Events are queued per stream and delivered with no coordinator, scheduler, stream, or session lock held; a thread that is delivering a stream's events also delivers events another thread records for that stream meanwhile. Time spent in `on_event` delays that thread's next job or message, so an observer should only record or forward the event (for example into a bounded channel) and must not block or call back into the coordinator.

## WebSocket adapter

`WsServer::bind(addr, Arc<Coordinator>, WsConfig)` listens on a TCP address and serves one stream per WebSocket connection. All stream decisions stay in the coordinator; the adapter parses frames, calls `StreamSession::send`, and forwards `try_recv_event` output. It is synchronous: one accept thread and one thread per connection, with no async runtime.

### Framing

- Control messages are text frames, one JSON object each, with a `type` field. Client types: `start` (`version{major,minor}`, `format{encoding: "s16le"|"f32le", sample_rate_hz, channels}`), `commit` (`frames`), `cancel`, `close`. Server types: `started` (`version`, `limits`), `credit` (`samples`), `partial` (`revision`, `audio_samples`, `text`), `final` (`audio_samples`, `text`), `cancelled`, `error` (`code`, `message`). Unknown extra fields on client messages are ignored.
- Audio is a binary frame in the envelope above. One WebSocket message is one audio frame.
- A message that is not valid JSON of a known type, or an undecodable binary frame, is `malformed_frame` (`unsupported_version` for a wrong envelope version).

### Lifecycle

A terminal event is followed by a WebSocket close frame (normal closure) and the server waits briefly for the client's reply. `close` from the client ends the connection after any `cancelled` event. A peer close frame is answered with a flushed close reply, and a dropped connection is a disconnect; both release the stream without events. Every closing handshake is bounded in total by `close_timeout`. Protocol violations the adapter detects itself are answered with one `error` event (unless a terminal event already went out) and a close frame with code 1002 (protocol), 1007 (invalid payload), or 1009 (too big).

### Bounds

- `max_connections` caps simultaneous connections; extra TCP connections are closed before the handshake. The coordinator's `max_streams` is separate; a connection that cannot open a stream receives `error` code `internal` and is closed.
- Inbound messages are capped at the larger of one maximal audio frame (`10 + 4 * max_frame_samples` bytes) and `max_text_bytes` (default 16 KiB). Larger messages are refused by the WebSocket layer, answered with `frame_too_large`, and closed with 1009. A frame within the byte cap but over `max_frame_samples` is `frame_too_large` from the coordinator.
- `handshake_timeout` is an absolute deadline for the whole opening handshake, measured from accept on a monotonic clock, so a peer sending bytes slowly cannot hold a connection slot past it. Shutdown interrupts a handshake in progress within one `poll_interval`.
- Outbound buffering is the coordinator's bounded event queue plus a 64 KiB socket write buffer. A client that stops reading hits `write_timeout` and is disconnected. `write_timeout` bounds each blocking write call, not a whole message or connection.
- `idle_timeout` closes a connection with no inbound message, except while the stream is committing.
- `WsServer::shutdown` (also on drop) stops accepting, closes connections with 1001, and joins all adapter threads. The coordinator is shut down separately by its owner.

## HTTP adapter

`HttpServer::bind(addr, Arc<Coordinator>, HttpConfig)` listens on a TCP address and serves one stream per request. HTTP/1.1 parsing, chunked transfer decoding, and connection handling are done by `hyper`; the adapter decides nothing about the stream. It parses upload records, calls `StreamSession::send`, and forwards `try_recv_event` output, exactly as the WebSocket adapter does. It can share one `Coordinator` (and therefore one `PriorityScheduler` and worker pool) with `WsServer`; the `http_and_websocket_share_one_coordinator` test runs both against one coordinator.

### Endpoint

`POST /v1/stream`, HTTP/1.1 only, `Content-Type: application/vnd.devl.stream`. One request is one stream; connections are not reused (`Connection: close`).

| Condition | Response |
| :--- | :--- |
| Path other than `/v1/stream` | 404 |
| Method other than `POST` | 405 with `Allow: POST` |
| Other `Content-Type` | 415 |
| HTTP version other than 1.1 | 505 |
| Open-stream cap reached or coordinator shut down | 503, `internal` error |
| Accepted | 200, `Content-Type: application/x-ndjson`, chunked body |

Rejections carry a single `error` event line as the body. Once the response is 200, every stream failure is an `error` event in the body, never a different HTTP status.

### Upload framing

The request body is a sequence of records, sent either with `Transfer-Encoding: chunked` (for incremental upload) or a `Content-Length` (for a body known up front). HTTP chunk boundaries carry no meaning: a record may be split across any number of chunks and several records may share one, so a proxy that re-chunks the body does not change the stream.

```text
record := length:u32le payload
payload := '{' ...      JSON control message (start, commit, cancel, close)
         | 0x01 0x01 .. audio envelope (see Audio frame envelope)
```

- `length` is little-endian and counts the payload only. A zero length is `malformed_frame`.
- A payload whose first byte is `{` is a JSON control message in the encoding of the WebSocket adapter (`start`, `commit`, `cancel`, `close`). Any other first byte is an audio frame envelope, whose first byte is the protocol major, so a wrong layout version is `unsupported_version`.
- A record may be at most the larger of one maximal audio frame (`10 + 4 * max_frame_samples` bytes) and `max_text_bytes` (default 16 KiB). The length prefix is checked before the payload is buffered; a larger record is `frame_too_large`. A JSON record over `max_text_bytes` is also `frame_too_large`.
- Records are processed in order and mapped one to one onto client messages, so every sequencing, limit, and credit rule above applies unchanged.

### Event framing

The response body is newline-delimited JSON: one event per line, in the JSON encoding of the WebSocket adapter (`started`, `credit`, `partial`, `final`, `cancelled`, `error`). The server writes each event as its own HTTP chunk, but clients must split on newlines, not chunk boundaries. The response head and `started` are sent without waiting for the request body to end, and later events are written while the upload continues, so a client that reads and writes concurrently sees `partial` before it sends `commit`. Exactly one terminal event ends the stream; the response body ends after it.

### Lifecycle and input errors

| Situation | Behavior |
| :--- | :--- |
| `commit` sent, final produced | `final`, response ends. |
| `cancel` or `close` before a terminal event | `cancelled`, response ends. |
| Contract violation (order, sequence, limits, credit) | The coordinator's `error` event, response ends. |
| Invalid record (bad length, JSON, or envelope) | One `error` event with `malformed_frame`, `unsupported_version`, or `frame_too_large`, then the response ends. |
| Upload ends cleanly (final chunk) before `commit` or `cancel` | `error` with `invalid_message_order`. After `commit`, the server keeps waiting for the final. |
| Upload ends cleanly inside a record | `error` with `malformed_frame`. |
| Connection reset, aborted chunked body, or client stops reading | The stream is released with no event, since there is nobody to tell. |
| Server shutdown, idle timeout, or stream deadline | `error` with `internal` and a message naming the cause. |

The contract has no dedicated timeout code, so timeouts use `internal`; messages are not stable, so clients should key on the HTTP status and event `type`.

After a terminal event the adapter keeps discarding upload bytes for a short bounded time before ending the response, so a client still uploading usually receives the terminal event instead of a connection reset.

### Bounds

- `max_connections` caps simultaneous connections; extra TCP connections are closed. The coordinator's `max_streams` is separate and reported as 503.
- `header_timeout` is an absolute deadline for the request head from the first read, so a client dribbling headers cannot hold a slot.
- `max_body_bytes` (default 128 MiB) caps the total upload; exceeding it is `stream_too_long`. `max_stream_samples` is enforced independently by the contract.
- `max_stream_duration` (default 15 min) is an absolute deadline from the start of the stream, whatever the client sends. `idle_timeout` bounds inbound silence and does not apply while committing. A hard per-connection backstop also bounds anything the stream task does not cover.
- Outbound buffering is the coordinator's bounded event queue plus a small channel to the connection. An event that cannot be delivered within `write_timeout` drops the client; this is a per-event bound, not a deadline for the stream.
- `drain_timeout` and `drain_bytes` bound the post-terminal discard of upload bytes.
- `HttpServer::shutdown` (also on drop) stops accepting, fails open streams, and stops the runtime after `shutdown_grace`.

### Clients

Any HTTP/1.1 client that can send a chunked request body and read a chunked response while the request is still open can use the endpoint. The tests exercise three: `hyper`'s client (incremental body, incremental response), `curl`, and raw TCP for malformed requests. `curl -T -` reads its standard input with blocking reads and therefore surfaces response lines only when it next reads input, not while idle; use a client that reads and writes concurrently for lowest latency.

## Local server

`cargo run -p devl-server` starts one `Coordinator` and serves the HTTP and WebSocket adapters on it. It selects a backend (`mock`, or `whisper` and `qwen3-asr` with `--features candle`), optionally installs `SilenceEndpointPolicy`, prints the bound addresses on stdout, and stops when stdin closes. The `stream_client` example is a blocking reference client for both transports that respects audio credit. The `observer_log` example runs the same adapters in process with an observer installed (see [Observation](#observation)). Usage, model setup, and supported limits are in the repository README.

Server-side limits applied per backend: Whisper streams are capped at 30 s of audio and Qwen3-ASR streams at the backend's 120 s default, replacing the 5 min default `max_stream_samples`. The binary has no TLS, authentication, or rate limiting.

### Test coverage

- `tests/batching.rs` runs in CI. With a deterministic batch-capable mock it checks that queued commits share verification and decode calls and match the offline decode, that batch sizes zero and one and a backend without batch support issue no batched call, the configured size limit, that a commit accepted during an in-flight draft decode call makes both drafts retire after that call with their verified prefixes, cancel and disconnect during a batched call, shutdown with a batch in flight, recovery after a backend panic, that a panic in a model call or in encoding at admission fails the stream and removes its queued commit before the panicked job's permit is released (with a second lane ready to admit it), that a commit accepted while a retiring row is detokenized prevents the next call, and HTTP and WebSocket streams batched on one coordinator with finals equal to a batch size of one. Each test also checks that every session is dropped and every permit released.
- `tests/observer.rs` runs in CI. On the scalar and batched paths it checks the exact event sequence of a draft, partial, commit, and final; a cancel during a running draft and during a running commit (`StreamEnded` before the cancelled `JobFinished`, then `StreamReleased`); that a queued commit removed by cancel reports no job events; every end reason; a backend panic; an automatic commit from an endpoint policy; that observer panics lose only their own events and do not affect finals or cleanup; that default hooks match `Coordinator::new`; and, with concurrent streams mixing commits, cancels, closes, and disconnects, the per-stream ordering, identifier, and duration invariants and that calls for one stream never overlap.
- `tests/e2e_smoke.rs` runs in CI. It starts the real binary with the mock backend and checks, for both transports against one server: final text equal to the backend's offline decode, split frames, disconnect followed by reuse of the only stream slot, a `sequence_violation` error followed by a clean stream, endpointing without a client `commit`, shutdown when stdin closes, and concurrent HTTP and WebSocket streams of uneven length with `--max-batch-size` 1, 4 (with a collection delay), and 8, whose finals must equal the offline decode in every configuration.
- `tests/real_model_smoke.rs` is opt-in (`#[ignore]`, feature `candle`). For Whisper and the pinned Qwen3-ASR checkpoint it compares the final token ids of a direct `DevlSession` with the ids behind the `final` event of an HTTP stream and of a WebSocket stream over identical PCM and session settings. The wire carries text only, so the ids are read at the coordinator's detokenizer, and the test requires that the final text map to exactly the direct session's ids. Procedure: README, "CI and real-model smoke checks".
