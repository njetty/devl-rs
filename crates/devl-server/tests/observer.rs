//! Deterministic tests for coordinator observer hooks.
//!
//! Each lifecycle test runs on the scalar path and on the batched path and
//! expects the same event sequence. Running jobs are parked with a mock step
//! hook so cancellations arrive at a known point.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use devl_core::mock::{MOCK_EOS_TOKEN, MockBackend};
use devl_core::{SchedulerConfig, StreamId, TokenId};
use devl_server::*;

const WAIT: Duration = Duration::from_secs(20);
const SAMPLE_VALUE: i16 = 100;
/// Disables cadence drafts.
const NO_DRAFTS: u64 = 1 << 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    Scalar,
    Batched,
}

const PATHS: [Path; 2] = [Path::Scalar, Path::Batched];

fn config(path: Path, cadence: u64) -> CoordinatorConfig {
    CoordinatorConfig {
        workers: 1,
        scheduler: SchedulerConfig {
            max_concurrent_drafts: 2,
        },
        draft_cadence_samples: cadence,
        max_streams: 32,
        batching: BatchingConfig {
            max_batch_size: if path == Path::Batched { 2 } else { 1 },
            draft_wait: Duration::ZERO,
        },
        ..CoordinatorConfig::default()
    }
}

/// Records events and detects overlapping calls for one stream.
#[derive(Default)]
struct Recorder {
    events: Mutex<Vec<ObserverEvent>>,
    changed: Condvar,
    in_call: Mutex<HashSet<StreamId>>,
    overlaps: AtomicUsize,
}

impl CoordinatorObserver for Recorder {
    fn on_event(&self, event: &ObserverEvent) {
        if !self.in_call.lock().unwrap().insert(event.stream) {
            self.overlaps.fetch_add(1, Ordering::SeqCst);
        }
        // Widen the window for overlapping deliveries.
        thread::yield_now();
        self.events.lock().unwrap().push(*event);
        self.in_call.lock().unwrap().remove(&event.stream);
        self.changed.notify_all();
    }
}

impl Recorder {
    fn of(&self, id: StreamId) -> Vec<ObserverEvent> {
        let events = self.events.lock().unwrap();
        events.iter().filter(|e| e.stream == id).copied().collect()
    }

    /// Wait until `id`'s `StreamReleased` has been delivered.
    fn released(&self, id: StreamId) -> Vec<ObserverEvent> {
        let deadline = Instant::now() + WAIT;
        let mut events = self.events.lock().unwrap();
        loop {
            let done = events
                .iter()
                .any(|e| e.stream == id && matches!(e.kind, EventKind::StreamReleased { .. }));
            if done {
                return events.iter().filter(|e| e.stream == id).copied().collect();
            }
            let left = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for StreamReleased");
            events = self.changed.wait_timeout(events, left).unwrap().0;
        }
    }
}

fn job(job: &JobRef) -> &'static str {
    match job.kind {
        JobKind::Draft => "draft",
        JobKind::Commit => "commit",
    }
}

/// Compact, timing-free description of an event.
fn shape(e: &ObserverEvent) -> String {
    match &e.kind {
        EventKind::StreamOpened => "opened".into(),
        EventKind::CommitAccepted { automatic } => {
            format!("commit {}", if *automatic { "auto" } else { "manual" })
        }
        EventKind::JobStarted { job: j, .. } => format!("start {}", job(j)),
        EventKind::JobFinished {
            job: j, outcome, ..
        } => format!("finish {} {outcome:?}", job(j)),
        EventKind::PartialQueued {
            revision,
            audio_samples,
        } => format!("partial {revision} {audio_samples}"),
        EventKind::StreamEnded { reason, .. } => format!("ended {reason:?}"),
        EventKind::StreamReleased { .. } => "released".into(),
        other => format!("{other:?}"),
    }
}

fn shapes(events: &[ObserverEvent]) -> Vec<String> {
    events.iter().map(shape).collect()
}

/// Per-stream ordering, identifier, and timing invariants from the
/// `observer` module documentation.
fn check(events: &[ObserverEvent]) {
    let s = shapes(events);
    assert!(matches!(events[0].kind, EventKind::StreamOpened), "{s:?}");
    assert!(
        matches!(
            events.last().unwrap().kind,
            EventKind::StreamReleased { .. }
        ),
        "{s:?}"
    );
    let count = |f: fn(&EventKind) -> bool| events.iter().filter(|e| f(&e.kind)).count();
    assert_eq!(count(|k| matches!(k, EventKind::StreamOpened)), 1, "{s:?}");
    assert_eq!(
        count(|k| matches!(k, EventKind::StreamEnded { .. })),
        1,
        "{s:?}"
    );
    assert_eq!(
        count(|k| matches!(k, EventKind::StreamReleased { .. })),
        1,
        "{s:?}"
    );
    assert!(
        count(|k| matches!(k, EventKind::CommitAccepted { .. })) <= 1,
        "{s:?}"
    );

    let opened = events[0].at;
    let mut last_at = opened;
    let mut ended_at = None;
    let mut committed = false;
    let mut running: Option<(JobRef, Instant)> = None;
    let mut last_seq = None;
    for e in events {
        assert!(e.at >= last_at, "timestamps decreased: {s:?}");
        last_at = e.at;
        match e.kind {
            EventKind::CommitAccepted { .. } => {
                assert!(ended_at.is_none(), "commit after end: {s:?}");
                committed = true;
            }
            EventKind::PartialQueued { .. } => {
                assert!(ended_at.is_none(), "partial after end: {s:?}");
                assert!(!committed, "partial after commit: {s:?}");
            }
            EventKind::JobStarted {
                job, batch_jobs, ..
            } => {
                assert!(ended_at.is_none(), "job started after end: {s:?}");
                assert!(running.is_none(), "overlapping jobs: {s:?}");
                assert!(batch_jobs >= 1);
                if job.kind == JobKind::Commit {
                    assert!(committed, "commit job before CommitAccepted: {s:?}");
                }
                if let Some(prev) = last_seq {
                    assert!(job.seq > prev, "job seq not increasing: {s:?}");
                }
                last_seq = Some(job.seq);
                running = Some((job, e.at));
            }
            EventKind::JobFinished {
                job,
                elapsed,
                outcome,
            } => {
                let (started, at) = running.take().expect("finish without start");
                assert_eq!(started, job);
                assert_eq!(elapsed, e.at - at);
                if outcome == JobOutcome::Panicked {
                    assert!(ended_at.is_none(), "{s:?}");
                }
            }
            EventKind::StreamEnded { reason, open_for } => {
                assert_eq!(open_for, e.at - opened);
                if reason == EndReason::Final {
                    assert!(running.is_none(), "final before commit finished: {s:?}");
                }
                ended_at = Some(e.at);
            }
            EventKind::StreamReleased { since_end } => {
                assert!(running.is_none(), "released while a job ran: {s:?}");
                assert_eq!(since_end, e.at - ended_at.unwrap());
            }
            _ => {}
        }
    }
}

fn text(tokens: &[TokenId]) -> String {
    tokens
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

type Coord = Coordinator<MockBackend>;

fn observed(backend: MockBackend, config: CoordinatorConfig) -> (Coord, Arc<Recorder>) {
    let recorder = Arc::new(Recorder::default());
    let hooks = CoordinatorHooks::new().observer(recorder.clone());
    let c = Coordinator::with_hooks(backend, text, config, hooks).unwrap();
    (c, recorder)
}

fn audio(seq: u64, n: usize) -> ClientMessage {
    ClientMessage::Audio(AudioFrame::from_s16(seq, &vec![SAMPLE_VALUE; n]))
}

fn commit(frames: u64) -> ClientMessage {
    ClientMessage::Commit { frames }
}

fn start(c: &Coord) -> StreamSession<MockBackend> {
    let s = c.open_stream().unwrap();
    s.send(&ClientMessage::Start {
        version: PROTOCOL_VERSION,
        format: AudioFormat::mono_16k_s16(),
    })
    .unwrap();
    assert!(matches!(next(&s), ServerEvent::Started { .. }));
    s
}

fn next(s: &StreamSession<MockBackend>) -> ServerEvent {
    s.recv_event_timeout(WAIT)
        .expect("timed out waiting for event")
}

fn wait_for(s: &StreamSession<MockBackend>, f: impl Fn(&ServerEvent) -> bool) -> ServerEvent {
    loop {
        let e = next(s);
        if f(&e) {
            return e;
        }
    }
}

fn is_terminal(e: &ServerEvent) -> bool {
    matches!(
        e,
        ServerEvent::Final { .. } | ServerEvent::Cancelled | ServerEvent::Error(_)
    )
}

struct Gate {
    entered: Receiver<()>,
    release: Sender<()>,
}

impl Gate {
    fn wait_entered(&self) {
        self.entered
            .recv_timeout(WAIT)
            .expect("worker never entered the gate");
    }
    fn release(&self) {
        self.release.send(()).unwrap();
    }
}

/// Mock (batching up to 2 rows) whose first decode step parks until released.
fn gated(transcripts: Vec<(usize, Vec<TokenId>)>) -> (MockBackend, Gate) {
    let (entered_tx, entered) = channel();
    let (release, release_rx) = channel();
    let entered_tx = Mutex::new(entered_tx);
    let release_rx = Mutex::new(release_rx);
    let remaining = Mutex::new(1usize);
    let backend = MockBackend::with_transcripts(transcripts)
        .with_batch_limit(2)
        .with_step_hook(move |_| {
            let park = {
                let mut n = remaining.lock().unwrap();
                let park = *n > 0;
                *n = n.saturating_sub(1);
                park
            };
            if park {
                let _ = entered_tx.lock().unwrap().send(());
                let _ = release_rx.lock().unwrap().recv_timeout(WAIT);
            }
        });
    (backend, Gate { entered, release })
}

fn assert_clean(c: &Coord) {
    c.shutdown();
    let s = c.stats();
    assert_eq!(
        (s.open_streams, s.pending_commits, s.pending_drafts),
        (0, 0, 0)
    );
    assert_eq!((s.active_commits, s.active_drafts), (0, 0));
}

#[test]
fn lifecycle_orders_draft_partial_commit_and_final() {
    for path in PATHS {
        let mock = MockBackend::with_transcripts([(160, vec![11, 12, MOCK_EOS_TOKEN])])
            .with_batch_limit(2);
        let (c, rec) = observed(mock, config(path, 160));
        let s = start(&c);
        let id = s.stream_id();
        s.send(&audio(0, 160)).unwrap();
        wait_for(&s, |e| matches!(e, ServerEvent::Partial { .. }));
        s.send(&commit(1)).unwrap();
        let fin = wait_for(&s, is_terminal);
        assert!(matches!(fin, ServerEvent::Final { .. }), "{path:?}");
        let events = rec.released(id);
        assert_eq!(
            shapes(&events),
            [
                "opened",
                "start draft",
                "finish draft Completed",
                "partial 0 160",
                "commit manual",
                "start commit",
                "finish commit Completed",
                "ended Final",
                "released",
            ],
            "{path:?}"
        );
        check(&events);
        for e in &events {
            assert_eq!(e.stream, id);
            if let EventKind::JobStarted {
                batch_jobs, queued, ..
            } = e.kind
            {
                assert!(queued <= e.at - events[0].at);
                if path == Path::Scalar {
                    assert_eq!(batch_jobs, 1);
                }
            }
        }
        drop(s);
        assert_clean(&c);
        assert_eq!(rec.of(id).len(), events.len(), "events after release");
        assert_eq!(rec.overlaps.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn cancel_during_running_draft_reports_cancelled_job_after_end() {
    for path in PATHS {
        let (mock, gate) = gated(vec![(160, vec![1, 2, 3, 4, MOCK_EOS_TOKEN])]);
        let (c, rec) = observed(mock, config(path, 160));
        let s = start(&c);
        let id = s.stream_id();
        s.send(&audio(0, 160)).unwrap();
        gate.wait_entered();
        s.send(&ClientMessage::Cancel).unwrap();
        // The running draft holds the session, so the stream is not released.
        assert_eq!(
            shapes(&rec.of(id)),
            ["opened", "start draft", "ended Cancelled"],
            "{path:?}"
        );
        gate.release();
        let events = rec.released(id);
        assert_eq!(
            shapes(&events),
            [
                "opened",
                "start draft",
                "ended Cancelled",
                "finish draft Cancelled",
                "released",
            ],
            "{path:?}"
        );
        check(&events);
        drop(s);
        assert_clean(&c);
    }
}

#[test]
fn cancel_during_running_commit_discards_and_reports_cancelled() {
    for path in PATHS {
        let (mock, gate) = gated(vec![(8, vec![1, 2, 3, MOCK_EOS_TOKEN])]);
        let (c, rec) = observed(mock, config(path, NO_DRAFTS));
        let s = start(&c);
        let id = s.stream_id();
        s.send(&audio(0, 8)).unwrap();
        s.send(&commit(1)).unwrap();
        gate.wait_entered();
        s.send(&ClientMessage::Cancel).unwrap();
        gate.release();
        let events = rec.released(id);
        assert_eq!(
            shapes(&events),
            [
                "opened",
                "commit manual",
                "start commit",
                "ended Cancelled",
                "finish commit Cancelled",
                "released",
            ],
            "{path:?}"
        );
        check(&events);
        drop(s);
        assert_clean(&c);
    }
}

#[test]
fn queued_job_removed_by_cancel_reports_no_job_events() {
    for path in PATHS {
        let (mock, gate) = gated(vec![
            (8, vec![1, 2, 3, MOCK_EOS_TOKEN]),
            (16, vec![4, 5, MOCK_EOS_TOKEN]),
        ]);
        let (c, rec) = observed(mock, config(path, NO_DRAFTS));
        let busy = start(&c);
        busy.send(&audio(0, 8)).unwrap();
        busy.send(&commit(1)).unwrap();
        gate.wait_entered();

        let queued = start(&c);
        let id = queued.stream_id();
        queued.send(&audio(0, 16)).unwrap();
        queued.send(&commit(1)).unwrap();
        queued.send(&ClientMessage::Cancel).unwrap();
        let events = rec.released(id);
        assert_eq!(
            shapes(&events),
            ["opened", "commit manual", "ended Cancelled", "released"],
            "{path:?}"
        );
        check(&events);

        gate.release();
        assert!(matches!(
            wait_for(&busy, is_terminal),
            ServerEvent::Final { .. }
        ));
        check(&rec.released(busy.stream_id()));
        drop((busy, queued));
        assert_clean(&c);
    }
}

#[test]
fn terminal_reasons_cover_close_disconnect_errors_and_shutdown() {
    for path in PATHS {
        let (c, rec) = observed(MockBackend::new(), config(path, NO_DRAFTS));

        // `Close` before `Start` ends the stream without a terminal event.
        let closed = c.open_stream().unwrap();
        closed.send(&ClientMessage::Close).unwrap();
        let events = rec.released(closed.stream_id());
        assert_eq!(shapes(&events), ["opened", "ended Closed", "released"]);
        check(&events);

        // `Close` while streaming behaves like `Cancel`.
        let mid = start(&c);
        mid.send(&audio(0, 8)).unwrap();
        mid.send(&ClientMessage::Close).unwrap();
        let events = rec.released(mid.stream_id());
        assert_eq!(shapes(&events), ["opened", "ended Cancelled", "released"]);
        check(&events);

        let dropped = start(&c);
        let id = dropped.stream_id();
        drop(dropped);
        let events = rec.released(id);
        assert_eq!(
            shapes(&events),
            ["opened", "ended Disconnected", "released"]
        );
        check(&events);

        // Audio before `Start` violates the contract.
        let bad = c.open_stream().unwrap();
        assert!(bad.send(&audio(0, 8)).is_err());
        let events = rec.released(bad.stream_id());
        assert_eq!(
            shapes(&events),
            ["opened", "ended Failed(InvalidMessageOrder)", "released"]
        );
        check(&events);

        let open = start(&c);
        open.send(&audio(0, 8)).unwrap();
        c.shutdown();
        let events = rec.released(open.stream_id());
        assert_eq!(shapes(&events), ["opened", "ended Shutdown", "released"]);
        check(&events);
        // Messages after the terminal event record nothing.
        let _ = open.send(&ClientMessage::Cancel);
        drop((closed, mid, bad, open));
        assert_eq!(rec.of(id).len(), 3);
        assert_eq!(rec.overlaps.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn backend_panic_reports_panicked_job_then_internal_failure() {
    for path in PATHS {
        let panics = Mutex::new(1usize);
        let mock = MockBackend::with_transcripts([(160, vec![1, 2, 3, MOCK_EOS_TOKEN])])
            .with_batch_limit(2)
            .with_step_hook(move |_| {
                let mut n = panics.lock().unwrap();
                if *n > 0 {
                    *n -= 1;
                    drop(n);
                    panic!("injected backend panic");
                }
            });
        let (c, rec) = observed(mock, config(path, 160));
        let s = start(&c);
        s.send(&audio(0, 160)).unwrap();
        assert!(matches!(wait_for(&s, is_terminal), ServerEvent::Error(_)));
        let events = rec.released(s.stream_id());
        assert_eq!(
            shapes(&events),
            [
                "opened",
                "start draft",
                "finish draft Panicked",
                "ended Failed(Internal)",
                "released",
            ],
            "{path:?}"
        );
        check(&events);
        drop(s);
        assert_clean(&c);
    }
}

/// Ends the turn on the first audio frame.
struct EndAtOnce;

impl EndpointPolicy for EndAtOnce {
    fn on_audio(&mut self, _frame: &[f32], _total: u64) -> EndpointDecision {
        EndpointDecision::EndTurn
    }
}

#[test]
fn endpointing_commit_is_reported_as_automatic() {
    for path in PATHS {
        let rec = Arc::new(Recorder::default());
        let factory: EndpointPolicyFactory = Arc::new(|_| Box::new(EndAtOnce));
        let hooks = CoordinatorHooks::new()
            .endpointing(factory)
            .observer(rec.clone());
        let mock =
            MockBackend::with_transcripts([(8, vec![7, MOCK_EOS_TOKEN])]).with_batch_limit(2);
        let c = Coordinator::with_hooks(mock, text, config(path, NO_DRAFTS), hooks).unwrap();
        let s = start(&c);
        s.send(&audio(0, 8)).unwrap();
        assert!(matches!(
            wait_for(&s, is_terminal),
            ServerEvent::Final { .. }
        ));
        let events = rec.released(s.stream_id());
        assert_eq!(
            shapes(&events),
            [
                "opened",
                "commit auto",
                "start commit",
                "finish commit Completed",
                "ended Final",
                "released",
            ],
            "{path:?}"
        );
        check(&events);
        drop(s);
        assert_clean(&c);
    }
}

#[test]
fn observer_panics_do_not_affect_inference_or_cleanup() {
    for path in PATHS {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let observer = move |e: &ObserverEvent| {
            if matches!(
                e.kind,
                EventKind::StreamOpened | EventKind::JobStarted { .. }
            ) {
                panic!("injected observer panic");
            }
            sink.lock().unwrap().push((e.stream, shape(e)));
        };
        let hooks = CoordinatorHooks::new().observer(Arc::new(observer));
        let mock =
            MockBackend::with_transcripts([(8, vec![7, MOCK_EOS_TOKEN])]).with_batch_limit(2);
        let c = Coordinator::with_hooks(mock, text, config(path, NO_DRAFTS), hooks).unwrap();
        let mut ids = Vec::new();
        for _ in 0..2 {
            let s = start(&c);
            ids.push(s.stream_id());
            s.send(&audio(0, 8)).unwrap();
            s.send(&commit(1)).unwrap();
            assert_eq!(
                wait_for(&s, is_terminal),
                ServerEvent::Final {
                    audio_samples: 8,
                    text: "7 0".into()
                }
            );
        }
        assert_clean(&c);
        // Only the panicking deliveries are lost.
        let expected = [
            "commit manual",
            "finish commit Completed",
            "ended Final",
            "released",
        ];
        let seen = seen.lock().unwrap();
        for id in ids {
            let of: Vec<&str> = seen
                .iter()
                .filter(|(s, _)| *s == id)
                .map(|(_, e)| e.as_str())
                .collect();
            assert_eq!(of, expected, "{path:?}");
        }
    }
}

#[test]
fn default_hooks_match_new() {
    let run = |c: Coord| {
        let s = start(&c);
        s.send(&audio(0, 8)).unwrap();
        s.send(&commit(1)).unwrap();
        let fin = wait_for(&s, is_terminal);
        drop(s);
        assert_clean(&c);
        fin
    };
    let mock = || MockBackend::with_transcripts([(8, vec![7, 8, MOCK_EOS_TOKEN])]);
    let cfg = config(Path::Scalar, NO_DRAFTS);
    let plain = run(Coordinator::new(mock(), text, cfg).unwrap());
    let hooked =
        run(Coordinator::with_hooks(mock(), text, cfg, CoordinatorHooks::default()).unwrap());
    assert_eq!(plain, hooked);
    assert_eq!(
        format!("{:?}", CoordinatorHooks::default()),
        "CoordinatorHooks { endpointing: false, observer: false }"
    );
}

/// Many streams on many threads, mixing commits, cancels, closes, and
/// disconnects with cadence drafts. Every stream must satisfy the ordering
/// invariants and no stream may see overlapping observer calls.
#[test]
fn concurrent_streams_keep_per_stream_order() {
    for path in PATHS {
        let mock = MockBackend::new().with_batch_limit(3);
        let cfg = CoordinatorConfig {
            workers: 3,
            batching: BatchingConfig {
                max_batch_size: if path == Path::Batched { 3 } else { 1 },
                draft_wait: Duration::ZERO,
            },
            ..config(path, 320)
        };
        let (c, rec) = observed(mock, cfg);
        let c = Arc::new(c);
        let ids: Vec<StreamId> = (0..24)
            .map(|i| {
                let c = Arc::clone(&c);
                thread::spawn(move || {
                    let s = start(&c);
                    let id = s.stream_id();
                    for seq in 0..4 {
                        s.send(&audio(seq, 160)).unwrap();
                    }
                    match i % 4 {
                        0 => {
                            s.send(&commit(4)).unwrap();
                            assert!(is_terminal(&wait_for(&s, is_terminal)));
                        }
                        1 => {
                            s.send(&commit(4)).unwrap();
                            s.send(&ClientMessage::Cancel).unwrap();
                        }
                        2 => s.send(&ClientMessage::Close).unwrap(),
                        _ => {}
                    }
                    drop(s);
                    id
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect();
        for id in &ids {
            check(&rec.released(*id));
        }
        c.shutdown();
        assert_eq!(rec.overlaps.load(Ordering::SeqCst), 0, "{path:?}");
    }
}
