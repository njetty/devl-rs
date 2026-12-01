//! Deterministic tests for opt-in batched execution in the coordinator.
//!
//! The mock backend accepts batched verification and decode (each row runs
//! the scalar method, so outputs are exact) and counts batched calls. A step
//! hook parks the worker inside a model call so commits, cancels, disconnects,
//! and shutdown arrive while a batch is known to be in flight.

#![cfg(feature = "mock")]

#[path = "../examples/support/client.rs"]
mod client;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use devl_core::mock::{MOCK_EOS_TOKEN, MockBackend};
use devl_core::{
    BatchResult, DecodeRow, DevlBackend, SchedulerConfig, StepOutput, TokenId, VerifyOutput,
    VerifyRow,
};
use devl_server::*;

const WAIT: Duration = Duration::from_secs(20);
const SAMPLE_VALUE: i16 = 100;
/// Disables cadence drafts for tests that only exercise commits.
const NO_DRAFTS: u64 = 1 << 40;

/// Mock wrapper that counts live clones (to prove sessions are dropped),
/// forwards the batch hooks, and carries the panic probes.
struct Tracked {
    inner: MockBackend,
    live: Arc<AtomicUsize>,
    probe: Arc<Probe>,
}

/// One-shot panic instrumentation shared by every clone of a backend.
#[derive(Default)]
struct Probe {
    /// Parks the next `encode_audio` call, then panics.
    encode_panic: Mutex<Option<Parker>>,
    /// Parks the first clone dropped while its thread unwinds.
    unwind_drop: Mutex<Option<Parker>>,
}

/// Worker side of a [`Gate`].
struct Parker {
    entered: Sender<()>,
    release: Receiver<()>,
}

impl Parker {
    fn park(self) {
        let _ = self.entered.send(());
        let _ = self.release.recv_timeout(WAIT);
    }
}

fn parker() -> (Parker, Gate) {
    let (entered_tx, entered) = channel();
    let (release, release_rx) = channel();
    let parker = Parker {
        entered: entered_tx,
        release: release_rx,
    };
    (parker, Gate { entered, release })
}

impl Probe {
    fn arm(slot: &Mutex<Option<Parker>>) -> Gate {
        let (parker, gate) = parker();
        *slot.lock().unwrap() = Some(parker);
        gate
    }

    fn take(slot: &Mutex<Option<Parker>>) -> Option<Parker> {
        slot.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
}

impl Clone for Tracked {
    fn clone(&self) -> Self {
        self.live.fetch_add(1, Ordering::SeqCst);
        Self {
            inner: self.inner.clone(),
            live: Arc::clone(&self.live),
            probe: Arc::clone(&self.probe),
        }
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        if thread::panicking()
            && let Some(parker) = Probe::take(&self.probe.unwind_drop)
        {
            parker.park();
        }
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

type Enc = <MockBackend as DevlBackend>::AudioEncoding;
type Kv = <MockBackend as DevlBackend>::KvCache;
type Err = <MockBackend as DevlBackend>::Error;

impl DevlBackend for Tracked {
    type Error = Err;
    type AudioEncoding = Enc;
    type KvCache = Kv;

    fn eos_token(&self) -> TokenId {
        self.inner.eos_token()
    }
    fn new_kv_cache(&self) -> Result<Kv, Err> {
        self.inner.new_kv_cache()
    }
    fn encode_audio(&self, pcm: &[f32], prior: Option<&Enc>) -> Result<Enc, Err> {
        if let Some(parker) = Probe::take(&self.probe.encode_panic) {
            parker.park();
            panic!("injected encoder panic");
        }
        self.inner.encode_audio(pcm, prior)
    }
    fn verify_draft(&self, e: &Enc, kv: &mut Kv, d: &[TokenId]) -> Result<VerifyOutput, Err> {
        self.inner.verify_draft(e, kv, d)
    }
    fn rollback_kv(&self, kv: &mut Kv, n: usize) -> Result<(), Err> {
        self.inner.rollback_kv(kv, n)
    }
    fn decode_step(&self, e: &Enc, kv: &mut Kv, t: TokenId) -> Result<StepOutput, Err> {
        self.inner.decode_step(e, kv, t)
    }
    fn verify_batch_prefix(&self, rows: &[VerifyRow<'_, Enc, Kv>]) -> usize {
        self.inner.verify_batch_prefix(rows)
    }
    fn verify_batch(&self, rows: &mut [VerifyRow<'_, Enc, Kv>]) -> BatchResult<VerifyOutput, Err> {
        self.inner.verify_batch(rows)
    }
    fn decode_batch_prefix(&self, rows: &[DecodeRow<'_, Enc, Kv>]) -> usize {
        self.inner.decode_batch_prefix(rows)
    }
    fn decode_batch(&self, rows: &mut [DecodeRow<'_, Enc, Kv>]) -> BatchResult<StepOutput, Err> {
        self.inner.decode_batch(rows)
    }
}

/// Test side of a gate that parks the first `blocks` decode steps.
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

/// Mock with batching up to `limit` rows whose first `blocks` decode steps
/// park until released.
fn gated(
    transcripts: Vec<(usize, Vec<TokenId>)>,
    limit: usize,
    blocks: usize,
) -> (MockBackend, Gate) {
    let (entered_tx, entered) = channel();
    let (release, release_rx) = channel();
    let entered_tx = Mutex::new(entered_tx);
    let release_rx = Mutex::new(release_rx);
    let remaining = Mutex::new(blocks);
    let backend = MockBackend::with_transcripts(transcripts)
        .with_batch_limit(limit)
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

fn text(tokens: &[TokenId]) -> String {
    tokens
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

type Coord = Coordinator<Tracked>;

fn coordinator(backend: MockBackend, config: CoordinatorConfig) -> (Coord, Arc<AtomicUsize>) {
    let (c, live, _) = probed(backend, text, config);
    (c, live)
}

/// Like [`coordinator`], with a custom detokenizer and the backend's probe.
fn probed(
    backend: MockBackend,
    detokenizer: impl Fn(&[TokenId]) -> String + Send + Sync + 'static,
    config: CoordinatorConfig,
) -> (Coord, Arc<AtomicUsize>, Arc<Probe>) {
    let live = Arc::new(AtomicUsize::new(1));
    let probe = Arc::new(Probe::default());
    let tracked = Tracked {
        inner: backend,
        live: Arc::clone(&live),
        probe: Arc::clone(&probe),
    };
    let c = Coordinator::new(tracked, detokenizer, config).unwrap();
    (c, live, probe)
}

fn batched(max_batch_size: usize) -> CoordinatorConfig {
    CoordinatorConfig {
        workers: 1,
        scheduler: SchedulerConfig {
            max_concurrent_drafts: 4,
        },
        draft_cadence_samples: NO_DRAFTS,
        max_streams: 16,
        batching: BatchingConfig {
            max_batch_size,
            draft_wait: Duration::ZERO,
        },
        ..CoordinatorConfig::default()
    }
}

fn audio(seq: u64, n: usize) -> ClientMessage {
    ClientMessage::Audio(AudioFrame::from_s16(seq, &vec![SAMPLE_VALUE; n]))
}

fn commit(frames: u64) -> ClientMessage {
    ClientMessage::Commit { frames }
}

fn start(c: &Coord) -> StreamSession<Tracked> {
    let s = c.open_stream().unwrap();
    s.send(&ClientMessage::Start {
        version: PROTOCOL_VERSION,
        format: AudioFormat::mono_16k_s16(),
    })
    .unwrap();
    assert!(matches!(next(&s), ServerEvent::Started { .. }));
    s
}

fn next(s: &StreamSession<Tracked>) -> ServerEvent {
    s.recv_event_timeout(WAIT)
        .expect("timed out waiting for event")
}

fn is_terminal(e: &ServerEvent) -> bool {
    matches!(
        e,
        ServerEvent::Final { .. } | ServerEvent::Cancelled | ServerEvent::Error(_)
    )
}

fn until_terminal(s: &StreamSession<Tracked>) -> Vec<ServerEvent> {
    let mut out = Vec::new();
    loop {
        let e = next(s);
        let done = is_terminal(&e);
        out.push(e);
        if done {
            return out;
        }
    }
}

fn final_of(events: &[ServerEvent]) -> (u64, String) {
    match events.last() {
        Some(ServerEvent::Final {
            audio_samples,
            text,
        }) => (*audio_samples, text.clone()),
        other => panic!("expected Final, got {other:?}"),
    }
}

fn partials(events: &[ServerEvent]) -> Vec<(u64, String)> {
    events
        .iter()
        .filter_map(|e| match e {
            ServerEvent::Partial {
                audio_samples,
                text,
                ..
            } => Some((*audio_samples, text.clone())),
            _ => None,
        })
        .collect()
}

/// Offline decode on an unhooked backend with the same transcripts.
fn reference(transcripts: &[(usize, Vec<TokenId>)], n: usize) -> String {
    let pcm = vec![f32::from(SAMPLE_VALUE) / 32768.0; n];
    let mock = MockBackend::with_transcripts(transcripts.to_vec());
    text(&mock.reference_offline_decode(&pcm, 448))
}

fn wait_for(c: &Coord, what: &str, cond: impl Fn(CoordinatorStats) -> bool) {
    let deadline = Instant::now() + WAIT;
    while !cond(c.stats()) {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {what}: {:?}",
            c.stats()
        );
        thread::sleep(Duration::from_millis(2));
    }
}

fn assert_clean(c: &Coord, live: &AtomicUsize) {
    c.shutdown();
    let s = c.stats();
    assert_eq!(
        (s.open_streams, s.pending_commits, s.pending_drafts),
        (0, 0, 0)
    );
    assert_eq!((s.active_commits, s.active_drafts), (0, 0));
    assert_eq!(live.load(Ordering::SeqCst), 1, "a session was not dropped");
}

fn batch_calls(mock: &MockBackend) -> (usize, usize, usize) {
    let m = mock.metrics();
    (
        m.verify_batch_calls.load(Ordering::SeqCst),
        m.decode_batch_calls.load(Ordering::SeqCst),
        m.max_batch_rows.load(Ordering::SeqCst),
    )
}

/// Blocker audio: one verified token and one decode step, so it parks once.
const BLOCKER: usize = 160;

/// Lengths with distinct derived transcripts of different token counts.
const LENGTHS: [usize; 4] = [800, 1_600, 2_400, 3_200];

/// Park a blocker commit inside its first decode step, commit `LENGTHS`
/// streams behind it, then release. Returns the finals in stream order.
fn run_queued_commits(mock: MockBackend, gate: &Gate, config: CoordinatorConfig) -> Vec<String> {
    let (c, live) = coordinator(mock, config);
    let blocker = start(&c);
    blocker.send(&audio(0, BLOCKER)).unwrap();
    blocker.send(&commit(1)).unwrap();
    gate.wait_entered();

    let streams: Vec<_> = LENGTHS
        .iter()
        .map(|&n| {
            let s = start(&c);
            s.send(&audio(0, n / 2)).unwrap();
            s.send(&audio(1, n / 2)).unwrap();
            s.send(&commit(2)).unwrap();
            s
        })
        .collect();
    wait_for(&c, "queued commits", |s| s.pending_commits == LENGTHS.len());
    gate.release();
    assert_eq!(final_of(&until_terminal(&blocker)).0, BLOCKER as u64);
    let finals = streams
        .iter()
        .zip(LENGTHS)
        .map(|(s, n)| {
            let (samples, text) = final_of(&until_terminal(s));
            assert_eq!(samples, n as u64);
            text
        })
        .collect();
    drop((blocker, streams));
    assert_clean(&c, &live);
    finals
}

#[test]
fn queued_commits_share_model_calls_and_match_offline_decode() {
    let (mock, gate) = gated(vec![], 4, 1);
    let expected: Vec<_> = LENGTHS.iter().map(|&n| reference(&[], n)).collect();
    let finals = run_queued_commits(mock.clone(), &gate, batched(4));
    assert_eq!(finals, expected);
    let (verify, decode, max_rows) = batch_calls(&mock);
    // One verification call for all four queued commits, then shared decode
    // calls until each row stops at its own EOS.
    assert_eq!(verify, 1);
    assert!(decode >= 1);
    assert_eq!(max_rows, 4);
}

#[test]
fn size_one_disabled_and_ineligible_backends_take_the_scalar_path() {
    for (limit, max_batch_size) in [(4, 0), (4, 1), (0, 4)] {
        let (mock, gate) = gated(vec![], limit, 1);
        let expected: Vec<_> = LENGTHS.iter().map(|&n| reference(&[], n)).collect();
        let finals = run_queued_commits(mock.clone(), &gate, batched(max_batch_size));
        assert_eq!(finals, expected, "limit {limit} size {max_batch_size}");
        assert_eq!(batch_calls(&mock), (0, 0, 0), "no batched call expected");
    }
}

#[test]
fn batch_respects_the_configured_size_limit() {
    let (mock, gate) = gated(vec![], 8, 1);
    let expected: Vec<_> = LENGTHS.iter().map(|&n| reference(&[], n)).collect();
    let finals = run_queued_commits(mock.clone(), &gate, batched(2));
    assert_eq!(finals, expected);
    let (verify, _, max_rows) = batch_calls(&mock);
    assert_eq!((verify, max_rows), (2, 2));
}

#[test]
fn commit_yields_in_flight_draft_batch_at_the_next_call_boundary() {
    let transcripts = vec![
        (160, vec![101, 102, 103, 104, 105, 106, MOCK_EOS_TOKEN]),
        (100, vec![7, 8, MOCK_EOS_TOKEN]),
    ];
    let (mock, gate) = gated(transcripts.clone(), 4, 1);
    let (c, live) = coordinator(
        mock.clone(),
        CoordinatorConfig {
            draft_cadence_samples: 160,
            scheduler: SchedulerConfig {
                max_concurrent_drafts: 2,
            },
            // Collect until both drafts are ready; capacity closes the window.
            batching: BatchingConfig {
                max_batch_size: 4,
                draft_wait: WAIT,
            },
            ..batched(4)
        },
    );
    let a = start(&c);
    let b = start(&c);
    let d = start(&c);
    a.send(&audio(0, 160)).unwrap();
    d.send(&audio(0, 160)).unwrap();
    b.send(&audio(0, 100)).unwrap();
    // The two drafts verify together, then park in their first decode call.
    gate.wait_entered();
    assert_eq!(c.stats().active_drafts, 2);
    b.send(&commit(1)).unwrap();
    gate.release();

    assert_eq!(final_of(&until_terminal(&b)), (100, "7 8 0".into()));
    // Each draft finished the in-flight call (verify token plus one step) and
    // retired before any further model call, publishing its verified prefix.
    for s in [&a, &d] {
        let mut events = vec![next(s)];
        while !matches!(events.last(), Some(ServerEvent::Partial { .. })) {
            events.push(next(s));
        }
        assert_eq!(partials(&events), [(160, "101 102".into())]);
    }
    let m = mock.metrics();
    // Two draft rows in one call, then the commit's two steps.
    assert_eq!(m.decode_step_calls.load(Ordering::SeqCst), 4);
    assert_eq!(m.max_batch_rows.load(Ordering::SeqCst), 2);

    // The preempted checkpoints are not promoted; commits finish exactly.
    a.send(&commit(1)).unwrap();
    d.send(&commit(1)).unwrap();
    let want = reference(&transcripts, 160);
    assert_eq!(final_of(&until_terminal(&a)), (160, want.clone()));
    assert_eq!(final_of(&until_terminal(&d)), (160, want));
    drop((a, b, d));
    assert_clean(&c, &live);
}

#[test]
fn cancel_and_disconnect_during_a_batch_discard_only_those_rows() {
    let (mock, gate) = gated(vec![], 4, 2);
    let (c, live) = coordinator(mock.clone(), batched(4));
    let blocker = start(&c);
    blocker.send(&audio(0, BLOCKER)).unwrap();
    blocker.send(&commit(1)).unwrap();
    gate.wait_entered();
    let rows: Vec<_> = [1_600, 2_400, 3_200]
        .iter()
        .map(|&n| {
            let s = start(&c);
            s.send(&audio(0, n)).unwrap();
            s.send(&commit(1)).unwrap();
            s
        })
        .collect();
    wait_for(&c, "queued commits", |s| s.pending_commits == 3);
    gate.release();
    assert!(matches!(
        until_terminal(&blocker).last(),
        Some(ServerEvent::Final { .. })
    ));
    drop(blocker);
    // The three commits are now inside one decode call.
    gate.wait_entered();
    let mut rows = rows.into_iter();
    let (keep, cancel, gone) = (
        rows.next().unwrap(),
        rows.next().unwrap(),
        rows.next().unwrap(),
    );
    cancel.send(&ClientMessage::Cancel).unwrap();
    assert!(matches!(
        until_terminal(&cancel).last(),
        Some(ServerEvent::Cancelled)
    ));
    drop(gone);
    // Retiring rows keep their admission slots until the worker returns.
    assert_eq!(c.stats().open_streams, 3);
    gate.release();

    assert_eq!(
        final_of(&until_terminal(&keep)),
        (1_600, reference(&[], 1_600))
    );
    assert!(cancel.try_recv_event().is_none(), "event after Cancelled");
    drop((keep, cancel));
    wait_for(&c, "released slots", |s| s.open_streams == 0);
    assert_clean(&c, &live);
}

#[test]
fn shutdown_with_an_in_flight_batch_fails_streams_and_joins_workers() {
    let (mock, gate) = gated(vec![], 4, 2);
    let (c, live) = coordinator(mock, batched(4));
    let blocker = start(&c);
    blocker.send(&audio(0, BLOCKER)).unwrap();
    blocker.send(&commit(1)).unwrap();
    gate.wait_entered();
    let streams: Vec<_> = (0..3)
        .map(|_| {
            let s = start(&c);
            s.send(&audio(0, 1_600)).unwrap();
            s.send(&commit(1)).unwrap();
            s
        })
        .collect();
    wait_for(&c, "queued commits", |s| s.pending_commits == 3);
    gate.release();
    assert!(matches!(
        until_terminal(&blocker).last(),
        Some(ServerEvent::Final { .. })
    ));
    // All three commits are inside one decode call.
    gate.wait_entered();
    assert_eq!(c.stats().active_commits, 3);
    let c = Arc::new(c);
    let stopper = {
        let c = Arc::clone(&c);
        thread::spawn(move || c.shutdown())
    };
    for s in &streams {
        match until_terminal(s).last() {
            Some(ServerEvent::Error(e)) => assert_eq!(e.code, ErrorCode::Internal),
            other => panic!("expected internal error, got {other:?}"),
        }
    }
    gate.release();
    stopper.join().unwrap();
    drop((blocker, streams));
    assert_clean(&c, &live);
}

#[test]
fn backend_panic_fails_the_batch_rows_and_the_lane_recovers() {
    // Decode step 0 is the first row of the first decode call.
    let panicking = MockBackend::with_transcripts([])
        .with_batch_limit(4)
        .with_step_hook(|idx| {
            if idx == 0 {
                panic!("injected backend panic");
            }
        });
    let (c, live) = coordinator(panicking, batched(4));
    let a = start(&c);
    a.send(&audio(0, 1_600)).unwrap();
    a.send(&commit(1)).unwrap();
    match until_terminal(&a).last() {
        Some(ServerEvent::Error(e)) => assert_eq!(e.code, ErrorCode::Internal),
        other => panic!("expected internal error, got {other:?}"),
    }
    drop(a);
    wait_for(&c, "released slot", |s| s.open_streams == 0);

    let b = start(&c);
    b.send(&audio(0, 2_400)).unwrap();
    b.send(&commit(1)).unwrap();
    assert_eq!(
        final_of(&until_terminal(&b)),
        (2_400, reference(&[], 2_400))
    );
    drop(b);
    assert_clean(&c, &live);
}

/// Two lanes, so a released permit is immediately admissible elsewhere.
fn two_lanes() -> CoordinatorConfig {
    CoordinatorConfig {
        workers: 2,
        draft_cadence_samples: 160,
        ..batched(4)
    }
}

fn draft_transcripts() -> Vec<(usize, Vec<TokenId>)> {
    vec![(160, vec![101, 102, 103, 104, 105, 106, MOCK_EOS_TOKEN])]
}

/// Drain the events already queued for `s` without waiting.
fn queued_events(s: &StreamSession<Tracked>) -> Vec<ServerEvent> {
    std::iter::from_fn(|| s.try_recv_event()).collect()
}

/// A worker panics while `s` owns an admitted draft and has a commit queued
/// behind it. `panic_gate` parks the worker just before the panic. The probe
/// parks the worker again when it drops the session during unwinding, which
/// is before the row's permit is released: by then the stream must already be
/// failed and its queued commit removed, so the second lane cannot admit it.
fn panic_with_queued_commit(c: &Coord, probe: &Probe, mock: &MockBackend, panic_gate: &Gate) {
    let s = start(c);
    s.send(&audio(0, 160)).unwrap();
    panic_gate.wait_entered();
    s.send(&commit(1)).unwrap();
    let st = c.stats();
    assert_eq!((st.pending_commits, st.active_drafts), (1, 1));
    let unwind_gate = Probe::arm(&probe.unwind_drop);
    panic_gate.release();

    unwind_gate.wait_entered();
    let st = c.stats();
    assert_eq!(
        (st.pending_commits, st.active_commits),
        (0, 0),
        "queued commit survived the panic"
    );
    assert_eq!(st.active_drafts, 1, "permit released before the failure");
    match queued_events(&s).last() {
        Some(ServerEvent::Error(e)) => assert_eq!(e.code, ErrorCode::Internal),
        other => panic!("stream not failed before permit release: {other:?}"),
    }
    let calls = |m: &devl_core::mock::MockMetrics| {
        (
            m.encode_calls.load(Ordering::SeqCst),
            m.verify_calls.load(Ordering::SeqCst),
            m.decode_step_calls.load(Ordering::SeqCst),
        )
    };
    let before = calls(mock.metrics());
    unwind_gate.release();

    wait_for(c, "released slot", |st| {
        st.open_streams == 0 && st.active_drafts == 0
    });
    assert!(s.try_recv_event().is_none(), "event after the failure");
    assert_eq!(calls(mock.metrics()), before, "model call after the panic");
    drop(s);

    // Both lanes still serve new streams.
    let b = start(c);
    b.send(&audio(0, 2_400)).unwrap();
    b.send(&commit(1)).unwrap();
    assert_eq!(
        final_of(&until_terminal(&b)),
        (2_400, reference(&[], 2_400))
    );
}

#[test]
fn panic_in_a_model_call_fails_the_stream_before_its_permit_is_released() {
    let (parker, panic_gate) = parker();
    let parker = Mutex::new(Some(parker));
    let mock = MockBackend::with_transcripts(draft_transcripts())
        .with_batch_limit(4)
        .with_step_hook(move |_| {
            let p = parker.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(p) = p {
                p.park();
                panic!("injected backend panic");
            }
        });
    let (c, live, probe) = probed(mock.clone(), text, two_lanes());
    panic_with_queued_commit(&c, &probe, &mock, &panic_gate);
    assert_clean(&c, &live);
}

#[test]
fn panic_while_encoding_at_admission_fails_the_stream_before_its_permit_is_released() {
    let mock = MockBackend::with_transcripts(draft_transcripts()).with_batch_limit(4);
    let (c, live, probe) = probed(mock.clone(), text, two_lanes());
    let panic_gate = Probe::arm(&probe.encode_panic);
    panic_with_queued_commit(&c, &probe, &mock, &panic_gate);
    assert_clean(&c, &live);
}

#[test]
fn commit_accepted_during_retirement_stops_the_next_dispatch() {
    let transcripts = vec![
        (100, vec![7, 8, MOCK_EOS_TOKEN]),
        (160, vec![101, 102, 103, 104, 105, 106, MOCK_EOS_TOKEN]),
    ];
    // Records every detokenized sequence. The first call (the first retired
    // draft's partial) parks.
    let (parker, detok_gate) = parker();
    let parker = Mutex::new(Some(parker));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let detokenizer = {
        let seen = Arc::clone(&seen);
        move |tokens: &[TokenId]| {
            seen.lock().unwrap().push(tokens.to_vec());
            let p = parker.lock().unwrap().take();
            if let Some(p) = p {
                p.park();
            }
            text(tokens)
        }
    };
    let mock = MockBackend::with_transcripts(transcripts.clone()).with_batch_limit(4);
    let (c, live, _) = probed(
        mock.clone(),
        detokenizer,
        CoordinatorConfig {
            draft_cadence_samples: 100,
            scheduler: SchedulerConfig {
                max_concurrent_drafts: 2,
            },
            batching: BatchingConfig {
                max_batch_size: 4,
                draft_wait: WAIT,
            },
            ..batched(4)
        },
    );
    let a = start(&c);
    let b = start(&c);
    a.send(&audio(0, 100)).unwrap();
    b.send(&audio(0, 160)).unwrap();
    // One verify and two decode calls later `a` reaches EOS and retires at the
    // boundary, while `b` has three tokens and remains decodable.
    detok_gate.wait_entered();
    let decoded = mock.metrics().decode_step_calls.load(Ordering::SeqCst);
    assert_eq!(decoded, 4);
    b.send(&commit(1)).unwrap();
    detok_gate.release();

    assert_eq!(
        final_of(&until_terminal(&b)),
        (160, reference(&transcripts, 160))
    );
    // `b` retired at the same boundary without another decode call: the
    // commit was accepted before dispatch. Its preempted draft is detokenized
    // but not published, since the stream is committing.
    assert_eq!(
        seen.lock().unwrap()[..2],
        [vec![7, 8, MOCK_EOS_TOKEN], vec![101, 102, 103]]
    );
    let mut events = vec![next(&a)];
    while !matches!(events.last(), Some(ServerEvent::Partial { .. })) {
        events.push(next(&a));
    }
    assert_eq!(partials(&events), [(100, "7 8 0".into())]);
    drop((a, b));
    wait_for(&c, "released slots", |s| s.open_streams == 0);
    assert_clean(&c, &live);
}

#[test]
fn http_and_websocket_streams_batch_on_one_coordinator_with_scalar_parity() {
    use client::{Replay, Transport};

    let samples: Vec<Vec<i16>> = [4_000, 6_400, 9_600, 12_800, 16_000, 20_000]
        .iter()
        .map(|&n| vec![SAMPLE_VALUE; n])
        .collect();
    let mut by_config = Vec::new();
    for max_batch_size in [1, 4] {
        let (mock, gate) = gated(vec![], 4, 1);
        let config = CoordinatorConfig {
            draft_cadence_samples: 4_000,
            ..batched(max_batch_size)
        };
        let (c, live) = coordinator(mock.clone(), config);
        let c = Arc::new(c);
        let http = HttpServer::bind("127.0.0.1:0", Arc::clone(&c), HttpConfig::default()).unwrap();
        let ws = WsServer::bind("127.0.0.1:0", Arc::clone(&c), WsConfig::default()).unwrap();
        let http_addr = http.local_addr().to_string();
        let ws_addr = ws.local_addr().to_string();

        // Park the worker so every transport stream commits before dispatch.
        let blocker = start(&c);
        blocker.send(&audio(0, BLOCKER)).unwrap();
        blocker.send(&commit(1)).unwrap();
        gate.wait_entered();

        let clients: Vec<_> = samples
            .iter()
            .enumerate()
            .map(|(i, pcm)| {
                let t = if i % 2 == 0 {
                    Transport::Http
                } else {
                    Transport::Ws
                };
                let addr = match t {
                    Transport::Http => http_addr.clone(),
                    Transport::Ws => ws_addr.clone(),
                };
                let pcm = pcm.clone();
                thread::spawn(move || {
                    let replay = Replay {
                        frame_samples: 2_000,
                        ..Replay::default()
                    };
                    client::run(t, &addr, &pcm, &replay).unwrap()
                })
            })
            .collect();
        wait_for(&c, "transport commits", |s| {
            s.pending_commits == samples.len()
        });
        gate.release();
        let finals: Vec<String> = clients
            .into_iter()
            .zip(&samples)
            .map(|(h, pcm)| {
                let outcome = h.join().unwrap();
                assert_eq!(outcome.terminal_count(), 1, "{:?}", outcome.events);
                let fin = outcome.terminal().unwrap();
                assert_eq!(fin["type"], "final", "{fin}");
                assert_eq!(fin["audio_samples"], pcm.len(), "{fin}");
                let mut last = None;
                for p in outcome.partials() {
                    let rev = p["revision"].as_u64().unwrap();
                    assert!(last.is_none_or(|l| rev > l), "{p}");
                    last = Some(rev);
                }
                fin["text"].as_str().unwrap().to_owned()
            })
            .collect();
        let expected: Vec<_> = samples
            .iter()
            .map(|pcm| reference(&[], pcm.len()))
            .collect();
        assert_eq!(finals, expected, "size {max_batch_size}");
        let (verify, _, max_rows) = batch_calls(&mock);
        if max_batch_size == 1 {
            assert_eq!((verify, max_rows), (0, 0));
        } else {
            assert!(verify >= 1 && max_rows >= 2, "no batched call");
        }
        until_terminal(&blocker);
        drop(blocker);
        http.shutdown();
        ws.shutdown();
        assert_clean(&c, &live);
        by_config.push(finals);
    }
    assert_eq!(by_config[0], by_config[1]);
}

#[test]
fn invalid_batching_configurations_still_construct_scalar_coordinators() {
    for max_batch_size in [0, 1] {
        let (c, live) = coordinator(MockBackend::new(), batched(max_batch_size));
        let s = start(&c);
        s.send(&audio(0, 320)).unwrap();
        s.send(&commit(1)).unwrap();
        assert_eq!(final_of(&until_terminal(&s)).0, 320);
        drop(s);
        assert_clean(&c, &live);
    }
}
