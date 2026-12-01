//! Session coordinator: per-stream `DevlSession` ownership and bounded
//! inference dispatch through `PriorityScheduler`.
//!
//! The coordinator is glue. Verification, rollback, draft orchestration, and
//! commit-over-draft ordering stay in `devl-core`: drafts run through
//! `DevlSession::run_draft_cancellable` with the scheduler's
//! `should_preempt_draft` predicate, finals run through `DevlSession::commit`,
//! and job selection is `PriorityScheduler::next_job`.
//!
//! # Model
//!
//! * [`Coordinator`] owns a fixed pool of worker threads and one scheduler.
//! * [`Coordinator::open_stream`] returns a [`StreamSession`]. The handle owns
//!   the connection side of one stream: it feeds [`ClientMessage`]s in with
//!   [`StreamSession::send`] and reads [`ServerEvent`]s with
//!   [`StreamSession::try_recv_event`]. Dropping the handle is a disconnect.
//! * Each stream owns its own `DevlSession` and validating
//!   [`StreamContract`]; no audio, draft, or result is shared across streams.
//!
//! # Draft cadence
//!
//! A checkpoint draft is submitted each time [`CoordinatorConfig::draft_cadence_samples`]
//! new samples have been accepted (default 32 000 samples, 2 s at 16 kHz).
//! Encoding and verification run before the first preemption check, so a
//! coarser cadence bounds how much non-preemptible work a draft adds; see
//! `docs/ARCHITECTURE.md`, Section 6.10 D6.
//!
//! # Endpointing
//!
//! [`Coordinator::with_endpointing`] installs a per-stream
//! [`crate::endpoint::EndpointPolicy`] that can request checkpoint drafts and
//! end the turn. Automatic and manual commit share one contract transition and
//! one submission path. See [`crate::endpoint`].
//!
//! # Bounded buffering
//!
//! * Inbound audio waits in a per-stream pending buffer only while a worker
//!   holds the session. Credit is released (`Credit`) when the buffer is
//!   drained into the session, so pending audio never exceeds the credit the
//!   server granted, and a client that overruns credit gets
//!   `backpressure_violation`.
//! * Outbound events use a bounded queue that coalesces partials and credit.
//! * The scheduler coalesces drafts per stream, so queued jobs are at most one
//!   draft and one commit per stream, and streams are capped by
//!   [`CoordinatorConfig::max_streams`].
//!
//! # Teardown
//!
//! Cancel, close, disconnect, final, error, and shutdown all end a stream the
//! same way: the pending buffer is cleared, the stream's queued scheduler jobs
//! are removed with `PriorityScheduler::cancel_stream`, the `DevlSession` is
//! dropped (by the worker if one is mid-job), and only then does the stream
//! leave the registry and its slot become reusable. A stream whose job is
//! still holding its session keeps its slot until the worker retires it, so
//! live sessions and queued work stay bounded during open/cancel churn. Scheduler permits are RAII
//! and are released when each job finishes, including on panic. Scheduler
//! per-stream metadata is dropped when the stream's last draft stops, so it
//! does not grow with the number of completed streams. Pending `Partial`
//! events are discarded when a terminal event is queued.
//!
//! # Batching
//!
//! [`CoordinatorConfig::batching`] is disabled by default, and a maximum batch
//! size of zero or one keeps the scalar path above unchanged. A larger size
//! replaces `PriorityScheduler` with the core `BatchScheduler` and runs each
//! admitted pass with the core stage API (`DevlSession::begin_draft_pass`,
//! `run_pass_step`), one model call per dispatch. See [`BatchingConfig`].
//!
//! # Observation
//!
//! [`CoordinatorHooks::observer`] installs an optional
//! [`crate::observer::CoordinatorObserver`] that receives per-stream lifecycle
//! and per-job timing events for both execution paths. None is installed by
//! default. See [`crate::observer`].
//!
//! # Limits
//!
//! `DevlSession::commit` has no preemption hook. A commit already running when
//! a stream is cancelled or the coordinator shuts down runs to completion and
//! its result is discarded, and its stream keeps an admission slot until it
//! returns.

mod batch;

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use devl_core::{
    BatchScheduler, BatchSchedulerConfig, BatchSubmitError, DevlBackend, DevlSession, JobPriority,
    PriorityScheduler, SchedulerConfig, SessionConfig, StreamId, TokenId,
};
use thiserror::Error;

use crate::endpoint::{EndpointDecision, EndpointPolicy, EndpointPolicyFactory};
use crate::error::{ErrorCode, StreamError};
use crate::events::EventQueue;
use crate::limits::StreamLimits;
use crate::message::{ClientMessage, PROTOCOL_VERSION, ServerEvent};
use crate::observer::{
    CoordinatorObserver, EndReason, JobClock, JobKind, JobOutcome, JobRef, StreamObserver,
};
use crate::state::{Accepted, StreamContract, StreamPhase};

/// Converts verified token ids to transcript text. Supplied by the backend side.
pub type Detokenizer = Arc<dyn Fn(&[TokenId]) -> String + Send + Sync>;

/// Configuration for [`Coordinator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoordinatorConfig {
    /// Inference worker threads. Must be at least 1.
    pub workers: usize,
    /// Scheduler configuration (bounded concurrent drafts).
    pub scheduler: SchedulerConfig,
    /// Per-stream `DevlSession` configuration.
    pub session: SessionConfig,
    /// Per-stream limits advertised in `Started` and enforced by the contract.
    pub limits: StreamLimits,
    /// Accepted samples between checkpoint drafts. Must be at least 1.
    pub draft_cadence_samples: u64,
    /// Maximum simultaneously open streams. Must be at least 1.
    pub max_streams: usize,
    /// Opt-in batched execution. Disabled by default.
    pub batching: BatchingConfig,
}

/// Opt-in batched execution for [`Coordinator`].
///
/// With `max_batch_size` of zero or one (the default) workers run scalar passes
/// through `PriorityScheduler`, unchanged. A larger value admits passes through
/// the core `BatchScheduler` and dispatches each verification or decode
/// operation for up to `max_batch_size` streams in one backend call when the
/// backend's batch hooks accept the rows; other rows use the scalar method.
///
/// * Each worker is one execution lane. It holds at most `max_batch_size`
///   admitted passes, so admitted passes are bounded by
///   `workers * max_batch_size` and admitted drafts additionally by
///   `scheduler.max_concurrent_drafts`. Queued jobs are bounded by
///   `2 * max_streams` (one commit and one coalesced draft per stream).
/// * Commits are admitted ahead of drafts in FIFO order and never wait for
///   collection. An accepted commit asks every admitted draft to yield; a draft
///   finishes its in-flight model call, then retires at that boundary, saving its
///   verified prefix when verification completed.
/// * Drafts collect for at most `draft_wait` from the oldest ready draft.
/// * The `Partial` and `Final` wire events, credit, limits, and teardown rules
///   are unchanged. Batched rows can round differently from scalar rows near
///   logit ties; see `docs/ARCHITECTURE.md` Section 7.6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BatchingConfig {
    /// Maximum rows per backend call. Zero or one disables batching.
    pub max_batch_size: usize,
    /// Maximum draft collection delay. Zero dispatches ready drafts at once.
    pub draft_wait: Duration,
}

impl BatchingConfig {
    /// Whether batched execution is enabled (`max_batch_size > 1`).
    pub fn enabled(&self) -> bool {
        self.max_batch_size > 1
    }
}

impl Default for CoordinatorConfig {
    fn default() -> Self {
        Self {
            workers: 2,
            scheduler: SchedulerConfig::default(),
            session: SessionConfig::default(),
            limits: StreamLimits::default(),
            draft_cadence_samples: 32_000,
            max_streams: 64,
            batching: BatchingConfig::default(),
        }
    }
}

/// Optional per-coordinator hooks for [`Coordinator::with_hooks`].
///
/// `CoordinatorHooks::default()` installs nothing and is equivalent to
/// [`Coordinator::new`].
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct CoordinatorHooks {
    /// Per-stream endpointing policy factory. See [`crate::endpoint`].
    pub endpointing: Option<EndpointPolicyFactory>,
    /// Lifecycle and timing observer. See [`crate::observer`].
    pub observer: Option<Arc<dyn CoordinatorObserver>>,
}

impl CoordinatorHooks {
    /// No hooks.
    pub fn new() -> Self {
        Self::default()
    }

    /// Install a per-stream endpointing policy factory.
    pub fn endpointing(mut self, factory: EndpointPolicyFactory) -> Self {
        self.endpointing = Some(factory);
        self
    }

    /// Install a lifecycle and timing observer.
    pub fn observer(mut self, observer: Arc<dyn CoordinatorObserver>) -> Self {
        self.observer = Some(observer);
        self
    }
}

impl std::fmt::Debug for CoordinatorHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoordinatorHooks")
            .field("endpointing", &self.endpointing.is_some())
            .field("observer", &self.observer.is_some())
            .finish()
    }
}

/// Errors from [`Coordinator`] construction and admission.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoordinatorError {
    /// Configuration is inconsistent.
    #[error("invalid coordinator configuration: {0}")]
    InvalidConfig(String),
    /// The coordinator is shutting down or has shut down.
    #[error("coordinator is shut down")]
    ShutDown,
    /// The open-stream cap was reached.
    #[error("stream limit of {max} reached")]
    TooManyStreams {
        /// Configured cap.
        max: usize,
    },
}

/// Point-in-time counters, mainly for tests and operator metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoordinatorStats {
    /// Streams currently registered (open and not yet torn down).
    pub open_streams: usize,
    /// Queued commit jobs.
    pub pending_commits: usize,
    /// Queued draft jobs.
    pub pending_drafts: usize,
    /// Executing commit jobs (held scheduler permits).
    pub active_commits: usize,
    /// Executing draft jobs (held scheduler permits).
    pub active_drafts: usize,
    /// Distinct streams with executing drafts. Bounded by the
    /// concurrent draft limit, independent of completed streams.
    /// With batching, the admitted drafts.
    pub tracked_streams: usize,
}

/// The job queue: scalar `PriorityScheduler` or opt-in `BatchScheduler`.
enum Jobs<T> {
    Scalar(PriorityScheduler<T>),
    Batch(BatchScheduler<T>),
}

/// The shared batch compatibility key. Every stream uses clones of one backend.
const BATCH_KEY: Option<u64> = Some(0);

impl<T: Send + 'static> Jobs<T> {
    fn new(config: &CoordinatorConfig) -> Self {
        let batching = config.batching;
        if !batching.enabled() {
            return Self::Scalar(PriorityScheduler::new(config.scheduler));
        }
        let nz = |n: usize| NonZeroUsize::new(n.max(1)).expect("nonzero");
        Self::Batch(BatchScheduler::new(BatchSchedulerConfig {
            max_batch_size: nz(batching.max_batch_size),
            max_active: nz(config.workers.saturating_mul(batching.max_batch_size)),
            max_active_drafts: config.scheduler.max_concurrent_drafts,
            max_queued: nz(config.max_streams.saturating_mul(2)),
            draft_wait: batching.draft_wait,
        }))
    }

    /// Queue a draft. Drafts are advisory, so a rejected draft is dropped.
    fn submit_draft(&self, id: StreamId, payload: T) {
        match self {
            Self::Scalar(s) => {
                s.submit_draft(id, payload);
            }
            Self::Batch(s) => drop(s.submit(id, JobPriority::Draft, BATCH_KEY, payload)),
        }
    }

    /// Queue a commit. `Err` carries the reason it was rejected.
    fn submit_commit(&self, id: StreamId, payload: T) -> Result<(), &'static str> {
        match self {
            Self::Scalar(s) => {
                s.submit_commit(id, payload);
                Ok(())
            }
            Self::Batch(s) => match s.submit(id, JobPriority::Commit, BATCH_KEY, payload) {
                Ok(_) => Ok(()),
                Err(BatchSubmitError::Full(_)) => Err("commit queue full"),
                Err(BatchSubmitError::Shutdown(_)) => Err("server shutting down"),
            },
        }
    }

    fn cancel_stream(&self, id: StreamId) -> Vec<T> {
        match self {
            Self::Scalar(s) => s.cancel_stream(id),
            Self::Batch(s) => s.cancel_stream(id),
        }
    }

    fn shutdown(&self) {
        match self {
            Self::Scalar(s) => s.shutdown(),
            Self::Batch(s) => drop(s.shutdown()),
        }
    }
}

fn plock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn internal(msg: impl Into<String>) -> StreamError {
    StreamError::new(ErrorCode::Internal, msg)
}

trait StreamControl: Send + Sync {
    /// Fail the stream with `internal` for shutdown (unless already terminal),
    /// release its resources, and deliver its observer events.
    fn shut_down(&self);
}

/// A queued scheduler job: the stream and, when observed, its submission time.
struct Queued<B: DevlBackend + Clone + Send + Sync + 'static>
where
    B::AudioEncoding: Send,
{
    stream: Arc<StreamShared<B>>,
    submitted: Option<Instant>,
}

struct Registry {
    streams: HashMap<StreamId, Weak<dyn StreamControl>>,
    shutting_down: bool,
}

struct Shared<B: DevlBackend + Clone + Send + Sync + 'static>
where
    B::AudioEncoding: Send,
{
    config: CoordinatorConfig,
    backend: B,
    detokenizer: Detokenizer,
    scheduler: Jobs<Queued<B>>,
    registry: Mutex<Registry>,
    endpointing: Option<EndpointPolicyFactory>,
    observer: Option<Arc<dyn CoordinatorObserver>>,
    next_stream_id: AtomicU64,
}

/// Owns worker threads, the scheduler, and the registry of open streams.
pub struct Coordinator<B: DevlBackend + Clone + Send + Sync + 'static>
where
    B::AudioEncoding: Send,
{
    shared: Arc<Shared<B>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl<B: DevlBackend + Clone + Send + Sync + 'static> Coordinator<B>
where
    B::AudioEncoding: Send,
{
    /// Start the worker pool. Each stream receives a clone of `backend`.
    pub fn new(
        backend: B,
        detokenizer: impl Fn(&[TokenId]) -> String + Send + Sync + 'static,
        config: CoordinatorConfig,
    ) -> Result<Self, CoordinatorError> {
        Self::with_hooks(backend, detokenizer, config, CoordinatorHooks::default())
    }

    /// Like [`Coordinator::new`], with a server-side endpointing policy per
    /// stream. See [`crate::endpoint`] for semantics.
    pub fn with_endpointing(
        backend: B,
        detokenizer: impl Fn(&[TokenId]) -> String + Send + Sync + 'static,
        config: CoordinatorConfig,
        endpointing: EndpointPolicyFactory,
    ) -> Result<Self, CoordinatorError> {
        Self::with_hooks(
            backend,
            detokenizer,
            config,
            CoordinatorHooks::new().endpointing(endpointing),
        )
    }

    /// Like [`Coordinator::new`], with optional endpointing and observer
    /// hooks. Default hooks behave exactly like [`Coordinator::new`].
    pub fn with_hooks(
        backend: B,
        detokenizer: impl Fn(&[TokenId]) -> String + Send + Sync + 'static,
        config: CoordinatorConfig,
        hooks: CoordinatorHooks,
    ) -> Result<Self, CoordinatorError> {
        let CoordinatorHooks {
            endpointing,
            observer,
        } = hooks;
        if config.workers == 0 {
            return Err(CoordinatorError::InvalidConfig(
                "workers must be at least 1".into(),
            ));
        }
        if config.max_streams == 0 {
            return Err(CoordinatorError::InvalidConfig(
                "max_streams must be at least 1".into(),
            ));
        }
        if config.draft_cadence_samples == 0 {
            return Err(CoordinatorError::InvalidConfig(
                "draft_cadence_samples must be at least 1".into(),
            ));
        }
        config
            .limits
            .validate()
            .map_err(|e| CoordinatorError::InvalidConfig(e.message))?;
        config
            .session
            .validate::<B::Error>()
            .map_err(|e| CoordinatorError::InvalidConfig(e.to_string()))?;

        let shared = Arc::new(Shared {
            config,
            backend,
            detokenizer: Arc::new(detokenizer),
            scheduler: Jobs::new(&config),
            registry: Mutex::new(Registry {
                streams: HashMap::new(),
                shutting_down: false,
            }),
            endpointing,
            observer,
            next_stream_id: AtomicU64::new(1),
        });

        let workers = (0..config.workers)
            .map(|_| {
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || match &shared.scheduler {
                    Jobs::Scalar(scheduler) => worker_loop(scheduler),
                    Jobs::Batch(scheduler) => batch::worker_loop(&shared, scheduler),
                })
            })
            .collect();

        Ok(Self {
            shared,
            workers: Mutex::new(workers),
        })
    }

    /// Open a stream and return its connection-side handle.
    pub fn open_stream(&self) -> Result<StreamSession<B>, CoordinatorError> {
        let shared = &self.shared;
        let mut registry = plock(&shared.registry);
        if registry.shutting_down {
            return Err(CoordinatorError::ShutDown);
        }
        if registry.streams.len() >= shared.config.max_streams {
            return Err(CoordinatorError::TooManyStreams {
                max: shared.config.max_streams,
            });
        }
        let id = StreamId(shared.next_stream_id.fetch_add(1, Ordering::Relaxed));
        let contract = StreamContract::new(id, shared.config.limits)
            .map_err(|e| CoordinatorError::InvalidConfig(e.message))?;
        let session = DevlSession::new(shared.backend.clone(), shared.config.session)
            .map_err(|e| CoordinatorError::InvalidConfig(e.to_string()))?;
        let stream = Arc::new(StreamShared {
            id,
            ctx: Arc::clone(shared),
            closed: AtomicBool::new(false),
            state: Mutex::new(StreamState {
                contract,
                pending: Vec::new(),
                samples_since_draft: 0,
                committing: false,
                done: false,
                next_revision: 0,
                last_partial_samples: 0,
                last_partial_text: None,
                policy: shared.endpointing.as_ref().map(|f| f(id)),
            }),
            session: Mutex::new(Slot::Ready(session)),
            events: EventQueue::new(),
            observer: shared
                .observer
                .as_ref()
                .map(|o| StreamObserver::open(Arc::clone(o), id)),
        });
        let weak = Arc::downgrade(&stream) as Weak<dyn StreamControl>;
        registry.streams.insert(id, weak);
        drop(registry);
        stream.flush_observer();
        Ok(StreamSession { stream })
    }

    /// Per-stream limits enforced (and advertised in `Started`) for every stream.
    pub fn limits(&self) -> StreamLimits {
        self.shared.config.limits
    }

    /// Current counters.
    pub fn stats(&self) -> CoordinatorStats {
        let s = &self.shared;
        let open_streams = plock(&s.registry).streams.len();
        match &s.scheduler {
            Jobs::Scalar(j) => CoordinatorStats {
                open_streams,
                pending_commits: j.pending_commits(),
                pending_drafts: j.pending_drafts(),
                active_commits: j.active_commits(),
                active_drafts: j.active_drafts(),
                tracked_streams: j.tracked_streams(),
            },
            Jobs::Batch(j) => CoordinatorStats {
                open_streams,
                pending_commits: j.queued_commits(),
                pending_drafts: j.queued_drafts(),
                active_commits: j.active_commits(),
                active_drafts: j.active_drafts(),
                tracked_streams: j.active_drafts(),
            },
        }
    }

    /// Stop admitting streams, fail every open stream with `internal`
    /// ("server shutting down"), release all sessions, and join the workers.
    ///
    /// Running drafts yield at their next step boundary. A running commit
    /// finishes its in-flight call (scalar: the whole commit) and its result is
    /// discarded. Idempotent; also run on drop.
    pub fn shutdown(&self) {
        let open: Vec<Arc<dyn StreamControl>> = {
            let mut registry = plock(&self.shared.registry);
            registry.shutting_down = true;
            registry
                .streams
                .values()
                .filter_map(Weak::upgrade)
                .collect()
        };
        for stream in open {
            stream.shut_down();
        }
        self.shared.scheduler.shutdown();
        let handles = std::mem::take(&mut *plock(&self.workers));
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl<B: DevlBackend + Clone + Send + Sync + 'static> Drop for Coordinator<B>
where
    B::AudioEncoding: Send,
{
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop<B: DevlBackend + Clone + Send + Sync + 'static>(
    scheduler: &PriorityScheduler<Queued<B>>,
) where
    B::AudioEncoding: Send,
{
    while let Some(job) = scheduler.next_job() {
        let priority = job.priority();
        let seq = job.seq();
        // `_permit` is released at the end of this iteration on every path.
        let (Queued { stream, submitted }, _permit) = job.into_parts();
        let ran = catch_unwind(AssertUnwindSafe(|| match priority {
            JobPriority::Commit => stream.run_commit(seq, submitted),
            JobPriority::Draft => stream.run_draft(seq, submitted, scheduler),
        }));
        if ran.is_err() {
            stream.fail(internal("inference worker panicked"));
        }
        stream.release_session(true);
        stream.flush_observer();
    }
}

/// Records `JobFinished` for a started job. Dropped without
/// [`JobGuard::finish`] (unwinding, or an early return) it records
/// [`JobOutcome::Panicked`] or [`JobOutcome::Cancelled`]. Declared after the
/// session guard or loan so it records before the session can be released.
struct JobGuard<'a> {
    observer: Option<&'a StreamObserver>,
    clock: Option<JobClock>,
}

impl<'a> JobGuard<'a> {
    /// Record `JobStarted`. A no-op without an observer.
    fn start(
        observer: Option<&'a StreamObserver>,
        job: JobRef,
        submitted: Option<Instant>,
        batch_jobs: usize,
    ) -> Self {
        let clock = observer.map(|o| o.job_started(job, submitted, batch_jobs));
        Self { observer, clock }
    }

    fn finish(&mut self, outcome: JobOutcome) {
        if let (Some(observer), Some(clock)) = (self.observer, self.clock.take()) {
            observer.job_finished(clock, outcome);
        }
    }
}

impl Drop for JobGuard<'_> {
    fn drop(&mut self) {
        let outcome = if std::thread::panicking() {
            JobOutcome::Panicked
        } else {
            JobOutcome::Cancelled
        };
        self.finish(outcome);
    }
}

fn job_kind(priority: JobPriority) -> JobKind {
    match priority {
        JobPriority::Draft => JobKind::Draft,
        JobPriority::Commit => JobKind::Commit,
    }
}

struct StreamState {
    contract: StreamContract,
    /// Audio accepted but not yet in the session. Bounded by granted credit.
    pending: Vec<f32>,
    samples_since_draft: u64,
    committing: bool,
    /// Stream ended; nothing further is emitted or scheduled.
    done: bool,
    next_revision: u64,
    last_partial_samples: u64,
    last_partial_text: Option<String>,
    /// Per-stream endpointing hook; `None` leaves commits to the client.
    policy: Option<Box<dyn EndpointPolicy>>,
}

/// Ownership of a stream's `DevlSession`.
enum Slot<S> {
    /// Held in the stream. Scalar workers lock it for a whole pass.
    Ready(S),
    /// Moved to a batch worker for a pass. The worker returns or releases it.
    Loaned,
    /// Dropped. The stream has left (or is leaving) the registry.
    Released,
}

/// Lock order: `state` and `session` are never held together by the
/// connection side. Workers take `session` then `state` briefly.
struct StreamShared<B: DevlBackend + Clone + Send + Sync + 'static>
where
    B::AudioEncoding: Send,
{
    id: StreamId,
    ctx: Arc<Shared<B>>,
    /// Lock-free mirror of `state.done`, polled by the preemption predicate.
    closed: AtomicBool,
    state: Mutex<StreamState>,
    session: Mutex<Slot<DevlSession<B>>>,
    events: EventQueue,
    /// Per-stream observer outbox; `None` without an observer.
    observer: Option<StreamObserver>,
}

impl<B: DevlBackend + Clone + Send + Sync + 'static> StreamControl for StreamShared<B>
where
    B::AudioEncoding: Send,
{
    fn shut_down(&self) {
        {
            let mut st = plock(&self.state);
            self.fail_locked_as(
                &mut st,
                internal("server shutting down"),
                EndReason::Shutdown,
            );
        }
        self.release_session(false);
        self.flush_observer();
    }
}

impl<B: DevlBackend + Clone + Send + Sync + 'static> StreamShared<B>
where
    B::AudioEncoding: Send,
{
    fn handle(self: &Arc<Self>, msg: &ClientMessage) -> Result<(), StreamError> {
        let mut st = plock(&self.state);
        let accepted = match st.contract.receive(msg) {
            Ok(a) => a,
            Err(e) => {
                self.fail_locked(&mut st, e.clone());
                drop(st);
                self.release_session(false);
                return Err(e);
            }
        };
        match accepted {
            Accepted::Started { .. } => {
                let ev = ServerEvent::Started {
                    version: PROTOCOL_VERSION,
                    limits: st.contract.limits(),
                };
                self.emit_locked(&mut st, ev);
            }
            Accepted::Audio { samples, .. } => {
                let n = samples.len() as u64;
                st.pending.extend_from_slice(&samples);
                st.samples_since_draft += n;
                let total = st.contract.samples_received();
                let decision = match st.policy.as_mut() {
                    None => EndpointDecision::Continue,
                    Some(policy) => {
                        match catch_unwind(AssertUnwindSafe(|| policy.on_audio(&samples, total))) {
                            Ok(d) => d,
                            Err(_) => {
                                let e = internal("endpoint policy panicked");
                                self.fail_locked(&mut st, e.clone());
                                drop(st);
                                self.release_session(false);
                                return Err(e);
                            }
                        }
                    }
                };
                // The contract arbitrates: an automatic end of turn commits only
                // from `Streaming`, the same transition a client `Commit` makes.
                if decision == EndpointDecision::EndTurn && st.contract.begin_auto_commit() {
                    self.start_commit_locked(&mut st, true);
                } else if (st.samples_since_draft >= self.ctx.config.draft_cadence_samples
                    || decision == EndpointDecision::Checkpoint)
                    && !st.committing
                    && !st.done
                {
                    st.samples_since_draft = 0;
                    self.ctx.scheduler.submit_draft(self.id, self.queued());
                }
                drop(st);
                self.pump(false);
            }
            Accepted::Commit => {
                self.start_commit_locked(&mut st, false);
                if st.done {
                    drop(st);
                    self.release_session(false);
                }
            }
            Accepted::Cancel => {
                self.emit_locked(&mut st, ServerEvent::Cancelled);
                self.finish_locked(&mut st, EndReason::Cancelled);
                drop(st);
                self.release_session(false);
            }
            Accepted::Close => {
                self.finish_locked(&mut st, EndReason::Closed);
                drop(st);
                self.release_session(false);
            }
            Accepted::Ignored => {}
        }
        Ok(())
    }

    /// Submit the final. Shared by manual and automatic commit; the contract
    /// has already made the phase transition, so this runs once per stream.
    fn start_commit_locked(self: &Arc<Self>, st: &mut StreamState, automatic: bool) {
        if !st.done {
            st.committing = true;
            if let Some(o) = &self.observer {
                o.commit_accepted(automatic);
            }
            if let Err(reason) = self.ctx.scheduler.submit_commit(self.id, self.queued()) {
                self.fail_locked(st, internal(reason));
            }
        }
    }

    /// Validate `event` against the contract, then queue it. A rejected event
    /// is a coordinator bug and fails the stream.
    fn emit_locked(&self, st: &mut StreamState, event: ServerEvent) -> bool {
        match st.contract.emit(&event) {
            Ok(()) => {
                self.events.push(event);
                true
            }
            Err(e) => {
                self.fail_locked(st, internal(format!("invalid server event: {}", e.message)));
                false
            }
        }
    }

    /// A scheduler payload for this stream, stamped when observed.
    fn queued(self: &Arc<Self>) -> Queued<B> {
        Queued {
            stream: Arc::clone(self),
            submitted: self.observer.as_ref().map(|_| Instant::now()),
        }
    }

    /// Deliver queued observer events. Call with no lock held.
    fn flush_observer(&self) {
        if let Some(o) = &self.observer {
            o.flush();
        }
    }

    fn fail_locked(&self, st: &mut StreamState, err: StreamError) {
        let reason = EndReason::Failed(err.code);
        self.fail_locked_as(st, err, reason);
    }

    fn fail_locked_as(&self, st: &mut StreamState, err: StreamError, reason: EndReason) {
        if !st.done && st.contract.emit(&ServerEvent::Error(err.clone())).is_ok() {
            self.events.push(ServerEvent::Error(err));
        }
        self.finish_locked(st, reason);
    }

    /// Mark the stream terminal. `reason` is reported only for the first call.
    fn finish_locked(&self, st: &mut StreamState, reason: EndReason) {
        if !st.done
            && let Some(o) = &self.observer
        {
            o.ended(reason);
        }
        st.done = true;
        st.policy = None;
        st.pending = Vec::new();
        self.closed.store(true, Ordering::Release);
    }

    fn fail(&self, err: StreamError) {
        let mut st = plock(&self.state);
        self.fail_locked(&mut st, err);
    }

    /// Disconnect: end the stream without emitting events.
    fn disconnect(&self) {
        {
            let mut st = plock(&self.state);
            self.finish_locked(&mut st, EndReason::Disconnected);
        }
        self.release_session(false);
        self.flush_observer();
    }

    /// Retire an ended stream: remove its queued jobs, drop its session, and
    /// free its registry slot.
    ///
    /// Queued jobs are removed from the scheduler immediately
    /// ([`PriorityScheduler::cancel_stream`]), so ended streams never leave
    /// payloads behind in the queues. The registry slot is freed only once the
    /// session is actually released. `blocking = false` skips the session if a
    /// worker holds it; that worker calls this again with `blocking = true`
    /// after its job. A stream that is still executing therefore keeps its
    /// admission slot until the worker retires, which bounds live sessions
    /// (queued, running, or retiring) by `max_streams`.
    ///
    /// Lock order: no `state` lock is held here. The scheduler lock is taken
    /// only inside `cancel_stream` and never while holding `session`, and
    /// removed payloads are dropped after the scheduler lock is released.
    fn release_session(&self, blocking: bool) {
        if !self.closed.load(Ordering::Acquire) {
            return;
        }
        drop(self.ctx.scheduler.cancel_stream(self.id));
        let session = if blocking {
            Some(plock(&self.session))
        } else {
            match self.session.try_lock() {
                Ok(g) => Some(g),
                Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
                Err(TryLockError::WouldBlock) => None,
            }
        };
        if let Some(mut guard) = session {
            // A loaned session is released by its batch worker on return.
            if matches!(*guard, Slot::Loaned) {
                return;
            }
            let released = std::mem::replace(&mut *guard, Slot::Released);
            drop(guard);
            let first = matches!(released, Slot::Ready(_));
            drop(released);
            if first {
                plock(&self.ctx.registry).streams.remove(&self.id);
                if let Some(o) = &self.observer {
                    o.released();
                }
            }
        }
    }

    /// Move pending audio into the session and release credit.
    ///
    /// Non-blocking callers (the connection side) yield if a worker holds the
    /// session; that worker re-checks `pending` after its job.
    fn pump(&self, blocking: bool) {
        loop {
            {
                let st = plock(&self.state);
                if st.done {
                    drop(st);
                    self.release_session(blocking);
                    return;
                }
                if st.pending.is_empty() {
                    return;
                }
            }
            let mut guard = if blocking {
                plock(&self.session)
            } else {
                match self.session.try_lock() {
                    Ok(g) => g,
                    Err(TryLockError::Poisoned(p)) => p.into_inner(),
                    Err(TryLockError::WouldBlock) => return,
                }
            };
            match &mut *guard {
                Slot::Ready(session) => self.drain_into(session),
                Slot::Loaned | Slot::Released => return,
            }
        }
    }

    fn drain_into(&self, session: &mut DevlSession<B>) {
        let chunk = {
            let mut st = plock(&self.state);
            if st.done {
                return;
            }
            std::mem::take(&mut st.pending)
        };
        if chunk.is_empty() {
            return;
        }
        if let Err(e) = session.push_audio(&chunk) {
            self.fail(internal(e.to_string()));
            return;
        }
        let mut st = plock(&self.state);
        if !st.done && st.contract.phase() == StreamPhase::Streaming {
            let ev = ServerEvent::Credit {
                samples: chunk.len() as u64,
            };
            self.emit_locked(&mut st, ev);
        }
    }

    fn run_draft(
        &self,
        seq: u64,
        submitted: Option<Instant>,
        scheduler: &PriorityScheduler<Queued<B>>,
    ) {
        {
            let st = plock(&self.state);
            if st.done || st.committing {
                return;
            }
        }
        let outcome = {
            let mut guard = plock(&self.session);
            let Slot::Ready(session) = &mut *guard else {
                return;
            };
            self.drain_into(session);
            let job = JobRef {
                kind: JobKind::Draft,
                seq,
            };
            // Checked and recorded under the state lock, so a job never
            // starts after `StreamEnded`.
            let mut record = {
                let st = plock(&self.state);
                if st.done || st.committing {
                    return;
                }
                JobGuard::start(self.observer.as_ref(), job, submitted, 1)
            };
            // Backend errors in a draft are non-fatal and leave the session
            // intact; the commit pass re-runs the work and surfaces any
            // persistent failure.
            let result = session.run_draft_cancellable(|| {
                self.closed.load(Ordering::Acquire) || scheduler.should_preempt_draft(self.id, seq)
            });
            record.finish(match &result {
                _ if self.closed.load(Ordering::Acquire) => JobOutcome::Cancelled,
                Err(_) => JobOutcome::Failed,
                Ok(o) if o.is_preempted() => JobOutcome::Preempted,
                Ok(_) => JobOutcome::Completed,
            });
            result.ok()
        };
        if let Some(outcome) = outcome {
            let result = outcome.result();
            let text = (self.ctx.detokenizer)(&result.tokens);
            self.publish_partial(result.audio_samples as u64, text);
        }
        self.pump(true);
    }

    /// Emit a partial unless it is stale: the stream committed, was cancelled
    /// or failed, covers less audio than a partial already sent, or repeats
    /// the previous text.
    fn publish_partial(&self, audio_samples: u64, text: String) {
        let mut st = plock(&self.state);
        if st.done
            || st.committing
            || st.contract.phase() != StreamPhase::Streaming
            || audio_samples < st.last_partial_samples
            || st.last_partial_text.as_deref() == Some(text.as_str())
        {
            return;
        }
        let revision = st.next_revision;
        let ev = ServerEvent::Partial {
            revision,
            audio_samples,
            text: text.clone(),
        };
        if self.emit_locked(&mut st, ev) {
            if let Some(o) = &self.observer {
                o.partial_queued(revision, audio_samples);
            }
            st.next_revision += 1;
            st.last_partial_samples = audio_samples;
            st.last_partial_text = Some(text);
        }
    }

    fn run_commit(&self, seq: u64, submitted: Option<Instant>) {
        let result = {
            let mut guard = plock(&self.session);
            let Slot::Ready(session) = &mut *guard else {
                return;
            };
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            self.drain_into(session);
            let job = JobRef {
                kind: JobKind::Commit,
                seq,
            };
            let mut record = {
                let st = plock(&self.state);
                if st.done {
                    return;
                }
                JobGuard::start(self.observer.as_ref(), job, submitted, 1)
            };
            let samples = session.audio_buffer().len() as u64;
            let result = session
                .commit()
                .map(|r| (r.tokens.clone(), samples))
                .map_err(|e| e.to_string());
            record.finish(match &result {
                _ if self.closed.load(Ordering::Acquire) => JobOutcome::Cancelled,
                Err(_) => JobOutcome::Failed,
                Ok(_) => JobOutcome::Completed,
            });
            result
        };
        self.publish_final(result);
    }

    /// Emit the final or the commit error, unless the stream already ended.
    fn publish_final(&self, result: Result<(Vec<TokenId>, u64), String>) {
        let mut st = plock(&self.state);
        if st.done {
            // Cancelled or shut down while committing: discard the result.
            return;
        }
        match result {
            Ok((tokens, samples)) => {
                let ev = ServerEvent::Final {
                    audio_samples: samples,
                    text: (self.ctx.detokenizer)(&tokens),
                };
                if self.emit_locked(&mut st, ev) {
                    self.finish_locked(&mut st, EndReason::Final);
                }
            }
            Err(msg) => self.fail_locked(&mut st, internal(msg)),
        }
    }
}

/// Connection-side handle for one stream.
///
/// Dropping the handle is a disconnect: the stream's session, pending audio,
/// and registry slot are released without emitting events.
pub struct StreamSession<B: DevlBackend + Clone + Send + Sync + 'static>
where
    B::AudioEncoding: Send,
{
    stream: Arc<StreamShared<B>>,
}

impl<B: DevlBackend + Clone + Send + Sync + 'static> StreamSession<B>
where
    B::AudioEncoding: Send,
{
    /// Identifier used for this stream's scheduler jobs.
    pub fn stream_id(&self) -> StreamId {
        self.stream.id
    }

    /// Current contract phase.
    pub fn phase(&self) -> StreamPhase {
        plock(&self.stream.state).contract.phase()
    }

    /// Audio samples accepted but not yet handed to the session.
    pub fn pending_samples(&self) -> usize {
        plock(&self.stream.state).pending.len()
    }

    /// Process one client message.
    ///
    /// `Err` means the message violated the contract; the matching `Error`
    /// event has been queued and the stream is terminal. Late cancels and
    /// in-flight messages after a cancel return `Ok`.
    pub fn send(&self, msg: &ClientMessage) -> Result<(), StreamError> {
        let result = self.stream.handle(msg);
        self.stream.flush_observer();
        result
    }

    /// Next queued event, if any.
    pub fn try_recv_event(&self) -> Option<ServerEvent> {
        self.stream.events.try_pop()
    }

    /// Wait up to `timeout` for the next event.
    pub fn recv_event_timeout(&self, timeout: Duration) -> Option<ServerEvent> {
        self.stream.events.pop_timeout(timeout)
    }
}

impl<B: DevlBackend + Clone + Send + Sync + 'static> Drop for StreamSession<B>
where
    B::AudioEncoding: Send,
{
    fn drop(&mut self) {
        self.stream.disconnect();
    }
}
