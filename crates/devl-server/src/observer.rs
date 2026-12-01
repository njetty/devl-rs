//! Opt-in coordinator lifecycle and timing observations.
//!
//! An observer installed with [`crate::CoordinatorHooks::observer`] receives
//! one [`ObserverEvent`] per stream lifecycle transition and per executed
//! inference job. No observer is installed by default; without one the
//! coordinator records no timestamps and allocates nothing for observation.
//!
//! # Content
//!
//! Events carry identifiers, counts, reasons, and timings only. They never
//! contain audio samples, token ids, transcript text, or client messages.
//!
//! # Identifiers
//!
//! * [`ObserverEvent::stream`] is the coordinator-assigned [`StreamId`], the
//!   same value as [`crate::StreamSession::stream_id`]. Ids are unique within
//!   one coordinator, start at 1, and are never reused by it.
//! * [`JobRef::seq`] is the scheduler sequence number of the job. It is unique
//!   within one coordinator and increases with submission order. A draft that
//!   replaces a queued draft of the same stream gets a new sequence number.
//!
//! # Clock and units
//!
//! [`ObserverEvent::at`] is a [`std::time::Instant`] (monotonic, process
//! local) taken when the coordinator records the transition, not when the
//! observer is called. Durations are [`Duration`] values computed from those
//! instants. Sample counts are mono samples at the stream's 16 kHz rate.
//!
//! # Ordering
//!
//! Events of one stream are delivered in the order they were recorded, and
//! that order follows the stream's state transitions:
//!
//! 1. [`EventKind::StreamOpened`] is first.
//! 2. [`EventKind::JobStarted`] and [`EventKind::JobFinished`] come in pairs
//!    with the same [`JobRef`]. Jobs of one stream never overlap. A draft's
//!    `JobFinished` precedes the [`EventKind::PartialQueued`] it produces, and
//!    a commit's `JobFinished` precedes `StreamEnded` with [`EndReason::Final`].
//! 3. [`EventKind::CommitAccepted`] is recorded at most once, when the stream
//!    moves to committing, before its commit job starts.
//! 4. [`EventKind::StreamEnded`] is recorded exactly once per opened stream,
//!    when the stream becomes terminal. No `CommitAccepted`, `PartialQueued`,
//!    or `JobStarted` follows it. A job that was running at that moment still
//!    reports its `JobFinished` after it.
//! 5. [`EventKind::StreamReleased`] is recorded exactly once and last, when the
//!    stream's session is dropped and its admission slot is freed.
//!
//! Events of different streams have no defined relative order. Timestamps of
//! one stream are non-decreasing in delivery order.
//!
//! # Jobs
//!
//! Only jobs that take the stream's session and start inference are reported.
//! A queued job removed by cancellation or commit eviction, and a dequeued job
//! that finds its stream terminal (or, for a draft, committing) before
//! starting, produce no events. Scalar and batched execution report the same
//! events; [`EventKind::JobStarted::batch_jobs`] is 1 for scalar execution.
//!
//! # Cancellation, failure, and shutdown
//!
//! Cancel, close, disconnect, errors, and [`crate::Coordinator::shutdown`]
//! record `StreamEnded` with the matching [`EndReason`]. A job running at that
//! time finishes its in-flight model work and reports
//! [`JobOutcome::Cancelled`]; for an uncancellable scalar commit this happens
//! only when the commit returns, and `StreamReleased` follows it. A panic
//! inside a job reports [`JobOutcome::Panicked`], then `StreamEnded` with
//! [`EndReason::Failed`] and [`crate::ErrorCode::Internal`] unless the stream
//! had already ended. A panic in a batch lane does this for every stream that
//! still had a row in that lane.
//!
//! # Concurrency and overhead
//!
//! [`CoordinatorObserver::on_event`] is called synchronously on coordinator
//! threads: connection threads (inside [`crate::StreamSession::send`], handle
//! drop, [`crate::Coordinator::open_stream`], and
//! [`crate::Coordinator::shutdown`]) and inference worker threads. Calls for
//! different streams can run concurrently. Calls for one stream are serialized
//! and never overlap. No coordinator, scheduler, stream, or session lock is
//! held during a call. Events are queued per stream and delivered at the next
//! delivery point on any thread, so a delivering thread can also deliver
//! events another thread recorded for the same stream.
//!
//! The observer runs on the inference and connection paths: time spent in
//! `on_event` delays the calling thread's next job or message. It should only
//! record or forward the event (for example into a bounded channel) and must
//! not block. A panic in `on_event` is caught and that event is dropped;
//! inference, cleanup, and later events are unaffected. The observer must not
//! call back into the coordinator from `on_event`.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use devl_core::StreamId;

use crate::error::ErrorCode;

/// Receives coordinator lifecycle and timing events. See the [module
/// documentation](self) for ordering, threading, and overhead rules.
///
/// Implemented for any `Fn(&ObserverEvent) + Send + Sync`.
pub trait CoordinatorObserver: Send + Sync {
    /// Handle one event. Must not block or call into the coordinator.
    fn on_event(&self, event: &ObserverEvent);
}

impl<F: Fn(&ObserverEvent) + Send + Sync> CoordinatorObserver for F {
    fn on_event(&self, event: &ObserverEvent) {
        self(event)
    }
}

/// One observation for one stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObserverEvent {
    /// The stream the event belongs to.
    pub stream: StreamId,
    /// Monotonic time at which the coordinator recorded the transition.
    pub at: Instant,
    /// What happened.
    pub kind: EventKind,
}

/// Kind of inference job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JobKind {
    /// Advisory checkpoint draft.
    Draft,
    /// Final commit.
    Commit,
}

/// Identifies one scheduler job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JobRef {
    /// Draft or commit.
    pub kind: JobKind,
    /// Scheduler sequence number, unique within one coordinator.
    pub seq: u64,
}

/// How a started job ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum JobOutcome {
    /// The pass ran to its end. A draft reached a stop token or its token
    /// limit; a commit produced a result (whether `Final` is emitted depends
    /// on the stream still being open, see [`EventKind::StreamEnded`]).
    Completed,
    /// A draft yielded before completing because a commit was waiting. Its
    /// verified prefix, if any, may still be published as a partial.
    Preempted,
    /// The stream ended while the job ran; its result was discarded.
    Cancelled,
    /// The backend returned an error. Draft errors are non-fatal; commit
    /// errors fail the stream.
    Failed,
    /// The job panicked. The stream fails with `internal`.
    Panicked,
}

/// Why a stream became terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EndReason {
    /// `Final` was queued.
    Final,
    /// The client sent `Cancel`, or `Close` while streaming or committing;
    /// `Cancelled` was queued.
    Cancelled,
    /// The client sent `Close` before `Start`. No terminal event is queued.
    Closed,
    /// The [`crate::StreamSession`] handle was dropped before a terminal event.
    Disconnected,
    /// `Error` with this code was queued (contract violation, backend error,
    /// panic, or an endpoint policy panic).
    Failed(ErrorCode),
    /// [`crate::Coordinator::shutdown`] failed the open stream with `internal`.
    Shutdown,
}

/// Event payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EventKind {
    /// The stream was admitted by [`crate::Coordinator::open_stream`].
    StreamOpened,
    /// The stream moved to committing and its commit job was submitted.
    CommitAccepted {
        /// `true` when an endpoint policy ended the turn, `false` for a
        /// client `Commit`.
        automatic: bool,
    },
    /// A job took the stream's session and is about to run model work.
    JobStarted {
        /// The job.
        job: JobRef,
        /// Time from the job's submission to this event.
        queued: Duration,
        /// Jobs admitted together into the executing lane (1 when scalar).
        batch_jobs: usize,
    },
    /// A started job ended.
    JobFinished {
        /// The job.
        job: JobRef,
        /// How it ended.
        outcome: JobOutcome,
        /// Time from the matching [`EventKind::JobStarted`] to this event.
        elapsed: Duration,
    },
    /// A `Partial` was accepted into the stream's outbound queue. An unread
    /// partial can later be replaced by a newer one or discarded by a
    /// terminal event, so this counts publication, not delivery.
    PartialQueued {
        /// The partial's revision.
        revision: u64,
        /// Audio samples the partial covers.
        audio_samples: u64,
    },
    /// The stream became terminal. Recorded exactly once.
    StreamEnded {
        /// Why.
        reason: EndReason,
        /// Time from [`EventKind::StreamOpened`] to this event.
        open_for: Duration,
    },
    /// The stream's session was dropped and its admission slot freed.
    /// Recorded exactly once, last.
    StreamReleased {
        /// Time from [`EventKind::StreamEnded`] to this event, which includes
        /// waiting for a running job to return.
        since_end: Duration,
    },
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Outbox {
    queue: VecDeque<ObserverEvent>,
    /// A thread is delivering this stream's events.
    delivering: bool,
    ended_at: Option<Instant>,
}

/// Per-stream recording and ordered delivery.
pub(crate) struct StreamObserver {
    observer: Arc<dyn CoordinatorObserver>,
    stream: StreamId,
    opened_at: Instant,
    outbox: Mutex<Outbox>,
}

/// A started job, carried until its `JobFinished` is recorded.
pub(crate) struct JobClock {
    job: JobRef,
    started: Instant,
}

impl StreamObserver {
    pub(crate) fn open(observer: Arc<dyn CoordinatorObserver>, stream: StreamId) -> Self {
        let opened_at = Instant::now();
        let first = ObserverEvent {
            stream,
            at: opened_at,
            kind: EventKind::StreamOpened,
        };
        Self {
            observer,
            stream,
            opened_at,
            outbox: Mutex::new(Outbox {
                queue: VecDeque::from([first]),
                delivering: false,
                ended_at: None,
            }),
        }
    }

    fn record_at(&self, outbox: &mut Outbox, at: Instant, kind: EventKind) {
        outbox.queue.push_back(ObserverEvent {
            stream: self.stream,
            at,
            kind,
        });
    }

    // Timestamps are taken under the outbox lock so they never decrease in
    // queue order.
    fn record(&self, kind: EventKind) {
        let mut outbox = lock(&self.outbox);
        self.record_at(&mut outbox, Instant::now(), kind);
    }

    pub(crate) fn commit_accepted(&self, automatic: bool) {
        self.record(EventKind::CommitAccepted { automatic });
    }

    pub(crate) fn partial_queued(&self, revision: u64, audio_samples: u64) {
        self.record(EventKind::PartialQueued {
            revision,
            audio_samples,
        });
    }

    pub(crate) fn job_started(
        &self,
        job: JobRef,
        submitted: Option<Instant>,
        batch_jobs: usize,
    ) -> JobClock {
        let mut outbox = lock(&self.outbox);
        let started = Instant::now();
        let queued = submitted.map_or(Duration::ZERO, |s| started.saturating_duration_since(s));
        self.record_at(
            &mut outbox,
            started,
            EventKind::JobStarted {
                job,
                queued,
                batch_jobs,
            },
        );
        JobClock { job, started }
    }

    pub(crate) fn job_finished(&self, clock: JobClock, outcome: JobOutcome) {
        let mut outbox = lock(&self.outbox);
        let at = Instant::now();
        // A terminal transition can race the worker's outcome calculation.
        // Classify the finish under the same lock that orders both events.
        let outcome = if outbox.ended_at.is_some() && outcome != JobOutcome::Panicked {
            JobOutcome::Cancelled
        } else {
            outcome
        };
        self.record_at(
            &mut outbox,
            at,
            EventKind::JobFinished {
                job: clock.job,
                outcome,
                elapsed: at.saturating_duration_since(clock.started),
            },
        );
    }

    pub(crate) fn ended(&self, reason: EndReason) {
        let mut outbox = lock(&self.outbox);
        let at = Instant::now();
        outbox.ended_at = Some(at);
        self.record_at(
            &mut outbox,
            at,
            EventKind::StreamEnded {
                reason,
                open_for: at.saturating_duration_since(self.opened_at),
            },
        );
    }

    pub(crate) fn released(&self) {
        let mut outbox = lock(&self.outbox);
        let at = Instant::now();
        let since_end = outbox
            .ended_at
            .map_or(Duration::ZERO, |end| at.saturating_duration_since(end));
        self.record_at(&mut outbox, at, EventKind::StreamReleased { since_end });
    }

    /// Deliver queued events in order. Must be called with no coordinator
    /// lock held. If another thread is delivering this stream's events, it
    /// also delivers the ones queued here. Skipped while unwinding; the
    /// worker delivers after catching the panic.
    pub(crate) fn flush(&self) {
        if thread::panicking() {
            return;
        }
        {
            let mut outbox = lock(&self.outbox);
            if outbox.delivering || outbox.queue.is_empty() {
                return;
            }
            outbox.delivering = true;
        }
        loop {
            let event = {
                let mut outbox = lock(&self.outbox);
                match outbox.queue.pop_front() {
                    Some(event) => event,
                    None => {
                        outbox.delivering = false;
                        return;
                    }
                }
            };
            // An observer panic drops this event only.
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| self.observer.on_event(&event)))
                && let Err(secondary) = catch_unwind(AssertUnwindSafe(|| drop(payload)))
            {
                // A custom panic payload can itself panic when dropped.
                std::mem::forget(secondary);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_observer_panic_payload_cannot_stop_delivery() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct PanicsOnDrop;
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                panic!("panic while dropping observer payload");
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let stream = StreamObserver::open(
            Arc::new(move |_: &ObserverEvent| {
                if count.fetch_add(1, Ordering::Relaxed) == 0 {
                    std::panic::panic_any(PanicsOnDrop);
                }
            }),
            StreamId(1),
        );
        stream.ended(EndReason::Cancelled);
        stream.flush();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn terminal_transition_classifies_a_racing_finish_as_cancelled() {
        let stream = StreamObserver::open(Arc::new(|_: &ObserverEvent| {}), StreamId(1));
        let job = JobRef {
            kind: JobKind::Commit,
            seq: 1,
        };
        let clock = stream.job_started(job, None, 1);
        stream.ended(EndReason::Cancelled);
        stream.job_finished(clock, JobOutcome::Completed);
        assert!(matches!(
            lock(&stream.outbox).queue.back().unwrap().kind,
            EventKind::JobFinished {
                outcome: JobOutcome::Cancelled,
                ..
            }
        ));
    }
}
