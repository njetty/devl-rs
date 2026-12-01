//! Batch execution lane for [`super::BatchingConfig`].
//!
//! Each worker is one lane. It takes a batch of admitted jobs of one priority
//! from `BatchScheduler`, moves each stream's session out of its slot under a
//! short guard, and drives the passes with the core stage API, one model call
//! per dispatch. At every operation boundary the lane reads each job's
//! scheduler status: cancelled rows are discarded, and drafts asked to yield by
//! a commit retire with their verified prefix (or the prior checkpoint if
//! verification has not completed). Commits run until done. Protocol decisions
//! (prefix selection, rollback, stop tokens, token limits, promotion) stay in
//! `devl-core`; the lane only selects rows and publishes results.
//!
//! The dispatch decision is made from a second status read taken after
//! retirement work (event publication, detokenizer callbacks, row selection)
//! and immediately before the model call, so a commit or cancellation accepted
//! during that work stops the call. Status changes that arrive during a model
//! call take effect at the next boundary; a call is never interrupted.
//!
//! No scheduler, registry, state, or session lock is held across a model call.
//! A row drops its pass, returns or releases its session, and only then
//! releases its job permit, on every path including unwind. On unwind a row
//! first fails its stream and invalidates the stream's queued and admitted
//! work, so no successor job for that stream can be admitted, and no event can
//! be published for it, once the permit is released.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

use devl_core::{
    BatchJobStatus, BatchScheduler, CommitStart, DevlBackend, DevlSession, JobPermit, JobPriority,
    PassKind, PassStep, ScheduledJob, SessionPass, StreamId, run_pass_step,
};

use super::{AssertUnwindSafe, Shared, Slot, StreamShared, catch_unwind, internal, plock};

type Payload<B> = Arc<StreamShared<B>>;

pub(super) fn worker_loop<B: DevlBackend + Clone + Send + Sync + 'static>(
    shared: &Shared<B>,
    scheduler: &BatchScheduler<Payload<B>>,
) where
    B::AudioEncoding: Send,
{
    while let Some(jobs) = scheduler.next_batch() {
        let streams: Vec<Payload<B>> = jobs.iter().map(|job| Arc::clone(job.payload())).collect();
        // A panic has already failed and retired every stream that still owned
        // a row (see `FailOnUnwind`). Streams whose rows retired earlier may
        // already run on another lane, so they are not touched here.
        let _ = catch_unwind(AssertUnwindSafe(|| run_lane(shared, scheduler, jobs)));
        for stream in streams {
            stream.release_session(true);
        }
    }
}

fn run_lane<B: DevlBackend + Clone + Send + Sync + 'static>(
    shared: &Shared<B>,
    scheduler: &BatchScheduler<Payload<B>>,
    jobs: Vec<ScheduledJob<Payload<B>>>,
) where
    B::AudioEncoding: Send,
{
    let backend = &shared.backend;
    let limit = shared.config.batching.max_batch_size.max(1);
    // Every job becomes a row before any admission work runs, so a panic while
    // admitting one job fails each stream of the lane before its permit drops.
    let rows: Vec<Row<B>> = jobs.into_iter().map(Row::new).collect();
    let mut rows: Vec<Row<B>> = rows
        .into_iter()
        .filter_map(|row| row.admit(scheduler))
        .collect();
    loop {
        // Operation boundary: yield, cancellation, completion, and errors
        // retire rows. Retirement may publish events and run the detokenizer.
        let keys: Vec<_> = rows.iter().map(Row::key).collect();
        let statuses = scheduler.job_statuses(&keys);
        rows = rows
            .into_iter()
            .zip(statuses)
            .filter_map(|(row, status)| row.at_boundary(status, backend))
            .collect();
        if rows.is_empty() {
            return;
        }
        // Verification rows first, FIFO within each operation.
        rows.sort_by_key(|row| row.step(backend) != PassStep::Verify);
        let n = rows.len().min(limit);
        // Dispatch check: a commit or cancellation accepted since the boundary
        // snapshot returns to the boundary, which retires the affected rows.
        // Statuses never return to `Active`, so this makes progress.
        let keys: Vec<_> = rows[..n].iter().map(Row::key).collect();
        let changed = scheduler
            .job_statuses(&keys)
            .into_iter()
            .zip(&rows[..n])
            .any(|(status, row)| status != BatchJobStatus::Active || row.closed());
        if changed {
            continue;
        }
        let mut passes: Vec<&mut SessionPass<B>> = rows[..n]
            .iter_mut()
            .map(|row| row.pass.as_mut().expect("live row has a pass"))
            .collect();
        let results = run_pass_step(backend, &mut passes);
        drop(passes);
        for (row, result) in rows.iter_mut().zip(results) {
            if let Err(e) = result {
                row.error = Some(e.to_string());
            }
        }
    }
}

/// Fails the stream when dropped during unwinding: emits the error, marks the
/// stream terminal, and invalidates its queued and admitted jobs. It is the
/// first field of [`Row`], so this runs before the pass, session, or permit is
/// dropped.
struct FailOnUnwind<B: DevlBackend + Clone + Send + Sync + 'static>(Payload<B>)
where
    B::AudioEncoding: Send;

impl<B: DevlBackend + Clone + Send + Sync + 'static> Drop for FailOnUnwind<B>
where
    B::AudioEncoding: Send,
{
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.fail(internal("inference worker panicked"));
            // Cancels queued jobs and marks the admitted job cancelled. A
            // loaned session is released when the row's loan drops next.
            self.0.release_session(true);
        }
    }
}

/// A session moved out of its stream for the duration of one pass.
///
/// Dropping the loan returns the session (or releases it if the stream ended)
/// and drains pending audio, so an unwinding worker cannot strand a stream.
struct Loan<B: DevlBackend + Clone + Send + Sync + 'static>
where
    B::AudioEncoding: Send,
{
    stream: Payload<B>,
    session: Option<DevlSession<B>>,
}

impl<B: DevlBackend + Clone + Send + Sync + 'static> Loan<B>
where
    B::AudioEncoding: Send,
{
    fn take(stream: Payload<B>) -> Option<Self> {
        let session = {
            let mut guard = plock(&stream.session);
            match std::mem::replace(&mut *guard, Slot::Loaned) {
                Slot::Ready(session) => session,
                other => {
                    *guard = other;
                    return None;
                }
            }
        };
        Some(Self {
            stream,
            session: Some(session),
        })
    }
}

impl<B: DevlBackend + Clone + Send + Sync + 'static> Drop for Loan<B>
where
    B::AudioEncoding: Send,
{
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            *plock(&self.stream.session) = Slot::Ready(session);
            // Drains audio that arrived during the pass, or releases the
            // session and registry slot if the stream ended.
            self.stream.pump(true);
        }
    }
}

/// One scheduled job. Fields drop in order: unwind guard, pass, session loan,
/// then permit.
struct Row<B: DevlBackend + Clone + Send + Sync + 'static>
where
    B::AudioEncoding: Send,
{
    unwind: FailOnUnwind<B>,
    pass: Option<SessionPass<B>>,
    loan: Option<Loan<B>>,
    priority: JobPriority,
    seq: u64,
    /// Commit audio snapshot for `Final.audio_samples`.
    audio_samples: u64,
    error: Option<String>,
    _permit: JobPermit,
}

impl<B: DevlBackend + Clone + Send + Sync + 'static> Row<B>
where
    B::AudioEncoding: Send,
{
    fn new(job: ScheduledJob<Payload<B>>) -> Self {
        let (priority, seq) = (job.priority(), job.seq());
        let (stream, permit) = job.into_parts();
        Self {
            unwind: FailOnUnwind(stream),
            pass: None,
            loan: None,
            priority,
            seq,
            audio_samples: 0,
            error: None,
            _permit: permit,
        }
    }

    fn stream(&self) -> &Payload<B> {
        &self.unwind.0
    }

    fn key(&self) -> (StreamId, u64) {
        (self.stream().id, self.seq)
    }

    fn closed(&self) -> bool {
        self.stream().closed.load(Ordering::Acquire)
    }

    fn session(&mut self) -> &mut DevlSession<B> {
        self.loan
            .as_mut()
            .and_then(|loan| loan.session.as_mut())
            .expect("loaned session")
    }

    /// Take ownership of the stream's session and start the job's pass.
    fn admit(mut self, scheduler: &BatchScheduler<Payload<B>>) -> Option<Self> {
        let stream = Arc::clone(self.stream());
        if self.priority == JobPriority::Draft {
            let st = plock(&stream.state);
            if st.done || st.committing {
                return None;
            }
        }
        self.loan = Some(Loan::take(Arc::clone(&stream))?);
        stream.drain_into(self.session());
        if self.closed() {
            return None;
        }
        match self.priority {
            JobPriority::Draft => {
                // Yield before encoding when a commit is already waiting.
                if plock(&stream.state).committing
                    || scheduler.job_status(stream.id, self.seq) != BatchJobStatus::Active
                {
                    return None;
                }
                // Draft errors are non-fatal and leave the session intact.
                self.pass = Some(self.session().begin_draft_pass().ok()?);
            }
            JobPriority::Commit => {
                let session = self.session();
                let samples = session.audio_buffer().len() as u64;
                match session.begin_commit_pass() {
                    Ok(CommitStart::Pass(pass)) => {
                        self.pass = Some(pass);
                        self.audio_samples = samples;
                    }
                    Ok(CommitStart::Promoted(result)) => {
                        stream.publish_final(Ok((result.tokens, samples)));
                        return None;
                    }
                    Err(e) => {
                        stream.publish_final(Err(e.to_string()));
                        return None;
                    }
                }
            }
        }
        Some(self)
    }

    fn step(&self, backend: &B) -> PassStep {
        self.pass
            .as_ref()
            .map_or(PassStep::Failed, |pass| pass.next_step(backend))
    }

    /// Decide whether the row continues past this boundary. A retired row
    /// publishes its outcome (if any) and is dropped by the caller.
    fn at_boundary(mut self, status: BatchJobStatus, backend: &B) -> Option<Self> {
        let stream = Arc::clone(self.stream());
        let cancelled = status == BatchJobStatus::Cancelled || self.closed();
        let step = self.step(backend);
        let audio_samples = self.audio_samples;
        let pass = self.pass.take().expect("live row has a pass");
        let session = self.session();
        match pass.kind() {
            PassKind::Draft => {
                if cancelled || step == PassStep::Failed {
                    // Discard. The prior checkpoint stays intact.
                    return None;
                }
                if step == PassStep::Done || status == BatchJobStatus::Yield {
                    if let Some(outcome) = session.finish_draft_pass(pass) {
                        let result = outcome.result();
                        let text = (stream.ctx.detokenizer)(&result.tokens);
                        stream.publish_partial(result.audio_samples as u64, text);
                    }
                    return None;
                }
            }
            PassKind::Commit => {
                if cancelled {
                    session.abort_commit_pass();
                    return None;
                }
                match step {
                    PassStep::Failed => {
                        session.abort_commit_pass();
                        let msg = self.error.take().unwrap_or_else(|| "commit failed".into());
                        stream.publish_final(Err(msg));
                        return None;
                    }
                    PassStep::Done => {
                        let result = session
                            .finish_commit_pass(pass)
                            .map(|r| (r.tokens.clone(), audio_samples))
                            .map_err(|e| e.to_string());
                        stream.publish_final(result);
                        return None;
                    }
                    PassStep::Verify | PassStep::Decode => {}
                }
            }
        }
        self.pass = Some(pass);
        Some(self)
    }
}
