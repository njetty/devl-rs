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
//! No scheduler, registry, state, or session lock is held across a model call.
//! A row drops its pass, returns or releases its session, and only then
//! releases its job permit, on every path including unwind.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use devl_core::{
    BatchJobStatus, BatchScheduler, CommitStart, DevlBackend, DevlSession, JobPermit, JobPriority,
    PassKind, PassStep, ScheduledJob, SessionPass, run_pass_step,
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
        let ran = catch_unwind(AssertUnwindSafe(|| run_lane(shared, scheduler, jobs)));
        if ran.is_err() {
            // Unwinding already returned every loaned session and released
            // every permit. Fail the affected streams only.
            for stream in &streams {
                stream.fail(internal("inference worker panicked"));
            }
        }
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
    let mut rows: Vec<Row<B>> = jobs
        .into_iter()
        .filter_map(|job| admit(scheduler, job))
        .collect();
    loop {
        // Operation boundary: one status snapshot decides the next call, then
        // yield, cancellation, completion, and errors retire rows.
        let keys: Vec<_> = rows
            .iter()
            .map(|row| (row.loan.stream.id, row.seq))
            .collect();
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

/// Take ownership of the stream's session and start the job's pass.
fn admit<B: DevlBackend + Clone + Send + Sync + 'static>(
    scheduler: &BatchScheduler<Payload<B>>,
    job: ScheduledJob<Payload<B>>,
) -> Option<Row<B>>
where
    B::AudioEncoding: Send,
{
    let (priority, seq) = (job.priority(), job.seq());
    let (stream, permit) = job.into_parts();
    if priority == JobPriority::Draft {
        let st = plock(&stream.state);
        if st.done || st.committing {
            return None;
        }
    }
    let mut loan = Loan::take(stream)?;
    let stream = Arc::clone(&loan.stream);
    stream.drain_into(loan.session());
    if stream.closed.load(Ordering::Acquire) {
        return None;
    }
    let mut row = Row {
        pass: None,
        loan,
        seq,
        audio_samples: 0,
        error: None,
        _permit: permit,
    };
    match priority {
        JobPriority::Draft => {
            // Yield before encoding when a commit is already waiting.
            if plock(&stream.state).committing
                || scheduler.job_status(stream.id, seq) != BatchJobStatus::Active
            {
                return None;
            }
            // Draft errors are non-fatal and leave the session intact.
            row.pass = Some(row.loan.session().begin_draft_pass().ok()?);
        }
        JobPriority::Commit => {
            let session = row.loan.session();
            let samples = session.audio_buffer().len() as u64;
            match session.begin_commit_pass() {
                Ok(CommitStart::Pass(pass)) => {
                    row.pass = Some(pass);
                    row.audio_samples = samples;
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
    Some(row)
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

    fn session(&mut self) -> &mut DevlSession<B> {
        self.session.as_mut().expect("loaned session")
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

/// One admitted pass. Fields drop in order: pass, session loan, then permit.
struct Row<B: DevlBackend + Clone + Send + Sync + 'static>
where
    B::AudioEncoding: Send,
{
    pass: Option<SessionPass<B>>,
    loan: Loan<B>,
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
    fn step(&self, backend: &B) -> PassStep {
        self.pass
            .as_ref()
            .map_or(PassStep::Failed, |pass| pass.next_step(backend))
    }

    /// Decide whether the row continues past this boundary. A retired row
    /// publishes its outcome (if any) and is dropped by the caller.
    fn at_boundary(mut self, status: BatchJobStatus, backend: &B) -> Option<Self> {
        let stream = Arc::clone(&self.loan.stream);
        let cancelled =
            status == BatchJobStatus::Cancelled || stream.closed.load(Ordering::Acquire);
        let step = self.step(backend);
        let pass = self.pass.take().expect("live row has a pass");
        let session = self.loan.session();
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
                            .map(|r| (r.tokens.clone(), self.audio_samples))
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
