use std::collections::{HashMap, HashSet, VecDeque};
use std::num::NonZeroUsize;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::{JobPermit, JobPriority, QueuedJob, ScheduledJob, StreamId};

/// Resource limits for the opt-in [BatchScheduler].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchSchedulerConfig {
    /// Maximum number of jobs selected together. One disables collection.
    pub max_batch_size: NonZeroUsize,
    /// Maximum number of admitted jobs across both priorities.
    pub max_active: NonZeroUsize,
    /// Maximum number of admitted drafts. Zero disables draft admission.
    pub max_active_drafts: usize,
    /// Maximum number of queued jobs across both priorities.
    pub max_queued: NonZeroUsize,
    /// Maximum draft collection time from the oldest ready candidate.
    pub draft_wait: Duration,
}

/// A submission rejected before it changed scheduler state.
#[derive(Debug, PartialEq, Eq)]
pub enum BatchSubmitError<T> {
    /// The queue is full. Contains the rejected payload.
    Full(T),
    /// Admission was shut down. Contains the rejected payload.
    Shutdown(T),
}

/// The state of a job identified by its stream and submission sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchJobStatus {
    /// The pass can continue.
    Active,
    /// A commit arrived. Retire the draft at its next operation boundary.
    Yield,
    /// The job was cancelled or no longer owns a permit. Discard its results.
    Cancelled,
}

struct Candidate<T> {
    job: QueuedJob<T>,
    key: Option<u64>,
    ready_at: Instant,
}

struct ActiveJob {
    seq: u64,
    priority: JobPriority,
    status: BatchJobStatus,
}

struct State<T> {
    next_seq: u64,
    commits: VecDeque<Candidate<T>>,
    drafts: VecDeque<Candidate<T>>,
    active: HashMap<StreamId, ActiveJob>,
    active_drafts: usize,
    shutdown: bool,
}

struct Inner<T> {
    config: BatchSchedulerConfig,
    state: Mutex<State<T>>,
    changed: Condvar,
}

/// Bounded FIFO batch admission for workers that own independent stream passes.
///
/// Commit selection is immediate. Draft collection keeps candidates queued and
/// holds neither pass permits nor session resources. Selection takes a compatible
/// prefix of one priority under the same lock as submissions. A worker owns a
/// stream until it drops that job's permit, including between model operations.
/// Admission keys express caller-supplied compatibility. Workers check backend
/// eligibility for each operation and own pass state and result publication.
pub struct BatchScheduler<T> {
    inner: Arc<Inner<T>>,
}

impl<T> Clone for BatchScheduler<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T: Send + 'static> BatchScheduler<T> {
    /// Create an empty scheduler with the specified bounds.
    pub fn new(config: BatchSchedulerConfig) -> Self {
        Self {
            inner: Arc::new(Inner {
                config,
                state: Mutex::new(State {
                    next_seq: 1,
                    commits: VecDeque::new(),
                    drafts: VecDeque::new(),
                    active: HashMap::new(),
                    active_drafts: 0,
                    shutdown: false,
                }),
                changed: Condvar::new(),
            }),
        }
    }

    /// Enqueue a job. Equal keys can batch together. An absent key requests
    /// immediate scalar admission when runnable.
    ///
    /// An accepted draft replaces any queued draft for its stream. An accepted
    /// commit evicts that draft and requests a yield from all admitted drafts.
    /// Either submission can reuse the evicted draft's queue slot. A replacement
    /// draft goes to the back of its queue and keeps the old draft's ready time.
    pub fn submit(
        &self,
        stream_id: StreamId,
        priority: JobPriority,
        key: Option<u64>,
        payload: T,
    ) -> Result<u64, BatchSubmitError<T>> {
        let mut state = self.inner.state.lock().expect("scheduler mutex poisoned");
        if state.shutdown {
            return Err(BatchSubmitError::Shutdown(payload));
        }

        let stale = state
            .drafts
            .iter()
            .position(|row| row.job.stream_id == stream_id);
        if stale.is_none()
            && state.commits.len() + state.drafts.len() == self.inner.config.max_queued.get()
        {
            return Err(BatchSubmitError::Full(payload));
        }

        let seq = state.next_seq;
        state.next_seq += 1;
        let evicted = stale.and_then(|index| state.drafts.remove(index));
        let row = Candidate {
            job: QueuedJob {
                stream_id,
                seq,
                payload,
            },
            key,
            ready_at: evicted
                .as_ref()
                .map_or_else(Instant::now, |row| row.ready_at),
        };
        match priority {
            JobPriority::Commit => {
                for job in state.active.values_mut() {
                    if job.priority == JobPriority::Draft && job.status == BatchJobStatus::Active {
                        job.status = BatchJobStatus::Yield;
                    }
                }
                state.commits.push_back(row);
            }
            JobPriority::Draft => state.drafts.push_back(row),
        }
        self.inner.changed.notify_all();
        drop(state);
        drop(evicted);
        Ok(seq)
    }

    /// Remove queued jobs and invalidate admitted work for this stream.
    /// Returns removed payloads in commit FIFO order, followed by its draft.
    pub fn cancel_stream(&self, stream_id: StreamId) -> Vec<T> {
        let mut state = self.inner.state.lock().expect("scheduler mutex poisoned");
        let mut removed = Vec::new();
        let mut commits = VecDeque::with_capacity(state.commits.len());
        for row in state.commits.drain(..) {
            if row.job.stream_id == stream_id {
                removed.push(row.job.payload);
            } else {
                commits.push_back(row);
            }
        }
        state.commits = commits;
        if let Some(index) = state
            .drafts
            .iter()
            .position(|row| row.job.stream_id == stream_id)
        {
            removed.push(
                state
                    .drafts
                    .remove(index)
                    .expect("queued draft")
                    .job
                    .payload,
            );
        }
        if let Some(job) = state.active.get_mut(&stream_id) {
            job.status = BatchJobStatus::Cancelled;
        }
        self.inner.changed.notify_all();
        drop(state);
        removed
    }

    /// Check whether this sequence can continue at an operation boundary.
    /// A yield request survives the dequeue or cancellation of the commit that
    /// caused it. A cancelled job retains its slot until its permit is dropped.
    pub fn job_status(&self, stream_id: StreamId, seq: u64) -> BatchJobStatus {
        self.job_statuses(&[(stream_id, seq)])[0]
    }

    /// Read the status of several jobs under one lock acquisition.
    ///
    /// A dispatcher that decides a model call from this snapshot makes that
    /// decision atomically with respect to submissions: a commit accepted
    /// afterwards requests a yield at the following boundary.
    pub fn job_statuses(&self, jobs: &[(StreamId, u64)]) -> Vec<BatchJobStatus> {
        let state = self.lock();
        jobs.iter()
            .map(|&(stream_id, seq)| {
                state
                    .active
                    .get(&stream_id)
                    .filter(|job| job.seq == seq)
                    .map_or(BatchJobStatus::Cancelled, |job| job.status)
            })
            .collect()
    }

    /// Select a batch if it is runnable and its collection window has closed.
    pub fn try_next_batch(&self) -> Option<Vec<ScheduledJob<T>>> {
        let mut state = self.inner.state.lock().expect("scheduler mutex poisoned");
        self.select(&mut state, Instant::now()).ok()
    }

    /// Wait for the next batch or return an empty option when admission closes.
    pub fn next_batch(&self) -> Option<Vec<ScheduledJob<T>>> {
        let mut state = self.inner.state.lock().expect("scheduler mutex poisoned");
        while !state.shutdown {
            match self.select(&mut state, Instant::now()) {
                Ok(batch) => return Some(batch),
                Err(Some(wait)) => {
                    state = self
                        .inner
                        .changed
                        .wait_timeout(state, wait)
                        .expect("scheduler mutex poisoned")
                        .0;
                }
                Err(None) => {
                    state = self
                        .inner
                        .changed
                        .wait(state)
                        .expect("scheduler mutex poisoned");
                }
            }
        }
        None
    }

    /// Close admission, return queued payloads, and invalidate all owned jobs.
    /// Active permits stay live until workers release the pass resources.
    pub fn shutdown(&self) -> Vec<T> {
        let mut state = self.inner.state.lock().expect("scheduler mutex poisoned");
        state.shutdown = true;
        let commits = std::mem::take(&mut state.commits);
        let drafts = std::mem::take(&mut state.drafts);
        for job in state.active.values_mut() {
            job.status = BatchJobStatus::Cancelled;
        }
        self.inner.changed.notify_all();
        drop(state);
        commits
            .into_iter()
            .chain(drafts)
            .map(|row| row.job.payload)
            .collect()
    }

    /// Queued commit jobs.
    pub fn queued_commits(&self) -> usize {
        self.lock().commits.len()
    }

    /// Queued draft jobs.
    pub fn queued_drafts(&self) -> usize {
        self.lock().drafts.len()
    }

    /// Admitted commit jobs whose permits are live.
    pub fn active_commits(&self) -> usize {
        let state = self.lock();
        state.active.len() - state.active_drafts
    }

    /// Admitted draft jobs whose permits are live.
    pub fn active_drafts(&self) -> usize {
        self.lock().active_drafts
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State<T>> {
        self.inner.state.lock().expect("scheduler mutex poisoned")
    }

    // Err contains the remaining collection time, or None to await a state change.
    fn select(
        &self,
        state: &mut State<T>,
        now: Instant,
    ) -> Result<Vec<ScheduledJob<T>>, Option<Duration>> {
        let config = self.inner.config;
        let slots = config.max_active.get() - state.active.len();
        if state.shutdown || slots == 0 {
            return Err(None);
        }
        let (priority, queue, slots) = if state.commits.is_empty() {
            (
                JobPriority::Draft,
                &mut state.drafts,
                slots.min(config.max_active_drafts - state.active_drafts),
            )
        } else {
            (JobPriority::Commit, &mut state.commits, slots)
        };
        let head = queue.front().ok_or(None)?;
        if slots == 0 || state.active.contains_key(&head.job.stream_id) {
            return Err(None);
        }

        let limit = if head.key.is_some() {
            slots.min(config.max_batch_size.get())
        } else {
            1
        };
        let mut streams = HashSet::new();
        let count = queue
            .iter()
            .take(limit)
            .take_while(|row| {
                row.key == head.key
                    && !state.active.contains_key(&row.job.stream_id)
                    && streams.insert(row.job.stream_id)
            })
            .count();

        if priority == JobPriority::Draft && count < limit && count == queue.len() {
            let oldest_ready = queue
                .iter()
                .map(|row| row.ready_at)
                .min()
                .expect("ready draft");
            let remaining = config
                .draft_wait
                .saturating_sub(now.saturating_duration_since(oldest_ready));
            if !remaining.is_zero() {
                return Err(Some(remaining));
            }
        }

        let mut batch = Vec::with_capacity(count);
        for _ in 0..count {
            let QueuedJob {
                stream_id,
                seq,
                payload,
            } = queue.pop_front().expect("selected job").job;
            state.active.insert(
                stream_id,
                ActiveJob {
                    seq,
                    priority,
                    status: BatchJobStatus::Active,
                },
            );
            batch.push(ScheduledJob {
                stream_id,
                priority,
                seq,
                payload,
                permit: self.make_permit(stream_id),
            });
        }
        if priority == JobPriority::Draft {
            state.active_drafts += count;
        }
        Ok(batch)
    }

    fn make_permit(&self, stream_id: StreamId) -> JobPermit {
        let inner = Arc::clone(&self.inner);
        JobPermit {
            on_drop: Some(Box::new(move || {
                let mut state = inner.state.lock().expect("scheduler mutex poisoned");
                let job = state.active.remove(&stream_id).expect("active batch job");
                if job.priority == JobPriority::Draft {
                    state.active_drafts -= 1;
                }
                if let Some(row) = state
                    .drafts
                    .iter_mut()
                    .find(|row| row.job.stream_id == stream_id)
                {
                    row.ready_at = Instant::now();
                }
                inner.changed.notify_all();
            })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collection_deadline_uses_oldest_ready_row() {
        let wait = Duration::from_secs(30);
        let scheduler = BatchScheduler::new(BatchSchedulerConfig {
            max_batch_size: NonZeroUsize::new(3).unwrap(),
            max_active: NonZeroUsize::new(3).unwrap(),
            max_active_drafts: 3,
            max_queued: NonZeroUsize::new(3).unwrap(),
            draft_wait: wait,
        });
        for id in 1..=2 {
            scheduler
                .submit(StreamId(id), JobPriority::Draft, Some(0), id)
                .unwrap();
        }

        let oldest = {
            let mut state = scheduler.inner.state.lock().unwrap();
            let oldest = state.drafts[0].ready_at;
            state.drafts[1].ready_at = oldest + wait / 2;
            assert!(
                matches!(scheduler.select(&mut state, oldest + wait / 2), Err(Some(remaining)) if remaining == wait / 2)
            );
            assert!(state.active.is_empty());
            oldest
        };
        scheduler
            .submit(StreamId(1), JobPriority::Draft, Some(0), 3)
            .unwrap();
        let batch = {
            let mut state = scheduler.inner.state.lock().unwrap();
            scheduler.select(&mut state, oldest + wait).ok().unwrap()
        };
        assert_eq!(
            batch
                .iter()
                .map(ScheduledJob::stream_id)
                .collect::<Vec<_>>(),
            [StreamId(2), StreamId(1)]
        );
        assert_eq!(*batch[1].payload(), 3);
    }
}
