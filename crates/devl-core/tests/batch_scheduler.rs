//! Deterministic coverage for priority and ownership at batch admission.

use std::num::NonZeroUsize;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use devl_core::{
    BatchJobStatus, BatchScheduler, BatchSchedulerConfig, BatchSubmitError, JobPriority::*,
    ScheduledJob, StreamId,
};

const WAIT: Duration = Duration::from_secs(60);
const WATCHDOG: Duration = Duration::from_secs(5);

fn config() -> BatchSchedulerConfig {
    BatchSchedulerConfig {
        max_batch_size: NonZeroUsize::new(2).unwrap(),
        max_active: NonZeroUsize::new(3).unwrap(),
        max_active_drafts: 2,
        max_queued: NonZeroUsize::new(4).unwrap(),
        draft_wait: WAIT,
    }
}

fn streams<T>(batch: &[ScheduledJob<T>]) -> Vec<u64> {
    batch.iter().map(|job| job.stream_id().0).collect()
}

#[test]
fn commits_interrupt_collection_and_select_a_compatible_fifo_prefix() {
    let scheduler = BatchScheduler::new(config());
    scheduler.submit(StreamId(1), Draft, Some(0), ()).unwrap();
    assert!(scheduler.try_next_batch().is_none());

    let worker = scheduler.clone();
    let (selected, result) = mpsc::channel();
    let thread = thread::spawn(move || selected.send(worker.next_batch().unwrap()).unwrap());
    scheduler.submit(StreamId(2), Commit, Some(0), ()).unwrap();
    let batch = result.recv_timeout(WATCHDOG).unwrap();
    assert_eq!(streams(&batch), [2]);
    thread.join().unwrap();
    drop(batch);

    for (id, key) in [(3, 0), (4, 1), (5, 0)] {
        scheduler
            .submit(StreamId(id), Commit, Some(key), ())
            .unwrap();
    }
    for id in 3..=5 {
        assert_eq!(streams(&scheduler.try_next_batch().unwrap()), [id]);
    }

    scheduler.submit(StreamId(6), Draft, Some(0), ()).unwrap();
    assert_eq!(streams(&scheduler.try_next_batch().unwrap()), [1, 6]);
}

#[test]
fn blocked_commit_prevents_draft_admission_and_yield_survives_dequeue() {
    let scheduler = BatchScheduler::new(config());
    scheduler.submit(StreamId(1), Draft, None, ()).unwrap();
    scheduler.submit(StreamId(2), Draft, None, ()).unwrap();
    let draft1 = scheduler.try_next_batch().unwrap();
    let draft2 = scheduler.try_next_batch().unwrap();
    scheduler.submit(StreamId(3), Draft, None, ()).unwrap();
    assert!(scheduler.try_next_batch().is_none());

    scheduler.submit(StreamId(1), Commit, None, ()).unwrap();
    scheduler.submit(StreamId(4), Commit, None, ()).unwrap();
    assert_eq!(
        scheduler.job_status(StreamId(1), draft1[0].seq()),
        BatchJobStatus::Yield
    );
    assert!(scheduler.try_next_batch().is_none());
    drop(draft1);
    let commit1 = scheduler.try_next_batch().unwrap();
    let commit4 = scheduler.try_next_batch().unwrap();
    assert_eq!(streams(&commit1), [1]);
    assert_eq!(streams(&commit4), [4]);
    assert!(scheduler.try_next_batch().is_none());
    assert_eq!(
        scheduler.job_status(StreamId(2), draft2[0].seq()),
        BatchJobStatus::Yield
    );
    drop(draft2);
    assert_eq!(streams(&scheduler.try_next_batch().unwrap()), [3]);
}

#[test]
fn coalescing_reuses_queue_capacity_and_cancel_keeps_owned_capacity() {
    let scheduler = BatchScheduler::new(BatchSchedulerConfig {
        max_queued: NonZeroUsize::new(2).unwrap(),
        ..config()
    });
    scheduler
        .submit(StreamId(1), Draft, None, "old draft")
        .unwrap();
    scheduler
        .submit(StreamId(2), Draft, None, "other draft")
        .unwrap();
    assert_eq!(
        scheduler.submit(StreamId(3), Commit, None, "overflow"),
        Err(BatchSubmitError::Full("overflow"))
    );
    scheduler
        .submit(StreamId(1), Draft, None, "replacement")
        .unwrap();
    assert_eq!(streams(&scheduler.try_next_batch().unwrap()), [2]);

    scheduler
        .submit(StreamId(1), Commit, None, "commit")
        .unwrap();
    let active = scheduler.try_next_batch().unwrap();
    let old_seq = active[0].seq();
    assert_eq!(*active[0].payload(), "commit");
    scheduler
        .submit(StreamId(1), Commit, None, "queued commit")
        .unwrap();
    scheduler
        .submit(StreamId(1), Draft, None, "queued draft")
        .unwrap();

    assert_eq!(
        scheduler.cancel_stream(StreamId(1)),
        ["queued commit", "queued draft"]
    );
    assert_eq!(
        scheduler.job_status(StreamId(1), old_seq),
        BatchJobStatus::Cancelled
    );
    scheduler
        .submit(StreamId(1), Commit, None, "new owner")
        .unwrap();
    assert!(scheduler.try_next_batch().is_none());
    drop(active);
    let replacement = scheduler.try_next_batch().unwrap();
    assert_eq!(
        scheduler.job_status(StreamId(1), old_seq),
        BatchJobStatus::Cancelled
    );
    assert_eq!(
        scheduler.job_status(StreamId(1), replacement[0].seq()),
        BatchJobStatus::Active
    );
}

#[test]
fn shutdown_wakes_collectors_and_invalidates_active_work() {
    let scheduler = BatchScheduler::new(BatchSchedulerConfig {
        max_active_drafts: 3,
        ..config()
    });
    scheduler.submit(StreamId(1), Draft, None, 1).unwrap();
    let active = scheduler.try_next_batch().unwrap();
    scheduler.submit(StreamId(2), Draft, Some(0), 2).unwrap();
    assert!(scheduler.try_next_batch().is_none());

    let worker = scheduler.clone();
    let (selected, result) = mpsc::channel();
    let thread = thread::spawn(move || selected.send(worker.next_batch().is_none()).unwrap());
    assert_eq!(scheduler.shutdown(), [2]);
    assert!(result.recv_timeout(WATCHDOG).unwrap());
    thread.join().unwrap();
    assert_eq!(
        scheduler.job_status(StreamId(1), active[0].seq()),
        BatchJobStatus::Cancelled
    );
    assert!(scheduler.shutdown().is_empty());
    assert_eq!(
        scheduler.submit(StreamId(3), Commit, None, 3),
        Err(BatchSubmitError::Shutdown(3))
    );
    assert!(scheduler.try_next_batch().is_none());
}

#[test]
fn unwind_releases_each_pass_permit() {
    let scheduler = BatchScheduler::new(config());
    for id in 1..=2 {
        scheduler.submit(StreamId(id), Draft, Some(0), ()).unwrap();
    }
    let batch = scheduler.try_next_batch().unwrap();
    let seq = batch[0].seq();
    let worker = thread::spawn(move || {
        assert_eq!(streams(&batch), [1, 2]);
        let _batch = batch;
        panic!("simulated inference panic");
    });
    assert!(worker.join().is_err());
    assert_eq!(
        scheduler.job_status(StreamId(1), seq),
        BatchJobStatus::Cancelled
    );

    for id in 1..=2 {
        scheduler.submit(StreamId(id), Draft, Some(0), ()).unwrap();
    }
    assert_eq!(streams(&scheduler.try_next_batch().unwrap()), [1, 2]);
}

#[test]
fn zero_wait_and_singleton_admit_drafts_immediately() {
    for config in [
        BatchSchedulerConfig {
            draft_wait: Duration::ZERO,
            ..config()
        },
        BatchSchedulerConfig {
            max_batch_size: NonZeroUsize::MIN,
            ..config()
        },
    ] {
        let scheduler = BatchScheduler::new(config);
        scheduler.submit(StreamId(1), Draft, Some(0), ()).unwrap();
        assert_eq!(streams(&scheduler.try_next_batch().unwrap()), [1]);
    }
}

#[test]
fn status_snapshot_and_counters_track_admitted_jobs() {
    let scheduler = BatchScheduler::new(BatchSchedulerConfig {
        draft_wait: Duration::ZERO,
        ..config()
    });
    let a = scheduler.submit(StreamId(1), Draft, Some(0), ()).unwrap();
    let b = scheduler.submit(StreamId(2), Draft, Some(0), ()).unwrap();
    assert_eq!(scheduler.queued_drafts(), 2);
    let drafts = scheduler.try_next_batch().unwrap();
    assert_eq!(streams(&drafts), [1, 2]);
    assert_eq!(
        (scheduler.active_drafts(), scheduler.active_commits()),
        (2, 0)
    );

    let keys = [(StreamId(1), a), (StreamId(2), b), (StreamId(2), b + 99)];
    assert_eq!(
        scheduler.job_statuses(&keys),
        [
            BatchJobStatus::Active,
            BatchJobStatus::Active,
            BatchJobStatus::Cancelled
        ]
    );
    // A commit accepted after the snapshot asks both drafts to yield.
    scheduler.submit(StreamId(3), Commit, Some(0), ()).unwrap();
    assert_eq!(scheduler.queued_commits(), 1);
    assert_eq!(
        scheduler.job_statuses(&keys[..2]),
        [BatchJobStatus::Yield; 2]
    );
    scheduler.cancel_stream(StreamId(2));
    assert_eq!(
        scheduler.job_status(StreamId(2), b),
        BatchJobStatus::Cancelled
    );
    drop(drafts);
    assert_eq!(scheduler.active_drafts(), 0);
    let commit = scheduler.try_next_batch().unwrap();
    assert_eq!(
        (scheduler.queued_commits(), scheduler.active_commits()),
        (0, 1)
    );
    drop(commit);
    assert_eq!(scheduler.active_commits(), 0);
}
