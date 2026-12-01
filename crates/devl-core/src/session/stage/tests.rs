use std::sync::atomic::Ordering;

use crate::mock::MockBackend;
use crate::{DraftResult, SessionConfig};

use super::*;

fn backend(limit: usize) -> MockBackend {
    MockBackend::with_transcripts([
        (1, vec![11, 12, 13, 0]),
        (2, vec![21, 22, 0]),
        (3, vec![31, 32, 33, 34, 0]),
        (4, vec![41, 0]),
    ])
    .with_batch_limit(limit)
}

fn session(backend: &MockBackend, len: usize, max_tokens: usize) -> DevlSession<MockBackend> {
    let mut session = DevlSession::new(
        backend.clone(),
        SessionConfig {
            max_tokens,
            enable_checkpoint_promotion: true,
        },
    )
    .unwrap();
    session.push_audio(&vec![0.0; len]).unwrap();
    session
}

// (audio length, token cap, seeded draft): capped full match, partial match
// with rollback, zero match, and empty draft.
fn inputs() -> Vec<(usize, usize, Vec<u32>)> {
    vec![
        (3, 4, vec![31, 32, 33, 34, 0]),
        (1, 8, vec![11, 999, 998]),
        (2, 8, vec![777]),
        (4, 8, vec![]),
    ]
}

fn sessions(backend: &MockBackend) -> Vec<DevlSession<MockBackend>> {
    inputs()
        .into_iter()
        .map(|(len, cap, draft)| {
            let mut s = session(backend, len, cap);
            s.seed_draft_for_test(draft, 0);
            s
        })
        .collect()
}

/// Drive passes to completion one model call at a time, as a dispatcher would.
fn drive(backend: &MockBackend, passes: &mut [SessionPass<MockBackend>], limit: usize) -> usize {
    let mut calls = 0;
    loop {
        let mut ready: Vec<_> = passes
            .iter_mut()
            .filter(|p| matches!(p.next_step(backend), PassStep::Verify | PassStep::Decode))
            .collect();
        if ready.is_empty() {
            return calls;
        }
        // Verification first, then decode, mirroring FIFO within one operation.
        ready.sort_by_key(|p| p.next_step(backend) != PassStep::Verify);
        let n = ready.len().min(limit);
        let results = run_pass_step(backend, &mut ready[..n]);
        assert!(!results.is_empty());
        for result in results {
            result.unwrap();
        }
        calls += 1;
    }
}

#[test]
fn staged_drafts_and_commits_match_scalar_passes() {
    let scalar = backend(0);
    let expected: Vec<DraftResult> = sessions(&scalar)
        .iter_mut()
        .map(|s| s.run_draft().unwrap())
        .collect();
    let expected_commits: Vec<CommitResult> = sessions(&scalar)
        .iter_mut()
        .map(|s| s.commit().unwrap().clone())
        .collect();

    let batched = backend(3);
    let mut drafts = sessions(&batched);
    let mut passes: Vec<_> = drafts
        .iter()
        .map(|s| s.begin_draft_pass().unwrap())
        .collect();
    drive(&batched, &mut passes, 3);
    let actual: Vec<_> = drafts
        .iter_mut()
        .zip(passes)
        .map(|(s, p)| match s.finish_draft_pass(p) {
            Some(DraftOutcome::Completed(r)) => r,
            other => panic!("unexpected outcome {other:?}"),
        })
        .collect();
    assert_eq!(actual, expected);
    let metrics = batched.metrics();
    assert!(metrics.verify_batch_calls.load(Ordering::Relaxed) >= 1);
    assert!(metrics.decode_batch_calls.load(Ordering::Relaxed) >= 1);
    assert_eq!(metrics.max_batch_rows.load(Ordering::Relaxed), 3);

    let mut commits = sessions(&batched);
    let mut passes: Vec<_> = commits
        .iter_mut()
        .map(|s| match s.begin_commit_pass().unwrap() {
            CommitStart::Pass(p) => p,
            CommitStart::Promoted(_) => panic!("non-EOS checkpoint promoted"),
        })
        .collect();
    drive(&batched, &mut passes, 4);
    for ((s, p), want) in commits.iter_mut().zip(passes).zip(&expected_commits) {
        assert_eq!(s.finish_commit_pass(p).unwrap(), want);
        assert_eq!(s.state(), SessionState::Finalized);
    }
}

#[test]
fn scalar_fallback_issues_one_call_per_row() {
    let scalar = backend(0);
    let mut drafts = sessions(&scalar);
    let mut passes: Vec<_> = drafts
        .iter()
        .map(|s| s.begin_draft_pass().unwrap())
        .collect();
    let mut refs: Vec<_> = passes.iter_mut().collect();
    assert_eq!(run_pass_step(&scalar, &mut refs).len(), 1);
    drop(refs);
    let calls = drive(&scalar, &mut passes, 8) + 1;
    let m = scalar.metrics();
    assert_eq!(m.verify_batch_calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        calls,
        m.verify_calls.load(Ordering::Relaxed) + m.decode_step_calls.load(Ordering::Relaxed)
    );
    for (s, p) in drafts.iter_mut().zip(passes) {
        assert!(matches!(
            s.finish_draft_pass(p),
            Some(DraftOutcome::Completed(_))
        ));
    }
}

#[test]
fn retired_draft_keeps_verified_prefix_or_prior_checkpoint() {
    let backend = backend(4);
    let mut s = session(&backend, 1, 8);
    s.seed_draft_for_test(vec![11, 999], 0);

    // Unverified: the prior checkpoint is untouched.
    let pass = s.begin_draft_pass().unwrap();
    assert!(s.finish_draft_pass(pass).is_none());
    assert_eq!(s.latest_draft(), Some(&[11, 999][..]));

    // Retired after verification: same result as scalar preemption at the
    // first decode boundary.
    let mut reference = session(&backend, 1, 8);
    reference.seed_draft_for_test(vec![11, 999], 0);
    let want = reference.run_draft_cancellable(|| true).unwrap();
    let mut pass = s.begin_draft_pass().unwrap();
    assert_eq!(run_pass_step(&backend, &mut [&mut pass]).len(), 1);
    assert!(pass.is_verified());
    assert_eq!(pass.tokens(), [11, 12]);
    let got = s.finish_draft_pass(pass).unwrap();
    assert_eq!(got, want);
    assert!(got.is_preempted());
    assert!(!got.result().reached_eos);

    // A preempted checkpoint is never promoted.
    match s.begin_commit_pass().unwrap() {
        CommitStart::Pass(_) => {}
        CommitStart::Promoted(_) => panic!("preempted checkpoint promoted"),
    }
}

#[test]
fn row_errors_are_isolated_and_commit_failures_are_terminal() {
    let backend = backend(4);
    let mut drafts = sessions(&backend);
    let mut passes: Vec<_> = drafts
        .iter()
        .map(|s| s.begin_draft_pass().unwrap())
        .collect();
    backend.fail_next_verify();
    let mut refs: Vec<_> = passes.iter_mut().collect();
    let results = run_pass_step(&backend, &mut refs);
    drop(refs);
    assert_eq!(results.len(), 4);
    assert!(results[0].is_err());
    assert!(results[1..].iter().all(Result::is_ok));
    assert_eq!(passes[0].next_step(&backend), PassStep::Failed);
    // A failed draft row keeps its prior checkpoint.
    let failed = passes.remove(0);
    assert!(drafts[0].finish_draft_pass(failed).is_none());
    assert_eq!(drafts[0].latest_draft(), Some(&[31, 32, 33, 34, 0][..]));
    drive(&backend, &mut passes, 4);
    for (s, p) in drafts[1..].iter_mut().zip(passes) {
        assert!(s.finish_draft_pass(p).is_some());
    }

    let mut commit = session(&backend, 2, 8);
    let CommitStart::Pass(pass) = commit.begin_commit_pass().unwrap() else {
        panic!("unexpected promotion");
    };
    assert_eq!(commit.state(), SessionState::Committing);
    // Finishing an unfinished pass is rejected and fails the commit.
    assert!(commit.finish_commit_pass(pass).is_err());
    assert_eq!(commit.state(), SessionState::Failed);

    let mut abandoned = session(&backend, 2, 8);
    assert!(matches!(
        abandoned.begin_commit_pass().unwrap(),
        CommitStart::Pass(_)
    ));
    abandoned.abort_commit_pass();
    assert_eq!(abandoned.state(), SessionState::Failed);
}

#[test]
fn commit_pass_promotes_eos_checkpoint_without_inference() {
    let backend = backend(4);
    let mut s = session(&backend, 2, 8);
    let draft = s.run_draft().unwrap();
    assert!(draft.reached_eos);
    let verify_calls = backend.metrics().verify_calls.load(Ordering::Relaxed);
    match s.begin_commit_pass().unwrap() {
        CommitStart::Promoted(result) => {
            assert!(result.was_promoted);
            assert_eq!(result.tokens, draft.tokens);
        }
        CommitStart::Pass(_) => panic!("expected promotion"),
    }
    assert_eq!(s.state(), SessionState::Finalized);
    assert_eq!(
        backend.metrics().verify_calls.load(Ordering::Relaxed),
        verify_calls
    );
    assert!(s.begin_draft_pass().is_err());
}
