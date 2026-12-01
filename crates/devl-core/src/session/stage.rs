//! Stage-level pass execution for dispatchers that yield between model calls.
//!
//! A [`SessionPass`] holds one pass's working state detached from its session:
//! the audio encoding, the working KV cache, the capped prior draft, and the
//! verified prefix. [`run_pass_step`] issues exactly one model call for a FIFO
//! prefix of passes waiting on the same operation, so a dispatcher can check
//! priority, cancellation, and yield requests at every operation boundary.
//! Prefix matching, rollback, stop tokens, token limits, promotion, and result
//! accounting use the same core rules as the scalar session methods.

use crate::backend::{DecodeRow, TokenId, VerifyRow};

use super::batch::dispatch;
use super::{
    BatchError, CommitResult, DecodeProgress, DevlBackend, DevlError, DevlSession, DraftOutcome,
    SessionState, select_prefix,
};

/// Kind of pass held by a [`SessionPass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassKind {
    /// Speculative checkpoint draft. Errors leave the prior checkpoint intact.
    Draft,
    /// Final commit. Errors move the session to [`SessionState::Failed`].
    Commit,
}

/// Next model operation required by a [`SessionPass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassStep {
    /// Verify the capped prior draft on a fresh cache.
    Verify,
    /// Resume greedy decoding by one token.
    Decode,
    /// The pass reached a stop token or its token limit.
    Done,
    /// A model call or protocol check failed for this pass.
    Failed,
}

/// Outcome of [`DevlSession::begin_commit_pass`].
pub enum CommitStart<B: DevlBackend> {
    /// The checkpoint was promoted without inference. The session is finalized.
    Promoted(CommitResult),
    /// The commit requires model calls. The session stays in
    /// [`SessionState::Committing`] until the pass is finished or aborted.
    Pass(SessionPass<B>),
}

/// Working state of one draft or commit pass detached from its session.
///
/// A pass borrows nothing from its session, so a dispatcher can own the session
/// and the pass on one worker while other streams continue. Every model call for
/// a pass goes through [`run_pass_step`] with a backend that shares the
/// execution context that produced the pass's encoding and cache.
pub struct SessionPass<B: DevlBackend> {
    kind: PassKind,
    encoding: B::AudioEncoding,
    kv: B::KvCache,
    draft: Vec<TokenId>,
    max_tokens: usize,
    progress: Option<DecodeProgress>,
    failed: bool,
}

impl<B: DevlBackend> SessionPass<B> {
    /// Kind of this pass.
    pub fn kind(&self) -> PassKind {
        self.kind
    }

    /// Whether core has validated the verification output and selected a prefix.
    pub fn is_verified(&self) -> bool {
        self.progress.is_some()
    }

    /// Next model operation. `backend` decides stop tokens.
    pub fn next_step(&self, backend: &B) -> PassStep {
        if self.failed {
            return PassStep::Failed;
        }
        match &self.progress {
            None => PassStep::Verify,
            Some(progress) => match progress.next_seed(backend, self.max_tokens) {
                Some(_) => PassStep::Decode,
                None => PassStep::Done,
            },
        }
    }

    /// Tokens selected so far. Empty before verification.
    pub fn tokens(&self) -> &[TokenId] {
        self.progress.as_ref().map_or(&[], |p| &p.tokens)
    }
}

/// Run one model call for the leading passes that wait on the same operation.
///
/// The head pass selects the operation ([`PassStep::Verify`] or
/// [`PassStep::Decode`]). The candidates are the contiguous passes that wait on
/// it. The backend's `verify_batch_prefix` or `decode_batch_prefix` hook selects
/// the eligible prefix before any cache mutation, and one or zero runs the head
/// alone through the scalar method. Returns one result for each dispatched pass,
/// which is always a nonempty prefix of `passes` when the head is runnable, and
/// an empty vector otherwise. A failed pass reports [`PassStep::Failed`] and
/// must not be dispatched again.
///
/// The caller bounds the call by the length of `passes`, and is responsible for
/// supplying passes produced by sessions that share `backend`'s execution
/// context, model weights, device, and dtype.
pub fn run_pass_step<B: DevlBackend>(
    backend: &B,
    passes: &mut [&mut SessionPass<B>],
) -> Vec<Result<(), BatchError<B::Error>>> {
    let Some(head) = passes.first() else {
        return Vec::new();
    };
    let step = head.next_step(backend);
    if !matches!(step, PassStep::Verify | PassStep::Decode) {
        return Vec::new();
    }
    let candidates = passes
        .iter()
        .take_while(|pass| pass.next_step(backend) == step)
        .count();
    let selected = &mut passes[..candidates];

    let results = match step {
        PassStep::Verify => {
            let rows = selected.iter_mut().map(|pass| VerifyRow {
                encoding: &pass.encoding,
                kv: &mut pass.kv,
                draft: &pass.draft,
            });
            let outputs = dispatch(
                candidates,
                rows,
                |rows| backend.verify_batch_prefix(rows),
                |rows| backend.verify_batch(rows),
                |row| backend.verify_draft(row.encoding, row.kv, row.draft),
            );
            outputs
                .into_iter()
                .zip(selected.iter_mut())
                .map(|(output, pass)| {
                    let verify = output?;
                    let progress = select_prefix(backend, &pass.draft, &mut pass.kv, verify)?;
                    pass.progress = Some(progress);
                    Ok(())
                })
                .collect::<Vec<_>>()
        }
        _ => {
            let rows = selected.iter_mut().map(|pass| {
                let seed = pass
                    .progress
                    .as_ref()
                    .and_then(|p| p.next_seed(backend, pass.max_tokens))
                    .expect("decode candidate has a seed");
                DecodeRow {
                    encoding: &pass.encoding,
                    kv: &mut pass.kv,
                    input_token: seed,
                }
            });
            let outputs = dispatch(
                candidates,
                rows,
                |rows| backend.decode_batch_prefix(rows),
                |rows| backend.decode_batch(rows),
                |row| backend.decode_step(row.encoding, row.kv, row.input_token),
            );
            outputs
                .into_iter()
                .zip(selected.iter_mut())
                .map(|(output, pass)| {
                    let step = output?;
                    pass.progress
                        .as_mut()
                        .expect("verified")
                        .advance(step.token);
                    Ok(())
                })
                .collect()
        }
    };
    for (result, pass) in results.iter().zip(passes.iter_mut()) {
        if result.is_err() {
            pass.failed = true;
        }
    }
    results
}

impl<B: DevlBackend> DevlSession<B> {
    /// Encode the buffered audio and start a checkpoint draft pass.
    ///
    /// Valid in [`SessionState::Idle`] and [`SessionState::Drafting`]. The session
    /// is unchanged until [`Self::finish_draft_pass`], so a dropped or failed pass
    /// keeps the prior checkpoint.
    pub fn begin_draft_pass(&self) -> Result<SessionPass<B>, DevlError<B::Error>> {
        self.check_pass_state("run_draft")?;
        self.new_pass(PassKind::Draft)
    }

    /// Apply a draft pass to the session.
    ///
    /// A pass that reached a stop token or its token limit is
    /// [`DraftOutcome::Completed`]. A verified pass that stopped earlier, because
    /// the dispatcher retired it at an operation boundary, is
    /// [`DraftOutcome::Preempted`] and cannot enable checkpoint promotion.
    /// Returns `None` without changing the session when the pass failed, was not
    /// verified, or the session left the drafting states.
    pub fn finish_draft_pass(&mut self, pass: SessionPass<B>) -> Option<DraftOutcome> {
        let step = pass.next_step(&self.backend);
        if pass.kind != PassKind::Draft
            || self.check_pass_state("run_draft").is_err()
            || matches!(step, PassStep::Failed | PassStep::Verify)
        {
            return None;
        }
        let preempted = step != PassStep::Done;
        let progress = pass.progress.expect("verified");
        let result = self.finish_draft(pass.encoding, progress, preempted);
        Some(if preempted {
            DraftOutcome::Preempted(result)
        } else {
            DraftOutcome::Completed(result)
        })
    }

    /// Start a commit with stage-level execution.
    ///
    /// Valid in [`SessionState::Idle`] and [`SessionState::Drafting`]. Promotion
    /// follows [`Self::commit`]. Otherwise the session enters
    /// [`SessionState::Committing`] and the returned pass carries the encoding.
    /// An encoding or cache allocation error moves the session to
    /// [`SessionState::Failed`].
    pub fn begin_commit_pass(&mut self) -> Result<CommitStart<B>, DevlError<B::Error>> {
        if self.begin_commit()? {
            let result = self.final_result.clone().expect("promoted");
            return Ok(CommitStart::Promoted(result));
        }
        self.new_pass(PassKind::Commit)
            .map(CommitStart::Pass)
            .inspect_err(|_| self.state = SessionState::Failed)
    }

    /// Finalize a commit pass that reached [`PassStep::Done`].
    ///
    /// Any other pass, or a session outside [`SessionState::Committing`], is
    /// rejected with [`DevlError::InvalidState`] and the session moves to
    /// [`SessionState::Failed`] when it was committing.
    pub fn finish_commit_pass(
        &mut self,
        pass: SessionPass<B>,
    ) -> Result<&CommitResult, DevlError<B::Error>> {
        let rejected = DevlError::InvalidState {
            action: "finish_commit_pass",
            state: self.state,
        };
        if self.state != SessionState::Committing {
            return Err(rejected);
        }
        if pass.kind != PassKind::Commit || pass.next_step(&self.backend) != PassStep::Done {
            self.state = SessionState::Failed;
            return Err(rejected);
        }
        let progress = pass.progress.expect("verified");
        self.finish_commit(pass.encoding, progress);
        Ok(self.final_result.as_ref().expect("completed commit"))
    }

    /// Mark a commit whose pass failed or was abandoned as [`SessionState::Failed`].
    ///
    /// Has no effect outside [`SessionState::Committing`].
    pub fn abort_commit_pass(&mut self) {
        if self.state == SessionState::Committing {
            self.state = SessionState::Failed;
        }
    }

    fn new_pass(&self, kind: PassKind) -> Result<SessionPass<B>, DevlError<B::Error>> {
        let encoding = self.encode()?;
        let kv = self.backend.new_kv_cache()?;
        Ok(SessionPass {
            kind,
            encoding,
            kv,
            draft: self.capped_draft().to_vec(),
            max_tokens: self.config.max_tokens,
            progress: None,
            failed: false,
        })
    }
}

#[cfg(test)]
mod tests;
