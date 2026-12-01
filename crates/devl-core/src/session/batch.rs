//! Synchronous execution of already selected session passes.

use std::{ops::ControlFlow, sync::Arc};

use thiserror::Error;

use crate::backend::{BatchResult, DecodeRow, TokenId, VerifyRow};

use super::{
    CommitResult, DecodeProgress, DevlBackend, DevlError, DevlSession, DraftResult, SessionState,
};

/// Failure returned for one session in a synchronous batch.
#[derive(Debug, Error)]
pub enum BatchError<E> {
    /// A session, protocol, or backend error with known row identity.
    #[error(transparent)]
    Row(#[from] DevlError<E>),
    /// A backend failure shared by all rows in a dispatch.
    #[error("shared batch backend failure: {0}")]
    Shared(#[source] Arc<E>),
    /// A batch response whose results cannot be routed to individual rows.
    #[error("batch returned {actual} results, expected {expected}")]
    InvalidResultCount {
        /// Number of dispatched rows.
        expected: usize,
        /// Number of results received.
        actual: usize,
    },
}

type RowResult<T, B> = Result<T, BatchError<<B as DevlBackend>::Error>>;

impl<B: DevlBackend + ?Sized> DevlSession<&B> {
    /// Run checkpoint drafts for independent sessions, returning results in input order.
    ///
    /// Each dispatch uses a compatible FIFO prefix of ready rows sharing the same
    /// backend reference, up to `max_batch_size`. Zero and one use complete scalar
    /// passes. Eligibility and scalar fallback are selected separately for verification
    /// and decode. Draft errors preserve the prior checkpoint and encoding.
    ///
    /// The caller selects and exclusively owns the sessions for the entire call.
    /// This method runs to completion without collection waits or preemption.
    pub fn run_draft_batch(
        sessions: &mut [&mut Self],
        max_batch_size: usize,
    ) -> Vec<Result<DraftResult, BatchError<B::Error>>> {
        if max_batch_size <= 1 {
            return sessions.iter_mut().map(|s| Ok(s.run_draft()?)).collect();
        }

        run_batch(
            sessions,
            max_batch_size,
            |session| match session.check_pass_state("run_draft") {
                Ok(()) => ControlFlow::Continue(()),
                Err(error) => ControlFlow::Break(Err(error.into())),
            },
            |session, outcome| {
                let (encoding, progress) = outcome?;
                Ok(session.finish_draft(encoding, progress, false))
            },
        )
    }

    /// Commit independent sessions, returning results in input order.
    ///
    /// Dispatch follows [`Self::run_draft_batch`]. Eligible checkpoints are promoted
    /// without inference. A failed pass transitions its session to
    /// [`SessionState::Failed`]. A rejected lifecycle operation leaves the state intact.
    pub fn commit_batch(
        sessions: &mut [&mut Self],
        max_batch_size: usize,
    ) -> Vec<Result<CommitResult, BatchError<B::Error>>> {
        if max_batch_size <= 1 {
            return sessions
                .iter_mut()
                .map(|s| Ok(s.commit()?.clone()))
                .collect();
        }

        run_batch(
            sessions,
            max_batch_size,
            |session| match session.begin_commit() {
                Ok(false) => ControlFlow::Continue(()),
                Ok(true) => {
                    ControlFlow::Break(Ok(session.final_result().expect("promoted").clone()))
                }
                Err(error) => ControlFlow::Break(Err(error.into())),
            },
            |session, outcome| match outcome {
                Ok((encoding, progress)) => {
                    session.finish_commit(encoding, progress);
                    Ok(session.final_result().expect("completed commit").clone())
                }
                Err(error) => {
                    session.state = SessionState::Failed;
                    Err(error)
                }
            },
        )
    }
}

struct Work<'a, 'b, B: DevlBackend + ?Sized> {
    index: usize,
    session: &'a mut DevlSession<&'b B>,
    encoding: B::AudioEncoding,
    kv: B::KvCache,
    progress: Option<DecodeProgress>,
}

impl<B: DevlBackend + ?Sized> Work<'_, '_, B> {
    fn next_seed(&self) -> Option<TokenId> {
        self.progress
            .as_ref()
            .expect("verified")
            .next_seed(&self.session.backend, self.session.config.max_tokens)
    }
}

fn run_batch<B: DevlBackend + ?Sized, T>(
    sessions: &mut [&mut DevlSession<&B>],
    limit: usize,
    prepare: impl Fn(&mut DevlSession<&B>) -> ControlFlow<RowResult<T, B>>,
    finish: impl Fn(
        &mut DevlSession<&B>,
        RowResult<(B::AudioEncoding, DecodeProgress), B>,
    ) -> RowResult<T, B>,
) -> Vec<RowResult<T, B>> {
    let mut results: Vec<_> = (0..sessions.len()).map(|_| None).collect();
    let mut work = Vec::new();
    for (index, session) in sessions.iter_mut().enumerate() {
        if let ControlFlow::Break(result) = prepare(session) {
            results[index] = Some(result);
            continue;
        }

        let prepared = (|| {
            let encoding = session.encode()?;
            let kv = session.backend.new_kv_cache().map_err(DevlError::from)?;
            Ok((encoding, kv))
        })();
        match prepared {
            Ok((encoding, kv)) => work.push(Work {
                index,
                session,
                encoding,
                kv,
                progress: None,
            }),
            Err(error) => results[index] = Some(finish(session, Err(error))),
        }
    }

    let mut pending = work.into_iter();
    let mut active = Vec::new();
    while !pending.as_slice().is_empty() {
        let backend = pending.as_slice()[0].session.backend;
        let candidates = candidate_prefix(
            backend,
            pending.as_slice().iter().map(|row| row.session.backend),
            limit,
        );
        let rows = pending.as_mut_slice()[..candidates]
            .iter_mut()
            .map(|row| VerifyRow {
                encoding: &row.encoding,
                kv: &mut row.kv,
                draft: row.session.capped_draft(),
            });
        let outputs = dispatch(
            candidates,
            rows,
            |rows| backend.verify_batch_prefix(rows),
            |rows| backend.verify_batch(rows),
            |row| backend.verify_draft(row.encoding, row.kv, row.draft),
        );
        for (output, mut row) in outputs.into_iter().zip(pending.by_ref()) {
            match output
                .and_then(|verify| Ok(row.session.apply_verification(&mut row.kv, verify)?))
            {
                Ok(progress) => {
                    row.progress = Some(progress);
                    active.push(row);
                }
                Err(error) => results[row.index] = Some(finish(row.session, Err(error))),
            }
        }
    }

    while !active.is_empty() {
        let mut ready = Vec::with_capacity(active.len());
        for row in active.drain(..) {
            if let Some(seed) = row.next_seed() {
                ready.push((row, seed));
            } else {
                results[row.index] = Some(finish(
                    row.session,
                    Ok((row.encoding, row.progress.expect("verified"))),
                ));
            }
        }

        let mut pending = ready.into_iter();
        while !pending.as_slice().is_empty() {
            let backend = pending.as_slice()[0].0.session.backend;
            let candidates = candidate_prefix(
                backend,
                pending
                    .as_slice()
                    .iter()
                    .map(|(row, _)| row.session.backend),
                limit,
            );
            let rows = pending.as_mut_slice()[..candidates]
                .iter_mut()
                .map(|(row, seed)| DecodeRow {
                    encoding: &row.encoding,
                    kv: &mut row.kv,
                    input_token: *seed,
                });
            let outputs = dispatch(
                candidates,
                rows,
                |rows| backend.decode_batch_prefix(rows),
                |rows| backend.decode_batch(rows),
                |row| backend.decode_step(row.encoding, row.kv, row.input_token),
            );
            for (output, (mut row, _)) in outputs.into_iter().zip(pending.by_ref()) {
                match output {
                    Ok(step) => {
                        row.progress.as_mut().expect("verified").advance(step.token);
                        active.push(row);
                    }
                    Err(error) => results[row.index] = Some(finish(row.session, Err(error))),
                }
            }
        }
    }

    results
        .into_iter()
        .map(|result| result.expect("all rows retired"))
        .collect()
}

fn candidate_prefix<'a, B: ?Sized + 'a>(
    backend: &B,
    contexts: impl Iterator<Item = &'a B>,
    limit: usize,
) -> usize {
    contexts
        .take(limit)
        .take_while(|context| std::ptr::eq(backend, *context))
        .count()
}

pub(super) fn dispatch<R, T, E>(
    candidates: usize,
    mut rows: impl Iterator<Item = R>,
    prefix: impl FnOnce(&[R]) -> usize,
    execute: impl FnOnce(&mut [R]) -> BatchResult<T, E>,
    scalar: impl FnOnce(R) -> Result<T, E>,
) -> Vec<Result<T, BatchError<E>>> {
    let scalar_result =
        |row| vec![scalar(row).map_err(|error| BatchError::Row(DevlError::Backend(error)))];
    if candidates == 1 {
        return scalar_result(rows.next().expect("one candidate"));
    }

    let mut rows: Vec<_> = rows.collect();
    let count = prefix(&rows).min(rows.len());
    if count <= 1 {
        return scalar_result(rows.remove(0));
    }

    match execute(&mut rows[..count]) {
        Ok(outputs) if outputs.len() == count => outputs
            .into_iter()
            .map(|output| output.map_err(|error| BatchError::Row(DevlError::Backend(error))))
            .collect(),
        Ok(outputs) => (0..count)
            .map(|_| {
                Err(BatchError::InvalidResultCount {
                    expected: count,
                    actual: outputs.len(),
                })
            })
            .collect(),
        Err(error) => {
            let shared = Arc::new(error);
            (0..count)
                .map(|_| Err(BatchError::Shared(Arc::clone(&shared))))
                .collect()
        }
    }
}

#[cfg(test)]
mod tests;
