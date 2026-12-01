use std::cell::{Cell, RefCell};

use crate::mock::{MockAudioEncoding, MockBackend, MockError, MockKvCache};
use crate::{SessionConfig, StepOutput, VerifyOutput};

use super::*;

#[derive(Clone, Copy)]
enum Fault {
    Verify,
    MalformedVerify,
    Rollback,
    Decode,
    SharedVerify,
    WrongDecodeCount,
}

type Verify<'a> = VerifyRow<'a, MockAudioEncoding, MockKvCache>;
type Decode<'a> = DecodeRow<'a, MockAudioEncoding, MockKvCache>;

struct Backend {
    scalar: MockBackend,
    fault: Cell<Option<Fault>>,
    verify_groups: RefCell<Vec<Vec<usize>>>,
    decode_groups: RefCell<Vec<Vec<usize>>>,
    reuse: RefCell<Vec<(usize, Option<usize>)>>,
}

fn injected(stage: &'static str) -> MockError {
    MockError::Injected { stage }
}

impl DevlBackend for Backend {
    type Error = MockError;
    type AudioEncoding = MockAudioEncoding;
    type KvCache = MockKvCache;

    fn eos_token(&self) -> TokenId {
        0
    }

    fn is_eos_token(&self, token: TokenId) -> bool {
        matches!(token, 0 | 99)
    }

    fn new_kv_cache(&self) -> Result<MockKvCache, MockError> {
        self.scalar.new_kv_cache()
    }

    fn encode_audio(
        &self,
        pcm: &[f32],
        prior: Option<&MockAudioEncoding>,
    ) -> Result<MockAudioEncoding, MockError> {
        self.reuse
            .borrow_mut()
            .push((pcm.len(), prior.map(|p| p.audio_len)));
        self.scalar.encode_audio(pcm, prior)
    }

    fn verify_draft(
        &self,
        encoding: &MockAudioEncoding,
        kv: &mut MockKvCache,
        draft: &[TokenId],
    ) -> Result<VerifyOutput, MockError> {
        let output = self.scalar.verify_draft(encoding, kv, draft)?;
        // Make the logical prompt distinct for each stream, even with common model weights.
        kv.prompt_len = encoding.audio_len;
        if encoding.audio_len == 1 {
            match self.fault.get() {
                Some(Fault::Verify) => return Err(injected("verify")),
                Some(Fault::MalformedVerify) => {
                    return Ok(VerifyOutput {
                        argmax_tokens: vec![],
                        logits: None,
                    });
                }
                _ => {}
            }
        }
        Ok(output)
    }

    fn rollback_kv(&self, kv: &mut MockKvCache, accepted: usize) -> Result<(), MockError> {
        self.scalar.rollback_kv(kv, accepted)?;
        if kv.prompt_len == 1 && matches!(self.fault.get(), Some(Fault::Rollback)) {
            return Err(injected("rollback"));
        }
        Ok(())
    }

    fn decode_step(
        &self,
        encoding: &MockAudioEncoding,
        kv: &mut MockKvCache,
        token: TokenId,
    ) -> Result<StepOutput, MockError> {
        assert_eq!(kv.prompt_len, encoding.audio_len);
        let step = self.scalar.decode_step(encoding, kv, token)?;
        if encoding.audio_len == 1 && matches!(self.fault.get(), Some(Fault::Decode)) {
            return Err(injected("decode"));
        }
        Ok(step)
    }

    fn verify_batch_prefix(&self, rows: &[Verify<'_>]) -> usize {
        // A shape the test backend cannot batch splits the FIFO prefix.
        rows.iter()
            .take_while(|r| r.encoding.audio_len != 4)
            .count()
    }

    fn verify_batch(&self, rows: &mut [Verify<'_>]) -> BatchResult<VerifyOutput, MockError> {
        self.verify_groups
            .borrow_mut()
            .push(rows.iter().map(|r| r.encoding.audio_len).collect());
        // Simulate backend packing in reverse order and routing results back by position.
        let mut outputs: Vec<_> = rows
            .iter_mut()
            .rev()
            .map(|r| self.verify_draft(r.encoding, r.kv, r.draft))
            .collect();
        outputs.reverse();
        if matches!(self.fault.get(), Some(Fault::SharedVerify)) {
            return Err(injected("shared verify"));
        }
        Ok(outputs)
    }

    fn decode_batch_prefix(&self, rows: &[Decode<'_>]) -> usize {
        rows.len()
    }

    fn decode_batch(&self, rows: &mut [Decode<'_>]) -> BatchResult<StepOutput, MockError> {
        self.decode_groups
            .borrow_mut()
            .push(rows.iter().map(|r| r.encoding.audio_len).collect());
        let mut outputs: Vec<_> = rows
            .iter_mut()
            .map(|r| self.decode_step(r.encoding, r.kv, r.input_token))
            .collect();
        if matches!(self.fault.get(), Some(Fault::WrongDecodeCount)) {
            outputs.pop();
        }
        Ok(outputs)
    }
}

fn backend() -> Backend {
    Backend {
        scalar: MockBackend::with_transcripts([
            (1, vec![11, 12, 13, 0]),
            (2, vec![21, 99, 23, 0]),
            (3, vec![31, 32, 33, 34, 0]),
            (4, vec![41, 0]),
            (5, vec![51, 52, 0]),
        ]),
        fault: Cell::new(None),
        verify_groups: RefCell::default(),
        decode_groups: RefCell::default(),
        reuse: RefCell::default(),
    }
}

fn session<B: DevlBackend>(backend: B, len: usize, max_tokens: usize) -> DevlSession<B> {
    let mut session = DevlSession::new(
        backend,
        SessionConfig {
            max_tokens,
            enable_checkpoint_promotion: true,
        },
    )
    .unwrap();
    session.push_audio(&vec![0.0; len]).unwrap();
    session
}

#[test]
fn batch_matches_scalar_with_mixed_prefixes_and_stop_tokens() {
    let backend = backend();
    let backend = &backend; // Exercise capability forwarding through a reference wrapper.
    let inputs = [
        (3, 4, vec![31, 32, 33, 34, 0]), // Capped complete match.
        (1, 8, vec![11, 999, 998, 997]), // Roll back rejected KV before resuming.
        (2, 8, vec![21, 99, 23]),        // Alternate EOS inside matching prefix.
        (4, 8, vec![999]),               // Ineligible verification, zero match.
        (5, 8, vec![]),                  // Empty draft.
    ];
    let make_sessions = || {
        inputs
            .iter()
            .map(|(len, cap, draft)| {
                let mut session = session(&backend, *len, *cap);
                session.seed_draft_for_test(draft.clone(), 0);
                session
            })
            .collect::<Vec<_>>()
    };
    let expected: Vec<_> = make_sessions()
        .iter_mut()
        .map(|s| s.run_draft().unwrap())
        .collect();
    let mut sessions = make_sessions();
    let mut rows: Vec<_> = sessions.iter_mut().collect();
    let actual = DevlSession::run_draft_batch(&mut rows, 3)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(*backend.verify_groups.borrow(), [vec![3, 1, 2]]);
    assert_eq!(*backend.decode_groups.borrow(), [vec![1, 4, 5], vec![1, 5]]);
    assert_eq!(
        actual
            .iter()
            .map(|r| r.accepted_prefix_len)
            .collect::<Vec<_>>(),
        [4, 1, 2, 0, 0]
    );
    for (result, (len, cap, _)) in actual.iter().zip(inputs) {
        let mut offline = backend
            .scalar
            .reference_offline_decode(&vec![0.0; len], cap);
        if let Some(stop) = offline
            .iter()
            .position(|&token| backend.is_eos_token(token))
        {
            offline.truncate(stop + 1);
        }
        assert_eq!(result.tokens, offline);
    }

    backend.verify_groups.borrow_mut().clear();
    backend.decode_groups.borrow_mut().clear();
    backend.reuse.borrow_mut().clear();
    let commits = DevlSession::commit_batch(&mut rows, 3);
    for (i, (commit, draft)) in commits.into_iter().zip(actual).enumerate() {
        let commit = commit.unwrap();
        assert_eq!(commit.tokens, draft.tokens);
        assert_eq!(commit.was_promoted, i != 0);
        assert_eq!(rows[i].state(), SessionState::Finalized);
    }
    assert_eq!(*backend.reuse.borrow(), [(3, Some(3))]);
    assert!(backend.verify_groups.borrow().is_empty());
    assert!(backend.decode_groups.borrow().is_empty());
}

#[test]
fn disabled_singleton_and_scalar_only_backends_use_scalar_paths() {
    let backend = backend();
    for limit in [0, 1] {
        backend.reuse.borrow_mut().clear();
        let mut a = session(&backend, 1, 8);
        let mut b = session(&backend, 5, 8);
        let results = DevlSession::commit_batch(&mut [&mut a, &mut b], limit);
        for (result, len) in results.into_iter().zip([1, 5]) {
            assert_eq!(
                result.unwrap().tokens,
                backend.scalar.reference_offline_decode(&vec![0.0; len], 8)
            );
        }
        assert!(backend.verify_groups.borrow().is_empty());
        assert!(backend.decode_groups.borrow().is_empty());
    }

    // A mixed set of independently owned backend contexts cannot share a call.
    let other = self::backend();
    let mut a = session(&backend, 1, 8);
    let mut b = session(&other, 5, 8);
    assert!(
        DevlSession::commit_batch(&mut [&mut a, &mut b], 8)
            .iter()
            .all(Result::is_ok)
    );
    assert!(backend.verify_groups.borrow().is_empty());
    assert!(other.verify_groups.borrow().is_empty());

    let mut a = session(&backend.scalar, 1, 8);
    let mut b = session(&backend.scalar, 5, 8);
    let expected = backend.scalar.reference_offline_decode(&[0.0], 8);
    let mut results = DevlSession::commit_batch(&mut [&mut a, &mut b], 8).into_iter();
    assert_eq!(results.next().unwrap().unwrap().tokens, expected);
    assert!(results.next().unwrap().is_ok());
}

#[test]
fn row_failure_preserves_previous_draft_and_encoding_and_isolates_peers() {
    for fault in [
        Fault::Verify,
        Fault::MalformedVerify,
        Fault::Rollback,
        Fault::Decode,
    ] {
        let backend = backend();
        let mut failed = session(&backend, 0, 8);
        let checkpoint = failed.run_draft().unwrap();
        failed.push_audio(&[0.0]).unwrap();
        let mut healthy = session(&backend, 5, 8);
        backend.fault.set(Some(fault));

        let [failure, success] = DevlSession::run_draft_batch(&mut [&mut failed, &mut healthy], 2)
            .try_into()
            .unwrap();
        if matches!(fault, Fault::MalformedVerify) {
            assert!(matches!(
                failure,
                Err(BatchError::Row(DevlError::InvalidVerifyOutput { .. }))
            ));
        } else {
            assert!(matches!(
                failure,
                Err(BatchError::Row(DevlError::Backend(_)))
            ));
        }
        assert_eq!(success.unwrap().tokens, [51, 52, 0]);
        assert_eq!(failed.latest_draft(), Some(checkpoint.tokens.as_slice()));
        assert_eq!(failed.state(), SessionState::Drafting);

        let mut healthy_commit = session(&backend, 5, 8);
        let [failure, success] =
            DevlSession::commit_batch(&mut [&mut failed, &mut healthy_commit], 2)
                .try_into()
                .unwrap();
        assert!(failure.is_err());
        assert_eq!(success.unwrap().tokens, [51, 52, 0]);
        assert_eq!(failed.state(), SessionState::Failed);
        assert!(failed.final_result().is_none());
        assert_eq!(failed.latest_draft(), Some(checkpoint.tokens.as_slice()));
        assert_eq!(
            backend
                .reuse
                .borrow()
                .iter()
                .filter(|&&(len, prior)| len == 1 && prior == Some(0))
                .count(),
            2
        );
    }
}

#[test]
fn shared_failure_invalidates_only_dispatched_rows_without_retry() {
    for fault in [Fault::SharedVerify, Fault::WrongDecodeCount] {
        let backend = backend();
        backend.fault.set(Some(fault));
        let mut a = session(&backend, 1, 8);
        let mut b = session(&backend, 5, 8);
        let mut healthy = session(&backend, 3, 8);
        let [first, second, success] =
            DevlSession::commit_batch(&mut [&mut a, &mut b, &mut healthy], 2)
                .try_into()
                .unwrap();
        match (fault, first, second) {
            (Fault::SharedVerify, Err(BatchError::Shared(a)), Err(BatchError::Shared(b))) => {
                assert!(Arc::ptr_eq(&a, &b))
            }
            (
                Fault::WrongDecodeCount,
                Err(BatchError::InvalidResultCount {
                    expected: 2,
                    actual: 1,
                }),
                Err(BatchError::InvalidResultCount {
                    expected: 2,
                    actual: 1,
                }),
            ) => {}
            _ => panic!("unexpected batch outcomes"),
        }
        assert_eq!(a.state(), SessionState::Failed);
        assert_eq!(b.state(), SessionState::Failed);
        assert_eq!(success.unwrap().tokens, [31, 32, 33, 34, 0]);
        assert_eq!(*backend.verify_groups.borrow(), [vec![1, 5]]);
        let groups = backend.decode_groups.borrow();
        if matches!(fault, Fault::SharedVerify) {
            assert!(groups.is_empty());
        } else {
            assert_eq!(*groups, [vec![1, 5]]);
        }
    }
}
