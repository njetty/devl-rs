//! Recording wrapper around `NemotronTranscribeBackend` for session tests.
//!
//! A `DevlSession` owns its decoder states, so the rollbacks it requests are not visible from
//! its public API. [`Probe`] forwards every call, including the stop predicate, and records the
//! verifications, the rollbacks (with the number of generated positions held before each), and
//! the decode steps.

#![allow(dead_code)]

use std::cell::RefCell;

use devl_candle::nemotron_transcribe::{
    NemotronAudioEncoding, NemotronDecodeState, NemotronError, NemotronTranscribeBackend,
};
use devl_core::{DevlBackend, StepOutput, TokenId, VerifyOutput};

/// One `verify_draft` call.
#[derive(Debug, Clone)]
pub struct VerifyRecord {
    /// Draft passed in.
    pub draft: Vec<TokenId>,
    /// Greedy argmax at each verified position.
    pub argmax: Vec<TokenId>,
    /// Generated positions held by the state after the call (`k - 1` for `k > 0`).
    pub fed: usize,
    /// Top-2 logit margin of each verified row, when the backend returns logits.
    pub margins: Option<Vec<f32>>,
    /// `logit[argmax] - logit[draft[i]]` of each row with a draft id, when logits are returned.
    pub draft_gaps: Option<Vec<f32>>,
}

impl VerifyRecord {
    /// Longest prefix of the draft equal to the argmax tokens.
    pub fn accepted(&self) -> usize {
        self.draft
            .iter()
            .zip(&self.argmax)
            .take_while(|(d, a)| d == a)
            .count()
    }

    /// Whether some draft token was rejected.
    pub fn mismatched(&self) -> bool {
        self.accepted() < self.draft.len()
    }
}

/// One `rollback_kv` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RollbackRecord {
    /// Generated positions held before the call.
    pub held: usize,
    /// Requested `accepted_len`.
    pub accepted_len: usize,
}

impl RollbackRecord {
    /// Whether the call rebuilt the state by replaying at least one retained input.
    pub fn replayed(&self) -> bool {
        self.accepted_len > 0 && self.accepted_len < self.held
    }
}

/// Log of the calls seen by a [`Probe`].
#[derive(Debug, Default, Clone)]
pub struct Log {
    /// Samples of each `encode_audio` call.
    pub encodes: Vec<usize>,
    /// `verify_draft` calls in order.
    pub verifies: Vec<VerifyRecord>,
    /// `rollback_kv` calls in order.
    pub rollbacks: Vec<RollbackRecord>,
    /// Number of `decode_step` calls.
    pub decode_steps: usize,
}

impl Log {
    /// Verify calls whose nonempty draft was rejected in part.
    pub fn mismatches(&self) -> usize {
        self.verifies.iter().filter(|v| v.mismatched()).count()
    }

    /// Rollbacks that replayed retained inputs.
    pub fn replayed_rollbacks(&self) -> usize {
        self.rollbacks.iter().filter(|r| r.replayed()).count()
    }

    /// Rollbacks that discarded generated positions (any truncation).
    pub fn truncating_rollbacks(&self) -> usize {
        self.rollbacks
            .iter()
            .filter(|r| r.accepted_len < r.held)
            .count()
    }
}

/// Largest minus second-largest value of a logit row.
pub fn top_two_margin(row: &[f32]) -> f32 {
    let mut top = [f32::NEG_INFINITY; 2];
    for &x in row {
        if x > top[0] {
            top = [x, top[0]];
        } else if x > top[1] {
            top[1] = x;
        }
    }
    top[0] - top[1]
}

/// Recording wrapper around a [`NemotronTranscribeBackend`].
pub struct Probe<'a> {
    inner: &'a NemotronTranscribeBackend,
    log: RefCell<Log>,
}

impl<'a> Probe<'a> {
    /// Wraps `inner` with an empty log.
    pub fn new(inner: &'a NemotronTranscribeBackend) -> Self {
        Self {
            inner,
            log: RefCell::new(Log::default()),
        }
    }

    /// Copy of the log so far.
    pub fn log(&self) -> Log {
        self.log.borrow().clone()
    }
}

impl DevlBackend for Probe<'_> {
    type Error = NemotronError;
    type AudioEncoding = NemotronAudioEncoding;
    type KvCache = NemotronDecodeState;

    fn eos_token(&self) -> TokenId {
        self.inner.eos_token()
    }

    fn is_eos_token(&self, token: TokenId) -> bool {
        self.inner.is_eos_token(token)
    }

    fn sample_rate_hz(&self) -> u32 {
        self.inner.sample_rate_hz()
    }

    fn new_kv_cache(&self) -> Result<Self::KvCache, Self::Error> {
        self.inner.new_kv_cache()
    }

    fn encode_audio(
        &self,
        pcm: &[f32],
        prior: Option<&Self::AudioEncoding>,
    ) -> Result<Self::AudioEncoding, Self::Error> {
        let enc = self.inner.encode_audio(pcm, prior)?;
        self.log.borrow_mut().encodes.push(pcm.len());
        Ok(enc)
    }

    fn verify_draft(
        &self,
        encoding: &Self::AudioEncoding,
        kv: &mut Self::KvCache,
        draft: &[TokenId],
    ) -> Result<VerifyOutput, Self::Error> {
        let out = self.inner.verify_draft(encoding, kv, draft)?;
        let margins = out
            .logits
            .as_ref()
            .map(|rows| rows.iter().map(|r| top_two_margin(r)).collect());
        let draft_gaps = out.logits.as_ref().map(|rows| {
            rows.iter()
                .zip(draft)
                .zip(&out.argmax_tokens)
                .map(|((r, &d), &a)| r[a as usize] - r[d as usize])
                .collect()
        });
        self.log.borrow_mut().verifies.push(VerifyRecord {
            draft: draft.to_vec(),
            argmax: out.argmax_tokens.clone(),
            fed: kv.generated_len(),
            margins,
            draft_gaps,
        });
        Ok(out)
    }

    fn rollback_kv(&self, kv: &mut Self::KvCache, accepted_len: usize) -> Result<(), Self::Error> {
        let held = kv.generated_len();
        self.inner.rollback_kv(kv, accepted_len)?;
        self.log
            .borrow_mut()
            .rollbacks
            .push(RollbackRecord { held, accepted_len });
        Ok(())
    }

    fn decode_step(
        &self,
        encoding: &Self::AudioEncoding,
        kv: &mut Self::KvCache,
        input_token: TokenId,
    ) -> Result<StepOutput, Self::Error> {
        self.log.borrow_mut().decode_steps += 1;
        self.inner.decode_step(encoding, kv, input_token)
    }
}
