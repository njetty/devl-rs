//! Replay rollback through the `DevlBackend` contract.
//!
//! `RecurrentBackend` is a deterministic toy decoder whose state cannot be
//! truncated: every token is folded into a single `u64`. Its `KvCache` is a
//! `ReplayHistory`, so `rollback_kv` must rebuild state by replay. The tests
//! check that verify, rollback, and resumed decoding reproduce offline greedy
//! decoding for zero, partial, and full acceptance, after repeated rollbacks,
//! and through `DevlSession`.

use std::convert::Infallible;
use std::num::NonZeroUsize;

use devl_core::{
    DevlBackend, DevlSession, ReplayError, ReplayHistory, SessionConfig, StepOutput, TokenId,
    VerifyOutput,
};

const EOS: TokenId = 0;
const VOCAB: u64 = 13;
const MAX_TOKENS: usize = 40;

/// Recurrent decoder state: folded hash plus generated position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct State {
    hash: u64,
    pos: usize,
}

/// Transition input recorded per position (stands in for cached SSM rows).
type Input = u64;

/// Encoded audio: a stable seed plus the number of samples.
#[derive(Debug, Clone, Copy)]
struct Encoding {
    seed: u64,
    samples: usize,
}

#[derive(Debug, thiserror::Error)]
enum ToyError {
    #[error("decode before verify_draft")]
    NotPrefilled,
    #[error(transparent)]
    Replay(#[from] ReplayError<Infallible>),
}

struct RecurrentBackend;

impl RecurrentBackend {
    fn prompt_state(enc: &Encoding) -> State {
        State {
            hash: enc.seed ^ 0xD1B5_4A32_D192_ED03,
            pos: 0,
        }
    }

    /// Greedy prediction from the current state. Positions before
    /// `samples / 400` do not depend on audio length, so drafts from shorter
    /// audio agree with the final pass on a prefix and then diverge. EOS is
    /// emitted at a length that grows with the audio.
    fn predict(enc: &Encoding, state: &State) -> TokenId {
        if state.pos >= 6 + enc.samples / 800 {
            return EOS;
        }
        let mut h = state.hash;
        if state.pos >= enc.samples / 400 {
            h ^= (enc.samples as u64).wrapping_mul(0xA24B_AED4_963E_E407);
        }
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (1 + (h >> 37) % (VOCAB - 1)) as TokenId
    }

    /// Input for feeding `token` at `state`.
    fn input(state: &State, token: TokenId) -> Input {
        u64::from(token).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ state.hash.rotate_right(9)
    }

    /// Order-sensitive recurrent update.
    fn apply(state: &State, input: Input) -> State {
        State {
            hash: state
                .hash
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(input)
                .rotate_left(23),
            pos: state.pos + 1,
        }
    }

    fn feed(state: &State, token: TokenId) -> (State, Input) {
        let input = Self::input(state, token);
        (Self::apply(state, input), input)
    }

    fn replay(state: &mut State, inputs: &[Input]) -> Result<(), Infallible> {
        for &input in inputs {
            *state = Self::apply(state, input);
        }
        Ok(())
    }

    /// Offline greedy decode: one token at a time from the prompt state.
    fn offline(enc: &Encoding, max_tokens: usize) -> Vec<TokenId> {
        let mut state = Self::prompt_state(enc);
        let mut out = Vec::new();
        loop {
            let token = Self::predict(enc, &state);
            out.push(token);
            if token == EOS || out.len() == max_tokens {
                return out;
            }
            state = Self::feed(&state, token).0;
        }
    }

    /// Offline state after feeding `tokens`.
    fn offline_state(enc: &Encoding, tokens: &[TokenId]) -> State {
        tokens
            .iter()
            .fold(Self::prompt_state(enc), |state, &t| Self::feed(&state, t).0)
    }
}

impl DevlBackend for RecurrentBackend {
    type Error = ToyError;
    type AudioEncoding = Encoding;
    type KvCache = Option<ReplayHistory<State, Input>>;

    fn eos_token(&self) -> TokenId {
        EOS
    }

    fn new_kv_cache(&self) -> Result<Self::KvCache, Self::Error> {
        Ok(None)
    }

    fn encode_audio(
        &self,
        pcm: &[f32],
        _prior: Option<&Self::AudioEncoding>,
    ) -> Result<Self::AudioEncoding, Self::Error> {
        // The seed ignores the samples so only the audio length matters.
        Ok(Encoding {
            seed: 0x5EED,
            samples: pcm.len(),
        })
    }

    fn verify_draft(
        &self,
        enc: &Self::AudioEncoding,
        kv: &mut Self::KvCache,
        draft: &[TokenId],
    ) -> Result<VerifyOutput, Self::Error> {
        let capacity = NonZeroUsize::new(MAX_TOKENS).unwrap();
        let history = kv.insert(ReplayHistory::new(Self::prompt_state(enc), capacity));
        let mut argmax = vec![Self::predict(enc, history.state())];
        let fed = &draft[..draft.len().saturating_sub(1)];
        history.extend(fed.len(), |start| {
            let mut state = *start;
            let mut inputs = Vec::with_capacity(fed.len());
            for &token in fed {
                let (next, input) = Self::feed(&state, token);
                state = next;
                inputs.push(input);
                argmax.push(Self::predict(enc, &state));
            }
            Ok::<_, Infallible>((state, inputs))
        })?;
        Ok(VerifyOutput {
            argmax_tokens: argmax,
            logits: None,
        })
    }

    fn rollback_kv(&self, kv: &mut Self::KvCache, accepted_len: usize) -> Result<(), Self::Error> {
        let history = kv.as_mut().ok_or(ToyError::NotPrefilled)?;
        history.rollback(accepted_len, Self::replay)?;
        Ok(())
    }

    fn decode_step(
        &self,
        enc: &Self::AudioEncoding,
        kv: &mut Self::KvCache,
        input_token: TokenId,
    ) -> Result<StepOutput, Self::Error> {
        let history = kv.as_mut().ok_or(ToyError::NotPrefilled)?;
        history.advance(|state| Ok::<_, Infallible>(Self::feed(state, input_token)))?;
        Ok(StepOutput {
            token: Self::predict(enc, history.state()),
            logits: None,
        })
    }
}

/// One verify-rollback-continue pass following `docs/ARCHITECTURE.md` (3),
/// returning the tokens, the accepted prefix length, and the cache.
fn run_pass(
    backend: &RecurrentBackend,
    enc: &Encoding,
    draft: &[TokenId],
) -> (Vec<TokenId>, usize, Option<ReplayHistory<State, Input>>) {
    let mut kv = backend.new_kv_cache().unwrap();
    let out = backend.verify_draft(enc, &mut kv, draft).unwrap();
    assert_eq!(out.argmax_tokens.len(), draft.len().max(1));
    let k = draft.len();
    let a = (0..k)
        .take_while(|&i| draft[i] == out.argmax_tokens[i])
        .count();
    let mut p = if k > 0 && a == k {
        draft.to_vec()
    } else {
        let mut p = draft[..a].to_vec();
        p.push(out.argmax_tokens[a]);
        p
    };
    backend.rollback_kv(&mut kv, p.len() - 1).unwrap();
    assert_eq!(
        *kv.as_ref().unwrap().state(),
        RecurrentBackend::offline_state(enc, &p[..p.len() - 1]),
        "state after rollback must equal offline state"
    );
    while *p.last().unwrap() != EOS && p.len() < MAX_TOKENS {
        let seed = *p.last().unwrap();
        p.push(backend.decode_step(enc, &mut kv, seed).unwrap().token);
    }
    (p, a, kv)
}

fn final_encoding() -> Encoding {
    Encoding {
        seed: 0x5EED,
        samples: 16_000,
    }
}

fn reference() -> Vec<TokenId> {
    let reference = RecurrentBackend::offline(&final_encoding(), MAX_TOKENS);
    assert!(
        reference.len() >= 6,
        "fixture must produce enough tokens to test partial acceptance: {reference:?}"
    );
    reference
}

/// A non-EOS token different from `token`.
fn wrong(token: TokenId) -> TokenId {
    1 + token % (VOCAB as TokenId - 1)
}

#[test]
fn zero_acceptance_recovers_and_continues() {
    let enc = final_encoding();
    let reference = reference();
    let draft = vec![wrong(reference[0]), reference[1], reference[2]];
    let (tokens, accepted, _) = run_pass(&RecurrentBackend, &enc, &draft);
    assert_eq!(accepted, 0);
    assert_eq!(tokens, reference);
}

#[test]
fn partial_acceptance_recovers_and_continues() {
    let enc = final_encoding();
    let reference = reference();
    for cut in 1..reference.len() - 1 {
        let mut draft = reference[..cut].to_vec();
        draft.push(wrong(reference[cut]));
        draft.extend_from_slice(&[3, 4, 5]);
        let (tokens, accepted, _) = run_pass(&RecurrentBackend, &enc, &draft);
        assert_eq!(accepted, cut);
        assert_eq!(tokens, reference, "cut {cut}");
    }
}

#[test]
fn full_acceptance_with_and_without_eos() {
    let enc = final_encoding();
    let reference = reference();

    // Whole reference: ends with EOS (or the token budget), no rollback replay.
    let (tokens, accepted, kv) = run_pass(&RecurrentBackend, &enc, &reference);
    assert_eq!(accepted, reference.len());
    assert_eq!(tokens, reference);
    assert_eq!(kv.unwrap().len(), reference.len() - 1);

    // Strict prefix without EOS: rollback keeps all but the seed, then decodes.
    let draft = &reference[..4];
    let (tokens, accepted, _) = run_pass(&RecurrentBackend, &enc, draft);
    assert_eq!(accepted, 4);
    assert_eq!(tokens, reference);
}

#[test]
fn empty_draft_decodes_from_prompt() {
    let (tokens, accepted, _) = run_pass(&RecurrentBackend, &final_encoding(), &[]);
    assert_eq!(accepted, 0);
    assert_eq!(tokens, reference());
}

#[test]
fn repeated_rollback_on_one_cache_stays_exact() {
    let backend = RecurrentBackend;
    let enc = final_encoding();
    let reference = reference();
    let (_, _, mut kv) = run_pass(&backend, &enc, &reference);
    let n = reference.len() - 1;

    for target in [n - 1, 2, n - 2, 0, 1] {
        backend.rollback_kv(&mut kv, target).unwrap();
        let history = kv.as_ref().unwrap();
        assert_eq!(history.len(), target);
        assert_eq!(
            *history.state(),
            RecurrentBackend::offline_state(&enc, &reference[..target])
        );

        // Feed a wrong token, then roll back over it: the stale branch must
        // not affect the next continuation.
        backend
            .decode_step(&enc, &mut kv, wrong(reference[target]))
            .unwrap();
        backend.rollback_kv(&mut kv, target).unwrap();

        let mut p = reference[..=target].to_vec();
        while *p.last().unwrap() != EOS && p.len() < MAX_TOKENS {
            let seed = *p.last().unwrap();
            p.push(backend.decode_step(&enc, &mut kv, seed).unwrap().token);
        }
        assert_eq!(p, reference, "target {target}");
    }

    // Rolling forward is rejected and leaves the cache usable.
    let len = kv.as_ref().unwrap().len();
    assert!(matches!(
        backend.rollback_kv(&mut kv, len + 1),
        Err(ToyError::Replay(ReplayError::BeyondEnd { .. }))
    ));
    assert_eq!(kv.as_ref().unwrap().len(), len);
}

#[test]
fn session_commits_match_offline_across_drafts() {
    for chunks in [
        vec![1_600, 1_600, 4_000, 8_800],
        vec![400, 400, 400, 14_800],
        vec![8_000, 8_000],
        vec![16_000],
    ] {
        let mut session = DevlSession::new(
            RecurrentBackend,
            SessionConfig {
                max_tokens: MAX_TOKENS,
                enable_checkpoint_promotion: true,
            },
        )
        .unwrap();
        let mut total = 0;
        let mut accepted_partial = false;
        for chunk in &chunks {
            total += chunk;
            session.push_audio(&vec![0.0; *chunk]).unwrap();
            let draft = session.run_draft().unwrap();
            let enc = Encoding {
                seed: 0x5EED,
                samples: total,
            };
            assert_eq!(draft.tokens, RecurrentBackend::offline(&enc, MAX_TOKENS));
            accepted_partial |=
                draft.accepted_prefix_len > 0 && draft.accepted_prefix_len < draft.prior_draft_len;
        }
        session.push_audio(&[0.0; 400]).unwrap();
        let result = session.commit().unwrap().clone();
        let enc = Encoding {
            seed: 0x5EED,
            samples: total + 400,
        };
        assert_eq!(result.tokens, RecurrentBackend::offline(&enc, MAX_TOKENS));
        assert!(!result.was_promoted);
        if chunks.len() > 2 {
            assert!(
                accepted_partial,
                "fixture should exercise partial acceptance for {chunks:?}"
            );
        }

        // Reset returns the session to a fresh pass on the same backend type.
        session.reset();
        session.push_audio(&vec![0.0; 16_000]).unwrap();
        assert_eq!(session.commit().unwrap().tokens, reference());
    }
}
