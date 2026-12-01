//! Accepted-prefix state history for decoders whose state cannot be truncated.
//!
//! A transformer KV cache rolls back by truncation. A recurrent or state-space
//! layer folds every token into a fixed-size state, so the state after `m`
//! tokens cannot be recovered from the state after `n > m` tokens. A
//! [`ReplayHistory`] instead keeps:
//!
//! - a **checkpoint** state at the replay floor (normally the prompt boundary),
//! - the per-position **transition inputs** the backend recorded after it,
//! - the **current** state after every retained position.
//!
//! [`ReplayHistory::rollback`] rebuilds the state at any retained position by
//! replaying recorded inputs onto a copy of the checkpoint. This is the
//! replay rollback described in `docs/ARCHITECTURE.md` (8.7).
//!
//! The state type `S` and the input type `I` belong to the backend. `devl-core`
//! never inspects them and never runs a transition itself: every state change
//! goes through a closure supplied by the backend. A backend typically keeps a
//! `ReplayHistory` inside its [`DevlBackend::KvCache`](crate::DevlBackend::KvCache)
//! next to any truncatable attention KV and calls [`ReplayHistory::rollback`]
//! from [`DevlBackend::rollback_kv`](crate::DevlBackend::rollback_kv).
//!
//! # Indexing
//!
//! Positions count generated tokens after the prompt boundary, starting at
//! `0`, matching the `accepted_len` argument of `rollback_kv`. Input `i` is
//! the input of the transition that took the state from length `i` to length
//! `i + 1`. Rolling back to length `m` keeps inputs `floor..m`.
//!
//! # Bounds and retention
//!
//! - [`ReplayHistory::floor`] is the length of the checkpoint. It starts at
//!   `0` and only rises through an explicit [`ReplayHistory::fold`].
//! - [`ReplayHistory::len`] is the length of the current state.
//! - Positions `floor..=len` are reachable by rollback. Everything below
//!   `floor` is unreachable.
//! - At most [`ReplayHistory::capacity`] inputs are retained
//!   (`len - floor <= capacity`). A transition that would exceed it is
//!   rejected before the backend closure runs. Inputs are never evicted
//!   implicitly. The caller can drop inputs explicitly by rolling back, folding,
//!   rewinding, or resetting.
//!
//! For one DEVL pass, a capacity of `SessionConfig::max_tokens` is sufficient.
//!
//! # Failure behavior
//!
//! On a returned error the history retains its previous state, checkpoint,
//! and inputs, provided the backend honors the state isolation contract.
//! Bounds are checked before any backend closure runs. Replay only installs
//! the rebuilt state after the closure returns `Ok`.

use std::num::NonZeroUsize;

use thiserror::Error;

/// Errors returned by [`ReplayHistory`] operations.
///
/// `E` is the error type of the backend transition or replay closure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReplayError<E> {
    /// Appending positions would retain more inputs than the capacity allows.
    #[error(
        "appending {requested} positions exceeds replay capacity {capacity} ({retained} retained)"
    )]
    CapacityExceeded {
        /// Number of positions the caller tried to append.
        requested: usize,
        /// Number of inputs retained before the call.
        retained: usize,
        /// Maximum number of retained inputs.
        capacity: usize,
    },

    /// Appending positions would exceed the range of `usize`.
    #[error("replay position would exceed usize::MAX")]
    PositionOverflow,

    /// The requested length is greater than the current length.
    #[error("requested length {requested} is beyond the current length {len}")]
    BeyondEnd {
        /// Requested length.
        requested: usize,
        /// Current length.
        len: usize,
    },

    /// The requested length is below the replay floor and cannot be rebuilt.
    #[error("requested length {requested} is below the replay floor {floor}")]
    BelowFloor {
        /// Requested length.
        requested: usize,
        /// Length of the checkpoint state.
        floor: usize,
    },

    /// A multi-position transition returned a different number of inputs
    /// than it was asked to append.
    #[error("transition returned {actual} inputs, expected {expected}")]
    InputCountMismatch {
        /// Number of inputs requested.
        expected: usize,
        /// Number of inputs returned by the closure.
        actual: usize,
    },

    /// The backend transition or replay closure failed.
    #[error("replay transition failed: {0}")]
    Transition(#[source] E),
}

/// Checkpointed decoder state plus the transition inputs needed to rebuild
/// any retained accepted-prefix length. See the [module docs](self) for
/// indexing, bounds, and failure behavior.
///
/// `S` is the backend's decoder state (for example per-layer recurrent and
/// convolution states). It must be [`Clone`], because rollback replays onto a
/// copy of the checkpoint. `I` is the backend's per-position transition input
/// (for example the cached pre-convolution rows of each state-space layer).
///
/// State clones may share immutable storage. Transitions and replay must
/// leave existing states and recorded inputs untouched, including any storage
/// shared by a clone. Use new storage or copy-on-write for mutations. The
/// history cannot undo side effects in backend code.
///
/// ```
/// use std::convert::Infallible;
/// use std::num::NonZeroUsize;
///
/// use devl_core::ReplayHistory;
///
/// // Toy recurrence: the state is a running polynomial hash of the inputs.
/// fn apply(state: u64, input: u64) -> u64 {
///     state.wrapping_mul(31).wrapping_add(input)
/// }
/// fn replay(state: &mut u64, inputs: &[u64]) -> Result<(), Infallible> {
///     for &input in inputs {
///         *state = apply(*state, input);
///     }
///     Ok(())
/// }
///
/// let mut history = ReplayHistory::new(1u64, NonZeroUsize::new(8).unwrap());
/// for input in [5u64, 6, 7] {
///     history.advance(|s| Ok::<_, Infallible>((apply(*s, input), input)))?;
/// }
///
/// // Keep two accepted positions, then continue on a different branch.
/// history.rollback(2, replay)?;
/// assert_eq!(*history.state(), apply(apply(1, 5), 6));
/// history.advance(|s| Ok::<_, Infallible>((apply(*s, 9), 9)))?;
/// assert_eq!(history.inputs(), &[5, 6, 9]);
/// # Ok::<(), devl_core::ReplayError<Infallible>>(())
/// ```
#[derive(Debug, Clone)]
pub struct ReplayHistory<S, I> {
    checkpoint: S,
    floor: usize,
    inputs: Vec<I>,
    current: S,
    capacity: NonZeroUsize,
}

impl<S: Clone, I> ReplayHistory<S, I> {
    /// Creates a history whose checkpoint and current state are `state` at
    /// length `0` (the prompt boundary), retaining at most `capacity` inputs.
    pub fn new(state: S, capacity: NonZeroUsize) -> Self {
        Self {
            checkpoint: state.clone(),
            floor: 0,
            inputs: Vec::new(),
            current: state,
            capacity,
        }
    }

    /// Length of the current state: generated positions applied since the
    /// prompt boundary, including those folded into the checkpoint.
    pub fn len(&self) -> usize {
        self.floor + self.inputs.len()
    }

    /// Whether no position has been applied since the prompt boundary.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Length of the checkpoint state. Rollback cannot go below it.
    pub fn floor(&self) -> usize {
        self.floor
    }

    /// Maximum number of retained inputs (`len() - floor()`).
    pub fn capacity(&self) -> usize {
        self.capacity.get()
    }

    /// Number of positions that can be appended within the retention and index limits.
    pub fn remaining_capacity(&self) -> usize {
        (self.capacity.get() - self.inputs.len()).min(usize::MAX - self.len())
    }

    /// Decoder state after [`len`](Self::len) positions.
    pub fn state(&self) -> &S {
        &self.current
    }

    /// Decoder state at [`floor`](Self::floor).
    pub fn checkpoint_state(&self) -> &S {
        &self.checkpoint
    }

    /// Retained inputs. Element `j` is the input of position `floor() + j`.
    pub fn inputs(&self) -> &[I] {
        &self.inputs
    }

    /// Applies one position.
    ///
    /// `transition` receives the current state and returns the next state and
    /// the input to record for this position. The capacity is checked first;
    /// on any error the history is unchanged.
    pub fn advance<E>(
        &mut self,
        transition: impl FnOnce(&S) -> Result<(S, I), E>,
    ) -> Result<(), ReplayError<E>> {
        self.check_capacity(1)?;
        let (next, input) = transition(&self.current).map_err(ReplayError::Transition)?;
        self.current = next;
        self.inputs.push(input);
        Ok(())
    }

    /// Applies `count` positions in one backend call (for example a parallel
    /// verification pass).
    ///
    /// `transition` receives the current state and must return the state after
    /// all `count` positions and exactly `count` inputs, in position order. The
    /// capacity is checked before the closure runs. A `count` of `0` is a no-op
    /// and does not call the closure. On any error the history is unchanged.
    pub fn extend<E>(
        &mut self,
        count: usize,
        transition: impl FnOnce(&S) -> Result<(S, Vec<I>), E>,
    ) -> Result<(), ReplayError<E>> {
        if count == 0 {
            return Ok(());
        }
        self.check_capacity(count)?;
        let (next, inputs) = transition(&self.current).map_err(ReplayError::Transition)?;
        if inputs.len() != count {
            return Err(ReplayError::InputCountMismatch {
                expected: count,
                actual: inputs.len(),
            });
        }
        self.current = next;
        self.inputs.extend(inputs);
        Ok(())
    }

    /// Rolls the current state back to length `len` and drops the inputs of
    /// positions `len..`.
    ///
    /// `floor() <= len <= self.len()` is required. When `len == self.len()`
    /// nothing changes. When `len == floor()` the checkpoint is copied without
    /// calling `replay`. Otherwise `replay` receives a copy of the checkpoint
    /// and the inputs of positions `floor()..len` (never empty) and must apply
    /// them in order. The result replaces the current state only if `replay`
    /// returns `Ok`; on any error the history is unchanged.
    ///
    /// Positions after `len` can then be appended again, possibly with
    /// different inputs.
    pub fn rollback<E>(
        &mut self,
        len: usize,
        replay: impl FnOnce(&mut S, &[I]) -> Result<(), E>,
    ) -> Result<(), ReplayError<E>> {
        self.check_reachable(len)?;
        if len == self.len() {
            return Ok(());
        }
        let keep = len - self.floor;
        self.current = self.rebuild(keep, replay)?;
        self.inputs.truncate(keep);
        Ok(())
    }

    /// Returns the current state to the checkpoint and drops every retained
    /// input. Equivalent to `rollback(floor(), ..)` and cannot fail.
    pub fn rewind(&mut self) {
        self.current = self.checkpoint.clone();
        self.inputs.clear();
    }

    /// Moves the checkpoint forward to length `len`, releasing the inputs of
    /// positions `floor()..len`.
    ///
    /// This is the only way the floor rises. Afterwards, rollback below `len`
    /// returns [`ReplayError::BelowFloor`]. The current state is not changed.
    ///
    /// `floor() <= len <= self.len()` is required. When `len == floor()`
    /// nothing changes. When `len == self.len()` the current state becomes
    /// the checkpoint without calling `replay`. Otherwise `replay` builds the
    /// new checkpoint as in [`rollback`](Self::rollback). On any error the
    /// history is unchanged.
    pub fn fold<E>(
        &mut self,
        len: usize,
        replay: impl FnOnce(&mut S, &[I]) -> Result<(), E>,
    ) -> Result<(), ReplayError<E>> {
        self.check_reachable(len)?;
        let keep = len - self.floor;
        if keep == 0 {
            return Ok(());
        }
        self.checkpoint = if len == self.len() {
            self.current.clone()
        } else {
            self.rebuild(keep, replay)?
        };
        self.inputs.drain(..keep);
        self.floor = len;
        Ok(())
    }

    /// Starts over from `state` at length `0`, dropping the checkpoint and
    /// all inputs. The capacity is kept.
    pub fn reset(&mut self, state: S) {
        self.checkpoint = state.clone();
        self.current = state;
        self.floor = 0;
        self.inputs.clear();
    }

    fn check_capacity<E>(&self, requested: usize) -> Result<(), ReplayError<E>> {
        if requested > usize::MAX - self.len() {
            return Err(ReplayError::PositionOverflow);
        }
        if requested > self.capacity.get() - self.inputs.len() {
            return Err(ReplayError::CapacityExceeded {
                requested,
                retained: self.inputs.len(),
                capacity: self.capacity.get(),
            });
        }
        Ok(())
    }

    fn check_reachable<E>(&self, len: usize) -> Result<(), ReplayError<E>> {
        if len > self.len() {
            return Err(ReplayError::BeyondEnd {
                requested: len,
                len: self.len(),
            });
        }
        if len < self.floor {
            return Err(ReplayError::BelowFloor {
                requested: len,
                floor: self.floor,
            });
        }
        Ok(())
    }

    /// State at `floor + keep`, built from a copy of the checkpoint.
    fn rebuild<E>(
        &self,
        keep: usize,
        replay: impl FnOnce(&mut S, &[I]) -> Result<(), E>,
    ) -> Result<S, ReplayError<E>> {
        let mut state = self.checkpoint.clone();
        if keep > 0 {
            replay(&mut state, &self.inputs[..keep]).map_err(ReplayError::Transition)?;
        }
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Order-sensitive toy transition: replaying inputs in a different order or
    /// from a different start gives a different state.
    fn apply(state: u64, input: u64) -> u64 {
        state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(input)
            .rotate_left(17)
    }

    /// Input recorded for feeding `token` at `state` (depends on both, like a
    /// lower-layer activation would).
    fn input_for(state: u64, token: u64) -> u64 {
        token.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (state >> 11)
    }

    fn step(state: &u64, token: u64) -> Result<(u64, u64), &'static str> {
        let input = input_for(*state, token);
        Ok((apply(*state, input), input))
    }

    fn replay(state: &mut u64, inputs: &[u64]) -> Result<(), &'static str> {
        for &input in inputs {
            *state = apply(*state, input);
        }
        Ok(())
    }

    fn fail_replay(_: &mut u64, _: &[u64]) -> Result<(), &'static str> {
        Err("replay failed")
    }

    /// Reference state after feeding `tokens` one at a time from `start`.
    fn reference(start: u64, tokens: &[u64]) -> u64 {
        tokens
            .iter()
            .fold(start, |state, &token| step(&state, token).unwrap().0)
    }

    fn cap(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn history_with(tokens: &[u64], capacity: usize) -> ReplayHistory<u64, u64> {
        let mut history = ReplayHistory::new(7, cap(capacity));
        for &token in tokens {
            history.advance(|s| step(s, token)).unwrap();
        }
        history
    }

    type Snapshot = (u64, u64, usize, Vec<u64>);

    fn snapshot(history: &ReplayHistory<u64, u64>) -> Snapshot {
        (
            *history.state(),
            *history.checkpoint_state(),
            history.floor(),
            history.inputs().to_vec(),
        )
    }

    #[test]
    fn new_history_is_empty_at_prompt_boundary() {
        let history: ReplayHistory<u64, u64> = ReplayHistory::new(7, cap(4));
        assert!(history.is_empty());
        assert_eq!(history.len(), 0);
        assert_eq!(history.floor(), 0);
        assert_eq!(history.capacity(), 4);
        assert_eq!(history.remaining_capacity(), 4);
        assert_eq!(*history.state(), 7);
        assert_eq!(*history.checkpoint_state(), 7);
    }

    #[test]
    fn rollback_recovers_every_retained_length() {
        let tokens = [3, 1, 4, 1, 5, 9];
        for target in 0..=tokens.len() {
            let mut history = history_with(&tokens, 8);
            history.rollback(target, replay).unwrap();
            assert_eq!(history.len(), target);
            assert_eq!(*history.state(), reference(7, &tokens[..target]));
            assert_eq!(history.inputs().len(), target);
        }
    }

    #[test]
    fn rollback_to_current_length_and_floor_do_not_call_replay() {
        let mut history = history_with(&[1, 2, 3], 4);
        let before = snapshot(&history);
        history.rollback(3, fail_replay).unwrap();
        assert_eq!(snapshot(&history), before);

        history.rollback(0, fail_replay).unwrap();
        assert_eq!(*history.state(), 7);
        assert!(history.inputs().is_empty());
    }

    #[test]
    fn repeated_rollback_drops_stale_suffix_and_allows_branching() {
        let mut history = history_with(&[10, 11, 12, 13, 14], 8);

        // Branch A: keep 3, continue with different tokens.
        history.rollback(3, replay).unwrap();
        history.advance(|s| step(s, 20)).unwrap();
        history.advance(|s| step(s, 21)).unwrap();
        assert_eq!(*history.state(), reference(7, &[10, 11, 12, 20, 21]));

        // Roll back into the new branch: the stale 13, 14 must be gone.
        history.rollback(4, replay).unwrap();
        assert_eq!(*history.state(), reference(7, &[10, 11, 12, 20]));
        let expected_inputs: Vec<u64> = {
            let mut s = 7;
            [10, 11, 12, 20]
                .iter()
                .map(|&t| {
                    let (next, input) = step(&s, t).unwrap();
                    s = next;
                    input
                })
                .collect()
        };
        assert_eq!(history.inputs(), expected_inputs.as_slice());

        // Branch B from an earlier position.
        history.rollback(1, replay).unwrap();
        history.advance(|s| step(s, 30)).unwrap();
        assert_eq!(*history.state(), reference(7, &[10, 30]));
        assert_eq!(history.len(), 2);
    }

    #[test]
    fn extend_matches_single_steps() {
        let tokens = [5u64, 6, 7, 8];
        let mut batched: ReplayHistory<u64, u64> = ReplayHistory::new(7, cap(4));
        batched
            .extend(tokens.len(), |start| {
                let mut state = *start;
                let mut inputs = Vec::new();
                for &token in &tokens {
                    let (next, input) = step(&state, token)?;
                    state = next;
                    inputs.push(input);
                }
                Ok::<_, &'static str>((state, inputs))
            })
            .unwrap();
        let stepped = history_with(&tokens, 4);
        assert_eq!(snapshot(&batched), snapshot(&stepped));
    }

    #[test]
    fn extend_zero_is_noop_without_calling_transition() {
        let mut history = history_with(&[1], 1);
        let before = snapshot(&history);
        history
            .extend(0, |_| -> Result<(u64, Vec<u64>), &'static str> {
                panic!("transition must not run")
            })
            .unwrap();
        assert_eq!(snapshot(&history), before);
    }

    #[test]
    fn capacity_is_enforced_without_eviction() {
        let mut history = history_with(&[1, 2, 3], 3);
        assert_eq!(history.remaining_capacity(), 0);
        let before = snapshot(&history);

        let err = history
            .advance(|_| -> Result<(u64, u64), &'static str> { panic!("must not run") })
            .unwrap_err();
        assert_eq!(
            err,
            ReplayError::CapacityExceeded {
                requested: 1,
                retained: 3,
                capacity: 3
            }
        );
        assert_eq!(snapshot(&history), before);

        // Every earlier length is still reachable.
        history.rollback(0, replay).unwrap();
        assert_eq!(*history.state(), 7);

        let mut history = history_with(&[1], 3);
        let err = history
            .extend(3, |_| -> Result<(u64, Vec<u64>), &'static str> {
                panic!("must not run")
            })
            .unwrap_err();
        assert_eq!(
            err,
            ReplayError::CapacityExceeded {
                requested: 3,
                retained: 1,
                capacity: 3
            }
        );
    }

    #[test]
    fn append_rejects_position_overflow_before_running_transition() {
        let mut history: ReplayHistory<u64, ()> = ReplayHistory::new(7, cap(4));
        history.floor = usize::MAX - 1;
        assert_eq!(history.remaining_capacity(), 1);
        history
            .advance(|s| Ok::<_, &'static str>((*s + 1, ())))
            .unwrap();
        assert_eq!(history.len(), usize::MAX);
        assert_eq!(history.remaining_capacity(), 0);
        assert_eq!(
            history.advance(|_| -> Result<(u64, ()), &'static str> { panic!("must not run") }),
            Err(ReplayError::PositionOverflow)
        );
        assert_eq!(*history.state(), 8);
        assert_eq!(history.inputs(), &[()]);
    }

    #[test]
    fn fold_raises_floor_and_frees_capacity() {
        let tokens = [1, 2, 3, 4];
        let mut history = history_with(&tokens, 4);
        history.fold(2, replay).unwrap();
        assert_eq!(history.floor(), 2);
        assert_eq!(history.len(), 4);
        assert_eq!(history.remaining_capacity(), 2);
        assert_eq!(*history.checkpoint_state(), reference(7, &tokens[..2]));
        assert_eq!(*history.state(), reference(7, &tokens));

        // Rollback above the floor still recovers exact state.
        history.rollback(3, replay).unwrap();
        assert_eq!(*history.state(), reference(7, &tokens[..3]));

        // Below the floor is rejected and changes nothing.
        let before = snapshot(&history);
        assert_eq!(
            history.rollback(1, replay).unwrap_err(),
            ReplayError::BelowFloor {
                requested: 1,
                floor: 2
            }
        );
        assert_eq!(snapshot(&history), before);

        // Freed capacity allows further steps.
        history.advance(|s| step(s, 9)).unwrap();
        history.advance(|s| step(s, 9)).unwrap();
        history.advance(|s| step(s, 9)).unwrap();
        assert_eq!(*history.state(), reference(7, &[1, 2, 3, 9, 9, 9]));
        assert_eq!(history.len(), 6);
    }

    #[test]
    fn fold_to_current_length_uses_current_state() {
        let mut history = history_with(&[1, 2], 2);
        history.fold(2, fail_replay).unwrap();
        assert_eq!(history.floor(), 2);
        assert!(history.inputs().is_empty());
        assert_eq!(*history.checkpoint_state(), *history.state());

        // Folding to the floor is a no-op.
        let before = snapshot(&history);
        history.fold(2, fail_replay).unwrap();
        assert_eq!(snapshot(&history), before);
    }

    #[test]
    fn out_of_range_lengths_are_rejected_without_change() {
        let mut history = history_with(&[1, 2, 3], 4);
        let before = snapshot(&history);
        assert_eq!(
            history.rollback(4, replay).unwrap_err(),
            ReplayError::BeyondEnd {
                requested: 4,
                len: 3
            }
        );
        assert_eq!(
            history.fold(4, replay).unwrap_err(),
            ReplayError::BeyondEnd {
                requested: 4,
                len: 3
            }
        );
        assert_eq!(snapshot(&history), before);

        history.fold(2, replay).unwrap();
        let before = snapshot(&history);
        assert_eq!(
            history.fold(1, replay).unwrap_err(),
            ReplayError::BelowFloor {
                requested: 1,
                floor: 2
            }
        );
        assert_eq!(snapshot(&history), before);
    }

    #[test]
    fn failed_operations_leave_history_intact() {
        let mut history = history_with(&[1, 2, 3, 4], 6);
        let before = snapshot(&history);

        assert_eq!(
            history.rollback(2, fail_replay).unwrap_err(),
            ReplayError::Transition("replay failed")
        );
        assert_eq!(snapshot(&history), before);

        assert_eq!(
            history.fold(2, fail_replay).unwrap_err(),
            ReplayError::Transition("replay failed")
        );
        assert_eq!(snapshot(&history), before);

        assert_eq!(
            history.advance(|_| Err("step failed")).unwrap_err(),
            ReplayError::Transition("step failed")
        );
        assert_eq!(snapshot(&history), before);

        assert_eq!(
            history
                .extend(2, |s| Ok::<_, &'static str>((s + 1, vec![0])))
                .unwrap_err(),
            ReplayError::InputCountMismatch {
                expected: 2,
                actual: 1
            }
        );
        assert_eq!(snapshot(&history), before);

        // A replay that mutates the copy and then fails must not leak it.
        let err = history
            .rollback(1, |state: &mut u64, _: &[u64]| {
                *state = 0;
                Err("late failure")
            })
            .unwrap_err();
        assert_eq!(err, ReplayError::Transition("late failure"));
        assert_eq!(snapshot(&history), before);

        // The history is still fully usable.
        history.rollback(2, replay).unwrap();
        assert_eq!(*history.state(), reference(7, &[1, 2]));
    }

    #[test]
    fn rewind_and_reset() {
        let mut history = history_with(&[1, 2, 3], 4);
        history.fold(1, replay).unwrap();
        history.rewind();
        assert_eq!(history.len(), 1);
        assert_eq!(*history.state(), reference(7, &[1]));
        assert!(history.inputs().is_empty());

        history.reset(99);
        assert!(history.is_empty());
        assert_eq!(history.floor(), 0);
        assert_eq!(history.capacity(), 4);
        assert_eq!(*history.state(), 99);
        assert_eq!(*history.checkpoint_state(), 99);

        history.advance(|s| step(s, 5)).unwrap();
        history.advance(|s| step(s, 6)).unwrap();
        history.rollback(1, replay).unwrap();
        assert_eq!(*history.state(), reference(99, &[5]));
    }
}
