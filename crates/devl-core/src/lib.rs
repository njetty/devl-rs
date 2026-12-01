//! Core protocol, session state machine, and priority scheduler for
//! **DEVL: Decode Early, Verify Late** (arXiv:2611.20064).
//!
//! `devl-core` is runtime- and transport-agnostic: it contains zero ML
//! framework or networking dependencies. Concrete inference runtimes implement
//! [`DevlBackend`] in downstream crates (such as `devl-candle`).

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/njetty/devl-rs/main/assets/icon-ink.svg",
    html_favicon_url = "https://raw.githubusercontent.com/njetty/devl-rs/main/assets/icon-ink.svg"
)]

pub mod backend;
pub mod replay;
pub mod scheduler;
pub mod session;

#[cfg(any(test, feature = "test-utils"))]
pub mod mock;

pub use backend::{
    BatchResult, DecodeRow, DevlBackend, StepOutput, TokenId, VerifyOutput, VerifyRow,
};
pub use replay::{ReplayError, ReplayHistory};
pub use scheduler::{
    BatchJobStatus, BatchScheduler, BatchSchedulerConfig, BatchSubmitError, JobPermit, JobPriority,
    PriorityScheduler, ScheduledJob, SchedulerConfig, StreamId,
};
pub use session::{
    BatchError, CommitResult, CommitStart, DevlError, DevlSession, DraftOutcome, DraftResult,
    PassKind, PassStep, SessionConfig, SessionPass, SessionState, run_pass_step,
};
