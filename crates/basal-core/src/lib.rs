#![deny(unsafe_code)]

//! `basal-core` - Embedded Online Consequence-Learning & Action-Value Critic Engine on CPU.
//!
//! Zero external dependencies. Implements nonlinear `State x Action` cross-feature sketches,
//! Slow-Fast hierarchical weights, DPLR-Woodbury precision with Frequent-Directions deflation
//! and forgetting factor `beta`, episodic `TD(lambda)`, 1-shot precedent veto with automatic
//! rehabilitation, honest SN-Switch-DR OPE, and 256-sharded crash-safe `BWAL`/`BSNP` storage.

pub mod config;
pub mod critic;
pub mod engine;
pub mod error;
pub mod features;
pub mod hash;
pub mod json;
pub mod ope;
pub mod protocol;
pub mod simd;
pub mod storage;
pub mod veto;

pub use config::EngineConfig;
pub use critic::EntityState;
pub use engine::{
    CandidateEval, Decision, DecisionMode, Engine, EngineStats, OutcomeInput, SteerReason,
};
pub use error::{BasalError, Result};
pub use features::{ActionCandidate, ContextInput, CrossFeatureEncoder, EncodedContext};
pub use ope::{OpeReport, OpeStatus};
