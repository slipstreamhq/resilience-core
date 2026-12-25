//! Zero-dependency `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` shard-local
//! resilience primitives for thread-per-core runtimes, bare-metal UEFI services,
//! and deterministic simulation:
//!
//! - [`circuit_breaker`]: Closed / Open / Half-Open [`CircuitBreaker`] with
//!   consecutive + sliding-window failure-rate triggers and bounded probe caps.
//! - [`load_shed`]: Adaptive AIMD + Little's-Law [`AimdLimiter`] for dynamic
//!   concurrency control and overload shedding.
//! - [`rate_limit`]: Lock-free, exact integer-nanosecond [`GcraBucket`] and
//!   bounded-cardinality [`GcraRateLimiter`] (Generic Cell Rate Algorithm).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(doc, deny(rustdoc::broken_intra_doc_links))]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod circuit_breaker;
pub mod load_shed;
pub mod rate_limit;

pub use crate::{
    circuit_breaker::{
        CircuitBreaker, CircuitBreakerConfig, CircuitBreakerStats, CircuitDecision, CircuitState,
    },
    load_shed::{AimdConfig, AimdLimiter, LoadShedStats},
    rate_limit::{GcraBucket, GcraConfig, GcraDecision, GcraRateLimiter},
};
