# resilience-core

Zero-dependency `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` shard-local resilience state machines designed for thread-per-core Linux `io_uring`, Tokio `LocalSet`, Bare-Metal UEFI, and deterministic simulation (`dst-sim`).

## Modules

- **`circuit_breaker`** — Closed / Open / Half-Open circuit breaker supporting both consecutive-failure and sliding-window failure-rate triggers, bounded half-open probe concurrency, and cancel-safe probe release.
- **`load_shed`** — Adaptive AIMD + Little's-Law / Vegas latency-gradient concurrency limiter (`AimdLimiter`) with bounded min/max limits and cancel-safe permit accounting.
- **`rate_limit`** — Exact integer-nanosecond Generic Cell Rate Algorithm (`GcraBucket`, `GcraRateLimiter`) with bounded key cardinality and automatic stale/oldest-TAT eviction — zero mutexes, zero float drift.

## License

Dual-licensed under `Apache-2.0 OR MIT`.
