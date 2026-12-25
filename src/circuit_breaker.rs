//! Closed / Open / Half-Open circuit breaker state machine with consecutive
//! and sliding-window failure-rate triggers, bounded half-open probes, and
//! cancel-safe probe release.

use alloc::vec::Vec;

/// Observable state of a [`CircuitBreaker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CircuitState {
    /// Normal operation: traffic flows freely while outcomes are tracked.
    Closed,
    /// Tripped open: calls are fast-failed until the open cooldown expires.
    Open,
    /// Probing recovery: up to `half_open_max_probes` concurrent probes run.
    HalfOpen,
}

/// Admission decision returned by [`CircuitBreaker::allow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CircuitDecision {
    /// Request may proceed. Caller MUST subsequently report
    /// [`CircuitBreaker::record_success`], [`CircuitBreaker::record_failure`],
    /// or [`CircuitBreaker::record_cancelled`].
    Allow,
    /// Circuit is open; caller should fail fast and wait at least `retry_after_ns`.
    RejectOpen {
        /// Remaining cooldown in nanoseconds before probing resumes.
        retry_after_ns: u64,
    },
    /// Circuit is half-open and all probe slots are currently occupied.
    RejectHalfOpenFull,
}

impl CircuitDecision {
    /// Returns `true` when the request is allowed to execute.
    #[inline]
    #[must_use]
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::Allow)
    }
}

/// Configuration for [`CircuitBreaker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CircuitBreakerConfig {
    /// Consecutive failures in [`CircuitState::Closed`] required to trip open.
    pub consecutive_failure_threshold: u32,
    /// Optional sliding-window failure rate threshold (`1..=100` percent).
    pub failure_rate_pct: Option<u8>,
    /// Minimum recorded outcomes in the sliding window before `failure_rate_pct` applies.
    pub min_calls_in_window: u32,
    /// Sliding ring-buffer sample capacity.
    pub window_size: usize,
    /// Cooldown in nanoseconds spent in [`CircuitState::Open`] before probing.
    pub open_duration_ns: u64,
    /// Maximum concurrent probe requests permitted in [`CircuitState::HalfOpen`].
    pub half_open_max_probes: u32,
    /// Consecutive probe successes in [`CircuitState::HalfOpen`] required to close.
    pub half_open_success_threshold: u32,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            consecutive_failure_threshold: 5,
            failure_rate_pct: Some(50),
            min_calls_in_window: 10,
            window_size: 32,
            open_duration_ns: 30_000_000_000,
            half_open_max_probes: 1,
            half_open_success_threshold: 2,
        }
    }
}

impl CircuitBreakerConfig {
    /// Sets the consecutive failure threshold (clamped `>= 1`).
    #[must_use]
    pub const fn with_consecutive_failures(mut self, count: u32) -> Self {
        self.consecutive_failure_threshold = if count == 0 { 1 } else { count };
        self
    }

    /// Sets the sliding-window failure rate trigger (`pct` clamped to `1..=100`).
    #[must_use]
    pub const fn with_failure_rate(
        mut self,
        pct: u8,
        min_calls: u32,
        window_size: usize,
    ) -> Self {
        let clamped_pct = if pct == 0 {
            1
        } else if pct > 100 {
            100
        } else {
            pct
        };
        self.failure_rate_pct = Some(clamped_pct);
        self.min_calls_in_window = if min_calls == 0 { 1 } else { min_calls };
        self.window_size = if window_size == 0 { 1 } else { window_size };
        self
    }

    /// Disables sliding-window failure-rate tripping (consecutive failures only).
    #[must_use]
    pub const fn without_failure_rate(mut self) -> Self {
        self.failure_rate_pct = None;
        self
    }

    /// Sets the open-state cooldown in nanoseconds.
    #[must_use]
    pub const fn with_open_duration_ns(mut self, ns: u64) -> Self {
        self.open_duration_ns = ns;
        self
    }

    /// Configures half-open probe concurrency and consecutive successes to close.
    #[must_use]
    pub const fn with_half_open(mut self, max_probes: u32, success_threshold: u32) -> Self {
        self.half_open_max_probes = if max_probes == 0 { 1 } else { max_probes };
        self.half_open_success_threshold = if success_threshold == 0 {
            1
        } else {
            success_threshold
        };
        self
    }
}

/// Snapshot of [`CircuitBreaker`] telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CircuitBreakerStats {
    /// Total requests allowed through the breaker.
    pub allowed: u64,
    /// Total requests rejected because the breaker was open or half-open full.
    pub rejected: u64,
    /// Total recorded successful outcomes.
    pub successes: u64,
    /// Total recorded failed outcomes.
    pub failures: u64,
    /// Total number of times the breaker tripped into [`CircuitState::Open`].
    pub trips: u64,
    /// Currently in-flight half-open probes.
    pub half_open_in_flight: u32,
}

/// Shard-local deterministic circuit breaker state machine.
#[derive(Clone, Debug)]
pub struct CircuitBreaker {
    config: CircuitBreakerConfig,
    state: CircuitState,
    opened_at_ns: u64,
    consecutive_failures: u32,
    half_open_in_flight: u32,
    half_open_successes: u32,
    /// Ring buffer of recent outcomes in `Closed` state (`true` = failure).
    window: Vec<bool>,
    window_pos: usize,
    window_filled: usize,
    window_failures: u32,
    stats: CircuitBreakerStats,
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self::new(CircuitBreakerConfig::default())
    }
}

impl CircuitBreaker {
    /// Creates a new [`CircuitBreaker`] starting in [`CircuitState::Closed`].
    #[must_use]
    pub fn new(mut config: CircuitBreakerConfig) -> Self {
        if config.consecutive_failure_threshold == 0 {
            config.consecutive_failure_threshold = 1;
        }
        if config.window_size == 0 {
            config.window_size = 1;
        }
        if config.half_open_max_probes == 0 {
            config.half_open_max_probes = 1;
        }
        if config.half_open_success_threshold == 0 {
            config.half_open_success_threshold = 1;
        }
        let mut window = Vec::new();
        window.resize(config.window_size, false);
        Self {
            config,
            state: CircuitState::Closed,
            opened_at_ns: 0,
            consecutive_failures: 0,
            half_open_in_flight: 0,
            half_open_successes: 0,
            window,
            window_pos: 0,
            window_filled: 0,
            window_failures: 0,
            stats: CircuitBreakerStats::default(),
        }
    }

    /// Returns the effective [`CircuitState`] at `now_ns` (reflecting open cooldown expiry).
    #[must_use]
    pub const fn state(&self, now_ns: u64) -> CircuitState {
        match self.state {
            CircuitState::Open => {
                if now_ns.saturating_sub(self.opened_at_ns) >= self.config.open_duration_ns {
                    CircuitState::HalfOpen
                } else {
                    CircuitState::Open
                }
            }
            other => other,
        }
    }

    /// Returns a snapshot of telemetry counters.
    #[must_use]
    pub const fn stats(&self) -> CircuitBreakerStats {
        let mut s = self.stats;
        s.half_open_in_flight = self.half_open_in_flight;
        s
    }

    /// Checks whether a call at `now_ns` may proceed.
    pub fn allow(&mut self, now_ns: u64) -> CircuitDecision {
        if self.state == CircuitState::Open {
            let elapsed = now_ns.saturating_sub(self.opened_at_ns);
            if elapsed >= self.config.open_duration_ns {
                self.state = CircuitState::HalfOpen;
                self.half_open_in_flight = 0;
                self.half_open_successes = 0;
            } else {
                self.stats.rejected = self.stats.rejected.saturating_add(1);
                return CircuitDecision::RejectOpen {
                    retry_after_ns: self.config.open_duration_ns.saturating_sub(elapsed),
                };
            }
        }

        match self.state {
            CircuitState::Closed => {
                self.stats.allowed = self.stats.allowed.saturating_add(1);
                CircuitDecision::Allow
            }
            CircuitState::HalfOpen => {
                if self.half_open_in_flight < self.config.half_open_max_probes {
                    self.half_open_in_flight = self.half_open_in_flight.saturating_add(1);
                    self.stats.allowed = self.stats.allowed.saturating_add(1);
                    CircuitDecision::Allow
                } else {
                    self.stats.rejected = self.stats.rejected.saturating_add(1);
                    CircuitDecision::RejectHalfOpenFull
                }
            }
            CircuitState::Open => unreachable!("open handled above"),
        }
    }

    /// Records a successful outcome for a previously allowed call.
    pub fn record_success(&mut self, _now_ns: u64) {
        self.stats.successes = self.stats.successes.saturating_add(1);
        match self.state {
            CircuitState::Closed => {
                self.consecutive_failures = 0;
                self.push_window(false);
            }
            CircuitState::HalfOpen => {
                self.half_open_in_flight = self.half_open_in_flight.saturating_sub(1);
                self.half_open_successes = self.half_open_successes.saturating_add(1);
                if self.half_open_successes >= self.config.half_open_success_threshold {
                    self.close_cleanly();
                }
            }
            CircuitState::Open => {}
        }
    }

    /// Records a failed outcome for a previously allowed call, tripping the
    /// circuit open if thresholds are exceeded.
    pub fn record_failure(&mut self, now_ns: u64) {
        self.stats.failures = self.stats.failures.saturating_add(1);
        match self.state {
            CircuitState::Closed => {
                self.consecutive_failures = self.consecutive_failures.saturating_add(1);
                self.push_window(true);
                let tripped_consecutive =
                    self.consecutive_failures >= self.config.consecutive_failure_threshold;
                let tripped_rate = self.failure_rate_exceeded();
                if tripped_consecutive || tripped_rate {
                    self.trip_open(now_ns);
                }
            }
            CircuitState::HalfOpen => {
                self.half_open_in_flight = self.half_open_in_flight.saturating_sub(1);
                self.trip_open(now_ns);
            }
            CircuitState::Open => {}
        }
    }

    /// Releases a previously allowed call that was cancelled before completing
    /// (prevents half-open probe slot leaks without skewing failure metrics).
    pub fn record_cancelled(&mut self) {
        if self.state == CircuitState::HalfOpen {
            self.half_open_in_flight = self.half_open_in_flight.saturating_sub(1);
        }
    }

    /// Manually forces the breaker into [`CircuitState::Open`] at `now_ns`.
    pub fn force_open(&mut self, now_ns: u64) {
        self.trip_open(now_ns);
    }

    /// Resets the breaker to a clean [`CircuitState::Closed`] state.
    pub fn reset(&mut self) {
        self.close_cleanly();
    }

    fn push_window(&mut self, is_failure: bool) {
        let len = self.window.len();
        if len == 0 {
            return;
        }
        if self.window_filled == len && self.window[self.window_pos] {
            self.window_failures = self.window_failures.saturating_sub(1);
        }
        self.window[self.window_pos] = is_failure;
        if is_failure {
            self.window_failures = self.window_failures.saturating_add(1);
        }
        self.window_pos = (self.window_pos + 1) % len;
        if self.window_filled < len {
            self.window_filled += 1;
        }
    }

    fn failure_rate_exceeded(&self) -> bool {
        let Some(pct) = self.config.failure_rate_pct else {
            return false;
        };
        if (self.window_filled as u32) < self.config.min_calls_in_window || self.window_filled == 0
        {
            return false;
        }
        u64::from(self.window_failures).saturating_mul(100)
            >= (self.window_filled as u64).saturating_mul(u64::from(pct))
    }

    fn trip_open(&mut self, now_ns: u64) {
        self.state = CircuitState::Open;
        self.opened_at_ns = now_ns;
        self.consecutive_failures = 0;
        self.half_open_in_flight = 0;
        self.half_open_successes = 0;
        self.stats.trips = self.stats.trips.saturating_add(1);
    }

    fn close_cleanly(&mut self) {
        self.state = CircuitState::Closed;
        self.consecutive_failures = 0;
        self.half_open_in_flight = 0;
        self.half_open_successes = 0;
        self.window.fill(false);
        self.window_pos = 0;
        self.window_filled = 0;
        self.window_failures = 0;
    }
}
