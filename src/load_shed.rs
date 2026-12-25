//! Adaptive AIMD + Little's-Law / Vegas latency-gradient concurrency limiter
//! for overload protection and shard-local load shedding.

/// Configuration for [`AimdLimiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AimdConfig {
    /// Initial concurrency limit.
    pub initial_limit: usize,
    /// Lower floor below which the concurrency limit never drops (`>= 1`).
    pub min_limit: usize,
    /// Upper ceiling above which the concurrency limit never grows.
    pub max_limit: usize,
    /// Latency ceiling in nanoseconds; completions exceeding this trigger multiplicative backoff.
    pub target_latency_ns: u64,
    /// Multiplicative backoff factor in percent (`50..=99`, e.g., `90` = `limit * 0.9`).
    pub backoff_ratio_pct: u8,
    /// Additive increase step applied per healthy sample window (`>= 1`).
    pub additive_increase: usize,
    /// Number of completions per adaptation window (`>= 1`).
    pub window_samples: usize,
    /// Little's-Law / Vegas queuing ratio threshold in percent (`> 100`, e.g. `200` means
    /// shed/back off when observed EWMA RTT exceeds `2.0x` baseline `min_rtt`).
    /// Set to `0` to disable baseline-RTT gradient checks and rely strictly on
    /// `target_latency_ns` + explicit overload signals.
    pub rtt_gradient_pct: u32,
}

impl Default for AimdConfig {
    fn default() -> Self {
        Self {
            initial_limit: 64,
            min_limit: 4,
            max_limit: 1_024,
            target_latency_ns: 100_000_000, // 100 ms
            backoff_ratio_pct: 90,
            additive_increase: 1,
            window_samples: 16,
            rtt_gradient_pct: 250,
        }
    }
}

impl AimdConfig {
    /// Configures `[min_limit, max_limit]` and `initial_limit`.
    #[must_use]
    pub fn with_limits(mut self, min_limit: usize, initial_limit: usize, max_limit: usize) -> Self {
        let min_l = min_limit.max(1);
        let max_l = max_limit.max(min_l);
        self.min_limit = min_l;
        self.max_limit = max_l;
        self.initial_limit = initial_limit.clamp(min_l, max_l);
        self
    }

    /// Sets the target latency SLO ceiling in nanoseconds.
    #[must_use]
    pub const fn with_target_latency_ns(mut self, ns: u64) -> Self {
        self.target_latency_ns = if ns == 0 { 1 } else { ns };
        self
    }

    /// Sets multiplicative backoff percentage (clamped to `50..=99`).
    #[must_use]
    pub const fn with_backoff_ratio_pct(mut self, pct: u8) -> Self {
        self.backoff_ratio_pct = if pct < 50 {
            50
        } else if pct > 99 {
            99
        } else {
            pct
        };
        self
    }

    /// Sets the RTT gradient backoff ratio in percent (`0` disables, otherwise `>= 110`).
    #[must_use]
    pub const fn with_rtt_gradient_pct(mut self, pct: u32) -> Self {
        self.rtt_gradient_pct = if pct == 0 {
            0
        } else if pct < 110 {
            110
        } else {
            pct
        };
        self
    }
}

/// Snapshot of [`AimdLimiter`] runtime telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadShedStats {
    /// Current dynamic concurrency limit.
    pub limit: usize,
    /// Currently in-flight requests.
    pub in_flight: usize,
    /// Total requests admitted.
    pub accepted: u64,
    /// Total requests shed (`503 Service Unavailable`).
    pub shed: u64,
    /// Observed baseline minimum RTT in nanoseconds (`0` until first sample).
    pub min_rtt_ns: u64,
    /// Exponentially weighted moving average RTT in nanoseconds.
    pub ewma_rtt_ns: u64,
}

/// Shard-local adaptive AIMD + Little's-Law concurrency limiter.
#[derive(Clone, Debug)]
pub struct AimdLimiter {
    config: AimdConfig,
    limit: usize,
    in_flight: usize,
    accepted: u64,
    shed: u64,
    min_rtt_ns: u64,
    ewma_rtt_ns: u64,
    sample_count: usize,
    window_max_inflight: usize,
    window_had_congestion: bool,
}

impl Default for AimdLimiter {
    fn default() -> Self {
        Self::new(AimdConfig::default())
    }
}

impl AimdLimiter {
    /// Creates an [`AimdLimiter`] initialized to `config.initial_limit`.
    #[must_use]
    pub fn new(mut config: AimdConfig) -> Self {
        config.min_limit = config.min_limit.max(1);
        config.max_limit = config.max_limit.max(config.min_limit);
        config.initial_limit = config.initial_limit.clamp(config.min_limit, config.max_limit);
        config.backoff_ratio_pct = config.backoff_ratio_pct.clamp(50, 99);
        config.additive_increase = config.additive_increase.max(1);
        config.window_samples = config.window_samples.max(1);
        if config.target_latency_ns == 0 {
            config.target_latency_ns = 1;
        }
        Self {
            limit: config.initial_limit,
            config,
            in_flight: 0,
            accepted: 0,
            shed: 0,
            min_rtt_ns: 0,
            ewma_rtt_ns: 0,
            sample_count: 0,
            window_max_inflight: 0,
            window_had_congestion: false,
        }
    }

    /// Returns the current dynamic concurrency limit.
    #[inline]
    #[must_use]
    pub const fn limit(&self) -> usize {
        self.limit
    }

    /// Returns the number of currently in-flight requests.
    #[inline]
    #[must_use]
    pub const fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// Returns a snapshot of telemetry counters.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> LoadShedStats {
        LoadShedStats {
            limit: self.limit,
            in_flight: self.in_flight,
            accepted: self.accepted,
            shed: self.shed,
            min_rtt_ns: self.min_rtt_ns,
            ewma_rtt_ns: self.ewma_rtt_ns,
        }
    }

    /// Attempts to admit a request. Returns `true` if admitted (caller MUST later
    /// report [`Self::on_success`], [`Self::on_overload`], or [`Self::on_cancelled`]),
    /// or `false` if the request must be shed immediately.
    pub fn try_acquire(&mut self) -> bool {
        if self.in_flight >= self.limit {
            self.shed = self.shed.saturating_add(1);
            return false;
        }
        self.in_flight = self.in_flight.saturating_add(1);
        if self.in_flight > self.window_max_inflight {
            self.window_max_inflight = self.in_flight;
        }
        self.accepted = self.accepted.saturating_add(1);
        true
    }

    /// Records a normal completion with observed latency `rtt_ns`.
    pub fn on_success(&mut self, rtt_ns: u64) {
        self.in_flight = self.in_flight.saturating_sub(1);
        self.record_rtt(rtt_ns);
        let congested = rtt_ns > self.config.target_latency_ns || self.gradient_congested();
        if congested {
            self.window_had_congestion = true;
        }
        self.maybe_adjust(congested);
    }

    /// Records an explicit overload signal (e.g. timeout, `429`, `503`, or queue drop).
    pub fn on_overload(&mut self, rtt_ns: u64) {
        self.in_flight = self.in_flight.saturating_sub(1);
        if rtt_ns > 0 {
            self.record_rtt(rtt_ns);
        }
        self.window_had_congestion = true;
        self.backoff_now();
        self.reset_window();
    }

    /// Releases an in-flight permit when the caller dropped/cancelled before completion.
    pub fn on_cancelled(&mut self) {
        self.in_flight = self.in_flight.saturating_sub(1);
    }

    fn record_rtt(&mut self, rtt_ns: u64) {
        let sample = rtt_ns.max(1);
        if self.min_rtt_ns == 0 || sample < self.min_rtt_ns {
            self.min_rtt_ns = sample;
        } else {
            // Gently drift min_rtt upward by 1/1024 so stale baseline minima recover if topology shifts.
            self.min_rtt_ns = self.min_rtt_ns.saturating_add((sample - self.min_rtt_ns) >> 10);
        }
        if self.ewma_rtt_ns == 0 {
            self.ewma_rtt_ns = sample;
        } else {
            // EWMA alpha = 0.25 -> (3 * prev + sample) / 4
            self.ewma_rtt_ns = self
                .ewma_rtt_ns
                .saturating_mul(3)
                .saturating_add(sample)
                / 4;
        }
    }

    fn gradient_congested(&self) -> bool {
        if self.config.rtt_gradient_pct == 0 || self.min_rtt_ns == 0 {
            return false;
        }
        u128::from(self.ewma_rtt_ns).saturating_mul(100)
            > u128::from(self.min_rtt_ns).saturating_mul(u128::from(self.config.rtt_gradient_pct))
    }

    fn maybe_adjust(&mut self, immediate_congestion: bool) {
        self.sample_count = self.sample_count.saturating_add(1);
        if self.sample_count < self.config.window_samples {
            return;
        }
        if self.window_had_congestion || immediate_congestion {
            self.backoff_now();
        } else if self.window_max_inflight.saturating_mul(2) >= self.limit {
            // Only probe upward when utilization is >= 50% of current limit (prevents runaway limits during idle traffic).
            self.limit = self
                .limit
                .saturating_add(self.config.additive_increase)
                .min(self.config.max_limit);
        }
        self.reset_window();
    }

    fn backoff_now(&mut self) {
        let scaled = self
            .limit
            .saturating_mul(usize::from(self.config.backoff_ratio_pct))
            / 100;
        let next = if scaled == self.limit {
            self.limit.saturating_sub(1)
        } else {
            scaled
        };
        self.limit = next.max(self.config.min_limit);
    }

    fn reset_window(&mut self) {
        self.sample_count = 0;
        self.window_max_inflight = self.in_flight;
        self.window_had_congestion = false;
    }
}
