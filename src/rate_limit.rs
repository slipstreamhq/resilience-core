//! Exact integer-nanosecond Generic Cell Rate Algorithm (GCRA) rate limiter
//! with O(1) per-key memory (`tat_ns: u64`), zero mutexes, zero float drift,
//! and bounded key cardinality against untrusted flood attacks.

use alloc::{collections::BTreeMap, vec::Vec};

/// Outcome of a GCRA rate-limit check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcraDecision {
    /// Request permitted.
    Allowed {
        /// Remaining burst tokens immediately available at the same timestamp.
        remaining: u32,
        /// Nanoseconds until the bucket returns completely to full burst capacity.
        reset_after_ns: u64,
    },
    /// Request denied (`429 Too Many Requests`).
    Limited {
        /// Minimum nanoseconds caller must wait before the next request can succeed.
        retry_after_ns: u64,
        /// Nanoseconds until the bucket returns completely to full burst capacity.
        reset_after_ns: u64,
    },
}

impl GcraDecision {
    /// Returns `true` when the request is allowed.
    #[inline]
    #[must_use]
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::Allowed { .. })
    }
}

/// Configuration for [`GcraBucket`] and [`GcraRateLimiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GcraConfig {
    /// Maximum burst size (`>= 1`).
    pub burst: u32,
    /// Emission interval `T` in nanoseconds between steady-state requests (`>= 1`).
    pub emission_interval_ns: u64,
}

impl GcraConfig {
    /// Constructs a [`GcraConfig`] from explicit `burst` and `emission_interval_ns`.
    #[must_use]
    pub const fn from_emission_interval_ns(burst: u32, emission_interval_ns: u64) -> Self {
        Self {
            burst: if burst == 0 { 1 } else { burst },
            emission_interval_ns: if emission_interval_ns == 0 {
                1
            } else {
                emission_interval_ns
            },
        }
    }

    /// Constructs a [`GcraConfig`] from `burst` and steady-state `rate_per_sec`
    /// (`> 0.0`, clamped safely to avoid division by zero or overflow).
    #[must_use]
    pub fn from_rate_per_sec(burst: u32, rate_per_sec: f64) -> Self {
        let rate = if rate_per_sec.is_finite() && rate_per_sec > 0.000_001 {
            rate_per_sec
        } else {
            0.001
        };
        let interval = (1_000_000_000.0_f64 / rate) as u64;
        Self::from_emission_interval_ns(burst, interval.max(1))
    }

    /// Delay variation tolerance (`tau = emission_interval_ns * burst`).
    #[inline]
    #[must_use]
    pub const fn burst_tolerance_ns(self) -> u64 {
        self.emission_interval_ns
            .saturating_mul(self.burst as u64)
    }
}

/// Single-key 8-byte GCRA state storing only the Theoretical Arrival Time (`tat_ns`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcraBucket {
    tat_ns: u64,
}

impl GcraBucket {
    /// Creates a fresh empty bucket with full burst capacity.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { tat_ns: 0 }
    }

    /// Returns the stored Theoretical Arrival Time (`tat_ns`).
    #[inline]
    #[must_use]
    pub const fn tat_ns(self) -> u64 {
        self.tat_ns
    }

    /// Returns `true` if this bucket has completely refilled at `now_ns` and can
    /// be safely evicted with zero behavioral change.
    #[inline]
    #[must_use]
    pub const fn is_stale(self, now_ns: u64) -> bool {
        self.tat_ns <= now_ns
    }

    /// Evaluates and updates this bucket for `cost` cells (`>= 1`) at monotonic `now_ns`.
    pub fn check_n(&mut self, config: GcraConfig, now_ns: u64, cost: u32) -> GcraDecision {
        let cost = cost.max(1);
        let increment = config.emission_interval_ns.saturating_mul(u64::from(cost));
        let burst_tol = config.burst_tolerance_ns();
        let base_tat = if self.tat_ns > now_ns {
            self.tat_ns
        } else {
            now_ns
        };
        let new_tat = base_tat.saturating_add(increment);
        let allow_at = new_tat.saturating_sub(burst_tol);

        if now_ns < allow_at {
            let retry_after_ns = allow_at.saturating_sub(now_ns);
            let reset_after_ns = self.tat_ns.saturating_sub(now_ns);
            GcraDecision::Limited {
                retry_after_ns,
                reset_after_ns,
            }
        } else {
            self.tat_ns = new_tat;
            let reset_after_ns = new_tat.saturating_sub(now_ns);
            let spare_ns = burst_tol.saturating_sub(reset_after_ns);
            let remaining = (spare_ns / config.emission_interval_ns).min(u64::from(config.burst))
                as u32;
            GcraDecision::Allowed {
                remaining,
                reset_after_ns,
            }
        }
    }

    /// Evaluates and updates this bucket for a single request (`cost = 1`) at `now_ns`.
    #[inline]
    pub fn check(&mut self, config: GcraConfig, now_ns: u64) -> GcraDecision {
        self.check_n(config, now_ns, 1)
    }
}

/// Shard-local keyed GCRA rate limiter with strict `max_keys` memory cap.
///
/// Uses a `BTreeMap` (`#![no_std]`) so no OS hash randomization is required.
/// When full, fully refilled (stale) entries are purged first; if all entries
/// remain active, the entry closest to expiry (smallest `tat_ns`) is evicted so
/// untrusted IP or tenant floods can never exhaust shard memory.
#[derive(Clone, Debug)]
pub struct GcraRateLimiter<K: Ord> {
    config: GcraConfig,
    max_keys: usize,
    buckets: BTreeMap<K, GcraBucket>,
    evictions: u64,
}

impl<K: Ord> GcraRateLimiter<K> {
    /// Creates a keyed [`GcraRateLimiter`] bounded to at most `max_keys` tracked keys.
    #[must_use]
    pub fn new(config: GcraConfig, max_keys: usize) -> Self {
        Self {
            config,
            max_keys: max_keys.max(1),
            buckets: BTreeMap::new(),
            evictions: 0,
        }
    }

    /// Returns the active [`GcraConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> GcraConfig {
        self.config
    }

    /// Returns the configured maximum number of tracked keys.
    #[inline]
    #[must_use]
    pub const fn max_keys(&self) -> usize {
        self.max_keys
    }

    /// Number of keys currently tracked.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.buckets.len()
    }

    /// Returns `true` if no keys are currently tracked.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    /// Total non-stale forced evictions performed under key-cardinality pressure.
    #[inline]
    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Removes all keys whose buckets have completely refilled as of `now_ns`.
    pub fn purge_stale(&mut self, now_ns: u64) -> usize {
        let before = self.buckets.len();
        self.buckets.retain(|_, b| !b.is_stale(now_ns));
        before.saturating_sub(self.buckets.len())
    }

    /// Checks and updates the rate limit for `key` with `cost` cells at `now_ns`.
    pub fn check_key_n(&mut self, key: K, now_ns: u64, cost: u32) -> GcraDecision
    where
        K: Clone,
    {
        if !self.buckets.contains_key(&key) && self.buckets.len() >= self.max_keys {
            self.purge_stale(now_ns);
            if self.buckets.len() >= self.max_keys {
                let oldest_key = self
                    .buckets
                    .iter()
                    .min_by_key(|(_, b)| b.tat_ns())
                    .map(|(k, _)| k.clone());
                if let Some(evict_k) = oldest_key {
                    self.buckets.remove(&evict_k);
                    self.evictions = self.evictions.saturating_add(1);
                }
            }
        }
        let bucket = self.buckets.entry(key).or_default();
        bucket.check_n(self.config, now_ns, cost)
    }

    /// Checks and updates the rate limit for `key` (`cost = 1`) at `now_ns`.
    #[inline]
    pub fn check_key(&mut self, key: K, now_ns: u64) -> GcraDecision
    where
        K: Clone,
    {
        self.check_key_n(key, now_ns, 1)
    }

    /// Collects all currently tracked keys (useful for inspection and testing).
    #[must_use]
    pub fn keys(&self) -> Vec<K>
    where
        K: Clone,
    {
        self.buckets.keys().cloned().collect()
    }
}
