use resilience_core::{
    AimdConfig, AimdLimiter, CircuitBreaker, CircuitBreakerConfig, CircuitDecision, CircuitState,
    GcraConfig, GcraDecision, GcraRateLimiter,
};

#[test]
fn circuit_breaker_trips_recovers_and_is_cancel_safe_in_half_open() {
    let mut cb = CircuitBreaker::new(
        CircuitBreakerConfig::default()
            .with_consecutive_failures(3)
            .without_failure_rate()
            .with_open_duration_ns(1_000)
            .with_half_open(1, 2),
    );

    assert_eq!(cb.state(0), CircuitState::Closed);
    for t in [10, 20, 30] {
        assert_eq!(cb.allow(t), CircuitDecision::Allow);
        cb.record_failure(t);
    }
    assert_eq!(cb.state(30), CircuitState::Open);
    assert_eq!(cb.stats().trips, 1);

    // Rejected during cooldown with exact retry_after_ns.
    assert_eq!(
        cb.allow(530),
        CircuitDecision::RejectOpen {
            retry_after_ns: 500
        }
    );

    // Cooldown expired -> HalfOpen admits exactly 1 probe.
    assert_eq!(cb.state(1_030), CircuitState::HalfOpen);
    assert_eq!(cb.allow(1_030), CircuitDecision::Allow);
    assert_eq!(cb.allow(1_031), CircuitDecision::RejectHalfOpenFull);

    // Cancelled probe releases slot cleanly without closing or re-tripping.
    cb.record_cancelled();
    assert_eq!(cb.state(1_032), CircuitState::HalfOpen);
    assert_eq!(cb.allow(1_032), CircuitDecision::Allow);
    cb.record_success(1_033);
    assert_eq!(cb.state(1_033), CircuitState::HalfOpen);

    // Second consecutive probe success closes breaker.
    assert_eq!(cb.allow(1_034), CircuitDecision::Allow);
    cb.record_success(1_035);
    assert_eq!(cb.state(1_035), CircuitState::Closed);
}

#[test]
fn circuit_breaker_sliding_window_failure_rate_trips_non_consecutive() {
    let mut cb = CircuitBreaker::new(
        CircuitBreakerConfig::default()
            .with_consecutive_failures(100)
            .with_failure_rate(50, 4, 4)
            .with_open_duration_ns(500),
    );

    // Alternate success/failure -> 2/4 = 50% triggers failure rate without consecutive threshold.
    for (i, fail) in [false, true, false, true].into_iter().enumerate() {
        let t = (i as u64) * 10;
        assert_eq!(cb.allow(t), CircuitDecision::Allow);
        if fail {
            cb.record_failure(t);
        } else {
            cb.record_success(t);
        }
    }
    assert_eq!(cb.state(30), CircuitState::Open);
}

#[test]
fn aimd_limiter_grows_under_healthy_load_backs_off_on_latency_and_overload() {
    let mut lim = AimdLimiter::new(AimdConfig {
        initial_limit: 4,
        min_limit: 2,
        max_limit: 16,
        target_latency_ns: 10_000,
        backoff_ratio_pct: 75,
        additive_increase: 2,
        window_samples: 4,
        rtt_gradient_pct: 250,
    });

    // Healthy load at >= 50% utilization grows limit from 4 -> 6.
    for _ in 0..4 {
        assert!(lim.try_acquire());
        assert!(lim.try_acquire());
        lim.on_success(2_000);
        lim.on_success(2_000);
    }
    assert!(lim.limit() >= 6, "limit should grow: {}", lim.limit());

    // Fill to capacity and verify shedding.
    let cap = lim.limit();
    for _ in 0..cap {
        assert!(lim.try_acquire());
    }
    assert!(!lim.try_acquire(), "must shed beyond limit");
    assert_eq!(lim.stats().shed, 1);

    // Cancel half, trigger explicit overload on one -> multiplicative backoff.
    for _ in 0..(cap - 1) {
        lim.on_cancelled();
    }
    let before = lim.limit();
    lim.on_overload(50_000);
    assert!(lim.limit() < before);
    assert_eq!(lim.in_flight(), 0);
}

#[test]
fn gcra_rate_limiter_enforces_exact_burst_refill_and_bounded_eviction() {
    // 10 req/sec (100ms interval), burst 3, max 2 keys.
    let cfg = GcraConfig::from_rate_per_sec(3, 10.0);
    assert_eq!(cfg.emission_interval_ns, 100_000_000);
    let mut rl = GcraRateLimiter::new(cfg, 2);

    // Burst of 3 at t=1_000ms succeeds with exact remaining counts.
    let t0 = 1_000_000_000u64;
    assert_eq!(
        rl.check_key("alice", t0),
        GcraDecision::Allowed {
            remaining: 2,
            reset_after_ns: 100_000_000
        }
    );
    assert_eq!(
        rl.check_key("alice", t0),
        GcraDecision::Allowed {
            remaining: 1,
            reset_after_ns: 200_000_000
        }
    );
    assert_eq!(
        rl.check_key("alice", t0),
        GcraDecision::Allowed {
            remaining: 0,
            reset_after_ns: 300_000_000
        }
    );
    // 4th immediate request limited with exact 100ms retry_after_ns.
    assert_eq!(
        rl.check_key("alice", t0),
        GcraDecision::Limited {
            retry_after_ns: 100_000_000,
            reset_after_ns: 300_000_000
        }
    );

    // 100ms later, 1 cell refilled -> allowed!
    assert!(rl.check_key("alice", t0 + 100_000_000).is_allowed());

    // Bounded cardinality: inserting bob and charlie evicts oldest-TAT key without exceeding max_keys=2.
    assert!(rl.check_key("bob", t0 + 100_000_000).is_allowed());
    assert!(rl.check_key("charlie", t0 + 100_000_000).is_allowed());
    assert_eq!(rl.len(), 2);
    assert_eq!(rl.evictions(), 1);
}
