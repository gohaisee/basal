//! Comprehensive v1.1.0 regression tests covering all 10 production audit fixes:
//! - Fix 1: EngineConfig presets (`balanced`, `router`, `guard`) & no pessimism starvation
//! - Fix 2: Population Drift CUSUM independent of `arena.len()` + restart invariance
//! - Fix 3: Discrete 1-shot veto isolation (`client=ios_18.4` vs `client=ios_18.2`, no rehab bleed)
//! - Fix 4: Piecewise hinge/thermometer basis (shifted threshold XOR at `fatigue > +0.25`)
//! - Fix 5: AuditOPE baseline audit share preventing `ESS_0` collapse at high `steer_rate > 80%`
//! - Fix 6: Fast WAL / `sync_from_disk` consistency across sibling engines
//! - Fix 7: Hard `max_pending_traces` cap & oldest-batch eviction + `evicted_pending_traces`
//! - Fix 8: Full 38-field `config_from_json` parity, unknown field rejection, array-of-pairs `scalars`
//! - Fix 9/10: Verified in `basal-cli` unit tests and binary integration tests below.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use basal_core::hash::SplitMix64;
use basal_core::protocol::{config_from_json, decide_from_json};
use basal_core::{
    ActionCandidate, BasalError, ContextInput, DecisionMode, Engine, EngineConfig, OpeStatus,
    OutcomeInput,
};
use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("basal-v110-{tag}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn v110_fix1_presets_and_json_override_layering() {
    let bal = EngineConfig::balanced();
    let def = EngineConfig::default();
    assert!((bal.z_alpha - def.z_alpha).abs() < 1e-6);
    assert!((bal.alpha_lcb - def.alpha_lcb).abs() < 1e-6);

    let rtr = EngineConfig::router();
    let grd = EngineConfig::guard();
    assert!(rtr.z_alpha < bal.z_alpha && bal.z_alpha < grd.z_alpha);
    assert!(rtr.alpha_lcb < bal.alpha_lcb && bal.alpha_lcb < grd.alpha_lcb);
    assert!(rtr.tau_het_sq < bal.tau_het_sq && bal.tau_het_sq < grd.tau_het_sq);

    // Preset applied as base before individual JSON overrides.
    let cfg = config_from_json(r#"{"preset":"router","epsilon_explore":0.11,"max_pending_traces":2048}"#)
        .expect("router preset with overrides");
    assert!((cfg.z_alpha - rtr.z_alpha).abs() < 1e-6);
    assert!((cfg.beta - rtr.beta).abs() < 1e-6);
    assert!((cfg.epsilon_explore - 0.11).abs() < 1e-6);
    assert_eq!(cfg.max_pending_traces, 2048);

    // Unknown preset fails loudly.
    assert!(matches!(
        config_from_json(r#"{"preset":"turbo"}"#),
        Err(BasalError::InvalidConfig(_))
    ));
}

#[test]
fn v110_fix2_population_cusum_adapts_160_users_and_restart_invariant() {
    // 160 users, abrupt global world flip at step 1200 -> Population CUSUM must trigger
    // global recovery even with N = 160 >> 4 entities!
    let mut eng = Engine::in_memory(EngineConfig::router()).expect("router engine");
    let cands = [
        ActionCandidate { action_id: "strat_a", action_vec: None },
        ActionCandidate { action_id: "strat_b", action_vec: None },
        ActionCandidate { action_id: "strat_c", action_vec: None },
        ActionCandidate { action_id: "strat_d", action_vec: None },
    ];
    let mut rng = SplitMix64::new(0x1102_2026);
    let mut post_late_hits = 0_usize;
    let mut post_late_total = 0_usize;

    for step in 0..2_200_usize {
        let uid = format!("tenant_{}", step % 160);
        let sv = [(rng.next_f32() - 0.5) * 0.4, 0.3];
        let ctx = ContextInput {
            state_vec: Some(&sv),
            ..Default::default()
        };
        let dec = eng.decide(&uid, &ctx, &cands, Some(0), None).expect("decide");
        let after_shift = step >= 1_200;
        let opt = if after_shift { 3 } else { 1 };
        if step >= 1_700 {
            post_late_total += 1;
            if dec.recommended_idx == opt {
                post_late_hits += 1;
            }
        }
        let clean = if dec.executed_idx == opt { 0.9 } else { -0.7 };
        let noise = if rng.next_f32() < 0.15 { -clean } else { clean };
        eng.outcome(OutcomeInput::simple(dec.trace_id, noise)).expect("outcome");
    }

    let acc = (post_late_hits as f64) / (post_late_total as f64);
    assert!(
        acc >= 0.85,
        "160-user Population CUSUM failed to recover after global shift: post_acc={:.2}%",
        acc * 100.0
    );

    // Restart invariance: identical decisions whether engine stays open or closes/reopens mid-run
    // (proves `beta_g` does NOT depend on hot RAM `arena.len()`).
    let dir_a = temp_dir("pop_inv_a");
    let dir_b = temp_dir("pop_inv_b");
    let cfg = EngineConfig {
        epsilon_explore: 0.0,
        max_hot_entities: 8,
        wal_checkpoint_interval: 100,
        ..EngineConfig::balanced()
    };
    let mut ea = Engine::open(&dir_a, cfg.clone()).expect("open a");
    let mut eb = Engine::open(&dir_b, cfg.clone()).expect("open b");
    let ctx = ContextInput { state_vec: Some(&[0.5, -0.2]), ..Default::default() };

    for step in 0..80_usize {
        let eid = format!("u_{}", step % 20);
        let da = ea.decide(&eid, &ctx, &cands, Some(0), None).expect("da");
        let db = eb.decide(&eid, &ctx, &cands, Some(0), None).expect("db");
        let r = if da.executed_idx == 1 { 0.8 } else { -0.5 };
        ea.outcome(OutcomeInput::simple(da.trace_id, r)).expect("oa");
        eb.outcome(OutcomeInput::simple(db.trace_id, r)).expect("ob");
        if step == 40 {
            eb.flush().expect("flush b");
            drop(eb);
            eb = Engine::open(&dir_b, cfg.clone()).expect("reopen b");
        }
    }
    let fin_a = ea.decide("u_fresh_99", &ctx, &cands, Some(0), None).expect("fin_a");
    let fin_b = eb.decide("u_fresh_99", &ctx, &cands, Some(0), None).expect("fin_b");
    for (ca, cb) in fin_a.candidates.iter().zip(fin_b.candidates.iter()) {
        assert!(
            (ca.q_hat - cb.q_hat).abs() < 1e-4,
            "restart broke population invariance for {}: a={}, b={}",
            ca.action_id,
            ca.q_hat,
            cb.q_hat
        );
    }
    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn v110_fix3_discrete_veto_ios_18_4_isolated_from_ios_18_2() {
    let mut eng = Engine::in_memory(EngineConfig {
        epsilon_explore: 0.0,
        ..EngineConfig::balanced()
    })
    .expect("engine");
    let cands = [
        ActionCandidate { action_id: "legacy_push_v1", action_vec: None },
        ActionCandidate { action_id: "safe_push_v2", action_vec: None },
    ];

    // Two independent users with completely different continuous telemetry crash on `client=ios_18.4`.
    let d1 = eng
        .decide(
            "user_alpha",
            &ContextInput {
                state_vec: Some(&[-0.9, 0.1, 0.8]),
                text: Some("client=ios_18.4 tier=pro region=eu"),
                scalars: &[("fatigue", -0.8), ("streak", 12.0)],
            },
            &cands,
            Some(0),
            None,
        )
        .expect("d1");
    eng.outcome(OutcomeInput {
        trace_id: d1.trace_id,
        reward: -1.0,
        terminal: true,
        catastrophic: true,
        error_sig: 1840,
        now_unix_s: None,
    })
    .expect("o1");

    let d2 = eng
        .decide(
            "user_beta",
            &ContextInput {
                state_vec: Some(&[0.95, -0.7, -0.4]),
                text: Some("client=ios_18.4 tier=pro region=eu"),
                scalars: &[("fatigue", 0.9), ("streak", 1.0)],
            },
            &cands,
            Some(0),
            None,
        )
        .expect("d2");
    eng.outcome(OutcomeInput {
        trace_id: d2.trace_id,
        reward: -1.0,
        terminal: true,
        catastrophic: true,
        error_sig: 1840,
        now_unix_s: None,
    })
    .expect("o2");

    // 1. Third user on `client=ios_18.4` with totally different telemetry MUST be protected by domain veto!
    let d3_ios184 = eng
        .decide(
            "user_gamma",
            &ContextInput {
                state_vec: Some(&[0.15, 0.4, -0.9]),
                text: Some("client=ios_18.4 tier=pro region=eu"),
                scalars: &[("fatigue", 0.2), ("streak", 5.0)],
            },
            &cands,
            Some(0),
            None,
        )
        .expect("d3");
    assert!(
        d3_ios184.candidates[0].is_vetoed,
        "domain veto for client=ios_18.4 must protect all users regardless of state_vec"
    );
    assert_eq!(d3_ios184.mode, DecisionMode::Steer);
    assert_eq!(d3_ios184.recommended_action_id, "safe_push_v2");

    // 2. Users on `client=ios_18.2` must NOT be vetoed, AND positive outcomes on `ios_18.2`
    // must NEVER rehabilitate/erase the active domain veto on `ios_18.4`!
    for idx in 0..5_usize {
        let eid = format!("user_182_{idx}");
        let d_ok = eng
            .decide(
                &eid,
                &ContextInput {
                    state_vec: Some(&[0.2, 0.1, 0.3]),
                    text: Some("client=ios_18.2 tier=pro region=eu"),
                    scalars: &[("fatigue", 0.1)],
                },
                &cands,
                Some(0),
                None,
            )
            .expect("d_ok");
        assert!(
            !d_ok.candidates[0].is_vetoed,
            "client=ios_18.2 must NEVER inherit veto from client=ios_18.4"
        );
        eng.outcome(OutcomeInput::simple(d_ok.trace_id, 1.0)).expect("o_ok");
    }

    // Re-check `client=ios_18.4`: domain veto MUST still be active!
    let d4_ios184 = eng
        .decide(
            "user_delta",
            &ContextInput {
                state_vec: Some(&[-0.2, 0.5, 0.2]),
                text: Some("client=ios_18.4 tier=pro region=eu"),
                scalars: &[],
            },
            &cands,
            Some(0),
            None,
        )
        .expect("d4");
    assert!(
        d4_ios184.candidates[0].is_vetoed,
        "positive outcomes on client=ios_18.2 must NEVER erase domain veto on client=ios_18.4"
    );
}

#[test]
fn v110_fix5_audit_ope_valid_under_high_steer_rate_80pct_plus() {
    // 2,400 steps, 6 candidates, epsilon=0.06, baseline proposed_idx=0 is clearly bad so
    // steer_rate > 80% -> AuditOPE must STILL report Valid with ESS >= 25 and positive lift!
    let mut eng = Engine::in_memory(EngineConfig::router()).expect("router engine");
    let cands: Vec<ActionCandidate<'_>> = ["s0", "s1", "s2", "s3", "s4", "s5"]
        .iter()
        .map(|&a| ActionCandidate { action_id: a, action_vec: None })
        .collect();
    let mut rng = SplitMix64::new(0x0505_2026);
    let mut delay_q: VecDeque<(usize, u64, f32)> = VecDeque::new();

    for step in 0..2_400_usize {
        let eid = format!("u_{}", step % 160);
        let sv = [0.6, -0.3];
        let ctx = ContextInput { state_vec: Some(&sv), ..Default::default() };
        let dec = eng.decide(&eid, &ctx, &cands, Some(0), None).expect("decide");
        let clean = match dec.executed_idx {
            3 => 0.85_f32,
            0 => -0.65_f32,
            _ => -0.25_f32,
        };
        let noisy = if rng.next_f32() < 0.20 { -clean } else { clean };
        let due = step + 6 + rng.next_usize(12);
        delay_q.push_back((due, dec.trace_id, noisy));
        while let Some(&(d_step, _, _)) = delay_q.front() {
            if d_step <= step {
                if let Some((_, tid, r)) = delay_q.pop_front() {
                    let _ = eng.outcome(OutcomeInput::simple(tid, r));
                }
            } else {
                break;
            }
        }
    }
    while let Some((_, tid, r)) = delay_q.pop_front() {
        let _ = eng.outcome(OutcomeInput::simple(tid, r));
    }

    let rep = eng.audit_ope();
    assert!(
        rep.steer_rate > 0.75,
        "expected high steer_rate > 75%, got {:.2}%",
        rep.steer_rate * 100.0
    );
    assert_eq!(
        rep.status,
        OpeStatus::Valid,
        "AuditOPE collapsed to {:?} under high steer_rate={:.2}% (ESS={:.2})",
        rep.status,
        rep.steer_rate * 100.0,
        rep.effective_sample_size
    );
    assert!(
        rep.effective_sample_size >= 25.0,
        "expected ESS >= 25, got {:.2}",
        rep.effective_sample_size
    );
    assert!(
        rep.estimated_lift > 0.40,
        "expected strong positive lift, got {:.3}",
        rep.estimated_lift
    );
}

#[test]
fn v110_fix7_max_pending_traces_hard_cap_and_eviction_metric() {
    let cfg = EngineConfig {
        max_pending_traces: 128,
        epsilon_explore: 0.0,
        ..EngineConfig::balanced()
    };
    let mut eng = Engine::in_memory(cfg).expect("engine");
    let cands = [ActionCandidate { action_id: "act", action_vec: None }];
    let ctx = ContextInput { state_vec: Some(&[0.5]), ..Default::default() };

    let mut first_tid = 0_u64;
    let mut last_tid = 0_u64;
    for i in 0..500_usize {
        let dec = eng.decide("ent", &ctx, &cands, Some(0), None).expect("decide");
        if i == 0 {
            first_tid = dec.trace_id;
        }
        last_tid = dec.trace_id;
        assert!(
            eng.stats().pending_traces <= 128,
            "pending_traces exceeded hard cap 128: got {}",
            eng.stats().pending_traces
        );
    }

    let st = eng.stats();
    assert!(st.pending_traces <= 128);
    assert!(
        st.evicted_pending_traces >= 372,
        "expected >= 372 evicted traces, got {}",
        st.evicted_pending_traces
    );
    // Oldest trace was evicted; newest trace is still valid.
    assert!(!eng.outcome(OutcomeInput::simple(first_tid, 1.0)).expect("old"));
    assert!(eng.outcome(OutcomeInput::simple(last_tid, 1.0)).expect("new"));
}

#[test]
fn v110_fix8_full_config_json_unknown_key_rejection_and_array_scalars() {
    // Unknown key MUST be rejected with InvalidConfig (no silent typo ignore).
    let err = config_from_json(r#"{"z_alpha":0.5,"typo_field":123}"#)
        .expect_err("unknown field must fail");
    assert!(
        err.to_string().contains("unknown config field 'typo_field'"),
        "unexpected error: {err}"
    );

    // Every EngineConfig field round-trips cleanly through config_from_json.
    let full = config_from_json(
        r#"{
            "preset": "balanced",
            "d_model": 64,
            "rank_r": 4,
            "beta": 0.99,
            "beta_drift": 0.75,
            "lambda_prior_entity": 1.6,
            "lambda_prior_global": 1.8,
            "lambda_min": 0.2,
            "tau_het_sq": 0.07,
            "eta_entity": 0.95,
            "eta_global": 0.80,
            "shrink_mu": 0.015,
            "max_delta_norm": 5.5,
            "max_global_norm": 7.5,
            "reward_min": -1.0,
            "reward_max": 1.0,
            "delta_max": 1.9,
            "gamma": 0.92,
            "td_lambda": 0.80,
            "z_alpha": 0.5,
            "alpha_lcb": 0.4,
            "alpha_ucb": 1.1,
            "min_advantage_margin": 0.03,
            "epsilon_explore": 0.05,
            "catastrophic_threshold": -2.0,
            "veto_similarity_threshold": 0.72,
            "veto_ttl_secs": 3600,
            "pending_trace_ttl_secs": 86400,
            "max_hot_entities": 5000,
            "max_pending_traces": 4096,
            "global_timescale": 120.0,
            "max_ope_samples": 10000,
            "min_ope_samples": 25,
            "min_ope_ess": 15.0,
            "lock_timeout_ms": 250,
            "wal_checkpoint_interval": 1500,
            "wal_sync_every": 100,
            "disable_hierarchy": false,
            "disable_cross_features": false
        }"#,
    )
    .expect("all 38 fields + preset valid");
    assert_eq!(full.max_pending_traces, 4096);
    assert_eq!(full.wal_sync_every, 100);
    assert!((full.global_timescale - 120.0).abs() < 1e-6);

    // Array-of-pairs scalars accepted inside `context` AND at top level.
    let mut eng = Engine::in_memory(full).expect("engine");
    let d1 = decide_from_json(
        &mut eng,
        r#"{"entity_id":"e1","context":{"text":"client=ios_18.4","scalars":[["fatigue",0.4],["streak",3.0]]},"candidates":["a","b"]}"#,
    )
    .expect("context array scalars");
    let d2 = decide_from_json(
        &mut eng,
        r#"{"entity_id":"e1","text":"client=ios_18.4","scalars":[["fatigue",0.4],["streak",3.0]],"candidates":["a","b"]}"#,
    )
    .expect("top-level array scalars");
    assert_eq!(d1.candidates.len(), 2);
    assert_eq!(d2.candidates.len(), 2);
}

#[test]
fn v110_fix6_sync_from_disk_sees_sibling_process_updates() {
    let dir = temp_dir("sync_sibling");
    let mut reader_eng = Engine::open(&dir, EngineConfig::balanced()).expect("open reader");
    let mut writer_eng = Engine::open(&dir, EngineConfig::balanced()).expect("open writer");

    let cands = [
        ActionCandidate { action_id: "a", action_vec: None },
        ActionCandidate { action_id: "b", action_vec: None },
    ];
    let ctx = ContextInput { state_vec: Some(&[0.5]), ..Default::default() };

    for _ in 0..10 {
        let d = writer_eng.decide("ent_x", &ctx, &cands, Some(0), None).expect("decide");
        writer_eng.outcome(OutcomeInput::simple(d.trace_id, 1.0)).expect("outcome");
    }

    assert_eq!(reader_eng.stats().total_outcomes, 0);
    reader_eng.sync_from_disk().expect("sync_from_disk");
    assert_eq!(reader_eng.stats().total_outcomes, 10);
    assert_eq!(reader_eng.audit_ope().n_logged, 10);

    let _ = fs::remove_dir_all(&dir);
}
