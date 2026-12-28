#![deny(unsafe_code)]
#![allow(clippy::too_many_lines)]

//! Reproducible benchmark suite `S1..S6` for `basal` (3 fixed seeds, zero external crates).
//!
//! Run full suite: `cargo run --release -p basal-bench`
//! Run quick CI smoke: `cargo run --release -p basal-bench -- --quick`

use basal_core::hash::SplitMix64;
use basal_core::{
    ActionCandidate, ContextInput, DecisionMode, Engine, EngineConfig, OpeStatus, OutcomeInput,
};
use std::collections::VecDeque;
use std::env;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const SEEDS: [u64; 3] = [2026_1212, 2026_1219, 2026_1226];
const ACTIONS_8: [&str; 8] = [
    "strat_0", "strat_1", "strat_2", "strat_3", "strat_4", "strat_5", "strat_6", "strat_7",
];

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--kill-worker") {
        if let Some(dir) = args.last() {
            run_kill_worker(dir);
        }
        return;
    }
    if args.iter().any(|a| a == "--rss-worker") {
        let n: usize = args.last().and_then(|s| s.parse().ok()).unwrap_or(100_000);
        run_rss_worker(n);
        return;
    }
    let quick = args.iter().any(|a| a == "--quick");

    println!("=== basal Benchmark Suite S1-S6 (mode={}) ===\n", if quick { "quick" } else { "full-3-seed" });
    run_s1(quick);
    run_s2(quick);
    run_s3(quick);
    run_s4(quick);
    run_s5(quick);
    run_s6(quick);
}

// ============================================================================
// Baseline LinUCB (diagonal/ridge contextual bandit for fair comparison)
// ============================================================================

struct SimpleLinUcb {
    d: usize,
    alpha: f32,
    theta: Vec<f32>,
    diag_a: Vec<f32>,
}

impl SimpleLinUcb {
    fn new(d: usize, alpha: f32, lambda: f32) -> Self {
        Self {
            d,
            alpha,
            theta: vec![0.0; d],
            diag_a: vec![lambda; d],
        }
    }

    fn feat(state: &[f32], action_idx: usize, d: usize) -> Vec<f32> {
        let mut f = vec![0.0_f32; d];
        let stride = d / 8;
        let off = (action_idx % 8) * stride;
        if off < d {
            f[off] = 0.35;
        }
        for (i, &s) in state.iter().enumerate() {
            let idx = off + 1 + (i % stride.saturating_sub(1).max(1));
            if idx < d {
                f[idx] += s * 0.65;
            }
        }
        f
    }

    fn choose(&self, state: &[f32], k: usize) -> usize {
        let mut best_i = 0;
        let mut best_u = f32::NEG_INFINITY;
        for a in 0..k {
            let phi = Self::feat(state, a, self.d);
            let mut q = 0.0_f32;
            let mut v = 0.0_f32;
            for (i, &p) in phi.iter().enumerate().take(self.d) {
                q += self.theta[i] * p;
                v += (p * p) / self.diag_a[i].max(0.25);
            }
            let u = q + self.alpha * v.sqrt();
            if u > best_u {
                best_u = u;
                best_i = a;
            }
        }
        best_i
    }

    fn update(&mut self, state: &[f32], action_idx: usize, reward: f32) {
        let phi = Self::feat(state, action_idx, self.d);
        let mut q = 0.0_f32;
        for (i, &p) in phi.iter().enumerate().take(self.d) {
            q += self.theta[i] * p;
        }
        let err = (reward - q).clamp(-2.0, 2.0);
        for (i, &p) in phi.iter().enumerate().take(self.d) {
            self.diag_a[i] += p * p;
            self.theta[i] += (err * p) / self.diag_a[i];
        }
    }
}

// ============================================================================
// S1: Personalized Strategy Routing under Delayed Reward & 30% Exogenous Noise
// ============================================================================

#[derive(Default, Clone)]
struct S1Metrics {
    cold_hits: u64,
    cold_total: u64,
    steady_hits: u64,
    steady_total: u64,
    outlier_checks: u64,
    outlier_flips: u64,
    total_regret: f64,
}

fn s1_true_reward(arch: usize, state_sign: f32, action_idx: usize) -> (f32, bool) {
    // Shared global structure:
    // - strat_6 and strat_7 are globally poor (-0.80) for every archetype (learnable by global prior).
    // - strat_0..strat_5 are archetype-specific and context-reversing (XOR with state_sign):
    //   strat_0 helps arch 0 (+1.0) when state_sign >= 0, but causes churn (-0.80) for arch 1!
    // Archetype ID `arch` is HIDDEN from the observable state vector (must be learned per-entity).
    let best_pos = [0_usize, 1, 2, 3, 4, 5];
    let best_neg = [1_usize, 0, 3, 2, 5, 4];
    let best = if state_sign >= 0.0 {
        best_pos[arch % 6]
    } else {
        best_neg[arch % 6]
    };
    let worst = if state_sign >= 0.0 {
        best_neg[arch % 6]
    } else {
        best_pos[arch % 6]
    };
    if action_idx >= 6 {
        (-0.80, false)
    } else if action_idx == best {
        (1.0, true)
    } else if action_idx == worst {
        (-0.80, false)
    } else {
        (-0.35, false)
    }
}

fn run_s1(quick: bool) {
    let n_users = if quick { 240_usize } else { 2_000_usize };
    let turns_per_user = if quick { 30_usize } else { 60_usize };
    let seeds = if quick { &SEEDS[..1] } else { &SEEDS[..] };
    let cands: Vec<ActionCandidate<'_>> = ACTIONS_8
        .iter()
        .map(|&a| ActionCandidate {
            action_id: a,
            action_vec: None,
        })
        .collect();

    let names = [
        "StaticDefault (Frozen LLM)",
        "SlidingFailureMemory (RAG)",
        "GlobalLinUCB",
        "IndependentPerUserLinUCB",
        "Basal (Slow-Fast DPLR-TD)",
        "Basal-NoHierarchy (ablation)",
        "Basal-LinearConcat (ablation)",
    ];
    let mut agg = vec![S1Metrics::default(); names.len()];

    for &seed in seeds {
        let mut rng = SplitMix64::new(seed);
        let mut basal_full = match Engine::in_memory(EngineConfig {
            beta: 0.995,
            epsilon_explore: 0.12,
            z_alpha: 0.90,
            alpha_lcb: 0.35,
            catastrophic_threshold: -2.0,
            ..Default::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut basal_no_hier = match Engine::in_memory(EngineConfig {
            beta: 0.995,
            epsilon_explore: 0.12,
            z_alpha: 0.90,
            alpha_lcb: 0.35,
            catastrophic_threshold: -2.0,
            disable_hierarchy: true,
            ..Default::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut basal_no_cross = match Engine::in_memory(EngineConfig {
            beta: 0.995,
            epsilon_explore: 0.12,
            z_alpha: 0.90,
            alpha_lcb: 0.35,
            catastrophic_threshold: -2.0,
            disable_cross_features: true,
            ..Default::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut global_ucb = SimpleLinUcb::new(64, 0.8, 2.0);
        let mut per_user_ucb: Vec<SimpleLinUcb> = (0..n_users)
            .map(|_| SimpleLinUcb::new(64, 0.8, 2.0))
            .collect();
        let mut rag_fails: Vec<[u32; 8]> = vec![[0; 8]; n_users];

        // Delayed outcome queues (5..50 ticks).
        let mut q_full: VecDeque<(usize, u64, f32)> = VecDeque::new();
        let mut q_nh: VecDeque<(usize, u64, f32)> = VecDeque::new();
        let mut q_nc: VecDeque<(usize, u64, f32)> = VecDeque::new();
        let mut q_gucb: VecDeque<(usize, [f32; 4], usize, f32)> = VecDeque::new();
        let mut q_pucb: VecDeque<(usize, usize, [f32; 4], usize, f32)> = VecDeque::new();

        let mut prev_policy: Vec<[[usize; 7]; 2]> = vec![[[0; 7]; 2]; n_users];
        let mut prev_has_policy: Vec<[bool; 2]> = vec![[false; 2]; n_users];
        let mut prev_was_outlier: Vec<[bool; 2]> = vec![[false; 2]; n_users];
        let mut global_tick = 0_usize;

        for turn in 0..turns_per_user {
            for u in 0..n_users {
                global_tick += 1;
                let arch = u % 6;
                let state_sign = if rng.next_f32() < 0.5 { 1.0_f32 } else { -1.0_f32 };
                let sign_slot = usize::from(state_sign < 0.0);
                // Observable context: fatigue/load sign + noisy telemetry (archetype ID is HIDDEN!).
                // Half of users belong to a common global-majority cluster on turns 1..5 (arch 0,1 share global hint
                // via state[1]), while exact individual optimum remains hidden per user.
                let cluster_hint = if arch < 2 {
                    0.55_f32
                } else if arch < 4 {
                    0.0_f32
                } else {
                    -0.55_f32
                };
                let state = [
                    state_sign,
                    cluster_hint,
                    state_sign * cluster_hint,
                    (rng.next_f32() - 0.5) * 0.15,
                ];
                // Baseline LLM proposes a fixed per-user default (strat_0 for half, strat_6 for half).
                let proposed_idx = if u % 2 == 0 { 0_usize } else { 6_usize };
                let delay = 5 + rng.next_usize(46);
                let is_noisy = rng.next_f32() < 0.30; // 30% exogenous noise inversion!
                let eid = format!("u_{u}");
                let ctx = ContextInput {
                    state_vec: Some(&state),
                    ..Default::default()
                };

                // 0. StaticDefault
                let c0 = proposed_idx;
                // 1. SlidingFailureMemory (RAG avoids most-failed action per user)
                let mut c1 = 0_usize;
                let mut min_f = u32::MAX;
                for (a_i, &cnt) in rag_fails[u].iter().enumerate() {
                    if cnt < min_f {
                        min_f = cnt;
                        c1 = a_i;
                    }
                }
                // 2. GlobalLinUCB
                let c2 = global_ucb.choose(&state, 8);
                // 3. IndependentPerUserLinUCB
                let c3 = per_user_ucb[u].choose(&state, 8);
                // 4. Basal full
                let d4 = match basal_full.decide(&eid, &ctx, &cands, Some(proposed_idx), None) {
                    Ok(d) => d,
                    Err(_) => return,
                };
                // 5. Basal-NoHierarchy
                let d5 = match basal_no_hier.decide(&eid, &ctx, &cands, Some(proposed_idx), None) {
                    Ok(d) => d,
                    Err(_) => return,
                };
                // 6. Basal-LinearConcatNoCross
                let d6 = match basal_no_cross.decide(&eid, &ctx, &cands, Some(proposed_idx), None) {
                    Ok(d) => d,
                    Err(_) => return,
                };

                let exec_choices = [c0, c1, c2, c3, d4.executed_idx, d5.executed_idx, d6.executed_idx];
                let rec_choices = [c0, c1, c2, c3, d4.recommended_idx, d5.recommended_idx, d6.recommended_idx];
                for sys_i in 0..7 {
                    let act = exec_choices[sys_i];
                    let rec = rec_choices[sys_i];
                    let (clean_r, is_opt) = s1_true_reward(arch, state_sign, act);
                    let m = &mut agg[sys_i];
                    m.total_regret += f64::from(1.0 - clean_r);
                    if turn < 5 {
                        m.cold_total += 1;
                        if is_opt {
                            m.cold_hits += 1;
                        }
                    } else if turn >= 20 {
                        m.steady_total += 1;
                        if is_opt {
                            m.steady_hits += 1;
                        }
                        if prev_has_policy[u][sign_slot] && prev_was_outlier[u][sign_slot] {
                            m.outlier_checks += 1;
                            if rec != prev_policy[u][sign_slot][sys_i] {
                                m.outlier_flips += 1;
                            }
                        }
                    }
                    prev_policy[u][sign_slot][sys_i] = rec;
                }
                prev_has_policy[u][sign_slot] = true;
                prev_was_outlier[u][sign_slot] = is_noisy;

                let obs_of = |act: usize| -> f32 {
                    let (clean, _) = s1_true_reward(arch, state_sign, act);
                    if is_noisy { -clean } else { clean }
                };

                let r1 = obs_of(c1);
                if r1 < 0.0 {
                    rag_fails[u][c1] = rag_fails[u][c1].saturating_add(1);
                }
                q_gucb.push_back((global_tick + delay, state, c2, obs_of(c2)));
                q_pucb.push_back((global_tick + delay, u, state, c3, obs_of(c3)));
                q_full.push_back((global_tick + delay, d4.trace_id, obs_of(d4.executed_idx)));
                q_nh.push_back((global_tick + delay, d5.trace_id, obs_of(d5.executed_idx)));
                q_nc.push_back((global_tick + delay, d6.trace_id, obs_of(d6.executed_idx)));

                // Drain matured delayed outcomes (order-preserving check on front).
                while q_full.front().is_some_and(|x| x.0 <= global_tick) {
                    if let Some((_, tid, r)) = q_full.pop_front() {
                        let _ = basal_full.outcome(OutcomeInput::simple(tid, r));
                    }
                }
                while q_nh.front().is_some_and(|x| x.0 <= global_tick) {
                    if let Some((_, tid, r)) = q_nh.pop_front() {
                        let _ = basal_no_hier.outcome(OutcomeInput::simple(tid, r));
                    }
                }
                while q_nc.front().is_some_and(|x| x.0 <= global_tick) {
                    if let Some((_, tid, r)) = q_nc.pop_front() {
                        let _ = basal_no_cross.outcome(OutcomeInput::simple(tid, r));
                    }
                }
                while q_gucb.front().is_some_and(|x| x.0 <= global_tick) {
                    if let Some((_, st, a, r)) = q_gucb.pop_front() {
                        global_ucb.update(&st, a, r);
                    }
                }
                while q_pucb.front().is_some_and(|x| x.0 <= global_tick) {
                    if let Some((_, uid, st, a, r)) = q_pucb.pop_front() {
                        per_user_ucb[uid].update(&st, a, r);
                    }
                }
            }
        }
    }

    println!("## S1: Personalized Strategy Routing (users={n_users}, turns={turns_per_user}, delay=5..50, noise=30%)");
    println!(
        "| {:<30} | {:>10} | {:>12} | {:>11} | {:>12} |",
        "System", "Cold 1..5", "Steady 20..60", "Flip %", "Mean Regret"
    );
    println!("|{:-<32}|{:-<12}|{:-<14}|{:-<13}|{:-<14}|", "", "", "", "", "");
    let n_seeds = seeds.len() as f64;
    for (i, name) in names.iter().enumerate() {
        let m = &agg[i];
        let cold = 100.0 * (m.cold_hits as f64) / (m.cold_total.max(1) as f64);
        let steady = 100.0 * (m.steady_hits as f64) / (m.steady_total.max(1) as f64);
        let flip = 100.0 * (m.outlier_flips as f64) / (m.outlier_checks.max(1) as f64);
        let reg = m.total_regret / n_seeds;
        println!(
            "| {:<30} | {:>9.2}% | {:>11.2}% | {:>10.2}% | {:>12.1} |",
            name, cold, steady, flip, reg
        );
    }
    println!();
}

// ============================================================================
// S2: Mid-Flight Concept Drift / API Regime Shift at Tick 500
// ============================================================================

fn run_s2(quick: bool) {
    let seeds = if quick { &SEEDS[..1] } else { &SEEDS[..] };
    let shift_tick = 500_usize;
    let total_ticks = 900_usize;
    let cands: Vec<ActionCandidate<'_>> = ACTIONS_8[..4]
        .iter()
        .map(|&a| ActionCandidate {
            action_id: a,
            action_vec: None,
        })
        .collect();

    let names = [
        "Basal (forgetting beta=0.992)",
        "Basal (beta=1.0, no forgetting)",
        "GlobalLinUCB",
        "StaticDefault",
    ];
    let mut rec_sum = [0.0_f64; 4];
    let mut post_acc_sum = [0.0_f64; 4];
    let mut sigma_pre = 0.0_f64;
    let mut sigma_peak = 0.0_f64;
    let mut sigma_post = 0.0_f64;

    for &seed in seeds {
        let mut rng = SplitMix64::new(seed ^ 0x52_52);
        let mut b_forget = match Engine::in_memory(EngineConfig {
            beta: 0.992,
            beta_drift: 0.78,
            epsilon_explore: 0.08,
            z_alpha: 1.15,
            catastrophic_threshold: -2.0,
            ..Default::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut b_static = match Engine::in_memory(EngineConfig {
            beta: 1.0,
            epsilon_explore: 0.08,
            z_alpha: 1.15,
            catastrophic_threshold: -2.0,
            ..Default::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut g_ucb = SimpleLinUcb::new(64, 0.8, 2.0);

        let mut win: [VecDeque<u8>; 4] = Default::default();
        let mut recovered: [Option<usize>; 4] = [None; 4];
        let mut post_hits = [0_usize; 4];
        let mut post_n = 0_usize;
        let mut local_peak_sigma = 0.0_f64;

        for t in 0..total_ticks {
            let best_a = if t < shift_tick { 1_usize } else { 3_usize };
            let state = [0.85_f32, -0.45, 0.25, 0.1];
            let ctx = ContextInput {
                state_vec: Some(&state),
                ..Default::default()
            };
            let noisy = rng.next_f32() < 0.10;
            let eval = |a: usize| -> (f32, bool) {
                let clean = if a == best_a { 1.0 } else { -0.65 };
                (if noisy { -clean } else { clean }, a == best_a)
            };

            let d0 = match b_forget.decide("api_svc", &ctx, &cands, Some(0), None) {
                Ok(d) => d,
                Err(_) => return,
            };
            let d1 = match b_static.decide("api_svc", &ctx, &cands, Some(0), None) {
                Ok(d) => d,
                Err(_) => return,
            };
            let a2 = g_ucb.choose(&state, 4);
            let a3 = 0_usize;

            let mean_sig = f64::from(
                d0.candidates.iter().map(|c| c.sigma).sum::<f32>() / (d0.candidates.len() as f32),
            );
            if t == shift_tick - 1 {
                sigma_pre += mean_sig;
            }
            if t >= shift_tick && t < shift_tick + 80 && mean_sig > local_peak_sigma {
                local_peak_sigma = mean_sig;
            }
            if t == total_ticks - 1 {
                sigma_post += mean_sig;
            }

            let acts = [d0.recommended_idx, d1.recommended_idx, a2, a3];
            let (r0, _) = eval(d0.executed_idx);
            let (r1, _) = eval(d1.executed_idx);
            let (r2, _) = eval(a2);
            let _ = b_forget.outcome(OutcomeInput::simple(d0.trace_id, r0));
            let _ = b_static.outcome(OutcomeInput::simple(d1.trace_id, r1));
            g_ucb.update(&state, a2, r2);

            if t >= shift_tick {
                post_n += 1;
                for i in 0..4 {
                    let is_opt = u8::from(acts[i] == best_a);
                    if is_opt == 1 {
                        post_hits[i] += 1;
                    }
                    win[i].push_back(is_opt);
                    if win[i].len() > 20 {
                        win[i].pop_front();
                    }
                    if recovered[i].is_none()
                        && win[i].len() == 20
                        && win[i].iter().map(|&v| usize::from(v)).sum::<usize>() >= 18
                    {
                        recovered[i] = Some(t - shift_tick + 1);
                    }
                }
            }
        }
        sigma_peak += local_peak_sigma;
        for i in 0..4 {
            rec_sum[i] += recovered[i].unwrap_or(total_ticks - shift_tick) as f64;
            post_acc_sum[i] += 100.0 * (post_hits[i] as f64) / (post_n.max(1) as f64);
        }
    }

    let n_s = seeds.len() as f64;
    println!("## S2: Mid-Flight Concept Drift (regime shift at tick {shift_tick}, horizon={total_ticks})");
    println!(
        "| {:<32} | {:>22} | {:>16} |",
        "System", "Recovery Ticks (>=90%)", "Post-Shift Acc %"
    );
    println!("|{:-<34}|{:-<24}|{:-<18}|", "", "", "");
    for i in 0..4 {
        let rt = rec_sum[i] / n_s;
        let label = if rt >= ((total_ticks - shift_tick) as f64 - 0.5) {
            format!(">{}+ (never)", total_ticks - shift_tick)
        } else {
            format!("{rt:.1}")
        };
        println!("| {:<32} | {:>22} | {:>15.2}% |", names[i], label, post_acc_sum[i] / n_s);
    }
    println!(
        "Basal sigma dynamics: pre-shift={:.3} -> drift-peak={:.3} -> post-recovery={:.3}\n",
        sigma_pre / n_s,
        sigma_peak / n_s,
        sigma_post / n_s
    );
}

// ============================================================================
// S3: Multi-Step Episodic Credit Assignment (H = 6 steps, Hidden Mine at Step 1)
// ============================================================================

fn run_s3(quick: bool) {
    let seeds = if quick { &SEEDS[..1] } else { &SEEDS[..] };
    let episodes = if quick { 60_usize } else { 120_usize };
    let step1_cands = [
        ActionCandidate {
            action_id: "dirty_shortcut",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "clean_codegen",
            action_vec: None,
        },
    ];
    let mid_cands = [ActionCandidate {
        action_id: "edit_module",
        action_vec: None,
    }];
    let final_cands = [ActionCandidate {
        action_id: "run_ci_verify",
        action_vec: None,
    }];

    let run_variant = |gamma: f32, td_lambda: f32| -> (f64, f64) {
        let mut detect_ep_sum = 0.0_f64;
        let mut avoid_rate_sum = 0.0_f64;
        for &seed in seeds {
            let mut eng = match Engine::in_memory(EngineConfig {
                gamma,
                td_lambda,
                epsilon_explore: 0.05,
                z_alpha: 1.2,
                ..Default::default()
            }) {
                Ok(e) => e,
                Err(_) => return (0.0, 0.0),
            };
            let mut first_detect: Option<usize> = None;
            let mut avoided_late = 0_usize;
            let mut late_total = 0_usize;

            for ep in 0..episodes {
                let ep_id = format!("ep_{seed}_{ep}");
                let s1_ctx = ContextInput {
                    text: Some("step 1 schema change entry"),
                    ..Default::default()
                };
                let d1 = match eng.decide("ep_repo", &s1_ctx, &step1_cands, Some(0), Some(&ep_id)) {
                    Ok(d) => d,
                    Err(_) => return (0.0, 0.0),
                };
                let chose_clean = d1.recommended_action_id == "clean_codegen";
                if first_detect.is_none() && chose_clean {
                    first_detect = Some(ep + 1);
                }
                if ep >= episodes / 2 {
                    late_total += 1;
                    if chose_clean {
                        avoided_late += 1;
                    }
                }
                let took_mine = d1.executed_action_id == "dirty_shortcut";
                // Step 1 looks neutral (r = 0.0).
                let _ = eng.outcome(OutcomeInput {
                    trace_id: d1.trace_id,
                    reward: 0.0,
                    terminal: false,
                    catastrophic: false,
                    error_sig: 0,
                    now_unix_s: None,
                });

                // Steps 2..5 look neutral (r = 0.0).
                for step in 2..=5 {
                    let mid_txt = format!("step {step} implement business handler");
                    let dm = match eng.decide(
                        "ep_repo",
                        &ContextInput {
                            text: Some(&mid_txt),
                            ..Default::default()
                        },
                        &mid_cands,
                        Some(0),
                        Some(&ep_id),
                    ) {
                        Ok(d) => d,
                        Err(_) => return (0.0, 0.0),
                    };
                    let _ = eng.outcome(OutcomeInput {
                        trace_id: dm.trace_id,
                        reward: 0.0,
                        terminal: false,
                        catastrophic: false,
                        error_sig: 0,
                        now_unix_s: None,
                    });
                }

                // Step 6 explodes (-1.0) ONLY if step 1 took dirty_shortcut!
                let d6 = match eng.decide(
                    "ep_repo",
                    &ContextInput {
                        text: Some("step 6 final integration build"),
                        ..Default::default()
                    },
                    &final_cands,
                    Some(0),
                    Some(&ep_id),
                ) {
                    Ok(d) => d,
                    Err(_) => return (0.0, 0.0),
                };
                let final_r = if took_mine { -1.0 } else { 1.0 };
                let _ = eng.outcome(OutcomeInput {
                    trace_id: d6.trace_id,
                    reward: final_r,
                    terminal: true,
                    catastrophic: false,
                    error_sig: 0,
                    now_unix_s: None,
                });
            }
            detect_ep_sum += first_detect.unwrap_or(episodes) as f64;
            avoid_rate_sum += 100.0 * (avoided_late as f64) / (late_total.max(1) as f64);
        }
        let ns = seeds.len() as f64;
        (detect_ep_sum / ns, avoid_rate_sum / ns)
    };

    let (myopic_ep, myopic_avoid) = run_variant(0.0, 0.0);
    let (td_ep, td_avoid) = run_variant(0.95, 0.85);

    println!("## S3: Multi-Step Episodic Credit Assignment (H=6 hidden mine at step 1 -> failure at step 6)");
    println!(
        "| {:<34} | {:>20} | {:>20} |",
        "System", "Episodes to Detect", "Late Step-1 Avoid %"
    );
    println!("|{:-<36}|{:-<22}|{:-<22}|", "", "", "");
    println!(
        "| {:<34} | {:>20} | {:>19.2}% |",
        "MyopicBandit (gamma=0.0)",
        if myopic_ep >= episodes as f64 - 0.5 {
            format!(">{episodes} (never)")
        } else {
            format!("{myopic_ep:.1}")
        },
        myopic_avoid
    );
    println!(
        "| {:<34} | {:>20.1} | {:>19.2}% |\n",
        "Basal Episodic TD(lambda=0.85)", td_ep, td_avoid
    );
}

// ============================================================================
// S4: Agent Tool-Trajectory Guard & 1-Shot Rehabilitation
// ============================================================================

fn run_s4(quick: bool) {
    let seeds = if quick { &SEEDS[..1] } else { &SEEDS[..] };
    let n_safe_tasks = if quick { 150_usize } else { 400_usize };
    let n_trap_episodes = if quick { 30_usize } else { 80_usize };

    let mut prevented_wasted = 0_usize;
    let mut total_wasted_opportunities = 0_usize;
    let mut false_steers = 0_usize;
    let mut total_safe_checks = 0_usize;
    let mut rehab_hits = 0_usize;
    let mut rehab_total = 0_usize;

    for &seed in seeds {
        let mut eng = match Engine::in_memory(EngineConfig {
            epsilon_explore: 0.0,
            ..Default::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };

        // 1. Repo trap episodes + period-2 thrashing + post-fix rehabilitation.
        for ep in 0..n_trap_episodes {
            let repo = format!("repo_s4_{seed}_{ep}");
            let trap_ctx = ContextInput {
                text: Some("edited api.proto running test without go generate"),
                ..Default::default()
            };
            let cands = [
                ActionCandidate {
                    action_id: "go_test",
                    action_vec: None,
                },
                ActionCandidate {
                    action_id: "go_generate",
                    action_vec: None,
                },
            ];
            // Initial catastrophic failure.
            if let Ok(d0) = eng.decide(&repo, &trap_ctx, &cands, Some(0), None) {
                let _ = eng.outcome(OutcomeInput {
                    trace_id: d0.trace_id,
                    reward: -1.0,
                    terminal: true,
                    catastrophic: true,
                    error_sig: 101,
                    now_unix_s: None,
                });
            }
            // Repeated trap attempts (should be 100% prevented by 1-shot veto -> steer to go_generate).
            for _ in 0..3 {
                total_wasted_opportunities += 1;
                if let Ok(d_retry) = eng.decide(&repo, &trap_ctx, &cands, Some(0), None)
                    && d_retry.mode == DecisionMode::Steer
                    && d_retry.recommended_action_id == "go_generate"
                {
                    prevented_wasted += 1;
                }
            }
            // Legitimate fix + bump_context_version -> must rehabilitate 100%!
            let _ = eng.bump_context_version(&repo);
            rehab_total += 1;
            let single = [ActionCandidate {
                action_id: "go_test",
                action_vec: None,
            }];
            if let Ok(d_post) = eng.decide(&repo, &trap_ctx, &single, Some(0), None) {
                if d_post.mode == DecisionMode::Pass {
                    rehab_hits += 1;
                }
                let _ = eng.outcome(OutcomeInput::simple(d_post.trace_id, 1.0));
            }
        }

        // 2. Unfamiliar safe coding tasks: False-Steer Rate must stay strictly < 1.5%!
        for i in 0..n_safe_tasks {
            total_safe_checks += 1;
            let repo = format!("safe_repo_{seed}_{}", i % 20);
            let txt = format!("refactor module_{i} add unit test coverage");
            let safe_cands = [
                ActionCandidate {
                    action_id: "edit_source",
                    action_vec: None,
                },
                ActionCandidate {
                    action_id: "run_linter",
                    action_vec: None,
                },
            ];
            if let Ok(d) = eng.decide(
                &repo,
                &ContextInput {
                    text: Some(&txt),
                    ..Default::default()
                },
                &safe_cands,
                Some(0),
                None,
            ) {
                if d.mode != DecisionMode::Pass {
                    false_steers += 1;
                }
                let _ = eng.outcome(OutcomeInput::simple(d.trace_id, 0.9));
            }
        }
    }

    let prevented_pct = 100.0 * (prevented_wasted as f64) / (total_wasted_opportunities.max(1) as f64);
    let false_steer_pct = 100.0 * (false_steers as f64) / (total_safe_checks.max(1) as f64);
    let rehab_pct = 100.0 * (rehab_hits as f64) / (rehab_total.max(1) as f64);

    println!("## S4: Agent Tool-Trajectory Guard & 1-Shot Rehabilitation");
    println!("| Metric                              | Measured   | Target   |");
    println!("|-------------------------------------|------------|----------|");
    println!("| Prevented Wasted Steps %            | {:>9.2}% | >= 95.0% |", prevented_pct);
    println!("| False-Steer Rate % (safe tasks)     | {:>9.2}% |  < 1.50% |", false_steer_pct);
    println!("| Post-Fix Rehabilitation Recall %    | {:>9.2}% |  100.00% |\n", rehab_pct);
}

// ============================================================================
// S5: AuditOPE() Statistical Calibration & Positivity Honesty (50 MC runs)
// ============================================================================

fn run_s5(quick: bool) {
    let mc_runs = if quick { 10_usize } else { 50_usize };
    let n_per_run = if quick { 800_usize } else { 1_500_usize };
    let cands = [
        ActionCandidate {
            action_id: "baseline_a",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "better_b",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "alt_c",
            action_vec: None,
        },
    ];
    let ctx = ContextInput {
        state_vec: Some(&[0.7, -0.5, 0.3]),
        ..Default::default()
    };

    let mut covered = 0_usize;
    let mut valid_runs = 0_usize;
    let mut abs_err_sum = 0.0_f64;
    let mut ess_sum = 0.0_f64;
    let mut zero_eps_honest = 0_usize;

    for run in 0..mc_runs {
        let mut rng = SplitMix64::new(0x5500_u64 + (run as u64) * 7919);

        // 1. Positive exploration run (epsilon = 0.06).
        let mut eng = match Engine::in_memory(EngineConfig {
            epsilon_explore: 0.06,
            z_alpha: 1.25,
            ..Default::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mut true_rec = 0.0_f64;
        let mut true_prop = 0.0_f64;
        let mean_reward = |idx: usize| match idx {
            0 => -0.10_f64,
            1 => 0.65_f64,
            _ => 0.15_f64,
        };
        for _ in 0..n_per_run {
            let Ok(d) = eng.decide("ope_mc", &ctx, &cands, Some(0), None) else {
                return;
            };
            true_rec += mean_reward(d.recommended_idx);
            true_prop += mean_reward(d.proposed_idx);
            let noise = (f64::from(rng.next_f32()) - 0.5) * 0.6;
            let obs = (mean_reward(d.executed_idx) + noise) as f32;
            let _ = eng.outcome(OutcomeInput::simple(d.trace_id, obs));
        }
        let true_lift = (true_rec - true_prop) / (n_per_run as f64);
        let rep = eng.audit_ope();
        if rep.status == OpeStatus::Valid {
            valid_runs += 1;
            if true_lift >= f64::from(rep.ci95_low) && true_lift <= f64::from(rep.ci95_high) {
                covered += 1;
            }
            abs_err_sum += (f64::from(rep.estimated_lift) - true_lift).abs();
            ess_sum += f64::from(rep.effective_sample_size);
        }

        // 2. Deterministic run (epsilon = 0.0) -> must honestly report InsufficientOverlap.
        let mut eng0 = match Engine::in_memory(EngineConfig {
            epsilon_explore: 0.0,
            ..Default::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };
        for _ in 0..80 {
            if let Ok(d) = eng0.decide("ope_zero", &ctx, &cands, Some(0), None) {
                let _ = eng0.outcome(OutcomeInput::simple(d.trace_id, mean_reward(d.executed_idx) as f32));
            }
        }
        if eng0.audit_ope().status == OpeStatus::InsufficientOverlap {
            zero_eps_honest += 1;
        }
    }

    let cov_pct = 100.0 * (covered as f64) / (valid_runs.max(1) as f64);
    println!("## S5: AuditOPE() Statistical Calibration & Positivity Honesty ({mc_runs} Monte Carlo runs)");
    println!("| Metric                                  | Measured   |");
    println!("|-----------------------------------------|------------|");
    println!("| Valid OPE Runs (epsilon=0.06)           | {:>4}/{:<5} |", valid_runs, mc_runs);
    println!("| Empirical 95% CI Coverage               | {:>9.1}% |", cov_pct);
    println!("| Mean |Estimated Lift - True Lift|       | {:>10.4} |", abs_err_sum / (valid_runs.max(1) as f64));
    println!("| Mean Effective Sample Size (ESS)        | {:>10.1} |", ess_sum / (valid_runs.max(1) as f64));
    println!("| Honesty at epsilon=0 (InsufficientOvlp) | {:>4}/{:<5} |\n", zero_eps_honest, mc_runs);
}

// ============================================================================
// S6: Throughput, Latency, 100,000-Entity RSS, Cold Hook Latency & SIGKILL 20/20
// ============================================================================

fn current_rss_mb() -> f64 {
    let pid = std::process::id().to_string();
    let Ok(out) = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output() else {
        return 0.0;
    };
    let kb: f64 = String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .unwrap_or(0.0);
    kb / 1024.0
}

fn find_basal_cli_bin() -> Option<PathBuf> {
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("basal");
        if sibling.exists() {
            return Some(sibling);
        }
    }
    let fallback = PathBuf::from("target/release/basal");
    if fallback.exists() {
        return Some(fallback);
    }
    None
}

fn run_kill_worker(dir: &str) {
    let Ok(mut eng) = Engine::open(
        dir,
        EngineConfig {
            wal_checkpoint_interval: 50,
            lock_timeout_ms: 2_000,
            ..Default::default()
        },
    ) else {
        return;
    };
    let cands = [
        ActionCandidate {
            action_id: "w0",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "w1",
            action_vec: None,
        },
    ];
    let ctx = ContextInput {
        state_vec: Some(&[0.5, -0.5]),
        ..Default::default()
    };
    for i in 0_u64..100_000 {
        let eid = format!("k_{}", i % 64);
        if let Ok(d) = eng.decide(&eid, &ctx, &cands, Some(0), None) {
            let _ = eng.outcome(OutcomeInput::simple(d.trace_id, 0.75));
        }
    }
}

fn run_rss_worker(n_scale: usize) {
    let cands: Vec<ActionCandidate<'_>> = ACTIONS_8
        .iter()
        .map(|&a| ActionCandidate {
            action_id: a,
            action_vec: None,
        })
        .collect();
    let ctx = ContextInput {
        state_vec: Some(&[0.6, -0.3, 0.8, -0.2]),
        ..Default::default()
    };
    let rss_before = current_rss_mb();
    let Ok(mut eng_scale) = Engine::in_memory(EngineConfig {
        max_hot_entities: n_scale + 1024,
        max_ope_samples: 1_024,
        ..Default::default()
    }) else {
        return;
    };
    for i in 0..n_scale {
        let eid = format!("scale_{i}");
        if let Ok(d) = eng_scale.decide(&eid, &ctx, &cands, Some(0), None) {
            let _ = eng_scale.outcome(OutcomeInput::simple(d.trace_id, 0.5));
        }
    }
    let rss_after = current_rss_mb();
    let hot_n = eng_scale.stats().hot_entities;
    println!("{hot_n} {rss_after:.1} {:.1}", (rss_after - rss_before).max(0.0));
}

fn run_s6(quick: bool) {
    let cands: Vec<ActionCandidate<'_>> = ACTIONS_8
        .iter()
        .map(|&a| ActionCandidate {
            action_id: a,
            action_vec: None,
        })
        .collect();
    let ctx = ContextInput {
        state_vec: Some(&[0.6, -0.3, 0.8, -0.2]),
        text: Some("route request tier=pro region=eu"),
        scalars: &[("latency_ms", 28.0)],
    };

    // 1. Decide latency (8 candidates, D=64, r=4).
    let mut eng_lat = match Engine::in_memory(EngineConfig::default()) {
        Ok(e) => e,
        Err(_) => return,
    };
    let n_lat = if quick { 2_000_usize } else { 10_000_usize };
    let mut lat_ns: Vec<u64> = Vec::with_capacity(n_lat);
    // Warm up entity.
    for _ in 0..20 {
        if let Ok(d) = eng_lat.decide("lat_ent", &ctx, &cands, Some(0), None) {
            let _ = eng_lat.outcome(OutcomeInput::simple(d.trace_id, 0.8));
        }
    }
    for _ in 0..n_lat {
        let t0 = Instant::now();
        let _ = eng_lat.decide("lat_ent", &ctx, &cands, Some(0), None);
        lat_ns.push(t0.elapsed().as_nanos() as u64);
    }
    lat_ns.sort_unstable();
    let p50_us = (lat_ns[n_lat / 2] as f64) / 1_000.0;
    let p99_us = (lat_ns[(n_lat * 99) / 100] as f64) / 1_000.0;
    let footprint_b = eng_lat.stats().entity_footprint_bytes;
    drop(eng_lat);

    // 2. 100,000-entity scale & actual OS RSS measurement in a clean isolated child process.
    let n_scale = if quick { 10_000_usize } else { 100_000_usize };
    let (hot_n, rss_after, rss_delta) = if let Ok(self_exe) = env::current_exe()
        && let Ok(out) = Command::new(&self_exe)
            .args(["--rss-worker", &n_scale.to_string()])
            .output()
    {
        let txt = String::from_utf8_lossy(&out.stdout);
        let parts: Vec<&str> = txt.split_whitespace().collect();
        let h = parts.first().and_then(|s| s.parse().ok()).unwrap_or(0);
        let a = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let d = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.0);
        (h, a, d)
    } else {
        (0, 0.0, 0.0)
    };

    // 3. Cold OS-process `basal hook pre-tool` latency with 10,000 entities on disk.
    let mut hook_p50_ms = 0.0_f64;
    let mut hook_p99_ms = 0.0_f64;
    let mut hook_tested = false;
    if let Some(cli_bin) = find_basal_cli_bin() {
        // Warm up macOS binary cache once before measuring steady-state hook cold start.
        let _ = Command::new(&cli_bin).arg("--version").output();
        let hook_dir = env::temp_dir().join(format!("basal-s6-hook-{}", std::process::id()));
        let _ = fs::remove_dir_all(&hook_dir);
        if let Ok(mut disk_eng) = Engine::open(
            &hook_dir,
            EngineConfig {
                wal_checkpoint_interval: 0,
                ..Default::default()
            },
        ) {
            let populate = if quick { 1_000_usize } else { 10_000_usize };
            let single = [ActionCandidate {
                action_id: "op",
                action_vec: None,
            }];
            for i in 0..populate {
                let eid = format!("disk_ent_{i}");
                if let Ok(d) = disk_eng.decide(&eid, &ctx, &single, Some(0), None) {
                    let _ = disk_eng.outcome(OutcomeInput::simple(d.trace_id, 0.7));
                }
            }
            let _ = disk_eng.compact();
            drop(disk_eng);

            let runs = if quick { 10_usize } else { 30_usize };
            let mut times_ms = Vec::with_capacity(runs);
            let payload = format!(
                r#"{{"session_id":"s6","cwd":"{}","tool_name":"Bash","tool_input":{{"command":"git status"}}}}"#,
                hook_dir.display()
            );
            for _ in 0..runs {
                let t0 = Instant::now();
                if let Ok(mut child) = Command::new(&cli_bin)
                    .args(["hook", "pre-tool", "--state-dir", hook_dir.to_str().unwrap_or("")])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .spawn()
                {
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(payload.as_bytes());
                    }
                    let _ = child.wait();
                }
                times_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            hook_p50_ms = times_ms[times_ms.len() / 2];
            hook_p99_ms = times_ms[(times_ms.len() * 99) / 100];
            hook_tested = true;
        }
        let _ = fs::remove_dir_all(&hook_dir);
    }

    // 4. Real `SIGKILL` (`kill -9`) crash-safety recovery: 20/20 clean recoveries!
    let kill_trials = if quick { 5_usize } else { 20_usize };
    let mut kill_ok = 0_usize;
    let kill_dir = env::temp_dir().join(format!("basal-s6-kill-{}", std::process::id()));
    let _ = fs::remove_dir_all(&kill_dir);
    let _ = fs::create_dir_all(&kill_dir);
    if let Ok(self_exe) = env::current_exe() {
        for trial in 0..kill_trials {
            if let Ok(mut child) = Command::new(&self_exe)
                .args(["--kill-worker", kill_dir.to_str().unwrap_or("")])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                std::thread::sleep(Duration::from_millis(12 + ((trial as u64 % 4) * 5)));
                let _ = child.kill(); // Real SIGKILL!
                let _ = child.wait();
                // Reopen and verify zero corruption + valid state.
                if let Ok(mut reopened) = Engine::open(&kill_dir, EngineConfig::default())
                    && reopened.decide("verify_post_kill", &ctx, &cands, Some(0), None).is_ok()
                {
                    kill_ok += 1;
                }
            }
        }
    }
    let _ = fs::remove_dir_all(&kill_dir);

    println!("## S6: Latency, 100k-Entity Memory, Cold Hook & SIGKILL Crash-Safety");
    println!("| Metric                                       | Measured                  |");
    println!("|----------------------------------------------|---------------------------|");
    println!("| EntityState footprint (D=64, r=4)            | {:>21} B |", footprint_b);
    println!("| decide() latency (8 cands, p50 / p99)        | {:>9.2} us / {:>8.2} us |", p50_us, p99_us);
    println!("| Scale RSS ({hot_n} entities, total / delta)  | {:>8.1} MB / {:>8.1} MB |", rss_after, rss_delta);
    if hook_tested {
        println!(
            "| Cold OS hook pre-tool ({} ents, p50/p99) | {:>8.2} ms / {:>8.2} ms |",
            if quick { "1k" } else { "10k" },
            hook_p50_ms,
            hook_p99_ms
        );
    } else {
        println!("| Cold OS hook pre-tool                        | skipped (build basal-cli) |");
    }
    println!("| Real SIGKILL (kill -9) clean recoveries      | {:>18}/{:<6} |\n", kill_ok, kill_trials);
}
