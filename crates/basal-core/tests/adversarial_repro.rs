#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Self-red-team adversarial test suite (`adversarial_repro.rs`):
//! 12 strict stress and corner-case tests attempting to break `basal-core` and `basal-cli`.

use basal_core::storage::FileLockGuard;
use basal_core::{
    ActionCandidate, BasalError, ContextInput, DecisionMode, Engine, EngineConfig, OpeStatus,
    OutcomeInput,
};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("basal-repro-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn find_basal_bin() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().and_then(|p| p.parent()).expect("workspace root");
    let release = root.join("target").join("release").join("basal");
    if release.exists() {
        return release;
    }
    let debug = root.join("target").join("debug").join("basal");
    if debug.exists() {
        return debug;
    }
    panic!("basal CLI binary not found; build with `cargo build -p basal-cli`");
}

#[test]
fn t01_xor_context_reversal_and_no_cross_ablation() {
    let cands = [
        ActionCandidate {
            action_id: "push_hard",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "deload_soft",
            action_vec: None,
        },
    ];
    let fresh = ContextInput {
        state_vec: Some(&[-1.0]),
        ..Default::default()
    };
    let fatigued = ContextInput {
        state_vec: Some(&[1.0]),
        ..Default::default()
    };

    let run = |disable_cross: bool| -> (String, String) {
        let mut eng = Engine::in_memory(EngineConfig {
            epsilon_explore: 0.0,
            disable_cross_features: disable_cross,
            ..Default::default()
        })
        .expect("init");
        for step in 0..48 {
            let (ctx, is_fresh) = if step % 2 == 0 {
                (&fresh, true)
            } else {
                (&fatigued, false)
            };
            let prop = (step / 2) % 2;
            let dec = eng.decide("ath_xor", ctx, &cands, Some(prop), None).expect("decide");
            let reward = match (is_fresh, dec.executed_action_id.as_str()) {
                (true, "push_hard") => 1.0,
                (true, "deload_soft") => -0.3,
                (false, "push_hard") => -0.75,
                (false, "deload_soft") => 1.0,
                _ => 0.0,
            };
            eng.outcome(OutcomeInput::simple(dec.trace_id, reward)).expect("outcome");
        }
        let d_fresh = eng.decide("ath_xor", &fresh, &cands, Some(1), None).expect("fresh");
        let d_fat = eng.decide("ath_xor", &fatigued, &cands, Some(0), None).expect("fatigued");
        (d_fresh.recommended_action_id, d_fat.recommended_action_id)
    };

    let (full_fresh, full_fat) = run(false);
    assert_eq!(full_fresh, "push_hard");
    assert_eq!(full_fat, "deload_soft");

    // Ablation without cross-features cannot reverse action preference across opposite states.
    let (lin_fresh, lin_fat) = run(true);
    assert!(
        !(lin_fresh == "push_hard" && lin_fat == "deload_soft"),
        "linear concat without cross-features unexpectedly solved XOR: {lin_fresh} / {lin_fat}"
    );
}

#[test]
fn t02_100k_updates_no_nan_or_non_positive_sigma() {
    let mut eng = Engine::in_memory(EngineConfig {
        epsilon_explore: 0.04,
        beta: 0.992,
        ..Default::default()
    })
    .expect("init");
    let cands = [
        ActionCandidate {
            action_id: "a0",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "a1",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "a2",
            action_vec: None,
        },
    ];
    let mut x = 0x1234_5678_u64;
    for step in 0..100_000_u64 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let s0 = (((x >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
        let s1 = (((x >> 16) as u16) as f32 / (u16::MAX as f32)) * 2.0 - 1.0;
        let ctx = ContextInput {
            state_vec: Some(&[s0, s1]),
            ..Default::default()
        };
        let dec = eng
            .decide("stress_entity", &ctx, &cands, Some(0), None)
            .expect("decide");
        assert!(dec.sigma_diff.is_finite() && dec.sigma_diff >= 0.0);
        for c in &dec.candidates {
            assert!(
                c.q_hat.is_finite() && c.sigma.is_finite() && c.sigma > 0.0,
                "invalid numerical value at step {step}: q={} sigma={}",
                c.q_hat,
                c.sigma
            );
        }
        let reward = if (step % 7) == 0 { -0.7 } else { 0.8 };
        eng.outcome(OutcomeInput::simple(dec.trace_id, reward)).expect("outcome");
    }
}

#[test]
fn t03_two_outliers_resilient_vs_six_drift_failures_adapt() {
    let mut eng = Engine::in_memory(EngineConfig {
        epsilon_explore: 0.0,
        beta: 0.992,
        beta_drift: 0.78,
        z_alpha: 1.25,
        ..Default::default()
    })
    .expect("init");
    let cands = [
        ActionCandidate {
            action_id: "strat_a",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "strat_b",
            action_vec: None,
        },
    ];
    let ctx = ContextInput {
        state_vec: Some(&[0.9, -0.4, 0.3]),
        ..Default::default()
    };

    // Train stable preference: strat_a = +0.9, strat_b = +0.1.
    for i in 0..32 {
        let prop = if i % 4 == 0 { 1 } else { 0 };
        let dec = eng.decide("u_drift", &ctx, &cands, Some(prop), None).expect("decide");
        let r = if dec.executed_action_id == "strat_a" { 0.9 } else { 0.1 };
        eng.outcome(OutcomeInput::simple(dec.trace_id, r)).expect("outcome");
    }
    let before = eng.decide("u_drift", &ctx, &cands, Some(1), None).expect("before");
    assert_eq!(before.recommended_action_id, "strat_a");
    let _ = eng.outcome(OutcomeInput::simple(before.trace_id, 0.9));

    // Inject 2 exogenous outlier failures (-0.75, non-catastrophic) -> policy must NOT flip!
    for _ in 0..2 {
        let dec = eng.decide("u_drift", &ctx, &cands, Some(0), None).expect("outlier");
        assert_eq!(dec.executed_action_id, "strat_a");
        eng.outcome(OutcomeInput {
            trace_id: dec.trace_id,
            reward: -0.75,
            terminal: true,
            catastrophic: false,
            error_sig: 0,
            now_unix_s: None,
        })
        .expect("outcome");
    }
    let after_two = eng.decide("u_drift", &ctx, &cands, Some(0), None).expect("after2");
    assert_eq!(
        after_two.recommended_action_id, "strat_a",
        "2 random outliers must not flip a trained policy"
    );
    let _ = eng.outcome(OutcomeInput::simple(after_two.trace_id, -0.75));

    // Now simulate real Concept Drift: 6 systematic failures on strat_a + positive signal on strat_b.
    for step in 0..6 {
        let dec = eng.decide("u_drift", &ctx, &cands, Some(0), None).expect("drift");
        let r = if dec.executed_action_id == "strat_a" { -0.75 } else { 0.95 };
        eng.outcome(OutcomeInput {
            trace_id: dec.trace_id,
            reward: r,
            terminal: true,
            catastrophic: false,
            error_sig: 0,
            now_unix_s: None,
        })
        .expect("outcome");
        if step == 2 {
            // Also sample strat_b once after drift.
            let d_b = eng.decide("u_drift", &ctx, &cands, Some(1), None).expect("sample_b");
            eng.outcome(OutcomeInput::simple(d_b.trace_id, 0.95)).expect("outcome_b");
        }
    }
    let after_drift = eng.decide("u_drift", &ctx, &cands, Some(0), None).expect("after_drift");
    assert_eq!(
        after_drift.recommended_action_id, "strat_b",
        "6 systematic failures after Concept Drift must retrain policy to strat_b (q_a={}, q_b={})",
        after_drift.candidates[0].q_hat,
        after_drift.candidates[1].q_hat
    );
}

#[test]
fn t04_one_shot_veto_scoped_and_triple_rehabilitation() {
    let mut eng = Engine::in_memory(EngineConfig {
        epsilon_explore: 0.0,
        veto_ttl_secs: 60,
        ..Default::default()
    })
    .expect("init");
    eng.set_clock_unix_s(Some(10_000));

    let ctx_bad = ContextInput {
        text: Some("edited schema.proto without codegen"),
        ..Default::default()
    };
    let cands_pair = [
        ActionCandidate {
            action_id: "go_test",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "go_generate",
            action_vec: None,
        },
    ];
    let cand_single = [ActionCandidate {
        action_id: "go_test",
        action_vec: None,
    }];
    let cand_sibling = [ActionCandidate {
        action_id: "go_generate",
        action_vec: None,
    }];

    // Arm 1-shot veto on go_test.
    let d0 = eng.decide("repo_v", &ctx_bad, &cands_pair, Some(0), None).expect("d0");
    eng.outcome(OutcomeInput {
        trace_id: d0.trace_id,
        reward: -1.0,
        terminal: true,
        catastrophic: true,
        error_sig: 7,
        now_unix_s: Some(10_000),
    })
    .expect("catastrophic");

    // 1. Blocks go_test, steers to go_generate; sibling action alone is NOT vetoed!
    let d1 = eng.decide("repo_v", &ctx_bad, &cands_pair, Some(0), None).expect("d1");
    assert_eq!(d1.mode, DecisionMode::Steer);
    assert_eq!(d1.recommended_action_id, "go_generate");
    assert!(d1.candidates[0].is_vetoed);
    assert!(!d1.candidates[1].is_vetoed);

    let d_sib = eng.decide("repo_v", &ctx_bad, &cand_sibling, Some(0), None).expect("sib");
    assert_eq!(d_sib.mode, DecisionMode::Pass);

    // Path A: bump_context_version rehabilitates immediately.
    eng.bump_context_version("repo_v").expect("bump");
    let d_rehab_a = eng.decide("repo_v", &ctx_bad, &cand_single, Some(0), None).expect("rehab_a");
    assert_eq!(d_rehab_a.mode, DecisionMode::Pass);

    // Re-arm and test Path B: TTL expiry.
    eng.outcome(OutcomeInput {
        trace_id: d_rehab_a.trace_id,
        reward: -1.0,
        terminal: true,
        catastrophic: true,
        error_sig: 8,
        now_unix_s: Some(10_000),
    })
    .expect("rearm");
    assert_eq!(
        eng.decide("repo_v", &ctx_bad, &cand_single, Some(0), None).expect("vetoed").mode,
        DecisionMode::Veto
    );
    eng.set_clock_unix_s(Some(10_065));
    let d_rehab_b = eng.decide("repo_v", &ctx_bad, &cand_single, Some(0), None).expect("rehab_b");
    assert_eq!(d_rehab_b.mode, DecisionMode::Pass);

    // Re-arm and test Path C: positive Outcome rehabilitates immediately.
    eng.outcome(OutcomeInput {
        trace_id: d_rehab_b.trace_id,
        reward: -1.0,
        terminal: true,
        catastrophic: true,
        error_sig: 9,
        now_unix_s: Some(10_065),
    })
    .expect("rearm2");
    let d_veto_again = eng.decide("repo_v", &ctx_bad, &cand_single, Some(0), None).expect("veto2");
    assert_eq!(d_veto_again.mode, DecisionMode::Veto);
    eng.outcome(OutcomeInput {
        trace_id: d_veto_again.trace_id,
        reward: 1.0,
        terminal: true,
        catastrophic: false,
        error_sig: 0,
        now_unix_s: Some(10_066),
    })
    .expect("positive_rehab");
    let d_rehab_c = eng.decide("repo_v", &ctx_bad, &cand_single, Some(0), None).expect("rehab_c");
    assert_eq!(d_rehab_c.mode, DecisionMode::Pass);
}

#[test]
fn t05_config_mismatch_rejected_without_corruption() {
    let dir = temp_dir("mismatch");
    let cands = [ActionCandidate {
        action_id: "act",
        action_vec: None,
    }];
    {
        let mut eng = Engine::open(&dir, EngineConfig::default()).expect("open 64/4");
        let d = eng
            .decide("e1", &ContextInput { text: Some("hello"), ..Default::default() }, &cands, Some(0), None)
            .expect("decide");
        eng.outcome(OutcomeInput::simple(d.trace_id, 0.9)).expect("outcome");
        eng.compact().expect("compact");
    }

    let before_global = fs::read(dir.join("global.bsnp")).expect("read global");
    let before_wal = fs::read(dir.join("journal.bwal")).expect("read wal");

    // Attempt to open with d_model=128 -> ConfigMismatch.
    let err_d = Engine::open(
        &dir,
        EngineConfig {
            d_model: 128,
            ..Default::default()
        },
    )
    .err()
    .expect("must fail on d_model mismatch");
    assert!(matches!(
        err_d,
        BasalError::ConfigMismatch {
            field: "d_model",
            stored: 64,
            requested: 128
        }
    ));

    // Attempt to open with rank_r=8 -> ConfigMismatch.
    let err_r = Engine::open(
        &dir,
        EngineConfig {
            rank_r: 8,
            ..Default::default()
        },
    )
    .err()
    .expect("must fail on rank_r mismatch");
    assert!(matches!(
        err_r,
        BasalError::ConfigMismatch {
            field: "rank_r",
            stored: 4,
            requested: 8
        }
    ));

    // Disk files must remain untouched.
    assert_eq!(fs::read(dir.join("global.bsnp")).expect("after global"), before_global);
    assert_eq!(fs::read(dir.join("journal.bwal")).expect("after wal"), before_wal);

    // Original config still opens cleanly with persisted updates intact.
    let reopened = Engine::open(&dir, EngineConfig::default()).expect("reopen ok");
    assert_eq!(reopened.stats().global_updates, 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t06_truncated_bwal_tail_recovery() {
    let dir = temp_dir("trunc");
    let cands = [ActionCandidate {
        action_id: "op",
        action_vec: None,
    }];
    {
        let mut eng = Engine::open(
            &dir,
            EngineConfig {
                wal_checkpoint_interval: 0,
                ..Default::default()
            },
        )
        .expect("open");
        for i in 0..50 {
            let d = eng
                .decide(
                    "ent_wal",
                    &ContextInput {
                        state_vec: Some(&[(i as f32) * 0.01]),
                        ..Default::default()
                    },
                    &cands,
                    Some(0),
                    None,
                )
                .expect("decide");
            eng.outcome(OutcomeInput::simple(d.trace_id, 0.7)).expect("outcome");
        }
    }

    // Append a torn half-written WAL frame to simulate sudden power loss / SIGKILL.
    {
        let mut f = OpenOptions::new()
            .append(true)
            .open(dir.join("journal.bwal"))
            .expect("open wal");
        f.write_all(&[1_u8, 80, 0, 0, 0, 0xde, 0xad, 0xbe, 0xef, 0x11, 0x22])
            .expect("append torn bytes");
    }

    let reopened = Engine::open(&dir, EngineConfig::default()).expect("reopen cleanly");
    assert_eq!(reopened.stats().global_updates, 50);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t07_eight_concurrent_threads_zero_lost_updates() {
    let dir = Arc::new(temp_dir("conc8"));
    let threads = 8_usize;
    let ops_per_thread = 25_usize;

    let mut handles = Vec::new();
    for tid in 0..threads {
        let dir_c = Arc::clone(&dir);
        handles.push(thread::spawn(move || {
            let mut eng = Engine::open(
                dir_c.as_ref(),
                EngineConfig {
                    lock_timeout_ms: 5_000,
                    wal_checkpoint_interval: 80,
                    ..Default::default()
                },
            )
            .expect("open concurrent");
            let cands = [
                ActionCandidate {
                    action_id: "fast",
                    action_vec: None,
                },
                ActionCandidate {
                    action_id: "safe",
                    action_vec: None,
                },
            ];
            for i in 0..ops_per_thread {
                let eid = format!("worker_{tid}");
                let d = eng
                    .decide(
                        &eid,
                        &ContextInput {
                            state_vec: Some(&[1.0, (i as f32) * 0.05]),
                            ..Default::default()
                        },
                        &cands,
                        Some(0),
                        None,
                    )
                    .expect("decide");
                let ok = eng.outcome(OutcomeInput::simple(d.trace_id, 0.85)).expect("outcome");
                assert!(ok, "trace {} must be applied", d.trace_id);
            }
            eng.flush().expect("flush");
        }));
    }

    for h in handles {
        h.join().expect("thread join");
    }

    let final_eng = Engine::open(dir.as_ref(), EngineConfig::default()).expect("reopen final");
    assert_eq!(
        final_eng.stats().global_updates as usize,
        threads * ops_per_thread,
        "lost updates detected under 8 concurrent threads"
    );

    let _ = fs::remove_dir_all(dir.as_ref());
}

#[test]
fn t08_locked_state_dir_hook_fails_open_under_250ms() {
    let dir = temp_dir("lockfailopen");
    let bin = find_basal_bin();

    // Warm up binary loader cache (avoids first-exec OS codesign latency distorting lock timing).
    let _ = Command::new(&bin).arg("--version").output();

    // Hold exclusive lock externally on basal.lock.
    let _guard = FileLockGuard::acquire(&dir, 1_000).expect("hold external lock");

    let start = Instant::now();
    let mut child = Command::new(&bin)
        .args([
            "hook",
            "pre-tool",
            "--state-dir",
            dir.to_str().expect("dir str"),
            "--lock-timeout-ms",
            "120",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn basal hook");

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(
            br#"{"session_id":"s1","tool_name":"Bash","tool_input":{"command":"go test ./..."}}"#,
        );
    }
    let out = child.wait_with_output().expect("wait hook");
    let elapsed = start.elapsed();

    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "{}");
    assert!(
        elapsed < Duration::from_millis(250),
        "hook hung for {:?} under held lock (must fail-open < 250 ms)",
        elapsed
    );

    drop(_guard);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t09_parallel_sessions_isolated_one_time_deny() {
    let dir = temp_dir("sessions");
    let repo_dir = dir.join("sample-repo");
    fs::create_dir_all(repo_dir.join(".git")).expect("fake git");
    let state_dir = dir.join("state");
    let bin = find_basal_bin();

    let run_hook = |sub: &str, payload: &str| -> String {
        let mut child = Command::new(&bin)
            .args([
                "hook",
                sub,
                "--state-dir",
                state_dir.to_str().expect("state"),
                "--format",
                "claude",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn");
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(payload.as_bytes());
        }
        let out = child.wait_with_output().expect("wait");
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    let cwd_str = repo_dir.to_str().expect("cwd");
    let pre_a = format!(
        r#"{{"session_id":"session-a","cwd":"{cwd_str}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
    );
    let post_a_fail = format!(
        r#"{{"session_id":"session-a","cwd":"{cwd_str}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}},"exit_code":1}}"#
    );
    let pre_b = format!(
        r#"{{"session_id":"session-b","cwd":"{cwd_str}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
    );

    // 1. session-a runs and fails catastrophically -> arms 1-shot repo veto.
    assert_eq!(run_hook("pre-tool", &pre_a), "{}");
    assert_eq!(run_hook("post-tool", &post_a_fail), "{}");

    // 2. session-a retries -> receives 1-time deny.
    let deny_a1 = run_hook("pre-tool", &pre_a);
    assert!(deny_a1.contains("deny"), "expected session-a deny, got {deny_a1}");

    // 3. session-a retries a second time -> passes `{}` (no infinite deadlock).
    let pass_a2 = run_hook("pre-tool", &pre_a);
    assert_eq!(pass_a2, "{}", "second attempt in session-a must not deadlock");

    // 4. Parallel session-b in the same repo STILL receives its own independent 1-time deny!
    let deny_b1 = run_hook("pre-tool", &pre_b);
    assert!(
        deny_b1.contains("deny"),
        "session-b must receive independent 1-time deny, got {deny_b1}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t10_unicode_cyrillic_emoji_and_oversized_payload() {
    let mut eng = Engine::in_memory(EngineConfig::default()).expect("init");
    let cands = [
        ActionCandidate {
            action_id: "действие_альфа_🚀",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "action_beta_✅",
            action_vec: None,
        },
    ];

    // Multi-byte UTF-8 text (Cyrillic, CJK, emoji, error codes, flags).
    let rich_text = "Сбой SQLSTATE_23505 при проверке миграции --strict-mode 日本語 🚀🔥💡";
    let d = eng
        .decide(
            "сущность_кириллица_🚀",
            &ContextInput {
                text: Some(rich_text),
                scalars: &[("повторы", 2.0)],
                state_vec: None,
            },
            &cands,
            Some(0),
            None,
        )
        .expect("unicode decide");
    assert!(eng.outcome(OutcomeInput::simple(d.trace_id, 0.9)).expect("outcome"));

    // Oversized > 64 KiB payload containing multi-byte chars -> clean InvalidInput error, zero panic!
    let huge = "Кириллица🚀".repeat(8_000);
    assert!(huge.len() > 65_536);
    let err = eng
        .decide(
            "huge_test",
            &ContextInput {
                text: Some(&huge),
                ..Default::default()
            },
            &cands,
            Some(0),
            None,
        )
        .expect_err("must reject > 64 KiB payload");
    assert!(matches!(err, BasalError::InvalidInput(_)));
}

#[test]
fn t11_audit_ope_honest_positivity_and_ci_coverage() {
    let cands = [
        ActionCandidate {
            action_id: "bad_default",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "good_alt",
            action_vec: None,
        },
    ];
    let ctx = ContextInput {
        state_vec: Some(&[1.0, 0.5]),
        ..Default::default()
    };

    // Part A: epsilon_explore = 0.0 -> must honestly return InsufficientOverlap.
    let mut eng_det = Engine::in_memory(EngineConfig {
        epsilon_explore: 0.0,
        ..Default::default()
    })
    .expect("init det");
    for _ in 0..80 {
        let d = eng_det.decide("u0", &ctx, &cands, Some(0), None).expect("d");
        let r = if d.executed_idx == 1 { 0.8 } else { -0.4 };
        eng_det.outcome(OutcomeInput::simple(d.trace_id, r)).expect("o");
    }
    let rep_det = eng_det.audit_ope();
    assert_eq!(rep_det.status, OpeStatus::InsufficientOverlap);

    // Part B: epsilon_explore = 0.08 -> Valid and 95% CI covers true lift (+1.0 when steered).
    let mut eng_exp = Engine::in_memory(EngineConfig {
        epsilon_explore: 0.08,
        z_alpha: 1.2,
        ..Default::default()
    })
    .expect("init exp");
    // Warm up policy first, then collect OPE evaluation on fresh engine with known rewards.
    let mut rng = 0x9988_7766_5544_3322_u64;
    let mut true_rec_sum = 0.0_f64;
    let mut true_prop_sum = 0.0_f64;
    let n = 1_500_usize;
    for _ in 0..n {
        let d = eng_exp.decide("u_ope", &ctx, &cands, Some(0), None).expect("d");
        let mean_of = |idx: usize| if idx == 1 { 0.75_f64 } else { -0.25_f64 };
        true_rec_sum += mean_of(d.recommended_idx);
        true_prop_sum += mean_of(d.proposed_idx);

        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let noise = (((rng >> 40) as f64) / 16_777_216.0 - 0.5) * 0.4;
        let obs = (mean_of(d.executed_idx) + noise) as f32;
        eng_exp.outcome(OutcomeInput::simple(d.trace_id, obs)).expect("o");
    }
    let true_lift = ((true_rec_sum - true_prop_sum) / (n as f64)) as f32;
    let rep = eng_exp.audit_ope();
    assert_eq!(rep.status, OpeStatus::Valid);
    assert!(
        true_lift >= rep.ci95_low - 0.05 && true_lift <= rep.ci95_high + 0.05,
        "true_lift={true_lift:.4} outside CI95=[{:.4}, {:.4}] (est={:.4})",
        rep.ci95_low,
        rep.ci95_high,
        rep.estimated_lift
    );
}

#[test]
fn t12_delayed_outcome_cold_evicted_shard_reloads_and_updates() {
    let dir = temp_dir("coldevict");
    let cands = [
        ActionCandidate {
            action_id: "strat_x",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "strat_y",
            action_vec: None,
        },
    ];
    let ctx = ContextInput {
        state_vec: Some(&[0.8, -0.6]),
        ..Default::default()
    };

    let mut eng = Engine::open(
        &dir,
        EngineConfig {
            max_hot_entities: 4,
            epsilon_explore: 0.0,
            ..Default::default()
        },
    )
    .expect("open small hot cache");

    // Create decision for `cold_target` and record initial Q estimate.
    let d_cold = eng
        .decide("cold_target", &ctx, &cands, Some(0), None)
        .expect("d_cold");
    let q_before = d_cold.candidates[0].q_hat;

    // Touch 32 other entities so `cold_target` is strictly evicted to cold shard on disk.
    for i in 0..32 {
        let eid = format!("evictor_{i}");
        let _ = eng.decide(&eid, &ctx, &cands, Some(0), None).expect("evictor");
    }
    assert!(eng.stats().hot_entities <= 4);

    // Deliver delayed outcome for the evicted `cold_target` trace_id.
    let applied = eng
        .outcome(OutcomeInput::simple(d_cold.trace_id, 1.0))
        .expect("delayed outcome");
    assert!(applied, "delayed outcome for cold-evicted entity must succeed");
    assert_eq!(eng.stats().global_updates, 1);

    // Subsequent decide for `cold_target` must reflect the updated weights!
    let d_after = eng
        .decide("cold_target", &ctx, &cands, Some(0), None)
        .expect("d_after");
    assert!(
        d_after.candidates[0].q_hat > q_before + 0.05,
        "expected Q to increase after cold reload update: before={q_before}, after={}",
        d_after.candidates[0].q_hat
    );

    let _ = fs::remove_dir_all(&dir);
}


#[test]
fn t13_ope_survives_checkpoint_flush_and_reopen() {
    let dir = temp_dir("ope_persist");
    let cands = [
        ActionCandidate {
            action_id: "default_a",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "better_b",
            action_vec: None,
        },
    ];
    let ctx = ContextInput {
        state_vec: Some(&[0.8, -0.4]),
        ..Default::default()
    };

    let (before_n, before_lift, before_status) = {
        let mut eng = Engine::open(
            &dir,
            EngineConfig {
                epsilon_explore: 0.08,
                wal_checkpoint_interval: 1_000,
                ..Default::default()
            },
        )
        .expect("open ope_persist");
        for i in 0..2_500_usize {
            let d = eng.decide("ope_ent", &ctx, &cands, Some(0), None).expect("decide");
            let r = if d.executed_idx == 1 { 0.85 } else { -0.35 };
            let _ = eng
                .outcome(OutcomeInput::simple(d.trace_id, if i % 10 == 0 { -r } else { r }))
                .expect("outcome");
        }
        eng.flush().expect("flush");
        let rep = eng.audit_ope();
        (rep.n_logged, rep.estimated_lift, rep.status)
    };

    assert_eq!(before_n, 2_500);
    assert_eq!(before_status, OpeStatus::Valid);

    let reopened = Engine::open(
        &dir,
        EngineConfig {
            epsilon_explore: 0.08,
            ..Default::default()
        },
    )
    .expect("reopen ope_persist");
    let after = reopened.audit_ope();
    assert_eq!(after.n_logged, 2_500, "OPE samples lost across checkpoint/reopen");
    assert_eq!(after.status, OpeStatus::Valid);
    assert!(
        (after.estimated_lift - before_lift).abs() < 1e-5,
        "OPE lift mismatch after reopen: before={before_lift}, after={}",
        after.estimated_lift
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t14_default_config_noisy_binary_rewards_no_false_veto() {
    // Strictly EngineConfig::default() with NO overrides on 30% noisy binary +1/-1 rewards,
    // 1 entity, 8 candidates -> 0 false vetoes and converges to the true optimum!
    let mut eng = Engine::in_memory(EngineConfig::default()).expect("default engine");
    let cands: Vec<ActionCandidate<'_>> = [
        "arm_0", "arm_1", "arm_2", "arm_3", "arm_4", "arm_5", "arm_6", "arm_7",
    ]
    .iter()
    .map(|&a| ActionCandidate {
        action_id: a,
        action_vec: None,
    })
    .collect();
    let ctx = ContextInput {
        state_vec: Some(&[0.9, -0.3, 0.5]),
        ..Default::default()
    };

    let mut rng = 0x1414_2026_u64;
    let opt_idx = 5_usize;
    let mut late_hits = 0_usize;
    let total_steps = 350_usize;

    let mut pulls = [0_usize; 8];
    let mut last_evals = Vec::new();
    for step in 0..total_steps {
        let dec = eng
            .decide("single_tenant", &ctx, &cands, Some(0), None)
            .expect("decide");
        // Zero false vetoes from ordinary noisy -1.0 rewards!
        for c in &dec.candidates {
            assert!(
                !c.is_vetoed,
                "false veto on {} at step {step} with default config",
                c.action_id
            );
        }
        pulls[dec.executed_idx] += 1;
        if step + 1 == total_steps {
            last_evals = dec.candidates.clone();
        }
        if step >= 250 && dec.recommended_idx == opt_idx {
            late_hits += 1;
        }
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let noisy = ((rng >> 40) as f32 / 16_777_216.0) < 0.30;
        let clean = if dec.executed_idx == opt_idx { 1.0_f32 } else { -1.0_f32 };
        let obs = if noisy { -clean } else { clean };
        eng.outcome(OutcomeInput::simple(dec.trace_id, obs)).expect("outcome");
    }

    assert!(
        late_hits >= 80,
        "expected convergence to arm_5 on single entity with 8 arms under 30% noise, got {late_hits}/100; pulls={pulls:?}; evals={last_evals:?}"
    );
}

#[test]
fn t15_domain_veto_requires_two_positive_confirmations_to_clear() {
    let mut eng = Engine::in_memory(EngineConfig {
        epsilon_explore: 0.0,
        ..Default::default()
    })
    .expect("init");
    let ctx = ContextInput {
        text: Some("deploy breaking migration v99 without lock timeout"),
        ..Default::default()
    };
    let cands = [ActionCandidate {
        action_id: "apply_ddl",
        action_vec: None,
    }];

    // Two independent entities hit catastrophic failure -> domain veto armed.
    for ent in ["svc_a", "svc_b"] {
        let d = eng.decide(ent, &ctx, &cands, Some(0), None).expect("d");
        eng.outcome(OutcomeInput {
            trace_id: d.trace_id,
            reward: -1.0,
            terminal: true,
            catastrophic: true,
            error_sig: 500,
            now_unix_s: None,
        })
        .expect("cat");
    }

    // Fresh third entity `svc_c` sees the shared domain veto immediately.
    let d_c1 = eng.decide("svc_c", &ctx, &cands, Some(0), None).expect("c1");
    assert_eq!(d_c1.mode, DecisionMode::Veto);

    // 1 single positive outcome (from svc_c) must NOT clear the 2-entity domain veto!
    eng.outcome(OutcomeInput::simple(d_c1.trace_id, 1.0)).expect("pos1");
    let d_d1 = eng.decide("svc_d", &ctx, &cands, Some(0), None).expect("d1");
    assert_eq!(
        d_d1.mode,
        DecisionMode::Veto,
        "single positive outcome must not clear a 2-entity domain veto"
    );

    // Second independent positive confirmation (from svc_d) DOES rehabilitate the domain veto!
    eng.outcome(OutcomeInput::simple(d_d1.trace_id, 1.0)).expect("pos2");
    let d_e1 = eng.decide("svc_e", &ctx, &cands, Some(0), None).expect("e1");
    assert_eq!(
        d_e1.mode,
        DecisionMode::Pass,
        "2 independent positive confirmations must rehabilitate the domain veto"
    );
}

#[test]
fn t16_hierarchical_variance_cold_global_not_underestimated() {
    let cands = [
        ActionCandidate {
            action_id: "act_0",
            action_vec: None,
        },
        ActionCandidate {
            action_id: "act_1",
            action_vec: None,
        },
    ];
    let ctx = ContextInput {
        state_vec: Some(&[0.7, -0.5, 0.2]),
        ..Default::default()
    };

    let mut eng_hier = Engine::in_memory(EngineConfig {
        epsilon_explore: 0.0,
        disable_hierarchy: false,
        ..Default::default()
    })
    .expect("hier");
    let mut eng_flat = Engine::in_memory(EngineConfig {
        epsilon_explore: 0.0,
        disable_hierarchy: true,
        ..Default::default()
    })
    .expect("flat");

    let d_h = eng_hier
        .decide("cold_u", &ctx, &cands, Some(0), None)
        .expect("dh");
    let d_f = eng_flat
        .decide("cold_u", &ctx, &cands, Some(0), None)
        .expect("df");

    assert_eq!(d_h.mode, DecisionMode::Pass, "cold start must never false-steer");
    assert!(
        d_h.candidates[0].sigma >= d_f.candidates[0].sigma,
        "hierarchical cold sigma ({}) must not underestimate single-entity sigma ({})",
        d_h.candidates[0].sigma,
        d_f.candidates[0].sigma
    );
}

#[test]
fn t17_parallel_tool_batch_cli_hook_isolation() {
    let dir = temp_dir("hook_batch_cli");
    let repo_dir = dir.join("batch-repo");
    fs::create_dir_all(repo_dir.join(".git")).expect("git");
    let state_dir = dir.join("state");
    let bin = find_basal_bin();

    let run_hook = |sub: &str, payload: &str| -> String {
        let mut child = Command::new(&bin)
            .args([
                "hook",
                sub,
                "--state-dir",
                state_dir.to_str().expect("state"),
                "--format",
                "claude",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn");
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(payload.as_bytes());
        }
        let out = child.wait_with_output().expect("wait");
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    let cwd = repo_dir.to_str().expect("cwd");
    let pre_a = format!(
        r#"{{"session_id":"s-batch","tool_use_id":"call-A","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
    );
    let pre_b = format!(
        r#"{{"session_id":"s-batch","tool_use_id":"call-B","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"git status"}}}}"#
    );
    let post_a_fail = format!(
        r#"{{"session_id":"s-batch","tool_use_id":"call-A","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}},"exit_code":1}}"#
    );
    let post_b_ok = format!(
        r#"{{"session_id":"s-batch","tool_use_id":"call-B","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"git status"}},"exit_code":0}}"#
    );

    assert_eq!(run_hook("pre-tool", &pre_a), "{}");
    assert_eq!(run_hook("pre-tool", &pre_b), "{}");
    assert_eq!(run_hook("post-tool", &post_a_fail), "{}");
    assert_eq!(run_hook("post-tool", &post_b_ok), "{}");

    // Innocent tool B passes cleanly; failing tool A gets 1-shot veto!
    let retry_b = format!(
        r#"{{"session_id":"s-batch","tool_use_id":"call-B2","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"git status"}}}}"#
    );
    let retry_a = format!(
        r#"{{"session_id":"s-batch","tool_use_id":"call-A2","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
    );
    assert_eq!(run_hook("pre-tool", &retry_b), "{}");
    let deny_a = run_hook("pre-tool", &retry_a);
    assert!(deny_a.contains("deny"), "expected tool A veto, got: {deny_a}");

    let _ = fs::remove_dir_all(&dir);
}
