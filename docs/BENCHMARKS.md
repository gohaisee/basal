# `basal` Benchmark Protocol and Verified Results (`S1-S6`, v1.0.1)

All benchmarks are deterministic, self-contained, and reproducible via:

```bash
cargo build --release -p basal-cli -p basal-capi -p basal-bench
./target/release/basal-bench          # Full 3-seed suite
./target/release/basal-bench --quick  # Fast CI smoke mode
```

**Fixed seeds:** `[20261212, 20261219, 20261226]`
**Hardware measured:** Apple Silicon (`aarch64-apple-darwin`, Rust `1.92.0`, `--release`).
**Fairness invariant:** Every baseline receives the exact same stream of states, candidate sets, delayed reward queues, and exogenous noise inversions. Every non-default `EngineConfig` field used in a scenario is explicitly listed below.

---

## S1: Personalized Strategy Routing under Delayed Reward & 30% Exogenous Noise

- **Setup:** 2,000 heterogeneous users across 6 hidden reaction archetypes (archetype ID is not disclosed in `state_vec`), 8 candidate strategies, 60 turns per user, outcomes delayed by 5..50 ticks, 30% of observed rewards sign-inverted by exogenous noise. `strat_6` and `strat_7` are globally poor (`-0.80`), while `strat_0..strat_5` reverse preference across `state_sign` and archetype (aggressive action helps archetype A and causes churn in archetype B).
- **Basal config overrides vs `EngineConfig::default()`:** `epsilon_explore = 0.12`, `z_alpha = 0.90`, `alpha_lcb = 0.35` (routing profile; default `catastrophic_threshold = -2.0` unchanged). Ablations toggle `disable_hierarchy = true` or `disable_cross_features = true`.
- **Metrics:** Cold-Start Optimal % (turns 1..5), Steady-State Optimal % (turns 20..60), Post-Outlier Policy Flip % (same context sign after noisy turn), Mean Cumulative Regret across 3 seeds.

| System | Cold 1..5 | Steady 20..60 | Flip % | Mean Regret |
|---|---:|---:|---:|---:|
| StaticDefault (Frozen LLM) | 8.43% | 8.34% | 0.00% | 179,964.6 |
| SlidingFailureMemory (RAG) | 19.97% | 15.76% | 47.37% | 155,638.3 |
| GlobalLinUCB | 33.98% | 45.02% | 7.68% | 114,310.8 |
| IndependentPerUserLinUCB | 24.83% | 39.36% | 11.87% | 110,823.3 |
| **Basal (Slow-Fast DPLR-TD)** | **24.92%** | **47.48%** | **8.94%** | **102,809.5** |
| Basal-NoHierarchy (ablation) | 8.84% | 11.63% | 1.26% | 173,412.0 |
| Basal-LinearConcat (ablation) | 15.23% | 17.76% | 3.40% | 145,275.9 |

**Takeaways:**
1. `Basal` achieves the highest steady-state accuracy (`47.48%`) and lowest cumulative regret (`102,809.5`) of all 7 systems (-10.1% regret vs `GlobalLinUCB`, -7.2% vs `IndependentPerUserLinUCB`) with `8.94%` post-outlier flip rate.
2. Removing the global prior (`Basal-NoHierarchy`) collapses cold-start from `24.92%` to `8.84%` and raises regret to `173,412.0`.
3. Removing `State x Action` cross-features (`Basal-LinearConcat`) drops steady-state from `47.48%` to `17.76%`.

---

## S2: Mid-Flight Concept Drift / API Regime Shift

- **Setup:** 900 ticks, 4 actions, 10% exogenous noise. At tick 500 the optimal strategy switches from `strat_1` to `strat_3` while `strat_1` begins failing (`-0.65`).
- **Basal config overrides vs `EngineConfig::default()`:** `beta = 0.992` (or `1.0` for no-forgetting ablation), `beta_drift = 0.78`, `epsilon_explore = 0.08`, `z_alpha = 1.15` (default `catastrophic_threshold = -2.0` unchanged).
- **Metric:** Ticks after shift until 20-tick rolling accuracy reaches `>= 90%`, plus post-shift accuracy and mean uncertainty `sigma`.

| System | Recovery Ticks (>=90%) | Post-Shift Acc % |
|---|---:|---:|
| **Basal (forgetting `beta=0.992`)** | **110.3** | **77.33%** |
| Basal (`beta=1.0`, no forgetting) | 363.0 | 10.92% |
| GlobalLinUCB | 94.0 | 81.25% |
| StaticDefault | >400+ (never) | 0.00% |

**Uncertainty dynamics (`Basal beta=0.992`):** `pre-shift = 0.502 -> drift-peak = 0.578 -> post-recovery = 0.428`.

---

## S3: Multi-Step Episodic Credit Assignment (`H = 6` Hidden Mine)

- **Setup:** 120 episodes of 6 steps each. Step 1 chooses between `dirty_shortcut` (proposed baseline) and `clean_codegen`. Steps 1..5 yield `reward = 0.0`. Step 6 fails (`-1.0`) if and only if step 1 chose `dirty_shortcut`; otherwise step 6 succeeds (`+1.0`).
- **Basal config overrides vs `EngineConfig::default()`:** `epsilon_explore = 0.05`, `z_alpha = 1.20` (`gamma = 0.95, td_lambda = 0.85` for episodic TD; `gamma = 0.0, td_lambda = 0.0` for myopic ablation).

| System | Episodes to Detect | Late Step-1 Avoid % |
|---|---:|---:|
| MyopicBandit (`gamma=0.0`) | >120 (never) | 0.00% |
| **Basal Episodic `TD(lambda=0.85, gamma=0.95)`** | **11.0** | **100.00%** |

---

## S4: Agent Tool-Trajectory Guard & 1-Shot Rehabilitation

- **Setup:** Coding-agent task stream across 3 seeds combining repo-scoped traps (`edited api.proto -> go test` without `go generate`), repeated failing attempts, post-fix `bump_context_version`, and 1,200 unfamiliar safe coding tasks.
- **Basal config overrides vs `EngineConfig::default()`:** `epsilon_explore = 0.0` (strict deterministic guard mode).

| Metric | Measured | Target |
|---|---:|---:|
| Prevented Wasted Steps % | **100.00%** | >= 95.0% |
| False-Steer Rate % (unfamiliar safe tasks) | **0.00%** | < 1.50% |
| Post-Fix Rehabilitation Recall % | **100.00%** | 100.00% |

---

## S5: `AuditOPE()` Statistical Calibration & Positivity Honesty

- **Setup:** 50 independent Monte Carlo runs (2,200 logged interactions each under Boltzmann-UCB exploration) against a simulator with known ground-truth lift, plus 50 paired deterministic runs with `epsilon_explore = 0.0`.
- **Basal config overrides vs `EngineConfig::default()`:** `epsilon_explore = 0.08`, `z_alpha = 1.25` (and `epsilon_explore = 0.0` for positivity-honesty check).

| Metric | Measured |
|---|---:|
| Valid OPE Runs (`epsilon = 0.08`) | **50 / 50** |
| Empirical 95% CI Coverage | **96.0%** |
| Mean Abs Lift Error (MAE) | **0.0236** |
| Mean Effective Sample Size (ESS) | **37.8** |
| Positivity Honesty at `epsilon = 0.0` (`InsufficientOverlap`) | **50 / 50** |

---

## S6: Latency, 100,000-Entity Scale, Cold Hook Startup & `SIGKILL` Crash-Safety

- **Setup:**
  1. `decide()` latency over 10,000 calls with 8 candidates at `D=64, r=4` (`EngineConfig::default()`).
  2. Actual OS RSS (`ps -o rss=`) in an isolated process holding 100,000 active entities (`max_hot_entities = 101_024`, `max_ope_samples = 1_024`).
  3. Cold OS-process execution time of `basal hook pre-tool` against a `state_dir` pre-populated with 10,000 sharded entities on disk.
  4. 20 trials spawning a continuous writer subprocess, terminating it mid-write with real `SIGKILL` (`kill -9`), and reopening cleanly.

| Metric | Measured | Budget |
|---|---:|---:|
| `EntityState` memory footprint (`D=64, r=4`) | **3,232 B** | <= 3,584 B |
| `decide()` latency (8 candidates, p50 / p99) | **3.38 us / 4.25 us** | < 40 us p50 |
| 100,000-entity OS RSS (total / delta) | **332.5 MB / 331.0 MB** | <= 360 MB |
| Cold OS hook `pre-tool` (10k disk entities, p50 / p99) | **3.35 ms / 8.29 ms** | < 5.0 ms p50 |
| Real `SIGKILL` (`kill -9`) clean recoveries | **20 / 20** | 20 / 20 |
