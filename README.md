# basal

> `basal` teaches AI agents and backend services from the real outcomes of their actions online -- catching failing decisions before they execute and adapting strategy per user or repository in under 40 microseconds on CPU, with zero LLM fine-tuning and zero GPU.

[![CI](https://github.com/gohaisee/basal/actions/workflows/ci.yml/badge.svg)](https://github.com/gohaisee/basal/actions/workflows/ci.yml)
[![Live WASM Demo](https://img.shields.io/badge/demo-live%20WASM-0ea5e9)](https://gohaisee.github.io/basal/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Live interactive 60 FPS WebAssembly demo (real compiled Rust engine, zero external JS):** https://gohaisee.github.io/basal/

---

## Why basal exists

Production LLM services and coding agents operate open-loop with frozen weights. An agent or backend workflow takes millions of actions and receives real feedback from the world -- tool failures, build crashes, rollbacks, payments, retention, or user churn 48 hours later -- yet on the next request it makes the exact same mistake it made on day one.

Stuffing hundreds of text rules into a system prompt inflates token cost on every turn and degrades attention. Plain RAG retrieves similar snippets, but cannot estimate action-outcome probabilities, difference confidence intervals, or multi-step delayed causality.

`basal` embeds directly in your process like SQLite (Rust, C-ABI, Go SDK, TypeScript SDK, WebAssembly, plus a single local `basal` binary for CLI, HTTP, MCP, and agent hooks) with **zero external Rust crate dependencies**:

- **Backend production services** (per-user strategy routing with outcomes delayed up to 72 hours, adaptive model/compute routing, autonomous workflows): holds **100,000 concurrently learning entities in 331 MB RAM on 1 CPU** (`3,232 B` per entity, `3.21 us` p50 `decide()` on 8 candidates), ships ready-to-use `balanced` / `router` / `guard` presets, and runs a zero-dependency HTTP/1.1 Keep-Alive worker-pool server.
- **Coding agents** (Claude Code, Antigravity, local subagent orchestrators): sits cleanly at the `pre-tool` / `post-tool` or MCP boundary with **0 prompt token tax** on normal `PASS` turns, immediate zero-lock bypass for read-only tools/commands, TDD-compatible workspace-diff auto-rehabilitation, cosmetic-flag command canonicalization, and `1-Shot Precedent Veto` against repeating traps.

---

## Architecture

```text
  Context (dense vector / RU+EN+code UTF-8 text / scalars) + Candidate Actions
                                |
                                v
                 +------------------------------+
                 |   CrossFeatureEncoder        |  Signed Tensor Sketch phi(s, a) in R^D
                 |   State (x) Action + 128-bit |  ||phi||_2 <= 1.0, exact XOR reversal
                 |   Ternary Context Key        |
                 +--------------+---------------+
                                |
          +---------------------+---------------------+
          v                                           v
+--------------------------+             +-----------------------------+
| Slow-Fast Critic         |             | 1-Shot Precedent Veto       |
| theta_global + delta_e   |             | 16-slot per-entity ring     |
| DPLR-Woodbury A = D+U^TU |             | + confirmed domain pool     |
| Forgetting beta + TD(l)  |             | Auto-rehab: version/TTL/+r  |
+------------+-------------+             +--------------+--------------+
             |                                          |
             +--------------------+---------------------+
                                  v
              +-----------------------------------------+
              | Honest Intervention Rule + AuditOPE()   |
              | Q(a*) - Q(a_prop) > z * sigma_diff + m  |
              | PASS (0 tokens) | STEER | VETO          |
              | Exact propensity + SN-Switch-DR + ESS   |
              +-------------------+---------------------+
                                  |
                                  v
              +-----------------------------------------+
              | Crash-Safe Persistence (BWAL + BSNP)    |
              | 256 lazy Hot/Cold shards + file lock    |
              +-----------------------------------------+
```

Strict non-goals:
- No MITM HTTP/SSE proxies rewriting LLM traffic.
- No automatic execution of mutating actions (`Pass` / `Steer` / `Veto` verdicts only).
- Zero external crates across all Rust workspace members (`[dependencies]` is empty).

---

## Quickstart

### Rust (embedded, zero dependencies)

```rust
use basal_core::{ActionCandidate, ContextInput, Engine, EngineConfig, OutcomeInput};

// Built-in presets: EngineConfig::balanced() (default), ::router(), or ::guard()
let mut engine = Engine::open("./basal-state", EngineConfig::balanced())?;
let ctx = ContextInput { state_vec: Some(&[-1.0, 0.4]), text: Some("tier=pro"), scalars: &[] };
let cands = [
    ActionCandidate { action_id: "push_hard", action_vec: None },
    ActionCandidate { action_id: "deload_soft", action_vec: None },
];
let dec = engine.decide("user_42", &ctx, &cands, Some(0), None)?;
// Execute dec.executed_action_id; hours later when real outcome arrives:
engine.outcome(OutcomeInput::simple(dec.trace_id, 1.0))?;
```

### Go SDK (HTTP sidecar or embedded cgo)

```go
client := basal.NewClient("http://127.0.0.1:7979")
dec, err := client.Decide(ctx, basal.DecideRequest{
    EntityID:   "user_42",
    Context:    basal.Context{StateVec: []float32{-1.0, 0.4}, Text: "tier=pro"},
    Candidates: []basal.Candidate{{ActionID: "push_hard"}, {ActionID: "deload_soft"}},
})
_, err = client.Outcome(ctx, basal.OutcomeRequest{TraceID: dec.TraceID, Reward: 1.0})
```

### CLI, HTTP Server, MCP, and Agent Hooks

```bash
# Build the single static-friendly binary
cargo build --release -p basal-cli

# Run local HTTP/1.1 Keep-Alive JSON server for any language (presets: balanced | router | guard)
./target/release/basal serve --state-dir ./basal-state --http 127.0.0.1:7979 --preset router

# Run JSON-RPC 2.0 MCP server over stdio
./target/release/basal mcp --state-dir ./basal-state

# Agent pre-tool / post-tool hook (auto-detects Claude Code and Antigravity JSON)
echo '{"session_id":"s1","tool_name":"Bash","tool_input":{"command":"go test ./..."}}' \
  | ./target/release/basal hook pre-tool --state-dir /tmp/basal-demo
```

---

## Verified Benchmarks (S1-S6)

All numbers below were measured directly by `cargo run --release -p basal-bench` (3 fixed seeds `[20261212, 20261219, 20261226]`, Apple Silicon release build). Every compared baseline received identical observations, candidates, and reward signals. Full methodology and ablation tables are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md); full equations are in [docs/MATH.md](docs/MATH.md).

### Summary of Results (v1.1.0)

| Suite | Scenario & Conditions | Key Measured Result |
|---|---|---|
| **S1** | 2,000 users, 6 hidden archetypes, 8 actions, delay 5..50 ticks, 30% noise inversion | **Basal Slow-Fast**: **53.31%** steady-state accuracy, **97,280.8** regret (#1 of 7 systems; beats GlobalLinUCB `45.02% / 114,311`, PerUserLinUCB `39.36% / 110,823`, RAG `15.76% / 155,638`, StaticDefault `8.34% / 179,965`, NoHierarchy `12.58%`, LinearConcat `17.58%`) |
| **S2** | Mid-flight API regime shift at tick 500 (horizon 900, 10% noise) | **Basal (`beta=0.992`)**: recovers to >=90% optimal in **45.3 ticks** (`93.17%` post-shift; `sigma`: `0.482 -> 0.559 -> 0.426`) vs `GlobalLinUCB` `94.0` ticks (`81.25%`), `Basal (beta=1.0)` `325.3` ticks (`21.25%`), and `StaticDefault` `>400+` (`0.00%`) |
| **S3** | Multi-step episodic credit assignment (`H=6`, hidden mine at step 1 -> failure at step 6) | **Basal `TD(lambda=0.85, gamma=0.95)`**: detects root cause in **11.0 episodes**, **100.00%** late step-1 avoidance vs `MyopicBandit (gamma=0)` **>120 (never) / 0.00%** |
| **S4** | Agent tool-trajectory guard (repo traps + unfamiliar safe tasks + post-fix rehabilitation) | **100.00%** wasted steps prevented, **0.00%** false-steer rate on safe tasks (target `< 1.50%`), **100.00%** post-fix rehabilitation recall |
| **S5** | `AuditOPE()` SN-Switch-DR statistical calibration across 50 Monte Carlo runs | **50/50** valid runs (`epsilon=0.08`, Boltzmann-UCB + baseline audit share), **94.0%** empirical 95% CI coverage, `0.0169` MAE, `67.9` ESS; **50/50** honest `insufficient_overlap` when `epsilon=0.0` |
| **S6** | Latency, 100k-entity memory, cold OS hook (10k disk entities), real `SIGKILL` (`kill -9`) | `EntityState`: **3,232 B**; `decide()` (8 cands): **3.21 us** p50 / **4.17 us** p99; 100,000 entities RSS: **331.4 MB** (`329.8 MB` delta); cold hook: **1.56 ms** p50 / **6.33 ms** p99; `SIGKILL` recovery: **20/20** |

---

## When NOT to use basal / Limitations

- **Not a text or code generator:** `basal` scores and selects among explicit candidate actions or flags risky tool calls; it does not replace an LLM for open-ended synthesis.
- **Cold-start conservatism:** With fewer than ~5 outcomes and no warm global prior, `basal` defaults to `DecisionMode::Pass` by design so it does not falsely override unfamiliar actions.
- **OPE positivity requirement:** `AuditOPE()` requires `epsilon_explore > 0.0` to observe counterfactual alternatives. When `epsilon_explore == 0.0`, `AuditOPE()` refuses to fabricate lift numbers and returns `OpeStatus::InsufficientOverlap`.
- **Single-node local storage:** `BWAL`/`BSNP` persistence is designed for embedded single-host or sidecar deployments (file-locked local disk), not distributed multi-region consensus.

---

## Workspace Layout

- `crates/basal-core` -- Zero-dependency Pure-Rust engine (`#![deny(unsafe_code)]`, isolated NEON/AVX2 SIMD kernel with scalar fallback)
- `crates/basal-capi` -- Panic-safe C ABI (`cdylib` + `staticlib`, `include/basal.h`)
- `crates/basal-wasm` -- Zero-import `wasm32-unknown-unknown` bridge (`< 180 KB` release `.wasm`)
- `crates/basal-cli` -- Single `basal` binary (CLI, HTTP/1.1 JSON server, MCP stdio server, Claude Code / Antigravity hooks)
- `crates/basal-bench` -- Reproducible 3-seed benchmark harness (`S1-S6`)
- `sdk/go/basal` -- Idiomatic Go SDK (zero-cgo HTTP client + optional `basal_cgo` embedded mode)
- `sdk/ts` -- Lightweight TypeScript SDK (HTTP client + direct WebAssembly loader)
- `demo/index.html` -- Interactive 60 FPS WebAssembly live simulation

---

## Ecosystem

`basal` is part of a three-project, zero-overlap architecture for stateful AI agents and production services:

| Project | Role | Core Question Answered |
|---|---|---|
| [`sense`](https://github.com/gohaisee/sense) | Bounded declarative memory | *What do we know?* |
| [`sense-mesh`](https://github.com/gohaisee/sense-mesh) | Swarm coherence and invalidation | *What did we read that just went stale?* |
| **`basal`** | Procedural consequence-learning & action-value critic | *What do actions lead to, and when should we intervene before failure?* |

## License

MIT -- Copyright (c) 2026 Nikita Bondarev.
