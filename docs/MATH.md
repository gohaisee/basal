# Mathematical Specification of `basal-core`

This document states the exact equations implemented in `crates/basal-core` (v1.0.1).

---

## 1. Nonlinear `State x Action` Cross-Feature Sketch

A linear concatenation `phi(s, a) = [s; a]` fails whenever the optimal action reverses with state:

```text
Q(s, a_1) - Q(s, a_2) = w_a^T (a_1 - a_2)   (independent of state s!)
```

`CrossFeatureEncoder` (`crates/basal-core/src/features.rs`) constructs `phi(s, a) in R^D` (`D in {32, 64, 128}`, default `64`) with strict L2 bound `||phi(s, a)||_2 <= 1.0`:

1. **State Sketch `s in R^32`:**
   - Dense numeric `state_vec` entries pass through `squash(x) = x / (1 + |x|)`.
   - Unicode text (strictly `char`-based, supporting Cyrillic, Latin, emoji, CLI flags, paths, and error codes up to 64 KiB) emits words, exact code/flag tokens (1.45x weight), word bigrams (0.85x), and character 3-grams (0.35x), projected by 2-independent SplitMix64 signed hashing into `s in R^32` and a 64-dim sketch quantized at the top-66% magnitudes into a 128-bit ternary key `(pos_mask, neg_mask)`.
   - Named numeric scalars `(&str, f32)` are hashed with signed weight `squash(v)`.
2. **Cross-Interaction Tensor Sketch `phi(s, a) in R^D`:**
   - `phi[0] = 0.25` (global intercept).
   - `phi[1..8]`: action-specific hashed bias + optional `action_vec` summary, capped to L2 norm `<= 0.35`.
   - `phi[8..D]`: for each non-zero `s_i` and action hash `h_a = mix64(FNV1a(action_id))`, two independent signed buckets in `8..D` accumulate `+/- s_i / sqrt(2)` (plus optional outer-product terms `s_i * a_j`), normalized to target norm `0.85`.
   - Global L2 projection guarantees `||phi(s, a)||_2 <= 1.0`.

Because distinct actions map `s` through independent signed permutations into `8..D`:
- `E[<phi(s, a_1), phi(s, a_2)>] = 0` on `8..D` for `a_1 != a_2`.
- Negating `s -> -s` negates the entire cross block `phi_{8..D}(-s, a) = -phi_{8..D}(s, a)`, enabling exact XOR context reversal.

---

## 2. Slow-Fast Hierarchy and DPLR-Woodbury Precision with Forgetting

Each entity `e` maintains a compact parameter state (`3,232 B` total at `D=64, r=4`):
- Fast personal deviation `delta_theta_e in R^D`
- Strictly positive diagonal precision `d_e in R_+^D`, invariant `d_{e,i} >= lambda_min > 0`
- Low-rank precision factor `U_e in R^{r x D}` (`r = 4`)

The namespace also maintains a slow global prior `(theta_g, d_g, U_g)`. Predicted action value is:

```text
Q_hat_e(s, a) = clip( (theta_g + delta_theta_e)^T phi(s, a), R_min, R_max )
```

### 2.1 Strictly SPD Precision Approximation

The precision matrix is represented in Diagonal-Plus-Low-Rank (DPLR) form:

```text
A = diag(d) + U^T U   (strictly positive definite for all d_i >= lambda_min > 0)
```

### 2.2 Woodbury Solve and Exact Hierarchical Normal Variance

For any vector `x in R^D`, let `v = diag(d)^{-1} x` and `w = U v in R^r`. Form the `r x r` SPD matrix:

```text
M = I_r + U diag(d)^{-1} U^T >= I_r
```

We compute the Cholesky factorization `M = L L^T` **once per `decide()` call** (`L_{ii} >= 1.0` guaranteed). Solving `L L^T z = w` yields:

```text
A^{-1} x      = v - diag(d)^{-1} U^T z
x^T A^{-1} x  = x^T v - w^T z   in (0, ||x||_2^2 / lambda_min]
```

Under the hierarchical normal model `Q_e(x) = (theta_g + delta_e)^T x` with entity deviation prior `delta_e ~ N(0, tau_het^2 I)` (`tau_het_sq` configurable in `EngineConfig`, default `0.12`), the exact posterior variance of the sum is:

```text
sigma^2_eff(x) = var_g(x) + (var_e(x) * tau_het^2 * ||x||_2^2) / (var_e(x) + tau_het^2 * ||x||_2^2)
```

(When `disable_hierarchy = true`, `sigma^2_eff(x) = var_e(x)`.) Check all three boundary limits:
1. **Empty global + empty entity:** `sigma^2_eff(x) >= var_g(x) > 0` and strictly exceeds single-entity variance, never underestimating cold-start uncertainty.
2. **Trained global (`var_g -> 0`) + brand-new entity:** `sigma^2_eff(x) <= tau_het^2 * ||x||_2^2`, capturing irreducible entity heterogeneity.
3. **Trained global + trained entity (`var_e -> 0`):** `sigma^2_eff(x) -> 0`.

For candidate comparison between `a*` and `a_prop`, `basal` evaluates the **exact difference variance** on `Delta_phi = phi(s, a*) - phi(s, a_prop)`:

```text
sigma_diff = sqrt( sigma^2_eff(phi(s, a*) - phi(s, a_prop)) )
```

Shared coordinate noise cancels automatically instead of being double-counted by crude `sigma(a*) + sigma(a_prop)`.

### 2.3 Frequent-Directions Deflation with Forgetting Factor `beta`

On each update with feature vector `phi_t`, weight `w_t`, and forgetting factor `beta in (0.90, 1.0]`:

1. Exponential forgetting toward prior:
   `d <- max(beta * d + (1 - beta) * lambda_prior, lambda_min)`, `U <- sqrt(beta) * U`.
2. Augment `U_tilde = [U; sqrt(w_t) * phi_t^T] in R^{(r+1) x D}` and form the `(r+1) x (r+1)` Gram matrix `G = U_tilde U_tilde^T`.
3. Compute exact eigenpairs `G = V diag(mu_0, ..., mu_r) V^T` via cyclic Jacobi rotations in `f64`, sorted descending `mu_0 >= ... >= mu_r >= 0`.
4. Rotate `B = V^T U_tilde`, set `delta = mu_r >= 0`, and deflate top-`r` rows:
   - `U_new[k] = sqrt((mu_k - delta) / mu_k) * B[k]` for `mu_k > delta`, else `0`.
   - Transfer the exact non-negative removed diagonal energy to `diag(d)`:
     `d_i <- d_i + sum_{k=0}^{r-1} (delta / mu_k) * B_{k,i}^2 + B_{r,i}^2`.

Every residual term is manifestly `>= 0`, preserving matrix trace and strict SPD forever without catastrophic cancellation.

### 2.4 Surprise-Modulated Drift Adaptation and Trust-Region Shrinkage

Each entity maintains a signed TD-error EMA `m_t = 0.80 * m_{t-1} + 0.20 * delta_t`:
- Under zero-mean exogenous noise or 1-2 isolated outliers, `|m_t| < 0.60`, so `beta_eff = beta` and Bayesian shrinkage + L2 trust-region projection (`||delta_theta_e||_2 <= R_max_delta`) keep the learned policy stable.
- Under sustained directional Concept Drift (3+ consecutive same-sign errors, when `beta < 1.0`), `|m_t| > 0.60` smoothly lowers `beta_eff` toward `beta_drift` and accelerates adaptation.
- For the shared global prior across `N_hot` active entities, forgetting scales as `1 - beta_g = (1 - beta) / max(1, N_hot)` so multi-tenant populations retain a stable global prior across turns while single-entity services adapt rapidly.

---

## 3. Multi-Step Episodic `TD(lambda)` (Deadly Triad Guard)

Each entity stores an 8-slot quantized (`i8` + `f32` scale) `EligibilityTrace` ring.
- For delayed contextual bandits (`episode_id = None`), outcomes join asynchronously via `trace_id` (up to 72 hours TTL, surviving cold-shard eviction and restarts).
- For episodic trajectories (`episode_id = Some(ep)`):
  - Intermediate zero-reward steps preserve their trace without premature zero-bootstrapping.
  - Non-terminal steps with explicit reward use conservative clipped semi-gradient targets clamped to `[R_min, R_max]`.
  - Terminal outcomes propagate backward through active episode slots with decaying eligibility `w_k = (gamma * lambda)^k`, updating both entity and global weights under `|delta| <= delta_max` clipping and L2 trust-region bounds.

---

## 4. 1-Shot Precedent Veto with Triple Rehabilitation

Each entity holds a 16-slot ring, plus a shared domain pool requiring `>= 2` independent failing entities. By default (`catastrophic_threshold = -2.0 < reward_min = -1.0`), 1-shot veto arms only on explicit `OutcomeInput { catastrophic: true, .. }` so noisy binary `+1 / -1` rewards never trigger false vetoes; setting `catastrophic_threshold >= reward_min` enables numeric threshold auto-veto.

Matching uses 128-bit POPCNT ternary cosine similarity:

```text
tern_sim((p1, n1), (p2, n2)) = (popcnt(p1 & p2) + popcnt(n1 & n2) - popcnt(p1 & n2) - popcnt(n1 & p2))
                               / sqrt(popcnt(p1 | n1) * popcnt(p2 | n2))
```

Rehabilitation rules:
1. **Per-entity veto:** automatically cleared on `bump_context_version(entity_id)`, TTL expiry (`now_unix_s >= expires_unix_s`), or any positive `Outcome` (`reward > 0.0`) on that `(context, action_id)`.
2. **Shared domain veto:** automatically bypassed for any entity that explicitly ran `bump_context_version` after the veto was armed, expires on TTL, and clears globally only after `>= 2` independent entities record positive outcomes (preventing a single lucky retry from dropping a domain-wide guard).

---

## 5. Conservative Intervention Rule, Boltzmann-UCB Exploration, and Persistent SN-Switch-DR OPE

Among non-vetoed candidates, select conservative best `a* = argmax_{k not vetoed} LCB_k`:
- If `a_prop` is vetoed: `Steer` to `a*` (or `Veto` if no safe candidate exists).
- Otherwise: `Steer` to `a*` iff `Q_hat(a*) - Q_hat(a_prop) > z_alpha * sigma_diff + min_advantage_margin`; else `Pass`.

When `epsilon_explore > 0` and `K_safe >= 2`, exploration uses a **Boltzmann-UCB distribution with strict positivity floor** over safe actions `i in Safe` (`u_i = Q_hat_i + 1.25 * sigma_i`, `tau_exp = 0.30`, `gamma_floor = 0.28`):

```text
q_i = (1 - gamma_floor) * exp((u_i - u_max) / tau_exp) / sum_{j in Safe} exp((u_j - u_max) / tau_exp)
    + gamma_floor / K_safe
```

Deterministic `trace_id`-seeded draws execute `a_rec` with probability `1 - epsilon` and sample from `q` with probability `epsilon`, logging the exact analytical behavior propensity:

```text
pi_b(a_exec | s) = (1 - epsilon) * I[a_exec == a_rec] + epsilon * q_{a_exec} > 0
```

`AuditOPE()` evaluates target policy `pi_e` (`recommended`) against `Always-Proposed` baseline `pi_0` via Self-Normalized Switch Doubly Robust (SN-Switch-DR) estimation:

```text
V_hat(pi) = (1/N) * sum_i q_hat(s_i, pi(s_i))
          + (sum_i w_tilde_i(pi) * (r_i - q_hat(s_i, a_i))) / sum_i w_tilde_i(pi)
```

with paired influence-function 95% confidence intervals and bottleneck Effective Sample Size `ESS = min(ESS_e, ESS_0)`. The OPE sample ring persists atomically in `ope.bsnp` across auto-checkpoints, `flush()`, and restarts, and replays any trailing records from `journal.bwal`. If `epsilon_explore == 0` or `ESS < min_ope_ess`, `AuditOPE()` honestly returns `OpeStatus::InsufficientOverlap`.
