//! Slow-Fast hierarchical critic with numerically indestructible DPLR-Woodbury precision,
//! Frequent-Directions rank-r deflation, forgetting factor `beta`, and episodic TD(lambda).

use crate::simd::{axpy, dot, norm_sq};
use crate::veto::{ENTITY_VETO_SLOTS, PrecedentVetoSlot};

/// Number of quantized eligibility trace slots stored per entity.
pub const ELIGIBILITY_RING_LEN: usize = 8;
/// Maximum supported low-rank factor rank `r` (stack-allocated small linear algebra).
pub const MAX_RANK_R: usize = 8;
/// Maximum supported `d_model` (stack-allocated temporary workspaces, zero heap alloc on hot path).
pub const MAX_D_MODEL: usize = 128;

/// Metadata for one quantized eligibility trace slot (40 bytes).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct EligibilityTraceMeta {
    pub trace_id: u64,
    pub episode_hash: u64,
    pub action_hash: u64,
    pub timestamp_ms: u64,
    /// Quantization scale (`0.0` indicates an inactive slot).
    pub scale: f32,
    /// Accumulated trace weight or last known scalar reward.
    pub weight_acc: f32,
}

impl EligibilityTraceMeta {
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.scale > 0.0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.scale = 0.0;
        self.trace_id = 0;
        self.episode_hash = 0;
        self.weight_acc = 0.0;
    }
}

/// Compact per-entity state (`~3.16 KiB` total for `D=64, r=4`, strictly `<= 3,584 B`).
///
/// Layout of `params` (`(2 + rank_r) * d_model` floats):
/// - `[0 .. d]`: `delta_theta` (fast personal deviation from global prior)
/// - `[d .. 2*d]`: `diag_d` (strictly positive diagonal precision `>= lambda_min`)
/// - `[2*d .. (2+r)*d]`: `low_rank_u` (`r x d` row-major low-rank precision factor)
#[derive(Debug, Clone)]
pub struct EntityState {
    pub entity_key: u128,
    pub last_access_tick: u64,
    pub last_bump_tick: u64,
    pub context_version: u32,
    pub updates: u32,
    pub decisions: u32,
    pub td_bias_ema: f32,
    pub td_abs_ema: f32,
    pub recent_q_ema: f32,
    pub trace_head: u8,
    pub veto_head: u8,
    pub dirty: bool,
    pub d_model: u8,
    pub rank_r: u8,
    /// Last population `drift_epoch` applied to this entity (fits in existing struct padding -> 0 extra bytes!).
    pub seen_drift_epoch: u16,
    /// Packed `[delta_theta, diag_d, low_rank_u]` (1,536 B heap for D=64, r=4).
    pub params: Box<[f32]>,
    /// Packed quantized eligibility vectors `[8 * d_model]` (512 B heap for D=64).
    pub trace_phis: Box<[i8]>,
    pub trace_meta: [EligibilityTraceMeta; ELIGIBILITY_RING_LEN],
    pub veto_slots: [PrecedentVetoSlot; ENTITY_VETO_SLOTS],
}

impl EntityState {
    /// Allocates a fresh entity initialized to zero personal delta and isotropic prior precision.
    pub fn new(entity_key: u128, d_model: usize, rank_r: usize, lambda_prior: f32) -> Self {
        let total_floats = (2 + rank_r) * d_model;
        let mut params = vec![0.0_f32; total_floats].into_boxed_slice();
        for x in &mut params[d_model..(2 * d_model)] {
            *x = lambda_prior;
        }
        let trace_phis = vec![0_i8; ELIGIBILITY_RING_LEN * d_model].into_boxed_slice();
        Self {
            entity_key,
            last_access_tick: 0,
            last_bump_tick: 0,
            context_version: 1,
            updates: 0,
            decisions: 0,
            td_bias_ema: 0.0,
            td_abs_ema: 0.0,
            recent_q_ema: 0.0,
            trace_head: 0,
            veto_head: 0,
            dirty: false,
            d_model: d_model as u8,
            rank_r: rank_r as u8,
            seen_drift_epoch: 0,
            params,
            trace_phis,
            trace_meta: [EligibilityTraceMeta::default(); ELIGIBILITY_RING_LEN],
            veto_slots: [PrecedentVetoSlot::default(); ENTITY_VETO_SLOTS],
        }
    }

    /// Exact memory footprint in bytes (inline struct + owned heap slices).
    #[inline]
    pub fn total_memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of_val(self.params.as_ref())
            + std::mem::size_of_val(self.trace_phis.as_ref())
    }

    #[inline]
    pub fn delta_theta(&self) -> &[f32] {
        let d = self.d_model as usize;
        &self.params[..d]
    }

    #[inline]
    pub fn delta_theta_mut(&mut self) -> &mut [f32] {
        let d = self.d_model as usize;
        &mut self.params[..d]
    }

    #[inline]
    pub fn diag_d(&self) -> &[f32] {
        let d = self.d_model as usize;
        &self.params[d..(2 * d)]
    }

    #[inline]
    pub fn low_rank_u(&self) -> &[f32] {
        let d = self.d_model as usize;
        &self.params[(2 * d)..]
    }

    #[inline]
    pub fn split_params_mut(&mut self) -> (&mut [f32], &mut [f32], &mut [f32]) {
        let d = self.d_model as usize;
        let (delta, rest) = self.params.split_at_mut(d);
        let (diag, u) = rest.split_at_mut(d);
        (delta, diag, u)
    }

    /// Records a quantized feature vector into the 8-slot eligibility trace ring.
    pub fn push_trace(
        &mut self,
        phi: &[f32],
        trace_id: u64,
        episode_hash: u64,
        action_hash: u64,
        timestamp_ms: u64,
        initial_q: f32,
    ) {
        let d = self.d_model as usize;
        let idx = (self.trace_head as usize) % ELIGIBILITY_RING_LEN;
        self.trace_head = ((idx + 1) % ELIGIBILITY_RING_LEN) as u8;

        let mut max_abs = 0.0_f32;
        for &v in &phi[..d] {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs > 1e-7 {
            max_abs / 127.0
        } else {
            1.0 / 127.0
        };
        let inv_scale = 1.0 / scale;
        let dst = &mut self.trace_phis[(idx * d)..((idx + 1) * d)];
        for (q, &v) in dst.iter_mut().zip(phi[..d].iter()) {
            *q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
        }
        self.trace_meta[idx] = EligibilityTraceMeta {
            trace_id,
            episode_hash,
            action_hash,
            timestamp_ms,
            scale,
            weight_acc: initial_q,
        };
        self.dirty = true;
    }

    /// Dequantizes slot `slot_idx` into `out[..d]`.
    #[inline]
    pub fn dequantize_trace(&self, slot_idx: usize, out: &mut [f32]) {
        let d = self.d_model as usize;
        let scale = self.trace_meta[slot_idx].scale;
        let src = &self.trace_phis[(slot_idx * d)..((slot_idx + 1) * d)];
        for (dst, &q) in out[..d].iter_mut().zip(src.iter()) {
            *dst = f32::from(q) * scale;
        }
    }
}

/// Slow global prior shared across all entities in the engine namespace,
/// including a compact Population Page-Hinkley / CUSUM drift detector (~16 bytes).
#[derive(Debug, Clone)]
pub struct GlobalPrior {
    pub d_model: usize,
    pub rank_r: usize,
    pub theta: Vec<f32>,
    pub diag_d: Vec<f32>,
    pub low_rank_u: Vec<f32>,
    pub updates: u64,
    /// Persisted count of distinct entities observed (independent of hot RAM arena size).
    pub observed_entities: u32,
    /// Running baseline EMA of global absolute prediction error `|reward - q_global|`.
    pub err_ema: f32,
    /// One-sided Page-Hinkley / CUSUM accumulator for population-wide drift detection.
    pub cusum: f32,
    /// Remaining accelerated-forgetting steps after a population drift alarm fires.
    pub drift_steps_remaining: u32,
    /// Monotonic counter incremented each time population CUSUM detects a regime shift.
    pub drift_epoch: u32,
}

impl GlobalPrior {
    pub fn new(d_model: usize, rank_r: usize, lambda_prior: f32) -> Self {
        Self {
            d_model,
            rank_r,
            theta: vec![0.0_f32; d_model],
            diag_d: vec![lambda_prior; d_model],
            low_rank_u: vec![0.0_f32; rank_r * d_model],
            updates: 0,
            observed_entities: 0,
            err_ema: 0.0,
            cusum: 0.0,
            drift_steps_remaining: 0,
            drift_epoch: 0,
        }
    }
}

/// Precomputed Cholesky factor of `M = I_r + U * diag(d)^{-1} * U^T` for fast multi-candidate
/// Woodbury evaluation (`O(K * r * D)` instead of re-factoring `M` per candidate).
#[derive(Debug, Clone)]
pub struct WoodburyCache {
    pub rank_r: usize,
    /// Lower-triangular Cholesky factor `L` stored row-major in `[MAX_RANK_R * MAX_RANK_R]`.
    pub chol_l: [f32; MAX_RANK_R * MAX_RANK_R],
}

impl WoodburyCache {
    /// Builds `M = I_r + U * diag(d)^{-1} * U^T` and its Cholesky factor `L` (`L L^T = M`).
    ///
    /// Because `diag(d) > 0`, `M >= I_r` is strictly SPD and `L[i, i] >= 1.0` always.
    pub fn build(diag_d: &[f32], low_rank_u: &[f32], d_model: usize, rank_r: usize) -> Self {
        let mut m = [0.0_f32; MAX_RANK_R * MAX_RANK_R];
        for a in 0..rank_r {
            let row_a = &low_rank_u[(a * d_model)..((a + 1) * d_model)];
            for b in 0..=a {
                let row_b = &low_rank_u[(b * d_model)..((b + 1) * d_model)];
                let mut sum = if a == b { 1.0_f32 } else { 0.0_f32 };
                for i in 0..d_model {
                    let inv_d = 1.0 / diag_d[i].max(1e-6);
                    sum += row_a[i] * row_b[i] * inv_d;
                }
                m[a * MAX_RANK_R + b] = sum;
                m[b * MAX_RANK_R + a] = sum;
            }
        }

        let mut l = [0.0_f32; MAX_RANK_R * MAX_RANK_R];
        for i in 0..rank_r {
            for j in 0..=i {
                let mut sum = m[i * MAX_RANK_R + j];
                for k in 0..j {
                    sum -= l[i * MAX_RANK_R + k] * l[j * MAX_RANK_R + k];
                }
                if i == j {
                    l[i * MAX_RANK_R + j] = sum.max(1.0_f32).sqrt();
                } else {
                    l[i * MAX_RANK_R + j] = sum / l[j * MAX_RANK_R + j].max(1e-6);
                }
            }
        }

        Self { rank_r, chol_l: l }
    }

    /// Solves `M z = w` via forward/backward substitution using cached Cholesky `L`.
    #[inline]
    pub fn solve_m(&self, w: &[f32; MAX_RANK_R]) -> [f32; MAX_RANK_R] {
        let r = self.rank_r;
        let mut y = [0.0_f32; MAX_RANK_R];
        for i in 0..r {
            let mut sum = w[i];
            for (k, &yk) in y.iter().enumerate().take(i) {
                sum -= self.chol_l[i * MAX_RANK_R + k] * yk;
            }
            y[i] = sum / self.chol_l[i * MAX_RANK_R + i].max(1e-6);
        }
        let mut z = [0.0_f32; MAX_RANK_R];
        for i in (0..r).rev() {
            let mut sum = y[i];
            for (k, &zk) in z.iter().enumerate().take(r).skip(i + 1) {
                sum -= self.chol_l[k * MAX_RANK_R + i] * zk;
            }
            z[i] = sum / self.chol_l[i * MAX_RANK_R + i].max(1e-6);
        }
        z
    }

    /// Computes quadratic form `x^T A^{-1} x` and intermediate `(v, w, z)` for linear reuse.
    #[inline]
    pub fn quad_form(
        &self,
        diag_d: &[f32],
        low_rank_u: &[f32],
        x: &[f32],
        d_model: usize,
    ) -> f32 {
        let mut v = [0.0_f32; MAX_D_MODEL];
        let mut xv = 0.0_f32;
        for i in 0..d_model {
            let vi = x[i] / diag_d[i].max(1e-6);
            v[i] = vi;
            xv += x[i] * vi;
        }
        let mut w = [0.0_f32; MAX_RANK_R];
        for a in 0..self.rank_r {
            let row = &low_rank_u[(a * d_model)..((a + 1) * d_model)];
            w[a] = dot(row, &v[..d_model]);
        }
        let z = self.solve_m(&w);
        let mut wz = 0.0_f32;
        for a in 0..self.rank_r {
            wz += w[a] * z[a];
        }
        (xv - wz).max(1e-9)
    }

    /// Computes `out = A^{-1} x` via Woodbury identity:
    /// `A^{-1} x = D^{-1} x - D^{-1} U^T M^{-1} U D^{-1} x`.
    pub fn solve_a_inv(
        &self,
        diag_d: &[f32],
        low_rank_u: &[f32],
        x: &[f32],
        d_model: usize,
        out: &mut [f32],
    ) {
        let mut v = [0.0_f32; MAX_D_MODEL];
        for i in 0..d_model {
            v[i] = x[i] / diag_d[i].max(1e-6);
        }
        let mut w = [0.0_f32; MAX_RANK_R];
        for a in 0..self.rank_r {
            let row = &low_rank_u[(a * d_model)..((a + 1) * d_model)];
            w[a] = dot(row, &v[..d_model]);
        }
        let z = self.solve_m(&w);
        let mut uz = [0.0_f32; MAX_D_MODEL];
        for a in 0..self.rank_r {
            let row = &low_rank_u[(a * d_model)..((a + 1) * d_model)];
            axpy(&mut uz[..d_model], z[a], row);
        }
        for i in 0..d_model {
            let val = v[i] - uz[i] / diag_d[i].max(1e-6);
            out[i] = if val.is_finite() { val } else { 0.0 };
        }
    }
}

/// Performs one DPLR Frequent-Directions update with forgetting factor `beta`:
/// 1. `d <- max(beta * d + (1 - beta) * lambda_prior, lambda_min)` and `U <- sqrt(beta) * U`.
/// 2. Appends `sqrt(weight) * phi^T` to `U` forming `(r+1) x D` matrix `U_tilde`.
/// 3. Computes `(r+1) x (r+1)` Gram matrix `G = U_tilde * U_tilde^T` and cyclic Jacobi eigenvalues.
/// 4. Deflates top-`r` directions by smallest eigenvalue `sigma_{r+1}^2` and transfers the exact
///    non-negative removed diagonal energy into `diag_d`.
#[allow(clippy::too_many_arguments)]
pub fn dplr_fd_update(
    diag_d: &mut [f32],
    low_rank_u: &mut [f32],
    phi: &[f32],
    weight: f32,
    d_model: usize,
    rank_r: usize,
    beta: f32,
    lambda_prior: f32,
    lambda_min: f32,
) {
    let w = weight.clamp(0.0, 4.0);
    let b = beta.clamp(0.50, 1.0);
    let sqrt_b = b.sqrt();
    let one_minus_b_prior = (1.0 - b) * lambda_prior;

    // Step 1: forgetting factor decay toward prior.
    for d in &mut diag_d[..d_model] {
        *d = (b * (*d) + one_minus_b_prior).max(lambda_min);
    }
    for u in &mut low_rank_u[..(rank_r * d_model)] {
        *u *= sqrt_b;
    }

    if w <= 1e-9 {
        return;
    }

    // Step 2: form augmented (r+1) x D matrix U_tilde on the stack (max 9 x 128 floats = 4.5 KiB).
    let m = rank_r + 1;
    let mut u_tilde = [0.0_f32; (MAX_RANK_R + 1) * MAX_D_MODEL];
    for a in 0..rank_r {
        let src = &low_rank_u[(a * d_model)..((a + 1) * d_model)];
        let dst = &mut u_tilde[(a * MAX_D_MODEL)..(a * MAX_D_MODEL + d_model)];
        dst.copy_from_slice(src);
    }
    let sqrt_w = w.sqrt();
    let last_dst = &mut u_tilde[(rank_r * MAX_D_MODEL)..(rank_r * MAX_D_MODEL + d_model)];
    for i in 0..d_model {
        last_dst[i] = sqrt_w * phi[i];
    }

    // Step 3: Gram matrix G = U_tilde * U_tilde^T of size m x m (m <= 9).
    let mut gram = [0.0_f64; (MAX_RANK_R + 1) * (MAX_RANK_R + 1)];
    for a in 0..m {
        let row_a = &u_tilde[(a * MAX_D_MODEL)..(a * MAX_D_MODEL + d_model)];
        for b_idx in 0..=a {
            let row_b = &u_tilde[(b_idx * MAX_D_MODEL)..(b_idx * MAX_D_MODEL + d_model)];
            let val = f64::from(dot(row_a, row_b));
            gram[a * (MAX_RANK_R + 1) + b_idx] = val;
            gram[b_idx * (MAX_RANK_R + 1) + a] = val;
        }
    }

    // Step 4: deterministic cyclic Jacobi eigendecomposition of symmetric PSD Gram matrix.
    let (eigvals, eigvecs) = jacobi_symmetric_eigen(&gram, m);

    // Sort eigenpairs descending by eigenvalue (`m <= 9`, compact insertion sort avoids heavy sort codegen).
    let mut order = [0_usize; MAX_RANK_R + 1];
    for (i, slot) in order.iter_mut().take(m).enumerate() {
        *slot = i;
    }
    for i in 1..m {
        let key = order[i];
        let key_val = eigvals[key];
        let mut j = i;
        while j > 0 && eigvals[order[j - 1]] < key_val {
            order[j] = order[j - 1];
            j -= 1;
        }
        order[j] = key;
    }

    let delta = eigvals[order[rank_r]].max(0.0);

    // Step 5: compute rotated orthogonal directions B_k = sum_j V_{j, order[k]} * U_tilde_j,
    // shrink top-r rows into U_new, and add exact non-negative residual energy to diag_d.
    let mut b_rows = [0.0_f32; (MAX_RANK_R + 1) * MAX_D_MODEL];
    for (k, &eig_idx) in order.iter().take(m).enumerate() {
        let dst = &mut b_rows[(k * MAX_D_MODEL)..(k * MAX_D_MODEL + d_model)];
        for j in 0..m {
            let coeff = eigvecs[j * (MAX_RANK_R + 1) + eig_idx] as f32;
            if coeff.abs() <= 1e-12 {
                continue;
            }
            let src = &u_tilde[(j * MAX_D_MODEL)..(j * MAX_D_MODEL + d_model)];
            axpy(dst, coeff, src);
        }
    }

    // Update U_new with deflated top-r rows and accumulate non-negative diagonal residual.
    for k in 0..rank_r {
        let mu = eigvals[order[k]].max(0.0);
        let b_row = &b_rows[(k * MAX_D_MODEL)..(k * MAX_D_MODEL + d_model)];
        let u_dst = &mut low_rank_u[(k * d_model)..((k + 1) * d_model)];
        if mu > delta + 1e-12 {
            let keep_scale = ((mu - delta) / mu).sqrt() as f32;
            let drop_ratio = (delta / mu) as f32;
            for i in 0..d_model {
                let bi = b_row[i];
                u_dst[i] = if bi.is_finite() { bi * keep_scale } else { 0.0 };
                let res = drop_ratio * bi * bi;
                if res.is_finite() && res > 0.0 {
                    diag_d[i] += res;
                }
            }
        } else {
            u_dst.fill(0.0);
            for i in 0..d_model {
                let res = b_row[i] * b_row[i];
                if res.is_finite() && res > 0.0 {
                    diag_d[i] += res;
                }
            }
        }
    }

    // Add dropped smallest singular direction's diagonal energy into diag_d.
    let dropped_row = &b_rows[(rank_r * MAX_D_MODEL)..(rank_r * MAX_D_MODEL + d_model)];
    for i in 0..d_model {
        let res = dropped_row[i] * dropped_row[i];
        if res.is_finite() && res > 0.0 {
            diag_d[i] += res;
        }
        diag_d[i] = diag_d[i].max(lambda_min);
    }
}

/// Cyclic Jacobi eigensolver for small symmetric matrices (`m <= 9`) in `f64`.
/// Returns `(eigenvalues, eigenvectors_columns)`.
fn jacobi_symmetric_eigen(
    gram: &[f64; (MAX_RANK_R + 1) * (MAX_RANK_R + 1)],
    m: usize,
) -> (
    [f64; MAX_RANK_R + 1],
    [f64; (MAX_RANK_R + 1) * (MAX_RANK_R + 1)],
) {
    const STRIDE: usize = MAX_RANK_R + 1;
    let mut a = *gram;
    let mut v = [0.0_f64; STRIDE * STRIDE];
    for i in 0..m {
        v[i * STRIDE + i] = 1.0;
    }

    for _sweep in 0..8 {
        let mut max_off = 0.0_f64;
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * STRIDE + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-13 {
                    continue;
                }
                let app = a[p * STRIDE + p];
                let aqq = a[q * STRIDE + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * STRIDE + p] = app - t * apq;
                a[q * STRIDE + q] = aqq + t * apq;
                a[p * STRIDE + q] = 0.0;
                a[q * STRIDE + p] = 0.0;

                for k in 0..m {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * STRIDE + p];
                    let akq = a[k * STRIDE + q];
                    let new_p = c * akp - s * akq;
                    let new_q = s * akp + c * akq;
                    a[k * STRIDE + p] = new_p;
                    a[p * STRIDE + k] = new_p;
                    a[k * STRIDE + q] = new_q;
                    a[q * STRIDE + k] = new_q;
                }
                for k in 0..m {
                    let vkp = v[k * STRIDE + p];
                    let vkq = v[k * STRIDE + q];
                    v[k * STRIDE + p] = c * vkp - s * vkq;
                    v[k * STRIDE + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    let mut vals = [0.0_f64; STRIDE];
    for i in 0..m {
        vals[i] = a[i * STRIDE + i].max(0.0);
    }
    (vals, v)
}

/// Projects vector `w` into the L2 ball of radius `max_norm` if `||w||_2 > max_norm`.
#[inline]
pub fn project_l2_ball(w: &mut [f32], max_norm: f32) {
    let n2 = norm_sq(w);
    if n2 > max_norm * max_norm && n2.is_finite() {
        let scale = max_norm / n2.sqrt();
        for x in w.iter_mut() {
            *x *= scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::SplitMix64;

    #[test]
    fn entity_state_within_3584_byte_budget() {
        let e = EntityState::new(1, 64, 4, 3.5);
        let bytes = e.total_memory_bytes();
        assert!(
            bytes <= 3_584,
            "EntityState exceeded 3584 B budget: got {bytes} B (inline={}, params={}, traces={})",
            std::mem::size_of::<EntityState>(),
            std::mem::size_of_val(e.params.as_ref()),
            std::mem::size_of_val(e.trace_phis.as_ref()),
        );
    }

    #[test]
    fn dplr_woodbury_matches_exact_dense_inverse() {
        let d = 16;
        let r = 4;
        let mut diag_d = vec![2.0_f32; d];
        let mut u = vec![0.0_f32; r * d];
        let mut rng = SplitMix64::new(77);

        for _ in 0..25 {
            let mut phi = [0.0_f32; 16];
            for x in &mut phi {
                *x = rng.next_f32() * 2.0 - 1.0;
            }
            let n = norm_sq(&phi).sqrt().max(1.0);
            for x in &mut phi {
                *x /= n;
            }
            dplr_fd_update(&mut diag_d, &mut u, &phi, 1.0, d, r, 0.995, 2.0, 0.25);
        }

        // Verify Woodbury solve A * (A^{-1} x) == x to < 1e-4.
        let cache = WoodburyCache::build(&diag_d, &u, d, r);
        let mut x = [0.0_f32; 16];
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = ((i as f32) * 0.41).sin();
        }
        let mut inv_x = [0.0_f32; 16];
        cache.solve_a_inv(&diag_d, &u, &x, d, &mut inv_x);

        // Compute y = (diag(d) + U^T U) * inv_x.
        let mut y = [0.0_f32; 16];
        for i in 0..d {
            y[i] = diag_d[i] * inv_x[i];
        }
        for a in 0..r {
            let row = &u[(a * d)..((a + 1) * d)];
            let coeff = dot(row, &inv_x);
            axpy(&mut y, coeff, row);
        }
        for i in 0..d {
            assert!(
                (y[i] - x[i]).abs() < 1e-4,
                "Woodbury identity error at {i}: got {}, want {}",
                y[i],
                x[i]
            );
        }
        let qf = cache.quad_form(&diag_d, &u, &x, d);
        let direct = dot(&x, &inv_x);
        assert!((qf - direct).abs() < 1e-4);
    }

    #[test]
    fn dplr_forgetting_increases_sigma_under_inactivity() {
        let d = 32;
        let r = 4;
        let mut diag_d = vec![2.0_f32; d];
        let mut u = vec![0.0_f32; r * d];
        let mut phi = [0.0_f32; 32];
        phi[0] = 0.6;
        phi[5] = 0.8;

        for _ in 0..40 {
            dplr_fd_update(&mut diag_d, &mut u, &phi, 1.0, d, r, 0.99, 2.0, 0.25);
        }
        let c1 = WoodburyCache::build(&diag_d, &u, d, r);
        let var_confident = c1.quad_form(&diag_d, &u, &phi, d);

        // Apply forgetting steps along orthogonal direction.
        let mut orth = [0.0_f32; 32];
        orth[12] = 1.0;
        for _ in 0..80 {
            dplr_fd_update(&mut diag_d, &mut u, &orth, 1.0, d, r, 0.95, 2.0, 0.25);
        }
        let c2 = WoodburyCache::build(&diag_d, &u, d, r);
        let var_after_decay = c2.quad_form(&diag_d, &u, &phi, d);

        assert!(
            var_after_decay > var_confident * 2.0,
            "expected forgetting to raise uncertainty: before={var_confident}, after={var_after_decay}"
        );
    }
}
