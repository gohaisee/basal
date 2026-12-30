//! Honest Off-Policy Evaluation (`AuditOPE`) using Self-Normalized Clipped / Switch Doubly
//! Robust (SN-Switch-DR) estimation with strict positivity checks and Effective Sample Size (ESS).

/// Statistical validity status of an `OpeReport`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpeStatus {
    /// Positivity overlap, sample count, and ESS thresholds are all satisfied.
    Valid,
    /// Not enough joined `(decision, outcome)` observations yet.
    InsufficientSamples,
    /// Behavior policy lacked exploration overlap (`epsilon_explore == 0` or ESS below floor).
    InsufficientOverlap,
}

impl OpeStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Valid => "valid",
            Self::InsufficientSamples => "insufficient_samples",
            Self::InsufficientOverlap => "insufficient_overlap",
        }
    }
}

/// One logged `(decision, outcome)` sample used by `AuditOPE`.
#[derive(Debug, Clone, Copy)]
pub struct OpeSample {
    pub propensity: f32,
    pub epsilon_at_decide: f32,
    pub num_safe_candidates: u16,
    pub executed_is_recommended: bool,
    pub executed_is_proposed: bool,
    pub recommended_is_proposed: bool,
    pub reward: f32,
    pub q_hat_executed: f32,
    pub q_hat_recommended: f32,
    pub q_hat_proposed: f32,
}

/// Output of `Engine::audit_ope()`.
#[derive(Debug, Clone)]
pub struct OpeReport {
    pub status: OpeStatus,
    pub n_logged: usize,
    pub n_valid_propensity: usize,
    pub effective_sample_size: f32,
    pub baseline_estimate: f32,
    pub basal_dr_estimate: f32,
    pub estimated_lift: f32,
    pub ci95_low: f32,
    pub ci95_high: f32,
    pub steer_rate: f32,
    pub false_steer_estimate: f32,
}

/// Sliding ring buffer storing OPE samples and computing SN-Switch-DR counterfactual estimates.
#[derive(Debug, Clone)]
pub struct OpeStore {
    samples: Vec<OpeSample>,
    capacity: usize,
    head: usize,
}

impl OpeStore {
    pub fn new(capacity: usize) -> Self {
        Self {
            samples: Vec::new(),
            capacity: capacity.max(1),
            head: 0,
        }
    }

    pub fn push(&mut self, sample: OpeSample) {
        if self.samples.len() < self.capacity {
            self.samples.push(sample);
        } else {
            let idx = self.head % self.capacity;
            self.samples[idx] = sample;
            self.head = (idx + 1) % self.capacity;
        }
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Returns all logged samples in chronological order (oldest -> newest) for BSNP snapshots.
    pub fn samples_in_order(&self) -> Vec<OpeSample> {
        if self.samples.len() < self.capacity || self.head == 0 {
            return self.samples.clone();
        }
        let split = self.head % self.samples.len();
        let mut out = Vec::with_capacity(self.samples.len());
        out.extend_from_slice(&self.samples[split..]);
        out.extend_from_slice(&self.samples[..split]);
        out
    }

    /// Replaces the in-memory ring buffer with checkpointed samples in chronological order.
    pub fn load_samples(&mut self, samples: Vec<OpeSample>) {
        self.samples.clear();
        self.head = 0;
        for s in samples {
            self.push(s);
        }
    }

    /// Evaluates `basal`'s deterministic target policy `pi_e` (`recommended`) against the
    /// `Always-Proposed (LLM Default)` baseline `pi_0` (`proposed`) using SN-Switch-DR.
    pub fn audit(&self, min_samples: usize, min_ess: f32) -> OpeReport {
        let n_logged = self.samples.len();
        if n_logged < min_samples {
            return OpeReport {
                status: OpeStatus::InsufficientSamples,
                n_logged,
                n_valid_propensity: 0,
                effective_sample_size: 0.0,
                baseline_estimate: 0.0,
                basal_dr_estimate: 0.0,
                estimated_lift: 0.0,
                ci95_low: 0.0,
                ci95_high: 0.0,
                steer_rate: 0.0,
                false_steer_estimate: 0.0,
            };
        }

        let mut n_valid = 0_usize;
        let mut steer_count = 0_usize;
        let mut steered_with_positivity = 0_usize;
        let mut steered_baseline_observed = 0_usize;
        let mut min_pos_eps = f32::INFINITY;
        let mut max_k_safe = 2_u16;
        let mut any_exploration = false;

        for s in &self.samples {
            if !s.recommended_is_proposed {
                steer_count += 1;
                if s.epsilon_at_decide > 0.0 && s.num_safe_candidates >= 2 {
                    steered_with_positivity += 1;
                }
                if s.executed_is_proposed {
                    steered_baseline_observed += 1;
                }
            }
            if s.propensity > 0.0 && s.propensity <= 1.0 && s.propensity.is_finite() {
                n_valid += 1;
            }
            if s.epsilon_at_decide > 0.0 {
                any_exploration = true;
                if s.epsilon_at_decide < min_pos_eps {
                    min_pos_eps = s.epsilon_at_decide;
                }
            }
            if s.num_safe_candidates > max_k_safe {
                max_k_safe = s.num_safe_candidates;
            }
        }

        let steer_rate = (steer_count as f32) / (n_logged as f32);

        // Strict positivity check: if `epsilon_explore == 0` globally (no randomized exploration),
        // or steered decisions have zero exploration positivity, report InsufficientOverlap honestly.
        if !any_exploration
            || n_valid < min_samples
            || (steer_count > 0 && steered_with_positivity == 0)
        {
            return OpeReport {
                status: OpeStatus::InsufficientOverlap,
                n_logged,
                n_valid_propensity: n_valid,
                effective_sample_size: 0.0,
                baseline_estimate: 0.0,
                basal_dr_estimate: 0.0,
                estimated_lift: 0.0,
                ci95_low: 0.0,
                ci95_high: 0.0,
                steer_rate,
                false_steer_estimate: 0.0,
            };
        }

        // Adaptive switch threshold accounting for Boltzmann-UCB positivity floor (`0.28 * 0.75 = 0.21`)
        // with baseline audit share: preserves exact unbiasedness for nominal exploration weights,
        // while switching only extreme propensity anomalies to the direct model.
        let nominal_max_w = f64::from(max_k_safe) / (0.21 * f64::from(min_pos_eps.max(1e-4)));
        let switch_tau = (nominal_max_w * 2.5).max(100.0);

        let mut sum_we = 0.0_f64;
        let mut sum_we_sq = 0.0_f64;
        let mut sum_w0 = 0.0_f64;
        let mut sum_w0_sq = 0.0_f64;

        let mut sum_qe = 0.0_f64;
        let mut sum_q0 = 0.0_f64;
        let mut sum_we_res = 0.0_f64;
        let mut sum_w0_res = 0.0_f64;

        let mut steered_neg_count = 0_usize;
        let mut steered_exec_count = 0_usize;

        let mut weights_e = Vec::with_capacity(n_valid);
        let mut weights_0 = Vec::with_capacity(n_valid);
        let mut residuals = Vec::with_capacity(n_valid);
        let mut q_diffs = Vec::with_capacity(n_valid);

        for s in &self.samples {
            if !(s.propensity > 0.0 && s.propensity <= 1.0 && s.propensity.is_finite()) {
                continue;
            }
            let p = f64::from(s.propensity);
            let raw_we = if s.executed_is_recommended { 1.0 / p } else { 0.0 };
            let raw_w0 = if s.executed_is_proposed { 1.0 / p } else { 0.0 };
            let we = if raw_we <= switch_tau { raw_we } else { 0.0 };
            let w0 = if raw_w0 <= switch_tau { raw_w0 } else { 0.0 };

            let res = f64::from(s.reward - s.q_hat_executed);
            let qe = f64::from(s.q_hat_recommended);
            let q0 = f64::from(s.q_hat_proposed);

            sum_we += we;
            sum_we_sq += we * we;
            sum_w0 += w0;
            sum_w0_sq += w0 * w0;

            sum_qe += qe;
            sum_q0 += q0;
            sum_we_res += we * res;
            sum_w0_res += w0 * res;

            weights_e.push(we);
            weights_0.push(w0);
            residuals.push(res);
            q_diffs.push(qe - q0);

            if !s.recommended_is_proposed && s.executed_is_recommended {
                steered_exec_count += 1;
                if s.reward < 0.0 {
                    steered_neg_count += 1;
                }
            }
        }

        let n_f = weights_e.len() as f64;
        let ess_e = if sum_we_sq > 0.0 {
            (sum_we * sum_we) / sum_we_sq
        } else {
            0.0
        };
        let ess_0 = if sum_w0_sq > 0.0 {
            (sum_w0 * sum_w0) / sum_w0_sq
        } else {
            0.0
        };
        let ess = ess_e.min(ess_0) as f32;

        let false_steer_estimate = if steered_exec_count > 0 {
            (steered_neg_count as f32) / (steered_exec_count as f32)
        } else {
            0.0
        };

        if ess < min_ess
            || sum_we <= 1e-9
            || sum_w0 <= 1e-9
            || (steer_count >= 20 && steered_baseline_observed == 0)
        {
            return OpeReport {
                status: OpeStatus::InsufficientOverlap,
                n_logged,
                n_valid_propensity: n_valid,
                effective_sample_size: ess,
                baseline_estimate: 0.0,
                basal_dr_estimate: 0.0,
                estimated_lift: 0.0,
                ci95_low: 0.0,
                ci95_high: 0.0,
                steer_rate,
                false_steer_estimate,
            };
        }

        // Self-Normalized Doubly Robust estimates for target policy `pi_e` and baseline `pi_0`.
        let mean_res_e = sum_we_res / sum_we;
        let mean_res_0 = sum_w0_res / sum_w0;
        let v_e = (sum_qe / n_f) + mean_res_e;
        let v_0 = (sum_q0 / n_f) + mean_res_0;
        let lift = v_e - v_0;

        // Paired influence-function variance for `lift = V_SN-DR(pi_e) - V_SN-DR(pi_0)`.
        let mut psi_sum = 0.0_f64;
        let mut psi_vals = Vec::with_capacity(weights_e.len());
        for i in 0..weights_e.len() {
            let term_e = (n_f * weights_e[i] / sum_we) * (residuals[i] - mean_res_e);
            let term_0 = (n_f * weights_0[i] / sum_w0) * (residuals[i] - mean_res_0);
            let psi = q_diffs[i] + term_e - term_0;
            psi_sum += psi;
            psi_vals.push(psi);
        }
        let psi_mean = psi_sum / n_f;
        let mut var_num = 0.0_f64;
        for &p in &psi_vals {
            let diff = p - psi_mean;
            var_num += diff * diff;
        }
        let se = if weights_e.len() > 1 {
            (var_num / (n_f * (n_f - 1.0))).max(0.0).sqrt()
        } else {
            0.0
        };
        let half_width = 1.96 * se;

        OpeReport {
            status: OpeStatus::Valid,
            n_logged,
            n_valid_propensity: n_valid,
            effective_sample_size: ess,
            baseline_estimate: v_0 as f32,
            basal_dr_estimate: v_e as f32,
            estimated_lift: lift as f32,
            ci95_low: (lift - half_width) as f32,
            ci95_high: (lift + half_width) as f32,
            steer_rate,
            false_steer_estimate,
        }
    }
}
