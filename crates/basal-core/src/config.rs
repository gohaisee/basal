use crate::error::{BasalError, Result};

/// Maximum accepted text payload length in bytes (64 KiB) to guard against DoS inputs.
pub const MAX_TEXT_BYTES: usize = 65_536;

/// Engine configuration for the `basal` online consequence-learning critic.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Internal cross-feature dimensionality (`32 | 64 | 128`, default `64`).
    pub d_model: usize,
    /// Low-rank factor rank for the DPLR precision matrix (`2 | 4 | 8`, default `4`).
    pub rank_r: usize,
    /// Exponential forgetting factor in `(0.90, 1.0]` (default `0.995`).
    /// Setting `1.0` disables forgetting (useful for ablations).
    pub beta: f32,
    /// Minimum forgetting factor during sustained directional drift (used only when `beta < 1.0`).
    pub beta_drift: f32,
    /// Prior diagonal precision for per-entity DPLR matrix.
    pub lambda_prior_entity: f32,
    /// Prior diagonal precision for global domain DPLR matrix.
    pub lambda_prior_global: f32,
    /// Lower floor on diagonal precision entries to guarantee strict positive definiteness.
    pub lambda_min: f32,
    /// Prior heterogeneity variance `tau_het^2` for entity deviation `delta_e ~ N(0, tau_het^2 I)`.
    pub tau_het_sq: f32,
    /// Per-entity learning rate multiplier on preconditioned natural step.
    pub eta_entity: f32,
    /// Global prior learning rate multiplier (slower than `eta_entity`).
    pub eta_global: f32,
    /// Bayesian shrinkage rate pulling `delta_theta` gently toward global prior.
    pub shrink_mu: f32,
    /// L2 trust-region radius on `delta_theta` to block single-outlier collapse.
    pub max_delta_norm: f32,
    /// L2 trust-region radius on `theta_global`.
    pub max_global_norm: f32,
    /// Lower reward clip bound.
    pub reward_min: f32,
    /// Upper reward clip bound.
    pub reward_max: f32,
    /// TD error clipping bound `|delta| <= delta_max`.
    pub delta_max: f32,
    /// Episodic discount factor `gamma` in `[0.0, 1.0)`.
    pub gamma: f32,
    /// Eligibility trace decay `lambda` in `[0.0, 1.0]`.
    pub td_lambda: f32,
    /// Confidence multiplier `z_alpha` for pairwise difference test `Q(a*) - Q(a_prop) > z_alpha * sigma_diff + margin`.
    pub z_alpha: f32,
    /// LCB multiplier used to select the conservative best safe action `a*`.
    pub alpha_lcb: f32,
    /// UCB multiplier reported in per-candidate diagnostics.
    pub alpha_ucb: f32,
    /// Minimum advantage margin required before steering away from the proposed action.
    pub min_advantage_margin: f32,
    /// Exploration probability `epsilon_explore` for honest positivity and OPE (`0.0` = strictly deterministic).
    pub epsilon_explore: f32,
    /// Reward threshold at or below which an outcome auto-triggers 1-shot precedent veto
    /// when `catastrophic_threshold >= reward_min`. Defaults to `-2.0` (disabled below
    /// `reward_min = -1.0`) so noisy binary `+1 / -1` rewards require explicit `catastrophic: true`.
    pub catastrophic_threshold: f32,
    /// Ternary cosine similarity threshold for matching a precedent veto slot.
    pub veto_similarity_threshold: f32,
    /// Default time-to-live (in seconds) for a precedent veto entry before automatic expiry.
    pub veto_ttl_secs: u64,
    /// Maximum TTL (in seconds) for pending traces waiting for delayed outcomes (default 72h).
    pub pending_trace_ttl_secs: u64,
    /// Maximum number of hot entities retained in RAM before LRU cold-shard eviction.
    pub max_hot_entities: usize,
    /// Hard cap on in-memory pending traces waiting for delayed outcomes (default `65_536`, min `64`).
    pub max_pending_traces: usize,
    /// Optional explicit population timescale for global prior forgetting (`0.0` = auto from observed entities).
    pub global_timescale: f32,
    /// Maximum number of logged OPE samples kept in the sliding ring buffer.
    pub max_ope_samples: usize,
    /// Minimum logged samples required before `audit_ope` reports `Valid`.
    pub min_ope_samples: usize,
    /// Minimum Effective Sample Size required before `audit_ope` reports `Valid`.
    pub min_ope_ess: f32,
    /// File lock acquisition timeout in milliseconds.
    pub lock_timeout_ms: u64,
    /// Number of WAL records between automatic checkpoints (0 disables auto-checkpoint).
    pub wal_checkpoint_interval: usize,
    /// Optional periodic WAL `sync_data` interval in appends (`0` = sync on checkpoint/`flush()` only).
    pub wal_sync_every: usize,
    /// Disable global hierarchy (`theta_global` frozen at zero) for ablation testing.
    pub disable_hierarchy: bool,
    /// Disable `state x action` cross-interaction (linear `[s; a]` concatenation) for ablation testing.
    pub disable_cross_features: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

impl EngineConfig {
    /// Balanced default preset: actively and safely steers on multi-tenant server workloads
    /// and agent loops without pessimism starvation.
    pub fn balanced() -> Self {
        Self {
            d_model: 64,
            rank_r: 4,
            beta: 0.995,
            beta_drift: 0.84,
            lambda_prior_entity: 1.5,
            lambda_prior_global: 1.5,
            lambda_min: 0.25,
            tau_het_sq: 0.06,
            eta_entity: 1.0,
            eta_global: 0.85,
            shrink_mu: 0.012,
            max_delta_norm: 6.0,
            max_global_norm: 8.0,
            reward_min: -1.0,
            reward_max: 1.0,
            delta_max: 2.0,
            gamma: 0.95,
            td_lambda: 0.85,
            z_alpha: 0.45,
            alpha_lcb: 0.40,
            alpha_ucb: 1.0,
            min_advantage_margin: 0.02,
            epsilon_explore: 0.06,
            catastrophic_threshold: -2.0,
            veto_similarity_threshold: 0.70,
            veto_ttl_secs: 6 * 3600,
            pending_trace_ttl_secs: 72 * 3600,
            max_hot_entities: 100_000,
            max_pending_traces: 65_536,
            global_timescale: 0.0,
            max_ope_samples: 25_000,
            min_ope_samples: 30,
            min_ope_ess: 20.0,
            lock_timeout_ms: 200,
            wal_checkpoint_interval: 2_000,
            wal_sync_every: 0,
            disable_hierarchy: false,
            disable_cross_features: false,
        }
    }

    /// High-responsiveness server routing preset for dynamic model/strategy personalization.
    pub fn router() -> Self {
        Self {
            beta: 0.98,
            beta_drift: 0.60,
            tau_het_sq: 0.03,
            z_alpha: 0.25,
            alpha_lcb: 0.30,
            min_advantage_margin: 0.01,
            epsilon_explore: 0.06,
            ..Self::balanced()
        }
    }

    /// Ultra-conservative safety-guard preset: intervenes only on precedent veto or strong
    /// statistical confidence.
    pub fn guard() -> Self {
        Self {
            beta: 0.995,
            beta_drift: 0.84,
            tau_het_sq: 0.12,
            z_alpha: 1.25,
            alpha_lcb: 0.85,
            min_advantage_margin: 0.04,
            epsilon_explore: 0.04,
            ..Self::balanced()
        }
    }

    /// Constructs a preset configuration by name (`"balanced"`, `"router"`, or `"guard"`).
    pub fn from_preset(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "balanced" | "default" => Ok(Self::balanced()),
            "router" => Ok(Self::router()),
            "guard" => Ok(Self::guard()),
            other => {
                let mut msg = String::from("unknown preset '");
                msg.push_str(other);
                msg.push_str("' (expected balanced, router, or guard)");
                Err(BasalError::InvalidConfig(msg))
            }
        }
    }

    /// Validates all numeric invariants before constructing an `Engine`.
    pub fn validate(&self) -> Result<()> {
        #[inline(never)]
        fn bad(msg: &str) -> BasalError {
            BasalError::InvalidConfig(String::from(msg))
        }
        if !matches!(self.d_model, 32 | 64 | 128) {
            return Err(bad("d_model must be one of 32, 64, or 128"));
        }
        if !matches!(self.rank_r, 2 | 4 | 8) {
            return Err(bad("rank_r must be one of 2, 4, or 8"));
        }
        if !(0.90..=1.0).contains(&self.beta) || !self.beta.is_finite() {
            return Err(bad("beta must be in [0.90, 1.0]"));
        }
        if !(0.50..=1.0).contains(&self.beta_drift) || !self.beta_drift.is_finite() {
            return Err(bad("beta_drift must be in [0.50, 1.0]"));
        }
        if self.lambda_min <= 0.0 || !self.lambda_min.is_finite() {
            return Err(bad("lambda_min must be > 0"));
        }
        if self.tau_het_sq <= 0.0 || !self.tau_het_sq.is_finite() {
            return Err(bad("tau_het_sq must be > 0"));
        }
        if self.lambda_prior_entity < self.lambda_min || self.lambda_prior_global < self.lambda_min {
            return Err(bad("lambda_prior must be >= lambda_min"));
        }
        if self.reward_min >= self.reward_max
            || !self.reward_min.is_finite()
            || !self.reward_max.is_finite()
        {
            return Err(bad("reward_min must be < reward_max"));
        }
        if !(0.0..=1.0).contains(&self.epsilon_explore) || !self.epsilon_explore.is_finite() {
            return Err(bad("epsilon_explore must be in [0.0, 1.0]"));
        }
        if !(0.0..1.0).contains(&self.gamma) || !self.gamma.is_finite() {
            return Err(bad("gamma must be in [0.0, 1.0)"));
        }
        if !(0.0..=1.0).contains(&self.td_lambda) || !self.td_lambda.is_finite() {
            return Err(bad("td_lambda must be in [0.0, 1.0]"));
        }
        if self.max_hot_entities == 0 {
            return Err(bad("max_hot_entities must be >= 1"));
        }
        if self.max_pending_traces < 64 {
            return Err(bad("max_pending_traces must be >= 64"));
        }
        if self.global_timescale < 0.0 || !self.global_timescale.is_finite() {
            return Err(bad("global_timescale must be >= 0"));
        }
        if self.z_alpha < 0.0 || !self.z_alpha.is_finite() {
            return Err(bad("z_alpha must be >= 0"));
        }
        if self.alpha_lcb < 0.0 || !self.alpha_lcb.is_finite() {
            return Err(bad("alpha_lcb must be >= 0"));
        }
        if self.alpha_ucb < 0.0 || !self.alpha_ucb.is_finite() {
            return Err(bad("alpha_ucb must be >= 0"));
        }
        if self.delta_max <= 0.0 || !self.delta_max.is_finite() {
            return Err(bad("delta_max must be > 0"));
        }
        if self.eta_entity <= 0.0 || !self.eta_entity.is_finite() {
            return Err(bad("eta_entity must be > 0"));
        }
        if self.eta_global < 0.0 || !self.eta_global.is_finite() {
            return Err(bad("eta_global must be >= 0"));
        }
        if self.shrink_mu < 0.0 || !self.shrink_mu.is_finite() {
            return Err(bad("shrink_mu must be >= 0"));
        }
        if self.max_delta_norm <= 0.0 || !self.max_delta_norm.is_finite() {
            return Err(bad("max_delta_norm must be > 0"));
        }
        if self.max_global_norm <= 0.0 || !self.max_global_norm.is_finite() {
            return Err(bad("max_global_norm must be > 0"));
        }
        if !(0.0..=1.0).contains(&self.veto_similarity_threshold)
            || !self.veto_similarity_threshold.is_finite()
        {
            return Err(bad("veto_similarity_threshold must be in [0.0, 1.0]"));
        }
        Ok(())
    }

    /// Packs feature-compatibility flags into a deterministic bitmask stored in BSNP headers.
    pub fn config_flags(&self) -> u32 {
        let mut flags = 0_u32;
        if self.disable_hierarchy {
            flags |= 1 << 0;
        }
        if self.disable_cross_features {
            flags |= 1 << 1;
        }
        flags
    }
}
