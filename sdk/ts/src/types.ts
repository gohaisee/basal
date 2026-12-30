export type DecisionMode = "pass" | "steer" | "veto";
export type SteerReason = "none" | "precedent_veto" | "statistical_advantage";
export type OpeStatus = "valid" | "insufficient_samples" | "insufficient_overlap";

export type ConfigPreset = "balanced" | "router" | "guard";

export interface ContextInput {
  text?: string;
  state_vec?: number[];
  scalars?: Record<string, number> | Array<[string, number]>;
}

export interface ActionCandidate {
  action_id: string;
  action_vec?: number[];
}

export interface DecideRequest {
  entity_id: string;
  context?: string | ContextInput;
  candidates: Array<string | ActionCandidate>;
  proposed_idx?: number;
  episode_id?: string;
}

export interface CandidateEval {
  action_id: string;
  q_hat: number;
  sigma: number;
  lcb: number;
  ucb: number;
  is_vetoed: boolean;
}

export interface Decision {
  trace_id: number;
  mode: DecisionMode;
  reason: SteerReason;
  recommended_idx: number;
  executed_idx: number;
  proposed_idx: number;
  executed_action_id: string;
  recommended_action_id: string;
  propensity: number;
  explored: boolean;
  sigma_diff: number;
  entity_context_version: number;
  candidates: CandidateEval[];
}

export interface OutcomeRequest {
  trace_id: number;
  reward: number;
  terminal?: boolean;
  catastrophic?: boolean;
  error_sig?: number;
}

export interface OpeReport {
  status: OpeStatus;
  n_logged: number;
  n_valid_propensity: number;
  effective_sample_size: number;
  baseline_estimate: number;
  basal_dr_estimate: number;
  estimated_lift: number;
  ci95_low: number;
  ci95_high: number;
  steer_rate: number;
  false_steer_estimate: number;
}

export interface EngineStats {
  d_model: number;
  rank_r: number;
  hot_entities: number;
  loaded_shards: number;
  pending_traces: number;
  evicted_pending_traces: number;
  ope_samples: number;
  global_updates: number;
  total_decisions: number;
  total_outcomes: number;
  entity_footprint_bytes: number;
}

export interface EngineConfigOverrides {
  preset?: ConfigPreset;
  d_model?: 32 | 64 | 128;
  rank_r?: 2 | 4 | 8;
  beta?: number;
  beta_drift?: number;
  lambda_prior_entity?: number;
  lambda_prior_global?: number;
  lambda_min?: number;
  tau_het_sq?: number;
  eta_entity?: number;
  eta_global?: number;
  shrink_mu?: number;
  max_delta_norm?: number;
  max_global_norm?: number;
  reward_min?: number;
  reward_max?: number;
  delta_max?: number;
  gamma?: number;
  td_lambda?: number;
  z_alpha?: number;
  alpha_lcb?: number;
  alpha_ucb?: number;
  min_advantage_margin?: number;
  epsilon_explore?: number;
  catastrophic_threshold?: number;
  veto_similarity_threshold?: number;
  veto_ttl_secs?: number;
  pending_trace_ttl_secs?: number;
  max_hot_entities?: number;
  max_pending_traces?: number;
  global_timescale?: number;
  max_ope_samples?: number;
  min_ope_samples?: number;
  min_ope_ess?: number;
  lock_timeout_ms?: number;
  wal_checkpoint_interval?: number;
  wal_sync_every?: number;
  disable_hierarchy?: boolean;
  disable_cross_features?: boolean;
}
