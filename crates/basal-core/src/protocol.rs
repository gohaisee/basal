//! Shared JSON protocol helpers for C-ABI, WASM, HTTP server, MCP, and CLI.

use crate::config::EngineConfig;
use crate::engine::{Decision, Engine, EngineStats, OutcomeInput};
use crate::error::{BasalError, Result};
use crate::features::{ActionCandidate, ContextInput};
use crate::json::{JsonValue, parse_json};
use crate::ope::OpeReport;

/// Parses optional config overrides from a JSON object (empty or null yields default config).
///
/// Supports `"preset": "balanced" | "router" | "guard"` as the base configuration before
/// applying individual field overrides, covers every field of `EngineConfig`, and rejects
/// unknown keys with `BasalError::InvalidConfig`.
pub fn config_from_json(json_str: &str) -> Result<EngineConfig> {
    let trimmed = json_str.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(EngineConfig::default());
    }
    let val = parse_json(trimmed)?;
    let entries = val
        .as_object()
        .ok_or_else(|| BasalError::InvalidConfig("config JSON must be an object".into()))?;

    let mut cfg = if let Some(preset_val) = val.get("preset") {
        let name = preset_val
            .as_str()
            .ok_or_else(|| BasalError::InvalidConfig("field 'preset' must be a string".into()))?;
        EngineConfig::from_preset(name)?
    } else {
        EngineConfig::default()
    };

    #[inline(never)]
    fn cfg_field_err(prefix: &str, k: &str, suffix: &str) -> BasalError {
        let mut msg = String::with_capacity(prefix.len() + k.len() + suffix.len());
        msg.push_str(prefix);
        msg.push_str(k);
        msg.push_str(suffix);
        BasalError::InvalidConfig(msg)
    }
    #[inline(never)]
    fn req_u64(k: &str, v: &JsonValue) -> Result<u64> {
        v.as_u64()
            .ok_or_else(|| cfg_field_err("field '", k, "' must be a non-negative integer"))
    }
    #[inline(never)]
    fn req_f32(k: &str, v: &JsonValue) -> Result<f32> {
        v.as_f64()
            .map(|n| n as f32)
            .ok_or_else(|| cfg_field_err("field '", k, "' must be a number"))
    }
    #[inline(never)]
    fn req_bool(k: &str, v: &JsonValue) -> Result<bool> {
        v.as_bool()
            .ok_or_else(|| cfg_field_err("field '", k, "' must be a boolean"))
    }

    for (k, v) in entries {
        match k.as_str() {
            "preset" => {}
            "d_model" => cfg.d_model = req_u64(k, v)? as usize,
            "rank_r" => cfg.rank_r = req_u64(k, v)? as usize,
            "beta" => cfg.beta = req_f32(k, v)?,
            "beta_drift" => cfg.beta_drift = req_f32(k, v)?,
            "lambda_prior_entity" => cfg.lambda_prior_entity = req_f32(k, v)?,
            "lambda_prior_global" => cfg.lambda_prior_global = req_f32(k, v)?,
            "lambda_min" => cfg.lambda_min = req_f32(k, v)?,
            "tau_het_sq" => cfg.tau_het_sq = req_f32(k, v)?,
            "eta_entity" => cfg.eta_entity = req_f32(k, v)?,
            "eta_global" => cfg.eta_global = req_f32(k, v)?,
            "shrink_mu" => cfg.shrink_mu = req_f32(k, v)?,
            "max_delta_norm" => cfg.max_delta_norm = req_f32(k, v)?,
            "max_global_norm" => cfg.max_global_norm = req_f32(k, v)?,
            "reward_min" => cfg.reward_min = req_f32(k, v)?,
            "reward_max" => cfg.reward_max = req_f32(k, v)?,
            "delta_max" => cfg.delta_max = req_f32(k, v)?,
            "gamma" => cfg.gamma = req_f32(k, v)?,
            "td_lambda" => cfg.td_lambda = req_f32(k, v)?,
            "z_alpha" => cfg.z_alpha = req_f32(k, v)?,
            "alpha_lcb" => cfg.alpha_lcb = req_f32(k, v)?,
            "alpha_ucb" => cfg.alpha_ucb = req_f32(k, v)?,
            "min_advantage_margin" => cfg.min_advantage_margin = req_f32(k, v)?,
            "epsilon_explore" => cfg.epsilon_explore = req_f32(k, v)?,
            "catastrophic_threshold" => cfg.catastrophic_threshold = req_f32(k, v)?,
            "veto_similarity_threshold" => cfg.veto_similarity_threshold = req_f32(k, v)?,
            "veto_ttl_secs" => cfg.veto_ttl_secs = req_u64(k, v)?,
            "pending_trace_ttl_secs" => cfg.pending_trace_ttl_secs = req_u64(k, v)?,
            "max_hot_entities" => cfg.max_hot_entities = req_u64(k, v)? as usize,
            "max_pending_traces" => cfg.max_pending_traces = req_u64(k, v)? as usize,
            "global_timescale" => cfg.global_timescale = req_f32(k, v)?,
            "max_ope_samples" => cfg.max_ope_samples = req_u64(k, v)? as usize,
            "min_ope_samples" => cfg.min_ope_samples = req_u64(k, v)? as usize,
            "min_ope_ess" => cfg.min_ope_ess = req_f32(k, v)?,
            "lock_timeout_ms" => cfg.lock_timeout_ms = req_u64(k, v)?,
            "wal_checkpoint_interval" => cfg.wal_checkpoint_interval = req_u64(k, v)? as usize,
            "wal_sync_every" => cfg.wal_sync_every = req_u64(k, v)? as usize,
            "disable_hierarchy" => cfg.disable_hierarchy = req_bool(k, v)?,
            "disable_cross_features" => cfg.disable_cross_features = req_bool(k, v)?,
            other => {
                return Err(cfg_field_err("unknown config field '", other, "'"));
            }
        }
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Executes `Engine::decide` from a JSON request value.
pub fn decide_from_value(engine: &mut Engine, val: &JsonValue) -> Result<Decision> {
    let entity_id = val
        .get("entity_id")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| BasalError::InvalidInput("missing required string field 'entity_id'".into()))?;

    let mut text: Option<String> = None;
    let mut state_vec: Option<Vec<f32>> = None;
    let mut scalar_owned: Vec<(String, f32)> = Vec::new();

    if let Some(ctx_val) = val.get("context") {
        match ctx_val {
            JsonValue::String(s) => text = Some(s.clone()),
            JsonValue::Object(_) => {
                if let Some(t) = ctx_val.get("text").and_then(JsonValue::as_str) {
                    text = Some(t.to_string());
                }
                if let Some(arr) = ctx_val.get("state_vec").and_then(JsonValue::as_array) {
                    state_vec = Some(parse_f32_array(arr)?);
                }
                if let Some(sc_val) = ctx_val.get("scalars") {
                    parse_scalars_value(sc_val, &mut scalar_owned)?;
                }
            }
            JsonValue::Null => {}
            _ => {
                return Err(BasalError::InvalidInput(
                    "field 'context' must be a string or object".into(),
                ));
            }
        }
    }
    // Convenience top-level fallbacks.
    if text.is_none()
        && let Some(t) = val.get("text").and_then(JsonValue::as_str)
    {
        text = Some(t.to_string());
    }
    if state_vec.is_none()
        && let Some(arr) = val.get("state_vec").and_then(JsonValue::as_array)
    {
        state_vec = Some(parse_f32_array(arr)?);
    }
    if scalar_owned.is_empty()
        && let Some(sc_val) = val.get("scalars")
    {
        parse_scalars_value(sc_val, &mut scalar_owned)?;
    }

    let cands_arr = val
        .get("candidates")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| BasalError::InvalidInput("missing required array field 'candidates'".into()))?;
    if cands_arr.is_empty() {
        return Err(BasalError::InvalidInput(
            "candidates array must not be empty".into(),
        ));
    }

    let mut cand_owned: Vec<(String, Option<Vec<f32>>)> = Vec::with_capacity(cands_arr.len());
    for item in cands_arr {
        match item {
            JsonValue::String(s) => cand_owned.push((s.clone(), None)),
            JsonValue::Object(_) => {
                let aid = item
                    .get("action_id")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        BasalError::InvalidInput("candidate object missing 'action_id'".into())
                    })?;
                let avec = match item.get("action_vec").and_then(JsonValue::as_array) {
                    Some(a) => Some(parse_f32_array(a)?),
                    None => None,
                };
                cand_owned.push((aid.to_string(), avec));
            }
            _ => {
                return Err(BasalError::InvalidInput(
                    "candidate entry must be a string or object".into(),
                ));
            }
        }
    }

    let proposed_idx = val
        .get("proposed_idx")
        .and_then(JsonValue::as_u64)
        .map(|v| v as usize);
    let episode_id = val.get("episode_id").and_then(JsonValue::as_str);

    let scalar_refs: Vec<(&str, f32)> = scalar_owned
        .iter()
        .map(|(k, v)| (k.as_str(), *v))
        .collect();
    let cand_refs: Vec<ActionCandidate<'_>> = cand_owned
        .iter()
        .map(|(id, av)| ActionCandidate {
            action_id: id.as_str(),
            action_vec: av.as_deref(),
        })
        .collect();

    let ctx = ContextInput {
        state_vec: state_vec.as_deref(),
        text: text.as_deref(),
        scalars: &scalar_refs,
    };

    engine.decide(entity_id, &ctx, &cand_refs, proposed_idx, episode_id)
}

/// Executes `Engine::decide` from a raw JSON string.
pub fn decide_from_json(engine: &mut Engine, req_json: &str) -> Result<Decision> {
    let val = parse_json(req_json)?;
    decide_from_value(engine, &val)
}

/// Parses an `OutcomeInput` from a JSON value.
pub fn outcome_from_value(val: &JsonValue) -> Result<OutcomeInput> {
    let trace_id = val
        .get("trace_id")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| BasalError::InvalidInput("missing required uint field 'trace_id'".into()))?;
    let reward = val
        .get("reward")
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| BasalError::InvalidInput("missing required number field 'reward'".into()))?
        as f32;
    let terminal = val
        .get("terminal")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let catastrophic = val
        .get("catastrophic")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let error_sig = val
        .get("error_sig")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0) as u32;
    let now_unix_s = val.get("now_unix_s").and_then(JsonValue::as_u64);
    Ok(OutcomeInput {
        trace_id,
        reward,
        terminal,
        catastrophic,
        error_sig,
        now_unix_s,
    })
}

pub fn decision_to_value(dec: &Decision) -> JsonValue {
    let cands: Vec<JsonValue> = dec
        .candidates
        .iter()
        .map(|c| {
            JsonValue::Object(vec![
                ("action_id".into(), JsonValue::String(c.action_id.clone())),
                ("q_hat".into(), JsonValue::Number(f64::from(c.q_hat))),
                ("sigma".into(), JsonValue::Number(f64::from(c.sigma))),
                ("lcb".into(), JsonValue::Number(f64::from(c.lcb))),
                ("ucb".into(), JsonValue::Number(f64::from(c.ucb))),
                ("is_vetoed".into(), JsonValue::Bool(c.is_vetoed)),
            ])
        })
        .collect();

    JsonValue::Object(vec![
        ("trace_id".into(), JsonValue::Number(dec.trace_id as f64)),
        ("mode".into(), JsonValue::String(dec.mode.as_str().into())),
        ("reason".into(), JsonValue::String(dec.reason.as_str().into())),
        (
            "recommended_idx".into(),
            JsonValue::Number(dec.recommended_idx as f64),
        ),
        (
            "executed_idx".into(),
            JsonValue::Number(dec.executed_idx as f64),
        ),
        (
            "proposed_idx".into(),
            JsonValue::Number(dec.proposed_idx as f64),
        ),
        (
            "executed_action_id".into(),
            JsonValue::String(dec.executed_action_id.clone()),
        ),
        (
            "recommended_action_id".into(),
            JsonValue::String(dec.recommended_action_id.clone()),
        ),
        ("propensity".into(), JsonValue::Number(f64::from(dec.propensity))),
        ("explored".into(), JsonValue::Bool(dec.explored)),
        ("sigma_diff".into(), JsonValue::Number(f64::from(dec.sigma_diff))),
        (
            "entity_context_version".into(),
            JsonValue::Number(f64::from(dec.entity_context_version)),
        ),
        ("candidates".into(), JsonValue::Array(cands)),
    ])
}

pub fn decision_to_json(dec: &Decision) -> String {
    decision_to_value(dec).to_json_string()
}

pub fn ope_to_value(rep: &OpeReport) -> JsonValue {
    JsonValue::Object(vec![
        ("status".into(), JsonValue::String(rep.status.as_str().into())),
        ("n_logged".into(), JsonValue::Number(rep.n_logged as f64)),
        (
            "n_valid_propensity".into(),
            JsonValue::Number(rep.n_valid_propensity as f64),
        ),
        (
            "effective_sample_size".into(),
            JsonValue::Number(f64::from(rep.effective_sample_size)),
        ),
        (
            "baseline_estimate".into(),
            JsonValue::Number(f64::from(rep.baseline_estimate)),
        ),
        (
            "basal_dr_estimate".into(),
            JsonValue::Number(f64::from(rep.basal_dr_estimate)),
        ),
        (
            "estimated_lift".into(),
            JsonValue::Number(f64::from(rep.estimated_lift)),
        ),
        ("ci95_low".into(), JsonValue::Number(f64::from(rep.ci95_low))),
        ("ci95_high".into(), JsonValue::Number(f64::from(rep.ci95_high))),
        ("steer_rate".into(), JsonValue::Number(f64::from(rep.steer_rate))),
        (
            "false_steer_estimate".into(),
            JsonValue::Number(f64::from(rep.false_steer_estimate)),
        ),
    ])
}

pub fn ope_to_json(rep: &OpeReport) -> String {
    ope_to_value(rep).to_json_string()
}

pub fn stats_to_value(st: &EngineStats) -> JsonValue {
    JsonValue::Object(vec![
        ("d_model".into(), JsonValue::Number(st.d_model as f64)),
        ("rank_r".into(), JsonValue::Number(st.rank_r as f64)),
        ("hot_entities".into(), JsonValue::Number(st.hot_entities as f64)),
        ("loaded_shards".into(), JsonValue::Number(st.loaded_shards as f64)),
        (
            "pending_traces".into(),
            JsonValue::Number(st.pending_traces as f64),
        ),
        (
            "evicted_pending_traces".into(),
            JsonValue::Number(st.evicted_pending_traces as f64),
        ),
        ("ope_samples".into(), JsonValue::Number(st.ope_samples as f64)),
        (
            "global_updates".into(),
            JsonValue::Number(st.global_updates as f64),
        ),
        (
            "total_decisions".into(),
            JsonValue::Number(st.total_decisions as f64),
        ),
        (
            "total_outcomes".into(),
            JsonValue::Number(st.total_outcomes as f64),
        ),
        (
            "entity_footprint_bytes".into(),
            JsonValue::Number(st.entity_footprint_bytes as f64),
        ),
    ])
}

pub fn stats_to_json(st: &EngineStats) -> String {
    stats_to_value(st).to_json_string()
}

fn parse_f32_array(arr: &[JsonValue]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let n = v
            .as_f64()
            .ok_or_else(|| BasalError::InvalidInput("numeric array contains non-number".into()))?;
        out.push(n as f32);
    }
    Ok(out)
}

fn parse_scalars_value(val: &JsonValue, out: &mut Vec<(String, f32)>) -> Result<()> {
    match val {
        JsonValue::Null => Ok(()),
        JsonValue::Object(entries) => {
            for (k, v) in entries {
                let Some(num) = v.as_f64() else {
                    let mut msg = String::from("scalar '");
                    msg.push_str(k);
                    msg.push_str("' value must be a number");
                    return Err(BasalError::InvalidInput(msg));
                };
                out.push((k.clone(), num as f32));
            }
            Ok(())
        }
        JsonValue::Array(items) => {
            for item in items {
                let pair = item.as_array().ok_or_else(|| {
                    BasalError::InvalidInput(
                        "scalars array entries must be [name, number] pairs".into(),
                    )
                })?;
                if pair.len() != 2 {
                    return Err(BasalError::InvalidInput(
                        "scalars array entries must have length 2".into(),
                    ));
                }
                let k = pair[0].as_str().ok_or_else(|| {
                    BasalError::InvalidInput("scalar pair key must be a string".into())
                })?;
                let num = pair[1].as_f64().ok_or_else(|| {
                    BasalError::InvalidInput("scalar pair value must be a number".into())
                })?;
                out.push((k.to_string(), num as f32));
            }
            Ok(())
        }
        _ => Err(BasalError::InvalidInput(
            "field 'scalars' must be an object or array of [key, value] pairs".into(),
        )),
    }
}
