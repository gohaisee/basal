//! Agent `pre-tool` and `post-tool` hook runner supporting Claude Code and Antigravity JSON schemas.
//!
//! Guarantees:
//! - Strict fail-open `{}` within `lock_timeout_ms` (default 150 ms) under lock contention.
//! - Zero prompt token tax on normal `Pass` turns (`{}`).
//! - Exactly 1-time deny per `(session_id, step_fingerprint)` so parallel sessions are isolated
//!   and an agent can never enter an infinite denial deadlock.

use basal_core::hash::fnv1a_64;
use basal_core::json::{JsonValue, parse_json, write_json_str};
use basal_core::{
    ActionCandidate, ContextInput, DecisionMode, Engine, EngineConfig, OutcomeInput,
};
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

const MAX_HOOK_STDIN_BYTES: usize = 512 * 1024;
const SESSION_HISTORY_CAP: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookFormat {
    Auto,
    Claude,
    Antigravity,
}

impl HookFormat {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "claude" => Self::Claude,
            "antigravity" => Self::Antigravity,
            _ => Self::Auto,
        }
    }
}

/// Persisted lightweight per-session hook state (isolated per `session_id` / `conversationId`).
#[derive(Debug, Clone, Default)]
struct SessionState {
    recent_actions: Vec<String>,
    recent_failures: Vec<String>,
    denied_fingerprints: Vec<u64>,
    last_trace_id: u64,
    last_action: String,
    last_context_summary: String,
}

impl SessionState {
    fn load(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(val) = parse_json(&raw) else {
            return Self::default();
        };
        let read_strs = |key: &str| -> Vec<String> {
            val.get(key)
                .and_then(JsonValue::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default()
        };
        let denied_fingerprints = val
            .get("denied_fingerprints")
            .and_then(JsonValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().and_then(|s| s.parse::<u64>().ok()))
                    .collect()
            })
            .unwrap_or_default();

        Self {
            recent_actions: read_strs("recent_actions"),
            recent_failures: read_strs("recent_failures"),
            denied_fingerprints,
            last_trace_id: val
                .get("last_trace_id")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            last_action: val
                .get("last_action")
                .and_then(JsonValue::as_str)
                .unwrap_or_default()
                .to_string(),
            last_context_summary: val
                .get("last_context_summary")
                .and_then(JsonValue::as_str)
                .unwrap_or_default()
                .to_string(),
        }
    }

    fn save(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let to_arr = |v: &[String]| -> JsonValue {
            JsonValue::Array(v.iter().map(|s| JsonValue::String(s.clone())).collect())
        };
        let fps = JsonValue::Array(
            self.denied_fingerprints
                .iter()
                .map(|fp| JsonValue::String(fp.to_string()))
                .collect(),
        );
        let obj = JsonValue::Object(vec![
            ("recent_actions".into(), to_arr(&self.recent_actions)),
            ("recent_failures".into(), to_arr(&self.recent_failures)),
            ("denied_fingerprints".into(), fps),
            (
                "last_trace_id".into(),
                JsonValue::Number(self.last_trace_id as f64),
            ),
            (
                "last_action".into(),
                JsonValue::String(self.last_action.clone()),
            ),
            (
                "last_context_summary".into(),
                JsonValue::String(self.last_context_summary.clone()),
            ),
        ]);
        let tmp = path.with_extension("json.tmp");
        if let Ok(mut f) = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)
            && f.write_all(obj.to_json_string().as_bytes()).is_ok()
        {
            let _ = fs::rename(&tmp, path);
        }
    }
}

/// Runs `basal hook pre-tool`. Always prints valid JSON (`{}` on pass or fail-open) and exits 0.
pub fn run_pre_tool(state_dir: &Path, format: HookFormat, lock_timeout_ms: u64) -> String {
    let payload = match read_capped_stdin() {
        Some(v) => v,
        None => return "{}".to_string(),
    };
    let detected = resolve_format(format, &payload);
    let session_id = extract_session_id(&payload);
    let cwd = extract_cwd(&payload);
    let entity_id = resolve_repo_entity(&cwd);
    let (tool_name, command_or_target) = extract_tool_action(&payload);
    let action_id = normalize_action_key(&tool_name, &command_or_target);

    let cfg = EngineConfig {
        epsilon_explore: 0.0,
        lock_timeout_ms,
        ..Default::default()
    };
    let Ok(mut engine) = Engine::open(state_dir, cfg) else {
        return "{}".to_string();
    };

    let sess_path = session_file_path(state_dir, &session_id);
    let mut sess = SessionState::load(&sess_path);

    // Build stable context from repo entity + action target + distinct prior tools.
    // Excluding self-repeats keeps the ternary veto fingerprint invariant when the agent retries
    // the exact same failing command!
    let prior_distinct: Vec<&str> = sess
        .recent_actions
        .iter()
        .rev()
        .filter(|a| a.as_str() != action_id)
        .take(3)
        .map(String::as_str)
        .collect();
    let context_text = if prior_distinct.is_empty() {
        format!("repo:{entity_id} tool:{tool_name} target:{command_or_target}")
    } else {
        format!(
            "repo:{entity_id} tool:{tool_name} target:{command_or_target} prev:{}",
            prior_distinct.join(" ")
        )
    };
    let repeat_fail_count = sess
        .recent_failures
        .iter()
        .filter(|f| f.as_str() == action_id)
        .count();

    // Fingerprint for strict 1-time deny per (session_id, step_fingerprint).
    let step_fp = fnv1a_64(format!("{entity_id}|{action_id}|{context_text}").as_bytes());
    let already_denied = sess.denied_fingerprints.contains(&step_fp);

    let candidates = [ActionCandidate {
        action_id: &action_id,
        action_vec: None,
    }];
    let ctx = ContextInput {
        state_vec: None,
        text: Some(&context_text),
        scalars: &[("repeat_fails", repeat_fail_count as f32)],
    };

    let decision = match engine.decide(&entity_id, &ctx, &candidates, Some(0), Some(&session_id)) {
        Ok(d) => d,
        Err(_) => return "{}".to_string(),
    };

    sess.last_trace_id = decision.trace_id;
    sess.last_action = action_id.clone();
    sess.last_context_summary = context_text;
    sess.recent_actions.push(action_id.clone());
    if sess.recent_actions.len() > SESSION_HISTORY_CAP {
        let drop_n = sess.recent_actions.len() - SESSION_HISTORY_CAP;
        sess.recent_actions.drain(0..drop_n);
    }

    let q_hat = decision.candidates.first().map_or(0.0, |c| c.q_hat);
    let is_veto = decision.mode == DecisionMode::Veto;
    let is_thrashing = repeat_fail_count >= 2 || (repeat_fail_count >= 1 && q_hat < -0.45);

    if (is_veto || is_thrashing) && !already_denied {
        sess.denied_fingerprints.push(step_fp);
        if sess.denied_fingerprints.len() > 64 {
            sess.denied_fingerprints.remove(0);
        }
        sess.save(&sess_path);

        let reason = if is_veto {
            format!(
                "basal 1-shot precedent veto: '{action_id}' failed catastrophically in this repository context (v{}). Run the prerequisite step or fix the root cause before retrying (1-time warning).",
                decision.entity_context_version
            )
        } else {
            format!(
                "basal thrashing guard: '{action_id}' has failed {} times in this session (trajectory Q={q_hat:.2}). Change strategy before retrying (1-time warning).",
                repeat_fail_count
            )
        };
        return format_deny_output(detected, &reason);
    }

    sess.save(&sess_path);
    "{}".to_string()
}

/// Runs `basal hook post-tool`. Records Outcome (+1.0 / -1.0) and bumps context_version after
/// successful codegen or migration steps. Always returns `{}`.
pub fn run_post_tool(state_dir: &Path, _format: HookFormat, lock_timeout_ms: u64) -> String {
    let payload = match read_capped_stdin() {
        Some(v) => v,
        None => return "{}".to_string(),
    };
    let session_id = extract_session_id(&payload);
    let cwd = extract_cwd(&payload);
    let entity_id = resolve_repo_entity(&cwd);
    let (tool_name, command_or_target) = extract_tool_action(&payload);
    let action_id = normalize_action_key(&tool_name, &command_or_target);

    let cfg = EngineConfig {
        epsilon_explore: 0.0,
        lock_timeout_ms,
        ..Default::default()
    };
    let Ok(mut engine) = Engine::open(state_dir, cfg) else {
        return "{}".to_string();
    };

    let sess_path = session_file_path(state_dir, &session_id);
    let mut sess = SessionState::load(&sess_path);

    let is_failure = detect_tool_failure(&payload);
    let (reward, catastrophic) = if is_failure {
        (-1.0_f32, true)
    } else {
        (1.0_f32, false)
    };

    if sess.last_trace_id != 0 {
        let _ = engine.outcome(OutcomeInput {
            trace_id: sess.last_trace_id,
            reward,
            terminal: is_failure,
            catastrophic,
            error_sig: if is_failure {
                fnv1a_64(action_id.as_bytes()) as u32
            } else {
                0
            },
            now_unix_s: None,
        });
    }

    if is_failure {
        sess.recent_failures.push(action_id);
        if sess.recent_failures.len() > SESSION_HISTORY_CAP {
            let drop_n = sess.recent_failures.len() - SESSION_HISTORY_CAP;
            sess.recent_failures.drain(0..drop_n);
        }
    } else {
        // Successful execution of a codegen/migration/fix command rehabilitates stale vetoes.
        if is_rehabilitation_command(&command_or_target) {
            let _ = engine.bump_context_version(&entity_id);
            sess.recent_failures.clear();
            sess.denied_fingerprints.clear();
        }
    }

    sess.save(&sess_path);
    "{}".to_string()
}

fn read_capped_stdin() -> Option<JsonValue> {
    let mut buf = Vec::with_capacity(1024);
    let stdin = io::stdin();
    let mut handle = stdin.lock().take((MAX_HOOK_STDIN_BYTES + 1) as u64);
    if handle.read_to_end(&mut buf).is_err() || buf.is_empty() || buf.len() > MAX_HOOK_STDIN_BYTES {
        return None;
    }
    let s = std::str::from_utf8(&buf).ok()?;
    parse_json(s).ok()
}

fn resolve_format(requested: HookFormat, payload: &JsonValue) -> HookFormat {
    if requested != HookFormat::Auto {
        return requested;
    }
    if payload.get("conversationId").is_some()
        || payload.get("conversation_id").is_some()
        || payload.get("toolName").is_some()
    {
        HookFormat::Antigravity
    } else {
        HookFormat::Claude
    }
}

fn extract_session_id(payload: &JsonValue) -> String {
    payload
        .get("session_id")
        .or_else(|| payload.get("conversationId"))
        .or_else(|| payload.get("conversation_id"))
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("default-session")
        .to_string()
}

fn extract_cwd(payload: &JsonValue) -> PathBuf {
    if let Some(s) = payload.get("cwd").and_then(JsonValue::as_str)
        && !s.is_empty()
    {
        return PathBuf::from(s);
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Resolves the nearest `.git` directory/file upward so each repository gets its own entity id.
pub fn resolve_repo_entity(start: &Path) -> String {
    let mut cur = start.to_path_buf();
    loop {
        if cur.join(".git").exists() {
            let name = cur
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("repo");
            let canonical = cur.to_string_lossy();
            let short = fnv1a_64(canonical.as_bytes()) & 0xffff_ffff;
            return format!("repo:{name}:{short:08x}");
        }
        if !cur.pop() {
            break;
        }
    }
    let fallback = start.to_string_lossy();
    let short = fnv1a_64(fallback.as_bytes()) & 0xffff_ffff;
    format!("dir:{short:08x}")
}

fn extract_tool_action(payload: &JsonValue) -> (String, String) {
    let tool = payload
        .get("tool_name")
        .or_else(|| payload.get("toolName"))
        .or_else(|| payload.get("tool"))
        .and_then(JsonValue::as_str)
        .unwrap_or("unknown_tool")
        .to_string();

    let input = payload
        .get("tool_input")
        .or_else(|| payload.get("arguments"))
        .or_else(|| payload.get("input"));

    let target = input
        .and_then(|v| {
            v.get("command")
                .or_else(|| v.get("CommandLine"))
                .or_else(|| v.get("cmd"))
                .or_else(|| v.get("file_path"))
                .or_else(|| v.get("Path"))
                .or_else(|| v.get("path"))
                .and_then(JsonValue::as_str)
        })
        .unwrap_or_default()
        .to_string();

    (tool, target)
}

fn normalize_action_key(tool_name: &str, target: &str) -> String {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return tool_name.to_lowercase();
    }
    // Keep up to the first 3 whitespace tokens (UTF-8 char-safe) for stable action grouping.
    let head: Vec<&str> = trimmed.split_whitespace().take(3).collect();
    let compact = head.join(" ");
    let mut safe = String::with_capacity(compact.len().min(64));
    for ch in compact.chars().take(64) {
        safe.push(ch);
    }
    format!("{}:{}", tool_name.to_lowercase(), safe)
}

fn detect_tool_failure(payload: &JsonValue) -> bool {
    if let Some(code) = payload
        .get("exit_code")
        .or_else(|| payload.get("exitCode"))
        .and_then(JsonValue::as_i64)
    {
        return code != 0;
    }
    if let Some(is_err) = payload
        .get("is_error")
        .or_else(|| payload.get("isError"))
        .and_then(JsonValue::as_bool)
    {
        return is_err;
    }
    if let Some(resp) = payload
        .get("tool_response")
        .or_else(|| payload.get("result"))
        .or_else(|| payload.get("output"))
    {
        if let Some(code) = resp
            .get("exit_code")
            .or_else(|| resp.get("exitCode"))
            .and_then(JsonValue::as_i64)
        {
            return code != 0;
        }
        if let Some(is_err) = resp
            .get("is_error")
            .or_else(|| resp.get("isError"))
            .and_then(JsonValue::as_bool)
        {
            return is_err;
        }
        if let Some(txt) = resp
            .as_str()
            .or_else(|| resp.get("stderr").and_then(JsonValue::as_str))
            .or_else(|| resp.get("stdout").and_then(JsonValue::as_str))
        {
            let lower = txt.to_ascii_lowercase();
            if lower.contains("exit status ")
                || lower.contains("compilation failed")
                || lower.contains("panic:")
                || lower.contains("--- fail:")
                || lower.contains("error[e")
            {
                return true;
            }
        }
    }
    false
}

fn is_rehabilitation_command(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    lower.contains("go generate")
        || lower.contains("protoc")
        || lower.contains("buf generate")
        || lower.contains("sqlc generate")
        || lower.contains("prisma generate")
        || lower.contains("migrate")
        || lower.contains("codegen")
}

fn session_file_path(state_dir: &Path, session_id: &str) -> PathBuf {
    let hash = fnv1a_64(session_id.as_bytes());
    state_dir
        .join("hook_sessions")
        .join(format!("sess_{hash:016x}.json"))
}

fn format_deny_output(format: HookFormat, reason: &str) -> String {
    let mut out = String::with_capacity(reason.len() + 128);
    match format {
        HookFormat::Antigravity => {
            out.push_str(r#"{"decision":"deny","reason":"#);
            write_json_str(reason, &mut out);
            out.push('}');
        }
        HookFormat::Claude | HookFormat::Auto => {
            out.push_str(
                r#"{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":"#,
            );
            write_json_str(reason, &mut out);
            out.push_str("}}");
        }
    }
    out
}
