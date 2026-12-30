//! Agent `pre-tool` and `post-tool` hook runner supporting Claude Code and Antigravity JSON schemas.
//!
//! Guarantees:
//! - Strict fail-open `{}` within `lock_timeout_ms` (default 150 ms) under lock contention.
//! - Zero prompt token tax on normal `Pass` turns (`{}`).
//! - Exactly 1-time deny per `(session_id, step_fingerprint)` so parallel sessions are isolated
//!   and an agent can never enter an infinite denial deadlock.
//! - Parallel tool batch safety: tracks up to 32 in-flight tool calls by `call_id`
//!   (`tool_use_id` / `toolCallId` / `call_id` / `id`), falling back to FIFO `action_id` matching
//!   and finally the most recent in-flight entry.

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
const INFLIGHT_CAP: usize = 32;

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

/// One in-flight tool invocation waiting for its matching `post-tool` callback.
#[derive(Debug, Clone, Default)]
struct InflightTrace {
    call_id: String,
    action_id: String,
    trace_id: u64,
}

/// Persisted lightweight per-session hook state (isolated per `session_id` / `conversationId`).
#[derive(Debug, Clone, Default)]
struct SessionState {
    recent_actions: Vec<String>,
    recent_failures: Vec<String>,
    denied_fingerprints: Vec<u64>,
    inflight: Vec<InflightTrace>,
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

        let mut inflight: Vec<InflightTrace> = val
            .get("inflight")
            .and_then(JsonValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        let trace_id = item.get("trace_id").and_then(JsonValue::as_u64)?;
                        let call_id = item
                            .get("call_id")
                            .and_then(JsonValue::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let action_id = item
                            .get("action_id")
                            .and_then(JsonValue::as_str)
                            .unwrap_or_default()
                            .to_string();
                        Some(InflightTrace {
                            call_id,
                            action_id,
                            trace_id,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        // Backward compatibility with v1.0.0 session files storing scalar `last_trace_id`.
        if inflight.is_empty()
            && let Some(tid) = val.get("last_trace_id").and_then(JsonValue::as_u64)
            && tid != 0
        {
            let action_id = val
                .get("last_action")
                .and_then(JsonValue::as_str)
                .unwrap_or_default()
                .to_string();
            inflight.push(InflightTrace {
                call_id: String::new(),
                action_id,
                trace_id: tid,
            });
        }

        Self {
            recent_actions: read_strs("recent_actions"),
            recent_failures: read_strs("recent_failures"),
            denied_fingerprints,
            inflight,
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
        let inflight_arr = JsonValue::Array(
            self.inflight
                .iter()
                .map(|it| {
                    JsonValue::Object(vec![
                        ("call_id".into(), JsonValue::String(it.call_id.clone())),
                        ("action_id".into(), JsonValue::String(it.action_id.clone())),
                        ("trace_id".into(), JsonValue::Number(it.trace_id as f64)),
                    ])
                })
                .collect(),
        );
        let obj = JsonValue::Object(vec![
            ("recent_actions".into(), to_arr(&self.recent_actions)),
            ("recent_failures".into(), to_arr(&self.recent_failures)),
            ("denied_fingerprints".into(), fps),
            ("inflight".into(), inflight_arr),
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

    fn push_inflight(&mut self, call_id: String, action_id: String, trace_id: u64) {
        self.inflight.push(InflightTrace {
            call_id,
            action_id,
            trace_id,
        });
        if self.inflight.len() > INFLIGHT_CAP {
            let drop_n = self.inflight.len() - INFLIGHT_CAP;
            self.inflight.drain(0..drop_n);
        }
    }

    /// Pops the matching in-flight trace:
    /// 1. Exact non-empty `call_id` match
    /// 2. Earliest (FIFO) `action_id` match
    /// 3. Last element fallback
    fn take_inflight(&mut self, call_id: &str, action_id: &str) -> Option<InflightTrace> {
        if !call_id.is_empty()
            && let Some(idx) = self.inflight.iter().position(|it| it.call_id == call_id)
        {
            return Some(self.inflight.remove(idx));
        }
        if !action_id.is_empty()
            && let Some(idx) = self
                .inflight
                .iter()
                .position(|it| it.action_id == action_id)
        {
            return Some(self.inflight.remove(idx));
        }
        self.inflight.pop()
    }
}

/// Runs `basal hook pre-tool`. Always prints valid JSON (`{}` on pass or fail-open) and exits 0.
pub fn run_pre_tool(state_dir: &Path, format: HookFormat, lock_timeout_ms: u64) -> String {
    let payload = match read_capped_stdin() {
        Some(v) => v,
        None => return "{}".to_string(),
    };
    run_pre_tool_value(state_dir, format, lock_timeout_ms, &payload)
}

fn run_pre_tool_value(
    state_dir: &Path,
    format: HookFormat,
    lock_timeout_ms: u64,
    payload: &JsonValue,
) -> String {
    let detected = resolve_format(format, payload);
    let session_id = extract_session_id(payload);
    let call_id = extract_call_id(payload);
    let cwd = extract_cwd(payload);
    let entity_id = resolve_repo_entity(&cwd);
    let (tool_name, command_or_target) = extract_tool_action(payload);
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

    // Keep context strictly scoped to (repo, tool, command/target) so concurrent parallel
    // sibling tools in a batch never shift the ternary veto fingerprint of a failing tool.
    let context_text = format!("repo:{entity_id} tool:{tool_name} target:{command_or_target}");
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

    sess.push_inflight(call_id, action_id.clone(), decision.trace_id);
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

/// Runs `basal hook post-tool`. Records Outcome (+1.0 / -1.0) on the exact matched in-flight
/// trace and bumps `context_version` after successful codegen or migration steps. Always returns `{}`.
pub fn run_post_tool(state_dir: &Path, _format: HookFormat, lock_timeout_ms: u64) -> String {
    let payload = match read_capped_stdin() {
        Some(v) => v,
        None => return "{}".to_string(),
    };
    run_post_tool_value(state_dir, lock_timeout_ms, &payload)
}

fn run_post_tool_value(
    state_dir: &Path,
    lock_timeout_ms: u64,
    payload: &JsonValue,
) -> String {
    let session_id = extract_session_id(payload);
    let call_id = extract_call_id(payload);
    let cwd = extract_cwd(payload);
    let entity_id = resolve_repo_entity(&cwd);
    let (tool_name, command_or_target) = extract_tool_action(payload);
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

    let is_failure = detect_tool_failure(payload);
    let (reward, catastrophic) = if is_failure {
        (-1.0_f32, true)
    } else {
        (1.0_f32, false)
    };

    let matched = sess.take_inflight(&call_id, &action_id);
    let effective_action = matched
        .as_ref()
        .filter(|m| !m.action_id.is_empty())
        .map_or(action_id.clone(), |m| m.action_id.clone());

    if let Some(inflight) = matched
        && inflight.trace_id != 0
    {
        let _ = engine.outcome(OutcomeInput {
            trace_id: inflight.trace_id,
            reward,
            terminal: is_failure,
            catastrophic,
            error_sig: if is_failure {
                fnv1a_64(effective_action.as_bytes()) as u32
            } else {
                0
            },
            now_unix_s: None,
        });
    }

    if is_failure {
        sess.recent_failures.push(effective_action);
        if sess.recent_failures.len() > SESSION_HISTORY_CAP {
            let drop_n = sess.recent_failures.len() - SESSION_HISTORY_CAP;
            sess.recent_failures.drain(0..drop_n);
        }
    } else if is_rehabilitation_command(&command_or_target) {
        let _ = engine.bump_context_version(&entity_id);
        sess.recent_failures.clear();
        sess.denied_fingerprints.clear();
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

/// Extracts per-invocation call ID across Claude Code (`tool_use_id`) and Antigravity
/// (`toolCallId` / `call_id` / `id`) hook schemas.
fn extract_call_id(payload: &JsonValue) -> String {
    payload
        .get("tool_use_id")
        .or_else(|| payload.get("toolCallId"))
        .or_else(|| payload.get("call_id"))
        .or_else(|| payload.get("id"))
        .and_then(JsonValue::as_str)
        .unwrap_or_default()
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn parallel_batch_pre_post_matches_exact_call_id() {
        let root = std::env::temp_dir().join(format!("basal-hook-batch-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let repo = root.join("demo-repo");
        fs::create_dir_all(repo.join(".git")).expect("git dir");
        let state = root.join("state");
        let cwd = repo.to_str().expect("cwd");

        // Parallel batch: pre(A, c1) -> pre(B, c2) -> post(A, c1, fail) -> post(B, c2, ok).
        let pre_a = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c1","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
        ))
        .expect("pre_a");
        let pre_b = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c2","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"git status"}}}}"#
        ))
        .expect("pre_b");
        let post_a_fail = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c1","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}},"exit_code":1}}"#
        ))
        .expect("post_a");
        let post_b_ok = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c2","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"git status"}},"exit_code":0}}"#
        ))
        .expect("post_b");

        assert_eq!(run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_a), "{}");
        assert_eq!(run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_b), "{}");
        assert_eq!(run_post_tool_value(&state, 200, &post_a_fail), "{}");
        assert_eq!(run_post_tool_value(&state, 200, &post_b_ok), "{}");

        // Retrying B must PASS (innocent tool was NOT vetoed!).
        let pre_b_retry = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c3","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"git status"}}}}"#
        ))
        .expect("pre_b_retry");
        assert_eq!(
            run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_b_retry),
            "{}",
            "innocent parallel tool B must pass"
        );

        // Retrying A in a fresh session (or same session) MUST be denied by 1-shot veto!
        let pre_a_retry = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c4","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
        ))
        .expect("pre_a_retry");
        let deny_a = run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_a_retry);
        assert!(
            deny_a.contains("deny"),
            "failing tool A must be vetoed, got: {deny_a}"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
