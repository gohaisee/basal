//! Agent `pre-tool` and `post-tool` hook runner supporting Claude Code and Antigravity JSON schemas.
//!
//! Guarantees:
//! - Immediate zero-lock bypass `{}` for read-only tools and read-only shell commands (`ls`, `find`,
//!   `grep`, `rg`, `git status`, `git diff`, etc.).
//! - Strict fail-open `{}` within `lock_timeout_ms` (default 150 ms) under lock contention.
//! - Zero prompt token tax on normal `Pass` turns (`{}`).
//! - Exactly 1-time deny per `(session_id, step_fingerprint)` so parallel sessions are isolated
//!   and an agent can never enter an infinite denial deadlock.
//! - TDD-compatible auto-rehabilitation: mutating file tools (`Edit`/`Write`/etc.) AND any real
//!   repository file change detected via fast `workspace_fingerprint` (< 2 ms) automatically bump
//!   `context_version` and clear stale vetoes/failures.
//! - Shell command canonicalization strips purely cosmetic flags (`-v`, `--verbose`, `--color=*`,
//!   `--nocapture`, `-count=1`) so blind retries without code edits are caught reliably.
//! - Parallel tool batch safety: tracks up to 32 in-flight tool calls by `call_id`
//!   (`tool_use_id` / `toolCallId` / `call_id` / `id`), falling back to FIFO `action_id` matching
//!   and finally the most recent in-flight entry.

use basal_core::hash::fnv1a_64;
use basal_core::json::{JsonValue, parse_json, write_json_str};
use basal_core::{
    ActionCandidate, ContextInput, DecisionMode, Engine, EngineConfig, OutcomeInput,
};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

const MAX_HOOK_STDIN_BYTES: usize = 512 * 1024;
const SESSION_HISTORY_CAP: usize = 12;
const INFLIGHT_CAP: usize = 32;
const FINGERPRINT_MAX_DEPTH: usize = 4;
const FINGERPRINT_MAX_FILES: usize = 512;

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
    denied_fingerprints: Vec<String>,
    inflight: Vec<InflightTrace>,
    last_context_summary: String,
    workspace_fingerprints: BTreeMap<String, u64>,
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
                    .filter_map(|v| v.as_str().map(ToString::to_string))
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

        let mut workspace_fingerprints = BTreeMap::new();
        if let Some(JsonValue::Object(entries)) = val.get("workspace_fingerprints") {
            for (k, v) in entries {
                if let Some(fp) = v.as_str().and_then(|s| s.parse::<u64>().ok()) {
                    workspace_fingerprints.insert(k.clone(), fp);
                }
            }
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
            workspace_fingerprints,
        }
    }

    fn clear_entity_failures(&mut self, entity_id: &str) {
        let prefix = format!("{entity_id}|");
        self.recent_failures
            .retain(|f| !f.starts_with(&prefix) && f.contains('|'));
        self.denied_fingerprints
            .retain(|d| !d.starts_with(&prefix) && d.contains('|'));
    }

    fn save(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let to_arr = |v: &[String]| -> JsonValue {
            JsonValue::Array(v.iter().map(|s| JsonValue::String(s.clone())).collect())
        };
        let fps = to_arr(&self.denied_fingerprints);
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
        let ws_fps = JsonValue::Object(
            self.workspace_fingerprints
                .iter()
                .map(|(k, v)| (k.clone(), JsonValue::String(v.to_string())))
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
            ("workspace_fingerprints".into(), ws_fps),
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
    let (tool_name, command_or_target) = extract_tool_action(payload);
    // Bypass read-only tools and read-only shell commands immediately WITHOUT touching `basal.lock`.
    if is_read_only_invocation(&tool_name, &command_or_target) {
        return "{}".to_string();
    }

    let detected = resolve_format(format, payload);
    let session_id = extract_session_id(payload);
    let call_id = extract_call_id(payload);
    let cwd = extract_cwd(payload);
    let (repo_root, entity_id) =
        resolve_target_repo_and_entity(&cwd, payload, &tool_name, &command_or_target);
    let canonical_target = canonicalize_target(&tool_name, &command_or_target);
    let action_id = normalize_action_key(&tool_name, &canonical_target);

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

    // Auto-rehabilitate if any file in THIS repository (`entity_id`) changed since the last
    // observation (covers TDD loops without cross-contaminating sibling repos in multi-repo sessions).
    let cur_fp = compute_workspace_fingerprint(&repo_root);
    if cur_fp != 0 {
        let prev_fp = sess
            .workspace_fingerprints
            .get(&entity_id)
            .copied()
            .unwrap_or(0);
        if prev_fp != 0 && prev_fp != cur_fp {
            let _ = engine.bump_context_version(&entity_id);
            sess.clear_entity_failures(&entity_id);
        }
        sess.workspace_fingerprints.insert(entity_id.clone(), cur_fp);
    }

    // Keep context strictly scoped to (repo, tool, canonical target) so concurrent parallel
    // sibling tools never shift the ternary veto fingerprint, while cosmetic flags (`-v`,
    // `--verbose`, `--color=*`, `--nocapture`, `-count=1`) map to the exact same fingerprint.
    let context_text = format!("repo:{entity_id} tool:{tool_name} target:{canonical_target}");
    let scoped_action = format!("{entity_id}|{action_id}");
    let repeat_fail_count = sess
        .recent_failures
        .iter()
        .filter(|f| f.as_str() == scoped_action || f.as_str() == action_id)
        .count();

    // Fingerprint for strict 1-time deny per (session_id, entity_id, step_fingerprint).
    let step_fp = fnv1a_64(format!("{entity_id}|{action_id}|{context_text}").as_bytes());
    let scoped_step_fp = format!("{entity_id}|{step_fp}");
    let already_denied = sess
        .denied_fingerprints
        .iter()
        .any(|d| d == &scoped_step_fp || d == &step_fp.to_string());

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
        sess.denied_fingerprints.push(scoped_step_fp);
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
/// trace and bumps `context_version` after successful code edits, codegen, or migration steps.
/// Always returns `{}`.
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
    let (tool_name, command_or_target) = extract_tool_action(payload);
    // Bypass read-only tools and read-only shell commands immediately WITHOUT touching `basal.lock`.
    if is_read_only_invocation(&tool_name, &command_or_target) {
        return "{}".to_string();
    }

    let session_id = extract_session_id(payload);
    let call_id = extract_call_id(payload);
    let cwd = extract_cwd(payload);
    let (repo_root, entity_id) =
        resolve_target_repo_and_entity(&cwd, payload, &tool_name, &command_or_target);
    let canonical_target = canonicalize_target(&tool_name, &command_or_target);
    let action_id = normalize_action_key(&tool_name, &canonical_target);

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

    let cur_fp = compute_workspace_fingerprint(&repo_root);
    let prev_fp = sess
        .workspace_fingerprints
        .get(&entity_id)
        .copied()
        .unwrap_or(0);
    let workspace_changed = cur_fp != 0 && prev_fp != 0 && cur_fp != prev_fp;

    if is_failure {
        sess.recent_failures
            .push(format!("{entity_id}|{effective_action}"));
        if sess.recent_failures.len() > SESSION_HISTORY_CAP {
            let drop_n = sess.recent_failures.len() - SESSION_HISTORY_CAP;
            sess.recent_failures.drain(0..drop_n);
        }
        if cur_fp != 0 {
            sess.workspace_fingerprints.insert(entity_id.clone(), cur_fp);
        }
    } else if is_mutating_file_tool(&tool_name)
        || is_rehabilitation_command(&command_or_target)
        || workspace_changed
    {
        let _ = engine.bump_context_version(&entity_id);
        sess.clear_entity_failures(&entity_id);
        if cur_fp != 0 {
            sess.workspace_fingerprints.insert(entity_id.clone(), cur_fp);
        }
    } else if cur_fp != 0 && prev_fp == 0 {
        sess.workspace_fingerprints.insert(entity_id.clone(), cur_fp);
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
        || payload.get("toolCall").is_some()
        || payload.get("workspacePaths").is_some()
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
/// (`toolCall.id` / `toolCallId` / `call_id` / `id`) hook schemas.
fn extract_call_id(payload: &JsonValue) -> String {
    payload
        .get("tool_use_id")
        .or_else(|| payload.get("toolCall").and_then(|tc| tc.get("id")))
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

fn is_umbrella_root(p: &Path) -> bool {
    if p == Path::new("/") {
        return true;
    }
    std::env::var("HOME")
        .ok()
        .is_some_and(|h| !h.is_empty() && p == Path::new(&h))
}

fn find_git_root(start: &Path) -> Option<PathBuf> {
    let mut cur = start.to_path_buf();
    loop {
        if cur.join(".git").exists() {
            if !is_umbrella_root(&cur) {
                return Some(cur);
            }
            return None;
        }
        if !cur.pop() {
            return None;
        }
    }
}

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(raw)
}

fn resolve_path_against(cwd: &Path, raw: &str) -> PathBuf {
    let p = expand_tilde(raw.trim().trim_matches('"').trim_matches('\''));
    if p.is_absolute() { p } else { cwd.join(p) }
}

fn strip_shell_quotes(tok: &str) -> &str {
    tok.trim().trim_matches('"').trim_matches('\'')
}

fn path_basename(raw: &str) -> &str {
    let clean = strip_shell_quotes(raw).trim_end_matches('/');
    clean.rsplit('/').next().filter(|s| !s.is_empty()).unwrap_or(clean)
}

fn extract_shell_hint_dir(cwd: &Path, cmd: &str) -> Option<PathBuf> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return None;
    }
    let toks: Vec<&str> = trimmed.split_whitespace().collect();

    // Priority 1: explicit target path flags (`--service <dir>`, `--repo <dir>`, `--dir <dir>`, `--cwd <dir>`).
    // Checked before leading `cd` so `cd ~/GolangProjects && go-verify.sh --service ~/GolangProjects/svc`
    // resolves to `svc` instead of the umbrella workspace root.
    for i in 0..toks.len() {
        let tok = strip_shell_quotes(toks[i]);
        for prefix in ["--service=", "--repo=", "--dir=", "--cwd="] {
            if let Some(val) = tok.strip_prefix(prefix) {
                let clean = strip_shell_quotes(val);
                if !clean.is_empty() {
                    return Some(resolve_path_against(cwd, clean));
                }
            }
        }
        if matches!(tok, "--service" | "--repo" | "--dir" | "--cwd")
            && let Some(&next) = toks.get(i + 1)
        {
            let clean = strip_shell_quotes(next);
            if !clean.is_empty() && !clean.starts_with('-') {
                return Some(resolve_path_against(cwd, clean));
            }
        }
    }

    // Priority 2: `git -C <dir>` or general `-C <dir>` anywhere in the command tokens.
    for i in 0..toks.len() {
        let tok = strip_shell_quotes(toks[i]);
        if tok == "-C"
            && let Some(&dir_tok) = toks.get(i + 1)
        {
            let clean = strip_shell_quotes(dir_tok);
            if !clean.is_empty() && !clean.starts_with('-') {
                return Some(resolve_path_against(cwd, clean));
            }
        }
    }

    // Priority 3: leading `cd <dir>` before `&&` or `;`.
    let first_seg = trimmed
        .split("&&")
        .next()
        .unwrap_or(trimmed)
        .split(';')
        .next()
        .unwrap_or(trimmed)
        .trim();
    if let Some(rest) = first_seg.strip_prefix("cd ") {
        let dir_tok = strip_shell_quotes(rest.split_whitespace().next().unwrap_or(""));
        if !dir_tok.is_empty() && dir_tok != "-" {
            return Some(resolve_path_against(cwd, dir_tok));
        }
    }

    // Priority 4: env-style target path assignments (`REPO=<dir>`, `SVC=<dir>`, `SERVICE_DIR=<dir>`).
    for tok in &toks {
        for prefix in ["REPO=", "SVC=", "SERVICE_DIR="] {
            if let Some(val) = tok.strip_prefix(prefix) {
                let clean = strip_shell_quotes(val);
                if !clean.is_empty() {
                    return Some(resolve_path_against(cwd, clean));
                }
            }
        }
    }

    None
}

fn resolve_target_repo_and_entity(
    cwd: &Path,
    payload: &JsonValue,
    tool_name: &str,
    command_or_target: &str,
) -> (PathBuf, String) {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if is_mutating_file_tool(tool_name) && !command_or_target.trim().is_empty() {
        let full = resolve_path_against(cwd, command_or_target);
        let dir = if full.is_dir() {
            full
        } else {
            full.parent().map_or_else(|| cwd.to_path_buf(), Path::to_path_buf)
        };
        candidates.push(dir);
    } else if is_shell_tool(tool_name)
        && let Some(hint) = extract_shell_hint_dir(cwd, command_or_target)
    {
        candidates.push(hint);
    }

    candidates.push(cwd.to_path_buf());
    if let Some(arr) = payload.get("workspacePaths").and_then(JsonValue::as_array) {
        for item in arr {
            if let Some(s) = item.as_str()
                && !s.is_empty()
            {
                candidates.push(PathBuf::from(s));
            }
        }
    }

    for cand in &candidates {
        if let Some(root) = find_git_root(cand) {
            let name = root
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("repo");
            let canonical = fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
            let short = fnv1a_64(canonical.to_string_lossy().as_bytes()) & 0xffff_ffff;
            return (canonical, format!("repo:{name}:{short:08x}"));
        }
    }

    let fallback_path = candidates.first().cloned().unwrap_or_else(|| cwd.to_path_buf());
    let short = fnv1a_64(fallback_path.to_string_lossy().as_bytes()) & 0xffff_ffff;
    (fallback_path, format!("dir:{short:08x}"))
}

fn extract_tool_action(payload: &JsonValue) -> (String, String) {
    let tool = payload
        .get("tool_name")
        .or_else(|| payload.get("toolName"))
        .or_else(|| payload.get("tool"))
        .or_else(|| payload.get("toolCall").and_then(|tc| tc.get("name")))
        .and_then(JsonValue::as_str)
        .unwrap_or("unknown_tool")
        .to_string();

    let input = payload
        .get("tool_input")
        .or_else(|| payload.get("arguments"))
        .or_else(|| payload.get("input"))
        .or_else(|| {
            payload
                .get("toolCall")
                .and_then(|tc| tc.get("args").or_else(|| tc.get("arguments")))
        });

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

fn is_shell_tool(tool_name: &str) -> bool {
    matches!(
        tool_name.to_ascii_lowercase().as_str(),
        "bash" | "sh" | "zsh" | "shell" | "run_command" | "terminal" | "execute_command"
    )
}

fn is_mutating_file_tool(tool_name: &str) -> bool {
    matches!(
        tool_name.to_ascii_lowercase().as_str(),
        "edit"
            | "write"
            | "multiedit"
            | "replace"
            | "notebookedit"
            | "edit_file"
            | "write_file"
            | "apply_patch"
            | "replace_file_content"
            | "multi_replace_file_content"
    )
}

fn is_read_only_tool(tool_name: &str) -> bool {
    matches!(
        tool_name.to_ascii_lowercase().as_str(),
        "read"
            | "view"
            | "glob"
            | "grep"
            | "ls"
            | "read_file"
            | "grep_search"
            | "find_by_name"
            | "list_dir"
            | "view_file"
            | "view_file_outline"
            | "view_code_item"
    )
}

/// Returns true if the tool invocation is purely read-only and must never be vetoed or recorded
/// as catastrophic (bypasses `basal.lock` completely).
fn is_read_only_invocation(tool_name: &str, command_or_target: &str) -> bool {
    if is_read_only_tool(tool_name) {
        return true;
    }
    if is_shell_tool(tool_name) {
        return is_read_only_shell_command(command_or_target);
    }
    false
}

fn is_read_only_shell_command(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Reject any output redirection, subshell mutation, or chaining with mutating operators.
    if trimmed.contains('>') || trimmed.contains('`') || trimmed.contains("$(") {
        return false;
    }
    // Split chained pipelines/lists conservatively (`|`, `&&`, `||`, `;`).
    let mut segments: Vec<&str> = Vec::new();
    let mut start = 0_usize;
    let bytes = trimmed.as_bytes();
    let mut i = 0_usize;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'|' | b';' if !in_single && !in_double => {
                segments.push(&trimmed[start..i]);
                if bytes[i] == b'|' && i + 1 < bytes.len() && bytes[i + 1] == b'|' {
                    i += 1;
                }
                start = i + 1;
            }
            b'&' if !in_single && !in_double && i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                segments.push(&trimmed[start..i]);
                i += 1;
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    segments.push(&trimmed[start..]);

    let mut saw_any = false;
    for seg in segments {
        let s = seg.trim();
        if s.is_empty() {
            continue;
        }
        saw_any = true;
        let tokens: Vec<&str> = s.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        // Skip leading env assignments (`FOO=bar cmd ...`).
        let mut idx = 0_usize;
        while idx < tokens.len() && tokens[idx].contains('=') && !tokens[idx].starts_with('-') {
            idx += 1;
        }
        if idx >= tokens.len() {
            return false;
        }
        let bin = tokens[idx]
            .rsplit('/')
            .next()
            .unwrap_or(tokens[idx])
            .to_ascii_lowercase();

        // Reject mutating flags on `find` (`-delete`, `-exec`, `-execdir`, `-ok`).
        if bin == "find"
            && tokens[idx + 1..].iter().any(|t| {
                matches!(
                    *t,
                    "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir" | "-fprint" | "-fprintf"
                )
            })
        {
            return false;
        }

        if bin == "git" {
            // Find git subcommand skipping global `-C dir`, `--no-pager`, etc.
            let mut g_idx = idx + 1;
            while g_idx < tokens.len() {
                let t = tokens[g_idx];
                if t == "-C" || t == "-c" || t == "--git-dir" || t == "--work-tree" {
                    g_idx += 2;
                } else if t.starts_with('-') {
                    g_idx += 1;
                } else {
                    break;
                }
            }
            let Some(&sub) = tokens.get(g_idx) else {
                return false;
            };
            let allowed_git = matches!(
                sub,
                "status"
                    | "diff"
                    | "log"
                    | "show"
                    | "branch"
                    | "ls-files"
                    | "rev-parse"
                    | "describe"
            );
            // Reject mutating `git branch -d/-D/-m/-M`.
            if sub == "branch"
                && tokens[g_idx + 1..]
                    .iter()
                    .any(|t| matches!(*t, "-d" | "-D" | "-m" | "-M" | "--delete" | "--move"))
            {
                return false;
            }
            if !allowed_git {
                return false;
            }
            continue;
        }

        let allowed_bin = matches!(
            bin.as_str(),
            "ls" | "find"
                | "grep"
                | "egrep"
                | "fgrep"
                | "rg"
                | "cat"
                | "head"
                | "tail"
                | "wc"
                | "pwd"
                | "which"
                | "echo"
                | "stat"
                | "sort"
                | "uniq"
                | "cut"
                | "tr"
                | "file"
                | "du"
                | "df"
                | "env"
                | "printenv"
                | "whoami"
                | "uname"
                | "date"
        );
        if !allowed_bin {
            return false;
        }
    }
    saw_any
}

/// Strips purely cosmetic output/verbosity flags from shell commands so blind retries like
/// `go test -v ./...` map to the exact same canonical action key as `go test ./...`.
fn canonicalize_target(tool_name: &str, target: &str) -> String {
    let trimmed = target.trim();
    if !is_shell_tool(tool_name) || trimmed.is_empty() {
        return trimmed.to_string();
    }
    let filtered: Vec<&str> = trimmed
        .split_whitespace()
        .filter(|tok| !is_cosmetic_shell_flag(tok))
        .collect();
    filtered.join(" ")
}

fn is_cosmetic_shell_flag(tok: &str) -> bool {
    matches!(tok, "-v" | "--verbose" | "--nocapture" | "-count=1" | "--color")
        || tok.starts_with("--color=")
}

fn normalize_action_key(tool_name: &str, canonical_target: &str) -> String {
    let trimmed = canonical_target.trim();
    if trimmed.is_empty() {
        return tool_name.to_lowercase();
    }
    let compact = if is_shell_tool(tool_name) {
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        // Skip leading `KEY=VAL` env assignments (e.g. `GOWORK=off`, `CGO_ENABLED=1`) so they
        // do not consume the command budget and hide the actual executable or target argument.
        let mut start = 0_usize;
        while start < toks.len() && toks[start].contains('=') && !toks[start].starts_with('-') {
            start += 1;
        }
        let slice = if start < toks.len() {
            &toks[start..]
        } else {
            &toks[..]
        };
        let mut parts: Vec<String> = Vec::with_capacity(4);
        let mut expect_path_val = false;
        for (idx, &raw) in slice.iter().take(4).enumerate() {
            let tok = strip_shell_quotes(raw);
            if idx == 0 {
                parts.push(path_basename(tok).to_string());
                continue;
            }
            if expect_path_val {
                parts.push(path_basename(tok).to_string());
                expect_path_val = false;
                continue;
            }
            let mut handled_eq = false;
            for prefix in ["--service=", "--repo=", "--dir=", "--cwd="] {
                if let Some(val) = tok.strip_prefix(prefix) {
                    parts.push(format!("{prefix}{}", path_basename(val)));
                    handled_eq = true;
                    break;
                }
            }
            if handled_eq {
                continue;
            }
            if matches!(tok, "--service" | "--repo" | "--dir" | "--cwd" | "-C") {
                expect_path_val = true;
            }
            parts.push(tok.to_string());
        }
        parts.join(" ")
    } else {
        let head: Vec<&str> = trimmed.split_whitespace().take(3).collect();
        head.join(" ")
    };

    let mut safe = String::with_capacity(compact.len().min(80));
    for ch in compact.chars().take(80) {
        safe.push(ch);
    }
    format!("{}:{}", tool_name.to_lowercase(), safe)
}

/// Fast (< 2 ms) bounded deterministic workspace fingerprint covering up to 512 files within
/// depth 4 (skipping `.git`, `target`, `node_modules`, `.basal*`) plus `.git/index` and `.git/HEAD`.
fn compute_workspace_fingerprint(repo_root: &Path) -> u64 {
    if !repo_root.exists() || is_umbrella_root(repo_root) || !repo_root.join(".git").exists() {
        return 0;
    }
    let mut file_count = 0_u64;
    let mut total_size = 0_u64;
    let mut max_mtime_ns = 0_u64;
    let mut content_xor = 0_u64;

    let mut stack: Vec<(PathBuf, usize)> = vec![(repo_root.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if file_count as usize >= FINGERPRINT_MAX_FILES {
                break;
            }
            let name_os = entry.file_name();
            let name = name_os.to_string_lossy();
            if name == ".git"
                || name == "target"
                || name == "node_modules"
                || name == "dist"
                || name == "build"
                || name == ".gocache"
                || name == ".review-tree"
                || name == ".cache"
                || name == ".pytest_cache"
                || name == ".ruff_cache"
                || name == ".scalpel"
                || name == ".sense"
                || name.starts_with(".basal")
                || name.starts_with(".sense")
                || name.starts_with(".scalpel")
            {
                continue;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if depth + 1 < FINGERPRINT_MAX_DEPTH {
                    stack.push((entry.path(), depth + 1));
                }
            } else if ft.is_file()
                && let Ok(meta) = entry.metadata()
            {
                file_count += 1;
                let sz = meta.len();
                total_size = total_size.wrapping_add(sz);
                let mt_ns = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos() as u64);
                if mt_ns > max_mtime_ns {
                    max_mtime_ns = mt_ns;
                }
                let h = fnv1a_64(name.as_bytes())
                    ^ sz.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ mt_ns.rotate_left(17);
                content_xor ^= h;
            }
        }
    }

    // Mix `.git/index` and `.git/HEAD` mtimes to catch git staging/branch switches cleanly.
    let mut git_mix = 0_u64;
    for rel in [".git/index", ".git/HEAD"] {
        if let Ok(meta) = fs::metadata(repo_root.join(rel)) {
            let mt_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos() as u64);
            git_mix = git_mix
                .wrapping_mul(0x517c_c1b7_2722_0a95)
                ^ mt_ns
                ^ meta.len();
        }
    }

    let mut raw = [0_u8; 40];
    raw[0..8].copy_from_slice(&file_count.to_le_bytes());
    raw[8..16].copy_from_slice(&total_size.to_le_bytes());
    raw[16..24].copy_from_slice(&max_mtime_ns.to_le_bytes());
    raw[24..32].copy_from_slice(&content_xor.to_le_bytes());
    raw[32..40].copy_from_slice(&git_mix.to_le_bytes());
    fnv1a_64(&raw).max(1)
}

fn detect_tool_failure(payload: &JsonValue) -> bool {
    if let Some(err_val) = payload.get("error") {
        let is_non_empty_err = match err_val {
            JsonValue::Null | JsonValue::Bool(false) => false,
            JsonValue::String(s) => !s.trim().is_empty(),
            _ => true,
        };
        if is_non_empty_err {
            return true;
        }
    }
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
        // Both commands are non-read-only build/test commands so both go through Engine.
        let pre_a = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c1","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
        ))
        .expect("pre_a");
        let pre_b = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c2","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"cargo check"}}}}"#
        ))
        .expect("pre_b");
        let post_a_fail = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c1","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}},"exit_code":1}}"#
        ))
        .expect("post_a");
        let post_b_ok = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c2","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"cargo check"}},"exit_code":0}}"#
        ))
        .expect("post_b");

        assert_eq!(run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_a), "{}");
        assert_eq!(run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_b), "{}");
        assert_eq!(run_post_tool_value(&state, 200, &post_a_fail), "{}");
        assert_eq!(run_post_tool_value(&state, 200, &post_b_ok), "{}");

        // Retrying B must PASS (innocent tool was NOT vetoed!).
        let pre_b_retry = parse_json(&format!(
            r#"{{"session_id":"batch-1","tool_use_id":"c3","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"cargo check"}}}}"#
        ))
        .expect("pre_b_retry");
        assert_eq!(
            run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_b_retry),
            "{}",
            "innocent parallel tool B must pass"
        );

        // Retrying A MUST be denied by 1-shot veto!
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

    #[test]
    fn hook_readonly_bypass_tdd_rehab_and_cosmetic_flag_canonicalization() {
        let root = std::env::temp_dir().join(format!("basal-hook-v110-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let repo = root.join("tdd-repo");
        fs::create_dir_all(repo.join(".git")).expect("git dir");
        fs::write(repo.join("main.go"), "package main\n").expect("write main.go");
        let state = root.join("state");
        let cwd = repo.to_str().expect("cwd");

        // 1. Read-only `find` / `grep` returning exit 1 must NEVER create a veto or lock state.
        let pre_grep = parse_json(&format!(
            r#"{{"session_id":"s1","tool_use_id":"g1","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"grep -rn needle ."}}}}"#
        ))
        .expect("pre_grep");
        let post_grep_fail = parse_json(&format!(
            r#"{{"session_id":"s1","tool_use_id":"g1","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"grep -rn needle ."}},"exit_code":1}}"#
        ))
        .expect("post_grep");
        assert_eq!(run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_grep), "{}");
        assert_eq!(run_post_tool_value(&state, 200, &post_grep_fail), "{}");
        assert_eq!(run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_grep), "{}");
        assert!(
            !state.join("basal.lock").exists(),
            "read-only commands must bypass basal.lock completely"
        );

        // 2. Failing `go test ./...` WITHOUT file changes -> retrying with cosmetic `-v` MUST be denied!
        let pre_test = parse_json(&format!(
            r#"{{"session_id":"s2","tool_use_id":"t1","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
        ))
        .expect("pre_test");
        let post_test_fail = parse_json(&format!(
            r#"{{"session_id":"s2","tool_use_id":"t1","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}},"exit_code":1}}"#
        ))
        .expect("post_test_fail");
        assert_eq!(run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_test), "{}");
        assert_eq!(run_post_tool_value(&state, 200, &post_test_fail), "{}");

        let pre_test_verbose = parse_json(&format!(
            r#"{{"session_id":"s2","tool_use_id":"t2","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test -v -count=1 ./..."}}}}"#
        ))
        .expect("pre_test_v");
        let deny_v = run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_test_verbose);
        assert!(
            deny_v.contains("deny"),
            "cosmetic flags `-v -count=1` must not bypass veto without edits, got: {deny_v}"
        );

        // 3. TDD flow: external file edit changes workspace fingerprint -> next `./verify.sh` or
        // `go test ./...` MUST PASS with 0 false veto!
        fs::write(
            repo.join("main.go"),
            "package main\nfunc main() { println(\"fixed\") }\n",
        )
        .expect("edit main.go");
        let pre_test_after_edit = parse_json(&format!(
            r#"{{"session_id":"s2","tool_use_id":"t3","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
        ))
        .expect("pre_test_after_edit");
        assert_eq!(
            run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_test_after_edit),
            "{}",
            "workspace file edit must auto-rehabilitate veto for TDD green run"
        );

        // 4. TDD flow via Edit post-tool even without mtime jump -> MUST also auto-rehabilitate!
        let post_fail2 = parse_json(&format!(
            r#"{{"session_id":"s2","tool_use_id":"t3","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}},"exit_code":1}}"#
        ))
        .expect("post_fail2");
        assert_eq!(run_post_tool_value(&state, 200, &post_fail2), "{}");
        let post_edit = parse_json(&format!(
            r#"{{"session_id":"s2","tool_use_id":"e1","cwd":"{cwd}","tool_name":"Edit","tool_input":{{"file_path":"main.go"}},"exit_code":0}}"#
        ))
        .expect("post_edit");
        assert_eq!(run_post_tool_value(&state, 200, &post_edit), "{}");
        let pre_test_after_edit_tool = parse_json(&format!(
            r#"{{"session_id":"s2","tool_use_id":"t4","cwd":"{cwd}","tool_name":"Bash","tool_input":{{"command":"go test ./..."}}}}"#
        ))
        .expect("pre_test_after_edit_tool");
        assert_eq!(
            run_pre_tool_value(&state, HookFormat::Claude, 200, &pre_test_after_edit_tool),
            "{}",
            "successful Edit post-tool must auto-rehabilitate veto"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn antigravity_protojson_full_lifecycle_veto_and_rehab() {
        let root = std::env::temp_dir().join(format!("basal-ag-v111-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let repo = root.join("demo-svc");
        fs::create_dir_all(repo.join(".git")).expect("git dir");
        let main_go = repo.join("main.go");
        fs::write(&main_go, "package main\nfunc main() {}\n").expect("write main.go");
        let state = root.join("state");
        let repo_str = repo.to_str().expect("repo");
        let main_str = main_go.to_str().expect("main");

        // 0. Read-only Antigravity `toolCall` must bypass `basal.lock` completely.
        let pre_ro = parse_json(&format!(
            r#"{{"conversationId":"ag-1","cwd":"/tmp","workspacePaths":["/tmp"],"toolCall":{{"id":"ro1","name":"run_command","args":{{"CommandLine":"find {repo_str} -name '*.go'"}}}}}}"#
        ))
        .expect("pre_ro");
        assert_eq!(run_pre_tool_value(&state, HookFormat::Auto, 200, &pre_ro), "{}");
        assert!(
            !state.join("basal.lock").exists(),
            "read-only Antigravity toolCall must not create basal.lock"
        );

        // 1. Failing `cd <repo> && go test ./...` with top-level `"error": "exit status 1"`.
        let cmd = format!("cd {repo_str} && go test ./...");
        let pre1 = parse_json(&format!(
            r#"{{"conversationId":"ag-1","cwd":"/tmp","workspacePaths":["/tmp"],"toolCall":{{"id":"toolu_01","name":"run_command","args":{{"CommandLine":"{cmd}"}}}}}}"#
        ))
        .expect("pre1");
        let post1 = parse_json(&format!(
            r#"{{"conversationId":"ag-1","cwd":"/tmp","workspacePaths":["/tmp"],"stepIdx":5,"error":"exit status 1","toolCall":{{"id":"toolu_01","name":"run_command","args":{{"CommandLine":"{cmd}"}}}}}}"#
        ))
        .expect("post1");
        assert_eq!(run_pre_tool_value(&state, HookFormat::Auto, 200, &pre1), "{}");
        assert_eq!(run_post_tool_value(&state, 200, &post1), "{}");

        // 2. Blind repeat without editing -> strict 1-time Antigravity `{"decision":"deny",...}`.
        let pre2 = parse_json(&format!(
            r#"{{"conversationId":"ag-1","cwd":"/tmp","workspacePaths":["/tmp"],"toolCall":{{"id":"toolu_02","name":"run_command","args":{{"CommandLine":"{cmd}"}}}}}}"#
        ))
        .expect("pre2");
        let deny_out = run_pre_tool_value(&state, HookFormat::Auto, 200, &pre2);
        let deny_val = parse_json(&deny_out).expect("deny json");
        assert_eq!(
            deny_val.get("decision").and_then(JsonValue::as_str),
            Some("deny"),
            "expected Antigravity deny, got: {deny_out}"
        );

        // 3. Retry immediately after 1-time deny -> fail-open `{}` (no deadlock).
        let pre3 = parse_json(&format!(
            r#"{{"conversationId":"ag-1","cwd":"/tmp","workspacePaths":["/tmp"],"toolCall":{{"id":"toolu_03","name":"run_command","args":{{"CommandLine":"{cmd}"}}}}}}"#
        ))
        .expect("pre3");
        assert_eq!(run_pre_tool_value(&state, HookFormat::Auto, 200, &pre3), "{}");

        // 4. Record another failure, then edit via Antigravity `edit_file` (`args.Path`) -> auto-rehab!
        let post3_fail = parse_json(&format!(
            r#"{{"conversationId":"ag-1","cwd":"/tmp","workspacePaths":["/tmp"],"error":"exit status 1","toolCall":{{"id":"toolu_03","name":"run_command","args":{{"CommandLine":"{cmd}"}}}}}}"#
        ))
        .expect("post3_fail");
        assert_eq!(run_post_tool_value(&state, 200, &post3_fail), "{}");

        fs::write(&main_go, "package main\nfunc main() { println(1) }\n").expect("edit main.go");
        let post_edit = parse_json(&format!(
            r#"{{"conversationId":"ag-1","cwd":"/tmp","workspacePaths":["/tmp"],"toolCall":{{"id":"toolu_04","name":"edit_file","args":{{"Path":"{main_str}"}}}}}}"#
        ))
        .expect("post_edit");
        assert_eq!(run_post_tool_value(&state, 200, &post_edit), "{}");

        let pre4 = parse_json(&format!(
            r#"{{"conversationId":"ag-1","cwd":"/tmp","workspacePaths":["/tmp"],"toolCall":{{"id":"toolu_05","name":"run_command","args":{{"CommandLine":"{cmd}"}}}}}}"#
        ))
        .expect("pre4");
        assert_eq!(
            run_pre_tool_value(&state, HookFormat::Auto, 200, &pre4),
            "{}",
            "Antigravity edit_file must auto-rehabilitate veto"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cross_service_go_verify_isolated_from_umbrella_cwd() {
        let root = std::env::temp_dir().join(format!("basal-xsvc-v112-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let umbrella = root.join("umbrella");
        let svc_a = umbrella.join("payments-wt");
        let svc_b = umbrella.join("chat-wt");
        fs::create_dir_all(svc_a.join(".git")).expect("git a");
        fs::create_dir_all(svc_b.join(".git")).expect("git b");
        fs::write(svc_a.join("main.go"), "package main\nfunc main() {}\n").expect("write a");
        fs::write(svc_b.join("main.go"), "package main\nfunc main() {}\n").expect("write b");
        let state = root.join("state");

        let umb_s = umbrella.to_str().expect("umb");
        let a_s = svc_a.to_str().expect("svc_a");
        let b_s = svc_b.to_str().expect("svc_b");

        let cmd_a = format!("GOWORK=off ~/.gemini/config/scripts/go-verify.sh --service {a_s}");
        let cmd_b = format!("GOWORK=off ~/.gemini/config/scripts/go-verify.sh --service {b_s}");

        // 1. Failing go-verify on svc_a from umbrella cwd (no .git in umbrella).
        let pre_a1 = parse_json(&format!(
            r#"{{"conversationId":"ag-xsvc","cwd":"{umb_s}","workspacePaths":["{umb_s}"],"toolCall":{{"id":"c1","name":"run_command","args":{{"CommandLine":"{cmd_a}"}}}}}}"#
        ))
        .expect("pre_a1");
        let post_a1 = parse_json(&format!(
            r#"{{"conversationId":"ag-xsvc","cwd":"{umb_s}","workspacePaths":["{umb_s}"],"error":"exit status 1","toolCall":{{"id":"c1","name":"run_command","args":{{"CommandLine":"{cmd_a}"}}}}}}"#
        ))
        .expect("post_a1");
        assert_eq!(run_pre_tool_value(&state, HookFormat::Auto, 200, &pre_a1), "{}");
        assert_eq!(run_post_tool_value(&state, 200, &post_a1), "{}");

        // 2. Running go-verify on sibling svc_b MUST NOT be vetoed (0 cross-service false deny!).
        let pre_b1 = parse_json(&format!(
            r#"{{"conversationId":"ag-xsvc","cwd":"{umb_s}","workspacePaths":["{umb_s}"],"toolCall":{{"id":"c2","name":"run_command","args":{{"CommandLine":"{cmd_b}"}}}}}}"#
        ))
        .expect("pre_b1");
        assert_eq!(
            run_pre_tool_value(&state, HookFormat::Auto, 200, &pre_b1),
            "{}",
            "failure in svc_a must never veto sibling svc_b"
        );

        // 3. Blind repeat on svc_a without editing svc_a MUST still trigger 1-time deny.
        let pre_a2 = parse_json(&format!(
            r#"{{"conversationId":"ag-xsvc","cwd":"{umb_s}","workspacePaths":["{umb_s}"],"toolCall":{{"id":"c3","name":"run_command","args":{{"CommandLine":"{cmd_a}"}}}}}}"#
        ))
        .expect("pre_a2");
        let deny_a = run_pre_tool_value(&state, HookFormat::Auto, 200, &pre_a2);
        let deny_val = parse_json(&deny_a).expect("deny json");
        assert_eq!(
            deny_val.get("decision").and_then(JsonValue::as_str),
            Some("deny"),
            "blind retry on svc_a must still deny, got: {deny_a}"
        );

        // 4. Verify `--service=<path>` form also extracts distinct repo & action keys.
        let cmd_a_eq = format!("GOWORK=off /opt/scripts/go-verify.sh --service={a_s}");
        let cmd_b_eq = format!("GOWORK=off /opt/scripts/go-verify.sh --service={b_s}");
        assert_ne!(
            normalize_action_key("run_command", &cmd_a_eq),
            normalize_action_key("run_command", &cmd_b_eq)
        );
        assert_eq!(
            extract_shell_hint_dir(&umbrella, &cmd_b_eq),
            Some(svc_b.clone())
        );

        // 5. Editing svc_a auto-rehabilitates svc_a.
        let post_a2 = parse_json(&format!(
            r#"{{"conversationId":"ag-xsvc","cwd":"{umb_s}","workspacePaths":["{umb_s}"],"error":"exit status 1","toolCall":{{"id":"c3","name":"run_command","args":{{"CommandLine":"{cmd_a}"}}}}}}"#
        ))
        .expect("post_a2");
        assert_eq!(run_post_tool_value(&state, 200, &post_a2), "{}");
        fs::write(svc_a.join("main.go"), "package main\nfunc main() { println(42) }\n")
            .expect("edit a");
        let pre_a3 = parse_json(&format!(
            r#"{{"conversationId":"ag-xsvc","cwd":"{umb_s}","workspacePaths":["{umb_s}"],"toolCall":{{"id":"c4","name":"run_command","args":{{"CommandLine":"{cmd_a}"}}}}}}"#
        ))
        .expect("pre_a3");
        assert_eq!(
            run_pre_tool_value(&state, HookFormat::Auto, 200, &pre_a3),
            "{}",
            "editing svc_a must auto-rehabilitate svc_a veto"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
