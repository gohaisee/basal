#![deny(unsafe_code)]

//! `basal` CLI binary: direct commands, local HTTP/1.1 JSON server, MCP stdio server,
//! and Claude Code / Antigravity `pre-tool` & `post-tool` hooks.

mod hooks;
mod mcp;
mod server;

use basal_core::protocol::{
    decide_from_json, decision_to_json, ope_to_json, stats_to_json,
};
use basal_core::{ActionCandidate, ContextInput, Engine, EngineConfig, OutcomeInput};
use std::env;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }
    if matches!(args[0].as_str(), "-V" | "--version" | "version") {
        println!("basal 1.0.1");
        return;
    }

    let res = match args[0].as_str() {
        "decide" => cmd_decide(&args[1..]),
        "outcome" => cmd_outcome(&args[1..]),
        "ope" => cmd_ope(&args[1..]),
        "stats" => cmd_stats(&args[1..]),
        "bump-version" => cmd_bump_version(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "mcp" => cmd_mcp(&args[1..]),
        "hook" => cmd_hook(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'. Run `basal --help`.")),
    };

    if let Err(err) = res {
        eprintln!("basal error: {err}");
        process::exit(1);
    }
}

fn default_state_dir() -> PathBuf {
    if let Ok(p) = env::var("BASAL_STATE_DIR")
        && !p.is_empty()
    {
        return PathBuf::from(p);
    }
    env::temp_dir().join("basal-state")
}

fn get_flag(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{name}=")) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn open_engine(args: &[String]) -> Result<Engine, String> {
    let state_dir = get_flag(args, "--state-dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_state_dir);
    let mut cfg = EngineConfig::default();
    if let Some(eps) = get_flag(args, "--epsilon").and_then(|s| s.parse::<f32>().ok()) {
        cfg.epsilon_explore = eps;
    }
    if let Some(d) = get_flag(args, "--d-model").and_then(|s| s.parse::<usize>().ok()) {
        cfg.d_model = d;
    }
    if let Some(ms) = get_flag(args, "--lock-timeout-ms").and_then(|s| s.parse::<u64>().ok()) {
        cfg.lock_timeout_ms = ms;
    }
    Engine::open(state_dir, cfg).map_err(|e| e.to_string())
}

fn cmd_decide(args: &[String]) -> Result<(), String> {
    let mut engine = open_engine(args)?;
    if has_flag(args, "--stdin") {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| e.to_string())?;
        let dec = decide_from_json(&mut engine, &buf).map_err(|e| e.to_string())?;
        println!("{}", decision_to_json(&dec));
        return Ok(());
    }

    let entity_id = get_flag(args, "--entity").ok_or("missing required --entity <id>")?;
    let cands_raw =
        get_flag(args, "--candidates").ok_or("missing required --candidates <a,b,c>")?;
    let cand_strings: Vec<String> = cands_raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    if cand_strings.is_empty() {
        return Err("--candidates must contain at least one action".into());
    }
    let cands: Vec<ActionCandidate<'_>> = cand_strings
        .iter()
        .map(|s| ActionCandidate {
            action_id: s.as_str(),
            action_vec: None,
        })
        .collect();
    let context_str = get_flag(args, "--context");
    let proposed = get_flag(args, "--proposed").and_then(|s| s.parse::<usize>().ok());
    let episode = get_flag(args, "--episode");

    let ctx = ContextInput {
        state_vec: None,
        text: context_str.as_deref(),
        scalars: &[],
    };
    let dec = engine
        .decide(&entity_id, &ctx, &cands, proposed, episode.as_deref())
        .map_err(|e| e.to_string())?;
    println!("{}", decision_to_json(&dec));
    Ok(())
}

fn cmd_outcome(args: &[String]) -> Result<(), String> {
    let mut engine = open_engine(args)?;
    let trace_id = get_flag(args, "--trace-id")
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or("missing or invalid --trace-id <u64>")?;
    let reward = get_flag(args, "--reward")
        .and_then(|s| s.parse::<f32>().ok())
        .ok_or("missing or invalid --reward <f32>")?;
    let terminal = !has_flag(args, "--non-terminal");
    let catastrophic = has_flag(args, "--catastrophic");

    let applied = engine
        .outcome(OutcomeInput {
            trace_id,
            reward,
            terminal,
            catastrophic,
            error_sig: 0,
            now_unix_s: None,
        })
        .map_err(|e| e.to_string())?;
    println!(r#"{{"applied":{applied}}}"#);
    Ok(())
}

fn cmd_ope(args: &[String]) -> Result<(), String> {
    let engine = open_engine(args)?;
    println!("{}", ope_to_json(&engine.audit_ope()));
    Ok(())
}

fn cmd_stats(args: &[String]) -> Result<(), String> {
    let engine = open_engine(args)?;
    println!("{}", stats_to_json(&engine.stats()));
    Ok(())
}

fn cmd_bump_version(args: &[String]) -> Result<(), String> {
    let mut engine = open_engine(args)?;
    let entity_id = get_flag(args, "--entity").ok_or("missing required --entity <id>")?;
    let ver = engine
        .bump_context_version(&entity_id)
        .map_err(|e| e.to_string())?;
    println!(r#"{{"entity_context_version":{ver}}}"#);
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let bind = get_flag(args, "--http").unwrap_or_else(|| "127.0.0.1:7979".to_string());
    let engine = open_engine(args)?;
    server::run_http_server(&bind, engine).map_err(|e| e.to_string())
}

fn cmd_mcp(args: &[String]) -> Result<(), String> {
    let engine = open_engine(args)?;
    mcp::run_mcp_stdio(engine).map_err(|e| e.to_string())
}

fn cmd_hook(args: &[String]) -> Result<(), String> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err("expected `basal hook pre-tool` or `basal hook post-tool`".into());
    };
    let rest = &args[1..];
    let state_dir = get_flag(rest, "--state-dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_state_dir);
    let format = get_flag(rest, "--format")
        .map(|s| hooks::HookFormat::parse(&s))
        .unwrap_or(hooks::HookFormat::Auto);
    let lock_timeout_ms = get_flag(rest, "--lock-timeout-ms")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(150);

    let out = match sub {
        "pre-tool" => hooks::run_pre_tool(&state_dir, format, lock_timeout_ms),
        "post-tool" => hooks::run_post_tool(&state_dir, format, lock_timeout_ms),
        other => return Err(format!("unknown hook subcommand '{other}'")),
    };
    println!("{out}");
    Ok(())
}

fn print_usage() {
    println!(
        "basal 1.0.1 - Embedded online consequence-learning and action-value critic engine

USAGE:
  basal decide --state-dir <dir> --entity <id> --candidates <a,b> [--context <text>] [--proposed <idx>] [--episode <id>]
  basal decide --state-dir <dir> --stdin
  basal outcome --state-dir <dir> --trace-id <id> --reward <f32> [--non-terminal] [--catastrophic]
  basal bump-version --state-dir <dir> --entity <id>
  basal ope --state-dir <dir>
  basal stats --state-dir <dir>
  basal serve --state-dir <dir> --http 127.0.0.1:7979
  basal mcp --state-dir <dir>
  basal hook pre-tool [--state-dir <dir>] [--format auto|claude|antigravity] [--lock-timeout-ms 150]
  basal hook post-tool [--state-dir <dir>] [--format auto|claude|antigravity] [--lock-timeout-ms 150]"
    );
}
