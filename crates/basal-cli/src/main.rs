#![deny(unsafe_code)]

mod hooks;
mod mcp;
mod server;

use basal_core::protocol::{
    config_from_json, decide_from_json, decision_to_json, ope_to_json, stats_to_json,
};
use basal_core::{Engine, EngineConfig, OutcomeInput};
use hooks::HookFormat;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() {
    let args: Vec<String> = env::args().collect();
    if let Err(err) = run(&args[1..]) {
        eprintln!("basal error: {err}");
        process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("basal {VERSION}");
        return Ok(());
    }

    match args[0].as_str() {
        "decide" => cmd_decide(&args[1..]),
        "outcome" => cmd_outcome(&args[1..]),
        "ope" => cmd_ope(&args[1..]),
        "stats" => cmd_stats(&args[1..]),
        "bump-version" => cmd_bump_version(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "mcp" => cmd_mcp(&args[1..]),
        "hook" => cmd_hook(&args[1..]),
        other => Err(format!(
            "unknown subcommand '{other}'. Run `basal --help` for usage."
        )),
    }
}

fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|a| matches!(a.as_str(), "-h" | "--help"))
}

fn print_usage() {
    println!(
        "basal {VERSION} - Embedded Online Consequence-Learning & Action-Value Critic Engine\n\
\n\
USAGE:\n\
  basal decide       [--state-dir DIR] [--preset P] [--config FILE] [--config-json JSON] [--req JSON | stdin]\n\
  basal outcome      [--state-dir DIR] --trace-id ID --reward R [--terminal true|false] [--catastrophic] [--error-sig N]\n\
  basal ope          [--state-dir DIR]\n\
  basal stats        [--state-dir DIR]\n\
  basal bump-version [--state-dir DIR] --entity ID\n\
  basal serve        [--state-dir DIR | --in-memory] [--http 127.0.0.1:7979] [--preset P] [--config FILE] [--config-json JSON]\n\
  basal mcp          [--state-dir DIR | --in-memory] [--preset P] [--config FILE] [--config-json JSON]\n\
  basal hook         pre-tool  [--state-dir DIR] [--format auto|claude|antigravity] [--lock-timeout-ms 150]\n\
  basal hook         post-tool [--state-dir DIR] [--format auto|claude|antigravity] [--lock-timeout-ms 150]\n\
\n\
COMMON ENGINE FLAGS:\n\
  --preset <balanced|router|guard>   Base configuration preset (default: balanced)\n\
  --config <path.json>               JSON config file applied before CLI overrides\n\
  --config-json <json>               Inline JSON config applied before CLI overrides\n\
  --in-memory                        Run without persistent disk storage (serve/mcp/decide)\n\
  --epsilon <f32>                    Override epsilon_explore\n\
  --d-model <32|64|128>              Override feature dimension\n\
  --lock-timeout-ms <u64>            Override file lock timeout in ms\n\
\n\
Run `basal <subcommand> --help` for detailed subcommand options."
    );
}

fn print_subcommand_help(sub: &str) {
    match sub {
        "decide" => println!(
            "basal decide - Evaluate candidate actions and emit a Pass/Steer/Veto decision\n\
\n\
USAGE:\n\
  basal decide [--state-dir DIR | --in-memory] [--preset balanced|router|guard]\n\
               [--config FILE] [--config-json JSON] [--epsilon F] [--d-model 32|64|128]\n\
               [--req JSON | < stdin]"
        ),
        "outcome" => println!(
            "basal outcome - Record an observed outcome for a previous trace_id\n\
\n\
USAGE:\n\
  basal outcome [--state-dir DIR] --trace-id ID --reward R\n\
                [--terminal true|false] [--catastrophic] [--error-sig N]"
        ),
        "ope" => println!(
            "basal ope - Compute honest SN-Switch-DR Off-Policy Evaluation report\n\
\n\
USAGE:\n\
  basal ope [--state-dir DIR] [--preset balanced|router|guard] [--config FILE]"
        ),
        "stats" => println!(
            "basal stats - Print engine memory, shard, pending trace, and update diagnostics\n\
\n\
USAGE:\n\
  basal stats [--state-dir DIR] [--preset balanced|router|guard] [--config FILE]"
        ),
        "bump-version" => println!(
            "basal bump-version - Increment entity context_version and rehabilitate stale vetoes\n\
\n\
USAGE:\n\
  basal bump-version [--state-dir DIR] --entity ENTITY_ID"
        ),
        "serve" => println!(
            "basal serve - Run local HTTP/1.1 Keep-Alive JSON server (std::net + worker pool)\n\
\n\
USAGE:\n\
  basal serve [--state-dir DIR | --in-memory] [--http 127.0.0.1:7979]\n\
              [--preset balanced|router|guard] [--config FILE] [--config-json JSON]\n\
              [--epsilon F] [--d-model 32|64|128] [--lock-timeout-ms MS]\n\
\n\
ENDPOINTS:\n\
  GET  /healthz\n\
  GET  /v1/ope\n\
  GET  /v1/stats\n\
  POST /v1/decide\n\
  POST /v1/outcome\n\
  POST /v1/bump-version"
        ),
        "mcp" => println!(
            "basal mcp - Run JSON-RPC 2.0 MCP server over stdio (JSONL and Content-Length framed)\n\
\n\
USAGE:\n\
  basal mcp [--state-dir DIR | --in-memory] [--preset balanced|router|guard]\n\
            [--config FILE] [--config-json JSON]\n\
\n\
TOOLS:\n\
  basal_decide, basal_outcome, basal_bump_version, basal_ope, basal_stats"
        ),
        "hook" => println!(
            "basal hook - Agent pre-tool / post-tool hook integration (Claude Code & Antigravity)\n\
\n\
USAGE:\n\
  basal hook pre-tool  [--state-dir DIR] [--format auto|claude|antigravity] [--lock-timeout-ms 150]\n\
  basal hook post-tool [--state-dir DIR] [--format auto|claude|antigravity] [--lock-timeout-ms 150]"
        ),
        "hook pre-tool" => println!(
            "basal hook pre-tool - Evaluate a tool call before execution (1-time deny on veto/thrashing; fail-open)\n\
\n\
USAGE:\n\
  basal hook pre-tool [--state-dir DIR] [--format auto|claude|antigravity] [--lock-timeout-ms 150] < payload.json"
        ),
        "hook post-tool" => println!(
            "basal hook post-tool - Record tool outcome and auto-rehabilitate on code edits/workspace changes\n\
\n\
USAGE:\n\
  basal hook post-tool [--state-dir DIR] [--format auto|claude|antigravity] [--lock-timeout-ms 150] < payload.json"
        ),
        _ => print_usage(),
    }
}

fn find_flag(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        if let Some(val) = args[i].strip_prefix(&format!("{name}=")) {
            return Some(val.to_string());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn default_state_dir(args: &[String]) -> PathBuf {
    if let Some(dir) = find_flag(args, "--state-dir") {
        return PathBuf::from(dir);
    }
    if let Ok(env_dir) = env::var("BASAL_STATE_DIR")
        && !env_dir.is_empty()
    {
        return PathBuf::from(env_dir);
    }
    PathBuf::from(".basal-state")
}

fn build_config(args: &[String]) -> Result<EngineConfig, String> {
    // Layer order: default/preset -> --config file -> --config-json -> explicit CLI flags.
    let mut cfg = if let Some(preset) = find_flag(args, "--preset") {
        EngineConfig::from_preset(&preset).map_err(|e| e.to_string())?
    } else {
        EngineConfig::default()
    };

    if let Some(path) = find_flag(args, "--config") {
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read --config '{path}': {e}"))?;
        cfg = merge_json_over_base(cfg, &raw, find_flag(args, "--preset").is_some())?;
    }
    if let Some(raw) = find_flag(args, "--config-json") {
        cfg = merge_json_over_base(cfg, &raw, find_flag(args, "--preset").is_some())?;
    }

    if let Some(eps) = find_flag(args, "--epsilon") {
        cfg.epsilon_explore = eps
            .parse::<f32>()
            .map_err(|_| format!("invalid --epsilon '{eps}'"))?;
    }
    if let Some(dm) = find_flag(args, "--d-model") {
        cfg.d_model = dm
            .parse::<usize>()
            .map_err(|_| format!("invalid --d-model '{dm}'"))?;
    }
    if let Some(lt) = find_flag(args, "--lock-timeout-ms") {
        cfg.lock_timeout_ms = lt
            .parse::<u64>()
            .map_err(|_| format!("invalid --lock-timeout-ms '{lt}'"))?;
    }
    cfg.validate().map_err(|e| e.to_string())?;
    Ok(cfg)
}

fn merge_json_over_base(
    base: EngineConfig,
    json_str: &str,
    cli_preset_given: bool,
) -> Result<EngineConfig, String> {
    let trimmed = json_str.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(base);
    }
    // If the JSON specifies its own "preset", `config_from_json` applies that preset cleanly.
    // Otherwise, if CLI `--preset` was given, inject it into the JSON base if not overridden.
    let val = basal_core::json::parse_json(trimmed).map_err(|e| e.to_string())?;
    if val.get("preset").is_some() || !cli_preset_given {
        return config_from_json(trimmed).map_err(|e| e.to_string());
    }
    // Apply each override from JSON on top of CLI preset by validating via `config_from_json`
    // after injecting the preset name (or direct merge on known fields).
    let parsed = config_from_json(trimmed).map_err(|e| e.to_string())?;
    // Overlay only keys explicitly present in `val` onto `base` so CLI `--preset` stays intact.
    let mut out = base;
    if let Some(entries) = val.as_object() {
        for (k, _) in entries {
            match k.as_str() {
                "d_model" => out.d_model = parsed.d_model,
                "rank_r" => out.rank_r = parsed.rank_r,
                "beta" => out.beta = parsed.beta,
                "beta_drift" => out.beta_drift = parsed.beta_drift,
                "lambda_prior_entity" => out.lambda_prior_entity = parsed.lambda_prior_entity,
                "lambda_prior_global" => out.lambda_prior_global = parsed.lambda_prior_global,
                "lambda_min" => out.lambda_min = parsed.lambda_min,
                "tau_het_sq" => out.tau_het_sq = parsed.tau_het_sq,
                "eta_entity" => out.eta_entity = parsed.eta_entity,
                "eta_global" => out.eta_global = parsed.eta_global,
                "shrink_mu" => out.shrink_mu = parsed.shrink_mu,
                "max_delta_norm" => out.max_delta_norm = parsed.max_delta_norm,
                "max_global_norm" => out.max_global_norm = parsed.max_global_norm,
                "reward_min" => out.reward_min = parsed.reward_min,
                "reward_max" => out.reward_max = parsed.reward_max,
                "delta_max" => out.delta_max = parsed.delta_max,
                "gamma" => out.gamma = parsed.gamma,
                "td_lambda" => out.td_lambda = parsed.td_lambda,
                "z_alpha" => out.z_alpha = parsed.z_alpha,
                "alpha_lcb" => out.alpha_lcb = parsed.alpha_lcb,
                "alpha_ucb" => out.alpha_ucb = parsed.alpha_ucb,
                "min_advantage_margin" => out.min_advantage_margin = parsed.min_advantage_margin,
                "epsilon_explore" => out.epsilon_explore = parsed.epsilon_explore,
                "catastrophic_threshold" => {
                    out.catastrophic_threshold = parsed.catastrophic_threshold
                }
                "veto_similarity_threshold" => {
                    out.veto_similarity_threshold = parsed.veto_similarity_threshold
                }
                "veto_ttl_secs" => out.veto_ttl_secs = parsed.veto_ttl_secs,
                "pending_trace_ttl_secs" => {
                    out.pending_trace_ttl_secs = parsed.pending_trace_ttl_secs
                }
                "max_hot_entities" => out.max_hot_entities = parsed.max_hot_entities,
                "max_pending_traces" => out.max_pending_traces = parsed.max_pending_traces,
                "global_timescale" => out.global_timescale = parsed.global_timescale,
                "max_ope_samples" => out.max_ope_samples = parsed.max_ope_samples,
                "min_ope_samples" => out.min_ope_samples = parsed.min_ope_samples,
                "min_ope_ess" => out.min_ope_ess = parsed.min_ope_ess,
                "lock_timeout_ms" => out.lock_timeout_ms = parsed.lock_timeout_ms,
                "wal_checkpoint_interval" => {
                    out.wal_checkpoint_interval = parsed.wal_checkpoint_interval
                }
                "wal_sync_every" => out.wal_sync_every = parsed.wal_sync_every,
                "disable_hierarchy" => out.disable_hierarchy = parsed.disable_hierarchy,
                "disable_cross_features" => {
                    out.disable_cross_features = parsed.disable_cross_features
                }
                _ => {}
            }
        }
    }
    out.validate().map_err(|e| e.to_string())?;
    Ok(out)
}

fn open_engine(args: &[String]) -> Result<Engine, String> {
    let cfg = build_config(args)?;
    if has_flag(args, "--in-memory") {
        Engine::in_memory(cfg).map_err(|e| e.to_string())
    } else {
        let dir = default_state_dir(args);
        Engine::open(&dir, cfg).map_err(|e| e.to_string())
    }
}

fn cmd_decide(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        print_subcommand_help("decide");
        return Ok(());
    }
    let req_json = if let Some(raw) = find_flag(args, "--req") {
        raw
    } else {
        let mut s = String::new();
        io::stdin()
            .read_to_string(&mut s)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        s
    };
    let mut engine = open_engine(args)?;
    let dec = decide_from_json(&mut engine, &req_json).map_err(|e| e.to_string())?;
    println!("{}", decision_to_json(&dec));
    Ok(())
}

fn cmd_outcome(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        print_subcommand_help("outcome");
        return Ok(());
    }
    let trace_id = find_flag(args, "--trace-id")
        .ok_or_else(|| "missing --trace-id".to_string())?
        .parse::<u64>()
        .map_err(|_| "invalid --trace-id".to_string())?;
    let reward = find_flag(args, "--reward")
        .ok_or_else(|| "missing --reward".to_string())?
        .parse::<f32>()
        .map_err(|_| "invalid --reward".to_string())?;
    let terminal = find_flag(args, "--terminal")
        .map(|s| s != "false" && s != "0")
        .unwrap_or(true);
    let catastrophic = has_flag(args, "--catastrophic");
    let error_sig = find_flag(args, "--error-sig")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);

    let mut engine = open_engine(args)?;
    let applied = engine
        .outcome(OutcomeInput {
            trace_id,
            reward,
            terminal,
            catastrophic,
            error_sig,
            now_unix_s: None,
        })
        .map_err(|e| e.to_string())?;
    println!(r#"{{"applied":{applied}}}"#);
    Ok(())
}

fn cmd_ope(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        print_subcommand_help("ope");
        return Ok(());
    }
    let engine = open_engine(args)?;
    println!("{}", ope_to_json(&engine.audit_ope()));
    Ok(())
}

fn cmd_stats(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        print_subcommand_help("stats");
        return Ok(());
    }
    let engine = open_engine(args)?;
    println!("{}", stats_to_json(&engine.stats()));
    Ok(())
}

fn cmd_bump_version(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        print_subcommand_help("bump-version");
        return Ok(());
    }
    let entity = find_flag(args, "--entity").ok_or_else(|| "missing --entity".to_string())?;
    let mut engine = open_engine(args)?;
    let ver = engine
        .bump_context_version(&entity)
        .map_err(|e| e.to_string())?;
    println!(r#"{{"entity_context_version":{ver}}}"#);
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        print_subcommand_help("serve");
        return Ok(());
    }
    let addr = find_flag(args, "--http").unwrap_or_else(|| "127.0.0.1:7979".to_string());
    let engine = open_engine(args)?;
    server::run_http_server(&addr, engine)
}

fn cmd_mcp(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        print_subcommand_help("mcp");
        return Ok(());
    }
    let engine = open_engine(args)?;
    mcp::run_mcp_stdio(engine).map_err(|e| e.to_string())
}

fn cmd_hook(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        print_subcommand_help("hook");
        return Ok(());
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    if has_help_flag(rest) {
        match sub {
            "pre-tool" => print_subcommand_help("hook pre-tool"),
            "post-tool" => print_subcommand_help("hook post-tool"),
            _ => print_subcommand_help("hook"),
        }
        return Ok(());
    }
    let state_dir = default_state_dir(rest);
    let format = find_flag(rest, "--format")
        .map(|s| HookFormat::parse(&s))
        .unwrap_or(HookFormat::Auto);
    let lock_timeout_ms = find_flag(rest, "--lock-timeout-ms")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(150);

    let out = match sub {
        "pre-tool" => hooks::run_pre_tool(&state_dir, format, lock_timeout_ms),
        "post-tool" => hooks::run_post_tool(&state_dir, format, lock_timeout_ms),
        other => {
            return Err(format!(
                "unknown hook '{other}' (expected pre-tool or post-tool)"
            ));
        }
    };
    println!("{out}");
    Ok(())
}
