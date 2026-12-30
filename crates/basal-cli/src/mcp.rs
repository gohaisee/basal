//! JSON-RPC 2.0 MCP server over stdio (`basal mcp --state-dir ...`).

use basal_core::Engine;
use basal_core::json::{JsonValue, parse_json};
use basal_core::protocol::{
    decide_from_value, decision_to_json, ope_to_json, outcome_from_value, stats_to_json,
};
use std::io::{self, BufRead, BufReader, Write};

pub fn run_mcp_stdio(mut engine: Engine) -> basal_core::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    while let Some((msg, framed)) = read_mcp_message(&mut reader)? {
        let trimmed = msg.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = match parse_json(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let resp = jsonrpc_error(JsonValue::Null, -32700, &err.to_string());
                write_mcp_message(&mut writer, &resp, framed)?;
                continue;
            }
        };
        let id = val.get("id").cloned();
        let method = val
            .get("method")
            .and_then(JsonValue::as_str)
            .unwrap_or_default();
        let params = val.get("params").cloned().unwrap_or(JsonValue::Null);

        // Notifications have no id and expect no reply.
        if id.is_none() || method.starts_with("notifications/") {
            continue;
        }
        let req_id = id.unwrap_or(JsonValue::Null);

        let reply = match method {
            "initialize" => jsonrpc_ok(
                req_id,
                JsonValue::Object(vec![
                    (
                        "protocolVersion".into(),
                        JsonValue::String("2024-11-05".into()),
                    ),
                    (
                        "capabilities".into(),
                        JsonValue::Object(vec![(
                            "tools".into(),
                            JsonValue::Object(vec![]),
                        )]),
                    ),
                    (
                        "serverInfo".into(),
                        JsonValue::Object(vec![
                            ("name".into(), JsonValue::String("basal".into())),
                            ("version".into(), JsonValue::String(env!("CARGO_PKG_VERSION").into())),
                        ]),
                    ),
                ]),
            ),
            "ping" => jsonrpc_ok(req_id, JsonValue::Object(vec![])),
            "tools/list" => jsonrpc_ok(req_id, tools_list_result()),
            "tools/call" => handle_tool_call(&mut engine, req_id, &params),
            _ => jsonrpc_error(req_id, -32601, &format!("method not found: {method}")),
        };
        write_mcp_message(&mut writer, &reply, framed)?;
    }

    let _ = engine.flush();
    Ok(())
}

fn handle_tool_call(engine: &mut Engine, req_id: JsonValue, params: &JsonValue) -> String {
    let Some(name) = params.get("name").and_then(JsonValue::as_str) else {
        return jsonrpc_error(req_id, -32602, "missing tool 'name'");
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| JsonValue::Object(vec![]));

    let tool_res: Result<String, String> = match name {
        "basal_decide" => decide_from_value(engine, &args)
            .map(|d| decision_to_json(&d))
            .map_err(|e| e.to_string()),
        "basal_outcome" => outcome_from_value(&args)
            .and_then(|inp| engine.outcome(inp))
            .map(|applied| format!(r#"{{"applied":{applied}}}"#))
            .map_err(|e| e.to_string()),
        "basal_bump_version" => {
            if let Some(eid) = args.get("entity_id").and_then(JsonValue::as_str) {
                engine
                    .bump_context_version(eid)
                    .map(|ver| format!(r#"{{"entity_context_version":{ver}}}"#))
                    .map_err(|e| e.to_string())
            } else {
                Err("missing required string field 'entity_id'".into())
            }
        }
        "basal_ope" => {
            let _ = engine.sync_from_disk();
            Ok(ope_to_json(&engine.audit_ope()))
        }
        "basal_stats" => {
            let _ = engine.sync_from_disk();
            Ok(stats_to_json(&engine.stats()))
        }
        _ => Err(format!("unknown tool: {name}")),
    };

    match tool_res {
        Ok(text) => jsonrpc_ok(
            req_id,
            JsonValue::Object(vec![
                (
                    "content".into(),
                    JsonValue::Array(vec![JsonValue::Object(vec![
                        ("type".into(), JsonValue::String("text".into())),
                        ("text".into(), JsonValue::String(text)),
                    ])]),
                ),
                ("isError".into(), JsonValue::Bool(false)),
            ]),
        ),
        Err(err) => jsonrpc_ok(
            req_id,
            JsonValue::Object(vec![
                (
                    "content".into(),
                    JsonValue::Array(vec![JsonValue::Object(vec![
                        ("type".into(), JsonValue::String("text".into())),
                        ("text".into(), JsonValue::String(err)),
                    ])]),
                ),
                ("isError".into(), JsonValue::Bool(true)),
            ]),
        ),
    }
}

fn tools_list_result() -> JsonValue {
    let tool = |name: &str, desc: &str| {
        JsonValue::Object(vec![
            ("name".into(), JsonValue::String(name.into())),
            ("description".into(), JsonValue::String(desc.into())),
            (
                "inputSchema".into(),
                JsonValue::Object(vec![("type".into(), JsonValue::String("object".into()))]),
            ),
        ])
    };
    JsonValue::Object(vec![(
        "tools".into(),
        JsonValue::Array(vec![
            tool(
                "basal_decide",
                "Evaluate candidate actions for an entity and return Pass, Steer, or Veto with trace_id.",
            ),
            tool(
                "basal_outcome",
                "Record delayed or immediate outcome reward for a previously returned trace_id.",
            ),
            tool(
                "basal_bump_version",
                "Bump entity context_version after a fix or codegen to rehabilitate stale 1-shot vetoes.",
            ),
            tool(
                "basal_ope",
                "Return honest SN-Switch-DR Off-Policy Evaluation with ESS and 95% confidence interval.",
            ),
            tool(
                "basal_stats",
                "Return runtime statistics (hot entities, memory footprint, pending traces).",
            ),
        ]),
    )])
}

fn jsonrpc_ok(id: JsonValue, result: JsonValue) -> String {
    JsonValue::Object(vec![
        ("jsonrpc".into(), JsonValue::String("2.0".into())),
        ("id".into(), id),
        ("result".into(), result),
    ])
    .to_json_string()
}

fn jsonrpc_error(id: JsonValue, code: i64, message: &str) -> String {
    JsonValue::Object(vec![
        ("jsonrpc".into(), JsonValue::String("2.0".into())),
        ("id".into(), id),
        (
            "error".into(),
            JsonValue::Object(vec![
                ("code".into(), JsonValue::Number(code as f64)),
                ("message".into(), JsonValue::String(message.into())),
            ]),
        ),
    ])
    .to_json_string()
}

/// Reads either a Content-Length framed MCP message or a newline-delimited JSON line.
/// Safely skips any leading or intermediate empty / whitespace-only lines (`\n`, `\r\n`).
fn read_mcp_message<R: BufRead>(reader: &mut R) -> basal_core::Result<Option<(String, bool)>> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        if !line.trim().is_empty() {
            break;
        }
    }
    let trimmed = line.trim_start();
    if trimmed.starts_with('{') {
        return Ok(Some((line, false)));
    }
    let mut content_len: Option<usize> = None;
    let mut cur = line;
    loop {
        if let Some((k, v)) = cur.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse::<usize>().ok();
        }
        cur.clear();
        let m = reader.read_line(&mut cur)?;
        if m == 0 || cur == "\r\n" || cur == "\n" {
            break;
        }
    }
    let Some(len) = content_len else {
        return Ok(Some((String::new(), false)));
    };
    if len > 4 * 1024 * 1024 {
        return Err(basal_core::BasalError::InvalidInput(
            "MCP frame exceeds 4 MiB limit".into(),
        ));
    }
    let mut buf = vec![0_u8; len];
    reader.read_exact(&mut buf)?;
    let s = String::from_utf8(buf)
        .map_err(|e| basal_core::BasalError::Json(format!("invalid UTF-8 MCP frame: {e}")))?;
    Ok(Some((s, true)))
}

fn write_mcp_message<W: Write>(writer: &mut W, payload: &str, framed: bool) -> basal_core::Result<()> {
    if framed {
        let hdr = format!("Content-Length: {}\r\n\r\n", payload.len());
        writer.write_all(hdr.as_bytes())?;
        writer.write_all(payload.as_bytes())?;
    } else {
        writer.write_all(payload.as_bytes())?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn mcp_skips_leading_and_intermediate_blank_lines() {
        let input = "\n\r\n   \n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n\r\n\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\r\n\n";
        let mut cursor = Cursor::new(input.as_bytes());
        let first = read_mcp_message(&mut cursor)
            .expect("read first")
            .expect("some first");
        assert!(!first.1);
        assert!(first.0.contains("\"id\":1"));

        let second = read_mcp_message(&mut cursor)
            .expect("read second")
            .expect("some second");
        assert!(!second.1);
        assert!(second.0.contains("\"id\":2"));

        assert!(read_mcp_message(&mut cursor).expect("eof").is_none());
    }

    #[test]
    fn mcp_handles_blank_lines_before_content_length_frame() {
        let body = r#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#;
        let framed = format!("\n\r\nContent-Length: {}\r\n\r\n{body}\r\n\n", body.len());
        let mut cursor = Cursor::new(framed.as_bytes());
        let msg = read_mcp_message(&mut cursor)
            .expect("read framed")
            .expect("some framed");
        assert!(msg.1);
        assert_eq!(msg.0, body);
        assert!(read_mcp_message(&mut cursor).expect("eof").is_none());
    }
}
