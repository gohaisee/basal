//! Lightweight std::net HTTP/1.1 JSON server for `basal serve`.

use basal_core::json::{JsonValue, parse_json, write_json_str};
use basal_core::protocol::{
    decide_from_value, decision_to_json, ope_to_json, outcome_from_value, stats_to_json,
};
use basal_core::{BasalError, Engine, Result};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

pub fn run_http_server(bind_addr: &str, engine: Engine) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    let shared = Arc::new(Mutex::new(engine));
    eprintln!("basal HTTP server listening on http://{bind_addr}");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let eng = Arc::clone(&shared);
                thread::spawn(move || {
                    let _ = handle_connection(stream, &eng);
                });
            }
            Err(err) => {
                eprintln!("basal accept error: {err}");
            }
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, engine: &Arc<Mutex<Engine>>) -> Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_response(&mut stream, 400, "Bad Request", r#"{"error":"malformed request line"}"#)?;
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length = 0_usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse::<usize>().unwrap_or(0);
        }
    }

    if content_length > MAX_BODY_BYTES {
        write_response(
            &mut stream,
            413,
            "Payload Too Large",
            r#"{"error":"body exceeds 4 MiB limit"}"#,
        )?;
        return Ok(());
    }

    let mut body = vec![0_u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    let (status, reason, resp_body) = dispatch(method, path, &body, engine);
    write_response(&mut stream, status, reason, &resp_body)
}

fn dispatch(
    method: &str,
    path: &str,
    body: &[u8],
    engine: &Arc<Mutex<Engine>>,
) -> (u16, &'static str, String) {
    match (method, path) {
        ("GET", "/healthz") => (200, "OK", r#"{"status":"ok"}"#.to_string()),
        ("GET", "/v1/ope") => {
            let Ok(guard) = engine.lock() else {
                return (500, "Internal Server Error", err_json("engine mutex poisoned"));
            };
            (200, "OK", ope_to_json(&guard.audit_ope()))
        }
        ("GET", "/v1/stats") => {
            let Ok(guard) = engine.lock() else {
                return (500, "Internal Server Error", err_json("engine mutex poisoned"));
            };
            (200, "OK", stats_to_json(&guard.stats()))
        }
        ("POST", "/v1/decide") => {
            let val = match parse_body_json(body) {
                Ok(v) => v,
                Err(e) => return (400, "Bad Request", err_json(&e.to_string())),
            };
            let Ok(mut guard) = engine.lock() else {
                return (500, "Internal Server Error", err_json("engine mutex poisoned"));
            };
            match decide_from_value(&mut guard, &val) {
                Ok(dec) => (200, "OK", decision_to_json(&dec)),
                Err(e) => (400, "Bad Request", err_json(&e.to_string())),
            }
        }
        ("POST", "/v1/outcome") => {
            let val = match parse_body_json(body) {
                Ok(v) => v,
                Err(e) => return (400, "Bad Request", err_json(&e.to_string())),
            };
            let input = match outcome_from_value(&val) {
                Ok(v) => v,
                Err(e) => return (400, "Bad Request", err_json(&e.to_string())),
            };
            let Ok(mut guard) = engine.lock() else {
                return (500, "Internal Server Error", err_json("engine mutex poisoned"));
            };
            match guard.outcome(input) {
                Ok(applied) => (200, "OK", format!(r#"{{"applied":{applied}}}"#)),
                Err(e) => (400, "Bad Request", err_json(&e.to_string())),
            }
        }
        ("POST", "/v1/bump-version") => {
            let val = match parse_body_json(body) {
                Ok(v) => v,
                Err(e) => return (400, "Bad Request", err_json(&e.to_string())),
            };
            let Some(entity_id) = val.get("entity_id").and_then(JsonValue::as_str) else {
                return (
                    400,
                    "Bad Request",
                    err_json("missing required string field 'entity_id'"),
                );
            };
            let Ok(mut guard) = engine.lock() else {
                return (500, "Internal Server Error", err_json("engine mutex poisoned"));
            };
            match guard.bump_context_version(entity_id) {
                Ok(ver) => (
                    200,
                    "OK",
                    format!(r#"{{"entity_context_version":{ver}}}"#),
                ),
                Err(e) => (400, "Bad Request", err_json(&e.to_string())),
            }
        }
        _ => (404, "Not Found", err_json("route not found")),
    }
}

fn parse_body_json(body: &[u8]) -> Result<JsonValue> {
    let s = std::str::from_utf8(body)
        .map_err(|e| BasalError::Json(format!("request body is not valid UTF-8: {e}")))?;
    parse_json(s)
}

fn err_json(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 16);
    out.push_str(r#"{"error":"#);
    write_json_str(msg, &mut out);
    out.push('}');
    out
}

fn write_response(stream: &mut TcpStream, status: u16, reason: &str, body: &str) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()?;
    Ok(())
}
