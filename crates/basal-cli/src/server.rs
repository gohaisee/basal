//! Ultra-fast zero-dependency local HTTP/1.1 Keep-Alive JSON server (`std::net` + bounded worker pool).
//!
//! Endpoints:
//! - `GET  /healthz`
//! - `GET  /v1/ope`
//! - `GET  /v1/stats`
//! - `POST /v1/decide`
//! - `POST /v1/outcome`
//! - `POST /v1/bump-version`

use basal_core::Engine;
use basal_core::json::{JsonValue, parse_json, write_json_str};
use basal_core::protocol::{
    decide_from_value, decision_to_json, ope_to_json, outcome_from_value, stats_to_json,
};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

const MAX_BODY_BYTES: usize = 256 * 1024;
const MAX_HEADER_LINES: usize = 64;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_KEEPALIVE_REQUESTS: usize = 10_000;
const IDLE_READ_TIMEOUT_SECS: u64 = 15;
const WRITE_TIMEOUT_SECS: u64 = 10;
const MAX_QUEUED_CONNS: usize = 512;

struct ConnQueue {
    queue: Mutex<VecDeque<TcpStream>>,
    cvar: Condvar,
}

impl ConnQueue {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::with_capacity(64)),
            cvar: Condvar::new(),
        }
    }

    fn try_push(&self, stream: TcpStream) -> Result<(), TcpStream> {
        let Ok(mut guard) = self.queue.lock() else {
            return Err(stream);
        };
        if guard.len() >= MAX_QUEUED_CONNS {
            return Err(stream);
        }
        guard.push_back(stream);
        self.cvar.notify_one();
        Ok(())
    }

    fn pop(&self) -> Option<TcpStream> {
        let mut guard = self.queue.lock().ok()?;
        loop {
            if let Some(s) = guard.pop_front() {
                return Some(s);
            }
            guard = self.cvar.wait(guard).ok()?;
        }
    }
}

/// Runs the blocking HTTP/1.1 Keep-Alive server on `addr` (e.g. `127.0.0.1:7979`) using a
/// fixed bounded worker thread pool to avoid unbounded thread spawning and `TIME_WAIT` exhaustion.
pub fn run_http_server(addr: &str, engine: Engine) -> Result<(), String> {
    let listener =
        TcpListener::bind(addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    let shared = Arc::new(Mutex::new(engine));
    let conn_queue = Arc::new(ConnQueue::new());

    let num_workers = thread::available_parallelism()
        .map(|n| n.get().saturating_mul(2).clamp(8, 32))
        .unwrap_or(16);

    for _ in 0..num_workers {
        let q = Arc::clone(&conn_queue);
        let eng = Arc::clone(&shared);
        thread::spawn(move || {
            while let Some(stream) = q.pop() {
                handle_connection(stream, &eng);
            }
        });
    }

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        if let Err(mut rejected) = conn_queue.try_push(stream) {
            let _ = write_response(
                &mut rejected,
                503,
                "Service Unavailable",
                r#"{"error":"server connection queue full"}"#,
                false,
            );
        }
    }
    Ok(())
}

fn read_capped_line<R: BufRead>(reader: &mut R, buf: &mut String) -> Result<usize, ReadLineErr> {
    buf.clear();
    let mut total = 0_usize;
    loop {
        let available = match reader.fill_buf() {
            Ok(b) => b,
            Err(_) => return Err(ReadLineErr::Io),
        };
        if available.is_empty() {
            return Ok(total);
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let chunk_len = pos + 1;
            if total + chunk_len > MAX_HEADER_LINE_BYTES {
                return Err(ReadLineErr::TooLong);
            }
            let chunk = &available[..chunk_len];
            let s = std::str::from_utf8(chunk).map_err(|_| ReadLineErr::InvalidUtf8)?;
            buf.push_str(s);
            reader.consume(chunk_len);
            total += chunk_len;
            return Ok(total);
        }
        let chunk_len = available.len();
        if total + chunk_len > MAX_HEADER_LINE_BYTES {
            return Err(ReadLineErr::TooLong);
        }
        let s = std::str::from_utf8(available).map_err(|_| ReadLineErr::InvalidUtf8)?;
        buf.push_str(s);
        reader.consume(chunk_len);
        total += chunk_len;
    }
}

enum ReadLineErr {
    Io,
    TooLong,
    InvalidUtf8,
}

fn handle_connection(stream: TcpStream, engine: &Arc<Mutex<Engine>>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(IDLE_READ_TIMEOUT_SECS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(WRITE_TIMEOUT_SECS)));

    let mut reader = BufReader::with_capacity(8192, stream);
    let mut line = String::with_capacity(256);

    for req_num in 0..MAX_KEEPALIVE_REQUESTS {
        let n = match read_capped_line(&mut reader, &mut line) {
            Ok(0) => return, // Clean EOF from peer.
            Ok(n) => n,
            Err(ReadLineErr::TooLong) => {
                let _ = write_response(
                    reader.get_mut(),
                    431,
                    "Request Header Fields Too Large",
                    r#"{"error":"request line exceeds 8 KiB limit"}"#,
                    false,
                );
                return;
            }
            Err(ReadLineErr::InvalidUtf8) => {
                let _ = write_response(
                    reader.get_mut(),
                    400,
                    "Bad Request",
                    r#"{"error":"invalid UTF-8 in request line"}"#,
                    false,
                );
                return;
            }
            Err(ReadLineErr::Io) => return, // Idle timeout or reset.
        };
        if n == 0 {
            return;
        }

        let trimmed_req = line.trim();
        if trimmed_req.is_empty() {
            continue;
        }
        let mut parts = trimmed_req.split_whitespace();
        let method = parts.next().unwrap_or_default().to_string();
        let full_path = parts.next().unwrap_or_default();
        let path = full_path.split('?').next().unwrap_or_default().to_string();
        let version = parts.next().unwrap_or("HTTP/1.1");
        let is_http10 = version.eq_ignore_ascii_case("HTTP/1.0");

        let mut content_length = 0_usize;
        let mut conn_close = is_http10;
        let mut conn_keepalive = false;
        let mut header_count = 0_usize;

        loop {
            header_count += 1;
            if header_count > MAX_HEADER_LINES {
                let _ = write_response(
                    reader.get_mut(),
                    431,
                    "Request Header Fields Too Large",
                    r#"{"error":"too many request headers"}"#,
                    false,
                );
                return;
            }
            match read_capped_line(&mut reader, &mut line) {
                Ok(0) => return,
                Ok(_) => {}
                Err(ReadLineErr::TooLong) => {
                    let _ = write_response(
                        reader.get_mut(),
                        431,
                        "Request Header Fields Too Large",
                        r#"{"error":"header line exceeds 8 KiB limit"}"#,
                        false,
                    );
                    return;
                }
                Err(ReadLineErr::InvalidUtf8) => {
                    let _ = write_response(
                        reader.get_mut(),
                        400,
                        "Bad Request",
                        r#"{"error":"invalid UTF-8 in header"}"#,
                        false,
                    );
                    return;
                }
                Err(ReadLineErr::Io) => return,
            }
            let h = line.trim_end_matches(['\r', '\n']);
            if h.is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                if key.eq_ignore_ascii_case("content-length") {
                    match val.parse::<usize>() {
                        Ok(cl) => content_length = cl,
                        Err(_) => {
                            let _ = write_response(
                                reader.get_mut(),
                                400,
                                "Bad Request",
                                r#"{"error":"invalid Content-Length header"}"#,
                                false,
                            );
                            return;
                        }
                    }
                } else if key.eq_ignore_ascii_case("connection") {
                    for tok in val.split(',') {
                        let t = tok.trim();
                        if t.eq_ignore_ascii_case("close") {
                            conn_close = true;
                        } else if t.eq_ignore_ascii_case("keep-alive") {
                            conn_keepalive = true;
                            conn_close = false;
                        }
                    }
                }
            }
        }

        if content_length > MAX_BODY_BYTES {
            let _ = write_response(
                reader.get_mut(),
                413,
                "Payload Too Large",
                r#"{"error":"body exceeds 256 KiB limit"}"#,
                false,
            );
            return;
        }

        let mut body = vec![0_u8; content_length];
        if content_length > 0 && reader.read_exact(&mut body).is_err() {
            return;
        }

        let keep_alive = (!conn_close || conn_keepalive) && (req_num + 1 < MAX_KEEPALIVE_REQUESTS);

        let (status, reason, resp_body) = dispatch(&method, &path, &body, engine);
        if write_response(reader.get_mut(), status, reason, &resp_body, keep_alive).is_err() {
            return;
        }
        if !keep_alive {
            return;
        }
    }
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
            let Ok(mut guard) = engine.lock() else {
                return (500, "Internal Server Error", json_err("engine lock poisoned"));
            };
            let _ = guard.sync_from_disk();
            (200, "OK", ope_to_json(&guard.audit_ope()))
        }
        ("GET", "/v1/stats") => {
            let Ok(mut guard) = engine.lock() else {
                return (500, "Internal Server Error", json_err("engine lock poisoned"));
            };
            let _ = guard.sync_from_disk();
            (200, "OK", stats_to_json(&guard.stats()))
        }
        ("POST", "/v1/decide") => {
            let Ok(text) = std::str::from_utf8(body) else {
                return (400, "Bad Request", json_err("invalid UTF-8 body"));
            };
            let val = match parse_json(text) {
                Ok(v) => v,
                Err(e) => return (400, "Bad Request", json_err(&e.to_string())),
            };
            let Ok(mut guard) = engine.lock() else {
                return (500, "Internal Server Error", json_err("engine lock poisoned"));
            };
            match decide_from_value(&mut guard, &val) {
                Ok(dec) => (200, "OK", decision_to_json(&dec)),
                Err(e) => (400, "Bad Request", json_err(&e.to_string())),
            }
        }
        ("POST", "/v1/outcome") => {
            let Ok(text) = std::str::from_utf8(body) else {
                return (400, "Bad Request", json_err("invalid UTF-8 body"));
            };
            let val = match parse_json(text) {
                Ok(v) => v,
                Err(e) => return (400, "Bad Request", json_err(&e.to_string())),
            };
            let input = match outcome_from_value(&val) {
                Ok(i) => i,
                Err(e) => return (400, "Bad Request", json_err(&e.to_string())),
            };
            let Ok(mut guard) = engine.lock() else {
                return (500, "Internal Server Error", json_err("engine lock poisoned"));
            };
            match guard.outcome(input) {
                Ok(applied) => (200, "OK", format!(r#"{{"applied":{applied}}}"#)),
                Err(e) => (400, "Bad Request", json_err(&e.to_string())),
            }
        }
        ("POST", "/v1/bump-version") => {
            let Ok(text) = std::str::from_utf8(body) else {
                return (400, "Bad Request", json_err("invalid UTF-8 body"));
            };
            let val = match parse_json(text) {
                Ok(v) => v,
                Err(e) => return (400, "Bad Request", json_err(&e.to_string())),
            };
            let Some(entity_id) = val.get("entity_id").and_then(JsonValue::as_str) else {
                return (400, "Bad Request", json_err("missing string field 'entity_id'"));
            };
            let Ok(mut guard) = engine.lock() else {
                return (500, "Internal Server Error", json_err("engine lock poisoned"));
            };
            match guard.bump_context_version(entity_id) {
                Ok(ver) => (
                    200,
                    "OK",
                    format!(r#"{{"entity_context_version":{ver}}}"#),
                ),
                Err(e) => (400, "Bad Request", json_err(&e.to_string())),
            }
        }
        _ => (404, "Not Found", json_err("unknown endpoint")),
    }
}

fn json_err(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 16);
    out.push_str(r#"{"error":"#);
    write_json_str(msg, &mut out);
    out.push('}');
    out
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    let conn_hdr = if keep_alive {
        "Connection: keep-alive\r\nKeep-Alive: timeout=15, max=10000\r\n"
    } else {
        "Connection: close\r\n"
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{conn_hdr}\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}
