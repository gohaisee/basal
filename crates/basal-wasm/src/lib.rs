//! Zero-import `wasm32-unknown-unknown` bridge for `basal-core`.
//!
//! All communication crosses linear memory via `(ptr, len)` buffers with zero external JS imports.

use basal_core::json::write_json_str;
use basal_core::protocol::{
    config_from_json, decide_from_json, decision_to_json, ope_to_json, stats_to_json,
};
use basal_core::{Engine, OutcomeInput};
use std::alloc::{Layout, alloc, dealloc};
use std::sync::{Mutex, OnceLock};

static ENGINES: OnceLock<Mutex<Vec<Option<Engine>>>> = OnceLock::new();

fn engines() -> &'static Mutex<Vec<Option<Engine>>> {
    ENGINES.get_or_init(|| Mutex::new(Vec::new()))
}

/// Allocates `len` bytes in WASM linear memory (aligned to 1 byte).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    match Layout::from_size_align(len, 1) {
        Ok(layout) => {
            // SAFETY: `len > 0` and alignment is 1.
            unsafe { alloc(layout) }
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// Frees a buffer previously allocated by `wasm_alloc` or returned by `wasm_*_json`.
///
/// # Safety
/// `ptr` and `len` must match a live allocation produced by `wasm_alloc` in this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 1) {
        // SAFETY: `ptr` and `len` match the allocation made by `wasm_alloc`.
        unsafe { dealloc(ptr, layout) };
    }
}

fn read_utf8(ptr: *const u8, len: usize) -> Result<String, String> {
    if len == 0 || ptr.is_null() {
        return Ok(String::new());
    }
    // SAFETY: caller provides a valid slice inside WASM linear memory.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes)
        .map(ToString::to_string)
        .map_err(|e| format!("invalid UTF-8: {e}"))
}

/// Packs `(ptr, len)` into a single `u64`: upper 32 bits = pointer, lower 32 bits = length.
fn pack_string(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len == 0 {
        return 0;
    }
    let ptr = wasm_alloc(len);
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: `ptr` was just allocated with `len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, len);
    }
    ((ptr as u64) << 32) | (len as u64)
}

fn pack_err(msg: &str) -> u64 {
    let mut out = String::with_capacity(msg.len() + 16);
    out.push_str("{\"error\":");
    write_json_str(msg, &mut out);
    out.push('}');
    pack_string(&out)
}

/// Creates a new in-memory `Engine` from optional JSON config; returns handle `>= 1` or `0` on error.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_engine_new(cfg_ptr: *const u8, cfg_len: usize) -> u32 {
    let Ok(cfg_str) = read_utf8(cfg_ptr, cfg_len) else {
        return 0;
    };
    let Ok(cfg) = config_from_json(&cfg_str) else {
        return 0;
    };
    let Ok(engine) = Engine::in_memory(cfg) else {
        return 0;
    };
    let Ok(mut table) = engines().lock() else {
        return 0;
    };
    for (idx, slot) in table.iter_mut().enumerate() {
        if slot.is_none() {
            *slot = Some(engine);
            return (idx + 1) as u32;
        }
    }
    table.push(Some(engine));
    table.len() as u32
}

/// Destroys an engine handle.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_engine_free(handle: u32) {
    if handle == 0 {
        return;
    }
    if let Ok(mut table) = engines().lock()
        && let Some(slot) = table.get_mut((handle - 1) as usize)
    {
        *slot = None;
    }
}

/// Sets the engine's synthetic unix timestamp in seconds (split into lo/hi 32-bit halves).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_clock(handle: u32, unix_s_lo: u32, unix_s_hi: u32) -> i32 {
    if handle == 0 {
        return -1;
    }
    let ts = u64::from(unix_s_lo) | (u64::from(unix_s_hi) << 32);
    let Ok(mut table) = engines().lock() else {
        return -1;
    };
    let Some(Some(engine)) = table.get_mut((handle - 1) as usize) else {
        return -1;
    };
    engine.set_clock_unix_s(Some(ts));
    0
}

/// Runs `Engine::decide` from a JSON request and returns packed `(ptr << 32) | len` JSON response.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_decide_json(handle: u32, req_ptr: *const u8, req_len: usize) -> u64 {
    if handle == 0 {
        return pack_err("invalid engine handle");
    }
    let req = match read_utf8(req_ptr, req_len) {
        Ok(s) => s,
        Err(e) => return pack_err(&e),
    };
    let Ok(mut table) = engines().lock() else {
        return pack_err("engine table lock poisoned");
    };
    let Some(Some(engine)) = table.get_mut((handle - 1) as usize) else {
        return pack_err("engine handle not found");
    };
    match decide_from_json(engine, &req) {
        Ok(dec) => pack_string(&decision_to_json(&dec)),
        Err(e) => pack_err(&e.to_string()),
    }
}

/// Records an outcome; returns `1` if applied, `0` if unknown trace, `-1` on error.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_outcome(
    handle: u32,
    trace_id_lo: u32,
    trace_id_hi: u32,
    reward: f32,
    terminal: u32,
    catastrophic: u32,
) -> i32 {
    if handle == 0 {
        return -1;
    }
    let trace_id = u64::from(trace_id_lo) | (u64::from(trace_id_hi) << 32);
    let Ok(mut table) = engines().lock() else {
        return -1;
    };
    let Some(Some(engine)) = table.get_mut((handle - 1) as usize) else {
        return -1;
    };
    match engine.outcome(OutcomeInput {
        trace_id,
        reward,
        terminal: terminal != 0,
        catastrophic: catastrophic != 0,
        error_sig: 0,
        now_unix_s: None,
    }) {
        Ok(applied) => i32::from(applied),
        Err(_) => -1,
    }
}

/// Increments `context_version` for `entity_id` and rehabilitates stale 1-shot vetoes.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_bump_version(handle: u32, entity_ptr: *const u8, entity_len: usize) -> i32 {
    if handle == 0 {
        return -1;
    }
    let Ok(eid) = read_utf8(entity_ptr, entity_len) else {
        return -1;
    };
    let Ok(mut table) = engines().lock() else {
        return -1;
    };
    let Some(Some(engine)) = table.get_mut((handle - 1) as usize) else {
        return -1;
    };
    match engine.bump_context_version(&eid) {
        Ok(ver) => ver as i32,
        Err(_) => -1,
    }
}

/// Returns packed `(ptr << 32) | len` JSON string with `AuditOPE()` report.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audit_ope_json(handle: u32) -> u64 {
    if handle == 0 {
        return pack_err("invalid engine handle");
    }
    let Ok(table) = engines().lock() else {
        return pack_err("engine table lock poisoned");
    };
    let Some(Some(engine)) = table.get((handle - 1) as usize) else {
        return pack_err("engine handle not found");
    };
    pack_string(&ope_to_json(&engine.audit_ope()))
}

/// Returns packed `(ptr << 32) | len` JSON string with engine diagnostics.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_stats_json(handle: u32) -> u64 {
    if handle == 0 {
        return pack_err("invalid engine handle");
    }
    let Ok(table) = engines().lock() else {
        return pack_err("engine table lock poisoned");
    };
    let Some(Some(engine)) = table.get((handle - 1) as usize) else {
        return pack_err("engine handle not found");
    };
    pack_string(&stats_to_json(&engine.stats()))
}
