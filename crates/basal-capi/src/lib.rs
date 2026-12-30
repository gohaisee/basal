//! Panic-safe C ABI for `basal-core` (`cdylib` + `staticlib`).

use basal_core::protocol::{
    config_from_json, decide_from_json, decision_to_json, ope_to_json, stats_to_json,
};
use basal_core::{Engine, OutcomeInput};
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

/// Opaque C handle wrapping a thread-safe `Mutex<Engine>`.
pub struct BasalEngine {
    inner: std::sync::Mutex<Engine>,
}

fn write_err(err_out: *mut *mut c_char, msg: &str) {
    if err_out.is_null() {
        return;
    }
    let sanitized = msg.replace('\0', " ");
    if let Ok(cs) = CString::new(sanitized) {
        // SAFETY: caller owns `err_out` pointer when non-null.
        unsafe {
            *err_out = cs.into_raw();
        }
    }
}

fn clear_err(err_out: *mut *mut c_char) {
    if !err_out.is_null() {
        // SAFETY: caller owns `err_out` pointer when non-null.
        unsafe {
            *err_out = ptr::null_mut();
        }
    }
}

fn read_opt_str(ptr_in: *const c_char) -> Result<Option<String>, String> {
    if ptr_in.is_null() {
        return Ok(None);
    }
    // SAFETY: caller guarantees valid null-terminated C string when non-null.
    let cstr = unsafe { CStr::from_ptr(ptr_in) };
    cstr.to_str()
        .map(|s| Some(s.to_string()))
        .map_err(|e| format!("invalid UTF-8 string argument: {e}"))
}

fn to_c_string_ptr(s: &str, err_out: *mut *mut c_char) -> *mut c_char {
    let clean = s.replace('\0', " ");
    match CString::new(clean) {
        Ok(cs) => cs.into_raw(),
        Err(e) => {
            write_err(err_out, &format!("CString allocation failed: {e}"));
            ptr::null_mut()
        }
    }
}

/// Opens a persistent or in-memory engine.
///
/// # Safety
/// Non-null string pointers must be valid NUL-terminated UTF-8 strings; `err_out`, if non-null,
/// must point to writable storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn basal_open(
    state_dir: *const c_char,
    config_json: *const c_char,
    err_out: *mut *mut c_char,
) -> *mut BasalEngine {
    clear_err(err_out);
    let res = catch_unwind(AssertUnwindSafe(|| {
        let dir_opt = read_opt_str(state_dir)?;
        let cfg_str = read_opt_str(config_json)?.unwrap_or_default();
        let cfg = config_from_json(&cfg_str).map_err(|e| e.to_string())?;
        let engine = match dir_opt {
            Some(ref d) if !d.is_empty() => Engine::open(d, cfg).map_err(|e| e.to_string())?,
            _ => Engine::in_memory(cfg).map_err(|e| e.to_string())?,
        };
        Ok::<BasalEngine, String>(BasalEngine {
            inner: std::sync::Mutex::new(engine),
        })
    }));

    match res {
        Ok(Ok(handle)) => Box::into_raw(Box::new(handle)),
        Ok(Err(msg)) => {
            write_err(err_out, &msg);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "internal panic in basal_open");
            ptr::null_mut()
        }
    }
}

/// Flushes and closes an engine handle.
///
/// # Safety
/// `engine` must either be null or a live handle returned by `basal_open` not previously closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn basal_close(engine: *mut BasalEngine) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `engine` was created by `Box::into_raw` in `basal_open`.
        let boxed = unsafe { Box::from_raw(engine) };
        if let Ok(mut guard) = boxed.inner.lock() {
            let _ = guard.flush();
        }
    }));
}

/// Evaluates candidate actions from JSON and returns a newly allocated JSON response string.
///
/// # Safety
/// `engine` must be a valid handle from `basal_open`, and `req_json` must be NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn basal_decide_json(
    engine: *mut BasalEngine,
    req_json: *const c_char,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    clear_err(err_out);
    if engine.is_null() {
        write_err(err_out, "engine handle is null");
        return ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let req = read_opt_str(req_json)?.ok_or_else(|| "req_json is null".to_string())?;
        // SAFETY: non-null handle owned by caller until `basal_close`.
        let handle = unsafe { &*engine };
        let mut guard = handle
            .inner
            .lock()
            .map_err(|_| "engine mutex poisoned".to_string())?;
        let dec = decide_from_json(&mut guard, &req).map_err(|e| e.to_string())?;
        Ok::<String, String>(decision_to_json(&dec))
    }));

    match res {
        Ok(Ok(json)) => to_c_string_ptr(&json, err_out),
        Ok(Err(msg)) => {
            write_err(err_out, &msg);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "internal panic in basal_decide_json");
            ptr::null_mut()
        }
    }
}

/// Records an observed outcome for `trace_id` (with `error_sig = 0`; backward-compatible ABI).
///
/// # Safety
/// `engine` must be a valid handle from `basal_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn basal_outcome(
    engine: *mut BasalEngine,
    trace_id: u64,
    reward: f32,
    terminal: i32,
    catastrophic: i32,
    err_out: *mut *mut c_char,
) -> i32 {
    // SAFETY: delegates directly with valid caller-owned pointers.
    unsafe {
        basal_outcome_with_sig(
            engine,
            trace_id,
            reward,
            terminal,
            catastrophic,
            0,
            err_out,
        )
    }
}

/// Records an observed outcome for `trace_id` including an explicit `error_sig` tag.
///
/// # Safety
/// `engine` must be a valid handle from `basal_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn basal_outcome_with_sig(
    engine: *mut BasalEngine,
    trace_id: u64,
    reward: f32,
    terminal: i32,
    catastrophic: i32,
    error_sig: u32,
    err_out: *mut *mut c_char,
) -> i32 {
    clear_err(err_out);
    if engine.is_null() {
        write_err(err_out, "engine handle is null");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: non-null handle owned by caller until `basal_close`.
        let handle = unsafe { &*engine };
        let mut guard = handle
            .inner
            .lock()
            .map_err(|_| "engine mutex poisoned".to_string())?;
        let applied = guard
            .outcome(OutcomeInput {
                trace_id,
                reward,
                terminal: terminal != 0,
                catastrophic: catastrophic != 0,
                error_sig,
                now_unix_s: None,
            })
            .map_err(|e| e.to_string())?;
        Ok::<i32, String>(i32::from(applied))
    }));

    match res {
        Ok(Ok(code)) => code,
        Ok(Err(msg)) => {
            write_err(err_out, &msg);
            -1
        }
        Err(_) => {
            write_err(err_out, "internal panic in basal_outcome_with_sig");
            -1
        }
    }
}

/// Bumps `context_version` for `entity_id` and rehabilitates stale vetoes.
///
/// # Safety
/// `engine` must be a valid handle from `basal_open` and `entity_id` NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn basal_bump_version(
    engine: *mut BasalEngine,
    entity_id: *const c_char,
    err_out: *mut *mut c_char,
) -> i32 {
    clear_err(err_out);
    if engine.is_null() {
        write_err(err_out, "engine handle is null");
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let eid = read_opt_str(entity_id)?.ok_or_else(|| "entity_id is null".to_string())?;
        // SAFETY: non-null handle owned by caller until `basal_close`.
        let handle = unsafe { &*engine };
        let mut guard = handle
            .inner
            .lock()
            .map_err(|_| "engine mutex poisoned".to_string())?;
        let ver = guard
            .bump_context_version(&eid)
            .map_err(|e| e.to_string())?;
        Ok::<i32, String>(ver as i32)
    }));

    match res {
        Ok(Ok(ver)) => ver,
        Ok(Err(msg)) => {
            write_err(err_out, &msg);
            -1
        }
        Err(_) => {
            write_err(err_out, "internal panic in basal_bump_version");
            -1
        }
    }
}

/// Returns a newly allocated JSON string with the SN-Switch-DR OPE audit report.
///
/// # Safety
/// `engine` must be a valid handle from `basal_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn basal_audit_ope_json(
    engine: *mut BasalEngine,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    clear_err(err_out);
    if engine.is_null() {
        write_err(err_out, "engine handle is null");
        return ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: non-null handle owned by caller until `basal_close`.
        let handle = unsafe { &*engine };
        let mut guard = handle
            .inner
            .lock()
            .map_err(|_| "engine mutex poisoned".to_string())?;
        let _ = guard.sync_from_disk();
        let rep = guard.audit_ope();
        Ok::<String, String>(ope_to_json(&rep))
    }));

    match res {
        Ok(Ok(json)) => to_c_string_ptr(&json, err_out),
        Ok(Err(msg)) => {
            write_err(err_out, &msg);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "internal panic in basal_audit_ope_json");
            ptr::null_mut()
        }
    }
}

/// Returns a newly allocated JSON string with runtime engine diagnostics (`EngineStats`).
///
/// # Safety
/// `engine` must be a valid handle from `basal_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn basal_stats_json(
    engine: *mut BasalEngine,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    clear_err(err_out);
    if engine.is_null() {
        write_err(err_out, "engine handle is null");
        return ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: non-null handle owned by caller until `basal_close`.
        let handle = unsafe { &*engine };
        let mut guard = handle
            .inner
            .lock()
            .map_err(|_| "engine mutex poisoned".to_string())?;
        let _ = guard.sync_from_disk();
        let st = guard.stats();
        Ok::<String, String>(stats_to_json(&st))
    }));

    match res {
        Ok(Ok(json)) => to_c_string_ptr(&json, err_out),
        Ok(Err(msg)) => {
            write_err(err_out, &msg);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "internal panic in basal_stats_json");
            ptr::null_mut()
        }
    }
}

/// Frees a C string allocated by `basal_*` API functions.
///
/// # Safety
/// `ptr_in` must either be null or a string previously returned by this library and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn basal_free_str(ptr_in: *mut c_char) {
    if ptr_in.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer was produced by `CString::into_raw` in this crate.
        unsafe {
            let _ = CString::from_raw(ptr_in);
        }
    }));
}
