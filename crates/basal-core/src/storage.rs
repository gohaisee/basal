//! Persistence layer: `BSNP v1` atomic snapshots, `BWAL v1` crash-safe append-only WAL,
//! 256-sharded lazy Hot/Cold storage, and cross-platform bounded file locking.

#[cfg(not(target_arch = "wasm32"))]
use crate::config::EngineConfig;
#[cfg(not(target_arch = "wasm32"))]
use crate::critic::{ELIGIBILITY_RING_LEN, EligibilityTraceMeta, EntityState, GlobalPrior};
#[cfg(not(target_arch = "wasm32"))]
use crate::error::{BasalError, Result};
#[cfg(not(target_arch = "wasm32"))]
use crate::hash::{crc32_ieee, fnv1a_64};
#[cfg(not(target_arch = "wasm32"))]
use crate::ope::OpeSample;
#[cfg(not(target_arch = "wasm32"))]
use crate::veto::{DOMAIN_VETO_SLOTS, DomainVetoPool, DomainVetoSlot, PrecedentVetoSlot};
#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, File, OpenOptions};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

#[cfg(not(target_arch = "wasm32"))]
const BSNP_MAGIC: &[u8; 4] = b"BSNP";
#[cfg(not(target_arch = "wasm32"))]
const BWAL_MAGIC: &[u8; 4] = b"BWAL";
#[cfg(not(target_arch = "wasm32"))]
const FORMAT_VERSION: u32 = 3;
/// BWAL header size: magic(4) + version(4) + d_model(4) + rank_r(4) + checkpoint_gen(8) = 24 bytes.
#[cfg(not(target_arch = "wasm32"))]
pub const BWAL_HEADER_LEN: u64 = 24;

#[cfg(not(target_arch = "wasm32"))]
static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Cross-platform exclusive file lock guard using `std::fs::File::try_lock` with bounded backoff.
#[cfg(not(target_arch = "wasm32"))]
pub struct FileLockGuard {
    file: File,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileLockGuard {
    /// Attempts to acquire an exclusive lock on `<state_dir>/basal.lock` within `timeout_ms`.
    pub fn acquire(state_dir: &Path, timeout_ms: u64) -> Result<Self> {
        fs::create_dir_all(state_dir)?;
        let lock_path = state_dir.join("basal.lock");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;

        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let mut backoff_us = 250_u64;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(Self { file }),
                Err(std::fs::TryLockError::WouldBlock) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(BasalError::LockTimeout { timeout_ms });
                    }
                    let remaining = deadline.saturating_duration_since(now);
                    let sleep_dur = Duration::from_micros(backoff_us).min(remaining);
                    thread::sleep(sleep_dur);
                    backoff_us = (backoff_us * 2).min(4_000);
                }
                Err(std::fs::TryLockError::Error(err)) => return Err(BasalError::Io(err)),
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Pending decision trace persisted across cold eviction and process restarts for delayed outcomes.
#[derive(Debug, Clone)]
pub struct PendingTrace {
    pub trace_id: u64,
    pub entity_key: u128,
    pub episode_hash: u64,
    pub action_hash: u64,
    pub ternary_pos: u64,
    pub ternary_neg: u64,
    pub created_unix_s: u64,
    pub context_version: u32,
    pub num_safe_candidates: u16,
    pub flags: u8,
    pub propensity: f32,
    pub epsilon_at_decide: f32,
    pub q_hat_executed: f32,
    pub q_hat_recommended: f32,
    pub q_hat_proposed: f32,
    pub scale: f32,
    pub phi_i8: Box<[i8]>,
}

impl PendingTrace {
    pub const FLAG_EXEC_IS_REC: u8 = 1 << 0;
    pub const FLAG_EXEC_IS_PROP: u8 = 1 << 1;
    pub const FLAG_REC_IS_PROP: u8 = 1 << 2;
    pub const FLAG_HAS_EPISODE: u8 = 1 << 3;

    #[allow(clippy::too_many_arguments)]
    pub fn from_phi(
        phi: &[f32],
        trace_id: u64,
        entity_key: u128,
        episode_hash: u64,
        action_hash: u64,
        ternary_pos: u64,
        ternary_neg: u64,
        created_unix_s: u64,
        context_version: u32,
        num_safe_candidates: u16,
        flags: u8,
        propensity: f32,
        epsilon_at_decide: f32,
        q_hat_executed: f32,
        q_hat_recommended: f32,
        q_hat_proposed: f32,
    ) -> Self {
        let mut max_abs = 0.0_f32;
        for &v in phi {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs > 1e-7 {
            max_abs / 127.0
        } else {
            1.0 / 127.0
        };
        let inv = 1.0 / scale;
        let phi_i8: Vec<i8> = phi
            .iter()
            .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
            .collect();
        Self {
            trace_id,
            entity_key,
            episode_hash,
            action_hash,
            ternary_pos,
            ternary_neg,
            created_unix_s,
            context_version,
            num_safe_candidates,
            flags,
            propensity,
            epsilon_at_decide,
            q_hat_executed,
            q_hat_recommended,
            q_hat_proposed,
            scale,
            phi_i8: phi_i8.into_boxed_slice(),
        }
    }

    pub fn dequantize_into(&self, out: &mut [f32]) {
        let n = out.len().min(self.phi_i8.len());
        for (dst, &q) in out.iter_mut().take(n).zip(self.phi_i8.iter()) {
            *dst = f32::from(q) * self.scale;
        }
    }
}

/// WAL record variants stored in `journal.bwal`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub enum WalRecord {
    DecideTrace(PendingTrace),
    Outcome {
        trace_id: u64,
        reward: f32,
        terminal: bool,
        catastrophic: bool,
        error_sig: u32,
        now_unix_s: u64,
    },
    BumpVersion {
        entity_key: u128,
    },
}

/// Snapshot metadata returned from `global.bsnp`.
#[cfg(not(target_arch = "wasm32"))]
pub struct GlobalSnapshot {
    pub checkpoint_gen: u64,
    pub next_trace_id: u64,
    pub prior: GlobalPrior,
    pub domain_vetoes: DomainVetoPool,
}

/// Filesystem paths for a persistent `basal` state directory.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct StoragePaths {
    pub root: PathBuf,
    pub global_bsnp: PathBuf,
    pub pending_bsnp: PathBuf,
    pub ope_bsnp: PathBuf,
    pub journal_bwal: PathBuf,
    pub shards_dir: PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl StoragePaths {
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            global_bsnp: root.join("global.bsnp"),
            pending_bsnp: root.join("pending.bsnp"),
            ope_bsnp: root.join("ope.bsnp"),
            journal_bwal: root.join("journal.bwal"),
            shards_dir: root.join("shards"),
        }
    }

    pub fn shard_path(&self, shard_id: u8) -> PathBuf {
        self.shards_dir.join(format!("shard_{shard_id:02x}.bsnp"))
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod disk {
    use super::*;

    struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| BasalError::CorruptedData("binary offset overflow".into()))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| BasalError::CorruptedData("unexpected EOF in snapshot".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_u128(&mut self) -> Result<u128> {
        let lo = u128::from(self.read_u64()?);
        let hi = u128::from(self.read_u64()?);
        Ok((hi << 64) | lo)
    }

    fn read_f32(&mut self) -> Result<f32> {
        let bits = self.read_u32()?;
        let val = f32::from_bits(bits);
        if !val.is_finite() {
            return Err(BasalError::CorruptedData("non-finite float in binary file".into()));
        }
        Ok(val)
    }
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u128(out: &mut Vec<u8>, v: u128) {
    push_u64(out, v as u64);
    push_u64(out, (v >> 64) as u64);
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    let clean = if v.is_finite() { v } else { 0.0 };
    out.extend_from_slice(&clean.to_bits().to_le_bytes());
}

/// Atomically writes `data` to `path` via sibling temp file -> sync -> `rename`.
fn atomic_write_file_opts(path: &Path, data: &[u8], full_sync: bool) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_name = format!(
        "{}.tmp.{pid}.{seq}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("basal")
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        f.write_all(data)?;
        if full_sync {
            f.sync_all()?;
        } else {
            f.sync_data()?;
        }
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

fn atomic_write_file(path: &Path, data: &[u8]) -> Result<()> {
    atomic_write_file_opts(path, data, true)
}

fn finalize_bsnp(mut buf: Vec<u8>) -> Vec<u8> {
    let crc = crc32_ieee(&buf);
    let fnv = fnv1a_64(&buf);
    push_u32(&mut buf, crc);
    push_u64(&mut buf, fnv);
    buf
}

fn verify_and_read_bsnp_header<'a>(
    bytes: &'a [u8],
    cfg: &EngineConfig,
) -> Result<BinReader<'a>> {
    if bytes.len() < 32 {
        return Err(BasalError::CorruptedData("BSNP file too short".into()));
    }
    let payload_len = bytes.len() - 12;
    let payload = &bytes[..payload_len];
    let mut tr = BinReader::new(&bytes[payload_len..]);
    let stored_crc = tr.read_u32()?;
    let stored_fnv = tr.read_u64()?;
    if crc32_ieee(payload) != stored_crc || fnv1a_64(payload) != stored_fnv {
        return Err(BasalError::CorruptedData("BSNP checksum mismatch".into()));
    }

    let mut r = BinReader::new(payload);
    let magic = r.take(4)?;
    if magic != BSNP_MAGIC {
        return Err(BasalError::CorruptedData("invalid BSNP magic".into()));
    }
    let ver = r.read_u32()?;
    if ver != FORMAT_VERSION {
        return Err(BasalError::ConfigMismatch {
            field: "format_version",
            stored: ver,
            requested: FORMAT_VERSION,
        });
    }
    let stored_d = r.read_u32()?;
    if stored_d != cfg.d_model as u32 {
        return Err(BasalError::ConfigMismatch {
            field: "d_model",
            stored: stored_d,
            requested: cfg.d_model as u32,
        });
    }
    let stored_r = r.read_u32()?;
    if stored_r != cfg.rank_r as u32 {
        return Err(BasalError::ConfigMismatch {
            field: "rank_r",
            stored: stored_r,
            requested: cfg.rank_r as u32,
        });
    }
    let _flags = r.read_u32()?;
    Ok(r)
}

fn begin_bsnp_header(cfg: &EngineConfig) -> Vec<u8> {
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(BSNP_MAGIC);
    push_u32(&mut out, FORMAT_VERSION);
    push_u32(&mut out, cfg.d_model as u32);
    push_u32(&mut out, cfg.rank_r as u32);
    push_u32(&mut out, cfg.config_flags());
    out
}

// ============================================================================
// Global Snapshot (`global.bsnp`)
// ============================================================================

pub fn write_global_snapshot(
    paths: &StoragePaths,
    cfg: &EngineConfig,
    snap: &GlobalSnapshot,
) -> Result<()> {
    let mut out = begin_bsnp_header(cfg);
    push_u64(&mut out, snap.checkpoint_gen);
    push_u64(&mut out, snap.next_trace_id);
    push_u64(&mut out, snap.prior.updates);
    push_u32(&mut out, snap.prior.observed_entities);
    push_f32(&mut out, snap.prior.err_ema);
    push_f32(&mut out, snap.prior.cusum);
    push_u32(&mut out, snap.prior.drift_steps_remaining);
    push_u32(&mut out, snap.prior.drift_epoch);
    for &x in &snap.prior.theta {
        push_f32(&mut out, x);
    }
    for &x in &snap.prior.diag_d {
        push_f32(&mut out, x);
    }
    for &x in &snap.prior.low_rank_u {
        push_f32(&mut out, x);
    }
    push_u32(&mut out, snap.domain_vetoes.head as u32);
    push_u32(&mut out, snap.domain_vetoes.slots.len() as u32);
    for slot in &snap.domain_vetoes.slots {
        push_u64(&mut out, slot.pos_mask);
        push_u64(&mut out, slot.neg_mask);
        push_u64(&mut out, slot.action_hash);
        push_u64(&mut out, slot.expires_unix_s);
        push_u64(&mut out, slot.armed_tick);
        push_u64(&mut out, slot.first_entity_hash);
        push_u64(&mut out, slot.second_entity_hash);
        push_u64(&mut out, slot.first_pos_entity_hash);
        push_u64(&mut out, slot.second_pos_entity_hash);
        push_u32(&mut out, slot.error_sig);
        push_u16(&mut out, slot.independent_entities);
        push_u16(&mut out, slot.fail_count);
        push_u16(&mut out, slot.positive_entities);
        push_u16(&mut out, slot.positive_count);
        push_f32(&mut out, slot.worst_reward);
    }
    let finalized = finalize_bsnp(out);
    atomic_write_file(&paths.global_bsnp, &finalized)
}

pub fn read_global_snapshot(paths: &StoragePaths, cfg: &EngineConfig) -> Result<Option<GlobalSnapshot>> {
    if !paths.global_bsnp.exists() {
        return Ok(None);
    }
    let bytes = fs::read(&paths.global_bsnp)?;
    let mut r = verify_and_read_bsnp_header(&bytes, cfg)?;

    let checkpoint_gen = r.read_u64()?;
    let next_trace_id = r.read_u64()?;
    let updates = r.read_u64()?;
    let observed_entities = r.read_u32()?;
    let err_ema = r.read_f32()?;
    let cusum = r.read_f32()?;
    let drift_steps_remaining = r.read_u32()?;
    let drift_epoch = r.read_u32()?;

    let mut prior = GlobalPrior::new(cfg.d_model, cfg.rank_r, cfg.lambda_prior_global);
    prior.updates = updates;
    prior.observed_entities = observed_entities;
    prior.err_ema = err_ema;
    prior.cusum = cusum;
    prior.drift_steps_remaining = drift_steps_remaining;
    prior.drift_epoch = drift_epoch;
    for x in &mut prior.theta {
        *x = r.read_f32()?;
    }
    for x in &mut prior.diag_d {
        *x = r.read_f32()?.max(cfg.lambda_min);
    }
    for x in &mut prior.low_rank_u {
        *x = r.read_f32()?;
    }

    let head = r.read_u32()? as usize;
    let slot_count = (r.read_u32()? as usize).min(DOMAIN_VETO_SLOTS);
    let mut pool = DomainVetoPool::new();
    pool.head = head % DOMAIN_VETO_SLOTS;
    for slot in pool.slots.iter_mut().take(slot_count) {
        *slot = DomainVetoSlot {
            pos_mask: r.read_u64()?,
            neg_mask: r.read_u64()?,
            action_hash: r.read_u64()?,
            expires_unix_s: r.read_u64()?,
            armed_tick: r.read_u64()?,
            first_entity_hash: r.read_u64()?,
            second_entity_hash: r.read_u64()?,
            first_pos_entity_hash: r.read_u64()?,
            second_pos_entity_hash: r.read_u64()?,
            error_sig: r.read_u32()?,
            independent_entities: r.read_u16()?,
            fail_count: r.read_u16()?,
            positive_entities: r.read_u16()?,
            positive_count: r.read_u16()?,
            worst_reward: r.read_f32()?,
        };
    }

    Ok(Some(GlobalSnapshot {
        checkpoint_gen,
        next_trace_id,
        prior,
        domain_vetoes: pool,
    }))
}

/// Fast read of `checkpoint_gen` reading only the 28-byte header of `global.bsnp`.
pub fn read_global_checkpoint_gen(paths: &StoragePaths, cfg: &EngineConfig) -> Result<u64> {
    let mut f = match File::open(&paths.global_bsnp) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(BasalError::Io(e)),
    };
    let mut hdr = [0_u8; 28];
    if f.read_exact(&mut hdr).is_err() {
        return Err(BasalError::CorruptedData("BSNP file too short".into()));
    }
    let mut r = BinReader::new(&hdr);
    if r.take(4)? != BSNP_MAGIC {
        return Err(BasalError::CorruptedData("invalid BSNP magic".into()));
    }
    let ver = r.read_u32()?;
    if ver != FORMAT_VERSION {
        return Err(BasalError::ConfigMismatch {
            field: "format_version",
            stored: ver,
            requested: FORMAT_VERSION,
        });
    }
    let stored_d = r.read_u32()?;
    if stored_d != cfg.d_model as u32 {
        return Err(BasalError::ConfigMismatch {
            field: "d_model",
            stored: stored_d,
            requested: cfg.d_model as u32,
        });
    }
    let stored_r = r.read_u32()?;
    if stored_r != cfg.rank_r as u32 {
        return Err(BasalError::ConfigMismatch {
            field: "rank_r",
            stored: stored_r,
            requested: cfg.rank_r as u32,
        });
    }
    let _flags = r.read_u32()?;
    r.read_u64()
}

// ============================================================================
// Entity Shard Snapshots (`shards/shard_XX.bsnp`)
// ============================================================================

fn encode_entity(e: &EntityState, out: &mut Vec<u8>) {
    push_u128(out, e.entity_key);
    push_u64(out, e.last_access_tick);
    push_u64(out, e.last_bump_tick);
    push_u32(out, e.context_version);
    push_u32(out, e.updates);
    push_u32(out, e.decisions);
    push_f32(out, e.td_bias_ema);
    push_f32(out, e.td_abs_ema);
    push_f32(out, e.recent_q_ema);
    out.push(e.trace_head);
    out.push(e.veto_head);
    push_u16(out, e.seen_drift_epoch);
    for &p in e.params.as_ref() {
        push_f32(out, p);
    }
    for &q in e.trace_phis.as_ref() {
        out.push(q as u8);
    }
    for tm in &e.trace_meta {
        push_u64(out, tm.trace_id);
        push_u64(out, tm.episode_hash);
        push_u64(out, tm.action_hash);
        push_u64(out, tm.timestamp_ms);
        push_f32(out, tm.scale);
        push_f32(out, tm.weight_acc);
    }
    for vs in &e.veto_slots {
        push_u64(out, vs.pos_mask);
        push_u64(out, vs.neg_mask);
        push_u64(out, vs.action_hash);
        push_u64(out, vs.expires_unix_s);
        push_u32(out, vs.error_sig);
        push_u32(out, vs.context_version);
        push_f32(out, vs.worst_reward);
        push_u16(out, vs.fail_count);
        push_u16(out, vs.success_count);
    }
}

fn decode_entity(r: &mut BinReader<'_>, cfg: &EngineConfig) -> Result<EntityState> {
    let entity_key = r.read_u128()?;
    let mut e = EntityState::new(entity_key, cfg.d_model, cfg.rank_r, cfg.lambda_prior_entity);
    e.last_access_tick = r.read_u64()?;
    e.last_bump_tick = r.read_u64()?;
    e.context_version = r.read_u32()?;
    e.updates = r.read_u32()?;
    e.decisions = r.read_u32()?;
    e.td_bias_ema = r.read_f32()?;
    e.td_abs_ema = r.read_f32()?;
    e.recent_q_ema = r.read_f32()?;
    e.trace_head = r.read_u8()?;
    e.veto_head = r.read_u8()?;
    e.seen_drift_epoch = r.read_u16()?;
    for p in e.params.as_mut() {
        *p = r.read_f32()?;
    }
    // Enforce strict diagonal positivity floor after deserialization.
    let d = cfg.d_model;
    for diag in &mut e.params[d..(2 * d)] {
        *diag = diag.max(cfg.lambda_min);
    }
    let trace_bytes = r.take(ELIGIBILITY_RING_LEN * d)?;
    for (dst, &b) in e.trace_phis.as_mut().iter_mut().zip(trace_bytes.iter()) {
        *dst = b as i8;
    }
    for tm in &mut e.trace_meta {
        *tm = EligibilityTraceMeta {
            trace_id: r.read_u64()?,
            episode_hash: r.read_u64()?,
            action_hash: r.read_u64()?,
            timestamp_ms: r.read_u64()?,
            scale: r.read_f32()?,
            weight_acc: r.read_f32()?,
        };
    }
    for vs in &mut e.veto_slots {
        *vs = PrecedentVetoSlot {
            pos_mask: r.read_u64()?,
            neg_mask: r.read_u64()?,
            action_hash: r.read_u64()?,
            expires_unix_s: r.read_u64()?,
            error_sig: r.read_u32()?,
            context_version: r.read_u32()?,
            worst_reward: r.read_f32()?,
            fail_count: r.read_u16()?,
            success_count: r.read_u16()?,
        };
    }
    e.dirty = false;
    Ok(e)
}

pub fn read_shard(
    paths: &StoragePaths,
    shard_id: u8,
    cfg: &EngineConfig,
) -> Result<Vec<EntityState>> {
    let path = paths.shard_path(shard_id);
    if !path.exists() {
        return Ok(Vec::new());
    }
    let bytes = fs::read(&path)?;
    let mut r = verify_and_read_bsnp_header(&bytes, cfg)?;
    let count = r.read_u32()? as usize;
    let mut entities = Vec::with_capacity(count);
    for _ in 0..count {
        entities.push(decode_entity(&mut r, cfg)?);
    }
    Ok(entities)
}

pub fn write_shard(
    paths: &StoragePaths,
    shard_id: u8,
    cfg: &EngineConfig,
    entities: &[EntityState],
) -> Result<()> {
    let mut out = begin_bsnp_header(cfg);
    push_u32(&mut out, entities.len() as u32);
    for e in entities {
        encode_entity(e, &mut out);
    }
    let finalized = finalize_bsnp(out);
    atomic_write_file_opts(&paths.shard_path(shard_id), &finalized, false)
}

// ============================================================================
// Pending Traces Snapshot (`pending.bsnp`)
// ============================================================================

fn encode_pending_trace(t: &PendingTrace, out: &mut Vec<u8>) {
    push_u64(out, t.trace_id);
    push_u128(out, t.entity_key);
    push_u64(out, t.episode_hash);
    push_u64(out, t.action_hash);
    push_u64(out, t.ternary_pos);
    push_u64(out, t.ternary_neg);
    push_u64(out, t.created_unix_s);
    push_u32(out, t.context_version);
    push_u16(out, t.num_safe_candidates);
    out.push(t.flags);
    push_f32(out, t.propensity);
    push_f32(out, t.epsilon_at_decide);
    push_f32(out, t.q_hat_executed);
    push_f32(out, t.q_hat_recommended);
    push_f32(out, t.q_hat_proposed);
    push_f32(out, t.scale);
    push_u16(out, t.phi_i8.len() as u16);
    for &q in t.phi_i8.as_ref() {
        out.push(q as u8);
    }
}

fn decode_pending_trace(r: &mut BinReader<'_>, expected_d: usize) -> Result<PendingTrace> {
    let trace_id = r.read_u64()?;
    let entity_key = r.read_u128()?;
    let episode_hash = r.read_u64()?;
    let action_hash = r.read_u64()?;
    let ternary_pos = r.read_u64()?;
    let ternary_neg = r.read_u64()?;
    let created_unix_s = r.read_u64()?;
    let context_version = r.read_u32()?;
    let num_safe_candidates = r.read_u16()?;
    let flags = r.read_u8()?;
    let propensity = r.read_f32()?;
    let epsilon_at_decide = r.read_f32()?;
    let q_hat_executed = r.read_f32()?;
    let q_hat_recommended = r.read_f32()?;
    let q_hat_proposed = r.read_f32()?;
    let scale = r.read_f32()?;
    let d_len = r.read_u16()? as usize;
    if d_len != expected_d {
        return Err(BasalError::ConfigMismatch {
            field: "d_model",
            stored: d_len as u32,
            requested: expected_d as u32,
        });
    }
    let raw = r.take(d_len)?;
    let phi_i8: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
    Ok(PendingTrace {
        trace_id,
        entity_key,
        episode_hash,
        action_hash,
        ternary_pos,
        ternary_neg,
        created_unix_s,
        context_version,
        num_safe_candidates,
        flags,
        propensity,
        epsilon_at_decide,
        q_hat_executed,
        q_hat_recommended,
        q_hat_proposed,
        scale,
        phi_i8: phi_i8.into_boxed_slice(),
    })
}

pub fn write_pending_snapshot(
    paths: &StoragePaths,
    cfg: &EngineConfig,
    traces: &[&PendingTrace],
) -> Result<()> {
    let mut out = begin_bsnp_header(cfg);
    push_u32(&mut out, traces.len() as u32);
    for t in traces {
        encode_pending_trace(t, &mut out);
    }
    let finalized = finalize_bsnp(out);
    atomic_write_file(&paths.pending_bsnp, &finalized)
}

pub fn read_pending_snapshot(
    paths: &StoragePaths,
    cfg: &EngineConfig,
) -> Result<Vec<PendingTrace>> {
    if !paths.pending_bsnp.exists() {
        return Ok(Vec::new());
    }
    let bytes = fs::read(&paths.pending_bsnp)?;
    let mut r = verify_and_read_bsnp_header(&bytes, cfg)?;
    let count = r.read_u32()? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(decode_pending_trace(&mut r, cfg.d_model)?);
    }
    Ok(out)
}

// ============================================================================
// OPE Ring Snapshot (`ope.bsnp`)
// ============================================================================

pub fn write_ope_snapshot(
    paths: &StoragePaths,
    cfg: &EngineConfig,
    samples: &[OpeSample],
) -> Result<()> {
    let mut out = begin_bsnp_header(cfg);
    push_u32(&mut out, samples.len() as u32);
    for s in samples {
        push_f32(&mut out, s.propensity);
        push_f32(&mut out, s.epsilon_at_decide);
        push_u16(&mut out, s.num_safe_candidates);
        let mut flags = 0_u8;
        if s.executed_is_recommended {
            flags |= 1 << 0;
        }
        if s.executed_is_proposed {
            flags |= 1 << 1;
        }
        if s.recommended_is_proposed {
            flags |= 1 << 2;
        }
        out.push(flags);
        push_f32(&mut out, s.reward);
        push_f32(&mut out, s.q_hat_executed);
        push_f32(&mut out, s.q_hat_recommended);
        push_f32(&mut out, s.q_hat_proposed);
    }
    let finalized = finalize_bsnp(out);
    atomic_write_file(&paths.ope_bsnp, &finalized)
}

pub fn read_ope_snapshot(paths: &StoragePaths, cfg: &EngineConfig) -> Result<Vec<OpeSample>> {
    if !paths.ope_bsnp.exists() {
        return Ok(Vec::new());
    }
    let bytes = fs::read(&paths.ope_bsnp)?;
    let mut r = verify_and_read_bsnp_header(&bytes, cfg)?;
    let count = r.read_u32()? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let propensity = r.read_f32()?;
        let epsilon_at_decide = r.read_f32()?;
        let num_safe_candidates = r.read_u16()?;
        let flags = r.read_u8()?;
        let reward = r.read_f32()?;
        let q_hat_executed = r.read_f32()?;
        let q_hat_recommended = r.read_f32()?;
        let q_hat_proposed = r.read_f32()?;
        out.push(OpeSample {
            propensity,
            epsilon_at_decide,
            num_safe_candidates,
            executed_is_recommended: (flags & (1 << 0)) != 0,
            executed_is_proposed: (flags & (1 << 1)) != 0,
            recommended_is_proposed: (flags & (1 << 2)) != 0,
            reward,
            q_hat_executed,
            q_hat_recommended,
            q_hat_proposed,
        });
    }
    Ok(out)
}

// ============================================================================
// Crash-Safe Append-Only WAL (`journal.bwal`, `BWAL v1`)
// ============================================================================

/// Ensures `journal.bwal` exists with a valid header matching `(d_model, rank_r)`.
/// Never modifies an existing WAL whose dimensions mismatch!
pub fn init_or_verify_wal(
    paths: &StoragePaths,
    cfg: &EngineConfig,
    checkpoint_gen: u64,
) -> Result<u64> {
    if !paths.journal_bwal.exists() {
        let mut hdr = Vec::with_capacity(BWAL_HEADER_LEN as usize);
        hdr.extend_from_slice(BWAL_MAGIC);
        push_u32(&mut hdr, FORMAT_VERSION);
        push_u32(&mut hdr, cfg.d_model as u32);
        push_u32(&mut hdr, cfg.rank_r as u32);
        push_u64(&mut hdr, checkpoint_gen);
        atomic_write_file(&paths.journal_bwal, &hdr)?;
        return Ok(checkpoint_gen);
    }

    let mut f = File::open(&paths.journal_bwal)?;
    let mut hdr = [0_u8; BWAL_HEADER_LEN as usize];
    let n = f.read(&mut hdr)?;
    if n < BWAL_HEADER_LEN as usize {
        return Err(BasalError::CorruptedData("truncated BWAL header".into()));
    }
    let mut r = BinReader::new(&hdr);
    if r.take(4)? != BWAL_MAGIC {
        return Err(BasalError::CorruptedData("invalid BWAL magic".into()));
    }
    let ver = r.read_u32()?;
    if ver != FORMAT_VERSION {
        return Err(BasalError::ConfigMismatch {
            field: "format_version",
            stored: ver,
            requested: FORMAT_VERSION,
        });
    }
    let stored_d = r.read_u32()?;
    if stored_d != cfg.d_model as u32 {
        return Err(BasalError::ConfigMismatch {
            field: "d_model",
            stored: stored_d,
            requested: cfg.d_model as u32,
        });
    }
    let stored_r = r.read_u32()?;
    if stored_r != cfg.rank_r as u32 {
        return Err(BasalError::ConfigMismatch {
            field: "rank_r",
            stored: stored_r,
            requested: cfg.rank_r as u32,
        });
    }
    r.read_u64()
}

/// Resets `journal.bwal` atomically with a new `checkpoint_gen` after snapshotting.
pub fn reset_wal(paths: &StoragePaths, cfg: &EngineConfig, new_gen: u64) -> Result<()> {
    let mut hdr = Vec::with_capacity(BWAL_HEADER_LEN as usize);
    hdr.extend_from_slice(BWAL_MAGIC);
    push_u32(&mut hdr, FORMAT_VERSION);
    push_u32(&mut hdr, cfg.d_model as u32);
    push_u32(&mut hdr, cfg.rank_r as u32);
    push_u64(&mut hdr, new_gen);
    atomic_write_file(&paths.journal_bwal, &hdr)
}

/// Appends one checksummed record to `journal.bwal` using a reusable file handle and returns
/// the new end offset.
pub fn append_wal_record_cached(
    paths: &StoragePaths,
    cached_file: &mut Option<File>,
    record: &WalRecord,
    sync_data: bool,
) -> Result<u64> {
    let (rec_type, payload) = encode_wal_payload(record);
    let mut frame = Vec::with_capacity(1 + 4 + payload.len() + 4 + 8);
    frame.push(rec_type);
    push_u32(&mut frame, payload.len() as u32);
    frame.extend_from_slice(&payload);
    let crc = crc32_ieee(&frame);
    let fnv = fnv1a_64(&frame);
    push_u32(&mut frame, crc);
    push_u64(&mut frame, fnv);

    if cached_file.is_none() {
        let f = OpenOptions::new()
            .append(true)
            .open(&paths.journal_bwal)?;
        *cached_file = Some(f);
    }
    if let Some(f) = cached_file.as_mut() {
        f.write_all(&frame)?;
        if sync_data {
            f.sync_data()?;
        }
        let end_pos = f.seek(SeekFrom::End(0))?;
        Ok(end_pos)
    } else {
        Err(BasalError::CorruptedData("WAL handle unavailable".into()))
    }
}

/// Reads all valid WAL records starting at `from_offset`.
/// Fast-paths when `file_len == from_offset` without reading the WAL body, and reads only the
/// incremental tail when `file_len > from_offset`.
/// If the tail is truncated or fails checksum (e.g. after `SIGKILL`), stops cleanly at
/// `last_valid_offset` and truncates the broken tail safely when `truncate_corrupt_tail` is true.
pub fn replay_wal_from(
    paths: &StoragePaths,
    cfg: &EngineConfig,
    from_offset: u64,
    truncate_corrupt_tail: bool,
) -> Result<(u64, u64, Vec<WalRecord>)> {
    let mut f = match File::open(&paths.journal_bwal) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok((0, BWAL_HEADER_LEN, Vec::new()));
        }
        Err(e) => return Err(BasalError::Io(e)),
    };
    let file_len = f.metadata()?.len();
    if file_len < BWAL_HEADER_LEN {
        return Err(BasalError::CorruptedData("truncated BWAL header".into()));
    }
    let mut hdr = [0_u8; BWAL_HEADER_LEN as usize];
    f.read_exact(&mut hdr)?;
    let mut hdr_r = BinReader::new(&hdr);
    if hdr_r.take(4)? != BWAL_MAGIC {
        return Err(BasalError::CorruptedData("invalid BWAL magic".into()));
    }
    let ver = hdr_r.read_u32()?;
    if ver != FORMAT_VERSION {
        return Err(BasalError::ConfigMismatch {
            field: "format_version",
            stored: ver,
            requested: FORMAT_VERSION,
        });
    }
    let stored_d = hdr_r.read_u32()?;
    if stored_d != cfg.d_model as u32 {
        return Err(BasalError::ConfigMismatch {
            field: "d_model",
            stored: stored_d,
            requested: cfg.d_model as u32,
        });
    }
    let stored_r = hdr_r.read_u32()?;
    if stored_r != cfg.rank_r as u32 {
        return Err(BasalError::ConfigMismatch {
            field: "rank_r",
            stored: stored_r,
            requested: cfg.rank_r as u32,
        });
    }
    let wal_gen = hdr_r.read_u64()?;

    let start_off = from_offset.max(BWAL_HEADER_LEN);
    if file_len <= start_off {
        return Ok((wal_gen, file_len.max(BWAL_HEADER_LEN), Vec::new()));
    }

    let tail_len = (file_len - start_off) as usize;
    let mut bytes = vec![0_u8; tail_len];
    f.seek(SeekFrom::Start(start_off))?;
    f.read_exact(&mut bytes)?;

    let mut rel = 0_usize;
    let mut records = Vec::new();
    let mut had_corrupt_tail = false;

    while rel < bytes.len() {
        // Need at least 5 bytes (type + len) + 12 bytes checksum.
        if rel + 17 > bytes.len() {
            had_corrupt_tail = true;
            break;
        }
        let rec_type = bytes[rel];
        let payload_len = u32::from_le_bytes([
            bytes[rel + 1],
            bytes[rel + 2],
            bytes[rel + 3],
            bytes[rel + 4],
        ]) as usize;
        let frame_body_end = match rel.checked_add(5).and_then(|v| v.checked_add(payload_len)) {
            Some(end) if end + 12 <= bytes.len() => end,
            _ => {
                had_corrupt_tail = true;
                break;
            }
        };
        let frame_body = &bytes[rel..frame_body_end];
        let stored_crc = u32::from_le_bytes([
            bytes[frame_body_end],
            bytes[frame_body_end + 1],
            bytes[frame_body_end + 2],
            bytes[frame_body_end + 3],
        ]);
        let stored_fnv = u64::from_le_bytes([
            bytes[frame_body_end + 4],
            bytes[frame_body_end + 5],
            bytes[frame_body_end + 6],
            bytes[frame_body_end + 7],
            bytes[frame_body_end + 8],
            bytes[frame_body_end + 9],
            bytes[frame_body_end + 10],
            bytes[frame_body_end + 11],
        ]);
        if crc32_ieee(frame_body) != stored_crc || fnv1a_64(frame_body) != stored_fnv {
            had_corrupt_tail = true;
            break;
        }

        let payload = &bytes[(rel + 5)..frame_body_end];
        match decode_wal_payload(rec_type, payload, cfg.d_model) {
            Ok(rec) => {
                records.push(rec);
                rel = frame_body_end + 12;
            }
            Err(_) => {
                had_corrupt_tail = true;
                break;
            }
        }
    }

    let valid_end = start_off + rel as u64;
    if had_corrupt_tail && truncate_corrupt_tail {
        let wf = OpenOptions::new().write(true).open(&paths.journal_bwal)?;
        wf.set_len(valid_end)?;
        wf.sync_all()?;
    }

    Ok((wal_gen, valid_end, records))
}

fn encode_wal_payload(record: &WalRecord) -> (u8, Vec<u8>) {
    let mut out = Vec::with_capacity(160);
    match record {
        WalRecord::DecideTrace(t) => {
            encode_pending_trace(t, &mut out);
            (1, out)
        }
        WalRecord::Outcome {
            trace_id,
            reward,
            terminal,
            catastrophic,
            error_sig,
            now_unix_s,
        } => {
            push_u64(&mut out, *trace_id);
            push_f32(&mut out, *reward);
            out.push(u8::from(*terminal));
            out.push(u8::from(*catastrophic));
            push_u32(&mut out, *error_sig);
            push_u64(&mut out, *now_unix_s);
            (2, out)
        }
        WalRecord::BumpVersion { entity_key } => {
            push_u128(&mut out, *entity_key);
            (3, out)
        }
    }
}

fn decode_wal_payload(rec_type: u8, payload: &[u8], expected_d: usize) -> Result<WalRecord> {
    let mut r = BinReader::new(payload);
    match rec_type {
        1 => Ok(WalRecord::DecideTrace(decode_pending_trace(&mut r, expected_d)?)),
        2 => Ok(WalRecord::Outcome {
            trace_id: r.read_u64()?,
            reward: r.read_f32()?,
            terminal: r.read_u8()? != 0,
            catastrophic: r.read_u8()? != 0,
            error_sig: r.read_u32()?,
            now_unix_s: r.read_u64()?,
        }),
        3 => Ok(WalRecord::BumpVersion {
            entity_key: r.read_u128()?,
        }),
        _ => Err(BasalError::CorruptedData(format!(
            "unknown WAL record type {rec_type}"
        ))),
    }
}
}

#[cfg(not(target_arch = "wasm32"))]
pub use disk::{
    append_wal_record_cached, init_or_verify_wal, read_global_checkpoint_gen, read_global_snapshot,
    read_ope_snapshot, read_pending_snapshot, read_shard, replay_wal_from, reset_wal,
    write_global_snapshot, write_ope_snapshot, write_pending_snapshot, write_shard,
};
