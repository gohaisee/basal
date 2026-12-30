//! Main `Engine` implementation combining `CrossFeatureEncoder`, Slow-Fast DPLR-Woodbury critic,
//! episodic TD(lambda), 1-shot precedent veto, honest SN-Switch-DR OPE, and 256-sharded Hot/Cold storage.

use crate::config::EngineConfig;
use crate::critic::{
    EntityState, GlobalPrior, MAX_D_MODEL, MAX_RANK_R, WoodburyCache, dplr_fd_update,
    project_l2_ball,
};
use crate::error::{BasalError, Result};
use crate::features::{ActionCandidate, ContextInput, CrossFeatureEncoder};
use crate::hash::{entity_key_128, fnv1a_64, mix64, shard_for_key, uniform_f32};
use crate::ope::{OpeReport, OpeSample, OpeStore};
use crate::simd::{axpy, dot, norm_sq};
use crate::storage::PendingTrace;
#[cfg(not(target_arch = "wasm32"))]
use crate::storage::{
    FileLockGuard, GlobalSnapshot, StoragePaths, WalRecord, append_wal_record_cached,
    init_or_verify_wal, read_global_checkpoint_gen, read_global_snapshot, read_ope_snapshot,
    read_pending_snapshot, read_shard, replay_wal_from, reset_wal, write_global_snapshot,
    write_ope_snapshot, write_pending_snapshot, write_shard,
};
use crate::veto::{
    DomainVetoPool, entity_is_vetoed, entity_record_veto, entity_rehabilitate_on_success,
    entity_rehabilitate_on_version_bump,
};
use std::collections::{HashMap, HashSet};
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{SystemTime, UNIX_EPOCH};

const PAGE_SIZE: usize = 256;

/// Honest intervention verdict returned by `Engine::decide`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionMode {
    /// Proposed baseline action passes without intervention (zero prompt overhead).
    Pass,
    /// Statistically justified switch or precedent-veto detour to a safer/better candidate.
    Steer,
    /// Proposed action is vetoed and no safe alternative candidate exists.
    Veto,
}

impl DecisionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Steer => "steer",
            Self::Veto => "veto",
        }
    }
}

/// Explanation for why `DecisionMode::Steer` or `DecisionMode::Veto` fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SteerReason {
    None,
    /// Triggered by a 1-shot entity or confirmed domain precedent veto.
    PrecedentVeto,
    /// Triggered by pairwise difference test `Q(a*) - Q(a_prop) > z_alpha * sigma_diff + margin`.
    StatisticalAdvantage,
}

impl SteerReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::PrecedentVeto => "precedent_veto",
            Self::StatisticalAdvantage => "statistical_advantage",
        }
    }
}

/// Per-candidate evaluation diagnostics returned inside `Decision`.
#[derive(Debug, Clone)]
pub struct CandidateEval {
    pub action_id: String,
    pub q_hat: f32,
    pub sigma: f32,
    pub lcb: f32,
    pub ucb: f32,
    pub is_vetoed: bool,
}

/// Complete decision returned by `Engine::decide`.
#[derive(Debug, Clone)]
pub struct Decision {
    pub trace_id: u64,
    pub mode: DecisionMode,
    pub reason: SteerReason,
    /// Recommended deterministic target-policy action index (`a_rec`).
    pub recommended_idx: usize,
    /// Executed action index (`a_exec`, differs from `recommended_idx` only on `epsilon_explore` draws).
    pub executed_idx: usize,
    pub proposed_idx: usize,
    pub executed_action_id: String,
    pub recommended_action_id: String,
    /// True exact behavior propensity `pi_b(a_exec | s)` for unbiased SN-Switch-DR OPE.
    pub propensity: f32,
    /// True if `executed_idx` came from an `epsilon_explore` draw.
    pub explored: bool,
    /// Exact difference uncertainty `sigma_diff = sqrt((phi* - phi_prop)^T A^{-1} (phi* - phi_prop))`.
    pub sigma_diff: f32,
    pub entity_context_version: u32,
    pub candidates: Vec<CandidateEval>,
}

/// Input parameters for recording an observed outcome.
#[derive(Debug, Clone, Copy)]
pub struct OutcomeInput {
    pub trace_id: u64,
    pub reward: f32,
    pub terminal: bool,
    pub catastrophic: bool,
    pub error_sig: u32,
    /// Optional explicit unix timestamp in seconds (defaults to wall-clock time when `None`).
    pub now_unix_s: Option<u64>,
}

impl OutcomeInput {
    pub const fn simple(trace_id: u64, reward: f32) -> Self {
        Self {
            trace_id,
            reward,
            terminal: true,
            catastrophic: false,
            error_sig: 0,
            now_unix_s: None,
        }
    }
}

/// Operational statistics snapshot for monitoring and diagnostics.
#[derive(Debug, Clone)]
pub struct EngineStats {
    pub d_model: usize,
    pub rank_r: usize,
    pub hot_entities: usize,
    pub loaded_shards: usize,
    pub pending_traces: usize,
    pub evicted_pending_traces: u64,
    pub ope_samples: usize,
    pub global_updates: u64,
    pub total_decisions: u64,
    pub total_outcomes: u64,
    pub entity_footprint_bytes: usize,
}

/// Paged entity arena eliminating `Vec` capacity doubling waste and per-entity heap fragmentation.
struct EntityArena {
    pages: Vec<Vec<EntityState>>,
    free_slots: Vec<u32>,
    index: HashMap<u128, u32>,
    live_count: usize,
}

impl EntityArena {
    fn new() -> Self {
        Self {
            pages: Vec::new(),
            free_slots: Vec::new(),
            index: HashMap::new(),
            live_count: 0,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn clear(&mut self) {
        self.pages.clear();
        self.free_slots.clear();
        self.index.clear();
        self.live_count = 0;
    }

    fn len(&self) -> usize {
        self.live_count
    }

    fn contains(&self, key: u128) -> bool {
        self.index.contains_key(&key)
    }

    fn get_mut(&mut self, key: u128) -> Option<&mut EntityState> {
        let slot = *self.index.get(&key)?;
        let p = (slot as usize) / PAGE_SIZE;
        let i = (slot as usize) % PAGE_SIZE;
        self.pages.get_mut(p).and_then(|page| page.get_mut(i))
    }

    fn insert(&mut self, state: EntityState) -> &mut EntityState {
        let key = state.entity_key;
        if let Some(&slot) = self.index.get(&key) {
            let p = (slot as usize) / PAGE_SIZE;
            let i = (slot as usize) % PAGE_SIZE;
            self.pages[p][i] = state;
            return &mut self.pages[p][i];
        }
        let slot = if let Some(free) = self.free_slots.pop() {
            let p = (free as usize) / PAGE_SIZE;
            let i = (free as usize) % PAGE_SIZE;
            self.pages[p][i] = state;
            free
        } else {
            if self.pages.last().is_none_or(|p| p.len() == PAGE_SIZE) {
                self.pages.push(Vec::with_capacity(PAGE_SIZE));
            }
            let p_idx = self.pages.len() - 1;
            let i_idx = self.pages[p_idx].len();
            self.pages[p_idx].push(state);
            ((p_idx * PAGE_SIZE) + i_idx) as u32
        };
        self.index.insert(key, slot);
        self.live_count += 1;
        let p = (slot as usize) / PAGE_SIZE;
        let i = (slot as usize) % PAGE_SIZE;
        &mut self.pages[p][i]
    }

    fn remove(&mut self, key: u128) -> Option<EntityState> {
        let slot = self.index.remove(&key)?;
        let p = (slot as usize) / PAGE_SIZE;
        let i = (slot as usize) % PAGE_SIZE;
        self.live_count = self.live_count.saturating_sub(1);
        self.free_slots.push(slot);
        let placeholder = EntityState::new(0, 1, 1, 1.0);
        let removed = std::mem::replace(&mut self.pages[p][i], placeholder);
        Some(removed)
    }

    /// Collects all live entities belonging to `shard_id`.
    #[cfg(not(target_arch = "wasm32"))]
    fn collect_shard(&self, shard_id: u8) -> Vec<EntityState> {
        let mut out = Vec::new();
        for (&key, &slot) in &self.index {
            if shard_for_key(key) == shard_id {
                let p = (slot as usize) / PAGE_SIZE;
                let i = (slot as usize) % PAGE_SIZE;
                if let Some(e) = self.pages.get(p).and_then(|pg| pg.get(i)) {
                    out.push(e.clone());
                }
            }
        }
        out
    }

    /// Finds the least-recently-used `count` entity keys via bounded top-K scan (`count <= 65`).
    fn oldest_keys(&self, count: usize) -> Vec<u128> {
        if count == 0 {
            return Vec::new();
        }
        let mut best: Vec<(u64, u128)> = Vec::with_capacity(count.min(self.live_count) + 1);
        for (&key, &slot) in &self.index {
            let p = (slot as usize) / PAGE_SIZE;
            let i = (slot as usize) % PAGE_SIZE;
            let Some(e) = self.pages.get(p).and_then(|pg| pg.get(i)) else {
                continue;
            };
            let tick = e.last_access_tick;
            if best.len() < count || best.last().is_some_and(|&(max_t, _)| tick < max_t) {
                let mut pos = best.len();
                while pos > 0 && best[pos - 1].0 > tick {
                    pos -= 1;
                }
                best.insert(pos, (tick, key));
                if best.len() > count {
                    best.pop();
                }
            }
        }
        best.into_iter().map(|(_, k)| k).collect()
    }
}

/// Embedded online consequence-learning and action-value critic engine.
pub struct Engine {
    cfg: EngineConfig,
    encoder: CrossFeatureEncoder,
    prior: GlobalPrior,
    domain_vetoes: DomainVetoPool,
    arena: EntityArena,
    loaded_shards: HashSet<u8>,
    dirty_shards: HashSet<u8>,
    pending_traces: HashMap<u64, PendingTrace>,
    ope: OpeStore,
    #[cfg(not(target_arch = "wasm32"))]
    storage: Option<StoragePaths>,
    #[cfg(not(target_arch = "wasm32"))]
    checkpoint_gen: u64,
    #[cfg(not(target_arch = "wasm32"))]
    wal_offset: u64,
    #[cfg(not(target_arch = "wasm32"))]
    wal_records_since_ckpt: usize,
    #[cfg(not(target_arch = "wasm32"))]
    wal_file: Option<File>,
    #[cfg(not(target_arch = "wasm32"))]
    wal_unsynced_writes: usize,
    next_trace_id: u64,
    access_clock: u64,
    total_decisions: u64,
    total_outcomes: u64,
    evicted_pending_traces: u64,
    /// Optional synthetic wall-clock override for deterministic TTL / testing.
    clock_override_unix_s: Option<u64>,
}

impl Engine {
    /// Creates an in-memory engine (zero filesystem I/O, ideal for simulations, WASM, and unit tests).
    pub fn in_memory(cfg: EngineConfig) -> Result<Self> {
        cfg.validate()?;
        let encoder = CrossFeatureEncoder::new(cfg.d_model, cfg.disable_cross_features);
        let prior = GlobalPrior::new(cfg.d_model, cfg.rank_r, cfg.lambda_prior_global);
        Ok(Self {
            ope: OpeStore::new(cfg.max_ope_samples),
            cfg,
            encoder,
            prior,
            domain_vetoes: DomainVetoPool::new(),
            arena: EntityArena::new(),
            loaded_shards: HashSet::new(),
            dirty_shards: HashSet::new(),
            pending_traces: HashMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            storage: None,
            #[cfg(not(target_arch = "wasm32"))]
            checkpoint_gen: 0,
            #[cfg(not(target_arch = "wasm32"))]
            wal_offset: 0,
            #[cfg(not(target_arch = "wasm32"))]
            wal_records_since_ckpt: 0,
            #[cfg(not(target_arch = "wasm32"))]
            wal_file: None,
            #[cfg(not(target_arch = "wasm32"))]
            wal_unsynced_writes: 0,
            next_trace_id: 1,
            access_clock: 0,
            total_decisions: 0,
            total_outcomes: 0,
            evicted_pending_traces: 0,
            clock_override_unix_s: None,
        })
    }

    /// Opens or initializes a persistent 256-sharded engine at `state_dir`.
    ///
    /// Lazily loads only `global.bsnp` and uncheckpointed `journal.bwal` records so cold CLI
    /// startup stays under a few milliseconds even with 10,000+ stored entities.
    /// Returns `BasalError::ConfigMismatch` without modifying disk files if `d_model` or `rank_r`
    /// disagree with the stored database.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open<P: AsRef<Path>>(state_dir: P, cfg: EngineConfig) -> Result<Self> {
        cfg.validate()?;
        let root = state_dir.as_ref();
        let _lock = FileLockGuard::acquire(root, cfg.lock_timeout_ms)?;
        let paths = StoragePaths::new(root);

        let mut engine = Self::in_memory(cfg.clone())?;
        engine.storage = Some(paths.clone());

        engine.reload_from_disk_locked(&paths)?;
        Ok(engine)
    }

    /// Sets an explicit synthetic unix timestamp (seconds) for deterministic TTL tests.
    pub fn set_clock_unix_s(&mut self, unix_s: Option<u64>) {
        self.clock_override_unix_s = unix_s;
    }

    #[inline]
    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    #[inline]
    fn now_unix_s(&self) -> u64 {
        if let Some(t) = self.clock_override_unix_s {
            return t;
        }
        #[cfg(target_arch = "wasm32")]
        {
            1_767_000_000_u64.saturating_add(self.total_decisions)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        }
    }

    #[inline]
    fn now_unix_ms(&self) -> u64 {
        if let Some(t) = self.clock_override_unix_s {
            return t.saturating_mul(1_000);
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.now_unix_s().saturating_mul(1_000)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0)
        }
    }

    /// Loads `global.bsnp`, `pending.bsnp`, and replays `journal.bwal` (caller must hold `basal.lock`).
    #[cfg(not(target_arch = "wasm32"))]
    fn reload_from_disk_locked(&mut self, paths: &StoragePaths) -> Result<()> {
        self.arena.clear();
        self.loaded_shards.clear();
        self.dirty_shards.clear();
        self.pending_traces.clear();
        self.wal_records_since_ckpt = 0;
        self.wal_file = None;
        self.wal_unsynced_writes = 0;

        if let Some(snap) = read_global_snapshot(paths, &self.cfg)? {
            self.checkpoint_gen = snap.checkpoint_gen;
            self.next_trace_id = snap.next_trace_id.max(1);
            self.prior = snap.prior;
            self.domain_vetoes = snap.domain_vetoes;
        } else {
            self.checkpoint_gen = 0;
            self.next_trace_id = 1;
            self.prior = GlobalPrior::new(
                self.cfg.d_model,
                self.cfg.rank_r,
                self.cfg.lambda_prior_global,
            );
            self.domain_vetoes = DomainVetoPool::new();
        }

        for trace in read_pending_snapshot(paths, &self.cfg)? {
            if trace.trace_id >= self.next_trace_id {
                self.next_trace_id = trace.trace_id.saturating_add(1);
            }
            self.pending_traces.insert(trace.trace_id, trace);
        }
        let now_s = self.now_unix_s();
        self.enforce_pending_trace_cap(now_s);

        // Load checkpointed OPE ring BEFORE replaying uncheckpointed WAL records
        // so OPE history survives auto-checkpoints, flush(), and process restarts cleanly.
        self.ope.load_samples(read_ope_snapshot(paths, &self.cfg)?);

        let wal_gen = init_or_verify_wal(paths, &self.cfg, self.checkpoint_gen)?;
        let (_, end_off, records) =
            replay_wal_from(paths, &self.cfg, crate::storage::BWAL_HEADER_LEN, true)?;
        self.checkpoint_gen = self.checkpoint_gen.max(wal_gen);
        self.wal_offset = end_off;
        for rec in records {
            self.apply_wal_record_in_memory(rec)?;
        }
        Ok(())
    }

    /// Syncs any records appended to `journal.bwal` by sibling processes while holding `basal.lock`.
    #[cfg(not(target_arch = "wasm32"))]
    fn catch_up_locked(&mut self, paths: &StoragePaths) -> Result<()> {
        let disk_gen = read_global_checkpoint_gen(paths, &self.cfg)?;
        if disk_gen != self.checkpoint_gen {
            self.reload_from_disk_locked(paths)?;
            return Ok(());
        }
        let (wal_gen, end_off, records) =
            replay_wal_from(paths, &self.cfg, self.wal_offset, false)?;
        if wal_gen != self.checkpoint_gen || end_off < self.wal_offset {
            self.reload_from_disk_locked(paths)?;
            return Ok(());
        }
        if !records.is_empty() {
            // Another process appended to WAL; reopen append handle cleanly if needed.
            self.wal_file = None;
        }
        self.wal_offset = end_off;
        for rec in records {
            self.apply_wal_record_in_memory(rec)?;
        }
        Ok(())
    }

    /// Synchronizes any WAL or snapshot updates written by sibling processes (e.g. CLI + HTTP).
    pub fn sync_from_disk(&mut self) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(paths) = self.storage.clone() {
            let _lock = FileLockGuard::acquire(&paths.root, self.cfg.lock_timeout_ms)?;
            self.catch_up_locked(&paths)?;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn append_wal_locked(&mut self, paths: &StoragePaths, record: &WalRecord) -> Result<()> {
        let do_sync = if self.cfg.wal_sync_every > 0 {
            self.wal_unsynced_writes += 1;
            if self.wal_unsynced_writes >= self.cfg.wal_sync_every {
                self.wal_unsynced_writes = 0;
                true
            } else {
                false
            }
        } else {
            false
        };
        self.wal_offset = append_wal_record_cached(paths, &mut self.wal_file, record, do_sync)?;
        self.wal_records_since_ckpt += 1;
        self.maybe_auto_checkpoint_locked(paths)
    }

    /// Enforces the hard `max_pending_traces` cap by pruning TTL-expired traces first and then
    /// evicting the oldest ~10% batch by lowest `trace_id`.
    fn enforce_pending_trace_cap(&mut self, now_s: u64) {
        if self.pending_traces.len() <= self.cfg.max_pending_traces {
            return;
        }
        let ttl = self.cfg.pending_trace_ttl_secs;
        let before_ttl = self.pending_traces.len();
        self.pending_traces
            .retain(|_, t| now_s.saturating_sub(t.created_unix_s) <= ttl);
        let expired = before_ttl.saturating_sub(self.pending_traces.len());
        self.evicted_pending_traces = self.evicted_pending_traces.saturating_add(expired as u64);

        if self.pending_traces.len() <= self.cfg.max_pending_traces {
            return;
        }
        let batch = (self.cfg.max_pending_traces / 10).max(1);
        let target_len = self.cfg.max_pending_traces.saturating_sub(batch);
        let evict_n = self.pending_traces.len().saturating_sub(target_len);
        if evict_n == 0 {
            return;
        }
        // Monotonic trace_id bisection avoids extra Vec allocations and sorting monomorphizations.
        let mut lo = u64::MAX;
        let mut hi = 0_u64;
        for &k in self.pending_traces.keys() {
            if k < lo {
                lo = k;
            }
            if k > hi {
                hi = k;
            }
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cnt = self.pending_traces.keys().filter(|&&k| k <= mid).count();
            if cnt >= evict_n {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let cutoff = lo;
        let before = self.pending_traces.len();
        self.pending_traces.retain(|&k, _| k > cutoff);
        self.evicted_pending_traces = self
            .evicted_pending_traces
            .saturating_add(before.saturating_sub(self.pending_traces.len()) as u64);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn apply_wal_record_in_memory(&mut self, rec: WalRecord) -> Result<()> {
        self.wal_records_since_ckpt += 1;
        match rec {
            WalRecord::DecideTrace(trace) => {
                if trace.trace_id >= self.next_trace_id {
                    self.next_trace_id = trace.trace_id.saturating_add(1);
                }
                let entity_key = trace.entity_key;
                let has_ep = (trace.flags & PendingTrace::FLAG_HAS_EPISODE) != 0;
                let ep_hash = trace.episode_hash;
                let act_hash = trace.action_hash;
                let ts_ms = trace.created_unix_s.saturating_mul(1_000);
                let q_exec = trace.q_hat_executed;
                let mut phi = [0.0_f32; MAX_D_MODEL];
                trace.dequantize_into(&mut phi[..self.cfg.d_model]);
                let trace_id = trace.trace_id;
                let created_s = trace.created_unix_s;
                self.pending_traces.insert(trace_id, trace);
                self.enforce_pending_trace_cap(created_s);
                self.ensure_entity_loaded_key(entity_key)?;
                if let Some(e) = self.arena.get_mut(entity_key) {
                    e.decisions = e.decisions.saturating_add(1);
                    if has_ep {
                        e.push_trace(
                            &phi[..self.cfg.d_model],
                            trace_id,
                            ep_hash,
                            act_hash,
                            ts_ms,
                            q_exec,
                        );
                    }
                    e.dirty = true;
                }
                self.dirty_shards.insert(shard_for_key(entity_key));
                self.total_decisions = self.total_decisions.saturating_add(1);
            }
            WalRecord::Outcome {
                trace_id,
                reward,
                terminal,
                catastrophic,
                error_sig,
                now_unix_s,
            } => {
                let _ = self.apply_outcome_in_memory(OutcomeInput {
                    trace_id,
                    reward,
                    terminal,
                    catastrophic,
                    error_sig,
                    now_unix_s: Some(now_unix_s),
                })?;
            }
            WalRecord::BumpVersion { entity_key } => {
                self.apply_bump_version_in_memory(entity_key)?;
            }
        }
        Ok(())
    }

    /// Ensures `entity_key` is present in hot RAM, lazily loading only its single shard if needed.
    fn ensure_entity_loaded_key(&mut self, entity_key: u128) -> Result<()> {
        if self.arena.contains(entity_key) {
            return Ok(());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(paths) = self.storage.clone() {
            let shard_id = shard_for_key(entity_key);
            if !self.loaded_shards.contains(&shard_id) {
                let shard_entities = read_shard(&paths, shard_id, &self.cfg)?;
                for e in shard_entities {
                    if !self.arena.contains(e.entity_key) {
                        self.arena.insert(e);
                    }
                }
                self.loaded_shards.insert(shard_id);
            } else {
                // Shard was loaded before, but this specific entity might have been LRU-evicted
                // into the cold shard file on disk.
                let shard_entities = read_shard(&paths, shard_id, &self.cfg)?;
                for e in shard_entities {
                    if e.entity_key == entity_key {
                        self.arena.insert(e);
                        break;
                    }
                }
            }
        }
        if !self.arena.contains(entity_key) {
            let mut fresh = EntityState::new(
                entity_key,
                self.cfg.d_model,
                self.cfg.rank_r,
                self.cfg.lambda_prior_entity,
            );
            fresh.seen_drift_epoch = self.prior.drift_epoch as u16;
            self.arena.insert(fresh);
            self.prior.observed_entities = self.prior.observed_entities.saturating_add(1);
        }
        self.maybe_evict_cold(entity_key)?;
        Ok(())
    }

    /// Evicts least-recently-used entities to cold shard files whenever `hot_entities > max_hot_entities`.
    fn maybe_evict_cold(&mut self, protect_key: u128) -> Result<()> {
        if self.arena.len() <= self.cfg.max_hot_entities {
            return Ok(());
        }
        let excess = self.arena.len() - self.cfg.max_hot_entities;
        let evict_batch = excess.clamp(1, 64);
        let victims = self.arena.oldest_keys(evict_batch + 1);

        let mut affected_shards: HashSet<u8> = HashSet::new();
        let mut evicted_by_shard: HashMap<u8, Vec<EntityState>> = HashMap::new();
        for key in victims {
            if key == protect_key {
                continue;
            }
            if let Some(ent) = self.arena.remove(key) {
                let s = shard_for_key(key);
                affected_shards.insert(s);
                evicted_by_shard.entry(s).or_default().push(ent);
            }
            if self.arena.len() <= self.cfg.max_hot_entities {
                break;
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(paths) = self.storage.clone() {
            for shard_id in affected_shards {
                let mut merged: HashMap<u128, EntityState> = HashMap::new();
                for disk_ent in read_shard(&paths, shard_id, &self.cfg)? {
                    merged.insert(disk_ent.entity_key, disk_ent);
                }
                for hot_ent in self.arena.collect_shard(shard_id) {
                    merged.insert(hot_ent.entity_key, hot_ent);
                }
                if let Some(evicted) = evicted_by_shard.remove(&shard_id) {
                    for ent in evicted {
                        merged.insert(ent.entity_key, ent);
                    }
                }
                let list: Vec<EntityState> = merged.into_values().collect();
                write_shard(&paths, shard_id, &self.cfg, &list)?;
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (affected_shards, evicted_by_shard);
        Ok(())
    }

    /// Evaluates candidate actions for `entity_id` in `context` and returns an honest
    /// `Pass`, `Steer`, or `Veto` decision with exact propensity and diagnostics.
    pub fn decide(
        &mut self,
        entity_id: &str,
        context: &ContextInput<'_>,
        candidates: &[ActionCandidate<'_>],
        proposed_idx: Option<usize>,
        episode_id: Option<&str>,
    ) -> Result<Decision> {
        if candidates.is_empty() {
            return Err(BasalError::InvalidInput(
                "candidates must contain at least one action".into(),
            ));
        }
        let prop_idx = proposed_idx.unwrap_or(0);
        if prop_idx >= candidates.len() {
            return Err(BasalError::InvalidInput(format!(
                "proposed_idx {prop_idx} out of range for {} candidates",
                candidates.len()
            )));
        }

        // Acquire lock if persistent so concurrent writers never lose updates.
        #[cfg(not(target_arch = "wasm32"))]
        let _lock = if let Some(paths) = self.storage.clone() {
            let guard = FileLockGuard::acquire(&paths.root, self.cfg.lock_timeout_ms)?;
            self.catch_up_locked(&paths)?;
            Some(guard)
        } else {
            None
        };

        let encoded = self.encoder.encode_context(context)?;
        let entity_key = entity_key_128(entity_id);
        let now_s = self.now_unix_s();
        let now_ms = self.now_unix_ms();

        self.ensure_entity_loaded_key(entity_key)?;
        self.access_clock = self.access_clock.wrapping_add(1);
        let tick = self.access_clock;

        let d = self.cfg.d_model;
        let r = self.cfg.rank_r;

        // Precompute Cholesky factors of global and entity Woodbury matrices ONCE per decide().
        let global_cache = if self.cfg.disable_hierarchy {
            None
        } else {
            Some(WoodburyCache::build(
                &self.prior.diag_d,
                &self.prior.low_rank_u,
                d,
                r,
            ))
        };

        let (entity_cache, entity_version, entity_diag, entity_u, combined_theta, veto_flags) = {
            let ent = self
                .arena
                .get_mut(entity_key)
                .ok_or_else(|| BasalError::CorruptedData("missing loaded entity".into()))?;
            // If a population-wide regime shift was detected since this entity last acted,
            // gently relax its stale personal delta & precision once so it re-adapts rapidly.
            let cur_epoch = self.prior.drift_epoch as u16;
            if !self.cfg.disable_hierarchy && ent.seen_drift_epoch != cur_epoch {
                let (dt_m, dd_m, lu_m) = ent.split_params_mut();
                for w in dt_m.iter_mut() {
                    *w *= 0.45;
                }
                for di in dd_m.iter_mut() {
                    *di = (*di * 0.35 + 0.65 * self.cfg.lambda_prior_entity)
                        .max(self.cfg.lambda_min);
                }
                for ui in lu_m.iter_mut() {
                    *ui *= 0.50;
                }
                ent.seen_drift_epoch = cur_epoch;
                ent.dirty = true;
            }
            ent.last_access_tick = tick;
            ent.decisions = ent.decisions.saturating_add(1);

            let e_cache = WoodburyCache::build(ent.diag_d(), ent.low_rank_u(), d, r);
            let mut theta = [0.0_f32; MAX_D_MODEL];
            let dt = ent.delta_theta();
            if self.cfg.disable_hierarchy {
                theta[..d].copy_from_slice(&dt[..d]);
            } else {
                for i in 0..d {
                    theta[i] = self.prior.theta[i] + dt[i];
                }
            }

            let mut v_flags = Vec::with_capacity(candidates.len());
            for cand in candidates {
                let act_hash = fnv1a_64(cand.action_id.as_bytes());
                let ent_veto = entity_is_vetoed(
                    &mut ent.veto_slots,
                    act_hash,
                    encoded.ternary_pos,
                    encoded.ternary_neg,
                    ent.context_version,
                    now_s,
                    self.cfg.veto_similarity_threshold,
                )
                .is_some();
                let dom_veto = self.domain_vetoes.is_vetoed(
                    act_hash,
                    encoded.ternary_pos,
                    encoded.ternary_neg,
                    now_s,
                    ent.last_bump_tick,
                    self.cfg.veto_similarity_threshold,
                );
                v_flags.push(ent_veto || dom_veto);
            }

            let mut diag_copy = [0.0_f32; MAX_D_MODEL];
            diag_copy[..d].copy_from_slice(ent.diag_d());
            let mut u_copy = [0.0_f32; MAX_RANK_R * MAX_D_MODEL];
            u_copy[..(r * d)].copy_from_slice(ent.low_rank_u());

            (e_cache, ent.context_version, diag_copy, u_copy, theta, v_flags)
        };

        // Evaluate every candidate with exact hierarchical Q and Woodbury variance.
        let k = candidates.len();
        let mut phis: Vec<[f32; MAX_D_MODEL]> = Vec::with_capacity(k);
        let mut evals: Vec<CandidateEval> = Vec::with_capacity(k);

        for (idx, cand) in candidates.iter().enumerate() {
            let mut phi = [0.0_f32; MAX_D_MODEL];
            self.encoder.encode_pair(&encoded, cand, &mut phi[..d]);

            let raw_q = dot(&combined_theta[..d], &phi[..d]);
            let q_hat = raw_q.clamp(self.cfg.reward_min, self.cfg.reward_max);

            let var_e = entity_cache.quad_form(&entity_diag[..d], &entity_u[..(r * d)], &phi[..d], d);
            let var_g = match &global_cache {
                Some(gc) => gc.quad_form(&self.prior.diag_d, &self.prior.low_rank_u, &phi[..d], d),
                None => 0.0,
            };
            let phi_norm_sq = norm_sq(&phi[..d]);
            let sigma = hierarchical_normal_var(
                var_e,
                var_g,
                phi_norm_sq,
                self.cfg.tau_het_sq,
                self.cfg.disable_hierarchy,
            )
            .max(1e-9)
            .sqrt();
            let lcb = q_hat - self.cfg.alpha_lcb * sigma;
            let ucb = q_hat + self.cfg.alpha_ucb * sigma;

            phis.push(phi);
            evals.push(CandidateEval {
                action_id: cand.action_id.to_string(),
                q_hat,
                sigma,
                lcb,
                ucb,
                is_vetoed: veto_flags[idx],
            });
        }

        // Collect safe (non-vetoed) candidate indices and pick conservative best a* = argmax LCB.
        let mut safe_indices: Vec<usize> = Vec::with_capacity(k);
        for (i, ev) in evals.iter().enumerate() {
            if !ev.is_vetoed {
                safe_indices.push(i);
            }
        }

        let best_safe_idx = safe_indices.iter().copied().max_by(|&a, &b| {
            evals[a]
                .lcb
                .total_cmp(&evals[b].lcb)
                .then_with(|| evals[a].q_hat.total_cmp(&evals[b].q_hat))
        });

        let prop_vetoed = evals[prop_idx].is_vetoed;
        let (mode, reason, recommended_idx, sigma_diff) = if prop_vetoed {
            if let Some(best_idx) = best_safe_idx {
                let sd = compute_diff_sigma(
                    &phis[best_idx][..d],
                    &phis[prop_idx][..d],
                    &entity_cache,
                    &entity_diag[..d],
                    &entity_u[..(r * d)],
                    global_cache.as_ref(),
                    &self.prior.diag_d,
                    &self.prior.low_rank_u,
                    self.cfg.tau_het_sq,
                    self.cfg.disable_hierarchy,
                    d,
                );
                (DecisionMode::Steer, SteerReason::PrecedentVeto, best_idx, sd)
            } else {
                (DecisionMode::Veto, SteerReason::PrecedentVeto, prop_idx, 0.0)
            }
        } else if let Some(best_idx) = best_safe_idx {
            if best_idx == prop_idx {
                (DecisionMode::Pass, SteerReason::None, prop_idx, 0.0)
            } else {
                // Exact pairwise difference variance:
                // sigma_diff = sqrt(hierarchical_var(phi* - phi_prop))
                let sd = compute_diff_sigma(
                    &phis[best_idx][..d],
                    &phis[prop_idx][..d],
                    &entity_cache,
                    &entity_diag[..d],
                    &entity_u[..(r * d)],
                    global_cache.as_ref(),
                    &self.prior.diag_d,
                    &self.prior.low_rank_u,
                    self.cfg.tau_het_sq,
                    self.cfg.disable_hierarchy,
                    d,
                );
                let advantage = evals[best_idx].q_hat - evals[prop_idx].q_hat;
                if advantage > self.cfg.z_alpha * sd + self.cfg.min_advantage_margin {
                    (
                        DecisionMode::Steer,
                        SteerReason::StatisticalAdvantage,
                        best_idx,
                        sd,
                    )
                } else {
                    (DecisionMode::Pass, SteerReason::None, prop_idx, sd)
                }
            }
        } else {
            (DecisionMode::Pass, SteerReason::None, prop_idx, 0.0)
        };

        // Allocate deterministic trace_id and perform Boltzmann-UCB exploration with positivity
        // floor over safe actions, logging the exact analytical behavior propensity pi_b(a|s).
        let trace_id = self.next_trace_id;
        self.next_trace_id = self.next_trace_id.saturating_add(1);

        let k_safe = safe_indices.len();
        let eps = self.cfg.epsilon_explore;
        let (executed_idx, propensity, explored) =
            if mode != DecisionMode::Veto && eps > 0.0 && k_safe >= 2 {
                const UCB_BETA: f32 = 1.25;
                const TAU_EXP: f32 = 0.30;
                const GAMMA_FLOOR: f32 = 0.28;

                let mut u_scores = Vec::with_capacity(k_safe);
                let mut u_max = f32::NEG_INFINITY;
                for &idx in &safe_indices {
                    let u = evals[idx].q_hat + UCB_BETA * evals[idx].sigma;
                    if u > u_max {
                        u_max = u;
                    }
                    u_scores.push(u);
                }
                let mut exp_w = Vec::with_capacity(k_safe);
                let mut sum_w = 0.0_f32;
                for &u in &u_scores {
                    let w = ((u - u_max) / TAU_EXP).clamp(-40.0, 0.0).exp();
                    exp_w.push(w);
                    sum_w += w;
                }
                let inv_sum = if sum_w > 0.0 { 1.0 / sum_w } else { 1.0 / (k_safe as f32) };
                let floor_share = GAMMA_FLOOR / (k_safe as f32);
                let mut q_probs = Vec::with_capacity(k_safe);
                for &w in &exp_w {
                    q_probs.push((1.0 - GAMMA_FLOOR) * (w * inv_sum) + floor_share);
                }

                // When steering away from a non-vetoed baseline, reserve a fixed baseline audit
                // share inside `epsilon_explore` so `AuditOPE` never suffers `ESS_0` collapse
                // under high steer rates (propensity remains exact and vetoed actions stay at 0).
                const PROP_AUDIT_SHARE: f32 = 0.25;
                if mode == DecisionMode::Steer
                    && !prop_vetoed
                    && let Some(prop_pos) = safe_indices.iter().position(|&idx| idx == prop_idx)
                {
                    for (pos, prob) in q_probs.iter_mut().enumerate() {
                        if pos == prop_pos {
                            *prob = PROP_AUDIT_SHARE + (1.0 - PROP_AUDIT_SHARE) * (*prob);
                        } else {
                            *prob *= 1.0 - PROP_AUDIT_SHARE;
                        }
                    }
                }

                let u_draw = uniform_f32(mix64(trace_id ^ 0x4b1d_7e23_9c05_11a7));
                let chosen = if u_draw < eps {
                    let u_cat = uniform_f32(mix64(trace_id ^ 0x8d2a_55f1_3310_4e9b));
                    let mut cdf = 0.0_f32;
                    let mut picked = safe_indices[k_safe - 1];
                    for (pos, &prob) in q_probs.iter().enumerate() {
                        cdf += prob;
                        if u_cat < cdf {
                            picked = safe_indices[pos];
                            break;
                        }
                    }
                    picked
                } else {
                    recommended_idx
                };

                let q_exec = safe_indices
                    .iter()
                    .position(|&idx| idx == chosen)
                    .map_or(floor_share, |pos| q_probs[pos]);
                let p = if chosen == recommended_idx {
                    (1.0 - eps) + eps * q_exec
                } else {
                    eps * q_exec
                };
                (chosen, p, chosen != recommended_idx)
            } else {
                (recommended_idx, 1.0_f32, false)
            };

        let ep_hash = episode_id.map_or(0, |ep| fnv1a_64(ep.as_bytes()));
        let exec_act_hash = fnv1a_64(candidates[executed_idx].action_id.as_bytes());
        let mut flags = 0_u8;
        if executed_idx == recommended_idx {
            flags |= PendingTrace::FLAG_EXEC_IS_REC;
        }
        if executed_idx == prop_idx {
            flags |= PendingTrace::FLAG_EXEC_IS_PROP;
        }
        if recommended_idx == prop_idx {
            flags |= PendingTrace::FLAG_REC_IS_PROP;
        }
        if episode_id.is_some() {
            flags |= PendingTrace::FLAG_HAS_EPISODE;
        }

        let trace = PendingTrace::from_phi(
            &phis[executed_idx][..d],
            trace_id,
            entity_key,
            ep_hash,
            exec_act_hash,
            encoded.ternary_pos,
            encoded.ternary_neg,
            now_s,
            entity_version,
            k_safe as u16,
            flags,
            propensity,
            eps,
            evals[executed_idx].q_hat,
            evals[recommended_idx].q_hat,
            evals[prop_idx].q_hat,
        );

        // Record into entity's episodic trace ring if part of a multi-step episode.
        if episode_id.is_some() {
            if let Some(ent) = self.arena.get_mut(entity_key) {
                ent.push_trace(
                    &phis[executed_idx][..d],
                    trace_id,
                    ep_hash,
                    exec_act_hash,
                    now_ms,
                    evals[executed_idx].q_hat,
                );
                ent.recent_q_ema = 0.8 * ent.recent_q_ema + 0.2 * evals[executed_idx].q_hat;
                ent.dirty = true;
            }
            self.dirty_shards.insert(shard_for_key(entity_key));
        }

        self.pending_traces.insert(trace_id, trace.clone());
        self.enforce_pending_trace_cap(now_s);
        self.total_decisions = self.total_decisions.saturating_add(1);

        // Prune expired pending traces periodically (every 512 decisions).
        if self.total_decisions.is_multiple_of(512) {
            let ttl = self.cfg.pending_trace_ttl_secs;
            let before = self.pending_traces.len();
            self.pending_traces
                .retain(|_, t| now_s.saturating_sub(t.created_unix_s) <= ttl);
            self.evicted_pending_traces = self
                .evicted_pending_traces
                .saturating_add(before.saturating_sub(self.pending_traces.len()) as u64);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(paths) = self.storage.clone() {
            self.append_wal_locked(&paths, &WalRecord::DecideTrace(trace))?;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = trace;

        Ok(Decision {
            trace_id,
            mode,
            reason,
            recommended_idx,
            executed_idx,
            proposed_idx: prop_idx,
            executed_action_id: candidates[executed_idx].action_id.to_string(),
            recommended_action_id: candidates[recommended_idx].action_id.to_string(),
            propensity,
            explored,
            sigma_diff,
            entity_context_version: entity_version,
            candidates: evals,
        })
    }

    /// Records a delayed or immediate outcome for `input.trace_id`, updating local weights,
    /// global prior, DPLR precision matrices, episodic TD(lambda) traces, vetoes, and OPE logs.
    ///
    /// Returns `Ok(true)` if the trace was found and applied, or `Ok(false)` if unknown/expired.
    pub fn outcome(&mut self, input: OutcomeInput) -> Result<bool> {
        if !input.reward.is_finite() {
            return Err(BasalError::InvalidInput("reward must be finite".into()));
        }
        let now_s = input.now_unix_s.unwrap_or_else(|| self.now_unix_s());
        let normalized = OutcomeInput {
            now_unix_s: Some(now_s),
            ..input
        };

        #[cfg(not(target_arch = "wasm32"))]
        let _lock = if let Some(paths) = self.storage.clone() {
            let guard = FileLockGuard::acquire(&paths.root, self.cfg.lock_timeout_ms)?;
            self.catch_up_locked(&paths)?;
            Some(guard)
        } else {
            None
        };

        let applied = self.apply_outcome_in_memory(normalized)?;

        #[cfg(not(target_arch = "wasm32"))]
        if applied
            && let Some(paths) = self.storage.clone()
        {
            self.append_wal_locked(
                &paths,
                &WalRecord::Outcome {
                    trace_id: normalized.trace_id,
                    reward: normalized.reward,
                    terminal: normalized.terminal,
                    catastrophic: normalized.catastrophic,
                    error_sig: normalized.error_sig,
                    now_unix_s: now_s,
                },
            )?;
        }
        Ok(applied)
    }

    fn apply_outcome_in_memory(&mut self, input: OutcomeInput) -> Result<bool> {
        let Some(trace) = self.pending_traces.remove(&input.trace_id) else {
            return Ok(false);
        };
        let now_s = input.now_unix_s.unwrap_or_else(|| self.now_unix_s());
        let reward = input.reward.clamp(self.cfg.reward_min, self.cfg.reward_max);
        let d = self.cfg.d_model;
        let r = self.cfg.rank_r;

        // Transparently load entity even if its shard was evicted to cold disk storage!
        self.ensure_entity_loaded_key(trace.entity_key)?;
        self.access_clock = self.access_clock.wrapping_add(1);
        let tick = self.access_clock;

        let mut phi = [0.0_f32; MAX_D_MODEL];
        trace.dequantize_into(&mut phi[..d]);

        // Log honest OPE sample using the decision-time propensity and pre-update Q estimates.
        self.ope.push(OpeSample {
            propensity: trace.propensity,
            epsilon_at_decide: trace.epsilon_at_decide,
            num_safe_candidates: trace.num_safe_candidates,
            executed_is_recommended: (trace.flags & PendingTrace::FLAG_EXEC_IS_REC) != 0,
            executed_is_proposed: (trace.flags & PendingTrace::FLAG_EXEC_IS_PROP) != 0,
            recommended_is_proposed: (trace.flags & PendingTrace::FLAG_REC_IS_PROP) != 0,
            reward,
            q_hat_executed: trace.q_hat_executed,
            q_hat_recommended: trace.q_hat_recommended,
            q_hat_proposed: trace.q_hat_proposed,
        });

        let is_episodic = (trace.flags & PendingTrace::FLAG_HAS_EPISODE) != 0;

        // Intermediate zero-reward episodic transitions keep their quantized feature vector in the
        // eligibility trace ring and defer credit assignment until a non-zero or terminal signal,
        // preventing premature zero-bootstrapping from erasing multi-step credit.
        if is_episodic && !input.terminal && !input.catastrophic && reward.abs() < 1e-6 {
            self.total_outcomes = self.total_outcomes.saturating_add(1);
            return Ok(true);
        }

        // Compute current prediction and TD error.
        let (q_cur_val, td_error, effective_beta_e, drift_step_boost, episode_slots) = {
            let ent = self
                .arena
                .get_mut(trace.entity_key)
                .ok_or_else(|| BasalError::CorruptedData("missing loaded entity".into()))?;
            ent.last_access_tick = tick;

            let mut combined = [0.0_f32; MAX_D_MODEL];
            let dt = ent.delta_theta();
            if self.cfg.disable_hierarchy {
                combined[..d].copy_from_slice(&dt[..d]);
            } else {
                for i in 0..d {
                    combined[i] = self.prior.theta[i] + dt[i];
                }
            }
            let q_cur = dot(&combined[..d], &phi[..d]).clamp(self.cfg.reward_min, self.cfg.reward_max);

            // Conservative semi-gradient bootstrap for non-terminal episodic transitions with reward.
            let target = if is_episodic && !input.terminal {
                let bootstrap = ent
                    .recent_q_ema
                    .clamp(self.cfg.reward_min, self.cfg.reward_max);
                (reward + self.cfg.gamma * bootstrap).clamp(self.cfg.reward_min, self.cfg.reward_max)
            } else {
                reward
            };
            let delta = (target - q_cur).clamp(-self.cfg.delta_max, self.cfg.delta_max);

            // Surprise-modulated forgetting (Page-Hinkley / Kalman drift awareness):
            // 1-2 isolated outliers stay below threshold 0.60 (zero flip); 3+ consecutive
            // same-sign errors cross threshold and accelerate forgetting + adaptation.
            ent.td_bias_ema = 0.80 * ent.td_bias_ema + 0.20 * delta;
            ent.td_abs_ema = 0.80 * ent.td_abs_ema + 0.20 * delta.abs();
            let (eff_beta, step_boost) = if self.cfg.beta >= 0.999_999 {
                (1.0_f32, 1.0_f32)
            } else {
                let drift_signal = ent.td_bias_ema.abs();
                if drift_signal > 0.64 {
                    let t = ((drift_signal - 0.64) / 0.28).clamp(0.0, 1.0);
                    let b = self.cfg.beta * (1.0 - t) + self.cfg.beta_drift * t;
                    (b, 1.0 + 5.0 * t)
                } else {
                    (self.cfg.beta, 1.0)
                }
            };

            // Gather active eligibility trace slots for terminal episodic credit assignment.
            let mut ep_list: Vec<(usize, f32)> = Vec::new();
            if is_episodic && input.terminal {
                let mut active: Vec<(usize, u64)> = Vec::new();
                for (idx, meta) in ent.trace_meta.iter().enumerate() {
                    if meta.is_active() && meta.episode_hash == trace.episode_hash {
                        active.push((idx, meta.trace_id));
                    }
                }
                // Sort newest -> oldest (`len <= 8`, tiny insertion sort).
                for i in 1..active.len() {
                    let cur = active[i];
                    let mut j = i;
                    while j > 0 && active[j - 1].1 < cur.1 {
                        active[j] = active[j - 1];
                        j -= 1;
                    }
                    active[j] = cur;
                }
                let gl = self.cfg.gamma * self.cfg.td_lambda;
                let mut w = 1.0_f32;
                for (slot_idx, slot_trace_id) in active {
                    if slot_trace_id != trace.trace_id && w >= 0.02 {
                        ep_list.push((slot_idx, w));
                    }
                    w *= gl;
                }
            }

            (q_cur, delta, eff_beta, step_boost, ep_list)
        };

        let is_catastrophic = input.catastrophic
            || (self.cfg.catastrophic_threshold >= self.cfg.reward_min
                && reward <= self.cfg.catastrophic_threshold);

        // 1. Update local entity DPLR precision and fast delta_theta with shrinkage + trust region.
        let past_global_credit = {
            let ent = self
                .arena
                .get_mut(trace.entity_key)
                .ok_or_else(|| BasalError::CorruptedData("missing loaded entity".into()))?;
            let (delta_theta, diag_d, low_rank_u) = ent.split_params_mut();

            dplr_fd_update(
                diag_d,
                low_rank_u,
                &phi[..d],
                1.0,
                d,
                r,
                effective_beta_e,
                self.cfg.lambda_prior_entity,
                self.cfg.lambda_min,
            );
            let e_cache = WoodburyCache::build(diag_d, low_rank_u, d, r);

            // Build eligibility-weighted gradient direction `e_vec = phi_T + sum_k (gamma*lambda)^k phi_k`.
            let mut e_vec = [0.0_f32; MAX_D_MODEL];
            e_vec[..d].copy_from_slice(&phi[..d]);

            let mut step = [0.0_f32; MAX_D_MODEL];
            e_cache.solve_a_inv(diag_d, low_rank_u, &e_vec[..d], d, &mut step[..d]);

            // Bayesian shrinkage toward global prior + drift relaxation (strictly 0 for 1-2
            // outliers and when beta==1.0) + preconditioned natural step + trust-region.
            let drift_relax = if drift_step_boost > 1.0 {
                let t = ((drift_step_boost - 1.0) / 5.0).clamp(0.0, 1.0);
                1.0 - 0.14 * t
            } else {
                1.0
            };
            let shrink =
                ((1.0 - self.cfg.eta_entity * self.cfg.shrink_mu) * drift_relax).clamp(0.5, 1.0);
            for w in delta_theta.iter_mut() {
                *w *= shrink;
            }
            axpy(
                delta_theta,
                self.cfg.eta_entity * drift_step_boost * td_error,
                &step[..d],
            );
            project_l2_ball(delta_theta, self.cfg.max_delta_norm);

            // Apply backward episodic TD(lambda) credit to earlier steps in the same episode.
            let mut past_updates_for_global: Vec<([f32; MAX_D_MODEL], f32)> = Vec::new();
            if !episode_slots.is_empty() {
                for &(slot_idx, weight_k) in &episode_slots {
                    let mut past_phi = [0.0_f32; MAX_D_MODEL];
                    ent.dequantize_trace(slot_idx, &mut past_phi[..d]);

                    let (dt_m, dd_m, lu_m) = ent.split_params_mut();
                    let q_past = {
                        let mut c = [0.0_f32; MAX_D_MODEL];
                        if self.cfg.disable_hierarchy {
                            c[..d].copy_from_slice(&dt_m[..d]);
                        } else {
                            for i in 0..d {
                                c[i] = self.prior.theta[i] + dt_m[i];
                            }
                        }
                        dot(&c[..d], &past_phi[..d]).clamp(self.cfg.reward_min, self.cfg.reward_max)
                    };
                    let delta_past = (reward - q_past).clamp(-self.cfg.delta_max, self.cfg.delta_max);
                    dplr_fd_update(
                        dd_m,
                        lu_m,
                        &past_phi[..d],
                        weight_k,
                        d,
                        r,
                        effective_beta_e,
                        self.cfg.lambda_prior_entity,
                        self.cfg.lambda_min,
                    );
                    let cache_p = WoodburyCache::build(dd_m, lu_m, d, r);
                    let mut step_p = [0.0_f32; MAX_D_MODEL];
                    cache_p.solve_a_inv(dd_m, lu_m, &past_phi[..d], d, &mut step_p[..d]);
                    axpy(
                        dt_m,
                        self.cfg.eta_entity * weight_k.sqrt() * delta_past,
                        &step_p[..d],
                    );
                    project_l2_ball(dt_m, self.cfg.max_delta_norm);
                    past_updates_for_global.push((past_phi, weight_k));
                }

                // Clear completed episode traces after terminal credit assignment.
                for meta in &mut ent.trace_meta {
                    if meta.episode_hash == trace.episode_hash {
                        meta.clear();
                    }
                }
            }

            // 1-Shot Precedent Veto recording or automatic rehabilitation on positive outcome.
            if is_catastrophic {
                entity_record_veto(
                    &mut ent.veto_slots,
                    &mut ent.veto_head,
                    trace.action_hash,
                    trace.ternary_pos,
                    trace.ternary_neg,
                    ent.context_version,
                    reward,
                    input.error_sig,
                    now_s,
                    self.cfg.veto_ttl_secs,
                    self.cfg.veto_similarity_threshold,
                );
            } else if reward > 0.0 {
                entity_rehabilitate_on_success(
                    &mut ent.veto_slots,
                    trace.action_hash,
                    trace.ternary_pos,
                    trace.ternary_neg,
                    self.cfg.veto_similarity_threshold,
                );
            }

            ent.updates = ent.updates.saturating_add(1);
            ent.dirty = true;
            past_updates_for_global
        };

        // 2. Update shared domain veto pool.
        let entity_hash_64 = trace.entity_key as u64;
        if is_catastrophic {
            self.domain_vetoes.record_catastrophic(
                entity_hash_64,
                trace.action_hash,
                trace.ternary_pos,
                trace.ternary_neg,
                reward,
                input.error_sig,
                now_s,
                tick,
                self.cfg.veto_ttl_secs,
                self.cfg.veto_similarity_threshold,
            );
        } else if reward > 0.0 {
            self.domain_vetoes.record_positive(
                entity_hash_64,
                trace.action_hash,
                trace.ternary_pos,
                trace.ternary_neg,
                self.cfg.veto_similarity_threshold,
            );
        }

        // 3. Slow global prior update with Signed Population Drift CUSUM (independent of hot RAM arena size).
        if !self.cfg.disable_hierarchy {
            let q_global = dot(&self.prior.theta[..d], &phi[..d])
                .clamp(self.cfg.reward_min, self.cfg.reward_max);
            let delta_g = (reward - q_global).clamp(-self.cfg.delta_max, self.cfg.delta_max);

            // Deterministic population scale persisted in GlobalPrior (never tied to arena.len()).
            let n_ent = if self.cfg.global_timescale > 0.0 {
                self.cfg.global_timescale.clamp(1.0, 5_000.0)
            } else {
                (self.prior.observed_entities.max(1) as f32).min(5_000.0)
            };

            // Unbiased Population Page-Hinkley / CUSUM:
            // - `err_ema` is updated UNCONDITIONALLY over all non-explored outcomes (zero selection bias).
            // - `cusum` only accumulates on positive predictions (`q_cur_val > 0.10`) so cold-start or
            //   post-reset `theta ~ 0` on negative baselines can NEVER self-trigger a reset loop.
            let is_recommended_exec = (trace.flags & PendingTrace::FLAG_EXEC_IS_REC) != 0;
            let min_warmup = (n_ent as u64).max(200);
            if self.cfg.beta < 0.999_999
                && !is_catastrophic
                && n_ent > 4.0
                && is_recommended_exec
            {
                self.prior.err_ema = 0.98 * self.prior.err_ema + 0.02 * td_error;
                if self.prior.updates >= min_warmup && self.prior.drift_steps_remaining == 0 {
                    const POP_CUSUM_SLACK: f32 = 0.30;
                    const POP_CUSUM_THRESH: f32 = 12.0;
                    if q_cur_val > 0.10 {
                        let neg_surprise = (-td_error) - POP_CUSUM_SLACK;
                        self.prior.cusum = (self.prior.cusum + neg_surprise).max(0.0);
                    } else {
                        self.prior.cusum = (self.prior.cusum - 0.15).max(0.0);
                    }
                    if self.prior.cusum >= POP_CUSUM_THRESH && self.prior.err_ema < -0.40 {
                        self.prior.cusum = 0.0;
                        self.prior.err_ema = 0.0;
                        self.prior.drift_epoch = self.prior.drift_epoch.wrapping_add(1);
                        self.prior.drift_steps_remaining = (n_ent as u32).clamp(80, 320);
                        // Relax stale global prior & cap over-confident precision so 160..100k
                        // entity fleets honestly raise uncertainty and re-learn rapidly.
                        let d_cap = self.cfg.lambda_prior_global * 2.5;
                        for d_i in &mut self.prior.diag_d[..d] {
                            *d_i = (*d_i * 0.10 + 0.90 * self.cfg.lambda_prior_global)
                                .min(d_cap)
                                .max(self.cfg.lambda_min);
                        }
                        for u_i in &mut self.prior.low_rank_u[..(r * d)] {
                            *u_i *= 0.25;
                        }
                        for w in &mut self.prior.theta[..d] {
                            *w *= 0.25;
                        }
                    }
                }
            }

            let pop_drift_active = self.prior.drift_steps_remaining > 0;
            if pop_drift_active {
                self.prior.drift_steps_remaining =
                    self.prior.drift_steps_remaining.saturating_sub(1);
            }

            let base_g = 1.0 - (1.0 - self.cfg.beta) / n_ent;
            let (beta_g, g_boost, g_relax) = if self.cfg.beta >= 0.999_999 {
                (1.0_f32, 1.0_f32, 1.0_f32)
            } else if pop_drift_active {
                let fast_b = (1.0 - (1.0 - self.cfg.beta_drift) / n_ent.sqrt().max(1.0))
                    .clamp(self.cfg.beta_drift, 0.992);
                (fast_b, 2.5_f32, 0.995_f32)
            } else if drift_step_boost > 1.0 && n_ent <= 4.0 {
                let t = ((drift_step_boost - 1.0) / 5.0).clamp(0.0, 1.0);
                let b = base_g * (1.0 - t) + self.cfg.beta_drift * t;
                (b, 1.0 + 0.45 * (drift_step_boost - 1.0), 1.0 - 0.08 * t)
            } else {
                (base_g, 1.0_f32, 1.0_f32)
            };
            if g_relax < 1.0 {
                for w in &mut self.prior.theta[..d] {
                    *w *= g_relax;
                }
            }
            dplr_fd_update(
                &mut self.prior.diag_d,
                &mut self.prior.low_rank_u,
                &phi[..d],
                1.0,
                d,
                r,
                beta_g,
                self.cfg.lambda_prior_global,
                self.cfg.lambda_min,
            );
            let g_cache =
                WoodburyCache::build(&self.prior.diag_d, &self.prior.low_rank_u, d, r);
            let mut g_step = [0.0_f32; MAX_D_MODEL];
            g_cache.solve_a_inv(
                &self.prior.diag_d,
                &self.prior.low_rank_u,
                &phi[..d],
                d,
                &mut g_step[..d],
            );
            axpy(
                &mut self.prior.theta[..d],
                self.cfg.eta_global * g_boost * delta_g,
                &g_step[..d],
            );
            for (past_phi, weight_k) in past_global_credit {
                let q_gp = dot(&self.prior.theta[..d], &past_phi[..d])
                    .clamp(self.cfg.reward_min, self.cfg.reward_max);
                let dg_p = (reward - q_gp).clamp(-self.cfg.delta_max, self.cfg.delta_max);
                dplr_fd_update(
                    &mut self.prior.diag_d,
                    &mut self.prior.low_rank_u,
                    &past_phi[..d],
                    weight_k,
                    d,
                    r,
                    beta_g,
                    self.cfg.lambda_prior_global,
                    self.cfg.lambda_min,
                );
                let gc_p =
                    WoodburyCache::build(&self.prior.diag_d, &self.prior.low_rank_u, d, r);
                let mut gs_p = [0.0_f32; MAX_D_MODEL];
                gc_p.solve_a_inv(
                    &self.prior.diag_d,
                    &self.prior.low_rank_u,
                    &past_phi[..d],
                    d,
                    &mut gs_p[..d],
                );
                axpy(
                    &mut self.prior.theta[..d],
                    self.cfg.eta_global * weight_k.sqrt() * dg_p,
                    &gs_p[..d],
                );
            }
            project_l2_ball(&mut self.prior.theta[..d], self.cfg.max_global_norm);
            self.prior.updates = self.prior.updates.saturating_add(1);
        }

        self.dirty_shards.insert(shard_for_key(trace.entity_key));
        self.total_outcomes = self.total_outcomes.saturating_add(1);
        Ok(true)
    }

    /// Increments `entity_id`'s context version and immediately rehabilitates all stale 1-shot vetoes.
    pub fn bump_context_version(&mut self, entity_id: &str) -> Result<u32> {
        #[cfg(not(target_arch = "wasm32"))]
        let _lock = if let Some(paths) = self.storage.clone() {
            let guard = FileLockGuard::acquire(&paths.root, self.cfg.lock_timeout_ms)?;
            self.catch_up_locked(&paths)?;
            Some(guard)
        } else {
            None
        };

        let entity_key = entity_key_128(entity_id);
        let new_ver = self.apply_bump_version_in_memory(entity_key)?;

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(paths) = self.storage.clone() {
            self.append_wal_locked(&paths, &WalRecord::BumpVersion { entity_key })?;
        }
        Ok(new_ver)
    }

    fn apply_bump_version_in_memory(&mut self, entity_key: u128) -> Result<u32> {
        self.ensure_entity_loaded_key(entity_key)?;
        self.access_clock = self.access_clock.wrapping_add(1);
        let bump_tick = self.access_clock;
        let ent = self
            .arena
            .get_mut(entity_key)
            .ok_or_else(|| BasalError::CorruptedData("missing loaded entity".into()))?;
        ent.context_version = ent.context_version.saturating_add(1);
        ent.last_bump_tick = bump_tick;
        let new_ver = ent.context_version;
        entity_rehabilitate_on_version_bump(&mut ent.veto_slots, new_ver);
        ent.dirty = true;
        self.dirty_shards.insert(shard_for_key(entity_key));
        Ok(new_ver)
    }

    /// Computes honest SN-Switch-DR Off-Policy Evaluation with positivity and ESS checks.
    pub fn audit_ope(&self) -> OpeReport {
        self.ope
            .audit(self.cfg.min_ope_samples, self.cfg.min_ope_ess)
    }

    /// Returns runtime memory, shard, and activity diagnostics.
    pub fn stats(&self) -> EngineStats {
        let sample_entity = EntityState::new(0, self.cfg.d_model, self.cfg.rank_r, 1.0);
        EngineStats {
            d_model: self.cfg.d_model,
            rank_r: self.cfg.rank_r,
            hot_entities: self.arena.len(),
            loaded_shards: self.loaded_shards.len(),
            pending_traces: self.pending_traces.len(),
            evicted_pending_traces: self.evicted_pending_traces,
            ope_samples: self.ope.len(),
            global_updates: self.prior.updates,
            total_decisions: self.total_decisions,
            total_outcomes: self.total_outcomes,
            entity_footprint_bytes: sample_entity.total_memory_bytes(),
        }
    }

    /// Atomically checkpoints all dirty shards, `global.bsnp`, and `pending.bsnp`, and resets `journal.bwal`.
    pub fn compact(&mut self) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(paths) = self.storage.clone() else {
                return Ok(());
            };
            let _lock = FileLockGuard::acquire(&paths.root, self.cfg.lock_timeout_ms)?;
            self.catch_up_locked(&paths)?;
            self.checkpoint_locked(&paths)
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(())
        }
    }

    /// Alias for `compact()` to flush all state atomically to disk.
    pub fn flush(&mut self) -> Result<()> {
        self.compact()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn maybe_auto_checkpoint_locked(&mut self, paths: &StoragePaths) -> Result<()> {
        if self.cfg.wal_checkpoint_interval > 0
            && self.wal_records_since_ckpt >= self.cfg.wal_checkpoint_interval
        {
            self.checkpoint_locked(paths)?;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn checkpoint_locked(&mut self, paths: &StoragePaths) -> Result<()> {
        let dirty_list: Vec<u8> = self.dirty_shards.iter().copied().collect();
        for shard_id in dirty_list {
            let mut merged: HashMap<u128, EntityState> = HashMap::new();
            for disk_ent in read_shard(paths, shard_id, &self.cfg)? {
                merged.insert(disk_ent.entity_key, disk_ent);
            }
            for hot_ent in self.arena.collect_shard(shard_id) {
                merged.insert(hot_ent.entity_key, hot_ent);
            }
            let list: Vec<EntityState> = merged.into_values().collect();
            write_shard(paths, shard_id, &self.cfg, &list)?;
        }
        self.dirty_shards.clear();

        let now_s = self.now_unix_s();
        let ttl = self.cfg.pending_trace_ttl_secs;
        self.pending_traces
            .retain(|_, t| now_s.saturating_sub(t.created_unix_s) <= ttl);
        let trace_refs: Vec<&PendingTrace> = self.pending_traces.values().collect();
        write_pending_snapshot(paths, &self.cfg, &trace_refs)?;
        write_ope_snapshot(paths, &self.cfg, &self.ope.samples_in_order())?;

        let new_gen = self.checkpoint_gen.saturating_add(1);
        write_global_snapshot(
            paths,
            &self.cfg,
            &GlobalSnapshot {
                checkpoint_gen: new_gen,
                next_trace_id: self.next_trace_id,
                prior: self.prior.clone(),
                domain_vetoes: self.domain_vetoes.clone(),
            },
        )?;
        // Drop cached WAL handle before atomic WAL reset so next append opens the fresh inode.
        self.wal_file = None;
        self.wal_unsynced_writes = 0;
        reset_wal(paths, &self.cfg, new_gen)?;
        self.checkpoint_gen = new_gen;
        self.wal_offset = crate::storage::BWAL_HEADER_LEN;
        self.wal_records_since_ckpt = 0;
        Ok(())
    }
}

/// Exact variance of the hierarchical sum `Q_e(x) = (theta_g + delta_e)^T x` under
/// `delta_e ~ N(0, tau_het_sq * I)`:
///
/// `sigma_eff^2(x) = var_g(x) + (var_e(x) * tau_het_sq * ||x||_2^2) / (var_e(x) + tau_het_sq * ||x||_2^2)`.
///
/// Limits:
/// 1. Empty global + empty entity: strictly >= `var_e(x)` (never underestimates cold uncertainty).
/// 2. Trained global (`var_g -> 0`) + new entity: approaches `<= tau_het_sq * ||x||_2^2`.
/// 3. Trained global + trained entity (`var_e -> 0`): converges to `0`.
#[inline]
fn hierarchical_normal_var(
    var_e: f32,
    var_g: f32,
    x_norm_sq: f32,
    tau_het_sq: f32,
    disable_hierarchy: bool,
) -> f32 {
    let e_var = var_e.max(1e-9);
    if disable_hierarchy {
        return e_var;
    }
    let g_var = var_g.max(0.0);
    let prior_delta_var = (tau_het_sq * x_norm_sq.max(1e-6)).max(1e-9);
    let post_delta_var = (e_var * prior_delta_var) / (e_var + prior_delta_var);
    (g_var + post_delta_var).max(1e-9)
}

/// Computes exact pairwise difference standard deviation via Woodbury identity on `phi_a - phi_b`.
#[allow(clippy::too_many_arguments)]
fn compute_diff_sigma(
    phi_a: &[f32],
    phi_b: &[f32],
    entity_cache: &WoodburyCache,
    entity_diag: &[f32],
    entity_u: &[f32],
    global_cache: Option<&WoodburyCache>,
    global_diag: &[f32],
    global_u: &[f32],
    tau_het_sq: f32,
    disable_hierarchy: bool,
    d: usize,
) -> f32 {
    let mut diff = [0.0_f32; MAX_D_MODEL];
    for i in 0..d {
        diff[i] = phi_a[i] - phi_b[i];
    }
    let var_e = entity_cache.quad_form(entity_diag, entity_u, &diff[..d], d);
    let var_g = match global_cache {
        Some(gc) => gc.quad_form(global_diag, global_u, &diff[..d], d),
        None => 0.0,
    };
    let diff_norm_sq = norm_sq(&diff[..d]);
    hierarchical_normal_var(var_e, var_g, diff_norm_sq, tau_het_sq, disable_hierarchy)
        .max(1e-9)
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xor_context_reversal_test() {
        let cfg = EngineConfig {
            epsilon_explore: 0.0,
            ..Default::default()
        };
        let Ok(mut engine) = Engine::in_memory(cfg) else {
            return;
        };
        let cands = [
            ActionCandidate {
                action_id: "push_hard",
                action_vec: None,
            },
            ActionCandidate {
                action_id: "deload_soft",
                action_vec: None,
            },
        ];
        let fresh = ContextInput {
            state_vec: Some(&[-1.0]),
            ..Default::default()
        };
        let fatigued = ContextInput {
            state_vec: Some(&[1.0]),
            ..Default::default()
        };

        // Train alternating both contexts and both actions.
        for step in 0..40 {
            let (ctx, is_fresh) = if step % 2 == 0 {
                (&fresh, true)
            } else {
                (&fatigued, false)
            };
            let prop = (step / 2) % 2;
            if let Ok(dec) = engine.decide("athlete_1", ctx, &cands, Some(prop), None) {
                let reward = match (is_fresh, dec.executed_action_id.as_str()) {
                    (true, "push_hard") => 1.0,
                    (true, "deload_soft") => -0.3,
                    (false, "push_hard") => -1.0,
                    (false, "deload_soft") => 1.0,
                    _ => 0.0,
                };
                let _ = engine.outcome(OutcomeInput {
                    trace_id: dec.trace_id,
                    reward,
                    terminal: true,
                    catastrophic: false,
                    error_sig: 0,
                    now_unix_s: None,
                });
            }
        }

        // Verify 100% separation even when the wrong action is proposed!
        let d_fresh = engine.decide("athlete_1", &fresh, &cands, Some(1), None);
        let d_fatigued = engine.decide("athlete_1", &fatigued, &cands, Some(0), None);
        assert!(d_fresh.is_ok() && d_fatigued.is_ok());
        if let (Ok(df), Ok(dt)) = (d_fresh, d_fatigued) {
            assert_eq!(df.recommended_action_id, "push_hard");
            assert_eq!(df.mode, DecisionMode::Steer);
            assert_eq!(dt.recommended_action_id, "deload_soft");
            assert_eq!(dt.mode, DecisionMode::Steer);
        }
    }

    #[test]
    fn shifted_threshold_xor_reversal_test() {
        // Both x = +0.10 and x = +0.40 are positive, but optimal action reverses around x = +0.25!
        let cfg = EngineConfig {
            epsilon_explore: 0.0,
            ..EngineConfig::balanced()
        };
        let Ok(mut engine) = Engine::in_memory(cfg) else {
            return;
        };
        let cands = [
            ActionCandidate {
                action_id: "push_hard",
                action_vec: None,
            },
            ActionCandidate {
                action_id: "deload_soft",
                action_vec: None,
            },
        ];
        let xs = [-0.30_f32, 0.10_f32, 0.40_f32, 0.75_f32];
        for step in 0..160_usize {
            let x = xs[step % xs.len()];
            let sv = [x];
            let ctx = ContextInput {
                state_vec: Some(&sv),
                ..Default::default()
            };
            let prop = (step / xs.len()) % 2;
            if let Ok(dec) = engine.decide("athlete_shifted", &ctx, &cands, Some(prop), None) {
                let high_fatigue = x > 0.25;
                let reward = match (high_fatigue, dec.executed_action_id.as_str()) {
                    (false, "push_hard") => 1.0,
                    (false, "deload_soft") => -0.6,
                    (true, "push_hard") => -1.0,
                    (true, "deload_soft") => 1.0,
                    _ => 0.0,
                };
                let _ = engine.outcome(OutcomeInput::simple(dec.trace_id, reward));
            }
        }

        // Verify separation on x = +0.10 (<= +0.25 -> push_hard) vs x = +0.40 (> +0.25 -> deload_soft).
        let low_pos = [0.10_f32];
        let high_pos = [0.40_f32];
        let d_low = engine.decide(
            "athlete_shifted",
            &ContextInput {
                state_vec: Some(&low_pos),
                ..Default::default()
            },
            &cands,
            Some(1),
            None,
        );
        let d_high = engine.decide(
            "athlete_shifted",
            &ContextInput {
                state_vec: Some(&high_pos),
                ..Default::default()
            },
            &cands,
            Some(0),
            None,
        );
        assert!(d_low.is_ok() && d_high.is_ok());
        if let (Ok(dl), Ok(dh)) = (d_low, d_high) {
            assert_eq!(
                dl.recommended_action_id, "push_hard",
                "x=+0.10 (<= +0.25) should pick push_hard, evals={:?}",
                dl.candidates
            );
            assert_eq!(
                dh.recommended_action_id, "deload_soft",
                "x=+0.40 (> +0.25) should pick deload_soft, evals={:?}",
                dh.candidates
            );
        }
    }

    #[test]
    fn memory_footprint_budget_test() {
        let cfg = EngineConfig {
            epsilon_explore: 0.0,
            ..Default::default()
        };
        let Ok(mut engine) = Engine::in_memory(cfg) else {
            return;
        };
        let cands: Vec<ActionCandidate<'_>> = (0..8)
            .map(|i| ActionCandidate {
                action_id: match i {
                    0 => "act_0",
                    1 => "act_1",
                    2 => "act_2",
                    3 => "act_3",
                    4 => "act_4",
                    5 => "act_5",
                    6 => "act_6",
                    _ => "act_7",
                },
                action_vec: None,
            })
            .collect();
        let ctx = ContextInput {
            state_vec: Some(&[0.5, -0.3, 0.8, -0.2]),
            text: Some("route request user_tier_pro"),
            scalars: &[("latency_ms", 42.0)],
        };
        for i in 0..10_000_usize {
            let eid = format!("ent_{i}");
            let _ = engine.decide(&eid, &ctx, &cands, Some(0), None);
        }
        let stats = engine.stats();
        assert_eq!(stats.hot_entities, 10_000);
        assert!(
            stats.entity_footprint_bytes <= 3_584,
            "EntityState footprint {} > 3584 bytes",
            stats.entity_footprint_bytes
        );
    }
}
