//! 1-Shot Precedent Veto with automatic rehabilitation.
//!
//! Blocks only the specific offending `(context, action)` pair after a catastrophic outcome
//! and rehabilitates automatically on context version bump, TTL expiry, or positive outcome.

use crate::features::ternary_cosine;

/// Number of per-entity precedent veto slots (compact ring buffer).
pub const ENTITY_VETO_SLOTS: usize = 16;
/// Maximum number of shared domain-level precedent veto entries.
pub const DOMAIN_VETO_SLOTS: usize = 64;

/// Compact 48-byte precedent veto slot stored inline inside `EntityState`.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct PrecedentVetoSlot {
    pub pos_mask: u64,
    pub neg_mask: u64,
    pub action_hash: u64,
    pub expires_unix_s: u64,
    pub error_sig: u32,
    pub context_version: u32,
    pub worst_reward: f32,
    pub fail_count: u16,
    pub success_count: u16,
}

impl PrecedentVetoSlot {
    /// Returns true if this slot holds an active veto.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.fail_count > 0
    }

    /// Clears this slot completely (used on rehabilitation or expiry).
    #[inline]
    pub fn clear(&mut self) {
        self.fail_count = 0;
        self.expires_unix_s = 0;
        self.worst_reward = 0.0;
    }

    /// Checks whether this slot currently vetoes `(action_hash, pos, neg)` for `entity_version`.
    #[inline]
    pub fn matches(
        &self,
        action_hash: u64,
        pos_mask: u64,
        neg_mask: u64,
        entity_version: u32,
        now_unix_s: u64,
        sim_threshold: f32,
    ) -> bool {
        if !self.is_active() {
            return false;
        }
        if self.action_hash != action_hash {
            return false;
        }
        if self.context_version != entity_version {
            return false;
        }
        if now_unix_s >= self.expires_unix_s {
            return false;
        }
        if (self.pos_mask | self.neg_mask) == 0 && (pos_mask | neg_mask) == 0 {
            return true;
        }
        ternary_cosine(pos_mask, neg_mask, self.pos_mask, self.neg_mask) >= sim_threshold
    }
}

/// Shared domain-level precedent veto entry triggered only after `>= 2` independent entity failures
/// and rehabilitated only after `>= 2` independent entity positive confirmations (or TTL expiry).
#[derive(Debug, Clone, Copy, Default)]
pub struct DomainVetoSlot {
    pub pos_mask: u64,
    pub neg_mask: u64,
    pub action_hash: u64,
    pub expires_unix_s: u64,
    pub armed_tick: u64,
    pub first_entity_hash: u64,
    pub second_entity_hash: u64,
    pub first_pos_entity_hash: u64,
    pub second_pos_entity_hash: u64,
    pub error_sig: u32,
    pub independent_entities: u16,
    pub fail_count: u16,
    pub positive_entities: u16,
    pub positive_count: u16,
    pub worst_reward: f32,
}

impl DomainVetoSlot {
    #[inline]
    pub const fn is_enforced(&self) -> bool {
        self.independent_entities >= 2 && self.fail_count >= 2
    }

    #[inline]
    pub fn matches(
        &self,
        action_hash: u64,
        pos_mask: u64,
        neg_mask: u64,
        now_unix_s: u64,
        entity_last_bump_tick: u64,
        sim_threshold: f32,
    ) -> bool {
        if !self.is_enforced() {
            return false;
        }
        if entity_last_bump_tick >= self.armed_tick && self.armed_tick > 0 {
            return false;
        }
        if self.action_hash != action_hash || now_unix_s >= self.expires_unix_s {
            return false;
        }
        if (self.pos_mask | self.neg_mask) == 0 && (pos_mask | neg_mask) == 0 {
            return true;
        }
        ternary_cosine(pos_mask, neg_mask, self.pos_mask, self.neg_mask) >= sim_threshold
    }
}

/// Pool of domain-level precedent vetoes shared across entities.
#[derive(Debug, Clone)]
pub struct DomainVetoPool {
    pub slots: Vec<DomainVetoSlot>,
    pub head: usize,
}

impl Default for DomainVetoPool {
    fn default() -> Self {
        Self::new()
    }
}

impl DomainVetoPool {
    pub fn new() -> Self {
        Self {
            slots: vec![DomainVetoSlot::default(); DOMAIN_VETO_SLOTS],
            head: 0,
        }
    }

    /// Checks whether any confirmed (`>= 2` independent entities) domain veto matches.
    pub fn is_vetoed(
        &self,
        action_hash: u64,
        pos_mask: u64,
        neg_mask: u64,
        now_unix_s: u64,
        entity_last_bump_tick: u64,
        sim_threshold: f32,
    ) -> bool {
        self.slots.iter().any(|s| {
            s.matches(
                action_hash,
                pos_mask,
                neg_mask,
                now_unix_s,
                entity_last_bump_tick,
                sim_threshold,
            )
        })
    }

    /// Records a catastrophic failure from `entity_hash` into the shared domain pool.
    #[allow(clippy::too_many_arguments)]
    pub fn record_catastrophic(
        &mut self,
        entity_hash: u64,
        action_hash: u64,
        pos_mask: u64,
        neg_mask: u64,
        reward: f32,
        error_sig: u32,
        now_unix_s: u64,
        armed_tick: u64,
        ttl_secs: u64,
        sim_threshold: f32,
    ) {
        let expires = now_unix_s.saturating_add(ttl_secs);
        for slot in &mut self.slots {
            if slot.fail_count > 0
                && slot.action_hash == action_hash
                && now_unix_s < slot.expires_unix_s
                && (((slot.pos_mask | slot.neg_mask) == 0 && (pos_mask | neg_mask) == 0)
                    || ternary_cosine(pos_mask, neg_mask, slot.pos_mask, slot.neg_mask)
                        >= sim_threshold)
            {
                slot.fail_count = slot.fail_count.saturating_add(1);
                slot.expires_unix_s = expires;
                slot.armed_tick = armed_tick;
                if reward < slot.worst_reward {
                    slot.worst_reward = reward;
                }
                if slot.first_entity_hash != entity_hash && slot.second_entity_hash != entity_hash {
                    if slot.second_entity_hash == 0 {
                        slot.second_entity_hash = entity_hash;
                    }
                    slot.independent_entities = slot.independent_entities.saturating_add(1);
                }
                // A fresh catastrophic failure resets partial positive rehabilitation progress.
                slot.first_pos_entity_hash = 0;
                slot.second_pos_entity_hash = 0;
                slot.positive_entities = 0;
                slot.positive_count = 0;
                return;
            }
        }

        let idx = self.head % DOMAIN_VETO_SLOTS;
        self.head = (idx + 1) % DOMAIN_VETO_SLOTS;
        self.slots[idx] = DomainVetoSlot {
            pos_mask,
            neg_mask,
            action_hash,
            expires_unix_s: expires,
            armed_tick,
            first_entity_hash: entity_hash,
            second_entity_hash: 0,
            first_pos_entity_hash: 0,
            second_pos_entity_hash: 0,
            error_sig,
            independent_entities: 1,
            fail_count: 1,
            positive_entities: 0,
            positive_count: 0,
            worst_reward: reward,
        };
    }

    /// Rehabilitates matching domain vetoes only after `>= 2` independent entities confirm success.
    pub fn record_positive(
        &mut self,
        entity_hash: u64,
        action_hash: u64,
        pos_mask: u64,
        neg_mask: u64,
        sim_threshold: f32,
    ) {
        let rehab_thresh = (sim_threshold * 0.85).max(0.5);
        for slot in &mut self.slots {
            if slot.fail_count > 0
                && slot.action_hash == action_hash
                && (((slot.pos_mask | slot.neg_mask) == 0 && (pos_mask | neg_mask) == 0)
                    || ternary_cosine(pos_mask, neg_mask, slot.pos_mask, slot.neg_mask)
                        >= rehab_thresh)
            {
                slot.positive_count = slot.positive_count.saturating_add(1);
                if slot.first_pos_entity_hash == 0 {
                    slot.first_pos_entity_hash = entity_hash;
                    slot.positive_entities = 1;
                } else if slot.first_pos_entity_hash != entity_hash
                    && slot.second_pos_entity_hash != entity_hash
                {
                    if slot.second_pos_entity_hash == 0 {
                        slot.second_pos_entity_hash = entity_hash;
                    }
                    slot.positive_entities = slot.positive_entities.saturating_add(1);
                }
                if slot.positive_entities >= 2 {
                    slot.fail_count = 0;
                    slot.independent_entities = 0;
                    slot.first_pos_entity_hash = 0;
                    slot.second_pos_entity_hash = 0;
                    slot.positive_entities = 0;
                    slot.positive_count = 0;
                }
            }
        }
    }
}

/// Helper operations on a per-entity 16-slot veto ring.
pub fn entity_is_vetoed(
    slots: &mut [PrecedentVetoSlot; ENTITY_VETO_SLOTS],
    action_hash: u64,
    pos_mask: u64,
    neg_mask: u64,
    entity_version: u32,
    now_unix_s: u64,
    sim_threshold: f32,
) -> Option<u32> {
    for slot in slots.iter_mut() {
        if !slot.is_active() {
            continue;
        }
        // Lazy cleanup of stale versions or expired TTL entries.
        if slot.context_version != entity_version || now_unix_s >= slot.expires_unix_s {
            slot.clear();
            continue;
        }
        if slot.matches(
            action_hash,
            pos_mask,
            neg_mask,
            entity_version,
            now_unix_s,
            sim_threshold,
        ) {
            return Some(slot.error_sig);
        }
    }
    None
}

/// Inserts or updates a catastrophic precedent veto slot for an entity.
#[allow(clippy::too_many_arguments)]
pub fn entity_record_veto(
    slots: &mut [PrecedentVetoSlot; ENTITY_VETO_SLOTS],
    head: &mut u8,
    action_hash: u64,
    pos_mask: u64,
    neg_mask: u64,
    entity_version: u32,
    reward: f32,
    error_sig: u32,
    now_unix_s: u64,
    ttl_secs: u64,
    sim_threshold: f32,
) {
    let expires = now_unix_s.saturating_add(ttl_secs);
    for slot in slots.iter_mut() {
        if slot.matches(
            action_hash,
            pos_mask,
            neg_mask,
            entity_version,
            now_unix_s,
            sim_threshold,
        ) {
            slot.fail_count = slot.fail_count.saturating_add(1);
            slot.expires_unix_s = expires;
            if reward < slot.worst_reward {
                slot.worst_reward = reward;
            }
            if error_sig != 0 {
                slot.error_sig = error_sig;
            }
            return;
        }
    }

    let idx = (*head as usize) % ENTITY_VETO_SLOTS;
    *head = ((idx + 1) % ENTITY_VETO_SLOTS) as u8;
    slots[idx] = PrecedentVetoSlot {
        pos_mask,
        neg_mask,
        action_hash,
        expires_unix_s: expires,
        error_sig,
        context_version: entity_version,
        worst_reward: reward,
        fail_count: 1,
        success_count: 0,
    };
}

/// Immediately rehabilitates matching entity veto slots upon a positive outcome (`reward > 0`).
pub fn entity_rehabilitate_on_success(
    slots: &mut [PrecedentVetoSlot; ENTITY_VETO_SLOTS],
    action_hash: u64,
    pos_mask: u64,
    neg_mask: u64,
    sim_threshold: f32,
) -> usize {
    let rehab_thresh = (sim_threshold * 0.85).max(0.5);
    let mut cleared = 0_usize;
    for slot in slots.iter_mut() {
        if !slot.is_active() || slot.action_hash != action_hash {
            continue;
        }
        let matched = ((slot.pos_mask | slot.neg_mask) == 0 && (pos_mask | neg_mask) == 0)
            || ternary_cosine(pos_mask, neg_mask, slot.pos_mask, slot.neg_mask) >= rehab_thresh;
        if matched {
            slot.success_count = slot.success_count.saturating_add(1);
            slot.clear();
            cleared += 1;
        }
    }
    cleared
}

/// Clears all veto slots older than `new_version` (called on `bump_context_version`).
pub fn entity_rehabilitate_on_version_bump(
    slots: &mut [PrecedentVetoSlot; ENTITY_VETO_SLOTS],
    new_version: u32,
) {
    for slot in slots.iter_mut() {
        if slot.is_active() && slot.context_version != new_version {
            slot.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn veto_slot_size_compact() {
        assert_eq!(std::mem::size_of::<PrecedentVetoSlot>(), 48);
    }

    #[test]
    fn veto_triggers_and_rehabilitates_all_three_ways() {
        let mut slots = [PrecedentVetoSlot::default(); ENTITY_VETO_SLOTS];
        let mut head = 0_u8;
        let p = 0x0f0f_0f0f_u64;
        let n = 0xf0f0_0000_u64;

        entity_record_veto(&mut slots, &mut head, 42, p, n, 1, -1.0, 99, 1_000, 60, 0.7);
        assert_eq!(entity_is_vetoed(&mut slots, 42, p, n, 1, 1_010, 0.7), Some(99));
        // Different action is unaffected.
        assert_eq!(entity_is_vetoed(&mut slots, 43, p, n, 1, 1_010, 0.7), None);
        // Way 1: TTL expiry.
        assert_eq!(entity_is_vetoed(&mut slots, 42, p, n, 1, 1_061, 0.7), None);

        // Way 2: version bump.
        entity_record_veto(&mut slots, &mut head, 42, p, n, 1, -1.0, 99, 2_000, 60, 0.7);
        entity_rehabilitate_on_version_bump(&mut slots, 2);
        assert_eq!(entity_is_vetoed(&mut slots, 42, p, n, 2, 2_010, 0.7), None);

        // Way 3: positive outcome.
        entity_record_veto(&mut slots, &mut head, 42, p, n, 2, -1.0, 99, 3_000, 60, 0.7);
        assert_eq!(entity_rehabilitate_on_success(&mut slots, 42, p, n, 0.7), 1);
        assert_eq!(entity_is_vetoed(&mut slots, 42, p, n, 2, 3_010, 0.7), None);
    }
}
