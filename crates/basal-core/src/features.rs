//! Nonlinear `State x Action` cross-feature encoding (`CrossFeatureEncoder`).
//!
//! Supports both dense numeric state vectors and Unicode text + scalar attribute inputs
//! (Cyrillic, Latin, code identifiers, CLI flags, error codes, emoji) with zero external crates.

use crate::config::MAX_TEXT_BYTES;
use crate::error::{BasalError, Result};
use crate::hash::{fnv1a_64, mix64};
use crate::simd::norm_sq;

/// Dimension of the internal dense state sketch produced from text/attributes or numeric input.
pub const STATE_SKETCH_DIM: usize = 32;
/// Number of leading coordinates reserved for intercept and action-specific bias.
pub const D_BIAS: usize = 8;

/// Input context for a decision: either numeric vector, Unicode text + numeric scalars, or both.
#[derive(Debug, Clone, Default)]
pub struct ContextInput<'a> {
    /// Optional dense numeric state vector (e.g. fatigue, latency, user telemetry).
    pub state_vec: Option<&'a [f32]>,
    /// Optional Unicode text (Russian, English, command lines, stack traces, file paths).
    pub text: Option<&'a str>,
    /// Optional named numeric scalars (e.g. `[("retries", 3.0), ("diff_lines", 142.0)]`).
    pub scalars: &'a [(&'a str, f32)],
}

/// Candidate action submitted to `Engine::decide`.
#[derive(Debug, Clone)]
pub struct ActionCandidate<'a> {
    /// Stable identifier of the candidate action (e.g. `"push_hard"`, `"run_tests"`, `"model:fast"`).
    pub action_id: &'a str,
    /// Optional dense action feature vector for generalization across parameterized actions.
    pub action_vec: Option<&'a [f32]>,
}

/// Pre-encoded context representation shared across all candidate actions in a single `decide()` call.
#[derive(Debug, Clone)]
pub struct EncodedContext {
    /// Dense normalized state sketch `s in R^{32}`.
    pub state_sketch: [f32; STATE_SKETCH_DIM],
    /// True if the context carried any non-zero signal.
    pub has_signal: bool,
    /// 128-bit ternary context fingerprint `(pos_mask, neg_mask)` for 1-shot veto lookup.
    pub ternary_pos: u64,
    pub ternary_neg: u64,
}

/// Deterministic `State x Action` cross-feature encoder producing `phi(s, a) in R^D`
/// with strict `||phi(s, a)||_2 <= 1.0`.
#[derive(Debug, Clone, Copy)]
pub struct CrossFeatureEncoder {
    d_model: usize,
    disable_cross: bool,
}

impl CrossFeatureEncoder {
    pub const fn new(d_model: usize, disable_cross: bool) -> Self {
        Self {
            d_model,
            disable_cross,
        }
    }

    /// Encodes a `ContextInput` into a reusable dense state sketch and 128-bit ternary fingerprint.
    pub fn encode_context(&self, input: &ContextInput<'_>) -> Result<EncodedContext> {
        if let Some(txt) = input.text
            && txt.len() > MAX_TEXT_BYTES
        {
            return Err(BasalError::InvalidInput(format!(
                "context text exceeds maximum {} bytes (got {})",
                MAX_TEXT_BYTES,
                txt.len()
            )));
        }

        let mut sketch = [0.0_f32; STATE_SKETCH_DIM];
        let mut ctx64 = [0.0_f32; 64];

        // 1. Numeric state vector.
        if let Some(vec) = input.state_vec {
            for (i, &raw) in vec.iter().enumerate() {
                if !raw.is_finite() || raw == 0.0 {
                    continue;
                }
                let val = squash(raw);
                if i < STATE_SKETCH_DIM {
                    sketch[i] += val;
                } else {
                    let h = mix64(0x7a12_3456_u64 ^ (i as u64));
                    let idx = (h as usize) % STATE_SKETCH_DIM;
                    let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                    sketch[idx] += sign * val;
                }
                // Spread numeric coordinates across 64 ternary bins for high-resolution sign matching.
                for k in 0_u64..4 {
                    let h = mix64((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (k << 48) ^ 0x55aa);
                    let bit = (h as usize) & 63;
                    let sign = if ((h >> 62) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                    ctx64[bit] += sign * val;
                }
            }
        }

        // 2. Named numeric scalars.
        for &(name, raw) in input.scalars {
            if !raw.is_finite() || raw == 0.0 {
                continue;
            }
            let val = squash(raw);
            let h_base = fnv1a_64(name.as_bytes());
            for k in 0_u64..2 {
                let h = mix64(h_base ^ k.wrapping_mul(0x517c_c1b7_2722_0a95));
                let idx = (h as usize) % STATE_SKETCH_DIM;
                let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                sketch[idx] += sign * val * 0.707_106_77;
            }
            for k in 0_u64..3 {
                let h = mix64(h_base ^ (k + 17).wrapping_mul(0x2545_f491_4f6c_dd1d));
                let bit = (h as usize) & 63;
                let sign = if ((h >> 62) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
                ctx64[bit] += sign * val;
            }
        }

        // 3. Full Unicode text tokenization (strictly char-based, RU + EN + code + flags + emoji).
        if let Some(text) = input.text {
            self.accumulate_text_features(text, &mut sketch, &mut ctx64);
        }

        let norm = norm_sq(&sketch).sqrt();
        let has_signal = norm > 1e-7;
        if has_signal {
            // Smoothly normalize: keep proportional magnitude for small signals, cap unit L2 norm.
            let inv = 1.0 / norm.max(1.0);
            // Boost small text/vector norms cleanly to unit norm so cross-features have consistent scale.
            let scale = if norm < 1.0 { 1.0 / norm } else { inv };
            for x in &mut sketch {
                *x *= scale;
            }
        }

        let (ternary_pos, ternary_neg) = quantize_ternary_64(&ctx64);

        Ok(EncodedContext {
            state_sketch: sketch,
            has_signal,
            ternary_pos,
            ternary_neg,
        })
    }

    /// Builds `phi(s, a) in R^D` into `out` (resized/overwritten to `d_model`) with `||phi||_2 <= 1.0`.
    pub fn encode_pair(&self, ctx: &EncodedContext, action: &ActionCandidate<'_>, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.d_model);
        out.fill(0.0);

        let h_a = mix64(fnv1a_64(action.action_id.as_bytes()));

        // Coordinate 0: fixed intercept bias.
        out[0] = 0.25;

        // Coordinates 1..D_BIAS: action-specific bias + optional action_vec summary.
        let bias_slots = D_BIAS - 1;
        for k in 0_u64..2 {
            let h = mix64(h_a ^ k.wrapping_mul(0xa076_1d64_78bd_642f));
            let idx = 1 + ((h as usize) % bias_slots);
            let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
            out[idx] += sign * 0.22;
        }
        if let Some(av) = action.action_vec {
            for (j, &raw) in av.iter().enumerate() {
                if !raw.is_finite() || raw == 0.0 {
                    continue;
                }
                let h = mix64(0x1f2e_3d4c_u64 ^ (j as u64));
                let idx = 1 + ((h as usize) % bias_slots);
                let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                out[idx] += sign * squash(raw) * 0.20;
            }
        }
        // Cap bias block norm at 0.35 so cross-features remain dominant when state is present.
        let bias_norm = norm_sq(&out[1..D_BIAS]).sqrt();
        if bias_norm > 0.35 {
            let s = 0.35 / bias_norm;
            for x in &mut out[1..D_BIAS] {
                *x *= s;
            }
        }

        // Coordinates D_BIAS..D: cross-interaction `s (x) a` via signed CountSketch / Tensor Sketch.
        let cross_len = self.d_model - D_BIAS;
        if ctx.has_signal && cross_len > 0 {
            if self.disable_cross {
                // Ablation mode: linear concatenation `[s; a]` without state-action interaction.
                // State lands in fixed action-independent positions, making Q(s,a1)-Q(s,a2)
                // invariant to `s`!
                for (i, &si) in ctx.state_sketch.iter().enumerate() {
                    if si == 0.0 {
                        continue;
                    }
                    let idx = D_BIAS + (i % cross_len);
                    out[idx] += si;
                }
            } else {
                // Full signed Tensor Sketch / CountSketch projection keyed by `h_a`:
                // E[<phi(s, a1), phi(s, a2)>] = 0 for a1 != a2, and phi(-s, a) = -phi(s, a).
                let inv_sqrt2 = 0.707_106_77_f32;
                for (i, &si) in ctx.state_sketch.iter().enumerate() {
                    if si == 0.0 {
                        continue;
                    }
                    let base = h_a ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let h0 = mix64(base ^ 0x1111_2222_3333_4444);
                    let h1 = mix64(base ^ 0x5555_6666_7777_8888);
                    let idx0 = D_BIAS + ((h0 as usize) % cross_len);
                    let idx1 = D_BIAS + ((h1 as usize) % cross_len);
                    let sign0 = if (h0 >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                    let sign1 = if (h1 >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                    out[idx0] += sign0 * si * inv_sqrt2;
                    out[idx1] += sign1 * si * inv_sqrt2;
                }

                // Optional dense outer-product sketch (s_i * a_j) if action_vec is supplied.
                if let Some(av) = action.action_vec {
                    let av_limit = av.len().min(16);
                    for (i, &si) in ctx.state_sketch.iter().enumerate() {
                        if si == 0.0 {
                            continue;
                        }
                        for (j, &aj_raw) in av[..av_limit].iter().enumerate() {
                            if !aj_raw.is_finite() || aj_raw == 0.0 {
                                continue;
                            }
                            let aj = squash(aj_raw);
                            let h = mix64(
                                h_a ^ ((i as u64) << 16)
                                    ^ (j as u64)
                                    ^ 0x3c6e_f372_fe94_f82b,
                            );
                            let idx = D_BIAS + ((h as usize) % cross_len);
                            let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                            out[idx] += sign * si * aj * 0.5;
                        }
                    }
                }
            }

            // Normalize cross-interaction block to consistent norm (~0.85) so action-context
            // separation is crisp while strictly preserving ||phi||_2 <= 1.0.
            let cross_norm = norm_sq(&out[D_BIAS..]).sqrt();
            if cross_norm > 1e-7 {
                let target = 0.85_f32;
                let s = target / cross_norm;
                for x in &mut out[D_BIAS..] {
                    *x *= s;
                }
            }
        }

        // Strict global L2 invariant: ||phi(s, a)||_2 <= 1.0.
        let total_norm = norm_sq(out).sqrt();
        if total_norm > 1.0 {
            let inv = 1.0 / total_norm;
            for x in out.iter_mut() {
                *x *= inv;
            }
        }
    }

    fn accumulate_text_features(
        &self,
        text: &str,
        sketch: &mut [f32; STATE_SKETCH_DIM],
        ctx64: &mut [f32; 64],
    ) {
        let mut prev_tok_hash: Option<u64> = None;
        let mut tok_buf = String::with_capacity(64);
        let mut char_buf: Vec<char> = Vec::with_capacity(32);

        let flush_token = |tok: &mut String,
                           chars: &mut Vec<char>,
                           prev: &mut Option<u64>,
                           sk: &mut [f32; STATE_SKETCH_DIM],
                           c64: &mut [f32; 64]| {
            if tok.is_empty() {
                return;
            }
            let is_ident_or_code = tok.contains('_')
                || tok.contains('-')
                || tok.contains('/')
                || tok.contains('.')
                || tok.contains(':')
                || chars.iter().any(|c| c.is_ascii_digit());
            let weight = if is_ident_or_code { 1.45_f32 } else { 1.0_f32 };
            let h_tok = fnv1a_64(tok.as_bytes());
            add_hashed_feature(h_tok, weight, sk, c64);

            // Word bigram for sequential command/error context.
            if let Some(prev_h) = *prev {
                let h_bi = mix64(prev_h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ h_tok ^ 0xb16a);
                add_hashed_feature(h_bi, 0.85, sk, c64);
            }
            *prev = Some(h_tok);

            // Character 3-grams for morphological robustness (Cyrillic, Latin, typos).
            if chars.len() >= 4 {
                let limit = chars.len().min(24);
                for win in chars[..limit].windows(3) {
                    let mut h = 0xcbf2_9ce4_8422_2325_u64;
                    for &ch in win {
                        h ^= u64::from(ch as u32);
                        h = h.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    add_hashed_feature(mix64(h ^ 0x36aa), 0.35, sk, c64);
                }
            }

            tok.clear();
            chars.clear();
        };

        for ch in text.chars() {
            if is_token_char(ch) {
                for lc in ch.to_lowercase() {
                    if tok_buf.len() < 96 {
                        tok_buf.push(lc);
                        char_buf.push(lc);
                    }
                }
            } else {
                flush_token(&mut tok_buf, &mut char_buf, &mut prev_tok_hash, sketch, ctx64);
            }
        }
        flush_token(&mut tok_buf, &mut char_buf, &mut prev_tok_hash, sketch, ctx64);
    }
}

#[inline]
fn is_token_char(ch: char) -> bool {
    ch.is_alphanumeric() || matches!(ch, '_' | '-' | '/' | '.' | ':')
}

#[inline]
fn squash(x: f32) -> f32 {
    x / (1.0 + x.abs())
}

#[inline]
fn add_hashed_feature(
    h_base: u64,
    weight: f32,
    sketch: &mut [f32; STATE_SKETCH_DIM],
    ctx64: &mut [f32; 64],
) {
    let h0 = mix64(h_base ^ 0x1357_9bdf);
    let idx0 = (h0 as usize) % STATE_SKETCH_DIM;
    let sign0 = if (h0 >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
    sketch[idx0] += sign0 * weight;

    let h1 = mix64(h_base ^ 0x2468_ace0);
    let bit = (h1 as usize) & 63;
    let sign1 = if (h1 >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
    ctx64[bit] += sign1 * weight;
}

/// Quantizes a 64-dim context sketch into a 128-bit ternary fingerprint keeping the top ~66%
/// strongest coordinates by absolute magnitude.
pub fn quantize_ternary_64(v: &[f32; 64]) -> (u64, u64) {
    let mut mags = [0.0_f32; 64];
    let mut non_zero = 0_usize;
    for (dst, &src) in mags.iter_mut().zip(v.iter()) {
        let a = src.abs();
        *dst = a;
        if a > 1e-7 {
            non_zero += 1;
        }
    }
    if non_zero == 0 {
        return (0, 0);
    }
    mags.sort_by(|a, b| a.total_cmp(b));
    // Threshold at the 34th percentile of non-zero magnitudes -> retains top ~66%.
    let zero_count = 64 - non_zero;
    let skip = (non_zero / 3).min(non_zero.saturating_sub(1));
    let thresh = mags[(zero_count + skip).min(63)].max(1e-7);

    let mut pos = 0_u64;
    let mut neg = 0_u64;
    for (i, &val) in v.iter().enumerate() {
        if val >= thresh {
            pos |= 1_u64 << i;
        } else if val <= -thresh {
            neg |= 1_u64 << i;
        }
    }
    (pos, neg)
}

/// Fast POPCNT ternary cosine similarity in `[-1.0, 1.0]`.
#[inline]
pub fn ternary_cosine(pos_a: u64, neg_a: u64, pos_b: u64, neg_b: u64) -> f32 {
    let norm_a = (pos_a | neg_a).count_ones();
    let norm_b = (pos_b | neg_b).count_ones();
    if norm_a == 0 || norm_b == 0 {
        return 0.0;
    }
    let agree = (pos_a & pos_b).count_ones() + (neg_a & neg_b).count_ones();
    let disagree = (pos_a & neg_b).count_ones() + (neg_a & pos_b).count_ones();
    let num = (agree as i32 - disagree as i32) as f32;
    let denom = ((norm_a as f32) * (norm_b as f32)).sqrt().max(1.0);
    (num / denom).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_bounded_and_cross_sign_flips() {
        let enc = CrossFeatureEncoder::new(64, false);
        let ctx_pos = enc
            .encode_context(&ContextInput {
                state_vec: Some(&[1.0, -0.5, 0.25]),
                ..Default::default()
            })
            .ok();
        let ctx_neg = enc
            .encode_context(&ContextInput {
                state_vec: Some(&[-1.0, 0.5, -0.25]),
                ..Default::default()
            })
            .ok();
        assert!(ctx_pos.is_some() && ctx_neg.is_some());
        if let (Some(cp), Some(cn)) = (ctx_pos, ctx_neg) {
            let mut p1 = [0.0_f32; 64];
            let mut p2 = [0.0_f32; 64];
            let act = ActionCandidate {
                action_id: "push_hard",
                action_vec: None,
            };
            enc.encode_pair(&cp, &act, &mut p1);
            enc.encode_pair(&cn, &act, &mut p2);
            assert!(norm_sq(&p1).sqrt() <= 1.0001);
            assert!(norm_sq(&p2).sqrt() <= 1.0001);
            // Cross block must invert sign cleanly on negated state.
            let cross_dot: f32 = p1[D_BIAS..].iter().zip(&p2[D_BIAS..]).map(|(a, b)| a * b).sum();
            assert!(cross_dot < -0.5, "expected opposite cross block, got {cross_dot}");
            assert!(ternary_cosine(cp.ternary_pos, cp.ternary_neg, cn.ternary_pos, cn.ternary_neg) < -0.9);
        }
    }

    #[test]
    fn unicode_cyrillic_and_emoji_tokenization() {
        let enc = CrossFeatureEncoder::new(64, false);
        let ctx_ru = enc.encode_context(&ContextInput {
            text: Some("Ошибка SQLSTATE_23505 в миграции --force 🚀 проверка"),
            scalars: &[("retries", 3.0)],
            state_vec: None,
        });
        assert!(ctx_ru.is_ok());
        if let Ok(c) = ctx_ru {
            assert!(c.has_signal);
            assert!((c.ternary_pos | c.ternary_neg).count_ones() > 0);
        }
    }
}
