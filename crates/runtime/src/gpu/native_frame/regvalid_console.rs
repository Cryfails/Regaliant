//! Register state at queue creation, CLEAR_STATE and ACB_RESET.
//!
//! Queue creation retains the console defaults, then the GFX10.3 clear image and then
//! AMD's power-on defaults for context words. Those are queue-start assumptions (G391).
//! CLEAR_STATE and the private AGC context op apply the configured AGC v13 values for
//! the disputed words (regvalid_tables.rs). AGC clear and push-clear (libSceAgc.sprx
//! file 0x4830..0x4b2f) load the prepared context; ResetQueue does so for operation bit
//! 0 (0x6cfc..0x6e58). The HLE emits both forms in hle/libs/agc_cmd.rs.
//! The other words retain Mesa's gfx103_emulate_clear_state image. Tile steering
//! requires the guest's value (Mesa ac_shadowed_regs.c:2864..2869).
//! ACB_RESET, SH and UCONFIG queue initialization retain their existing console rules.

use super::{CLEAR_103, CLEAR_AGC_V13, CLEAR_CONFLICT_WORDS, CLEAR_CONFLICTS, CLEAR_UNPROVEN, CTX_BASE, CTX_DWORDS, CTX_WORDS, Proof, RESET_CTX, SH_DWORDS, SH_WORDS, UC_DWORDS};
use crate::hle::libs::agc_defaults::{INTERNAL, PUBLIC};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The register values the console names, per file: (register index, value), sorted by index.
pub struct Console {
    pub ctx: Vec<(u16, u32)>,
    pub sh: Vec<(u16, u32)>,
    pub uc: Vec<(u16, u32)>,
}

fn console() -> &'static Console {
    static C: OnceLock<Console> = OnceLock::new();
    C.get_or_init(|| {
        // None: named with two values.
        let mut files: [BTreeMap<u16, Option<u32>>; 3] = Default::default();
        let limits = [CTX_DWORDS, SH_DWORDS, UC_DWORDS];
        for def in PUBLIC.iter().chain(INTERNAL) {
            let f = match def.table() {
                0 | 3 => 0,
                1 => 1,
                _ => 2,
            };
            for &(index, value) in def.regs {
                if index as usize >= limits[f] {
                    continue;
                }
                let slot = files[f].entry(index as u16).or_insert(Some(value));
                if *slot != Some(value) {
                    *slot = None;
                }
            }
        }
        let single = |m: &BTreeMap<u16, Option<u32>>| m.iter().filter_map(|(&i, v)| v.map(|v| (i, v))).collect::<Vec<_>>();
        Console { ctx: single(&files[0]), sh: single(&files[1]), uc: single(&files[2]) }
    })
}

fn clear_value_is_device_independent(index: u16) -> bool {
    !CLEAR_UNPROVEN.contains(&(CTX_BASE + 4 * u32::from(index)))
}

fn bit(words: &mut [u64], i: u16) {
    words[(i >> 6) as usize] |= 1 << (i & 63);
}

fn has_bit(words: &[u64], i: u16) -> bool {
    words.get(usize::from(i >> 6)).is_some_and(|word| word >> (i & 63) & 1 != 0)
}

/// The accepted values, proof and nonzero writes of the configured context clear.
pub struct ClearState {
    image: Vec<(u16, u32)>,
    pub words: Vec<(u16, u32)>,
    pub proof: [u64; CTX_WORDS],
    conflicts: [u64; CLEAR_CONFLICT_WORDS],
}

pub fn clear_state() -> &'static ClearState {
    static S: OnceLock<ClearState> = OnceLock::new();
    S.get_or_init(|| {
        let mut proof = [0; CTX_WORDS];
        let mut conflicts = [0; CLEAR_CONFLICT_WORDS];
        for &(i, _) in CLEAR_CONFLICTS {
            bit(&mut conflicts, i);
        }
        let mut image = Vec::new();
        let mut words = Vec::new();
        for &(i, mesa) in &CLEAR_103 {
            if clear_value_is_device_independent(i) && !has_bit(&conflicts, i) {
                let v = CLEAR_AGC_V13.binary_search_by_key(&i, |&(index, _)| index)
                    .map_or(mesa, |entry| CLEAR_AGC_V13[entry].1);
                bit(&mut proof, i);
                image.push((i, v));
                if v != 0 {
                    words.push((i, v));
                }
            }
        }
        ClearState { image, words, proof, conflicts }
    })
}

/// Reapply the resolved image to the context file. Any other context word loses its
/// proof even if it was known before the packet. Its stored bits are no longer a value.
pub fn clear_context(ctx: &mut [u32], proof: &mut Proof) {
    let s = clear_state();
    for &(i, v) in &s.image {
        ctx[usize::from(i)] = v;
    }
    proof.ctx = s.proof;
    proof.ctx_clear_conflicts = s.conflicts;
    proof.ctx_start = [0; CTX_WORDS];
    proof.start_live = false;
}

/// A new queue's registers: the non-zero values of each file and the proof of the console's.
pub struct Fresh {
    /// The context values: the console's, then (for the registers it does not name) Mesa's clear-state value, then AMD's reset value.
    pub ctx: Vec<(u16, u32)>,
    pub sh: Vec<(u16, u32)>,
    pub uc: Vec<(u16, u32)>,
    /// `proof.ctx`, `sh` and `uc` are the console's registers; `proof.ctx_start` the context registers of the other two tiers.
    pub proof: Proof,
}

pub fn fresh() -> &'static Fresh {
    static F: OnceLock<Fresh> = OnceLock::new();
    F.get_or_init(|| {
        let c = console();
        let mut proof = Proof::none();
        for &(i, _) in &c.ctx {
            bit(&mut proof.ctx, i);
        }
        for &(i, _) in &c.sh {
            bit(&mut proof.sh, i);
        }
        for &(i, _) in &c.uc {
            bit(&mut proof.uc, i);
        }
        // Retain the original queue-start precedence independently of a CLEAR_STATE.
        let nz = |v: &[(u16, u32)]| v.iter().filter(|e| e.1 != 0).copied().collect::<Vec<_>>();
        let mut ctx = nz(&c.ctx);
        let mut add_default = |i, v| {
            if !has_bit(&proof.ctx, i) && !has_bit(&proof.ctx_start, i) {
                bit(&mut proof.ctx_start, i);
                if v != 0 {
                    ctx.push((i, v));
                }
            }
        };
        for &(i, v) in &CLEAR_103 {
            if clear_value_is_device_independent(i) {
                add_default(i, v);
            }
        }
        for &(i, v, _) in &RESET_CTX {
            add_default(i, v);
        }
        ctx.sort_unstable_by_key(|e| e.0);
        proof.start_live = proof.ctx_start.iter().any(|&w| w != 0);
        Fresh { ctx, sh: nz(&c.sh), uc: nz(&c.uc), proof }
    })
}

/// How many registers the console names in the context, SH and UCONFIG files (single-valued ones).
#[cfg(test)]
pub fn counts() -> [usize; 3] {
    let c = console();
    [c.ctx.len(), c.sh.len(), c.uc.len()]
}
