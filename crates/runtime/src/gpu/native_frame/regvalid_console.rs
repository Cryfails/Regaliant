//! The console side of a register reset: what the game sees first, and where the proof bits come from after a reset.
//!
//! Rule (owner's ruling, piece fucp1regreset): console defaults first, a PC driver table only where the console gives nothing; then, for a
//! register neither names (owner G391: no refusal for an unknown console value), AMD's own reset value.
//!  - The console defaults are `hle::libs::agc_defaults` (`PUBLIC` and `INTERNAL`: what `sceAgcGetRegisterDefaults2` and its internal
//!    form hand the game; the tables `Cp::reset_context_validity` and `context_defaults` of the old core read). A def's table field says which
//!    file its registers are in (`Def::table`: 0 and 3 context, 1 SH, 2 UCONFIG).
//!  - A register two defs name with different values has no one console value: it counts as not named by the console (the map entry is None).
//!  - CLEAR_STATE (`clear_context`): every context register the console names takes its console value and is proven; every other register of
//!    Mesa's `gfx103_emulate_clear_state` (`CLEAR_103`, AMD's text) takes Mesa's value and is proven, except PA_SC_TILE_STEERING_OVERRIDE
//!    (`CLEAR_UNPROVEN`, the device's value); every context register neither names takes AMD's reset value (`RESET_CTX`, Linux
//!    `gc_10_3_0_default.h` block `gc_gfxdec0`, `mm<REG>_DEFAULT`: 0 but for PA_SC_RASTER_CONFIG, PA_SC_MODE_CNTL_1 and IA_MULTI_VGT_PARAM, which
//!    Mesa names) and is proven by it: a CLEAR_STATE sets only the registers it lists, and a register it does not set keeps its reset value
//!    (`Proof::ctx_reset`; a draw that applies one counts `register_reset_default:<NAME>`, `regvalid::reset_reliance`). PA_SC_TILE_STEERING_OVERRIDE
//!    is among them: its value is the device's, Vulkan has no such state, and the drawn result does not depend on it (`regdisp`:
//!    `NoEffect::DeviceTuning`, label `register_device_tuning`); the rest of the file, named by no source, is 0 and unproven (none known).
//!  - A queue at creation (`Regs::fresh`): the registers the console names, in all three files, hold their console values and are proven
//!    (`Proof::ctx`, `sh`, `uc`): exactly the registers the game sees on the console before it writes any. The context registers it does not
//!    name take the CLEAR_STATE state's other two tiers, in the same order: Mesa's clear-state value, then AMD's reset value (`Proof::ctx_start`,
//!    not `ctx_reset`), and a draw that applies one the game has not written counts `register_queue_start_default:<NAME>`
//!    (`regvalid::queue_start_reliance`). The evidence for that order: the game's own command streams start every frame with CLEAR_STATE
//!    (`sceAgcDcbResetQueue`; 18 of 18 saved frames hold exactly one, and no draw of 56,892 sees a register it neither cleared nor wrote), and
//!    the library's submit emits no preamble (`agcdriver.rs` forwards the stream as written), so a draw before the first CLEAR_STATE is a state the
//!    game never relies on; the library that would say what the console's queue holds then is not supplied, so the owner's rule (G391) takes the
//!    best-evidence state, named. The SH and UCONFIG files take the console's alone (Mesa emulates context registers only).
//!  - ACB_RESET (`clear_sh`): the owner's decision "take the console default" (`regvalid_acbreset.rs`): every SH register the console names takes its
//!    console value and is proven as it; the rest is unproven and refuses `register_unset_after_acb_reset:<NAME>` until the game writes it. No primary
//!    text says what the reset does (lists/PLAN/acbsrc-answer.md); the rule is the owner's.
//!
//! Cost: the tables are built once (`OnceLock`, about 1,700 table reads). A reset copies one proof bitmap (two of 1 KiB for CLEAR_STATE, 128 B for
//! ACB_RESET (two, SH only), 3.2 KB for a new queue) and stores the non-zero values (about 230 context words for CLEAR_STATE, about 160 for a new queue): less
//! than the 645 stores it replaces; the third source adds a second 1 KiB bitmap copy and no store (the three non-zero AMD values are Mesa's). No GPU
//! work. Per draw or dispatch: one emptiness test of the reset list (`regvalid::reset_reliance`; the list is empty while Mesa and the console name
//! every context register a draw applies); the registers it would hold are tested apart, so the word tests of the other registers are unchanged.

use super::{CLEAR_103, CLEAR_UNPROVEN, CTX_BASE, CTX_DWORDS, CTX_WORDS, Proof, RESET_CTX, SH_DWORDS, SH_WORDS, UC_DWORDS};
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

/// The context index of clear-state register `k` of `CLEAR_UNPROVEN` (PA_SC_TILE_STEERING_OVERRIDE, 0x2835C: its value is the device's).
fn unproven_index(k: usize) -> u16 {
    ((CLEAR_UNPROVEN[k] - CTX_BASE) / 4) as u16
}

fn bit(words: &mut [u64], i: u16) {
    words[(i >> 6) as usize] |= 1 << (i & 63);
}

/// What CLEAR_STATE leaves of the context file: the non-zero words and the proof bits.
pub struct ClearState {
    pub words: Vec<(u16, u32)>,
    pub proof: [u64; CTX_WORDS],
    /// The registers AMD's reset value alone proves (the third source): one bit each. Not in `proof`.
    pub reset: [u64; CTX_WORDS],
    /// The non-zero reset values of those registers (register index, value); every other one is 0.
    pub reset_words: Vec<(u16, u32)>,
    /// Registers that take a console value / a Mesa value / AMD's reset value (proven), and registers left unproven.
    pub console: usize,
    pub mesa: usize,
    pub amd: usize,
    pub unproven: usize,
}

pub fn clear_state() -> &'static ClearState {
    static S: OnceLock<ClearState> = OnceLock::new();
    S.get_or_init(|| {
        let c = console();
        let mut s = ClearState { words: Vec::new(), proof: [0; CTX_WORDS], reset: [0; CTX_WORDS], reset_words: Vec::new(), console: 0, mesa: 0, amd: 0, unproven: 0 };
        for &(i, v) in &c.ctx {
            bit(&mut s.proof, i);
            if v != 0 {
                s.words.push((i, v));
            }
            s.console += 1;
        }
        for &(i, v) in CLEAR_103.iter() {
            if c.ctx.binary_search_by_key(&i, |e| e.0).is_ok() || (0..CLEAR_UNPROVEN.len()).any(|k| unproven_index(k) == i) {
                continue;
            }
            bit(&mut s.proof, i);
            if v != 0 {
                s.words.push((i, v));
            }
            s.mesa += 1;
        }
        // The third source: every register of AMD's table neither of the others named (CP_PIPEID and CP_RINGID share an index: counted once).
        for &(i, v, _) in RESET_CTX.iter() {
            if s.proof[(i >> 6) as usize] >> (i & 63) & 1 != 0 || s.reset[(i >> 6) as usize] >> (i & 63) & 1 != 0 {
                continue;
            }
            bit(&mut s.reset, i);
            if v != 0 {
                s.reset_words.push((i, v));
            }
            s.amd += 1;
        }
        s.unproven = CTX_DWORDS - s.console - s.mesa - s.amd;
        s.words.sort_unstable_by_key(|e| e.0);
        s.reset_words.sort_unstable_by_key(|e| e.0);
        s
    })
}

/// CLEAR_STATE on a context file and its proof bits.
pub fn clear_context(ctx: &mut [u32], proof: &mut Proof) {
    let s = clear_state();
    ctx.fill(0);
    for &(i, v) in &s.words {
        if let Some(slot) = ctx.get_mut(i as usize) {
            *slot = v;
        }
    }
    proof.ctx = s.proof;
    // The registers the clear does not set keep AMD's reset value (`reset_words` are the non-zero ones; the file was filled with 0).
    for &(i, v) in &s.reset_words {
        if let Some(slot) = ctx.get_mut(i as usize) {
            *slot = v;
        }
    }
    proof.ctx_reset = s.reset;
    // The queue-start defaults are gone: the clear is the state now (`Proof::ctx_start`).
    proof.ctx_start = [0; CTX_WORDS];
    proof.start_live = false;
}

/// AMD's reset value of context register `index` and its name (`RESET_CTX`); None when the table names none. First entry of a shared index.
pub fn reset_default(index: u16) -> Option<(u32, &'static str)> {
    let k = RESET_CTX.partition_point(|e| e.0 < index);
    RESET_CTX.get(k).filter(|e| e.0 == index).map(|e| (e.1, e.2))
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
        // The queue-start state of the context file is the state a CLEAR_STATE would leave, in the same order of sources (the game's streams carry
        // the CLEAR_STATE themselves, `regvalid.rs`): the console's values, Mesa's value for each other register of `gfx103_emulate_clear_state`
        // (but PA_SC_TILE_STEERING_OVERRIDE, the device's), AMD's reset value for the rest of its table. Only the console's are `ctx`; the others
        // are `ctx_start`, so a draw that relies on one is counted.
        let s = clear_state();
        for k in 0..CTX_WORDS {
            proof.ctx_start[k] = (s.proof[k] & !proof.ctx[k]) | s.reset[k];
        }
        proof.start_live = proof.ctx_start.iter().any(|&w| w != 0);
        let mut ctx: Vec<(u16, u32)> = s.words.iter().chain(&s.reset_words).copied().collect();
        ctx.sort_unstable_by_key(|e| e.0);
        let nz = |v: &[(u16, u32)]| v.iter().filter(|e| e.1 != 0).copied().collect::<Vec<_>>();
        Fresh { ctx, sh: nz(&c.sh), uc: nz(&c.uc), proof }
    })
}

/// How many registers the console names in the context, SH and UCONFIG files (single-valued ones).
#[cfg(test)]
pub fn counts() -> [usize; 3] {
    let c = console();
    [c.ctx.len(), c.sh.len(), c.uc.len()]
}
