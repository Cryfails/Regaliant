//! Register proof bits: which registers of a queue's context, SH and UCONFIG files the command stream (or a saved frame) wrote.
//!
//! The register file holds 32-bit words. Proof says which of those words a consumer can apply.
//! The proof is one bit per register of the three files (context 0x2000, SH 0x400, UCONFIG 0x4000 registers:
//! 128 + 16 + 256 words of 64 bits, 3,200 bytes a queue), set by every write path (`Regs::set`, a LOAD pair table, a register-form
//! WRITE_DATA or COPY_DATA through `Regs::write_by_addr`), cleared when the packet leaves an unknown value, and carried
//! with the values by the context push and pop. A draw or dispatch whose applied register has a clear bit refuses by that register's
//! name: `register_unwritten:<name>`, no value applied.
//!
//! The proof sources at queue start and across resets (`regvalid_console.rs`):
//!  - A new queue (`Regs::fresh`) holds the register values the console's default tables name (`hle::libs::agc_defaults`, what the game
//!    sees on the console) and proves exactly those registers in the SH and UCONFIG files; the live path starts here. Its context file takes the
//!    queue-start assumptions (console defaults, then AMD's GFX10.3 clear image, then power-on
//!    defaults). Replay names use of the latter two via DrawProof::note_defaults.
//!  - CLEAR_STATE (PAL PFP_CLEAR_STATE_cmd_enum operations 0 and 3, or private CONTEXT_STATE
//!    operations 0 and 3): apply the game's configured AGC v13 context. Use Mesa's
//!    GFX10.3 clear values for words that neither the game library nor its driver defines.
//!    PA_SC_TILE_STEERING_OVERRIDE depends on the guest device. SH and UCONFIG are untouched.
//!  - ACB_RESET (the private packet `pop::ACB_RESET`, what `sceAgcAcbResetQueue` emits): no primary source says what it does to the SH registers
//!    (AMD's public register headers and PAL/Mesa have no such packet; the old core's fill with 0 cites nothing). The owner's decision (12-09, "take the
//!    console default") defines it as leaving the console default state (`regvalid_acbreset.rs`): each SH register the console's default table names takes
//!    that default and is proven as it; every other SH register is UNPROVEN (value unknown, not 0). A draw or dispatch that applies one the game has not
//!    written since refuses `register_unset_after_acb_reset:<NAME>` (`Proof::sh_reset` tells it from `register_unwritten`); a register the game writes
//!    after the reset is proven as usual. The context and UCONFIG files, a new queue and CLEAR_STATE are unchanged.
//!  - A saved frame and its context stack prove the register words actually present in the save (`Reader::seed`).
//!
//! Which registers a draw or dispatch applies is `DRAW_CTX`, `DRAW_SH`, `DRAW_UC` and `CS_SH` (the generated tables): every register the
//! draw path or the compute path reads, with the condition under which it reads it (`Gate`). A register the game never reaches under
//! a condition (the line width of a triangle draw, the colour registers of a depth-only draw) is not asked for. The
//! proof gate applies the same rules in live and replay. Replay alone collects the queue-start
//! labels on successful draws.
//!
//! CLEAR_STATE writes the image and replaces the context proof at packet time. Draw validation
//! tests the applied register masks. The cold queue-start path can retry the masks with its
//! queue-start proof merged in. A dispatch uses the SH proof. There is no GPU work for proof.

use super::{CTX_BASE, CTX_DWORDS, SH_BASE, SH_DWORDS, Space, UC_BASE, UC_DWORDS, Regs};
use std::sync::OnceLock;

/// The refusal of a draw or dispatch, and the name of a skipped register read (detail: the register's byte address).
pub const REGISTER_UNWRITTEN: &str = "register_unwritten";

/// The label a draw counts when it applies a context register that only the queue-start default proves (a new queue the game has not cleared
/// or written it on: Mesa's clear-state value, else AMD's reset value; no console default names it), followed by `:<NAME>`. A label, never a refusal.
pub const REGISTER_QUEUE_START_DEFAULT: &str = "register_queue_start_default";

/// The refusal of a draw or dispatch that applies an SH register no packet has written since the queue's last ACB_RESET, followed by `:<NAME>`.
/// The reset proves only the SH registers the console's default table names (`regvalid_acbreset.rs`).
pub const AFTER_ACB_RESET: &str = "register_unset_after_acb_reset";

const CLEAR_STATE_CONFLICT: &str = "register_clear_state_conflict";

pub(in crate::gpu::native_frame) fn is_proof_refusal(name: &str) -> bool {
    name.starts_with(REGISTER_UNWRITTEN) || name.starts_with(AFTER_ACB_RESET) || name.starts_with(CLEAR_STATE_CONFLICT)
}

/// When a register is applied. `Slot(i)`, `PsIn(i)`, `GsUser(i)`, `PsUser(i)` and `CsUser(i)` are the i-th of a family whose count the
/// draw's own registers give (see `Gates`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// Every draw (or dispatch).
    Always,
    /// The pixel stage runs: its program address (SPI_SHADER_PGM_LO/HI_PS, `stagedecode::pixel_addr`) is not 0.
    PsOn,
    /// A line draw: a line primitive type (VGT_DI_PRIM_TYPE 2, 3), or the polygon mode on (PA_SU_SC_MODE_CNTL.POLY_MODE, bits 4:3, the
    /// faces may then be lines).
    Lines,
    /// A point draw: the point list (1) or the polygon mode on (the faces may then be points).
    Points,
    /// A colour slot may be written: some slot is `Slot`.
    ColorAny,
    /// A depth or stencil plane is bound: DB_Z_INFO.FORMAT (bits 1:0) not 0 or DB_STENCIL_INFO.FORMAT (bit 0) set.
    DepthBound,
    /// DB_DEPTH_CONTROL.DEPTH_BOUNDS_ENABLE (bit 3).
    DepthBoundsEn,
    /// PA_SC_MODE_CNTL_0.VPORT_SCISSOR_ENABLE (bit 1, `targets::scissor_words`).
    VportScissor,
    /// An indexed draw opcode.
    Indexed,
    /// An indexed primitive with enabled restart, using the fixed sentinel.
    Restart,
    /// An active sample-location or centroid word at 2, 4, 8 or 16 samples.
    Msaa,
    /// The second sample-location word per pixel at 8 or 16 samples.
    Msaa8,
    /// The third and fourth sample-location words per pixel at 16 samples.
    Msaa16,
    /// CB_COLORn_INFO, read by pixel-stage setup or by the bound image's slot scan.
    ColorInputs,
    /// Colour slot i may be written: its nibble of CB_TARGET_MASK & CB_SHADER_MASK and of SPI_SHADER_COL_FORMAT is not 0 (the
    /// slot's write mask, `targets::ColorSelect::mask`, before the pixel stage's own output mask).
    Slot(u8),
    /// SPI_PS_INPUT_CNTL_i with i below the interpolant count (SPI_PS_IN_CONTROL.NUM_INTERP, bits 5:0, at most 32), when the pixel stage runs.
    PsIn(u8),
    /// SPI_SHADER_USER_DATA_GS_i (the vertex stage) with i below its user SGPR count (SPI_SHADER_PGM_RSRC2_GS: bits 5:1 and 27).
    GsUser(u8),
    /// SPI_SHADER_USER_DATA_PS_i with i below the pixel stage's count, when it runs.
    PsUser(u8),
    /// COMPUTE_USER_DATA_i with i below COMPUTE_PGM_RSRC2.USER_SGPR (bits 5:1).
    CsUser(u8),
}

include!("regvalid_tables.rs");
include!("regvalid_reset_table.rs");

#[path = "regvalid_console.rs"]
pub mod console;
#[path = "regvalid_acbreset.rs"]
pub mod acbreset;

// ---------------------------------------------------------------------------------------------
// The proof bits
// ---------------------------------------------------------------------------------------------

const CTX_WORDS: usize = CTX_DWORDS / 64;
const SH_WORDS: usize = SH_DWORDS / 64;
const UC_WORDS: usize = UC_DWORDS / 64;
pub(super) const CLEAR_CONFLICT_WORDS: usize = match CLEAR_CONFLICTS.last() {
    Some(&(index, _)) => index as usize / 64 + 1,
    None => 0,
};

/// The proof bits of the three register files (3,200 bytes).
#[derive(Clone, PartialEq, Eq)]
pub struct Proof {
    pub ctx: [u64; CTX_WORDS],
    pub sh: [u64; SH_WORDS],
    pub uc: [u64; UC_WORDS],
    /// The SH registers an ACB_RESET left unproven that nothing has written or lost the proof of since (one bit per register, 128 B). Meaningful only
    /// where the `sh` bit is clear: such a register refuses by `register_unset_after_acb_reset:<NAME>` instead of `register_unwritten:<NAME>`.
    /// Set by `Regs::clear_sh` only; every later loss of an SH proof bit (`unset`, `unset_run`, `unset_all`, a pair table's unproven write) clears it,
    /// so a register unproven for another reason keeps the plain name.
    pub sh_reset: [u64; SH_WORDS],
    /// The context registers a new queue holds at their queue-start default (`regvalid_console.rs`: Mesa's clear-state value, else AMD's reset value; the
    /// registers the console names are in `ctx` as always) that nothing has written or lost the proof of since (one bit each, 1 KiB). Their `ctx` bit is
    /// clear: a write sets it, so `test` accepts either and `start_test` tells them apart. Set by `console::fresh`
    /// (a new queue) and `Regs::restore_context` only; every loss of a context proof bit clears it, a CLEAR_STATE clears all of it.
    pub ctx_start: [u64; CTX_WORDS],
    /// Some `ctx_start` bit may still be set (false: none is). Kept so the draw path pays one bool test, not a 1 KiB scan, while no queue-start
    /// default stands (every queue after its first CLEAR_STATE).
    pub start_live: bool,
    /// Context proof lost to a contradicted CLEAR_STATE default. A later write proves
    /// the word in `ctx`. A later unproven write or load discards the clear's origin.
    pub(super) ctx_clear_conflicts: [u64; CLEAR_CONFLICT_WORDS],
}

impl Proof {
    /// No register written.
    pub const fn none() -> Proof {
        Proof { ctx: [0; CTX_WORDS], sh: [0; SH_WORDS], uc: [0; UC_WORDS], sh_reset: [0; SH_WORDS], ctx_start: [0; CTX_WORDS], start_live: false, ctx_clear_conflicts: [0; CLEAR_CONFLICT_WORDS] }
    }

    /// Every register proven (a saved frame's state; a test's).
    pub const fn all() -> Proof {
        Proof { ctx: [!0; CTX_WORDS], sh: [!0; SH_WORDS], uc: [!0; UC_WORDS], ..Self::none() }
    }

    #[inline]
    pub fn words(&self, space: Space) -> &[u64] {
        match space {
            Space::Ctx => &self.ctx,
            Space::Sh => &self.sh,
            Space::Uc => &self.uc,
        }
    }

    #[inline]
    pub fn words_mut(&mut self, space: Space) -> &mut [u64] {
        match space {
            Space::Ctx => &mut self.ctx,
            Space::Sh => &mut self.sh,
            Space::Uc => &mut self.uc,
        }
    }

    /// Register `index` of `space` has proven state or a context queue-start default.
    #[inline]
    pub fn test(&self, space: Space, index: u32) -> bool {
        self.written(space, index) || (space == Space::Ctx && self.start_test(index))
    }

    /// Register `index` is proven by a write, a console default at queue start, or the CLEAR_STATE image.
    #[inline]
    pub fn written(&self, space: Space, index: u32) -> bool {
        self.words(space).get((index >> 6) as usize).is_some_and(|w| w >> (index & 63) & 1 != 0)
    }

    /// Context register `index` holds its queue-start default (a new queue, no CLEAR_STATE since) and has not been written since (see `ctx_start`).
    #[inline]
    pub fn start_test(&self, index: u32) -> bool {
        self.start_live && !self.written(Space::Ctx, index) && self.ctx_start.get((index >> 6) as usize).is_some_and(|w| w >> (index & 63) & 1 != 0)
    }

    #[inline]
    pub fn set(&mut self, space: Space, index: u32) {
        if let Some(w) = self.words_mut(space).get_mut((index >> 6) as usize) {
            *w |= 1 << (index & 63);
        }
    }

    #[inline]
    pub fn unset(&mut self, space: Space, index: u32) {
        if let Some(w) = self.words_mut(space).get_mut((index >> 6) as usize) {
            *w &= !(1 << (index & 63));
        }
        if space == Space::Sh && let Some(w) = self.sh_reset.get_mut((index >> 6) as usize) {
            *w &= !(1 << (index & 63));
        }
        if space == Space::Ctx && let Some(w) = self.ctx_start.get_mut((index >> 6) as usize) {
            *w &= !(1 << (index & 63));
            if let Some(w) = self.ctx_clear_conflicts.get_mut((index >> 6) as usize) {
                *w &= !(1 << (index & 63));
            }
        }
    }

    /// Clears the bits of registers `first .. first + n` of `space` (the part inside the file).
    pub fn unset_run(&mut self, space: Space, first: u32, n: u32) {
        let words = self.words_mut(space);
        let end = (first as u64 + n as u64).min(words.len() as u64 * 64) as u32;
        for i in first..end.max(first) {
            words[(i >> 6) as usize] &= !(1 << (i & 63));
        }
        if space == Space::Sh {
            for i in first..end.max(first) {
                self.sh_reset[(i >> 6) as usize] &= !(1 << (i & 63));
            }
        }
        if space == Space::Ctx {
            for i in first..end.max(first) {
                self.ctx_start[(i >> 6) as usize] &= !(1 << (i & 63));
            }
            for i in first..end.min((CLEAR_CONFLICT_WORDS * 64) as u32) {
                self.ctx_clear_conflicts[(i >> 6) as usize] &= !(1 << (i & 63));
            }
        }
    }

    /// Clears every bit of `space`.
    pub fn unset_all(&mut self, space: Space) {
        self.words_mut(space).fill(0);
        if space == Space::Sh {
            self.sh_reset.fill(0);
        }
        if space == Space::Ctx {
            self.ctx_start.fill(0);
            self.start_live = false;
            self.ctx_clear_conflicts.fill(0);
        }
    }

    /// The refusal for an unproven context word left by CLEAR_STATE.
    #[cold]
    pub(super) fn clear_conflict(&self, index: u32) -> Option<&'static str> {
        let word = (index >> 6) as usize;
        let bit = 1 << (index & 63);
        if self.ctx_clear_conflicts.get(word).is_some_and(|bits| bits & bit != 0) && self.ctx[word] & bit == 0 {
            let at = CLEAR_CONFLICTS.binary_search_by_key(&(index as u16), |e| e.0).ok()?;
            Some(CLEAR_CONFLICTS[at].1)
        } else {
            None
        }
    }

    /// SH register `index` is unproven because an ACB_RESET left it so (see `sh_reset`).
    #[inline]
    pub fn sh_reset_test(&self, index: u32) -> bool {
        !self.test(Space::Sh, index) && self.sh_reset.get((index >> 6) as usize).is_some_and(|w| w >> (index & 63) & 1 != 0)
    }

    /// Whether registers `first .. first + n` of `space` are all written (n at most 64).
    #[inline]
    fn run_set(&self, space: Space, first: u32, n: u32) -> bool {
        if n == 0 {
            return true;
        }
        let words = self.words(space);
        let word = |k: usize| {
            words.get(k).copied().unwrap_or(0)
                | if space == Space::Ctx && self.start_live { self.ctx_start.get(k).copied().unwrap_or(0) } else { 0 }
        };
        let (w, o) = ((first >> 6) as usize, first & 63);
        let need = if n >= 64 { !0u64 } else { (1u64 << n) - 1 };
        let lo = word(w) >> o;
        let hi = if o == 0 { 0 } else { word(w + 1) << (64 - o) };
        (lo | hi) & need == need
    }
}

// ---------------------------------------------------------------------------------------------
// The applied tables, compiled once into word masks
// ---------------------------------------------------------------------------------------------

/// Gate classes that are one condition each (`Gate::Slot(i)` is class 8 + i).
const CLASSES: usize = 21;

fn class_of(g: Gate) -> Option<usize> {
    Some(match g {
        Gate::PsOn => 0,
        Gate::Lines => 1,
        Gate::Points => 2,
        Gate::ColorAny => 3,
        Gate::DepthBound => 4,
        Gate::DepthBoundsEn => 5,
        Gate::VportScissor => 6,
        Gate::Indexed => 7,
        Gate::Slot(i) => 8 + (i & 7) as usize,
        Gate::Restart => 16,
        Gate::Msaa => 17,
        Gate::Msaa8 => 18,
        Gate::Msaa16 => 19,
        Gate::ColorInputs => 20,
        _ => return None,
    })
}

/// One file's masks: the words the draw always needs, and the words each gate class needs.
#[derive(Default)]
struct Masks {
    always: Vec<(u16, u64)>,
    gated: [Vec<(u16, u64)>; CLASSES],
}

impl Masks {
    fn add(list: &mut Vec<(u16, u64)>, index: u32) {
        let (w, bit) = ((index >> 6) as u16, 1u64 << (index & 63));
        match list.iter_mut().find(|e| e.0 == w) {
            Some(e) => e.1 |= bit,
            None => list.push((w, bit)),
        }
    }

    fn ok(list: &[(u16, u64)], bits: &[u64]) -> bool {
        list.iter().all(|&(w, m)| bits[w as usize] & m == m)
    }
}

/// A counted family: `first` is the register index of the family's element 0 (the elements are consecutive registers).
#[derive(Clone, Copy)]
struct Run {
    first: u32,
}

struct Table {
    ctx: Masks,
    sh: Masks,
    uc: Masks,
    ps_in: Run,
    gs_user: Run,
    ps_user: Run,
    cs_user: Run,
}

fn index_of(space: Space, addr: u32) -> u32 {
    match space {
        Space::Ctx => (addr - CTX_BASE) / 4,
        Space::Sh => (addr - SH_BASE) / 4,
        Space::Uc => (addr - UC_BASE) / 4,
    }
}

fn compile(ents: &[(Space, &[Ent])]) -> Table {
    let mut t = Table {
        ctx: Masks::default(),
        sh: Masks::default(),
        uc: Masks::default(),
        ps_in: Run { first: 0 },
        gs_user: Run { first: 0 },
        ps_user: Run { first: 0 },
        cs_user: Run { first: 0 },
    };
    for &(space, list) in ents {
        for e in list {
            let i = index_of(space, e.addr);
            let masks = match space {
                Space::Ctx => &mut t.ctx,
                Space::Sh => &mut t.sh,
                Space::Uc => &mut t.uc,
            };
            match e.gate {
                Gate::Always => Masks::add(&mut masks.always, i),
                Gate::PsIn(0) => t.ps_in = Run { first: i },
                Gate::GsUser(0) => t.gs_user = Run { first: i },
                Gate::PsUser(0) => t.ps_user = Run { first: i },
                Gate::CsUser(0) => t.cs_user = Run { first: i },
                Gate::PsIn(_) | Gate::GsUser(_) | Gate::PsUser(_) | Gate::CsUser(_) => {}
                g => Masks::add(&mut masks.gated[class_of(g).unwrap()], i),
            }
        }
    }
    t
}

fn draw_table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| compile(&[(Space::Ctx, DRAW_CTX), (Space::Sh, DRAW_SH), (Space::Uc, DRAW_UC)]))
}

struct ResolveTable {
    always: Vec<Ent>,
    masks: Vec<(u16, u64)>,
    view: [Vec<Ent>; 8],
    dcc: [Vec<Ent>; 8],
}

fn resolve_table() -> &'static ResolveTable {
    use crate::gpu::native_frame::{images, targets};
    fn entry(addr: u32) -> Ent {
        let index = DRAW_CTX.binary_search_by_key(&addr, |e| e.addr).expect("CB resolve input needs an applied register");
        DRAW_CTX[index]
    }
    static TABLE: OnceLock<ResolveTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut always = targets::resolve_inputs().map(entry).collect::<Vec<_>>();
        always.sort_unstable_by_key(|e| e.addr);
        let mut masks = Vec::new();
        for e in &always {
            Masks::add(&mut masks, index_of(Space::Ctx, e.addr));
        }
        ResolveTable {
            always, masks,
            view: std::array::from_fn(|i| images::color_view_inputs(i as u32).into_iter().map(entry).collect()),
            dcc: std::array::from_fn(|i| targets::resolve_dcc_inputs(i as u32, i < 2).map(entry).collect()),
        }
    })
}

#[derive(Default)]
struct ResolveInputs {
    views: u8,
    dcc: u8,
}

impl ResolveInputs {
    fn entries(&self, t: &'static ResolveTable) -> impl Iterator<Item = &'static Ent> {
        t.view.iter().enumerate().filter(|(i, _)| self.views & (1 << i) != 0).flat_map(|(_, es)| es)
            .chain(t.dcc.iter().enumerate().filter(|(i, _)| self.dcc & (1 << i) != 0).flat_map(|(_, es)| es))
    }
}

fn resolve_proof(regs: &Regs) -> Result<ResolveInputs, &'static str> {
    let table = resolve_table();
    if !Masks::ok(&table.masks, &regs.proof.ctx)
        && let Some(e) = table.always.iter().find(|e| !delivery::required(&regs.proof, Space::Ctx, e).passed())
    {
        return Err(missing_name(Space::Ctx, e, &regs.proof));
    }
    let mut needed = ResolveInputs::default();
    for i in 0..8 {
        let info = ctx_word(regs, crate::gpu::native_frame::images::color_info_addr(i));
        if (info >> 2) & 0x1f != 0 {
            needed.views |= 1 << i;
            if info & (1 << 28) != 0 {
                needed.dcc |= 1 << i;
            }
        }
    }
    // A compressed source or destination can contribute to an image store's metadata operation.
    if needed.dcc & 3 == 0 {
        needed.dcc = 0;
    }
    if let Some(e) = needed.entries(table).find(|e| !delivery::required(&regs.proof, Space::Ctx, e).passed()) {
        return Err(missing_name(Space::Ctx, e, &regs.proof));
    }
    Ok(needed)
}

fn cs_table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| compile(&[(Space::Sh, CS_SH)]))
}

// ---------------------------------------------------------------------------------------------
// The conditions
// ---------------------------------------------------------------------------------------------

const PS_PGM_LO: u32 = 0xB020;
const PS_PGM_HI: u32 = 0xB024;
const GS_RSRC2: u32 = 0xB22C;
const PS_RSRC2: u32 = 0xB02C;
const CS_RSRC2: u32 = 0xB84C;
const VGT_PRIMITIVE_TYPE: u32 = 0x30908;
const RESTART_ENABLE: u32 = 0x28A94;

pub(in crate::gpu::native_frame) fn indexed_geometry(opcode: u32) -> bool {
    use crate::hle::libs::agc_cmd::op;
    matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI)
}


/// The conditions of a draw or dispatch, read from registers the always-applied tables already proved written.
#[derive(Default)]
struct Gates {
    classes: u32,
    gs_user: u32,
    ps_user: u32,
    ps_in: u32,
    cs_user: u32,
}

#[inline]
fn ctx_word(regs: &Regs, addr: u32) -> u32 {
    regs.ctx.get(((addr - CTX_BASE) / 4) as usize).copied().unwrap_or(0)
}

#[inline]
fn sh_word(regs: &Regs, addr: u32) -> u32 {
    regs.sh.get(((addr - SH_BASE) / 4) as usize).copied().unwrap_or(0)
}

/// SPI_SHADER_PGM_RSRC2_{GS,PS}.USER_SGPR: bits 5:1, the MSB bit 27 above them (`stagedecode::user_count`), at most 32.
#[inline]
fn stage_user_count(rsrc2: u32) -> u32 {
    (((rsrc2 >> 1) & 0x1F) | (((rsrc2 >> 27) & 1) << 5)).min(32)
}

impl Gates {
    fn of_draw(regs: &Regs, opcode: u32) -> Gates {
        let prim = regs.uc.get(((VGT_PRIMITIVE_TYPE - UC_BASE) / 4) as usize).copied().unwrap_or(0) & 0x3F;
        let poly = (ctx_word(regs, 0x28814) >> 3) & 3 != 0;
        let ps_on = sh_word(regs, PS_PGM_LO) != 0 || sh_word(regs, PS_PGM_HI) & 0xFF != 0;
        let masks = ctx_word(regs, 0x28238) & ctx_word(regs, 0x2823C);
        let col = ctx_word(regs, 0x28714);
        let slots = (0..8u32).fold(0u16, |m, i| m | u16::from((masks >> (4 * i)) & 0xF != 0 && (col >> (4 * i)) & 0xF != 0) << i);
        let mut classes = 0u32;
        let mut put = |c: usize, on: bool| classes |= u32::from(on) << c;
        put(0, ps_on);
        put(1, matches!(prim, 2 | 3) || poly);
        put(2, prim == 1 || poly);
        put(3, slots != 0);
        put(4, ctx_word(regs, 0x28040) & 3 != 0 || ctx_word(regs, 0x28044) & 1 != 0);
        put(5, ctx_word(regs, 0x28800) & (1 << 3) != 0);
        put(6, ctx_word(regs, 0x28A48) & 2 != 0);
        let indexed = indexed_geometry(opcode);
        put(7, indexed);
        // AMD gc_10_3_0_sh_mask.h defines RESET_EN as bit 0; RADV enables restart only for indexed draws.
        // The reset-index word is an input only for the primitive classes accepted by index_state_ok.
        put(16, indexed && matches!(prim, 1..=6) && regs.proven_addr(RESTART_ENABLE) && ctx_word(regs, RESTART_ENABLE) == 1);
        if let Ok(log2) = super::super::msaa::log2_samples(regs) {
            put(17, log2 >= 1);
            put(18, log2 >= 3);
            put(19, log2 == 4);
        }
        put(20, ps_on || slots != 0);
        classes |= u32::from(slots) << 8;
        Gates {
            classes,
            gs_user: stage_user_count(sh_word(regs, GS_RSRC2)),
            ps_user: if ps_on && regs.proven_addr(PS_RSRC2) { stage_user_count(sh_word(regs, PS_RSRC2)) } else { 0 },
            ps_in: if ps_on && regs.proven_addr(0x286D8) { (ctx_word(regs, 0x286D8) & 0x3F).min(32) } else { 0 },
            cs_user: 0,
        }
    }

    fn of_dispatch(regs: &Regs) -> Gates {
        Gates { classes: 0, gs_user: 0, ps_user: 0, ps_in: 0, cs_user: (sh_word(regs, CS_RSRC2) >> 1) & 0x1F }
    }

    fn applies(&self, e: &Ent) -> bool {
        self.applies_gate(e.gate)
    }

    fn applies_gate(&self, gate: Gate) -> bool {
        match gate {
            Gate::Always => true,
            Gate::PsIn(i) => u32::from(i) < self.ps_in,
            Gate::GsUser(i) => u32::from(i) < self.gs_user,
            Gate::PsUser(i) => u32::from(i) < self.ps_user,
            Gate::CsUser(i) => u32::from(i) < self.cs_user,
            g => self.classes >> class_of(g).unwrap() & 1 != 0,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The gates
// ---------------------------------------------------------------------------------------------

/// Whether the conditional masks of a register file are proven. The unconditional
/// masks were checked before selecting these conditions.
#[inline]
fn conditional_masks_ok(m: &Masks, bits: &[u64], gates: &Gates) -> bool {
    let mut c = gates.classes;
    while c != 0 {
        let k = c.trailing_zeros() as usize;
        c &= c - 1;
        if !Masks::ok(&m.gated[k], bits) {
            return false;
        }
    }
    true
}

/// The active proof conditions of a draw. Replay uses them for queue-start labels.
pub struct DrawProof(DrawInputs);

enum DrawInputs {
    Geometry(Gates),
    Resolve(ResolveInputs),
}

impl DrawProof {
    pub fn indexed(&self) -> bool {
        matches!(&self.0, DrawInputs::Geometry(g) if g.applies_gate(Gate::Indexed))
    }

    pub fn is_resolve(&self) -> bool {
        matches!(&self.0, DrawInputs::Resolve(_))
    }

    pub fn note_defaults(&self, regs: &Regs, notes: &mut Vec<&'static str>) {
        if regs.proof.start_live {
            note_queue_start_defaults(regs, self, notes);
        }
    }
}

/// A draw whose applied registers are unproven refuses by register name before native issue.
#[inline]
pub fn draw(regs: &Regs, opcode: u32) -> Result<DrawProof, &'static str> {
    use super::super::targets;
    // A CB resolve has its own surface inputs and never consumes geometry or shader state.
    if regs.proven_addr(targets::CB_COLOR_CONTROL) && targets::is_cb_resolve_mode(targets::cb_mode(regs)) {
        return resolve_proof(regs).map(|r| DrawProof(DrawInputs::Resolve(r)));
    }
    geometry_proof(draw_table(), regs, opcode).map(|g| DrawProof(DrawInputs::Geometry(g)))
}

fn geometry_proof(t: &Table, regs: &Regs, opcode: u32) -> Result<Gates, &'static str> {
    let p = &regs.proof;
    match draw_masks(t, regs, opcode, &p.ctx) {
        Some(g) => Ok(g),
        // A new queue's first draws: the registers its queue-start defaults stand for are not in `ctx`; tested again with them (cold, only while
        // `start_live`; no other draw reaches it).
        None if p.start_live => {
            let mut merged = p.ctx;
            for (m, s) in merged.iter_mut().zip(&p.ctx_start) {
                *m |= *s;
            }
            draw_masks(t, regs, opcode, &merged).ok_or_else(|| draw_name(regs, opcode))
        }
        None => Err(draw_name(regs, opcode)),
    }
}

/// The masks of a draw against the proof words of the context file `ctx`: the conditions when every applied register of every file is proven, else None.
#[inline]
fn draw_masks(t: &Table, regs: &Regs, opcode: u32, ctx: &[u64; CTX_WORDS]) -> Option<Gates> {
    let p = &regs.proof;
    // The registers every draw applies (the conditions below read some of them).
    if !(Masks::ok(&t.uc.always, &p.uc) && Masks::ok(&t.sh.always, &p.sh) && Masks::ok(&t.ctx.always, ctx)) {
        return None;
    }
    let g = Gates::of_draw(regs, opcode);
    if !(conditional_masks_ok(&t.uc, &p.uc, &g)
        && conditional_masks_ok(&t.sh, &p.sh, &g)
        && conditional_masks_ok(&t.ctx, ctx, &g)
        && p.run_set(Space::Ctx, t.ps_in.first, g.ps_in)
        && p.run_set(Space::Sh, t.gs_user.first, g.gs_user)
        && p.run_set(Space::Sh, t.ps_user.first, g.ps_user))
    {
        return None;
    }
    Some(g)
}

#[cold]
fn note_queue_start_defaults(regs: &Regs, proof: &DrawProof, out: &mut Vec<&'static str>) {
    static LABELS: OnceLock<std::collections::HashMap<&'static str, &'static str>> = OnceLock::new();
    let labels = LABELS.get_or_init(|| {
        let mut labels = std::collections::HashMap::new();
        for e in DRAW_CTX {
            let tail = e.name.strip_prefix("register_unwritten:").unwrap_or(e.name);
            labels.insert(e.name, &*Box::leak(format!("{REGISTER_QUEUE_START_DEFAULT}:{tail}").into_boxed_str()));
        }
        labels
    });
    let mut note = |e: &Ent| {
        if regs.proof.start_test(index_of(Space::Ctx, e.addr)) {
            out.push(labels[e.name]);
        }
    };
    match &proof.0 {
        DrawInputs::Geometry(g) => DRAW_CTX.iter().filter(|e| g.applies(e)).for_each(note),
        DrawInputs::Resolve(inputs) => {
            let table = resolve_table();
            table.always.iter().chain(inputs.entries(table)).for_each(note);
        }
    }
}

/// A dispatch whose applied compute registers are not all written refuses with the first one's name.
#[inline]
pub fn dispatch(regs: &Regs) -> Result<(), &'static str> {
    let t = cs_table();
    let p = &regs.proof;
    if !Masks::ok(&t.sh.always, &p.sh) {
        return Err(cs_name(regs));
    }
    let g = Gates::of_dispatch(regs);
    if !p.run_set(Space::Sh, t.cs_user.first, g.cs_user) {
        return Err(cs_name(regs));
    }
    Ok(())
}

/// The refusal names the register and the operation that left it unproven, when known.
fn missing_name(space: Space, e: &Ent, bits: &Proof) -> &'static str {
    match space {
        Space::Sh if bits.sh_reset_test(index_of(space, e.addr)) => after_reset_name(e.name),
        Space::Ctx => bits.clear_conflict(index_of(space, e.addr)).unwrap_or(e.name),
        _ => e.name,
    }
}

/// `register_unset_after_acb_reset:<NAME>` for an entry named `register_unwritten:<NAME>` (built once, leaked: a few hundred short strings;
/// only the refusal path asks).
fn after_reset_name(name: &'static str) -> &'static str {
    static M: OnceLock<std::collections::HashMap<&'static str, &'static str>> = OnceLock::new();
    let m = M.get_or_init(|| {
        let mut m = std::collections::HashMap::new();
        for e in DRAW_SH.iter().chain(CS_SH) {
            let tail = e.name.strip_prefix("register_unwritten:").unwrap_or(e.name);
            m.entry(e.name).or_insert_with(|| &*Box::leak(format!("{AFTER_ACB_RESET}:{tail}").into_boxed_str()));
        }
        m
    });
    m.get(name).copied().unwrap_or(AFTER_ACB_RESET)
}

/// A per-register decision shared with the strict proof gate's first-missing search.
mod delivery {
    use super::{Ent, Proof, Space, index_of};
    use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::{
        DecisionForm, DrawRule, REGISTERS, Visit, decide,
    };

    #[derive(Clone, Copy, Debug)]
    pub(in crate::gpu::native_frame) struct Checked {
        pass: bool,
    }

    impl Checked {
        pub(in crate::gpu::native_frame) fn passed(self) -> bool { self.pass }
    }

    #[inline]
    pub(super) fn required(bits: &Proof, space: Space, e: &Ent) -> Checked {
        checked::<false>(bits, space, e, 0, None)
    }

    #[inline]
    pub(super) fn checked<const REPORT: bool>(
        bits: &Proof, space: Space, e: &Ent, part: u8, replay: Option<(&super::Regs, &mut Visit<'_>)>,
    ) -> Checked {
        let written = bits.test(space, index_of(space, e.addr));
        if REPORT && let Some((regs, visit)) = replay {
            let rule = DrawRule::new(e.name, e.name, REGISTERS);
            let value = written.then(|| u64::from(regs.by_addr(e.addr)));
            let reason = if written { e.name } else { super::missing_name(space, e, bits) };
            let pass = decide::<true>(Some(visit), rule, part, written, value, Some(reason), DecisionForm::Exact);
            return Checked { pass };
        }
        Checked { pass: written }
    }
}


/// The first applied register of `list` under `g` whose bit in `bits` is clear.
fn first_missing(space: Space, list: &'static [Ent], bits: &Proof, g: &Gates, always_only: bool) -> Option<&'static str> {
    list.iter()
        .find(|e| (!always_only || e.gate == Gate::Always) && g.applies(e) && !delivery::required(bits, space, e).passed())
        .map(|e| missing_name(space, e, bits))
}

/// Every applied compute register of a dispatch whose bit is clear, by refusal name (the counting scan's view; the gate itself stops at the first).
#[cfg(test)]
pub fn dispatch_missing(regs: &Regs) -> Vec<&'static str> {
    let g = Gates::of_dispatch(regs);
    CS_SH.iter().filter(|e| g.applies(e) && !regs.proof.test(Space::Sh, index_of(Space::Sh, e.addr))).map(|e| missing_name(Space::Sh, e, &regs.proof)).collect()
}

#[cold]
fn draw_name(regs: &Regs, opcode: u32) -> &'static str {
    let p = &regs.proof;
    // Diagnose the selectors before interpreting any of their values.
    let always = Gates::default();
    for (space, list) in [(Space::Uc, DRAW_UC), (Space::Sh, DRAW_SH), (Space::Ctx, DRAW_CTX)] {
        if let Some(n) = first_missing(space, list, p, &always, true) {
            return n;
        }
    }
    let g = Gates::of_draw(regs, opcode);
    for (space, list) in [(Space::Uc, DRAW_UC), (Space::Sh, DRAW_SH), (Space::Ctx, DRAW_CTX)] {
        if let Some(n) = first_missing(space, list, p, &g, false) {
            return n;
        }
    }
    "register_unwritten"
}

#[cold]
fn cs_name(regs: &Regs) -> &'static str {
    let proof = &regs.proof;
    first_missing(Space::Sh, CS_SH, proof, &Gates::default(), true)
        .or_else(|| first_missing(Space::Sh, CS_SH, proof, &Gates::of_dispatch(regs), false))
        .unwrap_or(REGISTER_UNWRITTEN)
}

use crate::gpu::native_frame::issue::allwhy::Evidence;

fn observe_entry(regs: &Regs, space: Space, e: &Ent, applies: Option<bool>, evidence: &mut Evidence) {
    match applies {
        Some(true) if !delivery::required(&regs.proof, space, e).passed() => {
            evidence.failure(missing_name(space, e, &regs.proof));
        }
        None => evidence.unevaluated(format!("register_applicability:{}", e.name)),
        _ => {}
    }
}

pub(crate) fn observe_dispatch(regs: &Regs, evidence: &mut Evidence) {
    let g = regs.proven_addr(CS_RSRC2).then(|| Gates::of_dispatch(regs));
    for e in CS_SH {
        let applies = if e.gate == Gate::Always { Some(true) } else { g.as_ref().map(|g| g.applies(e)) };
        observe_entry(regs, Space::Sh, e, applies, evidence);
    }
}

pub(crate) fn observe_draw(regs: &Regs, opcode: u32, evidence: &mut Evidence) {
    use crate::gpu::native_frame::{images, targets};
    if !regs.proven_addr(targets::CB_COLOR_CONTROL) {
        // Even the route's selector failed. Entries exclusive to one route have unknown applicability.
        let table = resolve_table();
        if let Some(e) = table.always.iter().find(|e| e.addr == targets::CB_COLOR_CONTROL) {
            observe_entry(regs, Space::Ctx, e, Some(true), evidence);
        }
        for (space, list) in [(Space::Uc, DRAW_UC), (Space::Sh, DRAW_SH), (Space::Ctx, DRAW_CTX)] {
            for e in list {
                if e.addr == targets::CB_COLOR_CONTROL {
                    continue;
                }
                let common = space == Space::Ctx && e.gate == Gate::Always && table.always.iter().any(|r| r.addr == e.addr);
                observe_entry(regs, space, e, common.then_some(true), evidence);
            }
        }
        return;
    }
    if targets::cb_mode(regs) == targets::CB_MODE_RESOLVE {
        visit_resolve_entries(regs, |e, applies| observe_entry(regs, Space::Ctx, e, applies, evidence));
    } else {
        visit_geometry_entries(regs, opcode, |space, e, applies| observe_entry(regs, space, e, applies, evidence));
    }
}

fn visit_resolve_entries(regs: &Regs, mut visit: impl FnMut(&Ent, Option<bool>)) {
    use crate::gpu::native_frame::images;
    let table = resolve_table();
    for e in &table.always {
        visit(e, Some(true));
    }
    let compressed = |i| regs.proven_addr(images::color_info_addr(i)).then(|| {
        let info = ctx_word(regs, images::color_info_addr(i));
        info & (1 << 28) != 0 && (info >> 2) & 31 != 0
    });
    let dcc = either(compressed(0), compressed(1));
    for i in 0..8 {
        let info = images::color_info_addr(i);
        let valid = regs.proven_addr(info).then(|| (ctx_word(regs, info) >> 2) & 31 != 0);
        for e in &table.view[i as usize] {
            visit(e, valid);
        }
        for e in &table.dcc[i as usize] {
            let applies = match (dcc, compressed(i)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            };
            visit(e, applies);
        }
    }
}

fn visit_geometry_entries(regs: &Regs, opcode: u32, mut visit: impl FnMut(Space, &Ent, Option<bool>)) {
    let g = Gates::of_draw(regs, opcode);
    let ps_on = either(
        regs.proven_addr(PS_PGM_LO).then(|| sh_word(regs, PS_PGM_LO) != 0),
        regs.proven_addr(PS_PGM_HI).then(|| sh_word(regs, PS_PGM_HI) & 0xff != 0),
    );
    let prim = regs.proven_addr(VGT_PRIMITIVE_TYPE).then(|| regs.get(Space::Uc, ((VGT_PRIMITIVE_TYPE - UC_BASE) / 4) as u32) & 0x3f);
    let ctx = |addr| regs.proven_addr(addr).then(|| ctx_word(regs, addr));
    let poly = ctx(0x28814).map(|v| v & 0x18 != 0);
    let depth = either(ctx(0x28040).map(|v| v & 3 != 0), ctx(0x28044).map(|v| v & 1 != 0));
    let slot = |i: u8| {
        let shift = u32::from(i) * 4;
        let fields = [ctx(0x28238), ctx(0x2823c), ctx(0x28714)];
        if fields.iter().any(|v| v.is_some_and(|v| (v >> shift) & 15 == 0)) {
            Some(false)
        } else {
            fields.iter().all(Option::is_some).then(|| g.applies_gate(Gate::Slot(i)))
        }
    };
    let colors = (0..8u8).map(slot).reduce(either).flatten();
    for (space, list) in [(Space::Uc, DRAW_UC), (Space::Sh, DRAW_SH), (Space::Ctx, DRAW_CTX)] {
        for e in list {
            let applies = match e.gate {
                Gate::Always | Gate::Indexed => Some(g.applies(e)),
                Gate::PsOn => ps_on,
                Gate::Lines => either(prim.map(|v| matches!(v, 2 | 3)), poly),
                Gate::Points => either(prim.map(|v| v == 1), poly),
                Gate::ColorAny => colors,
                Gate::DepthBound => depth,
                Gate::DepthBoundsEn => ctx(0x28800).map(|v| v & 8 != 0),
                Gate::VportScissor => ctx(0x28a48).map(|v| v & 2 != 0),
                Gate::Restart if !indexed_geometry(opcode) || prim.is_some_and(|v| !matches!(v, 1..=6)) => Some(false),
                Gate::Restart => prim.zip(ctx(RESTART_ENABLE)).map(|_| g.applies(e)),
                Gate::Msaa | Gate::Msaa8 | Gate::Msaa16 => ctx(0x28be0).and_then(|_| super::super::msaa::log2_samples(regs).ok()).map(|_| g.applies(e)),
                Gate::ColorInputs => either(ps_on, colors),
                Gate::Slot(i) => slot(i),
                Gate::PsIn(_) if ps_on == Some(false) => Some(false),
                Gate::PsIn(i) => (ps_on == Some(true) && regs.proven_addr(0x286d8)).then(|| u32::from(i) < (ctx_word(regs, 0x286d8) & 0x3f).min(32)),
                Gate::GsUser(_) => regs.proven_addr(GS_RSRC2).then(|| g.applies(e)),
                Gate::PsUser(_) if ps_on == Some(false) => Some(false),
                Gate::PsUser(i) => (ps_on == Some(true) && regs.proven_addr(PS_RSRC2)).then(|| u32::from(i) < stage_user_count(sh_word(regs, PS_RSRC2))),
                Gate::CsUser(_) => unreachable!("compute field in draw table"),
            };
            visit(space, e, applies);
        }
    }
}

pub(crate) fn what_if_draw(regs: &Regs, opcode: u32, resolve: bool, visit: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::Visit<'_>) {
    use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifdraw::{DrawRule, REGISTERS}};
    let mut entry = |space, e: &Ent, applies| {
        let rule = DrawRule::new(e.name, e.name, REGISTERS);
        let part = u8::from(resolve);
        let evaluate = |visit: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::Visit<'_>| {
            delivery::checked::<true>(&regs.proof, space, e, part, Some((regs, visit)));
        };
        match applies {
            Some(false) => visit.check(rule, part, Outcome::NotApplicable("register_consumer_inactive"), None),
            Some(true) => evaluate(visit),
            None => visit.guarded("register_consumer_active", evaluate),
        }
    };
    if resolve {
        visit_resolve_entries(regs, |e, applies| entry(Space::Ctx, e, applies));
    } else {
        visit_geometry_entries(regs, opcode, entry);
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn what_if_register_witnesses(record: &mut dyn FnMut(&crate::gpu::native_frame::issue::allwhy::what_if::Scope)) {
    use crate::gpu::native_frame::{compute::At, images, targets, issue::allwhy::what_if::{Scope, wifdraw::Visit}};
    use crate::hle::libs::agc_cmd::op;

    let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
    let opcode = op::DRAW_INDEX_2;
    for resolve in [false, true] {
        let mut regs = Regs::new();
        let mut set = |space, addr, word| regs.set(space, index_of(space, addr), word);
        set(Space::Ctx, targets::CB_COLOR_CONTROL, if resolve { targets::CB_MODE_RESOLVE << 4 } else { 1 << 4 });
        set(Space::Ctx, 0x28814, 1 << 3); // polygon mode makes line and point state applicable
        set(Space::Ctx, 0x28040, 1); // depth bound
        set(Space::Ctx, 0x28800, 1 << 3); // depth bounds
        set(Space::Ctx, 0x28a48, 2); // viewport scissor
        set(Space::Ctx, RESTART_ENABLE, 1);
        set(Space::Uc, VGT_PRIMITIVE_TYPE, 4);
        set(Space::Ctx, 0x28be0, 4); // 16 samples exercises every sample mask
        for addr in [0x28238, 0x2823c, 0x28714] {
            set(Space::Ctx, addr, u32::MAX);
        }
        for slot in 0..8 {
            set(Space::Ctx, images::color_info_addr(slot), (1 << 28) | (1 << 2));
        }
        set(Space::Sh, PS_PGM_LO, 1);
        set(Space::Ctx, 0x286d8, 32);
        set(Space::Sh, GS_RSRC2, 1 << 27);
        set(Space::Sh, PS_RSRC2, 1 << 27);
        assert!(draw(&regs, opcode).is_ok());
        let evaluate = |regs: &Regs, record: &mut dyn FnMut(&Scope)| {
            let mut scope = Scope::default();
            what_if_draw(regs, opcode, resolve, &mut Visit { at, scope: &mut scope });
            record(&scope);
        };
        evaluate(&regs, record);
        let mut fail_one = |space, e: &Ent, applies| {
            if applies != Some(true) { return; }
            let mut missing = regs.clone();
            missing.proof.unset(space, index_of(space, e.addr));
            assert_eq!(missing.by_addr(e.addr), regs.by_addr(e.addr));
            assert_eq!(draw(&missing, opcode).err(), Some(e.name), "missing proof for {}", e.name);
            evaluate(&missing, record);
        };
        if resolve {
            visit_resolve_entries(&regs, |e, applies| fail_one(Space::Ctx, e, applies));
        } else {
            visit_geometry_entries(&regs, opcode, fail_one);
        }
    }
}

fn either(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    if a == Some(true) || b == Some(true) {
        Some(true)
    } else {
        a.zip(b).map(|(a, b)| a || b)
    }
}

#[cfg(test)]
#[path = "regvalid_tests.rs"]
mod tests;
