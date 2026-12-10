//! Register proof bits: which registers of a queue's context, SH and UCONFIG files the command stream (or a saved frame) wrote.
//!
//! The register file holds 32-bit words. A register nothing wrote reads 0, and a draw or dispatch that applies it would take that 0
//! for the game's value. The proof is one bit per register of the three files (context 0x2000, SH 0x400, UCONFIG 0x4000 registers:
//! 128 + 16 + 256 words of 64 bits, 3,200 bytes a queue), set by every write path (`Regs::set`, a LOAD pair table, a register-form
//! WRITE_DATA, COPY_DATA or DMA_DATA through `Regs::write_by_addr`), cleared by the writes the walk does not carry out, and carried
//! with the values by the context push and pop. A draw or dispatch whose applied register has a clear bit refuses by that register's
//! name: `register_unwritten:<name>`, no value applied.
//!
//! What the bits start as, and what a reset leaves, follows the console first (`regvalid_console.rs` has the rules and the sources):
//!  - A new queue (`Regs::fresh`) holds the register values the console's default tables name (`hle::libs::agc_defaults`, what the game
//!    sees on the console) and proves exactly those registers in the SH and UCONFIG files; the live path starts here. Its context file takes the
//!    state a CLEAR_STATE leaves, in the same order of sources: the console's values (proven as written, `ctx`), then for each other register of
//!    Mesa's clear state Mesa's value, then AMD's reset value (`Proof::ctx_start`, proven apart); only a register no source names stays 0 and
//!    unproven. A draw that applies one of the `ctx_start` registers the game has not written counts `register_queue_start_default:<NAME>` once
//!    (`DrawProof::note_defaults`), never a refusal. Evidence for the order: the game's own streams start every frame with CLEAR_STATE
//!    (`sceAgcDcbResetQueue`: 18 of 18 saved frames hold exactly one, and none of 56,892 draws saw a register it had neither cleared nor
//!    written) and the library's submit adds no preamble (`agcdriver.rs`), so the state before the first CLEAR_STATE is one the game does not
//!    rely on; the library that would say what a console queue holds is not supplied (owner G391: best evidence, named). A CLEAR_STATE ends it.
//!  - CLEAR_STATE (PAL `PFP_CLEAR_STATE_cmd_enum` 0, the private CONTEXT_STATE 0, and the clear of 3): each context register the console
//!    defaults name takes that value and is proven; each other register of Mesa's `gfx103_emulate_clear_state`
//!    (`src/amd/common/ac_shadowed_regs.c`, AMD copyright, "Set context registers same as CLEAR_STATE to initialize shadow memory", the same
//!    14 ranges as its `Gfx103ContextShadowRange`) takes Mesa's value and is proven, except PA_SC_TILE_STEERING_OVERRIDE (0x2835C), whose
//!    value Mesa takes from the device (`info->pa_sc_tile_steering_override`) unless the console names it; every register in neither is 0
//!    and unproven. The SH and UCONFIG files are not touched (Mesa emulates context registers only).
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
//! register proof includes the documented reset-only context words when geometry applies them.
//!
//! Cost (CPU only, the reader thread; no GPU work): one bit set per register written (about 0.3 ns, `plan-R13` measured +0.29 ns per
//! write for one bit test), one 1 KiB bitmap copy, one 1 KiB zero fill (`ctx_start`) and about 230 constant stores per CLEAR_STATE, two 128 B bitmap copies and about 10 stores per ACB_RESET (the console-named SH registers proven, the others marked reset-unset), 1 KiB more per pushed context. Per draw: one bool test for the queue-start count (`Proof::start_live`, false on every queue after its first CLEAR_STATE; while true, a draw whose
//! context masks fail re-tests them with `ctx_start` ORed in (1 KiB OR) and counts its labels over the applied context table: cold, never reached by a
//! frame of the game), about
//! 60 word tests (`always`) and the gated ones the draw's state asks for, and three run tests (a user-data or interpolant count
//! of up to 32 bits is at most two word tests): about 50 to 150 ns, an estimate from the counts, not measured. Per dispatch about 5
//! word tests. Memory 4,224 bytes a queue (3,200 and the 1 KiB `ctx_start`, plus the flag); the pushed context carries 1 KiB more.

use super::{CTX_BASE, CTX_DWORDS, SH_BASE, SH_DWORDS, Space, UC_BASE, UC_DWORDS, Regs};
use std::sync::OnceLock;

/// The refusal of a draw or dispatch, and the name of a skipped register read (detail: the register's byte address).
pub const REGISTER_UNWRITTEN: &str = "register_unwritten";

/// The label a draw counts when it applies a context register that only AMD's reset value proves (the game never wrote it, a CLEAR_STATE
/// left it, no console default and no Mesa clear-state value names it), followed by `:<NAME>`. A label, never a refusal.
pub const REGISTER_RESET_DEFAULT: &str = "register_reset_default";

/// The label a draw counts when it applies a context register that only the queue-start default proves (a new queue the game has not cleared
/// or written it on: Mesa's clear-state value, else AMD's reset value; no console default names it), followed by `:<NAME>`. A label, never a refusal.
pub const REGISTER_QUEUE_START_DEFAULT: &str = "register_queue_start_default";

/// The refusal of a draw or dispatch that applies an SH register no packet has written since the queue's last ACB_RESET, followed by `:<NAME>`.
/// The reset proves only the SH registers the console's default table names (`regvalid_acbreset.rs`).
pub const AFTER_ACB_RESET: &str = "register_unset_after_acb_reset";

pub(in crate::gpu::native_frame) fn is_proof_refusal(name: &str) -> bool {
    name.starts_with(REGISTER_UNWRITTEN) || name.starts_with(AFTER_ACB_RESET)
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
    /// The context registers a CLEAR_STATE left at AMD's reset value (`regvalid_console.rs`, the third source: no console default and no Mesa value
    /// names them) that nothing has written or lost the proof of since (one bit each, 1 KiB). Their `ctx` bit stays clear: a write sets it, so
    /// `ctx` is "the game wrote it" and this is "the reset value stands"; `test` accepts either and `reset_test` tells them apart. Set by
    /// `console::clear_context` and `Regs::restore_context` only; every loss of a context proof bit (`unset`, `unset_run`, `unset_all`, a pair
    /// table's unproven write) clears it.
    pub ctx_reset: [u64; CTX_WORDS],
    /// The context registers a new queue holds at their queue-start default (`regvalid_console.rs`: Mesa's clear-state value, else AMD's reset value; the
    /// registers the console names are in `ctx` as always) that nothing has written or lost the proof of since (one bit each, 1 KiB). Their `ctx` bit is
    /// clear: a write sets it, so `test` accepts either and `start_test` tells them apart (the same arrangement as `ctx_reset`). Set by `console::fresh`
    /// (a new queue) and `Regs::restore_context` only; every loss of a context proof bit clears it, a CLEAR_STATE clears all of it.
    pub ctx_start: [u64; CTX_WORDS],
    /// Some `ctx_start` bit may still be set (false: none is). Kept so the draw path pays one bool test, not a 1 KiB scan, while no queue-start
    /// default stands (every queue after its first CLEAR_STATE).
    pub start_live: bool,
}

impl Proof {
    /// No register written.
    pub const fn none() -> Proof {
        Proof { ctx: [0; CTX_WORDS], sh: [0; SH_WORDS], uc: [0; UC_WORDS], sh_reset: [0; SH_WORDS], ctx_reset: [0; CTX_WORDS], ctx_start: [0; CTX_WORDS], start_live: false }
    }

    /// Every register proven (a saved frame's state; a test's).
    pub const fn all() -> Proof {
        Proof { ctx: [!0; CTX_WORDS], sh: [!0; SH_WORDS], uc: [!0; UC_WORDS], sh_reset: [0; SH_WORDS], ctx_reset: [0; CTX_WORDS], ctx_start: [0; CTX_WORDS], start_live: false }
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

    /// Register `index` of `space` has a value a draw may apply: the game wrote it, or (a context register) a CLEAR_STATE left it at AMD's reset
    /// value. An index past the file has none.
    #[inline]
    pub fn test(&self, space: Space, index: u32) -> bool {
        self.written(space, index) || (space == Space::Ctx && (self.reset_test(index) || self.start_test(index)))
    }

    /// Register `index` of `space` is proven by a write, a console default or Mesa's clear state (not by AMD's reset value alone).
    #[inline]
    pub fn written(&self, space: Space, index: u32) -> bool {
        self.words(space).get((index >> 6) as usize).is_some_and(|w| w >> (index & 63) & 1 != 0)
    }

    /// Context register `index` holds AMD's reset value, left by a CLEAR_STATE, and has not been written since (see `ctx_reset`).
    #[inline]
    pub fn reset_test(&self, index: u32) -> bool {
        !self.written(Space::Ctx, index) && self.ctx_reset.get((index >> 6) as usize).is_some_and(|w| w >> (index & 63) & 1 != 0)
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
        if space == Space::Ctx && let Some(w) = self.ctx_reset.get_mut((index >> 6) as usize) {
            *w &= !(1 << (index & 63));
        }
        if space == Space::Ctx && let Some(w) = self.ctx_start.get_mut((index >> 6) as usize) {
            *w &= !(1 << (index & 63));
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
                self.ctx_reset[(i >> 6) as usize] &= !(1 << (i & 63));
                self.ctx_start[(i >> 6) as usize] &= !(1 << (i & 63));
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
            self.ctx_reset.fill(0);
            self.ctx_start.fill(0);
            self.start_live = false;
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
        // A context word also holds the registers AMD's reset value stands for (`ctx_reset`) and the queue-start defaults (`ctx_start`).
        let word = |k: usize| {
            words.get(k).copied().unwrap_or(0)
                | if space == Space::Ctx { self.ctx_reset.get(k).copied().unwrap_or(0) | if self.start_live { self.ctx_start.get(k).copied().unwrap_or(0) } else { 0 } } else { 0 }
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

/// An applied context register a CLEAR_STATE can leave at AMD's reset value alone (no console default and no Mesa value names it), and the
/// label a draw that relies on that value counts: `register_reset_default:<NAME>`.
struct ResetEnt {
    ent: Ent,
    label: &'static str,
}

struct Table {
    /// The applied registers AMD's reset value alone can prove, checked separately from the masks.
    reset: Vec<ResetEnt>,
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

/// `reset_only`: the context registers a CLEAR_STATE proves by AMD's reset value alone (`console::clear_state().reset`); a table with no context
/// entry takes none.
fn compile(ents: &[(Space, &[Ent])], reset_only: &[u64; CTX_WORDS]) -> Table {
    let mut t = Table {
        reset: Vec::new(),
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
            // A context register only AMD's reset value proves is tested apart (`Proof::test`), and a draw that relies on it counts the label.
            // (A counted family keeps its run: `run_set` accepts the reset bits.)
            if space == Space::Ctx && reset_only[(i >> 6) as usize] >> (i & 63) & 1 != 0 {
                let tail = e.name.strip_prefix("register_unwritten:").unwrap_or(e.name);
                t.reset.push(ResetEnt { ent: *e, label: &*Box::leak(format!("{REGISTER_RESET_DEFAULT}:{tail}").into_boxed_str()) });
                if !matches!(e.gate, Gate::PsIn(_) | Gate::GsUser(_) | Gate::PsUser(_) | Gate::CsUser(_)) {
                    continue;
                }
            }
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
    T.get_or_init(|| compile(&[(Space::Ctx, DRAW_CTX), (Space::Sh, DRAW_SH), (Space::Uc, DRAW_UC)], &console::clear_state().reset))
}

struct ResolveTable {
    always: Vec<Ent>,
    masks: Vec<(u16, u64)>,
    view: [Vec<Ent>; 8],
    dcc: [Vec<Ent>; 8],
}

fn resolve_table() -> &'static ResolveTable {
    use super::super::{images, targets};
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
        && let Some(e) = table.always.iter().find(|e| !regs.proven_addr(e.addr))
    {
        return Err(e.name);
    }
    let mut needed = ResolveInputs::default();
    for i in 0..8 {
        let info = ctx_word(regs, super::super::images::color_info_addr(i));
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
    if let Some(e) = needed.entries(table).find(|e| !regs.proven_addr(e.addr)) {
        return Err(e.name);
    }
    Ok(needed)
}

fn cs_table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| compile(&[(Space::Sh, CS_SH)], &[0; CTX_WORDS]))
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

/// The active proof conditions of a draw, retained for the reset-source labels.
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
        if let DrawInputs::Geometry(g) = &self.0 {
            note_reset_defaults(draw_table(), regs, g, notes);
        }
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
    if regs.proven_addr(targets::CB_COLOR_CONTROL) && targets::cb_mode(regs) == targets::CB_MODE_RESOLVE {
        return resolve_proof(regs).map(|r| DrawProof(DrawInputs::Resolve(r)));
    }
    geometry_proof(draw_table(), regs, opcode).map(|g| DrawProof(DrawInputs::Geometry(g)))
}

fn geometry_proof(t: &Table, regs: &Regs, opcode: u32) -> Result<Gates, &'static str> {
    let p = &regs.proof;
    let g = match draw_masks(t, regs, opcode, &p.ctx) {
        Some(g) => g,
        // A new queue's first draws: the registers its queue-start defaults stand for are not in `ctx`; tested again with them (cold, only while
        // `start_live`; no other draw reaches it).
        None if p.start_live => {
            let mut merged = p.ctx;
            for (m, s) in merged.iter_mut().zip(&p.ctx_start) {
                *m |= *s;
            }
            match draw_masks(t, regs, opcode, &merged) {
                Some(g) => g,
                None => return Err(draw_name(regs, opcode)),
            }
        }
        None => return Err(draw_name(regs, opcode)),
    };
    // The registers only AMD's reset value proves: applied when their condition holds, written or left at the reset value.
    if !t.reset.is_empty() {
        for r in &t.reset {
            if g.applies(&r.ent) && !p.test(Space::Ctx, index_of(Space::Ctx, r.ent.addr)) {
                return Err(r.ent.name);
            }
        }
    }
    Ok(g)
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

/// Reset-source labels are appended to the draw's existing notes using the original gate decision.
fn note_reset_defaults(t: &Table, regs: &Regs, g: &Gates, out: &mut Vec<&'static str>) {
    out.extend(t.reset.iter().filter(|r| g.applies(&r.ent) && regs.proof.reset_test(index_of(Space::Ctx, r.ent.addr))).map(|r| r.label));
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

/// The refusal name of an unproven register `e` of `space`: `register_unset_after_acb_reset:<NAME>` for an SH register the queue's last ACB_RESET
/// left unproven and nothing has written since (`Proof::sh_reset`), else the entry's own `register_unwritten:<NAME>`.
fn missing_name(space: Space, e: &Ent, bits: &Proof) -> &'static str {
    if space == Space::Sh && bits.sh_reset_test(index_of(space, e.addr)) { after_reset_name(e.name) } else { e.name }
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

/// The first applied register of `list` under `g` whose bit in `bits` is clear.
fn first_missing(space: Space, list: &'static [Ent], bits: &Proof, g: &Gates, always_only: bool) -> Option<&'static str> {
    list.iter()
        .find(|e| (!always_only || e.gate == Gate::Always) && g.applies(e) && !bits.test(space, index_of(space, e.addr)))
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

#[cfg(test)]
#[path = "regvalid_tests.rs"]
mod tests;
