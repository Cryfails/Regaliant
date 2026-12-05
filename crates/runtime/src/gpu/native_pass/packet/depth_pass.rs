//! Armed Spot command inventory. The dispatcher fills it from the exact
//! protected inputs it would consume, before either renderer issues the bind.
//! Advancement follows the execution cursor, including its pre-setup prefix.
//! The finished inventory carries the input pins through worker and retry use.
#![allow(dead_code)] // Producers and consumers land in the integration wave.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use crate::gpu::native_pass::{
    clip::stamp::reach::{DrawKey, PATH},
    direct::span::consumed::{PinFailure, Storage, Words},
    packet::spot::{self, ClearOutcome, FillResult, SpotPassCapture, ViewportBranch, ViewportWrite},
};
use crate::hle::libs::{agc::pm4_hdr, agc_cmd::{DS_MAGIC, op, pop}};

const MAX_WORDS: usize = 16 * 1024;
const MAX_PACKETS: usize = 2048;
const MAX_RANGES: usize = 128;
const MAX_WRITES: usize = 4096;
const CLIP: u32 = 0x204;
const VIEWPORT: u32 = 0x10f;

/// The context registers the slot lowering pushes into its witness, in the order it pushes them: the 27 pass words
/// (`CheckedPass::check`, direct/depth_slots.rs: clip 0x204, DB_Z_INFO and DB_STENCIL_INFO 0x010/0x011, the four
/// `SAMPLE_REGISTERS`, VTE 0x206, the viewport 0x10f..=0x114, the scissor pairs 0x00c/0x00d 0x081/0x082 0x090/0x091
/// 0x094/0x095, the depth and stencil controls 0x200/0x10b, DB_RENDER_CONTROL 0x000, the stencil words 0x10c/0x10d)
/// then the 7 draw words (`SlotDraw::from_words`: the raster mode 0x205, the shader control 0x203, the polygon
/// offset words 0x2df..=0x2e3). The lowering pushes the stencil and polygon words only when they matter.
pub(in crate::gpu) const WITNESS_REGS: [u16; 34] = [
    0x204, 0x010, 0x011, 0x201, 0x292, 0x293, 0x2f8, 0x206, 0x10f, 0x110, 0x111, 0x112, 0x113, 0x114,
    0x00c, 0x00d, 0x081, 0x082, 0x090, 0x091, 0x094, 0x095, 0x200, 0x10b, 0x000, 0x10c, 0x10d,
    0x205, 0x203, 0x2df, 0x2e0, 0x2e1, 0x2e2, 0x2e3,
];

/// `WITNESS_REGS` plus the 9 colour words the draw's colour state reads as card data (`SlotColour`): CB_TARGET_MASK
/// 0x08e and the eight CB blend controls 0x1e0..=0x1e7.
pub(in crate::gpu) const CARD_REGS: [u16; 43] = {
    let mut regs = [0u16; 43];
    let mut i = 0;
    while i < 34 { regs[i] = WITNESS_REGS[i]; i += 1; }
    regs[34] = 0x08e;
    let mut slot = 0;
    while slot < 8 { regs[35 + slot] = 0x1e0 + slot as u16; slot += 1; }
    regs
};

/// Register to its index in `CARD_REGS`, or `NONE`.
const NONE: u8 = u8::MAX;
const CARD_SLOT: [u8; 0x300] = {
    let mut table = [NONE; 0x300];
    let mut i = 0;
    while i < 43 { table[CARD_REGS[i] as usize] = i as u8; i += 1; }
    table
};

/// The context register file as a bit set (0x2000 registers), for `Record::unwritten`.
const FILE_WORDS: usize = 0x2000 / 64;

/// The streamout and stage-mode registers the own-packet span proof reads at each member draw (CHECK-SPAN-OWN fix 1):
/// VGT_STRMOUT_CONFIG 0x2e5 and VGT_STRMOUT_BUFFER_CONFIG 0x2e6 (streamout), the stage-enable words 0x290 and 0x2d5.
/// They are kept apart from `CARD_REGS` (the lowering's witness list is unchanged). A value is as set by a
/// SET_CONTEXT_REG packet or a context pair load of the record, from the protected copy, and is never a default.
pub(in crate::gpu) const STAGE_REGS: [u16; 4] = [0x2e5, 0x2e6, 0x290, 0x2d5];

/// The registers of the depth target's table that the bind's target proof reads from the title's depth pair table
/// (`c2w::whole_facts::target_from`, CHECK-C2W-DRAWWRITES F1): DB_Z_INFO 0x010 and DB_STENCIL_INFO 0x011, the depth read
/// and write bases (0x012 0x01a, 0x014 0x01c), the stencil read and write bases (0x013 0x01b, 0x015 0x01d),
/// DB_DEPTH_SIZE_XY 0x007, DB_DEPTH_VIEW 0x002, the HTILE base 0x005 0x01e and DB_HTILE_SURFACE 0x2af.
pub(in crate::gpu) const TARGET_REGS: [u16; 15] =
    [0x010, 0x011, 0x012, 0x01a, 0x014, 0x01c, 0x013, 0x01b, 0x015, 0x01d, 0x007, 0x002, 0x005, 0x01e, 0x2af];

/// CB_COLOR_CONTROL: its MODE (bits 6:4) is normal (0) or a custom blend (1) for a pass that draws; the other modes (fast
/// clear eliminate, resolve, decompress) write colour surfaces with no shader or blend state (CHECK-C2W-DRAWWRITES F3).
pub(in crate::gpu) const COLOUR_CONTROL: u16 = 0x202;

/// PA_SC_WINDOW_OFFSET (context 0x080): shifts the window, generic and vport scissor rectangles unless their disable bit
/// is set, and the vertices with PA_SU_SC_MODE_CNTL bit 16. The slot lowering's scissor math takes no offset, so the
/// build refuses a draw whose offset is not proven zero (`window_offset_unproven`, `window_offset_nonzero`).
pub(in crate::gpu) const WINDOW_OFFSET: u16 = 0x080;

/// VGT_INDX_OFFSET (context 0x102): the draw's vertex offset (DRAW_INDEX_OFFSET_2 carries none of its own).
pub(in crate::gpu) const INDX_OFFSET: u16 = 0x102;

/// DB_STENCIL_CLEAR (0x28028, context 0x00a) and DB_DEPTH_CLEAR (0x2802C, context 0x00b): the clear words the game's
/// HTILE state holds (R-RES's `HtileState::clear_words` is the depth word, then the stencil word).
pub(in crate::gpu) const STENCIL_CLEAR: u16 = 0x00a;
pub(in crate::gpu) const DEPTH_CLEAR: u16 = 0x00b;

/// How many registers `TRACKED_REGS` holds.
const TRACKED: usize = 20;

/// Every register `target_now` tracks: `TARGET_REGS`, then `COLOUR_CONTROL`, the window offset, the vertex offset, and the
/// depth and stencil clear words. These are not in `CARD_REGS` (the lowering's witness list is unchanged); the builder
/// keeps them apart like `STAGE_REGS`. `TARGET_REGS` stays the 15 the depth table's compare covers.
const TRACKED_REGS: [u16; TRACKED] = {
    let mut regs = [COLOUR_CONTROL; TRACKED];
    let mut i = 0;
    while i < 15 { regs[i] = TARGET_REGS[i]; i += 1; }
    regs[16] = WINDOW_OFFSET;
    regs[17] = INDX_OFFSET;
    regs[18] = DEPTH_CLEAR;
    regs[19] = STENCIL_CLEAR;
    regs
};

/// Register to its index in `TRACKED_REGS`, or `NONE`.
const TRACKED_SLOT: [u8; 0x300] = {
    let mut table = [NONE; 0x300];
    let mut i = 0;
    while i < TRACKED { table[TRACKED_REGS[i] as usize] = i as u8; i += 1; }
    table
};

/// The registers whose console reset the pass may take under D101 (the owner's standing ruling: console reset defaults are
/// approved for values the game does not set): PA_SC_AA_MASK 0x30e and 0x30f, and DB_ALPHA_TO_MASK 0x2dc.
pub(in crate::gpu) const RESET_REGS: [u16; 3] = [0x30e, 0x30f, 0x2dc];

/// The SH registers the record tracks, as dword offsets from 0x2c00 (the packets' own numbering): the pixel stage's
/// program address 0x08 and 0x09 (SPI_SHADER_PGM_LO/HI_PS) and user data 0x0c to 0x2b, the vertex stage's program address
/// 0xc8 and 0xc9 (ES, where the game's vertex stage runs) and its GS user data 0x8c to 0xab.
const SH_N: usize = 68;
pub(in crate::gpu) const SH_PS_PGM: u16 = 0x08;
pub(in crate::gpu) const SH_PS_USER: u16 = 0x0c;
pub(in crate::gpu) const SH_VS_PGM: u16 = 0xc8;
pub(in crate::gpu) const SH_VS_USER: u16 = 0x8c;
const SH_REGS: [u16; SH_N] = {
    let mut regs = [0u16; SH_N];
    regs[0] = SH_PS_PGM;
    regs[1] = SH_PS_PGM + 1;
    regs[2] = SH_VS_PGM;
    regs[3] = SH_VS_PGM + 1;
    let mut k = 0;
    while k < 32 { regs[4 + k] = SH_PS_USER + k as u16; regs[36 + k] = SH_VS_USER + k as u16; k += 1; }
    regs
};

/// SH register offset to its index in `SH_REGS`, or `NONE`.
const SH_SLOT: [u8; 0x100] = {
    let mut table = [NONE; 0x100];
    let mut i = 0;
    while i < SH_N { table[SH_REGS[i] as usize] = i as u8; i += 1; }
    table
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Refusal {
    History, Identity, Grown, Resubmitted, SharedWriter, Secondary,
    Snapshot, StreamChanged, PairChanged, PairWindow, PairReceipt, CachedWord, Offset,
    Budget, WritesUnknown, ShaderWrites, MemoryWrite, UnknownOpcode, Predicate,
    Branch, StackUnderflow, StackOverflow, Unseeded, DefaultClip, Bit22, Viewport, Clear, Unclosed, BlockCount,
}

impl Refusal {
    pub(in crate::gpu) fn name(self) -> &'static str {
        match self {
            Self::History | Self::Identity | Self::Snapshot | Self::Budget => "clip_stamp_unmapped_entry",
            Self::Grown => "clip_stamp_grown",
            Self::Resubmitted => "clip_stamp_resubmitted",
            Self::SharedWriter => "clip_stamp_shared_writer",
            Self::Secondary => "sw_secondary_clip_write",
            Self::StreamChanged => "clip_stream_changed_at_use",
            Self::PairChanged => "clip_pair_changed_at_use",
            Self::PairWindow => "clip_stamp_block_window",
            Self::PairReceipt => "clip_pair_unreceipted",
            Self::CachedWord => "clip_cached_word_differs",
            Self::Offset => "clip_stamp_block_offset",
            Self::WritesUnknown => "clip_stamp_writes_unknown",
            Self::ShaderWrites => "shader_write_unknown",
            Self::MemoryWrite => "clip_stamp_memory_write",
            Self::UnknownOpcode => "clip_stamp_unknown_opcode",
            Self::Predicate => "clip_stamp_predicated",
            Self::Branch => "clip_stamp_branch",
            Self::StackUnderflow => "clip_stamp_pop_empty",
            Self::StackOverflow => "clip_stamp_stack_overflow",
            Self::Unseeded => "clip_stamp_unseeded",
            Self::DefaultClip => "clip_stamp_default",
            Self::Bit22 => "clip_stamp_bit22",
            Self::Viewport => "effective_attachments_unread",
            Self::Clear => "clear_intent_unread",
            Self::Unclosed => "packet_consumed_unchecked",
            Self::BlockCount => "clip_stamp_block_count",
        }
    }

    pub(in crate::gpu) fn ue(self) -> Option<&'static str> {
        match self {
            Self::History => Some("ue_history_lost"),
            Self::Identity => Some("ue_identity_ambiguous"),
            Self::Snapshot | Self::StreamChanged | Self::PairChanged => Some("ue_snapshot_unproven"),
            Self::Budget => Some("ue_budget_exhausted"),
            _ => None,
        }
    }

    pub(in crate::gpu) fn sw(self) -> &'static str {
        if self == Self::Budget { "sw_submit_budget" } else { self.name() }
    }

    pub(in crate::gpu) fn protection(failure: PinFailure, pairs: bool) -> Self {
        match failure {
            PinFailure::Changed if pairs => Self::PairChanged,
            PinFailure::Changed => Self::StreamChanged,
            PinFailure::Unproven => Self::Snapshot,
        }
    }
}

type Check<T> = Result<T, Refusal>;

/// Stamp and route identity is joined by the accepted-entry producer, before
/// the command cursor is opened. A repeat must name the original acceptance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Accepted {
    pub epoch: u64,
    pub queue: u32,
    pub submission: u64,
    pub entry: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Construction {
    pub object: u64,
    pub id: u64,
    pub stamp_generation: u64,
    pub route_generation: u64,
    pub producer: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Lifecycle {
    Construct, Grow, Reset, Retire,
}

pub(in crate::gpu) struct Lifetime {
    pub construction: Construction,
    pub bounds: Range<u64>,
    pub cursor: u64,
    pub accepted: Range<u64>,
    pub first_use: Accepted,
    pub lifecycle: Box<[Lifecycle]>,
    /// Checked title primary authorization plus complete store attribution
    /// since construction. Bind replacement and sticky conflicts survive reset.
    pub producer_history: Check<()>,
    pub storage: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Occurrence {
    pub ordinal: usize,
    pub buffer: usize,
    pub packet: u64,
    pub callers: [u64; PATH],
    pub depth: u8,
}

/// Checked emission receipt, at its committed destination. Its bytes come
/// from the emission receipt independently of the dispatcher's fetch.
pub(in crate::gpu) struct Emit<'a> {
    pub producer: u64,
    pub invocation: u64,
    pub site: u64,
    pub construction: Construction,
    pub destination: u64,
    pub words: &'a [u32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Context {
    Clear, Push, Restore { push: usize }, PushClear,
}

pub(in crate::gpu) struct Command {
    pub at: Occurrence,
    pub producer: u64,
    pub invocation: u64,
    pub site: u64,
    pub in_pass: bool,
    pub context: Option<Context>,
    pub issued: Option<u32>,
    words: usize,
}

pub(in crate::gpu) struct Child {
    pub call: Occurrence,
    pub target: u64,
    pub dwords: u32,
    pub chain: bool,
    pub sealed: usize,
    /// The next global command ordinal when this child returned or completed.
    pub returned_before: Option<usize>,
    pub return_order: Option<usize>,
}

pub(in crate::gpu) struct Reference {
    pub command: Occurrence,
    pub storage: usize,
    pub address: u64,
    pub dwords: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum PairScope {
    Prefix,
    Pass,
    Shared,
}

pub(in crate::gpu) struct PairWindow {
    pub data_bounds: Range<u64>,
    pub opened_before_setup: bool,
    /// Derived from committed store attribution across the entire final window.
    pub scope: PairScope,
    pub storage: usize,
    pub committed_count: u32,
}

pub(in crate::gpu) struct Block {
    pub command: Occurrence,
    pub header: [u32; 4],
    pub table: u64,
    pub generation: Storage,
    pub window: PairWindow,
    pub setters: Vec<SetterReceipt>,
}

/// The setter producer only returns this after matching the hook, pair store
/// and count store to one invocation. Duplicate or missing matches refuse.
#[derive(Debug)]
pub(in crate::gpu) struct SetterReceipt {
    pub at: Occurrence,
    pub producer: u64,
    pub construction: Construction,
    pub encoder: u64,
    pub encoder_cb: u64,
    pub invocation: u64,
    pub site: u64,
    pub table: Storage,
    pub index: u32,
    pub pair_address: u64,
    pub committed_pair: [u32; 2],
    pub count_address: u64,
    pub committed_count: u32,
    pub cached_address: u64,
    pub cached_word: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Word {
    pub command: usize,
    pub address: u64,
    pub value: u32,
}

/// The three words of a DRAW_INDEX_OFFSET_2 draw: [header, offset + count, offset, count, initiator], and the
/// NUM_INSTANCES word current at the draw. Each is the exact word and the address it was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct DrawWords {
    pub offset: Word,
    pub count: Word,
    pub instances: Word,
}

#[derive(Clone, Copy)]
struct ContextWords {
    clip: Check<Word>,
    viewport: [Option<Word>; 6],
    /// The last word set for each of `CARD_REGS`, or none: unread, never a default.
    card: [Option<Word>; 43],
    /// The last word set for each of `STAGE_REGS`, or none: unread, never a default.
    stage: [Option<Word>; 4],
    /// The last word set for each of `TRACKED_REGS` (the depth target's table, CB_COLOR_CONTROL, the window and vertex
    /// offsets and the clear words), or none.
    target: [Option<Word>; TRACKED],
    /// A CLEAR_STATE (or push-clear) is on this context chain: the console's reset values stand for what nothing wrote.
    cleared: bool,
    /// The registers of `RESET_REGS` a packet wrote since the clear (bit i: `RESET_REGS[i]`).
    reset_written: u8,
}

const FRESH: ContextWords = ContextWords { clip: Err(Refusal::DefaultClip), viewport: [None; 6], card: [None; 43], stage: [None; 4],
    target: [None; TRACKED], cleared: false, reset_written: 0 };

pub(in crate::gpu) struct Write {
    pub at: Option<Occurrence>,
    pub queue: u32,
    pub submission: u64,
    pub range: Range<u64>,
    pub complete_through: u64,
}

pub(in crate::gpu) struct Draw {
    pub key: DrawKey,
    pub at: Occurrence,
    pub viewport: Option<[Word; 6]>,
    pub clip: Check<Word>,
    pub prior_writes: usize,
    pub veto: Check<()>,
    /// Each of `CARD_REGS` as set when the draw issued, or `Unseeded` (unread; the existing refusal for an unread word).
    context: [(u16, Check<Word>); 43],
    /// Each of `STAGE_REGS` as set when the draw issued, or `Unseeded` (unread: the register is not proven off).
    stage: [(u16, Check<Word>); 4],
    /// Each of `TRACKED_REGS` (CB_COLOR_CONTROL first among the non-target ones) as set when the draw issued, or `Unseeded`.
    tracked: [Check<Word>; TRACKED],
    /// Each of `SH_REGS` as set when the draw issued: the last SET_SH_REG, SET_SH_REG_INDEX (index 0) or SH pair word, or
    /// none (never set, or not a plain set). SH state is not context state: a clear or a restore leaves it.
    sh: [Option<Word>; SH_N],
    /// A CLEAR_STATE is on the draw's context chain, and which of `RESET_REGS` a packet wrote since it.
    cleared: bool,
    reset_written: u8,
    words: Check<DrawWords>,
}

impl Draw {
    /// The streamout and stage-mode registers as the draw saw them, in `STAGE_REGS` order: the word that set each, or
    /// `Unseeded` for a register no packet of the record set since the record began or the last context clear.
    pub(in crate::gpu) fn stage(&self) -> &[(u16, Check<Word>); 4] { &self.stage }

    /// CB_COLOR_CONTROL as the draw saw it: the word that set it, or `Unseeded` (never a default).
    pub(in crate::gpu) fn colour_control(&self) -> &Check<Word> { &self.tracked[usize::from(TRACKED_SLOT[usize::from(COLOUR_CONTROL)])] }

    /// The word that set a register of `TRACKED_REGS` as the draw saw it (the depth table's words, CB_COLOR_CONTROL, the
    /// window offset, the vertex offset, the clear words). None: nobody set it since the record began or the last context
    /// clear, or it is not one of them. The word is a record word: prove its value with `span_own::proven`.
    pub(in crate::gpu) fn tracked(&self, register: u16) -> Option<Word> {
        let &slot = TRACKED_SLOT.get(usize::from(register)).filter(|&&slot| slot != NONE)?;
        self.tracked[usize::from(slot)].ok()
    }

    /// The word that set SH register `register` (a dword offset from 0x2c00 of `SH_REGS`) as the draw saw it. None: never
    /// set by a plain packet or pair load of the record, or not a tracked register.
    pub(in crate::gpu) fn sh_word(&self, register: u16) -> Option<Word> {
        let &slot = SH_SLOT.get(usize::from(register)).filter(|&&slot| slot != NONE)?;
        self.sh[usize::from(slot)]
    }

    /// A CLEAR_STATE is on this draw's context chain.
    pub(in crate::gpu) fn cleared(&self) -> bool { self.cleared }

    /// A CLEAR_STATE is on this draw's context chain and no packet wrote `register` (one of `RESET_REGS`) after it: the
    /// console's reset value of that register stands at the draw.
    pub(in crate::gpu) fn cleared_unwritten(&self, register: u16) -> bool {
        self.cleared && RESET_REGS.iter().position(|&r| r == register).is_some_and(|i| self.reset_written & 1 << i == 0)
    }
}

pub(in crate::gpu) struct Input {
    pub accepted: Accepted,
    pub lifetimes: Vec<Lifetime>,
    pub protected: Vec<Words>,
    pub prior_writes: Check<Vec<Write>>,
    pub(in crate::gpu::native_pass) handover: Option<crate::gpu::native_pass::handover::Construction>,
    pub root_window: Range<u64>,
    /// Proven number of draw and dispatch packets before root_window.start.
    pub root_draw_ordinal: u32,
    /// The checked cursor before the setup bind. The root extent also includes
    /// any governing prefix and ends at the checked fade-return cursor.
    pub setup_cursor: u64,
}

struct Frame {
    buffer: usize,
    next: u64,
    end: u64,
    draw_ordinal: u32,
    edge: Option<usize>,
    in_pass: bool,
}

pub(in crate::gpu) struct Record {
    capture: Arc<SpotPassCapture>,
    input: Input,
    commands: Vec<Command>,
    children: Vec<Child>,
    blocks: Vec<Block>,
    references: Vec<Reference>,
    draws: BTreeMap<([u64; PATH], u64), Draw>,
    /// The key of each issued DISPATCH_DIRECT, as `use_draw` checked it against the occurrence (a dispatch is no `Draw`).
    dispatches: BTreeMap<([u64; PATH], u64), DrawKey>,
    writes: Vec<Write>,
    first_pass: Option<usize>,
    viewport_at_bind: Option<[Word; 6]>,
    clear: Vec<Occurrence>,
    terminal_veto: Check<()>,
    /// Every context register any packet of the record set (SET_CONTEXT_REG and the context pair loads).
    written: [u64; FILE_WORDS],
}

pub(in crate::gpu) struct Builder {
    record: Record,
    frames: Vec<Frame>,
    callers: [u64; PATH],
    state: ContextWords,
    /// The SH registers (`SH_REGS`): not context state, so no clear, push or restore touches them.
    sh: [Option<Word>; SH_N],
    stack: Vec<(usize, ContextWords)>,
    /// The NUM_INSTANCES word. Not context state: a push, a restore and a copy leave it, a clear drops it.
    instances: Option<Word>,
    word_budget: usize,
    protected: BTreeMap<u64, u64>,
    pending: Option<Occurrence>,
    pair_index: u32,
    returns: usize,
    veto: Check<()>,
    failure: Option<RefusedSuffix>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct RefusedSuffix {
    pub from: usize,
    pub reason: Refusal,
    pub writes: Refusal,
}

fn encloses(outer: &Range<u64>, inner: &Range<u64>) -> bool {
    outer.start <= inner.start && inner.start <= inner.end && inner.end <= outer.end
}

fn kind(words: &[u32]) -> Check<Option<u32>> {
    let header = words[0];
    if header == 0x8000_0000 && words.len() == 1 { return Ok(None); }
    if header >> 30 != 3 || ((header >> 16) & 0x3fff) as usize + 2 != words.len() {
        return Err(Refusal::UnknownOpcode);
    }
    if header & 1 != 0 { return Err(Refusal::Predicate); }
    Ok(Some((header >> 8) & 0xff))
}

/// The builder over `capture` and `input`, with no boot gate: the whole-pass bind decides for itself (`whole::armed`).
pub(in crate::gpu) fn builder(capture: Arc<SpotPassCapture>, input: Input) -> Result<Builder, RefusedSuffix> {
    Builder::new(capture, input).map_err(|reason| RefusedSuffix { from: 0, reason, writes: Refusal::WritesUnknown })
}

#[inline]
pub(in crate::gpu::native_pass) fn arm(
    stamp_or_keymap: bool, capture: impl FnOnce() -> Check<Arc<SpotPassCapture>>,
    input: impl FnOnce() -> Check<Input>,
) -> Result<Option<Builder>, RefusedSuffix> {
    // The caller already selected its armed dispatch. No additional settings
    // read is needed when the stamp and key map are both off.
    start(stamp_or_keymap && super::super::super::boot_request().prepare, capture, input)
}

fn start(
    armed: bool, capture: impl FnOnce() -> Check<Arc<SpotPassCapture>>, input: impl FnOnce() -> Check<Input>,
) -> Result<Option<Builder>, RefusedSuffix> {
    if !armed { return Ok(None); }
    let build = || Builder::new(capture()?, input()?);
    build().map(Some).map_err(|reason| RefusedSuffix { from: 0, reason, writes: Refusal::WritesUnknown })
}

impl Builder {
    fn new(capture: Arc<SpotPassCapture>, mut input: Input) -> Check<Self> {
        if capture.fade_return != Some(0xa130c1) { return Err(Refusal::Unclosed); }
        let id = capture.identity;
        let root = input.lifetimes.first().ok_or(Refusal::History)?;
        let c = root.construction;
        if input.accepted.queue != crate::gpu::GFX || input.accepted.submission == 0
            || input.accepted.epoch != id.epoch || c.object != id.cb || c.producer != id.producer
            || !match id.generation {
                Some(spot::Generation::Ordered(generation)) => c.route_generation == generation,
                Some(spot::Generation::Handover(construction, generation)) =>
                    input.handover == Some(construction) && c.route_generation == generation,
                None => false,
            }
            || !encloses(&root.accepted, &input.root_window) || input.root_window.is_empty()
            || !(input.root_window.start..=input.root_window.end).contains(&input.setup_cursor)
            || (input.setup_cursor | input.root_window.start | input.root_window.end) & 3 != 0
        { return Err(Refusal::Identity); }

        if input.protected.len() > MAX_RANGES || input.lifetimes.len() > MAX_RANGES {
            return Err(Refusal::Budget);
        }
        let mut protected = BTreeMap::new();
        let mut unique_words = 0;
        for words in &input.protected {
            let range = words.range();
            if words.storage().mapping != id.mapping
                || protected.range(..range.end).next_back().is_some_and(|(_, end)| *end > range.start)
            { return Err(Refusal::Snapshot); }
            unique_words += ((range.end - range.start) / 4) as usize;
            if unique_words > MAX_WORDS { return Err(Refusal::Budget); }
            protected.insert(range.start, range.end);
        }
        let mut child_ranges = BTreeMap::new();
        for child in input.lifetimes.iter().skip(1) {
            let key = (child.accepted.start, child.accepted.end);
            if child_ranges.insert(key, child.construction).is_some() { return Err(Refusal::Identity); }
        }
        let next = input.root_window.start;
        let end = input.root_window.end;
        let draw_ordinal = input.root_draw_ordinal;
        let prior = std::mem::replace(&mut input.prior_writes, Ok(Vec::new()));
        let mut builder = Self {
            record: Record { capture, input, commands: Vec::new(), children: Vec::new(), blocks: Vec::new(), references: Vec::new(),
                draws: BTreeMap::new(), dispatches: BTreeMap::new(), writes: Vec::new(), first_pass: None, viewport_at_bind: None,
                clear: Vec::new(), terminal_veto: Ok(()), written: [0; FILE_WORDS] },
            frames: vec![Frame { buffer: 0, next, end, draw_ordinal, edge: None, in_pass: false }],
            callers: [0; PATH], state: ContextWords { clip: Err(Refusal::Unseeded), ..FRESH }, sh: [None; SH_N],
            stack: Vec::new(), instances: None, word_budget: MAX_WORDS, protected, pending: None, pair_index: 0, returns: 0,
            veto: Ok(()), failure: None,
        };
        builder.lifetime(0)?;
        builder.writes(None, prior)?;
        Ok(builder)
    }

    fn lifetime(&self, index: usize) -> Check<&Lifetime> {
        let lifetime = self.record.input.lifetimes.get(index).ok_or(Refusal::Identity)?;
        lifetime.producer_history?;
        if lifetime.first_use != self.record.input.accepted { return Err(Refusal::Resubmitted); }
        let c = lifetime.construction;
        if c.object == 0 || c.id == 0 || c.stamp_generation == 0 || c.route_generation == 0
            || c.producer == 0 || !(lifetime.bounds.start..=lifetime.bounds.end).contains(&lifetime.cursor)
            || lifetime.accepted.is_empty() || !encloses(&lifetime.bounds, &lifetime.accepted)
            || lifetime.accepted.end > lifetime.cursor || (lifetime.accepted.start | lifetime.accepted.end) & 3 != 0
            || lifetime.lifecycle.is_empty() || lifetime.lifecycle.len() > MAX_RANGES
        { return Err(Refusal::History); }
        if lifetime.lifecycle.last() == Some(&Lifecycle::Retire) { return Err(Refusal::Grown); }
        let words = self.record.input.protected.get(lifetime.storage).ok_or(Refusal::Snapshot)?;
        let executed = if index == 0 { &self.record.input.root_window } else { &lifetime.accepted };
        if !encloses(&words.range(), executed) { return Err(Refusal::Snapshot); }
        Ok(lifetime)
    }

    fn checked<T>(&mut self, f: impl FnOnce(&mut Self) -> Check<T>) -> Check<T> {
        if let Some(failure) = self.failure { return Err(failure.reason); }
        let from = self.pending.map_or(self.record.commands.len(), |at| at.ordinal);
        let result = f(self);
        if let Err(reason) = result {
            self.failure = Some(RefusedSuffix { from, reason, writes: Refusal::WritesUnknown });
        }
        result
    }

    pub(in crate::gpu) fn refused_suffix(&self) -> Option<RefusedSuffix> { self.failure }

    pub(in crate::gpu) fn reject(&mut self, reason: Refusal) -> Check<()> {
        self.checked(|_| Err(reason))
    }

    fn charge(&mut self, words: usize) -> Check<()> {
        self.word_budget = self.word_budget.checked_sub(words).ok_or(Refusal::Budget)?;
        Ok(())
    }

    /// Match the dispatcher's exact fetch, before any effect is executed. Feed
    /// all packets (including inert ones) or stop the record at the first gap.
    pub(in crate::gpu) fn fetch(&mut self, address: u64, fetched: &[u32], emit: Option<Emit<'_>>) -> Check<Occurrence> {
        self.checked(|this| this.fetch_inner(address, fetched, emit))
    }

    fn fetch_inner(&mut self, address: u64, fetched: &[u32], emit: Option<Emit<'_>>) -> Check<Occurrence> {
        if self.pending.is_some() { return Err(Refusal::Unclosed); }
        let ordinal = self.record.commands.len();
        if ordinal == MAX_PACKETS { return Err(Refusal::Budget); }
        self.charge(fetched.len())?;
        let frame = self.frames.last().unwrap();
        let end = address.checked_add(4 * fetched.len() as u64).ok_or(Refusal::Identity)?;
        if fetched.is_empty() || address != frame.next || end > frame.end { return Err(Refusal::Identity); }
        if self.frames.len() == 1 && address < self.record.input.setup_cursor && end > self.record.input.setup_cursor {
            return Err(Refusal::Identity);
        }
        let at = Occurrence { ordinal, buffer: frame.buffer, packet: address, callers: self.callers, depth: (self.frames.len() - 1) as u8 };
        let lifetime = &self.record.input.lifetimes[at.buffer];
        let protected = &self.record.input.protected[lifetime.storage];
        if protected.get(address, fetched.len()) != Some(fetched) { return Err(Refusal::StreamChanged); }
        let emit = emit.ok_or(Refusal::SharedWriter)?;
        if emit.construction != lifetime.construction || emit.invocation == 0 || emit.site == 0
            || emit.destination != address || emit.words != fetched
        { return Err(Refusal::SharedWriter); }
        let opcode = kind(fetched)?;
        if emit.producer != lifetime.construction.producer {
            let writes_clip = match opcode {
                Some(op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX) => fetched.get(1).is_some_and(|&first|
                    first <= CLIP && (CLIP - first) as usize + 2 < fetched.len()),
                Some(op::CLEAR_STATE) => fetched == [pm4_hdr(op::CLEAR_STATE, 1, false), 0],
                Some(op::NOP) => matches!(fetched, [_, DS_MAGIC, pop::CONTEXT_STATE, 0..=3]),
                _ => false,
            };
            return Err(if writes_clip { Refusal::Secondary } else { Refusal::SharedWriter });
        }
        let in_pass = frame.in_pass || at.depth == 0 && address >= self.record.input.setup_cursor;
        self.frames.last_mut().unwrap().next = end;
        self.record.commands.push(Command { at, producer: emit.producer, invocation: emit.invocation, site: emit.site,
            in_pass, context: None, issued: None, words: fetched.len() });
        self.pending = Some(at);

        use op::*;
        match opcode {
            Some(SET_CONTEXT_REG | SET_CONTEXT_REG_INDEX) => {
                if fetched.len() < 3 { return Err(Refusal::Offset); }
                let first = fetched[1];
                if first >= 0x2000 || first as usize + fetched.len() - 2 > 0x2000 { return Err(Refusal::Offset); }
                for (i, &value) in fetched[2..].iter().enumerate() {
                    self.set(first + i as u32, Word { command: ordinal, address: address + 4 * (i as u64 + 2), value });
                }
            }
            Some(CLEAR_STATE) if fetched == [pm4_hdr(CLEAR_STATE, 1, false), 0] => self.context(at, 0)?,
            Some(NOP) if fetched.get(1) == Some(&DS_MAGIC) => match fetched.get(2).copied() {
                Some(pop::CONTEXT_STATE) if fetched.len() == 4 => self.context(at, fetched[3])?,
                Some(pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER) => (),
                _ => return Err(Refusal::UnknownOpcode),
            },
            Some(LOAD_CONTEXT_REG_INDEX | LOAD_SH_REG_INDEX | LOAD_UCONFIG_REG | INDIRECT_BUFFER
                | DRAW_INDEX_2 | DRAW_INDEX_AUTO | DRAW_INDEX_OFFSET_2
                | DRAW_INDIRECT | DRAW_INDEX_INDIRECT | DRAW_INDEX_INDIRECT_MULTI | DRAW_INDIRECT_MULTI
                | DISPATCH_DIRECT | DISPATCH_INDIRECT | WRITE_DATA | COPY_DATA | DMA_DATA) => return Ok(at),
            Some(COND_EXEC | SET_PREDICATION | REWIND | WAIT_REG_MEM | WAIT_REG_MEM64) => return Err(Refusal::Branch),
            Some(CONTEXT_CONTROL) if fetched.len() == 3 && fetched[1..] == [0, 0] => (),
            Some(NUM_INSTANCES) => {
                self.instances = (fetched.len() == 2).then(|| Word { command: ordinal, address: address + 4, value: fetched[1] });
            }
            Some(opcode @ (SET_SH_REG | SET_SH_REG_INDEX)) => {
                // The CP takes the offset from the low 16 bits for both (`p(0) & 0xFFFF`). An index other than 0 is not a
                // plain set: its registers are unseeded, never read.
                if fetched.len() < 3 { return Err(Refusal::Offset); }
                let first = (fetched[1] & 0xffff) as usize;
                let plain = opcode == SET_SH_REG || fetched[1] >> 28 == 0;
                for (i, &value) in fetched[2..].iter().enumerate() {
                    let word = plain.then_some(Word { command: ordinal, address: address + 4 * (i as u64 + 2), value });
                    self.set_sh(first + i, word);
                }
            }
            Some(NOP | SET_BASE | INDEX_BUFFER_SIZE | INDEX_BASE | INDEX_TYPE | SET_CONFIG_REG
                | SET_UCONFIG_REG | SET_UCONFIG_REG_INDEX) | None => (),
            _ => return Err(Refusal::UnknownOpcode),
        }
        self.complete(at);
        Ok(at)
    }

    /// The SH register `register` now holds `word` (None: it was set by something that is not a plain write).
    fn set_sh(&mut self, register: usize, word: Option<Word>) {
        if let Some(&slot) = SH_SLOT.get(register).filter(|&&slot| slot != NONE) { self.sh[usize::from(slot)] = word; }
    }

    fn set(&mut self, register: u32, value: Word) {
        if let Some(word) = self.record.written.get_mut(register as usize / 64) { *word |= 1 << (register % 64); }
        if let Some(i) = RESET_REGS.iter().position(|&r| u32::from(r) == register) { self.state.reset_written |= 1 << i; }
        if let Some(&slot) = CARD_SLOT.get(register as usize).filter(|&&slot| slot != NONE) {
            self.state.card[usize::from(slot)] = Some(value);
        }
        if let Some(slot) = STAGE_REGS.iter().position(|&r| u32::from(r) == register) { self.state.stage[slot] = Some(value); }
        if let Some(&slot) = TRACKED_SLOT.get(register as usize).filter(|&&slot| slot != NONE) {
            self.state.target[usize::from(slot)] = Some(value);
        }
        if register == CLIP { self.state.clip = Ok(value); }
        if let Some(slot) = register.checked_sub(VIEWPORT).and_then(|i| self.state.viewport.get_mut(i as usize)) {
            *slot = Some(value);
        }
    }

    fn context(&mut self, at: Occurrence, operation: u32) -> Check<()> {
        if matches!(operation, 1 | 3) {
            if self.stack.len() == PATH { return Err(Refusal::StackOverflow); }
            self.stack.push((at.ordinal, self.state));
        }
        if matches!(operation, 0 | 3) {
            self.state = ContextWords { cleared: true, ..FRESH };
            self.instances = None;
        }
        let context = match operation {
            0 => Context::Clear,
            1 => Context::Push,
            2 => {
                let (push, state) = self.stack.pop().ok_or(Refusal::StackUnderflow)?;
                self.state = state;
                Context::Restore { push }
            }
            3 => Context::PushClear,
            _ => return Err(Refusal::UnknownOpcode),
        };
        self.record.commands[at.ordinal].context = Some(context);
        Ok(())
    }

    fn complete(&mut self, at: Occurrence) {
        if self.record.commands[at.ordinal].in_pass { self.record.first_pass.get_or_insert(at.ordinal); }
        self.pending = None;
    }

    fn pending(&self, at: Occurrence) -> Check<&[u32]> {
        if self.pending != Some(at) { return Err(Refusal::Identity); }
        self.record.command_words(at.ordinal).ok_or(Refusal::Snapshot)
    }

    /// Match the executed indirect target and length against a unique sealed
    /// child construction. Calls return to the next word. Chains do not.
    pub(in crate::gpu) fn child(&mut self, at: Occurrence, sealed: usize) -> Check<()> {
        self.checked(|this| {
            let words = this.pending(at)?;
            let [header, low, high, control] = words else { return Err(Refusal::Identity); };
            if *header != pm4_hdr(op::INDIRECT_BUFFER, 3, false) || *low & 3 != 0 || *control & !0x9f_ffff != 0
                || usize::from(at.depth) == PATH || sealed == 0
            { return Err(Refusal::Identity); }
            let target = u64::from(*low) | u64::from(*high) << 32;
            let dwords = *control & 0xf_ffff;
            let chain = *control & (1 << 20) != 0;
            let end = target.checked_add(u64::from(dwords) * 4).ok_or(Refusal::Identity)?;
            if this.lifetime(sealed)?.accepted != (target..end) { return Err(Refusal::Identity); }
            let parent = this.frames.last_mut().unwrap();
            if chain { parent.next = parent.end; }
            let edge = this.record.children.len();
            this.record.children.push(Child { call: at, target, dwords, chain, sealed, returned_before: None, return_order: None });
            this.callers[usize::from(at.depth)] = at.packet;
            this.frames.push(Frame { buffer: sealed, next: target, end, draw_ordinal: 0, edge: Some(edge),
                in_pass: this.record.commands[at.ordinal].in_pass });
            this.complete(at);
            Ok(())
        })
    }

    pub(in crate::gpu) fn child_end(&mut self) -> Check<()> {
        self.checked(|this| {
            let frame = this.frames.last().unwrap();
            let edge = frame.edge.ok_or(Refusal::Identity)?;
            if this.pending.is_some() || frame.next != frame.end { return Err(Refusal::Unclosed); }
            this.record.children[edge].returned_before = Some(this.record.commands.len());
            this.record.children[edge].return_order = Some(this.returns);
            this.returns += 1;
            this.frames.pop();
            this.callers[this.frames.len() - 1] = 0;
            Ok(())
        })
    }

    pub(in crate::gpu) fn pair_window(&mut self, at: Occurrence, window: PairWindow) -> Check<()> {
        self.checked(|this| {
            let header: [u32; 4] = this.pending(at)?.try_into().map_err(|_| Refusal::PairWindow)?;
            let is_pair = [op::LOAD_CONTEXT_REG_INDEX, op::LOAD_SH_REG_INDEX, op::LOAD_UCONFIG_REG]
                .into_iter().any(|opcode| header[0] == pm4_hdr(opcode, 3, false));
            if this.record.blocks.last().is_some_and(|b| b.command == at)
                || !is_pair || header[3] != window.committed_count
                || matches!(window.scope, PairScope::Shared)
            { return Err(Refusal::PairWindow); }
            let count = header[3] as usize;
            this.charge(2 * count)?;
            let table = u64::from(header[1]) | u64::from(header[2]) << 32;
            let end = table.checked_add(8 * count as u64).ok_or(Refusal::PairWindow)?;
            let protected = this.record.input.protected.get(window.storage).ok_or(Refusal::Snapshot)?;
            if window.storage == this.record.input.lifetimes[at.buffer].storage
                || !encloses(&window.data_bounds, &(table..end)) || protected.get(table, 2 * count).is_none()
            { return Err(Refusal::PairWindow); }
            let in_pass = window.scope == PairScope::Pass;
            let command = &mut this.record.commands[at.ordinal];
            if in_pass != command.in_pass && (!in_pass || !window.opened_before_setup || at.depth != 0) {
                return Err(Refusal::PairWindow);
            }
            command.in_pass = in_pass;
            this.record.blocks.push(Block { command: at, header, table, generation: protected.storage(), window, setters: Vec::new() });
            this.pair_index = 0;
            if count == 0 { this.complete(at); }
            Ok(())
        })
    }

    /// From the two u32 reads consumed by the load, including for non-clip pairs.
    pub(in crate::gpu) fn pair(&mut self, at: Occurrence, index: u32, fetched: [u32; 2], receipt: Option<SetterReceipt>) -> Check<()> {
        self.checked(|this| {
            this.pending(at)?;
            let block = this.record.blocks.last_mut().filter(|b| b.command == at).ok_or(Refusal::PairWindow)?;
            if index != this.pair_index || index >= block.header[3] { return Err(Refusal::PairWindow); }
            let address = block.table + 8 * u64::from(index);
            let data = &this.record.input.protected[block.window.storage];
            let opcode = (block.header[0] >> 8) & 0xff;
            let context = opcode == op::LOAD_CONTEXT_REG_INDEX;
            let limit = match opcode {
                op::LOAD_SH_REG_INDEX => 0x400,
                op::LOAD_UCONFIG_REG => 0x4000,
                _ => 0x2000,
            };
            if data.get(address, 2) != Some(&fetched) { return Err(Refusal::PairChanged); }
            if fetched[0] >= limit { return Err(Refusal::Offset); }
            if context && fetched[0] == CLIP {
                let receipt = receipt.ok_or(Refusal::PairReceipt)?;
                let construction = this.record.input.lifetimes[at.buffer].construction;
                if receipt.producer != construction.producer { return Err(Refusal::Secondary); }
                if receipt.at != at || receipt.construction != construction || receipt.encoder == 0 || receipt.invocation == 0
                    || receipt.encoder_cb != construction.object || receipt.site == 0
                    || receipt.table != block.generation || receipt.index != index
                    || receipt.pair_address != address || receipt.committed_pair != fetched
                    || receipt.count_address != at.packet + 12 || receipt.committed_count != index + 1
                    || receipt.encoder.checked_add(0xfc) != Some(receipt.cached_address)
                { return Err(Refusal::PairReceipt); }
                if receipt.cached_word != fetched[1] { return Err(Refusal::CachedWord); }
                block.setters.push(receipt);
            }
            let last = index + 1 == block.header[3];
            this.pair_index += 1;
            let word = Word { command: at.ordinal, address: address + 4, value: fetched[1] };
            if context { this.set(fetched[0], word); } else if opcode == op::LOAD_SH_REG_INDEX { this.set_sh(fetched[0] as usize, Some(word)); }
            if last { this.complete(at); }
            Ok(())
        })
    }

    /// F1: take the pair table at `table` (the block `at` loads) from the copy `words` made at the bind, as immutable
    /// words. Returns the protected storage index for `PairWindow::storage`. Call after `fetch` and before
    /// `pair_window`. The copy is the exact table, `8 * count` bytes in the block's mapping. A later live re-read is
    /// compared by `Record::pair_live` (and by `pair`'s fetched words), and a difference is `PairChanged`. The same
    /// table copied twice is one storage. A range that overlaps other protected words is `Snapshot`.
    pub(in crate::gpu) fn protect_pairs(&mut self, at: Occurrence, table: u64, words: Words) -> Check<usize> {
        self.checked(|this| {
            let header: [u32; 4] = this.pending(at)?.try_into().map_err(|_| Refusal::PairWindow)?;
            let is_pair = [op::LOAD_CONTEXT_REG_INDEX, op::LOAD_SH_REG_INDEX, op::LOAD_UCONFIG_REG]
                .into_iter().any(|opcode| header[0] == pm4_hdr(opcode, 3, false));
            let count = u64::from(header[3]);
            let loaded = u64::from(header[1]) | u64::from(header[2]) << 32;
            let range = words.range();
            if !is_pair || count == 0 || table != loaded || range != (table..table + 8 * count) {
                return Err(Refusal::PairWindow);
            }
            if words.storage().mapping != this.record.capture.identity.mapping { return Err(Refusal::Snapshot); }
            let have = &this.record.input.protected;
            if let Some(index) = have.iter().position(|w| w.range() == range) {
                let same = have[index].storage() == words.storage()
                    && have[index].get(table, 2 * count as usize) == words.get(table, 2 * count as usize);
                return if same { Ok(index) } else { Err(Refusal::Snapshot) };
            }
            if have.len() >= MAX_RANGES || 2 * count as usize > MAX_WORDS { return Err(Refusal::Budget); }
            if this.protected.range(..range.end).next_back().is_some_and(|(_, end)| *end > range.start) {
                return Err(Refusal::Snapshot);
            }
            this.protected.insert(range.start, range.end);
            this.record.input.protected.push(words);
            Ok(this.record.input.protected.len() - 1)
        })
    }

    /// Record other consumed words, such as indirect draw arguments, before
    /// completing their command. The same hold owns the bytes and their identity.
    pub(in crate::gpu) fn reference(&mut self, at: Occurrence, storage: usize, address: u64, fetched: &[u32]) -> Check<()> {
        self.checked(|this| {
            this.pending(at)?;
            if fetched.is_empty() { return Err(Refusal::Snapshot); }
            this.charge(fetched.len())?;
            let data = this.record.input.protected.get(storage).ok_or(Refusal::Snapshot)?;
            if data.get(address, fetched.len()) != Some(fetched) { return Err(Refusal::StreamChanged); }
            this.record.references.push(Reference { command: at, storage, address, dwords: fetched.len() });
            Ok(())
        })
    }

    /// Call after the setup's executed operations and before the first use.
    /// Check the live six-word fold against the title append or skip candidate.
    pub(in crate::gpu) fn bind_viewport(&mut self) -> Check<[Word; 6]> {
        self.checked(|this| {
            if this.pending.is_some() || this.frames.len() != 1 || this.record.viewport_at_bind.is_some()
                || this.frames[0].next < this.record.input.setup_cursor
            { return Err(Refusal::Viewport); }
            let (write, skipped) = match &this.record.capture.viewport {
                Some(ViewportBranch::Emitted(Some(write))) => (write, false),
                Some(ViewportBranch::Skipped { predecessor_candidate: Some(write) }) => (write, true),
                _ => return Err(Refusal::Viewport),
            };
            let words = this.viewport_source(write, skipped)?;
            this.record.viewport_at_bind = Some(words);
            Ok(words)
        })
    }

    fn viewport_source(&self, write: &ViewportWrite, skipped: bool) -> Check<[Word; 6]> {
        let id = self.record.capture.identity;
        let source = write.identity;
        if source.epoch != id.epoch || source.cb != id.cb || source.generation != id.generation
            || source.mapping != id.mapping || source.producer != id.producer
        { return Err(Refusal::Identity); }
        let viewport = self.viewport().ok_or(Refusal::Viewport)?;
        for (i, word) in viewport.iter().enumerate() {
            let event = &self.record.commands[word.command];
            let index = i as u32 + VIEWPORT;
            let pair = write.slice.pairs.iter().position(|p| *p == [index, word.value]).ok_or(Refusal::Viewport)?;
            if event.at.depth != 0 || event.at.packet != write.slice.block || event.in_pass == skipped
                || word.address != write.slice.position + 8 * pair as u64 + 4 || word.value != write.words[i]
            { return Err(Refusal::Viewport); }
        }
        Ok(viewport)
    }

    fn viewport(&self) -> Option<[Word; 6]> {
        let [Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)] = self.state.viewport else { return None; };
        Some([a, b, c, d, e, f])
    }

    /// The word now current for a register of `CARD_REGS`, as a draw issued next would see it (the state `use_draw`
    /// copies). None: nobody set it since the record began or the last context clear, or it is no such register. Read
    /// only; it changes nothing and refuses nothing.
    pub(in crate::gpu) fn card_now(&self, register: u16) -> Option<Word> {
        let &slot = CARD_SLOT.get(usize::from(register)).filter(|&&slot| slot != NONE)?;
        self.state.card[usize::from(slot)]
    }

    /// The word now current for a register of `TARGET_REGS` or `COLOUR_CONTROL`, as `card_now` gives `CARD_REGS`.
    pub(in crate::gpu) fn target_now(&self, register: u16) -> Option<Word> {
        let &slot = TRACKED_SLOT.get(usize::from(register)).filter(|&&slot| slot != NONE)?;
        self.state.target[usize::from(slot)]
    }

    /// Whether the command fetched at `at` (the pending one) lies in the pass, as the record holds it. None: `at` is no
    /// command of the record.
    pub(in crate::gpu) fn in_pass_at(&self, at: Occurrence) -> Option<bool> {
        self.record.commands.get(at.ordinal).filter(|command| command.at == at).map(|command| command.in_pass)
    }

    fn writes(&mut self, at: Option<Occurrence>, evidence: Check<Vec<Write>>) -> Check<()> {
        let writes = match evidence {
            Ok(writes) => writes,
            Err(reason) => { if self.veto.is_ok() { self.veto = Err(reason); } return Ok(()); }
        };
        if writes.len() > MAX_WRITES - self.record.writes.len() { return Err(Refusal::Budget); }
        let accepted = self.record.input.accepted;
        for write in &writes {
            let wrong_submission = if at.is_some() {
                write.queue != accepted.queue || write.submission != accepted.submission
            } else {
                write.queue == accepted.queue && write.submission > accepted.submission
            };
            if write.at != at || write.range.is_empty() || write.submission == 0 || wrong_submission {
                self.veto = self.veto.and(Err(Refusal::WritesUnknown));
            } else if (at.is_some() || write.complete_through < write.submission)
                && self.protected.range(..write.range.end).next_back().is_some_and(|(_, end)| *end > write.range.start)
            {
                self.veto = self.veto.and(Err(Refusal::MemoryWrite));
            }
        }
        self.record.writes.extend(writes);
        Ok(())
    }

    /// Draws and dispatches share the existing DrawKey ordinal. The same key
    /// is checked once here and looked up unchanged by workers and retries.
    /// Write evidence is from the pinned provider for this exact occurrence.
    pub(in crate::gpu) fn use_draw(
        &mut self, at: Occurrence, key: DrawKey, issued: u32, writes: Check<Vec<Write>>,
    ) -> Check<()> {
        self.checked(|this| {
            let opcode = kind(this.pending(at)?)?;
            let draw = matches!(opcode, Some(op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2
                | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI));
            if !draw && !matches!(opcode, Some(op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT)) { return Err(Refusal::Identity); }
            let argument_words = match opcode {
                Some(op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI) => 5,
                Some(op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI) => 4,
                Some(op::DISPATCH_INDIRECT) => 3,
                _ => 0,
            };
            if issued != 0 && argument_words != 0 && !this.record.references.iter().rev()
                .take_while(|reference| reference.command == at).any(|reference| reference.dwords >= argument_words)
            { return Err(Refusal::Snapshot); }
            let accepted = this.record.input.accepted;
            let frame = this.frames.last_mut().unwrap();
            if key != (DrawKey { packet: at.packet, sequence: accepted.submission, entry: accepted.entry,
                ordinal: frame.draw_ordinal, depth: at.depth, callers: at.callers })
            { return Err(Refusal::Identity); }
            frame.draw_ordinal = frame.draw_ordinal.checked_add(1).ok_or(Refusal::Identity)?;
            this.record.commands[at.ordinal].issued = Some(issued);
            // The key of an issued fill dispatch (checked equal to the occurrence's just above): the own-packet span's
            // fill write facts are asked for exactly this execution.
            if opcode == Some(op::DISPATCH_DIRECT) && issued == 1
                && this.record.dispatches.insert((key.callers, key.packet), key).is_some()
            { return Err(Refusal::Identity); }
            // Existing DrawKey differentiates packets, but has no subdraw
            // identity. Sharing it between issued records would double-credit.
            if issued > 1 { return Err(Refusal::Identity); }
            if draw && issued == 1 {
                if this.record.commands[at.ordinal].in_pass && this.record.viewport_at_bind.is_none() {
                    return Err(Refusal::Viewport);
                }
                let words = match (opcode, this.pending(at)?) {
                    (Some(op::DRAW_INDEX_OFFSET_2), &[_, _, offset, count, _]) => this.instances.ok_or(Refusal::Unseeded).map(|instances| DrawWords {
                        offset: Word { command: at.ordinal, address: at.packet + 8, value: offset },
                        count: Word { command: at.ordinal, address: at.packet + 12, value: count },
                        instances,
                    }),
                    _ => Err(Refusal::Identity),
                };
                let context = std::array::from_fn(|i| (CARD_REGS[i], this.state.card[i].ok_or(Refusal::Unseeded)));
                let stage = std::array::from_fn(|i| (STAGE_REGS[i], this.state.stage[i].ok_or(Refusal::Unseeded)));
                let tracked = std::array::from_fn(|i| this.state.target[i].ok_or(Refusal::Unseeded));
                let item = Draw { key, at, viewport: this.viewport(), clip: this.state.clip,
                    prior_writes: this.record.writes.len(), veto: this.veto, context, stage, tracked, sh: this.sh,
                    cleared: this.state.cleared, reset_written: this.state.reset_written, words };
                if this.record.draws.insert((key.callers, key.packet), item).is_some() {
                    return Err(Refusal::Identity);
                }
            }
            this.writes(Some(at), writes)?;
            this.complete(at);
            Ok(())
        })
    }

    pub(in crate::gpu) fn memory_effect(&mut self, at: Occurrence, writes: Check<Vec<Write>>) -> Check<()> {
        self.checked(|this| {
            if !matches!(kind(this.pending(at)?)?, Some(op::WRITE_DATA | op::COPY_DATA | op::DMA_DATA)) {
                return Err(Refusal::Identity);
            }
            // A CP write may land in a register: no SH word is proven past it.
            this.sh = [None; SH_N];
            this.writes(Some(at), writes)?;
            this.complete(at);
            Ok(())
        })
    }

    pub(in crate::gpu) fn finish(mut self) -> Result<Record, RefusedSuffix> {
        let check = self.checked(|this| {
            if this.frames.len() != 1 || this.frames[0].next != this.frames[0].end || this.pending.is_some()
                || this.record.first_pass.is_none() || this.record.viewport_at_bind.is_none()
            { return Err(Refusal::Unclosed); }
            let first = this.record.first_pass.unwrap();
            if this.record.commands[first..].iter().any(|command| !command.in_pass) { return Err(Refusal::PairWindow); }
            this.record.match_clear()?;
            this.record.terminal_veto = this.veto;
            Ok(())
        });
        match check {
            Ok(()) => Ok(self.record),
            Err(_) => Err(self.failure.unwrap()),
        }
    }
}

#[cfg(test)]
pub(in crate::gpu) mod tests {
    use super::*;
    use crate::gpu::native_pass::direct::span::consumed::{AllWriters, ReadPin};
    use spot::{ClearCapture, Fill, Identity, PairSlice};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    const ROOT: u64 = 0x1000;
    const TABLE: u64 = 0x3000;
    const ENCODER: u64 = 0x5000;
    const CB: Construction = Construction { object: 23, id: 1, stamp_generation: 2, route_generation: 3, producer: 7 };
    const ACCEPTED: Accepted = Accepted { epoch: 11, queue: crate::gpu::GFX, submission: 6, entry: 1 };
    const STREAM: Storage = Storage { allocation: 1, generation: 9, mapping: 4, version: 7 };
    const DATA: Storage = Storage { allocation: 2, ..STREAM };
    const CLEAR: [u32; 5] = [pm4_hdr(op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 0];
    const DRAW: [u32; 3] = [pm4_hdr(op::DRAW_INDEX_AUTO, 2, false), 3, 2];
    const CLIP_WORD: u32 = 1 << 26;

    fn initial_clip() -> [u32; 3] { [pm4_hdr(op::SET_CONTEXT_REG, 2, false), CLIP, CLIP_WORD] }

    fn viewport_pairs() -> [[u32; 2]; 6] {
        std::array::from_fn(|i| [VIEWPORT + i as u32, i as u32 + 20])
    }

    fn header(count: u32) -> [u32; 4] { [pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), TABLE as u32, 0, count] }

    fn capture(block: u64, skipped: bool, fill: Option<u64>) -> Arc<SpotPassCapture> {
        let id = Identity { epoch: ACCEPTED.epoch, producer: CB.producer, encoder: ENCODER, cb: CB.object,
            mapping: STREAM.mapping, generation: Some(spot::Generation::Ordered(CB.route_generation)), bind_serial: 10 };
        let pairs = viewport_pairs();
        let slice = Arc::new(PairSlice { caller: 0x911f3c, source: 0x7000, block, data_cb: 0x6000,
            data_bounds: [TABLE, TABLE + 48, TABLE], arena: TABLE, table_at_append: TABLE, header_at_append: header(6),
            capacity: 6, remaining: 0, front_cursor: block + 16, first_pair: 0, position: TABLE,
            pairs: Box::new(pairs) });
        let viewport = Arc::new(ViewportWrite { identity: id, words: pairs.map(|p| p[1]), slice });
        let fills = fill.into_iter().map(|position| Fill { call: 89, groups: [1; 3], modifier: 0,
            returned_position: Some(position), result: FillResult::Emitted { position, words: CLEAR } }).collect();
        Arc::new(SpotPassCapture {
            identity: id, set: Some([0; 80]), bind: Default::default(), stencil_address: None, targets: None,
            depth: None, colours: Default::default(),
            viewport: Some(if skipped { ViewportBranch::Skipped { predecessor_candidate: Some(viewport) } }
                else { ViewportBranch::Emitted(Some(viewport)) }),
            clear: ClearCapture { fills, outcome: Some(if fill.is_some() { ClearOutcome::Fills } else { ClearOutcome::NoOp }),
                ..Default::default() },
            calls: Vec::new(), optional_drawer_taken: Some(false), raster: None, fade_return: Some(0xa130c1), refusals: Vec::new(), view: 0,
        })
    }

    fn lifetime(construction: Construction, range: Range<u64>, storage: usize) -> Lifetime {
        Lifetime { construction, cursor: range.end, accepted: range.clone(), bounds: range,
            first_use: ACCEPTED, lifecycle: Box::new([Lifecycle::Construct]), producer_history: Ok(()), storage }
    }

    fn input(words: Vec<u32>, pairs: &[[u32; 2]], setup_cursor: u64) -> Input {
        let range = ROOT..ROOT + 4 * words.len() as u64;
        let mut protected = vec![Words::immutable(STREAM, ROOT, words.into()).unwrap()];
        if !pairs.is_empty() {
            protected.push(Words::immutable(DATA, TABLE, pairs.as_flattened().into()).unwrap());
        }
        Input { accepted: ACCEPTED, lifetimes: vec![lifetime(CB, range.clone(), 0)], protected,
            prior_writes: Ok(Vec::new()), handover: None, root_window: range, root_draw_ordinal: 0, setup_cursor }
    }

    fn fetch_in(b: &mut Builder, construction: Construction, address: u64, words: &[u32]) -> Occurrence {
        b.fetch(address, words, Some(Emit { producer: construction.producer, invocation: address,
            site: 0x100, construction, destination: address, words })).unwrap()
    }

    fn fetch(b: &mut Builder, address: u64, words: &[u32]) -> Occurrence { fetch_in(b, CB, address, words) }

    fn key(at: Occurrence, ordinal: u32) -> DrawKey {
        DrawKey { packet: at.packet, sequence: ACCEPTED.submission, entry: ACCEPTED.entry,
            ordinal, depth: at.depth, callers: at.callers }
    }

    fn window(count: u32, scope: PairScope, opened_before_setup: bool) -> PairWindow {
        PairWindow { data_bounds: TABLE..TABLE + u64::from(count) * 8, opened_before_setup, scope,
            storage: 1, committed_count: count }
    }

    fn read_pairs(b: &mut Builder, address: u64, pairs: &[[u32; 2]], scope: PairScope, early: bool) {
        let count = pairs.len() as u32;
        let at = fetch(b, address, &header(count));
        b.pair_window(at, window(count, scope, early)).unwrap();
        for (i, &pair) in pairs.iter().enumerate() {
            let index = i as u32;
            let receipt = (pair[0] == CLIP).then_some(SetterReceipt { at, producer: CB.producer, construction: CB,
                encoder: ENCODER, encoder_cb: CB.object, invocation: 8, site: 19, table: DATA, index, pair_address: TABLE + 8 * i as u64,
                committed_pair: pair, count_address: address + 12, committed_count: index + 1,
                cached_address: ENCODER + 0xfc, cached_word: pair[1] });
            b.pair(at, index, pair, receipt).unwrap();
        }
    }

    /// What a `spot_fixture` pass holds, beyond the defaults (a pair load of the six viewport pairs, the clip set, one draw).
    #[derive(Clone, Copy, Default)]
    pub(in crate::gpu) struct SpotShape<'a> {
        /// Extra context pairs of the pass's pair load.
        pub pair_regs: &'a [[u32; 2]],
        /// SET_CONTEXT_REG packets (register, value) before the clip.
        pub set_regs: &'a [[u32; 2]],
        /// A CLEAR_STATE after those sets.
        pub reset: bool,
        /// The prior-writes evidence is unknown: the record is vetoed.
        pub veto: bool,
        /// A clear fill dispatch before the first draw.
        pub fill: bool,
        /// A second draw after these SET_CONTEXT_REG packets.
        pub second: Option<&'a [[u32; 2]]>,
    }

    /// A finished record of one Spot pass and the span's packets as the scan would list them (the pair load, the sets, the
    /// clip, the fill, the draws): for the own-packet span tests of `c2w::span_own`.
    pub(in crate::gpu) struct SpotFixture {
        pub record: Record,
        pub packets: Vec<crate::gpu::exec::settled::SpanPacket>,
        pub load: u64,
        pub draws: Vec<u64>,
        pub fill: Option<u64>,
    }

    pub(in crate::gpu) fn spot_fixture(shape: SpotShape<'_>) -> SpotFixture {
        let mut pairs = viewport_pairs().to_vec();
        pairs.extend_from_slice(shape.pair_regs);
        let set = |&[register, value]: &[u32; 2]| vec![pm4_hdr(op::SET_CONTEXT_REG, 2, false), register, value];
        // The packets after the pair load, in order: (words, is a draw or dispatch).
        let mut rest: Vec<(Vec<u32>, bool)> = shape.set_regs.iter().map(|r| (set(r), false)).collect();
        if shape.reset { rest.push((vec![pm4_hdr(op::CLEAR_STATE, 1, false), 0], false)); }
        rest.push((initial_clip().to_vec(), false));
        if shape.fill { rest.push((CLEAR.to_vec(), true)); }
        rest.push((DRAW.to_vec(), true));
        if let Some(sets) = shape.second {
            rest.extend(sets.iter().map(|r| (set(r), false)));
            rest.push((DRAW.to_vec(), true));
        }
        let load = header(pairs.len() as u32).to_vec();
        let mut at = ROOT + 4 * load.len() as u64;
        let placed: Vec<(u64, &Vec<u32>, bool)> = rest.iter().map(|(words, issued)| {
            let here = at;
            at += 4 * words.len() as u64;
            (here, words, *issued)
        }).collect();
        let fill = shape.fill.then(|| placed.iter().find(|(_, words, issued)| *issued && words[..] == CLEAR).unwrap().0);
        let words: Vec<u32> = load.iter().chain(rest.iter().flat_map(|(words, _)| words.iter())).copied().collect();
        let mut inp = input(words, &pairs, ROOT);
        if shape.veto { inp.prior_writes = Err(Refusal::WritesUnknown); }
        let mut b = Builder::new(capture(ROOT, false, fill), inp).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, false);
        b.bind_viewport().unwrap();
        let (mut ordinal, mut draws) = (0, Vec::new());
        for &(address, words, issued) in &placed {
            let occurrence = fetch(&mut b, address, words);
            if !issued { continue; }
            b.use_draw(occurrence, key(occurrence, ordinal), 1, Ok(Vec::new())).unwrap();
            ordinal += 1;
            if fill != Some(address) { draws.push(address); }
        }
        let record = b.finish().unwrap();
        let listed = |address: u64, words: &[u32]| crate::gpu::exec::settled::SpanPacket {
            at: address, header: words[0], first: words.get(1).copied().unwrap_or(0), second: words.get(2).copied().unwrap_or(0) };
        let packets = std::iter::once(listed(ROOT, &load)).chain(placed.iter().map(|(a, w, _)| listed(*a, w))).collect();
        SpotFixture { record, packets, load: ROOT, draws, fill }
    }

    impl Record {
        /// Test only: keeps the first `keep` protected ranges (the rest are dropped, as if never copied).
        pub(in crate::gpu) fn keep_protected(&mut self, keep: usize) { self.input.protected.truncate(keep); }
    }

    fn stage_values(record: &Record) -> Vec<[Check<u32>; 4]> {
        record.pass_draws().map(|draw| draw.stage().each_ref().map(|(_, word)| word.map(|w| w.value))).collect()
    }

    #[test]
    fn stage_registers_are_the_last_word_a_set_or_a_pair_load_gave_the_draw() {
        assert_eq!(STAGE_REGS, [0x2e5, 0x2e6, 0x290, 0x2d5]);
        let f = spot_fixture(SpotShape { pair_regs: &[[0x2e5, 0], [0x2e6, 0]], set_regs: &[[0x290, 1], [0x290, 0], [0x2d5, 1 << 23]], ..Default::default() });
        assert_eq!(stage_values(&f.record), [[Ok(0), Ok(0), Ok(0), Ok(1 << 23)]]);
        // The words are the record's: the pair loads' from the table copy, the sets' from the command buffer.
        let draw = f.record.pass_draws().next().unwrap();
        let words = draw.stage().each_ref().map(|(_, word)| word.unwrap().address);
        assert_eq!(words[0], TABLE + 8 * 6 + 4);
        assert_eq!(words[1], TABLE + 8 * 7 + 4);
        assert!(words[2] >= ROOT + 16 + 12 && words[3] > words[2]);
        assert!(draw.stage().iter().all(|(_, word)| f.record.word_storage(&word.unwrap()).is_some()));
    }

    #[test]
    fn card_now_and_target_now_read_the_word_a_draw_would_see_and_nothing_else() {
        let pairs = viewport_pairs();
        let packets = [
            set_regs(0x014, &[0x55]), set_regs(0x205, &[0x11]), state_op(1).to_vec(), set_regs(0x014, &[0x66]),
            set_regs(0x2af, &[7]), state_op(2).to_vec(), set_regs(0x202, &[0x10]), state_op(0).to_vec(),
        ];
        let words = [header(6).to_vec(), packets.concat()].concat();
        let mut b = Builder::new(capture(ROOT, false, None), input(words, &pairs, ROOT)).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, false);
        b.bind_viewport().unwrap();
        // Nobody set them yet: none, never a default. A register outside the list is none too (and a card register is no
        // target register, and the other way round).
        for register in [0x014, 0x202, 0x2af, 0x010] { assert_eq!(b.target_now(register), None, "{register:#x}"); }
        assert_eq!((b.card_now(0x205), b.card_now(0x014), b.target_now(0x205), b.card_now(0x2ff), b.target_now(0x2ff)), (None, None, None, None, None));
        let mut address = ROOT + 16;
        let mut next = |b: &mut Builder, packet: &Vec<u32>| { let at = fetch(b, address, packet); address += 4 * packet.len() as u64; at };
        let at = next(&mut b, &packets[0]);
        assert_eq!(b.target_now(0x014), Some(Word { command: at.ordinal, address: at.packet + 8, value: 0x55 }));
        assert_eq!(b.card_now(0x014), None);
        assert_eq!(b.in_pass_at(at), Some(true));
        assert_eq!(b.in_pass_at(Occurrence { ordinal: at.ordinal + 50, ..at }), None);
        assert_eq!(b.in_pass_at(Occurrence { packet: at.packet + 4, ..at }), None);
        let at = next(&mut b, &packets[1]);
        assert_eq!(b.card_now(0x205).map(|w| (w.command, w.value)), Some((at.ordinal, 0x11)));
        // A push, a set, a restore: the pushed word comes back. A pair-table register (0x2af) is tracked like the rest.
        next(&mut b, &packets[2]);
        next(&mut b, &packets[3]);
        next(&mut b, &packets[4]);
        assert_eq!((b.target_now(0x014).map(|w| w.value), b.target_now(0x2af).map(|w| w.value)), (Some(0x66), Some(7)));
        next(&mut b, &packets[5]);
        assert_eq!((b.target_now(0x014).map(|w| w.value), b.target_now(0x2af)), (Some(0x55), None));
        // CB_COLOR_CONTROL is tracked beside them; a clear drops everything, the card words too.
        next(&mut b, &packets[6]);
        assert_eq!(b.target_now(COLOUR_CONTROL).map(|w| w.value), Some(0x10));
        next(&mut b, &packets[7]);
        assert_eq!((b.target_now(0x014), b.target_now(COLOUR_CONTROL), b.card_now(0x205)), (None, None, None));
    }

    #[test]
    fn target_registers_are_the_ones_the_target_proof_reads_and_each_draw_keeps_its_colour_control() {
        assert_eq!(TARGET_REGS.len(), 15);
        let mut all = TARGET_REGS.to_vec();
        all.extend([COLOUR_CONTROL, WINDOW_OFFSET, INDX_OFFSET, DEPTH_CLEAR, STENCIL_CLEAR]);
        assert_eq!(all, TRACKED_REGS);
        let mut sorted = all.clone();
        sorted.sort_unstable();
        assert!(sorted.windows(2).all(|pair| pair[0] != pair[1]), "a register twice");
        for (i, &register) in all.iter().enumerate() { assert_eq!(TRACKED_SLOT[usize::from(register)], i as u8); }
        assert_eq!(TRACKED_SLOT.iter().filter(|&&slot| slot != NONE).count(), 20);
        let packets = [
            OFFSET_DRAW.to_vec(), set_regs(COLOUR_CONTROL.into(), &[0x10]), OFFSET_DRAW.to_vec(),
            state_op(1).to_vec(), set_regs(COLOUR_CONTROL.into(), &[0x30]), OFFSET_DRAW.to_vec(), state_op(2).to_vec(),
            OFFSET_DRAW.to_vec(),
        ];
        let (record, at, _) = scenario(|_| (), &packets);
        let seen: Vec<_> = record.pass_draws().map(|draw| draw.colour_control().map(|word| word.value)).collect();
        assert_eq!(seen, [Err(Refusal::Unseeded), Ok(0x10), Ok(0x30), Ok(0x10)]);
        // The word is the one the packet set, from the command buffer.
        let first = record.pass_draws().nth(1).unwrap().colour_control().unwrap();
        assert_eq!((first.command, first.address), (at[1].ordinal, at[1].packet + 8));
    }

    fn set_sh(first: u32, values: &[u32]) -> Vec<u32> {
        [&[pm4_hdr(op::SET_SH_REG, 1 + values.len() as u32, false), first][..], values].concat()
    }

    #[test]
    fn sh_words_are_tracked_apart_from_the_context_and_survive_a_clear_and_a_restore() {
        let packets = [
            OFFSET_DRAW.to_vec(), set_sh(0x8c + 2, &[7, 8]), set_sh(0xc8, &[0x1234, 0x56]), set_sh(0x0c, &[0xaa]), OFFSET_DRAW.to_vec(),
            state_op(3).to_vec(), OFFSET_DRAW.to_vec(), state_op(2).to_vec(), set_sh(0x8c + 2, &[9]), OFFSET_DRAW.to_vec(),
        ];
        let (record, at, _) = scenario(|_| (), &packets);
        let value = |draw: &Draw, register| draw.sh_word(register).map(|word| word.value);
        let draws: Vec<_> = record.pass_draws().collect();
        // Before any set: unseeded, never a default.
        assert_eq!((value(draws[0], 0x8e), value(draws[0], 0xc8), value(draws[0], 0x0c)), (None, None, None));
        assert_eq!((value(draws[1], 0x8e), value(draws[1], 0x8f), value(draws[1], 0xc8), value(draws[1], 0xc9), value(draws[1], 0x0c)),
            (Some(7), Some(8), Some(0x1234), Some(0x56), Some(0xaa)));
        // A push-clear is a context clear: the SH words stand (they are not context state).
        assert_eq!((value(draws[2], 0x8e), value(draws[2], 0x0c)), (Some(7), Some(0xaa)));
        // The restore does not bring older SH values back: the last set stands.
        assert_eq!(value(draws[3], 0x8e), Some(9));
        // The word is the packet's own, from the command buffer; a register outside the tracked set is none.
        let first = draws[1].sh_word(0x8e).unwrap();
        assert_eq!((first.command, first.address), (at[1].ordinal, at[1].packet + 8));
        assert_eq!(draws[1].sh_word(0x30), None);
    }

    #[test]
    fn a_set_sh_reg_index_with_an_index_and_a_cp_register_write_unseed_the_sh_words() {
        let indexed = |first: u32, value: u32| vec![pm4_hdr(op::SET_SH_REG_INDEX, 2, false), first, value];
        let packets = [set_sh(0x8e, &[7]), OFFSET_DRAW.to_vec(), indexed(0x8e, 8), OFFSET_DRAW.to_vec(), indexed(0x8e | 1 << 28, 9),
            OFFSET_DRAW.to_vec()];
        let (record, _, _) = scenario(|_| (), &packets);
        let seen: Vec<_> = record.pass_draws().map(|draw| draw.sh_word(0x8e).map(|word| word.value)).collect();
        assert_eq!(seen, [Some(7), Some(8), None], "index 0 is a plain set; any other index leaves the register unseeded");
    }

    #[test]
    fn the_reset_gate_needs_a_clear_on_the_chain_and_no_write_after_it() {
        let regs = [0x30e, 0x30f, 0x2dc];
        let gate = |record: &Record| regs.map(|r| record.cleared_unwritten(r));
        // No clear anywhere: nothing stands, written or not.
        let f = spot_fixture(SpotShape::default());
        assert_eq!((f.record.cleared(), gate(&f.record)), (false, [false; 3]));
        // A clear before the draw, nothing written: all three stand.
        let f = spot_fixture(SpotShape { reset: true, ..Default::default() });
        assert_eq!((f.record.cleared(), gate(&f.record)), (true, [true; 3]));
        // A write before the clear is wiped by it; a write after it is not.
        let f = spot_fixture(SpotShape { set_regs: &[[0x30e, 1], [0x2dc, 1]], reset: true, ..Default::default() });
        assert_eq!(gate(&f.record), [true; 3]);
        let f = spot_fixture(SpotShape { pair_regs: &[[0x30f, !0]], reset: true, ..Default::default() });
        assert_eq!(gate(&f.record), [true; 3], "the pair load comes before the clear too");
        let f = spot_fixture(SpotShape { reset: true, second: Some(&[[0x2dc, 1]]), ..Default::default() });
        assert_eq!(gate(&f.record), [true, true, false], "a write after the clear, seen by the second draw");
        // A register outside the three is never proven.
        assert!(!f.record.cleared_unwritten(0x205));
        // The clear is on the context chain: a restore past it loses it.
        let packets = [state_op(1).to_vec(), state_op(0).to_vec(), OFFSET_DRAW.to_vec(), state_op(2).to_vec(), OFFSET_DRAW.to_vec()];
        let (record, _, _) = scenario(|_| (), &packets);
        let seen: Vec<_> = record.pass_draws().map(Draw::cleared).collect();
        assert_eq!(seen, [true, false]);
        assert!(!record.cleared() && !record.cleared_unwritten(0x30e));
    }

    #[test]
    fn the_window_vertex_and_clear_registers_are_tracked_words_of_the_draw() {
        let packets = [
            OFFSET_DRAW.to_vec(), set_regs(WINDOW_OFFSET.into(), &[0]), set_regs(INDX_OFFSET.into(), &[3]),
            set_regs(DEPTH_CLEAR.into(), &[0x3f80_0000]), set_regs(STENCIL_CLEAR.into(), &[0]), OFFSET_DRAW.to_vec(),
        ];
        let (record, _, _) = scenario(|_| (), &packets);
        let draws: Vec<_> = record.pass_draws().collect();
        for register in [WINDOW_OFFSET, INDX_OFFSET, DEPTH_CLEAR, STENCIL_CLEAR] { assert_eq!(draws[0].tracked(register), None); }
        assert_eq!([WINDOW_OFFSET, INDX_OFFSET, DEPTH_CLEAR, STENCIL_CLEAR].map(|r| draws[1].tracked(r).map(|w| w.value)),
            [Some(0), Some(3), Some(0x3f80_0000), Some(0)]);
        // A register that is not tracked is none, even when set.
        assert_eq!(draws[1].tracked(0x205), None);
    }

    #[test]
    fn the_fill_dispatch_keeps_the_key_use_draw_checked_and_nothing_else_has_one() {
        let f = spot_fixture(SpotShape { fill: true, ..Default::default() });
        let fill = *f.record.clear().first().unwrap();
        assert_eq!(fill.packet, f.fill.unwrap());
        // The fill is the first draw or dispatch of the root buffer: ordinal 0, the draw after it is ordinal 1.
        assert_eq!(f.record.dispatch_key(fill), Some(key(fill, 0)));
        let draw = f.record.pass_draws().next().unwrap();
        assert_eq!(draw.key, key(draw.at, 1));
        // A draw is no dispatch; an occurrence that is not the fill's (another depth) has no key.
        assert_eq!(f.record.dispatch_key(draw.at), None);
        assert_eq!(f.record.dispatch_key(Occurrence { depth: 1, ..fill }), None);
        // No fill: no dispatch key.
        let f = spot_fixture(SpotShape::default());
        assert!(f.record.dispatches.is_empty());
    }

    #[test]
    fn a_stage_register_nobody_set_is_unseeded_never_a_default_and_a_clear_drops_them() {
        let f = spot_fixture(SpotShape { pair_regs: &[[0x2e5, 0]], ..Default::default() });
        assert_eq!(stage_values(&f.record), [[Ok(0), Err(Refusal::Unseeded), Err(Refusal::Unseeded), Err(Refusal::Unseeded)]]);
        let f = spot_fixture(SpotShape { set_regs: &[[0x2e5, 0], [0x2e6, 0], [0x290, 0], [0x2d5, 0]], reset: true, ..Default::default() });
        assert_eq!(stage_values(&f.record), [[Err(Refusal::Unseeded); 4]]);
        let f = spot_fixture(SpotShape { set_regs: &[[0x2e5, 0], [0x2e6, 0], [0x290, 0], [0x2d5, 0]], ..Default::default() });
        assert_eq!(stage_values(&f.record), [[Ok(0); 4]]);
    }

    #[test]
    fn each_draw_keeps_the_stage_registers_as_set_when_it_issued() {
        let f = spot_fixture(SpotShape { set_regs: &[[0x2e5, 0], [0x2e6, 0], [0x290, 0], [0x2d5, 0]], second: Some(&[[0x2e5, 1]]), ..Default::default() });
        assert_eq!(stage_values(&f.record), [[Ok(0); 4], [Ok(1), Ok(0), Ok(0), Ok(0)]]);
    }

    #[test]
    fn recorded_spot_pass_orders_clear_context_and_draw() {
        let pairs = viewport_pairs();
        let push = [pm4_hdr(op::NOP, 3, false), DS_MAGIC, pop::CONTEXT_STATE, 1];
        let restore = [pm4_hdr(op::NOP, 3, false), DS_MAGIC, pop::CONTEXT_STATE, 2];
        let reset = [pm4_hdr(op::CLEAR_STATE, 1, false), 0];
        let words = [&header(6)[..], &initial_clip(), &CLEAR, &push, &reset, &restore, &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, false, Some(ROOT + 28)), input(words, &pairs, ROOT)).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, false);
        b.bind_viewport().unwrap();
        fetch(&mut b, ROOT + 16, &initial_clip());
        let clear = fetch(&mut b, ROOT + 28, &CLEAR);
        b.use_draw(clear, key(clear, 0), 1, Ok(Vec::new())).unwrap();
        let push_at = fetch(&mut b, ROOT + 48, &push);
        fetch(&mut b, ROOT + 64, &reset);
        let restore_at = fetch(&mut b, ROOT + 72, &restore);
        let draw = fetch(&mut b, ROOT + 88, &DRAW);
        let k = key(draw, 1);
        b.use_draw(draw, k, 1, Ok(Vec::new())).unwrap();
        let record = b.finish().unwrap();
        assert_eq!(record.clear(), &[clear]);
        assert_eq!(record.commands()[restore_at.ordinal].context, Some(Context::Restore { push: push_at.ordinal }));
        assert_eq!(record.command_words(draw.ordinal), Some(DRAW.as_slice()));
        assert_eq!(record.clip(ACCEPTED, CB, &k), Ok(1));
        assert_eq!(record.clip(ACCEPTED, CB, &DrawKey { ordinal: 0, ..k }), Err(Refusal::Identity));
        assert_eq!(record.clip(Accepted { epoch: 12, ..ACCEPTED }, CB, &k), Err(Refusal::Identity));
    }

    #[test]
    fn cache_skip_needs_the_executed_predecessor() {
        let pairs = viewport_pairs();
        let words = [&header(6)[..], &initial_clip(), &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, true, None), input(words.clone(), &pairs, ROOT + 16)).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Prefix, true);
        let viewport = b.bind_viewport().unwrap();
        assert_eq!(viewport.map(|word| (word.command, word.value)), pairs.map(|p| (0, p[1])));
        fetch(&mut b, ROOT + 16, &initial_clip());
        let draw = fetch(&mut b, ROOT + 28, &DRAW);
        b.use_draw(draw, key(draw, 0), 1, Ok(Vec::new())).unwrap();
        assert_eq!(b.finish().unwrap().first_pass(), Some(1));

        let mut b = Builder::new(capture(ROOT, true, None), input(words, &pairs, ROOT + 16)).unwrap();
        assert_eq!(b.bind_viewport(), Err(Refusal::Viewport));
    }

    #[test]
    fn early_header_uses_final_count_and_same_setter_receipt() {
        let pairs = [viewport_pairs().as_slice(), &[[CLIP, CLIP_WORD]]].concat();
        let words = [&header(7)[..], &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, false, None), input(words.clone(), &pairs, ROOT + 16)).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, true);
        b.bind_viewport().unwrap();
        let draw = fetch(&mut b, ROOT + 16, &DRAW);
        b.use_draw(draw, key(draw, 0), 1, Ok(Vec::new())).unwrap();
        let record = b.finish().unwrap();
        assert_eq!(record.first_pass(), Some(0));
        assert_eq!(record.pairs(0), Some(pairs.as_slice()));
        assert_eq!(record.blocks()[0].setters[0].cached_word, CLIP_WORD);
        assert_eq!(record.clip(ACCEPTED, CB, &key(draw, 0)), Ok(1));

        let mut b = Builder::new(capture(ROOT, false, None), input(words, &pairs, ROOT + 16)).unwrap();
        let at = fetch(&mut b, ROOT, &header(7));
        assert_eq!(b.pair_window(at, window(7, PairScope::Shared, true)), Err(Refusal::PairWindow));
    }

    struct Clock(AtomicU64);
    struct Pin;
    impl ReadPin for Pin {}
    impl AllWriters for Clock {
        fn try_pin(&self, storage: Storage, _: Range<u64>) -> Result<Box<dyn ReadPin>, PinFailure> {
            let version = self.0.load(Relaxed);
            if version == u64::MAX { return Err(PinFailure::Unproven); }
            if storage != (Storage { version, ..STREAM }) { return Err(PinFailure::Changed); }
            Ok(Box::new(Pin))
        }
    }

    #[test]
    fn change_and_restore_cannot_pin_old_words() {
        let clock = Clock(AtomicU64::new(STREAM.version));
        let mut words = DRAW;
        assert!(Words::versioned(STREAM, ROOT, words.len(), &clock, || Some(words.into())).is_ok());
        words[1] += 1;
        clock.0.fetch_add(1, Relaxed);
        words[1] -= 1;
        clock.0.fetch_add(1, Relaxed);
        assert_eq!(words, DRAW);
        let changed = Words::versioned(STREAM, ROOT, words.len(), &clock, || panic!("read changed words"));
        assert!(matches!(changed, Err(PinFailure::Changed)));
        clock.0.store(u64::MAX, Relaxed);
        let lost = Words::versioned(Storage { version: u64::MAX, ..STREAM }, ROOT, words.len(), &clock, || panic!("read lost words"));
        assert!(matches!(lost, Err(PinFailure::Unproven)));
    }

    #[test]
    fn exhaustion_refuses_the_suffix_and_dependent_writes() {
        let words = [&header(9000)[..], &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, false, None), input(words, &viewport_pairs(), ROOT)).unwrap();
        let block = fetch(&mut b, ROOT, &header(9000));
        assert_eq!(b.pair_window(block, window(9000, PairScope::Pass, false)), Err(Refusal::Budget));
        let refused = RefusedSuffix { from: 0, reason: Refusal::Budget, writes: Refusal::WritesUnknown };
        assert_eq!(b.refused_suffix(), Some(refused));
        assert_eq!(b.fetch(ROOT + 16, &DRAW, None), Err(Refusal::Budget));
        assert!(matches!(b.finish(), Err(reason) if reason == refused));
    }

    #[test]
    fn off_does_not_read_capture_or_construct_input() {
        assert!(matches!(start(false, || panic!("read capture"), || panic!("build input")), Ok(None)));
    }

    #[test]
    fn chain_returns_to_root_only_after_both_child_edges_close() {
        let call = [pm4_hdr(op::INDIRECT_BUFFER, 3, false), 0x2000, 0, 4];
        let chain = [call[0], 0x2400, 0, 3 | 1 << 20];
        let pairs = viewport_pairs();
        let root = [&header(6)[..], &initial_clip(), &call, &DRAW].concat();
        let mut input = input(root, &pairs, ROOT);
        let children = [
            (0x2000, chain.as_slice(), Construction { object: 24, id: 2, ..CB }),
            (0x2400, DRAW.as_slice(), Construction { object: 25, id: 3, ..CB }),
        ];
        for (i, &(start, words, construction)) in children.iter().enumerate() {
            let storage = input.protected.len();
            let backing = Storage { allocation: 3 + i as u64, ..STREAM };
            let protected = Words::immutable(backing, start, words.into()).unwrap();
            input.lifetimes.push(lifetime(construction, protected.range(), storage));
            input.protected.push(protected);
        }
        let mut b = Builder::new(capture(ROOT, false, None), input).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, false);
        b.bind_viewport().unwrap();
        fetch(&mut b, ROOT + 16, &initial_clip());
        let outer = fetch(&mut b, ROOT + 28, &call);
        b.child(outer, 1).unwrap();
        let inner = fetch_in(&mut b, children[0].2, 0x2000, &chain);
        b.child(inner, 2).unwrap();
        let child_draw = fetch_in(&mut b, children[1].2, 0x2400, &DRAW);
        b.use_draw(child_draw, key(child_draw, 0), 1, Ok(Vec::new())).unwrap();
        b.child_end().unwrap();
        b.child_end().unwrap();
        let draw = fetch(&mut b, ROOT + 44, &DRAW);
        b.use_draw(draw, key(draw, 0), 1, Ok(Vec::new())).unwrap();
        let record = b.finish().unwrap();
        assert_eq!(record.children()[0].return_order, Some(1));
        assert_eq!(record.children()[1].return_order, Some(0));
        assert_eq!(record.children()[1].returned_before, Some(draw.ordinal));
        assert_eq!(record.clip(ACCEPTED, children[1].2, &key(child_draw, 0)), Ok(1));
        assert_eq!(record.clip(ACCEPTED, CB, &key(child_draw, 0)), Err(Refusal::Identity));
    }

    // ----- round 2 T2: the context-word table and the pair protection

    const SET: u32 = op::SET_CONTEXT_REG;
    const OFFSET_DRAW: [u32; 5] = [pm4_hdr(op::DRAW_INDEX_OFFSET_2, 4, false), 9, 4, 5, 0];

    fn set_regs(first: u32, values: &[u32]) -> Vec<u32> {
        [&[pm4_hdr(SET, 1 + values.len() as u32, false), first][..], values].concat()
    }

    fn num_instances(n: u32) -> [u32; 2] { [pm4_hdr(op::NUM_INSTANCES, 1, false), n] }

    fn state_op(operation: u32) -> [u32; 4] { [pm4_hdr(op::NOP, 3, false), DS_MAGIC, pop::CONTEXT_STATE, operation] }

    fn is_draw(words: &[u32]) -> bool {
        matches!((words[0] >> 8) & 0xff, op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2)
    }

    /// The viewport pair block, then `packets` in order; each draw packet is used. Returns the record, the packet
    /// occurrences and the draw keys in order.
    fn scenario(input_edit: impl FnOnce(&mut Input), packets: &[Vec<u32>]) -> (Record, Vec<Occurrence>, Vec<DrawKey>) {
        let pairs = viewport_pairs();
        let words = [header(6).to_vec(), packets.concat()].concat();
        let mut input = input(words, &pairs, ROOT);
        input_edit(&mut input);
        let mut b = Builder::new(capture(ROOT, false, None), input).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, false);
        b.bind_viewport().unwrap();
        let (mut address, mut ordinal) = (ROOT + 16, 0);
        let (mut occurrences, mut keys) = (Vec::new(), Vec::new());
        for packet in packets {
            let at = fetch(&mut b, address, packet);
            if is_draw(packet) {
                let k = key(at, ordinal);
                b.use_draw(at, k, 1, Ok(Vec::new())).unwrap();
                keys.push(k);
                ordinal += 1;
            }
            occurrences.push(at);
            address += 4 * packet.len() as u64;
        }
        (b.finish().unwrap(), occurrences, keys)
    }

    fn ctx(record: &Record, k: &DrawKey, register: u16) -> Check<Word> {
        let table = record.draw_context(k).unwrap();
        let (found, word) = table[CARD_REGS.iter().position(|&r| r == register).unwrap()];
        assert_eq!(found, register);
        word
    }

    #[test]
    fn register_lists_are_the_lowering_lists() {
        assert_eq!(WITNESS_REGS.len(), 34);
        assert_eq!(CARD_REGS.len(), 43);
        assert_eq!(WITNESS_REGS[..3], [0x204, 0x010, 0x011]);
        assert_eq!(WITNESS_REGS[3..7], [0x201, 0x292, 0x293, 0x2f8]);
        assert_eq!(WITNESS_REGS[8..14], [0x10f, 0x110, 0x111, 0x112, 0x113, 0x114]);
        assert_eq!(WITNESS_REGS[26], 0x10d);
        assert_eq!(WITNESS_REGS[27..], [0x205, 0x203, 0x2df, 0x2e0, 0x2e1, 0x2e2, 0x2e3]);
        assert_eq!(CARD_REGS[..34], WITNESS_REGS);
        assert_eq!(CARD_REGS[34..], [0x08e, 0x1e0, 0x1e1, 0x1e2, 0x1e3, 0x1e4, 0x1e5, 0x1e6, 0x1e7]);
        let mut sorted = CARD_REGS;
        sorted.sort_unstable();
        assert!(sorted.windows(2).all(|pair| pair[0] != pair[1]), "a register twice");
        for (i, &register) in CARD_REGS.iter().enumerate() {
            assert_eq!(CARD_SLOT[usize::from(register)], i as u8);
        }
        assert_eq!(CARD_SLOT.iter().filter(|&&slot| slot != NONE).count(), 43);
    }

    #[test]
    fn draw_context_and_words_carry_set_words_and_refuse_unread() {
        let packets = [
            set_regs(CLIP, &[CLIP_WORD]), set_regs(0x205, &[0x11]), set_regs(0x1e0, &[0, 0x4000_0000]),
            num_instances(3).to_vec(), OFFSET_DRAW.to_vec(),
        ];
        let (record, at, keys) = scenario(|_| (), &packets);
        let k = keys[0];
        // A SET_CONTEXT_REG word keeps the address it was read from (the guest address).
        assert_eq!(ctx(&record, &k, 0x205), Ok(Word { command: at[1].ordinal, address: at[1].packet + 8, value: 0x11 }));
        assert_eq!(ctx(&record, &k, 0x1e1), Ok(Word { command: at[2].ordinal, address: at[2].packet + 12, value: 0x4000_0000 }));
        assert_eq!(ctx(&record, &k, 0x204).map(|w| w.value), Ok(CLIP_WORD));
        // A pair word (the viewport) is read from the table.
        assert_eq!(ctx(&record, &k, 0x111).map(|w| (w.address, w.value)), Ok((TABLE + 8 * 2 + 4, 22)));
        // Never set: unread, not a default.
        for register in [0x203, 0x08e, 0x1e2, 0x2e3, 0x000, 0x10c] {
            assert_eq!(ctx(&record, &k, register), Err(Refusal::Unseeded), "{register:#x}");
        }
        let words = record.draw_words(&k).unwrap();
        assert_eq!((words.offset.value, words.count.value, words.instances.value), (4, 5, 3));
        assert_eq!((words.offset.address, words.count.address), (at[4].packet + 8, at[4].packet + 12));
        assert_eq!(words.instances.address, at[3].packet + 4);
        assert_eq!(record.pass_draws().map(|d| d.key).collect::<Vec<_>>(), keys);
        assert_eq!(Refusal::Unseeded.name(), "clip_stamp_unseeded");
        assert_eq!(record.mapping(), STREAM.mapping);
        assert_eq!(record.generation(0), STREAM.generation);
        assert_eq!(record.generation(1), DATA.generation);
        assert_eq!(record.generation(9), 0);
        assert_eq!(record.word_storage(&ctx(&record, &k, 0x205).unwrap()), Some(0));
        assert_eq!(record.word_storage(&ctx(&record, &k, 0x111).unwrap()), Some(1));
    }

    #[test]
    fn context_words_follow_push_clear_restore_and_instances_follow_clear() {
        let packets = [
            set_regs(0x205, &[1]), num_instances(2).to_vec(), state_op(1).to_vec(),
            vec![pm4_hdr(op::CLEAR_STATE, 1, false), 0], OFFSET_DRAW.to_vec(),
            state_op(2).to_vec(), OFFSET_DRAW.to_vec(), num_instances(7).to_vec(), OFFSET_DRAW.to_vec(),
        ];
        let (record, at, keys) = scenario(|_| (), &packets);
        assert_eq!(ctx(&record, &keys[0], 0x205), Err(Refusal::Unseeded));
        assert_eq!(record.draw_words(&keys[0]), Err(Refusal::Unseeded));
        assert_eq!(ctx(&record, &keys[1], 0x205).map(|w| (w.value, w.command)), Ok((1, at[0].ordinal)));
        assert_eq!(record.draw_words(&keys[1]), Err(Refusal::Unseeded));
        assert_eq!(record.draw_words(&keys[2]).map(|w| w.instances.value), Ok(7));
        assert_eq!(record.pass_draws().count(), 3);
    }

    #[test]
    fn written_registers_are_those_any_packet_set() {
        let packets = [set_regs(0x205, &[1]), vec![pm4_hdr(op::CLEAR_STATE, 1, false), 0], OFFSET_DRAW.to_vec(), set_regs(0x2e0, &[4, 5])];
        let packets = [vec![num_instances(1).to_vec()], packets.to_vec()].concat();
        let (record, ..) = scenario(|_| (), &packets);
        assert!(!record.unwritten(0x205));
        assert!(!record.unwritten(0x2e0) && !record.unwritten(0x2e1));
        // The context pair loads count (the viewport words came through the table).
        assert!(!record.unwritten(0x10f) && !record.unwritten(0x114));
        assert!(record.unwritten(0x203) && record.unwritten(0x2e2) && record.unwritten(0x201));
        // A clear is not a write, and a register outside the file is never proven unwritten.
        assert!(record.unwritten(0x2f8));
        assert!(!record.unwritten(0x2000) && !record.unwritten(u16::MAX));
    }

    #[test]
    fn draw_accessors_refuse_other_draws_wrong_keys_and_vetoed_evidence() {
        let packets = [num_instances(1).to_vec(), DRAW.to_vec(), OFFSET_DRAW.to_vec()];
        let (record, _, keys) = scenario(|_| (), &packets);
        // An index-auto draw has no offset words; the context is still its own.
        assert_eq!(record.draw_words(&keys[0]), Err(Refusal::Identity));
        assert!(record.draw_context(&keys[0]).is_ok());
        assert_eq!(record.draw_words(&keys[1]).map(|w| w.offset.value), Ok(4));
        let stray = DrawKey { sequence: keys[1].sequence + 1, ..keys[1] };
        assert_eq!(record.draw_words(&stray).err(), Some(Refusal::Identity));
        assert_eq!(record.draw_context(&stray).err(), Some(Refusal::Identity));
        let unknown = DrawKey { packet: keys[1].packet + 4, ..keys[1] };
        assert_eq!(record.draw_context(&unknown).err(), Some(Refusal::Identity));
        // No write evidence before the bind: the words are not proven to be the words the title issued.
        let (vetoed, _, keys) = scenario(|input| input.prior_writes = Err(Refusal::WritesUnknown), &packets);
        assert_eq!(vetoed.draw_context(&keys[1]).err(), Some(Refusal::WritesUnknown));
        assert_eq!(vetoed.draw_words(&keys[1]).err(), Some(Refusal::WritesUnknown));
    }

    #[test]
    fn a_draw_with_no_num_instances_is_unread() {
        let (record, _, keys) = scenario(|_| (), &[OFFSET_DRAW.to_vec()]);
        assert_eq!(record.draw_words(&keys[0]), Err(Refusal::Unseeded));
        assert!(record.draw_context(&keys[0]).is_ok());
    }

    fn data_copy(pairs: &[[u32; 2]]) -> Words { Words::immutable(DATA, TABLE, pairs.as_flattened().into()).unwrap() }

    fn header_builder() -> (Builder, Occurrence) {
        let words = [&header(6)[..], &header(6)].concat();
        let mut b = Builder::new(capture(ROOT, false, None), input(words, &[], ROOT)).unwrap();
        let at = fetch(&mut b, ROOT, &header(6));
        (b, at)
    }

    #[test]
    fn protected_pair_copy_is_what_the_walk_and_the_record_read() {
        let pairs = viewport_pairs();
        let (mut b, at) = header_builder();
        let storage = b.protect_pairs(at, TABLE, data_copy(&pairs)).unwrap();
        assert_eq!(storage, 1);
        b.pair_window(at, PairWindow { storage, ..window(6, PairScope::Pass, false) }).unwrap();
        for (i, &pair) in pairs.iter().enumerate() {
            let mut live = pair;
            if i == 3 {
                // The live re-read differs from the copy: the walk is vetoed, never silently using the live word.
                live[1] += 1;
                assert_eq!(b.pair(at, i as u32, live, None), Err(Refusal::PairChanged));
                assert_eq!(Refusal::PairChanged.name(), "clip_pair_changed_at_use");
                return;
            }
            b.pair(at, i as u32, live, None).unwrap();
        }
    }

    #[test]
    fn protected_pair_copy_records_and_compares_a_live_reread() {
        let pairs = viewport_pairs();
        let words = [&header(6)[..], &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, false, None), input(words, &[], ROOT)).unwrap();
        let at = fetch(&mut b, ROOT, &header(6));
        let storage = b.protect_pairs(at, TABLE, data_copy(&pairs)).unwrap();
        b.pair_window(at, PairWindow { storage, ..window(6, PairScope::Pass, false) }).unwrap();
        for (i, &pair) in pairs.iter().enumerate() { b.pair(at, i as u32, pair, None).unwrap(); }
        b.bind_viewport().unwrap();
        let draw = fetch(&mut b, ROOT + 16, &DRAW);
        b.use_draw(draw, key(draw, 0), 1, Ok(Vec::new())).unwrap();
        let record = b.finish().unwrap();
        // The record's pairs are the copy, and the block's table, address and storage are the guest ones.
        assert_eq!(record.pairs(0), Some(pairs.as_slice()));
        assert_eq!(record.blocks()[0].window.storage, storage);
        assert_eq!(record.blocks()[0].table, TABLE);
        assert_eq!(record.generation(storage), DATA.generation);
        let live = pairs.as_flattened();
        assert_eq!(record.pair_live(0, live), Ok(()));
        let mut changed = live.to_vec();
        changed[11] ^= 1;
        assert_eq!(record.pair_live(0, &changed), Err(Refusal::PairChanged));
        assert_eq!(record.pair_live(0, &live[..10]), Err(Refusal::PairChanged));
        assert_eq!(record.pair_live(1, live), Err(Refusal::PairWindow));
        // The draw keeps the guest packet address.
        assert_eq!(record.draw_context(&key(draw, 0)).map(|_| ()), Ok(()));
        assert_eq!(record.word_storage(&record.draw_context(&key(draw, 0)).unwrap()[8].1.unwrap()), Some(storage));
    }

    #[test]
    fn a_table_loaded_twice_is_one_copy_and_a_different_copy_is_refused() {
        let pairs = viewport_pairs();
        let (mut b, first) = header_builder();
        let storage = b.protect_pairs(first, TABLE, data_copy(&pairs)).unwrap();
        b.pair_window(first, PairWindow { storage, ..window(6, PairScope::Pass, false) }).unwrap();
        for (i, &pair) in pairs.iter().enumerate() { b.pair(first, i as u32, pair, None).unwrap(); }
        let second = fetch(&mut b, ROOT + 16, &header(6));
        assert_eq!(b.protect_pairs(second, TABLE, data_copy(&pairs)), Ok(storage));
        let mut other = pairs;
        other[5][1] += 1;
        assert_eq!(b.protect_pairs(second, TABLE, data_copy(&other)), Err(Refusal::Snapshot));
    }

    #[test]
    fn protect_pairs_refuses_the_wrong_table_range_mapping_and_packet() {
        let pairs = viewport_pairs();
        let (mut b, at) = header_builder();
        assert_eq!(b.protect_pairs(at, TABLE + 8, data_copy(&pairs)), Err(Refusal::PairWindow));
        let (mut b, at) = header_builder();
        let short = Words::immutable(DATA, TABLE, pairs[..5].as_flattened().into()).unwrap();
        assert_eq!(b.protect_pairs(at, TABLE, short), Err(Refusal::PairWindow));
        let (mut b, at) = header_builder();
        let elsewhere = Words::immutable(Storage { mapping: 5, ..DATA }, TABLE, pairs.as_flattened().into()).unwrap();
        assert_eq!(b.protect_pairs(at, TABLE, elsewhere), Err(Refusal::Snapshot));
        // The copy may not overlap other protected words.
        let words = [&header(6)[..], &header(6)].concat();
        let mut crowded = input(words, &[], ROOT);
        let neighbour = Storage { allocation: 3, ..STREAM };
        crowded.protected.push(Words::immutable(neighbour, TABLE + 16, vec![0u32; 4].into()).unwrap());
        let mut b = Builder::new(capture(ROOT, false, None), crowded).unwrap();
        let at = fetch(&mut b, ROOT, &header(6));
        assert_eq!(b.protect_pairs(at, TABLE, data_copy(&pairs)), Err(Refusal::Snapshot));
        // Only a pair load packet takes a copy.
        let words = [&header(6)[..], &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, false, None), input(words, &pairs, ROOT)).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, false);
        let draw = fetch(&mut b, ROOT + 16, &DRAW);
        assert_eq!(b.protect_pairs(draw, TABLE, data_copy(&pairs)), Err(Refusal::PairWindow));
    }

    #[test]
    fn reference_words_come_from_the_protected_copy() {
        let words = [&header(6)[..], &DRAW].concat();
        let pairs = viewport_pairs();
        let mut b = Builder::new(capture(ROOT, false, None), input(words, &pairs, ROOT)).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, false);
        b.bind_viewport().unwrap();
        let draw = fetch(&mut b, ROOT + 16, &DRAW);
        b.reference(draw, 0, ROOT + 20, &DRAW[1..]).unwrap();
        b.use_draw(draw, key(draw, 0), 1, Ok(Vec::new())).unwrap();
        let record = b.finish().unwrap();
        assert_eq!(record.reference_words(&record.references()[0]), Some(&DRAW[1..]));
        let stray = Reference { command: draw, storage: 0, address: ROOT + 20, dwords: 40 };
        assert_eq!(record.reference_words(&stray), None);
    }
}

impl Record {
    pub(in crate::gpu) fn accepted(&self) -> Accepted { self.input.accepted }
    pub(in crate::gpu) fn lifetimes(&self) -> &[Lifetime] { &self.input.lifetimes }
    pub(in crate::gpu) fn protected(&self) -> &[Words] { &self.input.protected }
    pub(in crate::gpu) fn commands(&self) -> &[Command] { &self.commands }
    pub(in crate::gpu) fn children(&self) -> &[Child] { &self.children }
    pub(in crate::gpu) fn blocks(&self) -> &[Block] { &self.blocks }
    pub(in crate::gpu) fn references(&self) -> &[Reference] { &self.references }
    pub(in crate::gpu) fn writes(&self) -> &[Write] { &self.writes }
    pub(in crate::gpu) fn first_pass(&self) -> Option<usize> { self.first_pass }
    pub(in crate::gpu) fn viewport_at_bind(&self) -> Option<[Word; 6]> { self.viewport_at_bind }
    pub(in crate::gpu) fn clear(&self) -> &[Occurrence] { &self.clear }
    /// The key of the DISPATCH_DIRECT issued at `at` (identity as the dispatcher fed it, checked when it was used). None:
    /// no issued dispatch of the record is at that occurrence.
    pub(in crate::gpu) fn dispatch_key(&self, at: Occurrence) -> Option<DrawKey> {
        self.dispatches.get(&(at.callers, at.packet)).copied().filter(|key| key.depth == at.depth)
    }
    pub(in crate::gpu) fn terminal_veto(&self) -> Check<()> { self.terminal_veto }
    pub(in crate::gpu::native_pass) fn capture(&self) -> &SpotPassCapture { &self.capture }

    /// The in-pass draws in packet order (command order, child buffers in place).
    pub(in crate::gpu) fn pass_draws(&self) -> impl Iterator<Item = &Draw> {
        self.commands.iter().filter(|command| command.in_pass && command.issued == Some(1))
            .filter_map(|command| self.draws.get(&(command.at.callers, command.at.packet)))
    }

    /// The draw of this key (identity as the dispatcher fed it) with no write evidence refusing it. Keyed by the
    /// guest packet address, also when the commands run from a copy.
    fn draw_of(&self, key: &DrawKey) -> Check<&Draw> {
        let draw = self.draws.get(&(key.callers, key.packet)).ok_or(Refusal::Identity)?;
        if *key != draw.key { return Err(Refusal::Identity); }
        draw.veto?;
        Ok(draw)
    }

    /// Each of `CARD_REGS`, in order, as set when the draw issued. A word nobody set since the record began or since
    /// the last context clear is `Err(Unseeded)`, never a default.
    pub(in crate::gpu) fn draw_context(&self, key: &DrawKey) -> Check<&[(u16, Check<Word>); 43]> {
        Ok(&self.draw_of(key)?.context)
    }

    /// DRAW_INDEX_OFFSET_2 offset and count, and the NUM_INSTANCES word current at the draw. Another draw opcode is
    /// `Identity`; no NUM_INSTANCES since the last clear is `Unseeded`.
    pub(in crate::gpu) fn draw_words(&self, key: &DrawKey) -> Check<DrawWords> {
        self.draw_of(key)?.words
    }

    /// Every pass draw has a CLEAR_STATE on its context chain (and there is a pass draw).
    pub(in crate::gpu) fn cleared(&self) -> bool {
        let mut any = false;
        self.pass_draws().all(|draw| { any = true; draw.cleared() }) && any
    }

    /// D101's gate for a console reset value: every pass draw has a CLEAR_STATE on its context chain and no packet wrote
    /// `register` (one of `RESET_REGS`) after it. Nothing here says what the reset value is: that is the public table's,
    /// taken by the caller under D101 and only for a register this holds for.
    pub(in crate::gpu) fn cleared_unwritten(&self, register: u16) -> bool {
        let mut any = false;
        self.pass_draws().all(|draw| { any = true; draw.cleared_unwritten(register) }) && any
    }

    /// No packet of the record sets this context register. A register outside the file is never proven unwritten.
    pub(in crate::gpu) fn unwritten(&self, register: u16) -> bool {
        self.written.get(usize::from(register) / 64).is_some_and(|word| word & 1 << (register % 64) == 0)
    }

    /// The generation of protected storage `storage`: the Reaching generation of every word read from it. Zero (never
    /// a valid generation: `Words` refuses it) for an unknown storage.
    pub(in crate::gpu) fn generation(&self, storage: usize) -> u64 {
        self.input.protected.get(storage).map_or(0, |words| words.storage().generation)
    }

    /// The guest mapping every protected word was proven in (the capture's identity).
    pub(in crate::gpu) fn mapping(&self) -> u64 { self.capture.identity.mapping }

    /// The protected storage a `Word` was read from: the pair table copy for a pair word, else the DCB buffer.
    pub(in crate::gpu) fn word_storage(&self, word: &Word) -> Option<usize> {
        let command = self.commands.get(word.command)?;
        let storage = match self.blocks.iter().find(|block| block.command == command.at) {
            Some(block) if (block.table..block.table + 8 * u64::from(block.header[3])).contains(&word.address) => {
                block.window.storage
            }
            _ => self.input.lifetimes.get(command.at.buffer)?.storage,
        };
        self.input.protected.get(storage)?.get(word.address, 1).map(|_| storage)
    }

    /// The words a `Builder::reference` recorded (for example a pixel shader's T# words).
    pub(in crate::gpu) fn reference_words(&self, reference: &Reference) -> Option<&[u32]> {
        self.input.protected.get(reference.storage)?.get(reference.address, reference.dwords)
    }

    /// F1: the live re-read of block `block`'s table at the packet (`8 * count` bytes as u32 words) against the copy
    /// the record was built from. Any difference is `PairChanged`: the interval replays from live memory.
    pub(in crate::gpu) fn pair_live(&self, block: usize, live: &[u32]) -> Check<()> {
        let block = self.blocks.get(block).ok_or(Refusal::PairWindow)?;
        let words = self.input.protected.get(block.window.storage).ok_or(Refusal::Snapshot)?;
        let copy = words.get(block.table, 2 * block.header[3] as usize).ok_or(Refusal::Snapshot)?;
        if copy == live { Ok(()) } else { Err(Refusal::PairChanged) }
    }

    pub(in crate::gpu) fn command_words(&self, ordinal: usize) -> Option<&[u32]> {
        let command = self.commands.get(ordinal)?;
        let buffer = &self.input.lifetimes[command.at.buffer];
        self.input.protected[buffer.storage].get(command.at.packet, command.words)
    }

    pub(in crate::gpu) fn pairs(&self, block: usize) -> Option<&[[u32; 2]]> {
        let block = self.blocks.get(block)?;
        let words = self.input.protected.get(block.window.storage)?.get(block.table, 2 * block.header[3] as usize)?;
        let (pairs, remainder) = words.as_chunks();
        remainder.is_empty().then_some(pairs)
    }

    pub(in crate::gpu) fn draw(&self, accepted: Accepted, generation: Construction, key: &DrawKey) -> Check<&Draw> {
        let draw = self.draws.get(&(key.callers, key.packet)).ok_or(Refusal::Identity)?;
        if accepted != self.input.accepted || *key != draw.key
            || self.input.lifetimes[draw.at.buffer].construction != generation
        { return Err(Refusal::Identity); }
        Ok(draw)
    }

    pub(in crate::gpu) fn clip(&self, accepted: Accepted, generation: Construction, key: &DrawKey) -> Check<u8> {
        let draw = self.draw(accepted, generation, key)?;
        let word = draw.clip?.value;
        if word & (1 << 22) != 0 { return Err(Refusal::Bit22); }
        draw.veto?;
        Ok(((word >> 26) & 3) as u8)
    }

    fn match_clear(&mut self) -> Check<()> {
        let capture = &self.capture.clear;
        match capture.outcome {
            Some(ClearOutcome::NoOp) if capture.fills.iter().all(|f| f.result == FillResult::Suppressed) => return Ok(()),
            Some(ClearOutcome::Fills) => (),
            _ => return Err(Refusal::Clear),
        }
        let first_draw = self.draws.values().filter(|d| self.commands[d.at.ordinal].in_pass)
            .map(|d| d.at.ordinal).min();
        let mut root = self.commands.iter().filter(|c| c.in_pass && c.at.depth == 0).peekable();
        for fill in &capture.fills {
            let (position, words) = match &fill.result {
                FillResult::Emitted { position, words } => (*position, words),
                FillResult::Suppressed => continue,
                _ => return Err(Refusal::Clear),
            };
            while root.peek().is_some_and(|c| c.at.packet < position) { root.next(); }
            let next = root.next().ok_or(Refusal::Clear)?;
            if next.at.packet != position || next.issued != Some(1) || self.command_words(next.at.ordinal) != Some(words)
                || first_draw.is_some_and(|draw| draw < next.at.ordinal)
            { return Err(Refusal::Clear); }
            self.clear.push(next.at);
        }
        if self.clear.is_empty() { return Err(Refusal::Clear); }
        Ok(())
    }
}
