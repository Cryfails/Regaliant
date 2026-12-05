//! Acceptance and settlement for one native proof window. Submission receipts
//! ride the existing witness batch and keep their original packet owner.

use super::*;
use crate::gpu::native_pass::direct::part::Tag;
use crate::gpu::native_pass::clip::indirect;
use crate::hle::libs::agc_cmd::{op, DS_MAGIC};

#[allow(dead_code)] // The price join awaits production native issue timings.
mod price;
mod stop_trace;
use stop_trace::StopTrace;

pub(super) static WINDOW: parking_lot::RwLock<Option<Arc<Score>>> = parking_lot::RwLock::new(None);

pub(super) fn retain_owner() {
    ACTIVE.fetch_add(C3_OWNER, AcqRel);
}

pub(super) fn release_owner() {
    ACTIVE.fetch_sub(C3_OWNER, AcqRel);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) enum Mode { Native, ForcedOld, DepthWritesOff }

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub(super) enum Acceptance { #[default] Legacy, Candidate }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Reason {
    Arm, Extent, Hash, Overlap, MembersMissing, Unreadable(Gap), Unsettled,
    Copy, BatchEnd(u8), Foreign(u8), Pass(Gap), Colour, DepthAbsent, DepthEnum,
    Stencil, Opaque, Cull, ViewportImage, EarlyOk, DepthClip, Preset, Clamp, Viewport, Store,
    // A 0x9F block the checked read refused: `BlockRefusal::code` and, for a register other than
    // the clip register, that register's offset (0 for every other refusal).
    Indirect(u8, u16),
}

const WALK_REASONS: [&str; 21] = [
    "arm", "extent", "hash", "overlap", "members_missing", "settled_different",
    "span_copy", "span_batch_end", "span_foreign", "colour_owner_consumed", "depth_absent",
    "depth_enum_unexpected", "stencil_consumed", "opaque_draw", "cull_output", "viewport_image_mismatch",
    "early_ok", "depth_clip", "depth_control_uncompared", "bias_clamp_unread", "viewport_uncompared",
];

const REASON_COUNT: usize = WALK_REASONS.len() + 1 + 2 * Gap::ALL.len();
const _: () = assert!(REASON_COUNT <= u8::MAX as usize);
const BATCH_END: usize = 7;
const FOREIGN: usize = 8;
const STORE: usize = WALK_REASONS.len();
const UNREAD: usize = STORE + 1;
const PASS: usize = UNREAD + Gap::ALL.len();

impl Reason {
    fn index(self) -> usize {
        match self {
            Self::Arm => 0, Self::Extent => 1, Self::Hash => 2, Self::Overlap => 3,
            Self::MembersMissing => 4, Self::Unsettled => 5,
            Self::Copy => 6, Self::BatchEnd(_) => BATCH_END, Self::Foreign(_) => FOREIGN,
            Self::Colour => 9, Self::DepthAbsent => 10, Self::DepthEnum => 11,
            Self::Stencil => 12, Self::Opaque => 13, Self::Cull => 14, Self::ViewportImage => 15,
            Self::EarlyOk => 16, Self::DepthClip => 17, Self::Preset => 18, Self::Clamp => 19,
            Self::Viewport => 20, Self::Store => STORE,
            Self::Unreadable(gap) => UNREAD + gap.index(), Self::Pass(gap) => PASS + gap.index(),
            // Counted with the foreign opcodes until the counters give it a row of its own.
            Self::Indirect(..) => FOREIGN,
        }
    }
}

// The published refusal only needs the counter row and opcode. Keeping the
// full Gap address in every sealed slot would enlarge the legacy pool.
#[derive(Clone, Copy)]
pub(super) struct WalkRefusal {
    row: std::num::NonZeroU8,
    opcode: u8,
    // The block refusal code and register offset of a 0x9F refusal (`Reason::Indirect`), else 0.
    // They name the report's `span_indirect:<register>` row.
    code: u8,
    register: u16,
}

impl From<Reason> for WalkRefusal {
    fn from(reason: Reason) -> Self {
        let row = std::num::NonZeroU8::new((reason.index() + 1) as u8).unwrap();
        let opcode = match reason {
            Reason::Foreign(opcode) | Reason::BatchEnd(opcode) => opcode,
            Reason::Indirect(..) => op::LOAD_CONTEXT_REG_INDEX as u8,
            _ => 0,
        };
        let (code, register) = match reason {
            Reason::Indirect(code, register) => (code, register),
            _ => (0, 0),
        };
        Self { row, opcode, code, register }
    }
}

/// The conservative decoder never treats an unknown opcode as state. A
/// private NOP can draw, flip, or branch, so only a plain NOP is harmless.
pub(super) fn opcode(opcode: u8, payload: Option<u32>) -> Result<(), Reason> {
    match u32::from(opcode) {
        op::COPY_DATA | op::DMA_DATA => Err(Reason::Copy),
        op::INDIRECT_BUFFER | op::RELEASE_MEM | op::WAIT_REG_MEM | op::WAIT_REG_MEM64
        | op::ACQUIRE_MEM | op::EVENT_WRITE | op::REWIND => Err(Reason::BatchEnd(opcode)),
        op::NOP if payload.is_some_and(|word| word != DS_MAGIC) => Ok(()),
        op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG | op::SET_SH_REG_INDEX
        | op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX | op::INDEX_BASE | op::INDEX_TYPE
        | op::INDEX_BUFFER_SIZE | op::NUM_INSTANCES | op::SET_BASE => Ok(()),
        _ => Err(Reason::Foreign(opcode)),
    }
}

/// The most 0x9F packets one walk's census keeps.
const INDIRECT_PACKETS: usize = 8;
/// The distinct `span_indirect` rows a window keeps.
const INDIRECT_ROWS: usize = 16;

// A 0x9F packet being read: its address, its four words and how many arrived.
struct IndirectRead {
    packet: u64,
    words: [u32; 4],
    have: usize,
}

#[derive(Default)]
pub(super) struct Census {
    first: Option<Reason>,
    nop_payload: Option<u64>,
    start: Option<u64>,
    reading: Option<IndirectRead>,
    indirect: Vec<(u64, [u32; 4])>,
    /// Set while the clip stamp is off: a 0x9F packet is a foreign opcode, as before the checked read.
    foreign_indirect: bool,
}

impl Census {
    pub(super) fn new(foreign_indirect: bool) -> Self { Self { foreign_indirect, ..Default::default() } }

    pub(super) fn visit(&mut self, draws: &mut SpanDraws<impl Iterator<Item = u64>>, at: u64, word: u32) {
        self.start.get_or_insert(at);
        if let Some(read) = &mut self.reading && at == read.packet + 4 * read.have as u64 {
            read.words[read.have] = word;
            read.have += 1;
            if read.have == read.words.len() {
                let read = self.reading.take().unwrap();
                self.indirect.push((read.packet, read.words));
            }
        }
        if self.first.is_none() && self.nop_payload == Some(at) {
            self.first = opcode(op::NOP as u8, Some(word)).err();
            self.nop_payload = None;
        }
        if self.first.is_some() || !draws.valid || at != draws.next_header {
            draws.visit(at, word);
            return;
        }
        let matched = draws.matched;
        draws.visit(at, word);
        let kind = word >> 30;
        let count = (word >> 16) & 0x3fff;
        let op = (word >> 8) as u8;
        self.first = match kind {
            2 => None,
            3 if count == 0x3fff && u32::from(op) == op::NOP => None,
            3 if u32::from(op) == op::DRAW_INDEX_INDIRECT && count == 3 && draws.matched != matched => None,
            3 if u32::from(op) == op::NOP && count == 0 => None,
            // LOAD_CONTEXT_REG_INDEX with its three payload words: its pairs are read at `finish`.
            3 if u32::from(op) == op::LOAD_CONTEXT_REG_INDEX && count == 2 && !self.foreign_indirect => {
                if self.indirect.len() + usize::from(self.reading.is_some()) == INDIRECT_PACKETS {
                    Some(Reason::Foreign(op))
                } else {
                    self.reading = Some(IndirectRead { packet: at, words: [word, 0, 0, 0], have: 1 });
                    None
                }
            }
            3 if u32::from(op) == op::NOP => { self.nop_payload = Some(at + 4); None }
            3 => opcode(op, None).err(),
            _ => Some(Reason::Foreign(op)),
        };
    }

    pub(super) fn finish(self, draws: &SpanDraws<impl Iterator<Item = u64>>) -> Result<(), Reason> {
        if let Some(reason) = self.first { return Err(reason); }
        if !draws.valid || draws.next_header != draws.end { return Err(Reason::Extent); }
        if draws.total != draws.member_count || draws.matched != draws.member_count {
            return Err(Reason::MembersMissing);
        }
        // A 0x9F block that stopped short of its fourth word ended the span.
        if self.reading.is_some() { return Err(Reason::Extent); }
        let span = self.start.unwrap_or(draws.end)..draws.end;
        for (packet, words) in self.indirect {
            indirect::census_block(packet, words, span.clone(), &[]).map_err(|refusal| Reason::Indirect(refusal.code(), refusal.register().unwrap_or(0)))?;
        }
        Ok(())
    }
}

pub(super) fn check_walk(walk: &Walk, view: MemberView<'_>) -> Result<(), Reason> {
    if view.len() == 0 { return Err(Reason::MembersMissing); }
    for member in view.members() {
        member.settled.map_err(|_| Reason::Unsettled)?;
        member.base.map_err(Reason::Unreadable)?;
        let record = member.record.map_err(Reason::Unreadable)?;
        if member.modifier & (1 << 32) != 0 { return Err(Reason::Opaque); }
        let run = view.run_of(member).ok_or(Reason::MembersMissing)?;
        run.raster.map_err(Reason::Pass)?;
        let (base, _, width) = run.index.map_err(Reason::Unreadable)?;
        if uses_compacted_indices(walk.values.compacted_indices, Some((base, width)), Some(record)) {
            return Err(Reason::Cull);
        }
        run.instance.map_err(Reason::Unreadable)?;
        let root = run.root.map_err(Reason::Unreadable)?;
        if root.guards.contains(&Guard::Stale) { return Err(Reason::Pass(Gap::RootStale)); }
        if run.stages.iter().any(|entry| !matches!(entry, Ok(Some(h)) if h.complete)) {
            return Err(Reason::Store);
        }
    }
    let pass = walk.values.pass.map_err(Reason::Pass)?;
    if !no_colour(pass) { return Err(Reason::Colour); }
    if pass.depth == 0 { return Err(Reason::DepthAbsent); }
    if pass.owners[8].format != 3 { return Err(Reason::DepthEnum); }
    let preset = walk.values.preset.map_err(Reason::Pass)?;
    if walk.values.witness_label || walk.values.raster_check.is_none() { return Err(Reason::Preset); }
    if walk.values.raster_check == Some(false) { return Err(Reason::Pass(Gap::RasterOrder)); }
    super::super::direct::preset::decode_depth_stencil(&preset).map_err(|_| Reason::Preset)?;
    if walk.values.stencil.map_err(Reason::Unreadable)?.is_some() { return Err(Reason::Stencil); }
    // The approved writer interval is still required for clip. A captured
    // constructor preset does not supply that interval or a shader plan.
    // A later step takes it from `clip::stamp::walk_clip`, once that equals the
    // native preset bits and the clip proof lands.
    Err(Reason::DepthClip)
}

#[derive(Default)]
pub(super) struct Local {
    pub(super) old_entries: u64,
    pub(super) stops: u64,
    pub(super) skipped: u64,
    /// Native members whose SH action wrote a register, parts' issued prefixes closed, and rendering
    /// instances a native part began or reused (P7).
    pub(super) sh_restores: u64,
    pub(super) binds_invalidated: u64,
    pub(super) rendering_begun: u64,
    pub(super) rendering_reused: u64,
    /// D1: state packets and other packets the old core ran inside a native span (zero is the pass line).
    pub(super) old_state_in_covered: u64,
    pub(super) old_core_in_covered: u64,
    /// D1: splits whose helper starts inside a span, spans opened over more than one member, GiveBack or
    /// ClaimLost with a span open, and the opcode and address of the first old-core packet counted.
    pub(super) helper_in_covered: u64,
    pub(super) covered_parts: u64,
    pub(super) given_back_in_covered: u64,
    pub(super) first_old: Option<(u32, u64)>,
    pub(super) costs: [[u64; 2]; 4],
}

/// The D1_COVERED counts of a window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Covered {
    pub(super) parts: u64,
    pub(super) old_core: u64,
    pub(super) old_state: u64,
    pub(super) helper: u64,
    pub(super) given_back: u64,
    pub(super) first_old: Option<(u32, u64)>,
}

pub(super) struct AcceptTimer<'a>(Option<(&'a Score, u64)>);

impl<'a> AcceptTimer<'a> {
    pub(super) fn start(score: Option<&'a Score>) -> Self {
        Self(score.map(|score| (score, crate::gpu::flightrec::now())))
    }
}

impl Drop for AcceptTimer<'_> {
    fn drop(&mut self) {
        if let Some((score, start)) = self.0 {
            score.cost(0, 1, crate::gpu::flightrec::now().saturating_sub(start));
        }
    }
}

impl Local {
    pub(super) fn time(&mut self, phase: usize, start: u64) -> u64 {
        self.costs[phase][0] += 1;
        let elapsed = crate::gpu::flightrec::now().saturating_sub(start);
        self.costs[phase][1] += elapsed;
        elapsed
    }
}

pub(in crate::gpu::native_pass) struct Score {
    pub(super) epoch: u64,
    pub(super) mode: Mode,
    pub(super) stop_trace: Option<Box<StopTrace>>,
    pub(super) opening: c2w::Totals,
    pub(super) seals: std::sync::OnceLock<c2w::SealTable>,
    accepted: [AtomicU64; 2],
    reasons: [[AtomicU64; 3]; REASON_COUNT],
    opcodes: [AtomicU64; 256],
    /// The `span_indirect` rows: per (code, register) the walks a 0x9F block refused, `[key, walks]` with key 0
    /// for a free slot. A refusal past `INDIRECT_ROWS` distinct ones counts in `indirect_other`.
    indirect: [[AtomicU64; 2]; INDIRECT_ROWS],
    indirect_other: AtomicU64,
    cost: [[AtomicU64; 3]; 4],
    old_entries: AtomicU64,
    old_stops: AtomicU64,
    skipped: AtomicU64,
    sh_restores: AtomicU64,
    binds_invalidated: AtomicU64,
    rendering_begun: AtomicU64,
    rendering_reused: AtomicU64,
    old_state_in_covered: AtomicU64,
    old_core_in_covered: AtomicU64,
    helper_in_covered: AtomicU64,
    covered_parts: AtomicU64,
    given_back_in_covered: AtomicU64,
    /// Opcode and address of the first old-core packet counted: 1 << 63 | opcode << 48 | address, or 0.
    first_old: AtomicU64,
    native_parts: AtomicU64,
    members_native: AtomicU64,
    members_old: AtomicU64,
    clears: AtomicU64,
    mixed: AtomicU64,
    owned_unexecuted: AtomicU64,
    replay: AtomicU64,
    both: AtomicU64,
    old_draw_in_owned: AtomicU64,
    old_draw_after_discard: AtomicU64,
    pending: AtomicU64,
    attempts: AtomicU64,
    lost: AtomicU64,
    pending_high: AtomicU64,
}

impl Score {
    pub(in crate::gpu::native_pass) fn new(epoch: u64, mode: Mode) -> Self {
        Self { epoch, mode, stop_trace: None, opening: c2w::Totals::new(), seals: Default::default(),
            accepted: Default::default(),
            reasons: [const { [const { AtomicU64::new(0) }; 3] }; REASON_COUNT],
            opcodes: [const { AtomicU64::new(0) }; 256],
            indirect: [const { [const { AtomicU64::new(0) }; 2] }; INDIRECT_ROWS], indirect_other: 0.into(),
            cost: Default::default(),
            old_entries: 0.into(), old_stops: 0.into(), skipped: 0.into(), sh_restores: 0.into(), binds_invalidated: 0.into(),
            rendering_begun: 0.into(), rendering_reused: 0.into(), old_state_in_covered: 0.into(), old_core_in_covered: 0.into(),
            helper_in_covered: 0.into(), covered_parts: 0.into(), given_back_in_covered: 0.into(), first_old: 0.into(),
            native_parts: 0.into(),
            members_native: 0.into(), members_old: 0.into(), clears: 0.into(), mixed: 0.into(),
            owned_unexecuted: 0.into(), replay: 0.into(), both: 0.into(), old_draw_in_owned: 0.into(),
            old_draw_after_discard: 0.into(), pending: 0.into(), attempts: 0.into(), lost: 0.into(), pending_high: 0.into() }
    }

    pub(in crate::gpu::native_pass) fn with_stop_trace(mut self, enabled: bool) -> Self {
        self.stop_trace = enabled.then(Box::default);
        self
    }

    pub(super) fn accepted(&self, byte: Acceptance) { self.accepted[byte as usize].fetch_add(1, Relaxed); }

    pub(super) fn lost_receipt(&self) { self.lost.fetch_add(1, Relaxed); }

    fn reserve_receipt(&self) -> bool {
        let pending = self.pending.fetch_update(AcqRel, Acquire, |count| (count < RECEIPT_CAP).then_some(count + 1));
        let Ok(pending) = pending else {
            self.lost_receipt();
            return false;
        };
        self.pending_high.fetch_max(pending + 1, Relaxed);
        true
    }

    pub(super) fn begin_attempt(self: &Arc<Self>) -> Arc<Self> {
        self.attempts.fetch_add(1, AcqRel);
        Arc::clone(self)
    }

    pub(super) fn end_attempt(&self, recorded: bool, epoch: u64) {
        if !recorded && epoch != self.epoch { self.lost_receipt(); }
        self.attempts.fetch_sub(1, Release);
    }

    pub(super) fn refusal(&self, reason: impl Into<WalkRefusal>, members: usize, rva: u32) {
        let reason = reason.into();
        let index = usize::from(reason.row.get() - 1);
        let [walks, count, first] = &self.reasons[index];
        walks.fetch_add(1, Relaxed);
        count.fetch_add(members as u64, Relaxed);
        let _ = first.compare_exchange(0, u64::from(rva), Relaxed, Relaxed);
        if matches!(index, FOREIGN | BATCH_END) {
            self.opcodes[usize::from(reason.opcode)].fetch_add(1, Relaxed);
        }
        if reason.code != 0 { self.note_indirect(reason.code, reason.register); }
    }

    fn note_indirect(&self, code: u8, register: u16) {
        let key = 1 << 32 | u64::from(code) << 16 | u64::from(register);
        for [slot, walks] in &self.indirect {
            match slot.compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => { walks.fetch_add(1, Relaxed); return; }
                Err(held) if held == key => { walks.fetch_add(1, Relaxed); return; }
                Err(_) => {}
            }
        }
        self.indirect_other.fetch_add(1, Relaxed);
    }

    pub(super) fn cost(&self, phase: usize, hits: u64, ticks: u64) {
        if hits == 0 { return; }
        let [count, sum, largest] = &self.cost[phase];
        count.fetch_add(hits, Relaxed);
        sum.fetch_add(ticks, Relaxed);
        largest.fetch_max(ticks, Relaxed);
    }

    pub(super) fn fold(&self, recorder: &c2w::Local) {
        recorder.fold(&self.opening);
        let local = &recorder.c3;
        self.old_entries.fetch_add(local.old_entries, Relaxed);
        self.old_stops.fetch_add(local.stops, Relaxed);
        self.skipped.fetch_add(local.skipped, Relaxed);
        for (total, count) in [&self.sh_restores, &self.binds_invalidated, &self.rendering_begun, &self.rendering_reused,
            &self.old_state_in_covered, &self.old_core_in_covered, &self.helper_in_covered, &self.covered_parts,
            &self.given_back_in_covered]
            .into_iter().zip([local.sh_restores, local.binds_invalidated, local.rendering_begun, local.rendering_reused,
                local.old_state_in_covered, local.old_core_in_covered, local.helper_in_covered, local.covered_parts,
                local.given_back_in_covered])
        {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        // (C3: hand-backs no part's close made, from this recorder's thread.)
        let stray = super::super::direct::span::take_stray();
        self.opening.stray(&stray);
        for (total, count) in [&self.old_state_in_covered, &self.old_core_in_covered, &self.helper_in_covered]
            .into_iter().zip([stray.counts.old_state_in_covered, stray.counts.old_core_in_covered, stray.counts.helper_in_covered])
        {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        for (code, at) in local.first_old.into_iter().chain(stray.counts.first_old) {
            let _ = self.first_old.compare_exchange(0, 1 << 63 | u64::from(code & 0xFF) << 48 | at & 0xFFFF_FFFF_FFFF, Relaxed, Relaxed);
        }
        for (phase, [hits, ticks]) in local.costs.into_iter().enumerate() { self.cost(phase, hits, ticks); }
    }

    pub(super) fn redraw_counts(&self) -> (u64, u64) {
        (self.old_draw_in_owned.load(Acquire), self.replay.load(Acquire))
    }

    /// D1: what the old core ran inside covered spans, for the D1_COVERED row.
    pub(super) fn covered(&self) -> Covered {
        let packed = self.first_old.load(Relaxed);
        Covered {
            parts: self.covered_parts.load(Relaxed), old_core: self.old_core_in_covered.load(Relaxed),
            old_state: self.old_state_in_covered.load(Relaxed), helper: self.helper_in_covered.load(Relaxed),
            given_back: self.given_back_in_covered.load(Relaxed),
            first_old: (packed != 0).then(|| ((packed >> 48 & 0xFF) as u32, packed & 0xFFFF_FFFF_FFFF)),
        }
    }

    fn submitted_old(&self, prior: u8, clear: bool) {
        if prior & OLD_KEPT != 0 { self.both.fetch_add(1, Relaxed); }
        if prior & NATIVE_SUBMITTED != 0 { self.old_draw_in_owned.fetch_add(1, Relaxed); }
        if prior & NATIVE_DISCARDED != 0 { self.old_draw_after_discard.fetch_add(1, Relaxed); }
        self.members_old.fetch_add(1, Relaxed);
        if clear { self.clears.fetch_add(1, Relaxed); }
    }
}

const OLD_KEPT: u8 = 1;
const NATIVE_SUBMITTED: u8 = 2;
const NATIVE_DISCARDED: u8 = 4;
const OLD_RETRY_PENDING: u8 = 8;
const OLD_RETRY_FAILED: u8 = 16;
const RECEIPT_CAP: u64 = 131_072;

type IssueAttempt = keymap::IssueAttempt<TargetsFact>;

// The batch owner pins the slot, and the member index can be resolved from
// the walk. The receipt does not need a second owner or a physical handle.
#[derive(Clone, Copy)]
struct ReceiptMember {
    slot: usize,
    member: usize,
    serial: u64,
    epoch: u64,
}

impl From<DrawHint> for ReceiptMember {
    fn from(hint: DrawHint) -> Self {
        Self { slot: hint.slot, member: hint.member, serial: hint.serial, epoch: hint.epoch }
    }
}

fn receipt_member(owner: &BatchOwner, hint: ReceiptMember) -> Option<&Member> {
    let slot = &owner.pool.slots[hint.slot];
    // The owner pins the published slot and its initialized chain.
    let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
    if walk.serial != hint.serial || walk.epoch != hint.epoch { return None; }
    owner.pool.view(walk).member(hint.member)
}

pub(in crate::gpu::native_pass) struct Receipt {
    owner: Arc<BatchOwner>,
    hint: DrawHint,
    kind: Execution,
    state: AtomicU8,
    issue: Option<Box<IssueAttempt>>,
}

pub(super) struct NativePartReceipt {
    tag: Tag,
    kept: AtomicBool,
}

impl NativePartReceipt {
    pub(super) fn new(tag: Tag) -> Self { Self { tag, kept: AtomicBool::new(false) } }
}

pub(super) enum Execution { Old(bool), Native(Arc<NativePartReceipt>) }

const RECEIPT_PENDING: u8 = 0;
const RECEIPT_TERMINAL: u8 = 1;
const RECEIPT_TRACED_RETRY: u8 = 2;

impl Receipt {
    pub(super) fn new(owner: &Arc<BatchOwner>, hint: DrawHint, kind: Execution) -> Option<Self> {
        Self::recorded(owner, hint, kind, None)
    }

    pub(super) fn recorded(
        owner: &Arc<BatchOwner>, hint: DrawHint, kind: Execution, issue: Option<IssueAttempt>,
    ) -> Option<Self> {
        let score = owner.c3.as_ref()?;
        if let Execution::Native(part) = &kind
            && (part.tag.slot != hint.slot || part.tag.serial != hint.serial)
        {
            score.lost_receipt();
            return None;
        }
        if !score.reserve_receipt() { return None; }
        Some(Self { owner: Arc::clone(owner), hint, kind, state: AtomicU8::new(RECEIPT_PENDING),
            issue: issue.map(Box::new) })
    }

    pub(super) fn trace_retry(&mut self) { *self.state.get_mut() = RECEIPT_TRACED_RETRY; }

    pub(in crate::gpu::native_pass) fn settle(&self, disposition: super::super::witness::BatchDisposition) {
        use super::super::witness::BatchDisposition::{Submitted, Discarded, Failed};
        let state = self.state.swap(RECEIPT_TERMINAL, AcqRel);
        if state == RECEIPT_TERMINAL { return; }
        let score = self.owner.c3.as_ref().unwrap();
        let Some(member) = receipt_member(&self.owner, self.hint.into()) else {
            score.lost_receipt();
            if state == RECEIPT_TRACED_RETRY { score.stop_trace.as_ref().unwrap().settle(Failed); }
            score.pending.fetch_sub(1, Release);
            return;
        };
        let _ = keymap::publish_accepted(self.issue.as_deref(), disposition);
        match (&self.kind, disposition) {
            (Execution::Old(clear), Submitted) => {
                let prior = member.c3_outcome.fetch_or(OLD_KEPT, AcqRel);
                score.submitted_old(prior, *clear);
            }
            (Execution::Native(part), Submitted) => {
                let prior = member.c3_outcome.fetch_or(NATIVE_SUBMITTED, AcqRel);
                if prior & OLD_KEPT != 0 { score.old_draw_in_owned.fetch_add(1, Relaxed); }
                if !part.kept.swap(true, AcqRel) { score.native_parts.fetch_add(1, Relaxed); }
                score.members_native.fetch_add(1, Relaxed);
            }
            (Execution::Native(_), Discarded) => {
                let prior = member.c3_outcome.fetch_or(NATIVE_DISCARDED, AcqRel);
                if prior & OLD_KEPT != 0 { score.old_draw_after_discard.fetch_add(1, Relaxed); }
            }
            (_, Failed) => { score.lost.fetch_add(1, Relaxed); }
            (Execution::Old(_), Discarded) => {}
        }
        if state == RECEIPT_TRACED_RETRY { score.stop_trace.as_ref().unwrap().settle(disposition); }
        score.pending.fetch_sub(1, Release);
    }
}

impl Drop for Receipt {
    fn drop(&mut self) {
        // A receipt dropped before attaching to a witness batch is a proof gap.
        self.settle(super::super::witness::BatchDisposition::Failed);
    }
}

pub(super) fn fold_walk(score: &Score, view: MemberView<'_>, acceptance: Acceptance) {
    let mut outcomes = 0;
    let mut missing = 0;
    for member in view.members() {
        let outcome = member.c3_outcome.load(Acquire);
        outcomes |= outcome;
        missing += u64::from(outcome & (NATIVE_SUBMITTED | OLD_KEPT) == 0);
    }
    if outcomes & NATIVE_SUBMITTED != 0 && outcomes & OLD_KEPT != 0 {
        score.mixed.fetch_add(1, Relaxed);
    }
    if acceptance == Acceptance::Candidate && outcomes & (NATIVE_SUBMITTED | NATIVE_DISCARDED) != 0 {
        score.owned_unexecuted.fetch_add(missing, Relaxed);
    }
}

pub(super) struct PriorClaim<'a> {
    owner: &'a Arc<BatchOwner>,
    member: &'a Member,
    hint: DrawHint,
}

/// Keeps one old retry exclusive until its batch settles, even when the
/// diagnostic receipt cap has no room to track it.
pub(in crate::gpu::native_pass) struct Retry {
    owner: Arc<BatchOwner>,
    hint: ReceiptMember,
    terminal: AtomicBool,
    counted: bool,
    clear: bool,
    issue: Option<Box<IssueAttempt>>,
}

impl Retry {
    pub(in crate::gpu::native_pass) fn with_clear(self, clear: bool) -> Self {
        self.recorded(clear, None)
    }

    pub(in crate::gpu::native_pass) fn recorded(mut self, clear: bool, issue: Option<IssueAttempt>) -> Self {
        self.clear = clear;
        self.issue = issue.map(Box::new);
        self
    }

    pub(in crate::gpu::native_pass) fn settle(&self, disposition: super::super::witness::BatchDisposition) {
        use super::super::witness::BatchDisposition::{Submitted, Discarded, Failed};
        if self.terminal.swap(true, AcqRel) { return; }
        let prior = receipt_member(&self.owner, self.hint).map(|member| {
            let terminal = match disposition {
                Submitted => OLD_KEPT,
                Discarded => 0,
                // The queue failed. Retire the in-flight bit without
                // authorizing another draw with an uncertain outcome.
                Failed => OLD_RETRY_FAILED,
            };
            member.c3_outcome.fetch_update(AcqRel, Acquire, |state| {
                Some((state & !OLD_RETRY_PENDING) | terminal)
            }).unwrap()
        });
        if prior.is_some() { let _ = keymap::publish_accepted(self.issue.as_deref(), disposition); }
        if self.counted {
            let score = self.owner.c3.as_ref().unwrap();
            match (prior, disposition) {
                (Some(prior), Submitted) => score.submitted_old(prior, self.clear),
                (Some(_), Discarded) => {}
                _ => score.lost_receipt(),
            }
            score.pending.fetch_sub(1, Release);
        }
    }
}

impl Drop for Retry {
    fn drop(&mut self) {
        self.settle(super::super::witness::BatchDisposition::Failed);
    }
}

thread_local! {
    static RETRY: Cell<Option<Retry>> = const { Cell::new(None) };
}

pub(super) struct RetryScope(Option<Retry>);

impl Drop for RetryScope {
    fn drop(&mut self) {
        if let Some(unrecorded) = RETRY.with(|slot| slot.replace(self.0.take())) {
            // A stopped or skipped old DRAW left no command in its recording.
            unrecorded.settle(super::super::witness::BatchDisposition::Discarded);
        }
    }
}

pub(super) fn take_retry() -> Option<Retry> { RETRY.with(Cell::take) }

impl PriorClaim<'_> {
    pub(super) fn begin_retry(self) -> Option<RetryScope> {
        let score = self.owner.c3.as_ref()?;
        self.member.c3_outcome.fetch_update(AcqRel, Acquire, |state| {
            let blocked = NATIVE_SUBMITTED | OLD_RETRY_PENDING | OLD_RETRY_FAILED | OLD_KEPT;
            (state & (NATIVE_DISCARDED | blocked) == NATIVE_DISCARDED)
                .then_some(state | OLD_RETRY_PENDING)
        }).ok()?;
        let retry = Retry { owner: Arc::clone(self.owner), hint: self.hint.into(),
            terminal: AtomicBool::new(false), counted: score.reserve_receipt(), clear: false, issue: None };
        Some(RetryScope(RETRY.with(|slot| slot.replace(Some(retry)))))
    }
}

pub(super) fn prior_claim(origin: &Origin, at: u64) -> Option<PriorClaim<'_>> {
    let owner = &origin.batch;
    if !owner.candidate { return None; }
    let mut next = Some(owner.first);
    while let Some(reference) = next {
        let slot = &owner.pool.slots[reference.get() - 1];
        let link = unsafe { (*slot.sealed.get()).assume_init_ref() };
        next = link.next;
        if link.acceptance != Acceptance::Candidate || link.span.accepted_ordinal as usize != origin.ordinal
            || !link.span.walk.bytes.contains(&at) { continue; }
        let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
        let view = owner.pool.view(walk);
        let index = view.find_draw_by_key(at, || {}).ok()?;
        let handle = view.handle(index)?;
        let member = unsafe { view.physical(handle) };
        if member.consumed.load(Acquire) & MEMBER_NATIVE != 0 {
            if let Some(score) = &owner.c3 {
                score.replay.fetch_add(1, Relaxed);
                if !origin.replay { score.both.fetch_add(1, Relaxed); }
            }
            let hint = DrawHint { owner: Arc::as_ptr(owner) as usize, slot: reference.get() - 1,
                member: index, serial: walk.serial, epoch: walk.epoch, handle: handle + 1 };
            return Some(PriorClaim { owner, member, hint });
        }
    }
    None
}

pub(super) fn render(out: &mut String, label: &str, view: Option<u32>, flips: usize, pair: f64, score: &Score, pool: &Pool) {
    let load = |value: &AtomicU64| value.load(Acquire);
    let [legacy, candidate] = score.accepted.each_ref().map(load);
    let accepted = legacy + candidate;
    let view = view.map_or_else(|| "unavailable".to_owned(), |v| v.to_string());
    let (native, old, mixed, missed) = (load(&score.members_native), load(&score.members_old), load(&score.mixed), load(&score.owned_unexecuted));
    let native_parts = load(&score.native_parts);
    let (replay, both, dup_old, discarded_old) = (load(&score.replay), load(&score.both), load(&score.old_draw_in_owned), load(&score.old_draw_after_discard));
    let attempts = load(&score.attempts);
    let receipts = load(&score.pending);
    let (pending, lost) = (receipts + attempts, load(&score.lost));
    let refused = score.opening.c3_refusals(out, label);
    let old_entries = load(&score.old_entries);
    let stops = load(&score.old_stops);
    let clears = load(&score.clears);
    let skipped = load(&score.skipped);
    let [sh_restores, binds_invalidated, rendering_begun, rendering_reused] =
        [&score.sh_restores, &score.binds_invalidated, &score.rendering_begun, &score.rendering_reused].map(load);
    let [old_state_in_covered, old_core_in_covered] = [&score.old_state_in_covered, &score.old_core_in_covered].map(load);
    let matched = load(&pool.totals.reach.hit);
    let worker = load(&pool.totals.reach.hit_on_worker_cp);
    let main = matched.saturating_sub(worker);
    let main_walk = load(&pool.totals.parts[12]);
    let kept = native + old;
    let _ = writeln!(out, "NPASS C3 label={label} view={view} accepted_walks={accepted} candidate_walks={candidate} legacy_walks={legacy} native_parts={native_parts} refused_parts={refused} mixed_walks={mixed} members_native={native} members_old={old} members_kept={kept} matched_members={matched} worker_members={worker} main_cp_part_members={main} main_cp_walk_members={main_walk} owned_unexecuted={missed} replay_after_emit={replay} double_claims={both} old_draw_in_owned={dup_old} old_draw_after_discard={discarded_old} epoch_exempt=0 sh_restores={sh_restores} binds_invalidated={binds_invalidated} rendering_begun={rendering_begun} rendering_reused={rendering_reused} old_state_in_covered={old_state_in_covered} old_core_in_covered={old_core_in_covered} old_arm_entries={old_entries} old_arm_stops={stops} old_clears_kept={clears} skipped={skipped} receipts_pending={pending} receipts_lost={lost}");
    for (index, row) in score.reasons.iter().enumerate() {
        let reason = match index {
            STORE => "store_unformed".into(),
            PASS.. => Gap::ALL[index - PASS].name().to_owned(),
            UNREAD.. => format!("member_unreadable:{}", Gap::ALL[index - UNREAD].name()),
            _ => WALK_REASONS[index].into(),
        };
        let [walks, members, first_rva] = row.each_ref().map(load);
        let _ = writeln!(out, "NPASS C3_REFUSED label={label} phase=walk reason={reason} walks={walks} parts=0 members={members} at_recording_start=0 parts_at_recording_start=0 first_rva={first_rva:#x}");
    }
    for (opcode, count) in score.opcodes.iter().enumerate() {
        let walks = load(count);
        if walks != 0 {
            let prefix = if matches!(opcode as u32, op::NOP) || !matches!(self::opcode(opcode as u8, None), Err(Reason::BatchEnd(_))) { "span_foreign" } else { "span_batch_end" };
            let _ = writeln!(out, "NPASS C3_REFUSED label={label} phase=walk reason={prefix}:{opcode:#04x} walks={walks}");
        }
    }
    for [key, count] in &score.indirect {
        let (key, walks) = (load(key), load(count));
        if key == 0 { continue; }
        let (code, register) = ((key >> 16) as u8, key as u16);
        let name = if code == indirect::REGISTER_CODE { format!("{register:#x}") } else { indirect::code_name(code).to_owned() };
        let _ = writeln!(out, "NPASS C3_REFUSED label={label} phase=walk reason=span_indirect:{name} walks={walks}");
    }
    let other = load(&score.indirect_other);
    if other != 0 {
        let _ = writeln!(out, "NPASS C3_REFUSED label={label} phase=walk reason=span_indirect:other walks={other}");
    }
    let high = score.reasons.iter().filter(|row| load(&row[0]) != 0).count();
    let _ = writeln!(out, "NPASS C3_CAP label={label} table=refusal_reasons size={REASON_COUNT} hits=0 high_water={high}");
    let high_water = load(&score.pending_high).max(receipts);
    let _ = writeln!(out, "NPASS C3_CAP label={label} table=receipts size={RECEIPT_CAP} pending={receipts} attempts={attempts} lost={lost} high_water={high_water}");
    let hz = crate::gpu::flightrec::frequency_hz() as f64;
    let scaled = |ticks: f64, numerator: f64, units: u64| {
        if hz == 0.0 || units == 0 { "unavailable".to_owned() }
        else { format!("{:.3}", ticks * numerator / hz / units as f64) }
    };
    for (group, times) in ["c3_accept", "c3_decide", "c3_member", "c3_close"].into_iter().zip(&score.cost) {
        let [hits, ticks, largest] = times.each_ref().map(load);
        let net = (ticks as f64 - pair * hits as f64).max(0.0);
        let per_unit = scaled(net, 1e9, hits);
        let per_flip = scaled(net, 1e6, flips as u64);
        let largest = scaled(largest as f64, 1e6, u64::from(hits != 0));
        let _ = writeln!(out, "NPASS C3_COST label={label} group={group} hits={hits} ticks={ticks} timer_pair_ticks={pair:.3} per_unit_ns={per_unit} us_per_flip={per_flip} largest_thread_us=unavailable largest_recorder_us={largest}");
    }
    let empty = flips == 0 || (kept == 0 && refused == 0 && high == 0);
    let native_missing = matches!(label, "N" | "F") && (native_parts == 0 || native == 0);
    let verdict = if empty || native_missing || replay + both + dup_old + discarded_old + missed + pending + lost > 0 {
        "fail"
    } else { "unproved" };
    let _ = writeln!(out, "NPASS C3_SMOKE label={label} flips={flips} native_parts={native_parts} members_native={native} replay_after_emit={replay} double_claims={both} old_draw_in_owned={dup_old} old_draw_after_discard={discarded_old} owned_unexecuted={missed} receipts_pending={pending} receipts_lost={lost} verdict={verdict}");
    if let Some(trace) = &score.stop_trace { trace.render(out, label, score.epoch, score.mode); }
}

#[cfg(test)]
#[test]
fn c3_keymap_receipt_layout() {
    use std::mem::size_of;

    // Before KM, Receipt was 80 bytes and Retry was 64 bytes on x86_64.
    assert_eq!(size_of::<Receipt>(), 88);
    assert_eq!(size_of::<Retry>(), 56);
}

#[cfg(test)]
#[test]
fn c3_t10_reports_zero_refusals_caps_and_costs() {
    use super::super::direct::part::Refusal;
    let pool = Pool::new();
    let score = Score::new(1, Mode::ForcedOld);
    let mut out = String::new();
    render(&mut out, "U", Some(6), 0, 0.0, &score, &pool);

    let walk_rows = out.lines().filter(|row| row.contains(" phase=walk ")).count();
    assert_eq!(walk_rows, REASON_COUNT);
    assert!(!out.contains("reason=member_cap"));
    for &reason in Refusal::ALL {
        for start in [0, 1] {
            assert!(out.contains(&format!("phase=open reason={} walks=0 parts=0 members=0 at_recording_start={start}", reason.name())));
            assert!(out.contains(&format!("part_closed_early=0 reason={} at_recording_start={start} parts=0 members_old=0", reason.name())));
        }
    }
    assert!(out.contains("table=refusal_reasons size="));
    assert!(out.contains("hits=0 high_water=0"));
    assert!(out.contains("table=receipts size=131072 pending=0 attempts=0 lost=0 high_water=0"));
    for phase in ["c3_accept", "c3_decide", "c3_member", "c3_close"] {
        assert!(out.contains(&format!("group={phase} hits=0 ticks=0")));
    }
    assert!(out.contains("receipts_pending=0 receipts_lost=0 verdict=fail"));
    out.clear();
    render(&mut out, "U", Some(6), 32, 0.0, &score, &pool);
    assert!(out.contains("receipts_pending=0 receipts_lost=0 verdict=fail"));

    score.refusal(WalkRefusal::from(Reason::Foreign(0x25)), 2, 0x1000);
    score.refusal(WalkRefusal::from(Reason::Unreadable(Gap::Read.at(0x2000))), 3, 0x2000);
    out.clear();
    render(&mut out, "U", Some(6), 0, 0.0, &score, &pool);
    assert!(out.contains("receipts_pending=0 receipts_lost=0 verdict=fail"));
    out.clear();
    render(&mut out, "U", Some(6), 32, 0.0, &score, &pool);
    assert!(out.contains("receipts_pending=0 receipts_lost=0 verdict=unproved"));
    out.clear();
    render(&mut out, "N", Some(6), 32, 0.0, &score, &pool);
    assert!(out.contains("receipts_pending=0 receipts_lost=0 verdict=fail"));
    assert!(out.contains("reason=span_foreign:0x25 walks=1"));
    assert!(out.contains("reason=member_unreadable:checked_read walks=1 parts=0 members=3"));
}

// DIAG-SPAN-FOREIGN section 5: a walk's own LOAD_CONTEXT_REG_INDEX block. A table with a register
// other than the clip register ends the census as `Indirect`, never `Ok`; the clip register alone
// passes it, and `check_walk` then ends at `DepthClip` as before.
#[cfg(test)]
#[test]
fn c3_load_context_reg_index_names_register() {
    use crate::hle::libs::agc::pm4_hdr;
    crate::mem::np12_unarmed_fixture(|base, _| {
        let table = base + 0x8000;
        let put = |at: u64, word: u32| unsafe { (at as *mut u32).write_unaligned(word) };
        let check = |registers: &[u32]| {
            for (i, &register) in registers.iter().enumerate() {
                put(table + 8 * i as u64, register);
                put(table + 8 * i as u64 + 4, 0);
            }
            let prefix = [pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), table as u32, (table >> 32) as u32, registers.len() as u32];
            let start = base + 0x1000;
            let at = start + 4 * prefix.len() as u64;
            let mut draws = SpanDraws::new(start, at + 20, std::iter::once(at), 1);
            let mut census = Census::default();
            for (i, word) in prefix.iter().copied().chain([0xc003_2500, 0, 0, 0, 0]).enumerate() {
                census.visit(&mut draws, start + 4 * i as u64, word);
            }
            census.finish(&draws)
        };
        assert_eq!(check(&[0x204]), Ok(()));
        // The register's offset is in the refusal, so two registers are two different refusals.
        let code = indirect::BlockRefusal::Register(0x28c).code();
        assert_eq!(check(&[0x204, 0x28c]), Err(Reason::Indirect(code, 0x28c)));
        assert_eq!(check(&[0x204, 0x2a0]), Err(Reason::Indirect(code, 0x2a0)));
        assert_ne!(check(&[0x28c]), check(&[0x2a0]));
        let refusal = WalkRefusal::from(Reason::Indirect(code, 0x28c));
        assert_eq!((refusal.opcode, refusal.register), (op::LOAD_CONTEXT_REG_INDEX as u8, 0x28c));
        assert_eq!(WalkRefusal::from(Reason::Foreign(0x25)).register, 0);
        // The table must stay out of the span it is read for.
        let inside = base + 0x1000;
        put(inside, 0x204);
        put(inside + 4, 0);
        let prefix = [pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), inside as u32, (inside >> 32) as u32, 1];
        let mut draws = SpanDraws::new(inside, inside + 36, std::iter::once(inside + 16), 1);
        let mut census = Census::default();
        for (i, word) in prefix.iter().copied().chain([0xc003_2500, 0, 0, 0, 0]).enumerate() {
            census.visit(&mut draws, inside + 4 * i as u64, word);
        }
        assert_eq!(census.finish(&draws), Err(Reason::Indirect(indirect::BlockRefusal::TableInSpan.code(), 0)));
    });
}

// With the clip stamp off the census leaves 0x9F a foreign opcode, as before the checked read; the
// `span_indirect:<register>` rows name each refused register once and count the rest.
#[cfg(test)]
#[test]
fn c3_span_indirect_rows_and_stamp_off_foreign() {
    use crate::hle::libs::agc::pm4_hdr;
    let words = [pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), 0x9000, 0, 1, 0xc003_2500, 0, 0, 0, 0];
    let run = |foreign_indirect: bool| {
        let (start, at) = (0x1000, 0x1000 + 16);
        let mut draws = SpanDraws::new(start, at + 20, std::iter::once(at), 1);
        let mut census = Census::new(foreign_indirect);
        for (i, word) in words.iter().copied().enumerate() { census.visit(&mut draws, start + 4 * i as u64, word); }
        census.first
    };
    assert_eq!(run(true), Some(Reason::Foreign(op::LOAD_CONTEXT_REG_INDEX as u8)));
    assert_eq!(run(false), None, "armed: the block is read at `finish`, not refused as an opcode");

    let pool = Pool::new();
    let score = Score::new(1, Mode::Native);
    let register = indirect::BlockRefusal::Register(0).code();
    for (register_offset, rva) in [(0x28c, 0x10), (0x28c, 0x20), (0x2a0, 0x30)] {
        score.refusal(Reason::Indirect(register, register_offset), 2, rva);
    }
    score.refusal(Reason::Indirect(indirect::BlockRefusal::TableInSpan.code(), 0), 1, 0x40);
    let mut out = String::new();
    render(&mut out, "N", Some(6), 0, 0.0, &score, &pool);
    for row in ["reason=span_indirect:0x28c walks=2", "reason=span_indirect:0x2a0 walks=1",
        "reason=span_indirect:table_in_span walks=1", "reason=span_foreign:0x9f walks=4"]
    {
        assert!(out.contains(&format!("phase=walk {row}")), "{row}
{out}");
    }
    assert!(out.contains("reason=span_foreign walks=4 parts=0 members=7 "), "{out}");
    assert!(!out.contains("span_indirect:other"));
    for offset in 0..INDIRECT_ROWS as u16 { score.refusal(Reason::Indirect(register, 0x300 + offset), 1, 0); }
    let mut out = String::new();
    render(&mut out, "N", Some(6), 0, 0.0, &score, &pool);
    assert!(out.lines().any(|row| row.ends_with("reason=span_indirect:other walks=3")), "{out}");
}
