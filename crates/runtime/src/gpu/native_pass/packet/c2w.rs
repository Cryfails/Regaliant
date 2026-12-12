//! The C2 consumer borrows the same sealed payload that Begin validated.

use super::*;
use crate::gpu::native_pass::direct::counts::{self, C2Phase, C2Price, C2Prices, C2Summary, KeyScope};
use crate::gpu::native_pass::direct::{
    part::{self, C3Port, Draw, ClearState, NativeUses, Preflight, Prepared, ProgramFacts, Refusal, Room, RuntimeRoute, ShGlobals, ShMember, ShStop, Stopped, Tag},
    record::{DrawWords, Family},
    span::{self, Kind, ShAction, SpanRecord, StageMember, Stop},
};
use crate::gpu::native_pass::direct::part::{DsRegs, EmitState, GameFixed, RasterEmission, RasterRegs};
use crate::gpu::cp::Space::{Ctx, Uc};
use crate::gpu::native_pass::setters::{Field, LINE_WIDTH_RESET, Summary};
use part::StateWord::{Register, Wireframe};
use crate::gpu::native_pass::direct::{bindings::PartWords, plan as lowering, ring, store_client::{self, RunInput, SpanKind, StageReceipt}, store_id::PresetWrites};
use super::super::readers::PacketHeader;
use crate::gpu::native_pass::direct::store::startup::{NativeStore, P7StoreLoad, P7StoreReady};
use crate::gpu::native_pass::witness::Batch as WitnessBatch;
use crate::gpu::vk::defer;
use std::ops::Range;

mod area;
mod loadop;
#[path = "depth_pass.rs"] pub(in crate::gpu) mod depth_pass;
mod prepare;
pub(in crate::gpu) mod whole;
pub(in crate::gpu) mod whole_facts;
pub(in crate::gpu) mod whole_feed;
pub(in crate::gpu) mod whole_inputs;
mod issues;
pub(in crate::gpu) mod close_resolver;
pub(in crate::gpu) mod span_own;
mod rres_native;
pub(crate) mod targets;
mod writes;

/// The provider for a KM window owned by the caller. 7B pins it at ordered apply.
pub(super) fn write_facts(
    epoch: u64, map: &Arc<keymap::KeyMap<KeyMapRecord>>,
) -> Option<Arc<dyn clip::stamp::reach::WriteFacts>> {
    writes::provider(super::super::requested_at_boot(), epoch, map)
}

pub(super) struct Part<'a> {
    pub(super) tag: Tag,
    walk: &'a Walk,
    view: MemberView<'a>,
    pub(super) ordinals: Range<usize>,
}

impl<'a> Part<'a> {
    /// The first ordinal past the members whose DRAW is before `to`, the recording's end, and inside the walk.
    fn bound(hit: &DrawHit<'a>, to: u64) -> usize {
        let to = to.min(hit.sealed.span.walk.bytes.end);
        hit.pool.view(hit.walk).partition(|member| member.draw < to)
    }

    pub(super) fn from_hit(hit: &DrawHit<'a>, recording: u64, to: u64) -> Option<Self> {
        let view = hit.pool.view(hit.walk);
        let first = hit.hint.member;
        let end = Self::bound(hit, to);
        (first < end).then_some(Self {
            tag: Tag { slot: hit.hint.slot, serial: hit.walk.serial, recording },
            walk: hit.walk, view, ordinals: first..end,
        })
    }

    /// The part's sealed runs (`seal_runs`).
    fn seal_runs(&self, out: &mut Vec<SealedRun>) {
        seal_runs(out, self.ordinals.clone(), |index| {
            let member = self.view.member(index)?;
            Some((self.view.run_ordinal(member), self.view.run_of(member)?))
        });
    }

    fn run_range(&self) -> Option<Range<u32>> {
        let run = |ordinal| self.view.member(ordinal).map(|member| self.view.run_ordinal(member) as u32);
        Some(run(self.ordinals.start)?..run(self.ordinals.end.checked_sub(1)?)? + 1)
    }

    fn mrt_preflight(&self, seal: &SealNeed) -> Result<(), Refusal> {
        self.mrt_preflight_with(seal, pass_colours)
    }

    fn mrt_preflight_with(&self, seal: &SealNeed,
        mut check: impl FnMut(u16, &[Option<ash::vk::Format>; 8]) -> Result<(), store_client::mrt::Refusal>,
    ) -> Result<(), Refusal> {
        let runs = self.run_range().ok_or(Refusal::MemberUnsettled)?;
        let colours = walk_colours(self.walk.values.pass);
        let segments = seal.segments[..usize::from(seal.count)].iter().flatten();
        let end = segments.clone().skip(1).map(|segment| segment.first_run).chain([seal.runs]);
        for (segment, end) in segments.zip(end) {
            if segment.first_run < runs.end && runs.start < end {
                check(segment.pair.handle, &colours).map_err(mrt_refusal)?;
            }
        }
        Ok(())
    }

    fn named_seal_refusal(&self, seal: &SealNeed) -> Option<Refusal> {
        // A refused seal stops at the first unresolved run. Count only the part
        // that contains that run, even if other parts of the walk are also old.
        let reason = seal.status.err()?;
        (matches!(reason, Refusal::MrtExportClassUnknown | Refusal::PixelInputControl)
            && self.run_range()?.contains(&seal.runs)).then_some(reason)
    }

    pub(super) fn member(&self, index: usize) -> Option<(&Member, &Run, DrawWords)> {
        if !self.ordinals.contains(&index) { return None; }
        let member = self.view.member(index)?;
        let words = member.settled.and(member.record).ok()?;
        let run = self.view.run_of(member)?;
        Some((member, run, DrawWords(words)))
    }
}

fn mrt_refusal(reason: store_client::mrt::Refusal) -> Refusal {
    use store_client::mrt::Refusal as Mrt;
    match reason {
        Mrt::StoreMiss => Refusal::StoreMiss,
        Mrt::ClassMismatch { .. } => Refusal::MrtClassMismatch,
        Mrt::TargetClassUnknown { .. } => Refusal::MrtTargetClassUnknown,
    }
}

fn rendering_targets(part: &Part<'_>, record: &SealRecord) -> Result<targets::Targets, &'static str> {
    let at = part.view.member(part.ordinals.start).map_or(0, |member| member.draw);
    targets::draw_targets(part.walk, record.open.bind.as_deref(), record.packets.as_deref(), at)
        .map_err(|reason| reason.name())
}

const RENDERING_REFUSALS: &[&str] = &[
    "target_record_unread", "target_view_derived", "target_layout_unknown", "target_meta_unproven",
    "colour_target_unread", "stencil_write_unread", "streamout_unproven", "ring_unproven",
    "target_witness_unread", "target_witness_differs", "effective_attachments_unread",
    "attachment_backing_generation_unread", "hazard_order_unproven", "target_refusal_unmapped",
];

static RECORDINGS: AtomicU64 = AtomicU64::new(1);

// C2W_ROOM counters, by slot. The first sixteen add up over recorders, the last four keep the largest.
const ROOM_PARTS: usize = 0;
const ROOM_MEMBERS: usize = 1;
const ROOM_UNHELD: usize = 2;
const ROOM_SHORT: usize = 3;
const ROOM_UNKNOWN: usize = 4;
const ROOM_OPS_SUM: usize = 5;
const ROOM_RESERVED: usize = 6;
const ROOM_HELD: usize = 7;
/// Arena words reserved for parts, words their run openers pushed through the plan, and the part of those past the
/// reserve (must be 0). Only parts with a plan count: in game no part has one.
const ROOM_WORDS_RESERVED: usize = 8;
const ROOM_WORDS_EMITTED: usize = 9;
const ROOM_WORDS_OVER: usize = 10;
/// Reads of the live registers the plan's witness made, and the ones that differed from the sealed value.
const ROOM_WITNESS_READS: usize = 11;
const ROOM_WITNESS_DIFFERS: usize = 12;
/// Parts whose need P3 knew at the room step, those of them that fit (refused `emit_missing`: no emit exists yet), and the
/// ones its need refused by name (C2W.30).
const ROOM_NEED_KNOWN: usize = 13;
const ROOM_FITS: usize = 14;
const ROOM_NEED_REFUSED: usize = 15;
const ROOM_OPS_MAX: usize = 16;
const ROOM_WORDS_MAX: usize = 17;
/// The largest known word need and SGPR dword need of a part.
const ROOM_WORDS_NEED_MAX: usize = 18;
const ROOM_SGPR_MAX: usize = 19;
/// The padding a uniform SGPR block may need ahead of it: the most a device asks for (256 bytes) in dwords. The real
/// alignment is the ring's (`ring::ubo_align`); the pack refuses what does not fit.
const UBO_PAD_WORDS: u32 = 256 / 4;
const ROOM_SUMS: usize = ROOM_OPS_MAX;
const ROOM_SLOTS: usize = 20;

/// Early closes of a part by reason: parts and old members, at and after the recording start.
const CLOSE_CELLS: usize = 4;

#[derive(Clone, Copy, Default)]
struct Row {
    parts: u64,
    members: u64,
    start_parts: u64,
    start_members: u64,
    first_rva: u32,
}

/// What P3 supplies for a part: its word need and the facts of its program interface that the P7
/// steps read. No implementation exists before P3 (`plan_for` gives none), so in game a part that
/// passes the SH step stops at the room step by name.
pub(super) trait Plan {
    /// Arena words the whole part needs.
    fn words(&self) -> usize;
    /// What P3 proves about the programs of member `ordinal`.
    fn facts(&self, ordinal: usize) -> Result<ProgramFacts, Refusal>;
    /// Any resource of the part's programs is written (`c2:stage_writes`).
    fn writes_resource(&self) -> bool;
    /// What the part's draws sample and read, as the rendering decision asks about them.
    fn uses(&self) -> NativeUses<'_>;
    /// The batch's retained handles now.
    fn handles(&self) -> u64;
    /// Arena words the last `members_left` members still need.
    fn words_left(&self, members_left: usize) -> usize;
    /// Opens the plan over the part's sealed run records and SH actions, before any claim. Every value it
    /// builds a word from is a sealed one (`SealedRun::root_words`, `SealedRun::header`). `starts[i]` is the start
    /// instance (`DrawWords.0[4]`) of the part's member `i`, as `sh[i]` is its SH action. `witness(space, index,
    /// sealed)` reads the live register and answers only whether it equals `sealed`: it can refuse the part, and
    /// no live value can reach the block.
    fn open(&mut self, runs: &[SealedRun], sh: &[ShAction], starts: &[u32],
        witness: &mut dyn FnMut(crate::gpu::cp::Space, u32, u32) -> bool) -> Result<(), Refusal>;
    /// Records member `ordinal` through the executor's command buffer. `price` is the member's issue price.
    fn emit(&mut self, cb: ash::vk::CommandBuffer, ordinal: usize, draw: Draw, price: &mut C2Price);
    /// The part's prefix was closed: the next member binds again.
    fn closed(&mut self);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum GateRefusal {
    ForcedOld,
    Legacy,
    MainCp,
    ComparisonOnly,
    SealUnavailable,
    StoreAbsent,
    StoreIncompatible,
    P3a19Missing,
}

impl GateRefusal {
    const NAMES: [&str; 8] = ["forced_old", "legacy", "main_cp", "comparison_only",
        "seal_unavailable", "store_absent", "store_incompatible", "p3a19_missing"];
}

pub(super) fn seal_route(mode: c3::Mode, legacy: bool) -> SealRoute {
    if mode == c3::Mode::ForcedOld { SealRoute::ForcedOld }
    else if legacy { SealRoute::Legacy }
    else { SealRoute::Normal }
}

fn old_gate(route: SealRoute) -> Option<GateRefusal> {
    match route {
        SealRoute::ForcedOld => Some(GateRefusal::ForcedOld),
        SealRoute::Legacy => Some(GateRefusal::Legacy),
        SealRoute::Normal | SealRoute::Overlap => None,
    }
}

enum PartGate<'a, 'p> {
    Off,
    Refused(GateRefusal),
    Allowed(&'a Part<'p>, P7StoreReady),
}

fn part_gate<'a, 'p>(part: &'a Part<'p>, request: Option<Result<(), GateRefusal>>,
    proof: impl FnOnce() -> Result<P7StoreReady, GateRefusal>,
) -> PartGate<'a, 'p> {
    let Some(route) = request else { return PartGate::Off; };
    match route.and_then(|()| proof()) {
        Ok(ready) => PartGate::Allowed(part, ready),
        Err(reason) => PartGate::Refused(reason),
    }
}

fn store_gate(store: Option<&NativeStore>, seal: impl FnOnce(&NativeStore) -> Result<(), GateRefusal>)
    -> Result<P7StoreReady, GateRefusal>
{
    let store = store.ok_or(GateRefusal::StoreAbsent)?;
    let ready = match store.p7_load() {
        P7StoreLoad::Incompatible => return Err(GateRefusal::StoreIncompatible),
        P7StoreLoad::P3a19Missing => return Err(GateRefusal::P3a19Missing),
        P7StoreLoad::Ready(ready) => ready,
    };
    seal(store)?;
    Ok(ready)
}

type WrapEmit = fn(P3Plan) -> Box<dyn Plan>;
const P7_EMIT: Option<WrapEmit> = None;

fn plan_for(gate: &PartGate<'_, '_>, seal: &SealNeed, need: Need, emit: Option<WrapEmit>) -> Option<Box<dyn Plan>> {
    let PartGate::Allowed(..) = gate else { return None; };
    with_emit(gate, emit, |part| P3Plan::new(part, seal, need))
}

/// Construct P3's plan only after both the part gate and the P7 emitter are available.
fn with_emit(gate: &PartGate<'_, '_>, emit: Option<WrapEmit>,
    p3: impl FnOnce(&Part<'_>) -> P3Plan,
) -> Option<Box<dyn Plan>> {
    let PartGate::Allowed(part, _ready) = gate else { return None; };
    Some(emit?(p3(part)))
}

// ---------------------------------------------------------------------------------------------
// C2W.30: P3's sizing of a part (DRAFT-C2W-P3B). The seal (`seal_need`, called once for each Candidate walk at queue submit) resolves
// each run's pair from the sealed headers and saves what the room step needs in a fixed record; the recorder reads that record
// (`need_for`) and sizes the part. Values come from sealed records and the store only: no live register, no `Cp::reg`. The sizing
// refuses by name and reserves nothing: no emit exists yet (`emit_missing`).

/// Run segments one walk may seal: a new segment starts where a run's (vs, ps) headers differ from the last run's.
pub(super) const SEAL_SEGMENTS: usize = 4;

/// A pair the seal resolved, and the first run of the walk that has it.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(Eq, PartialEq))]
#[allow(dead_code)] // Read by P3's plan from C2W.31 (`seal_facts`, `P3Plan`).
pub(super) struct Segment { first_run: u32, pair: store_client::SealedPair }

/// What the seal saved for P3. Fixed size, Copy, no heap. NONE: unarmed, a legacy walk or the store off.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(Eq, PartialEq))]
pub(super) struct SealNeed {
    /// NONE: `room_unknown_p3`.
    status: Result<(), Refusal>,
    /// Number of runs in the sealed walk.
    runs: u32,
    /// Descriptors of every run of the walk: the vertex and the pixel stage's `descriptors`, summed.
    descriptors: u32,
    /// SGPR dwords of every run and stage (`LoweredStage::dwords`), summed.
    sgpr_dwords: u32,
    count: u8,
    segments: [Option<Segment>; SEAL_SEGMENTS],
}

impl SealNeed {
    pub(super) const NONE: Self =
        Self { status: Err(Refusal::RoomUnknownP3), runs: 0, descriptors: 0, sgpr_dwords: 0, count: 0, segments: [None; SEAL_SEGMENTS] };
}

/// Full words captured at walk open from the same raster and depth owner reads.
#[derive(Clone, Default)]
pub(super) struct OpenEvidence {
    raster_words: [Option<u32>; 3],
    depth_words: Option<[u32; 2]>,
    bind: Option<Arc<BindTargets>>,
}

impl OpenEvidence {
    pub(super) fn with_bind(bind: Option<Arc<BindTargets>>) -> Self { Self { bind, ..Self::default() } }

    pub(super) fn capture_raster(&mut self, matched: &[Read<RasterValue>; 3], slots: &[u8; 48]) {
        self.raster_words = std::array::from_fn(|i| matched[i].ok().map(|_| dword(slots, i * 16 + 4)));
    }

    pub(super) fn finish(&mut self, memory: &Memory<'_>, pass: Read<PassSlot>,
        raster: &[Read<RasterValue>; 3], byte_match: &[Read<RasterValue>; 3],
    ) {
        for (i, word) in self.raster_words.iter_mut().enumerate() {
            if raster[i] != byte_match[i] { *word = None; }
        }
        // TRACE-PASS-SETUP: the depth bind copies the owner's register image.
        self.depth_words = pass.ok().filter(|pass| pass.depth != 0).and_then(|pass| {
            let pairs = memory.read::<16>(pass.depth, 0x1dc)?;
            (dword(&pairs, 0) == 0x10 && dword(&pairs, 8) == 0x11)
                .then(|| [dword(&pairs, 4), dword(&pairs, 12)])
        });
    }

    // All slots with the run's sealed constructor must agree on the full word.
    fn raster_word(&self, constructors: &[Read<RasterValue>; 3], raster: RasterValue) -> Option<u32> {
        let mut words = constructors.iter().zip(self.raster_words)
            .filter_map(|(value, word)| (*value == Ok(raster)).then_some(word));
        let first = words.next()??;
        words.all(|word| word == Some(first)).then_some(first)
    }
}

#[derive(Clone)]
pub(super) struct SealRecord {
    open: OpenEvidence,
    pub(super) need: SealNeed,
    packets: Option<Arc<span::PacketSeal>>,
    target_candidate: Result<Arc<targets::Targets>, targets::TargetRefusal>,
}

impl Default for SealRecord {
    fn default() -> Self { Self { open: OpenEvidence::default(), need: SealNeed::NONE, packets: None,
        target_candidate: Err(targets::TargetRefusal::TargetRecordUnread) } }
}

// The armed score owns one row per packet slot. A batch already retains its
// score, so replay keeps the original rows alive even after a new arm.
pub(super) struct SealTable(
    Box<[parking_lot::RwLock<SealRecord>]>,
    // Allocated only with the armed seals.
    Box<[BindTargetSlot]>,
    targets::WitnessCounts,
);

impl SealTable {
    fn new() -> Self {
        Self(
            (0..SLOT_COUNT).map(|_| parking_lot::RwLock::new(SealRecord::default())).collect(),
            (0..PRODUCERS).map(|_| BindTargetSlot::default()).collect(),
            targets::WitnessCounts::default(),
        )
    }

    pub(super) fn bind_slot(&self, index: usize) -> &BindTargetSlot { &self.1[index] }

    fn target_hold(&self, id: usize, at: u64, port: &dyn C3Port, site: targets::WitnessSite) {
        let bind = self.0[id].read().open.bind.clone();
        let _ = targets::check_targets(bind.as_deref(), &mut |key| port.checked_state_word(at, key), &self.2, site);
    }

    pub(super) fn capture_open(&self, id: usize, open: OpenEvidence) {
        // Packet ownership pins the slot until its batch is done. A new walk
        // at this slot replaces the open words and clears the previous need.
        *self.0[id].write() = SealRecord { open, ..SealRecord::default() };
    }
}

pub(super) fn arm_seals(score: &c3::Score) {
    if crate::gpu::native_pass::direct::store::startup::enabled() {
        score.seals.get_or_init(SealTable::new);
    }
}

pub(super) fn capture_score(epoch: u64) -> Option<Arc<c3::Score>> {
    c3::WINDOW.read().as_ref().filter(|score| score.epoch == epoch).cloned()
}

/// A whole-pass part's C2 phases, into the window's totals (the one price of the pass; its owner's thread).
pub(super) fn fold_whole_price(epoch: u64, price: &C2Price) {
    if let Some(score) = capture_score(epoch) { score.opening.price.fold(price); }
}

pub(super) fn stop_seals(epoch: u64) {
    let mut window = c3::WINDOW.write();
    if window.as_ref().is_some_and(|score| score.epoch == epoch && score.seals.get().is_some()) {
        // Report and retained batches have their own score references.
        *window = None;
    }
}

pub(super) fn seal_candidate(score: Option<&c3::Score>, id: usize, seal: impl FnOnce(&mut SealNeed)) {
    if let Some(table) = score.and_then(|score| score.seals.get()) {
        let mut need = SealNeed::NONE;
        seal(&mut need);
        table.0[id].write().need = need;
    }
}

pub(super) fn packet_capture(score: Option<&c3::Score>, walk: &Walk) -> Option<Vec<u32>> {
    score.filter(|score| score.mode != c3::Mode::ForcedOld)?.seals.get()?;
    if walk.legacy_reads { return None; }
    let bytes = walk.span_end.checked_sub(walk.bounds.cursor)?;
    let words = usize::try_from(bytes / 4).ok()?;
    (bytes & 3 == 0 && (1..=span::PacketSeal::MAX_WORDS).contains(&words)).then(|| Vec::with_capacity(words))
}

fn generation(walk: &Walk) -> (u64, u64, u64) { (walk.epoch, walk.producer, walk.serial) }

pub(super) fn seal_packets(score: Option<&c3::Score>, id: usize, walk: &Walk, words: Vec<u32>) {
    if let Some(table) = score.and_then(|score| score.seals.get()) {
        let mut seal = table.0[id].write();
        seal.packets = span::PacketSeal::new(generation(walk), walk.bounds.cursor, walk.span_end, words).map(Arc::new);
        // Keep the sealed ranges while streamout awaits the issue-time proof.
        seal.target_candidate = targets::seal_targets(walk, seal.open.bind.as_deref(), seal.packets.as_deref()).map(Arc::new);
        let status = match &seal.target_candidate {
            Ok(candidate) => candidate.require_complete(),
            Err(reason) => Err(*reason),
        };
        if let Err(reason) = status { table.2.note_seal_refusal(reason); }
    }
}

/// Walks sealed with the store on, those that sealed whole, and their elapsed clock ticks.
/// Process totals: the seal runs at queue submit, outside any recorder's window.
static SEAL_WALKS: AtomicU64 = AtomicU64::new(0);
static SEAL_OK: AtomicU64 = AtomicU64::new(0);
static SEAL_TICKS: AtomicU64 = AtomicU64::new(0);

/// Called once for each candidate walk at seal. With the store off, `out` stays NONE.
pub(super) fn seal_need(out: &mut SealNeed, view: MemberView<'_>) {
    if !crate::gpu::native_pass::direct::store::startup::enabled() { return; }
    let t0 = crate::gpu::flightrec::now();
    seal_need_with(out, view.runs(), &mut |vs, ps| {
        let pair = store_client::resolve_at_seal(vs, ps)?;
        let lowered = store_client::plan::lowered(pair.handle).ok_or(Refusal::StoreMiss)??;
        Ok((pair, lowered))
    });
    SEAL_WALKS.fetch_add(1, Relaxed);
    SEAL_OK.fetch_add(u64::from(out.status.is_ok()), Relaxed);
    SEAL_TICKS.fetch_add(crate::gpu::flightrec::now().saturating_sub(t0), Relaxed);
}

/// `seal_need` over explicit inputs. `resolve` gives the pair of a run's stage headers and its lowering. In run order: a run's
/// VS must be read and present and its PS read (`store_unformed`); a pair equal to the last run's reuses its segment, another takes
/// a new one (`pair_ways_full` past `SEAL_SEGMENTS`). The first refusal sets the status and stops: no later run is read and
/// nothing is allocated.
fn seal_need_with<'r, 'l>(out: &mut SealNeed, runs: impl Iterator<Item = &'r Run>,
    resolve: &mut dyn FnMut(PacketHeader, Option<PacketHeader>) -> Result<(store_client::SealedPair, &'l lowering::Lowered), Refusal>,
) {
    let mut need = SealNeed { status: Ok(()), ..SealNeed::NONE };
    let mut last: Option<(PacketHeader, Option<PacketHeader>, &'l lowering::Lowered)> = None;
    let outcome = (|| -> Result<(), Refusal> {
        for (ordinal, run) in runs.enumerate() {
            let Ok(Some(vs)) = run.stages[0] else { return Err(Refusal::StoreUnformed) };
            let Ok(ps) = run.stages[1] else { return Err(Refusal::StoreUnformed) };
            let lowered = match last {
                Some((last_vs, last_ps, lowered)) if last_vs == vs && last_ps == ps => lowered,
                _ => {
                    if usize::from(need.count) == SEAL_SEGMENTS { return Err(Refusal::PairWaysFull); }
                    let (pair, lowered) = resolve(vs, ps)?;
                    need.segments[usize::from(need.count)] = Some(Segment { first_run: ordinal as u32, pair });
                    need.count += 1;
                    last = Some((vs, ps, lowered));
                    lowered
                }
            };
            need.runs += 1;
            let stages = [Some(&lowered.vertex), lowered.pixel.as_ref().map(|(stage, _)| stage)];
            for stage in stages.into_iter().flatten() {
                need.descriptors = need.descriptors.saturating_add(u32::from(stage.descriptors));
                // A uniform block takes whole uvec4s and starts on the ring's uniform alignment (at most UBO_PAD_WORDS words).
                let words = match stage.iface {
                    lowering::SgprIface::Uniform => stage.block_words() as u32 + UBO_PAD_WORDS,
                    lowering::SgprIface::Push { .. } => u32::from(stage.dwords),
                };
                need.sgpr_dwords = need.sgpr_dwords.saturating_add(words);
            }
        }
        // A walk with no run has nothing to size.
        if need.count == 0 { Err(Refusal::StoreUnformed) } else { Ok(()) }
    })();
    need.status = outcome;
    *out = need;
}

/// Arena words and SGPR dwords for the whole sealed walk, which bounds any part of it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Need { pub(super) words: usize, pub(super) sgpr_dwords: u32 }

/// P3's sizing before the first claim. Each receipt head is an Acquire load.
fn need_for(seal: &SealNeed) -> Result<Need, Refusal> {
    need_with(seal, &store_client::receipt_head)
}

fn need_words(runs: usize, descriptors: u32) -> usize {
    // DeferSink binds vertex and fragment, the geometry slot when the device enables it and the two tessellation slots when it enables those: the
    // bound is the five slots of the most it binds (`MAX_BIND_SLOTS`).
    // Each run adds its bind, push and state words, plus its descriptors. Use the sealed descriptor sum.
    let opener_words = lowering::run_words(lowering::MAX_BIND_SLOTS, 0, true) + lowering::STATE_WORDS_MAX;
    part::words_known(0)
        .saturating_add(runs.saturating_mul(opener_words))
        .saturating_add((descriptors as usize).saturating_mul(lowering::DESCRIPTOR_WORDS))
}

/// `need_for` over an explicit head loader. In this order: the seal's own status, the SGPR dwords against the walk cap (the ring,
/// `walk.rs`'s cap: refused, never print-only), then each receipt's head.
fn need_with(seal: &SealNeed, head: &dyn Fn(StageReceipt) -> Option<u16>) -> Result<Need, Refusal> {
    seal.status?;
    if seal.sgpr_dwords as usize > ring::RING_BYTES / 4 { return Err(Refusal::SgprRoomShort); }
    for segment in seal.segments.iter().flatten() {
        for receipt in [Some(segment.pair.vs), segment.pair.ps].into_iter().flatten() {
            if head(receipt) != Some(receipt.version_index.get()) { return Err(Refusal::HeaderChanged); }
        }
    }
    let words = need_words(seal.runs as usize, seal.descriptors);
    Ok(Need { words, sgpr_dwords: seal.sgpr_dwords })
}

/// The walk's saved seal record.
pub(super) fn sealed_need(score: Option<&c3::Score>, id: usize, acceptance: c3::Acceptance) -> SealRecord {
    if acceptance == c3::Acceptance::Candidate && let Some(table) = score.and_then(|score| score.seals.get()) {
        return table.0[id].read().clone();
    }
    SealRecord::default()
}

/// What P3 gives the open step besides a plan: its sizing of the part, and the facts of each member's programs that the SH step
/// reads (`seal_facts`, or a test's).
struct SealView<'a> {
    need: Result<Need, Refusal>,
    facts: &'a dyn Fn(usize) -> Result<ProgramFacts, Refusal>,
    colours: &'a dyn Fn() -> Result<(), Refusal>,
}

/// P3's store accessors and live witness: the production accessors (`LIVE`), or a test's.
#[derive(Clone, Copy)]
struct Source {
    lowered: fn(u16) -> Option<Result<&'static lowering::Lowered, Refusal>>,
    head: fn(StageReceipt) -> Option<u16>,
    cpu_args: fn() -> Option<bool>,
    program: fn(PacketHeader, StageReceipt) -> Option<store_client::ProgramStamp>,
}

impl Source {
    const LIVE: Self = Self { lowered: store_client::plan::lowered, head: store_client::receipt_head, cpu_args: lowering::cpu_args_now, program: store_client::program_stamp };
}

/// The segment of the sealed walk that holds run `run`: the last whose first run is not after it.
fn segment_of(segments: &[Option<Segment>; SEAL_SEGMENTS], run: u32) -> Option<&Segment> {
    segments.iter().flatten().take_while(|segment| segment.first_run <= run).last()
}

/// The base word fact comes from the sealed run's instance location and the lowering's user mask.
/// A walk without a successful seal keeps the existing unknown SH facts.
fn facts_with(seal: &SealNeed, run: u32, inst_loc: Option<u32>, src: &Source) -> Result<ProgramFacts, Refusal> {
    if seal.status.is_err() { return Ok(ProgramFacts::UNKNOWN); }
    let segment = segment_of(&seal.segments, run).ok_or(Refusal::StoreMiss)?;
    let lowered = (src.lowered)(segment.pair.handle).ok_or(Refusal::StoreMiss)??;
    // Remove this refusal-only witness when P3a's sealed cpu_args fact lands.
    if (src.cpu_args)() != Some(false) { return Err(Refusal::CpuArgsUnproven); }
    Ok(ProgramFacts {
        cpu_args: None,
        uses_base_word: inst_loc.and_then(|location| lowering::uses_base_word(lowered.vertex.user_mask, location)),
    })
}

/// The member's program facts come from its sealed run. A refused seal costs one compare.
fn seal_facts(part: &Part<'_>, seal: &SealNeed, ordinal: usize, src: &Source) -> Result<ProgramFacts, Refusal> {
    if seal.status.is_err() { return Ok(ProgramFacts::UNKNOWN); }
    let member = part.view.member(ordinal).ok_or(Refusal::MemberUnsettled)?;
    let run = part.view.run_of(member).ok_or(Refusal::MemberUnsettled)?;
    facts_with(seal, part.view.run_ordinal(member) as u32, run.instance.ok(), src)
}

/// KM calls this for each issued family-1 draw before it can build an issue
/// attempt. Only the checked family, sealed pair, and native lowering supply
/// write evidence. KM still checks the exact issue and accepted disposition.
#[allow(dead_code)] // KM owns the live ticket and issue wiring.
pub(super) fn seal_write_issue(
    epoch: u64, key: clip::stamp::reach::DrawKey, family: Family, pair: store_client::SealedPair,
    stages: u8, bindings: keymap::BindingsProof, targets: TargetsFact,
) -> Result<keymap::SealedIssue<TargetsFact>, &'static str> {
    let armed = super::super::requested_at_boot() && keymap::armed() && clip::stamp::epoch() == epoch;
    prove_issue_bindings(armed, family, pair, store_client::plan::lowered).map_err(writes::Refusal::name)?;
    if !targets.complete() { return Err(keymap::KmRefusal::IssueFactsUnproven.name()); }
    keymap::SealedIssue::from_seal(epoch, key, pair, stages, bindings, targets).map_err(keymap::KmRefusal::name)
}

/// `seal_write_issue` for a draw of the whole Spot pass, which has no member-walk family: the same proofs minus the
/// family gate (the pass's own checks are the draw's bind: one sealed pair, its lowering, its targets). The stages that
/// issued are the lowering's own: the vertex stage, and the pixel stage when the lowering has one; `from_seal` refuses a
/// pair whose pixel receipt disagrees. `armed` is `keymap::armed()` with the stamp epoch equal to `epoch`; `lowered` is
/// the store's lowering of the pair (a test's differs).
pub(super) fn seal_spot_issue(
    armed: bool, epoch: u64, key: clip::stamp::reach::DrawKey, pair: store_client::SealedPair, bindings: keymap::BindingsProof,
    targets: TargetsFact, lowered: impl FnOnce(u16) -> Option<Result<&'static lowering::Lowered, Refusal>>,
) -> Result<keymap::SealedIssue<TargetsFact>, &'static str> {
    let unknown = writes::Refusal::ShaderWriteUnknown;
    if !armed { return Err(unknown.name()); }
    let lowered = lowered(pair.handle).and_then(Result::ok).ok_or(unknown.name())?;
    writes::empty_bindings(pair, lowered).map_err(writes::Refusal::name)?;
    if !targets.complete() { return Err(keymap::KmRefusal::IssueFactsUnproven.name()); }
    let stages = keymap::VS | if lowered.pixel.is_some() { keymap::PS } else { 0 };
    keymap::SealedIssue::from_seal(epoch, key, pair, stages, bindings, targets).map_err(keymap::KmRefusal::name)
}

fn prove_issue_bindings(
    armed: bool, family: Family, pair: store_client::SealedPair,
    lowered: impl FnOnce(u16) -> Option<Result<&'static lowering::Lowered, Refusal>>,
) -> Result<(), writes::Refusal> {
    let unknown = writes::Refusal::ShaderWriteUnknown;
    if !armed || !family.fits() { return Err(unknown); }
    let lowered = lowered(pair.handle).and_then(Result::ok).ok_or(unknown)?;
    writes::empty_bindings(pair, lowered).map(|_| ())
}

/// The mapping of the walk's private `Guard` to the lowering's `RootGuard`.
fn root_guard(guard: Guard) -> lowering::RootGuard {
    match guard {
        Guard::Consumed => lowering::RootGuard::Consumed,
        Guard::NotConsumed => lowering::RootGuard::NotConsumed,
        Guard::Stale => lowering::RootGuard::Stale,
    }
}

/// P3's half of a plan: what it proves about a part from the seal's record and the store, and the opening of its words
/// (`open`: P3a's `evaluate_part` over the sealed runs). `with_emit` (P7) wraps it with `uses`, `handles`, `emit` and `closed`. The
/// buffers are kept across opens: no allocation after warm-up.
#[allow(dead_code)] // No emit exists to wrap it (`with_emit`).
pub(super) struct P3Plan {
    /// The part's first ordinal: makes each run's `first` relative to the part (`evaluate_part` wants the first run at 0).
    start: usize,
    members: usize,
    need: Need,
    runs: usize,
    descriptors: u32,
    segments: [Option<Segment>; SEAL_SEGMENTS],
    /// Any resource of the part's programs is written, or a lowering is missing (counted as writing).
    writes: bool,
    /// The facts of the programs of each run of the part, by the run's first ordinal.
    facts: Vec<(usize, Result<ProgramFacts, Refusal>)>,
    inputs: Vec<RunInput<'static>>,
    /// The opened block of words, for P7's emit.
    words: PartWords,
    src: Source,
}

#[allow(dead_code)] // No emit exists to wrap it (`with_emit`).
impl P3Plan {
    fn new(part: &Part<'_>, seal: &SealNeed, need: Need) -> Self {
        let src = Source::LIVE;
        let mut facts = Vec::new();
        let mut last = None;
        for ordinal in part.ordinals.clone() {
            let at = part.view.member(ordinal).map(|member| part.view.run_ordinal(member));
            // A member the walk does not hold has no run: its own entry, which says nothing.
            if at.is_none() || at != last { facts.push((ordinal, seal_facts(part, seal, ordinal, &src))); }
            last = at;
        }
        Self::from_parts(part.ordinals.start, part.ordinals.len(), seal, need, facts, src)
    }

    fn from_parts(start: usize, members: usize, seal: &SealNeed, need: Need, facts: Vec<(usize, Result<ProgramFacts, Refusal>)>, src: Source) -> Self {
        let writes = seal.segments.iter().flatten()
            .any(|segment| !matches!((src.lowered)(segment.pair.handle), Some(Ok(lowered)) if !lowered.writes_resource));
        Self {
            start, members, need, runs: seal.runs as usize, descriptors: seal.descriptors, segments: seal.segments, writes, facts,
            inputs: Vec::new(), words: PartWords::default(), src,
        }
    }

    fn words(&self) -> usize { self.need.words }

    /// Each remaining member can open at most one run. Keep the walk's full descriptor
    /// allowance since the remaining part can start in any run.
    fn words_left(&self, left: usize) -> usize {
        if left == 0 { return 0; }
        need_words(self.runs.min(left), self.descriptors)
    }

    fn facts(&self, ordinal: usize) -> Result<ProgramFacts, Refusal> {
        let at = self.facts.partition_point(|&(first, _)| first <= ordinal).saturating_sub(1);
        self.facts.get(at).map_or(Ok(ProgramFacts::UNKNOWN), |&(_, facts)| facts)
    }

    fn writes_resource(&self) -> bool { self.writes }

    /// Opens the part's words before any claim. In order, for each run: its root by C2-W's guard rule (an unread root
    /// `bind_unknown`, a stale guard `root_guard_disagrees`), its stage headers (unread, or no run ordinal: `bind_unknown`), its
    /// first member made relative to the part (`program_interface` before the part's start), its pair's lowering. Then the first run's
    /// pixel pair: its receipt head (`store_header_changed`) and the live 0x203 held to the registered word through `witness`
    /// (`shader_control_witness_differs`), and every later run's word must be the first's (the live register shows only the first's).
    /// Then P3a's evaluation, whose guard rule is the stricter one (`NotConsumed` on a stage that needs its root refuses): a part
    /// passes only if both pass. No live value reaches a word.
    #[cfg(test)]
    fn open(&mut self, runs: &[SealedRun], sh: &[ShAction], starts: &[u32],
        witness: &mut dyn FnMut(crate::gpu::cp::Space, u32, u32) -> bool,
    ) -> Result<(), Refusal> {
        self.inputs.clear();
        for run in runs {
            // A root nothing consumed gives no words (`Ok(None)`): it is not taken as safe, and the evaluation refuses a stage that needs it.
            run.root_words()?;
            let root = run.root.map_err(|_| Refusal::BindUnknown)?;
            let stages = run.stages.map(lowering::StageHeader::from);
            if stages.contains(&lowering::StageHeader::Unread) { return Err(Refusal::BindUnknown); }
            let at = run.run.ok_or(Refusal::BindUnknown)?;
            let first = run.first.checked_sub(self.start).ok_or(Refusal::ProgramInterface)?;
            let segment = segment_of(&self.segments, at).ok_or(Refusal::StoreMiss)?;
            let lowered = match (self.src.lowered)(segment.pair.handle) {
                Some(Ok(lowered)) => lowered,
                Some(Err(reason)) => return Err(reason),
                None => return Err(Refusal::StoreMiss),
            };
            let root = lowering::RootRecord { words: root.words, guards: root.guards.map(root_guard) };
            self.inputs.push(RunInput { first, lowered, root: Some(root), stages });
        }
        let mut first_pair: Option<store_client::SealedPair> = None;
        for run in runs {
            let segment = run.run.and_then(|at| segment_of(&self.segments, at)).ok_or(Refusal::BindUnknown)?;
            match first_pair {
                None => {
                    first_pair = Some(segment.pair);
                    if let Some(ps) = segment.pair.ps {
                        if (self.src.head)(ps) != Some(ps.version_index.get()) { return Err(Refusal::HeaderChanged); }
                        if !witness(crate::gpu::cp::Space::Ctx, 0x203, segment.pair.ps_word) { return Err(Refusal::ShaderControl); }
                    }
                }
                Some(first) => if segment.pair.ps_word != first.ps_word { return Err(Refusal::ShaderControl); },
            }
        }
        let span = if self.members == 1 { SpanKind::Point } else { SpanKind::Packets };
        store_client::evaluate_part(&mut self.words, &self.inputs, sh, starts, span, witness)
    }
}

// ---------------------------------------------------------------------------------------------
// C2W.34: pass state comes from the run and walk seals and an applicable census.


type StateWitness<'a> = dyn FnMut(part::StateWord) -> Option<u32> + 'a;

#[derive(Clone, Copy, PartialEq, Eq)]
enum WordComparison { Equal, Absent, Different(u32) }

fn compare_word(expected: u32, read: impl FnOnce() -> Option<u32>, tally: &mut [u64; 2]) -> WordComparison {
    tally[0] += 1;
    match read() {
        None => WordComparison::Absent,
        Some(word) if word == expected => WordComparison::Equal,
        Some(word) => {
            tally[1] += 1;
            WordComparison::Different(word ^ expected)
        }
    }
}

fn witness_location(key: part::StateWord) -> (u64, u32) {
    match key {
        Register(Ctx, index) => (1, index),
        Register(Uc, index) => (2, index),
        Register(crate::gpu::cp::Space::Sh, index) => (3, index),
        Wireframe => (4, 0),
    }
}

fn witness_fault(phase: u64, key: part::StateWord, reason: Refusal) -> u64 {
    let (space, index) = witness_location(key);
    (phase << 56) | ((reason as u64) << 40) | (space << 32) | u64::from(index)
}

const C2W_38_REFUSALS: &[Refusal] = &[Refusal::DrawLocationUnread, Refusal::DrawLocationDiffers];
const C2W_B5_REFUSALS: &[Refusal] = &[
    Refusal::MrtClassMismatch, Refusal::MrtTargetClassUnknown,
    Refusal::MrtExportClassUnknown, Refusal::PixelInputControl,
];

const C2W_35_REFUSALS: &[Refusal] = &[
    Refusal::WitnessAbsent, Refusal::PacketConsumedUnchecked, Refusal::NumInstancesZero,
    Refusal::InstanceSlotReadDiffers, Refusal::DrawInitiatorUnsupported,
];


struct StateCheck<'a, 'w> {
    witness: &'a mut StateWitness<'w>,
    tally: &'a mut [u64; 2],
}

impl StateCheck<'_, '_> {
    fn compare(&mut self, key: part::StateWord, sealed: u32) -> WordComparison {
        compare_word(sealed, || (self.witness)(key), self.tally)
    }

    fn word(&mut self, key: part::StateWord, sealed: u32, unread: Refusal, differs: Refusal) -> Result<(), Refusal> {
        match self.compare(key, sealed) {
            WordComparison::Equal => Ok(()),
            WordComparison::Absent => Err(unread),
            WordComparison::Different(_) => Err(differs),
        }
    }
}

const SAMPLE_REGS: [u32; 4] = [0x201, 0x292, 0x293, 0x2f8];

// Sources already sealed at the walk or run boundary. Missing sources stay
// absent until their owning reader or a complete census supplies evidence.
struct StateInput {
    boundary: u64,
    extent: [u32; 2],
    prim: Option<u32>,
    wireframe: u8,
    mode: u32,
    clip: Option<u32>,
    vte: Option<u32>,
    viewport: Option<[u32; 6]>,
    scissors: Option<[(u32, u32); 4]>,
    depth: Option<[u32; 2]>,
    controls: [u32; 2],
    db_render: Option<u32>,
    shader_control: Option<u32>,
    stencil: Option<[u32; 2]>,
    samples: Option<[u32; 4]>,
    sample_mask_reset: bool,
    alpha_to_coverage_reset: bool,
    line_word: Option<u32>,
    line_reset: bool,
    streamout_inactive: bool,
    clear_free: bool,
}

#[allow(dead_code)] // The checked state and claim are consumed by native rendering in C2W.40.
enum PendingState {
    Sources(StateInput),
    Checked(RunState),
}

#[allow(dead_code)]
struct RunState {
    state: EmitState,
    claim: part::ClaimSealed,
}

impl StateInput {
    fn from_run(walk: &Walk, run: &Run, boundary: u64, evidence: &OpenEvidence, tunes_active: bool,
        census: Option<Summary>,
    ) -> Result<Self, Refusal> {
        if tunes_active { return Err(Refusal::DiagTune); }
        let pass = walk.values.pass.map_err(|_| Refusal::ViewportUnavailable)?;
        if !extent_in_range(pass.extent) { return Err(Refusal::ViewportUnavailable); }
        if pass.depth == 0 || !no_colour(pass) { return Err(Refusal::Target); }
        let raster = run.raster.map_err(|_| Refusal::RasterWitness)?;
        let wireframe = walk.values.polygon.map_err(|_| Refusal::PolygonModeUnread)?;
        let mode = evidence.raster_word(&walk.values.raster, raster).ok_or(Refusal::RasterModeUnread)?;
        let preset = walk.values.preset.map_err(|_| Refusal::PresetUnavailable)?;
        let raw_reset = |register| census.and_then(|census| census.raw_reset(register));
        // B3 (RPERF-R296) covers this depth-only pass family at both views.
        let traced_family = !walk.legacy_reads && pass.valid & 1 != 0
            && matches!(pass.bind_rva, SPOT | CASCADE | CASCADE_ALT) && pass.bind_rva == walk.caller_rva;
        let allow = |field| census.map_or(traced_family, |census| census.allow(field).is_ok());
        let [eqaa, mode0, mode1, aa] = SAMPLE_REGS.map(raw_reset);
        Ok(Self {
            boundary,
            extent: pass.extent,
            // TRACE-PASS-SETUP: the walk's title store and AGC prim state carry this full word.
            prim: traced_family.then_some(4),
            wireframe,
            mode,
            clip: None, // WD-7B proves the clip pair, leaving the full reaching word open.
            vte: raw_reset(0x206),
            viewport: None, // The pass extent alone cannot prove the effective Z transform.
            scissors: None, // The pass rectangle alone cannot prove the effective intersection.
            depth: evidence.depth_words,
            controls: [dword(&preset, 4), dword(&preset, 12)],
            db_render: raw_reset(0x000),
            shader_control: None, // Needs the bound stage's full control at this run.
            stencil: None, // The preset's trailing bytes do not resolve both reference/mask words.
            samples: eqaa.zip(mode0).zip(mode1.zip(aa)).map(|((eqaa, mode0), (mode1, aa))| [eqaa, mode0, mode1, aa]),
            sample_mask_reset: allow(Field::SampleMask),
            alpha_to_coverage_reset: allow(Field::AlphaToCoverage),
            line_word: None,
            line_reset: census.map_or(traced_family, |census| census.raw_reset(0x282) == Some(LINE_WIDTH_RESET)),
            streamout_inactive: false, // Filled only by the issue-time target proof.
            clear_free: false, // Ordered clears require a native rendering proof.
        })
    }

    fn checked(&self, live: &mut StateWitness<'_>, tally: &mut [u64; 2]) -> Result<RunState, Refusal> {
        let mut check = StateCheck { witness: live, tally };
        let prim = self.prim.ok_or(Refusal::PrimitiveTypeUnread)?;
        check.word(Register(Uc, 0x242), prim, Refusal::PrimitiveTypeUnread, Refusal::RasterWitness)?;
        let (topology, _, rect) = part::topology_of(prim).ok_or(Refusal::RasterWitness)?;
        if prim != 4 || rect { return Err(Refusal::RasterWitness); }
        check.word(Register(Ctx, 0x205), self.mode, Refusal::RasterModeUnread, Refusal::RasterWitness)?;
        check.word(Wireframe, u32::from(self.wireframe), Refusal::PolygonModeUnread, Refusal::PolygonModeDiffers)?;
        let polygon = polygon_mode(self.wireframe, self.mode)?;
        let clip = self.clip.ok_or(Refusal::RasterizerDiscardUnread)?;
        // Compare the full word. Give kill its own refusal when it changes.
        match check.compare(Register(Ctx, 0x204), clip) {
            WordComparison::Equal => {}
            WordComparison::Absent => return Err(Refusal::RasterizerDiscardUnread),
            WordComparison::Different(bits) if bits & (1 << 22) != 0 => return Err(Refusal::RasterizerDiscardDiffers),
            WordComparison::Different(_) => return Err(Refusal::DepthClip),
        }
        let discard = clip & (1 << 22) != 0;
        if discard { return Err(Refusal::RasterizerDiscardUnsupported); }
        if !matches!(clip, 0 | 0x0c00_0000) { return Err(Refusal::ClipUnavailable); }
        let depth_clamp = part::depth_clamp_of(clip);
        let mut ctx = |index, word, unread, differs| check.word(Register(Ctx, index), word, unread, differs);
        if self.mode & (1 << 11 | 1 << 12) != 0 {
            // Neither face's full bias block, including clamp, is sealed here.
            return Err(Refusal::DepthBiasUnproven);
        }
        if polygon == ash::vk::PolygonMode::LINE {
            if let Some(width) = self.line_word {
                ctx(0x282, width, Refusal::LineWidthUnread, Refusal::LineWidthDiffers)?;
                if width != LINE_WIDTH_RESET { return Err(Refusal::LineWidthUnproven); }
            } else if !self.line_reset {
                return Err(Refusal::LineWidthUnread);
            }
        }
        // One pixel is the accepted PA_SU_LINE_CNTL reset. Vulkan also requires
        // a legal width when the checked topology and polygon mode draw no lines.
        let line_width = 1.0f32.to_bits();
        let [zinfo, sinfo] = self.depth.ok_or(Refusal::DepthFormatUnread)?;
        ctx(0x010, zinfo, Refusal::DepthFormatUnread, Refusal::Target)?;
        ctx(0x011, sinfo, Refusal::DepthFormatUnread, Refusal::Target)?;
        let samples = self.samples.ok_or(Refusal::SampleCountUnread)?;
        for (index, word) in SAMPLE_REGS.into_iter().zip(samples) {
            ctx(index, word, Refusal::SampleCountUnread, Refusal::SampleCountDiffers)?;
        }
        let samples_vk = raster_samples(samples, zinfo)?;
        let vte = self.vte.ok_or(Refusal::ViewportVteUnread)?;
        ctx(0x206, vte, Refusal::ViewportVteUnread, Refusal::Viewport)?;
        if vte != 0x43f { return Err(Refusal::ViewportUnavailable); }
        let words = self.viewport.ok_or(Refusal::ViewportWordsUnread)?;
        for (index, word) in (0x10f..=0x114).zip(words) {
            ctx(index, word, Refusal::ViewportWordsUnread, Refusal::Viewport)?;
        }
        let scissors = self.scissors.ok_or(Refusal::ScissorUnread)?;
        for (base, (tl, br)) in [0x00c, 0x081, 0x090, 0x094].into_iter().zip(scissors) {
            ctx(base, tl, Refusal::ScissorUnread, Refusal::Viewport)?;
            ctx(base + 1, br, Refusal::ScissorUnread, Refusal::Viewport)?;
        }
        let [dctl, sctl] = self.controls;
        ctx(0x200, dctl, Refusal::PresetUnavailable, Refusal::PresetUnavailable)?;
        ctx(0x10b, sctl, Refusal::PresetUnavailable, Refusal::PresetUnavailable)?;
        let db_render = self.db_render.ok_or(Refusal::DepthRenderUnread)?;
        ctx(0x000, db_render, Refusal::DepthRenderUnread, Refusal::ClearSubstitution)?;
        if db_render != 0 { return Err(Refusal::ClearSubstitution); }
        let shader_control = self.shader_control.ok_or(Refusal::ShaderControlUnread)?;
        ctx(0x203, shader_control, Refusal::ShaderControlUnread, Refusal::ShaderControl)?;
        let [refm, refm_bf] = if part::stencil_consumed(dctl, sctl) {
            let [front, back] = self.stencil.ok_or(Refusal::StencilRefmaskUnread)?;
            ctx(0x10c, front, Refusal::StencilRefmaskUnread, Refusal::PresetUnavailable)?;
            ctx(0x10d, back, Refusal::StencilRefmaskUnread, Refusal::PresetUnavailable)?;
            if shader_control & 6 != 0 { return Err(Refusal::StencilExportWords); }
            [front, back]
        } else { [0; 2] }; // The checked controls disable the tests or select ALWAYS/KEEP.
        if !self.streamout_inactive { return Err(Refusal::StreamoutUnproven); }
        if !self.clear_free { return Err(Refusal::ClearIntentUnread); }
        if !self.sample_mask_reset { return Err(Refusal::SampleMaskUnread); }
        if !self.alpha_to_coverage_reset { return Err(Refusal::AlphaCoverageUnread); }
        let format = super::super::tables::depth_format(zinfo & 3, sinfo & 1 != 0).map_err(|_| Refusal::Target)?;
        let aspects = crate::gpu::images::aspects(format);
        let depth_aspect = aspects.contains(ash::vk::ImageAspectFlags::DEPTH);
        if !depth_aspect { return Err(Refusal::Target); }
        let stencil_aspect = aspects.contains(ash::vk::ImageAspectFlags::STENCIL);
        let regs = DsRegs { depth_aspect, stencil_aspect, zinfo, dctl, db_render, sctl, refm, refm_bf,
            shader_control, export_tune: false };
        let ds = regs.facts();
        let raster = RasterRegs {
            mode: self.mode, rect, prim, indexed: true,
            // A checked triangle list cannot restart. Disabled bias cannot
            // consume the offset words, and the tune gate excludes clear-value bias.
            restart_word: 0, dctl, sctl, z_test: ds.z_test, z_write: ds.z_write, refm: ds.refm, refm_bf: ds.refm_bf,
            poly: [0; 5], depth_clear: 0, eq_bias: None,
        }.facts();
        let extent = (self.extent[0], self.extent[1]);
        let (viewport, approximated) = part::viewport_of(vte, words, extent);
        if approximated { return Err(Refusal::ViewportUnavailable); }
        let (x0, y0, x1, y1) = part::scissor_of(scissors, samples[1] & 2 != 0, extent);
        if x1 <= x0 || y1 <= y0 { return Err(Refusal::Target); }
        let scissor = ash::vk::Rect2D { offset: ash::vk::Offset2D { x: x0, y: y0 },
            extent: ash::vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 } };
        let seven = GameFixed {
            sample_mask: Some([!0; 2]), alpha_to_coverage: Some(false), alpha_to_one: Some(false),
            // This depth-only pass has no color result for a logic op to affect.
            logic_rop: Some(0xcc), depth_clip: Some(!depth_clamp), depth_bounds_off: dctl & 8 == 0,
        }.checked(depth_clamp)?;
        let emission = RasterEmission { discard, polygon, line_width, samples: samples_vk };
        Ok(RunState { state: EmitState::from_facts(topology, viewport, scissor, &raster, &ds, depth_clamp, &seven, emission),
            claim: part::ClaimSealed { ds: regs, extent } })
    }
}

fn polygon_mode(wireframe: u8, mode: u32) -> Result<ash::vk::PolygonMode, Refusal> {
    // TRACE-C2-STATE10 and the title constructor at +0x902350.
    match (wireframe != 0, (mode >> 3) & 3, (mode >> 5) & 7, (mode >> 8) & 7) {
        (false, 1, 2, 2) => Ok(ash::vk::PolygonMode::FILL),
        (true, 1, 1, 1) => Ok(ash::vk::PolygonMode::LINE),
        _ => Err(Refusal::PolygonModeUnsupported),
    }
}

fn raster_samples(control: [u32; 4], zinfo: u32) -> Result<ash::vk::SampleCountFlags, Refusal> {
    // This slice supports the console's single-sample setup. DB_Z_INFO holds
    // the independently sealed depth attachment's log2 sample count.
    if control != [0, 2, 0x0602_0000, 0] { return Err(Refusal::SampleCountUnsupported); }
    if zinfo & 0xc != 0 { return Err(Refusal::SampleCountDiffers); }
    Ok(ash::vk::SampleCountFlags::TYPE_1)
}

fn state_refusal_field(reason: Refusal) -> Option<&'static str> {
    use Refusal::*;
    Some(match reason {
        PrimitiveTypeUnread => "VGT_PRIMITIVE_TYPE",
        RasterModeUnread => "PA_SU_SC_MODE_CNTL",
        RasterizerDiscardUnread | RasterizerDiscardDiffers | RasterizerDiscardUnsupported => "PA_CL_CLIP_CNTL",
        PolygonModeUnread | PolygonModeDiffers | PolygonModeUnsupported => "polygon_mode",
        LineWidthUnread | LineWidthDiffers | LineWidthUnproven => "PA_SU_LINE_CNTL",
        SampleCountUnread | SampleCountDiffers | SampleCountUnsupported => "rasterization_samples",
        DepthBiasUnproven => "polygon_offset",
        ViewportVteUnread => "PA_CL_VTE_CNTL",
        ViewportWordsUnread => "viewport_transform",
        ScissorUnread => "scissor",
        DepthFormatUnread => "DB_Z_INFO/DB_STENCIL_INFO",
        DepthRenderUnread => "DB_RENDER_CONTROL",
        ShaderControlUnread => "DB_SHADER_CONTROL",
        StencilRefmaskUnread => "DB_STENCILREFMASK/DB_STENCILREFMASK_BF",
        SampleMaskUnread => "sample_mask",
        AlphaCoverageUnread => "alpha_to_coverage",
        StreamoutUnproven => "streamout",
        ClearIntentUnread => "ordered_clear",
        _ => return None,
    })
}

#[cfg(test)]
fn c2w_34_refusals() -> &'static [Refusal] {
    &Refusal::C2_ALL[Refusal::PrimitiveTypeUnread as usize..=Refusal::ClearIntentUnread as usize]
}

impl<'a> Part<'a> {
    /// Keep the sealed sources for each run. The checked port must agree before Vulkan state is derived.
    fn build_states(&self, out: &mut Vec<Result<PendingState, Refusal>>, record: &SealRecord, census: Option<Summary>) {
        out.clear();
        let seal = &record.need;
        let streamout_inactive = self.view.member(self.ordinals.start).is_some_and(|first|
            record.target_candidate.as_ref().is_ok_and(|targets| targets.complete_at(self.walk.epoch, first.draw).is_ok()));
        let mut last = None;
        let tunes_active = crate::gpu::exec::draw::state_tunes_active() || crate::gpu::tune::stencil_export() == 1;
        for ordinal in self.ordinals.clone() {
            let Some(member) = self.view.member(ordinal) else { out.push(Err(Refusal::MemberUnsettled)); last = None; continue; };
            let at = self.view.run_ordinal(member);
            let Some(run) = self.view.run_of(member) else { out.push(Err(Refusal::MemberUnsettled)); last = None; continue; };
            if last != Some(at) {
                let state = StateInput::from_run(self.walk, run, member.draw, &record.open, tunes_active, census).map(|mut input| {
                    input.streamout_inactive = streamout_inactive;
                    if let Some(segment) = u32::try_from(at).ok().filter(|&at| seal.status.is_ok() && at < seal.runs)
                        .and_then(|at| segment_of(&seal.segments, at))
                    {
                        if segment.pair.ps.is_some() && matches!(run.stages[1], Ok(Some(header)) if header.complete) {
                            input.shader_control = Some(segment.pair.ps_word);
                        }
                    }
                    PendingState::Sources(input)
                });
                out.push(state);
                last = Some(at);
            }
        }
    }
}

/// What the sealed walk holds of one run of a part, copied out of its `Run`: the first member of the part in it
/// and the sealed root words and stage headers. Nothing here is read from the CP's register file.
#[derive(Clone, Copy, Debug)]
pub(super) struct SealedRun {
    pub(super) first: usize,
    index: Read<(u64, u32, u32)>,
    instance: Read<u32>,
    /// The run's ordinal in the walk (the seal's `Segment::first_run` counts in these), none for a run the walk does not hold.
    pub(super) run: Option<u32>,
    pub(super) root: Read<Root>,
    pub(super) stages: [Read<Option<super::super::readers::PacketHeader>>; 2],
}

impl SealedRun {
    fn new(first: usize, run: &Run) -> Self { Self { first, run: None, root: run.root, stages: run.stages, index: run.index, instance: run.instance } }

    /// The root words a program that reads its root pair gets, by the guard rule of the packet reader
    /// (packet.rs, `Value::Pair`): a run that was not read is `bind_unknown`, a stale guard is
    /// `root_guard_disagrees`, a consumed one is the sealed pair, and a root nothing consumed is `None`.
    #[allow(dead_code)]
    pub(super) fn root_words(&self) -> Result<Option<[u32; 2]>, Refusal> {
        let root = self.root.map_err(|_| Refusal::BindUnknown)?;
        if root.guards.contains(&Guard::Stale) { Err(Refusal::Root) }
        else if root.guards.contains(&Guard::Consumed) { Ok(Some(root.words)) }
        else { Ok(None) }
    }

    /// The sealed vertex or pixel header. None means the run has no program in that stage.
    /// The seal uses the header's entry to resolve the pair in the store.
    #[allow(dead_code)]
    pub(super) fn header(&self, stage: usize) -> Result<Option<super::super::readers::PacketHeader>, Refusal> {
        self.stages[stage].map_err(|_| Refusal::BindUnknown)
    }
}

/// The runs of the part `ordinals`, in order, into `out` (kept across parts: no allocation after warm-up). `run_at`
/// gives a member's run ordinal and sealed record, or none for a member or run the walk does not hold: that member
/// gets its own unread entry, which the plan refuses by name.
fn seal_runs<'a>(out: &mut Vec<SealedRun>, ordinals: Range<usize>, run_at: impl Fn(usize) -> Option<(usize, &'a Run)>) {
    out.clear();
    let mut last = None;
    for ordinal in ordinals {
        let Some((at, run)) = run_at(ordinal) else {
            out.push(SealedRun::new(ordinal, &Run::default()));
            last = None;
            continue;
        };
        if last != Some(at) {
            out.push(SealedRun { run: u32::try_from(at).ok(), ..SealedRun::new(ordinal, run) });
            last = Some(at);
        }
    }
}

/// A native part that passed its preflight: the claimed prefix is closed once, by the first trigger.
struct Active {
    tag: Tag,
    prepared: Prepared<Room>,
    plan: Box<dyn Plan>,
    globals: ShGlobals,
    /// The depth and stencil writes of every member: the walk's preset (none in mode F).
    writes: [bool; 2],
    receipt: Arc<c3::NativePartReceipt>,
    /// The part's ordinals and the next one to issue.
    start: usize,
    end: usize,
    next: usize,
    /// Opened at a worker recording's first command.
    at_start: bool,
    /// Members were issued since the last close.
    dirty: bool,
    first_outcome: bool,
    ended: bool,
    /// The span's record is the CP's: the old core skips the part's state packets until the part ends.
    span_open: bool,
    /// The recording end the part's `end` was last bounded by (`Local::rebound`): `u64::MAX` before the first member.
    to: u64,
    /// Arena words reserved for the part, and the ones its run openers have pushed so far.
    words: usize,
    spent: usize,
    /// The run the plan's last issued member bound (none at the part's start and after each close).
    bound: Option<usize>,
}

/// What the part's span stage reads and decides before the room step (`Local::open_native`).
type Stage<'a> = &'a mut dyn FnMut(&mut dyn C3Port, &mut SpanRecord, &[ShAction], &mut [u64; 2], &mut u64) -> Result<(), Stop>;

/// C2W_SPAN counters, by slot. Parts, packets and writes owned, SH slots routed through the record, hand-backs and
/// the writes they gave, records that differed at the skip, then the two C3 counts (late hand-backs at a chunk end,
/// records dropped by an adopted chunk state), which `Totals::stray` takes from the recorder's `span::take_stray`.
const SPAN_PARTS: usize = 0;
const SPAN_PACKETS: usize = 1;
const SPAN_WRITES: usize = 2;
const SPAN_SH: usize = 3;
const SPAN_HANDBACKS: usize = 4;
const SPAN_HANDBACK_WRITES: usize = 5;
const SPAN_DIFFERS: usize = 6;
const SPAN_LATE: usize = 7;
const SPAN_DROPPED: usize = 8;
const SPAN_SLOTS: usize = 9;

/// D1_KEYS cells: one for each key group, then the native scopes that issued.
const KEY_CELLS: usize = counts::key::GROUPS + 1;

enum Open { Opened, Refused(Refusal), GiveBack }

#[derive(Clone, Copy)]
enum RefusalPhase { PreOpen, Words, Prepare, FirstHold, LaterHold }

impl RefusalPhase {
    const NAMES: [&str; 5] = ["pre_open", "words", "prepare", "first_hold", "later_hold"];
}

enum OpenWork { Attempts, WordsOk, Prepared, PrepareGiveBack, Openers, Retired }
enum HoldOutcome { Issued, ClaimLost, GiveBack }

struct OpenCounts<T> {
    work: [T; OpenWork::Retired as usize + 1],
    // First attempt, then subsequent attempts. These outcomes and the named refusals are disjoint.
    hold: [[T; HoldOutcome::GiveBack as usize + 1]; 2],
    refused: [[T; Refusal::C2_ALL.len()]; RefusalPhase::NAMES.len()],
}

impl OpenCounts<u64> {
    fn refuse(&mut self, phase: RefusalPhase, reason: Refusal) {
        self.refused[phase as usize][reason as usize] += 1;
    }
}

pub(super) struct Local {
    recording: u64,
    decision: Option<(Tag, usize, Option<Refusal>, bool)>,
    opening: [Row; Refusal::C2_ALL.len()],
    gate: [u64; GateRefusal::NAMES.len() + 1],
    open_counts: OpenCounts<u64>,
    rendering_refusals: [u64; RENDERING_REFUSALS.len()],
    room: [u64; ROOM_SLOTS],
    closing: [[u64; CLOSE_CELLS]; Refusal::C2_ALL.len()],
    price: C2Price,
    active: Option<Active>,
    /// The SH action of each member of the part being opened or issued, from its first ordinal.
    /// Kept across parts: no allocation after warm-up.
    sh: Vec<[Option<(u32, u32)>; 2]>,
    /// The start instance of each member of that part (its draw words' fifth word), filled with `sh`.
    /// Kept across parts: no allocation after warm-up.
    starts: Vec<u32>,
    /// The sealed runs of the part being opened or issued, filled only for a part that has a plan (`seal_runs`).
    /// Kept across parts: no allocation after warm-up.
    runs: Vec<SealedRun>,
    /// The State of each run of that part (C2W.27: `build_states`), in the same order and for the same parts as `runs`.
    /// Kept across parts: no allocation after warm-up.
    states: Vec<Result<PendingState, Refusal>>,
    /// The span of the part being opened: staged here, the CP's from the part's first issued member until it ends.
    /// Kept across parts: no allocation after warm-up.
    span: SpanRecord,
    spans: [u64; SPAN_SLOTS],
    /// The first write no part could own, packed (`Kind` + 1, register), or 0.
    first_unowned: u64,
    first_state_fault: u64,
    first_word_fault: u64,
    proof: Option<Box<prepare::Scratch>>,
    resolved_members: [u64; 2],
    pub(super) c3: c3::Local,
}

impl Local {
    pub(super) fn new() -> Self {
        Self { recording: RECORDINGS.fetch_add(1, Relaxed), decision: None,
            opening: [Row::default(); Refusal::C2_ALL.len()], gate: [0; GateRefusal::NAMES.len() + 1],
            open_counts: OpenCounts { work: [0; OpenWork::Retired as usize + 1], hold: [[0; HoldOutcome::GiveBack as usize + 1]; 2],
                refused: [[0; Refusal::C2_ALL.len()]; RefusalPhase::NAMES.len()] },
            rendering_refusals: [0; RENDERING_REFUSALS.len()],
            room: [0; ROOM_SLOTS],
            closing: [[0; CLOSE_CELLS]; Refusal::C2_ALL.len()], price: C2Price::new(true), active: None, sh: Vec::new(), starts: Vec::new(), runs: Vec::new(), states: Vec::new(),
            span: SpanRecord::default(), spans: [0; SPAN_SLOTS], first_unowned: 0, first_state_fault: 0, first_word_fault: 0, proof: None, resolved_members: [0; 2], c3: Default::default() }
    }

    /// The SH decision of every member of a part, before the room step: from sealed data and one
    /// snapshot of the old arm's globals (`part::sh_decide`), with no CP read and no program
    /// lookup. The actions go to `self.sh`, and each member's start instance to `self.starts`. A member
    /// it cannot decide refuses the part by name.
    fn sh_stage(&mut self, g: &ShGlobals, plan: Option<&dyn Plan>, facts: &dyn Fn(usize) -> Result<ProgramFacts, Refusal>, ordinals: Range<usize>,
        member: impl Fn(usize) -> Result<ShMember, Refusal>,
    ) -> Result<(), Refusal> {
        self.sh.clear();
        self.starts.clear();
        for ordinal in ordinals {
            // A plan's facts first; with none, the seal's (`seal_facts`): one decision for both paths.
            let facts = plan.map_or_else(|| facts(ordinal), |plan| plan.facts(ordinal))?;
            let member = member(ordinal)?;
            self.starts.push(member.record[4]);
            match part::sh_decide(g, facts, &member) {
                Ok(action) => self.sh.push(action),
                Err(ShStop::Unknown) => return Err(Refusal::ShActionUnknown),
                Err(ShStop::IndexBounds) => return Err(Refusal::IndexBounds),
            }
        }
        Ok(())
    }

    /// Opens a part: the SH step, then the room step. Before P3 (`plan` none) every part that passes
    /// the SH step is refused at the room step by name.
    fn open_native(&mut self, port: &mut dyn C3Port, tag: Tag, family: Family, ordinals: Range<usize>,
        member: impl Fn(usize) -> Result<ShMember, Refusal>, span: Option<Stage<'_>>, plan: Option<Box<dyn Plan>>,
        p3: SealView<'_>, writes: impl FnOnce() -> Result<[bool; 2], Refusal>, at_start: bool,
    ) -> Open {
        let t0 = crate::gpu::flightrec::now();
        let globals = port.sh_globals();
        if let Err(reason) = self.sh_stage(&globals, plan.as_deref(), p3.facts, ordinals.clone(), member) {
            self.open_counts.refuse(RefusalPhase::PreOpen, reason);
            return Open::Refused(reason);
        }
        // The span step: the part's state writes are owned or the part is refused, before the room step and any claim.
        if let Some(stage) = span {
            let mut tally = [0; 2];
            let outcome = stage(&mut *port, &mut self.span, &self.sh, &mut tally, &mut self.first_word_fault);
            self.room[ROOM_WITNESS_READS] += tally[0];
            self.room[ROOM_WITNESS_DIFFERS] += tally[1];
            if let Err(stop) = outcome {
                if let (Refusal::SpanStateUnowned, Some((kind, index)), 0) = (stop.reason, stop.what, self.first_unowned) {
                    self.first_unowned = (kind as u64 + 1) << 32 | u64::from(index);
                }
                self.open_counts.refuse(RefusalPhase::PreOpen, stop.reason);
                return Open::Refused(stop.reason);
            }
        }
        let Some(plan) = plan else {
            self.span.clear();
            return Open::Refused(self.room_decision(ordinals.len(), p3.need));
        };
        self.note_need(p3.need);
        self.price.note(C2Phase::Preflight, crate::gpu::flightrec::now().saturating_sub(t0));
        let opened = match writes() {
            Ok(writes) => self.claim_part(port, tag, family, ordinals, plan, globals, writes, at_start, p3.colours),
            Err(reason) => {
                self.open_counts.refuse(RefusalPhase::PreOpen, reason);
                Open::Refused(reason)
            }
        };
        if !matches!(opened, Open::Opened) { self.span.clear(); }
        opened
    }

    fn rendering_refusal(&mut self, phase: RefusalPhase, detail: &str) -> Refusal {
        let cell = RENDERING_REFUSALS.iter().position(|&reason| reason == detail)
            .unwrap_or(RENDERING_REFUSALS.len() - 1);
        self.rendering_refusals[cell] += 1;
        let reason = Refusal::RenderingUnavailable;
        self.open_counts.refuse(phase, reason);
        reason
    }

    fn prove_candidate(
        &mut self, part: &Part<'_>, port: &mut dyn C3Port, record: &SealRecord,
        need: Need, fetch: Option<span::Fetch<'_>>, mode: c3::Mode,
    ) -> Refusal {
        if let Err(reason) = self.check_draw_preflight(|| part.mrt_preflight(&record.need)) { return reason; }
        let targets = match rendering_targets(part, record) {
            Ok(targets) => targets,
            Err(detail) => return self.rendering_refusal(RefusalPhase::PreOpen, detail),
        };
        let mut scratch = self.proof.take().unwrap_or_default();
        let result = self.prepare_candidate(&mut scratch, part, port, record, need, fetch, mode, &targets);
        scratch.clear();
        self.proof = Some(scratch);
        self.span.clear();
        self.sh.clear();
        self.starts.clear();
        self.runs.clear();
        self.states.clear();
        result
    }

    fn prepare_candidate(
        &mut self, scratch: &mut prepare::Scratch, part: &Part<'_>, port: &mut dyn C3Port,
        record: &SealRecord, need: Need, fetch: Option<span::Fetch<'_>>, mode: c3::Mode,
        targets: &targets::Targets,
    ) -> Refusal {
        let seal = &record.need;
        let mut tally = [0; 2];
        let frozen = scratch.freeze(part, record, &port.sh_globals(), &mut self.sh, &mut self.starts)
            .and_then(|()| check_location(scratch.draws.first().map(|draw| draw.location),
                || port.fetched_location(scratch.draws[0].at, fetch)));
        let staged = frozen.and_then(|()| {
            let proof = SpanProof { packets: record.packets.as_ref(), fetch, need: seal };
            span_stage_ordered(part, port, &mut self.span, &self.sh, Some(proof), &mut tally, &mut self.first_word_fault, true)
                .map_err(|stop| {
                    if let (Refusal::SpanStateUnowned, Some((kind, index)), 0) = (stop.reason, stop.what, self.first_unowned) {
                        self.first_unowned = (kind as u64 + 1) << 32 | u64::from(index);
                    }
                    stop.reason
                })
        }).and_then(|()| part_writes(part.walk, mode));
        self.room[ROOM_WITNESS_READS] += tally[0];
        self.room[ROOM_WITNESS_DIFFERS] += tally[1];
        if let Err(reason) = staged {
            self.open_counts.refuse(RefusalPhase::PreOpen, reason);
            return reason;
        }

        self.note_need(Ok(need));
        part.seal_runs(&mut self.runs);
        part.build_states(&mut self.states, record, None);
        let mut boundary = self.span.witnesses();
        let mut tally = [0; 2];
        let mut fault = None;
        let mut witness = |run: usize, space, index, sealed| {
            let at = part.view.member(self.runs[run].first).map_or(0, |member| member.draw);
            let key = Register(space, index);
            let observed = || boundary.before_draw(at, space, index).or_else(|| port.checked_state_word(0, key));
            let result = compare_word(sealed, observed, &mut tally);
            if result != WordComparison::Equal && fault.is_none() { fault = Some((result, key)); }
            result == WordComparison::Equal
        };
        self.open_counts.work[OpenWork::Attempts as usize] += 1;
        let opened = scratch.open_words(seal, &self.runs, &self.sh, &self.starts, &mut witness, port.native_executor());
        self.room[ROOM_WITNESS_READS] += tally[0];
        self.room[ROOM_WITNESS_DIFFERS] += tally[1];
        if let Err(reason) = opened {
            let reason = match fault {
                Some((WordComparison::Absent, _)) => Refusal::WitnessAbsent,
                _ => reason,
            };
            if let Some((_, key)) = fault && self.first_word_fault == 0 {
                self.first_word_fault = witness_fault(1, key, reason);
            }
            self.open_counts.refuse(RefusalPhase::Words, reason);
            return reason;
        }
        self.open_counts.work[OpenWork::WordsOk as usize] += 1;
        let prepared = self.hold_states_at(port, true).and_then(|()| self.price.phase(C2Phase::Resolve, |_| {
            scratch.vulkan(&self.runs, &self.states, port.native_executor().ok_or(Refusal::BindUnknown)?)
        }));
        if let Err(reason) = prepared {
            self.open_counts.refuse(RefusalPhase::Prepare, reason);
            return reason;
        }
        if let Err(detail) = scratch.rendering_inputs(targets) {
            return self.rendering_refusal(RefusalPhase::Prepare, detail);
        }
        self.resolved_members[0] += scratch.draws.len() as u64;
        for (i, run) in self.runs.iter().enumerate() {
            if matches!(run.stages[1], Ok(Some(_))) {
                let end = self.runs.get(i + 1).map_or(part.ordinals.end, |next| next.first);
                self.resolved_members[1] += (end - run.first) as u64;
            }
        }
        self.open_counts.work[OpenWork::Prepared as usize] += 1;
        self.open_counts.work[OpenWork::Retired as usize] += 1;
        Refusal::EmitMissing
    }

    fn check_draw_preflight(&mut self, check: impl FnOnce() -> Result<(), Refusal>) -> Result<(), Refusal> {
        check().inspect_err(|&reason| self.open_counts.refuse(RefusalPhase::PreOpen, reason))
    }

    /// The steps that need P3's plan, in order: no written resource, the rendering claim, then the
    /// room reservation after the last step that can stop.
    fn claim_part(&mut self, port: &mut dyn C3Port, tag: Tag, family: Family, ordinals: Range<usize>,
        mut plan: Box<dyn Plan>, globals: ShGlobals, writes: [bool; 2], at_start: bool,
        colours: impl FnOnce() -> Result<(), Refusal>,
    ) -> Open {
        if let Err(reason) = self.check_draw_preflight(colours) { return Open::Refused(reason); }
        if plan.writes_resource() {
            self.open_counts.refuse(RefusalPhase::PreOpen, Refusal::StageWrites);
            return Open::Refused(Refusal::StageWrites);
        }
        // The plan opens over the sealed run records before any claim or reservation. The port is only a witness:
        // it answers whether a live register equals the sealed value, and each read and each difference is counted.
        let mut tally = [0; 2];
        let mut fault = None;
        let mut witness = |space, index, sealed| {
            let key = Register(space, index);
            let result = compare_word(sealed, || port.checked_state_word(0, key), &mut tally);
            if result != WordComparison::Equal && fault.is_none() { fault = Some((result, key)); }
            result == WordComparison::Equal
        };
        self.open_counts.work[OpenWork::Attempts as usize] += 1;
        let opened = plan.open(&self.runs, &self.sh, &self.starts, &mut witness);
        self.room[ROOM_WITNESS_READS] += tally[0];
        self.room[ROOM_WITNESS_DIFFERS] += tally[1];
        if let Err(reason) = opened {
            let reason = match fault {
                Some((WordComparison::Absent, _)) => Refusal::WitnessAbsent,
                _ => reason,
            };
            if let Some((_, key)) = fault && self.first_word_fault == 0 {
                self.first_word_fault = witness_fault(1, key, reason);
            }
            self.open_counts.refuse(RefusalPhase::Words, reason);
            return Open::Refused(reason);
        }
        self.open_counts.work[OpenWork::WordsOk as usize] += 1;
        let result = self.prepare_part(port, tag, family, ordinals, plan, globals, writes, at_start);
        match result {
            Open::Opened => self.open_counts.work[OpenWork::Prepared as usize] += 1,
            Open::Refused(reason) => self.open_counts.refuse(RefusalPhase::Prepare, reason),
            Open::GiveBack => self.open_counts.work[OpenWork::PrepareGiveBack as usize] += 1,
        }
        result
    }

    fn prepare_part(&mut self, port: &mut dyn C3Port, tag: Tag, family: Family, ordinals: Range<usize>,
        plan: Box<dyn Plan>, globals: ShGlobals, writes: [bool; 2], at_start: bool,
    ) -> Open {
        // Check the sealed state sources before rendering claims or reservations.
        if let Err(reason) = self.hold_states(port) { return Open::Refused(reason); }
        let claimed = port.claim_rendering(&plan.uses(), writes);
        // The claim's own live reads of the CP are counted witnesses too.
        let [reads, differs] = counts::take_claim_witness();
        self.room[ROOM_WITNESS_READS] += reads;
        self.room[ROOM_WITNESS_DIFFERS] += differs;
        let claimed = match claimed {
            Ok(claimed) => claimed,
            Err(Stopped::Refused(reason)) => return Open::Refused(reason),
            Err(Stopped::GiveBack) => return Open::GiveBack,
        };
        if claimed.begun { self.c3.rendering_begun += 1 } else { self.c3.rendering_reused += 1 }
        let (start, end, members) = (ordinals.start, ordinals.end, ordinals.len());
        let (words, handles) = (plan.words(), plan.handles());
        let mut reservation = None;
        let result = part::preflight(tag, family, ordinals, claimed.identity,
            ClearState { substitutes_draw: false, pending: false }, &mut self.price, |_| {
                let room = Room::reserve(claimed.identity, handles, members, words);
                reservation = Some(room.as_ref().map(|_| ()).map_err(|&reason| reason));
                let room = room.map_err(Stopped::Refused)?;
                Ok((port.identity(), Some(room)))
            });
        if let Some(reserved) = reservation {
            self.note_room(reserved, members);
            if reserved.is_ok() {
                self.room[ROOM_RESERVED] += 1;
                self.room[ROOM_WORDS_RESERVED] += words as u64;
            }
        }
        match result {
            Preflight::Prepared(prepared) => {
                self.active = Some(Active { tag, prepared, plan, globals, writes, receipt: Arc::new(c3::NativePartReceipt::new(tag)),
                    start, end, next: start, at_start, dirty: false, first_outcome: false, ended: false,
                    span_open: false, to: u64::MAX,
                    words, spent: 0, bound: None });
                Open::Opened
            }
            Preflight::Refused(reason) => Open::Refused(reason),
            Preflight::GiveBack => Open::GiveBack,
        }
    }

    /// Derive the state only after checked witnesses agree. Count the first failure before any claim.
    fn hold_states(&mut self, port: &mut dyn C3Port) -> Result<(), Refusal> {
        self.hold_states_at(port, false)
    }

    fn hold_states_at(&mut self, port: &dyn C3Port, ordered: bool) -> Result<(), Refusal> {
        let mut tally = [0u64; 2];
        let mut outcome = Ok(());
        let mut boundary = ordered.then(|| self.span.witnesses());
        for state in &mut self.states {
            let checked = match state {
                Err(reason) => Err(*reason),
                Ok(PendingState::Sources(run)) => {
                    let mut last = None;
                    let differs = tally[1];
                    let checked = run.checked(&mut |key| {
                        let source = match key {
                            Register(space, index) => boundary.as_mut().and_then(|words| words.before_draw(run.boundary, space, index)),
                            _ => None,
                        };
                        let word = source.or_else(|| port.checked_state_word(run.boundary, key));
                        last = Some((key, word.is_none()));
                        word
                    }, &mut tally);
                    if let (Err(reason), Some((key, unread))) = (&checked, last)
                        && (unread || tally[1] != differs || *reason == Refusal::ClearSubstitution)
                    {
                        if self.first_state_fault == 0 { self.first_state_fault = witness_fault(0, key, *reason); }
                        let reason = if unread { Refusal::WitnessAbsent } else { *reason };
                        if self.first_word_fault == 0 {
                            let phase = match key {
                                Register(Ctx, 0x010 | 0x011 | 0x200 | 0x10b | 0x10c | 0x10d | 0x000) => 4,
                                _ => 2,
                            };
                            self.first_word_fault = witness_fault(phase, key, reason);
                        }
                        Err(reason)
                    } else {
                        checked
                    }
                },
                Ok(PendingState::Checked(_)) => Err(Refusal::PartMoved),
            };
            match checked {
                Ok(checked) => *state = Ok(PendingState::Checked(checked)),
                Err(reason) => { outcome = Err(reason); break; }
            }
        }
        self.room[ROOM_WITNESS_READS] += tally[0];
        self.room[ROOM_WITNESS_DIFFERS] += tally[1];
        outcome
    }

    /// The part ends: its span goes back to the CP first (every held write, in order), then the draw state is restored.
    fn close(&mut self, port: &mut dyn C3Port, active: &mut Active) {
        self.end_span(port, active);
        self.close_prefix(port, active);
    }

    /// Restores the CP's and the executor's draw state after the active part's issued prefix, once
    /// for each prefix. It records nothing, so it is safe after an executor stop.
    fn close_prefix(&mut self, port: &mut dyn C3Port, active: &mut Active) {
        if !std::mem::take(&mut active.dirty) { return; }
        // The executor's binds are reset: the plan binds again at its next member.
        active.bound = None;
        active.plan.closed();
        self.price.phase(C2Phase::Close, |_| port.close_graphics());
        self.c3.binds_invalidated += 1;
    }

    /// The span's end: the CP gives back what it holds and returns the record. Its counts fold here.
    fn end_span(&mut self, port: &mut dyn C3Port, active: &mut Active) {
        if !std::mem::take(&mut active.span_open) { return; }
        let back = port.hand_back(true);
        // A late or dropped close (a chunk end, an adopted state) already gave the span back and counted it: this call
        // has nothing to give, so it is not a hand-back. The record it left comes back for the next part.
        if back.record.is_none() && back.writes == 0 && back.packets == 0 {
            if let Some(spare) = span::take_spare() { self.span = spare; }
            return;
        }
        self.spans[SPAN_HANDBACKS] += 1;
        self.spans[SPAN_HANDBACK_WRITES] += back.writes;
        let Some(mut record) = back.record else { return };
        let counts = record.take_counts();
        for (slot, count) in [(SPAN_PACKETS, counts.packets_owned), (SPAN_WRITES, counts.writes_owned), (SPAN_SH, counts.sh_slots), (SPAN_DIFFERS, counts.differs_at_skip)] {
            self.spans[slot] += count;
        }
        let local = &mut self.c3;
        local.old_state_in_covered += counts.old_state_in_covered;
        local.old_core_in_covered += counts.old_core_in_covered;
        local.helper_in_covered += counts.helper_in_covered;
        if local.first_old.is_none() { local.first_old = counts.first_old; }
        record.clear();
        self.span = record;
    }

    /// The active part ends early by `reason`: counted once, its prefix closed, the rest old.
    fn end_early(&mut self, port: &mut dyn C3Port, active: &mut Active, reason: Refusal, old: usize) {
        if !std::mem::replace(&mut active.ended, true) {
            self.close_early(reason, active.at_start, old.max(1) as u64);
        }
        self.close(port, active);
    }

    fn hold_refused(&mut self, active: &mut Active, reason: Refusal) {
        if active.ended { return; }
        let phase = if std::mem::replace(&mut active.first_outcome, true) {
            RefusalPhase::LaterHold
        } else {
            RefusalPhase::FirstHold
        };
        self.open_counts.refuse(phase, reason);
    }

    /// The recording left the active part's walk before its end: closes the prefix, drops the part.
    fn retire(&mut self, port: &mut dyn C3Port, reason: Refusal) {
        if let Some(mut active) = self.active.take() {
            if !active.first_outcome { self.open_counts.work[OpenWork::Retired as usize] += 1; }
            let old = active.end.saturating_sub(active.next);
            self.end_early(port, &mut active, reason, old);
        }
    }

    /// A draw of the active part's walk was skipped (a fault-skipped packet): the issued prefix is
    /// closed, since the part may end here.
    fn skip_close(&mut self, port: &mut dyn C3Port) {
        if let Some(mut active) = self.active.take() {
            if active.span_open {
                // (The span stays open: the part goes on after the skipped draw. Its writes so far are the CP's now.)
                self.spans[SPAN_HANDBACKS] += 1;
                self.spans[SPAN_HANDBACK_WRITES] += port.hand_back(false).writes;
            }
            self.close_prefix(port, &mut active);
            self.active = Some(active);
        }
    }

    /// One member of the active part. The order is the recheck (room, then the SH snapshot and the
    /// live location word), the claim, the SH writes, the issue; then a close when the part is done
    /// or this member ended it. `receipt` makes the member's settlement receipt after the claim.
    fn issue_member(&mut self, port: &mut dyn C3Port, ordinal: usize, at: u64, words: Option<DrawWords>, fetch: Option<span::Fetch<'_>>,
        consumed: &AtomicU8, target_hold: Option<(&SealTable, usize)>,
        receipt: &mut dyn FnMut(&Arc<c3::NativePartReceipt>) -> Option<c3::Receipt>,
    ) -> RuntimeRoute {
        let Some(mut active) = self.active.take() else { return RuntimeRoute::Old };
        let (tag, end) = (active.tag, active.end);
        let words = match words {
            Some(words) => words,
            // A member of the part that cannot be settled: the part ends here, by name.
            None if ordinal < end => {
                self.hold_refused(&mut active, Refusal::MemberUnsettled);
                self.end_early(port, &mut active, Refusal::MemberUnsettled, end.saturating_sub(ordinal));
                self.active = Some(active);
                return RuntimeRoute::Old;
            }
            // Past the part's end: the issue closes the part by name before it looks at the words.
            None => DrawWords([0; 5]),
        };
        let offset = ordinal.wrapping_sub(active.start);
        let sh = self.sh.get(offset).copied();
        let location = self.proof.as_deref().and_then(|proof| proof.draws.get(offset))
            .filter(|draw| draw.at == at && draw.ordinal == ordinal).map(|draw| draw.location);
        #[cfg(test)]
        let location = location.or_else(|| self.proof.is_none().then_some(0));
        let (handles, words_left) = (active.plan.handles(), active.plan.words_left(end.saturating_sub(ordinal)));
        let cell = std::cell::RefCell::new(&mut *port);
        let Active { prepared, plan, globals, writes, receipt: part_receipt, span_open, bound, .. } = &mut active;
        // The run this member is in (the plan's runs are the part's: the first one holds the first member).
        let run = self.runs.partition_point(|run| run.first <= ordinal).saturating_sub(1);
        // The arena words the plan's run opener pushed (only an opener is measured: a member of the bound run pushes none).
        let mut measured = None;
        let openers = &mut self.open_counts.work[OpenWork::Openers as usize];
        let span = &mut self.span;
        let span_parts = &mut self.spans[SPAN_PARTS];
        let route = prepared.issue(tag, ordinal, words, &mut self.price,
            |room| {
                let mut port = cell.borrow_mut();
                let live = part::Live { identity: port.identity(), handles, snap: defer::native_snapshot(), words_left };
                room.hold(&live, end, ordinal)?;
                if port.sh_globals() != *globals { return Err(Refusal::ShActionDiffers); }
                check_location(location, || port.fetched_location(at, fetch))?;
                if sh.is_none() { return Err(Refusal::ShActionUnknown); }
                // A state packet the span did not expect ran old: the part ends here, by name.
                if port.span_broken() { return Err(Refusal::SpanStateDiffers); }
                if let Some((seals, id)) = target_hold {
                    seals.target_hold(id, at, &**port, targets::WitnessSite::MemberHold);
                }
                self.room[ROOM_HELD] += 1;
                Ok(())
            },
            || claim_native(consumed),
            |_, draw, price| {
                let mut port = cell.borrow_mut();
                let sh = sh.expect("SH action checked by hold");
                if sh != [None; 2] { self.c3.sh_restores += 1; }
                // The part's first issued member: the old core now skips its state packets, and the SH actions go through the record.
                if !*span_open && span.staged() {
                    // A one-member part has an empty range: it opens, but nothing in it is covered.
                    if span.hi > span.lo { self.c3.covered_parts += 1; }
                    port.open_span(std::mem::take(span), at);
                    *span_open = true;
                    *span_parts += 1;
                }
                port.apply_sh(sh);
                let mut made = receipt(part_receipt);
                port.issue(*writes, &mut |cb| {
                    let before = if *bound != Some(run) {
                        *openers += 1;
                        defer::native_snapshot().map(|snap| snap.words_len)
                    } else {
                        None
                    };
                    plan.emit(cb, ordinal, draw, price);
                    *bound = Some(run);
                    if let (Some(before), Some(now)) = (before, defer::native_snapshot()) { measured = Some(now.words_len.saturating_sub(before)); }
                },
                    &mut |slot| if let Some(made) = made.take() { WitnessBatch::attach_c3(slot, made) });
            });
        drop(cell);
        if let Some(words) = measured { self.note_words(&mut active, words); }
        let outcome = match route {
            RuntimeRoute::Issued => Some(HoldOutcome::Issued),
            RuntimeRoute::ClaimLost => Some(HoldOutcome::ClaimLost),
            RuntimeRoute::GiveBack => Some(HoldOutcome::GiveBack),
            RuntimeRoute::Old => None,
        };
        if let Some(outcome) = outcome {
            let later = std::mem::replace(&mut active.first_outcome, true);
            self.open_counts.hold[usize::from(later)][outcome as usize] += 1;
        }
        match route {
            RuntimeRoute::Issued => {
                active.next = ordinal + 1;
                active.dirty = true;
                if active.next >= end {
                    self.close(port, &mut active);
                    return route;
                }
            }
            RuntimeRoute::Old => {
                if let Some(reason) = active.prepared.early_close() {
                    self.hold_refused(&mut active, reason);
                    self.end_early(port, &mut active, reason, end.saturating_sub(ordinal));
                }
            }
            // (D1: the span is open while the member is given back or lost: information, not a count against zero.)
            RuntimeRoute::GiveBack | RuntimeRoute::ClaimLost => if active.span_open { self.c3.given_back_in_covered += 1; },
        }
        self.active = Some(active);
        route
    }

    /// A run opener pushed `words` arena words through the plan: counted, with the part of them past the reserve.
    fn note_words(&mut self, active: &mut Active, words: usize) {
        active.spent += words;
        let over = active.spent.saturating_sub(active.words).min(words);
        self.room[ROOM_WORDS_EMITTED] += words as u64;
        self.room[ROOM_WORDS_OVER] += over as u64;
    }

    /// The decision for a part to be given back is forgotten, so the retaking recorder decides afresh.
    fn forget_decision(&mut self, tag: Tag) {
        if self.decision.is_some_and(|(held, ..)| held.slot == tag.slot && held.serial == tag.serial) { self.decision = None; }
    }

    /// The recording ends at `to`, which a split can move in: members whose DRAW is past it are a helper's. The part
    /// ends at the last member before it, and the span's range with it, so no state the helper runs is held here.
    fn rebound(&mut self, port: &mut dyn C3Port, hit: &DrawHit<'_>, to: u64) {
        if self.active.as_ref().is_none_or(|active| to >= active.to) { return; }
        let end = Part::bound(hit, to);
        let last = end.checked_sub(1).and_then(|last| hit.pool.view(hit.walk).member(last)).map(|member| member.draw);
        self.bound_to(port, to, hit.hint.member, end, last);
    }

    /// `rebound`'s decision: the part's `end` becomes `end` (members before it are the recorder's, the last at DRAW
    /// `last`) when that is shorter and still holds the member `ordinal` that is issuing.
    fn bound_to(&mut self, port: &mut dyn C3Port, to: u64, ordinal: usize, end: usize, last: Option<u64>) {
        let Some(active) = self.active.as_mut() else { return };
        active.to = to;
        if end <= ordinal || end >= active.end { return; }
        active.end = end;
        let span_open = active.span_open;
        let Some(last) = last else { return };
        if span_open { port.bound_span(last) } else { self.span.shrink(last) }
    }

    fn active_walk(&self, hint: DrawHint) -> bool {
        self.active.as_ref().is_some_and(|active| active.tag.slot == hint.slot && active.tag.serial == hint.serial)
    }

    /// The room decision of a part that reached it: refused by name (no part reserves before emit exists), with the counts that size
    /// it. `need` is P3's sizing of the part (`need_for`), or the reason it has none.
    fn room_decision(&mut self, members: usize, need: Result<Need, Refusal>) -> Refusal {
        let ready = defer::native_ready();
        let snap = if ready { defer::native_snapshot() } else { None };
        let reason = part::room_open(members, need.map(|need| need.words), snap, ready);
        self.note_room(Err(reason), members);
        self.note_need(need);
        reason
    }

    fn note_room(&mut self, decision: Result<(), Refusal>, members: usize) {
        let need = part::ops_need(members) as u64;
        let room = &mut self.room;
        room[ROOM_PARTS] += 1;
        room[ROOM_MEMBERS] += members as u64;
        room[match decision {
            Err(Refusal::Unheld) => ROOM_UNHELD,
            Err(Refusal::DeferRoomShort) => ROOM_SHORT,
            Err(Refusal::RoomUnknownP3) => ROOM_UNKNOWN,
            Ok(()) | Err(Refusal::EmitMissing) => ROOM_FITS,
            _ => ROOM_NEED_REFUSED,
        }] += 1;
        room[ROOM_OPS_SUM] += need;
        room[ROOM_OPS_MAX] = room[ROOM_OPS_MAX].max(need);
        room[ROOM_WORDS_MAX] = room[ROOM_WORDS_MAX].max(part::words_known(members) as u64);
    }

    /// A part whose need P3 knew: counted, with the largest of its words and SGPR dwords.
    fn note_need(&mut self, need: Result<Need, Refusal>) {
        let Ok(need) = need else { return };
        let room = &mut self.room;
        room[ROOM_NEED_KNOWN] += 1;
        room[ROOM_WORDS_NEED_MAX] = room[ROOM_WORDS_NEED_MAX].max(need.words as u64);
        room[ROOM_SGPR_MAX] = room[ROOM_SGPR_MAX].max(u64::from(need.sgpr_dwords));
    }

    /// A reservation was made for a part (P3 and P7 call this; no part reserves before them).
    #[allow(dead_code)]
    fn note_reserved(&mut self) { self.room[ROOM_RESERVED] += 1; }

    /// A member's claim passed its hold.
    #[allow(dead_code)]
    fn note_held(&mut self) { self.room[ROOM_HELD] += 1; }

    /// A part closed early by `reason` (`Prepared::early_close`), once, with the members left old.
    #[allow(dead_code)]
    fn close_early(&mut self, reason: Refusal, start: bool, members_old: u64) {
        let row = &mut self.closing[reason as usize];
        let at = 2 * usize::from(start);
        row[at] += 1;
        row[at + 1] += members_old;
    }

    pub(super) fn recording(&self) -> u64 { self.recording }

    fn note_existing(&mut self, hint: DrawHint) -> bool {
        let Some((tag, member, reason, start)) = self.decision else { return false; };
        if tag.slot != hint.slot || tag.serial != hint.serial { return false; }
        if hint.member > member {
            if let Some(reason) = reason {
                let row = &mut self.opening[reason as usize];
                row.members += 1;
                row.start_members += u64::from(start);
            }
            self.decision = Some((tag, hint.member, reason, start));
        }
        true
    }

    fn refuse(&mut self, part: &Part<'_>, reason: Refusal, start: bool) {
        let row = &mut self.opening[reason as usize];
        row.parts += 1;
        row.start_parts += u64::from(start);
        if row.first_rva == 0 { row.first_rva = part.walk.caller_rva; }
        row.members += 1;
        row.start_members += u64::from(start);
        self.decision = Some((part.tag, part.ordinals.start, Some(reason), start));
    }

    fn note_gate(&mut self, gate: &PartGate<'_, '_>) {
        let index = match gate {
            PartGate::Off => return,
            PartGate::Allowed(..) => GateRefusal::NAMES.len(),
            PartGate::Refused(reason) => *reason as usize,
        };
        self.gate[index] += 1;
    }

    pub(super) fn fold(&self, totals: &Totals) {
        totals.matched.fetch_add(self.c3.old_entries, Relaxed);
        for (total, count) in totals.resolved_members.iter().zip(self.resolved_members) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        for (total, count) in totals.gate.iter().zip(self.gate) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        let (local, total) = (&self.open_counts, &totals.open_counts);
        for (total, &count) in total.work.iter().chain(total.hold.iter().flatten()).chain(total.refused.iter().flatten())
            .zip(local.work.iter().chain(local.hold.iter().flatten()).chain(local.refused.iter().flatten()))
        {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        // A submit, discard or early exit can drop the recorder before its prepared part sees a draw.
        if self.active.as_ref().is_some_and(|active| !active.first_outcome) {
            total.work[OpenWork::Retired as usize].fetch_add(1, Relaxed);
        }
        for (total, count) in totals.rendering_refusals.iter().zip(self.rendering_refusals) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        totals.price.fold(&self.price);
        for (slot, (total, count)) in totals.room.iter().zip(self.room).enumerate() {
            if count == 0 { continue; }
            if slot < ROOM_SUMS { total.fetch_add(count, Relaxed); } else { total.fetch_max(count, Relaxed); }
        }
        for (total, row) in totals.closing.iter().zip(self.closing) {
            for (cell, count) in total.iter().zip(row) {
                if count != 0 { cell.fetch_add(count, Relaxed); }
            }
        }
        // (D1_KEYS: this thread's cells, drained; a fold runs on the recorder's own thread.)
        let (lookups, scopes) = counts::take_keys();
        for (total, count) in totals.keys.iter().zip(lookups.into_iter().chain([scopes])) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        for (total, count) in totals.span.iter().zip(self.spans) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        if self.first_unowned != 0 { let _ = totals.first_unowned.compare_exchange(0, self.first_unowned, Relaxed, Relaxed); }
        if self.first_word_fault != 0 {
            let _ = totals.first_word_fault.compare_exchange(0, self.first_word_fault, Relaxed, Relaxed);
        }
        if self.first_state_fault != 0 {
            let _ = totals.first_state_fault.compare_exchange(0, self.first_state_fault, Relaxed, Relaxed);
        }
        for (total, row) in totals.rows.iter().zip(self.opening) {
            if row.members == 0 { continue; }
            for (cell, count) in total[..4].iter().zip([row.parts, row.members, row.start_parts, row.start_members]) {
                cell.fetch_add(count, Relaxed);
            }
            let _ = total[4].compare_exchange(0, u64::from(row.first_rva), Relaxed, Relaxed);
        }
    }
}

pub(super) struct Totals {
    rows: [[AtomicU64; 5]; Refusal::C2_ALL.len()],
    gate: [AtomicU64; GateRefusal::NAMES.len() + 1],
    open_counts: OpenCounts<AtomicU64>,
    rendering_refusals: [AtomicU64; RENDERING_REFUSALS.len()],
    comparison_only: bool,
    room: [AtomicU64; ROOM_SLOTS],
    closing: [[AtomicU64; CLOSE_CELLS]; Refusal::C2_ALL.len()],
    span: [AtomicU64; SPAN_SLOTS],
    first_unowned: AtomicU64,
    first_state_fault: AtomicU64,
    first_word_fault: AtomicU64,
    /// D1_KEYS: the key lookups by group (`counts::key`), then the native scopes that issued.
    keys: [AtomicU64; KEY_CELLS],
    matched: AtomicU64,
    resolved_members: [AtomicU64; 2],
    price: C2Prices,
}

impl Totals {
    pub(super) const fn new() -> Self {
        Self { rows: [const { [const { AtomicU64::new(0) }; 5] }; Refusal::C2_ALL.len()],
            gate: [const { AtomicU64::new(0) }; GateRefusal::NAMES.len() + 1],
            open_counts: OpenCounts { work: [const { AtomicU64::new(0) }; OpenWork::Retired as usize + 1],
                hold: [const { [const { AtomicU64::new(0) }; HoldOutcome::GiveBack as usize + 1] }; 2],
                refused: [const { [const { AtomicU64::new(0) }; Refusal::C2_ALL.len()] }; RefusalPhase::NAMES.len()] },
            rendering_refusals: [const { AtomicU64::new(0) }; RENDERING_REFUSALS.len()],
            comparison_only: false, room: [const { AtomicU64::new(0) }; ROOM_SLOTS],
            closing: [const { [const { AtomicU64::new(0) }; CLOSE_CELLS] }; Refusal::C2_ALL.len()],
            span: [const { AtomicU64::new(0) }; SPAN_SLOTS], first_unowned: AtomicU64::new(0), first_state_fault: AtomicU64::new(0), first_word_fault: AtomicU64::new(0),
            keys: [const { AtomicU64::new(0) }; KEY_CELLS],
            matched: AtomicU64::new(0), resolved_members: [const { AtomicU64::new(0) }; 2], price: C2Prices::new() }
    }

    /// C3's hand-backs outside a part's close (a chunk end, an adopted chunk state): their writes and record counts.
    pub(super) fn stray(&self, stray: &span::Stray) {
        let counts = &stray.counts;
        for (slot, count) in [(SPAN_PACKETS, counts.packets_owned), (SPAN_WRITES, counts.writes_owned), (SPAN_SH, counts.sh_slots),
            (SPAN_HANDBACK_WRITES, stray.writes), (SPAN_DIFFERS, counts.differs_at_skip), (SPAN_LATE, stray.late), (SPAN_DROPPED, stray.dropped)]
        {
            if count != 0 { self.span[slot].fetch_add(count, Relaxed); }
        }
    }

    pub(super) fn c3_refusals(&self, out: &mut String, label: &str) -> u64 {
        let mut total = 0;
        for &reason in Refusal::C2_ALL {
            let [parts, members, start_parts, start_members, first_rva] =
                self.rows[reason as usize].each_ref().map(|cell| cell.load(Relaxed));
            total += parts;
            // Without the witness, keep the existing C3 rows for the off path.
            if parts == 0 && (reason == Refusal::CpuArgsUnproven || state_refusal_field(reason).is_some()
                || C2W_35_REFUSALS.contains(&reason) || C2W_B5_REFUSALS.contains(&reason) || (C2W_38_REFUSALS.contains(&reason)
                    && self.closing[reason as usize].iter().all(|cell| cell.load(Relaxed) == 0))) { continue; }
            let name = reason.name();
            let [closed_parts, closed_old, closed_start_parts, closed_start_old] =
                self.closing[reason as usize].each_ref().map(|cell| cell.load(Relaxed));
            let guard = matches!(reason, Refusal::Root | Refusal::DepthClip | Refusal::Viewport | Refusal::BiasClamp | Refusal::ShaderControl);
            for (start, parts, members, closed, old) in [
                (0, parts.saturating_sub(start_parts), members.saturating_sub(start_members), closed_parts, closed_old),
                (1, start_parts, start_members, closed_start_parts, closed_start_old),
            ] {
                let fault = u8::from(guard && start == 1 && parts != 0);
                let _ = writeln!(out, "NPASS C3_REFUSED label={label} phase=open reason={name} walks=0 parts={parts} members={members} at_recording_start={start} parts_at_recording_start={} first_rva={first_rva:#x} chunk_state_fault={fault}", parts * start);
                let _ = writeln!(out, "NPASS C3 label={label} part_closed_early={closed} reason={name} at_recording_start={start} parts={closed} members_old={old}");
            }
        }
        total
    }

    fn render_gate(&self, out: &mut String, label: &str, view: Option<u32>) {
        let counts = self.gate.each_ref().map(|count| count.load(Relaxed));
        let (allowed, refusals) = counts.split_last().unwrap();
        let blocked: u64 = refusals.iter().sum();
        let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
        let _ = writeln!(out, "NPASS C2W_GATE label={label} view={view} requested={} allowed={allowed} blocked={blocked}", allowed + blocked);
        for (reason, parts) in GateRefusal::NAMES.into_iter().zip(refusals) {
            let _ = writeln!(out, "NPASS C2W_GATE_REFUSE label={label} view={view} reason={reason} parts={parts}");
        }
    }

    /// The room decision census covers both the sizing-only path and actual reservations.
    fn render_room(&self, out: &mut String, label: &str, view: Option<u32>) {
        let [parts, members, unheld, short, unknown, ops_sum, reserved, held, words_reserved, words_emitted, words_over, witness_reads, witness_differs,
            need_known, _fits, _need_refused, ops_max, words_max, words_need_max, _sgpr_max] =
            self.room.each_ref().map(|cell| cell.load(Relaxed));
        let closed: u64 = self.closing.iter().map(|row| row[0].load(Relaxed) + row[2].load(Relaxed)).sum();
        let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
        // No part's need was known: P3 has no plan to ask, as before C2W.30.
        let words_need = if need_known == 0 { "unavailable:p3_plan".to_owned() } else { words_need_max.to_string() };
        let _ = writeln!(out, "NPASS C2W_ROOM label={label} view={view} parts={parts} members={members} unheld={unheld} room_short={short} room_unknown_p3={unknown} ops_need_max={ops_max} ops_need_sum={ops_sum} words_known_max={words_max} words_need={words_need} gap_allowance=0 reserved_parts={reserved} held_claims={held} closed_early={closed} words_reserved={words_reserved} words_emitted={words_emitted} words_over={words_over} witness_reads={witness_reads} witness_differs={witness_differs}");
    }

    /// Sealing cost and the room census for P3's need. A fit can reserve room when emit is available.
    fn render_need(&self, out: &mut String, label: &str, view: Option<u32>, hz: u64, [seal_walks, seal_ok, seal_ticks]: [u64; 3]) {
        let [need_known, fits, need_refused, words_need_max, sgpr_max] =
            [ROOM_NEED_KNOWN, ROOM_FITS, ROOM_NEED_REFUSED, ROOM_WORDS_NEED_MAX, ROOM_SGPR_MAX].map(|slot| self.room[slot].load(Relaxed));
        let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
        let seal_ns = u128::from(seal_ticks) * 1_000_000_000 / u128::from(hz);
        let seal_ns_per_walk = seal_ns.checked_div(u128::from(seal_walks)).unwrap_or(0);
        let _ = writeln!(out, "NPASS C2W_NEED label={label} view={view} seal_walks={seal_walks} seal_ok={seal_ok} seal_ns={seal_ns} need_known={need_known} fits={fits} need_refused={need_refused} words_need_max={words_need_max} sgpr_need_max={sgpr_max} seal_ns_per_walk={seal_ns_per_walk}");
    }

    /// The span census: parts whose state the old core skipped, and what it skipped and gave back.
    fn render_span(&self, out: &mut String, label: &str, view: Option<u32>) {
        let [parts, packets, writes, sh_slots, handbacks, handback_writes, differs, late, dropped] =
            self.span.each_ref().map(|cell| cell.load(Relaxed));
        let first = match self.first_unowned.load(Relaxed) {
            0 => "none".to_owned(),
            packed => {
                let kind = [Kind::Ctx, Kind::Sh, Kind::Uc, Kind::Op][(packed >> 32) as usize - 1];
                format!("{}:{:#x}", kind.name(), packed & 0xFFFF_FFFF)
            }
        };
        let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
        let _ = writeln!(out, "NPASS C2W_SPAN label={label} view={view} parts={parts} packets_owned={packets} writes_owned={writes} sh_slots={sh_slots} handbacks={handbacks} handback_writes={handback_writes} differs_at_skip={differs} late_handbacks={late} dropped={dropped} first_unowned={first}");
    }

    /// D1: what the old core ran inside covered spans. Zero parts is NOT RUN, never a pass.
    fn render_covered(&self, out: &mut String, label: &str, view: Option<u32>, flips: u64, covered: c3::Covered) {
        let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
        let owned = self.span[SPAN_PACKETS].load(Relaxed);
        let (op, at) = covered.first_old.map_or(("none".to_owned(), "none".to_owned()), |(op, at)| (format!("{op:#x}"), format!("{at:#x}")));
        let c3::Covered { parts, old_core, old_state, helper, given_back, .. } = covered;
        let _ = writeln!(out, "NPASS D1_COVERED label={label} view={view} flips={flips} covered_parts={parts} old_core_in_covered={old_core} old_state_in_covered={old_state} helper_in_covered={helper} given_back_in_covered={given_back} native_state_owned={owned} first_old_op={op} first_old_at={at}");
    }

    /// D1_KEYS: lookups keyed by a shader, pipeline, program shape or store id inside a native scope. No scope is NOT RUN.
    fn render_keys(&self, out: &mut String, label: &str, view: Option<u32>, flips: u64) {
        let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
        let cells = self.keys.each_ref().map(|cell| cell.load(Relaxed));
        let (lookups, scopes) = (&cells[..counts::key::GROUPS], cells[counts::key::GROUPS]);
        let mut groups = String::new();
        for (name, count) in counts::key::NAMES.iter().zip(lookups) { let _ = write!(groups, " {name}={count}"); }
        let _ = writeln!(out, "NPASS D1_KEYS label={label} view={view} flips={flips} native_scopes={scopes} key_lookups={}{groups}", lookups.iter().sum::<u64>());
    }

    fn render_c2(&self, out: &mut String, label: &str, price: &C2Summary, hz: u64, pair: f64) {
        let matched = self.matched.load(Relaxed);
        for &reason in Refusal::C2_ALL {
            let [parts, members, start_parts, start_members, first_rva] =
                self.rows[reason as usize].each_ref().map(|cell| cell.load(Relaxed));
            let name = reason.name();
            let _ = write!(out, "NPASS C2_REFUSE label={label} phase=open reason={name} parts={parts} members={members} start_parts={start_parts} start_members={start_members} first_rva={first_rva:#x}");
            if let Some(field) = state_refusal_field(reason) { let _ = write!(out, " field={field}"); }
            out.push('\n');
        }
        let fault = self.first_state_fault.load(Relaxed);
        if fault != 0 {
            let reason = Refusal::C2_ALL[(fault >> 40) as usize].name();
            let index = fault as u32;
            let field = match fault >> 32 & 0xff {
                1 => format!("ctx:{index:#x}"),
                2 => format!("uc:{index:#x}"),
                3 => format!("sh:{index:#x}"),
                _ => "wireframe".into(),
            };
            let _ = writeln!(out, "NPASS C2W_STATE_REFUSE label={label} reason={reason} field={field}");
        }
        let fault = self.first_word_fault.load(Relaxed);
        if fault != 0 {
            let reason = Refusal::C2_ALL[((fault >> 40) & 0xffff) as usize].name();
            let phase = match fault >> 56 { 1 => "word_open", 2 => "state", 4 => "target", _ => "claimed_span" };
            let space = match (fault >> 32) & 0xff { 1 => "ctx", 2 => "uc", 3 => "sh", _ => "wireframe" };
            let _ = writeln!(out, "NPASS C2W_WITNESS_REFUSE label={label} phase={phase} reason={reason} space={space} register={:#x}", fault as u32);
        }
        for reason in [Refusal::PacketConsumedUnchecked, Refusal::SpanStateDiffers] {
            let [parts, old, start, start_old] = self.closing[reason as usize].each_ref().map(|cell| cell.load(Relaxed));
            let _ = writeln!(out, "NPASS C2W_PACKET_REFUSE label={label} phase=consume reason={} parts={} members_old={}", reason.name(), parts + start, old + start_old);
        }
        for reason in super::super::rres_w::REASONS {
            let name = reason.name();
            if name.starts_with("resolver_") && !Refusal::C2_ALL.iter().any(|reason| reason.name() == name) {
                let _ = writeln!(out, "NPASS C2_REFUSE label={label} phase=open reason={name} parts=0 members=0 start_parts=0 start_members=0 first_rva=0x0");
            }
        }
        let work = price.work;
        let wait = price.sync_wait_us(hz, pair);
        let _ = writeln!(out, "NPASS C2 label={label} arm=2 matched={matched} prepared_parts={} split_draws={} sync_waited_parts={} sync_wait_us={wait:.3}", work.prepared, work.emitted, work.sync_waited);
    }
}

impl c3::Score {
    pub(in crate::gpu::native_pass) fn with_comparison_only(mut self, enabled: bool) -> Self {
        self.opening.comparison_only = enabled;
        self
    }
}

pub(super) fn render(out: &mut String, label: &str, view: Option<u32>, flips: u64, pair: f64,
    score: Option<&c3::Score>,
) {
    let Some(score) = score else {
        render_open(out, label, view, None);
        return;
    };
    let totals = &score.opening;
    let price = C2Summary::collect(Some(&totals.price), pair);
    let hz = crate::gpu::flightrec::frequency_hz();
    totals.render_c2(out, label, &price, hz, pair);
    let (old_draw_in_owned, replay_after_emit) = score.redraw_counts();
    report_price_and_smoke(out, label, flips, hz, pair, &price, old_draw_in_owned, replay_after_emit);
    use super::super::direct::{counts::default_line, record::LINE_WIDTH_DEFAULT};
    let _ = writeln!(out, "{}", default_line(LINE_WIDTH_DEFAULT));
    render_inputs(out, label, view, totals.matched.load(Relaxed), totals.resolved_members.each_ref().map(|count| count.load(Relaxed)));
    totals.render_room(out, label, view);
    totals.render_need(out, label, view, hz, [SEAL_WALKS.load(Relaxed), SEAL_OK.load(Relaxed), SEAL_TICKS.load(Relaxed)]);
    totals.render_span(out, label, view);
    totals.render_covered(out, label, view, flips, score.covered());
    totals.render_keys(out, label, view, flips);
    // A native route is armed unless the window forces the old core (U). The row only re-renders the C2 sums above.
    if score.mode != c3::Mode::ForcedOld { render_native_cost(out, label, view, flips, hz, pair, &price); }
    totals.render_gate(out, label, view);
    render_open(out, label, view, Some(totals));
    super::whole::render_rows(out, label, view);
    let rendering = totals.rendering_refusals.each_ref().map(|count| count.load(Relaxed));
    if rendering.iter().any(|&count| count != 0) {
        let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
        for (detail, parts) in RENDERING_REFUSALS.iter().zip(rendering) {
            let _ = writeln!(out, "NPASS C2W_RENDER_REFUSE label={label} view={view} reason=rendering_claim_unavailable detail={detail} parts={parts}");
        }
    }
    if let Some(seals) = score.seals.get() { seals.2.render(out, label, view); }
}

fn render_open(out: &mut String, label: &str, view: Option<u32>, totals: Option<&Totals>) {
    let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
    let counts = totals.map(|total| &total.open_counts);
    let load = |count: &AtomicU64| count.load(Relaxed);
    let [attempts, words_ok, prepared, prepare_give_back, openers, retired_before_attempt] =
        counts.map_or([0; OpenWork::Retired as usize + 1], |counts| counts.work.each_ref().map(load));
    let refused = RefusalPhase::NAMES.map(|_| [0u64; Refusal::C2_ALL.len()]);
    let refused = counts.map_or(refused, |counts| counts.refused.each_ref().map(|row| row.each_ref().map(load)));
    let [_, words_refused, prepare_refused, first_hold_refused, later_hold_refused] =
        refused.each_ref().map(|row| row.iter().sum::<u64>());
    let [[first_issue, first_claim_lost, first_give_back], [later_issue, later_claim_lost, later_give_back]] =
        counts.map_or([[0; HoldOutcome::GiveBack as usize + 1]; 2], |counts| counts.hold.each_ref().map(|row| row.each_ref().map(load)));
    let [reserves, passed_holds] = [ROOM_RESERVED, ROOM_HELD].map(|slot| totals.map_or(0, |total| load(&total.room[slot])));
    let issued = first_issue + later_issue;
    let _ = writeln!(out, "NPASS C2W_OPEN label={label} view={view} attempts={attempts} words_ok={words_ok} words_refused={words_refused} prepared={prepared} prepare_refused={prepare_refused} prepare_give_back={prepare_give_back}");
    // Placement and cancellable receipt holds enter with C2W.41. Submitted members live in C3 members_native.
    let _ = writeln!(out, "NPASS C2W_HOLD label={label} view={view} prepared={prepared} first_issue={first_issue} first_hold_refused={first_hold_refused} first_placement_refused=0 first_receipt_refused=0 first_claim_lost={first_claim_lost} first_give_back={first_give_back} retired_before_attempt={retired_before_attempt} later_issue={later_issue} later_hold_refused={later_hold_refused} later_placement_refused=0 later_receipt_refused=0 later_claim_lost={later_claim_lost} later_give_back={later_give_back} reserves={reserves} passed_holds={passed_holds} openers={openers} issued_members={issued}");
    for (phase, row) in RefusalPhase::NAMES.into_iter().zip(refused) {
        for (&reason, parts) in Refusal::C2_ALL.iter().zip(row) {
            let reason = reason.name();
            let _ = writeln!(out, "NPASS C2W_OPEN_REFUSE label={label} view={view} phase={phase} reason={reason} parts={parts}");
        }
    }
}

/// NATIVE_COST: the native path's own timing, re-rendered from the window's C2 price sums. Phase fields are window
/// totals in us net of timer pairs; per-member and per-flip fields divide them. A zero divisor prints 0.
fn render_native_cost(out: &mut String, label: &str, view: Option<u32>, flips: u64, hz: u64, pair: f64, price: &C2Summary) {
    let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
    let (net, overhead, largest) = price.cost_ticks();
    let us = |ticks: f64| if hz == 0 { 0.0 } else { ticks * 1e6 / hz as f64 };
    let div = |value: f64, by: u64| if by == 0 { 0.0 } else { value / by as f64 };
    let work = price.work;
    let members = work.emitted;
    let total = us(net.iter().sum());
    let [preflight, sync, bindings, resolve, state, issue, close] = net.map(us);
    let wait = price.sync_wait_us(hz, pair);
    let largest = largest.map_or_else(|| "unavailable".to_owned(), |ticks| format!("{:.3}", div(us(ticks), flips)));
    let _ = writeln!(out, "NPASS NATIVE_COST label={label} view={view} flips={flips} owned_parts={} owned_members={members} c2_us_per_member={:.3} c2_us_per_flip={:.3} preflight_us={preflight:.3} sync_us={sync:.3} bindings_us={bindings:.3} resolve_us={resolve:.3} state_us={state:.3} issue_us={issue:.3} close_us={close:.3} sync_waited_parts={} sync_wait_us={wait:.3} sync_wait_us_per_member={:.3} largest_thread_us={largest} timer_pair_overhead_us={:.3}",
        work.owned, div(total, members), div(total, flips), work.sync_waited, div(wait, members), us(overhead));
}

fn report_price_and_smoke(out: &mut String, label: &str, flips: u64, hz: u64, pair: f64, price: &C2Summary,
    old_draw_in_owned: u64, replay_after_emit: u64,
) {
    price.render_price(out, label, flips, hz, pair);
    let work = price.work;
    let family = if work.emitted > work.other { "ad8bc0:0" } else if work.other > 0 { "other" } else { "0" };
    let _ = writeln!(out, "NPASS C2_SMOKE label={label} flips={flips} split_draws={} owned_parts={} given_up={} emitted={} old_draw_in_owned={old_draw_in_owned} replay_after_emit={replay_after_emit} family={family} other={}", work.emitted, work.owned, work.given_up, work.emitted, work.other);
}

fn render_inputs(out: &mut String, label: &str, view: Option<u32>, matched: u64, [prepared, pixel]: [u64; 2]) {
    let view = view.map_or_else(|| "unavailable".to_owned(), |view| view.to_string());
    let prepared = prepared.min(matched);
    let pixel = pixel.min(prepared);
    for (rows, reason) in [
        (&[28, 30, 31, 32, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52][..], "program_interface"),
        (&[29], "program_interface"),
        (&[66], "line_width_interval_unverified"),
        (&[77, 78, 80], "viewport_or_clip_unavailable"),
        (&[87], "live_bias_clamp_uncompared"),
        (&[90, 93, 94, 95, 96], "rendering_claim_unavailable"),
    ] {
        for &row in rows {
            let (resolved, equal, non_use) = match row {
                28 => (pixel, pixel, prepared - pixel),
                30..=32 => (prepared, 0, 0),
                _ => (0, 0, 0),
            };
            let needed = matched.saturating_sub(non_use);
            let required = if matches!(row, 31..=32 | 39..=52) { "unavailable".to_owned() } else { needed.to_string() };
            let missing = needed.saturating_sub(resolved);
            let _ = writeln!(out, "NPASS C2_INPUT label={label} view={view} row={row} matched={matched} required={required} resolved={resolved} equal={equal} different=0 non_use={non_use} missing={reason}:{missing}");
        }
    }
}

/// The fourth argument of `issue_native`: whether the draw is a worker recording's first command and
/// the recorder's port. A bare flag has no port, so no part opens (the old-route fixtures use it).
pub(in crate::gpu) trait Recorder<'a> {
    fn parts(self) -> (bool, Option<&'a mut dyn C3Port>, Option<span::Fetch<'a>>);
}

impl<'a> Recorder<'a> for bool {
    fn parts(self) -> (bool, Option<&'a mut dyn C3Port>, Option<span::Fetch<'a>>) { (self, None, None) }
}

impl<'a> Recorder<'a> for (bool, &'a mut dyn C3Port) {
    fn parts(self) -> (bool, Option<&'a mut dyn C3Port>, Option<span::Fetch<'a>>) { (self.0, Some(self.1), None) }
}

impl<'a> Recorder<'a> for (bool, &'a mut dyn C3Port, span::Fetch<'a>) {
    fn parts(self) -> (bool, Option<&'a mut dyn C3Port>, Option<span::Fetch<'a>>) { (self.0, Some(self.1), Some(self.2)) }
}

pub(in crate::gpu) fn issue_native<'a>(at: u64, to: u64, worker: bool, command: impl Recorder<'a>) -> RuntimeRoute {
    // D1_KEYS: a lookup made while a native part decides or issues is counted; one that issues is a native scope.
    let _scope = KeyScope::enter();
    let route = decide_native(at, to, worker, command);
    if route == RuntimeRoute::Issued { counts::note_native_scope(); }
    route
}

/// C2_WORDS_CMP, old side: whether the draw hook records (armed by `words_cmp`). One Relaxed load.
#[inline]
pub(in crate::gpu) fn words_cmp_on() -> bool { counts::WORDS_CMP_ARMED.load(Relaxed) }

/// C2_WORDS_CMP, old side: the draw hook's record of the member's two stages, keyed by the draw scope's `draw_hint`. It runs
/// under the packet compare timer (outside B7), allocates nothing and prints nothing: the tables are `counts::words_cmp`.
/// `gpu_words`: the stage is in `sw_hits`.
pub(in crate::gpu) fn words_cmp_record(vs: &crate::gpu::shaders::Prepared, ps: Option<&crate::gpu::shaders::Prepared>, gpu_words: [bool; 2]) {
    let _timer = PacketTimer::start(Phase::PacketCompare, epoch());
    let Some(key) = draw_key() else {
        counts::words_cmp::note_no_hint();
        return;
    };
    let vs = words_view(vs, gpu_words[0]);
    let ps = ps.map(|ps| words_view(ps, gpu_words[1]));
    counts::words_cmp::record(key, [Some(&vs), ps.as_ref()]);
}

/// A stage's block layout as the translation sets it (`rdna::translate::load_offsets`, `code_base_offset`) over its SGPR data.
fn words_view(stage: &crate::gpu::shaders::Prepared, gpu_words: bool) -> counts::words_cmp::View<'_> {
    let plan = &stage.tr.plan;
    let mut load_dwords = [0u32; counts::words_cmp::LOADS];
    for (slot, load) in load_dwords.iter_mut().zip(&plan.loads) { *slot = load.dwords; }
    counts::words_cmp::View {
        user_count: stage.user.words().len(), load_dwords, loads: plan.loads.len(),
        code_base: rdna::translate::code_base_offset(plan) as usize, data: &stage.sgpr_data, gpu_words,
    }
}

// Explicit legacy reads skip decide_native. Use the existing part census boundary
// and fold just the gate outcome, leaving the established legacy route intact.
pub(super) fn note_legacy_gate(at: u64, hint: DrawHint) {
    CURRENT.with_borrow_mut(|current| {
        if current.parts.borrow().same_walk(hint) { return; }
        let Some(origin) = &current.origin else { return; };
        if origin.batch.c3.is_none() || !crate::gpu::tune::c2w_emit() { return; }
        let Some(hit) = hinted_draw(origin, at, current.epoch, hint) else { return; };
        let reason = old_gate(hit.sealed.route).unwrap_or(GateRefusal::Legacy);
        current.c2w.get_or_insert_with(|| Box::new(Local::new())).note_gate(&PartGate::Refused(reason));
    });
}

fn gate_route(early: Option<GateRefusal>, worker: bool, comparison_only: bool, sealed: bool) -> Result<(), GateRefusal> {
    if let Some(reason) = early { return Err(reason); }
    if !worker { return Err(GateRefusal::MainCp); }
    if comparison_only { return Err(GateRefusal::ComparisonOnly); }
    if !sealed { return Err(GateRefusal::SealUnavailable); }
    Ok(())
}

fn seal_gate(store: &NativeStore, record: &SealRecord, walk: &Walk) -> Result<(), GateRefusal> {
    if record.need.status.is_err()
        || !record.packets.as_ref().is_some_and(|packets| packets.generation == generation(walk))
    {
        return Err(GateRefusal::SealUnavailable);
    }
    if !record.need.segments.iter().flatten().all(|segment| store.p7_compatible_handle(segment.pair.handle)) {
        return Err(GateRefusal::P3a19Missing);
    }
    Ok(())
}

fn decide_native<'a>(at: u64, to: u64, worker: bool, command: impl Recorder<'a>) -> RuntimeRoute {
    let (first_command, mut port, fetch) = command.parts();
    let Some(hint) = LOWER.with(|lower| lower.get().and_then(|draw| draw.draw_hint)) else { return RuntimeRoute::Old; };
    CURRENT.with_borrow_mut(|current| {
        if current.epoch != hint.epoch { return RuntimeRoute::Old; }
        let start = crate::gpu::flightrec::now();
        if let Some(local) = current.c2w.as_mut() && local.note_existing(hint) {
            local.c3.old_entries += 1;
            local.c3.time(2, start);
            return RuntimeRoute::Old;
        }
        let Some(origin) = &current.origin else { return RuntimeRoute::Old; };
        let Some(hit) = hinted_draw(origin, at, current.epoch, hint) else { return RuntimeRoute::Old; };
        let local = current.c2w.get_or_insert_with(|| Box::new(Local::new()));
        if local.active.is_some() && let Some(port) = port.as_deref_mut() {
            // A member of the open native part, or the recording has moved on and the prefix closes.
            if local.active_walk(hint) { return local.issue_step(port, origin, &hit, hint, at, start, to, fetch); }
            local.retire(port, Refusal::PartMoved);
        }
        let Some(part) = Part::from_hit(&hit, local.recording, to) else {
            local.price.note(C2Phase::Preflight, crate::gpu::flightrec::now().saturating_sub(start));
            return RuntimeRoute::Old;
        };
        let score = origin.batch.c3.as_deref();
        let mut record = None;
        let request = score.filter(|_| crate::gpu::tune::c2w_emit()).map(|score| {
            let sealed = hit.sealed.acceptance == c3::Acceptance::Candidate && hit.member.settled.and(hit.member.record).is_ok();
            gate_route(old_gate(hit.sealed.route), worker, score.opening.comparison_only, sealed)
        });
        let gate = part_gate(&part, request, || {
            let store = crate::gpu::vk::try_ctx().and_then(|ctx| ctx.direct.as_ref())
                .and_then(|device| device.store.as_ref());
            store_gate(store, |store| {
                let sealed = record.insert(sealed_need(score, hit.hint.slot, hit.sealed.acceptance));
                seal_gate(store, sealed, hit.walk)
            })
        });
        local.note_gate(&gate);
        if hit.sealed.acceptance == c3::Acceptance::Legacy {
            local.decision = Some((part.tag, part.ordinals.start, None, worker && first_command));
            local.c3.old_entries += 1;
            local.price.note(C2Phase::Preflight, local.c3.time(1, start));
            return RuntimeRoute::Old;
        }
        // P3 supplies the word need, P7 the claim, SH actions and rendering.
        // Until both, a readable worker part stays old by name.
        let reason = if !worker { Refusal::MainCp }
            else if part.member(part.ordinals.start).is_none() { Refusal::MemberUnsettled }
            else if let Some(port) = port.as_deref_mut() {
                let mode = origin.batch.c3.as_ref().map_or(c3::Mode::Native, |score| score.mode);
                let family = Family { rva: hit.walk.caller_rva, kind: 0, mask: 1, single_mask: true, draw_index: hit.walk.draw_index };
                let member = |ordinal: usize| {
                    let (member, run, words) = part.member(ordinal).ok_or(Refusal::MemberUnsettled)?;
                    Ok(ShMember { record: words.0, rec_addr: sealed(member.base)?, index: sealed(run.index)?, inst_loc: sealed(run.instance)? })
                };
                // P3's sizing first: a refused need refuses by name, and only a known one asks for a plan. A part with no
                // plan reads no run record: nothing is copied before there is a plan to open.
                let record = record.unwrap_or_else(|| sealed_need(score, hit.hint.slot, hit.sealed.acceptance));
                let need = need_for(&record.need);
                if request == Some(Ok(())) && let Some(reason) = part.named_seal_refusal(&record.need) {
                    local.open_counts.refuse(RefusalPhase::PreOpen, reason);
                    local.refuse(&part, reason, worker && first_command);
                    local.c3.old_entries += 1;
                    local.price.note(C2Phase::Preflight, local.c3.time(1, start));
                    return RuntimeRoute::Old;
                }
                if let (PartGate::Allowed(..), Ok(need)) = (&gate, need) {
                    if let Some(seals) = score.and_then(|score| score.seals.get()) {
                        seals.target_hold(hit.hint.slot, at, &*port, targets::WitnessSite::PartHold);
                    }
                    let reason = local.prove_candidate(&part, port, &record, need, fetch, mode);
                    local.refuse(&part, reason, worker && first_command);
                    local.c3.old_entries += 1;
                    local.price.note(C2Phase::Preflight, local.c3.time(1, start));
                    return RuntimeRoute::Old;
                }
                let plan = need.ok().and_then(|need| plan_for(&gate, &record.need, need, P7_EMIT));
                if plan.is_some() {
                    part.seal_runs(&mut local.runs);
                    // The recorder has no completed setter window for this part yet.
                    part.build_states(&mut local.states, &record, None);
                }
                let facts = |ordinal: usize| seal_facts(&part, &record.need, ordinal, &Source::LIVE);
                let proof_window = plan.is_some() || origin.batch.c3.as_ref().is_some_and(|score| score.seals.get().is_some());
                let mut stage = |port: &mut dyn C3Port, span: &mut SpanRecord, sh: &[ShAction], tally: &mut [u64; 2], fault: &mut u64| {
                    let proof = proof_window.then_some(SpanProof { packets: record.packets.as_ref(), fetch, need: &record.need });
                    span_stage(&part, port, span, sh, proof, tally, fault)
                };
                match local.open_native(port, part.tag, family, part.ordinals.clone(), member, Some(&mut stage), plan,
                    SealView { need, facts: &facts, colours: &|| part.mrt_preflight(&record.need) }, || part_writes(hit.walk, mode), worker && first_command)
                {
                    Open::Opened => {
                        local.decision = None;
                        return local.issue_step(port, origin, &hit, hint, at, start, to, fetch);
                    }
                    Open::GiveBack => {
                        local.forget_decision(part.tag);
                        local.price.note(C2Phase::Preflight, local.c3.time(1, start));
                        return RuntimeRoute::GiveBack;
                    }
                    Open::Refused(reason) => reason,
                }
            } else {
                let record = record.unwrap_or_else(|| sealed_need(score, hit.hint.slot, hit.sealed.acceptance));
                local.room_decision(part.ordinals.len(), need_for(&record.need))
            };
        local.refuse(&part, reason, worker && first_command);
        local.c3.old_entries += 1;
        local.price.note(C2Phase::Preflight, local.c3.time(1, start));
        RuntimeRoute::Old
    })
}

struct SpanProof<'a> {
    packets: Option<&'a Arc<span::PacketSeal>>,
    fetch: Option<span::Fetch<'a>>,
    need: &'a SealNeed,
}

/// Read actions from the seal and compare the current words as witnesses.
fn span_stage(
    part: &Part<'_>, port: &mut dyn C3Port, record: &mut SpanRecord, sh: &[ShAction],
    proof: Option<SpanProof<'_>>, tally: &mut [u64; 2], fault: &mut u64,
) -> Result<(), Stop> {
    span_stage_ordered(part, port, record, sh, proof, tally, fault, false)
}

#[allow(clippy::too_many_arguments)]
fn span_stage_ordered(
    part: &Part<'_>, port: &mut dyn C3Port, record: &mut SpanRecord, sh: &[ShAction],
    proof: Option<SpanProof<'_>>, tally: &mut [u64; 2], fault: &mut u64, program_words: bool,
) -> Result<(), Stop> {
    use crate::gpu::native_pass::{GATE, PACKET_WALKS};
    let watched = GATE.load(Relaxed) & PACKET_WALKS != 0;
    let first = part.ordinals.start;
    let member = |index: usize| match part.member(first + index) {
        // Run.index supplies base, count and width. It does not seal a VGT_INDEX_TYPE word.
        Some((member, run, _)) => StageMember { draw: member.draw, base: member.base.ok(), index: run.index.ok(), index_word: None },
        None => StageMember { draw: 0, base: None, index: None, index_word: None },
    };
    let memory = Memory::current().with_legacy(part.walk.legacy_reads);
    let Some(SpanProof { packets, fetch, need }) = proof else {
        // The old sizing census still reports its original diagnostic rows.
        return span::stage(record, watched, part.ordinals.len(), &member, sh, &mut |space, index| port.live_reg(space, index),
            &mut |start, end, visit| read_span_words(&memory, start, end, visit));
    };
    let stop = |reason| Stop { reason, what: None };
    if !watched { return Err(stop(Refusal::SpanUnwatched)); }
    let proof = packets.filter(|proof| proof.generation == generation(part.walk)).ok_or_else(|| stop(Refusal::SpanStateUnread))?;
    let (at, last) = (member(0).draw, member(part.ordinals.len() - 1).draw);
    let (ordinal, words) = proof.range(at, last).ok_or_else(|| stop(Refusal::SpanStateUnread))?;
    compare_span_words(&memory, at, words).map_err(stop)?;
    proof.compare(ordinal, at, fetch.ok_or_else(|| stop(Refusal::PacketConsumedUnchecked))?).map_err(stop)?;
    for index in part.ordinals.clone().filter(|_| !program_words) {
        let (member, run, _) = part.member(index).ok_or_else(|| stop(Refusal::SpanStateUnread))?;
        let words = proof.draw_payload(member.draw).ok_or_else(|| stop(Refusal::SpanStateUnread))?;
        if words[2] != 0 || words[3] != 0 { return Err(stop(Refusal::DrawInitiatorUnsupported)); }
        let slot = words[1] >> 16;
        if slot != 0 && Some(slot) != run.instance.ok() {
            let run_id = part.view.run_ordinal(member) as u32;
            let sealed = seal_facts(part, need, index, &Source::LIVE).map_err(stop)?.uses_base_word;
            let selected = facts_with(need, run_id, Some(slot), &Source::LIVE).map_err(stop)?.uses_base_word;
            if sealed != Some(false) || selected != Some(false) { return Err(stop(Refusal::InstanceSlotReadDiffers)); }
        }
    }
    span::stage_ordered(record, watched, part.ordinals.len(), &member, sh, &mut |space, index, expected| {
        let key = Register(space, index);
        let reason = match compare_word(expected, || port.checked_state_word(at, key), tally) {
            WordComparison::Equal => return Ok(()),
            WordComparison::Absent => Refusal::WitnessAbsent,
            WordComparison::Different(_) => Refusal::SpanTargetChanged,
        };
        if *fault == 0 { *fault = witness_fault(3, key, reason); }
        Err(reason)
    }, Arc::clone(proof), program_words)
}

fn check_location(expected: Option<u32>, fetch: impl FnOnce() -> Option<u32>) -> Result<(), Refusal> {
    let expected = expected.ok_or(Refusal::DrawLocationUnread)?;
    let observed = fetch().ok_or(Refusal::DrawLocationUnread)?;
    if observed != expected { return Err(Refusal::DrawLocationDiffers); }
    Ok(())
}

fn compare_span_words(memory: &Memory<'_>, start: u64, words: &[u32]) -> Result<(), Refusal> {
    let end = start.checked_add(4 * words.len() as u64).ok_or(Refusal::SpanStateUnread)?;
    let mut expected = words.iter();
    let mut different = false;
    let read = read_span_words(memory, start, end, &mut |_, word| {
        different = expected.next() != Some(&word);
        !different
    });
    if different { Err(Refusal::SpanStateDiffers) }
    else if !read || expected.next().is_some() { Err(Refusal::SpanStateUnread) }
    else { Ok(()) }
}

/// The span's words `[start, end)` in order, in 4 KiB copies, until `visit` answers false (the refusal is set:
/// no more is copied). No hash: staging never read it. False: the bounds are not whole words or a copy failed.
fn read_span_words(memory: &Memory, start: u64, end: u64, visit: &mut dyn FnMut(u64, u32) -> bool) -> bool {
    if start >= end || (start | end) & 3 != 0 { return false; }
    let mut bytes = [0; 4096];
    let mut at = start;
    while at < end {
        let n = (end - at).min(bytes.len() as u64) as usize;
        if memory.copy(at, &mut bytes[..n]).is_err() { return false; }
        for (i, word) in bytes[..n].chunks_exact(4).enumerate() {
            if !visit(at + i as u64 * 4, u32::from_le_bytes([word[0], word[1], word[2], word[3]])) { return true; }
        }
        at += n as u64;
    }
    true
}

/// A sealed value the SH decision needs: unread, the part's SH action is not decided.
fn sealed<T>(value: Read<T>) -> Result<T, Refusal> { value.map_err(|_| Refusal::ShActionUnknown) }

/// Depth and stencil writes from the sealed preset. Mode F declares both writes off.
fn part_writes(walk: &Walk, mode: c3::Mode) -> Result<[bool; 2], Refusal> {
    if mode == c3::Mode::DepthWritesOff { return Ok([false; 2]); }
    let preset = walk.values.preset.map_err(|_| Refusal::PresetUnavailable)?;
    let writes = PresetWrites::from_preset(&preset).ok_or(Refusal::PresetUnavailable)?;
    Ok([writes.z_write, writes.s_write])
}

impl Local {
    /// A member of the active part, from the sealed walk: its settled words, its consumed byte and
    /// its receipt. A member that issues marks the draw's scope consumed and recorded.
    fn issue_step(&mut self, port: &mut dyn C3Port, origin: &Origin, hit: &DrawHit<'_>, hint: DrawHint, at: u64, start: u64, to: u64, fetch: Option<span::Fetch<'_>>) -> RuntimeRoute {
        self.rebound(port, hit, to);
        let owner = &origin.batch;
        let recorded = Cell::new(false);
        let words = self.active.as_ref().and_then(|active| {
            self.proof.as_deref()?.draws.get(hint.member.checked_sub(active.start)?)
                .filter(|draw| draw.ordinal == hint.member && draw.at == at).map(|draw| draw.words)
        });
        #[cfg(test)]
        let words = words.or_else(|| self.proof.is_none().then(|| hit.member.settled.and(hit.member.record).ok().map(DrawWords)).flatten());
        let target_hold = owner.c3.as_deref().and_then(|score| score.seals.get()).map(|seals| (seals, hint.slot));
        let route = self.issue_member(port, hint.member, at, words, fetch, &hit.member.consumed, target_hold, &mut |part| {
            let made = c3::Receipt::new(owner, hint, c3::Execution::Native(Arc::clone(part)));
            recorded.set(made.is_some());
            made
        });
        match route {
            RuntimeRoute::Issued => LOWER.with(|lower| {
                // The draw is consumed here, so its scope counts no lost member; the receipt, when one was made.
                if let Some(draw) = lower.get() {
                    lower.set(Some(Lower { compared: true, c3_recorded: draw.c3_recorded || recorded.get(), ..draw }));
                }
            }),
            RuntimeRoute::Old => self.c3.old_entries += 1,
            RuntimeRoute::GiveBack => self.forget_decision(Tag { slot: hint.slot, serial: hint.serial, recording: self.recording }),
            RuntimeRoute::ClaimLost => {}
        }
        self.c3.time(2, start);
        route
    }
}

pub(in crate::gpu) fn span_fault(port: &mut dyn C3Port, reason: Refusal) -> bool {
    CURRENT.with_borrow_mut(|current| {
        let Some(local) = current.c2w.as_mut() else { return false; };
        let Some(mut active) = local.active.take() else { return false; };
        let left = active.end.saturating_sub(active.next);
        local.hold_refused(&mut active, reason);
        local.end_early(port, &mut active, reason, left);
        local.decision = Some((active.tag, active.next, None, active.at_start));
        true
    })
}

pub(in crate::gpu) fn given_up() {
    CURRENT.with_borrow_mut(|current| {
        if let Some(local) = current.c2w.as_mut() { local.price.given_up(); }
    });
}

pub(in crate::gpu) fn old_attempt_stopped() {
    CURRENT.with_borrow_mut(|current| {
        if let Some(local) = &mut current.c2w { local.c3.stops += 1; }
    });
}

pub(in crate::gpu) fn skipped(port: &mut dyn C3Port) {
    let _scope = KeyScope::enter();
    CURRENT.with_borrow_mut(|current| {
        let local = current.c2w.get_or_insert_with(|| Box::new(Local::new()));
        local.c3.skipped += 1;
        local.skip_close(port);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;
    use crate::gpu::native_pass::direct::{
        part::{self, ClearState, Identity, Preflight},
        record::{Family, SHADOW_WALK},
        store::kinds::{BUFFER_STORE, StoreKinds},
    };

    const TAG: Tag = Tag { slot: 7, serial: 4, recording: 3 };
    /// P3's need for a part with no sealed record (every part in game until the seal saves one).
    const NO_NEED: Result<Need, Refusal> = Err(Refusal::RoomUnknownP3);
    /// The command buffer is the one `CBS[0]` claims: the reserve holds the identity to the list it reserved in.
    const ID: Identity = Identity { batch: 1, command_buffer: 0x61, rendering: 3, target: 4 };
    const CLEAR: ClearState = ClearState { substitutes_draw: false, pending: false };
    const FAMILY: Family = Family { rva: SHADOW_WALK, kind: 0, mask: 1, single_mask: true, draw_index: 0 };

    fn row<'a>(report: &'a str, prefix: &str) -> &'a str {
        let mut rows = report.lines().filter(|line| line.starts_with(prefix));
        let first = rows.next().expect("missing report row");
        assert!(rows.next().is_none(), "duplicate {prefix}");
        first
    }

    #[test]
    fn c2_price_and_smoke_count_a_prepared_part_that_issues() {
        let _whole = crate::mem::test_state::whole();
        fn clock() -> u64 {
            thread_local! { static TICKS: Cell<u64> = const { Cell::new(0) }; }
            TICKS.with(|ticks| { let start = ticks.get(); ticks.set(start + 10); start })
        }
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut local = Local::new();
        local.price = C2Price::with_clock(true, clock);
        let refused = part::preflight::<()>(TAG, FAMILY, 0..1, ID,
            ClearState { pending: true, ..CLEAR }, &mut local.price, |_| panic!("pending clear"));
        assert!(matches!(refused, Preflight::Refused(Refusal::ClearPending)));
        let Preflight::Prepared(mut ready) =
            part::preflight(TAG, FAMILY, 0..2, ID, CLEAR, &mut local.price, |price| {
                price.sync(|| ((), true));
                price.phase(C2Phase::Resolve, |_| ());
                Ok((ID, Some(())))
            })
        else { panic!("expected prepared part") };
        for member in 0..2 {
            assert_eq!(ready.issue(TAG, member, DrawWords([1, 1, 0, 0, 0]), &mut local.price, |_| Ok(()), || true,
                |_, _, price| {
                    if member == 0 {
                        price.phase(C2Phase::Bindings, |price| price.phase(C2Phase::State, |_| ()));
                    }
                }), RuntimeRoute::Issued);
            local.price.given_up();
        }
        local.price.phase(C2Phase::Close, |_| drop(ready));
        score.fold(&local);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert!(row(&out, "NPASS C2 label=N ").contains("prepared_parts=1 split_draws=2 sync_waited_parts=1"));
        let price = row(&out, "NPASS C2_PRICE label=N ");
        assert!(price.contains("draws=2 hits=9"));
        for field in ["preflight_hits=2", "sync_hits=1", "bindings_hits=1", "resolve_hits=1",
            "state_hits=1", "issue_hits=2", "close_hits=1", "threads=1", "timer_pair_ticks=1.000"]
        {
            assert!(price.split_whitespace().any(|word| word == field), "{price}");
        }
        let smoke = row(&out, "NPASS C2_SMOKE label=N ");
        assert!(smoke.contains("flips=32 split_draws=2 owned_parts=1 given_up=2 emitted=2"));
        assert!(smoke.ends_with("family=ad8bc0:0 other=0"));

        let summary = C2Summary::collect(Some(&score.opening.price), 1.0);
        out.clear();
        report_price_and_smoke(&mut out, "N", 32, 1_000_000_000, 1.0, &summary, 0, 0);
        let price = row(&out, "NPASS C2_PRICE label=N ");
        for field in ["preflight_ns=38.000", "sync_ns=9.000", "bindings_ns=19.000",
            "resolve_ns=9.000", "state_ns=9.000", "issue_ns=28.000", "close_ns=9.000",
            "timer_overhead_ns=9.000", "sync_wait_us=0.009", "largest_thread_us=0.004", "us_per_flip=0.004"]
        {
            assert!(price.split_whitespace().any(|word| word == field), "{price}");
        }
    }

    /// Two prepared parts of two members each, on a clock that moves 10 ticks per read, folded into one Local.
    fn two_part_local() -> Local {
        fn clock() -> u64 {
            thread_local! { static TICKS: Cell<u64> = const { Cell::new(0) }; }
            TICKS.with(|ticks| { let start = ticks.get(); ticks.set(start + 10); start })
        }
        let mut local = Local::new();
        local.price = C2Price::with_clock(true, clock);
        for _ in 0..2 {
            let refused = part::preflight::<()>(TAG, FAMILY, 0..1, ID,
                ClearState { pending: true, ..CLEAR }, &mut local.price, |_| panic!("pending clear"));
            assert!(matches!(refused, Preflight::Refused(Refusal::ClearPending)));
            let Preflight::Prepared(mut ready) =
                part::preflight(TAG, FAMILY, 0..2, ID, CLEAR, &mut local.price, |price| {
                    price.sync(|| ((), true));
                    price.phase(C2Phase::Resolve, |_| ());
                    Ok((ID, Some(())))
                })
            else { panic!("expected prepared part") };
            for member in 0..2 {
                assert_eq!(ready.issue(TAG, member, DrawWords([1, 1, 0, 0, 0]), &mut local.price, |_| Ok(()), || true,
                    |_, _, price| {
                        if member == 0 {
                            price.phase(C2Phase::Bindings, |price| price.phase(C2Phase::State, |_| ()));
                        }
                    }), RuntimeRoute::Issued);
                local.price.given_up();
            }
            local.price.phase(C2Phase::Close, |_| drop(ready));
        }
        local
    }

    #[test]
    fn native_cost_row_divides_the_window_sums_by_members_and_flips() {
        let _whole = crate::mem::test_state::whole();
        let score = c3::Score::new(1, c3::Mode::Native);
        score.fold(&two_part_local());
        let mut out = String::new();
        // One tick is one us at 1 MHz. Two parts of the one-part fixture above: net 76 + 18 + 38 + 18 + 18 + 56 + 18 = 242
        // ticks, 18 timer pairs of 1 tick, 2 waited syncs, 4 members, 8 flips.
        // `render` reads the real clock rate, so the exact values go through the row function at 1 MHz.
        render(&mut out, "N", Some(6), 8, 1.0, Some(&score));
        assert_eq!(out.lines().filter(|line| line.starts_with("NPASS NATIVE_COST label=N view=6 flips=8 owned_parts=2 owned_members=4 ")).count(), 1);
        let summary = C2Summary::collect(Some(&score.opening.price), 1.0);
        let mut direct = String::new();
        render_native_cost(&mut direct, "N", Some(6), 8, 1_000_000, 1.0, &summary);
        assert_eq!(direct.trim_end(),
            "NPASS NATIVE_COST label=N view=6 flips=8 owned_parts=2 owned_members=4 c2_us_per_member=60.500 c2_us_per_flip=30.250 preflight_us=76.000 sync_us=18.000 bindings_us=38.000 resolve_us=18.000 state_us=18.000 issue_us=56.000 close_us=18.000 sync_waited_parts=2 sync_wait_us=18.000 sync_wait_us_per_member=4.500 largest_thread_us=30.250 timer_pair_overhead_us=18.000");
        // The row re-renders the C2_PRICE sums: same total and same waiting time.
        let mut price_out = String::new();
        report_price_and_smoke(&mut price_out, "N", 8, 1_000_000, 1.0, &summary, 0, 0);
        assert!(row(&price_out, "NPASS C2_PRICE label=N ").contains("sync_waited_parts=2 sync_wait_us=18.000"));
        // No members: zeros, owned_parts=0, no division error.
        let empty = c3::Score::new(1, c3::Mode::Native);
        let mut zero = String::new();
        render(&mut zero, "N", Some(6), 0, 1.0, Some(&empty));
        assert_eq!(row(&zero, "NPASS NATIVE_COST "),
            "NPASS NATIVE_COST label=N view=6 flips=0 owned_parts=0 owned_members=0 c2_us_per_member=0.000 c2_us_per_flip=0.000 preflight_us=0.000 sync_us=0.000 bindings_us=0.000 resolve_us=0.000 state_us=0.000 issue_us=0.000 close_us=0.000 sync_waited_parts=0 sync_wait_us=0.000 sync_wait_us_per_member=0.000 largest_thread_us=0.000 timer_pair_overhead_us=0.000");
    }

    #[test]
    fn native_cost_row_is_absent_when_no_native_route_is_armed() {
        let _quiet = super::whole::quiet();
        let render_as = |mode| {
            let score = c3::Score::new(1, mode);
            score.fold(&two_part_local());
            let mut out = String::new();
            render(&mut out, "N", Some(6), 8, 1.0, Some(&score));
            out
        };
        let (native, forced_old) = (render_as(c3::Mode::Native), render_as(c3::Mode::ForcedOld));
        assert!(!forced_old.contains("NATIVE_COST"));
        assert_eq!(native.lines().filter(|line| line.starts_with("NPASS NATIVE_COST ")).count(), 1);
        let others: Vec<_> = native.lines().filter(|line| !line.starts_with("NPASS NATIVE_COST ")).collect();
        assert_eq!(others, forced_old.lines().collect::<Vec<_>>());
        let mut none = String::new();
        render(&mut none, "A", Some(6), 8, 1.0, None);
        assert!(!none.contains("NATIVE_COST"));
    }

    #[test]
    fn c2_off_prints_zero_outcomes_and_never_calls_the_clock() {
        let _whole = crate::mem::test_state::whole();
        let mut price = C2Price::with_clock(false, || panic!("off clock read"));
        let Preflight::Prepared(mut ready) =
            part::preflight(TAG, FAMILY, 0..1, ID, CLEAR, &mut price, |price| {
                price.sync(|| ((), true));
                Ok((ID, Some(())))
            })
        else { panic!("expected prepared part") };
        assert_eq!(ready.issue(TAG, 0, DrawWords([1, 1, 0, 0, 0]), &mut price, |_| Ok(()), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        price.given_up();
        price.phase(C2Phase::Close, |_| drop(ready));
        let mut out = String::new();
        render(&mut out, "A", Some(6), 0, 5.0, None);
        let reasons = RefusalPhase::NAMES.into_iter().flat_map(|phase| {
            Refusal::C2_ALL.iter().map(move |reason| {
                format!("NPASS C2W_OPEN_REFUSE label=A view=6 phase={phase} reason={} parts=0", reason.name())
            })
        });
        assert!(row(&out, "NPASS C2W_OPEN ").ends_with("attempts=0 words_ok=0 words_refused=0 prepared=0 prepare_refused=0 prepare_give_back=0"));
        assert!(row(&out, "NPASS C2W_HOLD ").split_whitespace().skip(4).all(|field| field.ends_with("=0")));
        assert!(out.lines().skip(2).eq(reasons));
        out.clear();
        let prices = C2Prices::new();
        prices.fold(&price);
        let summary = C2Summary::collect(Some(&prices), 5.0);
        report_price_and_smoke(&mut out, "A", 0, 1, 5.0, &summary, 0, 0);
        for (kind, line) in [("C2_PRICE", row(&out, "NPASS C2_PRICE label=A ")),
            ("C2_SMOKE", row(&out, "NPASS C2_SMOKE label=A "))]
        {
            for word in line.split_whitespace().skip(3) {
                let (_, value) = word.split_once('=').unwrap_or_else(|| panic!("{kind}: {word}"));
                assert_eq!(value.parse::<f64>().unwrap(), 0.0, "{kind}: {word}");
            }
        }
    }

    #[test]
    fn room_decisions_and_early_closes_print_by_name() {
        let _whole = crate::mem::test_state::whole();
        use ash::vk::{self, Handle};
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut local = Local::new();
        for (reason, members) in [(Refusal::Unheld, 3), (Refusal::DeferRoomShort, 5), (Refusal::RoomUnknownP3, 7)] {
            local.note_room(Err(reason), members);
        }
        // Outside a game nothing is installed, so a real decision is refused as unheld.
        assert_eq!(local.room_decision(4, NO_NEED), Refusal::Unheld);
        local.note_reserved();
        local.note_held();
        // A part that issues member 0, then finds its batch changed before member 1's claim.
        defer::claim(CBS.map(vk::CommandBuffer::from_raw));
        let room = part::Room::reserve(ID, 5, 3, 32).unwrap();
        let Preflight::Prepared(mut ready) =
            part::preflight(TAG, FAMILY, 0..3, ID, CLEAR, &mut local.price, |_| Ok((ID, Some(room))))
        else { panic!("expected prepared part") };
        let live = |batch| part::Live { identity: Identity { batch, ..ID }, handles: 5, snap: defer::native_snapshot(), words_left: 8 };
        assert_eq!(ready.issue(TAG, 0, DrawWords([1, 1, 0, 0, 0]), &mut local.price, |r| r.hold(&live(1), 3, 0), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(ready.issue(TAG, 1, DrawWords([1, 1, 0, 0, 0]), &mut local.price, |r| r.hold(&live(2), 3, 1),
            || panic!("claimed"), |_, _, _| panic!("emitted")), RuntimeRoute::Old);
        let reason = ready.early_close().unwrap();
        assert_eq!(reason, Refusal::RoomBatchChanged);
        local.close_early(reason, true, 2);
        let _ = defer::release();
        score.fold(&local);
        let mut out = String::new();
        score.opening.c3_refusals(&mut out, "N");
        let closed: Vec<_> = out.lines().filter(|line| line.starts_with("NPASS C3 label=N ") && !line.contains("part_closed_early=0 ")).collect();
        assert_eq!(closed, ["NPASS C3 label=N part_closed_early=1 reason=room_batch_changed at_recording_start=1 parts=1 members_old=2"]);
        assert!(out.contains("NPASS C3 label=N part_closed_early=0 reason=room_batch_changed at_recording_start=0 parts=0 members_old=0"));
        assert_eq!(out.lines().filter(|line| line.starts_with("NPASS C3 label=N ")).count(), 2 * Refusal::ALL.len());
        out.clear();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        let words = part::words_known(7);
        assert_eq!(row(&out, "NPASS C2W_ROOM "), format!("NPASS C2W_ROOM label=N view=6 parts=4 members=19 unheld=2 room_short=1 room_unknown_p3=1 ops_need_max=121 ops_need_sum={} words_known_max={words} words_need=unavailable:p3_plan gap_allowance=0 reserved_parts=1 held_claims=1 closed_early=1 words_reserved=0 words_emitted=0 words_over=0 witness_reads=0 witness_differs=0",
            part::ops_need(3) + part::ops_need(5) + part::ops_need(7) + part::ops_need(4)));
        // Seven room reasons and three P7 reasons joined the 81 rows, then three depth decision reasons, six span reasons four state reasons (C2W.27) and two need reasons (C2W.29: `emit_missing`, `sgpr_room_short`): one row for each reason, and the resolver names.
        assert_eq!(out.lines().filter(|line| line.starts_with("NPASS C2_REFUSE ")).count(), 107 + c2w_34_refusals().len() + C2W_35_REFUSALS.len() + C2W_38_REFUSALS.len() + C2W_B5_REFUSALS.len());
        for name in ["defer_room_short", "room_unknown_p3", "room_batch_changed", "room_cb_changed",
            "room_rendering_changed", "room_handles_changed", "room_grew", "sh_action_unknown", "sh_action_differs", "part_extended",
            "no_ds_effect", "ds_writes_differ", "stencil_export_words", "span_unwatched", "span_state_unread",
            "span_state_unowned", "span_state_differs", "span_target_changed", "span_pairs_unproven", "emit_missing", "sgpr_room_short", "cpu_args_unproven"]
        {
            assert!(out.contains(&format!("NPASS C2_REFUSE label=N phase=open reason={name} parts=0")), "{name}");
        }
        assert!(row(&out, "NPASS C2_REFUSE label=N phase=open reason=defer_capacity ").contains("parts=0 members=0"));
    }

    /// A port that records every call, answers from fields the test sets, and issues nothing real.
    struct Rec {
        log: Vec<&'static str>,
        globals: ShGlobals,
        location: u32,
        identity: Identity,
        claim: Result<part::Claimed, Stopped>,
        issued: Vec<[bool; 2]>,
        applied: Vec<[Option<(u32, u32)>; 2]>,
        /// The records `open_span` took, with the address of the member that opened each.
        spans: Vec<(SpanRecord, u64)>,
        broken: bool,
        /// What `hand_back` gives for an ending span, and the writes of a call that keeps it open.
        back: Option<SpanRecord>,
        hand_backs: Vec<bool>,
        /// The span was already closed (a late or dropped close): `hand_back` has nothing to give.
        closed: bool,
        /// The ends `bound_span` was given.
        bounds: Vec<u64>,
        /// The live root pair registers (`ROOT_REGS`) as the CP holds them, and every register `live_reg` was asked for.
        live: [u32; 2],
        reg_reads: std::cell::RefCell<Vec<u32>>,
        /// Additional live registers for a plan's own witness.
        state_words: Vec<(u64, part::StateWord, u32)>,
        table: Vec<(crate::gpu::cp::Space, u32, u32)>,
    }

    /// The registers of the root pair the fixture's plan witnesses, and what the live register holds for any other.
    const ROOT_REGS: [u32; 2] = [0x90, 0x91];
    const POISON: u32 = 0xDEAD_BEEF;
    const ROOT_WORDS: [u32; 2] = [0x4200, 0x77];

    impl Rec {
        fn new() -> Self {
            Self { log: Vec::new(), globals: ShGlobals::default(), location: 0, identity: ID,
                claim: Ok(part::Claimed { identity: ID, begun: true }), issued: Vec::new(), applied: Vec::new(),
                spans: Vec::new(), broken: false, back: None, hand_backs: Vec::new(), closed: false, bounds: Vec::new(),
                live: ROOT_WORDS, reg_reads: Default::default(), table: Vec::new(), state_words: Vec::new() }
        }

        fn record_reg(&self, space: crate::gpu::cp::Space, index: u32) -> u32 {
            self.reg_reads.borrow_mut().push(index);
            if let Some(&(_, _, word)) = self.table.iter().find(|&&(s, i, _)| s == space && i == index) { return word; }
            ROOT_REGS.iter().position(|&reg| reg == index).map_or(POISON, |i| self.live[i])
        }

        fn count(&self, call: &str) -> usize { self.log.iter().filter(|&&entry| entry == call).count() }
    }

    impl C3Port for Rec {
        fn sh_globals(&mut self) -> ShGlobals { self.log.push("sh_globals"); self.globals }
        fn fetched_location(&mut self, _: u64, _: Option<span::Fetch<'_>>) -> Option<u32> { self.log.push("live_location"); Some(self.location) }
        fn claim_rendering(&mut self, _: &NativeUses<'_>, _: [bool; 2]) -> Result<part::Claimed, Stopped> {
            self.log.push("claim_rendering");
            self.claim
        }
        fn identity(&mut self) -> Identity { self.log.push("identity"); self.identity }
        fn apply_sh(&mut self, writes: [Option<(u32, u32)>; 2]) { self.log.push("apply_sh"); self.applied.push(writes); }
        fn issue(&mut self, writes: [bool; 2], record: &mut dyn FnMut(ash::vk::CommandBuffer),
            attach: &mut dyn FnMut(&mut Option<WitnessBatch>),
        ) {
            self.log.push("issue");
            self.issued.push(writes);
            record(ash::vk::CommandBuffer::null());
            attach(&mut None);
        }
        fn close_graphics(&mut self) { self.log.push("close"); }
        fn open_span(&mut self, record: SpanRecord, at: u64) { self.log.push("open_span"); self.spans.push((record, at)); }
        fn live_reg(&mut self, space: crate::gpu::cp::Space, index: u32) -> u32 { self.record_reg(space, index) }
        fn checked_state_word(&self, at: u64, key: part::StateWord) -> Option<u32> {
            if at == 0 && let Register(space, index) = key { return Some(self.record_reg(space, index)); }
            self.state_words.iter().find(|&&(boundary, word, _)| (boundary, word) == (at, key))
                .map(|&(_, _, value)| value)
        }
        fn span_broken(&mut self) -> bool { self.broken }
        fn bound_span(&mut self, hi: u64) { self.log.push("bound_span"); self.bounds.push(hi); }
        fn hand_back(&mut self, end: bool) -> part::HandBack {
            self.log.push("hand_back");
            self.hand_backs.push(end);
            if self.closed { return part::HandBack::default(); }
            part::HandBack { writes: 2, packets: 1, record: if end { self.back.take() } else { None } }
        }
    }

    /// A port that must never be called.
    struct Never;

    impl C3Port for Never {
        fn sh_globals(&mut self) -> ShGlobals { panic!("sh_globals") }
        fn fetched_location(&mut self, _: u64, _: Option<span::Fetch<'_>>) -> Option<u32> { panic!("fetched_location") }
        fn claim_rendering(&mut self, _: &NativeUses<'_>, _: [bool; 2]) -> Result<part::Claimed, Stopped> { panic!("claim_rendering") }
        fn identity(&mut self) -> Identity { panic!("identity") }
        fn apply_sh(&mut self, _: [Option<(u32, u32)>; 2]) { panic!("apply_sh") }
        fn issue(&mut self, _: [bool; 2], _: &mut dyn FnMut(ash::vk::CommandBuffer),
            _: &mut dyn FnMut(&mut Option<WitnessBatch>)) { panic!("issue") }
        fn close_graphics(&mut self) { panic!("close_graphics") }
        fn open_span(&mut self, _: SpanRecord, _: u64) { panic!("open_span") }
        fn live_reg(&mut self, _: crate::gpu::cp::Space, _: u32) -> u32 { panic!("live_reg") }
        fn span_broken(&mut self) -> bool { panic!("span_broken") }
        fn bound_span(&mut self, _: u64) { panic!("bound_span") }
        fn hand_back(&mut self, _: bool) -> part::HandBack { panic!("hand_back") }
    }

    type Shared<T> = std::rc::Rc<std::cell::RefCell<T>>;

    /// A plan with no program. It opens over the sealed runs as the real one must (the root words by the guard
    /// rule, each checked against the live register through the witness only) and, when `pushes` is not 0, pushes
    /// that many arena words into the claimed list at each run opener, as `PartEmitter` does.
    struct Fake {
        writes: bool,
        emitted: Shared<Vec<Draw>>,
        words: usize,
        pushes: usize,
        /// The words `open` built from the sealed values, and the first member of each run it saw.
        built: Shared<Vec<u32>>,
        firsts: Vec<usize>,
        members: usize,
        bound: Option<usize>,
        /// Arena words pushed in all, and the closes it saw.
        pushed: std::rc::Rc<Cell<usize>>,
        closes: std::rc::Rc<Cell<usize>>,
    }

    impl Fake {
        fn new(writes: bool, emitted: Shared<Vec<Draw>>) -> Self {
            Self { writes, emitted, words: 96, pushes: 0, built: Default::default(), firsts: Vec::new(), members: 0, bound: None,
                pushed: Default::default(), closes: Default::default() }
        }
    }

    impl Plan for Fake {
        fn words(&self) -> usize { self.words }
        fn facts(&self, _: usize) -> Result<ProgramFacts, Refusal> { Ok(ProgramFacts::UNKNOWN) }
        fn writes_resource(&self) -> bool { self.writes }
        fn uses(&self) -> NativeUses<'_> { NativeUses::default() }
        fn handles(&self) -> u64 { 9 }
        /// With pushes: the words of the openers still to come (the next member's too when it is one).
        fn words_left(&self, left: usize) -> usize {
            if self.pushes == 0 { return 8 * left; }
            let at = self.firsts.first().map_or(0, |first| first + self.members).saturating_sub(left);
            let run = self.firsts.partition_point(|&first| first <= at).saturating_sub(1);
            let later = self.firsts.iter().filter(|&&first| first > at).count();
            self.pushes * (later + usize::from(self.bound != Some(run)))
        }
        fn open(&mut self, runs: &[SealedRun], sh: &[ShAction], _starts: &[u32],
            witness: &mut dyn FnMut(crate::gpu::cp::Space, u32, u32) -> bool) -> Result<(), Refusal> {
            self.firsts = runs.iter().map(|run| run.first).collect();
            self.members = sh.len();
            for run in runs {
                if let Some(words) = run.root_words()? {
                    for (reg, word) in ROOT_REGS.into_iter().zip(words) {
                        if !witness(crate::gpu::cp::Space::Sh, reg, word) { return Err(Refusal::Root); }
                        self.built.borrow_mut().push(word);
                    }
                }
            }
            Ok(())
        }
        fn emit(&mut self, _: ash::vk::CommandBuffer, ordinal: usize, draw: Draw, _: &mut C2Price) {
            self.emitted.borrow_mut().push(draw);
            let run = self.firsts.partition_point(|&first| first <= ordinal).saturating_sub(1);
            if self.bound.replace(run) != Some(run) && self.pushes != 0 {
                // A label of `8 * pushes - 1` bytes and its NUL fill exactly `pushes` arena words.
                assert!(defer::label_begin(ash::vk::CommandBuffer::from_raw(CBS[0]), &"x".repeat(8 * self.pushes - 1)));
                self.pushed.set(self.pushed.get() + self.pushes);
            }
        }
        fn closed(&mut self) { self.bound = None; self.closes.set(self.closes.get() + 1); }
    }

    /// A consumed root fixture for the run starting at `first`.
    fn sealed(first: usize) -> SealedRun {
        let root = Root { address: 0x4200, words: ROOT_WORDS, guards: [Guard::Consumed, Guard::NotConsumed],
            selection: Ok(1 << 1), destinations: [Some(1), Some(2)] };
        SealedRun::new(first, &Run { root: Ok(root), ..Default::default() })
    }

    const CBS: [u64; 2] = [0x61, 0x62];
    const DRAW: DrawWords = DrawWords([10, 4, 8, 3, 0x91]);

    /// A recorder holding the command lists, with a part of `members` ordinals open, `sh` their actions.
    fn open(members: usize, port: &mut Rec, writes: bool) -> (Local, std::rc::Rc<std::cell::RefCell<Vec<Draw>>>) {
        defer::claim(CBS.map(ash::vk::CommandBuffer::from_raw));
        let emitted = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut local = Local::new();
        local.sh = vec![[None, Some((0x91, 3))]; members];
        // Two runs when the part has two members or more: the second starts at its last member.
        local.runs = [0, members.saturating_sub(1)].into_iter().take(members.min(2)).map(sealed).collect();
        let plan = Box::new(Fake::new(writes, emitted.clone()));
        let globals = port.globals;
        let opened = local.claim_part(port, TAG, FAMILY, 0..members, plan, globals, [true, false], true, || Ok(()));
        if writes { assert!(matches!(opened, Open::Refused(Refusal::StageWrites))); } else { assert!(matches!(opened, Open::Opened)); }
        (local, emitted)
    }

    fn step(local: &mut Local, port: &mut Rec, ordinal: usize, consumed: &AtomicU8) -> RuntimeRoute {
        local.issue_member(port, ordinal, 0x1000, Some(DRAW), None, consumed, None, &mut |_| None)
    }

    #[test]
    fn c3_p7_claim_byte_at_issue() {
        let mut port = Rec::new();
        let (mut local, emitted) = open(3, &mut port, false);
        assert_eq!(port.count("claim_rendering"), 1);
        let consumed = [AtomicU8::new(0), AtomicU8::new(0x01)];
        port.log.clear();
        assert_eq!(step(&mut local, &mut port, 0, &consumed[0]), RuntimeRoute::Issued);
        // The recheck, the claim (the byte), the SH writes, the issue.
        assert_eq!(port.log, ["identity", "sh_globals", "live_location", "apply_sh", "issue"]);
        assert_eq!(consumed[0].load(Relaxed), 0x11);
        assert_eq!(port.applied, [[None, Some((0x91, 3))]]);
        assert_eq!(port.issued, [[true, false]]);
        assert_eq!(*emitted.borrow(), [Draw::Expanded(10, 4, 8, 3, 0x91)]);
        // The same member again: lost, nothing emitted. A legacy compare now counts a double claim.
        assert_eq!(step(&mut local, &mut port, 0, &consumed[0]), RuntimeRoute::ClaimLost);
        assert!(!claim_legacy(&consumed[0]));
        assert_eq!(consumed[0].load(Relaxed), 0x11);
        // A member a legacy comparison already claimed: the recheck passes, the claim fails, no emission.
        let before = port.log.len();
        assert_eq!(step(&mut local, &mut port, 1, &consumed[1]), RuntimeRoute::ClaimLost);
        assert!(!port.log[before..].contains(&"apply_sh") && !port.log[before..].contains(&"issue"));
        assert_eq!(consumed[1].load(Relaxed), 0x01);
        assert_eq!(emitted.borrow().len(), 1);
        // The scope marks follow from the issue: a native byte never carries the legacy comparison flags.
        assert_eq!(0x11 & (MEMBER_READABLE | MEMBER_VERIFIED | MEMBER_ALL_EQUAL), 0);
        let _ = defer::release();
    }

    #[test]
    fn c2w_37_first_hold_refusal_closes_before_any_issue() {
        let mut port = Rec::new();
        let (mut local, emitted) = open(2, &mut port, false);
        port.location = 1;
        let consumed = AtomicU8::new(0);
        assert_eq!(step(&mut local, &mut port, 0, &consumed), RuntimeRoute::Old);
        assert_eq!(consumed.load(Relaxed), 0);
        assert!(emitted.borrow().is_empty());
        assert_eq!(port.count("close"), 0);
        let _ = defer::release();
        assert_eq!(local.closing[Refusal::DrawLocationDiffers as usize], [0, 0, 1, 2]);

        let score = c3::Score::new(1, c3::Mode::Native);
        score.fold(&local);
        let mut out = String::new();
        render_open(&mut out, "N", Some(6), Some(&score.opening));
        assert!(row(&out, "NPASS C2W_OPEN ").ends_with("attempts=1 words_ok=1 words_refused=0 prepared=1 prepare_refused=0 prepare_give_back=0"));
        assert!(row(&out, "NPASS C2W_HOLD ").contains("first_issue=0 first_hold_refused=1 "));
        assert!(row(&out, "NPASS C2W_HOLD ").ends_with("reserves=1 passed_holds=0 openers=0 issued_members=0"));
        assert_eq!(row(&out, "NPASS C2W_OPEN_REFUSE label=N view=6 phase=first_hold reason=draw_location_differs "),
            "NPASS C2W_OPEN_REFUSE label=N view=6 phase=first_hold reason=draw_location_differs parts=1");
    }

    #[test]
    fn c2w_37_recorder_fold_separates_open_prepare_and_first_outcomes() {
        let score = c3::Score::new(1, c3::Mode::Native);
        let (opened, _, local, _) = try_open(vec![sealed(0)], [POISON, ROOT_WORDS[1]]);
        assert!(matches!(opened, Open::Refused(Refusal::Root)));
        score.fold(&local);

        for (claim, refused) in [(Stopped::Refused(Refusal::TargetSampled), true), (Stopped::GiveBack, false)] {
            let mut port = Rec::new();
            port.claim = Err(claim);
            let mut local = Local::new();
            let globals = port.globals;
            let opened = local.claim_part(&mut port, TAG, FAMILY, 0..1, Box::new(Fake::new(false, Default::default())),
                globals, [true, false], false, || Ok(()));
            assert_eq!(matches!(opened, Open::Refused(Refusal::TargetSampled)), refused);
            score.fold(&local);
        }

        // One untouched prepared part is folded as retired, and another retires while its port is live.
        for retire in [false, true] {
            let mut port = Rec::new();
            let (mut local, _) = open(1, &mut port, false);
            if retire { local.retire(&mut port, Refusal::PartMoved); }
            assert_eq!(port.count("close"), 0);
            score.fold(&local);
            let _ = defer::release();
        }

        // Losing the first claim leaves a first outcome. A subsequent issue is counted separately.
        let mut port = Rec::new();
        let (mut local, _) = open(2, &mut port, false);
        assert_eq!(step(&mut local, &mut port, 0, &AtomicU8::new(1)), RuntimeRoute::ClaimLost);
        assert_eq!(step(&mut local, &mut port, 1, &AtomicU8::new(0)), RuntimeRoute::Issued);
        assert_eq!(step(&mut local, &mut port, 0, &AtomicU8::new(0)), RuntimeRoute::Old);
        score.fold(&local);
        let _ = defer::release();

        let mut out = String::new();
        render_open(&mut out, "N", Some(6), Some(&score.opening));
        assert!(row(&out, "NPASS C2W_OPEN ").ends_with("attempts=6 words_ok=5 words_refused=1 prepared=3 prepare_refused=1 prepare_give_back=1"));
        let hold = row(&out, "NPASS C2W_HOLD ");
        assert!(hold.contains("first_claim_lost=1 first_give_back=0 retired_before_attempt=2 later_issue=1 "), "{hold}");
        assert!(hold.ends_with("reserves=3 passed_holds=2 openers=1 issued_members=1"), "{hold}");
        for (phase, reason) in [("words", "root_guard_disagrees"), ("prepare", "target_sampled")] {
            let prefix = format!("NPASS C2W_OPEN_REFUSE label=N view=6 phase={phase} reason={reason} ");
            assert_eq!(row(&out, &prefix), format!("{prefix}parts=1"));
        }
    }

    #[test]
    fn c3_p7_stage_writes_before_claim() {
        let mut port = Rec::new();
        let (local, _) = open(2, &mut port, true);
        assert!(local.active.is_none());
        assert_eq!(port.log, Vec::<&str>::new(), "a writing part claims nothing");
        let _ = defer::release();
    }

    /// A two-member part over `runs`, the live root registers holding `live`: how `claim_part` ends, the port, the
    /// local, and the words the plan built from the sealed values.
    fn try_open(runs: Vec<SealedRun>, live: [u32; 2]) -> (Open, Rec, Local, Shared<Vec<u32>>) {
        defer::claim(CBS.map(ash::vk::CommandBuffer::from_raw));
        let mut port = Rec::new();
        port.live = live;
        let mut local = Local::new();
        local.sh = vec![[None, None]; 2];
        local.runs = runs;
        let plan = Fake::new(false, Default::default());
        let built = plan.built.clone();
        let globals = port.globals;
        let opened = local.claim_part(&mut port, TAG, FAMILY, 0..2, Box::new(plan), globals, [true, false], true, || Ok(()));
        let _ = defer::release();
        (opened, port, local, built)
    }

    #[test]
    fn c3_p7_open_refuses_by_name_before_the_claim_and_the_witness_never_supplies() {
        let _whole = crate::mem::test_state::whole();
        let with_guards = |first, guards| {
            let mut run = sealed(first);
            run.root = run.root.map(|root| Root { guards, ..root });
            run
        };
        // Sealed values that the live registers equal: the part opens, the plan built the sealed pair for each run and
        // not one of the port's other answers (a poison word), and every witness read was counted, none different.
        let (opened, port, local, built) = try_open(vec![sealed(0), sealed(1)], ROOT_WORDS);
        assert!(matches!(opened, Open::Opened));
        assert_eq!(*built.borrow(), [ROOT_WORDS, ROOT_WORDS].concat());
        assert!(!built.borrow().contains(&POISON));
        assert_eq!(*port.reg_reads.borrow(), [0x90, 0x91, 0x90, 0x91]);
        assert_eq!((local.room[ROOM_WITNESS_READS], local.room[ROOM_WITNESS_DIFFERS]), (4, 0));
        assert_eq!(port.count("claim_rendering"), 1);
        // A live register that differs: the part is refused by the plan's name at the first difference, the witness
        // counted two reads and one difference, the sealed word before it was built, and no claim was made.
        let (opened, port, mismatch, built) = try_open(vec![sealed(0), sealed(1)], [ROOT_WORDS[0], POISON]);
        assert!(matches!(opened, Open::Refused(Refusal::Root)));
        let local = &mismatch;
        assert_eq!(*built.borrow(), [ROOT_WORDS[0]]);
        assert_eq!((local.room[ROOM_WITNESS_READS], local.room[ROOM_WITNESS_DIFFERS]), (2, 1));
        assert_eq!(port.log, Vec::<&str>::new(), "no claim, no identity, no read of the port but the witness");
        assert!(mismatch.active.is_none());
        // The guard rule: a stale guard is `root_guard_disagrees` and an unread run `bind_unknown`, each before any
        // witness read; a root nothing consumed gives the program no pair, so nothing is built or read.
        let stale = [Guard::Stale, Guard::NotConsumed];
        let (opened, port, local, _) = try_open(vec![sealed(0), with_guards(1, stale)], ROOT_WORDS);
        assert!(matches!(opened, Open::Refused(Refusal::Root)));
        assert_eq!((local.room[ROOM_WITNESS_READS], port.log.len()), (2, 0));
        let (opened, port, local, _) = try_open(vec![SealedRun::new(0, &Run::default())], ROOT_WORDS);
        assert!(matches!(opened, Open::Refused(Refusal::BindUnknown)));
        assert_eq!((local.room[ROOM_WITNESS_READS], port.reg_reads.borrow().len(), port.log.len()), (0, 0, 0));
        let (opened, port, local, built) = try_open(vec![with_guards(0, [Guard::NotConsumed; 2])], [POISON; 2]);
        assert!(matches!(opened, Open::Opened));
        assert!(built.borrow().is_empty());
        assert_eq!((local.room[ROOM_WITNESS_READS], port.reg_reads.borrow().len()), (0, 0));
        // The stage headers are carried as they were sealed: an unread one is `bind_unknown`, none is the plan's to refuse.
        let unread = SealedRun::new(0, &Run::default());
        assert_eq!(unread.header(0), Err(Refusal::BindUnknown));
        assert_eq!(sealed(0).header(1), Err(Refusal::BindUnknown));
        let seen = SealedRun { stages: [Ok(None); 2], ..sealed(0) };
        assert_eq!((seen.header(0), seen.header(1)), (Ok(None), Ok(None)));
        // The witness counters print in the room row.
        let score = c3::Score::new(1, c3::Mode::Native);
        score.fold(&mismatch);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert!(row(&out, "NPASS C2W_ROOM ").ends_with("witness_reads=2 witness_differs=1"));
    }

    #[test]
    fn c2w_room_counts_words_reserved_emitted_and_over_at_run_openers() {
        const W: usize = 3;
        let new = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
        defer::claim(CBS.map(ash::vk::CommandBuffer::from_raw));
        let mut port = Rec::new();
        let mut local = Local::new();
        local.sh = vec![[None, None]; 3];
        local.runs = vec![sealed(0), sealed(2)];
        let mut plan = Fake::new(false, Default::default());
        (plan.pushes, plan.words) = (W, 2 * W);
        let (pushed, closes) = (plan.pushed.clone(), plan.closes.clone());
        let globals = port.globals;
        assert!(matches!(local.claim_part(&mut port, TAG, FAMILY, 0..3, Box::new(plan), globals, [true, false], true, || Ok(())), Open::Opened));
        let reserved = defer::native_snapshot().unwrap();
        let bytes = new(3);
        for member in 0..3 {
            assert_eq!(step(&mut local, &mut port, member, &bytes[member]), RuntimeRoute::Issued);
            // The list never grew: the capacities are the reserve's at each member.
            let now = defer::native_snapshot().unwrap();
            assert_eq!((now.ops_cap, now.words_cap), (reserved.ops_cap, reserved.words_cap), "member {member}");
        }
        assert!(bytes.iter().all(|byte| byte.load(Relaxed) == 0x11));
        // Two openers (members 0 and 2) pushed `W` words each, the middle member none: reserved, emitted and the
        // list's own growth agree, and nothing went past the reserve.
        let room = local.room;
        assert_eq!((room[ROOM_RESERVED], room[ROOM_HELD]), (1, 3));
        assert_eq!((room[ROOM_WORDS_RESERVED], room[ROOM_WORDS_EMITTED], room[ROOM_WORDS_OVER]), (2 * W as u64, 2 * W as u64, 0));
        assert_eq!(pushed.get(), 2 * W);
        assert_eq!(defer::native_snapshot().unwrap().words_len - reserved.words_len, 2 * W);
        assert_eq!(closes.get(), 1, "the part's close told the plan");
        assert!(local.active.is_none());
        // A part that has not been opened counts nothing: the row's words stay 0 for a no-plan part.
        let _ = defer::release();

        // Over: emitted words past the reserve count, the first `reserved` of them do not.
        defer::claim(CBS.map(ash::vk::CommandBuffer::from_raw));
        let mut port = Rec::new();
        let mut local = Local::new();
        local.sh = vec![[None, None]; 3];
        let mut plan = Fake::new(false, Default::default());
        plan.words = 5;
        let globals = port.globals;
        assert!(matches!(local.claim_part(&mut port, TAG, FAMILY, 0..3, Box::new(plan), globals, [true, false], true, || Ok(())), Open::Opened));
        let mut active = local.active.take().unwrap();
        for (words, over) in [(2, 0), (3, 0), (1, 1), (4, 4)] {
            let before = local.room[ROOM_WORDS_OVER];
            local.note_words(&mut active, words);
            assert_eq!(local.room[ROOM_WORDS_OVER] - before, over, "{words}");
        }
        assert_eq!((local.room[ROOM_WORDS_RESERVED], local.room[ROOM_WORDS_EMITTED], local.room[ROOM_WORDS_OVER]), (5, 10, 5));
        let _ = defer::release();
    }

    #[test]
    fn c3_p7_seal_runs_copies_one_entry_for_each_run_and_keeps_its_vec() {
        let roots = [sealed(0).root, SealedRun::new(0, &Run { root: Err(Gap::Read), ..Default::default() }).root];
        let (a, b) = (Run { root: roots[0], ..Default::default() }, Run { root: roots[1], ..Default::default() });
        // Members 4..9 are in runs 7, 7, 8, 8, 9: three runs, each starting at its first member.
        let at = |ordinal: usize| Some(match ordinal { 4 | 5 => (7, &a), 6 | 7 => (8, &b), _ => (9, &a) });
        let mut out = Vec::new();
        seal_runs(&mut out, 4..9, at);
        assert_eq!(out.iter().map(|run| run.first).collect::<Vec<_>>(), [4, 6, 8]);
        assert_eq!(out.iter().map(|run| run.root).collect::<Vec<_>>(), [roots[0], roots[1], roots[0]]);
        // A member the walk does not hold has its own unread entry, which splits the run it was in.
        seal_runs(&mut out, 4..8, |ordinal| (ordinal != 5).then(|| (7, &a)));
        assert_eq!(out.iter().map(|run| (run.first, run.root.is_ok())).collect::<Vec<_>>(), [(4, true), (5, false), (6, true)]);
        // The vec is reused: refilling it allocates nothing.
        let cap = out.capacity();
        for _ in 0..4 { seal_runs(&mut out, 4..9, at); }
        assert_eq!(out.capacity(), cap);
        // No members: no runs.
        seal_runs(&mut out, 3..3, at);
        assert!(out.is_empty());
    }

    #[test]
    fn c3_p7_no_plan_reads_no_run_and_changes_no_row() {
        let _whole = crate::mem::test_state::whole();
        // `plan_for` still gives none: the room step refuses by name, and nothing of P7 runs or counts.
        let sealed_member = ShMember { record: [10, 4, 0, 0, 0], rec_addr: 0x10_0000_1000, index: (0x10_0000_2000, 100, 16), inst_loc: 0x90 };
        let mut port = Rec::new();
        let mut local = Local::new();
        let route = local.open_native(&mut port, TAG, FAMILY, 0..3, |_| Ok(sealed_member), None, None, NO_P3, || panic!("preset read without a plan"), true);
        assert!(matches!(route, Open::Refused(Refusal::Unheld)));
        assert_eq!(port.log, ["sh_globals"]);
        assert!(port.reg_reads.borrow().is_empty() && local.runs.is_empty() && local.runs.capacity() == 0);
        // Of the room slots only the room decision's own moved (parts, members, the ops sum and maximum, the words
        // maximum): none of the new ones.
        assert_eq!(local.room[ROOM_WORDS_RESERVED..=ROOM_WITNESS_DIFFERS], [0; 5]);
        let score = c3::Score::new(1, c3::Mode::Native);
        score.fold(&local);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        let words = part::words_known(3);
        assert_eq!(row(&out, "NPASS C2W_ROOM "), format!("NPASS C2W_ROOM label=N view=6 parts=1 members=3 unheld=1 room_short=0 room_unknown_p3=0 ops_need_max={} ops_need_sum={} words_known_max={words} words_need=unavailable:p3_plan gap_allowance=0 reserved_parts=0 held_claims=0 closed_early=0 words_reserved=0 words_emitted=0 words_over=0 witness_reads=0 witness_differs=0",
            part::ops_need(3), part::ops_need(3)));
        // One C2_REFUSE row for each refusal and the resolver names, as before: the cb check reuses `room_cb_changed`.
        assert_eq!(out.lines().filter(|line| line.starts_with("NPASS C2_REFUSE ")).count(), 107 + c2w_34_refusals().len() + C2W_35_REFUSALS.len() + C2W_38_REFUSALS.len() + C2W_B5_REFUSALS.len());
        let (_, port, local, _) = try_open(vec![sealed(0), sealed(1)], ROOT_WORDS);
        assert_eq!(port.count("claim_rendering"), 1);
        assert_eq!(local.room[ROOM_WITNESS_DIFFERS], 0);
    }

    #[test]
    fn c3_p7_a_claimed_part_in_another_command_buffer_is_refused_by_the_reserve_before_any_member() {
        // The claim the port made names a command buffer the thread's list is not for: `room_cb_changed`, no member
        // claimed, nothing emitted, no span or SH write.
        defer::claim(CBS.map(ash::vk::CommandBuffer::from_raw));
        let mut port = Rec::new();
        port.claim = Ok(part::Claimed { identity: Identity { command_buffer: 0x99, ..ID }, begun: true });
        let mut local = Local::new();
        local.sh = vec![[None, None]; 2];
        local.runs = vec![sealed(0)];
        let emitted: Shared<Vec<Draw>> = Default::default();
        let globals = port.globals;
        let opened = local.claim_part(&mut port, TAG, FAMILY, 0..2, Box::new(Fake::new(false, emitted.clone())), globals, [true, false], true, || Ok(()));
        assert!(matches!(opened, Open::Refused(Refusal::RoomCbChanged)));
        assert!(local.active.is_none() && emitted.borrow().is_empty());
        assert_eq!(local.room[ROOM_RESERVED], 0);
        assert!(!port.log.contains(&"apply_sh") && !port.log.contains(&"issue"));
        let consumed = AtomicU8::new(0);
        assert_eq!(step(&mut local, &mut port, 0, &consumed), RuntimeRoute::Old);
        assert_eq!(consumed.load(Relaxed), 0, "no member of a refused part is claimed");
        let _ = defer::release();
    }

    #[test]
    fn c3_p7_close_once_per_trigger() {
        let new = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
        // Walk end: the last member issues and closes once.
        let mut port = Rec::new();
        let (mut local, _) = open(2, &mut port, false);
        let bytes = new(3);
        port.log.clear();
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        assert_eq!(port.count("close"), 0);
        assert_eq!(step(&mut local, &mut port, 1, &bytes[1]), RuntimeRoute::Issued);
        assert_eq!(port.count("close"), 1);
        assert_eq!(port.log.last(), Some(&"close"));
        assert!(local.active.is_none());
        assert_eq!(local.c3.binds_invalidated, 1);
        assert_eq!(local.c3.sh_restores, 2);
        let _ = defer::release();

        // Early close: the SH snapshot changes before member 1. It stays old, unclaimed, and closes once.
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        let bytes = new(3);
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        port.globals.exec_failed = true;
        let before = port.log.len();
        assert_eq!(step(&mut local, &mut port, 1, &bytes[1]), RuntimeRoute::Old);
        assert_eq!(bytes[1].load(Relaxed), 0);
        assert!(!port.log[before..].contains(&"issue"));
        assert_eq!(port.log.last(), Some(&"close"));
        assert_eq!(step(&mut local, &mut port, 2, &bytes[2]), RuntimeRoute::Old);
        assert_eq!(port.count("close"), 1);
        assert_eq!(local.closing[Refusal::ShActionDiffers as usize], [0, 0, 1, 2]);
        let _ = defer::release();

        // The live location word differs from the one the prediction assumed.
        let mut port = Rec::new();
        let (mut local, _) = open(2, &mut port, false);
        port.location = 0x0091_0090;
        assert_eq!(step(&mut local, &mut port, 0, &new(1)[0]), RuntimeRoute::Old);
        assert_eq!(port.count("close"), 0, "no prefix to restore");
        assert_eq!(local.closing[Refusal::DrawLocationDiffers as usize], [0, 0, 1, 2]);
        let _ = defer::release();

        // Extension: a member past the part's end meets the same tag. The part closes `part_extended`, then old.
        let mut port = Rec::new();
        let (mut local, _) = open(2, &mut port, false);
        let bytes = new(3);
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        assert_eq!(step(&mut local, &mut port, 2, &bytes[2]), RuntimeRoute::Old);
        assert_eq!(bytes[2].load(Relaxed), 0);
        assert_eq!(port.count("close"), 1);
        assert_eq!(local.closing[Refusal::PartExtended as usize], [0, 0, 1, 1]);
        let _ = defer::release();

        // A skipped final member closes the prefix. Retirement still counts the old suffix.
        let mut port = Rec::new();
        let (mut local, _) = open(2, &mut port, false);
        assert_eq!(step(&mut local, &mut port, 0, &new(1)[0]), RuntimeRoute::Issued);
        local.skip_close(&mut port);
        assert_eq!(port.count("close"), 1);
        local.retire(&mut port, Refusal::PartMoved);
        assert_eq!(port.count("close"), 1);
        assert_eq!(local.closing[Refusal::PartMoved as usize], [0, 0, 1, 1]);
        let _ = defer::release();

        // The recording moves to another walk with an issued prefix still open: closed once, by name.
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        assert_eq!(step(&mut local, &mut port, 0, &new(1)[0]), RuntimeRoute::Issued);
        local.retire(&mut port, Refusal::PartMoved);
        assert_eq!(port.count("close"), 1);
        assert_eq!(local.closing[Refusal::PartMoved as usize], [0, 0, 1, 2]);
        let _ = defer::release();

        // A give-back with no prefix closes nothing: not at the claim, not at a retake.
        let mut port = Rec::new();
        port.claim = Err(Stopped::GiveBack);
        defer::claim(CBS.map(ash::vk::CommandBuffer::from_raw));
        let mut local = Local::new();
        let plan = Box::new(Fake::new(false, Default::default()));
        let globals = port.globals;
        assert!(matches!(local.claim_part(&mut port, TAG, FAMILY, 0..2, plan, globals, [true, false], false, || Ok(())), Open::GiveBack));
        local.retire(&mut port, Refusal::PartMoved);
        assert_eq!(port.count("close"), 0);
        let _ = defer::release();
        // An earlier ordinal after a later one: given back, nothing closed twice.
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        let bytes = new(3);
        assert_eq!(step(&mut local, &mut port, 1, &bytes[1]), RuntimeRoute::Issued);
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::GiveBack);
        assert_eq!(port.count("close"), 0);
        let _ = defer::release();
    }

    #[test]
    fn c3_p7_in_game_route_stays_old_by_name() {
        // 7B still refuses the walks themselves: the 0x9f span is foreign, and every walk that passes the rest ends in
        // `depth_clip`. A legacy walk returns old at the first test of `issue_native`, before any P7 code.
        assert_eq!(c3::opcode(0x9f, None), Err(c3::Reason::Foreign(0x9f)));
        // Before P3 no plan exists. A part whose SH actions are decided stops at the room step by name, and the
        // port is read once for its globals: no rendering claim, no room, no claim of a member.
        let sealed = ShMember { record: [10, 4, 0, 0, 0], rec_addr: 0x10_0000_1000, index: (0x10_0000_2000, 100, 16), inst_loc: 0x90 };
        let mut port = Rec::new();
        let mut local = Local::new();
        let route = local.open_native(&mut port, TAG, FAMILY, 0..3, |_| Ok(sealed), None, None, NO_P3, || Ok([true, false]), true);
        assert!(matches!(route, Open::Refused(Refusal::Unheld)));
        assert_eq!(port.log, ["sh_globals"]);
        assert_eq!(local.sh, [[None, Some((0x90, 0))]; 3]);
        // An action that needs a program fact refuses by name.
        let mut port = Rec::new();
        port.globals = ShGlobals { card_path: true, core2_ind: true, fe2_on: true, exec_enabled: true, draw_parameters: true, ..Default::default() };
        let route = local.open_native(&mut port, TAG, FAMILY, 0..3, |_| Ok(sealed), None, None, NO_P3, || Ok([true, false]), true);
        assert!(matches!(route, Open::Refused(Refusal::ShActionUnknown)));
        // A record past its index buffer, and an unread value of the walk.
        let past = ShMember { record: [60, 1, 50, 0, 0], ..sealed };
        let route = local.open_native(&mut Rec::new(), TAG, FAMILY, 0..3, |_| Ok(past), None, None, NO_P3, || Ok([true, false]), true);
        assert!(matches!(route, Open::Refused(Refusal::IndexBounds)));
        let route = local.open_native(&mut Rec::new(), TAG, FAMILY, 0..3, |_| Err(Refusal::ShActionUnknown), None, None, NO_P3, || Ok([true, false]), true);
        assert!(matches!(route, Open::Refused(Refusal::ShActionUnknown)));
        // The SH step decides each member in turn and keeps its actions, with no allocation after the first part.
        let cap = local.sh.capacity();
        for _ in 0..4 {
            let _ = local.open_native(&mut Rec::new(), TAG, FAMILY, 0..3, |_| Ok(sealed), None, None, NO_P3, || Ok([true, false]), true);
        }
        assert_eq!(local.sh.capacity(), cap);
    }

    #[test]
    fn c3_p7_unarmed_and_legacy_never_touch_the_port() {
        // No draw hint is in scope (C2-W unarmed, or a draw outside every walk): old, and the port is not read.
        assert_eq!(issue_native(0x1000, 0x1020, true, (true, &mut Never as &mut dyn C3Port)), RuntimeRoute::Old);
        assert_eq!(issue_native(0x1000, 0x1020, true, true), RuntimeRoute::Old);
        // A skipped draw with no part open closes nothing.
        skipped(&mut Never);
    }

    /// A staged record for a part of three members whose DRAWs are at 0x1000, 0x1020 and 0x1040: one state packet before
    /// the second member and one before the third.
    fn staged() -> SpanRecord {
        use span::Op;
        let hdr = |code: u32| 3 << 30 | code << 8;
        SpanRecord::fixture(0x1014, 0x1040, vec![
            Op::Draw { at: 0x1000, sh: [None; 2], issued: false },
            Op::Packet { at: 0x1014, header: hdr(0x13), len: 1 }, Op::IndexCount(8),
            Op::Draw { at: 0x1020, sh: [None; 2], issued: false },
            Op::Packet { at: 0x1034, header: hdr(0x2F), len: 1 }, Op::Instances(2),
            Op::Draw { at: 0x1040, sh: [None; 2], issued: false },
        ])
    }

    #[test]
    fn c3_span_refuses_by_name_before_the_room_step_and_any_claim() {
        let sealed = ShMember { record: [10, 4, 0, 0, 0], rec_addr: 0x10_0000_1000, index: (0x10_0000_2000, 100, 16), inst_loc: 0x90 };
        let mut port = Rec::new();
        let mut local = Local::new();
        let mut unowned = |_: &mut dyn C3Port, _: &mut SpanRecord, _: &[ShAction], _: &mut [u64; 2], _: &mut u64| -> Result<(), Stop> {
            Err(Stop { reason: Refusal::SpanStateUnowned, what: Some((Kind::Ctx, 0x123)) })
        };
        let route = local.open_native(&mut port, TAG, FAMILY, 0..3, |_| Ok(sealed), Some(&mut unowned), None, NO_P3, || Ok([true, false]), true);
        assert!(matches!(route, Open::Refused(Refusal::SpanStateUnowned)));
        // The SH step ran (its globals); then nothing: no room decision, no claim, no identity.
        assert_eq!(port.log, ["sh_globals"]);
        assert_eq!(local.room, [0; ROOM_SLOTS]);
        assert_eq!(local.first_unowned, 1 << 32 | 0x123);
        // The first one stays the first.
        let mut other = |_: &mut dyn C3Port, _: &mut SpanRecord, _: &[ShAction], _: &mut [u64; 2], _: &mut u64| -> Result<(), Stop> {
            Err(Stop { reason: Refusal::SpanStateUnowned, what: Some((Kind::Uc, 0x7)) })
        };
        let _ = local.open_native(&mut Rec::new(), TAG, FAMILY, 0..3, |_| Ok(sealed), Some(&mut other), None, NO_P3, || Ok([true, false]), true);
        assert_eq!(local.first_unowned, 1 << 32 | 0x123);
        // A span that stages reaches the room step, which refuses before P3. The staged record is dropped.
        let mut ok = |_: &mut dyn C3Port, record: &mut SpanRecord, sh: &[ShAction], _: &mut [u64; 2], _: &mut u64| -> Result<(), Stop> {
            assert_eq!(sh.len(), 3);
            *record = staged();
            Ok(())
        };
        let route = local.open_native(&mut Rec::new(), TAG, FAMILY, 0..3, |_| Ok(sealed), Some(&mut ok), None, NO_P3, || Ok([true, false]), true);
        assert!(matches!(route, Open::Refused(Refusal::Unheld)));
        assert!(!local.span.staged());
        // The SH step refuses first: the span step does not run.
        let mut never = |_: &mut dyn C3Port, _: &mut SpanRecord, _: &[ShAction], _: &mut [u64; 2], _: &mut u64| -> Result<(), Stop> { panic!("span step") };
        let route = local.open_native(&mut Rec::new(), TAG, FAMILY, 0..3, |_| Err(Refusal::ShActionUnknown), Some(&mut never), None, NO_P3, || Ok([true, false]), true);
        assert!(matches!(route, Open::Refused(Refusal::ShActionUnknown)));
    }

    #[test]
    fn c3_span_opens_at_the_first_issue_and_returns_with_the_part() {
        let new = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        local.span = staged();
        let bytes = new(3);
        port.log.clear();
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        // After the claim, before the SH action: the record is the CP's, opened at this member's DRAW.
        assert_eq!(port.log, ["identity", "sh_globals", "live_location", "open_span", "apply_sh", "issue"]);
        assert_eq!(port.spans.len(), 1);
        assert_eq!(port.spans[0].1, 0x1000);
        assert!(!local.span.staged());
        assert_eq!(local.spans[SPAN_PARTS], 1);
        assert_eq!(step(&mut local, &mut port, 1, &bytes[1]), RuntimeRoute::Issued);
        assert_eq!(port.count("open_span"), 1, "once for the part");
        // The part's last member: the span returns first, then the draw state closes. Its counts fold.
        let mut record = staged();
        assert_eq!(record.own(0x1014, 3 << 30 | 0x13 << 8), span::Own::Yes(1));
        record.classify(0x1020, 3 << 30 | 0x42 << 8, false);
        port.back = Some(record);
        port.log.clear();
        assert_eq!(step(&mut local, &mut port, 2, &bytes[2]), RuntimeRoute::Issued);
        assert_eq!(&port.log[port.log.len() - 2..], ["hand_back", "close"]);
        assert_eq!(port.hand_backs, [true]);
        assert_eq!((local.spans[SPAN_HANDBACKS], local.spans[SPAN_HANDBACK_WRITES]), (1, 2));
        assert_eq!((local.spans[SPAN_PACKETS], local.spans[SPAN_WRITES]), (1, 1));
        assert_eq!((local.c3.old_state_in_covered, local.c3.old_core_in_covered), (0, 1));
        assert!(local.active.is_none());
        // The record is back for the next part, empty.
        assert!(!local.span.staged());
        let _ = defer::release();

        // A part with no staged span never touches the span calls.
        let mut port = Rec::new();
        let (mut local, _) = open(2, &mut port, false);
        let bytes = new(2);
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        assert_eq!(step(&mut local, &mut port, 1, &bytes[1]), RuntimeRoute::Issued);
        assert_eq!((port.count("open_span"), port.count("hand_back")), (0, 0));
        let _ = defer::release();
    }

    #[test]
    fn c3_span_that_differed_ends_the_part_at_its_next_member() {
        let new = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        local.span = staged();
        let bytes = new(3);
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        // The CP met a state packet the span did not expect: the next member stays old, by name, and the span returns.
        port.broken = true;
        let mut record = staged();
        record.broken = true;
        port.back = Some(record);
        let before = port.log.len();
        assert_eq!(step(&mut local, &mut port, 1, &bytes[1]), RuntimeRoute::Old);
        assert!(!port.log[before..].contains(&"issue") && !port.log[before..].contains(&"apply_sh"));
        assert_eq!(&port.log[port.log.len() - 2..], ["hand_back", "close"]);
        assert_eq!(local.closing[Refusal::SpanStateDiffers as usize], [0, 0, 1, 2]);
        assert_eq!(local.spans[SPAN_DIFFERS], 1);
        assert_eq!(bytes[1].load(Relaxed), 0);
        let _ = defer::release();
    }

    #[test]
    fn c3_span_keeps_open_across_a_skipped_draw_and_returns_at_retire() {
        let new = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        local.span = staged();
        assert_eq!(step(&mut local, &mut port, 0, &new(1)[0]), RuntimeRoute::Issued);
        // A fault-skipped draw: what the span holds goes to the CP, the span stays, the prefix closes.
        local.skip_close(&mut port);
        assert_eq!(port.hand_backs, [false]);
        assert_eq!(&port.log[port.log.len() - 2..], ["hand_back", "close"]);
        assert!(local.active.as_ref().is_some_and(|active| active.span_open));
        // The recording leaves the walk: the span ends once, by name.
        local.retire(&mut port, Refusal::PartMoved);
        assert_eq!(port.hand_backs, [false, true]);
        assert!(local.active.is_none());
        local.retire(&mut port, Refusal::PartMoved);
        assert_eq!(port.hand_backs.len(), 2);
        let _ = defer::release();
    }

    #[test]
    fn c3_span_late_close_returns_its_record_and_the_part_end_counts_no_extra_hand_back() {
        let new = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
        let _ = span::take_stray();
        let _ = span::take_spare();
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        local.span = staged();
        assert_eq!(step(&mut local, &mut port, 0, &new(1)[0]), RuntimeRoute::Issued);
        assert!(!local.span.staged() && local.span.room() == 0, "the record is the CP's");
        // A chunk ends with the span open: the CP gives it back (counted as late) and keeps no record.
        let mut late = staged();
        late.mark_applied();
        span::note_late(part::HandBack { writes: 3, packets: 1, record: Some(late) });
        port.closed = true;
        // The part's end: nothing to give. No hand-back, no writes, and the record's Vec is the recorder's again.
        local.retire(&mut port, Refusal::PartMoved);
        assert_eq!(port.hand_backs, [true]);
        assert_eq!((local.spans[SPAN_HANDBACKS], local.spans[SPAN_HANDBACK_WRITES]), (0, 0));
        assert!(local.span.room() >= 6 && !local.span.staged());
        assert!(span::take_spare().is_none());
        let stray = span::take_stray();
        assert_eq!((stray.late, stray.dropped, stray.writes), (1, 0, 3));
        // A part that ends with its span still open counts one hand-back, as before.
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        local.span = staged();
        assert_eq!(step(&mut local, &mut port, 0, &new(1)[0]), RuntimeRoute::Issued);
        local.retire(&mut port, Refusal::PartMoved);
        assert_eq!((local.spans[SPAN_HANDBACKS], local.spans[SPAN_HANDBACK_WRITES]), (1, 2));
        let _ = defer::release();
    }

    /// D1: a span over more than one member is a covered part; one over a single member opens but covers nothing.
    /// A member given back or lost while the span is open is counted, as information.
    #[test]
    fn d1_covered_counts_parts_and_given_back() {
        let new = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        local.span = staged();
        let bytes = new(3);
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        assert_eq!((local.c3.covered_parts, local.spans[SPAN_PARTS], local.c3.given_back_in_covered), (1, 1, 0));
        // Lost at the claim with the span open.
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::ClaimLost);
        assert_eq!(local.c3.given_back_in_covered, 1);
        // An earlier ordinal after a later one: given back, span open.
        assert_eq!(step(&mut local, &mut port, 1, &bytes[1]), RuntimeRoute::Issued);
        assert_eq!(step(&mut local, &mut port, 0, &new(1)[0]), RuntimeRoute::GiveBack);
        assert_eq!(local.c3.given_back_in_covered, 2);
        let _ = defer::release();

        // One member: the range is empty (`hi` before `lo`), so the part is opened but not covered.
        let mut port = Rec::new();
        let (mut local, _) = open(1, &mut port, false);
        local.span = SpanRecord::fixture(0x1014, 0x1000, vec![span::Op::Draw { at: 0x1000, sh: [None; 2], issued: false }]);
        assert_eq!(step(&mut local, &mut port, 0, &new(1)[0]), RuntimeRoute::Issued);
        assert_eq!((local.c3.covered_parts, local.spans[SPAN_PARTS]), (0, 1));
        let _ = defer::release();

        // A part with no span: given back or lost counts nothing.
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        let bytes = new(3);
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::ClaimLost);
        assert_eq!(local.c3.given_back_in_covered, 0);
        let _ = defer::release();
    }

    fn key_lower(hint: Option<DrawHint>) -> Lower {
        Lower { at: 1, draw_hint: hint, compared: false, operands: None, initiator: None, decoded: None, preset_epoch: 0, preset_draw: None,
            bind: [Bind::Absent; 2], configured_depth: None, viewport: None, scissor: None, clip: None,
            compare_clip: true, clip_stamp: None, viewport_proven: true, first: false, c3: false, c3_recorded: false }
    }

    /// C2_WORDS_CMP (old side): the hook's key is the draw scope's hint, read only; outside a scope, or in a legacy walk
    /// (no hint), there is none. The switch is the one Relaxed flag.
    #[test]
    fn c2w_28_the_hook_key_is_the_draw_hint_and_the_switch_is_one_flag() {
        let _arm = counts::ARM_TEST.lock();
        assert_eq!(draw_key(), None);
        let hint = DrawHint { owner: 0xAB, slot: 4, member: 7, serial: 99, epoch: 12, handle: 3 };
        let previous = LOWER.with(|lower| lower.replace(Some(key_lower(Some(hint)))));
        assert_eq!(draw_key(), Some((4, 99, 7, 12)));
        // The read leaves the scope as it was.
        assert_eq!(LOWER.with(|lower| lower.get().and_then(|lower| lower.draw_hint).map(|hint| hint.member)), Some(7));
        LOWER.with(|lower| lower.set(Some(key_lower(None))));
        assert_eq!(draw_key(), None);
        LOWER.with(|lower| lower.set(previous));
        counts::words_cmp::arm(false);
        assert!(!words_cmp_on());
        counts::words_cmp::arm(true);
        assert!(words_cmp_on());
        counts::words_cmp::arm(false);
        assert!(!words_cmp_on());
    }

    /// D1_KEYS: a lookup counts inside a native scope only; the old core's entries only in an armed window; the
    /// cells drain into the window's row, one fold at a time.
    #[test]
    fn d1_keys_count_in_scope_legacy_only_when_armed_and_fold_into_the_row() {
        use counts::{key, arm_keys, legacy_key, note_key, take_keys};
        let _arm = counts::ARM_TEST.lock();
        let _ = take_keys();
        arm_keys(false);
        // Out of scope, armed or not: nothing.
        note_key(key::STORE_ID);
        legacy_key();
        arm_keys(true);
        legacy_key();
        assert_eq!(take_keys(), ([0; key::GROUPS], 0));
        // In scope: the six cells count; the legacy cell only while armed. Scopes nest.
        arm_keys(false);
        {
            let _scope = KeyScope::enter();
            for group in [key::SHADER_CACHE, key::STORE_CACHED, key::STORE_ID, key::STORE_PAIR, key::SHADER_ADDRESS, key::PROGRAM_SHAPE] { note_key(group); }
            legacy_key();
            arm_keys(true);
            legacy_key();
            { let _inner = KeyScope::enter(); legacy_key(); }
            legacy_key();
            counts::note_native_scope();
        }
        arm_keys(false);
        legacy_key();
        assert_eq!(take_keys(), ([1, 1, 1, 1, 1, 1, 3], 1));
        assert_eq!(take_keys(), ([0; key::GROUPS], 0), "drained");
    }

    #[test]
    fn d1_keys_row_prints_the_cells_and_the_scopes() {
        use counts::{key, note_key};
        // ARM first, then WHOLE (it reads the whole-pass SPOT_EPOCH): the one test lock order.
        let _arm = crate::mem::test_state::hold(&[&crate::mem::test_state::ARM, &crate::mem::test_state::WHOLE, &crate::mem::test_state::MEM_BODY]);
        let _ = counts::take_keys();
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert_eq!(row(&out, "NPASS D1_KEYS "), "NPASS D1_KEYS label=N view=6 flips=32 native_scopes=0 key_lookups=0 shader_cache=0 store_cached=0 store_id=0 store_pair=0 shader_address=0 program_shape=0 legacy=0");
        {
            let _scope = KeyScope::enter();
            note_key(key::PROGRAM_SHAPE);
            note_key(key::STORE_ID);
            note_key(key::STORE_ID);
            counts::arm_keys(true);
            counts::legacy_key();
            counts::arm_keys(false);
            counts::note_native_scope();
        }
        score.fold(&Local::new());
        out.clear();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert_eq!(row(&out, "NPASS D1_KEYS "), "NPASS D1_KEYS label=N view=6 flips=32 native_scopes=1 key_lookups=4 shader_cache=0 store_cached=0 store_id=2 store_pair=0 shader_address=0 program_shape=1 legacy=1");
        // The fold drained the cells: a second fold adds nothing.
        score.fold(&Local::new());
        out.clear();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert!(row(&out, "NPASS D1_KEYS ").contains("native_scopes=1 key_lookups=4 "));
    }

    #[test]
    fn d1_covered_row_prints_the_counts_and_the_first_old_packet() {
        let _whole = crate::mem::test_state::whole();
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert_eq!(row(&out, "NPASS D1_COVERED "), "NPASS D1_COVERED label=N view=6 flips=32 covered_parts=0 old_core_in_covered=0 old_state_in_covered=0 helper_in_covered=0 given_back_in_covered=0 native_state_owned=0 first_old_op=none first_old_at=none");
        let mut local = Local::new();
        local.spans = [2, 7, 9, 5, 2, 4, 1, 0, 0];
        local.c3.covered_parts = 2;
        local.c3.old_state_in_covered = 1;
        local.c3.old_core_in_covered = 3;
        local.c3.helper_in_covered = 1;
        local.c3.given_back_in_covered = 4;
        local.c3.first_old = Some((0x76, 0x1020));
        score.fold(&local);
        // A later recorder's first old packet does not replace the first.
        let mut later = Local::new();
        later.c3.first_old = Some((0x42, 0x2000));
        score.fold(&later);
        out.clear();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert_eq!(row(&out, "NPASS D1_COVERED "), "NPASS D1_COVERED label=N view=6 flips=32 covered_parts=2 old_core_in_covered=3 old_state_in_covered=1 helper_in_covered=1 given_back_in_covered=4 native_state_owned=7 first_old_op=0x76 first_old_at=0x1020");
        // Unarmed: no score, no row.
        out.clear();
        render(&mut out, "A", Some(6), 32, 1.0, None);
        assert!(!out.contains("D1_COVERED"));
    }

    /// The recording's end moves in (a split): the part ends at the last member before it and the span's range
    /// ends at that member's DRAW, so no state past the recording is held. It never grows back.
    #[test]
    fn c3_span_range_shrinks_with_the_recording_end() {
        let new = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
        // Open: the first member issues and the span is the CP's.
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        local.span = staged();
        let bytes = new(3);
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        assert!(local.active.as_ref().is_some_and(|active| active.span_open && active.to == u64::MAX));
        // A larger or equal end changes nothing. A split puts it before the third member: the part ends after
        // the second, and the CP's range ends at the second member's DRAW.
        local.bound_to(&mut port, 0x1030, 0, 3, Some(0x1040));
        assert_eq!((local.active.as_ref().map(|active| (active.end, active.to)), port.bounds.len()), (Some((3, 0x1030)), 0));
        local.bound_to(&mut port, 0x1030, 1, 2, Some(0x1020));
        assert_eq!((local.active.as_ref().map(|active| active.end), port.bounds.as_slice()), (Some(2), &[0x1020][..]));
        // Never grows back, and never below the member that is issuing.
        local.bound_to(&mut port, 0x1030, 1, 3, Some(0x1040));
        local.bound_to(&mut port, 0x1010, 1, 1, Some(0x1000));
        assert_eq!((local.active.as_ref().map(|active| active.end), port.bounds.len()), (Some(2), 1));
        // The last member that stays closes the part: the span goes back first, then the draw state closes.
        assert_eq!(step(&mut local, &mut port, 1, &bytes[1]), RuntimeRoute::Issued);
        assert!(local.active.is_none());
        assert_eq!(&port.log[port.log.len() - 2..], ["hand_back", "close"]);
        let _ = defer::release();

        // Not opened yet (the first member has not issued): the staged range shrinks in the lane's own record.
        let mut port = Rec::new();
        let (mut local, _) = open(3, &mut port, false);
        local.span = staged();
        local.bound_to(&mut port, 0x1030, 0, 2, Some(0x1020));
        assert_eq!((local.span.hi, port.bounds.len()), (0x1020, 0));
        let _ = defer::release();
    }

    #[test]
    fn c2w_span_row_prints_the_counts_and_the_first_unowned() {
        let _whole = crate::mem::test_state::whole();
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert_eq!(row(&out, "NPASS C2W_SPAN "), "NPASS C2W_SPAN label=N view=6 parts=0 packets_owned=0 writes_owned=0 sh_slots=0 handbacks=0 handback_writes=0 differs_at_skip=0 late_handbacks=0 dropped=0 first_unowned=none");
        let mut local = Local::new();
        local.spans = [2, 7, 9, 5, 2, 4, 1, 0, 0];
        local.first_unowned = 3 << 32 | 0x10;
        score.fold(&local);
        out.clear();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert_eq!(row(&out, "NPASS C2W_SPAN "), "NPASS C2W_SPAN label=N view=6 parts=2 packets_owned=7 writes_owned=9 sh_slots=5 handbacks=2 handback_writes=4 differs_at_skip=1 late_handbacks=0 dropped=0 first_unowned=uc:0x10");
        // Unarmed: no score, no row.
        out.clear();
        render(&mut out, "A", Some(6), 32, 1.0, None);
        assert!(!out.contains("C2W_SPAN"));
    }

    #[test]
    fn c3_p7_counters_fold_into_the_c3_row() {
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut local = Local::new();
        let pool = Pool::new();
        let line = |score: &c3::Score| {
            let mut out = String::new();
            c3::render(&mut out, "N", Some(6), 32, 0.0, score, &pool);
            row(&out, "NPASS C3 label=N view=6 ").to_owned()
        };
        assert!(line(&score).contains("sh_restores=0 binds_invalidated=0 rendering_begun=0 rendering_reused=0 old_state_in_covered=0 old_core_in_covered=0"));
        local.c3.sh_restores = 5;
        local.c3.binds_invalidated = 2;
        local.c3.rendering_begun = 1;
        local.c3.rendering_reused = 3;
        local.c3.old_state_in_covered = 4;
        local.c3.old_core_in_covered = 1;
        score.fold(&local);
        assert!(line(&score).contains("sh_restores=5 binds_invalidated=2 rendering_begun=1 rendering_reused=3 old_state_in_covered=4 old_core_in_covered=1"));
        assert!(!line(&score).contains("cp_packets_kept"));
    }


    fn state_input() -> StateInput {
        StateInput {
            boundary: 0x1000, extent: [1024, 768], prim: Some(4), wireframe: 0, mode: 0x0100_0249,
            clip: Some(0x0c00_0000), vte: Some(0x43f),
            viewport: Some(console_words(extent2d([1024, 768]), PASS_VIEWPORT)),
            scissors: Some([(0, 0), (0, 0), (0, 768 << 16 | 1024), (0, 0)]),
            depth: Some([0x8000_0183, 0x2000_0181]), controls: [0x0070_07e7, 0], db_render: Some(0),
            shader_control: Some(0x43), stencil: None, samples: Some([0, 2, 0x0602_0000, 0]),
            sample_mask_reset: true, alpha_to_coverage_reset: true,
            line_word: None, line_reset: true, streamout_inactive: true, clear_free: true,
        }
    }

    fn state_table(input: &StateInput) -> Vec<(part::StateWord, u32)> {
        let ctx = |index, word| (Register(Ctx, index), word);
        let mut table = vec![(Register(Uc, 0x242), input.prim.unwrap_or_default()), (Wireframe, u32::from(input.wireframe)),
            ctx(0x205, input.mode), ctx(0x200, input.controls[0]), ctx(0x10b, input.controls[1])];
        for (index, word) in [(0x204, input.clip), (0x206, input.vte), (0x000, input.db_render),
            (0x203, input.shader_control), (0x282, input.line_word)] {
            if let Some(word) = word { table.push(ctx(index, word)); }
        }
        if let Some(words) = input.depth { table.extend((0x010..=0x011).zip(words).map(|(i, word)| ctx(i, word))); }
        if let Some(words) = input.samples { table.extend(SAMPLE_REGS.into_iter().zip(words).map(|(i, word)| ctx(i, word))); }
        if let Some(words) = input.viewport { table.extend((0x10f..=0x114).zip(words).map(|(i, word)| ctx(i, word))); }
        if let Some(scissors) = input.scissors {
            for (base, (tl, br)) in [0x00c, 0x081, 0x090, 0x094].into_iter().zip(scissors) {
                table.extend([ctx(base, tl), ctx(base + 1, br)]);
            }
        }
        if let Some([front, back]) = input.stencil { table.extend([ctx(0x10c, front), ctx(0x10d, back)]); }
        table
    }

    fn checked_state(input: &StateInput) -> Result<RunState, Refusal> {
        let table = state_table(input);
        input.checked(&mut |key| table.iter().find(|(word, _)| *word == key).map(|(_, value)| *value), &mut [0; 2])
    }

    #[test]
    fn c2w_34_uses_the_checked_full_words_for_the_shared_state_decision() {
        use ash::vk;
        let input = state_input();
        let run = checked_state(&input).ok().unwrap();
        let state = &run.state;
        let extent = extent2d(input.extent);
        assert_eq!(state.viewport.0, viewport_from_pass(extent, PASS_VIEWPORT));
        assert_eq!(state.scissor, vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent });
        assert_eq!(state.topology, vk::PrimitiveTopology::TRIANGLE_LIST);
        assert_eq!((state.cull, state.front, state.primitive_restart), (vk::CullModeFlags::FRONT, vk::FrontFace::COUNTER_CLOCKWISE, false));
        assert_eq!((state.depth_bias_enable, state.depth_bias), (false, [0; 3]));
        assert_eq!((state.depth_test, state.depth_write, state.depth_compare), (true, true, vk::CompareOp::GREATER_OR_EQUAL));
        assert!(state.stencil_test);
        for (ops, compare_mask, write_mask, reference) in state.stencil_values() {
            assert_eq!(ops, (vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS));
            assert_eq!((compare_mask, write_mask, reference), (0, 0, 0));
        }
        assert!(state.depth_clamp && !state.depth_clip);
        assert_eq!((state.depth_bounds_test, state.depth_bounds), (false, [0; 2]));
        assert_eq!((state.samples, state.sample_mask, state.alpha_to_coverage, state.alpha_to_one), (vk::SampleCountFlags::TYPE_1, [!0; 2], false, false));
        assert_eq!((state.logic_enable, state.logic_op, state.color_count, state.blend_constants), (false, None, 0, None));
        assert!(state.colors.iter().all(|slot| *slot == Default::default()));
        assert_eq!((state.rasterizer_discard, state.polygon_mode, state.line_width), (false, vk::PolygonMode::FILL, 1f32.to_bits()));
        assert_eq!((run.claim.ds.zinfo, run.claim.ds.shader_control), (0x8000_0183, 0x43));
        assert!(run.claim.ds.depth_aspect && run.claim.ds.stencil_aspect);
    }

    #[test]
    fn c2w_34_witnesses_reject_high_bit_differences_and_an_absent_zero() {
        let input = state_input();
        let table = state_table(&input);
        for (key, bit, reason) in [
            (Register(Uc, 0x242), 8, Refusal::RasterWitness),
            (Register(Ctx, 0x205), 18, Refusal::RasterWitness),
            (Register(Ctx, 0x204), 16, Refusal::DepthClip),
            (Register(Ctx, 0x204), 22, Refusal::RasterizerDiscardDiffers),
            (Register(Ctx, 0x206), 6, Refusal::Viewport),
            (Register(Ctx, 0x10f), 31, Refusal::Viewport),
            (Register(Ctx, 0x095), 15, Refusal::Viewport),
            (Register(Ctx, 0x010), 29, Refusal::Target),
            (Register(Ctx, 0x200), 30, Refusal::PresetUnavailable),
            (Register(Ctx, 0x2f8), 31, Refusal::SampleCountDiffers),
            (Wireframe, 7, Refusal::PolygonModeDiffers),
        ] {
            let mut tally = [0; 2];
            let actual = input.checked(&mut |read| table.iter().find(|(word, _)| *word == read)
                .map(|(_, value)| if read == key { value ^ (1 << bit) } else { *value }), &mut tally);
            assert_eq!(actual.err(), Some(reason), "{key:?}");
            assert_eq!(tally[1], 1);
            assert!(tally[0] > 0);
        }

        let mut tally = [0; 2];
        let actual = input.checked(&mut |read| table.iter().find(|(word, _)| *word == read && read != Register(Ctx, 0))
            .map(|(_, value)| *value), &mut tally);
        assert_eq!(actual.err(), Some(Refusal::DepthRenderUnread));
        assert_eq!(tally[1], 0);
    }

    #[test]
    fn c2w_34_unsupported_and_unsealed_inputs_refuse_by_field() {
        use ash::vk;
        let input = state_input();
        let line = StateInput { wireframe: 0x80, mode: 0x0100_0128, ..state_input() };
        let result = checked_state(&line).ok().unwrap();
        assert_eq!((result.state.polygon_mode, result.state.line_width), (vk::PolygonMode::LINE, 1f32.to_bits()));
        let unused_width = StateInput { line_word: Some(17), line_reset: false, ..state_input() };
        assert!(checked_state(&unused_width).is_ok());
        for (fixture, reason) in [
            (StateInput { clip: None, ..state_input() }, Refusal::RasterizerDiscardUnread),
            (StateInput { clip: input.clip.map(|word| word | 1 << 22), ..state_input() }, Refusal::RasterizerDiscardUnsupported),
            (StateInput { clip: Some(1 << 26), ..state_input() }, Refusal::ClipUnavailable),
            (StateInput { wireframe: 1, ..state_input() }, Refusal::PolygonModeUnsupported),
            (StateInput { line_reset: false, ..line }, Refusal::LineWidthUnread),
            (StateInput { line_word: Some(17), ..line }, Refusal::LineWidthUnproven),
            (StateInput { samples: None, ..state_input() }, Refusal::SampleCountUnread),
            (StateInput { samples: Some([0, 2, 0x0602_0000, 1]), ..state_input() }, Refusal::SampleCountUnsupported),
            (StateInput { depth: Some([0x8000_0187, 0x2000_0181]), ..state_input() }, Refusal::SampleCountDiffers),
            (StateInput { mode: input.mode | 1 << 11, ..state_input() }, Refusal::DepthBiasUnproven),
            (StateInput { mode: input.mode | 1 << 12, ..state_input() }, Refusal::DepthBiasUnproven),
            (StateInput { controls: [0x0070_0367, 0], ..state_input() }, Refusal::StencilRefmaskUnread),
            (StateInput { controls: [0x0070_07ef, 0], ..state_input() }, Refusal::DepthBoundsEnabled),
            (StateInput { streamout_inactive: false, ..state_input() }, Refusal::StreamoutUnproven),
            (StateInput { clear_free: false, ..state_input() }, Refusal::ClearIntentUnread),
            (StateInput { db_render: Some(1), ..state_input() }, Refusal::ClearSubstitution),
        ] {
            assert_eq!(checked_state(&fixture).err(), Some(reason));
        }
        let width = StateInput { line_word: Some(LINE_WIDTH_RESET), ..line };
        let table = state_table(&width);
        let result = width.checked(&mut |key| table.iter().find(|(word, _)| *word == key)
            .map(|(_, value)| if key == Register(Ctx, 0x282) { value | (1 << 31) } else { *value }), &mut [0; 2]);
        assert_eq!(result.err(), Some(Refusal::LineWidthDiffers));
    }

    #[test]
    fn c2w_34_only_uses_the_raw_word_with_the_same_sealed_constructor() {
        let raster = RasterValue { mode: 0x40, cull: 1, bias: [0; 2] };
        let part = PassSlot { bind_rva: SPOT, valid: 1, depth: 1, extent: [1024, 768], ..Default::default() };
        let mut evidence = OpenEvidence { bind: None, raster_words: [Some(0x0100_0249); 3], depth_words: None };
        let walk = Walk { caller_rva: SPOT, values: OpenValues {
            pass: Ok(part), raster: [Ok(raster); 3],
            polygon: Ok(0), preset: Ok([0; 32]), ..Default::default()
        }, ..Default::default() };
        let run = Run { raster: Ok(raster), ..Default::default() };
        let input = StateInput::from_run(&walk, &run, 0x1000, &evidence, false, None).ok().unwrap();
        assert!(input.line_reset);
        assert_eq!(input.mode, 0x0100_0249);
        assert!(input.clip.is_none() && input.samples.is_none() && input.depth.is_none());
        assert_eq!(StateInput::from_run(&walk, &run, 0x1000, &evidence, true, None).err(), Some(Refusal::DiagTune));
        evidence.raster_words[2] = Some(0x0104_0249);
        assert_eq!(StateInput::from_run(&walk, &run, 0x1000, &evidence, false, None).err(), Some(Refusal::RasterModeUnread));
    }

    #[test]
    fn c2w_34_a_part_without_checked_state_refuses_before_the_rendering_claim() {
        let _whole = crate::mem::test_state::whole();
        let mut port = Rec::new();
        let mut local = Local::new();
        local.sh = vec![[None, None]; 2];
        local.runs = vec![sealed(0)];
        local.states = vec![Ok(PendingState::Sources(state_input()))];
        let globals = port.globals;
        let opened = local.claim_part(&mut port, TAG, FAMILY, 0..2, Box::new(Fake::new(false, Default::default())), globals, [true, false], true, || Ok(()));
        assert!(matches!(opened, Open::Refused(Refusal::WitnessAbsent)));
        assert_eq!(port.count("claim_rendering"), 0);
        assert_eq!(local.room[ROOM_WITNESS_READS], 3);
        assert_eq!(local.room[ROOM_WITNESS_DIFFERS], 0);
        assert_eq!(local.first_state_fault, witness_fault(0, Register(Uc, 0x242), Refusal::PrimitiveTypeUnread));
        assert_eq!(local.first_word_fault, witness_fault(2, Register(Uc, 0x242), Refusal::WitnessAbsent));
        assert_counted_open_refusal(&mut local, Refusal::WitnessAbsent);

        let first = state_input();
        let next = StateInput { boundary: 0x2000, ..state_input() };
        port.state_words.extend(state_table(&first).into_iter().map(|(key, value)| (first.boundary, key, value)));
        port.state_words.extend(state_table(&next).into_iter().map(|(key, value)| {
            (next.boundary, key, if key == Register(Ctx, 0x205) { value ^ 1 << 18 } else { value })
        }));
        let mut local = Local::new();
        local.states = vec![Ok(PendingState::Sources(first)), Ok(PendingState::Sources(next))];
        assert_eq!(local.hold_states(&mut port), Err(Refusal::RasterWitness));
        assert!(matches!(local.states[0], Ok(PendingState::Checked(_))));
        assert_eq!(local.room[ROOM_WITNESS_DIFFERS], 1);
        let score = c3::Score::new(1, c3::Mode::Native);
        score.fold(&mut local);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert_eq!(row(&out, "NPASS C2W_STATE_REFUSE "),
            "NPASS C2W_STATE_REFUSE label=N reason=raster_witness_differs field=ctx:0x205");
    }

    #[test]
    fn c2w_27_a_part_with_no_native_states_is_unchanged() {
        // The changes-nothing case: with no states (a part without a plan builds none) the opening reads no register,
        // makes no witness read, and behaves as before the State existed.
        let mut port = Rec::new();
        let (local, _) = open(3, &mut port, false);
        assert!(local.states.is_empty());
        // The only register reads are the plan's own root witnesses (two runs, two registers each), as before.
        assert_eq!(*port.reg_reads.borrow(), [0x90, 0x91, 0x90, 0x91]);
        assert_eq!(local.room[ROOM_WITNESS_READS], 4);
        assert_eq!(local.room[ROOM_WITNESS_DIFFERS], 0);
        assert_eq!(port.count("claim_rendering"), 1);
        // The claim's own witness cells are drained into the census after each claim and start empty.
        assert_eq!(counts::take_claim_witness(), [0, 0]);
        counts::note_claim_witness(true);
        counts::note_claim_witness(false);
        assert_eq!(counts::take_claim_witness(), [2, 1]);
        let _ = defer::release();
    }

    // ---- C2W.30: P3's sizing of a part from the seal's record --------------------------------------------------------------------

    fn header(hash: u64) -> PacketHeader {
        PacketHeader {
            entry: 0x1000 + hash, root_user: 0, pair_count: 0, pairs_matched: 0, hash, complete: true, instance: Some(0), wave: Some(32),
            inputs: None, colors: None, early: None, user_end_plus_one: std::num::NonZeroU8::new(1),
        }
    }

    fn run_of(vs: Option<u64>, ps: Option<u64>) -> Run {
        Run { stages: [Ok(vs.map(header)), Ok(ps.map(header))], ..Default::default() }
    }

    fn stage(descriptors: u16, dwords: u16, user_mask: u32) -> lowering::LoweredStage {
        lowering::LoweredStage {
            code_hash: 1, dwords, iface: lowering::SgprIface::Push { pc: 0 }, sgpr_binding: 0, user_count: 3, user_mask, words: Box::default(), pointers: Box::default(),
            resources: Box::default(), descriptors, write_slots: Some(0), bound_slots: Some(0), base_instance: None,
            stores: Some(StoreKinds(0)), sgpr_words: Box::default(), reads: 0,
        }
    }

    fn fixture_writes(vertex: u64, pixel: u64) -> lowering::PairWrites {
        lowering::PairWrites { write_bits: [vertex, pixel, 0, 0, 0, 0], no_address_stores: [true; 2] }
    }

    /// A pair of three descriptors (the SGPR descriptor and two bindings) and 31 dwords in its vertex stage, and two descriptors and
    /// 9 dwords in its pixel stage.
    fn lowered() -> lowering::Lowered {
        lowering::Lowered {
            vertex: stage(3, 31, 0b011), pixel: Some((stage(2, 9, 0), 0x40)), writes_resource: false,
            writes: Some(fixture_writes(0, 0)),
        }
    }

    fn receipt(slot: u16, version: u16) -> StageReceipt {
        StageReceipt { address_slot: slot, version_index: std::num::NonZeroU16::new(version).unwrap() }
    }

    fn pair(vs: u64, ps: Option<u64>) -> store_client::SealedPair {
        store_client::SealedPair {
            handle: vs as u16, vs: receipt(vs as u16, 1), ps: ps.map(|ps| receipt(ps as u16, 2)), ps_word: 0x40,
        }
    }

    /// `seal_need_with` over `runs` with every pair resolving to `lowered()`; the number of resolves.
    fn seal_of(runs: &[Run], lowered: &lowering::Lowered) -> (SealNeed, usize) {
        let mut out = SealNeed::NONE;
        let mut calls = 0;
        seal_need_with(&mut out, runs.iter(), &mut |vs, ps| {
            calls += 1;
            Ok((pair(vs.hash, ps.map(|ps| ps.hash)), lowered))
        });
        (out, calls)
    }

    #[test]
    fn seal_need_sums_runs_and_splits_segments() {
        let low = lowered();
        // Three runs of one pair: one resolve, one segment, D = 3 * (3 + 2), SGPR = 3 * (31 + 9).
        let a = run_of(Some(1), Some(2));
        let (need, calls) = seal_of(&[a, a, a], &low);
        assert_eq!((need.status, calls, need.count), (Ok(()), 1, 1));
        assert_eq!((need.runs, need.descriptors, need.sgpr_dwords), (3, 15, 120));
        assert_eq!(need.segments[0].map(|segment| segment.first_run), Some(0));
        assert!(need.segments[1].is_none());
        // A pair that returns after another is a new segment each time (the last run's pair only is remembered).
        let b = run_of(Some(3), None);
        let (need, calls) = seal_of(&[a, b, a], &low);
        assert_eq!((need.status, calls, need.count), (Ok(()), 3, 3));
        assert_eq!([0, 1, 2].map(|i| need.segments[i].unwrap().first_run), [0, 1, 2]);
        // A different pixel stage with the same vertex stage is a different pair.
        let (need, calls) = seal_of(&[run_of(Some(1), Some(2)), run_of(Some(1), Some(4))], &low);
        assert_eq!((need.status, calls), (Ok(()), 2));
        // Four segments fit, a fifth is `pair_ways_full` and is not resolved.
        let runs: Vec<Run> = (1..=5).map(|vs| run_of(Some(vs), Some(9))).collect();
        let (need, calls) = seal_of(&runs[..4], &low);
        assert_eq!((need.status, calls, need.count), (Ok(()), 4, 4));
        let (need, calls) = seal_of(&runs, &low);
        assert_eq!((need.status, calls), (Err(Refusal::PairWaysFull), 4));
        // An unread VS header is `store_unformed`, and no run after it is read or resolved.
        let unread = Run { stages: [Err(Gap::Read), Ok(None)], ..Default::default() };
        let (need, calls) = seal_of(&[a, unread, b], &low);
        assert_eq!((need.status, calls), (Err(Refusal::StoreUnformed), 1));
        // An absent VS and an unread PS are too.
        let no_vs = run_of(None, Some(2));
        let bad_ps = Run { stages: [Ok(Some(header(1))), Err(Gap::Read)], ..Default::default() };
        let (need, calls) = seal_of(&[no_vs], &low);
        assert_eq!((need.status, calls), (Err(Refusal::StoreUnformed), 0));
        assert_eq!(seal_of(&[bad_ps], &low).0.status, Err(Refusal::StoreUnformed));
        // A walk with no run has nothing to size.
        assert_eq!(seal_of(&[], &low).0.status, Err(Refusal::StoreUnformed));
        // The resolve's own refusal stops the walk by name.
        let mut out = SealNeed::NONE;
        seal_need_with(&mut out, [a, b].iter(), &mut |_, _| Err(Refusal::StoreMiss));
        assert_eq!(out.status, Err(Refusal::StoreMiss));
    }

    #[test]
    fn need_refuses_by_name_in_order() {
        let low = lowered();
        let a = run_of(Some(1), Some(2));
        let heads = |receipt: StageReceipt| Some(receipt.version_index.get());
        // NONE (unarmed, legacy, store off): the room is unknown.
        assert_eq!(need_with(&SealNeed::NONE, &heads), Err(Refusal::RoomUnknownP3));
        // A refused seal refuses by the seal's own reason, before any head is read.
        let mut refused = seal_of(&[a], &low).0;
        refused.status = Err(Refusal::StoreMiss);
        assert_eq!(need_with(&refused, &|_| panic!("head read")), Err(Refusal::StoreMiss));
        // A good seal: three run openers, each with state and five descriptors.
        let good = seal_of(&[a, a, a], &low).0;
        let need = need_with(&good, &heads).unwrap();
        assert_eq!(need, Need { words: part::words_known(0) + 3 * (lowering::run_words(lowering::MAX_BIND_SLOTS, 5, true) + lowering::STATE_WORDS_MAX), sgpr_dwords: 120 });
        // The SGPR cap is the walk's ring: exactly the cap passes, one dword more is `sgpr_room_short`, before any head is read.
        let cap = (ring::RING_BYTES / 4) as u32;
        let mut big = good;
        big.sgpr_dwords = cap;
        assert!(need_with(&big, &heads).is_ok());
        big.sgpr_dwords = cap + 1;
        assert_eq!(need_with(&big, &|_| panic!("head read")), Err(Refusal::SgprRoomShort));
        // A receipt head that moved: the pair's headers changed.
        assert_eq!(need_with(&good, &|receipt| Some(receipt.version_index.get() - 1)), Err(Refusal::HeaderChanged));
        assert_eq!(need_with(&good, &|_| None), Err(Refusal::HeaderChanged));
        // Only the pixel head moved: still refused.
        assert_eq!(need_with(&good, &|receipt| Some(receipt.version_index.get() - u16::from(receipt.version_index.get() == 2))),
            Err(Refusal::HeaderChanged));
        // A count too large for the word arithmetic must keep the need out of the arena.
        assert_eq!(need_words(usize::MAX, u32::MAX), usize::MAX);
    }

    #[test]
    fn need_covers_state_and_binding_for_many_single_member_runs() {
        let runs = 64;
        let run = run_of(Some(1), Some(2));
        let seal = seal_of(&[run; 64], &lowered()).0;
        assert_eq!(seal.runs as usize, runs);
        // Even two bind slots can overrun the old allowance. The new bound covers all
        // five slots that DeferSink can bind and all five state words for each opener.
        let old = part::words_known(runs) + runs * 5 * lowering::DESCRIPTOR_WORDS;
        assert!(old < runs * (lowering::run_words(2, 5, true) + lowering::STATE_WORDS_MAX));
        let need = need_with(&seal, &heads_ok).unwrap();
        assert_eq!(need.words, part::words_known(0) + runs * (lowering::bind_words(lowering::MAX_BIND_SLOTS) + 5 * 11 + 1 + 5));
        let plan = P3Plan::from_parts(0, runs, &seal, need, Vec::new(), OK);
        assert_eq!(plan.words_left(runs), need.words);
        assert_eq!(plan.words_left(runs - 1), need.words - (lowering::bind_words(lowering::MAX_BIND_SLOTS) + 1 + 5));
        assert_eq!(plan.words_left(0), 0);
        assert!(with_emit(&PartGate::Off, P7_EMIT, |_| panic!("emit unavailable")).is_none());
    }

    #[test]
    fn room_rows_count_the_need_and_stay_unavailable_without_one() {
        let _whole = crate::mem::test_state::whole();
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut local = Local::new();
        // No sealed record: the room is unknown, outside a game unheld, and the rows read as before C2W.30.
        assert_eq!(need_with(&SealNeed::NONE, &|_| None), Err(Refusal::RoomUnknownP3));
        assert_eq!(local.room_decision(3, NO_NEED), Refusal::Unheld);
        score.fold(&local);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert!(row(&out, "NPASS C2W_ROOM ").contains(" words_need=unavailable:p3_plan "));
        assert_eq!(row(&out, "NPASS C2W_NEED "),
            "NPASS C2W_NEED label=N view=6 seal_walks=0 seal_ok=0 seal_ns=0 need_known=0 fits=0 need_refused=0 words_need_max=0 sgpr_need_max=0 seal_ns_per_walk=0");
        // A known need: counted with its largest words and dwords, a fit and a refused need apart.
        let mut local = Local::new();
        let need = |words, sgpr_dwords| Ok(Need { words, sgpr_dwords });
        assert_eq!(local.room_decision(3, need(500, 40)), Refusal::Unheld);
        local.note_room(Err(Refusal::EmitMissing), 3);
        local.note_room(Err(Refusal::EmitMissing), 4);
        local.note_room(Err(Refusal::StoreMiss), 5);
        local.note_need(need(900, 7));
        local.note_need(Err(Refusal::StoreMiss));
        let score = c3::Score::new(1, c3::Mode::Native);
        score.fold(&local);
        out.clear();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        assert!(row(&out, "NPASS C2W_ROOM ").contains(" unheld=1 room_short=0 room_unknown_p3=0 "));
        assert!(row(&out, "NPASS C2W_ROOM ").contains(" words_need=900 "));
        assert_eq!(row(&out, "NPASS C2W_NEED "),
            "NPASS C2W_NEED label=N view=6 seal_walks=0 seal_ok=0 seal_ns=0 need_known=2 fits=2 need_refused=1 words_need_max=900 sgpr_need_max=40 seal_ns_per_walk=0");
    }

    #[test]
    fn c2w35_preflight_reads_every_word_against_the_seal() {
        let expected = [0xc001_6900, 0x200, 0, 0xc000_2f00, 3u32];
        let check = |changed: Option<(usize, u32)>, unread: bool| {
            let mut current = expected;
            if let Some((index, value)) = changed { current[index] = value; }
            let read = |at: u64, bytes: &mut [u8]| {
                if unread || at != 0x1000 || bytes.len() != current.len() * 4 { return None; }
                for (out, word) in bytes.chunks_exact_mut(4).zip(current) { out.copy_from_slice(&word.to_le_bytes()); }
                Some(())
            };
            compare_span_words(&Memory::fixture(&read), 0x1000, &expected)
        };
        assert_eq!(check(None, false), Ok(()));
        assert_eq!(check(Some((2, 1)), false), Err(Refusal::SpanStateDiffers));
        assert_eq!(check(Some((1, 0x10200)), false), Err(Refusal::SpanStateDiffers));
        assert_eq!(check(None, true), Err(Refusal::SpanStateUnread));
    }

    #[test]
    fn c2w35_counts_absent_equal_and_different_reads_once() {
        let mut tally = [0; 2];
        let mut attempts = 0;
        for (value, expected) in [(None, WordComparison::Absent), (Some(0), WordComparison::Equal), (Some(1), WordComparison::Different(1))] {
            let seen = compare_word(0, || { attempts += 1; value }, &mut tally);
            assert!(seen == expected);
        }
        assert_eq!(attempts, 3);
        assert_eq!(tally, [3, 1]);
    }

    #[test]
    fn c2w_36_gates_both_constructors_and_keeps_the_live_emitter_lazy() {
        use crate::gpu::native_pass::direct::store::{kinds::{GLOBAL_VADDR, VERSION}, startup::P7_STORE_MAGIC};

        let pool = Pool::new();
        let walk = Walk::default();
        let part = Part { tag: TAG, walk: &walk, view: pool.view(&walk), ordinals: 0..1 };
        let seal = p3_seal(&[(0, 0, None)]);
        let record = SealRecord {
            need: seal,
            packets: span::PacketSeal::new(generation(&walk), 0, 4, vec![2 << 30]).map(Arc::new),
            ..SealRecord::default()
        };
        let need = Need { words: 6, sgpr_dwords: 2 };
        let emit: WrapEmit = |plan| Box::new(P3Fake::new(plan));
        let clean = NativeStore::p7_fixture_lowering(0, VERSION);
        let accepted = NativeStore::p7_fixture(true, P7_STORE_MAGIC, vec![Ok(clean.clone())]);
        let broken = NativeStore::p7_fixture(false, P7_STORE_MAGIC, vec![Ok(clean.clone())]);
        let outdated = [b"DSA7B001", b"DSA7B002", b"DSA7B003", b"DSA7B004"]
            .map(|magic| NativeStore::p7_fixture(true, magic, vec![Ok(clean.clone())]));
        let old_facts = NativeStore::p7_fixture_lowering(0, VERSION + 1);
        let unfounded = NativeStore::p7_fixture(true, P7_STORE_MAGIC, vec![Ok(old_facts.clone())]);
        let mut slots_only = NativeStore::p7_fixture_lowering(GLOBAL_VADDR, VERSION);
        slots_only.vertex.write_slots = Some(0);
        slots_only.writes_resource = false;
        let slots_only = NativeStore::p7_fixture(true, P7_STORE_MAGIC, vec![Ok(slots_only)]);
        let mixed = NativeStore::p7_fixture(true, P7_STORE_MAGIC, vec![Ok(old_facts), Ok(NativeStore::p7_fixture_lowering(0, VERSION))]);
        let gate = |store, record: &SealRecord| part_gate(&part, Some(Ok(())),
            || store_gate(store, |store| seal_gate(store, record, &walk)));

        let allowed = gate(Some(&accepted), &record);
        assert!(matches!(allowed, PartGate::Allowed(..)));
        assert!(plan_for(&allowed, &seal, need, Some(emit)).is_some());
        let mut builds = 0;
        assert!(with_emit(&allowed, Some(emit), |part| {
            builds += 1;
            P3Plan::new(part, &seal, need)
        }).is_some());
        assert_eq!(builds, 1);
        assert!(plan_for(&allowed, &seal, need, P7_EMIT).is_none());
        assert!(with_emit(&allowed, P7_EMIT, |_| panic!("missing emitter built P3")).is_none());

        let failed_need = |need| SealRecord { need: SealNeed { status: Err(Refusal::StoreMiss), ..need }, ..record.clone() };
        let cases = [
            (gate(None, &record), GateRefusal::StoreAbsent),
            (gate(Some(&broken), &record), GateRefusal::StoreIncompatible),
            (gate(Some(&unfounded), &record), GateRefusal::P3a19Missing),
            (gate(Some(&slots_only), &record), GateRefusal::P3a19Missing),
            (gate(Some(&mixed), &record), GateRefusal::P3a19Missing),
            (gate(Some(&accepted), &failed_need(SealNeed::NONE)), GateRefusal::SealUnavailable),
            (gate(Some(&accepted), &failed_need(seal)), GateRefusal::SealUnavailable),
            (gate(Some(&accepted), &SealRecord::default()), GateRefusal::SealUnavailable),
        ];
        for (gate, reason) in cases {
            assert!(matches!(gate, PartGate::Refused(found) if found == reason));
            assert!(plan_for(&gate, &seal, need, Some(emit)).is_none());
            assert!(with_emit(&gate, Some(emit), |_| panic!("refused gate built P3")).is_none());
        }
        for store in &outdated {
            assert!(matches!(gate(Some(store), &record), PartGate::Refused(GateRefusal::StoreIncompatible)));
        }
        let off = part_gate(&part, None, || panic!("off gate read store"));
        assert!(plan_for(&off, &seal, need, Some(emit)).is_none());
        assert!(with_emit(&off, Some(emit), |_| panic!("off gate built P3")).is_none());
    }

    #[test]
    fn c2w_36_address_store_with_no_binding_bits_is_refused_before_open() {
        use crate::gpu::native_pass::direct::store::{kinds::{GLOBAL_VADDR, VERSION}, startup::P7_STORE_MAGIC};

        fn lowered(handle: u16) -> Option<Result<&'static lowering::Lowered, Refusal>> {
            static PAIRS: OnceLock<[lowering::Lowered; 2]> = OnceLock::new();
            PAIRS.get_or_init(|| [0, GLOBAL_VADDR].map(|mask| NativeStore::p7_fixture_lowering(mask, VERSION)))
                .get(usize::from(handle)).map(Ok)
        }

        let store = NativeStore::p7_fixture(true, P7_STORE_MAGIC, (0..2).map(|handle| lowered(handle).unwrap().cloned()).collect());
        let pool = Pool::new();
        let walk = Walk::default();
        let part = Part { tag: TAG, walk: &walk, view: pool.view(&walk), ordinals: 0..1 };
        let src = Source { lowered, ..OK };
        for handle in 0..2 {
            let writes = handle != 0;
            let pair = lowered(handle).unwrap().unwrap();
            let facts = pair.writes.unwrap();
            assert_eq!(facts.write_bits, [0; lowering::WRITE_STAGES]);
            assert_eq!(facts.no_address_stores, [!writes, true]);
            let seal = p3_seal(&[(0, handle, None)]);
            let gate = part_gate(&part, Some(Ok(())), || store_gate(Some(&store), |store| {
                store.p7_compatible_handle(handle).then_some(()).ok_or(GateRefusal::P3a19Missing)
            }));
            let emit: WrapEmit = |plan| Box::new(P3Fake::new(plan));
            let plan = with_emit(&gate, Some(emit), |_| p3_plan(0, 1, &seal, 6, src)).unwrap();
            assert_eq!(plan.writes_resource(), writes);
            if writes {
                let mut local = Local::new();
                let result = local.claim_part(&mut Never, TAG, FAMILY, 0..1, plan, ShGlobals::default(), [true, false], true, || Ok(()));
                assert!(matches!(result, Open::Refused(Refusal::StageWrites)));
                assert_counted_open_refusal(&mut local, Refusal::StageWrites);
            }
        }
    }

    #[test]
    fn c2w_36_gate_fold_counts_the_first_routing_refusal_once() {
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut local = Local::new();
        let pool = Pool::new();
        let walk = Walk::default();
        let part = Part { tag: TAG, walk: &walk, view: pool.view(&walk), ordinals: 0..1 };
        let hint = DrawHint { slot: TAG.slot, serial: TAG.serial, member: 0, epoch: 1, owner: 0, handle: 0 };
        let early = old_gate(seal_route(c3::Mode::ForcedOld, true)).unwrap();
        assert_eq!(early, GateRefusal::ForcedOld);
        assert_eq!(old_gate(seal_route(c3::Mode::Native, true)), Some(GateRefusal::Legacy));
        let fault = old_gate(seal_route(c3::Mode::DepthWritesOff, false));
        assert_eq!(gate_route(fault, true, false, true), Ok(()));
        assert_eq!(gate_route(Some(early), false, true, false), Err(GateRefusal::ForcedOld));
        assert_eq!(gate_route(Some(GateRefusal::Legacy), false, true, false), Err(GateRefusal::Legacy));
        assert_eq!(gate_route(None, false, true, false), Err(GateRefusal::MainCp));
        assert_eq!(gate_route(None, true, true, false), Err(GateRefusal::ComparisonOnly));
        assert_eq!(gate_route(None, true, false, false), Err(GateRefusal::SealUnavailable));
        for member in 0..2 {
            if !local.note_existing(DrawHint { member, ..hint }) {
                let gate = part_gate(&part, Some(Err(early)), || panic!("old route read store"));
                local.note_gate(&gate);
                local.decision = Some((TAG, member, None, false));
            }
        }
        score.fold(&local);
        let mut out = String::new();
        score.opening.render_gate(&mut out, "U", Some(6));
        assert_eq!(row(&out, "NPASS C2W_GATE "), "NPASS C2W_GATE label=U view=6 requested=1 allowed=0 blocked=1");
        let expected: Vec<_> = GateRefusal::NAMES.into_iter().enumerate().map(|(i, reason)|
            format!("NPASS C2W_GATE_REFUSE label=U view=6 reason={reason} parts={}", usize::from(i == 0))).collect();
        assert_eq!(out.lines().skip(1).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn off_rows_match_c2w_32() {
        let _quiet = super::whole::quiet();
        let mut out = String::new();
        for (label, mode) in [("N", c3::Mode::Native), ("F", c3::Mode::DepthWritesOff)] {
            let score = c3::Score::new(1, mode);
            render(&mut out, label, Some(6), 32, 1.0, Some(&score));
            score.opening.c3_refusals(&mut out, label);
        }
        let mut old_rows = String::new();
        let mut new_rows = 0;
        let mut packet_rows = 0;
        let mut gate_rows = 0;
        for line in out.lines() {
            if ["NPASS C2W_OPEN ", "NPASS C2W_OPEN_REFUSE ", "NPASS C2W_HOLD "].iter().any(|prefix| line.starts_with(prefix)) {
                continue;
            }
            if line.starts_with("NPASS C2W_GATE ") || line.starts_with("NPASS C2W_GATE_REFUSE ") {
                assert!(line.ends_with("requested=0 allowed=0 blocked=0") || line.ends_with(" parts=0"));
                gate_rows += 1;
                continue;
            }
            if line.starts_with("NPASS C2W_PACKET_REFUSE ") {
                assert!(line.ends_with(" parts=0 members_old=0"));
                packet_rows += 1;
                continue;
            }
            if line.starts_with("NPASS C2_REFUSE ") && C2W_35_REFUSALS.iter().chain(C2W_38_REFUSALS).chain(C2W_B5_REFUSALS).any(|reason| line.contains(&format!(" reason={} ", reason.name()))) {
                assert!(line.ends_with(" parts=0 members=0 start_parts=0 start_members=0 first_rva=0x0"));
                new_rows += 1;
                continue;
            }
            if line.starts_with("NPASS C2_REFUSE ") && line.contains(" reason=cpu_args_unproven ") { continue; }
            if line.starts_with("NPASS C2_REFUSE ") && line.contains(" field=") {
                let reason = c2w_34_refusals().iter().find(|reason| line.contains(&format!(" reason={} ", reason.name()))).unwrap();
                assert!(line.ends_with(&format!("parts=0 members=0 start_parts=0 start_members=0 first_rva=0x0 field={}", state_refusal_field(*reason).unwrap())));
                new_rows += 1;
                continue;
            }
            let line = if line.starts_with("NPASS C2W_NEED ") {
                line.strip_suffix(" seal_ns_per_walk=0").unwrap()
            } else { line };
            old_rows.push_str(line);
            old_rows.push('\n');
        }
        // FNV-1a of the same two rendered windows at ec84e775.
        let hash = old_rows.bytes().fold(0xcbf29ce484222325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        });
        assert_eq!(hash, 0x3db27b9b661dc0cd);
        assert_eq!(new_rows, 2 * (c2w_34_refusals().len() + C2W_35_REFUSALS.len() + C2W_38_REFUSALS.len() + C2W_B5_REFUSALS.len()));
        assert_eq!(packet_rows, 4);
        assert_eq!(gate_rows, 2 * (GateRefusal::NAMES.len() + 1));
    }

    #[test]
    fn need_row_reports_seal_average_in_both_modes() {
        for label in ["N", "F"] {
            let mut out = String::new();
            Totals::new().render_need(&mut out, label, Some(6), 10_000_000, [4, 3, 42]);
            assert_eq!(out, format!("NPASS C2W_NEED label={label} view=6 seal_walks=4 seal_ok=3 seal_ns=4200 need_known=0 fits=0 need_refused=0 words_need_max=0 sgpr_need_max=0 seal_ns_per_walk=1050\n"));
        }
    }

    #[test]
    fn part_writes_equals_from_preset() {
        let preset = |dctl: u32, sctl: u32| {
            let mut bytes = [0u8; 32];
            bytes[4..8].copy_from_slice(&dctl.to_le_bytes());
            bytes[12..16].copy_from_slice(&sctl.to_le_bytes());
            bytes
        };
        for dctl in [0u32, 1, 2, 3, 6, 7, 0x2, 0x0070_07e7, 0x0000_0016, 0x0000_0006] {
            for sctl in [0u32, 0x0001_0101, 0x00ff_ffff] {
                let walk = Walk { values: OpenValues { preset: Ok(preset(dctl, sctl)), ..Default::default() }, ..Default::default() };
                let want = PresetWrites::from_preset(&preset(dctl, sctl)).map(|writes| [writes.z_write, writes.s_write]).ok_or(Refusal::PresetUnavailable);
                assert_eq!(part_writes(&walk, c3::Mode::Native), want, "{dctl:#x} {sctl:#x}");
                // The old arm of the same decode: the preset's marks (`z_enable && z_write_bit`, `stencil_enable`).
                if let Ok(decoded) = crate::gpu::native_pass::direct::preset::decode_depth_stencil(&preset(dctl, sctl)) {
                    assert_eq!(want, Ok([decoded.z_enable && decoded.z_write_bit, decoded.stencil_enable]));
                }
                // Mode F is the claim's alone: no writes.
                assert_eq!(part_writes(&walk, c3::Mode::DepthWritesOff), Ok([false; 2]));
            }
        }
        let unread = Walk::default();
        assert_eq!(part_writes(&unread, c3::Mode::Native), Err(Refusal::PresetUnavailable));
        assert_eq!(part_writes(&unread, c3::Mode::DepthWritesOff), Ok([false; 2]));
        let unmapped = Walk { values: OpenValues { preset: Ok(preset(1, 2)), ..Default::default() }, ..Default::default() };
        assert_eq!(PresetWrites::from_preset(&preset(1, 2)), None);
        assert_eq!(part_writes(&unmapped, c3::Mode::Native), Err(Refusal::PresetUnavailable));
        let member = ShMember { record: [10, 4, 0, 0, 0], rec_addr: 0x10_0000_1000, index: (0x10_0000_2000, 100, 16), inst_loc: 0x90 };
        let mut local = Local::new();
        let mut port = Rec::new();
        let plan = Box::new(Fake::new(false, Default::default()));
        let route = local.open_native(&mut port, TAG, FAMILY, 0..1, |_| Ok(member), None, Some(plan),
            NO_P3, || part_writes(&unmapped, c3::Mode::Native), true);
        let Open::Refused(reason) = route else { panic!("preset accepted") };
        assert_eq!(reason, Refusal::PresetUnavailable);
        assert_eq!(port.log, ["sh_globals"]);
        assert_counted_open_refusal(&mut local, reason);
    }

    // ---- C2W.31: P3's plan from the seal's record --------------------------------------------------------------------------------

    fn no_facts(_: usize) -> Result<ProgramFacts, Refusal> { Ok(ProgramFacts::UNKNOWN) }
    /// P3 gives the open step nothing: the need is unknown and so are the programs' facts (every part in game until the seal saves a record).
    const NO_P3: SealView<'static> = SealView { need: NO_NEED, facts: &no_facts, colours: &|| Ok(()) };

    /// Lowerings by handle: 0 a vertex stage whose only user word is the instance word, 1 one that also needs the root pair, 2 the first
    /// with a pixel stage, 3 and 4 with write slots. User masks 0b011, 0b111, 0b011.
    static LOWS: std::sync::OnceLock<[lowering::Lowered; 5]> = std::sync::OnceLock::new();

    fn fixture_lowered(handle: u16) -> Option<Result<&'static lowering::Lowered, Refusal>> {
        let vertex = |user_count: u8, user_mask: u32| {
            let mut stage = stage(0, 4, user_mask);
            stage.user_count = user_count;
            stage
        };
        let buffer_stores = Some(StoreKinds(BUFFER_STORE));
        let no_writes = Some(fixture_writes(0, 0));
        let lows = LOWS.get_or_init(|| [
            lowering::Lowered { vertex: vertex(1, 0b011), pixel: None, writes_resource: false, writes: no_writes },
            lowering::Lowered { vertex: vertex(2, 0b111), pixel: None, writes_resource: false, writes: no_writes },
            lowering::Lowered {
                vertex: vertex(1, 0b011), pixel: Some((stage(0, 4, 0), 0x40)), writes_resource: false, writes: no_writes,
            },
            // 3 writes slots 0 and 2 in the vertex stage and slot 1 in the pixel stage; 4 has a vertex stage with unknown write slots.
            lowering::Lowered {
                vertex: lowering::LoweredStage {
                    write_slots: Some(0b101), bound_slots: Some(0b101), stores: buffer_stores, ..vertex(1, 0b011)
                },
                pixel: Some((lowering::LoweredStage {
                    write_slots: Some(0b10), bound_slots: Some(0b10), stores: buffer_stores, ..stage(0, 4, 0)
                }, 0x40)),
                writes_resource: true, writes: Some(fixture_writes(0b101, 0b10)),
            },
            lowering::Lowered {
                vertex: lowering::LoweredStage {
                    write_slots: None, bound_slots: None, stores: buffer_stores, ..vertex(1, 0b011)
                },
                pixel: None, writes_resource: true, writes: None,
            },
        ]);
        lows.get(usize::from(handle)).map(Ok)
    }

    fn heads_ok(receipt: StageReceipt) -> Option<u16> { Some(receipt.version_index.get()) }
    fn heads_moved(_: StageReceipt) -> Option<u16> { None }
    fn cpu_args_false() -> Option<bool> { Some(false) }

    const OK: Source = Source { lowered: fixture_lowered, head: heads_ok, cpu_args: cpu_args_false, program: store_client::program_stamp };

    /// A vertex stage header of `user_count` user words and its instance location. Its entry is 0x1007.
    fn vs_header(user_count: u8, instance: u32) -> PacketHeader {
        PacketHeader { instance: Some(instance), user_end_plus_one: std::num::NonZeroU8::new(user_count + 1), ..header(7) }
    }

    /// The seal's record of a walk: `(first run, handle, the pixel stage's registered word when there is one)` for each segment.
    fn p3_seal(segments: &[(u32, u16, Option<u32>)]) -> SealNeed {
        let mut seal = SealNeed { status: Ok(()), count: segments.len() as u8, ..SealNeed::NONE };
        for (slot, &(first_run, handle, ps_word)) in seal.segments.iter_mut().zip(segments) {
            let pair = store_client::SealedPair {
                handle, vs: receipt(1, 1), ps: ps_word.map(|_| receipt(2, 2)), ps_word: ps_word.unwrap_or(0),
            };
            *slot = Some(Segment { first_run, pair });
        }
        seal
    }

    /// A sealed run: the run `at` of the walk, whose first member in the part is `first`.
    fn p3_run(first: usize, at: u32, vs: PacketHeader, ps: Option<PacketHeader>, guards: [Guard; 2]) -> SealedRun {
        let root = Root { address: 0x4200, words: ROOT_WORDS, guards, selection: Ok(1 << 1), destinations: [Some(1), Some(2)] };
        SealedRun { run: Some(at), ..SealedRun::new(first, &Run { root: Ok(root), stages: [Ok(Some(vs)), Ok(ps)], instance: vs.instance.ok_or(Gap::Read), ..Default::default() }) }
    }

    const CONSUMED: [Guard; 2] = [Guard::Consumed, Guard::NotConsumed];

    fn p3_plan(start: usize, members: usize, seal: &SealNeed, words: usize, src: Source) -> P3Plan {
        let facts = vec![(start, facts_with(seal, 0, Some(0x8C), &src))];
        P3Plan::from_parts(start, members, seal, Need { words, sgpr_dwords: 0 }, facts, src)
    }

    #[test]
    fn seal_facts_follow_the_lowering() {
        let seal = p3_seal(&[(0, 0, None), (2, 1, None)]);
        // The witness permits the comparison to continue. Only the sealed user mask supplies a fact.
        let facts = |run, location| facts_with(&seal, run, location, &OK).unwrap();
        assert_eq!(facts(0, Some(0x8E)), ProgramFacts { cpu_args: None, uses_base_word: Some(false) });
        assert_eq!(facts(1, Some(0x8E)).uses_base_word, Some(false));
        assert_eq!(facts(2, Some(0x8E)).uses_base_word, Some(true));
        for location in [None, Some(0), Some(0x8C + 32)] {
            assert_eq!(facts(0, location), ProgramFacts::UNKNOWN);
        }
        let no_read = Source { cpu_args: || panic!("witness read without a seal"), ..OK };
        assert_eq!(facts_with(&SealNeed::NONE, 0, Some(0x8E), &no_read), Ok(ProgramFacts::UNKNOWN));
        let refused = SealNeed { status: Err(Refusal::StoreMiss), ..seal };
        assert_eq!(facts_with(&refused, 0, Some(0x8E), &no_read), Ok(ProgramFacts::UNKNOWN));
        assert_eq!(facts_with(&p3_seal(&[(3, 0, None)]), 2, Some(0x8E), &no_read), Err(Refusal::StoreMiss));
        assert_eq!(facts_with(&p3_seal(&[(0, 9, None)]), 0, Some(0x8E), &no_read), Err(Refusal::StoreMiss));
    }

    #[test]
    fn cpu_args_witness_refuses_by_name_before_the_room_step() {
        let seal = p3_seal(&[(0, 0, None)]);
        let member = ShMember { record: [10, 4, 0, 0, 5], rec_addr: 0x10_0000_1000, index: (0x10_0000_2000, 100, 16), inst_loc: 0x90 };
        let globals = ShGlobals { card_path: true, core2_ind: true, fe2_on: true, exec_enabled: true, draw_parameters: true, ..Default::default() };
        let cases: [(fn() -> Option<bool>, Refusal); 3] = [
            (|| Some(true), Refusal::CpuArgsUnproven),
            (|| None, Refusal::CpuArgsUnproven),
            (cpu_args_false, Refusal::ShActionUnknown),
        ];
        for (cpu_args, expected) in cases {
            let src = Source { cpu_args, ..OK };
            let from_seal = |_: usize| facts_with(&seal, 0, Some(0x90), &src);
            let mut local = Local::new();
            let mut port = Rec::new();
            port.globals = globals;
            let route = local.open_native(&mut port, TAG, FAMILY, 0..1, |_| Ok(member), None, None,
                SealView { need: NO_NEED, facts: &from_seal, colours: &|| Ok(()) }, || panic!("preset read"), true);
            assert!(matches!(route, Open::Refused(reason) if reason == expected));
            assert_eq!(port.log, ["sh_globals"]);
            assert_eq!(local.room[ROOM_PARTS], 0);
            if expected == Refusal::CpuArgsUnproven { assert_counted_open_refusal(&mut local, expected); }
            let plan = p3_plan(0, 1, &seal, 6, src);
            let route = local.open_native(&mut port, TAG, FAMILY, 0..1, |_| Ok(member), None,
                Some(Box::new(P3Fake::new(plan))), NO_P3, || panic!("preset read"), true);
            assert!(matches!(route, Open::Refused(reason) if reason == expected));
        }
    }

    fn assert_counted_open_refusal(local: &mut Local, reason: Refusal) {
        let pool = Pool::new();
        let walk = Walk::default();
        let part = Part { tag: TAG, walk: &walk, view: pool.view(&walk), ordinals: 0..1 };
        local.refuse(&part, reason, true);
        let score = c3::Score::new(1, c3::Mode::Native);
        score.fold(local);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        let name = reason.name();
        let prefix = format!("NPASS C2_REFUSE label=N phase=open reason={name} ");
        let field = state_refusal_field(reason).map_or_else(String::new, |field| format!(" field={field}"));
        assert_eq!(row(&out, &prefix), format!("{prefix}parts=1 members=1 start_parts=1 start_members=1 first_rva=0x0{field}"));
    }

    /// P3's half of a plan with the fake's emit: the plan the in-game path will have once P7 exists.
    struct P3Fake { p3: P3Plan, fake: Fake }

    impl P3Fake {
        fn new(p3: P3Plan) -> Self { Self { p3, fake: Fake::new(false, Default::default()) } }
    }

    impl Plan for P3Fake {
        fn words(&self) -> usize { self.p3.words() }
        fn facts(&self, ordinal: usize) -> Result<ProgramFacts, Refusal> { self.p3.facts(ordinal) }
        fn writes_resource(&self) -> bool { self.p3.writes_resource() }
        fn uses(&self) -> NativeUses<'_> { self.fake.uses() }
        fn handles(&self) -> u64 { self.fake.handles() }
        fn words_left(&self, left: usize) -> usize { self.fake.words_left(left) }
        fn open(&mut self, runs: &[SealedRun], sh: &[ShAction], starts: &[u32],
            witness: &mut dyn FnMut(crate::gpu::cp::Space, u32, u32) -> bool) -> Result<(), Refusal> {
            self.p3.open(runs, sh, starts, witness)?;
            self.fake.firsts = runs.iter().map(|run| run.first).collect();
            self.fake.members = sh.len();
            Ok(())
        }
        fn emit(&mut self, cb: ash::vk::CommandBuffer, ordinal: usize, draw: Draw, price: &mut C2Price) { self.fake.emit(cb, ordinal, draw, price) }
        fn closed(&mut self) { self.fake.closed() }
    }

    #[test]
    fn c2w_38_a_final_run_rsrc2_mismatch_leaves_all_members_unclaimed() {
        use crate::gpu::cp::Space::Sh;
        fn program(header: PacketHeader, _: StageReceipt) -> Option<store_client::ProgramStamp> {
            Some(store_client::ProgramStamp { entry: header.entry, sh: [(0xc8, 16), (0xc9, 0), (0x8b, 2)],
                ctx: [(0, 0); 5], ctx_len: 0 })
        }
        let seal = p3_seal(&[(0, 0, None)]);
        let src = Source { program, ..OK };
        let mut scratch = prepare::Scratch::default();
        scratch.plan = Some(p3_plan(5, 2, &seal, 6, src));
        let consumes = [AtomicU8::new(0), AtomicU8::new(0)];
        for (i, ordinal) in (5..7).enumerate() {
            scratch.draws.push(prepare::FrozenDraw { ordinal, at: 0x1000 + 20 * i as u64, words: DRAW, location: 0 });
        }
        let runs = [p3_run(5, 0, vs_header(1, 0x8c), None, CONSUMED), p3_run(6, 1, vs_header(1, 0x8c), None, CONSUMED)];
        let seal = SealNeed { runs: 2, ..seal };
        let mut saw_rsrc2 = Vec::new();
        let result = scratch.open_words(&seal, &runs, &[[None; 2]; 2], &[0; 2], &mut |run, space, index, word| {
            if (space, index) == (Sh, 0x8b) {
                saw_rsrc2.push((run, word));
                return run != 1;
            }
            true
        }, None);
        assert_eq!(result, Err(Refusal::ForeignShader));
        assert_eq!(saw_rsrc2, [(0, 2), (1, 2)]);
        assert!(consumes.iter().all(|claimed| claimed.load(Relaxed) == 0));
        assert_eq!(scratch.plan.as_ref().unwrap().words.stage_count(), 0);
    }

    #[test]
    fn p3_open_maps_runs() {
        use crate::gpu::cp::Space;
        let seal = p3_seal(&[(0, 0, None)]);
        let vs = vs_header(1, 0x8C);
        let run = p3_run(5, 0, vs, None, CONSUMED);
        let sh = [[None, None]; 2];
        let starts = [7, 7];
        // A part that starts at member 5 opens: the run's first member is made relative to the part (0), and the words are P3a's.
        let mut plan = p3_plan(5, 2, &seal, 6, OK);
        let mut asked = Vec::new();
        assert_eq!(plan.open(&[run], &sh, &starts, &mut |space, index, _| { asked.push((space, index)); true }), Ok(()));
        assert_eq!(plan.inputs.len(), 1);
        assert_eq!(plan.inputs[0].first, 0);
        // Only the program address registers of the stage are asked about (the stage has no root and no pixel stage).
        assert_eq!(asked, [(Space::Sh, 0xC8), (Space::Sh, 0xC9)]);
        // The same run with the part's ordinal left absolute does not open: the evaluation wants the first run at 0.
        let absolute = RunInput { first: 5, lowered: plan.inputs[0].lowered, root: plan.inputs[0].root, stages: plan.inputs[0].stages };
        assert_eq!(store_client::evaluate_part(&mut PartWords::default(), &[absolute], &sh, &starts, SpanKind::Packets, &mut |_, _, _| true),
            Err(Refusal::ProgramInterface));
        // A run before the part's start cannot be made relative.
        let mut plan = p3_plan(5, 2, &seal, 6, OK);
        assert_eq!(plan.open(&[p3_run(3, 0, vs, None, CONSUMED)], &sh, &starts, &mut |_, _, _| panic!("witness read")),
            Err(Refusal::ProgramInterface));
        // Unread values refuse `bind_unknown`, before any witness read: the root, a stage header, the run's ordinal.
        let never = &mut |_: Space, _: u32, _: u32| -> bool { panic!("witness read") };
        let mut plan = p3_plan(5, 2, &seal, 6, OK);
        for unread in [
            SealedRun { root: Err(Gap::Read), ..run },
            SealedRun { stages: [Err(Gap::Read), Ok(None)], ..run },
            SealedRun { stages: [Ok(Some(vs)), Err(Gap::Read)], ..run },
            SealedRun { run: None, ..run },
        ] {
            assert_eq!(plan.open(&[unread], &sh, &starts, never), Err(Refusal::BindUnknown));
        }
        // A stale guard on either stage refuses the run, though the pixel stage needs no root (C2-W's rule).
        for guards in [[Guard::Consumed, Guard::Stale], [Guard::Stale, Guard::NotConsumed]] {
            assert_eq!(plan.open(&[p3_run(5, 0, vs, None, guards)], &sh, &starts, never), Err(Refusal::Root));
        }
        // A root nothing consumed is not taken as safe: a vertex stage that reads the root refuses (P3a's rule), before any witness read.
        let reads_root = p3_seal(&[(0, 1, None)]);
        let mut plan = p3_plan(5, 2, &reads_root, 6, OK);
        let both_off = p3_run(5, 0, vs_header(2, 0x8D), None, [Guard::NotConsumed; 2]);
        assert_eq!(plan.open(&[both_off], &sh, &starts, never), Err(Refusal::Root));
    }

    #[test]
    fn p3_open_holds_the_pixel_word_to_the_live_register() {
        use crate::gpu::cp::Space;
        let (vs, ps) = (vs_header(1, 0x8C), header(9));
        let sh = [[None, None]; 2];
        let starts = [7, 7];
        let run = |first, at| p3_run(first, at, vs, Some(ps), CONSUMED);
        let seal = p3_seal(&[(0, 2, Some(0x40))]);
        // The live 0x203 differs from the registered word: refused by name, after one read of it.
        let mut plan = p3_plan(0, 2, &seal, 6, OK);
        let mut asked = Vec::new();
        assert_eq!(plan.open(&[run(0, 0)], &sh, &starts, &mut |space, index, want| { asked.push((space, index, want)); false }),
            Err(Refusal::ShaderControl));
        assert_eq!(asked, [(Space::Ctx, 0x203, 0x40)]);
        // A receipt head that moved: `store_header_changed`, before the register is read.
        let mut plan = p3_plan(0, 2, &seal, 6, Source { head: heads_moved, ..OK });
        assert_eq!(plan.open(&[run(0, 0)], &sh, &starts, &mut |_, _, _| panic!("witness read")), Err(Refusal::HeaderChanged));
        // A later run whose registered word is not the first's: the live register shows only the first's.
        let two = p3_seal(&[(0, 2, Some(0x40)), (1, 2, Some(0x41))]);
        let mut plan = p3_plan(0, 2, &two, 6, OK);
        assert_eq!(plan.open(&[run(0, 0), run(1, 1)], &sh, &starts, &mut |space, index, want| (space, index, want) == (Space::Ctx, 0x203, 0x40)),
            Err(Refusal::ShaderControl));
    }

    /// A part of three members in two runs (first members 0 and 2) opened through `claim_part`, with a plan that needs `words`.
    fn p3_claim(words: usize, pushes: usize) -> (Local, Rec, Open) {
        defer::claim(CBS.map(ash::vk::CommandBuffer::from_raw));
        let seal = p3_seal(&[(0, 0, None), (1, 0, None)]);
        let vs = vs_header(1, 0x8C);
        let mut port = Rec::new();
        // The live registers of the stage's program address, as the witness reads them (the entry is 0x1007).
        port.table = vec![(crate::gpu::cp::Space::Sh, 0xC8, 0x10), (crate::gpu::cp::Space::Sh, 0xC9, 0)];
        let mut local = Local::new();
        local.sh = vec![[None, None]; 3];
        local.starts = vec![7; 3];
        local.runs = vec![p3_run(0, 0, vs, None, CONSUMED), p3_run(2, 1, vs, None, CONSUMED)];
        let mut plan = P3Fake::new(p3_plan(0, 3, &seal, words, OK));
        plan.fake.pushes = pushes;
        let globals = port.globals;
        let opened = local.claim_part(&mut port, TAG, FAMILY, 0..3, Box::new(plan), globals, [true, false], true, || Ok(()));
        (local, port, opened)
    }

    #[test]
    fn c2w_40_unread_target_refuses_before_open_or_claim() {
        let _whole = crate::mem::test_state::whole();
        let pool = Pool::new();
        let mut pending = PendingBatch::default();
        let slot = super::super::tests::add_worker_walk_with_admission(&pool, &mut pending, 1, 0x1000, 1, Some(Ok(())));
        let walk = unsafe { (*pool.slots[slot].walk.get()).assume_init_ref() };
        let part = Part { tag: TAG, walk, view: pool.view(walk), ordinals: 0..1 };
        let mut local = Local::new();
        let record = SealRecord::default();
        assert_eq!(part.mrt_preflight(&record.need), Ok(()));
        let need = Need { words: 0, sgpr_dwords: 0 };
        defer::claim(CBS.map(ash::vk::CommandBuffer::from_raw));
        let before = defer::native_snapshot();
        let reason = local.prove_candidate(&part, &mut Never, &record, need, None, c3::Mode::Native);
        assert_eq!(reason, Refusal::RenderingUnavailable);
        assert_eq!(defer::native_snapshot(), before);
        let _ = defer::release();
        assert_eq!(local.open_counts.work[OpenWork::Attempts as usize], 0);
        assert!(local.proof.is_none() && local.active.is_none());
        let score = c3::Score::new(1, c3::Mode::Native);
        score.fold(&local);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        let rows: Vec<_> = out.lines().filter(|line| line.starts_with("NPASS C2W_RENDER_REFUSE ")).collect();
        let expected: Vec<_> = RENDERING_REFUSALS.iter().map(|detail| {
            let parts = usize::from(*detail == "target_record_unread");
            format!("NPASS C2W_RENDER_REFUSE label=N view=6 reason=rendering_claim_unavailable detail={detail} parts={parts}")
        }).collect();
        assert_eq!(rows, expected);
    }

    #[test]
    fn b005_draw_preflight_refuses_before_open_and_accepts_null_export() {
        use crate::gpu::native_pass::direct::store_id::MrtClass;
        let pool = Pool::new();
        let mut pending = PendingBatch::default();
        let slot = super::super::tests::add_worker_walk_with_admission(&pool, &mut pending, 1, 0x1000, 1, Some(Ok(())));
        let walk = unsafe { (*pool.slots[slot].walk.get()).assume_init_ref() };
        let mut walk = *walk;
        let mut pass = PassSlot::default();
        pass.colours[0] = 0x2000;
        pass.owners[0].usage = 1;
        let clean = SealNeed { runs: 1, ..p3_seal(&[(0, 0, Some(0x40))]) };
        let score = c3::Score::new(1, c3::Mode::Native);
        for (index, reason) in C2W_B5_REFUSALS.iter().copied().enumerate() {
            // Owner 0 is float. An unrecognized owner produces UNDEFINED.
            pass.owners[0].format = if index == 1 { u8::MAX } else { 0 };
            walk.values.pass = Ok(pass);
            let part = Part { tag: TAG, walk: &walk, view: pool.view(&walk), ordinals: 0..1 };
            let mut seal = clean;
            if index >= 2 {
                seal.status = Err(reason);
                seal.runs = 0;
            }
            let check = || {
                if let Some(reason) = part.named_seal_refusal(&seal) { return Err(reason); }
                part.mrt_preflight_with(&seal, |_, colours| {
                    let mut classes = [None; 8];
                    classes[0] = Some(MrtClass::Uint);
                    store_client::check_mrt_classes(&classes, colours)
                })
            };
            let mut local = Local::new();
            let opened = local.claim_part(&mut Never, TAG, FAMILY, 0..1, Box::new(Fake::new(false, Default::default())),
                ShGlobals::default(), [true, false], true, check);
            assert!(matches!(opened, Open::Refused(found) if found == reason));
            score.fold(&local);
            assert_eq!(local.open_counts.work[OpenWork::Attempts as usize], 0);
            assert!(local.active.is_none());
        }
        let mut out = String::new();
        render_open(&mut out, "N", Some(6), Some(&score.opening));
        let rows: Vec<_> = out.lines().filter(|line| line.contains("phase=pre_open")
            && C2W_B5_REFUSALS.iter().any(|reason| line.contains(reason.name()))).collect();
        let expected: Vec<_> = C2W_B5_REFUSALS.iter().map(|reason|
            format!("NPASS C2W_OPEN_REFUSE label=N view=6 phase=pre_open reason={} parts=1", reason.name())).collect();
        assert_eq!(rows, expected);

        pass.owners[0].format = u8::MAX;
        walk.values.pass = Ok(pass);
        let part = Part { tag: TAG, walk: &walk, view: pool.view(&walk), ordinals: 0..1 };
        let mut local = Local::new();
        let mut port = Rec::new();
        defer::claim(CBS.map(ash::vk::CommandBuffer::from_raw));
        let opened = local.claim_part(&mut port, TAG, FAMILY, 0..1, Box::new(Fake::new(false, Default::default())),
            ShGlobals::default(), [true, false], true, || {
                part.mrt_preflight_with(&clean, |_, colours| store_client::check_mrt_classes(&[None; 8], colours))
            });
        let _ = defer::release();
        assert!(matches!(opened, Open::Opened));
        assert_eq!(local.open_counts.work[OpenWork::Attempts as usize], 1);
        assert_eq!(port.count("claim_rendering"), 1);
    }

    #[test]
    fn claim_part_opens_with_p3_need() {
        const W: usize = 3;
        // The part's words are the need: it opens, reserves exactly that, and the witness read the stage's program address twice.
        let (local, port, opened) = p3_claim(2 * W, W);
        assert!(matches!(opened, Open::Opened));
        assert_eq!(port.count("claim_rendering"), 1);
        assert_eq!((local.room[ROOM_RESERVED], local.room[ROOM_WORDS_RESERVED]), (1, 2 * W as u64));
        assert_eq!((local.room[ROOM_WITNESS_READS], local.room[ROOM_WITNESS_DIFFERS]), (2, 0));
        let _ = defer::release();
        // A need past what the list may hold (the recycle cap, 1 << 24 words) is refused by name: nothing reserved, no part open.
        let (local, _, opened) = p3_claim((1 << 24) + 1, W);
        assert!(matches!(opened, Open::Refused(Refusal::DeferRoomShort)));
        assert_eq!(local.room[ROOM_RESERVED], 0);
        assert!(local.active.is_none());
        let _ = defer::release();
    }

    #[test]
    fn p3_no_growth_the_openers_stay_inside_the_need() {
        use ash::vk::Handle as _;
        const W: usize = 3;
        let (mut local, mut port, opened) = p3_claim(2 * W, W);
        assert!(matches!(opened, Open::Opened));
        let reserved = defer::native_snapshot().unwrap();
        let bytes = [AtomicU8::new(0), AtomicU8::new(0), AtomicU8::new(0)];
        // Each opener pushes its words through the claimed list, and the list never grows: the capacities are the reserve's.
        assert_eq!(step(&mut local, &mut port, 0, &bytes[0]), RuntimeRoute::Issued);
        let now = defer::native_snapshot().unwrap();
        assert_eq!((now.ops_cap, now.words_cap), (reserved.ops_cap, reserved.words_cap));
        assert_eq!(now.words_len - reserved.words_len, W);
        // One push past the reservation: spend the spare words, then one more word grows the list. The next member's hold
        // refuses `room_grew`, before its claim, and the part closes early once.
        let cb = ash::vk::CommandBuffer::from_raw(CBS[0]);
        while defer::native_snapshot().unwrap().words_len < reserved.words_cap { assert!(defer::label_begin(cb, "a")); }
        assert!(defer::label_begin(cb, "a"));
        assert_eq!(step(&mut local, &mut port, 1, &bytes[1]), RuntimeRoute::Old);
        assert_eq!(bytes[1].load(Relaxed), 0);
        assert_eq!(local.closing[Refusal::RoomGrew as usize], [0, 0, 1, 2]);
        let score = c3::Score::new(1, c3::Mode::Native);
        score.fold(&local);
        let mut out = String::new();
        score.opening.c3_refusals(&mut out, "N");
        assert!(out.contains("NPASS C3 label=N part_closed_early=1 reason=room_grew at_recording_start=1 parts=1 members_old=2"), "{out}");
        let _ = defer::release();
    }

    #[test]
    fn c2w_27_the_refusal_census_prints_one_row_for_each_new_name() {
        let _whole = crate::mem::test_state::whole();
        let score = c3::Score::new(1, c3::Mode::Native);
        let mut out = String::new();
        render(&mut out, "N", Some(6), 32, 1.0, Some(&score));
        for name in ["raster_witness_differs", "diag_tune_active", "state_differs_from_old", "depth_bounds_enabled", "depth_control_uncompared"] {
            assert!(out.contains(&format!("NPASS C2_REFUSE label=N phase=open reason={name} parts=0")), "{name}");
        }
    }
}

#[test]
fn c2w_33c_unarmed_reserve_matches_trunk() {
    let pool = Pool::new();
    let reserved = super::super::readers::allocate_reservation(|| pool.bytes());
    // The c0ed6cb2 trunk boot reserved 1,398,787,576 bytes. B005 removed
    // two 24-byte StoredFields per slot from the 131,072-slot projection pool:
    // spec.pixel.mrt_number_class and spec.pixel.early_ok.
    let b005_removed_projection_bytes = 2 * 24 * 131_072;
    // 7B.54 added the PACKET_BIND_CONTENTS identity table (512 keys and counts and an overflow count, 8200 bytes) and two
    // clip route counters (16 bytes) to the pool. Nothing else moved.
    let b754_added_bytes = 8200 + 16;
    assert_eq!(reserved + b005_removed_projection_bytes - b754_added_bytes, 1_398_787_576);
}

#[test]
fn c2w_33c_armed_slots_keep_the_candidate_record_until_reused() {
    let _packet = crate::mem::test_state::PACKET.lock();
    let pool = Arc::new(Pool::new());
    let mut pending = PendingBatch::default();
    let id = super::tests::add_worker_walk_with_admission(&pool, &mut pending, 1, 0x1000, 1, Some(Ok(())));
    let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_ref() };
    let score = Arc::new(c3::Score::new(walk.epoch, c3::Mode::Native));
    let table = score.seals.get_or_init(SealTable::new);
    pending.c3 = Some(Arc::clone(&score));
    let open = OpenEvidence { bind: None, raster_words: [Some(0x0100_0249); 3], depth_words: Some([7, 11]) };
    let need = SealNeed { status: Ok(()), runs: 1, descriptors: 3, sgpr_dwords: 8, ..SealNeed::NONE };
    table.capture_open(id, open.clone());
    seal_candidate(pending.c3.as_deref(), id, |out| *out = need);
    println!("C2W seal table bytes={}", size_of_val(&*table.0));
    let batch = pending.publish(&pool);
    let retained = batch.retain_for_replay(|| false);
    drop(batch);
    drop(score);
    let owner = retained.0.as_ref().unwrap();
    let slot = &owner.pool.slots[id];
    let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
    let stored = sealed_need(owner.c3.as_deref(), id, sealed.acceptance);
    assert_eq!(stored.need, need);
    assert_eq!(stored.open.raster_words, open.raster_words);
    assert_eq!(stored.open.depth_words, open.depth_words);
    assert_eq!(sealed_need(owner.c3.as_deref(), id, c3::Acceptance::Legacy).need, SealNeed::NONE);
    let score = owner.c3.as_ref().unwrap().clone();
    drop(retained);
    score.seals.get().unwrap().capture_open(id, OpenEvidence::default());
    let reused = sealed_need(Some(&score), id, c3::Acceptance::Candidate);
    assert_eq!(reused.need, SealNeed::NONE);
    assert!(reused.open.depth_words.is_none());
}
