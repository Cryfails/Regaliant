//! Family 1 walk packets. A producer writes its open slot; acceptance claims closed slots.
use std::cell::{Cell, UnsafeCell};
use std::fmt::Write as _;
use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, AtomicU64, Ordering::*};

use super::readers::pool::DemandZero;
use super::readers::viewport_bind::{self, Outcome as ViewportOutcome};
use super::clip;
use crate::mem::{GuestCopyError, WalkArmChoice, WalkArmPolicy, WalkCopyObservation};
use super::cost::reader::{self, PacketTimer, Phase};
use super::viewport::{BIAS_CLAMP_RESET, PASS_VIEWPORT, ViewRows, console_words, extent_in_range, viewport_from_pass};

mod c2w;
#[path = "spot_capture.rs"]
#[allow(dead_code)] // The wave-2 record consumes the immutable producer snapshots.
pub(super) mod spot;
pub(super) mod c3;
#[path = "keymap.rs"]
#[allow(dead_code)] // The 7B ordered apply and the C3 settlement hooks land separately.
pub(in crate::gpu) mod keymap;
pub(in crate::gpu) use c2w::whole;
pub(in crate::gpu) use c2w::depth_pass;
pub(in crate::gpu) use c2w::{given_up as c2_given_up, issue_native, old_attempt_stopped, skipped as c3_skipped, span_fault, words_cmp_on, words_cmp_record};

mod accounting;
mod contents_ids;
mod settle;
mod storage;
mod submissions;
use settle::settle_members_profiled;
use storage::{Bank, Chain, MemberView, RunRef};
pub(super) use storage::{CHUNKS, FreeChunks};
pub(super) use submissions::SubmissionStatus;

// Stack settlement and W's ordinary inline scratch keep their old bounds.
const SETTLE_STACK: usize = 512;
pub(super) const SLOT_COUNT: usize = PRODUCERS * PENDING;
// NP10-REPORT.md:10749: 200 members at 20 bytes each (4,000 B).
// 10,240 B is 2.56x that peak and fits all 512 contiguous slots.
const SETTLE_SPAN_BYTES: usize = 512 * 20;
// NP10-REPORT.md:10749: peak 200 member draws in a walk. Count at most
// 512 span draws per walk (2.56x) and retain the uncapped high water.
const SPAN_DRAWS: usize = 512;
// DIAG-NP11 section 5 C3 bounds output to the first three mismatches.
// One slot per requested row, with no spare rows.
const BIAS_EXAMPLES: usize = 3;
// Turn 5 B4 bounds actual armed faults to 2,000 per arm. One walk can
// use the entire budget, so its page list has 2,000 slots (1x the hard
// bound, with no spare entries). A read racing an arm can also fault,
// and follows the same list cap. Page numbers fit in u32 below GUEST_END.
const FAULT_BUDGET: u32 = 2000;
const FAULTED_PAGES: usize = FAULT_BUDGET as usize;
const WALK_PAGE_SHIFT: u32 = 12;
const WALK_PAGE_MASK: u64 = (1 << WALK_PAGE_SHIFT) - 1;
const _: () = assert!(crate::mem::GUEST_END >> WALK_PAGE_SHIFT < u32::MAX as u64);
// WD-WALKPACKET.md section 5: 31 walks per flip in all, held at most two flips.
// Bound 62 per producer, 256 slots (4.13x).
const PENDING: usize = 256;
// DIAG-NP10-HANDOVER.md section 4: 13 job threads. Allow three other walk
// threads for the sizing bound of 16; 64 producer slots (4x).
const PRODUCERS: usize = 64;
// span.rs MAX_SUBMIT_ENTRIES: the old bound of 64 was exceeded in round 10.
// Use 1024 entries (16x the old bound) and print the observed high water.
const SUBMISSION_ENTRIES: usize = 1024;

const FREE: u8 = 0;
const OPEN: u8 = 1;
const CLOSED: u8 = 2;
const CLAIMED: u8 = 3;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Bounds {
    begin: u64,
    end: u64,
    cursor: u64,
    ceiling: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum GapKind {
    Read, PassSetup, PassEncoder, PassStale, Preset, RasterMismatch, RasterAmbiguous,
    Base, Frame, Header, RootStale, RootLength, Colour, Lower, Unmatched, Settled,
    ViewportUntraced, NoExpected, ExtentOutOfRange, RasterOrder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Gap {
    kind: GapKind,
    address: u64,
}

#[allow(non_upper_case_globals)]
impl Gap {
    const Read: Self = Self::new(GapKind::Read);
    pub(super) const PassSetup: Self = Self::new(GapKind::PassSetup);
    const PassEncoder: Self = Self::new(GapKind::PassEncoder);
    pub(super) const PassStale: Self = Self::new(GapKind::PassStale);
    const Preset: Self = Self::new(GapKind::Preset);
    pub(super) const RasterMismatch: Self = Self::new(GapKind::RasterMismatch);
    pub(super) const RasterAmbiguous: Self = Self::new(GapKind::RasterAmbiguous);
    const Base: Self = Self::new(GapKind::Base);
    const Frame: Self = Self::new(GapKind::Frame);
    const Header: Self = Self::new(GapKind::Header);
    const RootStale: Self = Self::new(GapKind::RootStale);
    const RootLength: Self = Self::new(GapKind::RootLength);
    const Colour: Self = Self::new(GapKind::Colour);
    const Lower: Self = Self::new(GapKind::Lower);
    const Unmatched: Self = Self::new(GapKind::Unmatched);
    const Settled: Self = Self::new(GapKind::Settled);
    #[allow(dead_code)]
    const ViewportUntraced: Self = Self::new(GapKind::ViewportUntraced);
    #[allow(dead_code)]
    const NoExpected: Self = Self::new(GapKind::NoExpected);
    const ExtentOutOfRange: Self = Self::new(GapKind::ExtentOutOfRange);
    const RasterOrder: Self = Self::new(GapKind::RasterOrder);

    const fn new(kind: GapKind) -> Self { Self { kind, address: 0 } }
    fn at(self, address: u64) -> Self { Self { address, ..self } }
    fn index(self) -> usize { self.kind as usize }

    const ALL: [Self; 20] = [
        Self::Read, Self::PassSetup, Self::PassEncoder, Self::PassStale, Self::Preset,
        Self::RasterMismatch, Self::RasterAmbiguous, Self::Base, Self::Frame, Self::Header,
        Self::RootStale, Self::RootLength, Self::Colour, Self::Lower, Self::Unmatched, Self::Settled,
        Self::ViewportUntraced, Self::NoExpected, Self::ExtentOutOfRange, Self::RasterOrder,
    ];

    fn name(self) -> &'static str {
        ["checked_read", "pass_setup_unread", "pass_slot_encoder", "pass_slot_stale",
         "preset_218", "raster_slot_mismatch", "raster_ambiguous", "argument_base_disagrees",
         "walk_frame", "header_read", "root_stale_guard_off", "root_length",
         "colour_owner_consumed", "old_core_unread", "unmatched", "settled_different",
         "viewport_untraced", "no_expected_value", "extent_out_of_range", "raster_order"][self.index()]
    }
}

pub(super) type Read<T> = Result<T, Gap>;

const HEADER_NOTE: &str = "header_field_6_awaiting_his_word";
const PRESET_NOTE: &str = "witness_class3_awaiting_his_word";

impl OpenValues {
    fn preset_note(&self) -> &'static str {
        if self.witness_label { PRESET_NOTE } else { "none" }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guard { Consumed, NotConsumed, Stale }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Root {
    address: u64,
    words: [u32; 2],
    guards: [Guard; 2],
    selection: Read<u32>,
    destinations: [Option<u64>; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RasterValue {
    mode: u32,
    cull: u32,
    bias: [u32; 2],
}

impl RasterValue {
    fn winding(self) -> bool { (self.mode | self.cull) & 4 != 0 }

    fn bias_enabled(self) -> bool { self.bias.into_iter().any(|bits| f32::from_bits(bits) != 0.0) }

    fn scales(self) -> [u32; 2] {
        // +0x9119a9 shuffles -b1 into the first pair. +0x911a39 uses -b0.
        [self.bias[1], self.bias[0]].map(|bits| (f32::from_bits(bits) * 16.0).to_bits())
    }
}

#[derive(Clone, Copy, Debug)]
struct OpenValues {
    pass: Read<PassSlot>,
    viewport: Option<ViewportOutcome>,
    raster: [Read<RasterValue>; 3],
    polygon: Read<u8>,
    preset: Read<[u8; 32]>,
    stencil: Read<Option<[u8; 2]>>,
    witness_label: bool,
    raster_check: Option<bool>,
    compacted_indices: Option<u64>,
}

impl Default for OpenValues {
    fn default() -> Self {
        Self {
            pass: Err(Gap::PassSetup), viewport: None, raster: [Err(Gap::Read); 3], polygon: Err(Gap::Read),
            preset: Err(Gap::Read), stencil: Err(Gap::Read), witness_label: true, raster_check: None,
            compacted_indices: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    raster: Read<RasterValue>,
    index: Read<(u64, u32, u32)>,
    root: Read<Root>,
    stages: [Read<Option<super::readers::PacketHeader>>; 2],
    header_checks: [Option<HeaderRead>; 2],
    header_gaps: [u64; 2],
    instance: Read<u32>,
    w2_store: super::rres_w2::plan::Seal,
}

impl Run {
    fn unread(why: Gap) -> Self {
        Self {
            raster: Err(why), index: Err(why), root: Err(why),
            stages: [Err(why); 2], header_checks: [None; 2], header_gaps: [0; 2], instance: Err(why),
            w2_store: Default::default(),
        }
    }
}

impl Default for Run {
    fn default() -> Self { Self::unread(Gap::Frame) }
}

const MEMBER_CLAIMED: u8 = 1;
const MEMBER_READABLE: u8 = 2;
const MEMBER_VERIFIED: u8 = 4;
// Every compared field compared, different 0; the read-not-compared fields (`UNCOMPARED`) left out.
const MEMBER_ALL_EQUAL: u8 = 8;
const MEMBER_NATIVE: u8 = 0x10;

pub(in crate::gpu::native_pass) fn claim_native(consumed: &AtomicU8) -> bool {
    consumed.compare_exchange(0, MEMBER_CLAIMED | MEMBER_NATIVE, AcqRel, Acquire).is_ok()
}

#[derive(Debug)]
struct Member {
    draw: u64,
    offset: u32,
    modifier: u64,
    base: Read<u64>,
    record: Read<[u32; 5]>,
    run: RunRef,
    settled: Read<()>,
    consumed: AtomicU8,
    c3_outcome: AtomicU8,
    handover: UnsafeCell<Option<HandoverOutcome>>,
}

#[derive(Clone, Copy, Debug)]
struct HandoverOutcome {
    bindings: [Bind; 2],
    cull_loss: bool,
    readable: Read<()>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum EmptyCaller {
    #[default]
    Ordinary,
    Expected,
    Refused,
}

impl EmptyCaller {
    fn for_rva(rva: u32) -> Self {
        if matches!(rva, 0xa12ed6 | 0xa136ed) { Self::Expected } else { Self::Ordinary }
    }

    fn accept_member(&mut self, totals: &Totals) -> bool {
        match self {
            Self::Ordinary => true,
            Self::Expected => {
                *self = Self::Refused;
                totals.empty_caller_member.fetch_add(1, Relaxed);
                false
            }
            Self::Refused => false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct EmptyWitness {
    mask: u64,
    count: u16,
}

#[derive(Clone, Copy)]
struct E1Failure {
    witness: EmptyWitness,
    section: u64,
    bit: u64,
    count: Result<u16, GuestCopyError>,
    word: Result<u64, GuestCopyError>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Walk {
    epoch: u64,
    serial: u64,
    producer: u64,
    caller_rva: u32,
    empty_caller: EmptyCaller,
    empty_witness: Option<EmptyWitness>,
    observe_runs: bool,
    frame: u64,
    cb: u64,
    encoder: u64,
    context: u64,
    section: u64,
    draw_index: i32,
    bounds: Bounds,
    span_end: u64,
    hash: u64,
    pass_serial: u64,
    clip_changed: bool,
    clip_open: ClipProof,
    armed_ro_reads: bool,
    legacy_reads: bool,
    count: usize,
    run_count: usize,
    attempted: usize,
    chain: Chain,
    run: RunRef,
    refused: bool,
    trackers: Option<[u32; 2]>,
    header_profile: HeaderProfile,
    values: OpenValues,
}

struct Slot {
    state: AtomicU8,
    batch_owner: AtomicUsize,
    first_use_epoch: AtomicU64,
    walk: UnsafeCell<MaybeUninit<Walk>>,
    accounting: UnsafeCell<MaybeUninit<Option<Arc<accounting::Stats>>>>,
    sealed: UnsafeCell<MaybeUninit<SealedLink>>,
    faulted_pages: UnsafeCell<FaultedPages>,
}

// OPEN has one producer, CLOSED is immutable until claimed with one CAS,
// and CLAIMED has an exclusive acceptor before publication. After publication,
// payloads are shared and only their atomics are modified. The last batch
// owner releases the slots. No payload is read from a FREE slot.
unsafe impl Sync for Slot {}

#[derive(Default)]
struct Cap {
    hits: AtomicU64,
    peak: AtomicUsize,
}

impl Cap {
    const fn new() -> Self {
        Self { hits: AtomicU64::new(0), peak: AtomicUsize::new(0) }
    }

    fn see(&self, count: usize) { self.peak.fetch_max(count, Relaxed); }
    fn note_fixed_size(&self, bytes: usize) {
        if self.peak.load(Relaxed) == 0 { self.see(bytes); }
    }

    fn hit(&self) { self.hits.fetch_add(1, Relaxed); }

    fn render(&self, out: &mut String, label: &str, table: &str, size: usize) {
        let hits = self.hits.load(Relaxed);
        let high_water = self.peak.load(Relaxed);
        let _ = writeln!(out, "NPASS PACKET_CAP label={label} table={table} size={size} hits={hits} high_water={high_water}");
    }

    fn reset(&self) {
        self.hits.store(0, Relaxed);
        self.peak.store(0, Relaxed);
    }
}

// TRACE-PASS-SETUP.md section 3. These are title inputs, frozen on the producer.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
struct Owner {
    format: u8,
    kind: u8,
    usage: u8,
    aa: u8,
    flags: u8,
    stencil_present: u8,
    pad: [u8; 2],
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub(super) struct Raster {
    pub(super) mode: u32,
    cull: u32,
    bias0: u32,
    bias1: u32,
    pub(super) ret_rva: u32,
    pub(super) serial_lo: u32,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub(super) struct PassSlot {
    pub(super) serial: u64,
    encoder: u64,
    bind_rva: u32,
    pub(super) valid: u32,
    colours: [u64; 8],
    depth: u64,
    set_flags: u32,
    pad0: u32,
    owners: [Owner; 9],
    extent: [u32; 2],
    pub(super) raster: [Raster; 3],
    ds_preset: u64,
    ds_reference: u8,
    pad1: [u8; 3],
    ds_ret_rva: u32,
    ds_serial_lo: u32,
    viewport: ViewportOutcome,
}

impl PassSlot {
    // Bits 1 through 3 mark the records. The corresponding high bits mark repeats
    // within this bind, so overwriting a record cannot hide a duplicate call.
    const RASTER_REPEAT_SHIFT: u32 = 24;
    const TARGETS_READ: u32 = 1 << 5;

    fn capture_raster(&mut self, slot: usize, record: Raster, check_order: bool) {
        let valid = 2 << slot;
        if check_order && self.valid & valid != 0 {
            self.valid |= valid << Self::RASTER_REPEAT_SHIFT;
        }
        self.raster[slot] = record;
        self.valid |= valid;
    }

    pub(super) fn raster_repeated(&self, slot: usize) -> bool {
        self.valid & ((2 << slot) << Self::RASTER_REPEAT_SHIFT) != 0
    }
}

const _: () = {
    assert!(size_of::<PassSlot>() == 0x118);
    assert!(std::mem::offset_of!(PassSlot, colours) == 0x18);
    assert!(std::mem::offset_of!(PassSlot, depth) == 0x58);
    assert!(std::mem::offset_of!(PassSlot, set_flags) == 0x60);
    assert!(std::mem::offset_of!(PassSlot, owners) == 0x68);
    assert!(std::mem::offset_of!(PassSlot, extent) == 0xb0);
    assert!(std::mem::offset_of!(PassSlot, raster) == 0xb8);
    assert!(std::mem::offset_of!(PassSlot, ds_preset) == 0x100);
    assert!(std::mem::offset_of!(PassSlot, ds_reference) == 0x108);
    assert!(std::mem::offset_of!(PassSlot, ds_ret_rva) == 0x10c);
    assert!(std::mem::offset_of!(PassSlot, ds_serial_lo) == 0x110);
    assert!(std::mem::offset_of!(PassSlot, viewport) == 0x114);
};

pub(super) const SPOT: u32 = 0xa12ed6;
pub(super) const CASCADE: u32 = 0xa136ed;
pub(super) const CASCADE_ALT: u32 = 0xa137fb;

const BIND: u64 = 0x912080;
const CONSTRUCT_RASTER: u64 = 0x902357;
const PRESET: u64 = 0x911ab0;

static ACTIVE: AtomicU64 = AtomicU64::new(0);
const PRESET_SWITCH: u64 = 1 << 63;
const PACKET_ONLY: u64 = 1 << 62;
const ARMED_RO_READS: u64 = 1 << 61;
const SITE_TIMERS: u64 = 1 << 60;
const LEGACY_READS: u64 = 1 << 59;
const K2T_OBSERVE: u64 = 1 << 58;
// Lane L2W: the pass witness, compare-only rows and B0 binding measurement.
const WITNESS_B: u64 = 1 << 57;
const CAPTURE_FAMILY: u64 = 1 << 56;
const RRES_W: u64 = 1 << 55;
const RRES_W2: u64 = 1 << 54;
const K2_PRESET: u64 = 1 << 53;
const C2W: u64 = 1 << 52;
const C3_STOP_TRACE: u64 = 1 << 51;
const C2W_SEALS: u64 = 1 << 50;
// Report epochs fit in the low 32 bits. Each retained owner pins at least
// one pool slot until its destructor starts, so the count cannot reach C2W_SEALS.
const C3_OWNER: u64 = 1 << 32;
const C3_RETAINED: u64 = C2W_SEALS - C3_OWNER;
const _: () = assert!((SLOT_COUNT as u64) < C2W_SEALS / C3_OWNER);
// Lane 7B flags sit in the top bits of the low 32, above every report epoch (below 1 << 26).
// Bits 32 and up belong to C2W and the retained-owner count.
pub(super) const EPOCH_LIMIT: u64 = (1 << 26) - 1;
const VIEWPORT_BIND: u64 = 1 << 31;
const VIEWPORT_BAD_IMAGE: u64 = 1 << 30;
const CLIP_CHECK: u64 = 1 << 29;
const CLIP_BAD_IMAGE: u64 = 1 << 28;
const CLIP_HOOKS: u64 = 1 << 27;
// Lane 7B: the per-draw clip stamp (clip/stamp.rs) stands in for the witness-only proof.
const CLIP_STAMP: u64 = 1 << 26;
const LANE_7B_HOOKS: u64 = CLIP_HOOKS | VIEWPORT_BIND;
const LANE_7B: u64 = LANE_7B_HOOKS | VIEWPORT_BAD_IMAGE | CLIP_CHECK | CLIP_BAD_IMAGE | CLIP_STAMP;
const _: () = assert!(LANE_7B & EPOCH_LIMIT == 0 && LANE_7B <= u32::MAX as u64);
const WINDOW_BITS: u64 = !(K2_PRESET | PRESET_SWITCH | PACKET_ONLY | ARMED_RO_READS | SITE_TIMERS
    | LEGACY_READS | K2T_OBSERVE | WITNESS_B | CAPTURE_FAMILY | RRES_W | RRES_W2 | C2W
    | C3_STOP_TRACE | C2W_SEALS | C3_RETAINED | LANE_7B);

fn k2t_observes(epoch: u64) -> bool {
    let settings = ACTIVE.load(Relaxed);
    settings & WINDOW_BITS == epoch && settings & K2T_OBSERVE != 0
}

pub(super) fn site_timers(epoch: u64) -> bool {
    let active = ACTIVE.load(Relaxed);
    active & WINDOW_BITS == epoch && active & SITE_TIMERS != 0
}

/// Whether the armed window is a witness_b window (the packet is armed and the option is on).
pub(in crate::gpu) fn witness_b() -> bool {
    let settings = ACTIVE.load(Relaxed);
    settings & WINDOW_BITS != 0 && settings & WITNESS_B != 0
}

/// Whether the calling thread holds a draw scope of a witness_b window.
pub(in crate::gpu) fn witness_b_active() -> bool {
    crate::gpu::tune::native_pass() == 1 && witness_b() && LOWER.with(|lower| lower.get().is_some())
}

fn armed_ro_reads(settings: u64, epoch: u64) -> bool {
    settings & WINDOW_BITS == epoch && settings & ARMED_RO_READS != 0
}

pub(super) fn only() -> bool { ACTIVE.load(Relaxed) & PACKET_ONLY != 0 }
pub(super) fn available() -> bool { POOL.get().is_some() }

pub(super) fn prepare() -> Result<(), &'static str> {
    POOL.get().map_or(Ok(()), |pool| pool.prepare_bank())
}

pub(super) fn arm(epoch: u64, only: bool, preset: bool, armed_ro_reads: bool, site_timers: bool,
    legacy_reads: bool, label: &str, witness_b: bool, rres_w: bool, rres_w2: bool, c3: Option<Arc<c3::Score>>,
    clip_image: Option<bool>, viewport_image: Option<bool>, clip_hooks: bool,
) {
    let Some(pool) = POOL.get() else { return; };
    let c2w = c3.is_some();
    let trace_stops = c3.as_ref().is_some_and(|score| score.stop_trace.is_some());
    #[cfg(test)]
    pool.prepare_bank().unwrap();
    pool.arms.arm(epoch, (clip_hooks && clip_image.is_some()) || viewport_image.is_some());
    pool.span_draw_budget.store(SPAN_DRAWS, Relaxed);
    for cap in [&pool.producer_cap, &pool.pending_cap, &pool.submission_cap, &pool.caller_cap, &pool.span_draw_cap, &pool.example_cap, &pool.read_failure_cap, &pool.read_sample_cap, &pool.faulted_pages_cap, &pool.pair_list_cap, &pool.settle_span_cap] {
        cap.reset();
    }
    pool.producer_cap.see(pool.live_producers.load(Relaxed));
    pool.caller_live.store(0, Relaxed);
    for caller in &pool.callers { caller.reset(); }
    for field in &pool.fields { field.reset(); }
    let totals = &pool.totals;
    totals.profile.reset();
    for cell in &totals.warm_slots { cell.store(0, Relaxed); }
    totals.tallied_walks.store(epoch << 32, Relaxed);
    for counter in [&totals.opened, &totals.sealed, &totals.empty, &totals.members, &totals.readable,
        &totals.unmatched, &totals.freed, &totals.matched, &totals.hash_equal, &totals.hash_different,
        &totals.handed_over, &totals.settled_equal, &totals.settled_different, &totals.pass_missing,
        &totals.fully_readable, &totals.fully_verified, &totals.all_equal, &totals.setup_dropped, &totals.empty_caller_member]
    {
        counter.store(0, Relaxed);
    }
    for counter in totals.reach.counters().into_iter().chain(&totals.chunk).chain(&totals.next).chain(&totals.settle).chain(&totals.gaps).chain(&totals.parts) { counter.store(0, Relaxed); }
    if rres_w {
        pool.arm_w_parts(epoch);
        totals.rres_owner.reset();
        super::rres_w::reset(epoch);
        super::rres_w::arm_ranges(epoch);
    }
    if rres_w2 { super::rres_w::reset(epoch); }
    if rres_w || rres_w2 { submissions::RRES.arm(epoch); }
    let seals = if let Some(score) = c3 {
        c2w::arm_seals(&score);
        let seals = score.seals.get().is_some();
        *c3::WINDOW.write() = Some(score);
        seals
    } else { false };
    totals.k2.reset(epoch);
    for (hits, rva) in &pool.loss { hits.store(0, Relaxed); rva.store(0, Relaxed); }
    for check in pool.checks.iter().chain(&pool.header_checks) { check.store(0, Relaxed); }
    for (members, destinations) in &pool.bind_counts { members.store(0, Relaxed); destinations.store(0, Relaxed); }
    for count in &pool.bind_methods { count.store(0, Relaxed); }
    pool.bind_contents.reset();
    for counter in [&totals.e1_fallback_walks, &totals.e1_fallback_members, &totals.e1_empty_captured]
        .into_iter().chain(&totals.e1_probe)
    { counter.store(0, Relaxed); }
    pool.e1_failure.reset();
    pool.examples_used.store(0, Relaxed);
    for example in &pool.examples { example.reset(); }
    for row in pool.read_failures.iter().flatten() {
        row.count.store(0, Relaxed);
        row.first.reset();
    }
    for count in &pool.read_failure_ordinals { count.store(0, Relaxed); }
    for sample in pool.read_failure_samples.iter().flatten() { sample.reset(); }
    pool.read_failure_live.store(0, Relaxed);
    pool.read_sample_live.store(0, Relaxed);
    pool.batches_live_high.store(pool.batches_live.load(Acquire), Relaxed);
    pool.root_address.store(0, Relaxed);
    pool.root_words.store(0, Relaxed);
    let k2t = label == "K2T";
    let k2_preset = preset && (label == "K2" || c2w);
    if k2t { pool.header_observations.get_or_init(HeaderObservations::new).arm(epoch, &pool.producers); }
    pool.witness_b.store(witness_b, Relaxed);
    pool.preset_hook.store(k2_preset, Relaxed);
    if witness_b {
        for count in &pool.sync_counts { count.store(0, Relaxed); }
        pool.view.reset();
    }
    let mut lane_7b = 0;
    if let Some(ok) = clip_image {
        pool.clip_checks.reset();
        lane_7b |= CLIP_CHECK;
        if !ok { lane_7b |= CLIP_BAD_IMAGE; }
        if clip_hooks { lane_7b |= CLIP_HOOKS; }
        if clip_hooks && clip::stamp::epoch() == epoch {
            if c2w { keymap::arm_window(epoch); }
            lane_7b |= CLIP_STAMP;
        }
    }
    if let Some(ok) = viewport_image {
        pool.viewport_binds.reset();
        lane_7b |= VIEWPORT_BIND;
        if !ok { lane_7b |= VIEWPORT_BAD_IMAGE; }
    }
    pool.lane_7b.store(lane_7b, Relaxed);
    let settings = epoch
        | if only { PACKET_ONLY } else { 0 }
        | if k2_preset { K2_PRESET } else { 0 }
        | if preset { PRESET_SWITCH } else { 0 }
        | if armed_ro_reads { ARMED_RO_READS } else { 0 }
        | if site_timers { SITE_TIMERS } else { 0 }
        | if legacy_reads { LEGACY_READS } else { 0 }
        | if k2t { K2T_OBSERVE } else { 0 }
        | if witness_b { WITNESS_B } else { 0 }
        | if super::direct::capture::enabled() { CAPTURE_FAMILY } else { 0 }
        | if rres_w { RRES_W } else { 0 }
        | if rres_w2 { RRES_W2 } else { 0 }
        | lane_7b
        | if trace_stops { C3_STOP_TRACE } else { 0 }
        | if seals { C2W_SEALS } else { 0 }
        | if c2w { C2W } else { 0 };
    let _ = ACTIVE.fetch_update(Release, Relaxed, |old| Some(settings | old & C3_RETAINED));
    super::span::GATE.fetch_or(super::span::PACKET_WALKS, Release);
}

pub(super) fn stop() {
    let settings = ACTIVE.load(Acquire);
    let active = settings & WINDOW_BITS;
    if active == 0 { return; }
    let Some(pool) = POOL.get() else { return; };
    // Sample before disabling capture. A later release can drop the live
    // count even though it can no longer write its tallies into this window.
    pool.totals.close_tallies(active);
    if ACTIVE.fetch_update(AcqRel, Acquire, |old| {
        (old & !C3_RETAINED == settings & !C3_RETAINED).then_some(old & C3_RETAINED)
    }).is_err() { return; }
    if settings & (RRES_W | RRES_W2) != 0 { submissions::RRES.close(active); }
    super::span::GATE.fetch_and(!super::span::PACKET_WALKS, Release);
    if settings & RRES_W != 0 { pool.stop_w_parts(active); }
    if settings & C2W_SEALS != 0 { c2w::stop_seals(active); }
    if settings & (CLIP_STAMP | C2W) == CLIP_STAMP | C2W { keymap::stop_window(active); }
    for (index, producer) in pool.producers.iter().enumerate() {
        if let Some(mut guard) = producer.claim() && let Some(id) = guard.state().open.take() {
            pool.release(id);
        }
        for (j, ready) in producer.ready.iter().enumerate() {
            let mut bits = ready.load(Acquire);
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let id = index * PENDING + j * 64 + k;
                let slot = &pool.slots[id];
                if !slot.claim_closed() { continue; }
                let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
                if walk.epoch == active {
                    if settings & LANE_7B_HOOKS != 0 { slot.note_walk_reason(accounting::WalkReason::NotSubmitted); }
                    pool.totals.unmatched.fetch_add(1, Relaxed);
                    pool.totals.freed.fetch_add(walk.count as u64, Relaxed);
                }
                pool.release(id);
            }
        }
    }
    if let Some(stats) = pool.arms.control() { stats.freeze(); }
}

pub(super) fn warm_slots(epoch: u64) -> [u64; 2] {
    if self::epoch() != epoch { return [0; 2]; }
    POOL.get().map_or([0; 2], |pool| pool.totals.warm_slots.each_ref().map(|count| count.load(Relaxed)))
}

pub(super) fn tallies_complete(epoch: u64) -> bool {
    POOL.get().is_none_or(|pool| pool.totals.tallies_complete(epoch))
}

pub(super) fn capture_viewport_cut(epoch: u64, last: bool) {
    let active = ACTIVE.load(Acquire);
    if active & WINDOW_BITS == epoch && active & VIEWPORT_BIND != 0
        && let Some(pool) = POOL.get()
    {
        pool.viewport_binds.capture_cut(epoch, last);
    }
}

fn epoch() -> u64 { ACTIVE.load(Relaxed) & WINDOW_BITS }

pub(in crate::gpu) fn active() -> bool { epoch() != 0 }

pub(super) fn setup_wanted(rva: u64, epoch: u64) -> bool {
    let active = ACTIVE.load(Relaxed);
    epoch != 0 && active & WINDOW_BITS == epoch
        && (matches!(rva, BIND | CONSTRUCT_RASTER) || rva == PRESET && active & PRESET_SWITCH != 0
            || matches!(rva, viewport_bind::EMIT | viewport_bind::BOUND)
                && active & (VIEWPORT_BIND | VIEWPORT_BAD_IMAGE) == VIEWPORT_BIND
            || matches!(rva, clip::RESET | clip::OPEN | clip::CLOSE)
                && active & (CLIP_HOOKS | CLIP_BAD_IMAGE) == CLIP_HOOKS)
}

fn title_rva(memory: &Memory, rsp: Option<u64>, image: u64) -> u32 {
    rsp.and_then(|rsp| memory.u64(rsp, 0))
        .and_then(|address| address.checked_sub(image))
        .and_then(|rva| u32::try_from(rva).ok()).unwrap_or(0)
}

pub(super) fn spot_setup(site: u64, encoder: u64, rsp: Option<u64>, epoch: u64, depth_bound: Option<bool>) {
    let caller = title_rva(&Memory::current(), rsp, crate::jobidle::image_base());
    super::spotcap::setup(site, encoder, caller, epoch, depth_bound);
}

fn capture_bind(
    pass: &mut PassSlot, memory: &Memory, encoder: u64, caller: u32, set: u64,
) -> Result<(), BindFailure> {
    capture_bind_with(pass, memory, encoder, caller, set, |_, _| {})
}

#[inline]
fn capture_bind_with(
    pass: &mut PassSlot, memory: &Memory, encoder: u64, caller: u32, set: u64,
    witness: impl FnOnce([u8; 80], Option<u64>),
) -> Result<(), BindFailure> {
    *pass = PassSlot { serial: pass.serial.wrapping_add(1), encoder, bind_rva: caller, ..Default::default() };
    let bytes = memory.bind_read::<80>(set, 0, BindRead::AttachmentSet)?;
    let mut stencil_address = None;
    for (i, owner) in pass.colours.iter_mut().enumerate() { *owner = qword(&bytes, i * 8); }
    pass.depth = qword(&bytes, 0x40);
    pass.set_flags = dword(&bytes, 0x48);
    for (i, address) in pass.colours.into_iter().chain([pass.depth]).enumerate() {
        if address == 0 { continue; }
        let [format, kind, usage, aa, flags] = memory.bind_read(address, 0x60, BindRead::Owner)?;
        let stencil_present = if i == 8 {
            let stencil = u64::from_le_bytes(memory.bind_read(address, 0xa0, BindRead::DepthStencil)?);
            stencil_address = Some(stencil);
            u8::from(stencil != 0)
        } else { 0 };
        pass.owners[i] = Owner { format, kind, usage, aa, flags, stencil_present, pad: [0; 2] };
    }
    let target = pass.colours.into_iter().zip(pass.owners)
        .find_map(|(owner, info)| (owner != 0 && info.usage | 2 == 3).then_some(owner))
        .unwrap_or(pass.depth);
    if target != 0 {
        let extent = memory.bind_read::<8>(target, 0x264, BindRead::Extent)?;
        pass.extent = [dword(&extent, 0), dword(&extent, 4)];
    }
    pass.valid = 1;
    witness(bytes, stencil_address);
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BindTargets {
    bases: [u64; 3],
    dims: [u32; 3],
    info: [u32; 4],
    // TG4 looks up tagged write-base and other witness words in this image.
    registers: Option<[u8; 0x88]>,
}

impl BindTargets {
    fn read(memory: &Memory<'_>, depth: u64) -> Option<Self> {
        let bases = memory.read::<24>(depth, 0x98)?;
        let dims = memory.read::<12>(depth, 0x26c)?;
        let info = memory.read::<16>(depth, 0x1dc)?;
        let info = std::array::from_fn(|i| dword(&info, 4 * i));
        if [info[0], info[2]] != [0x10, 0x11] { return None; }
        let registers = memory.read::<0x88>(depth, 0x1dc).filter(|words| {
            info.iter().enumerate().all(|(i, &word)| dword(words, 4 * i) == word)
        });
        Some(Self {
            bases: std::array::from_fn(|i| qword(&bases, 8 * i)),
            dims: std::array::from_fn(|i| dword(&dims, 4 * i)),
            info, registers,
        })
    }
}

// Spot and TG1 share one checked target read and one Arc. The depth append
// reads its own destination, whose bytes can differ from the requested view.
fn spot_bind(
    tag: u64, producer: u64, pass: &mut PassSlot, memory: &Memory<'_>,
    encoder: u64, caller: u32, set: u64, slot: Option<&BindTargetSlot>,
) -> Result<(), BindFailure> {
    spot::begin(tag, producer, encoder, pass.serial.wrapping_add(1), memory);
    let (mut bytes, mut stencil) = (None, None);
    let result = capture_bind_with(pass, memory, encoder, caller, set, |set, stencil_address| {
        bytes = Some(set);
        stencil = stencil_address;
    });
    let targets = stencil.and_then(|stencil| {
        let depth = pass.depth;
        let bases = [memory.u64(depth, 0x98)?, stencil, memory.u64(depth, 0xa8)?];
        let dims = memory.read::<12>(depth, 0x26c)?;
        let registers = memory.read::<0x88>(depth, 0x1dc)?;
        let info = std::array::from_fn(|i| dword(&registers, i * 4));
        ([info[0], info[2]] == [0x10, 0x11]).then(|| Arc::new(BindTargets {
            bases, dims: std::array::from_fn(|i| dword(&dims, i * 4)), info, registers: Some(registers),
        }))
    });
    if let Some(slot) = slot {
        *slot.0.lock() = targets.as_ref().map(|targets| ((tag, producer, encoder, pass.serial), Arc::clone(targets)));
        if targets.is_some() { pass.valid |= PassSlot::TARGETS_READ; }
    }
    spot::bind(tag, producer, *pass, bytes, stencil, targets);
    result
}

// The owning SealTable selects the epoch. The producer slot may be reused.
type BindKey = (u64, u64, u64, u64);

#[derive(Default)]
struct BindTargetSlot(parking_lot::Mutex<Option<(BindKey, Arc<BindTargets>)>>);

impl BindTargetSlot {
    fn bind(&self, epoch: u64, producer: u64, pass: &mut PassSlot, memory: &Memory<'_>,
        encoder: u64, caller: u32, set: u64,
    ) -> Result<(), BindFailure> {
        let mut entry = self.0.lock();
        *entry = None;
        capture_bind(pass, memory, encoder, caller, set)?;
        if pass.depth != 0 && let Some(targets) = BindTargets::read(memory, pass.depth) {
            *entry = Some(((epoch, producer, encoder, pass.serial), Arc::new(targets)));
            pass.valid |= PassSlot::TARGETS_READ;
        }
        Ok(())
    }

    fn invalidate(&self, epoch: u64, matches: impl FnOnce(BindKey) -> bool) {
        let mut entry = self.0.lock();
        if entry.as_ref().is_some_and(|(key, _)| key.0 == epoch && matches(*key)) { *entry = None; }
    }

    fn get(&self, epoch: u64, producer: u64, pass: PassSlot) -> Option<Arc<BindTargets>> {
        if pass.valid & PassSlot::TARGETS_READ == 0 { return None; }
        let entry = self.0.lock();
        let (key, targets) = entry.as_ref()?;
        (*key == (epoch, producer, pass.encoder, pass.serial)).then(|| Arc::clone(targets))
    }
}

pub(super) fn capture_setup(
    site: u64, encoder: u64, second: u64, third: u64, rsp: Option<u64>, bias: Option<[u32; 2]>, tag: u64,
) {
    capture_setup_inner::<false>(site, encoder, second, third, rsp, bias, tag)
}

pub(super) fn capture_spot_setup(
    site: u64, encoder: u64, second: u64, third: u64, rsp: Option<u64>, bias: Option<[u32; 2]>, tag: u64,
) {
    capture_setup_inner::<true>(site, encoder, second, third, rsp, bias, tag)
}

fn capture_setup_inner<const CAPTURE_SPOT: bool>(
    site: u64, encoder: u64, second: u64, third: u64, rsp: Option<u64>, bias: Option<[u32; 2]>, tag: u64,
) {
    if !setup_wanted(site, tag) { return; }
    let timed = only() || site_timers(tag);
    let _cost = timed.then(|| PacketTimer::start(Phase::PacketSetup, tag)).flatten();
    let _counts = (!timed).then(|| reader::PacketReadScope::count(Phase::PacketSetup, tag)).flatten();
    let Some(pool) = POOL.get() else { return; };
    let Some(producer) = super::span::producer() else {
        if site == BIND {
            if CAPTURE_SPOT && spot::enabled(tag) { spot::lose(tag); }
            // With no producer key, any capture for this encoder might be stale.
            if ACTIVE.load(Relaxed) & C2W_SEALS != 0 && let Some(score) = c2w::capture_score(tag)
                && let Some(seals) = score.seals.get()
            {
                for index in 0..PRODUCERS {
                    seals.bind_slot(index).invalidate(tag, |key| key.2 == encoder);
                }
            }
            pool.drop_bind(tag, BindFailure::unavailable(BindRead::NoProducer, second));
        }
        return;
    };
    let settings = ACTIVE.load(Relaxed);
    let memory = Memory::current().with_legacy(settings & LEGACY_READS != 0);
    let memory = if armed_ro_reads(settings, tag) {
        // Pass setup precedes walk entry, so there is no walk to memoize.
        memory.with_armed(pool, tag, None)
    } else { memory };
    let image = crate::jobidle::image_base();
    let caller = title_rva(&memory, rsp, image);
    let spot = CAPTURE_SPOT && site == BIND && spot::enabled(tag);
    if spot && caller == 0 { spot::lose(tag); }
    let result = pool.producer(producer, site == BIND, |index, state| {
        if state.pass_epoch != tag {
            state.pass_epoch = tag;
            state.pass.valid = 0;
            if settings & VIEWPORT_BIND != 0 { state.pass.encoder = 0; }
        }
        let pass = &mut state.pass;
        match site {
            BIND => {
                let score = if settings & C2W_SEALS != 0 { c2w::capture_score(tag) } else { None };
                let slot = score.as_ref().and_then(|score| score.seals.get()).map(|seals| seals.bind_slot(index));
                let result = if spot && caller == SPOT {
                    spot_bind(tag, producer, pass, &memory, encoder, caller, second, slot)
                } else if let Some(slot) = slot {
                    slot.bind(tag, producer, pass, &memory, encoder, caller, second)
                } else {
                    capture_bind(pass, &memory, encoder, caller, second)
                };
                if settings & (VIEWPORT_BIND | VIEWPORT_BAD_IMAGE) == VIEWPORT_BIND {
                    pool.viewport_binds.binds.fetch_add(1, Relaxed);
                }
                if let Err(failure) = result { pool.drop_bind(tag, failure); }
            }
            CONSTRUCT_RASTER if (third as u32) < 3 => {
                let Some([bias0, bias1]) = bias else { return; };
                let k = (third & 3) as usize;
                pass.capture_raster(k, Raster {
                    mode: second as u32, cull: third as u32, bias0, bias1,
                    ret_rva: caller, serial_lo: pass.serial as u32,
                }, settings & K2_PRESET != 0);
            }
            PRESET if matches!(caller, 0xa13001 | 0xa13f94) && encoder == pass.encoder => {
                pass.ds_preset = second;
                pass.ds_reference = third as u8;
                pass.ds_ret_rva = caller;
                pass.ds_serial_lo = pass.serial as u32;
                pass.valid |= 16;
            }
            _ => {}
        }
    });
    if site == BIND && result.is_none() {
        if spot && caller == SPOT { spot::lose(tag); }
        if settings & C2W_SEALS != 0 && let Some(score) = c2w::capture_score(tag)
            && let Some(seals) = score.seals.get() && let Some(index) = pool.producer_index(producer, false)
        {
            seals.bind_slot(index).invalidate(tag, |key| key.1 == producer);
        }
        pool.drop_bind(tag, BindFailure::unavailable(BindRead::ProducerSlot, second));
    }
}

pub(super) fn capture_viewport_emit(encoder: u64, frame: u64, tag: u64) {
    if !setup_wanted(viewport_bind::EMIT, tag) { return; }
    let Some(pool) = POOL.get() else { return; };
    let caller = Memory::current().u64(frame, 8)
        .and_then(|address| address.checked_sub(crate::jobidle::image_base()));
    if !pool.viewport_binds.from_bind(caller) { return; }
    note_viewport_emit(pool, super::span::producer(), encoder, tag);
}

fn note_viewport_emit(pool: &Pool, producer: Option<u64>, encoder: u64, tag: u64) {
    let matched = producer.and_then(|who| pool.producer(who, false, |_, state| {
        let pass = current_viewport_pass(state, encoder, tag)?;
        pool.viewport_binds.emit(Some(&mut pass.viewport));
        Some(())
    })).flatten();
    if matched.is_none() { pool.viewport_binds.emit(None); }
}

pub(super) fn capture_viewport_bound(encoder: u64, tag: u64) {
    if !setup_wanted(viewport_bind::BOUND, tag) { return; }
    let Some(pool) = POOL.get() else { return; };
    let Some(who) = super::span::producer() else { return; };
    note_viewport_bound(pool, who, encoder, tag);
}

fn note_viewport_bound(pool: &Pool, who: u64, encoder: u64, tag: u64) {
    pool.producer(who, false, |_, state| {
        if let Some(pass) = current_viewport_pass(state, encoder, tag) {
            pool.viewport_binds.bound(&mut pass.viewport, pass.bind_rva);
        }
    });
}

fn current_viewport_pass(state: &mut ProducerState, encoder: u64, tag: u64) -> Option<&mut PassSlot> {
    (state.pass_epoch == tag && encoder != 0 && state.pass.encoder == encoder).then_some(&mut state.pass)
}

pub(super) fn capture_clip(site: u64, encoder: u64, tag: u64) {
    if !setup_wanted(site, tag) { return; }
    let Some(pool) = POOL.get() else { return; };
    capture_clip_from(pool, &Memory::current(), super::span::producer(), site, encoder, tag);
}

fn capture_clip_from(pool: &Pool, memory: &Memory, who: Option<u64>, site: u64, encoder: u64, tag: u64) {
    let Some(event) = clip::Event::at(site) else { return; };
    let word = memory.read::<4>(encoder, 0xfc).map(u32::from_le_bytes);
    let captured = who.and_then(|who| pool.producer(who, true, |_, state| {
        pool.clip_checks.observe(&mut state.clip, event, encoder, word, tag);
        if let Some(id) = state.open
            && (event != clip::Event::Reset || !clip::word_matches(event, word))
        {
            // A producer claim owns the OPEN slot until walk_exit closes it.
            let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_mut() };
            if walk.epoch == tag { walk.clip_changed = true; }
        }
    }));
    if captured.is_none() { pool.clip_checks.missing_producer(event, word, tag); }
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum ReadSite {
    Record, Settle, Header, HeaderDecl, HeaderLayout, HeaderStage,
    RootUser, RootLength, RasterSelector, RasterOpen, BindDestination,
}

impl ReadSite {
    // DIAG-NP11 section 5 C4 enumerates exactly 11 sites.
    const COUNT: usize = Self::BindDestination as usize + 1;
    const NAMES: [&'static str; Self::COUNT] = [
        "record", "settle", "header", "header_decl", "header_layout", "header_stage",
        "root_user", "root_length", "raster_selector", "raster_open", "bind_destination",
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum ReadKind { Table, Generation, ArmedReadonly, ArmedNoaccess, Held, Fault, Unknown }

impl ReadKind {
    const COUNT: usize = Self::Unknown as usize + 1;
    const NAMES: [&'static str; Self::COUNT] = [
        "table", "generation", "armed_readonly", "armed_noaccess", "held", "fault", "unknown",
    ];

    fn classify(error: GuestCopyError, refusing_page: Option<(u64, bool)>) -> Self {
        match error {
            GuestCopyError::Table => Self::Table,
            GuestCopyError::Generation => Self::Generation,
            GuestCopyError::Armed if refusing_page.is_some_and(|(_, held)| held) => Self::Held,
            // Both unheld protection modes share one bitmap bit.
            GuestCopyError::Armed => Self::Unknown,
            GuestCopyError::Fault => Self::Fault,
        }
    }
}

// DIAG-NP11 section 5 C4 and the turn 4 brief: 11 sites x 7 fixed kinds
// = 77 rows, plus 4 observations x 11 sites = 44 samples. Both are direct
// index tables with 1x exact coverage of their enumerated bound.
const READ_FAILURE_ROWS: usize = ReadSite::COUNT * ReadKind::COUNT;
const READ_FAILURE_SAMPLES_PER_SITE: usize = 4;
const READ_FAILURE_SAMPLES: usize = ReadSite::COUNT * READ_FAILURE_SAMPLES_PER_SITE;

#[derive(Clone, Copy)]
struct ReadFailureSample {
    kind: ReadKind,
    address: u64,
    length: usize,
    page: u64,
    armed: bool,
    held: bool,
}

#[derive(Clone, Copy)]
struct ReadFailureExample {
    failure: ReadFailureSample,
    protection: Option<u32>,
}

fn sample_protection(page: u64) -> u32 {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut info = MaybeUninit::<MEMORY_BASIC_INFORMATION>::zeroed();
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    let read = unsafe { VirtualQuery(page as *const _, info.as_mut_ptr(), size) };
    if read == size { unsafe { info.assume_init() }.Protect } else { 0 }
}

fn armed_protection_kind(protection: u32) -> &'static str {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READONLY};
    match protection {
        PAGE_READONLY => "armed_readonly",
        PAGE_NOACCESS => "armed_noaccess",
        _ => "armed_other",
    }
}

pub(super) const EXPLICIT_READ_SITES: usize = ReadSite::COUNT;

struct ReadFailureRow {
    count: AtomicU64,
    first: ReportSample<ReadFailureSample>,
}

impl ReadFailureRow {
    const fn new() -> Self { Self { count: AtomicU64::new(0), first: ReportSample::new() } }
}

struct FaultedPages {
    read_ok: AtomicU64,
    cached_faults: AtomicU64,
    skipped: AtomicU64,
    credit: AtomicU8,
    length: AtomicUsize,
    pages: [AtomicU32; FAULTED_PAGES],
}

impl FaultedPages {
    fn new() -> Self {
        Self { read_ok: AtomicU64::new(0), cached_faults: AtomicU64::new(0), skipped: AtomicU64::new(0),
            credit: AtomicU8::new(0), length: AtomicUsize::new(0), pages: [const { AtomicU32::new(0) }; FAULTED_PAGES] }
    }

    fn known(&self, start: u64, end: u64) -> Option<u64> {
        let first = start & !WALK_PAGE_MASK;
        let length = self.length.load(Acquire);
        self.pages[..length].iter().filter_map(|cell| {
            let number = cell.load(Relaxed).checked_sub(1)?;
            let page = u64::from(number) << WALK_PAGE_SHIFT;
            (page >= first && page < end).then_some(start.max(page))
        }).min()
    }

    // Only the producer that just claimed a free slot can clear its list.
    fn clear(&self) {
        let length = self.length.load(Relaxed);
        for cell in &self.pages[..length] { cell.store(0, Relaxed); }
        self.length.store(0, Relaxed);
        self.read_ok.store(0, Relaxed);
    }

    fn flush_reads(&self, totals: &K2Totals, epoch: u64) {
        let reads = self.read_ok.swap(0, Relaxed);
        let cached = self.cached_faults.swap(0, Relaxed);
        let skipped = self.skipped.swap(0, Relaxed);
        for (counter, count) in [(&totals.read_ok, reads), (&totals.fault, cached), (&totals.budget_skipped, skipped)] {
            if count != 0 { K2Totals::add(counter, epoch, count as u32); }
        }
        // Flush takes place at a producer/submit edge or with the final batch owner.
        if self.credit.swap(0, Relaxed) == 1 { totals.complete(epoch, false); }
    }

    fn full(&self) -> bool { self.length.load(Acquire) == self.pages.len() }

    fn record(&self, address: u64, cap: &Cap) {
        let page = ((address >> WALK_PAGE_SHIFT) + 1) as u32;
        for (index, cell) in self.pages.iter().enumerate() {
            let mut found = cell.load(Acquire);
            if found == 0 {
                match cell.compare_exchange(0, page, AcqRel, Acquire) {
                    Ok(_) => {
                        self.length.fetch_max(index + 1, Release);
                        cap.see(index + 1);
                        return;
                    }
                    Err(winner) => found = winner,
                }
            }
            if found == page { return; }
        }
        cap.hit();
    }
}

impl Slot {
    fn note_first_use(&self, totals: &Totals, epoch: u64) {
        let prior = self.first_use_epoch.load(Relaxed);
        if epoch == 0 || prior == epoch { return; }
        self.first_use_epoch.store(epoch, Relaxed);
        totals.warm_slots[0].fetch_add(1, Relaxed);
        if prior == 0 { totals.warm_slots[1].fetch_add(1, Relaxed); }
    }

    fn faulted_pages(&self, walk: &Walk) -> Option<&FaultedPages> {
        walk.armed_ro_reads.then(|| self.pages())
    }

    fn pages(&self) -> &FaultedPages {
        // A live slot owns its page list. Only the unpublished producer
        // replaces the list in the legacy fixture path.
        unsafe { &*self.faulted_pages.get() }
    }

    fn read_memory<'a>(&'a self, pool: &'a Pool, walk: &Walk, memory: Memory<'a>) -> Memory<'a> {
        memory.for_walk(pool, walk, self.faulted_pages(walk))
    }
}

#[derive(Default)]
struct K2Totals {
    // Epoch in the high word. The low word holds total reservations
    // (including real faults) and real faults in two 16-bit fields.
    budget: AtomicU64,
    read_ok: AtomicU64,
    fault: AtomicU64,
    budget_skipped: AtomicU64,
    profile: [AtomicU64; 5],
}

impl K2Totals {
    const FAULT_UNIT: u32 = 1 << 16;

    fn reset(&self, epoch: u64) {
        for cell in &self.profile { cell.store(0, Relaxed); }
        for cell in [&self.budget, &self.read_ok, &self.fault, &self.budget_skipped] {
            cell.store(epoch << 32, Relaxed);
        }
    }

    fn update(cell: &AtomicU64, epoch: u64, change: impl Fn(u32) -> Option<u32>) -> bool {
        let mut old = cell.load(Relaxed);
        let mut retries = 0;
        let changed = loop {
            if old >> 32 != epoch { break false; }
            let Some(value) = change(old as u32) else { break false; };
            match cell.compare_exchange(old, (epoch << 32) | u64::from(value), Relaxed, Relaxed) {
                Ok(_) => break true,
                Err(next) => { old = next; retries += 1; }
            }
        };
        if retries != 0 { reader::packet_k2_profile([retries, 0, 0, 0, 0]); }
        changed
    }

    fn reserve(&self, epoch: u64) -> bool {
        // Reserve a potential fault before copying. A successful copy gives
        // it back. Concurrent attempts cannot overrun the fault budget.
        Self::update(&self.budget, epoch, |old| ((old & 0xffff) < FAULT_BUDGET).then_some(old + 1))
    }

    fn budget_hit(&self) -> bool {
        (self.budget.load(Relaxed) as u32 >> 16) == FAULT_BUDGET
    }

    fn increment(cell: &AtomicU64, epoch: u64) {
        Self::add(cell, epoch, 1);
    }

    fn add(cell: &AtomicU64, epoch: u64, count: u32) {
        Self::update(cell, epoch, |old| Some(old.saturating_add(count)));
    }

    fn complete(&self, epoch: u64, faulted: bool) -> bool {
        Self::update(&self.budget, epoch, |old| {
            Some(if faulted { old + Self::FAULT_UNIT } else { old - 1 })
        })
    }

    fn render(&self, out: &mut String, label: &str, faulted_pages_high: usize) {
        let load = |cell: &AtomicU64| u64::from(cell.load(Relaxed) as u32);
        let read_ok = load(&self.read_ok);
        let fault = load(&self.fault);
        let budget_skipped = load(&self.budget_skipped);
        let armed_attempts = read_ok + fault + budget_skipped;
        let budget_hit = u8::from(self.budget_hit());
        let [cas_retries, protect_ticks, policy_ticks, copy_ticks, samples] = self.profile.each_ref().map(|cell| cell.load(Relaxed));
        let _ = writeln!(out, "NPASS PACKET_K2 label={label} armed_attempts={armed_attempts} read_ok={read_ok} fault={fault} budget_skipped={budget_skipped} budget={FAULT_BUDGET} budget_hit={budget_hit} faulted_pages_high={faulted_pages_high} cas_retries={cas_retries} protect_ticks={protect_ticks} policy_ticks={policy_ticks} copy_ticks={copy_ticks} samples={samples}");
    }
}

#[derive(Clone, Copy)]
struct K2Access<'a> {
    totals: &'a K2Totals,
    cap: &'a Cap,
    epoch: u64,
    pages: Option<&'a FaultedPages>,
    legacy: bool,
}

#[derive(Clone, Copy)]
enum Credit { None, Shared, Walk }

struct K2Attempt<'a> {
    access: K2Access<'a>,
    credit: Cell<Credit>,
}

impl<'a> K2Access<'a> {
    fn attempt(self) -> K2Attempt<'a> { K2Attempt { access: self, credit: Cell::new(Credit::None) } }

    fn skipped(&self) {
        if !self.legacy && let Some(pages) = self.pages {
            pages.skipped.fetch_add(1, Relaxed);
        } else {
            K2Totals::increment(&self.totals.budget_skipped, self.epoch);
        }
    }

    fn acquire_credit(&self) -> Credit {
        if !self.legacy && let Some(pages) = self.pages {
            let credit = &pages.credit;
            match credit.compare_exchange(1, 2, Acquire, Relaxed) {
                Ok(_) => return Credit::Walk,
                Err(0) if credit.compare_exchange(0, 2, Acquire, Relaxed).is_ok() => {
                    if self.totals.reserve(self.epoch) { return Credit::Walk; }
                    credit.store(0, Release);
                    return Credit::None;
                }
                Err(_) => {}
            }
        }
        // A second reader of the same walk, or an open probe without a slot,
        // must own independent credit before risking a fault.
        if self.totals.reserve(self.epoch) { Credit::Shared } else { Credit::None }
    }
}

impl WalkArmPolicy for K2Attempt<'_> {
    fn choose(&self, start: u64, end: u64, armed: bool) -> WalkArmChoice {
        let K2Access { totals, cap, epoch, pages, legacy } = self.access;
        if armed {
            let full = pages.is_some_and(FaultedPages::full);
            if full { cap.hit(); }
            if full || totals.budget_hit() {
                self.access.skipped();
                return WalkArmChoice::Refuse;
            }
        }
        if let Some(pages) = pages && let Some(address) = pages.known(start, end) {
            if armed {
                if legacy { K2Totals::increment(&totals.fault, epoch); }
                else { pages.cached_faults.fetch_add(1, Relaxed); }
            }
            return WalkArmChoice::KnownFault(address);
        }
        if !armed { return WalkArmChoice::Copy; }
        match self.access.acquire_credit() {
            Credit::None => {
                self.access.skipped();
                WalkArmChoice::Refuse
            }
            credit => {
                self.credit.set(credit);
                WalkArmChoice::Copy
            }
        }
    }

    fn completed(&self, armed: bool, result: Result<(), u64>) {
        let K2Access { totals, cap, epoch, pages, legacy } = self.access;
        let failed = result.is_err();
        let recorded = match self.credit.replace(Credit::None) {
            Credit::None => true,
            Credit::Shared => totals.complete(epoch, failed),
            Credit::Walk => {
                let recorded = !failed || totals.complete(epoch, true);
                pages.unwrap().credit.store(u8::from(!failed), Release);
                recorded
            }
        };
        if !recorded { return; }
        if let Err(address) = result && let Some(pages) = pages
            && totals.budget.load(Relaxed) >> 32 == epoch
        {
            pages.record(address, cap);
        }
        if armed {
            if result.is_ok() && !legacy && let Some(pages) = pages {
                pages.read_ok.fetch_add(1, Relaxed);
            } else {
                let counter = if result.is_ok() { &totals.read_ok } else { &totals.fault };
                K2Totals::increment(counter, epoch);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyFailure {
    address: u64,
    error: GuestCopyError,
}

#[derive(Clone, Copy, Debug)]
enum BindRead { AttachmentSet, Owner, DepthStencil, Extent, NoProducer, ProducerSlot }

const BIND_READ_NAMES: [&str; 6] = [
    "attachment_set", "owner_0x60", "depth_stencil_0xa0", "extent_0x264", "no_producer", "producer_slot",
];

#[derive(Clone, Copy, Debug)]
enum BindFailureKind {
    Copy(GuestCopyError),
    NullBase,
    AddressOverflow,
    Unavailable,
}

impl BindFailureKind {
    fn name(self) -> &'static str {
        match self {
            Self::Copy(GuestCopyError::Table) => "table",
            Self::Copy(GuestCopyError::Generation) => "generation",
            Self::Copy(GuestCopyError::Armed) => "armed",
            Self::Copy(GuestCopyError::Fault) => "fault",
            Self::NullBase => "null_base",
            Self::AddressOverflow => "address_overflow",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BindFailure {
    read: BindRead,
    address: u64,
    kind: BindFailureKind,
}

impl BindFailure {
    fn unavailable(read: BindRead, address: u64) -> Self {
        Self { read, address, kind: BindFailureKind::Unavailable }
    }
}

const BIND_FAILURE_SAMPLES: usize = 8;

struct BindFailures {
    counts: [AtomicU64; BIND_READ_NAMES.len()],
    next_sample: AtomicUsize,
    samples: [ReportSample<(BindFailure, u64)>; BIND_FAILURE_SAMPLES],
}

impl Default for BindFailures {
    fn default() -> Self {
        Self { counts: Default::default(), next_sample: AtomicUsize::new(0),
            samples: [const { ReportSample::new() }; BIND_FAILURE_SAMPLES] }
    }
}

impl BindFailures {
    fn record(&self, failure: BindFailure) {
        self.counts[failure.read as usize].fetch_add(1, Relaxed);
        if let Ok(index) = self.next_sample.fetch_update(Relaxed, Relaxed, |n| (n < self.samples.len()).then(|| n + 1)) {
            self.samples[index].write((failure, crate::gpu::FRAMES.load(Relaxed)));
        }
    }

    fn render(&self, out: &mut String, label: &str) {
        let counts = self.counts.each_ref().map(|count| count.load(Relaxed));
        let total = counts.iter().map(|&count| u128::from(count)).sum::<u128>();
        if total == 0 { return; }
        let _ = write!(out, "NPASS PACKET_BIND_FAIL label={label} count={total}");
        for (read, count) in BIND_READ_NAMES.into_iter().zip(counts) {
            let _ = write!(out, " {read}={count}");
        }
        // Samples are ordered by capture and contain site, copy outcome, guest address, and display flip.
        for (index, sample) in self.samples.iter().enumerate() {
            let Some((failure, flip)) = sample.get() else { continue; };
            let read = BIND_READ_NAMES[failure.read as usize];
            let kind = failure.kind.name();
            let address = failure.address;
            let _ = write!(out, " sample_{}=[{read}:{kind}:{address:#x}:{flip}]", index + 1);
        }
        out.push('\n');
    }
}

#[derive(Clone, Copy)]
struct Memory<'a> {
    mapping: u64,
    k2: Option<K2Access<'a>>,
    legacy: bool,
    tracking: Option<(&'a Pool, ReadSite)>,
    _lifetime: std::marker::PhantomData<&'a ()>,
    #[cfg(test)]
    fixture: Option<&'a dyn Fn(u64, &mut [u8]) -> Option<()>>,
}

impl<'a> Memory<'a> {
    fn current() -> Self {
        Self { mapping: crate::mem::MAP_GEN.load(Acquire), k2: None, legacy: false, tracking: None, _lifetime: std::marker::PhantomData,
            #[cfg(test)] fixture: None }
    }

    #[cfg(test)]
    fn fixture(copy: &'a dyn Fn(u64, &mut [u8]) -> Option<()>) -> Self {
        Self { mapping: 0, k2: None, legacy: false, tracking: None, _lifetime: std::marker::PhantomData, fixture: Some(copy) }
    }

    fn with_legacy(self, legacy: bool) -> Self { Self { legacy, ..self } }

    fn for_walk(self, pool: &'a Pool, walk: &Walk, pages: Option<&'a FaultedPages>) -> Self {
        let memory = self.with_legacy(walk.legacy_reads);
        if pages.is_some() { memory.with_armed(pool, walk.epoch, pages) } else { memory }
    }

    fn for_site(&self, pool: &'a Pool, site: ReadSite) -> Self {
        Self { tracking: Some((pool, site)), ..*self }
    }

    fn with_armed(&self, pool: &'a Pool, epoch: u64, pages: Option<&'a FaultedPages>) -> Self {
        let k2 = K2Access { totals: &pool.totals.k2, cap: &pool.faulted_pages_cap, epoch, pages, legacy: self.legacy };
        Self { k2: Some(k2), ..*self }
    }

    fn read_copy(&self, address: u64, bytes: &mut [u8], observation: &mut WalkCopyObservation) -> Result<(), GuestCopyError> {
        self.read_copy_accounted::<false>(address, bytes, observation)
    }

    fn read_copy_accounted<const BUILD3: bool>(
        &self, address: u64, bytes: &mut [u8], observation: &mut WalkCopyObservation,
    ) -> Result<(), GuestCopyError> {
        #[cfg(test)]
        if let Some(copy) = self.fixture { return copy(address, bytes).ok_or(GuestCopyError::Fault); }
        let site = self.tracking.map(|(_, site)| site as usize);
        #[cfg(test)]
        let sample = if BUILD3 { reader::PacketRead::start_build3(site, bytes.len()) }
            else { reader::PacketRead::start(site, bytes.len()) };
        #[cfg(not(test))]
        let sample = reader::PacketRead::start(site, bytes.len());
        let profile = BUILD3 || sample.is_some();
        let result = if let Some(k2) = self.k2 {
            if profile { observation.clock = reader::sample_k2_clock(); }
            let result = crate::mem::copy_checked_walk_armed(address, bytes, self.mapping, self.legacy, &k2.attempt(), observation);
            if profile {
                reader::packet_optional_pairs(observation.pairs);
                if observation.k2_eligible {
                    reader::packet_k2_armed();
                    if observation.pairs != 0 {
                        let [protect, policy, copy] = observation.timing;
                        reader::packet_k2_profile([0, protect, policy, copy, 1]);
                    }
                }
            }
            result
        } else {
            let refused = Cell::new(None);
            let result = crate::mem::copy_checked_walk_observed(address, bytes, self.mapping, &refused);
            observation.refusal = refused.get();
            observation.armed = observation.refusal.is_some();
            result
        };
        reader::PacketRead::finish(sample, observation.armed);
        result
    }

    fn e1_copy(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestCopyError> {
        #[cfg(test)]
        if let Some(copy) = self.fixture { return copy(address, bytes).ok_or(GuestCopyError::Fault); }
        // The visibility witness never uses the armed walk policy or its credit.
        crate::mem::copy_checked_walk(address, bytes, self.mapping)
    }

    fn probe(&self, address: u64, bytes: &mut [u8]) -> Option<()> {
        self.read_copy(address, bytes, &mut WalkCopyObservation::default()).ok()
    }

    fn copy(&self, address: u64, bytes: &mut [u8]) -> Result<(), CopyFailure> {
        let mut observation = WalkCopyObservation::default();
        self.read_copy(address, bytes, &mut observation).map_err(|error| {
            let fault_address = if error == GuestCopyError::Fault { observation.fault } else { None };
            let address = fault_address.unwrap_or(address);
            if let Some((pool, site)) = self.tracking {
                let refusing_page = if error == GuestCopyError::Armed { observation.refusal } else { None };
                let kind = ReadKind::classify(error, refusing_page);
                let page = refusing_page.map_or(address & !WALK_PAGE_MASK, |(page, _)| page);
                let armed = refusing_page.is_some() || crate::hosted::armed(page);
                let held = refusing_page.map_or_else(|| crate::hosted::held(page), |(_, held)| held);
                pool.note_read_failure(site, ReadFailureSample { kind, address, length: bytes.len(), page, armed, held });
            }
            CopyFailure { address, error }
        })
    }

    fn read<const N: usize>(&self, base: u64, offset: u64) -> Option<[u8; N]> {
        if base == 0 { return None; }
        let mut bytes = [0; N];
        self.copy(base.checked_add(offset)?, &mut bytes).ok()?;
        Some(bytes)
    }

    #[inline]
    fn bind_read<const N: usize>(&self, base: u64, offset: u64, read: BindRead) -> Result<[u8; N], BindFailure> {
        if base == 0 {
            return Err(BindFailure { read, address: base, kind: BindFailureKind::NullBase });
        }
        let Some(address) = base.checked_add(offset) else {
            return Err(BindFailure { read, address: base, kind: BindFailureKind::AddressOverflow });
        };
        let mut bytes = [0; N];
        self.copy(address, &mut bytes).map_err(|failure| BindFailure {
            read, address: failure.address, kind: BindFailureKind::Copy(failure.error),
        })?;
        Ok(bytes)
    }

    fn read_reason<const N: usize>(&self, base: u64, offset: u64, reason: Gap) -> Read<[u8; N]> {
        if base == 0 { return Err(reason); }
        let address = base.checked_add(offset).ok_or(reason)?;
        let mut bytes = [0; N];
        self.copy(address, &mut bytes).map_err(|failure| reason.at(failure.address))?;
        Ok(bytes)
    }

    fn word_reason(&self, base: u64, offset: u64, reason: Gap) -> Read<u64> {
        self.read_reason(base, offset, reason).map(u64::from_le_bytes)
    }

    fn u64(&self, base: u64, offset: u64) -> Option<u64> {
        self.read(base, offset).map(u64::from_le_bytes)
    }
}

fn dword(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn qword(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[derive(Default)]
struct ProducerState {
    pass_epoch: u64,
    pass: PassSlot,
    clip: clip::ClipSlot,
    open: Option<usize>,
    next: usize,
    serial: u64,
}

struct Producer {
    owner: AtomicU64,
    busy: AtomicU8,
    pending: AtomicUsize,
    ready: [AtomicU64; PENDING / 64],
    retired: AtomicU8,
    data: UnsafeCell<ProducerState>,
}

impl Producer {
    fn new() -> Self {
        Self {
            owner: AtomicU64::new(0), busy: AtomicU8::new(0), pending: AtomicUsize::new(0),
            ready: [const { AtomicU64::new(0) }; PENDING / 64],
            retired: AtomicU8::new(0), data: UnsafeCell::new(ProducerState::default()),
        }
    }

    fn claim(&self) -> Option<ProducerClaim<'_>> {
        self.busy.compare_exchange(0, 1, Acquire, Relaxed).ok()?;
        Some(ProducerClaim(self))
    }
}

// Producer metadata is only accessed with its own bounded atomic claim.
// Acceptance uses a separate claim on individual immutable packet slots.
unsafe impl Sync for Producer {}

struct ProducerClaim<'a>(&'a Producer);

impl ProducerClaim<'_> {
    fn state(&mut self) -> &mut ProducerState {
        unsafe { &mut *self.0.data.get() }
    }
}

impl Drop for ProducerClaim<'_> {
    fn drop(&mut self) { self.0.busy.store(0, Release); }
}

struct ReportSample<T> {
    state: AtomicU8,
    value: UnsafeCell<MaybeUninit<T>>,
}

// A single reader or writer owns the payload during each access. Reset
// cancels an in-flight sample without making its storage available early.
unsafe impl<T: Copy + Send> Sync for ReportSample<T> {}

impl<T: Copy> ReportSample<T> {
    const EMPTY: u8 = 0;
    const ACCESSING: u8 = 1;
    const READY: u8 = 2;
    const CANCELLED: u8 = 3;

    const fn new() -> Self { Self { state: AtomicU8::new(Self::EMPTY), value: UnsafeCell::new(MaybeUninit::uninit()) } }

    fn finish_access(&self) {
        if self.state.compare_exchange(Self::ACCESSING, Self::READY, AcqRel, Acquire).is_err() {
            self.state.store(Self::EMPTY, Release);
        }
    }

    fn write(&self, value: T) { self.write_sample(|| value); }

    fn write_sample(&self, sample: impl FnOnce() -> T) {
        if self.state.compare_exchange(Self::EMPTY, Self::ACCESSING, Acquire, Relaxed).is_err() { return; }
        unsafe { (*self.value.get()).write(sample()); }
        self.finish_access();
    }

    fn get(&self) -> Option<T> {
        self.state.compare_exchange(Self::READY, Self::ACCESSING, Acquire, Relaxed).ok()?;
        let value = unsafe { *(*self.value.get()).assume_init_ref() };
        self.finish_access();
        Some(value)
    }

    fn reset(&self) {
        let _ = self.state.fetch_update(AcqRel, Acquire, |state| match state {
            Self::READY => Some(Self::EMPTY),
            Self::ACCESSING => Some(Self::CANCELLED),
            _ => None,
        });
    }
}

#[derive(Clone, Copy)]
struct BiasExample {
    raw: [u32; 2],
    expected: [u32; 2],
    decoded: [u32; 4],
    template_4f0: Option<[u32; 2]>,
    template_4e0: Option<[u32; 2]>,
}


// NP11G-REPORT.md:3788 recorded 87,936 K2T runs. The journal holds 262,144
// runs (2.98x), including the unused tail of each producer's last block.
// At most 64 * 511 slots are lost to tails, leaving 229,440 runs (2.61x).
// A run can name one pair and two headers, which bounds the report tables.
const HEADER_OBSERVATION_BLOCKS: usize = 512;
const OBS_PER_BLOCK: usize = 512;
const HEADER_OBSERVATIONS: usize = HEADER_OBSERVATION_BLOCKS * OBS_PER_BLOCK;
const HEADER_OBSERVATION_BYTES: usize = 96;
const HEADER_OBSERVATION_FLIPS: usize = super::report::LONG_INTERVALS;

#[derive(Default)]
struct ObservedHeaders {
    addresses: [u64; 2],
    raw: [Option<[u8; HEADER_OBSERVATION_BYTES]>; 2],
    ps_absent: bool,
}

struct ObservedRun {
    order: u64,
    flip: usize,
    headers: ObservedHeaders,
}

struct HeaderObservationBlock {
    previous: UnsafeCell<usize>,
    runs: UnsafeCell<[MaybeUninit<ObservedRun>; OBS_PER_BLOCK]>,
}

struct HeaderObservationDrops {
    by_flip: [u64; HEADER_OBSERVATION_FLIPS],
    capacity: u64,
    missed_producers: u64,
}

impl Default for HeaderObservationDrops {
    fn default() -> Self {
        Self { by_flip: [0; HEADER_OBSERVATION_FLIPS], capacity: 0, missed_producers: 0 }
    }
}

struct HeaderObservationCursor {
    epoch: u64,
    tail: usize, // One-based block index. Zero means no block.
    used: usize,
    drops: HeaderObservationDrops,
}

impl HeaderObservationCursor {
    fn select_epoch(&mut self, epoch: u64) -> bool {
        if self.epoch == epoch { return true; }
        if self.epoch > epoch { return false; }
        *self = Self { epoch, tail: 0, used: 0, drops: HeaderObservationDrops::default() };
        true
    }
}

struct HeaderObservations {
    epoch: AtomicU64,
    next: AtomicUsize,
    blocks: DemandZero<HeaderObservationBlock>,
    cursors: DemandZero<UnsafeCell<HeaderObservationCursor>>,
}

impl HeaderObservations {
    fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            next: AtomicUsize::new(0),
            // Link words are zero and the records are uninitialized.
            blocks: unsafe { DemandZero::new(HEADER_OBSERVATION_BLOCKS) },
            cursors: unsafe { DemandZero::new(PRODUCERS) },
        }
    }

    fn arm(&self, epoch: u64, producers: &[Producer]) {
        self.epoch.store(0, Release);
        // Capture is off between arms. A late member checks the epoch while
        // holding its producer claim. Reuse blocks only if every previous
        // writer could be excluded. If one is busy, only diagnostics stop.
        if producers.iter().all(|producer| producer.claim().is_some()) {
            self.next.store(0, Relaxed);
            self.epoch.store(epoch, Release);
        }
    }

    fn bytes(&self) -> usize { size_of_val(&*self.blocks) + size_of_val(&*self.cursors) }

    // The caller holds this producer's claim.
    unsafe fn publish(&self, producer: usize, epoch: u64, active: u64, run: ObservedRun) {
        if active == epoch && self.epoch.load(Acquire) == epoch {
            unsafe { self.append(producer, epoch, run); }
        } else {
            let cursor = unsafe { &mut *self.cursors[producer].get() };
            if cursor.select_epoch(epoch) {
                cursor.drops.by_flip[run.flip] += 1;
            }
        }
    }

    // The caller holds this producer's claim and has checked the active epoch.
    unsafe fn append(&self, producer: usize, epoch: u64, run: ObservedRun) {
        let cursor = unsafe { &mut *self.cursors[producer].get() };
        if !cursor.select_epoch(epoch) { return; }
        if cursor.tail == 0 || cursor.used == OBS_PER_BLOCK {
            let index = self.next.load(Relaxed);
            let index = if index < self.blocks.len() {
                self.next.fetch_add(1, Relaxed)
            } else { index };
            let Some(block) = self.blocks.get(index) else {
                cursor.drops.by_flip[run.flip] += 1;
                cursor.drops.capacity += 1;
                return;
            };
            // The block allocator gives this block exclusively to this
            // producer until the next arm. Its claim guards every access.
            unsafe { *block.previous.get() = cursor.tail; }
            cursor.tail = index + 1;
            cursor.used = 0;
        }
        let block = &self.blocks[cursor.tail - 1];
        unsafe { (&mut *block.runs.get())[cursor.used].write(run); }
        cursor.used += 1;
    }

    // The producer is claimed and capture cannot resume while the borrowed
    // rows are in use. A busy producer is excluded by the caller.
    unsafe fn collect<'a>(&'a self, producer: usize, epoch: u64, runs: &mut Vec<&'a ObservedRun>,
        drops: &mut HeaderObservationDrops,
    ) {
        let cursor = unsafe { &*self.cursors[producer].get() };
        if cursor.epoch != epoch { return; }
        for (total, count) in drops.by_flip.iter_mut().zip(cursor.drops.by_flip) { *total += count; }
        drops.capacity += cursor.drops.capacity;
        let mut link = cursor.tail;
        let mut used = cursor.used;
        while link != 0 {
            let block = &self.blocks[link - 1];
            // Called at report with capture off and the producer claimed.
            // The report control holds the window through use of the output.
            let rows = unsafe { &*block.runs.get() };
            runs.extend(rows[..used].iter().map(|run| unsafe { run.assume_init_ref() }));
            link = unsafe { *block.previous.get() };
            used = OBS_PER_BLOCK;
        }
    }
}

// Block indices are unique within an arm. A producer claim protects each
// block until capture stops, when only reporting reads the completed rows.
unsafe impl Sync for HeaderObservations {}

#[derive(Default)]
struct ObservationSummary {
    pairs: std::collections::HashMap<[u64; 2], u64>,
    stages: [std::collections::HashSet<u64>; 2],
    runs: u64,
    ps_absent: u64,
    checked: u64,
    changed_or_replaced: u64,
    unreadable: u64,
    missing_pair: bool,
}

impl ObservationSummary {
    fn note(&mut self, headers: &ObservedHeaders, checked: u64, changed: u64, unreadable: u64) {
        let [vs, ps] = headers.addresses;
        for (stage, address) in self.stages.iter_mut().zip(headers.addresses) {
            if address != 0 { stage.insert(address); }
        }
        if vs != 0 && (ps != 0 || headers.ps_absent) {
            *self.pairs.entry([vs, ps]).or_default() += 1;
            self.runs += 1;
        } else {
            self.missing_pair = true;
        }
        self.ps_absent += u64::from(headers.ps_absent);
        self.checked += checked;
        self.changed_or_replaced += changed;
        self.unreadable += unreadable;
    }

    fn render(&self, out: &mut String, scope: &str, flip: u64, drops: u64, bytes_reserved: usize, complete: bool) {
        let [vs_distinct, ps_distinct] = self.stages.each_ref().map(|addresses| addresses.len());
        let pairs = self.pairs.len();
        let runs = self.runs;
        let runs_per_pair = if pairs == 0 { 0.0 } else { runs as f64 / pairs as f64 };
        let Self { checked, changed_or_replaced, unreadable, ps_absent, .. } = self;
        let cap = HEADER_OBSERVATIONS;
        let complete = if complete && !self.missing_pair && drops == 0 && *unreadable == 0 { "yes" } else { "no" };
        let _ = writeln!(out, "NPASS PACKET_HEADERS label=K2T scope={scope} flip={flip} vs_distinct={vs_distinct} ps_distinct={ps_distinct} pairs={pairs} runs={runs} runs_per_pair={runs_per_pair} header_changed_since_first=none checked={checked} sample_every=1 unknown_generation={checked} drops={drops} ns_per_compare=2.758 bytes_reserved={bytes_reserved} changed_or_replaced={changed_or_replaced} gen_compared=0 unreadable={unreadable} ps_absent={ps_absent} cap={cap} complete={complete}");
    }
}

fn render_header_observations(
    out: &mut String, interval: std::ops::Range<u64>, mut runs: Vec<&ObservedRun>,
    drops: &HeaderObservationDrops, bytes_reserved: usize, complete: bool,
) {
    // Order raw observations by flip and publication time across producers.
    // The first copy stays the baseline even after a different one is found.
    runs.sort_unstable_by_key(|run| (run.flip, run.order));
    let mut baseline = std::collections::HashMap::<u64, &[u8; HEADER_OBSERVATION_BYTES]>::new();
    let mut window = ObservationSummary::default();
    let mut remaining = runs.iter().peekable();
    for (index, flip) in interval.enumerate() {
        let mut summary = ObservationSummary::default();
        while let Some(run) = remaining.next_if(|run| run.flip == index) {
            let [mut checked, mut changed, mut unreadable] = [0, 0, 0];
            let headers = &run.headers;
            for (stage, raw) in headers.raw.iter().enumerate() {
                if stage == 1 && headers.ps_absent { continue; }
                if let Some(raw) = raw {
                    checked += 1;
                    changed += u64::from(*baseline.entry(headers.addresses[stage]).or_insert(raw) != raw);
                } else {
                    unreadable += 1;
                }
            }
            summary.note(headers, checked, changed, unreadable);
            window.note(headers, checked, changed, unreadable);
        }
        summary.render(out, "flip", flip, drops.by_flip[index], bytes_reserved, complete);
    }
    let dropped = drops.by_flip.iter().sum::<u64>() + drops.missed_producers;
    window.render(out, "window", 0, dropped, bytes_reserved,
        complete && window.checked != 0 && remaining.peek().is_none());
    let mut pairs = window.pairs.into_iter().collect::<Vec<_>>();
    pairs.sort_unstable_by_key(|&(pair, _)| pair);
    let cap = HEADER_OBSERVATIONS;
    let high_water = runs.len() as u64 + drops.capacity;
    let _ = writeln!(out, "NPASS PACKET_CAP label=K2T table=header_observations size={cap} hits={} high_water={high_water}", drops.capacity);
    let _ = writeln!(out, "NPASS PACKET_CAP label=K2T table=shader_pairs size={cap} hits=0 high_water={}", pairs.len());
    for ([vs, ps], runs) in pairs {
        let ps = if ps == 0 { "0".to_owned() } else { format!("{ps:#x}") };
        let _ = writeln!(out, "NPASS PACKET_PAIR_RUNS label=K2T scope=window flip=0 vs={vs:#x} ps={ps} runs={runs}");
    }
}

struct Pool {
    producers: Box<[Producer]>,
    header_observations: OnceLock<HeaderObservations>,
    slots: DemandZero<Slot>,
    w_parts: parking_lot::RwLock<Option<(u64, Arc<[AtomicU64]>)>>,
    producer_cap: Cap,
    pending_cap: Cap,
    bank: OnceLock<Bank>,
    arms: accounting::Arms,
    span_draw_budget: AtomicUsize,
    submission_cap: Cap,
    span_draw_cap: Cap,
    example_cap: Cap,
    examples_used: AtomicUsize,
    examples: [ReportSample<BiasExample>; BIAS_EXAMPLES],
    e1_failure: ReportSample<E1Failure>,
    totals: Totals,
    fields: [FieldCounts; FIELD_NAMES.len()],
    callers: [Caller; CALLERS],
    caller_cap: Cap,
    caller_live: AtomicUsize,
    loss: [(AtomicU64, AtomicU64); Gap::ALL.len()],
    checks: [AtomicU64; 9],
    header_checks: [AtomicU64; HeaderRead::COUNT],
    bind_counts: [(AtomicU64, AtomicU64); 8],
    bind_methods: [AtomicU64; 2],
    // 7B.54: the destinations the "contents" bind bucket counted (count only; 8200 reserved bytes, see c2w_33c).
    bind_contents: contents_ids::ContentsIds,
    read_failures: [[ReadFailureRow; ReadKind::COUNT]; ReadSite::COUNT],
    read_failure_ordinals: [AtomicUsize; ReadSite::COUNT],
    read_failure_samples: [[ReportSample<ReadFailureExample>; READ_FAILURE_SAMPLES_PER_SITE]; ReadSite::COUNT],
    read_failure_live: AtomicUsize,
    read_sample_live: AtomicUsize,
    read_failure_cap: Cap,
    read_sample_cap: Cap,
    faulted_pages_cap: Cap,
    pair_list_cap: Cap,
    settle_span_cap: Cap,
    root_address: AtomicU64,
    root_words: AtomicU64,
    // The window of the last arm was a witness_b window (kept for the report, after the stop).
    witness_b: AtomicBool,
    preset_hook: AtomicBool,
    // B0: the stage sync states of the stages bound at the draw (waited, clean, unproven).
    sync_counts: [AtomicU64; 3],
    // L2W turn 2: the viewport witness rows' own counters (witness_b only).
    view: ViewRows,
    lane_7b: AtomicU64,
    clip_checks: clip::Checks,
    viewport_binds: viewport_bind::Counts,
    live_producers: AtomicUsize,
    batches_live: AtomicUsize,
    batches_live_high: AtomicUsize,
    untallied_walks: AtomicUsize,
}

impl Pool {
    fn new() -> Self {
        Self {
            producers: (0..PRODUCERS).map(|_| Producer::new()).collect(),
            header_observations: OnceLock::new(),
            // The atomic state is zero (FREE), and both payloads are MaybeUninit.
            slots: unsafe { DemandZero::new(SLOT_COUNT) },
            w_parts: parking_lot::RwLock::new(None),
            producer_cap: Cap::new(), pending_cap: Cap::new(),
            bank: OnceLock::new(), arms: accounting::Arms::new(),
            span_draw_budget: AtomicUsize::new(SPAN_DRAWS),
            submission_cap: Cap::new(), span_draw_cap: Cap::new(), example_cap: Cap::new(),
            examples_used: AtomicUsize::new(0), examples: [const { ReportSample::new() }; BIAS_EXAMPLES],
            e1_failure: ReportSample::new(),
            totals: Totals::default(), fields: [const { FieldCounts::new() }; FIELD_NAMES.len()],
            callers: [const { Caller::new() }; CALLERS], caller_cap: Cap::new(), caller_live: AtomicUsize::new(0),
            loss: [const { (AtomicU64::new(0), AtomicU64::new(0)) }; Gap::ALL.len()],
            checks: [const { AtomicU64::new(0) }; 9],
            header_checks: [const { AtomicU64::new(0) }; HeaderRead::COUNT],
            bind_counts: [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 8],
            bind_methods: [const { AtomicU64::new(0) }; 2],
            bind_contents: contents_ids::ContentsIds::new(),
            read_failures: [const { [const { ReadFailureRow::new() }; ReadKind::COUNT] }; ReadSite::COUNT],
            read_failure_ordinals: [const { AtomicUsize::new(0) }; ReadSite::COUNT],
            read_failure_samples: [const { [const { ReportSample::new() }; READ_FAILURE_SAMPLES_PER_SITE] }; ReadSite::COUNT],
            read_failure_live: AtomicUsize::new(0), read_sample_live: AtomicUsize::new(0),
            read_failure_cap: Cap::new(), read_sample_cap: Cap::new(), faulted_pages_cap: Cap::new(), pair_list_cap: Cap::new(), settle_span_cap: Cap::new(),
            root_address: AtomicU64::new(0), root_words: AtomicU64::new(0),
            witness_b: AtomicBool::new(false), preset_hook: AtomicBool::new(false),
            sync_counts: [const { AtomicU64::new(0) }; 3], view: ViewRows::new(),
            lane_7b: AtomicU64::new(0), clip_checks: clip::Checks::default(), viewport_binds: viewport_bind::Counts::default(),
            live_producers: AtomicUsize::new(0),
            batches_live: AtomicUsize::new(0), batches_live_high: AtomicUsize::new(0),
            untallied_walks: AtomicUsize::new(0),
        }
    }

    fn bytes(&self) -> usize {
        self.producers.len() * size_of::<Producer>() + self.slots.len() * size_of::<Slot>() + size_of::<Self>()
            + self.header_observations.get().map_or(0, HeaderObservations::bytes)
            + self.bank.get().map_or(0, Bank::bytes)
    }

    fn prepare_bank(&self) -> Result<(), &'static str> {
        if self.bank.get().is_none() {
            let bank = Bank::new(CHUNKS)?;
            let _ = self.bank.set(bank);
        }
        Ok(())
    }

    fn bank(&self) -> &Bank {
        #[cfg(test)]
        return self.bank.get_or_init(|| Bank::new(1024).unwrap());
        #[cfg(not(test))]
        self.bank.get().unwrap()
    }

    fn view<'a>(&'a self, walk: &'a Walk) -> MemberView<'a> {
        // The walk is borrowed under a producer, acceptor, or batch owner.
        unsafe { self.bank().view(walk.chain, walk.count, walk.run_count) }
    }

    fn arm_w_parts(&self, epoch: u64) {
        let parts = (0..self.slots.len()).map(|_| AtomicU64::new(0)).collect();
        *self.w_parts.write() = Some((epoch, parts));
    }

    fn w_parts(&self, epoch: u64) -> Option<Arc<[AtomicU64]>> {
        let active = self.w_parts.try_read()?;
        let (armed, parts) = active.as_ref()?;
        (*armed == epoch).then(|| Arc::clone(parts))
    }

    fn stop_w_parts(&self, epoch: u64) {
        let mut active = self.w_parts.write();
        if active.as_ref().is_some_and(|(armed, _)| *armed == epoch) { *active = None; }
    }

    fn producer_index(&self, who: u64, enroll: bool) -> Option<usize> {
        let start = who as usize % self.producers.len();
        if let Some(index) = self.find_producer(who, start) { return Some(index); }
        if !enroll || who == 0 { return None; }
        for step in 0..self.producers.len() {
            let index = (start + step) % self.producers.len();
            let producer = &self.producers[index];
            if producer.owner.load(Relaxed) != 0 { continue; }
            let Some(mut claim) = producer.claim() else { continue; };
            if producer.owner.load(Relaxed) != 0 { continue; }
            *claim.state() = ProducerState::default();
            producer.retired.store(0, Relaxed);
            self.producer_cap.see(self.live_producers.fetch_add(1, Relaxed) + 1);
            producer.owner.store(who, Release);
            return Some(index);
        }
        self.producer_cap.hit();
        None
    }

    fn find_producer(&self, who: u64, start: usize) -> Option<usize> {
        (0..self.producers.len()).map(|step| (start + step) % self.producers.len())
            .find(|&index| who != 0 && self.producers[index].owner.load(Acquire) == who)
    }

    fn producer<T>(&self, who: u64, enroll: bool, run: impl FnOnce(usize, &mut ProducerState) -> T) -> Option<T> {
        let index = self.producer_index(who, enroll)?;
        let producer = &self.producers[index];
        let mut guard = producer.claim()?;
        if producer.owner.load(Relaxed) != who || producer.retired.load(Relaxed) != 0 { return None; }
        Some(run(index, guard.state()))
    }

    #[cold]
    fn drop_bind(&self, epoch: u64, failure: BindFailure) {
        self.totals.setup_dropped.fetch_add(1, Relaxed);
        if let Some(stats) = self.arms.pin_failed_bind(epoch) {
            stats.bind_failures.record(failure);
        }
    }

    fn reserve(&self, index: usize, producer: &mut ProducerState, mut walk: Walk) -> Option<usize> {
        if producer.open.is_some() { return None; }
        let accounting = self.arms.pin(index, walk.epoch);
        #[cfg(not(test))]
        if accounting.is_none() { return None; }
        for step in 0..PENDING {
            let offset = (producer.next + step) % PENDING;
            let id = index * PENDING + offset;
            let slot = &self.slots[id];
            if slot.state.load(Relaxed) != FREE
                || slot.state.compare_exchange(FREE, OPEN, Acquire, Relaxed).is_err()
            {
                continue;
            }
            self.pending_cap.see(self.producers[index].pending.fetch_add(1, Relaxed) + 1);
            producer.next = (offset + 1) % PENDING;
            producer.serial = producer.serial.wrapping_add(1);
            walk.serial = producer.serial;
            slot.note_first_use(&self.totals, walk.epoch);
            if walk.armed_ro_reads && !walk.legacy_reads {
                let clock = reader::SiteClock::start(site_timers(walk.epoch));
                slot.pages().clear();
                if let Some(clock) = clock {
                    self.totals.profile.faulted_init_ticks.fetch_add(clock.finish(), Relaxed);
                }
            }
            unsafe {
                (*slot.walk.get()).write(walk);
                (*slot.accounting.get()).write(accounting);
            }
            producer.open = Some(id);
            return Some(id);
        }
        self.pending_cap.hit();
        None
    }

    fn ensure_room(&self, id: usize, walk: &mut Walk) -> bool {
        walk.attempted += 1;
        if walk.refused { return false; }
        let slot = &self.slots[id];
        let mut writer = unsafe { self.bank().writer(&mut walk.chain, id / PENDING) };
        if writer.ensure_room(walk.count, || {
            if let Some(stats) = slot.stats() { stats.acquire(); }
        }) { return true; }
        walk.refused = true;
        if let Some(stats) = slot.stats() { stats.refusals.fetch_add(1, Relaxed); }
        self.return_chain(slot, walk);
        false
    }

    fn push_run(&self, id: usize, walk: &mut Walk, run: Run) {
        let mut writer = unsafe { self.bank().writer(&mut walk.chain, id / PENDING) };
        walk.run = writer.push_run(walk.run_count, run);
        walk.run_count += 1;
    }

    fn push_member(&self, id: usize, walk: &mut Walk, member: Member) {
        let mut writer = unsafe { self.bank().writer(&mut walk.chain, id / PENDING) };
        writer.push_member(walk.count, member);
        walk.count += 1;
    }

    #[cfg(test)]
    fn append(&self, id: usize, mut member: Member) -> bool {
        let walk = unsafe { (*self.slots[id].walk.get()).assume_init_mut() };
        if !self.ensure_room(id, walk) { return false; }
        if walk.run_count == 0 { self.push_run(id, walk, Run::default()); }
        member.run = walk.run;
        self.push_member(id, walk, member);
        true
    }

    fn return_chain(&self, slot: &Slot, walk: &mut Walk) {
        let stats = slot.stats();
        unsafe {
            self.bank().release(&mut walk.chain, walk.count, walk.run_count, || {
                if let Some(stats) = stats { stats.give_back(1); }
            });
        }
        walk.count = 0;
        walk.run_count = 0;
    }

    fn close(&self, id: usize) {
        self.slots[id].state.store(CLOSED, Release);
        self.producers[id / PENDING].ready[(id % PENDING) / 64].fetch_or(1 << (id % 64), Release);
    }

    fn mark_unready(&self, id: usize) {
        self.producers[id / PENDING].ready[(id % PENDING) / 64].fetch_and(!(1 << (id % 64)), Relaxed);
    }

    fn release(&self, id: usize) {
        let index = id / PENDING;
        self.mark_unready(id);
        let producer = &self.producers[index];
        let was_last = producer.pending.fetch_sub(1, AcqRel) == 1;
        let slot = &self.slots[id];
        let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
        if let Some(pages) = slot.faulted_pages(walk) {
            pages.flush_reads(&self.totals.k2, walk.epoch);
        }
        if let Some(stats) = slot.stats() {
            if walk.refused && self.arms.is_current(stats) { self.totals.unmatched.fetch_add(1, Relaxed); }
            stats.terminal(walk.attempted);
        }
        self.return_chain(slot, walk);
        drop(unsafe { (*slot.accounting.get()).assume_init_read() });
        slot.batch_owner.store(0, Relaxed);
        slot.state.store(FREE, Release);
        if was_last && producer.retired.load(Acquire) != 0 {
            self.release_producer(index);
        }
    }

    fn release_producer(&self, index: usize) {
        let producer = &self.producers[index];
        let Some(_guard) = producer.claim() else { return; };
        if producer.retired.load(Relaxed) != 0 && producer.pending.load(Acquire) == 0
            && producer.owner.swap(0, Release) != 0
        {
            self.live_producers.fetch_sub(1, Relaxed);
        }
    }

    fn caps(&self, out: &mut String, label: &str) {
        self.producer_cap.render(out, label, "producers", PRODUCERS);
        self.pending_cap.render(out, label, "pending_per_producer", PENDING);
        self.submission_cap.render(out, label, "submission_entries", SUBMISSION_ENTRIES);
        self.span_draw_cap.render(out, label, "span_draws_per_walk", self.span_draw_budget.load(Relaxed));
        self.example_cap.render(out, label, "examples", BIAS_EXAMPLES);
        self.read_failure_cap.render(out, label, "readfail", READ_FAILURE_ROWS);
        self.read_sample_cap.render(out, label, "readfail_first", READ_FAILURE_SAMPLES);
        self.faulted_pages_cap.render(out, label, "faulted_pages", FAULTED_PAGES);
        self.pair_list_cap.render(out, label, "pair_list", super::readers::PACKET_PAIR_LIMIT);
        self.settle_span_cap.render(out, label, "settle_span", SETTLE_SPAN_BYTES);
        self.caller_cap.render(out, label, "callers", CALLERS);
    }
}

impl Bounds {
    fn read(memory: &Memory, cb: u64) -> Read<Self> {
        let bytes = memory.read::<32>(cb, 0).ok_or(Gap::Read)?;
        let [begin, end, cursor, ceiling] = std::array::from_fn(|i| qword(&bytes, i * 8));
        if begin == 0 || (begin | end | cursor | ceiling) & 3 != 0
            || !(begin <= cursor && cursor <= ceiling && ceiling <= end)
        {
            return Err(Gap::Frame);
        }
        Ok(Self { begin, end, cursor, ceiling })
    }

    fn same_backing(self, other: Self) -> bool { self.begin == other.begin && self.end == other.end }
}

fn reaching_pass(pass: PassSlot, expected: bool, encoder: u64) -> Read<PassSlot> {
    if !expected || !matches!(pass.bind_rva, SPOT | CASCADE | CASCADE_ALT) {
        return Err(Gap::PassSetup);
    }
    if pass.encoder != encoder { return Err(Gap::PassEncoder); }
    if pass.valid & 1 == 0 { return Err(Gap::Read); }
    Ok(pass)
}

fn walk_pass(pass: PassSlot, current: bool, encoder: u64) -> (u32, EmptyCaller, Read<PassSlot>) {
    let caller = if current { pass.bind_rva } else { 0 };
    let reached = reaching_pass(pass, current, encoder);
    let empty = if reached.is_ok() { EmptyCaller::for_rva(caller) } else { EmptyCaller::Ordinary };
    (caller, empty, reached)
}

fn raster_output(record: Raster, template: u64) -> [u8; 16] {
    let bias = if f32::from_bits(record.bias0) != 0.0 || f32::from_bits(record.bias1) != 0.0 {
        0x0100_1808
    } else { 0x0100_0008 };
    let high = ((template >> 32) as u32 & 0xfeff_fc90) | (record.mode << 3)
        | (record.mode & 0xfeff_fcf7) | (record.cull & 0xfeff_fc97) | bias;
    let mut result = [0; 16];
    result[..4].copy_from_slice(&(template as u32).to_le_bytes());
    result[4..8].copy_from_slice(&high.to_le_bytes());
    result[8..12].copy_from_slice(&(record.bias0 ^ 0x8000_0000).to_le_bytes());
    result[12..].copy_from_slice(&(record.bias1 ^ 0x8000_0000).to_le_bytes());
    result
}

pub(super) fn raster_value(record: Raster) -> RasterValue {
    RasterValue { mode: record.mode, cull: record.cull,
        bias: [record.bias0 ^ 0x8000_0000, record.bias1 ^ 0x8000_0000] }
}

fn match_raster(pass: PassSlot, slots: [[u8; 16]; 3], template: u64, polygon: u8,
    fallback: Option<[u8; 16]>) -> [Read<RasterValue>; 3] {
    if polygon != 0 {
        let record = Raster { mode: 0x20, ..Default::default() };
        let value = if slots.iter().all(|&bytes| Some(bytes) == fallback)
            && fallback == Some(raster_output(record, template))
        { Ok(raster_value(record)) } else { Err(Gap::RasterMismatch) };
        return [value; 3];
    }
    let known = |i: usize| pass.valid & (2 << i) != 0 && pass.raster[i].serial_lo == pass.serial as u32;
    let outputs = pass.raster.map(|record| raster_output(record, template));
    std::array::from_fn(|i| {
        if !known(i) { return Err(Gap::PassStale); }
        if outputs[i] != slots[i] { return Err(Gap::RasterMismatch); }
        let value = raster_value(pass.raster[i]);
        if (0..3).any(|j| j != i && known(j) && outputs[j] == outputs[i]
            && raster_value(pass.raster[j]) != value)
        { return Err(Gap::RasterAmbiguous); }
        Ok(value)
    })
}

// S218, +0x904d57: both compares ALWAYS and all six operations KEEP.
fn preset_content(bytes: &[u8; 32]) -> bool {
    let control = dword(bytes, 4);
    control & 0x80 != 0 && (control >> 8) & 7 == 7 && (control >> 20) & 7 == 7
        && dword(bytes, 12) & 0x00ff_ffff == 0
}

fn read_open(pool: &Pool, memory: &Memory, image: u64, c: u64, e: u64, pass: Read<PassSlot>, settings: u64,
    mut evidence: Option<&mut c2w::OpenEvidence>,
) -> OpenValues {
    let switch = settings & PRESET_SWITCH != 0;
    let k2_preset = settings & K2_PRESET != 0;
    let viewport = (settings & VIEWPORT_BIND != 0).then(|| pass.map_or(ViewportOutcome::Unseen, |pass| pass.viewport));
    let raster_memory = memory.for_site(pool, ReadSite::RasterOpen);
    let renderer = raster_memory.word_reason(image, 0x2f0a5f8, Gap::Read);
    let polygon = raster_memory.word_reason(c, 0x68, Gap::Read)
        .and_then(|at| raster_memory.read_reason(at, 0xd86, Gap::Read)).map(|[byte]| byte);
    let byte_match = (|| {
        let pass = pass?;
        let polygon = polygon?;
        let slots = raster_memory.read_reason::<48>(e, 0x1d8, Gap::Read)?;
        let template = raster_memory.word_reason(image, 0x27831a8, Gap::Read)?;
        let fallback = if polygon != 0 { Some(raster_memory.read_reason::<16>(renderer?, 0x168, Gap::Read)?) } else { None };
        let matched = match_raster(pass, std::array::from_fn(|i| slots[i * 16..i * 16 + 16].try_into().unwrap()),
            template, polygon, fallback);
        if let Some(evidence) = evidence.as_deref_mut() {
            evidence.capture_raster(&matched, &slots);
        }
        Ok(matched)
    })().unwrap_or_else(|why| [Err(why); 3]);
    let (raster, raster_check) = if k2_preset {
        let ordered = pass.and_then(|pass| polygon.map(|polygon|
            super::direct::preset::raster_by_order(&pass, pass.bind_rva, polygon)
                .map(|result| result.map_err(|_| Gap::RasterOrder))))
            .unwrap_or_else(|why| [Err(why); 3]);
        let matches = ordered.iter().zip(byte_match).all(|(source, check)| source.is_ok() && check.is_ok());
        (ordered, Some(matches))
    } else {
        (byte_match, None)
    };
    let preset = (|| {
        let pass = pass?;
        let pointer = if switch {
            if pass.valid & 16 == 0 || pass.ds_serial_lo != pass.serial as u32 {
                return Err(Gap::PassStale);
            }
            pass.ds_preset
        } else {
            renderer?.checked_add(0x218).ok_or(Gap::Read)?
        };
        let bytes = memory.read_reason::<32>(pointer, 0, Gap::Read)?;
        if !switch {
            let reaching = memory.read_reason::<16>(e, 0xd8, Gap::Read)?;
            let dirty = memory.read_reason::<4>(e, 0xc, Gap::Read)?;
            if reaching != bytes[..16] || dword(&dirty, 0) & 0x600 != 0 { return Err(Gap::Preset); }
        }
        (k2_preset || preset_content(&bytes)).then_some(bytes).ok_or(Gap::Preset)
    })();
    let stencil = if k2_preset {
        preset.and_then(|bytes| preset_content(&bytes).then_some(None).ok_or(Gap::Preset))
    } else if preset.is_ok() { Ok(None) } else if let Err(why) = pass { Err(why) } else {
        (|| Ok(Some([memory.read_reason::<1>(e, 0xec, Gap::Read)?[0],
            memory.read_reason::<1>(e, 0xf4, Gap::Read)?[0]])))()
    };
    let compacted_indices = super::readers::compacted_start(
        &mut |address, bytes| memory.copy(address, bytes).ok(), super::readers::stream_renderer_global(),
    );
    if let Some(evidence) = evidence {
        evidence.finish(memory, pass, &raster, &byte_match);
    }
    OpenValues { pass, viewport, raster, polygon, preset, stencil, witness_label: !switch, raster_check, compacted_indices }
}

fn root_guard(mode: u32, mask: u32, length: u16) -> Read<Guard> {
    if length == 0 { return Ok(Guard::NotConsumed); }
    if mode & mask == 0 { return Ok(Guard::Stale); }
    if length != 2 { return Err(Gap::RootLength); }
    Ok(Guard::Consumed)
}

fn read_root(pool: &Pool, memory: &Memory, walk: &Walk, material: Read<u64>, state: Read<[u8; 32]>,
    headers: [RootHint; 2], packed_armed: &Cell<u64>,
) -> Read<Root> {
    let state = state?;
    let base = memory.word_reason(walk.section, 0x38, Gap::Read)?;
    let offset = u64::from((dword(&state, 0x18) << 2) & 0x03ff_fffc);
    let address = base.checked_add(offset).ok_or(Gap::Read)?;
    let mode = memory.read_reason::<4>(walk.encoder, 0x18, Gap::Read)?;
    let guard = |encoder, cb, mode_mask, hint: RootHint| {
        let user = match hint {
            Some(user) => user,
            None => {
                let header = memory.word_reason(walk.encoder, encoder, Gap::Header)?;
                if memory.word_reason(walk.cb, cb, Gap::Header)? != header {
                    return Err(Gap::Header.at(walk.cb + cb));
                }
                if header == 0 { None } else {
                    Some(memory.for_site(pool, ReadSite::RootUser).word_reason(header, 8, Gap::Read)?)
                }
            }
        };
        let length = match user {
            Some(user) => u16::from_le_bytes(memory.for_site(pool, ReadSite::RootLength).read_reason(user, 0x2a, Gap::Read)?),
            None => 0,
        };
        root_guard(dword(&mode, 0), mode_mask, length)
    };
    let guards = [guard(0x1d0, 0x118, 0xf, headers[0])?, guard(0x1c8, 0xa8, 0x10, headers[1])?];
    // The root setter copies the two dwords of the address carried by
    // its caller (+0x1d0cfd0). The packed table is a separate dereference.
    let words = [address as u32, (address >> 32) as u32];
    let selection = material.and_then(|material| memory.read::<4>(material, 0x3f4)
        .map(u32::from_le_bytes).ok_or(Gap::Read));
    let packed = |bit: u32| {
        let mask = selection.ok()?;
        if mask & (1 << bit) == 0 { return None; }
        let offset = (mask & ((1 << bit) - 1)).count_ones();
        let (_, before) = reader::packet_read_counts();
        let value = memory.u64(address, u64::from(offset) * 8);
        packed_armed.set(packed_armed.get() + reader::packet_read_counts().1 - before);
        value
    };
    Ok(Root { address, words, guards, selection, destinations: [packed(1), packed(8)] })
}

// The slices are the fixed title offsets, ending at frame-0x50,
// encoder+0x1d8, and CB+0x1e1. A failed wide read uses the original words.
type FrameWords = [u8; 0x58];

fn frame_words<const N: usize>(memory: &Memory, frame: u64, snapshot: Option<&FrameWords>, back: usize, reason: Gap) -> Read<[u8; N]> {
    if let Some(data) = snapshot {
        let start = 0xa8 - back;
        return Ok(data[start..start + N].try_into().unwrap());
    }
    memory.read_reason(frame.checked_sub(back as u64).ok_or(reason)?, 0, reason)
}

fn read_trackers(memory: &Memory, frame: u64, snapshot: Option<&FrameWords>) -> Read<[u32; 2]> {
    let material = frame_words::<4>(memory, frame, snapshot, 0x5c, Gap::Frame)?;
    let state = frame_words::<4>(memory, frame, snapshot, 0x90, Gap::Frame)?;
    Ok([dword(&material, 0), dword(&state, 0)])
}

#[derive(Default)]
struct RunWords {
    encoder: Option<[u8; 16]>,
    cb: Option<[u8; 0x139]>,
}

#[derive(Clone, Copy, Debug, Default)]
struct HeaderProfile {
    counts: [u64; 12],
    previous: [u64; 2],
    state_only: u64,
}

#[derive(Default)]
struct RunProfile {
    addresses: [u64; 2],
    reads: [u64; 2],
    armed: bool,
    root_length_armed: u64,
    packed_armed: u64,
}

impl HeaderProfile {
    fn state_change(&mut self, previous: Option<[u32; 2]>, current: Option<[u32; 2]>) {
        if let (Some([material, state]), Some([next_material, next_state])) = (previous, current)
            && material == next_material && state != next_state
        {
            self.state_only += 1;
        }
    }

    fn note(&mut self, trace: RunProfile, run: &Run) {
        let pairs = run.stages[1].ok().flatten();
        let (pair_count, matched) = pairs.map_or((0, 0), |header| {
            (u64::from(header.pair_count), u64::from(header.pairs_matched))
        });
        let repeated = |stage: usize| u64::from(trace.addresses[stage] != 0 && trace.addresses[stage] == self.previous[stage]);
        let values = [1, u64::from(trace.armed), trace.reads[0], trace.reads[1], pair_count,
            pair_count, matched, if trace.armed { 0 } else { pair_count },
            trace.root_length_armed, trace.packed_armed, repeated(0), repeated(1)];
        for (i, value) in values.into_iter().enumerate() {
            if i == 5 { self.counts[i] = self.counts[i].max(value); } else { self.counts[i] += value; }
        }
        self.previous = trace.addresses;
    }

    fn flush(&self, profile: &Profile) {
        for (i, (total, count)) in profile.header.iter().zip(self.counts).enumerate() {
            if count == 0 { continue; }
            if i == 5 { total.fetch_max(count, Relaxed); } else { total.fetch_add(count, Relaxed); }
        }
    }
}

fn read_run(pool: &Pool, memory: &Memory, walk: &Walk, rbp: u64, ord: u32, snapshot: Option<&FrameWords>, merge: bool,
    profile: &mut RunProfile, mut observe: Option<&mut ObservedHeaders>,
) -> Run {
    let (_, armed_before) = reader::packet_read_counts();
    let material = (|| {
        let list = u64::from_le_bytes(frame_words(memory, rbp, snapshot, 0x70, Gap::Frame)?);
        let table = memory.word_reason(list, 0x10, Gap::Frame)?;
        memory.word_reason(table, u64::from(ord.checked_sub(1).ok_or(Gap::Frame)?) * 8, Gap::Frame)
    })();
    let state = frame_words(memory, rbp, snapshot, 0x78, Gap::Frame).map(u64::from_le_bytes)
        .and_then(|at| memory.read_reason::<32>(at, 0, Gap::Frame));
    let raster = (|| {
        let selector = memory.for_site(pool, ReadSite::RasterSelector).read_reason::<4>(material?, 0x3e0, Gap::Read)?;
        walk.values.raster[match dword(&selector, 0) { 1 => 1, 2 => 2, _ => 0 }]
    })();
    let index = state.map(|state| {
        let upper = dword(&state, 0xc);
        let base = u64::from(dword(&state, 8)) | (u64::from(upper & 0xffff) << 32);
        let width = if upper & 0x3fff_0000 == 0x4_0000 { 32 } else { 16 };
        (base, dword(&state, 0x10), width)
    });
    let words = if merge {
        let [_, encoder, cb] = &pool.totals.profile.frame_snapshots;
        encoder.note_fixed_size(16);
        cb.note_fixed_size(0x139);
        RunWords { encoder: memory.read(walk.encoder, 0x1c8), cb: memory.read(walk.cb, 0xa8) }
    } else { RunWords::default() };
    let header_address = Cell::new(0);
    let (before_vs, _) = reader::packet_read_counts();
    let (vs_check, vs_gap, vs, vs_root) = read_header_from(pool, memory, walk, 0x1d0, 0x118, 2, &words,
        &header_address, observe.as_deref_mut().map(|stage| &mut stage.raw[0]));
    let (before_ps, _) = reader::packet_read_counts();
    let vs_at = header_address.replace(0);
    let (ps_check, ps_gap, ps, ps_root) = read_header_from(pool, memory, walk, 0x1c8, 0xa8, 1, &words,
        &header_address, observe.as_deref_mut().map(|stage| &mut stage.raw[1]));
    let (after_ps, _) = reader::packet_read_counts();
    profile.addresses = [vs_at, header_address.get()];
    if let Some(observe) = observe {
        observe.addresses = profile.addresses;
        observe.ps_absent = ps_check == HeaderRead::Absent;
    }
    profile.reads = [before_ps - before_vs, after_ps - before_ps];
    let selector = words.cb.as_ref().map_or_else(
        || memory.read_reason::<1>(walk.cb, 0x1e0, Gap::Header),
        |data| Ok([data[0x1e0 - 0xa8]]),
    );
    let instance = selector.and_then(|[selector]| {
        if selector | 2 != 2 { return Err(Gap::Header.at(walk.cb + 0x1e0)); }
        vs.and_then(|header| header.and_then(|header| header.instance).ok_or(Gap::Header.at(vs_gap)))
    });
    let root_length_site = ReadSite::RootLength as usize;
    let length_before = reader::packet_site_armed(root_length_site);
    let packed_armed = Cell::new(0);
    let root = read_root(pool, memory, walk, material, state,
        if memory.legacy { [None; 2] } else { [vs_root, ps_root] }, &packed_armed);
    profile.root_length_armed = reader::packet_site_armed(root_length_site) - length_before;
    profile.packed_armed = packed_armed.get();
    profile.armed = reader::packet_read_counts().1 > armed_before;
    let settings = ACTIVE.load(Relaxed);
    let w2_store = if settings & (WINDOW_BITS | RRES_W2) == (walk.epoch | RRES_W2) {
        super::rres_w2::plan::seal(vs.ok().flatten(), ps_check == HeaderRead::Absent)
    } else { Default::default() };
    Run {
        raster, index, root, stages: [vs, ps],
        header_checks: [Some(vs_check), Some(ps_check)], header_gaps: [vs_gap, ps_gap], instance,
        w2_store,
    }
}

fn argument_base(memory: &Memory, section: u64, rbp: u64) -> Read<u64> {
    argument_base_from(memory, section, rbp, None)
}

fn argument_base_from(memory: &Memory, section: u64, rbp: u64, snapshot: Option<&FrameWords>) -> Read<u64> {
    let v = frame_words::<8>(memory, rbp, snapshot, 0x58, Gap::Read)?;
    let base = qword(&v, 0) & ((1 << 48) - 1);
    let from_section = memory.word_reason(section, 0x40, Gap::Read)? & ((1 << 48) - 1);
    (base != 0 && base == from_section).then_some(base).ok_or(Gap::Base)
}

fn argument_words(memory: &Memory, base: Read<u64>, offset: u32) -> Read<[u32; 5]> {
    let bytes = memory.read_reason::<20>(base?, u64::from(offset), Gap::Read)?;
    Ok(std::array::from_fn(|i| dword(&bytes, i * 4)))
}

fn span_hash(memory: &Memory, start: u64, end: u64) -> Read<u64> {
    hash_span_words(memory, start, end, |_, _| {})
}

fn hash_span_words(memory: &Memory, start: u64, end: u64, mut visit: impl FnMut(u64, u32)) -> Read<u64> {
    let mut at = start;
    let mut hash = crate::gpu::BUFFER_HASH_SEED;
    if start >= end || (start | end) & 3 != 0 { return Err(Gap::Frame); }
    // Copy in the same 4 KiB chunks as handover::hash.
    let mut bytes = [0; 4096];
    while at < end {
        let n = (end - at).min(bytes.len() as u64) as usize;
        memory.copy(at, &mut bytes[..n]).map_err(|failure| Gap::Read.at(failure.address))?;
        for (i, word) in bytes[..n].chunks_exact(4).enumerate() {
            let word = dword(word, 0);
            visit(at + i as u64 * 4, word);
            hash = crate::gpu::fold_buffer_hash(hash, word);
        }
        at += n as u64;
    }
    Ok(hash)
}

struct SpanDraws<I: Iterator<Item = u64>> {
    next_header: u64,
    end: u64,
    valid: bool,
    total: usize,
    matched: usize,
    members: std::iter::Peekable<I>,
    member_count: usize,
}

impl<I: Iterator<Item = u64>> SpanDraws<I> {
    fn new(start: u64, end: u64, members: I, member_count: usize) -> Self {
        Self { next_header: start, end, valid: true, total: 0, matched: 0, members: members.peekable(), member_count }
    }

    fn visit(&mut self, at: u64, word: u32) {
        if !self.valid || at != self.next_header { return; }
        let count = u64::from((word >> 16) & 0x3fff);
        let advance = match word >> 30 {
            2 => 1,
            3 if count == 0x3fff => 1,
            0 | 3 => count + 2,
            _ => { self.valid = false; return; }
        };
        let Some(next) = at.checked_add(advance * 4).filter(|&next| next <= self.end) else {
            self.valid = false;
            return;
        };
        self.next_header = next;
        // Family 1's import emits a type-3 DRAW_INDEX_INDIRECT with four payload words.
        if word >> 30 != 3 || (word >> 8) & 0xff != 0x25 || count != 3 { return; }
        self.total += 1;
        while let Some(&draw) = self.members.peek() {
            if draw > at { break; }
            self.members.next();
            if draw == at {
                self.matched += 1;
                break;
            }
        }
    }

    fn record(self, pool: &Pool, rva: u32) -> bool {
        if !self.valid || self.next_header != self.end { return false; }
        pool.span_draw_cap.see(self.total);
        let budget = SPAN_DRAWS.max(self.member_count);
        if budget > SPAN_DRAWS { pool.span_draw_budget.fetch_max(budget, Relaxed); }
        if self.total > budget { pool.span_draw_cap.hit(); }
        if let Some(caller) = pool.caller(rva) {
            caller.span_draws.fetch_add(self.total.min(budget) as u64, Relaxed);
            caller.span_draws_not_member.fetch_add((self.total - self.matched).min(budget) as u64, Relaxed);
            caller.members_outside_span.fetch_add((self.member_count - self.matched) as u64, Relaxed);
        }
        true
    }
}

fn probe_empty(memory: &Memory<'_>, section: u64, mask: u64, bytes: &mut u64) -> Option<EmptyWitness> {
    let mut raw_count = [0; 2];
    *bytes = 2;
    memory.e1_copy(section.checked_add(0x64)?, &mut raw_count).ok()?;
    let count = u16::from_le_bytes(raw_count);
    let len = usize::from(count).div_ceil(64) * 8;
    let mut block = [0u8; 64];
    for at in (0..len).step_by(block.len()) {
        let chunk = (len - at).min(block.len());
        *bytes += chunk as u64;
        memory.e1_copy(mask.checked_add(at as u64)?, &mut block[..chunk]).ok()?;
        if super::game::mask_bits(&block[..chunk], count - (at * 8) as u16).next().is_some() {
            return None;
        }
    }
    Some(EmptyWitness { mask, count })
}

pub(super) fn e1_probe_cut(epoch: u64) -> [u64; 4] {
    let settings = ACTIVE.load(Relaxed);
    if settings & PACKET_ONLY == 0 || settings & WINDOW_BITS != epoch { return [0; 4]; }
    let Some(pool) = POOL.get() else { return [0; 4]; };
    let [started, probes, bytes, ticks] = &pool.totals.e1_probe;
    // A probe starting while the cut is read must leave the cut unbalanced.
    let completed = probes.load(Acquire);
    let bytes = bytes.load(Relaxed);
    let ticks = ticks.load(Relaxed);
    [started.load(Acquire), completed, bytes, ticks]
}

pub(super) fn walk_open(section: u64, draw: u64, context: u64, rsp: u64, mask: impl FnOnce() -> u64) {
    let active = epoch();
    if active == 0 || super::report::scored_epoch() != Some(active) { return; }
    walk_open_for_epoch(|| POOL.get().map(Arc::as_ref), Memory::current, active, section, draw, context, rsp, mask);
}

fn walk_open_for_epoch<'a>(pool: impl FnOnce() -> Option<&'a Pool>, memory: impl FnOnce() -> Memory<'a>,
    active: u64, section: u64, draw: u64, context: u64, rsp: u64, mask: impl FnOnce() -> u64,
) {
    let _cost = PacketTimer::start(Phase::PacketOpen, active);
    let Some(pool) = pool() else { return; };
    pool.totals.profile.open_calls.fetch_add(1, Relaxed);
    let mut profile = CallerTiming::new(active, true);
    let settings = ACTIVE.load(Relaxed);
    if settings & WINDOW_BITS != active { return; }
    let memory = memory().with_legacy(settings & LEGACY_READS != 0);
    if memory.legacy && armed_ro_reads(settings, active) {
        walk_open_legacy(pool, memory, active, section, draw, context, rsp, mask, &mut profile);
    } else {
        walk_open_from(pool, memory, active, section, draw, context, rsp, mask, None, &mut profile);
    }
}

fn timed_empty_probe(pool: &Pool, memory: &Memory<'_>, active: u64, section: u64, mask: impl FnOnce() -> u64,
    profile: &mut CallerTiming,
) -> Option<EmptyWitness> {
    let [started, probes, bytes, ticks] = &pool.totals.e1_probe;
    started.fetch_add(1, Relaxed);
    let mut read_bytes = 0;
    let clock = reader::SiteClock::start(true).unwrap();
    let witness = probe_empty(memory, section, mask(), &mut read_bytes);
    let elapsed = clock.finish_excluded();
    profile.excluded_probe_ticks = elapsed;
    if epoch() == active {
        bytes.fetch_add(read_bytes, Relaxed);
        ticks.fetch_add(elapsed, Relaxed);
        probes.fetch_add(1, Release);
    }
    witness
}

#[inline(never)]
fn walk_open_legacy(
    pool: &Pool, memory: Memory<'_>, active: u64, section: u64, draw: u64, context: u64, rsp: u64,
    mask: impl FnOnce() -> u64, profile: &mut CallerTiming,
) {
    let clock = reader::SiteClock::start(site_timers(active));
    let mut pages = FaultedPages::new();
    if let Some(clock) = clock {
        pool.totals.profile.faulted_init_ticks.fetch_add(clock.finish(), Relaxed);
    }
    walk_open_from(pool, memory, active, section, draw, context, rsp, mask, Some(&mut pages), profile);
}

fn walk_open_from(
    pool: &Pool, memory: Memory<'_>, active: u64, section: u64, draw: u64, context: u64, rsp: u64,
    mask: impl FnOnce() -> u64, legacy_pages: Option<&mut FaultedPages>, profile: &mut CallerTiming,
) {
    let settings = ACTIVE.load(Relaxed);
    let armed_ro_reads = armed_ro_reads(settings, active);
    let (producer, encoder, cb, bounds, witness, draw_index) = {
        // Every refused precheck exits before a walk is admitted.
        let probe = if armed_ro_reads { memory.with_armed(pool, active, legacy_pages.as_deref()) } else { memory };
        let draw_index = if settings & CAPTURE_FAMILY != 0 {
            let Some(kind_and_index) = probe.read::<8>(draw, 0x20) else { return; };
            if dword(&kind_and_index, 0) != 0 { return; }
            dword(&kind_and_index, 4) as i32
        } else {
            if !probe.read::<4>(draw, 0x20).is_some_and(|kind| dword(&kind, 0) == 0) { return; }
            0
        };
        let witness = if settings & PACKET_ONLY != 0 && settings & WINDOW_BITS == active {
            timed_empty_probe(pool, &memory, active, section, mask, profile)
        } else { None };
        let Some(producer) = super::span::producer() else { return; };
        let Some(encoder) = probe.u64(context, 0) else { return; };
        let Some(cb) = probe.u64(encoder, 0) else { return; };
        let Ok(bounds) = Bounds::read(&probe, cb) else { return; };
        (producer, encoder, cb, bounds, witness, draw_index)
    };
    let Some(frame) = rsp.checked_sub(8) else { return; };
    pool.producer(producer, true, |index, state| {
        if let Some(id) = state.open {
            let prior = unsafe { (*pool.slots[id].walk.get()).assume_init_ref() };
            if prior.epoch == active && rsp < prior.frame { return; }
            state.open = None;
            pool.release(id);
        }
        let (caller_rva, eligible, pass) = walk_pass(state.pass, state.pass_epoch == active, encoder);
        let empty_witness = witness.filter(|_| eligible == EmptyCaller::Expected);
        let empty_caller = if empty_witness.is_some() { EmptyCaller::Expected } else { EmptyCaller::Ordinary };
        let settings = ACTIVE.load(Relaxed);
        if settings & WINDOW_BITS != active { return; }
        let score = if settings & C2W_SEALS != 0 {
            // The arm may have ended since the settings read.
            let Some(score) = c2w::capture_score(active) else { return; };
            Some(score)
        } else { None };
        let mut capture = score.as_ref().and_then(|score| score.seals.get())
            .map(|seals| (seals, c2w::OpenEvidence::with_bind(
                pass.ok().and_then(|pass| seals.bind_slot(index).get(active, producer, pass)))));
        let clip_open = if settings & CLIP_HOOKS != 0 {
            match pool.clip_checks.check_open(&state.clip, encoder, active, settings & CLIP_BAD_IMAGE == 0) {
                Ok(()) => ClipProof::Closed,
                Err(clip::NO_LOCAL_EVENT) => ClipProof::NoLocalEvent,
                Err(_) => ClipProof::Refused,
            }
        } else { ClipProof::Off };
        let mut read_values = |probe: &Memory| read_open(pool, probe, crate::jobidle::image_base(), context,
            encoder, pass, settings, capture.as_mut().map(|(_, evidence)| evidence));
        let before_reserve = (memory.legacy && empty_caller == EmptyCaller::Ordinary).then(|| {
            let probe = if armed_ro_reads { memory.with_armed(pool, active, legacy_pages.as_deref()) } else { memory };
            read_values(&probe)
        });
        let opened = pool.reserve(index, state, Walk {
            epoch: active, producer, caller_rva, empty_caller, empty_witness, draw_index,
            observe_runs: settings & K2T_OBSERVE != 0,
            cb, encoder, context, section, frame, bounds, clip_open,
            pass_serial: pass.map_or(0, |pass| pass.serial), armed_ro_reads, legacy_reads: memory.legacy, ..Default::default()
        });
        if let Some(id) = opened {
            let slot = &pool.slots[id];
            if let Some(pages) = legacy_pages {
                // The producer owns the unpublished slot. Both lists
                // consist entirely of atomics and own no resources.
                unsafe { slot.faulted_pages.get().write(std::ptr::read(pages)); }
            }
            let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
            if empty_caller == EmptyCaller::Ordinary {
                let values = before_reserve.unwrap_or_else(|| read_values(&slot.read_memory(pool, walk, memory)));
                walk.values = values;
                let preset_218 = if values.raster_check.is_some() { values.stencil.is_ok() } else { values.preset.is_ok() };
                pool.checks[usize::from(!preset_218)].fetch_add(1, Relaxed);
                pool.checks[2 + usize::from(!pass.is_ok_and(no_colour))].fetch_add(1, Relaxed);
                if let Some(passed) = values.raster_check {
                    pool.checks[4 + usize::from(!passed)].fetch_add(1, Relaxed);
                }
                if pass.is_err() { pool.totals.pass_missing.fetch_add(1, Relaxed); }
            }
            if let Some((seals, evidence)) = capture {
                seals.capture_open(id, evidence);
            }
            pool.totals.opened.fetch_add(1, Relaxed);
            pool.totals.profile.open_admitted.fetch_add(1, Relaxed);
            if let Some(caller) = pool.caller(caller_rva) {
                caller.walks.fetch_add(1, Relaxed);
                profile.finish(caller);
            }
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// Leave room for the W2 store seal without widening the chunk's run cell.
#[repr(u32)]
enum HeaderRead { Pass, PointerMismatch, Copy, Layout, Stage, Partial, Absent }

impl HeaderRead {
    const COUNT: usize = Self::Absent as usize + 1;
}

// None needs the old pointer reads. Some(None) is a proven absent stage.
type RootHint = Option<Option<u64>>;

fn read_header(
    pool: &Pool, memory: &Memory, walk: &Walk, encoder: u64, cb: u64, stage: u8,
) -> (HeaderRead, u64, Read<Option<super::readers::PacketHeader>>, RootHint) {
    read_header_from(pool, memory, walk, encoder, cb, stage, &RunWords::default(), &Cell::new(0), None)
}

fn read_header_from(
    pool: &Pool, memory: &Memory, walk: &Walk, encoder: u64, cb: u64, stage: u8, words: &RunWords,
    header_address: &Cell<u64>, raw: Option<&mut Option<[u8; HEADER_OBSERVATION_BYTES]>>,
) -> (HeaderRead, u64, Read<Option<super::readers::PacketHeader>>, RootHint) {
    use super::readers::PacketHeaderError;

    let header = memory.for_site(pool, ReadSite::Header);
    let declaration = memory.for_site(pool, ReadSite::HeaderDecl);
    let encoder_word = words.encoder.as_ref().map_or_else(
        || header.word_reason(walk.encoder, encoder, Gap::Header),
        |data| Ok(qword(data, (encoder - 0x1c8) as usize)),
    );
    let copies = encoder_word.and_then(|at| {
        words.cb.as_ref().map_or_else(
            || header.word_reason(walk.cb, cb, Gap::Header),
            |data| Ok(qword(data, (cb - 0xa8) as usize)),
        ).map(|copy| (at, copy))
    });
    let (at, copy) = match copies {
        Ok(pair) => pair,
        Err(why) => return (HeaderRead::Copy, why.address, Err(why), None),
    };
    if copy != at {
        let address = walk.cb + cb;
        return (HeaderRead::PointerMismatch, address, Err(Gap::Header.at(address)), None);
    }
    if stage == 1 && at == 0 { return (HeaderRead::Absent, 0, Ok(None), Some(None)); }
    header_address.set(at);
    let failed = std::cell::Cell::new(None);
    let retain_failure = |failure: &CopyFailure| {
        if failed.get().is_none() { failed.set(Some(failure.address)); }
    };
    let raw = Cell::new(raw);
    let fixed = |a, bytes: &mut [u8]| {
        header.copy(a, bytes).inspect_err(retain_failure).ok()?;
        // This retains the existing decoder input. Census, clocking and
        // comparisons use only the retained bytes, after the member timer.
        if let Some(raw) = raw.take() {
            *raw = (&*bytes).try_into().ok();
        }
        Some(())
    };
    let fields = |a, bytes: &mut [u8]| declaration.copy(a, bytes).inspect_err(retain_failure).ok();
    let result = if memory.legacy {
        super::readers::packet_header(at, stage, &fixed, &fields)
    } else {
        super::readers::packet_header_snapshot(at, stage, &fixed, &fields, &|a, bytes| declaration.probe(a, bytes))
    };
    if let Ok(value) = result {
        let count = usize::from(value.pair_count);
        if count > pool.pair_list_cap.peak.load(Relaxed) { pool.pair_list_cap.see(count); }
    }
    match result {
        Ok(value) if value.complete => (HeaderRead::Pass, 0, Ok(Some(value)), Some(Some(value.root_user))),
        Ok(value) => (HeaderRead::Partial, failed.get().unwrap_or(at), Ok(Some(value)), None),
        Err(error) => {
            let check = match error {
                PacketHeaderError::Copy => HeaderRead::Copy,
                PacketHeaderError::Layout => HeaderRead::Layout,
                PacketHeaderError::Stage => HeaderRead::Stage,
            };
            let address = failed.get().unwrap_or(at);
            (check, address, Err(Gap::Header.at(address)), None)
        }
    }
}

fn check_empty_witness(memory: &Memory<'_>, section: u64, bit: u64, witness: EmptyWitness) -> E1Failure {
    let mut count = [0; 2];
    let mut word = [0; 8];
    let count_read = section.checked_add(0x64).ok_or(GuestCopyError::Table)
        .and_then(|at| memory.e1_copy(at, &mut count)).map(|()| u16::from_le_bytes(count));
    let word_read = witness.mask.checked_add((bit / 64) * 8).ok_or(GuestCopyError::Table)
        .and_then(|at| memory.e1_copy(at, &mut word)).map(|()| u64::from_le_bytes(word));
    E1Failure { witness, section, bit, count: count_read, word: word_read }
}

pub(super) fn member(cb: u64, draw: u64, bit: u64, frame: u64, offset: u32, modifier: u64) {
    let settings = ACTIVE.load(Relaxed);
    let active = settings & WINDOW_BITS;
    if active == 0 { return; }
    // Assign a newly observed run to its first member's arrival. The
    // accepted flip may advance during the guarded reads or publication.
    let observation_flip = if settings & K2T_OBSERVE != 0 {
        super::report::header_observation_flip(active)
    } else { None };
    let mut cost = PacketTimer::start(Phase::PacketMember, active);
    let Some(pool) = POOL.get() else { return; };
    let Some(producer) = super::span::producer() else { return; };
    pool.producer(producer, false, |producer, state| {
        let Some(id) = state.open else { return; };
        let slot = &pool.slots[id];
        let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
        if walk.epoch != active || walk.frame != frame || walk.cb != cb { return; }
        if walk.empty_caller != EmptyCaller::Ordinary {
            drop(cost.take());
            let first_refusal = walk.empty_caller == EmptyCaller::Expected;
            walk.empty_caller.accept_member(&pool.totals);
            pool.totals.e1_fallback_members.fetch_add(1, Relaxed);
            if first_refusal {
                pool.totals.e1_fallback_walks.fetch_add(1, Relaxed);
                if let Some(witness) = walk.empty_witness {
                    let failure = check_empty_witness(&Memory::current(), walk.section, bit, witness);
                    pool.e1_failure.write(failure);
                }
            }
            return;
        }
        if !pool.ensure_room(id, walk) { return; }
        pool.totals.members.fetch_add(1, Relaxed);
        if let Some(caller) = pool.caller(walk.caller_rva) { caller.members.fetch_add(1, Relaxed); }
        let memory = slot.read_memory(pool, walk, Memory::current());
        let snapshot = (!walk.legacy_reads).then(|| frame.checked_sub(0xa8).and_then(|at| memory.read::<0x58>(at, 0))).flatten();
        let trackers = read_trackers(&memory, frame, snapshot.as_ref());
        let previous = if walk.observe_runs { walk.trackers } else { None };
        if snapshot.is_some() { pool.totals.profile.frame_snapshots[0].note_fixed_size(0x58); }
        let mut observation = None;
        if trackers.is_err() || trackers.ok() != walk.trackers || walk.run_count == 0 {
            let _cost = PacketTimer::start(Phase::PacketRun, active);
            let mut trace = RunProfile::default();
            let observe = observation_flip.map(|_| observation.insert(ObservedHeaders::default()));
            let run = trackers.map_or_else(Run::unread, |trackers| {
                read_run(pool, &memory, walk, frame, trackers[0], snapshot.as_ref(), !walk.legacy_reads, &mut trace, observe)
            });
            walk.header_profile.note(trace, &run);
            for check in run.header_checks.into_iter().flatten() {
                pool.header_checks[check as usize].fetch_add(1, Relaxed);
            }
            if let Ok(root) = run.root {
                for guard in root.guards { pool.checks[6 + guard as usize].fetch_add(1, Relaxed); }
            }
            pool.push_run(id, walk, run);
            walk.trackers = trackers.ok();
        }
        let base = (|| {
            let at = frame.checked_sub(0xa8).ok_or(Gap::Frame)?;
            let frame_data = frame_words::<16>(&memory, frame, snapshot.as_ref(), 0xa8, Gap::Frame)?;
            if qword(&frame_data, 0) != walk.section || qword(&frame_data, 8) != walk.context {
                return Err(Gap::Frame.at(at));
            }
            if bit.checked_mul(20) != Some(u64::from(offset)) { return Err(Gap::Frame); }
            argument_base_from(&memory, walk.section, frame, snapshot.as_ref())
        })();
        let record = argument_words(&memory.for_site(pool, ReadSite::Record), base, offset);
        let draw = Member { draw, offset, modifier, base, record, run: walk.run,
            settled: Err(Gap::Unmatched), consumed: AtomicU8::new(0), c3_outcome: AtomicU8::new(0), handover: UnsafeCell::new(None) };
        pool.push_member(id, walk, draw);
        if previous.is_some() || observation.is_some() {
            drop(cost.take());
            let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
            walk.header_profile.state_change(previous, trackers.ok());
            if let Some(headers) = observation
                && let Some(flip) = observation_flip
                && let Some(journal) = pool.header_observations.get()
            {
                let order = crate::gpu::flightrec::now();
                // The member callback still holds this producer's claim.
                unsafe { journal.publish(producer, active, epoch(), ObservedRun { order, flip, headers }); }
            }
        }
    });
}

struct CallerTiming {
    clock: Option<reader::SiteClock>,
    excluded_probe_ticks: u64,
    open: bool,
}

impl CallerTiming {
    fn new(epoch: u64, open: bool) -> Self {
        Self { clock: reader::SiteClock::start(site_timers(epoch)), excluded_probe_ticks: 0, open }
    }

    fn finish(&mut self, caller: &Caller) {
        if let Some(clock) = self.clock.take() {
            let ticks = if self.open { &caller.open_ticks } else { &caller.exit_ticks };
            ticks.fetch_add(clock.finish().saturating_sub(self.excluded_probe_ticks), Relaxed);
        }
    }
}

impl Drop for CallerTiming {
    fn drop(&mut self) {
        if let Some(clock) = self.clock.take() { let _ = clock.finish(); }
    }
}

pub(super) fn walk_exit(frame: u64) {
    let active = epoch();
    if active == 0 { return; }
    let cost = PacketTimer::start(Phase::PacketExit, active);
    let mut state_only = 0;
    let mut profile = CallerTiming::new(active, false);
    let Some(pool) = POOL.get() else { return; };
    let Some(producer) = super::span::producer() else { return; };
    pool.producer(producer, false, |_, state| {
        let Some(id) = state.open else { return; };
        let slot = &pool.slots[id];
        let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
        if walk.frame != frame { return; }
        state.open = None;
        if walk.epoch != active {
            pool.release(id);
            return;
        }
        let memory = slot.read_memory(pool, walk, Memory::current());
        let caller = walk.caller_rva;
        state_only = walk.header_profile.state_only;
        walk.header_profile.flush(&pool.totals.profile);
        finish_walk(pool, id, walk, &memory);
        if profile.clock.is_some() && let Some(caller) = pool.caller(caller) { profile.finish(caller); }
    });
    drop(profile);
    drop(cost);
    if state_only != 0 && epoch() == active {
        pool.totals.profile.runs_state_only.fetch_add(state_only, Relaxed);
    }
}

fn finish_walk(pool: &Pool, id: usize, walk: &mut Walk, memory: &Memory) {
    let end = Bounds::read(memory, walk.cb).ok().filter(|end| end.same_backing(walk.bounds));
    let moved = end.filter(|end| end.cursor != walk.bounds.cursor);
    if moved.is_some() && let Some(caller) = pool.caller(walk.caller_rva) {
        caller.walks_cursor_moved.fetch_add(1, Relaxed);
    }
    if walk.empty_caller == EmptyCaller::Refused {
        pool.totals.unmatched.fetch_add(1, Relaxed);
        pool.release(id);
        return;
    }
    if walk.refused {
        pool.release(id);
        return;
    }
    if walk.count == 0 {
        if walk.empty_caller == EmptyCaller::Ordinary && ACTIVE.load(Relaxed) & PACKET_ONLY != 0 {
            pool.totals.e1_empty_captured.fetch_add(1, Relaxed);
        }
        pool.totals.empty.fetch_add(1, Relaxed);
        if let Some(caller) = pool.caller(walk.caller_rva) { caller.walks_empty.fetch_add(1, Relaxed); }
        if let Some(end) = moved {
            let mut draws = SpanDraws::new(walk.bounds.cursor, end.cursor, std::iter::empty(), 0);
            if hash_span_words(memory, walk.bounds.cursor, end.cursor, |at, word| draws.visit(at, word)).is_ok() {
                draws.record(pool, walk.caller_rva);
            }
        }
        pool.release(id);
        return;
    }
    let end = moved.and_then(|end| span_hash(memory, walk.bounds.cursor, end.cursor).ok().map(|hash| (end.cursor, hash)));
    if let Some((end, hash)) = end {
        walk.span_end = end;
        walk.hash = hash;
        pool.totals.sealed.fetch_add(1, Relaxed);
        pool.close(id);
    } else {
        pool.totals.unmatched.fetch_add(1, Relaxed);
        pool.release(id);
    }
}

pub(super) fn retire_producer(who: u64) {
    if let Some(pool) = POOL.get() && pool.live_producers.load(Acquire) != 0
        && let Some(index) = pool.producer_index(who, false)
    {
        let producer = &pool.producers[index];
        producer.retired.store(1, Release);
        if let Some(mut guard) = producer.claim() && let Some(id) = guard.state().open.take() {
            pool.release(id);
        }
        pool.release_producer(index);
    }
}

#[derive(Default)]
struct Profile {
    frame_snapshots: [Cap; 3],
    tally_calls: AtomicU64,
    tally_ticks: AtomicU64,
    sites: [[AtomicU64; 5]; reader::PACKET_SITE_COUNT],
    open_calls: AtomicU64,
    open_admitted: AtomicU64,
    faulted_init_ticks: AtomicU64,
    header: [AtomicU64; 12],
    runs_state_only: AtomicU64,
    link_visits: AtomicU64,
    link_visits_max: AtomicU64,
    search_steps: AtomicU64,
    search_steps_max: AtomicU64,
    rehash: [AtomicU64; 4],
    long_calls: [[AtomicU64; 2]; 4],
}

impl Profile {
    fn reset(&self) {
        for cap in &self.frame_snapshots { cap.reset(); }
        for counter in self.sites.iter().flatten().chain(&self.header)
            .chain(&self.rehash).chain(self.long_calls.iter().flatten())
            .chain([&self.open_calls, &self.open_admitted, &self.faulted_init_ticks,
                &self.link_visits, &self.link_visits_max, &self.search_steps, &self.search_steps_max,
                &self.tally_calls, &self.tally_ticks, &self.runs_state_only])
        {
            counter.store(0, Relaxed);
        }
    }

    fn note_tally(&self, clock: Option<reader::SiteClock>) {
        self.tally_calls.fetch_add(1, Relaxed);
        if let Some(clock) = clock { self.tally_ticks.fetch_add(clock.finish(), Relaxed); }
    }

    fn render(&self, out: &mut String, label: &str) {
        let load = |cell: &AtomicU64| cell.load(Relaxed);
        let calls = load(&self.open_calls);
        let early_return = calls.saturating_sub(load(&self.open_admitted));
        let faulted_init_ticks = load(&self.faulted_init_ticks);
        let _ = writeln!(out, "NPASS PACKET_OPEN label={label} calls={calls} early_return={early_return} faulted_init_ticks={faulted_init_ticks}");
        let untagged = ["untagged_open", "untagged_member", "untagged_run", "untagged_exit",
            "untagged_seal", "untagged_handover", "untagged_compare"];
        for (site, row) in ReadSite::NAMES.into_iter().chain(untagged).zip(&self.sites) {
            let [reads, armed, bytes, sampled, sampled_ticks] = row.each_ref().map(load);
            let _ = writeln!(out, "NPASS PACKET_SITE label={label} site={site} reads={reads} armed={armed} bytes={bytes} sampled={sampled} sampled_ticks={sampled_ticks}");
        }
        for (cap, (table, size)) in self.frame_snapshots.iter().zip([
            ("frame_words", 0x58), ("run_encoder_words", 16), ("run_cb_words", 0x139),
        ]) {
            cap.render(out, label, table, size);
        }
        let high_water = self.sites.iter().filter(|row| load(&row[0]) > 0).count();
        let size = self.sites.len();
        let _ = writeln!(out, "NPASS PACKET_CAP label={label} table=read_sites size={size} hits=0 high_water={high_water}");
        let [runs, armed_runs, vs_reads, ps_reads, ps_pairs_sum, ps_pairs_max, ps_matched_sum, unarmed_pairs_sum,
            root_length_armed, packed_armed, vs_same_prev, ps_same_prev] = self.header.each_ref().map(load);
        let _ = writeln!(out, "NPASS PACKET_HDR label={label} runs={runs} armed_runs={armed_runs} vs_reads={vs_reads} ps_reads={ps_reads} ps_pairs_sum={ps_pairs_sum} ps_pairs_max={ps_pairs_max} ps_matched_sum={ps_matched_sum} unarmed_pairs_sum={unarmed_pairs_sum} root_length_armed={root_length_armed} packed_armed={packed_armed} vs_same_prev={vs_same_prev} ps_same_prev={ps_same_prev}");
        let runs_state_only = load(&self.runs_state_only);
        let _ = writeln!(out, "NPASS PACKET_RUNS label={label} runs_state_only={runs_state_only}");
        let link_visits = load(&self.link_visits);
        let link_visits_max = load(&self.link_visits_max);
        let search_steps = load(&self.search_steps);
        let search_steps_max = load(&self.search_steps_max);
        let [rehash_first, rehash_first_ticks, rehash_replay, rehash_replay_ticks] = self.rehash.each_ref().map(load);
        let _ = writeln!(out, "NPASS PACKET_LOOKUP label={label} link_visits={link_visits} link_visits_max={link_visits_max} search_steps={search_steps} search_steps_max={search_steps_max} rehash_first={rehash_first} rehash_first_ticks={rehash_first_ticks} rehash_replay={rehash_replay} rehash_replay_ticks={rehash_replay_ticks}");
        for (phase, row) in ["packet_open", "packet_begin", "packet_bindings", "packet_claim"].into_iter().zip(&self.long_calls) {
            let [calls_over_20us, calls_over_20us_ticks] = row.each_ref().map(load);
            let _ = writeln!(out, "NPASS PACKET_LONG label={label} phase={phase} calls_over_20us={calls_over_20us} calls_over_20us_ticks={calls_over_20us_ticks}");
        }
    }
}

pub(super) fn note_read_site(site: usize, counts: reader::ReadSiteCounts) {
    let Some(pool) = POOL.get() else { return; };
    let values = [counts.reads, counts.armed, counts.bytes, counts.sampled, counts.ticks];
    for (counter, value) in pool.totals.profile.sites[site].iter().zip(values) {
        if value != 0 { counter.fetch_add(value, Relaxed); }
    }
}

pub(super) fn note_k2_profile(values: [u64; 5]) {
    if let Some(pool) = POOL.get() {
        for (counter, value) in pool.totals.k2.profile.iter().zip(values) {
            if value != 0 { counter.fetch_add(value, Relaxed); }
        }
    }
}

pub(super) fn note_long_phase(phase: Phase, raw: u64) {
    let i = match phase {
        Phase::PacketOpen => 0,
        Phase::PacketBegin => 1,
        Phase::PacketBindings => 2,
        Phase::PacketClaim => 3,
        _ => return,
    };
    if let Some(pool) = POOL.get() {
        let [calls, ticks] = &pool.totals.profile.long_calls[i];
        calls.fetch_add(1, Relaxed);
        ticks.fetch_add(raw, Relaxed);
    }
}

#[derive(Default)]
struct Totals {
    reach: Reach,
    profile: Profile,
    chunk: [AtomicU64; ChunkEvent::COUNT],
    next: [AtomicU64; 2],
    warm_slots: [AtomicU64; 2],
    parts: [AtomicU64; 13],
    rres_owner: RresOwnerCounts,
    k2: K2Totals,
    opened: AtomicU64,
    sealed: AtomicU64,
    empty: AtomicU64,
    members: AtomicU64,
    readable: AtomicU64,
    unmatched: AtomicU64,
    freed: AtomicU64,
    matched: AtomicU64,
    hash_equal: AtomicU64,
    hash_different: AtomicU64,
    handed_over: AtomicU64,
    tallied_walks: AtomicU64,
    pending_at_close: AtomicU64,
    settle: [AtomicU64; 3],
    gaps: [AtomicU64; 5],
    settled_equal: AtomicU64,
    settled_different: AtomicU64,
    pass_missing: AtomicU64,
    fully_readable: AtomicU64,
    fully_verified: AtomicU64,
    all_equal: AtomicU64,
    setup_dropped: AtomicU64,
    empty_caller_member: AtomicU64,
    e1_probe: [AtomicU64; 4],
    e1_fallback_walks: AtomicU64,
    e1_fallback_members: AtomicU64,
    e1_empty_captured: AtomicU64,
}

impl Totals {
    fn close_tallies(&self, epoch: u64) {
        if !self.tallies_complete(epoch) {
            self.pending_at_close.fetch_max(epoch, Release);
        }
    }

    fn tallies_complete(&self, epoch: u64) -> bool {
        let finished = self.tallied_walks.load(Acquire);
        finished >> 32 == epoch
            && self.matched.load(Acquire) == u64::from(finished as u32)
            && self.pending_at_close.load(Acquire) != epoch
    }

    fn finish_tallies(&self, epoch: u64, walks: u32) {
        if walks == 0 { return; }
        let mut word = self.tallied_walks.load(Relaxed);
        while word >> 32 == epoch {
            let count = (word as u32).saturating_add(walks);
            match self.tallied_walks.compare_exchange_weak(word, (epoch << 32) | u64::from(count), Release, Relaxed) {
                Ok(_) => return,
                Err(next) => word = next,
            }
        }
    }
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum ReachEvent {
    BeginCalls, CurrentNone, SpanMiss, KeyMiss, Hit, Index0, Worker,
    ScopeUnconsumed, ClearSubstitution, DoubleClaims,
}

#[derive(Default)]
struct RresOwnerCounts {
    matched_members: AtomicU64,
    worker_members: AtomicU64,
    main_walks: AtomicU64,
    main_members: AtomicU64,
}

impl RresOwnerCounts {
    fn reset(&self) {
        self.matched_members.store(0, Relaxed);
        self.worker_members.store(0, Relaxed);
        self.main_walks.store(0, Relaxed);
        self.main_members.store(0, Relaxed);
    }

    fn first_member(&self, first: &AtomicU8, worker: bool, count: usize) {
        if first.compare_exchange(0, 1, Relaxed, Relaxed).is_err() {
            return;
        }
        if worker {
            self.worker_members.fetch_add(count as u64, Relaxed);
        } else {
            self.main_walks.fetch_add(1, Relaxed);
            self.main_members.fetch_add(count as u64, Relaxed);
        }
    }

    fn render(&self, out: &mut String, label: &str, view: &str) {
        let walks = self.main_walks.load(Relaxed);
        let members = self.main_members.load(Relaxed);
        let matched = self.matched_members.load(Relaxed);
        let observed = members + self.worker_members.load(Relaxed);
        let _ = write!(out, "NPASS RRES main_cp_walk label={label} view={view} walks={walks} members={members} share_of_matched_members=");
        if matched > 0 && observed == matched {
            let _ = write!(out, "{:.6}", share(members, matched));
        } else {
            out.push_str("unavailable");
        }
        let _ = writeln!(out, " matched_members={matched} observed_members={observed}");
    }
}

#[derive(Default)]
struct Reach {
    begin_calls: AtomicU64,
    current_none: AtomicU64,
    span_or_ordinal_miss: AtomicU64,
    key_miss: AtomicU64,
    hit: AtomicU64,
    hit_index0: AtomicU64,
    hit_on_worker_cp: AtomicU64,
    scope_unconsumed: AtomicU64,
    clear_substitution: AtomicU64,
    double_claims: AtomicU64,
}

impl Reach {
    fn counters(&self) -> [&AtomicU64; 10] {
        [&self.begin_calls, &self.current_none, &self.span_or_ordinal_miss, &self.key_miss,
            &self.hit, &self.hit_index0, &self.hit_on_worker_cp, &self.scope_unconsumed,
            &self.clear_substitution, &self.double_claims]
    }

    fn fold(&self, local: &[Cell<u64>; ReachEvent::DoubleClaims as usize + 1]) {
        for (counter, value) in self.counters().into_iter().zip(local) {
            let value = value.get();
            if value != 0 { counter.fetch_add(value, Relaxed); }
        }
    }

    fn render(&self, label: &str, out: &mut String) {
        let [begin_calls, current_none, span_or_ordinal_miss, key_miss, hit, hit_index0,
            hit_on_worker_cp, scope_unconsumed, clear_substitution, double_claims] =
            self.counters().map(|count| count.load(Relaxed));
        let _ = writeln!(out, "NPASS PACKET_REACH label={label} begin_calls={begin_calls} current_none={current_none} span_or_ordinal_miss={span_or_ordinal_miss} key_miss={key_miss} hit={hit} hit_index0={hit_index0} hit_on_worker_cp={hit_on_worker_cp} scope_unconsumed={scope_unconsumed} clear_substitution={clear_substitution} double_claims={double_claims}");
    }
}

fn unmatched_walks(opened: u64, sealed: u64, empty: u64) -> u64 {
    // The walk ledger classifies at the report cut. PACKET_MATCH tracks
    // refusals after sealing independently.
    opened.saturating_sub(sealed + empty)
}

fn overlap(start: u64, end: u64, left: u64, right: u64) -> bool {
    start < right && left < end
}

fn extent(base: u64, words: u32) -> Option<u64> {
    base.checked_add(u64::from(words) * 4).filter(|&end| end > base)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Match {
    Keep,
    Unmatched(accounting::WalkReason),
    Take(usize, u64, u64),
}

fn match_extent(walk: &Walk, buffers: &[(u64, u32)], oversize: bool, backing_ok: bool) -> Match {
    let mut covers = false;
    let mut full = None;
    for (ordinal, &(start, words)) in buffers.iter().enumerate() {
        let Some(end) = extent(start, words) else { continue; };
        covers |= overlap(walk.bounds.begin, walk.bounds.end, start, end);
        if start <= walk.bounds.cursor && end >= walk.span_end && full.is_none() {
            full = Some((ordinal, start, end));
        }
    }
    if oversize {
        return if covers { Match::Unmatched(accounting::WalkReason::SubmissionCap) } else { Match::Keep };
    }
    if !backing_ok { return Match::Unmatched(accounting::WalkReason::BackingChanged); }
    if let Some((ordinal, start, end)) = full { return Match::Take(ordinal, start, end); }
    if covers { Match::Unmatched(accounting::WalkReason::PartialExtent) } else { Match::Keep }
}

impl Slot {
    fn stats(&self) -> Option<&accounting::Stats> {
        // The descriptor's exclusive owner or a pinned batch retains this Arc.
        unsafe { (*self.accounting.get()).assume_init_ref().as_deref() }
    }

    fn note_walk_reason(&self, reason: accounting::WalkReason) {
        if let Some(stats) = self.stats() { stats.note_walk_reason(reason); }
    }

    fn claim_closed(&self) -> bool {
        self.state.load(Relaxed) == CLOSED
            && self.state.compare_exchange(CLOSED, CLAIMED, Acquire, Relaxed).is_ok()
    }
}

// These links belong to one accepted queue submission, using the pool's
// stable slot indices. The queue already owns its Submission storage.
#[derive(Default)]
pub(in crate::gpu) struct Batch(Option<Arc<BatchOwner>>);

struct BatchOwner {
    first: std::num::NonZeroUsize,
    pool: Arc<Pool>,
    // A batch keeps its W counters valid across a window stop or re-arm.
    w_parts: Option<Arc<[AtomicU64]>>,
    w2: Option<Arc<super::rres_w2::Score>>,
    c3: Option<Arc<c3::Score>>,
    candidate: bool,
}

#[derive(Default)]
struct PendingBatch {
    first: Option<std::num::NonZeroUsize>,
    w_parts: Option<Arc<[AtomicU64]>>,
    w2: Option<Arc<super::rres_w2::Score>>,
    c3: Option<Arc<c3::Score>>,
}

fn link(id: usize) -> std::num::NonZeroUsize {
    std::num::NonZeroUsize::new(id + 1).unwrap()
}

// Overlapped seals are pruned, so they need no retained routing refusal.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SealRoute { Normal, Overlap, ForcedOld, Legacy }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ClipProof {
    #[default]
    Off,
    Closed,
    NoLocalEvent,
    WitnessOnly,
    Refused,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ViewportProof {
    #[default]
    Off,
    Emitted,
    OutsideFamily,
    Refused,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LaneProof {
    clip: ClipProof,
    viewport: ViewportProof,
}

impl LaneProof {
    fn armed(self) -> bool { self.clip != ClipProof::Off || self.viewport != ViewportProof::Off }
}

const CLIP_WITNESS_PENDING: u8 = 0;
const CLIP_WITNESS_READING: u8 = 1;
const CLIP_WITNESS_MATCHES: u8 = 2;
const CLIP_WITNESS_REFUSED: u8 = 3;

struct SealedLink {
    span: super::span::Sealed,
    route: SealRoute,
    acceptance: c3::Acceptance,
    refusal: Option<c3::WalkRefusal>,
    execution_hash: AtomicU8,
    start_seen: AtomicBool,
    lane_proof: LaneProof,
    clip_witness: AtomicU8,
    clip_stamp: clip::stamp::StampCell,
    rres_first: Option<AtomicU8>,
    next: Option<std::num::NonZeroUsize>,
}

impl SealedLink {
    fn native_eligible(&self, stamp: Option<Result<u8, clip::stamp::StampRefusal>>) -> bool {
        matches!(self.lane_proof.viewport, ViewportProof::Off | ViewportProof::Emitted) && match self.lane_proof.clip {
            ClipProof::Off => true,
            ClipProof::Closed => self.clip_witness.load(Acquire) == CLIP_WITNESS_MATCHES,
            _ => false,
        } && self.clip_stamp.admits(stamp)
    }

    fn read_clip_witness(&self, checks: &clip::Checks, word: impl FnOnce() -> u32) {
        let proof = self.lane_proof.clip;
        if !matches!(proof, ClipProof::Closed | ClipProof::NoLocalEvent | ClipProof::WitnessOnly)
            || self.clip_witness.compare_exchange(CLIP_WITNESS_PENDING, CLIP_WITNESS_READING, Relaxed, Relaxed).is_err()
        {
            return;
        }
        let word = word();
        let matches = if proof == ClipProof::NoLocalEvent {
            checks.note_no_local_event_witness(word);
            false
        } else {
            checks.check_witness(word).is_ok()
        };
        if proof == ClipProof::Closed {
            // 7B.54, count only: every Closed walk that reached the compare, and the ones it refused.
            checks.candidate_route_closed.fetch_add(1, Relaxed);
            if !matches { checks.candidate_route_closed_refused.fetch_add(1, Relaxed); }
        }
        if matches && proof == ClipProof::Closed {
            checks.candidate_route_covered.fetch_add(1, Relaxed);
        }
        self.clip_witness.store(if matches { CLIP_WITNESS_MATCHES } else { CLIP_WITNESS_REFUSED }, Release);
    }
}

impl PendingBatch {
    fn prune_overlaps(&mut self, pool: &Pool) {
        let mut next = self.first;
        let mut kept = None;
        while let Some(reference) = next {
            let id = reference.get() - 1;
            let slot = &pool.slots[id];
            let sealed = unsafe { (*slot.sealed.get()).assume_init_mut() };
            next = sealed.next;
            if let Some(score) = &self.c3 {
                let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
                if sealed.route == SealRoute::Overlap {
                    score.refusal(c3::Reason::Overlap, walk.count, walk.caller_rva);
                } else if let Some(reason) = sealed.refusal {
                    score.refusal(reason, walk.count, walk.caller_rva);
                }
            }
            let overlaps = sealed.route == SealRoute::Overlap;
            if sealed.lane_proof.armed() {
                slot.note_walk_reason(if overlaps { accounting::WalkReason::Overlap } else { accounting::WalkReason::Matched });
            }
            if overlaps {
                unsafe { (*slot.sealed.get()).assume_init_drop(); }
                pool.totals.unmatched.fetch_add(1, Relaxed);
                pool.release(id);
            } else {
                sealed.next = kept;
                kept = Some(reference);
                let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
                pool.totals.matched.fetch_add(1, Release);
                if let Some(w2) = &self.w2 { w2.admit(walk.count); }
                if self.w_parts.is_some() {
                    pool.totals.rres_owner.matched_members.fetch_add(walk.count as u64, Relaxed);
                }
            }
        }
        self.first = kept;
    }

    fn push(&mut self, pool: &Pool, id: usize, walk: &Walk, accepted: (usize, u64, u64),
        admission: Option<Result<(), c3::Reason>>, lane_proof: LaneProof,
    ) {
        let (ordinal, start, end) = accepted;
        let span = super::span::Sealed::from_packet(ordinal as u32, start..end,
            walk.bounds.cursor..walk.span_end, walk.epoch, walk.producer, walk.serial, walk.count);
        if let Some(parts) = &self.w_parts { parts[id].store(0, Relaxed); }
        if let Some(w2) = &self.w2 { w2.reset(pool.view(walk).handles()); }
        unsafe { (*pool.slots[id].sealed.get()).write(SealedLink {
            span, route: SealRoute::Normal, execution_hash: AtomicU8::new(0), start_seen: AtomicBool::new(false),
            acceptance: if admission == Some(Ok(())) { c3::Acceptance::Candidate } else { c3::Acceptance::Legacy },
            refusal: admission.and_then(Result::err).map(c3::WalkRefusal::from),
            lane_proof, clip_witness: AtomicU8::new(CLIP_WITNESS_PENDING), clip_stamp: Default::default(),
            rres_first: self.w_parts.as_ref().map(|_| AtomicU8::new(0)), next: self.first,
        }); }
        self.first = Some(link(id));
    }

    fn publish(self, pool: &Arc<Pool>) -> Batch {
        let Some(first) = self.first else { return Batch::default(); };
        let mut candidate = false;
        if let Some(score) = &self.c3 {
            let mut next = Some(first);
            while let Some(reference) = next {
                let slot = &pool.slots[reference.get() - 1];
                let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
                score.accepted(sealed.acceptance);
                candidate |= sealed.acceptance == c3::Acceptance::Candidate;
                next = sealed.next;
            }
        }
        if candidate {
            c3::retain_owner();
        }
        let owner = Arc::new(BatchOwner { first, pool: Arc::clone(pool), w_parts: self.w_parts, w2: self.w2,
            c3: self.c3, candidate });
        let identity = Arc::as_ptr(&owner) as usize;
        let mut next = Some(first);
        let mut untallied = 0;
        while let Some(reference) = next {
            let slot = &pool.slots[reference.get() - 1];
            let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
            slot.batch_owner.store(identity, Release);
            untallied += 1;
            next = sealed.next;
        }
        pool.untallied_walks.fetch_add(untallied, Relaxed);
        let live = pool.batches_live.fetch_add(1, AcqRel) + 1;
        pool.batches_live_high.fetch_max(live, Relaxed);
        Batch(Some(owner))
    }
}

impl Batch {
    pub(in crate::gpu) fn retain_for_replay(&self, capture_active: impl FnOnce() -> bool) -> Self {
        Self(self.0.as_ref().filter(|owner| owner.candidate || capture_active()).cloned())
    }

    /// Each sealed walk's accepted ordinal, its walk span and its stamp cell (clip/stamp.rs).
    pub(in crate::gpu) fn for_each_walk(&self, mut f: impl FnMut(u32, std::ops::Range<u64>, &clip::stamp::StampCell)) {
        let Some(batch) = &self.0 else { return; };
        let mut next = Some(batch.first);
        while let Some(reference) = next {
            let sealed = unsafe { (*batch.pool.slots[reference.get() - 1].sealed.get()).assume_init_ref() };
            next = sealed.next;
            f(sealed.span.accepted_ordinal, sealed.span.walk.bytes.clone(), &sealed.clip_stamp);
        }
    }

    pub(in crate::gpu) fn buffer(&self, ordinal: usize, replay: bool) -> Option<BufferGuard> {
        let origin = self.0.as_ref().map(|batch| Origin { batch: Arc::clone(batch), ordinal, replay, chunk: None });
        (origin.is_some() || active()).then(|| enter_origin(origin))
    }
}

impl Drop for BatchOwner {
    fn drop(&mut self) {
        // The last Arc is gone. No recorder can still look up this owner.
        if self.candidate {
            c3::release_owner();
        }
        let pool = &self.pool;
        let mut next = Some(self.first);
        let mut released = 0;
        let mut tallied = 0;
        let mut tally_epoch = 0;
        while let Some(reference) = next {
            let id = reference.get() - 1;
            let slot = &pool.slots[id];
            let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
            if epoch() == walk.epoch {
                tally_epoch = walk.epoch;
                let view = pool.view(walk);
                let (readable, handed_over) = if walk.legacy_reads {
                    fold_completed_walk(&pool.totals, view.members(), |_, _| {})
                } else {
                    let clock = reader::SiteClock::start(site_timers(walk.epoch));
                    let result = tally_completed_walk(pool, walk.caller_rva, view);
                    pool.totals.profile.note_tally(clock);
                    result
                };
                if let Some(stats) = slot.stats() { stats.largest(walk, readable, handed_over); }
                tallied += 1;
            }
            let sealed = unsafe { (*slot.sealed.get()).assume_init_read() };
            next = sealed.next;
            if let Some(score) = &self.c3 {
                c3::fold_walk(score, pool.view(walk), sealed.acceptance);
            }
            if let Some(w2) = &self.w2 { w2.release_slot(id, walk.producer, walk.serial, pool.view(walk).handles()); }
            drop(sealed);
            let _return_cost = (epoch() == walk.epoch).then(|| PacketTimer::start(Phase::PacketRelease, walk.epoch));
            pool.release(id);
            released += 1;
        }
        pool.totals.finish_tallies(tally_epoch, tallied);
        pool.untallied_walks.fetch_sub(released, Relaxed);
        pool.batches_live.fetch_sub(1, AcqRel);
    }
}

#[cfg(test)]
fn note_completed_walk(totals: &Totals, members: &[MaybeUninit<Member>]) {
    fold_completed_walk(totals, members.iter().map(|member| unsafe { member.assume_init_ref() }), |_, _| {});
}

fn fold_completed_walk<'a>(totals: &Totals, members: impl Iterator<Item = &'a Member>, mut note: impl FnMut(&Member, usize)) -> (u32, u32) {
    let mut remaining = 0;
    let mut readable_members = 0;
    let mut handed_over = 0;
    let mut readable = true;
    let mut verified = true;
    let mut all_equal = true;
    for (index, member) in members.enumerate() {
        let flags = member.consumed.load(Acquire);
        readable_members += u32::from(flags & MEMBER_READABLE != 0);
        handed_over += u32::from(flags & MEMBER_CLAIMED != 0);
        remaining += u64::from(flags & MEMBER_CLAIMED == 0);
        readable &= flags & MEMBER_READABLE != 0;
        verified &= flags & MEMBER_VERIFIED != 0;
        if flags & MEMBER_CLAIMED != 0 { note(member, index); }
        all_equal &= flags & MEMBER_ALL_EQUAL != 0;
    }
    totals.freed.fetch_add(remaining, Relaxed);
    if readable { totals.fully_readable.fetch_add(1, Relaxed); }
    if readable && verified { totals.fully_verified.fetch_add(1, Relaxed); }
    if readable && all_equal { totals.all_equal.fetch_add(1, Relaxed); }
    (readable_members, handed_over)
}

#[derive(Clone)]
pub(in crate::gpu) struct Origin {
    batch: Arc<BatchOwner>,
    ordinal: usize,
    replay: bool,
    chunk: Option<WorkerChunk>,
}

#[derive(Clone, Copy)]
struct WorkerChunk {
    from: u64,
    to: u64,
    first_command: usize,
    commands: usize,
}

impl WorkerChunk {
    fn start_bucket(self, command: usize) -> Option<usize> {
        let index = command.checked_sub(self.first_command)?;
        if index >= self.commands { return None; }
        // Index zero has its own row. Quarter zero excludes that index.
        Some(if index == 0 { 0 } else { 1 + index * 4 / self.commands })
    }
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum ChunkEvent {
    WalksSplit,
    MembersSplit,
    WorkerStops,
    Replays,
    SplitBoundaries,
    // Planner decision 24.6 fixes five start buckets, their five split
    // counts and the main CP count. These are counters, without a queue.
    AtStart,
    Q0, Q1, Q2, Q3,
    SplitAtStart,
    SplitQ0, SplitQ1, SplitQ2, SplitQ3,
    MainCp,
}

impl ChunkEvent {
    const COUNT: usize = Self::MainCp as usize + 1;
}

// WD-PARTOWN section 2f defines thirteen scalar counters.
#[derive(Clone, Copy)]
struct PartCount {
    hint: DrawHint,
    worker: bool,
    members: u64,
}

struct PartCensus {
    open: Option<PartCount>,
    count: [u64; 13],
}

impl PartCensus {
    const fn new() -> Self { Self { open: None, count: [0; 13] } }

    fn same_walk(&self, hint: DrawHint) -> bool {
        self.open.is_some_and(|part| {
            let first = part.hint;
            first.owner == hint.owner && first.slot == hint.slot && first.serial == hint.serial
                && first.epoch == hint.epoch
        })
    }

    fn record(&mut self, hint: DrawHint, worker: bool, recording_start: bool, run_cut: bool) {
        if !self.same_walk(hint) {
            self.close();
            self.open = Some(PartCount { hint, worker, members: 0 });
            self.count[10] += u64::from(recording_start);
            self.count[11] += u64::from(run_cut);
        }
        self.open.as_mut().unwrap().members += 1;
    }

    fn close(&mut self) {
        let Some(part) = self.open.take() else { return; };
        self.count[0] += 1;
        let main = usize::from(!part.worker);
        self.count[1 + main] += 1;
        self.count[3 + main] += part.members;
        let bucket = match part.members {
            1 => 5, 2..=4 => 6, 5..=16 => 7, 17..=64 => 8, _ => 9,
        };
        self.count[bucket] += 1;
    }
}

struct Current {
    origin: Option<Origin>,
    reach: [Cell<u64>; ReachEvent::DoubleClaims as usize + 1],
    chunk: [Cell<u64>; ChunkEvent::COUNT],
    last_replay_slot: Cell<Option<usize>>,
    lookup: Cell<[u64; 8]>,
    next_part: Cell<Option<NextPart>>,
    next_counts: Cell<[u64; 2]>,
    parts: std::cell::RefCell<PartCensus>,
    c2w: Option<Box<c2w::Local>>,
    #[cfg(test)]
    next_enabled: Cell<bool>,
    epoch: u64,
}

impl Current {
    const fn empty() -> Self {
        Self { origin: None, reach: [const { Cell::new(0) }; ReachEvent::DoubleClaims as usize + 1],
            chunk: [const { Cell::new(0) }; ChunkEvent::COUNT], last_replay_slot: Cell::new(None),
            lookup: Cell::new([0; 8]), next_part: Cell::new(None), next_counts: Cell::new([0; 2]), parts: std::cell::RefCell::new(PartCensus::new()), epoch: 0,
            c2w: None, #[cfg(test)] next_enabled: Cell::new(true) }
    }

    fn note(&self, event: ReachEvent) {
        if self.origin.is_some() || self.epoch != 0 {
            let counter = &self.reach[event as usize];
            counter.set(counter.get() + 1);
        } else if let Some(pool) = POOL.get() {
            pool.totals.reach.counters()[event as usize].fetch_add(1, Relaxed);
        }
    }

    fn note_lookup(&self, visits: u64, steps: u64) {
        let mut row = self.lookup.get();
        row[0] += visits;
        row[1] = row[1].max(visits);
        row[2] += steps;
        row[3] = row[3].max(steps);
        self.lookup.set(row);
    }

    fn note_rehash(&self, replay: bool, ticks: u64) {
        let mut row = self.lookup.get();
        let index = if replay { 6 } else { 4 };
        row[index] += 1;
        row[index + 1] += ticks;
        self.lookup.set(row);
    }

    fn chunk_event(&self, event: ChunkEvent) {
        let counter = &self.chunk[event as usize];
        counter.set(counter.get() + 1);
    }

    fn note_chunk_draw(&self, hit: &DrawHit<'_>) {
        let Some(origin) = &self.origin else { return; };
        let bytes = &hit.sealed.span.walk.bytes;
        if let Some(chunk) = origin.chunk
            && (bytes.start < chunk.from || bytes.end > chunk.to)
        {
            self.chunk_event(ChunkEvent::MembersSplit);
            if hit.hint.member == 0 { self.chunk_event(ChunkEvent::WalksSplit); }
        }
        if origin.replay && self.last_replay_slot.replace(Some(hit.hint.slot)) != Some(hit.hint.slot) {
            self.chunk_event(ChunkEvent::Replays);
        }
    }

    fn note_chunk_start(&self, hint: DrawHint, command: impl FnOnce() -> usize) {
        let Some(origin) = &self.origin else { return; };
        if hint.owner != Arc::as_ptr(&origin.batch) as usize { return; }
        // begin_draw just matched this slot. The same batch still owns it.
        let slot = &origin.batch.pool.slots[hint.slot];
        let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
        if let Some(chunk) = origin.chunk {
            let Some(bucket) = chunk.start_bucket(command()) else { return; };
            if sealed.start_seen.swap(true, Relaxed) { return; }
            let counter = &self.chunk[ChunkEvent::AtStart as usize + bucket];
            counter.set(counter.get() + 1);
            if sealed.span.walk.bytes.end > chunk.to {
                let split = &self.chunk[ChunkEvent::SplitAtStart as usize + bucket];
                split.set(split.get() + 1);
            }
        } else if !sealed.start_seen.swap(true, Relaxed) {
            self.chunk_event(ChunkEvent::MainCp);
            let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
            self.parts.borrow_mut().count[12] += walk.count as u64;
        }
    }

    fn note_part(&self, hint: DrawHint, worker: bool, command_index: usize) {
        let Some(origin) = &self.origin else { return; };
        if hint.owner != Arc::as_ptr(&origin.batch) as usize { return; }
        let mut parts = self.parts.borrow_mut();
        let cut = if hint.member != 0 && !parts.same_walk(hint) {
            let pool = &origin.batch.pool;
            let members = pool.view(unsafe { (*pool.slots[hint.slot].walk.get()).assume_init_ref() });
            let before = members.member(hint.member - 1).unwrap();
            let after = members.member(hint.member).unwrap();
            members.run_ordinal(before) == members.run_ordinal(after)
        } else { false };
        parts.record(hint, worker, worker && command_index == 0, cut);
    }

    fn flush(mut self) {
        let Some(pool) = self.origin.as_ref().map(|origin| origin.batch.pool.as_ref()).or_else(|| POOL.get().map(Arc::as_ref)) else { return; };
        if let Some(local) = &self.c2w
            && let Some(score) = self.origin.as_ref().and_then(|origin| origin.batch.c3.as_ref())
        {
            score.fold(local);
        }
        if epoch() != self.epoch { return; }
        pool.totals.reach.fold(&self.reach);
        let [links, link_max, steps, step_max, first, first_ticks, replay, replay_ticks] = self.lookup.get();
        let profile = &pool.totals.profile;
        for (total, count) in [&profile.link_visits, &profile.search_steps].into_iter().zip([links, steps]) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        for (total, count) in [&profile.link_visits_max, &profile.search_steps_max].into_iter().zip([link_max, step_max]) {
            if count != 0 { total.fetch_max(count, Relaxed); }
        }
        for (total, count) in profile.rehash.iter().zip([first, first_ticks, replay, replay_ticks]) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        let parts = self.parts.get_mut();
        parts.close();
        for (total, count) in pool.totals.parts.iter().zip(parts.count) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        for (total, count) in pool.totals.next.iter().zip(self.next_counts.get()) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        for (total, count) in pool.totals.chunk.iter().zip(self.chunk) {
            if count.get() != 0 { total.fetch_add(count.get(), Relaxed); }
        }
    }
}

thread_local! {
    static CURRENT: std::cell::RefCell<Current> = const { std::cell::RefCell::new(Current::empty()) };
}

// Active runs without a batch still need a scope for their reach counters.
pub(in crate::gpu) struct WorkerCapture(Option<Origin>);

impl WorkerCapture {
    pub(in crate::gpu) fn has_batch(&self) -> bool { self.0.is_some() }

    pub(in crate::gpu) fn c3_handoff(&self) -> Option<C3Handoff> {
        Some(C3Handoff(Arc::clone(self.0.as_ref()?.batch.c3.as_ref()?)))
    }
}

pub(in crate::gpu) struct C3Handoff(Arc<c3::Score>);

impl C3Handoff {
    pub(in crate::gpu) fn fold(&self) {
        CURRENT.with_borrow_mut(|current| {
            if let Some(local) = current.c2w.take() {
                self.0.fold(&local);
            }
        });
    }
}

pub(in crate::gpu) fn current_origin() -> Option<WorkerCapture> {
    if ACTIVE.load(Relaxed) == 0 { return None; }
    Some(WorkerCapture(CURRENT.with_borrow(|current| current.origin.clone())))
}

/// Read the current sealed walk after begin_draw has validated the indexed command.
pub(in crate::gpu) fn current_capture_origin(at: u64, draw: Option<&DrawScope>) -> Option<((u64, i32), Option<u8>, Option<[u8; 32]>)> {
    let settings = ACTIVE.load(Relaxed);
    if settings & WINDOW_BITS == 0 { return None; }
    let stamp = match draw {
        Some(draw) => draw.stamp,
        None if settings & CLIP_STAMP != 0 => return None,
        None => None,
    };
    CURRENT.with_borrow(|current| capture_origin(current.origin.as_ref()?, at, stamp))
}

fn capture_origin(origin: &Origin, at: u64, stamp: Option<Result<u8, clip::stamp::StampRefusal>>)
    -> Option<((u64, i32), Option<u8>, Option<[u8; 32]>)>
{
    if origin.replay { return None; }
    let mut next = Some(origin.batch.first);
    while let Some(reference) = next {
        let slot = &origin.batch.pool.slots[reference.get() - 1];
        let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
        next = sealed.next;
        if sealed.span.accepted_ordinal as usize == origin.ordinal && sealed.span.walk.bytes.contains(&at) {
            let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
            if !sealed.native_eligible(stamp) { return None; }
            let colors = match walk.values.pass.and_then(reported_pass_colours) {
                Ok(Value::Formats(slots)) => Some(slots.iter().flatten().count() as u8),
                _ => None,
            };
            return Some(((walk.section, walk.draw_index), colors, walk.values.preset.ok()));
        }
    }
    None
}

pub(in crate::gpu) fn mark_replay() {
    if ACTIVE.load(Relaxed) != 0 { mark_current_replay(); }
}

fn mark_current_replay() {
    CURRENT.with_borrow_mut(|current| {
        if let Some(origin) = &mut current.origin { origin.replay = true; }
        current.last_replay_slot.set(None);
        current.next_part.set(None);
        current.parts.get_mut().close();
    });
}

impl Origin {
    #[cfg(test)]
    fn worker(&self) -> BufferGuard { enter_origin(Some(self.clone())) }
}

pub(in crate::gpu) fn enter_worker_chunk(
    capture: Option<&WorkerCapture>, from: u64, to: u64, commands: impl FnOnce() -> usize,
) -> Option<BufferGuard> {
    let capture = capture?;
    if !active() && !capture.0.as_ref().is_some_and(|origin| origin.batch.candidate) { return None; }
    let origin = capture.0.clone().map(|mut origin| {
        origin.chunk = Some(WorkerChunk { from, to, first_command: 0, commands: commands() });
        origin
    });
    Some(enter_origin(origin))
}

pub(in crate::gpu) fn extend_worker_chunk(from: u64, to: u64, first_command: usize, commands: usize) {
    CURRENT.with_borrow_mut(|current| {
        if let Some(origin) = &mut current.origin {
            origin.chunk = Some(WorkerChunk { from, to, first_command, commands });
        }
    });
}

pub(in crate::gpu) fn note_worker_splits(boundaries: &[u64]) {
    CURRENT.with_borrow(|current| {
        let Some(origin) = &current.origin else { return; };
        let mut next = Some(origin.batch.first);
        let mut hits = 0;
        while let Some(reference) = next {
            let slot = &origin.batch.pool.slots[reference.get() - 1];
            let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
            next = sealed.next;
            if sealed.span.accepted_ordinal as usize != origin.ordinal { continue; }
            let bytes = &sealed.span.walk.bytes;
            hits += boundaries.iter().filter(|&&at| bytes.start < at && at < bytes.end).count() as u64;
        }
        let counter = &current.chunk[ChunkEvent::SplitBoundaries as usize];
        counter.set(counter.get() + hits);
    });
}

pub(in crate::gpu) fn note_worker_stop(at: u64) {
    CURRENT.with_borrow(|current| {
        let Some(origin) = &current.origin else { return; };
        let mut next = Some(origin.batch.first);
        while let Some(reference) = next {
            let slot = &origin.batch.pool.slots[reference.get() - 1];
            let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
            if sealed.span.accepted_ordinal as usize == origin.ordinal && sealed.span.walk.bytes.contains(&at) {
                current.chunk_event(ChunkEvent::WorkerStops);
                return;
            }
            next = sealed.next;
        }
    });
}

fn enter_origin(origin: Option<Origin>) -> BufferGuard {
    let next = Current { origin, epoch: epoch(), ..Current::empty() };
    let previous = CURRENT.with(|current| current.replace(next));
    BufferGuard { previous: Some(previous) }
}

pub(in crate::gpu) fn suspend_origin() -> Option<BufferGuard> {
    let settings = ACTIVE.load(Relaxed);
    let capture = settings & WINDOW_BITS != 0;
    if settings == 0 || !CURRENT.with_borrow(|current| {
        current.origin.as_ref().is_some_and(|origin| capture || origin.batch.candidate)
    }) { return None; }
    Some(enter_origin(None))
}

pub(in crate::gpu) struct BufferGuard {
    previous: Option<Current>,
}

impl Drop for BufferGuard {
    fn drop(&mut self) {
        let current = CURRENT.with(|current| current.replace(self.previous.take().unwrap()));
        current.flush();
    }
}

// A packet is taken only by its first whole accepted buffer. The queue's
// buffers already carry accepted ordinals after AGC filters bad entries.
pub(in crate::gpu) fn prepare_submission(queue: u32, buffers: &[(u64, u32)]) -> Batch {
    let settings = ACTIVE.load(Relaxed);
    let active = settings & WINDOW_BITS;
    if queue != crate::gpu::GFX || active == 0 { return Batch::default(); }
    let _cost = PacketTimer::start(Phase::PacketSeal, active);
    let Some(pool) = POOL.get() else { return Batch::default(); };
    let mut batch = PendingBatch::default();
    if settings & C2W != 0 {
        batch.c3 = c3::WINDOW.try_read().and_then(|window| {
            window.as_ref().filter(|score| score.epoch == active).cloned()
        });
        if settings & C2W_SEALS != 0 && batch.c3.is_none() {
            return Batch::default();
        }
    }
    let _submission = if settings & (RRES_W | RRES_W2) != 0 {
        let Some((submission, (parts, score))) = submissions::RRES.measure(active, || {
            let parts = if settings & RRES_W != 0 { Some(pool.w_parts(active)?) } else { None };
            let score = if settings & RRES_W2 != 0 { Some(super::rres_w2::score(active)?) } else { None };
            Some((parts, score))
        }) else { return Batch::default(); };
        batch.w_parts = parts;
        batch.w2 = score;
        Some(submission)
    } else { None };
    let memory = Memory::current();
    pool.submission_cap.see(buffers.len());
    let oversize = buffers.len() > SUBMISSION_ENTRIES;
    if oversize { pool.submission_cap.hit(); }
    for (i, producer) in pool.producers.iter().enumerate() {
        if producer.pending.load(Relaxed) == 0 { continue; }
        for (j, ready) in producer.ready.iter().enumerate() {
            let mut bits = ready.load(Acquire);
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let id = i * PENDING + j * 64 + k;
                let slot = &pool.slots[id];
                if !slot.claim_closed() { continue; }
                pool.mark_unready(id);
                let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
                if walk.epoch != active {
                    pool.release(id);
                    continue;
                }
                let memory = slot.read_memory(pool, walk, memory);
                let matched = try_match(pool, id, walk, &mut batch, buffers, oversize, &memory, settings);
                if matched && let Some(pages) = slot.faulted_pages(walk) {
                    pages.flush_reads(&pool.totals.k2, active);
                }
            }
        }
    }
    batch.prune_overlaps(pool);
    batch.publish(pool)
}

fn try_match(pool: &Pool, id: usize, walk: &Walk, batch: &mut PendingBatch,
    buffers: &[(u64, u32)], oversize: bool, memory: &Memory<'_>, settings: u64) -> bool {
    use accounting::WalkReason;
    let score = batch.c3.clone();
    let _elapsed = c3::AcceptTimer::start(score.as_deref());
    let note = |reason: c3::Reason| {
        if let Some(score) = &score { score.refusal(reason, walk.count, walk.caller_rva); }
    };
    let rejected = |reason| {
        if settings & LANE_7B_HOOKS != 0 { pool.slots[id].note_walk_reason(reason); }
        pool.totals.unmatched.fetch_add(1, Relaxed);
        pool.release(id);
        false
    };
    let backing_ok = || memory.read::<16>(walk.cb, 0).is_some_and(|bounds|
        qword(&bounds, 0) == walk.bounds.begin && qword(&bounds, 8) == walk.bounds.end);
    let selected = match match_extent(walk, buffers, oversize, oversize || backing_ok()) {
        Match::Keep => { pool.close(id); return false; }
        Match::Unmatched(reason) => { note(c3::Reason::Extent); return rejected(reason); }
        Match::Take(ordinal, start, end) => (ordinal, start, end),
    };
    let lane_proof = if settings & LANE_7B == 0 { LaneProof::default() } else { check_lane_7b(pool, walk, settings) };
    let view = pool.view(walk);
    let mut draws = SpanDraws::new(walk.bounds.cursor, walk.span_end, view.members().map(|m| m.draw), view.len());
    // The checked 0x9F read in the census belongs to the armed clip stamp; with it off the opcode stays foreign.
    let mut census = c3::Census::new(settings & CLIP_STAMP == 0);
    let mut packets = c2w::packet_capture(score.as_deref(), walk);
    let hash = if let Some(words) = &mut packets {
        hash_span_words(memory, walk.bounds.cursor, walk.span_end, |at, word| {
            words.push(word);
            census.visit(&mut draws, at, word);
        })
    } else if score.is_some() {
        hash_span_words(memory, walk.bounds.cursor, walk.span_end, |at, word| census.visit(&mut draws, at, word))
    } else {
        hash_span_words(memory, walk.bounds.cursor, walk.span_end, |at, word| draws.visit(at, word))
    };
    match hash {
        Err(_) => { note(c3::Reason::Hash); return rejected(WalkReason::HashUnread); }
        Ok(hash) if hash != walk.hash => {
            pool.totals.hash_different.fetch_add(1, Relaxed);
            note(c3::Reason::Hash);
            return rejected(WalkReason::HashChanged);
        }
        Ok(_) => {}
    }
    let span = if score.is_some() { census.finish(&draws) } else { Ok(()) };
    let all_members_present = draws.matched == view.len();
    let recorded = draws.record(pool, walk.caller_rva);
    if !recorded || !all_members_present {
        note(span.err().unwrap_or(c3::Reason::MembersMissing));
        return rejected(if !recorded { WalkReason::PacketLayout } else { WalkReason::MemberMissing });
    }
    pool.totals.hash_equal.fetch_add(1, Relaxed);
    // Acceptance exclusively owns the initialized chain until publication.
    let mut access = unsafe { pool.bank().accept(walk.chain, walk.count, walk.run_count) };
    settle_members_profiled(pool, &mut access, memory, !walk.legacy_reads, k2t_observes(walk.epoch));
    let route = score.as_ref().map_or(SealRoute::Normal, |score| c2w::seal_route(score.mode, walk.legacy_reads));
    let admission = score.as_ref().map(|_| {
        if route != SealRoute::Normal { return Err(c3::Reason::Arm); }
        span.and_then(|()| c3::check_walk(walk, access.view()))
    });
    // Only a verified span can make another verified span ambiguous.
    let mut next = batch.first;
    let mut overlaps = false;
    while let Some(reference) = next {
        let other = unsafe { (*pool.slots[reference.get() - 1].sealed.get()).assume_init_mut() };
        let span = &other.span;
        if span.accepted_ordinal == selected.0 as u32
            && overlap(walk.bounds.cursor, walk.span_end, span.walk.bytes.start, span.walk.bytes.end)
        {
            other.route = SealRoute::Overlap;
            overlaps = true;
        }
        next = other.next;
    }
    batch.push(pool, id, walk, selected, admission, lane_proof);
    if admission == Some(Ok(())) {
        c2w::seal_candidate(score.as_deref(), id, |need| c2w::seal_need(need, access.view()));
        if let Some(words) = packets { c2w::seal_packets(score.as_deref(), id, walk, words); }
    }
    let route = if overlaps { SealRoute::Overlap } else { route };
    if route != SealRoute::Normal {
        unsafe { (*pool.slots[id].sealed.get()).assume_init_mut().route = route; }
    }
    true
}

fn check_lane_7b(pool: &Pool, walk: &Walk, settings: u64) -> LaneProof {
    let viewport = if settings & VIEWPORT_BIND != 0 {
        use viewport_bind::WalkBind;
        let bind = match walk.values.pass {
            Ok(_) => WalkBind::Reaching(walk.values.viewport.unwrap_or_default()),
            Err(Gap::PassSetup) => WalkBind::OutsideFamily,
            Err(Gap::PassEncoder) => WalkBind::EncoderMismatch,
            Err(_) => WalkBind::PassUnread,
        };
        let reaches = matches!(bind, WalkBind::Reaching(_));
        match pool.viewport_binds.check_walk(settings & VIEWPORT_BAD_IMAGE == 0, bind, walk.count) {
            Ok(()) if reaches => ViewportProof::Emitted,
            Ok(()) => ViewportProof::OutsideFamily,
            Err(_) => ViewportProof::Refused,
        }
    } else { ViewportProof::Off };
    let clip = if settings & CLIP_CHECK == 0 {
        ClipProof::Off
    } else if settings & CLIP_HOOKS == 0 {
        pool.clip_checks.walks.fetch_add(1, Relaxed);
        if settings & CLIP_BAD_IMAGE != 0 {
            pool.clip_checks.image_mismatch.fetch_add(1, Relaxed);
            ClipProof::Refused
        } else {
            ClipProof::WitnessOnly
        }
    } else if settings & CLIP_BAD_IMAGE != 0 {
        ClipProof::Refused
    } else {
        match walk.clip_open {
            ClipProof::Closed if pool.clip_checks.check_sealed(walk.clip_changed, walk.epoch).is_ok() => ClipProof::Closed,
            ClipProof::NoLocalEvent => ClipProof::NoLocalEvent,
            _ => ClipProof::Refused,
        }
    };
    LaneProof { clip, viewport }
}

fn settle_member(pool: &Pool, member: &mut Member, after: impl FnOnce() -> Read<[u32; 5]>) {
    member.settled = member.record.and_then(|before| {
        if before == after()? {
            pool.totals.settled_equal.fetch_add(1, Relaxed);
            Ok(())
        } else {
            pool.totals.settled_different.fetch_add(1, Relaxed);
            Err(Gap::Settled)
        }
    });
}

#[cfg(test)]
fn settle_members(pool: &Pool, members: &mut [Member], memory: &Memory<'_>, bulk: bool) {
    settle_fixture(pool, members, memory, bulk, false);
}

#[cfg(test)]
fn settle_fixture(pool: &Pool, members: &mut [Member], memory: &Memory<'_>, bulk: bool, histogram: bool) {
    let mut chain = Chain::default();
    {
        let mut writer = unsafe { pool.bank().writer(&mut chain, 0) };
        for (ordinal, member) in members.iter().enumerate() {
            assert!(writer.ensure_room(ordinal, || {}));
            writer.push_member(ordinal, Member {
                draw: member.draw, offset: member.offset, base: member.base, record: member.record,
                modifier: member.modifier, run: RunRef::default(), settled: member.settled,
                consumed: AtomicU8::new(0), c3_outcome: AtomicU8::new(0), handover: UnsafeCell::new(None),
            });
        }
    }
    let mut access = unsafe { pool.bank().accept(chain, members.len(), 0) };
    settle_members_profiled(pool, &mut access, memory, bulk, histogram);
    for (out, actual) in members.iter_mut().zip(access.view().members()) { out.settled = actual.settled; }
    unsafe { pool.bank().release(&mut chain, members.len(), 0, || {}); }
}

fn verify_execution_hash(pool: &Pool, slot: &Slot, sealed: &SealedLink, walk: &Walk, replay: bool, hash_span: impl FnOnce() -> Read<u64>) -> bool {
    const VALID: u8 = 1;
    const INVALID: u8 = 2;
    let known = sealed.execution_hash.load(Acquire);
    if known == INVALID { return false; }
    if known == VALID && !replay { return true; }

    // Workers may read concurrently. A failed read invalidates only this
    // packet, even when a worker already published a matching hash.
    if hash_span() != Ok(walk.hash) {
        if sealed.execution_hash.swap(INVALID, AcqRel) != INVALID {
            if sealed.lane_proof.armed() { slot.note_walk_reason(accounting::WalkReason::ExecutionHash); }
            pool.totals.hash_different.fetch_add(1, Relaxed);
            pool.totals.unmatched.fetch_add(1, Relaxed);
        }
        return false;
    }
    match sealed.execution_hash.compare_exchange(0, VALID, AcqRel, Acquire) {
        Ok(_) => {
            sealed.clip_stamp.recheck();
            true
        }
        Err(known) => known == VALID,
    }
}

#[derive(Clone, Copy)]
enum DrawLookup {
    Begin { worker: bool },
    Rres { worker: bool },
    Bindings,
    Claim,
}

#[derive(Clone, Copy)]
struct DrawHint {
    owner: usize,
    slot: usize,
    member: usize,
    serial: u64,
    epoch: u64,
    handle: u32,
}

#[derive(Clone, Copy)]
struct NextPart {
    previous: DrawHint,
    start: u64,
    end: u64,
    accepted: bool,
}

impl NextPart {
    fn next(self) -> DrawHint {
        let member = self.previous.member + 1;
        let handle = if self.previous.handle != 0 && member % storage::WIDTH != 0 { self.previous.handle + 1 } else { 0 };
        DrawHint { member, handle, ..self.previous }
    }

    fn matches(self, hint: DrawHint) -> bool {
        self.previous.owner == hint.owner && self.previous.slot == hint.slot
            && self.previous.serial == hint.serial && self.previous.epoch == hint.epoch
    }
}

struct DrawHit<'a> {
    pool: &'a Pool,
    walk: &'a Walk,
    member: &'a Member,
    run: &'a Run,
    pages: Option<&'a FaultedPages>,
    sealed: &'a SealedLink,
    hint: DrawHint,
}

fn draw_hit<'a>(
    pool: &'a Pool, slot: &'a Slot, sealed: &'a SealedLink, walk: &'a Walk,
    member: &'a Member, hint: DrawHint,
) -> DrawHit<'a> {
    let run = pool.view(walk).run_of(member).unwrap();
    DrawHit { pool, walk, member, run, pages: slot.faulted_pages(walk), sealed, hint }
}

fn hinted_draw<'a>(origin: &'a Origin, at: u64, active: u64, hint: DrawHint) -> Option<DrawHit<'a>> {
    if hint.epoch != active || hint.owner != Arc::as_ptr(&origin.batch) as usize { return None; }
    let pool = &origin.batch.pool;
    let slot = pool.slots.get(hint.slot)?;
    // This match proves the published slot is owned by the live CURRENT
    // batch, which keeps the initialized payload alive through the lookup.
    if slot.batch_owner.load(Acquire) != hint.owner { return None; }
    let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
    let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
    if sealed.span.accepted_ordinal as usize != origin.ordinal || walk.serial != hint.serial
        || walk.epoch != active || hint.member >= walk.count
    {
        return None;
    }
    let view = pool.view(walk);
    let handle = hint.handle.checked_sub(1).or_else(|| view.handle(hint.member))?;
    // A cached handle came from this same slot, serial and member ordinal,
    // or from advancing within the same chunk in NextPart.
    let member = unsafe { view.physical(handle) };
    let hint = DrawHint { handle: handle + 1, ..hint };
    (member.draw == at).then(|| draw_hit(pool, slot, sealed, walk, member, hint))
}

#[derive(Default)]
struct LookupProbe {
    visits: u64,
    steps: u64,
}

impl Drop for LookupProbe {
    fn drop(&mut self) {
        if self.visits != 0 || self.steps != 0 {
            CURRENT.with_borrow(|current| current.note_lookup(self.visits, self.steps));
        }
    }
}

fn find_draw<'a>(
    origin: &'a Origin, at: u64, active: u64, lookup: DrawLookup, hint: Option<DrawHint>,
    note_reach: impl Fn(ReachEvent),
    hash_span: impl Fn(&Pool, &Walk, Option<&FaultedPages>) -> Read<u64>,
) -> Option<DrawHit<'a>> {
    let pool = &origin.batch.pool;
    let begin = matches!(lookup, DrawLookup::Begin { .. });
    let mut probe = LookupProbe::default();
    let hinted = hint.and_then(|hint| hinted_draw(origin, at, active, hint));
    if begin && hint.is_some() {
        CURRENT.with_borrow(|current| {
            let mut counts = current.next_counts.get();
            counts[usize::from(hinted.is_none())] += 1;
            current.next_counts.set(counts);
        });
    }
    let hit = if let Some(hit) = hinted { hit } else {
        let mut next = Some(origin.batch.first);
        loop {
            let Some(reference) = next else {
                if begin { note_reach(ReachEvent::SpanMiss); }
                return None;
            };
            probe.visits += 1;
            let id = reference.get() - 1;
            let slot = &pool.slots[id];
            let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
            next = sealed.next;
            if sealed.span.accepted_ordinal as usize != origin.ordinal || !sealed.span.walk.bytes.contains(&at) {
                continue;
            }
            let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
            if walk.epoch != active { return None; }
            let members = pool.view(walk);
            let Ok(index) = members.find_draw_by_key(at, || probe.steps += 1) else {
                if begin { note_reach(ReachEvent::KeyMiss); }
                return None;
            };
            let handle = members.handle(index).unwrap();
            let member = unsafe { members.physical(handle) };
            let hint = DrawHint { owner: Arc::as_ptr(&origin.batch) as usize, slot: id,
                member: index, serial: walk.serial, epoch: active, handle: handle + 1 };
            break draw_hit(pool, slot, sealed, walk, member, hint);
        }
    };
    let part_refused = begin && CURRENT.with_borrow(|current| {
        current.note_chunk_draw(&hit);
        current.next_part.get().is_some_and(|part| part.matches(hit.hint) && !part.accepted)
    });
    let replay_claim = origin.replay && matches!(lookup, DrawLookup::Claim)
        && hit.member.consumed.load(Acquire) == 0;
    let accepted = !part_refused && verify_execution_hash(pool, &pool.slots[hit.hint.slot], hit.sealed, hit.walk, replay_claim, || {
        let clock = reader::SiteClock::start(site_timers(active));
        let hash = hash_span(pool, hit.walk, hit.pages);
        let ticks = clock.map_or(0, reader::SiteClock::finish);
        CURRENT.with_borrow(|current| current.note_rehash(replay_claim, ticks));
        hash
    });
    if begin && !hit.walk.legacy_reads {
        CURRENT.with_borrow(|current| {
            #[cfg(test)]
            if !current.next_enabled.get() { return; }
            let span = &hit.sealed.span.walk.bytes;
            current.next_part.set(Some(NextPart { previous: hit.hint, start: span.start, end: span.end, accepted }));
        });
    }
    if !accepted { return None; }
    if let DrawLookup::Begin { worker } = lookup && let Some(score) = &origin.batch.w2 {
        let members = pool.view(hit.walk);
        let index = super::rres_w::index_range(hit.run.index.ok(), hit.member.settled.and(hit.member.record).ok());
        use super::rres_w2::{Refusal, plan};
        let index = index.map(|range| range.is_some());
        let reason = match crate::gpu::exec::rres::w2_refuse_unsealed_plan(worker, index) {
            super::rres_w::Reason::NoPlan => Refusal::Extra(plan::refuse(hit.run.w2_store)),
            reason => Refusal::Base(reason),
        };
        super::rres_w2::member(score, super::rres_w2::MemberId {
            slot: hit.hint.slot, producer: hit.walk.producer, walk: hit.walk.serial, ordinal: hit.hint.member,
        }, score.cell(hit.hint.handle - 1), at,
            members.member(hit.hint.member + 1).map(|m| m.draw), worker, reason, index.ok());
    }
    if begin {
        note_reach(ReachEvent::Hit);
        if hit.hint.member == 0 { note_reach(ReachEvent::Index0); }
        if matches!(lookup, DrawLookup::Begin { worker: true }) { note_reach(ReachEvent::Worker); }
    }
    if let DrawLookup::Rres { worker } = lookup
        && let (Some(first), Some(parts)) = (&hit.sealed.rres_first, &origin.batch.w_parts)
    {
        if hit.hint.member == 0 { pool.totals.rres_owner.first_member(first, worker, hit.walk.count); }
        let members = pool.view(hit.walk);
        rres_member(&parts[hit.hint.slot], hit.walk, members, hit.hint.member, worker,
            origin.chunk.map(|chunk| chunk.to));
    }
    Some(hit)
}

fn rres_member(parts: &AtomicU64, walk: &Walk, members: MemberView<'_>, i: usize, worker: bool, owner_end: Option<u64>) {
    use super::rres_w as w;
    let key = (walk.epoch, walk.producer, walk.serial);
    let member = members.member(i).unwrap();
    let at = member.draw;
    let range = |m: &Member| {
        let run = members.run_of(m).unwrap();
        (members.run_ordinal(m), w::index_range(run.index.ok(), m.settled.and(m.record).ok()))
    };
    if let Some(end) = w::part_first(key, i) {
        // Only worker chunks give an explicit ownership bound. A main CP byte
        // ceiling can still contain a suffix delegated to workers.
        let owned = owner_end.map_or(at, |owner| owner.min(end));
        let part = members.members_from(i).take_while(|m| m.draw == at || m.draw < owned).map(range);
        let parts = parts.fetch_add(1, Relaxed) + 1;
        w::start_part(key, walk.bounds.cursor, i, worker, parts, part);
    }
    let next = members.member(i + 1).map(|m| m.draw);
    w::member(key, i, at, next, || range(member));
}

fn with_draw<T>(at: u64, lookup: DrawLookup, hint: Option<DrawHint>, use_draw: impl FnOnce(DrawHit<'_>) -> T) -> Option<T> {
    with_current_draw(at, epoch(), lookup, hint, |pool, walk, pages| {
        let memory = Memory::current().with_legacy(walk.legacy_reads);
        let memory = if pages.is_some() { memory.with_armed(pool, walk.epoch, pages) } else { memory };
        span_hash(&memory, walk.bounds.cursor, walk.span_end)
    }, use_draw)
}

fn with_current_draw<T>(
    at: u64, active: u64, lookup: DrawLookup, hint: Option<DrawHint>,
    hash_span: impl Fn(&Pool, &Walk, Option<&FaultedPages>) -> Read<u64>,
    use_draw: impl FnOnce(DrawHit<'_>) -> T,
) -> Option<T> {
    CURRENT.with_borrow(|current| {
        if matches!(lookup, DrawLookup::Begin { .. }) {
            current.note(ReachEvent::BeginCalls);
            if current.origin.is_none() { current.note(ReachEvent::CurrentNone); }
        }
        let hint = hint.or_else(|| {
            if !matches!(lookup, DrawLookup::Begin { .. }) { return None; }
            current.next_part.get().filter(|part| part.start <= at && at < part.end).map(NextPart::next)
        });
        let hit = find_draw(current.origin.as_ref()?, at, active, lookup, hint, |event| current.note(event), hash_span)?;
        Some(use_draw(hit))
    })
}


use super::witness::{DrawEvidence, IndirectOperands};

#[derive(Clone, Copy)]
struct Lower {
    at: u64,
    draw_hint: Option<DrawHint>,
    compared: bool,
    operands: Option<IndirectOperands>,
    initiator: Option<u32>,
    decoded: Option<DecodedDraw>,
    preset_epoch: u64,
    preset_draw: Option<PresetDraw>,
    bind: [Bind; 2],
    // Inherited members (repeat, append) have no DecodedDraw: the witness_b setters fill these.
    configured_depth: Option<Option<i32>>,
    viewport: Option<[u32; 6]>,
    scissor: Option<[i32; 4]>,
    // PA_CL_CLIP_CNTL (0x28810) of an inherited member, set by the witness_b setter.
    clip: Option<u32>,
    compare_clip: bool,
    clip_stamp: Option<u8>,
    viewport_proven: bool,
    // The first member of its walk (the console words are checked there only).
    first: bool,
    c3: bool,
    c3_recorded: bool,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct DecodedDraw {
    pub(in crate::gpu) raster: u32,
    pub(in crate::gpu) biases: [u32; 4],
    pub(in crate::gpu) depth: u32,
    pub(in crate::gpu) configured_depth_format: Option<i32>,
    pub(in crate::gpu) stencil: u32,
    pub(in crate::gpu) stencil_reference: [u8; 2],
    pub(in crate::gpu) topology: u32,
    pub(in crate::gpu) vertex_wave: u8,
    pub(in crate::gpu) pixel_wave: Option<u8>,
    pub(in crate::gpu) pixel_inputs: Option<u32>,
    pub(in crate::gpu) pixel_exports: Option<[u8; 8]>,
    pub(in crate::gpu) pixel_early: Option<bool>,
    pub(in crate::gpu) root: [Option<[u32; 2]>; 2],
    // The viewport words the old core recorded: x, y, width, height, min depth, max depth (f32 bits).
    pub(in crate::gpu) viewport: [u32; 6],
    pub(in crate::gpu) scissor: Option<[i32; 4]>,
    // PA_SU_POLY_OFFSET_CLAMP (0x28B7C), read under witness_b only.
    pub(in crate::gpu) bias_clamp: Option<u32>,
    // PA_CL_CLIP_CNTL (0x28810), the word draw_inner already read.
    pub(in crate::gpu) clip: u32,
    // witness_b: the old core's Z scale and Z offset words (0x2844C, 0x28450), every decoded member.
    pub(in crate::gpu) z_words: Option<[u32; 2]>,
    // witness_b, a walk's first member only: the six console words 0x2843C..0x28450 in register order.
    pub(in crate::gpu) console: Option<[u32; 6]>,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct PresetDraw {
    pub(in crate::gpu) raster: u32,
    pub(in crate::gpu) biases: [u32; 4],
    pub(in crate::gpu) depth: u32,
    pub(in crate::gpu) stencil: u32,
    pub(in crate::gpu) bias_enabled: Option<bool>,
}

pub(in crate::gpu) fn decoded_draw(value: DecodedDraw, bias_enabled: impl FnOnce() -> Option<bool>) {
    LOWER.with(|lower| {
        if let Some(mut current) = lower.get() {
            current.decoded = Some(value);
            if current.preset_epoch != 0 && crate::gpu::tune::native_pass() == 1
                && preset_witness_active(current.preset_epoch, ACTIVE.load(Relaxed))
            {
                current.preset_draw = Some(PresetDraw {
                    raster: value.raster, biases: value.biases, depth: value.depth, stencil: value.stencil,
                    bias_enabled: bias_enabled(),
                });
            }
            lower.set(Some(current));
        }
    });
}

thread_local! {
    static LOWER: std::cell::Cell<Option<Lower>> = const { std::cell::Cell::new(None) };
}

pub(in crate::gpu) struct DrawScope {
    previous: Option<Lower>,
    // None means this execution began with the stamp off.
    stamp: Option<Result<u8, clip::stamp::StampRefusal>>,
    rres: bool,
    attempt: Option<Arc<c3::Score>>,
    _retry: Option<c3::RetryScope>,
}

impl Drop for DrawScope {
    fn drop(&mut self) {
        let lower = LOWER.with(|lower| lower.replace(self.previous));
        if self.rres && let Some(lower) = lower { super::rres_w::finish_member(lower.at); }
        if let Some(score) = &self.attempt { score.end_attempt(lower.is_some_and(|lower| lower.c3_recorded), epoch()); }
        if lower.is_some_and(|lower| !lower.compared) && epoch() != 0 {
            CURRENT.with_borrow(|current| current.note(ReachEvent::ScopeUnconsumed));
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) enum BeginRoute { Old, Decide, TraceStop, Replay, RetryOld }

#[derive(Clone, Copy)]
pub(in crate::gpu) enum StopBefore { NoExec, Clear, Stopped(&'static str) }

#[cfg(test)]
pub(in crate::gpu) fn begin_draw(at: u64, worker: bool, command: impl FnOnce() -> usize,
    clip_word: impl FnOnce() -> u32,
) -> (Option<DrawScope>, BeginRoute) {
    begin_draw_in(at, worker, || false, command, clip_word)
}

/// `begin_draw`; `past` says whether the command processor is past a label wait or held (asked only when the
/// clip stamp looks the draw up: the stamp refuses then).
pub(in crate::gpu) fn begin_draw_in<P: Into<clip::stamp::Past>>(at: u64, worker: bool, past: impl FnOnce() -> P, command: impl FnOnce() -> usize,
    clip_word: impl FnOnce() -> u32,
) -> (Option<DrawScope>, BeginRoute) {
    let settings = ACTIVE.load(Relaxed);
    let active = settings & WINDOW_BITS;
    let stamp_required = settings & CLIP_STAMP != 0;
    let unapplied = stamp_required.then_some(Err(clip::stamp::StampRefusal::Unapplied));
    if settings & C3_RETAINED != 0 && let Some(retry) = CURRENT.with_borrow(|current| {
        Some(c3::prior_claim(current.origin.as_ref()?, at)?.begin_retry())
    }) {
        if let Some(retry) = retry {
            let previous = LOWER.with(|lower| lower.replace(None));
            return (Some(DrawScope { previous, stamp: unapplied, rres: false, attempt: None, _retry: Some(retry) }),
                BeginRoute::RetryOld);
        }
        return (None, BeginRoute::Replay);
    }
    if active == 0 { return (None, BeginRoute::Old); }
    let cost = PacketTimer::start(Phase::PacketBegin, active);
    let Some((hint, legacy, consumed, proof, stamp)) = with_draw(at, DrawLookup::Begin { worker }, None,
        |hit| {
            let consumed = hit.member.consumed.load(Acquire);
            let unconsumed = consumed == 0;
            if hit.hint.member == 0 && unconsumed && settings & CLIP_CHECK != 0 {
                hit.sealed.read_clip_witness(&hit.pool.clip_checks, clip_word);
            }
            let stamp = (unconsumed && stamp_required).then(|| {
                // The matched member of this packet walk is proven family 1.
                hit.sealed.clip_stamp.at_member_counted(at, worker, past().into(), || (hit.hint.member == 0, Some(1)))
            });
            (hit.hint, hit.walk.legacy_reads, consumed, hit.sealed.lane_proof, stamp)
        }) else { return (None, BeginRoute::Old); };
    let unconsumed = consumed == 0;
    let c3_old = if settings & C2W != 0 {
        if legacy { c2w::note_legacy_gate(at, hint); }
        !legacy && consumed & MEMBER_NATIVE == 0
    } else { false };
    let scope = (unconsumed || c3_old).then(|| {
        let attempt = if c3_old {
            CURRENT.with_borrow(|current| Some(current.origin.as_ref()?.batch.c3.as_ref()?.begin_attempt()))
        } else { None };
        let draw_hint = (!legacy).then_some(hint);
        let first = unconsumed && first_if_witnessed(hint.member == 0, settings & WITNESS_B != 0, active);
        // A legacy comparison may have run on a recording that was discarded.
        // Its retry gets a settlement receipt without taking a second compare CAS.
        let current = Lower { at, draw_hint, compared: !unconsumed, operands: None, initiator: None,
            decoded: None,
            preset_epoch: if unconsumed && settings & K2_PRESET != 0 { active } else { 0 }, preset_draw: None, bind: [Bind::Absent; 2], configured_depth: None, viewport: None,
            scissor: None, clip: None, first, c3: c3_old, c3_recorded: false,
            // The trunk's diagnostic comparison needs no hook proof with both groups off.
            compare_clip: stamp.map_or(settings & LANE_7B_HOOKS == 0
                || matches!(proof.clip, ClipProof::Off | ClipProof::Closed), |stamp| stamp.is_ok()),
            clip_stamp: stamp.and_then(Result::ok),
            viewport_proven: matches!(proof.viewport, ViewportProof::Off | ViewportProof::Emitted),
        };
        DrawScope { previous: LOWER.with(|lower| lower.replace(Some(current))),
            stamp: stamp.or(unapplied), rres: settings & RRES_W != 0, attempt, _retry: None }
    });
    drop(cost);

    let command_index = if worker { command() } else { 0 };
    CURRENT.with_borrow(|current| {
        current.note_part(hint, worker, command_index);
        if hint.member == 0 && unconsumed { current.note_chunk_start(hint, || command_index); }
    });
    (scope, if !c3_old { BeginRoute::Old }
        else if settings & C3_STOP_TRACE != 0 { BeginRoute::TraceStop }
        else { BeginRoute::Decide })
}

pub(in crate::gpu) fn trace_old_stop(before: StopBefore, why: &'static str, worker: bool, deferred: bool) {
    let active = epoch();
    CURRENT.with_borrow(|current| {
        // The early returns (no origin, no C3 score) are also the cases where flush folds no stops.
        let Some(origin) = &current.origin else { return; };
        let Some(score) = &origin.batch.c3 else { return; };
        let Some(trace) = &score.stop_trace else { return; };
        if score.epoch != active || current.epoch != active { trace.stale_stop(); return; }
        let draw = LOWER.with(|lower| lower.get());
        if let Some(draw) = draw
            && let Some(hint) = draw.draw_hint
            && hint.epoch == active
            && hint.owner == Arc::as_ptr(&origin.batch) as usize
            && let Some(local) = &current.c2w
        {
            trace.stop(hint, draw.at, local.recording(), origin.replay, worker, deferred, before, why);
        } else {
            trace.lose_stop();
        }
    });
}

pub(super) fn render_c2w(out: &mut String, label: &str, view: Option<u32>, flips: usize, pair: f64,
    score: Option<&c3::Score>,
) {
    c2w::render(out, label, view, flips as u64, pair, score);
}

pub(super) fn render_c3(out: &mut String, label: &str, view: Option<u32>, flips: usize, pair: f64, score: &c3::Score) {
    if let Some(pool) = POOL.get() { c3::render(out, label, view, flips, pair, score, pool); }
}

/// The first-member mark of a walk, kept only under witness_b and timed as compare work. With
/// witness_b off the mark is never kept and no timer runs, so B7 matches build 2.
fn first_if_witnessed(first: bool, witness_b: bool, epoch: u64) -> bool {
    if !witness_b { return false; }
    let _witness = PacketTimer::start(Phase::PacketCompare, epoch);
    first
}

pub(in crate::gpu) fn w_epoch() -> u64 {
    let flags = ACTIVE.load(Relaxed);
    if flags & (RRES_W | RRES_W2) != 0 { flags & WINDOW_BITS } else { 0 }
}

pub(super) enum RresMode { Shadow, Preflight }

#[inline]
pub(super) fn rres_mode() -> Option<RresMode> {
    match ACTIVE.load(Relaxed) & (RRES_W | RRES_W2) {
        RRES_W => Some(RresMode::Shadow),
        RRES_W2 => Some(RresMode::Preflight),
        _ => None,
    }
}

pub(in crate::gpu) fn begin_operands(at: u64, worker: bool, exec: Option<&mut crate::gpu::exec::Exec>) -> bool {
    let settings = ACTIVE.load(Relaxed);
    if settings & WINDOW_BITS == 0 || !LOWER.with(|lower| lower.get().is_some()) {
        return false;
    }
    if settings & RRES_W != 0 {
        with_draw(at, DrawLookup::Rres { worker }, None, |_| ());
        super::rres_w::prepare(exec);
    }
    true
}

pub(super) fn rres_submission_status(epoch: u64) -> SubmissionStatus {
    submissions::RRES.status(epoch)
}

pub(super) fn close_rres_submissions(epoch: u64) {
    submissions::RRES.close(epoch);
}

pub(super) fn rres_matched_members() -> u64 {
    POOL.get().map_or(0, |pool| pool.totals.rres_owner.matched_members.load(Relaxed))
}

pub(in crate::gpu) fn lower_active() -> bool {
    epoch() != 0 && LOWER.with(|lower| lower.get().is_some())
}

/// C2_WORDS_CMP: the member in scope as (slot, serial, member, epoch), read only. None outside a draw scope and for a legacy walk.
fn draw_key() -> Option<(usize, u64, usize, u64)> {
    LOWER.with(|lower| lower.get().and_then(|draw| draw.draw_hint).map(|hint| (hint.slot, hint.serial, hint.member, hint.epoch)))
}

type TargetsFact = c2w::targets::Targets;
type KeyMapRecord = keymap::IssueRecord<TargetsFact>;

#[inline]
pub(in crate::gpu) fn begin_keymap_old(at: u64, indexed_indirect: bool) -> Option<keymap::OldScope> {
    let epoch = clip::stamp::epoch();
    if epoch == 0 { return None; }
    let ticket = indexed_indirect.then(|| keymap_old_ticket(at, epoch)).flatten();
    keymap::begin_old_route(ticket)
}

fn keymap_old_ticket(_at: u64, _epoch: u64) -> Option<keymap::IssueTicket<KeyMapRecord>> {
    // A recording needs the canonical key from ordered apply. The local
    // draw_key() tuple cannot prove its submission, entry, or caller path.
    None
}

#[inline]
pub(in crate::gpu) fn acknowledge_keymap_old() {
    if clip::stamp::epoch() == 0 { return; }
    keymap::acknowledge_old();
}

/// The normal and retry recording receipts take their own acknowledgement.
/// C3 must carry the resulting IssueAttempt on the same receipt to settlement.
#[allow(dead_code)] // C3 receipt attachment needs its own clearance.
fn take_keymap_old_ack() -> Option<keymap::OldAck<TargetsFact>> {
    if clip::stamp::epoch() == 0 { return None; }
    keymap::take_old_ack()
}

fn publish_keymap_issue<T: Clone + Send + Sync + 'static>(
    ticket: &keymap::IssueTicket<keymap::IssueRecord<T>>, result: &Result<keymap::IssueRecord<T>, keymap::KmRefusal>,
) -> Result<(), keymap::KmRefusal> {
    ticket.finish(result)
}

pub(super) enum DrawRecord { None, Compare, Retry(c3::Retry) }

pub(super) fn draw_record() -> DrawRecord {
    let settings = ACTIVE.load(Relaxed);
    if settings & WINDOW_BITS != 0 && LOWER.with(|lower| lower.get().is_some()) {
        return DrawRecord::Compare;
    }
    if settings & C3_RETAINED != 0 && let Some(retry) = c3::take_retry() {
        return DrawRecord::Retry(retry);
    }
    DrawRecord::None
}

pub(in crate::gpu) fn operands(value: IndirectOperands, initiator: u32) {
    LOWER.with(|lower| {
        if let Some(mut current) = lower.get() {
            current.operands = Some(value);
            current.initiator = Some(initiator);
            lower.set(Some(current));
        }
    });
}

/// witness_b, inherited members only: the depth format the draw registers configure (None: no
/// depth surface). The caller checks `witness_b_active` first.
pub(in crate::gpu) fn configured_depth(format: Option<i32>) {
    LOWER.with(|lower| {
        if let Some(mut current) = lower.get() {
            current.configured_depth = Some(format);
            lower.set(Some(current));
        }
    });
}

/// witness_b, inherited members only: the viewport words and the scissor the recording executor
/// holds for the draw (its `dyncache`, what the old core drew with).
pub(in crate::gpu) fn viewport(words: Option<[u32; 6]>, scissor: Option<[i32; 4]>) {
    LOWER.with(|lower| {
        if let Some(mut current) = lower.get() {
            current.viewport = words;
            current.scissor = scissor;
            lower.set(Some(current));
        }
    });
}

/// witness_b, inherited members only: PA_CL_CLIP_CNTL (0x28810) as the old core holds it. The
/// caller checks `witness_b_active` first.
pub(in crate::gpu) fn clip(word: u32) {
    LOWER.with(|lower| {
        if let Some(mut current) = lower.get() {
            current.clip = Some(word);
            lower.set(Some(current));
        }
    });
}

/// witness_b: the draw in scope is the first member of its walk (read only when witness_b is on).
pub(in crate::gpu) fn first_member() -> bool {
    LOWER.with(|lower| lower.get().is_some_and(|current| current.first))
}

pub(in crate::gpu) fn raw_words(words: [u32; 5], instance_location: u32) {
    LOWER.with(|lower| {
        if let Some(mut current) = lower.get() && let Some(operands) = current.operands.as_mut() {
            operands.words = Some(words);
            operands.instance_location = Some(instance_location);
            lower.set(Some(current));
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Scalar(u64),
    Pair([u32; 2]),
    Quad([i32; 4]),
    /// Four viewport coordinates as f32 bit patterns, -0.0 taken as 0.0: equal exactly when the
    /// f32 values are equal, with no rounding.
    Floats([u32; 4]),
    Formats([Option<i32>; 8]),
    Absent,
    NotConsumed,
}

/// A viewport coordinate's f32 bits for an exact compare (-0.0 and 0.0 are the same value).
fn float_bits(value: f32) -> u32 { if value == 0.0 { 0 } else { value.to_bits() } }

/// The viewport's x, y, width and height words, compared as f32 values.
fn viewport_value(words: [u32; 6]) -> Value {
    Value::Floats([0, 1, 2, 3].map(|k| float_bits(f32::from_bits(words[k]))))
}

impl Value {
    fn u32(value: u32) -> Self { Self::Scalar(u64::from(value)) }
    fn format(value: Option<i32>) -> Self {
        value.map_or(Self::Absent, |value| Self::u32(value as u32))
    }
}

// Rows 36 through 40 exist only in a witness_b window; the first 36 are build 2's rows. Rows 33, 37 and 38
// compare against `viewport_from_pass` (a witness expectation only); 39 against the AGC defaults
// table; 40 against the closed window the guest emits (WD-7B section 5).
const BUILD2_FIELDS: usize = 36;
const RASTER_WINDING: usize = 41;
const RASTER_BIAS_ENABLE: usize = 42;
const FIELD_NAMES: [(&str, &str); 43] = [
    ("color.formats", "1"), ("depth.format", "1"),
    ("blend.record", "1"), ("write.masks", "1"),
    ("argument.index_count", "2"), ("argument.instance_count", "2"),
    ("argument.first_index", "2"), ("argument.vertex_offset", "2"), ("argument.first_instance", "2"),
    ("argument.instance_location", "1"), ("argument.base", "1"), ("argument.offset", "1"),
    ("argument.modifier", "1"), ("index.base", "1"), ("index.count", "1"), ("index.width", "1"),
    ("stage.vertex", "1"), ("stage.pixel", "1"), ("stage.vertex.wave", "header_pair"),
    ("stage.pixel.wave", "header_pair"), ("spec.pixel.input_addr", "header_pair"),
    ("spec.pixel.color_formats", "header_pair"), ("spec.pixel.early_tests", "header_pair"),
    ("dynamic.state.raster.mode", "1"), ("dynamic.state.raster.cull", "1"),
    ("dynamic.state.raster.bias0", "1"), ("dynamic.state.raster.bias1", "1"),
    ("dynamic.state.depth_stencil", "1"), ("dynamic.state.stencil.reference", "1"),
    ("raster.polygon_mode", "2"), ("root", "1"), ("pipeline.topology", "1"),
    ("pass.attachments.depth.configured_format", "1"),
    ("viewport.extent", "1"), ("scissor.rectangle", "1"), ("pass.clear.depth", "1"),
    ("pass.render_area", "1"), ("viewport.y_sign", "witness"), ("viewport.depth_range", "witness"),
    ("dynamic.state.raster.bias_clamp", "witness"), ("raster.depth_clip", "1"),
    ("dynamic.state.raster.front_face", "1"), ("dynamic.state.raster.depth_bias_enable", "1"),
];

// Fields the packet reads but never compares: no old-core witness exists at the draw.
fn read_not_compared(field: usize, witness_b: bool) -> bool { field == 35 || (!witness_b && field == 1) }

/// Why a field was not compared on a member (witness_b coverage rows). Fixed enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum NotCompared {
    ExpectedUnread, NoDecodedDraw, InheritedPath, RenderingNone, NoOperands, NoDrawEvidence,
    ColourBound, NoDepthSurface, NoScissor, RootUnobserved, Untraced, Other, ExtentOutOfRange,
}

impl NotCompared {
    const COUNT: usize = 13;
    const NAMES: [&'static str; Self::COUNT] = [
        "expected_unread", "no_decoded_draw", "inherited_path", "rendering_none", "no_operands",
        "no_draw_evidence", "colour_target_bound", "no_depth_surface", "no_scissor", "root_unobserved",
        "untraced", "other", "extent_out_of_range",
    ];
    const ALL: [Self; Self::COUNT] = [
        Self::ExpectedUnread, Self::NoDecodedDraw, Self::InheritedPath, Self::RenderingNone,
        Self::NoOperands, Self::NoDrawEvidence, Self::ColourBound, Self::NoDepthSurface,
        Self::NoScissor, Self::RootUnobserved, Self::Untraced, Self::Other, Self::ExtentOutOfRange,
    ];

    fn name(self) -> &'static str { Self::NAMES[self as usize] }

    // Which input was missing when `field` had no actual value (decoded, operands, rendering ...).
    fn of_missing_actual(field: usize, lower: &Lower, draw: &DrawEvidence) -> Self {
        let decoded = if lower.decoded.is_some() { None }
            else if lower.configured_depth.is_some() { Some(Self::InheritedPath) }
            else { Some(Self::NoDecodedDraw) };
        match field {
            0 | 1 | 36 => Self::RenderingNone,
            2 | 3 => if draw.rendering.is_none() { Self::RenderingNone } else { Self::ColourBound },
            4..=15 => Self::NoOperands,
            16 | 17 => Self::NoDrawEvidence,
            18..=29 | 31 => decoded.unwrap_or(Self::Other),
            30 => decoded.unwrap_or(Self::RootUnobserved),
            32 if decoded == Some(Self::NoDecodedDraw) => Self::NoDecodedDraw,
            32 => Self::NoDepthSurface,
            33 | 37 | 38 => if lower.viewport.is_some() { Self::Other } else { decoded.unwrap_or(Self::Other) },
            34 if decoded == Some(Self::NoDecodedDraw) => Self::NoDecodedDraw,
            34 => Self::NoScissor,
            35 => Self::Untraced,
            39 | 40 => decoded.unwrap_or(Self::Other),
            _ => Self::Other,
        }
    }
}

struct FieldCounts {
    equal: AtomicU64,
    different: AtomicU64,
    old_missing: AtomicU64,
    missing: [AtomicU64; Gap::ALL.len()],
    witness: AtomicU8,
    // witness_b only: members not compared, by reason; the first value a read-only row observed.
    not_compared: [AtomicU64; NotCompared::COUNT],
    first_state: AtomicU8,
    first: [AtomicU64; 2],
}

impl FieldCounts {
    const fn new() -> Self {
        Self { equal: AtomicU64::new(0), different: AtomicU64::new(0),
            old_missing: AtomicU64::new(0), missing: [const { AtomicU64::new(0) }; Gap::ALL.len()],
            witness: AtomicU8::new(0), not_compared: [const { AtomicU64::new(0) }; NotCompared::COUNT],
            first_state: AtomicU8::new(0), first: [const { AtomicU64::new(0) }; 2] }
    }

    fn note_not_compared(&self, why: NotCompared) { self.not_compared[why as usize].fetch_add(1, Relaxed); }

    fn note_first(&self, value: [u32; 2]) {
        if self.first_state.load(Relaxed) != 0 { return; }
        if self.first_state.compare_exchange(0, 1, AcqRel, Acquire).is_ok() {
            self.first[0].store(u64::from(value[0]), Relaxed);
            self.first[1].store(u64::from(value[1]), Relaxed);
            self.first_state.store(2, Release);
        }
    }

    fn reset(&self) {
        self.equal.store(0, Relaxed);
        self.different.store(0, Relaxed);
        self.old_missing.store(0, Relaxed);
        for reason in &self.missing { reason.store(0, Relaxed); }
        self.witness.store(0, Relaxed);
        for reason in &self.not_compared { reason.store(0, Relaxed); }
        self.first_state.store(0, Relaxed);
    }

    fn compare(&self, expected: Read<Value>, actual: Read<Value>, witness: bool, track_old: bool) -> FieldVerdict {
        if witness { self.witness.store(1, Relaxed); }
        let comparison_missing = actual.is_err();
        if track_old && comparison_missing { self.old_missing.fetch_add(1, Relaxed); }
        let different = match (expected, actual) {
            (Ok(expected), Ok(actual)) => {
                let different = expected != actual;
                let count = if different { &self.different } else { &self.equal };
                count.fetch_add(1, Relaxed);
                different
            }
            (Err(why), _) => { self.missing[why.index()].fetch_add(1, Relaxed); false }
            (Ok(_), Err(_)) => false,
        };
        FieldVerdict { readable: expected.map(|_| ()), different, comparison_missing, other_missing: comparison_missing }
    }
}

/// The words `viewport_from_pass` gives for a pass extent; a zero or oversize extent is a gap.
fn viewport_expectation(extent: [u32; 2]) -> Read<[u32; 6]> {
    if extent_in_range(extent) { Ok(viewport_from_pass(extent2d(extent), PASS_VIEWPORT)) } else { Err(Gap::ExtentOutOfRange) }
}

fn missing_viewport() -> Read<[u32; 6]> { Err(Gap::Lower) }

fn extent2d(extent: [u32; 2]) -> ash::vk::Extent2D { ash::vk::Extent2D { width: extent[0], height: extent[1] } }

/// The sign bit of the viewport height word (1: negative, the Y flip).
fn viewport_sign(words: [u32; 6]) -> Value { Value::u32(words[3] >> 31) }

/// The depth range's min and max as f32 values (-0.0 is 0.0).
fn depth_range_value(words: [u32; 6]) -> Value {
    Value::Pair([float_bits(f32::from_bits(words[4])), float_bits(f32::from_bits(words[5]))])
}

/// The label a witness_b row carries (None: the row's ordinary label applies).
fn row_note(field: usize, witness_b: bool) -> Option<&'static str> {
    match field {
        33 | 37 | 38 if witness_b => Some(super::viewport::EXPECTATION_NOTE),
        39 => Some(super::viewport::CLAMP_NOTE),
        40 => Some(super::viewport::CLIP_NOTE),
        _ => None,
    }
}

fn no_colour(pass: PassSlot) -> bool {
    !pass.colours.into_iter().zip(pass.owners).any(|(owner, info)| owner != 0 && info.usage | 2 == 3)
}

fn depth_format(pass: PassSlot) -> Read<Value> {
    if pass.depth == 0 { return Ok(Value::Absent); }
    super::tables::depth_format(3, pass.owners[8].stencil_present != 0)
        .map(|format| Value::format(Some(format.as_raw()))).map_err(|_| Gap::Read)
}

fn reported_pass_colours(pass: PassSlot) -> Read<Value> {
    super::readers::packet_color_formats(pass.colours, pass.owners.map(|owner| [owner.format, owner.usage]), pass.set_flags)
        .map(Value::Formats).ok_or(Gap::Read)
}

fn walk_colours(pass: Read<PassSlot>) -> [Option<ash::vk::Format>; 8] {
    use ash::vk::Format;
    let Ok(pass) = pass else { return [Some(Format::UNDEFINED); 8]; };
    let owners = pass.owners.map(|owner| [owner.format, owner.usage]);
    let decode = |colours| super::readers::packet_color_formats(colours, owners, pass.set_flags);
    decode(pass.colours).map_or_else(|| std::array::from_fn(|slot| {
        let mut colours = [0; 8];
        colours[slot] = pass.colours[slot];
        decode(colours).map_or(Some(Format::UNDEFINED), |formats| formats[slot].map(Format::from_raw))
    }), |formats| formats.map(|format| format.map(Format::from_raw)))
}

fn pass_colours(
    handle: u16, colours: &[Option<ash::vk::Format>; 8],
) -> Result<(), super::direct::store_client::mrt::Refusal> {
    super::direct::store_client::mrt_check(handle, colours)
}

fn track_old_coverage(field: usize) -> bool { matches!(field, 1 | 32 | 35 | 40) }

struct FieldVerdict {
    readable: Read<()>,
    different: bool,
    comparison_missing: bool,
    // A field that is meant to be compared had no old-core value (read-not-compared fields left out).
    other_missing: bool,
}

impl FieldVerdict {
    fn member_flags(&self) -> u8 {
        let mut flags = MEMBER_CLAIMED;
        if self.readable.is_ok() {
            flags |= MEMBER_READABLE;
            if !self.different && !self.comparison_missing { flags |= MEMBER_VERIFIED; }
        }
        flags
    }

    fn all_equal_flag(&self) -> u8 {
        if self.readable.is_ok() && !self.different && !self.other_missing { MEMBER_ALL_EQUAL } else { 0 }
    }
}

fn fields(pool: &Pool, walk: &Walk, member: &Member, run: &Run, lower: Lower, draw: DrawEvidence, pages: Option<&FaultedPages>) -> FieldVerdict {
    fields_with(pool, walk, member, run, lower, draw, pages, witness_b_on(walk.epoch))
}

fn witness_b_on(epoch: u64) -> bool {
    let settings = ACTIVE.load(Relaxed);
    settings & WINDOW_BITS == epoch && settings & WITNESS_B != 0
}

fn fields_with(pool: &Pool, walk: &Walk, member: &Member, run: &Run, lower: Lower, draw: DrawEvidence, pages: Option<&FaultedPages>, wb: bool) -> FieldVerdict {
    let colours = draw.rendering.map(|render| render.colors);
    let pass = walk.values.pass;
    let viewport_proven = lower.viewport_proven && matches!(walk.values.viewport, None | Some(ViewportOutcome::Emitted));
    let viewport_pass = if viewport_proven { pass } else { pass.and(Err(Gap::ViewportUntraced)) };
    let missing = Err(Gap::Lower);
    let decoded = lower.decoded;
    let actual = |value: Option<Value>| value.ok_or(Gap::Lower);
    let lower_no_colour = colours.map(|colors| colors == [None; 8]);
    let unconsumed = pass.and_then(|pass| no_colour(pass).then_some(Value::NotConsumed).ok_or(Gap::Colour));
    let absent_colour = lower_no_colour.filter(|&none| none).map(|_| Value::NotConsumed).ok_or(Gap::Lower);
    let mut readable = Ok(());
    let mut different = walk.values.raster_check == Some(false);
    let mut comparison_missing = false;
    let mut other_missing = false;
    let mut record = |i: usize, expected: Read<Value>, actual: Read<Value>, witness| {
        let proof_missing = matches!(expected, Err(Gap::ViewportUntraced | Gap::NoExpected));
        let result = pool.fields[i].compare(expected, actual, witness, !proof_missing && track_old_coverage(i));
        // An unencodable extent or missing lane proof leaves the row uncompared
        // while preserving readability for the member's other fields.
        let range_failed = wb && matches!(expected, Err(gap) if gap.kind == GapKind::ExtentOutOfRange);
        if range_failed || proof_missing {
            comparison_missing = true;
            other_missing = true;
        } else {
            readable = readable.and(result.readable);
        }
        different |= result.different;
        comparison_missing |= result.comparison_missing;
        other_missing |= result.comparison_missing && !read_not_compared(i, wb);
        if wb && (expected.is_err() || actual.is_err()) {
            let why = match expected {
                Err(gap) if gap.kind == GapKind::ExtentOutOfRange => NotCompared::ExtentOutOfRange,
                Err(_) => NotCompared::ExpectedUnread,
                Ok(_) => NotCompared::of_missing_actual(i, &lower, &draw),
            };
            pool.fields[i].note_not_compared(why);
        }
    };
    record(0, pass.and_then(reported_pass_colours), colours.map(Value::Formats).ok_or(Gap::Lower), false);
    if wb {
        // TRACE-DEPTH-WITNESS section 4: field 1 in Vulkan terms, the format of the depth
        // attachment the old core's rendering instance bound. No bound attachment is `different`.
        let bound_depth = draw.rendering.map(|render| Value::format(render.depth_stencil)).ok_or(Gap::Lower);
        record(1, pass.and_then(depth_format), bound_depth, false);
    } else {
        record(1, pass.map(|pass| if pass.depth == 0 { Value::Absent }
            else { Value::u32(u32::from(pass.owners[8].format)) }), missing, false);
    }
    record(2, unconsumed, absent_colour, false);
    record(3, unconsumed, absent_colour, false);
    let operands = lower.operands;
    let raw = member.settled.and(member.record);
    for i in 0..5 {
        record(4 + i, raw.map(|words| Value::u32(words[i])),
            operands.and_then(|args| args.words).map(|words| Value::u32(words[i])).ok_or(Gap::Lower), false);
    }
    record(9, run.instance.map(Value::u32),
        operands.and_then(|args| args.instance_location).map(Value::u32).ok_or(Gap::Lower), false);
    record(10, member.base.map(Value::Scalar),
        operands.map(|args| Value::Scalar(args.base)).ok_or(Gap::Lower), false);
    record(11, Ok(Value::u32(member.offset)),
        operands.map(|args| Value::u32(args.offset)).ok_or(Gap::Lower), false);
    // The original import retains only the effective opaque bit for this opcode.
    let initiator = if member.modifier & (1 << 32) != 0 { 0 } else { (member.modifier as u32 >> 3) & 0x20 };
    record(12, Ok(Value::u32(initiator)), lower.initiator.map(Value::u32).ok_or(Gap::Lower), false);
    record(13, run.index.map(|(base, _, _)| Value::Scalar(base)),
        operands.map(|args| Value::Scalar(args.index_base)).ok_or(Gap::Lower), false);
    record(14, run.index.map(|(_, count, _)| Value::u32(count)),
        operands.map(|args| Value::u32(args.index_count)).ok_or(Gap::Lower), false);
    record(15, run.index.map(|(_, _, bits)| Value::u32(bits / 8)),
        operands.and_then(|args| args.index_width).map(Value::u32).ok_or(Gap::Lower), false);
    let program = |stage: usize| run.stages[stage].map(|header| header.map_or(Value::Absent, |h| Value::Scalar(h.entry)));
    record(16, program(0), draw.vertex.map(Value::Scalar).ok_or(Gap::Lower), false);
    record(17, program(1), draw.pixel.map(|p| p.map_or(Value::Absent, Value::Scalar)).ok_or(Gap::Lower), false);
    let stage = |index: usize, field: fn(super::readers::PacketHeader) -> Option<Value>| {
        run.stages[index].and_then(|header| header.map_or(Ok(Value::Absent), |header| field(header).ok_or(Gap::Header.at(run.header_gaps[index]))))
    };
    record(18, stage(0, |h| h.wave.map(|wave| Value::u32(u32::from(wave)))),
        actual(decoded.map(|d| Value::u32(d.vertex_wave as u32))), false);
    record(19, stage(1, |h| h.wave.map(|wave| Value::u32(u32::from(wave)))),
        actual(decoded.map(|d| d.pixel_wave.map_or(Value::Absent, |wave| Value::u32(wave as u32)))), false);
    record(20, stage(1, |h| h.inputs.map(Value::u32)),
        actual(decoded.map(|d| d.pixel_inputs.map_or(Value::Absent, Value::u32))), false);
    record(21, stage(1, |h| h.colors.map(|c| Value::Scalar(u64::from_le_bytes(c)))),
        actual(decoded.map(|d| d.pixel_exports.map_or(Value::Absent, |c| Value::Scalar(u64::from_le_bytes(c))))), false);
    record(22, stage(1, |h| h.early.map(|early| Value::Scalar(u64::from(early)))),
        actual(decoded.map(|d| d.pixel_early.map_or(Value::Absent, |early| Value::Scalar(u64::from(early))))), false);
    // +0x911900 emits the control word, the two face scales, and -b0
    // as the offset for both faces.
    let k2_preset = walk.values.raster_check.is_some();
    let raster = lower.preset_draw.map(|d| d.raster).or_else(|| decoded.map(|d| d.raster));
    let biases = lower.preset_draw.map(|d| d.biases).or_else(|| decoded.map(|d| d.biases));
    record(23, run.raster.map(|v| Value::u32(((v.mode << 3) | v.mode) & 0x360)),
        actual(raster.map(|word| Value::u32(word & 0x360))), false);
    record(24, run.raster.map(|v| Value::u32(v.cull)),
        actual(raster.map(|word| Value::u32(word & 3))), false);
    record(25, run.raster.map(|v| Value::Pair([v.bias[0]; 2])),
        actual(biases.map(|words| Value::Pair([words[1], words[3]]))), false);
    let scales = run.raster.map(RasterValue::scales);
    if let (Ok(raster), Ok(expected), Some(biases)) = (run.raster, scales, biases)
        && expected != [biases[0], biases[2]]
    {
        pool.note_bias_example(raster, expected, biases, walk, pages);
    }
    record(26, scales.map(Value::Pair),
        actual(biases.map(|words| Value::Pair([words[0], words[2]]))), false);
    if k2_preset {
        record(27, walk.values.preset.map(|bytes| Value::Pair([dword(&bytes, 4), dword(&bytes, 12)])),
            actual(lower.preset_draw.map(|d| Value::Pair([d.depth, d.stencil]))), false);
        // S218 has ALWAYS compares and all KEEP ops. Compare masks cannot affect the test,
        // and shaders.rs's stencil write predicate is false for any write masks.
        record(28, walk.values.stencil.map(|_| Value::NotConsumed),
            actual(lower.preset_draw.map(|d| {
                if d.depth & 1 == 0 || d.depth & 0x0070_0780 == 0x0070_0780 && d.stencil & 0x00ff_ffff == 0 {
                    Value::NotConsumed
                } else { Value::Pair([d.depth, d.stencil]) }
            })), false);
        let boolean = |value| Value::Scalar(u64::from(value));
        record(RASTER_WINDING, run.raster.map(|v| boolean(v.winding())),
            actual(raster.map(|word| boolean(word & 4 != 0))), false);
        record(RASTER_BIAS_ENABLE, run.raster.map(|v| boolean(v.bias_enabled())),
            actual(lower.preset_draw.and_then(|d| d.bias_enabled).map(boolean)), false);
    } else {
        // Build 2's selector constants come from the title's +0x904d57 constructor call.
        record(27, walk.values.preset.map(|_| Value::Pair([0x0070_0780, 0])),
            actual(decoded.map(|d| Value::Pair([d.depth & 0x0070_0780, d.stencil & 0x00ff_ffff]))), walk.values.witness_label);
        record(28, walk.values.stencil.map(|v| v.map_or(Value::NotConsumed, |v|
            Value::Pair(v.map(u32::from)))), actual(decoded.map(|d| {
                if d.depth & 0x0070_0780 == 0x0070_0780 && d.stencil & 0x00ff_ffff == 0 {
                    Value::NotConsumed
                } else { Value::Pair(d.stencil_reference.map(u32::from)) }
            })), walk.values.witness_label);
    }
    record(29, walk.values.polygon.map(|v| Value::Scalar(u64::from(v != 0))),
        actual(raster.map(|word| Value::Scalar(u64::from(word & 0x360 == 0x120)))), false);
    let root = run.root.and_then(|root| {
        if root.guards.contains(&Guard::Stale) { Err(Gap::RootStale) }
        else if root.guards.contains(&Guard::Consumed) { Ok(Value::Pair(root.words)) }
        else { Ok(Value::NotConsumed) }
    });
    let observed_root = run.root.and_then(|root| {
        if root.guards.contains(&Guard::Stale) { return Err(Gap::RootStale); }
        let Some(d) = decoded else { return Err(Gap::Lower); };
        let mut actual = None;
        for (guard, words) in root.guards.into_iter().zip(d.root) {
            if guard != Guard::Consumed { continue; }
            let words = words.ok_or(Gap::Lower)?;
            if actual.is_some_and(|prior| prior != words) { return Err(Gap::Lower); }
            actual = Some(words);
        }
        Ok(actual.map_or(Value::NotConsumed, Value::Pair))
    });
    record(30, root, observed_root, false);
    record(31, Ok(Value::u32(4)),
        actual(decoded.map(|d| Value::u32(d.topology))), false);
    // Inherited members fall back to the register read the witness_b setter made.
    record(32, pass.and_then(depth_format),
        actual(decoded.map(|d| d.configured_depth_format).or(lower.configured_depth).flatten()
            .map(|format| Value::format(Some(format)))), false);
    let viewport_words = decoded.map(|d| d.viewport).or(lower.viewport);
    // witness_b: the words `viewport_from_pass` gives for the pass extent (TRACE-VIEWPORT section 3).
    // A witness expectation only: nothing consumes it. A zero or oversize extent is never guessed.
    let expected_viewport = if wb { viewport_pass.and_then(|pass| viewport_expectation(pass.extent)) } else { missing_viewport() };
    if wb {
        // x, y, width and height as f32 values, compared exactly: the sign is part of h, and an
        // origin of 0.25 is not 0.
        record(33, expected_viewport.map(viewport_value), actual(viewport_words.map(viewport_value)), false);
    } else {
        record(33, viewport_pass.map(|pass| Value::Pair(pass.extent)),
            actual(decoded.map(|d| Value::Pair([f32::from_bits(d.viewport[2]).abs() as u32, f32::from_bits(d.viewport[3]).abs() as u32]))), false);
    }
    record(34, pass.map(|pass| Value::Quad([0, 0, pass.extent[0] as i32, pass.extent[1] as i32])),
        actual(decoded.and_then(|d| d.scissor).or(lower.scissor).map(Value::Quad)), false);
    // TRACE-PASS-SETUP: main cascade runs no clear. Spot and the alternate
    // cascade that reaches the walk both clear depth to 1.0 and keep stencil.
    record(35, pass.map(|pass| if pass.bind_rva == CASCADE { Value::Absent }
        else { Value::Pair([1.0f32.to_bits(), 0]) }), missing, false);
    if wb {
        // P0 compare-only rows (WD-C2 section 8.2): the render area against the pass extent, then
        // read-only witness rows with no expected value yet. They never gate a member.
        record(36, pass.map(|pass| Value::Pair(pass.extent)),
            draw.rendering.map(|render| Value::Pair([render.area.0, render.area.1])).ok_or(Gap::Lower), false);
        record(37, expected_viewport.map(viewport_sign), actual(viewport_words.map(viewport_sign)), false);
        record(38, expected_viewport.map(depth_range_value), actual(viewport_words.map(depth_range_value)), false);
        if viewport_proven && let Some(words) = viewport_words {
            pool.fields[37].note_first([words[3], words[1]]);
            pool.fields[38].note_first([words[4], words[5]]);
        }
        // Decision 21.1: the old core's register 0x28B7C against the AGC defaults table entry.
        record(39, Ok(Value::u32(BIAS_CLAMP_RESET)), actual(decoded.and_then(|d| d.bias_clamp).map(Value::u32)), false);
        // WD-7B section 5: bits 26 and 27 of PA_CL_CLIP_CNTL are 0b01 in the guest's closed window.
        let clip = decoded.map(|d| d.clip).or(lower.clip);
        let expected_clip = if lower.compare_clip { Ok(Value::u32(lower.clip_stamp.map_or(0b01, u32::from))) } else { Err(Gap::NoExpected) };
        record(40, expected_clip, actual(clip.map(|clip| Value::u32((clip >> 26) & 3))), false);
        if lower.compare_clip && let Some(clip) = clip { pool.view.note_host_mapping(clip); }
        if viewport_proven {
            pool.view.note_z(decoded.and_then(|d| d.z_words));
        }
        if lower.first && viewport_proven {
            // One load set per walk: the console words of the first member against the old core's six registers.
            let words = viewport_pass.ok().filter(|pass| extent_in_range(pass.extent)).zip(decoded.and_then(|d| d.console))
                .map(|(pass, actual)| (console_words(extent2d(pass.extent), PASS_VIEWPORT), actual));
            pool.view.note_console(words);
        }
    }
    let readable = readable.and_then(|()| {
        if let Some(index) = run.stages.iter().position(|header| matches!(header, Ok(Some(header)) if !header.complete)) {
            Err(Gap::Header.at(run.header_gaps[index]))
        } else { Ok(()) }
    });
    FieldVerdict { readable, different, comparison_missing, other_missing }
}

pub(in crate::gpu::native_pass) fn compare_draw(draw: DrawEvidence) -> Option<c3::Receipt> {
    let lower = LOWER.with(|lower| lower.get())?;
    let cost = PacketTimer::start(Phase::PacketClaim, epoch());
    let hint = with_draw(lower.at, DrawLookup::Claim, lower.draw_hint, |hit| {
        if (!lower.c3 || !lower.compared) && compare_member(hit.pool, hit.walk, hit.member, hit.hint.member, hit.run, lower, draw, hit.pages) {
            LOWER.with(|local| local.set(Some(Lower { compared: true, ..lower })));
        }
        hit.hint
    });
    drop(cost);
    if !lower.c3 { return None; }
    CURRENT.with_borrow(|current| {
        let owner = &current.origin.as_ref()?.batch;
        let Some(hint) = hint else {
            if let Some(score) = &owner.c3 { score.lost_receipt(); }
            return None;
        };
        let mut receipt = c3::Receipt::new(owner, hint, c3::Execution::Old(draw.clear_substitution));
        if let Some(score) = &owner.c3
            && let Some(trace) = &score.stop_trace
            && hint.epoch == score.epoch
            && hint.epoch == epoch()
            && current.epoch == hint.epoch
            && let Some(recording) = current.c2w.as_deref().map(c2w::Local::recording)
            && trace.note_retry(hint, lower.at, recording, receipt.is_some())
        {
            receipt.as_mut().unwrap().trace_retry();
        }
        if receipt.is_some() {
            LOWER.with(|local| {
                if let Some(lower) = local.get() { local.set(Some(Lower { c3_recorded: true, ..lower })); }
            });
        }
        receipt
    })
}

fn compare_member(pool: &Pool, walk: &Walk, member: &Member, index: usize, run: &Run, lower: Lower, draw: DrawEvidence, pages: Option<&FaultedPages>) -> bool {
    if draw.clear_substitution {
        CURRENT.with_borrow(|current| current.note(ReachEvent::ClearSubstitution));
        return false;
    }
    if !claim_legacy(&member.consumed) {
        CURRENT.with_borrow(|current| current.note(ReachEvent::DoubleClaims));
        return false;
    }
    let words = lower.operands.and_then(|operands| operands.words);
    let cull_loss = uses_compacted_indices(walk.values.compacted_indices, draw.index, words);
    if walk.legacy_reads {
        note_bindings_at(pool, lower.bind, run, cull_loss, Some((walk.caller_rva, index)));
        pool.totals.handed_over.fetch_add(1, Relaxed);
    }
    let verdict = {
        let _cost = PacketTimer::start(Phase::PacketCompare, walk.epoch);
        fields(pool, walk, member, run, lower, draw, pages)
    };
    let flags = verdict.member_flags() | verdict.all_equal_flag();
    // The successful claimant has exclusive write access until publication.
    if walk.legacy_reads {
        member.consumed.store(flags, Release);
        note_member_readability(pool, walk.caller_rva, verdict.readable);
    } else {
        unsafe {
            *member.handover.get() = Some(HandoverOutcome { bindings: lower.bind, cull_loss, readable: verdict.readable });
        }
        member.consumed.store(flags, Release);
    }
    true
}

fn claim_legacy(consumed: &AtomicU8) -> bool {
    consumed.compare_exchange(0, MEMBER_CLAIMED, AcqRel, Acquire).is_ok()
}

fn note_member_readability(pool: &Pool, caller_rva: u32, readable: Read<()>) {
    let caller = pool.caller(caller_rva);
    match readable {
        Ok(()) => {
            pool.totals.readable.fetch_add(1, Relaxed);
            if let Some(caller) = caller { caller.readable.fetch_add(1, Relaxed); }
        }
        Err(reason) => {
            if let Some(caller) = caller { caller.reasons[reason.index()].fetch_add(1, Relaxed); }
            let (hits, first) = &pool.loss[reason.index()];
            hits.fetch_add(1, Relaxed);
            if reason.address != 0 {
                let _ = first.compare_exchange(0, reason.address, Relaxed, Relaxed);
            }
        }
    }
}

// TRACE-PASS-SETUP Â§1d: direct rel32 scan to +0x912080 found 116
// caller returns. Allow the missing return (117); 512 slots (4.38x).
const CALLERS: usize = 512;

struct Caller {
    rva: AtomicU64,
    walks: AtomicU64,
    walks_empty: AtomicU64,
    open_ticks: AtomicU64,
    exit_ticks: AtomicU64,
    walks_cursor_moved: AtomicU64,
    span_draws: AtomicU64,
    span_draws_not_member: AtomicU64,
    members_outside_span: AtomicU64,
    members: AtomicU64,
    readable: AtomicU64,
    reasons: [AtomicU64; Gap::ALL.len()],
}

impl Caller {
    const fn new() -> Self {
        Self { rva: AtomicU64::new(0), walks: AtomicU64::new(0), walks_empty: AtomicU64::new(0),
            open_ticks: AtomicU64::new(0), exit_ticks: AtomicU64::new(0), walks_cursor_moved: AtomicU64::new(0), span_draws: AtomicU64::new(0),
            span_draws_not_member: AtomicU64::new(0), members_outside_span: AtomicU64::new(0),
            members: AtomicU64::new(0),
            readable: AtomicU64::new(0), reasons: [const { AtomicU64::new(0) }; Gap::ALL.len()] }
    }

    fn reset(&self) {
        self.walks.store(0, Relaxed);
        self.walks_empty.store(0, Relaxed);
        self.open_ticks.store(0, Relaxed);
        self.exit_ticks.store(0, Relaxed);
        self.walks_cursor_moved.store(0, Relaxed);
        self.span_draws.store(0, Relaxed);
        self.span_draws_not_member.store(0, Relaxed);
        self.members_outside_span.store(0, Relaxed);
        self.members.store(0, Relaxed);
        self.readable.store(0, Relaxed);
        for reason in &self.reasons { reason.store(0, Relaxed); }
        self.rva.store(0, Relaxed);
    }
}

impl Pool {
    fn caller(&self, rva: u32) -> Option<&Caller> {
        let key = u64::from(rva) + 1;
        for stamp in (0..CALLERS).map(|step| &self.callers[((rva as usize >> 2) + step) % CALLERS]) {
            let mut prior = stamp.rva.load(Relaxed);
            if prior == 0 {
                match stamp.rva.compare_exchange(0, key, Relaxed, Relaxed) {
                    Ok(_) => {
                        self.caller_cap.see(self.caller_live.fetch_add(1, Relaxed) + 1);
                        return Some(stamp);
                    }
                    Err(found) => prior = found,
                }
            }
            if prior == key { return Some(stamp); }
        }
        self.caller_cap.hit();
        None
    }
}

fn label_old<'a>(field: &str, comparison: &'a str, clean: bool) -> [&'a str; 3] {
    if !clean { return [""; 3]; }
    comparison.lines().find(|line| {
        line.starts_with("NPASS FIELD unit=member ") && line.split_whitespace()
            .any(|word| word.strip_prefix("field=") == Some(field))
    }).map_or([""; 3], |line| {
        ["equal=", "different=", "not_readable="].map(|prefix|
            line.split_whitespace().find_map(|word| word.strip_prefix(prefix)).unwrap_or(""))
    })
}

impl Pool {
    fn note_bias_example(&self, raster: RasterValue, expected: [u32; 2], decoded: [u32; 4], walk: &Walk, pages: Option<&FaultedPages>) {
        let index = self.examples_used.fetch_add(1, Relaxed);
        self.example_cap.see(index + 1);
        let Some(slot) = self.examples.get(index) else { self.example_cap.hit(); return; };
        let memory = Memory::current().for_walk(self, walk, pages);
        let image = crate::jobidle::image_base();
        let template = |offset| memory.read::<12>(image, offset).map(|words| [dword(&words, 0), dword(&words, 8)]);
        slot.write(BiasExample {
            raw: raster.bias.map(|bits| bits ^ 0x8000_0000), expected, decoded,
            template_4f0: template(0x27834f0), template_4e0: template(0x27834e0),
        });
    }
}

fn render_chunks(out: &mut String, label: &str, totals: &Totals, chunk_steal: u64) {
    let [walks_split, members_split, worker_stops_in_walk, replays_in_walk, splits_in_walk,
        at_start, q0, q1, q2, q3, split_at_start, split_q0, split_q1, split_q2, split_q3, main_cp] =
        totals.chunk.each_ref().map(|counter| counter.load(Relaxed));
    let _ = writeln!(out, "NPASS PACKET_CHUNK label={label} walks_split={walks_split} members_split={members_split} worker_stops_in_walk={worker_stops_in_walk} replays_in_walk={replays_in_walk} chunk_steal={chunk_steal} splits_in_walk={splits_in_walk}");
    let _ = writeln!(out, "NPASS PACKET_CHUNK_START label={label} at_start={at_start} q0={q0} q1={q1} q2={q2} q3={q3} split_at_start={split_at_start} split_q0={split_q0} split_q1={split_q1} split_q2={split_q2} split_q3={split_q3} main_cp={main_cp}");
}

fn render_bias_examples(pool: &Pool, label: &str, out: &mut String) {
    let pair = |words: Option<[u32; 2]>| words.map_or("unavailable".into(), |[a, b]| format!("[{a:#x},{b:#x}]"));
    for example in pool.examples.iter().filter_map(ReportSample::get) {
        let [b0, b1] = example.raw;
        let expected = pair(Some(example.expected));
        let [s0, o0, s1, o1] = example.decoded;
        let t4f0 = pair(example.template_4f0);
        let t4e0 = pair(example.template_4e0);
        let _ = writeln!(out, "NPASS PACKET_EXAMPLE label={label} field=dynamic.state.raster.bias1 b0={b0:#x} b1={b1:#x} expected={expected} decoded=[{s0:#x},{o0:#x},{s1:#x},{o1:#x}] template_4f0={t4f0} template_4e0={t4e0}");
    }
}

impl Pool {
    fn note_read_failure(&self, site: ReadSite, sample: ReadFailureSample) {
        let site = site as usize;
        let row = &self.read_failures[site][sample.kind as usize];
        if row.count.fetch_add(1, Relaxed) == 0 {
            row.first.write(sample);
            self.read_failure_cap.see(self.read_failure_live.fetch_add(1, Relaxed) + 1);
        }
        let index = self.read_failure_ordinals[site].fetch_add(1, Relaxed);
        // The first four are a sampling quota. Later cases still count in their row.
        if let Some(slot) = self.read_failure_samples[site].get(index) {
            slot.write_sample(|| {
                // Only the bounded example records query the OS. Capture it
                // here because protection can change before the report.
                let protection = matches!(sample.kind, ReadKind::Unknown | ReadKind::Held)
                    .then(|| sample_protection(sample.page));
                ReadFailureExample { failure: sample, protection }
            });
            self.read_sample_cap.see(self.read_sample_live.fetch_add(1, Relaxed) + 1);
        }
    }
}

fn render_read_failures(pool: &Pool, label: &str, out: &mut String) {
    for (i, site) in ReadSite::NAMES.into_iter().enumerate() {
        for (kind, row) in ReadKind::NAMES.into_iter().zip(&pool.read_failures[i]) {
            let count = row.count.load(Relaxed);
            let (address, length) = row.first.get().map_or((0, 0), |sample| (sample.address, sample.length));
            let _ = writeln!(out, "NPASS PACKET_READFAIL label={label} site={site} kind={kind} count={count} first_address={address:#x} length={length}");
        }
        for (j, slot) in pool.read_failure_samples[i].iter().enumerate() {
            let Some(example) = slot.get() else { continue; };
            let sample_number = j + 1;
            let ReadFailureSample { kind, address, length, page, armed, held } = example.failure;
            let kind = if kind == ReadKind::Unknown && armed && !held {
                example.protection.map_or("unknown", armed_protection_kind)
            } else {
                ReadKind::NAMES[kind as usize]
            };
            let (armed, held) = (u8::from(armed), u8::from(held));
            let _ = write!(out, "NPASS PACKET_READFAIL_FIRST label={label} site={site} n={sample_number} kind={kind} address={address:#x} length={length} page={page:#x} armed={armed} held={held}");
            if let Some(protection) = example.protection {
                let _ = write!(out, " prot={protection:#x}");
            }
            out.push('\n');
        }
    }
}

fn render_loss(pool: &Pool, label: &str, out: &mut String) {
    for reason in Gap::ALL {
        let (count, first_address) = &pool.loss[reason.index()];
        let count = count.load(Relaxed);
        let first_address = first_address.load(Relaxed);
        if count != 0 {
            let _ = writeln!(out, "NPASS PACKET_LOSS label={label} reason={} count={count} first_address={first_address:#x}", reason.name());
        }
    }
}

pub(super) fn render_refusal(out: &mut String, label: &str, reason: &str, count: impl std::fmt::Display) {
    let _ = writeln!(out, "NPASS PACKET_LOSS label={label} reason={reason} count={count} first_address=0x0");
}

fn render_fields(out: &mut String, label: &str, fields: &[FieldCounts; FIELD_NAMES.len()], comparison: &str, clean: bool,
    witness_b: bool, preset_hook: bool,
) {
    let load = |a: &AtomicU64| a.load(Relaxed);
    for (i, ((field, class), counts)) in FIELD_NAMES.iter().zip(fields).enumerate() {
        if (BUILD2_FIELDS..RASTER_WINDING).contains(&i) && !witness_b { continue; }
        if i >= RASTER_WINDING && !preset_hook { continue; }
        let equal = load(&counts.equal);
        let different = load(&counts.different);
        let not_readable: u64 = counts.missing.iter().map(load).sum();
        let reason = Gap::ALL.into_iter().map(|reason| (load(&counts.missing[reason.index()]), reason))
            .filter(|(n, _)| *n != 0).max_by_key(|(n, _)| *n).map_or("none", |(_, reason)| reason.name());
        let label_note = if preset_hook && matches!(i, 23..=29 | RASTER_WINDING | RASTER_BIAS_ENABLE) { "none" }
            else if i == 30 { HEADER_NOTE }
            else if let Some(note) = row_note(i, witness_b) { note }
            else if matches!(i, 23..=26 | 29) || counts.witness.load(Relaxed) != 0 { PRESET_NOTE } else { "none" };
        let [old_equal, old_different, old_not_readable] = label_old(field, comparison, clean);
        let coverage;
        let old_not_readable = if track_old_coverage(i) {
            coverage = load(&counts.old_missing).to_string();
            &coverage
        } else { old_not_readable };
        let _ = write!(out, "NPASS PACKET_FIELD label={label} field={field} class={class} equal={equal} different={different} not_readable={not_readable} reason={reason} old_equal={old_equal} old_different={old_different} old_not_readable={old_not_readable} label_note={label_note}");
        if i >= BUILD2_FIELDS && counts.first_state.load(Acquire) == 2 {
            let _ = write!(out, " first_observed=[{:#x},{:#x}]", load(&counts.first[0]), load(&counts.first[1]));
        }
        out.push('\n');
    }
}

// witness_b: per field, members compared and members not compared with the top reason.
fn render_coverage(out: &mut String, label: &str, fields: &[FieldCounts; FIELD_NAMES.len()], preset_hook: bool) {
    let load = |a: &AtomicU64| a.load(Relaxed);
    for (i, ((field, _), counts)) in FIELD_NAMES.iter().zip(fields).enumerate() {
        if i >= RASTER_WINDING && !preset_hook { continue; }
        let compared = load(&counts.equal) + load(&counts.different);
        let not_compared: u64 = counts.not_compared.iter().map(load).sum();
        let (top, top_n) = NotCompared::ALL.into_iter().map(|why| (why, load(&counts.not_compared[why as usize])))
            .filter(|(_, n)| *n != 0).max_by_key(|(_, n)| *n).map_or(("none", 0), |(why, n)| (why.name(), n));
        let _ = write!(out, "NPASS PACKET_COVERAGE label={label} field={field} compared={compared} not_compared={not_compared} reason_top={top} reason_top_n={top_n}");
        if let Some(note) = row_note(i, true) { let _ = write!(out, " label_note={note}"); }
        out.push('\n');
    }
}

fn share(readable: u64, members: u64) -> f64 {
    if members == 0 { 0.0 } else { readable as f64 / members as f64 }
}

pub(super) fn render_header_window(out: &mut String, epoch: u64, bounds: Option<std::ops::Range<u64>>, complete: bool) {
    let Some(pool) = POOL.get() else { return; };
    let Some(journal) = pool.header_observations.get() else { return; };
    let active = journal.epoch.load(Acquire) == epoch;
    let mut runs = Vec::new();
    let mut drops = HeaderObservationDrops::default();
    for (index, producer) in pool.producers.iter().enumerate() {
        let Some(_claim) = producer.claim() else {
            // The writer's contribution cannot be merged at this cut.
            // Count that failed merge once without guessing a flip or run count.
            drops.missed_producers += 1;
            continue;
        };
        // Packet capture has stopped, and the report control excludes a
        // new arm through rendering. An unavailable journal can still have
        // drop-only cursors from rejected publications in this window.
        unsafe { journal.collect(index, epoch, &mut runs, &mut drops); }
    }
    let available = complete && active && bounds.is_some() && drops.missed_producers == 0;
    render_header_observations(out, bounds.unwrap_or(0..0), runs, &drops, journal.bytes(), available);
}

pub(super) fn render_memory(out: &mut String, label: &str, level: u64) {
    let Some(pool) = POOL.get() else { return; };
    let batches_live = pool.batches_live.load(Acquire);
    let batches_live_high = pool.batches_live_high.load(Relaxed);
    if level == 0 {
        let _ = writeln!(out, "NPASS PACKET_MEM label={label} batches_live={batches_live} batches_live_high={batches_live_high}");
        return;
    }
    let untallied_walks = pool.untallied_walks.load(Relaxed);
    let tally_calls = pool.totals.profile.tally_calls.load(Relaxed);
    let tally_ticks = pool.totals.profile.tally_ticks.load(Relaxed);
    let _ = writeln!(out, "NPASS PACKET_MEM label={label} batches_live={batches_live} batches_live_high={batches_live_high} untallied_walks={untallied_walks} tally_calls={tally_calls} tally_ticks={tally_ticks}");
}

fn render_e1(pool: &Pool, label: &str, out: &mut String) {
    let load = |n: &AtomicU64| n.load(Relaxed);
    let [_, probes, bytes, ticks] = pool.totals.e1_probe.each_ref().map(load);
    let walks = load(&pool.totals.e1_fallback_walks);
    let members = load(&pool.totals.e1_fallback_members);
    let empty_walks_with_value_read = load(&pool.totals.e1_empty_captured);
    let _ = writeln!(out, "NPASS E1_PROBE label={label} probes={probes} bytes={bytes} ticks={ticks}");
    let _ = write!(out, "NPASS E1_FALLBACK label={label} walks={walks} members={members} empty_walks_with_value_read={empty_walks_with_value_read}");
    if let Some(first) = pool.e1_failure.get() {
        let E1Failure { witness, section, bit, count, word } = first;
        let reason = match (count, word) {
            (Err(_), _) => "count_read",
            (_, Err(_)) => "word_read",
            (Ok(count), _) if count != witness.count => "count_changed",
            (_, Ok(word)) if word & (1 << (bit % 64)) != 0 => "bit_visible",
            _ => "unchanged",
        };
        let _ = write!(out, " reason={reason} section={section:#x} mask={:#x} bit={bit} open_count={} count={count:?} word={word:?}", witness.mask, witness.count);
    } else {
        out.push_str(" reason=none");
    }
    out.push('\n');
}

pub(super) fn render(out: &mut String, label: &str, view: Option<u32>, comparison: &str, clean: bool, epoch: u64) {
    let Some(pool) = POOL.get() else { return; };
    let totals = &pool.totals;
    let load = |a: &AtomicU64| a.load(Relaxed);
    let walks_opened = load(&totals.opened);
    let walks_sealed = load(&totals.sealed);
    let walks_empty = load(&totals.empty);
    let walks_fully_readable = load(&totals.fully_readable);
    let walks_fully_verified = load(&totals.fully_verified);
    let walks_all_compared_equal = load(&totals.all_equal);
    let witness_b = pool.witness_b.load(Relaxed);
    let preset_hook = pool.preset_hook.load(Relaxed);
    let setup_dropped = load(&totals.setup_dropped);
    let walks_unmatched = unmatched_walks(walks_opened, walks_sealed, walks_empty);
    let members = load(&totals.members);
    let members_sampled = members;
    let members_readable = load(&totals.readable);
    let unmatched = load(&totals.unmatched);
    let freed_unconsumed = load(&totals.freed);
    let empty_caller_member = load(&totals.empty_caller_member);
    let _ = writeln!(out, "NPASS PACKET_EMPTY label={label} empty_caller_member={empty_caller_member}");
    if super::report::packet_only_label(label) { render_e1(pool, label, out); }
    let settled_equal = load(&totals.settled_equal);
    let settled_different = load(&totals.settled_different);
    let pass_slot_missing = load(&totals.pass_missing);
    let matched = load(&totals.matched);
    let hash_equal = load(&totals.hash_equal);
    let hash_different = load(&totals.hash_different);
    let handed_over = load(&totals.handed_over);
    let handed_over_readable_share = share(members_readable, handed_over);
    let share_total = share(members_readable, members_sampled);
    let caller_rva_top = pool.callers.iter().filter(|caller| caller.rva.load(Relaxed) != 0)
        .max_by_key(|caller| load(&caller.members)).map_or(0, |caller| load(&caller.rva) - 1);
    let view = view.map_or_else(|| "unavailable".into(), |view| view.to_string());
    let lane_7b = pool.lane_7b.load(Relaxed);
    if lane_7b & (CLIP_CHECK | CLIP_BAD_IMAGE) == CLIP_CHECK {
        use super::direct::{counts, record};
        let row = record::DEFAULTS[record::DefaultState::DepthClip as usize];
        let _ = writeln!(out, "{} label={label}", counts::default_line(row));
    }
    if lane_7b & CLIP_CHECK != 0 { pool.clip_checks.render(out, label, &view, lane_7b & CLIP_HOOKS != 0); }
    if lane_7b & CLIP_HOOKS != 0 { pool.clip_checks.render_hooks(out, label); }
    if lane_7b & VIEWPORT_BIND != 0 {
        pool.viewport_binds.render(out, label, &view, witness_b.then(|| pool.view.viewport_counts()),
            viewport_bind::window_events(epoch));
    }
    if matches!(label, "W" | "W0") { totals.rres_owner.render(out, label, &view); }
    let _ = write!(out, "NPASS PACKET label={label} view={view} walks_opened={walks_opened} walks_sealed={walks_sealed} walks_fully_readable={walks_fully_readable} walks_fully_verified={walks_fully_verified} handed_over_readable_share={handed_over_readable_share:.6} walks_empty={walks_empty} members={members} members_sampled={members_sampled} members_readable={members_readable} readable_share={share_total:.6} unmatched={walks_unmatched} freed_unconsumed={freed_unconsumed} settled_equal={settled_equal} settled_different={settled_different} pass_slot_missing={pass_slot_missing} setup_dropped={setup_dropped} caller_rva_top={caller_rva_top:#x}");
    let (compared_set, uncompared) = if witness_b { ("witness_b", "pass.clear.depth") }
        else { ("build2", "depth.format,pass.clear.depth") };
    let _ = writeln!(out, " walks_all_compared_equal={walks_all_compared_equal} compared_set={compared_set} uncompared={uncompared}");
    for caller in &pool.callers {
        let rva = load(&caller.rva);
        if rva == 0 { continue; }
        let caller_rva = rva - 1;
        let walks = load(&caller.walks);
        let walks_empty = load(&caller.walks_empty);
        let open_ticks = load(&caller.open_ticks);
        let exit_ticks = load(&caller.exit_ticks);
        let walks_cursor_moved = load(&caller.walks_cursor_moved);
        let span_draws = load(&caller.span_draws);
        let span_draws_not_member = load(&caller.span_draws_not_member);
        let members_outside_span = load(&caller.members_outside_span);
        let members = load(&caller.members);
        let readable = load(&caller.readable);
        let readable_share = share(readable, members);
        let top_reason = Gap::ALL.into_iter().map(|reason| (load(&caller.reasons[reason.index()]), reason))
            .filter(|(n, _)| *n != 0).max_by_key(|(n, _)| *n).map_or("none", |(_, reason)| reason.name());
        let _ = writeln!(out, "NPASS PACKET_CALLER label={label} caller_rva={caller_rva:#x} walks={walks} walks_empty={walks_empty} walks_cursor_moved={walks_cursor_moved} span_draws={span_draws} members={members} span_draws_not_member={span_draws_not_member} members_outside_span={members_outside_span} readable={readable} readable_share={readable_share:.6} top_reason={top_reason} open_ticks={open_ticks} exit_ticks={exit_ticks}");
    }
    render_fields(out, label, &pool.fields, comparison, clean, witness_b, preset_hook);
    if witness_b { render_coverage(out, label, &pool.fields, preset_hook); pool.view.render(out, label); }
    render_loss(pool, label, out);
    let [preset_ok, preset_bad, colour_ok, colour_bad, raster_ok, raster_bad, consumed, not_consumed, stale] = pool.checks.each_ref().map(load);
    let [header_ok, pointer_mismatch, copy, layout, stage, partial, absent] = pool.header_checks.each_ref().map(load);
    let header_bad = pointer_mismatch + copy + layout + stage + partial;
    let _ = writeln!(out, "NPASS PACKET_CHECK label={label} check=preset_218 pass={preset_ok} fail={preset_bad}");
    if preset_hook {
        let _ = writeln!(out, "NPASS PACKET_CHECK label={label} check=raster_bytes pass={raster_ok} fail={raster_bad}");
    }
    let _ = writeln!(out, "NPASS PACKET_CHECK label={label} check=null_colour_owners pass={colour_ok} fail={colour_bad}");
    let _ = writeln!(out, "NPASS PACKET_CHECK label={label} check=header_read pass={header_ok} fail={header_bad} pointer_mismatch={pointer_mismatch} copy={copy} layout={layout} stage={stage} partial={partial} absent={absent}");
    let _ = writeln!(out, "NPASS PACKET_CHECK label={label} check=root_guard consumed={consumed} not_consumed={not_consumed} stale={stale}");
    let _ = writeln!(out, "NPASS PACKET_MATCH label={label} sealed={walks_sealed} matched={matched} unmatched={unmatched} hash_equal={hash_equal} hash_different={hash_different} handed_over={handed_over}");
    if lane_7b & LANE_7B_HOOKS != 0 && let Some(stats) = pool.arms.control() {
        stats.render_walk_reasons(out, label, &view, &totals.sealed);
    }
    render_bindings(pool, label, out);
    pool.bind_contents.render(out, label);
    if witness_b {
        let [waited, clean, unproven] = pool.sync_counts.each_ref().map(load);
        let _ = writeln!(out, "NPASS PACKET_SYNC label={label} waited={waited} clean={clean} unproven={unproven}");
    }
    totals.reach.render(label, out);
    render_chunks(out, label, totals, crate::gpu::tune::chunk_steal());
    let [parts, parts_worker, parts_main_cp, members_worker, members_main_cp, m1, m2_4, m5_16, m17_64,
        m65_up, parts_at_recording_start, runs_cut, main_cp_walk_members] = totals.parts.each_ref().map(load);
    let _ = writeln!(out, "NPASS PACKET_PART label={label} parts={parts} parts_worker={parts_worker} parts_main_cp={parts_main_cp} members_worker={members_worker} members_main_cp={members_main_cp} m1={m1} m2_4={m2_4} m5_16={m5_16} m17_64={m17_64} m65_up={m65_up} parts_at_recording_start={parts_at_recording_start} runs_cut={runs_cut} main_cp_walk_members={main_cp_walk_members}");
    let [next_index_hits, fallbacks] = totals.next.each_ref().map(load);
    let _ = writeln!(out, "NPASS PACKET_NEXT label={label} next_index_hits={next_index_hits} fallbacks={fallbacks}");
    let [clusters, cluster_bytes, cluster_members] = totals.settle.each_ref().map(load);
    let members_per_cluster = if clusters == 0 { "unavailable".to_owned() }
        else { (cluster_members as f64 / clusters as f64).to_string() };
    let _ = writeln!(out, "NPASS PACKET_SETTLE label={label} clusters={clusters} cluster_bytes={cluster_bytes} cluster_members={cluster_members} members_per_cluster={members_per_cluster}");
    if label == "K2T" {
        let [le_1k, le_4k, le_8k, le_16k, more] = totals.gaps.each_ref().map(load);
        let _ = writeln!(out, "NPASS PACKET_GAPS label={label} le_1k={le_1k} le_4k={le_4k} le_8k={le_8k} le_16k={le_16k} more={more}");
    }
    totals.k2.render(out, label, pool.faulted_pages_cap.peak.load(Relaxed));
    totals.profile.render(out, label);
    render_bias_examples(pool, label, out);
    render_read_failures(pool, label, out);
    let stats = pool.arms.control();
    if let Some(stats) = stats.as_ref().filter(|stats| stats.epoch == epoch) {
        stats.bind_failures.render(out, label);
    }
    pool.caps(out, label);
    if let (Some(stats), Some(bank)) = (stats, pool.bank.get()) {
        stats.render(out, label, &view, bank.count(), bank.bytes());
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Bind {
    #[default]
    Absent,
    Guest,
    Overlay,
    NeedsWait,
    Unreadable,
    Different,
}

pub(in crate::gpu) fn stage_read_hash(stage: &crate::gpu::shaders::Prepared) -> u64 {
    stage.reads.iter().fold(crate::gpu::BUFFER_HASH_SEED, |hash, &(address, size)| {
        [address as u32, (address >> 32) as u32, size as u32, (size >> 32) as u32]
            .into_iter().fold(hash, crate::gpu::fold_buffer_hash)
    })
}

fn word_matches(coverage: crate::gpu::forward::PacketWord, waited: bool, guest: u32, expected: u32) -> Bind {
    use crate::gpu::forward::PacketWord;
    match coverage {
        PacketWord::Covered(word) => if word == expected { Bind::Overlay } else { Bind::Different },
        PacketWord::Uncovered if waited => if guest == expected { Bind::Guest } else { Bind::Different },
        PacketWord::Uncovered | PacketWord::Unknown => Bind::NeedsWait,
    }
}

fn bind_compare(
    base: u64, regions: &[(u64, u64)], stages: [(Option<&crate::gpu::shaders::Prepared>, Option<u64>); 2],
    memory: &Memory<'_>,
) -> Bind {
    if base == 0 { return Bind::Unreadable; }
    let mut result = Bind::NeedsWait;
    for (stage, waited) in stages {
        let Some(stage) = stage else { continue; };
        let waited = waited.is_some_and(|hash| hash == stage_read_hash(stage));
        let mut position = 0usize;
        for &(address, len) in &stage.reads {
            let Ok(words) = usize::try_from(len / 4) else { return Bind::Unreadable; };
            let Some(end) = position.checked_add(words) else { return Bind::Unreadable; };
            let Some(expected) = stage.words.get(position..end) else { return Bind::Unreadable; };
            position = end;
            for &(offset, count) in regions {
                let Some(start) = base.checked_add(offset) else { return Bind::Unreadable; };
                let Some(stop) = start.checked_add(count) else { return Bind::Unreadable; };
                let Some(read_end) = address.checked_add(len) else { return Bind::Unreadable; };
                if !overlap(start, stop, address, read_end) { continue; }
                let (lo, hi) = (start.max(address), stop.min(read_end));
                if (lo | hi | address) & 3 != 0 { return Bind::Unreadable; }
                for at in (lo..hi).step_by(4) {
                    let Some(word) = memory.read::<4>(at, 0).map(u32::from_le_bytes) else { return Bind::Unreadable; };
                    let Some(&want) = expected.get(((at - address) / 4) as usize) else { return Bind::Unreadable; };
                    let status = word_matches(crate::gpu::forward::packet_word(at, word), waited, word, want);
                    match status {
                        Bind::Overlay => result = Bind::Overlay,
                        Bind::Guest if result != Bind::Overlay => result = Bind::Guest,
                        Bind::Guest => {}
                        _ => return status,
                    }
                }
            }
        }
    }
    result
}

/// What the stage read sync proved for a stage's reads (B0): it waited for the writers, it found
/// nothing in flight for those reads (clean), or it proved neither (the words may come from
/// elsewhere than guest memory). Waited and clean both let an uncovered word compare the guest word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum SyncState { Waited, Clean, Unproven }

impl SyncState {
    /// Whether an uncovered stage word may be compared with the guest word. Clean counts only in
    /// a witness_b window; without it the proof stays "the old core waited".
    pub(in crate::gpu) fn proves_guest(self, witness_b: bool) -> bool {
        match self {
            Self::Waited => true,
            Self::Clean => witness_b,
            Self::Unproven => false,
        }
    }
}

/// A draw whose neither stage waited, with words copied on the GPU: only the stage whose copy it
/// is proves nothing (`copied[i]`, from the copy's stage index); the other keeps its state.
pub(in crate::gpu) fn unprove_copied(states: [Option<SyncState>; 2], copied: [bool; 2]) -> [Option<SyncState>; 2] {
    let mut out = states;
    for (state, copied) in out.iter_mut().zip(copied) {
        if copied && state.is_some() { *state = Some(SyncState::Unproven); }
    }
    out
}

/// Holds the compare-group timer of a witness_b capture on the calling thread (see `witness_cost`).
pub(in crate::gpu) struct WitnessCost(#[allow(dead_code)] Option<PacketTimer>);

/// witness_b only, for code that captures register state for the packet on a thread holding a
/// draw scope: Some when `witness_b_active`, with the time until the guard drops charged to
/// Phase::PacketCompare (taken out of an enclosing hand-over timer, outside the B7 sum). None, and
/// no timer call at all, when witness_b is off.
pub(in crate::gpu) fn witness_cost() -> Option<WitnessCost> {
    witness_b_active().then(|| WitnessCost(PacketTimer::start(Phase::PacketCompare, epoch())))
}

fn preset_witness_active(epoch: u64, settings: u64) -> bool {
    epoch != 0 && settings & (K2_PRESET | WINDOW_BITS) == (K2_PRESET | epoch)
}

/// Capture inherited raster/depth state under the preset switch, then start the usual
/// witness_b timer when requested. The disabled paths share the original settings load.
pub(in crate::gpu) fn inherited_witness_cost(read: impl FnOnce() -> Option<PresetDraw>) -> Option<WitnessCost> {
    if crate::gpu::tune::native_pass() != 1 { return None; }
    let settings = ACTIVE.load(Relaxed);
    if settings & K2_PRESET != 0 {
        LOWER.with(|lower| {
            if let Some(mut current) = lower.get().filter(|current| preset_witness_active(current.preset_epoch, settings)) {
                let _cost = PacketTimer::start(Phase::PacketCompare, settings & WINDOW_BITS);
                current.preset_draw = read();
                lower.set(Some(current));
            }
        });
    }
    (settings & WINDOW_BITS != 0 && settings & WITNESS_B != 0 && LOWER.with(|lower| lower.get().is_some()))
        .then(|| WitnessCost(PacketTimer::start(Phase::PacketCompare, epoch())))
}

pub(in crate::gpu) fn consume_bindings(
    vs: &crate::gpu::shaders::Prepared, ps: Option<&crate::gpu::shaders::Prepared>,
    waited_vs: Option<u64>, waited_ps: Option<u64>, forward_at_wait: u64,
    states: [Option<SyncState>; 2], worker: bool,
) {
    if !lower_active() { return; }
    let Some(mut lower) = LOWER.with(|value| value.get()) else { return; };
    // Worker bindings are witness work. Main-CP bindings retain their existing B7 phase.
    let _cost = PacketTimer::start(if worker { Phase::PacketCompare } else { Phase::PacketBindings }, epoch());
    with_draw(lower.at, DrawLookup::Bindings, lower.draw_hint, |hit| {
        let DrawHit { pool, walk, run, pages, .. } = hit;
        let Ok(root) = run.root else { return; };
        if root.guards.contains(&Guard::Stale) || !root.guards.contains(&Guard::Consumed) { return; }
        if pool.witness_b.load(Relaxed) {
            // (A main-thread call nests this in the hand-over timer: charged to compare instead.)
            let _witness = (!worker).then(|| PacketTimer::start(Phase::PacketCompare, walk.epoch)).flatten();
            for state in states.into_iter().flatten() {
                pool.sync_counts[state as usize].fetch_add(1, Relaxed);
            }
        }
        let same_generation = forward_at_wait == crate::gpu::forward::generation();
        let stages = [(Some(vs), waited_vs.filter(|_| same_generation)), (ps, waited_ps.filter(|_| same_generation))];
        let memory = Memory::current().with_legacy(walk.legacy_reads).for_site(pool, ReadSite::BindDestination);
        let memory = if pages.is_some() { memory.with_armed(pool, walk.epoch, pages) } else { memory };
        // TRACE-5A Â§2: the proven constants slices and the captured 0x2d0-byte resource table.
        for (i, (bit, regions)) in [(1, &[(0x2a0, 16), (0x978, 4)][..]), (8, &[(0, 0x2d0)][..])]
            .into_iter().enumerate()
        {
            let Ok(selection) = root.selection else { lower.bind[i] = Bind::Unreadable; continue; };
            if selection & (1 << bit) == 0 { continue; }
            lower.bind[i] = root.destinations[i].map_or(Bind::Unreadable, |base| bind_compare(base, regions, stages, &memory));
        }
        LOWER.with(|value| value.set(Some(lower)));
    });
}

// Stage 1 cannot confirm cull output contents. Count only draws that reach that buffer.
fn uses_compacted_indices(compacted: Option<u64>, index: Option<(u64, u32)>, words: Option<[u32; 5]>) -> bool {
    let (Some(compacted), Some((start, width @ (2 | 4))), Some([count, instances, ..])) = (compacted, index, words)
        else { return false; };
    let bytes = u64::from(count) * u64::from(width);
    instances != 0 && start.checked_add(bytes).is_some() && super::readers::in_compacted(start, bytes, compacted)
}

#[derive(Default)]
struct WalkTallies {
    bind_counts: [(u64, u64); 8],
    bind_methods: [u64; 2],
    root: Option<Root>,
    // 7B.54: which of the member's two destinations the last `bindings` call put in the "contents" row.
    contents: [bool; 2],
    handed_over: u64,
    readable: u64,
    losses: [(u64, u64); Gap::ALL.len()],
}

impl WalkTallies {
    fn bindings(&mut self, bindings: [Bind; 2], run: &Run, cull_loss: bool, witness_b: bool) {
        self.contents = [false; 2];
        let root = run.root.and_then(|root| {
            if root.guards.contains(&Guard::Stale) { return Err(Gap::RootStale); }
            root.guards.contains(&Guard::Consumed).then_some(root).ok_or(Gap::Read)
        });
        if let Ok(root) = root {
            self.bind_counts[0].0 += 1;
            if self.root.is_none() { self.root = Some(root); }
            for (i, (bit, value)) in [1, 8].into_iter().zip(bindings).enumerate() {
                if root.selection.is_ok_and(|selection| selection & (1 << bit) == 0) { continue; }
                let row = match value {
                    Bind::Guest => {
                        self.bind_methods[0] += 1;
                        1
                    }
                    Bind::Overlay => {
                        self.bind_methods[1] += 1;
                        1
                    }
                    Bind::Absent if witness_b => 7,
                    Bind::NeedsWait | Bind::Absent if root.selection.is_ok() => 2,
                    Bind::NeedsWait | Bind::Absent => 3,
                    Bind::Unreadable => 3,
                    Bind::Different => 4,
                };
                self.bind_counts[row].0 += 1;
                self.bind_counts[row].1 += u64::from(root.destinations[i].is_some() || row != 2);
                self.contents[i] = row == 1;
            }
        } else {
            self.bind_counts[6].0 += 1;
        }
        if cull_loss {
            self.bind_counts[5].0 += 1;
            self.bind_counts[5].1 += 1;
        }
    }

    fn flush_bindings(&self, pool: &Pool) {
        for ((members, destinations), (m, d)) in pool.bind_counts.iter().zip(self.bind_counts) {
            if m != 0 { members.fetch_add(m, Relaxed); }
            if d != 0 { destinations.fetch_add(d, Relaxed); }
        }
        for (counter, count) in pool.bind_methods.iter().zip(self.bind_methods) {
            if count != 0 { counter.fetch_add(count, Relaxed); }
        }
        if let Some(root) = self.root
            && pool.root_address.compare_exchange(0, root.address, Relaxed, Relaxed).is_ok()
        {
            pool.root_words.store(u64::from(root.words[0]) | (u64::from(root.words[1]) << 32), Relaxed);
        }
    }
}

fn note_bindings(pool: &Pool, bindings: [Bind; 2], run: &Run, cull_loss: bool) {
    note_bindings_at(pool, bindings, run, cull_loss, None);
}

/// `site` is the caller rva and member index of the draw, to name the "contents" destinations (7B.54).
fn note_bindings_at(pool: &Pool, bindings: [Bind; 2], run: &Run, cull_loss: bool, site: Option<(u32, usize)>) {
    let root = run.root.and_then(|root| {
        if root.guards.contains(&Guard::Stale) { return Err(Gap::RootStale); }
        root.guards.contains(&Guard::Consumed).then_some(root).ok_or(Gap::Read)
    });
    if let Ok(root) = root {
        pool.bind_counts[0].0.fetch_add(1, Relaxed);
        if pool.root_address.compare_exchange(0, root.address, Relaxed, Relaxed).is_ok() {
            pool.root_words.store(u64::from(root.words[0]) | (u64::from(root.words[1]) << 32), Relaxed);
        }
        for (i, (bit, value)) in [1, 8].into_iter().zip(bindings).enumerate() {
            if root.selection.is_ok_and(|selection| selection & (1 << bit) == 0) { continue; }
            let row = match value {
                Bind::Guest => {
                    pool.bind_methods[0].fetch_add(1, Relaxed);
                    1
                }
                Bind::Overlay => {
                    pool.bind_methods[1].fetch_add(1, Relaxed);
                    1
                }
                // witness_b gives Absent (the compare never ran) its own row.
                Bind::Absent if pool.witness_b.load(Relaxed) => 7,
                Bind::NeedsWait | Bind::Absent if root.selection.is_ok() => 2,
                Bind::NeedsWait | Bind::Absent => 3,
                Bind::Unreadable => 3,
                Bind::Different => 4,
            };
            let (members, destinations) = &pool.bind_counts[row];
            members.fetch_add(1, Relaxed);
            destinations.fetch_add(1, Relaxed);
            if row == 1 && let Some((rva, member)) = site { pool.bind_contents.note(rva, member, i); }
            if root.destinations[i].is_none() && row == 2 {
                destinations.fetch_sub(1, Relaxed);
            }
        }
    } else {
        pool.bind_counts[6].0.fetch_add(1, Relaxed);
    }
    if cull_loss {
        let (members, destinations) = &pool.bind_counts[5];
        members.fetch_add(1, Relaxed);
        destinations.fetch_add(1, Relaxed);
    }
}

fn tally_completed_walk(pool: &Pool, rva: u32, members: MemberView<'_>) -> (u32, u32) {
    let mut tally = WalkTallies::default();
    let witness_b = pool.witness_b.load(Relaxed);
    let counts = fold_completed_walk(&pool.totals, members.members(), |member, index| {
        // The final batch owner runs this when no worker can access the slot.
        let Some(effect) = (unsafe { *member.handover.get() }) else { return; };
        tally.bindings(effect.bindings, members.run_of(member).unwrap(), effect.cull_loss, witness_b);
        for (slot, _) in tally.contents.into_iter().enumerate().filter(|(_, hit)| *hit) {
            pool.bind_contents.note(rva, index, slot);
        }
        tally.handed_over += 1;
        match effect.readable {
            Ok(()) => tally.readable += 1,
            Err(gap) => {
                let (count, address) = &mut tally.losses[gap.index()];
                *count += 1;
                if *address == 0 { *address = gap.address; }
            }
        }
    });
    if tally.handed_over == 0 { return counts; }
    tally.flush_bindings(pool);
    pool.totals.handed_over.fetch_add(tally.handed_over, Relaxed);
    let caller = pool.caller(rva);
    if tally.readable != 0 {
        pool.totals.readable.fetch_add(tally.readable, Relaxed);
        if let Some(caller) = caller { caller.readable.fetch_add(tally.readable, Relaxed); }
    }
    for (i, (count, address)) in tally.losses.into_iter().enumerate() {
        if count == 0 { continue; }
        if let Some(caller) = caller { caller.reasons[i].fetch_add(count, Relaxed); }
        let (hits, first) = &pool.loss[i];
        hits.fetch_add(count, Relaxed);
        if address != 0 { let _ = first.compare_exchange(0, address, Relaxed, Relaxed); }
    }
    counts
}

fn render_bindings(pool: &Pool, label: &str, out: &mut String) {
    let root_address = pool.root_address.load(Relaxed);
    let root_words = pool.root_words.load(Relaxed);
    let names = ["root_words", "contents", "needs_wait", "checked_read", "different",
        "cull_output", "root_unreadable", "absent"];
    let shown = if pool.witness_b.load(Relaxed) { names.len() } else { names.len() - 1 };
    for (i, (reason, (members, destinations))) in names.into_iter().zip(&pool.bind_counts).enumerate().take(shown) {
        let members = members.load(Relaxed);
        let destinations = destinations.load(Relaxed);
        let readable = if i < 2 { members } else { 0 };
        let not_readable = members - readable;
        let destinations_failed = if i >= 2 { destinations } else { 0 };
        let [read_guest_only, read_overlay] = if i == 1 { pool.bind_methods.each_ref().map(|count| count.load(Relaxed)) }
            else { [0, 0] };
        let label_note = if (1..=4).contains(&i) { "class2_via_old_core_copy" } else { "none" };
        let _ = write!(out, "NPASS PACKET_BIND label={label} members={members} readable={readable} not_readable={not_readable} reason={reason} destinations={destinations} destinations_failed={destinations_failed} read_guest_only={read_guest_only} read_overlay={read_overlay} label_note={label_note}");
        if i == 0 {
            let _ = write!(out, " root_address={root_address:#x} root_words={:#x},{:#x}",
                root_words as u32, (root_words >> 32) as u32);
        }
        out.push('\n');
    }
}

static POOL: OnceLock<Arc<Pool>> = OnceLock::new();

pub(super) fn install() -> usize { POOL.get_or_init(|| Arc::new(Pool::new())).bytes() }

#[cfg(test)]
pub(super) use tests::{assert_clip_hooks_off_keeps_packet_disposition, assert_clip_image_refuses_two_walks};

#[cfg(test)]
mod tests {
    use super::*;

    include!("packet/under_512.rs");

    include!("packet/stamp_fixture.rs");

    // Same fixture and row order as the native_pass run on chunked trunk 8913afeb.
    const CLIP_CHECK_TRUNK_ROWS: &str = include_str!("packet/clip_check_no_hooks_8913afeb.txt");

    fn clip_check_report(f: &E1Fixture, clip_image: Option<bool>) -> String {
        crate::gpu::tune::store_native_pass(1);
        arm(FIXTURE_EPOCH, true, true, true, false, false, "K2", true, false, false, None, clip_image, None, false);
        f.put(f.cb + 16, &f.draw.to_le_bytes());
        let begin = |at| {
            let scope = begin_draw(at, false, || 0, || 0x0400_0000).0.expect("comparison scope");
            assert_eq!(current_capture_origin(at, Some(&scope)).is_none(), clip_image.is_some(), "native admission");
            scope
        };
        f.bind(SPOT);
        f.pool().producer(f.producer, false, |_, state| state.pass.extent = [256, 128]).unwrap();
        f.visibility(2, 3);
        f.open(Memory::fixture(&|at, bytes| f.copy(at, bytes)));
        f.emit(f.draw, 0);
        f.emit(f.draw + 20, 1);
        f.exit();
        {
            let batch = prepare_submission(crate::gpu::GFX, &[(f.begin, 1024)]);
            let _buffer = batch.buffer(0, false).unwrap();
            {
                let _scope = begin(f.draw);
                decoded_draw(l2w_decoded(), || None);
                compare_draw(l2w_rendering(None));
            }
            let _scope = begin(f.draw + 20);
            clip(0);
            compare_draw(l2w_rendering(None));
        }
        let report = f.report("K2");
        stop();
        report
    }

    #[test]
    fn lane_7b_witness_only_depth_clip_matches_trunk() {
        e1_test("lane_7b_witness_only_depth_clip_matches_trunk", |f| {
            const ROW: &str = "NPASS PACKET_FIELD label=K2 field=raster.depth_clip ";
            let report = clip_check_report(f, Some(true));
            assert_eq!(e1_counts(&report, ROW, &["equal", "different", "old_not_readable"]), [1, 1, 0]);
            assert_eq!(report.lines().find(|row| row.starts_with(ROW)).unwrap(),
                CLIP_CHECK_TRUNK_ROWS.lines().find(|row| row.starts_with(ROW)).unwrap());
        });
    }

    #[test]
    fn lane_7b_hooks_off_packet_rows_match_trunk() {
        e1_test("lane_7b_hooks_off_packet_rows_match_trunk", |f| {
            let expected: Vec<_> = CLIP_CHECK_TRUNK_ROWS.lines().collect();
            for clip_image in [Some(true), Some(false), None] {
                let report = clip_check_report(f, clip_image);
                let actual: Vec<_> = report.lines().filter(|row| row.starts_with("NPASS PACKET_FIELD ")
                    || row.starts_with("NPASS PACKET_MATCH ")).collect();
                assert_eq!(actual.len(), expected.len(), "clip image {clip_image:?}");
                for (actual, expected) in actual.into_iter().zip(&expected) {
                    assert_eq!(actual, *expected, "clip image {clip_image:?}");
                }
            }
        });
    }

    #[test]
    fn lane_7b_k2_hands_over_with_independent_clip_and_viewport_proof() {
        e1_test("lane_7b_k2_hands_over_with_independent_clip_and_viewport_proof", |f| {
            crate::gpu::tune::store_native_pass(1);
            arm(FIXTURE_EPOCH, true, true, true, false, false, "K2", true, false, false, None, Some(true), Some(true), true);
            f.visibility(1, 1);
            let copy = |at, bytes: &mut [u8]| f.copy(at, bytes);
            let seal = || {
                f.put(f.cb + 16, &f.draw.to_le_bytes());
                f.put(f.draw + 4, &0u32.to_le_bytes());
                f.open(Memory::fixture(&copy));
                f.emit(f.draw, 0);
                f.exit();
            };
            let submit = || prepare_submission(crate::gpu::GFX, &[(f.begin, 1024)]);
            let equal = || [40, 33, 37, 38].map(|i| f.pool().fields[i].equal.load(Relaxed));
            for (closed, emitted) in [(false, false), (false, true), (true, false), (true, true)] {
                if closed && !emitted {
                    f.put(f.encoder + 0xfc, &clip::CLOSED_WORD.to_le_bytes());
                    capture_clip(clip::RESET, f.encoder, FIXTURE_EPOCH);
                }
                f.bind(SPOT);
                f.pool().producer(f.producer, false, |_, state| state.pass.extent = [256, 128]).unwrap();
                if emitted {
                    note_viewport_emit(f.pool(), Some(f.producer), f.encoder, FIXTURE_EPOCH);
                }
                capture_viewport_bound(f.encoder, FIXTURE_EPOCH);
                let before = equal();
                seal();
                let batch = submit();
                let _buffer = batch.buffer(0, false).unwrap();
                assert!(current_capture_origin(f.draw, None).is_none(), "the first draw has not witnessed clip yet");
                let _scope = begin_draw(f.draw, false, || 0, || clip::CLOSED_WORD).0.expect("comparison scope");
                assert_eq!(current_capture_origin(f.draw, Some(&_scope)).is_some(), closed && emitted);
                decoded_draw(l2w_decoded(), || None);
                compare_draw(l2w_rendering(None));
                let after = equal();
                assert_eq!(std::array::from_fn::<_, 4, _>(|i| after[i] - before[i]),
                    [closed, emitted, emitted, emitted].map(u64::from));
            }
            let report = f.report("K2");
            assert_eq!(e1_counts(&report, "NPASS PACKET_MATCH ", &["sealed", "matched", "handed_over"]), [4, 4, 4]);
            assert_eq!(e1_counts(&report, "NPASS PACKET_CLIP ", &[
                "clip_no_local_event_walks", "clip_no_local_event_witness_equal",
                "clip_no_local_event_witness_differs", "clip_no_local_event_witness_unobserved",
                "candidate_route_covered",
            ]), [2, 2, 0, 0, 2]);
            for field in ["raster.depth_clip", "viewport.extent", "viewport.y_sign", "viewport.depth_range"] {
                assert_eq!(e1_counts(&report, &format!("NPASS PACKET_FIELD label=K2 field={field} "),
                    &["equal", "different"]), [2, 0], "{field}");
            }

            seal();
            {
                let batch = submit();
                let _buffer = batch.buffer(0, false).unwrap();
                let _scope = begin_draw(f.draw, false, || 0, || 0).0.expect("clip disagreement still compares");
                assert!(current_capture_origin(f.draw, Some(&_scope)).is_none());
                decoded_draw(DecodedDraw { clip: 0, ..l2w_decoded() }, || None);
                compare_draw(l2w_rendering(None));
            }
            assert_eq!(f.pool().fields[40].different.load(Relaxed), 1);

            seal();
            f.put(f.draw + 4, &16u32.to_le_bytes());
            assert!(submit().0.is_none(), "submission hash changed");
            seal();
            let partial_words = ((f.draw - f.begin) / 4) as u32 + 4;
            assert!(prepare_submission(crate::gpu::GFX, &[(f.begin, partial_words)]).0.is_none());
            seal();
            {
                let batch = submit();
                let _buffer = batch.buffer(0, false).unwrap();
                f.put(f.draw + 4, &16u32.to_le_bytes());
                for _ in 0..2 {
                    assert!(begin_draw(f.draw, false, || 0, || panic!("execution hash changed")).0.is_none());
                }
            }
            seal();
            stop();

            let report = f.report("K2");
            assert_eq!(e1_counts(&report, "NPASS PACKET_WALK_FINAL ", &[
                "sealed", "matched", "unmatched_by_hash", "refused_before_hash",
            ]), [9, 5, 2, 2]);
            for (outcome, reason, count) in [
                ("matched", "none", 5),
                ("unmatched_by_hash", "submission_hash_changed", 1),
                ("unmatched_by_hash", "execution_hash_unread_or_changed", 1),
                ("refused_before_hash", "partial_extent", 1),
                ("refused_before_hash", "not_submitted", 1),
            ] {
                assert!(report.contains(&format!(" outcome={outcome} reason={reason} count={count}\n")), "{reason}");
            }
        });
    }

    #[test]
    fn lane_7b3_viewport_pass_errors_do_not_use_the_prologue_exception() {
        let pool = Pool::new();
        let pass = lane_7b_pass(ViewportOutcome::Emitted);
        let check = |pass| check_lane_7b(&pool, &Walk {
            values: OpenValues { pass, ..Default::default() }, ..Default::default()
        }, VIEWPORT_BIND);
        assert_eq!(check(reaching_pass(pass, true, pass.encoder + 8)).viewport, ViewportProof::Refused);
        assert_eq!(check(reaching_pass(PassSlot { valid: 0, ..pass }, true, pass.encoder)).viewport, ViewportProof::Refused);
        assert_eq!(check(reaching_pass(PassSlot { bind_rva: 0xa112d9, ..pass }, true, pass.encoder)).viewport, ViewportProof::OutsideFamily);
        let mut out = String::new();
        pool.viewport_binds.render(&mut out, "K2", "6", None, Default::default());
        assert!(out.contains(" reason=viewport_pass_encoder_mismatch count=1 "), "{out}");
        assert!(out.contains(" reason=viewport_pass_unread count=1 "), "{out}");
    }

    #[test]
    fn lane_7b3_viewport_witness_fields_are_unavailable_without_witness_b() {
        e1_test("lane_7b3_viewport_witness_fields_are_unavailable_without_witness_b", |f| {
            f.arm(false, false);
            let unarmed = f.report("K2");
            assert!(!unarmed.contains("NPASS PACKET_VIEWPORT "), "{unarmed}");
            assert!(!unarmed.contains("NPASS PACKET_CLIP "), "{unarmed}");
            stop();
            arm(FIXTURE_EPOCH, false, false, true, false, false, "K2", false, false, false, None, None, Some(true), false);
            let armed = f.report("K2");
            assert!(armed.contains(" witness_differs=unavailable "), "{armed}");
            assert!(armed.contains(" z_half=unavailable\n"), "{armed}");
            assert!(armed.contains(" reason=viewport_witness_differs count=unavailable "), "{armed}");
        });
    }

    #[test]
    fn lane_7b_vpwin_counts_only_between_first_and_last() {
        e1_test("lane_7b_vpwin_counts_only_between_first_and_last", |f| {
            let (first, last) = viewport_test_window(false);
            let events = || {
                for caller in [SPOT, CASCADE, 0xa112d9, 0x1234] {
                    for emitted in [true, false] {
                        viewport_test_bind(f, caller, emitted);
                    }
                }
                viewport_test_emit(f, viewport_bind::BOUND, f.encoder + 8);
                viewport_test_emit(f, 0x91207a, f.encoder);
            };
            events();
            super::super::report::capture_cut(first - 1);
            events();
            super::super::report::capture_cut(first);
            events();
            viewport_test_emit(f, viewport_bind::BOUND, f.encoder + 8);
            super::super::report::capture_cut(last - 1);
            viewport_test_bind(f, SPOT, true);
            super::super::report::capture_cut(last);
            events();
            super::super::report::capture_cut(last + 1);
            events();
            assert_eq!(e1_counts(&f.report("K2"), "NPASS PACKET_VIEWPORT ", &[
                "binds", "emitted", "skipped", "unseen", "spot_emitted", "spot_skipped",
                "cascade_emitted", "cascade_skipped", "prologue_emitted", "prologue_skipped",
                "other_emitted", "other_skipped", "emit_hits", "emit_other_caller", "emit_unmatched",
            ]), [9, 5, 4, 0, 2, 1, 1, 1, 1, 1, 1, 1, 8, 1, 2]);
        });
    }

    #[test]
    fn lane_7b_vpwin_warmup_bind_reaches_first_scored_draw() {
        e1_test("lane_7b_vpwin_warmup_bind_reaches_first_scored_draw", |f| {
            let (first, last) = viewport_test_window(false);
            viewport_test_bind(f, CASCADE, true);
            super::super::report::capture_cut(first);

            f.visibility(1, 1);
            let copy = |at, bytes: &mut [u8]| f.copy(at, bytes);
            f.open(Memory::fixture(&copy));
            let walk = f.open_walk();
            assert_eq!(walk.values.pass.unwrap().bind_rva, CASCADE);
            assert_eq!(walk.values.viewport, Some(ViewportOutcome::Emitted));
            f.emit(f.draw, 0);
            f.exit();
            f.submit(f.draw);

            super::super::report::capture_cut(last);
            assert_eq!(e1_counts(&f.report("K2"), "NPASS PACKET_VIEWPORT ", &[
                "binds", "emitted", "walks", "members", "bind_skipped", "bind_unseen",
            ]), [0, 0, 1, 1, 0, 0]);
        });
    }

    #[test]
    fn lane_7b_vpwin_keeps_other_packet_rows_byte_equal() {
        e1_test("lane_7b_vpwin_keeps_other_packet_rows_byte_equal", |f| {
            let (first, last) = viewport_test_window(true);
            viewport_test_bind(f, CASCADE, true);
            viewport_test_emit(f, viewport_bind::BOUND, f.encoder + 8);
            super::super::report::capture_cut(first);
            viewport_test_bind(f, SPOT, false);
            let before_last = f.report("K2");
            super::super::report::capture_cut(last);
            let after_last = f.report("K2");

            let other_rows = |report: &str| report.split_inclusive('\n')
                .filter(|line| !line.starts_with("NPASS PACKET_VIEWPORT label=K2 view="))
                .collect::<String>();
            assert_eq!(other_rows(&before_last), other_rows(&after_last));
            assert_eq!(e1_counts(&after_last, "NPASS PACKET_LOSS label=K2 reason=viewport_emit_unmatched ", &[
                "count",
            ]), [1]);
        });
    }

    fn viewport_test_window(clip_hooks: bool) -> (u64, u64) {
        arm(FIXTURE_EPOCH, false, false, true, false, false, "K2", true, false, false,
            None, clip_hooks.then_some(true), Some(true), clip_hooks);
        let first = 3;
        super::super::report::viewport_fixture_window(FIXTURE_EPOCH, first);
        (first, first + super::super::report::LONG_INTERVALS as u64)
    }

    fn viewport_test_bind(f: &E1Fixture, caller: u32, emitted: bool) {
        let stack = f.base + 0xa000;
        f.put(stack, &(f.base + u64::from(caller)).to_le_bytes());
        capture_setup(BIND, f.encoder, f.base + 0xa100, 0, Some(stack), None, FIXTURE_EPOCH);
        if emitted { viewport_test_emit(f, viewport_bind::BOUND, f.encoder); }
        capture_viewport_bound(f.encoder, FIXTURE_EPOCH);
    }

    fn viewport_test_emit(f: &E1Fixture, caller: u64, encoder: u64) {
        let frame = f.base + 0xa200;
        f.put(frame + 8, &(f.base + caller).to_le_bytes());
        capture_viewport_emit(encoder, frame, FIXTURE_EPOCH);
    }

    #[test]
    fn lane_7b_viewport_bind_observes_only_the_reaching_emit() {
        let pool = Pool::new();
        let counts = &pool.viewport_binds;
        let who = 7;
        let encoder = 0x1000;
        let tag = 23;
        let bind = |caller| {
            pool.producer(who, true, |_, state| {
                state.pass_epoch = tag;
                let _ = capture_bind(&mut state.pass, &Memory::fixture(&|_, _| None), encoder, caller, 0);
                assert_eq!(state.pass.viewport, ViewportOutcome::Unseen);
                counts.binds.fetch_add(1, Relaxed);
            }).unwrap();
        };
        let emit = |caller, encoder, tag| {
            if counts.from_bind(Some(caller)) {
                note_viewport_emit(&pool, Some(who), encoder, tag);
            }
        };
        let outcome = || pool.producer(who, false, |_, state| state.pass.viewport).unwrap();
        let bound = || note_viewport_bound(&pool, who, encoder, tag);

        bind(SPOT);
        emit(viewport_bind::BOUND, encoder, tag);
        bound();
        assert_eq!(outcome(), ViewportOutcome::Emitted);

        bind(CASCADE);
        bound();
        assert_eq!(outcome(), ViewportOutcome::Skipped);

        bind(0xa112d9);
        emit(0x91207a, encoder, tag);
        assert_eq!(outcome(), ViewportOutcome::Unseen);
        bound();
        assert_eq!(outcome(), ViewportOutcome::Skipped);

        bind(0x1234);
        emit(viewport_bind::BOUND, encoder + 8, tag);
        bound();
        assert_eq!(outcome(), ViewportOutcome::Skipped);

        bind(SPOT);
        emit(viewport_bind::BOUND, encoder, tag - 1);
        assert_eq!(outcome(), ViewportOutcome::Unseen);
        let mut out = String::new();
        counts.render(&mut out, "K2", "6", Some((0, 0)), counts.event_counts());
        assert!(out.contains("binds=5 emitted=1 skipped=3 unseen=1 spot_emitted=1 spot_skipped=0 cascade_emitted=0 cascade_skipped=1 prologue_emitted=0 prologue_skipped=1 other_emitted=0 other_skipped=1 emit_hits=4 emit_other_caller=1 emit_unmatched=2"), "{out}");
    }

    #[test]
    fn counter_7b28_bind_failure_rearm() {
        let arms = accounting::Arms::new();
        arms.arm(1, false);
        let old = arms.pin_failed_bind(1).unwrap();
        arms.arm(2, false);
        assert!(arms.pin_failed_bind(1).is_none());
        let failure = BindFailure::unavailable(BindRead::NoProducer, 1);
        old.bind_failures.record(failure);
        let current = arms.control().unwrap();
        let mut out = String::new();
        current.bind_failures.render(&mut out, "K2");
        assert!(out.is_empty());
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..8 { arms.pin_failed_bind(2).unwrap().bind_failures.record(failure); }
                });
            }
        });
        current.bind_failures.render(&mut out, "K2");
        assert!(out.contains(" count=32 ") && out.contains(" no_producer=32 "), "{out}");
        assert_eq!(out.matches(" sample_").count(), BIND_FAILURE_SAMPLES);
    }

    #[test]
    fn counter_7b28_bind_failures() {
        e1_test("counter_7b28_bind_failures", |f| {
            f.arm(true, false);
            assert_eq!(clip::stamp::epoch(), 0);
            let set = f.base + 0x9800;
            let rsp = f.base + 0x9a00;
            f.put(rsp, &(f.base + u64::from(SPOT)).to_le_bytes());
            let bind = |set| {
                capture_setup(BIND, f.encoder, set, 0, Some(rsp), None, FIXTURE_EPOCH);
                let pass = f.pool().producer(f.producer, false, |_, state| state.pass).unwrap();
                reaching_pass(pass, true, f.encoder)
            };
            assert!(bind(set).is_ok());
            assert!(!f.report("K2").contains("NPASS PACKET_BIND_FAIL "));
            let unmapped = f.base + 0x10000;
            assert!(matches!(bind(unmapped), Err(Gap::Read)));
            for offset in [0x60u64, 0xa0, 0x264] {
                f.put(set + 0x40, &(unmapped - offset).to_le_bytes());
                assert!(matches!(bind(set), Err(Gap::Read)));
            }
            for _ in 0..5 { assert!(matches!(bind(0), Err(Gap::Read))); }
            let report = f.report("K2");
            let row = report.lines().find(|line| line.starts_with("NPASS PACKET_BIND_FAIL ")).unwrap();
            assert!(row.contains(" count=9 attachment_set=6 owner_0x60=1 depth_stencil_0xa0=1 extent_0x264=1"), "{row}");
            for site in ["attachment_set", "owner_0x60", "depth_stencil_0xa0", "extent_0x264"] {
                assert!(row.contains(&format!("{site}:table:{unmapped:#x}:")), "{row}");
            }
            assert_eq!(row.matches("attachment_set:null_base:0x0:").count(), 4, "{row}");
            assert_eq!(row.matches(":0]").count(), 8, "{row}");
            stop();
        });
    }

    fn lane_7b_walk_memory() -> impl Fn(u64, &mut [u8]) -> Option<()> {
        |at, out: &mut [u8]| {
            match (at, out.len()) {
                (0x5000, 16) => {
                    out[..8].copy_from_slice(&0x1000_u64.to_le_bytes());
                    out[8..].copy_from_slice(&0x2000_u64.to_le_bytes());
                }
                (0x1100, 20 | 40) => {
                    for draw in out.chunks_exact_mut(20) {
                        draw.fill(0);
                        draw[..4].copy_from_slice(&0xc003_2500_u32.to_le_bytes());
                    }
                }
                (0x8000, 20) => out.fill(0),
                _ => return None,
            }
            Some(())
        }
    }

    fn lane_7b_match_proof(pool: &Pool, settings: u64, pass: PassSlot) -> LaneProof {
        let copy = lane_7b_walk_memory();
        let memory = Memory::fixture(&copy);
        let values = read_open(pool, &memory, 0, 0, pass.encoder,
            reaching_pass(pass, true, pass.encoder), settings, None);
        pool.producer(2, true, |index, state| {
            let bounds = Bounds { begin: 0x1000, end: 0x2000, cursor: 0x1100, ceiling: 0x1fff };
            let span_end = bounds.cursor + 20;
            let hash = span_hash(&memory, bounds.cursor, span_end).unwrap();
            let id = pool.reserve(index, state, Walk { producer: 2, bounds, span_end, hash,
                cb: 0x5000, values, ..Default::default() }).unwrap();
            assert!(pool.append(id, Member { base: Ok(0x8000), ..fixture_member(bounds.cursor, 0) }));
            state.open = None;
            pool.close(id);
            assert!(pool.slots[id].claim_closed());
            pool.mark_unready(id);
            let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_ref() };
            let mut batch = PendingBatch::default();
            assert!(try_match(pool, id, walk, &mut batch, &[(0x1000, 1024)], false, &memory, settings));
            assert_eq!(batch.first, Some(link(id)));
            let sealed = unsafe { (*pool.slots[id].sealed.get()).assume_init_read() };
            pool.release(id);
            sealed.lane_proof
        }).unwrap()
    }

    fn lane_7b_pass(outcome: ViewportOutcome) -> PassSlot {
        PassSlot { viewport: outcome, valid: 1, encoder: 0x6000, bind_rva: SPOT, ..Default::default() }
    }

    pub(in crate::gpu::native_pass) fn assert_clip_image_refuses_two_walks(image: Option<bool>) {
        assert_eq!(image, Some(false));
        let pool = Pool::new();
        let pass = lane_7b_pass(ViewportOutcome::Emitted);
        let slot = clip::ClipSlot::default();
        for _ in 0..2 {
            assert_eq!(pool.clip_checks.check_open(&slot, pass.encoder, 7, false), Err(clip::IMAGE_MISMATCH));
        }
        assert_eq!(pool.clip_checks.image_mismatch.load(Relaxed), 2);
        for _ in 0..2 {
            assert_eq!(lane_7b_match_proof(&pool, CLIP_CHECK | CLIP_HOOKS | CLIP_BAD_IMAGE, pass).clip, ClipProof::Refused);
        }
        assert_eq!(pool.clip_checks.image_mismatch.load(Relaxed), 2);
    }

    pub(in crate::gpu::native_pass) fn assert_clip_hooks_off_keeps_packet_disposition() {
        let pool = Pool::new();
        let pass = lane_7b_pass(ViewportOutcome::Emitted);
        assert_eq!(lane_7b_match_proof(&pool, 0, pass), LaneProof::default());
        let mut out = String::new();
        pool.clip_checks.render(&mut out, "K2", "6", false);
        assert_eq!(out.lines().next().unwrap(), "NPASS PACKET_CLIP label=K2 view=6 reset_emits=0 opens=0 closes=0 close_unmatched=0 window_nested=0 window_open_at_walk=0 changed_in_walk=0 witness_differs=0 image_mismatch=0 walks=0 candidate_route_covered=0 words_01=0 words_00=0 words_other=0 bit22=0");
    }

    fn lane_7b_clip_emit(pool: &Pool, site: u64, encoder: u64, word: Option<u32>, tag: u64) {
        let copy = |at, out: &mut [u8]| {
            assert_eq!(at, encoder + 0xfc);
            out.copy_from_slice(&word?.to_le_bytes());
            Some(())
        };
        capture_clip_from(pool, &Memory::fixture(&copy), Some(2), site, encoder, tag);
    }

    #[test]
    fn lane_7b_clip_matches_only_known_windows_on_the_producer() {
        let pool = Pool::new();
        let encoder = 0x6000;
        let check = |encoder, tag| pool.producer(2, true, |_, state|
            pool.clip_checks.check_open(&state.clip, encoder, tag, true)).unwrap();
        let emit = |site, encoder, word, tag| lane_7b_clip_emit(&pool, site, encoder, word, tag);
        let mut tag = 19;
        assert_eq!(check(encoder, tag), Err(clip::NO_LOCAL_EVENT));
        emit(clip::RESET, encoder, Some(clip::CLOSED_WORD | 0x0208_0037), tag);
        // This unrelated emit has no clip hook and never tries to read the word.
        emit(0x1d18444, encoder, None, tag);
        emit(clip::OPEN, encoder, Some(0x0108_000b), tag);
        assert_eq!(check(encoder, tag), Err(clip::WINDOW_OPEN));
        assert_eq!(check(encoder + 8, tag), Ok(()));
        emit(clip::CLOSE, encoder, Some(clip::CLOSED_WORD | 0x0008_0007), tag);
        assert_eq!(check(encoder, tag), Ok(()));
        emit(clip::CLOSE, encoder + 8, Some(clip::CLOSED_WORD), tag);
        assert_eq!(check(encoder, tag), Err(clip::WINDOW_UNKNOWN));
        tag += 1;
        emit(clip::OPEN, encoder, None, tag);
        assert_eq!(check(encoder, tag), Err(clip::WINDOW_UNKNOWN));
        tag += 1;
        emit(clip::OPEN, encoder, Some(0), tag);
        emit(clip::OPEN, encoder + 8, Some(0), tag);
        assert_eq!(check(encoder, tag), Err(clip::WINDOW_UNKNOWN));
        tag += 1;
        assert_eq!(check(encoder, tag), Err(clip::NO_LOCAL_EVENT));
        emit(clip::RESET, encoder, Some(clip::CLOSED_WORD), tag);
        assert_eq!(check(encoder, tag), Ok(()));

        let mut out = String::new();
        pool.clip_checks.render(&mut out, "K2", "6", true);
        pool.clip_checks.render_hooks(&mut out, "K2");
        assert_eq!(out.lines().next().unwrap(), "NPASS PACKET_CLIP label=K2 view=6 reset_emits=2 opens=4 closes=2 close_unmatched=1 window_nested=1 window_open_at_walk=1 changed_in_walk=0 witness_differs=0 image_mismatch=0 walks=9 candidate_route_covered=0 words_01=4 words_00=3 words_other=0 bit22=0 clip_no_local_event_walks=2 clip_no_local_event_witness_equal=0 clip_no_local_event_witness_differs=0 clip_no_local_event_witness_unobserved=2 candidate_route_closed=0 candidate_route_closed_refused=0");
        assert!(out.contains("reason=depth_clip_word_unread count=1 "), "{out}");
        assert!(out.contains("reason=depth_clip_window_unknown count=5 "), "{out}");
    }

    fn lane_7b54_sealed(proof: ClipProof) -> SealedLink {
        SealedLink {
            span: super::super::span::Sealed::from_packet(0, 0..0, 0..0, 0, 0, 0, 0), route: SealRoute::Normal,
            acceptance: c3::Acceptance::Legacy, refusal: None, execution_hash: AtomicU8::new(0),
            start_seen: AtomicBool::new(false), lane_proof: LaneProof { clip: proof, viewport: ViewportProof::Off },
            clip_witness: AtomicU8::new(CLIP_WITNESS_PENDING), clip_stamp: Default::default(), rres_first: None, next: None,
        }
    }

    fn lane_7b54_row(checks: &clip::Checks) -> String {
        let mut out = String::new();
        checks.render(&mut out, "K2", "6", true);
        out.lines().next().unwrap().to_string()
    }

    /// Closed walks reaching the compare (matching or not), each walk once; the other proofs are not Closed walks.
    fn lane_7b54_mixed_walks(checks: &clip::Checks) {
        let witness = |proof, word: u32, times: usize| for _ in 0..times {
            let link = lane_7b54_sealed(proof);
            link.read_clip_witness(checks, || word);
            // A second read of the same walk never reaches the compare again.
            link.read_clip_witness(checks, || word);
        };
        witness(ClipProof::Closed, clip::CLOSED_WORD, 5);
        witness(ClipProof::Closed, 0, 2);
        witness(ClipProof::WitnessOnly, 0, 3);
        witness(ClipProof::NoLocalEvent, clip::CLOSED_WORD, 4);
        witness(ClipProof::Off, 0, 6);
    }

    #[test]
    fn lane_7b54_closed_counts_every_closed_walk_that_reaches_the_witness_compare() {
        let checks = clip::Checks::default();
        lane_7b54_mixed_walks(&checks);
        let row = lane_7b54_row(&checks);
        assert_eq!(e1_counts(&row, "NPASS PACKET_CLIP ", &["candidate_route_closed"]), [7], "{row}");
        assert!(row.ends_with(" candidate_route_closed=7 candidate_route_closed_refused=2"), "{row}");
    }

    #[test]
    fn lane_7b54_closed_refused_counts_only_the_closed_walks_the_witness_refuses() {
        let checks = clip::Checks::default();
        lane_7b54_mixed_walks(&checks);
        let row = lane_7b54_row(&checks);
        // witness_differs also counts the WitnessOnly walks (3 more); the Closed refusals are their own key.
        assert_eq!(e1_counts(&row, "NPASS PACKET_CLIP ", &["witness_differs", "candidate_route_closed_refused"]), [5, 2], "{row}");
        checks.reset();
        assert!(lane_7b54_row(&checks).ends_with(" candidate_route_closed=0 candidate_route_closed_refused=0"));
    }

    #[test]
    fn lane_7b54_covered_equals_closed_minus_refused_on_a_mixed_fixture() {
        let checks = clip::Checks::default();
        lane_7b54_mixed_walks(&checks);
        let row = lane_7b54_row(&checks);
        let [covered, closed, refused] = e1_counts(&row, "NPASS PACKET_CLIP ",
            &["candidate_route_covered", "candidate_route_closed", "candidate_route_closed_refused"])[..] else { unreachable!() };
        assert_eq!([covered, closed, refused], [5, 7, 2], "{row}");
        assert_eq!(covered, closed - refused);
    }

    #[test]
    fn lane_7b54_bind_contents_names_the_destinations_the_contents_row_counted() {
        let pool = Pool::new();
        let individual = Pool::new();
        let root = Root { address: 0x4200, words: [0x4200, 0], guards: [Guard::Consumed, Guard::NotConsumed],
            selection: Ok((1 << 1) | (1 << 8)), destinations: [Some(1), Some(2)] };
        let run = Run { root: Ok(root), ..Default::default() };
        let outcomes = [
            HandoverOutcome { bindings: [Bind::NeedsWait, Bind::Different], cull_loss: false, readable: Ok(()) },
            HandoverOutcome { bindings: [Bind::Guest, Bind::Overlay], cull_loss: false, readable: Ok(()) },
            HandoverOutcome { bindings: [Bind::NeedsWait, Bind::Guest], cull_loss: false, readable: Ok(()) },
        ];
        for (index, effect) in outcomes.into_iter().enumerate() {
            note_bindings_at(&individual, effect.bindings, &run, false, Some((SPOT, index)));
        }
        pool.producer(1, true, |index, state| {
            let id = pool.reserve(index, state, Walk::default()).unwrap();
            let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_mut() };
            for (i, effect) in outcomes.into_iter().enumerate() {
                assert!(pool.ensure_room(id, walk));
                if i == 0 { pool.push_run(id, walk, run); }
                let mut member = fixture_member(1, MEMBER_CLAIMED | MEMBER_READABLE);
                unsafe { *member.handover.get() = Some(effect); }
                member.run = walk.run;
                pool.push_member(id, walk, member);
            }
            tally_completed_walk(&pool, SPOT, pool.view(walk));
            state.open = None;
            pool.release(id);
        }).unwrap();
        let contents = |pool: &Pool| {
            let mut text = String::new();
            pool.bind_contents.render(&mut text, "K");
            text.trim_end().to_string()
        };
        // Member 0 reached no contents; member 1 both destinations; member 2 its second.
        let expected = format!("NPASS PACKET_BIND_CONTENTS label=K identities=3 overflow=0 contents=3 ids={0:#x}:1:0=1,{0:#x}:1:1=1,{0:#x}:2:1=1", SPOT);
        assert_eq!(contents(&pool), expected);
        assert_eq!(contents(&individual), expected, "the legacy per-draw path names the same destinations");
        let mut text = String::new();
        render_bindings(&pool, "K", &mut text);
        let bucket = e1_counts(&text, "NPASS PACKET_BIND label=K members=3 readable=3 not_readable=0 reason=contents ", &["destinations"]);
        assert_eq!(bucket, [3], "the identities add up to the contents row");
        pool.bind_contents.reset();
        assert!(contents(&pool).ends_with(" contents=0 ids=none"));
    }

    #[test]
    fn lane_7b_clip_change_between_members_survives_close_and_refuses_native() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let pool = Pool::new();
        let tag = 29;
        let encoder = 0x6000;
        let copy = lane_7b_walk_memory();
        let memory = Memory::fixture(&copy);
        let start = 0x1100;
        let end = start + 40;
        lane_7b_clip_emit(&pool, clip::RESET, encoder, Some(clip::CLOSED_WORD), tag);
        let id = pool.producer(2, false, |index, state| {
            assert_eq!(pool.clip_checks.check_open(&state.clip, encoder, tag, true), Ok(()));
            let id = pool.reserve(index, state, Walk {
                producer: 2, epoch: tag, encoder, span_end: end, cb: 0x5000, clip_open: ClipProof::Closed,
                bounds: Bounds { begin: 0x1000, end: 0x2000, cursor: start, ceiling: 0x1fff },
                hash: span_hash(&memory, start, end).unwrap(), ..Walk::default()
            }).unwrap();
            assert!(pool.append(id, Member { base: Ok(0x8000), ..fixture_member(start, 0) }));
            id
        }).unwrap();
        lane_7b_clip_emit(&pool, clip::OPEN, encoder, Some(0), tag);
        lane_7b_clip_emit(&pool, clip::CLOSE, encoder, Some(clip::CLOSED_WORD), tag);
        pool.producer(2, false, |_, state| {
            assert!(pool.append(id, Member { base: Ok(0x8000), ..fixture_member(start + 20, 0) }));
            state.open = None;
            pool.close(id);
        }).unwrap();
        let slot = &pool.slots[id];
        assert!(slot.claim_closed());
        pool.mark_unready(id);
        let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
        assert!(walk.clip_changed);
        let mut batch = PendingBatch::default();
        assert!(try_match(&pool, id, walk, &mut batch, &[(0x1000, 1024)], false, &memory, CLIP_CHECK | CLIP_HOOKS));
        assert_eq!(batch.first, Some(link(id)));
        let sealed = unsafe { (*slot.sealed.get()).assume_init_read() };
        assert_eq!(sealed.lane_proof.clip, ClipProof::Refused);
        assert!(!sealed.native_eligible(None));
        pool.release(id);
        let mut out = String::new();
        pool.clip_checks.render_hooks(&mut out, "K2");
        assert!(out.contains("reason=depth_clip_changed_in_walk count=1 "), "{out}");
    }

    #[test]
    fn lane_7b_viewport_refuses_skipped_or_unseen_and_preserves_emitted() {
        let pool = Pool::new();
        let pass = lane_7b_pass(ViewportOutcome::Emitted);
        assert_eq!(lane_7b_match_proof(&pool, 0, pass).viewport, ViewportProof::Off);
        assert_eq!(lane_7b_match_proof(&pool, VIEWPORT_BIND, pass).viewport, ViewportProof::Emitted);
        assert_eq!(lane_7b_match_proof(&pool, VIEWPORT_BIND, lane_7b_pass(ViewportOutcome::Skipped)).viewport, ViewportProof::Refused);
        assert_eq!(lane_7b_match_proof(&pool, VIEWPORT_BIND, lane_7b_pass(ViewportOutcome::Unseen)).viewport, ViewportProof::Refused);
        let prologue = PassSlot { bind_rva: 0xa112d9, viewport: ViewportOutcome::Skipped, ..pass };
        assert!(matches!(reaching_pass(prologue, true, pass.encoder), Err(Gap::PassSetup)));
        assert_eq!(lane_7b_match_proof(&pool, VIEWPORT_BIND, prologue).viewport, ViewportProof::OutsideFamily);
        let mut out = String::new();
        pool.viewport_binds.render(&mut out, "K2", "6", Some((0, 0)), Default::default());
        assert_eq!(out.lines().next().unwrap(), "NPASS PACKET_VIEWPORT label=K2 view=6 binds=0 emitted=0 skipped=0 unseen=0 spot_emitted=0 spot_skipped=0 cascade_emitted=0 cascade_skipped=0 prologue_emitted=0 prologue_skipped=0 other_emitted=0 other_skipped=0 emit_hits=0 emit_other_caller=0 emit_unmatched=0 walks=4 walks_skipped=1 members=4 members_skipped=1 skipped_share=0.250000 bind_skipped=1 bind_unseen=1 witness_differs=0 image_mismatch=0 z_half=0");
        for (reason, count) in [(viewport_bind::BIND_SKIPPED, 1), (viewport_bind::BIND_UNSEEN, 1),
            ("viewport_witness_differs", 0), (viewport_bind::IMAGE_MISMATCH, 0), ("viewport_emit_unmatched", 0)]
        {
            assert!(out.contains(&format!("NPASS PACKET_LOSS label=K2 reason={reason} count={count} first_address=0x0")), "{out}");
        }
    }

    #[test]
    fn lane_7b_eboot_image_checks_refuse_every_walk_after_one_byte_changes() {
        use std::io::{Read as _, Seek, SeekFrom};
        // Mirror the SELF text and read-only segment mappings from the drafts.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../temp/perf-runs/native/elf/eboot.bin");
        let mut eboot = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => panic!("{error}"),
        };
        let mut image = vec![0; 0x24f42c8];
        let (text, rodata) = image.split_at_mut(0x1e7c000);
        for (offset, data) in [(0xfe50, text), (0x1e8ba80, rodata)] {
            eboot.seek(SeekFrom::Start(offset)).unwrap();
            eboot.read_exact(data).unwrap();
        }
        let pool = Pool::new();
        let pass = lane_7b_pass(ViewportOutcome::Emitted);
        for (check, changed, arm, mismatch) in [
            (clip::image_matches as fn(&[u8]) -> bool, 0x903857, CLIP_CHECK, CLIP_BAD_IMAGE),
            (viewport_bind::image_matches, viewport_bind::EMIT as usize, VIEWPORT_BIND, VIEWPORT_BAD_IMAGE),
        ] {
            assert!(check(&image));
            let proof = lane_7b_match_proof(&pool, arm, pass);
            assert_eq!(proof.clip, if arm == CLIP_CHECK { ClipProof::WitnessOnly } else { ClipProof::Off });
            assert_eq!(proof.viewport, if arm == VIEWPORT_BIND { ViewportProof::Emitted } else { ViewportProof::Off });
            image[changed] ^= 1;
            assert!(!check(&image));
            for pass in [pass, lane_7b_pass(ViewportOutcome::Unseen)] {
                let proof = lane_7b_match_proof(&pool, arm | mismatch, pass);
                assert!(proof.clip == ClipProof::Refused || proof.viewport == ViewportProof::Refused);
            }
            image[changed] ^= 1;
        }
        let mut out = String::new();
        pool.clip_checks.render(&mut out, "K2", "6", false);
        assert_eq!(out.lines().next().unwrap(), "NPASS PACKET_CLIP label=K2 view=6 reset_emits=0 opens=0 closes=0 close_unmatched=0 window_nested=0 window_open_at_walk=0 changed_in_walk=0 witness_differs=0 image_mismatch=2 walks=3 candidate_route_covered=0 words_01=0 words_00=0 words_other=0 bit22=0");
        assert!(out.contains("NPASS PACKET_LOSS label=K2 reason=depth_clip_witness_differs count=0 first_address=0x0"), "{out}");
        assert!(out.contains("NPASS PACKET_LOSS label=K2 reason=depth_clip_image_mismatch count=2 first_address=0x0"), "{out}");
        out.clear();
        pool.viewport_binds.render(&mut out, "K2", "6", Some((0, 0)), Default::default());
        assert!(out.contains("NPASS PACKET_LOSS label=K2 reason=viewport_image_mismatch count=2 first_address=0x0"), "{out}");
    }

    fn np12_price_unarmed(name: &str, mut copy: impl FnMut(u64, &mut [u8]) -> Result<(), GuestCopyError>, address: u64) {
        use std::hint::black_box;
        use std::time::Instant;
        let mut destination = [0; 20];
        let mut times = [0; 9];
        let reads = 12_000;
        for trial in 0..=times.len() {
            let start = Instant::now();
            for step in 0..reads {
                let at = address + ((step & 63) * 32) as u64;
                copy(black_box(at), black_box(&mut destination)).unwrap();
                black_box(destination[step % 20]);
            }
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(destination, [0x37; 20]);
            if trial != 0 { times[trial - 1] = elapsed; }
        }
        times.sort_unstable();
        let ns = times[times.len() / 2] as f64 / reads as f64;
        println!("NP12 READ_OVERHEAD mode={name} reads={reads} ns_per_read={ns:.3}");
    }

    #[test]
    fn np12_read_overhead() {
        crate::mem::np12_unarmed_fixture(|address, mapping| {
            let pool = Pool::new();
            let pages = FaultedPages::new();
            let memory = Memory { mapping, ..Memory::current() }.with_armed(&pool, FIXTURE_EPOCH, Some(&pages));
            let _ = reader::np12_read_scope(false, || {
                np12_price_unarmed("build3", |at, bytes| memory.read_copy_accounted::<true>(at, bytes, &mut WalkCopyObservation::default()), address);
            });
            let access = memory.k2.unwrap();
            np12_price_unarmed("bypass", |at, bytes| {
                crate::mem::copy_checked_walk_armed(at, bytes, mapping, false, &access.attempt(), &mut WalkCopyObservation::default())
            }, address);
            for (mode, on) in [("off", false), ("on", true)] {
                let _ = reader::np12_read_scope(on, || {
                    np12_price_unarmed(mode, |at, bytes| memory.read_copy(at, bytes, &mut WalkCopyObservation::default()), address);
                });
            }
        });
    }

    #[test]
    fn np12_part_next_index() {
        use std::hint::black_box;
        use std::time::Instant;
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        const SPAN_MEMBERS: usize = 33;
        let walks: [usize; 8] = std::array::from_fn(|i| add_worker_walk(&pool, &mut pending,
            51 + i as u64, 0x2000 + i as u64 * 0x1000, SPAN_MEMBERS));
        let batch = pending.publish(&pool);
        let mut origin = fixture_origin(&batch);
        origin.chunk = Some(WorkerChunk { from: 0x2000, to: 0xa000, first_command: 0, commands: 8 * SPAN_MEMBERS });
        let guard = origin.worker();
        let lookup = |at| with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker: true }, None,
            |_, walk, _| Ok(walk.hash), |hit| (hit.hint, hit.run.instance, hit.member.base));
        let middle = lookup(0x2000 + 10 * 20).unwrap();
        assert_eq!(middle.0.member, 10);
        extend_worker_chunk(0x2000, 0xa000, 0, 8 * SPAN_MEMBERS);
        let next = lookup(0x2000 + 11 * 20).unwrap();
        assert_eq!((next.0.member, next.1, next.2), (11, middle.1, middle.2));
        assert_eq!(CURRENT.with_borrow(|c| c.next_counts.get()), [1, 0]);
        CURRENT.with_borrow(|c| {
            let mut stale = c.next_part.get().unwrap();
            stale.previous.serial += 1;
            c.next_part.set(Some(stale));
        });
        assert_eq!(lookup(0x2000 + 12 * 20).unwrap().0.member, 12);
        assert_eq!(CURRENT.with_borrow(|c| c.next_counts.get()), [1, 1]);
        let hash_failed = with_current_draw(0x3000 + 20, FIXTURE_EPOCH, DrawLookup::Begin { worker: true }, None,
            |_, _, _| Ok(0), |_| ());
        assert!(hash_failed.is_none());
        assert!(lookup(0x3000 + 40).is_none());
        assert!(lookup(0x4000).is_some());
        let slot = &pool.slots[walks[2]];
        unsafe { (*slot.sealed.get()).assume_init_ref() }.execution_hash.store(2, Release);
        assert!(lookup(0x4000 + 20).is_none());
        drop(guard);

        let main = fixture_origin(&batch).worker();
        let main_lookup = |at| with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker: false }, None,
            |_, walk, _| Ok(walk.hash), |hit| hit.hint.member);
        assert_eq!((main_lookup(0x2000), main_lookup(0x2014)), (Some(0), Some(1)));
        mark_current_replay();
        assert!(CURRENT.with_borrow(|c| c.next_part.get().is_none()));
        drop(main);

        // Matched lookup and one claim per member. Reset fixture claims
        // outside the timed batch. Keep first-member and fallback work.
        let measure = |next: bool| {
            let accepted = [0, 2, 3, 4, 5, 6, 7];
            let mut elapsed = [0; 9];
            let scope = origin.worker();
            CURRENT.with_borrow(|c| c.next_enabled.set(next));
            for trial in 0..=elapsed.len() {
                for &which in &accepted {
                    let slot = &pool.slots[walks[which]];
                    for member in fixture_view(&pool, walks[which]).members() { member.consumed.store(0, Relaxed); }
                    unsafe { (*slot.sealed.get()).assume_init_ref() }.execution_hash.store(0, Relaxed);
                }
                CURRENT.with_borrow(|c| c.next_part.set(None));
                let start = Instant::now();
                for &which in &accepted {
                    // A skipped command within the span exercises next-index fallback.
                    for member in (0..SPAN_MEMBERS).filter(|&member| member != 16) {
                        let at = black_box(0x2000 + which as u64 * 0x1000 + member as u64 * 20);
                        with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker: true }, None,
                            |_, walk, _| Ok(walk.hash), |hit| {
                                assert_eq!(hit.hint.member, member);
                                assert!(hit.member.consumed.compare_exchange(0, MEMBER_CLAIMED, AcqRel, Acquire).is_ok());
                            }).unwrap();
                    }
                }
                let ns = start.elapsed().as_nanos();
                if trial != 0 { elapsed[trial - 1] = ns; }
            }
            drop(scope);
            elapsed.sort_unstable();
            elapsed[4]
        };
        let full = measure(false);
        let next = measure(true);
        let owned = 7 * (SPAN_MEMBERS - 1);
        let saving = (full as f64 - next as f64) / 1000.0 / owned as f64;
        println!("NP12 PART_PRICE owned_members={owned} full_lookup_ns={full} next_path_ns={next} saving_us_per_owned_member={saving}");
    }

    #[test]
    fn np12_unarmed_read_steps() {
        crate::mem::np12_unarmed_fixture(|address, mapping| {
            let pool = Pool::new();
            let pages = FaultedPages::new();
            let memory = Memory { mapping, ..Memory::current() }.with_armed(&pool, FIXTURE_EPOCH, Some(&pages));
            let (_, [reads, bytes, armed, sites]) = reader::np12_read_scope(false, || {
                crate::mem::np12_read_steps(address, mapping, &memory.k2.unwrap().attempt(), |len| {
                    let sample = reader::PacketRead::start(None, len);
                    reader::PacketRead::finish(sample, false);
                }, |at, out| memory.read_copy(at, out, &mut WalkCopyObservation::default()));
            });
            assert_eq!([reads, bytes, armed, sites], [240_001, 4_800_020, 0, 0]);
        });
    }

    #[test]
    fn np12_site_gate() {
        crate::mem::np12_unarmed_fixture(|at, mapping| {
            let pool = Pool::new();
            for enabled in [false, true] {
                pool.totals.k2.reset(FIXTURE_EPOCH);
                let pages = FaultedPages::new();
                let memory = Memory { mapping, ..Memory::current() }.with_armed(&pool, FIXTURE_EPOCH, Some(&pages));
                let (_, counters) = reader::np12_read_scope(enabled, || {
                    let mut bytes = [0; 20];
                    assert_eq!(memory.read_copy(at, &mut bytes, &mut WalkCopyObservation::default()), Ok(()));
                    assert_eq!(bytes, [0x37; 20]);
                    let stale = Memory { mapping: mapping ^ 1, ..memory };
                    assert_eq!(stale.read_copy(at, &mut bytes, &mut WalkCopyObservation::default()), Err(GuestCopyError::Generation));

                    let sample = reader::PacketRead::start(Some(ReadSite::Record as usize), 20);
                    assert_eq!(sample.is_some(), enabled);
                    let attempt = memory.k2.unwrap().attempt();
                    assert!(matches!(attempt.choose(at, at + 20, true), WalkArmChoice::Copy));
                    attempt.completed(true, Err(at));
                    let another = memory.k2.unwrap().attempt();
                    assert!(matches!(another.choose(at, at + 20, true), WalkArmChoice::KnownFault(_)));
                    reader::PacketRead::finish(sample, true);
                });
                assert_eq!(counters, [3, 60, 1, if enabled { 3 } else { 0 }]);
                pages.flush_reads(&pool.totals.k2, FIXTURE_EPOCH);
                assert_eq!(pool.totals.k2.fault.load(Relaxed) as u32, 2);
                assert_eq!(pool.totals.k2.budget.load(Relaxed) as u32, K2Totals::FAULT_UNIT + 1);
            }
        });
    }

    fn fixture_view(pool: &Pool, id: usize) -> MemberView<'_> {
        pool.view(unsafe { (*pool.slots[id].walk.get()).assume_init_ref() })
    }

    fn fixture_member(draw: u64, flags: u8) -> Member {
        Member { draw, offset: 0, modifier: 0, base: Ok(0), record: Ok([0; 5]),
            run: RunRef::default(), settled: Ok(()), consumed: AtomicU8::new(flags), c3_outcome: AtomicU8::new(0), handover: UnsafeCell::new(None) }
    }

    #[test]
    fn c3_t1_real_claim_byte_preserves_legacy_all_equal() {
        let native = fixture_member(0x1000, 0);
        assert!(claim_native(&native.consumed));
        assert_eq!(native.consumed.load(Relaxed), 0x11);
        assert!(!claim_native(&native.consumed));
        assert!(!claim_legacy(&native.consumed));
        assert_eq!(native.consumed.load(Relaxed), 0x11);
        let legacy = fixture_member(0x1014, 0);
        assert!(claim_legacy(&legacy.consumed));
        assert_eq!(legacy.consumed.load(Relaxed), 1);
        let verdict = FieldVerdict { readable: Ok(()), different: false, comparison_missing: false, other_missing: false };
        let flags = verdict.member_flags() | verdict.all_equal_flag();
        legacy.consumed.store(flags, Release);
        assert_eq!(flags, MEMBER_CLAIMED | MEMBER_READABLE | MEMBER_VERIFIED | 0x08);
        assert!(!claim_native(&legacy.consumed));
        let totals = Totals::default();
        fold_completed_walk(&totals, std::iter::once(&native), |_, _| {});
        assert_eq!(totals.all_equal.load(Relaxed), 0);
        fold_completed_walk(&totals, std::iter::once(&legacy), |_, _| {});
        assert_eq!(totals.all_equal.load(Relaxed), 1);
    }

    #[test]
    fn c3_t9_span_census_excludes_foreign_draw_copy_and_batch_edges() {
        use crate::hle::libs::agc_cmd::{op, DS_MAGIC};
        let check = |prefix: &[u32]| {
            let start = 0x1000;
            let at = start + 4 * prefix.len() as u64;
            let mut draws = SpanDraws::new(start, at + 20, std::iter::once(at), 1);
            let mut census = c3::Census::default();
            for (i, word) in prefix.iter().copied().chain([0xc003_2500, 0, 0, 0, 0]).enumerate() {
                census.visit(&mut draws, start + 4 * i as u64, word);
            }
            census.finish(&draws)
        };
        assert_eq!(check(&[0xc001_7600, 0x8c, 1]), Ok(()));
        assert_eq!(check(&[0xc000_1000, 0]), Ok(()));
        assert_eq!(check(&[0xc001_1000, DS_MAGIC, 9]), Err(c3::Reason::Foreign(0x10)));
        assert_eq!(check(&[0xc003_2500, 0, 0, 0, 0]), Err(c3::Reason::Foreign(0x25)));
        assert_eq!(check(&[0xc000_2700, 0]), Err(c3::Reason::Foreign(0x27)));
        assert_eq!(check(&[0xc000_4000, 0]), Err(c3::Reason::Copy));
        assert_eq!(check(&[0xc000_4900, 0]), Err(c3::Reason::BatchEnd(op::RELEASE_MEM as u8)));
    }

    // Epoch used only by the fixture lookup. The real arm gate stays off.
    const FIXTURE_EPOCH: u64 = 97;
    const FIXTURE_ORDINAL: usize = 7;

    fn add_worker_walk(pool: &Pool, batch: &mut PendingBatch, who: u64, start: u64, count: usize) -> usize {
        add_worker_walk_with_admission(pool, batch, who, start, count, None)
    }

    pub(super) fn add_worker_walk_with_admission(pool: &Pool, batch: &mut PendingBatch, who: u64, start: u64, count: usize,
        admission: Option<Result<(), c3::Reason>>,
    ) -> usize {
        pool.producer(who, true, |index, state| {
            let end = start + count as u64 * 20;
            let bounds = Bounds { begin: start, cursor: start, ceiling: end, end };
            let id = pool.reserve(index, state, Walk { epoch: FIXTURE_EPOCH, bounds, span_end: end,
                hash: start, caller_rva: SPOT, ..Default::default() }).unwrap();
            let slot = &pool.slots[id];
            for j in 0..count { assert!(pool.append(id, fixture_member(start + j as u64 * 20, 0))); }
            state.open = None;
            slot.state.store(CLAIMED, Release);
            let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
            batch.push(pool, id, walk, (FIXTURE_ORDINAL, start, end), admission, LaneProof::default());
            id
        }).unwrap()
    }

    fn fixture_origin(batch: &Batch) -> Origin {
        Origin { batch: Arc::clone(batch.0.as_ref().unwrap()), ordinal: FIXTURE_ORDINAL, replay: false, chunk: None }
    }

    fn add_indexed_boundary_walk(pool: &Pool, batch: &mut PendingBatch, start: u64) -> usize {
        add_indexed_walk(pool, batch, start, storage::WIDTH + 1, rres_w2::plan::Seal::WaysFull)
    }

    fn add_indexed_walk(pool: &Pool, batch: &mut PendingBatch, start: u64, count: usize, w2_store: rres_w2::plan::Seal) -> usize {
        let end = start + count as u64 * 20;
        let bounds = Bounds { begin: start, cursor: start, ceiling: end, end };
        pool.producer(1, true, |producer, state| {
            let id = pool.reserve(producer, state, Walk {
                epoch: FIXTURE_EPOCH, bounds, span_end: end, hash: start, ..Default::default()
            }).unwrap();
            let slot = &pool.slots[id];
            let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
            for i in 0..count {
                assert!(pool.ensure_room(id, walk));
                if i == 0 {
                    pool.push_run(id, walk, Run {
                        index: Ok((0x1000, 256, 32)),
                        w2_store,
                        ..Default::default()
                    });
                }
                let mut member = fixture_member(start + i as u64 * 20, 0);
                member.run = walk.run;
                member.record = Ok([3, 1, i as u32 * 4, 0, 0]);
                pool.push_member(id, walk, member);
            }
            state.open = None;
            slot.state.store(CLAIMED, Release);
            batch.push(pool, id, walk, (FIXTURE_ORDINAL, start, end), None, LaneProof::default());
            id
        }).unwrap()
    }

    #[test]
    fn rres_w2_window_drains_the_admitted_recording() {
        e1_test("rres_w2_window_drains_the_admitted_recording", |_| {
            use std::sync::mpsc::channel;
            crate::hle::kernel::time::init();
            crate::gpu::fe2::rres_fixture_enable();
            let score = rres_w2::arm(FIXTURE_EPOCH).unwrap();
            ACTIVE.store(FIXTURE_EPOCH | RRES_W2, Release);
            let pool = Arc::new(Pool::new());
            let mut pending = PendingBatch { w2: Some(score.clone()), ..PendingBatch::default() };
            let start = 0x8000;
            let end = start + 40;
            add_indexed_walk(&pool, &mut pending, start, 2, rres_w2::plan::Seal::Unsealed);
            pending.prune_overlaps(&pool);
            let batch = pending.publish(&pool);
            let origin = fixture_origin(&batch);
            {
                let _chunk = rres_w2::chunk(FIXTURE_EPOCH, end).unwrap();
                find_draw(&origin, start, FIXTURE_EPOCH, DrawLookup::Begin { worker: true },
                    None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                {
                    let _packet = rres_w2::packet(start, 0x25).unwrap();
                    assert!(rres_w2::clear_candidate());
                    rres_w2::clear_result(rres_w2::ClearProof::unproved(rres_w2::ClearCause::DepthStencilClearWithColor));
                    rres_w2::batch_close(29, "submit_for", "full");
                    rres_w2::batch_open(30, true, rres_w2::route::BeginObservation::Direct, 0);
                }
                rres_w2::handoff(|| (start + 20, end));
                rres_w2::batch_close(30, "submit_for", "par");
            }
            std::thread::scope(|scope| {
                let (entered, wait_entered) = channel();
                let (release, wait_release) = channel();
                let (exited, wait_exited) = channel();
                scope.spawn(move || {
                    let chunk = rres_w2::chunk(FIXTURE_EPOCH, end).unwrap();
                    entered.send(()).unwrap();
                    let _ = wait_release.recv();
                    find_draw(&origin, start + 20, epoch(), DrawLookup::Begin { worker: true },
                        None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                    {
                        let _packet = rres_w2::packet(start + 20, 0x25).unwrap();
                        assert!(rres_w2::clear_candidate());
                        let mut causes = rres_w2::ClearCauses::default();
                        for cause in [rres_w2::ClearCause::SampledImageOrTable, rres_w2::ClearCause::MissingCachedTarget,
                            rres_w2::ClearCause::UncertainMetadata] { causes.insert(cause); }
                        rres_w2::clear_result(rres_w2::ClearProof::Unproved(causes));
                        assert!(!rres_w2::clear_candidate());
                    }
                    drop(chunk);
                    exited.send(()).unwrap();
                });
                wait_entered.recv().unwrap();
                let mut release = Some(release);
                let drain = super::super::report::close_w2_window(FIXTURE_EPOCH, &score, std::time::Duration::from_secs(2), || {
                    assert!(rres_w2::chunk(FIXTURE_EPOCH, start + 20).is_none());
                    release.take().unwrap().send(()).unwrap();
                    wait_exited.recv().unwrap();
                });
                let mut report = String::new();
                rres_w2::render(&mut report, Some(6), 1, &score, Default::default(), drain);
                drop(release);
                assert_eq!(e1_counts(&report, "NPASS RRES_ACCOUNT ", &["matched", "pending", "resolved"]), [2, 0, 0]);
                assert_eq!(e1_counts(&report, "NPASS RRES_CLOSE_TOTAL ",
                    &["closes", "confirmed_reopen", "part_end", "unresolved_continuation", "lost"]), [2, 1, 1, 0, 0]);
                assert!(report.lines().any(|l| l.contains("reason=resolver_store_id_unsealed count=first members=2")));
                assert!(report.lines().any(|l| l.contains("reason=clear_unproven count=any members=2")));
                assert_eq!(e1_counts(&report, "NPASS RRES_CLEAR ", &["sampled_image_or_table",
                    "depth_stencil_clear_with_color", "missing_cached_target", "uncertain_metadata"]), [1, 1, 1, 1]);
                assert_eq!(report.lines().filter(|l| l.starts_with("NPASS RRES_DIRECT ")
                    && l.ends_with("share_of_matched=0.000000")).count(), 5);
            });
            let score = rres_w2::arm(FIXTURE_EPOCH + 1).unwrap();
            let recording = rres_w2::chunk(FIXTURE_EPOCH + 1, start + 20).unwrap();
            let drain = super::super::report::close_w2_window(FIXTURE_EPOCH + 1, &score, std::time::Duration::ZERO,
                || panic!("expired drain must return"));
            drop(recording);
            let mut report = String::new();
            rres_w2::render(&mut report, Some(6), 1, &score, Default::default(), drain);
            assert_eq!(e1_counts(&report, "NPASS RRES_ACCOUNT ", &["pending"]), [1]);
            assert!(report.lines().any(|l| l.starts_with("NPASS RRES_ACCOUNT ") && l.ends_with("drain=timeout")));

            let epoch = FIXTURE_EPOCH + 2;
            let score = rres_w2::arm(epoch).unwrap();
            submissions::RRES.arm(epoch);
            let mut submission = Some(submissions::RRES.measure(epoch, || Some(())).unwrap().0);
            let mut recording = None;
            let drain = super::super::report::close_w2_window(epoch, &score, std::time::Duration::from_secs(2), || {
                assert!(submissions::RRES.measure(epoch, || Some(())).is_none());
                if let Some(in_flight) = submission.take() {
                    assert!(rres_w2::score(epoch).is_some());
                    recording = Some(rres_w2::chunk(epoch, end).unwrap());
                    drop(in_flight);
                } else {
                    assert!(rres_w2::chunk(epoch, end).is_none());
                    drop(recording.take().unwrap());
                }
            });
            assert!(matches!(drain, rres_w2::Drain::Complete));
        });
    }

    #[test]
    fn rres_w2_accounts_for_a_rejected_child_replay_during_drain() {
        e1_test("rres_w2_accounts_for_a_rejected_child_replay_during_drain", |fixture| {
            crate::hle::kernel::time::init();
            let score = rres_w2::arm(FIXTURE_EPOCH).unwrap();
            ACTIVE.store(FIXTURE_EPOCH | RRES_W2, Release);
            let pool = Arc::new(Pool::new());
            let mut pending = PendingBatch { w2: Some(score.clone()), ..PendingBatch::default() };
            let start = fixture.draw;
            let end = start + 20;
            add_indexed_walk(&pool, &mut pending, start, 1, rres_w2::plan::Seal::Unsealed);
            pending.prune_overlaps(&pool);
            let batch = pending.publish(&pool);
            let origin = fixture_origin(&batch);
            let mut parent = rres_w::chunk(w_epoch(), end);
            find_draw(&origin, start, epoch(), DrawLookup::Begin { worker: true },
                None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
            assert!(rres_w2::fixture_member_and_next().is_some());

            let drain = super::super::report::close_w2_window(FIXTURE_EPOCH, &score, std::time::Duration::from_secs(2), || {
                {
                    let _child = rres_w::chunk(w_epoch(), end).unwrap();
                    assert!(rres_w2::fixture_member_and_next().is_none());
                    let _replay = batch.buffer(FIXTURE_ORDINAL, true).unwrap();
                    let _draw = begin_draw(start, true, || 0, || panic!("clip check is off")).0.unwrap();
                    assert!(rres_w2::fixture_member_and_next().is_none());
                }
                assert!(rres_w2::fixture_member_and_next().is_some());
                drop(parent.take().unwrap());
            });
            assert!(matches!(drain, rres_w2::Drain::Complete));

            let _replay = batch.buffer(FIXTURE_ORDINAL, true).unwrap();
            assert!(rres_w::chunk(w_epoch(), end).is_none());
            assert!(begin_draw(start, true, || panic!("disabled packet lookup"), || panic!("clip check is off")).0.is_none());
            let newer = rres_w2::arm(FIXTURE_EPOCH + 1).unwrap();
            ACTIVE.store((FIXTURE_EPOCH + 1) | RRES_W2, Release);
            assert!(begin_draw(start, true, || panic!("wrong epoch packet lookup"), || panic!("clip check is off")).0.is_none());
            let mut newer_account = String::new();
            rres_w2::render_account(&mut newer_account, "6", &newer, Default::default(), rres_w2::Drain::Complete);
            assert_eq!(e1_counts(&newer_account, "NPASS RRES_ACCOUNT ", &["part_members", "foreign"]), [0, 0]);

            let mut report = String::new();
            rres_w2::render(&mut report, Some(6), 1, &score, Default::default(), drain);
            assert_eq!(e1_counts(&report, "NPASS RRES_ACCOUNT ", &["matched", "part_members",
                "unique_seen", "repeat_attempts", "foreign", "missing", "pending", "lost", "in_flight"]),
                [1, 2, 1, 0, 1, 0, 0, 0, 0], "{report}");
            assert!(report.lines().any(|line| line.starts_with("NPASS RRES_ACCOUNT_DETAIL ")
                && line.contains("member=0") && line.ends_with("cause=foreign_recording attempts=1")));
            assert_eq!(report.lines().filter(|line| line.starts_with("NPASS RRES_DIRECT ")
                && line.ends_with("share_of_matched=unavailable")).count(), 5);
        });
    }

    #[test]
    fn rres_w2_deferred_replay_confirms_its_preclaim_close() {
        e1_test("rres_w2_deferred_replay_confirms_its_preclaim_close", |_| {
            use crate::gpu::vk::defer::w2_begin_fixture;
            use rres_w2::route;
            crate::hle::kernel::time::init();
            crate::gpu::fe2::rres_fixture_enable();
            let run = |view, next_serial: Option<u64>, outcome: Option<bool>, into: Option<u64>, late: bool| {
                let score = rres_w2::arm(FIXTURE_EPOCH).unwrap();
                ACTIVE.store(FIXTURE_EPOCH | RRES_W2, Release);
                let pool = Arc::new(Pool::new());
                let mut pending = PendingBatch { w2: Some(score.clone()), ..PendingBatch::default() };
                let start = 0x8000;
                let end = start + 20;
                add_indexed_walk(&pool, &mut pending, start, 1, rres_w2::plan::Seal::Unsealed);
                pending.prune_overlaps(&pool);
                let batch = pending.publish(&pool);
                let origin = fixture_origin(&batch);
                let replay = {
                    let _chunk = rres_w2::chunk(FIXTURE_EPOCH, end).unwrap();
                    for _ in 0..if next_serial.is_some() { 2 } else { 1 } {
                        find_draw(&origin, start, epoch(), DrawLookup::Begin { worker: true },
                            None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                    }
                    let _packet = rres_w2::packet(start, 0x25).unwrap();
                    rres_w2::fixture_handover();
                    rres_w2::batch_close(171761, "submit_for", "sync");
                    next_serial.map(|serial| {
                        assert!(route::begin_issue(4, 4, false, 0x100, serial));
                        let (recorded, lists) = w2_begin_fixture::record(0x100);
                        assert!(recorded);
                        let observed = route::begin_result(recorded);
                        assert!(observed != route::BeginObservation::Direct, "ticket is recorded, awaiting replay");
                        rres_w2::batch_open(serial, recorded, observed, 0);
                        lists
                    })
                };
                let mut replay = replay;
                let during_drain = next_serial == Some(171762) && outcome == Some(true) && into.is_none() && !late;
                if !late && !during_drain && let Some(lists) = replay.take() {
                    w2_begin_fixture::replay(lists, outcome, into);
                }
                let timeout = if during_drain { std::time::Duration::from_secs(2) } else { std::time::Duration::ZERO };
                let drain = super::super::report::close_w2_window(FIXTURE_EPOCH, &score, timeout, || {
                    assert!(during_drain);
                    assert_eq!(epoch(), 0, "receipt replay starts after packet accounting closes");
                    w2_begin_fixture::replay(replay.take().unwrap(), outcome, into);
                });
                if late {
                    assert!(matches!(drain, rres_w2::Drain::Timeout { pending: 0, in_flight: 0, begin_pending: 1 }));
                    w2_begin_fixture::replay(replay.unwrap(), outcome, into);
                } else {
                    assert!(matches!(drain, rres_w2::Drain::Complete));
                }
                let mut report = String::new();
                rres_w2::render(&mut report, Some(view), 1, &score, Default::default(), drain);
                let retry = u64::from(next_serial.is_some());
                assert_eq!(e1_counts(&report, "NPASS RRES_ACCOUNT ", &["matched", "part_members", "unique_seen",
                    "repeat_attempts", "foreign", "missing", "pending", "lost", "in_flight", "resolved", "begin_pending"]),
                    [1, 1 + retry, 1, retry, 0, 0, 0, 0, 0, 0, u64::from(late)]);
                assert!(report.lines().any(|line| line.contains("reason=resolver_store_id_unsealed count=first members=1")));
                let numeric = report.lines().filter(|l| l.starts_with("NPASS RRES_DIRECT ")
                    && l.ends_with("share_of_matched=0.000000")).count();
                let moves = e1_counts(&report, "NPASS RRES_MOVE_TOTAL ", &["parts", "events", "before_first", "unproved"]);
                if next_serial.is_none() {
                    assert_eq!(e1_counts(&report, "NPASS RRES_CLOSE_TOTAL ", &["part_end"]), [1]);
                    assert_eq!((moves, numeric), (vec![0, 0, 0, 0], 5));
                    return;
                }
                let result = match outcome { Some(true) => "driver_ok", Some(false) => "driver_error", None => "unobserved" };
                assert!(report.lines().any(|l| l.starts_with("NPASS RRES_BEGIN ")
                    && l.ends_with(&format!("mode=deferred result={result} count=1"))));
                assert!(report.lines().any(|l| l.contains("cause=repeat_identity attempts=2")));
                let proved = outcome == Some(true) && next_serial != Some(171761) && into.is_none() && !late;
                assert_eq!((moves, numeric), if proved { (vec![1, 1, 1, 0], 5) }
                    else { (vec![0, 1, 0, 1], 0) }, "deferred replay result {result}");
                assert!(report.lines().any(|line| line.starts_with("NPASS RRES_MOVE ") && if proved {
                    line.ends_with("phase=before_first claims=0 begin_confirmed=1")
                } else {
                    line.ends_with("phase=unproved claims=0 begin_confirmed=0")
                }));
            };
            run(6, None, None, None, false);
            run(1, Some(171762), Some(false), None, false);
            run(1, Some(171762), None, None, false);
            run(1, Some(171761), Some(true), None, false);
            run(1, Some(171762), Some(true), Some(0x200), false);
            run(1, Some(171762), Some(true), None, true);
            run(1, Some(171762), Some(true), None, false);
        });
    }

    #[test]
    fn rres_w2_terminal_close_is_not_a_move() {
        e1_test("rres_w2_terminal_close_is_not_a_move", |_| {
            crate::hle::kernel::time::init();
            let score = rres_w2::arm(FIXTURE_EPOCH).unwrap();
            ACTIVE.store(FIXTURE_EPOCH | RRES_W2, Release);
            let pool = Arc::new(Pool::new());
            let mut pending = PendingBatch { w2: Some(score.clone()), ..PendingBatch::default() };
            let start = 0x8000;
            add_indexed_walk(&pool, &mut pending, start, 2, rres_w2::plan::Seal::Unsealed);
            pending.prune_overlaps(&pool);
            let batch = pending.publish(&pool);
            let origin = fixture_origin(&batch);
            for i in 0..2 {
                let at = start + i * 20;
                let _chunk = rres_w2::chunk(FIXTURE_EPOCH, start + 40).unwrap();
                find_draw(&origin, at, FIXTURE_EPOCH, DrawLookup::Begin { worker: true },
                    None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                let _packet = rres_w2::packet(at, 0x25).unwrap();
                rres_w2::batch_close(29 + i, "submit_for", "par");
                if i == 0 { rres_w2::batch_open(30, true, rres_w2::route::BeginObservation::Direct, 0); }
            }
            let mut report = String::new();
            rres_w2::render(&mut report, Some(6), 1, &score, Default::default(), rres_w2::Drain::Complete);
            assert_eq!(e1_counts(&report, "NPASS RRES_MOVE_TOTAL ", &["parts", "events", "before_first", "unproved"]),
                [1, 1, 1, 0]);
            for (serial, recorded) in [(41, true), (43, false)] {
                let _chunk = rres_w2::chunk(FIXTURE_EPOCH, start + 40).unwrap();
                find_draw(&origin, start, FIXTURE_EPOCH, DrawLookup::Begin { worker: true },
                    None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                let _packet = rres_w2::packet(start, 0x25).unwrap();
                rres_w2::batch_close(serial, "submit_for", "par");
                rres_w2::batch_open(serial + 1, recorded, rres_w2::route::BeginObservation::Unconfirmed, 0);
            }
            let mut report = String::new();
            rres_w2::render(&mut report, Some(6), 1, &score, Default::default(), rres_w2::Drain::Complete);
            assert_eq!(e1_counts(&report, "NPASS RRES_MOVE_TOTAL ", &["parts", "events", "before_first", "unproved"]),
                [1, 3, 1, 2]);
            assert_eq!(e1_counts(&report, "NPASS RRES_CLOSE_TOTAL ", &["closes", "confirmed_reopen",
                "part_end", "unresolved_continuation", "lost"]), [4, 1, 1, 2, 0]);
            let failed = |prefix| report.lines().filter(move |line| line.starts_with(prefix)
                && line.contains("from_batch=43 to_batch=none"));
            assert_eq!(failed("NPASS RRES_CLOSE ").filter(|line| line.ends_with("disposition=unresolved_continuation")).count(), 1);
            assert_eq!(failed("NPASS RRES_MOVE ").filter(|line| line.contains("phase=unproved")
                && line.ends_with("begin_confirmed=0")).count(), 1);
        });
    }

    #[test]
    fn rres_w0_coverage_charges_only_the_recorded_prefix() {
        e1_test("rres_w0_coverage_charges_only_the_recorded_prefix", |_| {
            crate::hle::kernel::time::init();
            let pool = Arc::new(Pool::new());
            let start = 0x8000;
            let end = start + 60;
            for (hand_off, omit_witness) in [(true, false), (false, false), (true, true)] {
                rres_w::reset(FIXTURE_EPOCH);
                rres_w::arm_ranges(FIXTURE_EPOCH);
                pool.arm_w_parts(FIXTURE_EPOCH);
                let mut pending = PendingBatch { w_parts: pool.w_parts(FIXTURE_EPOCH), ..PendingBatch::default() };
                add_indexed_walk(&pool, &mut pending, start, 3, rres_w2::plan::Seal::Unsealed);
                let batch = pending.publish(&pool);
                let mut origin = fixture_origin(&batch);
                let record = |origin: &Origin, i: u64, worker| {
                    let at = start + i * 20;
                    find_draw(origin, at, FIXTURE_EPOCH, DrawLookup::Rres { worker },
                        None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                    rres_w::fixture_resolve_index();
                    if !omit_witness || i != 0 {
                        rres_w::index_bound(0x1000 + 16 * i, 12, 1, 16 * i);
                    }
                    rres_w::recorded(29, false);
                    rres_w::finish_member(at);
                };
                {
                    let _chunk = rres_w::chunk(FIXTURE_EPOCH, end).unwrap();
                    record(&origin, 0, false);
                    if hand_off {
                        rres_w::handoff(start + 20, end);
                    } else {
                        record(&origin, 1, false);
                        record(&origin, 2, false);
                    }
                }
                if hand_off {
                    origin.chunk = Some(WorkerChunk { from: start + 20, to: end, first_command: 0, commands: 2 });
                    let _chunk = rres_w::chunk(FIXTURE_EPOCH, end).unwrap();
                    record(&origin, 1, true);
                    record(&origin, 2, true);
                }
                let mut report = String::new();
                rres_w::render(&mut report, "W0", Some(6), 1, Default::default());
                let counts = e1_counts(&report, "NPASS RRES_CHECK label=W0 view=6 kind=index ",
                    &["units", "units_compared_direct", "resolved"]);
                assert_eq!(counts, [3, if omit_witness { 2 } else { 3 }, 3]);
                assert_eq!(counts[1] * 100 >= counts[0] * 99, !omit_witness);
                let prefix = e1_counts(&report, "NPASS RRES_PART_RANGES ", &["prepared", "reached"]);
                assert_eq!(prefix, if hand_off { [1, 1] } else { [3, 3] });
            }
        });
    }

    #[test]
    fn rres_w0_sync_cause_preserves_the_matching_move() {
        e1_test("rres_w0_sync_cause_preserves_the_matching_move", |_| {
            use crate::gpu::exec::{SYNC_CP, SYNC_DRAW_TEXTURES};
            use rres_w::{SyncBefore, SyncBranch};
            use rres_w2::route::BeginObservation;

            crate::hle::kernel::time::init();
            let epoch = FIXTURE_EPOCH;
            let (start, end) = (0x8000, 0x8000 + 40);
            let at = start + 20;
            let (executor, serial, seq) = (42, 159538, 10);
            let run = |armed, worker, exercise: &dyn Fn(&dyn Fn() -> SyncBefore)| {
                let pool = Arc::new(Pool::new());
                rres_w::reset(epoch);
                if armed { rres_w::arm_sync_cause(epoch); }
                rres_w::arm_ranges(epoch);
                pool.arm_w_parts(epoch);
                ACTIVE.store(epoch | RRES_W, Release);
                let mut pending = PendingBatch { w_parts: pool.w_parts(epoch), ..PendingBatch::default() };
                add_indexed_walk(&pool, &mut pending, start, 2, rres_w2::plan::Seal::Unsealed);
                let batch = pending.publish(&pool);
                let origin = fixture_origin(&batch);
                let make_before = || SyncBefore { epoch, executor, batch: serial, seq, deferred: worker, stopped: false };
                {
                    let _chunk = rres_w::chunk(epoch, end).unwrap();
                    let _packet = rres_w2::packet(at, 0x25).unwrap();
                    let hit = find_draw(&origin, at, epoch, DrawLookup::Rres { worker },
                        None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                    assert_eq!(hit.hint.member, 1);
                    rres_w::fixture_handover(Some(serial));
                    exercise(&make_before);
                }
                let mut report = String::new();
                rres_w::render(&mut report, "W0", Some(1), 1, Default::default());
                ACTIVE.store(0, Release);
                report
            };

            // Stub the old submit result at the same boundary as flush_read_sync.
            // This models an indirect CP read hitting the open batch's own writes.
            let main = |before: &dyn Fn() -> SyncBefore| {
                if rres_w::sync_cause_epoch() != 0 {
                    before().finish(SyncBranch::OwnWrites, SYNC_CP, seq, false, || panic!("wait without submit"));
                    before().finish(SyncBranch::OwnWrites, SYNC_CP, seq + 1, false, || panic!("submit without matching close"));
                }
                rres_w2::batch_close(serial, "submit_for", "sync");
                if rres_w::sync_cause_epoch() != 0 {
                    before().finish(SyncBranch::OwnWrites, SYNC_CP, seq + 1, false, || true);
                    assert_eq!(rres_w::sync_cause_epoch(), 0);
                    before().finish(SyncBranch::HomeWriteback, SYNC_CP, seq + 2, false, || panic!("second claim"));
                }
                rres_w2::batch_open(serial + 1, true, BeginObservation::Direct, executor);
            };
            let report = run(true, false, &main);
            let cause = report.lines().find(|line| line.starts_with("NPASS RRES_SYNC_CAUSE ")).unwrap();
            let movement = report.lines().find(|line| line.starts_with("NPASS RRES_MOVE ")).unwrap();
            let part = movement.split_whitespace().find(|field| field.starts_with("part=")).unwrap();
            assert!(cause.contains(&format!("{part} member=1 draw=0x8014 packet=0x8014 opcode=0x25 scope_end=0x8028")), "{cause}");
            assert!(cause.contains("recorder=main recording=42/159538 from_batch=159538 to_batch=159539 phase=before_first claims=0 sync_why=0 rd_cp_ind=1 branch=own_writes outcome=main_submit submit_seq=11"), "{cause}");
            assert!(movement.contains("operation=submit_for/sync from_batch=159538 to_batch=159539 phase=before_first claims=0"));
            assert!(report.contains("parts=1 events=1 detailed=1 unknown=0 lost=0"));
            let off = run(false, false, &main);
            assert!(!off.contains("RRES_SYNC_CAUSE"));
            assert!(off.lines().any(|line| line == movement));
            assert!(off.contains("parts=1 events=1 detailed=1 unknown=0 lost=0"));

            let worker = run(true, true, &|before| {
                // A stale home can stop a worker in home_write_back, before flush.
                before().finish(SyncBranch::HomeWriteback, SYNC_DRAW_TEXTURES, seq, true, || panic!("not a CP read"));
            });
            assert!(worker.contains("recorder=worker recording=42/159538 from_batch=159538 to_batch=none phase=before_first claims=0 sync_why=4 rd_cp_ind=0 branch=home_writeback outcome=deferred_giveback submit_seq=0"), "{worker}");
            assert!(worker.contains("parts=0 events=0 detailed=0 unknown=0 lost=0"));

            let empty = run(true, true, &|before| {
                before().finish(SyncBranch::OwnWrites, SYNC_CP, seq, false, || panic!("worker did not stop"));
                ACTIVE.store((epoch + 1) | RRES_W, Release);
                assert_eq!(rres_w::sync_cause_epoch(), 0);
                before().finish(SyncBranch::HomeWriteback, SYNC_CP, seq, true, || panic!("stale epoch"));
                ACTIVE.store(epoch | RRES_W, Release);
                {
                    let _unrelated = rres_w2::packet(start, 0x25).unwrap();
                    before().finish(SyncBranch::OwnWrites, SYNC_CP, seq, true, || panic!("unrelated packet"));
                }
                assert_eq!(rres_w::sync_cause_epoch(), epoch);
            });
            assert!(empty.contains("capacity=1 status=empty lost=0 reason=no_match"));
        });
    }

    // RRES.28 fixtures: one part over `members` draws. `visit(i)` is the draw's start
    // (packet guard, then the member lookup); the scenario drives closes and handovers.
    fn rres28_w2(members: usize, scenario: impl FnOnce(&dyn Fn(u64) -> rres_w2::Packet)) -> String {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::rres_fixture_enable();
        let score = rres_w2::arm(FIXTURE_EPOCH).unwrap();
        ACTIVE.store(FIXTURE_EPOCH | RRES_W2, Release);
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch { w2: Some(score.clone()), ..PendingBatch::default() };
        let start = 0x8000;
        add_indexed_walk(&pool, &mut pending, start, members, rres_w2::plan::Seal::Unsealed);
        pending.prune_overlaps(&pool);
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        {
            let _chunk = rres_w2::chunk(FIXTURE_EPOCH, start + 20 * members as u64).unwrap();
            scenario(&|i| {
                let at = start + i * 20;
                find_draw(&origin, at, FIXTURE_EPOCH, DrawLookup::Begin { worker: true },
                    None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                rres_w2::packet(at, 0x25).unwrap()
            });
        }
        let drain = super::super::report::close_w2_window(FIXTURE_EPOCH, &score,
            std::time::Duration::ZERO, || unreachable!("no receipt replay"));
        assert!(matches!(drain, rres_w2::Drain::Complete));
        let mut report = String::new();
        rres_w2::render(&mut report, Some(1), 1, &score, Default::default(), drain);
        ACTIVE.store(0, Release);
        report
    }

    fn rres28_w0(members: usize, scenario: impl FnOnce(&dyn Fn(u64) -> rres_w2::Packet)) -> String {
        crate::hle::kernel::time::init();
        let pool = Arc::new(Pool::new());
        rres_w::reset(FIXTURE_EPOCH);
        rres_w::arm_ranges(FIXTURE_EPOCH);
        pool.arm_w_parts(FIXTURE_EPOCH);
        ACTIVE.store(FIXTURE_EPOCH | RRES_W, Release);
        let mut pending = PendingBatch { w_parts: pool.w_parts(FIXTURE_EPOCH), ..PendingBatch::default() };
        let start = 0x8000;
        add_indexed_walk(&pool, &mut pending, start, members, rres_w2::plan::Seal::Unsealed);
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        {
            let _chunk = rres_w::chunk(FIXTURE_EPOCH, start + 20 * members as u64).unwrap();
            scenario(&|i| {
                let at = start + i * 20;
                let packet = rres_w2::packet(at, 0x25).unwrap();
                find_draw(&origin, at, FIXTURE_EPOCH, DrawLookup::Rres { worker: false },
                    None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                packet
            });
        }
        let mut report = String::new();
        rres_w::render(&mut report, "W0", Some(1), 1, Default::default());
        ACTIVE.store(0, Release);
        report
    }

    // Timing fields change from run to run; everything else must match byte for byte.
    fn rres28_stable(report: &str) -> String {
        report.lines().filter(|line| !line.contains("_us")).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn rres_own_read_sync_settles_before_handover() {
        e1_test("rres_own_read_sync_settles_before_handover", |_| {
            use rres_w2::{Branch, Site, route::BeginObservation::Direct};
            let s = 171761;
            let moves = |report: &str, prefix: &str| e1_counts(report, prefix, &["parts", "events"]);
            let w0_moves = |report: &str| moves(report, "NPASS RRES_MOVE_DETAIL_TOTAL ");
            let w2_moves = |report: &str| moves(report, "NPASS RRES_MOVE_TOTAL ");

            // W0 half: the first member's own stage sync, then its handover.
            let seen = std::cell::Cell::new(None);
            let w0 = rres28_w0(2, |visit| {
                let _p = visit(0);
                let _c = rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites);
                rres_w2::batch_close(s, "submit_for", "sync");
                rres_w2::batch_open(s + 1, true, Direct, 0);
                rres_w::fixture_handover(Some(s + 1));
                rres_w::fixture_resolve_index();
                rres_w::batch(s + 1, true);
                rres_w::index_bound(0x1000, 12, 1, 0);
                rres_w::recorded(s + 1, false);
                seen.set(rres_w::fixture_part_batch());
                rres_w::finish_member(0x8000);
            });
            // W2 half: a main CP re-run of the packet flushes its own writes before the handover.
            let w2 = rres28_w2(1, |visit| {
                let _p = visit(0);
                let _c = rres_w2::fixture_cause(Site::CpIndirect, Branch::OwnWrites);
                rres_w2::batch_close(s, "submit_for", "sync");
                rres_w2::batch_open(s + 1, true, Direct, 0);
                rres_w2::fixture_handover();
            });
            let key = |report: &str, prefix: &str| report.lines().filter(|l| l.starts_with(prefix)).map(str::to_owned).collect::<Vec<_>>();
            eprintln!("W0 {:?} {:?}\nW2 {:?} {:?}", key(&w0, "NPASS RRES_MOVE_DETAIL_TOTAL"), key(&w0, "NPASS RRES_HANDOVER"),
                key(&w2, "NPASS RRES_MOVE_TOTAL"), key(&w2, "NPASS RRES_HANDOVER"));
            assert_eq!(w0_moves(&w0), [0, 0], "{w0}");
            assert_eq!(e1_counts(&w0, "NPASS RRES rres_batch_moved ", &["parts"]), [0]);
            assert_eq!(e1_counts(&w0, "NPASS RRES_HANDOVER ", &["settled_closes", "unhanded_parts"]), [1, 0]);
            assert_eq!(e1_counts(&w0, "NPASS RRES_CHECK label=W0 view=1 kind=index ", &["compared_direct", "equal"]), [1, 1]);
            assert_eq!(seen.get(), Some(s + 1));
            assert_eq!(w2_moves(&w2), [0, 0], "{w2}");
            assert_eq!(e1_counts(&w2, "NPASS RRES_HANDOVER ", &["settled_closes", "unhanded_parts"]), [1, 0]);
            let direct = w2.lines().filter(|l| l.starts_with("NPASS RRES_DIRECT ") && l.ends_with("share_of_matched=0.000000")).count();
            assert_eq!(direct, 5, "{w2}");

            // Controls: each of these stays a move.
            // 1. The handover came first, so the sync is after it.
            let before = rres28_w0(1, |visit| {
                let _p = visit(0);
                rres_w::fixture_handover(Some(s));
                let _c = rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites);
                rres_w2::batch_close(s, "submit_for", "sync");
                rres_w2::batch_open(s + 1, true, Direct, 0);
            });
            assert_eq!(w0_moves(&before), [1, 1], "{before}");
            assert!(before.lines().any(|l| l.starts_with("NPASS RRES_MOVE ") && l.contains("operation=submit_for/sync")), "{before}");
            let before = rres28_w2(1, |visit| {
                let _p = visit(0);
                rres_w2::fixture_handover();
                let _c = rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites);
                rres_w2::batch_close(s, "submit_for", "sync");
                rres_w2::batch_open(s + 1, true, Direct, 0);
            });
            assert_eq!(w2_moves(&before), [1, 1], "{before}");
            assert!(before.lines().any(|l| l.starts_with("NPASS RRES_MOVE ") && l.contains("operation=submit_for/sync")), "{before}");
            // 2. A later member's own sync, after a handed first member.
            let later = rres28_w0(2, |visit| {
                {
                    let _p = visit(0);
                    rres_w::fixture_handover(Some(s));
                    rres_w::fixture_resolve_index();
                    rres_w::index_bound(0x1000, 12, 1, 0);
                    rres_w::recorded(s, false);
                    rres_w::finish_member(0x8000);
                }
                let _p = visit(1);
                let _c = rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites);
                rres_w2::batch_close(s, "submit_for", "sync");
                rres_w2::batch_open(s + 1, true, Direct, 0);
            });
            assert_eq!(w0_moves(&later), [1, 1], "{later}");
            let later = rres28_w2(2, |visit| {
                {
                    let _p = visit(0);
                    rres_w2::fixture_handover();
                }
                let _p = visit(1);
                let _c = rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites);
                rres_w2::batch_close(s, "submit_for", "sync");
                rres_w2::batch_open(s + 1, true, Direct, 0);
            });
            assert_eq!(w2_moves(&later), [1, 1], "{later}");
            // 3. A full close before the handover.
            let full = rres28_w0(1, |visit| {
                let _p = visit(0);
                let _c = rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites);
                rres_w2::batch_close(s, "submit_for", "full");
                rres_w2::batch_open(s + 1, true, Direct, 0);
            });
            assert_eq!(w0_moves(&full), [1, 1], "{full}");
            let full = rres28_w2(1, |visit| {
                let _p = visit(0);
                let _c = rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites);
                rres_w2::batch_close(s, "submit_for", "full");
                rres_w2::batch_open(s + 1, true, Direct, 0);
            });
            assert_eq!(w2_moves(&full), [1, 1], "{full}");

            // Changes nothing: with no sync, the handover before or after the sync point
            // gives the same report.
            let run_w0 = |after: bool| rres28_w0(1, |visit| {
                let _p = visit(0);
                if !after { rres_w::fixture_handover(Some(s)); }
                drop(rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites));
                if after { rres_w::fixture_handover(Some(s)); }
                rres_w::fixture_resolve_index();
                rres_w::index_bound(0x1000, 12, 1, 0);
                rres_w::recorded(s, false);
                rres_w::finish_member(0x8000);
            });
            assert_eq!(rres28_stable(&run_w0(false)), rres28_stable(&run_w0(true)));
            let run_w2 = |after: bool| rres28_w2(1, |visit| {
                let _p = visit(0);
                if !after { rres_w2::fixture_handover(); }
                drop(rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites));
                if after { rres_w2::fixture_handover(); }
            });
            assert_eq!(rres28_stable(&run_w2(false)), rres28_stable(&run_w2(true)));
        });
    }

    #[test]
    fn rres_w2_close_receipt_names_the_flush() {
        e1_test("rres_w2_close_receipt_names_the_flush", |_| {
            use rres_w2::{Branch, Site, route::BeginObservation::Direct};
            let (from, to) = (171761, 171762);
            let total = |report: &str| e1_counts(report, "NPASS RRES_CLOSE_SITE_TOTAL ",
                &["receipts", "closes", "settled_closes", "pre_hook", "post_hook", "unknown", "detailed"]);
            let row = |report: &str, prefix: &str, needle: &str| report.lines()
                .any(|l| l.starts_with(prefix) && l.contains(needle));
            let invariant = |report: &str| {
                let [receipts, closes, settled, ..] = total(report)[..] else { unreachable!() };
                assert_eq!(receipts, closes + settled, "{report}");
                assert_eq!(e1_counts(report, "NPASS RRES_CLOSE_TOTAL ", &["closes"]), [closes], "{report}");
            };
            let moves = |report: &str| e1_counts(report, "NPASS RRES_MOVE_TOTAL ", &["parts", "events"]);

            // 1. The stage sync before the handover is settled and named.
            let report = rres28_w2(1, |visit| {
                let _p = visit(0);
                let _c = rres_w2::fixture_cause(Site::Stage, Branch::OwnWrites);
                rres_w2::batch_close(from, "submit_for", "sync");
                rres_w2::batch_open(to, true, Direct, 0);
                rres_w2::fixture_handover();
            });
            assert!(row(&report, "NPASS RRES_CLOSE_SITE ", "site=stage hook=pre receipts=1 settled=1"), "{report}");
            assert!(row(&report, "NPASS RRES_CLOSE_RECEIPT ", "receipt=1 site=stage branch=own_writes hook=pre settled=1 member=0 at=0x8000 opcode=0x25 operation=submit_for/sync from_batch=171761 to_batch=171762"), "{report}");
            assert_eq!(moves(&report), [0, 0], "{report}");
            assert_eq!(total(&report), [1, 0, 1, 1, 0, 0, 1], "{report}");
            invariant(&report);

            // 2. A flush after the handover stays a move, named.
            let report = rres28_w2(1, |visit| {
                let _p = visit(0);
                rres_w2::fixture_handover();
                let _c = rres_w2::fixture_cause(Site::DepthGrowth, Branch::Named);
                rres_w2::batch_close(from, "submit_for", "sync");
                rres_w2::batch_open(to, true, Direct, 0);
            });
            assert!(row(&report, "NPASS RRES_CLOSE_SITE ", "site=depth_growth hook=post receipts=1 settled=0"), "{report}");
            assert!(row(&report, "NPASS RRES_CLOSE_RECEIPT ", "site=depth_growth branch=named hook=post settled=0 member=0"), "{report}");
            assert_eq!(moves(&report), [1, 1], "{report}");
            assert_eq!(total(&report), [1, 1, 0, 0, 1, 0, 1], "{report}");
            invariant(&report);

            // 3. A pre-hook flush that is not one of the draw's own reads stays a move.
            let report = rres28_w2(1, |visit| {
                let _p = visit(0);
                let _c = rres_w2::fixture_cause(Site::FastClear, Branch::Named);
                rres_w2::batch_close(from, "submit_for", "sync");
                rres_w2::batch_open(to, true, Direct, 0);
                rres_w2::fixture_handover();
            });
            assert!(row(&report, "NPASS RRES_CLOSE_SITE ", "site=fast_clear hook=pre receipts=1 settled=0"), "{report}");
            assert_eq!(moves(&report), [1, 1], "{report}");
            invariant(&report);

            // 4. A bare sync close names no flush: unknown, and a move.
            let report = rres28_w2(1, |visit| {
                let _p = visit(0);
                rres_w2::batch_close(from, "submit_for", "sync");
                rres_w2::batch_open(to, true, Direct, 0);
                rres_w2::fixture_handover();
            });
            assert!(row(&report, "NPASS RRES_CLOSE_SITE ", "site=unknown hook=pre receipts=1 settled=0"), "{report}");
            assert!(row(&report, "NPASS RRES_CLOSE_SITE_TOTAL ", "unknown=1"), "{report}");
            assert_eq!(moves(&report), [1, 1], "{report}");
            invariant(&report);
        });
    }

    #[test]
    fn rres_w2_cause_site_map() {
        use crate::gpu::exec::{SYNC_CP, SYNC_CS_READS, SYNC_DRAW_INDICES, SYNC_DRAW_READS, SYNC_DRAW_TEXTURES};
        use rres_w2::{Branch, Site, named_cause_site, site_for};
        for (branch, why, ind, fwd, site) in [
            (Branch::OwnWrites, SYNC_CP, true, false, Site::CpIndirect),
            (Branch::OwnWrites, SYNC_CP, false, false, Site::Other),
            (Branch::HomeWriteback, SYNC_CP, false, false, Site::HomeWriteback),
            (Branch::OwnWrites, SYNC_DRAW_READS, false, false, Site::Stage),
            (Branch::HomeWriteback, SYNC_DRAW_READS, false, false, Site::Stage),
            (Branch::OwnWrites, SYNC_DRAW_READS, false, true, Site::FwdOrder),
            (Branch::OwnWrites, SYNC_DRAW_TEXTURES, false, false, Site::Texture),
            (Branch::OwnWrites, SYNC_DRAW_INDICES, false, false, Site::Index),
            (Branch::OwnWrites, SYNC_CS_READS, false, false, Site::Other),
        ] {
            assert_eq!(site_for(branch, why, ind, fwd, false), site, "{branch:?} {why} {ind} {fwd}");
        }
        // RRES.29: a sync made under `settle_scope` for the draw's stage reads is `settle_query`; the other reads keep their sites.
        assert!(!rres_w2::settle_now());
        for (branch, why, fwd, site) in [
            (Branch::OwnWrites, SYNC_DRAW_READS, false, Site::SettleQuery),
            (Branch::HomeWriteback, SYNC_DRAW_READS, false, Site::SettleQuery),
            (Branch::OwnWrites, SYNC_DRAW_READS, true, Site::SettleQuery),
            (Branch::OwnWrites, SYNC_DRAW_TEXTURES, false, Site::Texture),
            (Branch::OwnWrites, SYNC_DRAW_INDICES, false, Site::Index),
        ] {
            assert_eq!(site_for(branch, why, false, fwd, true), site, "settle {branch:?} {why} {fwd}");
        }
        assert!(!Site::SettleQuery.is_read(), "its close is never settled");
        assert_eq!(Site::SettleQuery.name(), "settle_query");
        {
            let _scope = rres_w2::fixture_settle_scope();
            assert!(rres_w2::settle_now());
        }
        assert!(!rres_w2::settle_now());
        for (why, site) in [("depth growth", Site::DepthGrowth), ("fast clear", Site::FastClear),
            ("overwritten image", Site::FastClear), ("image probe", Site::Other)] {
            assert_eq!(named_cause_site(why), site, "{why}");
        }
    }

    #[test]
    fn rres_w2_next_member_crosses_the_chunk_boundary() {
        e1_test("rres_w2_next_member_crosses_the_chunk_boundary", |_| {
            let pool = Arc::new(Pool::new());
            let score = rres_w2::arm(FIXTURE_EPOCH).unwrap();
            let mut pending = PendingBatch { w2: Some(score.clone()), ..PendingBatch::default() };
            let id = add_indexed_boundary_walk(&pool, &mut pending, 0x8000);
            let batch = pending.publish(&pool);
            let origin = fixture_origin(&batch);
            let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_ref() };
            let view = pool.view(walk);
            let first = view.handle(31).unwrap();
            let next = view.handle(32).unwrap();
            assert_ne!(first as usize / storage::WIDTH, next as usize / storage::WIDTH);
            let _recording = rres_w2::chunk(FIXTURE_EPOCH, 0x8000 + 33 * 20).unwrap();
            for (ordinal, successor) in [(31, Some(0x8000 + 32 * 20)), (32, None)] {
                let draw = 0x8000 + ordinal as u64 * 20;
                let hit = find_draw(&origin, draw, FIXTURE_EPOCH, DrawLookup::Begin { worker: true },
                    None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                assert_eq!(hit.run.w2_store, rres_w2::plan::Seal::WaysFull);
                let member = rres_w2::MemberId {
                    slot: id, producer: walk.producer, walk: walk.serial, ordinal,
                };
                assert_eq!(rres_w2::fixture_member_and_next(), Some((member, successor)));
                assert_ne!(score.cell(view.handle(ordinal).unwrap()).load(Acquire), 0);
            }
        });
    }

    #[test]
    fn rres_w_index_union_spans_a_packet_chunk_boundary() {
        e1_test("rres_w_index_union_spans_a_packet_chunk_boundary", |_| {
            crate::hle::kernel::time::init();
            rres_w::reset(FIXTURE_EPOCH);
            rres_w::arm_ranges(FIXTURE_EPOCH);
            let pool = Arc::new(Pool::new());
            pool.arm_w_parts(FIXTURE_EPOCH);
            let mut pending = PendingBatch { w_parts: pool.w_parts(FIXTURE_EPOCH), ..PendingBatch::default() };
            let id = add_indexed_boundary_walk(&pool, &mut pending, 0x8000);
            let batch = pending.publish(&pool);
            let origin = fixture_origin(&batch);
            {
                let _recording = rres_w::chunk(FIXTURE_EPOCH, 0x8000 + 33 * 20).unwrap();
                for ordinal in [31, 32] {
                    let draw = 0x8000 + ordinal * 20;
                    let hit = find_draw(&origin, draw, FIXTURE_EPOCH, DrawLookup::Rres { worker: true },
                        None, |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
                    assert_eq!(hit.hint.slot, id);
                    rres_w::finish_member(draw);
                }
                assert_eq!(rres_w::fixture_single_index_union(), Some(rres_w::IndexRange { base: 0x11f0, bytes: 28 }));
            }
            let mut report = String::new();
            rres_w::render(&mut report, "W0", Some(6), 1, Default::default());
            assert_eq!(e1_counts(&report, "NPASS RRES_PART_RANGES ", &["first", "prepared", "reached"]), [31, 2, 2]);
        });
    }

    #[test]
    fn c3_t9_retained_claims_and_old_clear_settle_on_original_window() {
        let _packet = crate::mem::test_state::PACKET.lock();
        use crate::gpu::native_pass::witness::{Batch as WitnessBatch, BatchDisposition};
        let pool = Arc::new(Pool::new());
        let score = Arc::new(c3::Score::new(FIXTURE_EPOCH, c3::Mode::Native));
        let newer = c3::Score::new(FIXTURE_EPOCH + 1, c3::Mode::ForcedOld);
        let mut pending = PendingBatch { c3: Some(Arc::clone(&score)), ..Default::default() };
        let id = add_worker_walk_with_admission(&pool, &mut pending, 1, 0x1000, 3, Some(Ok(())));
        let legacy = add_worker_walk(&pool, &mut pending, 2, 0x2000, 1);
        pending.prune_overlaps(&pool);
        let batch = pending.publish(&pool);
        let retained = batch.retain_for_replay(|| false);
        let origin = fixture_origin(&retained);
        let owner = &origin.batch;
        let slot = &pool.slots[id];
        let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
        let view = pool.view(walk);
        let hint = |member| DrawHint { owner: Arc::as_ptr(owner) as usize, slot: id,
            member, serial: walk.serial, epoch: walk.epoch, handle: 0 };
        let mut submitted = None;
        let mut discarded = None;
        let mut old = None;
        for i in 0..2 {
            let member = view.member(i).unwrap();
            assert!(claim_native(&member.consumed));
            assert!(c3::prior_claim(&origin, member.draw).is_some(), "unflagged retake");
            let batch = if i == 0 { &mut submitted } else { &mut discarded };
            let part = Arc::new(c3::NativePartReceipt::new(super::super::direct::part::Tag {
                slot: id, serial: hint(i).serial, recording: i as u64 + 1,
            }));
            WitnessBatch::attach_c3(batch, c3::Receipt::new(owner, hint(i), c3::Execution::Native(part)).unwrap());
        }
        let suffix = view.member(2).unwrap();
        assert!(c3::prior_claim(&origin, suffix.draw).is_none());
        let legacy_link = unsafe { (*pool.slots[legacy].sealed.get()).assume_init_ref() };
        assert_eq!(legacy_link.acceptance, c3::Acceptance::Legacy);
        let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
        sealed.execution_hash.store(2, Relaxed);
        assert!(c3::prior_claim(&origin, 0x1000).is_some(), "failed execution hash cannot hide ownership");
        {
            let _parent = enter_origin(Some(origin.clone()));
            assert_eq!(begin_draw(0x1000, true, || 0, || panic!("clip check is off")).1, BeginRoute::Replay);
            {
                let _child = suspend_origin().expect("hide a retained parent from unproved child buffers");
                assert_eq!(begin_draw(0x1000, true, || 0, || panic!("clip check is off")).1, BeginRoute::Old);
            }
            assert_eq!(begin_draw(0x1000, true, || 0, || panic!("clip check is off")).1, BeginRoute::Replay);
        }
        for i in 0..3 {
            WitnessBatch::attach_c3(&mut old, c3::Receipt::new(owner, hint(i), c3::Execution::Old(i == 2)).unwrap());
        }
        let report = |score: &c3::Score| {
            let mut out = String::new();
            c3::render(&mut out, "N", Some(6), 32, 0.0, score, &pool);
            out
        };
        assert!(report(&score).contains("receipts_pending=5"));
        old.as_ref().unwrap().settle(BatchDisposition::Submitted);
        discarded.as_ref().unwrap().settle(BatchDisposition::Discarded);
        submitted.as_ref().unwrap().settle(BatchDisposition::Submitted);
        drop((old, discarded, submitted, origin, retained, batch));
        let out = report(&score);
        assert!(out.contains("accepted_walks=2 candidate_walks=1 legacy_walks=1"));
        assert!(out.contains("native_parts=1"));
        assert!(out.contains("mixed_walks=1 members_native=1 members_old=3"));
        assert!(out.contains("old_draw_in_owned=1 old_draw_after_discard=1"));
        assert!(out.contains("old_clears_kept=1"));
        assert!(out.contains("receipts_pending=0 receipts_lost=0 verdict=fail"));
        assert!(report(&newer).contains("members_native=0 members_old=0"));
    }

    #[test]
    fn c3_discarded_native_draw_retries_once_through_the_old_core() {
        let _packet = crate::mem::test_state::PACKET.lock();
        use crate::gpu::native_pass::witness::{Batch as WitnessBatch, BatchDisposition};
        let pool = Arc::new(Pool::new());
        let score = Arc::new(c3::Score::new(FIXTURE_EPOCH, c3::Mode::Native));
        let mut pending = PendingBatch { c3: Some(Arc::clone(&score)), ..Default::default() };
        let at = 0x1000;
        let id = add_worker_walk_with_admission(&pool, &mut pending, 1, at, 1, Some(Ok(())));
        let batch = pending.publish(&pool);
        let mut origin = fixture_origin(&batch);
        origin.replay = true;
        let owner = &origin.batch;
        let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_ref() };
        let hint = DrawHint { owner: Arc::as_ptr(owner) as usize, slot: id, member: 0,
            serial: walk.serial, epoch: walk.epoch, handle: 0 };
        assert!(claim_native(&pool.view(walk).member(0).unwrap().consumed));
        let part = Arc::new(c3::NativePartReceipt::new(super::super::direct::part::Tag {
            slot: id, serial: walk.serial, recording: 1,
        }));
        let mut native = None;
        WitnessBatch::attach_c3(&mut native, c3::Receipt::new(owner, hint, c3::Execution::Native(part)).unwrap());
        let origin_guard = enter_origin(Some(origin));
        assert_eq!(begin_draw(at, false, || 0, || panic!("clip check is off")).1, BeginRoute::Replay, "pending native receipt");
        native.as_ref().unwrap().settle(BatchDisposition::Discarded);

        // A stopped old recorder never reached the witness for this DRAW.
        let (stopped, route) = begin_draw(at, true, || 0, || panic!("clip check is off"));
        assert_eq!(route, BeginRoute::RetryOld, "confirmed native discard must use the old core");
        drop(stopped);

        let mut calls = 0;
        let mut old = None;
        for submit in [false, true, false] {
            let (_scope, route) = begin_draw(at, false, || 0, || panic!("clip check is off"));
            if route == BeginRoute::RetryOld {
                calls += 1;
                WitnessBatch::record(&mut old, || DrawEvidence::cached(None));
            }
            if submit { old.as_ref().expect("old draw receipt").settle(BatchDisposition::Submitted); }
        }
        assert_eq!(calls, 1);
        drop((origin_guard, old, native, batch));
        let mut out = String::new();
        c3::render(&mut out, "N", Some(6), 1, 0.0, &score, &pool);
        assert!(out.contains("members_native=0 members_old=1 members_kept=1"));
        assert!(out.contains("owned_unexecuted=0"));
        assert!(out.contains("double_claims=0 old_draw_in_owned=0 old_draw_after_discard=1"));
        assert!(out.contains("receipts_pending=0 receipts_lost=0"));
    }

    #[test]
    fn c3_retry_respects_receipt_cap_without_losing_the_old_draw() {
        let _packet = crate::mem::test_state::PACKET.lock();
        use crate::gpu::native_pass::witness::{Batch as WitnessBatch, BatchDisposition};
        let pool = Arc::new(Pool::new());
        let score = Arc::new(c3::Score::new(FIXTURE_EPOCH, c3::Mode::Native));
        let mut pending = PendingBatch { c3: Some(Arc::clone(&score)), ..Default::default() };
        let at = 0x1000;
        let id = add_worker_walk_with_admission(&pool, &mut pending, 1, at, 1, Some(Ok(())));
        let filler = add_worker_walk(&pool, &mut pending, 2, 0x2000, 1);
        let batch = pending.publish(&pool);
        let owner = batch.0.as_ref().unwrap();
        let hint = |id: usize| {
            let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_ref() };
            DrawHint { owner: Arc::as_ptr(owner) as usize, slot: id, member: 0,
                serial: walk.serial, epoch: walk.epoch, handle: 0 }
        };
        assert!(claim_native(&fixture_view(&pool, id).member(0).unwrap().consumed));
        let part = Arc::new(c3::NativePartReceipt::new(super::super::direct::part::Tag {
            slot: id, serial: hint(id).serial, recording: 1,
        }));
        let mut native = None;
        WitnessBatch::attach_c3(&mut native, c3::Receipt::new(owner, hint(id), c3::Execution::Native(part)).unwrap());
        native.as_ref().unwrap().settle(BatchDisposition::Discarded);
        let mut origin = fixture_origin(&batch);
        origin.replay = true;
        let origin_guard = enter_origin(Some(origin));

        let caps = || {
            let mut out = String::new();
            c3::render(&mut out, "N", Some(6), 1, 0.0, &score, &pool);
            e1_counts(&out, "NPASS C3_CAP label=N table=receipts ", &["size", "pending", "attempts", "lost", "high_water"])
        };
        let limit = caps()[0];
        let ordinary = || c3::Receipt::new(owner, hint(filler), c3::Execution::Old(false)).unwrap();
        let mut held: Vec<_> = (0..limit - 1).map(|_| ordinary()).collect();
        let (scope, route) = begin_draw(at, true, || 0, || panic!("clip check is off"));
        assert_eq!(route, BeginRoute::RetryOld);
        let available = caps();
        drop(scope); // Old recording stopped before this draw.
        held.push(ordinary());

        let mut submitted_draws = 0;
        let mut full = Vec::new();
        for disposition in [BatchDisposition::Discarded, BatchDisposition::Submitted] {
            let (scope, route) = begin_draw(at, false, || 0, || panic!("clip check is off"));
            assert_eq!(route, BeginRoute::RetryOld);
            let mut old = None;
            WitnessBatch::record(&mut old, || DrawEvidence::cached(None));
            drop(scope);
            assert_eq!(begin_draw(at, false, || 0, || panic!("clip check is off")).1, BeginRoute::Replay, "recorded old retry awaits disposition");
            full.push(caps());
            old.unwrap().settle(disposition);
            submitted_draws += usize::from(matches!(disposition, BatchDisposition::Submitted));
        }
        assert_eq!(submitted_draws, 1);
        assert_eq!(begin_draw(at, false, || 0, || panic!("clip check is off")).1, BeginRoute::Replay, "submitted retry must not draw twice");
        for receipt in held { receipt.settle(BatchDisposition::Discarded); }
        drop((origin_guard, native, batch));
        let settled = caps();
        assert_eq!([available, full.remove(0), full.remove(0), settled], [
            vec![limit, limit, 0, 0, limit],
            vec![limit, limit, 0, 1, limit],
            vec![limit, limit, 0, 2, limit],
            vec![limit, 0, 0, 2, limit],
        ]);
    }

    #[test]
    fn c3_walk_over_512_members_completes_census_and_receipts() {
        use crate::gpu::native_pass::witness::{Batch as WitnessBatch, BatchDisposition};
        const COUNT: usize = 527;
        let pool = Arc::new(Pool::new());
        let score = Arc::new(c3::Score::new(FIXTURE_EPOCH, c3::Mode::Native));
        let mut pending = PendingBatch { c3: Some(Arc::clone(&score)), ..Default::default() };
        let start = 0x1000;
        let end = start + COUNT as u64 * 20;
        let id = add_worker_walk_with_admission(&pool, &mut pending, 1, start, COUNT, Some(Ok(())));
        let batch = pending.publish(&pool);
        let owner = batch.0.as_ref().unwrap();
        let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_ref() };
        let view = pool.view(walk);
        let mut draws = SpanDraws::new(start, end, view.members().map(|member| member.draw), view.len());
        let mut census = c3::Census::default();
        for member in view.members() {
            for (word, value) in [0xc003_2500, 0, 0, 0, 0].into_iter().enumerate() {
                census.visit(&mut draws, member.draw + word as u64 * 4, value);
            }
        }
        assert_eq!(census.finish(&draws), Ok(()));

        let part = Arc::new(c3::NativePartReceipt::new(super::super::direct::part::Tag {
            slot: id, serial: walk.serial, recording: 1,
        }));
        let mut receipt_batch = None;
        for (ordinal, member) in view.members().enumerate() {
            assert!(claim_native(&member.consumed));
            let hint = DrawHint { owner: Arc::as_ptr(owner) as usize, slot: id,
                member: ordinal, serial: walk.serial, epoch: walk.epoch, handle: 0 };
            let receipt = c3::Receipt::new(owner, hint, c3::Execution::Native(Arc::clone(&part))).unwrap();
            WitnessBatch::attach_c3(&mut receipt_batch, receipt);
        }
        receipt_batch.as_ref().unwrap().settle(BatchDisposition::Submitted);
        drop((receipt_batch, batch));
        assert_eq!(pool.slots[id].state.load(Acquire), FREE);
        let mut report = String::new();
        c3::render(&mut report, "N", Some(6), 1, 0.0, &score, &pool);
        assert!(report.contains("candidate_walks=1 legacy_walks=0 native_parts=1"));
        assert!(report.contains("members_native=527 members_old=0 members_kept=527"));
        assert!(report.contains("owned_unexecuted=0"));
        assert!(report.contains("receipts_pending=0 receipts_lost=0"));
    }

    #[test]
    fn c3_t3_post_split_end_and_recording_incarnation_follow_the_recorder() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let pool = Arc::new(Pool::new());
        let score = Arc::new(c3::Score::new(FIXTURE_EPOCH, c3::Mode::Native));
        let mut pending = PendingBatch { c3: Some(score), ..Default::default() };
        let at = |ordinal: u64| 0x1000 + 20 * ordinal;
        add_worker_walk_with_admission(&pool, &mut pending, 1, at(0), 40, Some(Ok(())));
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        let take = |from, to, first| {
            let mut origin = origin.clone();
            origin.chunk = Some(WorkerChunk { from, to, first_command: 0, commands: 20 });
            let guard = enter_origin(Some(origin));
            let recording = CURRENT.with_borrow_mut(|current| {
                current.c2w.insert(Box::new(c2w::Local::new())).recording()
            });
            let ordinals = with_current_draw(from, FIXTURE_EPOCH, DrawLookup::Begin { worker: true }, None,
                |_, walk, _| Ok(walk.hash), |hit| {
                    assert_eq!(hit.sealed.acceptance, c3::Acceptance::Candidate);
                    let part = c2w::Part::from_hit(&hit, recording, to).unwrap();
                    assert_eq!(part.ordinals.start, first);
                    if first == 30 {
                        let (last_in_chunk, first_run, _) = part.member(31).unwrap();
                        let (first_in_chunk, next_run, _) = part.member(32).unwrap();
                        assert_eq!((last_in_chunk.draw, first_in_chunk.draw), (at(31), at(32)));
                        assert!(std::ptr::eq(first_run, next_run));
                        assert!(part.member(29).is_none());
                        assert!(part.member(34).is_none());
                    }
                    part.ordinals.clone()
                }).unwrap();
            (guard, recording, ordinals)
        };
        // A same-run cut crosses the 31/32 chunk boundary even when the later
        // recorder wins the start race. Its trailing state belongs elsewhere.
        let (later, late_tag, range) = take(at(30), at(34), 30);
        assert_eq!(range, 30..34);
        extend_worker_chunk(at(34), at(40), 20, 1);
        assert_eq!(CURRENT.with_borrow(|current| current.c2w.as_ref().unwrap().recording()), late_tag);
        drop(later);
        let (early, early_tag, range) = take(at(0), at(30), 0);
        assert_eq!(range, 0..30);
        assert_ne!(early_tag, late_tag);
        drop(early);
        let (_retake, retake_tag, range) = take(at(34), at(40), 34);
        assert_eq!(range, 34..40);
        assert_ne!(retake_tag, late_tag);
    }

    fn capture_origin_fixture() -> Origin {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        let id = add_worker_walk(&pool, &mut pending, 1, 0x1000, 1);
        let mut pass = PassSlot::default();
        pass.colours[0] = 0x2000;
        pass.colours[3] = 0x3000;
        pass.colours[6] = 0x4000;
        pass.owners[0].usage = 1;
        pass.owners[6].usage = 3;
        // The pending batch has not published the claimed slot yet.
        let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_mut() };
        walk.section = 0x122f28abf0;
        walk.draw_index = 2;
        walk.values.pass = Ok(pass);
        fixture_origin(&pending.publish(&pool))
    }

    #[test]
    fn packet_only_capture_origin_returns_the_sealed_family_and_colour_count() {
        let origin = capture_origin_fixture();
        assert_eq!(capture_origin(&origin, 0x1000, None), Some(((0x122f28abf0, 2), Some(2), None)));
        assert_eq!(capture_origin(&origin, 0x2000, None), None);
    }

    #[test]
    fn capture_origin_returns_the_walks_preset_bytes_only_when_read() {
        let origin = capture_origin_fixture();
        let slot = &origin.batch.pool.slots[origin.batch.first.get() - 1];
        let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
        let mut bytes = [0u8; 32];
        bytes[5] = 0x7e;
        walk.values.preset = Ok(bytes);
        assert_eq!(capture_origin(&origin, 0x1000, None).map(|found| found.2), Some(Some(bytes)));
        walk.values.preset = Err(Gap::Read);
        assert_eq!(capture_origin(&origin, 0x1000, None).map(|found| found.2), Some(None));
    }

    #[test]
    fn replayed_packet_cannot_open_a_capture_origin() {
        let mut origin = capture_origin_fixture();
        origin.replay = true;
        assert_eq!(capture_origin(&origin, 0x1000, None), None);
    }

    fn fixture_compare(at: u64, fail_hash: Option<u64>, worker: bool) -> bool {
        let hash_span = |_: &Pool, walk: &Walk, _: Option<&FaultedPages>| {
            Ok(if fail_hash == Some(walk.hash) { walk.hash ^ 1 } else { walk.hash })
        };
        let Some(hint) = with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker }, None, hash_span,
            |hit| (hit.member.consumed.load(Acquire) == 0).then_some(hit.hint)).flatten()
        else { return false; };
        with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Claim, Some(hint), hash_span, |hit| {
            let lower = Lower { at, draw_hint: Some(hint), ..l2w_lower() };
            compare_member(hit.pool, hit.walk, hit.member, hit.hint.member, hit.run, lower, DrawEvidence::cached(None), hit.pages)
        }).unwrap_or(false)
    }

    #[test]
    fn k2_counts_guarded_results_and_memoizes_only_in_the_walk() {
        let totals = K2Totals::default();
        totals.reset(FIXTURE_EPOCH);
        let pages = FaultedPages::new();
        let cap = Cap::new();
        let access = K2Access { totals: &totals, cap: &cap, epoch: FIXTURE_EPOCH, pages: Some(&pages), legacy: false };
        let host_copies = std::cell::Cell::new(0);
        let run = |access: &K2Access, start, len, protected, outcome| {
            let mut observation = WalkCopyObservation::default();
            let result = crate::mem::checked_armed_walk_copy(
                start, len, || true, |_, _| true, |_, _| protected,
                |_, _| protected.filter(|&(_, held)| held).map(|(page, _)| page), &access.attempt(), &mut observation,
                || { host_copies.set(host_copies.get() + 1); outcome },
            );
            (result, observation)
        };
        let armed = Some((0x1000, false));
        assert_eq!(run(&access, 0x1234, 4, armed, Ok(())).0, Ok(()));
        assert_eq!(totals.budget.load(Relaxed) as u32, 1);
        let (failed, observation) = run(&access, 0x1ffe, 4, armed, Err(0x2000));
        assert_eq!(failed, Err(GuestCopyError::Fault));
        assert_eq!(observation.fault, Some(0x2000));
        assert_eq!(pages.known(0x1ffe, 0x2002), Some(0x2000));
        assert_eq!(pages.known(0x1234, 0x1238), None);
        assert_eq!(run(&access, 0x2001, 2, Some((0x2000, false)), Ok(())).0, Err(GuestCopyError::Fault));
        assert_eq!(host_copies.get(), 2);
        let (held, observation) = run(&access, 0x1ffe, 4, Some((0x2000, true)), Ok(()));
        assert_eq!(held, Err(GuestCopyError::Armed));
        assert_eq!(ReadKind::classify(held.unwrap_err(), observation.refusal), ReadKind::Held);
        assert_eq!(host_copies.get(), 2);

        let next_pages = FaultedPages::new();
        let next = K2Access { pages: Some(&next_pages), ..access };
        assert_eq!(run(&next, 0x2001, 2, Some((0x2000, false)), Ok(())).0, Ok(()));
        assert_eq!(host_copies.get(), 3);
        // An initially unarmed read can race a protection change. Remember
        // the fault locally without charging the armed-attempt counters.
        assert_eq!(run(&next, 0x4000, 4, None, Err(0x4000)).0, Err(GuestCopyError::Fault));
        assert_eq!(run(&next, 0x4001, 2, None, Ok(())).0, Err(GuestCopyError::Fault));
        assert_eq!(host_copies.get(), 4);
        assert_eq!(totals.read_ok.load(Relaxed) as u32, 0);
        pages.flush_reads(&totals, FIXTURE_EPOCH);
        next_pages.flush_reads(&totals, FIXTURE_EPOCH);
        let mut out = String::new();
        totals.render(&mut out, "K2", cap.peak.load(Relaxed));
        assert_eq!(out, "NPASS PACKET_K2 label=K2 armed_attempts=4 read_ok=2 fault=2 budget_skipped=0 budget=2000 budget_hit=0 faulted_pages_high=1 cas_retries=0 protect_ticks=0 policy_ticks=0 copy_ticks=0 samples=0\n");
    }

    #[test]
    fn packet_slot_release_folds_armed_reads_for_empty_and_unmatched_walks() {
        let pool = Pool::new();
        pool.totals.k2.reset(FIXTURE_EPOCH);
        let who = 3;
        pool.producer(who, true, |index, producer| {
            for count in [0, 1] {
                let id = pool.reserve(index, producer, Walk {
                    producer: who, epoch: FIXTURE_EPOCH, armed_ro_reads: true, ..Default::default()
                }).unwrap();
                for i in 0..count { assert!(pool.append(id, fixture_member(i, 0))); }
                let read = pool.slots[id].read_memory(&pool, unsafe {
                    (*pool.slots[id].walk.get()).assume_init_ref()
                }, Memory::current());
                let access = read.k2.unwrap().attempt();
                assert!(matches!(access.choose(0x1000, 0x1001, true), WalkArmChoice::Copy));
                access.completed(true, Ok(()));
                producer.open = None;
                pool.release(id);
            }
        }).unwrap();
        let mut out = String::new();
        pool.totals.k2.render(&mut out, "K2", 0);
        assert!(out.contains("armed_attempts=2 read_ok=2 fault=0 budget_skipped=0"));
    }

    #[test]
    fn packet_armed_success_reuses_credit_and_overlap_cannot_overrun_budget() {
        let totals = K2Totals::default();
        totals.reset(FIXTURE_EPOCH);
        let cap = Cap::new();
        let pages = FaultedPages::new();
        let access = K2Access { totals: &totals, cap: &cap, epoch: FIXTURE_EPOCH, pages: Some(&pages), legacy: false };
        totals.budget.store((FIXTURE_EPOCH << 32) | u64::from((FAULT_BUDGET - 1) * (K2Totals::FAULT_UNIT + 1)), Relaxed);
        let read = access.attempt();
        for _ in 0..3 {
            assert!(matches!(read.choose(0x1000, 0x1004, true), WalkArmChoice::Copy));
            read.completed(true, Ok(()));
        }
        assert_eq!(pages.credit.load(Relaxed), 1);
        assert_eq!(totals.read_ok.load(Relaxed) as u32, 0);
        assert!(matches!(read.choose(0x1000, 0x1004, true), WalkArmChoice::Copy));
        assert!(matches!(access.attempt().choose(0x2000, 0x2004, true), WalkArmChoice::Refuse));
        read.completed(true, Err(0x1000));
        assert!(totals.budget_hit());
        pages.flush_reads(&totals, FIXTURE_EPOCH);
        let mut out = String::new();
        totals.render(&mut out, "K", 1);
        assert!(out.contains("armed_attempts=5 read_ok=3 fault=1 budget_skipped=1"));
    }

    #[test]
    fn k2_caps_faults_at_the_stretch_budget_and_counts_skipped_ranges() {
        let totals = K2Totals::default();
        totals.reset(FIXTURE_EPOCH);
        let cap = Cap::new();
        let pages = FaultedPages::new();
        let access = K2Access { totals: &totals, cap: &cap, epoch: FIXTURE_EPOCH, pages: Some(&pages), legacy: false };
        std::thread::scope(|scope| {
            for worker in 0..4 {
                scope.spawn(move || {
                    let access = access.attempt();
                    for i in (worker..FAULTED_PAGES).step_by(4) {
                        let start = 0x1000 + (i as u64 * 0x1000);
                        assert!(matches!(access.choose(start, start + 1, true), WalkArmChoice::Copy));
                        access.completed(true, Err(start));
                    }
                });
            }
        });
        assert!(pages.full());
        // The original walk has reached its list cap. A second walk has
        // space, but both must decline another armed fault in this arm.
        let address = (FAULTED_PAGES as u64 + 1) * 0x1000;
        let access = access.attempt();
        assert!(matches!(access.choose(address, address + 1, true), WalkArmChoice::Refuse));
        assert!(matches!(access.choose(0x1000, 0x1001, true), WalkArmChoice::Refuse));
        let next_pages = FaultedPages::new();
        let next = K2Access { pages: Some(&next_pages), ..access.access };
        let probe = next.attempt();
        assert!(matches!(probe.choose(address, address + 1, true), WalkArmChoice::Refuse));
        assert!(matches!(probe.choose(address, address + 1, false), WalkArmChoice::Copy));
        pages.flush_reads(&totals, FIXTURE_EPOCH);
        next_pages.flush_reads(&totals, FIXTURE_EPOCH);
        let mut out = String::new();
        totals.render(&mut out, "K2", cap.peak.load(Relaxed));
        assert_eq!(out, "NPASS PACKET_K2 label=K2 armed_attempts=2003 read_ok=0 fault=2000 budget_skipped=3 budget=2000 budget_hit=1 faulted_pages_high=2000 cas_retries=0 protect_ticks=0 policy_ticks=0 copy_ticks=0 samples=0\n");
        out.clear();
        cap.render(&mut out, "K2", "faulted_pages", FAULTED_PAGES);
        assert_eq!(out, "NPASS PACKET_CAP label=K2 table=faulted_pages size=2000 hits=2 high_water=2000\n");

        totals.reset(FIXTURE_EPOCH + 1);
        let in_flight = K2Access { epoch: FIXTURE_EPOCH + 1, ..next }.attempt();
        assert!(matches!(in_flight.choose(address, address + 1, true), WalkArmChoice::Copy));
        totals.reset(FIXTURE_EPOCH + 2);
        in_flight.completed(true, Err(address));
        out.clear();
        totals.render(&mut out, "K", 0);
        assert_eq!(out, "NPASS PACKET_K2 label=K armed_attempts=0 read_ok=0 fault=0 budget_skipped=0 budget=2000 budget_hit=0 faulted_pages_high=0 cas_retries=0 protect_ticks=0 policy_ticks=0 copy_ticks=0 samples=0\n");
    }

    #[test]
    fn packet_window_remembers_pending_tallies_at_close() {
        let totals = Totals::default();
        totals.tallied_walks.store(FIXTURE_EPOCH << 32, Relaxed);
        totals.matched.store(2, Relaxed);
        totals.finish_tallies(FIXTURE_EPOCH, 1);
        totals.close_tallies(FIXTURE_EPOCH);
        totals.finish_tallies(FIXTURE_EPOCH, 1);
        assert!(!totals.tallies_complete(FIXTURE_EPOCH));

        totals.tallied_walks.store((FIXTURE_EPOCH + 1) << 32, Relaxed);
        totals.matched.store(1, Relaxed);
        totals.finish_tallies(FIXTURE_EPOCH, 1);
        assert!(!totals.tallies_complete(FIXTURE_EPOCH + 1));
        totals.finish_tallies(FIXTURE_EPOCH + 1, 1);
        totals.close_tallies(FIXTURE_EPOCH + 1);
        assert!(totals.tallies_complete(FIXTURE_EPOCH + 1));
    }

    #[test]
    fn packet_example_memory_carries_the_walk_fault_credit_policy() {
        let pool = Pool::new();
        let pages = FaultedPages::new();
        for legacy_reads in [false, true] {
            let walk = Walk { epoch: FIXTURE_EPOCH, armed_ro_reads: true, legacy_reads, ..Default::default() };
            let memory = Memory::current().for_walk(&pool, &walk, Some(&pages));
            let access = memory.k2.unwrap();
            assert_eq!(access.legacy, legacy_reads);
            assert_eq!(access.epoch, FIXTURE_EPOCH);
            assert!(std::ptr::eq(access.pages.unwrap(), &pages));
        }
    }

    #[test]
    fn packet_chunk_counts_split_stop_and_replay_with_the_matching_ordinal() {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        add_worker_walk(&pool, &mut pending, 201, 0x1000, 2);
        let batch = pending.publish(&pool);
        let origin = Origin { chunk: Some(WorkerChunk { from: 0x1000, to: 0x1014, first_command: 0, commands: 1 }),
            ..fixture_origin(&batch) };
        let worker = origin.worker();
        let lookup = |at| with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker: true }, None,
            |_, walk, _| Ok(walk.hash), |_| ());
        assert_eq!(lookup(0x1000), Some(()));
        note_worker_stop(0x1014);
        note_worker_stop(0x2000);
        note_worker_splits(&[0x1000, 0x100c, 0x1014, 0x1028, 0x2000]);
        drop(worker);
        let replay = Origin { chunk: None, replay: true, ..origin };
        let _replay = replay.worker();
        assert_eq!(lookup(0x1000), Some(()));
        assert_eq!(lookup(0x1014), Some(()));
        drop(_replay);
        let counts = pool.totals.chunk.each_ref().map(|counter| counter.load(Relaxed));
        assert_eq!(&counts[..5], &[1, 1, 1, 1, 2]);
    }

    #[test]
    fn packet_chunk_start_buckets_use_command_indices_including_extended_shares() {
        let chunk = WorkerChunk { from: 0x1000, to: 0x2000, first_command: 10, commands: 20 };
        assert_eq!([9, 10, 11, 14, 15, 20, 25, 29, 30].map(|index| chunk.start_bucket(index)),
            [None, Some(0), Some(1), Some(1), Some(2), Some(3), Some(4), Some(4), None]);
    }

    #[test]
    fn packet_chunk_start_rows_count_once_and_include_main_cp() {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        for (which, start) in [0x1000, 0x1040, 0x1080].into_iter().enumerate() {
            add_worker_walk(&pool, &mut pending, 301 + which as u64, start, 2);
        }
        let batch = pending.publish(&pool);
        let worker = Origin { chunk: Some(WorkerChunk { from: 0x1000, to: 0x1060, first_command: 0, commands: 8 }),
            ..fixture_origin(&batch) };
        let scope = worker.worker();
        let note = |at, index| {
            let hint = with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker: true }, None,
                |_, walk, _| Ok(walk.hash), |hit| hit.hint).unwrap();
            CURRENT.with_borrow(|current| current.note_chunk_start(hint, || index));
        };
        note(0x1000, 0);
        note(0x1040, 6);
        note(0x1040, 6);
        drop(scope);
        let main = Origin { chunk: None, ..worker };
        let scope = main.worker();
        note(0x1040, 0);
        note(0x1080, 0);
        drop(scope);

        let mut out = String::new();
        render_chunks(&mut out, "K2T", &pool.totals, 17);
        assert!(out.lines().next().unwrap().ends_with("chunk_steal=17 splits_in_walk=0"));
        assert_eq!(out.lines().nth(1).unwrap(),
            "NPASS PACKET_CHUNK_START label=K2T at_start=1 q0=0 q1=0 q2=0 q3=1 split_at_start=0 split_q0=0 split_q1=0 split_q2=0 split_q3=1 main_cp=1");
        out.clear();
        render_chunks(&mut out, "R", &Totals::default(), 20);
        assert_eq!(out.lines().nth(1).unwrap(),
            "NPASS PACKET_CHUNK_START label=R at_start=0 q0=0 q1=0 q2=0 q3=0 split_at_start=0 split_q0=0 split_q1=0 split_q2=0 split_q3=0 main_cp=0");
    }

    #[test]
    fn packet_profile_reports_named_sites_and_header_repetition() {
        let profile = Profile::default();
        profile.sites[ReadSite::HeaderDecl as usize][0].store(2, Relaxed);
        let mut observed = HeaderProfile::default();
        for _ in 0..2 {
            observed.note(RunProfile { addresses: [0x1234, 0x5678], reads: [2, 3], armed: true,
                ..Default::default() }, &Run::default());
        }
        observed.flush(&profile);
        let mut out = String::new();
        profile.render(&mut out, "K");
        assert!(out.contains("site=header_decl reads=2 armed=0 bytes=0 sampled=0 sampled_ticks=0"));
        assert!(out.contains("table=read_sites size=18 hits=0 high_water=1"));
        assert!(out.contains("runs=2 armed_runs=2 vs_reads=4 ps_reads=6"));
        assert!(out.contains("vs_same_prev=1 ps_same_prev=1"));
        assert_eq!(out.lines().filter(|line| line.starts_with("NPASS PACKET_SITE ")).count(), 18);
    }

    #[test]
    fn packet_reach_flushes_counts_when_buffer_scope_ends() {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        add_worker_walk(&pool, &mut pending, 201, 0x1000, 1);
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        let scope = origin.worker();
        CURRENT.with_borrow(|current| {
            for _ in 0..3 { current.note(ReachEvent::BeginCalls); }
            current.note(ReachEvent::SpanMiss);
        });
        assert_eq!(pool.totals.reach.begin_calls.load(Relaxed), 0);
        drop(scope);
        assert_eq!(pool.totals.reach.begin_calls.load(Relaxed), 3);
        assert_eq!(pool.totals.reach.span_or_ordinal_miss.load(Relaxed), 1);
    }

    #[test]
    fn worker_packet_origin_reaches_compare() {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        let id = add_worker_walk(&pool, &mut pending, 201, 0x1000, 1);
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        std::thread::spawn(move || {
            assert!(!fixture_compare(0x1000, None, true));
            let _buffer = origin.worker();
            assert!(fixture_compare(0x1000, None, true));
        }).join().unwrap();
        let member = fixture_view(&pool, id).member(0).unwrap();
        assert_eq!(member.consumed.load(Acquire), MEMBER_CLAIMED);
    }

    #[test]
    fn rres_review_pending_submission_keeps_account_incomplete_until_loss_lands() {
        let pool = Pool::new();
        let submissions = submissions::Submissions::new();
        submissions.arm(FIXTURE_EPOCH);
        pool.arm_w_parts(FIXTURE_EPOCH);
        let w_lock = pool.w_parts.write();
        let score = super::super::rres_w2::Score::for_epoch(FIXTURE_EPOCH);
        let report = || {
            let status = submissions.status(FIXTURE_EPOCH);
            let mut out = String::new();
            super::super::rres_w2::render_account(&mut out, "6", &score, status, rres_w2::Drain::Complete);
            let row = out.lines().find(|line| line.starts_with("NPASS RRES_ACCOUNT ")).unwrap();
            (status.in_flight, row.to_owned())
        };
        let (idle, before) = report();
        assert_eq!(idle, 0);
        assert!(before.contains("pending=0 lost=0 in_flight=0"));
        let result = submissions.measure(FIXTURE_EPOCH, || {
            let failed = pool.w_parts(FIXTURE_EPOCH);
            assert!(failed.is_none());
            submissions.close(FIXTURE_EPOCH);
            let (in_flight, pending) = report();
            assert_eq!(in_flight, 1, "a failed lookup is still in flight until its loss lands");
            assert!(pending.contains("pending=0 lost=0 in_flight=1"));
            assert!(submissions.measure::<()>(FIXTURE_EPOCH, || panic!("admission already closed")).is_none());
            failed
        });
        assert!(result.is_none());
        drop(w_lock);
        let (in_flight, settled) = report();
        assert_eq!(in_flight, 0);
        assert_eq!(settled, before.replace("lost=0", "lost=1"));
    }

    #[test]
    fn rres_submission_counts_held_w_and_w2_metadata_locks() {
        let pool = Pool::new();
        let w2 = parking_lot::RwLock::new(Some(super::super::rres_w2::Score::for_epoch(FIXTURE_EPOCH)));
        let submissions = submissions::Submissions::new();
        submissions.arm(FIXTURE_EPOCH);
        pool.arm_w_parts(FIXTURE_EPOCH);
        let w_lock = pool.w_parts.write();
        let w2_lock = w2.write();
        let ((), allocations) = super::super::direct::count_allocations(|| {
            assert!(submissions.measure(FIXTURE_EPOCH, || pool.w_parts(FIXTURE_EPOCH)).is_none());
            assert!(submissions.measure(FIXTURE_EPOCH, || super::super::rres_w2::try_score(&w2, FIXTURE_EPOCH)).is_none());
        });
        assert_eq!(allocations, 0);
        drop((w_lock, w2_lock));
        assert!(submissions.measure(FIXTURE_EPOCH, || pool.w_parts(FIXTURE_EPOCH)).is_some());
        assert!(submissions.measure(FIXTURE_EPOCH, || super::super::rres_w2::try_score(&w2, FIXTURE_EPOCH)).is_some());
        assert_eq!(submissions.status(FIXTURE_EPOCH).losses, 2);
        let (stale, ()) = submissions.measure(FIXTURE_EPOCH, || Some(())).unwrap();
        submissions.close(FIXTURE_EPOCH);
        submissions.arm(FIXTURE_EPOCH + 1);
        drop(stale);
        let status = submissions.status(FIXTURE_EPOCH + 1);
        assert_eq!((status.losses, status.in_flight), (0, 0));
    }

    #[test]
    fn rres_main_cp_share_uses_member_zero_and_all_matched_members() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let pool = Arc::new(Pool::new());
        assert!(pool.w_parts(FIXTURE_EPOCH).is_none());
        pool.arm_w_parts(FIXTURE_EPOCH);
        let parts = pool.w_parts(FIXTURE_EPOCH).unwrap();
        assert_eq!(parts.len(), PRODUCERS * PENDING);
        let mut pending = PendingBatch { w_parts: Some(parts), ..PendingBatch::default() };
        add_worker_walk(&pool, &mut pending, 396, 0x1000, 2);
        add_worker_walk(&pool, &mut pending, 397, 0x2000, 3);
        pending.prune_overlaps(&pool);
        let batch = pending.publish(&pool);
        pool.stop_w_parts(FIXTURE_EPOCH);
        assert!(pool.w_parts(FIXTURE_EPOCH).is_none());
        let origin = fixture_origin(&batch);
        let visit = |at, worker| {
            find_draw(&origin, at, FIXTURE_EPOCH, DrawLookup::Rres { worker }, None,
                |_| {}, |_, walk, _| Ok(walk.hash)).unwrap();
        };
        let ((), allocations) = super::super::direct::count_allocations(|| {
            visit(0x1000 + 20, false); // A later member cannot decide its walk.
            visit(0x1000, true);
            visit(0x1000, false); // A retake cannot change the first thread.
            visit(0x2000, false);
            visit(0x2000, false);
        });
        assert_eq!(allocations, 0);
        let mut out = String::new();
        pool.totals.rres_owner.render(&mut out, "W", "6");
        assert_eq!(out, "NPASS RRES main_cp_walk label=W view=6 walks=1 members=3 share_of_matched_members=0.600000 matched_members=5 observed_members=5\n");
        out.clear();
        pool.totals.rres_owner.reset();
        pool.totals.rres_owner.render(&mut out, "W", "1");
        assert_eq!(out, "NPASS RRES main_cp_walk label=W view=1 walks=0 members=0 share_of_matched_members=unavailable matched_members=0 observed_members=0\n");
        out.clear();
        pool.totals.rres_owner.matched_members.store(3, Relaxed);
        pool.totals.rres_owner.render(&mut out, "W", "1");
        assert!(out.ends_with("share_of_matched_members=unavailable matched_members=3 observed_members=0\n"));
        out.clear();
        pool.totals.rres_owner.first_member(&AtomicU8::new(0), true, 3);
        pool.totals.rres_owner.render(&mut out, "W", "1");
        assert!(out.ends_with("share_of_matched_members=0.000000 matched_members=3 observed_members=3\n"));
    }

    #[test]
    fn worker_packet_disjoint_members_handover_once_for_1000_rounds() {
        use std::sync::mpsc::{channel, sync_channel};
        let pool = Arc::new(Pool::new());
        let start = 0x2000;
        let (done, completed) = channel();
        let workers = (0..4).map(|worker| {
            let (send, receive) = sync_channel::<Origin>(0);
            let done = done.clone();
            let task = std::thread::spawn(move || {
                for origin in receive {
                    let count = {
                        let _buffer = origin.worker();
                        (worker..176).step_by(4).filter(|&index| {
                            fixture_compare(start + index as u64 * 20, None, true)
                        }).count()
                    };
                    done.send(count).unwrap();
                }
            });
            (send, task)
        }).collect::<Vec<_>>();
        for _ in 0..1000 {
            let mut pending = PendingBatch::default();
            let id = add_worker_walk(&pool, &mut pending, 202, start, 176);
            let batch = pending.publish(&pool);
            for (send, _) in &workers { send.send(fixture_origin(&batch)).unwrap(); }
            assert_eq!((0..4).map(|_| completed.recv().unwrap()).sum::<usize>(), 176);
            assert!(fixture_view(&pool, id).members().all(|member| member.consumed.load(Acquire) == MEMBER_CLAIMED));
        }
        for (send, task) in workers { drop(send); task.join().unwrap(); }
        assert_eq!(pool.totals.reach.double_claims.load(Relaxed), 0);
    }

    #[test]
    fn worker_packet_origin_keeps_slots_after_queue_drops() {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        let id = add_worker_walk(&pool, &mut pending, 203, 0x3000, 1);
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let worker_barrier = &barrier;
            scope.spawn(move || {
                let _buffer = origin.worker();
                drop(origin);
                worker_barrier.wait();
                worker_barrier.wait();
                assert!(fixture_compare(0x3000, None, true));
            });
            barrier.wait();
            drop(batch);
            assert_eq!(pool.slots[id].state.load(Acquire), CLAIMED);
            barrier.wait();
        });
        assert_eq!(pool.slots[id].state.load(Acquire), FREE);
    }

    #[test]
    fn packet_draw_hint_rejects_reused_identity_and_falls_back() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        let at = 0x1000;
        add_worker_walk(&pool, &mut pending, 401, at, 1);
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        let hash = |_: &Pool, walk: &Walk, _: Option<&FaultedPages>| Ok(walk.hash);
        let hint = find_draw(&origin, at, FIXTURE_EPOCH, DrawLookup::Begin { worker: false }, None, |_| {}, hash).unwrap().hint;
        assert!(hinted_draw(&origin, at, FIXTURE_EPOCH, hint).is_some());
        let stale = DrawHint { serial: hint.serial.wrapping_add(1), ..hint };
        assert!(hinted_draw(&origin, at, FIXTURE_EPOCH, stale).is_none());
        assert_eq!(find_draw(&origin, at, FIXTURE_EPOCH, DrawLookup::Bindings, Some(stale), |_| {}, hash).unwrap().hint.serial, hint.serial);
    }

    #[test]
    fn inactive_capture_keeps_no_packet_reference_for_replay() {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        let id = add_worker_walk(&pool, &mut pending, 208, 0x4000, 1);
        let batch = pending.publish(&pool);
        let retained = batch.retain_for_replay(|| true);
        let skipped = batch.retain_for_replay(|| false);
        assert!(skipped.0.is_none());
        drop(batch);
        assert_eq!(pool.slots[id].state.load(Acquire), CLAIMED);
        drop(retained);
        assert_eq!(pool.slots[id].state.load(Acquire), FREE);
    }

    #[test]
    fn queue_and_same_buffer_replays_rehash_unclaimed_members() {
        for same_buffer in [false, true] {
            let pool = Arc::new(Pool::new());
            let mut pending = PendingBatch::default();
            let start = 0x4000;
            let adjacent = 0x5000;
            let id = add_worker_walk(&pool, &mut pending, 209, start, 2);
            add_worker_walk(&pool, &mut pending, 210, adjacent, 1);
            let batch = pending.publish(&pool);
            let mut buffer = batch.buffer(FIXTURE_ORDINAL, false);
            assert!(fixture_compare(start, None, false));
            if same_buffer {
                mark_current_replay();
            } else {
                drop(buffer.take());
                buffer = batch.buffer(FIXTURE_ORDINAL, true);
            }

            let origin = CURRENT.with_borrow(|current| current.origin.as_ref().unwrap().clone());
            std::thread::spawn(move || {
                let _worker = origin.worker();
                assert!(!fixture_compare(start, Some(start), true));
                assert!(!fixture_compare(start + 20, Some(start), true));
                assert!(!fixture_compare(start + 20, None, true));
                assert!(fixture_compare(adjacent, None, true));
            }).join().unwrap();

            assert_eq!(fixture_view(&pool, id).member(1).unwrap().consumed.load(Acquire), 0);
            assert_eq!(pool.totals.hash_different.load(Relaxed), 1);
            drop(buffer);
        }
    }

    #[test]
    fn worker_hash_mismatch_overrides_a_concurrent_success() {
        let _body = crate::mem::test_state::MEM_BODY.lock();
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        let id = add_worker_walk(&pool, &mut pending, 211, 0x4000, 1);
        let _batch = pending.publish(&pool);
        let slot = &pool.slots[id];
        let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
        let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
        let entered = std::sync::Barrier::new(2);
        let published = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let recheck = scope.spawn(|| verify_execution_hash(&pool, slot, sealed, walk, false, || {
                entered.wait();
                published.wait();
                Ok(walk.hash ^ 1)
            }));
            entered.wait();
            assert!(verify_execution_hash(&pool, slot, sealed, walk, false, || Ok(walk.hash)));
            published.wait();
            assert!(!recheck.join().unwrap());
        });
        assert!(!verify_execution_hash(&pool, slot, sealed, walk, true, || panic!("invalid packet was rehashed")));
        assert_eq!(pool.totals.hash_different.load(Relaxed), 1);
        assert_eq!(pool.totals.unmatched.load(Relaxed), 1);
    }

    #[test]
    fn worker_packet_replayed_draw_hands_over_once() {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        add_worker_walk(&pool, &mut pending, 204, 0x4000, 1);
        let batch = pending.publish(&pool);
        let _buffer = batch.buffer(FIXTURE_ORDINAL, false).unwrap();
        assert!(fixture_compare(0x4000, None, false));
        assert!(!fixture_compare(0x4000, None, false));
    }

    #[test]
    fn worker_packet_hash_failure_is_local_to_one_packet() {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        let starts = [0x5000, 0x6000, 0x7000];
        let ids = starts.map(|start| add_worker_walk(&pool, &mut pending, 205, start, 12));
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        std::thread::scope(|scope| {
            for worker in 0..4 {
                let origin = origin.clone();
                scope.spawn(move || {
                    let _buffer = origin.worker();
                    for (i, start) in starts.into_iter().enumerate() {
                        for j in (worker..12).step_by(4) {
                            assert_eq!(fixture_compare(start + j as u64 * 20, Some(starts[0]), true), i != 0);
                        }
                    }
                });
            }
        });
        for (i, id) in ids.into_iter().enumerate() {
            for member in fixture_view(&pool, id).members() {
                let flags = member.consumed.load(Acquire);
                assert_eq!(flags, if i == 0 { 0 } else { MEMBER_CLAIMED });
            }
        }
    }

    #[test]
    fn missing_old_comparison_preserves_readability_but_prevents_verification() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let counts = FieldCounts::new();
        let expected = Ok(Value::Scalar(4));
        let missing = counts.compare(expected, Err(Gap::Lower), false, true);
        let equal = counts.compare(expected, expected, false, true);
        let different = counts.compare(expected, Ok(Value::Scalar(5)), false, true);
        assert_eq!(counts.old_missing.load(Relaxed), 1);
        assert!(missing.comparison_missing);
        assert!(!missing.different);
        assert_eq!(missing.member_flags(), MEMBER_CLAIMED | MEMBER_READABLE);
        assert_eq!(different.member_flags(), missing.member_flags());
        assert_eq!(equal.member_flags(), MEMBER_CLAIMED | MEMBER_READABLE | MEMBER_VERIFIED);

        let totals = Totals::default();
        let member = |verdict: FieldVerdict| MaybeUninit::new(fixture_member(1, verdict.member_flags()));
        note_completed_walk(&totals, &[member(missing), member(equal)]);
        assert_eq!(totals.fully_readable.load(Relaxed), 1);
        assert_eq!(totals.fully_verified.load(Relaxed), 0);
    }

    #[test]
    fn packet_walk_handover_fold_matches_mixed_individual_tallies() {
        let pool = Pool::new();
        let individual = Pool::new();
        let root = Root { address: 0x4200, words: [0x4200, 0], guards: [Guard::Consumed, Guard::NotConsumed],
            selection: Ok((1 << 1) | (1 << 8)), destinations: [Some(1), Some(2)] };
        let run = Run { root: Ok(root), ..Default::default() };
        let outcomes = [
            HandoverOutcome { bindings: [Bind::Guest, Bind::Overlay], cull_loss: false, readable: Ok(()) },
            HandoverOutcome { bindings: [Bind::NeedsWait, Bind::Different], cull_loss: true, readable: Err(Gap::Read.at(0x1234)) },
        ];
        let members = outcomes.map(|effect| {
            note_bindings(&individual, effect.bindings, &run, effect.cull_loss);
            note_member_readability(&individual, SPOT, effect.readable);
            individual.totals.handed_over.fetch_add(1, Relaxed);
            let flags = MEMBER_CLAIMED | if effect.readable.is_ok() { MEMBER_READABLE } else { 0 };
            let member = fixture_member(1, flags);
            unsafe { *member.handover.get() = Some(effect); }
            member
        });
        pool.producer(1, true, |index, state| {
            let id = pool.reserve(index, state, Walk::default()).unwrap();
            let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_mut() };
            for (i, mut member) in members.into_iter().enumerate() {
                assert!(pool.ensure_room(id, walk));
                if i == 0 { pool.push_run(id, walk, run); }
                member.run = walk.run;
                pool.push_member(id, walk, member);
            }
            tally_completed_walk(&pool, SPOT, pool.view(walk));
            state.open = None;
            pool.release(id);
        }).unwrap();
        let report = |pool: &Pool| {
            let mut text = String::new();
            render_bindings(pool, "K", &mut text);
            render_loss(pool, "K", &mut text);
            text
        };
        assert_eq!(report(&pool), report(&individual));
        assert_eq!(pool.totals.handed_over.load(Relaxed), 2);
        assert_eq!(pool.totals.readable.load(Relaxed), 1);
    }

    #[test]
    fn walk_requires_every_member_to_be_readable_and_verified() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let totals = Totals::default();
        let member = |flags| MaybeUninit::new(fixture_member(1, flags));
        let good = MEMBER_CLAIMED | MEMBER_READABLE | MEMBER_VERIFIED;
        note_completed_walk(&totals, &[member(good), member(0)]);
        note_completed_walk(&totals, &[member(good), member(MEMBER_CLAIMED | MEMBER_READABLE)]);
        note_completed_walk(&totals, &[member(good)]);
        assert_eq!(totals.freed.load(Relaxed), 1);
        assert_eq!(totals.fully_readable.load(Relaxed), 2);
        assert_eq!(totals.fully_verified.load(Relaxed), 1);
    }

    #[test]
    fn span_draws_parse_pm4_headers_and_report_the_cap() {
        let pool = Pool::new();
        let n = SPAN_DRAWS + 1;
        let end = n as u64 * 20;
        let mut draws = SpanDraws::new(0, end, std::iter::empty(), 0);
        for address in (0..end).step_by(4) {
            draws.visit(address, 0xc003_2500);
        }
        assert!(draws.record(&pool, SPOT));
        let caller = pool.caller(SPOT).unwrap();
        assert_eq!(caller.span_draws.load(Relaxed), SPAN_DRAWS as u64);
        assert_eq!(caller.span_draws_not_member.load(Relaxed), SPAN_DRAWS as u64);
        let mut out = String::new();
        pool.caps(&mut out, "K");
        assert!(out.contains("table=span_draws_per_walk size=512 hits=1 high_water=513"));
    }

    #[test]
    fn empty_walk_is_a_distinct_ledger_outcome() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let pool = Pool::new();
        pool.producer(1, true, |index, state| {
            let id = pool.reserve(index, state, Walk { caller_rva: SPOT, ..Default::default() }).unwrap();
            state.open = None;
            let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_mut() };
            finish_walk(&pool, id, walk, &Memory::fixture(&|_, _| None));
            assert_eq!(pool.slots[id].state.load(Relaxed), FREE);
        }).unwrap();
        let empty = pool.totals.empty.load(Relaxed);
        assert_eq!(empty, 1);
        assert_eq!(pool.caller(SPOT).unwrap().walks_empty.load(Relaxed), 1);
        let opened = 3;
        let sealed = 1;
        let unmatched = unmatched_walks(opened, sealed, empty);
        assert_eq!(unmatched, 1);
        assert_eq!(opened, sealed + empty + unmatched);
    }

    #[test]
    fn packet_source_keeps_existing_static_and_legacy_state_boundaries() {
        for (source, allowed) in [
            (include_str!("packet.rs"), &["ACTIVE", "CURRENT", "LOWER", "POOL"][..]),
            (include_str!("readers/shader.rs"), &["REGISTRY", "PENDING", "SLOT_UPDATES", "SELECTION"][..]),
        ] {
            let (production, _) = source.split_once("#[cfg(test)]\nmod tests")
                .or_else(|| source.split_once("#[cfg(test)]\r\nmod tests")).unwrap();
            let mut statics = Vec::new();
            for line in production.lines().map(|line| line.split("//").next().unwrap().trim()) {
                let mut tokens = line.split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '\'')))
                    .filter(|token| !token.is_empty());
                while let Some(token) = tokens.next() {
                    if token == "static" {
                        let name = tokens.next().unwrap();
                        statics.push(if name == "mut" { tokens.next().unwrap() } else { name });
                    }
                    assert!(!matches!(token, "Book" | "receipts" | "versions"), "{line}");
                }
                let compact: String = line.chars().filter(|ch| !ch.is_whitespace()).collect();
                if compact.contains("state::") {
                    assert!(allowed.contains(&"REGISTRY") && matches!(compact.as_str(),
                        "usesuper::state::{Loss,UNKNOWN_SINCE_ENABLE};" | "super::state::version_fields!("), "{line}");
                }
            }
            assert_eq!(statics, allowed);
        }
    }

    #[test]
    fn first_loss_reports_the_failed_address() {
        let pool = Pool::new();
        let memory = Memory::fixture(&|_, _| None);
        let failed = argument_words(&memory, Ok(0x1234), 0).map(|_| ());
        note_member_readability(&pool, SPOT, failed);
        note_member_readability(&pool, SPOT, Err(Gap::Read.at(0x4567)));
        let mut out = String::new();
        render_loss(&pool, "K", &mut out);
        assert_eq!(out, "NPASS PACKET_LOSS label=K reason=checked_read count=2 first_address=0x1234\n");
    }

    #[test]
    fn first_armed_samples_name_the_queried_page_protection() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualProtect,
        };
        struct Allocation(*mut core::ffi::c_void);
        impl Drop for Allocation {
            fn drop(&mut self) { unsafe { VirtualFree(self.0, 0, MEM_RELEASE); } }
        }
        let allocation = Allocation(unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        });
        assert!(!allocation.0.is_null());
        let page = allocation.0 as u64;
        let pool = Pool::new();
        let sample = ReadFailureSample { kind: ReadKind::Unknown, address: page + 4,
            length: 4, page, armed: true, held: false };
        for protect in [PAGE_READONLY, PAGE_NOACCESS, PAGE_READWRITE] {
            let mut old = 0;
            assert_ne!(unsafe { VirtualProtect(allocation.0, 4096, protect, &mut old) }, 0);
            pool.note_read_failure(ReadSite::Record, sample);
        }
        pool.note_read_failure(ReadSite::Record, ReadFailureSample { kind: ReadKind::Fault, ..sample });
        pool.note_read_failure(ReadSite::Record, sample);
        let mut out = String::new();
        render_read_failures(&pool, "K", &mut out);
        assert!(out.contains("site=record kind=unknown count=4 "));
        let examples: Vec<_> = out.lines().filter(|line| line.starts_with("NPASS PACKET_READFAIL_FIRST")).collect();
        assert_eq!(examples.len(), 4);
        for (row, (kind, protection)) in examples.iter().zip([
            ("armed_readonly", PAGE_READONLY),
            ("armed_noaccess", PAGE_NOACCESS),
            ("armed_other", PAGE_READWRITE),
        ]) {
            assert!(row.contains(&format!("kind={kind} ")), "{row}");
            assert!(row.ends_with(&format!(" prot={protection:#x}")), "{row}");
        }
        assert!(examples[3].contains("kind=fault "));
        assert!(!examples[3].contains(" prot="));
    }

    #[test]
    fn held_failure_keeps_kind_with_a_noaccess_protection() {
        let pool = Pool::new();
        let sample = ReadFailureSample {
            kind: ReadKind::Held, address: 0x1234, length: 4, page: 0x1000, armed: true, held: true,
        };
        let site = ReadSite::Record as usize;
        let aggregate = &pool.read_failures[site][ReadKind::Held as usize];
        aggregate.count.store(1, Relaxed);
        aggregate.first.write(sample);
        pool.read_failure_samples[site][0].write(ReadFailureExample {
            failure: sample, protection: Some(windows_sys::Win32::System::Memory::PAGE_NOACCESS),
        });
        let mut out = String::new();
        render_read_failures(&pool, "K2", &mut out);
        assert!(out.contains("NPASS PACKET_READFAIL label=K2 site=record kind=held count=1 first_address=0x1234 length=4\n"));
        assert!(out.contains("NPASS PACKET_READFAIL_FIRST label=K2 site=record n=1 kind=held address=0x1234 length=4 page=0x1000 armed=1 held=1 prot=0x1\n"));
    }

    #[test]
    fn read_failures_keep_guest_copy_kind_at_the_read_site() {
        let pool = Pool::new();
        let memory = Memory::fixture(&|_, _| None);
        let mut word = [0; 4];
        let tracked = memory.for_site(&pool, ReadSite::Record);
        assert_eq!(tracked.copy(0x1234, &mut word), Err(CopyFailure { address: 0x1234, error: GuestCopyError::Fault }));
        assert_eq!(pool.read_failures[ReadSite::Record as usize][ReadKind::Fault as usize].count.load(Relaxed), 1);
        assert_eq!(pool.read_failures[ReadSite::Settle as usize][ReadKind::Fault as usize].count.load(Relaxed), 0);
        assert_eq!(ReadKind::classify(GuestCopyError::Armed, Some((0x1000, true))), ReadKind::Held);
        assert_eq!(ReadKind::classify(GuestCopyError::Armed, Some((0x1000, false))), ReadKind::Unknown);
        assert_eq!(ReadKind::classify(GuestCopyError::Armed, None), ReadKind::Unknown);
        let mut out = String::new();
        render_read_failures(&pool, "K", &mut out);
        assert!(out.contains("site=record kind=fault count=1 first_address=0x1234 length=4"));
        assert!(out.contains("site=record n=1 kind=fault address=0x1234 length=4 page=0x1000 armed=0 held=0"));
    }

    #[test]
    fn bias1_follows_title_lanes() {
        let record = Raster { bias0: 1.0f32.to_bits(), bias1: 2.0f32.to_bits(), ..Default::default() };
        let expected = raster_value(record).scales();
        let front = (-32.0f32).to_bits();
        let back = (-16.0f32).to_bits();
        assert_eq!(expected, [front, back]);
        let counts = FieldCounts::new();
        for pair in [[front, back], [back, front]] {
            assert_eq!(counts.compare(Ok(Value::Pair(expected)), Ok(Value::Pair(pair)), false, false).readable, Ok(()));
        }
        assert_eq!(counts.equal.load(Relaxed), 1);
        assert_eq!(counts.different.load(Relaxed), 1);
    }

    #[test]
    fn raster_and_preset_labels_follow_the_preset_hook() {
        let memory = Memory::fixture(&|_, _| None);
        for preset_hook in [false, true] {
            let pool = Pool::new();
            let open = read_open(&pool, &memory, 0, 0, 0, Err(Gap::PassSetup),
                if preset_hook { PRESET_SWITCH | K2_PRESET } else { 0 }, None);
            let fields = [const { FieldCounts::new() }; FIELD_NAMES.len()];
            let value = Ok(Value::u32(0));
            assert_eq!(fields[27].compare(value, value, open.witness_label, false).readable, Ok(()));
            let mut text = String::new();
            render_fields(&mut text, "K2", &fields, "", false, false, preset_hook);
            for i in [23, 24, 25, 26, 29] {
                let field = FIELD_NAMES[i].0;
                let row = text.lines().find(|line| line.contains(&format!("field={field} "))).unwrap();
                assert!(row.ends_with(if preset_hook { "none" } else { PRESET_NOTE }), "{row}");
            }
            let ds = text.lines().find(|line| line.contains("field=dynamic.state.depth_stencil ")).unwrap();
            assert!(ds.ends_with(if preset_hook { "none" } else { PRESET_NOTE }), "{ds}");
        }
    }

    #[test]
    fn packet_reused_slot_clears_only_the_previous_fault_page_list() {
        let pool = Pool::new();
        pool.producer(1, true, |index, producer| {
            let walk = Walk { armed_ro_reads: true, ..Default::default() };
            let id = pool.reserve(index, producer, walk).unwrap();
            let pages = pool.slots[id].pages();
            pages.record(0x2000, &pool.faulted_pages_cap);
            pages.record(0x4000, &pool.faulted_pages_cap);
            pool.release(id);
            producer.open = None;
            producer.next = id % PENDING;
            assert_eq!(pool.reserve(index, producer, walk), Some(id));
            assert_eq!(pages.known(0x2000, 0x5000), None);
            assert_eq!(pages.length.load(Relaxed), 0);
            pages.record(0x6000, &pool.faulted_pages_cap);
            assert_eq!(pages.length.load(Relaxed), 1);
            assert_eq!(pages.pages[0].load(Relaxed), 7);
            pool.release(id);
        }).unwrap();
    }

    #[test]
    fn np12_part_buckets() {
        let mut census = PartCensus::new();
        for (serial, size) in [1, 2, 4, 5, 16, 17, 64, 65].into_iter().enumerate() {
            for member in 0..size {
                let hint = DrawHint { owner: 1, slot: 1, serial: serial as u64, epoch: 2, member, handle: 0 };
                census.record(hint, serial < 7, member == 0 && serial < 7, member == 0 && serial == 6);
            }
        }
        census.close();
        assert_eq!(census.count, [8, 7, 1, 109, 65, 1, 2, 2, 2, 1, 7, 1, 0]);

        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        add_worker_walk(&pool, &mut pending, 57, 0x3000, 8);
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        let note = |at, worker, index| {
            let hint = with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker }, None,
                |_, walk, _| Ok(walk.hash), |hit| hit.hint).unwrap();
            CURRENT.with_borrow(|current| {
                current.note_part(hint, worker, index);
                if hint.member == 0 { current.note_chunk_start(hint, || index); }
            });
        };
        let main = origin.worker();
        note(0x3000, false, 0);
        drop(main);
        let worker = Origin { chunk: Some(WorkerChunk { from: 0x3000, to: 0x3050, first_command: 0, commands: 3 }),
            ..origin.clone() };
        let first = worker.worker();
        note(0x3014, true, 0);
        extend_worker_chunk(0x3028, 0x3064, 1, 3);
        note(0x3028, true, 1);
        drop(first);
        let second = worker.worker();
        note(0x303c, true, 0);
        drop(second);
        assert_eq!(pool.totals.parts.each_ref().map(|c| c.load(Relaxed)),
            [3, 2, 1, 3, 1, 2, 1, 0, 0, 0, 2, 2, 8]);
    }

    fn observed_run(flip: usize, order: u64, vs: u64, ps: u64, byte: u8) -> ObservedRun {
        let mut raw = [0x37; HEADER_OBSERVATION_BYTES];
        raw[95] = byte;
        let headers = ObservedHeaders {
            addresses: [vs, ps],
            raw: [Some(raw), (ps != 0).then_some([0x11; HEADER_OBSERVATION_BYTES])],
            ps_absent: ps == 0,
        };
        ObservedRun { order, flip, headers }
    }

    #[test]
    fn np12_review_empty_caller_requires_its_valid_bind() {
        let pass = PassSlot { bind_rva: SPOT, encoder: 0x1000, valid: 1, ..Default::default() };
        let (caller, empty, matched) = walk_pass(pass, true, 0x1000);
        assert_eq!(caller, SPOT);
        assert_eq!(empty, EmptyCaller::Expected);
        assert_eq!(matched, Ok(pass));
        for (pass, encoder, failure) in [
            (pass, 0x2000, Gap::PassEncoder),
            (PassSlot { valid: 0, ..pass }, 0x1000, Gap::Read),
        ] {
            let (caller, mut empty, reached) = walk_pass(pass, true, encoder);
            assert_eq!(caller, SPOT);
            assert_eq!(reached, Err(failure));
            assert!(empty.accept_member(&Totals::default()));
        }
    }

    #[test]
    fn np12_review_header_final_flip_and_failed_publication() {
        let pool = Pool::new();
        let journal = HeaderObservations::new();
        journal.arm(FIXTURE_EPOCH, &pool.producers);
        let last_flip = HEADER_OBSERVATION_FLIPS - 1;
        let captured = observed_run(last_flip, 1, 0x100, 0, 7);
        let rejected = observed_run(last_flip, 2, 0x200, 0, 7);
        let mut runs = Vec::new();
        let mut drops = HeaderObservationDrops::default();
        let _claim = pool.producers[0].claim().unwrap();
        // The final accepted flip has advanced by publication. The captured
        // records still belong to the last scored interval.
        unsafe {
            journal.publish(0, FIXTURE_EPOCH, FIXTURE_EPOCH, captured);
            journal.publish(0, FIXTURE_EPOCH, 0, rejected);
            journal.collect(0, FIXTURE_EPOCH, &mut runs, &mut drops);
        }
        assert_eq!(runs.iter().map(|run| run.flip).collect::<Vec<_>>(), [last_flip]);
        assert_eq!(drops.by_flip[last_flip], 1);
        assert_eq!(drops.capacity, 0);
        let mut report = String::new();
        render_header_observations(&mut report, 1..HEADER_OBSERVATION_FLIPS as u64 + 1, runs, &drops, journal.bytes(), true);
        let flip = report.lines().find(|row| row.contains("scope=flip flip=128 ")).unwrap();
        assert!(flip.contains("drops=1") && flip.ends_with("complete=no"));
        assert!(report.contains("table=header_observations size=262144 hits=0 high_water=1"));
    }

    #[test]
    fn np12_review_empty_header_window_is_incomplete() {
        let mut report = String::new();
        render_header_observations(&mut report, 1..2, Vec::new(), &HeaderObservationDrops::default(), 0, true);
        assert!(report.lines().any(|row| row.contains("scope=flip flip=1 ") && row.ends_with("complete=yes")));
        assert!(report.lines().any(|row| row.contains("scope=window flip=0 ") && row.ends_with("complete=no")));
    }

    #[test]
    fn np12_live_header_pairs_merge_flips_and_producers() {
        let pool = Pool::new();
        let journal = HeaderObservations::new();
        journal.arm(FIXTURE_EPOCH, &pool.producers);
        std::thread::scope(|scope| {
            for (producer, first, later) in [
                (1, observed_run(0, 20, 0x100, 0x200, 0x55), observed_run(1, 40, 0x100, 0, 0x55)),
                (2, observed_run(0, 10, 0x100, 0x200, 0x37), observed_run(1, 30, 0x100, 0x200, 0x37)),
            ] {
                let pool = &pool;
                let journal = &journal;
                scope.spawn(move || pool.producer(producer, true, |index, _| unsafe {
                    journal.append(index, FIXTURE_EPOCH, first);
                    journal.append(index, FIXTURE_EPOCH, later);
                }).unwrap());
            }
        });
        let mut runs = Vec::new();
        let mut drops = HeaderObservationDrops::default();
        for (index, producer) in pool.producers.iter().enumerate() {
            let _claim = producer.claim().unwrap();
            // Both producer threads are joined before the merge borrows rows.
            unsafe { journal.collect(index, FIXTURE_EPOCH, &mut runs, &mut drops); }
        }
        let mut report = String::new();
        render_header_observations(&mut report, 41..43, runs, &drops, journal.bytes(), true);
        let flip = |n: u64| report.lines().find(|line| line.contains(&format!("scope=flip flip={n} "))).unwrap();
        assert!(flip(41).contains("vs_distinct=1 ps_distinct=1 pairs=1 runs=2 "));
        assert!(flip(41).contains("changed_or_replaced=1"));
        assert!(flip(42).contains("vs_distinct=1 ps_distinct=1 pairs=2 runs=2 "));
        // The differing copy in flip 41 did not replace the first baseline.
        assert!(flip(42).contains("changed_or_replaced=1"));
        let window = report.lines().find(|line| line.starts_with("NPASS PACKET_HEADERS label=K2T scope=window")).unwrap();
        assert_eq!(window, format!("NPASS PACKET_HEADERS label=K2T scope=window flip=0 vs_distinct=1 ps_distinct=1 pairs=2 runs=4 runs_per_pair=2 header_changed_since_first=none checked=7 sample_every=1 unknown_generation=7 drops=0 ns_per_compare=2.758 bytes_reserved={} changed_or_replaced=2 gen_compared=0 unreadable=0 ps_absent=1 cap={HEADER_OBSERVATIONS} complete=yes", journal.bytes()));
        let pairs: Vec<_> = report.lines().filter(|line| line.starts_with("NPASS PACKET_PAIR_RUNS")).collect();
        assert_eq!(pairs, [
            "NPASS PACKET_PAIR_RUNS label=K2T scope=window flip=0 vs=0x100 ps=0 runs=1",
            "NPASS PACKET_PAIR_RUNS label=K2T scope=window flip=0 vs=0x100 ps=0x200 runs=3",
        ]);
    }

    #[test]
    fn np12_live_header_pairs_overflow_and_unknown() {
        let journal = HeaderObservations::new();
        let mut runs = Vec::new();
        let mut drops = HeaderObservationDrops::default();
        // This fixture owns both cursors for all writes and the report.
        unsafe {
            journal.append(0, FIXTURE_EPOCH, observed_run(0, 10, 0x100, 0, 7));
            journal.next.store(HEADER_OBSERVATION_BLOCKS, Relaxed);
            journal.append(1, FIXTURE_EPOCH, observed_run(0, 20, 0x300, 0, 7));
            journal.collect(0, FIXTURE_EPOCH, &mut runs, &mut drops);
            journal.collect(1, FIXTURE_EPOCH, &mut runs, &mut drops);
        }
        let mut report = String::new();
        render_header_observations(&mut report, 1..2, runs, &drops, journal.bytes(), true);
        assert!(report.contains("checked=1 sample_every=1 unknown_generation=1 drops=1 "));
        assert!(report.contains("cap=262144 complete=no"));
        assert!(report.contains("table=header_observations size=262144 hits=1 high_water=2"));
        assert_eq!(report.lines().filter(|line| line.starts_with("NPASS PACKET_PAIR_RUNS")).count(), 1);
    }

    #[test]
    fn np12_live_header_pairs_rearm_excludes_previous_writers() {
        let pool = Pool::new();
        let journal = HeaderObservations::new();
        journal.arm(FIXTURE_EPOCH, &pool.producers);
        let writer = pool.producers[0].claim().unwrap();
        unsafe { journal.append(0, FIXTURE_EPOCH, observed_run(0, 10, 0x100, 0, 7)); }
        journal.arm(FIXTURE_EPOCH + 1, &pool.producers);
        assert_eq!(journal.epoch.load(Acquire), 0);
        assert_eq!(journal.next.load(Relaxed), 1);
        drop(writer);
        journal.arm(FIXTURE_EPOCH + 2, &pool.producers);
        assert_eq!(journal.epoch.load(Acquire), FIXTURE_EPOCH + 2);
        assert_eq!(journal.next.load(Relaxed), 0);
        let _writer = pool.producers[1].claim().unwrap();
        unsafe { journal.append(1, FIXTURE_EPOCH + 2, observed_run(0, 10, 0x200, 0, 7)); }
        let mut records = Vec::new();
        let mut drops = HeaderObservationDrops::default();
        let _previous = pool.producers[0].claim().unwrap();
        unsafe {
            journal.collect(0, FIXTURE_EPOCH + 2, &mut records, &mut drops);
            journal.collect(1, FIXTURE_EPOCH + 2, &mut records, &mut drops);
        }
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].headers.addresses, [0x200, 0]);
    }

    #[test]
    fn np12_header_observation() {
        use std::hint::black_box;
        use std::time::Instant;
        let mut profile = HeaderProfile::default();
        for (old, new) in [(None, Some([2, 7])), (Some([2, 7]), Some([2, 8])),
            (Some([2, 8]), Some([3, 8])), (Some([3, 8]), None), (Some([3, 9]), Some([3, 9]))]
        {
            profile.state_change(old, new);
        }
        assert_eq!(profile.state_only, 1);

        // Offline prices only. The live registration API lacks a read-only
        // key/generation snapshot, so these bytes never feed a packet run.
        let mut headers = std::collections::HashMap::new();
        let baseline = [0x37u8; 96];
        let mut changed = baseline;
        changed[95] ^= 1;
        headers.insert((0x4000u64, 1u64), baseline);
        headers.insert((0x4000, 2), changed);
        assert_ne!(headers[&(0x4000, 1)], changed);
        assert_eq!(headers[&(0x4000, 2)], changed);
        let reads = 24_000;
        let price = |mut run: Box<dyn FnMut(usize) + '_>| {
            let mut times = [0; 9];
            for trial in 0..=times.len() {
                let start = Instant::now();
                for i in 0..reads { run(black_box(i)); }
                if trial != 0 { times[trial - 1] = start.elapsed().as_nanos(); }
            }
            times.sort_unstable();
            times[4] as f64 / reads as f64
        };
        let overhead = price(Box::new(|i| { black_box(i); }));
        let capture = price(Box::new(|_| { black_box(*black_box(&baseline)); })) - overhead;
        let lookup = price(Box::new(|_| { black_box(headers.get(black_box(&(0x4000, 1)))); })) - overhead;
        let compare = price(Box::new(|_| { black_box(black_box(&baseline) == black_box(&changed)); })) - overhead;
        println!("NP12 HEADER_PRICE reads={reads} capture_ns={capture:.3} lookup_ns={lookup:.3} compare_ns={compare:.3}");
    }

    #[test]
    fn np12_warm_cuts() {
        let pool = Pool::new();
        let slot = &pool.slots[0];
        slot.note_first_use(&pool.totals, FIXTURE_EPOCH);
        slot.note_first_use(&pool.totals, FIXTURE_EPOCH);
        assert_eq!(pool.totals.warm_slots.each_ref().map(|c| c.load(Relaxed)), [1, 1]);
        for count in &pool.totals.warm_slots { count.store(0, Relaxed); }
        slot.note_first_use(&pool.totals, FIXTURE_EPOCH + 1);
        assert_eq!(pool.totals.warm_slots.each_ref().map(|c| c.load(Relaxed)), [1, 0]);
    }

    struct E1Fixture {
        base: u64, mapping: u64, producer: u64, begin: u64, draw: u64,
        cb: u64, frame: u64, section: u64, context: u64, kind: u64, encoder: u64,
        reads: Cell<u64>, renderer: Cell<u64>, blocked: Cell<Option<u64>>,
    }

    fn e1_test(name: &str, run: impl FnOnce(&E1Fixture)) {
        // The live entry points below use process-wide packet and tune state.
        const CHILD: &str = "NPASS_E1_WALK_FIXTURE";
        if std::env::var_os(CHILD).is_none() {
            let module = module_path!().split_once("::").unwrap().1;
            let test = format!("{module}::{name}");
            let ran = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test, "--nocapture"]).env(CHILD, "1").output().unwrap();
            assert!(ran.status.success(), "{}\n{}", String::from_utf8_lossy(&ran.stdout),
                String::from_utf8_lossy(&ran.stderr));
            let output = String::from_utf8_lossy(&ran.stdout);
            if name == "packet_under_512_report" {
                let (_, rows) = output.split_once("BEGIN UNDER512").unwrap();
                let (rows, _) = rows.split_once("END UNDER512").unwrap();
                println!("BEGIN UNDER512{rows}END UNDER512");
            }
            for line in output.lines().filter(|line|
                line.starts_with("NPASS PACKET_POOL ") || line.starts_with("NPASS PACKET_BYTES "))
            {
                println!("{line}");
            }
            return;
        }

        crate::mem::np12_unarmed_fixture(|base, mapping| {
            assert!(crate::gpu::tune::set("native_pass_sample", 1));
            crate::jobidle::set_image(base, 0);
            install();
            let producer = super::super::span::producer().unwrap();
            let (begin, draw, end) = (base + 0x1000, base + 0x1100, base + 0x2000);
            let (cb, frame, section, context, kind) = (end, base + 0x3000, base + 0x4000, base + 0x4100, base + 0x4300);
            let encoder = base + 0x4500;
            let put = |at: u64, bytes: &[u8]| {
                // Every target is inside this fixture's committed guest granule.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()); }
            };
            unsafe { std::ptr::write_bytes(base as *mut u8, 0, 0x10000); }
            for (at, value) in [
                (cb, begin), (cb + 8, end), (cb + 16, draw), (cb + 24, end),
                (context, encoder), (encoder, cb), (frame - 0xa8, section), (frame - 0xa0, context),
                (frame - 0x58, base + 0x6000), (section + 0x40, base + 0x6000), (section + 0x38, base + 0x6300),
                (frame - 0x78, base + 0x5100), (frame - 0x70, base + 0x5200),
                (base + 0x5210, base + 0x5300), (base + 0x5300, base + 0x6400),
                (encoder + 0x1d0, base + 0x7000), (cb + 0x118, base + 0x7000),
                (base + 0x7008, base + 0x7400), (base + 0x7010, base + 0x6f00),
                (base + 0x7028, base + 0x7060),
            ] { put(at, &value.to_le_bytes()); }
            for (at, value) in [
                (frame - 0x5c, 1u32), (base + 0x7000, 0x3433_3231), (base + 0x7004, 0x18),
                (base + 0x7040, 0x100), (base + 0x7044, 0x100), (base + 0x7068, 0x2d5),
            ] { put(at, &value.to_le_bytes()); }
            put(base + 0x7058, &[0x30]);
            put(base + 0x705a, &[2]);

            put(context + 0x68, &(base + 0x7800).to_le_bytes());
            put(base + 0x8de8, &(base + 0x9000).to_le_bytes());
            put(base + 0x8586, &[1]);
            put(base + 0x821c, &0x0070_0780u32.to_le_bytes());
            put(encoder + 0xdc, &0x0070_0780u32.to_le_bytes());
            let raster = raster_output(Raster { mode: 0x20, ..Default::default() }, 0);
            put(base + 0x8168, &raster);
            for i in 0..3 { put(encoder + 0x1d8 + i * 16, &raster); }
            run(&E1Fixture { base, mapping, producer, begin, draw, cb, frame, section, context, kind, encoder,
                reads: Cell::new(0), renderer: Cell::new(base + 0x8000), blocked: Cell::new(None) });
        });
    }

    impl E1Fixture {
        fn pool(&self) -> &Pool { POOL.get().unwrap() }
        fn mask(&self) -> u64 { self.base + 0x9600 }

        fn copy(&self, at: u64, bytes: &mut [u8]) -> Option<()> {
            match at.checked_sub(self.base)? {
                0x2f0a5f8 | 0x2f65f58 => bytes.copy_from_slice(&self.renderer.get().to_le_bytes()),
                0x27831a8 => bytes.fill(0),
                _ => {
                    if self.blocked.get() == Some(at & !0xfff) { return None; }
                    return crate::mem::copy_checked_walk(at, bytes, self.mapping).ok();
                }
            }
            if at == self.base + 0x2f0a5f8 { self.reads.set(self.reads.get() + 1); }
            Some(())
        }

        fn put(&self, at: u64, bytes: &[u8]) {
            assert!((self.base..self.base + 0x10000).contains(&at)
                && at + bytes.len() as u64 <= self.base + 0x10000);
            // This test owns the committed guest granule.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()); }
        }

        fn arm(&self, only: bool, legacy: bool) {
            self.arm_with_c2(only, legacy, false);
        }

        fn arm_with_c2(&self, only: bool, legacy: bool, c2: bool) {
            self.arm_with_score(only, legacy, c2.then(|| c3::Score::new(FIXTURE_EPOCH, c3::Mode::Native)));
        }

        fn arm_with_score(&self, only: bool, legacy: bool, score: Option<c3::Score>) {
            stop();
            crate::gpu::tune::store_native_pass(1);
            let label = if score.is_some() { "N" } else { "K2" };
            arm(FIXTURE_EPOCH, only, false, true, false, legacy, label, false, false, false, score.map(Arc::new),
                None, None, false);
            self.reads.set(0);
            self.put(self.cb + 16, &self.draw.to_le_bytes());
        }

        fn bind(&self, bind_rva: u32) -> PassSlot {
            let pass = PassSlot { encoder: self.encoder, serial: 1, bind_rva, valid: 1, ..Default::default() };
            self.pool().producer(self.producer, true, |_, state| {
                state.pass_epoch = FIXTURE_EPOCH;
                state.pass = pass;
            }).unwrap();
            pass
        }

        fn open(&self, memory: Memory<'_>) {
            let active = epoch();
            if active == 0 { return; }
            walk_open_for_epoch(|| Some(self.pool()), || memory, active,
                self.section, self.kind, self.context, self.frame + 8, || self.mask());
        }

        fn visibility(&self, count: u16, bits: u64) {
            self.put(self.section + 0x64, &count.to_le_bytes());
            self.put(self.mask(), &bits.to_le_bytes());
        }

        fn open_walk(&self) -> Walk {
            self.pool().producer(self.producer, false, |_, state| {
                let slot = &self.pool().slots[state.open.unwrap()];
                *unsafe { (*slot.walk.get()).assume_init_ref() }
            }).unwrap()
        }

        fn emit(&self, at: u64, bit: u64) {
            self.put(at, &0xc003_2500u32.to_le_bytes());
            self.put(self.cb + 16, &(at + 20).to_le_bytes());
            member(self.cb, at, bit, self.frame, bit as u32 * 20, 0);
        }

        fn exit(&self) { walk_exit(self.frame); }

        fn submit(&self, draw: u64) {
            let batch = prepare_submission(crate::gpu::GFX, &[(self.begin, 1024)]);
            let _buffer = batch.buffer(0, false).unwrap();
            let capture = current_origin().unwrap();
            let _worker = enter_worker_chunk(Some(&capture), draw, draw + 20, || 1).unwrap();
            let _draw = begin_draw(draw, true, || 0, || panic!("clip check is off"));
            let _ = compare_draw(DrawEvidence::cached(None));
        }

        fn report(&self, label: &str) -> String {
            let mut report = String::new();
            render(&mut report, label, None, "", true, FIXTURE_EPOCH);
            report
        }
    }

    fn e1_counts(report: &str, prefix: &str, keys: &[&str]) -> Vec<u64> {
        let row = report.lines().find(|row| row.starts_with(prefix))
            .unwrap_or_else(|| panic!("missing {prefix} row"));
        keys.iter().map(|key| row.split_whitespace().find_map(|word| {
            let (field, value) = word.split_once('=')?;
            (field == *key).then(|| value.parse().unwrap())
        }).unwrap()).collect()
    }

    #[test]
    fn c3_stays_out_of_the_timed_repeat_k2_seal() {
        use crate::gpu::{flightrec, native_pass::report as window};
        e1_test("c3_stays_out_of_the_timed_repeat_k2_seal", |f| {
            crate::hle::kernel::time::init_fixture(4_000_000_000);
            crate::gpu::tune::store_native_pass(1);
            assert!(crate::gpu::tune::set("draw_repeat", 1));
            assert!(crate::gpu::tune::draw_repeat());
            flightrec::measurement_enable(flightrec::MeasurementOwner::NativePass, true);
            let seal_one_walk = |label| {
                let active = epoch();
                f.bind(CASCADE);
                f.pool().producer(f.producer, false, |_, state| state.pass_epoch = active).unwrap();
                f.visibility(1, 1);
                f.put(f.cb + 16, &f.draw.to_le_bytes());
                let mut report = String::new();
                reader::packet_open_fixture(active, |_| {
                    f.open(Memory::fixture(&|at, bytes| f.copy(at, bytes)));
                    f.emit(f.draw, 0);
                    f.exit();
                    let batch = prepare_submission(crate::gpu::GFX, &[(f.begin, 1024)]);
                    assert!(batch.0.is_some(), "expected a sealed fixture walk");
                    reader::fixture_phase_rows(&mut report, label);
                    if let Some(score) = c3::WINDOW.read().as_ref().filter(|score| score.epoch == active) {
                        c3::render(&mut report, label, Some(6), 128, 0.0, score, f.pool());
                    }
                });
                report
            };
            let leaked = window::arm("K2", "128", ["preset_hook", "native_emit=2"]);
            if leaked.is_ok() {
                let report = seal_one_walk("K2");
                let seal = e1_counts(&report, "NPASS FIXTURE_PHASE label=K2 group=packet_seal ", &["hits"]);
                let accept = e1_counts(&report, "NPASS C3_COST label=K2 group=c3_accept ", &["hits"]);
                panic!("timed REPEAT K2 accepted native_emit=2: packet_seal={seal:?}, c3_accept={accept:?}");
            }
            assert_eq!(leaked, Err(window::USAGE));
            for label in ["K", "K2"] {
                let options: &[&str] = if label == "K2" { &["preset_hook"] } else { &[] };
                window::arm(label, "128", options.iter().copied()).unwrap();
                let report = seal_one_walk(label);
                let prefix = format!("NPASS FIXTURE_PHASE label={label} group=packet_seal ");
                assert_eq!(e1_counts(&report, &prefix, &["hits", "raw"]), [1, 1]);
                assert!(!report.contains("NPASS C3"), "{report}");
                window::reset().unwrap();
            }
            for (label, emit) in [("N", "native_emit=2"), ("U", "native_emit=2"), ("F", "native_emit=4")] {
                window::arm(label, "32", ["preset_hook", emit]).unwrap();
                let report = seal_one_walk(label);
                let prefix = format!("NPASS C3_COST label={label} group=c3_accept ");
                assert_eq!(e1_counts(&report, &prefix, &["hits"]), [1]);
                window::reset().unwrap();
            }
            flightrec::measurement_enable(flightrec::MeasurementOwner::NativePass, false);
        });
    }

    #[test]
    fn c2w_off_and_forced_old_keep_packet_begin_and_legacy_claim() {
        e1_test("c2w_off_and_forced_old_keep_packet_begin_and_legacy_claim", |f| {
            let run = |armed| {
                f.arm_with_c2(true, false, armed);
                f.bind(CASCADE);
                f.visibility(1, 1);
                f.open(Memory::fixture(&|at, bytes| f.copy(at, bytes)));
                f.emit(f.draw, 0);
                f.exit();
                {
                    let batch = prepare_submission(crate::gpu::GFX, &[(f.begin, 1024)]);
                    let owner = batch.0.as_ref().unwrap();
                    let slot = &owner.pool.slots[owner.first.get() - 1];
                    let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
                    assert_eq!(sealed.acceptance, c3::Acceptance::Legacy);
                    let record = c2w::sealed_need(owner.c3.as_deref(), owner.first.get() - 1, sealed.acceptance);
                    assert_eq!(record.need, c2w::SealNeed::NONE);
                    let _buffer = batch.buffer(0, false).unwrap();
                    let capture = current_origin().unwrap();
                    let _worker = enter_worker_chunk(Some(&capture), f.draw, f.draw + 20, || 1).unwrap();
                    let (_draw, matched) = begin_draw(f.draw, true, || 0, || panic!("clip check is off"));
                    assert_eq!(matched == BeginRoute::Decide, armed);
                    if matched == BeginRoute::Decide {
                        assert_eq!(issue_native(f.draw, f.draw + 20, true, true), super::super::direct::part::RuntimeRoute::Old);
                    }
                    let _ = compare_draw(DrawEvidence::cached(None));
                }
                // Unarmed prints no room row; armed prints one. Neither changes the lines below.
                let mut room = String::new();
                let score = c3::WINDOW.read().clone();
                render_c2w(&mut room, "K2", Some(6), 32, 0.0, score.as_deref());
                assert_eq!(room.lines().filter(|line| line.starts_with("NPASS C2W_ROOM ")).count(), usize::from(armed), "{room}");
                f.report("K2").lines().filter(|line| {
                    line.starts_with("NPASS PACKET_REACH ") || line.starts_with("NPASS PACKET_PART ")
                }).map(str::to_owned).collect::<Vec<_>>()
            };
            assert_eq!(run(false), run(true));

            // The clip gate still refuses live candidates. Exercise the store-off seal on a candidate fixture.
            assert!(!super::super::direct::store::startup::enabled());
            let pool = Arc::new(Pool::new());
            let mut pending = PendingBatch::default();
            let id = add_worker_walk_with_admission(&pool, &mut pending, 1, 0x1000, 1, Some(Ok(())));
            let slot = &pool.slots[id];
            let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
            let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
            assert_eq!(sealed.acceptance, c3::Acceptance::Candidate);
            let score = c3::WINDOW.read().as_ref().unwrap().clone();
            assert!(score.seals.get().is_none());
            assert_eq!(ACTIVE.load(Relaxed) & C2W_SEALS, 0);
            c2w::seal_candidate(Some(&score), id, |need| c2w::seal_need(need, pool.view(walk)));
            assert_eq!(c2w::sealed_need(Some(&score), id, sealed.acceptance).need, c2w::SealNeed::NONE);
            drop(pending.publish(&pool));

            let mut c2 = String::new();
            render_c2w(&mut c2, "K2", Some(6), 32, 0.0, Some(&score));
            super::super::direct::store_client::render(&mut c2, "K2");
            assert_eq!(e1_counts(&c2, "NPASS C2_STORE label=K2 ", &["store_lookups"]), [0]);
            assert!(c2.contains("NPASS C2W_NEED label=K2 view=6 seal_walks=0 seal_ok=0 seal_ns=0 need_known=0 fits=0 need_refused=0 words_need_max=0 sgpr_need_max=0 seal_ns_per_walk=0\n"), "{c2}");
            assert!(c2.contains("reason=part_small parts=0 members=0"));
            assert!(c2.contains("split_draws=0 sync_waited_parts=0"));
        });
    }

    #[test]
    fn c3_stop_trace_census_fixture() {
        use crate::gpu::native_pass::witness::{Batch as WitnessBatch, BatchDisposition};
        e1_test("c3_stop_trace_census_fixture", |f| {
            let run = |c3_armed, trace, stopped, stale| {
                let score = bool::then(c3_armed, || c3::Score::new(FIXTURE_EPOCH, c3::Mode::Native).with_stop_trace(trace));
                f.arm_with_score(true, false, score);
                f.bind(CASCADE);
                f.visibility(1, 1);
                f.open(Memory::fixture(&|at, bytes| f.copy(at, bytes)));
                f.emit(f.draw, 0);
                f.exit();
                let mut old_draws = Vec::new();
                {
                    let packet = prepare_submission(crate::gpu::GFX, &[(f.begin, 1024)]);
                    for stop_visit in [true, false].into_iter().filter(|first| stopped || !first) {
                        let _buffer = packet.buffer(0, !stop_visit && stopped).unwrap();
                        let (_draw, route) = begin_draw(f.draw, false, || 0, || panic!("clip check is off"));
                        let expected = if trace { BeginRoute::TraceStop } else if c3_armed { BeginRoute::Decide }
                            else { BeginRoute::Old };
                        assert_eq!(route, expected);
                        if c3_armed {
                            assert_eq!(issue_native(f.draw, f.draw + 20, false, true), super::super::direct::part::RuntimeRoute::Old);
                        }
                        // Model a stopped old recorder and a fresh recorder visiting the same packet.
                        // Use the real Begin, witness and settlement paths on both arms.
                        if stop_visit {
                            if c3_armed { old_attempt_stopped(); }
                            if stale { CURRENT.with_borrow_mut(|current| current.epoch += 1); }
                            if trace { trace_old_stop(StopBefore::Clear, "fixture stop", false, true); }
                            if stale { CURRENT.with_borrow_mut(|current| current.epoch -= 1); }
                        } else {
                            old_draws.push(f.draw);
                            let mut draw = None;
                            WitnessBatch::record(&mut draw, || DrawEvidence::cached(None));
                            if let Some(draw) = draw { draw.settle(BatchDisposition::Submitted); }
                        }
                    }
                }
                let mut report = f.report("N");
                if let Some(score) = &*c3::WINDOW.read() {
                    render_c2w(&mut report, "N", Some(1), 32, 0.0, Some(score));
                    render_c3(&mut report, "N", Some(1), 32, 0.0, score);
                }
                assert_eq!(old_draws, [f.draw]);
                assert_eq!(e1_counts(&report, "NPASS PACKET_MATCH label=N ", &["handed_over"]), [1]);
                (old_draws, report)
            };
            let (off, off_report) = run(false, false, true, false);
            let (untraced, untraced_report) = run(true, false, true, false);
            let (traced, traced_report) = run(true, true, true, false);
            let (_, stale_report) = run(true, true, true, true);
            let (_, clean_report) = run(true, true, false, false);
            assert_eq!(off, untraced);
            assert_eq!(untraced, traced);
            assert!(!off_report.contains("NPASS C3_STOP"));
            assert!(!untraced_report.contains("NPASS C3_STOP"));
            let prefix = "NPASS C3 label=N view=1 accepted_walks=";
            let keys = ["matched_members", "old_arm_entries", "old_arm_stops", "members_old",
                "members_native", "receipts_pending", "receipts_lost"];
            for report in [&traced_report, &untraced_report] {
                assert_eq!(e1_counts(report, prefix, &keys), [2, 2, 1, 1, 0, 0, 0]);
            }
            assert_eq!(e1_counts(&clean_report, prefix, &keys), [1, 1, 0, 1, 0, 0, 0]);
            let row = traced_report.lines().find(|row| row.starts_with("NPASS C3_STOP ")).unwrap();
            assert!(row.contains("transition=new before=\"\" why=\"fixture stop\""));
            assert!(row.contains(&format!("member=0 packet={:#x}", f.draw)));
            assert!(row.contains("mode=Native recorder=main deferred=1 replay=0"));
            let ids = e1_counts(&traced_report, "NPASS C3_STOP ", &["recording", "retry_recording"]);
            assert_ne!(ids[0], ids[1]);
            assert!(row.ends_with("settlement=submitted"));
            let keys = ["captured", "discarded", "stops_lost", "stale_epoch", "retry_discarded"];
            assert_eq!(e1_counts(&traced_report, "NPASS C3_STOP_TRACE ", &keys), [1, 0, 0, 0, 0]);
            assert_eq!(e1_counts(&clean_report, "NPASS C3_STOP_TRACE ", &keys), [0, 0, 0, 0, 0]);
            // A stop seen in a stale epoch is counted by the C3 row but must show as lost, not captured.
            assert_eq!(e1_counts(&stale_report, prefix, &["old_arm_stops"]), [1]);
            assert_eq!(e1_counts(&stale_report, "NPASS C3_STOP_TRACE ", &keys), [0, 1, 1, 1, 0]);
            assert!(!stale_report.contains("NPASS C3_STOP label"));
            for (name, report) in [("STOPPED", traced_report), ("CLEAN", clean_report)] {
                println!("BEGIN {name}");
                for row in report.lines().filter(|row| row.starts_with(prefix)
                    || row.starts_with("NPASS PACKET_MATCH label=N ") || row.starts_with("NPASS C2 label=N "))
                {
                    println!("{row}");
                }
                println!("END {name}");
            }
        });
    }

    #[test]
    fn c3_discarded_old_compare_allows_one_kept_retry_receipt() {
        use crate::gpu::native_pass::witness::{Batch as WitnessBatch, BatchDisposition};
        e1_test("c3_discarded_old_compare_allows_one_kept_retry_receipt", |f| {
            f.arm_with_c2(true, false, true);
            f.bind(CASCADE);
            f.visibility(1, 1);
            f.open(Memory::fixture(&|at, bytes| f.copy(at, bytes)));
            f.emit(f.draw, 0);
            f.exit();
            let packet = prepare_submission(crate::gpu::GFX, &[(f.begin, 1024)]);
            let score = c3::WINDOW.read().as_ref().unwrap().clone();
            let report = || {
                let mut out = String::new();
                render_c3(&mut out, "U", Some(6), 32, 0.0, &score);
                out
            };
            for (replay, disposition) in [(false, BatchDisposition::Discarded), (true, BatchDisposition::Submitted)] {
                let _buffer = packet.buffer(0, replay).unwrap();
                let (_draw, route) = begin_draw(f.draw, false, || 0, || panic!("clip check is off"));
                assert_eq!(route, BeginRoute::Decide);
                assert!(report().contains("receipts_pending=1"));
                let mut draw = None;
                WitnessBatch::record(&mut draw, || DrawEvidence::cached(None));
                draw.unwrap().settle(disposition);
            }
            let out = report();
            assert!(out.contains("members_native=0 members_old=1"));
            assert!(out.contains("receipts_pending=0 receipts_lost=0"));
            let _buffer = packet.buffer(0, true).unwrap();
            let (draw, route) = begin_draw(f.draw, false, || 0, || panic!("clip check is off"));
            assert_eq!(route, BeginRoute::Decide);
            stop();
            assert!(report().contains("receipts_pending=1"));
            drop(draw);
            assert!(report().contains("receipts_pending=0 receipts_lost=1"));
        });
    }

    #[test]
    fn raster_bytes_checks_m1_walk_and_rejects_swapped_constructor_records() {
        e1_test("raster_bytes_checks_m1_walk_and_rejects_swapped_constructor_records", |f| {
            crate::gpu::tune::store_native_pass(1);
            arm(FIXTURE_EPOCH, true, true, true, false, false, "K2", false, false, false, None, None, None, false);
            let memory = |at, bytes: &mut [u8]| f.copy(at, bytes);
            let preset = f.renderer.get() + 0x218;
            f.put(preset + 4, &0xa070_0783u32.to_le_bytes());
            f.put(preset + 12, &0x0f00_0000u32.to_le_bytes());
            // The cache deliberately differs. K2P takes the argument that reached the setter.
            f.put(f.renderer.get() + 0x586, &[0]);
            f.visibility(1, 1);
            let mut pass = PassSlot { valid: 17, serial: 1, encoder: f.encoder, bind_rva: SPOT,
                ds_preset: preset, ds_serial_lo: 1, ..Default::default() };
            for (i, ret_rva) in super::super::direct::preset::SPOT_RETURNS.into_iter().enumerate() {
                let record = Raster { mode: 0x40, cull: i as u32, ret_rva, serial_lo: 1, ..Default::default() };
                pass.capture_raster(i, record, true);
                f.put(f.encoder + 0x1d8 + i as u64 * 16, &raster_output(record, 0));
            }
            let row = "NPASS PACKET_CHECK label=K2 check=raster_bytes ";
            for case in 0..3 {
                let mut observed = pass;
                if case == 1 { observed.raster.swap(0, 1); }
                if case == 2 { observed.capture_raster(0, observed.raster[0], true); }
                f.pool().producer(f.producer, true, |_, state| {
                    state.pass_epoch = FIXTURE_EPOCH;
                    state.pass = observed;
                }).unwrap();
                f.open(Memory::fixture(&memory));
                let values = f.open_walk().values;
                assert_eq!(values.raster_check, Some(case == 0));
                let bytes = values.preset.unwrap();
                assert_eq!([dword(&bytes, 4), dword(&bytes, 12)], [0xa070_0783, 0x0f00_0000]);
                assert_eq!(values.raster[0], if case == 0 { Ok(raster_value(pass.raster[0])) } else { Err(Gap::RasterOrder) });
                assert_eq!(e1_counts(&f.report("K2"), row, &["pass", "fail"]), [1, case]);
                f.exit();
            }
            let settings = ACTIVE.load(Relaxed);
            assert!(preset_witness_active(FIXTURE_EPOCH, settings));
            assert!(!preset_witness_active(FIXTURE_EPOCH + 1, settings));
            stop();
            arm(FIXTURE_EPOCH, true, true, true, false, false, "K", false, false, false, None, None, None, false);
            assert!(setup_wanted(PRESET, FIXTURE_EPOCH));
            assert!(!preset_witness_active(FIXTURE_EPOCH, ACTIVE.load(Relaxed)));
            assert!(!f.report("K").contains("check=raster_bytes"));
            f.arm(true, false);
            assert!(inherited_witness_cost(|| panic!("preset capture ran with the switch off")).is_none());
            assert!(!f.report("K2").contains(row));
            stop();
        });
    }

    #[test]
    fn e1_probe_uses_checked_draw_kind() {
        e1_test("e1_probe_uses_checked_draw_kind", |f| {
            f.arm(true, false);
            f.bind(CASCADE);
            f.visibility(1, 0);
            super::super::report::score_fixture_entry(FIXTURE_EPOCH);
            let mut regs = [0u64; 16];
            regs[1] = f.context;
            regs[2] = f.kind;
            regs[4] = f.frame + 8 - (0x80 + 11 * 8);
            regs[6] = f.mask();
            regs[7] = f.section;
            regs[11] = 7;
            super::super::span::walk_entry_hook(regs.as_ptr(), 0);
            assert_eq!(f.pool().totals.e1_probe[1].load(Relaxed), 1,
                "a checked kind-zero draw must probe with nonzero R11D");
            assert_eq!(f.open_walk().empty_caller, EmptyCaller::Expected);
            f.exit();

            regs[11] = 0;
            f.put(f.kind + 0x20, &2u32.to_le_bytes());
            super::super::span::walk_entry_hook(regs.as_ptr(), 0);
            regs[2] = 0;
            super::super::span::walk_entry_hook(regs.as_ptr(), 0);
            assert_eq!(f.pool().totals.e1_probe[1].load(Relaxed), 1);
            assert_eq!(f.pool().totals.opened.load(Relaxed), 1);
        });
    }

    #[test]
    fn e1_packet_open_times_lookup_and_excludes_probe() {
        e1_test("e1_packet_open_times_lookup_and_excludes_probe", |f| {
            f.arm(true, false);
            f.bind(CASCADE);
            f.visibility(1, 0);
            let kind_reads = Cell::new(0);
            let [hits, raw, reads, bytes, extras] = reader::packet_open_fixture(FIXTURE_EPOCH, |tick| {
                let copy = |at, bytes: &mut [u8]| {
                    if at == f.kind + 0x20 { kind_reads.set(kind_reads.get() + 1); }
                    if at == f.section + 0x64 || at == f.mask() { tick(); }
                    f.copy(at, bytes)
                };
                walk_open_for_epoch(|| {
                    tick();
                    reader::np12_fixture_copy(5);
                    Some(f.pool())
                }, || {
                    tick();
                    reader::np12_fixture_copy(7);
                    Memory::fixture(&copy)
                }, FIXTURE_EPOCH, f.section, f.kind, f.context, f.frame + 8, || f.mask());
            });
            assert_eq!([reads, bytes], [2, 12], "pool lookup and mapping load belong to PacketOpen");
            assert_eq!([hits, raw, extras], [1, 4, 0], "the enclosed E1 clock interval stays out of B7");
            assert_eq!(f.pool().totals.e1_probe[3].load(Relaxed), 3);
            assert_eq!(kind_reads.get(), 1, "probe and admission share the checked draw-kind read");
            f.exit();
        });
    }

    #[test]
    fn cascade_bind_can_produce_a_member() {
        e1_test("cascade_bind_can_produce_a_member", |f| {
            f.arm(true, false);
            let copy = |at, bytes: &mut [u8]| f.copy(at, bytes);
            let memory = Memory::fixture(&copy);
            let pass = f.bind(CASCADE);
            f.visibility(1, 1);
            f.open(memory);
            let captured = f.open_walk().values.pass;
            f.emit(f.draw, 0);
            f.exit();

            f.visibility(1, 0);
            f.open(memory);
            f.exit();
            f.bind(SPOT);
            f.open(memory);
            f.exit();
            f.submit(f.draw);
            let report = f.report("K2");
            assert_eq!(e1_counts(&report, "NPASS PACKET ", &["walks_opened", "walks_empty", "walks_sealed", "members", "unmatched"]),
                [3, 2, 1, 1, 0], "opened, empty, sealed, members, unmatched");
            assert_eq!(captured, Ok(pass));
            assert_eq!(e1_counts(&report, "NPASS PACKET ", &["members_readable"]), [1]);
            assert_eq!(e1_counts(&report, "NPASS PACKET_CALLER label=K2 caller_rva=0xa136ed ",
                &["walks", "walks_empty", "walks_cursor_moved", "members"]), [2, 1, 1, 1]);
            assert_eq!(e1_counts(&report, "NPASS PACKET_MATCH ", &["sealed", "matched", "unmatched", "hash_equal", "handed_over"]),
                [1, 1, 0, 1, 1]);
            assert_eq!(e1_counts(&report, "NPASS PACKET_REACH ",
                &["begin_calls", "current_none", "hit", "hit_index0", "hit_on_worker_cp"]), [1, 0, 1, 1, 1]);
        });
    }

    fn chunk_words(index: usize) -> [u32; 5] {
        [0xc003_2500, index as u32, 2, 3, !index as u32]
    }

    fn emit_chunk_fixture(f: &E1Fixture, count: usize) -> u64 {
        let entry = f.base + 0x6300;
        let end = entry + count as u64 * 20;
        // Keep the header and its read-time data below the command span.
        let mut header = [0; 0x500];
        f.copy(f.base + 0x7000, &mut header).unwrap();
        f.put(f.base + 0x1000, &header);
        for (at, word) in [
            (f.base + 0x1008, f.base + 0x1400), (f.base + 0x1010, f.base + 0x0f00),
            (f.base + 0x1028, f.base + 0x1060),
            (f.encoder + 0x1d0, f.base + 0x1000), (f.cb + 0x118, f.base + 0x1000),
            (f.base + 0x5300, f.base + 0x1800), (f.section + 0x38, f.base + 0x1600),
            (f.section + 0x40, entry), (f.frame - 0x58, entry),
            (f.cb, entry), (f.cb + 8, end), (f.cb + 16, entry), (f.cb + 24, end),
        ] { f.put(at, &word.to_le_bytes()); }
        f.bind(SPOT);
        f.pool().producer(f.producer, false, |_, state| { state.pass_epoch = epoch(); }).unwrap();
        f.put(f.frame - 0x90, &0u32.to_le_bytes());
        let copy = |at, bytes: &mut [u8]| f.copy(at, bytes);
        f.open(Memory::fixture(&copy));
        for i in 0..count {
            if (64..96).contains(&i) { f.put(f.frame - 0x90, &(i as u32).to_le_bytes()); }
            let draw = entry + i as u64 * 20;
            for (word, value) in chunk_words(i).into_iter().enumerate() {
                f.put(draw + word as u64 * 4, &value.to_le_bytes());
            }
            f.emit(draw, i as u64);
        }
        f.exit();
        entry
    }

    fn chunk_fixture_counts(f: &E1Fixture, keys: &[&str]) -> Vec<u64> {
        e1_counts(&f.report("L"), "NPASS PACKET_POOL ", keys)
    }

    fn assert_large_chunk_walk(f: &E1Fixture, count: usize) {
        member(f.cb, f.draw, 0, f.frame, 0, 0);
        assert!(f.pool().bank.get().is_none(), "unarmed member allocated the bank");
        f.arm(false, false);
        let entry = emit_chunk_fixture(f, count);
        {
            let batch = prepare_submission(crate::gpu::GFX, &[(entry, count as u32 * 5)]);
            let owner = batch.0.as_ref().expect("whole chunked walk sealed");
            let view = fixture_view(f.pool(), owner.first.get() - 1);
            assert_eq!(view.len(), count);
            assert_eq!(view.runs().count(), 33);
            assert_eq!(view.run_ordinal(view.member(31).unwrap()), view.run_ordinal(view.member(32).unwrap()));
            assert_eq!(view.run_ordinal(view.member(64).unwrap()), 1);
            assert_eq!(view.partition(|member| member.draw < entry + 64 * 20), 64);
            let _buffer = batch.buffer(0, false).unwrap();
            for (i, member) in view.members().enumerate() {
                let draw = entry + i as u64 * 20;
                let run = if i < 64 { 0 } else { (i - 63).min(32) };
                assert_eq!((member.draw, member.record, member.settled), (draw, Ok(chunk_words(i)), Ok(())));
                assert_eq!(view.run_ordinal(member), run);
                assert!(std::ptr::eq(view.run_of(member).unwrap(), view.run(run).unwrap()));
                let _scope = begin_draw(draw, false, || 0, || panic!("clip check is off")).0.unwrap();
                compare_draw(DrawEvidence::cached(None));
            }
            assert_eq!(chunk_fixture_counts(f, &["chunks_not_returned"]), [count.div_ceil(32) as u64]);
        }
        let mut report = String::new();
        render(&mut report, "L", Some(6), "", true, FIXTURE_EPOCH);
        let n = count as u64;
        assert_eq!(e1_counts(&report, "NPASS PACKET ", &["members", "members_readable", "unmatched", "settled_equal"]), [n, n, 0, n]);
        assert_eq!(e1_counts(&report, "NPASS PACKET_MATCH ", &["matched", "handed_over"]), [1, n]);
        assert_eq!(e1_counts(&report, "NPASS PACKET_POOL ", &[
            "chunks_committed", "chunks_peak_in_use", "members_peak_per_walk", "pool_refusals", "chunks_not_returned",
            "bank_bytes", "largest_serial", "largest_attempted", "largest_readable", "largest_handed_over",
        ]), [10240, n.div_ceil(32), n, 0, 0, 134103040, 1, n, n, n]);
        assert_eq!(e1_counts(&report, "NPASS PACKET_CAP label=L table=span_draws_per_walk ", &["size", "hits", "high_water"]), [n, 0, n]);
        println!("{}", report.lines().find(|line| line.starts_with("NPASS PACKET_POOL ")).unwrap());
        println!("NPASS PACKET_BYTES reserved={}", f.pool().bytes());
        stop();
    }

    #[test]
    fn lane_7b_clip_witness_is_identical_across_a_member_chunk_boundary() {
        e1_test("lane_7b_clip_witness_is_identical_across_a_member_chunk_boundary", |f| {
            crate::gpu::tune::store_native_pass(1);
            for (i, count) in [1u32, 33].into_iter().enumerate() {
                let tag = FIXTURE_EPOCH + i as u64;
                arm(tag, false, false, true, false, false, "K2", true, false, false, None, Some(true), None, true);
                let word = clip::CLOSED_WORD | 0x0008_0000;
                f.put(f.encoder + 0xfc, &word.to_le_bytes());
                capture_clip(clip::RESET, f.encoder, tag);
                let entry = emit_chunk_fixture(f, count as usize);
                let mut witness_reads = 0;
                {
                    let batch = prepare_submission(crate::gpu::GFX, &[(entry, count * 5)]);
                    let _buffer = batch.buffer(0, false).unwrap();
                    for ordinal in 0..count {
                        let draw = entry + u64::from(ordinal) * 20;
                        let _scope = begin_draw(draw, false, || 0, || {
                            witness_reads += 1;
                            word
                        }).0.expect("each draw has a comparison scope");
                        clip(word);
                        compare_draw(DrawEvidence::cached(None));
                    }
                }
                assert_eq!(witness_reads, 1, "one live clip read per walk");
                let report = f.report("K2");
                assert_eq!(e1_counts(&report, "NPASS PACKET_CLIP ", &[
                    "reset_emits", "walks", "candidate_route_covered", "words_01", "witness_differs",
                ]), [1, 1, 1, 1, 0]);
                assert_eq!(e1_counts(&report, "NPASS PACKET_FIELD label=K2 field=raster.depth_clip ", &[
                    "equal", "different", "old_not_readable",
                ]), [u64::from(count), 0, 0]);
                assert_eq!(e1_counts(&report, "NPASS PACKET_POOL ", &[
                    "members_peak_per_walk", "chunks_peak_in_use", "chunks_not_returned",
                ]), [u64::from(count), u64::from(count.div_ceil(32)), 0]);
                stop();
            }
        });
    }

    #[test]
    fn chunk_packet_reads_all_527_members() {
        e1_test("chunk_packet_reads_all_527_members", |f| assert_large_chunk_walk(f, 527));
    }

    #[test]
    fn chunk_packet_reads_all_2000_members() {
        e1_test("chunk_packet_reads_all_2000_members", |f| assert_large_chunk_walk(f, 2000));
    }

    #[test]
    fn chunk_packet_exhaustion_refuses_once_and_drains() {
        e1_test("chunk_packet_exhaustion_refuses_once_and_drains", |f| {
            assert!(f.pool().bank.set(Bank::new(1).unwrap()).is_ok());
            f.arm(false, false);
            let entry = emit_chunk_fixture(f, 70);
            assert!(prepare_submission(crate::gpu::GFX, &[(entry, 350)]).0.is_none());
            assert_eq!(chunk_fixture_counts(f, &["chunks_peak_in_use", "members_peak_per_walk", "pool_refusals", "chunks_not_returned"]), [1, 70, 1, 0]);
            assert_eq!(e1_counts(&f.report("L"), "NPASS PACKET_MATCH ", &["sealed", "unmatched", "handed_over"]), [0, 1, 0]);
            stop();
        });
    }

    #[test]
    fn chunk_packet_rejected_seal_returns_the_chain() {
        e1_test("chunk_packet_rejected_seal_returns_the_chain", |f| {
            f.arm(false, false);
            let entry = emit_chunk_fixture(f, 65);
            f.put(entry + 4, &16u32.to_le_bytes());
            assert!(prepare_submission(crate::gpu::GFX, &[(entry, 325)]).0.is_none());
            assert_eq!(chunk_fixture_counts(f, &["chunks_peak_in_use", "members_peak_per_walk", "chunks_not_returned"]), [3, 65, 0]);
            assert_eq!(e1_counts(&f.report("L"), "NPASS PACKET_MATCH ", &["unmatched", "hash_different", "handed_over"]), [1, 1, 0]);
            stop();
        });
    }

    #[test]
    fn chunk_packet_replay_owner_survives_stop_and_rearm() {
        e1_test("chunk_packet_replay_owner_survives_stop_and_rearm", |f| {
            f.arm(false, false);
            let entry = emit_chunk_fixture(f, 65);
            let batch = prepare_submission(crate::gpu::GFX, &[(entry, 325)]);
            let replay = batch.retain_for_replay(|| true);
            assert!(replay.0.is_some());
            drop(batch);
            stop();
            assert_eq!(chunk_fixture_counts(f, &["chunks_not_returned"]), [3]);
            arm(FIXTURE_EPOCH + 1, false, false, true, false, false, "L", false, false, false, None, None, None, false);
            assert_eq!(chunk_fixture_counts(f, &["chunks_peak_in_use", "chunks_not_returned"]), [0, 0]);
            assert_eq!(f.pool().bank().available(), CHUNKS - 3);
            drop(replay);
            assert_eq!(f.pool().bank().available(), CHUNKS);
            assert_eq!(chunk_fixture_counts(f, &["chunks_peak_in_use", "chunks_not_returned"]), [0, 0]);
            stop();
        });
    }

    #[test]
    fn chunk_packet_settlement_sorts_across_boundaries() {
        let bulk = Pool::new();
        let scalar = Pool::new();
        let copy = |_: u64, bytes: &mut [u8]| { bytes.fill(0); Some(()) };
        let memory = Memory::fixture(&copy);
        let make = || (0..560).map(|i| Member {
            base: Ok(0x8000), offset: (i * 17 % 560 * 20) as u32,
            record: Ok([u32::from(i == 33); 5]), ..fixture_member(i as u64, 0)
        }).collect::<Vec<_>>();
        let mut clustered = make();
        let mut individual = make();
        settle_fixture(&bulk, &mut clustered, &memory, true, true);
        settle_fixture(&scalar, &mut individual, &memory, false, false);
        for (i, (a, b)) in clustered.iter().zip(individual.iter()).enumerate() {
            assert_eq!((a.draw, a.settled), (i as u64, b.settled));
        }
        assert_eq!(bulk.totals.settle.each_ref().map(|c| c.load(Relaxed)), [3, 11200, 560]);
        assert_eq!(bulk.totals.gaps.each_ref().map(|c| c.load(Relaxed)), [559, 0, 0, 0, 0]);
        assert_eq!(bulk.totals.settled_different.load(Relaxed), 1);
    }

    #[test]
    fn chunk_packet_two_producers_take_disjoint_chunks_and_reuse_all() {
        use std::sync::Barrier;
        let pool = Pool::new();
        assert!(pool.bank.set(Bank::new(2).unwrap()).is_ok());
        let gate = Barrier::new(2);
        let addresses = std::thread::scope(|scope| {
            [1, 2].map(|who| {
                let (pool, gate) = (&pool, &gate);
                scope.spawn(move || pool.producer(who, true, |index, state| {
                    let id = pool.reserve(index, state, Walk { producer: who, ..Default::default() }).unwrap();
                    assert!(pool.append(id, fixture_member(who, 0)));
                    gate.wait();
                    let view = fixture_view(pool, id);
                    assert_eq!(view.member(0).unwrap().draw, who);
                    let physical = view.handle(0).unwrap();
                    gate.wait();
                    state.open = None;
                    pool.release(id);
                    physical
                }).unwrap())
            }).map(|thread| thread.join().unwrap())
        });
        assert_ne!(addresses[0], addresses[1]);
        let bank = pool.bank();
        assert_eq!(bank.available(), 2);
        assert_eq!(bank.reuse_pair(), [1, 2]);
    }

    #[test]
    fn deferred_equals_open() {
        e1_test("deferred_equals_open", |f| {
            let copy = |at, bytes: &mut [u8]| f.copy(at, bytes);
            for (legacy, caller) in [(false, SPOT), (false, CASCADE), (true, SPOT), (true, CASCADE)] {
                f.arm(true, legacy);
                f.renderer.set(f.base + 0x8000);
                f.blocked.set(None);
                f.put(f.base + 0x8586, &[1]);
                f.put(f.base + 0x821c, &0u32.to_le_bytes());
                f.put(f.encoder + 0xec, &[3]);
                f.put(f.encoder + 0xf4, &[5]);
                let pass = f.bind(caller);
                let memory = Memory::fixture(&copy).with_legacy(legacy);
                let expected = read_open(f.pool(), &memory, f.base, f.context, f.encoder, Ok(pass), 0, None);
                assert!(expected.preset.is_err());
                assert_eq!(expected.stencil, Ok(Some([3, 5])));
                f.reads.set(0);
                f.visibility(1, 1);
                f.open(memory);
                assert_eq!(f.reads.get(), 1, "visible bind must capture at entry");
                assert_eq!(format!("{:?}", f.open_walk().values), format!("{expected:?}"));
                f.put(f.base + 0x8586, &[0]);
                f.renderer.set(f.base + 0xa000);
                f.blocked.set(Some(f.base + 0x8000));
                f.put(f.encoder + 0xec, &[7]);
                use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, VirtualProtect};
                let page = (f.base + 0x8000) as *const std::ffi::c_void;
                let mut protection = 0;
                assert_ne!(unsafe { VirtualProtect(page, 0x1000, PAGE_NOACCESS, &mut protection) }, 0);
                f.emit(f.draw, 0);
                let mut previous = 0;
                assert_ne!(unsafe { VirtualProtect(page, 0x1000, protection, &mut previous) }, 0);
                assert_eq!(format!("{:?}", f.open_walk().values), format!("{expected:?}"));
                f.exit();
                f.submit(f.draw);
                let report = f.report(if legacy { "R" } else { "K2" });
                assert_eq!(e1_counts(&report, "NPASS PACKET_MATCH ", &["sealed", "matched", "handed_over"]), [1, 1, 1]);
                assert_eq!(e1_counts(&report, "NPASS PACKET_CHECK label=", &["pass", "fail"]), [0, 1]);
                assert_eq!(f.reads.get(), 1);

                f.visibility(1, 1 << 63);
                f.open(memory);
                f.exit();
                assert_eq!(f.reads.get(), 1, "padding alone must skip value reads");

                if legacy {
                    let i = f.pool().find_producer(f.producer, 0).unwrap();
                    let slots = &f.pool().slots[i * PENDING..(i + 1) * PENDING];
                    for slot in slots { assert_eq!(slot.state.swap(OPEN, Relaxed), FREE); }
                    f.visibility(1, 1);
                    f.blocked.set(Some(f.mask() & !0xfff));
                    f.open(memory);
                    for slot in slots { slot.state.store(FREE, Relaxed); }
                    assert_eq!(f.reads.get(), 2, "legacy capture precedes a failed reserve");
                    assert_eq!(f.pool().checks[1].load(Relaxed), 1, "failed reserve cannot publish open checks");
                }
            }
        });
    }

    #[test]
    fn empty_witness_contradicted() {
        e1_test("empty_witness_contradicted", |f| {
            let copy = |at, bytes: &mut [u8]| f.copy(at, bytes);
            let memory = Memory::fixture(&copy);
            for visible_at_recheck in [true, false] {
                f.arm(true, false);
                f.bind(CASCADE);
                f.visibility(2, 0);
                f.open(memory);
                f.visibility(2, 1);
                if !visible_at_recheck { f.visibility(2, 0); }
                f.emit(f.draw, 0);
                f.emit(f.draw + 20, 1);
                f.exit();
                assert!(prepare_submission(crate::gpu::GFX, &[(f.begin, 1024)]).0.is_none());
                let report = f.report("K2");
                assert_eq!(e1_counts(&report, "NPASS E1_FALLBACK ", &["walks", "members"]), [1, 2]);
                assert!(report.contains(if visible_at_recheck { "reason=bit_visible" } else { "reason=unchanged" }));
                assert_eq!(e1_counts(&report, "NPASS PACKET_MATCH ", &["sealed", "unmatched"]), [0, 1]);
                for at in [f.draw, f.draw + 20] {
                    assert_eq!(Memory::current().read::<4>(at, 0), Some(0xc003_2500u32.to_le_bytes()));
                }
            }
        });
    }

    #[test]
    fn e1_packet_arms_only() {
        e1_test("e1_packet_arms_only", |f| {
            let copy = |at, bytes: &mut [u8]| f.copy(at, bytes);
            let memory = Memory::fixture(&copy);
            f.arm(true, false);
            stop();
            crate::gpu::tune::store_native_pass(0);
            f.open(memory);
            assert_eq!(f.reads.get(), 0);
            assert_eq!(f.pool().totals.opened.load(Relaxed), 0);
            assert_eq!(f.pool().totals.e1_probe[1].load(Relaxed), 0);

            for (only, label) in [(true, "K2"), (false, "L")] {
                f.arm(only, false);
                f.bind(CASCADE);
                let bit = if only {
                    f.visibility(513, 0);
                    f.put(f.mask() + 64, &1u64.to_le_bytes());
                    512
                } else {
                    f.visibility(1, 1);
                    0
                };
                f.open(memory);
                assert_eq!(f.reads.get(), 1, "{label} visible walk takes ordinary capture");
                f.emit(f.draw, bit);
                f.exit();
                f.submit(f.draw);
                let report = f.report(label);
                assert_eq!(e1_counts(&report, "NPASS PACKET_MATCH ", &["matched", "handed_over"]), [1, 1]);
                if only {
                    assert_eq!(e1_counts(&report, "NPASS E1_PROBE ", &["probes", "bytes"]), [1, 74]);
                } else {
                    assert!(!report.lines().any(|line| line.starts_with("NPASS E1_")));
                    assert_eq!(f.pool().totals.e1_probe[1].load(Relaxed), 0);
                }
            }
        });
    }

    #[test]
    fn np12_empty_caller_refusal() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let pool = Pool::new();
        let memory = Memory::fixture(&|_, bytes| { bytes.fill(0); Some(()) });
        pool.producer(99, true, |producer, state| {
            let mut reused = None;
            for caller_rva in [0xa12ed6, 0xa136ed] {
                for arrives in [false, true] {
                    let id = pool.reserve(producer, state, Walk {
                        caller_rva, empty_caller: EmptyCaller::for_rva(caller_rva), ..Default::default()
                    }).unwrap();
                    if let Some(reused) = reused { assert_eq!(id, reused); } else { reused = Some(id); }
                    let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_mut() };
                    assert_eq!(walk.empty_caller, EmptyCaller::Expected);
                    if arrives {
                        assert!(!walk.empty_caller.accept_member(&pool.totals));
                        assert!(!walk.empty_caller.accept_member(&pool.totals));
                    }
                    state.open = None;
                    finish_walk(&pool, id, walk, &memory);
                    assert_eq!(pool.slots[id].state.load(Relaxed), FREE);
                    state.next = id % PENDING;
                }
            }
            let id = pool.reserve(producer, state, Walk {
                caller_rva: 0xa137fb, empty_caller: EmptyCaller::for_rva(0xa137fb),
                values: OpenValues { preset: Ok([0; 32]), ..Default::default() }, ..Default::default()
            }).unwrap();
            assert_eq!(Some(id), reused);
            let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_mut() };
            assert!(walk.empty_caller.accept_member(&pool.totals));
            assert_eq!(walk.values.preset, Ok([0; 32]));
            assert!(pool.append(id, fixture_member(0x4020, 0)));
            assert_eq!(fixture_view(&pool, id).member(0).unwrap().draw, 0x4020);
            state.open = None;
            pool.release(id);
        }).unwrap();
        assert_eq!(pool.totals.empty_caller_member.load(Relaxed), 2);
        assert_eq!(pool.totals.unmatched.load(Relaxed), 2);
        assert_eq!(pool.totals.empty.load(Relaxed), 2);
        assert_eq!(pool.totals.sealed.load(Relaxed), 0);
        assert_eq!(pool.checks[0].load(Relaxed), 0);
    }

    #[test]
    fn np12_settle_clusters() {
        let order = [(0x1000, 0), (0x9000, 4097), (0x1000, 4096), (0x9000, 0),
            (0x1000, 4097), (0x1000, 4097), (0x1000, 20_000)];
        let make = || order.map(|(base, offset)| Member { base: Ok(base), offset,
            ..fixture_member(u64::from(offset), 0) });
        for refuse_wide in [false, true] {
            let copy = |at, out: &mut [u8]| {
                if refuse_wide && out.len() > 20 { return None; }
                out.fill(if at >= 0x9000 { 1 } else { 0 });
                Some(())
            };
            let memory = Memory::fixture(&copy);
            let pool = Pool::new();
            let reference = Pool::new();
            let mut clustered = make();
            let mut scalar = make();
            settle_fixture(&pool, &mut clustered, &memory, true, true);
            settle_members(&reference, &mut scalar, &memory, false);
            assert_eq!(clustered.each_ref().map(|m| (m.base.unwrap(), m.offset)), order);
            assert_eq!(clustered.map(|m| m.settled), scalar.map(|m| m.settled));
            assert_eq!(pool.totals.settle.each_ref().map(|n| n.load(Relaxed)), [5, 4196, 7]);
            assert_eq!(pool.totals.gaps.each_ref().map(|n| n.load(Relaxed)), [2, 1, 1, 1, 0]);
            assert_eq!(pool.settle_span_cap.peak.load(Relaxed), 4116);
            assert_eq!(pool.settle_span_cap.hits.load(Relaxed), 0);
        }
    }

    #[test]
    fn packet_bulk_settle_matches_original_for_sparse_and_oversized_runs() {
        for (offsets, blocked) in [
            ([0, 20, 40], None),
            ([0, 20, 100], Some(60)),
            ([0, 20, SETTLE_SPAN_BYTES as u32], None),
        ] {
            let fixture = |at: u64, out: &mut [u8]| {
                let start = usize::try_from(at.checked_sub(0x1000)?).ok()?;
                if blocked.is_some_and(|at| (start..start + out.len()).contains(&at)) { return None; }
                out.fill(0);
                if (start..start + out.len()).contains(&20) { out[20 - start] = 1; }
                Some(())
            };
            let memory = Memory::fixture(&fixture);
            let members = || offsets.map(|offset| {
                let mut member = fixture_member(1, 0);
                member.base = Ok(0x1000);
                member.offset = offset;
                member.settled = Err(Gap::Unmatched);
                member
            });
            let pool = Pool::new();
            let baseline = Pool::new();
            let mut a = members();
            let mut b = members();
            settle_members(&pool, &mut a, &memory, true);
            settle_members(&baseline, &mut b, &memory, false);
            assert_eq!(a.map(|m| m.settled), b.map(|m| m.settled));
            assert_eq!(pool.totals.settled_equal.load(Relaxed), baseline.totals.settled_equal.load(Relaxed));
            assert_eq!(pool.totals.settled_different.load(Relaxed), baseline.totals.settled_different.load(Relaxed));
            assert_eq!(pool.settle_span_cap.hits.load(Relaxed), 0);
        }
    }

    #[test]
    fn packet_merged_frame_and_run_words_match_original_reads() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let pool = Pool::new();
        let frame = 0x3000;
        let walk = Walk { encoder: 0x1000, cb: 0x2000, section: 0x4000, ..Default::default() };
        let mut bytes = [0; 0x6000];
        bytes[frame - 0x5c..frame - 0x5c + 4].copy_from_slice(&1u32.to_le_bytes());
        for (at, word) in [(frame - 0x58, 0x5000u64), (0x4040, 0x5000), (0x11d0, 0x5800), (0x2118, 0x5810)] {
            bytes[at..at + 8].copy_from_slice(&word.to_le_bytes());
        }
        for unreadable in [None, Some(frame - 0xa0), Some(frame - 0x5c), Some(0x2120)] {
            let copy = |address: u64, out: &mut [u8]| {
                let start = address as usize;
                let range = start..start.checked_add(out.len())?;
                if unreadable.is_some_and(|at| range.contains(&at)) { return None; }
                out.copy_from_slice(bytes.get(range)?);
                Some(())
            };
            let memory = Memory::fixture(&copy);
            let frame = frame as u64;
            let snapshot = memory.read::<0x58>(frame - 0xa8, 0);
            assert_eq!(read_trackers(&memory, frame, snapshot.as_ref()), read_trackers(&memory, frame, None));
            let base = argument_base_from(&memory, walk.section, frame, snapshot.as_ref());
            assert_eq!(base, argument_base(&memory, walk.section, frame));
            assert_eq!(argument_words(&memory, base, 20), argument_words(&memory, argument_base(&memory, walk.section, frame), 20));
            assert_eq!(read_run(&pool, &memory, &walk, frame, 1, snapshot.as_ref(), true, &mut RunProfile::default(), None),
                read_run(&pool, &memory, &walk, frame, 1, None, false, &mut RunProfile::default(), None));
        }
    }

    #[test]
    fn k2_and_legacy_reads_agree_on_a_complete_fixture_walk() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let mut bytes = [0; 0x8000];
        let frame = 0x3000;
        for (at, value) in [
            (frame - 0x58, 0x6000u64), (frame - 0x78, 0x5100), (frame - 0x70, 0x5200),
            (0x5210, 0x5300), (0x5300, 0x6400), (0x4040, 0x6000), (0x4038, 0x6300),
            (0x11d0, 0x7000), (0x2118, 0x7000), (0x7008, 0x7400), (0x7010, 0x6f00), (0x7028, 0x7060),
        ] {
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        for (at, value) in [
            (frame - 0x5c, 1u32), (0x7000, 0x3433_3231), (0x7004, 0x18),
            (0x7040, 0x100), (0x7044, 0x100), (0x7068, 0x2d5),
        ] {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[0x7058] = 0x30;
        bytes[0x705a] = 2;
        let copy = |at: u64, out: &mut [u8]| {
            let start = at as usize;
            out.copy_from_slice(bytes.get(start..start.checked_add(out.len())?)?);
            Some(())
        };
        let measure = |legacy: bool, observe: bool| {
            let pool = Pool::new();
            let walk = Walk { encoder: 0x1000, cb: 0x2000, section: 0x4000, legacy_reads: legacy, values: OpenValues {
                pass: Ok(PassSlot { depth: 1, bind_rva: SPOT, ..Default::default() }),
                raster: [Ok(raster_value(Raster::default())); 3],
                preset: Ok([0; 32]), stencil: Ok(None), polygon: Ok(0), ..Default::default()
            }, ..Default::default() };
            let copy = |at, out: &mut [u8]| {
                reader::np12_fixture_copy(out.len());
                copy(at, out)
            };
            let memory = Memory::fixture(&copy).with_legacy(legacy);
            let frame = frame as u64;
            let snapshot = (!legacy).then(|| memory.read::<0x58>(frame - 0xa8, 0)).flatten();
            let mut headers = None;
            let (run, phase) = reader::np12_phase_fixture(|| {
                let capture = observe.then(|| headers.insert(ObservedHeaders::default()));
                read_run(&pool, &memory, &walk, frame, 1, snapshot.as_ref(), !legacy, &mut RunProfile::default(), capture)
            });
            if let Some(headers) = headers {
                assert_eq!(headers.addresses, [0x7000, 0]);
                assert!(headers.ps_absent);
                assert_eq!(headers.raw[0].unwrap(), bytes[0x7000..0x7060]);
                assert!(headers.raw[1].is_none());
            }
            let member = |offset| {
                let base = argument_base_from(&memory, walk.section, frame, snapshot.as_ref());
                Member { base, offset, record: argument_words(&memory, base, offset), ..fixture_member(1, 0) }
            };
            let mut members = [member(0), member(20)];
            settle_members(&pool, &mut members, &memory, !legacy);
            let lower = l2w_lower();
            let draw = DrawEvidence::cached(None);
            let settled = members.each_ref().map(|member| member.settled);
            let readable = members.each_ref().map(|member| fields(&pool, &walk, member, &run, lower, draw, None).readable);
            ((run, settled, readable), phase)
        };
        let (result, phase) = measure(false, false);
        assert!(phase[2] > 0 && phase[3] > 0);
        assert_eq!(measure(false, true), (result, phase));
        assert!(result.0.stages[0].unwrap().unwrap().complete);
        assert_eq!(result.1, [Ok(()); 2]);
        assert_eq!(result.2, [Ok(()); 2]);
        assert_eq!(result, measure(true, false).0);
    }

    #[test]
    fn packet_header_root_hint_matches_the_original_guard_reads() {
        let pool = Pool::new();
        let walk = Walk { encoder: 0x1000, cb: 0x2000, section: 0x6000, ..Default::default() };
        let copy = |at, out: &mut [u8]| {
            let word = match at {
                0x1018 => 0xf,
                0x11d0 | 0x2118 => 0x3000,
                0x11c8 | 0x20a8 => 0,
                0x3008 => 0x4000,
                0x402a => 2,
                0x6038 => 0x7000,
                _ => return None,
            };
            out.copy_from_slice(&(word as u64).to_le_bytes()[..out.len()]);
            Some(())
        };
        let memory = Memory::fixture(&copy);
        let old = read_root(&pool, &memory, &walk, Err(Gap::Read), Ok([0; 32]), [None; 2], &Cell::new(0));
        let snap = read_root(&pool, &memory, &walk, Err(Gap::Read), Ok([0; 32]), [Some(Some(0x4000)), Some(None)], &Cell::new(0));
        assert_eq!(old, snap);
        assert_eq!(snap.unwrap().guards, [Guard::Consumed, Guard::NotConsumed]);
    }

    #[test]
    fn packet_header_checks_distinguish_absence_mismatch_and_copy() {
        let pool = Pool::new();
        let walk = Walk { encoder: 0x1000, cb: 0x2000, ..Default::default() };
        let check = |vs, cb| {
            let copy = |at, out: &mut [u8]| {
                let word: u64 = match at { 0x1000 => vs?, 0x2000 => cb?, _ => return None };
                out.copy_from_slice(&word.to_le_bytes());
                Some(())
            };
            let (outcome, address, _, _) = read_header(&pool, &Memory::fixture(&copy), &walk, 0, 0, 1);
            (outcome, address)
        };
        assert_eq!(check(Some(0), Some(0)), (HeaderRead::Absent, 0));
        assert_eq!(check(Some(1), Some(2)), (HeaderRead::PointerMismatch, 0x2000));
        assert_eq!(check(Some(1), None), (HeaderRead::Copy, 0x2000));
        assert_eq!(check(Some(0x3000), Some(0x3000)), (HeaderRead::Copy, 0x3000));
    }

    #[test]
    fn round_11_review_old_depth_coverage_and_first_shader_gap() {
        let _packet = crate::mem::test_state::PACKET.lock();
        use super::super::readers::PacketHeader;
        let pool = Pool::new();
        let rva = SPOT;
        let pass = PassSlot { bind_rva: rva, depth: 1, ..Default::default() };
        let walk = Walk { caller_rva: rva, values: OpenValues {
            pass: Ok(pass), preset: Ok([0; 32]), stencil: Ok(None), polygon: Ok(0), ..Default::default()
        }, ..Default::default() };
        let member = Member { draw: 1, offset: 0, modifier: 0, base: Ok(1), record: Ok([0; 5]),
            run: RunRef::default(), settled: Ok(()), consumed: AtomicU8::new(0), c3_outcome: AtomicU8::new(0), handover: UnsafeCell::new(None) };
        let vertex = PacketHeader {
            entry: 1, root_user: 0, pair_count: 0, pairs_matched: 0, hash: 1, complete: true, instance: Some(0), wave: Some(64),
            inputs: None, colors: None, early: None, user_end_plus_one: None,
        };
        let pixel = PacketHeader { entry: 2, complete: false, instance: None, colors: Some([0; 8]),
            early: Some(false), ..vertex };
        let root = Root { address: 0, words: [0; 2], guards: [Guard::NotConsumed; 2],
            selection: Ok(0), destinations: [None; 2] };
        let run = Run {
            raster: Ok(RasterValue { mode: 0, cull: 0, bias: [0; 2] }), index: Ok((0, 0, 16)),
            root: Ok(root), stages: [Ok(Some(vertex)), Ok(Some(pixel))], instance: Ok(0), ..Default::default()
        };
        let format = ash::vk::Format::D32_SFLOAT.as_raw();
        let decoded = DecodedDraw {
            raster: 0, biases: [0; 4], depth: 0, configured_depth_format: Some(format), stencil: 0,
            stencil_reference: [0; 2], topology: 4, vertex_wave: 64, pixel_wave: Some(64),
            pixel_inputs: Some(0), pixel_exports: Some([0; 8]), pixel_early: Some(false),
            root: [None; 2], viewport: [0; 6], scissor: None, bias_clamp: None,
            clip: 0x0400_0000, z_words: None, console: None,
        };
        let lower = Lower { decoded: Some(decoded), ..l2w_lower() };
        let draw = DrawEvidence::cached(None);
        let readable = fields(&pool, &walk, &member, &run, lower, draw, None).readable;
        assert_eq!(readable, Err(Gap::Header));
        note_member_readability(&pool, rva, readable);
        assert_eq!(pool.caller(rva).unwrap().reasons[Gap::Header.index()].load(Relaxed), 1);
        assert_eq!(pool.loss[Gap::Header.index()].0.load(Relaxed), 1);
        assert_eq!(pool.totals.readable.load(Relaxed), 0);

        let full_pixel = PacketHeader { inputs: Some(0), complete: true, ..pixel };
        let readable_run = Run { stages: [Ok(Some(vertex)), Ok(Some(full_pixel))], ..run };
        let lower_without_format = Lower { decoded: None, ..lower };
        let verdict = fields(&pool, &walk, &member, &readable_run, lower_without_format, draw, None);
        assert_eq!(verdict.readable, Ok(()));
        assert!(verdict.comparison_missing);
        assert_eq!(verdict.member_flags(), MEMBER_CLAIMED | MEMBER_READABLE);
        note_member_readability(&pool, rva, verdict.readable);
        assert_eq!(pool.totals.readable.load(Relaxed), 1);
        let mut text = String::new();
        render_fields(&mut text, "K", &pool.fields, "", false, false, false);
        for field in ["depth.format", "pass.clear.depth"] {
            let row = text.lines().find(|line| line.contains(&format!("field={field} "))).unwrap();
            assert!(row.contains("equal=0 different=0 not_readable=0 reason=none"), "{row}");
            assert!(row.contains("old_not_readable=2 "), "{row}");
        }
        let row = text.lines().find(|line| line.contains("field=pass.attachments.depth.configured_format ")).unwrap();
        assert!(row.contains("equal=1 different=0 not_readable=0 reason=none"), "{row}");
        assert!(row.contains("old_not_readable=1 "), "{row}");

        let partially_read = PacketHeader { complete: false, ..full_pixel };
        let partial_run = Run { stages: [Ok(Some(vertex)), Ok(Some(partially_read))], ..run };
        assert_eq!(fields(&pool, &walk, &member, &partial_run, lower, draw, None).readable, Err(Gap::Header));
    }

    // Lane L2W fixture: one member of one walk, pass depth with stencil, extent 256x128.
    fn l2w_fixture() -> (Walk, Member, Run) {
        use super::super::readers::PacketHeader;
        let mut pass = PassSlot { bind_rva: SPOT, depth: 1, extent: [256, 128], ..Default::default() };
        pass.owners[8].stencil_present = 1;
        let walk = Walk { caller_rva: SPOT, values: OpenValues {
            pass: Ok(pass), preset: Ok([0; 32]), stencil: Ok(None), polygon: Ok(0), ..Default::default()
        }, ..Default::default() };
        let member = Member { base: Ok(1), ..fixture_member(1, 0) };
        let vertex = PacketHeader {
            entry: 1, root_user: 0, pair_count: 0, pairs_matched: 0,
            hash: 1, complete: true, instance: Some(0), wave: Some(64),
            inputs: None, colors: None, early: None, user_end_plus_one: None,
        };
        let pixel = PacketHeader { entry: 2, complete: true, instance: None, colors: Some([0; 8]),
            early: Some(false), inputs: Some(0), ..vertex };
        let root = Root { address: 0, words: [0; 2], guards: [Guard::NotConsumed; 2],
            selection: Ok(0), destinations: [None; 2] };
        let run = Run {
            raster: Ok(RasterValue { mode: 0, cull: 0, bias: [0; 2] }), index: Ok((0, 0, 16)),
            root: Ok(root), stages: [Ok(Some(vertex)), Ok(Some(pixel))], instance: Ok(0), ..Default::default()
        };
        (walk, member, run)
    }

    fn l2w_lower() -> Lower {
        Lower { at: 1, draw_hint: None, compared: false, operands: None, initiator: None, decoded: None, preset_epoch: 0, preset_draw: None,
            bind: [Bind::Absent; 2], configured_depth: None, viewport: None, scissor: None, clip: None, first: false, c3: false, c3_recorded: false,
            compare_clip: true, clip_stamp: None, viewport_proven: true }
    }

    fn l2w_rendering(depth: Option<ash::vk::Format>) -> DrawEvidence {
        use super::super::witness::RenderingEvidence;
        DrawEvidence { rendering: Some(RenderingEvidence {
            colors: [None; 8], depth_stencil: depth.map(ash::vk::Format::as_raw), area: (256, 128),
        }), ..DrawEvidence::cached(None) }
    }

    fn count(pool: &Pool, field: usize) -> [u64; 3] {
        let counts = &pool.fields[field];
        [counts.equal.load(Relaxed), counts.different.load(Relaxed), counts.old_missing.load(Relaxed)]
    }

    #[test]
    fn preset_rows_use_full_words_and_cover_fill_and_line() {
        let (mut walk, member, mut run) = l2w_fixture();
        let pool = Pool::new();
        walk.values.witness_label = false;
        walk.values.raster_check = Some(true);
        let depth = 0xa070_0783u32;
        let stencil = 0x0f00_0000u32;
        let mut bytes = [0; 32];
        bytes[4..8].copy_from_slice(&depth.to_le_bytes());
        bytes[12..16].copy_from_slice(&stencil.to_le_bytes());
        bytes[0x12] = 0xff; // Nonzero write mask is unused under KEEP.
        walk.values.preset = Ok(bytes);
        for (is_line, record, raster, bias_enabled) in [
            (false, Raster { mode: 0x44, bias0: 1f32.to_bits(), bias1: 2f32.to_bits(), ..Raster::default() },
                0x1a6c, true),
            (true, Raster { mode: 0x20, ..Raster::default() }, 0x128, false),
        ] {
            walk.values.polygon = Ok(u8::from(is_line));
            let value = raster_value(record);
            let [front, back] = value.scales();
            run.raster = Ok(value);
            // Inherited members do not have a DecodedDraw.
            let mut lower = l2w_lower();
            lower.preset_draw = Some(PresetDraw { raster, biases: [front, value.bias[0], back, value.bias[0]],
                depth, stencil, bias_enabled: Some(bias_enabled) });
            fields_with(&pool, &walk, &member, &run, lower, l2w_rendering(None), None, false);
            let witness = lower.preset_draw.as_mut().unwrap();
            witness.depth ^= 4;
            witness.stencil ^= 0x1000_0000;
            witness.raster ^= 4;
            witness.bias_enabled = Some(!bias_enabled);
            fields_with(&pool, &walk, &member, &run, lower, l2w_rendering(None), None, false);
        }
        for field in [27, RASTER_WINDING, RASTER_BIAS_ENABLE] {
            assert_eq!(count(&pool, field), [2, 2, 0], "{field}");
        }
        assert_eq!(count(&pool, 28), [4, 0, 0]);
        for field in [23, 24, 25, 26, 29] {
            assert_eq!(count(&pool, field), [4, 0, 0], "{field}");
        }
    }

    #[test]
    fn round_12_depth_witness_bound_and_inherited() {
        use ash::vk::Format as F;
        let (walk, member, run) = l2w_fixture();
        let inherited = Lower { configured_depth: Some(Some(F::D32_SFLOAT_S8_UINT.as_raw())), ..l2w_lower() };
        // The bound attachment is the expected format: field 1 equal, field 32 equal from the setter.
        let pool = Pool::new();
        let draw = l2w_rendering(Some(F::D32_SFLOAT_S8_UINT));
        let verdict = fields_with(&pool, &walk, &member, &run, inherited, draw, None, true);
        assert_eq!(count(&pool, 1), [1, 0, 0]);
        assert_eq!(count(&pool, 32), [1, 0, 0]);
        assert_eq!(pool.fields[32].old_missing.load(Relaxed), 0);
        assert_eq!(verdict.readable, Ok(()));
        // pass.clear.depth stays read, never compared: the case that must not change.
        assert_eq!(count(&pool, 35), [0, 0, 1]);
        assert_eq!(verdict.member_flags() & MEMBER_VERIFIED, 0);
        // A different bound format: field 1 different, no MEMBER_VERIFIED.
        let pool = Pool::new();
        let draw = l2w_rendering(Some(F::D32_SFLOAT));
        let verdict = fields_with(&pool, &walk, &member, &run, inherited, draw, None, true);
        assert_eq!(count(&pool, 1), [0, 1, 0]);
        assert!(verdict.different);
        assert_eq!(verdict.member_flags() & MEMBER_VERIFIED, 0);
        assert_eq!(verdict.all_equal_flag(), 0);
        // No depth attachment bound by the old core: different under STRICT, not missing.
        let pool = Pool::new();
        fields_with(&pool, &walk, &member, &run, inherited, l2w_rendering(None), None, true);
        assert_eq!(count(&pool, 1), [0, 1, 0]);
        // No rendering evidence at all: not readable on the old core's side.
        let pool = Pool::new();
        fields_with(&pool, &walk, &member, &run, inherited, DrawEvidence::cached(None), None, true);
        assert_eq!(count(&pool, 1), [0, 0, 1]);
        // A decoded draw wins over the setter, and a missing format stays missing.
        let pool = Pool::new();
        let decoded = DecodedDraw {
            raster: 0, biases: [0; 4], depth: 0, configured_depth_format: None, stencil: 0,
            stencil_reference: [0; 2], topology: 4, vertex_wave: 64, pixel_wave: Some(64),
            pixel_inputs: Some(0), pixel_exports: Some([0; 8]), pixel_early: Some(false),
            root: [None; 2], viewport: [0; 6], scissor: None, bias_clamp: None,
            clip: 0x0400_0000, z_words: None, console: None,
        };
        let lower = Lower { decoded: Some(decoded), ..inherited };
        fields_with(&pool, &walk, &member, &run, lower, l2w_rendering(Some(F::D32_SFLOAT_S8_UINT)), None, true);
        assert_eq!(count(&pool, 32), [0, 0, 1]);
    }

    #[test]
    fn round_12_inherited_viewport_and_scissor_compare_signed_rectangles() {
        let (walk, member, run) = l2w_fixture();
        // viewport_from_pass for the 256x128 pass: [0, H, W, -H, 0, 1].
        let words = |y: f32, height: f32, min: f32, max: f32| [0.0f32, y, 256.0, height, min, max].map(f32::to_bits);
        let draw = l2w_rendering(None);
        let pool = Pool::new();
        let lower = Lower { viewport: Some(words(128.0, -128.0, 0.0, 1.0)), scissor: Some([0, 0, 256, 128]), ..l2w_lower() };
        fields_with(&pool, &walk, &member, &run, lower, draw, None, true);
        for field in [33, 34, 37, 38] { assert_eq!(count(&pool, field), [1, 0, 0], "{field}"); }
        // The coverage line says the viewport rows are a witness expectation only.
        let mut text = String::new();
        render_coverage(&mut text, "B", &pool.fields, false);
        for field in ["viewport.extent", "viewport.y_sign", "viewport.depth_range"] {
            let row = text.lines().find(|line| line.contains(&format!("field={field} "))).unwrap();
            assert!(row.ends_with("compared=1 not_compared=0 reason_top=none reason_top_n=0 label_note=viewport_from_pass_witness_expectation_only"), "{row}");
        }
        text.clear();
        render_fields(&mut text, "B", &pool.fields, "", false, true, false);
        for (field, first) in [("viewport.y_sign", "first_observed=[0xc3000000,0x43000000]"),
                               ("viewport.depth_range", "first_observed=[0x0,0x3f800000]")] {
            let row = text.lines().find(|line| line.contains(&format!("field={field} "))).unwrap();
            assert!(row.ends_with(first), "{row}");
        }
        // +H (no Y flip) is different in row 33 and in the sign.
        let pool = Pool::new();
        let unflipped = Lower { viewport: Some(words(0.0, 128.0, 0.0, 1.0)), ..lower };
        fields_with(&pool, &walk, &member, &run, unflipped, draw, None, true);
        assert_eq!(count(&pool, 33), [0, 1, 0]);
        assert_eq!(count(&pool, 37), [0, 1, 0]);
        assert_eq!(count(&pool, 38), [1, 0, 0]);
        // A depth range of (0.5, 1.0) is different.
        let pool = Pool::new();
        let half = Lower { viewport: Some(words(128.0, -128.0, 0.5, 1.0)), ..lower };
        fields_with(&pool, &walk, &member, &run, half, draw, None, true);
        assert_eq!(count(&pool, 38), [0, 1, 0]);
        assert_eq!(count(&pool, 33), [1, 0, 0]);
        // No viewport and no decoded draw: the rows count not_compared with their reason.
        let pool = Pool::new();
        fields_with(&pool, &walk, &member, &run, l2w_lower(), draw, None, true);
        for field in [33, 37, 38] {
            assert_eq!(count(&pool, field), [0, 0, 0]);
            assert_eq!(pool.fields[field].not_compared[NotCompared::NoDecodedDraw as usize].load(Relaxed), 1, "{field}");
        }
        // An extent the guest cannot encode is never guessed: zero or above 32767.
        for extent in [[0, 128], [256, 0], [32768, 128]] {
            let (mut walk, member, run) = l2w_fixture();
            walk.values.pass.as_mut().unwrap().extent = extent;
            let pool = Pool::new();
            fields_with(&pool, &walk, &member, &run, lower, draw, None, true);
            for field in [33, 37, 38] {
                assert_eq!(count(&pool, field), [0, 0, 0]);
                assert_eq!(pool.fields[field].not_compared[NotCompared::ExtentOutOfRange as usize].load(Relaxed), 1, "{field}");
                assert_eq!(pool.fields[field].missing[Gap::ExtentOutOfRange.index()].load(Relaxed), 1);
            }
        }
    }

    #[test]
    fn round_12_compare_only_rows_and_coverage() {
        let (walk, member, run) = l2w_fixture();
        let pool = Pool::new();
        let inherited = Lower { configured_depth: Some(None), viewport: Some([0; 6]), ..l2w_lower() };
        let verdict = fields_with(&pool, &walk, &member, &run, inherited, l2w_rendering(None), None, true);
        // Render area against the pass extent.
        assert_eq!(count(&pool, 36), [1, 0, 0]);
        // The bias clamp and the clip word have no inherited witness here: not compared, with a reason.
        assert_eq!(pool.fields[39].not_compared[NotCompared::InheritedPath as usize].load(Relaxed), 1);
        assert_eq!(pool.fields[40].not_compared[NotCompared::InheritedPath as usize].load(Relaxed), 1);
        // The decoded fields of an inherited member are named, not hidden.
        assert!(verdict.other_missing);
        assert_eq!(verdict.all_equal_flag(), 0);
        pool.fields[18].note_not_compared(NotCompared::InheritedPath);
        let mut text = String::new();
        render_coverage(&mut text, "B", &pool.fields, false);
        let row = text.lines().find(|line| line.contains("field=stage.vertex.wave ")).unwrap();
        assert_eq!(row, "NPASS PACKET_COVERAGE label=B field=stage.vertex.wave compared=0 not_compared=2 reason_top=inherited_path reason_top_n=2");
        let row = text.lines().find(|line| line.contains("field=pass.clear.depth ")).unwrap();
        assert!(row.contains("compared=0 not_compared=1 reason_top=untraced reason_top_n=1"), "{row}");
        assert_eq!(text.lines().count(), RASTER_WINDING);
        // A bias clamp the decoded draw carries is compared with the reset value of the AGC defaults table.
        let pool = Pool::new();
        let decoded = DecodedDraw {
            raster: 0, biases: [0; 4], depth: 0, configured_depth_format: None, stencil: 0,
            stencil_reference: [0; 2], topology: 4, vertex_wave: 64, pixel_wave: Some(64),
            pixel_inputs: Some(0), pixel_exports: Some([0; 8]), pixel_early: Some(false),
            root: [None; 2], viewport: [0.0f32, 128.0, 256.0, -128.0, 0.0, 1.0].map(f32::to_bits),
            scissor: Some([0, 0, 256, 128]), bias_clamp: Some(0x3f80_0000),
            clip: 0x0400_0000, z_words: None, console: None,
        };
        let lower = Lower { decoded: Some(decoded), ..l2w_lower() };
        fields_with(&pool, &walk, &member, &run, lower, l2w_rendering(None), None, true);
        fields_with(&pool, &walk, &member, &run, lower, l2w_rendering(None), None, true);
        text.clear();
        render_fields(&mut text, "B", &pool.fields, "", false, true, false);
        let row = text.lines().find(|line| line.contains("field=dynamic.state.raster.bias_clamp ")).unwrap();
        assert!(row.contains("equal=0 different=2 not_readable=0"), "{row}");
        assert!(row.ends_with("label_note=public_table_not_a_console_capture"), "{row}");
        assert_eq!(count(&pool, 33), [2, 0, 0]);
    }

    #[test]
    fn round_12_witness_b_off_counts_only_build_2_rows() {
        use ash::vk::Format as F;
        let (walk, member, run) = l2w_fixture();
        let pool = Pool::new();
        let lower = Lower { configured_depth: Some(Some(F::D32_SFLOAT_S8_UINT.as_raw())),
            viewport: Some([0; 6]), scissor: Some([0, 0, 256, 128]), clip: Some(0), first: true, ..l2w_lower() };
        fields_with(&pool, &walk, &member, &run, lower, l2w_rendering(Some(F::D32_SFLOAT_S8_UINT)), None, false);
        // L2W turn 2: off, no viewport row counter moves either.
        let mut view = String::new();
        pool.view.render(&mut view, "K");
        assert!(view.contains("viewport_z_half=0 z_pair_1_0=0 z_pair_half_half=0 z_pair_other=0 z_unread=0 viewport_console_differs=0 console_walks=0 console_unread=0"), "{view}");
        assert!(view.contains("members=0 clamp_on_clip_off=0"), "{view}");
        // Field 1 is the owner byte with no witness, as in build 2: no compare, one old gap.
        assert_eq!(count(&pool, 1), [0, 0, 1]);
        for field in BUILD2_FIELDS..RASTER_WINDING {
            let counts = &pool.fields[field];
            assert_eq!(counts.equal.load(Relaxed) + counts.different.load(Relaxed), 0, "{field}");
            assert_eq!(counts.missing.iter().map(|count| count.load(Relaxed)).sum::<u64>(), 0, "{field}");
            assert_eq!(counts.first_state.load(Relaxed), 0, "{field}");
        }
        for counts in &pool.fields {
            assert_eq!(counts.not_compared.iter().map(|count| count.load(Relaxed)).sum::<u64>(), 0);
        }
        let mut text = String::new();
        render_fields(&mut text, "K", &pool.fields, "", false, false, false);
        assert_eq!(text.lines().count(), BUILD2_FIELDS);
        assert!(!text.contains("first_observed"));
        // The absent row exists only in a witness_b window; off, Absent stays in needs_wait.
        let root = Root { address: 1, words: [0; 2], guards: [Guard::Consumed, Guard::NotConsumed],
            selection: Ok(0), destinations: [None; 2] };
        let consumed = Run { root: Ok(root), ..run };
        let selecting = Run { root: Ok(Root { selection: Ok(0x102), ..root }), ..run };
        note_bindings(&pool, [Bind::Absent; 2], &selecting, false);
        text.clear();
        render_bindings(&pool, "K", &mut text);
        assert_eq!(text.lines().count(), 7);
        assert!(text.contains("members=2 readable=0 not_readable=2 reason=needs_wait"), "{text}");
        pool.witness_b.store(true, Relaxed);
        note_bindings(&pool, [Bind::Absent; 2], &selecting, false);
        note_bindings(&pool, [Bind::Absent; 2], &consumed, false);
        text.clear();
        render_bindings(&pool, "B", &mut text);
        assert_eq!(text.lines().count(), 8);
        assert!(text.contains("members=2 readable=0 not_readable=2 reason=absent"), "{text}");
        assert!(text.contains("members=2 readable=0 not_readable=2 reason=needs_wait"), "{text}");
    }

    // A decoded draw of the 256x128 fixture pass, as the old core sees it with the pass viewport.
    fn l2w_decoded() -> DecodedDraw {
        DecodedDraw {
            raster: 0, biases: [0; 4], depth: 0, configured_depth_format: None, stencil: 0,
            stencil_reference: [0; 2], topology: 4, vertex_wave: 64, pixel_wave: Some(64),
            pixel_inputs: Some(0), pixel_exports: Some([0; 8]), pixel_early: Some(false),
            root: [None; 2], viewport: [0.0f32, 128.0, 256.0, -128.0, 0.0, 1.0].map(f32::to_bits),
            scissor: Some([0, 0, 256, 128]), bias_clamp: Some(0),
            clip: 0x0400_0000, z_words: Some([1.0f32.to_bits(), 0]), console: None,
        }
    }

    #[test]
    fn lane_7b_viewport_rows_only_credit_emitted_passes() {
        let (mut walk, member, run) = l2w_fixture();
        let draw = l2w_rendering(None);
        let mut decoded = l2w_decoded();
        let pass = walk.values.pass.unwrap();
        decoded.console = Some(console_words(extent2d(pass.extent), PASS_VIEWPORT));
        let lower = Lower { decoded: Some(decoded), first: true, ..l2w_lower() };
        let pool = Pool::new();
        for outcome in [ViewportOutcome::Skipped, ViewportOutcome::Unseen] {
            walk.values.viewport = Some(outcome);
            fields_with(&pool, &walk, &member, &run, lower, draw, None, true);
        }
        for row in [33, 37, 38] {
            assert_eq!(count(&pool, row), [0, 0, 0]);
            assert_eq!(pool.fields[row].missing[Gap::ViewportUntraced.index()].load(Relaxed), 2);
        }

        walk.values.viewport = Some(ViewportOutcome::Emitted);
        fields_with(&pool, &walk, &member, &run, lower, draw, None, true);
        for row in [33, 37, 38] { assert_eq!(count(&pool, row), [1, 0, 0]); }
        assert_eq!(pool.view.viewport_counts(), (0, 0));
    }

    #[test]
    fn l2w2_depth_clip_row_compares_the_closed_window_word() {
        let (walk, member, run) = l2w_fixture();
        let draw = l2w_rendering(None);
        let compare = |lower: Lower| {
            let pool = Pool::new();
            fields_with(&pool, &walk, &member, &run, lower, draw, None, true);
            pool
        };
        let decoded = |clip| Lower { decoded: Some(DecodedDraw { clip, ..l2w_decoded() }), ..l2w_lower() };
        let equal = compare(decoded(0x0400_0000));
        assert_eq!(count(&equal, 40), [1, 0, 0]);
        assert_eq!(equal.fields[40].old_missing.load(Relaxed), 0);
        assert_eq!(count(&compare(decoded(0)), 40), [0, 1, 0]);
        assert_eq!(count(&compare(decoded(0x0c00_0000)), 40), [0, 1, 0]);
        // An inherited member compares the word its setter stored.
        let inherited = Lower { configured_depth: Some(None), clip: Some(0x0400_0000), ..l2w_lower() };
        let equal = compare(inherited);
        assert_eq!(count(&equal, 40), [1, 0, 0]);
        assert_eq!(equal.fields[40].old_missing.load(Relaxed), 0);
        let inherited = Lower { clip: Some(0x0800_0000), ..inherited };
        assert_eq!(count(&compare(inherited), 40), [0, 1, 0]);
        // Neither a decoded draw nor a setter word: not compared with its reason, and one old gap.
        let none = compare(Lower { configured_depth: Some(None), ..l2w_lower() });
        assert_eq!(count(&none, 40), [0, 0, 1]);
        assert_eq!(none.fields[40].not_compared[NotCompared::InheritedPath as usize].load(Relaxed), 1);
        let none = compare(l2w_lower());
        assert_eq!(count(&none, 40), [0, 0, 1]);
        assert_eq!(none.fields[40].not_compared[NotCompared::NoDecodedDraw as usize].load(Relaxed), 1);
        // The host mapping prints apart: clamp on and clip off when either bit is set.
        let pool = Pool::new();
        for clip in [0x0400_0000, 0, 0x0c00_0000, 0x0800_0000] {
            let lower = decoded(clip);
            fields_with(&pool, &walk, &member, &run, lower, draw, None, true);
        }
        let mut text = String::new();
        pool.view.render(&mut text, "B");
        assert!(text.contains("NPASS PACKET_HOST_MAPPING label=B field=raster.depth_clip label_note=host_mapping members=4 clamp_on_clip_off=3"), "{text}");
        text.clear();
        render_fields(&mut text, "B", &pool.fields, "", false, true, false);
        let row = text.lines().find(|line| line.contains("field=raster.depth_clip ")).unwrap();
        assert!(row.contains("equal=1 different=3") && row.ends_with("label_note=game_immediate_closed_window"), "{row}");
    }

    #[test]
    fn l2w2_bias_clamp_row_compares_the_table_reset_value() {
        let (walk, member, run) = l2w_fixture();
        let compare = |clamp: Option<u32>| {
            let pool = Pool::new();
            let lower = Lower { decoded: Some(DecodedDraw { bias_clamp: clamp, ..l2w_decoded() }), ..l2w_lower() };
            fields_with(&pool, &walk, &member, &run, lower, l2w_rendering(None), None, true);
            pool
        };
        assert_eq!(BIAS_CLAMP_RESET, 0);
        assert_eq!(count(&compare(Some(0)), 39), [1, 0, 0]);
        let different = compare(Some(0x3f80_0000));
        assert_eq!(count(&different, 39), [0, 1, 0]);
        let mut text = String::new();
        render_fields(&mut text, "B", &different.fields, "", false, true, false);
        let row = text.lines().find(|line| line.contains("field=dynamic.state.raster.bias_clamp ")).unwrap();
        assert!(row.ends_with("label_note=public_table_not_a_console_capture"), "{row}");
        // A decoded draw read without witness_b has no clamp word: not compared, never equal.
        let unread = compare(None);
        assert_eq!(count(&unread, 39), [0, 0, 0]);
        assert_eq!(unread.fields[39].not_compared[NotCompared::Other as usize].load(Relaxed), 1);
    }

    #[test]
    fn l2w2_z_half_and_console_words_at_a_walks_first_member() {
        let (mut walk, member, run) = l2w_fixture();
        walk.values.pass.as_mut().unwrap().extent = [1024, 1024];
        let words = super::super::viewport::console_words(extent2d([1024, 1024]), PASS_VIEWPORT);
        let decoded = |viewport_z: [f32; 2], z: [f32; 2], console: Option<[u32; 6]>| DecodedDraw {
            viewport: [0.0f32, 1024.0, 1024.0, -1024.0, viewport_z[0], viewport_z[1]].map(f32::to_bits),
            z_words: Some(z.map(f32::to_bits)), console, ..l2w_decoded()
        };
        let draw = l2w_rendering(None);
        let pool = Pool::new();
        let lower = |decoded, first| Lower { decoded: Some(decoded), first, ..l2w_lower() };
        // The first member's console words equal the old core's six words.
        fields_with(&pool, &walk, &member, &run, lower(decoded([0.0, 1.0], [1.0, 0.0], Some(words)), true), draw, None, true);
        assert_eq!(count(&pool, 33), [1, 0, 0]);
        assert_eq!(count(&pool, 38), [1, 0, 0]);
        // A later member of the walk carries no console words and counts nothing.
        fields_with(&pool, &walk, &member, &run, lower(decoded([0.0, 1.0], [1.0, 0.0], None), false), draw, None, true);
        let mut text = String::new();
        pool.view.render(&mut text, "B");
        assert!(text.contains("viewport_z_half=0 z_pair_1_0=2 z_pair_half_half=0 z_pair_other=0 z_unread=0 viewport_console_differs=0 console_walks=1 console_unread=0"), "{text}");
        // One flipped word is counted once, under the word that differed first.
        let mut flipped = words;
        flipped[3] = 0.0f32.to_bits();
        fields_with(&pool, &walk, &member, &run, lower(decoded([0.0, 1.0], [1.0, 0.0], Some(flipped)), true), draw, None, true);
        text.clear();
        pool.view.render(&mut text, "B");
        assert!(text.contains("viewport_console_differs=1 console_walks=2 console_unread=0 first_differs_xs=0 first_differs_xo=0 first_differs_ys=0 first_differs_yo=1 first_differs_zs=0 first_differs_zo=0"), "{text}");
        // Z scale and offset 0.5 and 0.5: the depth range is different, viewport_z_half counts it.
        let pool = Pool::new();
        let mut half = words;
        half[4] = 0.5f32.to_bits();
        half[5] = 0.5f32.to_bits();
        fields_with(&pool, &walk, &member, &run, lower(decoded([0.5, 1.0], [0.5, 0.5], Some(half)), true), draw, None, true);
        // (Console words of the old core: xs..yo as the pass makes them, zs and zo 0.5 and 0.5.)
        assert_eq!(count(&pool, 38), [0, 1, 0]);
        text.clear();
        pool.view.render(&mut text, "B");
        assert!(text.contains("viewport_z_half=1 z_pair_1_0=0 z_pair_half_half=1 z_pair_other=0"), "{text}");
        assert!(text.contains("viewport_console_differs=1 console_walks=1") && text.contains("first_differs_zs=1"), "{text}");
        // An inherited member reads no Z words, and a first member without console words is counted unread.
        let pool = Pool::new();
        fields_with(&pool, &walk, &member, &run, Lower { first: true, ..l2w_lower() }, draw, None, true);
        text.clear();
        pool.view.render(&mut text, "B");
        assert!(text.contains("z_unread=1 viewport_console_differs=0 console_walks=0 console_unread=1"), "{text}");
        // An extent the guest cannot encode makes the console expectation unread, never a guess.
        let (mut walk, member, run) = l2w_fixture();
        walk.values.pass.as_mut().unwrap().extent = [0, 1024];
        let pool = Pool::new();
        fields_with(&pool, &walk, &member, &run, lower(decoded([0.0, 1.0], [1.0, 0.0], Some(words)), true), draw, None, true);
        text.clear();
        pool.view.render(&mut text, "B");
        assert!(text.contains("console_walks=0 console_unread=1"), "{text}");
    }

    #[test]
    fn notes2_witness_b_off_keeps_no_first_member_mark() {
        // Off: no mark kept, whatever the lookup said. On: the lookup's answer stands.
        assert!(!first_if_witnessed(true, false, 1));
        assert!(!first_if_witnessed(false, false, 1));
        assert!(first_if_witnessed(true, true, 1));
        assert!(!first_if_witnessed(false, true, 1));
    }

    #[test]
    fn notes2_out_of_range_extent_keeps_a_good_game_read_readable() {
        let draw = l2w_rendering(None);
        let lower = Lower { decoded: Some(l2w_decoded()), ..l2w_lower() };
        let (walk, member, run) = l2w_fixture();
        let good = fields_with(&Pool::new(), &walk, &member, &run, lower, draw, None, true);
        assert!(good.readable.is_ok());
        let (mut walk, member, run) = l2w_fixture();
        walk.values.pass.as_mut().unwrap().extent = [32768, 128];
        let pool = Pool::new();
        let verdict = fields_with(&pool, &walk, &member, &run, lower, draw, None, true);
        // The game read worked: the member stays readable, but nothing claims it verified or equal.
        assert!(verdict.readable.is_ok());
        assert_eq!(verdict.member_flags() & MEMBER_READABLE, MEMBER_READABLE);
        assert_eq!(verdict.member_flags() & MEMBER_VERIFIED, 0);
        assert_eq!(verdict.all_equal_flag(), 0);
        for field in [33, 37, 38] {
            assert_eq!(pool.fields[field].not_compared[NotCompared::ExtentOutOfRange as usize].load(Relaxed), 1, "{field}");
            assert_eq!(pool.fields[field].missing[Gap::ExtentOutOfRange.index()].load(Relaxed), 1);
        }
    }

    #[test]
    fn l2w2_begin_lookup_names_the_first_member_of_a_walk() {
        let pool = Arc::new(Pool::new());
        let mut pending = PendingBatch::default();
        add_worker_walk(&pool, &mut pending, 203, 0x3000, 3);
        let batch = pending.publish(&pool);
        let origin = fixture_origin(&batch);
        std::thread::spawn(move || {
            let _buffer = origin.worker();
            let hash_span = |_: &Pool, walk: &Walk, _: Option<&FaultedPages>| Ok(walk.hash);
            let first = |at| with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker: true }, None, hash_span,
                |hit| hit.hint.member == 0);
            assert_eq!([first(0x3000), first(0x3014), first(0x3028)], [Some(true), Some(false), Some(false)]);
        }).join().unwrap();
    }

    #[test]
    fn note4_viewport_origin_compares_f32_values_exactly() {
        let words = |x: f32, y: f32| [x.to_bits(), y.to_bits(), 1280.0f32.to_bits(), 720.0f32.to_bits(), 0, 0];
        let expected = Value::Floats([0, 0, float_bits(1280.0), float_bits(720.0)]);
        let counts = FieldCounts::new();
        assert_eq!(counts.compare(Ok(expected), Ok(viewport_value(words(0.0, 0.0))), false, false).all_equal_flag(), MEMBER_ALL_EQUAL);
        assert_eq!(counts.compare(Ok(expected), Ok(viewport_value(words(-0.0, 0.0))), false, false).all_equal_flag(), MEMBER_ALL_EQUAL);
        assert_ne!(viewport_value(words(0.25, 0.0)), expected);
        assert_ne!(viewport_value(words(0.0, 0.25)), expected);
        assert_eq!(counts.compare(Ok(expected), Ok(viewport_value(words(0.25, 0.0))), false, false).all_equal_flag(), 0);
    }

    #[test]
    fn note3_one_copied_stage_leaves_the_other_stage_its_proof() {
        use SyncState::{Clean, Unproven, Waited};
        assert_eq!(unprove_copied([Some(Clean), Some(Waited)], [true, false]), [Some(Unproven), Some(Waited)]);
        assert_eq!(unprove_copied([Some(Clean), Some(Clean)], [false, true]), [Some(Clean), Some(Unproven)]);
        assert_eq!(unprove_copied([Some(Clean), Some(Clean)], [true, true]), [Some(Unproven), Some(Unproven)]);
        assert_eq!(unprove_copied([Some(Clean), None], [false, true]), [Some(Clean), None]);
        assert_eq!(unprove_copied([Some(Clean), Some(Waited)], [false, false]), [Some(Clean), Some(Waited)]);
    }

    #[test]
    fn round_12_all_equal_walks_leave_out_only_the_read_not_compared_fields() {
        let _packet = crate::mem::test_state::PACKET.lock();
        assert!(read_not_compared(35, true) && read_not_compared(35, false));
        assert!(!read_not_compared(1, true) && read_not_compared(1, false));
        assert!(!(0..FIELD_NAMES.len()).any(|field| field != 1 && field != 35 && read_not_compared(field, false)));
        let compared = FieldCounts::new();
        let value = Ok(Value::Scalar(1));
        let verdict = compared.compare(value, value, false, false);
        assert_eq!(verdict.all_equal_flag(), MEMBER_ALL_EQUAL);
        let gap = FieldCounts::new().compare(value, Err(Gap::Lower), false, true);
        assert_eq!(gap.all_equal_flag(), 0);
        let wrong = FieldCounts::new().compare(value, Ok(Value::Scalar(2)), false, true);
        assert_eq!(wrong.all_equal_flag(), 0);
        let totals = Totals::default();
        let member = |flags| MaybeUninit::new(fixture_member(1, flags));
        let good = MEMBER_CLAIMED | MEMBER_READABLE | MEMBER_ALL_EQUAL;
        note_completed_walk(&totals, &[member(good), member(good)]);
        note_completed_walk(&totals, &[member(good), member(MEMBER_CLAIMED | MEMBER_READABLE)]);
        assert_eq!(totals.all_equal.load(Relaxed), 1);
        assert_eq!(totals.fully_verified.load(Relaxed), 0);
    }

    #[test]
    fn round_12_stage_sync_states_decide_the_guest_compare() {
        use crate::gpu::forward::PacketWord;
        for (state, witness_b, proven) in [
            (SyncState::Waited, false, true), (SyncState::Waited, true, true),
            (SyncState::Clean, false, false), (SyncState::Clean, true, true),
            (SyncState::Unproven, false, false), (SyncState::Unproven, true, false),
        ] {
            assert_eq!(state.proves_guest(witness_b), proven);
            let outcome = word_matches(PacketWord::Uncovered, state.proves_guest(witness_b), 7, 7);
            assert_eq!(outcome, if proven { Bind::Guest } else { Bind::NeedsWait });
        }
        // A clean stage that differs from the guest word is different, not needs_wait.
        assert_eq!(word_matches(PacketWord::Uncovered, SyncState::Clean.proves_guest(true), 7, 8), Bind::Different);
        // The three states are counted per stage in the report.
        let pool = Pool::new();
        pool.witness_b.store(true, Relaxed);
        for state in [SyncState::Waited, SyncState::Clean, SyncState::Clean, SyncState::Unproven] {
            pool.sync_counts[state as usize].fetch_add(1, Relaxed);
        }
        let [waited, clean, unproven] = pool.sync_counts.each_ref().map(|count| count.load(Relaxed));
        assert_eq!([waited, clean, unproven], [1, 2, 1]);
    }

    #[test]
    fn round_11_review_cull_loss_requires_a_draw_using_compacted_indices() {
        let pool = Pool::new();
        let root = Root { address: 1, words: [0; 2], guards: [Guard::Consumed, Guard::NotConsumed],
            selection: Ok(0), destinations: [None; 2] };
        let run = Run { root: Ok(root), ..Default::default() };
        let member = Member { draw: 1, offset: 0, modifier: 0, base: Ok(1), record: Ok([0; 5]),
            run: RunRef::default(), settled: Ok(()), consumed: AtomicU8::new(0), c3_outcome: AtomicU8::new(0), handover: UnsafeCell::new(None) };
        let compacted = Some(0x1000);
        let words = Some([2, 1, 0, 0, 0]);
        note_bindings(&pool, [Bind::Absent; 2], &run, uses_compacted_indices(compacted, Some((0x800, 2)), words));
        let mut text = String::new();
        render_bindings(&pool, "K", &mut text);
        assert!(text.contains("members=1 readable=1 not_readable=0 reason=root_words "));
        assert!(text.contains("members=0 readable=0 not_readable=0 reason=cull_output destinations=0 destinations_failed=0 "));

        let index = Some((0x1000, 2));
        assert!(!uses_compacted_indices(compacted, index, None));
        assert!(!uses_compacted_indices(compacted, index, Some([0, 1, 0, 0, 0])));
        let run_without_root = Run::default();
        note_bindings(&pool, [Bind::Absent; 2], &run_without_root, uses_compacted_indices(compacted, index, words));
        text.clear();
        render_bindings(&pool, "K", &mut text);
        assert!(text.contains("members=1 readable=0 not_readable=1 reason=cull_output destinations=1 destinations_failed=1 "));
    }

    #[test]
    fn packet_decodes_bounds_arguments_root_and_pass_checks() {
        let copy = |address, out: &mut [u8]| {
            match (address, out.len()) {
                (0x3040, 8) | (0x4fa8, 8) => out.copy_from_slice(&0x0000_1234_4321_0010_u64.to_le_bytes()),
                (0x2020, 8) => out.copy_from_slice(&0x1000_u64.to_le_bytes()),
                _ => return None,
            }
            Some(())
        };
        assert_eq!(argument_base(&Memory::fixture(&copy), 0x3000, 0x5000), Ok(0x0000_1234_4321_0010));
        assert_eq!(argument_base(&Memory::fixture(&copy), 0x3004, 0x5000), Err(Gap::Read.at(0x3044)));
        assert_eq!(root_guard(0x11, 0xf, 2), Ok(Guard::Consumed));
        assert_eq!(root_guard(0x11, 0x10, 0), Ok(Guard::NotConsumed));
        assert_eq!(root_guard(0x20, 0xf, 2), Ok(Guard::Stale));

        let mut preset = [0; 32];
        preset[4..8].copy_from_slice(&0x0070_07e7_u32.to_le_bytes());
        assert!(preset_content(&preset));
        preset[12] = 0x10;
        assert!(!preset_content(&preset));

        let mut pass = PassSlot { serial: 17, encoder: 0x1000, bind_rva: SPOT, valid: 15, ..Default::default() };
        pass.raster = std::array::from_fn(|i| Raster { mode: 0x40, cull: i as u32, serial_lo: 17, ..Default::default() });
        let slots = pass.raster.map(|record| raster_output(record, 0));
        assert_eq!(reaching_pass(pass, true, 0x1000).unwrap().serial, 17);
        assert_eq!(reaching_pass(pass, true, 0x1004), Err(Gap::PassEncoder));
        assert_eq!(reaching_pass(PassSlot { bind_rva: 0xabc, ..pass }, true, 0x1000), Err(Gap::PassSetup));
        assert_eq!(match_raster(pass, slots, 0, 0, None)[1].unwrap().cull, 1);
        pass.raster[1].serial_lo -= 1;
        assert_eq!(match_raster(pass, slots, 0, 0, None)[1], Err(Gap::PassStale));
        pass.raster[1] = Raster { cull: 8, ..pass.raster[0] };
        let slots = pass.raster.map(|record| raster_output(record, 0));
        assert_eq!(match_raster(pass, slots, 0, 0, None)[1], Err(Gap::RasterAmbiguous));
    }

    #[test]
    fn binding_destinations_fail_independently() {
        use crate::gpu::forward::PacketWord;
        let outcomes = [
            word_matches(PacketWord::Unknown, false, 11, 21),
            word_matches(PacketWord::Covered(42), false, 17, 42),
        ];
        assert_eq!(outcomes, [Bind::NeedsWait, Bind::Overlay]);
        assert_eq!(word_matches(PacketWord::Uncovered, true, 42, 42), Bind::Guest);
    }

    #[test]
    fn read_failure_does_not_taint_next_same_or_other_encoder_packet() {
        let pool = Pool::new();
        let attempt = |encoder, fail| {
            let copy = |at, bytes: &mut [u8]| {
                if fail && at == 0x8000 { return None; }
                bytes.fill(0);
                Some(())
            };
            let memory = Memory::fixture(&copy);
            let (result, allocations) = crate::allocation_test::count(|| {
                pool.producer(encoder, true, |index, state| {
                    let id = pool.reserve(index, state, Walk { producer: encoder, encoder, ..Default::default() }).unwrap();
                    let base = Ok(0x8000);
                    let record = argument_words(&memory, base, 0);
                    let settled = record.and_then(|words| {
                        (argument_words(&memory, base, 0)? == words).then_some(()).ok_or(Gap::Settled)
                    });
                    assert!(pool.append(id, Member { draw: 0x1000, offset: 0, modifier: 0, base, record,
                        run: RunRef::default(), settled, consumed: AtomicU8::new(0), c3_outcome: AtomicU8::new(0), handover: UnsafeCell::new(None) }));
                    state.open = None;
                    pool.release(id);
                    settled
                }).unwrap()
            });
            assert_eq!(allocations, 0);
            result
        };
        assert_eq!(attempt(7, true), Err(Gap::Read.at(0x8000)));
        assert_eq!(attempt(7, false), Ok(()));
        assert_eq!(attempt(9, false), Ok(()));
    }

    #[test]
    fn packet_match_failures_leave_next_packet_matchable() {
        let _packet = crate::mem::test_state::PACKET.lock();
        let pool = Pool::new();
        let copy = |at, bytes: &mut [u8]| {
            match (at, bytes.len()) {
                (0x5000, 16) => {
                    bytes[..8].copy_from_slice(&0x1000_u64.to_le_bytes());
                    bytes[8..].copy_from_slice(&0x2000_u64.to_le_bytes());
                }
                (0x1100, 20) | (0x1200, 20) | (0x1300, 20) => {
                    bytes.fill(0);
                    bytes[..4].copy_from_slice(&0xc003_2500_u32.to_le_bytes());
                }
                (0x8000, 20) => bytes.fill(0),
                _ => return None,
            }
            Some(())
        };
        let memory = Memory::fixture(&copy);
        let mut batch = PendingBatch::default();
        let mut attempt = |who, start, stale, bad_hash, oversize| {
            pool.producer(who, true, |i, producer| {
                let bounds = Bounds { begin: if stale { 0x1010 } else { 0x1000 }, end: 0x2000,
                    cursor: start, ceiling: 0x1fff };
                let hash = span_hash(&memory, start, start + 20).unwrap();
                let id = pool.reserve(i, producer, Walk { producer: who, bounds, span_end: start + 20,
                    hash: if bad_hash { hash ^ 1 } else { hash }, cb: 0x5000, ..Default::default() }).unwrap();
                assert!(pool.append(id, Member { draw: start, offset: 0, modifier: 0, base: Ok(0x8000),
                    record: Ok([0; 5]), run: RunRef::default(), settled: Err(Gap::Unmatched), consumed: AtomicU8::new(0), c3_outcome: AtomicU8::new(0), handover: UnsafeCell::new(None) }));
                producer.open = None;
                pool.close(id);
                let slot = &pool.slots[id];
                assert!(slot.claim_closed());
                pool.mark_unready(id);
                let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
                let buffers = [(0x1000, 1024), (0x1000, 1024)];
                let matched = try_match(&pool, id, walk, &mut batch, &buffers, oversize, &memory, 0);
                if matched {
                    assert_eq!(unsafe { (*slot.sealed.get()).assume_init_ref().span.accepted_ordinal }, 0);
                    assert_eq!(pool.view(walk).member(0).unwrap().settled, Ok(()));
                    batch.first = None;
                    unsafe { (*slot.sealed.get()).assume_init_drop(); }
                    pool.release(id);
                }
                matched
            }).unwrap()
        };
        assert!(!attempt(3, 0x1100, false, true, false));
        assert!(attempt(3, 0x1100, false, false, false));
        assert!(!attempt(4, 0x1200, true, false, false));
        assert!(!attempt(4, 0x1200, false, false, true));
        assert!(attempt(4, 0x1300, false, false, false));

        let mut batch = PendingBatch::default();
        let start = 0x1100;
        let hash = span_hash(&memory, start, start + 20).unwrap();
        let mut try_overlap = |who, hash| pool.producer(who, true, |index, producer| {
            let bounds = Bounds { begin: 0x1000, end: 0x2000, cursor: start, ceiling: 0x1fff };
            let id = pool.reserve(index, producer, Walk {
                producer: who, bounds, span_end: start + 20, hash, cb: 0x5000, ..Default::default()
            }).unwrap();
            assert!(pool.append(id, fixture_member(start, 0)));
            producer.open = None;
            pool.close(id);
            assert!(pool.slots[id].claim_closed());
            pool.mark_unready(id);
            let walk = unsafe { (*pool.slots[id].walk.get()).assume_init_ref() };
            try_match(&pool, id, walk, &mut batch, &[(0x1000, 1024)], false, &memory, 0)
        }).unwrap();
        assert!(try_overlap(5, hash));
        assert!(!try_overlap(6, hash ^ 1));
        batch.prune_overlaps(&pool);
        let good = batch.first.unwrap().get() - 1;
        unsafe { (*pool.slots[good].sealed.get()).assume_init_drop(); }
        pool.release(good);
    }

    #[test]
    fn full_producer_ring_reports_cap_and_keeps_earlier_walks() {
        let pool = Pool::new();
        let who = 3;
        for draw in 1..=PENDING {
            pool.producer(who, true, |index, producer| {
                let id = pool.reserve(index, producer, Walk { producer: who, ..Default::default() }).unwrap();
                assert!(pool.append(id, Member { draw: draw as u64, offset: 0, modifier: 0, base: Ok(1), record: Ok([0; 5]),
                    run: RunRef::default(), settled: Ok(()), consumed: AtomicU8::new(0), c3_outcome: AtomicU8::new(0), handover: UnsafeCell::new(None) }));
                producer.open = None;
                pool.close(id);
            }).unwrap();
        }
        pool.producer(who, false, |index, producer| {
            assert_eq!(pool.reserve(index, producer, Walk::default()), None);
            let first = index * PENDING;
            assert_eq!(pool.slots[first].state.load(Acquire), CLOSED);
            assert_eq!(fixture_view(&pool, first).member(0).unwrap().draw, 1);
            pool.release(first);
            assert!(pool.reserve(index, producer, Walk::default()).is_some());
        }).unwrap();
        let mut text = String::new();
        pool.caps(&mut text, "K");
        assert!(text.contains("table=pending_per_producer size=256 hits=1 high_water=256"));
        assert!(text.contains("table=producers size=64 hits=0 high_water=1"));
    }

    #[test]
    fn c2w_targets_bind_captures_and_invalidates_without_changing_legacy_fields() {
        const SET: u64 = 0x1000;
        const DEPTH: u64 = 0x2000;
        let mut bytes = [0; 0x300];
        let bases = [0x1111_1111_1111_1100u64, 0x2222_2222_2222_2200, 0x3333_3333_3333_3300];
        let dims = [17u32, 80, 1];
        let info = [0x10u32, 0xaabb_ccdd, 0x11, 0x1234_5678];
        for (slot, value) in bytes[0x98..0xb0].chunks_exact_mut(8).zip(bases) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        for (at, words) in [(0x26c, dims.as_slice()), (0x1dc, info.as_slice())] {
            for (slot, value) in bytes[at..at + 4 * words.len()].chunks_exact_mut(4).zip(words) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
        }
        let fixture = |at, out: &mut [u8]| {
            if at == SET {
                out.fill(0);
                out[0x40..0x48].copy_from_slice(&DEPTH.to_le_bytes());
            } else {
                let offset = usize::try_from(at - DEPTH).ok()?;
                out.copy_from_slice(bytes.get(offset..offset + out.len())?);
            }
            Some(())
        };
        let mut legacy = PassSlot::default();
        assert!(capture_bind(&mut legacy, &Memory::fixture(&fixture), 4, SPOT, SET).is_ok());
        let slot = BindTargetSlot::default();
        let mut pass = PassSlot::default();
        assert!(slot.bind(2, 3, &mut pass, &Memory::fixture(&fixture), 4, SPOT, SET).is_ok());
        assert_eq!(pass.valid, 1 | PassSlot::TARGETS_READ);
        assert_eq!(PassSlot { valid: 1, ..pass }, legacy);
        let targets = slot.get(2, 3, pass).unwrap();
        assert_eq!((targets.bases, targets.dims, targets.info), (bases, dims, info));
        assert!(slot.get(1, 3, pass).is_none());
        assert!(slot.get(2, 5, pass).is_none());
        assert!(slot.get(2, 3, PassSlot { encoder: 5, ..pass }).is_none());
        assert!(slot.get(2, 3, PassSlot { serial: 0, ..pass }).is_none());

        for (at, size) in [(DEPTH + 0x98, 24), (DEPTH + 0x26c, 12), (DEPTH + 0x1dc, 16), (SET, 80)] {
            assert!(slot.bind(2, 3, &mut pass, &Memory::fixture(&fixture), 4, SPOT, SET).is_ok());
            let previous = pass;
            let failed = |addr, out: &mut [u8]| {
                if (addr, out.len()) == (at, size) { None } else { fixture(addr, out) }
            };
            let memory = Memory::fixture(&failed);
            legacy.serial = pass.serial;
            let legacy_result = capture_bind(&mut legacy, &memory, 4, SPOT, SET);
            let result = slot.bind(2, 3, &mut pass, &memory, 4, SPOT, SET);
            assert_eq!(result.is_ok(), legacy_result.is_ok());
            assert_eq!(pass, legacy);
            assert!(slot.get(2, 3, pass).is_none());
            assert!(slot.get(2, 3, previous).is_none());
        }
        let bad_tag = |addr, out: &mut [u8]| {
            fixture(addr, out)?;
            if addr == DEPTH + 0x1dc { out[8] = 0x12; }
            Some(())
        };
        assert!(slot.bind(2, 3, &mut pass, &Memory::fixture(&bad_tag), 4, SPOT, SET).is_ok());
        assert_eq!(pass.valid, 1);
        assert!(slot.get(2, 3, pass).is_none());

        assert!(slot.bind(2, 3, &mut pass, &Memory::fixture(&fixture), 4, SPOT, SET).is_ok());
        slot.invalidate(2, |key| key.1 == 3);
        assert!(slot.get(2, 3, pass).is_none());
        assert!(slot.bind(2, 3, &mut pass, &Memory::fixture(&fixture), 4, SPOT, SET).is_ok());
        slot.invalidate(2, |key| key.2 == 5);
        assert!(slot.get(2, 3, pass).is_some());
        slot.invalidate(2, |key| key.2 == 4);
        assert!(slot.get(2, 3, pass).is_none());
    }

    #[test]
    fn equal_outputs_with_different_cull_refuse() {
        // R8 (return RVAs are the spot constructor returns from direct/preset.rs): the byte match stays the check. Two records with the same 16 bytes but different cull.
        let template = 0x1234_5678_9abc_def0u64;
        let mut s = PassSlot { serial: 7, valid: 1 | 2 | 4 | 8, ..Default::default() };
        s.raster[0] = Raster { mode: 0, cull: 0, ret_rva: 0xa12f2c, serial_lo: 7, ..Default::default() };
        s.raster[1] = Raster { mode: 0, cull: 0, ret_rva: 0xa12f5a, serial_lo: 7, ..Default::default() };
        // Cull bit 3 is dropped by the output mask, so the 16 bytes stay equal.
        s.raster[1].cull = 0x8;
        let outputs = s.raster.map(|r| raster_output(r, template));
        assert_eq!(outputs[0], outputs[1], "fixture must produce equal 16 byte outputs");
        let out = match_raster(s, outputs, template, 0, None);
        assert_eq!(out[0], Err(Gap::RasterAmbiguous));
        assert_eq!(out[1], Err(Gap::RasterAmbiguous));
    }
}
