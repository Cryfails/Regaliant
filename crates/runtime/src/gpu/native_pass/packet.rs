//! Family 1 walk packets. A producer writes its open slot; acceptance claims closed slots.
use std::cell::UnsafeCell;
use std::fmt::Write as _;
use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, AtomicU64, Ordering::*};

use super::readers::pool::DemandZero;
use crate::mem::{GuestCopyError, WalkArmChoice, WalkArmPolicy, WalkCopyObservation};
use super::cost::reader::{self, PacketTimer, Phase};
use super::viewport::{BIAS_CLAMP_RESET, PASS_VIEWPORT, ViewRows, console_words, extent_in_range, viewport_from_pass};

// NP10-REPORT.md:10749: peak 200 members, 512 slots (2.56x).
const MEMBERS: usize = 512;
// NP10-REPORT.md:10749: peak 200 member draws in a walk. Count at most
// 512 span draws per walk (2.56x) and retain the uncapped high water.
const SPAN_DRAWS: usize = MEMBERS;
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
    ViewportUntraced, NoExpected, ExtentOutOfRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gap {
    kind: GapKind,
    address: u64,
}

#[allow(non_upper_case_globals)]
impl Gap {
    const Read: Self = Self::new(GapKind::Read);
    const PassSetup: Self = Self::new(GapKind::PassSetup);
    const PassEncoder: Self = Self::new(GapKind::PassEncoder);
    const PassStale: Self = Self::new(GapKind::PassStale);
    const Preset: Self = Self::new(GapKind::Preset);
    const RasterMismatch: Self = Self::new(GapKind::RasterMismatch);
    const RasterAmbiguous: Self = Self::new(GapKind::RasterAmbiguous);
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

    const fn new(kind: GapKind) -> Self { Self { kind, address: 0 } }
    fn at(self, address: u64) -> Self { Self { address, ..self } }
    fn index(self) -> usize { self.kind as usize }

    const ALL: [Self; 19] = [
        Self::Read, Self::PassSetup, Self::PassEncoder, Self::PassStale, Self::Preset,
        Self::RasterMismatch, Self::RasterAmbiguous, Self::Base, Self::Frame, Self::Header,
        Self::RootStale, Self::RootLength, Self::Colour, Self::Lower, Self::Unmatched, Self::Settled,
        Self::ViewportUntraced, Self::NoExpected, Self::ExtentOutOfRange,
    ];

    fn name(self) -> &'static str {
        ["checked_read", "pass_setup_unread", "pass_slot_encoder", "pass_slot_stale",
         "preset_218", "raster_slot_mismatch", "raster_ambiguous", "argument_base_disagrees",
         "walk_frame", "header_read", "root_stale_guard_off", "root_length",
         "colour_owner_consumed", "old_core_unread", "unmatched", "settled_different",
         "viewport_untraced", "no_expected_value", "extent_out_of_range"][self.index()]
    }
}

type Read<T> = Result<T, Gap>;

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
struct RasterValue {
    mode: u32,
    cull: u32,
    bias: [u32; 2],
}

impl RasterValue {
    fn scales(self) -> [u32; 2] {
        // +0x9119a9 shuffles -b1 into the first pair. +0x911a39 uses -b0.
        [self.bias[1], self.bias[0]].map(|bits| (f32::from_bits(bits) * 16.0).to_bits())
    }
}

#[derive(Clone, Copy, Debug)]
struct OpenValues {
    pass: Read<PassSlot>,
    raster: [Read<RasterValue>; 3],
    polygon: Read<u8>,
    preset: Read<()>,
    stencil: Read<Option<[u8; 2]>>,
    witness_label: bool,
    compacted_indices: Option<u64>,
}

impl Default for OpenValues {
    fn default() -> Self {
        Self {
            pass: Err(Gap::PassSetup), raster: [Err(Gap::Read); 3], polygon: Err(Gap::Read),
            preset: Err(Gap::Read), stencil: Err(Gap::Read), witness_label: true, compacted_indices: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Run {
    raster: Read<RasterValue>,
    index: Read<(u64, u32, u32)>,
    root: Read<Root>,
    stages: [Read<Option<super::readers::PacketHeader>>; 2],
    header_checks: [Option<HeaderRead>; 2],
    header_gaps: [u64; 2],
    instance: Read<u32>,
}

impl Run {
    fn unread(why: Gap) -> Self {
        Self {
            raster: Err(why), index: Err(why), root: Err(why),
            stages: [Err(why); 2], header_checks: [None; 2], header_gaps: [0; 2], instance: Err(why),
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

#[derive(Debug)]
struct Member {
    draw: u64,
    offset: u32,
    modifier: u64,
    base: Read<u64>,
    record: Read<[u32; 5]>,
    run: usize,
    settled: Read<()>,
    consumed: AtomicU8,
}

#[derive(Clone, Copy, Debug, Default)]
struct Walk {
    epoch: u64,
    serial: u64,
    producer: u64,
    caller_rva: u32,
    frame: u64,
    cb: u64,
    encoder: u64,
    context: u64,
    section: u64,
    bounds: Bounds,
    span_end: u64,
    hash: u64,
    pass_serial: u64,
    armed_ro_reads: bool,
    count: usize,
    run_count: usize,
    trackers: Option<[u32; 2]>,
    values: OpenValues,
}

struct Slot {
    state: AtomicU8,
    walk: UnsafeCell<MaybeUninit<Walk>>,
    members: UnsafeCell<[MaybeUninit<Member>; MEMBERS]>,
    runs: UnsafeCell<[MaybeUninit<Run>; MEMBERS]>,
    sealed: UnsafeCell<MaybeUninit<SealedLink>>,
    faulted_pages: UnsafeCell<MaybeUninit<FaultedPages>>,
}

// OPEN has one producer, CLOSED is immutable until claimed with one CAS,
// and CLAIMED has an exclusive acceptor before publication. After publication,
// payloads are shared and only their atomics are modified. The last batch
// owner releases the slots. No payload is read from a FREE slot.
unsafe impl Sync for Slot {}

struct Cap {
    hits: AtomicU64,
    peak: AtomicUsize,
}

impl Cap {
    const fn new() -> Self {
        Self { hits: AtomicU64::new(0), peak: AtomicUsize::new(0) }
    }

    fn see(&self, count: usize) { self.peak.fetch_max(count, Relaxed); }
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
struct Raster {
    mode: u32,
    cull: u32,
    bias0: u32,
    bias1: u32,
    ret_rva: u32,
    serial_lo: u32,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
struct PassSlot {
    serial: u64,
    encoder: u64,
    bind_rva: u32,
    valid: u32,
    colours: [u64; 8],
    depth: u64,
    set_flags: u32,
    pad0: u32,
    owners: [Owner; 9],
    extent: [u32; 2],
    raster: [Raster; 3],
    ds_preset: u64,
    ds_reference: u8,
    pad1: [u8; 3],
    ds_ret_rva: u32,
    ds_serial_lo: u32,
    pad2: u32,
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
};

const SPOT: u32 = 0xa12ed6;
const CASCADE: u32 = 0xa136ed;
const CASCADE_ALT: u32 = 0xa137fb;

const BIND: u64 = 0x912080;
const CONSTRUCT_RASTER: u64 = 0x902357;
const PRESET: u64 = 0x911ab0;

static ACTIVE: AtomicU64 = AtomicU64::new(0);
const PRESET_SWITCH: u64 = 1 << 63;
const PACKET_ONLY: u64 = 1 << 62;
const ARMED_RO_READS: u64 = 1 << 61;
// Lane L2W: the pass witness on every member, the compare-only rows and the B0 bindings
// measurement. Off, nothing this lane adds runs (stretches R, K2, K2T and every A stretch).
const WITNESS_B: u64 = 1 << 60;
const WINDOW_BITS: u64 = !(PRESET_SWITCH | PACKET_ONLY | ARMED_RO_READS | WITNESS_B);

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

pub(super) fn arm(epoch: u64, only: bool, preset: bool, armed_ro_reads: bool, witness_b: bool) {
    let Some(pool) = POOL.get() else { return; };
    for cap in [&pool.producer_cap, &pool.pending_cap, &pool.member_cap, &pool.submission_cap, &pool.caller_cap, &pool.span_draw_cap, &pool.example_cap, &pool.read_failure_cap, &pool.read_sample_cap, &pool.faulted_pages_cap] {
        cap.reset();
    }
    pool.producer_cap.see(pool.live_producers.load(Relaxed));
    pool.caller_live.store(0, Relaxed);
    for caller in &pool.callers { caller.reset(); }
    for field in &pool.fields { field.reset(); }
    let totals = &pool.totals;
    for counter in [&totals.opened, &totals.sealed, &totals.empty, &totals.members, &totals.readable,
        &totals.unmatched, &totals.freed, &totals.matched, &totals.hash_equal, &totals.hash_different,
        &totals.handed_over, &totals.settled_equal, &totals.settled_different, &totals.pass_missing,
        &totals.fully_readable, &totals.fully_verified, &totals.all_equal, &totals.setup_dropped]
    {
        counter.store(0, Relaxed);
    }
    for counter in totals.reach.counters() { counter.store(0, Relaxed); }
    totals.k2.reset(epoch);
    for (hits, rva) in &pool.loss { hits.store(0, Relaxed); rva.store(0, Relaxed); }
    for check in pool.checks.iter().chain(&pool.header_checks) { check.store(0, Relaxed); }
    for (members, destinations) in &pool.bind_counts { members.store(0, Relaxed); destinations.store(0, Relaxed); }
    for count in &pool.bind_methods { count.store(0, Relaxed); }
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
    pool.witness_b.store(witness_b, Relaxed);
    for count in &pool.sync_counts { count.store(0, Relaxed); }
    pool.view.reset();
    ACTIVE.store(epoch
        | if only { PACKET_ONLY } else { 0 }
        | if preset { PRESET_SWITCH } else { 0 }
        | if armed_ro_reads { ARMED_RO_READS } else { 0 }
        | if witness_b { WITNESS_B } else { 0 }, Release);
    super::span::GATE.fetch_or(super::span::PACKET_WALKS, Release);
}

pub(super) fn stop() {
    let active = ACTIVE.swap(0, AcqRel) & WINDOW_BITS;
    if active == 0 { return; }
    super::span::GATE.fetch_and(!super::span::PACKET_WALKS, Release);
    let Some(pool) = POOL.get() else { return; };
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
                    pool.totals.unmatched.fetch_add(1, Relaxed);
                    pool.totals.freed.fetch_add(walk.count as u64, Relaxed);
                }
                pool.release(id);
            }
        }
    }
}

fn epoch() -> u64 { ACTIVE.load(Relaxed) & WINDOW_BITS }

pub(in crate::gpu) fn active() -> bool { epoch() != 0 }

pub(super) fn setup_wanted(rva: u64, epoch: u64) -> bool {
    let active = ACTIVE.load(Relaxed);
    epoch != 0 && active & WINDOW_BITS == epoch
        && (matches!(rva, BIND | CONSTRUCT_RASTER) || rva == PRESET && active & PRESET_SWITCH != 0)
}

fn title_rva(memory: &Memory, rsp: Option<u64>, image: u64) -> u32 {
    rsp.and_then(|rsp| memory.u64(rsp, 0))
        .and_then(|address| address.checked_sub(image))
        .and_then(|rva| u32::try_from(rva).ok()).unwrap_or(0)
}

fn capture_bind(
    pass: &mut PassSlot, memory: &Memory, encoder: u64, caller: u32, set: u64,
) {
    *pass = PassSlot { serial: pass.serial.wrapping_add(1), encoder, bind_rva: caller, ..Default::default() };
    let Some(bytes) = memory.read::<80>(set, 0) else { return };
    for (i, owner) in pass.colours.iter_mut().enumerate() { *owner = qword(&bytes, i * 8); }
    pass.depth = qword(&bytes, 0x40);
    pass.set_flags = dword(&bytes, 0x48);
    for (i, address) in pass.colours.into_iter().chain([pass.depth]).enumerate() {
        if address == 0 { continue; }
        let Some([format, kind, usage, aa, flags]) = memory.read::<5>(address, 0x60) else { return; };
        let stencil_present = if i == 8 {
            let Some(stencil) = memory.u64(address, 0xa0) else { return; };
            u8::from(stencil != 0)
        } else { 0 };
        pass.owners[i] = Owner { format, kind, usage, aa, flags, stencil_present, pad: [0; 2] };
    }
    let target = pass.colours.into_iter().zip(pass.owners)
        .find_map(|(owner, info)| (owner != 0 && info.usage | 2 == 3).then_some(owner))
        .unwrap_or(pass.depth);
    if target != 0 {
        let Some(extent) = memory.read::<8>(target, 0x264) else { return; };
        pass.extent = [dword(&extent, 0), dword(&extent, 4)];
    }
    pass.valid = 1;
}

pub(super) fn capture_setup(
    site: u64, encoder: u64, second: u64, third: u64, rsp: Option<u64>, bias: Option<[u32; 2]>, tag: u64,
) {
    if !setup_wanted(site, tag) { return; }
    let _cost = only().then(|| PacketTimer::start(Phase::PacketOpen, tag)).flatten();
    let Some(pool) = POOL.get() else { return; };
    let Some(producer) = super::span::producer() else {
        if site == BIND { pool.totals.setup_dropped.fetch_add(1, Relaxed); }
        return;
    };
    let memory = Memory::current();
    let memory = if armed_ro_reads(ACTIVE.load(Relaxed), tag) {
        // Pass setup precedes walk entry, so there is no walk to memoize.
        memory.with_armed(pool, tag, None)
    } else { memory };
    let image = crate::jobidle::image_base();
    let caller = title_rva(&memory, rsp, image);
    let result = pool.producer(producer, site == BIND, |_, state| {
        if state.pass_epoch != tag {
            state.pass_epoch = tag;
            state.pass.valid = 0;
        }
        let pass = &mut state.pass;
        match site {
            BIND => {
                capture_bind(pass, &memory, encoder, caller, second);
                if pass.valid == 0 { pool.totals.setup_dropped.fetch_add(1, Relaxed); }
            }
            CONSTRUCT_RASTER if (third as u32) < 3 => {
                let Some([bias0, bias1]) = bias else { return; };
                let k = (third & 3) as usize;
                pass.raster[k] = Raster {
                    mode: second as u32, cull: third as u32, bias0, bias1,
                    ret_rva: caller, serial_lo: pass.serial as u32,
                };
                pass.valid |= 2 << k;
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
    if site == BIND && result.is_none() { pool.totals.setup_dropped.fetch_add(1, Relaxed); }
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

struct ReadFailureRow {
    count: AtomicU64,
    first: ReportSample<ReadFailureSample>,
}

impl ReadFailureRow {
    const fn new() -> Self { Self { count: AtomicU64::new(0), first: ReportSample::new() } }
}

struct FaultedPages {
    length: AtomicUsize,
    pages: [AtomicU32; FAULTED_PAGES],
}

impl FaultedPages {
    fn new() -> Self {
        Self { length: AtomicUsize::new(0), pages: [const { AtomicU32::new(0) }; FAULTED_PAGES] }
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
    fn faulted_pages(&self, walk: &Walk) -> Option<&FaultedPages> {
        // Walk open initializes the list before the slot can become closed.
        walk.armed_ro_reads.then(|| unsafe { (*self.faulted_pages.get()).assume_init_ref() })
    }

    fn read_memory<'a>(&'a self, pool: &'a Pool, walk: &Walk, memory: Memory<'a>) -> Memory<'a> {
        match self.faulted_pages(walk) {
            Some(pages) => memory.with_armed(pool, walk.epoch, Some(pages)),
            None => memory,
        }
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
}

impl K2Totals {
    const FAULT_UNIT: u32 = 1 << 16;

    fn reset(&self, epoch: u64) {
        for cell in [&self.budget, &self.read_ok, &self.fault, &self.budget_skipped] {
            cell.store(epoch << 32, Relaxed);
        }
    }

    fn update(cell: &AtomicU64, epoch: u64, change: impl Fn(u32) -> Option<u32>) -> bool {
        cell.fetch_update(Relaxed, Relaxed, |old| {
            if old >> 32 != epoch { return None; }
            change(old as u32).map(|value| (epoch << 32) | u64::from(value))
        }).is_ok()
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
        Self::update(cell, epoch, |old| Some(old.saturating_add(1)));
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
        let _ = writeln!(out, "NPASS PACKET_K2 label={label} armed_attempts={armed_attempts} read_ok={read_ok} fault={fault} budget_skipped={budget_skipped} budget={FAULT_BUDGET} budget_hit={budget_hit} faulted_pages_high={faulted_pages_high}");
    }
}

#[derive(Clone, Copy)]
struct K2Access<'a> {
    totals: &'a K2Totals,
    cap: &'a Cap,
    epoch: u64,
    pages: Option<&'a FaultedPages>,
}

impl WalkArmPolicy for K2Access<'_> {
    fn choose(&self, start: u64, end: u64, armed: bool) -> WalkArmChoice {
        if armed {
            let full = self.pages.is_some_and(FaultedPages::full);
            if full { self.cap.hit(); }
            if full || self.totals.budget_hit() {
                K2Totals::increment(&self.totals.budget_skipped, self.epoch);
                return WalkArmChoice::Refuse;
            }
        }
        if let Some(address) = self.pages.and_then(|pages| pages.known(start, end)) {
            if armed { K2Totals::increment(&self.totals.fault, self.epoch); }
            return WalkArmChoice::KnownFault(address);
        }
        if !armed || self.totals.reserve(self.epoch) { return WalkArmChoice::Copy; }
        K2Totals::increment(&self.totals.budget_skipped, self.epoch);
        WalkArmChoice::Refuse
    }

    fn completed(&self, armed: bool, result: Result<(), u64>) {
        if armed && !self.totals.complete(self.epoch, result.is_err()) { return; }
        if let Err(address) = result && let Some(pages) = self.pages
            && self.totals.budget.load(Relaxed) >> 32 == self.epoch
        {
            pages.record(address, self.cap);
        }
        if armed {
            let counter = if result.is_ok() { &self.totals.read_ok } else { &self.totals.fault };
            K2Totals::increment(counter, self.epoch);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyFailure {
    address: u64,
    error: GuestCopyError,
}

#[derive(Clone, Copy)]
struct Memory<'a> {
    mapping: u64,
    k2: Option<K2Access<'a>>,
    tracking: Option<(&'a Pool, ReadSite)>,
    _lifetime: std::marker::PhantomData<&'a ()>,
    #[cfg(test)]
    fixture: Option<&'a dyn Fn(u64, &mut [u8]) -> Option<()>>,
}

impl<'a> Memory<'a> {
    fn current() -> Self {
        Self { mapping: crate::mem::MAP_GEN.load(Acquire), k2: None, tracking: None, _lifetime: std::marker::PhantomData,
            #[cfg(test)] fixture: None }
    }

    #[cfg(test)]
    fn fixture(copy: &'a dyn Fn(u64, &mut [u8]) -> Option<()>) -> Self {
        Self { mapping: 0, k2: None, tracking: None, _lifetime: std::marker::PhantomData, fixture: Some(copy) }
    }

    fn for_site(&self, pool: &'a Pool, site: ReadSite) -> Self {
        Self { tracking: Some((pool, site)), ..*self }
    }

    fn with_armed(&self, pool: &'a Pool, epoch: u64, pages: Option<&'a FaultedPages>) -> Self {
        let k2 = K2Access { totals: &pool.totals.k2, cap: &pool.faulted_pages_cap, epoch, pages };
        Self { k2: Some(k2), ..*self }
    }

    fn read_copy(&self, address: u64, bytes: &mut [u8], observation: &mut WalkCopyObservation) -> Result<(), GuestCopyError> {
        #[cfg(test)]
        if let Some(copy) = self.fixture { return copy(address, bytes).ok_or(GuestCopyError::Fault); }
        reader::packet_read(bytes.len());
        if let Some(k2) = self.k2 {
            crate::mem::copy_checked_walk_armed(address, bytes, self.mapping, &k2, observation)
        } else if self.tracking.is_some() {
            let refused = std::cell::Cell::new(None);
            let result = crate::mem::copy_checked_walk_observed(address, bytes, self.mapping, &refused);
            observation.refusal = refused.get();
            result
        } else {
            crate::mem::copy_checked_walk(address, bytes, self.mapping)
        }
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

struct Pool {
    producers: Box<[Producer]>,
    slots: DemandZero<Slot>,
    producer_cap: Cap,
    pending_cap: Cap,
    member_cap: Cap,
    submission_cap: Cap,
    span_draw_cap: Cap,
    example_cap: Cap,
    examples_used: AtomicUsize,
    examples: [ReportSample<BiasExample>; BIAS_EXAMPLES],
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
    read_failures: [[ReadFailureRow; ReadKind::COUNT]; ReadSite::COUNT],
    read_failure_ordinals: [AtomicUsize; ReadSite::COUNT],
    read_failure_samples: [[ReportSample<ReadFailureExample>; READ_FAILURE_SAMPLES_PER_SITE]; ReadSite::COUNT],
    read_failure_live: AtomicUsize,
    read_sample_live: AtomicUsize,
    read_failure_cap: Cap,
    read_sample_cap: Cap,
    faulted_pages_cap: Cap,
    root_address: AtomicU64,
    root_words: AtomicU64,
    // The window of the last arm was a witness_b window (kept for the report, after the stop).
    witness_b: AtomicBool,
    // B0: the stage sync states of the stages bound at the draw (waited, clean, unproven).
    sync_counts: [AtomicU64; 3],
    // L2W turn 2: the viewport witness rows' own counters (witness_b only).
    view: ViewRows,
    live_producers: AtomicUsize,
    batches_live: AtomicUsize,
    batches_live_high: AtomicUsize,
}

impl Pool {
    fn new() -> Self {
        Self {
            producers: (0..PRODUCERS).map(|_| Producer::new()).collect(),
            // The atomic state is zero (FREE), and both payloads are MaybeUninit.
            slots: unsafe { DemandZero::new(PRODUCERS * PENDING) },
            producer_cap: Cap::new(), pending_cap: Cap::new(), member_cap: Cap::new(),
            submission_cap: Cap::new(), span_draw_cap: Cap::new(), example_cap: Cap::new(),
            examples_used: AtomicUsize::new(0), examples: [const { ReportSample::new() }; BIAS_EXAMPLES],
            totals: Totals::default(), fields: [const { FieldCounts::new() }; FIELD_NAMES.len()],
            callers: [const { Caller::new() }; CALLERS], caller_cap: Cap::new(), caller_live: AtomicUsize::new(0),
            loss: [const { (AtomicU64::new(0), AtomicU64::new(0)) }; Gap::ALL.len()],
            checks: [const { AtomicU64::new(0) }; 9],
            header_checks: [const { AtomicU64::new(0) }; HeaderRead::COUNT],
            bind_counts: [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 8],
            bind_methods: [const { AtomicU64::new(0) }; 2],
            read_failures: [const { [const { ReadFailureRow::new() }; ReadKind::COUNT] }; ReadSite::COUNT],
            read_failure_ordinals: [const { AtomicUsize::new(0) }; ReadSite::COUNT],
            read_failure_samples: [const { [const { ReportSample::new() }; READ_FAILURE_SAMPLES_PER_SITE] }; ReadSite::COUNT],
            read_failure_live: AtomicUsize::new(0), read_sample_live: AtomicUsize::new(0),
            read_failure_cap: Cap::new(), read_sample_cap: Cap::new(), faulted_pages_cap: Cap::new(),
            root_address: AtomicU64::new(0), root_words: AtomicU64::new(0),
            witness_b: AtomicBool::new(false), sync_counts: [const { AtomicU64::new(0) }; 3], view: ViewRows::new(),
            live_producers: AtomicUsize::new(0),
            batches_live: AtomicUsize::new(0), batches_live_high: AtomicUsize::new(0),
        }
    }

    fn bytes(&self) -> usize {
        self.producers.len() * size_of::<Producer>() + self.slots.len() * size_of::<Slot>() + size_of::<Self>()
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

    fn reserve(&self, index: usize, producer: &mut ProducerState, mut walk: Walk) -> Option<usize> {
        if producer.open.is_some() { return None; }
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
            unsafe { (*slot.walk.get()).write(walk); }
            producer.open = Some(id);
            return Some(id);
        }
        self.pending_cap.hit();
        None
    }

    fn append(&self, id: usize, member: Member) -> bool {
        let slot = &self.slots[id];
        // Called only with the producer claim and its current open slot.
        let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
        if walk.count >= MEMBERS {
            if walk.count == MEMBERS { self.member_cap.hit(); }
            walk.count += 1;
            self.member_cap.see(walk.count);
            return false;
        }
        unsafe { (&mut *slot.members.get())[walk.count].write(member); }
        walk.count += 1;
        self.member_cap.see(walk.count);
        true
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
        self.slots[id].state.store(FREE, Release);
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
        self.member_cap.render(out, label, "members_per_walk", MEMBERS);
        self.submission_cap.render(out, label, "submission_entries", SUBMISSION_ENTRIES);
        self.span_draw_cap.render(out, label, "span_draws_per_walk", SPAN_DRAWS);
        self.example_cap.render(out, label, "examples", BIAS_EXAMPLES);
        self.read_failure_cap.render(out, label, "readfail", READ_FAILURE_ROWS);
        self.read_sample_cap.render(out, label, "readfail_first", READ_FAILURE_SAMPLES);
        self.faulted_pages_cap.render(out, label, "faulted_pages", FAULTED_PAGES);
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

fn raster_value(record: Raster) -> RasterValue {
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

fn read_open(pool: &Pool, memory: &Memory, image: u64, c: u64, e: u64, pass: Read<PassSlot>, switch: bool) -> OpenValues {
    let raster_memory = memory.for_site(pool, ReadSite::RasterOpen);
    let renderer = raster_memory.word_reason(image, 0x2f0a5f8, Gap::Read);
    let polygon = raster_memory.word_reason(c, 0x68, Gap::Read)
        .and_then(|at| raster_memory.read_reason(at, 0xd86, Gap::Read)).map(|[byte]| byte);
    let raster = (|| {
        let pass = pass?;
        let polygon = polygon?;
        let slots = raster_memory.read_reason::<48>(e, 0x1d8, Gap::Read)?;
        let template = raster_memory.word_reason(image, 0x27831a8, Gap::Read)?;
        let fallback = if polygon != 0 { Some(raster_memory.read_reason::<16>(renderer?, 0x168, Gap::Read)?) } else { None };
        Ok(match_raster(pass, std::array::from_fn(|i| slots[i * 16..i * 16 + 16].try_into().unwrap()),
            template, polygon, fallback))
    })().unwrap_or_else(|why| [Err(why); 3]);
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
        preset_content(&bytes).then_some(()).ok_or(Gap::Preset)
    })();
    let stencil = if preset.is_ok() { Ok(None) } else if let Err(why) = pass { Err(why) } else {
        (|| Ok(Some([memory.read_reason::<1>(e, 0xec, Gap::Read)?[0],
            memory.read_reason::<1>(e, 0xf4, Gap::Read)?[0]])))()
    };
    let compacted_indices = super::readers::compacted_start(
        &mut |address, bytes| memory.copy(address, bytes).ok(), super::readers::stream_renderer_global(),
    );
    OpenValues { pass, raster, polygon, preset, stencil, witness_label: !switch, compacted_indices }
}

fn root_guard(mode: u32, mask: u32, length: u16) -> Read<Guard> {
    if length == 0 { return Ok(Guard::NotConsumed); }
    if mode & mask == 0 { return Ok(Guard::Stale); }
    if length != 2 { return Err(Gap::RootLength); }
    Ok(Guard::Consumed)
}

fn read_root(pool: &Pool, memory: &Memory, walk: &Walk, material: Read<u64>, state: Read<[u8; 32]>) -> Read<Root> {
    let state = state?;
    let base = memory.word_reason(walk.section, 0x38, Gap::Read)?;
    let offset = u64::from((dword(&state, 0x18) << 2) & 0x03ff_fffc);
    let address = base.checked_add(offset).ok_or(Gap::Read)?;
    let mode = memory.read_reason::<4>(walk.encoder, 0x18, Gap::Read)?;
    let guard = |encoder, cb, mode_mask| {
        let header = memory.word_reason(walk.encoder, encoder, Gap::Header)?;
        if memory.word_reason(walk.cb, cb, Gap::Header)? != header {
            return Err(Gap::Header.at(walk.cb + cb));
        }
        let length = if header == 0 { 0 } else {
            let user = memory.for_site(pool, ReadSite::RootUser).word_reason(header, 8, Gap::Read)?;
            u16::from_le_bytes(memory.for_site(pool, ReadSite::RootLength).read_reason(user, 0x2a, Gap::Read)?)
        };
        root_guard(dword(&mode, 0), mode_mask, length)
    };
    let guards = [guard(0x1d0, 0x118, 0xf)?, guard(0x1c8, 0xa8, 0x10)?];
    // The root setter copies the two dwords of the address carried by
    // its caller (+0x1d0cfd0). The packed table is a separate dereference.
    let words = [address as u32, (address >> 32) as u32];
    let selection = material.and_then(|material| memory.read::<4>(material, 0x3f4)
        .map(u32::from_le_bytes).ok_or(Gap::Read));
    let packed = |bit: u32| {
        let mask = selection.ok()?;
        if mask & (1 << bit) == 0 { return None; }
        let offset = (mask & ((1 << bit) - 1)).count_ones();
        memory.u64(address, u64::from(offset) * 8)
    };
    Ok(Root { address, words, guards, selection, destinations: [packed(1), packed(8)] })
}

fn read_run(pool: &Pool, memory: &Memory, walk: &Walk, rbp: u64, ord: u32) -> Run {
    let material = (|| {
        let list = memory.word_reason(rbp.checked_sub(0x70).ok_or(Gap::Frame)?, 0, Gap::Frame)?;
        let table = memory.word_reason(list, 0x10, Gap::Frame)?;
        memory.word_reason(table, u64::from(ord.checked_sub(1).ok_or(Gap::Frame)?) * 8, Gap::Frame)
    })();
    let state = rbp.checked_sub(0x78).ok_or(Gap::Frame)
        .and_then(|at| memory.word_reason(at, 0, Gap::Frame))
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
    let (vs_check, vs_gap, vs) = read_header(pool, memory, walk, 0x1d0, 0x118, 2);
    let (ps_check, ps_gap, ps) = read_header(pool, memory, walk, 0x1c8, 0xa8, 1);
    let instance = memory.read_reason::<1>(walk.cb, 0x1e0, Gap::Header).and_then(|[selector]| {
        if selector | 2 != 2 { return Err(Gap::Header.at(walk.cb + 0x1e0)); }
        vs.and_then(|header| header.and_then(|header| header.instance).ok_or(Gap::Header.at(vs_gap)))
    });
    Run {
        raster, index, root: read_root(pool, memory, walk, material, state), stages: [vs, ps],
        header_checks: [Some(vs_check), Some(ps_check)], header_gaps: [vs_gap, ps_gap], instance,
    }
}

fn argument_base(memory: &Memory, section: u64, rbp: u64) -> Read<u64> {
    let v = memory.read_reason::<8>(rbp.checked_sub(0x58).ok_or(Gap::Read)?, 0, Gap::Read)?;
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

struct SpanDraws<'a> {
    next_header: u64,
    end: u64,
    valid: bool,
    total: usize,
    matched: usize,
    members: &'a [MaybeUninit<Member>],
    next_member: usize,
}

impl<'a> SpanDraws<'a> {
    fn new(start: u64, end: u64, members: &'a [MaybeUninit<Member>]) -> Self {
        Self { next_header: start, end, valid: true, total: 0, matched: 0, members, next_member: 0 }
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
        while let Some(member) = self.members.get(self.next_member) {
            let member = unsafe { member.assume_init_ref() };
            if member.draw > at { break; }
            self.next_member += 1;
            if member.draw == at {
                self.matched += 1;
                break;
            }
        }
    }

    fn record(self, pool: &Pool, rva: u32) -> bool {
        if !self.valid || self.next_header != self.end { return false; }
        pool.span_draw_cap.see(self.total);
        if self.total > SPAN_DRAWS { pool.span_draw_cap.hit(); }
        if let Some(caller) = pool.caller(rva) {
            caller.span_draws.fetch_add(self.total.min(SPAN_DRAWS) as u64, Relaxed);
            caller.span_draws_not_member.fetch_add((self.total - self.matched).min(SPAN_DRAWS) as u64, Relaxed);
            caller.members_outside_span.fetch_add((self.members.len() - self.matched) as u64, Relaxed);
        }
        true
    }
}

pub(super) fn walk_open(section: u64, draw: u64, context: u64, rsp: u64) {
    let active = epoch();
    if active == 0 || super::report::scored_epoch() != Some(active) { return; }
    let _cost = PacketTimer::start(Phase::PacketOpen, active);
    let Some(pool) = POOL.get() else { return; };
    let armed_ro_reads = armed_ro_reads(ACTIVE.load(Relaxed), active);
    let faulted_pages = armed_ro_reads.then(FaultedPages::new);
    let memory = Memory::current();
    let (producer, encoder, cb, bounds) = {
        let probe = if armed_ro_reads { memory.with_armed(pool, active, faulted_pages.as_ref()) } else { memory };
        if !probe.read::<4>(draw, 0x20).is_some_and(|kind| dword(&kind, 0) == 0) { return; }
        let Some(producer) = super::span::producer() else { return; };
        let Some(encoder) = probe.u64(context, 0) else { return; };
        let Some(cb) = probe.u64(encoder, 0) else { return; };
        let Ok(bounds) = Bounds::read(&probe, cb) else { return; };
        (producer, encoder, cb, bounds)
    };
    let Some(frame) = rsp.checked_sub(8) else { return; };
    pool.producer(producer, true, |index, state| {
        if let Some(id) = state.open {
            let prior = unsafe { (*pool.slots[id].walk.get()).assume_init_ref() };
            if prior.epoch == active && rsp < prior.frame { return; }
            state.open = None;
            pool.release(id);
        }
        let pass = reaching_pass(state.pass, state.pass_epoch == active, encoder);
        let settings = ACTIVE.load(Relaxed);
        if settings & WINDOW_BITS != active { return; }
        let probe = if armed_ro_reads { memory.with_armed(pool, active, faulted_pages.as_ref()) } else { memory };
        let values = read_open(pool, &probe, crate::jobidle::image_base(), context, encoder, pass,
            settings & PRESET_SWITCH != 0);
        let opened = pool.reserve(index, state, Walk {
            epoch: active, producer, caller_rva: if state.pass_epoch == active { state.pass.bind_rva } else { 0 },
            cb, encoder, context, section, frame, bounds,
            pass_serial: pass.map_or(0, |pass| pass.serial), values, armed_ro_reads, ..Default::default()
        });
        if let Some(id) = opened {
            if let Some(pages) = faulted_pages {
                unsafe { (*pool.slots[id].faulted_pages.get()).write(pages); }
            }
            pool.totals.opened.fetch_add(1, Relaxed);
            let caller_rva = if state.pass_epoch == active { state.pass.bind_rva } else { 0 };
            if let Some(caller) = pool.caller(caller_rva) { caller.walks.fetch_add(1, Relaxed); }
            pool.checks[usize::from(values.preset.is_err())].fetch_add(1, Relaxed);
            pool.checks[2 + usize::from(!pass.is_ok_and(no_colour))].fetch_add(1, Relaxed);
            if pass.is_err() { pool.totals.pass_missing.fetch_add(1, Relaxed); }
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum HeaderRead { Pass, PointerMismatch, Copy, Layout, Stage, Partial, Absent }

impl HeaderRead {
    const COUNT: usize = Self::Absent as usize + 1;
}

fn read_header(
    pool: &Pool, memory: &Memory, walk: &Walk, encoder: u64, cb: u64, stage: u8,
) -> (HeaderRead, u64, Read<Option<super::readers::PacketHeader>>) {
    use super::readers::PacketHeaderError;

    let header = memory.for_site(pool, ReadSite::Header);
    let declaration = memory.for_site(pool, ReadSite::HeaderDecl);
    let copies = header.word_reason(walk.encoder, encoder, Gap::Header)
        .and_then(|at| header.word_reason(walk.cb, cb, Gap::Header).map(|copy| (at, copy)));
    let (at, copy) = match copies {
        Ok(pair) => pair,
        Err(why) => return (HeaderRead::Copy, why.address, Err(why)),
    };
    if copy != at {
        let address = walk.cb + cb;
        return (HeaderRead::PointerMismatch, address, Err(Gap::Header.at(address)));
    }
    if stage == 1 && at == 0 { return (HeaderRead::Absent, 0, Ok(None)); }
    let failed = std::cell::Cell::new(None);
    let retain_failure = |failure: &CopyFailure| {
        if failed.get().is_none() { failed.set(Some(failure.address)); }
    };
    let result = super::readers::packet_header(at, stage,
        &|a, bytes| header.copy(a, bytes).inspect_err(retain_failure).ok(),
        &|a, bytes| declaration.copy(a, bytes).inspect_err(retain_failure).ok(),
    );
    match result {
        Ok(value) if value.complete => (HeaderRead::Pass, 0, Ok(Some(value))),
        Ok(value) => (HeaderRead::Partial, failed.get().unwrap_or(at), Ok(Some(value))),
        Err(error) => {
            let check = match error {
                PacketHeaderError::Copy => HeaderRead::Copy,
                PacketHeaderError::Layout => HeaderRead::Layout,
                PacketHeaderError::Stage => HeaderRead::Stage,
            };
            let address = failed.get().unwrap_or(at);
            (check, address, Err(Gap::Header.at(address)))
        }
    }
}

pub(super) fn member(cb: u64, draw: u64, bit: u64, frame: u64, offset: u32, modifier: u64) {
    let active = epoch();
    if active == 0 { return; }
    let _cost = PacketTimer::start(Phase::PacketMember, active);
    let Some(pool) = POOL.get() else { return; };
    let Some(producer) = super::span::producer() else { return; };
    pool.producer(producer, false, |_, state| {
        let Some(id) = state.open else { return; };
        let slot = &pool.slots[id];
        let walk = unsafe { (*slot.walk.get()).assume_init_mut() };
        if walk.epoch != active || walk.frame != frame || walk.cb != cb { return; }
        if walk.count >= MEMBERS {
            if walk.count == MEMBERS { pool.member_cap.hit(); }
            walk.count += 1;
            pool.member_cap.see(walk.count);
            return;
        }
        pool.totals.members.fetch_add(1, Relaxed);
        if let Some(caller) = pool.caller(walk.caller_rva) { caller.members.fetch_add(1, Relaxed); }
        let memory = slot.read_memory(pool, walk, Memory::current());
        let trackers: Read<[u32; 2]> = (|| {
            let material = memory.read_reason::<4>(frame.checked_sub(0x5c).ok_or(Gap::Frame)?, 0, Gap::Frame)?;
            let state = memory.read_reason::<4>(frame.checked_sub(0x90).ok_or(Gap::Frame)?, 0, Gap::Frame)?;
            Ok([dword(&material, 0), dword(&state, 0)])
        })();
        if trackers.is_err() || trackers.ok() != walk.trackers || walk.run_count == 0 {
            let _cost = PacketTimer::start(Phase::PacketRun, active);
            let run = trackers.map_or_else(Run::unread, |trackers| read_run(pool, &memory, walk, frame, trackers[0]));
            for check in run.header_checks.into_iter().flatten() {
                pool.header_checks[check as usize].fetch_add(1, Relaxed);
            }
            if let Ok(root) = run.root {
                for guard in root.guards { pool.checks[6 + guard as usize].fetch_add(1, Relaxed); }
            }
            unsafe { (&mut *slot.runs.get())[walk.run_count].write(run); }
            walk.run_count += 1;
            walk.trackers = trackers.ok();
        }
        let base = (|| {
            let at = frame.checked_sub(0xa8).ok_or(Gap::Frame)?;
            let frame_words = memory.read_reason::<16>(at, 0, Gap::Frame)?;
            if qword(&frame_words, 0) != walk.section || qword(&frame_words, 8) != walk.context {
                return Err(Gap::Frame.at(at));
            }
            if bit.checked_mul(20) != Some(u64::from(offset)) { return Err(Gap::Frame); }
            argument_base(&memory, walk.section, frame)
        })();
        let record = argument_words(&memory.for_site(pool, ReadSite::Record), base, offset);
        let draw = Member { draw, offset, modifier, base, record, run: walk.run_count - 1,
            settled: Err(Gap::Unmatched), consumed: AtomicU8::new(0) };
        pool.append(id, draw);
    });
}

pub(super) fn walk_exit(frame: u64) {
    let active = epoch();
    if active == 0 { return; }
    let _cost = PacketTimer::start(Phase::PacketExit, active);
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
        finish_walk(pool, id, walk, &memory);
    });
}

fn finish_walk(pool: &Pool, id: usize, walk: &mut Walk, memory: &Memory) {
    let end = Bounds::read(memory, walk.cb).ok().filter(|end| end.same_backing(walk.bounds));
    let moved = end.filter(|end| end.cursor != walk.bounds.cursor);
    if moved.is_some() && let Some(caller) = pool.caller(walk.caller_rva) {
        caller.walks_cursor_moved.fetch_add(1, Relaxed);
    }
    if walk.count == 0 {
        pool.totals.empty.fetch_add(1, Relaxed);
        if let Some(caller) = pool.caller(walk.caller_rva) { caller.walks_empty.fetch_add(1, Relaxed); }
        if let Some(end) = moved {
            let mut draws = SpanDraws::new(walk.bounds.cursor, end.cursor, &[]);
            if hash_span_words(memory, walk.bounds.cursor, end.cursor, |at, word| draws.visit(at, word)).is_ok() {
                draws.record(pool, walk.caller_rva);
            }
        }
        pool.release(id);
        return;
    }
    let end = moved.filter(|_| walk.count <= MEMBERS)
        .and_then(|end| span_hash(memory, walk.bounds.cursor, end.cursor).ok().map(|hash| (end.cursor, hash)));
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
struct Totals {
    reach: Reach,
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
    settled_equal: AtomicU64,
    settled_different: AtomicU64,
    pass_missing: AtomicU64,
    fully_readable: AtomicU64,
    fully_verified: AtomicU64,
    all_equal: AtomicU64,
    setup_dropped: AtomicU64,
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
    Unmatched,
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
        return if covers { Match::Unmatched } else { Match::Keep };
    }
    if !backing_ok { return Match::Unmatched; }
    if let Some((ordinal, start, end)) = full { return Match::Take(ordinal, start, end); }
    if covers { Match::Unmatched } else { Match::Keep }
}

impl Slot {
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
}

#[derive(Default)]
struct PendingBatch {
    first: Option<std::num::NonZeroUsize>,
}

fn link(id: usize) -> std::num::NonZeroUsize {
    std::num::NonZeroUsize::new(id + 1).unwrap()
}

struct SealedLink {
    span: super::span::Sealed,
    overlap: bool,
    execution_hash: AtomicU8,
    next: Option<std::num::NonZeroUsize>,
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
            if sealed.overlap {
                unsafe { (*slot.sealed.get()).assume_init_drop(); }
                pool.totals.unmatched.fetch_add(1, Relaxed);
                pool.release(id);
            } else {
                sealed.next = kept;
                kept = Some(reference);
                pool.totals.matched.fetch_add(1, Relaxed);
            }
        }
        self.first = kept;
    }

    fn push(&mut self, pool: &Pool, id: usize, walk: &Walk, accepted: (usize, u64, u64)) {
        let (ordinal, start, end) = accepted;
        let span = super::span::Sealed::from_packet(ordinal as u32, start..end,
            walk.bounds.cursor..walk.span_end, walk.epoch, walk.producer, walk.serial, walk.count);
        unsafe { (*pool.slots[id].sealed.get()).write(SealedLink { span, overlap: false, execution_hash: AtomicU8::new(0), next: self.first }); }
        self.first = Some(link(id));
    }

    fn publish(self, pool: &Arc<Pool>) -> Batch {
        let Some(first) = self.first else { return Batch::default(); };
        let owner = Arc::new(BatchOwner { first, pool: Arc::clone(pool) });
        let live = pool.batches_live.fetch_add(1, AcqRel) + 1;
        pool.batches_live_high.fetch_max(live, Relaxed);
        Batch(Some(owner))
    }
}

impl Batch {
    pub(in crate::gpu) fn retain_for_replay(&self, capture_active: impl FnOnce() -> bool) -> Self {
        Self(self.0.as_ref().filter(|_| capture_active()).cloned())
    }

    pub(in crate::gpu) fn buffer(&self, ordinal: usize, replay: bool) -> Option<BufferGuard> {
        let origin = Origin { batch: Arc::clone(self.0.as_ref()?), ordinal, replay };
        Some(enter_origin(origin))
    }
}

impl Drop for BatchOwner {
    fn drop(&mut self) {
        let pool = &self.pool;
        let mut next = Some(self.first);
        while let Some(reference) = next {
            let id = reference.get() - 1;
            let slot = &pool.slots[id];
            let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
            if epoch() == walk.epoch {
                let members = unsafe { &(&*slot.members.get())[..walk.count] };
                note_completed_walk(&pool.totals, members);
            }
            let sealed = unsafe { (*slot.sealed.get()).assume_init_read() };
            next = sealed.next;
            drop(sealed);
            pool.release(id);
        }
        pool.batches_live.fetch_sub(1, AcqRel);
    }
}

fn note_completed_walk(totals: &Totals, members: &[MaybeUninit<Member>]) {
    let mut remaining = 0;
    let mut readable = true;
    let mut verified = true;
    let mut all_equal = true;
    for member in members {
        let member = unsafe { member.assume_init_ref() };
        let flags = member.consumed.load(Acquire);
        remaining += u64::from(flags & MEMBER_CLAIMED == 0);
        readable &= flags & MEMBER_READABLE != 0;
        verified &= flags & MEMBER_VERIFIED != 0;
        all_equal &= flags & MEMBER_ALL_EQUAL != 0;
    }
    totals.freed.fetch_add(remaining, Relaxed);
    if readable { totals.fully_readable.fetch_add(1, Relaxed); }
    if readable && verified { totals.fully_verified.fetch_add(1, Relaxed); }
    if readable && all_equal { totals.all_equal.fetch_add(1, Relaxed); }
}

#[derive(Clone)]
pub(in crate::gpu) struct Origin {
    batch: Arc<BatchOwner>,
    ordinal: usize,
    replay: bool,
}

thread_local! {
    static CURRENT: std::cell::RefCell<Option<Origin>> = const { std::cell::RefCell::new(None) };
}

pub(in crate::gpu) fn current_origin() -> Option<Origin> {
    if epoch() == 0 { return None; }
    CURRENT.with_borrow(Clone::clone)
}

pub(in crate::gpu) fn mark_replay() {
    if active() { mark_current_replay(); }
}

fn mark_current_replay() {
    CURRENT.with_borrow_mut(|current| {
        if let Some(origin) = current { origin.replay = true; }
    });
}

impl Origin {
    pub(in crate::gpu) fn worker(&self) -> BufferGuard { enter_origin(self.clone()) }
}

fn enter_origin(origin: Origin) -> BufferGuard {
    let previous = CURRENT.with(|current| current.replace(Some(origin)));
    BufferGuard { previous }
}

pub(in crate::gpu) fn suspend_origin() -> Option<BufferGuard> {
    if epoch() == 0 { return None; }
    CURRENT.with(|current| current.take()).map(|origin| BufferGuard { previous: Some(origin) })
}

pub(in crate::gpu) struct BufferGuard {
    previous: Option<Origin>,
}

impl Drop for BufferGuard {
    fn drop(&mut self) {
        drop(CURRENT.with(|current| current.replace(self.previous.take())));
    }
}

// A packet is taken only by its first whole accepted buffer. The queue's
// buffers already carry accepted ordinals after AGC filters bad entries.
pub(in crate::gpu) fn prepare_submission(queue: u32, buffers: &[(u64, u32)]) -> Batch {
    let active = epoch();
    if queue != crate::gpu::GFX || active == 0 { return Batch::default(); }
    let _cost = PacketTimer::start(Phase::PacketSeal, active);
    let Some(pool) = POOL.get() else { return Batch::default(); };
    let mut batch = PendingBatch::default();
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
                try_match(pool, id, walk, &mut batch, buffers, oversize, &memory);
            }
        }
    }
    batch.prune_overlaps(pool);
    batch.publish(pool)
}

fn try_match(pool: &Pool, id: usize, walk: &Walk, batch: &mut PendingBatch,
    buffers: &[(u64, u32)], oversize: bool, memory: &Memory<'_>) -> bool {
    let rejected = || {
        pool.totals.unmatched.fetch_add(1, Relaxed);
        pool.release(id);
        false
    };
    let backing_ok = || memory.read::<16>(walk.cb, 0).is_some_and(|bounds|
        qword(&bounds, 0) == walk.bounds.begin && qword(&bounds, 8) == walk.bounds.end);
    let selected = match match_extent(walk, buffers, oversize, oversize || backing_ok()) {
        Match::Keep => { pool.close(id); return false; }
        Match::Unmatched => return rejected(),
        Match::Take(ordinal, start, end) => (ordinal, start, end),
    };
    let members = unsafe { &mut (&mut *pool.slots[id].members.get())[..walk.count] };
    let mut draws = SpanDraws::new(walk.bounds.cursor, walk.span_end, members);
    let hash = hash_span_words(memory, walk.bounds.cursor, walk.span_end, |at, word| draws.visit(at, word));
    if hash != Ok(walk.hash) {
        if hash.is_ok() { pool.totals.hash_different.fetch_add(1, Relaxed); }
        return rejected();
    }
    let all_members_present = draws.matched == members.len();
    if !draws.record(pool, walk.caller_rva) || !all_members_present { return rejected(); }
    pool.totals.hash_equal.fetch_add(1, Relaxed);
    for member in members {
        let member = unsafe { member.assume_init_mut() };
        member.settled = member.record.and_then(|before| {
            let after = argument_words(&memory.for_site(pool, ReadSite::Settle), member.base, member.offset)?;
            if before == after {
                pool.totals.settled_equal.fetch_add(1, Relaxed);
                Ok(())
            } else {
                pool.totals.settled_different.fetch_add(1, Relaxed);
                Err(Gap::Settled)
            }
        });
    }
    // Only a verified span can make another verified span ambiguous.
    let mut next = batch.first;
    let mut overlaps = false;
    while let Some(reference) = next {
        let other = unsafe { (*pool.slots[reference.get() - 1].sealed.get()).assume_init_mut() };
        let span = &other.span;
        if span.accepted_ordinal == selected.0 as u32
            && overlap(walk.bounds.cursor, walk.span_end, span.walk.bytes.start, span.walk.bytes.end)
        {
            other.overlap = true;
            overlaps = true;
        }
        next = other.next;
    }
    batch.push(pool, id, walk, selected);
    if overlaps {
        unsafe { (*pool.slots[id].sealed.get()).assume_init_mut().overlap = true; }
    }
    true
}

fn verify_execution_hash(pool: &Pool, sealed: &SealedLink, walk: &Walk, replay: bool, hash_span: impl FnOnce() -> Read<u64>) -> bool {
    const VALID: u8 = 1;
    const INVALID: u8 = 2;
    let known = sealed.execution_hash.load(Acquire);
    if known == INVALID { return false; }
    if known == VALID && !replay { return true; }

    // Workers may read concurrently. A failed read invalidates only this
    // packet, even when a worker already published a matching hash.
    if hash_span() != Ok(walk.hash) {
        if sealed.execution_hash.swap(INVALID, AcqRel) != INVALID {
            pool.totals.hash_different.fetch_add(1, Relaxed);
            pool.totals.unmatched.fetch_add(1, Relaxed);
        }
        return false;
    }
    match sealed.execution_hash.compare_exchange(0, VALID, AcqRel, Acquire) {
        Ok(_) => true,
        Err(known) => known == VALID,
    }
}

#[derive(Clone, Copy)]
enum DrawLookup {
    Begin { worker: bool },
    Bindings,
    Claim,
}

fn find_draw<T>(
    origin: &Origin, at: u64, active: u64, lookup: DrawLookup,
    hash_span: impl Fn(&Pool, &Walk, Option<&FaultedPages>) -> Read<u64>,
    use_draw: impl FnOnce(&Pool, &Walk, &Member, &Run, Option<&FaultedPages>, bool) -> T,
) -> Option<T> {
    let pool = &origin.batch.pool;
    let reach = matches!(lookup, DrawLookup::Begin { .. }).then_some(&pool.totals.reach);
    let mut next = Some(origin.batch.first);
    while let Some(reference) = next {
        let slot = &pool.slots[reference.get() - 1];
        let sealed = unsafe { (*slot.sealed.get()).assume_init_ref() };
        next = sealed.next;
        if sealed.span.accepted_ordinal as usize != origin.ordinal || !sealed.span.walk.bytes.contains(&at) {
            continue;
        }
        let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
        if walk.epoch != active { return None; }
        let members = unsafe { &(&*slot.members.get())[..walk.count] };
        let Ok(i) = members.binary_search_by_key(&at, |member| unsafe { member.assume_init_ref() }.draw) else {
            if let Some(reach) = reach { reach.key_miss.fetch_add(1, Relaxed); }
            return None;
        };
        let member = unsafe { members[i].assume_init_ref() };
        let pages = slot.faulted_pages(walk);
        let replay_claim = origin.replay && matches!(lookup, DrawLookup::Claim)
            && member.consumed.load(Acquire) == 0;
        if !verify_execution_hash(pool, sealed, walk, replay_claim, || hash_span(pool, walk, pages)) {
            return None;
        }
        if let Some(reach) = reach {
            reach.hit.fetch_add(1, Relaxed);
            if i == 0 { reach.hit_index0.fetch_add(1, Relaxed); }
            if matches!(lookup, DrawLookup::Begin { worker: true }) { reach.hit_on_worker_cp.fetch_add(1, Relaxed); }
        }
        let run = unsafe { (&*slot.runs.get())[member.run].assume_init_ref() };
        return Some(use_draw(pool, walk, member, run, pages, i == 0));
    }
    if let Some(reach) = reach { reach.span_or_ordinal_miss.fetch_add(1, Relaxed); }
    None
}

fn with_draw<T>(at: u64, lookup: DrawLookup, use_draw: impl FnOnce(&Pool, &Walk, &Member, &Run, Option<&FaultedPages>, bool) -> T) -> Option<T> {
    with_current_draw(at, epoch(), lookup, |pool, walk, pages| {
        let memory = Memory::current();
        let memory = if pages.is_some() { memory.with_armed(pool, walk.epoch, pages) } else { memory };
        span_hash(&memory, walk.bounds.cursor, walk.span_end)
    }, use_draw)
}

fn with_current_draw<T>(
    at: u64, active: u64, lookup: DrawLookup, hash_span: impl Fn(&Pool, &Walk, Option<&FaultedPages>) -> Read<u64>,
    use_draw: impl FnOnce(&Pool, &Walk, &Member, &Run, Option<&FaultedPages>, bool) -> T,
) -> Option<T> {
    CURRENT.with_borrow(|current| {
        if matches!(lookup, DrawLookup::Begin { .. }) {
            let pool = current.as_ref().map(|origin| &origin.batch.pool).or_else(|| POOL.get());
            if let Some(pool) = pool {
                pool.totals.reach.begin_calls.fetch_add(1, Relaxed);
                if current.is_none() { pool.totals.reach.current_none.fetch_add(1, Relaxed); }
            }
        }
        find_draw(current.as_ref()?, at, active, lookup, hash_span, use_draw)
    })
}


use super::witness::{DrawEvidence, IndirectOperands};

#[derive(Clone, Copy)]
struct Lower {
    at: u64,
    compared: bool,
    operands: Option<IndirectOperands>,
    initiator: Option<u32>,
    decoded: Option<DecodedDraw>,
    bind: [Bind; 2],
    // Inherited members (repeat, append) have no DecodedDraw: the witness_b setters fill these.
    configured_depth: Option<Option<i32>>,
    viewport: Option<[u32; 6]>,
    scissor: Option<[i32; 4]>,
    // PA_CL_CLIP_CNTL (0x28810) of an inherited member, set by the witness_b setter.
    clip: Option<u32>,
    // The first member of its walk (the console words are checked there only).
    first: bool,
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

pub(in crate::gpu) fn decoded_draw(value: DecodedDraw) {
    LOWER.with(|lower| {
        if let Some(mut current) = lower.get() {
            current.decoded = Some(value);
            lower.set(Some(current));
        }
    });
}

thread_local! {
    static LOWER: std::cell::Cell<Option<Lower>> = const { std::cell::Cell::new(None) };
}

pub(in crate::gpu) struct DrawScope(Option<Lower>);

impl Drop for DrawScope {
    fn drop(&mut self) {
        let lower = LOWER.with(|lower| lower.replace(self.0));
        if lower.is_some_and(|lower| !lower.compared) && epoch() != 0
            && let Some(pool) = POOL.get()
        {
            pool.totals.reach.scope_unconsumed.fetch_add(1, Relaxed);
        }
    }
}

pub(in crate::gpu) fn begin_draw(at: u64, worker: bool) -> Option<DrawScope> {
    let active = epoch();
    if active == 0 { return None; }
    let _cost = PacketTimer::start(Phase::PacketHandover, active);
    let (_, first) = with_draw(at, DrawLookup::Begin { worker }, |_, _, member, _, _, first| (member.consumed.load(Acquire) == 0, first)).filter(|&(fresh, _)| fresh)?;
    let first = first_if_witnessed(first, witness_b_on(active), active);
    let current = Lower { at, compared: false, operands: None, initiator: None, decoded: None, bind: [Bind::Absent; 2], configured_depth: None, viewport: None, scissor: None, clip: None, first };
    Some(DrawScope(LOWER.with(|lower| lower.replace(Some(current)))))
}

/// The first-member mark of a walk, kept only under witness_b and timed as compare work. With
/// witness_b off the mark is never kept and no timer runs, so B7 matches build 2.
fn first_if_witnessed(first: bool, witness_b: bool, epoch: u64) -> bool {
    if !witness_b { return false; }
    let _witness = PacketTimer::start(Phase::PacketCompare, epoch);
    first
}

pub(in crate::gpu) fn lower_active() -> bool {
    epoch() != 0 && LOWER.with(|lower| lower.get().is_some())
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

// Rows 36.. exist only in a witness_b window; the first 36 are build 2's rows. Rows 33, 37 and 38
// compare against `viewport_from_pass` (a witness expectation only); 39 against the AGC defaults
// table; 40 against the closed window the guest emits (WD-7B section 5).
const BUILD2_FIELDS: usize = 36;
const FIELD_NAMES: [(&str, &str); 41] = [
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

fn pass_colours(pass: PassSlot) -> Read<Value> {
    super::readers::packet_color_formats(pass.colours, pass.owners.map(|owner| [owner.format, owner.usage]), pass.set_flags)
        .map(Value::Formats).ok_or(Gap::Read)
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
    let missing = Err(Gap::Lower);
    let decoded = lower.decoded;
    let actual = |value: Option<Value>| value.ok_or(Gap::Lower);
    let lower_no_colour = colours.map(|colors| colors == [None; 8]);
    let unconsumed = pass.and_then(|pass| no_colour(pass).then_some(Value::NotConsumed).ok_or(Gap::Colour));
    let absent_colour = lower_no_colour.filter(|&none| none).map(|_| Value::NotConsumed).ok_or(Gap::Lower);
    let mut readable = Ok(());
    let mut different = false;
    let mut comparison_missing = false;
    let mut other_missing = false;
    let mut record = |i: usize, expected: Read<Value>, actual: Read<Value>, witness| {
        let result = pool.fields[i].compare(expected, actual, witness, track_old_coverage(i));
        // An extent the guest cannot encode is a witness-row failure, not a failed game read: the
        // member keeps its readability, but the row stays uncompared (never verified, never all equal).
        let range_failed = wb && matches!(expected, Err(gap) if gap.kind == GapKind::ExtentOutOfRange);
        if range_failed {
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
    record(0, pass.and_then(pass_colours), colours.map(Value::Formats).ok_or(Gap::Lower), false);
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
    record(23, run.raster.map(|v| Value::u32(((v.mode << 3) | v.mode) & 0x360)),
        actual(decoded.map(|d| Value::u32(d.raster & 0x360))), false);
    record(24, run.raster.map(|v| Value::u32(v.cull)),
        actual(decoded.map(|d| Value::u32(d.raster & 3))), false);
    record(25, run.raster.map(|v| Value::Pair([v.bias[0]; 2])),
        actual(decoded.map(|d| Value::Pair([d.biases[1], d.biases[3]]))), false);
    let scales = run.raster.map(RasterValue::scales);
    if let (Ok(raster), Ok(expected), Some(decoded)) = (run.raster, scales, decoded)
        && expected != [decoded.biases[0], decoded.biases[2]]
    {
        pool.note_bias_example(raster, expected, decoded.biases, walk.epoch, pages);
    }
    record(26, scales.map(Value::Pair),
        actual(decoded.map(|d| Value::Pair([d.biases[0], d.biases[2]]))), false);
    // Selector constants come from the title's +0x904d57 constructor call.
    record(27, walk.values.preset.map(|_| Value::Pair([0x0070_0780, 0])),
        actual(decoded.map(|d| Value::Pair([d.depth & 0x0070_0780, d.stencil & 0x00ff_ffff]))),
        walk.values.witness_label);
    record(28, walk.values.stencil.map(|v| v.map_or(Value::NotConsumed, |v|
        Value::Pair(v.map(u32::from)))), actual(decoded.map(|d| {
            if d.depth & 0x0070_0780 == 0x0070_0780 && d.stencil & 0x00ff_ffff == 0 {
                Value::NotConsumed
            } else { Value::Pair(d.stencil_reference.map(u32::from)) }
        })), walk.values.witness_label);
    record(29, walk.values.polygon.map(|v| Value::Scalar(u64::from(v != 0))),
        actual(decoded.map(|d| Value::Scalar(u64::from(d.raster & 0x360 == 0x120)))), false);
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
    let expected_viewport = if wb { pass.and_then(|pass| viewport_expectation(pass.extent)) } else { missing_viewport() };
    if wb {
        // x, y, width and height as f32 values, compared exactly: the sign is part of h, and an
        // origin of 0.25 is not 0.
        record(33, expected_viewport.map(viewport_value), actual(viewport_words.map(viewport_value)), false);
    } else {
        record(33, pass.map(|pass| Value::Pair(pass.extent)),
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
        if let Some(words) = viewport_words {
            pool.fields[37].note_first([words[3], words[1]]);
            pool.fields[38].note_first([words[4], words[5]]);
        }
        // Decision 21.1: the old core's register 0x28B7C against the AGC defaults table entry.
        record(39, Ok(Value::u32(BIAS_CLAMP_RESET)), actual(decoded.and_then(|d| d.bias_clamp).map(Value::u32)), false);
        // WD-7B section 5: bits 26 and 27 of PA_CL_CLIP_CNTL are 0b01 in the guest's closed window.
        let clip = decoded.map(|d| d.clip).or(lower.clip);
        record(40, Ok(Value::u32(0b01)), actual(clip.map(|clip| Value::u32((clip >> 26) & 3))), false);
        if let Some(clip) = clip { pool.view.note_host_mapping(clip); }
        pool.view.note_z(decoded.and_then(|d| d.z_words));
        if lower.first {
            // One load set per walk: the console words of the first member against the old core's six registers.
            let words = pass.ok().filter(|pass| extent_in_range(pass.extent)).zip(decoded.and_then(|d| d.console))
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

pub(in crate::gpu) fn compare_draw(draw: DrawEvidence) {
    let Some(lower) = LOWER.with(|lower| lower.get()) else { return; };
    let _cost = PacketTimer::start(Phase::PacketHandover, epoch());
    with_draw(lower.at, DrawLookup::Claim, |pool, walk, member, run, pages, _| {
        if compare_member(pool, walk, member, run, lower, draw, pages) {
            LOWER.with(|local| local.set(Some(Lower { compared: true, ..lower })));
        }
    });
}

fn compare_member(pool: &Pool, walk: &Walk, member: &Member, run: &Run, lower: Lower, draw: DrawEvidence, pages: Option<&FaultedPages>) -> bool {
    if draw.clear_substitution {
        pool.totals.reach.clear_substitution.fetch_add(1, Relaxed);
        return false;
    }
    if member.consumed.compare_exchange(0, MEMBER_CLAIMED, AcqRel, Acquire).is_err() {
        pool.totals.reach.double_claims.fetch_add(1, Relaxed);
        return false;
    }
    let words = lower.operands.and_then(|operands| operands.words);
    let cull_loss = uses_compacted_indices(walk.values.compacted_indices, draw.index, words);
    note_bindings(pool, lower.bind, run, cull_loss);
    pool.totals.handed_over.fetch_add(1, Relaxed);
    let verdict = {
        let _cost = PacketTimer::start(Phase::PacketCompare, walk.epoch);
        fields(pool, walk, member, run, lower, draw, pages)
    };
    member.consumed.store(verdict.member_flags() | verdict.all_equal_flag(), Release);
    note_member_readability(pool, walk.caller_rva, verdict.readable);
    true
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
            walks_cursor_moved: AtomicU64::new(0), span_draws: AtomicU64::new(0),
            span_draws_not_member: AtomicU64::new(0), members_outside_span: AtomicU64::new(0),
            members: AtomicU64::new(0),
            readable: AtomicU64::new(0), reasons: [const { AtomicU64::new(0) }; Gap::ALL.len()] }
    }

    fn reset(&self) {
        self.walks.store(0, Relaxed);
        self.walks_empty.store(0, Relaxed);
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
    fn note_bias_example(&self, raster: RasterValue, expected: [u32; 2], decoded: [u32; 4], epoch: u64, pages: Option<&FaultedPages>) {
        let index = self.examples_used.fetch_add(1, Relaxed);
        self.example_cap.see(index + 1);
        let Some(slot) = self.examples.get(index) else { self.example_cap.hit(); return; };
        let memory = Memory::current();
        let memory = if pages.is_some() { memory.with_armed(self, epoch, pages) } else { memory };
        let image = crate::jobidle::image_base();
        let template = |offset| memory.read::<12>(image, offset).map(|words| [dword(&words, 0), dword(&words, 8)]);
        slot.write(BiasExample {
            raw: raster.bias.map(|bits| bits ^ 0x8000_0000), expected, decoded,
            template_4f0: template(0x27834f0), template_4e0: template(0x27834e0),
        });
    }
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

fn render_fields(out: &mut String, label: &str, fields: &[FieldCounts; FIELD_NAMES.len()], comparison: &str, clean: bool, witness_b: bool) {
    let load = |a: &AtomicU64| a.load(Relaxed);
    let shown = if witness_b { FIELD_NAMES.len() } else { BUILD2_FIELDS };
    for (i, ((field, class), counts)) in FIELD_NAMES.iter().zip(fields).enumerate().take(shown) {
        let equal = load(&counts.equal);
        let different = load(&counts.different);
        let not_readable: u64 = counts.missing.iter().map(load).sum();
        let reason = Gap::ALL.into_iter().map(|reason| (load(&counts.missing[reason.index()]), reason))
            .filter(|(n, _)| *n != 0).max_by_key(|(n, _)| *n).map_or("none", |(_, reason)| reason.name());
        let label_note = if i == 30 { HEADER_NOTE }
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
fn render_coverage(out: &mut String, label: &str, fields: &[FieldCounts; FIELD_NAMES.len()]) {
    let load = |a: &AtomicU64| a.load(Relaxed);
    for (i, ((field, _), counts)) in FIELD_NAMES.iter().zip(fields).enumerate() {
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

pub(super) fn render_memory(out: &mut String, label: &str) {
    let Some(pool) = POOL.get() else { return; };
    let batches_live = pool.batches_live.load(Acquire);
    let batches_live_high = pool.batches_live_high.load(Relaxed);
    let _ = writeln!(out, "NPASS PACKET_MEM label={label} batches_live={batches_live} batches_live_high={batches_live_high}");
}

pub(super) fn render(out: &mut String, label: &str, view: Option<u32>, comparison: &str, clean: bool) {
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
    // The fields read and never compared; a build 2 window compares only the build 2 fields.
    let (compared_set, uncompared) = if witness_b { ("witness_b", "pass.clear.depth") }
        else { ("build2", "depth.format,pass.clear.depth") };
    let setup_dropped = load(&totals.setup_dropped);
    let walks_unmatched = unmatched_walks(walks_opened, walks_sealed, walks_empty);
    let members = load(&totals.members);
    let members_sampled = members;
    let members_readable = load(&totals.readable);
    let unmatched = load(&totals.unmatched);
    let freed_unconsumed = load(&totals.freed);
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
    let _ = writeln!(out, "NPASS PACKET label={label} view={view} walks_opened={walks_opened} walks_sealed={walks_sealed} walks_fully_readable={walks_fully_readable} walks_fully_verified={walks_fully_verified} handed_over_readable_share={handed_over_readable_share:.6} walks_empty={walks_empty} members={members} members_sampled={members_sampled} members_readable={members_readable} readable_share={share_total:.6} unmatched={walks_unmatched} freed_unconsumed={freed_unconsumed} settled_equal={settled_equal} settled_different={settled_different} pass_slot_missing={pass_slot_missing} setup_dropped={setup_dropped} caller_rva_top={caller_rva_top:#x} walks_all_compared_equal={walks_all_compared_equal} compared_set={compared_set} uncompared={uncompared}");
    for caller in &pool.callers {
        let rva = load(&caller.rva);
        if rva == 0 { continue; }
        let caller_rva = rva - 1;
        let walks = load(&caller.walks);
        let walks_empty = load(&caller.walks_empty);
        let walks_cursor_moved = load(&caller.walks_cursor_moved);
        let span_draws = load(&caller.span_draws);
        let span_draws_not_member = load(&caller.span_draws_not_member);
        let members_outside_span = load(&caller.members_outside_span);
        let members = load(&caller.members);
        let readable = load(&caller.readable);
        let readable_share = share(readable, members);
        let top_reason = Gap::ALL.into_iter().map(|reason| (load(&caller.reasons[reason.index()]), reason))
            .filter(|(n, _)| *n != 0).max_by_key(|(n, _)| *n).map_or("none", |(_, reason)| reason.name());
        let _ = writeln!(out, "NPASS PACKET_CALLER label={label} caller_rva={caller_rva:#x} walks={walks} walks_empty={walks_empty} walks_cursor_moved={walks_cursor_moved} span_draws={span_draws} members={members} span_draws_not_member={span_draws_not_member} members_outside_span={members_outside_span} readable={readable} readable_share={readable_share:.6} top_reason={top_reason}");
    }
    render_fields(out, label, &pool.fields, comparison, clean, witness_b);
    if witness_b { render_coverage(out, label, &pool.fields); pool.view.render(out, label); }
    render_loss(pool, label, out);
    let [preset_ok, preset_bad, colour_ok, colour_bad, _, _, consumed, not_consumed, stale] = pool.checks.each_ref().map(load);
    let [header_ok, pointer_mismatch, copy, layout, stage, partial, absent] = pool.header_checks.each_ref().map(load);
    let header_bad = pointer_mismatch + copy + layout + stage + partial;
    let _ = writeln!(out, "NPASS PACKET_CHECK label={label} check=preset_218 pass={preset_ok} fail={preset_bad}");
    let _ = writeln!(out, "NPASS PACKET_CHECK label={label} check=null_colour_owners pass={colour_ok} fail={colour_bad}");
    let _ = writeln!(out, "NPASS PACKET_CHECK label={label} check=header_read pass={header_ok} fail={header_bad} pointer_mismatch={pointer_mismatch} copy={copy} layout={layout} stage={stage} partial={partial} absent={absent}");
    let _ = writeln!(out, "NPASS PACKET_CHECK label={label} check=root_guard consumed={consumed} not_consumed={not_consumed} stale={stale}");
    let _ = writeln!(out, "NPASS PACKET_MATCH label={label} sealed={walks_sealed} matched={matched} unmatched={unmatched} hash_equal={hash_equal} hash_different={hash_different} handed_over={handed_over}");
    render_bindings(pool, label, out);
    if witness_b {
        let [waited, clean, unproven] = pool.sync_counts.each_ref().map(load);
        let _ = writeln!(out, "NPASS PACKET_SYNC label={label} waited={waited} clean={clean} unproven={unproven}");
    }
    totals.reach.render(label, out);
    totals.k2.render(out, label, pool.faulted_pages_cap.peak.load(Relaxed));
    render_bias_examples(pool, label, out);
    render_read_failures(pool, label, out);
    pool.caps(out, label);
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

pub(in crate::gpu) fn consume_bindings(
    vs: &crate::gpu::shaders::Prepared, ps: Option<&crate::gpu::shaders::Prepared>,
    waited_vs: Option<u64>, waited_ps: Option<u64>, forward_at_wait: u64,
    states: [Option<SyncState>; 2], worker: bool,
) {
    if !lower_active() { return; }
    let Some(mut lower) = LOWER.with(|value| value.get()) else { return; };
    // A worker's call exists only under witness_b: timed in the compare group, outside the B7 sum.
    let _cost = PacketTimer::start(if worker { Phase::PacketCompare } else { Phase::PacketHandover }, epoch());
    with_draw(lower.at, DrawLookup::Bindings, |pool, walk, _, run, pages, _| {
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
        let memory = Memory::current().for_site(pool, ReadSite::BindDestination);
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

fn note_bindings(pool: &Pool, bindings: [Bind; 2], run: &Run, cull_loss: bool) {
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
mod tests {
    use super::*;

    fn fixture_member(draw: u64, flags: u8) -> Member {
        Member { draw, offset: 0, modifier: 0, base: Ok(0), record: Ok([0; 5]),
            run: 0, settled: Ok(()), consumed: AtomicU8::new(flags) }
    }

    // Epoch used only by the fixture lookup. The real arm gate stays off.
    const FIXTURE_EPOCH: u64 = 97;
    const FIXTURE_ORDINAL: usize = 7;

    fn add_worker_walk(pool: &Pool, batch: &mut PendingBatch, who: u64, start: u64, count: usize) -> usize {
        pool.producer(who, true, |index, state| {
            let end = start + count as u64 * 20;
            let bounds = Bounds { begin: start, cursor: start, ceiling: end, end };
            let id = pool.reserve(index, state, Walk { epoch: FIXTURE_EPOCH, bounds, span_end: end,
                hash: start, caller_rva: SPOT, ..Default::default() }).unwrap();
            let slot = &pool.slots[id];
            unsafe { (&mut *slot.runs.get())[0].write(Run::default()); }
            for j in 0..count { assert!(pool.append(id, fixture_member(start + j as u64 * 20, 0))); }
            state.open = None;
            slot.state.store(CLAIMED, Release);
            let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
            batch.push(pool, id, walk, (FIXTURE_ORDINAL, start, end));
            id
        }).unwrap()
    }

    fn fixture_origin(batch: &Batch) -> Origin {
        Origin { batch: Arc::clone(batch.0.as_ref().unwrap()), ordinal: FIXTURE_ORDINAL, replay: false }
    }

    fn fixture_compare(at: u64, fail_hash: Option<u64>, worker: bool) -> bool {
        let hash_span = |_: &Pool, walk: &Walk, _: Option<&FaultedPages>| {
            Ok(if fail_hash == Some(walk.hash) { walk.hash ^ 1 } else { walk.hash })
        };
        if with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker }, hash_span,
            |_, _, member, _, _, _| member.consumed.load(Acquire) == 0) != Some(true)
        {
            return false;
        }
        with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Claim, hash_span, |pool, walk, member, run, _, _| {
            let lower = Lower { at, compared: false, operands: None, initiator: None, decoded: None, bind: [Bind::Absent; 2], configured_depth: None, viewport: None, scissor: None, clip: None, first: false };
            compare_member(pool, walk, member, run, lower, DrawEvidence::cached(None), None)
        }).unwrap_or(false)
    }

    #[test]
    fn k2_counts_guarded_results_and_memoizes_only_in_the_walk() {
        let totals = K2Totals::default();
        totals.reset(FIXTURE_EPOCH);
        let pages = FaultedPages::new();
        let cap = Cap::new();
        let access = K2Access { totals: &totals, cap: &cap, epoch: FIXTURE_EPOCH, pages: Some(&pages) };
        let host_copies = std::cell::Cell::new(0);
        let run = |access: &K2Access, start, len, protected, outcome| {
            let mut observation = WalkCopyObservation::default();
            let result = crate::mem::checked_armed_walk_copy(
                start, len, || true, |_, _| true, |_, _| protected, access, &mut observation,
                || { host_copies.set(host_copies.get() + 1); outcome },
            );
            (result, observation)
        };
        let armed = Some((0x1000, false));
        assert_eq!(run(&access, 0x1234, 4, armed, Ok(())).0, Ok(()));
        assert_eq!(totals.budget.load(Relaxed) as u32, 0);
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
        let mut out = String::new();
        totals.render(&mut out, "K2", cap.peak.load(Relaxed));
        assert_eq!(out, "NPASS PACKET_K2 label=K2 armed_attempts=4 read_ok=2 fault=2 budget_skipped=0 budget=2000 budget_hit=0 faulted_pages_high=1\n");
    }

    #[test]
    fn k2_caps_faults_at_the_stretch_budget_and_counts_skipped_ranges() {
        let totals = K2Totals::default();
        totals.reset(FIXTURE_EPOCH);
        let cap = Cap::new();
        let pages = FaultedPages::new();
        let access = K2Access { totals: &totals, cap: &cap, epoch: FIXTURE_EPOCH, pages: Some(&pages) };
        std::thread::scope(|scope| {
            for worker in 0..4 {
                scope.spawn(move || {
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
        assert!(matches!(access.choose(address, address + 1, true), WalkArmChoice::Refuse));
        assert!(matches!(access.choose(0x1000, 0x1001, true), WalkArmChoice::Refuse));
        let next_pages = FaultedPages::new();
        let next = K2Access { pages: Some(&next_pages), ..access };
        assert!(matches!(next.choose(address, address + 1, true), WalkArmChoice::Refuse));
        assert!(matches!(next.choose(address, address + 1, false), WalkArmChoice::Copy));
        let mut out = String::new();
        totals.render(&mut out, "K2", cap.peak.load(Relaxed));
        assert_eq!(out, "NPASS PACKET_K2 label=K2 armed_attempts=2003 read_ok=0 fault=2000 budget_skipped=3 budget=2000 budget_hit=1 faulted_pages_high=2000\n");
        out.clear();
        cap.render(&mut out, "K2", "faulted_pages", FAULTED_PAGES);
        assert_eq!(out, "NPASS PACKET_CAP label=K2 table=faulted_pages size=2000 hits=2 high_water=2000\n");

        totals.reset(FIXTURE_EPOCH + 1);
        let in_flight = K2Access { epoch: FIXTURE_EPOCH + 1, ..next };
        assert!(matches!(in_flight.choose(address, address + 1, true), WalkArmChoice::Copy));
        totals.reset(FIXTURE_EPOCH + 2);
        in_flight.completed(true, Err(address));
        out.clear();
        totals.render(&mut out, "K", 0);
        assert_eq!(out, "NPASS PACKET_K2 label=K armed_attempts=0 read_ok=0 fault=0 budget_skipped=0 budget=2000 budget_hit=0 faulted_pages_high=0\n");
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
        let member = unsafe { (&*pool.slots[id].members.get())[0].assume_init_ref() };
        assert_eq!(member.consumed.load(Acquire), MEMBER_CLAIMED);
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
            let members = unsafe { &(&*pool.slots[id].members.get())[..176] };
            assert!(members.iter().all(|member| {
                unsafe { member.assume_init_ref() }.consumed.load(Acquire) == MEMBER_CLAIMED
            }));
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

            let origin = CURRENT.with_borrow(|current| current.as_ref().unwrap().clone());
            std::thread::spawn(move || {
                let _worker = origin.worker();
                assert!(!fixture_compare(start, Some(start), true));
                assert!(!fixture_compare(start + 20, Some(start), true));
                assert!(!fixture_compare(start + 20, None, true));
                assert!(fixture_compare(adjacent, None, true));
            }).join().unwrap();

            let members = unsafe { &(&*pool.slots[id].members.get())[..2] };
            assert_eq!(unsafe { members[1].assume_init_ref() }.consumed.load(Acquire), 0);
            assert_eq!(pool.totals.hash_different.load(Relaxed), 1);
            drop(buffer);
        }
    }

    #[test]
    fn worker_hash_mismatch_overrides_a_concurrent_success() {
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
            let recheck = scope.spawn(|| verify_execution_hash(&pool, sealed, walk, false, || {
                entered.wait();
                published.wait();
                Ok(walk.hash ^ 1)
            }));
            entered.wait();
            assert!(verify_execution_hash(&pool, sealed, walk, false, || Ok(walk.hash)));
            published.wait();
            assert!(!recheck.join().unwrap());
        });
        assert!(!verify_execution_hash(&pool, sealed, walk, true, || panic!("invalid packet was rehashed")));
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
            let members = unsafe { &(&*pool.slots[id].members.get())[..12] };
            for member in members {
                let flags = unsafe { member.assume_init_ref() }.consumed.load(Acquire);
                assert_eq!(flags, if i == 0 { 0 } else { MEMBER_CLAIMED });
            }
        }
    }

    #[test]
    fn missing_old_comparison_preserves_readability_but_prevents_verification() {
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
    fn walk_requires_every_member_to_be_readable_and_verified() {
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
        let mut draws = SpanDraws::new(0, end, &[]);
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
    fn round_11_review_raster_witness_labels_survive_preset_hook() {
        let memory = Memory::fixture(&|_, _| None);
        for preset_hook in [false, true] {
            let pool = Pool::new();
            let open = read_open(&pool, &memory, 0, 0, 0, Err(Gap::PassSetup), preset_hook);
            let fields = [const { FieldCounts::new() }; FIELD_NAMES.len()];
            let value = Ok(Value::u32(0));
            assert_eq!(fields[27].compare(value, value, open.witness_label, false).readable, Ok(()));
            let mut text = String::new();
            render_fields(&mut text, "K", &fields, "", false, false);
            for i in [23, 24, 25, 26, 29] {
                let field = FIELD_NAMES[i].0;
                let row = text.lines().find(|line| line.contains(&format!("field={field} "))).unwrap();
                assert!(row.ends_with(PRESET_NOTE), "{row}");
            }
            let ds = text.lines().find(|line| line.contains("field=dynamic.state.depth_stencil ")).unwrap();
            assert!(ds.ends_with(if preset_hook { "none" } else { PRESET_NOTE }), "{ds}");
        }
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
            let (outcome, address, _) = read_header(&pool, &Memory::fixture(&copy), &walk, 0, 0, 1);
            (outcome, address)
        };
        assert_eq!(check(Some(0), Some(0)), (HeaderRead::Absent, 0));
        assert_eq!(check(Some(1), Some(2)), (HeaderRead::PointerMismatch, 0x2000));
        assert_eq!(check(Some(1), None), (HeaderRead::Copy, 0x2000));
        assert_eq!(check(Some(0x3000), Some(0x3000)), (HeaderRead::Copy, 0x3000));
    }

    #[test]
    fn round_11_review_old_depth_coverage_and_first_shader_gap() {
        use super::super::readers::PacketHeader;
        let pool = Pool::new();
        let rva = SPOT;
        let pass = PassSlot { bind_rva: rva, depth: 1, ..Default::default() };
        let walk = Walk { caller_rva: rva, values: OpenValues {
            pass: Ok(pass), preset: Ok(()), stencil: Ok(None), polygon: Ok(0), ..Default::default()
        }, ..Default::default() };
        let member = Member { draw: 1, offset: 0, modifier: 0, base: Ok(1), record: Ok([0; 5]),
            run: 0, settled: Ok(()), consumed: AtomicU8::new(0) };
        let vertex = PacketHeader {
            entry: 1, hash: 1, complete: true, instance: Some(0), wave: Some(64),
            inputs: None, colors: None, early: None,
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
        let lower = Lower { at: 1, compared: false, operands: None, initiator: None, decoded: Some(decoded), bind: [Bind::Absent; 2], configured_depth: None, viewport: None, scissor: None, clip: None, first: false };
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
        render_fields(&mut text, "K", &pool.fields, "", false, false);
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
            pass: Ok(pass), preset: Ok(()), stencil: Ok(None), polygon: Ok(0), ..Default::default()
        }, ..Default::default() };
        let member = Member { draw: 1, offset: 0, modifier: 0, base: Ok(1), record: Ok([0; 5]),
            run: 0, settled: Ok(()), consumed: AtomicU8::new(0) };
        let vertex = PacketHeader {
            entry: 1, hash: 1, complete: true, instance: Some(0), wave: Some(64),
            inputs: None, colors: None, early: None,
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
        Lower { at: 1, compared: false, operands: None, initiator: None, decoded: None,
            bind: [Bind::Absent; 2], configured_depth: None, viewport: None, scissor: None, clip: None, first: false }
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
        render_coverage(&mut text, "B", &pool.fields);
        for field in ["viewport.extent", "viewport.y_sign", "viewport.depth_range"] {
            let row = text.lines().find(|line| line.contains(&format!("field={field} "))).unwrap();
            assert!(row.ends_with("compared=1 not_compared=0 reason_top=none reason_top_n=0 label_note=viewport_from_pass_witness_expectation_only"), "{row}");
        }
        text.clear();
        render_fields(&mut text, "B", &pool.fields, "", false, true);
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
        render_coverage(&mut text, "B", &pool.fields);
        let row = text.lines().find(|line| line.contains("field=stage.vertex.wave ")).unwrap();
        assert_eq!(row, "NPASS PACKET_COVERAGE label=B field=stage.vertex.wave compared=0 not_compared=2 reason_top=inherited_path reason_top_n=2");
        let row = text.lines().find(|line| line.contains("field=pass.clear.depth ")).unwrap();
        assert!(row.contains("compared=0 not_compared=1 reason_top=untraced reason_top_n=1"), "{row}");
        assert_eq!(text.lines().count(), FIELD_NAMES.len());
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
        render_fields(&mut text, "B", &pool.fields, "", false, true);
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
        for field in BUILD2_FIELDS..FIELD_NAMES.len() {
            let counts = &pool.fields[field];
            assert_eq!(counts.equal.load(Relaxed) + counts.different.load(Relaxed), 0, "{field}");
            assert_eq!(counts.missing.iter().map(|count| count.load(Relaxed)).sum::<u64>(), 0, "{field}");
            assert_eq!(counts.first_state.load(Relaxed), 0, "{field}");
        }
        for counts in &pool.fields {
            assert_eq!(counts.not_compared.iter().map(|count| count.load(Relaxed)).sum::<u64>(), 0);
        }
        let mut text = String::new();
        render_fields(&mut text, "K", &pool.fields, "", false, false);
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
    fn l2w2_depth_clip_row_compares_the_closed_window_word() {
        let (walk, member, run) = l2w_fixture();
        let draw = l2w_rendering(None);
        let compare = |lower: Lower| {
            let pool = Pool::new();
            fields_with(&pool, &walk, &member, &run, lower, draw, None, true);
            pool
        };
        let decoded = |clip| Lower { decoded: Some(DecodedDraw { clip, ..l2w_decoded() }), ..l2w_lower() };
        assert_eq!(count(&compare(decoded(0x0400_0000)), 40), [1, 0, 0]);
        assert_eq!(count(&compare(decoded(0)), 40), [0, 1, 0]);
        assert_eq!(count(&compare(decoded(0x0c00_0000)), 40), [0, 1, 0]);
        // An inherited member compares the word its setter stored.
        let inherited = Lower { configured_depth: Some(None), clip: Some(0x0400_0000), ..l2w_lower() };
        assert_eq!(count(&compare(inherited), 40), [1, 0, 0]);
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
        render_fields(&mut text, "B", &pool.fields, "", false, true);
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
        render_fields(&mut text, "B", &different.fields, "", false, true);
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
            let first = |at| with_current_draw(at, FIXTURE_EPOCH, DrawLookup::Begin { worker: true }, hash_span,
                |_, _, _, _, _, first| first);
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
            run: 0, settled: Ok(()), consumed: AtomicU8::new(0) };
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
                        run: 0, settled, consumed: AtomicU8::new(0) }));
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
                    record: Ok([0; 5]), run: 0, settled: Err(Gap::Unmatched), consumed: AtomicU8::new(0) }));
                producer.open = None;
                pool.close(id);
                let slot = &pool.slots[id];
                assert!(slot.claim_closed());
                pool.mark_unready(id);
                let walk = unsafe { (*slot.walk.get()).assume_init_ref() };
                let buffers = [(0x1000, 1024), (0x1000, 1024)];
                let matched = try_match(&pool, id, walk, &mut batch, &buffers, oversize, &memory);
                if matched {
                    assert_eq!(unsafe { (*slot.sealed.get()).assume_init_ref().span.accepted_ordinal }, 0);
                    assert_eq!(unsafe { (&*slot.members.get())[0].assume_init_ref().settled }, Ok(()));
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
            try_match(&pool, id, walk, &mut batch, &[(0x1000, 1024)], false, &memory)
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
                    run: 0, settled: Ok(()), consumed: AtomicU8::new(0) }));
                producer.open = None;
                pool.close(id);
            }).unwrap();
        }
        pool.producer(who, false, |index, producer| {
            assert_eq!(pool.reserve(index, producer, Walk::default()), None);
            let first = index * PENDING;
            assert_eq!(pool.slots[first].state.load(Acquire), CLOSED);
            assert_eq!(unsafe { (&*pool.slots[first].members.get())[0].assume_init_ref().draw }, 1);
            pool.release(first);
            assert!(pool.reserve(index, producer, Walk::default()).is_some());
        }).unwrap();
        let mut text = String::new();
        pool.caps(&mut text, "K");
        assert!(text.contains("table=pending_per_producer size=256 hits=1 high_water=256"));
        assert!(text.contains("table=producers size=64 hits=0 high_water=1"));
    }
}
