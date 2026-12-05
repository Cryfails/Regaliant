use std::cell::Cell;
use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*};

use super::{DIVERSION_EPOCH, frequency_hz, now};
use crate::gpu::flightrec::MeasurementSlot;
use crate::gpu::native_pass::readers::{self, Loss, MAX_SITES};

// The trampoline uses these word offsets directly.
// Completed hits, TSC ticks, maximum TSC ticks, started hits.
static DIVERSION: [[AtomicU64; 4]; MAX_SITES] = [const { [const { AtomicU64::new(0) }; 4] }; MAX_SITES];
// Completed handlers, QPC ticks, reads, checked bytes, counter QPC ticks, staging bytes,
// order captures, declines and losses.
static HANDLER: [[AtomicU64; 9]; MAX_SITES] = [const { [const { AtomicU64::new(0) }; 9] }; MAX_SITES];
const SITE_WORDS: usize = 12;
const PHASE_WORDS: usize = 8;
const PHASE_BASE: usize = MAX_SITES * SITE_WORDS;
const LOSS_BASE: usize = PHASE_BASE + Phase::ALL.len() * PHASE_WORDS;
const THREADS: usize = 128;
// Include the walk, handover and final chain return net TSC sums.
const THREAD_WORDS: usize = 7;
const THREAD_BASE: usize = LOSS_BASE + Loss::ALL.len();
const THREAD_LOSS: usize = THREAD_BASE + THREADS * THREAD_WORDS;
const SEAL_DROPS: usize = THREAD_LOSS + 1;
const WALK_BASE: usize = SEAL_DROPS + 1;
const MOVED_COMPARE: usize = WALK_BASE + 3;
const B7_EXTRA_PAIRS: usize = MOVED_COMPARE + 1;
const WARM_SLOTS: usize = B7_EXTRA_PAIRS + 1;
const E1_PROBE: usize = WARM_SLOTS + 2;
const WORDS: usize = E1_PROBE + 4;
static THREAD_TOTALS: [[AtomicU64; THREAD_WORDS]; THREADS] =
    [const { [const { AtomicU64::new(0) }; THREAD_WORDS] }; THREADS];
static THREAD_EPOCHS: [AtomicU64; THREADS] = [const { AtomicU64::new(0) }; THREADS];
static THREAD_HIGH_WATER: AtomicU64 = AtomicU64::new(0);
static THREAD_DROPS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THREAD_SLOT: Cell<(u64, Option<usize>)> = const { Cell::new((0, None)) };
}

fn thread(epoch: u64) -> Option<&'static [AtomicU64; THREAD_WORDS]> {
    THREAD_SLOT.with(|cell| {
        let (previous, cached) = cell.get();
        let index = if previous == epoch {
            cached
        } else {
            let index = THREAD_EPOCHS.iter().position(|owner| {
                let old = owner.load(Relaxed);
                old < epoch && owner.compare_exchange(old, epoch, Relaxed, Relaxed).is_ok()
            });
            if let Some(index) = index {
                THREAD_HIGH_WATER.fetch_max(index as u64 + 1, Relaxed);
            }
            cell.set((epoch, index));
            index
        };
        index.map(|index| &THREAD_TOTALS[index])
    }).or_else(|| {
        THREAD_DROPS.fetch_add(1, Relaxed);
        None
    })
}

// Return the executing thread's TSC cell to the trampoline. It adds the
// vector-save-through-restore delta after both timing reads.
pub(in crate::gpu::native_pass) fn thread_diversion(epoch: u64, counter_ticks: u64) -> *const u64 {
    thread(epoch).map_or(std::ptr::null(), |totals| {
        if counter_ticks != 0 {
            totals[2].fetch_add(counter_ticks, Relaxed);
        }
        totals[0].as_ptr() as *const u64
    })
}
static CUTS: OnceLock<Box<[MeasurementSlot<WORDS>]>> = OnceLock::new();
static CUT_EPOCH: AtomicU64 = AtomicU64::new(0);
static LOSSES: [AtomicU64; Loss::ALL.len()] = [const { AtomicU64::new(0) }; Loss::ALL.len()];
static LOSS_SITES: [AtomicU64; Loss::ALL.len()] = [const { AtomicU64::new(0) }; Loss::ALL.len()];

#[derive(Clone, Copy)]
#[repr(usize)]
pub(in crate::gpu::native_pass) enum Phase {
    EntrySnapshot,
    MemberVersion,
    Projection,
    Submission,
    ShaderInsert,
    ShaderBindMiss,
    Retire,
    Release,
    CullSeal,
    OrderInit,
    OrderWalk,
    OrderDraw,
    SealOrder,
    OrderWait,
    OrderImport,
    PacketOpen,
    PacketMember,
    PacketRun,
    PacketExit,
    PacketSeal,
    PacketHandover,
    PacketCompare,
    PacketSetup,
    PacketBegin,
    PacketBindings,
    PacketClaim,
    PacketRelease,
}

impl Phase {
    const ALL: [Self; 27] = [
        Self::EntrySnapshot, Self::MemberVersion, Self::Projection, Self::Submission,
        Self::ShaderInsert, Self::ShaderBindMiss, Self::Retire, Self::Release, Self::CullSeal,
        Self::OrderInit, Self::OrderWalk, Self::OrderDraw, Self::SealOrder, Self::OrderWait, Self::OrderImport,
        Self::PacketOpen, Self::PacketMember, Self::PacketRun, Self::PacketExit, Self::PacketSeal,
        Self::PacketHandover, Self::PacketCompare, Self::PacketSetup,
        Self::PacketBegin, Self::PacketBindings, Self::PacketClaim, Self::PacketRelease,
    ];
    fn is_order(self) -> bool { (Self::OrderInit as usize..Self::PacketOpen as usize).contains(&(self as usize)) }
    fn is_packet(self) -> bool { self as usize >= Self::PacketOpen as usize }

    fn enabled(self, site_timers: bool) -> bool {
        match self {
            Self::PacketHandover => !site_timers,
            Self::PacketSetup | Self::PacketBegin | Self::PacketBindings | Self::PacketClaim => site_timers,
            _ => true,
        }
    }

    fn read_site(self) -> usize {
        super::super::packet::EXPLICIT_READ_SITES + match self {
            Self::PacketSetup | Self::PacketOpen => 0,
            Self::PacketMember => 1,
            Self::PacketRun => 2,
            Self::PacketExit => 3,
            Self::PacketSeal => 4,
            Self::PacketHandover | Self::PacketBegin | Self::PacketBindings | Self::PacketClaim => 5,
            _ => 6,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::EntrySnapshot => "reader_entry_snapshot",
            Self::MemberVersion => "reader_member_version",
            Self::Projection => "reader_projection",
            Self::Submission => "reader_submission",
            Self::ShaderInsert => "reader_shader_insert",
            Self::ShaderBindMiss => "reader_shader_bind_miss",
            Self::OrderInit => "reader_1d0a4fb",
            Self::OrderWalk => "reader_order_walk",
            Self::OrderDraw => "reader_order_draw",
            Self::SealOrder => "reader_seal_order",
            Self::OrderWait => "reader_order_wait",
            Self::OrderImport => "reader_order_import",
            Self::Retire => "reader_retire",
            Self::Release => "reader_release",
            Self::CullSeal => "reader_cull_seal",
            Self::PacketOpen => "packet_open",
            Self::PacketMember => "packet_member",
            Self::PacketRun => "packet_run",
            Self::PacketExit => "packet_exit",
            Self::PacketSeal => "packet_seal",
            Self::PacketHandover => "packet_handover",
            Self::PacketCompare => "packet_compare",
            Self::PacketSetup => "packet_setup",
            Self::PacketBegin => "packet_begin",
            Self::PacketBindings => "packet_bindings",
            Self::PacketClaim => "packet_claim",
            Self::PacketRelease => "packet_release",
        }
    }
}

// Started, completed, summed QPC ticks, maximum QPC ticks.
#[repr(align(64))]
struct PhaseRow([AtomicU64; PHASE_WORDS]);

static PHASES: [PhaseRow; Phase::ALL.len()] = [
    const { PhaseRow([const { AtomicU64::new(0) }; PHASE_WORDS]) }; Phase::ALL.len()
];
static MOVED_COMPARE_TICKS: AtomicU64 = AtomicU64::new(0);

pub(in crate::gpu::native_pass) fn diversion_addresses(site: usize) -> (u64, u64) {
    (DIVERSION_EPOCH.as_ptr() as u64, DIVERSION[site][0].as_ptr() as u64)
}

pub(in crate::gpu::native_pass) fn prepare(epoch: u64, slots: usize, legacy: bool, packet_pair: Option<f64>) {
    CUTS.get_or_init(|| (0..slots).map(|_| MeasurementSlot::new()).collect());
    if legacy { readers::prepare_book(epoch); }
    if let Some(pair) = packet_pair {
        let ratio = frequency_hz() as f64 / crate::hle::kernel::time::tsc_hz().max(1) as f64;
        PACKET_CLOCK.store(ratio.to_bits(), Relaxed);
        PACKET_PAIR.store(pair as u64, Relaxed);
    }
    for cell in DIVERSION.iter().flatten().chain(HANDLER.iter().flatten()).chain(PHASES.iter().flat_map(|row| &row.0)) {
        cell.store(0, Relaxed);
    }
    for (loss, site) in LOSSES.iter().zip(&LOSS_SITES) {
        loss.store(epoch << 32, Relaxed);
        site.store(0, Relaxed);
    }
    MOVED_COMPARE_TICKS.store(0, Relaxed);
    EXTRA_TIMER_PAIRS.store(0, Relaxed);
    CUT_EPOCH.store(epoch, Release);
}

pub(in crate::gpu::native_pass) fn stop() {
    CUT_EPOCH.store(0, Release);
}

pub(in crate::gpu::native_pass) fn capture_cut(epoch: u64, sequence: u64, walks: impl FnOnce() -> [u64; 3],
    warm: impl FnOnce() -> [u64; 2], e1: impl FnOnce() -> [u64; 4],
) {
    if CUT_EPOCH.load(Relaxed) != epoch {
        return;
    }
    let Some(cuts) = CUTS.get() else { return };
    let mut fields = [0; WORDS];
    if let Some(registry) = readers::registry() {
        for (site, _, _, _) in registry.sites() {
            let start = site * SITE_WORDS;
            let diversion = &DIVERSION[site];
            let handler = &HANDLER[site];
            fields[start..start + SITE_WORDS].copy_from_slice(&[
                diversion[3].load(Relaxed), diversion[0].load(Relaxed), diversion[1].load(Relaxed),
                handler[0].load(Relaxed), handler[1].load(Relaxed), handler[2].load(Relaxed),
                handler[3].load(Relaxed), handler[4].load(Relaxed), handler[5].load(Relaxed),
                handler[6].load(Relaxed), handler[7].load(Relaxed), handler[8].load(Relaxed),
            ]);
        }
    }
    for (i, phase) in PHASES.iter().enumerate() {
        let start = PHASE_BASE + i * PHASE_WORDS;
        for (target, value) in fields[start..start + PHASE_WORDS].iter_mut().zip(&phase.0) {
            *target = value.load(Relaxed);
        }
    }
    for (target, value) in fields[LOSS_BASE..THREAD_BASE].iter_mut().zip(&LOSSES) {
        let word = value.load(Relaxed);
        *target = if word >> 32 == epoch { u64::from(word as u32) } else { 0 };
    }
    for (i, totals) in THREAD_TOTALS.iter().take(THREAD_HIGH_WATER.load(Relaxed) as usize).enumerate() {
        let start = THREAD_BASE + i * THREAD_WORDS;
        for (target, value) in fields[start..start + THREAD_WORDS].iter_mut().zip(totals) {
            *target = value.load(Relaxed);
        }
    }
    fields[THREAD_LOSS] = THREAD_DROPS.load(Relaxed);
    fields[SEAL_DROPS] = super::super::order::seal_dropped(epoch);
    fields[WALK_BASE..MOVED_COMPARE].copy_from_slice(&walks());
    fields[MOVED_COMPARE] = MOVED_COMPARE_TICKS.load(Relaxed);
    fields[B7_EXTRA_PAIRS] = EXTRA_TIMER_PAIRS.load(Relaxed);
    fields[WARM_SLOTS..E1_PROBE].copy_from_slice(&warm());
    fields[E1_PROBE..].copy_from_slice(&e1());
    cuts[sequence as usize % cuts.len()].write(sequence, fields);
}

fn cut(sequence: u64) -> Option<[u64; WORDS]> {
    let cuts = CUTS.get()?;
    cuts[sequence as usize % cuts.len()].read(sequence)
}

pub(in crate::gpu::native_pass) fn walk_cuts(first: u64, last: u64) -> Option<([u64; 3], [u64; 3])> {
    let (first, last) = cut(first).zip(cut(last))?;
    Some((first[WALK_BASE..MOVED_COMPARE].try_into().ok()?, last[WALK_BASE..MOVED_COMPARE].try_into().ok()?))
}

pub(in crate::gpu::native_pass) fn seal_cost(first: u64, last: u64) -> Option<super::super::readers::proof::SealCost> {
    let cuts = CUTS.get()?;
    let a = cuts[first as usize % cuts.len()].read(first)?;
    let b = cuts[last as usize % cuts.len()].read(last)?;
    let start = PHASE_BASE + Phase::SealOrder as usize * PHASE_WORDS;
    if a[start] != a[start + 1] || b[start] != b[start + 1] { return None; }
    let comparisons = b[start + 1].checked_sub(a[start + 1])?;
    (comparisons != 0).then_some(super::super::readers::proof::SealCost {
        ticks: b[start + 2].checked_sub(a[start + 2])?,
        comparisons,
        dropped_receipts: b[SEAL_DROPS].checked_sub(a[SEAL_DROPS])?,
    })
}

pub(in crate::gpu::native_pass) fn note_loss(epoch: u64, why: Loss, site: u64) {
    let i = why as usize;
    if let Ok(prior) = LOSSES[i].fetch_update(Relaxed, Relaxed, |word| {
        (word >> 32 == epoch && word as u32 != u32::MAX).then(|| word + 1)
    }) && prior as u32 == 0 {
        LOSS_SITES[i].store(site, Relaxed);
    }
}

fn active_epoch() -> Option<u64> {
    let epoch = DIVERSION_EPOCH.load(Relaxed);
    (epoch != 0 && epoch == CUT_EPOCH.load(Relaxed)).then_some(epoch)
}

pub(in crate::gpu::native_pass) struct PhaseTimer {
    epoch: u64,
    phase: Phase,
    start: u64,
}

impl PhaseTimer {
    pub(in crate::gpu::native_pass) fn start(phase: Phase, epoch: u64) -> Option<Self> {
        if active_epoch() != Some(epoch) {
            return None;
        }
        PHASES[phase as usize].0[0].fetch_add(1, Relaxed);
        Some(Self { epoch, phase, start: now() })
    }
}

impl Drop for PhaseTimer {
    fn drop(&mut self) {
        let ticks = now().saturating_sub(self.start);
        if DIVERSION_EPOCH.load(Relaxed) != self.epoch {
            return;
        }
        let totals = &PHASES[self.phase as usize].0;
        if !matches!(self.phase, Phase::ShaderInsert | Phase::ShaderBindMiss) && let Some(thread) = thread(self.epoch) {
            thread[1].fetch_add(ticks, Relaxed);
        }
        totals[2].fetch_add(ticks, Relaxed);
        totals[3].fetch_max(ticks, Relaxed);
        totals[1].fetch_add(1, Relaxed);
    }
}

#[derive(Clone, Copy, Default)]
struct Reads {
    reads: u64,
    bytes: u64,
    staging: u64,
}

thread_local! {
    static READS: Cell<Option<Reads>> = const { Cell::new(None) };
}

pub(in crate::gpu::native_pass) fn note_read(bytes: usize, staging: bool) {
    READS.with(|slot| {
        if let Some(mut count) = slot.get() {
            count.reads += 1;
            if staging {
                count.staging += bytes as u64;
            } else {
                count.bytes += bytes as u64;
            }
            slot.set(Some(count));
        }
    });
}

pub(in crate::gpu::native_pass) fn note_order_site(site: usize, result: Result<bool, Loss>) {
    let counter = match result {
        Ok(true) => 6,
        Ok(false) => 7,
        Err(_) => 8,
    };
    HANDLER[site][counter].fetch_add(1, Relaxed);
}

pub(in crate::gpu::native_pass) fn timed_site(epoch: u64) -> bool {
    active_epoch() == Some(epoch)
}

pub(in crate::gpu::native_pass) struct HandlerTimer {
    epoch: u64,
    site: usize,
    counter_ticks: u64,
    start: u64,
    previous: Option<Reads>,
}

impl HandlerTimer {
    pub(in crate::gpu::native_pass) fn start(epoch: u64, site: usize, counter_ticks: u64) -> Self {
        let previous = READS.with(|slot| slot.replace(Some(Reads::default())));
        Self { epoch, site, counter_ticks, start: now(), previous }
    }
}

impl Drop for HandlerTimer {
    fn drop(&mut self) {
        let ticks = now().saturating_sub(self.start);
        let count = READS.with(|slot| slot.replace(self.previous)).unwrap_or_default();
        if DIVERSION_EPOCH.load(Relaxed) != self.epoch {
            return;
        }
        let totals = &HANDLER[self.site];
        for (cell, value) in totals[1..].iter().zip([ticks, count.reads, count.bytes, self.counter_ticks, count.staging]) {
            cell.fetch_add(value, Relaxed);
        }
        totals[0].fetch_add(1, Relaxed);
    }
}

static PACKET_CLOCK: AtomicU64 = AtomicU64::new(0);
static PACKET_PAIR: AtomicU64 = AtomicU64::new(0);
static EXTRA_TIMER_PAIRS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Default)]
struct PacketReads {
    reads: u64,
    bytes: u64,
    children: u64,
    armed: u64,
    extra_pairs: u64,
    site_timers: bool,
    site_base: usize,
}

thread_local! {
    static PACKET_READS: Cell<Option<PacketReads>> = const { Cell::new(None) };
}

fn packet_counters(note: impl FnOnce(&mut PacketReads)) {
    PACKET_READS.with(|current| {
        if let Some(mut count) = current.get() {
            note(&mut count);
            current.set(Some(count));
        }
    });
}

pub(in crate::gpu::native_pass) fn packet_read_counts() -> (u64, u64) {
    PACKET_READS.with(|current| current.get().map_or((0, 0), |count| (count.reads, count.armed)))
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct SiteClock(u64);

impl SiteClock {
    pub(in crate::gpu::native_pass) fn start(enabled: bool) -> Option<Self> {
        enabled.then(|| Self(packet_tick()))
    }

    pub(in crate::gpu::native_pass) fn finish(self) -> u64 {
        let ticks = packet_tick().saturating_sub(self.0);
        packet_counters(|count| count.extra_pairs += 1);
        ticks
    }

    pub(in crate::gpu::native_pass) fn finish_excluded(self) -> u64 {
        let ticks = packet_tick().saturating_sub(self.0);
        // The separate interval includes its pair. Subtract it once from the
        // enclosing packet phase, without charging an extra pair there.
        packet_counters(|count| count.children += ticks);
        ticks
    }
}

// DIAG-NP11B section 4 C3 specifies 11 sites plus the seven base phases.
pub(in crate::gpu::native_pass) const PACKET_SITE_COUNT: usize = super::super::packet::EXPLICIT_READ_SITES + 7;

#[derive(Clone, Copy, Default)]
pub(in crate::gpu::native_pass) struct ReadSiteCounts {
    pub(in crate::gpu::native_pass) reads: u64,
    pub(in crate::gpu::native_pass) armed: u64,
    pub(in crate::gpu::native_pass) bytes: u64,
    pub(in crate::gpu::native_pass) sampled: u64,
    pub(in crate::gpu::native_pass) ticks: u64,
}

struct ReadSites {
    used: u32,
    rows: [ReadSiteCounts; PACKET_SITE_COUNT],
    samples: u64,
    k2_samples: u64,
    k2: [u64; 5],
}

thread_local! {
    static PACKET_SITES: std::cell::RefCell<ReadSites> = const {
        const EMPTY: ReadSiteCounts = ReadSiteCounts { reads: 0, armed: 0, bytes: 0, sampled: 0, ticks: 0 };
        std::cell::RefCell::new(ReadSites { used: 0, rows: [EMPTY; PACKET_SITE_COUNT], samples: 0, k2_samples: 0, k2: [0; 5] })
    };
}

pub(in crate::gpu::native_pass) struct PacketRead {
    site: usize,
    timer: Option<SiteClock>,
}

impl PacketRead {
    pub(in crate::gpu::native_pass) fn start(site: Option<usize>, bytes: usize) -> Option<Self> {
        let count = PACKET_READS.with(|current| {
            let mut count = current.get()?;
            count.reads += 1;
            count.bytes += bytes as u64;
            current.set(Some(count));
            count.site_timers.then_some(count)
        })?;
        Some(Self::start_site(site.unwrap_or(count.site_base), bytes, true))
    }

    #[cfg(test)]
    pub(in crate::gpu::native_pass) fn start_build3(site: Option<usize>, bytes: usize) -> Option<Self> {
        let count = PACKET_READS.with(Cell::get)?;
        let site = site.unwrap_or(count.site_base);
        packet_counters(|count| {
            count.reads += 1;
            count.bytes += bytes as u64;
        });
        Some(Self::start_site(site, bytes, count.site_timers))
    }

    fn start_site(site: usize, bytes: usize, timed: bool) -> Self {
        let sample = PACKET_SITES.with_borrow_mut(|sites| {
            sites.used |= 1 << site;
            let row = &mut sites.rows[site];
            row.reads += 1;
            row.bytes += bytes as u64;
            if !timed { return false; }
            sites.samples += 1;
            sites.samples % 64 == 0
        });
        Self { site, timer: SiteClock::start(sample) }
    }

    pub(in crate::gpu::native_pass) fn finish(sample: Option<Self>, armed: bool) {
        let ticks = sample.as_ref().and_then(|read| read.timer.map(SiteClock::finish));
        if armed { packet_counters(|count| count.armed += 1); }
        if let Some(read) = sample && (armed || ticks.is_some()) {
            PACKET_SITES.with_borrow_mut(|sites| {
                let row = &mut sites.rows[read.site];
                row.armed += u64::from(armed);
                if let Some(ticks) = ticks { row.sampled += 1; row.ticks += ticks; }
            });
        }
    }
}

pub(in crate::gpu::native_pass) fn packet_sites_enabled() -> bool {
    PACKET_READS.with(Cell::get).is_some_and(|count| count.site_timers)
}

pub(in crate::gpu::native_pass) fn sample_k2_clock() -> Option<fn() -> u64> {
    if !packet_sites_enabled() { return None; }
    // Keep the next sample pending until the protection scan actually
    // finds an unheld armed range. Untaken scans never enter the sample row.
    PACKET_SITES.with_borrow(|sites|
        (sites.k2_samples % 256 == 255).then_some(packet_tick as fn() -> u64))
}

pub(in crate::gpu::native_pass) fn packet_k2_armed() {
    if PACKET_READS.with(Cell::get).is_some_and(|count| count.site_timers) {
        PACKET_SITES.with_borrow_mut(|sites| sites.k2_samples += 1);
    }
}

pub(in crate::gpu::native_pass) fn packet_optional_pairs(pairs: u64) {
    if pairs != 0 { packet_counters(|count| count.extra_pairs += pairs); }
}

pub(in crate::gpu::native_pass) fn packet_k2_profile(values: [u64; 5]) {
    if !packet_sites_enabled() { return; }
    PACKET_SITES.with_borrow_mut(|sites| {
        for (counter, value) in sites.k2.iter_mut().zip(values) { *counter += value; }
    });
}

pub(in crate::gpu::native_pass) fn packet_site_armed(site: usize) -> u64 {
    if packet_sites_enabled() { PACKET_SITES.with_borrow(|sites| sites.rows[site].armed) } else { 0 }
}

#[cfg(test)]
pub(in crate::gpu::native_pass) fn np12_read_scope<T>(site_timers: bool, run: impl FnOnce() -> T) -> (T, [u64; 4]) {
    let prior = PACKET_READS.with(|slot| slot.replace(Some(PacketReads { site_timers, ..Default::default() })));
    let result = run();
    let phase = PACKET_READS.with(|slot| slot.replace(prior)).unwrap();
    let site = PACKET_SITES.with_borrow(|sites| sites.rows.iter().map(|row| row.reads).sum());
    flush_sites(0);
    (result, [phase.reads, phase.bytes, phase.armed, site])
}

#[cfg(test)]
pub(in crate::gpu::native_pass) fn np12_phase_fixture<T>(run: impl FnOnce() -> T) -> (T, [u64; 6]) {
    let prior = FIXTURE_TICK.with(|clock| clock.replace(Some(100)));
    let ((result, raw), [reads, bytes, armed, sites]) = np12_read_scope(false, || {
        let start = packet_tick();
        let result = run();
        (result, packet_tick() - start)
    });
    FIXTURE_TICK.with(|clock| clock.set(prior));
    (result, [1, raw, reads, bytes, armed, sites])
}

#[cfg(test)]
pub(in crate::gpu::native_pass) fn fixture_clock_active() -> bool {
    FIXTURE_TICK.with(|clock| clock.get().is_some())
}

#[cfg(test)]
pub(in crate::gpu::native_pass) fn fixture_phase_rows(out: &mut String, label: &str) {
    for phase in Phase::ALL {
        let group = phase.name();
        let [starts, hits, ticks, max_ticks, raw, reads, bytes, armed] =
            PHASES[phase as usize].0.each_ref().map(|n| n.load(Relaxed));
        writeln!(out, "NPASS FIXTURE_PHASE label={label} group={group} starts={starts} hits={hits} ticks={ticks} max_ticks={max_ticks} raw={raw} reads={reads} bytes={bytes} armed={armed}").unwrap();
    }
    writeln!(out, "NPASS FIXTURE_PAIRS label={label} extra={}", EXTRA_TIMER_PAIRS.load(Relaxed)).unwrap();
}

#[cfg(test)]
pub(in crate::gpu::native_pass) fn packet_open_fixture(epoch: u64, run: impl FnOnce(fn() -> u64)) -> [u64; 5] {
    // The calling fixture runs in its own process.
    prepare(epoch, 1, false, None);
    DIVERSION_EPOCH.store(epoch, Relaxed);
    FIXTURE_TICK.with(|clock| clock.set(Some(100)));
    run(packet_tick);
    let row = &PHASES[Phase::PacketOpen as usize].0;
    let result = [1, 4, 5, 6].map(|word| row[word].load(Relaxed));
    let extra = EXTRA_TIMER_PAIRS.load(Relaxed);
    FIXTURE_TICK.with(|clock| clock.set(None));
    DIVERSION_EPOCH.store(0, Relaxed);
    stop();
    [result[0], result[1], result[2], result[3], extra]
}

#[cfg(test)]
pub(in crate::gpu::native_pass) fn np12_fixture_copy(len: usize) {
    let sample = PacketRead::start(None, len);
    PacketRead::finish(sample, false);
}

pub(in crate::gpu::native_pass) struct PacketReadScope {
    epoch: u64,
    prior: Option<PacketReads>,
}

impl PacketReadScope {
    pub(in crate::gpu::native_pass) fn count(phase: Phase, epoch: u64) -> Option<Self> {
        if active_epoch() != Some(epoch) { return None; }
        let reads = PacketReads { site_base: phase.read_site(), ..Default::default() };
        let prior = PACKET_READS.with(|slot| slot.replace(Some(reads)));
        Some(Self { epoch, prior })
    }
}

impl Drop for PacketReadScope {
    fn drop(&mut self) {
        PACKET_READS.with(|slot| slot.set(self.prior));
        if self.prior.is_none() { flush_sites(self.epoch); }
    }
}

fn flush_sites(epoch: u64) {
    let pool_active = active_epoch() == Some(epoch);
    PACKET_SITES.with_borrow_mut(|sites| {
        let k2 = std::mem::take(&mut sites.k2);
        if pool_active && k2 != [0; 5] { super::super::packet::note_k2_profile(k2); }
        let mut used = std::mem::take(&mut sites.used);
        while used != 0 {
            let site = used.trailing_zeros() as usize;
            used &= used - 1;
            let counts = std::mem::take(&mut sites.rows[site]);
            if pool_active { super::super::packet::note_read_site(site, counts); }
        }
    });
}

#[cfg(test)]
thread_local! {
    static FIXTURE_TICK: Cell<Option<u64>> = const { Cell::new(None) };
}

fn packet_tick() -> u64 {
    #[cfg(test)]
    if let Some(tick) = FIXTURE_TICK.with(|clock| {
        let tick = clock.get()?;
        clock.set(Some(tick + 1));
        Some(tick)
    }) {
        return tick;
    }
    use std::arch::x86_64::{_mm_lfence, _rdtsc};
    unsafe {
        _mm_lfence();
        let ticks = _rdtsc();
        _mm_lfence();
        ticks
    }
}

pub(in crate::gpu::native_pass) struct PacketTimer {
    phase: Phase,
    epoch: u64,
    start: u64,
    prior: Option<PacketReads>,
}

impl PacketTimer {
    pub(in crate::gpu::native_pass) fn start(phase: Phase, epoch: u64) -> Option<Self> {
        if active_epoch() != Some(epoch) { return None; }
        let site_timers = super::super::packet::site_timers(epoch);
        let phase = if site_timers { phase } else {
            match phase {
                Phase::PacketSetup => Phase::PacketOpen,
                Phase::PacketBegin | Phase::PacketBindings | Phase::PacketClaim => Phase::PacketHandover,
                _ => phase,
            }
        };
        let reads = PacketReads { site_timers, site_base: phase.read_site(), ..Default::default() };
        let prior = PACKET_READS.with(|cell| cell.replace(Some(reads)));
        // The enclosing row already guards measurement cuts while a child
        // is live. Defer the child's start RMW to its bookkeeping interval.
        if prior.is_none() { PHASES[phase as usize].0[0].fetch_add(1, Relaxed); }
        Some(Self { phase, epoch, start: packet_tick(), prior })
    }
}

impl Drop for PacketTimer {
    fn drop(&mut self) {
        let body_end = packet_tick();
        let elapsed = body_end.saturating_sub(self.start);
        let reads = PACKET_READS.with(|cell| cell.replace(self.prior)).unwrap_or_default();
        if active_epoch() != Some(self.epoch) {
            if self.prior.is_none() { flush_sites(self.epoch); }
            return;
        }
        let raw = elapsed.saturating_sub(reads.children);
        let pair = PACKET_PAIR.load(Relaxed);
        let net = raw.saturating_sub(pair);
        let ratio = f64::from_bits(PACKET_CLOCK.load(Relaxed));
        let convert = |ticks| (ticks as f64 * ratio) as u64;
        let qpc = convert(net);
        let totals = &PHASES[self.phase as usize].0;
        if self.prior.is_some() { totals[0].fetch_add(1, Relaxed); }
        let worker = if matches!(self.phase, Phase::PacketCompare) { None } else { thread(self.epoch) };
        if let Some(thread) = worker {
            thread[1].fetch_add(qpc, Relaxed);
            thread[3].fetch_add(qpc, Relaxed);
        }
        totals[2].fetch_add(qpc, Relaxed);
        totals[4].fetch_add(raw, Relaxed);
        totals[5].fetch_add(reads.reads, Relaxed);
        totals[6].fetch_add(reads.bytes, Relaxed);
        if reads.armed != 0 { totals[7].fetch_add(reads.armed, Relaxed); }
        if reads.extra_pairs != 0 && !matches!(self.phase, Phase::PacketCompare) {
            EXTRA_TIMER_PAIRS.fetch_add(reads.extra_pairs, Relaxed);
        }
        if reads.site_timers {
            let hz = frequency_hz();
            if hz != 0 && qpc as f64 * 1_000_000.0 > hz as f64 * 20.0 {
                super::super::packet::note_long_phase(self.phase, raw);
            }
        }
        if self.prior.is_none() { flush_sites(self.epoch); }
        let moved = self.prior.map_or(0, |_| {
            let (inclusive, moved) = packet_child_ticks(self.start, body_end, packet_tick());
            PACKET_READS.with(|cell| {
                if let Some(mut parent) = cell.get() {
                    parent.children += inclusive;
                    cell.set(Some(parent));
                }
            });
            totals[2].fetch_add(convert(moved), Relaxed);
            totals[4].fetch_add(moved, Relaxed);
            if let Some(thread) = worker {
                thread[1].fetch_add(convert(moved), Relaxed);
                thread[3].fetch_add(convert(moved), Relaxed);
            } else if matches!(self.phase, Phase::PacketCompare) {
                MOVED_COMPARE_TICKS.fetch_add(convert(moved), Relaxed);
            }
            moved
        });
        if let Some(thread) = worker {
            let word = match self.phase {
                Phase::PacketOpen | Phase::PacketSetup | Phase::PacketMember | Phase::PacketRun
                | Phase::PacketExit | Phase::PacketSeal => 4,
                Phase::PacketRelease => 6,
                _ => 5,
            };
            // Use signed net ticks so even a child shorter than the pair
            // contributes the same amount as in the aggregate M0 sum.
            thread[word].fetch_add((raw + moved).wrapping_sub(pair), Relaxed);
        }
        totals[3].fetch_max(convert(net + moved), Relaxed);
        totals[1].fetch_add(1, Relaxed);
    }
}

fn packet_child_ticks(start: u64, body_end: u64, end: u64) -> (u64, u64) {
    (end.saturating_sub(start), end.saturating_sub(body_end))
}

fn packet_b7(b7_us_per_flip: Option<f64>, completed_handovers: u64) -> &'static str {
    let Some(us) = b7_us_per_flip.filter(|_| completed_handovers != 0) else { return "unavailable"; };
    if us < 1000.0 { "pass" } else { "fail" }
}

const PACKET_WALK: [Phase; 6] = [Phase::PacketOpen, Phase::PacketMember, Phase::PacketRun,
    Phase::PacketExit, Phase::PacketSeal, Phase::PacketSetup];
const PACKET_HANDOVER: [Phase; 4] = [Phase::PacketHandover, Phase::PacketBegin, Phase::PacketBindings, Phase::PacketClaim];

fn phase_word(phase: Phase, word: usize) -> usize {
    PHASE_BASE + phase as usize * PHASE_WORDS + word
}

fn packet_b7_phases(site_timers: bool) -> impl Iterator<Item = Phase> {
    PACKET_WALK.into_iter().chain(PACKET_HANDOVER).chain([Phase::PacketRelease])
        .filter(move |&phase| phase.enabled(site_timers))
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct CaptureGroup {
    pub name: &'static str,
    pub starts: Option<u64>,
    pub pairs: Option<u64>,
    pub ticks: Option<u64>,
    pub workers: Option<usize>,
}

/// Reuse the actual capture brackets, including their nested exclusions.
/// The worker fold must reconcile to the same groups as the per-phase cuts.
pub(in crate::gpu::native_pass) fn wholepass_capture(
    edges: Option<(u64, u64)>, site_timers: bool, pair: f64,
) -> Vec<CaptureGroup> {
    let cuts = edges.and_then(|(first, last)| cut(first).zip(cut(last)));
    let delta = |i: usize| cuts.as_ref().and_then(|(a, b)| b[i].checked_sub(a[i]));
    let phases = packet_b7_phases(site_timers).collect::<Vec<_>>();
    let threaded = cuts.as_ref().and_then(|(a, b)| {
        if delta(THREAD_LOSS) != Some(0) || !pair.is_finite() || pair <= 0.0 { return None; }
        let pair = pair as u64;
        let mut balance = [0i128; 3];
        for &phase in &phases {
            let i = if matches!(phase, Phase::PacketRelease) { 2 }
                else if PACKET_WALK.iter().any(|&walk| walk as usize == phase as usize) { 0 } else { 1 };
            balance[i] += i128::from(delta(phase_word(phase, 4))?)
                - i128::from(delta(phase_word(phase, 1))?) * i128::from(pair);
        }
        let mut workers = 0;
        for thread in 0..THREADS {
            let base = THREAD_BASE + thread * THREAD_WORDS;
            let mut active = false;
            for (i, sum) in balance.iter_mut().enumerate() {
                let word = base + 4 + i;
                let ticks = b[word].wrapping_sub(a[word]) as i64;
                *sum -= i128::from(ticks);
                active |= ticks != 0;
            }
            workers += usize::from(active);
        }
        (balance == [0; 3] && workers > 0).then_some(workers)
    });
    phases.into_iter().chain([Phase::PacketCompare]).map(|phase| {
        let start = phase_word(phase, 0);
        let starts = delta(start);
        let pairs = delta(start + 1);
        let balanced = cuts.as_ref().is_some_and(|(a, b)| a[start] == a[start + 1] && b[start] == b[start + 1]);
        let ticks = delta(start + 4).filter(|_| balanced && starts == pairs && pairs.is_some_and(|hits| hits > 0) && threaded.is_some());
        CaptureGroup { name: phase.name(), starts, pairs, ticks,
            workers: threaded.filter(|_| !matches!(phase, Phase::PacketCompare)) }
    }).collect()
}

#[derive(Clone, Copy)]
struct PacketRaw {
    ticks: u64,
    hits: u64,
    release_ticks: u64,
    release_hits: u64,
}

impl PacketRaw {
    fn b7_us(self, pair: f64, tsc_hz: u64, flips: usize, complete: bool) -> Option<f64> {
        m0_us(self.ticks + self.release_ticks, self.hits + self.release_hits, pair, tsc_hz, flips, complete)
    }
}

fn packet_raw(site_timers: bool, delta: impl Fn(usize) -> Option<u64>) -> Option<PacketRaw> {
    // The legacy M0 columns must stay comparable with the pre-pool meter.
    let (ticks, hits) = PACKET_WALK.into_iter().chain(PACKET_HANDOVER).filter(|&p| p.enabled(site_timers))
        .try_fold((0, 0), |(raw, hits), phase| Some((
            raw + delta(phase_word(phase, 4))?, hits + delta(phase_word(phase, 1))?,
        )))?;
    Some(PacketRaw {
        ticks, hits,
        release_ticks: delta(phase_word(Phase::PacketRelease, 4))?,
        release_hits: delta(phase_word(Phase::PacketRelease, 1))?,
    })
}

fn m0_us(raw: u64, hits: u64, pair: f64, tsc_hz: u64, flips: usize, complete: bool) -> Option<f64> {
    (complete && pair > 0.0 && tsc_hz != 0 && flips != 0)
        .then(|| (raw as f64 - hits as f64 * pair).max(0.0) * 1_000_000.0 / tsc_hz as f64 / flips as f64)
}

fn packet_thread_maxima(delta: impl Fn(usize) -> Option<i64>) -> [u64; 3] {
    [4, 5, 6].map(|word| (0..THREADS)
        .filter_map(|thread| delta(THREAD_BASE + thread * THREAD_WORDS + word))
        .max().unwrap_or(0).max(0) as u64)
}

fn warm_cut(a: &[u64; WORDS], b: &[u64; WORDS], site_timers: bool) -> Option<(PacketRaw, u64, [u64; 2])> {
    let delta = |i: usize| b[i].checked_sub(a[i]);
    let balanced = |phase| {
        let start = phase_word(phase, 0);
        a[start] == a[start + 1] && b[start] == b[start + 1]
    };
    if delta(THREAD_LOSS) != Some(0)
        || !packet_b7_phases(site_timers).all(balanced)
    {
        return None;
    }
    let raw = packet_raw(site_timers, delta)?;
    let handovers = delta(phase_word(Phase::PacketCompare, 1))?;
    Some((raw, handovers, [delta(WARM_SLOTS)?, delta(WARM_SLOTS + 1)?]))
}

fn render_packet_warm(out: &mut String, label: &str, window: &Window) {
    let tsc_hz = crate::hle::kernel::time::tsc_hz();
    for (first_flip, flips) in [(1u64, 32usize), (33, 96)] {
        let edges = window.edges.and_then(|(first, last)| {
            (last.checked_sub(first) == Some(128)).then(|| {
                let a = first + first_flip - 1;
                (a, a + flips as u64)
            })
        }).and_then(|(a, b)| cut(a).zip(cut(b)));
        let cut = edges.as_ref().and_then(|(a, b)| warm_cut(a, b, window.site_timers));
        let [raw_ticks, completed_hits, b7_m0_us, slot_first_use, slot_first_ever, release_raw_ticks,
            release_completed_hits] = cut.map_or_else(
            || std::array::from_fn(|_| "unavailable".to_owned()),
            |(raw, handovers, [first, ever])| {
                let valid = window.complete && window.packet_full_rate && !window.site_timers && handovers != 0;
                let us = raw.b7_us(window.tsc_pair_ticks, tsc_hz, flips, valid)
                    .map_or_else(|| "unavailable".to_owned(), |value| value.to_string());
                [raw.ticks.to_string(), raw.hits.to_string(), us, first.to_string(), ever.to_string(),
                    raw.release_ticks.to_string(), raw.release_hits.to_string()]
            });
        let _ = writeln!(out, "NPASS PACKET_WARM label={label} first_flip={first_flip} flips={flips} raw_ticks={raw_ticks} completed_hits={completed_hits} b7_m0_us={b7_m0_us} slot_first_use={slot_first_use} slot_first_ever={slot_first_ever} release_raw_ticks={release_raw_ticks} release_completed_hits={release_completed_hits}");
    }
}

fn render_packet_cost(
    out: &mut String, label: &str, window: &Window, flips: usize,
    delta: impl Fn(usize) -> Option<u64>, thread_delta: impl Fn(usize) -> Option<i64>,
    phase_ticks: &[Option<u64>; Phase::ALL.len()], e1_balanced: bool,
) {
    let hz = frequency_hz();
    let tsc_hz = crate::hle::kernel::time::tsc_hz();
    let complete = flips != 0 && window.complete && hz != 0 && tsc_hz != 0;
    let available = complete && delta(THREAD_LOSS) == Some(0)
        && packet_b7_phases(window.site_timers)
            .all(|phase| phase_ticks[phase as usize].is_some());
    let hits = |phase: Phase| delta(PHASE_BASE + phase as usize * PHASE_WORDS + 1).unwrap_or(0);
    let ticks = |phase: Phase| phase_ticks[phase as usize].unwrap_or(0);
    let walk_ticks = PACKET_WALK.into_iter().map(ticks).sum::<u64>();
    let handover_ticks = PACKET_HANDOVER.into_iter().map(ticks).sum::<u64>();
    let release_ticks = ticks(Phase::PacketRelease);
    let compare_ticks = phase_ticks[Phase::PacketCompare as usize];
    let b7_ticks = walk_ticks + handover_ticks + release_ticks;
    let per_flip_us = |ticks: u64| ticks as f64 * 1_000_000.0 / hz as f64 / flips as f64;
    let b7_window = available && hits(Phase::PacketMember) != 0 && window.packet_full_rate && !window.site_timers;
    // The compare timer only completes after a member has been handed over.
    // Its hit count is evidence of work, while its time stays outside B7.
    let raw = packet_raw(window.site_timers, &delta);
    let pair = window.tsc_pair_ticks;
    let overhead = hits(Phase::PacketCompare);
    let m0 = raw.and_then(|raw| raw.b7_us(pair, tsc_hz, flips, b7_window && overhead != 0));
    let b7 = packet_b7(m0, overhead);
    let display = |ticks| if available { format!("{:.3}", per_flip_us(ticks)) } else { "unavailable".into() };
    let walk_read_us = display(walk_ticks);
    let handover_us = display(handover_ticks);
    let compare_us = compare_ticks.filter(|_| complete)
        .map_or_else(|| "unavailable".into(), |ticks| format!("{:.3}", per_flip_us(ticks)));
    let b7_sum_us = display(b7_ticks);
    let moved_us = display(delta(MOVED_COMPARE).unwrap_or(0));
    let largest = (0..THREADS).filter_map(|i| delta(THREAD_BASE + i * THREAD_WORDS + 3)).max().unwrap_or(0);
    let largest_thread_us = display(largest);
    let _ = write!(out, "NPASS PACKET_COST label={label} walk_read_us={walk_read_us} handover_us={handover_us} b7_sum_us={b7_sum_us} compare_us={compare_us} moved_us={moved_us} largest_thread_us={largest_thread_us} b7={b7}");
    if window.site_timers {
        let pair = PACKET_PAIR.load(Relaxed) as f64;
        let timer_pair_ns = pair * 1_000_000_000.0 / tsc_hz.max(1) as f64;
        let extra = delta(B7_EXTRA_PAIRS).unwrap_or(0) as f64 * pair * hz as f64 / tsc_hz.max(1) as f64;
        let b7_sum_net_us = display(b7_ticks.saturating_sub(extra as u64));
        let _ = write!(out, " timer_pair_ns={timer_pair_ns:.3} b7_sum_net_us={b7_sum_net_us}");
    }
    let _ = writeln!(out, " release_us={}", display(release_ticks));
    let raw_field = |field: fn(PacketRaw) -> u64| {
        raw.map_or_else(|| "unavailable".into(), |raw| field(raw).to_string())
    };
    let raw_ticks = raw_field(|raw| raw.ticks);
    let completed_hits = raw_field(|raw| raw.hits);
    let release_raw_ticks = raw_field(|raw| raw.release_ticks);
    let release_completed_hits = raw_field(|raw| raw.release_hits);
    let b7_m0_us = m0.map_or_else(|| "unavailable".into(), |us| us.to_string());
    let timer_pair_ns = if tsc_hz == 0 { "unavailable".into() }
        else { (pair * 1_000_000_000.0 / tsc_hz as f64).to_string() };
    let _ = writeln!(out, "NPASS PACKET_M0 label={label} raw_ticks={raw_ticks} completed_hits={completed_hits} pair_ticks={pair} tsc_hz={tsc_hz} flips={flips} b7_m0_us={b7_m0_us} b7_truncated_us={b7_sum_us} b7={b7} release_raw_ticks={release_raw_ticks} release_completed_hits={release_completed_hits}");
    let _ = writeln!(out, "NPASS TIMER_PAIR label={label} samples=64 method=min_fenced_rdtsc pair_ticks={pair} tsc_hz={tsc_hz} timer_pair_ns={timer_pair_ns}");
    let format_max = |ticks| if available {
        (ticks as f64 * 1_000_000.0 / tsc_hz as f64 / flips as f64).to_string()
    } else { "unavailable".into() };
    let [largest_walk_us, largest_handover_us, largest_release_us] = packet_thread_maxima(thread_delta).map(format_max);
    let _ = writeln!(out, "NPASS PACKET_THREADS label={label} largest_walk_us={largest_walk_us} largest_handover_us={largest_handover_us} largest_release_us={largest_release_us}");
    if super::super::report::packet_only_label(label) {
        let price = e1_balanced.then(|| {
            let probes = delta(E1_PROBE + 1)?;
            m0_us(delta(E1_PROBE + 3)?, probes, pair, tsc_hz, flips, complete && probes != 0)
        }).flatten();
        let including = m0.zip(price).map(|(m0, price)| m0 + price);
        let format_us = |value: Option<f64>| value.map_or_else(|| "unavailable".into(), |us| us.to_string());
        let _ = writeln!(out, "NPASS E1_COST label={label} probe_us_per_flip={} b7_m0_plus_probe_us={}",
            format_us(price), format_us(including));
    }
}


pub(in crate::gpu::native_pass) struct Window {
    pub(in crate::gpu::native_pass) packet: bool,
    pub(in crate::gpu::native_pass) packet_full_rate: bool,
    pub(in crate::gpu::native_pass) site_timers: bool,
    pub(in crate::gpu::native_pass) legacy: bool,
    pub(in crate::gpu::native_pass) seal_order: bool,
    pub(in crate::gpu::native_pass) epoch: u64,
    pub(in crate::gpu::native_pass) cull_join: bool,
    pub(in crate::gpu::native_pass) edges: Option<(u64, u64)>,
    pub(in crate::gpu::native_pass) complete: bool,
    pub(in crate::gpu::native_pass) eligible: u64,
    pub(in crate::gpu::native_pass) sampled: u64,
    pub(in crate::gpu::native_pass) full_rate: bool,
    pub(in crate::gpu::native_pass) disables: &'static [u64],
    pub(in crate::gpu::native_pass) tsc_pair_ticks: f64,
    pub(in crate::gpu::native_pass) native_gaps: bool,
}

pub(in crate::gpu::native_pass) fn tsc_pair_ticks() -> f64 {
    use std::arch::x86_64::{_mm_lfence, _rdtsc};
    let mut ticks = u64::MAX;
    for _ in 0..64 {
        let interval = unsafe {
            _mm_lfence();
            let first = _rdtsc();
            _mm_lfence();
            _mm_lfence();
            let last = _rdtsc();
            _mm_lfence();
            last.saturating_sub(first)
        };
        ticks = ticks.min(interval);
    }
    ticks as f64
}

fn sample_cost(
    always_ms: f64, sampled_ms: f64, eligible: u64, sampled: u64, flips: usize,
) -> Option<(f64, &'static str)> {
    if flips == 0 || sampled == 0 || sampled > eligible {
        return None;
    }
    let status = if eligible == sampled { "measured" } else { "projected" };
    let total = always_ms + sampled_ms * eligible as f64 / sampled as f64;
    Some((total / flips as f64, status))
}

pub(in crate::gpu::native_pass) struct CostResult {
    pub(super) full_ms: Option<f64>,
    pub(super) member_ticks: u64,
}

pub(in crate::gpu::native_pass) fn render(
    out: &mut String, label: &str, window: &Window, flips: usize, pair_ticks: f64,
    registry: Option<&readers::Registry>,
) -> CostResult {
    let cuts = window.edges.and_then(|(first, last)| cut(first).zip(cut(last)));
    let delta = |i: usize| cuts.as_ref().and_then(|(a, b)| b[i].checked_sub(a[i]));
    let valid = flips != 0 && cuts.is_some();
    let balanced = |start, end| cuts.as_ref().is_some_and(|(a, b)| a[start] == a[end] && b[start] == b[end]);
    let hz = frequency_hz();
    let tsc_hz = crate::hle::kernel::time::tsc_hz();
    let us = |ticks: u64, hz: u64| ticks as f64 * 1_000_000.0 / hz as f64;
    let mut phase_ticks = [None; Phase::ALL.len()];
    for phase in Phase::ALL {
        if phase.is_packet() && (!window.packet || !phase.enabled(window.site_timers)) || !phase.is_packet() && !window.legacy { continue; }
        if phase.is_order() && !window.seal_order { continue; }
        if matches!(phase, Phase::CullSeal) && !window.cull_join { continue; }
        let i = phase as usize;
        let base = PHASE_BASE + i * PHASE_WORDS;
        let measured = valid && hz != 0 && balanced(base, base + 1) && delta(base).is_some();
        phase_ticks[i] = measured.then(|| delta(base + 2)).flatten();
        let name = phase.name();
        let [reads, read_bytes, armed] = [5, 6, 7].map(|word| delta(base + word).unwrap_or(0));
        if let Some(ticks) = phase_ticks[i] {
            let hits = delta(base + 1).unwrap();
            let max = cuts.as_ref().unwrap().1[base + 3];
            let per_flip = us(ticks, hz) / flips as f64;
            let _ = write!(out, "NPASS COST label={label} group={name} hits={hits} ticks={ticks} max_ticks={max} per_flip_us={per_flip:.3} pair_ticks_per_hit={pair_ticks:.3} cut=1 clock=qpc hz={hz} status=measured");
            if phase.is_order() {
                let hits_per_flip = hits as f64 / flips as f64;
                let ns_per_hit = if hits == 0 { "unavailable".into() }
                    else { format!("{:.3}", us(ticks, hz) * 1000.0 / hits as f64) };
                let _ = write!(out, " hits_per_flip={hits_per_flip:.3} ns_per_hit={ns_per_hit}");
            }
            if phase.is_packet() {
                let _ = write!(out, " reads={reads} read_bytes={read_bytes} armed={armed}");
            }
            out.push('\n');
        } else if phase.is_packet() {
            let _ = writeln!(out, "NPASS COST label={label} group={name} status=unavailable reason=incomplete_cut reads={reads} read_bytes={read_bytes} armed={armed}");
        } else {
            unavailable(out, label, name, "unavailable", "incomplete_cut");
        }
    }
    let mut setter_tsc = 0;
    let mut counter_qpc = 0;
    let mut measured_sites = 0;
    let mut missing_sites = 0;
    if window.legacy {
    if let Some(registry) = registry {
        for refused in registry.refused.iter().filter(|site| site.group != readers::proof::GROUP) {
            if refused.optional {
                let status = if window.disables.contains(&refused.rva) { "disabled" } else { "unavailable" };
                let reason = if status == "disabled" { "default_off" } else { "site_refused" };
                unavailable(out, label, &format!("reader_{:x}", refused.rva), status, reason);
                if status == "disabled" {
                    let _ = writeln!(out, "NPASS READER_INSTALL label={label} group={} rva={:#x} status=disabled reason=default_off", refused.group, refused.rva);
                    continue;
                }
            }
            let _ = writeln!(out, "NPASS READER_INSTALL label={label} group={} rva={:#x} status=refused reason={:?}",
                refused.group, refused.rva, refused.reason);
        }
        match &registry.instance {
            Ok(()) => { let _ = writeln!(out, "NPASS READER_INSTALL label={label} group=legacy_instance rva=0xa84e1f status=installed reason=none"); }
            Err((rva, reason)) => { let _ = writeln!(out, "NPASS READER_INSTALL label={label} group=legacy_instance rva={rva:#x} status=refused reason={reason:?}"); }
        }
        missing_sites += registry.refused.iter()
            .filter(|site| site.group != readers::proof::GROUP && (!site.optional || !window.disables.contains(&site.rva))).count();
        for (site, rva, has_reader, optional) in registry.sites() {
            let name = format!("reader_{rva:x}");
            if !has_reader || window.disables.contains(&rva) {
                let reason = if optional { "default_off" } else { "capture_disabled" };
                if let Some(group) = registry.optional_owner(rva) {
                    let _ = writeln!(out, "NPASS READER_INSTALL label={label} group={group} rva={rva:#x} status=disabled reason=default_off");
                }
                unavailable(out, label, &name, "disabled", reason);
                if has_reader && !optional {
                    missing_sites += 1;
                }
                continue;
            }
            for group in registry.subscribers(site) {
                let _ = writeln!(out, "NPASS READER_INSTALL label={label} group={group} rva={rva:#x} status=installed reason=none");
            }
            let base = site * SITE_WORDS;
            let hit_counts = delta(base).zip(delta(base + 1)).zip(delta(base + 3));
            let Some(((started, hits), handled)) = hit_counts.filter(|_| valid && tsc_hz != 0 && hz != 0) else {
                unavailable(out, label, &name, "unavailable", "incomplete_cut");
                missing_sites += 1;
                continue;
            };
            if started != hits || hits != handled || !balanced(base, base + 1) || !balanced(base + 1, base + 3) {
                unavailable(out, label, &name, "unavailable", "cross_cut_hit");
                missing_sites += 1;
                continue;
            }
            let ticks = delta(base + 2).unwrap();
            let handler_ticks = delta(base + 4).unwrap();
            let reads = delta(base + 5).unwrap();
            let checked_read_bytes = delta(base + 6).unwrap();
            let staging_bytes = delta(base + 8).unwrap();
            let read_bytes = checked_read_bytes + staging_bytes;
            let counter_ticks = delta(base + 7).unwrap();
            let max = DIVERSION[site][2].load(Relaxed);
            let per_flip = us(ticks, tsc_hz) / flips as f64;
            let hits_per_flip = hits as f64 / flips as f64;
            let tsc_pair = window.tsc_pair_ticks;
            let _ = write!(out, "NPASS COST label={label} group={name} hits={hits} ticks={ticks} max_ticks={max} per_flip_us={per_flip:.3} pair_ticks_per_hit={tsc_pair:.3} cut=1 hits_per_flip={hits_per_flip:.3} clock=tsc hz={tsc_hz} coverage=vector_save_to_restore status=measured handler_ticks={handler_ticks} handler_hz={hz} counter_ticks={counter_ticks} reads={reads} read_bytes={read_bytes} checked_read_bytes={checked_read_bytes} staging_bytes={staging_bytes}");
            if window.seal_order && registry.subscribers(site).any(|group| group == "seal_order") {
                let captured = delta(base + 9).unwrap_or(0);
                let declined = delta(base + 10).unwrap_or(0);
                let lost = delta(base + 11).unwrap_or(0);
                let ns_per_hit = if hits == 0 { "unavailable".into() }
                    else { format!("{:.3}", us(ticks, tsc_hz) * 1000.0 / hits as f64) };
                let _ = write!(out, " captured={captured} declined={declined} lost={lost} ns_per_hit={ns_per_hit}");
            }
            out.push('\n');
            setter_tsc += ticks;
            counter_qpc += counter_ticks;
            measured_sites += 1;
        }
        for (group, rva) in registry.packet_installs() {
            let _ = writeln!(out, "NPASS READER_INSTALL label={label} group={group} rva={rva:#x} status=installed reason=none");
        }
    } else {
        missing_sites += 1;
    }
    }
    let mut drops = false;
    for why in Loss::ALL {
        let i = why as usize;
        let count = cuts.as_ref().map_or(0, |(_, last)| last[LOSS_BASE + i]);
        if count != 0 {
            drops = true;
            let rva = LOSS_SITES[i].load(Relaxed);
            let _ = writeln!(out, "NPASS READER_LOSS label={label} reason={} count={count} first_rva={rva:#x}", why.name());
        }
    }
    if window.legacy {
    let [live, capacity, retired, full_bucket, full_marks] = readers::book_counts(window.epoch);
    let [updates, noops, frozen_copies, high_water, exhausted] = readers::fixed_counts();
    let _ = writeln!(out, "NPASS READER_BOOK label={label} live_max={live} capacity={capacity} retired={retired} full_bucket={full_bucket} full_versions={exhausted} full_marks={full_marks}");
    let _ = writeln!(out, "NPASS FIXED label={label} updates={updates} noops={noops} frozen_copies={frozen_copies} allocations=0 high_water={high_water} exhausted={exhausted}");
    let [project_capacity, project_peak, project_drops, large_capacity, large_peak, issue_peak, issue_drops] = readers::projection_counts();
    let _ = writeln!(out, "NPASS READER_PROJECT label={label} capacity={project_capacity} high_water={project_peak} dropped={project_drops} structured_capacity={large_capacity} structured_high_water={large_peak} issue_high_water={issue_peak} issue_dropped={issue_drops}");
    }
    if window.packet {
        let thread_delta = |i: usize| cuts.as_ref().map(|(a, b)| b[i].wrapping_sub(a[i]) as i64);
        render_packet_cost(out, label, window, flips, delta, thread_delta, &phase_ticks,
            balanced(E1_PROBE, E1_PROBE + 1));
        render_packet_warm(out, label, window);
        // The schema bound is Phase::ALL, including four site_timers phases.
        let size = Phase::ALL.len();
        let high_water = PHASES.iter().filter(|row| row.0[0].load(Relaxed) != 0).count();
        let _ = writeln!(out, "NPASS PACKET_CAP label={label} table=phase_rows size={size} hits=0 high_water={high_water}");
    }
    let member = phase_ticks[Phase::MemberVersion as usize];
    // Insert/bind timing is already covered by the setter diversions.
    let phases_in_total = || Phase::ALL.into_iter().filter(|phase| {
        !matches!(phase, Phase::ShaderInsert | Phase::ShaderBindMiss | Phase::PacketCompare)
            && (if phase.is_packet() { window.packet && phase.enabled(window.site_timers) } else { window.legacy })
            && (!phase.is_order() || window.seal_order)
            && (!matches!(phase, Phase::CullSeal) || window.cull_join)
    });
    let missing_phases = phases_in_total().filter(|&phase| phase_ticks[phase as usize].is_none()).count();
    let phase_qpc: u64 = phases_in_total().filter_map(|phase| phase_ticks[phase as usize]).sum();
    let total_us = || us(setter_tsc, tsc_hz) + us(phase_qpc, hz) - us(counter_qpc, hz);
    let accounting = (|| {
        if !window.complete || !valid { return Err("incomplete_window"); }
        if window.legacy && (missing_sites != 0 || measured_sites == 0) { return Err("reader_site_unavailable"); }
        if missing_phases != 0 { return Err("phase_unavailable"); }
        if delta(THREAD_LOSS) != Some(0) { return Err("thread_capacity"); }
        let mut check = [0u64; 3];
        let mut largest = 0.0f64;
        for i in 0..THREADS {
            let base = THREAD_BASE + i * THREAD_WORDS;
            let ticks = [delta(base), delta(base + 1), delta(base + 2)];
            let [Some(site), Some(phase), Some(counter)] = ticks else { return Err("thread_cut_unavailable"); };
            for (sum, ticks) in check.iter_mut().zip([site, phase, counter]) {
                *sum += ticks;
            }
            let net = us(site, tsc_hz) + us(phase, hz) - us(counter, hz);
            if !net.is_finite() || net < 0.0 { return Err("thread_cut_unavailable"); }
            largest = largest.max(net);
        }
        if check != [setter_tsc, phase_qpc, counter_qpc] { return Err("thread_cut_mismatch"); }
        let sampled = [Phase::MemberVersion, Phase::Projection, Phase::Submission].into_iter()
            .chain(window.cull_join.then_some(Phase::CullSeal))
            .filter_map(|phase| phase_ticks[phase as usize]).sum::<u64>();
        let total = total_us();
        measured_rate(total, flips)?;
        Ok((total, us(sampled, hz), largest))
    })();
    let full = (|| {
        if !window.complete { return Err("incomplete_window"); }
        if !window.legacy {
            let (total, _, _) = accounting?;
            return Ok((total / (1000.0 * flips as f64), "measured"));
        }
        if !readers::all_groups_registered() { return Err("reader_groups_unregistered"); }
        if drops { return Err("reader_observation_lost"); }
        let (total, sampled, _) = accounting?;
        if delta(PHASE_BASE + 1) != Some(window.eligible) {
            return Err("entry_denominator_mismatch");
        }
        if window.native_gaps { return Err("reader_values_unresolved"); }
        sample_cost((total - sampled) / 1000.0, sampled / 1000.0, window.eligible, window.sampled, flips)
            .ok_or("zero_denominator")
    })();
    let (measured, measured_reason, largest, share) = match accounting {
        Ok((total, _, largest)) => (
            display_rate(total / flips as f64),
            "none",
            format!("{:.3}", largest / flips as f64),
            format!("{:.3}", 100.0 * largest / total),
        ),
        Err(reason) => (
            "unavailable".into(), if reason == "no_reader_work" { reason } else { "incomplete" },
            "unavailable".into(), "unavailable".into(),
        ),
    };
    let partial = if valid && hz != 0 && tsc_hz != 0 && (measured_sites != 0 || missing_phases < phases_in_total().count()) {
        format!("{:.3}", total_us() / flips as f64)
    } else {
        "unavailable".into()
    };
    let (display, status, reason) = match full {
        Ok((ms, status)) => (format!("{ms:.6}"), status, if ms < 1.0 { "none" } else { "budget_exceeded" }),
        Err(reason) => ("unavailable".into(), "unavailable", reason),
    };
    let b7 = match (window.full_rate, full, accounting) {
        (true, Ok((_, "measured")), Ok((total, _, _))) if total / (flips as f64) < 1000.0 => "pass",
        (true, Ok((_, "measured")), Ok(_)) => "fail",
        _ => "unavailable",
    };
    let _ = writeln!(out, "NPASS COST label={label} group=reader_total predict_full_ms={display} predict_full_status={status} reason={reason} measured_us_per_flip={measured} measured_reason={measured_reason} largest_thread_us={largest} largest_thread_share={share} partial_us_per_flip={partial} missing_sites={missing_sites} missing_phases={missing_phases} b7={b7}");
    CostResult {
        full_ms: full.ok().map(|(ms, _)| ms),
        member_ticks: member.unwrap_or_default(),
    }
}

fn measured_rate(total: f64, flips: usize) -> Result<f64, &'static str> {
    if flips == 0 || !total.is_finite() {
        return Err("incomplete_window");
    }
    if total <= 0.0 {
        return Err("no_reader_work");
    }
    Ok(total / flips as f64)
}

fn display_rate(rate: f64) -> String {
    let rounded = format!("{rate:.3}");
    if rounded == "0.000" { rate.to_string() } else { rounded }
}

fn unavailable(out: &mut String, label: &str, name: &str, status: &str, reason: &str) {
    let site = name.strip_prefix("reader_").is_some_and(|rva| u64::from_str_radix(rva, 16).is_ok());
    let bytes = if site { " checked_read_bytes=unavailable staging_bytes=unavailable" } else { "" };
    let _ = writeln!(out, "NPASS COST label={label} group={name} hits=unavailable ticks=unavailable max_ticks=unavailable per_flip_us=unavailable pair_ticks_per_hit=unavailable cut=0 status={status} reason={reason}{bytes}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn np12_warm_cuts() {
        let a = [0; WORDS];
        let cut = |flips: u64, first: u64, ever: u64| {
            let mut b = [0; WORDS];
            b[phase_word(Phase::PacketMember, 0)] = flips;
            b[phase_word(Phase::PacketMember, 1)] = flips;
            b[phase_word(Phase::PacketMember, 4)] = 104 * flips;
            b[phase_word(Phase::PacketCompare, 1)] = flips;
            b[WARM_SLOTS..E1_PROBE].copy_from_slice(&[first, ever]);
            b
        };
        let mid = cut(32, 100, 50);
        let end = cut(128, 101, 50);
        let (first, first_handovers, first_slots) = warm_cut(&a, &mid, false).unwrap();
        let (last, last_handovers, last_slots) = warm_cut(&mid, &end, false).unwrap();
        let (all, handovers, _) = warm_cut(&a, &end, false).unwrap();
        assert_eq!((first.ticks + last.ticks, first.hits + last.hits, first_handovers + last_handovers),
            (all.ticks, all.hits, handovers));
        assert_eq!((first_slots, last_slots), ([100, 50], [1, 0]));
        assert_eq!(all.b7_us(44.0, 1_000_000_000, 128, true), Some(0.06));
    }

    #[test]
    fn np12_thread_maxima() {
        let counter = |index| match index {
            i if i == THREAD_BASE + 4 => Some(90),
            i if i == THREAD_BASE + 5 => Some(1),
            i if i == THREAD_BASE + 6 => Some(3),
            i if i == THREAD_BASE + THREAD_WORDS + 4 => Some(-1),
            i if i == THREAD_BASE + THREAD_WORDS + 5 => Some(60),
            _ => None,
        };
        assert_eq!(packet_thread_maxima(counter), [90, 60, 3]);
        let raw = 150 + 4 * 44;
        assert_eq!(m0_us(raw, 4, 44.0, 1_000_000_000, 1, true), Some(0.15));
    }

    #[test]
    fn np12_m0_known_duration() {
        let delta = |index| Some(match index {
            i if i == phase_word(Phase::PacketMember, 4) => 1040,
            i if i == phase_word(Phase::PacketMember, 1) => 10,
            i if i == phase_word(Phase::PacketCompare, 4) => 40_000,
            i if i == phase_word(Phase::PacketCompare, 1) => 100,
            _ => 0,
        });
        let raw = packet_raw(false, delta).unwrap();
        assert_eq!((raw.ticks, raw.hits), (1040, 10));
        let truncated = (((104 - 44) as f64 * 10_000_000.0 / 1_000_000_000.0) as u64) * 10;
        assert_eq!(truncated, 0);
        assert_eq!(raw.b7_us(44.0, 1_000_000_000, 1, true), Some(0.6));
        let incomplete = raw.b7_us(44.0, 1_000_000_000, 1, false);
        assert_eq!(packet_b7(incomplete, 100), "unavailable");
        assert_eq!(packet_b7(Some(1000.0), 100), "fail");
    }

    #[test]
    fn packet_release_counts_in_b7_and_requires_a_complete_cut() {
        let before = [0; WORDS];
        let mut after = before;
        let member = phase_word(Phase::PacketMember, 0);
        let seal = phase_word(Phase::PacketSeal, 0);
        let release = phase_word(Phase::PacketRelease, 0);
        after[member..member + 5].copy_from_slice(&[1, 1, 0, 0, 104]);
        after[seal..seal + 5].copy_from_slice(&[1, 1, 0, 0, 144]);
        after[release..release + 5].copy_from_slice(&[1, 1, 0, 0, 244]);
        let (raw, _, _) = warm_cut(&before, &after, false).unwrap();
        assert_eq!((raw.ticks, raw.hits), (248, 2));
        assert_eq!((raw.release_ticks, raw.release_hits), (244, 1));
        assert_eq!(raw.b7_us(44.0, 1_000_000_000, 1, true), Some(0.36));
        after[release + 1] = 0;
        assert!(warm_cut(&before, &after, false).is_none());
    }

    #[test]
    fn packet_k2_samples_the_next_armed_read_after_255() {
        PACKET_READS.with(|slot| slot.set(Some(PacketReads { site_timers: true, ..Default::default() })));
        for _ in 0..255 {
            assert!(sample_k2_clock().is_none());
            packet_k2_armed();
        }
        for _ in 0..5 { assert!(sample_k2_clock().is_some()); }
        packet_k2_armed();
        assert!(sample_k2_clock().is_none());
        PACKET_READS.with(|slot| slot.set(None));
    }

    #[test]
    fn packet_site_timers_off_never_starts_a_probe() {
        FIXTURE_TICK.with(|clock| clock.set(Some(10)));
        PACKET_READS.with(|slot| slot.set(Some(PacketReads::default())));
        assert!(SiteClock::start(false).is_none());
        for _ in 0..512 {
            let sample = PacketRead::start(Some(0), 20);
            assert!(sample.is_none());
            PacketRead::finish(sample, true);
            assert!(sample_k2_clock().is_none());
        }
        assert_eq!(packet_read_counts(), (512, 512));
        assert_eq!(FIXTURE_TICK.with(Cell::get), Some(10));
        PACKET_READS.with(|slot| slot.set(None));
        FIXTURE_TICK.with(|clock| clock.set(None));
        flush_sites(0);
    }

    #[test]
    fn packet_nested_window_charges_bookkeeping_to_child() {
        FIXTURE_TICK.with(|clock| clock.set(Some(100)));
        let start = packet_tick();
        let body_end = packet_tick();
        assert_eq!(packet_child_ticks(start, body_end, packet_tick()), (2, 1));
        FIXTURE_TICK.with(|clock| clock.set(None));
        assert_eq!(std::mem::align_of::<PhaseRow>(), 64);
    }

    #[test]
    fn packet_b7_requires_a_completed_handover() {
        assert_eq!(packet_b7(Some(20.0), 0), "unavailable");
        assert_eq!(packet_b7(Some(999.0), 1), "pass");
        assert_eq!(packet_b7(Some(1000.0), 1), "fail");
        assert_eq!(packet_b7(None, 1), "unavailable");
    }

    #[test]
    fn reader_measurement_requires_positive_work() {
        assert_eq!(measured_rate(0.0, 8), Err("no_reader_work"));
        assert_eq!(measured_rate(-1.0, 8), Err("no_reader_work"));
        assert_eq!(measured_rate(10.0, 0), Err("incomplete_window"));
        assert_eq!(display_rate(measured_rate(9.0, 8).unwrap()), "1.125");
        assert!(display_rate(measured_rate(0.001, 8).unwrap()).parse::<f64>().unwrap() > 0.0);
    }

    #[test]
    fn only_sampled_cost_is_scaled() {
        assert_eq!(sample_cost(2.0, 1.0, 4, 1, 8), Some((0.75, "projected")));
        assert_eq!(sample_cost(2.0, 1.0, 4, 4, 8), Some((0.375, "measured")));
        assert_eq!(sample_cost(2.0, 0.0, 4, 0, 8), None);
    }
}
