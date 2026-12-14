//! E1 guard entries. The guard's modifier test and import still run unchanged.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

use crate::patch::{GatedHandler, GatedHook, Patcher};

struct Guard {
    rva: u64,
    len: usize,
    span: usize,
    hash: u64,
    used: bool,
}

const GUARDS: [Guard; 8] = [
    Guard { rva: 0x1d0b050, len: 6, span: 15, hash: 0xe469f3882183bcbd, used: true },
    Guard { rva: 0x1d0b060, len: 6, span: 15, hash: 0x93a457de07677c62, used: false },
    Guard { rva: 0x1d0b070, len: 6, span: 15, hash: 0x93a457de07677c62, used: true },
    Guard { rva: 0x1d0b080, len: 6, span: 15, hash: 0xe469f3882183bcbd, used: true },
    Guard { rva: 0x1d0b090, len: 7, span: 54, hash: 0x33c9ca115e31f3fd, used: false },
    Guard { rva: 0x1d0b0d0, len: 7, span: 54, hash: 0x32e82978696794ad, used: true },
    Guard { rva: 0x1d0b110, len: 6, span: 15, hash: 0x68ae6dee99bb4a1d, used: true },
    Guard { rva: 0x1d0b120, len: 7, span: 16, hash: 0x378812ec2ea7d7a4, used: false },
];

// Call RVA, guard index, and enclosing frame entry when a caller is needed.
const SITES: [(u32, usize, u32); 16] = [
    (0x913c7d, 0, 0),
    (0x91440c, 2, 0x914360),
    (0x9144e6, 2, 0x914430),
    (0x9145e0, 0, 0x914510),
    (0xa2a20a, 5, 0),
    (0xa417c2, 6, 0),
    (0xa4230e, 3, 0xa41ac0),
    (0xa578d1, 6, 0),
    (0xa9b9de, 3, 0xa9af40),
    (0xa9ccd1, 6, 0xa9c9e0),
    (0xad8f11, 6, 0),
    (0xad9587, 6, 0),
    (0xadae38, 2, 0xadad90),
    (0xadaeb8, 2, 0xadad90),
    (0x1d21659, 0, 0x1d21410),
    (0x1d25029, 0, 0x1d24b00),
];

const CALL_LEN: u32 = 5;
const TEXT_END: u32 = 0x1e7848c;
const CALLER_BITS: u32 = 25;
const CALLER_MASK: u32 = (1 << CALLER_BITS) - 1;
const FLIP_MASK: u32 = 0xff;
/// The Spot capture's own enable. Separate from the census flips: the census counts every guard entry, the Spot
/// capture reads the DrawIndexOffset call at 0x91440c (`SITE_DRAW`) and counts the indirect multi call
/// (`SITE_INDIRECT`) while a Spot pass is open on the thread.
const SPOT_BIT: u32 = 1 << 8;
/// The census is armed (flips may follow). Without it a cut must not turn the census on.
const CENSUS_BIT: u32 = 1 << 9;
const EPOCH_SHIFT: u32 = 10;
/// What the trampoline tests: the census flip or the Spot enable.
const TRAMPOLINE_MASK: u32 = FLIP_MASK | SPOT_BIT;
/// `SITES` entries the Spot capture uses: the guard call at 0x91440c and the indirect multi call at 0xa2a20a.
const SITE_DRAW: usize = 1;
const SITE_INDIRECT: usize = 4;
pub(super) const MAX_EPOCH: u64 = (u32::MAX >> EPOCH_SHIFT) as u64;
const FLIPS: usize = super::report::LONG_INTERVALS;
const THREAD_SLOTS: usize = 32;
const SITES_PER_THREAD: usize = 128;
const UNKNOWN: usize = 0;
const UNUSED: usize = 1;
const DROPPED: usize = 2;

// High bits identify the arm, even when pending. The trampoline tests only
// the low nine bits: the census flip + 1 (zero off) and the Spot enable.
static GATE: AtomicU32 = AtomicU32::new(0);
static TITLE: OnceLock<Result<Title, (u64, String)>> = OnceLock::new();
static NEXT_THREAD: AtomicUsize = AtomicUsize::new(0);
static THREADS: [ThreadCounts<SITES_PER_THREAD>; THREAD_SLOTS] =
    [const { ThreadCounts::new() }; THREAD_SLOTS];
static THREAD_OVERFLOW: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

thread_local! {
    static THREAD_SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
}

struct Title {
    base: u64,
}

impl Title {
    fn text_rva(&self, pc: u64) -> Option<u32> {
        let rva = pc.checked_sub(self.base)?;
        (rva < u64::from(TEXT_END)).then_some(rva as u32)
    }

    /// The `SITES` index of a used guard's call, or None for any other return.
    fn site_index(&self, guard: usize, return_pc: u64) -> Option<usize> {
        if !GUARDS[guard].used {
            return None;
        }
        let rva = self.text_rva(return_pc)?.checked_sub(CALL_LEN)?;
        let index = SITES.binary_search_by_key(&rva, |s| s.0).ok()?;
        (SITES[index].1 == guard).then_some(index)
    }

    fn classify(&self, guard: usize, return_pc: u64, caller_pc: impl FnOnce() -> u64) -> Hit {
        if !GUARDS[guard].used {
            return Hit::Gap(UNUSED);
        }
        let site = self.text_rva(return_pc).and_then(|rva| rva.checked_sub(CALL_LEN));
        let Some(index) = site.and_then(|rva| SITES.binary_search_by_key(&rva, |s| s.0).ok()) else {
            return Hit::Gap(UNKNOWN);
        };
        let (_, expected_guard, frame) = SITES[index];
        if guard != expected_guard {
            return Hit::Gap(UNKNOWN);
        }
        let caller = if frame == 0 { 0 } else { self.text_rva(caller_pc()).unwrap_or(0) };
        Hit::Site(((index as u32) << CALLER_BITS) | caller)
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Hit {
    Site(u32),
    Gap(usize),
}

pub(crate) fn guard_spans() -> impl Iterator<Item = (u64, usize)> {
    GUARDS.iter().map(|g| (g.rva, g.len))
}

pub(crate) fn install(p: &mut Patcher<'_>, ranges: &[(u64, u64)], plan: Result<(), (u64, String)>) {
    let _ = TITLE.set(plan.and_then(|()| install_hooks(p, ranges)));
}

pub(crate) fn plan(image: &[u8], reserved: &[(u64, usize)]) -> Result<(), (u64, String)> {
    for g in &GUARDS {
        if crate::titlefix::overlaps_reserved((g.rva, g.len), reserved) {
            return Err((g.rva, "guard overlaps a reserved hook".into()));
        }
        let start = g.rva as usize;
        if image.get(start..start + g.span).map(crate::titlefix::fnv1a) != Some(g.hash) {
            return Err((g.rva, "guard fingerprint mismatch".into()));
        }
    }
    for (rva, guard, frame) in SITES {
        let start = rva as usize;
        let displacement = (GUARDS[guard].rva as i64 - i64::from(rva + CALL_LEN)) as i32;
        let mut expected = [0xe8; CALL_LEN as usize];
        expected[1..].copy_from_slice(&displacement.to_le_bytes());
        if image.get(start..start + expected.len()) != Some(expected.as_slice()) {
            return Err((u64::from(rva), "draw call fingerprint mismatch".into()));
        }
        let start = frame as usize;
        if frame != 0 && image.get(start..start + 4) != Some(&[0x55, 0x48, 0x89, 0xe5]) {
            return Err((u64::from(frame), "draw caller frame fingerprint mismatch".into()));
        }
    }
    Ok(())
}

fn install_hooks(p: &mut Patcher<'_>, ranges: &[(u64, u64)]) -> Result<Title, (u64, String)> {
    let hooks = if super::spotcap::requested() { spot_hook_specs() } else { hook_specs() };
    p.hook_group(ranges, &hooks)?;
    Ok(Title { base: p.base })
}

pub(crate) fn hook_specs() -> [GatedHook; GUARDS.len()] {
    std::array::from_fn(|index| {
        let g = &GUARDS[index];
        guard_hook(g.rva, g.len, index as u32, &GATE, hit)
    })
}

fn spot_hook_specs() -> [GatedHook; GUARDS.len()] {
    std::array::from_fn(|index| {
        let g = &GUARDS[index];
        guard_hook(g.rva, g.len, index as u32, super::spotcap::gate(), hit_spot)
    })
}

pub(super) fn guard_hook(
    rva: u64, len: usize, index: u32, gate: &AtomicU32,
    call: extern "sysv64" fn(*const u64, u32, u32, *const [u8; 16]) -> *const u64,
) -> GatedHook {
    GatedHook {
        rva, len, handler: GatedHandler::Arguments { call, xmm: 0, xmm_gate: 0, timing_mask: 0 },
        arg: index, gate: Some((gate as *const AtomicU32 as u64, TRAMPOLINE_MASK)), timing: None,
    }
}

pub(super) fn require_hooks() -> Result<(), &'static str> {
    match TITLE.get() {
        Some(Ok(_)) => Ok(()),
        failure => {
            if let Some(Err((rva, reason))) = failure {
                crate::warn!("NPASS DRAWSITE_GAP reason=hook_unavailable rva={rva:#x} detail={reason}");
            }
            Err("npass draw_sites hooks unavailable")
        }
    }
}

pub(super) fn arm(epoch: u64) {
    arm_in(&GATE, epoch);
}

fn arm_in(gate: &AtomicU32, epoch: u64) {
    // The census arm keeps this epoch's Spot enable, and drops any other epoch's.
    let _ = gate.fetch_update(Relaxed, Relaxed, |old| {
        let spot = if u64::from(old >> EPOCH_SHIFT) == epoch { old & SPOT_BIT } else { 0 };
        Some(((epoch as u32) << EPOCH_SHIFT) | CENSUS_BIT | spot)
    });
}

/// Stops both the census and the Spot capture.
pub(super) fn stop() {
    GATE.store(0, Relaxed);
}

/// The Spot capture's enable for `epoch`: on when `on`, else off. Called when the readers arm. Nothing else
/// changes: the census flips of this epoch stay as they are. An epoch that does not fit the gate stays off.
pub(in crate::gpu::native_pass) fn spot_gate(epoch: u64, on: bool) {
    spot_gate_in(&GATE, epoch, on);
}

fn spot_gate_in(gate: &AtomicU32, epoch: u64, on: bool) {
    if !on {
        spot_off_in(gate, epoch);
        return;
    }
    if epoch == 0 || epoch > MAX_EPOCH {
        return;
    }
    let _ = gate.fetch_update(Relaxed, Relaxed, |old| {
        let keep = if u64::from(old >> EPOCH_SHIFT) == epoch { old } else { (epoch as u32) << EPOCH_SHIFT };
        Some(keep | SPOT_BIT)
    });
}

/// The window of `epoch` ended: its Spot enable goes, and the whole gate when nothing else holds it.
pub(in crate::gpu::native_pass) fn spot_off(epoch: u64) {
    spot_off_in(&GATE, epoch);
}

fn spot_off_in(gate: &AtomicU32, epoch: u64) {
    let _ = gate.fetch_update(Relaxed, Relaxed, |old| {
        if old & SPOT_BIT == 0 || u64::from(old >> EPOCH_SHIFT) != epoch {
            return None;
        }
        let next = old & !SPOT_BIT;
        Some(if next & (CENSUS_BIT | FLIP_MASK) == 0 { 0 } else { next })
    });
}

/// A reset or a level-zero transition: both enables go.
pub(in crate::gpu::native_pass) fn spot_stop() {
    stop();
}

pub(super) fn cut(epoch: u64, sequence: u64, first: u64, last: u64) {
    advance(&GATE, epoch, sequence, first, last);
}

fn advance(gate: &AtomicU32, epoch: u64, sequence: u64, first: u64, last: u64) {
    let old = gate.load(Relaxed);
    if old & CENSUS_BIT == 0 || u64::from(old >> EPOCH_SHIFT) != epoch || last == 0 || sequence < first {
        return;
    }
    let next = if sequence < last {
        (old & !FLIP_MASK) | (sequence - first + 1) as u32
    } else if old & SPOT_BIT != 0 {
        // The census window ended; a Spot capture of the same epoch goes on.
        old & !(FLIP_MASK | CENSUS_BIT)
    } else {
        0
    };
    // A cut already in progress must not reopen a stopped or replaced arm.
    let _ = gate.compare_exchange(old, next, Relaxed, Relaxed);
}

fn entry_rsp(regs: *const u64) -> u64 {
    // Arguments trampoline in patch.rs: reserved area, then eleven pushes
    // before it saves RSP. RBP is unswizzled in the next register slot.
    unsafe { *regs.add(4) + 0x88 + 11 * 8 }
}

extern "sysv64" fn hit(regs: *const u64, guard: u32, gate: u32, _: *const [u8; 16]) -> *const u64 {
    let Some(Ok(title)) = TITLE.get() else { return std::ptr::null() };
    let guard = guard as usize;
    let census = gate & FLIP_MASK != 0;
    // Only the two guards the Spot capture reads matter when the census is off.
    if !census && !matches!(guard, 2 | 5) {
        return std::ptr::null();
    }
    let rsp = entry_rsp(regs);
    let return_pc = if GUARDS[guard].used { unsafe { *(rsp as *const u64) } } else { 0 };
    let epoch = u64::from(gate >> EPOCH_SHIFT);
    if gate & SPOT_BIT != 0 {
        use super::packet::spot;
        match title.site_index(guard, return_pc) {
            // Every register is the trampoline's saved bank, as the census reads it.
            Some(SITE_DRAW) => spot::draw(epoch, unsafe { &*regs.cast::<[u64; 16]>() }),
            Some(SITE_INDIRECT) => spot::indirect_multi(epoch),
            _ => {}
        }
    }
    if !census {
        return std::ptr::null();
    }
    let hit = title.classify(guard, return_pc, || {
        // The checked call belongs to a shared helper with a live RBP frame.
        // Keep its immediate return RVA, as E1 lists it for this first frame.
        unsafe { *((*regs.add(5) + 8) as *const u64) }
    });
    let flip = ((gate & FLIP_MASK) - 1) as usize;
    let thread = THREAD_SLOT.with(|cell| {
        let index = cell.get();
        if index != usize::MAX {
            return index;
        }
        let index = NEXT_THREAD.fetch_add(1, Relaxed);
        cell.set(index);
        index
    });
    if let Some(counts) = THREADS.get(thread) {
        counts.record(hit, epoch, flip);
    } else {
        let kind = match hit { Hit::Site(_) => DROPPED, Hit::Gap(kind) => kind };
        // Only the overflow path shares a counter. Its epoch guard prevents
        // an old handler from replacing the next window's overflow count.
        let _ = THREAD_OVERFLOW[kind].fetch_update(Relaxed, Relaxed, |old| {
            (old >> 32 <= epoch).then(|| incremented(old, epoch))
        });
    }
    std::ptr::null()
}

extern "sysv64" fn hit_spot(regs: *const u64, guard: u32, _: u32, vectors: *const [u8; 16]) -> *const u64 {
    const IMPORTS: [&str; 8] = ["DrawIndexAuto", "DrawIndex", "DrawIndexOffset", "DrawIndirect",
        "DrawIndirectMulti", "DrawIndexIndirectMulti", "DrawIndexIndirect", "DrawIndexMultiInstanced"];
    const MODIFIER: [usize; 8] = [2, 1, 1, 2, 9, 9, 2, 9];
    let i = guard as usize;
    // Spot requires a passing modifier and an AGC packet address.
    unsafe {
        if *regs.add(MODIFIER[i]) & 0xe0000000 != 0 {
            let records = if matches!(i, 4 | 5) { *regs.add(2) as u32 } else { 1 };
            super::spotcap::guard(*regs.add(7), *regs.add(5),
                *(entry_rsp(regs) as *const u64), IMPORTS[i], records);
        }
    }
    let e1 = GATE.load(Relaxed);
    if e1 & FLIP_MASK != 0 { hit(regs, guard, e1, vectors) } else { std::ptr::null() }
}

fn incremented(old: u64, epoch: u64) -> u64 {
    let count = if old >> 32 == epoch { old as u32 } else { 0 };
    (epoch << 32) | u64::from(count.saturating_add(1))
}

fn tally(word: u64, epoch: u64) -> u64 {
    if word >> 32 == epoch { u64::from(word as u32) } else { 0 }
}

struct Counts([AtomicU64; FLIPS]);

impl Counts {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; FLIPS])
    }

    fn record(&self, epoch: u64, flip: usize) {
        let cell = &self.0[flip];
        // This OS thread owns the whole row. Atomic readers only sample it.
        cell.store(incremented(cell.load(Relaxed), epoch), Relaxed);
    }

    fn sum(&self, epoch: u64, flips: usize) -> u64 {
        self.0[..flips].iter().map(|n| tally(n.load(Relaxed), epoch)).sum()
    }
}

struct Row {
    key: AtomicU64,
    counts: Counts,
}

#[repr(align(64))]
struct ThreadCounts<const N: usize> {
    sites: [Row; N],
    gaps: [Counts; 3],
}

impl<const N: usize> ThreadCounts<N> {
    const fn new() -> Self {
        Self {
            sites: [const { Row { key: AtomicU64::new(0), counts: Counts::new() } }; N],
            gaps: [const { Counts::new() }; 3],
        }
    }

    fn record(&self, hit: Hit, epoch: u64, flip: usize) {
        let key = match hit {
            Hit::Site(key) => key,
            Hit::Gap(kind) => {
                self.gaps[kind].record(epoch, flip);
                return;
            }
        };
        let tag = (epoch << 32) | u64::from(key);
        let start = (key.wrapping_mul(0x9e37_79b9) >> 16) as usize % N;
        for offset in 0..N {
            let row = &self.sites[(start + offset) % N];
            let old = row.key.load(Relaxed);
            if old == tag {
                row.counts.record(epoch, flip);
                return;
            }
            if old >> 32 != epoch {
                row.key.store(tag, Relaxed);
                row.counts.record(epoch, flip);
                return;
            }
        }
        self.gaps[DROPPED].record(epoch, flip);
    }
}

pub(super) fn render(label: &str, epoch: u64, flips: usize, out: &mut String) {
    let threads = NEXT_THREAD.load(Relaxed).min(THREAD_SLOTS);
    let overflow = std::array::from_fn(|i| tally(THREAD_OVERFLOW[i].load(Relaxed), epoch));
    render_counts(label, epoch, flips, &THREADS[..threads], overflow, out);
}

fn render_counts<const N: usize>(
    label: &str, epoch: u64, flips: usize, banks: &[ThreadCounts<N>],
    overflow: [u64; 3], out: &mut String,
) {
    let mut sites = BTreeMap::<u32, (u64, u64)>::new();
    let mut gaps = overflow;
    let mut seen = [false; SITES.len()];
    for bank in banks {
        for row in &bank.sites {
            let tag = row.key.load(Relaxed);
            if tag >> 32 != epoch { continue }
            let count = row.counts.sum(epoch, flips);
            if count == 0 { continue }
            let key = tag as u32;
            seen[(key >> CALLER_BITS) as usize] = true;
            let entry = sites.entry(key).or_default();
            entry.0 += count;
            entry.1 += 1;
        }
        for (total, bank_count) in gaps.iter_mut().zip(&bank.gaps) {
            *total += bank_count.sum(epoch, flips);
        }
    }
    for (index, hit) in seen.into_iter().enumerate() {
        if !hit {
            sites.insert((index as u32) << CALLER_BITS, (0, 0));
        }
    }
    let [unknown_site, unused_guard_hits, dropped_sites] = gaps;
    let mut total = unknown_site + unused_guard_hits + dropped_sites;
    for (key, (draws, threads)) in sites {
        let (site, guard_index, _) = SITES[(key >> CALLER_BITS) as usize];
        let guard = GUARDS[guard_index].rva;
        let caller = match key & CALLER_MASK { 0 => "-".to_owned(), rva => format!("{rva:#x}") };
        let per_flip = draws as f64 / flips as f64;
        let _ = writeln!(out, "NPASS DRAWSITE label={label} guard={guard:#x} site={site:#x} caller={caller} draws={draws} per_flip={per_flip:.3} threads={threads}");
        total += draws;
    }
    let per_flip = total as f64 / flips as f64;
    let _ = writeln!(out, "NPASS DRAWSITE_TOTAL label={label} draws={total} per_flip={per_flip:.3} unknown_site={unknown_site} unused_guard_hits={unused_guard_hits}");
    let dropped = dropped_sites + overflow[UNKNOWN] + overflow[UNUSED];
    if dropped != 0 {
        let _ = writeln!(out, "NPASS DRAWSITE_GAP label={label} dropped={dropped}");
    }
}

// ---------------------------------------------------------------------------------------------
// The title site token (owner G488). Diagnostic, off by default: `DS_LIVE_REFUSAL_CENSUS=1`.
// ---------------------------------------------------------------------------------------------
//
// Which of the 16 title draw sites called an AGC draw import. With the census on, `agc_cmd::register` enters the eight draw imports through
// small wrappers that hand `token_enter` the import's return address and its guard index. The title's guard tail-jumps to the import, so the
// return address is the site's (`SITES` plus `CALL_LEN`): a binary search finds the entry, with no caller walk, and its index is kept in a
// thread local. The import then writes its packet and binds the packet's address to that site (`token_bind`). The live draw hook asks for the
// packet when the draw's outcome is known (`token_outcome`): recorded, accepted with no call, or refused by name; `token_rows` prints them per
// site on the status. With the census off nothing here runs: the imports are the originals and `token_on` is false.
// It is a diagnosis of the title build (the site table is its fingerprint, as the rest of this file), and it goes after the first picture.
// Default on in shipping would be work in the frame path a PC engine does not need: NOT NATIVE.

/// No import entry is pending on this thread.
const NO_SITE: u32 = u32::MAX;
/// An import was entered through a wrapper whose return address is no title site.
const UNMATCHED_SITE: u32 = u32::MAX - 1;
/// Packets the token remembers (the oldest are all dropped past it: the packet addresses are reused every frame).
const BOUND_PACKETS: usize = 1 << 16;
/// Refusal names one site row keeps.
const SITE_REFUSALS: usize = 8;
/// The report rows after the 16 sites: draws the wrappers could not name, and draws no wrapper bound.
const UNMATCHED_ROW: usize = SITES.len();
const UNBOUND_ROW: usize = SITES.len() + 1;

static TOKEN_ON: AtomicBool = AtomicBool::new(false);
static TOKEN_BASE: AtomicU64 = AtomicU64::new(0);
static TOKENS: parking_lot::Mutex<Option<Tokens>> = parking_lot::Mutex::new(None);

thread_local! {
    /// What the last draw import entered on this thread noted: a `SITES` index, `UNMATCHED_SITE`, or `NO_SITE`.
    static TOKEN_SITE: Cell<u32> = const { Cell::new(NO_SITE) };
}

/// How a draw ended, for the site's row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SiteOutcome {
    /// The draw recorded at least one Vulkan draw call.
    Recorded,
    /// The lane accepted it and it recorded no call.
    NoCall,
    /// The draw was refused or skipped, by this name.
    Refused(&'static str),
}

#[derive(Default)]
struct SiteRow {
    recorded: u64,
    no_call: u64,
    refused: u64,
    refusals: Vec<(&'static str, u64)>,
}

impl SiteRow {
    fn total(&self) -> u64 {
        self.recorded.saturating_add(self.no_call).saturating_add(self.refused)
    }

    fn note(&mut self, outcome: SiteOutcome) {
        match outcome {
            SiteOutcome::Recorded => self.recorded = self.recorded.saturating_add(1),
            SiteOutcome::NoCall => self.no_call = self.no_call.saturating_add(1),
            SiteOutcome::Refused(name) => {
                self.refused = self.refused.saturating_add(1);
                let room = self.refusals.len() < SITE_REFUSALS;
                match self.refusals.iter_mut().find(|(known, _)| *known == name) {
                    Some((_, count)) => *count = count.saturating_add(1),
                    None if room => self.refusals.push((name, 1)),
                    // (A name past the cap is in `refused` and in no list.)
                    None => {}
                }
            }
        }
    }
}

struct Tokens {
    /// The row each packet address was bound to by its import (a `SITES` index, or `UNMATCHED_ROW`).
    packets: HashMap<u64, u8>,
    rows: Vec<SiteRow>,
}

impl Tokens {
    fn new() -> Self {
        Self { packets: HashMap::new(), rows: (0..SITES.len() + 2).map(|_| SiteRow::default()).collect() }
    }

    fn bind(&mut self, packet: u64, site: u32) {
        if self.packets.len() >= BOUND_PACKETS {
            self.packets.clear();
        }
        let row = if (site as usize) < SITES.len() { site as usize } else { UNMATCHED_ROW };
        self.packets.insert(packet, row as u8);
    }

    fn outcome(&mut self, packet: u64, outcome: SiteOutcome) {
        let row = self.packets.get(&packet).map_or(UNBOUND_ROW, |&row| usize::from(row));
        self.rows[row].note(outcome);
    }

    /// `NFRAME LIVE sites site=<call rva> guard=<guard rva> recorded=<n> refused=<n> no_call=<n> refusals=<name=n,...>` for each site that
    /// drew, then one with `site=all`. `site=unmatched`: the wrapper could not name the site; `site=unbound`: no wrapper bound the packet.
    fn render(&self) -> Vec<String> {
        let mut rows = Vec::new();
        let (mut recorded, mut no_call, mut refused) = (0u64, 0u64, 0u64);
        for (index, row) in self.rows.iter().enumerate() {
            if row.total() == 0 {
                continue;
            }
            recorded = recorded.saturating_add(row.recorded);
            no_call = no_call.saturating_add(row.no_call);
            refused = refused.saturating_add(row.refused);
            let site = match index {
                UNMATCHED_ROW => "unmatched".to_owned(),
                UNBOUND_ROW => "unbound".to_owned(),
                index => format!("{:#x} guard={:#x}", SITES[index].0, GUARDS[SITES[index].1].rva),
            };
            let mut names = row.refusals.clone();
            names.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            let names = if names.is_empty() {
                "-".to_owned()
            } else {
                names.iter().map(|(name, count)| format!("{name}={count}")).collect::<Vec<_>>().join(",")
            };
            rows.push(format!(
                "NFRAME LIVE sites site={site} recorded={} refused={} no_call={} refusals={names}",
                row.recorded, row.refused, row.no_call
            ));
        }
        if !rows.is_empty() {
            rows.insert(0, format!("NFRAME LIVE sites site=all recorded={recorded} refused={refused} no_call={no_call}"));
        }
        rows
    }
}

/// The `SITES` index of the title call that made the draw import `guard` return to `return_pc`, for a title at `base`: the call is the
/// guard's own (`Title::site_index`), which tail-jumps to the import.
fn site_of(base: u64, guard: usize, return_pc: u64) -> Option<usize> {
    if guard >= GUARDS.len() {
        return None;
    }
    Title { base }.site_index(guard, return_pc)
}

/// The title's base: the one the hooks were installed at, else the loaded main module's.
fn token_base() -> Option<u64> {
    let known = TOKEN_BASE.load(Relaxed);
    if known != 0 {
        return Some(known);
    }
    let base = match TITLE.get() {
        Some(Ok(title)) => title.base,
        _ => crate::loader::main_module()?.base,
    };
    TOKEN_BASE.store(base, Relaxed);
    Some(base)
}

/// Arms the token (`agc_cmd::register`, `DS_LIVE_REFUSAL_CENSUS=1`): the draw imports bind their packets from now on.
pub(crate) fn token_arm() {
    TOKEN_ON.store(true, Relaxed);
}

/// Whether the token is armed: one relaxed load in each draw import.
#[inline(always)]
pub(crate) fn token_on() -> bool {
    TOKEN_ON.load(Relaxed)
}

fn enter_with(base: Option<u64>, return_pc: u64, guard: usize) {
    let site = base.and_then(|base| site_of(base, guard, return_pc));
    TOKEN_SITE.set(site.map_or(UNMATCHED_SITE, |index| index as u32));
}

/// A draw import was entered (`agc_cmd`'s wrappers, which pass the return address at its entry and the import's guard index): note the site.
/// Runs on the title's stack: a binary search over 16 entries and one thread-local store, no allocation.
pub(crate) extern "sysv64" fn token_enter(return_pc: u64, guard: u32) {
    enter_with(token_base(), return_pc, guard as usize);
}

/// The import wrote the packet at `packet`: bind it to the site its entry noted (taken: one entry binds one packet).
pub(crate) fn token_bind(packet: u64) {
    let site = TOKEN_SITE.replace(NO_SITE);
    if packet == 0 || site == NO_SITE {
        return;
    }
    TOKENS.lock().get_or_insert_with(Tokens::new).bind(packet, site);
}

/// The draw of the packet at `packet` ended as `outcome`: counted at the packet's site.
pub(crate) fn token_outcome(packet: u64, outcome: SiteOutcome) {
    TOKENS.lock().get_or_insert_with(Tokens::new).outcome(packet, outcome);
}

/// The status rows of the token (`Tokens::render`); empty while no draw ended.
pub(crate) fn token_rows() -> Vec<String> {
    TOKENS.lock().as_ref().map_or_else(Vec::new, Tokens::render)
}

/// What the last draw import entered on this thread noted, taken: None when none is pending, `Some(None)` when it could not name the site.
#[cfg(test)]
pub(crate) fn token_pending() -> Option<Option<usize>> {
    match TOKEN_SITE.replace(NO_SITE) {
        NO_SITE => None,
        UNMATCHED_SITE => Some(None),
        index => Some(Some(index as usize)),
    }
}

// ---------------------------------------------------------------------------------------------
// The title dispatch site token (owner G488, row R21). Diagnostic, off by default: `DS_LIVE_REFUSAL_CENSUS=1`.
// ---------------------------------------------------------------------------------------------
//
// The same idea for the three AGC dispatch imports (`sceAgcCbDispatch`, `sceAgcDcbDispatchIndirect`, `sceAgcAcbDispatchIndirect`): the title
// calls each through a guard (eboot +0x1d0a900, +0x1d0b040, +0x1d0ab80: 259, 40 and 36 call sites) that tail-jumps to the import, so the
// return address at the import's entry is the title's call to the guard, as for the draws. There are 335 sites, so no table of them is kept:
// the entry reads the five bytes before its return address (`e8` and a 32-bit displacement) and keeps the call's own address and its target.
// A target that is the import's guard is a direct call. Any other target is a small title function that tail-jumps to the guard (the Bink
// decode has three of them, +0x981560, +0x981710 and +0x981870, which jump to the CbDispatch guard at +0x9816f5, +0x98185a and +0x9819b1), and
// the site named is the call to that function. The packet the import writes is bound to the key (`dispatch_bind`); the live dispatch hook
// reports the outcome by the packet (`dispatch_outcome`); `dispatch_rows` prints a row per key, at most `DISPATCH_ROWS`, the rest in one `other`.
// With the census off none of it runs. It is a diagnosis of the title build (the guard addresses are its fingerprint) and goes after the
// first picture. Default on in shipping would be work in the frame path a PC engine does not need: NOT NATIVE.

/// The dispatch guards' RVAs, by import index: CbDispatch, DcbDispatchIndirect, AcbDispatchIndirect.
const DISPATCH_GUARDS: [u32; 3] = [0x1d0a900, 0x1d0b040, 0x1d0ab80];
const DISPATCH_IMPORTS: [&str; 3] = ["CbDispatch", "DcbDispatchIndirect", "AcbDispatchIndirect"];
/// The text of the title's Bink manager (`PS5BinkManager`: its dispatches are at +0x97d2c9 to +0x9819b1): a mark on the row, not a filter.
const BINK_TEXT: std::ops::Range<u32> = 0x97d000..0x982000;
/// Distinct keys the token keeps rows for (a key past it is counted in the `other` row).
const DISPATCH_ROWS: usize = 64;
/// Bytes of the call instruction before a return address: `e8` and a 32-bit displacement.
const CALL_BYTES: u32 = CALL_LEN;
/// A return address that is no place in the title's text, or that has no call before it.
const NO_RVA: u32 = u32::MAX;

/// Which call made a dispatch import run: the import (an index of `DISPATCH_GUARDS`), the RVA of the call instruction (`NO_RVA` when the
/// return address is outside the title's text), and the RVA the call targets (0 when the five bytes are no `e8` call or point outside the text).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DispatchKey {
    import: u8,
    call: u32,
    target: u32,
}

impl DispatchKey {
    const fn unnamed(import: usize) -> Self {
        Self { import: import as u8, call: NO_RVA, target: 0 }
    }
}

/// The key of the call that made import `import` return to `return_pc`, for a title at `base`. `bytes` reads the five bytes at an address of
/// the title's text (it is asked only for an address inside it).
fn dispatch_key(base: u64, import: usize, return_pc: u64, bytes: impl FnOnce(u64) -> Option<[u8; 5]>) -> DispatchKey {
    if import >= DISPATCH_GUARDS.len() {
        return DispatchKey::unnamed(0);
    }
    let Some(rva) = return_pc.checked_sub(base).filter(|rva| *rva < u64::from(TEXT_END)) else {
        return DispatchKey::unnamed(import);
    };
    let Some(call) = (rva as u32).checked_sub(CALL_BYTES) else {
        return DispatchKey::unnamed(import);
    };
    let target = match bytes(base + u64::from(call)) {
        Some([0xe8, a, b, c, d]) => {
            let displacement = i64::from(i32::from_le_bytes([a, b, c, d]));
            u32::try_from(i64::from(call + CALL_BYTES) + displacement).ok().filter(|rva| *rva < TEXT_END).unwrap_or(0)
        }
        _ => 0,
    };
    DispatchKey { import: import as u8, call, target }
}

#[derive(Default)]
struct DispatchTokens {
    /// The key each packet address was bound to by its import (the oldest are all dropped past `BOUND_PACKETS`: the addresses are reused).
    packets: HashMap<u64, DispatchKey>,
    rows: BTreeMap<DispatchKey, SiteRow>,
    /// Calls whose key arrived after `DISPATCH_ROWS` keys were held.
    other: SiteRow,
}

impl DispatchTokens {
    fn bind(&mut self, packet: u64, key: DispatchKey) {
        if self.packets.len() >= BOUND_PACKETS {
            self.packets.clear();
        }
        self.packets.insert(packet, key);
    }

    /// `Recorded` is a dispatch that ran, `Refused(name)` one that was refused or skipped by that name (`NoCall` is not used by a dispatch).
    fn outcome(&mut self, packet: u64, outcome: SiteOutcome) {
        let key = self.packets.get(&packet).copied().unwrap_or(DispatchKey::unnamed(0));
        if self.rows.contains_key(&key) || self.rows.len() < DISPATCH_ROWS {
            self.rows.entry(key).or_default().note(outcome);
        } else {
            self.other.note(outcome);
        }
    }

    /// `NFRAME LIVE dispatch_sites site=all ran=<n> refused=<n>`, then for each key `NFRAME LIVE dispatch_sites import=<name> site=<call rva>
    /// direct|via=<function rva> bink=<0|1> ran=<n> refused=<n> refusals=<name=n,...>`. `site=unnamed`: the return was no call of the title's
    /// text, or no wrapper bound the packet (the first import's row). `site=other`: keys past the cap. Empty while no dispatch ended.
    fn render(&self) -> Vec<String> {
        let (mut ran, mut refused) = (0u64, 0u64);
        let mut rows = Vec::new();
        let mut line = |text: String, row: &SiteRow| {
            ran = ran.saturating_add(row.recorded);
            refused = refused.saturating_add(row.refused);
            let mut names = row.refusals.clone();
            names.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            let names = if names.is_empty() {
                "-".to_owned()
            } else {
                names.iter().map(|(name, count)| format!("{name}={count}")).collect::<Vec<_>>().join(",")
            };
            rows.push(format!("NFRAME LIVE dispatch_sites {text} ran={} refused={} refusals={names}", row.recorded, row.refused));
        };
        for (key, row) in &self.rows {
            if row.total() == 0 {
                continue;
            }
            let import = DISPATCH_IMPORTS[usize::from(key.import).min(DISPATCH_IMPORTS.len() - 1)];
            let text = if key.call == NO_RVA {
                format!("import={import} site=unnamed")
            } else {
                let how = match key.target {
                    0 => "target=none".to_owned(),
                    target if target == DISPATCH_GUARDS[usize::from(key.import).min(DISPATCH_GUARDS.len() - 1)] => "direct".to_owned(),
                    target => format!("via={target:#x}"),
                };
                format!("import={import} site={:#x} {how} bink={}", key.call, u8::from(BINK_TEXT.contains(&key.call)))
            };
            line(text, row);
        }
        if self.other.total() != 0 {
            line("site=other".to_owned(), &self.other);
        }
        if !rows.is_empty() {
            rows.insert(0, format!("NFRAME LIVE dispatch_sites site=all ran={ran} refused={refused}"));
        }
        rows
    }
}

static DISPATCH_TOKENS: parking_lot::Mutex<Option<DispatchTokens>> = parking_lot::Mutex::new(None);

thread_local! {
    /// What the last dispatch import entered on this thread noted (taken by `dispatch_bind`).
    static DISPATCH_PENDING: Cell<Option<DispatchKey>> = const { Cell::new(None) };
}

/// A dispatch import was entered (`agc_cmd`'s dispatch wrappers: the return address at its entry and the import's index): note the call.
/// Runs on the title's stack: one five-byte read of the title's text and a thread-local store, no allocation.
pub(crate) extern "sysv64" fn dispatch_enter(return_pc: u64, import: u32) {
    let key = match token_base() {
        // SAFETY: `dispatch_key` asks only for the five bytes before a return address inside the title's text, which is mapped for the whole run.
        Some(base) => dispatch_key(base, import as usize, return_pc, |at| Some(unsafe { std::ptr::read_unaligned(at as *const [u8; 5]) })),
        None => DispatchKey::unnamed(import as usize),
    };
    DISPATCH_PENDING.set(Some(key));
}

/// The import wrote the packet at `packet`: bind it to the call its entry noted (taken: one entry binds one packet).
pub(crate) fn dispatch_bind(packet: u64) {
    let Some(key) = DISPATCH_PENDING.take() else { return };
    if packet == 0 {
        return;
    }
    DISPATCH_TOKENS.lock().get_or_insert_with(Default::default).bind(packet, key);
}

/// The dispatch of the packet at `packet` ended as `outcome`: counted at the packet's call.
pub(crate) fn dispatch_outcome(packet: u64, outcome: SiteOutcome) {
    DISPATCH_TOKENS.lock().get_or_insert_with(Default::default).outcome(packet, outcome);
}

/// The status rows of the dispatch token (`DispatchTokens::render`); empty while no dispatch ended.
pub(crate) fn dispatch_rows() -> Vec<String> {
    DISPATCH_TOKENS.lock().as_ref().map_or_else(Vec::new, DispatchTokens::render)
}

/// What the last dispatch import entered on this thread noted, taken: (import, call rva, target rva).
#[cfg(test)]
pub(crate) fn dispatch_pending() -> Option<(usize, u32, u32)> {
    DISPATCH_PENDING.take().map(|key| (usize::from(key.import), key.call, key.target))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_sixteen_sites_use_the_expected_guard_and_frame_policy() {
        let title = Title { base: 0x1000_0000 };
        let caller_rva = 0x9a755b;
        let mut calls_for_shared_helpers = 0;
        for (index, (rva, guard, frame)) in SITES.into_iter().enumerate() {
            let return_pc = title.base + u64::from(rva + CALL_LEN);
            let caller = if frame == 0 { 0 } else { caller_rva };
            assert_eq!(title.classify(guard, return_pc, || {
                calls_for_shared_helpers += 1;
                title.base + u64::from(caller_rva)
            }), Hit::Site(((index as u32) << CALLER_BITS) | caller));
            assert_eq!(title.classify((guard + 1) % GUARDS.len(), return_pc, || panic!()),
                Hit::Gap(if GUARDS[(guard + 1) % GUARDS.len()].used { UNKNOWN } else { UNUSED }));
        }
        assert_eq!(calls_for_shared_helpers, 10);
        assert_eq!(title.classify(0, title.base + 4, || panic!()), Hit::Gap(UNKNOWN));
        assert_eq!(title.classify(0, title.base + u64::from(TEXT_END), || panic!()), Hit::Gap(UNKNOWN));
        for guard in [1, 4, 7] {
            assert_eq!(title.classify(guard, 0, || panic!()), Hit::Gap(UNUSED));
        }
        assert_eq!(title.classify(2, title.base + 0x914411, || 0), Hit::Site(1 << CALLER_BITS));
    }

    #[test]
    fn gate_opens_only_between_scored_flip_boundaries() {
        let epoch = 3;
        let pending = ((epoch as u32) << EPOCH_SHIFT) | CENSUS_BIT;
        let gate = AtomicU32::new(pending);
        advance(&gate, epoch, 10, 10, 0);
        advance(&gate, epoch, 9, 10, 138);
        advance(&gate, epoch - 1, 10, 10, 138);
        assert_eq!(gate.load(Relaxed), pending);
        advance(&gate, epoch, 10, 10, 138);
        assert_eq!(gate.load(Relaxed), pending | 1);
        advance(&gate, epoch, 137, 10, 138);
        assert_eq!(gate.load(Relaxed), pending | 128);
        advance(&gate, epoch, 138, 10, 138);
        advance(&gate, epoch, 10, 10, 138);
        assert_eq!(gate.load(Relaxed), 0);
    }

    #[test]
    fn spot_sites_are_the_draw_call_and_the_indirect_multi_call() {
        let title = Title { base: 0x1000_0000 };
        assert_eq!((SITES[SITE_DRAW].0, SITES[SITE_DRAW].1), (0x91440c, 2));
        assert_eq!((SITES[SITE_INDIRECT].0, SITES[SITE_INDIRECT].1), (0xa2a20a, 5));
        let at = |rva: u32| title.base + u64::from(rva);
        assert_eq!(title.site_index(2, at(0x914411)), Some(SITE_DRAW));
        assert_eq!(title.site_index(5, at(0xa2a20f)), Some(SITE_INDIRECT));
        // The other guard-2 calls, a wrong guard, an unused guard and a return outside the text are no Spot site.
        assert_eq!(title.site_index(2, at(0x9144eb)), Some(2));
        assert_eq!(title.site_index(3, at(0x914411)), None);
        assert_eq!(title.site_index(1, at(0x914411)), None);
        assert_eq!(title.site_index(2, at(0x914412)), None);
        assert_eq!(title.site_index(2, title.base + u64::from(TEXT_END) + 0x914411), None);
        assert_eq!(title.site_index(2, 0), None);
    }

    #[test]
    fn spot_enable_is_separate_from_the_census_flips() {
        let epoch = 5;
        let tag = (epoch as u32) << EPOCH_SHIFT;
        let gate = AtomicU32::new(0);
        // Off: no word, so the trampoline never calls.
        assert_eq!(gate.load(Relaxed) & TRAMPOLINE_MASK, 0);
        // Spot alone: the trampoline calls, the census has no flip and no arm for a cut to continue.
        spot_gate_in(&gate, epoch, true);
        assert_eq!(gate.load(Relaxed), tag | SPOT_BIT);
        advance(&gate, epoch, 10, 10, 138);
        assert_eq!(gate.load(Relaxed), tag | SPOT_BIT);
        assert_eq!(gate.load(Relaxed) & FLIP_MASK, 0);
        // The census arm of the same epoch keeps the Spot enable, and a cut then adds flips.
        arm_in(&gate, epoch);
        assert_eq!(gate.load(Relaxed), tag | CENSUS_BIT | SPOT_BIT);
        advance(&gate, epoch, 10, 10, 138);
        assert_eq!(gate.load(Relaxed), tag | CENSUS_BIT | SPOT_BIT | 1);
        // The census window ends, the Spot capture goes on.
        advance(&gate, epoch, 138, 10, 138);
        assert_eq!(gate.load(Relaxed), tag | SPOT_BIT);
        // The Spot end clears only its own epoch.
        spot_off_in(&gate, epoch + 1);
        assert_eq!(gate.load(Relaxed), tag | SPOT_BIT);
        spot_off_in(&gate, epoch);
        assert_eq!(gate.load(Relaxed), 0);
        // Census armed, Spot on then off: the census arm stays.
        arm_in(&gate, epoch);
        spot_gate_in(&gate, epoch, true);
        spot_gate_in(&gate, epoch, false);
        assert_eq!(gate.load(Relaxed), tag | CENSUS_BIT);
        // A census arm of a later epoch drops the old Spot enable.
        spot_gate_in(&gate, epoch, true);
        arm_in(&gate, epoch + 1);
        assert_eq!(gate.load(Relaxed), ((epoch as u32 + 1) << EPOCH_SHIFT) | CENSUS_BIT);
        // An epoch that does not fit stays off.
        let gate = AtomicU32::new(0);
        spot_gate_in(&gate, MAX_EPOCH + 1, true);
        spot_gate_in(&gate, 0, true);
        assert_eq!(gate.load(Relaxed), 0);
        spot_gate_in(&gate, MAX_EPOCH, true);
        assert_eq!(gate.load(Relaxed), (MAX_EPOCH as u32) << EPOCH_SHIFT | SPOT_BIT);
    }

    #[test]
    fn reports_per_flip_and_thread_counts_with_distinct_callers_and_drops() {
        let banks = [ThreadCounts::<2>::new(), ThreadCounts::<2>::new()];
        let epoch = 4;
        let a = Hit::Site((1 << CALLER_BITS) | 0x9a755b);
        let b = Hit::Site((1 << CALLER_BITS) | 0xa25e9d);
        banks[0].record(a, epoch - 1, 0);
        banks[0].record(a, epoch, 0);
        banks[0].record(a, epoch, 0);
        banks[0].record(a, epoch, 1);
        banks[0].record(b, epoch, 0);
        banks[0].record(Hit::Site(0), epoch, 1); // Caller table is full.
        banks[0].record(Hit::Gap(UNKNOWN), epoch, 1);
        banks[1].record(a, epoch, 1);
        banks[1].record(a, epoch, 2); // Outside the two reported flips.
        banks[1].record(Hit::Gap(UNUSED), epoch, 1);
        let mut out = String::new();
        render_counts("E1", epoch, 2, &banks, [0, 0, 1], &mut out);
        assert!(out.contains("NPASS DRAWSITE label=E1 guard=0x1d0b070 site=0x91440c caller=0x9a755b draws=4 per_flip=2.000 threads=2\n"));
        assert!(out.contains("NPASS DRAWSITE label=E1 guard=0x1d0b070 site=0x91440c caller=0xa25e9d draws=1 per_flip=0.500 threads=1\n"));
        assert!(out.contains("NPASS DRAWSITE label=E1 guard=0x1d0b050 site=0x913c7d caller=- draws=0 per_flip=0.000 threads=0\n"));
        assert!(out.ends_with("NPASS DRAWSITE_TOTAL label=E1 draws=9 per_flip=4.500 unknown_site=1 unused_guard_hits=1\nNPASS DRAWSITE_GAP label=E1 dropped=2\n"));
        out.clear();
        render_counts("E1", epoch + 1, 2, &banks, [0; 3], &mut out);
        assert!(out.ends_with("NPASS DRAWSITE_TOTAL label=E1 draws=0 per_flip=0.000 unknown_site=0 unused_guard_hits=0\n"));
    }

    #[test]
    fn guard_entry_replays_the_test_with_the_original_stack_and_argument() {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        static TEST_GATE: AtomicU32 = AtomicU32::new(0);
        static BASE: AtomicU64 = AtomicU64::new(0);
        static HITS: AtomicU32 = AtomicU32::new(0);
        static VERIFIED: AtomicU32 = AtomicU32::new(0);
        extern "sysv64" fn check(regs: *const u64, index: u32, gate: u32, _: *const [u8; 16]) -> *const u64 {
            let base = BASE.load(Relaxed);
            let (site, caller, argument) = unsafe {
                (*(entry_rsp(regs) as *const u64), *((*regs.add(5) + 8) as *const u64), *regs.add(2) as u32)
            };
            HITS.fetch_add(1, Relaxed);
            if index == 3 && gate == 0x101 && site == base + 25 && caller == base + 5 && argument == 0xe000_0000 {
                VERIFIED.fetch_add(1, Relaxed);
            }
            std::ptr::null()
        }

        struct Code(*mut core::ffi::c_void);
        impl Drop for Code {
            fn drop(&mut self) {
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
            }
        }
        let code = Code(unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) });
        assert!(!code.0.is_null());
        let base = code.0 as u64;
        BASE.store(base, Relaxed);
        let memory = unsafe { std::slice::from_raw_parts_mut(code.0.cast::<u8>(), 4096) };
        let (image, tramp) = memory.split_at_mut(64);
        let guard = [0xf7, 0xc2, 0, 0, 0, 0xe0, 0x75, 3, 0x31, 0xc0, 0xc3, 0xb8, 7, 0, 0, 0, 0xc3];
        image[..6].copy_from_slice(&[0xe8, 11, 0, 0, 0, 0xc3]);
        image[16..27].copy_from_slice(&[0x55, 0x48, 0x89, 0xe5, 0xe8, 7, 0, 0, 0, 0x5d, 0xc3]);
        image[32..49].copy_from_slice(&guard);
        let mut patcher = Patcher { image, base, tls_slot_disp: 0, tramp_base: base + 64, tramp, tramp_used: 0, hook_allocator: None, native_arena: None };
        let run: extern "sysv64" fn(u64, u64, u32) -> u32 = unsafe { std::mem::transmute(code.0) };

        patcher.hook_group(&[(32, 49)], &[guard_hook(32, 6, 3, &TEST_GATE, check)]).unwrap();
        assert_eq!(unsafe { FlushInstructionCache(GetCurrentProcess(), code.0, 4096) }, 1);
        assert_eq!(run(0, 0, 0), 0);
        assert_eq!(run(0, 0, 0xe000_0000), 7);
        assert_eq!(HITS.load(Relaxed), 0);
        TEST_GATE.store(0x101, Relaxed);
        assert_eq!(run(0, 0, 0), 0);
        assert_eq!(run(0, 0, 0xe000_0000), 7);
        assert_eq!(HITS.load(Relaxed), 2);
        assert_eq!(VERIFIED.load(Relaxed), 1);

        patcher.image[32..49].copy_from_slice(&guard);
        assert_eq!(unsafe { FlushInstructionCache(GetCurrentProcess(), code.0, 4096) }, 1);
        assert_eq!(run(0, 0, 0xe000_0000), 7);
        assert_eq!(HITS.load(Relaxed), 2);
    }

    #[test]
    fn draw_site_token_names_the_title_site_from_the_return_address_with_no_caller_walk() {
        let base = 0x1000_0000;
        for (index, (rva, guard, _)) in SITES.into_iter().enumerate() {
            // The guard tail-jumps to the import: the return address at the import's entry is the guard call's return.
            assert_eq!(site_of(base, guard, base + u64::from(rva + CALL_LEN)), Some(index), "site {rva:#x}");
        }
        // Another guard's import, a return that is no call of the table, none, and one past the text name no site.
        assert_eq!(site_of(base, 3, base + 0x914411), None);
        assert_eq!(site_of(base, 2, base + 0x914412), None);
        assert_eq!(site_of(base, 0, 0), None);
        assert_eq!(site_of(base, GUARDS.len(), base + 0x914411), None);
        assert_eq!(site_of(base, 2, base + u64::from(TEXT_END) + 0x914411), None);
        // The unused guards (no title site calls them) name none either.
        for guard in [1, 4, 7] {
            assert_eq!(site_of(base, guard, base + 0x914411), None);
        }
    }

    #[test]
    fn draw_site_token_entry_notes_the_site_once_and_an_unknown_return_as_unnamed() {
        let base = 0x1000_0000;
        enter_with(Some(base), base + 0x914411, 2);
        assert_eq!(token_pending(), Some(Some(1)));
        assert_eq!(token_pending(), None, "the pending site is taken");
        // A return that is no site, and a title whose base is not known: entered, not named.
        enter_with(Some(base), base + 0x914412, 2);
        assert_eq!(token_pending(), Some(None));
        enter_with(None, base + 0x914411, 2);
        assert_eq!(token_pending(), Some(None));
        // A bind with no packet binds nothing and still takes what was pending.
        enter_with(Some(base), base + 0x914411, 2);
        token_bind(0);
        assert_eq!(token_pending(), None);
        // With no entry pending (an import entered another way) a packet is bound to nothing.
        token_bind(0x5000);
        assert!(!TOKENS.lock().as_ref().is_some_and(|tokens| tokens.packets.contains_key(&0x5000)));
    }

    #[test]
    fn draw_site_outcomes_count_per_site_with_the_refusal_names_and_unbound_draws_apart() {
        let mut tokens = Tokens::new();
        assert!(tokens.render().is_empty(), "no draw ended: no row");
        // Site 1 is the DrawIndexOffset call at 0x91440c, site 0 the DrawIndexAuto call at 0x913c7d.
        tokens.bind(0x5000, 1);
        tokens.bind(0x5100, 0);
        tokens.bind(0x5200, UNMATCHED_SITE);
        tokens.outcome(0x5000, SiteOutcome::Recorded);
        tokens.outcome(0x5000, SiteOutcome::Recorded);
        tokens.outcome(0x5000, SiteOutcome::Refused("texture_format_unmapped"));
        tokens.outcome(0x5000, SiteOutcome::Refused("blend_unsupported"));
        tokens.outcome(0x5000, SiteOutcome::Refused("texture_format_unmapped"));
        tokens.outcome(0x5100, SiteOutcome::NoCall);
        tokens.outcome(0x5200, SiteOutcome::Recorded);
        tokens.outcome(0x9999, SiteOutcome::Refused("blend_unsupported"));
        let rows = tokens.render();
        assert_eq!(rows[0], "NFRAME LIVE sites site=all recorded=3 refused=4 no_call=1");
        let has = |text: &str| assert!(rows.iter().any(|row| row == text), "{text}\n{rows:#?}");
        has("NFRAME LIVE sites site=0x91440c guard=0x1d0b070 recorded=2 refused=3 no_call=0 refusals=texture_format_unmapped=2,blend_unsupported=1");
        has("NFRAME LIVE sites site=0x913c7d guard=0x1d0b050 recorded=0 refused=0 no_call=1 refusals=-");
        has("NFRAME LIVE sites site=unmatched recorded=1 refused=0 no_call=0 refusals=-");
        has("NFRAME LIVE sites site=unbound recorded=0 refused=1 no_call=0 refusals=blend_unsupported=1");
        assert_eq!(rows.len(), 5);
        // A packet bound again (the buffer is reused) takes the new site.
        tokens.bind(0x5000, 0);
        tokens.outcome(0x5000, SiteOutcome::Recorded);
        assert!(tokens.render().iter().any(|row| row.contains("site=0x913c7d guard=0x1d0b050 recorded=1 refused=0 no_call=1")));
    }

    #[test]
    fn draw_site_token_keeps_at_most_the_refusal_names_a_row_holds() {
        let mut row = SiteRow::default();
        const NAMES: [&str; 10] = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9"];
        for name in NAMES {
            row.note(SiteOutcome::Refused(name));
        }
        // Every refusal counts; only the first SITE_REFUSALS names are listed.
        assert_eq!((row.refused, row.refusals.len()), (10, SITE_REFUSALS));
    }

    /// The text of a made-up title at 0x1000_0000: `calls` are (call rva, target rva) pairs, written as `e8` and the displacement.
    fn fake_text(calls: &[(u32, u32)]) -> impl Fn(u64) -> Option<[u8; 5]> + '_ {
        move |at| {
            let call = (at - 0x1000_0000) as u32;
            let (_, target) = calls.iter().copied().find(|(rva, _)| *rva == call)?;
            let displacement = (i64::from(target) - i64::from(call + CALL_BYTES)) as i32;
            let [a, b, c, d] = displacement.to_le_bytes();
            Some([0xe8, a, b, c, d])
        }
    }

    #[test]
    fn dispatch_site_key_names_a_direct_call_and_a_call_of_a_wrapper_that_tail_jumps() {
        let base = 0x1000_0000u64;
        // Direct: the title's call at +0x980ffd to the CbDispatch guard; the import returns to the byte after it.
        let calls = [(0x980ffd, 0x1d0a900), (0x980c26, 0x981560), (0x1d1000, 0x1d0ab80)];
        let text = fake_text(&calls);
        let key = dispatch_key(base, 0, base + 0x980ffd + 5, &text);
        assert_eq!(key, DispatchKey { import: 0, call: 0x980ffd, target: 0x1d0a900 });
        assert_eq!(key.target, DISPATCH_GUARDS[0]);
        // Via: the wrapper at +0x981560 tail-jumps to the guard, so the import returns to its caller's call.
        let key = dispatch_key(base, 0, base + 0x980c26 + 5, &text);
        assert_eq!(key, DispatchKey { import: 0, call: 0x980c26, target: 0x981560 });
        // The AcbDispatchIndirect guard is the third import.
        let key = dispatch_key(base, 2, base + 0x1d1000 + 5, &text);
        assert_eq!(key, DispatchKey { import: 2, call: 0x1d1000, target: DISPATCH_GUARDS[2] });
    }

    #[test]
    fn dispatch_site_key_keeps_the_call_when_the_bytes_are_no_call_and_names_nothing_outside_the_text() {
        let base = 0x1000_0000u64;
        // No `e8` before the return: the call address is kept, the target is none.
        let key = dispatch_key(base, 1, base + 0x2000, |_| Some([0xff, 0x15, 0, 0, 0]));
        assert_eq!(key, DispatchKey { import: 1, call: 0x2000 - 5, target: 0 });
        // A displacement that leaves the text: no target. One that stays in it: that target.
        assert_eq!(dispatch_key(base, 1, base + 0x2000, |_| Some([0xe8, 0, 0, 0, 0x7f])).target, 0);
        assert_eq!(dispatch_key(base, 1, base + 0x2000, |_| Some([0xe8, 0xf0, 0xff, 0xff, 0xff])).target, 0x2000 - 16);
        // A return before the base, past the text, too near the start for a call, and a bad import index: unnamed, and the bytes are never
        // asked for. An unreadable text keeps the call and names no target.
        let never = |_: u64| -> Option<[u8; 5]> { panic!("no read outside the title's text") };
        assert_eq!(dispatch_key(base, 0, base - 1, never), DispatchKey::unnamed(0));
        assert_eq!(dispatch_key(base, 2, base + u64::from(TEXT_END), never), DispatchKey::unnamed(2));
        assert_eq!(dispatch_key(base, 1, base + 4, never), DispatchKey::unnamed(1));
        assert_eq!(dispatch_key(base, 3, base + 0x2000, never), DispatchKey::unnamed(0));
        assert_eq!(dispatch_key(base, 0, base + 0x2000, |_| None), DispatchKey { import: 0, call: 0x2000 - 5, target: 0 });
    }

    #[test]
    fn dispatch_site_rows_count_per_call_with_direct_via_bink_and_unbound_packets_apart() {
        let mut tokens = DispatchTokens::default();
        assert!(tokens.render().is_empty(), "no dispatch ended: no row");
        let direct = DispatchKey { import: 0, call: 0x980ffd, target: 0x1d0a900 };
        let via = DispatchKey { import: 0, call: 0x980c26, target: 0x981560 };
        let other = DispatchKey { import: 1, call: 0x1d1000, target: 0x1d0b040 };
        tokens.bind(0x5000, direct);
        tokens.bind(0x5100, via);
        tokens.bind(0x5200, other);
        tokens.outcome(0x5000, SiteOutcome::Recorded);
        tokens.outcome(0x5000, SiteOutcome::Refused("store_miss"));
        tokens.outcome(0x5100, SiteOutcome::Recorded);
        tokens.outcome(0x5100, SiteOutcome::Recorded);
        tokens.outcome(0x5200, SiteOutcome::Refused("store_miss"));
        tokens.outcome(0x9999, SiteOutcome::Recorded);
        let rows = tokens.render();
        assert_eq!(rows[0], "NFRAME LIVE dispatch_sites site=all ran=4 refused=2");
        let has = |text: &str| assert!(rows.iter().any(|row| row == text), "{text}\n{rows:#?}");
        has("NFRAME LIVE dispatch_sites import=CbDispatch site=0x980ffd direct bink=1 ran=1 refused=1 refusals=store_miss=1");
        has("NFRAME LIVE dispatch_sites import=CbDispatch site=0x980c26 via=0x981560 bink=1 ran=2 refused=0 refusals=-");
        has("NFRAME LIVE dispatch_sites import=DcbDispatchIndirect site=0x1d1000 direct bink=0 ran=0 refused=1 refusals=store_miss=1");
        // A packet no wrapper bound is counted on the unnamed row of the first import.
        has("NFRAME LIVE dispatch_sites import=CbDispatch site=unnamed ran=1 refused=0 refusals=-");
        assert_eq!(rows.len(), 5);
        // A packet bound again (the buffer is reused) takes the new key.
        tokens.bind(0x5000, via);
        tokens.outcome(0x5000, SiteOutcome::Recorded);
        assert!(tokens.render().iter().any(|row| row.contains("site=0x980c26 via=0x981560 bink=1 ran=3")));
    }

    #[test]
    fn dispatch_site_rows_stop_at_the_cap_and_count_the_rest_in_other() {
        let mut tokens = DispatchTokens::default();
        for call in 0..(DISPATCH_ROWS as u32 + 3) {
            tokens.bind(0x1000 + u64::from(call), DispatchKey { import: 0, call: 0x100 + call, target: DISPATCH_GUARDS[0] });
            tokens.outcome(0x1000 + u64::from(call), SiteOutcome::Recorded);
        }
        // A key already held still counts on its own row after the cap.
        tokens.outcome(0x1000, SiteOutcome::Recorded);
        let rows = tokens.render();
        assert_eq!(tokens.rows.len(), DISPATCH_ROWS);
        assert_eq!(rows[0], format!("NFRAME LIVE dispatch_sites site=all ran={} refused=0", DISPATCH_ROWS + 3 + 1));
        assert!(rows.iter().any(|row| row == "NFRAME LIVE dispatch_sites site=other ran=3 refused=0 refusals=-"), "{rows:#?}");
        assert!(rows.iter().any(|row| row.contains("site=0x100 direct bink=0 ran=2")), "{rows:#?}");
        assert_eq!(rows.len(), DISPATCH_ROWS + 2);
    }

    #[test]
    fn dispatch_site_token_entry_notes_the_call_once_and_a_bind_takes_it() {
        // No title is loaded in a unit test (`token_base` finds none): the entry is noted unnamed, for the import it came through.
        dispatch_enter(0x7000_0000, 1);
        assert_eq!(dispatch_pending(), Some((1, NO_RVA, 0)));
        assert_eq!(dispatch_pending(), None, "the pending call is taken");
        // A bind with no packet binds nothing and still takes what was pending; with nothing pending a packet is bound to nothing.
        dispatch_enter(0x7000_0000, 0);
        dispatch_bind(0);
        assert_eq!(dispatch_pending(), None);
        dispatch_bind(0x6000);
        assert!(!DISPATCH_TOKENS.lock().as_ref().is_some_and(|tokens| tokens.packets.contains_key(&0x6000)));
    }
}
