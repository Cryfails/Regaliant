//! E1 guard entries. The guard's modifier test and import still run unchanged.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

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
const EPOCH_SHIFT: u32 = 8;
pub(super) const MAX_EPOCH: u64 = (u32::MAX >> EPOCH_SHIFT) as u64;
const FLIPS: usize = super::report::LONG_INTERVALS;
const THREAD_SLOTS: usize = 32;
const SITES_PER_THREAD: usize = 128;
const UNKNOWN: usize = 0;
const UNUSED: usize = 1;
const DROPPED: usize = 2;

// High bits identify the arm, even when pending. The trampoline tests only
// the low bits, which are zero off and otherwise name the current flip + 1.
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
        arg: index, gate: Some((gate as *const AtomicU32 as u64, FLIP_MASK)), timing: None,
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
    GATE.store((epoch as u32) << EPOCH_SHIFT, Relaxed);
}

pub(super) fn stop() {
    GATE.store(0, Relaxed);
}

pub(super) fn cut(epoch: u64, sequence: u64, first: u64, last: u64) {
    advance(&GATE, epoch, sequence, first, last);
}

fn advance(gate: &AtomicU32, epoch: u64, sequence: u64, first: u64, last: u64) {
    let old = gate.load(Relaxed);
    if old == 0 || u64::from(old >> EPOCH_SHIFT) != epoch || last == 0 || sequence < first {
        return;
    }
    let next = if sequence < last {
        (old & !FLIP_MASK) | (sequence - first + 1) as u32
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
    let rsp = entry_rsp(regs);
    let return_pc = if GUARDS[guard].used { unsafe { *(rsp as *const u64) } } else { 0 };
    let hit = title.classify(guard, return_pc, || {
        // The checked call belongs to a shared helper with a live RBP frame.
        // Keep its immediate return RVA, as E1 lists it for this first frame.
        unsafe { *((*regs.add(5) + 8) as *const u64) }
    });
    let epoch = u64::from(gate >> EPOCH_SHIFT);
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
        let pending = (epoch as u32) << EPOCH_SHIFT;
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
}
