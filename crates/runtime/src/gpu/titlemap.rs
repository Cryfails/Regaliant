//! The title table (`tune title_wb`, RPERF stages 3 and 7) and the read-wait census with the arena
//! bound for written pointers (`tune title_waits`, stage 3).
//!
//! `title_wb` 1: a census, no behaviour change. Every pool the engine allocates from gets a class
//! (what the title does with its memory there), written placements and the pages the front end 2
//! write-back stores are counted by class, and the status line prints how much of each is in a
//! known class and what skipping the write-backs of GPU-only pages could save (the C1 fit).
//! 2 and 3 are reserved for stage 7 (treated as 1).
//!
//! `title_waits` 1 census, 2 check, 3 on: see `Exec::tw_narrow` and the wait site in
//! `Exec::sync_for_reads`. Everything here is counts and logs; the one decision it makes is
//! `unb_write_bounded`.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};

use super::resident::{MIRROR_BASE, MIRROR_END, PAGE};

// ---------------------------------------------------------------------------
// Classes and pools
// ---------------------------------------------------------------------------

/// What the title does with the memory of a pool or a written range.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Class {
    /// Written by the CPU, read by the GPU, stable.
    Static = 0,
    /// The CPU's per-frame data.
    PerFrame = 1,
    /// Written and read by the GPU alone.
    GpuOnly = 2,
    /// The GPU writes, the title's threads read (the cull records).
    TitleRead = 3,
    /// The GPU writes, the port's own command processors read (copy kernel results).
    PortRead = 4,
    /// A pool that holds several classes, decided by program.
    Mixed = 5,
    Unknown = 6,
}

const NCLASS: usize = 7;
const CLASS_NAMES: [&str; NCLASS] = ["static", "per-frame", "GPU-only", "title-read", "port-read", "mixed", "unknown"];

impl Class {
    fn from_u8(v: u8) -> Class {
        match v {
            0 => Class::Static,
            1 => Class::PerFrame,
            2 => Class::GpuOnly,
            3 => Class::TitleRead,
            4 => Class::PortRead,
            5 => Class::Mixed,
            _ => Class::Unknown,
        }
    }
}

/// Per allocator ID: its class, or `NOT_SEEN`.
static POOL: [AtomicU8; 256] = [const { AtomicU8::new(NOT_SEEN) }; 256];
const NOT_SEEN: u8 = 255;
/// The allocators' names by ID (for the status line).
static POOL_NAME: parking_lot::Mutex<Option<std::collections::HashMap<u8, String>>> = parking_lot::Mutex::new(None);
/// The flip the pool table was last read at (it is read again at most every 120 flips).
static POOL_FLIP: AtomicU64 = AtomicU64::new(0);

/// An allocator's class, by its name and memory type (evidence: cen1, the C4 never-held line and
/// wb1, draft-s7-wbtable.md section 3).
fn class_for(a: &crate::engine::Allocator) -> Class {
    let gpu = a.mtype == 2;
    let cpu = a.mtype == 1;
    match a.name.as_str() {
        "PageAllocator" if gpu => Class::GpuOnly,
        "HeapAllocator" | "BucketAllocator" | "Default TaggedArena" if gpu => Class::Mixed,
        "RTSharedAllocator" | "RTPersistAllocator" if gpu => Class::PortRead,
        n if cpu => {
            if n.contains("Arena") {
                Class::PerFrame
            } else {
                Class::Static
            }
        }
        _ => Class::Unknown,
    }
}

/// Reads the engine's allocators again (after `engine::tracking()` is set).
fn pool_rebuild() {
    let flip = super::FRAMES.load(Relaxed);
    let last = POOL_FLIP.load(Relaxed);
    if last != 0 && flip < last + 120 {
        return;
    }
    if POOL_FLIP.compare_exchange(last, flip.max(1), Relaxed, Relaxed).is_err() {
        return;
    }
    let mut names = std::collections::HashMap::new();
    for a in crate::engine::allocators() {
        POOL[a.id as usize].store(class_for(&a) as u8, Relaxed);
        names.insert(a.id, format!("{} ({})", a.name, if a.mtype == 1 { "CPU" } else if a.mtype == 2 { "GPU" } else { "?" }));
    }
    *POOL_NAME.lock() = Some(names);
}

/// The class of the pool of allocator `id` (`Unknown`: none or not classed).
pub fn pool_class(id: u8) -> Class {
    if id == 0 {
        return Class::Unknown;
    }
    let v = POOL[id as usize].load(Relaxed);
    if v != NOT_SEEN {
        return Class::from_u8(v);
    }
    pool_rebuild();
    match POOL[id as usize].load(Relaxed) {
        NOT_SEEN => Class::Unknown,
        v => Class::from_u8(v),
    }
}

fn pool_name(id: u8) -> String {
    POOL_NAME.lock().as_ref().and_then(|m| m.get(&id).cloned()).unwrap_or_else(|| format!("owner {id}"))
}

#[inline]
fn class_of_owner(a: u64) -> Class {
    pool_class(crate::engine::owner(a))
}

// ---------------------------------------------------------------------------
// The program table
// ---------------------------------------------------------------------------

/// The cull programs (`exec::CULL_CS`) and the cull's clear/gather program: GPU-only in the page allocator.
const CULL_PROGS: [u64; 5] = [0x1008993700, 0x1008994d00, 0x1008997600, 0x1008998c00, 0x1008991200];
/// The per-view copy kernel (`forward`): its destinations in the frame arena are read by our command processors.
const COPY_KERNEL: u64 = 0x1008881200;

/// The class of a written range of program `prog` (0: none named) at `base`: the programs first,
/// then the pool, a `Mixed` pool's other programs `Unknown`.
pub fn class_of_written(base: u64, size: u64, prog: u64) -> Class {
    if crate::cullread::array_overlaps(base, size) {
        return Class::TitleRead;
    }
    let id = crate::engine::owner(base);
    let pool = pool_class(id);
    if CULL_PROGS.contains(&prog) && pool == Class::GpuOnly {
        return Class::GpuOnly;
    }
    if prog == COPY_KERNEL && pool == Class::Mixed && is_arena(id) {
        return Class::PortRead;
    }
    match pool {
        Class::Mixed => Class::Unknown,
        c => c,
    }
}

/// Whether allocator `id` is the GPU frame arena.
fn is_arena(id: u8) -> bool {
    id != 0 && POOL_NAME.lock().as_ref().and_then(|m| m.get(&id)).is_some_and(|n| n.starts_with("Default TaggedArena (GPU)"))
}

// ---------------------------------------------------------------------------
// Counters
// ---------------------------------------------------------------------------

/// Written placements [count, bytes] by class.
static WRITTEN: [[AtomicU64; 2]; NCLASS] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; NCLASS];
/// Placements past the memo by their pool's class.
static PLACE: [AtomicU64; NCLASS] = [const { AtomicU64::new(0) }; NCLASS];
/// Write-backs: [all, only GPU-only ranges, of those all held, with title-read, with unknown, no class
/// noted, at the close, before a CP write].
static WBK: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Hold periods read, and their written-back pages by class.
static PERIODS: AtomicU64 = AtomicU64::new(0);
static WBPAGES: [AtomicU64; NCLASS] = [const { AtomicU64::new(0) }; NCLASS];
/// Of the GPU-only written-back pages, those not held by C4 (what step 2 could skip).
static WBPAGES_FREE: AtomicU64 = AtomicU64::new(0);
/// The flip and the write-back totals (pages, dwords) a window starts at.
static FLIP0: AtomicU64 = AtomicU64::new(0);
static WB0: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Unknown written bytes by (program << 8 | pool): key, bytes, count.
const UNK_SLOTS: usize = 512;
static UNK: [[AtomicU64; 3]; UNK_SLOTS] = [const { [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)] }; UNK_SLOTS];

/// Step 1's counters. Waits [thread kind][class: arena bound, port-read copy, needed, unknown][count, ns].
static WAITS: [[[AtomicU64; 2]; 4]; 4] = [const { [const { [AtomicU64::new(0), AtomicU64::new(0)] }; 4] }; 4];
/// Mode 3: waits skipped by thread kind and by the read's reason.
static SKIPPED: [[AtomicU64; 6]; 4] = [const { [const { AtomicU64::new(0) }; 6] }; 4];
/// Narrowed written bindings by thread kind: [count, bytes before, bytes after].
static NARROW: [[AtomicU64; 3]; 4] = [const { [const { AtomicU64::new(0) }; 3] }; 4];
/// Differences (a wait the arena bound skips found changed words), compares that were too large, unreadable.
static DIFFS: AtomicU64 = AtomicU64::new(0);
static COMPARES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Region bumps by the class of the range's pool, and the sampled read checks [ranges, bytes] by class.
static BUMPS: [AtomicU64; NCLASS] = [const { AtomicU64::new(0) }; NCLASS];
static CHECKS: [[AtomicU64; 2]; NCLASS] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; NCLASS];

/// Top lists: key -> (count, ns). Readers of arena-bound waits, writer slots of them, readers of unknown
/// waits, writer slots of differences.
type Top = parking_lot::Mutex<std::collections::BTreeMap<u64, (u64, u64)>>;
static TOP_ARENA_READERS: Top = parking_lot::Mutex::new(std::collections::BTreeMap::new());
static TOP_ARENA_WRITERS: Top = parking_lot::Mutex::new(std::collections::BTreeMap::new());
static TOP_UNKNOWN_READERS: Top = parking_lot::Mutex::new(std::collections::BTreeMap::new());
static TOP_DIFF_WRITERS: Top = parking_lot::Mutex::new(std::collections::BTreeMap::new());

fn top_add(t: &Top, key: u64, ns: u64) {
    let mut g = t.lock();
    if g.len() < 4096 || g.contains_key(&key) {
        let e = g.entry(key).or_insert((0, 0));
        e.0 += 1;
        e.1 += ns;
    }
}

/// `profile reset`: every counter starts again, the write-back totals and the flip are noted.
pub fn reset() {
    for r in WRITTEN.iter() {
        r[0].store(0, Relaxed);
        r[1].store(0, Relaxed);
    }
    for x in PLACE.iter().chain(WBK.iter()).chain(WBPAGES.iter()).chain(BUMPS.iter()) {
        x.store(0, Relaxed);
    }
    PERIODS.store(0, Relaxed);
    WBPAGES_FREE.store(0, Relaxed);
    for s in UNK.iter() {
        for x in s {
            x.store(0, Relaxed);
        }
    }
    for k in WAITS.iter() {
        for c in k {
            c[0].store(0, Relaxed);
            c[1].store(0, Relaxed);
        }
    }
    for k in SKIPPED.iter() {
        for x in k {
            x.store(0, Relaxed);
        }
    }
    for k in NARROW.iter() {
        for x in k {
            x.store(0, Relaxed);
        }
    }
    for x in COMPARES.iter() {
        x.store(0, Relaxed);
    }
    DIFFS.store(0, Relaxed);
    for c in CHECKS.iter() {
        c[0].store(0, Relaxed);
        c[1].store(0, Relaxed);
    }
    for t in [&TOP_ARENA_READERS, &TOP_ARENA_WRITERS, &TOP_UNKNOWN_READERS, &TOP_DIFF_WRITERS] {
        t.lock().clear();
    }
    FLIP0.store(super::FRAMES.load(Relaxed), Relaxed);
    let (p, d) = super::fe2::wb_totals();
    WB0[0].store(p, Relaxed);
    WB0[1].store(d, Relaxed);
}

fn flips() -> f64 {
    super::FRAMES.load(Relaxed).saturating_sub(FLIP0.load(Relaxed)).max(1) as f64
}

// ---------------------------------------------------------------------------
// Step 0: written placements, write-backs, the periods' pages
// ---------------------------------------------------------------------------

/// A bit per page of the mirror: the page lay in a written range classed `GpuOnly` and in no other since.
static GPU_ONLY: std::sync::OnceLock<Box<[AtomicU32]>> = std::sync::OnceLock::new();
const BITMAP_WORDS: usize = ((MIRROR_END - MIRROR_BASE) / PAGE / 32) as usize;

fn gpu_only_map() -> &'static [AtomicU32] {
    GPU_ONLY.get_or_init(|| (0..BITMAP_WORDS).map(|_| AtomicU32::new(0)).collect())
}

/// Word `i` of the `GpuOnly` page bitmap (0 before any was noted).
pub fn gpu_only_word(i: usize) -> u32 {
    GPU_ONLY.get().and_then(|m| m.get(i)).map_or(0, |w| w.load(Relaxed))
}

/// Sets or clears the bits of the pages in [lo, hi) (whole pages inside for a set, every page touched
/// for a clear).
fn mark_pages(lo: u64, hi: u64, set: bool) {
    let (lo, hi) = if set { (lo.next_multiple_of(PAGE), hi & !(PAGE - 1)) } else { (lo & !(PAGE - 1), hi.next_multiple_of(PAGE)) };
    let (lo, hi) = (lo.max(MIRROR_BASE), hi.min(MIRROR_END));
    if lo >= hi {
        return;
    }
    let map = gpu_only_map();
    let (a, b) = (((lo - MIRROR_BASE) / PAGE) as usize, ((hi - MIRROR_BASE) / PAGE) as usize);
    let mut i = a;
    while i < b {
        let n = (32 - i % 32).min(b - i);
        let mask = if n >= 32 { u32::MAX } else { ((1u32 << n) - 1) << (i % 32) };
        let w = &map[i / 32];
        let cur = w.load(Relaxed);
        if set && cur & mask != mask {
            w.fetch_or(mask, Relaxed);
        } else if !set && cur & mask != 0 {
            w.fetch_and(!mask, Relaxed);
        }
        i += n;
    }
}

/// A written range placed (`Exec::fe2_memo_answer`, `fe2_place_inner`): counted by class, its pages marked.
/// The result is the class bit for the batch's mask (`note_wb`), with bit 7 set when a `GpuOnly` range
/// was not held by C4 whole.
pub fn note_written(base: u64, size: u64, prog: u64) -> u8 {
    let c = class_of_written(base, size, prog);
    WRITTEN[c as usize][0].fetch_add(1, Relaxed);
    WRITTEN[c as usize][1].fetch_add(size, Relaxed);
    let end = base.saturating_add(size);
    mark_pages(base, end, c == Class::GpuOnly);
    if c == Class::Unknown && pool_class(crate::engine::owner(base)) == Class::Mixed {
        let key = (prog << 8) | crate::engine::owner(base) as u64;
        unk_add(key, size);
    }
    let mut bit = 1u8 << (c as u8);
    if c == Class::GpuOnly && !super::fe2::c4_all_held(base & !(PAGE - 1), end.next_multiple_of(PAGE)) {
        bit |= 0x80;
    }
    bit
}

/// Adds `size` bytes to the unknown-program slot of `key`.
fn unk_add(key: u64, size: u64) {
    let key = key | (1 << 62);
    let mut i = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % UNK_SLOTS;
    for _ in 0..UNK_SLOTS {
        let s = &UNK[i];
        let k = s[0].load(Relaxed);
        if k == key || (k == 0 && s[0].compare_exchange(0, key, Relaxed, Relaxed).map_or_else(|cur| cur == key, |_| true)) {
            s[1].fetch_add(size, Relaxed);
            s[2].fetch_add(1, Relaxed);
            return;
        }
        i = (i + 1) % UNK_SLOTS;
    }
}

/// A placement past the memo (`Exec::fe2_place_inner`'s first line), by its pool's class.
#[inline]
pub fn note_place(base: u64, _size: u64, _written: bool) {
    PLACE[class_of_owner(base) as usize].fetch_add(1, Relaxed);
}

/// A write-back recorded (`Exec::fe2_scatter_at`) for a batch whose written ranges had the classes of
/// `mask` (`note_written`'s bits), at the close (site 1) or before a CP write (site 2).
pub fn note_wb(mask: u8, site: u8) {
    WBK[0].fetch_add(1, Relaxed);
    let classes = mask & 0x7F;
    if classes == 0 {
        WBK[5].fetch_add(1, Relaxed);
    }
    if classes == 1 << Class::GpuOnly as u8 {
        WBK[1].fetch_add(1, Relaxed);
        if mask & 0x80 == 0 {
            WBK[2].fetch_add(1, Relaxed);
        }
    }
    if classes & (1 << Class::TitleRead as u8) != 0 {
        WBK[3].fetch_add(1, Relaxed);
    }
    if classes & (1 << Class::Unknown as u8) != 0 {
        WBK[4].fetch_add(1, Relaxed);
    }
    match site {
        1 => WBK[6].fetch_add(1, Relaxed),
        2 => WBK[7].fetch_add(1, Relaxed),
        _ => 0,
    };
}

/// Ranges the title's own threads read (`cullread`: the cull record array and the view masks), at most 64.
static TITLE_RANGES: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());

/// A range the title reads (`cullread::read_wait`, `wait_masks`; cold).
pub fn note_title_read(a: u64, n: u64) {
    if super::tune::title_wb() == 0 || n == 0 {
        return;
    }
    let mut g = TITLE_RANGES.lock();
    if !g.iter().any(|&(x, y)| x <= a && a + n <= x + y) && g.len() < 64 {
        g.push((a, n));
    }
}

/// Whether `page` lay in written ranges classed `GpuOnly` alone and no CPU write was found on it within 600 flips.
fn gpu_only_page(page: u64, frame: u64) -> bool {
    if !(MIRROR_BASE..MIRROR_END).contains(&page) {
        return false;
    }
    let i = ((page - MIRROR_BASE) / PAGE) as usize;
    if gpu_only_word(i / 32) >> (i % 32) & 1 == 0 {
        return false;
    }
    let w = super::fe2::wrote_flip(page) as u64;
    w == 0 || frame >= w + 600
}

/// One hold period's written-back pages (page, allocator ID of its record: `fe2::hold_thread`).
pub fn note_wb_period(pages: &[(u64, u8)]) {
    let frame = super::FRAMES.load(Relaxed);
    let mut by = [0u64; NCLASS];
    let mut free = 0u64;
    let ranges: Vec<(u64, u64)> = TITLE_RANGES.lock().clone();
    for &(page, id) in pages {
        let title = crate::cullread::array_overlaps(page, PAGE) || ranges.iter().any(|&(x, y)| page < x + y && x < page + PAGE);
        let pool = pool_class(id);
        let c = if title {
            Class::TitleRead
        } else if pool != Class::Mixed {
            pool
        } else if gpu_only_page(page, frame) {
            Class::GpuOnly
        } else if super::fe2::never_held(page) {
            Class::PortRead
        } else {
            Class::Unknown
        };
        by[c as usize] += 1;
        if c == Class::GpuOnly && !super::fe2::c4_all_held(page, page + PAGE) {
            free += 1;
        }
    }
    for (i, n) in by.iter().enumerate() {
        WBPAGES[i].fetch_add(*n, Relaxed);
    }
    WBPAGES_FREE.fetch_add(free, Relaxed);
    PERIODS.fetch_add(1, Relaxed);
}

// ---------------------------------------------------------------------------
// Step 1: the arena bound, the second write log's counts, the read-wait census
// ---------------------------------------------------------------------------

/// Written pointer slots that keep their whole range: (program, slot). Empty at first; a slot goes here
/// when check mode finds a difference for it.
const UNB_WRITE_WIDE: &[(u64, u32)] = &[];

/// Whether a written unbounded arena pointer of this program and slot may be noted with the arena bound.
#[inline]
pub fn unb_write_bounded(prog: u64, slot: u32) -> bool {
    !UNB_WRITE_WIDE.contains(&(prog, slot))
}

const CUT_N: usize = 8192;
/// The cut parts of narrowed bindings, newest last: [tag, start of the cut part, end, program << 12 | slot].
static CUTS: [[AtomicU64; 4]; CUT_N] = [const { [const { AtomicU64::new(0) }; 4] }; CUT_N];
static CUT_COUNT: AtomicU64 = AtomicU64::new(0);

/// A written binding narrowed (or noted in the other log) from `before` to `after` bytes at `base`.
pub fn note_narrowed(kind: usize, before: u64, after: u64, prog: u64, slot: u32, base: u64) {
    let k = kind.min(3);
    NARROW[k][0].fetch_add(1, Relaxed);
    NARROW[k][1].fetch_add(before, Relaxed);
    NARROW[k][2].fetch_add(after, Relaxed);
    if after >= before {
        return;
    }
    let i = CUT_COUNT.fetch_add(1, Relaxed);
    let e = &CUTS[i as usize % CUT_N];
    e[0].store(0, Relaxed);
    e[1].store(base + after, Relaxed);
    e[2].store(base + before, Relaxed);
    e[3].store((prog << 12) | slot.min(0xfff) as u64, Relaxed);
    e[0].store(i + 1, std::sync::atomic::Ordering::Release);
}

/// The writer keys (program << 12 | slot) of the newest `last` cuts whose cut part overlaps `reads`.
fn cut_writers(reads: &[(u64, u64)], last: u64) -> Vec<u64> {
    let n = CUT_COUNT.load(Relaxed);
    let mut out = Vec::new();
    for i in n.saturating_sub(last.min(CUT_N as u64))..n {
        let e = &CUTS[i as usize % CUT_N];
        let tag = e[0].load(std::sync::atomic::Ordering::Acquire);
        if tag != i + 1 {
            continue;
        }
        let (lo, hi, key) = (e[1].load(Relaxed), e[2].load(Relaxed), e[3].load(Relaxed));
        if e[0].load(std::sync::atomic::Ordering::Acquire) != tag {
            continue;
        }
        if reads.iter().any(|&(a, n)| a < hi && lo < a + n) && !out.contains(&key) {
            out.push(key);
        }
    }
    out
}

/// A read set as it stood before a wait.
pub enum Snap {
    Bytes(Vec<u8>),
    Hashes(Vec<u64>),
    TooLarge,
    Unreadable,
}

const BYTES_MAX: u64 = 4096;
const HASH_MAX: u64 = 1 << 20;

fn hash_range(a: u64, n: u64) -> u64 {
    let mut h = super::fx::FxHasher::default();
    // SAFETY: the caller checked the range readable (`cp::guest_readable`).
    let bytes = unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) };
    std::hash::Hasher::write(&mut h, bytes);
    std::hash::Hasher::finish(&h)
}

/// The words of `reads` now: their bytes when they total at most 4 KiB, else a hash per range up to 1 MiB.
pub fn snap_words(reads: &[(u64, u64)]) -> Snap {
    let total: u64 = reads.iter().map(|r| r.1).sum();
    if total > HASH_MAX {
        COMPARES[1].fetch_add(1, Relaxed);
        return Snap::TooLarge;
    }
    if reads.iter().any(|&(a, n)| n != 0 && !super::cp::guest_readable(a, n)) {
        COMPARES[2].fetch_add(1, Relaxed);
        return Snap::Unreadable;
    }
    if total <= BYTES_MAX {
        let mut v = Vec::with_capacity(total as usize);
        for &(a, n) in reads {
            if n != 0 {
                // SAFETY: readable, checked above.
                v.extend_from_slice(unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) });
            }
        }
        Snap::Bytes(v)
    } else {
        Snap::Hashes(reads.iter().map(|&(a, n)| if n == 0 { 0 } else { hash_range(a, n) }).collect())
    }
}

/// Whether the words of `reads` differ from `snap` now (None: not compared).
pub fn words_changed(reads: &[(u64, u64)], snap: &Snap) -> Option<bool> {
    match snap {
        Snap::TooLarge | Snap::Unreadable => None,
        _ if reads.iter().any(|&(a, n)| n != 0 && !super::cp::guest_readable(a, n)) => {
            COMPARES[2].fetch_add(1, Relaxed);
            None
        }
        Snap::Bytes(old) => {
            COMPARES[0].fetch_add(1, Relaxed);
            let mut at = 0usize;
            let mut same = true;
            for &(a, n) in reads {
                if n == 0 {
                    continue;
                }
                // SAFETY: readable, checked above.
                let now = unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) };
                if old.get(at..at + n as usize) != Some(now) {
                    same = false;
                    break;
                }
                at += n as usize;
            }
            Some(!same)
        }
        Snap::Hashes(old) => {
            COMPARES[0].fetch_add(1, Relaxed);
            Some(reads.iter().zip(old.iter()).any(|(&(a, n), &h)| n != 0 && hash_range(a, n) != h))
        }
    }
}

const WHY_NAMES: [&str; 6] = ["CP read", "dispatch shader reads", "dispatch textures", "draw shader reads", "draw textures", "draw indices"];
const WAIT_CLASS_NAMES: [&str; 4] = ["arena bound", "port-read copy", "needed", "unknown"];

/// A foreign read wait made (`Exec::sync_for_reads`), `ns` long: classified as the arena bound would have
/// spared it (`skip`), a port-read copy's, one whose words changed (needed), or unknown. A difference is a wait
/// the bound skips whose words changed.
pub fn note_read_wait(kind: usize, why: usize, reader: u64, reads: &[(u64, u64)], ns: u64, skip: bool, changed: Option<bool>) {
    let k = kind.min(3);
    let c = if skip {
        0
    } else if reads.iter().any(|&(a, n)| super::forward::recent_copy_over(a, n, 2)) {
        1
    } else if changed == Some(true) {
        2
    } else {
        3
    };
    WAITS[k][c][0].fetch_add(1, Relaxed);
    WAITS[k][c][1].fetch_add(ns, Relaxed);
    match c {
        0 => {
            top_add(&TOP_ARENA_READERS, reader, ns);
            for w in cut_writers(reads, 2048) {
                top_add(&TOP_ARENA_WRITERS, w, ns);
            }
        }
        3 => top_add(&TOP_UNKNOWN_READERS, reader, ns),
        _ => {}
    }
    if skip && changed == Some(true) {
        let n = DIFFS.fetch_add(1, Relaxed);
        let writers = cut_writers(reads, CUT_N as u64);
        for &w in &writers {
            top_add(&TOP_DIFF_WRITERS, w, ns);
        }
        if n < 20 {
            crate::warn!(
                "gpu: title_waits: a wait the arena bound skips found changed words (reader cs {reader:#x}, {}, {} reads {:x?}, writer slots {})",
                WHY_NAMES[why.min(5)],
                reads.len(),
                &reads[..reads.len().min(4)],
                writers.iter().map(|w| format!("cs {:#x} slot {}", w >> 12, w & 0xfff)).collect::<Vec<_>>().join(", ")
            );
        }
    }
}

/// Mode 3: a wait the whole ranges would have made and the bounded ones did not.
pub fn note_skipped(kind: usize, why: usize, _reader: u64) {
    SKIPPED[kind.min(3)][why.min(5)].fetch_add(1, Relaxed);
}

/// The noted writes' 4 MiB regions (`RangeLog::regions`) counted by the class of the range's pool.
pub fn note_region_bumps(writes: &super::ranges::Ranges) {
    for (a, n) in writes.iter() {
        if n == 0 {
            continue;
        }
        let regions = (((a + n - 1) >> 22) - (a >> 22) + 1).min(256);
        BUMPS[class_of_owner(a) as usize].fetch_add(regions, Relaxed);
    }
}

/// One read check in 64 per thread, counted by the pool classes of its ranges.
pub fn sample_check(reads: &[(u64, u64)]) {
    thread_local! {
        static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    let n = N.with(|n| {
        n.set(n.get().wrapping_add(1));
        n.get()
    });
    if n % 64 != 0 {
        return;
    }
    for &(a, len) in reads {
        let c = class_of_owner(a) as usize;
        CHECKS[c][0].fetch_add(1, Relaxed);
        CHECKS[c][1].fetch_add(len, Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

fn mib(b: u64) -> f64 {
    b as f64 / 1048576.0
}

fn pct(a: u64, b: u64) -> f64 {
    if b == 0 {
        0.0
    } else {
        100.0 * a as f64 / b as f64
    }
}

/// The read-wait coverage K2: (arena bound + port-read copy + needed) over all foreign waits, and the
/// number of waits.
fn wait_coverage() -> (f64, u64) {
    let (mut known, mut all) = (0u64, 0u64);
    for k in WAITS.iter() {
        for (c, x) in k.iter().enumerate() {
            let n = x[0].load(Relaxed);
            all += n;
            if c != 3 {
                known += n;
            }
        }
    }
    (pct(known, all), all)
}

/// The status lines: the title table (`title_wb`), and the read-wait census (`title_waits`).
pub fn status() -> String {
    let wb = super::tune::title_wb();
    let tw = super::tune::title_waits();
    let mut out = String::new();
    let fl = flips();
    let placed: u64 = PLACE.iter().map(|x| x.load(Relaxed)).sum();
    if wb != 0 || placed != 0 {
        out += &table_line(wb, fl, placed);
    }
    let (_, waits) = wait_coverage();
    let narrowed: u64 = NARROW.iter().map(|k| k[0].load(Relaxed)).sum();
    if tw != 0 || waits != 0 || narrowed != 0 {
        out += &waits_line(tw, fl);
    }
    out
}

fn table_line(wb: u64, fl: f64, placed: u64) -> String {
    let written: Vec<String> = (0..NCLASS).map(|i| format!("{} {:.2}", CLASS_NAMES[i], mib(WRITTEN[i][1].load(Relaxed)) / fl)).collect();
    let place: Vec<String> = (0..NCLASS).map(|i| format!("{} {:.0}", CLASS_NAMES[i], PLACE[i].load(Relaxed) as f64 / fl)).collect();
    let k1 = pct(placed - PLACE[Class::Unknown as usize].load(Relaxed).min(placed), placed);
    let w: Vec<u64> = WBK.iter().map(|x| x.load(Relaxed)).collect();
    let periods = PERIODS.load(Relaxed);
    let pages: Vec<u64> = WBPAGES.iter().map(|x| x.load(Relaxed)).collect();
    let pages_all: u64 = pages.iter().sum();
    let k3 = pct(pages_all - pages[Class::Unknown as usize].min(pages_all), pages_all);
    let by_period: Vec<String> = [Class::Static, Class::PerFrame, Class::GpuOnly, Class::TitleRead, Class::PortRead, Class::Unknown]
        .iter()
        .map(|&c| format!("{} {:.0}", CLASS_NAMES[c as usize], pages[c as usize] as f64 / periods.max(1) as f64))
        .collect();
    // C4's hold of the GPU-only pages (a scan of the two bitmaps).
    let (mut gpu_pages, mut held) = (0u64, 0u64);
    if let Some(m) = GPU_ONLY.get() {
        for (i, w) in m.iter().enumerate() {
            let v = w.load(Relaxed);
            if v != 0 {
                gpu_pages += v.count_ones() as u64;
                held += (v & super::fe2::held_word(i)).count_ones() as u64;
            }
        }
    }
    // Step 2's cut by the C1 fit (draft-wb-cuts.md 1.3: 118.7 ns a page plus 0.042 ns a dword).
    let (p1, d1) = super::fe2::wb_totals();
    let (p0, d0) = (WB0[0].load(Relaxed), WB0[1].load(Relaxed));
    let (pf, df) = (p1.saturating_sub(p0) as f64 / fl, d1.saturating_sub(d0) as f64 / fl);
    let f = if pages_all == 0 { 0.0 } else { WBPAGES_FREE.load(Relaxed) as f64 / pages_all as f64 };
    let x_ms = (pf * f * 0.1187 + df * f * 0.042 / 1000.0) / 1000.0;
    let (k2, nwaits) = wait_coverage();
    let reads = if super::tune::title_waits() == 0 && nwaits == 0 {
        "not counted (title_waits 0)".to_string()
    } else {
        format!("known {k2:.1}% of {nwaits}")
    };
    let mut unk: Vec<(u64, u64, u64)> = UNK.iter().map(|s| (s[0].load(Relaxed), s[1].load(Relaxed), s[2].load(Relaxed))).filter(|s| s.0 != 0).collect();
    unk.sort_by(|a, b| b.1.cmp(&a.1));
    let top: Vec<String> = unk
        .iter()
        .take(10)
        .map(|&(k, bytes, n)| {
            let k = k & !(1 << 62);
            format!("cs {:#x} in {}: {:.2} MiB a flip ({:.0} placements)", k >> 8, pool_name((k & 0xff) as u8), mib(bytes) / fl, n as f64 / fl)
        })
        .collect();
    let c4 = if super::fe2::c4_on() { String::new() } else { " (C4 is off: no period census)".to_string() };
    format!(
        "    title table (title_wb {wb}, over {fl:.0} flips): written placements by class (MiB a flip): {}; placements past the memo by pool class (a flip): {} (known K1 {k1:.1}%, pool level); write-backs a flip {:.1}: all GPU-only {:.2} (of them all held {:.2}), with title-read {:.2}, with unknown {:.2}, no class {:.2}; written-back pages a period by class: {} (known K3 {k3:.1}%, {periods} periods){c4}; C4 holds {held} of the {gpu_pages} GPU-only pages; stage 7 step 2's cut, upper bound by the C1 fit: X {x_ms:.3} ms a flip (f {:.1}% of written-back pages are GPU-only and not held; step 2's refusal rules need its code, and f is a share of distinct pages); read waits by class: {reads}; top unknown programs and pools by written bytes: {}\n",
        written.join(", "),
        place.join(", "),
        w[0] as f64 / fl,
        w[1] as f64 / fl,
        w[2] as f64 / fl,
        w[3] as f64 / fl,
        w[4] as f64 / fl,
        w[5] as f64 / fl,
        by_period.join(", "),
        100.0 * f,
        if top.is_empty() { "none".to_string() } else { top.join("; ") }
    )
}

fn waits_line(tw: u64, fl: f64) -> String {
    let rate = |k: usize| -> (f64, f64) {
        let (mut n, mut ns) = (0u64, 0u64);
        for c in 0..4 {
            n += WAITS[k][c][0].load(Relaxed);
            ns += WAITS[k][c][1].load(Relaxed);
        }
        (n as f64 / fl, ns as f64 / fl / 1e6)
    };
    let kinds: Vec<(f64, f64)> = (0..4).map(rate).collect();
    let by_class = |k: usize| -> String {
        (0..4).map(|c| format!("{} {:.2} ({:.3} ms)", WAIT_CLASS_NAMES[c], WAITS[k][c][0].load(Relaxed) as f64 / fl, WAITS[k][c][1].load(Relaxed) as f64 / fl / 1e6)).collect::<Vec<_>>().join(", ")
    };
    let all_class: String = (0..4)
        .map(|c| {
            let (n, ns) = (0..4).fold((0u64, 0u64), |a, k| (a.0 + WAITS[k][c][0].load(Relaxed), a.1 + WAITS[k][c][1].load(Relaxed)));
            format!("{} {:.2} ({:.3} ms)", WAIT_CLASS_NAMES[c], n as f64 / fl, ns as f64 / fl / 1e6)
        })
        .collect::<Vec<_>>()
        .join(", ");
    let arena_ms = WAITS[0][0][1].load(Relaxed) as f64 / fl / 1e6;
    let port_ms = WAITS[0][1][1].load(Relaxed) as f64 / fl / 1e6;
    let narrow: Vec<String> = (0..4)
        .map(|k| {
            let n = NARROW[k][0].load(Relaxed);
            if n == 0 {
                "0".to_string()
            } else {
                format!("{:.1} ({:.1} -> {:.2} MiB a bind)", n as f64 / fl, mib(NARROW[k][1].load(Relaxed)) / n as f64, mib(NARROW[k][2].load(Relaxed)) / n as f64)
            }
        })
        .collect();
    let skipped: Vec<String> = (0..4).map(|k| format!("{:.2}", SKIPPED[k].iter().map(|x| x.load(Relaxed)).sum::<u64>() as f64 / fl)).collect();
    let bumps_all: u64 = BUMPS.iter().map(|x| x.load(Relaxed)).sum();
    let bumps: Vec<String> = (0..NCLASS).filter(|&i| BUMPS[i].load(Relaxed) != 0).map(|i| format!("{} {:.0}", CLASS_NAMES[i], BUMPS[i].load(Relaxed) as f64 / fl)).collect();
    let checks: Vec<String> = (0..NCLASS).filter(|&i| CHECKS[i][0].load(Relaxed) != 0).map(|i| format!("{} {} ranges {:.2} MiB", CLASS_NAMES[i], CHECKS[i][0].load(Relaxed), mib(CHECKS[i][1].load(Relaxed)))).collect();
    let f: Vec<u64> = super::forward::FOREIGN.iter().map(|c| c.load(Relaxed)).collect();
    let fmt_top = |t: &Top, writer: bool| -> String {
        let g = t.lock();
        let mut v: Vec<(u64, (u64, u64))> = g.iter().map(|(k, v)| (*k, *v)).collect();
        v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
        if v.is_empty() {
            return "none".to_string();
        }
        v.iter()
            .take(10)
            .map(|(k, (n, ns))| {
                if writer {
                    format!("cs {:#x} slot {}: {} ({:.3} ms a flip)", k >> 12, k & 0xfff, n, *ns as f64 / fl / 1e6)
                } else {
                    format!("cs {:#x}: {} ({:.3} ms a flip)", k, n, *ns as f64 / fl / 1e6)
                }
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    let diffs = DIFFS.load(Relaxed);
    let cmp: Vec<u64> = COMPARES.iter().map(|x| x.load(Relaxed)).collect();
    let (k2, _) = wait_coverage();
    format!(
        "    title waits (title_waits {tw}, over {fl:.0} flips): foreign read waits a flip by thread kind [gfx CP, gfx workers, compute CPs, compute workers] {:.2}/{:.2}/{:.2}/{:.2} (ms a flip {:.3}/{:.3}/{:.3}/{:.3}); gfx CP by class: {}; all kinds: {}; read-wait coverage K2 {k2:.1}%; differences {diffs} (by writer slot: {}), compared {} ({} too large, {} unreadable); predicted frame cut P {:.3} ms (gfx CP arena-bound {arena_ms:.3} ms a flip x 0.83); port-read copy on the gfx CP Q {port_ms:.3} ms a flip; narrowed written bindings a flip by kind {}; mode 3: waits skipped a flip by kind {}; region bumps a flip by class {} (GPU-only share G {:.1}%); read checks sampled by class: {}; port-read (forward::FOREIGN): {} stage syncs forwarded, {} refused, {} prepared again, {} mismatches; top arena-bound readers: {}; top writer slots of them: {}; top readers of unknown waits: {}\n",
        kinds[0].0,
        kinds[1].0,
        kinds[2].0,
        kinds[3].0,
        kinds[0].1,
        kinds[1].1,
        kinds[2].1,
        kinds[3].1,
        by_class(0),
        all_class,
        fmt_top(&TOP_DIFF_WRITERS, true),
        cmp[0],
        cmp[1],
        cmp[2],
        arena_ms * 0.83,
        narrow.join("/"),
        skipped.join("/"),
        if bumps.is_empty() { "none".to_string() } else { bumps.join(", ") },
        pct(BUMPS[Class::GpuOnly as usize].load(Relaxed), bumps_all),
        if checks.is_empty() { "none".to_string() } else { checks.join(", ") },
        f.first().copied().unwrap_or(0),
        f.get(2).copied().unwrap_or(0),
        f.get(3).copied().unwrap_or(0),
        f.get(4).copied().unwrap_or(0),
        fmt_top(&TOP_ARENA_READERS, false),
        fmt_top(&TOP_ARENA_WRITERS, true),
        fmt_top(&TOP_UNKNOWN_READERS, false)
    ) + &crate::engine::unb_check_line()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters and both status lines work on a process without an engine behind them (every pool
    /// unknown): no panic, the numbers read back.
    #[test]
    fn counters_and_status() {
        reset();
        let m = MIRROR_BASE + 0x10_0000;
        let bit = note_written(m, 3 * PAGE, 0x1008991200);
        assert_eq!(bit & 0x7F, 1 << Class::Unknown as u8);
        note_place(m, PAGE, true);
        note_wb(bit, 1);
        note_wb(0, 2);
        note_wb_period(&[(m, 0), (m + PAGE, 7)]);
        note_narrowed(0, 1 << 28, 1 << 20, 0x1008881200, 3, m);
        note_skipped(0, 1, 0x1008881200);
        let mut r = super::super::ranges::Ranges::new();
        r.insert(m, 1 << 24);
        note_region_bumps(&r);
        sample_check(&[(m, 64)]);
        let reads = [(m, 64u64)];
        // Memory the test owns, so the compare reads real bytes.
        let buf = vec![1u8; 64];
        let rd = [(buf.as_ptr() as u64, 64u64)];
        let _ = (reads, snap_words(&[]));
        note_read_wait(0, 1, 0x1008881200, &rd, 1000, true, Some(false));
        note_read_wait(0, 1, 0x1008881200, &rd, 1000, false, Some(true));
        note_read_wait(2, 3, 0x1008881200, &rd, 1000, false, None);
        let s = status();
        assert!(s.contains("title table"), "{s}");
        assert!(s.contains("title waits"), "{s}");
        assert!(unb_write_bounded(1, 2));
        reset();
    }
}
