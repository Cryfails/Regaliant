//! The records' slabs (`native set recslab`; NATIVE-DESIGN.md 10 step 4, the front's allocator).
//!
//! A record's lists (its words, sources, owners, member parts, page runs and the record itself)
//! are allocated by a records' worker and freed by whichever thread drops the record last: the
//! walk, the executor's grave. At window 2's spot that cost the records' workers ~25% of their busy
//! time, ~160 ns an allocation, most of it mimalloc collecting the blocks other threads had freed
//! (one cross-core read each), and the walk its frees (NATIVE-FINDINGS.md 2026-12-09 night).
//!
//! Here a thread inside a `Scope` takes small blocks from a slab of its own by moving a cursor; a
//! free from any thread is one atomic decrement of the slab's count; a slab whose blocks are all
//! freed once its owner has moved on goes to a list of empty slabs any thread takes from. The
//! slabs lie in one reserved range, so a free knows its block by its address. Blocks that live long
//! (the registry's maps, a worker's own lists) are kept out by a `Pause`: one of them holds its
//! whole slab. The report counts the slabs still held 10 s after their owner left them, by the
//! scope that filled them, so a block that lives long and was not kept out shows there; at most
//! `CAP` slabs are committed, the heap taking the rest. A peak's slabs (a level's load) are given
//! back: every `TRIM_EVERY_S` the empty slabs no thread took in that time, past `KEEP_EMPTY`, are
//! decommitted by a thread of their own (`trim`), and committed again when wanted.

use std::cell::Cell;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};

/// A slab's bytes; its count in its first line.
const SLAB: usize = 256 << 10;
/// The address range reserved for slabs (committed a slab at a time as they are first used).
const RESERVE: usize = 4 << 30;
/// The first block's offset (the count's line before it).
const HEAD: usize = 64;
/// The largest block taken from a slab, and its largest alignment; larger ones from the heap.
const MAX_BLOCK: usize = 16 << 10;
const MAX_ALIGN: usize = 64;
const SLABS: usize = RESERVE / SLAB;
/// The most slabs committed (256 MiB); past it blocks come from the heap.
const CAP: usize = 1024;
/// The scopes' names by tag (`Scope::enter_as`), for the report.
const TAGS: [&str; 4] = ["untagged", "the records' workers", "the pre-walk", "the walk"];

/// The range's base (SLAB-aligned), 0 before the first slab.
static BASE: AtomicUsize = AtomicUsize::new(0);
/// Slabs committed so far.
static NEXT: AtomicUsize = AtomicUsize::new(0);
/// Each slab's commit done (the report reads only those: a number is taken before its commit).
static READY: [std::sync::atomic::AtomicBool; CAP] = [const { std::sync::atomic::AtomicBool::new(false) }; CAP];
/// The empty slabs (their numbers, the longest empty first) and the slabs given back to the
/// system (`trim`), each with its length.
struct Lists {
    free: usize,
    frees: [u32; CAP],
    gone: usize,
    gones: [u32; CAP],
}
static LISTS: parking_lot::Mutex<Lists> = parking_lot::Mutex::new(Lists { free: 0, frees: [0; CAP], gone: 0, gones: [0; CAP] });
/// The fewest empty slabs since the last trim (the empty list's low-water mark: the slabs below it
/// stayed empty all that time).
static LOW: AtomicUsize = AtomicUsize::new(0);
/// Held while the report reads the slabs' headers and while the trim decommits slabs.
static HEADERS: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
/// The trim's period and the empty slabs it leaves past the low-water mark.
const TRIM_EVERY_S: u64 = 5;
const KEEP_EMPTY: usize = 16;
/// Counts: blocks taken, slabs taken from the empty list, slabs committed anew, blocks too
/// large or slabs exhausted (taken from the heap instead), slabs given back, slabs committed
/// again after that.
pub static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

thread_local! {
    /// Inside a `Scope` and not paused.
    static IN: Cell<bool> = const { Cell::new(false) };
    /// This thread's slab: its base (0 none), the next free byte, the blocks taken from it.
    static CUR: Cell<(usize, usize, i64)> = const { Cell::new((0, 0, 0)) };
    /// The tag of the scope this thread fills its slabs in (`TAGS`).
    static TAG: Cell<u64> = const { Cell::new(0) };
}

/// Blocks allocated on this thread go to its slab until the scope ends (scopes nest).
pub struct Scope(bool, u64);

impl Scope {
    /// A scope whose slabs the report names by `tag` (`TAGS`).
    #[inline]
    pub fn enter_as(tag: u64) -> Scope {
        Scope(IN.with(|c| c.replace(true)), TAG.with(|c| c.replace(tag)))
    }
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        IN.with(|c| c.set(self.0));
        TAG.with(|c| c.set(self.1));
    }
}

/// Blocks allocated on this thread go to the heap until the pause ends (those that live long).
pub struct Pause(bool);

impl Pause {
    #[inline]
    pub fn new() -> Pause {
        Pause(IN.with(|c| c.replace(false)))
    }
}

impl Drop for Pause {
    #[inline]
    fn drop(&mut self) {
        IN.with(|c| c.set(self.0));
    }
}

/// Whether this thread allocates from its slab now.
#[inline]
pub fn here() -> bool {
    IN.with(|c| c.get())
}

/// Whether `p` is a slab's block.
#[inline]
pub fn owns(p: *const u8) -> bool {
    let b = BASE.load(Ordering::Relaxed);
    b != 0 && (p as usize).wrapping_sub(b) < RESERVE
}

/// Whether a block of this size and alignment can come from a slab.
#[inline]
pub fn fits(size: usize, align: usize) -> bool {
    size <= MAX_BLOCK && align <= MAX_ALIGN && size > 0
}

fn count_of(base: usize) -> &'static AtomicI64 {
    unsafe { &*(base as *const AtomicI64) }
}

/// A slab's header after its count: when its owner left it (ms since the first slab; 0 while
/// owned) and the tag of the scope that filled it.
fn left_of(base: usize) -> &'static AtomicU64 {
    unsafe { &*((base + 8) as *const AtomicU64) }
}

fn tag_of(base: usize) -> &'static AtomicU64 {
    unsafe { &*((base + 16) as *const AtomicU64) }
}

/// `DS_NATIVE_SLAB_SITES=<tags>` (diagnosis; digits of `TAGS`, `23` the pre-walk's and the walk's):
/// those scopes' slab blocks tracked by allocation site in `heapsites`' tables (a stack capture
/// and a lock each: slow), and with each report the sites of the blocks still in slabs held over
/// 10 s, which a `Pause` should keep on the heap.
static DIAG: AtomicU64 = AtomicU64::new(0);

/// Reads `DS_NATIVE_SLAB_SITES` and starts the trim's thread (at startup, outside the allocator).
pub fn start() {
    start_diag();
    let _ = std::thread::Builder::new().name("native-slabs".into()).spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_secs(TRIM_EVERY_S));
        if BASE.load(Ordering::Acquire) != 0 {
            trim();
        }
    });
}

/// Gives back to the system the empty slabs no thread took since the last trim, past
/// `KEEP_EMPTY`, the longest empty first; any that will not decommit stay on the empty list.
fn trim() {
    let _h = HEADERS.lock();
    let mut out = [0u32; CAP];
    let k = {
        let mut f = LISTS.lock();
        let k = LOW.load(Ordering::Relaxed).min(f.free).saturating_sub(KEEP_EMPTY);
        let n = f.free;
        out[..k].copy_from_slice(&f.frees[..k]);
        f.frees.copy_within(k..n, 0);
        f.free = n - k;
        LOW.store(n - k, Ordering::Relaxed);
        k
    };
    if k == 0 {
        return;
    }
    use windows_sys::Win32::System::Memory::{VirtualFree, MEM_DECOMMIT};
    let b = BASE.load(Ordering::Acquire);
    let mut gone = [0u32; CAP];
    let mut g = 0;
    for &i in &out[..k] {
        READY[i as usize].store(false, Ordering::Release);
        if unsafe { VirtualFree((b + i as usize * SLAB) as _, SLAB, MEM_DECOMMIT) } != 0 {
            gone[g] = i;
            g += 1;
        } else {
            READY[i as usize].store(true, Ordering::Release);
            recycle(b + i as usize * SLAB);
        }
    }
    let mut f = LISTS.lock();
    for &i in &gone[..g] {
        let n = f.gone;
        f.gones[n] = i;
        f.gone = n + 1;
    }
    COUNTS[4].fetch_add(g as u64, Ordering::Relaxed);
}

/// Reads `DS_NATIVE_SLAB_SITES`.
fn start_diag() {
    let Ok(v) = std::env::var("DS_NATIVE_SLAB_SITES") else { return };
    let mask = v.chars().filter_map(|c| c.to_digit(10)).filter(|&d| (d as usize) < TAGS.len()).fold(0u64, |m, d| m | 1 << d);
    if mask != 0 {
        DIAG.store(mask, Ordering::Relaxed);
        crate::info!("native slabs: the blocks of the scopes {v} tracked by allocation site (DS_NATIVE_SLAB_SITES; slow)");
    }
}

#[inline]
pub fn diag_on() -> bool {
    DIAG.load(Ordering::Relaxed) != 0
}

/// Whether the slab of `p` was filled in a scope the diagnosis tracks.
fn diag_tracks(p: *mut u8) -> bool {
    let s = (p as usize) & !(SLAB - 1);
    DIAG.load(Ordering::Relaxed) & (1 << tag_of(s).load(Ordering::Relaxed).min(63)) != 0
}

/// A slab block taken (`diag_on`).
#[cold]
pub fn diag_alloc(p: *mut u8, size: usize) {
    if diag_tracks(p) {
        crate::heapsites::note_alloc(p, size);
    }
}

/// A slab block freed (`diag_on`).
#[cold]
pub fn diag_free(p: *mut u8) {
    if diag_tracks(p) {
        crate::heapsites::note_free(p);
    }
}

/// Whether `p` lies in a slab its owner left over 10 s ago with blocks still in it.
fn held_long(p: usize) -> bool {
    if !owns(p as *const u8) {
        return false;
    }
    let s = p & !(SLAB - 1);
    let left = left_of(s).load(Ordering::Relaxed);
    count_of(s).load(Ordering::Relaxed) > 0 && left != 0 && now_ms().saturating_sub(left) > 10_000
}

/// Milliseconds since the first slab (never 0).
fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

fn base() -> usize {
    let b = BASE.load(Ordering::Acquire);
    if b != 0 {
        return b;
    }
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    let p = unsafe { VirtualAlloc(std::ptr::null(), RESERVE + SLAB, MEM_RESERVE, PAGE_READWRITE) } as usize;
    if p == 0 {
        return 0;
    }
    let aligned = (p + SLAB - 1) & !(SLAB - 1);
    match BASE.compare_exchange(0, aligned, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => aligned,
        Err(other) => {
            unsafe { VirtualFree(p as _, 0, MEM_RELEASE) };
            other
        }
    }
}

/// An empty slab: one freed before, else one given back before and committed again, else one
/// committed anew; 0 when none is left.
fn take() -> usize {
    let again = {
        let mut f = LISTS.lock();
        if f.free > 0 {
            f.free -= 1;
            let i = f.frees[f.free] as usize;
            LOW.fetch_min(f.free, Ordering::Relaxed);
            drop(f);
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
            return BASE.load(Ordering::Acquire) + i * SLAB;
        }
        LOW.store(0, Ordering::Relaxed);
        if f.gone > 0 {
            f.gone -= 1;
            Some(f.gones[f.gone] as usize)
        } else {
            None
        }
    };
    let b = base();
    if b == 0 {
        return 0;
    }
    if let Some(i) = again {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
        let s = b + i * SLAB;
        if unsafe { VirtualAlloc(s as _, SLAB, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            let mut f = LISTS.lock();
            let n = f.gone;
            f.gones[n] = i as u32;
            f.gone = n + 1;
            return 0;
        }
        COUNTS[5].fetch_add(1, Ordering::Relaxed);
        READY[i].store(true, Ordering::Release);
        return s;
    }
    let i = NEXT.fetch_add(1, Ordering::Relaxed);
    if i >= SLABS.min(CAP) {
        NEXT.fetch_sub(1, Ordering::Relaxed);
        return 0;
    }
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
    let s = b + i * SLAB;
    if unsafe { VirtualAlloc(s as _, SLAB, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return 0;
    }
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    READY[i].store(true, Ordering::Release);
    s
}

/// A slab with every block freed back on the empty list (its count 0 again).
fn recycle(s: usize) {
    let i = (s - BASE.load(Ordering::Acquire)) / SLAB;
    let mut f = LISTS.lock();
    let n = f.free;
    f.frees[n] = i as u32;
    f.free = n + 1;
}

/// A block from this thread's slab (the caller checked `here` and `fits`); null when no slab is
/// left (the heap then).
#[inline]
pub fn alloc(size: usize, align: usize) -> *mut u8 {
    let (mut s, off, mut n) = CUR.with(|c| c.get());
    let mut at = (off + align - 1) & !(align - 1);
    if s == 0 || at + size > SLAB {
        if s != 0 {
            // (Its owner moves on: the blocks it took added to the count, which the frees so far
            // took below zero; all of them freed already, the slab is empty now.)
            COUNTS[0].fetch_add(n as u64, Ordering::Relaxed);
            left_of(s).store(now_ms(), Ordering::Relaxed);
            if count_of(s).fetch_add(n, Ordering::AcqRel) + n == 0 {
                recycle(s);
            }
        }
        s = take();
        if s == 0 {
            CUR.with(|c| c.set((0, 0, 0)));
            COUNTS[3].fetch_add(1, Ordering::Relaxed);
            return std::ptr::null_mut();
        }
        left_of(s).store(0, Ordering::Relaxed);
        tag_of(s).store(TAG.with(|c| c.get()), Ordering::Relaxed);
        n = 0;
        at = (HEAD + align - 1) & !(align - 1);
    }
    CUR.with(|c| c.set((s, at + size, n + 1)));
    (s + at) as *mut u8
}

/// A slab's block freed (from any thread).
#[inline]
pub fn free(p: *mut u8) {
    let s = (p as usize) & !(SLAB - 1);
    // (Below zero while its owner still takes blocks from it; once the owner has moved on, the free
    // that brings it to zero empties it.)
    if count_of(s).fetch_sub(1, Ordering::AcqRel) == 1 {
        recycle(s);
    }
}

/// The slabs' state for a report: committed MiB, empty slabs, blocks taken, slabs reused, slabs
/// committed, blocks given to the heap instead.
pub fn report() -> String {
    let _h = HEADERS.lock();
    let committed = NEXT.load(Ordering::Relaxed).min(SLABS.min(CAP));
    let (empty, gone) = {
        let f = LISTS.lock();
        (f.free, f.gone)
    };
    let c: [u64; 6] = std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed));
    // (The slabs their owners left with blocks still in them, by tag: all, and those left over 10 s
    // ago with the blocks they hold.)
    let (b, now) = (BASE.load(Ordering::Acquire), now_ms());
    let mut held = [[0i64; 3]; 4];
    for i in (0..committed).filter(|&i| READY[i].load(Ordering::Acquire)) {
        let s = b + i * SLAB;
        let (n, left, tag) = (count_of(s).load(Ordering::Relaxed), left_of(s).load(Ordering::Relaxed), tag_of(s).load(Ordering::Relaxed));
        if n > 0 && left != 0 {
            let h = &mut held[(tag as usize).min(3)];
            h[0] += 1;
            if now.saturating_sub(left) > 10_000 {
                h[1] += 1;
                h[2] += n;
            }
        }
    }
    let held: Vec<String> = (0..4).filter(|&t| held[t][0] > 0).map(|t| format!("{} {} ({} for over 10 s, {} blocks)", TAGS[t], held[t][0], held[t][1], held[t][2])).collect();
    let sites = if diag_on() { crate::heapsites::held_sites(held_long) } else { String::new() };
    format!(
        "{} MiB committed in {} slabs ({empty} empty now; {} given back after a peak, {} of them since committed again), {} blocks taken, slabs reused {} and committed {}, {} blocks to the heap for want of a slab; slabs left holding blocks: {}{sites}",
        (committed - gone) * SLAB >> 20,
        committed - gone,
        c[4],
        c[5],
        c[0],
        c[1],
        c[2],
        c[3],
        if held.is_empty() { "none".to_string() } else { held.join(", ") }
    )
}
