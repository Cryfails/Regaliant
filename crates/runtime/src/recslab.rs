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
//! whole slab.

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

/// The range's base (SLAB-aligned), 0 before the first slab.
static BASE: AtomicUsize = AtomicUsize::new(0);
/// Slabs committed so far.
static NEXT: AtomicUsize = AtomicUsize::new(0);
/// The empty slabs (their numbers) and how many.
static FREE: parking_lot::Mutex<(usize, [u32; SLABS])> = parking_lot::Mutex::new((0, [0; SLABS]));
/// Counts: blocks taken, slabs taken from the empty list, slabs committed anew, blocks too
/// large or slabs exhausted (taken from the heap instead).
pub static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

thread_local! {
    /// Inside a `Scope` and not paused.
    static IN: Cell<bool> = const { Cell::new(false) };
    /// This thread's slab: its base (0 none), the next free byte, the blocks taken from it.
    static CUR: Cell<(usize, usize, i64)> = const { Cell::new((0, 0, 0)) };
}

/// Blocks allocated on this thread go to its slab until the scope ends.
pub struct Scope(bool);

impl Scope {
    #[inline]
    pub fn enter() -> Scope {
        Scope(IN.with(|c| c.replace(true)))
    }
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        IN.with(|c| c.set(self.0));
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

/// An empty slab: one freed before, else one committed anew; 0 when none is left.
fn take() -> usize {
    {
        let mut f = FREE.lock();
        if f.0 > 0 {
            f.0 -= 1;
            let i = f.1[f.0] as usize;
            drop(f);
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
            return BASE.load(Ordering::Acquire) + i * SLAB;
        }
    }
    let b = base();
    if b == 0 {
        return 0;
    }
    let i = NEXT.fetch_add(1, Ordering::Relaxed);
    if i >= SLABS {
        return 0;
    }
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
    let s = b + i * SLAB;
    if unsafe { VirtualAlloc(s as _, SLAB, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return 0;
    }
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    s
}

/// A slab with every block freed back on the empty list (its count 0 again).
fn recycle(s: usize) {
    let i = (s - BASE.load(Ordering::Acquire)) / SLAB;
    let mut f = FREE.lock();
    let n = f.0;
    f.1[n] = i as u32;
    f.0 = n + 1;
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
    let committed = NEXT.load(Ordering::Relaxed).min(SLABS);
    let empty = FREE.lock().0;
    let c: [u64; 4] = std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed));
    format!(
        "{} MiB committed in {committed} slabs ({empty} empty now), {} blocks taken, slabs reused {} and committed {}, {} blocks to the heap for want of a slab",
        committed * SLAB >> 20,
        c[0],
        c[1],
        c[2],
        c[3]
    )
}
