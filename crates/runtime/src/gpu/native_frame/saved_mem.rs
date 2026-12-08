//! The saved frame's memory, as the file host serves it: every saved block in one table, read by pointer.
//!
//! A block is guest memory at a 64 KiB aligned address (`BLOCK` bytes). `SavedMem` finds a block with two array
//! indexings (4 GiB region, then block; no hashing, no lock) and a block holds its 64 KiB of bytes in place, so a read
//! is a bounds check and a load, and a command buffer or a register table can be handed out as one view.
//!
//! What a block knows, byte by byte:
//! - the saved bytes at its start (`len` of them), once its saved data is merged in (`resolve`: the first read that
//!   needs a saved byte it does not have yet inflates the block, as the old host did; a write alone does not). The block
//!   memory is the only copy of them in the process: the inflated bytes are not kept, and `restore` takes the saved bytes
//!   of a block a write touched from the save again;
//! - the bytes the replay wrote (`bits`, one bit per byte, made with the first write): known, whatever the saved data says.
//! Every other byte is unknown: a read of it returns zero and is a named hole (the file host does that, in `gather`).
//! `restore` puts a block back as it was at the start of the frame (only the 4 KiB pages a write touched).

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};

pub const BLOCK: usize = 65536;
pub(super) const BLOCK_MASK: u64 = !(BLOCK as u64 - 1);
const PAGE: usize = 4096;
/// 4 GiB regions below the end of the guest range; an address beyond it goes to the side table.
const L1_N: usize = 2048;
const L2_N: usize = 65536;

/// What a block's saved data turned out to be (set once, by `resolve`).
pub(super) struct Info {
    /// Why the bytes the block does not know are unknown (the hole's name) and the detail the hole line carries.
    pub kind: &'static str,
    pub detail: String,
}

pub(super) struct Blk {
    mem: *mut u8,
    /// One bit per byte: written by the replay. Made by the first write: a block the replay only reads holds none.
    bits: std::sync::OnceLock<Box<[AtomicU64]>>,
    /// The saved bytes in `mem` (0 until merged).
    len: AtomicU32,
    /// 0: the saved data is not merged yet (a listed block only written so far), 1: resolved.
    state: AtomicU8,
    /// The hash the frame lists for this block; None: not listed.
    pub hash: Option<u64>,
    info: std::sync::OnceLock<Info>,
    /// Set by a reset that could not read the block's saved bytes again: from then on the block holds none (`len` is 0), and
    /// this names why its unwritten bytes are unknown (`HOLE_BLOCK_UNREADABLE`, the reason).
    lost: std::sync::OnceLock<Info>,
    /// 4 KiB pages written since the frame started.
    dirty: AtomicU16,
}

unsafe impl Send for Blk {}
unsafe impl Sync for Blk {}

fn layout() -> Layout {
    Layout::from_size_align(BLOCK, PAGE).unwrap()
}

impl Blk {
    pub fn new(hash: Option<u64>, unsaved: &'static str) -> Box<Blk> {
        let mem = unsafe { alloc_zeroed(layout()) };
        assert!(!mem.is_null(), "out of memory for a saved block");
        let b = Box::new(Blk {
            mem,
            bits: std::sync::OnceLock::new(),
            len: AtomicU32::new(0),
            state: AtomicU8::new(0),
            hash,
            info: std::sync::OnceLock::new(),
            lost: std::sync::OnceLock::new(),
            dirty: AtomicU16::new(0),
        });
        if hash.is_none() {
            // Nothing to merge: resolved from the start.
            let _ = b.info.set(Info { kind: unsaved, detail: String::new() });
            b.state.store(1, Ordering::Release);
        }
        b
    }

    #[inline]
    pub fn resolved(&self) -> bool {
        self.state.load(Ordering::Acquire) != 0
    }

    pub fn info(&self) -> Option<&Info> {
        self.lost.get().or_else(|| self.info.get())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len.load(Ordering::Acquire) as usize
    }

    #[inline]
    pub fn ptr(&self, off: usize) -> *mut u8 {
        unsafe { self.mem.add(off) }
    }

    /// Bytes `off..off + n` all written by the replay.
    pub fn bits_all(&self, off: usize, n: usize) -> bool {
        if n == 0 {
            return true;
        }
        let Some(bits) = self.bits.get() else {
            return false;
        };
        let (mut i, end) = (off, off + n);
        while i < end {
            let (w, b0) = (i >> 6, i & 63);
            let take = (64 - b0).min(end - i);
            let mask = if take == 64 { !0u64 } else { ((1u64 << take) - 1) << b0 };
            if bits[w].load(Ordering::Acquire) & mask != mask {
                return false;
            }
            i += take;
        }
        true
    }

    #[inline]
    pub fn bit(&self, i: usize) -> bool {
        self.bits.get().is_some_and(|b| b[i >> 6].load(Ordering::Acquire) >> (i & 63) & 1 != 0)
    }

    fn set_bits(&self, off: usize, n: usize) {
        let bits = self.bits.get_or_init(|| (0..BLOCK / 64).map(|_| AtomicU64::new(0)).collect());
        let (mut i, end) = (off, off + n);
        while i < end {
            let (w, b0) = (i >> 6, i & 63);
            let take = (64 - b0).min(end - i);
            let mask = if take == 64 { !0u64 } else { ((1u64 << take) - 1) << b0 };
            bits[w].fetch_or(mask, Ordering::Release);
            i += take;
        }
    }

    /// Bytes `off..off + n` are known: saved, or written.
    #[inline]
    pub fn known_range(&self, off: usize, n: usize) -> bool {
        let len = self.len();
        if off + n <= len {
            return true;
        }
        let lo = off.max(len);
        self.bits_all(lo, off + n - lo)
    }

    fn mark_dirty(&self, off: usize, n: usize) {
        let (first, last) = (off / PAGE, (off + n - 1) / PAGE);
        let mask = (0xFFFFu32 << first) & (0xFFFFu32 >> (15 - last));
        self.dirty.fetch_or(mask as u16, Ordering::Relaxed);
    }

    /// Writes `data` at `off` (all of it known afterwards).
    pub fn write(&self, off: usize, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        debug_assert!(off + data.len() <= BLOCK);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.mem.add(off), data.len()) };
        self.mark_dirty(off, data.len());
        self.set_bits(off, data.len());
    }

    /// Writes the bytes of `data` flagged in `known` (the others stay as they are, unknown or not).
    pub fn write_known(&self, off: usize, data: &[u8], known: &[bool]) {
        let mut k = 0;
        while k < data.len() {
            if !known[k] {
                k += 1;
                continue;
            }
            let s = k;
            while k < data.len() && known[k] {
                k += 1;
            }
            self.write(off + s, &data[s..k]);
        }
    }

    /// Merges the saved bytes in (never over a byte the replay wrote) and records what the block is. The bytes are copied
    /// into the block's own memory and not kept. Under the host's lock only.
    pub fn resolve(&self, got: Result<Vec<u8>, (&'static str, String)>, unsaved: &'static str) {
        if self.resolved() {
            return;
        }
        match got {
            Ok(d) => {
                let n = d.len().min(BLOCK);
                if self.dirty.load(Ordering::Relaxed) == 0 {
                    unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), self.mem, n) };
                } else {
                    for i in 0..n {
                        if !self.bit(i) {
                            unsafe { *self.mem.add(i) = d[i] };
                        }
                    }
                }
                let _ = self.info.set(Info { kind: unsaved, detail: String::new() });
                self.len.store(n as u32, Ordering::Release);
            }
            Err((kind, why)) => {
                let _ = self.info.set(Info { kind, detail: why });
            }
        }
        self.state.store(1, Ordering::Release);
    }

    /// [`Blk::resolve`] for bytes the caller already has inflated (no copy of them is made first): the block's own memory takes
    /// them. A block the replay has written into is not resolved this way (`resolve` merges under the written bytes).
    pub fn resolve_slice(&self, d: &[u8], unsaved: &'static str) {
        if self.resolved() || self.dirty.load(Ordering::Relaxed) != 0 {
            return;
        }
        let n = d.len().min(BLOCK);
        unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), self.mem, n) };
        let _ = self.info.set(Info { kind: unsaved, detail: String::new() });
        self.len.store(n as u32, Ordering::Release);
        self.state.store(1, Ordering::Release);
    }

    /// Puts the pages a write touched back as the frame started. `saved` gives the block's saved bytes again (from the save
    /// by the hash the frame lists for it), asked for only when a page of a block with saved bytes was touched.
    fn restore(&self, saved: &dyn Fn(u64) -> Result<Vec<u8>, String>) {
        let dirty = self.dirty.swap(0, Ordering::Relaxed);
        if dirty == 0 {
            return;
        }
        let have_len = self.len();
        let again;
        let saved: &[u8] = match self.hash {
            Some(h) if have_len > 0 => match saved(h) {
                Ok(v) => {
                    again = v;
                    again.as_slice()
                }
                Err(why) => {
                    // The saved bytes cannot be read again: the block holds none from now on (every byte the replay did not write is
                    // unknown, a named hole), logged once for the block.
                    if self.lost.set(Info { kind: super::file_host::HOLE_BLOCK_UNREADABLE, detail: why.clone() }).is_ok() {
                        crate::warn!("native replay: a saved block that inflated before does not inflate again at a reset ({why}): its bytes are unknown from now on ({})", super::file_host::HOLE_BLOCK_UNREADABLE);
                    }
                    self.len.store(0, Ordering::Release);
                    &[]
                }
            },
            _ => &[],
        };
        for p in 0..16usize {
            if dirty >> p & 1 == 0 {
                continue;
            }
            let (lo, hi) = (p * PAGE, (p + 1) * PAGE);
            let have = saved.len().clamp(lo, hi) - lo;
            unsafe {
                std::ptr::copy_nonoverlapping(saved.as_ptr().add(lo.min(saved.len())), self.mem.add(lo), have);
                std::ptr::write_bytes(self.mem.add(lo + have), 0, PAGE - have);
            }
            if let Some(bits) = self.bits.get() {
                for w in &bits[lo / 64..hi / 64] {
                    w.store(0, Ordering::Release);
                }
            }
        }
    }
}

impl Drop for Blk {
    fn drop(&mut self) {
        unsafe { dealloc(self.mem, layout()) };
    }
}

type L2 = [AtomicPtr<Blk>; L2_N];

#[derive(Default)]
struct Own {
    blocks: Vec<Box<Blk>>,
    tables: Vec<Box<L2>>,
    /// Blocks beyond the guest range (a stray write; the lookup takes the lock).
    side: HashMap<u64, Box<Blk>>,
}

pub(super) struct SavedMem {
    l1: Box<[AtomicPtr<L2>]>,
    own: parking_lot::Mutex<Own>,
}

unsafe impl Send for SavedMem {}
unsafe impl Sync for SavedMem {}

impl SavedMem {
    pub fn new() -> SavedMem {
        SavedMem { l1: (0..L1_N).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect(), own: Default::default() }
    }

    /// The block holding `a`, if one exists.
    #[inline]
    pub fn find(&self, a: u64) -> Option<&Blk> {
        let r = (a >> 32) as usize;
        if r < L1_N {
            let t = self.l1[r].load(Ordering::Acquire);
            if t.is_null() {
                return None;
            }
            let p = unsafe { &*t }[((a >> 16) & 0xFFFF) as usize].load(Ordering::Acquire);
            return unsafe { p.as_ref() };
        }
        let g = self.own.lock();
        g.side.get(&(a & BLOCK_MASK)).map(|b| unsafe { &*(&**b as *const Blk) })
    }

    /// The block holding `a`, made by `make` when there is none.
    pub fn get_or_insert(&self, a: u64, make: impl FnOnce() -> Box<Blk>) -> &Blk {
        let r = (a >> 32) as usize;
        let mut g = self.own.lock();
        if r >= L1_N {
            let b = g.side.entry(a & BLOCK_MASK).or_insert_with(make);
            return unsafe { &*(&**b as *const Blk) };
        }
        let mut t = self.l1[r].load(Ordering::Acquire);
        if t.is_null() {
            let v: Vec<AtomicPtr<Blk>> = (0..L2_N).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect();
            let mut table: Box<L2> = v.into_boxed_slice().try_into().ok().unwrap();
            t = &mut *table as *mut L2;
            g.tables.push(table);
            self.l1[r].store(t, Ordering::Release);
        }
        let slot = &unsafe { &*t }[((a >> 16) & 0xFFFF) as usize];
        let p = slot.load(Ordering::Acquire);
        if let Some(b) = unsafe { p.as_ref() } {
            return b;
        }
        let mut b = make();
        let ptr = &mut *b as *mut Blk;
        g.blocks.push(b);
        slot.store(ptr, Ordering::Release);
        unsafe { &*ptr }
    }

    /// Every block back as the frame started.
    pub fn restore(&self, saved: &dyn Fn(u64) -> Result<Vec<u8>, String>) {
        let g = self.own.lock();
        for b in g.blocks.iter().chain(g.side.values()) {
            b.restore(saved);
        }
    }

    /// Drops every block (another frame's list follows).
    pub fn clear(&self) {
        let mut g = self.own.lock();
        for t in &self.l1 {
            t.store(std::ptr::null_mut(), Ordering::Release);
        }
        *g = Own::default();
    }
}
