//! Bounded storage for immutable versions, with an exclusive fast path.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::ptr::NonNull;

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

// Windows supplies demand-zero committed pages. Payload memory enters the
// working set only when a claim reads or writes a slot.
pub(in crate::gpu::native_pass) struct DemandZero<T> {
    ptr: NonNull<T>,
    len: usize,
}

unsafe impl<T: Send> Send for DemandZero<T> {}
unsafe impl<T: Sync> Sync for DemandZero<T> {}

impl<T> DemandZero<T> {
    /// The caller guarantees that an all-zero bit pattern is a valid T.
    pub(in crate::gpu::native_pass) unsafe fn new(len: usize) -> Self {
        unsafe { Self::try_new(len) }.unwrap_or_else(|| {
            let layout = std::alloc::Layout::array::<T>(len).expect("diagnostic slot size");
            std::alloc::handle_alloc_error(layout)
        })
    }

    /// The caller guarantees that an all-zero bit pattern is a valid T.
    pub(in crate::gpu::native_pass) unsafe fn try_new(len: usize) -> Option<Self> {
        let layout = std::alloc::Layout::array::<T>(len).ok()?;
        if layout.size() == 0 {
            return Some(Self { ptr: NonNull::dangling(), len });
        }
        assert!(layout.align() <= 4096);
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), layout.size(), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        Some(Self { ptr: NonNull::new(ptr.cast())?, len })
    }
}

impl<T> Deref for DemandZero<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for DemandZero<T> {
    fn drop(&mut self) {
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len));
            if self.len != 0 && size_of::<T>() != 0 {
                VirtualFree(self.ptr.as_ptr().cast(), 0, MEM_RELEASE);
            }
        }
    }
}
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

struct Slot<T> {
    refs: AtomicUsize,
    data: UnsafeCell<MaybeUninit<T>>,
}

pub(super) struct Pool<T> {
    free: Box<[AtomicU64]>,
    available: Box<[AtomicU64]>,
    next_summary: AtomicUsize,
    slots: DemandZero<Slot<T>>,
    live: &'static AtomicUsize,
    high_water: &'static AtomicUsize,
}

// A claimed slot has one writer until published through its owning handle.
// Shared handles expose only immutable borrows.
unsafe impl<T: Send + Sync> Sync for Pool<T> {}

impl<T> Pool<T> {
    pub(super) fn new(capacity: usize, live: &'static AtomicUsize, high_water: &'static AtomicUsize) -> Self {
        let free = (0..capacity.div_ceil(64)).map(|i| {
            AtomicU64::new(u64::MAX >> (64 - (capacity - i * 64).min(64)))
        }).collect();
        let available = (0..capacity.div_ceil(4096)).map(|i| {
            let words = (capacity - i * 4096).div_ceil(64).min(64);
            AtomicU64::new(u64::MAX >> (64 - words))
        }).collect();
        // Zero references and uninitialized payload are a vacant slot.
        let slots = unsafe { DemandZero::new(capacity) };
        Self { free, available, next_summary: AtomicUsize::new(0), slots, live, high_water }
    }

    pub(super) fn bytes(&self) -> usize {
        (self.free.len() + self.available.len()) * size_of::<AtomicU64>() + self.slots.len() * size_of::<Slot<T>>()
    }

    pub(super) fn reserve(&'static self, value: T) -> Option<Handle<T>> {
        self.reserve_with(|| Some(value))
    }

    pub(super) fn reserve_with(&'static self, value: impl FnOnce() -> Option<T>) -> Option<Handle<T>> {
        let index = self.claim()?;
        let Some(value) = value() else {
            self.release(index);
            return None;
        };
        let slot = &self.slots[index];
        // The bitmap excludes every other handle until the final release.
        unsafe { (*slot.data.get()).write(value) };
        slot.refs.store(1, Relaxed);
        let live = self.live.fetch_add(1, Relaxed) + 1;
        self.high_water.fetch_max(live, Relaxed);
        Some(Handle { pool: self, index })
    }

    fn claim(&self) -> Option<usize> {
        let start = self.next_summary.load(Relaxed);
        for step in 0..self.available.len() {
            let group = (start + step) % self.available.len();
            let summary = &self.available[group];
            let mut candidates = summary.load(Relaxed);
            while candidates != 0 {
                let offset = candidates.trailing_zeros() as usize;
                let word_flag = 1 << offset;
                candidates &= !word_flag;
                let word = group * 64 + offset;
                let leaf = &self.free[word];
                let mut free = leaf.load(Relaxed);
                // A collision may try another free bit, but never waits for
                // someone to return a cell.
                for _ in 0..2 {
                    if free == 0 { break; }
                    let bit = free.trailing_zeros() as usize;
                    let flag = 1 << bit;
                    let prior = leaf.fetch_and(!flag, Acquire);
                    if prior & flag != 0 {
                        if prior == flag {
                            summary.fetch_and(!word_flag, AcqRel);
                            // A simultaneous release may have reopened the word.
                            if leaf.load(Acquire) != 0 {
                                summary.fetch_or(word_flag, Release);
                            }
                        }
                        if group != start {
                            self.next_summary.store(group, Relaxed);
                        }
                        return Some(word * 64 + bit);
                    }
                    free = prior;
                }
            }
        }
        None
    }

    fn release(&self, index: usize) {
        let word = index / 64;
        if self.free[word].fetch_or(1 << (index % 64), Release) == 0 {
            self.available[word / 64].fetch_or(1 << (word % 64), Release);
        }
    }

}

pub(super) struct Handle<T: 'static> {
    pool: &'static Pool<T>,
    index: usize,
}

impl<T> Handle<T> {
    pub(super) fn unique_ptr(&mut self) -> Option<*mut T> {
        let slot = &self.pool.slots[self.index];
        (slot.refs.load(Acquire) == 1).then(|| slot.data.get().cast::<T>())
    }

    pub(super) fn get_mut(&mut self) -> Option<&mut T> {
        // There is no other handle, and borrowing this one excludes a clone.
        Some(unsafe { &mut *self.unique_ptr()? })
    }
}

impl<T> Deref for Handle<T> {
    type Target = T;
    fn deref(&self) -> &T {
        // This handle keeps the slot initialized and prevents mutation.
        unsafe { (*self.pool.slots[self.index].data.get()).assume_init_ref() }
    }
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        self.pool.slots[self.index].refs.fetch_add(1, Relaxed);
        Self { pool: self.pool, index: self.index }
    }
}

impl<T> Drop for Handle<T> {
    fn drop(&mut self) {
        let slot = &self.pool.slots[self.index];
        if slot.refs.fetch_sub(1, AcqRel) == 1 {
            unsafe { (*slot.data.get()).assume_init_drop() };
            self.pool.live.fetch_sub(1, Relaxed);
            self.pool.release(self.index);
        }
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Handle<T> {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.deref().fmt(out)
    }
}

impl<T: PartialEq> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        (std::ptr::eq(self.pool, other.pool) && self.index == other.index)
            || self.deref() == other.deref()
    }
}

impl<T: Eq> Eq for Handle<T> {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    #[test]
    fn interleaved_pools_reach_the_full_capacity_and_reuse_earlier_words() {
        static BIG: OnceLock<Pool<usize>> = OnceLock::new();
        static SMALL: OnceLock<Pool<usize>> = OnceLock::new();
        static LIVE: AtomicUsize = AtomicUsize::new(0);
        static PEAK: AtomicUsize = AtomicUsize::new(0);
        let capacity = 4160;
        let big = BIG.get_or_init(|| Pool::new(capacity, &LIVE, &PEAK));
        let small = SMALL.get_or_init(|| Pool::new(1, &LIVE, &PEAK));
        let mut handles: Vec<_> = (0..capacity).map(|i| {
            let _small = small.reserve(i).unwrap();
            big.reserve(i).unwrap()
        }).collect();
        assert!(big.reserve(0).is_none());
        drop(handles.swap_remove(0));
        assert!(big.reserve(capacity).is_some());
    }
}
