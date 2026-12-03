//! Bounded storage for immutable versions, with an exclusive fast path.

use std::cell::{Cell, UnsafeCell};
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

thread_local! {
    static NEXT_WORD: Cell<usize> = const { Cell::new(0) };
}

struct Slot<T> {
    refs: AtomicUsize,
    data: UnsafeCell<MaybeUninit<T>>,
}

pub(super) struct Pool<T> {
    free: Box<[AtomicU64]>,
    slots: Box<[Slot<T>]>,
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
        let slots = (0..capacity).map(|_| Slot {
            refs: AtomicUsize::new(0), data: UnsafeCell::new(MaybeUninit::uninit()),
        }).collect();
        Self { free, slots, live, high_water }
    }

    pub(super) fn bytes(&self) -> usize {
        self.free.len() * size_of::<AtomicU64>() + self.slots.len() * size_of::<Slot<T>>()
    }

    pub(super) fn reserve(&'static self, value: T) -> Option<Handle<T>> {
        self.reserve_with(|| Some(value))
    }

    pub(super) fn reserve_with(&'static self, value: impl FnOnce() -> Option<T>) -> Option<Handle<T>> {
        let start = NEXT_WORD.get() % self.free.len();
        for step in 0..self.free.len().min(64) {
            let word = (start + step) % self.free.len();
            let free = &self.free[word];
            let candidates = free.load(Relaxed);
            if candidates == 0 {
                continue;
            }
            let bit = candidates.trailing_zeros() as usize;
            let mask = 1 << bit;
            if free.fetch_and(!mask, Acquire) & mask == 0 {
                continue;
            }
            NEXT_WORD.set(word);
            let index = word * 64 + bit;
            let slot = &self.slots[index];
            // The bitmap excludes every other handle until the final release.
            let Some(value) = value() else {
                free.fetch_or(mask, Release);
                return None;
            };
            unsafe { (*slot.data.get()).write(value) };
            slot.refs.store(1, Relaxed);
            let live = self.live.fetch_add(1, Relaxed) + 1;
            self.high_water.fetch_max(live, Relaxed);
            return Some(Handle { pool: self, index });
        }
        None
    }
}

pub(super) struct Handle<T: 'static> {
    pool: &'static Pool<T>,
    index: usize,
}

impl<T> Handle<T> {
    pub(super) fn get_mut(&mut self) -> Option<&mut T> {
        let slot = &self.pool.slots[self.index];
        if slot.refs.load(Acquire) != 1 {
            return None;
        }
        // There is no other handle, and borrowing this one excludes a clone.
        Some(unsafe { (*slot.data.get()).assume_init_mut() })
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
            self.pool.free[self.index / 64].fetch_or(1 << (self.index % 64), Release);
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
