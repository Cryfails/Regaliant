//! Counters of the live engine's short locks (the image store's mutex and the unrun book's read-write lock) and the epoch bookkeeping
//! of in-flight consumer calls (`Flight`). The world lock these replace was counted by `world_takes` and `world_wait_ms`; the same
//! numbers are kept per lock so the boot row says where a wait is.
//!
//! Cost. A take is one relaxed add, plus a `try_lock` first: only a take that finds the lock held reads the clock (the wait), and that wait is
//! booked by site and thread role in `flipstats`. Nothing else reads a clock (the hold-time sampler and the per-call clocks of the first
//! measuring rounds were test instruments and are gone).

use super::submit::MAX_QUEUES;
use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// Lock order (a test build checks it): a queue's recorder first, then the image store or the book, never both nested, then the leaf locks
/// (arena, word book, image life, bindless table, ring). A thread that takes the image store or the book while holding one of them panics.
#[cfg(test)]
thread_local! {
    static HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn nest_enter() {
    HELD.with(|h| {
        assert_eq!(h.get(), 0, "lock order: the image store and the book are never held together");
        h.set(h.get() + 1);
    });
}

#[cfg(test)]
fn nest_leave() {
    HELD.with(|h| h.set(h.get().saturating_sub(1)));
}

/// The counters of one lock.
pub struct Stat {
    takes: AtomicU64,
    contended: AtomicU64,
    wait_us: AtomicU64,
    /// The `flipstats` site a wait for this lock is booked at.
    site: usize,
}

impl Default for Stat {
    fn default() -> Stat {
        Stat::new(super::flipstats::SITE_IMG_LOCK)
    }
}

impl Stat {
    pub const fn new(site: usize) -> Stat {
        Stat { takes: AtomicU64::new(0), contended: AtomicU64::new(0), wait_us: AtomicU64::new(0), site }
    }

    /// A take is counted.
    #[inline]
    fn begin(&self) {
        #[cfg(test)]
        nest_enter();
        self.takes.fetch_add(1, Ordering::Relaxed);
    }

    fn waited(&self, t: Instant) {
        let ns = t.elapsed().as_nanos() as u64;
        self.contended.fetch_add(1, Ordering::Relaxed);
        self.wait_us.fetch_add(ns / 1000, Ordering::Relaxed);
        super::flipstats::blocked(self.site, ns);
    }

    pub fn mutex<'a, T>(&'a self, m: &'a Mutex<T>) -> Timed<'a, MutexGuard<'a, T>> {
        self.begin();
        let g = match m.try_lock() {
            Some(g) => g,
            None => {
                let w = Instant::now();
                let g = m.lock();
                self.waited(w);
                g
            }
        };
        Timed { g, _stat: std::marker::PhantomData }
    }

    pub fn read<'a, T>(&'a self, l: &'a RwLock<T>) -> Timed<'a, RwLockReadGuard<'a, T>> {
        self.begin();
        let g = match l.try_read() {
            Some(g) => g,
            None => {
                let w = Instant::now();
                let g = l.read();
                self.waited(w);
                g
            }
        };
        Timed { g, _stat: std::marker::PhantomData }
    }

    pub fn write<'a, T>(&'a self, l: &'a RwLock<T>) -> Timed<'a, RwLockWriteGuard<'a, T>> {
        self.begin();
        let g = match l.try_write() {
            Some(g) => g,
            None => {
                let w = Instant::now();
                let g = l.write();
                self.waited(w);
                g
            }
        };
        Timed { g, _stat: std::marker::PhantomData }
    }

    /// `takes=.. contended=.. wait_ms=..`
    pub fn text(&self, prefix: &str) -> String {
        format!(
            "{prefix}_takes={} {prefix}_contended={} {prefix}_wait_ms={}",
            self.takes.load(Ordering::Relaxed),
            self.contended.load(Ordering::Relaxed),
            self.wait_us.load(Ordering::Relaxed) / 1000
        )
    }

    pub fn takes(&self) -> u64 {
        self.takes.load(Ordering::Relaxed)
    }

    pub fn wait_ms(&self) -> u64 {
        self.wait_us.load(Ordering::Relaxed) / 1000
    }

    pub fn contended(&self) -> u64 {
        self.contended.load(Ordering::Relaxed)
    }
}

/// A guard that holds a lock (a test build checks the lock order when it drops).
pub struct Timed<'a, G> {
    g: G,
    _stat: std::marker::PhantomData<&'a Stat>,
}

impl<G> Drop for Timed<'_, G> {
    fn drop(&mut self) {
        #[cfg(test)]
        nest_leave();
    }
}

impl<G: Deref> Deref for Timed<'_, G> {
    type Target = G::Target;
    fn deref(&self) -> &G::Target {
        &self.g
    }
}

impl<G: DerefMut> DerefMut for Timed<'_, G> {
    fn deref_mut(&mut self) -> &mut G::Target {
        &mut self.g
    }
}

/// The image store's mutex, the book's read and write takes.
pub struct Locks {
    pub img: Stat,
    pub book_r: Stat,
    pub book_w: Stat,
}

impl Default for Locks {
    fn default() -> Locks {
        use super::flipstats::{SITE_BOOK_LOCK, SITE_IMG_LOCK};
        Locks { img: Stat::new(SITE_IMG_LOCK), book_r: Stat::new(SITE_BOOK_LOCK), book_w: Stat::new(SITE_BOOK_LOCK) }
    }
}

impl Locks {
    /// The time every take has waited for the image store and the book so far (microseconds).
    pub fn wait_us_total(&self) -> u64 {
        self.img.wait_us.load(Ordering::Relaxed) + self.book_r.wait_us.load(Ordering::Relaxed) + self.book_w.wait_us.load(Ordering::Relaxed)
    }
}

/// Counters that are not a lock: the flips, the time of a queue's consumer calls, the refusals and deferrals the short locks added.
#[derive(Default)]
pub struct Counts {
    pub flips: AtomicU64,
    pub flip_us: AtomicU64,
    /// Per queue slot: consumer calls.
    pub calls: [AtomicU64; MAX_QUEUES],
    /// Draw lanes made (one per queue that drew).
    pub draw_lanes: AtomicU64,
}

/// A grow or replace of a surface another queue's in-flight call holds, refused or found after the fact (`surface_reshape_in_use`).
pub static RESHAPE_IN_USE: AtomicU64 = AtomicU64::new(0);
/// Images and bindless slots whose freeing waited for an in-flight call (`Flight`) after the device and the queues were done with them.
pub static EBR_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// What a live engine knows of its in-flight consumer calls: each queue stores the tick it entered its current call (0 outside a call).
/// A thing buried (an image, a bindless slot) at tick `t` may be freed once every queue is outside a call or entered it after `t`: no call
/// that began earlier can hold its handle. One atomic add and one store per call.
pub struct Flight {
    ticks: AtomicU64,
    entered: [AtomicU64; MAX_QUEUES],
}

impl Default for Flight {
    fn default() -> Flight {
        Flight { ticks: AtomicU64::new(1), entered: std::array::from_fn(|_| AtomicU64::new(0)) }
    }
}

impl Flight {
    /// Queue `slot` begins a consumer call; the tick it entered at (the value `leave` is told of nothing: a call ends with `leave`).
    #[inline]
    pub fn enter(&self, slot: usize) {
        let t = self.ticks.fetch_add(1, Ordering::SeqCst) + 1;
        self.entered[slot].store(t, Ordering::SeqCst);
    }

    #[inline]
    pub fn leave(&self, slot: usize) {
        self.entered[slot].store(0, Ordering::SeqCst);
    }

    /// The tick a thing buried now is stamped with.
    #[inline]
    pub fn now(&self) -> u64 {
        self.ticks.load(Ordering::SeqCst)
    }

    /// Whether no call that began at or before tick `t` is still running (every queue is outside a call or entered after `t`).
    pub fn clear(&self, t: u64) -> bool {
        self.entered.iter().all(|e| {
            let v = e.load(Ordering::SeqCst);
            v == 0 || v > t
        })
    }
}

/// The scope of one consumer call: `enter` now, `leave` when it drops.
pub struct InCall<'a> {
    flight: &'a Flight,
    slot: usize,
}

impl<'a> InCall<'a> {
    pub fn new(flight: &'a Flight, slot: usize) -> InCall<'a> {
        flight.enter(slot);
        InCall { flight, slot }
    }
}

impl Drop for InCall<'_> {
    fn drop(&mut self) {
        self.flight.leave(self.slot);
    }
}

/// A cheap flag: set once something is on the book (the read lock is skipped while it is clear).
#[derive(Default)]
pub struct Flag(AtomicBool);

impl Flag {
    pub fn set(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn get(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}
