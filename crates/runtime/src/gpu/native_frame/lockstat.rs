//! Counters of the live engine's short locks (the image store's mutex and the unrun book's read-write lock) and the epoch bookkeeping
//! of in-flight consumer calls (`Flight`). The world lock these replace was counted by `world_takes` and `world_wait_ms`; the same
//! numbers are kept per lock so the boot row says where a wait is.
//!
//! Cost. A take is one relaxed add, plus a `try_lock` first: only a take that finds the lock held reads the clock (the wait), and that wait is
//! booked by site and thread role. A small sample of image mutex takes also records hold time.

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

/// Take a timestamp on one of every 64 image mutex takes.
pub const HOLD_SAMPLE_PERIOD: u64 = 64;

/// The counters of one lock.
pub struct Stat {
    takes: AtomicU64,
    contended: AtomicU64,
    wait_us: AtomicU64,
    hold_sample_ns: AtomicU64,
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
        Stat { takes: AtomicU64::new(0), contended: AtomicU64::new(0), wait_us: AtomicU64::new(0), hold_sample_ns: AtomicU64::new(0), site }
    }

    /// A take is counted.
    #[inline]
    fn begin(&self) -> u64 {
        #[cfg(test)]
        nest_enter();
        self.takes.fetch_add(1, Ordering::Relaxed)
    }

    fn waited(&self, t: Instant) {
        let ns = t.elapsed().as_nanos() as u64;
        self.contended.fetch_add(1, Ordering::Relaxed);
        self.wait_us.fetch_add(ns / 1000, Ordering::Relaxed);
        super::flipstats::blocked(self.site, ns);
    }

    pub fn mutex<'a, T>(&'a self, m: &'a Mutex<T>) -> Timed<'a, MutexGuard<'a, T>> {
        let take = self.begin();
        let g = match m.try_lock() {
            Some(g) => g,
            None => {
                let w = Instant::now();
                let g = m.lock();
                self.waited(w);
                g
            }
        };
        let hold = (self.site == super::flipstats::SITE_IMG_LOCK && (take + 1) % HOLD_SAMPLE_PERIOD == 0)
            .then(|| (self, Instant::now()));
        Timed { g, hold }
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
        Timed { g, hold: None }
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
        Timed { g, hold: None }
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

    pub fn hold_sample_ns(&self) -> u64 {
        self.hold_sample_ns.load(Ordering::Relaxed)
    }

    pub fn contended(&self) -> u64 {
        self.contended.load(Ordering::Relaxed)
    }
}

/// A guard that holds a lock (a test build checks the lock order when it drops).
pub struct Timed<'a, G> {
    g: G,
    hold: Option<(&'a Stat, Instant)>,
}

impl<G> Drop for Timed<'_, G> {
    fn drop(&mut self) {
        if let Some((stat, since)) = self.hold {
            stat.hold_sample_ns.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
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

/// Images and bindless slots whose freeing waited for an in-flight call (`Flight`) after the device and the queues were done with them.
pub static EBR_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// What a live engine knows of its in-flight consumer calls: each queue slot keeps the tick of the OLDEST call still running on it and how many
/// calls are running on it (0 calls: outside a call). A thing buried (an image, a bindless slot) at tick `t` may be freed once every queue is
/// outside a call or entered it after `t`: no call that began earlier can hold its handle. Calls nest on a slot (a compute thread runs the
/// depth branch of a submission on the gfx slot while a gfx draw is inside its own call): the later entry keeps the older tick, and a leave
/// clears the slot only when the last call has left. One atomic add and one compare-and-swap per call.
pub struct Flight {
    ticks: AtomicU64,
    /// Per slot, one word: the oldest running call's tick in the high 48 bits and the number of running calls in the low 16 (0 = outside).
    entered: [AtomicU64; MAX_QUEUES],
}

impl Default for Flight {
    fn default() -> Flight {
        Flight { ticks: AtomicU64::new(1), entered: std::array::from_fn(|_| AtomicU64::new(0)) }
    }
}

const FLIGHT_DEPTH_BITS: u32 = 16;
const FLIGHT_DEPTH_MASK: u64 = (1 << FLIGHT_DEPTH_BITS) - 1;

impl Flight {
    /// Queue `slot` begins a consumer call. The first call on an idle slot stores its tick; a call that begins while another is running on the
    /// slot keeps the older tick and adds one to the slot's count.
    #[inline]
    pub fn enter(&self, slot: usize) {
        let t = self.ticks.fetch_add(1, Ordering::SeqCst) + 1;
        let word = &self.entered[slot];
        let mut old = word.load(Ordering::SeqCst);
        loop {
            let depth = old & FLIGHT_DEPTH_MASK;
            // An idle slot takes this call's tick; a busy one keeps its older tick and counts one more (saturating, never carrying into the tick).
            let next = if depth == 0 { (t << FLIGHT_DEPTH_BITS) | 1 } else { old + u64::from(depth < FLIGHT_DEPTH_MASK) };
            match word.compare_exchange_weak(old, next, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return,
                Err(seen) => old = seen,
            }
        }
    }

    /// Queue `slot` ends a consumer call: the slot is outside a call again only when no other call is running on it.
    #[inline]
    pub fn leave(&self, slot: usize) {
        let word = &self.entered[slot];
        let mut old = word.load(Ordering::SeqCst);
        loop {
            let depth = old & FLIGHT_DEPTH_MASK;
            let next = if depth <= 1 { 0 } else { old - 1 };
            match word.compare_exchange_weak(old, next, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return,
                Err(seen) => old = seen,
            }
        }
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
            v & FLIGHT_DEPTH_MASK == 0 || v >> FLIGHT_DEPTH_BITS > t
        })
    }

    /// The number of calls running on `slot` (a test and diagnostics read).
    #[cfg(test)]
    fn running(&self, slot: usize) -> u64 {
        self.entered[slot].load(Ordering::SeqCst) & FLIGHT_DEPTH_MASK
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

#[cfg(test)]
mod flight_tests {
    use super::*;
    use std::sync::Arc;

    /// A call on an idle slot behaves as before: the slot holds its tick, and a thing buried before it is not cleared until it leaves.
    #[test]
    fn flight_one_call_holds_its_tick_until_it_leaves() {
        let f = Flight::default();
        let before = f.now();
        f.enter(0);
        assert_eq!(f.running(0), 1);
        assert!(!f.clear(f.now()), "the call began at or before now");
        assert!(f.clear(before - 1), "a call that began after the burial does not hold it");
        f.leave(0);
        assert_eq!(f.running(0), 0);
        assert!(f.clear(f.now()));
    }

    /// Nested calls on one slot (a gfx draw and a compute thread's depth branch): the second keeps the older tick, and the first leave does not
    /// clear the slot.
    #[test]
    fn flight_nested_calls_keep_the_older_tick_and_clear_at_depth_zero() {
        let f = Flight::default();
        f.enter(1);
        let buried = f.now();
        f.enter(1);
        assert_eq!(f.running(1), 2);
        assert!(!f.clear(buried), "the older call still runs");
        f.leave(1);
        assert_eq!(f.running(1), 1);
        assert!(!f.clear(buried), "the outer call is still inside its call after the inner one left");
        f.leave(1);
        assert_eq!(f.running(1), 0);
        assert!(f.clear(buried));
    }

    /// Slots are independent, and a stray leave on an idle slot leaves it idle.
    #[test]
    fn flight_slots_are_independent_and_a_stray_leave_stays_idle() {
        let f = Flight::default();
        f.enter(0);
        f.leave(1);
        assert_eq!((f.running(0), f.running(1)), (1, 0));
        f.enter(1);
        f.leave(0);
        assert_eq!((f.running(0), f.running(1)), (0, 1));
        f.leave(1);
        assert!(f.clear(f.now()));
    }

    /// Calls entering and leaving on one slot from many threads end with the slot idle.
    #[test]
    fn flight_threads_nesting_on_one_slot_end_idle() {
        let f = Arc::new(Flight::default());
        let threads: Vec<_> = (0..4).map(|_| {
            let f = f.clone();
            std::thread::spawn(move || for _ in 0..2000 { f.enter(2); f.enter(2); f.leave(2); f.leave(2); })
        }).collect();
        for t in threads { t.join().unwrap(); }
        assert_eq!(f.running(2), 0);
        assert!(f.clear(f.now()));
    }
}
