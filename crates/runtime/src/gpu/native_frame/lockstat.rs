//! Counters of the live engine's short locks (the image store's mutex and the unrun book's read-write lock) and the epoch bookkeeping
//! of in-flight consumer calls (`Flight`). The world lock these replace was counted by `world_takes` and `world_wait_ms`; the same
//! numbers are kept per lock so the boot row says where a wait is.
//!
//! Cost. A take is one relaxed add, plus a `try_lock` first: only a take that finds the lock held reads the clock (the wait). The
//! HOLD time is sampled, one take in 64 (two clock reads, about 1 ns a take on average), and a consumer call's time costs two clock reads
//! a call; both are OFF unless the measuring boot sets `DS_LIVE_COSTS=1` (one cached bool read per take when off). The
//! row prints the sampled hold scaled by the take count (an estimate, said so by the field name `hold_ms_est`). The same switch turns on the
//! per-flip cost vector, the per-call clock reads and the GPU timestamps (`gputime`): the instruments of a measuring boot, not of play.

use super::submit::MAX_QUEUES;
use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// One take in this many has its hold time measured (when the switch is on).
const SAMPLE: u64 = 64;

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

/// Whether the cost instruments are on: `DS_LIVE_COSTS=1` (read once). OFF by default: the engine's shipping path then reads no clock
/// for them and records no timestamp (what is counted always is one relaxed add per take or per wait, and the flips).
pub fn timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LIVE_COSTS").is_ok_and(|v| v.trim() == "1"))
}

/// The counters of one lock.
#[derive(Default)]
pub struct Stat {
    takes: AtomicU64,
    contended: AtomicU64,
    wait_us: AtomicU64,
    /// Sampled holds: their number, their total time and the longest.
    samples: AtomicU64,
    hold_us: AtomicU64,
    hold_max_us: AtomicU64,
}

impl Stat {
    pub const fn new() -> Stat {
        Stat { takes: AtomicU64::new(0), contended: AtomicU64::new(0), wait_us: AtomicU64::new(0), samples: AtomicU64::new(0), hold_us: AtomicU64::new(0), hold_max_us: AtomicU64::new(0) }
    }

    /// A take is counted; returns the clock when this take is one whose hold is measured.
    #[inline]
    fn begin(&self) -> Option<Instant> {
        #[cfg(test)]
        nest_enter();
        let n = self.takes.fetch_add(1, Ordering::Relaxed);
        (n % SAMPLE == 0 && timing()).then(Instant::now)
    }

    fn waited(&self, t: Instant) {
        let us = t.elapsed().as_micros() as u64;
        self.contended.fetch_add(1, Ordering::Relaxed);
        self.wait_us.fetch_add(us, Ordering::Relaxed);
    }

    fn held(&self, t: Instant) {
        let us = t.elapsed().as_micros() as u64;
        self.samples.fetch_add(1, Ordering::Relaxed);
        self.hold_us.fetch_add(us, Ordering::Relaxed);
        self.hold_max_us.fetch_max(us, Ordering::Relaxed);
    }

    pub fn mutex<'a, T>(&'a self, m: &'a Mutex<T>) -> Timed<'a, MutexGuard<'a, T>> {
        let t = self.begin();
        let g = match m.try_lock() {
            Some(g) => g,
            None => {
                let w = Instant::now();
                let g = m.lock();
                self.waited(w);
                g
            }
        };
        Timed { g, stat: self, t }
    }

    pub fn read<'a, T>(&'a self, l: &'a RwLock<T>) -> Timed<'a, RwLockReadGuard<'a, T>> {
        let t = self.begin();
        let g = match l.try_read() {
            Some(g) => g,
            None => {
                let w = Instant::now();
                let g = l.read();
                self.waited(w);
                g
            }
        };
        Timed { g, stat: self, t }
    }

    pub fn write<'a, T>(&'a self, l: &'a RwLock<T>) -> Timed<'a, RwLockWriteGuard<'a, T>> {
        let t = self.begin();
        let g = match l.try_write() {
            Some(g) => g,
            None => {
                let w = Instant::now();
                let g = l.write();
                self.waited(w);
                g
            }
        };
        Timed { g, stat: self, t }
    }

    /// `takes=.. contended=.. wait_ms=.. hold_ms_est=.. hold_max_us=..` (the hold fields are 0 without `DS_LIVE_COSTS=1`).
    pub fn text(&self, prefix: &str) -> String {
        let (n, s) = (self.takes.load(Ordering::Relaxed), self.samples.load(Ordering::Relaxed));
        let est = if s == 0 { 0 } else { (self.hold_us.load(Ordering::Relaxed) as u128 * u128::from(n) / u128::from(s) / 1000) as u64 };
        format!(
            "{prefix}_takes={n} {prefix}_contended={} {prefix}_wait_ms={} {prefix}_hold_ms_est={est} {prefix}_hold_max_us={}",
            self.contended.load(Ordering::Relaxed),
            self.wait_us.load(Ordering::Relaxed) / 1000,
            self.hold_max_us.load(Ordering::Relaxed)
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

/// A guard that adds its sampled hold time to its lock's counters when it drops.
pub struct Timed<'a, G> {
    g: G,
    stat: &'a Stat,
    t: Option<Instant>,
}

impl<G> Drop for Timed<'_, G> {
    fn drop(&mut self) {
        #[cfg(test)]
        nest_leave();
        if let Some(t) = self.t {
            self.stat.held(t);
        }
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
#[derive(Default)]
pub struct Locks {
    pub img: Stat,
    pub book_r: Stat,
    pub book_w: Stat,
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
    /// Per queue slot: consumer calls and their summed time (the time is read only with `DS_LIVE_COSTS=1`).
    pub calls: [AtomicU64; MAX_QUEUES],
    pub call_us: [AtomicU64; MAX_QUEUES],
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
