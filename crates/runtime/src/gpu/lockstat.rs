//! Contention of the GPU front end's global locks (status line): every
//! recording thread takes them per buffer binding. An acquisition that has
//! to wait is counted with the time it waited; one that does not costs a
//! `try_lock`.

use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::sync::atomic::{AtomicU64, Ordering};

pub struct LockStat {
    name: &'static str,
    waits: AtomicU64,
    ns: AtomicU64,
    /// Shared (`read`) waits, apart from the exclusive ones above.
    swaits: AtomicU64,
    sns: AtomicU64,
    /// Lane RCS: the lock's slot in a recorder's wait split (`core2::rcs::K_*`); 255: not split.
    slot: u8,
}

impl LockStat {
    pub const fn new(name: &'static str, slot: u8) -> LockStat {
        LockStat { name, waits: AtomicU64::new(0), ns: AtomicU64::new(0), swaits: AtomicU64::new(0), sns: AtomicU64::new(0), slot }
    }

    /// `m.lock()`, counting the wait when another thread holds it.
    #[inline]
    pub fn lock<'a, T>(&self, m: &'a Mutex<T>) -> MutexGuard<'a, T> {
        if let Some(g) = m.try_lock() {
            return g;
        }
        let t = std::time::Instant::now();
        let g = m.lock();
        self.waits.fetch_add(1, Ordering::Relaxed);
        let ns = t.elapsed().as_nanos() as u64;
        self.ns.fetch_add(ns, Ordering::Relaxed);
        super::core2::rcs::lock_wait(self.slot, ns);
        g
    }

    /// `m.read()`, counting the wait when a writer holds it.
    #[inline]
    pub fn read<'a, T>(&self, m: &'a RwLock<T>) -> RwLockReadGuard<'a, T> {
        if let Some(g) = m.try_read() {
            return g;
        }
        let t = std::time::Instant::now();
        let g = m.read();
        self.swaits.fetch_add(1, Ordering::Relaxed);
        let ns = t.elapsed().as_nanos() as u64;
        self.sns.fetch_add(ns, Ordering::Relaxed);
        super::core2::rcs::lock_wait(self.slot, ns);
        g
    }

    /// `m.write()`, counting the wait when others hold it.
    #[inline]
    pub fn write<'a, T>(&self, m: &'a RwLock<T>) -> RwLockWriteGuard<'a, T> {
        if let Some(g) = m.try_write() {
            return g;
        }
        let t = std::time::Instant::now();
        let g = m.write();
        self.waits.fetch_add(1, Ordering::Relaxed);
        let ns = t.elapsed().as_nanos() as u64;
        self.ns.fetch_add(ns, Ordering::Relaxed);
        super::core2::rcs::lock_wait(self.slot, ns);
        g
    }

    fn part(&self) -> String {
        let (sw, sns) = (self.swaits.load(Ordering::Relaxed), self.sns.load(Ordering::Relaxed));
        if sw == 0 {
            return format!("{} {} ({} ms)", self.name, self.waits.load(Ordering::Relaxed), self.ns.load(Ordering::Relaxed) / 1_000_000);
        }
        // Exclusive waits first, then the shared ones.
        format!("{} {} ({} ms; shared {}, {} ms)", self.name, self.waits.load(Ordering::Relaxed), self.ns.load(Ordering::Relaxed) / 1_000_000, sw, sns / 1_000_000)
    }

    fn reset(&self) {
        self.waits.store(0, Ordering::Relaxed);
        self.ns.store(0, Ordering::Relaxed);
        self.swaits.store(0, Ordering::Relaxed);
        self.sns.store(0, Ordering::Relaxed);
    }
}

/// The batch-start copy cache (`precache`).
pub static COPY_CACHE: LockStat = LockStat::new("copy cache", 3);
/// Video-memory homes (`homes`).
pub static HOMES: LockStat = LockStat::new("homes", 4);
/// The logs of unfinished batches' and deferred CP writes
/// (`exec::RangeLog`: reads by every read check, writes by every note).
pub static WRITE_LOGS: LockStat = LockStat::new("write logs", 2);
/// The image cache (`images::with`: texture lookups, hazards, targets and
/// the uploads made under it).
pub static IMAGE_CACHE: LockStat = LockStat::new("image cache", 1);
/// Ajm's instances (`hle::libs::ajm`: every decode and control job holds it,
/// on the title's job workers).
pub static AJM: LockStat = LockStat::new("ajm instances", 255);

const ALL: [&LockStat; 5] = [&COPY_CACHE, &HOMES, &WRITE_LOGS, &IMAGE_CACHE, &AJM];

/// Clears the counts (`profile reset`).
pub fn reset_stats() {
    for s in ALL {
        s.reset();
    }
    super::images::reset_holds();
    super::ranges::census::reset();
}

/// One status line.
pub fn status() -> String {
    let parts: Vec<String> = ALL.iter().map(|s| s.part()).collect();
    format!("    contended global locks (waits, time waited): {}{}\n{}", parts.join(", "), super::images::holds_part(), super::ranges::census::part())
}
