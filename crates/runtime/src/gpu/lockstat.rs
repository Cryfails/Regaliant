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
    // The per-thread pipeline cache's counts of the shared store's map lock (`native_frame::savedstore::pipecache`).
    super::native_frame::savedstore::pipecache::reset_stats();
}

/// One status line.
pub fn status() -> String {
    let mut parts: Vec<String> = ALL.iter().map(|s| s.part()).collect();
    // The shared store's pipeline map (`pipe map <waits> (<ms> ms), <lookups that reached the map> map reads`): a recording
    // thread's hit in its own table takes no lock and counts nothing; only a lookup that reaches the map is counted.
    parts.push(super::native_frame::savedstore::pipecache::status_part());
    format!("    contended global locks (waits, time waited): {}{}\n{}", parts.join(", "), super::images::holds_part(), super::ranges::census::part())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::savedstore::pipecache::{self, Answer, PipeKey, PipeMap, Slots, TEST_COUNTERS};
    use std::cell::RefCell;
    use std::sync::Arc;

    fn key(vertex: u64) -> PipeKey {
        PipeKey { vertex, pixel: Some(vertex ^ 0x55), instance_slot: None, key: Some(vertex.wrapping_mul(7)), rt: None }
    }

    fn made(v: u64) -> Answer<u64> {
        Ok(Arc::new(v))
    }

    #[test]
    fn the_status_line_names_the_pipeline_cache_counts_after_the_other_locks() {
        let _g = TEST_COUNTERS.write();
        pipecache::reset_stats();
        let line = status();
        // Every lock that was in the line stays, in its order, and the pipeline map's part follows the last of them.
        let (ajm, pipe) = (line.find("ajm instances").expect("ajm"), line.find("pipe map ").expect("pipe map"));
        for name in ["copy cache", "homes", "write logs", "image cache"] {
            assert!(line.find(name).expect(name) < ajm, "{name} stays before ajm");
        }
        assert!(ajm < pipe);
        assert!(line.contains("pipe map 0 (0 ms), 0 map reads"), "{line}");
    }

    #[test]
    fn a_lookup_that_reaches_the_map_shows_in_the_line_and_a_hit_does_not() {
        let _g = TEST_COUNTERS.write();
        reset_stats();
        let map: PipeMap<u64> = PipeMap::new();
        let tl: RefCell<Slots<u64>> = RefCell::new(Slots::new());
        let k = key(7);
        // The first lookup reaches the map and makes the answer (two map reads: the search, then the insert); the second hits
        // this thread's table and counts nothing.
        let _ = map.lookup(&tl, &k, || made(1));
        assert!(status().contains("0 (0 ms), 2 map reads"), "{}", status());
        let _ = map.lookup(&tl, &k, || panic!("a hit does not ask the store"));
        assert_eq!(pipecache::stats().0, 2);
        // A reload of the store (`bump`) makes the next lookup of the same key reach the map again and ask the store again.
        map.bump();
        let _ = map.lookup(&tl, &k, || made(2));
        assert_eq!(pipecache::stats().0, 4);
        assert!(status().contains("pipe map "));
    }

    #[test]
    fn reset_clears_the_pipeline_cache_counts_and_leaves_the_other_locks_alone() {
        let _g = TEST_COUNTERS.write();
        let map: PipeMap<u64> = PipeMap::new();
        let tl: RefCell<Slots<u64>> = RefCell::new(Slots::new());
        for v in 1..=9 {
            let _ = map.lookup(&tl, &key(v), || made(v));
        }
        assert!(pipecache::stats().0 >= 9);
        // A count of a lock that is not the pipeline map's (a made-up wait on the image cache's counter) survives nothing but its own reset.
        let m = parking_lot::Mutex::new(0u8);
        let stat = LockStat::new("test lock", 255);
        let guard = m.lock();
        std::thread::scope(|s| {
            let t = s.spawn(|| drop(stat.lock(&m)));
            std::thread::sleep(std::time::Duration::from_millis(50));
            drop(guard);
            t.join().unwrap();
        });
        assert!(stat.part().starts_with("test lock 1 "), "{}", stat.part());
        reset_stats();
        assert_eq!(pipecache::stats(), (0, 0, 0));
        assert!(status().contains("pipe map 0 (0 ms), 0 map reads"));
        // `reset_stats` resets the `ALL` locks and the pipeline map's, not a lock outside that list.
        assert!(stat.part().starts_with("test lock 1 "));
    }
}
