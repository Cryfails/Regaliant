//! The per-recording-thread cache in front of the shared store's graphics lookup (`SavedStore::graphics`).
//!
//! Every draw asks the store for its program by the five fields of `GraphicsKey` (vertex, pixel, instance slot,
//! shared key, whole-set key). The answer for a key never changes while the store is loaded: the store hands out one
//! program (or one refusal name) for it and the map keeps both (a refusal is a stable answer). So each recording
//! thread keeps the answers it has seen in a direct-mapped table of `SLOTS` entries, and the one global map (the single
//! source of truth, behind one mutex) is read only on a miss.
//!
//! What a PC engine does for a hot pipeline lookup (the owner's native standard, G268): a thread-local cache keyed by
//! the draw's key, validated by the store's generation. The generation is a number the store takes from one
//! process-wide counter when it is made and again each time it reloads (`PipeMap::bump`), so a slot made for an earlier
//! store or load never matches and no stale entry survives; no slot is cleared one by one.
//!
//! Per-draw cost on a hit: one hash of five fields (a few multiplies), one array index, one generation compare and a
//! five-field compare, and an `Arc` clone (one relaxed atomic increment on the program's own count, not on a shared
//! lock). No lock, no allocation. On a miss: the map's lock once (counted when it had to wait, `status_part`), and one
//! slot write.
//!
//! The old core's pipeline lookup (exec.rs `pipe_lookup`, 256 slots keyed by the pipeline key) is the hint for the size
//! and the shape only; nothing of it runs here.

use super::super::issue::seam::{GraphicsKey, GraphicsProgram};
use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// The slots of a thread's table (a power of two).
pub const SLOTS: usize = 256;

/// What a lookup gives: the program, or the refusal name the store gave.
pub type Answer<T> = Result<Arc<T>, &'static str>;

/// The five fields of `GraphicsKey`, compared whole on every hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PipeKey {
    pub vertex: u64,
    pub pixel: Option<u64>,
    pub instance_slot: Option<u8>,
    pub key: Option<u64>,
    pub rt: Option<Result<u64, &'static str>>,
}

impl From<&GraphicsKey> for PipeKey {
    fn from(k: &GraphicsKey) -> PipeKey {
        PipeKey { vertex: k.vertex, pixel: k.pixel, instance_slot: k.instance_slot, key: k.key, rt: k.rt }
    }
}

#[inline]
fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
}

impl PipeKey {
    /// The slot of the key: a hash of all five fields (each `None` and each `Some` apart, `Ok` and `Err` apart, a
    /// refusal name by its bytes), the top bits of the product taken.
    #[inline]
    pub fn slot(&self) -> usize {
        let mut h = mix(0x243F_6A88_85A3_08D3, self.vertex);
        h = mix(h, self.pixel.map_or(0, |p| mix(1, p)));
        h = mix(h, self.instance_slot.map_or(0, |s| 0x100 | s as u64));
        h = mix(h, self.key.map_or(0, |k| mix(2, k)));
        h = mix(
            h,
            match self.rt {
                None => 0,
                Some(Ok(k)) => mix(3, k),
                Some(Err(name)) => name.bytes().fold(mix(4, name.len() as u64), |a, b| (a ^ b as u64).wrapping_mul(0x100_0000_01B3)),
            },
        );
        (h.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - SLOTS.trailing_zeros())) as usize
    }
}

/// The one process-wide source of generations: a store takes a value when made and a new one at each reload.
static NEXT_GEN: AtomicU64 = AtomicU64::new(1);

fn new_gen() -> u64 {
    NEXT_GEN.fetch_add(1, Ordering::Relaxed)
}

/// The counts of the global map's lock (the counter this piece adds, like `lockstat`): lookups that reached the map
/// (`MISSES`), those of them that had to wait for another thread's hold (`WAITS`, `WAIT_NS`). A hit touches none of them.
static MISSES: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// Tests that read or clear the global counts take this for writing, tests that only look things up for reading, so a
/// count a test asserts is not moved by another test running beside it.
#[cfg(test)]
pub(crate) static TEST_COUNTERS: parking_lot::RwLock<()> = parking_lot::RwLock::new(());

/// Clears the counts (`profile reset`).
pub fn reset_stats() {
    for c in [&MISSES, &WAITS, &WAIT_NS] {
        c.store(0, Ordering::Relaxed);
    }
}

/// (lookups that reached the map, waits for its lock, nanoseconds waited).
pub fn stats() -> (u64, u64, u64) {
    (MISSES.load(Ordering::Relaxed), WAITS.load(Ordering::Relaxed), WAIT_NS.load(Ordering::Relaxed))
}

/// The status-line part, in the form of `lockstat`'s: `pipe map <waits> (<ms> ms), <lookups that reached the map> map reads`.
pub fn status_part() -> String {
    let (misses, waits, ns) = stats();
    format!("pipe map {waits} ({} ms), {misses} map reads", ns / 1_000_000)
}

/// The shared answers: the one map, behind its one mutex, and the generation its entries belong to.
pub struct PipeMap<T> {
    map: Mutex<BTreeMap<PipeKey, Answer<T>>>,
    epoch: AtomicU64,
}

impl<T> Default for PipeMap<T> {
    fn default() -> Self {
        PipeMap::new()
    }
}

impl<T> PipeMap<T> {
    pub fn new() -> PipeMap<T> {
        PipeMap { map: Mutex::new(BTreeMap::new()), epoch: AtomicU64::new(new_gen()) }
    }

    /// The generation the entries now belong to.
    pub fn generation(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// The store reloaded: forget every answer and take a new generation, so no thread's slot made before it matches.
    pub fn bump(&self) {
        let mut m = self.map.lock();
        m.clear();
        self.epoch.store(new_gen(), Ordering::Release);
    }

    /// The map's lock, counting a wait (the counter).
    fn lock(&self) -> parking_lot::MutexGuard<'_, BTreeMap<PipeKey, Answer<T>>> {
        MISSES.fetch_add(1, Ordering::Relaxed);
        if let Some(g) = self.map.try_lock() {
            return g;
        }
        let t = std::time::Instant::now();
        let g = self.map.lock();
        WAITS.fetch_add(1, Ordering::Relaxed);
        WAIT_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        g
    }

    /// The answer for `key`: from `local` when its slot holds this key at the current generation, else from the map, and
    /// when the map has none from `make` (run with no lock held, as the store's loader may take a while; two threads
    /// that miss together may both make it and the first inserted wins for the map, as before). `local` is this
    /// thread's table; it is borrowed only around the probe and the fill, never while `make` runs.
    #[inline]
    pub fn lookup(&self, local: &RefCell<Slots<T>>, key: &PipeKey, make: impl FnOnce() -> Answer<T>) -> Answer<T> {
        let slot = key.slot();
        let epoch = self.generation();
        if let Some(hit) = local.borrow_mut().probe(slot, epoch, key) {
            return hit;
        }
        self.miss(local, slot, key, make)
    }

    #[cold]
    fn miss(&self, local: &RefCell<Slots<T>>, slot: usize, key: &PipeKey, make: impl FnOnce() -> Answer<T>) -> Answer<T> {
        let (found, epoch) = {
            let g = self.lock();
            (g.get(key).cloned(), self.generation())
        };
        let answer = match found {
            Some(a) => a,
            None => {
                let made = make();
                let mut g = self.lock();
                if self.generation() != epoch {
                    // Reloaded while it was made: the answer belongs to no entry now; hand it back and keep no copy.
                    return made;
                }
                // Another thread may have inserted the same key meanwhile: its answer is the one of the map.
                g.entry(*key).or_insert(made).clone()
            }
        };
        local.borrow_mut().fill(slot, epoch, *key, answer.clone());
        answer
    }
}

struct Slot<T> {
    epoch: u64,
    key: PipeKey,
    answer: Answer<T>,
}

/// One thread's direct-mapped table of `SLOTS` entries.
pub struct Slots<T> {
    slots: Vec<Option<Slot<T>>>,
    hits: u64,
}

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Slots::new()
    }
}

impl<T> Slots<T> {
    pub fn new() -> Slots<T> {
        Slots { slots: (0..SLOTS).map(|_| None).collect(), hits: 0 }
    }

    /// The hits this table has given (a plain count of the thread, not shared).
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    fn probe(&mut self, slot: usize, epoch: u64, key: &PipeKey) -> Option<Answer<T>> {
        match &self.slots[slot] {
            Some(s) if s.epoch == epoch && s.key == *key => {
                self.hits += 1;
                Some(s.answer.clone())
            }
            _ => None,
        }
    }

    fn fill(&mut self, slot: usize, epoch: u64, key: PipeKey, answer: Answer<T>) {
        self.slots[slot] = Some(Slot { epoch, key, answer });
    }

    /// How many slots hold an entry of generation `epoch`.
    pub fn live(&self, epoch: u64) -> usize {
        self.slots.iter().flatten().filter(|s| s.epoch == epoch).count()
    }
}

thread_local! {
    static GFX: RefCell<Slots<GraphicsProgram>> = RefCell::new(Slots::new());
}

/// The graphics lookup of a recording thread: this thread's table, then the map, then `make`.
#[inline]
pub fn graphics(map: &PipeMap<GraphicsProgram>, key: &GraphicsKey, make: impl FnOnce() -> Answer<GraphicsProgram>) -> Answer<GraphicsProgram> {
    let k = PipeKey::from(key);
    // The table is a field of the thread, not borrowed across `make` (which `lookup` guarantees).
    GFX.with(|t| map.lookup(t, &k, make))
}

#[cfg(test)]
#[path = "pipecache_tests.rs"]
mod tests;
