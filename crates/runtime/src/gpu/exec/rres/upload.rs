//! The per-pass upload arena of the owned pass close (M2): our own host-visible STORAGE | INDEX buffer, one per
//! command pool, bump-allocated for the copies the close makes of a pass's index and buffer ranges.
//!
//! Off is zero work: nothing allocates until a caller asks for `Exec::rres_arena`. The only cost while off is the
//! one atomic load in `release`, called from `Drop for Exec`.
//!
//! Lifetime: an arena retires with its pool, with no hook of its own. The proof the gate reads is the executor's own
//! completion reset (`seq == 0` after the fence and pool reset), the rule `C2wSgprSlot` uses. A new `batch_count` on
//! a pool with `seq == 0` starts the bump offset again. The bump offset only grows within a batch.
//!
//! The decisions are plain functions over `Pools`, so they run without a device. The device calls are in
//! `Exec::rres_arena` (allocation) and `release` (free).
#![allow(dead_code)] // C2-W supplies the caller.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use ash::vk;
use parking_lot::Mutex;

use super::super::{DEVICE_LOST, Exec, PENDING, wait_released};
use crate::gpu::vk::ctx;

/// Bytes of one pool's arena (about 35 draws x (index + 3 VS buffers) at about 230 KB).
pub(in crate::gpu) const ARENA_BYTES: u64 = 8 << 20;
/// A process cap on the total arena bytes: 8 pools, until the first live run's `arena_bytes=` says otherwise.
pub(in crate::gpu) const ARENA_CAP: u64 = 64 << 20;
/// Index offsets: 4 covers widths 2 and 4.
pub(in crate::gpu) const INDEX_ALIGN: u64 = 4;

/// The executor is a deferred or parallel worker: its slots leave it in `Packed`.
pub(in crate::gpu) const REFUSE_WORKER: &str = "rres_arena_worker";
/// The batch is not open and recording, or the slot is not proven free, or shutdown or a lost device.
pub(in crate::gpu) const REFUSE_NOT_RECORDING: &str = "rres_arena_not_recording";
/// The buffer could not be made.
pub(in crate::gpu) const REFUSE_ALLOC: &str = "rres_arena_alloc";
/// The process cap on arena bytes is reached.
pub(in crate::gpu) const REFUSE_BUDGET: &str = "rres_arena_budget";
/// The pass's arena is full.
pub(in crate::gpu) const REFUSE_FULL: &str = "rres_arena_full";
/// A zero length.
pub(in crate::gpu) const REFUSE_RANGE: &str = "rres_arena_range";
/// The pool or the batch changed since the arena was taken.
pub(in crate::gpu) const REFUSE_BATCH_MOVED: &str = "rres_arena_batch_moved";
/// This pool's arena is already out with a live `ArenaPass`.
pub(in crate::gpu) const REFUSE_BUSY: &str = "rres_arena_busy";

type Key = (u64, vk::CommandPool);

/// One pool's arena. `out` marks it taken by a live `ArenaPass` (the entry stays in the map, so the budget and
/// `release` still see it).
#[derive(Clone, Copy)]
struct ArenaSlot {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    batch: u64,
    used: u64,
    out: bool,
}

// Only the executor that owns the key takes the slot, and it stays on that executor's thread while out.
unsafe impl Send for ArenaSlot {}

impl ArenaSlot {
    fn empty() -> ArenaSlot {
        ArenaSlot {
            buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), mapped: std::ptr::null_mut(),
            batch: 0, used: 0, out: true,
        }
    }
}

/// Every live arena, with the totals the budget reads (under the same lock, so they cannot drift from the map).
#[derive(Default)]
struct Pools {
    map: HashMap<Key, ArenaSlot>,
    /// Arenas made and not freed, including the ones left to device teardown.
    pools: u64,
    /// `pools * ARENA_BYTES`.
    total: u64,
}

static ARENAS: Mutex<Option<Pools>> = Mutex::new(None);
/// Set when the first arena is asked for. While false, `release` returns after one load.
static USED: AtomicBool = AtomicBool::new(false);
/// The most bytes one pass has reserved (`arena_bytes=`).
static ARENA_MAX: AtomicU64 = AtomicU64::new(0);
/// Arenas left to device teardown because their pool was not proven idle (`arena_leaked=`).
static LEAKED: AtomicU64 = AtomicU64::new(0);

/// The counters of the pass row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct ArenaStats {
    pub bytes_max: u64,
    pub pools: u64,
    pub total: u64,
    pub leaked: u64,
}

pub(in crate::gpu) fn stats() -> ArenaStats {
    let (pools, total) = if USED.load(Relaxed) {
        ARENAS.lock().as_ref().map_or((0, 0), |p| (p.pools, p.total))
    } else {
        (0, 0)
    };
    ArenaStats { bytes_max: ARENA_MAX.load(Relaxed), pools, total, leaked: LEAKED.load(Relaxed) }
}

/// `arena_bytes= arena_pools= arena_total= arena_leaked=` for the pass row.
pub(in crate::gpu) fn row() -> String {
    let s = stats();
    format!("arena_bytes={} arena_pools={} arena_total={} arena_leaked={}", s.bytes_max, s.pools, s.total, s.leaked)
}

// ---- pure decisions ----

/// Deferred and parallel-worker executors never take an arena: their slots leave them in `Packed`.
fn worker_refusal(deferred: bool, par_worker: bool) -> Result<(), &'static str> {
    if deferred || par_worker { Err(REFUSE_WORKER) } else { Ok(()) }
}

/// The gate of `stage_c2w_sgpr`: the batch is open, the slot's sequence is 0, no reset is pending, not shutting
/// down, no lost device.
fn gate(open: bool, seq: u64, reset_pending: bool, shutting_down: bool, device_lost: bool) -> Result<(), &'static str> {
    if !open || seq != 0 || reset_pending || shutting_down || device_lost {
        Err(REFUSE_NOT_RECORDING)
    } else {
        Ok(())
    }
}

/// The next `(start, end)` for `len` bytes at `align` after `used`, in an arena of `cap` bytes.
fn bump(used: u64, align: u64, len: u64, cap: u64) -> Result<(u64, u64), &'static str> {
    let start = used.checked_next_multiple_of(align.max(1)).ok_or(REFUSE_FULL)?;
    if len == 0 {
        return Err(REFUSE_RANGE);
    }
    let end = start.checked_add(len).filter(|&end| end <= cap).ok_or(REFUSE_FULL)?;
    Ok((start, end))
}

/// Same pool and same batch as when the arena was taken.
fn same_batch(taken: (vk::CommandPool, u64), now: Option<(vk::CommandPool, u64)>) -> Result<(), &'static str> {
    if now == Some(taken) { Ok(()) } else { Err(REFUSE_BATCH_MOVED) }
}

/// What `take` decided.
#[derive(Debug, PartialEq)]
enum Take {
    /// The arena exists: its state, now marked out.
    Have(ArenaSlot),
    /// The budget is reserved and a placeholder is out: the caller makes the buffer, then calls `filled`.
    Alloc,
    Refuse(&'static str),
}

impl PartialEq for ArenaSlot {
    fn eq(&self, o: &ArenaSlot) -> bool {
        self.buffer == o.buffer && self.mapped == o.mapped && self.batch == o.batch && self.used == o.used && self.out == o.out
    }
}
impl std::fmt::Debug for ArenaSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ArenaSlot {{ batch {}, used {}, out {} }}", self.batch, self.used, self.out)
    }
}

/// Takes the arena of `key` for `batch`. A new `batch_count` starts the bump offset again (the caller's gate has
/// proven the pool recording after completion or discard, as `C2wSgprSlot::upload` assumes). A missing arena
/// reserves its budget first: over `cap` refuses.
fn take(pools: &mut Pools, key: Key, batch: u64, cap: u64) -> Take {
    if let Some(e) = pools.map.get_mut(&key) {
        if e.out {
            return Take::Refuse(REFUSE_BUSY);
        }
        if e.batch != batch {
            e.batch = batch;
            e.used = 0;
        }
        e.out = true;
        return Take::Have(*e);
    }
    if pools.total.checked_add(ARENA_BYTES).is_none_or(|t| t > cap) {
        return Take::Refuse(REFUSE_BUDGET);
    }
    pools.total += ARENA_BYTES;
    pools.pools += 1;
    pools.map.insert(key, ArenaSlot::empty());
    Take::Alloc
}

/// The buffer's answer after `Take::Alloc`: fills the placeholder, or gives the budget back.
fn filled(
    pools: &mut Pools, key: Key, batch: u64, made: Option<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
) -> Result<ArenaSlot, &'static str> {
    match made {
        Some((buffer, memory, mapped)) => {
            let slot = ArenaSlot { buffer, memory, mapped, batch, used: 0, out: true };
            pools.map.insert(key, slot);
            Ok(slot)
        }
        None => {
            pools.map.remove(&key);
            pools.total = pools.total.saturating_sub(ARENA_BYTES);
            pools.pools = pools.pools.saturating_sub(1);
            Err(REFUSE_ALLOC)
        }
    }
}

/// An `ArenaPass` ends: its offset and batch go back, and the arena is free to take again. A key that is gone
/// (the executor dropped) stays gone.
fn put_back(pools: &mut Pools, key: Key, slot: ArenaSlot) {
    if let Some(e) = pools.map.get_mut(&key) {
        *e = ArenaSlot { out: false, ..slot };
    }
}

/// Removes every key of this executor, whether or not its slot is still in the executor's list. `None` stays `None`.
fn remove_race(pools: &mut Option<Pools>, race_id: u64) -> Vec<(Key, ArenaSlot)> {
    let Some(p) = pools.as_mut() else { return Vec::new(); };
    let keys: Vec<Key> = p.map.keys().filter(|k| k.0 == race_id).copied().collect();
    keys.into_iter().filter_map(|k| p.map.remove(&k).map(|s| (k, s))).collect()
}

/// A freed arena gives its budget back.
fn freed(pools: &mut Option<Pools>) {
    if let Some(p) = pools.as_mut() {
        p.total = p.total.saturating_sub(ARENA_BYTES);
        p.pools = p.pools.saturating_sub(1);
    }
}

/// The free rule of `Drop for Exec`: the slot's last batch is not still to be submitted, and it either has no
/// sequence or its completion can be established (`wait`).
fn proven_idle(seq: u64, wait: impl FnOnce() -> bool) -> bool {
    seq != PENDING && (seq == 0 || wait())
}

/// `release` does nothing at all when no arena was ever asked for, or at shutdown (the process ends).
fn release_wanted(used: bool, shutting_down: bool) -> bool {
    used && !shutting_down
}

// ---- the executor side ----

impl Exec {
    /// The recording pool's arena for this pass. Refuses on a deferred or worker executor, off a recording
    /// batch (the gate of `stage_c2w_sgpr`), over the process cap, or when the buffer cannot be made.
    /// It holds no borrow of the executor, so the close may end a batch: `check_current` says whether it did.
    pub(in crate::gpu) fn rres_arena(&self) -> Result<ArenaPass, &'static str> {
        worker_refusal(self.deferred, self.par_worker)?;
        let slot = self.slots.get(self.cur).ok_or(REFUSE_NOT_RECORDING)?;
        gate(
            self.w_batch_open(), slot.seq, slot.reset_pending,
            crate::gpu::shutting_down(), DEVICE_LOST.load(Acquire),
        )?;
        let key = (self.race_id, slot.cpool);
        let batch = self.batch_count;
        let decided = {
            let mut g = ARENAS.lock();
            take(g.get_or_insert_with(Pools::default), key, batch, ARENA_CAP)
        };
        let taken = match decided {
            Take::Refuse(why) => return Err(why),
            Take::Have(have) => have,
            Take::Alloc => {
                USED.store(true, Release);
                let made = ctx().host_buffer(ARENA_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER).ok();
                let mut g = ARENAS.lock();
                filled(g.get_or_insert_with(Pools::default), key, batch, made)?
            }
        };
        let limits = &ctx().limits;
        Ok(ArenaPass {
            key, slot: taken, batch,
            storage_align: limits.min_storage_buffer_offset_alignment.max(4),
            max_range: u64::from(limits.max_storage_buffer_range),
        })
    }
}

/// Frees this executor's arenas at drop. One atomic load when no arena was ever made. Copies the guards of the
/// SGPR ring rule: not at shutdown; an arena is freed only if its pool is proven idle, else it is left to device
/// teardown and counted in `arena_leaked=`. Every key of this `race_id` goes, including a slot that is away.
pub(in crate::gpu) fn release(exec: &mut Exec) {
    if !release_wanted(USED.load(Relaxed), crate::gpu::shutting_down()) {
        return;
    }
    let removed = remove_race(&mut ARENAS.lock(), exec.race_id);
    if removed.is_empty() {
        return;
    }
    exec.apply_parked();
    let c = ctx();
    for (key, arena) in removed {
        // An arena still out with a live `ArenaPass` is never freed: that pass holds its mapped pointer.
        let idle = || exec.slots.iter().find(|s| s.cpool == key.1).is_some_and(|s| proven_idle(s.seq, || wait_released(s, None)));
        if leaks_at_release(arena.out, arena.mapped.is_null(), idle) {
            LEAKED.fetch_add(1, Relaxed);
            continue;
        }
        unsafe {
            c.device.unmap_memory(arena.memory);
            c.device.destroy_buffer(arena.buffer, None);
            c.device.free_memory(arena.memory, None);
        }
        freed(&mut ARENAS.lock());
    }
}

/// `release` leaves an arena to device teardown (counted in `arena_leaked=`) when it is still out with a live
/// `ArenaPass`, was never mapped, or its pool is not proven idle. The idle check runs last, only for an arena
/// that could be freed.
fn leaks_at_release(out: bool, mapped_null: bool, idle: impl FnOnce() -> bool) -> bool {
    out || mapped_null || !idle()
}

/// One pass's bump allocation in the pool's arena. Inherent methods match M1's `PassBytes`.
pub(in crate::gpu) struct ArenaPass {
    key: Key,
    slot: ArenaSlot,
    batch: u64,
    storage_align: u64,
    max_range: u64,
}

impl ArenaPass {
    /// `len` bytes at `align`, as `(offset, bytes)`. Nothing is charged on a refusal.
    pub(in crate::gpu) fn reserve(&mut self, len: u64, align: u64) -> Result<(u64, &mut [u8]), &'static str> {
        let (start, end) = bump(self.slot.used, align, len, ARENA_BYTES)?;
        self.slot.used = end;
        // SAFETY: `end <= ARENA_BYTES`, the mapping's size; this pass is the arena's only taker (`out`), and the
        // reservation is disjoint from every earlier one in the batch.
        let bytes = unsafe { std::slice::from_raw_parts_mut(self.slot.mapped.add(start as usize), len as usize) };
        Ok((start, bytes))
    }

    /// Reserved bytes only: `offset + len` must be inside what this pass has reserved.
    pub(in crate::gpu) fn bytes(&self, offset: u64, len: u64) -> Option<&[u8]> {
        offset.checked_add(len).filter(|&e| e <= self.slot.used)?;
        // SAFETY: inside the reserved part of the mapping.
        Some(unsafe { std::slice::from_raw_parts(self.slot.mapped.add(offset as usize), len as usize) })
    }

    pub(in crate::gpu) fn buffer(&self) -> vk::Buffer { self.slot.buffer }

    /// `minStorageBufferOffsetAlignment.max(4)`.
    pub(in crate::gpu) fn storage_align(&self) -> u64 { self.storage_align }

    /// `maxStorageBufferRange`.
    pub(in crate::gpu) fn max_storage_range(&self) -> u64 { self.max_range }

    /// Bytes reserved so far by this pool's current batch.
    pub(in crate::gpu) fn used(&self) -> u64 { self.slot.used }

    /// The same pool and batch as at take. The close can end a batch (whole.rs:781).
    pub(in crate::gpu) fn check_current(&self, exec: &Exec) -> Result<(), &'static str> {
        same_batch((self.key.1, self.batch), exec.slots.get(exec.cur).map(|s| (s.cpool, exec.batch_count)))
    }
}

impl Drop for ArenaPass {
    fn drop(&mut self) {
        ARENA_MAX.fetch_max(self.slot.used, Relaxed);
        put_back(ARENAS.lock().get_or_insert_with(Pools::default), self.key, self.slot);
    }
}

// The 12-line `PassBytes` impl lands after M1 merges (the trait is M1's, in native_pass/rres_slot.rs):
//
// impl crate::gpu::native_pass::rres_slot::PassBytes for ArenaPass {
//     fn reserve(&mut self, len: u64, align: u64) -> Result<(u64, &mut [u8]), SlotRefusal> {
//         ArenaPass::reserve(self, len, align).map_err(SlotRefusal)
//     }
//     fn bytes(&self, offset: u64, len: u64) -> Option<&[u8]> { ArenaPass::bytes(self, offset, len) }
//     fn buffer(&self) -> vk::Buffer { ArenaPass::buffer(self) }
//     fn storage_align(&self) -> u64 { ArenaPass::storage_align(self) }
//     fn max_storage_range(&self) -> u64 { ArenaPass::max_storage_range(self) }
// }
// (with `use crate::gpu::native_pass::rres_slot::SlotRefusal;`)

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle as _;

    fn pool(n: u64) -> vk::CommandPool { vk::CommandPool::from_raw(n) }

    /// A fake arena over a Vec: nothing here touches a device.
    fn fake(mem: &mut Vec<u8>, race: u64, cp: u64) -> ArenaPass {
        ArenaPass {
            key: (race, pool(cp)),
            slot: ArenaSlot {
                buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), mapped: mem.as_mut_ptr(),
                batch: 1, used: 0, out: true,
            },
            batch: 1, storage_align: 16, max_range: 1 << 20,
        }
    }

    fn made(mem: &mut Vec<u8>) -> Option<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
        Some((vk::Buffer::null(), vk::DeviceMemory::null(), mem.as_mut_ptr()))
    }

    #[test]
    fn rres_arena_bump_aligns_each_offset() {
        assert_eq!(bump(0, 16, 10, ARENA_BYTES), Ok((0, 10)));
        assert_eq!(bump(10, 16, 4, ARENA_BYTES), Ok((16, 20)));
        assert_eq!(bump(20, 4, 2, ARENA_BYTES), Ok((20, 22)));
        assert_eq!(bump(22, INDEX_ALIGN, 8, ARENA_BYTES), Ok((24, 32)));
        // A zero alignment is treated as 1, not a panic.
        assert_eq!(bump(3, 0, 1, ARENA_BYTES), Ok((3, 4)));
        let mut mem = vec![0u8; 256];
        let mut a = fake(&mut mem, 900, 1);
        let (o1, s1) = a.reserve(10, 16).unwrap();
        s1.fill(0xAA);
        assert_eq!(o1, 0);
        let (o2, s2) = a.reserve(4, 16).unwrap();
        s2.fill(0xBB);
        assert_eq!(o2, 16);
        assert_eq!(a.used(), 20);
        assert_eq!(&mem[10..16], &[0; 6], "the pad between the two is untouched");
        assert_eq!(&mem[16..20], &[0xBB; 4]);
    }

    #[test]
    fn rres_arena_full_and_range_names() {
        assert_eq!(bump(0, 4, 0, ARENA_BYTES), Err("rres_arena_range"));
        assert_eq!(bump(0, 4, ARENA_BYTES + 1, ARENA_BYTES), Err("rres_arena_full"));
        assert_eq!(bump(ARENA_BYTES - 4, 16, 1, ARENA_BYTES), Err("rres_arena_full"));
        assert_eq!(bump(0, 4, ARENA_BYTES, ARENA_BYTES), Ok((0, ARENA_BYTES)));
        assert_eq!(bump(u64::MAX - 1, 4, 1, ARENA_BYTES), Err("rres_arena_full"));
        assert_eq!(bump(0, 4, u64::MAX, ARENA_BYTES), Err("rres_arena_full"));
        // A refusal charges nothing.
        let mut mem = vec![0u8; 64];
        let mut a = fake(&mut mem, 901, 1);
        a.reserve(8, 4).unwrap();
        assert_eq!(a.reserve(0, 4).err(), Some("rres_arena_range"));
        assert_eq!(a.reserve(ARENA_BYTES, 4).err(), Some("rres_arena_full"));
        assert_eq!(a.used(), 8);
    }

    #[test]
    fn rres_arena_bytes_reads_only_what_was_reserved() {
        let mut mem = vec![0u8; 64];
        let mut a = fake(&mut mem, 902, 1);
        a.reserve(8, 4).unwrap().1.copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(a.bytes(2, 4), Some(&[3u8, 4, 5, 6][..]));
        assert_eq!(a.bytes(0, 9), None);
        assert_eq!(a.bytes(u64::MAX, 2), None);
    }

    #[test]
    fn rres_arena_worker_and_gate_refusals() {
        assert_eq!(worker_refusal(true, false), Err("rres_arena_worker"));
        assert_eq!(worker_refusal(false, true), Err("rres_arena_worker"));
        assert_eq!(worker_refusal(true, true), Err("rres_arena_worker"));
        assert_eq!(worker_refusal(false, false), Ok(()));
        assert_eq!(gate(true, 0, false, false, false), Ok(()));
        for g in [
            gate(false, 0, false, false, false), gate(true, 7, false, false, false), gate(true, PENDING, false, false, false),
            gate(true, 0, true, false, false), gate(true, 0, false, true, false), gate(true, 0, false, false, true),
        ] {
            assert_eq!(g, Err("rres_arena_not_recording"));
        }
    }

    #[test]
    fn rres_arena_new_batch_resets_and_same_batch_keeps() {
        let mut p = Pools::default();
        let mut mem = vec![0u8; 64];
        let key = (1, pool(1));
        assert_eq!(take(&mut p, key, 5, ARENA_CAP), Take::Alloc);
        let mut s = filled(&mut p, key, 5, made(&mut mem)).unwrap();
        s.used = 100;
        put_back(&mut p, key, s);
        // The same batch again keeps the offset.
        let Take::Have(s) = take(&mut p, key, 5, ARENA_CAP) else { panic!("expected the arena") };
        assert_eq!((s.used, s.batch, s.out), (100, 5, true));
        put_back(&mut p, key, s);
        // A new batch_count starts it again.
        let Take::Have(s) = take(&mut p, key, 6, ARENA_CAP) else { panic!("expected the arena") };
        assert_eq!((s.used, s.batch), (0, 6));
        // Taken twice at once refuses, and changes nothing.
        assert_eq!(take(&mut p, key, 6, ARENA_CAP), Take::Refuse("rres_arena_busy"));
        assert_eq!((p.pools, p.total), (1, ARENA_BYTES));
    }

    #[test]
    fn rres_arena_keys_stay_apart() {
        let mut p = Pools::default();
        let mut m1 = vec![0u8; 16];
        let mut m2 = vec![0u8; 16];
        let mut m3 = vec![0u8; 16];
        for (key, m) in [((1, pool(1)), &mut m1), ((1, pool(2)), &mut m2), ((2, pool(1)), &mut m3)] {
            assert_eq!(take(&mut p, key, 1, ARENA_CAP), Take::Alloc);
            let mut s = filled(&mut p, key, 1, made(m)).unwrap();
            s.used = key.0 * 10 + key.1.as_raw();
            put_back(&mut p, key, s);
        }
        assert_eq!(p.pools, 3);
        for (key, want) in [((1, pool(1)), 11), ((1, pool(2)), 12), ((2, pool(1)), 21)] {
            let Take::Have(s) = take(&mut p, key, 1, ARENA_CAP) else { panic!("expected the arena") };
            assert_eq!(s.used, want);
            put_back(&mut p, key, s);
        }
    }

    #[test]
    fn rres_arena_check_current_refuses_after_a_batch_change() {
        assert_eq!(same_batch((pool(3), 9), Some((pool(3), 9))), Ok(()));
        assert_eq!(same_batch((pool(3), 9), Some((pool(3), 10))), Err("rres_arena_batch_moved"));
        assert_eq!(same_batch((pool(3), 9), Some((pool(4), 9))), Err("rres_arena_batch_moved"));
        assert_eq!(same_batch((pool(3), 9), None), Err("rres_arena_batch_moved"));
    }

    #[test]
    fn rres_arena_budget_caps_the_process_total() {
        let mut p = Pools::default();
        let mut mem = vec![0u8; 16];
        let cap_pools = ARENA_CAP / ARENA_BYTES;
        assert_eq!(cap_pools, 8);
        for n in 0..cap_pools {
            let key = (1, pool(n + 1));
            assert_eq!(take(&mut p, key, 1, ARENA_CAP), Take::Alloc);
            filled(&mut p, key, 1, made(&mut mem)).unwrap();
        }
        assert_eq!((p.pools, p.total), (8, ARENA_CAP));
        // The ninth, from any executor, is over the cap and charges nothing.
        assert_eq!(take(&mut p, (2, pool(99)), 1, ARENA_CAP), Take::Refuse("rres_arena_budget"));
        assert_eq!((p.pools, p.total, p.map.len()), (8, ARENA_CAP, 8));
        // An existing arena, once returned, still comes out over the cap.
        let key = (1, pool(1));
        let s = p.map[&key];
        put_back(&mut p, key, s);
        assert!(matches!(take(&mut p, key, 2, ARENA_CAP), Take::Have(_)));
    }

    #[test]
    fn rres_arena_failed_alloc_gives_the_budget_back() {
        let mut p = Pools::default();
        let key = (1, pool(1));
        assert_eq!(take(&mut p, key, 1, ARENA_CAP), Take::Alloc);
        assert_eq!((p.pools, p.total), (1, ARENA_BYTES));
        assert_eq!(filled(&mut p, key, 1, None).err(), Some("rres_arena_alloc"));
        assert_eq!((p.pools, p.total, p.map.len()), (0, 0, 0));
    }

    #[test]
    fn rres_arena_release_removes_every_key_of_the_race_and_no_other() {
        let mut p = Some(Pools::default());
        let mut mem = vec![0u8; 16];
        for key in [(7, pool(1)), (7, pool(2)), (7, pool(3)), (8, pool(1)), (9, pool(5))] {
            let g = p.as_mut().unwrap();
            assert_eq!(take(g, key, 1, ARENA_CAP * 4), Take::Alloc);
            let s = filled(g, key, 1, made(&mut mem)).unwrap();
            put_back(g, key, ArenaSlot { out: false, ..s });
        }
        let mut gone: Vec<u64> = remove_race(&mut p, 7).into_iter().map(|(k, _)| k.1.as_raw()).collect();
        gone.sort();
        // Even a pool the executor no longer lists (away in a Packed) is found by its key.
        assert_eq!(gone, vec![1, 2, 3]);
        let g = p.as_ref().unwrap();
        assert_eq!(g.map.len(), 2);
        assert!(g.map.contains_key(&(8, pool(1))) && g.map.contains_key(&(9, pool(5))));
        // Freed ones give their budget back; a leaked one keeps its charge.
        freed(&mut p);
        freed(&mut p);
        let g = p.as_ref().unwrap();
        assert_eq!((g.pools, g.total), (3, 3 * ARENA_BYTES));
    }

    #[test]
    fn rres_arena_free_rule_is_the_sgpr_ring_rule() {
        let never = || -> bool { panic!("no wait for an idle or pending slot") };
        assert!(proven_idle(0, never));
        assert!(!proven_idle(PENDING, never));
        assert!(proven_idle(12, || true));
        assert!(!proven_idle(12, || false));
    }

    #[test]
    fn rres_arena_still_out_is_leaked_not_freed() {
        let never = || -> bool { panic!("an arena still out is never waited on") };
        assert!(leaks_at_release(true, false, never));
        assert!(leaks_at_release(true, true, never));
        assert!(leaks_at_release(false, true, never));
        assert!(leaks_at_release(false, false, || false));
        assert!(!leaks_at_release(false, false, || true));
    }

    #[test]
    fn rres_arena_off_changes_nothing() {
        // Never asked for: release returns before any lock, and an absent map stays absent.
        assert!(!release_wanted(false, false));
        assert!(!release_wanted(true, true));
        assert!(release_wanted(true, false));
        let mut none: Option<Pools> = None;
        assert!(remove_race(&mut none, 1).is_empty());
        assert!(none.is_none());
        freed(&mut none);
        assert!(none.is_none());
        // An empty map with other races in it is not touched either.
        let mut p = Some(Pools::default());
        assert!(remove_race(&mut p, 1).is_empty());
        assert_eq!((p.as_ref().unwrap().pools, p.as_ref().unwrap().map.len()), (0, 0));
    }
}
