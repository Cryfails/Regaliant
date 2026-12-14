//! The live engine's GPU refusal ring.
//!
//! A command whose descriptors or arguments a shader wrote, or whose image table the CPU could not fill, is recorded with the descriptor
//! resolver (`resolve.rs`) and the program's own refusal sites: both append to the refusal ring (`ring.rs`, `Ctx::ring`) what they refuse
//! (`desc_gpu_unmapped`, `image_table_entry`, `indirect_groups_over_limit`, ...), and a command without one is refused by name
//! (`desc_gpu_resolver_no_ring`, `ring_unavailable`). A replay has one ring a frame, reset in the stream at the frame's start and read
//! after the frame's final fence. A live engine has no frame boundary the queues share, and a ring one queue reset in its stream could be
//! read while another queue still appends to it. Here the ring is **host-managed, per flip**:
//!
//! * A small pool of rings (`RINGS`) in host-visible, coherent memory, each with its own gate buffer (`ring::Gates`, host-visible too, zeroed by
//!   the host). One ring is current; every consumer call of every queue takes it (`LiveShared::arm`) and records its address in its push
//!   constants, so shaders of all queues append to it with one atomic add (Vulkan, atomics on a buffer's device address; the ring's header
//!   holds its own capacity, so no shader changes with its size).
//! * The gfx queue's flip ends an epoch (`Epochs`): the current ring is retired, tagged with the epoch that ended, and the next free ring
//!   becomes current (a host swap, no device command, nothing recorded in any stream). A ring is read and recycled only when the epoch's
//!   bookkeeping says it is complete: every queue has finished all it had recorded when the next epoch ended, and no consumer call that
//!   began before that is still running (`Epochs::end_quiet`), the same rule that frees a bindless slot. Its bytes are then read (host
//!   reads of memory the device finished with; the batch ended in a host barrier, `submit::device::set_host_barrier`), named holes, and the
//!   header and the gate blocks the epoch took are zeroed by the host.
//! * No free ring (every other one waits for its epoch): the current ring stays current. It is never reset under a user: its count goes on
//!   growing, a full ring names `ring_overflow`, and the pool's miss is counted (`pool_empty`).
//!
//! Cost per flip: one write lock, a pointer swap, and for each ring that completed: a read of its header (16 bytes), of its entries when
//! it has any, and a host write of the gate blocks the epoch took (32 bytes each: a draw takes two, a dispatch one). Cost per consumer call: a
//! read lock and two reference-count increments. Nothing per draw or dispatch on the device: the ring and the gates are written only by a
//! shader that refuses something.

use super::issue::seam::Hole;
use super::ring::{
    code_name, holes_from_bytes_with, Gates, Notes, CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT, CODE_GLOBAL_OUT_OF_EXTENT, ENTRY_BYTES, GATE_BYTES, HEADER_BYTES, KIND_HOLE,
};
use ash::vk;
use parking_lot::{Mutex, RwLock};
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::resource::{Input, LookupResult, LookupTicket, LookupValidity, Operation, Phase, QueueOrder, TableVersion};

/// Positive lookup evidence has its own storage and lifetime. The refusal
/// ring is lossy and its flip epoch cannot establish a consumer's validity.
/// One index serves one Vulkan buffer. B serializes recording and completion
/// against this index and keeps it alive until the queue has drained.
pub(crate) struct LookupResults {
    next: u64,
    slots: HashMap<u64, LookupSlot>,
    free: Vec<Range<usize>>,
}

struct LookupSlot {
    words: Range<usize>,
    inputs: Box<[Input]>,
    result: LookupResult,
}

impl LookupResults {
    pub(crate) fn new(words: usize) -> Self {
        Self { next: 0, slots: HashMap::new(), free: vec![0..words] }
    }

    pub(crate) fn reserve(
        &mut self, resolver: Operation, consumer: Operation, inputs: &[Input], tables: &[TableVersion],
    ) -> Result<(LookupTicket, usize), &'static str> {
        use super::resolve::validation::SLOT_WORDS;

        if resolver.at != consumer.at || resolver.batch != consumer.batch || resolver.batch.value == 0
            || resolver.recording != consumer.recording || resolver.ordinal >= consumer.ordinal
        {
            return Err("lookup_resolver_order");
        }
        if tables.iter().any(|t| t.owner.batch.value == 0 || t.generation == 0) {
            return Err("lookup_stale_or_invalid");
        }
        let required = u32::try_from(inputs.len()).map_err(|_| "lookup_capacity")?;
        if required == 0 {
            return Err("lookup_empty");
        }
        let words = SLOT_WORDS.checked_add(inputs.len()).ok_or("lookup_capacity")?;
        // The guard uses dword indices in its device slot.
        u32::try_from(words).map_err(|_| "lookup_capacity")?;
        let generation = self.next.checked_add(1).ok_or("lookup_generation_exhausted")?;
        let i = self.free.iter().position(|span| span.len() >= words).ok_or("lookup_capacity")?;
        let start = self.free[i].start;
        self.free[i].start += words;
        if self.free[i].is_empty() {
            self.free.swap_remove(i);
        }
        self.next = generation;
        let ticket = LookupTicket { consumer, resolver, generation, required, tables: Arc::from(tables) };
        let slot = LookupSlot {
            words: start..start + words,
            inputs: inputs.into(),
            result: LookupResult { ticket: ticket.clone(), validity: LookupValidity::Pending },
        };
        self.slots.insert(generation, slot);
        Ok((ticket, start))
    }

    fn slot(&self, ticket: &LookupTicket) -> Result<&LookupSlot, &'static str> {
        self.slots.get(&ticket.generation)
            .filter(|slot| &slot.result.ticket == ticket)
            .ok_or("lookup_stale_or_invalid")
    }

    pub(crate) fn pending_words(&self, ticket: &LookupTicket) -> Result<Option<Range<usize>>, &'static str> {
        let slot = self.slot(ticket)?;
        Ok(matches!(slot.result.validity, LookupValidity::Pending).then(|| slot.words.clone()))
    }

    pub(crate) fn ready_words(
        &self, ticket: &LookupTicket, order: &dyn QueueOrder,
    ) -> Result<Option<Range<usize>>, &'static str> {
        let Some(words) = self.pending_words(ticket)? else {
            return Ok(None);
        };
        // Reservation proved that the resolver and consumer share this batch.
        Ok((order.phase(ticket.consumer.batch).map_err(|stop| stop.0)? == Phase::Completed)
            .then_some(words))
    }

    pub(crate) fn result(&self, ticket: &LookupTicket) -> Result<&LookupResult, &'static str> {
        Ok(&self.slot(ticket)?.result)
    }

    /// Accept only the exact mapped slot after its device batch completed.
    /// Completion without a complete, current GPU result remains a refusal.
    pub(crate) fn finish(
        &mut self, ticket: &LookupTicket, words: &[u32],
    ) -> Result<(), &'static str> {
        use super::resolve::validation::{result_header, SUCCESS};

        if self.pending_words(ticket)?.is_none() {
            return Ok(());
        }
        let [generation_lo, generation_hi, count, binding, code] = result_header(words)
            .ok_or("lookup_incomplete")?;
        let generation = u64::from(generation_lo) | (u64::from(generation_hi) << 32);
        if generation != ticket.generation {
            return Err("lookup_stale_or_invalid");
        }
        if count != ticket.required {
            return Err("lookup_incomplete");
        }
        let slot = self.slots.get_mut(&generation).expect("checked ticket");
        slot.result.validity = match code {
            code if code == SUCCESS => {
                if binding != count {
                    return Err("lookup_incomplete");
                }
                LookupValidity::Valid { resolved: count }
            }
            code => LookupValidity::Failed {
                binding,
                dependency: slot.inputs.get(binding as usize).ok_or("lookup_incomplete")?.clone(),
                why: if code == 0 {
                    "lookup_incomplete"
                } else {
                    code_name(code).unwrap_or("lookup_result_code_unknown")
                },
            },
        };
        Ok(())
    }

    /// B calls this after publishing or retaining the original dependency.
    pub(crate) fn retire_completed(
        &mut self, ticket: &LookupTicket, order: &dyn QueueOrder,
    ) -> Result<(), &'static str> {
        self.slot(ticket)?;
        if order.phase(ticket.consumer.batch).map_err(|stop| stop.0)? != Phase::Completed {
            return Err("lookup_pending");
        }
        self.release(ticket)
    }

    /// SAFETY: the caller discarded the recording and proved that it cannot submit.
    pub(crate) unsafe fn discard(&mut self, ticket: &LookupTicket) -> Result<(), &'static str> {
        self.release(ticket)
    }

    fn release(&mut self, ticket: &LookupTicket) -> Result<(), &'static str> {
        self.slot(ticket)?;
        let mut span = self.slots.remove(&ticket.generation).expect("checked ticket").words;
        self.free.retain(|free| {
            if span.start == free.end {
                span.start = free.start;
            } else if span.end == free.start {
                span.end = free.end;
            } else {
                return true;
            }
            false
        });
        self.free.push(span);
        Ok(())
    }
}

pub(super) fn pair_probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_LIVE_PAIR_RESOLVE").as_deref() == Ok("1"))
}

/// Rings in the pool: the current one, those waiting for their epoch (one or two with the queues keeping up), and room for the queues to lag.
pub const RINGS: usize = 6;
/// Entries a live ring holds (32 bytes each). A ring that fills names `ring_overflow` with the count of refusals that asked for a slot.
pub const CAP: u32 = 1 << 13;
/// Gate blocks of a live ring (`ring::GATE_BYTES` each): a draw takes two, a dispatch one; a command past them is ungated, as in a frame that
/// outgrew its zeroed blocks, and counted (`gates_missed`).
pub const GATE_BLOCKS: u32 = 1 << 16;

/// What a consumer call carries of the current ring: the address shaders append at, the command gates, the notes for image tables.
#[derive(Clone)]
pub struct RingRef {
    pub addr: u64,
    pub gates: Gates,
    pub notes: Notes,
}

/// One ring's memory: what the pool needs of it (a fake in a test, `HostRing` on the device).
pub trait RingMem: Send {
    /// The ring's device address (never 0).
    fn address(&self) -> u64;
    fn gates(&self) -> Gates;
    fn notes(&self) -> Notes;
    /// The header and the entries the shaders took, as `ring::holes_from_bytes_with` reads them. Only when no device work uses the ring.
    fn bytes(&self) -> Vec<u8>;
    /// The ring is empty again: the header starts over and the gate blocks that were handed out are zeroed. Only when no device work uses it.
    fn recycle(&mut self);
}

/// Counters of the pool, printed on the status row.
#[derive(Default)]
struct Stats {
    rotations: AtomicU64,
    pool_empty: AtomicU64,
    drained: AtomicU64,
    entries: AtomicU64,
    holes: AtomicU64,
    gates_taken: AtomicU64,
    gates_missed: AtomicU64,
    recycle_us: AtomicU64,
    /// Distinct (queue, command, code, resource) extent refusals read from drained rings (`extent_lanes`).
    extent_keys: AtomicU64,
}

struct Pool {
    active: Box<dyn RingMem>,
    /// Retired rings with the epoch that ended when they were retired, oldest first.
    retired: VecDeque<(Box<dyn RingMem>, u64)>,
    free: Vec<Box<dyn RingMem>>,
}

/// The pool of refusal rings of a live engine.
pub struct LiveRings {
    cur: RwLock<RingRef>,
    pool: Mutex<Pool>,
    stats: Stats,
}

impl LiveRings {
    /// The first ring is current. None: no ring was given.
    pub fn new(rings: Vec<Box<dyn RingMem>>) -> Option<LiveRings> {
        let mut it = rings.into_iter();
        let active = it.next()?;
        let cur = RingRef { addr: active.address(), gates: active.gates(), notes: active.notes() };
        // (The rings go out in the order they were given: `free` is taken from its end.)
        let mut free: Vec<Box<dyn RingMem>> = it.collect();
        free.reverse();
        Some(LiveRings { cur: RwLock::new(cur), pool: Mutex::new(Pool { active, retired: VecDeque::new(), free }), stats: Stats::default() })
    }

    /// The ring a consumer call that begins now records with.
    #[inline]
    pub fn current(&self) -> RingRef {
        self.cur.read().clone()
    }

    /// The gfx flip ended epoch `ended`: the current ring is retired under it and the next free ring is current. No free ring: nothing changes.
    pub fn rotate(&self, ended: u64) {
        let mut p = self.pool.lock();
        let Some(next) = p.free.pop() else {
            self.stats.pool_empty.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let now = RingRef { addr: next.address(), gates: next.gates(), notes: next.notes() };
        let old = std::mem::replace(&mut p.active, next);
        p.retired.push_back((old, ended));
        // (Swapped under the pool's lock: two rotations cannot cross. A call that read the old ring just before records with it, and the
        // epoch's own rule keeps the old ring unread until such a call is done.)
        *self.cur.write() = now;
        self.stats.rotations.fetch_add(1, Ordering::Relaxed);
    }

    /// Every epoch up to `complete` is complete: the rings retired under them are read, recycled and given back. Returns the holes they named,
    /// oldest ring first.
    pub fn drain(&self, complete: u64) -> Vec<Hole> {
        let mut out = Vec::new();
        let mut p = self.pool.lock();
        while p.retired.front().is_some_and(|(_, e)| *e <= complete) {
            let (mut ring, epoch) = p.retired.pop_front().expect("checked");
            let bytes = ring.bytes();
            let count = u32::from_le_bytes(bytes[..4].try_into().expect("16 bytes of header"));
            let gates = ring.gates();
            self.stats.gates_taken.fetch_add(u64::from(gates.taken()), Ordering::Relaxed);
            self.stats.gates_missed.fetch_add(u64::from(gates.missed()), Ordering::Relaxed);
            if count != 0 && pair_probe_enabled() {
                // Normal live resolution never requests USE entries. A probe
                // requests them for one image, identified by queue and seq.
                for u in super::ring::uses_from_bytes(&bytes).into_iter().filter(|u|
                    matches!(u.code, super::ring::USE_KEYMISS_WORDS | rdna::translate::ring::USE_IMAGE)
                ).take(24) {
                    crate::info!("NFRAME LIVE pair_resolve_use queue={} seq={} code={} addr={:#x} extra={:#x}",
                        u.queue, u.seq, u.code, u.addr, u.extra);
                }
            }
            let holes = holes_from_bytes_with(&bytes, &ring.notes().take());
            if count != 0 {
                // A lane past an extent keeps its command and resource here, on a budget of its own (`EXTENT_LINES_MAX`): the hole lines are
                // spent by the first flips of a boot, and the hole itself does not carry the resource.
                for lane in extent_lanes(&bytes) {
                    if extent_line_wanted(self.stats.extent_keys.fetch_add(1, Ordering::Relaxed)) {
                        crate::info!("{}", extent_line(&lane, epoch));
                    }
                }
            }
            self.stats.entries.fetch_add(u64::from(count), Ordering::Relaxed);
            self.stats.holes.fetch_add(holes.len() as u64, Ordering::Relaxed);
            out.extend(holes);
            let t = std::time::Instant::now();
            ring.recycle();
            self.stats.recycle_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            self.stats.drained.fetch_add(1, Ordering::Relaxed);
            p.free.push(ring);
        }
        out
    }

    /// The status row's part: rotations, rings read, entries and holes they held, rotations that found no free ring, gate blocks handed out
    /// and commands that got none, the host time spent zeroing.
    pub fn row(&self) -> String {
        let s = &self.stats;
        let (retired, free) = {
            let p = self.pool.lock();
            (p.retired.len(), p.free.len())
        };
        format!(
            "live_rings rotations={} drained={} entries={} holes={} pool_empty={} waiting={retired} free={free} gates_taken={} gates_missed={} recycle_ms={} extent_keys={} extent_unlogged={}",
            s.rotations.load(Ordering::Relaxed),
            s.drained.load(Ordering::Relaxed),
            s.entries.load(Ordering::Relaxed),
            s.holes.load(Ordering::Relaxed),
            s.pool_empty.load(Ordering::Relaxed),
            s.gates_taken.load(Ordering::Relaxed),
            s.gates_missed.load(Ordering::Relaxed),
            s.recycle_us.load(Ordering::Relaxed) / 1000,
            s.extent_keys.load(Ordering::Relaxed),
            s.extent_keys.load(Ordering::Relaxed).saturating_sub(EXTENT_LINES_MAX)
        )
    }
}

/// The most `ring_extent` lines a pool writes. A lane past an extent is a hole too, but a hole line is one of the first `HOLE_LINES_MAX`
/// of the process (`live.rs`), which a boot spends in its first flips, and the hole does not hold the resource. What is past this budget is
/// counted on the status row (`extent_unlogged`).
const EXTENT_LINES_MAX: u64 = 64;

/// Whether the `taken`th extent refusal (0 for the first) of the pool gets a line.
fn extent_line_wanted(taken: u64) -> bool {
    taken < EXTENT_LINES_MAX
}

/// One command's refusal past the extent the CPU bound for a global pointer (`CODE_GLOBAL_OUT_OF_EXTENT`) or an unchecked buffer
/// (`CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`): the queue and sequence number the shader recorded, the plan's resource index (the entry's `extra`)
/// and the lowest byte offset any lane named. The ring holds no program: a command that ran is not booked as a refused one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExtentLane {
    queue: u32,
    seq: u32,
    code: u32,
    resource: u64,
    offset: u64,
}

/// The extent refusals of a ring's bytes (`read_bytes`), one for each (queue, command, code, resource) at its lowest offset, as the reader
/// folds them (`ring::read_holes`), in key order. A count past the capacity or the bytes read as what is there.
fn extent_lanes(b: &[u8]) -> Vec<ExtentLane> {
    if b.len() < HEADER_BYTES {
        return Vec::new();
    }
    let word = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().expect("4 bytes"));
    let quad = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().expect("8 bytes"));
    let (count, cap) = (word(0), word(4));
    let room = ((b.len() - HEADER_BYTES) / ENTRY_BYTES) as u32;
    let mut lowest: std::collections::BTreeMap<(u32, u32, u32, u64), u64> = std::collections::BTreeMap::new();
    for i in 0..count.min(cap).min(room) as usize {
        let o = HEADER_BYTES + i * ENTRY_BYTES;
        let code = word(o + 4);
        if word(o + 20) != KIND_HOLE || (code != CODE_GLOBAL_OUT_OF_EXTENT && code != CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT) {
            continue;
        }
        let at = lowest.entry((word(o + 16), word(o), code, quad(o + 24))).or_insert(u64::MAX);
        *at = (*at).min(quad(o + 8));
    }
    lowest.into_iter().map(|((queue, seq, code, resource), offset)| ExtentLane { queue, seq, code, resource, offset }).collect()
}

/// The log line of an extent refusal read from the ring of epoch `epoch`.
fn extent_line(l: &ExtentLane, epoch: u64) -> String {
    format!(
        "NFRAME LIVE ring_extent {} q{} #{} resource {} offset {:#x} epoch {epoch}",
        code_name(l.code).unwrap_or("ring_code_unknown"),
        l.queue,
        l.seq,
        l.resource,
        l.offset
    )
}

/// The bytes of a ring as `ring::holes_from_bytes_with` reads them: the header, then the entries the shaders took (a count past the
/// capacity reads as the capacity; the reader names the overflow).
fn read_bytes(ptr: *const u8, cap: u32) -> Vec<u8> {
    let mut v = vec![0u8; HEADER_BYTES];
    // SAFETY: `ptr` is the start of a mapped ring of `HEADER_BYTES + cap * ENTRY_BYTES` bytes; the caller holds no device work over it.
    unsafe { std::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), HEADER_BYTES) };
    let count = u32::from_le_bytes(v[0..4].try_into().expect("4 bytes"));
    let used = count.min(cap) as usize;
    v.resize(HEADER_BYTES + used * ENTRY_BYTES, 0);
    // SAFETY: as above; `used` entries lie inside the ring.
    unsafe { std::ptr::copy_nonoverlapping(ptr.add(HEADER_BYTES), v.as_mut_ptr().add(HEADER_BYTES), used * ENTRY_BYTES) };
    v
}

/// A ring and its gate buffer in host-visible, coherent system memory, mapped for good.
pub struct HostRing {
    ring: (vk::Buffer, vk::DeviceMemory),
    ptr: *mut u8,
    addr: u64,
    gate: (vk::Buffer, vk::DeviceMemory),
    gate_ptr: *mut u8,
    gates: Gates,
    notes: Notes,
    cap: u32,
    /// How many times this ring started over (the header's `frame`).
    frame: u32,
}

// SAFETY: the mapped pointers are the ring's own memory, touched by the pool (under its lock) and by shaders.
unsafe impl Send for HostRing {}

impl HostRing {
    /// A ring of `cap` entries and a gate buffer of `gate_blocks` blocks. Err: no memory, or a device that gives no buffer an address (then
    /// there is no ring, and a command that needs one is refused by name as before).
    pub fn create(cap: u32, gate_blocks: u32) -> Result<HostRing, String> {
        let c = crate::gpu::vk::ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let bytes = (HEADER_BYTES + cap as usize * ENTRY_BYTES) as u64;
        let (rb, rm, rp) = c.host_buffer(bytes, usage)?;
        let free_ring = |b: vk::Buffer, m: vk::DeviceMemory| unsafe {
            c.device.destroy_buffer(b, None);
            c.device.free_memory(m, None);
        };
        let addr = c.buffer_address(rb);
        if addr == 0 {
            free_ring(rb, rm);
            return Err("the device gives no buffer an address".into());
        }
        let gbytes = u64::from(gate_blocks) * GATE_BYTES;
        let (gb, gm, gp) = match c.host_buffer(gbytes, usage) {
            Ok(g) => g,
            Err(e) => {
                free_ring(rb, rm);
                return Err(e);
            }
        };
        let gaddr = c.buffer_address(gb);
        if gaddr == 0 {
            free_ring(rb, rm);
            free_ring(gb, gm);
            return Err("the device gives no buffer an address".into());
        }
        // SAFETY: both buffers are mapped for their whole size and nothing uses them yet.
        unsafe {
            std::ptr::write_bytes(rp, 0, bytes as usize);
            std::ptr::write_bytes(gp, 0, gbytes as usize);
        }
        let mut r = HostRing { ring: (rb, rm), ptr: rp, addr, gate: (gb, gm), gate_ptr: gp, gates: Gates::over(gaddr, gate_blocks), notes: Notes::default(), cap, frame: 0 };
        r.write_header();
        Ok(r)
    }

    fn write_header(&mut self) {
        let mut h = [0u8; HEADER_BYTES];
        h[4..8].copy_from_slice(&self.cap.to_le_bytes());
        h[12..16].copy_from_slice(&self.frame.to_le_bytes());
        self.frame = self.frame.wrapping_add(1);
        // SAFETY: the header is the first 16 bytes of the mapped ring.
        unsafe { std::ptr::copy_nonoverlapping(h.as_ptr(), self.ptr, HEADER_BYTES) };
    }
}

impl RingMem for HostRing {
    fn address(&self) -> u64 {
        self.addr
    }

    fn gates(&self) -> Gates {
        self.gates.clone()
    }

    fn notes(&self) -> Notes {
        self.notes.clone()
    }

    fn bytes(&self) -> Vec<u8> {
        read_bytes(self.ptr, self.cap)
    }


    fn recycle(&mut self) {
        // (Only the blocks that were handed out can hold a refusal's mark: zeroed, then handed out again.)
        let used = u64::from(self.gates.taken());
        // SAFETY: the blocks `taken` counts lie inside the gate buffer, and no device work uses the ring (the pool's rule).
        unsafe { std::ptr::write_bytes(self.gate_ptr, 0, (used * GATE_BYTES) as usize) };
        self.gates.rearm();
        self.write_header();
    }
}

impl Drop for HostRing {
    fn drop(&mut self) {
        let c = crate::gpu::vk::ctx();
        unsafe {
            c.device.destroy_buffer(self.ring.0, None);
            c.device.free_memory(self.ring.1, None);
            c.device.destroy_buffer(self.gate.0, None);
            c.device.free_memory(self.gate.1, None);
        }
    }
}

/// The pool a live engine runs with: `RINGS` host rings. None (and the reason, for the log): the device gives them no address or no memory.
pub fn host_rings() -> Result<LiveRings, String> {
    let mut v: Vec<Box<dyn RingMem>> = Vec::with_capacity(RINGS);
    for _ in 0..RINGS {
        v.push(Box::new(HostRing::create(CAP, GATE_BLOCKS)?));
    }
    LiveRings::new(v).ok_or_else(|| "no ring".to_string())
}

/// A ring in plain memory for the tests of this file and of the live host's.
#[cfg(test)]
pub mod tests_support {
    use super::*;
    use super::super::ring::KIND_HOLE;
    use std::sync::Arc;

    /// A ring in plain memory: the bytes a shader would have left, a fake address, and a record of the recycles.
    pub struct FakeRing {
        addr: u64,
        mem: Arc<Mutex<Vec<u8>>>,
        gates: Gates,
        notes: Notes,
        recycles: Arc<AtomicU64>,
    }

    impl FakeRing {
        pub fn new(addr: u64) -> FakeRing {
            let mut m = vec![0u8; HEADER_BYTES];
            m[4..8].copy_from_slice(&8u32.to_le_bytes());
            FakeRing { addr, mem: Arc::new(Mutex::new(m)), gates: Gates::over(addr + 0x1000, 16), notes: Notes::default(), recycles: Arc::new(AtomicU64::new(0)) }
        }

        /// The ring's bytes, shared (a test seeds and reads them).
        pub fn mem(&self) -> Arc<Mutex<Vec<u8>>> {
            self.mem.clone()
        }

        /// How many times the ring was recycled.
        pub fn recycles(&self) -> Arc<AtomicU64> {
            self.recycles.clone()
        }

        /// What a refusing shader leaves: one HOLE entry of `code` for command `seq` of queue `queue`, at `addr`.
        pub fn refuse(&self, seq: u32, code: u32, queue: u32, addr: u64) {
            self.refuse_with(seq, code, queue, addr, 0);
        }

        /// As `refuse`, with the entry's `extra` word (the plan's resource index of an extent entry).
        pub fn refuse_with(&self, seq: u32, code: u32, queue: u32, addr: u64, extra: u64) {
            let mut m = self.mem.lock();
            let count = u32::from_le_bytes(m[0..4].try_into().unwrap());
            m[0..4].copy_from_slice(&(count + 1).to_le_bytes());
            let mut e = vec![0u8; ENTRY_BYTES];
            e[0..4].copy_from_slice(&seq.to_le_bytes());
            e[4..8].copy_from_slice(&code.to_le_bytes());
            e[8..16].copy_from_slice(&addr.to_le_bytes());
            e[16..20].copy_from_slice(&queue.to_le_bytes());
            e[20..24].copy_from_slice(&KIND_HOLE.to_le_bytes());
            e[24..32].copy_from_slice(&extra.to_le_bytes());
            m.extend(e);
        }
    }

    impl RingMem for FakeRing {
        fn address(&self) -> u64 {
            self.addr
        }
        fn gates(&self) -> Gates {
            self.gates.clone()
        }
        fn notes(&self) -> Notes {
            self.notes.clone()
        }
        fn bytes(&self) -> Vec<u8> {
            self.mem.lock().clone()
        }
        fn recycle(&mut self) {
            self.recycles.fetch_add(1, Ordering::SeqCst);
            let mut m = self.mem.lock();
            m.truncate(HEADER_BYTES);
            m[0..4].copy_from_slice(&0u32.to_le_bytes());
            self.gates.rearm();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::FakeRing;
    use super::*;
    use super::super::ring::{CODE_DESC_GPU_UNMAPPED, KIND_HOLE};
    use std::sync::atomic::AtomicU64;
    use std::sync::Arc;

    fn pool(n: usize) -> (LiveRings, Arc<AtomicU64>) {
        let rings: Vec<FakeRing> = (0..n).map(|i| FakeRing::new(0x10_0000 * (i as u64 + 1))).collect();
        let recycles = rings[0].recycles();
        (LiveRings::new(rings.into_iter().map(|r| Box::new(r) as Box<dyn RingMem>).collect()).unwrap(), recycles)
    }

    #[test]
    fn a_pool_with_no_ring_is_none() {
        assert!(LiveRings::new(Vec::new()).is_none());
    }

    #[test]
    fn a_rotation_gives_the_next_ring_and_a_completed_epoch_reads_the_retired_one_once_names_the_hole_and_recycles_it() {
        let a = FakeRing::new(0x77_0000);
        let recycles = a.recycles();
        // A resolver refusal of command 7 of queue 5 lands in the first ring while it is current.
        a.refuse(7, CODE_DESC_GPU_UNMAPPED, 5, 0x1_2345_6780);
        let p = LiveRings::new(vec![Box::new(a), Box::new(FakeRing::new(0x88_0000))]).unwrap();
        assert_eq!(p.current().addr, 0x77_0000);
        p.rotate(3);
        assert_eq!(p.current().addr, 0x88_0000, "the next call records with the other ring");
        // Epoch 2 completes (an older one): the ring retired under epoch 3 is not read.
        assert!(p.drain(2).is_empty());
        assert_eq!(recycles.load(Ordering::SeqCst), 0);
        let holes = p.drain(3);
        assert_eq!(holes.len(), 1, "{holes:?}");
        assert_eq!(holes[0].name, "desc_gpu_unmapped");
        assert_eq!(holes[0].addr, 0x1_2345_6780);
        assert_eq!(holes[0].at.map(|a| (a.queue, a.seq)), Some((5, 7)));
        assert_eq!(recycles.load(Ordering::SeqCst), 1);
        // Read once: a second drain finds nothing, and the ring is free to take the next epoch.
        assert!(p.drain(10).is_empty());
        p.rotate(4);
        assert_eq!(p.current().addr, 0x77_0000, "the recycled ring is current again");
        assert!(p.row().contains("rotations=2 drained=1 entries=1 holes=1 pool_empty=0"), "{}", p.row());
    }

    #[test]
    fn with_no_free_ring_the_current_one_stays_and_the_miss_is_counted() {
        let (p, recycles) = pool(1);
        let a = p.current().addr;
        p.rotate(0);
        p.rotate(1);
        assert_eq!(p.current().addr, a, "never reset under a user");
        assert!(p.drain(5).is_empty());
        assert_eq!(recycles.load(Ordering::SeqCst), 0);
        assert!(p.row().contains("rotations=0") && p.row().contains("pool_empty=2"), "{}", p.row());
    }

    #[test]
    fn the_gates_of_a_ring_are_handed_out_until_they_are_used_and_start_over_when_it_is_recycled() {
        let mut r = FakeRing::new(0x10_0000);
        let g = r.gates();
        assert_eq!(g.take(2), 0x10_0000 + 0x1000);
        assert_eq!(g.take(1), 0x10_0000 + 0x1000 + 2 * GATE_BYTES);
        assert_eq!(g.taken(), 3);
        // Past the 16 blocks: no block, counted.
        assert_eq!(g.take(14), 0);
        assert_eq!((g.taken(), g.missed()), (16, 1));
        r.recycle();
        assert_eq!((g.taken(), g.missed()), (0, 0));
        assert_eq!(g.take(2), 0x10_0000 + 0x1000);
    }

    #[test]
    fn a_ring_that_filled_names_the_overflow() {
        let a = FakeRing::new(0x10_0000);
        // The header says 20 refusals asked for a slot; the ring holds 8 and the first lane that found it full left its command's number plus one.
        {
            let mem = a.mem();
            let mut m = mem.lock();
            m[0..4].copy_from_slice(&20u32.to_le_bytes());
            m[8..12].copy_from_slice(&9u32.to_le_bytes());
            for _ in 0..8 {
                m.extend(vec![0u8; ENTRY_BYTES]);
            }
        }
        let p = LiveRings::new(vec![Box::new(a), Box::new(FakeRing::new(0x20_0000))]).unwrap();
        p.rotate(0);
        let names: Vec<String> = p.drain(0).into_iter().map(|h| h.name).collect();
        assert!(names.contains(&"ring_overflow".to_string()), "{names:?}");
    }

    #[test]
    fn a_lane_past_an_extent_is_named_by_command_and_resource_apart_from_the_hole_lines() {
        let a = FakeRing::new(0x10_0000);
        // Two lanes of resource 3 of command 9 (queue 2), resource 5 of the same command, a buffer extent, and a refusal that is no extent.
        a.refuse_with(9, CODE_GLOBAL_OUT_OF_EXTENT, 2, 0x900, 3);
        a.refuse_with(9, CODE_GLOBAL_OUT_OF_EXTENT, 2, 0x100, 3);
        a.refuse_with(9, CODE_GLOBAL_OUT_OF_EXTENT, 2, 0x40, 5);
        a.refuse_with(11, CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT, 4, 0x20, 1);
        a.refuse(12, CODE_DESC_GPU_UNMAPPED, 2, 0x5000);
        let bytes = a.mem().lock().clone();
        let lane = |queue, seq, code, resource, offset| ExtentLane { queue, seq, code, resource, offset };
        assert_eq!(
            extent_lanes(&bytes),
            [
                lane(2, 9, CODE_GLOBAL_OUT_OF_EXTENT, 3, 0x100),
                lane(2, 9, CODE_GLOBAL_OUT_OF_EXTENT, 5, 0x40),
                lane(4, 11, CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT, 1, 0x20),
            ]
        );
        assert_eq!(
            extent_line(&lane(2, 9, CODE_GLOBAL_OUT_OF_EXTENT, 3, 0x100), 7),
            "NFRAME LIVE ring_extent global_out_of_extent q2 #9 resource 3 offset 0x100 epoch 7"
        );
        // No extent entry, a short slice: nothing named.
        let other = FakeRing::new(0x30_0000);
        other.refuse(1, CODE_DESC_GPU_UNMAPPED, 1, 8);
        let other_bytes = other.mem().lock().clone();
        assert!(extent_lanes(&other_bytes).is_empty() && extent_lanes(&[]).is_empty());
        let p = LiveRings::new(vec![Box::new(a), Box::new(FakeRing::new(0x20_0000))]).unwrap();
        p.rotate(7);
        assert!(p.row().contains("waiting=1"), "{}", p.row());
        let holes = p.drain(7);
        assert_eq!(holes.iter().filter(|h| h.name == "global_out_of_extent").count(), 2);
        let row = p.row();
        assert!(row.contains("extent_keys=3 extent_unlogged=0"), "{row}");
    }

    #[test]
    fn extent_lines_have_their_own_budget() {
        assert!(extent_line_wanted(0) && extent_line_wanted(EXTENT_LINES_MAX - 1));
        assert!(!extent_line_wanted(EXTENT_LINES_MAX) && !extent_line_wanted(u64::MAX));
    }

    /// Needs a device: `cargo test ... a_host_ring_on_the_device -- --ignored`. The real memory of a ring: made, its header holds its capacity,
    /// its gates are handed out from the gate buffer's address, a refusal written into the mapped bytes is read back by the pool, and the
    /// ring starts over with a zeroed gate block.
    #[test]
    #[ignore]
    fn a_host_ring_on_the_device() {
        let _device = crate::mem::test_state::DEVICE.lock();
        crate::gpu::vk::init().unwrap();
        let mut r = HostRing::create(16, 64).unwrap();
        assert_ne!(r.address(), 0);
        let b = r.bytes();
        assert_eq!((u32::from_le_bytes(b[0..4].try_into().unwrap()), u32::from_le_bytes(b[4..8].try_into().unwrap())), (0, 16));
        let g = r.gates();
        let first = g.take(2);
        assert_ne!(first, 0);
        assert_eq!(g.take(2), first + 2 * GATE_BYTES);
        // A shader's append, written by the host: the count, then the entry.
        unsafe {
            let h = r.ptr as *mut u32;
            h.write(1);
            let e = r.ptr.add(HEADER_BYTES) as *mut u32;
            e.write(9);
            e.add(1).write(CODE_DESC_GPU_UNMAPPED);
            (e.add(2) as *mut u64).write(0xabc000);
            e.add(4).write(3);
            e.add(5).write(KIND_HOLE);
            // A gate a shader marked.
            (r.gate_ptr as *mut u32).write(1);
        }
        let holes = holes_from_bytes_with(&r.bytes(), &[]);
        assert_eq!(holes.len(), 1);
        assert_eq!(holes[0].name, "desc_gpu_unmapped");
        r.recycle();
        assert_eq!(unsafe { (r.gate_ptr as *const u32).read() }, 0, "the handed-out gate block is zero again");
        assert_eq!(g.taken(), 0);
        let b = r.bytes();
        assert_eq!(b.len(), HEADER_BYTES, "no entry");
        let _ = vk::Buffer::null();
    }
}
