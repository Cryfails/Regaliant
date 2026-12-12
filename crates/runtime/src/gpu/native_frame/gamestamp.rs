//! The game's GPU clock stamps, measured by the device (rows L1-cp3-0097 and L1-cp3-0211, coverage fix-0023).
//!
//! What the game asks. RELEASE_MEM data_sel 3 (PAL `send_gpu_clock_counter`, Mesa `sid.h` EOP_DATA_SEL_TIMESTAMP) writes the GPU clock
//! counter at the end of the work before the packet; COPY_DATA src_sel 9 (PAL `gpu_clock_count`, `sid.h` COPY_DATA_TIMESTAMP) writes the
//! same counter when the command processor reaches the packet. PAL's own `UniversalCmdBuffer::CmdWriteTimestamp` (gfx9UniversalCmdBuffer.cpp)
//! writes one timestamp query with either packet: RELEASE_MEM BOTTOM_OF_PIPE_TS with send_gpu_clock_counter for every non-CP stage, COPY_DATA
//! gpu_clock_count on the micro engine for the CP stages. So data_sel 3 is a timestamp after all earlier work (Vulkan ALL_COMMANDS) and
//! source 9 a timestamp at the top of the pipe (Vulkan TOP_OF_PIPE).
//!
//! The system clock forms. RELEASE_MEM data_sel 4 (PAL `send_system_clock_counter`; Linux `nvd.h`: "4 - send 64bit sys counter value") and
//! COPY_DATA src_sel 10 (PAL `system_clock_count`) are the same stamps as 3 and 9. Best evidence, not proof (no PS5 value is public): Linux
//! `amdgpu_atomfirmware.c` ("if asic is Navi+, the rlc reference clock is used for system clock"; `spll->reference_freq = core_refclk_10khz`) puts the
//! Navi+ system clock on the RLC reference clock, the GPU clock counter's own source, and gfx_v10_0.c reads the GFX10 100 MHz counter (the SMUIO TSC,
//! "The SMUIO TSC clock frequency is 100MHz") as the GPU clock counter. The game's consumer divides by 100,000,000 for every stamp it reads. All four
//! forms therefore take the one device counter in 10 ns ticks, and each is counted under a label (`gpu_clock_refclk_100mhz`, plus
//! `release_mem_system_clock_as_device_stamp` and `copy_data_system_clock_as_device_stamp` for the system clock forms), never refused.
//!
//! The unit, from the game's own code. The eboot's only data_sel 3 source is its GPU profiler (eboot+0x99a080 and +0x99a0d0: event 0x28
//! BOTTOM_OF_PIPE_TS, data_sel 3, a marker's begin at +0 and end at +0x20). Its consumer (eboot+0x999730) stores the stamp frequency itself,
//! `mov QWORD PTR [rcx],0x5f5e100` (100,000,000, at +0x99977c), and turns end - begin into milliseconds as delta * 1000.0 / frequency
//! (+0x999b25, +0x999b2d). The game's unit is therefore 100 MHz: one game tick is 10 ns (`GAME_NS_PER_TICK`). The consumer only uses
//! differences and the order begin <= end inside its frame (a marker with begin - 1 >= end is dropped, +0x999830): the zero point is free,
//! the order is not.
//!
//! How it is measured (a PC engine's way): one vkCmdWriteTimestamp2 per stamp into a query of the batch's block, in the batch's own command
//! buffer at the stamp's place; the block (`PER_BLOCK` queries) is reset once per batch that stamps, by one vkResetQueryPool on the host at
//! the batch's first stamp (Vulkan 1.2 `hostQueryReset`, valid inside a rendering instance, and the block is free: every stamp it held was
//! read after its batch completed). A batch without stamps books and resets nothing. A device that does not enable `hostQueryReset` keeps
//! the older way (named fallback): one vkCmdResetQueryPool at every batch's first command (a fresh command buffer, outside any rendering
//! instance: vkCmdResetQueryPool must be outside a render pass). The value is read once per block, after the batch is done (its timeline value has
//! passed: never a wait), and written to the game's word by the completion thread. Vulkan, vkCmdWriteTimestamp2: "Timestamps written by this
//! command must be in the VK_TIME_DOMAIN_DEVICE_KHR time domain. If an overflow occurs, the timestamp value must wrap back to zero."
//! VkPhysicalDeviceLimits: "timestampPeriod is the number of nanoseconds required for a timestamp query to be incremented by 1."
//! VkQueueFamilyProperties: "timestampValidBits is the unsigned integer count of meaningful bits in the timestamps written via
//! vkCmdWriteTimestamp2 or vkCmdWriteTimestamp. The valid range for the count is 36 to 64 bits, or a value of 0, indicating no support for
//! timestamps." The game compares stamps of different batches and queues, and the spec orders timestamps across submissions only "If
//! VK_KHR_calibrated_timestamps or VK_EXT_calibrated_timestamps is enabled": a device without it is a named stop.
//!
//! `timestampValidBits` is per queue family, so the order reference of the unwrap and the never-less rule is kept per family (`Book`);
//! counts of two families are never compared by software, their order is the device's (calibrated timestamps).
//!
//! Device facts enter only as a [`Report`] (the queue families' valid bits, the period, whether calibrated timestamps and the host reset are enabled); the
//! same code runs on every device. A stamp that cannot be measured is refused by name and its word is not written (`name`).
//!
//! Cost. Per stamp: one vkCmdWriteTimestamp2 (a few ns of GPU time) and one leaf lock. Per batch: one lock to mark its start, no GPU work;
//! per batch with stamps one vkResetQueryPool of `PER_BLOCK` queries on the host (the fallback: one vkCmdResetQueryPool at every batch's
//! start, stamps or not); per batch with stamps one vkGetQueryPoolResults at completion (about 1 us on the completion thread). The pool holds
//! MAX_QUEUES * BLOCKS * PER_BLOCK timestamp queries. The conversion to the game's unit is exact integer math (`game_ticks`).

use super::submit::MAX_QUEUES;
use crate::gpu::native_frame::hostlife::vk_lost;
use ash::vk;
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Nanoseconds per game tick: the game divides stamp differences by 100,000,000 (eboot+0x99977c, +0x999b2d).
pub const GAME_NS_PER_TICK: u64 = 10;
/// Stamps one batch may hold (its block of queries).
pub const PER_BLOCK: u32 = 256;
/// Blocks per queue: batches of a queue whose stamps may be waiting to be read.
pub const BLOCKS: u32 = 32;

/// Refusal names. A refused stamp's word is not written.
pub mod name {
    /// The queue family of the stamp's queue reports `timestampValidBits` 0.
    pub const NO_TIMESTAMP_BITS: &str = "gpu_stamp_no_timestamp_bits";
    /// The device has no calibrated timestamps enabled: the spec does not order timestamps of different submissions.
    pub const ORDER_UNPROVEN: &str = "gpu_stamp_order_unproven";
    /// No device stream to write the timestamp in (a replay or a reader with no live engine, or no query pool).
    pub const NOT_MEASURED: &str = "gpu_stamp_not_measured";
    /// More than `PER_BLOCK` stamps in one batch.
    pub const BATCH_FULL: &str = "gpu_stamp_batch_full";
    /// The queue's next block still holds stamps not yet read.
    pub const RING_FULL: &str = "gpu_stamp_ring_full";
    /// The batch is done but its timestamp result is not available, or the read failed.
    pub const UNAVAILABLE: &str = "gpu_stamp_unavailable";
    /// COPY_DATA source 9 to a register: the reader would need the GPU time while it walks.
    pub const TO_REGISTER: &str = "gpu_stamp_to_register";
}

/// What the device offers, as it reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    /// Per queue slot: its family's `timestampValidBits`.
    pub valid_bits: [u32; MAX_QUEUES],
    /// Per queue slot: its queue family's index. Slots of one family share one order reference (`Book::value`): `timestampValidBits` is per
    /// queue family (Vulkan, VkQueueFamilyProperties), so two families may count with different widths.
    pub family: [u32; MAX_QUEUES],
    /// `VkPhysicalDeviceLimits::timestampPeriod`.
    pub period_ns: f32,
    /// The device's `hostQueryReset` feature (Vulkan 1.2) is enabled: a block of queries is reset by `vkResetQueryPool` at the batch's first
    /// stamp. Without it the block is reset in the batch's command buffer at its first command (outside any rendering instance, as
    /// vkCmdResetQueryPool requires), whether the batch stamps or not.
    pub host_reset: bool,
    /// VK_EXT_calibrated_timestamps (or the KHR one) is enabled on the device.
    pub calibrated: bool,
}

/// A device tick (unwrapped) in the game's unit: floor(ticks * period / 10 ns), exact. The period is the f32 the device reports, taken as the
/// exact value it holds (mantissa * 2^exponent), so the product is integer math in 128 bits: no rounding of large counts (a device counter
/// near 2^60 would lose 8 bits in an f64). Monotone in `ticks`; saturates at u64::MAX; a period that is not a positive finite number gives 0.
pub fn game_ticks(ticks: u64, period_ns: f32) -> u64 {
    if !(period_ns.is_finite() && period_ns > 0.0) {
        return 0;
    }
    let bits = period_ns.to_bits();
    let (exp_field, frac) = ((bits >> 23) & 0xFF, bits & 0x7F_FFFF);
    let (mant, exp) = if exp_field == 0 { (frac, -149i32) } else { (frac | 0x80_0000, exp_field as i32 - 150) };
    let num = u128::from(ticks) * u128::from(mant);
    let ns_scaled = if exp >= 0 { num.checked_shl(exp as u32).filter(|v| v >> exp == num).unwrap_or(u128::MAX) } else { num >> (-exp) as u32 };
    // (floor(floor(x / 2^k) / 10) is floor(x / (10 * 2^k)) for whole numbers.)
    u64::try_from(ns_scaled / u128::from(GAME_NS_PER_TICK)).unwrap_or(u64::MAX)
}

/// A raw timestamp of `bits` valid bits made a 64-bit count, nearest to `prev` (the newest count read so far): forward when it is less than
/// half a wrap ahead, else backward (stamps of two queues are read out of order). 64 bits: the raw value.
pub fn unwrap(prev: Option<u64>, raw: u64, bits: u32) -> u64 {
    if bits >= 64 {
        return raw;
    }
    let m = (1u64 << bits) - 1;
    let raw = raw & m;
    let Some(p) = prev else { return raw };
    let d = raw.wrapping_sub(p) & m;
    if d < 1u64 << (bits - 1) {
        p.wrapping_add(d)
    } else {
        // (Backward by (m - d) + 1; before the first wrap there is nothing behind zero, so it is forward.)
        p.checked_sub((m - d) + 1).unwrap_or_else(|| p.wrapping_add(d))
    }
}

/// A booked stamp: queue slot (3 bits), block and index in one word (`Effect::Stamp::at`).
pub fn pack(slot: usize, block: u32, index: u32) -> u64 {
    (slot as u64 & 7) | (u64::from(block) << 3) | (u64::from(index) << 32)
}

fn unpack(at: u64) -> (usize, u32, u32) {
    ((at & 7) as usize, ((at >> 3) & 0x1FFF_FFFF) as u32, (at >> 32) as u32)
}

/// The first query of `block` of queue `slot`.
pub fn first_query(slot: usize, block: u32) -> u32 {
    (slot as u32 * BLOCKS + block) * PER_BLOCK
}

#[derive(Clone, Default)]
struct Block {
    /// Stamps written in it (queries `0..used`).
    used: u32,
    /// Stamps whose value was taken (the block is free again when `taken == used`).
    taken: u32,
    /// The values read (None: not available), once per block.
    vals: Option<Vec<Option<u64>>>,
}

#[derive(Clone)]
struct Slot {
    blocks: Vec<Block>,
    next: u32,
    open: Option<u32>,
    /// A batch began (lazy reset) and has not booked a block yet: its first stamp does.
    fresh: bool,
}

/// What the book counts (the row's numbers).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    pub recorded: u64,
    pub written: u64,
    pub reads: u64,
    pub unavailable: u64,
    pub ring_full_batches: u64,
    /// Blocks reset (one per batch with stamps when the host resets; one per batch otherwise).
    pub resets: u64,
}

/// The bookkeeping, apart from the device (the tests drive it with made-up reports and a fake read).
pub struct Book {
    report: Report,
    slots: Vec<Slot>,
    /// Per queue slot: the first slot of its queue family (the slot that holds the family's `prev`).
    rep: [usize; MAX_QUEUES],
    /// Per family (at its first slot): the newest unwrapped device count read, the reference of `unwrap` and of the never-less rule. A
    /// count of one family is not compared with another family's: their widths may differ, and the order across families is the device's
    /// (calibrated timestamps, `measurable`).
    prev: [Option<u64>; MAX_QUEUES],
    pub totals: Totals,
}

impl Book {
    pub fn new(report: Report) -> Book {
        let slot = Slot { blocks: vec![Block::default(); BLOCKS as usize], next: 0, open: None, fresh: false };
        let mut rep = [0usize; MAX_QUEUES];
        for (i, r) in rep.iter_mut().enumerate() {
            *r = (0..i).find(|&j| report.family[j] == report.family[i]).unwrap_or(i);
        }
        Book { report, slots: vec![slot; MAX_QUEUES], rep, prev: [None; MAX_QUEUES], totals: Totals::default() }
    }

    fn measurable(&self, slot: usize) -> Result<(), &'static str> {
        if self.report.valid_bits[slot] == 0 {
            return Err(name::NO_TIMESTAMP_BITS);
        }
        if !self.report.calibrated {
            return Err(name::ORDER_UNPROVEN);
        }
        Ok(())
    }

    /// A batch of queue `slot` begins: called once by the spine for every command buffer it begins (`Spine::set_batch_begin`: the live
    /// recorder's first command, and a same-queue wait's barrier too, which can open a batch before any recorder does), so a block never
    /// outlives its batch and a stamp of a later batch never joins an earlier batch's block (that batch may be done and its block read).
    /// With the host reset (`Report::host_reset`) nothing is booked or reset here: the batch's first stamp
    /// books its block (`take`), so a batch without stamps costs nothing. Otherwise: the first query of the batch's block, to reset in its
    /// command buffer, or None (the queue is not measured, or its next block still holds unread stamps: the batch's stamps are refused by
    /// name). The open block is used again when it has no stamps.
    pub fn begin(&mut self, slot: usize) -> Option<u32> {
        if slot >= MAX_QUEUES || self.measurable(slot).is_err() {
            return None;
        }
        if self.report.host_reset {
            let s = &mut self.slots[slot];
            s.open = None;
            s.fresh = true;
            return None;
        }
        let s = &mut self.slots[slot];
        let b = match s.open {
            Some(b) if s.blocks[b as usize].used == 0 => b,
            _ => {
                let b = s.next;
                let blk = &s.blocks[b as usize];
                if blk.taken != blk.used {
                    s.open = None;
                    self.totals.ring_full_batches += 1;
                    return None;
                }
                s.next = (b + 1) % BLOCKS;
                b
            }
        };
        s.blocks[b as usize] = Block::default();
        s.open = Some(b);
        self.totals.resets += 1;
        Some(first_query(slot, b))
    }

    /// A stamp of queue `slot`'s open batch: (its booking, the query to write, the block's first query when this stamp is the batch's first
    /// and the host must reset the block now), or the refusal.
    pub fn take(&mut self, slot: usize) -> Result<(u64, u32, Option<u32>), &'static str> {
        if slot >= MAX_QUEUES {
            return Err(name::NOT_MEASURED);
        }
        self.measurable(slot)?;
        let s = &mut self.slots[slot];
        let mut reset = None;
        let b = match s.open {
            Some(b) => b,
            None if s.fresh => {
                // (The batch's first stamp: its block is booked now. Counted once per batch: its later stamps find no open block.)
                s.fresh = false;
                let b = s.next;
                let blk = &s.blocks[b as usize];
                if blk.taken != blk.used {
                    self.totals.ring_full_batches += 1;
                    return Err(name::RING_FULL);
                }
                s.next = (b + 1) % BLOCKS;
                s.blocks[b as usize] = Block::default();
                s.open = Some(b);
                self.totals.resets += 1;
                reset = Some(first_query(slot, b));
                b
            }
            None => return Err(name::RING_FULL),
        };
        let blk = &mut s.blocks[b as usize];
        if blk.used >= PER_BLOCK {
            return Err(name::BATCH_FULL);
        }
        let i = blk.used;
        blk.used += 1;
        self.totals.recorded += 1;
        Ok((pack(slot, b, i), first_query(slot, b) + i, reset))
    }

    /// The value of booked stamp `at` in the game's unit, once its batch is done. The block's stamps are read in one call the first time
    /// (`read(first_query, out)`: a value and its availability per query; false when the call failed).
    pub fn value(&mut self, at: u64, read: &mut dyn FnMut(u32, &mut [[u64; 2]]) -> bool) -> Result<u64, &'static str> {
        let (slot, b, i) = unpack(at);
        if slot >= MAX_QUEUES || b >= BLOCKS {
            self.totals.unavailable += 1;
            return Err(name::UNAVAILABLE);
        }
        let blk = &mut self.slots[slot].blocks[b as usize];
        if i >= blk.used || blk.taken >= blk.used {
            self.totals.unavailable += 1;
            return Err(name::UNAVAILABLE);
        }
        // (The cached values cover the stamps booked when they were read. A stamp booked into the block after that read, whose own batch is
        // done now (`i` is past the cache), is read again: Vulkan vkGetQueryPoolResults may read a query any number of times, and each query it
        // returns was reset and written by a batch that is done. A block holds one batch's stamps (`begin`), so this is the safety net, not the
        // normal path; and no index below can run past the cache.)
        if blk.vals.as_ref().is_none_or(|v| v.len() <= i as usize) {
            let mut buf = vec![[0u64; 2]; blk.used as usize];
            let ok = read(first_query(slot, b), &mut buf);
            self.totals.reads += 1;
            blk.vals = Some(buf.iter().map(|q| (ok && q[1] != 0).then_some(q[0])).collect());
        }
        blk.taken += 1;
        let Some(raw) = blk.vals.as_ref().and_then(|v| v.get(i as usize).copied().flatten()) else {
            self.totals.unavailable += 1;
            return Err(name::UNAVAILABLE);
        };
        // (The order reference is the slot's queue family's: its own valid bits, its own newest count.)
        let f = self.rep[slot];
        let u = unwrap(self.prev[f], raw, self.report.valid_bits[slot]);
        self.prev[f] = Some(self.prev[f].map_or(u, |p| p.max(u)));
        self.totals.written += 1;
        Ok(game_ticks(u, self.report.period_ns))
    }
}

// ---------------------------------------------------------------------------------------------
// The reader: COPY_DATA source 9
// ---------------------------------------------------------------------------------------------

impl<D: super::issue::allwhy::ReplayDiagnostics> super::reader::Reader<D> {
    /// COPY_DATA source 9 (`gpu_clock_count`) or 10 (`system_clock_count`: the same counter, see the module doc) to `dst_sel` at `dst_a`, 64 bits when `wide` (count_sel) else the low 32: a top-of-pipe
    /// device timestamp at this place of the stream, written to memory when its batch is done. The batch is not closed (it is not an
    /// end-of-pipe packet): the effect rides the open batch, which holds the timestamp's command buffer. To a register the value would be
    /// needed while the reader walks: refused by name. Other destinations keep the COPY_DATA refusals.
    pub(super) fn copy_data_stamp(&mut self, src_sel: u32, dst_sel: u32, dst_a: u64, wide: bool) {
        let bytes = if wide { 8 } else { 4 };
        match dst_sel {
            0 => self.note_skip(name::TO_REGISTER),
            1 | 2 | 5 => {
                if !self.host.mapped(dst_a, bytes) {
                    self.note_skip(super::name::COPY_DATA_DST_OUTSIDE_MEMORY);
                    return;
                }
                self.count_clock_stamp(src_sel == 10, true);
                let Some((s, slot)) = self.spine.clone() else {
                    self.note_skip(name::NOT_MEASURED);
                    return;
                };
                let at = match self.live.as_ref().map_or(Err(name::NOT_MEASURED), |l| l.stamp(true)) {
                    Ok(at) => at,
                    Err(n) => {
                        self.note_skip(n);
                        return;
                    }
                };
                match s.after_recorded(slot, super::submit::Effect::Stamp { addr: dst_a, at, wide }) {
                    Ok(true) => {}
                    // (The open batch holds the timestamp's command buffer, so the effect is attached; an idle queue would have none.)
                    Ok(false) => self.note_skip(name::NOT_MEASURED),
                    Err(super::submit::Stop(n)) => self.stop(n, self.cur_packet),
                }
            }
            other => self.note_skip_detail(super::name::COPY_DATA_DST_UNSUPPORTED, other),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------------------------------

struct Dev {
    pool: vk::QueryPool,
    book: Mutex<Book>,
}

static DEV: OnceLock<Option<Dev>> = OnceLock::new();
/// Why there is no device book (the row names it).
static WHY_NOT: Mutex<Option<String>> = Mutex::new(None);
/// Stamps whose value was asked with no device book (counted, never written).
static NOT_MEASURED_AT_COMPLETION: AtomicU64 = AtomicU64::new(0);

/// The device's report: the queue slots' family valid bits (slot 0 the graphics family, every other slot the compute family or the graphics
/// family when the device has none of its own, as `gputime`), the period, and whether calibrated timestamps are enabled.
fn report_of(c: &crate::gpu::vk::Ctx) -> Report {
    let props = unsafe { c.instance.get_physical_device_queue_family_properties(c.pdev) };
    let bits_of = |f: u32| props.get(f as usize).map_or(0, |p| p.timestamp_valid_bits);
    let mut valid_bits = [0u32; MAX_QUEUES];
    let mut fam = [0u32; MAX_QUEUES];
    for (slot, b) in valid_bits.iter_mut().enumerate() {
        let family = if slot == 0 { c.queue_family } else { c.compute.as_ref().map_or(c.queue_family, |k| k.family) };
        fam[slot] = family;
        *b = bits_of(family);
    }
    Report { valid_bits, family: fam, period_ns: c.limits.timestamp_period, calibrated: c.calibrated.is_some(), host_reset: c.host_query_reset }
}

fn make() -> Option<Dev> {
    let c = crate::gpu::vk::try_ctx()?;
    let report = report_of(c);
    let book = Mutex::new(Book::new(report));
    if !report.calibrated || report.valid_bits.iter().all(|&b| b == 0) {
        // (No query is ever written: every stamp is refused by its name in `Book::take`.)
        return Some(Dev { pool: vk::QueryPool::null(), book });
    }
    let total = MAX_QUEUES as u32 * BLOCKS * PER_BLOCK;
    match unsafe { c.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(total), None).map_err(vk_lost("vkCreateQueryPool")) } {
        Ok(pool) => Some(Dev { pool, book }),
        Err(e) => {
            *WHY_NOT.lock() = Some(format!("query_pool_{e:?}"));
            None
        }
    }
}

fn get() -> Option<&'static Dev> {
    DEV.get_or_init(make).as_ref()
}

/// A batch of queue `slot` begins in `cb` (its first command, outside any rendering instance). With the host reset nothing is recorded: the
/// batch's first stamp resets its block (`record`). Without it the block of stamp queries is reset in `cb` here.
pub fn begin(slot: usize, cb: vk::CommandBuffer) {
    let Some(d) = get() else { return };
    let first = d.book.lock().begin(slot);
    if let Some(first) = first {
        unsafe { crate::gpu::vk::ctx().device.cmd_reset_query_pool(cb, d.pool, first, PER_BLOCK) };
    }
}

/// A game stamp at this place of `cb` (queue `slot`'s open batch): after all earlier work (`top` false: RELEASE_MEM data_sel 3) or when
/// the command processor reaches it (`top` true: COPY_DATA source 9). The booking for `Effect::Stamp`, or the refusal.
pub fn record(slot: usize, cb: vk::CommandBuffer, top: bool) -> Result<u64, &'static str> {
    let Some(d) = get() else { return Err(name::NOT_MEASURED) };
    let (at, q, reset) = d.book.lock().take(slot)?;
    if let Some(first) = reset {
        // (Vulkan 1.2 vkResetQueryPool: the block is free, every stamp it held was read after its batch completed; valid inside a rendering
        // instance, which vkCmdResetQueryPool is not.)
        unsafe { crate::gpu::vk::ctx().device.reset_query_pool(d.pool, first, PER_BLOCK) };
    }
    let stage = if top { vk::PipelineStageFlags2::TOP_OF_PIPE } else { vk::PipelineStageFlags2::ALL_COMMANDS };
    unsafe { crate::gpu::vk::ctx().device.cmd_write_timestamp2(cb, stage, d.pool, q) };
    Ok(at)
}

/// The value of booked stamp `at` in the game's unit, once its batch is done (the completion thread). Never waits.
pub fn value(at: u64) -> Result<u64, &'static str> {
    let Some(d) = DEV.get().and_then(Option::as_ref) else {
        NOT_MEASURED_AT_COMPLETION.fetch_add(1, Ordering::Relaxed);
        return Err(name::NOT_MEASURED);
    };
    let dev = &crate::gpu::vk::ctx().device;
    let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
    d.book.lock().value(at, &mut |first, buf| {
        // (NOT_READY is an answer, not a failure: the availability words say which queries hold a result.)
        let got = unsafe { dev.get_query_pool_results(d.pool, first, buf, flags).map_err(vk_lost("vkGetQueryPoolResults")) };
        got.is_ok() || got == Err(vk::Result::NOT_READY)
    })
}

/// The row part: stamps recorded and written, block reads, and what was not available.
pub fn row() -> String {
    let late = NOT_MEASURED_AT_COMPLETION.load(Ordering::Relaxed);
    let Some(d) = DEV.get().and_then(Option::as_ref) else {
        return match WHY_NOT.lock().as_deref() {
            Some(w) => format!(" game_stamps=off_{w}"),
            None => format!(" game_stamps=not_started game_stamps_not_measured={late}"),
        };
    };
    let t = d.book.lock().totals;
    format!(
        " game_stamps_recorded={} game_stamps_written={} game_stamp_reads={} game_stamp_resets={} {}={} game_stamp_batches_ring_full={} game_stamps_not_measured={late}",
        t.recorded,
        t.written,
        t.reads,
        t.resets,
        name::UNAVAILABLE,
        t.unavailable,
        t.ring_full_batches
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn report(bits: u32) -> Report {
        Report { valid_bits: [bits; MAX_QUEUES], family: [0; MAX_QUEUES], period_ns: 1.0, calibrated: true, host_reset: false }
    }

    /// The host-reset form (lazy: a block is booked and reset at a batch's first stamp), one family.
    fn lazy_report(bits: u32) -> Report {
        Report { host_reset: true, ..report(bits) }
    }

    /// A fake pool: the raw value of every query a "device" wrote.
    #[derive(Default)]
    struct Fake {
        q: HashMap<u32, u64>,
        reads: u32,
    }

    impl Fake {
        fn read(&mut self, first: u32, out: &mut [[u64; 2]]) -> bool {
            self.reads += 1;
            for (k, o) in out.iter_mut().enumerate() {
                *o = self.q.get(&(first + k as u32)).map_or([0, 0], |&t| [t, 1]);
            }
            true
        }
    }

    fn value(b: &mut Book, f: &mut Fake, at: u64) -> Result<u64, &'static str> {
        b.value(at, &mut |q, o| f.read(q, o))
    }

    /// Ticks to the game's 100 MHz unit for periods of 1 ns, 10 ns, 3 ns and a non-integer period (a 19.2 MHz counter).
    #[test]
    fn gamestamp_ticks_to_game_unit() {
        assert_eq!(game_ticks(1000, 1.0), 100);
        assert_eq!(game_ticks(1005, 1.0), 100);
        assert_eq!(game_ticks(7, 10.0), 7);
        assert_eq!(game_ticks(10, 3.0), 3);
        // 192 ticks of 52.083332 ns are 9999.99975 ns: 999 whole game ticks.
        assert_eq!(game_ticks(192, 52.083332), 999);
        assert_eq!(game_ticks(1_000_000, 52.083332), 5_208_333);
        assert_eq!(game_ticks(0, 52.083332), 0);
        // A device counter near 2^60 (one such device read 1.8e18 ns): every 10 ns is one game tick, nothing rounded away.
        let t = 1_796_860_986_835_813_761u64;
        assert_eq!(game_ticks(t, 1.0), t / 10);
        for k in 0..40u64 {
            assert_eq!(game_ticks(t + k, 1.0), (t + k) / 10);
        }
        assert_eq!(game_ticks(u64::MAX, 1.0), u64::MAX / 10);
        assert_eq!(game_ticks(u64::MAX, 40.0), u64::MAX, "saturates");
        assert_eq!(game_ticks(5, 0.0), 0);
        // Monotone over a run of counts.
        let mut last = 0;
        for t in (0..1_000_000u64).step_by(997) {
            let v = game_ticks(t, 52.083332);
            assert!(v >= last);
            last = v;
        }
    }

    /// Valid bits 64 keep the raw value; 36 bits are masked and unwrapped forward over a wrap and backward for an earlier stamp of another
    /// queue read later.
    #[test]
    fn gamestamp_valid_bits_mask_and_wrap() {
        let w = 1u64 << 36;
        assert_eq!(unwrap(Some(5), u64::MAX - 3, 64), u64::MAX - 3);
        assert_eq!(unwrap(None, 3 | (0xF << 36), 36), 3, "bits above the valid range are masked");
        assert_eq!(unwrap(Some(w - 5), 3, 36), w + 3, "forward over the wrap");
        assert_eq!(unwrap(Some(w + 3), w - 9, 36), w - 9, "backward: an earlier stamp read later");
        assert_eq!(unwrap(Some(3), w - 9, 36), w - 9, "nothing is behind the first count: forward");
        assert_eq!(unwrap(Some(10 * w + 100), 50, 36), 10 * w + 50);
    }

    /// A queue whose family reports no timestamp bits is refused by name and writes nothing; the other queues still work.
    #[test]
    fn gamestamp_zero_bits_family_refused() {
        let mut r = report(64);
        r.valid_bits[1] = 0;
        let mut b = Book::new(r);
        assert_eq!(b.begin(1), None);
        assert_eq!(b.take(1), Err(name::NO_TIMESTAMP_BITS));
        assert_eq!(b.begin(0), Some(first_query(0, 0)));
        assert!(b.take(0).is_ok());
        assert_eq!(b.totals.recorded, 1);
    }

    /// A device without calibrated timestamps: the order of stamps of different submissions is not defined, every stamp is refused.
    #[test]
    fn gamestamp_no_calibrated_refused() {
        let mut r = report(64);
        r.calibrated = false;
        let mut b = Book::new(r);
        for s in 0..MAX_QUEUES {
            assert_eq!(b.begin(s), None);
            assert_eq!(b.take(s), Err(name::ORDER_UNPROVEN));
        }
        assert_eq!(b.totals.recorded, 0);
    }

    /// 40 batches on 3 queues with 36 valid bits, the device counter crossing a wrap, read in completion order with the queues interleaved:
    /// the values written are never less than those of batches that ran before them, and blocks are reused.
    #[test]
    fn gamestamp_later_batches_never_less() {
        let w = 1u64 << 36;
        let mut b = Book::new(Report { valid_bits: [36; MAX_QUEUES], family: [0; MAX_QUEUES], period_ns: 10.0, calibrated: true, host_reset: false });
        let mut f = Fake::default();
        let mut clock = w - 4000;
        let mut booked: Vec<(u64, u64)> = Vec::new();
        for n in 0..40u64 {
            let slot = (n % 3) as usize;
            b.begin(slot).expect("a free block");
            for _ in 0..3 {
                let (at, q, _) = b.take(slot).unwrap();
                clock += 37;
                f.q.insert(q, clock & (w - 1));
                booked.push((at, clock));
            }
            // Read once the queue's batch is done: every third batch, two queues behind (out of order).
            if n % 3 == 2 {
                let mut got: Vec<(u64, u64)> = Vec::new();
                for &(at, t) in booked.iter().rev() {
                    got.push((t, value(&mut b, &mut f, at).unwrap()));
                }
                booked.clear();
                got.sort();
                for p in got.windows(2) {
                    assert!(p[1].1 >= p[0].1, "{p:?}");
                }
                assert_eq!(got.last().unwrap().1, (got.last().unwrap().0 as f64 * 10.0 / 10.0) as u64);
            }
        }
        assert!(clock > w, "the counter wrapped");
        assert_eq!(b.totals.written, 3 * 39);
        assert_eq!(b.totals.unavailable, 0);
    }

    /// A block's stamps cost one read; a batch past PER_BLOCK is refused; the next block with unread stamps refuses the batch's stamps
    /// (never a wait); a block frees once all its stamps were taken; an unavailable result is named.
    #[test]
    fn gamestamp_one_read_per_block_and_ring_full() {
        let mut b = Book::new(report(64));
        let mut f = Fake::default();
        b.begin(0).unwrap();
        let mut ats = Vec::new();
        for k in 0..PER_BLOCK {
            let (at, q, _) = b.take(0).unwrap();
            f.q.insert(q, 1000 + u64::from(k));
            ats.push(at);
        }
        assert_eq!(b.take(0), Err(name::BATCH_FULL));
        for (k, &at) in ats.iter().enumerate() {
            assert_eq!(value(&mut b, &mut f, at), Ok(game_ticks(1000 + k as u64, 1.0)));
        }
        assert_eq!(f.reads, 1, "one read for the whole block");
        // Fill the ring: BLOCKS batches each with one unread stamp; the next batch finds its block in use.
        let mut held = Vec::new();
        for _ in 0..BLOCKS {
            assert!(b.begin(0).is_some());
            held.push(b.take(0).unwrap().0);
        }
        assert_eq!(b.begin(0), None);
        assert_eq!(b.take(0), Err(name::RING_FULL));
        assert_eq!(b.totals.ring_full_batches, 1);
        // The oldest block's stamp is taken (never written by the fake device: unavailable, named); its block is free again.
        assert_eq!(value(&mut b, &mut f, held[0]), Err(name::UNAVAILABLE));
        assert_eq!(b.totals.unavailable, 1);
        assert!(b.begin(0).is_some());
        // A booking taken twice or never made is unavailable, never a wrong value.
        assert_eq!(value(&mut b, &mut f, held[0]), Err(name::UNAVAILABLE));
        assert_eq!(value(&mut b, &mut f, pack(7, BLOCKS - 1, 3)), Err(name::UNAVAILABLE));
    }

    /// Slots 0 and 3 are one queue family with 36 valid bits, slots 1 and 2 another with 64: each family unwraps against its own newest count
    /// (`timestampValidBits` is per queue family), so a 64-bit count read first does not pull a 36-bit stamp to its size, and a 36-bit wrap
    /// does not touch the 64-bit family. Slots of one family still share their reference.
    #[test]
    fn gamestamp_two_families_unwrap_independently() {
        let w = 1u64 << 36;
        let mut valid_bits = [36u32; MAX_QUEUES];
        let mut family = [0u32; MAX_QUEUES];
        for s in [1, 2] {
            valid_bits[s] = 64;
            family[s] = 1;
        }
        let mut b = Book::new(Report { valid_bits, family, period_ns: 10.0, calibrated: true, host_reset: false });
        let mut f = Fake::default();
        let mut stamp = |b: &mut Book, f: &mut Fake, slot: usize, raw: u64| {
            b.begin(slot).expect("a free block");
            let (at, q, _) = b.take(slot).unwrap();
            f.q.insert(q, raw);
            at
        };
        // The 64-bit family reads a count far above 2^36 first.
        let big = 3 * (1u64 << 40) + 7;
        let a = stamp(&mut b, &mut f, 1, big);
        assert_eq!(value(&mut b, &mut f, a), Ok(big));
        // A 36-bit stamp read after it is its own count (a shared reference would have unwrapped it next to `big`).
        let a = stamp(&mut b, &mut f, 0, 100);
        assert_eq!(value(&mut b, &mut f, a), Ok(100));
        // The 36-bit family crosses a wrap; slot 3 of the same family reads after slot 0 and goes forward with it.
        let a = stamp(&mut b, &mut f, 0, w - 5);
        assert_eq!(value(&mut b, &mut f, a), Ok(w - 5));
        let a = stamp(&mut b, &mut f, 3, 3);
        assert_eq!(value(&mut b, &mut f, a), Ok(w + 3), "slot 3 shares slot 0's reference");
        // The 64-bit family is not moved by the other family's wrap; its slots share a reference and 64 bits are the raw value.
        let a = stamp(&mut b, &mut f, 2, big + 50);
        assert_eq!(value(&mut b, &mut f, a), Ok(big + 50));
        let a = stamp(&mut b, &mut f, 1, big + 20);
        assert_eq!(value(&mut b, &mut f, a), Ok(big + 20), "an earlier stamp read later keeps its own count");
        assert_eq!(b.totals.written, 6);
        assert_eq!(b.totals.unavailable, 0);
        // The newest counts are per family.
        assert_eq!(b.prev[0], Some(w + 3));
        assert_eq!(b.prev[1], Some(big + 50));
        assert_eq!(b.prev[2], None, "slot 2 holds no reference of its own: it uses its family's");
    }

    /// The family map is read from the report: equal family ids share a reference, others do not (a made-up device report).
    #[test]
    fn gamestamp_family_map_from_the_report() {
        let mut family = [7u32; MAX_QUEUES];
        family[2] = 9;
        family[5] = 9;
        let b = Book::new(Report { valid_bits: [64; MAX_QUEUES], family, period_ns: 1.0, calibrated: true, host_reset: true });
        assert_eq!(b.rep, [0, 0, 2, 0, 0, 2, 0, 0]);
    }

    /// With the host reset a batch books and resets nothing until it stamps: batches without stamps leave the ring and the counts alone;
    /// the first stamp of a batch asks for the reset of its block, the later ones do not; the next batch with a stamp takes the next block.
    #[test]
    fn gamestamp_lazy_a_batch_without_a_stamp_resets_nothing() {
        let mut b = Book::new(lazy_report(64));
        for _ in 0..(3 * BLOCKS) {
            assert_eq!(b.begin(0), None, "no reset recorded at a batch's start");
        }
        assert_eq!(b.totals.resets, 0);
        assert_eq!(b.totals.ring_full_batches, 0);
        // A batch with three stamps: one reset, of the first block, at its first stamp.
        assert_eq!(b.begin(0), None);
        let (_, q0, r0) = b.take(0).unwrap();
        assert_eq!((q0, r0), (first_query(0, 0), Some(first_query(0, 0))));
        let (_, q1, r1) = b.take(0).unwrap();
        let (_, q2, r2) = b.take(0).unwrap();
        assert_eq!((q1, r1, q2, r2), (first_query(0, 0) + 1, None, first_query(0, 0) + 2, None));
        assert_eq!(b.totals.resets, 1);
        // Batches of other slots in between with no stamps change nothing; the next stamping batch gets the next block.
        assert_eq!(b.begin(1), None);
        assert_eq!(b.begin(0), None);
        let (_, q, r) = b.take(0).unwrap();
        assert_eq!((q, r), (first_query(0, 1), Some(first_query(0, 1))));
        assert_eq!(b.totals.resets, 2);
        assert_eq!(b.totals.recorded, 4);
        // A stamp with no batch begun on its slot is refused by name (nothing booked).
        assert_eq!(b.take(4), Err(name::RING_FULL));
        // A batch past PER_BLOCK is refused as before.
        assert_eq!(b.begin(2), None);
        for _ in 0..PER_BLOCK {
            b.take(2).unwrap();
        }
        assert_eq!(b.take(2), Err(name::BATCH_FULL));
        assert_eq!(b.totals.resets, 3);
    }

    /// The lazy form refuses by the same names as the eager one: no bits, no calibrated timestamps, a ring with unread stamps (counted once
    /// per batch, never a wait), and a block frees once its stamps were taken.
    #[test]
    fn gamestamp_lazy_refusals_and_ring_full() {
        let mut r = lazy_report(64);
        r.valid_bits[1] = 0;
        let mut b = Book::new(r);
        assert_eq!(b.begin(1), None);
        assert_eq!(b.take(1), Err(name::NO_TIMESTAMP_BITS));
        let mut r = lazy_report(64);
        r.calibrated = false;
        let mut b2 = Book::new(r);
        assert_eq!(b2.begin(0), None);
        assert_eq!(b2.take(0), Err(name::ORDER_UNPROVEN));
        assert_eq!(b2.totals.resets, 0);

        let mut f = Fake::default();
        let mut held = Vec::new();
        for k in 0..BLOCKS {
            b.begin(0);
            let (at, q, reset) = b.take(0).unwrap();
            assert_eq!(reset, Some(first_query(0, k)));
            f.q.insert(q, 500 + u64::from(k));
            held.push(at);
        }
        b.begin(0);
        assert_eq!(b.take(0), Err(name::RING_FULL));
        assert_eq!(b.take(0), Err(name::RING_FULL), "the batch is counted once");
        assert_eq!(b.totals.ring_full_batches, 1);
        assert_eq!(b.totals.resets, u64::from(BLOCKS));
        // The oldest block's stamp is read: its block is free for the next batch that stamps, and it is reset then.
        assert_eq!(value(&mut b, &mut f, held[0]), Ok(game_ticks(500, 1.0)));
        b.begin(0);
        let (_, q, reset) = b.take(0).unwrap();
        assert_eq!((q, reset), (first_query(0, 0), Some(first_query(0, 0))));
        assert_eq!(b.totals.resets, u64::from(BLOCKS) + 1);
    }

    /// Must change nothing: a host-reset book and a command-reset book given the same stamps give the same values and the same reads, and
    /// the command-reset form still resets at every batch's start (its block used again when the batch had no stamps).
    #[test]
    fn gamestamp_lazy_and_eager_values_agree() {
        let w = 1u64 << 36;
        let mut clock = w - 300;
        let mut out: Vec<Vec<u64>> = Vec::new();
        let mut reads = Vec::new();
        for lazy in [false, true] {
            let mut r = report(36);
            r.host_reset = lazy;
            r.period_ns = 10.0;
            let mut b = Book::new(r);
            let mut f = Fake::default();
            clock = w - 300;
            let mut vals = Vec::new();
            for n in 0..20u64 {
                let slot = (n % 3) as usize;
                let first = b.begin(slot);
                assert_eq!(first.is_some(), !lazy, "the command reset is asked at the batch's start only in the eager form");
                if n % 4 == 3 {
                    continue; // a batch with no stamp
                }
                let mut ats = Vec::new();
                for _ in 0..2 {
                    let (at, q, reset) = b.take(slot).unwrap();
                    clock += 41;
                    f.q.insert(q, clock & (w - 1));
                    ats.push(at);
                    assert_eq!(reset.is_some(), lazy && ats.len() == 1);
                }
                for at in ats {
                    vals.push(value(&mut b, &mut f, at).unwrap());
                }
            }
            assert!(clock > w, "the counter wrapped");
            reads.push(f.reads);
            out.push(vals);
        }
        assert_eq!(out[0], out[1]);
        assert_eq!(reads[0], reads[1]);
        // The command-reset form: a batch with no stamp resets its block and the next batch uses the same one.
        let mut b = Book::new(report(64));
        assert_eq!(b.begin(0), Some(first_query(0, 0)));
        assert_eq!(b.begin(0), Some(first_query(0, 0)));
        assert_eq!(b.totals.resets, 2);
        b.take(0).unwrap();
        assert_eq!(b.begin(0), Some(first_query(0, 1)));
    }

    /// The real device: two stamps around a 64 MiB fill (a GPU command; a dispatch needs a pipeline this test has no use for) are read
    /// back through the engine's own `begin`, `record` and `value`, and the later one is not less. Skips with the reason on a machine
    /// with no device, no calibrated timestamps or no timestamp bits.
    #[test]
    fn gamestamp_device_two_stamps_around_work() {
        // One device test at a time (the validation error count is the process's), and the process clock the submit path reads is made here.
        let _device = crate::mem::test_state::DEVICE.lock();
        crate::hle::kernel::time::init();
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("gamestamp device test skipped: no Vulkan device ({e})");
            return;
        }
        let c = crate::gpu::vk::ctx();
        let r = report_of(c);
        if !r.calibrated || r.valid_bits[0] == 0 {
            eprintln!("gamestamp device test skipped: the device reports {r:?}");
            return;
        }
        let errors_before = crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed);
        let size = 64u64 << 20;
        let buf = unsafe { c.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST), None) }.expect("buffer");
        let req = unsafe { c.device.get_buffer_memory_requirements(buf) };
        let mem_props = unsafe { c.instance.get_physical_device_memory_properties(c.pdev) };
        let ty = (0..mem_props.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).expect("a device-local type");
        let mem = unsafe { c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None) }.expect("memory");
        unsafe { c.device.bind_buffer_memory(buf, mem, 0) }.expect("bind");
        let pool = unsafe { c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None) }.expect("pool");
        let cb = unsafe { c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) }.expect("cb")[0];
        let fence = unsafe { c.device.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
        unsafe { c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }.expect("begin");
        begin(0, cb);
        let a = record(0, cb, false).expect("stamp a");
        unsafe { c.device.cmd_fill_buffer(cb, buf, 0, size, 0x5A5A_5A5A) };
        let b = record(0, cb, false).expect("stamp b");
        let top = record(0, cb, true).expect("a top-of-pipe stamp");
        unsafe { c.device.end_command_buffer(cb) }.expect("end");
        c.submit_timeline_on(false, false, &[cb], &[], &[], fence).expect("submit");
        unsafe { c.device.wait_for_fences(&[fence], true, 10_000_000_000) }.expect("fence");
        let (va, vb, vt) = (super::value(a).expect("a"), super::value(b).expect("b"), super::value(top).expect("top"));
        unsafe {
            c.device.destroy_fence(fence, None);
            c.device.destroy_command_pool(pool, None);
            c.device.destroy_buffer(buf, None);
            c.device.free_memory(mem, None);
        }
        eprintln!("gamestamp device: a {va} b {vb} top {vt} (100 MHz ticks), period {} ns", r.period_ns);
        assert!(va != 0 && vb >= va, "{va} {vb}");
        assert!(vt != 0, "the top-of-pipe stamp is read too");
        assert_eq!(crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed), errors_before, "the validation layer reported an error (run with DS_VK_VALIDATION=1)");
    }

    /// The failing case of the first native tour (4 of 4 windows, `index out of bounds: the len is 1 but the index is 1`): stamp 0 is booked and
    /// read (its batch is done), stamp 1 is booked into the same block (no `begin` between: a same-queue wait had opened the later batch's buffer),
    /// and read when its own batch is done. The block is read again for it, so stamp 1 has its own value, never a panic.
    #[test]
    fn gamestamp_a_stamp_booked_after_the_block_was_read_is_read_again() {
        let mut b = Book::new(lazy_report(64));
        let mut f = Fake::default();
        b.begin(0);
        let (at0, q0, _) = b.take(0).unwrap();
        f.q.insert(q0, 1_000);
        assert_eq!(value(&mut b, &mut f, at0), Ok(100));
        assert_eq!(f.reads, 1);
        // (No begin: the old gap. The stamp joins the block.)
        let (at1, q1, reset) = b.take(0).unwrap();
        assert_eq!(reset, None);
        assert_eq!(q1, q0 + 1);
        f.q.insert(q1, 2_000);
        assert_eq!(value(&mut b, &mut f, at1), Ok(200));
        assert_eq!(f.reads, 2, "read again for the later stamp (vkGetQueryPoolResults may read a query again)");
        assert_eq!(b.totals.unavailable, 0);
        assert_eq!((b.totals.recorded, b.totals.written, b.totals.reads), (2, 2, 2));
    }

    /// The later stamp's own query is not written when its read comes: the named unavailable, never an index past the cached list.
    #[test]
    fn gamestamp_a_late_stamp_not_written_is_unavailable_not_a_panic() {
        let mut b = Book::new(lazy_report(64));
        let mut f = Fake::default();
        b.begin(0);
        let (at0, q0, _) = b.take(0).unwrap();
        f.q.insert(q0, 50);
        assert_eq!(value(&mut b, &mut f, at0), Ok(5));
        let (at1, _, _) = b.take(0).unwrap();
        assert_eq!(value(&mut b, &mut f, at1), Err(name::UNAVAILABLE));
        // (A booking whose index is past the block altogether: the same name.)
        assert_eq!(value(&mut b, &mut f, pack(0, 0, 200)), Err(name::UNAVAILABLE));
        assert_eq!(b.totals.unavailable, 2);
    }

    /// Two batches of one queue: each batch's `begin` closes the earlier block, so a later stamp opens a new block and the earlier block is not
    /// read again. Blocks read across two batches give each stamp its own value.
    #[test]
    fn gamestamp_each_batch_has_its_own_block_read_once() {
        for report in [lazy_report(64), report(64)] {
            let mut b = Book::new(report);
            let mut f = Fake::default();
            let mut blocks = Vec::new();
            for batch in 0..2u64 {
                b.begin(0);
                let mut ats = Vec::new();
                for k in 0..3u64 {
                    let (at, q, _) = b.take(0).unwrap();
                    f.q.insert(q, (batch * 10 + k + 1) * 100);
                    ats.push(at);
                }
                blocks.push(unpack(ats[0]).1);
                let got: Vec<_> = ats.iter().map(|at| value(&mut b, &mut f, *at)).collect();
                let want: Vec<_> = (0..3u64).map(|k| Ok((batch * 10 + k + 1) * 10)).collect();
                assert_eq!(got, want);
            }
            assert_ne!(blocks[0], blocks[1], "the second batch's stamps are in another block");
            assert_eq!(f.reads, 2, "one read per block");
            assert_eq!(b.totals.unavailable, 0);
        }
    }

    /// Must change nothing: a block booked fully before its first read is read once, as before.
    #[test]
    fn gamestamp_a_block_booked_fully_before_its_read_is_read_once() {
        let mut b = Book::new(lazy_report(64));
        let mut f = Fake::default();
        b.begin(0);
        let mut ats = Vec::new();
        for k in 0..5u64 {
            let (at, q, _) = b.take(0).unwrap();
            f.q.insert(q, (k + 1) * 100);
            ats.push(at);
        }
        for (k, at) in ats.iter().enumerate() {
            assert_eq!(value(&mut b, &mut f, *at), Ok((k as u64 + 1) * 10));
        }
        assert_eq!(f.reads, 1);
        assert_eq!(b.totals.unavailable, 0);
    }
}
