//! The game's GPU clock stamps, measured by the device (rows L1-cp3-0097 and L1-cp3-0211, coverage fix-0023).
//!
//! What the game asks. RELEASE_MEM data_sel 3 (PAL `send_gpu_clock_counter`, Mesa `sid.h` EOP_DATA_SEL_TIMESTAMP) writes the GPU clock
//! counter at the end of the work before the packet; COPY_DATA src_sel 9 (PAL `gpu_clock_count`, `sid.h` COPY_DATA_TIMESTAMP) writes the
//! same counter when the command processor reaches the packet. PAL's own `UniversalCmdBuffer::CmdWriteTimestamp` (gfx9UniversalCmdBuffer.cpp)
//! writes one timestamp query with either packet: RELEASE_MEM BOTTOM_OF_PIPE_TS with send_gpu_clock_counter for every non-CP stage, COPY_DATA
//! gpu_clock_count on the micro engine for the CP stages. So data_sel 3 is a timestamp after all earlier work (Vulkan ALL_COMMANDS) and
//! source 9 a timestamp at the top of the pipe (Vulkan TOP_OF_PIPE).
//!
//! The unit, from the game's own code. The eboot's only data_sel 3 source is its GPU profiler (eboot+0x99a080 and +0x99a0d0: event 0x28
//! BOTTOM_OF_PIPE_TS, data_sel 3, a marker's begin at +0 and end at +0x20). Its consumer (eboot+0x999730) stores the stamp frequency itself,
//! `mov QWORD PTR [rcx],0x5f5e100` (100,000,000, at +0x99977c), and turns end - begin into milliseconds as delta * 1000.0 / frequency
//! (+0x999b25, +0x999b2d). The game's unit is therefore 100 MHz: one game tick is 10 ns (`GAME_NS_PER_TICK`). The consumer only uses
//! differences and the order begin <= end inside its frame (a marker with begin - 1 >= end is dropped, +0x999830): the zero point is free,
//! the order is not.
//!
//! How it is measured (a PC engine's way): one vkCmdWriteTimestamp2 per stamp into a query of the batch's block, in the batch's own command
//! buffer at the stamp's place; the block (`PER_BLOCK` queries) is reset by one vkCmdResetQueryPool at the batch's first command (a fresh
//! command buffer, outside any rendering instance). The value is read once per block, after the batch is done (its timeline value has
//! passed: never a wait), and written to the game's word by the completion thread. Vulkan, vkCmdWriteTimestamp2: "Timestamps written by this
//! command must be in the VK_TIME_DOMAIN_DEVICE_KHR time domain. If an overflow occurs, the timestamp value must wrap back to zero."
//! VkPhysicalDeviceLimits: "timestampPeriod is the number of nanoseconds required for a timestamp query to be incremented by 1."
//! VkQueueFamilyProperties: "timestampValidBits is the unsigned integer count of meaningful bits in the timestamps written via
//! vkCmdWriteTimestamp2 or vkCmdWriteTimestamp. The valid range for the count is 36 to 64 bits, or a value of 0, indicating no support for
//! timestamps." The game compares stamps of different batches and queues, and the spec orders timestamps across submissions only "If
//! VK_KHR_calibrated_timestamps or VK_EXT_calibrated_timestamps is enabled": a device without it is a named stop.
//!
//! Device facts enter only as a [`Report`] (the queue families' valid bits, the period, whether calibrated timestamps are enabled); the
//! same code runs on every device. A stamp that cannot be measured is refused by name and its word is not written (`name`).
//!
//! Cost. Per stamp: one vkCmdWriteTimestamp2 (a few ns of GPU time) and one leaf lock. Per batch: one vkCmdResetQueryPool of `PER_BLOCK`
//! queries at its start; per batch with stamps one vkGetQueryPoolResults at completion (about 1 us on the completion thread). The pool holds
//! MAX_QUEUES * BLOCKS * PER_BLOCK timestamp queries. The conversion to the game's unit is exact integer math (`game_ticks`).

use super::submit::MAX_QUEUES;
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
    /// `VkPhysicalDeviceLimits::timestampPeriod`.
    pub period_ns: f32,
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
}

/// What the book counts (the row's numbers).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    pub recorded: u64,
    pub written: u64,
    pub reads: u64,
    pub unavailable: u64,
    pub ring_full_batches: u64,
}

/// The bookkeeping, apart from the device (the tests drive it with made-up reports and a fake read).
pub struct Book {
    report: Report,
    slots: Vec<Slot>,
    /// The newest unwrapped device count read (the reference of `unwrap`).
    prev: Option<u64>,
    pub totals: Totals,
}

impl Book {
    pub fn new(report: Report) -> Book {
        let slot = Slot { blocks: vec![Block::default(); BLOCKS as usize], next: 0, open: None };
        Book { report, slots: vec![slot; MAX_QUEUES], prev: None, totals: Totals::default() }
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

    /// A batch of queue `slot` begins: the first query of its block, to reset in its command buffer, or None (the queue is not measured,
    /// or its next block still holds unread stamps: the batch's stamps are refused by name). The open block is used again when it has
    /// no stamps.
    pub fn begin(&mut self, slot: usize) -> Option<u32> {
        if slot >= MAX_QUEUES || self.measurable(slot).is_err() {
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
        Some(first_query(slot, b))
    }

    /// A stamp of queue `slot`'s open batch: (its booking, the query to write), or the refusal.
    pub fn take(&mut self, slot: usize) -> Result<(u64, u32), &'static str> {
        if slot >= MAX_QUEUES {
            return Err(name::NOT_MEASURED);
        }
        self.measurable(slot)?;
        let s = &mut self.slots[slot];
        let Some(b) = s.open else { return Err(name::RING_FULL) };
        let blk = &mut s.blocks[b as usize];
        if blk.used >= PER_BLOCK {
            return Err(name::BATCH_FULL);
        }
        let i = blk.used;
        blk.used += 1;
        self.totals.recorded += 1;
        Ok((pack(slot, b, i), first_query(slot, b) + i))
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
        if blk.vals.is_none() {
            let mut buf = vec![[0u64; 2]; blk.used as usize];
            let ok = read(first_query(slot, b), &mut buf);
            self.totals.reads += 1;
            blk.vals = Some(buf.iter().map(|q| (ok && q[1] != 0).then_some(q[0])).collect());
        }
        blk.taken += 1;
        let Some(raw) = blk.vals.as_ref().and_then(|v| v[i as usize]) else {
            self.totals.unavailable += 1;
            return Err(name::UNAVAILABLE);
        };
        let u = unwrap(self.prev, raw, self.report.valid_bits[slot]);
        self.prev = Some(self.prev.map_or(u, |p| p.max(u)));
        self.totals.written += 1;
        Ok(game_ticks(u, self.report.period_ns))
    }
}

// ---------------------------------------------------------------------------------------------
// The reader: COPY_DATA source 9
// ---------------------------------------------------------------------------------------------

impl super::reader::Reader {
    /// COPY_DATA source 9 (`gpu_clock_count`) to `dst_sel` at `dst_a`, 64 bits when `wide` (count_sel) else the low 32: a top-of-pipe
    /// device timestamp at this place of the stream, written to memory when its batch is done. The batch is not closed (it is not an
    /// end-of-pipe packet): the effect rides the open batch, which holds the timestamp's command buffer. To a register the value would be
    /// needed while the reader walks: refused by name. Other destinations keep the COPY_DATA refusals.
    pub(super) fn copy_data_stamp(&mut self, dst_sel: u32, dst_a: u64, wide: bool) {
        let bytes = if wide { 8 } else { 4 };
        match dst_sel {
            0 => self.skips.note(name::TO_REGISTER),
            1 | 2 | 5 => {
                if !self.host.mapped(dst_a, bytes) {
                    self.skips.note(super::name::COPY_DATA_DST_OUTSIDE_MEMORY);
                    return;
                }
                let Some((s, slot)) = self.spine.clone() else {
                    self.skips.note(name::NOT_MEASURED);
                    return;
                };
                let at = match self.live.as_ref().map_or(Err(name::NOT_MEASURED), |l| l.stamp(true)) {
                    Ok(at) => at,
                    Err(n) => {
                        self.skips.note(n);
                        return;
                    }
                };
                match s.after_recorded(slot, super::submit::Effect::Stamp { addr: dst_a, at, wide }) {
                    Ok(true) => {}
                    // (The open batch holds the timestamp's command buffer, so the effect is attached; an idle queue would have none.)
                    Ok(false) => self.skips.note(name::NOT_MEASURED),
                    Err(super::submit::Stop(n)) => self.stop(n, self.cur_packet),
                }
            }
            other => self.skips.note_detail(super::name::COPY_DATA_DST_UNSUPPORTED, other),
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
    for (slot, b) in valid_bits.iter_mut().enumerate() {
        let family = if slot == 0 { c.queue_family } else { c.compute.as_ref().map_or(c.queue_family, |k| k.family) };
        *b = bits_of(family);
    }
    Report { valid_bits, period_ns: c.limits.timestamp_period, calibrated: c.calibrated.is_some() }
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
    match unsafe { c.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(total), None) } {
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

/// A batch of queue `slot` begins in `cb` (its first command, outside any rendering instance): its block of stamp queries is reset there.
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
    let (at, q) = d.book.lock().take(slot)?;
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
        let got = unsafe { dev.get_query_pool_results(d.pool, first, buf, flags) };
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
        " game_stamps_recorded={} game_stamps_written={} game_stamp_reads={} {}={} game_stamp_batches_ring_full={} game_stamps_not_measured={late}",
        t.recorded,
        t.written,
        t.reads,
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
        Report { valid_bits: [bits; MAX_QUEUES], period_ns: 1.0, calibrated: true }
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
        let mut b = Book::new(Report { valid_bits: [36; MAX_QUEUES], period_ns: 10.0, calibrated: true });
        let mut f = Fake::default();
        let mut clock = w - 4000;
        let mut booked: Vec<(u64, u64)> = Vec::new();
        for n in 0..40u64 {
            let slot = (n % 3) as usize;
            b.begin(slot).expect("a free block");
            for _ in 0..3 {
                let (at, q) = b.take(slot).unwrap();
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
            let (at, q) = b.take(0).unwrap();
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

    /// The real device: two stamps around a 64 MiB fill (a GPU command; a dispatch needs a pipeline this test has no use for) are read
    /// back through the engine's own `begin`, `record` and `value`, and the later one is not less. Skips with the reason on a machine
    /// with no device, no calibrated timestamps or no timestamp bits.
    #[test]
    fn gamestamp_device_two_stamps_around_work() {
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
}
