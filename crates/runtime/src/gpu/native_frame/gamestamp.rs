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
//! A retired block returns to the free list after its command buffer reaches its timeline value and all its
//! effects run. A batch with no stamps books nothing. Large batches book multiple blocks. Vulkan exposes no
//! fixed timestamp query count limit. When allocation reports host or device memory pressure, try smaller
//! blocks down to a single query. Read each used block once at publication without waiting.
//! Reset queries on the host when hostQueryReset is enabled. The command-buffer fallback ends rendering
//! before a block's reset. Both paths write timestamps at the original packet's place.
//! The Vulkan device report supplies the period and each queue family's valid bits. Unwrap each family
//! independently. Cross-submission timestamp order requires calibrated timestamps under the Vulkan spec.

use super::submit::{CmdId, MAX_QUEUES};
use crate::gpu::native_frame::hostlife::vk_lost;
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Nanoseconds per game tick: the game divides stamp differences by 100,000,000 (eboot+0x99977c, +0x999b2d).
pub const GAME_NS_PER_TICK: u64 = 10;
/// Preferred allocation size. One batch can hold multiple blocks.
const PER_BLOCK: u32 = 256;

/// Refusal names. A refused stamp's word is not written.
pub mod name {
    /// The queue family of the stamp's queue reports `timestampValidBits` 0.
    pub const NO_TIMESTAMP_BITS: &str = "gpu_stamp_no_timestamp_bits";
    /// The device has no calibrated timestamps enabled: the spec does not order timestamps of different submissions.
    pub const ORDER_UNPROVEN: &str = "gpu_stamp_order_unproven";
    /// No device stream to write the timestamp in (a replay or a reader with no live engine, or no query pool).
    pub const NOT_MEASURED: &str = "gpu_stamp_not_measured";
    /// The device could not allocate storage even after trying the smallest query block.
    pub const POOL_LIMIT: &str = "gpu_stamp_query_pool_limit";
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
    /// Whether the Vulkan 1.2 host reset is enabled. Otherwise record the reset outside rendering.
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
    let ns_scaled = if exp >= 0 { num.checked_shl(exp as u32).filter(|v| v >> exp == num).unwrap_or(u128::MAX) } else { num.checked_shr((-exp) as u32).unwrap_or(0) };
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

// A token identifies one allocation of a block, even after its pool is reused.
const INDEX_BITS: u32 = 8;
const INDEX_MASK: u64 = (1 << INDEX_BITS) - 1;

// The submit fixtures need tokens that never name device storage.
#[cfg(test)]
pub const BLOCKS: u32 = 32;

#[cfg(test)]
pub fn pack(slot: usize, block: u32, index: u32) -> u64 {
    u64::MAX - (((slot as u64) << 40) | (u64::from(block) << 8) | u64::from(index))
}

#[derive(Clone, Copy)]
struct Region {
    pool: vk::QueryPool,
    capacity: u32,
}

struct Block {
    slot: usize,
    region: Region,
    used: u32,
    taken: [u64; PER_BLOCK as usize / 64],
    values: Option<Vec<[u64; 2]>>,
}

#[derive(Debug)]
struct Booking {
    token: u64,
    pool: vk::QueryPool,
    query: u32,
    reset: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Totals {
    pub recorded: u64,
    pub written: u64,
    pub reads: u64,
    pub unavailable: u64,
    pub resets: u64,
    pub allocation_failures: u64,
    pub smaller_blocks: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StampError {
    Named(&'static str),
    Pool(vk::Result),
}

pub struct Book {
    report: Report,
    batches: [HashMap<CmdId, Vec<u64>>; MAX_QUEUES],
    blocks: HashMap<u64, Block>,
    free: Vec<Region>,
    next_block: u64,
    rep: [usize; MAX_QUEUES],
    prev: [Option<u64>; MAX_QUEUES],
    pub totals: Totals,
}

impl Book {
    pub fn new(report: Report) -> Self {
        Self {
            report,
            batches: Default::default(),
            blocks: HashMap::new(),
            free: Vec::new(),
            next_block: 0,
            rep: std::array::from_fn(|i| (0..i).find(|&j| report.family[j] == report.family[i]).unwrap_or(i)),
            prev: [None; MAX_QUEUES],
            totals: Totals::default(),
        }
    }

    fn allocate(
        &mut self, create: &mut impl FnMut(u32) -> Result<vk::QueryPool, vk::Result>,
    ) -> Result<Region, vk::Result> {
        if let Some(region) = self.free.pop() {
            return Ok(region);
        }
        let mut capacity = PER_BLOCK;
        loop {
            match create(capacity) {
                Ok(pool) => {
                    self.totals.smaller_blocks += u64::from(capacity < PER_BLOCK);
                    return Ok(Region { pool, capacity });
                }
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY) if capacity > 1 => {
                    capacity /= 2;
                }
                Err(err) => {
                    self.totals.allocation_failures += 1;
                    return Err(err);
                }
            }
        }
    }

    fn take(
        &mut self, slot: usize, cmd: CmdId,
        create: &mut impl FnMut(u32) -> Result<vk::QueryPool, vk::Result>,
    ) -> Result<Booking, StampError> {
        if slot >= MAX_QUEUES || cmd == 0 {
            return Err(StampError::Named(name::NOT_MEASURED));
        }
        if self.report.valid_bits[slot] == 0 {
            return Err(StampError::Named(name::NO_TIMESTAMP_BITS));
        }
        if !self.report.calibrated {
            return Err(StampError::Named(name::ORDER_UNPROVEN));
        }
        let last = self.batches[slot].get(&cmd).and_then(|ids| ids.last().copied());
        let id = if let Some(id) = last.filter(|id| self.blocks[id].used < self.blocks[id].region.capacity) {
            id
        } else {
            let id = self.next_block;
            assert!(id <= u64::MAX >> INDEX_BITS, "game timestamp booking id exhausted");
            let region = self.allocate(create).map_err(StampError::Pool)?;
            self.next_block += 1;
            self.blocks.insert(id, Block { slot, region, used: 0, taken: Default::default(), values: None });
            self.batches[slot].entry(cmd).or_default().push(id);
            self.totals.resets += 1;
            id
        };
        let block = self.blocks.get_mut(&id).expect("booked timestamp block");
        let query = block.used;
        block.used += 1;
        self.totals.recorded += 1;
        Ok(Booking {
            token: (id << INDEX_BITS) | u64::from(query),
            pool: block.region.pool,
            query,
            reset: (query == 0).then_some(block.region.capacity),
        })
    }

    fn retire(&mut self, slot: usize, cmd: CmdId) {
        if let Some(ids) = self.batches[slot].remove(&cmd) {
            for id in ids {
                let block = self.blocks.remove(&id).expect("booked timestamp block");
                self.free.push(block.region);
            }
        }
    }

    fn value(
        &mut self, token: u64, read: &mut impl FnMut(vk::QueryPool, &mut [[u64; 2]]) -> bool,
    ) -> Result<u64, &'static str> {
        let index = (token & INDEX_MASK) as usize;
        let result = self.blocks.get_mut(&(token >> INDEX_BITS)).and_then(|block| {
            let used = block.used as usize;
            let bit = 1u64 << (index % 64);
            if index >= used || block.taken[index / 64] & bit != 0 {
                return None;
            }
            if block.values.as_ref().is_none_or(|values| values.len() < used) {
                let mut values = vec![[0; 2]; used];
                self.totals.reads += 1;
                if !read(block.region.pool, &mut values) {
                    values.fill([0, 0]);
                }
                block.values = Some(values);
            }
            let values = block.values.as_ref()?;
            block.taken[index / 64] |= bit;
            let [value, available] = values[index];
            (available != 0).then_some((block.slot, value))
        });
        let Some((slot, raw)) = result else {
            self.totals.unavailable += 1;
            return Err(name::UNAVAILABLE);
        };
        let family = self.rep[slot];
        let ticks = unwrap(self.prev[family], raw, self.report.valid_bits[slot]);
        self.prev[family] = Some(self.prev[family].map_or(ticks, |p| p.max(ticks)));
        self.totals.written += 1;
        Ok(game_ticks(ticks, self.report.period_ns))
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

static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
static POOL_ERROR_REPORTED: AtomicBool = AtomicBool::new(false);
static NOT_MEASURED_AT_COMPLETION: AtomicU64 = AtomicU64::new(0);

fn report_of(c: &crate::gpu::vk::Ctx) -> Report {
    let props = unsafe { c.instance.get_physical_device_queue_family_properties(c.pdev) };
    let family = std::array::from_fn(|slot| {
        if slot == 0 { c.queue_family } else { c.compute.as_ref().map_or(c.queue_family, |k| k.family) }
    });
    let valid_bits = family.map(|f| props.get(f as usize).map_or(0, |p| p.timestamp_valid_bits));
    Report { valid_bits, family, period_ns: c.limits.timestamp_period, calibrated: c.calibrated.is_some(), host_reset: c.host_query_reset }
}

/// Record at the packet's place. The callback ends any rendering active in `cb`
/// when a block needs a command-buffer reset.
pub fn record(slot: usize, cb: vk::CommandBuffer, top: bool, outside_rendering: impl FnOnce()) -> Result<u64, &'static str> {
    let c = crate::gpu::vk::try_ctx().ok_or(name::NOT_MEASURED)?;
    let book = BOOK.get_or_init(|| Mutex::new(Book::new(report_of(c))));
    let (booking, host_reset) = {
        let mut book = book.lock();
        let booking = book.take(slot, cb.as_raw(), &mut |count| unsafe {
            c.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(count), None,
            ).map_err(vk_lost("vkCreateQueryPool"))
        });
        (booking, book.report.host_reset)
    };
    let booking = match booking {
        Ok(booking) => booking,
        Err(StampError::Named(reason)) => return Err(reason),
        Err(StampError::Pool(err)) => {
            if !POOL_ERROR_REPORTED.swap(true, Ordering::Relaxed) {
                crate::warn!("NFRAME {}: vkCreateQueryPool failed: {err:?}", name::POOL_LIMIT);
            }
            return Err(name::POOL_LIMIT);
        }
    };
    write_booking(&booking, host_reset, top,
        |count| unsafe { c.device.reset_query_pool(booking.pool, 0, count) },
        outside_rendering,
        |count| unsafe { c.device.cmd_reset_query_pool(cb, booking.pool, 0, count) },
        |stage| unsafe { c.device.cmd_write_timestamp2(cb, stage, booking.pool, booking.query) },
    );
    Ok(booking.token)
}

fn write_booking(
    booking: &Booking, host_reset: bool, top: bool,
    reset_host: impl FnOnce(u32), outside_rendering: impl FnOnce(), reset_cmd: impl FnOnce(u32),
    write: impl FnOnce(vk::PipelineStageFlags2),
) {
    if let Some(count) = booking.reset {
        if host_reset {
            reset_host(count);
        } else {
            outside_rendering();
            reset_cmd(count);
        }
    }
    write(if top { vk::PipelineStageFlags2::TOP_OF_PIPE } else { vk::PipelineStageFlags2::ALL_COMMANDS });
}

/// Read completed timestamps without waiting. The first effect reads the entire block.
pub fn value(token: u64) -> Result<u64, &'static str> {
    let Some(book) = BOOK.get() else {
        NOT_MEASURED_AT_COMPLETION.fetch_add(1, Ordering::Relaxed);
        return Err(name::NOT_MEASURED);
    };
    let dev = &crate::gpu::vk::ctx().device;
    let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
    book.lock().value(token, &mut |pool, buf| {
        let result = unsafe {
            dev.get_query_pool_results(pool, 0, buf, flags).map_err(vk_lost("vkGetQueryPoolResults"))
        };
        matches!(result, Ok(()) | Err(vk::Result::NOT_READY))
    })
}

/// Call after the timeline has reached this command buffer and its effects have run.
/// This also reclaims queries whose recording never acquired a publication effect.
pub fn retire(slot: usize, cmd: CmdId) {
    if let Some(book) = BOOK.get() {
        book.lock().retire(slot, cmd);
    }
}

pub fn row() -> String {
    let late = NOT_MEASURED_AT_COMPLETION.load(Ordering::Relaxed);
    let Some(book) = BOOK.get() else {
        return format!(" game_stamps=not_started game_stamps_not_measured={late}");
    };
    let book = book.lock();
    let t = book.totals;
    format!(
        " game_stamps_recorded={} game_stamps_written={} game_stamp_reads={} game_stamp_resets={} {}={} game_stamp_blocks_live={} game_stamp_blocks_free={} game_stamp_smaller_blocks={} {}={} game_stamps_not_measured={late}",
        t.recorded, t.written, t.reads, t.resets, name::UNAVAILABLE, t.unavailable, book.blocks.len(), book.free.len(),
        t.smaller_blocks, name::POOL_LIMIT, t.allocation_failures
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn report(bits: u32) -> Report {
        Report { valid_bits: [bits; MAX_QUEUES], family: [0; MAX_QUEUES], period_ns: 1.0, calibrated: true, host_reset: true }
    }

    #[derive(Default)]
    struct Fake {
        next: u64,
        reads: u32,
        raw: HashMap<(vk::QueryPool, u32), u64>,
    }

    impl Fake {
        fn create(&mut self, _: u32) -> Result<vk::QueryPool, vk::Result> {
            self.next += 1;
            Ok(vk::QueryPool::from_raw(self.next))
        }

        fn take(&mut self, book: &mut Book, slot: usize, cmd: CmdId, raw: u64) -> Booking {
            let stamp = book.take(slot, cmd, &mut |count| self.create(count)).unwrap();
            self.raw.insert((stamp.pool, stamp.query), raw);
            stamp
        }

        fn value(&mut self, book: &mut Book, token: u64) -> Result<u64, &'static str> {
            book.value(token, &mut |pool, out| {
                self.reads += 1;
                for (index, value) in out.iter_mut().enumerate() {
                    if let Some(&raw) = self.raw.get(&(pool, index as u32)) {
                        *value = [raw, 1];
                    }
                }
                true
            })
        }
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
        assert_eq!(game_ticks(u64::MAX, f32::from_bits(1)), 0);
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

    #[test]
    fn n23st_stamp_grows_past_ring_and_reuses_only_retired_blocks() {
        let mut book = Book::new(report(64));
        let mut device = Fake::default();
        let first = device.take(&mut book, 0, 1, 700);
        assert_eq!(device.value(&mut book, first.token), Ok(70));
        for cmd in 2..=80 {
            let stamp = device.take(&mut book, 0, cmd, cmd * 10);
            assert_ne!(stamp.pool, first.pool);
        }
        assert_eq!(device.next, 80);
        // A read alone did not release the pool. Retirement does, even across slots.
        book.retire(0, 1);
        let reused = device.take(&mut book, 7, 1, 900);
        assert_eq!(reused.pool, first.pool);
        assert_eq!(reused.reset, Some(PER_BLOCK));
        assert_eq!(device.next, 80);
        assert_eq!(device.value(&mut book, first.token), Err(name::UNAVAILABLE));
        assert_eq!(device.value(&mut book, reused.token), Ok(90));
        assert_eq!(device.value(&mut book, reused.token), Err(name::UNAVAILABLE));
    }

    #[test]
    fn n23st_stamp_grows_within_batch_and_reads_one_time_per_block() {
        let mut book = Book::new(report(64));
        let mut device = Fake::default();
        let mut stamps = Vec::new();
        for query in 0..(2 * PER_BLOCK + 1) {
            let stamp = device.take(&mut book, 0, 1, u64::from(query) * 10);
            assert_eq!(stamp.query, query % PER_BLOCK);
            assert_eq!(stamp.reset, (query % PER_BLOCK == 0).then_some(PER_BLOCK));
            stamps.push(stamp);
        }
        assert_eq!(book.totals.resets, 3);
        for (index, stamp) in stamps.iter().enumerate() {
            assert_eq!(device.value(&mut book, stamp.token), Ok(index as u64));
        }
        assert_eq!(device.reads, 3);
        book.retire(0, 1);
        assert_eq!(book.free.len(), 3);
        assert!(book.blocks.is_empty());
    }

    #[test]
    fn n23st_stamp_device_allocation_limit_and_recovery() {
        for err in [vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, vk::Result::ERROR_OUT_OF_HOST_MEMORY] {
            let mut book = Book::new(report(64));
            let mut sizes = Vec::new();
            let only = book.take(0, 1, &mut |count| {
                sizes.push(count);
                if count == 1 { Ok(vk::QueryPool::from_raw(1)) } else { Err(err) }
            }).unwrap();
            assert_eq!(sizes, [256, 128, 64, 32, 16, 8, 4, 2, 1]);
            assert_eq!(only.reset, Some(1));
            assert_eq!(book.totals.smaller_blocks, 1);
            sizes.clear();
            assert_eq!(book.take(0, 2, &mut |count| { sizes.push(count); Err(err) }).unwrap_err(), StampError::Pool(err));
            assert_eq!(sizes.last(), Some(&1));
            assert_eq!(book.totals.allocation_failures, 1);
            assert_eq!(book.totals.recorded, 1);
            book.retire(0, 1);
            let stamp = book.take(0, 2, &mut |_| panic!("retired pool should be reused")).unwrap();
            assert_eq!(stamp.pool, only.pool);
        }
        let mut book = Book::new(report(64));
        let mut sizes = Vec::new();
        let err = vk::Result::ERROR_UNKNOWN;
        assert_eq!(book.take(0, 1, &mut |count| { sizes.push(count); Err(err) }).unwrap_err(), StampError::Pool(err));
        assert_eq!(sizes, [PER_BLOCK]);
    }

    #[test]
    fn n23st_stamp_capabilities_and_empty_batches_book_no_queries() {
        let mut caps = report(64);
        caps.valid_bits[2] = 0;
        let mut book = Book::new(caps);
        book.retire(0, 17);
        let mut unused = |_| panic!("no storage for a command that cannot stamp");
        for (slot, cmd, reason) in [(2, 1, name::NO_TIMESTAMP_BITS), (0, 0, name::NOT_MEASURED), (MAX_QUEUES, 1, name::NOT_MEASURED)] {
            assert_eq!(book.take(slot, cmd, &mut unused).unwrap_err(), StampError::Named(reason));
        }
        book.report.calibrated = false;
        assert_eq!(book.take(0, 1, &mut unused).unwrap_err(), StampError::Named(name::ORDER_UNPROVEN));
        assert_eq!(book.totals.recorded, 0);
        assert_eq!(book.totals.resets, 0);
    }

    #[test]
    fn n23st_stamp_resets_keep_top_and_end_stages() {
        for host in [false, true] {
            for top in [false, true] {
                for reset in [None, Some(PER_BLOCK)] {
                    let stamp = Booking { token: 0, pool: vk::QueryPool::null(), query: 0, reset };
                    let calls = RefCell::new(Vec::new());
                    write_booking(&stamp, host, top,
                        |_| calls.borrow_mut().push("host reset"),
                        || calls.borrow_mut().push("end rendering"),
                        |_| calls.borrow_mut().push("cmd reset"),
                        |stage| {
                            assert_eq!(stage, if top { vk::PipelineStageFlags2::TOP_OF_PIPE } else { vk::PipelineStageFlags2::ALL_COMMANDS });
                            calls.borrow_mut().push("stamp");
                        },
                    );
                    let expected: &[&str] = match (reset, host) {
                        (None, _) => &["stamp"],
                        (Some(_), true) => &["host reset", "stamp"],
                        (Some(_), false) => &["end rendering", "cmd reset", "stamp"],
                    };
                    assert_eq!(calls.into_inner().as_slice(), expected);
                }
            }
        }
    }

    #[test]
    fn n23st_stamp_keeps_queue_family_conversion_and_unavailable_results() {
        let wrap = 1u64 << 36;
        let mut caps = report(36);
        caps.period_ns = 10.0;
        caps.valid_bits[1] = 64;
        caps.family[1] = 1;
        let mut book = Book::new(caps);
        let mut device = Fake::default();
        for (i, (slot, raw, expected)) in [
            (1, 3 << 40, 3 << 40), (0, wrap - 5, wrap - 5), (3, 3, wrap + 3), (0, wrap - 1, wrap - 1),
        ].into_iter().enumerate() {
            let cmd = i as u64 + 1;
            let stamp = device.take(&mut book, slot, cmd, raw);
            assert_eq!(device.value(&mut book, stamp.token), Ok(expected));
            book.retire(slot, cmd);
        }
        let stamp = device.take(&mut book, 0, 6, 0);
        device.raw.remove(&(stamp.pool, stamp.query));
        assert_eq!(device.value(&mut book, stamp.token), Err(name::UNAVAILABLE));
        assert!(book.free.is_empty(), "an unavailable result does not release storage");
        book.retire(0, 6);
        assert_eq!(book.free.len(), 1);
    }

    #[test]
    fn n23st_stamp_a_later_booking_in_the_same_block_refreshes_the_cache() {
        let mut book = Book::new(report(64));
        let mut device = Fake::default();
        let first = device.take(&mut book, 0, 1, 100);
        assert_eq!(device.value(&mut book, first.token), Ok(10));
        let next = device.take(&mut book, 0, 1, 200);
        assert_eq!(next.pool, first.pool);
        assert_eq!(next.reset, None);
        assert_eq!(device.value(&mut book, next.token), Ok(20));
        assert_eq!(device.reads, 2);
    }

    /// The real device: two stamps around a 64 MiB fill (a GPU command; a dispatch needs a pipeline this test has no use for) are read
    /// back through the engine's own `record` and `value`, and the later one is not less. Skips with the reason on a machine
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
        let a = record(0, cb, false, || {}).expect("stamp a");
        unsafe { c.device.cmd_fill_buffer(cb, buf, 0, size, 0x5A5A_5A5A) };
        let b = record(0, cb, false, || {}).expect("stamp b");
        let top = record(0, cb, true, || {}).expect("a top-of-pipe stamp");
        unsafe { c.device.end_command_buffer(cb) }.expect("end");
        c.submit_timeline_on(false, false, &[cb], &[], &[], fence).expect("submit");
        unsafe { c.device.wait_for_fences(&[fence], true, 10_000_000_000) }.expect("fence");
        let (va, vb, vt) = (super::value(a).expect("a"), super::value(b).expect("b"), super::value(top).expect("top"));
        retire(0, cb.as_raw());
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
