//! `dsport --native-replay ... --gpu-time`: the GPU time of each submission of a replayed frame, from timestamp queries.
//! A test tool: it is off by default, and then no query pool is made and nothing is recorded (`Stamps` is never built).
//!
//! The replay's recorder (`barrier.rs`) puts the frame's work in command buffers on the one graphics-family VkQueue it uses and
//! submits each with `submit_wait`. With the flag on, each such command buffer starts with `vkCmdResetQueryPool` of two queries
//! and `vkCmdWriteTimestamp2`, and ends with `vkCmdWriteTimestamp2`; after the fence of the submission the two values are
//! read. Cost: three commands per command buffer and one `vkGetQueryPoolResults` per submission, nothing per draw or dispatch.
//!
//! What the numbers mean (Vulkan specification):
//! * "timestampValidBits is the unsigned integer count of meaningful bits in the timestamps written via vkCmdWriteTimestamp2 or
//!   vkCmdWriteTimestamp. The valid range for the count is 36..64 bits, or a value of 0, indicating no support for timestamps.
//!   Bits outside the valid range are guaranteed to be zeros." A family that reports 0 is a named fallback (`Plan::Unavailable`):
//!   no query is made for it. With fewer than 64 valid bits the difference of two timestamps is taken modulo 2^bits (the mask).
//! * "timestampPeriod is the number of nanoseconds required for a timestamp query to be incremented by 1." A period of 0 (or one
//!   that is not a finite number) is also a named fallback.
//! * vkCmdWriteTimestamp2 "defines an execution dependency on commands that were submitted before it", scoped to the stage
//!   given; both stamps use ALL_COMMANDS, so the first is written when everything submitted before this command buffer (and
//!   the semaphore waits of its submission) is done, and the last when everything in it is done. The interval is this command
//!   buffer's own execution, without the time it waited for other queues or for the card to reach it. "Timestamps may only be
//!   meaningfully compared if they are written by commands submitted to the same queue": both stamps are in one command buffer.
//! * A query must be reset before it is written, outside a render pass instance: the reset is the first command of the buffer.
//!
//! The device facts enter only as what the device reports (`DeviceReport`, filled from the reported queue family properties and
//! limits); nothing is keyed to a vendor, a device id or a name. The decision is the pure `plan`, tested with made-up reports.

use crate::gpu::native_frame::hostlife::vk_lost;
use ash::vk;

/// What the device reports about timestamps (the only device input of this tool).
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceReport {
    /// `VkPhysicalDeviceLimits::timestampPeriod`, nanoseconds per tick.
    pub timestamp_period: f32,
    /// `VkQueueFamilyProperties::timestampValidBits` of each queue family, by family index.
    pub valid_bits: Vec<u32>,
}

/// Whether a queue family's timestamps can be used, from the report alone.
#[derive(Clone, Debug, PartialEq)]
pub enum Plan {
    Ready { bits: u32, period_ns: f64 },
    /// The words after `gpu_time unavailable: `.
    Unavailable(String),
}

pub fn plan(r: &DeviceReport, family: u32) -> Plan {
    match r.valid_bits.get(family as usize) {
        None => Plan::Unavailable(format!("the device report names no queue family {family}")),
        Some(0) => Plan::Unavailable(format!("the device offers no timestamps on queue family {family}")),
        Some(&b) if b > 64 => Plan::Unavailable(format!("the device reports {b} timestamp bits on queue family {family}, more than a 64-bit timestamp holds")),
        Some(&b) => {
            if r.timestamp_period.is_finite() && r.timestamp_period > 0.0 {
                Plan::Ready { bits: b, period_ns: r.timestamp_period as f64 }
            } else {
                Plan::Unavailable(format!("the device reports timestampPeriod {} on queue family {family}", r.timestamp_period))
            }
        }
    }
}

/// The bits of a timestamp that mean something.
fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

/// Microseconds between two timestamps of a queue family with `bits` valid bits (the difference modulo 2^bits).
pub fn micros(start: u64, end: u64, bits: u32, period_ns: f64) -> f64 {
    (end.wrapping_sub(start) & mask(bits)) as f64 * period_ns / 1000.0
}

/// One queue's submissions of the frame.
#[derive(Clone, Debug, PartialEq)]
pub struct QueueTimes {
    pub name: String,
    pub family: u32,
    pub plan: Plan,
    /// The microseconds of each submission read.
    pub subs: Vec<f64>,
    /// Submissions that had no query slot left (the pool is full).
    pub dropped: u32,
    /// Submissions whose stamps the device did not report as available after the fence.
    pub unavailable: u32,
}

impl QueueTimes {
    fn total(&self) -> f64 {
        self.subs.iter().sum()
    }

    fn max(&self) -> f64 {
        self.subs.iter().copied().fold(0.0, f64::max)
    }
}

/// The replay's lines for one frame: one per queue, then the sum over the queues that have timestamps (not printed when none
/// has). A queue without timestamps prints its named fallback instead.
pub fn frame_lines(frame: usize, queues: &[QueueTimes]) -> String {
    let mut s = String::new();
    let (mut subs, mut total, mut max) = (0usize, 0.0f64, 0.0f64);
    let mut any = false;
    for q in queues {
        match &q.plan {
            Plan::Unavailable(why) => s.push_str(&format!("gpu_time unavailable: {why}\n")),
            Plan::Ready { .. } => {
                any = true;
                s.push_str(&format!("gpu_time frame {frame} queue {} submissions {} total_us {:.1} max_submit_us {:.1}\n", q.name, q.subs.len(), q.total(), q.max()));
                if q.dropped > 0 || q.unavailable > 0 {
                    s.push_str(&format!("gpu_time frame {frame} queue {} note: {} submissions had no query slot, {} stamps were not available after the fence\n", q.name, q.dropped, q.unavailable));
                }
                subs += q.subs.len();
                total += q.total();
                max = max.max(q.max());
            }
        }
    }
    if any {
        s.push_str(&format!("gpu_time frame {frame} queue all submissions {subs} total_us {total:.1} max_submit_us {max:.1}\n"));
    }
    s
}

/// Two query slots per submission, handed out in order until the pool is full.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slots {
    cap: u32,
    next: u32,
}

impl Slots {
    pub fn new(queries: u32) -> Slots {
        Slots { cap: queries, next: 0 }
    }

    /// The first of the two queries of the next submission; None when the pool has no two left.
    pub fn alloc(&mut self) -> Option<u32> {
        if self.next + 2 > self.cap {
            return None;
        }
        let i = self.next;
        self.next += 2;
        Some(i)
    }

    pub fn clear(&mut self) {
        self.next = 0;
    }
}

/// Submissions of one frame the pool holds (two queries each); more are counted as dropped, never stamped.
const MAX_SUBMISSIONS: u32 = 1024;

/// The recorder's timestamp state: exists only with `--gpu-time`.
pub struct Stamps {
    /// Null when the plan is `Unavailable` (no query pool is made then).
    pool: vk::QueryPool,
    slots: Slots,
    queue: QueueTimes,
    /// The query pair of the command buffer being recorded.
    open: Option<u32>,
    /// The pair whose end stamp is recorded, waiting for the fence.
    closed: Option<u32>,
}

impl Stamps {
    /// The device's report, from what Vulkan says about the physical device.
    pub fn report() -> DeviceReport {
        let c = crate::gpu::vk::ctx();
        let fams = unsafe { c.instance.get_physical_device_queue_family_properties(c.pdev) };
        DeviceReport { timestamp_period: c.limits.timestamp_period, valid_bits: fams.iter().map(|f| f.timestamp_valid_bits).collect() }
    }

    /// Makes the pool for the queue of `family` (the graphics-family queue the recorder submits to). Unavailable: no pool.
    pub fn new(report: &DeviceReport, family: u32) -> Result<Stamps, String> {
        let plan = plan(report, family);
        let mut pool = vk::QueryPool::null();
        if matches!(plan, Plan::Ready { .. }) {
            let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MAX_SUBMISSIONS * 2);
            pool = unsafe { crate::gpu::vk::ctx().device.create_query_pool(&info, None).map_err(vk_lost("vkCreateQueryPool")) }.map_err(|e| format!("gpu-time query pool: {e}"))?;
        }
        Ok(Stamps { pool, slots: Slots::new(MAX_SUBMISSIONS * 2), queue: QueueTimes { name: "gfx".to_string(), family, plan, subs: Vec::new(), dropped: 0, unavailable: 0 }, open: None, closed: None })
    }

    /// The first commands of a command buffer just begun.
    pub fn on_begin(&mut self, cmd: vk::CommandBuffer) {
        if self.pool == vk::QueryPool::null() {
            return;
        }
        match self.slots.alloc() {
            Some(i) => {
                let d = &crate::gpu::vk::ctx().device;
                unsafe {
                    d.cmd_reset_query_pool(cmd, self.pool, i, 2);
                    d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, i);
                }
                self.open = Some(i);
            }
            None => self.queue.dropped += 1,
        }
    }

    /// The last command of a command buffer about to be ended.
    pub fn on_end(&mut self, cmd: vk::CommandBuffer) {
        if let Some(i) = self.open.take() {
            unsafe { crate::gpu::vk::ctx().device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, i + 1) };
            self.closed = Some(i);
        }
    }

    /// After the submission's fence: reads its two stamps (one call per submission).
    pub fn after_wait(&mut self) {
        let Some(i) = self.closed.take() else { return };
        let Plan::Ready { bits, period_ns } = self.queue.plan else { return };
        // Per query: the value and its availability word.
        let mut data = [[0u64; 2]; 2];
        let r = unsafe { crate::gpu::vk::ctx().device.get_query_pool_results(self.pool, i, &mut data, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY).map_err(vk_lost("vkGetQueryPoolResults")) };
        match r {
            Ok(()) | Err(vk::Result::NOT_READY) if data[0][1] != 0 && data[1][1] != 0 => self.queue.subs.push(micros(data[0][0], data[1][0], bits, period_ns)),
            _ => self.queue.unavailable += 1,
        }
    }

    /// The frame's lines, and the next frame starts empty.
    pub fn take(&mut self, frame: usize) -> String {
        let text = frame_lines(frame, std::slice::from_ref(&self.queue));
        self.discard();
        text
    }

    /// Forgets what the frame's later submissions (the replay's dumps) stamped.
    pub fn discard(&mut self) {
        self.queue.subs.clear();
        self.queue.dropped = 0;
        self.queue.unavailable = 0;
        self.slots.clear();
    }
}

impl Drop for Stamps {
    fn drop(&mut self) {
        if self.pool != vk::QueryPool::null() {
            unsafe { crate::gpu::vk::ctx().device.destroy_query_pool(self.pool, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(bits: &[u32], period: f32) -> DeviceReport {
        DeviceReport { timestamp_period: period, valid_bits: bits.to_vec() }
    }

    #[test]
    fn a_family_with_no_timestamp_bits_is_the_named_fallback() {
        // A made-up report: family 0 offers none, family 1 offers 64.
        let r = report(&[0, 64], 1.0);
        assert_eq!(plan(&r, 0), Plan::Unavailable("the device offers no timestamps on queue family 0".to_string()));
        assert_eq!(plan(&r, 1), Plan::Ready { bits: 64, period_ns: 1.0 });
        let q = QueueTimes { name: "gfx".into(), family: 0, plan: plan(&r, 0), subs: vec![], dropped: 0, unavailable: 0 };
        assert_eq!(frame_lines(3, &[q]), "gpu_time unavailable: the device offers no timestamps on queue family 0\n");
        // Other named fallbacks: no such family, a period of 0.
        assert!(matches!(plan(&r, 5), Plan::Unavailable(_)));
        assert!(matches!(plan(&report(&[64], 0.0), 0), Plan::Unavailable(_)));
        assert!(matches!(plan(&report(&[64], f32::NAN), 0), Plan::Unavailable(_)));
    }

    #[test]
    fn ticks_are_masked_to_the_valid_bits_and_scaled_by_the_period() {
        // 36 valid bits: the counter wrapped between the stamps; 1 tick = 2.5 ns.
        let top = (1u64 << 36) - 4;
        assert_eq!(micros(top, 6, 36, 2.5), 10.0 * 2.5 / 1000.0);
        // Bits above the valid range are ignored (guaranteed zero by the spec; the mask makes it so here).
        assert_eq!(micros(0xF000_0000_0000_0000, 0xF000_0000_0000_0000 + 4000, 36, 1.0), 4.0);
        assert_eq!(micros(10, 1010, 64, 1.0), 1.0);
    }

    #[test]
    fn lines_give_one_line_per_queue_and_the_sum() {
        let ready = |name: &str, subs: Vec<f64>| QueueTimes { name: name.into(), family: 0, plan: Plan::Ready { bits: 64, period_ns: 1.0 }, subs, dropped: 0, unavailable: 0 };
        let none = QueueTimes { name: "c0".into(), family: 2, plan: plan(&report(&[64, 64, 0], 1.0), 2), subs: vec![], dropped: 0, unavailable: 0 };
        let text = frame_lines(7, &[ready("gfx", vec![100.0, 300.5]), none, ready("c1", vec![50.0])]);
        let want = "gpu_time frame 7 queue gfx submissions 2 total_us 400.5 max_submit_us 300.5\n\
                    gpu_time unavailable: the device offers no timestamps on queue family 2\n\
                    gpu_time frame 7 queue c1 submissions 1 total_us 50.0 max_submit_us 50.0\n\
                    gpu_time frame 7 queue all submissions 3 total_us 450.5 max_submit_us 300.5\n";
        assert_eq!(text, want);
    }

    #[test]
    fn slots_run_out_and_clear() {
        let mut s = Slots::new(4);
        assert_eq!((s.alloc(), s.alloc(), s.alloc()), (Some(0), Some(2), None));
        s.clear();
        assert_eq!(s.alloc(), Some(0));
    }

    #[test]
    fn off_by_default_nothing_is_made_or_recorded() {
        // The flag is off unless the command line names it; the recorder holds no `Stamps` then, so no query pool exists.
        let args: Vec<String> = ["save-dir"].iter().map(|s| s.to_string()).collect();
        assert!(!crate::gpu::native_frame::replay_cli::parse_replay_args(&args).unwrap().gpu_time);
        let on: Vec<String> = ["save-dir", "--gpu-time"].iter().map(|s| s.to_string()).collect();
        assert!(crate::gpu::native_frame::replay_cli::parse_replay_args(&on).unwrap().gpu_time);
        // A made-up report with no timestamps on the family: `Stamps::new` makes no pool and a frame prints only the fallback.
        let mut st = Stamps::new(&report(&[0], 1.0), 0).unwrap();
        assert_eq!(st.pool, vk::QueryPool::null());
        assert_eq!(st.take(0), "gpu_time unavailable: the device offers no timestamps on queue family 0\n");
    }
}
