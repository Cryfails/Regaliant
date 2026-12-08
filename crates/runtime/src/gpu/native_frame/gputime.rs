//! GPU time of the live engine's batches (RPERF-G315: the GPU time per flip of a live boot row), measured with two timestamp queries per
//! batch. The measuring is ON only when `DS_LIVE_COSTS=1` (`lockstat::timing`): off, a batch costs one cached bool read and nothing is
//! recorded, and nothing is made (no query pool).
//!
//! What it measures. A batch's first command writes a timestamp and its last command (after the images went home) writes another; the
//! difference is the span the queue took from the start of that batch's work to the end of it (the work of all earlier commands of the
//! queue has finished when each stamp is written: vkCmdWriteTimestamp2 with the ALL_COMMANDS stage). A batch that waited on another queue
//! before it started does not count the wait (its first stamp is written after the wait). Spans of two queues overlap on the GPU, so the
//! row says the time per queue and never adds queues up as if they were one.
//!
//! Cost. Per batch: two vkCmdWriteTimestamp2 (a few ns of GPU time each) and, at the gfx flip, one non-blocking vkGetQueryPoolResults and
//! one host vkResetQueryPool per finished batch (about 1 us of CPU each; about 15 batches a flip in a title boot). Never a CPU wait: a batch
//! the device has not finished is read at a later flip. The pool holds `PER_QUEUE` batches per queue; a batch begun while that many are not yet
//! read is not timed and is counted (`lost`).

use super::submit::MAX_QUEUES;
use ash::vk;
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Batches per queue that may be waiting to be read (two queries each).
const PER_QUEUE: u64 = 64;

/// One queue's ring of timed batches: `next` batches begun (timed), `read` batches read, and the index of the open batch's first query.
#[derive(Default)]
struct Ring {
    next: u64,
    read: u64,
    open: Option<u32>,
}

/// The query pool and what has been read from it.
pub struct GpuTime {
    pool: vk::QueryPool,
    /// Nanoseconds per timestamp tick (VkPhysicalDeviceLimits::timestampPeriod).
    period: f64,
    /// The valid bits of a timestamp (the smallest of the queue families in use): the difference is taken modulo 2^bits.
    mask: u64,
    rings: [Mutex<Ring>; MAX_QUEUES],
    /// Per queue: the summed span and the number of batches read, and the batches that were not timed for want of room.
    ns: [AtomicU64; MAX_QUEUES],
    batches: [AtomicU64; MAX_QUEUES],
    lost: AtomicU64,
}

static GPU: OnceLock<Option<GpuTime>> = OnceLock::new();

/// Why there is no measuring (for the row): "off" (not asked for), "unsupported" (no host query reset, or a queue family without timestamps).
static WHY_NOT: Mutex<&'static str> = Mutex::new("off");

fn make() -> Option<GpuTime> {
    let c = crate::gpu::vk::ctx();
    if !c.host_query_reset {
        *WHY_NOT.lock() = "unsupported_no_host_query_reset";
        return None;
    }
    let props = unsafe { c.instance.get_physical_device_queue_family_properties(c.pdev) };
    let mut families = vec![c.queue_family];
    families.extend(c.compute.as_ref().map(|k| k.family));
    let bits = families.iter().map(|&f| props.get(f as usize).map_or(0, |p| p.timestamp_valid_bits)).min().unwrap_or(0);
    if bits == 0 {
        *WHY_NOT.lock() = "unsupported_no_timestamp_bits";
        return None;
    }
    let total = (MAX_QUEUES as u32) * PER_QUEUE as u32 * 2;
    let pool = unsafe { c.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(total), None) }.ok()?;
    // (A query must be reset before it is written: all of them now, by the host; later ones as each is read.)
    unsafe { c.device.reset_query_pool(pool, 0, total) };
    Some(GpuTime {
        pool,
        period: f64::from(c.limits.timestamp_period),
        mask: if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 },
        rings: std::array::from_fn(|_| Mutex::new(Ring::default())),
        ns: std::array::from_fn(|_| AtomicU64::new(0)),
        batches: std::array::from_fn(|_| AtomicU64::new(0)),
        lost: AtomicU64::new(0),
    })
}

fn get() -> Option<&'static GpuTime> {
    if !super::lockstat::timing() {
        return None;
    }
    GPU.get_or_init(make).as_ref()
}

/// A batch of queue `slot` begins (`end` false) or ends (`end` true) in `cb`: its timestamp is written. Nothing when the measuring is off.
pub fn stamp(slot: usize, cb: vk::CommandBuffer, end: bool) {
    let Some(g) = get() else { return };
    let mut r = g.rings[slot].lock();
    let first = if end {
        match r.open.take() {
            Some(q) => q + 1,
            None => return,
        }
    } else {
        if r.next - r.read >= PER_QUEUE {
            g.lost.fetch_add(1, Ordering::Relaxed);
            r.open = None;
            return;
        }
        let q = (slot as u32 * PER_QUEUE as u32 + (r.next % PER_QUEUE) as u32) * 2;
        r.next += 1;
        r.open = Some(q);
        q
    };
    drop(r);
    unsafe { crate::gpu::vk::ctx().device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, g.pool, first) };
}

/// Reads the batches the device has finished since the last call, per queue in the order they were begun (a batch that is not finished ends
/// the queue's pass: it is read at a later flip). One non-blocking read and one host reset per finished batch.
pub fn drain() {
    let Some(g) = get() else { return };
    let dev = &crate::gpu::vk::ctx().device;
    for slot in 0..MAX_QUEUES {
        let mut r = g.rings[slot].lock();
        // (The open batch, begun and not yet ended, is the newest: it is never read.)
        let limit = r.next - u64::from(r.open.is_some());
        while r.read < limit {
            let q = (slot as u32 * PER_QUEUE as u32 + (r.read % PER_QUEUE) as u32) * 2;
            // Two queries, each a value and its availability (64-bit results with availability: two u64 a query).
            let mut v = [[0u64; 2]; 2];
            let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
            let got = unsafe { dev.get_query_pool_results(g.pool, q, &mut v, flags) };
            // (NOT_READY is an answer, not a failure: the availability words say which queries hold a result.)
            if got.is_err() && got != Err(vk::Result::NOT_READY) {
                break;
            }
            if v[0][1] == 0 || v[1][1] == 0 {
                break;
            }
            let ticks = v[1][0].wrapping_sub(v[0][0]) & g.mask;
            g.ns[slot].fetch_add((ticks as f64 * g.period) as u64, Ordering::Relaxed);
            g.batches[slot].fetch_add(1, Ordering::Relaxed);
            unsafe { dev.reset_query_pool(g.pool, q, 2) };
            r.read += 1;
        }
    }
}

/// The summed spans read so far (ns): queue 0 (graphics) and every other queue together.
pub fn totals() -> (u64, u64) {
    let Some(g) = get() else { return (0, 0) };
    let gfx = g.ns[0].load(Ordering::Relaxed);
    let other: u64 = (1..MAX_QUEUES).map(|s| g.ns[s].load(Ordering::Relaxed)).sum();
    (gfx, other)
}

/// The row part: whether it measures, the batches timed per queue and the ones that were not timed for want of room.
pub fn row() -> String {
    match get() {
        Some(g) => {
            let mut s = String::from("gpu_time=on");
            for q in 0..MAX_QUEUES {
                let n = g.batches[q].load(Ordering::Relaxed);
                if n != 0 {
                    s.push_str(&format!(" gpu_batches_q{q}={n} gpu_ms_q{q}={:.1}", g.ns[q].load(Ordering::Relaxed) as f64 / 1e6));
                }
            }
            s.push_str(&format!(" gpu_batches_not_timed={}", g.lost.load(Ordering::Relaxed)));
            s
        }
        None => format!("gpu_time={}", *WHY_NOT.lock()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wrapped timestamp difference is taken modulo the valid bits (a 36-bit counter that wrapped between the two stamps).
    #[test]
    fn the_span_is_taken_modulo_the_valid_bits() {
        let mask = (1u64 << 36) - 1;
        let (t0, t1) = (mask - 5, 10u64);
        assert_eq!(t1.wrapping_sub(t0) & mask, 16);
    }

    /// Off (no `DS_LIVE_COSTS`): nothing is made and nothing is read.
    #[test]
    fn off_it_makes_nothing() {
        assert!(!super::super::lockstat::timing() || std::env::var("DS_LIVE_COSTS").is_ok());
        if !super::super::lockstat::timing() {
            assert!(get().is_none());
            assert_eq!(totals(), (0, 0));
            assert_eq!(row(), "gpu_time=off");
        }
    }
}
