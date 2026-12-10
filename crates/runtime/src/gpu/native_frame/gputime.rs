//! GPU time of the live engine's batches (RPERF-G315: the GPU time per flip of a live boot row). An engine feature, always on: shipped PC
//! engines time their GPU frames with timestamp queries in the release build (frame-time displays, dynamic resolution).
//!
//! What it measures. A batch's first command writes a timestamp and its last command (after the images went home) writes another; the
//! difference is the span the queue took from the start of that batch's work to the end of it (vkCmdWriteTimestamp2 with the ALL_COMMANDS
//! stage: every earlier command of the queue has finished when the stamp is written). A batch that waited on another queue before it started
//! does not count the wait (its first stamp is written after the wait). Spans of two queues overlap on the GPU, so they are kept per queue
//! and never added up as if they were one.
//!
//! When it reads. Never by polling and never by waiting: an entry is read only once its batch's timeline value is done
//! (`Spine::done_value`), so both stamps are written and available; one vkGetQueryPoolResults per run of done entries. The queries are
//! reset by a vkCmdResetQueryPool recorded at the start of the batch (outside any rendering instance: the batch's command buffer is new),
//! so no host query reset is needed.
//!
//! Which flip. A batch is counted in the flip it BEGAN in (`flipstats::flip_no`), in a bucket of that flip (`BUCKETS` flips are kept). A flip's
//! bucket closes once the flip is over and all its batches have been read. A batch read after its bucket was reused for a later flip is
//! counted as `late` and put in no flip, and the flip it belonged to is counted `incomplete` and not recorded.
//!
//! What is not timed, and counted (never a wait, never a stop):
//!  * a queue whose family has `timestampValidBits` 0 is never stamped and is named in the row (`gpu_time_no_timestamp_bits_q<n>`);
//!  * a batch begun while the queue's `PER_QUEUE` entries are all unread (`not_timed`);
//!  * a batch begun and never ended, or one whose results were not available once done (`unpaired`).
//!
//! Cost. Per batch: one vkCmdResetQueryPool, two vkCmdWriteTimestamp2 (a few ns of GPU time each) and one short leaf lock each; per flip, one
//! vkGetQueryPoolResults per queue with done entries (about 1 us of CPU each; about 15 batches a flip on the title). The pool holds
//! `PER_QUEUE` batches per queue (two queries each).

use crate::gpu::native_frame::hostlife::vk_lost;
use super::submit::{MAX_QUEUES, Spine};
use ash::vk;
use parking_lot::Mutex;
use std::sync::OnceLock;
#[cfg(test)]
use std::sync::atomic::Ordering;

/// Batches per queue that may be waiting to be read (two queries each).
pub const PER_QUEUE: u64 = 64;
/// Flips whose batches are kept apart.
const BUCKETS: usize = 8;

/// One timed batch: the timeline value it will complete at, the flip it began in, and whether its end stamp was written.
#[derive(Clone, Copy, Default)]
struct Entry {
    value: u64,
    flip: u64,
    ended: bool,
}

#[derive(Default)]
struct Ring {
    entries: Vec<Entry>,
    next: u64,
    read: u64,
    /// The newest entry, begun and not ended (the batch being recorded).
    open: Option<u64>,
}

/// One flip's batches: their spans per queue and how many are still unread.
#[derive(Clone, Copy, Default)]
struct Bucket {
    flip: u64,
    used: bool,
    reported: bool,
    ns: [u64; MAX_QUEUES],
    batches: [u32; MAX_QUEUES],
    pending: u32,
}

/// A flip whose batches were all read: the GPU time per queue and the batches timed.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct FlipGpu {
    pub flip: u64,
    pub ns: [u64; MAX_QUEUES],
    pub batches: [u32; MAX_QUEUES],
}

/// What the timer counts (the row's numbers).
#[derive(Default, Clone, Copy, Debug)]
pub struct Totals {
    pub ns: [u64; MAX_QUEUES],
    pub batches: [u64; MAX_QUEUES],
    pub not_timed: u64,
    pub unpaired: u64,
    pub late: u64,
    pub incomplete: u64,
}

/// The bookkeeping, apart from the device (the tests drive it with fakes).
pub struct Timer {
    rings: Vec<Ring>,
    /// Per queue: the timestamp mask (None: the queue's family has no valid bits, it is never stamped).
    masks: [Option<u64>; MAX_QUEUES],
    /// Nanoseconds per timestamp tick.
    period: f64,
    buckets: [Bucket; BUCKETS],
    ready: Vec<FlipGpu>,
    pub totals: Totals,
}

/// The first query of the entry with index `i` of queue `slot`.
fn first_query(slot: usize, i: u64) -> u32 {
    (slot as u32 * PER_QUEUE as u32 + (i % PER_QUEUE) as u32) * 2
}

impl Timer {
    pub fn new(masks: [Option<u64>; MAX_QUEUES], period: f64) -> Timer {
        Timer { rings: (0..MAX_QUEUES).map(|_| Ring { entries: vec![Entry::default(); PER_QUEUE as usize], ..Ring::default() }).collect(), masks, period, buckets: [Bucket::default(); BUCKETS], ready: Vec::new(), totals: Totals::default() }
    }

    /// A batch of `slot` begins in flip `flip`, completing at timeline value `value`: the first query to reset and write, or None (not timed).
    pub fn begin(&mut self, slot: usize, value: u64, flip: u64) -> Option<u32> {
        self.masks[slot]?;
        let r = &mut self.rings[slot];
        // (A batch begun and never ended stays in the ring as it is: it is read as unpaired once its value is done.)
        r.open = None;
        if r.next - r.read >= PER_QUEUE {
            self.totals.not_timed += 1;
            return None;
        }
        let i = r.next;
        r.entries[(i % PER_QUEUE) as usize] = Entry { value, flip, ended: false };
        r.next += 1;
        r.open = Some(i);
        self.bucket_for(flip).pending += 1;
        Some(first_query(slot, i))
    }

    /// The open batch of `slot` ends: the query to write its end stamp in, or None (none was begun).
    pub fn end(&mut self, slot: usize) -> Option<u32> {
        let r = &mut self.rings[slot];
        let i = r.open.take()?;
        r.entries[(i % PER_QUEUE) as usize].ended = true;
        Some(first_query(slot, i) + 1)
    }

    /// The bucket of `flip`; a bucket still holding another flip is retired first (reported if its batches were all read, else incomplete).
    fn bucket_for(&mut self, flip: u64) -> &mut Bucket {
        let i = (flip % BUCKETS as u64) as usize;
        let b = &mut self.buckets[i];
        if b.used && b.flip == flip {
            return &mut self.buckets[i];
        }
        if b.used && !b.reported {
            if b.pending == 0 {
                self.ready.push(FlipGpu { flip: b.flip, ns: b.ns, batches: b.batches });
            } else {
                self.totals.incomplete += 1;
            }
        }
        self.buckets[i] = Bucket { flip, used: true, ..Bucket::default() };
        &mut self.buckets[i]
    }

    /// Reads the entries of every queue whose batch is done (`done(slot)` is the queue's done timeline value), in the order they were begun.
    /// `read(first_query, out)` fills `out` (two queries an entry, each a value and its availability) and says whether the call worked.
    pub fn drain(&mut self, done: &dyn Fn(usize) -> u64, read: &mut dyn FnMut(u32, &mut [[u64; 2]]) -> bool) {
        for slot in 0..MAX_QUEUES {
            let Some(mask) = self.masks[slot] else { continue };
            let limit = done(slot);
            loop {
                let r = &self.rings[slot];
                if r.read >= r.next {
                    break;
                }
                // A run of done, ended entries that does not wrap in the pool.
                let start = r.read;
                let mut n = 0u64;
                while start + n < r.next && (start + n) / PER_QUEUE == start / PER_QUEUE {
                    let e = r.entries[((start + n) % PER_QUEUE) as usize];
                    if e.value > limit || !e.ended {
                        break;
                    }
                    n += 1;
                }
                if n == 0 {
                    let e = r.entries[(start % PER_QUEUE) as usize];
                    // A batch begun and never ended: once its value is done it is unpaired (it is not waited for); else it is not done yet.
                    if e.value <= limit && !e.ended {
                        self.retire(slot, start, None);
                        continue;
                    }
                    break;
                }
                let mut buf = vec![[0u64; 2]; (n * 2) as usize];
                let ok = read(first_query(slot, start), &mut buf);
                for k in 0..n {
                    let span = if ok && buf[(2 * k) as usize][1] != 0 && buf[(2 * k + 1) as usize][1] != 0 {
                        let ticks = buf[(2 * k + 1) as usize][0].wrapping_sub(buf[(2 * k) as usize][0]) & mask;
                        Some((ticks as f64 * self.period) as u64)
                    } else {
                        None
                    };
                    self.retire(slot, start + k, span);
                }
            }
        }
    }

    /// Entry `i` of `slot` is read (`span`: its ns) or unpaired (None): it leaves the ring and goes into its flip's bucket.
    fn retire(&mut self, slot: usize, i: u64, span: Option<u64>) {
        let r = &mut self.rings[slot];
        let e = r.entries[(i % PER_QUEUE) as usize];
        r.read = i + 1;
        if r.open == Some(i) {
            r.open = None;
        }
        let b = &mut self.buckets[(e.flip % BUCKETS as u64) as usize];
        let ours = b.used && b.flip == e.flip;
        match span {
            Some(ns) if ours => {
                b.ns[slot] += ns;
                b.batches[slot] += 1;
                b.pending = b.pending.saturating_sub(1);
                self.totals.ns[slot] += ns;
                self.totals.batches[slot] += 1;
            }
            Some(ns) => {
                // (Its flip was retired while it was unread: counted, put in no flip.)
                self.totals.late += 1;
                self.totals.ns[slot] += ns;
                self.totals.batches[slot] += 1;
            }
            None => {
                self.totals.unpaired += 1;
                if ours {
                    b.pending = b.pending.saturating_sub(1);
                }
            }
        }
    }

    /// The flips that are over (their number is below `flip_now`) and whose batches were all read, each once.
    pub fn take_flips(&mut self, flip_now: u64, out: &mut Vec<FlipGpu>) {
        for b in &mut self.buckets {
            if b.used && !b.reported && b.flip < flip_now && b.pending == 0 {
                b.reported = true;
                self.ready.push(FlipGpu { flip: b.flip, ns: b.ns, batches: b.batches });
            }
        }
        self.ready.sort_by_key(|f| f.flip);
        out.append(&mut self.ready);
    }
}

// ---------------------------------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------------------------------

struct GpuTime {
    pool: vk::QueryPool,
    timer: Mutex<Timer>,
}

static GPU: OnceLock<Option<GpuTime>> = OnceLock::new();

/// Why there is no timing (the row names it); None when it works.
static WHY_NOT: Mutex<Option<String>> = Mutex::new(None);
/// Queues named in the row for having no timestamp bits.
static NO_BITS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn make() -> Option<GpuTime> {
    let c = crate::gpu::vk::try_ctx()?;
    let props = unsafe { c.instance.get_physical_device_queue_family_properties(c.pdev) };
    let bits_of = |f: u32| props.get(f as usize).map_or(0, |p| p.timestamp_valid_bits);
    let mut masks = [None; MAX_QUEUES];
    for (slot, m) in masks.iter_mut().enumerate() {
        // (Queue slot 0 is the graphics queue; every other slot runs on the compute family's queue, or on the graphics family when the device
        // has no family of its own for compute.)
        let family = if slot == 0 { c.queue_family } else { c.compute.as_ref().map_or(c.queue_family, |k| k.family) };
        let bits = bits_of(family);
        if bits == 0 {
            NO_BITS.lock().push(slot);
        } else {
            *m = Some(if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 });
        }
    }
    if masks.iter().all(Option::is_none) {
        *WHY_NOT.lock() = Some("no_timestamp_bits_on_any_queue".into());
        return None;
    }
    let total = (MAX_QUEUES as u32) * PER_QUEUE as u32 * 2;
    match unsafe { c.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(total), None).map_err(vk_lost("vkCreateQueryPool")) } {
        Ok(pool) => Some(GpuTime { pool, timer: Mutex::new(Timer::new(masks, f64::from(c.limits.timestamp_period))) }),
        Err(e) => {
            *WHY_NOT.lock() = Some(format!("query_pool_{e:?}"));
            None
        }
    }
}

fn get() -> Option<&'static GpuTime> {
    GPU.get_or_init(make).as_ref()
}

/// A batch of queue `slot` begins (`end` false; it completes at timeline value `value`) or ends (`end` true) in `cb`: its timestamp is
/// written (and, at the start, its queries are reset in the same command buffer). Nothing for a queue that cannot be timed.
pub fn stamp(slot: usize, cb: vk::CommandBuffer, end: bool, value: u64) {
    let Some(g) = get() else { return };
    if slot >= MAX_QUEUES {
        return;
    }
    let dev = &crate::gpu::vk::ctx().device;
    let mut t = g.timer.lock();
    if end {
        if let Some(q) = t.end(slot) {
            drop(t);
            unsafe { dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, g.pool, q) };
        }
    } else if let Some(q) = t.begin(slot, value, super::flipstats::flip_no()) {
        drop(t);
        unsafe {
            dev.cmd_reset_query_pool(cb, g.pool, q, 2);
            dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, g.pool, q);
        }
    }
}

/// Reads the batches whose timeline value is done; the flips that are over and fully read are appended to `out`. Never waits.
pub fn drain(spine: &Spine, out: &mut Vec<FlipGpu>) {
    drain_with(&|slot| spine.done_value(slot), out);
}

/// [`drain`] with the queues' done values given (the device test has no spine).
fn drain_with(done: &dyn Fn(usize) -> u64, out: &mut Vec<FlipGpu>) {
    let Some(g) = GPU.get().and_then(Option::as_ref) else { return };
    let dev = &crate::gpu::vk::ctx().device;
    let mut t = g.timer.lock();
    let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
    t.drain(done, &mut |first, buf| {
        // (NOT_READY is an answer, not a failure: the availability words say which queries hold a result.)
        let got = unsafe { dev.get_query_pool_results(g.pool, first, buf, flags).map_err(vk_lost("vkGetQueryPoolResults")) };
        got.is_ok() || got == Err(vk::Result::NOT_READY)
    });
    t.take_flips(super::flipstats::flip_no(), out);
}

/// The row part: whether it times, the batches and ms timed per queue, and what was not timed or put in no flip.
pub fn row() -> String {
    let Some(g) = GPU.get().and_then(Option::as_ref) else {
        return match WHY_NOT.lock().as_deref() {
            Some(w) => format!("gpu_time=off_{w}"),
            None => "gpu_time=not_started".into(),
        };
    };
    let t = g.timer.lock();
    let mut s = String::from("gpu_time=on");
    for q in 0..MAX_QUEUES {
        if t.totals.batches[q] != 0 {
            s.push_str(&format!(" gpu_batches_q{q}={} gpu_ms_q{q}={:.1}", t.totals.batches[q], t.totals.ns[q] as f64 / 1e6));
        }
    }
    for q in NO_BITS.lock().iter() {
        s.push_str(&format!(" gpu_time_no_timestamp_bits_q{q}=1"));
    }
    s.push_str(&format!(
        " gpu_batches_not_timed={} gpu_batches_unpaired={} gpu_batches_late={} gpu_flips_incomplete={}",
        t.totals.not_timed, t.totals.unpaired, t.totals.late, t.totals.incomplete
    ));
    s.push_str(&super::gamestamp::row());
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// A fake pool: the (value, available) of every query a "device" wrote.
    #[derive(Default)]
    struct Fake {
        q: RefCell<HashMap<u32, u64>>,
    }

    impl Fake {
        fn write(&self, q: u32, t: u64) {
            self.q.borrow_mut().insert(q, t);
        }
        fn read(&self, first: u32, out: &mut [[u64; 2]]) -> bool {
            for (k, o) in out.iter_mut().enumerate() {
                *o = match self.q.borrow().get(&(first + k as u32)) {
                    Some(&t) => [t, 1],
                    None => [0, 0],
                };
            }
            true
        }
    }

    fn timer() -> Timer {
        Timer::new([Some((1u64 << 36) - 1); MAX_QUEUES], 1.0)
    }

    /// A batch: begin, end, stamps written at `t0` and `t1`.
    fn batch(t: &mut Timer, f: &Fake, slot: usize, value: u64, flip: u64, t0: u64, t1: u64) {
        let b = t.begin(slot, value, flip).unwrap();
        f.write(b, t0);
        let e = t.end(slot).unwrap();
        f.write(e, t1);
    }

    fn drain(t: &mut Timer, f: &Fake, done: u64, flip_now: u64) -> Vec<FlipGpu> {
        let mut out = Vec::new();
        t.drain(&|_| done, &mut |q, b| f.read(q, b));
        t.take_flips(flip_now, &mut out);
        out
    }

    /// Nothing is read before the batch's timeline value is done, and a read after it gives the span (a wrapped counter too).
    #[test]
    fn reads_happen_only_after_done_value_and_wrap() {
        let (mut t, f) = (timer(), Fake::default());
        let mask = (1u64 << 36) - 1;
        batch(&mut t, &f, 0, 5, 0, mask - 5, 10);
        let mut reads = 0;
        t.drain(&|_| 4, &mut |_, _| {
            reads += 1;
            true
        });
        assert_eq!(reads, 0, "the batch is not done: nothing is read");
        let out = drain(&mut t, &f, 5, 1);
        assert_eq!(out, vec![FlipGpu { flip: 0, ns: [16, 0, 0, 0, 0, 0, 0, 0], batches: [1, 0, 0, 0, 0, 0, 0, 0] }]);
        assert_eq!(t.totals.batches[0], 1);
    }

    /// A batch begun and never ended does not stall the ring: it is unpaired once done, and the batches after it are read.
    #[test]
    fn a_begin_without_an_end_does_not_stall_the_ring() {
        let (mut t, f) = (timer(), Fake::default());
        let b = t.begin(0, 1, 0).unwrap();
        f.write(b, 100);
        // (No end: the next batch begins.)
        batch(&mut t, &f, 0, 2, 0, 200, 250);
        let out = drain(&mut t, &f, 2, 1);
        assert_eq!(t.totals.unpaired, 1);
        assert_eq!(t.totals.batches[0], 1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].ns[0], 50);
        // The ring is not blocked: 3 * PER_QUEUE more batches are all timed.
        for v in 3..3 + 3 * PER_QUEUE {
            batch(&mut t, &f, 0, v, 1, 1000, 1010);
            drain(&mut t, &f, v, 2);
        }
        assert_eq!(t.totals.not_timed, 0);
        assert_eq!(t.totals.batches[0], 1 + 3 * PER_QUEUE);
    }

    /// A flip's batches are counted in the flip they began in, and the flip is given once all its batches are read (a flip split by a wait
    /// has two batches).
    #[test]
    fn a_flip_closes_when_all_its_batches_are_read() {
        let (mut t, f) = (timer(), Fake::default());
        batch(&mut t, &f, 0, 1, 0, 0, 100);
        batch(&mut t, &f, 0, 2, 0, 200, 260);
        batch(&mut t, &f, 1, 1, 0, 0, 30);
        // Only the first two are done: the flip is not given.
        let mut out = Vec::new();
        t.drain(&|s| if s == 0 { 2 } else { 0 }, &mut |q, b| f.read(q, b));
        t.take_flips(1, &mut out);
        assert!(out.is_empty());
        let out = drain(&mut t, &f, 2, 1);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].ns[0], out[0].ns[1], out[0].batches[0], out[0].batches[1]), (160, 30, 2, 1));
        // Given once.
        assert!(drain(&mut t, &f, 2, 5).is_empty());
        // A flip still being built is not given.
        batch(&mut t, &f, 0, 3, 1, 0, 5);
        assert!(drain(&mut t, &f, 3, 1).is_empty());
        assert_eq!(drain(&mut t, &f, 3, 2).len(), 1);
    }

    /// A batch still unread after its bucket was reused is late: counted, in no flip, and its flip is incomplete.
    #[test]
    fn a_late_batch_is_counted_and_put_in_no_flip() {
        let (mut t, f) = (timer(), Fake::default());
        batch(&mut t, &f, 0, 1, 0, 0, 100);
        // Flip BUCKETS later reuses the bucket.
        batch(&mut t, &f, 0, 2, BUCKETS as u64, 0, 7);
        assert_eq!(t.totals.incomplete, 1);
        let out = drain(&mut t, &f, 2, BUCKETS as u64 + 1);
        assert_eq!(t.totals.late, 1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].flip, BUCKETS as u64);
        assert_eq!(out[0].ns[0], 7, "the late batch is not in the later flip");
    }

    /// A queue whose family has no timestamp bits is never stamped; the ring never blocks: a full ring goes untimed and is counted.
    #[test]
    fn a_queue_without_bits_is_not_stamped_and_a_full_ring_is_counted() {
        let mut masks = [Some(u64::MAX); MAX_QUEUES];
        masks[1] = None;
        let mut t = Timer::new(masks, 1.0);
        assert!(t.begin(1, 1, 0).is_none());
        assert_eq!(t.totals.not_timed, 0);
        for v in 0..PER_QUEUE {
            assert!(t.begin(0, v + 1, 0).is_some());
        }
        assert!(t.begin(0, 99, 0).is_none());
        assert_eq!(t.totals.not_timed, 1);
    }

    /// A read that fails or whose queries are not available is unpaired, never a wrong span, and the ring goes on.
    #[test]
    fn an_unavailable_result_is_unpaired() {
        let (mut t, f) = (timer(), Fake::default());
        let b = t.begin(0, 1, 0).unwrap();
        f.write(b, 5);
        t.end(0).unwrap();
        let out = drain(&mut t, &f, 1, 1);
        assert_eq!(t.totals.unpaired, 1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].batches[0], 0);
    }

    /// The real device (RPERF-G315): 200 batches on each queue family are stamped, submitted, and read once their value is done; none is lost,
    /// unpaired or late, every span is read through the engine's own `stamp` and `drain`, and with the validation layer on
    /// (`DS_VK_VALIDATION=1`) the layer reports nothing. A machine with no Vulkan device skips it (it prints why).
    #[test]
    fn device_200_batches_on_each_family_are_timed_with_no_loss_and_no_validation_error() {
        // One device test at a time: the validation error count and the GPU timer are the process's.
        let _device = crate::mem::test_state::DEVICE.lock();
        // The process clock the stamps read is made by `time::init` (any test may have made it first, or none: it is made here).
        crate::hle::kernel::time::init();
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("gputime device test skipped: no Vulkan device ({e})");
            return;
        }
        // The submit path reads the guest clock; set it once so the test passes alone or in any order.
        crate::hle::kernel::time::init_fixture_once(4_000_000_000);
        let c = crate::gpu::vk::ctx();
        let errors_before = crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed);
        stamp_probe_make();
        let slots: Vec<(usize, bool)> = std::iter::once((0usize, false)).chain(c.compute.as_ref().map(|_| (1usize, true))).collect();
        let family_of = |on_compute: bool| if on_compute { c.compute.as_ref().map_or(c.queue_family, |k| k.family) } else { c.queue_family };
        for &(slot, on_compute) in &slots {
            let ts_bits = unsafe { c.instance.get_physical_device_queue_family_properties(c.pdev) }[family_of(on_compute) as usize].timestamp_valid_bits;
            let pool = unsafe { c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family_of(on_compute)).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.expect("pool");
            let cb = unsafe { c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) }.expect("cb")[0];
            let fence = unsafe { c.device.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
            let before = GPU.get().and_then(Option::as_ref).map(|g| g.timer.lock().totals).expect("the timer was made");
            for i in 1..=200u64 {
                // (A value per batch, as the spine's timeline gives: they only grow.)
                let value = before.batches[slot] + i;
                unsafe {
                    c.device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).expect("reset");
                    c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
                }
                stamp(slot, cb, false, value);
                stamp(slot, cb, true, 0);
                unsafe { c.device.end_command_buffer(cb).expect("end") };
                c.submit_timeline_on(false, on_compute, &[cb], &[], &[], fence).expect("submit");
                unsafe {
                    c.device.wait_for_fences(&[fence], true, 10_000_000_000).expect("fence");
                    c.device.reset_fences(&[fence]).expect("reset fence");
                }
                let mut out = Vec::new();
                drain_with(&|s| if s == slot { value } else { 0 }, &mut out);
            }
            let after = GPU.get().and_then(Option::as_ref).map(|g| g.timer.lock().totals).expect("totals");
            unsafe {
                c.device.destroy_fence(fence, None);
                c.device.destroy_command_pool(pool, None);
            }
            if ts_bits == 0 {
                assert_eq!(after.batches[slot], before.batches[slot], "a family without timestamp bits is never stamped");
                continue;
            }
            assert_eq!(after.batches[slot] - before.batches[slot], 200, "queue {slot}: all 200 batches are read");
            assert_eq!((after.not_timed, after.unpaired, after.late), (before.not_timed, before.unpaired, before.late), "queue {slot}: none lost, unpaired or late");
        }
        assert_eq!(crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed), errors_before, "the validation layer reported an error (run with DS_VK_VALIDATION=1)");
    }

    /// Makes the device timer (the first `stamp` does it; a test that stamps no batch first calls this).
    fn stamp_probe_make() {
        assert!(get().is_some() || WHY_NOT.lock().is_some() || !NO_BITS.lock().is_empty(), "the timer is made or says why not");
    }
}
