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
//! Slow batches. A batch whose span reaches `SLOW_NS` (10 ms) is counted per queue, and the program of its first dispatch (`note_program`, called
//! by the live engine's dispatch recorder with the program's hash) is named in one log line the first time any batch with that program is
//! slow, so the program that holds a queue for most of a flip is named once, not a line per batch. A slow batch with no dispatch named is
//! named once per queue as `program=unknown`. Cost: one atomic compare-exchange per dispatch (only its first in a batch writes), one compare
//! per batch read.
//!
//! What is not timed, and counted (never a wait, never a stop):
//!  * a queue whose family has `timestampValidBits` 0 is never stamped and is named in the row (`gpu_time_no_timestamp_bits_q<n>`);
//!  * a batch begun while the queue's `PER_QUEUE` entries are all unread (`not_timed`);
//!  * a batch begun and never ended, or one whose results were not available once done (`unpaired`).
//!
//! Cost. Per batch: one vkCmdResetQueryPool, two vkCmdWriteTimestamp2 (a few ns of GPU time each) and one short leaf lock each; per flip, one
//! vkGetQueryPoolResults per queue with done entries (about 1 us of CPU each; about 130 batches a flip on the title's graphics queue). The pool holds
//! `PER_QUEUE` batches per queue (two queries each).

use crate::gpu::native_frame::hostlife::vk_lost;
use super::submit::{MAX_QUEUES, Spine};
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::collections::HashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Batches per queue that may be waiting to be read (two queries each). A flip of the title's graphics queue closes about 130 batches and the
/// reader reads them once a flip, so the ring holds several flips' worth (it was 64: half the graphics batches of a flip went untimed,
/// `gpu_batches_not_timed`). Twice `FRAME_BATCH_CAP` (256 batches), so a frame that reaches the cap is still all timed. The pool made for it holds
/// `MAX_QUEUES * PER_QUEUE * 2` queries (8192).
pub const PER_QUEUE: u64 = 512;
/// Flips whose batches are kept apart.
const BUCKETS: usize = 8;
/// A batch whose span is at least this many nanoseconds is slow (10 ms).
pub const SLOW_NS: u64 = 10_000_000;

/// One timed batch: the timeline value it will complete at, the flip it began in, and whether its end stamp was written.
#[derive(Clone, Copy, Default)]
struct Entry {
    value: u64,
    flip: u64,
    ended: bool,
    /// The hash of the program of the batch's first dispatch (0: no dispatch was named in it).
    program: u64,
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
    /// Batches of at least `SLOW_NS` and their summed span, per queue.
    pub slow_batches: [u64; MAX_QUEUES],
    pub slow_ns: [u64; MAX_QUEUES],
    /// Slow batches that named a program for the first time (one log line each).
    pub slow_named: u64,
    pub not_timed: u64,
    pub unpaired: u64,
    pub late: u64,
    pub incomplete: u64,
}

/// A slow batch whose program has not been named yet: what the log line says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlowBatch {
    pub slot: usize,
    /// None: no dispatch was named in the batch.
    pub program: Option<u64>,
    pub ns: u64,
    pub value: u64,
    pub flip: u64,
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
    /// Programs already named as slow, and the queues named as slow with no program.
    named: HashSet<u64>,
    named_unknown: [bool; MAX_QUEUES],
    /// Slow batches to name, not yet taken (`take_slow`).
    slow: Vec<SlowBatch>,
    pub totals: Totals,
}

/// The first query of the entry with index `i` of queue `slot`.
fn first_query(slot: usize, i: u64) -> u32 {
    (slot as u32 * PER_QUEUE as u32 + (i % PER_QUEUE) as u32) * 2
}

impl Timer {
    pub fn new(masks: [Option<u64>; MAX_QUEUES], period: f64) -> Timer {
        Timer { rings: (0..MAX_QUEUES).map(|_| Ring { entries: vec![Entry::default(); PER_QUEUE as usize], ..Ring::default() }).collect(), masks, period, buckets: [Bucket::default(); BUCKETS], ready: Vec::new(), named: HashSet::new(), named_unknown: [false; MAX_QUEUES], slow: Vec::new(), totals: Totals::default() }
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
        r.entries[(i % PER_QUEUE) as usize] = Entry { value, flip, ended: false, program: 0 };
        r.next += 1;
        r.open = Some(i);
        self.bucket_for(flip).pending += 1;
        Some(first_query(slot, i))
    }

    /// The open batch of `slot` ran a dispatch of `program` first (0: none was named): it is kept with the batch's entry. Nothing when no batch is open.
    pub fn set_program(&mut self, slot: usize, program: u64) {
        let r = &mut self.rings[slot];
        if let Some(i) = r.open {
            r.entries[(i % PER_QUEUE) as usize].program = program;
        }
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
        if let Some(ns) = span {
            self.note_slow(slot, &e, ns);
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

    /// A batch of `slot` read with span `ns`: at least `SLOW_NS` counts it, and the first slow batch of a program (or of a queue, with no
    /// program named) is kept to be named (`take_slow`). Once per program, not once per batch.
    fn note_slow(&mut self, slot: usize, e: &Entry, ns: u64) {
        if ns < SLOW_NS {
            return;
        }
        self.totals.slow_batches[slot] += 1;
        self.totals.slow_ns[slot] += ns;
        let first = if e.program != 0 {
            self.named.insert(e.program)
        } else {
            !std::mem::replace(&mut self.named_unknown[slot], true)
        };
        if first {
            self.totals.slow_named += 1;
            self.slow.push(SlowBatch { slot, program: (e.program != 0).then_some(e.program), ns, value: e.value, flip: e.flip });
        }
    }

    /// The slow batches whose program was not named yet, each once.
    pub fn take_slow(&mut self, out: &mut Vec<SlowBatch>) {
        out.append(&mut self.slow);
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

/// The first dispatch emitted into a timed command buffer. Recording and closing a buffer
/// belong to one queue reader. Other readers may look for their own buffer in the slot array.
struct OpenProgram {
    command: AtomicU64,
    program: AtomicU64,
}

impl OpenProgram {
    const fn new() -> Self {
        Self { command: AtomicU64::new(0), program: AtomicU64::new(0) }
    }

    fn begin(&self, command: u64) {
        self.program.store(0, Ordering::Relaxed);
        self.command.store(command, Ordering::Relaxed);
    }

    fn end(&self) -> u64 {
        self.command.store(0, Ordering::Relaxed);
        self.program.swap(0, Ordering::Relaxed)
    }
}

static OPEN_PROGRAM: [OpenProgram; MAX_QUEUES] = [const { OpenProgram::new() }; MAX_QUEUES];

fn note_emission(open: &[OpenProgram], command: u64, program: u64) {
    if command != 0 && program != 0
        && let Some(batch) = open.iter().find(|batch| batch.command.load(Ordering::Relaxed) == command)
    {
        let _ = batch.program.compare_exchange(0, program, Ordering::Relaxed, Ordering::Relaxed);
    }
}

/// Call after the game's dispatch was emitted into `cb`. An untimed or closed buffer has no label.
pub(super) fn note_program(cb: vk::CommandBuffer, program: u64) {
    note_emission(&OPEN_PROGRAM, cb.as_raw(), program);
}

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
        t.set_program(slot, OPEN_PROGRAM[slot].end());
        if let Some(q) = t.end(slot) {
            drop(t);
            unsafe { dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, g.pool, q) };
        }
    } else if let Some(q) = t.begin(slot, value, super::flipstats::flip_no()) {
        OPEN_PROGRAM[slot].begin(cb.as_raw());
        drop(t);
        unsafe {
            dev.cmd_reset_query_pool(cb, g.pool, q, 2);
            dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, g.pool, q);
        }
    } else {
        OPEN_PROGRAM[slot].begin(0);
    }
}

/// Reads the batches whose timeline value is done; the flips that are over and fully read are appended to `out`. Never waits.
pub fn drain(spine: &Spine, out: &mut Vec<FlipGpu>) {
    drain_with(&|slot| spine.done_value(slot), out);
}

/// At shutdown the current flip is closed for reporting. Outstanding query pairs are still excluded.
pub(super) fn drain_at_exit(spine: &Spine, out: &mut Vec<FlipGpu>) {
    drain_before(&|slot| spine.done_value(slot), super::flipstats::flip_no().saturating_add(1), out);
}

/// [`drain`] with the queues' done values given (the device test has no spine).
fn drain_with(done: &dyn Fn(usize) -> u64, out: &mut Vec<FlipGpu>) {
    drain_before(done, super::flipstats::flip_no(), out);
}

fn drain_before(done: &dyn Fn(usize) -> u64, flip_before: u64, out: &mut Vec<FlipGpu>) {
    let Some(g) = GPU.get().and_then(Option::as_ref) else { return };
    let dev = &crate::gpu::vk::ctx().device;
    let mut t = g.timer.lock();
    let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
    t.drain(done, &mut |first, buf| {
        // (NOT_READY is an answer, not a failure: the availability words say which queries hold a result.)
        let got = unsafe { dev.get_query_pool_results(g.pool, first, buf, flags).map_err(vk_lost("vkGetQueryPoolResults")) };
        got.is_ok() || got == Err(vk::Result::NOT_READY)
    });
    t.take_flips(flip_before, out);
    let mut slow = Vec::new();
    t.take_slow(&mut slow);
    drop(t);
    for b in slow {
        crate::info!("{}", slow_line(&b));
    }
}

/// The one log line that names a slow batch's program.
pub fn slow_line(b: &SlowBatch) -> String {
    let program = b.program.map_or_else(|| "unknown".to_string(), |p| format!("{p:016x}"));
    format!("NFRAME GPU_SLOW_BATCH queue={} program={program} ms={:.1} value={} flip={} threshold_ms={}", b.slot, b.ns as f64 / 1e6, b.value, b.flip, SLOW_NS / 1_000_000)
}

/// The row part: whether it times, the batches and ms timed per queue, and what was not timed or put in no flip.
pub fn row() -> String {
    // The command pool ring's counters (time blocked for a pool, by the queue it waited on; frames begun), the batch closes by reason and the
    // cross-queue orders ride the same row.
    let ring = super::submit::ring_full_row().unwrap_or_default() + &super::submit::close_and_order_row().unwrap_or_default();
    let Some(g) = GPU.get().and_then(Option::as_ref) else {
        let timing = match WHY_NOT.lock().as_deref() {
            Some(w) => format!("gpu_time=off_{w}{ring}"),
            None => format!("gpu_time=not_started{ring}"),
        };
        return timing + &super::gamestamp::row();
    };
    let t = g.timer.lock();
    let pending: u64 = t.rings.iter().map(|ring| ring.next - ring.read).sum();
    let mut s = format!("gpu_time=on gpu_batches_pending={pending}");
    for q in 0..MAX_QUEUES {
        if t.totals.batches[q] != 0 {
            s.push_str(&format!(" gpu_batches_q{q}={} gpu_ms_q{q}={:.1}", t.totals.batches[q], t.totals.ns[q] as f64 / 1e6));
        }
        if t.totals.slow_batches[q] != 0 {
            s.push_str(&format!(" gpu_slow_batches_q{q}={} gpu_slow_ms_q{q}={:.1}", t.totals.slow_batches[q], t.totals.slow_ns[q] as f64 / 1e6));
        }
    }
    s.push_str(&format!(" gpu_slow_programs_named={}", t.totals.slow_named));
    s.push_str(&ring);
    for q in NO_BITS.lock().iter() {
        s.push_str(&format!(" gpu_time_no_timestamp_bits_q{q}=1"));
    }
    s.push_str(&format!(
        " gpu_batches_not_timed={} gpu_batches_unpaired={} gpu_batches_late={} gpu_flips_incomplete={}",
        t.totals.not_timed, t.totals.unpaired, t.totals.late, t.totals.incomplete
    ));
    drop(t);
    s.push_str(&super::gamestamp::row());
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn n23st_gpu_attributes_only_emissions_in_the_open_command_buffer() {
        let open = [OpenProgram::new(), OpenProgram::new()];
        note_emission(&open, 7, 70); // Attempt before a batch exists.
        open[0].begin(7);
        open[1].begin(8);
        note_emission(&open, 7, 0);
        note_emission(&open, 8, 80);
        note_emission(&open, 8, 81);
        note_emission(&open, 9, 90); // No timed batch uses this command buffer.
        assert_eq!(open[0].end(), 0);
        assert_eq!(open[1].end(), 80);
        note_emission(&open, 8, 99); // The command buffer has closed.
        open[0].begin(8); // A command buffer reused after retirement is a new batch.
        note_emission(&open, 8, 100);
        assert_eq!(open[0].end(), 100);
        assert_eq!(open[1].end(), 0);
    }

    #[test]
    fn n23st_gpu_final_flip_keeps_completed_pairs_only() {
        let mut timer = Timer::new([Some(u64::MAX); MAX_QUEUES], 1.0);
        timer.begin(0, 1, 4).unwrap();
        timer.end(0).unwrap();
        timer.begin(1, 5, 5).unwrap();
        timer.end(1).unwrap();
        timer.drain(&|slot| if slot == 0 { 1 } else { 4 }, &mut |_, values| {
            values.copy_from_slice(&[[10, 1], [30, 1]]);
            true
        });
        let mut flips = Vec::new();
        timer.take_flips(4, &mut flips);
        assert!(flips.is_empty(), "the regular sample leaves the current flip open");
        timer.take_flips(6, &mut flips);
        assert_eq!(flips.len(), 1);
        assert_eq!(flips[0].flip, 4);
        assert_eq!(flips[0].ns[0], 20);
        assert_eq!(timer.rings[1].next - timer.rings[1].read, 1);
    }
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

    /// K11: a flip with more batches than the old ring of 64 has every batch timed and counted in its flip (nothing is `not_timed`), on the
    /// graphics queue's shape: about 130 batches a flip, read once the flip is over.
    #[test]
    fn k11_every_batch_of_a_flip_of_over_a_hundred_batches_is_timed() {
        assert!(PER_QUEUE >= 512);
        let (mut t, f) = (timer(), Fake::default());
        let n = 130u64;
        for v in 1..=n {
            batch(&mut t, &f, 0, v, 7, v * 100, v * 100 + 10);
        }
        assert_eq!(t.totals.not_timed, 0, "no batch of the flip is begun while the ring is full");
        let mut out = Vec::new();
        t.drain(&|_| n, &mut |q, b| f.read(q, b));
        t.take_flips(8, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].flip, out[0].batches[0], out[0].ns[0]), (7, n as u32, n * 10));
        assert_eq!(t.totals.batches[0], n);
        // A ring of PER_QUEUE unread batches is still the limit, counted and never a wait (must change nothing about the full case).
        let mut full = timer();
        for v in 1..=PER_QUEUE {
            assert!(full.begin(1, v, 0).is_some());
        }
        assert!(full.begin(1, PER_QUEUE + 1, 0).is_none());
        assert_eq!(full.totals.not_timed, 1);
    }

    /// K11: query numbers of two queues never meet, at the larger ring (each queue's entries own `2 * PER_QUEUE` queries, and the pool made for
    /// every queue holds exactly that many).
    #[test]
    fn k11_query_numbers_of_the_queues_do_not_overlap_at_the_larger_ring() {
        assert_eq!(first_query(0, 0), 0);
        assert_eq!(first_query(0, PER_QUEUE - 1) + 1, (2 * PER_QUEUE - 1) as u32);
        assert_eq!(first_query(1, 0), (2 * PER_QUEUE) as u32, "queue 1 starts where queue 0's last end query ends");
        assert_eq!(first_query(0, PER_QUEUE), first_query(0, 0), "an index wraps in the queue's own range");
        let last = first_query(MAX_QUEUES - 1, PER_QUEUE - 1) + 1;
        assert_eq!(u64::from(last) + 1, MAX_QUEUES as u64 * PER_QUEUE * 2, "the last query is the last of the pool `make` creates");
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

    /// A batch whose first dispatch was named: begin, `set_program`, end, stamps written at `t0` and `t1`.
    fn batch_with(t: &mut Timer, f: &Fake, slot: usize, value: u64, flip: u64, t0: u64, t1: u64, program: u64) {
        let b = t.begin(slot, value, flip).unwrap();
        f.write(b, t0);
        t.set_program(slot, program);
        let e = t.end(slot).unwrap();
        f.write(e, t1);
    }

    /// Every batch of at least `SLOW_NS` is counted, and its program is named once however many slow batches it has; a fast batch (one ns under
    /// the threshold) is neither counted nor named, and one exactly at it is.
    #[test]
    fn a_slow_batch_names_its_program_once_and_every_slow_batch_is_counted() {
        let (mut t, f) = (timer(), Fake::default());
        batch_with(&mut t, &f, 0, 1, 0, 0, 12_000_000, 0xAA);
        batch_with(&mut t, &f, 0, 2, 0, 0, SLOW_NS, 0xAA);
        batch_with(&mut t, &f, 0, 3, 0, 0, 40_000_000, 0xBB);
        batch_with(&mut t, &f, 0, 4, 0, 0, SLOW_NS - 1, 0xCC);
        batch_with(&mut t, &f, 1, 1, 0, 0, 11_000_000, 0xAA);
        let out = drain(&mut t, &f, 4, 1);
        assert_eq!(out.len(), 1);
        let mut slow = Vec::new();
        t.take_slow(&mut slow);
        // Named: 0xAA (first slow batch on queue 0), 0xBB. Not named: the second 0xAA, the same program on queue 1, 0xCC (a ns under).
        assert_eq!(slow.iter().map(|b| (b.slot, b.program, b.value)).collect::<Vec<_>>(), vec![(0, Some(0xAA), 1), (0, Some(0xBB), 3)]);
        assert_eq!((t.totals.slow_batches[0], t.totals.slow_ns[0]), (3, 12_000_000 + SLOW_NS + 40_000_000));
        assert_eq!(t.totals.slow_batches[1], 1, "a slow batch of a named program on another queue is counted");
        assert_eq!(t.totals.slow_named, 2);
        // Taken once.
        let mut again = Vec::new();
        t.take_slow(&mut again);
        assert!(again.is_empty());
        // A later slow batch of a named program is counted and not named again.
        batch_with(&mut t, &f, 0, 5, 1, 0, 50_000_000, 0xBB);
        drain(&mut t, &f, 5, 2);
        t.take_slow(&mut again);
        assert!(again.is_empty());
        assert_eq!(t.totals.slow_batches[0], 4);
    }

    /// A slow batch with no dispatch named is named once per queue as unknown, and a fast batch of any program names nothing (must change nothing).
    #[test]
    fn a_slow_batch_with_no_program_is_named_once_per_queue_and_fast_batches_name_nothing() {
        let (mut t, f) = (timer(), Fake::default());
        batch(&mut t, &f, 0, 1, 0, 0, 20_000_000);
        batch(&mut t, &f, 0, 2, 0, 0, 30_000_000);
        batch(&mut t, &f, 1, 1, 0, 0, 20_000_000);
        batch_with(&mut t, &f, 2, 1, 0, 0, 1_000, 0xAA);
        drain(&mut t, &f, 2, 1);
        let mut slow = Vec::new();
        t.take_slow(&mut slow);
        assert_eq!(slow.iter().map(|b| (b.slot, b.program)).collect::<Vec<_>>(), vec![(0, None), (1, None)]);
        assert_eq!(t.totals.slow_batches[2], 0);
        assert_eq!(t.totals.slow_named, 2);
    }

    /// A batch with no open entry takes no program (no panic, nothing kept for the next batch).
    #[test]
    fn set_program_without_an_open_batch_changes_nothing() {
        let (mut t, f) = (timer(), Fake::default());
        t.set_program(0, 0xAA);
        batch(&mut t, &f, 0, 1, 0, 0, 20_000_000);
        drain(&mut t, &f, 1, 1);
        let mut slow = Vec::new();
        t.take_slow(&mut slow);
        assert_eq!(slow[0].program, None, "a program named before the batch began is not the batch's");
    }

    /// The log line names the program in the shader store's 16 digit form, the span in ms and the threshold.
    #[test]
    fn the_slow_line_names_the_program_the_span_and_the_threshold() {
        let b = SlowBatch { slot: 3, program: Some(0x6825ea61efbc0222), ns: 54_300_000, value: 17, flip: 9 };
        assert_eq!(slow_line(&b), "NFRAME GPU_SLOW_BATCH queue=3 program=6825ea61efbc0222 ms=54.3 value=17 flip=9 threshold_ms=10");
        let u = SlowBatch { program: None, ..b };
        assert!(slow_line(&u).contains(" program=unknown "), "{}", slow_line(&u));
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
