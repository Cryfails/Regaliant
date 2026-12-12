//! The live engine's upload queue (im2 rows 0111, 0113). Each host staging buffer an upload copies from (and a plane scratch buffer a
//! larger one replaced) is read by GPU work recorded in a batch of one game queue. The replay frees them when the walk settles (one
//! submit and one wait: `ImageStore::settled`, `World::settle_over_budget`); a live engine never waits for a submit, so before this file its
//! staging was held until the store was dropped (`NativeImages::hold`, `release_staging`): every texture the game made kept its host copy for
//! the whole run.
//!
//! The rules (a PC engine's upload ring):
//!
//! * Vulkan, vkDestroyBuffer: "All submitted commands that refer to buffer, either directly or via a VkBufferView, must have completed
//!   execution" (VUID-vkDestroyBuffer-buffer-00922); vkFreeMemory: "All submitted commands that refer to memory (via images or buffers) must
//!   have completed execution" (VUID-vkFreeMemory-memory-00677). Nothing here is freed before the batch that reads it is done.
//! * Vulkan, timeline semaphores (core 1.2): the counter of a timeline semaphore only grows, `vkGetSemaphoreCounterValue` reads it and
//!   `vkWaitSemaphores` waits on the host for a value. The spine's per-queue timeline is that counter (`Spine::done_value` is the value
//!   `vkGetSemaphoreCounterValue` last answered for the queue, with the batch's effects published; `Spine::wait_done` is the host wait).
//!   An upload's staging is tied to the value its batch signals (`Timeline::recorded_through`, the newest value that holds anything recorded
//!   on the queue: never lower than the batch the copy went into) and freed once the counter has reached it: the retire gate pattern of
//!   `imagelife` (`ImageLife::all_passed`: a retired image is freed once every queue's done value has reached its last use), with one queue.
//! * Back pressure: the bytes still waiting are counted. When they pass the budget (the replay's `HELD_BUDGET`, 1 GiB), the next command of a
//!   queue first sends its own recorded work to the device (`Spine::flush`) and waits on the host for the oldest waiting value
//!   (`Spine::wait_done`), frees what that finished, and goes on once the bytes are under the budget again. A device that is lost, or a
//!   wait that does not end, refuses the command by name (`Timeline::wait`); nothing is freed on a lost device (the objects go with the
//!   device).
//!
//! Cost: per upload one push (a lock of the line, one queue state read for the stamp) and its bytes; per flip one pop pass (each queue's
//! front is compared with its done value: monotonic, no device call); per command one relaxed load of the over-budget flag. Nothing per draw
//! or dispatch beyond that load. A wait happens only when more than the budget is waiting.

use super::super::submit::{MAX_QUEUES, Spine};
use super::Staging;
use ash::vk;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[path = "upload.rs"]
pub(super) mod upload;

#[derive(Default)]
pub(super) struct TransferStaging {
    pub(super) staging: Vec<Staging>,
    /// Bytes of `staging`: what `held_bytes` says.
    pub(super) staging_bytes: u64,
    /// A live engine's upload queue (`stagingretire`, `set_live_staging`): the staging a call held goes to it, tied to its queue's timeline, and is
    /// freed once the queue has passed it. None (a replay): held until a settle or the store goes.
    pub(super) live_staging: Option<Arc<StagingBook>>,
    /// The device buffer plane copies go through: one, as large as the largest copy so far, reused (`scratch_for`).
    pub(super) scratch: Option<(vk::Buffer, vk::DeviceMemory, u64)>,
}

/// The name of the refusal of a command that had to wait for the oldest staging and the wait did not end in the spine's stall time.
pub const WAIT_TIMEOUT: &str = "live_staging_wait_timeout";

/// The bytes waiting that the live upload queue lets pass before the next command waits for the oldest value: the replay's budget
/// (`issue::sched::HELD_BUDGET`, measured on the three saves), so a frame the replay settles on is a frame the live engine waits on.
pub const BUDGET: u64 = super::super::issue::sched::HELD_BUDGET;

/// The oldest waiting upload: the queue and the value of its timeline that must be reached before it is freed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Oldest {
    pub slot: usize,
    pub value: u64,
}

/// What a push says of the line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Push {
    /// The bytes waiting, with this one, are within the budget.
    Fits,
    /// They are over the budget: the next upload waits for this value of this queue.
    BackPressure(Oldest),
}

struct Item<T> {
    /// Push order, across queues: what "oldest" means between queues.
    seq: u64,
    value: u64,
    bytes: u64,
    what: T,
}

/// The pure line: what waits for which value of which queue. No device. Per queue the entries are in push order, and a queue's values only
/// grow (the spine's counters do), so the front is the lowest and a pop stops at the first one the counter has not reached; an entry
/// pushed with a lower value than the one before it simply waits for it (freed later, never earlier).
pub struct Retire<T> {
    /// One line per queue, and one more (the last) for an upload whose queue is not one of the spine's: no counter frees it, only `drain`.
    queues: Vec<VecDeque<Item<T>>>,
    seq: u64,
    bytes: u64,
    budget: u64,
}

impl<T> Retire<T> {
    pub fn new(budget: u64) -> Retire<T> {
        Retire { queues: (0..=MAX_QUEUES).map(|_| VecDeque::new()).collect(), seq: 0, bytes: 0, budget }
    }

    /// An upload of `bytes` read by queue `slot`'s work up to timeline value `value`.
    pub fn push(&mut self, slot: usize, value: u64, bytes: u64, what: T) -> Push {
        let line = slot.min(MAX_QUEUES);
        self.seq += 1;
        self.queues[line].push_back(Item { seq: self.seq, value, bytes, what });
        self.bytes = self.bytes.saturating_add(bytes);
        if self.over() { self.oldest().map_or(Push::Fits, Push::BackPressure) } else { Push::Fits }
    }

    /// Whether more than the budget waits.
    pub fn over(&self) -> bool {
        self.bytes > self.budget
    }

    /// Bytes waiting, and how many uploads.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.queues.iter().map(VecDeque::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The oldest upload (pushed first) a queue's counter can free: the value to wait for. None: nothing waits, or what waits has no counter.
    pub fn oldest(&self) -> Option<Oldest> {
        self.queues[..MAX_QUEUES].iter().enumerate().filter_map(|(slot, q)| q.front().map(|i| (i.seq, Oldest { slot, value: i.value }))).min_by_key(|&(seq, _)| seq).map(|(_, o)| o)
    }

    /// Takes out every upload whose queue's counter (`done`) has reached its value, into `out`; returns the bytes taken. One comparison per
    /// queue when nothing is ready. A counter that has not moved takes nothing.
    pub fn pop_done(&mut self, done: &dyn Fn(usize) -> u64, out: &mut Vec<T>) -> u64 {
        let mut freed = 0;
        for (slot, q) in self.queues[..MAX_QUEUES].iter_mut().enumerate() {
            if q.is_empty() {
                continue;
            }
            let reached = done(slot);
            while q.front().is_some_and(|i| i.value <= reached) {
                let i = q.pop_front().expect("front was Some");
                freed += i.bytes;
                out.push(i.what);
            }
        }
        self.bytes = self.bytes.saturating_sub(freed);
        freed
    }

    /// Everything, whatever the counters say: the device is idle or gone (the store is dropped).
    pub fn drain(&mut self) -> Vec<T> {
        self.bytes = 0;
        let mut all: Vec<Item<T>> = self.queues.iter_mut().flat_map(|q| q.drain(..)).collect();
        all.sort_by_key(|i| i.seq);
        all.into_iter().map(|i| i.what).collect()
    }
}

/// What the line asks of the engine's queues: their timelines. Device free here; the spine implements it.
pub trait Timeline: Send + Sync {
    /// The newest value of queue `slot`'s timeline that holds anything recorded so far (the open batch's, when it holds work).
    fn recorded_through(&self, slot: usize) -> u64;
    /// The queue's counter: every batch up to this value is done.
    fn done(&self, slot: usize) -> u64;
    /// Why nothing can be freed or waited for (the device is lost, the engine stopped), by name.
    fn lost(&self) -> Option<&'static str>;
    /// Sends queue `caller`'s recorded work to the device and waits on the host until queue `slot`'s counter has reached `value`.
    /// Err: the name the command is refused by.
    fn wait(&self, caller: usize, slot: usize, value: u64) -> Result<(), &'static str>;
}

impl Timeline for Spine {
    fn recorded_through(&self, slot: usize) -> u64 {
        Spine::recorded_through(self, slot)
    }

    fn done(&self, slot: usize) -> u64 {
        self.done_value(slot)
    }

    fn lost(&self) -> Option<&'static str> {
        self.fatal()
    }

    fn wait(&self, caller: usize, slot: usize, value: u64) -> Result<(), &'static str> {
        // The caller's own recorded work goes first: another queue's batch may wait on it, and the value waited for may be in it.
        self.flush(caller).map_err(|s| s.0)?;
        if slot != caller {
            self.request_flush(slot);
        }
        if self.wait_done(slot, value, self.cfg().gpu_stall) { Ok(()) } else { Err(self.fatal().unwrap_or(WAIT_TIMEOUT)) }
    }
}

/// A host staging buffer an upload copied from, or a plane scratch buffer a larger one replaced.
pub struct Held {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    /// What it holds of the budget (`memstat`).
    pub bytes: u64,
    /// A buffer of the staging list (`stagingpool`) with its GPU address: freeing it gives it back to the list (`release`).
    pub pooled: Option<u64>,
}

/// Lets go of a held buffer no queue reads any more: back to the staging list if it came from there (`stagingpool::give`, which destroys it
/// over the list's cap), else destroyed with its memory. No `memstat` count: the caller counts what it freed.
pub fn release(h: Held) {
    let c = crate::gpu::vk::ctx();
    super::super::faultnames::forget(h.buffer);
    if let Some(addr) = h.pooled {
        super::stagingpool::give(c, super::stagingpool::Buf { buffer: h.buffer, memory: h.memory, addr, size: h.bytes });
        return;
    }
    unsafe {
        c.device.destroy_buffer(h.buffer, None);
        c.device.free_memory(h.memory, None);
    }
}

/// [`release`], and `memstat` counts it freed. The caller knows no queue reads it any more.
pub fn destroy(h: Held) {
    let bytes = h.bytes;
    release(h);
    super::super::memstat::freed(bytes, 1);
}

/// The engine's line, shared by the image store (which pushes), the flip (which frees) and the queues' commands (which wait).
pub struct StagingBook {
    line: Mutex<Retire<Held>>,
    /// More than the budget waits: read once per command.
    over: AtomicBool,
    timeline: Arc<dyn Timeline>,
    /// Destroys what the line frees (`destroy`; a test counts).
    free: Box<dyn Fn(Held) + Send + Sync>,
    /// Waits for the device to be idle before the line's remainder is freed at the end (`Drop`).
    idle: Box<dyn Fn() + Send + Sync>,
    pushed: AtomicU64,
    freed: AtomicU64,
    peak: AtomicU64,
    waits: AtomicU64,
    wait_ns: AtomicU64,
    timeouts: AtomicU64,
}

impl StagingBook {
    /// The line of the process's device: freed with `destroy`, idle by `wait_idle`.
    pub fn new(timeline: Arc<dyn Timeline>) -> Arc<StagingBook> {
        Arc::new(StagingBook::with(timeline, BUDGET, Box::new(destroy), Box::new(|| crate::gpu::vk::ctx().wait_idle())))
    }

    pub fn with(timeline: Arc<dyn Timeline>, budget: u64, free: Box<dyn Fn(Held) + Send + Sync>, idle: Box<dyn Fn() + Send + Sync>) -> StagingBook {
        StagingBook { line: Mutex::new(Retire::new(budget)), over: AtomicBool::new(false), timeline, free, idle, pushed: AtomicU64::new(0), freed: AtomicU64::new(0), peak: AtomicU64::new(0), waits: AtomicU64::new(0), wait_ns: AtomicU64::new(0), timeouts: AtomicU64::new(0) }
    }

    /// An upload queue `slot` recorded (its call has ended) waits for the queue's timeline to pass what is recorded on it now. The stamp is
    /// taken after the call, so it is never lower than the batch the copy went into (values only grow).
    pub fn push(&self, slot: usize, h: Held) -> Push {
        // (A queue the spine does not have is never freed by a counter, `Retire::push`: no stamp to read.)
        let value = if slot < MAX_QUEUES { self.timeline.recorded_through(slot) } else { 0 };
        let bytes = h.bytes;
        let mut line = self.line.lock();
        let r = line.push(slot, value, bytes, h);
        self.over.store(line.over(), Ordering::Relaxed);
        self.peak.fetch_max(line.bytes(), Ordering::Relaxed);
        drop(line);
        self.pushed.fetch_add(1, Ordering::Relaxed);
        r
    }

    /// More than the budget waits (one relaxed load: a queue asks it before each of its commands).
    #[inline]
    pub fn over(&self) -> bool {
        self.over.load(Ordering::Relaxed)
    }

    /// Frees the uploads the queues have finished (each queue's counter is read once). Nothing on a lost device. Returns how many.
    pub fn reap(&self) -> usize {
        if self.timeline.lost().is_some() {
            return 0;
        }
        let mut out = Vec::new();
        {
            let mut line = self.line.lock();
            line.pop_done(&|s| self.timeline.done(s), &mut out);
            self.over.store(line.over(), Ordering::Relaxed);
        }
        let n = out.len();
        for h in out {
            (self.free)(h);
        }
        self.freed.fetch_add(n as u64, Ordering::Relaxed);
        n
    }

    /// Back pressure: while more than the budget waits, queue `caller` sends its work to the device and waits for the oldest value, then
    /// frees what that finished. Ok: the line is within the budget (or nothing is left that a counter can free). Err: the command is
    /// refused by this name (the device is lost, or the wait did not end); nothing was freed that was not finished.
    pub fn relieve(&self, caller: usize) -> Result<(), &'static str> {
        let mut rounds = self.line.lock().len() + 1;
        loop {
            if let Some(n) = self.timeline.lost() {
                return Err(n);
            }
            self.reap();
            if !self.over() {
                return Ok(());
            }
            let Some(o) = self.line.lock().oldest() else { return Ok(()) };
            rounds -= 1;
            if rounds == 0 {
                return Ok(());
            }
            let t = std::time::Instant::now();
            let r = self.timeline.wait(caller, o.slot, o.value);
            self.waits.fetch_add(1, Ordering::Relaxed);
            self.wait_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if let Err(n) = r {
                if n == WAIT_TIMEOUT {
                    self.timeouts.fetch_add(1, Ordering::Relaxed);
                }
                return Err(n);
            }
        }
    }

    /// Bytes and uploads waiting now.
    pub fn waiting(&self) -> (u64, usize) {
        let l = self.line.lock();
        (l.bytes(), l.len())
    }

    /// The `NFRAME LIVE` fields of the upload queue.
    pub fn row(&self) -> String {
        let (bytes, n) = self.waiting();
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        format!(
            "staging_pushed={} staging_freed={} staging_waiting={n} staging_waiting_mib={} staging_peak_mib={} staging_budget_mib={} staging_back_pressure_waits={} staging_back_pressure_ms={} staging_wait_timeouts={} {}",
            g(&self.pushed),
            g(&self.freed),
            bytes >> 20,
            g(&self.peak) >> 20,
            self.line.lock().budget >> 20,
            g(&self.waits),
            g(&self.wait_ns) / 1_000_000,
            g(&self.timeouts),
            super::stagingpool::row(),
        )
    }
}

impl Drop for StagingBook {
    fn drop(&mut self) {
        let rest = self.line.get_mut().drain();
        if rest.is_empty() {
            return;
        }
        (self.idle)();
        for h in rest {
            (self.free)(h);
        }
    }
}

impl<D: super::ImageDiagnostics> super::NativeImages<D> {
    /// A live engine's store ties each upload's staging to its queue's timeline and hands it to `book` (`stamp_staging`) instead of holding
    /// it until the store goes. Called once before the first frame (`live::build`). A replay never calls it and is as it was.
    pub fn set_live_staging(&mut self, book: Arc<StagingBook>) {
        self.transfers.live_staging = Some(book);
    }

    /// Hands the staging held since the last call to the line, each tied to the queue that recorded it (`ledger.slot`, set by `live_caller` at
    /// the start of every call). Called at the start of the next call and at the flip, both under the store's lock: the call that held them
    /// has ended, so the copies are recorded and the stamp (`StagingBook::push`) is not below the batch they are in. Cost without staging:
    /// one length test.
    pub(super) fn stamp_staging(&mut self) {
        if self.transfers.staging.is_empty() {
            return;
        }
        let Some(book) = &self.transfers.live_staging else { return };
        for s in self.transfers.staging.drain(..) {
            book.push(s.slot, Held { buffer: s.buffer, memory: s.memory, bytes: s.bytes, pooled: s.pooled });
        }
        self.transfers.staging_bytes = 0;
    }
}
