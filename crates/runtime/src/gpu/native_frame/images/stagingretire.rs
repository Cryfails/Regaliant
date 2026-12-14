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
use ash::vk::Handle;
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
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
    /// One high-water buffer per recording slot, allocated lazily. A side batch belongs to its calling slot.
    pub(super) scratch: Option<Box<[Option<PlaneBuffer>; MAX_QUEUES]>>,
}

type PlaneBuffer = (vk::Buffer, vk::DeviceMemory, u64);

/// A copy must order reuse on its final command buffer, after graphics routing and image dependencies.
pub(super) struct PlaneUse {
    buffer: vk::Buffer,
    reused: bool,
}

impl PlaneUse {
    pub(super) fn begin(self, device: &ash::Device, cmd: vk::CommandBuffer) -> vk::Buffer {
        if self.reused {
            // Order the preceding copy out before overwriting offset zero. Across families the slot's
            // side.after and side_wait semaphore edges already order the two batches (submit::side).
            let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            unsafe { device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[barrier], &[], &[]) };
        }
        self.buffer
    }
}

impl<D: super::ImageDiagnostics> super::NativeImages<D> {
    /// live_caller selects the slot under the store lock. Only this slot can have used the buffer we replace, so
    /// hold records its own slot. At stamp_staging the side scope has closed and recorded_through includes its join.
    pub(super) fn scratch_with(&mut self, bytes: u64, allocate: impl FnOnce(u64) -> Result<(vk::Buffer, vk::DeviceMemory), String>) -> Result<PlaneUse, String> {
        let slot = self.contents.ledger.slot;
        if slot >= MAX_QUEUES || bytes == 0 {
            return Err(format!("invalid plane scratch slot {slot} or size {bytes}"));
        }
        if let Some((buffer, _, size)) = self.transfers.scratch.as_ref().and_then(|slots| slots[slot])
            && size >= bytes
        {
            return Ok(PlaneUse { buffer, reused: true });
        }
        // Geometric growth from 4 KiB for small snapshots. Keep the existing large-copy rounding.
        const STEP: u64 = 16 << 20;
        let size = if bytes < STEP {
            bytes.max(4096).next_power_of_two()
        } else {
            bytes.checked_next_multiple_of(STEP).ok_or_else(|| "plane scratch size overflow".to_string())?
        };
        let (buffer, memory) = allocate(size)?;
        let slots = self.transfers.scratch.get_or_insert_with(|| Box::new([None; MAX_QUEUES]));
        if let Some((b, m, old)) = slots[slot].replace((buffer, memory, size)) {
            self.hold(super::super::memstat::Kind::PlaneCopy, b, m, old);
        }
        Ok(PlaneUse { buffer, reused: false })
    }
}

#[cfg(test)]
#[path = "tests/plane_scratch.rs"]
mod plane_scratch;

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
    /// The line's identity for the uploads tied by it (`book_id`): issued once per line, never reused, so a line made where a dropped one
    /// lived never ties the dropped one's uploads.
    id: u64,
}

/// The next line identity (`StagingBook::id`); 0 is never issued.
static NEXT_BOOK: AtomicU64 = AtomicU64::new(1);

impl StagingBook {
    /// The line of the process's device: freed with `destroy`, idle by `wait_idle`.
    pub fn new(timeline: Arc<dyn Timeline>) -> Arc<StagingBook> {
        Arc::new(StagingBook::with(timeline, BUDGET, Box::new(destroy), Box::new(|| crate::gpu::vk::ctx().wait_idle())))
    }

    pub fn with(timeline: Arc<dyn Timeline>, budget: u64, free: Box<dyn Fn(Held) + Send + Sync>, idle: Box<dyn Fn() + Send + Sync>) -> StagingBook {
        StagingBook { line: Mutex::new(Retire::new(budget)), over: AtomicBool::new(false), timeline, free, idle, pushed: AtomicU64::new(0), freed: AtomicU64::new(0), peak: AtomicU64::new(0), waits: AtomicU64::new(0), wait_ns: AtomicU64::new(0), timeouts: AtomicU64::new(0), id: NEXT_BOOK.fetch_add(1, Ordering::Relaxed) }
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

    /// The value a batch of queue `slot` recorded so far signals (`push`'s rule). None: a queue the spine does not have, which no counter passes.
    pub fn recorded_through(&self, slot: usize) -> Option<u64> {
        (slot < MAX_QUEUES).then(|| self.timeline.recorded_through(slot))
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

/// Why a texture of the store has no image home (counted, `ImageHomes::refused`): nothing proves the view holds guest bytes the direct walk
/// may bind, so the walk's lookup stays `resident_image_missing`.
pub mod home_refusal {
    /// The arena keeps no content clock (`Arena::content_stamp` is None, as the live arena's): no stamp the bytes were read after.
    pub const UNSTAMPED: &str = "image_home_unstamped";
    /// The image was not filled whole by host copies of guest bytes alone (a clear, a hole, saved or device texels, sparse or MSAA).
    pub const NOT_GUEST: &str = "image_home_not_guest";
    /// The store has no live upload queue (`set_live_staging`): no timeline value says when the copies are done.
    pub const UNTIED: &str = "image_home_untied";
    /// A storage view of the image was made after its upload: a shader may change what it holds.
    pub const WRITTEN: &str = "image_home_written";
    pub const ALL: [&str; 4] = [UNSTAMPED, NOT_GUEST, UNTIED, WRITTEN];
    /// The T#'s words do not name one view alone: its view takes a part from the program's uses (a MIN_LOD clamp past BASE_LEVEL, a slice
    /// window) or the same words were given another view of the same image. Counted apart (`ImageHomes::refused_view_key`).
    pub const VIEW_KEY: &str = "image_home_view_key";
}

/// What the store says of an upload's image at a prune (`ImageHomes::retain_held`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HomeHold {
    /// The image is still the store's surface at the upload's key and nothing wrote it.
    Kept,
    /// The image left the surface at its key: retired (`bury`), parked, moved or reused for another surface.
    Left,
    /// A write of it was attempted, recorded or refused, or a writer is bound to it.
    Written,
}

/// An image the store filled whole at creation, only by host copies (`vkCmdCopyBufferToImage`) of the guest bytes of `guest`, read after
/// content stamp `stamp` (`Arena::content_stamp`), recorded on queue `slot` of the upload queue `book` (`book_id`). `value` is the value of that
/// queue's timeline the batch holding the copies signals, known once the recording call has ended (`stamp_staging`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestUpload {
    pub guest: (u64, u64),
    pub stamp: u64,
    pub slot: usize,
    pub book: usize,
    pub value: Option<u64>,
}

/// A view the store made of an image whose content is its guest upload (`GuestUpload`), for the T# `tsharp`: the direct walk's
/// `direct::resident::ImageHome` with `Content::Guest { stamp }`, once queue `slot`'s counter has passed `value` (the copies are done on the
/// device). The view's layout is the recorder's, read where the home is bound (not a store fact).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageHomeRecord {
    pub tsharp: [u32; 8],
    pub guest: (u64, u64),
    pub image: vk::Image,
    pub view: vk::ImageView,
    /// The view's numeric class for the info block (`compute::image_num_class` of the T# format).
    pub class: u32,
    pub stamp: u64,
    pub slot: usize,
    pub value: u64,
}

struct HomeBook {
    /// By image handle: the upload that is all the image holds.
    uploads: BTreeMap<u64, GuestUpload>,
    /// The uploads without a timeline value yet.
    untied: Vec<u64>,
    homes: Vec<ImageHomeRecord>,
    /// By image handle: the store's surface key (guest base) the image was made for, set with the upload, gone with it.
    at: BTreeMap<u64, u64>,
    /// (image handle, T# words) given two views of the image: no home for those words while the image lives.
    ambiguous: BTreeSet<(u64, [u32; 8])>,
}

/// The process's image homes: uploads proven to be guest bytes, and the views published over them. An upload and its homes are withdrawn
/// before its image is destroyed (`evict::free_batch`) and when a storage view may write it; every withdrawal bumps a count, so a reader that
/// took the count first trusts what it read only while the count is unchanged.
pub struct ImageHomes {
    book: Mutex<HomeBook>,
    withdrawn: AtomicU64,
    refused: [AtomicU64; 4],
    view_refused: AtomicU64,
}

/// The identity of a store's upload queue: an upload is tied only by the line it was recorded for. The line's own issued id, not its
/// address: an allocator may give a dropped line's address to a new one.
pub(super) fn book_id(book: &Arc<StagingBook>) -> usize {
    book.id as usize
}

impl ImageHomes {
    pub const fn new() -> Self {
        ImageHomes {
            book: Mutex::new(HomeBook { uploads: BTreeMap::new(), untied: Vec::new(), homes: Vec::new(), at: BTreeMap::new(), ambiguous: BTreeSet::new() }),
            withdrawn: AtomicU64::new(0),
            refused: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            view_refused: AtomicU64::new(0),
        }
    }

    pub(super) fn refuse(&self, why: &'static str) {
        if let Some(i) = home_refusal::ALL.iter().position(|n| *n == why) {
            self.refused[i].fetch_add(1, Ordering::Relaxed);
        } else if why == home_refusal::VIEW_KEY {
            self.view_refused.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// How often `home_refusal::VIEW_KEY` was met.
    pub fn refused_view_key(&self) -> u64 {
        self.view_refused.load(Ordering::Relaxed)
    }

    /// How often each `home_refusal` was met.
    pub fn refused(&self) -> [(&'static str, u64); 4] {
        std::array::from_fn(|i| (home_refusal::ALL[i], self.refused[i].load(Ordering::Relaxed)))
    }

    /// `image` was just filled whole by `upload`: what an earlier upload or its homes said of the handle is withdrawn.
    /// Keyed by the upload's guest base (`uploaded_at` names the surface key).
    pub(super) fn uploaded(&self, image: vk::Image, upload: GuestUpload) {
        self.uploaded_at(upload.guest.0, image, upload);
    }

    /// [`ImageHomes::uploaded`] for the image the store holds as its surface at `key`: a prune (`retain_held`) and the tie look it up there.
    pub(super) fn uploaded_at(&self, key: u64, image: vk::Image, upload: GuestUpload) {
        if image == vk::Image::null() {
            return;
        }
        let raw = image.as_raw();
        let mut b = self.book.lock();
        let gone = Self::drop_image(&mut b, raw);
        b.uploads.insert(raw, upload);
        b.at.insert(raw, key);
        b.untied.push(raw);
        drop(b);
        if gone {
            self.withdrawn.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// The image may hold other bytes than its upload, or is about to be destroyed: its upload and homes are withdrawn.
    pub fn forget(&self, image: vk::Image) {
        let mut b = self.book.lock();
        if Self::drop_image(&mut b, image.as_raw()) {
            // Bumped under the lock, before the caller destroys anything.
            self.withdrawn.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn drop_image(b: &mut HomeBook, raw: u64) -> bool {
        let had = b.uploads.remove(&raw).is_some();
        b.at.remove(&raw);
        if !b.ambiguous.is_empty() {
            let gone: Vec<(u64, [u32; 8])> = b.ambiguous.range((raw, [0; 8])..=(raw, [u32::MAX; 8])).copied().collect();
            for k in gone {
                b.ambiguous.remove(&k);
            }
        }
        b.untied.retain(|&i| i != raw);
        let before = b.homes.len();
        b.homes.retain(|h| h.image.as_raw() != raw);
        had || b.homes.len() != before
    }

    /// Withdraws the uploads and homes of every image of `images` under one lock (the store's retired list, `bury`: an image no call that
    /// begins from now on may be handed). Every image is counted withdrawn before the lock is let go. How many had an upload. A home exists
    /// only over an upload, so an image without one costs one lookup.
    pub(super) fn withdraw_all(&self, images: impl IntoIterator<Item = vk::Image>) -> usize {
        let mut b = self.book.lock();
        if b.uploads.is_empty() {
            return 0;
        }
        let mut n = 0;
        for image in images {
            let raw = image.as_raw();
            if b.uploads.contains_key(&raw) && Self::drop_image(&mut b, raw) {
                n += 1;
            }
        }
        if n > 0 {
            self.withdrawn.fetch_add(n as u64, Ordering::SeqCst);
        }
        n
    }

    /// Withdraws every upload of queue line `book` (with its homes) that `hold` no longer vouches for at its surface key: the image left
    /// the surface, or a write of it is known. An upload without a key is not vouched for. (left, written) counts.
    pub(super) fn retain_held(&self, book: usize, hold: impl Fn(u64, vk::Image) -> HomeHold) -> (usize, usize) {
        let mut b = self.book.lock();
        let gone: Vec<(u64, HomeHold)> = b
            .uploads
            .iter()
            .filter(|(_, u)| u.book == book)
            .filter_map(|(&raw, _)| {
                let h = b.at.get(&raw).map_or(HomeHold::Left, |&key| hold(key, vk::Image::from_raw(raw)));
                (h != HomeHold::Kept).then_some((raw, h))
            })
            .collect();
        let (mut left, mut written) = (0, 0);
        for (raw, h) in gone {
            Self::drop_image(&mut b, raw);
            if h == HomeHold::Written { written += 1 } else { left += 1 }
        }
        if left + written > 0 {
            self.withdrawn.fetch_add((left + written) as u64, Ordering::SeqCst);
        }
        (left, written)
    }

    /// Ties the untied uploads of queue line `book` whose image the store still holds at its guest base (`held`) to the value their batch
    /// signals (`value_of`, by slot). One recorded on a queue the spine does not have stays untied and never becomes a home.
    pub(super) fn tie(&self, book: usize, held: impl Fn(u64, vk::Image) -> bool, value_of: impl Fn(usize) -> Option<u64>) {
        let mut b = self.book.lock();
        if b.untied.is_empty() {
            return;
        }
        let untied = std::mem::take(&mut b.untied);
        let mut keep = Vec::new();
        for raw in untied {
            let Some(u) = b.uploads.get(&raw).copied() else { continue };
            if u.book != book {
                keep.push(raw);
                continue;
            }
            // The surface key the image was made for (never a guess: an upload without one is not held).
            let key = b.at.get(&raw).copied();
            match (value_of(u.slot), key) {
                // (Value 0: the queue holds nothing recorded, so the copies are not known to be in any batch.)
                (Some(value), Some(key)) if value > 0 && held(key, vk::Image::from_raw(raw)) => {
                    b.uploads.insert(raw, GuestUpload { value: Some(value), ..u });
                }
                // A queue without a counter, or an image the store no longer holds at the base: nothing is published over it.
                _ => {
                    b.uploads.remove(&raw);
                    b.at.remove(&raw);
                }
            }
        }
        b.untied = keep;
    }

    /// The upload `image` holds, if it is proven.
    pub fn upload_of(&self, image: vk::Image) -> Option<GuestUpload> {
        self.book.lock().uploads.get(&image.as_raw()).copied()
    }

    /// Publishes `view` of `image` for T# `tsharp` as a home: Err names why not (no proven upload, or one without a timeline value yet).
    /// A home of the same view for other words or another image is replaced (and counted withdrawn).
    pub(super) fn publish(&self, tsharp: [u32; 8], image: vk::Image, view: vk::ImageView, class: u32) -> Result<(), &'static str> {
        if view == vk::ImageView::null() {
            return Err(home_refusal::NOT_GUEST);
        }
        let mut b = self.book.lock();
        let u = b.uploads.get(&image.as_raw()).copied().ok_or(home_refusal::NOT_GUEST)?;
        let value = u.value.ok_or(home_refusal::UNTIED)?;
        let raw = image.as_raw();
        if b.ambiguous.contains(&(raw, tsharp)) {
            return Err(home_refusal::VIEW_KEY);
        }
        let home = ImageHomeRecord { tsharp, guest: u.guest, image, view, class, stamp: u.stamp, slot: u.slot, value };
        if b.homes.contains(&home) {
            return Ok(());
        }
        // The same words with another view of the same image: the words do not say which view a reader binds (the view took a part from the
        // program's uses), so neither is a home while the image lives. Counted withdrawn under the lock.
        if b.homes.iter().any(|h| h.tsharp == tsharp && h.image == image && h.view != view) {
            b.homes.retain(|h| !(h.tsharp == tsharp && h.image == image));
            b.ambiguous.insert((raw, tsharp));
            self.withdrawn.fetch_add(1, Ordering::SeqCst);
            return Err(home_refusal::VIEW_KEY);
        }
        let before = b.homes.len();
        b.homes.retain(|h| h.view != view);
        let replaced = b.homes.len() != before;
        b.homes.push(home);
        drop(b);
        if replaced {
            self.withdrawn.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }

    /// How many withdrawals there were.
    pub fn withdrawn(&self) -> u64 {
        self.withdrawn.load(Ordering::SeqCst)
    }

    /// The withdrawal count, then (read after it) every home whose copies queue `slot`'s counter (`done`) has passed. A home whose upload is
    /// not done yet is left out, not refused: it is the same home a later read finds.
    pub fn ready(&self, done: &dyn Fn(usize) -> u64) -> (u64, Vec<ImageHomeRecord>) {
        let count = self.withdrawn();
        let b = self.book.lock();
        let homes = b.homes.iter().filter(|h| h.slot < MAX_QUEUES && done(h.slot) >= h.value).copied().collect();
        (count, homes)
    }

    /// `ready` on the queues' own counters. None: the device is lost, so no counter says anything is done.
    pub fn ready_on(&self, timeline: &dyn Timeline) -> Option<(u64, Vec<ImageHomeRecord>)> {
        if timeline.lost().is_some() {
            return None;
        }
        Some(self.ready(&|slot| timeline.done(slot)))
    }
}

/// The process's image homes: every image store's.
pub static LIVE_IMAGES: ImageHomes = ImageHomes::new();

impl<D: super::ImageDiagnostics> super::NativeImages<D> {
    /// Notes the image just made at `base` as filled whole from the guest bytes of `guest` read after `stamp` (None: the arena keeps no
    /// clock), on the calling queue; or (`whole` false) that what it holds is not its guest bytes alone. Each refusal is counted.
    pub(super) fn note_guest_upload(&mut self, image: vk::Image, guest: Option<(u64, u64)>, stamp: Option<u64>, whole: bool) {
        self.note_upload(guest.map(|g| g.0), image, guest, stamp, whole);
    }

    /// [`NativeImages::note_guest_upload`] of the image made for the surface at `key` (the plan's base): the tie and the prune find it there.
    pub(super) fn note_guest_upload_at(&mut self, key: u64, image: vk::Image, guest: Option<(u64, u64)>, stamp: Option<u64>, whole: bool) {
        self.note_upload(Some(key), image, guest, stamp, whole);
    }

    fn note_upload(&mut self, key: Option<u64>, image: vk::Image, guest: Option<(u64, u64)>, stamp: Option<u64>, whole: bool) {
        LIVE_IMAGES.forget(image);
        let why = match (stamp, guest.filter(|_| whole).zip(key), &self.transfers.live_staging) {
            (None, ..) => home_refusal::UNSTAMPED,
            (_, None, _) => home_refusal::NOT_GUEST,
            (_, _, None) => home_refusal::UNTIED,
            (Some(stamp), Some((guest, key)), Some(book)) => {
                let upload = GuestUpload { guest, stamp, slot: self.contents.ledger.slot, book: book_id(book), value: None };
                LIVE_IMAGES.uploaded_at(key, image, upload);
                return;
            }
        };
        LIVE_IMAGES.refuse(why);
    }

    /// The store retires `image` now (`retire`, `bury`): its upload and homes are withdrawn before the retire's `Flight` tick is taken, so a
    /// call that begins later finds no home of it and the free waits only for calls that could have read one. Cost without uploads: one lock.
    pub(super) fn withdraw_image_home(&mut self, image: vk::Image) {
        if self.transfers.live_staging.is_some() {
            LIVE_IMAGES.withdraw_all([image]);
        }
    }

    /// Publishes the plain sampled view `view` of `image` for `tsharp` when the image's content is its tied guest upload.
    pub(super) fn publish_image_home(&mut self, tsharp: &[u32; 8], image: vk::Image, view: vk::ImageView, class: Result<u32, &'static str>) {
        // (An image without a proven upload was counted when it was made.)
        if let Err(why) = class.and_then(|class| LIVE_IMAGES.publish(*tsharp, image, view, class)) {
            if LIVE_IMAGES.upload_of(image).is_some() {
                LIVE_IMAGES.refuse(why);
            }
        }
    }

    /// A storage view of `image` was made: a shader may write it, so its guest upload is no longer all it holds.
    pub(super) fn image_home_written(&mut self, image: vk::Image) {
        if LIVE_IMAGES.upload_of(image).is_some() {
            LIVE_IMAGES.refuse(home_refusal::WRITTEN);
        }
        LIVE_IMAGES.forget(image);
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
        // The guest uploads recorded since the last call wait for the same value as their staging (the copies are in that batch).
        if let Some(book) = &self.transfers.live_staging {
            // Every image retired since (any path that buries: a reshape, a decommit, a depth lend or move, an sRGB twin, an eviction) leaves the
            // homes here at the latest, before this call reads any. The retired list is short (images not yet freed); one lock.
            if !self.retirement.doomed.is_empty() {
                LIVE_IMAGES.withdraw_all(self.retirement.doomed.iter().map(|d| d.0.image));
            }
            let surfaces = &self.active.surfaces;
            LIVE_IMAGES.tie(book_id(book), |base, image| surfaces.get(&base).is_some_and(|e| e.image == image), |slot| book.recorded_through(slot));
        }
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

#[cfg(test)]
mod home_tests {
    use super::*;
    use crate::gpu::native_frame::detile::{GAME_PIPES, NativeLayout, SurfaceDesc};
    use crate::gpu::native_frame::images::{ImageStore, NativeImages};

    const T: [u32; 8] = [0x1000_0000, 0x51, 0x3FF, 0x9A00_0FAC, 0, 0, 0, 0];

    struct Queues {
        recorded: [u64; 2],
        done: [AtomicU64; 2],
        lost: bool,
    }

    impl Timeline for Queues {
        fn recorded_through(&self, slot: usize) -> u64 { self.recorded[slot] }
        fn done(&self, slot: usize) -> u64 { self.done[slot].load(Ordering::Relaxed) }
        fn lost(&self) -> Option<&'static str> { self.lost.then_some("device_lost") }
        fn wait(&self, _: usize, _: usize, _: u64) -> Result<(), &'static str> { panic!("unexpected wait") }
    }

    fn queues(recorded: [u64; 2]) -> Arc<Queues> {
        Arc::new(Queues { recorded, done: [AtomicU64::new(0), AtomicU64::new(0)], lost: false })
    }

    fn book(q: Arc<Queues>) -> Arc<StagingBook> {
        Arc::new(StagingBook::with(q, u64::MAX, Box::new(|_| {}), Box::new(|| {})))
    }

    fn image(n: u64) -> vk::Image {
        vk::Image::from_raw(0x7A11_0000 + n)
    }

    fn view(n: u64) -> vk::ImageView {
        vk::ImageView::from_raw(0x7A12_0000 + n)
    }

    fn upload(book: usize, slot: usize) -> GuestUpload {
        GuestUpload { guest: (0x4000_0000, 0x1_0000), stamp: 40, slot, book, value: None }
    }

    /// A store holding a texture at `base` whose device image is `img` (no device objects).
    fn holding(base: u64, img: vk::Image) -> (NativeImages, Option<(u64, u64)>) {
        let layout = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 0, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: Some(64) }, GAME_PIPES).expect("layout");
        let mut e = super::super::alias::tests::entry(base, layout, 1, 1, super::super::Made::Texture);
        e.image = img;
        let range = e.range;
        let mut store = NativeImages::new();
        store.active.surfaces.insert(base, e);
        (store, range)
    }

    fn mine(homes: &ImageHomes, img: vk::Image, done: u64) -> Vec<ImageHomeRecord> {
        homes.ready(&|_| done).1.into_iter().filter(|h| h.image == img).collect()
    }

    #[test]
    fn a_tied_upload_is_a_home_once_its_batch_is_done() {
        let homes = ImageHomes::new();
        homes.uploaded(image(1), upload(7, 1));
        assert_eq!(homes.publish(T, image(1), view(1), 0), Err(home_refusal::UNTIED), "no value before the call ends");
        homes.tie(7, |base, img| base == 0x4000_0000 && img == image(1), |slot| Some([5, 9][slot]));
        assert_eq!(homes.upload_of(image(1)).and_then(|u| u.value), Some(9));
        assert_eq!(homes.publish(T, image(1), view(1), 2), Ok(()));
        assert!(mine(&homes, image(1), 8).is_empty(), "the copies' batch is not done");
        let want = ImageHomeRecord { tsharp: T, guest: (0x4000_0000, 0x1_0000), image: image(1), view: view(1), class: 2, stamp: 40, slot: 1, value: 9 };
        assert_eq!(mine(&homes, image(1), 9), vec![want]);
        // The same view published again is the same home, no withdrawal.
        assert_eq!((homes.publish(T, image(1), view(1), 2), homes.withdrawn()), (Ok(()), 0));
    }

    #[test]
    fn an_upload_of_another_line_a_queue_without_a_counter_or_an_image_not_held_is_never_tied() {
        let homes = ImageHomes::new();
        homes.uploaded(image(2), upload(7, 0));
        homes.uploaded(image(3), upload(8, 0));
        homes.uploaded(image(4), upload(7, MAX_QUEUES));
        homes.uploaded(image(5), upload(7, 0));
        homes.uploaded(image(6), upload(7, 1));
        homes.tie(7, |_, img| img != image(5), |slot| if slot < MAX_QUEUES { Some([3, 0][slot.min(1)]) } else { None });
        assert_eq!(homes.upload_of(image(2)).and_then(|u| u.value), Some(3), "control: tied");
        assert_eq!(homes.upload_of(image(3)).map(|u| u.value), Some(None), "another line's upload waits for its own line");
        assert_eq!(homes.upload_of(image(4)), None, "no counter passes a queue the spine does not have");
        assert_eq!(homes.upload_of(image(5)), None, "the store no longer holds the image at its base");
        assert_eq!(homes.upload_of(image(6)), None, "value 0: nothing recorded on the queue");
        for n in [3, 4, 5, 6] {
            assert!(homes.publish(T, image(n), view(n), 0).is_err());
        }
        assert_eq!(homes.publish(T, image(9), view(9), 0), Err(home_refusal::NOT_GUEST), "no upload at all");
        assert_eq!(homes.publish(T, image(2), vk::ImageView::null(), 0), Err(home_refusal::NOT_GUEST));
        assert!(homes.ready(&|_| u64::MAX).1.is_empty());
    }

    #[test]
    fn forgetting_or_replacing_withdraws_and_a_lost_device_says_nothing() {
        let homes = ImageHomes::new();
        for n in [10, 11] {
            homes.uploaded(image(n), upload(7, 0));
        }
        homes.tie(7, |_, _| true, |_| Some(4));
        homes.publish(T, image(10), view(10), 0).unwrap();
        homes.publish(T, image(11), view(11), 0).unwrap();
        let mut other = T;
        other[1] ^= 1;
        homes.publish(other, image(10), view(10), 0).unwrap();
        assert_eq!(homes.withdrawn(), 1, "the view's home for other words was replaced");
        assert_eq!(mine(&homes, image(10), 4).iter().map(|h| h.tsharp).collect::<Vec<_>>(), vec![other]);
        homes.forget(image(10));
        assert_eq!(homes.withdrawn(), 2);
        assert!(mine(&homes, image(10), u64::MAX).is_empty() && homes.upload_of(image(10)).is_none());
        assert_eq!(mine(&homes, image(11), 4).len(), 1, "control: another image keeps its home");
        homes.forget(image(12));
        assert_eq!(homes.withdrawn(), 2, "forgetting an image without homes withdraws nothing");
        let q = queues([4, 4]);
        q.done[0].store(4, Ordering::Relaxed);
        assert_eq!(homes.ready_on(&*q).map(|(_, h)| h.len()), Some(1));
        let lost = Arc::new(Queues { recorded: [4, 4], done: [AtomicU64::new(4), AtomicU64::new(4)], lost: true });
        assert_eq!(homes.ready_on(&*lost), None);
    }

    #[test]
    fn the_store_ties_its_upload_at_the_end_of_the_call_and_a_storage_view_withdraws_it() {
        let (base, img, v) = (0x5_1000_0000, image(20), view(20));
        let (mut store, guest) = holding(base, img);
        let q = queues([6, 9]);
        store.set_live_staging(book(q.clone()));
        store.live_caller(1);
        store.note_guest_upload(img, guest, Some(40), true);
        store.publish_image_home(&T, img, v, Ok(0));
        assert!(mine(&LIVE_IMAGES, img, u64::MAX).is_empty(), "the recording call has not ended");
        store.live_caller(0);
        store.publish_image_home(&T, img, v, Ok(0));
        assert!(mine(&LIVE_IMAGES, img, 8).is_empty());
        let home = mine(&LIVE_IMAGES, img, 9);
        assert_eq!(home.len(), 1);
        assert_eq!((home[0].guest, home[0].stamp, home[0].slot, home[0].value), (guest.unwrap(), 40, 1, 9));
        store.image_home_written(img);
        assert!(mine(&LIVE_IMAGES, img, u64::MAX).is_empty() && LIVE_IMAGES.upload_of(img).is_none());
        store.publish_image_home(&T, img, v, Ok(0));
        assert!(mine(&LIVE_IMAGES, img, u64::MAX).is_empty(), "a written image is not published again");
        store.active.surfaces.clear();
    }

    #[test]
    fn no_clock_no_whole_guest_fill_or_no_upload_queue_makes_no_upload() {
        let refused = |why| LIVE_IMAGES.refused().iter().find(|r| r.0 == why).map_or(0, |r| r.1);
        let (base, img) = (0x5_2000_0000, image(30));
        let (mut store, guest) = holding(base, img);
        let before = refused(home_refusal::UNTIED);
        store.note_guest_upload(img, guest, Some(40), true);
        assert!(LIVE_IMAGES.upload_of(img).is_none() && refused(home_refusal::UNTIED) > before, "a replay store has no upload queue");
        store.set_live_staging(book(queues([3, 3])));
        let before = refused(home_refusal::UNSTAMPED);
        store.note_guest_upload(img, guest, None, true);
        assert!(LIVE_IMAGES.upload_of(img).is_none() && refused(home_refusal::UNSTAMPED) > before, "the live arena keeps no content clock");
        let before = refused(home_refusal::NOT_GUEST);
        store.note_guest_upload(img, guest, Some(40), false);
        store.note_guest_upload(img, None, Some(40), true);
        assert!(LIVE_IMAGES.upload_of(img).is_none() && refused(home_refusal::NOT_GUEST) >= before + 2);
        // Control: the same image with every proof is noted.
        store.note_guest_upload(img, guest, Some(40), true);
        assert_eq!(LIVE_IMAGES.upload_of(img).map(|u| (u.guest, u.stamp, u.value)), Some((guest.unwrap(), 40, None)));
        // The image left the store before the call ended: nothing is tied or published.
        store.active.surfaces.clear();
        store.live_caller(0);
        assert!(LIVE_IMAGES.upload_of(img).is_none());
        store.publish_image_home(&T, img, view(30), Ok(0));
        assert!(mine(&LIVE_IMAGES, img, u64::MAX).is_empty());
    }

    /// Another texture at `base` in `store`, image `img` (no device objects).
    fn hold_more(store: &mut NativeImages, base: u64, img: vk::Image) -> Option<(u64, u64)> {
        let layout = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 0, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: Some(64) }, GAME_PIPES).expect("layout");
        let mut e = super::super::alias::tests::entry(base, layout, 1, 1, super::super::Made::Texture);
        e.image = img;
        let range = e.range;
        store.active.surfaces.insert(base, e);
        range
    }

    #[test]
    fn a_line_identity_is_issued_not_its_address() {
        let q = queues([5, 5]);
        let a = book(q.clone());
        let old = book_id(&a);
        drop(a);
        let b = book(q);
        assert!(old != 0 && book_id(&b) != old, "a new line never takes a dropped line's identity");
        let homes = ImageHomes::new();
        homes.uploaded(image(40), upload(old, 0));
        homes.tie(book_id(&b), |_, _| true, |_| Some(5));
        assert_eq!(homes.upload_of(image(40)).map(|u| u.value), Some(None), "the dropped line's upload is not the new line's");
        homes.tie(old, |_, _| true, |_| Some(5));
        assert_eq!(homes.upload_of(image(40)).and_then(|u| u.value), Some(5), "control: its own line ties it");
    }

    #[test]
    fn retired_images_leave_together_and_others_stay() {
        let homes = ImageHomes::new();
        for n in [41, 42, 43] {
            homes.uploaded(image(n), upload(7, 0));
        }
        homes.tie(7, |_, _| true, |_| Some(4));
        for n in [41, 42] {
            homes.publish(T, image(n), view(n), 0).unwrap();
        }
        assert_eq!(homes.withdraw_all([image(41), image(43), image(49)]), 2, "a published or tied upload goes; an image without one is only looked up");
        assert_eq!(homes.withdrawn(), 2);
        assert!(homes.upload_of(image(41)).is_none() && homes.upload_of(image(43)).is_none() && mine(&homes, image(41), u64::MAX).is_empty());
        assert_eq!(mine(&homes, image(42), 4).len(), 1, "control: an image not retired keeps its home");
        assert_eq!((homes.withdraw_all([image(41)]), homes.withdrawn()), (0, 2), "a second withdrawal of the same image counts nothing");
    }

    #[test]
    fn a_prune_keeps_only_held_unwritten_images_of_its_own_line() {
        let homes = ImageHomes::new();
        homes.uploaded_at(0xA000, image(50), upload(7, 0));
        homes.uploaded_at(0xB000, image(51), upload(7, 0));
        homes.uploaded_at(0xC000, image(52), upload(7, 0));
        homes.uploaded_at(0xA000, image(53), upload(8, 0));
        homes.tie(7, |key, _| [0xA000, 0xB000, 0xC000].contains(&key), |_| Some(4));
        homes.tie(8, |key, _| key == 0xA000, |_| Some(4));
        for n in [50, 51, 52, 53] {
            homes.publish(T, image(n), view(n), 0).unwrap();
        }
        let (left, written) = homes.retain_held(7, |key, img| match key {
            0xA000 if img == image(50) => HomeHold::Kept,
            0xB000 => HomeHold::Written,
            _ => HomeHold::Left,
        });
        assert_eq!((left, written, homes.withdrawn()), (1, 1, 2));
        assert_eq!(mine(&homes, image(50), 4).len(), 1, "control: held at its key and unwritten");
        assert!(homes.upload_of(image(51)).is_none() && homes.upload_of(image(52)).is_none());
        assert_eq!(mine(&homes, image(53), 4).len(), 1, "another line's upload is not this prune's");
    }

    #[test]
    fn one_set_of_words_names_one_view_of_an_image() {
        let homes = ImageHomes::new();
        homes.uploaded(image(60), upload(7, 0));
        homes.tie(7, |_, _| true, |_| Some(4));
        homes.publish(T, image(60), view(60), 0).unwrap();
        assert_eq!(homes.publish(T, image(60), view(61), 0), Err(home_refusal::VIEW_KEY), "the same words with another view of the image");
        assert!(mine(&homes, image(60), u64::MAX).is_empty() && homes.withdrawn() == 1, "neither view is a home");
        assert_eq!(homes.publish(T, image(60), view(60), 0), Err(home_refusal::VIEW_KEY), "the words stay barred while the upload lives");
        let mut other = T;
        other[1] ^= 1;
        assert_eq!(homes.publish(other, image(60), view(62), 0), Ok(()), "control: other words of the same image");
        homes.uploaded(image(60), upload(7, 0));
        homes.tie(7, |_, _| true, |_| Some(4));
        assert_eq!(homes.publish(T, image(60), view(60), 0), Ok(()), "a new upload of the handle carries no bar");
    }

    #[test]
    fn a_retired_image_leaves_before_the_next_call_and_the_flip_prunes_moved_or_written_images() {
        let (a, b, c, d) = (0x5_3000_0000u64, 0x5_3100_0000u64, 0x5_3200_0000u64, 0x5_3300_0000u64);
        let (ia, ib, ic, id) = (image(70), image(71), image(72), image(74));
        let (mut store, ga) = holding(a, ia);
        let (gb, gc, gd) = (hold_more(&mut store, b, ib), hold_more(&mut store, c, ic), hold_more(&mut store, d, id));
        store.set_live_staging(book(queues([6, 9])));
        store.live_caller(0);
        for (base, img, g) in [(a, ia, ga), (b, ib, gb), (c, ic, gc), (d, id, gd)] {
            store.note_guest_upload_at(base, img, g, Some(40), true);
        }
        store.live_caller(0);
        let views = [view(70), view(71), view(72)];
        for (img, v) in [ia, ib, ic].into_iter().zip(views) {
            store.publish_image_home(&T, img, v, Ok(0));
        }
        assert!([ia, ib, ic].iter().all(|&i| mine(&LIVE_IMAGES, i, 6).len() == 1));
        // A view whose key takes a part from the call (`tsharp.rs`): counted, never a home.
        let before = LIVE_IMAGES.refused_view_key();
        store.publish_image_home(&T, id, view(74), Err(home_refusal::VIEW_KEY));
        assert!(mine(&LIVE_IMAGES, id, u64::MAX).is_empty() && LIVE_IMAGES.refused_view_key() > before);
        // `bury`: the retired image waits in the retired list; the next call's start withdraws it.
        let e = store.active.surfaces.remove(&a).unwrap();
        store.retirement.doomed.push((e, 0, false));
        store.live_caller(1);
        assert!(LIVE_IMAGES.upload_of(ia).is_none() && mine(&LIVE_IMAGES, ia, u64::MAX).is_empty(), "retired: gone before the call reads");
        assert_eq!(mine(&LIVE_IMAGES, ib, 6).len(), 1, "control: a held image keeps its home over the call");
        // The flip: b was written, c's surface is another image now, d is held and unwritten.
        let written = || LIVE_IMAGES.refused().iter().find(|r| r.0 == home_refusal::WRITTEN).map_or(0, |r| r.1);
        let before = written();
        store.contents.ledger.recorded.insert((b, 0, 0));
        store.active.surfaces.get_mut(&c).unwrap().image = image(73);
        store.prune_image_homes();
        assert!(LIVE_IMAGES.upload_of(ib).is_none() && LIVE_IMAGES.upload_of(ic).is_none() && written() > before);
        assert!(mine(&LIVE_IMAGES, ib, u64::MAX).is_empty() && mine(&LIVE_IMAGES, ic, u64::MAX).is_empty());
        assert_eq!(LIVE_IMAGES.upload_of(id).and_then(|u| u.value), Some(6), "control: held and unwritten stays");
        store.retirement.doomed.clear();
        store.active.surfaces.clear();
    }
}
