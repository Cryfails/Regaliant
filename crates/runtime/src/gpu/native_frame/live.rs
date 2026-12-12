//! M3 slice 1 (live): the replay's seam consumers record into the live queues' command streams.
//!
//! Today a live native reader runs nothing: its dispatches are only counted (`recorded=0`). Here the readback compute
//! (`SeamCompute`) runs live, through the same seam the saved-frame replay uses, with these replaced:
//!
//! * [`LiveArena`] is the seam's [`Arena`] over the game's own memory, in place. `locate` gives a coherent import window
//!   (`Ctx::import_host_coherent`, the alias rule of the old core's `import_once` ported, not called). `read` reads the game's
//!   bytes, with an overlay of the CP words not yet published, and refuses a word a pending GPU write has not published
//!   (`desc_block_gpu_written`): no CPU read of GPU memory decides what to bind. `save_hole` is None.
//! * [`SpineRecorder`] is the seam's [`Recorder`] of one game queue: its command buffer is the queue's open batch
//!   (`Spine::open_cmd_new`), its hazards are the replay's (`issue/barrier.rs`) keyed by guest address, and it never reads
//!   anything back (`live_no_read_back`).
//! * [`LiveDispatch`] and [`LiveDraws`] are the sched.rs adapters with no baton and no read back. A draw is not run in
//!   slice 1: its writes go on the shared unrun book through the draw lane's skip path, named `live_draw_not_run`.
//!
//! Everything is off unless `DS_NATIVE_STORE` names the shader store root (and the native frame is selected): with it unset
//! [`install`] changes nothing and the reader runs as before.
//!
//! Visibility (Vulkan 1.3, synchronization2): a batch ends with a memory dependency to the HOST stage
//! (`submit::device::set_host_barrier`), and a window is only of a host-coherent memory type, so a GPU write is visible
//! to the game's CPU once the completion thread has seen the batch's value. A label the game waits on is written by the
//! CPU after that (`submit/mod.rs`), never before the work it follows.

use super::compute::{At, ComputeSlotSource, CsGpu, DispatchPacket, DispatchSink, GuestRange, SeamCompute, Verdict, refusal};
use super::draw::DrawLane;
use super::effects::{FlipInfo, Host, LiveCp, LiveHost, StreamWords, Words};
use super::imagelife::{BindlessReach, ImageLife, Need, Refuse};
use super::live_draw::{self, RenderLeaf};
use super::live_ring::LiveRings;
use super::lr::count;
use super::issue::arena::{DevRun, DeviceRuns};
use super::issue::barrier::{ClearEvidence, Hazards, Held as DepthPattern, ImageIntent, ImgStep, Initialize, Steps as ImageSteps, Subresources, Unbounded, note_layout, record_step, record_steps};
use super::issue::seam::{Arena, BufRef, CompareFacts, Ctx, DispatchConsumer, DumpFacts, FrameStart, Hole, HoleSink, ImageStore, ImageUse, ImageUses, Io, LiveBook, Recorder, ShaderStore, Span, Surface, Unrun, UnrunBook, Use, hole};
use super::lockstat::{self, Counts, Flight, InCall};
use super::reader::{CommandCtx, CommandHook, Reader};
use super::savefmt::RegSeed;
use super::regs::Regs;
use super::submit::{MAX_QUEUES, Spine, Stop};
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

mod stream_row;

/// Refusal and hole names of the live engine. Stable: the boot's scorer matches them.
pub mod name {
    /// A window of the game's memory can only be imported as a host memory type that is not coherent.
    pub const IMPORT_NOT_COHERENT: &str = "import_not_coherent";
    /// The driver refused to import the window (the error is logged).
    pub const IMPORT_FAILED: &str = "live_import_failed";
    /// More windows than the engine keeps.
    pub const IMPORT_LIMIT: &str = "live_import_limit";
    /// The range is code (executable pages): the GPU never reads it (`importrule`).
    pub const IMPORT_CODE_PAGES: &str = super::super::importrule::IMPORT_CODE_PAGES;
    /// The range crosses from one class of memory (writable, read-only, code) to another: no one buffer holds it (`importrule`).
    pub const IMPORT_MIXED_PROTECTION: &str = super::super::importrule::IMPORT_MIXED_PROTECTION;
    /// The live recorder never reads GPU memory back.
    pub const LIVE_NO_READ_BACK: &str = "live_no_read_back";
    /// A draw: slice 1 does not run draws.
    pub const LIVE_DRAW_NOT_RUN: &str = "live_draw_not_run";
    /// The queue's draw lane could not be made (the device refused its objects): the draw is not run and may have written anywhere.
    pub const LIVE_DRAW_LANE_UNAVAILABLE: &str = "live_draw_lane_unavailable";
    /// The unrun book's unknown writers of an earlier flip were forgotten at this flip (a named gap).
    pub const UNRUN_UNKNOWN_EARLIER_FLIP: &str = "unrun_unknown_earlier_flip";
    /// A descriptor word a pending GPU write covers: the CPU's bytes are not the device's yet, and no CPU read of GPU memory decides what to bind.
    pub const DESC_BLOCK_GPU_WRITTEN: &str = "desc_block_gpu_written";
    /// A hook (the game's CPU read of a GPU result) timed out waiting for the native writer.
    pub const READBACK_WAIT_TIMEOUT: &str = "readback_wait_timeout";
    /// A CP operation behind recorded GPU work could not be put in the stream.
    pub const CP_NOT_RECORDED: &str = "live_cp_not_recorded";
    /// The game's CPU read GPU output whose newest writer was refused or skipped (a word book note no later native write cut), or may have
    /// been (an unknown writer raised since the last flip): the read is a STOP and the game is handed no value.
    pub const CPU_READ_OF_UNRUN_OUTPUT: &str = "cpu_read_of_unrun_output";
    /// The detail `cpu_read_of_unrun_output` carries when the writer is an unknown one.
    pub const UNKNOWN_WRITER: &str = "unknown_writer";
    /// A hook's catch-up did not finish: a queue's reader had not taken every submission the game made before the read, within `gpu_stall`.
    pub const READBACK_READER_BEHIND: &str = "readback_reader_behind";
    /// A STOP's chain ended at a reader of a surface or range whose writer the live host never booked (no refused or skipped command
    /// is known to have fetched the surface for writing, or the book dropped it): a named gap, with the surface base.
    pub const WRITER_UNBOOKED: &str = "writer_unbooked";
    /// A STOP's chain ended at a writer that left the refused-command ring (the ring keeps the newest `RING_CAP`).
    pub const WRITER_EVICTED: &str = "writer_evicted";
    /// A STOP's chain ended at a surface whose booked writer was replaced by a later command's (the book keeps the newest per surface).
    pub const WRITER_OVERWRITTEN: &str = "writer_overwritten";
    /// A STOP's chain ended at a refused reader that names no writer (nothing the books hold covers what it read).
    pub const WRITER_UNLINKED: &str = "writer_unlinked";
    /// A STOP's chain came back to a command it had already named.
    pub const WRITER_CYCLE: &str = "writer_cycle";
    /// A STOP's chain was cut at `MAX_CHAIN` steps.
    pub const WRITER_CHAIN_LIMIT: &str = "writer_chain_limit";
}

/// The shader store root (`DS_NATIVE_STORE`): live consumers are installed only when it is set to a non-empty value.
pub fn store_path_from(value: Option<&str>) -> Option<PathBuf> {
    value.map(str::trim).filter(|v| !v.is_empty()).map(PathBuf::from)
}

// ---------------------------------------------------------------------------------------------
// Pending GPU writes and unpublished CP words
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct GpuWrite {
    start: u64,
    end: u64,
    slot: usize,
    /// The batch value the write completes at; it is pending until the queue's done count passes it.
    value: u64,
    seq: u64,
}

#[derive(Clone, Copy, Debug)]
struct CpWord {
    value: u32,
    slot: usize,
    /// The batch whose completion publishes the word to memory.
    batch: u64,
    seq: u64,
}

/// What the arena knows of guest memory that the game's bytes do not show yet: the ranges recorded GPU work will write
/// (the write table: range to queue slot and batch value, dropped when the queue's done count passes the value) and the CP
/// words (WRITE_DATA and the like) whose completion effect has not run (the overlay).
#[derive(Default, Debug)]
pub struct Mem {
    seq: u64,
    gpu: Vec<GpuWrite>,
    /// The writes that name no range (`note_gpu_arena`): each covers the whole arena, one entry for each (queue, batch). Kept apart so a
    /// repeat in a batch is found without a scan of `gpu`; every query below sees both tables.
    wide: Vec<GpuWrite>,
    cp: BTreeMap<u64, CpWord>,
    /// Every range recorded device work wrote, kept after the batch is done (never pruned, sorted, disjoint, merged): ALIAS-07c. A pending write
    /// (`gpu`) is dropped once its batch is done, and Vulkan "Host Access" (`VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`) then shows the device's bytes to
    /// the CPU, so a later CPU read of the range would be a read of GPU-written memory: `Arena::device_wrote` asks this record, and a read that
    /// decides what a draw covers refuses a range in it (`cover_vs_load_device_wrote`).
    device: Vec<(u64, u64)>,
    /// A write that named no range happened (`note_gpu_arena`), or `device` overflowed [`DEVICE_WROTE_CAP`]: every range counts as device-written.
    device_wide: bool,
    /// How many times `device` overflowed (each one made `device_wide` true), for the named line.
    device_overflow: u64,
}

/// The most ranges `Mem::device` holds. Past it the record collapses to "any word" (`device_wide`, counted in `device_overflow`): never a silent
/// drop, never a range forgotten.
pub const DEVICE_WROTE_CAP: usize = 4096;

impl Mem {
    /// Recorded GPU work (queue `slot`, batch `value`) will write `r`.
    pub fn note_gpu(&mut self, r: GuestRange, slot: usize, value: u64) {
        if r.len == 0 {
            return;
        }
        self.seq += 1;
        let (start, end) = (r.base, r.base.saturating_add(r.len));
        self.note_device_range(start, end);
        // (The same range of the same batch again keeps one entry, newest.)
        if let Some(w) = self.gpu.iter_mut().rev().take(8).find(|w| w.slot == slot && w.value == value && w.start == start && w.end == end) {
            w.seq = self.seq;
            return;
        }
        self.gpu.push(GpuWrite { start, end, slot, value, seq: self.seq });
    }

    /// Recorded GPU work (queue `slot`, batch `value`) may write any word of the arena (a store through an address no range names,
    /// `Recorder::write_unbounded` with `follow`). Vulkan, "Host Access" (`vkMapMemory`, `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`): the host
    /// sees a device write only after the work that made it has completed (the fence or timeline value), and the write names no range, so
    /// every word is pending until the batch's value passes: a read of any word is refused (`apply`), a hook waits for the batch (`writers`).
    /// One entry for each (queue, batch): a repeat in the batch only moves its stamp (a CP word noted after it still answers its own word).
    pub fn note_gpu_arena(&mut self, slot: usize, value: u64) {
        self.seq += 1;
        self.device_wide = true;
        if let Some(w) = self.wide.iter_mut().find(|w| w.slot == slot && w.value == value) {
            w.seq = self.seq;
            return;
        }
        self.wide.push(GpuWrite { start: 0, end: u64::MAX, slot, value, seq: self.seq });
    }

    /// Adds `start..end` to the device-written record (merging neighbours); past [`DEVICE_WROTE_CAP`] ranges the record becomes "any word".
    fn note_device_range(&mut self, start: u64, end: u64) {
        if self.device_wide || start >= end {
            return;
        }
        let at = self.device.partition_point(|&(_, e)| e < start);
        let (mut lo, mut hi) = (start, end);
        let mut last = at;
        while last < self.device.len() && self.device[last].0 <= hi {
            lo = lo.min(self.device[last].0);
            hi = hi.max(self.device[last].1);
            last += 1;
        }
        self.device.splice(at..last, [(lo, hi)]);
        if self.device.len() > DEVICE_WROTE_CAP {
            self.device.clear();
            self.device_wide = true;
            self.device_overflow += 1;
        }
    }

    /// Whether recorded device work ever wrote a word of `start..end` (a write that named no range counts for every range).
    pub fn device_wrote(&self, start: u64, end: u64) -> bool {
        if self.device_wide {
            return true;
        }
        let at = self.device.partition_point(|&(_, e)| e <= start);
        self.device.get(at).is_some_and(|&(s, _)| s < end)
    }

    /// Every pending GPU write, ranged and arena-wide.
    fn writes(&self) -> impl Iterator<Item = &GpuWrite> {
        self.gpu.iter().chain(self.wide.iter())
    }

    /// CP words (address, value) that reach memory when batch `batch` of queue `slot` is done, in program order.
    pub fn note_cp(&mut self, words: &[(u64, u32)], slot: usize, batch: u64) {
        for &(addr, value) in words {
            self.seq += 1;
            self.cp.insert(addr & !3, CpWord { value, slot, batch, seq: self.seq });
        }
    }

    /// Drops what the queues have finished: `done(slot)` is the newest batch whose effects are published.
    pub fn prune(&mut self, done: &dyn Fn(usize) -> u64) {
        if !self.gpu.is_empty() {
            self.gpu.retain(|w| done(w.slot) < w.value);
        }
        if !self.wide.is_empty() {
            self.wide.retain(|w| done(w.slot) < w.value);
        }
        if !self.cp.is_empty() {
            self.cp.retain(|_, w| done(w.slot) < w.batch);
        }
    }

    pub fn gpu_overlaps(&self, start: u64, end: u64) -> bool {
        self.writes().any(|w| w.start < end && start < w.end)
    }

    /// The newest pending write of each queue that meets [start, end): (slot, batch value).
    pub fn writers(&self, start: u64, end: u64) -> Vec<(usize, u64)> {
        let mut out: Vec<(usize, u64)> = Vec::new();
        for w in self.writes().filter(|w| w.start < end && start < w.end) {
            match out.iter_mut().find(|(s, _)| *s == w.slot) {
                Some(e) => e.1 = e.1.max(w.value),
                None => out.push((w.slot, w.value)),
            }
        }
        out
    }

    pub fn pending(&self) -> (usize, usize) {
        (self.gpu.len() + self.wide.len(), self.cp.len())
    }

    /// `out` holds the game's bytes of `r`: puts the unpublished CP words over them, and refuses (`desc_block_gpu_written`)
    /// a dword a pending GPU write covers that no newer CP word answers.
    pub fn apply(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let (s, e) = (r.base, r.base.saturating_add(r.len));
        let gw: Vec<&GpuWrite> = self.writes().filter(|w| w.start < e && s < w.end).collect();
        let gseq = |a: u64| gw.iter().filter(|w| w.start < a + 4 && a < w.end).map(|w| w.seq).max();
        let put = |a: u64, c: &CpWord, out: &mut [u8]| {
            for (k, b) in c.value.to_le_bytes().into_iter().enumerate() {
                let at = a + k as u64;
                if at >= s && at < e {
                    out[(at - s) as usize] = b;
                }
            }
        };
        let mut answered: BTreeSet<u64> = BTreeSet::new();
        for (&a, c) in self.cp.range(s & !3..e) {
            if gseq(a).is_none_or(|g| c.seq > g) {
                put(a, c, out);
                answered.insert(a);
            }
        }
        for w in &gw {
            let (lo, hi) = (w.start.max(s) & !3, w.end.min(e));
            let mut a = lo;
            while a < hi {
                if !answered.contains(&a) && gseq(a).is_some() {
                    return Err(name::DESC_BLOCK_GPU_WRITTEN);
                }
                a += 4;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The arena
// ---------------------------------------------------------------------------------------------

/// How far each queue's published work has come: the write table drops an entry once its queue's count passes it.
pub trait Progress: Send + Sync {
    fn done(&self, slot: usize) -> u64;
}

impl Progress for Spine {
    fn done(&self, slot: usize) -> u64 {
        self.done_value(slot)
    }
}

/// Device windows over the game's memory.
pub trait Windows: Send + Sync {
    /// A window that holds the whole range: its buffer and the range's offset in it (named refusal otherwise).
    fn window(&self, r: GuestRange) -> Result<BufRef, &'static str>;
    fn buffer_size(&self, _buffer: vk::Buffer) -> Option<u64> { None }
    /// The guest address of byte 0 of a buffer this has handed out.
    fn guest_of(&self, buffer: vk::Buffer) -> Option<u64>;
    /// Where guest memory lies on the device, as the run table the descriptor resolver kernel searches (`resolve.rs`): every window of
    /// the game's own pages imported in place, as sorted, disjoint pieces with the device address of each piece's start; a version that
    /// changes with the table. None: windows that have no device addresses (the table is then not offered and a command that needs the
    /// resolver is refused by name, `desc_gpu_resolver_no_ring`).
    fn device_runs(&self) -> Option<DeviceRuns> {
        None
    }
    /// The gfx flip ended epoch `cur - 1`: `cur` is the epoch recorded from now on and `complete` the newest epoch every queue has
    /// finished (`Epochs`); `lost`: the session stopped (nothing may be freed after it). Windows no incomplete epoch used may be dropped
    /// and freed here (`winhost`). Nothing for a host without a lifecycle.
    fn end_epoch(&self, _cur: u64, _complete: Option<u64>, _lost: bool) {}
}

/// The run table of windows given as (start, end, device address of start), in any order: sorted by start, a window that overlaps an
/// earlier one is cut to the part past it (the same bytes are the same memory, so the earlier window's piece answers them), a window
/// wholly inside an earlier one is dropped, and touching windows stay separate pieces (a range that straddles two is not in one buffer).
fn run_table(mut wins: Vec<(u64, u64, u64)>) -> Vec<DevRun> {
    wins.sort_unstable_by_key(|w| (w.0, std::cmp::Reverse(w.1)));
    let mut out: Vec<DevRun> = Vec::with_capacity(wins.len());
    let mut top = 0u64;
    for (start, end, dev) in wins {
        if end <= start || end <= top {
            continue;
        }
        let from = start.max(top);
        out.push(DevRun { start: from, end, dev: dev + (from - start) });
        top = end;
    }
    out
}

/// The seam's arena over the game's memory in place (see the module's text).
pub struct LiveArena {
    host: Arc<dyn Host>,
    win: Arc<dyn Windows>,
    progress: Arc<dyn Progress>,
    pub(crate) mem: Mutex<Mem>,
    /// The engine's images across queues (`imagelife`): which are made, their home layout, which queue used them last.
    life: Arc<ImageLife>,
    /// What the unrun book says of a word, for the waits and the CPU hooks (leaf lock; never read under the book lock). Shared with
    /// `LiveShared`, which feeds it.
    pub(crate) words: Arc<super::wordbook::WordBook>,
    /// Native writes recorded since the last `feed` (guest ranges), kept only while the word book holds a note: the call that fed the book
    /// cuts the notes they cover (`WordBook::cut_written`). Leaf lock.
    fresh: Mutex<Vec<(u64, u64)>>,
    fresh_any: std::sync::atomic::AtomicBool,
    /// The one range a hook keeps a cached verdict for (`watch`).
    watched: Watch,
    /// GPU reads refused as `gpu_read_of_pending_cp_effect` (`QueueArena::locate`) since the last `take_cp_effect_reads`.
    cp_effect_reads: AtomicU64,
    /// The same, over the process's life (the NFRAME LIVE row).
    cp_effect_reads_total: AtomicU64,
}

/// A range whose native writes are counted for a cached hook verdict: `seq` is even while the range is stable and grows by 2 with every native
/// write that meets it; a change of the range makes it odd while it is made and even after. A verdict made at one value of `seq` holds only
/// while `seq` is that value.
#[derive(Default)]
struct Watch {
    reg: Mutex<()>,
    seq: AtomicU64,
    start: AtomicU64,
    len: AtomicU64,
}

impl LiveArena {
    pub fn new(host: Arc<dyn Host>, win: Arc<dyn Windows>, progress: Arc<dyn Progress>) -> LiveArena {
        // (`DS_HEAP_PROBE`: the probe reads each queue's finished value when it names a frame-done word's write; nothing when off.)
        if crate::heapprobe::on() {
            let p = progress.clone();
            crate::heapprobe::set_progress(Box::new(move |s| p.done(s)));
        }
        LiveArena {
            host,
            win,
            progress,
            mem: Mutex::new(Mem::default()),
            life: Arc::new(ImageLife::new()),
            words: Arc::new(Default::default()),
            fresh: Mutex::new(Vec::new()),
            fresh_any: std::sync::atomic::AtomicBool::new(false),
            watched: Watch::default(),
            cp_effect_reads: AtomicU64::new(0),
            cp_effect_reads_total: AtomicU64::new(0),
        }
    }

    /// A GPU read was refused as `gpu_read_of_pending_cp_effect`.
    fn note_cp_effect_read(&self) {
        self.cp_effect_reads.fetch_add(1, Ordering::Relaxed);
        self.cp_effect_reads_total.fetch_add(1, Ordering::Relaxed);
    }

    /// The refusals not yet named in a skip list (`LiveCp::end_submission`).
    pub fn take_cp_effect_reads(&self) -> u64 {
        self.cp_effect_reads.swap(0, Ordering::AcqRel)
    }

    /// Watches `[start, start + len)` for the cached verdict of a hook and returns the watch's sequence (even): while it stays the
    /// value returned, no native write was recorded over the range since. Asking again for the same range costs three loads; another
    /// range takes the watch over (a lock, and the sequence changes, so a verdict of the earlier range is no longer held).
    pub fn watch(&self, start: u64, len: u64) -> u64 {
        let w = &self.watched;
        let s = w.seq.load(Ordering::Acquire);
        if s & 1 == 0 && w.start.load(Ordering::Relaxed) == start && w.len.load(Ordering::Relaxed) == len && len != 0 {
            return s;
        }
        let _g = w.reg.lock();
        w.seq.fetch_add(1, Ordering::AcqRel);
        w.start.store(start, Ordering::Relaxed);
        w.len.store(len, Ordering::Relaxed);
        w.seq.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// The watch's sequence now (see `watch`).
    pub fn watch_seq(&self) -> u64 {
        self.watched.seq.load(Ordering::Acquire)
    }

    /// Native work wrote `[start, end)`: counted for the watched range's verdict, and kept for the next `feed` while a note could be cut by
    /// it (one load of the word book's flag otherwise).
    fn note_native(&self, start: u64, end: u64) {
        let (ws, wl) = (self.watched.start.load(Ordering::Relaxed), self.watched.len.load(Ordering::Relaxed));
        if wl != 0 && start < ws.saturating_add(wl) && ws < end {
            self.watched.seq.fetch_add(2, Ordering::AcqRel);
        }
        if self.words.has_notes() {
            let mut f = self.fresh.lock();
            f.push((start, end));
            self.fresh_any.store(true, Ordering::Release);
        }
    }

    /// The native writes since the last take (nothing, with no lock, when there are none).
    fn take_fresh(&self) -> Vec<(u64, u64)> {
        if !self.fresh_any.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut f = self.fresh.lock();
        self.fresh_any.store(false, Ordering::Release);
        std::mem::take(&mut *f)
    }

    /// The engine's images across queues.
    pub fn life(&self) -> &ImageLife {
        &self.life
    }

    /// The same, shared (the image store buries replaced images in it).
    pub fn life_arc(&self) -> Arc<ImageLife> {
        self.life.clone()
    }

    fn pruned(&self) -> parking_lot::MutexGuard<'_, Mem> {
        let mut m = self.mem.lock();
        m.prune(&|s| self.progress.done(s));
        m
    }

    /// The guest range a window buffer range is.
    pub fn guest_range(&self, b: &BufRef) -> Option<GuestRange> {
        self.win.guest_of(b.buffer).map(|g| GuestRange { base: g + b.offset, len: b.len })
    }

    /// Recorded work (queue `slot`, batch `value`) writes the guest range `b` names.
    pub fn note_gpu_write(&self, b: &BufRef, slot: usize, value: u64, kind: u8) {
        if let Some(r) = self.guest_range(b) {
            // (`DS_HEAP_PROBE`: a relaxed flag read when off.)
            crate::heapprobe::gpu_write(r.base, r.base.saturating_add(r.len), slot, kind, value);
            self.mem.lock().note_gpu(r, slot, value);
            self.note_native(r.base, r.base.saturating_add(r.len));
            // (The game side learns the range, to name pages: an empty call for the game's host.)
            self.host.device_wrote(r.base, r.base.saturating_add(r.len));
        }
    }

    /// Recorded work or a booked command may have written guest memory anywhere (the game side names every page it could hold).
    pub fn device_wrote_unknown(&self) {
        self.host.device_wrote_unknown();
    }

    /// Recorded work (queue `slot`, batch `value`) may write any word of the arena (`Mem::note_gpu_arena`). Cost: one lock of the write
    /// table and a scan of its arena-wide entries (one for each open batch of each queue). Counted for the watched range's verdict (a
    /// cached `NoWriter` no longer holds), but not kept for the word book: a write that names no range proves no unrun note's word
    /// replaced, so no note is cut by it.
    pub fn note_gpu_arena(&self, slot: usize, value: u64) {
        self.mem.lock().note_gpu_arena(slot, value);
        if self.watched.len.load(Ordering::Relaxed) != 0 {
            self.watched.seq.fetch_add(2, Ordering::AcqRel);
        }
    }

    /// (Pending GPU writes, unpublished CP words), after dropping what the queues have finished.
    pub fn pending(&self) -> (usize, usize) {
        self.pruned().pending()
    }

    pub fn note_cp_words(&self, words: &[(u64, u32)], slot: usize, batch: u64) {
        // (`DS_HEAP_PROBE`: a relaxed flag read when off.)
        crate::heapprobe::cp_words(words, slot, batch);
        self.mem.lock().note_cp(words, slot, batch);
        // (Words that touch are one range for the game side: one call, empty for the game's host.)
        let mut run: Option<(u64, u64)> = None;
        for &(addr, _) in words {
            self.note_native(addr & !3, (addr & !3) + 4);
            let (s, e) = (addr & !3, (addr & !3) + 4);
            match run {
                Some((rs, re)) if s <= re && s >= rs => run = Some((rs, re.max(e))),
                Some((rs, re)) => {
                    self.host.device_wrote(rs, re);
                    run = Some((s, e));
                }
                None => run = Some((s, e)),
            }
        }
        if let Some((rs, re)) = run {
            self.host.device_wrote(rs, re);
        }
    }

    /// The pending writers of a range: (queue slot, batch value).
    pub fn writers(&self, r: GuestRange) -> Vec<(usize, u64)> {
        self.pruned().writers(r.base, r.base.saturating_add(r.len))
    }

    fn host_bytes(&self, r: GuestRange, out: &mut [u8]) {
        let (first, last) = (r.base & !3, (r.base + r.len + 3) & !3);
        if r.base % 4 == 0 && r.len % 4 == 0 {
            if let Some(w) = self.host.view(r.base, r.len / 4) {
                for i in 0..w.len() {
                    out[4 * i..4 * i + 4].copy_from_slice(&w.get(i).to_le_bytes());
                }
                return;
            }
        }
        let mut a = first;
        while a < last {
            let word = self.host.rd32(a).to_le_bytes();
            for (k, b) in word.into_iter().enumerate() {
                let at = a + k as u64;
                if at >= r.base && at < r.base + r.len {
                    out[(at - r.base) as usize] = b;
                }
            }
            a += 4;
        }
    }
}

impl Arena for LiveArena {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        if r.len == 0 || r.base.checked_add(r.len).is_none() || !self.host.mapped(r.base, r.len) {
            return Err(hole::ARENA_GAP);
        }
        self.win.window(r)
    }

    fn buffer_ends_at(&self, range: GuestRange, placed: BufRef) -> bool {
        self.win.buffer_size(placed.buffer).is_some_and(|size| placed.offset.checked_add(range.len) == Some(size))
    }

    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if out.len() as u64 != r.len {
            return Err("arena_read_length");
        }
        if r.len == 0 {
            return Ok(());
        }
        if !self.host.mapped(r.base, r.len) {
            return Err(hole::ARENA_GAP);
        }
        {
            // Refused before the game's bytes are touched when a pending GPU write covers a dword nothing newer answers.
            let m = self.pruned();
            self.host_bytes(r, out);
            m.apply(r, out)?;
        }
        Ok(())
    }

    // The save's frame-start facts (refusal-only): the game's host has none (`LiveHost`: None, false); a no-game run's host answers them
    // from the save (`lr::host::ReplayHost`). One host call each, where the arena already asked; no other answer of the arena changes.
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.host.save_hole(r)
    }

    fn save_hole_at(&self, base: u64) -> Option<&str> {
        self.host.save_hole_at(base)
    }

    fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&str> {
        self.host.save_hole_besides(r, kind)
    }

    fn gpu_image_from(&self, base: u64) -> Option<u64> {
        self.host.gpu_image_from(base)
    }

    /// The host's map table (`LiveHost`: the kernel's live table; `ReplayHost`: the save's).
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.host.pointer_extent(base, write)
    }

    fn non_resident(&self, r: GuestRange) -> bool {
        self.host.non_resident(r)
    }

    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        self.host.non_resident_spans(r)
    }

    fn prt_region(&self, r: GuestRange) -> bool {
        self.host.prt_region(r)
    }

    fn gpu_written(&self, r: GuestRange) -> bool {
        self.pruned().gpu_overlaps(r.base, r.base.saturating_add(r.len))
    }

    /// ALIAS-07c: recorded device work wrote a word of `r` at any time since the arena was made, finished or not (`Mem::device`). Cost: one lock
    /// and one binary search.
    fn device_wrote(&self, r: GuestRange) -> bool {
        self.mem.lock().device_wrote(r.base, r.base.saturating_add(r.len))
    }

    /// The device run table of the game's windows: what a descriptor chain a shader wrote is followed through on the device
    /// (`resolve.rs`). Without it a draw or dispatch whose descriptors or arguments a shader wrote is refused (`desc_gpu_resolver_no_ring`).
    fn device_runs(&self) -> Option<DeviceRuns> {
        self.win.device_runs()
    }
}

/// The arena as one queue's GPU readers see it (what a draw or dispatch of the queue is given): [`LiveArena`], with one rule added to
/// `locate`: a range that a CPU effect pending in any queue (a RELEASE_MEM label or stamp, a deferred word) will write, and that
/// this queue's recorded work is not ordered after, is refused by name (`gpu_read_of_pending_cp_effect`, `submit/pending.rs`).
/// A binding is a window the GPU may read, so one the shader also writes is refused the same. The CP's own stream writes
/// (`LiveQueue::locate`) do not pass through here. Cost per range: one relaxed load when no CPU effect is pending (see
/// `Spine::gpu_read_hits_cp_effect`).
pub struct QueueArena<'a> {
    inner: &'a LiveArena,
    spine: &'a Spine,
    slot: usize,
}

impl<'a> QueueArena<'a> {
    pub fn new(inner: &'a LiveArena, spine: &'a Spine, slot: usize) -> QueueArena<'a> {
        QueueArena { inner, spine, slot }
    }
}

impl Arena for QueueArena<'_> {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        if let Some(end) = r.base.checked_add(r.len) {
            if self.spine.gpu_read_hits_cp_effect(self.slot, r.base, end) {
                self.inner.note_cp_effect_read();
                return Err(super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT);
            }
        }
        self.inner.locate(r)
    }

    fn buffer_ends_at(&self, range: GuestRange, placed: BufRef) -> bool {
        self.inner.buffer_ends_at(range, placed)
    }

    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.inner.read(r, out)
    }

    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.inner.save_hole(r)
    }

    fn non_resident(&self, r: GuestRange) -> bool {
        self.inner.non_resident(r)
    }

    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        self.inner.non_resident_spans(r)
    }

    fn prt_region(&self, r: GuestRange) -> bool {
        self.inner.prt_region(r)
    }

    fn gpu_written(&self, r: GuestRange) -> bool {
        self.inner.gpu_written(r)
    }

    fn device_wrote(&self, r: GuestRange) -> bool {
        Arena::device_wrote(self.inner, r)
    }

    fn device_runs(&self) -> Option<DeviceRuns> {
        self.inner.device_runs()
    }

    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.inner.pointer_extent(base, write)
    }
}

// ---------------------------------------------------------------------------------------------
// The recorder
// ---------------------------------------------------------------------------------------------

/// The device calls a recorder makes into a command buffer (a fake in the tests).
pub trait CmdOps: Send + Sync {
    /// Whether the command pool for this slot was made from a graphics-capable family.
    fn graphics_queue(&self, _slot: usize) -> bool { true }

    /// Every earlier write to every later read and write (a new command buffer's first command, and a hazard).
    fn barrier_all(&self, cb: vk::CommandBuffer);
    /// Before a CP operation executes: every earlier command has completed and its writes are available to the transfer
    /// and to the host, so a CP write that is a label cannot be seen by the game ahead of the work it follows.
    fn barrier_cp(&self, cb: vk::CommandBuffer);
    /// A batch of queue `slot` begins (`end` false: its first command; it completes at timeline value `value`) or ends (`end` true: its last,
    /// after the images went home; `value` is not used) in `cb`: the engine's GPU timer writes a timestamp (`gputime`). Nothing by default.
    fn gpu_stamp(&self, _slot: usize, _cb: vk::CommandBuffer, _end: bool, _value: u64) {}
    /// A batch of queue `slot` got its command buffer `cb` (whoever opened it, before any command is recorded): the game's GPU stamp
    /// blocks start a new batch here (`gamestamp::begin`). Nothing by default.
    fn batch_begin(&self, _slot: usize, _cb: vk::CommandBuffer) {}
    /// A game GPU stamp of queue `slot` at this place of `cb` (`gamestamp::record`): its booking, or the refusal. None by default.
    fn game_stamp(&self, _slot: usize, _cb: vk::CommandBuffer, _top: bool) -> Result<u64, &'static str> {
        Err(super::gamestamp::name::NOT_MEASURED)
    }
    fn image_barrier(&self, cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, step: ImgStep);
    /// The images a closing batch returns to their home layout (`imagelife`), in one call. Each image is then in its home layout, which
    /// the bindless key table is told (`note_steps`).
    fn images_home(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        for &(image, aspect, step) in images {
            self.image_barrier(cb, image, aspect, step);
        }
        note_steps(images);
    }
    /// Images moved to the layouts a command needs, in one call (the carry after a split batch, the move before a command through a
    /// descriptor a shader wrote): the same call as [`CmdOps::images_home`].
    fn images_move(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        self.images_home(cb, images);
    }
    fn update_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, data: &[u8]);
    fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, src_offset: u64, dst_offset: u64, size: u64);
    fn fill_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64, value: u32);
    /// Whether the LOD_STATS packet's kernel can run on this device (`lodfeed::ready`: the feedback buffer and the pipeline exist). Asked
    /// before anything is recorded. By default there is no device behind the recorder: [`lodfeed::name::UNAVAILABLE`].
    fn lod_ready(&self) -> Result<(), &'static str> {
        Err(super::lodfeed::name::UNAVAILABLE)
    }
    /// Records the LOD_STATS packet's kernel into `cb` (`lodfeed::record`). The device work goes through the recorder's ops, like every
    /// other command of the batch, so a recorder over a fake device (the tests) never hands its made-up command buffer to the process's
    /// real device. Cost: the same as `lodfeed::record` (two barriers, a bind, push constants and a 1x1x1 dispatch per packet).
    fn lod_record(&self, _cb: vk::CommandBuffer, _dst: &BufRef, _plan: &super::lodfeed::PacketPlan, _ring: u64, _detail: u32) -> Result<(), &'static str> {
        Err(super::lodfeed::name::UNAVAILABLE)
    }
}

/// The images in `steps` are now in the layout each step ends in: told to the bindless key table (`layout_ok` of their entries), as
/// the replay recorder tells it at every layout change (`issue/barrier.rs`). Cost: one lock of the layout book per image.
fn note_steps(steps: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
    for &(image, _, s) in steps {
        note_layout(image, s.new);
    }
}

/// [`CmdOps`] on the process's Vulkan device.
pub struct VkOps;

impl CmdOps for VkOps {
    fn lod_ready(&self) -> Result<(), &'static str> {
        super::lodfeed::ready()
    }

    fn lod_record(&self, cb: vk::CommandBuffer, dst: &BufRef, plan: &super::lodfeed::PacketPlan, ring: u64, detail: u32) -> Result<(), &'static str> {
        super::lodfeed::record(cb, dst, plan, ring, detail)
    }

    fn graphics_queue(&self, slot: usize) -> bool {
        let ctx = crate::gpu::vk::ctx();
        super::submit::family::graphics_for_slot(&ctx.queue_family_properties, slot, ctx.queue_family, ctx.compute.as_ref().map(|queue| queue.family))
    }

    fn gpu_stamp(&self, slot: usize, cb: vk::CommandBuffer, end: bool, value: u64) {
        super::gputime::stamp(slot, cb, end, value);
    }

    fn batch_begin(&self, slot: usize, cb: vk::CommandBuffer) {
        super::gamestamp::begin(slot, cb);
    }

    fn game_stamp(&self, slot: usize, cb: vk::CommandBuffer, top: bool) -> Result<u64, &'static str> {
        super::gamestamp::record(slot, cb, top)
    }

    fn barrier_all(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe { crate::gpu::vk::ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    }

    fn barrier_cp(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE)];
        unsafe { crate::gpu::vk::ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    }

    fn image_barrier(&self, cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, s: ImgStep) {
        record_step(cb, image, aspect, s);
    }

    fn images_home(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        self.images_move(cb, images);
        note_steps(images);
    }

    /// (The recorder that asks for a move tells the key table itself.)
    fn images_move(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        record_steps(cb, images);
    }

    fn update_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, data: &[u8]) {
        update_pieces(offset, data, |at, chunk| unsafe { crate::gpu::vk::ctx().device.cmd_update_buffer(cb, buffer, at, chunk) });
    }

    fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, src_offset: u64, dst_offset: u64, size: u64) {
        unsafe { crate::gpu::vk::ctx().device.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset, dst_offset, size }]) };
    }

    fn fill_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64, value: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_fill_buffer(cb, buffer, offset, size, value) };
    }
}

/// The most bytes one vkCmdUpdateBuffer may carry.
///
/// Vulkan spec, vkCmdUpdateBuffer valid usage: "dataSize must be less than or equal to 65536", "dstOffset must be a multiple of 4",
/// "dataSize must be a multiple of 4" (VUID-vkCmdUpdateBuffer-dataSize-00037, -dstOffset-00036, -dataSize-00038). The recorder refuses an
/// unaligned write before it gets here (`CP_UNALIGNED`), so every piece of a longer write starts and ends on a dword.
const UPDATE_BUFFER_MAX: usize = 65536;

/// A CP write of `data` at `offset` as the pieces vkCmdUpdateBuffer takes: each at most `UPDATE_BUFFER_MAX` bytes, in order, at its own offset.
/// Per write: one call per 64 KiB, no allocation.
fn update_pieces(offset: u64, data: &[u8], mut each: impl FnMut(u64, &[u8])) {
    for (k, chunk) in data.chunks(UPDATE_BUFFER_MAX).enumerate() {
        each(offset + (UPDATE_BUFFER_MAX * k) as u64, chunk);
    }
}

/// The offset and size of a CP op must be dword aligned. Vulkan spec: vkCmdUpdateBuffer "dstOffset must be a multiple of 4" and "dataSize must be
/// a multiple of 4"; vkCmdFillBuffer "dstOffset must be a multiple of 4" and "size must be a multiple of 4" (VUID-vkCmdFillBuffer-dstOffset-00025,
/// -size-00027). vkCmdCopyBuffer has no such valid usage: its dword rule is the engine's own (a CP copy moves dwords), kept as a named refusal.
const CP_UNALIGNED: &str = "cp_unaligned";

/// One game queue's recorder: its command buffer is the queue's open batch.
pub struct SpineRecorder {
    spine: Arc<Spine>,
    slot: usize,
    graphics_queue: bool,
    arena: Arc<LiveArena>,
    ops: Arc<dyn CmdOps>,
    cb: vk::CommandBuffer,
    hazards: Hazards,
    /// The last failure to open a command buffer, taken by `failed`.
    failed: Cell<Option<&'static str>>,
    /// Another number each time a batch's command buffer is begun (`Recorder::recording`: what a bound table is valid for; a pooled
    /// command buffer keeps its handle across batches).
    recording: u64,
    /// The timeline value of the batch this recorder's state is for (0: none yet); another value is a new batch (`begin`).
    batch: u64,
    /// The write epoch (`Recorder::write_epoch`) and what the recorder owes after a read or a write through an address no range names:
    /// the same state and rules as the replay recorder (`issue/barrier.rs`).
    unb: Unbounded,
    /// The gfx queue's rendering-instance leaf (L4). Nothing is recorded inside an instance but its draws: a barrier, a CP operation and a batch's
    /// end end it first (`RenderLeaf::close_if` of this recorder's own command buffer; another queue's recorder never ends it).
    leaf: Arc<RenderLeaf>,
    /// The uses the command being recorded has declared since its last `cmd()` (a command declares its uses, then takes its command
    /// buffer): if a wait for another queue closes the batch between two of them, they are declared again in the new batch (`carry`).
    pending_images: Vec<ImageUse>,
    pending_bufs: Vec<(BufRef, Use, bool, u8)>,
    /// The device offers this queue graphics side batches (`Spine::side_offered`: its family cannot record depth or stencil copies, the main family can).
    side_ok: bool,
    /// How many map-work scopes are open (`side_scope_begin`): a side batch opens only inside one.
    side_scope: u32,
    /// The graphics side batch being recorded (`submit::side`): while it is open every command goes into its command buffer.
    side: Option<OpenSide>,
}

/// A graphics side batch being recorded (`SpineRecorder::open_side`): its command buffer and pool, the batch of the queue it follows, and the uses the
/// command being recorded had declared before it opened (declared again in the batch after it, `carry`).
struct OpenSide {
    cb: vk::CommandBuffer,
    pool: usize,
    after: u64,
    images: Vec<ImageUse>,
    bufs: Vec<(BufRef, Use, bool, u8)>,
}

/// The steps every batch of a game queue starts with, run once by `Spine::open_cmd_batch` whoever opens the batch's command buffer (the live
/// recorder's first command, or a same-queue wait's barrier), under the queue's lock, before anything is recorded in `cb` (`value` is the
/// batch's timeline value):
/// 1. the game's GPU stamp blocks start a new batch (`CmdOps::batch_begin`: a stamp of a later batch never joins an earlier batch's block);
/// 2. the begin barrier (`CmdOps::barrier_all`): Vulkan synchronization2, "the first synchronization scope includes all commands that occur
///    earlier in submission order" than the barrier, so it orders every earlier batch's writes on the queue before this batch's reads and
///    writes (a command buffer boundary is no dependency by itself);
/// 3. the GPU timer's begin stamp (`CmdOps::gpu_stamp`, paired with the end stamp the spine's batch-end hook writes).
fn begin_steps(ops: &dyn CmdOps, slot: usize, cb: vk::CommandBuffer, value: u64) {
    ops.batch_begin(slot, cb);
    ops.barrier_all(cb);
    ops.gpu_stamp(slot, cb, false, value);
}

/// The stop name of a wait that closed a batch while a graphics side batch was being recorded (never expected: the batch after a side batch is empty).
pub const GRAPHICS_SIDE_SPLIT: &str = "graphics_side_split";

/// Most times a carry starts over because a later use of the same command needs another wait (never expected above one or two).
const CARRY_MAX: usize = 64;

impl SpineRecorder {
    pub fn new(spine: Arc<Spine>, slot: usize, arena: Arc<LiveArena>, ops: Box<dyn CmdOps>, leaf: Arc<RenderLeaf>) -> SpineRecorder {
        let ops: Arc<dyn CmdOps> = Arc::from(ops);
        // L3: the queue's images go back to their home layout as each of its batches closes (`imagelife`).
        arena.life().attach(slot, ops.clone());
        let a = arena.clone();
        let l = leaf.clone();
        let o = ops.clone();
        // (The begin steps of every batch, whoever opens its command buffer: the recorder's first command or a same-queue wait's barrier.)
        let ob = ops.clone();
        spine.set_batch_begin(Box::new(move |slot, cmd, value| begin_steps(&*ob, slot, vk::CommandBuffer::from_raw(cmd), value)));
        spine.set_batch_end(Box::new(move |slot, cmd| {
            let cb = vk::CommandBuffer::from_raw(cmd);
            // (L4: an open rendering instance ends first. The barriers that return the images come after it, and so does vkEndCommandBuffer:
            // VUID-vkEndCommandBuffer-commandBuffer-00060, "there must not be an active render pass instance".)
            l.close_if(cb);
            a.life().close_batch(slot, cb);
            // (The GPU timer's end stamp is the batch's last command.)
            o.gpu_stamp(slot, cb, true, 0);
        }));
        let side_ok = spine.side_offered(slot);
        SpineRecorder {
            spine,
            slot,
            graphics_queue: ops.graphics_queue(slot),
            arena,
            ops,
            cb: vk::CommandBuffer::null(),
            hazards: Hazards::default(),
            failed: Cell::new(None),
            recording: 1,
            batch: 0,
            unb: Unbounded::default(),
            leaf,
            pending_images: Vec::new(),
            pending_bufs: Vec::new(),
            side_ok,
            side_scope: 0,
            side: None,
        }
    }

    /// The command buffer the recorder records into now: the graphics side batch's while one is open, else the open batch's.
    #[inline]
    fn current_cb(&self) -> vk::CommandBuffer {
        self.side.as_ref().map_or(self.cb, |s| s.cb)
    }

    /// Ends the rendering instance open in this recorder's command buffer, if there is one (one atomic load when none).
    #[inline]
    pub fn end_rendering(&self) {
        self.leaf.close_if(self.current_cb());
    }

    /// Opens a graphics side batch (`submit::side`): the open batch closes (its end returns the images to their home layout), a command buffer of a
    /// graphics family's pool is taken, and every command from here to `close_side` is recorded into it. The uses the command being recorded had
    /// declared are kept for the batch after it. False (noted for `failed`): the queue could not give one.
    fn open_side(&mut self) -> bool {
        // (L4: an open rendering instance ends before the batch does.)
        self.leaf.close_if(self.cb);
        let after = match self.spine.side_split(self.slot) {
            Ok(v) => v,
            Err(Stop(n)) => {
                self.failed.set(Some(n));
                return false;
            }
        };
        let (raw, pool) = match self.spine.side_cmd(self.slot) {
            Ok(c) => c,
            Err(Stop(n)) => {
                self.failed.set(Some(n));
                return false;
            }
        };
        self.side = Some(OpenSide {
            cb: vk::CommandBuffer::from_raw(raw),
            pool,
            after,
            images: std::mem::take(&mut self.pending_images),
            bufs: std::mem::take(&mut self.pending_bufs),
        });
        self.hazards.reset();
        self.recording += 1;
        true
    }

    /// Ends the graphics side batch: its images go home inside it, it is queued behind the batch it follows and the next batch waits it, and the
    /// uses the command had declared before it are declared again in that next batch (`carry`, the rule of a wait's split).
    fn close_side(&mut self) -> Result<(), &'static str> {
        let Some(open) = self.side.take() else { return Ok(()) };
        self.leaf.close_if(open.cb);
        self.arena.life().close_batch(self.slot, open.cb);
        let queued = self.spine.queue_side(self.slot, vk::Handle::as_raw(open.cb), open.pool, open.after);
        self.hazards.reset();
        self.recording += 1;
        self.pending_images = open.images;
        self.pending_bufs = open.bufs;
        if let Err(Stop(n)) = queued {
            self.pending_images.clear();
            self.pending_bufs.clear();
            self.failed.set(Some(n));
            return Err(n);
        }
        if !self.carry() {
            return Err(self.failed.take().unwrap_or("live_no_command_buffer"));
        }
        Ok(())
    }

    /// The open batch's command buffer. A batch's first use forgets the hazards (the batch began with a memory barrier: `begin_steps`, run by
    /// whoever opened its command buffer). None: the queue could not give one (noted for `failed`).
    fn begin(&mut self) -> Option<vk::CommandBuffer> {
        // A graphics side batch is being recorded: the command goes into it (it sits between two batches of the queue).
        if let Some(open) = &self.side {
            return Some(open.cb);
        }
        match self.spine.open_cmd_batch(self.slot) {
            Ok((raw, value, _)) => {
                self.cb = vk::CommandBuffer::from_raw(raw);
                // (A batch another call began, a same-queue wait's barrier, ran the begin steps already: only this recorder's own state starts over.)
                if value != self.batch {
                    self.batch = value;
                    self.hazards.reset();
                    // (The begin barrier covers both debts: every earlier command of the queue is ordered before the batch.)
                    self.unb.settle();
                    self.recording += 1;
                }
                Some(self.cb)
            }
            Err(Stop(n)) => {
                self.failed.set(Some(n));
                None
            }
        }
    }

    /// The hazard key of a buffer range: guest address for a window (windows of the same memory may overlap, and the
    /// recorder must still see the hazard), buffer and offset for any other buffer.
    fn key(&self, b: &BufRef) -> (u64, u64, u64) {
        match self.arena.guest_range(b) {
            Some(r) => (0, r.base, r.base + r.len),
            None => (b.buffer.as_raw(), b.offset, b.offset + b.len),
        }
    }

    fn use_buffer(&mut self, b: BufRef, u: Use, note_write: bool, kind: u8) -> Option<vk::CommandBuffer> {
        let cb = self.begin()?;
        // Vulkan, "Memory Dependencies": a write is visible to a later access, and a read is ordered before a later write, only through a
        // dependency between them. A command that touched memory by an address no range names (`write_unbounded`, `read_unbounded`)
        // left nothing in the hazard table: one global barrier covers it, before a use of anything after such a write, and before a
        // writing use after such a read (both debts are asked, so each is settled).
        let (after_write, after_read) = (self.unb.take_write(), self.unb.take_read_for(u));
        if after_write || after_read {
            // (L4: a barrier is recorded outside a rendering instance.)
            self.leaf.close_if(cb);
            self.ops.barrier_all(cb);
            self.hazards.reset();
        }
        let (k, s, e) = self.key(&b);
        if self.hazards.note(k, s, e, u) {
            self.leaf.close_if(cb);
            self.ops.barrier_all(cb);
        }
        self.unb.count_use(u);
        // The game's CPU does not see what this writes until the batch is done: the arena refuses the range till then.
        if note_write && matches!(u, Use::Write | Use::TransferDst) {
            self.arena.note_gpu_write(&b, self.slot, self.spine.open_value(self.slot), kind);
        }
        Some(cb)
    }

    /// A game GPU stamp (`LiveCp::stamp`) in the open batch's command buffer. No barrier and no end of a rendering instance: a timestamp
    /// orders itself after the earlier work (vkCmdWriteTimestamp2) and may be written inside an instance (the engine sets no view mask).
    fn cp_stamp(&mut self, top: bool) -> Result<u64, &'static str> {
        let cb = self.begin().ok_or_else(|| self.failed.take().unwrap_or("live_no_command_buffer"))?;
        self.ops.game_stamp(self.slot, cb, top)
    }

    /// Before a CP op: everything earlier has completed (see [`CmdOps::barrier_cp`]); nothing before it is a hazard now.
    fn order_cp(&mut self) -> Result<vk::CommandBuffer, &'static str> {
        let cb = self.begin().ok_or_else(|| self.failed.take().unwrap_or("live_no_command_buffer"))?;
        // (A transfer command and the barrier before it are recorded outside a rendering instance: VUID-vkCmdCopyBuffer-renderpass and siblings.)
        self.leaf.close_if(cb);
        self.ops.barrier_cp(cb);
        self.hazards.reset();
        self.pending_images.clear();
        self.pending_bufs.clear();
        Ok(cb)
    }

    /// The LOD_STATS packet's kernel (`lodfeed::record`): the entries of the game's buffer `dst` from the feedback buffer, which is reset. A shader
    /// write of `dst` as far as the books go (the game's CPU does not see it until the batch is done).
    fn cp_lod_stats(&mut self, dst: BufRef, plan: &super::lodfeed::PacketPlan, ring: u64) -> Result<(), &'static str> {
        if dst.offset % 4 != 0 || dst.len != rdna::translate::lodfeed::GAME_BYTES {
            return Err(CP_UNALIGNED);
        }
        self.ops.lod_ready()?;
        let cb = self.order_cp()?;
        self.use_buffer(dst, Use::Write, true, crate::heapprobe::KIND_FILL);
        self.ops.lod_record(cb, &dst, plan, ring, self.slot as u32)
    }

    /// A consumer call (a command the reader hands the engine) begins: the uses the lists hold are a command's that never took its command
    /// buffer (it was skipped or refused after declaring some), so they are dropped. A command's list is then its own uses and nothing
    /// else, however many it declares, and a carry is exact (one Vec clear per call).
    pub fn begin_call(&mut self) {
        self.pending_images.clear();
        self.pending_bufs.clear();
    }

    /// Records the waits `need` names on the device (no CPU wait), for a use `u` of an image (None: a command through a descriptor a
    /// shader wrote). Ok(true): one of them closed the open batch, so this command's earlier uses have to be declared again
    /// (`carry`). Err: the queue stopped (noted for `failed`).
    fn wait_for(&mut self, need: &[Need], u: Option<Use>) -> Result<bool, ()> {
        let stats = self.arena.life().stats();
        let mut closed = false;
        for n in need {
            match self.spine.gpu_wait(self.slot, n.slot, n.value) {
                Ok(c) => {
                    match u {
                        Some(u) => {
                            stats.cross_waits.fetch_add(1, Ordering::Relaxed);
                            if !n.wrote && !super::issue::barrier::writes(u) {
                                stats.cross_waits_read_after_read.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        None => {
                            stats.unbounded_waits.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if c {
                        stats.batch_splits.fetch_add(1, Ordering::Relaxed);
                        closed = true;
                        if self.side.is_some() {
                            // The batch after a side batch holds nothing while the side is recorded, so a wait cannot close one with work in it.
                            self.failed.set(Some(GRAPHICS_SIDE_SPLIT));
                            return Err(());
                        }
                    }
                }
                Err(Stop(n)) => {
                    self.failed.set(Some(n));
                    return Err(());
                }
            }
        }
        Ok(closed)
    }

    /// The images queue `slot` is still waiting for before a use of `image` (a look: nothing is claimed).
    fn image_needs(&self, image: vk::Image) -> Vec<Need> {
        let (spine, slot) = (&*self.spine, self.slot);
        self.arena.life().needs(slot, image, &|s, v| spine.covered(slot, s, v))
    }

    /// Claims `image` for a use `u` in the open batch (which has its command buffer). Ok: the barrier the use needs before it.
    /// Err: another queue's use is not covered (nothing was claimed: `Refuse::Need`), or the image was replaced by a reshape (`Refuse::Buried`).
    fn claim_image(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use, intent: ImageIntent) -> Result<ImageSteps, Refuse> {
        let (spine, slot) = (&*self.spine, self.slot);
        let step = self.arena.life().enter_steps(slot, image, aspect, u, spine.open_value(slot), &|s, v| spine.covered(slot, s, v), intent)?;
        self.hazards.note_image(u);
        Ok(step)
    }

    /// A wait for another queue closed the batch this command's earlier uses were declared in (each image went home with it, each
    /// buffer's hazard was forgotten): declare them again in the new batch, the images' barriers in one call. If a use needs a wait of
    /// its own the batch closes again and the carry starts over. Cost: nothing without a split; with one, one claim per use the
    /// command had declared.
    fn carry(&mut self) -> bool {
        if self.pending_images.is_empty() && self.pending_bufs.is_empty() {
            return true;
        }
        for _ in 0..CARRY_MAX {
            let Some(cb) = self.begin() else { return false };
            for (b, u, note, kind) in self.pending_bufs.clone() {
                self.use_buffer(b, u, note, kind);
            }
            let mut steps: Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)> = Vec::new();
            let mut again = false;
            for ImageUse { image, aspect, usage, intent } in self.pending_images.clone() {
                match self.claim_image(image, aspect, usage, intent) {
                    Ok(step) => {
                        // (Declared again in the new batch, from home: the key table is told the layout the use needs.)
                        note_layout(image, intent.layout(usage, aspect));
                        step.append(&mut steps, image, aspect);
                    }
                    Err(Refuse::Buried) => return self.refuse_buried(),
                    Err(Refuse::Need(need)) => {
                        // What is claimed so far is recorded before the wait closes the batch (its images then go home from the
                        // layouts recorded here).
                        if !steps.is_empty() {
                            self.leaf.close_if(cb);
                            self.ops.images_move(cb, &steps);
                            steps.clear();
                        }
                        if self.wait_for(&need, Some(usage)).is_err() {
                            return false;
                        }
                        again = true;
                        break;
                    }
                }
            }
            if !again {
                if !steps.is_empty() {
                    self.leaf.close_if(cb);
                    self.ops.images_move(cb, &steps);
                }
                self.arena.life().stats().carried.fetch_add(self.pending_images.len() as u64, Ordering::Relaxed);
                return true;
            }
        }
        self.arena.life().stats().carry_unsettled.fetch_add(1, Ordering::Relaxed);
        self.failed.set(Some(super::imagelife::CARRY_UNSETTLED));
        false
    }

    fn flush_image_steps(&mut self, steps: &mut Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)>) {
        if !steps.is_empty() {
            let cb = self.current_cb();
            self.leaf.close_if(cb);
            self.ops.images_move(cb, steps);
            steps.clear();
        }
    }

    /// One use of an image declared in the open batch: waits for what another queue left uncovered (before the command buffer is
    /// opened, so a wait never closes a batch that holds only the barrier that begins it), claims the image, records the barrier.
    fn declare_image(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use, intent: ImageIntent, mut batch: Option<&mut Vec<(vk::Image, vk::ImageAspectFlags, ImgStep)>>) -> bool {
        for _ in 0..CARRY_MAX {
            let need = self.image_needs(image);
            if !need.is_empty() {
                if let Some(steps) = batch.as_deref_mut() {
                    self.flush_image_steps(steps);
                }
                match self.wait_for(&need, Some(u)) {
                    Ok(true) => {
                        if !self.carry() {
                            return false;
                        }
                    }
                    Ok(false) => {}
                    Err(()) => return false,
                }
                continue;
            }
            let Some(cb) = self.begin() else { return false };
            // A command wrote through a descriptor a shader wrote (it may have written this image), or read memory no range names (a
            // writing use waits for it): one global barrier. Both debts are asked, so each is settled.
            let (after_write, after_read) = (self.unb.take_write(), self.unb.take_read_for(u));
            if after_write || after_read {
                if let Some(steps) = batch.as_deref_mut() {
                    self.flush_image_steps(steps);
                }
                // (L4: a barrier is recorded outside a rendering instance.)
                self.leaf.close_if(cb);
                self.ops.barrier_all(cb);
                self.hazards.reset();
            }
            match self.claim_image(image, aspect, u, intent) {
                Ok(step) => {
                    // The image is in the layout the use needs (a use with no step is in it already): the key table is told, whether or
                    // not a barrier was needed (the first use of an image at its home layout needs none).
                    note_layout(image, intent.layout(u, aspect));
                    if let Some(steps) = batch.as_deref_mut() {
                        step.append(steps, image, aspect);
                        return true;
                    }
                    match step {
                        ImageSteps::None => {}
                        ImageSteps::One(s) => {
                            self.leaf.close_if(cb);
                            self.ops.image_barrier(cb, image, aspect, s);
                        }
                        steps @ ImageSteps::Split(_) => {
                            self.leaf.close_if(cb);
                            let mut list = Vec::new();
                            steps.append(&mut list, image, aspect);
                            self.ops.images_move(cb, &list);
                        }
                    }
                    return true;
                }
                Err(Refuse::Buried) => return self.refuse_buried(),
                // Another queue claimed the image between the look and the claim: wait for it, then ask again.
                Err(Refuse::Need(need)) => {
                    if let Some(steps) = batch.as_deref_mut() {
                        self.flush_image_steps(steps);
                    }
                    match self.wait_for(&need, Some(u)) {
                        Ok(true) => {
                            if !self.carry() {
                                return false;
                            }
                        }
                        Ok(false) => {}
                        Err(()) => return false,
                    }
                }
            }
        }
        self.arena.life().stats().carry_unsettled.fetch_add(1, Ordering::Relaxed);
        self.failed.set(Some(super::imagelife::CARRY_UNSETTLED));
        false
    }

    /// A use of an image a reshape replaced (`ImageLife::bury`): the command is refused by name (the use was counted by the image table).
    fn refuse_buried(&mut self) -> bool {
        self.failed.set(Some(super::imagelife::USED_AFTER_RESHAPE));
        false
    }

    /// The batches of other queues a command through a descriptor a shader wrote is not yet ordered after.
    fn unbounded_needs(&self) -> Vec<Need> {
        let (spine, slot) = (&*self.spine, self.slot);
        self.arena.life().unbounded_needs(slot, &|s, v| spine.covered(slot, s, v))
    }
}

impl Recorder for SpineRecorder {
    fn cmd(&mut self) -> vk::CommandBuffer {
        // The command has declared its uses; what it declares from here is the next command's.
        self.pending_images.clear();
        self.pending_bufs.clear();
        self.begin().unwrap_or_else(vk::CommandBuffer::null)
    }

    fn recording(&self) -> u64 {
        self.recording
    }

    fn graphics_utility_cmd(&mut self) -> vk::CommandBuffer {
        let cmd = self.cmd();
        if cmd != vk::CommandBuffer::null() {
            self.leaf.close_if(cmd);
            self.recording = self.recording.wrapping_add(1);
        }
        cmd
    }

    fn write_epoch(&self) -> u64 {
        self.unb.epoch()
    }

    fn buffer_use(&mut self, b: BufRef, u: Use) {
        let kind = if u == Use::Write { crate::heapprobe::KIND_SHADER } else { crate::heapprobe::KIND_TRANSFER };
        if self.use_buffer(b, u, true, kind).is_some() {
            self.pending_bufs.push((b, u, true, kind));
        }
    }

    fn would_barrier(&self, b: BufRef, u: Use) -> bool {
        // (As the replay recorder answers: a debt for an address no range names ends the instance whatever the range.)
        if self.unb.would(u) {
            return true;
        }
        let (k, s, e) = self.key(&b);
        self.hazards.would(k, s, e, u)
    }

    fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
        // Another queue's newest use of the image that this queue does not yet wait for: this queue's work from here on waits for its
        // batch (a timeline wait in the submit), so the image is in its home layout and its writes are visible when this use runs
        // (`imagelife`). The use is then claimed under the same lock that checked it.
        if !self.declare_image(image, aspect, u, ImageIntent::Preserve, None) {
            return;
        }
        self.pending_images.push(ImageUse::new(image, aspect, u));
    }

    fn image_uses(&mut self, uses: &[ImageUse]) {
        let mut steps = Vec::new();
        for &usage in uses {
            let ImageUse { image, aspect, usage: u, intent } = usage;
            if !self.declare_image(image, aspect, u, intent, Some(&mut steps)) {
                break;
            }
            self.pending_images.push(usage);
        }
        self.flush_image_steps(&mut steps);
    }

    fn graphics_queue(&self) -> bool {
        self.graphics_queue
    }

    /// Whether a copy of `aspect` into an image can be recorded now: on a graphics family's queue always; on any other family's, only when the
    /// aspect is not DEPTH or STENCIL (VUID-vkCmdCopyBufferToImage-commandBuffer-07739) or a graphics side batch is open (`open_side`). Inside a map-work
    /// scope (`side_scope_begin`) a depth or stencil aspect on such a queue opens one, when the device offers them (`Spine::side_offered`).
    fn graphics_for(&mut self, aspect: vk::ImageAspectFlags) -> bool {
        if self.graphics_queue || self.side.is_some() {
            return true;
        }
        if self.side_scope == 0 || !self.side_ok || !aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
            return false;
        }
        self.open_side()
    }

    fn side_scope_begin(&mut self) {
        self.side_scope += 1;
    }

    fn side_scope_end(&mut self) -> Result<(), &'static str> {
        self.side_scope = self.side_scope.saturating_sub(1);
        if self.side_scope == 0 { self.close_side() } else { Ok(()) }
    }

    fn image_initialize(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, init: Initialize) {
        if self.declare_image(image, aspect, Use::TransferDst, ImageIntent::Initialize(init), None) {
            self.pending_images.push(ImageUse::new(image, aspect, Use::TransferDst));
        }
    }

    fn depth_attachment_clear(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
        if self.declare_image(image, aspect, u, ImageIntent::AttachmentClear, None) {
            self.pending_images.push(ImageUse::new(image, aspect, u));
        }
    }

    fn depth_image_created(&mut self, image: vk::Image, range: Subresources, compatible: bool, initial: Option<DepthPattern>) {
        self.arena.life().depth_image_created(image, range, compatible, initial);
    }

    fn depth_image_initial(&self, image: vk::Image) -> Option<DepthPattern> {
        self.arena.life().depth_image_initial(image)
    }

    fn depth_copy_locations_offered(&self, image: vk::Image, caps: crate::gpu::native_pass::direct::device::Capabilities) -> bool {
        self.arena.life().depth_copy_locations_offered(image, caps)
    }

    fn depth_pattern_check(&self, image: vk::Image, range: Subresources, pattern: DepthPattern, evidence: ClearEvidence) -> Result<Option<f32>, &'static str> {
        self.arena.life().depth_pattern_check(image, range, pattern, evidence)
    }

    fn depth_image_cleared(&mut self, image: vk::Image, init: Initialize, depth: Option<f32>) {
        self.arena.life().depth_image_cleared(image, init, depth);
    }

    fn depth_image_rendered(&mut self, image: vk::Image, range: Subresources, pattern: DepthPattern, written: vk::ImageAspectFlags) {
        self.arena.life().depth_image_rendered(image, range, pattern, written);
    }

    fn depth_image_copied(&mut self, src: vk::Image, dst: vk::Image, range: Subresources) {
        self.arena.life().depth_image_copied(src, dst, range);
    }

    /// A command through a descriptor a shader wrote may read or write any image: it waits for every other queue's newest batch that
    /// wrote an image, one global barrier makes this queue's earlier image writes visible, and the images this queue holds in a
    /// layout such a descriptor does not name move to the one it names, in one call (`ImageLife::take_moves`). Vulkan: a write is
    /// visible to a later access only through a memory dependency (the timeline wait across queues, the barrier within one), and an
    /// image must be in the layout its descriptor names at the access.
    fn sync_unbounded_images(&mut self, storage: bool) {
        self.arena.life().stats().unbounded_syncs.fetch_add(1, Ordering::Relaxed);
        let need = self.unbounded_needs();
        if !need.is_empty() {
            match self.wait_for(&need, None) {
                Ok(true) => {
                    if !self.carry() {
                        return;
                    }
                }
                Ok(false) => {}
                Err(()) => return,
            }
        }
        let Some(cb) = self.begin() else { return };
        let moves = self.arena.life().take_moves(self.slot, storage, &BindlessReach);
        let owed = self.unb.take_write();
        if self.hazards.image_sync_owed() || owed || !moves.is_empty() {
            // (L4: a barrier is recorded outside a rendering instance.)
            self.leaf.close_if(cb);
            self.ops.barrier_all(cb);
            self.hazards.reset();
        }
        if !moves.is_empty() {
            self.leaf.close_if(cb);
            self.ops.images_move(cb, &moves);
            note_steps(&moves);
            self.arena.life().stats().unbounded_moves.fetch_add(moves.len() as u64, Ordering::Relaxed);
        }
    }

    fn would_sync_unbounded_images(&self, storage: bool) -> bool {
        self.hazards.image_sync_owed() || self.unb.write_owed() || !self.unbounded_needs().is_empty() || self.arena.life().would_move(self.slot, storage, &BindlessReach)
    }

    /// A write through a descriptor a shader wrote: the command may have written any image, so a later command of another queue
    /// through such a descriptor waits for this batch; and any buffer, so the epoch moves (resolves batched across commands stop at
    /// it) and this queue's next use of anything (a buffer's or an image's, or a command through such a descriptor) starts with a
    /// global barrier (`Unbounded::write_unbounded`: the replay recorder's rule). `follow` (the replay recorder's `all_written`): the CPU
    /// view of every arena word is stale until this batch completes, so the arena's write table gets one arena-wide entry
    /// (`LiveArena::note_gpu_arena`): a CPU read of any word is refused and a hook waits for the batch. Without `follow` (an unknown
    /// writer on the unrun book taints the later reads instead) nothing is booked: the replay's other set, the bytes the device holds that
    /// differ from the save's (`dirty`), has no live counterpart, the windows are the game's own memory in place.
    /// Cost: with `follow` one write-table lock and a scan of the arena-wide entries; without it nothing more than before.
    fn write_unbounded(&mut self, follow: bool) {
        if self.begin().is_none() {
            return;
        }
        let value = self.spine.open_value(self.slot);
        self.arena.life().note_unbounded_write(self.slot, value);
        self.hazards.note_image(Use::Write);
        self.unb.write_unbounded();
        // (A write through a descriptor a shader wrote may reach any image's memory: the game side names every page it could hold.)
        self.arena.device_wrote_unknown();
        if follow {
            self.arena.note_gpu_arena(self.slot, value);
        }
    }

    /// A command just recorded read memory by an address a resolver kernel found, and no range names it: the next writing use of a
    /// buffer or an image starts with one global barrier, so the write cannot overtake the read (`Unbounded::read_unbounded`).
    fn read_unbounded(&mut self) {
        self.unb.read_unbounded();
    }

    fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str> {
        if words.is_empty() {
            return Ok(());
        }
        if dst.offset % 4 != 0 || dst.len != 4 * words.len() as u64 {
            return Err(CP_UNALIGNED);
        }
        let cb = self.order_cp()?;
        // (Not noted as a pending GPU write: the unpublished words are the arena's overlay, which a read answers.)
        let (k, s, e) = self.key(&dst);
        self.hazards.note(k, s, e, Use::TransferDst);
        // A CP write is a write to a buffer: a descriptor resolve batched across it is stale (the replay recorder counts it as a
        // `TransferDst` use does).
        self.unb.count_use(Use::TransferDst);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.ops.update_buffer(cb, dst.buffer, dst.offset, &bytes);
        Ok(())
    }

    fn cp_copy(&mut self, src: BufRef, dst: BufRef) -> Result<(), &'static str> {
        if src.len != dst.len || src.len == 0 {
            return Err("cp_copy_length");
        }
        if src.offset % 4 != 0 || dst.offset % 4 != 0 || src.len % 4 != 0 {
            return Err(CP_UNALIGNED);
        }
        // Two windows over the same memory are two buffers: the guest ranges decide overlap.
        let (a, b) = (self.arena.guest_range(&src), self.arena.guest_range(&dst));
        if let (Some(a), Some(b)) = (a, b) {
            if a.base < b.base + b.len && b.base < a.base + a.len {
                return Err("cp_copy_overlap");
            }
        } else if src.buffer == dst.buffer && src.offset < dst.offset + dst.len && dst.offset < src.offset + src.len {
            return Err("cp_copy_overlap");
        }
        let cb = self.order_cp()?;
        let (k, s, e) = self.key(&src);
        self.hazards.note(k, s, e, Use::TransferSrc);
        self.use_buffer(dst, Use::TransferDst, true, crate::heapprobe::KIND_COPY);
        self.ops.copy_buffer(cb, src.buffer, dst.buffer, src.offset, dst.offset, src.len);
        Ok(())
    }

    fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> {
        if dst.len == 0 {
            return Ok(());
        }
        if dst.offset % 4 != 0 || dst.len % 4 != 0 {
            return Err(CP_UNALIGNED);
        }
        let cb = self.order_cp()?;
        self.use_buffer(dst, Use::TransferDst, true, crate::heapprobe::KIND_FILL);
        self.ops.fill_buffer(cb, dst.buffer, dst.offset, dst.len, value);
        Ok(())
    }

    /// A live engine never submits and waits for a read: what the game's CPU needs of GPU memory is waited for by the hooks
    /// that read it (`wait_for_writers`), and what the consumers need they are refused by name.
    fn read_back(&mut self, _src: BufRef, _out: &mut [u8]) -> Result<(), &'static str> {
        Err(name::LIVE_NO_READ_BACK)
    }

    fn failed(&self) -> Option<&'static str> {
        self.failed.take()
    }
}

// ---------------------------------------------------------------------------------------------
// The SGPR ring
// ---------------------------------------------------------------------------------------------

/// A [`CsGpu`] whose ring can say whether a block fits.
pub trait RingGpu: CsGpu {
    fn fits(&self, bytes: u64) -> bool;
}

impl RingGpu for super::compute::VkGpu {
    fn fits(&self, bytes: u64) -> bool {
        super::compute::VkGpu::fits(self, bytes)
    }
}

/// The dispatch lane's device side in a live engine: the same ring of SGPR blocks, but reused only after the batches that
/// read it are done (the replay starts it over at each frame, which a live engine has none of).
pub struct LiveGpu {
    inner: Box<dyn RingGpu>,
    spine: Arc<Spine>,
    slot: usize,
    wait: Duration,
}

impl LiveGpu {
    pub fn new(inner: Box<dyn RingGpu>, spine: Arc<Spine>, slot: usize) -> LiveGpu {
        let wait = spine.cfg().gpu_stall;
        LiveGpu { inner, spine, slot, wait }
    }
}

impl CsGpu for LiveGpu {
    fn storage_align(&self) -> u64 {
        self.inner.storage_align()
    }

    /// The queue and the batch this dispatch completes at: a LOD_STATS packet of that queue takes what the dispatch notes in its own stream
    /// order; a packet of another queue takes it only once the batch is done (`lodfeed::Interval::take_for`). Two loads.
    fn lod_point(&self) -> Option<(usize, u64)> {
        Some((self.slot, self.spine.open_value(self.slot)))
    }

    fn max_range(&self) -> u64 {
        self.inner.max_range()
    }

    /// The ring wraps only once every batch that may read it is done (Vulkan's own rule for reusing memory a pending
    /// command reads): what the queue holds is submitted and waited for, here, before the dispatch opens its command buffer.
    fn reserve(&mut self, bytes: u64) -> Result<(), &'static str> {
        if self.inner.fits(bytes) {
            return Ok(());
        }
        let last = self.spine.flush(self.slot).map_err(|s| s.0)?;
        if !self.spine.wait_done(self.slot, last, self.wait) {
            return Err(refusal::SGPR_RING_FULL);
        }
        self.inner.reset();
        Ok(())
    }

    fn upload(&mut self, cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
        self.inner.upload(cb, words)
    }

    fn dispatch(&mut self, cb: vk::CommandBuffer, object: &super::compute::ComputeObject, descs: &[super::compute::Desc], launch: super::compute::Launch) -> Result<(), &'static str> {
        self.inner.dispatch(cb, object, descs, launch)
    }

    // What the device side does besides the ring, the lane's own (the resolver, the bindless table, device addresses): the
    // live engine forwards it unchanged, so a live dispatch is recorded exactly as the replay's is.
    fn max_group_count(&self) -> [u32; 3] {
        self.inner.max_group_count()
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve(&mut self, cb: vk::CommandBuffer, jobs: &[super::resolve::Job], stamp: super::resolve::Stamp, seq: u32, queue: u32, ring: u64, runs: &super::issue::arena::DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        self.inner.resolve(cb, jobs, stamp, seq, queue, ring, runs, uses)
    }

    fn upload_resolved(&mut self, cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
        self.inner.upload_resolved(cb, words)
    }

    fn address_of(&mut self, buffer: vk::Buffer) -> Result<u64, &'static str> {
        self.inner.address_of(buffer)
    }

    fn zero_page(&mut self, cb: vk::CommandBuffer) -> Result<u64, &'static str> {
        self.inner.zero_page(cb)
    }

    fn bind_table(&mut self, cb: vk::CommandBuffer, object: &super::compute::ComputeObject, recording: u64) {
        self.inner.bind_table(cb, object, recording)
    }

    fn push_fixed(&mut self, cb: vk::CommandBuffer, object: &super::compute::ComputeObject, seq: u32, queue: u32, ring: u64, gate: u64, sgpr: u64) {
        self.inner.push_fixed(cb, object, seq, queue, ring, gate, sgpr)
    }

    fn slot_sampled(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32, key: super::bindless::Key) -> Result<super::bindless::Slot, &'static str> {
        self.inner.slot_sampled(view, layout, binding, key)
    }

    fn slot_storage(&mut self, view: vk::ImageView, binding: u32, key: super::bindless::Key) -> Result<super::bindless::Slot, &'static str> {
        self.inner.slot_storage(view, binding, key)
    }

    fn slot_sampler(&mut self, sampler: vk::Sampler, key: super::bindless::Key) -> Result<super::bindless::Slot, &'static str> {
        self.inner.slot_sampler(sampler, key)
    }

    fn slot_texel(&mut self, buffer: vk::Buffer, offset: u64, range: u64, format: vk::Format, binding: u32) -> Result<super::bindless::Slot, &'static str> {
        self.inner.slot_texel(buffer, offset, range, format, binding)
    }

    fn fmt_limits(&self) -> super::fmtbuf::Limits {
        self.inner.fmt_limits()
    }

    fn buffer_format_supports(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        self.inner.buffer_format_supports(format, features)
    }

    fn args_alloc(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.inner.args_alloc(bytes)
    }

    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        self.inner.watchdog()
    }

    fn reset(&mut self) {
        // (A frame boundary is no point of the ring in a live engine: it wraps in `reserve`.)
    }
}

// ---------------------------------------------------------------------------------------------
// Holes, by name
// ---------------------------------------------------------------------------------------------

fn intern(n: &str) -> &'static str {
    static NAMES: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut g = NAMES.lock();
    if let Some(&s) = g.get(n) {
        return s;
    }
    let leaked: &'static str = Box::leak(n.to_owned().into_boxed_str());
    g.insert(leaked);
    leaked
}

/// The holes of a queue's consumers since the last submission end, by name, and how many lines were logged.
#[derive(Default)]
pub struct HoleLog {
    counts: BTreeMap<&'static str, u64>,
}

static HOLE_LINES: AtomicU64 = AtomicU64::new(0);
/// The most hole lines written to the log in a process (the counts by name are kept without a limit).
const HOLE_LINES_MAX: u64 = 80;

/// The holes raised past the line cap, by name, since the last gfx flip (a leaf lock, touched only past the cap): each flip prints one
/// totals line for them (`HoleTotals::take_line`), so a boot's holes are not lost behind the first lines.
struct HoleTotals(Mutex<BTreeMap<&'static str, u64>>);

static TOTALS: HoleTotals = HoleTotals(Mutex::new(BTreeMap::new()));

impl HoleTotals {
    fn note(&self, name: &'static str) {
        self.note_by(name, 1);
    }

    /// `n` of a hole at once (nothing for 0).
    fn note_by(&self, name: &'static str, n: u64) {
        if n != 0 {
            *self.0.lock().entry(name).or_insert(0) += n;
        }
    }

    /// The totals line of the holes noted since the last call (None: none were), and forgets them.
    fn take_line(&self, flip: u64) -> Option<String> {
        let m = std::mem::take(&mut *self.0.lock());
        if m.is_empty() {
            return None;
        }
        Some(format!("NFRAME LIVE holes flip {flip} {}", m.iter().map(|(n, c)| format!("{n}={c}")).collect::<Vec<_>>().join(" ")))
    }
}

/// The most distinct (name, address) keys of reader holes whose root was looked at; past it a new key is counted, not printed (`hole_root_key_capped`).
const ROOT_KEYS_MAX: usize = 4096;
/// The most root lines written to the log in a process (apart from `HOLE_LINES_MAX`); past it a new key is counted (`hole_root_line_capped`).
const ROOT_LINES_MAX: u64 = 160;

/// What `RootLines::want` says of a reader hole's key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootWant {
    /// A new key: its root line is written.
    Print,
    /// The key's root line was written before: nothing.
    Seen,
    /// A new key past a cap: counted by name in the flip's totals line.
    Capped(&'static str),
}

/// The keys (hole name, address) whose root line was written (FL6-13): one line a key, so the next live boot names the cause of every reader hole
/// without a line per frame. Bounded by `ROOT_KEYS_MAX` keys and `ROOT_LINES_MAX` lines; what the caps leave out is counted.
#[derive(Default)]
struct RootLines {
    seen: BTreeSet<(&'static str, u64)>,
    lines: u64,
}

impl RootLines {
    fn want(&mut self, name: &'static str, addr: u64) -> RootWant {
        if self.seen.contains(&(name, addr)) {
            return RootWant::Seen;
        }
        if self.seen.len() >= ROOT_KEYS_MAX {
            return RootWant::Capped("hole_root_key_capped");
        }
        self.seen.insert((name, addr));
        if self.lines >= ROOT_LINES_MAX {
            return RootWant::Capped("hole_root_line_capped");
        }
        self.lines += 1;
        RootWant::Print
    }
}

static ROOT_LINES: Mutex<RootLines> = Mutex::new(RootLines { seen: BTreeSet::new(), lines: 0 });

/// The line that names the root of a refused reader (FL6-13), from the chain the refused-command ring walks (`RefusedRing::walk`): the command
/// that is refused for a reason of its own (its queue and command number, the refusal's rule name, the cause that made it a writer of unknown
/// extent), or `never written` where no refused or skipped command is booked as the writer of what was read (`End::Unbooked`: the bytes are the
/// arena's), or the named end of a chain the ring could not follow. Pure.
fn root_line(r: &Refused, w: &Walk) -> String {
    let who = |c: &Refused| {
        let q = if c.queue == CP_QUEUE { format!("slot{}", c.slot) } else { format!("q{} #{}", c.queue, c.seq) };
        let d = c.detail.map_or(String::new(), |d| format!(" detail {d}"));
        let cause = c.cause.map_or(String::new(), |c| format!(" cause {c}"));
        format!("{q} {}{d}{cause}", c.name)
    };
    let root = match w.end {
        End::Root => w.steps.last().map_or("unknown".to_string(), who),
        End::Unbooked(a) => format!("never written (no refused or skipped command is booked as the writer of {a:#x})"),
        other => format!("unknown ({})", other.text()),
    };
    let at = if r.queue == CP_QUEUE { format!("slot{}", r.slot) } else { format!("q{} #{}", r.queue, r.seq) };
    format!("hole_root {} {:#x} {at} root {root} steps {}", r.name, r.addr, w.steps.len().saturating_sub(1))
}

/// Whether a hole gets its own log line (one of the first `max`); a later one is counted in `totals` by name instead.
fn hole_line_wanted(lines: &AtomicU64, max: u64, totals: &HoleTotals, name: &'static str) -> bool {
    if lines.fetch_add(1, Ordering::Relaxed) < max {
        return true;
    }
    totals.note(name);
    false
}

impl HoleLog {
    pub fn note(&mut self, name: &'static str, n: u64) {
        *self.counts.entry(name).or_insert(0) += n;
        // The census count (`lr::count`): every hole a queue's consumers or its CP operations name passes here once, whatever the log's line cap says.
        count::note_holes(name, n);
    }

    pub fn take(&mut self) -> BTreeMap<&'static str, u64> {
        std::mem::take(&mut self.counts)
    }
}

/// The first hole a consumer call raised: what the refused-command ring keeps of the command (its name and detail), and the address
/// the hole is about (a surface base for an image reader, a range base or the packet for a memory reader) with the surface its area names.
#[derive(Clone, Copy, Debug)]
pub struct First {
    pub name: &'static str,
    pub detail: Option<u32>,
    /// The levels and layers a reader read (`Hole::span`).
    pub span: Option<Span>,
    pub addr: u64,
    pub surface: u64,
}

/// The seam's hole sink of a queue's consumers (one per consumer call): the queue's hole log, and the first hole the call raised.
pub struct LiveHoles(Arc<Mutex<HoleLog>>, Option<First>);

impl LiveHoles {
    pub(super) fn new(log: Arc<Mutex<HoleLog>>) -> LiveHoles {
        LiveHoles(log, None)
    }
}

impl HoleSink for LiveHoles {
    fn hole(&mut self, h: Hole) {
        let name = intern(&h.name);
        if hole_line_wanted(&HOLE_LINES, HOLE_LINES_MAX, &TOTALS, name) {
            crate::info!("NFRAME LIVE {h}");
        }
        if self.1.is_none() {
            self.1 = Some(First { name, detail: h.detail, span: h.span, addr: h.addr, surface: h.area.as_ref().map_or(h.addr, |a| a.surface) });
        }
        self.0.lock().note(name, 1);
    }

    /// The live engine keeps no report of a refused command's other reasons (`also` is dropped), so its commands are not surveyed.
    fn wants_reasons(&self) -> bool {
        false
    }
}

/// A hole a GPU refusal ring named (`live_ring`): logged as the first holes are, counted by name past the line cap (the flip's totals line).
fn note_ring_hole(h: &Hole) {
    let name = intern(&h.name);
    count::note_hole(name);
    if hole_line_wanted(&HOLE_LINES, HOLE_LINES_MAX, &TOTALS, name) {
        crate::info!("NFRAME LIVE {h}");
    }
}

// ---------------------------------------------------------------------------------------------
// What the queues share, and one queue's consumers
// ---------------------------------------------------------------------------------------------

/// The live draw lane: a draw it does not run (the draw lane's skip path) and, when it is a real lane, the draw it runs.
pub trait DrawSkip {
    fn skip(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, name: &'static str) -> Verdict;
    /// Whether this lane runs draws (a fake in a test does not: every draw is skipped as `live_draw_not_run`).
    fn runs(&self) -> bool {
        false
    }
    /// Runs the draw on the gfx queue's recorder (L4).
    fn run(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
        self.skip(at, c, cx, name::LIVE_DRAW_NOT_RUN)
    }
    /// A dispatch on the gfx queue follows: the open rendering instance ends and the lane's state of the batch is dropped.
    fn close(&mut self) {}
    /// The gfx queue's flip.
    fn flip(&mut self) {}
    /// The rendering-instance leaf this lane's device shares with the gfx recorder.
    fn leaf(&self) -> Option<Arc<RenderLeaf>> {
        None
    }
}

impl DrawSkip for DrawLane {
    fn skip(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
        self.not_run(at, c, cx, name)
    }

    fn runs(&self) -> bool {
        true
    }

    fn run(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
        super::issue::seam::DrawConsumer::draw(self, at, c, cx)
    }

    fn close(&mut self) {
        self.live_close();
    }

    fn flip(&mut self) {
        self.live_flip();
    }

    fn leaf(&self) -> Option<Arc<RenderLeaf>> {
        self.device_leaf()
    }
}

/// The image store: a trait object of a lane that is not `Send`. Every touch of it is under the shared mutex (`LiveShared::lock_images`),
/// so it is never used by two threads at once.
struct Guarded(Box<dyn ImageStore>);
unsafe impl Send for Guarded {}

/// A draw lane of one queue (a trait object of a lane that is not `Send`): made and used by that queue's reader thread only, once it
/// is out of the spare slot.
struct SendDraw(Box<dyn DrawSkip>);
unsafe impl Send for SendDraw {}

/// A queue's draw lane, made on its first draw and shared by the queue's draw hook, its dispatch sink (a dispatch on the gfx queue ends the
/// lane's rendering instance) and its queue (the flip moves the lane to the next frame). All three run on the queue's reader thread, one
/// after the other: the lock is never contended, and no other lock is taken while it is held but the recorder's (hook: recorder, then lane).
type DrawCell = Arc<Mutex<Option<SendDraw>>>;

/// Makes a draw lane for a queue that draws (`LiveShared::draw_lane`).
pub type DrawMaker = Box<dyn Fn() -> Result<Box<dyn DrawSkip>, String> + Send + Sync>;

/// What every live queue's consumers share. There is no lock over the world: each queue records alone (its recorder, its hole log, its
/// consumers and its draw lane are its own), and what is shared is behind its own short lock:
///
/// * the image store: one mutex, held for one store method at a time (`LockedImages`), never across a consumer call;
/// * the unrun book: a read-write lock (`LiveBook`); a call notes on its own delta and publishes it in one write take (`publish`);
/// * the arena, the word book, the refused ring, the bindless table and the image life table: their own leaf locks.
///
/// GPU order between queues is the spine's timeline waits and `imagelife`'s first-use waits, never a lock (Vulkan: a queue submit is
/// externally synchronized per queue and per command buffer; semaphore waits order the batches).
pub struct LiveShared {
    arena: Arc<LiveArena>,
    shaders: Arc<dyn ShaderStore>,
    images: Mutex<Guarded>,
    /// The unrun book of every queue, with the lock counters.
    book: LiveBook,
    /// A draw lane for a queue that draws, and the one `install` made first (the first queue to draw takes it).
    draw_make: DrawMaker,
    spare_draw: Mutex<Option<SendDraw>>,
    /// The epochs the bindless table's slots are recycled by (`Epochs`).
    epochs: Mutex<Epochs>,
    /// What the unrun book says of a word, for the waits and the hooks (leaf lock). The arena's.
    words: Arc<super::wordbook::WordBook>,
    /// The GPU refusal rings (`live_ring`): the resolver and the programs' refusal sites append to the current one, the gfx flip turns it.
    /// Unset where the device gives no ring (a test): the contexts carry no ring and a command that needs one is refused by name.
    rings: OnceLock<Arc<LiveRings>>,
    /// The refused and skipped commands that made notes, by record sequence: what a STOP names (leaf lock, never held across a call).
    ring: Mutex<RefusedRing>,
    /// The gfx queue's rendering-instance leaf (`live_draw`): shared with the draw lane's device and every queue's recorder.
    leaf: Arc<RenderLeaf>,
    /// Every draw is refused by this name before it reaches the lane (the queue families differ: `image_family_transfer_missing`).
    draws_refused: Mutex<Option<&'static str>>,
    /// Which queues are inside a consumer call (the freeing of images and bindless slots waits for them).
    flight: Arc<Flight>,
    /// Flips, consumer calls and their time, draw lanes made.
    counts: Counts,
    /// The upload queue (`images::stagingretire`): the image store pushes each upload's staging with its queue's timeline value, the flip frees what
    /// the queues have passed, and a command waits for the oldest value when more than the budget waits. Unset where the engine has no device (a test).
    staging: OnceLock<Arc<super::images::stagingretire::StagingBook>>,
    /// The change feed of the sparse images (`images/sparse/feed`): the game's map and unmap calls become their binds, at the start of a submission.
    sparse: Arc<super::images::sparse::feed::SparseLane>,
    /// The native graphics recorder can preserve depth before an ordered sparse bind.
    sparse_graphics: OnceLock<std::sync::Weak<Mutex<SpineRecorder>>>,
    /// What the polls of the change feed left for the image store (taken at a texture fetch).
    pending_maps: Arc<super::images::sparse::host::PendingMaps>,
}

/// What a feed that added a note or an unknown writer returns: its record sequence and the cause of the unknown writer it raised, if it raised one.
#[derive(Clone, Copy)]
struct Fed2 {
    stamp: u64,
    cause: Option<&'static str>,
    /// The first range the call's commands would have written (start, end) and how many ranges the call added to the unrun book.
    would: Option<(u64, u64)>,
    ranges: u32,
}

/// Where a refused reader's input came from: the command the live host's books name as the one that would have written it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Link {
    /// A note on the word book (a refused or skipped command's would-write range): the record sequence of the note, a ring entry.
    Rseq(u64),
    /// The newest command that fetched the surface at `base` for writing without it being recorded (the book of surfaces), by its booking `id`.
    Image { base: u64, id: u64 },
    /// An input no refused or skipped command is known to have written (`name::WRITER_UNBOOKED`): the address the reader named.
    Unbooked { addr: u64 },
}

/// One command the engine refused or skipped, with what a STOP line says of it.
#[derive(Clone, Copy, Debug)]
pub struct Refused {
    /// The queue's spine slot, and the game queue id and packet counter of the command (`At`); a CP operation has no command
    /// (`Unrun::NO_CMD`), its queue id is `CP_QUEUE`.
    pub slot: usize,
    pub queue: u32,
    pub seq: u64,
    pub packet: u64,
    /// The registered content hash of the dispatch's program (0: none, a draw or a CP operation).
    pub program: u64,
    /// The refusal's name (the first hole the command raised), and its detail (the first command that noted a write of what it read).
    pub name: &'static str,
    pub detail: Option<u32>,
    /// A booking number, unique per booked command (0: not booked).
    pub id: u64,
    /// The address of the first hole (a surface base, a range base, or the packet), and the gfx flip count when the command was booked.
    pub addr: u64,
    pub flip: u64,
    /// The command that wrote what this one read, when the name is a reader's (`is_reader`): resolved when the command was refused.
    pub writer: Option<Link>,
    /// The first range the command would have written (start, end), and how many ranges it added to the unrun book.
    pub would: Option<(u64, u64)>,
    pub ranges: u32,
    /// What made the command a writer that may have written anywhere (the unrun book's `raise` cause: `target_msaa_extent`,
    /// `stage_store_pointer`, `desc_gpu_written_store`, ...), when it raised one: its own reason, apart from the hole that refused it.
    pub cause: Option<&'static str>,
}

/// Reader refusals whose writer was looked for (`LiveShared::book`) and the nanoseconds the look and the booking of those took.
static LINKS: AtomicU64 = AtomicU64::new(0);
static LINK_NS: AtomicU64 = AtomicU64::new(0);

/// Most steps a STOP's chain takes.
const MAX_CHAIN: usize = 32;
/// Most surfaces the book of writers keeps (the oldest address goes first past it).
const IMG_CAP: usize = 1 << 15;
/// Most parts (levels and layers) of one surface the book of writers keeps (the oldest booking goes first past it).
const IMG_SPANS: usize = 16;

/// Names of a refusal that read something a refused or skipped command was to write: its writer is looked for (memory ranges on the word
/// book, surfaces on the book of writers). Anything else is a root: the command is refused for its own reason.
fn is_reader(n: &str) -> bool {
    is_image_reader(n) || is_memory_reader(n)
}

fn is_image_reader(n: &str) -> bool {
    n == hole::READ_BEFORE_WRITE || n == hole::IMAGE_CONTENTS_UNPROVEN || n == super::images::name::CARRY_INCOMPLETE || n == super::images::name::TEXTURE_VIEW_UNFILLED
}

fn is_memory_reader(n: &str) -> bool {
    // ("index_unrun_writer" is the draw lane's own name for an index range; the draw lane's constant is private to it.)
    n == refusal::UNRUN_WRITER_READ || n == refusal::INDIRECT_ARGS_UNRUN_WRITER || n == "index_unrun_writer"
}

/// How a STOP's chain ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// The last command is refused for a reason of its own (not a reader's name): the root.
    Root,
    Unbooked(u64),
    Evicted,
    Overwritten,
    Unlinked,
    Cycle,
    Limit,
}

impl End {
    fn text(&self) -> String {
        match self {
            End::Root => "root_refusal".to_string(),
            End::Unbooked(a) => format!("{} {a:#x}", name::WRITER_UNBOOKED),
            End::Evicted => name::WRITER_EVICTED.to_string(),
            End::Overwritten => name::WRITER_OVERWRITTEN.to_string(),
            End::Unlinked => name::WRITER_UNLINKED.to_string(),
            End::Cycle => name::WRITER_CYCLE.to_string(),
            End::Limit => name::WRITER_CHAIN_LIMIT.to_string(),
        }
    }
}

/// The commands a STOP's chain names, the one it started at first, and how it ended.
#[derive(Clone, Debug)]
pub struct Walk {
    pub steps: Vec<Refused>,
    pub end: End,
}

/// The queue id a CP operation's ring entry carries (not a game queue).
const CP_QUEUE: u32 = u32::MAX - 1;
/// Most refused commands kept; the oldest go first.
const RING_CAP: usize = 1 << 16;

/// The refused commands that made notes on the word book, by the record sequence of the note and by (queue slot, command number).
#[derive(Default)]
pub struct RefusedRing {
    by_rseq: BTreeMap<u64, Refused>,
    by_cmd: HashMap<(usize, u64), u64>,
    /// The newest command that fetched each part of a surface (by base, then by levels and layers) for writing, or would have written it,
    /// with no write recorded over it since: what a reader of the surface names as its writer. A recorded write that covers a booked part
    /// ends its booking (`clear_written`). Bounded by `IMG_CAP` surfaces and `IMG_SPANS` parts of each.
    img: BTreeMap<u64, Vec<(Span, Refused)>>,
    next_id: u64,
    img_dropped: u64,
}

impl RefusedRing {
    pub fn put(&mut self, rseq: u64, r: Refused) {
        if self.by_rseq.len() >= RING_CAP {
            if let Some((old, o)) = self.by_rseq.pop_first() {
                if self.by_cmd.get(&(o.slot, o.seq)) == Some(&old) {
                    self.by_cmd.remove(&(o.slot, o.seq));
                }
            }
        }
        self.by_cmd.insert((r.slot, r.seq), rseq);
        self.by_rseq.insert(rseq, r);
    }

    pub fn get(&self, rseq: u64) -> Option<&Refused> {
        self.by_rseq.get(&rseq)
    }

    /// (Ring entries, surfaces in the book of writers, surfaces dropped from it for want of room.)
    fn sizes(&self) -> (usize, usize, u64) {
        (self.by_rseq.len(), self.img.len(), self.img_dropped)
    }

    /// Books a refused or skipped command: a ring entry under `rseq` when it made notes on the word book, and the book of surfaces for
    /// each of `spans` (the levels and layers of the surfaces it fetched for writing or would have written; a booking of the same part
    /// is replaced). Gives the command its booking number.
    fn book(&mut self, rseq: Option<u64>, mut r: Refused, spans: &[Span]) {
        self.next_id += 1;
        r.id = self.next_id;
        for &s in spans {
            if self.img.len() >= IMG_CAP && !self.img.contains_key(&s.base) {
                self.img.pop_first();
                self.img_dropped += 1;
            }
            let list = self.img.entry(s.base).or_default();
            match list.iter_mut().find(|(o, _)| *o == s) {
                Some(e) => e.1 = r,
                None => {
                    if list.len() >= IMG_SPANS {
                        // (The oldest booking of the surface goes.)
                        if let Some(i) = list.iter().enumerate().min_by_key(|(_, e)| e.1.id).map(|(i, _)| i) {
                            list.swap_remove(i);
                        }
                        self.img_dropped += 1;
                    }
                    list.push((s, r));
                }
            }
        }
        if let Some(rs) = rseq {
            self.put(rs, r);
        }
    }

    /// Work was recorded into `w` (levels and layers of a surface): the part of each booking it covers ends, since what that part left
    /// unwritten is written; what it does not cover stays booked (a booking is split into the parts left, up to four, all of its writer).
    fn clear_written(&mut self, w: &Span) {
        if let Some(list) = self.img.get_mut(&w.base) {
            if list.iter().any(|(s, _)| s.intersects(w)) {
                let old = std::mem::take(list);
                for (s, e) in old {
                    list.extend(s.minus(w).into_iter().map(|p| (p, e)));
                }
                // (Past the cap the oldest bookings go, counted.)
                while list.len() > IMG_SPANS {
                    if let Some(i) = list.iter().enumerate().min_by_key(|(_, e)| e.1.id).map(|(i, _)| i) {
                        list.swap_remove(i);
                        self.img_dropped += 1;
                    }
                }
            }
            if list.is_empty() {
                self.img.remove(&w.base);
            }
        }
    }

    /// The booked writer of the surface at `base` (or of the surface its hole's area names): the link a reader of it carries. `read`: the
    /// levels and layers the reader read (a reader that names none matches any); the newest booking whose part intersects it.
    fn image_link(&self, base: u64, surface: u64, read: Option<Span>) -> Option<Link> {
        [base, surface].into_iter().find_map(|b| {
            let list = self.img.get(&b)?;
            list.iter().filter(|(s, _)| read.is_none_or(|r| s.intersects(&Span { base: b, ..r }))).max_by_key(|(_, e)| e.id).map(|(_, e)| Link::Image { base: b, id: e.id })
        })
    }

    /// The command a reader's link leads to (a copy), or how the chain ends.
    fn follow(&self, cur: &Refused) -> Result<Refused, End> {
        match cur.writer {
            Some(Link::Unbooked { addr }) => Err(End::Unbooked(addr)),
            Some(Link::Rseq(rs)) => self.by_rseq.get(&rs).copied().ok_or(End::Evicted),
            Some(Link::Image { base, id }) => match self.img.get(&base).and_then(|l| l.iter().find(|(_, e)| e.id == id)) {
                Some((_, e)) => Ok(*e),
                None => Err(End::Overwritten),
            },
            // (No link: a reader that named no writer by address. The detail, when it names a command, is the first command that noted a
            // write of the range; the live engine numbers a command by its queue's packet counter alone, so the same queue's command first,
            // else any queue's.)
            None => {
                if cur.name != refusal::UNRUN_WRITER_READ {
                    return Err(End::Unlinked);
                }
                let d = cur.detail.map(u64::from).ok_or(End::Unlinked)?;
                let rs = self.by_cmd.get(&(cur.slot, d)).or_else(|| self.by_cmd.iter().find(|e| e.0.1 == d).map(|e| e.1)).ok_or(End::Unlinked)?;
                self.by_rseq.get(rs).copied().ok_or(End::Evicted)
            }
        }
    }

    /// The chain a refusal leads back through: every reader name is followed to the command that wrote its input, with a visited list
    /// and at most `MAX_CHAIN` steps, until a command refused for its own reason (the root) or a named end.
    pub fn walk(&self, r: &Refused) -> Walk {
        let mut steps = vec![*r];
        let same = |a: &Refused, b: &Refused| a.id == b.id && a.slot == b.slot && a.queue == b.queue && a.seq == b.seq && a.packet == b.packet && a.name == b.name;
        let end = loop {
            let cur = steps[steps.len() - 1];
            if !is_reader(cur.name) {
                break End::Root;
            }
            if steps.len() > MAX_CHAIN {
                break End::Limit;
            }
            match self.follow(&cur) {
                Ok(next) if steps.iter().any(|s| same(s, &next)) => break End::Cycle,
                Ok(next) => steps.push(next),
                Err(e) => break e,
            }
        };
        Walk { steps, end }
    }
}

/// Epochs of a live engine, the live form of the replay's frames for the bindless table (`bindless::Slots`): a slot a released surface
/// held is handed out again only when every queue has finished the work that could use it. A gfx flip ends an epoch; an epoch is
/// complete when every queue has finished all it had recorded at the end of the NEXT epoch (one whole epoch of grace: a command that
/// read the epoch number just before the flip may still be recording into a batch the snapshot did not count). Without it a live
/// table never recycled a slot: the first level load filled an array (`bindless_array_full`, 12,370 dispatches refused).
#[derive(Default)]
pub(crate) struct Epochs {
    cur: u64,
    waiting: std::collections::VecDeque<(u64, [u64; MAX_QUEUES], u64)>,
}

impl Epochs {
    /// A flip ends epoch `cur`; `snap` is what every queue has recorded so far, `done` what it has finished. Returns the epoch recorded
    /// from now on, and the newest epoch every queue has finished (None: no new one).
    pub(crate) fn end(&mut self, snap: [u64; MAX_QUEUES], done: &dyn Fn(usize) -> u64) -> (u64, Option<u64>) {
        self.end_quiet(snap, 0, done, &|_| true)
    }

    /// [`Epochs::end`] with the engine's record of in-flight consumer calls: `tick` is `Flight::now` at this flip and `quiet(t)` says no
    /// call that began at or before tick `t` is still running. An epoch is complete when, besides the queues' progress, no call that began
    /// before the end of the epoch after it is still running (such a call may hold a slot the epoch released and not have recorded it
    /// yet); the one epoch of grace stays on top.
    pub(crate) fn end_quiet(&mut self, snap: [u64; MAX_QUEUES], tick: u64, done: &dyn Fn(usize) -> u64, quiet: &dyn Fn(u64) -> bool) -> (u64, Option<u64>) {
        self.waiting.push_back((self.cur, snap, tick));
        self.cur += 1;
        let mut complete = None;
        while self.waiting.len() >= 2 && self.waiting[1].1.iter().enumerate().all(|(s, &v)| done(s) >= v) {
            if !quiet(self.waiting[1].2) {
                lockstat::EBR_DEFERRED.fetch_add(1, Ordering::Relaxed);
                break;
            }
            complete = self.waiting.pop_front().map(|(e, _, _)| e);
        }
        (self.cur, complete)
    }
}

/// Guest ranges the game gave back (decommitted) since the engine's last flip, and whether there were too many to keep. The memory
/// manager pushes under its own lock, so this is a leaf lock held for one push or one take, never across a call.
static GONE: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static GONE_OVERFLOW: AtomicU64 = AtomicU64::new(0);
static GONE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The most ranges kept between two flips; past it the rest are counted (`decommit_ranges_dropped`) and their surfaces stay (a named gap).
const GONE_MAX: usize = 1 << 16;

/// The game's memory manager gave back guest [base, base+len): a live engine retires the surfaces over it at its next flip
/// (`ImageStore::retire_ranges`). Nothing without a live engine.
pub fn note_decommit(base: u64, len: u64) {
    if !GONE_ON.load(Ordering::Acquire) || len == 0 {
        return;
    }
    let mut g = GONE.lock();
    if g.len() < GONE_MAX {
        g.push((base, base.saturating_add(len)));
    } else {
        GONE_OVERFLOW.fetch_add(1, Ordering::Relaxed);
    }
}

/// `ranges` sorted by start with overlapping and touching ranges joined: what `ImageStore::retire_ranges` is given.
pub(crate) fn merged(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// What the image store asks of the device when it frees retired surfaces: every queue's last use of the image is finished
/// (`imagelife`: the batch values of each queue's last use against each queue's done value).
struct RetireGate<'a> {
    life: &'a ImageLife,
    /// Each queue's finished batch value.
    done: &'a dyn Fn(usize) -> u64,
}

impl super::issue::seam::RetireGate for RetireGate<'_> {
    fn passed(&self, image: vk::Image) -> bool {
        ImageLife::all_passed(&self.life.last_of(image), self.done)
    }

    fn forget(&self, image: vk::Image) {
        self.life.retire(image);
    }
}

/// The CP copies that took the book's write lock (a source a skipped command wrote; `LiveShared::note_copy`). Before round 7 every copy took the world lock.
static COPY_WORLD_TAKES: AtomicU64 = AtomicU64::new(0);

impl LiveShared {
    pub fn new(arena: Arc<LiveArena>, shaders: Arc<dyn ShaderStore>, images: Box<dyn ImageStore>, first_draw: Option<Box<dyn DrawSkip>>, draw_make: DrawMaker) -> Arc<LiveShared> {
        let words = arena.words.clone();
        let leaf = first_draw.as_ref().and_then(|d| d.leaf()).unwrap_or_else(|| Arc::new(RenderLeaf::new(Box::new(|_| {}))));
        let flight = Arc::new(Flight::default());
        let mut images = images;
        images.set_live_flight(flight.clone());
        images.set_live_life(arena.life_arc());
        Arc::new(LiveShared {
            arena,
            shaders,
            images: Mutex::new(Guarded(images)),
            book: LiveBook::default(),
            draw_make,
            spare_draw: Mutex::new(first_draw.map(SendDraw)),
            epochs: Mutex::new(Epochs::default()),
            words,
            rings: OnceLock::new(),
            ring: Mutex::new(RefusedRing::default()),
            leaf,
            draws_refused: Mutex::new(None),
            flight,
            counts: Counts::default(),
            staging: OnceLock::new(),
            sparse: Arc::new(super::images::sparse::feed::SparseLane::new()),
            sparse_graphics: OnceLock::new(),
            pending_maps: Arc::new(super::images::sparse::host::PendingMaps::default()),
        })
    }

    /// Gives the shared engine its upload queue (once, when the store was made).
    pub fn set_staging(&self, book: Arc<super::images::stagingretire::StagingBook>) {
        let _ = self.staging.set(book);
    }

    /// Before a command of queue `rec`: with more than the budget of staging waiting, the queue's recorded work goes to the device and the command
    /// waits for the oldest waiting value (`StagingBook::relieve`), at a command boundary, outside the image store's lock and with no use of this
    /// command declared. A refusal (the device is lost, the wait did not end) is the recorder's failure by name: the command is refused by it.
    /// Cost: one relaxed load when the budget is not passed.
    fn staging_pressure(&self, rec: &mut SpineRecorder) {
        if let Some(b) = self.staging.get() {
            if b.over() {
                if let Err(n) = b.relieve(rec.slot) {
                    rec.failed.set(Some(n));
                }
            }
        }
    }

    /// The sparse lane: where the images made sparse are followed and the binder (page pool and bind queue) is set.
    pub fn sparse(&self) -> &super::images::sparse::feed::SparseLane {
        &self.sparse
    }

    /// Gives the image store the sparse binder (the page pool and the bind queue over the spine), the change feed's lane and the pending changes: the
    /// store registers its sparse and dense images with the lane, and the lane binds through the same binder. Done once, when the engine is built, on a
    /// device whose offer is usable (`SparseOffer::usable`); without it (`usable` false) there is no binder, and every image with non-resident bytes takes
    /// its named dense route (route C), which the lane and the pending changes still serve (the dense image is zeroed or read again by the game's map events).
    fn attach_sparse(&self, spine: &Arc<Spine>, offer: Option<&super::images::sparse::SparseOffer>) {
        super::images::sparse::host::attach(
            offer, &self.sparse, &self.pending_maps, || spine.clone(),
            |binder, lane, pending| self.lock_images().0.attach_sparse(binder, lane, pending),
        );
    }

    /// The image store has the game's map changes to apply: one relaxed atomic load.
    fn maps_waiting(&self) -> bool {
        self.pending_maps.waiting()
    }

    /// The start of a game submission (`LiveCp::before_submission`): the map changes since the last one reach the sparse images; a replay host counts
    /// the save's `mapchg` ranges instead. Nothing moved: two atomic loads and a slice test, no lock.
    fn sparse_submission(&self, spine: &Arc<Spine>, holes: &Arc<Mutex<HoleLog>>) {
        use super::images::sparse::feed::KernelLog;
        // The fallback names the store noted (route C, once per image) reach the census: one relaxed atomic load.
        if self.pending_maps.notes_waiting() {
            for why in self.pending_maps.take_notes() {
                TOTALS.note_by(why, 1);
            }
        }
        let host = &self.arena.host;
        let follow = host.sparse_follows_map_log();
        let replay = host.replay_map_changes();
        let nonres = |r| Arena::non_resident_spans(&*self.arena, r);
        let gfx = if follow && self.sparse.depth_changes_pending(&KernelLog) {
            self.sparse_graphics.get().and_then(std::sync::Weak::upgrade)
        } else { None };
        let result = if let Some(gfx) = gfx {
            // Use the same lock order as a draw, recorder -> images -> feed.
            // The store remains locked until the destination writes are recorded.
            let mut recorder = gfx.lock();
            recorder.begin_call();
            let mut store = self.lock_images();
            let slot = recorder.slot;
            store.0.live_caller(slot);
            let arena = QueueArena::new(&self.arena, spine, slot);
            let mut sink = LiveHoles::new(holes.clone());
            let mut io = Io { arena: &arena, rec: &mut *recorder, holes: &mut sink };
            let mut before = |change: &super::images::sparse::feed::ImageChange| {
                if store.0.preserve_sparse_depth(&mut io, change) {
                    // A batched bind waits submitted writers. A preserve
                    // batch stranded behind a dependency cannot certify data.
                    let submitted = spine.flush(slot).is_ok_and(|v| spine.submitted_through(slot) >= v);
                    if !submitted {
                        store.0.abandon_sparse_depth();
                    }
                }
            };
            let result = self.sparse.submission_before_bind(&KernelLog, follow, replay, &nonres, &mut before);
            result.map(|(mut out, notes)| {
                let (depth, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut out.changes).into_iter().partition(|ch| ch.depth_tracked);
                out.changes = rest;
                store.0.apply_sparse_depth(&mut io, &depth);
                (out, notes)
            })
        } else {
            self.sparse.submission(&KernelLog, follow, replay, &nonres)
        };
        let Some((out, notes)) = result else { return };
        for (_, why) in &out.refused {
            TOTALS.note_by(why, 1);
        }
        // The game's map and unmap calls reach the image store at its next texture fetch: dense images are zeroed or read again from the events, the
        // units that became resident of a sparse image are read from the arena (`images/sparse/remap`).
        self.pending_maps.push(out.events, out.changes);
        TOTALS.note_by(super::images::name::PRT_CHANGE_LOG_OVERFLOW, notes.overflow);
        TOTALS.note_by(super::images::name::PRT_REPLAY_MAP_CHANGE, notes.replay_units);
    }

    /// Gives the shared engine its refusal rings (once, when the device made them).
    pub fn set_rings(&self, rings: Arc<LiveRings>) {
        let _ = self.rings.set(rings);
    }

    /// The refusal ring a consumer call records with: the address the resolver and the programs' refusal sites append at, the command gates
    /// and the notes for image tables (`Ctx::ring`, `Ctx::gates`, `Ctx::notes`). Taken at the start of the call: the ring that was current
    /// then stays unread until every call that began in its epoch is done (`end_epoch`). Without rings the context is as it was (no ring).
    /// Cost: one read lock and two reference counts.
    fn arm(&self, cx: &mut Ctx<'_>) {
        if let Some(r) = self.rings.get() {
            let g = r.current();
            cx.ring = g.addr;
            cx.notes = Some(g.notes);
            cx.gates = g.gates;
        }
    }

    /// The image store for one method (a try first; the wait is timed when another queue holds it).
    fn lock_images(&self) -> lockstat::Timed<'_, parking_lot::MutexGuard<'_, Guarded>> {
        self.book.stats.img.mutex(&self.images)
    }

    /// A draw lane for a queue that draws for the first time: the gfx queue takes the one `install` made (the engine's, it records on the
    /// gfx spine, sharing the rendering-instance leaf of the recorders); any other queue's lane is a new one that only skips by name.
    fn draw_lane(&self, gfx: bool) -> Result<Box<dyn DrawSkip>, String> {
        self.counts.draw_lanes.fetch_add(1, Ordering::Relaxed);
        if gfx {
            if let Some(SendDraw(l)) = self.spare_draw.lock().take() {
                return Ok(l);
            }
        }
        (self.draw_make)()
    }

    /// The gfx queue's flip: the unrun book forgets its unknown writers (their number is counted by name, a named gap),
    /// keeps its ranges. True: there were some. One write take of the book, the word book's flip inside it (a publish is atomic
    /// against it).
    fn flip(&self) -> bool {
        let had = {
            let mut b = self.book.write();
            let had = b.unknown > 0;
            b.unknown = 0;
            b.why.clear();
            b.first = None;
            b.clear_log();
            self.words.flip();
            had
        };
        note_flip_stats();
        had
    }

    /// After a consumer call of queue `slot`: the call's notes (ranges a refused or skipped command would have written, a command that
    /// may have written anywhere) go on the shared book and to the word book, stamped with the next record sequence, in ONE write take of the
    /// book: the stamp order is the book order, and the call's notes appear all at once (and before the call's batch can be submitted: the
    /// queue's own thread submits it, after the call). A call that added nothing costs the arena's fresh-write check and two compares.
    ///
    /// Native writes the arena was told of since the last publish cut the older notes over their ranges first (`WordBook::cut_written`, the
    /// newest writer of those bytes is a native one); this call's own notes, stamped by the same number, stay.
    ///
    /// Returns the stamp when the call added a note or an unknown writer (what the refused-command ring is keyed by).
    fn publish(&self, delta: &Unrun, slot: usize, spine: &Spine) -> Option<Fed2> {
        let noted = !delta.log.is_empty() || delta.unknown > 0;
        if !noted && delta.ranged == 0 {
            self.cut_fresh(spine);
            return None;
        }
        let mut b = self.book.write();
        self.publish_into(&mut b, delta, slot, spine)
    }

    /// `publish` with the book's write lock held by the caller.
    fn publish_into(&self, book: &mut Unrun, delta: &Unrun, slot: usize, spine: &Spine) -> Option<Fed2> {
        let fresh = self.arena.take_fresh();
        let noted = !delta.log.is_empty() || delta.unknown > 0;
        let stamp = (noted || !fresh.is_empty()).then(|| spine.next_rseq());
        if let (Some(stamp), false) = (stamp, fresh.is_empty()) {
            self.words.cut_written(fresh.iter().copied(), stamp);
        }
        book.absorb(delta);
        self.book.mark();
        let stamp = stamp.filter(|_| noted)?;
        // The call's whole addition under one take of the word book's lock.
        self.words.note_all(delta.log.iter().map(|&(start, end, _, _)| (start, end)), stamp, slot);
        let mut cause = None;
        if delta.unknown > 0 {
            self.words.raise(slot, stamp);
            // (A raise is rare enough to look at the causes: a handful of names.)
            cause = delta.why.keys().next().copied();
        }
        // (What the call would have written: its first range and how many it added to the unrun book, for the host's book of commands.)
        let would = delta.log.first().map(|&(s, e, _, _)| (s, e));
        let ranges = delta.log.len().min(u32::MAX as usize) as u32;
        Some(Fed2 { stamp, cause, would, ranges })
    }

    /// Native writes made outside a consumer call (CP words, copies and fills the queue recorded) cut the notes they cover at once. A
    /// relaxed load when there are none (the word book's lock is a leaf).
    fn cut_fresh(&self, spine: &Spine) {
        let fresh = self.arena.take_fresh();
        if !fresh.is_empty() {
            let stamp = spine.next_rseq();
            self.words.cut_written(fresh.iter().copied(), stamp);
        }
    }

    /// Books the command a consumer call was, after the call: its notes go on the books (`publish`), then the ring entry for the notes it made
    /// on the word book (keyed by the stamp of `publish`), the book of surfaces for each surface it fetched for writing or would have written
    /// (`attempts`, what the store listed for this queue's call; `skipped`: the command did not run, or raised a hole), and the writer link of
    /// a reader refusal. `first`: the first hole it raised (name, detail, address), if any; `fallback` names it when it raised none. A call
    /// that ran and made no note books nothing: the cost is `publish`'s compares. A refused call costs one lookup of the word book and one of
    /// the book of surfaces for a reader, and one insert per surface.
    #[allow(clippy::too_many_arguments)]
    fn book_command(&self, attempts: &[Span], written: &[Span], delta: &Unrun, slot: usize, spine: &Spine, at: Option<&At>, program: u64, first: Option<First>, fallback: &'static str, skipped: bool) {
        let refused = skipped || first.is_some();
        self.tell_host(written, delta);
        // A reader's input is looked up on the word book before this call's own notes go on it (`publish`): the call may write what it
        // read, and its own note must not be named as the writer of its input. (Leaf lock, one read.)
        let reader = refused && first.is_some_and(|f| is_reader(f.name));
        let t = reader.then(std::time::Instant::now);
        let mem = if reader { first.and_then(|f| self.words.look(f.addr, 4).refused).map(|(rs, _)| rs) } else { None };
        let fed = self.publish(delta, slot, spine);
        if !written.is_empty() {
            // (Work this call recorded over a part a refused writer was booked for: that booking ends, before the call books its own.)
            let mut ring = self.ring.lock();
            for w in written {
                ring.clear_written(w);
            }
        }
        self.book_ring(fed, mem, t, attempts, slot, at, program, first, fallback, refused);
    }

    /// Tells the game side what the call wrote or was booked to write: the ranges and images its skipped commands would have written, a write
    /// of unknown extent (an unknown writer, or a command that ran and wrote memory the CPU cannot bound), and the guest memory of each surface
    /// it recorded a write into (a surface no store holds any more is a write of unknown extent). Only when the host keeps them
    /// (`Host::device_writes_wanted`: one call otherwise, no lock and no allocation).
    fn tell_host(&self, written: &[Span], delta: &Unrun) {
        let host = &self.arena.host;
        if !host.device_writes_wanted() {
            return;
        }
        if delta.ranges.len() > 0 {
            for (s, e) in delta.ranges.ranges() {
                host.device_wrote(s, e);
            }
        }
        if delta.images.len() > 0 {
            for (s, e) in delta.images.ranges() {
                host.device_wrote(s, e);
            }
        }
        if delta.unknown > 0 || delta.ranged > 0 {
            host.device_wrote_unknown();
        }
        if !written.is_empty() {
            let held = self.lock_images().0.held_ranges();
            for w in written {
                match held.iter().find(|&&(s, len)| s <= w.base && w.base - s < len) {
                    Some(&(s, len)) => host.device_wrote(s, s.saturating_add(len)),
                    None => host.device_wrote_unknown(),
                }
            }
        }
    }

    /// The booking of `book_command` once the call's notes are published (`mem`: the record sequence the word book named as the writer of
    /// the reader's input, `t`: the clock of a reader's look).
    #[allow(clippy::too_many_arguments)]
    fn book_ring(&self, fed: Option<Fed2>, mem: Option<u64>, t: Option<std::time::Instant>, attempts: &[Span], slot: usize, at: Option<&At>, program: u64, first: Option<First>, fallback: &'static str, refused: bool) {
        if fed.is_none() && !(refused && !attempts.is_empty()) {
            return;
        }
        let reader = t.is_some();
        // (The name: the first hole the command raised; else the cause of the unknown writer it raised; else what the caller calls it.)
        let (name, detail, addr) = first.map_or((fed.and_then(|f| f.cause).unwrap_or(fallback), None, 0), |f| (f.name, f.detail, f.addr));
        let (queue, seq, packet) = at.map_or((CP_QUEUE, Unrun::NO_CMD, 0), |a| (a.queue, a.seq, a.packet));
        let mut r = Refused {
            slot,
            queue,
            seq,
            packet,
            program,
            name,
            detail,
            id: 0,
            addr,
            flip: crate::gpu::FRAMES.load(Ordering::Relaxed),
            writer: None,
            would: fed.and_then(|f| f.would),
            ranges: fed.map_or(0, |f| f.ranges),
            cause: fed.and_then(|f| f.cause),
        };
        let bases: &[Span] = if refused { attempts } else { &[] };
        let mut ring = self.ring.lock();
        if let (true, Some(f)) = (reader, first) {
            r.writer = if is_image_reader(name) {
                // (A reader of an image names the levels and layers it read, `Hole::span`; one that names only the first level nothing
                // proved, `Hole::detail`, is matched on that level alone.)
                let read = f.span.or_else(|| {
                    let l = if name == hole::READ_BEFORE_WRITE || name == hole::IMAGE_CONTENTS_UNPROVEN { f.detail } else { None };
                    l.map(|l| Span { base: f.addr, lo: l, hi: l, first: 0, count: u32::MAX })
                });
                ring.image_link(f.addr, f.surface, read).or(mem.map(Link::Rseq)).or(Some(Link::Unbooked { addr: f.addr }))
            } else if is_memory_reader(name) {
                mem.map(Link::Rseq)
            } else {
                None
            };
        }
        // The root of a reader's hole, once per (name, address): the live line `hole ...` carries no root, so this names it (FL6-13).
        // Cost: for a refused reader only, one set lookup; the walk (at most `MAX_CHAIN` steps) runs for a new key alone.
        if reader && first.is_some() && is_reader(name) {
            match ROOT_LINES.lock().want(name, addr) {
                RootWant::Print => crate::info!("NFRAME LIVE {}", root_line(&r, &ring.walk(&r))),
                RootWant::Capped(n) => TOTALS.note(n),
                RootWant::Seen => {}
            }
        }
        ring.book(fed.map(|f| f.stamp), r, bases);
        if let Some(t) = t {
            LINKS.fetch_add(1, Ordering::Relaxed);
            LINK_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    /// The gfx queue's flip ends an epoch: the bindless table records into the next one, and the slots released in epochs every queue has
    /// finished (and no consumer call that began before the epoch's end is still running, `Flight`) are handed out again. Per flip: one lock
    /// of each queue's batch state, the epoch list and the table.
    fn end_epoch(&self, spine: &Spine) {
        let snap: [u64; MAX_QUEUES] = std::array::from_fn(|s| spine.recorded_through(s));
        let tick = self.flight.now();
        let (cur, complete) = self.epochs.lock().end_quiet(snap, tick, &|s| spine.done_value(s), &|t| self.flight.clear(t));
        // The windows' lifecycle pass (`winhost`): drops the cold windows under pressure, frees those whose epoch is complete.
        self.arena.win.end_epoch(cur, complete, spine.fatal().is_some());
        // The refusal ring of the epoch that ended is retired and the next one is current; the rings of the epochs that are complete are read
        // (the holes the resolver and the programs' refusal sites named are counted and logged as every hole is) and given back.
        if let Some(rings) = self.rings.get() {
            rings.rotate(cur.saturating_sub(1));
            if let Some(e) = complete {
                for h in rings.drain(e) {
                    note_ring_hole(&h);
                }
            }
        }
        if let Some(mut table) = super::bindless::existing() {
            table.set_frame(cur);
            if let Some(e) = complete {
                table.complete_through(e);
            }
        }
        // Retired surfaces whose last use every queue has finished (and no call that could hold them is running) are freed (VkImage, views,
        // memory): one take of the image store per flip and one pass over the retired list.
        let done = |s: usize| spine.done_value(s);
        let gate = RetireGate { life: self.arena.life(), done: &done };
        let gone = std::mem::take(&mut *GONE.lock());
        let mut g = self.lock_images();
        if !gone.is_empty() {
            // Surfaces over memory the game gave back are retired (their views leave the table, the image is freed once the queues are
            // done with it).
            let gone = merged(gone);
            self.words.forget(&gone);
            g.0.retire_ranges(&gone);
        }
        g.0.reap(&gate);
        drop(g);
        // The upload staging the queues have finished is freed (the store has just handed over what its last call held).
        if let Some(b) = self.staging.get() {
            b.reap();
        }
    }

    /// What the unrun book says of the word at `addr`: `refused_writer=` the command (seq) a skipped or refused command noted a
    /// write over it, `unknown_writers=` how many skipped commands since the last flip may have written anywhere. A report waits for
    /// the book a short while, not for ever. The waiting queue holds no lock and is stalled anyway; a report comes at most every few
    /// seconds per waiting queue.
    fn wait_note(&self, addr: u64) -> String {
        let Some(u) = self.book.book.try_read_for(std::time::Duration::from_millis(400)) else { return "unrun_book=busy".into() };
        let cover = u.log.iter().rev().find(|&&(s, e, _, _)| s <= addr && addr < e).map(|&(_, _, c, _)| c);
        format!(
            "refused_writer={} ranges_cover={} unknown_writers={} first_unknown={}",
            cover.map_or("none".to_string(), |c| if c == Unrun::NO_CMD { "cp_op".to_string() } else { c.to_string() }),
            u.ranges.overlaps(addr, addr + 4),
            u.unknown,
            u.first.unwrap_or("none")
        )
    }

    /// Notes a range the stream does not hold on the book (a CP operation that was not recorded).
    fn note_unrecorded(&self, r: GuestRange, slot: usize, spine: &Spine, why: &'static str) {
        let mut delta = Unrun { cmd: Unrun::NO_CMD, ..Unrun::default() };
        delta.note(r);
        self.book_command(&[], &[], &delta, slot, spine, None, 0, None, why, true);
    }

    /// A CP copy of `src` to `dst` was recorded. A source that a refused or skipped command is known to have written holds
    /// what that command would have made, not what the device will copy: the destination is noted as written by an unrun
    /// command (a CP operation, `Unrun::NO_CMD`), so every later reader of it, a wait included, sees it. (Unknown writers are
    /// not carried through copies: they would put every copy of the frame on the book.)
    ///
    /// The question "has a skipped command written the source" is asked of the word book first (its own leaf lock, shared with the
    /// readers): a copy of a source nothing skipped wrote, which is nearly every copy, takes no book lock at all. The word book holds
    /// every range the unrun book was given (`publish_into`, in the same write take as the note), so a "no" from it is the unrun book's
    /// "no"; past an overflow it says "yes" and the unrun book answers (`WordBook::covers`).
    fn note_copy(&self, src: GuestRange, dst: GuestRange, slot: usize, spine: &Spine) {
        if !self.words.covers(src.base, src.len) {
            return;
        }
        COPY_WORLD_TAKES.fetch_add(1, Ordering::Relaxed);
        let mut b = self.book.write();
        if !b.covers_known(src) {
            return;
        }
        let mut delta = Unrun { cmd: Unrun::NO_CMD, ..Unrun::default() };
        delta.note(dst);
        let fed = self.publish_into(&mut b, &delta, slot, spine);
        self.book_ring(fed, None, None, &[], slot, None, 0, None, "cp_copy_of_unrun_source", true);
    }

    /// The `NFRAME LIVE LOCKS` row: the short locks that replaced the world lock, what each queue's calls count, and what the engine refused
    /// or deferred for being a shared engine. `world_takes` is 0 by construction (there is no world lock). All of it is counted always (a take
    /// is one relaxed add; the waits are timed where a thread blocks anyway, `flipstats`).
    fn locks_row(&self) -> String {
        let flips = self.counts.flips.load(Ordering::Relaxed);
        let flip_us = self.counts.flip_us.load(Ordering::Relaxed);
        let flip_ms_mean = if flips == 0 { 0.0 } else { flip_us as f64 / flips as f64 / 1000.0 };
        let st = &self.book.stats;
        let mut rec = String::new();
        for s in 0..MAX_QUEUES {
            let n = self.counts.calls[s].load(Ordering::Relaxed);
            if n != 0 {
                rec.push_str(&format!(" rec_calls_q{s}={n}"));
            }
        }
        format!(
            "NFRAME LIVE LOCKS world_takes=0 {} {} {} flips={flips} flip_ms_mean={flip_ms_mean:.3}{rec} ebr_deferred={} draw_lanes_made={}",
            st.img.text("img"),
            st.book_r.text("book_r"),
            st.book_w.text("book_w"),
            lockstat::EBR_DEFERRED.load(Ordering::Relaxed),
            self.counts.draw_lanes.load(Ordering::Relaxed)
        )
    }

    /// One consumer call of the queue (one relaxed add; no clock is read for it).
    fn call_time(&self, slot: usize) {
        self.counts.calls[slot].fetch_add(1, Ordering::Relaxed);
    }
}

/// The image store behind its own short lock, as one queue's [`ImageStore`]: every method takes the lock, forwards to the store and
/// lets go (the lock is held for one method, never across a consumer call). A surface another queue's reshape replaces while this queue's
/// call holds it is not refused here: the reshape is ordered on the GPU (the copy waits for every queue's recorded use of the old image),
/// the old image is buried, and a later use of it by this call is refused by name (`surface_used_after_reshape`, `imagelife`). The queue's
/// recorder is the caller's own (`Io`), so a method that records takes this lock inside the recorder's.
pub struct LockedImages {
    shared: Arc<LiveShared>,
    slot: usize,
    /// The call fetched a surface (the store lists the ones it fetched for writing, `take_attempted`).
    fetched: bool,
    /// The call named a surface a refused or skipped writer would have written (the store lists it for the host's book).
    touched: bool,
    /// The surface spans the last finished call fetched for writing or would have written, and the ones its recorded work went into
    /// (`ImageStore::take_attempted`; two buffers, reused).
    attempts: Vec<Span>,
    wrote: Vec<Span>,
    /// Rule P1's arming of this queue's dispatch (`ImageStore::refill_overwrite`) when the store asked for the rectangles (a cell of the view is
    /// owed a refill): the T# and the rectangles. The one store is shared by every queue and its lock is let go between calls, so the store's own
    /// `armed` list (taken by the next bind of any queue) is never left set across calls: this queue arms it again, under the same lock, right before
    /// the bind that is meant to take it (`texture`, `texture_used`). None while nothing is owed (the common case: nothing is kept).
    armed: Option<([u32; 8], Vec<(u32, super::images::CoverRect)>)>,
    /// The command (`At::cmd`) this queue's consumer call serves (`Unrun::NO_CMD` outside one): every method that books a write tells the
    /// store this and the queue's slot first, under the lock it takes for that method (another queue's call may have set both since).
    cmd: u64,
}

impl LockedImages {
    pub fn new(shared: Arc<LiveShared>, slot: usize) -> LockedImages {
        LockedImages { shared, slot, fetched: false, touched: false, attempts: Vec::new(), wrote: Vec::new(), cmd: Unrun::NO_CMD, armed: None }
    }

    /// Arms the store again, under the lock the caller holds, for the bind that follows: the cells this queue's dispatch is proven to overwrite whole.
    fn rearm(armed: &mut Option<([u32; 8], Vec<(u32, super::images::CoverRect)>)>, g: &mut Guarded) {
        if let Some((t, rects)) = armed.take() {
            g.0.refill_overwrite(&t, &|| rects.clone());
        }
    }

    /// Tells the store, which every queue shares, whose call it serves: the queue's slot (the spans a write books are listed for this
    /// queue's `take_attempted`) and the call's command key (`set_command`: the store's `bound_writer` guard, `surface_alias`, names the
    /// command that bound a surface for writing). Cost: two field stores under the lock the method already holds.
    fn caller(&self, store: &mut dyn ImageStore) {
        store.live_caller(self.slot);
        store.set_command(self.cmd);
    }

    /// A call that was skipped or refused and may have written where no bounded range says (`Unrun::unknown`, a device-ranged write):
    /// no fill proof of the store holds any more (`memory_write_unknown`, as the replay's `with_ctx` does after such a command). One
    /// compare of two counters when it did not; one take of the store when it did.
    pub fn void_unknown(&mut self, delta: &Unrun) {
        if delta.unknown > 0 && delta.unbounded == 0 && delta.ranged == 0 {
            // fixlive5b: every unknown cause of the call had a bounded reach (`Unrun::raise_with`): the store keeps where, not "anywhere".
            self.shared.lock_images().0.memory_write_unknown_reach(&delta.reach);
        } else if delta.unknown > 0 || delta.ranged > 0 {
            self.shared.lock_images().0.memory_write_unknown();
        }
    }

    /// The consumer call ended, in one take of the image store (none when the call touched no surface): the bases it fetched for writing or
    /// would have written are listed (`attempted`).
    pub fn finish(&mut self) {
        // (Outside a call the store is told no command: a CP operation is `Unrun::NO_CMD`.)
        self.cmd = Unrun::NO_CMD;
        self.attempts.clear();
        self.wrote.clear();
        if self.fetched || self.touched {
            let mut g = self.shared.lock_images();
            g.0.take_attempted(self.slot, &mut self.attempts, &mut self.wrote);
            self.fetched = false;
            self.touched = false;
        }
    }

    /// The surface spans the call `finish` ended fetched for writing or would have written.
    pub fn attempted(&self) -> &[Span] {
        &self.attempts
    }

    /// The surface spans the call `finish` ended recorded work into.
    pub fn written(&self) -> &[Span] {
        &self.wrote
    }

    /// The consumer call ended.
    pub fn release(&mut self) {
        self.armed = None;
        self.finish();
    }

    /// A fetch's answer: a surface it returns marks the call as one that fetched.
    fn fetched(fetched: &mut bool, r: Result<Surface, &'static str>) -> Result<Surface, &'static str> {
        if r.is_ok() {
            *fetched = true;
        }
        r
    }
}

impl ImageStore for LockedImages {
    fn texture(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        Self::rearm(&mut self.armed, &mut g);
        // The game's map changes since the last fetch (the change feed's poll at the start of a submission) reach the store with this fetch's recorder.
        if self.shared.maps_waiting() {
            g.0.map_work(io);
        }
        let r = g.0.texture(io, tsharp, write);
        Self::fetched(&mut self.fetched, r)
    }

    fn texture_used(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Result<Surface, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        Self::rearm(&mut self.armed, &mut g);
        // The game's map changes since the last fetch (the change feed's poll at the start of a submission) reach the store with this fetch's recorder.
        if self.shared.maps_waiting() {
            g.0.map_work(io);
        }
        let r = g.0.texture_used(io, tsharp, write, uses);
        Self::fetched(&mut self.fetched, r)
    }

    fn set_run_all(&mut self, on: bool) {
        self.shared.lock_images().0.set_run_all(on)
    }

    fn uav_span_words(&self, tsharp: &[u32; 8], write: bool) -> Result<Option<[u32; 8]>, &'static str> {
        self.shared.lock_images().0.uav_span_words(tsharp, write)
    }

    fn register_clear_words_changed(&self, regs: &Regs) -> bool {
        self.shared.lock_images().0.register_clear_words_changed(regs)
    }

    fn take_stand_ins(&mut self) -> Vec<(String, u64)> {
        self.shared.lock_images().0.take_stand_ins()
    }

    fn texture_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        // The game's map changes since the last fetch (the change feed's poll at the start of a submission) reach the store with this fetch's recorder.
        if self.shared.maps_waiting() {
            g.0.map_work(io);
        }
        let r = g.0.texture_copy(io, tsharp, uses);
        Self::fetched(&mut self.fetched, r)
    }

    fn color_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32) -> Result<Surface, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        let r = g.0.color_target(io, regs, slot);
        Self::fetched(&mut self.fetched, r)
    }

    fn color_pass_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(super::images::CoverRect, u32)>)
        -> Result<(Surface, Option<super::images::ColorClearJob>), &'static str>
    {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        let (surface, clear) = g.0.color_pass_target(io, regs, slot, begin)?;
        Self::fetched(&mut self.fetched, Ok(surface)).map(|surface| (surface, clear))
    }

    fn claim_attachment_clears(&mut self, colors: &[super::images::ColorClearJob], depth: Option<&super::images::DepthClearJob>)
        -> Result<super::targets::DepthLoad, &'static str>
    {
        self.shared.lock_images().0.claim_attachment_clears(colors, depth)
    }

    fn begin_color_pass(
        &mut self, loads: &[Option<super::draw::color_pass::Read>], area: super::images::CoverRect,
        colors: &[super::images::ColorClearJob], depth: Option<&super::images::DepthClearJob>,
        begin: &mut dyn FnMut(super::targets::DepthLoad),
    ) -> Result<super::targets::DepthLoad, &'static str> {
        self.shared.lock_images().0.begin_color_pass(loads, area, colors, depth, begin)
    }

    fn finish_color_clears(&mut self, clears: &[super::images::ColorClearJob], end: Option<&Arc<super::draw::color_pass::End>>) {
        self.shared.lock_images().0.finish_color_clears(clears, end);
    }

    fn refuse_color_area(&mut self, base: u64, level: u32, layers: (u32, u32), area: super::images::CoverRect) {
        self.shared.lock_images().0.refuse_color_area(base, level, layers, area);
    }

    fn record_color_resolve(&mut self, surface: Surface, level: u32, layer: u32, at: At) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.record_color_resolve(surface, level, layer, at);
    }

    fn record_color_stores(&mut self, writes: &[Option<super::draw::color_pass::Read>], end: &Arc<super::draw::color_pass::End>, at: At) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.record_color_stores(writes, end, at);
    }

    fn depth_target(&mut self, io: &mut Io<'_>, regs: &Regs) -> Result<Surface, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        let r = g.0.depth_target(io, regs);
        Self::fetched(&mut self.fetched, r)
    }

    fn depth_preflight(&self, rec: &dyn Recorder, regs: &Regs, range: Subresources, pattern: DepthPattern, custom: bool, caps: crate::gpu::native_pass::direct::device::Capabilities) -> Result<(), &'static str> {
        self.shared.lock_images().0.depth_preflight(rec, regs, range, pattern, custom, caps)
    }

    fn depth_target_draw(&mut self, io: &mut Io<'_>, regs: &Regs, pattern: Option<(DepthPattern, bool)>, defer: bool) -> Result<(Surface, Option<super::images::DepthClearJob>), &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        let (surface, clear) = g.0.depth_target_draw(io, regs, pattern, defer)?;
        Self::fetched(&mut self.fetched, Ok(surface)).map(|surface| (surface, clear))
    }

    fn claim_depth_clear(&mut self, clear: &super::images::DepthClearJob) -> Result<super::targets::DepthLoad, &'static str> {
        self.shared.lock_images().0.claim_depth_clear(clear)
    }

    fn finish_depth_clear(&mut self, clear: super::images::DepthClearJob) {
        self.shared.lock_images().0.finish_depth_clear(clear);
    }

    fn sampler(&mut self, ssharp: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        self.shared.lock_images().0.sampler(ssharp)
    }

    fn sampler_used(&mut self, ssharp: &[u32; 4], uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        self.shared.lock_images().0.sampler_used(ssharp, uses)
    }

    fn sampler_compare(&mut self, ssharp: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        self.shared.lock_images().0.sampler_compare(ssharp, compare, uses)
    }

    fn depth_compare_format(&mut self, _format: vk::Format) -> bool {
        self.shared.lock_images().0.depth_compare_format(_format)
    }

    fn depth_plane_view(&mut self, base: u64, aspect: vk::ImageAspectFlags, layers: (u32, u32), arrayed: bool) -> Result<Surface, &'static str> {
        self.shared.lock_images().0.depth_plane_view(base, aspect, layers, arrayed)
    }

    fn written(&self, base: u64) -> Option<Surface> {
        self.shared.lock_images().0.written(base)
    }

    fn display_source(&self, base: u64) -> Result<Option<Surface>, &'static str> {
        self.shared.lock_images().0.display_source(base)
    }

    fn held(&self, base: u64) -> Option<Surface> {
        self.shared.lock_images().0.held(base)
    }

    fn grown(&self) -> u64 {
        self.shared.lock_images().0.grown()
    }

    fn mark_written(&mut self, base: u64) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written(base)
    }

    fn memory_written(&mut self, r: GuestRange) {
        self.shared.lock_images().0.memory_written(r)
    }

    fn skipped_wrote(&mut self, r: GuestRange, image: bool, over: &[(u64, u64)]) {
        self.shared.lock_images().0.skipped_wrote(r, image, over)
    }

    fn memory_write_unknown(&mut self) {
        self.shared.lock_images().0.memory_write_unknown()
    }

    fn memory_write_unknown_reach(&mut self, reach: &crate::gpu::native_frame::issue::arena::RangeSet) {
        self.shared.lock_images().0.memory_write_unknown_reach(reach)
    }

    fn unrun_texture_write(&mut self, tsharp: &[u32; 8]) {
        self.shared.lock_images().0.unrun_texture_write(tsharp)
    }

    fn unrun_target_write(&mut self, regs: &Regs, color_slot: Option<u32>) {
        self.shared.lock_images().0.unrun_target_write(regs, color_slot)
    }

    fn target_meta_written(&mut self, regs: &Regs, slot: u32) {
        self.shared.lock_images().0.target_meta_written(regs, slot)
    }

    fn arm_color_word(&mut self, regs: &Regs, slot: u32, export: (bool, u8, [u32; 4]), cover: Option<bool>) {
        self.shared.lock_images().0.arm_color_word(regs, slot, export, cover)
    }

    fn disarm_color_words(&mut self) {
        self.shared.lock_images().0.disarm_color_words()
    }

    fn color_cover_why(&mut self, why: &'static str) {
        self.shared.lock_images().0.color_cover_why(why)
    }

    fn image_word_partner(&self, base: u64) -> bool {
        self.shared.lock_images().0.image_word_partner(base)
    }

    fn arm_image_word(&mut self, base: u64, word: u32) {
        self.shared.lock_images().0.arm_image_word(base, word)
    }

    fn image_fill_refused(&mut self, why: &'static str) {
        self.shared.lock_images().0.image_fill_refused(why)
    }

    fn color_word_partner(&self, regs: &Regs) -> bool {
        self.shared.lock_images().0.color_word_partner(regs)
    }

    fn memory_filled(&mut self, io: &mut Io<'_>, r: GuestRange, byte: u8) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.memory_filled(io, r, byte)
    }

    fn meta_filled(&mut self, r: GuestRange, word: u32) {
        self.shared.lock_images().0.meta_filled(r, word)
    }

    fn note_fill(&mut self, line: String) {
        self.shared.lock_images().0.note_fill(line)
    }

    fn fill_notes(&self) -> Vec<String> {
        self.shared.lock_images().0.fill_notes()
    }

    fn refused_write(&mut self, base: u64) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_write(base);
        self.touched = true;
    }

    fn mark_written_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written_levels(base, lo, hi, layers)
    }

    fn mark_written_layers(&mut self, base: u64, layers: (u32, u32)) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written_layers(base, layers)
    }

    fn refused_write_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_write_levels(base, lo, hi, layers);
        self.touched = true;
    }

    fn refused_write_layers(&mut self, base: u64, layers: (u32, u32)) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refused_write_layers(base, layers);
        self.touched = true;
    }

    fn unproven_contents(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32)> {
        self.shared.lock_images().0.unproven_contents(base, lo, hi, layers)
    }

    fn held_srgb_image(&self, base: u64, visit: &mut super::images::HeldSrgbVisitor<'_>) -> bool {
        self.shared.lock_images().0.held_srgb_image(base, visit)
    }

    fn survey_texture(&self, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Vec<&'static str> {
        self.shared.lock_images().0.survey_texture(tsharp, write, uses)
    }

    fn survey_sampler(&self, ssharp: &[u32; 4], uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Option<&'static str> {
        self.shared.lock_images().0.survey_sampler(ssharp, uses)
    }

    fn survey_sampler_compare(&self, ssharp: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Option<&'static str> {
        self.shared.lock_images().0.survey_sampler_compare(ssharp, compare, uses)
    }

    fn unproven_contents_why(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        self.shared.lock_images().0.unproven_contents_why(base, lo, hi, layers)
    }

    /// The command this queue's call serves: kept here and handed to the store with the slot by each method that books a write
    /// (`caller`), so a fetch another queue made between two methods cannot give the write the wrong command or the wrong slot.
    fn set_command(&mut self, seq: u64) {
        self.cmd = seq;
    }

    fn dump_facts(&self, base: u64, level: u32, layer: u32) -> Option<DumpFacts> {
        self.shared.lock_images().0.dump_facts(base, level, layer)
    }

    fn compare_facts(&self, base: u64) -> Option<CompareFacts> {
        self.shared.lock_images().0.compare_facts(base)
    }

    fn command_reads(&self) -> std::collections::BTreeMap<u64, std::collections::BTreeSet<u64>> {
        self.shared.lock_images().0.command_reads()
    }

    fn start_holes(&self, base: u64) -> Vec<Hole> {
        self.shared.lock_images().0.start_holes(base)
    }

    fn depth_start_holes(&self, base: u64, layers: (u32, u32), stencil: bool) -> Vec<super::issue::seam::Hole> {
        self.shared.lock_images().0.depth_start_holes(base, layers, stencil)
    }

    fn group_refill_owed(&self, uses: &[super::issue::seam::RefillUse], depth: Option<Surface>) -> bool {
        self.shared.lock_images().0.group_refill_owed(uses, depth)
    }

    fn depth_planned(&self, regs: &Regs) -> bool {
        self.shared.lock_images().0.depth_planned(regs)
    }

    fn carry_note(&self) -> Option<String> {
        self.shared.lock_images().0.carry_note()
    }

    fn held_bytes(&self) -> u64 {
        self.shared.lock_images().0.held_bytes()
    }

    fn settled(&mut self, _rec: &mut dyn Recorder) {
        self.shared.lock_images().0.settled(_rec)
    }

    fn begin_frame(&mut self, f: &FrameStart) {
        self.shared.lock_images().0.begin_frame(f)
    }

    fn held_ranges(&self) -> Vec<(u64, u64)> {
        self.shared.lock_images().0.held_ranges()
    }

    fn set_live_retire(&mut self) {
        self.shared.lock_images().0.set_live_retire()
    }

    fn retire_ranges(&mut self, gone: &[(u64, u64)]) {
        self.shared.lock_images().0.retire_ranges(gone)
    }

    fn reap(&mut self, gate: &dyn super::issue::seam::RetireGate) {
        self.shared.lock_images().0.reap(gate)
    }

    fn written_bases(&self) -> BTreeSet<u64> {
        self.shared.lock_images().0.written_bases()
    }

    fn written_ranges(&self) -> super::issue::arena::RangeSet {
        self.shared.lock_images().0.written_ranges()
    }

    fn guest_cut(&self, arena: &dyn Arena, base: u64) -> Option<u64> {
        self.shared.lock_images().0.guest_cut(arena, base)
    }

    fn guest_sync_owed(&self, arena: &dyn Arena, r: GuestRange) -> bool {
        self.shared.lock_images().0.guest_sync_owed(arena, r)
    }

    fn guest_sync_refusal(&self, arena: &dyn Arena, r: GuestRange) -> Option<&'static str> {
        self.shared.lock_images().0.guest_sync_refusal(arena, r)
    }

    fn sync_to_arena(&mut self, io: &mut Io<'_>, r: GuestRange) -> Result<u32, &'static str> {
        let mut g = self.shared.lock_images();
        // (The sync's staging is tied to this queue's timeline: `stagingretire`.)
        g.0.live_caller(self.slot);
        g.0.sync_to_arena(io, r)
    }

    fn guest_syncs(&self) -> (u64, u64) {
        self.shared.lock_images().0.guest_syncs()
    }

    /// The pre-draw copy of a plane of the depth target the draw also writes (the strict path; the store's own refusal when it cannot hold it).
    fn texture_pre_draw_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        let r = g.0.texture_pre_draw_copy(io, tsharp, uses);
        Self::fetched(&mut self.fetched, r)
    }

    /// The feedback loop's usage is the image's own: the store marks it (the draw lane's retry makes the image again).
    fn want_feedback(&mut self, base: u64) -> crate::gpu::native_frame::issue::seam::FeedbackAsk {
        self.shared.lock_images().0.want_feedback(base)
    }

    /// The write's proven cover reaches the store as it is (the trait default would book `Must::Whole` for every write).
    fn mark_depth_cover(&mut self, base: u64, level: u32, layers: (u32, u32), aspects: vk::ImageAspectFlags, must: crate::gpu::native_frame::images::Must) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_depth_cover(base, level, layers, aspects, must);
    }

    fn mark_written_cover(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: crate::gpu::native_frame::images::Must) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.mark_written_cover(base, lo, hi, layers, must)
    }

    fn stencil_db_write(&mut self, base: u64, layers: (u32, u32), compress_disabled: bool) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.stencil_db_write(base, layers, compress_disabled)
    }

    fn stencil_decompress_wanted(&self, regs: &Regs) -> bool {
        self.shared.lock_images().0.stencil_decompress_wanted(regs)
    }

    fn stencil_decompressed(&mut self, regs: &Regs) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.stencil_decompressed(regs)
    }

    fn stencil_expand_refused(&mut self, why: &'static str) {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.stencil_expand_refused(why)
    }

    fn survey_color_target(&self, regs: &Regs, slot: u32, layers: u32, area: super::images::CoverRect) -> Option<Vec<Hole>> {
        self.shared.lock_images().0.survey_color_target(regs, slot, layers, area)
    }

    fn color_pass_holes(&self, requests: &[Option<super::draw::color_pass::Read>], area: super::images::CoverRect) -> Vec<Vec<Hole>> {
        self.shared.lock_images().0.color_pass_holes(requests, area)
    }

    fn color_load_holes(&self, surface: &Surface, layers: (u32, u32), rect: super::images::CoverRect) -> Vec<Hole> {
        self.shared.lock_images().0.color_load_holes(surface, layers, rect)
    }

    fn log_read(&self, base: u64, line: &dyn Fn() -> String) {
        self.shared.lock_images().0.log_read(base, line)
    }

    fn live_caller(&mut self, slot: usize) {
        self.shared.lock_images().0.live_caller(slot)
    }

    fn set_live_life(&mut self, life: Arc<super::imagelife::ImageLife>) {
        self.shared.lock_images().0.set_live_life(life)
    }

    fn preserve_sparse_depth(&mut self, io: &mut Io<'_>, change: &super::images::sparse::feed::ImageChange) -> bool {
        self.shared.lock_images().0.preserve_sparse_depth(io, change)
    }

    fn abandon_sparse_depth(&mut self) {
        self.shared.lock_images().0.abandon_sparse_depth();
    }

    fn apply_sparse_depth(&mut self, io: &mut Io<'_>, changes: &[super::images::sparse::feed::ImageChange]) {
        self.shared.lock_images().0.apply_sparse_depth(io, changes);
    }

    fn attach_sparse(&mut self, host: Option<super::images::sparse::host::SharedBinder>, lane: Arc<super::images::sparse::feed::SparseLane>, pending: Arc<super::images::sparse::host::PendingMaps>) {
        self.shared.lock_images().0.attach_sparse(host, lane, pending)
    }

    fn map_work(&mut self, io: &mut Io<'_>) {
        self.shared.lock_images().0.map_work(io)
    }

    fn set_live_flight(&mut self, flight: Arc<super::lockstat::Flight>) {
        self.shared.lock_images().0.set_live_flight(flight)
    }

    fn track_writers(&mut self) {
        self.shared.lock_images().0.track_writers()
    }

    fn take_attempted(&mut self, slot: usize, attempted: &mut Vec<Span>, written: &mut Vec<Span>) {
        self.shared.lock_images().0.take_attempted(slot, attempted, written)
    }

    fn refill_watch_begin(&mut self) {
        self.shared.lock_images().0.refill_watch_begin()
    }

    fn refill_watch_end(&mut self) -> Vec<super::issue::seam::RefillUse> {
        self.shared.lock_images().0.refill_watch_end()
    }

    fn refill_for_slots(&mut self, io: &mut Io<'_>) -> Result<(), &'static str> {
        let mut g = self.shared.lock_images();
        self.caller(&mut *g.0);
        g.0.refill_for_slots(io)
    }

    fn refill_owed(&self, uses: &[super::issue::seam::RefillUse]) -> bool {
        self.shared.lock_images().0.refill_owed(uses)
    }

    /// Rule P1 on the live host: the same call the saved-frame host makes, kept per queue (see `LockedImages::armed`). Cost: one lock and, while nothing
    /// is marked, one emptiness test; the rectangles are asked (and kept) only when a cell of the view is owed.
    fn refill_overwrite(&mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, super::images::CoverRect)>) {
        self.armed = None;
        let asked: std::cell::RefCell<Option<Vec<(u32, super::images::CoverRect)>>> = std::cell::RefCell::new(None);
        let mut g = self.shared.lock_images();
        g.0.refill_overwrite(tsharp, &|| {
            let v = rects();
            *asked.borrow_mut() = Some(v.clone());
            v
        });
        if let Some(v) = asked.into_inner() {
            // The store armed its list for the next bind of any queue: take it back, and keep the arming here.
            g.0.refill_overwrite(tsharp, &Vec::new);
            self.armed = Some((*tsharp, v));
        }
    }

    fn refill_overwritten(&mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, super::images::CoverRect)>) {
        self.armed = None;
        self.shared.lock_images().0.refill_overwritten(base, level, rects)
    }
}

/// One game queue's live side: its recorder, its hole log and its CP operations (the reader's [`LiveCp`]).
pub struct LiveQueue {
    shared: Arc<LiveShared>,
    spine: Arc<Spine>,
    slot: usize,
    gfx: bool,
    rec: Arc<Mutex<SpineRecorder>>,
    holes: Arc<Mutex<HoleLog>>,
    /// The queue's draw lane (shared with its draw hook and dispatch sink): the flip moves it to the next frame.
    draw: DrawCell,
    /// The gfx queue's present ring (`livepresent`); no use on another queue.
    present: Mutex<super::livepresent::Presenter>,
    /// The reader's refusals as they stood at the last submission end (after the consumers' holes were merged into them): what is new at
    /// the next one is the reader's own stops (`lr::count`). Touched by the queue's reader at a submission end only.
    stops_seen: Mutex<super::Skips>,
}

/// Runs of adjacent ascending addresses of `words`: (address, values).
fn runs(words: &[(u64, u32)]) -> Vec<(u64, Vec<u32>)> {
    let mut out: Vec<(u64, Vec<u32>)> = Vec::new();
    for &(a, v) in words {
        match out.last_mut() {
            Some((base, vals)) if *base + 4 * vals.len() as u64 == a => vals.push(v),
            _ => out.push((a, vec![v])),
        }
    }
    out
}

impl LiveQueue {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.shared.arena.locate(r)
    }

    /// A CP write over `ranges`, recorded or not: a fill the image store proved over them no longer holds (`memory_written`, as the replay's
    /// `cp_op` calls it before every CP operation). One take of the image store for all of them; the store's answer is a range test of its
    /// proofs.
    fn void_fills(&self, ranges: &[GuestRange]) {
        if ranges.is_empty() {
            return;
        }
        let mut g = self.shared.lock_images();
        for &r in ranges {
            g.0.memory_written(r);
        }
    }

    fn unrecorded(&self, r: GuestRange, why: &'static str) -> &'static str {
        self.shared.note_unrecorded(r, self.slot, &self.spine, why);
        self.holes.lock().note(why, 1);
        why
    }
}

impl super::lodfeed::LodSink for LiveQueue {
    /// The packet is a point in this queue's stream: the kernel that writes the game's entries and resets the feedback buffer is recorded here,
    /// behind the draws and dispatches that counted before it. An interval with a taint writes nothing (reset only) and the packet is skipped
    /// by the taint's name, the range of the game's buffer on the book as not written (a read of it stops, as a read of a refused writer's).
    ///
    /// A packet that is refused (a queue that is not the graphics queue, words no source gives a meaning, no kernel) books the part of the
    /// game's buffer the packet named as not written (a read of it stops by the refusal's name) and notes `lod_stats_after_refused_packet`
    /// into the interval: the feedback buffer was not reset, so the next packet's counts span both. Per packet (about one a frame): one
    /// decode, at most 32 interval entries compared, one `done_value` load for each entry of another queue.
    fn lod_stats(&self, addr: u64, size: u32, flags: u32) -> Result<(), &'static str> {
        use super::lodfeed as lod;
        if addr == 0 {
            return Ok(());
        }
        // The part of the game's buffer the packet named (a refused packet writes none of it).
        let named = GuestRange { base: addr, len: u64::from(size).min(rdna::translate::lodfeed::GAME_BYTES) };
        let refused = |why: &'static str| {
            if named.len != 0 {
                self.unrecorded(named, why);
            }
            Err(why)
        };
        // PAL defines GET_LOD_STATS in the ME (graphics engine) packet header only; the MEC (compute) header has no such packet.
        if !self.gfx {
            lod::taint(lod::packet_name::AFTER_REFUSED);
            return refused(lod::packet_name::NOT_GRAPHICS_QUEUE);
        }
        let plan = match lod::plan_process_packet(addr, size, flags, self.slot, &|q| self.spine.done_value(q)) {
            Ok(Some(plan)) => plan,
            Ok(None) => return Ok(()),
            Err(why) => return refused(why),
        };
        let d = GuestRange { base: addr, len: rdna::translate::lodfeed::GAME_BYTES };
        // A report that keeps the counters, over an interval that is tainted: nothing to write and nothing to reset. The game's range stays as it
        // was and is on the books as not written, by the taint's name (the interval keeps the taint, `Interval::peek_for`).
        if !plan.runs() {
            return Err(self.unrecorded(d, plan.taints.first().copied().unwrap_or(lod::name::FLAGS)));
        }
        let ring = self.shared.rings.get().map_or(0, |r| r.current().addr);
        let done = (|| {
            let b = self.locate(d)?;
            self.rec.lock().cp_lod_stats(b, &plan, ring)
        })();
        match done {
            Ok(()) => {
                self.shared.cut_fresh(&self.spine);
                match plan.taints.first() {
                    Some(why) => Err(self.unrecorded(d, *why)),
                    None => Ok(()),
                }
            }
            Err(n) => {
                lod::packet_refused();
                Err(self.unrecorded(d, n))
            }
        }
    }
}

impl LiveCp for LiveQueue {
    fn recording(&self) -> bool {
        self.spine.holds_work(self.slot)
    }

    fn before_submission(&self) {
        self.shared.sparse_submission(&self.spine, &self.holes);
    }

    fn stream_words(&self, words: &[(u64, u32)], label: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop> {
        // Each run of adjacent words is one update of the game's memory in the stream (the stream is their one writer).
        let mut recorded = 0;
        let mut refused = None;
        let rs = runs(words);
        let spans: Vec<GuestRange> = rs.iter().map(|(a, v)| GuestRange { base: *a, len: 4 * v.len() as u64 }).collect();
        self.void_fills(&spans);
        for (addr, vals) in rs {
            let r = GuestRange { base: addr, len: 4 * vals.len() as u64 };
            let done = (|| {
                let b = self.locate(r)?;
                self.rec.lock().cp_write(b, &vals)
            })();
            if let Err(n) = done {
                refused = Some(self.unrecorded(r, if n == hole::ARENA_GAP { name::CP_NOT_RECORDED } else { n }));
                break;
            }
            recorded += vals.len();
        }
        if recorded == 0 {
            return Ok(StreamWords { recorded, batch: None, refused });
        }
        let taken = words[..recorded].to_vec();
        let batch = self.spine.book_stream_words(self.slot, taken, if recorded == words.len() { label } else { None })?;
        self.shared.arena.note_cp_words(&words[..recorded], self.slot, batch);
        self.shared.cut_fresh(&self.spine);
        Ok(StreamWords { recorded, batch: Some(batch), refused })
    }

    fn cpu_words(&self, words: &[(u64, u32)], batch: u64, stream: bool) -> Result<(), &'static str> {
        self.shared.arena.note_cp_words(words, self.slot, batch);
        self.shared.cut_fresh(&self.spine);
        let rs = runs(words);
        let spans: Vec<GuestRange> = rs.iter().map(|(a, v)| GuestRange { base: *a, len: 4 * v.len() as u64 }).collect();
        self.void_fills(&spans);
        if !stream {
            return Ok(());
        }
        for (addr, vals) in rs {
            let r = GuestRange { base: addr, len: 4 * vals.len() as u64 };
            let done = (|| {
                let b = self.locate(r)?;
                self.rec.lock().cp_write(b, &vals)
            })();
            if let Err(n) = done {
                return Err(self.unrecorded(r, if n == hole::ARENA_GAP { name::CP_NOT_RECORDED } else { n }));
            }
        }
        // (The stream wrote them at their place: this queue's later GPU reads of them are ordered after that write.)
        self.spine.mark_streamed(self.slot, batch, words);
        Ok(())
    }

    fn copy(&self, dst: u64, src: u64, bytes: u64) -> Result<(), &'static str> {
        let (s, d) = (GuestRange { base: src, len: bytes }, GuestRange { base: dst, len: bytes });
        self.void_fills(&[d]);
        let done = (|| {
            let (sb, db) = (self.locate(s)?, self.locate(d)?);
            self.rec.lock().cp_copy(sb, db)
        })();
        if done.is_ok() {
            self.shared.cut_fresh(&self.spine);
            self.shared.note_copy(s, d, self.slot, &self.spine);
        }
        done.map_err(|n| self.unrecorded(d, n))
    }

    fn fill(&self, dst: u64, value: u32, bytes: u64) -> Result<(), &'static str> {
        let d = GuestRange { base: dst, len: bytes };
        self.void_fills(&[d]);
        let done = (|| {
            let b = self.locate(d)?;
            self.rec.lock().cp_fill(b, value)
        })();
        if done.is_ok() {
            self.shared.cut_fresh(&self.spine);
            // ALIAS-07b: the DMA fill's word over a depth target's HTILE (`void_fills` reported the write first).
            if bytes != 0 {
                self.shared.lock_images().0.meta_filled(d, value);
            }
        }
        done.map_err(|n| self.unrecorded(d, n))
    }

    fn stamp(&self, top: bool) -> Result<u64, &'static str> {
        self.rec.lock().cp_stamp(top)
    }

    fn before_flip(&self, info: &FlipInfo) -> Option<super::livepresent::Ticket> {
        // Only the gfx queue's flip, and only with a present worker to show the picture.
        if !self.gfx || !super::present::started() {
            return None;
        }
        // A call of this queue like a consumer's: the surface it names is not freed before the copy is recorded (`Flight`).
        let _call = InCall::new(&self.shared.flight, self.slot);
        let mut rec = self.rec.lock();
        self.shared.leaf.close();
        let surface = match self.shared.lock_images().0.display_source(info.address) {
            Ok(surface) => surface,
            Err(why) => {
                self.holes.lock().note(why, 1);
                return None;
            }
        };
        let t = self.present.lock().prepare(surface, info, &mut *rec, &self.shared.leaf);
        t.ok()
    }

    fn flip(&self) {
        let t = self.gfx.then(std::time::Instant::now);
        if self.gfx && self.shared.flip() {
            self.holes.lock().note(name::UNRUN_UNKNOWN_EARLIER_FLIP, 1);
        }
        if self.gfx {
            self.shared.end_epoch(&self.spine);
            // The draw lane's frame (L4): its instance and state are dropped (the batch ended at the flip) and its device moves to the next
            // frame's resources, once the device has finished them.
            if let Some(SendDraw(draw)) = self.draw.lock().as_mut() {
                draw.flip();
            }
            // Holes past the line cap: one totals line per flip (a lock of the leaf map and nothing else when there were none).
            if let Some(line) = TOTALS.take_line(crate::gpu::FRAMES.load(Ordering::Relaxed)) {
                crate::info!("{line}");
            }
        }
        // The counted write-watch probe (off unless DS_LIVE_WW_PROBE=1): one cached bool read per flip when off.
        if self.gfx && super::wwprobe::on() {
            if let Some(w) = LIVE_WINDOWS.get() {
                super::wwprobe::flip(&w.ranges(), &|| self.shared.lock_images().0.held_ranges());
            }
        }
        if let Some(t) = t {
            self.shared.counts.flips.fetch_add(1, Ordering::Relaxed);
            self.shared.counts.flip_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }

    fn end_submission(&self, skips: &mut super::Skips) {
        // The reader's own stops since the last submission end (its `skips` only grow) are holes of the census count; the holes the
        // consumers named were counted when they were named (`HoleLog::note`) and are merged below, after the stops are told apart.
        let stops = if skips.is_empty() { None } else { Some(skips.since(&self.stops_seen.lock())) };
        for (n, c) in self.holes.lock().take() {
            skips.note_count(n, c);
        }
        // Named apart from the holes: GPU reads refused over a pending CPU effect, and addresses the write history could not record.
        skips.note_count(super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT, self.shared.arena.take_cp_effect_reads());
        skips.note_count(super::submit::pending::WRITE_HISTORY_FULL, self.spine.take_hist_full(self.slot));
        if let Some(stops) = stops {
            let mut named = BTreeMap::new();
            stops.add_into(&mut named);
            for (n, c) in named {
                count::note_holes(intern(&n), c);
            }
        }
        // Everything in `skips` now (the holes and the two named-apart counts above included) is seen: the next call counts only new stops.
        if !skips.is_empty() {
            *self.stops_seen.lock() = skips.clone();
        }
    }
}

/// The reader's dispatch sink: a dispatch of an identified program goes to the queue's `SeamCompute` through the live
/// context (the sched.rs adapter, with no baton and no read back). The queue's call holds its recorder and nothing else: the image
/// store is taken per method (`LockedImages`), the unrun book per query, and the call's notes are published once at its end.
pub struct LiveDispatch {
    shared: Arc<LiveShared>,
    spine: Arc<Spine>,
    slot: usize,
    /// The gfx queue's: a dispatch there ends the open rendering instance first (Vulkan, VUID-vkCmdDispatch-renderpass-10672).
    gfx: bool,
    rec: Arc<Mutex<SpineRecorder>>,
    holes: Arc<Mutex<HoleLog>>,
    consumer: SeamCompute,
    images: LockedImages,
    /// The queue's draw lane (see `DrawCell`).
    draw: DrawCell,
}

// SAFETY: the sink is used by its queue's reader thread only (the compute book owns it); the consumer's device objects are
// plain handles, and its image store is behind the shared mutex.
unsafe impl Send for LiveDispatch {}

impl DispatchSink for LiveDispatch {
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict {
        let sh = self.shared.clone();
        let _call = InCall::new(&sh.flight, self.slot);
        if self.gfx {
            // (L4: a dispatch on the gfx queue ends the open rendering instance and drops the draw lane's batch state first.)
            if let Some(SendDraw(draw)) = self.draw.lock().as_mut() {
                draw.close();
            }
        }
        let mut delta = Unrun { cmd: at.seq, ..Unrun::default() };
        self.images.set_command(at.cmd());
        let mut rec = self.rec.lock();
        rec.begin_call();
        sh.staging_pressure(&mut rec);
        let mut holes = LiveHoles::new(self.holes.clone());
        // (A descriptor word a pending GPU write covers is refused by the arena, `desc_block_gpu_written`, and the dispatch is a
        // named hole; nothing is read back.)
        let verdict = {
            let qa = QueueArena::new(&sh.arena, &self.spine, self.slot);
            let mut cx = Ctx::live_call(Io { arena: &qa, rec: &mut *rec, holes: &mut holes }, &mut self.images, &*sh.shaders, UnrunBook::live_call(&sh.book, &mut delta));
            sh.arm(&mut cx);
            self.consumer.dispatch(at, d, program, regs, &mut cx)
        };
        self.images.finish();
        self.images.void_unknown(&delta);
        let (skipped, why) = match &verdict {
            Verdict::Done => (false, "dispatch_not_run"),
            Verdict::Skip(n) | Verdict::SkipDetail(n, _) => (true, *n),
        };
        count_dispatch(&verdict);
        sh.book_command(self.images.attempted(), self.images.written(), &delta, self.slot, &self.spine, Some(at), program, holes.1, why, skipped);
        sh.call_time(self.slot);
        verdict
    }

    fn skipped(&mut self, at: &At, addr: Option<u64>, regs: &Regs, why: &'static str) {
        let sh = self.shared.clone();
        let _call = InCall::new(&sh.flight, self.slot);
        let mut delta = Unrun { cmd: at.seq, ..Unrun::default() };
        self.images.set_command(at.cmd());
        let mut rec = self.rec.lock();
        rec.begin_call();
        sh.staging_pressure(&mut rec);
        let mut holes = LiveHoles::new(self.holes.clone());
        // (A dispatch the book skipped before the sink has no verdict of the sink's: it is a refused dispatch.)
        count::note_dispatch(false);
        {
            let qa = QueueArena::new(&sh.arena, &self.spine, self.slot);
            let mut cx = Ctx::live_call(Io { arena: &qa, rec: &mut *rec, holes: &mut holes }, &mut self.images, &*sh.shaders, UnrunBook::live_call(&sh.book, &mut delta));
            sh.arm(&mut cx);
            if let Some(addr) = addr {
                self.consumer.skipped_before(at, addr, regs, why, &mut cx);
            } else {
                cx.unrun.raise(why);
            }
        }
        self.images.finish();
        self.images.void_unknown(&delta);
        sh.book_command(self.images.attempted(), self.images.written(), &delta, self.slot, &self.spine, Some(at), 0, holes.1, why, true);
        sh.call_time(self.slot);
    }
}

/// A dispatch's verdict in the census count (`lr::count`): it ran, or it was refused or skipped (a name the hole counts hold).
fn count_dispatch(v: &Verdict) {
    count::note_dispatch(matches!(v, Verdict::Done));
}

/// The reader's command hook: a draw goes to the live draw lane (L4), which records it on the gfx queue's recorder; a draw the lane
/// does not run is skipped by name (its writes go on the unrun book: `live_draw_not_run` with a fake lane, `draw_not_on_graphics_queue`
/// on another queue, `image_family_transfer_missing` when the images are not shared across the queue families). A dispatch is the compute
/// book's. Each queue has its own draw lane, made the first time the queue draws; the gfx queue's is the engine's (it records), the others'
/// only skip.
pub struct LiveDraws {
    shared: Arc<LiveShared>,
    spine: Arc<Spine>,
    slot: usize,
    gfx: bool,
    rec: Arc<Mutex<SpineRecorder>>,
    holes: Arc<Mutex<HoleLog>>,
    images: LockedImages,
    /// The queue's draw lane, made on the queue's first draw (see `DrawCell`).
    draw: DrawCell,
}

/// Draws the live lane ran, and the ones it refused or skipped (by name: the holes of the status row), since the process began.
static DRAWS_DONE: AtomicU64 = AtomicU64::new(0);
static DRAWS_REFUSED: AtomicU64 = AtomicU64::new(0);

// SAFETY: the hook is used by its queue's reader thread only (the reader owns it); its draw lane is made there, on the first draw, and
// never leaves it (a lane `install` made first is handed over before any draw, the only move).
unsafe impl Send for LiveDraws {}

impl CommandHook for LiveDraws {
    fn command(&mut self, c: &CommandCtx<'_>) {
        use crate::hle::libs::agc_cmd::op;
        if matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) {
            return;
        }
        let at = At { queue: c.queue, submit: c.submit, packet: c.at, seq: c.seq };
        let sh = self.shared.clone();
        let _call = InCall::new(&sh.flight, self.slot);
        let mut delta = Unrun { cmd: at.seq, ..Unrun::default() };
        self.images.set_command(at.cmd());
        let mut rec = self.rec.lock();
        rec.begin_call();
        sh.staging_pressure(&mut rec);
        let mut holes = LiveHoles::new(self.holes.clone());
        let mut lane = self.draw.lock();
        if lane.is_none() {
            match sh.draw_lane(self.gfx) {
                Ok(l) => *lane = Some(SendDraw(l)),
                Err(e) => {
                    // No lane: the draw is not run and cannot say what it writes (a named unknown writer, as a draw the lane cannot prepare).
                    crate::warn!("native_frame live: the draw lane of queue slot {} could not be made: {e}", self.slot);
                    delta.raise(name::LIVE_DRAW_LANE_UNAVAILABLE);
                    holes.hole(Hole::new(name::LIVE_DRAW_LANE_UNAVAILABLE, c.at));
                }
            }
        }
        let mut fallback = name::LIVE_DRAW_NOT_RUN;
        let mut skipped = true;
        if let Some(SendDraw(draw)) = lane.as_mut() {
            let qa = QueueArena::new(&sh.arena, &self.spine, self.slot);
            let mut cx = Ctx::live_call(Io { arena: &qa, rec: &mut *rec, holes: &mut holes }, &mut self.images, &*sh.shaders, UnrunBook::live_call(&sh.book, &mut delta));
            sh.arm(&mut cx);
            // What the lane does with the draw: runs it (the gfx queue's), or skips it by a name.
            let refused = if !draw.runs() {
                Some(name::LIVE_DRAW_NOT_RUN)
            } else if let Some(n) = *sh.draws_refused.lock() {
                Some(n)
            } else if !self.gfx {
                Some(live_draw::name::DRAW_NOT_ON_GRAPHICS_QUEUE)
            } else {
                None
            };
            let (verdict, named) = match refused {
                Some(n) => (draw.skip(&at, c, &mut cx, n), n),
                None => (draw.run(&at, c, &mut cx), "draw_refused"),
            };
            fallback = match verdict {
                Verdict::Skip(n) | Verdict::SkipDetail(n, _) => n,
                Verdict::Done => named,
            };
            skipped = verdict != Verdict::Done;
            if skipped {
                DRAWS_REFUSED.fetch_add(1, Ordering::Relaxed);
            } else {
                DRAWS_DONE.fetch_add(1, Ordering::Relaxed);
            }
        }
        // The census count (`lr::count`): a draw with no lane to run it is a refused draw too (`skipped` starts true).
        count::note_draw(!skipped);
        drop(lane);
        // An open draw group still draws into its surfaces after this call: it keeps them pinned until the lane closes (a dispatch on
        // the gfx queue, the flip), so no other queue makes one larger or replaces it under the group.
        self.images.finish();
        self.images.void_unknown(&delta);
        sh.book_command(self.images.attempted(), self.images.written(), &delta, self.slot, &self.spine, Some(&at), 0, holes.1, fallback, skipped);
        sh.call_time(self.slot);
    }
}

/// The live side of one queue, built from its parts (`install` makes the real ones, the tests fakes).
pub fn queue_parts(
    shared: Arc<LiveShared>, spine: Arc<Spine>, slot: usize, gfx: bool, slots: Arc<dyn ComputeSlotSource>, ops: Box<dyn CmdOps>, gpu: Box<dyn CsGpu>,
) -> (Arc<LiveQueue>, LiveDispatch, LiveDraws) {
    let rec = Arc::new(Mutex::new(SpineRecorder::new(spine.clone(), slot, shared.arena.clone(), ops, shared.leaf.clone())));
    if gfx {
        let _ = shared.sparse_graphics.set(Arc::downgrade(&rec));
    }
    let holes = Arc::new(Mutex::new(HoleLog::default()));
    let draw: DrawCell = Arc::new(Mutex::new(None));
    let queue = Arc::new(LiveQueue { shared: shared.clone(), spine: spine.clone(), slot, gfx, rec: rec.clone(), holes: holes.clone(), draw: draw.clone(), present: Mutex::new(super::livepresent::Presenter::new(Box::new(super::livepresent::VkPresentOps))), stops_seen: Mutex::new(super::Skips::default()) });
    let dispatch = LiveDispatch { shared: shared.clone(), spine: spine.clone(), slot, gfx, rec: rec.clone(), holes: holes.clone(), consumer: SeamCompute::new_live(slots, gpu), images: LockedImages::new(shared.clone(), slot), draw: draw.clone() };
    let draws = LiveDraws { images: LockedImages::new(shared.clone(), slot), shared, spine, slot, gfx, rec, holes, draw };
    (queue, dispatch, draws)
}

// ---------------------------------------------------------------------------------------------
// The reader's host: a CPU read of a word a pending GPU write has not published is refused
// ---------------------------------------------------------------------------------------------

/// The reader's host in a live engine: the process's, with `check_read` answered from the arena's write table.
struct GuardHost {
    inner: Arc<dyn Host>,
    arena: Arc<LiveArena>,
    holes: Arc<Mutex<HoleLog>>,
}

impl Host for GuardHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.inner.valid(a, len)
    }
    fn view(&self, a: u64, dwords: u64) -> Option<Words> {
        self.inner.view(a, dwords)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.inner.mapped(a, len)
    }
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.inner.pointer_extent(base, write)
    }
    fn display(&self, index: i32) -> Option<FlipInfo> {
        self.inner.display(index)
    }
    fn check_read(&self, a: u64, len: u64, hole: &'static str) -> bool {
        if self.arena.gpu_written(GuestRange { base: a, len }) {
            self.holes.lock().note(hole, 1);
            return false;
        }
        true
    }
    fn rd32(&self, a: u64) -> u32 {
        self.inner.rd32(a)
    }
    fn rd64(&self, a: u64) -> u64 {
        self.inner.rd64(a)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.inner.wr32(a, v)
    }
    fn wr64(&self, a: u64, v: u64) {
        self.inner.wr64(a, v)
    }
    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        self.inner.fill32(a, v, dwords)
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.inner.copy(dst, src, bytes)
    }
    fn note_cpu_write(&self, a: u64, bytes: u64) {
        self.inner.note_cpu_write(a, bytes)
    }
    fn note_cpu_label(&self, a: u64, bytes: u64) {
        self.inner.note_cpu_label(a, bytes)
    }
    fn clock(&self) -> u64 {
        self.inner.clock()
    }
    fn shutting_down(&self) -> bool {
        self.inner.shutting_down()
    }
    fn eop(&self, ctx: u32) {
        self.inner.eop(ctx)
    }
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        self.inner.flip(handle, index, arg)
    }
    fn flip_reserved(&self, handle: i32, index: i32, arg: i64) -> Result<(FlipInfo, Option<u64>), i32> {
        self.inner.flip_reserved(handle, index, arg)
    }
    fn commit_flip(&self, ticket: u64) {
        self.inner.commit_flip(ticket)
    }
    fn display_busy(&self, handle: i32, index: i32) -> bool {
        self.inner.display_busy(handle, index)
    }
    fn note_flip(&self) -> u64 {
        self.inner.note_flip()
    }
    fn pause(&self, spins: u32) {
        self.inner.pause(spins)
    }
    fn wait_budget(&self) -> Duration {
        self.inner.wait_budget()
    }
}

// ---------------------------------------------------------------------------------------------
// Windows over the game's memory (the device side)
// ---------------------------------------------------------------------------------------------

// The windows' rules are in `winhost` (generic over the device and the memory map, so a fake host runs them in unit tests); the engine's
// are `VkWindows` there. Here: the engine's windows by the static the memory manager's decommit rule asks.
#[path = "winhost.rs"]
pub(in crate::gpu::native_frame) mod winhost;
pub use winhost::VkWindows;
use winhost::VK_COUNTS;

/// The live engine's windows, for the memory manager's decommit rule (`gpu::imports_may_cover`).
static LIVE_WINDOWS: OnceLock<Arc<VkWindows>> = OnceLock::new();

/// `DS_HEAP_PROBE`, research only: the first live window that overlaps guest [base, base+len), as (start, end, class name). `Err(())`:
/// the window list is busy or no live engine is installed (the answer is not known; never waits, for the fatal-fault report).
/// The fourth member is the flip the window was imported at.
pub fn probe_window_covering(base: u64, len: u64) -> Result<Option<(u64, u64, &'static str, u64)>, ()> {
    LIVE_WINDOWS.get().ok_or(())?.covering(base, len)
}

/// Whether a live window (never freed in slice 1) may cover guest [base, base+len): true also while the window list is busy
/// (`winhost::HostWindows::may_cover`). False when no live engine is installed. The game's decommit of such a range then waits.
pub fn windows_may_cover(base: u64, len: u64) -> bool {
    LIVE_WINDOWS.get().is_some_and(|w| w.may_cover(base, len))
}

// ---------------------------------------------------------------------------------------------
// The game's CPU hooks: wait for the native writer (the PC readback pattern: a fence before reading results)
// ---------------------------------------------------------------------------------------------

/// How a hook's check ended. `NoWriter` and `Done` hand the game the value it reads; every other outcome is a STOP (`refuse_cpu_read`):
/// the game is given no value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// No pending native write meets the range, no note over it and no unknown writer: the readers had taken every earlier submission.
    NoWriter,
    /// Every pending native writer of the range is done and published, and nothing newer than it was refused.
    Done,
    /// A writer did not finish within the spine's `gpu_stall`: named `readback_wait_timeout`. A hang guard, never a pacing rule.
    TimedOut,
    /// The newest writer of a byte of the range is a command the engine refused or skipped (a word book note no later native write cut),
    /// noted at record sequence `rseq` by queue slot `slot`: named `cpu_read_of_unrun_output`.
    UnrunWriter { rseq: u64, slot: usize },
    /// A command that may have written anywhere was raised since the last flip (queue slot `slot`, record sequence `rseq`): named
    /// `cpu_read_of_unrun_output`, detail `unknown_writer`.
    UnknownWriter { rseq: u64, slot: usize },
    /// A queue's reader had not taken every submission the game made before the read within `gpu_stall`: named `readback_reader_behind`.
    ReaderBehind,
}

impl Wait {
    /// The refusal's name when the outcome is a STOP.
    pub fn stop_name(&self) -> Option<&'static str> {
        match self {
            Wait::NoWriter | Wait::Done => None,
            Wait::TimedOut => Some(name::READBACK_WAIT_TIMEOUT),
            Wait::UnrunWriter { .. } | Wait::UnknownWriter { .. } => Some(name::CPU_READ_OF_UNRUN_OUTPUT),
            Wait::ReaderBehind => Some(name::READBACK_READER_BEHIND),
        }
    }
}

/// A verdict of "nothing in the way" for one range, valid while nothing it was decided on has changed (a seqlock: the writers are
/// rare, a read costs relaxed loads of six words and no lock or clock). Keyed by the range, the word book's generation, the arena's
/// watch sequence over the range (native writes that met it) and the game's submission count, all taken before the check was made.
#[derive(Default)]
struct CachedVerdict {
    seq: AtomicU64,
    start: AtomicU64,
    len: AtomicU64,
    book: AtomicU64,
    arena: AtomicU64,
    subs: AtomicU64,
}

impl CachedVerdict {
    fn hit(&self, start: u64, len: u64, book: u64, arena: u64, subs: u64) -> bool {
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 == 0 || s1 & 1 == 1 {
            return false;
        }
        let same = self.start.load(Ordering::Relaxed) == start
            && self.len.load(Ordering::Relaxed) == len
            && self.book.load(Ordering::Relaxed) == book
            && self.arena.load(Ordering::Relaxed) == arena
            && self.subs.load(Ordering::Relaxed) == subs;
        std::sync::atomic::fence(Ordering::Acquire);
        same && self.seq.load(Ordering::Relaxed) == s1
    }

    fn put(&self, start: u64, len: u64, book: u64, arena: u64, subs: u64) {
        let s = self.seq.load(Ordering::Relaxed);
        if s & 1 == 1 || self.seq.compare_exchange(s, s + 1, Ordering::Acquire, Ordering::Relaxed).is_err() {
            return;
        }
        self.start.store(start, Ordering::Relaxed);
        self.len.store(len, Ordering::Relaxed);
        self.book.store(book, Ordering::Relaxed);
        self.arena.store(arena, Ordering::Relaxed);
        self.subs.store(subs, Ordering::Relaxed);
        self.seq.store(s + 2, Ordering::Release);
    }
}

/// What the hooks need of the live engine.
pub struct Hooks {
    spine: Arc<Spine>,
    arena: Arc<LiveArena>,
    /// Rule (a): waits, at most the given time, until every queue's reader has taken every submission the game made before the call
    /// (a reader parked at a wait counts as caught up); false: it had not. `gpu::caught_up_all` in the engine.
    catch_up: Box<dyn Fn(Duration) -> bool + Send + Sync>,
    /// The game's submissions so far (`native_frame::SUBMIT_TOTAL` in the engine): a cached verdict is keyed by it.
    submits: Box<dyn Fn() -> u64 + Send + Sync>,
    verdict: CachedVerdict,
    /// Checks made, those that found a pending writer and waited, their time, the cached verdicts that answered at once.
    calls: AtomicU64,
    waits: AtomicU64,
    waited_us: AtomicU64,
    timeouts: AtomicU64,
    cached: AtomicU64,
    /// Checks that went past the fast path (a writer to wait for, a catch-up that had to wait, or a book with a note or an unknown
    /// writer to read), and the time they took: the cost of the rule when it has something to do.
    slow: AtomicU64,
    slow_us: AtomicU64,
    /// Catch-ups that waited, their time.
    caught_waits: AtomicU64,
    caught_us: AtomicU64,
    /// STOP outcomes by kind.
    behind: AtomicU64,
    unrun: AtomicU64,
    unknown: AtomicU64,
}

impl Hooks {
    pub fn new(spine: Arc<Spine>, arena: Arc<LiveArena>) -> Hooks {
        Hooks {
            spine,
            arena,
            catch_up: Box::new(|_| true),
            submits: Box::new(|| 0),
            verdict: CachedVerdict::default(),
            calls: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            waited_us: AtomicU64::new(0),
            timeouts: AtomicU64::new(0),
            cached: AtomicU64::new(0),
            slow: AtomicU64::new(0),
            slow_us: AtomicU64::new(0),
            caught_waits: AtomicU64::new(0),
            caught_us: AtomicU64::new(0),
            behind: AtomicU64::new(0),
            unrun: AtomicU64::new(0),
            unknown: AtomicU64::new(0),
        }
    }

    /// The readers' catch-up and the game's submission count (the engine's: `gpu::caught_up_all`, `native_frame::SUBMIT_TOTAL`).
    pub fn with_queues(mut self, catch_up: Box<dyn Fn(Duration) -> bool + Send + Sync>, submits: Box<dyn Fn() -> u64 + Send + Sync>) -> Hooks {
        self.catch_up = catch_up;
        self.submits = submits;
        self
    }

    /// The game's CPU is about to read [start, start+len) that recorded GPU work may write. In order (the rule for a CPU read of GPU
    /// output: it reads only what the work that writes it has run, never output whose work did not):
    ///  a) every queue's reader takes every submission the game made before the read (a reader parked at a wait counts as caught up),
    ///     else `ReaderBehind`;
    ///  b) the pending native writers of the range are waited for (each queue is asked to submit what it holds), at most `gpu_stall` in
    ///     all, else `TimedOut`;
    ///  c) a note over the range that no later native write cut (the newest writer was refused or skipped) is `UnrunWriter`;
    ///  d) an unknown writer raised since the last flip is `UnknownWriter`;
    ///  f) otherwise `Done` (a writer was waited for) or `NoWriter`.
    /// Called on a game thread, never the queue's reader. The time of a) and b) together is bounded by `gpu_stall`: a hang guard, never
    /// a rule of pacing (a wait that ends in time costs only what the writer takes).
    ///
    /// Cost with nothing to do (all queues caught up, no writer pending, the word book empty): two relaxed loads a queue, the arena's
    /// write table taken once (a leaf lock) and two relaxed loads of the book; no clock is read.
    pub fn wait_for_writers(&self, start: u64, len: u64) -> Wait {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let stall = self.spine.cfg().gpu_stall;
        let caught_fast = (self.catch_up)(Duration::ZERO);
        let writers = self.arena.writers(GuestRange { base: start, len });
        let quiet = self.arena.words.quiet();
        if caught_fast && writers.is_empty() && quiet {
            return Wait::NoWriter;
        }
        let t = std::time::Instant::now();
        let done = self.slow_check(start, len, caught_fast, writers, stall, t);
        self.slow.fetch_add(1, Ordering::Relaxed);
        self.slow_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        done
    }

    fn slow_check(&self, start: u64, len: u64, caught_fast: bool, mut writers: Vec<(usize, u64)>, stall: Duration, t: std::time::Instant) -> Wait {
        // a) (The first catch-up asked for no waiting: this one waits.)
        if !caught_fast {
            let c = std::time::Instant::now();
            let ok = (self.catch_up)(stall);
            self.caught_waits.fetch_add(1, Ordering::Relaxed);
            self.caught_us.fetch_add(c.elapsed().as_micros() as u64, Ordering::Relaxed);
            super::flipstats::blocked_since(super::flipstats::SITE_HOOK_CATCH_UP, c);
            if !ok {
                self.behind.fetch_add(1, Ordering::Relaxed);
                return Wait::ReaderBehind;
            }
            // (What the readers took meanwhile may have recorded writers of the range.)
            writers = self.arena.writers(GuestRange { base: start, len });
        }
        // b)
        let waited = !writers.is_empty();
        if waited {
            for &(slot, _) in &writers {
                self.spine.request_flush(slot);
            }
            let ok = writers.iter().all(|&(slot, value)| self.spine.wait_done_at(slot, value, stall.saturating_sub(t.elapsed()), super::flipstats::SITE_DONE_READBACK));
            self.waits.fetch_add(1, Ordering::Relaxed);
            self.waited_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            // (The whole wait for the writers of the range; the time the spine blocked inside it is also booked, by site, as `batch_done_readback`.)
            super::flipstats::blocked_since(super::flipstats::SITE_HOOK_WAIT, t);
            if !ok {
                self.timeouts.fetch_add(1, Ordering::Relaxed);
                return Wait::TimedOut;
            }
        }
        // c), d)
        if !self.arena.words.quiet() {
            let book = self.arena.words.look(start, len);
            if let Some((rseq, slot)) = book.refused {
                self.unrun.fetch_add(1, Ordering::Relaxed);
                return Wait::UnrunWriter { rseq, slot };
            }
            if let Some(slot) = (0..MAX_QUEUES).max_by_key(|&q| book.unknown[q]).filter(|&q| book.unknown[q] != 0) {
                self.unknown.fetch_add(1, Ordering::Relaxed);
                return Wait::UnknownWriter { rseq: book.unknown[slot], slot };
            }
        }
        if waited { Wait::Done } else { Wait::NoWriter }
    }

    /// `wait_for_writers` for a range a hook asks about at a high rate (the depth pre-pass's count array: about 3,400 reads a flip): a
    /// verdict of `NoWriter` is kept while the word book, the arena's native writes and the game's submissions are as they were when
    /// it was made, so a read costs the loads of one slot and no lock. Any other outcome is not kept.
    pub fn wait_for_writers_cached(&self, start: u64, len: u64) -> Wait {
        let watch = self.arena.watch(start, len);
        let (book, subs) = (self.arena.words.generation(), (self.submits)());
        if self.verdict.hit(start, len, book, watch, subs) {
            self.cached.fetch_add(1, Ordering::Relaxed);
            return Wait::NoWriter;
        }
        let w = self.wait_for_writers(start, len);
        if w == Wait::NoWriter {
            self.verdict.put(start, len, book, watch, subs);
        }
        w
    }

    pub fn row(&self) -> String {
        let (gpu, cp) = self.arena.pending();
        format!(
            "NFRAME LIVE imports={} import_bytes={} import_fails={} hook_calls={} hook_cached={} hook_slow={} hook_slow_us={} hook_catch_up_waits={} hook_catch_up_us={} {}={} {}={} {}={} unknown_writer={} hook_waits={} hook_wait_ms={} {}={} pending_gpu_writes={gpu} pending_cp_words={cp} world_takes=0 world_contended=0 world_wait_ms=0 world_wait_max_us=0 copy_book_takes={} import_snapshots={} import_snapshot_bytes={} import_code_pages={} import_mixed_protection={} gpu_read_of_pending_cp_effect={}",
            VK_COUNTS.imports.load(Ordering::Relaxed),
            VK_COUNTS.import_bytes.load(Ordering::Relaxed),
            VK_COUNTS.import_fails.load(Ordering::Relaxed),
            self.calls.load(Ordering::Relaxed),
            self.cached.load(Ordering::Relaxed),
            self.slow.load(Ordering::Relaxed),
            self.slow_us.load(Ordering::Relaxed),
            self.caught_waits.load(Ordering::Relaxed),
            self.caught_us.load(Ordering::Relaxed),
            name::READBACK_READER_BEHIND,
            self.behind.load(Ordering::Relaxed),
            name::CPU_READ_OF_UNRUN_OUTPUT,
            self.unrun.load(Ordering::Relaxed),
            "readback_range_unresolved",
            READ_RANGE_UNRESOLVED.load(Ordering::Relaxed),
            self.unknown.load(Ordering::Relaxed),
            self.waits.load(Ordering::Relaxed),
            self.waited_us.load(Ordering::Relaxed) / 1000,
            name::READBACK_WAIT_TIMEOUT,
            self.timeouts.load(Ordering::Relaxed),
            COPY_WORLD_TAKES.load(Ordering::Relaxed),
            VK_COUNTS.snapshots.load(Ordering::Relaxed),
            VK_COUNTS.snapshot_bytes.load(Ordering::Relaxed),
            VK_COUNTS.refused_code.load(Ordering::Relaxed),
            VK_COUNTS.refused_mixed.load(Ordering::Relaxed),
            self.arena.cp_effect_reads_total.load(Ordering::Relaxed),
        )
    }
}

static HOOKS: OnceLock<Arc<Hooks>> = OnceLock::new();

/// The game's CPU hook at a read of [start, start+len): None when no live engine is installed (the hook then does what it
/// always did).
pub fn wait_for_writers(start: u64, len: u64) -> Option<Wait> {
    HOOKS.get().map(|h| h.wait_for_writers(start, len))
}

/// [`wait_for_writers`] for a range read at a high rate: a clean verdict is kept while nothing it rests on has changed.
pub fn wait_for_writers_cached(start: u64, len: u64) -> Option<Wait> {
    HOOKS.get().map(|h| h.wait_for_writers_cached(start, len))
}

/// Reads of GPU output by a hook that named no range (the readback helper's V# could not be read or its size does not fit 32 bits): a
/// named gap the boot row prints, not a pass.
pub static READ_RANGE_UNRESOLVED: AtomicU64 = AtomicU64::new(0);

/// The offset in the game's image of the code that called the readback helper (`engine::rb_live_check`), set just before it stops the session.
pub static READBACK_CALLER: AtomicU64 = AtomicU64::new(0);

/// The engine's STOP: one line naming what the game's CPU read, the writer and why its output does not exist, then the heap watch's
/// report, then the end of the session. Text only (the test sees it): `site` is the hook's address in the game's image, the range the
/// bytes read, `wait` the outcome, `ring` what is known of the refused commands.
pub fn stop_line(site: u64, start: u64, len: u64, wait: &Wait, ring: &RefusedRing, flip: u64) -> String {
    let nm = wait.stop_name().unwrap_or("none");
    let describe = |r: &Refused| {
        let program = if r.program == 0 { "none".to_string() } else { format!("{:016x}", r.program) };
        let q = if r.queue == CP_QUEUE { format!("slot{}", r.slot) } else { format!("q{} #{}", r.queue, r.seq) };
        let d = r.detail.map_or(String::new(), |d| format!(" detail {d}"));
        (q, program, format!("{}{d}", r.name))
    };
    // One step of the chain: the command, the address of its hole, the flip it was booked at, the first range it would have written.
    let step = |r: &Refused| {
        let (q, program, refusal) = describe(r);
        let would = r.would.map_or(String::new(), |(s, e)| format!(" would {s:#x}+{:#x} x{}", e.saturating_sub(s), r.ranges));
        format!("{q} program {program} {refusal} addr {:#x} flip {}{would}", r.addr, r.flip)
    };
    let chain = |w: &Walk| format!("{} end {}", w.steps.iter().map(&step).collect::<Vec<_>>().join(" > "), w.end.text());
    let (detail, writer, program, refusal, root, chain) = match *wait {
        Wait::UnrunWriter { rseq, slot } => match ring.get(rseq) {
            Some(r) => {
                let (q, program, refusal) = describe(r);
                let w = ring.walk(r);
                let root = w.steps.last().unwrap_or(r);
                let (rq, rprogram, rrefusal) = describe(root);
                ("none".to_string(), q, program, refusal, format!("{rq} program {rprogram} {rrefusal} (after {} steps)", w.steps.len() - 1), chain(&w))
            }
            None => ("none".to_string(), format!("slot{slot} rseq {rseq}"), "unknown".into(), "unknown (not in the ring)".into(), "unknown".into(), "none".into()),
        },
        Wait::UnknownWriter { rseq, slot } => match ring.get(rseq) {
            Some(r) => {
                let (q, program, refusal) = describe(r);
                // The root is where the chain ends, as for a refused writer; the command's own cause (why it may have written anywhere)
                // follows it. Only a command the ring does not hold has an unknown root.
                let w = ring.walk(r);
                let root = w.steps.last().unwrap_or(r);
                let (rq, rprogram, rrefusal) = describe(root);
                let cause = r.cause.map_or(String::new(), |c| format!(" cause {c}"));
                (name::UNKNOWN_WRITER.to_string(), q, program, refusal, format!("{rq} program {rprogram} {rrefusal} (after {} steps){cause}", w.steps.len().saturating_sub(1)), chain(&w))
            }
            None => (name::UNKNOWN_WRITER.to_string(), format!("slot{slot} rseq {rseq}"), "unknown".into(), "unknown (not in the ring)".into(), "unknown".into(), "none".into()),
        },
        _ => ("none".into(), "none".into(), "none".into(), "none".into(), "none".into(), "none".into()),
    };
    // (The game code that called the readback helper, when the hook knew it: an offset in the game's image, 0 when not.)
    let caller = READBACK_CALLER.load(Ordering::Relaxed);
    let caller = if caller != 0 { format!(" caller eboot+{caller:#x}") } else { String::new() };
    format!(
        "NFRAME LIVE STOP {nm} site eboot+{site:#x} range {start:#x}+{len:#x} detail {detail} writer {writer} program {program} refusal {refusal} root {root} chain {chain} flip {flip}{caller}"
    )
}

/// A CPU read of GPU output that the rule refuses (`Hooks::wait_for_writers`): the game is handed no value. Writes the STOP line and the
/// heap watch's report, marks the native submit fatal, and ends the session through the process's fatal path; the calling thread never
/// returns. Called by a hook on a game thread, with the outcome that is not `NoWriter` or `Done`.
pub fn refuse_cpu_read(site: u64, start: u64, len: u64, wait: Wait) -> ! {
    let flip = crate::gpu::FRAMES.load(Ordering::Relaxed);
    let line = match GLOBAL.get().and_then(|g| g.as_ref().ok()) {
        Some(g) => stop_line(site, start, len, &wait, &g.shared.ring.lock(), flip),
        None => stop_line(site, start, len, &wait, &RefusedRing::default(), flip),
    };
    let mut report = format!("{line}\n");
    crate::heapwatch::report(&mut report);
    if let Some(h) = HOOKS.get() {
        h.spine.stop_session(wait.stop_name().unwrap_or(name::CPU_READ_OF_UNRUN_OUTPUT));
    }
    end_session(&report)
}

/// The end of the session (a test sees the text as a panic).
#[cfg(not(test))]
fn end_session(report: &str) -> ! {
    crate::fatal_report(report);
    crate::fatal_exit(crate::EXIT_LIVE_STOP, "live engine: a CPU read of GPU output was refused")
}

#[cfg(test)]
fn end_session(report: &str) -> ! {
    panic!("{report}")
}

/// The live store (its miss log counts go on the status row).
static STORE: OnceLock<Arc<super::savedstore::SavedStore>> = OnceLock::new();

/// At the gfx queue's flip: the batches the device finished are read (`gputime::drain`, never a wait) and the flip's numbers go into the
/// engine's statistics (`flipstats`). One leaf lock and about a microsecond (see `flipstats`).
fn note_flip_stats() {
    let mut gpu = Vec::new();
    if let Some(h) = HOOKS.get() {
        super::gputime::drain(&h.spine, &mut gpu);
    }
    super::flipstats::flip(std::time::Instant::now(), &gpu);
}

/// The speed row part (RPERF-G315): per gfx flip, the flip interval, the GPU time per queue, each engine thread's busy time, the time blocked
/// at every site (calls and ms per flip, mean and p99, by thread role), and the CPU time per flip of the process and of each engine thread.
/// Always kept (`flipstats`, `gputime`).
fn cost_row() -> String {
    format!("costs=always {} {}", super::gputime::row(), super::flipstats::row())
}

/// The `NFRAME LIVE LOCKS` status row, once the engine is installed.
pub fn locks_row() -> Option<String> {
    GLOBAL.get().and_then(|g| g.as_ref().ok()).map(|g| g.shared.locks_row())
}

/// The `NFRAME LIVE` status row, once the engine is installed.
pub fn row() -> Option<String> {
    let misses = STORE.get().and_then(|s| s.miss_counts()).map(|(g, c)| format!(" store_refused_graphics={g} store_refused_compute={c}")).unwrap_or_default();
    // The image store's retirement (surfaces retired, images freed, retired images waiting for their queues) and the bindless table's
    // arrays by use (size, in use, peak, requests refused for want of a slot): the numbers that say what filled an array.
    let (buried, freed, waiting) = super::images::retire_counts();
    let (by_decommit, dropped) = (super::images::decommit_retired(), GONE_OVERFLOW.load(Ordering::Relaxed));
    let staging = GLOBAL.get().and_then(|g| g.as_ref().ok()).and_then(|g| g.shared.staging.get().map(|b| format!(" {}", b.row()))).unwrap_or_default();
    let arrays = super::bindless::arrays_note().unwrap_or_else(|| "bindless arrays: none".into());
    let word_overflow = GLOBAL.get().and_then(|g| g.as_ref().ok()).map_or(0, |g| g.shared.words.overflow());
    // L3: images across queues (sharing mode, waits between queues, split batches, the images carried over a split, home returns, commands
    // through descriptors a shader wrote), with the per-flip numbers.
    let images = GLOBAL.get().and_then(|g| g.as_ref().ok()).map(|g| format!(" {}", g.shared.arena.life().row(super::FLIPS_SEEN.load(Ordering::Relaxed)))).unwrap_or_default();
    let (ring_n, img_n, img_dropped) = GLOBAL.get().and_then(|g| g.as_ref().ok()).map_or((0, 0, 0), |g| g.shared.ring.lock().sizes());
    let writers = format!(" writer_links={} writer_link_ms={} refused_ring={ring_n} writer_book={img_n} writer_book_dropped={img_dropped}", LINKS.load(Ordering::Relaxed), LINK_NS.load(Ordering::Relaxed) / 1_000_000);
    let rings = GLOBAL.get().and_then(|g| g.as_ref().ok()).and_then(|g| g.shared.rings.get().map(|r| format!(" {}", r.row()))).unwrap_or_else(|| " live_rings none".to_string());
    let probe = if crate::heapprobe::on() { format!(" {} {}", crate::heapprobe::world_sites_text(), crate::heapprobe::uaf_summary()) } else { String::new() };
    HOOKS.get().map(|h| h.row() + &misses + &images + &writers + &rings + &format!(" word_book_overflow={word_overflow} surfaces_retired={buried} surfaces_retired_by_decommit={by_decommit} decommit_ranges_dropped={dropped} images_freed={freed} images_waiting={waiting}{staging} {arrays}") + " " + &super::wwprobe::row() + &probe + &format!(" draws_done={} draws_refused={} ", DRAWS_DONE.load(Ordering::Relaxed), DRAWS_REFUSED.load(Ordering::Relaxed)) + &live_draw::row() + " " + &super::livepresent::row() + " " + &cost_row()).map(stream_row::join)
}

// ---------------------------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------------------------

/// What the process builds once: the arena, the shared consumers and the slots of the store.
struct Global {
    shared: Arc<LiveShared>,
    slots: Arc<dyn ComputeSlotSource>,
}

static GLOBAL: OnceLock<Result<Arc<Global>, String>> = OnceLock::new();

/// Whether a live engine is asked for (`DS_NATIVE_STORE` set): the game's CPU hooks that read GPU output follow its rule.
pub fn requested() -> bool {
    env_store().is_some()
}

/// The guest memory `(start, bytes)` of every surface the installed image store holds (one take of the store's lock; a no-game player's
/// carry between frames counts the CPU writes under them). Empty when no engine is installed.
pub fn held_ranges() -> Vec<(u64, u64)> {
    match GLOBAL.get() {
        Some(Ok(g)) => g.shared.lock_images().0.held_ranges(),
        _ => Vec::new(),
    }
}

/// Whether the live engine is installed (the hooks have a rule to follow).
pub fn installed() -> bool {
    HOOKS.get().is_some()
}

fn env_store() -> Option<PathBuf> {
    static P: OnceLock<Option<PathBuf>> = OnceLock::new();
    P.get_or_init(|| store_path_from(std::env::var("DS_NATIVE_STORE").ok().as_deref())).clone()
}

/// Called before the Vulkan device is made (`gpu/exec.rs`): with live consumers asked for, the device gets the shader-object
/// features, as the replay's does (`replay_cli.rs`). Nothing otherwise.
pub fn before_device() {
    if super::selected() && env_store().is_some() {
        crate::gpu::native_pass::direct::device::enable_tool();
    }
}

/// The game's side of the `Host` seam, when a no-game run installs one (`lr::host::ReplayHost`). The game never does: `LiveHost` is the game.
static INSTALLED_HOST: OnceLock<Arc<dyn Host>> = OnceLock::new();

/// Installs the host the live arena and every worker's reader use, before the engine is built and before the first worker starts. False:
/// a host is installed already (the first one stays).
pub fn set_host(h: Arc<dyn Host>) -> bool {
    INSTALLED_HOST.set(h).is_ok()
}

/// Whether this process's host is the game's own (no no-game run installed one): a boot whose engine did not build ends at boot then.
pub(super) fn game_host() -> bool {
    INSTALLED_HOST.get().is_none()
}

/// The installed host, or the process's own (`LiveHost`) when none is.
pub(super) fn host() -> Arc<dyn Host> {
    host_or_live(INSTALLED_HOST.get())
}

fn host_or_live(installed: Option<&Arc<dyn Host>>) -> Arc<dyn Host> {
    installed.cloned().unwrap_or_else(|| Arc::new(LiveHost::new()))
}

/// Each queue's frame-start register state, when a no-game run starts the queues from a saved frame (`lr` player). The game sets none.
static START_SEEDS: OnceLock<Vec<(u32, RegSeed)>> = OnceLock::new();

/// Sets the register states the queues' readers start from, before the first worker starts. False: set already (the first set stays).
pub fn set_start_seeds(seeds: Vec<(u32, RegSeed)>) -> bool {
    START_SEEDS.set(seeds).is_ok()
}

/// Once per worker thread start, after its reader is made: seeds the reader of queue `queue` when a seed names that queue. Whether it did.
pub(super) fn seed_start(reader: &mut Reader, queue: u32) -> bool {
    seed_from(START_SEEDS.get().map(Vec::as_slice), reader, queue)
}

fn seed_from(seeds: Option<&[(u32, RegSeed)]>, reader: &mut Reader, queue: u32) -> bool {
    match seeds.and_then(|v| v.iter().find(|(q, _)| *q == queue)) {
        Some((_, s)) => {
            reader.seed(s);
            true
        }
        None => false,
    }
}

/// Builds the engine now (the store at `DS_NATIVE_STORE` loaded, the arena, the windows, the consumers), as the first worker would at its
/// install: for a player that loads the store before its frame clock starts. Done once; later calls and the workers' installs share the
/// result. Err: no store is asked for, the spine or the engine could not be made.
pub fn ensure_built() -> Result<(), String> {
    let Some(root) = env_store() else { return Err("live engine: DS_NATIVE_STORE is not set".to_string()) };
    let spine = super::submit::global().map_err(|n| format!("live engine: the spine could not be made ({n})"))?;
    GLOBAL.get_or_init(|| build(&spine, &root)).clone().map(|_| ())
}

/// Makes the live store's draws wait for their second forms (`true`, a replay) or hold back while they build (`false`, live play), once the
/// store is loaded (`ensure_built`). False: no store is loaded yet. The no-game live replay sets it before its first draw.
pub fn set_form_waits(waits: bool) -> bool {
    STORE.get().map(|s| s.set_form_waits(waits)).is_some()
}

fn build(spine: &Arc<Spine>, root: &std::path::Path) -> Result<Arc<Global>, String> {
    let store = Arc::new(super::savedstore::SavedStore::open_live(root)?);
    let _ = STORE.set(store.clone());
    let host: Arc<dyn Host> = host();
    let windows = Arc::new(VkWindows::new());
    let _ = LIVE_WINDOWS.set(windows.clone());
    let arena = Arc::new(LiveArena::new(host, windows, spine.clone()));
    // L4 and L3: compute on its own queue family needs an ownership transfer or concurrent sharing for the engine's images. L3 makes them
    // `CONCURRENT` over the families in use (`imagelife::sharing_families`, `images.rs`), so draws run beside a compute family of its own. Where
    // the families differ and the sharing function does not name them (never with the images built so), every draw is refused by name
    // (`image_family_transfer_missing`) and the lane stays the one that runs none.
    let families: Vec<u32> = crate::gpu::vk::try_ctx().map_or_else(Vec::new, |c| std::iter::once(c.queue_family).chain(c.compute.as_ref().map(|k| k.family)).collect());
    let split = families.iter().any(|f| *f != families[0]) && super::imagelife::sharing_families(true, &families).is_none();
    // The gfx queue's lane is the engine's (it records on the gfx spine; the gfx queue is slot 0 of the spine, `Spine::attach`); it is made now
    // so that a device that cannot make one stops the install, and the first draw of the gfx queue takes it. Another queue's lane only skips.
    let (gfx_leaf, gfx_spine) = (Arc::new(RenderLeaf::vk()), spine.clone());
    let make_gfx = move || DrawLane::live_engine(gfx_leaf.clone(), Box::new(live_draw::SpineTimeline { spine: gfx_spine.clone(), slot: 0 }));
    let draw = if split { DrawLane::live_shared_mapped() } else { make_gfx() }.map_err(|e| format!("draw lane: {e}"))?;
    // Retired surfaces are freed once the queues are finished with them (`ImageStore::set_live_retire`).
    super::images::depth_restore::prepare();
    let mut images = super::images::NativeImages::new();
    ImageStore::set_live_retire(&mut images);
    // Each upload's host staging is freed once its queue's timeline has passed it (`images::stagingretire`), not when the store goes.
    let staging = super::images::stagingretire::StagingBook::new(spine.clone());
    images.set_live_staging(staging.clone());
    // The live host books the command behind each refused or skipped write of a surface (`LiveShared::book`).
    ImageStore::track_writers(&mut images);
    GONE_ON.store(true, Ordering::Release);
    let make: DrawMaker = Box::new(|| DrawLane::live_shared_mapped().map(|l| Box::new(l) as Box<dyn DrawSkip>));
    let shared = LiveShared::new(arena.clone(), Arc::new(store.clone()), Box::new(images), Some(Box::new(draw)), make);
    shared.set_staging(staging);
    // The sparse binder, where the device offers sparse images (`Ctx::sparse`, usable: sparse binding, a family that binds, strict reads, a residency
    // feature): the image store makes the images over non-resident memory sparse (route B). Else it makes them dense under the named fallback (route C).
    shared.attach_sparse(spine, crate::gpu::vk::try_ctx().map(|c| &c.sparse));
    // The GPU refusal rings: a command whose descriptors or arguments a shader wrote needs one (the resolver appends what it refuses). A device
    // that gives them no address or no memory leaves the engine as it was: such a command is refused by name.
    match super::live_ring::host_rings() {
        Ok(r) => shared.set_rings(Arc::new(r)),
        Err(e) => crate::warn!("native_frame live: no refusal rings ({e}): commands the device resolves are refused (desc_gpu_resolver_no_ring)"),
    }
    if split {
        *shared.draws_refused.lock() = Some(live_draw::name::IMAGE_FAMILY_TRANSFER_MISSING);
    }
    // The device side of a batch ends in a host barrier, and WRITE_DATA waits for the GPU work ahead of it.
    super::submit::device::set_host_barrier(true);
    spine.set_live();
    // A stuck wait's report says whether a command this boot refused or skipped is known to write the word (the unrun book's
    // ranges), or one that may have written anywhere is on the book: the evidence for a wait no native write can end.
    let noted = shared.clone();
    spine.set_wait_note(Box::new(move |addr| noted.wait_note(addr)));
    // A wait no native write can end reads what the book says of its word (a note after the word's last native write, an unknown
    // writer raised since the last flip) from the word book, never under the book lock.
    let book = shared.clone();
    spine.set_word_book(Box::new(move |addr, len| book.words.look(addr, len)));
    // L2: a wait on a word a recorded shader writes has a known writer (the arena's pending GPU writes).
    let writers = arena.clone();
    spine.set_shader_writes(Box::new(move |addr, len| writers.writers(GuestRange { base: addr, len })));
    let _ = HOOKS.set(Arc::new(Hooks::new(spine.clone(), arena).with_queues(
        Box::new(|max| crate::gpu::caught_up_all(max) == crate::gpu::CaughtUp::Yes),
        Box::new(|| super::SUBMIT_TOTAL.load(Ordering::Acquire)),
    )));
    Ok(Arc::new(Global { shared, slots: Arc::new(store) }))
}

/// Installs the live consumers on a native reader that has its spine slot: its dispatches run through `SeamCompute`, its
/// draws are named `live_draw_not_run`, its CP operations go in its stream. Ok(false): `DS_NATIVE_STORE` is not set, nothing
/// was changed. Err: the engine could not be built, with the named reason (the store root tried and what it holds, `boot::store_stop_reason`):
/// the game's boot ends there (`boot::stop_boot`, `boot::install_failure_stops`); a no-game run gets the error.
pub fn install(reader: &mut Reader) -> Result<bool, String> {
    let Some(root) = env_store() else { return Ok(false) };
    let Some((spine, slot)) = reader.spine.clone() else { return Ok(false) };
    if reader.cs.is_none() {
        return Ok(false);
    }
    // (An engine that did not build names the root it tried: the boot stops with this text, `boot::stop_boot`.)
    let g = GLOBAL.get_or_init(|| build(&spine, &root)).clone().map_err(|e| super::boot::store_stop_reason_at(&root, &e))?;
    let gpu = LiveGpu::new(Box::new(super::compute::VkGpu::new()), spine.clone(), slot);
    let (queue, dispatch, draws) = queue_parts(g.shared.clone(), spine, slot, reader.queue == crate::gpu::GFX, g.slots.clone(), Box::new(VkOps), Box::new(gpu));
    reader.host = Arc::new(GuardHost { inner: reader.host.clone(), arena: g.shared.arena.clone(), holes: queue.holes.clone() });
    if let Some(cs) = reader.cs.as_mut() {
        cs.sink = Some(Box::new(dispatch));
    }
    reader.hook = Some(Box::new(draws));
    reader.lod = Some(queue.clone());
    reader.live = Some(queue);
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// Tests: no device, no game. A fake backend whose timelines a pump thread moves, fake windows over a sparse memory, a fake
// command recorder that logs what each batch's command buffer was given.
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
pub(super) use self::tests::DepthTestLive;

#[cfg(test)]
mod tests {
    use super::super::compute::{ComputeId, ComputeObject, ComputeSlots, ComputeStore, CsProgram, Desc, Launch};
    use super::super::effects::SparseHost;
    use super::super::issue::seam::{GraphicsKey, GraphicsProgram, Surface};
    use super::super::submit::{Backend, BackendError, Cfg, CmdId, Effect, MAX_QUEUES, SubmitItem};
    use super::*;
    use std::sync::atomic::AtomicBool;

    const BASE: u64 = 0x4_0000_0000;
    const WIN: u64 = 0x10;
    const LABEL: u64 = BASE + 0x9000;

    /// Real live queue for the isolated depth relocation test. It has no
    /// shader store and records only the test's engine utility work.
    pub(in crate::gpu::native_frame) struct DepthTestLive {
        queue: Arc<LiveQueue>,
        spine: Arc<Spine>,
        slot: usize,
    }

    impl DepthTestLive {
        pub fn new(images: Box<dyn ImageStore>, sparse: bool) -> Self {
            let spine = super::super::submit::global().unwrap();
            spine.set_live();
            let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
            let arena = Arc::new(LiveArena::new(host(), Arc::new(VkWindows::new()), spine.clone()));
            let mut draw = NoDraw::plain();
            draw.leaf = Arc::new(RenderLeaf::vk());
            let shared = LiveShared::new(arena, Arc::new(NoShaders), images, Some(Box::new(draw)),
                Box::new(|| Ok(Box::new(NoDraw::plain()))));
            shared.attach_sparse(&spine, crate::gpu::vk::try_ctx().filter(|_| sparse).map(|c| &c.sparse));
            let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
            let (queue, _, _) = queue_parts(shared, spine.clone(), slot, true, Arc::new(NoSlots), Box::new(VkOps), Box::new(ring));
            Self { queue, spine, slot }
        }

        pub fn with_io<R>(&self, f: impl FnOnce(&mut Io<'_>) -> R) -> R {
            let mut recorder = self.queue.rec.lock();
            recorder.begin_call();
            let arena = QueueArena::new(&self.queue.shared.arena, &self.spine, self.slot);
            let mut sink = LiveHoles::new(self.queue.holes.clone());
            f(&mut Io { arena: &arena, rec: &mut *recorder, holes: &mut sink })
        }

        pub fn new_submission(&self) { LiveCp::before_submission(&*self.queue); }

        pub(in crate::gpu::native_frame) fn witness_timeline(&self) -> super::super::live_draw::SpineTimeline {
            super::super::live_draw::SpineTimeline { spine: self.spine.clone(), slot: self.slot }
        }

        pub(in crate::gpu::native_frame) fn retire_witness_image(&self, image: vk::Image) {
            self.queue.shared.arena.life().bury(image);
        }

        pub(in crate::gpu::native_frame) fn stop_witness_queue(&self) {
            self.spine.stop_session(super::super::submit::name::STOP_SHUTDOWN);
        }

        pub fn finish(&self) -> u64 {
            let pending = self.spine.flush(self.slot).unwrap();
            assert!(self.spine.wait_done(self.slot, pending, Duration::from_secs(10)));
            self.spine.submit_binds().unwrap();
            // A bare unbind may have no subsequent graphics batch yet.
            // Wait for it on the actual device before inspecting its value. Through `Ctx::wait_idle`, which holds every queue: Vulkan,
            // vkDeviceWaitIdle, "Host access to all VkQueue objects created from device must be externally synchronized" (the spine
            // threads submit on the main queue meanwhile).
            crate::gpu::vk::ctx().wait_idle();
            self.spine.bind_done()
        }

        pub fn reap(&self) {
            let done = |slot| self.spine.done(slot);
            let gate = RetireGate { life: self.queue.shared.arena.life(), done: &done };
            self.queue.shared.lock_images().0.reap(&gate);
        }
    }

    type Log = Arc<Mutex<Vec<(u64, String)>>>;

    #[derive(Default)]
    struct Fake {
        vals: [AtomicU64; MAX_QUEUES],
        top: [AtomicU64; MAX_QUEUES],
        next: AtomicU64,
        /// (queue slot, batch value, command buffer) of every submitted item.
        submits: Mutex<Vec<(usize, u64, Option<CmdId>)>>,
        /// (command buffer, offset in the one window, bytes) of every buffer update recorded: what the device writes into the
        /// game's memory when it runs the command buffer.
        updates: Mutex<Vec<(u64, u64, Vec<u8>)>>,
        /// The game's memory the device writes into (the window is imported in place), and how many submits it has run.
        mem: Mutex<Option<Arc<SparseHost>>>,
        ran: std::sync::atomic::AtomicUsize,
        /// Whether the made-up device has the LOD feedback buffer and kernel (`CmdOps::lod_ready`): no test touches the process's real
        /// device, whatever other tests of the process have started.
        lod_feed: AtomicBool,
        /// Whether the made-up device offers graphics side batches (`Backend::side_offered`), and what it was given: (queue slot, value it signals, batch it follows, command buffer).
        side: AtomicBool,
        sides: Mutex<Vec<(usize, u64, u64, CmdId)>>,
    }

    impl Backend for Fake {
        fn side_offered(&self, _slot: usize) -> bool {
            self.side.load(Ordering::SeqCst)
        }
        fn side_begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
            Ok(self.next.fetch_add(1, Ordering::SeqCst) + 100)
        }
        fn side_reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
            Ok(())
        }
        fn side_submit(&self, slot: usize, side: &super::super::submit::Side) -> Result<(), BackendError> {
            self.sides.lock().push((slot, side.value, side.after, side.cmd));
            Ok(())
        }
        fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
            Ok(())
        }
        fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
            Ok(self.next.fetch_add(1, Ordering::SeqCst) + 100)
        }
        fn wait_barrier(&self, _cmd: CmdId) {}
        fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
            for i in items {
                self.submits.lock().push((slot, i.value, i.cmd));
                self.top[slot].fetch_max(i.value, Ordering::SeqCst);
            }
            Ok(())
        }
        fn value(&self, slot: usize) -> Result<u64, BackendError> {
            Ok(self.vals[slot].load(Ordering::SeqCst))
        }
        fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
            std::thread::sleep(Duration::from_millis(1));
            Ok(())
        }
    }

    impl Fake {
        /// The device runs the submitted command buffers: their buffer updates reach the game's memory (not yet signalled done).
        fn run_device(&self) {
            let submits = self.submits.lock();
            let from = self.ran.swap(submits.len(), Ordering::SeqCst);
            let Some(host) = self.mem.lock().clone() else { return };
            let updates = self.updates.lock();
            for (_, _, cmd) in submits.iter().skip(from) {
                for (cb, off, data) in updates.iter().filter(|u| Some(u.0) == *cmd) {
                    let _ = cb;
                    for (i, w) in data.chunks(4).enumerate() {
                        host.put(BASE + off + 4 * i as u64, &[u32::from_le_bytes([w[0], w[1], w[2], w[3]])]);
                    }
                }
            }
        }

        fn complete_all(&self) {
            self.run_device();
            for s in 0..MAX_QUEUES {
                self.vals[s].fetch_max(self.top[s].load(Ordering::SeqCst), Ordering::SeqCst);
            }
        }
    }

    fn quick() -> Cfg {
        Cfg {
            gpu_stall: Duration::from_millis(80),
            report: Duration::from_millis(90),
            ring_full: Duration::from_millis(60),
            progress_stall: Duration::from_millis(50),
            scan: Duration::from_millis(1),
            cycle_poll: Duration::from_millis(5),
        }
    }

    /// One window over all of the game's memory.
    struct OneWindow;

    impl Windows for OneWindow {
        fn window(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            Ok(BufRef { buffer: vk::Buffer::from_raw(WIN), offset: r.base - BASE, len: r.len })
        }
        fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> {
            (buffer.as_raw() == WIN).then_some(BASE)
        }
    }

    /// One window over all of the game's memory, with the device run table such a window has: guest [BASE, BASE + 1 MiB) at device address 0x20_0000.
    struct RunWindow;

    impl Windows for RunWindow {
        fn window(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            OneWindow.window(r)
        }
        fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> {
            OneWindow.guest_of(buffer)
        }
        fn device_runs(&self) -> Option<DeviceRuns> {
            Some(DeviceRuns { version: 3, runs: Arc::new(vec![DevRun { start: BASE, end: BASE + (1 << 20), dev: 0x20_0000 }]) })
        }
    }

    thread_local! {
        /// What a draw lane that runs saw of its context on this thread: (ring address, a gate block, notes given, runs in the table).
        static SEEN: std::cell::RefCell<Vec<(u64, u64, bool, Option<usize>)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Logs the commands a batch's command buffer is given: (command buffer, what).
    struct LogOps(Log, Arc<Fake>);

    impl CmdOps for LogOps {
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.lock().push((cb.as_raw(), "barrier_all".into()));
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.lock().push((cb.as_raw(), "barrier_cp".into()));
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, _i: vk::Image, _a: vk::ImageAspectFlags, _s: ImgStep) {
            self.0.lock().push((cb.as_raw(), "image_barrier".into()));
        }
        fn images_move(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
            self.0.lock().push((cb.as_raw(), format!("images_move {}", images.len())));
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, _b: vk::Buffer, offset: u64, data: &[u8]) {
            self.0.lock().push((cb.as_raw(), format!("update {offset:#x} {}", data.len())));
            self.1.updates.lock().push((cb.as_raw(), offset, data.to_vec()));
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, _s: vk::Buffer, _d: vk::Buffer, so: u64, d: u64, n: u64) {
            self.0.lock().push((cb.as_raw(), format!("copy {so:#x} {d:#x} {n}")));
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, _b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.lock().push((cb.as_raw(), format!("fill {offset:#x} {size} {v:#x}")));
        }
        fn game_stamp(&self, _slot: usize, cb: vk::CommandBuffer, top: bool) -> Result<u64, &'static str> {
            self.0.lock().push((cb.as_raw(), format!("write_timestamp top={top}")));
            Ok(0x77)
        }
        fn lod_ready(&self) -> Result<(), &'static str> {
            if self.1.lod_feed.load(Ordering::SeqCst) {
                Ok(())
            } else {
                Err(super::super::lodfeed::name::UNAVAILABLE)
            }
        }
        fn lod_record(&self, cb: vk::CommandBuffer, _dst: &BufRef, plan: &super::super::lodfeed::PacketPlan, _ring: u64, _detail: u32) -> Result<(), &'static str> {
            self.0.lock().push((cb.as_raw(), format!("lod_stats write={}", plan.write)));
            Ok(())
        }
    }

    struct NoImages;

    impl ImageStore for NoImages {
        fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _w: bool) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
    }

    /// A store that serves every texture fetch with a surface of that base (no image).
    #[derive(Default)]
    struct PinStore;

    impl ImageStore for PinStore {
        fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
            Ok(Surface { base: u64::from(t[0]), image: vk::Image::null(), view: vk::ImageView::null(), format: vk::Format::UNDEFINED, extent: vk::Extent3D::default(), aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR })
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
    }

    struct NoShaders;

    impl ComputeStore for NoShaders {
        fn compute(&self, _id: &ComputeId) -> Result<CsProgram, &'static str> {
            Err(hole::STORE_MISS)
        }
    }

    impl ShaderStore for NoShaders {
        fn graphics(&self, _key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
            Err(hole::STORE_MISS)
        }
    }

    struct NoSlots;

    impl ComputeSlotSource for NoSlots {
        fn slots(&self, _id: &ComputeId) -> Result<ComputeSlots, &'static str> {
            Err(hole::STORE_MISS)
        }
    }

    /// A draw lane that runs nothing: every draw is skipped by the name it is given. `runs`: it says it runs draws (then a draw that gets
    /// here is `run`, which is counted and refused as `fake_run`).
    struct NoDraw {
        leaf: Arc<RenderLeaf>,
        closed: Arc<AtomicU64>,
        skipped: Arc<Mutex<Vec<&'static str>>>,
        runs: bool,
    }

    impl NoDraw {
        /// A lane no test looks at (its own leaf, nothing shared).
        fn plain() -> NoDraw {
            NoDraw { leaf: Arc::new(RenderLeaf::new(Box::new(|_| {}))), closed: Arc::new(AtomicU64::new(0)), skipped: Arc::new(Mutex::new(Vec::new())), runs: false }
        }
    }

    impl DrawSkip for NoDraw {
        fn skip(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
            self.skipped.lock().push(name);
            Verdict::Skip(name)
        }
        fn runs(&self) -> bool {
            self.runs
        }
        fn run(&mut self, _at: &At, _c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
            SEEN.with(|s| s.borrow_mut().push((cx.ring, cx.gates.take(2), cx.notes.is_some(), cx.io.arena.device_runs().map(|r| r.runs.len()))));
            self.skipped.lock().push("fake_run");
            Verdict::Skip("fake_run")
        }
        fn close(&mut self) {
            self.closed.fetch_add(1, Ordering::SeqCst);
        }
        fn leaf(&self) -> Option<Arc<RenderLeaf>> {
            Some(self.leaf.clone())
        }
    }

    /// A ring of `cap` blocks that has to be reset once full.
    struct FakeRing {
        used: u64,
        cap: u64,
        resets: Arc<AtomicU64>,
    }

    impl CsGpu for FakeRing {
        fn storage_align(&self) -> u64 {
            256
        }
        fn max_range(&self) -> u64 {
            1 << 28
        }
        fn upload(&mut self, _cb: vk::CommandBuffer, _w: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
            Ok((vk::Buffer::from_raw(50), 0))
        }
        fn dispatch(&mut self, _cb: vk::CommandBuffer, _o: &ComputeObject, _d: &[Desc], _l: Launch) -> Result<(), &'static str> {
            Ok(())
        }
        #[cfg(feature = "loop-watchdog")]
        fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
            Ok(vk::Buffer::from_raw(60))
        }
        fn reset(&mut self) {
            self.used = 0;
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl RingGpu for FakeRing {
        fn fits(&self, bytes: u64) -> bool {
            self.used + bytes <= self.cap
        }
    }

    struct Pump {
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl Pump {
        /// A thread that completes every submitted batch and runs the completion pass, as the device and the completion thread would.
        fn start(fake: &Arc<Fake>, spine: &Arc<Spine>) -> Pump {
            let stop = Arc::new(AtomicBool::new(false));
            let (f, sp, s) = (fake.clone(), spine.clone(), stop.clone());
            let handle = std::thread::spawn(move || {
                while !s.load(Ordering::SeqCst) {
                    f.complete_all();
                    sp.step(std::time::Instant::now());
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
            Pump { stop, handle: Some(handle) }
        }
    }

    impl Drop for Pump {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    struct Rig {
        fake: Arc<Fake>,
        host: Arc<SparseHost>,
        spine: Arc<Spine>,
        arena: Arc<LiveArena>,
        queue: Arc<LiveQueue>,
        dispatch: Mutex<LiveDispatch>,
        log: Log,
        slot: usize,
        /// The gfx queue's rendering-instance leaf: its end is logged on the command buffer it ended in, as `end_rendering`.
        leaf: Arc<RenderLeaf>,
        /// Dispatches that closed the draw lane, the draws it was given by name, and the draws hook of the gfx queue.
        closed: Arc<AtomicU64>,
        skipped: Arc<Mutex<Vec<&'static str>>>,
        draws: Mutex<LiveDraws>,
    }

    impl Rig {
        fn new(live: bool) -> Rig {
            Rig::build(live, false, Box::new(NoImages))
        }

        fn with(live: bool, runs: bool) -> Rig {
            Rig::build(live, runs, Box::new(NoImages))
        }

        fn with_images(live: bool, images: Box<dyn ImageStore>) -> Rig {
            Rig::build(live, false, images)
        }

        fn build(live: bool, runs: bool, images: Box<dyn ImageStore>) -> Rig {
            Rig::build_over(live, runs, images, Arc::new(OneWindow))
        }

        fn build_over(live: bool, runs: bool, images: Box<dyn ImageStore>, windows: Arc<dyn Windows>) -> Rig {
            Rig::build_lane(live, runs, images, windows, None)
        }

        /// A rig whose gfx queue's draw lane is `lane` (a test's own, `runs` true: the lane gets the draw).
        fn with_lane(images: Box<dyn ImageStore>, lane: Box<dyn DrawSkip>) -> Rig {
            Rig::build_lane(true, true, images, Arc::new(OneWindow), Some(lane))
        }

        fn build_lane(live: bool, runs: bool, images: Box<dyn ImageStore>, windows: Arc<dyn Windows>, lane: Option<Box<dyn DrawSkip>>) -> Rig {
            let fake = Arc::new(Fake::default());
            let host = Arc::new(SparseHost::new());
            *fake.mem.lock() = Some(host.clone());
            let spine = Spine::new(fake.clone(), host.clone(), quick());
            if live {
                spine.set_live();
            }
            let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
            let arena = Arc::new(LiveArena::new(host.clone(), windows, spine.clone()));
            let log: Log = Arc::new(Mutex::new(Vec::new()));
            let ended = log.clone();
            let leaf = Arc::new(RenderLeaf::new(Box::new(move |cb| ended.lock().push((cb.as_raw(), "end_rendering".into())))));
            let (closed, skipped) = (Arc::new(AtomicU64::new(0)), Arc::new(Mutex::new(Vec::new())));
            let draw = NoDraw { leaf: leaf.clone(), closed: closed.clone(), skipped: skipped.clone(), runs };
            // The gfx queue takes the lane the install made first; another queue's lane is made on its first draw (it skips by name).
            let other = NoDraw { leaf: leaf.clone(), closed: closed.clone(), skipped: skipped.clone(), runs };
            let other = Mutex::new(Some(other));
            let make: DrawMaker = Box::new(move || {
                let d = other.lock().take().unwrap_or_else(NoDraw::plain);
                Ok(Box::new(d) as Box<dyn DrawSkip>)
            });
            let lane: Box<dyn DrawSkip> = lane.unwrap_or_else(|| Box::new(draw));
            let shared = LiveShared::new(arena.clone(), Arc::new(NoShaders), images, Some(lane), make);
            let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
            let (queue, dispatch, draws) = queue_parts(shared, spine.clone(), slot, true, Arc::new(NoSlots), Box::new(LogOps(log.clone(), fake.clone())), Box::new(ring));
            Rig { fake, host, spine, arena, queue, dispatch: Mutex::new(dispatch), log, slot, leaf, closed, skipped, draws: Mutex::new(draws) }
        }

        fn buf(&self, addr: u64, len: u64) -> BufRef {
            self.arena.locate(GuestRange { base: addr, len }).unwrap()
        }

        /// The commands of the command buffer a submitted batch carried.
        fn ops_of(&self, value: u64) -> Vec<String> {
            let cmd = self.fake.submits.lock().iter().find(|s| s.1 == value).and_then(|s| s.2).expect("batch submitted with a command buffer");
            self.log.lock().iter().filter(|(cb, _)| *cb == cmd).map(|(_, w)| w.clone()).collect()
        }
    }

    // ---- a CP copy asks the word book, not the book or the image store, whether its source was written by a skipped command ----

    #[test]
    fn live_cp_copy_of_a_source_no_skipped_command_wrote_takes_no_book_lock() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        // The book's write lock is held here for the whole copy: a copy that asked for it would block and never finish. (The image store is
        // taken, for one `memory_written` of the destination, `void_fills`: it is not held here.)
        let world = r.queue.shared.book.book.write();
        let (tx, rx) = std::sync::mpsc::channel();
        let q = r.queue.clone();
        let t = std::thread::spawn(move || {
            for k in 0..64u64 {
                q.copy(a + 0x4000 + 0x100 * k, a + 0x100 * k, 0x40).unwrap();
            }
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("64 CP copies finished while another thread held the book");
        drop(world);
        t.join().unwrap();
        assert!(!r.queue.shared.words.covers(a + 0x4000, 0x4000), "nothing was noted: the destinations are clean");
    }

    #[test]
    fn live_cp_copy_of_a_source_a_skipped_command_wrote_notes_the_destination_on_both_books() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        // A skipped command wrote [a, a + 0x80): on the unrun book and, through the feed, on the word book.
        r.queue.shared.note_unrecorded(GuestRange { base: a, len: 0x80 }, r.slot, &r.spine, "test");
        assert!(r.queue.shared.words.covers(a + 0x40, 4));
        // A copy from the middle of it: the destination is noted by the CP (NO_CMD) on the unrun book and on the word book.
        r.queue.copy(a + 0x2000, a + 0x40, 0x20).unwrap();
        assert!(r.queue.shared.book.book.read().covers_known(GuestRange { base: a + 0x2000, len: 0x20 }));
        assert!(r.queue.shared.words.covers(a + 0x2000, 0x20));
        assert!(!r.queue.shared.words.covers(a + 0x2020, 0x20), "only the copied bytes");
        // A copy from the destination follows the chain.
        r.queue.copy(a + 0x3000, a + 0x2000, 0x20).unwrap();
        assert!(r.queue.shared.words.covers(a + 0x3000, 0x20));
        // A copy from clean memory notes nothing.
        r.queue.copy(a + 0x5000, a + 0x4000, 0x20).unwrap();
        assert!(!r.queue.shared.words.covers(a + 0x5000, 0x20));
    }

    // ---- the LOD_STATS packet (`lodfeed`): decided by its words, recorded only where the engine has its feedback buffer ----

    #[test]
    fn live_lod_stats_packet_is_named_when_it_cannot_be_done_and_the_range_it_named_stays_unwritten() {
        use super::super::lodfeed::{LodSink, name as lname, packet_name as pname};
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        // Words the source gives no meaning: named, nothing recorded, and the part of the game's buffer the packet named is on the books as
        // not written (a read of it stops by name), up to the 0x840 bytes of entries.
        assert_eq!(r.queue.lod_stats(a, 0x1000, 1), Err(lname::FLAGS), "a reserved bit has no meaning in any source");
        assert!(r.queue.shared.words.covers(a + 0x40, 8) && r.queue.shared.words.covers(a + 0x838, 8));
        assert_eq!(r.queue.lod_stats(a + 0x4004, 0x1000, 0x80000), Err(lname::BUFFER_UNALIGNED));
        assert!(r.queue.shared.words.covers(a + 0x4004 + 0x40, 8));
        // Too small: only the size it declared.
        assert_eq!(r.queue.lod_stats(a + 0x8000, 0x100, 0x80000), Err(lname::BUFFER_TOO_SMALL));
        assert!(r.queue.shared.words.covers(a + 0x8000 + 0xF8, 8));
        assert!(!r.queue.shared.words.covers(a + 0x8000 + 0x100, 8));
        // Size 0: nothing to book.
        assert_eq!(r.queue.lod_stats(a + 0xC000, 0, 0x80000), Err(lname::BUFFER_TOO_SMALL));
        assert!(!r.queue.shared.words.covers(a + 0xC000, 8));
        // Must change nothing: no buffer names nothing and books nothing.
        assert_eq!(r.queue.lod_stats(0, 0x1000, 0), Ok(()));
        assert!(!r.queue.shared.words.covers(0, 8));
        assert!(!r.queue.recording(), "no kernel was recorded");
        // A queue that is not the graphics queue gets no answer (PAL has the packet in the ME header only), whatever the words say.
        let other = LiveQueue {
            shared: r.queue.shared.clone(),
            spine: r.queue.spine.clone(),
            slot: r.queue.slot,
            gfx: false,
            rec: r.queue.rec.clone(),
            holes: r.queue.holes.clone(),
            draw: r.queue.draw.clone(),
            stops_seen: Mutex::new(super::super::Skips::default()),
            present: Mutex::new(super::super::livepresent::Presenter::new(Box::new(super::super::livepresent::VkPresentOps))),
        };
        let b = BASE + 0x20000;
        assert_eq!(other.lod_stats(b, 0x1000, 0x80000), Err(pname::NOT_GRAPHICS_QUEUE));
        assert!(r.queue.shared.words.covers(b + 0x40, 8));
        assert_eq!(other.lod_stats(0, 0, 0), Ok(()));
        assert!(!r.queue.recording());
        // A handled packet where the engine has no feedback buffer (no device here): named, and the game's range is on the books as not
        // written, so a read of it is refused by name (never a zero). With a device the kernel is recorded for it.
        let c = a + 0x6000;
        r.fake.lod_feed.store(false, Ordering::SeqCst);
        assert_eq!(r.queue.lod_stats(c, 0x1000, 0x80000), Err(lname::UNAVAILABLE));
        assert!(r.queue.shared.words.covers(c + 0x40, 8));
        assert!(!r.queue.recording(), "nothing was recorded for it either");
        // With the feedback buffer and kernel (the made-up device has them): the kernel is in the stream, on the command buffer of the batch,
        // and the packet's own range is the part the kernel writes (no refusal names it, so it is not on the books as unwritten).
        r.fake.lod_feed.store(true, Ordering::SeqCst);
        let d = a + 0x10000;
        match r.queue.lod_stats(d, 0x1000, 0x80000) {
            Ok(()) => {}
            // (The process's interval is shared by the tests of the process, so the answer is Ok or a name of the lod_stats family.)
            Err(why) => assert!(why.starts_with("lod_stats_"), "{why}"),
        }
        assert!(r.queue.recording(), "the kernel is in the stream");
        assert_eq!(r.log.lock().iter().filter(|(_, o)| o.starts_with("lod_stats")).count(), 1, "one kernel for the one packet");
    }

    // ---- P1..P7: seven recorded operations, in order, ahead of the label that follows them ----

    #[test]
    fn live_seven_recorded_ops_are_in_the_batch_before_the_label() {
        let r = Rig::new(true);
        let pump = Pump::start(&r.fake, &r.spine);
        let a = BASE + 0x1000;
        let value = r.spine.open_value(r.slot);
        {
            let mut rec = r.queue.rec.lock();
            // P1..P3: three shader writes of three ranges (a dispatch's uses), P4: a copy, P5: a fill, P6: CP words, P7: a shader write.
            for k in 0..3 {
                rec.buffer_use(r.buf(a + 0x100 * k, 0x80), Use::Write);
            }
            rec.cp_copy(r.buf(a + 0x1000, 0x40), r.buf(a + 0x2000, 0x40)).unwrap();
            rec.cp_fill(r.buf(a + 0x3000, 0x40), 0xAB).unwrap();
        }
        assert_eq!(r.queue.stream_words(&[(a + 0x4000, 7)], None).unwrap().recorded, 1);
        r.queue.rec.lock().buffer_use(r.buf(a + 0x5000, 0x80), Use::Write);
        assert!(r.queue.recording(), "the queue holds recorded GPU work");
        // The label follows the seven operations (RELEASE_MEM after them in the stream).
        assert_eq!(r.spine.release(r.slot, vec![Effect::Label { addr: LABEL, value: 5, wide: false }]).unwrap(), value);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        // Everything recorded was in the one batch the label waits for.
        let ops = r.ops_of(value);
        assert_eq!(ops.first().map(String::as_str), Some("barrier_all"), "a batch starts with a memory dependency");
        let at = |p: &str| ops.iter().position(|o| o.starts_with(p)).unwrap_or_else(|| panic!("{p} missing from {ops:?}"));
        assert!(at("copy") < at("fill") && at("fill") < at("update"), "{ops:?}");
        assert!(ops.iter().filter(|o| *o == "barrier_cp").count() >= 3, "a barrier before each in-stream CP op: {ops:?}");
        // The label is written by the completion thread only after the batch's value passed.
        let t = std::time::Instant::now();
        while r.host.get(LABEL) != 5 {
            assert!(t.elapsed() < Duration::from_secs(2), "label never written");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(r.spine.done_value(r.slot) >= value, "the label is written only after its batch is done");
        // Published: the word is in memory, the pending tables are empty.
        assert_eq!(r.host.get(a + 0x4000), 7);
        assert_eq!(r.arena.pending(), (0, 0));
        drop(pump);
    }

    #[test]
    fn live_label_is_not_written_while_the_batch_is_not_done() {
        // No pump: the device never completes the batch, so nothing after it may be visible.
        let r = Rig::new(true);
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        r.spine.release(r.slot, vec![Effect::Label { addr: LABEL, value: 9, wide: false }]).unwrap();
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.spine.step(std::time::Instant::now());
        assert_eq!(r.host.get(LABEL), 0);
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert_eq!(r.host.get(LABEL), 9);
    }

    #[test]
    fn live_words_behind_gpu_work_are_deferred_and_read_from_the_overlay() {
        let r = Rig::new(true);
        let w = BASE + 0x2000;
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        assert!(r.spine.would_defer_words(r.slot), "behind recorded GPU work the words wait for it");
        let s = r.queue.stream_words(&[(w, 0x55)], None).unwrap();
        assert_eq!((s.recorded, s.batch), (1, Some(r.spine.open_value(r.slot))));
        assert_eq!(r.host.get(w), 0, "not in memory yet");
        let mut out = [0u8; 4];
        r.arena.read(GuestRange { base: w, len: 4 }, &mut out).unwrap();
        assert_eq!(u32::from_le_bytes(out), 0x55, "the overlay answers the unpublished word");
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert_eq!(r.host.get(w), 0x55);
    }

    #[test]
    fn live_deferred_word_has_one_writer_the_stream_and_a_game_rewrite_is_not_undone() {
        let r = Rig::new(true);
        let w = BASE + 0x2000;
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        let s = r.queue.stream_words(&[(w, 0x55)], Some((w, 0x55, false))).unwrap();
        assert_eq!(s.recorded, 1);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        // The device runs the batch: the stream's update puts the word in the game's memory, ahead of the batch's completion.
        r.fake.run_device();
        assert_eq!(r.host.get(w), 0x55, "the stream wrote the word at its place");
        // The game sees it and resets it (a label reset) before the batch is published.
        r.host.put(w, &[0x77]);
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert!(r.spine.done_value(r.slot) >= s.batch.unwrap(), "the batch is published");
        assert_eq!(r.host.get(w), 0x77, "no CPU effect writes the word again");
        assert_eq!(r.arena.pending(), (0, 0));
    }

    #[test]
    fn live_word_after_a_pending_cpu_label_to_its_address_keeps_the_cpu_effect() {
        let r = Rig::new(true);
        let w = BASE + 0x2000;
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        r.spine.release(r.slot, vec![Effect::Label { addr: w, value: 5, wide: false }]).unwrap();
        assert!(r.spine.cpu_effect_over(r.slot, &[(w, 0)]), "a pending label writes the address");
        assert!(!r.spine.cpu_effect_over(r.slot, &[(w + 4, 0)]));
        // Once published it no longer holds the stream back.
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert!(!r.spine.cpu_effect_over(r.slot, &[(w, 0)]));
    }

    // ---- ex3refuse: gpu_read_of_pending_cp_effect and write_history_full, as the live queue names them ----

    #[test]
    fn live_gpu_read_over_a_pending_cp_effect_is_refused_by_name_and_counted_once() {
        use super::super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT as NAME;
        let r = Rig::new(true);
        let (w, other) = (BASE + 0x2000, BASE + 0x3000);
        let qa = QueueArena::new(&r.arena, &r.spine, r.slot);
        let range = |base, len| GuestRange { base, len };
        // Nothing pending: every range is located as before.
        assert!(qa.locate(range(w, 0x100)).is_ok());
        r.spine.release(r.slot, vec![Effect::Label { addr: w, value: 5, wide: false }]).unwrap();
        // A binding that meets the label's dword, an index range that ends in it, an argument that is it: refused by name.
        assert_eq!(qa.locate(range(w - 0x40, 0x41)).err(), Some(NAME));
        assert_eq!(qa.locate(range(w, 4)).err(), Some(NAME));
        assert_eq!(qa.locate(range(w + 3, 0x100)).err(), Some(NAME));
        // Must change nothing: ranges beside the dword, and another page, are located; the CP's own stream write is not a read.
        assert!(qa.locate(range(w + 4, 0x100)).is_ok());
        assert!(qa.locate(range(w - 0x40, 0x40)).is_ok());
        assert!(qa.locate(range(other, 0x100)).is_ok());
        assert!(r.queue.locate(range(w, 4)).is_ok());
        // The skip list names the three refusals once.
        let mut skips = crate::gpu::native_frame::Skips::default();
        r.queue.end_submission(&mut skips);
        assert_eq!(skips.count(NAME), 3);
        r.queue.end_submission(&mut skips);
        assert_eq!(skips.count(NAME), 3);
        assert_eq!(skips.count(super::super::submit::pending::WRITE_HISTORY_FULL), 0);
        // Written: located again.
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert!(qa.locate(range(w, 4)).is_ok());
    }

    #[test]
    fn live_cpu_words_the_stream_also_wrote_do_not_refuse_their_own_queue() {
        use super::super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT as NAME;
        let r = Rig::new(true);
        let w = BASE + 0x2000;
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        r.spine.release(r.slot, vec![Effect::Label { addr: w, value: 5, wide: false }]).unwrap();
        // A word to the label's address: the CPU effect stays its writer and the stream also writes it.
        let batch = r.spine.write_words(r.slot, vec![(w, 7)], None).unwrap().unwrap();
        r.queue.cpu_words(&[(w, 7)], batch, true).unwrap();
        let own = QueueArena::new(&r.arena, &r.spine, r.slot);
        // (The label at the same address is written first and the word last: the stream's value is the final one.)
        assert!(own.locate(GuestRange { base: w, len: 4 }).is_ok());
        // The label of a word the stream did not write is still refused.
        r.spine.release(r.slot, vec![Effect::Label { addr: w + 0x80, value: 6, wide: false }]).unwrap();
        assert_eq!(own.locate(GuestRange { base: w + 0x80, len: 4 }).err(), Some(NAME));
        // A second word, past it, that the stream also wrote.
        let w2 = w + 0x40;
        let batch = r.spine.write_words(r.slot, vec![(w2, 1)], None).unwrap().unwrap();
        r.queue.cpu_words(&[(w2, 1)], batch, true).unwrap();
        assert!(own.locate(GuestRange { base: w2, len: 4 }).is_ok(), "the queue's own stream wrote it at its place");
        // Another queue is not ordered by this queue's stream.
        let c = r.spine.attach(0x77, "acb").unwrap();
        let foreign = QueueArena::new(&r.arena, &r.spine, c);
        assert_eq!(foreign.locate(GuestRange { base: w2, len: 4 }).err(), Some(NAME));
    }

    #[test]
    fn live_a_full_write_history_is_named_in_the_skip_list() {
        use super::super::submit::pending::WRITE_HISTORY_FULL as NAME;
        let r = Rig::new(true);
        r.spine.release(r.slot, vec![Effect::Label { addr: BASE + 0x2000, value: 1, wide: false }]).unwrap();
        let words: Vec<(u64, u32)> = (0..(1u64 << 18) + 2).map(|i| (BASE + 0x100_0000 + 4 * i, 1)).collect();
        r.spine.write_words(r.slot, words, None).unwrap();
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        let mut skips = crate::gpu::native_frame::Skips::default();
        r.queue.end_submission(&mut skips);
        assert_eq!(skips.count(NAME), 3, "the label's address and two words did not fit");
        r.queue.end_submission(&mut skips);
        assert_eq!(skips.count(NAME), 3, "named once");
    }

    // ---- must change nothing: native options off ----

    #[test]
    fn live_options_off_change_nothing() {
        assert_eq!(store_path_from(None), None);
        assert_eq!(store_path_from(Some("")), None);
        assert_eq!(store_path_from(Some("   ")), None);
        assert_eq!(store_path_from(Some(" x ")), Some(PathBuf::from("x")));
        // Without `set_live` the spine writes a WRITE_DATA at once, with GPU work open or not, as it always did.
        let r = Rig::new(false);
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x1000, 0x80), Use::Write);
        let w = BASE + 0x3000;
        assert_eq!(r.spine.write_words(r.slot, vec![(w, 3)], None).unwrap(), None);
        assert_eq!(r.host.get(w), 3);
        // A reader with no live engine: no hook answers, nothing is waited for.
        let mut reader_has_live: Option<Arc<dyn LiveCp>> = None;
        assert!(reader_has_live.take().is_none());
    }

    // ---- the write table and the overlay ----

    #[test]
    fn live_mem_refuses_a_pending_gpu_write_and_forgets_it_when_done() {
        let mut m = Mem::default();
        let r = GuestRange { base: 0x1000, len: 16 };
        m.note_gpu(r, 0, 4);
        let mut out = [0u8; 16];
        assert_eq!(m.apply(r, &mut out), Err(name::DESC_BLOCK_GPU_WRITTEN));
        assert_eq!(m.writers(0x1008, 0x1010), vec![(0, 4)]);
        // A newer CP word over a dword answers it; the rest of the range stays refused.
        m.note_cp(&[(0x1000, 1), (0x1004, 2), (0x1008, 3), (0x100c, 4)], 0, 4);
        let mut out = [0u8; 16];
        assert_eq!(m.apply(r, &mut out), Ok(()));
        assert_eq!(out[0], 1);
        assert_eq!(out[12], 4);
        // An older CP word does not answer a later GPU write.
        let mut m = Mem::default();
        m.note_cp(&[(0x1000, 1)], 0, 3);
        m.note_gpu(GuestRange { base: 0x1000, len: 4 }, 0, 4);
        assert_eq!(m.apply(GuestRange { base: 0x1000, len: 4 }, &mut [0u8; 4]), Err(name::DESC_BLOCK_GPU_WRITTEN));
        m.prune(&|_| 4);
        assert_eq!(m.pending(), (0, 0));
        assert_eq!(m.apply(GuestRange { base: 0x1000, len: 4 }, &mut [0u8; 4]), Ok(()));
    }

    #[test]
    fn live_recorder_never_reads_back() {
        let r = Rig::new(true);
        let mut out = [0u8; 4];
        assert_eq!(r.queue.rec.lock().read_back(r.buf(BASE + 0x1000, 4), &mut out), Err(name::LIVE_NO_READ_BACK));
    }

    #[test]
    fn live_recorder_hazard_is_by_guest_address() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let mut rec = r.queue.rec.lock();
        rec.buffer_use(r.buf(a, 0x100), Use::Write);
        // A second window over the same memory is another buffer handle: the guest range still meets the write.
        assert!(rec.would_barrier(r.buf(a + 0x80, 0x100), Use::Read));
        assert!(!rec.would_barrier(r.buf(a + 0x1000, 0x100), Use::Read));
    }

    // ---- the ring, and the hooks ----

    #[test]
    fn live_ring_wraps_only_after_the_queue_is_done() {
        let fake = Arc::new(Fake::default());
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(fake.clone(), host, quick());
        let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let resets = Arc::new(AtomicU64::new(0));
        let mut g = LiveGpu::new(Box::new(FakeRing { used: 256, cap: 256, resets: resets.clone() }), spine.clone(), slot);
        assert_eq!(g.reserve(0), Ok(()), "a block that fits needs no wait");
        // The open batch holds a command buffer a dispatch recorded: the wrap submits it and waits for it.
        spine.open_cmd(slot).unwrap();
        // No completion: the wait gives up with the ring's own name and the ring is not reset.
        assert_eq!(g.reserve(256), Err(refusal::SGPR_RING_FULL));
        assert_eq!(resets.load(Ordering::SeqCst), 0);
        // With the device completing, the wrap goes ahead after the wait.
        spine.open_cmd(slot).unwrap();
        let _pump = Pump::start(&fake, &spine);
        assert_eq!(g.reserve(256), Ok(()));
        assert_eq!(resets.load(Ordering::SeqCst), 1);
        assert!(spine.done_value(slot) >= 1, "the reset came after the earlier batch was done");
    }

    #[test]
    fn live_hook_waits_for_the_native_writer() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::NoWriter);
        // A recorded write nobody completes: the hook gives up after the stall, by name.
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::TimedOut);
        // An unrelated range has no writer.
        assert_eq!(hooks.wait_for_writers(a + 0x1000, 0x40), Wait::NoWriter);
        // The device completes it: the hook sees it done once the queue submitted what it held.
        let _pump = Pump::start(&r.fake, &r.spine);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::Done);
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::NoWriter, "a finished writer is dropped from the table");
        assert!(hooks.row().contains("readback_wait_timeout=1"));
    }


    // ---- the rule for a CPU read of GPU output (live round 12): catch up, wait, then refuse what no native write answers ----

    /// A queue's slot with a note over `[a, a + 0x80)` made by a refused CP operation named `why`; the note's record sequence.
    fn note_over(r: &Rig, a: u64, why: &'static str) -> u64 {
        r.queue.shared.note_unrecorded(GuestRange { base: a, len: 0x80 }, r.slot, &r.spine, why);
        r.arena.words.look(a, 4).refused.expect("noted").0
    }

    #[test]
    fn live_hook_a_note_no_later_native_write_cut_is_an_unrun_writer_and_the_stop_names_it() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let rseq = note_over(&r, a, "live_cp_not_recorded");
        let w = hooks.wait_for_writers(a, 0x40);
        assert_eq!(w, Wait::UnrunWriter { rseq, slot: r.slot });
        assert_eq!(w.stop_name(), Some("cpu_read_of_unrun_output"));
        let line = stop_line(0xa1f560, a, 0x40, &w, &r.queue.shared.ring.lock(), 17);
        assert!(line.starts_with("NFRAME LIVE STOP cpu_read_of_unrun_output site eboot+0xa1f560 range 0x400001000+0x40 detail none writer slot0"), "{line}");
        assert!(line.contains("refusal live_cp_not_recorded") && line.ends_with("flip 17"), "{line}");
        // The read does not see it as a pass: a second look says the same (nothing consumed the note).
        assert_eq!(hooks.wait_for_writers(a + 0x20, 4), Wait::UnrunWriter { rseq, slot: r.slot });
        assert!(hooks.row().contains("cpu_read_of_unrun_output=2"), "{}", hooks.row());
    }

    #[test]
    fn live_hook_a_later_native_write_over_the_note_answers_it() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let _rseq = note_over(&r, a, "live_cp_not_recorded");
        // A native write of the first half only: the second half is still unrun output.
        r.queue.rec.lock().buffer_use(r.buf(a, 0x40), Use::Write);
        r.queue.shared.cut_fresh(&r.spine);
        let _pump = Pump::start(&r.fake, &r.spine);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert!(matches!(hooks.wait_for_writers(a + 0x40, 0x40), Wait::UnrunWriter { .. }), "the bytes past the write are still noted");
        // The writer is done, the read of its bytes is answered (Done: it waited, or NoWriter: it had finished).
        let w = hooks.wait_for_writers(a, 0x40);
        assert!(matches!(w, Wait::Done | Wait::NoWriter), "{w:?}");
        assert!(!r.arena.words.covers(a, 0x40), "the note over the written half is gone");
        assert!(r.arena.words.covers(a + 0x40, 0x40));
        // A write over the rest, recorded through a consumer's own feed (the stamp of the call): cut too.
        r.queue.rec.lock().buffer_use(r.buf(a + 0x40, 0x40), Use::Write);
        r.queue.shared.publish(&Unrun::default(), r.slot, &r.spine);
        assert!(!r.arena.words.covers(a, 0x80));
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert!(matches!(hooks.wait_for_writers(a, 0x80), Wait::Done | Wait::NoWriter));
    }

    #[test]
    fn live_hook_a_note_newer_than_the_native_write_stays() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        // The native write first, then a refused command over the same bytes: the newest writer is the refused one.
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        let rseq = note_over(&r, a, "live_cp_not_recorded");
        let _pump = Pump::start(&r.fake, &r.spine);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::UnrunWriter { rseq, slot: r.slot });
    }

    #[test]
    fn live_hook_a_range_never_written_is_no_writer_whatever_the_book_holds() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        note_over(&r, a, "live_cp_not_recorded");
        // Beside the note, before it, past it, and far away: nothing noted, nothing written.
        for probe in [a + 0x80, a - 0x40, a + 0x4000] {
            assert_eq!(hooks.wait_for_writers(probe, 0x40), Wait::NoWriter, "{probe:#x}");
        }
        // The empty book: also NoWriter, by the two-load path.
        let r2 = Rig::new(true);
        let h2 = Hooks::new(r2.spine.clone(), r2.arena.clone());
        assert!(r2.arena.words.quiet());
        assert_eq!(h2.wait_for_writers(a, 0x40), Wait::NoWriter);
        assert_eq!(h2.slow.load(Ordering::Relaxed), 0, "an empty book and no writer take no slow path");
    }

    // ---- the chain a STOP names: a reader of a surface or range is followed to the command that would have written its input ----

    fn first(name: &'static str, addr: u64) -> Option<First> {
        Some(First { name, detail: None, span: None, addr, surface: addr })
    }

    /// One consumer call booked: `bases` are what it fetched for writing, `would` the ranges it noted as written by an unrun command.
    #[allow(clippy::too_many_arguments)]
    fn call(r: &Rig, slot: usize, at: Option<&At>, first: Option<First>, fallback: &'static str, skipped: bool, bases: &[u64], would: &[GuestRange]) {
        let mut delta = Unrun { cmd: at.map_or(Unrun::NO_CMD, |a| a.seq), ..Unrun::default() };
        for w in would {
            delta.note(*w);
        }
        let spans: Vec<Span> = bases.iter().map(|&b| Span::whole(b)).collect();
        r.queue.shared.book_command(&spans, &[], &delta, slot, &r.spine, at, 0, first, fallback, skipped);
    }

    fn stop_of(r: &Rig, hooks: &Hooks, w: u64) -> String {
        let wait = hooks.wait_for_writers(w, 0x40);
        assert!(matches!(wait, Wait::UnrunWriter { .. }), "{wait:?}");
        stop_line(0xa1f560, w, 0x40, &wait, &r.queue.shared.ring.lock(), 5)
    }

    fn at(queue: u32, packet: u64, seq: u64) -> At {
        At { queue, submit: 1, packet, seq }
    }

    #[test]
    fn live_chain_a_reader_of_a_surface_a_skipped_draw_would_have_written_is_followed_to_the_draw() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (b, w) = (BASE + 0x8000, BASE + 0x1000);
        // A skipped draw whose target is the surface B; then a dispatch that reads B (read_before_write) and would write W.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x100, 4)), first(name::LIVE_DRAW_NOT_RUN, 0x100), name::LIVE_DRAW_NOT_RUN, true, &[b], &[]);
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x200, 9)), first(hole::READ_BEFORE_WRITE, b), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        // The game's CPU reads W: the STOP names the dispatch, then the draw that wrote B, a command refused for its own reason.
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains(&format!("writer q{} #9 program none refusal read_before_write", crate::gpu::GFX)), "{line}");
        assert!(line.contains(&format!("root q{} #4 program none live_draw_not_run (after 1 steps)", crate::gpu::GFX)), "{line}");
        assert!(line.contains(&format!("addr {b:#x}")) && line.contains(" > ") && line.contains(" would 0x") && line.contains("end root_refusal"), "{line}");
        assert!(line.ends_with("flip 5"), "{line}");
    }

    #[test]
    fn live_chain_a_surface_a_store_miss_dispatch_fetched_for_writing_names_that_dispatch_as_the_root() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (b, w) = (BASE + 0x8000, BASE + 0x1000);
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x300, 5)), first(hole::STORE_MISS, 0x300), "dispatch_not_run", true, &[b], &[]);
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x400, 11)), first(hole::IMAGE_CONTENTS_UNPROVEN, b), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains(&format!("root q{} #5 program none store_miss (after 1 steps)", crate::gpu::GFX)), "{line}");
        assert!(line.contains("end root_refusal"), "{line}");
    }

    #[test]
    fn live_chain_a_reader_of_a_surface_no_command_is_booked_for_ends_at_the_named_gap() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (b, w) = (BASE + 0x8000, BASE + 0x1000);
        // Nothing booked a writer of B (a later write cleared it, or the book never held it): not a guess, a named end with the base.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x400, 11)), first(hole::READ_BEFORE_WRITE, b), "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains("(after 0 steps) chain ") && line.contains(&format!("end writer_unbooked {b:#x}")), "{line}");
    }

    /// The book of writers keeps the levels and layers a writer was booked for: a reader that names a level is linked to the writer of that
    /// level, not to a later refusal of another level of the same surface; a recorded write that covers a booking ends it.
    #[test]
    fn live_chain_the_book_of_writers_carries_levels_and_layers_and_a_recorded_write_clears_its_link() {
        let rf = |id: u64| Refused { slot: 0, queue: 7, seq: id, packet: id, program: 0, name: name::LIVE_DRAW_NOT_RUN, detail: None, id, addr: 0x1000, flip: 1, writer: None, would: None, ranges: 0, cause: None };
        let mut ring = RefusedRing::default();
        let part = |lo: u32, hi: u32, first: u32, count: u32| Span { base: 0x7000, lo, hi, first, count };
        let lvl = |l: u32| Span { base: 0x7000, lo: l, hi: l, first: 0, count: u32::MAX };
        ring.book(None, rf(0), &[part(0, 0, 0, 1)]); // booking 1: level 0, layer 0
        ring.book(None, rf(0), &[part(2, 2, 0, 1)]); // booking 2: level 2, layer 0
        let link = |l: Option<u32>| ring.image_link(0x7000, 0x7000, l.map(|l| Span { base: 0x7000, lo: l, hi: l, first: 0, count: u32::MAX }));
        assert_eq!(link(Some(0)), Some(Link::Image { base: 0x7000, id: 1 }), "level 0 names the first writer, not the later refusal of level 2");
        assert_eq!(link(Some(2)), Some(Link::Image { base: 0x7000, id: 2 }));
        assert_eq!(link(Some(1)), None, "no booking holds level 1");
        assert_eq!(link(None), Some(Link::Image { base: 0x7000, id: 2 }), "a reader that names no level gets the newest booking");
        // A recorded write over level 0, layer 0 ends booking 1 and nothing else; one over level 2 of layer 1 covers neither.
        ring.clear_written(&part(2, 2, 1, 1));
        assert_eq!(ring.image_link(0x7000, 0x7000, Some(lvl(2))), Some(Link::Image { base: 0x7000, id: 2 }));
        ring.clear_written(&part(0, 1, 0, 2));
        assert_eq!(ring.image_link(0x7000, 0x7000, Some(lvl(0))), None, "booking 1 is cleared");
        assert_eq!(ring.image_link(0x7000, 0x7000, Some(lvl(2))), Some(Link::Image { base: 0x7000, id: 2 }), "booking 2 stays: its level was not written");
        ring.clear_written(&Span::whole(0x7000));
        assert_eq!(ring.image_link(0x7000, 0x7000, None), None);
        assert!(ring.img.is_empty());
    }

    /// A reader names the levels and layers it read: the link goes to the newest booking whose part intersects them (a layer is matched, not
    /// only a level), and a recorded write clears only the part it covers: the rest of the booking still links.
    #[test]
    fn live_chain_a_reader_span_matches_layers_and_a_partial_write_clears_only_its_part() {
        let rf = |id: u64| Refused { slot: 0, queue: 7, seq: id, packet: id, program: 0, name: name::LIVE_DRAW_NOT_RUN, detail: None, id, addr: 0x1000, flip: 1, writer: None, would: None, ranges: 0, cause: None };
        let part = |lo: u32, hi: u32, first: u32, count: u32| Span { base: 0x7000, lo, hi, first, count };
        let mut ring = RefusedRing::default();
        ring.book(None, rf(0), &[part(0, 1, 0, 2)]); // booking 1: levels 0..1, layers 0 and 1
        ring.book(None, rf(0), &[part(0, 1, 2, 1)]); // booking 2: levels 0..1, layer 2
        let read = |lo, hi, first, count| ring.image_link(0x7000, 0x7000, Some(part(lo, hi, first, count)));
        assert_eq!(read(0, 0, 1, 1), Some(Link::Image { base: 0x7000, id: 1 }), "layer 1 is booking 1's, not the newer one's");
        assert_eq!(read(1, 1, 2, 1), Some(Link::Image { base: 0x7000, id: 2 }));
        assert_eq!(read(0, 1, 0, 3), Some(Link::Image { base: 0x7000, id: 2 }), "a read of every layer meets both: the newest");
        assert_eq!(read(2, 3, 0, 3), None, "no booking holds levels 2..3");
        // A recorded write over level 0 of layer 1 only: booking 1 keeps level 1 of layer 1 and every level of layer 0.
        ring.clear_written(&part(0, 0, 1, 1));
        let read = |lo, hi, first, count| ring.image_link(0x7000, 0x7000, Some(part(lo, hi, first, count)));
        assert_eq!(read(0, 0, 1, 1), None, "the written part no longer links");
        assert_eq!(read(1, 1, 1, 1), Some(Link::Image { base: 0x7000, id: 1 }));
        assert_eq!(read(0, 0, 0, 1), Some(Link::Image { base: 0x7000, id: 1 }));
        // A chain still follows the id to the booked command.
        assert!(ring.img.get(&0x7000).is_some_and(|l| l.iter().filter(|(_, e)| e.id == 1).count() >= 2), "booking 1 is in parts");
        // More parts than the cap drop the oldest, counted.
        for i in 0..40u32 {
            ring.book(None, rf(0), &[part(5 + i, 5 + i, 0, 1)]);
        }
        let n = ring.img.get(&0x7000).map_or(0, Vec::len);
        assert!(n <= IMG_SPANS, "{n}");
        assert!(ring.img_dropped > 0);
    }

    #[test]
    fn live_chain_a_memory_reader_follows_the_exact_queue_slot_when_two_queues_share_a_command_number() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (a, c, w) = (BASE + 0x2000, BASE + 0x3000, BASE + 0x1000);
        // Two commands of two queues, both numbered 9, each noted a range; the reader's detail is the number alone.
        call(&r, 0, Some(&at(1000, 0x10, 9)), first(hole::STORE_MISS, 0x10), "dispatch_not_run", true, &[], &[GuestRange { base: a, len: 0x80 }]);
        call(&r, 1, Some(&at(1001, 0x20, 9)), first(name::LIVE_DRAW_NOT_RUN, 0x20), name::LIVE_DRAW_NOT_RUN, true, &[], &[GuestRange { base: c, len: 0x80 }]);
        // The reader (slot 0, number 12) read C: its detail is 9, which the old search by number would give slot 0's command.
        let f = Some(First { name: refusal::UNRUN_WRITER_READ, detail: Some(9), span: None, addr: c, surface: c });
        call(&r, 0, Some(&at(1000, 0x30, 12)), f, "dispatch_not_run", true, &[], &[GuestRange { base: w, len: 0x80 }]);
        let line = stop_of(&r, &hooks, w);
        assert!(line.contains("root q1001 #9 program none live_draw_not_run (after 1 steps)"), "{line}");
    }

    #[test]
    fn live_chain_ends_are_named_for_an_evicted_writer_an_overwritten_one_a_cycle_a_long_chain_and_an_empty_ring() {
        let rf = |n: &'static str, id: u64, writer: Option<Link>| Refused { slot: 0, queue: 7, seq: id, packet: id, program: 0, name: n, detail: None, id, addr: 0x1000, flip: 1, writer, would: None, ranges: 0, cause: None };
        let mut ring = RefusedRing::default();
        // A writer that left the ring.
        assert_eq!(ring.walk(&rf(hole::READ_BEFORE_WRITE, 1, Some(Link::Rseq(999)))).end, End::Evicted);
        // A surface whose booked writer was replaced since: the book holds another booking number.
        ring.book(None, rf(name::LIVE_DRAW_NOT_RUN, 0, None), &[Span::whole(0x5000)]);
        let w = ring.walk(&rf(hole::READ_BEFORE_WRITE, 2, Some(Link::Image { base: 0x5000, id: 1 })));
        assert_eq!((w.end, w.steps.len()), (End::Root, 2), "the booking number matches: the draw is the root");
        assert_eq!(ring.walk(&rf(hole::READ_BEFORE_WRITE, 2, Some(Link::Image { base: 0x5000, id: 77 }))).end, End::Overwritten);
        assert_eq!(ring.walk(&rf(hole::READ_BEFORE_WRITE, 2, Some(Link::Image { base: 0x6000, id: 1 }))).end, End::Overwritten);
        // A reader that names no writer, and one whose writer is itself.
        assert_eq!(ring.walk(&rf(hole::READ_BEFORE_WRITE, 3, None)).end, End::Unlinked);
        ring.put(40, rf(hole::READ_BEFORE_WRITE, 40, Some(Link::Rseq(40))));
        assert_eq!(ring.walk(ring.get(40).unwrap()).end, End::Cycle);
        // A chain of readers longer than the limit is cut, not followed for ever.
        for k in 100..140u64 {
            ring.put(k, rf(hole::READ_BEFORE_WRITE, k, Some(Link::Rseq(k + 1))));
        }
        let w = ring.walk(ring.get(100).unwrap());
        assert_eq!(w.end, End::Limit);
        assert!(w.steps.len() <= MAX_CHAIN + 1, "{}", w.steps.len());
        // An empty ring: the STOP names the missing entry, it does not panic.
        let line = stop_line(0xa1f560, BASE, 0x40, &Wait::UnrunWriter { rseq: 1, slot: 0 }, &RefusedRing::default(), 2);
        assert!(line.contains("refusal unknown (not in the ring)") && line.contains("chain none") && line.ends_with("flip 2"), "{line}");
        // The ring forgets the oldest entry past its cap, with its index entry.
        let mut small = RefusedRing::default();
        for k in 0..(RING_CAP as u64 + 3) {
            small.put(k, rf(name::LIVE_DRAW_NOT_RUN, k + 1, None));
        }
        assert_eq!((small.get(0).is_none(), small.get(RING_CAP as u64 + 2).is_some(), small.sizes().0), (true, true, RING_CAP));
    }

    #[test]
    fn live_chain_totals_lines_appear_only_past_the_line_cap() {
        let totals = HoleTotals(Mutex::new(BTreeMap::new()));
        let lines = AtomicU64::new(0);
        assert!(totals.take_line(1).is_none(), "no hole, no line");
        let wanted: Vec<bool> = ["a", "b", "a", "a", "b", "c"].into_iter().map(|n| hole_line_wanted(&lines, 3, &totals, n)).collect();
        assert_eq!(wanted, [true, true, true, false, false, false], "the first three holes have their own lines");
        assert_eq!(totals.take_line(9).as_deref(), Some("NFRAME LIVE holes flip 9 a=1 b=1 c=1"));
        assert!(totals.take_line(10).is_none(), "taken: the next flip prints nothing until more holes come");
    }

    /// FL6-13: the live hole line of a reader names its root once a key: the refused command's queue, number and rule name, the cause of a
    /// writer of unknown extent, or `never written` where no command is booked as the writer; a chain the ring cannot follow is named by its end.
    #[test]
    fn fixlive6b_the_root_line_names_the_refused_writer_its_rule_and_never_written() {
        let rf = |n: &'static str, id: u64, writer: Option<Link>, cause: Option<&'static str>| Refused { slot: 0, queue: 7, seq: 1300 + id, packet: id, program: 0, name: n, detail: None, id, addr: 0x10f3d00000, flip: 1, writer, would: None, ranges: 0, cause };
        let mut ring = RefusedRing::default();
        // A writer refused for a rule of its own, with the cause that made it a writer of unknown extent; a reader of its surface links to it.
        ring.book(None, rf("buffer_swizzle_unsupported", 0, None, Some("stage_store_pointer")), &[Span::whole(0x10f3d00000)]);
        let mut reader = rf(hole::READ_BEFORE_WRITE, 9, None, None);
        reader.writer = ring.image_link(0x10f3d00000, 0x10f3d00000, None);
        let line = root_line(&reader, &ring.walk(&reader));
        assert_eq!(line, "hole_root read_before_write 0x10f3d00000 q7 #1309 root q7 #1300 buffer_swizzle_unsupported cause stage_store_pointer steps 1");
        // A reader no command is booked as the writer of: the bytes were never written by a command, they are the arena's.
        reader.writer = Some(Link::Unbooked { addr: 0x10f1a00000 });
        let line = root_line(&reader, &ring.walk(&reader));
        assert!(line.contains("root never written (no refused or skipped command is booked as the writer of 0x10f1a00000) steps 0"), "{line}");
        // A chain the ring cannot follow names how it ended, never a guess.
        reader.writer = Some(Link::Rseq(999));
        assert!(root_line(&reader, &ring.walk(&reader)).contains("root unknown (writer_evicted) steps 0"));
        // A CP operation (no game queue) is named by its slot.
        let mut cp = rf(name::LIVE_DRAW_NOT_RUN, 2, None, None);
        cp.queue = CP_QUEUE;
        ring.book(None, cp, &[Span::whole(0x5000)]);
        reader.writer = ring.image_link(0x5000, 0x5000, None);
        assert!(root_line(&reader, &ring.walk(&reader)).contains("root slot0 live_draw_not_run steps 1"));
    }

    /// One line a (name, address) key; a key past a cap is counted by name, not written; a repeat is nothing.
    #[test]
    fn fixlive6b_a_root_line_is_written_once_a_key_and_the_caps_are_named() {
        let mut r = RootLines::default();
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 0x1000), RootWant::Print);
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 0x1000), RootWant::Seen);
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 0x2000), RootWant::Print);
        assert_eq!(r.want(hole::IMAGE_CONTENTS_UNPROVEN, 0x1000), RootWant::Print, "another name over the same address is another key");
        let mut r = RootLines::default();
        for k in 0..ROOT_LINES_MAX {
            assert_eq!(r.want(hole::READ_BEFORE_WRITE, k), RootWant::Print);
        }
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 1 << 40), RootWant::Capped("hole_root_line_capped"));
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 1 << 40), RootWant::Seen, "a capped key is counted once, not at every frame");
        let mut r = RootLines::default();
        for k in 0..ROOT_KEYS_MAX as u64 {
            r.seen.insert((hole::READ_BEFORE_WRITE, k));
        }
        assert_eq!(r.want(hole::READ_BEFORE_WRITE, 1 << 40), RootWant::Capped("hole_root_key_capped"));
    }

    #[test]
    fn live_chain_a_call_that_refused_nothing_books_nothing() {
        let r = Rig::new(true);
        // A dispatch that ran and fetched a surface for writing, noting nothing: no ring entry, no book entry.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x100, 4)), None, "dispatch_not_run", false, &[BASE + 0x8000], &[]);
        // A call that did nothing at all.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x101, 5)), None, "dispatch_not_run", false, &[], &[]);
        assert_eq!(r.queue.shared.ring.lock().sizes(), (0, 0, 0));
        // A skipped one books its surface, and only that.
        call(&r, r.slot, Some(&at(crate::gpu::GFX, 0x102, 6)), first(name::LIVE_DRAW_NOT_RUN, 0x102), name::LIVE_DRAW_NOT_RUN, true, &[BASE + 0x8000], &[]);
        assert_eq!(r.queue.shared.ring.lock().sizes(), (0, 1, 0));
    }

    #[test]
    fn live_hook_a_refused_dispatch_with_no_program_in_the_store_stops_the_read_and_names_it() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let at = At { queue: crate::gpu::GFX, submit: 3, packet: 0x500, seq: 7 };
        let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        // The store has no such program (NoSlots, NoShaders): the dispatch is refused by name and may have written anywhere.
        let v = r.dispatch.lock().dispatch(&at, &d, 0xd07cc984c3426d63, &Regs::new());
        assert!(matches!(v, Verdict::Skip(_)), "{v:?}");
        let w = hooks.wait_for_writers(a, 0x40);
        let Wait::UnknownWriter { rseq, slot } = w else { panic!("{w:?}") };
        assert_eq!(slot, r.slot);
        assert_eq!(w.stop_name(), Some("cpu_read_of_unrun_output"));
        let line = stop_line(0xad91de, a, 0x40, &w, &r.queue.shared.ring.lock(), 3);
        assert!(line.contains(&format!("detail unknown_writer writer q{} #7 program d07cc984c3426d63 refusal ", crate::gpu::GFX)), "{line}");
        let refusal = r.queue.shared.ring.lock().get(rseq).map(|x| x.name).unwrap();
        assert!(!refusal.is_empty() && !line.contains("refusal none"), "{line}");
        // A flip forgets the unknown writer (the book's own horizon): the same read is then clean again.
        r.arena.words.flip();
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::NoWriter);
    }

    #[test]
    fn live_hook_catch_up_waits_for_an_undecoded_submission_and_a_stuck_reader_is_reader_behind() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        // The game submitted work the reader has not taken: the first (no-wait) look says so, the waiting one ends when it is taken.
        let taken = Arc::new(AtomicBool::new(false));
        let t = taken.clone();
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone()).with_queues(
            Box::new(move |max| {
                if max.is_zero() {
                    return t.load(Ordering::SeqCst);
                }
                t.store(true, Ordering::SeqCst);
                true
            }),
            Box::new(|| 0),
        );
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::NoWriter);
        assert_eq!(hooks.caught_waits.load(Ordering::Relaxed), 1, "it waited for the reader once");
        assert_eq!(hooks.wait_for_writers(a, 0x40), Wait::NoWriter);
        assert_eq!(hooks.caught_waits.load(Ordering::Relaxed), 1, "caught up: no second wait");
        // A reader that never takes it: named, and a STOP.
        let stuck = Hooks::new(r.spine.clone(), r.arena.clone()).with_queues(Box::new(|_| false), Box::new(|| 0));
        let w = stuck.wait_for_writers(a, 0x40);
        assert_eq!(w, Wait::ReaderBehind);
        assert_eq!(w.stop_name(), Some("readback_reader_behind"));
        assert!(stuck.row().contains("readback_reader_behind=1"));
    }

    #[test]
    fn live_hook_an_unknown_writer_raised_since_the_flip_is_a_stop_with_that_detail() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let stamp = r.spine.next_rseq();
        r.arena.words.raise(r.slot, stamp);
        let w = hooks.wait_for_writers(a + 0x9000, 0x40);
        assert_eq!(w, Wait::UnknownWriter { rseq: stamp, slot: r.slot });
        let line = stop_line(0xa20cae, a, 0x40, &w, &r.queue.shared.ring.lock(), 1);
        assert!(line.contains("detail unknown_writer"), "{line}");
        r.arena.words.flip();
        assert_eq!(hooks.wait_for_writers(a + 0x9000, 0x40), Wait::NoWriter);
    }

    #[test]
    fn live_hook_a_timeout_is_a_stop_and_the_session_ends_with_no_value_for_the_game() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        let w = hooks.wait_for_writers(a, 0x40);
        assert_eq!(w, Wait::TimedOut);
        assert_eq!(w.stop_name(), Some("readback_wait_timeout"));
        // The refusal ends the session: in a test build the end is a panic that carries the report; the call never returns.
        let caught = std::panic::catch_unwind(|| refuse_cpu_read(0xa1f020, 0x4_0000_1000, 0x40, Wait::TimedOut));
        let msg = *caught.expect_err("refuse_cpu_read returned").downcast::<String>().unwrap();
        assert!(msg.starts_with("NFRAME LIVE STOP readback_wait_timeout site eboot+0xa1f020 range 0x400001000+0x40"), "{msg}");
    }

    #[test]
    fn live_hook_the_cached_verdict_answers_while_nothing_changed_and_not_after() {
        let r = Rig::new(true);
        let subs = Arc::new(AtomicU64::new(5));
        let s = subs.clone();
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone()).with_queues(Box::new(|_| true), Box::new(move || s.load(Ordering::SeqCst)));
        let a = BASE + 0x1000;
        assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        assert_eq!(hooks.cached.load(Ordering::Relaxed), 0);
        for _ in 0..10 {
            assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        }
        assert_eq!(hooks.cached.load(Ordering::Relaxed), 10);
        assert_eq!(hooks.calls.load(Ordering::Relaxed), 1, "ten reads answered from the slot, one check made");
        // A submission the game made since: checked again (the readers may not have taken it).
        subs.store(6, Ordering::SeqCst);
        assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        assert_eq!(hooks.calls.load(Ordering::Relaxed), 2);
        // A native write the arena was told of: checked again, and it is a writer now.
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::TimedOut);
        // A note: checked again, and it is a STOP.
        let r2 = Rig::new(true);
        let h2 = Hooks::new(r2.spine.clone(), r2.arena.clone());
        assert_eq!(h2.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        let rseq = note_over(&r2, a, "live_cp_not_recorded");
        assert_eq!(h2.wait_for_writers_cached(a, 0x100), Wait::UnrunWriter { rseq, slot: r2.slot });
        // (Only a clean verdict is kept.)
        assert_eq!(h2.wait_for_writers_cached(a, 0x100), Wait::UnrunWriter { rseq, slot: r2.slot });
        assert_eq!(h2.cached.load(Ordering::Relaxed), 0);
    }

    /// The cost of the rule when it has nothing to do, measured here (debug build: an upper bound; the lead's boot row reports the real
    /// numbers `hook_calls`, `hook_slow`, `hook_slow_us`): `cargo test live_hook_cost -- --nocapture --ignored`.
    #[test]
    #[ignore]
    fn live_hook_cost_when_nothing_is_pending() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let a = BASE + 0x1000;
        let n = 1_000_000u64;
        let t = std::time::Instant::now();
        for k in 0..n {
            assert_eq!(hooks.wait_for_writers(a + (k & 0xff) * 0x100, 0x100), Wait::NoWriter);
        }
        let plain = t.elapsed();
        let t = std::time::Instant::now();
        for _ in 0..n {
            assert_eq!(hooks.wait_for_writers_cached(a, 0x100), Wait::NoWriter);
        }
        let cached = t.elapsed();
        note_over(&r, a + 0x10_0000, "live_cp_not_recorded");
        let t = std::time::Instant::now();
        for k in 0..n {
            assert_eq!(hooks.wait_for_writers(a + (k & 0xff) * 0x100, 0x100), Wait::NoWriter);
        }
        let with_notes = t.elapsed();
        eprintln!(
            "LIVE HOOK COST ns per call: empty book {:.1}, cached verdict {:.1}, one note elsewhere in the book {:.1} ({n} calls each)",
            plain.as_nanos() as f64 / n as f64,
            cached.as_nanos() as f64 / n as f64,
            with_notes.as_nanos() as f64 / n as f64
        );
    }

    // ---- L2: a write through an address no range names books the whole arena (`Recorder::write_unbounded`'s `follow`) ----

    /// Vulkan, "Host Access": the host sees a device write only once the work has completed. Every word of the arena is pending after a
    /// write that names no range, and only until the batch's value passes. Covers the table itself (the arena-wide entry's every query).
    #[test]
    fn live_unbounded_arena_mem_entry_covers_every_word_until_its_batch_is_done() {
        let mut m = Mem::default();
        m.note_gpu_arena(0, 4);
        for r in [GuestRange { base: 0, len: 4 }, GuestRange { base: 0x1000, len: 16 }, GuestRange { base: 0x7fff_ffff_f000, len: 8 }] {
            assert!(m.gpu_overlaps(r.base, r.base + r.len), "{r:?}");
            assert_eq!(m.writers(r.base, r.base + r.len), vec![(0, 4)]);
            assert_eq!(m.apply(r, &mut [0u8; 16][..r.len as usize]), Err(name::DESC_BLOCK_GPU_WRITTEN), "{r:?}");
        }
        // One entry for each (queue, batch): a repeat moves the stamp only; another batch or queue is another entry.
        m.note_gpu_arena(0, 4);
        assert_eq!(m.pending(), (1, 0));
        m.note_gpu_arena(0, 5);
        m.note_gpu_arena(1, 4);
        assert_eq!(m.pending(), (3, 0));
        let mut w = m.writers(0x5000, 0x5004);
        w.sort();
        assert_eq!(w, vec![(0, 5), (1, 4)], "the newest batch of each queue");
        // A CP word noted after the write answers its own word; the rest of the arena stays refused. One noted before does not.
        let mut m = Mem::default();
        m.note_cp(&[(0x1000, 9)], 0, 4);
        m.note_gpu_arena(0, 4);
        m.note_cp(&[(0x1004, 7)], 0, 4);
        let r = GuestRange { base: 0x1000, len: 8 };
        assert_eq!(m.apply(r, &mut [0u8; 8]), Err(name::DESC_BLOCK_GPU_WRITTEN), "the older word does not answer");
        assert_eq!(m.apply(GuestRange { base: 0x1004, len: 4 }, &mut [0u8; 4]), Ok(()), "the newer word does");
        // Finished batches are dropped, each queue by its own count.
        let mut m = Mem::default();
        m.note_gpu_arena(0, 4);
        m.note_gpu_arena(1, 9);
        m.prune(&|s| if s == 0 { 4 } else { 8 });
        assert_eq!(m.writers(0x10, 0x20), vec![(1, 9)]);
        m.prune(&|_| 9);
        assert_eq!(m.pending(), (0, 0));
        assert_eq!(m.apply(GuestRange { base: 0x10, len: 4 }, &mut [0u8; 4]), Ok(()));
    }

    /// ALIAS-07c: a range device work wrote stays in the device-written record after its batch is done (the pending table drops it, and the CPU then
    /// sees the device's bytes: Vulkan "Host Access"); a range it never wrote stays clear; a write that names no range makes every range count; the
    /// record is bounded (past `DEVICE_WROTE_CAP` ranges it becomes "any word", counted).
    #[test]
    fn live_arena_device_wrote_outlives_the_publish_and_refuses_the_cover_fetch() {
        let mut m = Mem::default();
        m.note_gpu(GuestRange { base: 0x1000, len: 0x100 }, 0, 4);
        m.note_gpu(GuestRange { base: 0x1100, len: 0x100 }, 1, 9);
        m.note_gpu(GuestRange { base: 0x4000, len: 4 }, 0, 4);
        assert!(m.gpu_overlaps(0x1000, 0x1004) && m.device_wrote(0x1000, 0x1004));
        // The batches are done: nothing is pending, the record stays.
        m.prune(&|_| 100);
        assert!(!m.gpu_overlaps(0x1000, 0x1004), "no pending write");
        assert!(m.device_wrote(0x1000, 0x1004) && m.device_wrote(0x11ff, 0x1200) && m.device_wrote(0x4000, 0x4004));
        assert!(m.device_wrote(0x0ff0, 0x1001), "a range that meets the first byte");
        assert!(!m.device_wrote(0x0ff0, 0x1000) && !m.device_wrote(0x1200, 0x4000) && !m.device_wrote(0x4004, 0x5000), "the bytes the device never wrote");
        // Adjacent and overlapping writes are one range (the record stays small).
        assert_eq!(m.device.len(), 2);
        // A write that names no range: every range counts, from then on.
        let mut w = Mem::default();
        assert!(!w.device_wrote(0, u64::MAX));
        w.note_gpu_arena(0, 4);
        w.prune(&|_| 100);
        assert!(w.device_wrote(0x5000, 0x5004) && w.device_wrote(0, 4));
        // The cap: one more range than the table holds makes the record "any word", counted, never a silent drop.
        let mut c = Mem::default();
        for i in 0..=DEVICE_WROTE_CAP as u64 {
            c.note_gpu(GuestRange { base: 0x10_0000 + i * 0x100, len: 4 }, 0, 4);
        }
        assert_eq!(c.device_overflow, 1);
        assert!(c.device_wrote(0x9000_0000, 0x9000_0004), "past the cap every range counts");
    }

    /// The live arena answers `Arena::device_wrote` from the record, and the strict arena's default is `gpu_written` (a replay's arena scopes
    /// its writes to the frame): a range the arena wrote and published is `device_wrote` but not `gpu_written`.
    #[test]
    fn live_arena_device_wrote_answers_after_the_batch_is_done_and_the_default_is_gpu_written() {
        let r = Rig::new(true);
        let range = GuestRange { base: BASE + 0x2000, len: 0x40 };
        let other = GuestRange { base: BASE + 0x6000, len: 0x40 };
        assert!(!Arena::device_wrote(&*r.arena, range));
        // A recorded write (the same path as `live_label_is_not_written_while_the_batch_is_not_done`), its batch closed and submitted.
        r.queue.rec.lock().buffer_use(r.buf(BASE + 0x2000, 0x40), Use::Write);
        assert!(Arena::device_wrote(&*r.arena, range) && Arena::gpu_written(&*r.arena, range));
        r.spine.release(r.slot, vec![Effect::Label { addr: LABEL, value: 9, wide: false }]).unwrap();
        r.spine.end_submission(r.slot, 1, true).unwrap();
        r.spine.step(std::time::Instant::now());
        assert!(Arena::gpu_written(&*r.arena, range), "the batch is not done yet");
        // The batch completes: the pending write is dropped; the record is not.
        r.fake.complete_all();
        r.spine.step(std::time::Instant::now());
        assert!(!Arena::gpu_written(&*r.arena, range), "published: nothing pending");
        assert!(Arena::device_wrote(&*r.arena, range), "but the CPU view of it is the device's");
        assert!(!Arena::device_wrote(&*r.arena, other));
    }

    /// With `follow`: after the recorder's write_unbounded a CPU read of any arena word waits for the batch (the arena refuses it, a hook
    /// waits, `gpu_written` says the word is the device's) and not after it.
    #[test]
    fn live_unbounded_arena_follow_makes_every_cpu_read_wait_for_the_batch() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let (near, far) = (BASE + 0x1000, BASE + 0x40_0000);
        let mut out = [0u8; 4];
        assert_eq!(r.arena.read(GuestRange { base: far, len: 4 }, &mut out), Ok(()));
        assert_eq!(hooks.wait_for_writers(far, 4), Wait::NoWriter);
        let value = r.spine.open_value(r.slot);
        r.queue.rec.lock().write_unbounded(true);
        assert_eq!(r.arena.pending().0, 1);
        for a in [near, far, BASE] {
            assert_eq!(r.arena.read(GuestRange { base: a, len: 4 }, &mut out), Err(name::DESC_BLOCK_GPU_WRITTEN), "{a:#x}");
            assert!(r.arena.gpu_written(GuestRange { base: a, len: 4 }));
            assert_eq!(r.arena.writers(GuestRange { base: a, len: 4 }), vec![(r.slot, value)]);
        }
        // The hook waits for the batch: nobody completes it here, so it gives up by name; a cached verdict made before does not answer.
        assert_eq!(hooks.wait_for_writers_cached(far, 4), Wait::TimedOut);
        // A second write in the batch is the same entry.
        r.queue.rec.lock().write_unbounded(true);
        assert_eq!(r.arena.pending().0, 1);
        // The device completes the batch: every word reads again.
        let _pump = Pump::start(&r.fake, &r.spine);
        r.spine.end_submission(r.slot, 1, true).unwrap();
        assert_eq!(hooks.wait_for_writers(far, 4), Wait::Done);
        assert_eq!(r.arena.read(GuestRange { base: near, len: 4 }, &mut out), Ok(()));
        assert!(!r.arena.gpu_written(GuestRange { base: far, len: 4 }));
        assert_eq!(r.arena.pending(), (0, 0));
    }

    /// Without `follow` (`--run-all`: the unrun book's unknown writer taints the later reads): the arena is not CPU-stale, as before; the
    /// epoch and the global barrier of the write are still owed.
    #[test]
    fn live_unbounded_arena_without_follow_books_nothing_and_still_owes_the_barrier() {
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        let e = rec.write_epoch();
        rec.write_unbounded(false);
        assert_eq!(r.arena.pending(), (0, 0));
        let mut out = [0u8; 4];
        assert_eq!(r.arena.read(GuestRange { base: BASE + 0x1000, len: 4 }, &mut out), Ok(()));
        assert!(r.arena.writers(GuestRange { base: BASE + 0x1000, len: 4 }).is_empty());
        assert!(!r.arena.gpu_written(GuestRange { base: BASE + 0x1000, len: 4 }));
        assert_eq!(rec.write_epoch(), e + 1, "the epoch moved, as lrlvrec made it");
        assert!(rec.would_barrier(r.buf(BASE + 0x1000, 0x40), Use::Read), "the global barrier is still owed");
    }

    /// Must change nothing: a write that names its range books only that range, as before; and a recorder with nothing written
    /// leaves the table empty.
    #[test]
    fn live_unbounded_arena_a_bounded_write_books_only_its_range() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        assert_eq!(r.arena.pending(), (0, 0));
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        assert_eq!(r.arena.pending(), (1, 0));
        let mut out = [0u8; 4];
        assert_eq!(r.arena.read(GuestRange { base: a + 0x40, len: 4 }, &mut out), Err(name::DESC_BLOCK_GPU_WRITTEN));
        assert_eq!(r.arena.read(GuestRange { base: a + 0x1000, len: 4 }, &mut out), Ok(()));
        assert!(r.arena.writers(GuestRange { base: a + 0x1000, len: 4 }).is_empty());
        assert!(!r.arena.gpu_written(GuestRange { base: a + 0x80, len: 4 }));
        // A read, which writes nothing, books nothing.
        r.queue.rec.lock().buffer_use(r.buf(a + 0x2000, 0x80), Use::Read);
        assert_eq!(r.arena.pending(), (1, 0));
    }

    // ---- the begin steps of every batch (`begin_steps`), whoever opens the batch's command buffer ----

    /// A [`LogOps`] that also logs the begin steps the engine's device does not log by default: the game's stamp block start and the GPU timer's stamps.
    struct BeginOps(LogOps);

    impl CmdOps for BeginOps {
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.barrier_all(cb)
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.barrier_cp(cb)
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, i: vk::Image, a: vk::ImageAspectFlags, s: ImgStep) {
            self.0.image_barrier(cb, i, a, s)
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, data: &[u8]) {
            self.0.update_buffer(cb, b, offset, data)
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, d: vk::Buffer, so: u64, d_off: u64, n: u64) {
            self.0.copy_buffer(cb, s, d, so, d_off, n)
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.fill_buffer(cb, b, offset, size, v)
        }
        fn gpu_stamp(&self, slot: usize, cb: vk::CommandBuffer, end: bool, value: u64) {
            if !end {
                (self.0).0.lock().push((cb.as_raw(), format!("gpu_stamp slot={slot} value={value}")));
            }
        }
        fn batch_begin(&self, slot: usize, cb: vk::CommandBuffer) {
            (self.0).0.lock().push((cb.as_raw(), format!("batch_begin slot={slot}")));
        }
    }

    /// A spine with one game queue whose recorder's ops log the begin steps; the log, the queue's slot and the recorder.
    fn begin_rig() -> (Arc<Spine>, usize, Log, SpineRecorder) {
        let fake = Arc::new(Fake::default());
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(fake.clone(), host.clone(), quick());
        spine.set_live();
        let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let arena = Arc::new(LiveArena::new(host, Arc::new(OneWindow), spine.clone()));
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let leaf = Arc::new(RenderLeaf::new(Box::new(|_| {})));
        let rec = SpineRecorder::new(spine.clone(), slot, arena, Box::new(BeginOps(LogOps(log.clone(), fake))), leaf);
        (spine, slot, log, rec)
    }

    /// The lines logged on `cb`.
    fn lines_on(log: &Log, cb: u64) -> Vec<String> {
        log.lock().iter().filter(|(c, _)| *c == cb).map(|(_, w)| w.clone()).collect()
    }

    /// Must change nothing: the recorder's own open of a batch runs the same steps in the same order as before (the game's stamp block, the begin
    /// barrier, the GPU timer's begin stamp with the batch's timeline value), once per batch, and a second command of the batch adds none.
    #[test]
    fn live_begin_steps_the_recorders_own_open_runs_them_once_in_order() {
        let (spine, slot, log, mut rec) = begin_rig();
        let before = rec.recording();
        let value = spine.open_value(slot);
        let cb = rec.cmd();
        assert_ne!(cb, vk::CommandBuffer::null());
        let want = vec![format!("batch_begin slot={slot}"), "barrier_all".to_string(), format!("gpu_stamp slot={slot} value={value}")];
        assert_eq!(lines_on(&log, cb.as_raw()), want);
        assert_eq!(rec.recording(), before + 1, "a batch's first command is another recording");
        assert_eq!(rec.cmd(), cb);
        assert_eq!(lines_on(&log, cb.as_raw()), want, "the open batch's second command begins nothing");
        assert_eq!(rec.recording(), before + 1);
    }

    /// A same-queue wait opens the batch's command buffer before any recorder command (`Spine::order_wait` calls `open_cmd_batch`): the batch has
    /// the game's stamp block start, the begin barrier and the GPU timer's begin stamp already, and the recorder's first command adds none of them
    /// but is a new recording (a bound table is bound again in the new command buffer).
    #[test]
    fn live_begin_steps_a_batch_a_wait_opened_has_them_and_the_recorder_starts_over() {
        let (spine, slot, log, mut rec) = begin_rig();
        rec.cmd();
        spine.flush(slot).unwrap();
        let recording = rec.recording();
        let value = spine.open_value(slot);
        let (raw, v, fresh) = spine.open_cmd_batch(slot).unwrap();
        assert!(fresh);
        assert_eq!(v, value);
        assert_eq!(
            lines_on(&log, raw),
            vec![format!("batch_begin slot={slot}"), "barrier_all".to_string(), format!("gpu_stamp slot={slot} value={value}")],
            "the wait's batch carries the begin barrier and both stamps before the recorder records anything"
        );
        let cb = rec.cmd();
        assert_eq!(cb.as_raw(), raw, "the recorder joins the batch the wait opened");
        assert_eq!(lines_on(&log, raw).len(), 3, "and begins nothing again");
        assert_eq!(rec.recording(), recording + 1, "it is another batch: bound tables are bound again");
    }

    // ---- L3: images across two queues ----

    /// A recorder for a second game queue on the rig's spine and arena (its own command buffers, the same fake device).
    fn second_queue(r: &Rig) -> (usize, SpineRecorder) {
        let slot = r.spine.attach(7, "acb").unwrap();
        assert_ne!(slot, r.slot);
        (slot, SpineRecorder::new(r.spine.clone(), slot, r.arena.clone(), Box::new(LogOps(r.log.clone(), r.fake.clone())), r.leaf.clone()))
    }

    /// The commands of the batch queue `slot` submitted with `value`.
    fn ops_on(r: &Rig, slot: usize, value: u64) -> Vec<String> {
        let cmd = r.fake.submits.lock().iter().find(|s| s.0 == slot && s.1 == value).and_then(|s| s.2).expect("batch submitted with a command buffer");
        r.log.lock().iter().filter(|(cb, _)| *cb == cmd).map(|(_, w)| w.clone()).collect()
    }

    #[test]
    fn live_a_second_queue_waits_for_the_first_queues_batch_and_the_batches_return_the_image_home() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let img = vk::Image::from_raw(0x1234);
        let color = vk::ImageAspectFlags::COLOR;
        // The gfx queue writes the image in its open batch (value 1): from UNDEFINED into its use layout.
        let v1 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Write);
        // The second queue's first use: it waits on the device for the gfx batch, then reads (home layout to read-only, not UNDEFINED).
        let v2 = r.spine.open_value(slot2);
        rec2.image_use(img, color, Use::Read);
        r.spine.flush(slot2).unwrap();
        assert!(r.fake.submits.lock().iter().all(|s| s.0 != slot2), "the second queue's batch is held until the gfx batch is submitted");
        r.spine.flush(r.slot).unwrap();
        r.spine.flush(slot2).unwrap();
        let order: Vec<(usize, u64)> = r.fake.submits.lock().iter().map(|s| (s.0, s.1)).collect();
        let at = |q: usize, v: u64| order.iter().position(|&o| o == (q, v)).unwrap_or_else(|| panic!("{q}/{v} missing from {order:?}"));
        assert!(at(r.slot, v1) < at(slot2, v2), "the waiting batch is submitted after the batch it waits for: {order:?}");
        // Gfx: the use barrier only (GENERAL is home). Second queue: the use barrier, then the return home at the batch's end.
        let n = |ops: &[String]| ops.iter().filter(|o| *o == "image_barrier").count();
        assert_eq!(n(&ops_on(&r, r.slot, v1)), 1);
        let ops2 = ops_on(&r, slot2, v2);
        assert_eq!(n(&ops2), 2, "{ops2:?}");
        assert_eq!(ops2.last().map(String::as_str), Some("image_barrier"), "the home return is the batch's last command: {ops2:?}");
    }

    #[test]
    fn live_one_queue_returns_its_images_home_at_each_batch_end_and_starts_each_batch_from_home() {
        let r = Rig::new(true);
        let img = vk::Image::from_raw(0x2222);
        let color = vk::ImageAspectFlags::COLOR;
        let v1 = r.spine.open_value(r.slot);
        {
            let mut rec = r.queue.rec.lock();
            rec.image_use(img, color, Use::Color);
            rec.image_use(img, color, Use::Color); // a separate pass on the same target
        }
        r.spine.flush(r.slot).unwrap();
        let v2 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Read);
        r.spine.flush(r.slot).unwrap();
        let n = |ops: &[String]| ops.iter().filter(|o| *o == "image_barrier").count();
        assert_eq!(n(&r.ops_of(v1)), 3, "initial transition, same-layout memory dependency, then home: {:?}", r.ops_of(v1));
        assert_eq!(n(&r.ops_of(v2)), 2, "home to read-only, then home: {:?}", r.ops_of(v2));
        // Nothing waited: one queue.
        assert!(r.spine.done_value(r.slot) <= v2);
    }

    #[test]
    fn live_a_queue_never_waits_for_itself_for_an_image() {
        let r = Rig::new(true);
        let img = vk::Image::from_raw(0x3333);
        let color = vk::ImageAspectFlags::COLOR;
        r.queue.rec.lock().image_use(img, color, Use::Write);
        r.spine.flush(r.slot).unwrap();
        r.queue.rec.lock().image_use(img, color, Use::Read);
        r.spine.flush(r.slot).unwrap();
        assert!(r.fake.submits.lock().iter().all(|s| s.0 == r.slot), "only the gfx queue submitted");
    }

    /// (a) A command declares two images; the second one's wait for another queue closes the batch the first was declared in. The first
    /// goes home with the closed batch, so it is declared again in the new batch, in the layout the command needs, before the second.
    #[test]
    fn live_a_wait_that_closes_the_batch_carries_the_images_the_command_declared_before_it() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let (a, b) = (vk::Image::from_raw(0x4001), vk::Image::from_raw(0x4002));
        let color = vk::ImageAspectFlags::COLOR;
        let vg = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(b, color, Use::Write);
        let v1 = r.spine.open_value(slot2);
        rec2.image_use(a, color, Use::Color);
        rec2.image_use(b, color, Use::Read); // waits for the gfx batch: closes the batch that holds a
        assert_eq!(r.spine.open_value(slot2), v1 + 1, "the wait closed the batch");
        let cb = rec2.cmd();
        assert_ne!(cb, vk::CommandBuffer::null());
        assert!(rec2.failed().is_none());
        r.spine.flush(slot2).unwrap();
        r.spine.flush(r.slot).unwrap();
        r.spine.flush(slot2).unwrap();
        let first = ops_on(&r, slot2, v1);
        assert_eq!(first, vec!["barrier_all", "image_barrier", "image_barrier"], "a's use, then a home: {first:?}");
        let second = ops_on(&r, slot2, v1 + 1);
        assert_eq!(second[..2], ["barrier_all".to_string(), "images_move 1".to_string()], "a is declared again first, in one call: {second:?}");
        assert_eq!(second[2..].iter().filter(|o| *o == "image_barrier").count(), 3, "b's use, then a and b home: {second:?}");
        let order: Vec<(usize, u64)> = r.fake.submits.lock().iter().map(|s| (s.0, s.1)).collect();
        let at = |q: usize, v: u64| order.iter().position(|&o| o == (q, v)).unwrap_or_else(|| panic!("{q}/{v} missing from {order:?}"));
        assert!(at(r.slot, vg) < at(slot2, v1 + 1));
        let st = r.arena.life().stats();
        assert_eq!((st.cross_waits.load(Ordering::Relaxed), st.batch_splits.load(Ordering::Relaxed), st.carried.load(Ordering::Relaxed)), (1, 1, 1));
        assert_eq!(st.cross_waits_read_after_read.load(Ordering::Relaxed), 0, "the gfx batch wrote b");
    }

    /// A command that declares many uses carries all of them across a split (the lists have no cap), and the uses of a command that never took
    /// its command buffer are not carried by the next one (`begin_call`).
    #[test]
    fn live_a_split_after_many_uses_carries_exactly_and_a_new_call_drops_the_old_commands_uses() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let b = vk::Image::from_raw(0x4f00);
        let color = vk::ImageAspectFlags::COLOR;
        r.queue.rec.lock().image_use(b, color, Use::Write);
        let many = 4097u64;
        // A command that was skipped after declaring uses, then a new call.
        for i in 0..many {
            rec2.image_use(vk::Image::from_raw(0x9000 + i), color, Use::Color);
        }
        rec2.begin_call();
        for i in 0..many {
            rec2.image_use(vk::Image::from_raw(0x5000 + i), color, Use::Color);
        }
        let v1 = r.spine.open_value(slot2);
        rec2.image_use(b, color, Use::Read); // waits for the gfx batch: closes the batch
        assert_eq!(r.spine.open_value(slot2), v1 + 1, "the wait closed the batch");
        assert_eq!(rec2.failed(), None);
        let st = r.arena.life().stats();
        assert_eq!(st.carried.load(Ordering::Relaxed), many, "exactly this command's uses are declared again, none of the skipped one's");
    }

    /// The buffers a command declared before the wait that split its batch are declared again too: the next command's read of one still
    /// sees the hazard.
    #[test]
    fn live_a_split_batch_keeps_the_hazards_of_the_buffers_the_command_declared_before_the_wait() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let b = vk::Image::from_raw(0x4003);
        let color = vk::ImageAspectFlags::COLOR;
        r.queue.rec.lock().image_use(b, color, Use::Write);
        let buf = r.buf(BASE + 0x1000, 0x40);
        rec2.buffer_use(buf, Use::Write);
        rec2.image_use(b, color, Use::Read); // closes the batch that holds the buffer's write
        rec2.cmd();
        assert!(rec2.would_barrier(buf, Use::Read), "the write is noted in the new batch: a read of it needs a barrier");
        // A command that has fetched its command buffer is not carried: the next one's uses are its own.
        let other = r.buf(BASE + 0x2000, 0x40);
        assert!(!rec2.would_barrier(other, Use::Read));
    }

    /// (f) Waits in both directions across two queues: every batch is submitted, each after the batch it waits for (no cycle).
    #[test]
    fn live_waits_in_both_directions_across_two_queues_submit_every_batch() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let (a, b) = (vk::Image::from_raw(0x5001), vk::Image::from_raw(0x5002));
        let color = vk::ImageAspectFlags::COLOR;
        let g1 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(a, color, Use::Write);
        let c1 = r.spine.open_value(slot2);
        rec2.image_use(b, color, Use::Write);
        rec2.image_use(a, color, Use::Read); // queue 2 waits for gfx g1: its batch c1 closes, c2 waits
        r.queue.rec.lock().image_use(b, color, Use::Read); // gfx waits for queue 2's c1: g1 closes, g2 waits
        let (c2, g2) = (c1 + 1, g1 + 1);
        for _ in 0..2 {
            r.spine.flush(slot2).unwrap();
            r.spine.flush(r.slot).unwrap();
        }
        let order: Vec<(usize, u64)> = r.fake.submits.lock().iter().map(|s| (s.0, s.1)).collect();
        let at = |q: usize, v: u64| order.iter().position(|&o| o == (q, v)).unwrap_or_else(|| panic!("{q}/{v} missing from {order:?}"));
        assert_eq!(order.len(), 4, "{order:?}");
        assert!(at(r.slot, g1) < at(slot2, c2), "c2 waits for g1: {order:?}");
        assert!(at(slot2, c1) < at(r.slot, g2), "g2 waits for c1: {order:?}");
    }

    /// (d) A command through a descriptor a shader wrote waits for the other queue's newest batch that wrote an image, and records one
    /// global barrier only when an image of this queue was written since the last one.
    #[test]
    fn live_a_command_through_a_descriptor_a_shader_wrote_waits_for_the_other_queues_image_writer_and_barriers_once() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let img = vk::Image::from_raw(0x6001);
        let other = vk::Image::from_raw(0x6002);
        let color = vk::ImageAspectFlags::COLOR;
        let g1 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Write);
        let c1 = r.spine.open_value(slot2);
        assert!(rec2.would_sync_unbounded_images(false), "gfx wrote an image in a batch this queue is not ordered after");
        rec2.sync_unbounded_images(false);
        assert!(!rec2.would_sync_unbounded_images(false), "now it waits for it");
        let barriers = |ops: &[String]| ops.iter().filter(|o| *o == "barrier_all").count();
        // This queue wrote nothing: the batch's own opening barrier is the only one.
        rec2.cmd();
        r.spine.flush(slot2).unwrap();
        assert!(r.fake.submits.lock().iter().all(|s| s.0 != slot2), "held until the gfx batch is submitted");
        r.spine.flush(r.slot).unwrap();
        r.spine.flush(slot2).unwrap();
        assert_eq!(barriers(&ops_on(&r, slot2, c1)), 1, "{:?}", ops_on(&r, slot2, c1));
        let st = r.arena.life().stats();
        assert_eq!((st.unbounded_syncs.load(Ordering::Relaxed), st.unbounded_waits.load(Ordering::Relaxed)), (1, 1));
        // A declared image write on this queue is owed one barrier before a later command through such a descriptor, and once.
        let c2 = r.spine.open_value(slot2);
        rec2.image_use(other, color, Use::Write);
        assert!(rec2.would_sync_unbounded_images(false));
        rec2.sync_unbounded_images(false);
        assert!(!rec2.would_sync_unbounded_images(false));
        rec2.sync_unbounded_images(false);
        rec2.cmd();
        r.spine.flush(slot2).unwrap();
        assert_eq!(barriers(&ops_on(&r, slot2, c2)), 2, "the opening barrier and one for the write: {:?}", ops_on(&r, slot2, c2));
        let _ = g1;
    }

    /// A write through a descriptor no command named may have written any image: another queue's later command through such a
    /// descriptor waits for the batch, and the next image use of the same queue starts with a global barrier.
    #[test]
    fn live_a_write_through_a_descriptor_no_command_named_is_waited_for_by_the_other_queue() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let color = vk::ImageAspectFlags::COLOR;
        let v2 = r.spine.open_value(slot2);
        rec2.write_unbounded(true);
        assert!(r.queue.rec.lock().would_sync_unbounded_images(false));
        let gv = r.spine.open_value(r.slot);
        r.queue.rec.lock().sync_unbounded_images(false);
        r.queue.rec.lock().cmd();
        r.spine.flush(r.slot).unwrap();
        assert!(r.fake.submits.lock().iter().all(|s| s.0 != r.slot), "gfx waits for queue 2's batch, which is not submitted");
        r.spine.flush(slot2).unwrap();
        r.spine.flush(r.slot).unwrap();
        let order: Vec<(usize, u64)> = r.fake.submits.lock().iter().map(|s| (s.0, s.1)).collect();
        assert_eq!(order, vec![(slot2, v2), (r.slot, gv)], "{order:?}");
        // The same queue's next image use after its own unbounded write starts with a global barrier.
        let c = r.spine.open_value(slot2);
        rec2.write_unbounded(true);
        rec2.image_use(vk::Image::from_raw(0x7001), color, Use::Read);
        r.spine.flush(slot2).unwrap();
        let ops = ops_on(&r, slot2, c);
        assert_eq!(ops.iter().filter(|o| *o == "barrier_all").count(), 2, "{ops:?}");
    }

    // ---- L2: the live recorder keeps the replay recorder's hazard rules (epoch, reads and writes through an address no range names, layouts) ----

    /// The global barriers the rig's recorders have recorded so far.
    fn barriers_of(r: &Rig) -> impl Fn() -> usize {
        let log = r.log.clone();
        move || log.lock().iter().filter(|(_, w)| w == "barrier_all").count()
    }

    #[test]
    fn live_the_epoch_moves_as_the_replay_recorders_does() {
        use super::super::issue::barrier::hazard_rules;
        let r = Rig::new(true);
        let mut rec = r.queue.rec.lock();
        hazard_rules::epoch_rules(&mut *rec, r.buf(BASE + 0x1000, 0x40), r.buf(BASE + 0x4000, 8));
    }

    #[test]
    fn live_a_read_through_an_address_no_range_names_is_waited_for_by_the_next_write_only() {
        use super::super::issue::barrier::hazard_rules;
        let r = Rig::new(true);
        let count = barriers_of(&r);
        let mut rec = r.queue.rec.lock();
        let ranges = [r.buf(BASE + 0x1000, 0x40), r.buf(BASE + 0x2000, 0x40), r.buf(BASE + 0x3000, 0x40)];
        hazard_rules::read_debt_rules(&mut *rec, ranges, Some(vk::Image::from_raw(0x7a01)), Some(&count));
    }

    #[test]
    fn live_a_write_through_an_address_no_range_names_is_waited_for_by_the_next_use_of_anything() {
        use super::super::issue::barrier::hazard_rules;
        let r = Rig::new(true);
        let count = barriers_of(&r);
        let mut rec = r.queue.rec.lock();
        let ranges = [r.buf(BASE + 0x1000, 0x40), r.buf(BASE + 0x2000, 0x40), r.buf(BASE + 0x3000, 0x40)];
        hazard_rules::write_debt_rules(&mut *rec, ranges, Some(vk::Image::from_raw(0x7a02)), Some(&count));
    }

    /// A CP write, fill and copy move the epoch (a descriptor resolve batched across one is stale); the CP barrier does not pay the
    /// debts for a write through an address no range names (it makes the writes available to the transfer and the host only), so the
    /// next use after the CP operation still starts with a global barrier.
    #[test]
    fn live_a_cp_operation_moves_the_epoch_and_leaves_the_debts_owed() {
        let r = Rig::new(true);
        let count = barriers_of(&r);
        let mut rec = r.queue.rec.lock();
        let (a, b, c) = (r.buf(BASE + 0x1000, 0x40), r.buf(BASE + 0x2000, 0x40), r.buf(BASE + 0x3000, 0x40));
        rec.cmd();
        let n0 = count();
        let e = rec.write_epoch();
        rec.cp_write(a, &[0; 16]).unwrap();
        assert_eq!(rec.write_epoch(), e + 1, "a CP write");
        rec.cp_fill(b, 0xAB).unwrap();
        assert_eq!(rec.write_epoch(), e + 2, "a CP fill");
        rec.cp_copy(a, c).unwrap();
        assert_eq!(rec.write_epoch(), e + 3, "a CP copy");
        assert_eq!(count(), n0, "no debt: no global barrier");
        // The debt for a write through an address no range names survives a CP write.
        rec.write_unbounded(true);
        let e = rec.write_epoch();
        rec.cp_write(a, &[1; 16]).unwrap();
        assert_eq!(rec.write_epoch(), e + 1);
        assert_eq!(count(), n0, "the CP write records the CP barrier, not a global one");
        assert!(rec.would_barrier(b, Use::Read));
        rec.buffer_use(b, Use::Read);
        assert_eq!(count(), n0 + 1, "the next use pays the debt");
        // A CP fill is a use of its destination: it pays a debt owed to it.
        rec.write_unbounded(false);
        rec.cp_fill(c, 7).unwrap();
        assert_eq!(count(), n0 + 2);
        rec.buffer_use(b, Use::Read);
        assert_eq!(count(), n0 + 2, "paid once");
    }

    /// A new batch begins with one global barrier, which covers every debt the queue owed; the epoch never goes back.
    #[test]
    fn live_a_new_batch_settles_the_debts_and_the_epoch_keeps_counting() {
        let r = Rig::new(true);
        let a = r.buf(BASE + 0x1000, 0x40);
        let v1 = r.spine.open_value(r.slot);
        let e1 = {
            let mut rec = r.queue.rec.lock();
            rec.cmd();
            rec.read_unbounded();
            rec.write_unbounded(true);
            assert!(rec.would_barrier(a, Use::Write));
            rec.write_epoch()
        };
        r.spine.flush(r.slot).unwrap();
        let v2 = r.spine.open_value(r.slot);
        assert!(v2 > v1);
        {
            let mut rec = r.queue.rec.lock();
            rec.cmd();
            assert_eq!(rec.write_epoch(), e1, "nothing was written");
            assert!(!rec.would_barrier(a, Use::Write) && !rec.would_barrier(a, Use::Read), "the new batch's first barrier covers both debts");
            rec.buffer_use(a, Use::Write);
            assert_eq!(rec.write_epoch(), e1 + 1);
        }
        r.spine.flush(r.slot).unwrap();
        assert_eq!(ops_on(&r, r.slot, v2).iter().filter(|o| *o == "barrier_all").count(), 1, "only the batch's own first barrier: {:?}", ops_on(&r, r.slot, v2));
        assert_eq!(ops_on(&r, r.slot, v1).iter().filter(|o| *o == "barrier_all").count(), 1);
    }

    /// Every use of an image tells the bindless key table the layout the use needs (Vulkan, "Image Layouts": the layout an access
    /// needs), whether or not a barrier was recorded for it; a batch's end tells it the home layout of an image that goes home.
    #[test]
    fn live_an_image_use_tells_the_key_table_the_layout_it_needs() {
        use super::super::issue::barrier::tests_seen;
        use vk::ImageLayout as L;
        let r = Rig::new(true);
        let (color, ds) = (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        // (use, aspect, layout the use needs, layouts told in all once the batch has ended: a layout that is not home goes home)
        let cases = [
            (Use::Read, color, L::SHADER_READ_ONLY_OPTIMAL, vec![L::SHADER_READ_ONLY_OPTIMAL, L::GENERAL]),
            (Use::Write, color, L::GENERAL, vec![L::GENERAL]),
            (Use::Indirect, color, L::GENERAL, vec![L::GENERAL]),
            (Use::Color, color, L::COLOR_ATTACHMENT_OPTIMAL, vec![L::COLOR_ATTACHMENT_OPTIMAL, L::GENERAL]),
            (Use::TransferSrc, color, L::TRANSFER_SRC_OPTIMAL, vec![L::TRANSFER_SRC_OPTIMAL, L::GENERAL]),
            (Use::TransferDst, color, L::TRANSFER_DST_OPTIMAL, vec![L::TRANSFER_DST_OPTIMAL, L::GENERAL]),
            (Use::Read, ds, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, vec![L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
            (Use::Depth { write: true }, ds, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vec![L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
            (Use::Depth { write: false }, ds, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, vec![L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
            (Use::DepthSplit { depth_writes: false }, ds, L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, vec![L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
            (Use::DepthSplit { depth_writes: true }, ds, L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL, vec![L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL]),
        ];
        let images: Vec<vk::Image> = (0..cases.len() as u64).map(|i| vk::Image::from_raw(0x7b00 + i)).collect();
        {
            let mut rec = r.queue.rec.lock();
            for (&(u, aspect, need, _), &img) in cases.iter().zip(&images) {
                rec.image_use(img, aspect, u);
                assert_eq!(tests_seen::of(img), vec![need], "{u:?} on {aspect:?}");
            }
        }
        r.spine.flush(r.slot).unwrap();
        for (&(u, aspect, _, ref all), &img) in cases.iter().zip(&images) {
            assert_eq!(&tests_seen::of(img), all, "{u:?} on {aspect:?} after the batch ended");
        }
    }

    /// A use that needs no barrier (the image rests in the layout the use needs) is told too: the first use of a born image at its home
    /// layout in a later batch.
    #[test]
    fn live_a_use_that_needs_no_barrier_tells_the_key_table_too() {
        use super::super::issue::barrier::tests_seen;
        let r = Rig::new(true);
        let img = vk::Image::from_raw(0x7c01);
        let color = vk::ImageAspectFlags::COLOR;
        let v1 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Write);
        r.spine.flush(r.slot).unwrap();
        let v2 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Write);
        r.spine.flush(r.slot).unwrap();
        assert_eq!(tests_seen::of(img), vec![vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL]);
        let n = |ops: &[String]| ops.iter().filter(|o| *o == "image_barrier").count();
        assert_eq!((n(&ops_on(&r, r.slot, v1)), n(&ops_on(&r, r.slot, v2))), (1, 0), "UNDEFINED to GENERAL once, then nothing: {:?}", ops_on(&r, r.slot, v2));
    }

    /// The carry that declares a command's earlier images again in the new batch tells the key table the layout they are put in, after the
    /// closed batch told it their home.
    #[test]
    fn live_a_carry_tells_the_key_table_each_layout_in_the_order_recorded() {
        use super::super::issue::barrier::tests_seen;
        use vk::ImageLayout as L;
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let (a, b) = (vk::Image::from_raw(0x7d01), vk::Image::from_raw(0x7d02));
        let color = vk::ImageAspectFlags::COLOR;
        r.queue.rec.lock().image_use(b, color, Use::Write);
        rec2.image_use(a, color, Use::Color);
        rec2.image_use(b, color, Use::Read); // waits for the gfx batch: closes the batch that holds a, which declares a again
        assert_eq!(tests_seen::of(a), vec![L::COLOR_ATTACHMENT_OPTIMAL, L::GENERAL, L::COLOR_ATTACHMENT_OPTIMAL]);
        assert_eq!(tests_seen::of(b), vec![L::GENERAL, L::SHADER_READ_ONLY_OPTIMAL]);
        rec2.cmd();
        r.spine.flush(slot2).unwrap();
        r.spine.flush(r.slot).unwrap();
        r.spine.flush(slot2).unwrap();
        assert_eq!(tests_seen::of(a).last(), Some(&L::GENERAL), "home at the end");
    }

    /// The layouts a list of steps leaves its images in are told in the order of the list (the moves before a command through a descriptor
    /// a shader wrote, a batch's return home).
    #[test]
    fn live_the_steps_of_a_move_tell_the_key_table_where_each_image_went() {
        use super::super::issue::barrier::tests_seen;
        use vk::ImageLayout as L;
        let color = vk::ImageAspectFlags::COLOR;
        let (a, b) = (vk::Image::from_raw(0x7e01), vk::Image::from_raw(0x7e02));
        note_steps(&[]);
        note_steps(&[
            (a, color, ImgStep { old: L::COLOR_ATTACHMENT_OPTIMAL, new: L::GENERAL, after_write: true, locations: None, range: Subresources::WHOLE }),
            (b, color, ImgStep { old: L::SHADER_READ_ONLY_OPTIMAL, new: L::GENERAL, after_write: true, locations: None, range: Subresources::WHOLE }),
            (a, color, ImgStep { old: L::GENERAL, new: L::SHADER_READ_ONLY_OPTIMAL, after_write: false, locations: None, range: Subresources::WHOLE }),
        ]);
        assert_eq!(tests_seen::of(a), vec![L::GENERAL, L::SHADER_READ_ONLY_OPTIMAL]);
        assert_eq!(tests_seen::of(b), vec![L::GENERAL]);
    }

    #[test]
    fn live_epochs_complete_an_epoch_only_when_every_queue_finished_the_next_one_too() {
        let mut e = Epochs::default();
        let done = std::cell::Cell::new([0u64; MAX_QUEUES]);
        let d = |s: usize| done.get()[s];
        let mut snap = [0u64; MAX_QUEUES];
        snap[0] = 3;
        snap[2] = 1;
        assert_eq!(e.end(snap, &d), (1, None), "the first flip: nothing before epoch 0");
        snap[0] = 5;
        assert_eq!(e.end(snap, &d), (2, None), "epoch 0 needs all of epoch 1 finished too");
        done.set([4, 0, 1, 0, 0, 0, 0, 0]);
        snap[0] = 6;
        assert_eq!(e.end(snap, &d), (3, None), "queue 0 has not finished what epoch 1 recorded (5)");
        done.set([6, 0, 1, 0, 0, 0, 0, 0]);
        // Everything recorded through epoch 3 is finished: epochs 0, 1 and 2 are complete; epoch 3 waits for the next flip.
        assert_eq!(e.end(snap, &d), (4, Some(2)));
        assert_eq!(e.end(snap, &d), (5, Some(3)), "an idle queue does not hold an epoch back");
    }

    /// The gate the image store frees a retired surface by: every queue's last use of the image is finished, and an image no queue ever
    /// used is free at once; freeing forgets the image, so a new image of the same handle is new.
    #[test]
    fn a_retired_image_is_freed_only_when_every_queue_finished_its_last_use() {
        use super::super::issue::seam::{RetireGate as _, Use};
        let life = ImageLife::new();
        let image = vk::Image::from_raw(0x51);
        let done = std::cell::Cell::new([0u64; MAX_QUEUES]);
        let d = |s: usize| done.get()[s];
        let gate = RetireGate { life: &life, done: &d };
        assert!(gate.passed(image), "no queue used it");
        let covered = |_: usize, _: u64| true;
        life.enter(0, image, vk::ImageAspectFlags::COLOR, Use::Write, 3, &covered).unwrap();
        life.enter(2, image, vk::ImageAspectFlags::COLOR, Use::Read, 8, &covered).unwrap();
        assert!(!gate.passed(image));
        done.set([3, 0, 7, 0, 0, 0, 0, 0]);
        assert!(!gate.passed(image), "queue 2 has not reached 8");
        assert!(!gate.passed(image), "asking does not forget");
        done.set([3, 0, 8, 0, 0, 0, 0, 0]);
        assert!(gate.passed(image));
        gate.forget(image);
        assert!(life.others_last(1, image).is_empty(), "the image is forgotten: a later image of the handle waits for nothing");
        life.close_batch(0, vk::CommandBuffer::from_raw(1));
        life.close_batch(2, vk::CommandBuffer::from_raw(1));
        assert_eq!(life.enter(1, image, vk::ImageAspectFlags::COLOR, Use::Write, 1, &covered).unwrap().unwrap().old, vk::ImageLayout::UNDEFINED);
    }

    /// The ranges a decommit gave back are joined before the image store looks at them: sorted, overlapping and touching ones one.
    #[test]
    fn decommitted_ranges_are_joined_before_the_store_looks() {
        assert_eq!(merged(vec![]), vec![]);
        assert_eq!(merged(vec![(30, 40), (10, 20), (20, 25), (12, 14), (50, 60), (41, 42)]), vec![(10, 25), (30, 40), (41, 42), (50, 60)]);
        assert_eq!(merged(vec![(0, 100), (10, 20)]), vec![(0, 100)]);
    }

    // ---- the world lock is gone: each queue records alone; the image store and the book are behind short locks ----

    /// A reshape under another queue's use (RPERF-G315 g3, the ordered reshape): the queue that makes the copy of the old image waits on the
    /// GPU for the other queue's recorded use of it (no CPU wait), the old image is then buried, and the other queue's later use of it is
    /// refused by name and counted: never recorded into an image no one reads. Destroying the old image (the epoch rule) clears it.
    #[test]
    fn live_a_reshape_under_another_queues_use_copies_after_a_gpu_wait_and_refuses_the_later_use() {
        let r = Rig::new(true);
        let (slot2, mut rec2) = second_queue(&r);
        let old = vk::Image::from_raw(0x7700);
        let color = vk::ImageAspectFlags::COLOR;
        // Queue 2 (the compute family) holds the old image: its batch used it.
        let v2 = r.spine.open_value(slot2);
        rec2.image_use(old, color, Use::Write);
        // Queue 0 makes the surface larger: the copy reads the old image, so queue 0's batch waits for queue 2's (a timeline wait, recorded on
        // the device, never a CPU wait).
        let v0 = r.spine.open_value(r.slot);
        {
            let mut rec0 = r.queue.rec.lock();
            rec0.image_use(old, color, Use::TransferSrc);
            assert_eq!(rec0.failed(), None, "the use that waits is not refused");
        }
        let st = r.arena.life().stats();
        assert_eq!(st.cross_waits.load(Ordering::Relaxed), 1, "the copy waited for queue 2's use of the old image");
        let _ = (v0, v2);
        // The store buries the old image once the copy is recorded.
        r.arena.life().bury(old);
        // Queue 2's call goes on and uses the old image again: refused by name, counted, nothing recorded for it.
        rec2.image_use(old, color, Use::Read);
        assert_eq!(rec2.failed(), Some(super::super::imagelife::USED_AFTER_RESHAPE));
        assert_eq!(st.used_after_reshape.load(Ordering::Relaxed), 1);
        // Queue 0 may not use it either.
        r.queue.rec.lock().image_use(old, color, Use::Read);
        assert_eq!(st.used_after_reshape.load(Ordering::Relaxed), 2);
        // Freed by the epoch rule: the handle is a new image.
        let last = r.arena.life().retire(old);
        assert!(last.iter().any(|v| *v != 0), "the old image names the queues' last uses: it is freed once they are done");
        rec2.image_use(old, color, Use::Write);
        assert_eq!(rec2.failed(), None, "a new image of the handle is used again");
    }

    /// A draw group that is open when another queue reshapes a surface it draws into: the group's next use of the buried image is refused by
    /// name (the draw is refused, nothing is recorded into the image no one reads) and the group does not hold the reshape back.
    #[test]
    fn live_an_open_group_that_draws_into_a_reshaped_surface_is_refused_at_its_next_use() {
        let r = Rig::new(true);
        let color = vk::ImageAspectFlags::COLOR;
        let target = vk::Image::from_raw(0x7800);
        r.queue.rec.lock().image_use(target, color, Use::Color);
        r.arena.life().bury(target);
        let mut rec = r.queue.rec.lock();
        rec.begin_call();
        rec.image_use(target, color, Use::Color);
        assert_eq!(rec.failed(), Some(super::super::imagelife::USED_AFTER_RESHAPE));
    }

    #[test]
    fn live_flight_frees_only_what_no_earlier_call_can_hold_and_a_fake_destroy_never_frees_a_held_image() {
        // The protocol: a call enters, takes the current image under the store's lock; the burier replaces it under the same lock and
        // stamps the old one with the tick; it is freed only when no call that began at or before the stamp is still running.
        let f = Flight::default();
        f.enter(0);
        let t = f.now();
        assert!(!f.clear(t), "queue 0 began its call before the stamp");
        f.enter(1);
        assert!(!f.clear(t));
        f.leave(0);
        assert!(f.clear(t), "queue 1 began after the stamp: it cannot hold the old image");
        f.leave(1);
        assert!(f.clear(f.now()));

        struct State {
            current: u32,
            doomed: Vec<(u32, u64)>,
            freed: u32,
        }
        let flight = Arc::new(Flight::default());
        let state = Arc::new(std::sync::Mutex::new(State { current: 0, doomed: Vec::new(), freed: 0 }));
        let held: Arc<std::sync::Mutex<HashMap<u32, u32>>> = Arc::new(std::sync::Mutex::new(HashMap::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();
        for slot in 0..MAX_QUEUES.min(4) {
            let (flight, state, held, stop) = (flight.clone(), state.clone(), held.clone(), stop.clone());
            workers.push(std::thread::spawn(move || {
                let mut calls = 0u64;
                while !stop.load(Ordering::SeqCst) {
                    let _call = InCall::new(&flight, slot);
                    let id = state.lock().unwrap().current;
                    *held.lock().unwrap().entry(id).or_insert(0) += 1;
                    std::thread::yield_now();
                    *held.lock().unwrap().get_mut(&id).unwrap() -= 1;
                    calls += 1;
                }
                calls
            }));
        }
        let burier = {
            let (flight, state, held, stop) = (flight.clone(), state.clone(), held.clone(), stop.clone());
            std::thread::spawn(move || {
                for _ in 0..3000 {
                    let mut st = state.lock().unwrap();
                    let old = st.current;
                    st.current += 1;
                    let at = flight.now();
                    st.doomed.push((old, at));
                    let (free, keep): (Vec<_>, Vec<_>) = st.doomed.drain(..).partition(|&(_, t)| flight.clear(t));
                    st.doomed = keep;
                    for (id, _) in free {
                        // The fake destroy: nothing a call holds may be freed.
                        assert_eq!(held.lock().unwrap().get(&id).copied().unwrap_or(0), 0, "image {id} was freed while a call held it");
                        st.freed += 1;
                    }
                    drop(st);
                    std::thread::yield_now();
                }
                stop.store(true, Ordering::SeqCst);
            })
        };
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            burier.join().unwrap();
            let calls: u64 = workers.into_iter().map(|w| w.join().unwrap()).sum();
            tx.send(calls).unwrap();
        });
        let calls = rx.recv_timeout(Duration::from_secs(30)).expect("the watchdog: the threads finished");
        assert!(calls > 0 && state.lock().unwrap().freed > 0, "calls {calls}, freed {}", state.lock().unwrap().freed);
    }

    /// Four queues, each on its own thread, run refused dispatches (each a note and an unknown writer) while a fifth thread flips
    /// and a pump completes batches. No world lock: the queues record alone. A 30 s watchdog; the stamps the queues got increase.
    #[test]
    fn live_four_queues_dispatch_and_skip_while_flips_retires_and_grows_run_on_a_fifth_thread() {
        let fake = Arc::new(Fake::default());
        let host = Arc::new(SparseHost::new());
        *fake.mem.lock() = Some(host.clone());
        let spine = Spine::new(fake.clone(), host.clone(), quick());
        spine.set_live();
        let arena = Arc::new(LiveArena::new(host.clone(), Arc::new(OneWindow), spine.clone()));
        let shared = LiveShared::new(arena.clone(), Arc::new(NoShaders), Box::new(PinStore::default()), None, Box::new(|| Ok(Box::new(NoDraw::plain()) as Box<dyn DrawSkip>)));
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let mut queues = Vec::new();
        for (i, id) in [crate::gpu::GFX, 1, 2, 3].into_iter().enumerate() {
            let slot = spine.attach(id, &format!("q{i}")).unwrap();
            let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
            let (queue, dispatch, _draws) = queue_parts(shared.clone(), spine.clone(), slot, id == crate::gpu::GFX, Arc::new(NoSlots), Box::new(LogOps(log.clone(), fake.clone())), Box::new(ring));
            queues.push((id, slot, queue, dispatch));
        }
        let pump = Pump::start(&fake, &spine);
        let per_queue = 1500u64;
        let flipper_queue = queues[0].2.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let flips = {
            let (stop, shared) = (stop.clone(), shared.clone());
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::SeqCst) {
                    flipper_queue.flip();
                    // (A reader of the book while the queues publish: the wait report and a CP copy's check.)
                    let _ = shared.wait_note(BASE);
                    n += 1;
                    std::thread::yield_now();
                }
                n
            })
        };
        let mut threads = Vec::new();
        for (id, slot, _queue, mut dispatch) in queues {
            threads.push(std::thread::spawn(move || {
                let regs = Regs::new();
                let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
                let mut skips = 0u64;
                for k in 0..per_queue {
                    let at = At { queue: id, submit: 1, packet: 0x500 + 4 * k, seq: 2 * k };
                    if matches!(dispatch.dispatch(&at, &d, 0xd07cc984c3426d63, &regs), Verdict::Skip(_)) {
                        skips += 1;
                    }
                    dispatch.skipped(&At { seq: 2 * k + 1, ..at }, Some(0x1234), &regs, "test_skipped");
                }
                (slot, skips)
            }));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let done: Vec<(usize, u64)> = threads.into_iter().map(|t| t.join().unwrap()).collect();
            tx.send(done).unwrap();
        });
        let done = rx.recv_timeout(Duration::from_secs(30)).expect("the watchdog: four queues of dispatches finished");
        stop.store(true, Ordering::SeqCst);
        let flipped = flips.join().unwrap();
        drop(pump);
        assert!(flipped > 0);
        assert!(done.iter().all(|&(_, skips)| skips == per_queue), "every dispatch was refused by name: {done:?}");
        // The ring (keyed by the stamp) holds each publishing call once; per queue the commands come in the order the queue made them.
        let ring = shared.ring.lock();
        let mut by_slot: HashMap<usize, Vec<u64>> = HashMap::new();
        for (_, r) in ring.by_rseq.iter() {
            by_slot.entry(r.slot).or_default().push(r.seq);
        }
        for (slot, seqs) in by_slot {
            assert!(seqs.windows(2).all(|w| w[0] < w[1]), "slot {slot}: stamps increase with the queue's own order");
        }
        assert!(shared.book.stats.book_w.takes() >= 4 * per_queue, "each noting call took the book's write lock once");
    }

    #[test]
    fn live_the_image_store_and_the_book_are_independent_locks() {
        let r = Rig::with_images(true, Box::new(PinStore::default()));
        let sh = r.queue.shared.clone();
        // The book's write lock is held: an image fetch needs no book and finishes.
        let book = sh.book.book.write();
        let (tx, rx) = std::sync::mpsc::channel();
        let s2 = sh.clone();
        std::thread::spawn(move || {
            let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
            let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            let mut a = LockedImages::new(s2, 0);
            a.texture(&mut io, &[0x40, 0, 0, 0, 0, 0, 0, 0], false).unwrap();
            a.release();
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("an image fetch finished while the book was write-locked");
        drop(book);
        // The image store is held: a publish needs no image store and finishes.
        let images = sh.images.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let (s3, spine) = (sh.clone(), r.spine.clone());
        let slot = r.slot;
        std::thread::spawn(move || {
            let mut delta = Unrun { cmd: 5, ..Unrun::default() };
            delta.note(GuestRange { base: BASE + 0x2000, len: 0x40 });
            assert!(s3.publish(&delta, slot, &spine).is_some());
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("a publish finished while the image store was locked");
        drop(images);
        assert!(r.arena.words.covers(BASE + 0x2000, 0x40), "the publish reached the word book");
    }

    /// A store that records every call it receives that `LockedImages` is to forward (the trait defaults would answer these without a record).
    #[derive(Default)]
    struct RecStore {
        log: Arc<Mutex<Vec<String>>>,
        /// What `texture_pre_draw_copy` answers: a refusal name, or a surface of the T#'s first dword.
        refuse: Option<&'static str>,
        /// A cell of every view is owed a refill: `refill_overwrite` asks for the rectangles and arms them.
        owed: bool,
        /// What `refill_for_slots` answers (None: Ok), and what `refill_owed` answers.
        slots_refuse: Option<&'static str>,
        owed_answer: bool,
        /// Note the live caller's slot in the log (off in the older tests, which count the log's lines).
        note_caller: bool,
        /// The store's own armed list (`Refill::armed`): set by `refill_overwrite`, taken by the next bind.
        armed: Vec<(u32, super::super::images::CoverRect)>,
    }

    impl ImageStore for RecStore {
        fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], _w: bool) -> Result<Surface, &'static str> {
            let armed = std::mem::take(&mut self.armed);
            self.log.lock().push(format!("bind {:#x} armed={armed:?}", t[0]));
            Err("image_unresolved")
        }
        fn live_caller(&mut self, slot: usize) {
            if self.note_caller {
                self.log.lock().push(format!("live_caller {slot}"));
            }
        }
        fn track_writers(&mut self) {
            self.log.lock().push("track_writers".to_string());
        }
        fn set_live_flight(&mut self, _flight: Arc<super::super::lockstat::Flight>) {
            self.log.lock().push("set_live_flight".to_string());
        }
        fn set_live_life(&mut self, _life: Arc<super::super::imagelife::ImageLife>) {
            self.log.lock().push("set_live_life".to_string());
        }
        fn take_attempted(&mut self, slot: usize, attempted: &mut Vec<Span>, written: &mut Vec<Span>) {
            self.log.lock().push(format!("take_attempted {slot}"));
            attempted.clear();
            written.clear();
            attempted.push(Span { base: 0x50, lo: 0, hi: 1, first: 2, count: 3 });
        }
        fn refill_watch_begin(&mut self) {
            self.log.lock().push("watch_begin".to_string());
        }
        fn refill_watch_end(&mut self) -> Vec<super::super::issue::seam::RefillUse> {
            self.log.lock().push("watch_end".to_string());
            vec![super::super::issue::seam::RefillUse::Slots { epoch: 7 }, super::super::issue::seam::RefillUse::Target { base: 0x90, level: 0, layers: (1, 2) }]
        }
        fn refill_owed(&self, uses: &[super::super::issue::seam::RefillUse]) -> bool {
            self.log.lock().push(format!("refill_owed {}", uses.len()));
            self.owed_answer
        }
        fn refill_for_slots(&mut self, _io: &mut Io<'_>) -> Result<(), &'static str> {
            self.log.lock().push("refill_for_slots".to_string());
            self.slots_refuse.map_or(Ok(()), Err)
        }
        fn refill_overwrite(&mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, super::super::images::CoverRect)>) {
            self.log.lock().push(format!("overwrite {:#x}", tsharp[0]));
            self.armed.clear();
            if self.owed {
                self.armed = rects();
            }
        }
        fn refill_overwritten(&mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, super::super::images::CoverRect)>) {
            self.log.lock().push(format!("overwritten {base:#x} {level} {:?}", rects()));
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
        fn texture_pre_draw_copy(&mut self, _io: &mut Io<'_>, t: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
            self.log.lock().push(format!("pre_draw_copy {:#x} {uses:?}", t[0]));
            match self.refuse {
                Some(n) => Err(n),
                None => Ok(Surface { base: u64::from(t[0]), image: vk::Image::null(), view: vk::ImageView::null(), format: vk::Format::UNDEFINED, extent: vk::Extent3D::default(), aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR }),
            }
        }
        fn mark_written_cover(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: super::super::images::Must) {
            self.log.lock().push(format!("cover {base:#x} {lo} {hi} {layers:?} {must:?}"));
        }
        fn mark_written_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
            self.log.lock().push(format!("levels {base:#x} {lo} {hi} {layers:?}"));
        }
        fn census_names(&self) -> Vec<(&'static str, u64)> {
            self.log.lock().push("census_names".to_string());
            vec![("noted_t_uses", 3), ("noted_t_resource_level_0", 1)]
        }
        fn note_float_module(&mut self, handle: u64) {
            self.log.lock().push(format!("float_module {handle:#x}"));
        }
        fn note_scaled_store_module(&mut self, handle: u64) {
            self.log.lock().push(format!("scaled_store_module {handle:#x}"));
        }
        fn log_read(&self, base: u64, line: &dyn Fn() -> String) {
            self.log.lock().push(format!("log_read {base:#x} {}", line()));
        }
    }

    fn rec_locked(refuse: Option<&'static str>) -> (LockedImages, Arc<Mutex<Vec<String>>>, Rig) {
        let log = Arc::new(Mutex::new(Vec::new()));
        rec_locked_with(RecStore { log: log.clone(), refuse, ..RecStore::default() })
    }

    fn rec_locked_with(store: RecStore) -> (LockedImages, Arc<Mutex<Vec<String>>>, Rig) {
        let log = store.log.clone();
        let r = Rig::with_images(true, Box::new(store));
        // The rig's own set-up calls (the live flight and life, set through the lock) are not the test's.
        assert_eq!(log.lock().clone(), ["set_live_flight", "set_live_life"], "the rig sets the store's live flight and life through the forwarded calls");
        log.lock().clear();
        let locked = LockedImages::new(r.queue.shared.clone(), 0);
        (locked, log, r)
    }



    /// The method names of the `ImageStore` trait (every `fn` at the trait's own indent) and of `impl ImageStore for LockedImages`.
    fn trait_and_impl_methods() -> (Vec<String>, Vec<String>) {
        fn fns(src: &str, head: &str) -> Vec<String> {
            let from = src.find(head).unwrap_or_else(|| panic!("{head} is in the source"));
            let body = &src[from..];
            let end = body.find("\n}").expect("the block ends");
            body[..end].lines().filter_map(|l| l.strip_prefix("    fn ")).map(|l| l.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap().to_string()).collect()
        }
        (fns(include_str!("issue/seam.rs"), "pub trait ImageStore {"), fns(include_str!("live.rs"), "impl ImageStore for LockedImages {"))
    }

    /// The live store forwards all image operations, including colour LOAD proof.
    #[test]
    fn colorload_live_image_store_forwards_attachment_proof() {
        let (tr, im) = trait_and_impl_methods();
        assert!(tr.len() > 60, "the trait was read: {}", tr.len());
        // Every method the live store leaves to the trait default carries a reason; a new trait method that is neither forwarded nor named here fails.
        // RUN_ALL_ONLY: reached only under run-all, WhatIf or the observation/census/picture diagnostics. The live store is `NativeImages<NoDiag>`
        // (`NoDiag`: WHAT_IF, SAVED_REPLAY, CENSUS and Pictures all off), whose own answer to each of these equals the default's (an empty list, `None`, `false`
        // or a no-op), so nothing the live game needs is dropped.
        // ROUTES: the default calls the wrapper's own forwarded method (`texture_used`, `refill_overwrite`, `refill_overwritten`), which keeps the queue's
        // caller, its arming of the overwrite marks and its map feed; a plain forward to the shared store would skip them.
        const RUN_ALL_ONLY: &str = "run-all or WhatIf only; the live store (NoDiag) answers what the default answers";
        const ROUTES: &str = "the default calls this wrapper's forwarded method, which keeps the queue's caller, arming and map feed";
        const LEFT_TO_DEFAULT: &[(&str, &str)] = &[
            ("publish_image_write", RUN_ALL_ONLY),
            ("publish_pass_clears", RUN_ALL_ONLY),
            ("texture_used_range", ROUTES),
            ("color_target_what_if", RUN_ALL_ONLY),
            ("color_pass_target_what_if", RUN_ALL_ONLY),
            ("depth_target_what_if", RUN_ALL_ONLY),
            ("depth_target_draw_what_if", RUN_ALL_ONLY),
            ("sampler_compare_what_if", RUN_ALL_ONLY),
            ("what_if_sampler_count", RUN_ALL_ONLY),
            ("what_if_color_source", RUN_ALL_ONLY),
            ("what_if_image_source", RUN_ALL_ONLY),
            ("what_if_buffer_readable", RUN_ALL_ONLY),
            ("census_names", RUN_ALL_ONLY),
            ("note_float_module", RUN_ALL_ONLY),
            ("note_arena_runs", RUN_ALL_ONLY),
            ("note_scaled_store_module", RUN_ALL_ONLY),
            ("note_compute_launch", RUN_ALL_ONLY),
            ("note_ps_order", RUN_ALL_ONLY),
            ("observe_texture", RUN_ALL_ONLY),
            ("observe_target", RUN_ALL_ONLY),
            ("observe_target_what_if", RUN_ALL_ONLY),
            ("observe_refill_slots", RUN_ALL_ONLY),
            ("observe_guest_sync_range", RUN_ALL_ONLY),
            ("observe_image_frame", RUN_ALL_ONLY),
            ("begin_range_replay", RUN_ALL_ONLY),
            ("observe_image_command", RUN_ALL_ONLY),
            ("finish_image_findings", RUN_ALL_ONLY),
            ("picture_what_if_visits", RUN_ALL_ONLY),
            ("finish_image_what_if", RUN_ALL_ONLY),
            ("observe_image_writes", RUN_ALL_ONLY),
            ("observed_attachment_refused", RUN_ALL_ONLY),
            ("observe_attachment_history", RUN_ALL_ONLY),
            ("replay_map_order_unproven", RUN_ALL_ONLY),
            ("what_if_color_attachment", RUN_ALL_ONLY),
            ("what_if_clear_claims", RUN_ALL_ONLY),
            ("observed_carried_writers", RUN_ALL_ONLY),
            ("observed_refused_writers", RUN_ALL_ONLY),
            ("observe_image_reads", RUN_ALL_ONLY),
            ("what_if_read_view", RUN_ALL_ONLY),
            ("attachment_cells", RUN_ALL_ONLY),
            ("what_if_carried_cover", RUN_ALL_ONLY),
            ("survey_sampler_branch", RUN_ALL_ONLY),
            ("unproven_draw_view", RUN_ALL_ONLY),
            ("take_prt_reads", RUN_ALL_ONLY),
            ("note_prt_resolver_reads", RUN_ALL_ONLY),
            ("prt_picture_key", RUN_ALL_ONLY),
            ("prt_picture_slot", RUN_ALL_ONLY),
            ("prt_picture_facts", RUN_ALL_ONLY),
            ("refill_overwrite_sealed", ROUTES),
            ("refill_overwritten_sealed", ROUTES),
            ("guest_sync_branch", RUN_ALL_ONLY),
            ("guest_sync_sealed", RUN_ALL_ONLY),
        ];
        let missing: Vec<&str> = tr.iter().filter(|m| !im.contains(m)).map(String::as_str).collect();
        let named: Vec<&str> = LEFT_TO_DEFAULT.iter().map(|(n, _)| *n).collect();
        assert_eq!(missing, named, "forward it or give it a reason in LEFT_TO_DEFAULT (a name in only one list is the difference)");
        // Each of the eleven the live host did not forward is named: the R18 refill marks, rule P1's two, the live-engine setters and the writer book.
        for m in ["refill_watch_begin", "refill_watch_end", "refill_for_slots", "refill_owed", "refill_overwrite", "refill_overwritten", "live_caller", "set_live_life", "set_live_flight", "track_writers", "take_attempted"] {
            assert!(im.iter().any(|x| x == m), "{m} is forwarded");
        }
    }

    #[test]
    fn live_locked_images_forward_the_refill_marks_and_the_live_engine_calls_with_every_answer() {
        use super::super::issue::seam::RefillUse;
        for (owed, slots_refuse) in [(false, None), (true, Some("image_guest_bytes_compressed")), (false, Some("image_memory_write_not_applied")), (true, None)] {
            let (mut a, log, _r) = rec_locked_with(RecStore { owed_answer: owed, slots_refuse, note_caller: true, ..RecStore::default() });
            a.refill_watch_begin();
            let uses = a.refill_watch_end();
            assert_eq!(uses, vec![RefillUse::Slots { epoch: 7 }, RefillUse::Target { base: 0x90, level: 0, layers: (1, 2) }], "the store's list comes back whole");
            assert_eq!(a.refill_owed(&uses), owed, "the store's answer is the engine's");
            assert_eq!(a.refill_owed(&[]), owed);
            let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
            let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            assert_eq!(a.refill_for_slots(&mut io), slots_refuse.map_or(Ok(()), Err), "a refusal comes back by its name");
            a.track_writers();
            let (mut at, mut wr) = (Vec::new(), vec![Span::whole(1)]);
            a.take_attempted(3, &mut at, &mut wr);
            assert!(wr.is_empty() && at == vec![Span { base: 0x50, lo: 0, hi: 1, first: 2, count: 3 }], "the store's lists replace the caller's");
            let got = log.lock().clone();
            assert_eq!(got, ["watch_begin", "watch_end", "refill_owed 2", "refill_owed 0", "live_caller 0", "refill_for_slots", "track_writers", "take_attempted 3"], "{got:?}");
        }
        // The two live-engine setters reach the store (the defaults would drop them): the store's own counts show it through the shared handle.
        let (mut a, log, _r) = rec_locked_with(RecStore { note_caller: true, ..RecStore::default() });
        a.set_live_flight(Arc::new(lockstat::Flight::default()));
        a.set_live_life(Arc::new(ImageLife::default()));
        a.live_caller(2);
        let got = log.lock().clone();
        assert_eq!(got, ["set_live_flight", "set_live_life", "live_caller 2"], "{got:?}");
    }

    /// The three trait methods the live store leaves to the default (`texture_used_range`, `refill_overwrite_sealed`, `refill_overwritten_sealed`) call the
    /// wrapper's own forwarded method, so the queue's arming and caller are kept: with a sealed evaluation the store sees exactly what the plain calls give it.
    #[test]
    fn live_locked_images_route_the_sealed_and_range_defaults_through_the_wrapper() {
        use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};
        let t = [0x40u32, 0, 0, 0, 0, 0, 0, 0];
        let rects = || vec![(0u32, (0u32, 0u32, 64u32, 64u32)), (1, (0, 0, 64, 64))];
        let input = || Input {
            row: RowKey { family: "fixm6t", owner: "live.rs::tests", check: "live.sealed.route", part: "0", prerequisite: "a recorded store" },
            scenario: "fixture",
            class: "route",
            occurrence: Occurrence { command: 0, version: 0, generation: 0 },
            run: Run::Fixture,
            provenance: Provenance::Exact { facts: "test store" },
            device_offer: 0,
            specialization: "live wrapper route",
        };
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let run = |sealed: bool| -> Vec<String> {
            let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            let (mut a, log, _r) = rec_locked_with(RecStore { owed: true, note_caller: true, ..RecStore::default() });
            if sealed {
                let mut batch = WitnessBatch::default();
                let mut ev = Evaluation::<On>::begin(&mut batch, input);
                a.refill_overwrite_sealed(&t, &rects, &mut ev);
                let _ = a.texture_used_range(&mut io, &t, true, ImageUses::default(), input());
                a.refill_overwrite_sealed(&t, &rects, &mut ev);
                a.refill_overwritten_sealed(0x40, 1, &rects, &mut ev);
            } else {
                a.refill_overwrite(&t, &rects);
                let _ = a.texture_used(&mut io, &t, true, ImageUses::default());
                a.refill_overwrite(&t, &rects);
                a.refill_overwritten(0x40, 1, &rects);
            }
            let got: Vec<String> = log.lock().iter().filter(|l| l.starts_with("bind") || l.starts_with("overwrit")).cloned().collect();
            got
        };
        let both = format!("{:?}", rects());
        // The bind re-arms the queue's own marks (one more store call, as in the plain pair below), then binds with them.
        let want = ["overwrite 0x40".to_string(), "overwrite 0x40".to_string(), "overwrite 0x40".to_string(), format!("bind 0x40 armed={both}"), "overwrite 0x40".to_string(), "overwrite 0x40".to_string(), format!("overwritten 0x40 1 {both}")];
        let sealed = run(true);
        assert_eq!(sealed, want, "{sealed:?}");
        // Must change nothing: the plain calls give the store the identical record.
        assert_eq!(run(false), sealed);
    }

    /// Rule P1 on the live host (`refill_overwrite`, `refill_overwritten`): the arming reaches the bind of this queue's own dispatch and nobody
    /// else's, for the rectangles the store asked for; while nothing is owed nothing is asked or kept.
    #[test]
    fn live_locked_images_arm_the_overwrite_for_the_next_bind_of_the_same_queue_only() {
        let t = [0x40u32, 0, 0, 0, 0, 0, 0, 0];
        let other = [0x80u32, 0, 0, 0, 0, 0, 0, 0];
        let rects = || vec![(0u32, (0u32, 0u32, 64u32, 64u32)), (1, (0, 0, 64, 64))];
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        // A cell is owed: the store asks for the rectangles, and its own list is left empty between the calls (another queue's bind takes nothing).
        let (mut a, log, r) = rec_locked_with(RecStore { owed: true, note_caller: true, ..RecStore::default() });
        let mut b = LockedImages::new(r.queue.shared.clone(), 1);
        a.refill_overwrite(&t, &rects);
        let _ = b.texture(&mut io, &other, true);
        let _ = a.texture(&mut io, &t, true);
        let _ = a.texture(&mut io, &t, true);
        let got: Vec<String> = log.lock().iter().filter(|l| l.starts_with("bind") || l.starts_with("overwrite")).cloned().collect();
        let both = format!("{:?}", rects());
        assert_eq!(got, ["overwrite 0x40", "overwrite 0x40", "bind 0x80 armed=[]", "overwrite 0x40", &format!("bind 0x40 armed={both}"), "bind 0x40 armed=[]"], "{got:?}");
        // A dispatch that is refused between the arm and the bind leaves nothing for the next one: the call's end drops the arming.
        a.refill_overwrite(&t, &rects);
        a.release();
        let _ = a.texture(&mut io, &t, true);
        assert_eq!(log.lock().last().unwrap(), "bind 0x40 armed=[]");
        // A new arming replaces the old one (the saved-frame host clears `armed` first).
        a.refill_overwrite(&t, &rects);
        a.refill_overwrite(&other, &|| vec![(2, (0, 0, 8, 8))]);
        let _ = a.texture(&mut io, &other, true);
        assert_eq!(log.lock().last().unwrap(), "bind 0x80 armed=[(2, (0, 0, 8, 8))]");
        // Recorded: the store's own overwritten call, with the rectangles asked of the caller, and an arming not yet used is dropped.
        a.refill_overwrite(&t, &rects);
        a.refill_overwritten(0x40, 1, &rects);
        assert_eq!(log.lock().last().unwrap(), &format!("overwritten 0x40 1 {both}"));
        let _ = a.texture(&mut io, &t, true);
        assert_eq!(log.lock().last().unwrap(), "bind 0x40 armed=[]");
        // Nothing is owed: the store is never asked for the rectangles and keeps no arming (the common case costs the one call).
        let asked = std::cell::Cell::new(0);
        let (mut c, log, _r) = rec_locked_with(RecStore { note_caller: true, ..RecStore::default() });
        c.refill_overwrite(&t, &|| {
            asked.set(asked.get() + 1);
            rects()
        });
        let _ = c.texture(&mut io, &t, true);
        assert_eq!(asked.get(), 0);
        let got = log.lock().clone();
        assert_eq!(got, ["overwrite 0x40", "live_caller 0", "bind 0x40 armed=[]"], "{got:?}");
    }

    /// Must change nothing: a bind with no arming makes exactly the calls it made before (one `live_caller`, the store's own fetch), and the methods
    /// already forwarded reach the store as before.
    #[test]
    fn live_locked_images_binds_without_an_arming_change_nothing() {
        let (mut a, log, _r) = rec_locked_with(RecStore { note_caller: true, ..RecStore::default() });
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        for write in [false, true] {
            let _ = a.texture(&mut io, &[0x40, 0, 0, 0, 0, 0, 0, 0], write);
            let _ = a.texture_used(&mut io, &[0x41, 0, 0, 0, 0, 0, 0, 0], write, ImageUses::default());
        }
        a.mark_written_levels(BASE, 0, 0, (0, 1));
        let got = log.lock().clone();
        let want = ["live_caller 0", "bind 0x40 armed=[]", "live_caller 0", "bind 0x41 armed=[]", "live_caller 0", "bind 0x40 armed=[]", "live_caller 0", "bind 0x41 armed=[]"];
        assert_eq!(&got[..8], &want, "{got:?}");
        // (A write the store books names its caller first, as int's `LockedImages::caller` does for every booking method.)
        assert_eq!(got.len(), 10);
        assert_eq!(got[8], "live_caller 0");
        assert_eq!(got[9], format!("levels {BASE:#x} 0 0 (0, 1)"));
    }

    #[test]
    fn live_locked_images_forward_the_write_cover_unchanged_for_every_form() {
        use super::super::images::Must;
        let (mut a, log, _r) = rec_locked(None);
        let forms = [Must::Nothing, Must::Whole, Must::Rect { rect: (1, 2, 30, 40), extent: (64, 64) }, Must::Rect { rect: (0, 0, 64, 64), extent: (64, 64) }];
        for (i, must) in forms.into_iter().enumerate() {
            a.mark_written_cover(BASE + 0x100 * i as u64, 2, 3, (1, 4), must);
        }
        let got = log.lock().clone();
        assert_eq!(got.len(), 4, "one record per call and no whole-surface call beside it: {got:?}");
        assert_eq!(got[0], format!("cover {:#x} 2 3 (1, 4) Nothing", BASE));
        assert_eq!(got[1], format!("cover {:#x} 2 3 (1, 4) Whole", BASE + 0x100));
        assert_eq!(got[2], format!("cover {:#x} 2 3 (1, 4) Rect {{ rect: (1, 2, 30, 40), extent: (64, 64) }}", BASE + 0x200));
        assert_eq!(got[3], format!("cover {:#x} 2 3 (1, 4) Rect {{ rect: (0, 0, 64, 64), extent: (64, 64) }}", BASE + 0x300));
        // Must change nothing: the levels-only form still reaches the store as the levels call it always was.
        a.mark_written_levels(BASE, 0, 0, (0, 1));
        assert_eq!(log.lock().last().unwrap(), &format!("levels {BASE:#x} 0 0 (0, 1)"));
    }

    #[test]
    fn live_locked_images_forward_pre_draw_copy_and_read_log_without_census() {
        let (mut a, log, _r) = rec_locked(None);
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let s = a.texture_pre_draw_copy(&mut io, &[0x40, 0, 0, 0, 0, 0, 0, 0], ImageUses::default()).expect("the store's surface comes back");
        assert_eq!(s.base, 0x40);
        assert!(a.census_names().is_empty());
        a.note_float_module(0xabc);
        a.log_read(0x77, &|| "fields".to_string());
        let got = log.lock().clone();
        assert_eq!(got.len(), 2, "{got:?}");
        assert!(got[0].starts_with("pre_draw_copy 0x40 "), "{got:?}");
        assert_eq!(got[1], "log_read 0x77 fields");
        a.release();
    }

    #[test]
    fn live_locked_images_pass_the_stores_pre_draw_copy_refusal_through_by_name() {
        let (mut a, log, _r) = rec_locked(Some("image_unresolved"));
        let arena = super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() };
        let (mut rec, mut holes) = (super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        assert_eq!(a.texture_pre_draw_copy(&mut io, &[0x50, 0, 0, 0, 0, 0, 0, 0], ImageUses::default()), Err("image_unresolved"));
        assert_eq!(log.lock().len(), 1, "the store was asked once");
    }

    #[test]
    fn live_a_calls_notes_reach_the_book_and_the_word_book_together_and_its_ring_entry_names_the_command() {
        let r = Rig::new(true);
        let sh = r.queue.shared.clone();
        let mut delta = Unrun { cmd: 9, ..Unrun::default() };
        delta.note(GuestRange { base: BASE + 0x100, len: 0x20 });
        delta.raise("some_cause");
        assert!(!sh.book.book.read().covers(GuestRange { base: BASE + 0x100, len: 4 }), "nothing before the call publishes");
        let fed = sh.publish(&delta, r.slot, &r.spine).expect("a note and an unknown writer");
        assert_eq!(fed.cause, Some("some_cause"));
        assert!(sh.book.book.read().covers_known(GuestRange { base: BASE + 0x110, len: 4 }));
        assert!(r.arena.words.covers(BASE + 0x100, 0x20));
        assert_eq!(r.arena.words.look(BASE + 0x100, 4).refused.map(|x| x.1), Some(r.slot));
        assert!(!sh.book.is_clear());
        // A call that noted nothing publishes nothing (and takes no stamp).
        assert!(sh.publish(&Unrun::default(), r.slot, &r.spine).is_none());
        // A flip forgets the unknown writer and keeps the ranges.
        assert!(sh.flip());
        assert!(sh.book.book.read().covers_known(GuestRange { base: BASE + 0x110, len: 4 }) && sh.book.book.read().unknown == 0);
    }

    #[test]
    fn live_draws_are_named_not_run() {
        assert_eq!(name::LIVE_DRAW_NOT_RUN, "live_draw_not_run");
        assert_eq!(name::LIVE_NO_READ_BACK, "live_no_read_back");
    }

    // ---- L4: live draws and the rendering-instance leaf ----

    fn index_of(ops: &[String], what: &str) -> usize {
        ops.iter().position(|o| o.starts_with(what)).unwrap_or_else(|| panic!("{what} missing from {ops:?}"))
    }

    #[test]
    fn live_color_resolve_and_sample_dependencies_use_one_barrier_call_at_the_boundary() {
        let r = Rig::new(true);
        let color = vk::ImageAspectFlags::COLOR;
        let source = vk::Image::from_raw(0x22_001);
        let destination = vk::Image::from_raw(0x22_002);
        let sampled = vk::Image::from_raw(0x22_003);
        let mut rec = r.queue.rec.lock();
        rec.image_uses(&[ImageUse::color(source, (2, 1)), ImageUse::color(sampled, (0, 1))]);
        let cb = rec.cmd();
        r.leaf.begin(cb);
        // The resolve loads the raster pass's source and writes a different
        // layer in its destination. The leaf must end before the dependency.
        rec.image_uses(&[ImageUse::color(source, (2, 1)), ImageUse::color(destination, (4, 1))]);
        assert_eq!(rec.cmd(), cb);
        assert!(!r.leaf.is_open(cb));
        // Sample both outputs at the next raster boundary.
        rec.image_uses(&[ImageUse::new(destination, color, Use::Read), ImageUse::new(sampled, color, Use::Read)]);
        assert_eq!(rec.cmd(), cb);
        // No image barrier on read-after-read or disjoint attachment layers.
        rec.image_uses(&[ImageUse::new(destination, color, Use::Read), ImageUse::color(source, (3, 1))]);
        let events: Vec<_> = r.log.lock().iter().map(|(_, op)| op.clone()).collect();
        let relevant: Vec<_> = events.iter().filter(|e| *e == "end_rendering" || e.starts_with("images_move")).map(String::as_str).collect();
        assert_eq!(relevant, ["images_move 2", "end_rendering", "images_move 2", "images_move 2"]);
    }

    #[test]
    fn live_draw_a_cp_write_ends_the_rendering_instance_before_its_barrier() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let value = r.spine.open_value(r.slot);
        let cb = r.queue.rec.lock().cmd();
        r.leaf.begin(cb);
        assert!(r.leaf.is_open(cb));
        // A CP write (and a copy, and a fill) cannot be recorded inside a rendering instance (VUID-vkCmdCopyBuffer-renderpass and siblings).
        assert_eq!(r.queue.stream_words(&[(a + 0x4000, 7)], None).unwrap().recorded, 1);
        assert!(!r.leaf.is_open(cb), "the instance ended");
        r.spine.flush(r.slot).unwrap();
        let ops = r.ops_of(value);
        assert!(index_of(&ops, "end_rendering") < index_of(&ops, "barrier_cp"), "{ops:?}");
        assert!(index_of(&ops, "barrier_cp") < index_of(&ops, "update"), "{ops:?}");
        // The copy and the fill do the same.
        let cb = r.queue.rec.lock().cmd();
        r.leaf.begin(cb);
        r.queue.rec.lock().cp_copy(r.buf(a + 0x1000, 0x40), r.buf(a + 0x2000, 0x40)).unwrap();
        assert!(!r.leaf.is_open(cb));
        r.leaf.begin(cb);
        r.queue.rec.lock().cp_fill(r.buf(a + 0x3000, 0x40), 1).unwrap();
        assert!(!r.leaf.is_open(cb));
    }

    /// A game GPU stamp (RELEASE_MEM data_sel 3, COPY_DATA source 9) is a timestamp in the open batch's command buffer at its place: it adds
    /// no barrier and does not end a rendering instance; with nothing recorded it opens the batch's command buffer (the stamp is its work).
    #[test]
    fn live_stamp_goes_in_the_open_batch_without_ending_rendering() {
        let r = Rig::new(true);
        let value = r.spine.open_value(r.slot);
        assert!(!r.spine.holds_work(r.slot));
        assert_eq!(r.queue.stamp(false), Ok(0x77));
        assert!(r.spine.holds_work(r.slot), "the stamp opened the batch's command buffer");
        let cb = r.queue.rec.lock().cmd();
        r.leaf.begin(cb);
        assert_eq!(r.queue.stamp(true), Ok(0x77));
        assert!(r.leaf.is_open(cb), "a timestamp does not end the instance");
        r.leaf.close_if(cb);
        r.spine.flush(r.slot).unwrap();
        let ops = r.ops_of(value);
        let stamps: Vec<&String> = ops.iter().filter(|o| o.starts_with("write_timestamp")).collect();
        assert_eq!(stamps, vec!["write_timestamp top=false", "write_timestamp top=true"], "{ops:?}");
        assert!(!ops.iter().any(|o| o == "barrier_cp"), "{ops:?}");
        assert_eq!(ops.iter().filter(|o| *o == "barrier_all").count(), 1, "only the batch's first-command barrier: {ops:?}");
        assert!(index_of(&ops, "write_timestamp top=true") < index_of(&ops, "end_rendering"), "{ops:?}");
    }

    #[test]
    fn live_draw_a_batch_end_ends_the_instance_before_the_end_of_the_command_buffer() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let value = r.spine.open_value(r.slot);
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        let cb = r.queue.rec.lock().cmd();
        r.leaf.begin(cb);
        // The batch closes (a flip, a label, another queue's wait): the instance ends first (VUID-vkEndCommandBuffer-commandBuffer-00060).
        r.spine.flush(r.slot).unwrap();
        assert!(!r.leaf.is_open(cb));
        let ops = r.ops_of(value);
        assert_eq!(ops.last().map(String::as_str), Some("end_rendering"), "the instance is the last thing the command buffer was given: {ops:?}");
        assert_eq!(r.leaf.ended(), 1);
    }

    #[test]
    fn live_draw_a_barrier_ends_the_instance_and_a_nothing_to_do_use_does_not() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let value = r.spine.open_value(r.slot);
        let cb = r.queue.rec.lock().cmd();
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Write);
        r.leaf.begin(cb);
        // A read of a range nothing wrote needs no barrier: the instance goes on.
        r.queue.rec.lock().buffer_use(r.buf(a + 0x1000, 0x80), Use::Read);
        assert!(r.leaf.is_open(cb));
        // A read of the range written needs a barrier: the instance ends before it.
        r.queue.rec.lock().buffer_use(r.buf(a, 0x80), Use::Read);
        assert!(!r.leaf.is_open(cb));
        r.spine.flush(r.slot).unwrap();
        let ops = r.ops_of(value);
        let first = index_of(&ops, "end_rendering");
        assert_eq!(ops.iter().filter(|o| *o == "barrier_all").count(), 2, "{ops:?}");
        assert!(ops[..first].iter().filter(|o| *o == "barrier_all").count() == 1 && ops[first + 1] == "barrier_all", "the barrier for the second use follows the end: {ops:?}");
    }

    #[test]
    fn live_draw_another_queues_recorder_never_ends_the_gfx_instance() {
        let r = Rig::new(true);
        let gfx_cb = r.queue.rec.lock().cmd();
        r.leaf.begin(gfx_cb);
        let (slot2, mut rec2) = second_queue(&r);
        let a = BASE + 0x1000;
        // The second queue's own CP op and barrier are in its own command buffer: the gfx instance stays open.
        rec2.cp_fill(r.buf(a + 0x3000, 0x40), 1).unwrap();
        rec2.buffer_use(r.buf(a + 0x3000, 0x40), Use::Read);
        assert_ne!(rec2.cb, gfx_cb);
        assert!(r.leaf.is_open(gfx_cb));
        let _ = slot2;
    }

    #[test]
    fn live_draw_a_dispatch_on_the_gfx_queue_closes_the_draw_lane_and_another_queues_does_not() {
        let r = Rig::new(true);
        let at = At { queue: crate::gpu::GFX, submit: 3, packet: 0x500, seq: 7 };
        let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        // (The queue's lane is made at its first draw: a dispatch before any draw has nothing to close.)
        let regs = Regs::new();
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 6));
        assert_eq!(r.closed.load(Ordering::SeqCst), 0);
        let v = r.dispatch.lock().dispatch(&at, &d, 0xd07cc984c3426d63, &Regs::new());
        assert!(matches!(v, Verdict::Skip(_)), "{v:?}");
        assert_eq!(r.closed.load(Ordering::SeqCst), 1, "the open rendering instance and the lane's batch state are dropped before a dispatch");
        // A dispatch of a queue that is not gfx records in its own batch: the draw lane is not touched.
        let r2 = Rig::new(true);
        let slot2 = r2.spine.attach(7, "acb").unwrap();
        let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
        let (_q, dispatch2, _d) = queue_parts(r2.queue.shared.clone(), r2.spine.clone(), slot2, false, Arc::new(NoSlots), Box::new(LogOps(r2.log.clone(), r2.fake.clone())), Box::new(ring));
        let mut dispatch2 = dispatch2;
        let at2 = At { queue: 7, submit: 3, packet: 0x500, seq: 8 };
        let _ = dispatch2.dispatch(&at2, &d, 0xd07cc984c3426d63, &Regs::new());
        assert_eq!(r2.closed.load(Ordering::SeqCst), 0);
    }

    fn command_ctx<'a>(regs: &'a Regs, queue: u32, seq: u64) -> CommandCtx<'a> {
        CommandCtx {
            queue,
            submit: 1,
            seq,
            opcode: crate::hle::libs::agc_cmd::op::DRAW_INDEX_AUTO,
            at: 0x2000,
            payload: &[3, 2],
            regs,
            index_base: 0,
            index_count: 0,
            draw_indirect_base: 0,
            dispatch_indirect_base: 0,
            bases_unknown: 0,
            num_instances: 1,
            num_instances_set: true,
            predicated: false,
            instance_ids: None,
        }
    }

    #[test]
    fn live_draw_a_draw_goes_to_the_lane_on_the_gfx_queue_and_is_refused_by_name_elsewhere() {
        let regs = Regs::new();
        // A lane that does not run draws (a fake): the slice-1 name, as before.
        let r = Rig::new(true);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        assert_eq!(*r.skipped.lock(), vec![name::LIVE_DRAW_NOT_RUN]);
        // A lane that runs: the gfx queue's draw is its `run`.
        let r = Rig::with(true, true);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        assert_eq!(*r.skipped.lock(), vec!["fake_run"]);
        // Another queue's draw is refused by name and never reaches the lane's run.
        let slot2 = r.spine.attach(7, "acb").unwrap();
        let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
        let (_q, _d, draws2) = queue_parts(r.queue.shared.clone(), r.spine.clone(), slot2, false, Arc::new(NoSlots), Box::new(LogOps(r.log.clone(), r.fake.clone())), Box::new(ring));
        let mut draws2 = draws2;
        draws2.command(&command_ctx(&regs, 7, 2));
        assert_eq!(*r.skipped.lock(), vec!["fake_run", live_draw::name::DRAW_NOT_ON_GRAPHICS_QUEUE]);
        // Compute on its own queue family: every draw is refused by name (`image_family_transfer_missing`).
        *r.queue.shared.draws_refused.lock() = Some(live_draw::name::IMAGE_FAMILY_TRANSFER_MISSING);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 3));
        assert_eq!(r.skipped.lock().last().copied(), Some(live_draw::name::IMAGE_FAMILY_TRANSFER_MISSING));
    }

    // ---- the device run table and the refusal ring of the live engine (a command whose descriptors a shader wrote needs both) ----

    #[test]
    fn live_run_table_is_sorted_disjoint_and_cut_where_windows_overlap() {
        // Out of order, one inside another, one overlapping the end of another, two touching.
        let t = run_table(vec![(0x9000, 0xa000, 0x900), (0x1000, 0x3000, 0x100), (0x1800, 0x2000, 0x180), (0x2800, 0x4000, 0x280), (0x4000, 0x5000, 0x400), (0x7000, 0x7000, 0x700)]);
        let v: Vec<(u64, u64, u64)> = t.iter().map(|r| (r.start, r.end, r.dev)).collect();
        // The window [0x1800, 0x2000) is wholly inside the first: dropped. [0x2800, 0x4000) starts inside it: only [0x3000, 0x4000) is new,
        // at the device address of its own byte 0x3000. [0x4000, 0x5000) touches it and stays a piece of its own. The empty window is gone.
        assert_eq!(v, [(0x1000, 0x3000, 0x100), (0x3000, 0x4000, 0x280 + 0x800), (0x4000, 0x5000, 0x400), (0x9000, 0xa000, 0x900)]);
        assert!(v.windows(2).all(|w| w[0].1 <= w[1].0), "sorted and disjoint");
        assert!(run_table(Vec::new()).is_empty());
    }

    #[test]
    fn live_a_window_over_the_game_gives_the_arena_a_device_run_table_and_one_without_addresses_gives_none() {
        let r = Rig::build_over(true, false, Box::new(NoImages), Arc::new(RunWindow));
        let t = Arena::device_runs(&*r.arena).expect("the windows have a table");
        assert_eq!((t.version, t.runs.len(), t.runs[0].start, t.runs[0].dev), (3, 1, BASE, 0x20_0000));
        // Must change nothing where the windows offer none (the default of `Windows`, as before): no table, the commands that need it are refused by name.
        let r = Rig::new(true);
        let bare = LiveArena::new(r.host.clone(), Arc::new(OneWindow), r.spine.clone());
        assert!(Arena::device_runs(&bare).is_none());
    }

    // ---- the game's side of the Host seam (piece rhost)

    /// The five save facts of a LiveArena are its host's answers: over a host built from a save's frame-start lists it answers them exactly as the
    /// saved arena's tables do (`issue::arena::save_hole_of`, `save_hole_besides_of`, `gpu_hole_bases_of` with `first_at_or_above`,
    /// `non_resident_of`), for every form of hole; the arena adds nothing of its own.
    #[test]
    fn live_a_live_arena_over_a_replay_host_answers_the_saves_facts_as_the_saved_arenas_tables_do() {
        use super::super::issue::arena::{block_kind, first_at_or_above, gpu_hole_bases_of, non_resident_of, save_hole_besides_of, save_hole_of};
        use super::super::lr::host::{ReplayHost, testing};
        let (save, dir) = testing::save_with("lrrhost-arena", &format!("{}nonres.0.0=9000 a000\nnonres.0.1=1000 2000\n", testing::HOLE_LINES), true);
        let holes = save.meta.holes[0].clone();
        let spans = vec![(0x1000u64, 0x2000u64), (0x9000, 0xa000)];
        let bases = gpu_hole_bases_of(&holes);
        let r0 = Rig::new(true);
        let host: Arc<dyn Host> = Arc::new(ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap());
        let arena = LiveArena::new(host, Arc::new(OneWindow), r0.spine.clone());
        let mut probes: Vec<u64> = vec![0, 1, 0x1000, 0x1fff, 0x2000, 0x8fff, 0x9000, 0x9fff, 0xa000, u64::MAX - 8];
        for (_, a) in &holes {
            for d in [0u64, 1, 0xfff, 0x1000, 0xffff, 0x1_0000] {
                probes.push(a.saturating_add(d));
                probes.push(a.saturating_sub(d));
            }
        }
        probes.sort_unstable();
        probes.dedup();
        for a in probes {
            for len in [1u64, 4, 0x1000, 0x1_0000, 0x10_0000] {
                let r = GuestRange { base: a, len };
                assert_eq!(Arena::save_hole(&arena, r), save_hole_of(&holes, r), "save_hole {a:#x}+{len:#x}");
                assert_eq!(Arena::non_resident(&arena, r), non_resident_of(&spans, r), "non_resident {a:#x}+{len:#x}");
                assert_eq!(Arena::non_resident_spans(&arena, r), super::super::issue::arena::non_resident_spans_of(&spans, r), "non_resident_spans {a:#x}+{len:#x}");
                for kind in ["cpu_rewrote_between_reads", "target_dcc", "no_such_kind"] {
                    assert_eq!(Arena::save_hole_besides(&arena, r, kind), save_hole_besides_of(&holes, r, kind), "besides {kind} {a:#x}+{len:#x}");
                }
            }
            let at = holes.iter().find(|(n, b)| !block_kind(n) && *b == a).map(|(n, _)| n.as_str());
            assert_eq!(Arena::save_hole_at(&arena, a), at, "save_hole_at {a:#x}");
            assert_eq!(Arena::gpu_image_from(&arena, a), first_at_or_above(&bases, a), "gpu_image_from {a:#x}");
        }
        // By hand: a GPU-image base, a block kind, a page kind, the PRT span; and the arena still has no `synced` set (the facts stay the frame's).
        assert_eq!(Arena::save_hole(&arena, GuestRange { base: 0x6100_0000, len: 4 }), Some("target_depth"));
        assert_eq!(Arena::save_hole(&arena, GuestRange { base: 0x2000_0100, len: 4 }), Some("cpu_write_during_frame"));
        assert_eq!(Arena::save_hole(&arena, GuestRange { base: 0x144a_906ff0, len: 4 }), Some("cpu_rewrote_between_reads"));
        assert_eq!(Arena::gpu_image_from(&arena, 0x6100_0001), Some(0x6200_0000));
        assert!(Arena::non_resident(&arena, GuestRange { base: 0x1800, len: 8 }) && !Arena::non_resident(&arena, GuestRange { base: 0x2000, len: 8 }));
        Arena::note_synced(&arena, 0x6100_0000);
        assert_eq!(Arena::save_hole_at(&arena, 0x6100_0000), Some("target_depth"));
        drop((arena, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Must change nothing: over the game's host (`LiveHost`) or a plain host a LiveArena answers none and false to all five, whatever the range, as
    /// it did when it returned None itself; its other answers are the same too.
    #[test]
    fn live_a_live_arena_over_the_games_host_answers_none_and_false_to_the_five_facts() {
        let r0 = Rig::new(true);
        let over_game: LiveArena = LiveArena::new(Arc::new(LiveHost::new()), Arc::new(OneWindow), r0.spine.clone());
        let over_plain: LiveArena = LiveArena::new(r0.host.clone(), Arc::new(OneWindow), r0.spine.clone());
        for arena in [&over_game, &over_plain, &*r0.arena] {
            for a in [0u64, 0x1000, BASE, BASE + 0x9000, 0x6100_0000, u64::MAX - 8] {
                for len in [0u64, 1, 0x1_0000, u64::MAX] {
                    let r = GuestRange { base: a, len };
                    assert_eq!(Arena::save_hole(arena, r), None);
                    assert_eq!(Arena::save_hole_besides(arena, r, "target_dcc"), None);
                    assert!(!Arena::non_resident(arena, r));
                    assert!(Arena::non_resident_spans(arena, r).is_empty());
                }
                assert_eq!((Arena::save_hole_at(arena, a), Arena::gpu_image_from(arena, a)), (None, None));
            }
        }
        // Another answer of the arena is not touched: the range check and the write table still answer from the host and the book.
        assert!(!Arena::gpu_written(&*r0.arena, GuestRange { base: BASE, len: 4 }));
        assert!(Arena::locate(&*r0.arena, GuestRange { base: BASE, len: 4 }).is_ok());
    }

    /// The host a worker's reader and the arena use: the installed one, or the process's own when none is installed.
    #[test]
    fn live_the_installed_host_is_the_one_asked_and_none_installed_is_the_games() {
        use super::super::lr::host::{ReplayHost, testing};
        // (The process-wide slot is not touched: `host()` reads it through this one function.)
        let game = host_or_live(None);
        assert!(!game.valid(0, 1) && game.valid(crate::mem::GUEST_BASE, 1), "LiveHost's own range");
        assert_eq!((game.save_hole(GuestRange { base: 0x6100_0000, len: 4 }), game.gpu_image_from(0)), (None, None));
        let (save, dir) = testing::save_with("lrrhost-installed", testing::HOLE_LINES, true);
        let installed: Arc<dyn Host> = Arc::new(ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap());
        let got = host_or_live(Some(&installed));
        assert!(Arc::ptr_eq(&got, &installed));
        assert_eq!(got.gpu_image_from(0), Some(0x6000_0000));
        assert!(got.valid(0, 1), "the installed host's own range");
        drop((got, installed, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn seed_with(base: &RegSeed) -> RegSeed {
        let mut s = base.clone();
        s.ctx[3] = 0xC0DE;
        s.sh[2] = 0x5151;
        s.uc[1] = 0xABCD;
        s.index_base = 0x4_0001_0000;
        s.index_count = 36;
        s.num_instances = 5;
        s.draw_indirect_base = 0x4_0002_0000;
        s.dispatch_indirect_base = 0x4_0003_0000;
        s
    }

    /// A start seed reaches the reader of its own queue once and every field of it is the reader's state; no seed, or one for another queue,
    /// leaves the reader as `Reader::new` made it (the boot path).
    #[test]
    fn live_a_start_seed_reaches_the_reader_of_its_queue_and_none_set_changes_nothing() {
        let fresh = |queue: u32| Reader::new("seed-test", queue, queue != crate::gpu::GFX, Arc::new(SparseHost::new()), Default::default());
        let plain = fresh(crate::gpu::GFX).state();
        let want = seed_with(&plain);
        assert_ne!(want, plain);
        // None set (the game): nothing changes, whichever the queue.
        let mut a = fresh(crate::gpu::GFX);
        assert!(!seed_from(None, &mut a, crate::gpu::GFX));
        assert_eq!(a.state(), plain);
        // A set that has no entry for this queue: nothing changes.
        let seeds = vec![(1u32, want.clone())];
        let mut b = fresh(crate::gpu::GFX);
        assert!(!seed_from(Some(&seeds), &mut b, crate::gpu::GFX));
        assert_eq!(b.state(), plain);
        // The entry of the reader's queue, and only that queue's, is applied.
        let mut c = fresh(1);
        let other = fresh(1).state();
        assert!(seed_from(Some(&seeds), &mut c, 1));
        assert_eq!(c.state(), want);
        assert_ne!(c.state(), other);
        assert_eq!(c.reg(super::super::regs::Space::Ctx, 3), 0xC0DE);
        // An empty set is no seed.
        let mut d = fresh(1);
        assert!(!seed_from(Some(&[]), &mut d, 1));
        assert_eq!(d.state(), other);
        // Through the process-wide slot the workers read (set once, before a worker starts): the first set stays, a second is refused.
        assert!(START_SEEDS.get().is_none(), "no other test sets the slot");
        assert!(set_start_seeds(seeds.clone()));
        assert!(!set_start_seeds(vec![(crate::gpu::GFX, plain.clone())]));
        let mut e = fresh(1);
        assert!(seed_start(&mut e, 1));
        assert_eq!(e.state(), want);
        let mut f = fresh(2);
        assert!(!seed_start(&mut f, 2));
        assert_eq!(f.state(), fresh(2).state());
    }

    fn fake_rings(n: usize) -> (Arc<LiveRings>, Vec<Arc<Mutex<Vec<u8>>>>) {
        use super::super::live_ring::{RingMem, tests_support::FakeRing};
        let rings: Vec<FakeRing> = (0..n as u64).map(|i| FakeRing::new(0x100_0000 * (i + 1))).collect();
        let mems = rings.iter().map(|r| r.mem()).collect();
        (Arc::new(LiveRings::new(rings.into_iter().map(|r| Box::new(r) as Box<dyn RingMem>).collect()).unwrap()), mems)
    }

    #[test]
    fn live_a_draw_that_needs_the_resolver_gets_the_ring_the_gates_the_notes_and_the_run_table() {
        let regs = Regs::new();
        SEEN.with(|s| s.borrow_mut().clear());
        // Without rings (the engine as it was): no ring, no gate, no notes, and the table the windows have.
        let r = Rig::build_over(true, true, Box::new(NoImages), Arc::new(RunWindow));
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        assert_eq!(SEEN.with(|s| s.borrow().clone()), vec![(0, 0, false, Some(1))]);
        // With rings: the current ring's address, a block of its gates (a draw takes two), its notes.
        let (rings, _) = fake_rings(3);
        r.queue.shared.set_rings(rings.clone());
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 2));
        let seen = SEEN.with(|s| s.borrow().clone());
        assert_eq!(seen[1], (0x100_0000, 0x100_0000 + 0x1000, true, Some(1)), "{seen:?}");
        // The flip turns the ring: the next draw records with the next one.
        r.queue.shared.end_epoch(&r.spine);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 3));
        let seen = SEEN.with(|s| s.borrow().clone());
        assert_eq!(seen[2].0, 0x200_0000, "{seen:?}");
        assert_eq!(rings.current().addr, 0x200_0000);
    }

    #[test]
    fn live_the_flips_read_the_ring_of_a_completed_epoch_and_give_it_back() {
        let (rings, mems) = fake_rings(3);
        let r = Rig::new(true);
        r.queue.shared.set_rings(rings.clone());
        // A refusal of the resolver in the first ring (the one current in epoch 0).
        {
            let mut m = mems[0].lock();
            m[0..4].copy_from_slice(&1u32.to_le_bytes());
            let mut e = vec![0u8; 32];
            e[0..4].copy_from_slice(&9u32.to_le_bytes());
            e[4..8].copy_from_slice(&super::super::ring::CODE_DESC_GPU_UNMAPPED.to_le_bytes());
            e[8..16].copy_from_slice(&0x4_0000_1000u64.to_le_bytes());
            e[16..20].copy_from_slice(&(crate::gpu::GFX).to_le_bytes());
            m.extend(e);
        }
        // The first flip ends epoch 0 (nothing is complete yet: epoch 1 has not ended), the second completes it.
        let base = count::snapshot();
        r.queue.shared.end_epoch(&r.spine);
        assert!(rings.row().contains("drained=0"), "{}", rings.row());
        assert_eq!(count::snapshot().since(&base), count::Snapshot::default(), "nothing drained: nothing counted");
        r.queue.shared.end_epoch(&r.spine);
        assert!(rings.row().contains("rotations=2 drained=1 entries=1 holes=1"), "{}", rings.row());
        // The ring's hole is in the census count by its name, once.
        let d = count::snapshot().since(&base);
        assert_eq!(d.holes.iter().map(|(n, c)| (*n, *c)).collect::<Vec<_>>(), vec![("desc_gpu_unmapped", 1)]);
        assert_eq!(mems[0].lock().len(), 16, "the ring was recycled");
    }

    #[test]
    fn live_a_stop_names_the_root_of_an_unknown_writers_chain_and_its_own_cause() {
        let r = Rig::new(true);
        let hooks = Hooks::new(r.spine.clone(), r.arena.clone());
        let stamp = r.spine.next_rseq();
        r.arena.words.raise(r.slot, stamp);
        let rf = Refused { slot: r.slot, queue: u32::MAX, seq: 16516, packet: 16516, program: 0, name: "desc_gpu_resolver_no_ring", detail: None, id: 1, addr: 0x1016b006b4, flip: 12, writer: None, would: Some((0x115d100000, 0x115d100000 + 0x1560000)), ranges: 2, cause: Some("target_msaa_extent") };
        r.queue.shared.ring.lock().put(stamp, rf);
        let w = hooks.wait_for_writers(BASE + 0x1000, 0x40);
        let line = stop_line(0x909970, BASE + 0x1000, 0x1008, &w, &r.queue.shared.ring.lock(), 12);
        assert!(line.contains("root q4294967295 #16516 program none desc_gpu_resolver_no_ring (after 0 steps) cause target_msaa_extent chain "), "{line}");
        assert!(!line.contains("root unknown"), "{line}");
    }
    // ---- lvimgcmd: the image store is told the command and the queue of the call, and CP and unknown writes void its fill proofs ----

    /// A store that records the calls the lvimgcmd rules make (its own log: `RecStore`'s counts are other tests').
    #[derive(Default)]
    struct CmdStore {
        log: Arc<Mutex<Vec<String>>>,
    }

    impl ImageStore for CmdStore {
        fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
            self.log.lock().push(format!("texture {:#x} {write}", t[0]));
            Ok(Surface { base: u64::from(t[0]), image: vk::Image::null(), view: vk::ImageView::null(), format: vk::Format::UNDEFINED, extent: vk::Extent3D::default(), aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR })
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
        fn live_caller(&mut self, slot: usize) {
            self.log.lock().push(format!("live_caller {slot}"));
        }
        fn set_command(&mut self, seq: u64) {
            self.log.lock().push(format!("set_command {}", if seq == Unrun::NO_CMD { "none".to_string() } else { seq.to_string() }));
        }
        fn mark_written(&mut self, base: u64) {
            self.log.lock().push(format!("mark_written {base:#x}"));
        }
        fn mark_written_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
            self.log.lock().push(format!("mark_written_levels {base:#x} {lo} {hi} {layers:?}"));
        }
        fn mark_written_layers(&mut self, base: u64, layers: (u32, u32)) {
            self.log.lock().push(format!("mark_written_layers {base:#x} {layers:?}"));
        }
        fn memory_filled(&mut self, _io: &mut Io<'_>, r: GuestRange, byte: u8) {
            self.log.lock().push(format!("memory_filled {:#x} {:#x} {byte:#x}", r.base, r.len));
        }
        fn memory_written(&mut self, r: GuestRange) {
            self.log.lock().push(format!("memory_written {:#x} {:#x}", r.base, r.len));
        }
        fn memory_write_unknown(&mut self) {
            self.log.lock().push("memory_write_unknown".to_string());
        }
        fn memory_write_unknown_reach(&mut self, reach: &super::super::issue::arena::RangeSet) {
            self.log.lock().push(format!("memory_write_unknown_reach {:?}", reach.spans().collect::<Vec<_>>()));
        }
    }

    fn cmd_rig() -> (Rig, Arc<Mutex<Vec<String>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        (Rig::with_images(true, Box::new(CmdStore { log: log.clone() })), log)
    }

    fn io_over<'a>(arena: &'a super::super::issue::seam::fakes::OneRun, rec: &'a mut super::super::issue::seam::fakes::NoteRecorder, holes: &'a mut super::super::issue::seam::fakes::HoleList) -> Io<'a> {
        Io { arena, rec, holes }
    }

    fn one_run() -> super::super::issue::seam::fakes::OneRun {
        super::super::issue::seam::fakes::OneRun { base: 0x1000, bytes: vec![0; 16], save_holes: Vec::new() }
    }

    #[test]
    fn live_lvimgcmd_every_write_booking_names_the_callers_slot_and_command_even_after_another_queue_fetched() {
        let (r, log) = cmd_rig();
        let sh = r.queue.shared.clone();
        let (arena, mut rec, mut holes) = (one_run(), super::super::issue::seam::fakes::NoteRecorder::default(), super::super::issue::seam::fakes::HoleList::default());
        let (mut a, mut b) = (LockedImages::new(sh.clone(), 0), LockedImages::new(sh.clone(), 1));
        a.set_command(10);
        b.set_command(20);
        a.texture(&mut io_over(&arena, &mut rec, &mut holes), &[0x40, 0, 0, 0, 0, 0, 0, 0], true).unwrap();
        // Another queue fetches between the calls of the first queue's call: the store's slot and command are now the other queue's.
        b.texture(&mut io_over(&arena, &mut rec, &mut holes), &[0x80, 0, 0, 0, 0, 0, 0, 0], true).unwrap();
        log.lock().clear();
        a.mark_written(BASE);
        a.mark_written_levels(BASE + 0x100, 1, 2, (0, 3));
        a.mark_written_layers(BASE + 0x200, (1, 2));
        a.memory_filled(&mut io_over(&arena, &mut rec, &mut holes), GuestRange { base: BASE + 0x300, len: 0x40 }, 0xcc);
        a.mark_written_cover(BASE + 0x400, 0, 0, (0, 1), super::super::images::Must::Whole);
        let want = |what: String| vec!["live_caller 0".to_string(), "set_command 10".to_string(), what];
        let got = log.lock().clone();
        let expect: Vec<String> = [
            format!("mark_written {BASE:#x}"),
            format!("mark_written_levels {:#x} 1 2 (0, 3)", BASE + 0x100),
            format!("mark_written_layers {:#x} (1, 2)", BASE + 0x200),
            format!("memory_filled {:#x} 0x40 0xcc", BASE + 0x300),
        ]
        .into_iter()
        .flat_map(want)
        .collect();
        assert_eq!(got[..expect.len()], expect[..], "each booking is preceded by the caller's slot and command: {got:?}");
        // The other queue's booking carries its own.
        log.lock().clear();
        b.mark_written(BASE + 0x500);
        assert_eq!(*log.lock(), vec!["live_caller 1".to_string(), "set_command 20".to_string(), format!("mark_written {:#x}", BASE + 0x500)]);
        // The call ended: outside one the store is told no command.
        a.finish();
        log.lock().clear();
        a.mark_written(BASE);
        assert_eq!(log.lock()[1], "set_command none");
    }

    /// A draw lane that books a write through the call's image store (as a recorded draw does).
    struct WritingLane;

    impl DrawSkip for WritingLane {
        fn skip(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
            Verdict::Skip(name)
        }
        fn runs(&self) -> bool {
            true
        }
        fn run(&mut self, _at: &At, _c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
            cx.images.mark_written(BASE + 0x40);
            Verdict::Done
        }
    }

    #[test]
    fn live_lvimgcmd_the_draw_hook_gives_the_store_the_commands_key_and_queue_and_two_commands_get_two_keys() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let r = Rig::with_lane(Box::new(CmdStore { log: log.clone() }), Box::new(WritingLane));
        let regs = Regs::new();
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 6));
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 7));
        let key = |seq: u64| At { queue: crate::gpu::GFX, submit: 1, packet: 0x2000, seq }.cmd();
        let slot = r.slot;
        let mut want = Vec::new();
        for seq in [6, 7] {
            want.extend([format!("live_caller {slot}"), format!("set_command {}", key(seq)), format!("mark_written {:#x}", BASE + 0x40)]);
        }
        assert_eq!(*log.lock(), want, "the key is the command's queue and packet number (At::cmd), as the replay's walk gives it");
        assert_ne!(key(6), key(7));
        // A command of another queue with the same packet number is another key (the packet number is the queue's own).
        assert_ne!(key(6), At { queue: 7, submit: 1, packet: 0x2000, seq: 6 }.cmd());
        // Must change nothing: a draw that wrote nothing unknown and no CP write voids no fill proof.
        assert!(!log.lock().iter().any(|l| l == "memory_write_unknown" || l.starts_with("memory_written")), "{:?}", log.lock());
    }

    #[test]
    fn live_lvimgcmd_a_refused_command_with_unknown_writes_voids_the_fill_proofs_and_one_that_wrote_nothing_unknown_does_not() {
        let (r, log) = cmd_rig();
        let at = At { queue: crate::gpu::GFX, submit: 3, packet: 0x500, seq: 7 };
        let d = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        // No program in the store (NoSlots, NoShaders): the dispatch is refused by name and may have written anywhere.
        let v = r.dispatch.lock().dispatch(&at, &d, 0xd07cc984c3426d63, &Regs::new());
        assert!(matches!(v, Verdict::Skip(_)), "{v:?}");
        assert_eq!(log.lock().iter().filter(|l| *l == "memory_write_unknown").count(), 1, "{:?}", log.lock());
        // The call's own delta, form by form: no unknown writer and no device-ranged write is nothing for the store.
        log.lock().clear();
        let mut images = LockedImages::new(r.queue.shared.clone(), r.slot);
        images.void_unknown(&Unrun { cmd: 1, ..Unrun::default() });
        assert!(log.lock().is_empty(), "a command with only bounded writes (the book's ranges) leaves the proofs to its own notes: {:?}", log.lock());
        let mut bounded = Unrun { cmd: 1, ..Unrun::default() };
        bounded.note(GuestRange { base: BASE, len: 0x40 });
        images.void_unknown(&bounded);
        assert!(log.lock().is_empty(), "{:?}", log.lock());
        let mut unknown = Unrun { cmd: 1, ..Unrun::default() };
        unknown.raise("some_cause");
        images.void_unknown(&unknown);
        assert_eq!(*log.lock(), vec!["memory_write_unknown".to_string()]);
        log.lock().clear();
        // fixlive5b: every unknown cause of the call with a bounded reach tells the store where; one unbounded cause makes it the old unknown writer.
        let mut reach = Unrun { cmd: 1, ..Unrun::default() };
        reach.raise_with("bounded_cause", true);
        reach.note_reach(BASE, BASE + 0x40);
        images.void_unknown(&reach);
        assert_eq!(*log.lock(), vec![format!("memory_write_unknown_reach {:?}", vec![(BASE, BASE + 0x40)])]);
        log.lock().clear();
        reach.raise("unbounded_cause");
        images.void_unknown(&reach);
        assert_eq!(*log.lock(), vec!["memory_write_unknown".to_string()]);
        log.lock().clear();
        images.void_unknown(&Unrun { cmd: 1, ranged: 1, ..Unrun::default() });
        assert_eq!(*log.lock(), vec!["memory_write_unknown".to_string()], "a write only the device knows the extent of");
        // A skipped dispatch (the reader's `skipped`) is the same call.
        log.lock().clear();
        r.dispatch.lock().skipped(&at, Some(0x1234), &Regs::new(), "test_skipped");
        let n = log.lock().iter().filter(|l| *l == "memory_write_unknown").count();
        assert!(n <= 1, "{:?}", log.lock());
    }

    #[test]
    fn live_lvimgcmd_a_cp_write_voids_the_fill_proofs_over_its_range_for_every_cp_form() {
        let (r, log) = cmd_rig();
        let a = BASE + 0x6000;
        // stream_words: one void per run of adjacent words (two runs here), taken in one go, before the write is recorded.
        r.queue.stream_words(&[(a, 1), (a + 4, 2), (a + 0x100, 3)], None).unwrap();
        assert_eq!(*log.lock(), vec![format!("memory_written {a:#x} 0x8"), format!("memory_written {:#x} 0x4", a + 0x100)]);
        // cpu_words, with and without a stream write.
        log.lock().clear();
        r.queue.cpu_words(&[(a + 0x200, 9)], 1, false).unwrap();
        r.queue.cpu_words(&[(a + 0x300, 9), (a + 0x304, 9)], 1, true).unwrap();
        assert_eq!(*log.lock(), vec![format!("memory_written {:#x} 0x4", a + 0x200), format!("memory_written {:#x} 0x8", a + 0x300)]);
        // copy: the destination, not the source.
        log.lock().clear();
        r.queue.copy(a + 0x1000, a + 0x40, 0x20).unwrap();
        assert_eq!(*log.lock(), vec![format!("memory_written {:#x} 0x20", a + 0x1000)]);
        // fill.
        log.lock().clear();
        r.queue.fill(a + 0x2000, 0, 0x40).unwrap();
        assert_eq!(*log.lock(), vec![format!("memory_written {:#x} 0x40", a + 0x2000)]);
        // Must change nothing: no words, nothing voided (and the image store is not taken).
        log.lock().clear();
        r.queue.stream_words(&[], None).unwrap();
        r.queue.cpu_words(&[], 1, true).unwrap();
        assert!(log.lock().is_empty(), "{:?}", log.lock());
    }

    #[test]
    fn live_lvimgcmd_a_cp_write_that_is_refused_still_voids_the_proofs_over_its_range() {
        let (r, log) = cmd_rig();
        // A range that wraps the address space has no place in the arena (`arena_gap`): the stream cannot record the write (named); the
        // game's memory is written all the same.
        let far = u64::MAX - 3;
        let s = r.queue.stream_words(&[(far, 5)], None).unwrap();
        assert_eq!(s.recorded, 0);
        assert!(s.refused.is_some());
        assert_eq!(*log.lock(), vec![format!("memory_written {far:#x} 0x4")]);
    }

    // ---- the census counts (`lr::count`): every hole by name, every draw and dispatch by verdict ----

    #[test]
    fn live_count_a_consumer_hole_a_ring_hole_and_a_cp_hole_are_counted_by_name_and_none_is_lost_past_the_line_cap() {
        let base = count::snapshot();
        // (A call that names nothing counts nothing: must change nothing.)
        let log = Arc::new(Mutex::new(HoleLog::default()));
        drop(LiveHoles::new(log.clone()));
        assert_eq!(count::snapshot().since(&base), count::Snapshot::default());
        // A consumer's holes: more than the line cap of the process, all counted; the queue's own log keeps its count as before.
        let mut h = LiveHoles::new(log.clone());
        for _ in 0..HOLE_LINES_MAX + 20 {
            h.hole(Hole::new("rcount_test_consumer_hole", 0x1000));
        }
        h.hole(Hole::new("rcount_test_other_hole", 0x2000));
        assert!(HOLE_LINES.load(Ordering::Relaxed) > HOLE_LINES_MAX, "the line cap was passed");
        // A ring hole (the refusal ring's drain).
        note_ring_hole(&Hole::new("rcount_test_ring_hole", 0x3000));
        note_ring_hole(&Hole::new("rcount_test_ring_hole", 0x3000));
        // A hole a CP operation names straight into the queue's log.
        log.lock().note("rcount_test_cp_hole", 3);
        let d = count::snapshot().since(&base);
        let got: Vec<(&str, u64)> = d.holes.iter().map(|(n, c)| (*n, *c)).collect();
        assert_eq!(got, vec![("rcount_test_consumer_hole", HOLE_LINES_MAX + 20), ("rcount_test_cp_hole", 3), ("rcount_test_other_hole", 1), ("rcount_test_ring_hole", 2)]);
        // The queue's log holds what it held before this piece: the consumer's and the CP's holes by name, not the ring's.
        let taken = log.lock().take();
        assert_eq!(taken.get("rcount_test_consumer_hole"), Some(&(HOLE_LINES_MAX + 20)));
        assert_eq!(taken.get("rcount_test_cp_hole"), Some(&3));
        assert!(!taken.contains_key("rcount_test_ring_hole"));
        // Taking the log counts nothing again.
        assert_eq!(count::snapshot().since(&base), d);
    }

    #[test]
    fn live_count_a_dispatch_run_and_a_dispatch_skip_count_in_their_verdict() {
        let base = count::snapshot();
        count_dispatch(&Verdict::Done);
        count_dispatch(&Verdict::Done);
        count_dispatch(&Verdict::Skip("rcount_test"));
        count_dispatch(&Verdict::SkipDetail("rcount_test", 7));
        let d = count::snapshot().since(&base);
        assert_eq!((d.dispatches_clean, d.dispatches_refused, d.draws_clean, d.draws_refused), (2, 2, 0, 0));
        // The sink's own refusals: no program in the store (a Skip verdict), and a dispatch the book skipped before the sink.
        let r = Rig::new(true);
        let at = At { queue: crate::gpu::GFX, submit: 3, packet: 0x500, seq: 7 };
        let dp = DispatchPacket { groups: Some([1, 1, 1]), indirect: None, initiator: crate::gpu::native_frame::compute::INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        let base = count::snapshot();
        let v = r.dispatch.lock().dispatch(&at, &dp, 0xd07cc984c3426d63, &Regs::new());
        assert!(matches!(v, Verdict::Skip(_)), "{v:?}");
        let d = count::snapshot().since(&base);
        assert_eq!((d.dispatches_clean, d.dispatches_refused), (0, 1));
        r.dispatch.lock().skipped(&at, Some(0x4000), &Regs::new(), "rcount_test_pgm");
        let d = count::snapshot().since(&base);
        assert_eq!((d.dispatches_clean, d.dispatches_refused, d.draws_clean, d.draws_refused), (0, 2, 0, 0));
    }

    /// A draw lane that runs every draw to its end.
    struct DoneDraw;

    impl DrawSkip for DoneDraw {
        fn skip(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
            Verdict::Skip(name)
        }
        fn runs(&self) -> bool {
            true
        }
        fn run(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>) -> Verdict {
            Verdict::Done
        }
    }

    #[test]
    fn live_count_a_draw_that_ran_and_a_draw_that_was_skipped_or_had_no_lane_count_in_their_verdict() {
        let regs = Regs::new();
        let base = count::snapshot();
        // A lane that does not run draws, and a lane whose run is refused: refused draws.
        let r = Rig::new(true);
        r.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        let r2 = Rig::with(true, true);
        r2.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 1));
        let d = count::snapshot().since(&base);
        assert_eq!((d.draws_clean, d.draws_refused, d.dispatches_clean, d.dispatches_refused), (0, 2, 0, 0));
        // A lane that runs the draw: a clean draw, and the draw status counter agrees.
        *r2.draws.lock().draw.lock() = Some(SendDraw(Box::new(DoneDraw)));
        let done = DRAWS_DONE.load(Ordering::Relaxed);
        r2.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 2));
        r2.draws.lock().command(&command_ctx(&regs, crate::gpu::GFX, 3));
        let d = count::snapshot().since(&base);
        assert_eq!((d.draws_clean, d.draws_refused), (2, 2));
        assert!(DRAWS_DONE.load(Ordering::Relaxed) >= done + 2);
        // Another queue's draw is refused by name (`draw_not_on_graphics_queue`): the lane never runs it.
        let slot2 = r2.spine.attach(7, "acb").unwrap();
        let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
        let (_q, _d, mut other) = queue_parts(r2.queue.shared.clone(), r2.spine.clone(), slot2, false, Arc::new(NoSlots), Box::new(LogOps(r2.log.clone(), r2.fake.clone())), Box::new(ring));
        other.command(&command_ctx(&regs, 7, 4));
        let d = count::snapshot().since(&base);
        assert_eq!((d.draws_clean, d.draws_refused), (2, 3));
        // No draw lane could be made: the draw is not run, and it is a refused draw (its hole is counted by name).
        let make: DrawMaker = Box::new(|| Err("rcount test: no lane".to_string()));
        let shared = LiveShared::new(r2.arena.clone(), Arc::new(NoShaders), Box::new(NoImages), None, make);
        let slot3 = r2.spine.attach(9, "acb2").unwrap();
        let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
        let (_q, _d, mut nolane) = queue_parts(shared, r2.spine.clone(), slot3, true, Arc::new(NoSlots), Box::new(LogOps(r2.log.clone(), r2.fake.clone())), Box::new(ring));
        nolane.command(&command_ctx(&regs, 9, 5));
        let d = count::snapshot().since(&base);
        assert_eq!((d.draws_clean, d.draws_refused), (2, 4));
        assert_eq!(d.holes.get(name::LIVE_DRAW_LANE_UNAVAILABLE), Some(&1));
    }

    #[test]
    fn live_count_the_readers_own_stops_are_counted_once_at_the_submission_end_and_the_consumers_holes_are_not_counted_twice() {
        use super::super::Skips;
        let r = Rig::new(true);
        let base = count::snapshot();
        let mut skips = Skips::default();
        // Nothing noted: nothing counted (must change nothing).
        r.queue.end_submission(&mut skips);
        assert_eq!(count::snapshot().since(&base), count::Snapshot::default());
        // The reader stopped twice by one name, once by another with a detail; a consumer named a hole in the same submission.
        skips.note("rcount_test_stop_a");
        skips.note_detail("rcount_test_stop_b", 5);
        skips.note_detail("rcount_test_stop_b", 5);
        LiveHoles::new(r.queue.holes.clone()).hole(Hole::new("rcount_test_cons_hole", 0x10));
        r.queue.end_submission(&mut skips);
        let d = count::snapshot().since(&base);
        let got: Vec<(&str, u64)> = d.holes.iter().map(|(n, c)| (*n, *c)).collect();
        assert_eq!(got, vec![("rcount_test_cons_hole", 1), ("rcount_test_stop_a", 1), ("rcount_test_stop_b5", 2)], "the hole once, the stops once each");
        assert_eq!(skips.count("rcount_test_cons_hole"), 1, "the reader's refusals still hold the consumer's hole as before");
        // A later submission with nothing new counts nothing; one new stop counts only itself.
        r.queue.end_submission(&mut skips);
        assert_eq!(count::snapshot().since(&base), d);
        skips.note("rcount_test_stop_a");
        r.queue.end_submission(&mut skips);
        let d2 = count::snapshot().since(&base);
        assert_eq!(d2.holes.get("rcount_test_stop_a"), Some(&2));
        assert_eq!((d2.holes.get("rcount_test_stop_b5"), d2.holes.get("rcount_test_cons_hole")), (Some(&2), Some(&1)));
    }

    // ---- what the engine tells the game side (piece rcarry)

    /// An image store that holds the given guest ranges `(start, bytes)`; its other answers are `NoImages`'.
    struct HeldImages(Vec<(u64, u64)>);

    impl ImageStore for HeldImages {
        fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _w: bool) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn color_target(&mut self, _io: &mut Io<'_>, _r: &Regs, _s: u32) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn depth_target(&mut self, _io: &mut Io<'_>, _r: &Regs) -> Result<Surface, &'static str> {
            Err("image_unresolved")
        }
        fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
            Err("sampler_unresolved")
        }
        fn written(&self, _base: u64) -> Option<Surface> {
            None
        }
        fn held_ranges(&self) -> Vec<(u64, u64)> {
            self.0.clone()
        }
    }

    /// Recorded writes reach the host as ranges: a surface-less buffer write as its range, CP words as the runs they make (words that touch are one
    /// range, any order), a write through a descriptor no command named as a write of unknown extent. Must change nothing: with a host that wants
    /// nothing (the game's, a plain one) the same calls tell it nothing and the arena answers as before.
    #[test]
    fn live_recorded_writes_are_told_to_the_host_as_ranges_and_unknown_writes() {
        let r = Rig::new(true);
        // The host wants nothing (the default): nothing is kept.
        r.arena.note_gpu_write(&r.buf(BASE + 0x1000, 0x40), r.slot, 1, 0);
        r.arena.note_cp_words(&[(BASE + 0x1100, 1)], r.slot, 1);
        let (slot2, mut rec2) = second_queue(&r);
        rec2.write_unbounded(true);
        assert_eq!(r.host.take_told(), (Vec::new(), 0));
        assert!(Arena::gpu_written(&*r.arena, GuestRange { base: BASE + 0x1000, len: 4 }), "the arena's own answers are as before");
        // The host keeps what it is told.
        r.host.keep_told(true);
        r.arena.note_gpu_write(&r.buf(BASE + 0x2000, 0x40), r.slot, 2, 0);
        assert_eq!(r.host.take_told(), (vec![(BASE + 0x2000, BASE + 0x2040)], 0));
        r.arena.note_cp_words(&[(BASE + 0x3001, 1), (BASE + 0x3004, 2), (BASE + 0x3008, 3), (BASE + 0x3100, 4), (BASE + 0x30fc, 5)], r.slot, 3);
        assert_eq!(r.host.take_told(), (vec![(BASE + 0x3000, BASE + 0x300c), (BASE + 0x3100, BASE + 0x3104), (BASE + 0x30fc, BASE + 0x3100)], 0));
        r.arena.note_cp_words(&[], r.slot, 4);
        assert_eq!(r.host.take_told(), (Vec::new(), 0), "no word, no call");
        rec2.write_unbounded(true);
        assert_eq!(r.host.take_told(), (Vec::new(), 1));
        let _ = slot2;
    }

    /// What a booked command tells the host: the ranges and images a skipped command would have written, one unknown write for an unknown writer or a
    /// command that wrote memory the CPU cannot bound, and the guest memory of each surface it recorded work into (a surface no store holds is a
    /// write of unknown extent). A host that wants nothing is told nothing, and no store lock is taken for it.
    #[test]
    fn live_a_booked_command_tells_the_host_its_ranges_images_unknown_writes_and_surfaces() {
        let r = Rig::with_images(true, Box::new(HeldImages(vec![(BASE + 0x8000, 0x3000)])));
        let sh = r.queue.shared.clone();
        let mut delta = Unrun { cmd: 3, ..Unrun::default() };
        delta.note(GuestRange { base: BASE + 0x2000, len: 0x40 });
        delta.note(GuestRange { base: BASE + 0x2040, len: 0x40 });
        delta.note_image(GuestRange { base: BASE + 0x6000, len: 0x1000 });
        let (inside, edge, outside) = (Span::whole(BASE + 0x9000), Span::whole(BASE + 0xa000 + 0xfff), Span::whole(BASE + 0xb000));
        // A host that wants nothing: nothing, even with the store locked (no lock is taken).
        {
            let _held = sh.images.lock();
            sh.book_command(&[], &[inside, outside], &delta, r.slot, &r.spine, None, 0, None, "x", true);
        }
        assert_eq!(r.host.take_told(), (Vec::new(), 0));
        // A host that keeps: ranges, images, then the surfaces in order: held (its whole range), held at its last byte, not held (unknown).
        r.host.keep_told(true);
        sh.tell_host(&[inside, edge, outside], &delta);
        assert_eq!(
            r.host.take_told(),
            (vec![(BASE + 0x2000, BASE + 0x2080), (BASE + 0x6000, BASE + 0x7000), (BASE + 0x8000, BASE + 0xb000), (BASE + 0x8000, BASE + 0xb000)], 1),
            "the two buffer ranges are one; the surface past the held range is an unknown write"
        );
        // An unknown writer on the book, and a command that ran and wrote memory the CPU cannot bound.
        let mut u = Unrun { cmd: 4, ..Unrun::default() };
        u.raise("some_cause");
        sh.tell_host(&[], &u);
        assert_eq!(r.host.take_told(), (Vec::new(), 1));
        let mut b = Unrun { cmd: 5, ..Unrun::default() };
        b.device_ranged("a_store_through_a_written_descriptor");
        sh.tell_host(&[], &b);
        assert_eq!(r.host.take_told(), (Vec::new(), 1));
        // A call that wrote nothing tells nothing; booking goes on to tell through `book_command`.
        sh.tell_host(&[], &Unrun::default());
        assert_eq!(r.host.take_told(), (Vec::new(), 0));
        sh.book_command(&[], &[inside], &delta, r.slot, &r.spine, None, 0, None, "x", true);
        assert_eq!(r.host.take_told().1, 0);
        assert!(!sh.words.covers(BASE + 0x9000, 4), "the booking itself is as before: the surface is not a word-book note");
    }

    /// The installed engine's held ranges: empty when none is installed (a test process has none).
    #[test]
    fn live_held_ranges_are_empty_with_no_engine_installed() {
        if !installed() {
            assert!(held_ranges().is_empty());
        }
    }

    // ---- the CP write rules: dword alignment (cp_unaligned), the copy length and overlap refusals, and the 64 KiB update pieces ----

    /// A [`LogOps`] whose buffer update goes through [`update_pieces`], as the device's does: one logged call per piece the device is given.
    struct PieceOps(LogOps);

    impl CmdOps for PieceOps {
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.barrier_all(cb)
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.barrier_cp(cb)
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, i: vk::Image, a: vk::ImageAspectFlags, s: ImgStep) {
            self.0.image_barrier(cb, i, a, s)
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, data: &[u8]) {
            update_pieces(offset, data, |at, piece| self.0.update_buffer(cb, b, at, piece));
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, d: vk::Buffer, so: u64, d_off: u64, n: u64) {
            self.0.copy_buffer(cb, s, d, so, d_off, n)
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.fill_buffer(cb, b, offset, size, v)
        }
    }

    /// A recorder of its own on the rig's spine whose buffer updates are cut into pieces, and the log lines it adds, read with `lines_since`.
    fn piece_recorder(r: &Rig) -> SpineRecorder {
        let slot = r.spine.attach(9, "pcb").unwrap();
        SpineRecorder::new(r.spine.clone(), slot, r.arena.clone(), Box::new(PieceOps(LogOps(r.log.clone(), r.fake.clone()))), r.leaf.clone())
    }

    /// The recorded device calls of one kind ("update", "copy", "fill") since the log had `from` lines.
    fn lines_since(r: &Rig, from: usize, kind: &str) -> Vec<String> {
        r.log.lock().iter().skip(from).map(|(_, w)| w.clone()).filter(|w| w.starts_with(kind)).collect()
    }

    #[test]
    fn live_cp_write_not_on_a_dword_names_cp_unaligned_and_records_nothing() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        let mut rec = r.queue.rec.lock();
        // vkCmdUpdateBuffer: "dstOffset must be a multiple of 4": the window offset is a + 2 - BASE.
        assert_eq!(rec.cp_write(r.buf(a + 2, 4), &[1]), Err("cp_unaligned"));
        // "dataSize must be a multiple of 4": the range is 6 bytes, the words are 4 bytes.
        assert_eq!(rec.cp_write(r.buf(a, 6), &[1]), Err("cp_unaligned"));
        // The range is not the words' size (8 bytes for two words, 4 for one) although both are dword multiples.
        assert_eq!(rec.cp_write(r.buf(a, 4), &[1, 2]), Err("cp_unaligned"));
        assert_eq!(rec.cp_write(r.buf(a, 8), &[1]), Err("cp_unaligned"));
        assert_eq!(rec.cp_write(r.buf(a + 1, 8), &[1, 2]), Err("cp_unaligned"));
        drop(rec);
        assert_eq!(r.log.lock().len(), before, "a refused write recorded no barrier and no update");
    }

    #[test]
    fn live_cp_write_on_a_dword_records_one_update_and_no_words_records_nothing() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        // Must change nothing: an aligned 16-byte write is one update of 16 bytes at its own offset.
        r.queue.rec.lock().cp_write(r.buf(a, 16), &[1, 2, 3, 4]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 16", a - BASE)]);
        // No words: Ok and not a call, whatever the range.
        let before = r.log.lock().len();
        r.queue.rec.lock().cp_write(r.buf(a + 2, 6), &[]).unwrap();
        assert!(lines_since(&r, before, "update").is_empty());
    }

    #[test]
    fn live_cp_write_over_64_kib_goes_in_64_kib_update_pieces() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let mut rec = piece_recorder(&r);
        // vkCmdUpdateBuffer: "dataSize must be less than or equal to 65536": 70000 bytes are 65536 + 4464, the second at 65536 further on.
        let before = r.log.lock().len();
        rec.cp_write(r.buf(a, 70000), &vec![0xA5A5_A5A5u32; 17500]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 65536", a - BASE), format!("update {:#x} 4464", a - BASE + 65536)]);
        // Exactly 64 KiB is one piece, 64 KiB + 4 bytes is two, 16 bytes is one.
        let before = r.log.lock().len();
        rec.cp_write(r.buf(a, 65536), &vec![1u32; 16384]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 65536", a - BASE)]);
        let before = r.log.lock().len();
        rec.cp_write(r.buf(a, 65540), &vec![1u32; 16385]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 65536", a - BASE), format!("update {:#x} 4", a - BASE + 65536)]);
        let before = r.log.lock().len();
        rec.cp_write(r.buf(a, 16), &[1, 2, 3, 4]).unwrap();
        assert_eq!(lines_since(&r, before, "update"), vec![format!("update {:#x} 16", a - BASE)]);
    }

    #[test]
    fn update_pieces_cuts_at_64_kib_at_each_pieces_own_offset() {
        let data = vec![7u8; 65536 * 2 + 8];
        let mut got = Vec::new();
        update_pieces(0x40, &data, |at, piece| got.push((at, piece.len())));
        assert_eq!(got, vec![(0x40, 65536), (0x40 + 65536, 65536), (0x40 + 2 * 65536, 8)]);
        let mut none = 0;
        update_pieces(0x40, &[], |_, _| none += 1);
        assert_eq!(none, 0, "no data, no call");
    }

    #[test]
    fn live_cp_copy_not_on_a_dword_names_cp_unaligned_and_records_nothing() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        let mut rec = r.queue.rec.lock();
        assert_eq!(rec.cp_copy(r.buf(a + 2, 0x40), r.buf(a + 0x2000, 0x40)), Err("cp_unaligned"), "source offset 2");
        assert_eq!(rec.cp_copy(r.buf(a, 0x40), r.buf(a + 0x2002, 0x40)), Err("cp_unaligned"), "destination offset 2");
        assert_eq!(rec.cp_copy(r.buf(a, 6), r.buf(a + 0x2000, 6)), Err("cp_unaligned"), "length 6");
        drop(rec);
        assert_eq!(r.log.lock().len(), before);
    }

    #[test]
    fn live_cp_copy_length_and_overlap_are_refused_by_name_and_a_clean_copy_records_one_call() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        let mut rec = r.queue.rec.lock();
        assert_eq!(rec.cp_copy(r.buf(a, 0x40), r.buf(a + 0x2000, 0x20)), Err("cp_copy_length"), "lengths differ");
        assert_eq!(rec.cp_copy(BufRef { buffer: vk::Buffer::from_raw(WIN), offset: a - BASE, len: 0 }, BufRef { buffer: vk::Buffer::from_raw(WIN), offset: a + 0x2000 - BASE, len: 0 }), Err("cp_copy_length"), "length 0");
        // Two ranges of one memory that share a byte (a copy within one buffer is a region overlap).
        assert_eq!(rec.cp_copy(r.buf(a, 0x40), r.buf(a + 0x20, 0x40)), Err("cp_copy_overlap"), "overlapping");
        assert_eq!(rec.cp_copy(r.buf(a, 0x40), r.buf(a, 0x40)), Err("cp_copy_overlap"), "the same range");
        assert!(lines_since(&r, before, "copy").is_empty(), "every refusal recorded nothing");
        // Must change nothing: touching ranges (the source ends where the destination begins) are not an overlap, and copy as one call.
        rec.cp_copy(r.buf(a, 0x40), r.buf(a + 0x40, 0x40)).unwrap();
        drop(rec);
        assert_eq!(lines_since(&r, before, "copy"), vec![format!("copy {:#x} {:#x} 64", a - BASE, a + 0x40 - BASE)]);
    }

    #[test]
    fn live_cp_fill_not_on_a_dword_names_cp_unaligned_and_a_dword_fill_records_one_call() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        let before = r.log.lock().len();
        let mut rec = r.queue.rec.lock();
        // vkCmdFillBuffer: "dstOffset must be a multiple of 4", "size must be a multiple of 4".
        assert_eq!(rec.cp_fill(r.buf(a + 2, 8), 1), Err("cp_unaligned"), "offset 2");
        assert_eq!(rec.cp_fill(r.buf(a, 6), 1), Err("cp_unaligned"), "length 6");
        assert!(lines_since(&r, before, "fill").is_empty());
        // Length 0 is Ok and not a call; an aligned fill is one call with its value.
        rec.cp_fill(BufRef { buffer: vk::Buffer::from_raw(WIN), offset: a + 2 - BASE, len: 0 }, 1).unwrap();
        assert!(lines_since(&r, before, "fill").is_empty());
        rec.cp_fill(r.buf(a + 0x100, 0x40), 0xAB).unwrap();
        drop(rec);
        assert_eq!(lines_since(&r, before, "fill"), vec![format!("fill {:#x} 64 0xab", a + 0x100 - BASE)]);
    }

    /// A [`LogOps`] that also keeps every step an image was given (the live device calls make their barriers from these, `record_step`).
    struct StepOps(LogOps, Arc<Mutex<Vec<(vk::Image, ImgStep)>>>);

    impl CmdOps for StepOps {
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.barrier_all(cb)
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.barrier_cp(cb)
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, i: vk::Image, a: vk::ImageAspectFlags, s: ImgStep) {
            self.1.lock().push((i, s));
            self.0.image_barrier(cb, i, a, s)
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, data: &[u8]) {
            self.0.update_buffer(cb, b, offset, data)
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, d: vk::Buffer, so: u64, d_off: u64, n: u64) {
            self.0.copy_buffer(cb, s, d, so, d_off, n)
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.fill_buffer(cb, b, offset, size, v)
        }
    }

    type Steps = Arc<Mutex<Vec<(vk::Image, ImgStep)>>>;

    /// A recorder of its own on the rig's spine (a queue of family `family`) whose image steps are kept.
    fn step_recorder(r: &Rig, family: u32) -> (usize, SpineRecorder, Steps) {
        let slot = r.spine.attach(family, "steps").unwrap();
        let steps: Steps = Arc::new(Mutex::new(Vec::new()));
        (slot, SpineRecorder::new(r.spine.clone(), slot, r.arena.clone(), Box::new(StepOps(LogOps(r.log.clone(), r.fake.clone()), steps.clone())), r.leaf.clone()), steps)
    }

    #[test]
    fn live_msaa_depth_preserves_old_locations_and_refuses_before_recording_in_both_orders() {
        let r = Rig::new(true);
        let (slot, mut rec, log) = step_recorder(&r, 0);
        let standard = super::super::msaa::depth_pattern(4, &super::super::msaa::Locations::Standard).unwrap();
        let custom = (4, false, [0x13; 32]);
        let range = Subresources { mip: 0, levels: 1, layer: 0, layers: 1 };
        let depth = vk::ImageAspectFlags::DEPTH;
        let both = depth | vk::ImageAspectFlags::STENCIL;
        for (n, (old, new)) in [(standard, custom), (custom, standard)].into_iter().enumerate() {
            let image = vk::Image::from_raw(510 + n as u64);
            rec.depth_image_created(image, range, true, Some(old));
            rec.image_use(image, both, Use::Depth { write: true });
            rec.cmd();
            rec.depth_image_rendered(image, range, old, both);
            let before = log.lock().len();
            assert_eq!(rec.depth_pattern_check(image, range, new, ClearEvidence::Recorded), Err(super::super::issue::barrier::PATTERN_CHANGE));
            assert_eq!(log.lock().len(), before);
            assert_eq!(rec.depth_pattern_check(image, range, old, ClearEvidence::Recorded), Ok(None));
            let clear = Initialize { range, aspects: depth };
            rec.image_initialize(image, both, clear);
            rec.cmd();
            let step = log.lock().last().unwrap().1;
            assert_eq!(step.old, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            assert_eq!(step.locations, Some(old));
            rec.depth_image_cleared(image, clear, Some(0.25));
            assert_eq!(rec.depth_pattern_check(image, range, new, ClearEvidence::Recorded), Ok(Some(0.25)));
            rec.image_use(image, both, Use::Depth { write: true });
            rec.cmd();
            assert_eq!(log.lock().last().unwrap().1.locations, Some(old));
            rec.depth_image_rendered(image, range, new, depth);
            r.spine.flush(slot).unwrap();
            assert_eq!(log.lock().last().unwrap().1.locations, Some(new));
        }
    }

    // ---- graphics side batches (`submit::side`): depth and stencil map work of a compute queue ----

    /// Ops of a compute queue: the pool's family has no GRAPHICS.
    struct ComputeOps(LogOps);

    impl CmdOps for ComputeOps {
        fn graphics_queue(&self, _slot: usize) -> bool {
            false
        }
        fn barrier_all(&self, cb: vk::CommandBuffer) {
            self.0.barrier_all(cb)
        }
        fn barrier_cp(&self, cb: vk::CommandBuffer) {
            self.0.barrier_cp(cb)
        }
        fn image_barrier(&self, cb: vk::CommandBuffer, i: vk::Image, a: vk::ImageAspectFlags, s: ImgStep) {
            self.0.image_barrier(cb, i, a, s)
        }
        fn update_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, data: &[u8]) {
            self.0.update_buffer(cb, b, offset, data)
        }
        fn copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, d: vk::Buffer, so: u64, d_off: u64, n: u64) {
            self.0.copy_buffer(cb, s, d, so, d_off, n)
        }
        fn fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, offset: u64, size: u64, v: u32) {
            self.0.fill_buffer(cb, b, offset, size, v)
        }
    }

    /// A spine with a graphics queue and a compute queue (slot 1) on a made-up device that offers side batches or not, and the compute queue's recorder.
    fn side_rig(offered: bool) -> (Arc<Fake>, Arc<Spine>, usize, Log, SpineRecorder) {
        let fake = Arc::new(Fake::default());
        fake.side.store(offered, Ordering::SeqCst);
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(fake.clone(), host.clone(), quick());
        spine.set_live();
        spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let slot = spine.attach(0x50, "acb0x50").unwrap();
        let arena = Arc::new(LiveArena::new(host, Arc::new(OneWindow), spine.clone()));
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let leaf = Arc::new(RenderLeaf::new(Box::new(|_| {})));
        let rec = SpineRecorder::new(spine.clone(), slot, arena, Box::new(ComputeOps(LogOps(log.clone(), fake.clone()))), leaf);
        (fake, spine, slot, log, rec)
    }

    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
    const STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;

    #[test]
    fn side_a_compute_recorder_records_depth_and_stencil_in_a_side_batch_inside_a_scope() {
        for aspect in [DEPTH, STENCIL, DEPTH | STENCIL] {
            let (fake, spine, slot, log, mut rec) = side_rig(true);
            // Outside a scope nothing opens: the answer is the queue's own.
            assert!(!rec.graphics_for(aspect), "{aspect:?}");
            assert!(!rec.graphics_for(vk::ImageAspectFlags::COLOR));
            rec.side_scope_begin();
            // A colour aspect never opens a side batch; the queue has no graphics.
            assert!(!rec.graphics_for(vk::ImageAspectFlags::COLOR));
            assert!(fake.sides.lock().is_empty());
            let first = rec.cmd();
            assert!(rec.graphics_for(aspect), "{aspect:?}");
            // From here the commands go into the side batch's command buffer, in a new recording.
            let image = vk::Image::from_raw(0x7100 + aspect.as_raw() as u64);
            let recording = rec.recording();
            rec.image_use(image, aspect, Use::TransferDst);
            let side_cb = rec.cmd();
            assert_ne!(side_cb, first);
            assert_eq!(rec.cmd(), side_cb);
            assert!(rec.graphics_for(vk::ImageAspectFlags::COLOR), "inside the side batch every aspect can be copied");
            assert!(recording >= 1);
            rec.side_scope_end().unwrap();
            // The side batch is queued behind the batch that held `first`, and the next command opens the batch after it.
            let sides = fake.sides.lock().clone();
            assert_eq!(sides.len(), 1, "{aspect:?}");
            assert_eq!(sides[0], (slot, 1, 1, side_cb.as_raw()));
            let next = rec.cmd();
            assert_ne!(next, side_cb);
            assert_ne!(next, first);
            // The image went to the layout the copy needs and came home inside the side batch's command buffer.
            let on_side: Vec<String> = log.lock().iter().filter(|(c, _)| *c == side_cb.as_raw()).map(|(_, w)| w.clone()).collect();
            assert_eq!(on_side.iter().filter(|l| l.as_str() == "image_barrier").count(), 2, "{on_side:?}");
            spine.flush(slot).unwrap();
            let submits: Vec<(usize, u64)> = fake.submits.lock().iter().filter(|s| s.0 == slot).map(|s| (s.0, s.1)).collect();
            assert_eq!(submits, [(slot, 1), (slot, 2)], "the batch before and the batch after the side batch");
        }
    }

    #[test]
    fn side_scopes_nest_and_close_with_the_outer_one() {
        let (fake, _spine, _slot, _log, mut rec) = side_rig(true);
        rec.side_scope_begin();
        rec.side_scope_begin();
        assert!(rec.graphics_for(DEPTH));
        let side_cb = rec.cmd();
        rec.side_scope_end().unwrap();
        assert!(fake.sides.lock().is_empty(), "the inner scope's end closes nothing");
        assert_eq!(rec.cmd(), side_cb);
        rec.side_scope_end().unwrap();
        assert_eq!(fake.sides.lock().len(), 1);
        // A scope with no depth or stencil work opens and queues nothing.
        rec.side_scope_begin();
        assert!(!rec.graphics_for(vk::ImageAspectFlags::COLOR));
        rec.side_scope_end().unwrap();
        assert_eq!(fake.sides.lock().len(), 1);
    }

    #[test]
    fn side_not_offered_leaves_the_named_refusal() {
        let (fake, _spine, _slot, _log, mut rec) = side_rig(false);
        rec.side_scope_begin();
        for aspect in [DEPTH, STENCIL, DEPTH | STENCIL] {
            assert!(!rec.graphics_for(aspect), "a device with no graphics family to send it to: the refusal stays");
        }
        rec.side_scope_end().unwrap();
        assert!(fake.sides.lock().is_empty());
    }

    #[test]
    fn side_a_graphics_queue_records_it_itself_and_opens_nothing() {
        let (fake, spine, _slot, log, _rec) = side_rig(true);
        let slot = 0;
        let host = Arc::new(SparseHost::new());
        let arena = Arc::new(LiveArena::new(host, Arc::new(OneWindow), spine.clone()));
        let leaf = Arc::new(RenderLeaf::new(Box::new(|_| {})));
        let mut rec = SpineRecorder::new(spine.clone(), slot, arena, Box::new(LogOps(log.clone(), fake.clone())), leaf);
        rec.side_scope_begin();
        for aspect in [DEPTH, STENCIL, DEPTH | STENCIL, vk::ImageAspectFlags::COLOR] {
            assert!(rec.graphics_for(aspect));
        }
        rec.side_scope_end().unwrap();
        assert!(fake.sides.lock().is_empty());
    }

    #[test]
    fn side_a_replay_style_recorder_answers_graphics_for_every_aspect() {
        // The trait's default (replay and every recorder that is not a live compute queue): `graphics_queue`, no scope, no side batch.
        struct Plain;
        impl Recorder for Plain {
            fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }
            fn buffer_use(&mut self, _b: BufRef, _u: Use) {}
            fn image_use(&mut self, _i: vk::Image, _a: vk::ImageAspectFlags, _u: Use) {}
            fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { unreachable!() }
            fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { unreachable!() }
            fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { unreachable!() }
            fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
        }
        let mut p = Plain;
        p.side_scope_begin();
        assert!(p.graphics_for(DEPTH) && p.graphics_for(STENCIL));
        assert_eq!(p.side_scope_end(), Ok(()));
    }
}
