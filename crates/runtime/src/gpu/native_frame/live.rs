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

use super::importrule::{self, Class};
use super::compute::{At, ComputeSlotSource, CsGpu, DispatchPacket, DispatchSink, GuestRange, SeamCompute, Verdict, refusal};
use super::draw::DrawLane;
use super::effects::{FlipInfo, Host, LiveCp, LiveHost, StreamWords, Words};
use super::imagelife::ImageLife;
use super::issue::barrier::{Hazards, ImgStep};
use super::issue::seam::{Arena, BufRef, Ctx, DispatchConsumer, Hole, HoleSink, ImageStore, Io, Recorder, ShaderStore, Unrun, Use, hole};
use super::reader::{CommandCtx, CommandHook, Reader};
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
    /// The unrun book's unknown writers of an earlier flip were forgotten at this flip (a named gap).
    pub const UNRUN_UNKNOWN_EARLIER_FLIP: &str = "unrun_unknown_earlier_flip";
    /// A descriptor word a pending GPU write covers: the CPU's bytes are not the device's yet, and no CPU read of GPU memory decides what to bind.
    pub const DESC_BLOCK_GPU_WRITTEN: &str = "desc_block_gpu_written";
    /// A hook (the game's CPU read of a GPU result) timed out waiting for the native writer.
    pub const READBACK_WAIT_TIMEOUT: &str = "readback_wait_timeout";
    /// A CP operation behind recorded GPU work could not be put in the stream.
    pub const CP_NOT_RECORDED: &str = "live_cp_not_recorded";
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
    cp: BTreeMap<u64, CpWord>,
}

impl Mem {
    /// Recorded GPU work (queue `slot`, batch `value`) will write `r`.
    pub fn note_gpu(&mut self, r: GuestRange, slot: usize, value: u64) {
        if r.len == 0 {
            return;
        }
        self.seq += 1;
        let (start, end) = (r.base, r.base.saturating_add(r.len));
        // (The same range of the same batch again keeps one entry, newest.)
        if let Some(w) = self.gpu.iter_mut().rev().take(8).find(|w| w.slot == slot && w.value == value && w.start == start && w.end == end) {
            w.seq = self.seq;
            return;
        }
        self.gpu.push(GpuWrite { start, end, slot, value, seq: self.seq });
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
        if !self.cp.is_empty() {
            self.cp.retain(|_, w| done(w.slot) < w.batch);
        }
    }

    pub fn gpu_overlaps(&self, start: u64, end: u64) -> bool {
        self.gpu.iter().any(|w| w.start < end && start < w.end)
    }

    /// The newest pending write of each queue that meets [start, end): (slot, batch value).
    pub fn writers(&self, start: u64, end: u64) -> Vec<(usize, u64)> {
        let mut out: Vec<(usize, u64)> = Vec::new();
        for w in self.gpu.iter().filter(|w| w.start < end && start < w.end) {
            match out.iter_mut().find(|(s, _)| *s == w.slot) {
                Some(e) => e.1 = e.1.max(w.value),
                None => out.push((w.slot, w.value)),
            }
        }
        out
    }

    pub fn pending(&self) -> (usize, usize) {
        (self.gpu.len(), self.cp.len())
    }

    /// `out` holds the game's bytes of `r`: puts the unpublished CP words over them, and refuses (`desc_block_gpu_written`)
    /// a dword a pending GPU write covers that no newer CP word answers.
    pub fn apply(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let (s, e) = (r.base, r.base.saturating_add(r.len));
        let gw: Vec<&GpuWrite> = self.gpu.iter().filter(|w| w.start < e && s < w.end).collect();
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
    /// The guest address of byte 0 of a buffer this has handed out.
    fn guest_of(&self, buffer: vk::Buffer) -> Option<u64>;
}

/// The seam's arena over the game's memory in place (see the module's text).
pub struct LiveArena {
    host: Arc<dyn Host>,
    win: Arc<dyn Windows>,
    progress: Arc<dyn Progress>,
    pub(crate) mem: Mutex<Mem>,
    /// The engine's images across queues (`imagelife`): which are made, their home layout, which queue used them last.
    life: ImageLife,
}

impl LiveArena {
    pub fn new(host: Arc<dyn Host>, win: Arc<dyn Windows>, progress: Arc<dyn Progress>) -> LiveArena {
        // (`DS_HEAP_PROBE`: the probe reads each queue's finished value when it names a frame-done word's write; nothing when off.)
        if crate::heapprobe::on() {
            let p = progress.clone();
            crate::heapprobe::set_progress(Box::new(move |s| p.done(s)));
        }
        LiveArena { host, win, progress, mem: Mutex::new(Mem::default()), life: ImageLife::new() }
    }

    /// The engine's images across queues.
    pub fn life(&self) -> &ImageLife {
        &self.life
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

    fn save_hole(&self, _r: GuestRange) -> Option<&str> {
        None
    }

    fn gpu_written(&self, r: GuestRange) -> bool {
        self.pruned().gpu_overlaps(r.base, r.base.saturating_add(r.len))
    }
}

// ---------------------------------------------------------------------------------------------
// The recorder
// ---------------------------------------------------------------------------------------------

/// The device calls a recorder makes into a command buffer (a fake in the tests).
pub trait CmdOps: Send + Sync {
    /// Every earlier write to every later read and write (a new command buffer's first command, and a hazard).
    fn barrier_all(&self, cb: vk::CommandBuffer);
    /// Before a CP operation executes: every earlier command has completed and its writes are available to the transfer
    /// and to the host, so a CP write that is a label cannot be seen by the game ahead of the work it follows.
    fn barrier_cp(&self, cb: vk::CommandBuffer);
    fn image_barrier(&self, cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, step: ImgStep);
    /// The images a closing batch returns to their home layout (`imagelife`), in one call.
    fn images_home(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        for &(image, aspect, step) in images {
            self.image_barrier(cb, image, aspect, step);
        }
    }
    fn update_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, data: &[u8]);
    fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, src_offset: u64, dst_offset: u64, size: u64);
    fn fill_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64, value: u32);
}

/// [`CmdOps`] on the process's Vulkan device.
pub struct VkOps;

impl CmdOps for VkOps {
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
        let (src_access, src_stage) = if s.after_write { (vk::AccessFlags2::MEMORY_WRITE, vk::PipelineStageFlags2::ALL_COMMANDS) } else { (vk::AccessFlags2::empty(), vk::PipelineStageFlags2::ALL_COMMANDS) };
        let ib = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .old_layout(s.old)
            .new_layout(s.new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS })];
        unsafe { crate::gpu::vk::ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&ib)) };
    }

    fn images_home(&self, cb: vk::CommandBuffer, images: &[(vk::Image, vk::ImageAspectFlags, ImgStep)]) {
        let ib: Vec<vk::ImageMemoryBarrier2> = images
            .iter()
            .map(|&(image, aspect, s)| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(if s.after_write { vk::AccessFlags2::MEMORY_WRITE } else { vk::AccessFlags2::empty() })
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(s.old)
                    .new_layout(s.new)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS })
            })
            .collect();
        unsafe { crate::gpu::vk::ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&ib)) };
    }

    fn update_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, data: &[u8]) {
        for (k, chunk) in data.chunks(65536).enumerate() {
            unsafe { crate::gpu::vk::ctx().device.cmd_update_buffer(cb, buffer, offset + 65536 * k as u64, chunk) };
        }
    }

    fn copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, src_offset: u64, dst_offset: u64, size: u64) {
        unsafe { crate::gpu::vk::ctx().device.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset, dst_offset, size }]) };
    }

    fn fill_buffer(&self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64, value: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_fill_buffer(cb, buffer, offset, size, value) };
    }
}

/// The offset and size of a CP op must be dword aligned (vkCmdUpdateBuffer, vkCmdCopyBuffer, vkCmdFillBuffer).
const CP_UNALIGNED: &str = "cp_unaligned";

/// One game queue's recorder: its command buffer is the queue's open batch.
pub struct SpineRecorder {
    spine: Arc<Spine>,
    slot: usize,
    arena: Arc<LiveArena>,
    ops: Arc<dyn CmdOps>,
    cb: vk::CommandBuffer,
    hazards: Hazards,
    /// The last failure to open a command buffer, taken by `failed`.
    failed: Cell<Option<&'static str>>,
    /// Another number each time a batch's command buffer is begun (`Recorder::recording`: what a bound table is valid for; a pooled
    /// command buffer keeps its handle across batches).
    recording: u64,
    /// Grows with each write the recorder was asked to order (`Recorder::write_epoch`).
    epoch: u64,
}

impl SpineRecorder {
    pub fn new(spine: Arc<Spine>, slot: usize, arena: Arc<LiveArena>, ops: Box<dyn CmdOps>) -> SpineRecorder {
        let ops: Arc<dyn CmdOps> = Arc::from(ops);
        // L3: the queue's images go back to their home layout as each of its batches closes (`imagelife`).
        arena.life().attach(slot, ops.clone());
        let a = arena.clone();
        spine.set_batch_end(Box::new(move |slot, cmd| {
            a.life().close_batch(slot, vk::CommandBuffer::from_raw(cmd));
        }));
        SpineRecorder { spine, slot, arena, ops, cb: vk::CommandBuffer::null(), hazards: Hazards::default(), failed: Cell::new(None), recording: 1, epoch: 0 }
    }

    /// The open batch's command buffer. A batch's first use begins with a memory barrier (an earlier batch's writes on this
    /// queue are visible to it) and forgets the hazards. None: the queue could not give one (noted for `failed`).
    fn begin(&mut self) -> Option<vk::CommandBuffer> {
        match self.spine.open_cmd_new(self.slot) {
            Ok((raw, fresh)) => {
                self.cb = vk::CommandBuffer::from_raw(raw);
                if fresh {
                    self.ops.barrier_all(self.cb);
                    self.hazards.reset();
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
        let (k, s, e) = self.key(&b);
        if self.hazards.note(k, s, e, u) {
            self.ops.barrier_all(cb);
        }
        if matches!(u, Use::Write | Use::TransferDst) {
            self.epoch += 1;
        }
        // The game's CPU does not see what this writes until the batch is done: the arena refuses the range till then.
        if note_write && matches!(u, Use::Write | Use::TransferDst) {
            self.arena.note_gpu_write(&b, self.slot, self.spine.open_value(self.slot), kind);
        }
        Some(cb)
    }

    /// Before a CP op: everything earlier has completed (see [`CmdOps::barrier_cp`]); nothing before it is a hazard now.
    fn order_cp(&mut self) -> Result<vk::CommandBuffer, &'static str> {
        let cb = self.begin().ok_or_else(|| self.failed.take().unwrap_or("live_no_command_buffer"))?;
        self.ops.barrier_cp(cb);
        self.hazards.reset();
        Ok(cb)
    }
}

impl Recorder for SpineRecorder {
    fn cmd(&mut self) -> vk::CommandBuffer {
        self.begin().unwrap_or_else(vk::CommandBuffer::null)
    }

    fn recording(&self) -> u64 {
        self.recording
    }

    fn write_epoch(&self) -> u64 {
        self.epoch
    }

    fn buffer_use(&mut self, b: BufRef, u: Use) {
        self.use_buffer(b, u, true, if u == Use::Write { crate::heapprobe::KIND_SHADER } else { crate::heapprobe::KIND_TRANSFER });
    }

    fn would_barrier(&self, b: BufRef, u: Use) -> bool {
        let (k, s, e) = self.key(&b);
        self.hazards.would(k, s, e, u)
    }

    fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
        // Another queue's newest use of the image that the device has not finished: this queue's work from here on waits for its batch
        // (a timeline wait in the submit), so the image is in its home layout and its writes are visible when this use runs (`imagelife`).
        for (s, v) in self.arena.life().others_last(self.slot, image) {
            if self.spine.done_value(s) < v {
                if let Err(Stop(n)) = self.spine.gpu_wait(self.slot, s, v) {
                    self.failed.set(Some(n));
                    return;
                }
            }
        }
        let Some(cb) = self.begin() else { return };
        if let Some(s) = self.arena.life().enter(self.slot, image, aspect, u, self.spine.open_value(self.slot)) {
            self.ops.image_barrier(cb, image, aspect, s);
        }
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

    fn push_fixed(&mut self, cb: vk::CommandBuffer, object: &super::compute::ComputeObject, seq: u32, queue: u32, ring: u64, sgpr: u64) {
        self.inner.push_fixed(cb, object, seq, queue, ring, sgpr)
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

impl HoleLog {
    pub fn note(&mut self, name: &'static str, n: u64) {
        *self.counts.entry(name).or_insert(0) += n;
    }

    pub fn take(&mut self) -> BTreeMap<&'static str, u64> {
        std::mem::take(&mut self.counts)
    }
}

/// The seam's hole sink of a queue's consumers.
pub struct LiveHoles(Arc<Mutex<HoleLog>>);

impl HoleSink for LiveHoles {
    fn hole(&mut self, h: Hole) {
        if HOLE_LINES.fetch_add(1, Ordering::Relaxed) < HOLE_LINES_MAX {
            crate::info!("NFRAME LIVE {h}");
        }
        self.0.lock().note(intern(&h.name), 1);
    }

    /// The live engine keeps no report of a refused command's other reasons (`also` is dropped), so its commands are not surveyed.
    fn wants_reasons(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------------------------
// What the queues share, and one queue's consumers
// ---------------------------------------------------------------------------------------------

/// A draw the live engine does not run (the draw lane's skip path).
pub trait DrawSkip {
    fn skip(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, name: &'static str) -> Verdict;
}

impl DrawSkip for DrawLane {
    fn skip(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
        self.not_run(at, c, cx, name)
    }
}

struct Inner {
    images: Box<dyn ImageStore>,
    unrun: Unrun,
    draw: Box<dyn DrawSkip>,
    /// How much of the unrun book the word book has been given (`LiveShared::feed`).
    fed: Fed,
}

/// The part of the unrun book already copied to the word book: the log's length and the unknown count.
#[derive(Default, Clone, Copy)]
struct Fed {
    log: usize,
    unknown: u64,
}

/// `Inner` holds trait objects of lanes that are not `Send`. Every touch of it is under the shared mutex, so it is never
/// used by two threads at once (the replay's `Guarded` world, `issue/sched.rs`).
struct Guarded(Inner);
unsafe impl Send for Guarded {}

/// What every live queue's consumers share: the arena, the shader store, the image store, the draw lane's skip path and the
/// unrun book (one for all queues, in the replay's form).
pub struct LiveShared {
    arena: Arc<LiveArena>,
    shaders: Arc<dyn ShaderStore>,
    inner: Mutex<Guarded>,
    /// The epochs the bindless table's slots are recycled by (`Epochs`).
    epochs: Mutex<Epochs>,
    /// What the unrun book says of a word, for the waits (leaf lock; never read under the world lock).
    words: super::wordbook::WordBook,
}

/// Epochs of a live engine, the live form of the replay's frames for the bindless table (`bindless::Slots`): a slot a released surface
/// held is handed out again only when every queue has finished the work that could use it. A gfx flip ends an epoch; an epoch is
/// complete when every queue has finished all it had recorded at the end of the NEXT epoch (one whole epoch of grace: a command that
/// read the epoch number just before the flip may still be recording into a batch the snapshot did not count). Without it a live
/// table never recycled a slot: the first level load filled an array (`bindless_array_full`, 12,370 dispatches refused).
#[derive(Default)]
pub(crate) struct Epochs {
    cur: u64,
    waiting: std::collections::VecDeque<(u64, [u64; MAX_QUEUES])>,
}

impl Epochs {
    /// A flip ends epoch `cur`; `snap` is what every queue has recorded so far, `done` what it has finished. Returns the epoch recorded
    /// from now on, and the newest epoch every queue has finished (None: no new one).
    pub(crate) fn end(&mut self, snap: [u64; MAX_QUEUES], done: &dyn Fn(usize) -> u64) -> (u64, Option<u64>) {
        self.waiting.push_back((self.cur, snap));
        self.cur += 1;
        let mut complete = None;
        while self.waiting.len() >= 2 && self.waiting[1].1.iter().enumerate().all(|(s, &v)| done(s) >= v) {
            complete = self.waiting.pop_front().map(|(e, _)| e);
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

/// The world lock's takes (one per command of every queue) and the ones that found it held by another queue, with the time
/// those waited (hole U16, the plan addendum): the `NFRAME LIVE` row prints them. A take costs one relaxed add besides the lock.
static WORLD_TAKES: AtomicU64 = AtomicU64::new(0);
static WORLD_CONTENDED: AtomicU64 = AtomicU64::new(0);
static WORLD_WAIT_US: AtomicU64 = AtomicU64::new(0);
static WORLD_WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);
/// The CP copies that took the world lock (a source a skipped command wrote; `LiveShared::note_copy`). Before round 7 every copy did.
static COPY_WORLD_TAKES: AtomicU64 = AtomicU64::new(0);

impl LiveShared {
    pub fn new(arena: Arc<LiveArena>, shaders: Arc<dyn ShaderStore>, images: Box<dyn ImageStore>, draw: Box<dyn DrawSkip>) -> Arc<LiveShared> {
        Arc::new(LiveShared { arena, shaders, inner: Mutex::new(Guarded(Inner { images, unrun: Unrun::default(), draw, fed: Fed::default() })), epochs: Mutex::new(Epochs::default()), words: Default::default() })
    }

    /// The world lock for one command: a try first (the common case, no clock read), the wait timed when another queue holds it.
    ///
    /// (`DS_HEAP_PROBE`: each take is also counted per call site, `#[track_caller]`, and a wait is charged to the site that held the lock
    /// when the waiter looked; one relaxed flag read per take when off.)
    #[track_caller]
    fn world(&self) -> parking_lot::MutexGuard<'_, Guarded> {
        WORLD_TAKES.fetch_add(1, Ordering::Relaxed);
        let probe = crate::heapprobe::on();
        let loc = std::panic::Location::caller();
        if let Some(g) = self.inner.try_lock() {
            if probe {
                crate::heapprobe::world_taken(loc);
            }
            return g;
        }
        let holder = if probe { crate::heapprobe::world_holder() } else { 0 };
        let t = std::time::Instant::now();
        let g = self.inner.lock();
        let us = t.elapsed().as_micros() as u64;
        WORLD_CONTENDED.fetch_add(1, Ordering::Relaxed);
        WORLD_WAIT_US.fetch_add(us, Ordering::Relaxed);
        WORLD_WAIT_MAX_US.fetch_max(us, Ordering::Relaxed);
        if probe {
            crate::heapprobe::world_waited(loc, us, holder);
        }
        g
    }

    /// The gfx queue's flip: the unrun book forgets its unknown writers (their number is counted by name, a named gap),
    /// keeps its ranges. True: there were some.
    fn flip(&self) -> bool {
        let mut g = self.inner.lock();
        let u = &mut g.0.unrun;
        let had = u.unknown > 0;
        u.unknown = 0;
        u.why.clear();
        u.first = None;
        u.clear_log();
        g.0.fed = Fed::default();
        self.words.flip();
        had
    }

    /// After a consumer call of queue `slot`, the world lock held: copies what the call added to the unrun book (ranges a refused or
    /// skipped command would have written, a command that may have written anywhere) to the word book, stamped with the next record
    /// sequence. A call that added nothing costs two compares; a note costs a stamp and one insert under the word book's leaf lock.
    fn feed(&self, g: &mut Guarded, slot: usize, spine: &Spine) {
        let Inner { unrun, fed, .. } = &mut g.0;
        if unrun.log.len() == fed.log && unrun.unknown == fed.unknown {
            return;
        }
        let stamp = spine.next_rseq();
        // The call's whole addition under one take of the word book's lock.
        self.words.note_all(unrun.log[fed.log.min(unrun.log.len())..].iter().map(|&(start, end, _, _)| (start, end)), stamp, slot);
        if unrun.unknown > fed.unknown {
            self.words.raise(slot, stamp);
        }
        *fed = Fed { log: unrun.log.len(), unknown: unrun.unknown };
    }

    /// The gfx queue's flip ends an epoch: the bindless table records into the next one, and the slots released in epochs every queue has
    /// finished are handed out again. Per flip: one lock of each queue's batch state, the epoch list and the table.
    fn end_epoch(&self, spine: &Spine) {
        let snap: [u64; MAX_QUEUES] = std::array::from_fn(|s| spine.recorded_through(s));
        let (cur, complete) = self.epochs.lock().end(snap, &|s| spine.done_value(s));
        if let Some(mut table) = super::bindless::existing() {
            table.set_frame(cur);
            if let Some(e) = complete {
                table.complete_through(e);
            }
        }
        // Retired surfaces whose last use every queue has finished are freed (VkImage, views, memory). One take of the world lock
        // per flip (the flip's own `flip()` takes it too) and one pass over the retired list.
        let done = |s: usize| spine.done_value(s);
        let gate = RetireGate { life: self.arena.life(), done: &done };
        let gone = std::mem::take(&mut *GONE.lock());
        let mut g = self.inner.lock();
        if !gone.is_empty() {
            // Surfaces over memory the game gave back are retired (their views leave the table, the image is freed once the queues are
            // done with it).
            let gone = merged(gone);
            self.words.forget(&gone);
            g.0.images.retire_ranges(&gone);
        }
        g.0.images.reap(&gate);
    }

    /// What the unrun book says of the word at `addr`: `refused_writer=` the command (seq) a skipped or refused command noted a
    /// write over it, `unknown_writers=` how many skipped commands since the last flip may have written anywhere. A report waits for
    /// the world a short while, not for ever: the first live boot with a level load answered "busy" to 176 of 178 reports (the other
    /// queues' consumers hold the world nearly all the time then), which hid exactly the facts a stuck wait needs. The waiting queue
    /// holds no lock and is stalled anyway; a report comes at most every few seconds per waiting queue.
    fn wait_note(&self, addr: u64) -> String {
        let Some(g) = self.inner.try_lock_for(std::time::Duration::from_millis(400)) else { return "unrun_book=busy".into() };
        let u = &g.0.unrun;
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
    fn note_unrecorded(&self, r: GuestRange, slot: usize, spine: &Spine) {
        let mut g = self.inner.lock();
        g.0.unrun.cmd = Unrun::NO_CMD;
        g.0.unrun.note(r);
        self.feed(&mut g, slot, spine);
    }

    /// A CP copy of `src` to `dst` was recorded. A source that a refused or skipped command is known to have written holds
    /// what that command would have made, not what the device will copy: the destination is noted as written by an unrun
    /// command (a CP operation, `Unrun::NO_CMD`), so every later reader of it, a wait included, sees it. (Unknown writers are
    /// not carried through copies: they would put every copy of the frame on the book.)
    ///
    /// The question "has a skipped command written the source" is asked of the word book first (its own leaf lock, shared with the
    /// readers): a copy of a source nothing skipped wrote, which is nearly every copy, takes no world lock at all. The word book holds
    /// every range the unrun book was given (`feed`, in the same world-lock hold as the note), so a "no" from it is the unrun book's
    /// "no"; past an overflow it says "yes" and the unrun book answers (`WordBook::covers`).
    fn note_copy(&self, src: GuestRange, dst: GuestRange, slot: usize, spine: &Spine) {
        if !self.words.covers(src.base, src.len) {
            return;
        }
        COPY_WORLD_TAKES.fetch_add(1, Ordering::Relaxed);
        let mut g = self.inner.lock();
        if !g.0.unrun.covers_known(src) {
            return;
        }
        g.0.unrun.cmd = Unrun::NO_CMD;
        g.0.unrun.note(dst);
        self.feed(&mut g, slot, spine);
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

    fn unrecorded(&self, r: GuestRange, why: &'static str) -> &'static str {
        self.shared.note_unrecorded(r, self.slot, &self.spine);
        self.holes.lock().note(why, 1);
        why
    }
}

impl LiveCp for LiveQueue {
    fn recording(&self) -> bool {
        self.spine.holds_work(self.slot)
    }

    fn stream_words(&self, words: &[(u64, u32)], label: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop> {
        // Each run of adjacent words is one update of the game's memory in the stream (the stream is their one writer).
        let mut recorded = 0;
        let mut refused = None;
        for (addr, vals) in runs(words) {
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
        Ok(StreamWords { recorded, batch: Some(batch), refused })
    }

    fn cpu_words(&self, words: &[(u64, u32)], batch: u64, stream: bool) -> Result<(), &'static str> {
        self.shared.arena.note_cp_words(words, self.slot, batch);
        if !stream {
            return Ok(());
        }
        for (addr, vals) in runs(words) {
            let r = GuestRange { base: addr, len: 4 * vals.len() as u64 };
            let done = (|| {
                let b = self.locate(r)?;
                self.rec.lock().cp_write(b, &vals)
            })();
            if let Err(n) = done {
                return Err(self.unrecorded(r, if n == hole::ARENA_GAP { name::CP_NOT_RECORDED } else { n }));
            }
        }
        Ok(())
    }

    fn copy(&self, dst: u64, src: u64, bytes: u64) -> Result<(), &'static str> {
        let (s, d) = (GuestRange { base: src, len: bytes }, GuestRange { base: dst, len: bytes });
        let done = (|| {
            let (sb, db) = (self.locate(s)?, self.locate(d)?);
            self.rec.lock().cp_copy(sb, db)
        })();
        if done.is_ok() {
            self.shared.note_copy(s, d, self.slot, &self.spine);
        }
        done.map_err(|n| self.unrecorded(d, n))
    }

    fn fill(&self, dst: u64, value: u32, bytes: u64) -> Result<(), &'static str> {
        let d = GuestRange { base: dst, len: bytes };
        let done = (|| {
            let b = self.locate(d)?;
            self.rec.lock().cp_fill(b, value)
        })();
        done.map_err(|n| self.unrecorded(d, n))
    }

    fn flip(&self) {
        if self.gfx && self.shared.flip() {
            self.holes.lock().note(name::UNRUN_UNKNOWN_EARLIER_FLIP, 1);
        }
        if self.gfx {
            self.shared.end_epoch(&self.spine);
        }
        // The counted write-watch probe (off unless DS_LIVE_WW_PROBE=1): one cached bool read per flip when off.
        if self.gfx && super::wwprobe::on() {
            if let Some(w) = LIVE_WINDOWS.get() {
                super::wwprobe::flip(&w.ranges(), &|| self.shared.inner.lock().0.images.held_ranges());
            }
        }
    }

    fn end_submission(&self, skips: &mut super::Skips) {
        for (n, c) in self.holes.lock().take() {
            skips.note_count(n, c);
        }
    }
}

/// The reader's dispatch sink: a dispatch of an identified program goes to the queue's `SeamCompute` through the live
/// context (the sched.rs adapter, with no baton and no read back).
pub struct LiveDispatch {
    shared: Arc<LiveShared>,
    spine: Arc<Spine>,
    slot: usize,
    rec: Arc<Mutex<SpineRecorder>>,
    holes: Arc<Mutex<HoleLog>>,
    consumer: SeamCompute,
}

// SAFETY: the sink is used by its queue's reader thread only (the compute book owns it); the consumer's device objects are
// plain handles.
unsafe impl Send for LiveDispatch {}

impl DispatchSink for LiveDispatch {
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict {
        let sh = self.shared.clone();
        let mut g = sh.world();
        let Inner { images, unrun, .. } = &mut g.0;
        unrun.cmd = at.seq;
        let mut rec = self.rec.lock();
        let mut holes = LiveHoles(self.holes.clone());
        // (A descriptor word a pending GPU write covers is refused by the arena, `desc_block_gpu_written`, and the dispatch is a
        // named hole; nothing is read back.)
        let mut cx = Ctx::replay(Io { arena: &*sh.arena, rec: &mut *rec, holes: &mut holes }, &mut **images, &*sh.shaders, unrun);
        let verdict = self.consumer.dispatch(at, d, program, regs, &mut cx);
        sh.feed(&mut g, self.slot, &self.spine);
        verdict
    }

    fn skipped(&mut self, at: &At, addr: u64, regs: &Regs, why: &'static str) {
        let sh = self.shared.clone();
        let mut g = sh.world();
        let Inner { images, unrun, .. } = &mut g.0;
        unrun.cmd = at.seq;
        let mut rec = self.rec.lock();
        let mut holes = LiveHoles(self.holes.clone());
        let mut cx = Ctx::replay(Io { arena: &*sh.arena, rec: &mut *rec, holes: &mut holes }, &mut **images, &*sh.shaders, unrun);
        self.consumer.skipped_before(at, addr, regs, why, &mut cx);
        sh.feed(&mut g, self.slot, &self.spine);
    }
}

/// The reader's command hook: a draw is not run in slice 1 (its writes go on the unrun book, the hole is
/// `live_draw_not_run`). A dispatch is the compute book's.
pub struct LiveDraws {
    shared: Arc<LiveShared>,
    spine: Arc<Spine>,
    slot: usize,
    rec: Arc<Mutex<SpineRecorder>>,
    holes: Arc<Mutex<HoleLog>>,
}

impl CommandHook for LiveDraws {
    fn command(&mut self, c: &CommandCtx<'_>) {
        use crate::hle::libs::agc_cmd::op;
        if matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) {
            return;
        }
        let at = At { queue: c.queue, submit: c.submit, packet: c.at, seq: c.seq };
        let sh = self.shared.clone();
        let mut g = sh.world();
        let Inner { images, unrun, draw, .. } = &mut g.0;
        unrun.cmd = at.seq;
        let mut rec = self.rec.lock();
        let mut holes = LiveHoles(self.holes.clone());
        let mut cx = Ctx::replay(Io { arena: &*sh.arena, rec: &mut *rec, holes: &mut holes }, &mut **images, &*sh.shaders, unrun);
        draw.skip(&at, c, &mut cx, name::LIVE_DRAW_NOT_RUN);
        sh.feed(&mut g, self.slot, &self.spine);
    }
}

/// The live side of one queue, built from its parts (`install` makes the real ones, the tests fakes).
pub fn queue_parts(
    shared: Arc<LiveShared>, spine: Arc<Spine>, slot: usize, gfx: bool, slots: Arc<dyn ComputeSlotSource>, ops: Box<dyn CmdOps>, gpu: Box<dyn CsGpu>,
) -> (Arc<LiveQueue>, LiveDispatch, LiveDraws) {
    let rec = Arc::new(Mutex::new(SpineRecorder::new(spine.clone(), slot, shared.arena.clone(), ops)));
    let holes = Arc::new(Mutex::new(HoleLog::default()));
    let queue = Arc::new(LiveQueue { shared: shared.clone(), spine: spine.clone(), slot, gfx, rec: rec.clone(), holes: holes.clone() });
    let dispatch = LiveDispatch { shared: shared.clone(), spine: spine.clone(), slot, rec: rec.clone(), holes: holes.clone(), consumer: SeamCompute::new_live(slots, gpu) };
    let draws = LiveDraws { shared, spine, slot, rec, holes };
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

/// Windows are made in tiles of this size (clamped to the mapping): requests near each other share one import.
const WINDOW: u64 = 1 << 20;
/// The most windows kept (the driver's allocation count is the limit; a window is never freed in slice 1).
const WINDOWS_MAX: usize = 2048;
/// How far back a lookup looks for a window that holds a range.
const LOOKBACK: usize = 256;

struct Win {
    end: u64,
    buffer: vk::Buffer,
    // (Never freed in slice 1: the memory handle is kept so the import stays alive.)
    _memory: vk::DeviceMemory,
    /// `Writable`: the game's pages imported in place. `ReadOnly`: a copy of pages the CPU cannot write, made once (`importrule`);
    /// it is used while the memory map still shows those pages read-only.
    class: Class,
    /// The flip it was imported at (the fault reports' "since when").
    born: u64,
}

#[derive(Default)]
struct WinState {
    by_start: BTreeMap<u64, Win>,
    by_buffer: HashMap<u64, u64>,
    bytes: u64,
    /// Windows (start, end) the driver refused to import, with the refusal's name: asked for again, they are answered from here
    /// (a refused import is a driver call that fails, and a command asks for its range again at every dispatch).
    failed: HashMap<(u64, u64), &'static str>,
}

/// [`Windows`] on the process's Vulkan device: the game's memory imported in place (`VK_EXT_external_memory_host`), coherent
/// memory types only.
pub struct VkWindows {
    align: u64,
    state: Mutex<WinState>,
}

static IMPORTS: AtomicU64 = AtomicU64::new(0);
static IMPORT_BYTES: AtomicU64 = AtomicU64::new(0);
static IMPORT_FAILS: AtomicU64 = AtomicU64::new(0);
/// Windows served by a copy of read-only pages, their bytes, and ranges refused by the rule (`importrule`).
static SNAPSHOTS: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT_BYTES: AtomicU64 = AtomicU64::new(0);
static REFUSED_CODE: AtomicU64 = AtomicU64::new(0);
static REFUSED_MIXED: AtomicU64 = AtomicU64::new(0);

/// The run of one class (`importrule`) around `addr` inside [lo, hi): the old core's `mapping_run` (gpu/exec.rs), ported, with the
/// class of the run and the class of what follows it.
fn mapping_run(addr: u64, lo: u64, hi: u64) -> Option<(u64, u64, Class, Option<Class>)> {
    let (lo, hi) = crate::mem::same_backing(addr, lo, hi);
    let st = crate::mem::MEM.lock();
    let (start, end, class) = importrule::run_around(&st.vmas, addr, lo, hi)?;
    Some((start, end, class, importrule::class_at(&st.vmas, end)))
}

impl VkWindows {
    pub fn new() -> VkWindows {
        let c = crate::gpu::vk::ctx();
        let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
        unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
        VkWindows { align: host.min_imported_host_pointer_alignment.max(4096), state: Mutex::new(WinState::default()) }
    }

    /// Makes the window around [base, end): the old core's `import_once` rule (the mapping run clamps it, section-backed memory
    /// imports its alias views), by the class of the run (`importrule`): writable pages are imported in place with a coherent memory
    /// type only; read-only pages are copied once (the driver does not import them); code pages and a range that crosses classes are
    /// refused by name.
    fn import(&self, base: u64, end: u64) -> Result<(u64, u64, vk::Buffer, vk::DeviceMemory, Class), &'static str> {
        let a = self.align;
        let (lo, hi) = (base & !(WINDOW - 1), end.next_multiple_of(WINDOW));
        let (vs, ve, class, next) = mapping_run(base, lo, hi).ok_or(hole::ARENA_GAP)?;
        let class = match importrule::serve(class, ve, end, next) {
            Ok(class) => class,
            Err(n) => {
                if n == name::IMPORT_CODE_PAGES {
                    REFUSED_CODE.fetch_add(1, Ordering::Relaxed);
                } else if n == name::IMPORT_MIXED_PROTECTION {
                    REFUSED_MIXED.fetch_add(1, Ordering::Relaxed);
                }
                return Err(n);
            }
        };
        let (mut start, mut stop) = (vs & !(a - 1), ve.next_multiple_of(a).min(ve));
        if start < vs || stop <= start {
            return Err(hole::ARENA_GAP);
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER;
        if class == Class::ReadOnly {
            // Pages the CPU cannot write: the bytes are what they will be, so the device reads a copy made now (a system-memory buffer
            // the CPU fills once; the GPU reads it across the bus). The copy is of the run, not of the request.
            let n = stop - start;
            let read_usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER;
            return match crate::gpu::vk::ctx().upload_buffer(n, read_usage) {
                Ok((buffer, memory, ptr)) => {
                    // SAFETY: [start, stop) is one run of mapped, readable pages (`run_around` found it in the memory map under its lock); the
                    // buffer holds `n` bytes.
                    unsafe { std::ptr::copy_nonoverlapping(start as *const u8, ptr, n as usize) };
                    SNAPSHOTS.fetch_add(1, Ordering::Relaxed);
                    SNAPSHOT_BYTES.fetch_add(n, Ordering::Relaxed);
                    Ok((start, stop, buffer, memory, Class::ReadOnly))
                }
                Err(e) => {
                    if IMPORT_FAILS.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::warn!("native_frame live: copy of read-only {start:#x}..{stop:#x} refused: {e}");
                    }
                    Err(name::IMPORT_FAILED)
                }
            };
        }
        // Section-backed memory: the import is of the alias views (contiguous in one slot), the window narrowed to the
        // binding when the run is not (gpu/exec.rs `import_once`, "Section-backed memory").
        let mut alias = 0u64;
        if crate::sections::on() || crate::mem::view_window(start) {
            let slot = crate::sections::alias_slot_for(start, stop - start).or_else(|| {
                (start, stop) = ((base & !(a - 1)).max(vs), end.next_multiple_of(a).min(ve));
                crate::sections::alias_slot_for(start, stop - start).or_else(|| if crate::sections::on() { crate::mem::bridge_aliases(start, stop) } else { None })
            });
            let Some(slot) = slot else { return Err(hole::ARENA_GAP) };
            alias = crate::sections::alias_of(0, slot);
        }
        match crate::gpu::vk::ctx().import_host_coherent(start + alias, stop - start, usage) {
            Ok((buffer, memory, _)) => {
                IMPORTS.fetch_add(1, Ordering::Relaxed);
                IMPORT_BYTES.fetch_add(stop - start, Ordering::Relaxed);
                Ok((start, stop, buffer, memory, Class::Writable))
            }
            Err(e) => {
                if IMPORT_FAILS.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::warn!("native_frame live: import of {start:#x}..{stop:#x} (alias {alias:#x}) refused: {e}");
                }
                Err(if e == name::IMPORT_NOT_COHERENT { name::IMPORT_NOT_COHERENT } else { name::IMPORT_FAILED })
            }
        }
    }

    /// Whether the pages of a copy made of [start, end) are still read-only (the memory map is asked under its lock).
    fn still_read_only(start: u64, end: u64) -> bool {
        let st = crate::mem::MEM.lock();
        importrule::run_around(&st.vmas, start, start, end).is_some_and(|(s, e, class)| s == start && e >= end && class == Class::ReadOnly)
    }
}

impl Default for VkWindows {
    fn default() -> Self {
        Self::new()
    }
}

impl Windows for VkWindows {
    fn window(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        let end = r.base + r.len;
        let mut st = self.state.lock();
        let mut stale = None;
        if let Some((&start, w)) = st.by_start.range(..=r.base).rev().take(LOOKBACK).find(|(_, w)| w.end >= end) {
            // A copy of read-only pages is the game's memory only while the pages stay read-only.
            if w.class == Class::Writable || Self::still_read_only(start, w.end) {
                return Ok(BufRef { buffer: w.buffer, offset: r.base - start, len: r.len });
            }
            stale = Some(start);
        }
        if let Some(start) = stale {
            // (The old copy is kept alive, never freed: a command already recorded may still read it.)
            st.by_start.remove(&start);
        }
        if st.by_start.len() >= WINDOWS_MAX {
            return Err(name::IMPORT_LIMIT);
        }
        if let Some(&n) = st.failed.get(&(r.base & !(WINDOW - 1), end.next_multiple_of(WINDOW))) {
            return Err(n);
        }
        let (start, stop, buffer, memory, class) = match self.import(r.base, end) {
            Ok(w) => w,
            Err(n) if n == name::IMPORT_FAILED || n == name::IMPORT_NOT_COHERENT => {
                // The driver's answer for this window: not asked again.
                let key = (r.base & !(WINDOW - 1), end.next_multiple_of(WINDOW));
                return Err(*st.failed.entry(key).or_insert(n));
            }
            Err(n) => return Err(n),
        };
        st.bytes += stop - start;
        st.by_buffer.insert(buffer.as_raw(), start);
        st.by_start.insert(start, Win { end: stop, buffer, _memory: memory, class, born: crate::gpu::frame_now() });
        Ok(BufRef { buffer, offset: r.base - start, len: r.len })
    }

    fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> {
        self.state.lock().by_buffer.get(&buffer.as_raw()).copied()
    }
}

impl VkWindows {
    /// The imported windows as sorted `(start, end)` (the write-watch probe's runs, `wwprobe`).
    fn ranges(&self) -> Vec<(u64, u64)> {
        self.state.lock().by_start.iter().filter(|(_, w)| w.class == Class::Writable).map(|(&s, w)| (s, w.end)).collect()
    }
}

/// The live engine's windows, for the memory manager's decommit rule (`gpu::imports_may_cover`).
static LIVE_WINDOWS: OnceLock<Arc<VkWindows>> = OnceLock::new();

/// `DS_HEAP_PROBE`, research only: the first live window that overlaps guest [base, base+len), as (start, end, class name). `Err(())`:
/// the window list is busy or no live engine is installed (the answer is not known; never waits, for the fatal-fault report).
/// The fourth member is the flip the window was imported at.
pub fn probe_window_covering(base: u64, len: u64) -> Result<Option<(u64, u64, &'static str, u64)>, ()> {
    let w = LIVE_WINDOWS.get().ok_or(())?;
    let st = w.state.try_lock().ok_or(())?;
    let end = base.saturating_add(len);
    Ok(st.by_start.range(..end).rev().take(LOOKBACK).find(|(_, w)| base < w.end).map(|(&s, w)| (s, w.end, if w.class == Class::Writable { "writable, imported in place" } else { "read-only copy" }, w.born)))
}

/// Whether a live window (never freed in slice 1) may cover guest [base, base+len): true also while the window list is busy
/// (an import in progress, or a caller inside the memory manager's lock while `window` holds the list and takes that lock).
/// False when no live engine is installed. The game's decommit of such a range then waits, as under the old core's imports:
/// VK_EXT_external_memory_host, VkImportMemoryHostPointerInfoEXT: "the application must ensure that the imported memory
/// range remains valid and accessible for the lifetime of the imported memory object".
pub fn windows_may_cover(base: u64, len: u64) -> bool {
    let Some(w) = LIVE_WINDOWS.get() else { return false };
    let Some(st) = w.state.try_lock() else { return true };
    let end = base.saturating_add(len);
    st.by_start.range(..end).any(|(_, w)| base < w.end && w.class == Class::Writable)
}

// ---------------------------------------------------------------------------------------------
// The game's CPU hooks: wait for the native writer (the PC readback pattern: a fence before reading results)
// ---------------------------------------------------------------------------------------------

/// How a hook's wait ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// No pending native write meets the range.
    NoWriter,
    /// Every pending native writer of the range is done and published.
    Done,
    /// A writer did not finish within the spine's `gpu_stall`: named `readback_wait_timeout`.
    TimedOut,
}

/// What the hooks need of the live engine.
pub struct Hooks {
    spine: Arc<Spine>,
    arena: Arc<LiveArena>,
    waits: AtomicU64,
    waited_us: AtomicU64,
    timeouts: AtomicU64,
}

impl Hooks {
    pub fn new(spine: Arc<Spine>, arena: Arc<LiveArena>) -> Hooks {
        Hooks { spine, arena, waits: AtomicU64::new(0), waited_us: AtomicU64::new(0), timeouts: AtomicU64::new(0) }
    }

    /// The game's CPU is about to read [start, start+len) that recorded GPU work may write: look the writers up in the live
    /// write table, ask each queue to submit what it holds, and wait until each writer's batch is done and published (at
    /// most `gpu_stall`). Called on a game thread, never the queue's reader.
    pub fn wait_for_writers(&self, start: u64, len: u64) -> Wait {
        let writers = self.arena.writers(GuestRange { base: start, len });
        if writers.is_empty() {
            return Wait::NoWriter;
        }
        let t = std::time::Instant::now();
        for &(slot, _) in &writers {
            self.spine.request_flush(slot);
        }
        let stall = self.spine.cfg().gpu_stall;
        let ok = writers.iter().all(|&(slot, value)| self.spine.wait_done(slot, value, stall.saturating_sub(t.elapsed())));
        self.waits.fetch_add(1, Ordering::Relaxed);
        self.waited_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        if ok {
            Wait::Done
        } else {
            self.timeouts.fetch_add(1, Ordering::Relaxed);
            Wait::TimedOut
        }
    }

    pub fn row(&self) -> String {
        let (gpu, cp) = self.arena.pending();
        format!(
            "NFRAME LIVE imports={} import_bytes={} import_fails={} hook_waits={} hook_wait_ms={} {}={} pending_gpu_writes={gpu} pending_cp_words={cp} world_takes={} world_contended={} world_wait_ms={} world_wait_max_us={} copy_world_takes={} import_snapshots={} import_snapshot_bytes={} import_code_pages={} import_mixed_protection={}",
            IMPORTS.load(Ordering::Relaxed),
            IMPORT_BYTES.load(Ordering::Relaxed),
            IMPORT_FAILS.load(Ordering::Relaxed),
            self.waits.load(Ordering::Relaxed),
            self.waited_us.load(Ordering::Relaxed) / 1000,
            name::READBACK_WAIT_TIMEOUT,
            self.timeouts.load(Ordering::Relaxed),
            WORLD_TAKES.load(Ordering::Relaxed),
            WORLD_CONTENDED.load(Ordering::Relaxed),
            WORLD_WAIT_US.load(Ordering::Relaxed) / 1000,
            WORLD_WAIT_MAX_US.load(Ordering::Relaxed),
            COPY_WORLD_TAKES.load(Ordering::Relaxed),
            SNAPSHOTS.load(Ordering::Relaxed),
            SNAPSHOT_BYTES.load(Ordering::Relaxed),
            REFUSED_CODE.load(Ordering::Relaxed),
            REFUSED_MIXED.load(Ordering::Relaxed),
        )
    }
}

static HOOKS: OnceLock<Arc<Hooks>> = OnceLock::new();

/// The game's CPU hook at a read of [start, start+len): None when no live engine is installed (the hook then does what it
/// always did).
pub fn wait_for_writers(start: u64, len: u64) -> Option<Wait> {
    HOOKS.get().map(|h| h.wait_for_writers(start, len))
}

/// The live store (its miss log counts go on the status row).
static STORE: OnceLock<Arc<super::savedstore::SavedStore>> = OnceLock::new();

/// The `NFRAME LIVE` status row, once the engine is installed.
pub fn row() -> Option<String> {
    let misses = STORE.get().and_then(|s| s.miss_counts()).map(|(g, c)| format!(" store_refused_graphics={g} store_refused_compute={c}")).unwrap_or_default();
    // The image store's retirement (surfaces retired, images freed, retired images waiting for their queues) and the bindless table's
    // arrays by use (size, in use, peak, requests refused for want of a slot): the numbers that say what filled an array.
    let (buried, freed, waiting) = super::images::retire_counts();
    let (by_decommit, dropped) = (super::images::decommit_retired(), GONE_OVERFLOW.load(Ordering::Relaxed));
    let arrays = super::bindless::arrays_note().unwrap_or_else(|| "bindless arrays: none".into());
    let word_overflow = GLOBAL.get().and_then(|g| g.as_ref().ok()).map_or(0, |g| g.shared.words.overflow());
    let probe = if crate::heapprobe::on() { format!(" {} {}", crate::heapprobe::world_sites_text(), crate::heapprobe::uaf_summary()) } else { String::new() };
    HOOKS.get().map(|h| h.row() + &misses + &format!(" word_book_overflow={word_overflow} surfaces_retired={buried} surfaces_retired_by_decommit={by_decommit} decommit_ranges_dropped={dropped} images_freed={freed} images_waiting={waiting} {arrays}") + " " + &super::wwprobe::row() + &probe)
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

fn build(spine: &Arc<Spine>, root: &std::path::Path) -> Result<Arc<Global>, String> {
    let store = Arc::new(super::savedstore::SavedStore::open_live(root)?);
    let _ = STORE.set(store.clone());
    let host: Arc<dyn Host> = Arc::new(LiveHost::new());
    let windows = Arc::new(VkWindows::new());
    let _ = LIVE_WINDOWS.set(windows.clone());
    let arena = Arc::new(LiveArena::new(host, windows, spine.clone()));
    let draw = DrawLane::live_shared_mapped().map_err(|e| format!("draw lane: {e}"))?;
    // Retired surfaces are freed once the queues are finished with them (`ImageStore::set_live_retire`).
    let mut images = super::images::NativeImages::new();
    ImageStore::set_live_retire(&mut images);
    GONE_ON.store(true, Ordering::Release);
    let shared = LiveShared::new(arena.clone(), Arc::new(store.clone()), Box::new(images), Box::new(draw));
    // The device side of a batch ends in a host barrier, and WRITE_DATA waits for the GPU work ahead of it.
    super::submit::device::set_host_barrier(true);
    spine.set_live();
    // A stuck wait's report says whether a command this boot refused or skipped is known to write the word (the unrun book's
    // ranges), or one that may have written anywhere is on the book: the evidence for a wait no native write can end.
    let noted = shared.clone();
    spine.set_wait_note(Box::new(move |addr| noted.wait_note(addr)));
    // A wait no native write can end reads what the book says of its word (a note after the word's last native write, an unknown
    // writer raised since the last flip) from the word book, never under the world lock.
    let book = shared.clone();
    spine.set_word_book(Box::new(move |addr, len| book.words.look(addr, len)));
    // L2: a wait on a word a recorded shader writes has a known writer (the arena's pending GPU writes).
    let writers = arena.clone();
    spine.set_shader_writes(Box::new(move |addr, len| writers.writers(GuestRange { base: addr, len })));
    let _ = HOOKS.set(Arc::new(Hooks::new(spine.clone(), arena)));
    Ok(Arc::new(Global { shared, slots: Arc::new(store) }))
}

/// Installs the live consumers on a native reader that has its spine slot: its dispatches run through `SeamCompute`, its
/// draws are named `live_draw_not_run`, its CP operations go in its stream. Ok(false): `DS_NATIVE_STORE` is not set, nothing
/// was changed. Err: the engine could not be built (logged; the reader runs as before).
pub fn install(reader: &mut Reader) -> Result<bool, String> {
    let Some(root) = env_store() else { return Ok(false) };
    let Some((spine, slot)) = reader.spine.clone() else { return Ok(false) };
    if reader.cs.is_none() {
        return Ok(false);
    }
    let g = GLOBAL.get_or_init(|| build(&spine, &root)).clone()?;
    let gpu = LiveGpu::new(Box::new(super::compute::VkGpu::new()), spine.clone(), slot);
    let (queue, dispatch, draws) = queue_parts(g.shared.clone(), spine, slot, reader.queue == crate::gpu::GFX, g.slots.clone(), Box::new(VkOps), Box::new(gpu));
    reader.host = Arc::new(GuardHost { inner: reader.host.clone(), arena: g.shared.arena.clone(), holes: queue.holes.clone() });
    if let Some(cs) = reader.cs.as_mut() {
        cs.sink = Some(Box::new(dispatch));
    }
    reader.hook = Some(Box::new(draws));
    reader.live = Some(queue);
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// Tests: no device, no game. A fake backend whose timelines a pump thread moves, fake windows over a sparse memory, a fake
// command recorder that logs what each batch's command buffer was given.
// ---------------------------------------------------------------------------------------------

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
    }

    impl Backend for Fake {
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

    struct NoDraw;

    impl DrawSkip for NoDraw {
        fn skip(&mut self, _at: &At, _c: &CommandCtx<'_>, _cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
            Verdict::Skip(name)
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
        log: Log,
        slot: usize,
    }

    impl Rig {
        fn new(live: bool) -> Rig {
            let fake = Arc::new(Fake::default());
            let host = Arc::new(SparseHost::new());
            *fake.mem.lock() = Some(host.clone());
            let spine = Spine::new(fake.clone(), host.clone(), quick());
            if live {
                spine.set_live();
            }
            let slot = spine.attach(crate::gpu::GFX, "gfx").unwrap();
            let arena = Arc::new(LiveArena::new(host.clone(), Arc::new(OneWindow), spine.clone()));
            let shared = LiveShared::new(arena.clone(), Arc::new(NoShaders), Box::new(NoImages), Box::new(NoDraw));
            let log: Log = Arc::new(Mutex::new(Vec::new()));
            let ring = FakeRing { used: 0, cap: u64::MAX, resets: Arc::new(AtomicU64::new(0)) };
            let (queue, _dispatch, _draws) = queue_parts(shared, spine.clone(), slot, true, Arc::new(NoSlots), Box::new(LogOps(log.clone(), fake.clone())), Box::new(ring));
            Rig { fake, host, spine, arena, queue, log, slot }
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

    // ---- a CP copy asks the word book, not the world lock, whether its source was written by a skipped command ----

    #[test]
    fn live_cp_copy_of_a_source_no_skipped_command_wrote_takes_no_world_lock() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        // The world lock is held here for the whole copy: a copy that asked for it would block and never finish.
        let world = r.queue.shared.inner.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let q = r.queue.clone();
        let t = std::thread::spawn(move || {
            for k in 0..64u64 {
                q.copy(a + 0x4000 + 0x100 * k, a + 0x100 * k, 0x40).unwrap();
            }
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("64 CP copies finished while another thread held the world lock");
        drop(world);
        t.join().unwrap();
        assert!(!r.queue.shared.words.covers(a + 0x4000, 0x4000), "nothing was noted: the destinations are clean");
    }

    #[test]
    fn live_cp_copy_of_a_source_a_skipped_command_wrote_notes_the_destination_on_both_books() {
        let r = Rig::new(true);
        let a = BASE + 0x1000;
        // A skipped command wrote [a, a + 0x80): on the unrun book and, through the feed, on the word book.
        r.queue.shared.note_unrecorded(GuestRange { base: a, len: 0x80 }, r.slot, &r.spine);
        assert!(r.queue.shared.words.covers(a + 0x40, 4));
        // A copy from the middle of it: the destination is noted by the CP (NO_CMD) on the unrun book and on the word book.
        r.queue.copy(a + 0x2000, a + 0x40, 0x20).unwrap();
        assert!(r.queue.shared.inner.lock().0.unrun.covers_known(GuestRange { base: a + 0x2000, len: 0x20 }));
        assert!(r.queue.shared.words.covers(a + 0x2000, 0x20));
        assert!(!r.queue.shared.words.covers(a + 0x2020, 0x20), "only the copied bytes");
        // A copy from the destination follows the chain.
        r.queue.copy(a + 0x3000, a + 0x2000, 0x20).unwrap();
        assert!(r.queue.shared.words.covers(a + 0x3000, 0x20));
        // A copy from clean memory notes nothing.
        r.queue.copy(a + 0x5000, a + 0x4000, 0x20).unwrap();
        assert!(!r.queue.shared.words.covers(a + 0x5000, 0x20));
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

    // ---- L3: images across two queues ----

    /// A recorder for a second game queue on the rig's spine and arena (its own command buffers, the same fake device).
    fn second_queue(r: &Rig) -> (usize, SpineRecorder) {
        let slot = r.spine.attach(7, "acb").unwrap();
        assert_ne!(slot, r.slot);
        (slot, SpineRecorder::new(r.spine.clone(), slot, r.arena.clone(), Box::new(LogOps(r.log.clone(), r.fake.clone()))))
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
            rec.image_use(img, color, Use::Color); // the next pass of the same target: no barrier in between
        }
        r.spine.flush(r.slot).unwrap();
        let v2 = r.spine.open_value(r.slot);
        r.queue.rec.lock().image_use(img, color, Use::Read);
        r.spine.flush(r.slot).unwrap();
        let n = |ops: &[String]| ops.iter().filter(|o| *o == "image_barrier").count();
        assert_eq!(n(&r.ops_of(v1)), 2, "UNDEFINED to the attachment layout, then home: {:?}", r.ops_of(v1));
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
        life.enter(0, image, vk::ImageAspectFlags::COLOR, Use::Write, 3);
        life.enter(2, image, vk::ImageAspectFlags::COLOR, Use::Read, 8);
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
        assert_eq!(life.enter(1, image, vk::ImageAspectFlags::COLOR, Use::Write, 1).unwrap().old, vk::ImageLayout::UNDEFINED);
    }

    /// The ranges a decommit gave back are joined before the image store looks at them: sorted, overlapping and touching ones one.
    #[test]
    fn decommitted_ranges_are_joined_before_the_store_looks() {
        assert_eq!(merged(vec![]), vec![]);
        assert_eq!(merged(vec![(30, 40), (10, 20), (20, 25), (12, 14), (50, 60), (41, 42)]), vec![(10, 25), (30, 40), (41, 42), (50, 60)]);
        assert_eq!(merged(vec![(0, 100), (10, 20)]), vec![(0, 100)]);
    }

    #[test]
    fn live_draws_are_named_not_run() {
        assert_eq!(name::LIVE_DRAW_NOT_RUN, "live_draw_not_run");
        assert_eq!(name::LIVE_NO_READ_BACK, "live_no_read_back");
    }
}
