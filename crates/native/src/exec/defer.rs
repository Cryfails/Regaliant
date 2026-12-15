//! The executor's commands recorded on the recording worker (`Exec::defer`; not with a GPU profile,
//! the worker or the submission thread off): in this mode the executor's thread records no Vulkan command itself. Its commands go into
//! a list (`DList`) in the order made, through `Recorder` (the device's own calls, on a command
//! buffer handle that stands for the list, `deferred_cb`), and the recording worker replays each
//! list and records each batch of draws, in order, into one command buffer a submission, which the
//! submission thread submits. The driver's recording was ~20% of the executor's thread at the
//! level load, half of it ending and beginning a command buffer around each batch the worker took
//! (profile run -034057, NATIVE-FINDINGS.md 2026-12-03).

// (The recorder's calls are the device's own, unsafe as theirs.)
#![allow(unsafe_op_in_unsafe_fn)]

use ash::vk;
use ash::vk::Handle;
use std::cell::RefCell;

/// The handle standing for the deferred list (no real command buffer's).
const DEFER_RAW: u64 = 0xD5EF_E44E_D0C0_0001;

/// The command buffer handle the executor records into in deferred mode.
pub(crate) fn deferred_cb() -> vk::CommandBuffer {
    vk::CommandBuffer::from_raw(DEFER_RAW)
}

pub(crate) fn is_deferred(cb: vk::CommandBuffer) -> bool {
    cb.as_raw() == DEFER_RAW
}

/// Work recorded by a hook at its place among the executor's commands (`Exec::hook`, the
/// upscalers' evaluations): called with the command buffer being recorded then, on the recording
/// worker when the recording is deferred.
pub type Hook = Box<dyn FnOnce(vk::CommandBuffer) + Send>;

/// The commands the executor records outside its batches of draws: on the device (recorded at
/// once) or on the `Recorder` (into its list when the command buffer is `deferred_cb`).
#[allow(clippy::too_many_arguments)]
pub(crate) trait Cmds {
    unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, regions: &[vk::BufferCopy]);
    unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags, dep: vk::DependencyFlags, mb: &[vk::MemoryBarrier<'_>], bb: &[vk::BufferMemoryBarrier<'_>], ib: &[vk::ImageMemoryBarrier<'_>]);
    unsafe fn cmd_fill_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, size: u64, data: u32);
    unsafe fn cmd_update_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, data: &[u8]);
    unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, off: u32, data: &[u8]);
    unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline);
    unsafe fn cmd_bind_descriptor_sets(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, sets: &[vk::DescriptorSet], dynamic: &[u32]);
    unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32);
    unsafe fn cmd_dispatch_indirect(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64);
    unsafe fn cmd_copy_buffer_to_image(&self, cb: vk::CommandBuffer, buf: vk::Buffer, img: vk::Image, layout: vk::ImageLayout, regions: &[vk::BufferImageCopy]);
    unsafe fn cmd_copy_image_to_buffer(&self, cb: vk::CommandBuffer, img: vk::Image, layout: vk::ImageLayout, buf: vk::Buffer, regions: &[vk::BufferImageCopy]);
    unsafe fn cmd_copy_image(&self, cb: vk::CommandBuffer, src: vk::Image, sl: vk::ImageLayout, dst: vk::Image, dl: vk::ImageLayout, regions: &[vk::ImageCopy]);
    unsafe fn cmd_clear_color_image(&self, cb: vk::CommandBuffer, img: vk::Image, layout: vk::ImageLayout, color: &vk::ClearColorValue, ranges: &[vk::ImageSubresourceRange]);
    unsafe fn cmd_clear_depth_stencil_image(&self, cb: vk::CommandBuffer, img: vk::Image, layout: vk::ImageLayout, value: &vk::ClearDepthStencilValue, ranges: &[vk::ImageSubresourceRange]);
    unsafe fn cmd_write_timestamp(&self, cb: vk::CommandBuffer, stage: vk::PipelineStageFlags, pool: vk::QueryPool, query: u32);
    unsafe fn cmd_reset_query_pool(&self, cb: vk::CommandBuffer, pool: vk::QueryPool, first: u32, count: u32);
}

impl Cmds for ash::Device {
    unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, regions: &[vk::BufferCopy]) {
        ash::Device::cmd_copy_buffer(self, cb, src, dst, regions)
    }
    unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags, dep: vk::DependencyFlags, mb: &[vk::MemoryBarrier<'_>], bb: &[vk::BufferMemoryBarrier<'_>], ib: &[vk::ImageMemoryBarrier<'_>]) {
        ash::Device::cmd_pipeline_barrier(self, cb, src, dst, dep, mb, bb, ib)
    }
    unsafe fn cmd_fill_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, size: u64, data: u32) {
        ash::Device::cmd_fill_buffer(self, cb, buf, off, size, data)
    }
    unsafe fn cmd_update_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, data: &[u8]) {
        ash::Device::cmd_update_buffer(self, cb, buf, off, data)
    }
    unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, off: u32, data: &[u8]) {
        ash::Device::cmd_push_constants(self, cb, layout, stages, off, data)
    }
    unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        ash::Device::cmd_bind_pipeline(self, cb, bp, p)
    }
    unsafe fn cmd_bind_descriptor_sets(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, sets: &[vk::DescriptorSet], dynamic: &[u32]) {
        ash::Device::cmd_bind_descriptor_sets(self, cb, bp, layout, first, sets, dynamic)
    }
    unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        ash::Device::cmd_dispatch(self, cb, x, y, z)
    }
    unsafe fn cmd_dispatch_indirect(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64) {
        ash::Device::cmd_dispatch_indirect(self, cb, buf, off)
    }
    unsafe fn cmd_copy_buffer_to_image(&self, cb: vk::CommandBuffer, buf: vk::Buffer, img: vk::Image, layout: vk::ImageLayout, regions: &[vk::BufferImageCopy]) {
        ash::Device::cmd_copy_buffer_to_image(self, cb, buf, img, layout, regions)
    }
    unsafe fn cmd_copy_image_to_buffer(&self, cb: vk::CommandBuffer, img: vk::Image, layout: vk::ImageLayout, buf: vk::Buffer, regions: &[vk::BufferImageCopy]) {
        ash::Device::cmd_copy_image_to_buffer(self, cb, img, layout, buf, regions)
    }
    unsafe fn cmd_copy_image(&self, cb: vk::CommandBuffer, src: vk::Image, sl: vk::ImageLayout, dst: vk::Image, dl: vk::ImageLayout, regions: &[vk::ImageCopy]) {
        ash::Device::cmd_copy_image(self, cb, src, sl, dst, dl, regions)
    }
    unsafe fn cmd_clear_color_image(&self, cb: vk::CommandBuffer, img: vk::Image, layout: vk::ImageLayout, color: &vk::ClearColorValue, ranges: &[vk::ImageSubresourceRange]) {
        ash::Device::cmd_clear_color_image(self, cb, img, layout, color, ranges)
    }
    unsafe fn cmd_clear_depth_stencil_image(&self, cb: vk::CommandBuffer, img: vk::Image, layout: vk::ImageLayout, value: &vk::ClearDepthStencilValue, ranges: &[vk::ImageSubresourceRange]) {
        ash::Device::cmd_clear_depth_stencil_image(self, cb, img, layout, value, ranges)
    }
    unsafe fn cmd_write_timestamp(&self, cb: vk::CommandBuffer, stage: vk::PipelineStageFlags, pool: vk::QueryPool, query: u32) {
        ash::Device::cmd_write_timestamp(self, cb, stage, pool, query)
    }
    unsafe fn cmd_reset_query_pool(&self, cb: vk::CommandBuffer, pool: vk::QueryPool, first: u32, count: u32) {
        ash::Device::cmd_reset_query_pool(self, cb, pool, first, count)
    }
}

/// A buffer memory barrier as data (`vk::BufferMemoryBarrier` without its chain).
#[derive(Clone, Copy)]
struct BufBar {
    src: vk::AccessFlags,
    dst: vk::AccessFlags,
    qsrc: u32,
    qdst: u32,
    buf: vk::Buffer,
    off: u64,
    size: u64,
}

/// An image memory barrier as data (`vk::ImageMemoryBarrier` without its chain).
#[derive(Clone, Copy)]
struct ImgBar {
    src: vk::AccessFlags,
    dst: vk::AccessFlags,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    qsrc: u32,
    qdst: u32,
    img: vk::Image,
    range: vk::ImageSubresourceRange,
}

/// A command of the list; its slices in the list's arrays by (start, count).
#[derive(Clone, Copy)]
enum DCmd {
    CopyBuffer { src: vk::Buffer, dst: vk::Buffer, at: u32, n: u32 },
    Barrier { src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags, dep: vk::DependencyFlags, mb: (u32, u32), bb: (u32, u32), ib: (u32, u32) },
    Fill { buf: vk::Buffer, off: u64, size: u64, data: u32 },
    Update { buf: vk::Buffer, off: u64, at: u32, n: u32 },
    Push { layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, off: u32, at: u32, n: u32 },
    BindPipeline { bp: vk::PipelineBindPoint, p: vk::Pipeline },
    BindSets { bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, sets: (u32, u32), dynamic: (u32, u32) },
    Dispatch([u32; 3]),
    DispatchIndirect { buf: vk::Buffer, off: u64 },
    BufToImg { buf: vk::Buffer, img: vk::Image, layout: vk::ImageLayout, at: u32, n: u32 },
    ImgToBuf { img: vk::Image, layout: vk::ImageLayout, buf: vk::Buffer, at: u32, n: u32 },
    CopyImage { src: vk::Image, sl: vk::ImageLayout, dst: vk::Image, dl: vk::ImageLayout, at: u32, n: u32 },
    ClearColor { img: vk::Image, layout: vk::ImageLayout, color: vk::ClearColorValue, at: u32, n: u32 },
    ClearDepth { img: vk::Image, layout: vk::ImageLayout, value: vk::ClearDepthStencilValue, at: u32, n: u32 },
    Timestamp { stage: vk::PipelineStageFlags, pool: vk::QueryPool, query: u32 },
    ResetQueries { pool: vk::QueryPool, first: u32, count: u32 },
    Checkpoint(u64),
    Marker { stage: vk::PipelineStageFlags, buf: vk::Buffer, off: u64, value: u32 },
    BeginCond { buf: vk::Buffer, off: u64 },
    EndCond,
    /// A label range's start, named by its program (`crate::gpu::labels`), and its end.
    Label(u64),
    LabelEnd,
    /// A hook's work (`DList::hooks`' entry).
    Hook(u32),
}

/// Begins a label range named `cs <hash>` (`crate::gpu::labels`).
unsafe fn label_begin(cb: vk::CommandBuffer, hash: u64) {
    if let Some(l) = crate::gpu::LABEL_FNS.get() {
        let name = std::ffi::CString::new(format!("cs {hash:016x}")).unwrap_or_default();
        l.cmd_begin_debug_utils_label(cb, &vk::DebugUtilsLabelEXT::default().label_name(&name));
    }
}

unsafe fn label_end(cb: vk::CommandBuffer) {
    if let Some(l) = crate::gpu::LABEL_FNS.get() {
        l.cmd_end_debug_utils_label(cb);
    }
}

/// The executor's commands in order, with the data their slices hold.
#[derive(Default)]
pub(crate) struct DList {
    cmds: Vec<DCmd>,
    copies: Vec<vk::BufferCopy>,
    mbs: Vec<(vk::AccessFlags, vk::AccessFlags)>,
    bbs: Vec<BufBar>,
    ibs: Vec<ImgBar>,
    bytes: Vec<u8>,
    sets: Vec<vk::DescriptorSet>,
    words: Vec<u32>,
    bimgs: Vec<vk::BufferImageCopy>,
    icopies: Vec<vk::ImageCopy>,
    ranges: Vec<vk::ImageSubresourceRange>,
    /// The hooks' work, each taken when the list is replayed.
    hooks: Vec<std::sync::Mutex<Option<Hook>>>,
}

fn span<T: Clone>(v: &mut Vec<T>, s: &[T]) -> (u32, u32) {
    let at = v.len() as u32;
    v.extend_from_slice(s);
    (at, s.len() as u32)
}

fn span_iter<T>(v: &mut Vec<T>, it: impl Iterator<Item = T>) -> (u32, u32) {
    let at = v.len();
    v.extend(it);
    (at as u32, (v.len() - at) as u32)
}

fn sl<T>(v: &[T], (at, n): (u32, u32)) -> &[T] {
    &v[at as usize..(at + n) as usize]
}

impl DList {
    pub(crate) fn len(&self) -> usize {
        self.cmds.len()
    }

    /// Records the list into `cb` on `d` (conditional rendering, checkpoints and buffer markers where
    /// given).
    ///
    /// # Safety
    /// `cb` is being recorded, and every handle in the list is alive.
    pub(crate) unsafe fn replay(&self, d: &ash::Device, cond: Option<&ash::ext::conditional_rendering::Device>, ckpt: Option<&ash::nv::device_diagnostic_checkpoints::Device>, mark: Option<&ash::amd::buffer_marker::Device>, cb: vk::CommandBuffer) {
        for c in &self.cmds {
            match *c {
                DCmd::CopyBuffer { src, dst, at, n } => d.cmd_copy_buffer(cb, src, dst, sl(&self.copies, (at, n))),
                // (A barrier of one memory barrier or none, nearly all of them, without the heap.)
                DCmd::Barrier { src, dst, dep, mb, bb: (_, 0), ib: (_, 0) } if mb.1 <= 1 => {
                    let one = sl(&self.mbs, mb).first().map(|&(s, t)| vk::MemoryBarrier::default().src_access_mask(s).dst_access_mask(t));
                    d.cmd_pipeline_barrier(cb, src, dst, dep, one.as_slice(), &[], &[]);
                }
                DCmd::Barrier { src, dst, dep, mb, bb, ib } => {
                    let mbs: Vec<vk::MemoryBarrier> = sl(&self.mbs, mb).iter().map(|&(s, t)| vk::MemoryBarrier::default().src_access_mask(s).dst_access_mask(t)).collect();
                    let bbs: Vec<vk::BufferMemoryBarrier> = sl(&self.bbs, bb).iter().map(|b| vk::BufferMemoryBarrier::default().src_access_mask(b.src).dst_access_mask(b.dst).src_queue_family_index(b.qsrc).dst_queue_family_index(b.qdst).buffer(b.buf).offset(b.off).size(b.size)).collect();
                    let ibs: Vec<vk::ImageMemoryBarrier> = sl(&self.ibs, ib).iter().map(|b| vk::ImageMemoryBarrier::default().src_access_mask(b.src).dst_access_mask(b.dst).old_layout(b.old).new_layout(b.new).src_queue_family_index(b.qsrc).dst_queue_family_index(b.qdst).image(b.img).subresource_range(b.range)).collect();
                    d.cmd_pipeline_barrier(cb, src, dst, dep, &mbs, &bbs, &ibs);
                }
                DCmd::Fill { buf, off, size, data } => d.cmd_fill_buffer(cb, buf, off, size, data),
                DCmd::Update { buf, off, at, n } => d.cmd_update_buffer(cb, buf, off, sl(&self.bytes, (at, n))),
                DCmd::Push { layout, stages, off, at, n } => d.cmd_push_constants(cb, layout, stages, off, sl(&self.bytes, (at, n))),
                DCmd::BindPipeline { bp, p } => d.cmd_bind_pipeline(cb, bp, p),
                DCmd::BindSets { bp, layout, first, sets, dynamic } => d.cmd_bind_descriptor_sets(cb, bp, layout, first, sl(&self.sets, sets), sl(&self.words, dynamic)),
                DCmd::Dispatch([x, y, z]) => d.cmd_dispatch(cb, x, y, z),
                DCmd::DispatchIndirect { buf, off } => d.cmd_dispatch_indirect(cb, buf, off),
                DCmd::BufToImg { buf, img, layout, at, n } => d.cmd_copy_buffer_to_image(cb, buf, img, layout, sl(&self.bimgs, (at, n))),
                DCmd::ImgToBuf { img, layout, buf, at, n } => d.cmd_copy_image_to_buffer(cb, img, layout, buf, sl(&self.bimgs, (at, n))),
                DCmd::CopyImage { src, sl: sly, dst, dl, at, n } => d.cmd_copy_image(cb, src, sly, dst, dl, sl(&self.icopies, (at, n))),
                DCmd::ClearColor { img, layout, color, at, n } => d.cmd_clear_color_image(cb, img, layout, &color, sl(&self.ranges, (at, n))),
                DCmd::ClearDepth { img, layout, value, at, n } => d.cmd_clear_depth_stencil_image(cb, img, layout, &value, sl(&self.ranges, (at, n))),
                DCmd::Timestamp { stage, pool, query } => d.cmd_write_timestamp(cb, stage, pool, query),
                DCmd::ResetQueries { pool, first, count } => d.cmd_reset_query_pool(cb, pool, first, count),
                DCmd::Checkpoint(m) => {
                    if let Some(c) = ckpt {
                        c.cmd_set_checkpoint(cb, m as usize as *const std::ffi::c_void);
                    }
                }
                DCmd::Marker { stage, buf, off, value } => {
                    if let Some(m) = mark {
                        m.cmd_write_buffer_marker(cb, stage, buf, off, value);
                    }
                }
                DCmd::BeginCond { buf, off } => {
                    if let Some(c) = cond {
                        let info = vk::ConditionalRenderingBeginInfoEXT::default().buffer(buf).offset(off);
                        (c.fp().cmd_begin_conditional_rendering_ext)(cb, &info);
                    }
                }
                DCmd::EndCond => {
                    if let Some(c) = cond {
                        (c.fp().cmd_end_conditional_rendering_ext)(cb);
                    }
                }
                DCmd::Label(h) => label_begin(cb, h),
                DCmd::LabelEnd => label_end(cb),
                DCmd::Hook(i) => {
                    let f = self.hooks.get(i as usize).and_then(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take());
                    if let Some(f) = f {
                        f(cb);
                    }
                }
            }
        }
    }
}

/// The executor's recorder: the device's calls, recorded at once on a real command buffer and
/// into the list on `deferred_cb`.
pub(crate) struct Recorder {
    device: ash::Device,
    cond: Option<ash::ext::conditional_rendering::Device>,
    ckpt: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    marker: Option<ash::amd::buffer_marker::Device>,
    list: RefCell<DList>,
    early: EarlyLists,
    early_cuts: u64,
    pub(super) submit_idle: SubmitIdle,
}

/// Shared only with this executor's submission thread. Time an empty inbox,
/// excluding all work after dequeue (including host, view and job waits).
#[derive(Clone, Default)]
pub(super) struct SubmitIdle(std::sync::Arc<std::sync::atomic::AtomicU64>);

impl SubmitIdle {
    pub(super) fn recv(&self, rx: &std::sync::mpsc::Receiver<super::QOp>) -> Result<super::QOp, std::sync::mpsc::RecvError> {
        use std::sync::mpsc::{RecvError, TryRecvError};
        match rx.try_recv() {
            Ok(op) => Ok(op),
            Err(TryRecvError::Disconnected) => Err(RecvError),
            Err(TryRecvError::Empty) => {
                let start = std::time::Instant::now();
                let op = rx.recv()?;
                self.0.fetch_add(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                Ok(op)
            }
        }
    }

    fn take_ns(&self) -> u64 {
        self.0.swap(0, std::sync::atomic::Ordering::Relaxed)
    }
}

/// A lane's next signal stays the same across draw batches and lane switches.
/// Zero means no early list yet. Both lanes start signalling at one.
#[derive(Default)]
struct EarlyLists {
    sent_for: [u64; 2],
}

const EARLY_COMMANDS: usize = 128;

impl EarlyLists {
    fn handoff(&mut self, list: &mut DList, lane: usize, signal: u64, worker: &mut super::RecWorker) -> Result<(), String> {
        if self.sent_for[lane] == signal || list.len() < EARLY_COMMANDS || !list.hooks.is_empty() {
            return Ok(());
        }
        // All offsets are local to the owned list. Never detach its side arrays or
        // end the worker's command buffer here. End still supplies the ring prelude.
        self.sent_for[lane] = signal;
        worker.send_deferred(std::mem::take(list), None, lane)
    }
}

impl super::Exec {
    /// Successful early flushes and completed submitter idle intervals in ns.
    /// Sample even on the first report to establish the window's baseline.
    pub fn take_prefix_stats(&mut self) -> (u64, u64) {
        (std::mem::take(&mut self.rc.early_cuts), self.rc.submit_idle.take_ns())
    }

    /// Called at a dirty boundary in cb_in after the pass and its barrier.
    /// No extra pass endings, jobs, timeline values or queue submissions.
    pub(super) fn handoff_deferred(&mut self) -> Result<(), String> {
        if !self.defer || self.gprof.is_some() {
            return Ok(());
        }
        if self.rec_failed {
            return Err("the recording worker is gone".into());
        }
        let signal = self.lane_next_value(self.lane);
        let Some(worker) = self.rec.as_mut() else {
            self.rec_failed = true;
            return Err("no recording worker".into());
        };
        let r = self.rc.early.handoff(self.rc.list.get_mut(), self.lane, signal, worker);
        if r.is_err() {
            // The prefix was moved. Never let a later End submit just its tail.
            self.rec_failed = true;
        }
        r
    }

    /// Consider a normal flush at an explicit full ordering point between
    /// complete lister operations. The caller owns the per-flip budget.
    /// A false result leaves the entire submission open.
    pub fn submit_ordered_prefix(&mut self) -> Result<bool, String> {
        let point = OrderPoint {
            full: self.full_pending(),
            deferred: self.defer && self.cb == Some(deferred_cb()) && !self.rec_failed && self.rec.is_some(),
            profiling: self.gprof.is_some(),
            cross_lane: self.lane != 0 || self.lanes_active() || self.join.is_some() || self.waits.iter().any(Option::is_some),
            rebind: self.bind_after_work,
            wrapped: !self.ring_pending.is_empty(),
            retiring: !self.retire_pending.is_empty() || !self.retire_mem_pending.is_empty() || !self.retire_fn_pending.is_empty(),
            hook: !self.rc.list.get_mut().hooks.is_empty(),
        };
        if !point.eligible(&self.stats, &self.sub_at) {
            return Ok(false);
        }
        let Some(sub) = self.sub.as_ref() else { return Ok(false) };
        if !sub.wants_work() {
            return Ok(false);
        }
        // flush closes the batch/run/stretch, seals ring copies and submits
        // through the usual bind, host-write, view, job and semaphore waits.
        // It clears dirty. Keep the request for cb_mark too: a marker first
        // in the next buffer must leave the full dependency pending after it.
        let result = self.flush();
        self.need_full();
        result?;
        self.rc.early_cuts += 1;
        Ok(true)
    }
}

#[derive(Clone, Copy)]
struct OrderPoint {
    full: bool,
    deferred: bool,
    profiling: bool,
    cross_lane: bool,
    rebind: bool,
    wrapped: bool,
    retiring: bool,
    hook: bool,
}

impl OrderPoint {
    fn eligible(self, s: &super::Stats, prev: &super::SubWhat) -> bool {
        self.full && self.deferred && !self.profiling && !self.cross_lane
            && !self.rebind && !self.wrapped && !self.retiring && !self.hook
            && (s.draws != prev.draws || s.dispatches != prev.dispatches || s.copies != prev.copies
                || s.uploads != prev.uploads || s.fills != prev.fills || s.clears != prev.clears
                || s.import_bytes != prev.import_bytes)
    }
}

impl super::Submitter {
    fn wants_work(&self) -> bool {
        // Exec is the only sender. The worker publishes done just before
        // receiving again, after *all* waits and the driver call for each
        // operation. Equality excludes both queued and currently blocked work.
        self.sent != 0 && self.done.load(std::sync::atomic::Ordering::Acquire) == self.sent
            && self.tx.is_some() && self.err.try_lock().is_ok_and(|e| e.is_none())
    }
}

impl Recorder {
    pub(crate) fn new(device: ash::Device, cond: Option<ash::ext::conditional_rendering::Device>, ckpt: Option<ash::nv::device_diagnostic_checkpoints::Device>, marker: Option<ash::amd::buffer_marker::Device>) -> Recorder {
        Recorder { device, cond, ckpt, marker, list: RefCell::new(DList::default()), early: EarlyLists::default(), early_cuts: 0, submit_idle: SubmitIdle::default() }
    }

    /// The list recorded so far (an empty one in its place).
    pub(crate) fn take(&self) -> DList {
        std::mem::take(&mut *self.list.borrow_mut())
    }

    fn push(&self, f: impl FnOnce(&mut DList) -> DCmd) {
        let mut l = self.list.borrow_mut();
        let c = f(&mut l);
        l.cmds.push(c);
    }

    /// A hook's work: recorded now on a real command buffer, else into the list.
    pub(crate) unsafe fn cmd_hook(&self, cb: vk::CommandBuffer, f: Hook) {
        if is_deferred(cb) {
            self.push(|l| {
                l.hooks.push(std::sync::Mutex::new(Some(f)));
                DCmd::Hook(l.hooks.len() as u32 - 1)
            });
        } else {
            f(cb);
        }
    }

    /// A checkpoint's marker (`Exec::checkpoint`), where the device has checkpoints.
    pub(crate) unsafe fn cmd_set_checkpoint(&self, cb: vk::CommandBuffer, marker: u64) {
        if is_deferred(cb) {
            if self.ckpt.is_some() {
                self.push(|_| DCmd::Checkpoint(marker));
            }
        } else if let Some(c) = &self.ckpt {
            c.cmd_set_checkpoint(cb, marker as usize as *const std::ffi::c_void);
        }
    }

    /// A buffer marker: `value` written at `buf`+`off` once the work before has reached `stage`,
    /// where the device has them.
    pub(crate) unsafe fn cmd_write_marker(&self, cb: vk::CommandBuffer, stage: vk::PipelineStageFlags, buf: vk::Buffer, off: u64, value: u32) {
        if is_deferred(cb) {
            if self.marker.is_some() {
                self.push(|_| DCmd::Marker { stage, buf, off, value });
            }
        } else if let Some(m) = &self.marker {
            m.cmd_write_buffer_marker(cb, stage, buf, off, value);
        }
    }

    /// Conditional rendering on the word at `buf`+`off` (the CP's COND_EXEC), where the device has it.
    pub(crate) unsafe fn cmd_begin_cond(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64) {
        if is_deferred(cb) {
            if self.cond.is_some() {
                self.push(|_| DCmd::BeginCond { buf, off });
            }
        } else if let Some(c) = &self.cond {
            let info = vk::ConditionalRenderingBeginInfoEXT::default().buffer(buf).offset(off);
            (c.fp().cmd_begin_conditional_rendering_ext)(cb, &info);
        }
    }

    pub(crate) unsafe fn cmd_end_cond(&self, cb: vk::CommandBuffer) {
        if is_deferred(cb) {
            if self.cond.is_some() {
                self.push(|_| DCmd::EndCond);
            }
        } else if let Some(c) = &self.cond {
            (c.fp().cmd_end_conditional_rendering_ext)(cb);
        }
    }

    /// A label range named by program `hash` begun (`crate::gpu::labels`), and ended.
    pub(crate) unsafe fn cmd_label(&self, cb: vk::CommandBuffer, hash: u64) {
        if is_deferred(cb) {
            self.push(|_| DCmd::Label(hash));
        } else {
            label_begin(cb, hash);
        }
    }

    pub(crate) unsafe fn cmd_label_end(&self, cb: vk::CommandBuffer) {
        if is_deferred(cb) {
            self.push(|_| DCmd::LabelEnd);
        } else {
            label_end(cb);
        }
    }
}

impl Cmds for Recorder {
    unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, regions: &[vk::BufferCopy]) {
        if !is_deferred(cb) {
            return self.device.cmd_copy_buffer(cb, src, dst, regions);
        }
        self.push(|l| {
            let (at, n) = span(&mut l.copies, regions);
            DCmd::CopyBuffer { src, dst, at, n }
        });
    }
    unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags, dep: vk::DependencyFlags, mb: &[vk::MemoryBarrier<'_>], bb: &[vk::BufferMemoryBarrier<'_>], ib: &[vk::ImageMemoryBarrier<'_>]) {
        if !is_deferred(cb) {
            return self.device.cmd_pipeline_barrier(cb, src, dst, dep, mb, bb, ib);
        }
        self.push(|l| DCmd::Barrier {
            src,
            dst,
            dep,
            mb: span_iter(&mut l.mbs, mb.iter().map(|b| (b.src_access_mask, b.dst_access_mask))),
            bb: span_iter(&mut l.bbs, bb.iter().map(|b| BufBar { src: b.src_access_mask, dst: b.dst_access_mask, qsrc: b.src_queue_family_index, qdst: b.dst_queue_family_index, buf: b.buffer, off: b.offset, size: b.size })),
            ib: span_iter(&mut l.ibs, ib.iter().map(|b| ImgBar { src: b.src_access_mask, dst: b.dst_access_mask, old: b.old_layout, new: b.new_layout, qsrc: b.src_queue_family_index, qdst: b.dst_queue_family_index, img: b.image, range: b.subresource_range })),
        });
    }
    unsafe fn cmd_fill_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, size: u64, data: u32) {
        if !is_deferred(cb) {
            return self.device.cmd_fill_buffer(cb, buf, off, size, data);
        }
        self.push(|_| DCmd::Fill { buf, off, size, data });
    }
    unsafe fn cmd_update_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, data: &[u8]) {
        if !is_deferred(cb) {
            return self.device.cmd_update_buffer(cb, buf, off, data);
        }
        self.push(|l| {
            let (at, n) = span(&mut l.bytes, data);
            DCmd::Update { buf, off, at, n }
        });
    }
    unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, off: u32, data: &[u8]) {
        if !is_deferred(cb) {
            return self.device.cmd_push_constants(cb, layout, stages, off, data);
        }
        self.push(|l| {
            let (at, n) = span(&mut l.bytes, data);
            DCmd::Push { layout, stages, off, at, n }
        });
    }
    unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        if !is_deferred(cb) {
            return self.device.cmd_bind_pipeline(cb, bp, p);
        }
        self.push(|_| DCmd::BindPipeline { bp, p });
    }
    unsafe fn cmd_bind_descriptor_sets(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, sets: &[vk::DescriptorSet], dynamic: &[u32]) {
        if !is_deferred(cb) {
            return self.device.cmd_bind_descriptor_sets(cb, bp, layout, first, sets, dynamic);
        }
        self.push(|l| DCmd::BindSets { bp, layout, first, sets: span(&mut l.sets, sets), dynamic: span(&mut l.words, dynamic) });
    }
    unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        if !is_deferred(cb) {
            return self.device.cmd_dispatch(cb, x, y, z);
        }
        self.push(|_| DCmd::Dispatch([x, y, z]));
    }
    unsafe fn cmd_dispatch_indirect(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64) {
        if !is_deferred(cb) {
            return self.device.cmd_dispatch_indirect(cb, buf, off);
        }
        self.push(|_| DCmd::DispatchIndirect { buf, off });
    }
    unsafe fn cmd_copy_buffer_to_image(&self, cb: vk::CommandBuffer, buf: vk::Buffer, img: vk::Image, layout: vk::ImageLayout, regions: &[vk::BufferImageCopy]) {
        if !is_deferred(cb) {
            return self.device.cmd_copy_buffer_to_image(cb, buf, img, layout, regions);
        }
        self.push(|l| {
            let (at, n) = span(&mut l.bimgs, regions);
            DCmd::BufToImg { buf, img, layout, at, n }
        });
    }
    unsafe fn cmd_copy_image_to_buffer(&self, cb: vk::CommandBuffer, img: vk::Image, layout: vk::ImageLayout, buf: vk::Buffer, regions: &[vk::BufferImageCopy]) {
        if !is_deferred(cb) {
            return self.device.cmd_copy_image_to_buffer(cb, img, layout, buf, regions);
        }
        self.push(|l| {
            let (at, n) = span(&mut l.bimgs, regions);
            DCmd::ImgToBuf { img, layout, buf, at, n }
        });
    }
    unsafe fn cmd_copy_image(&self, cb: vk::CommandBuffer, src: vk::Image, sl: vk::ImageLayout, dst: vk::Image, dl: vk::ImageLayout, regions: &[vk::ImageCopy]) {
        if !is_deferred(cb) {
            return self.device.cmd_copy_image(cb, src, sl, dst, dl, regions);
        }
        self.push(|l| {
            let (at, n) = span(&mut l.icopies, regions);
            DCmd::CopyImage { src, sl, dst, dl, at, n }
        });
    }
    unsafe fn cmd_clear_color_image(&self, cb: vk::CommandBuffer, img: vk::Image, layout: vk::ImageLayout, color: &vk::ClearColorValue, ranges: &[vk::ImageSubresourceRange]) {
        if !is_deferred(cb) {
            return self.device.cmd_clear_color_image(cb, img, layout, color, ranges);
        }
        let color = *color;
        self.push(|l| {
            let (at, n) = span(&mut l.ranges, ranges);
            DCmd::ClearColor { img, layout, color, at, n }
        });
    }
    unsafe fn cmd_clear_depth_stencil_image(&self, cb: vk::CommandBuffer, img: vk::Image, layout: vk::ImageLayout, value: &vk::ClearDepthStencilValue, ranges: &[vk::ImageSubresourceRange]) {
        if !is_deferred(cb) {
            return self.device.cmd_clear_depth_stencil_image(cb, img, layout, value, ranges);
        }
        let value = *value;
        self.push(|l| {
            let (at, n) = span(&mut l.ranges, ranges);
            DCmd::ClearDepth { img, layout, value, at, n }
        });
    }
    unsafe fn cmd_write_timestamp(&self, cb: vk::CommandBuffer, stage: vk::PipelineStageFlags, pool: vk::QueryPool, query: u32) {
        if !is_deferred(cb) {
            return self.device.cmd_write_timestamp(cb, stage, pool, query);
        }
        self.push(|_| DCmd::Timestamp { stage, pool, query });
    }
    unsafe fn cmd_reset_query_pool(&self, cb: vk::CommandBuffer, pool: vk::QueryPool, first: u32, count: u32) {
        if !is_deferred(cb) {
            return self.device.cmd_reset_query_pool(cb, pool, first, count);
        }
        self.push(|_| DCmd::ResetQueries { pool, first, count });
    }
}

#[cfg(test)]
mod tests {
    use super::super::{QOp, RecMsg, RecWorker, RingCopy, RingMarks, Stats, SubWhat, Submitter};
    use super::*;

    fn worker() -> (RecWorker, std::sync::mpsc::Receiver<RecMsg>) {
        let (tx, rx) = std::sync::mpsc::channel();
        (RecWorker { tx, rx: None, next: 7, done: Default::default(), thread: None }, rx)
    }

    fn commands(n: usize) -> DList {
        let mut l = DList::default();
        for i in 0..n {
            l.cmds.push(DCmd::Dispatch([i as u32, 1, 1]));
        }
        l
    }

    #[test]
    fn reccopy_latches_before_worker_and_keeps_the_opening_dependency() {
        use super::super::{full_barrier_on, init_reccopy, set_reccopy};
        use vk::{AccessFlags as A, PipelineStageFlags as S};

        // CPU recording only. The deferred handle routes every command into DList.
        let device = unsafe { ash::Device::load_with(|_| std::ptr::null(), vk::Device::null()) };
        let recorder = Recorder::new(device, None, None, None);
        let cb = deferred_cb();
        let (mut w, rx) = worker();
        let (src, dst) = (vk::Buffer::from_raw(9), vk::Buffer::from_raw(10));
        let regions = vec![
            vk::BufferCopy { src_offset: 3840, dst_offset: 3840, size: 256 },
            vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 512 },
        ];
        let initial = std::env::var("DS_NATIVE_RECCOPY").as_deref() == Ok("1");
        init_reccopy();
        for (lane, enabled) in [(0, initial), (1, !initial)] {
            let copy = RingCopy::new(src, dst, regions.clone());
            let id = w.end(DList::default(), Some(copy), lane).unwrap();
            set_reccopy(!enabled);
            let Ok(RecMsg::End(job, Some(copy), l)) = rx.try_recv() else { panic!("missing copy") };
            assert_eq!((job, l as usize, copy.share_barrier), (id, lane, enabled));
            copy.record(&recorder, cb);
            let pre = recorder.take();
            assert!(matches!(pre.cmds[0], DCmd::CopyBuffer { src: a, dst: b, at: 0, n: 2 } if a == src && b == dst));
            assert_eq!(pre.copies.len(), 2);
            for (a, b) in pre.copies.iter().zip(&regions) {
                assert_eq!((a.src_offset, a.dst_offset, a.size), (b.src_offset, b.dst_offset, b.size));
            }
            if enabled {
                assert_eq!(pre.len(), 1);
            } else {
                assert!(matches!(pre.cmds.as_slice(), [_, DCmd::Barrier { src: S::TRANSFER, dst: S::ALL_COMMANDS, .. }]));
                assert_eq!(pre.mbs, [(A::TRANSFER_WRITE, A::SHADER_READ | A::UNIFORM_READ | A::TRANSFER_READ | A::TRANSFER_WRITE)]);
            }
        }
        full_barrier_on(&recorder, cb);
        let main = recorder.take();
        assert!(matches!(main.cmds.as_slice(), [DCmd::Barrier { src: S::ALL_COMMANDS, dst: S::ALL_COMMANDS, .. }]));
        assert!(main.mbs[0].0.contains(A::TRANSFER_WRITE));
        assert!(main.mbs[0].1.contains(A::SHADER_READ | A::TRANSFER_WRITE | A::MEMORY_READ));
    }

    #[test]
    fn whole_prefix_then_tail_then_one_end_with_ring_copy() {
        let (mut w, rx) = worker();
        let mut early = EarlyLists::default();
        let buf = vk::Buffer::from_raw(9);
        let mut list = commands(EARLY_COMMANDS - 4);
        let (at, n) = span(&mut list.bytes, &[3, 1, 4, 1]);
        list.cmds.push(DCmd::Update { buf, off: 12, at, n });
        list.cmds.push(DCmd::BeginCond { buf, off: 0 });
        list.cmds.push(DCmd::Dispatch([8, 2, 1]));
        list.cmds.push(DCmd::EndCond);
        let data = list.bytes.as_ptr();
        early.handoff(&mut list, 0, 1, &mut w).unwrap();
        assert_eq!(list.len(), 0);
        assert!(list.bytes.is_empty());
        let Ok(RecMsg::List(prefix, 0)) = rx.try_recv() else { panic!("missing prefix") };
        assert_eq!(prefix.bytes.as_ptr(), data);
        assert_eq!(prefix.len(), EARLY_COMMANDS);
        for (i, cmd) in prefix.cmds[..EARLY_COMMANDS - 4].iter().enumerate() {
            assert!(matches!(*cmd, DCmd::Dispatch([x, 1, 1]) if x == i as u32));
        }
        let [DCmd::Update { at, n, .. }, DCmd::BeginCond { .. }, DCmd::Dispatch([8, 2, 1]), DCmd::EndCond] =
            &prefix.cmds[EARLY_COMMANDS - 4..] else { panic!("changed command order") };
        assert_eq!(sl(&prefix.bytes, (*at, *n)), &[3, 1, 4, 1]);
        assert!(rx.try_recv().is_err());

        list.cmds.push(DCmd::Dispatch([17, 1, 1]));
        let copy = RingCopy { src: buf, dst: vk::Buffer::from_raw(10), regions: vec![vk::BufferCopy { src_offset: 256, dst_offset: 256, size: 512 }], share_barrier: false };
        assert_eq!(w.end(list, Some(copy), 0).unwrap(), 7);
        let Ok(RecMsg::List(tail, 0)) = rx.try_recv() else { panic!("missing tail") };
        assert!(matches!(tail.cmds.as_slice(), [DCmd::Dispatch([17, 1, 1])]));
        let Ok(RecMsg::End(7, Some(copy), 0)) = rx.try_recv() else { panic!("missing end") };
        assert_eq!(copy.regions[0].size, 512);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn two_ready_prefixes_end_before_the_tail_and_keep_their_own_ring_regions() {
        let (mut w, rx) = worker();
        let mut early = EarlyLists::default();
        let mut marks = RingMarks::default();
        for signal in [1u64, 2] {
            let mut list = commands(EARLY_COMMANDS);
            list.cmds.push(DCmd::Dispatch([signal as u32, 2, 1]));
            early.handoff(&mut list, 0, signal, &mut w).unwrap();
            assert_eq!(list.len(), 0);
            let offset = (signal - 1) * 512;
            let copy = RingCopy {
                src: vk::Buffer::from_raw(9), dst: vk::Buffer::from_raw(10),
                regions: vec![vk::BufferCopy { src_offset: offset, dst_offset: offset, size: 512 }],
                share_barrier: true,
            };
            let id = w.end(list, Some(copy), 0).unwrap();
            assert_eq!(id, 6 + signal);
            marks.submitted(offset + 512, signal);
            // The next list has not been produced yet, even on the refill.
            let Ok(RecMsg::List(prefix, 0)) = rx.try_recv() else { panic!("missing prefix") };
            assert_eq!(prefix.len(), EARLY_COMMANDS + 1);
            assert!(matches!(prefix.cmds.last(), Some(DCmd::Dispatch([x, 2, 1])) if *x == signal as u32));
            let Ok(RecMsg::End(job, Some(pre), 0)) = rx.try_recv() else { panic!("missing end") };
            assert_eq!(job, id);
            assert_eq!(pre.regions[0].src_offset, offset);
            assert!(rx.try_recv().is_err());
        }
        marks.wrap();
        assert_eq!(marks.need(512), Some(1));
        assert_eq!(marks.need(1024), Some(2));
    }

    #[test]
    fn recorder_lost_after_handoff_fails_even_with_an_empty_tail() {
        let (mut w, rx) = worker();
        let mut list = commands(EARLY_COMMANDS);
        EarlyLists::default().handoff(&mut list, 0, 2, &mut w).unwrap();
        assert!(matches!(rx.try_recv(), Ok(RecMsg::List(_, 0))));
        drop(rx);
        assert_eq!(list.len(), 0);
        assert_eq!(w.end(list, None, 0).unwrap_err(), "the recording worker is gone");
    }

    #[test]
    fn short_and_hook_lists_stay_put_and_budgets_follow_lanes() {
        let (mut w, rx) = worker();
        let mut early = EarlyLists::default();
        let mut list = commands(EARLY_COMMANDS - 1);
        early.handoff(&mut list, 0, 1, &mut w).unwrap();
        assert_eq!(list.len(), EARLY_COMMANDS - 1);
        list.hooks.push(std::sync::Mutex::new(Some(Box::new(|_| panic!("early hook")))));
        list.cmds.push(DCmd::Hook(0));
        early.handoff(&mut list, 0, 1, &mut w).unwrap();
        assert_eq!(list.len(), EARLY_COMMANDS);
        assert!(rx.try_recv().is_err());
        for (lane, signal, send) in [(0, 1, true), (1, 1, true), (0, 1, false), (0, 2, true), (1, 1, false)] {
            let mut list = commands(EARLY_COMMANDS);
            early.handoff(&mut list, lane, signal, &mut w).unwrap();
            assert_eq!(list.len() == 0, send);
            assert_eq!(matches!(rx.try_recv(), Ok(RecMsg::List(_, l)) if l as usize == lane), send);
        }
    }

    #[test]
    fn a_disconnected_recorder_cannot_get_the_same_prefix_twice() {
        let (mut w, rx) = worker();
        drop(rx);
        let mut list = commands(EARLY_COMMANDS);
        let mut early = EarlyLists::default();
        assert_eq!(early.handoff(&mut list, 0, 1, &mut w).unwrap_err(), "the recording worker is gone");
        assert_eq!(list.len(), 0);
        assert_eq!(w.next, 7);
    }

    #[test]
    fn only_a_full_single_lane_point_with_useful_work_can_cut() {
        let ready = OrderPoint {
            full: true, deferred: true, profiling: false, cross_lane: false,
            rebind: false, wrapped: false, retiring: false, hook: false,
        };
        let prev = SubWhat { draws: 2, ..Default::default() };
        let mut stats = Stats { draws: 2, writes: 3, ..Default::default() };
        assert!(!ready.eligible(&stats, &prev)); // only label writes
        stats.dispatches += 1;
        assert!(ready.eligible(&stats, &prev));
        for point in [
            OrderPoint { full: false, ..ready },
            OrderPoint { deferred: false, ..ready },
            OrderPoint { profiling: true, ..ready },
            OrderPoint { cross_lane: true, ..ready },
            OrderPoint { rebind: true, ..ready },
            OrderPoint { wrapped: true, ..ready },
            OrderPoint { retiring: true, ..ready },
            OrderPoint { hook: true, ..ready },
        ] {
            assert!(!point.eligible(&stats, &prev));
        }
    }

    #[test]
    fn dequeue_alone_does_not_request_another_submission() {
        use std::sync::atomic::Ordering;
        let (tx, rx) = std::sync::mpsc::channel();
        let idle = SubmitIdle::default();
        let mut s = Submitter {
            tx: Some(tx), thread: None, sent: 0, done: Default::default(),
            ns: Default::default(), jw: Default::default(), err: Default::default(),
        };
        assert!(!s.wants_work());
        let submit = |value| QOp::Submit {
            queue: vk::Queue::null(), cbs: vec![], waits: vec![],
            sem: vk::Semaphore::null(), value, host: 17, views: 23,
        };
        s.send(submit(1)).unwrap();
        assert!(!s.wants_work());
        assert!(matches!(idle.recv(&rx), Ok(QOp::Submit { value: 1, host: 17, views: 23, .. })));
        assert!(!s.wants_work()); // still waiting on the fill, views or recording job
        s.done.store(1, Ordering::Release);
        assert!(s.wants_work());
        s.send(submit(2)).unwrap();
        assert!(idle.recv(&rx).is_ok());
        *s.err.lock().unwrap() = Some("ERROR_DEVICE_LOST".into());
        s.done.store(2, Ordering::Release);
        assert!(!s.wants_work());
        assert_eq!(s.send(submit(3)).unwrap_err(), "ERROR_DEVICE_LOST");
        assert!(rx.try_recv().is_err());
        drop(s);
        assert!(idle.recv(&rx).is_err());
        assert_eq!(idle.take_ns(), 0); // neither queued work nor shutdown is idle
    }

    #[test]
    fn ring_wrap_waits_for_the_submission_covering_each_region() {
        let mut marks = RingMarks::default();
        marks.submitted(512, 10);
        marks.submitted(1024, 11);
        marks.wrap();
        assert_eq!(marks.need(512), Some(10));
        assert_eq!(marks.need(768), Some(11));
        assert_eq!(marks.need(1280), Some(11));
    }
}
