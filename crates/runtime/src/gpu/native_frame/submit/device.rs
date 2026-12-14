//! The thin Vulkan side of lane S: one timeline semaphore and one command-pool ring per game queue (a pool per frame in flight: it takes
//! every batch of its frame and is reset when the frame's last batch is done), and the calls that submit, count and wait. Every rule (order, values, labels, waits, complete_through) is in the device-free core
//! (`super`); this file only turns its `Backend` calls into Vulkan calls. No unit test runs it (no test device): it is
//! checked by the build and by the wave 2 boot's rows. Two parts are pure and have unit tests: the queue family
//! (`family`) and the end-of-batch host barrier's masks (`hostbarrier`, tested in `devpure_tests`).
//!
//! Mapping onto VkQueues: game graphics goes to the main VkQueue; the 7 compute queues go to the compute-only
//! family's queue when the device has one, else to the main VkQueue. Several game queues share a VkQueue; their
//! timelines stay separate. A VkQueue's lock is taken only around vkQueueSubmit2.

use super::copy_deps::{CopyDependencyHistory, Event as DepEvent, QueueId};
use super::family::{self, FALLBACK_NAME, SIDE_ON_MAIN_NAME, SideQueue};
use super::binds::{BindBatch, ChunkRef};
use super::lossrec::{self, Command, Edges, LossRecord, Operand, PhysicalQueue};
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::resource::{Batch, Timeline};
use super::{Backend, BackendError, CmdId, MAX_QUEUES, RING, Side, SubmitItem, name};
use crate::gpu::vk::{Ctx, try_ctx};
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use hostbarrier::end_barrier;
#[path = "hostbarrier.rs"]
pub mod hostbarrier;
#[cfg(test)]
#[path = "devpure_tests.rs"]
mod devpure_tests;

/// Live consumers record GPU writes into the game's own memory (imported in place): every batch then ends with a barrier to
/// the host. Off (the default) a batch's command buffer is submitted as recorded, as before.
static HOST_BARRIER: AtomicBool = AtomicBool::new(false);

/// Whether the end-of-batch host barrier is on.
pub fn host_barrier_on() -> bool {
    HOST_BARRIER.load(Ordering::Acquire)
}

/// Turns the end-of-batch host barrier on (`live::install`, once, before any batch is recorded).
pub fn set_host_barrier(on: bool) {
    HOST_BARRIER.store(on, Ordering::Release);
}

/// Command buffers made at once when a game queue's frame pool needs another one.
const FRAME_ALLOC_CHUNK: u32 = 16;

struct Pool {
    pool: vk::CommandPool,
    bufs: Vec<vk::CommandBuffer>,
    /// Buffers handed out since the last reset.
    next: usize,
}

pub struct VkBackend {
    ctx: &'static Ctx,
    sems: [vk::Semaphore; MAX_QUEUES],
    pools: Vec<Vec<Mutex<Pool>>>,
    /// The graphics side batches (`side`), per slot that has them (`family::side_family`): a timeline semaphore and a ring of pools of the main
    /// family. A null semaphore and an empty ring: the slot has none.
    side_sems: [vk::Semaphore; MAX_QUEUES],
    side_pools: Vec<Vec<Mutex<Pool>>>,
    /// Which VkQueue of the main family submits the side batches (`family::side_queue`).
    side_queue: SideQueue,
    /// The bind timeline: every `vkQueueBindSparse` batch signals its value, every batch queued after it waits it (`Spine::queue_bind`).
    bind_sem: vk::Semaphore,
    /// The sparse page pool's device-memory chunks by chunk number (`alloc_chunk`); they live as long as the process.
    chunks: Mutex<HashMap<u32, vk::DeviceMemory>>,
    /// `VkPhysicalDeviceTimelineSemaphoreProperties::maxTimelineSemaphoreValueDifference`, read once here: every bind batch's values are checked against
    /// it (`bindcheck::check_timeline`).
    max_timeline_diff: u64,
    copy_dependencies: Option<Arc<CopyDependencyHistory>>,
    loss: &'static LossRecord,
}

fn game_edges(slot: usize, item: &SubmitItem) -> Edges {
    let mut edges = Edges { game: item.waits, bind: item.bind_wait, ..Edges::default() };
    if let Some(value) = item.side_wait {
        edges.side[slot] = value;
    }
    edges
}

fn map(e: vk::Result, what: &'static str) -> BackendError {
    if e != vk::Result::ERROR_DEVICE_LOST {
        crate::error!("native_frame submit: {what}: {e}");
    }
    BackendError::Vulkan { api: what, result: e, item: None }
}

fn map_end(e: vk::Result, value: u64) -> BackendError {
    const API: &str = "vkEndCommandBuffer";
    if e != vk::Result::ERROR_DEVICE_LOST {
        crate::error!("native_frame submit: {API}: {e}");
    }
    BackendError::Vulkan { api: API, result: e, item: Some(value) }
}

impl VkBackend {
    /// Creates the semaphores and pools. Err: the stop name every reader reports.
    pub fn new() -> Result<VkBackend, &'static str> {
        let ctx = try_ctx().ok_or(name::STOP_NO_DEVICE)?;
        let setup = |e: vk::Result, what: &str| {
            crate::error!("native_frame submit: setup: {what}: {e}");
            name::STOP_DEVICE_SETUP
        };
        let mut sems = [vk::Semaphore::null(); MAX_QUEUES];
        let mut pools: Vec<Vec<Mutex<Pool>>> = Vec::new();
        let mut side_sems = [vk::Semaphore::null(); MAX_QUEUES];
        let mut side_pools: Vec<Vec<Mutex<Pool>>> = Vec::new();
        let compute_family = ctx.compute.as_ref().map(|c| c.family);
        for (slot, s) in sems.iter_mut().enumerate() {
            let mut tci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            *s = unsafe { ctx.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tci), None).map_err(vk_lost("vkCreateSemaphore")) }.map_err(|e| setup(e, "timeline semaphore"))?;
            let family = Self::family(ctx, slot);
            let mut ring = Vec::new();
            for _ in 0..RING {
                let pool = unsafe { ctx.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None).map_err(vk_lost("vkCreateCommandPool")) }.map_err(|e| setup(e, "command pool"))?;
                ring.push(Mutex::new(Pool { pool, bufs: Vec::new(), next: 0 }));
            }
            pools.push(ring);
            // The slot's graphics side batches (`side`): only a slot whose family lacks GRAPHICS, on a device whose main family has it.
            let mut side_ring = Vec::new();
            if let Some(sf) = family::side_family(&ctx.queue_family_properties, slot, ctx.queue_family, compute_family) {
                let mut stci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
                side_sems[slot] = unsafe { ctx.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut stci), None).map_err(vk_lost("vkCreateSemaphore")) }.map_err(|e| setup(e, "side timeline semaphore"))?;
                for _ in 0..RING {
                    let pool = unsafe { ctx.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(sf), None).map_err(vk_lost("vkCreateCommandPool")) }.map_err(|e| setup(e, "side command pool"))?;
                    side_ring.push(Mutex::new(Pool { pool, bufs: Vec::new(), next: 0 }));
                }
            }
            side_pools.push(side_ring);
        }
        let side_queue = family::side_queue(ctx.present_queue.is_some());
        if side_pools.iter().any(|r| !r.is_empty()) {
            crate::info!("native_frame submit: graphics side batches for depth and stencil map work of the compute queues, on {}", if side_queue == SideQueue::Second { "the main family's second queue" } else { SIDE_ON_MAIN_NAME });
        }
        let mut btci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let bind_sem = unsafe { ctx.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut btci), None).map_err(vk_lost("vkCreateSemaphore")) }.map_err(|e| setup(e, "bind timeline semaphore"))?;
        crate::info!("native_frame submit: {MAX_QUEUES} timelines, {RING} frame command pools each (a pool takes every batch of its frame); compute queues on {}", if ctx.compute.is_some() { "the compute family's queue" } else { "the main queue (fallback no_compute_family)" });
        let mut tl = vk::PhysicalDeviceTimelineSemaphoreProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut tl);
        unsafe { ctx.instance.get_physical_device_properties2(ctx.pdev, &mut p2) };
        let max_timeline_diff = tl.max_timeline_semaphore_value_difference;
        let copy_dependencies = CopyDependencyHistory::from_env(|| {
            let main = ctx.queue.lock().as_raw();
            let compute = ctx.compute.as_ref().map(|c| c.queue.lock().as_raw());
            std::array::from_fn(|slot| QueueId {
                family: Some(Self::family(ctx, slot)),
                handle: if Self::on_compute(ctx, slot) { compute.expect("compute queue") } else { main },
            })
        });
        Ok(VkBackend { ctx, sems, pools, side_sems, side_pools, side_queue, bind_sem, chunks: Mutex::new(HashMap::new()), max_timeline_diff, copy_dependencies, loss: lossrec::init() })
    }

    fn on_compute(ctx: &Ctx, slot: usize) -> bool {
        family::on_compute(slot, ctx.compute.as_ref().map(|c| c.family))
    }

    fn family(ctx: &Ctx, slot: usize) -> u32 {
        family::family_for(slot, ctx.queue_family, ctx.compute.as_ref().map(|c| c.family))
    }
}

impl Backend for VkBackend {
    fn copy_dependency_history(&self) -> Option<Arc<CopyDependencyHistory>> {
        self.copy_dependencies.clone()
    }

    fn note_opened(&self, slot: usize, value: u64, cmd: CmdId) {
        self.loss.open(Batch { timeline: Timeline::Queue(slot), value }, cmd);
    }

    fn note_side_opened(&self, slot: usize, value: u64, pool: usize) {
        // The spine has reserved this pool. Its last checkout is the side
        // command buffer the caller is about to use.
        let cmd = {
            let p = self.side_pools[slot][pool].lock();
            p.next.checked_sub(1).and_then(|i| p.bufs.get(i)).map(|cb| cb.as_raw())
        };
        if let Some(cmd) = cmd {
            self.loss.open(Batch { timeline: Timeline::GraphicsSide(slot), value }, cmd);
        }
    }

    fn note_closed(&self, slot: usize, item: SubmitItem) {
        self.loss.close(Batch { timeline: Timeline::Queue(slot), value: item.value }, item.cmd, game_edges(slot, &item));
    }

    fn note_cpu_published(&self, slot: usize, value: u64) {
        self.loss.cpu_published(Timeline::Queue(slot), value);
    }

    fn note_wait_barrier(&self, slot: usize, value: u64, cmd: CmdId) {
        let _ = self.loss.emit(Batch { timeline: Timeline::Queue(slot), value }.into(), cmd, Command::named("label barrier"), std::iter::empty(), 0);
    }

    /// Resets a frame pool: every command buffer of it returns to the initial state (its frame's batches are all done) and the pool keeps its
    /// memory for the next frame (no RELEASE_RESOURCES).
    fn reset_pool(&self, slot: usize, pool: usize) -> Result<(), BackendError> {
        let mut p = self.pools[slot][pool].lock();
        unsafe { self.ctx.device.reset_command_pool(p.pool, vk::CommandPoolResetFlags::empty()) }.map_err(|e| map(e, "vkResetCommandPool"))?;
        p.next = 0;
        Ok(())
    }

    fn begin_cmd(&self, slot: usize, pool: usize) -> Result<CmdId, BackendError> {
        let mut p = self.pools[slot][pool].lock();
        if p.next >= p.bufs.len() {
            // A frame pool takes many batches: the buffers are made a chunk at a time and kept across resets (a reset returns them all to the
            // initial state, `reset_pool`), so the allocation calls stop once a frame's batch count has been seen.
            let info = vk::CommandBufferAllocateInfo::default().command_pool(p.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(FRAME_ALLOC_CHUNK);
            let cbs = unsafe { self.ctx.device.allocate_command_buffers(&info) }.map_err(|e| map(e, "vkAllocateCommandBuffers"))?;
            p.bufs.extend(cbs);
        }
        let cb = p.bufs[p.next];
        p.next += 1;
        unsafe { self.ctx.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }.map_err(|e| map(e, "vkBeginCommandBuffer"))?;
        Ok(cb.as_raw())
    }

    fn end_cmd(&self, slot: usize, cmd: CmdId, value: u64) -> Result<(), BackendError> {
        let cb = vk::CommandBuffer::from_raw(cmd);
        let batch = Batch { timeline: Timeline::Queue(slot), value };
        // Vulkan 1.3 synchronization2: a memory dependency from every earlier write of this batch (a shader or a
        // transfer) to the HOST stage makes it available to host reads and writes of the imported memory once
        // the batch's signal (the timeline value, which the completion thread waits for) has passed. The label
        // the game waits on is written by the CPU after that, never before. The masks are `hostbarrier::end_barrier`.
        if let Some(end) = end_barrier(host_barrier_on()) {
            let barrier = end.to_vk();
            let info = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            unsafe { self.ctx.device.cmd_pipeline_barrier2(cb, &info) };
            let _ = self.loss.emit(batch.into(), cmd, Command::named("host barrier"), std::iter::empty(), 0);
        }
        // Vulkan, "Command Pools": a pool is externally synchronized, recording and ending its command buffers included. The pool of this
        // batch takes the next batches of the frame, so the batch is ended here by the thread that closes it (the queue's lock is held), never at
        // `submit`, which another queue's reader can run while this queue records.
        let result = unsafe { self.ctx.device.end_command_buffer(cb) };
        self.loss.end(batch, result);
        result.map_err(|e| map_end(e, value))
    }

    fn wait_barrier(&self, cmd: CmdId) {
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        let info = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
        unsafe { self.ctx.device.cmd_pipeline_barrier2(vk::CommandBuffer::from_raw(cmd), &info) };
    }

    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
        let mut cbs: Vec<Vec<vk::CommandBufferSubmitInfo>> = Vec::with_capacity(items.len());
        for it in items {
            match it.cmd {
                Some(raw) => {
                    // (Already ended, with its host barrier, when its batch closed: `end_cmd`.)
                    let cb = vk::CommandBuffer::from_raw(raw);
                    cbs.push(vec![vk::CommandBufferSubmitInfo::default().command_buffer(cb)]);
                }
                None => cbs.push(Vec::new()),
            }
        }
        // Each batch signals its own value (an empty batch is a signal-only submission).
        let sigs: Vec<[vk::SemaphoreSubmitInfo; 1]> =
            items.iter().map(|it| [vk::SemaphoreSubmitInfo::default().semaphore(self.sems[slot]).value(it.value).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)]).collect();
        let waits: Vec<Vec<vk::SemaphoreSubmitInfo>> = if items.iter().any(|it| it.bind_wait.is_some() || it.side_wait.is_some() || it.waits.iter().any(|&v| v != 0)) {
            items.iter().map(|it| {
                let mut w: Vec<vk::SemaphoreSubmitInfo> = it.waits.iter().enumerate().filter(|&(_, &value)| value != 0).map(|(w, &value)| {
                    vk::SemaphoreSubmitInfo::default().semaphore(self.sems[w]).value(value).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                }).collect();
                // The sparse bind's own timeline: this batch runs after the bind (vkQueueBindSparse is ordered with queue work by semaphores only).
                if let Some(v) = it.bind_wait {
                    w.push(vk::SemaphoreSubmitInfo::default().semaphore(self.bind_sem).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
                }
                // The graphics side batch this batch follows (`side`): the batch runs after it.
                if let Some(v) = it.side_wait {
                    w.push(vk::SemaphoreSubmitInfo::default().semaphore(self.side_sems[slot]).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
                }
                w
            }).collect()
        } else {
            Vec::new()
        };
        let infos: Vec<vk::SubmitInfo2> = (0..items.len()).map(|k| {
            let waits = waits.get(k).map_or(&[][..], Vec::as_slice);
            vk::SubmitInfo2::default().command_buffer_infos(&cbs[k]).wait_semaphore_infos(waits).signal_semaphore_infos(&sigs[k])
        }).collect();
        let submit = |q: vk::Queue| {
            let timeline = Timeline::Queue(slot);
            let queue = QueueId { family: Some(Self::family(self.ctx, slot)), handle: q.as_raw() };
            self.loss.attempt(timeline, items.iter().map(|it| (it.value, it.cmd, game_edges(slot, it))),
                PhysicalQueue { family: queue.family, raw: queue.handle });
            let receipt = self.copy_dependencies.as_ref().and_then(|history| history.reserve(items.len()));
            let result = unsafe { self.ctx.device.queue_submit2(q, &infos, vk::Fence::null()) };
            self.loss.result(timeline, items.iter().map(|it| it.value), result);
            if let Some(receipt) = receipt {
                receipt.finish_batch(|index| match result {
                    Ok(()) => DepEvent::Game { queue, slot, item: items[index], item_count: items.len(), item_index: index },
                    Err(_) => DepEvent::Failed,
                });
            }
            result
        };
        let r = if Self::on_compute(self.ctx, slot) {
            let q = self.ctx.compute.as_ref().expect("compute queue").queue.lock();
            submit(*q)
        } else {
            let q = self.ctx.queue.lock();
            submit(*q)
        };
        r.map_err(|e| map(e, "vkQueueSubmit2"))
    }

    fn side_offered(&self, slot: usize) -> bool {
        self.side_pools.get(slot).is_some_and(|r| !r.is_empty())
    }

    fn side_reset_pool(&self, slot: usize, pool: usize) -> Result<(), BackendError> {
        let mut p = self.side_pools[slot][pool].lock();
        unsafe { self.ctx.device.reset_command_pool(p.pool, vk::CommandPoolResetFlags::empty()) }.map_err(|e| map(e, "vkResetCommandPool"))?;
        p.next = 0;
        Ok(())
    }

    fn side_begin_cmd(&self, slot: usize, pool: usize) -> Result<CmdId, BackendError> {
        let mut p = self.side_pools[slot][pool].lock();
        if p.next >= p.bufs.len() {
            let info = vk::CommandBufferAllocateInfo::default().command_pool(p.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
            let cb = unsafe { self.ctx.device.allocate_command_buffers(&info) }.map_err(|e| map(e, "vkAllocateCommandBuffers"))?[0];
            p.bufs.push(cb);
        }
        let cb = p.bufs[p.next];
        p.next += 1;
        unsafe { self.ctx.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }.map_err(|e| map(e, "vkBeginCommandBuffer"))?;
        Ok(cb.as_raw())
    }

    fn side_submit(&self, slot: usize, side: &Side) -> Result<(), BackendError> {
        let cb = vk::CommandBuffer::from_raw(side.cmd);
        let cmd = Some(side.cmd);
        let timeline = Timeline::GraphicsSide(slot);
        let batch = Batch { timeline, value: side.value };
        let edges = Edges { game: side.waits, bind: side.bind_wait, side_after: Some((slot, side.after)), ..Edges::default() };
        self.loss.close(batch, cmd, edges);
        // The side batch's writes reach the host with the slot's own batches (`submit`): the same end barrier, when the engine runs with it.
        if let Some(end) = end_barrier(host_barrier_on()) {
            let barrier = end.to_vk();
            let info = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            unsafe { self.ctx.device.cmd_pipeline_barrier2(cb, &info) };
            let _ = self.loss.emit(batch.into(), side.cmd, Command::named("host barrier"), std::iter::empty(), 0);
        }
        let result = unsafe { self.ctx.device.end_command_buffer(cb) };
        self.loss.end(batch, result);
        result.map_err(|e| map_end(e, side.value))?;
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
        // After the slot's batch `after`, the other queues' values the side batch's uses need, and the sparse bind.
        let mut waits: Vec<vk::SemaphoreSubmitInfo> = Vec::new();
        if side.after != 0 {
            waits.push(vk::SemaphoreSubmitInfo::default().semaphore(self.sems[slot]).value(side.after).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        for (w, &value) in side.waits.iter().enumerate().filter(|&(_, &v)| v != 0) {
            waits.push(vk::SemaphoreSubmitInfo::default().semaphore(self.sems[w]).value(value).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        if let Some(v) = side.bind_wait {
            waits.push(vk::SemaphoreSubmitInfo::default().semaphore(self.bind_sem).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        let sigs = [vk::SemaphoreSubmitInfo::default().semaphore(self.side_sems[slot]).value(side.value).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let info = [vk::SubmitInfo2::default().command_buffer_infos(&cbs).wait_semaphore_infos(&waits).signal_semaphore_infos(&sigs)];
        let submit = |q: vk::Queue| {
            let queue = QueueId { family: Some(self.ctx.queue_family), handle: q.as_raw() };
            self.loss.attempt(timeline, std::iter::once((side.value, cmd, edges)),
                PhysicalQueue { family: queue.family, raw: queue.handle });
            let receipt = self.copy_dependencies.as_ref().and_then(|history| history.reserve(1));
            let result = unsafe { self.ctx.device.queue_submit2(q, &info, vk::Fence::null()) };
            self.loss.result(timeline, std::iter::once(side.value), result);
            if let Some(receipt) = receipt {
                receipt.finish(match result {
                    Ok(()) => DepEvent::Side { queue, slot, side: *side },
                    Err(_) => DepEvent::Failed,
                });
            }
            result
        };
        let r = match (self.side_queue, self.ctx.present_queue.as_ref()) {
            (SideQueue::Second, Some(pq)) => {
                let q = pq.lock();
                submit(*q)
            }
            _ => {
                let q = self.ctx.queue.lock();
                submit(*q)
            }
        };
        r.map_err(|e| map(e, "vkQueueSubmit2"))
    }

    fn side_value(&self, slot: usize) -> Result<u64, BackendError> {
        let value = unsafe { self.ctx.device.get_semaphore_counter_value(self.side_sems[slot]) }.map_err(|e| map(e, "vkGetSemaphoreCounterValue (side)"))?;
        self.loss.sample(Timeline::GraphicsSide(slot), value);
        Ok(value)
    }

    fn value(&self, slot: usize) -> Result<u64, BackendError> {
        let value = unsafe { self.ctx.device.get_semaphore_counter_value(self.sems[slot]) }.map_err(|e| map(e, "vkGetSemaphoreCounterValue"))?;
        self.loss.sample(Timeline::Queue(slot), value);
        Ok(value)
    }

    fn bind_sparse(&self, batch: &BindBatch) -> Result<(), BackendError> {
        let timeline = Timeline::SparseBind;
        let record_batch = Batch { timeline, value: batch.value };
        let edges = Edges { game: batch.waits, side: batch.side_waits, ..Edges::default() };
        self.loss.close(record_batch, None, edges);
        let chunks = self.chunks.lock();
        let mem = |m: Option<ChunkRef>| -> Result<(vk::DeviceMemory, u64), BackendError> {
            match m {
                None => Ok((vk::DeviceMemory::null(), 0)),
                Some(c) => chunks.get(&c.chunk).map(|&d| (d, c.offset)).ok_or(BackendError::Failed("sparse chunk unknown")),
            }
        };
        // Per image: its block binds (VkSparseImageMemoryBindInfo) and its opaque binds (VkSparseImageOpaqueMemoryBindInfo, the mip tails).
        let mut blocks: Vec<Vec<vk::SparseImageMemoryBind>> = Vec::new();
        let mut opaques: Vec<Vec<vk::SparseMemoryBind>> = Vec::new();
        let mut block_images = Vec::new();
        let mut opaque_images = Vec::new();
        for img in &batch.images {
            let image = vk::Image::from_raw(img.image);
            if !img.blocks.is_empty() {
                let mut v = Vec::with_capacity(img.blocks.len());
                for b in &img.blocks {
                    let (memory, memory_offset) = mem(b.memory)?;
                    v.push(vk::SparseImageMemoryBind {
                        subresource: vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::from_raw(b.aspect), mip_level: b.level, array_layer: b.layer },
                        offset: vk::Offset3D { x: b.offset[0] as i32, y: b.offset[1] as i32, z: b.offset[2] as i32 },
                        extent: vk::Extent3D { width: b.extent[0], height: b.extent[1], depth: b.extent[2] },
                        memory,
                        memory_offset,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    });
                }
                blocks.push(v);
                block_images.push(image);
            }
            if !img.opaque.is_empty() {
                let mut v = Vec::with_capacity(img.opaque.len());
                for o in &img.opaque {
                    let (memory, memory_offset) = mem(o.memory)?;
                    let flags = if o.metadata { vk::SparseMemoryBindFlags::METADATA } else { vk::SparseMemoryBindFlags::empty() };
                    v.push(vk::SparseMemoryBind { resource_offset: o.resource_offset, size: o.size, memory, memory_offset, flags });
                }
                opaques.push(v);
                opaque_images.push(image);
            }
        }
        let image_infos: Vec<vk::SparseImageMemoryBindInfo> = block_images.iter().zip(&blocks).map(|(&i, b)| vk::SparseImageMemoryBindInfo::default().image(i).binds(b)).collect();
        let opaque_infos: Vec<vk::SparseImageOpaqueMemoryBindInfo> = opaque_images.iter().zip(&opaques).map(|(&i, b)| vk::SparseImageOpaqueMemoryBindInfo::default().image(i).binds(b)).collect();
        // The bind waits the newest submitted value of every game queue (the work recorded before it) and signals its own timeline.
        let (mut wait_sems, mut wait_vals): (Vec<vk::Semaphore>, Vec<u64>) = batch.waits.iter().enumerate().filter(|&(_, &v)| v != 0).map(|(w, &v)| (self.sems[w], v)).unzip();
        // The graphics side batches (`side`) submitted before the bind was queued are queue work too: the bind waits them.
        for (w, &v) in batch.side_waits.iter().enumerate().filter(|&(_, &v)| v != 0) {
            wait_sems.push(self.side_sems[w]);
            wait_vals.push(v);
        }
        let signal = [self.bind_sem];
        let signal_vals = [batch.value];
        // `VkTimelineSemaphoreSubmitInfo` rules before the call (`bindcheck::check_timeline`): one counter read per semaphore of the batch, per batch.
        let mut now = Vec::with_capacity(wait_sems.len());
        let mut wait_timelines = batch.waits.iter().enumerate().filter(|&(_, &v)| v != 0).map(|(slot, _)| Timeline::Queue(slot))
            .chain(batch.side_waits.iter().enumerate().filter(|&(_, &v)| v != 0).map(|(slot, _)| Timeline::GraphicsSide(slot)));
        for (&sem, &v) in wait_sems.iter().zip(&wait_vals) {
            let cur = unsafe { self.ctx.device.get_semaphore_counter_value(sem) }.map_err(|e| map(e, "vkGetSemaphoreCounterValue (bind wait)"))?;
            if let Some(waited) = wait_timelines.next() {
                self.loss.sample(waited, cur);
            }
            now.push((cur, v));
        }
        let cur = unsafe { self.ctx.device.get_semaphore_counter_value(self.bind_sem) }.map_err(|e| map(e, "vkGetSemaphoreCounterValue (bind signal)"))?;
        self.loss.sample(timeline, cur);
        crate::gpu::native_frame::images::sparse::bindcheck::check_timeline(wait_sems.len(), &now, signal.len(), &[(cur, batch.value)], self.max_timeline_diff)
            .map_err(BackendError::Failed)?;
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals).signal_semaphore_values(&signal_vals);
        let info = vk::BindSparseInfo::default().wait_semaphores(&wait_sems).signal_semaphores(&signal).image_binds(&image_infos).image_opaque_binds(&opaque_infos).push_next(&mut tl);
        // The queue the device report chose (`SparseOffer::queue_family`, `Ctx::with_sparse_queue`): a queue of a family with `VK_QUEUE_SPARSE_BINDING_BIT`
        // ("queues in this queue family support sparse memory management operations"), called under that queue's lock. None: the offer is not usable.
        self.ctx
            .with_sparse_queue(|q| {
                let queue = QueueId { family: self.ctx.sparse.queue_family, handle: q.as_raw() };
                self.loss.attempt(timeline, std::iter::once((batch.value, None, edges)),
                    PhysicalQueue { family: queue.family, raw: queue.handle });
                let receipt = self.copy_dependencies.as_ref().and_then(|history| history.reserve(1));
                let result = unsafe { self.ctx.device.queue_bind_sparse(q, std::slice::from_ref(&info), vk::Fence::null()) };
                let operands = batch.images.iter().flat_map(|img| {
                    img.blocks.iter().map(move |&bind| Operand::SparseBlock { image: img.image, bind })
                        .chain(img.opaque.iter().map(move |&bind| Operand::SparseOpaque { image: img.image, bind }))
                });
                let operand_count = batch.images.iter().map(|img| img.blocks.len() + img.opaque.len()).sum();
                let _ = self.loss.emit(record_batch.into(), 0, Command::named("vkQueueBindSparse"), operands, operand_count);
                self.loss.result(timeline, std::iter::once(batch.value), result);
                if let Some(receipt) = receipt {
                    receipt.finish(match result {
                        Ok(()) => DepEvent::Bind { queue, value: batch.value, waits: batch.waits, side_waits: batch.side_waits },
                        Err(_) => DepEvent::Failed,
                    });
                }
                result
            })
            .ok_or(BackendError::Failed("no queue binds sparse memory"))?
            .map_err(|e| map(e, "vkQueueBindSparse"))
    }

    fn bind_value(&self) -> Result<u64, BackendError> {
        let value = unsafe { self.ctx.device.get_semaphore_counter_value(self.bind_sem).map_err(vk_lost("vkGetSemaphoreCounterValue")) }.map_err(|e| map(e, "vkGetSemaphoreCounterValue (bind)"))?;
        self.loss.sample(Timeline::SparseBind, value);
        Ok(value)
    }

    fn bind_semaphore(&self) -> Option<vk::Semaphore> {
        Some(self.bind_sem)
    }

    fn alloc_chunk(&self, type_index: u32, chunk: u32, bytes: u64) -> bool {
        let info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(type_index);
        match unsafe { self.ctx.device.allocate_memory(&info, None).map_err(vk_lost("vkAllocateMemory")) } {
            Ok(m) => {
                self.chunks.lock().insert(chunk, m);
                true
            }
            Err(e) => {
                crate::warn!("native_frame submit: sparse page pool chunk {chunk} ({bytes} bytes, memory type {type_index}) refused: {e}");
                false
            }
        }
    }

    fn wait_any(&self, targets: &[(usize, u64)], timeout: Duration) -> Result<(), BackendError> {
        let sems: Vec<vk::Semaphore> = targets.iter().map(|&(s, _)| self.sems[s]).collect();
        let values: Vec<u64> = targets.iter().map(|&(_, v)| v).collect();
        let info = vk::SemaphoreWaitInfo::default().flags(vk::SemaphoreWaitFlags::ANY).semaphores(&sems).values(&values);
        match unsafe { self.ctx.device.wait_semaphores(&info, timeout.as_nanos() as u64) } {
            Ok(()) => Ok(()),
            Err(vk::Result::TIMEOUT) => Ok(()),
            Err(e) => Err(map(e, "vkWaitSemaphores")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_map_preserves_api_result_and_exact_item() {
        let result = vk::Result::ERROR_DEVICE_LOST;
        assert_eq!(
            map_end(result, 4),
            BackendError::Vulkan { api: "vkEndCommandBuffer", result, item: Some(4) },
        );
        assert_eq!(
            map(result, "vkQueueSubmit2"),
            BackendError::Vulkan { api: "vkQueueSubmit2", result, item: None },
        );
        let result = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        assert_eq!(
            map(result, "vkAllocateCommandBuffers"),
            BackendError::Vulkan { api: "vkAllocateCommandBuffers", result, item: None },
        );
    }

    #[test]
    fn device_every_vulkan_result_of_the_backend_goes_through_map() {
        // The backend's calls that can return a Vulkan result all end in `map` (so DeviceLost reaches `Spine::fail`): none returns a raw result to its caller.
        let src = include_str!("device.rs");
        let start = src.find("impl Backend for VkBackend").unwrap();
        // The last `#[cfg(test)]` is this file's own unit tests (the one before the impl is the pure parts' test module).
        let end = src.rfind("#[cfg(test)]").unwrap();
        assert!(end > start, "the unit tests follow the backend impl");
        let body = &src[start..end];
        for call in ["reset_command_pool", "allocate_command_buffers", "begin_command_buffer", "end_command_buffer", "get_semaphore_counter_value", "wait_semaphores", "queue_submit2", "queue_bind_sparse"] {
            let at = body.find(call).unwrap_or_else(|| panic!("{call}"));
            let line = body[at..].lines().find(|l| l.contains("map(") || l.contains("map_end(")).unwrap_or_else(|| panic!("{call} has no map"));
            assert!(line.contains("map(e,") || line.contains("map_end(e,"), "{call}: {line}");
        }
    }
}
