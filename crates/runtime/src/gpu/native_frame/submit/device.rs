//! The thin Vulkan side of lane S: one timeline semaphore and one command-pool ring per game queue, and the calls that
//! submit, count and wait. Every rule (order, values, labels, waits, complete_through) is in the device-free core
//! (`super`); this file only turns its `Backend` calls into Vulkan calls. No unit test runs it (no test device): it is
//! checked by the build and by the wave 2 boot's rows. Two parts are pure and have unit tests: the queue family
//! (`family`) and the end-of-batch host barrier's masks (`hostbarrier`, tested in `devpure_tests`).
//!
//! Mapping onto VkQueues: game graphics goes to the main VkQueue; the 7 compute queues go to the compute-only
//! family's queue when the device has one, else to the main VkQueue. Several game queues share a VkQueue; their
//! timelines stay separate. A VkQueue's lock is taken only around vkQueueSubmit2.

use super::family::{self, FALLBACK_NAME};
use crate::gpu::native_frame::hostlife::vk_lost;
use super::{Backend, BackendError, CmdId, MAX_QUEUES, RING, SubmitItem, name};
use crate::gpu::vk::{Ctx, try_ctx};
use ash::vk::{self, Handle};
use parking_lot::Mutex;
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
}

fn map(e: vk::Result, what: &'static str) -> BackendError {
    if e == vk::Result::ERROR_DEVICE_LOST {
        BackendError::DeviceLost
    } else {
        crate::error!("native_frame submit: {what}: {e}");
        BackendError::Failed(what)
    }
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
        }
        crate::info!("native_frame submit: {MAX_QUEUES} timelines, {RING} command pools each; compute queues on {}", if ctx.compute.is_some() { "the compute family's queue" } else { "the main queue (fallback no_compute_family)" });
        Ok(VkBackend { ctx, sems, pools })
    }

    fn on_compute(ctx: &Ctx, slot: usize) -> bool {
        family::on_compute(slot, ctx.compute.as_ref().map(|c| c.family))
    }

    fn family(ctx: &Ctx, slot: usize) -> u32 {
        family::family_for(slot, ctx.queue_family, ctx.compute.as_ref().map(|c| c.family))
    }
}

impl Backend for VkBackend {
    fn reset_pool(&self, slot: usize, pool: usize) -> Result<(), BackendError> {
        let mut p = self.pools[slot][pool].lock();
        unsafe { self.ctx.device.reset_command_pool(p.pool, vk::CommandPoolResetFlags::empty()) }.map_err(|e| map(e, "vkResetCommandPool"))?;
        p.next = 0;
        Ok(())
    }

    fn begin_cmd(&self, slot: usize, pool: usize) -> Result<CmdId, BackendError> {
        let mut p = self.pools[slot][pool].lock();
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
                    let cb = vk::CommandBuffer::from_raw(raw);
                    // Vulkan 1.3 synchronization2: a memory dependency from every earlier write of this batch (a shader or a
                    // transfer) to the HOST stage makes it available to host reads and writes of the imported memory once
                    // the batch's signal (the timeline value, which the completion thread waits for) has passed. The label
                    // the game waits on is written by the CPU after that, never before. The masks are `hostbarrier::end_barrier`.
                    if let Some(end) = end_barrier(host_barrier_on()) {
                        let barrier = end.to_vk();
                        let info = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
                        unsafe { self.ctx.device.cmd_pipeline_barrier2(cb, &info) };
                    }
                    unsafe { self.ctx.device.end_command_buffer(cb) }.map_err(|e| map(e, "vkEndCommandBuffer"))?;
                    cbs.push(vec![vk::CommandBufferSubmitInfo::default().command_buffer(cb)]);
                }
                None => cbs.push(Vec::new()),
            }
        }
        // Each batch signals its own value (an empty batch is a signal-only submission).
        let sigs: Vec<[vk::SemaphoreSubmitInfo; 1]> =
            items.iter().map(|it| [vk::SemaphoreSubmitInfo::default().semaphore(self.sems[slot]).value(it.value).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)]).collect();
        let waits: Vec<Vec<vk::SemaphoreSubmitInfo>> = if items.iter().any(|it| it.waits.iter().any(|&v| v != 0)) {
            items.iter().map(|it| {
                it.waits.iter().enumerate().filter(|&(_, &value)| value != 0).map(|(w, &value)| {
                    vk::SemaphoreSubmitInfo::default().semaphore(self.sems[w]).value(value).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                }).collect()
            }).collect()
        } else {
            Vec::new()
        };
        let infos: Vec<vk::SubmitInfo2> = (0..items.len()).map(|k| {
            let waits = waits.get(k).map_or(&[][..], Vec::as_slice);
            vk::SubmitInfo2::default().command_buffer_infos(&cbs[k]).wait_semaphore_infos(waits).signal_semaphore_infos(&sigs[k])
        }).collect();
        let r = if Self::on_compute(self.ctx, slot) {
            let q = self.ctx.compute.as_ref().expect("compute queue").queue.lock();
            unsafe { self.ctx.device.queue_submit2(*q, &infos, vk::Fence::null()) }
        } else {
            let q = self.ctx.queue.lock();
            unsafe { self.ctx.device.queue_submit2(*q, &infos, vk::Fence::null()) }
        };
        r.map_err(|e| map(e, "vkQueueSubmit2"))
    }

    fn value(&self, slot: usize) -> Result<u64, BackendError> {
        unsafe { self.ctx.device.get_semaphore_counter_value(self.sems[slot]) }.map_err(|e| map(e, "vkGetSemaphoreCounterValue"))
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
    fn device_map_lost_is_device_lost_every_other_result_is_failed() {
        // Vulkan spec: VK_ERROR_DEVICE_LOST is the lost logical device (every later call may return it); the spine's `fail` reports it to hostlife.
        assert_eq!(map(vk::Result::ERROR_DEVICE_LOST, "x"), BackendError::DeviceLost);
        for r in [vk::Result::ERROR_OUT_OF_HOST_MEMORY, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, vk::Result::ERROR_INITIALIZATION_FAILED, vk::Result::ERROR_UNKNOWN, vk::Result::TIMEOUT, vk::Result::NOT_READY] {
            assert_eq!(map(r, "x"), BackendError::Failed("x"), "{r:?}");
        }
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
        for call in ["reset_command_pool", "allocate_command_buffers", "begin_command_buffer", "end_command_buffer", "get_semaphore_counter_value", "wait_semaphores", "queue_submit2"] {
            let at = body.find(call).unwrap_or_else(|| panic!("{call}"));
            let line = body[at..].lines().find(|l| l.contains("map(") ).unwrap_or_else(|| panic!("{call} has no map"));
            assert!(line.contains("map(e, \"") || line.contains("map(e,"), "{call}: {line}");
        }
    }
}
