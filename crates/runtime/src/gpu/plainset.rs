//! Descriptors of the engine's small compute helpers (`upmerge`'s merge, merge-up, exposure and mask kernels, `images`' detile kernel)
//! as a device offer (owner G372: a device fact enters only as what the device offers, with a named fallback and a test on made-up
//! reports).
//!
//! Primary source, the Vulkan specification: VK_KHR_push_descriptor adds `vkCmdPushDescriptorSetKHR` and the set layout flag
//! `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR`; an extension's commands and flags are used only if the extension was
//! enabled at device creation (Vulkan, "Extensions": using what is not enabled is undefined), and the device is created with it only
//! where the device's report offers it (`native_frame::setpool::push_offered`, `device_extension`). So each helper asks the one switch
//! (`native_frame::setpool::push_switch`) when it makes its set layout, and records either the push or the fallback:
//!
//! * offered: the layout carries the push flag and the helper pushes its writes (`vkCmdPushDescriptorSetKHR`), as before;
//! * not offered (the named fallback): an ordinary set layout, a set taken from the pools below, written with
//!   `vkUpdateDescriptorSets` (the same bindings, the same writes, `dst_set` aside) and bound with `vkCmdBindDescriptorSets`.
//!
//! The sets live as long as the GPU work that uses them: `vkResetDescriptorPool` frees every set of a pool at once and needs all of
//! them to have finished executing (Vulkan, "Descriptor Pools"). A pool that has given out its sets is put aside and reset once the
//! batches that may use it completed (the retire rule of `upmerge`'s images: `RETIRE_FLIPS` flips after it was put aside, the next
//! batch sequence taken, reset when that sequence is done), then used again.
//!
//! Cost: where the push layout is offered nothing here runs per frame (one bool read per record). Without it one
//! `vkAllocateDescriptorSets` and one `vkUpdateDescriptorSets` per helper dispatch (a few a frame: the upscaler's up to four, a
//! detile submission one), one lock of the ring (taken by the helper record, which is not contended), and once a flip a walk over the
//! pools put aside (a handful) with one `vkResetDescriptorPool` per pool that retired.

use super::native_frame::setpool::{PoolDevice, VkPools};
use ash::vk;
use parking_lot::Mutex;

/// Flips after a pool is put aside before the batch sequence its work came before is taken: far more than a batch takes to be handed
/// over (the review of `upmerge`'s images, 2026-11-24: a flip need not hand the open batch over).
pub(crate) const RETIRE_FLIPS: u64 = 120;

/// Sets a pool holds.
pub(crate) const POOL_SETS: u32 = 32;

/// The most descriptors of one type a set of these helpers holds (the merge has two storage images; the rest have fewer).
const PER_SET_MAX: u32 = 4;

/// The create flags of a helper's set layout under `switch` (`native_frame::setpool::push_switch`): the push layout where the device
/// offers it, an ordinary set layout (no flag) where it does not.
pub(crate) fn layout_flags(switch: bool) -> vk::DescriptorSetLayoutCreateFlags {
    if switch { vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR } else { vk::DescriptorSetLayoutCreateFlags::empty() }
}

/// The pool sizes of one pool: `POOL_SETS` sets of up to `PER_SET_MAX` descriptors of each type the helpers use.
fn pool_sizes() -> Vec<vk::DescriptorPoolSize> {
    [vk::DescriptorType::STORAGE_IMAGE, vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::COMBINED_IMAGE_SAMPLER]
        .into_iter()
        .map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: PER_SET_MAX * POOL_SETS })
        .collect()
}

struct Pool {
    pool: vk::DescriptorPool,
    /// Sets given out since the pool was made or last reset.
    given: u32,
    /// Put aside (full): the flip it happened and the batch sequence its work came before (taken `RETIRE_FLIPS` flips on).
    aside: Option<(u64, Option<u64>)>,
}

/// The helpers' pools of ordinary sets.
#[derive(Default)]
pub(crate) struct Ring {
    pools: Vec<Pool>,
    /// The pool being given from.
    cur: Option<usize>,
    /// The flip the pools put aside were last looked at (once a flip).
    looked: Option<u64>,
}

impl Ring {
    /// Pools put aside whose time came: the batch sequence is taken `RETIRE_FLIPS` flips on (`next_seq`), the pool is reset once that
    /// sequence completed (`done`).
    fn retire(&mut self, dev: &mut dyn PoolDevice, frame: u64, done: u64, next_seq: &mut dyn FnMut() -> u64) {
        for p in &mut self.pools {
            let Some((since, seq)) = p.aside.as_mut() else { continue };
            if seq.is_none() && frame >= *since + RETIRE_FLIPS {
                *seq = Some(next_seq());
            }
            if seq.is_some_and(|s| done >= s) {
                dev.reset(p.pool);
                p.given = 0;
                p.aside = None;
            }
        }
    }

    /// A pool to give from: one reset and free, else a new one.
    fn fresh(&mut self, dev: &mut dyn PoolDevice) -> Result<usize, vk::Result> {
        if let Some(i) = self.pools.iter().position(|p| p.given == 0 && p.aside.is_none()) {
            return Ok(i);
        }
        let pool = dev.create(POOL_SETS, &pool_sizes())?;
        self.pools.push(Pool { pool, given: 0, aside: None });
        Ok(self.pools.len() - 1)
    }

    /// A set of `layout`: from the current pool, else a free or new one. `frame` is the flip, `done` the highest completed batch
    /// sequence, `next_seq` the sequence the next batch handed over will get.
    pub(crate) fn set_for(&mut self, dev: &mut dyn PoolDevice, layout: vk::DescriptorSetLayout, frame: u64, done: u64, next_seq: &mut dyn FnMut() -> u64) -> Result<vk::DescriptorSet, vk::Result> {
        if self.looked != Some(frame) {
            self.looked = Some(frame);
            self.retire(dev, frame, done, next_seq);
        }
        loop {
            let i = match self.cur {
                Some(i) => i,
                None => {
                    let i = self.fresh(dev)?;
                    self.cur = Some(i);
                    i
                }
            };
            match dev.allocate(self.pools[i].pool, layout) {
                Ok(set) => {
                    self.pools[i].given += 1;
                    return Ok(set);
                }
                // The pool is used up (its sets, or one type's descriptors): put aside, the next one.
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) if self.pools[i].given > 0 => {
                    self.pools[i].aside = Some((frame, None));
                    self.cur = None;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Pools made (the tests).
    #[cfg(test)]
    pub(crate) fn pools(&self) -> usize {
        self.pools.len()
    }
}

/// The ring of every helper on the process's device.
static RING: Mutex<Ring> = Mutex::new(Ring { pools: Vec::new(), cur: None, looked: None });

/// A set of `set_layout` from the ring, written with `writes` (`vkUpdateDescriptorSets`; `dst_set` is filled in). Err: no set could be
/// given (nothing was written). For a record that can still turn back before it records anything (`images`' detile upload).
pub(crate) fn prepare(set_layout: vk::DescriptorSetLayout, writes: &[vk::WriteDescriptorSet<'_>]) -> Result<vk::DescriptorSet, vk::Result> {
    let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    let set = RING.lock().set_for(&mut VkPools, set_layout, frame, super::exec::completed_seq(), &mut super::exec::next_seq)?;
    let written: Vec<vk::WriteDescriptorSet<'_>> = writes.iter().map(|w| w.dst_set(set)).collect();
    unsafe { super::vk::ctx().device.update_descriptor_sets(&written, &[]) };
    Ok(set)
}

/// Binds a set `prepare` made as set 0 of `pipeline_layout` in `cb`.
///
/// # Safety
/// `cb` is recording; `pipeline_layout` was made from the layout `set` was.
pub(crate) unsafe fn bind_prepared(cb: vk::CommandBuffer, pipeline_layout: vk::PipelineLayout, set: vk::DescriptorSet) {
    unsafe { super::vk::ctx().device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pipeline_layout, 0, &[set], &[]) };
}

/// Records `writes` (set 0 of `pipeline_layout`, made from `set_layout`) into `cb`: pushed through `push_with` when the helper's layout is
/// the push layout (`push`: what `layout_flags` gave when it was made), else written into a set from the ring and bound. A set that
/// cannot be given is `Err` (nothing was recorded: the helper leaves its output as it was, as when its evaluation failed).
///
/// # Safety
/// `cb` is recording; the layouts and the views in `writes` are valid for the GPU work.
pub(crate) unsafe fn bind(
    cb: vk::CommandBuffer,
    pipeline_layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    push: bool,
    writes: &[vk::WriteDescriptorSet<'_>],
    push_with: impl FnOnce(&[vk::WriteDescriptorSet<'_>]),
) -> Result<(), vk::Result> {
    if push {
        push_with(writes);
        return Ok(());
    }
    let set = prepare(set_layout, writes)?;
    unsafe { bind_prepared(cb, pipeline_layout, set) };
    Ok(())
}

#[cfg(test)]
#[path = "plainset_tests.rs"]
mod plainset_tests;
