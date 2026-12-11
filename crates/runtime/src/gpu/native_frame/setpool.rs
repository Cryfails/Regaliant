//! Ordinary descriptor sets for a program whose layout is not a push layout.
//!
//! A program with more descriptors than the `maxPushDescriptors` every device has at least (32: VK_KHR_push_descriptor's
//! table of limits) is stored with an ordinary set layout (`direct::store::layout`), and the draw or dispatch that uses it
//! writes its descriptors into a set of its own (an image table is 64 sampled images, a per-mip storage image 16 views).
//! The sets come from pools made on demand and reset together when the frame starts over: the earlier frame is complete, so
//! every set it used is free again (`vkResetDescriptorPool`, one call per pool, nothing freed one by one).
//!
//! The push rule (`push_layout`) is the one place that decides which of the two layouts a program has, for the store of
//! compute programs and of draw programs alike. The device enters only as the switch: whether it offers push descriptors at all
//! (`push_mode`, a mode of the device's offer and part of every store's key); no device limit above 32 enters it.
//!
//! Primary source, the Vulkan specification: vkCreateDescriptorPool (`maxSets` and the `pPoolSizes` counts are what a pool holds),
//! vkAllocateDescriptorSets (an allocation fails with VK_ERROR_OUT_OF_POOL_MEMORY when the pool has no room for the sets or for
//! a descriptor type's count, and with VK_ERROR_FRAGMENTED_POOL when fragmentation is the cause), vkResetDescriptorPool (all
//! sets allocated from the pool are implicitly freed and the pool is reusable); VK_KHR_push_descriptor's limits table gives
//! `maxPushDescriptors` a minimum of 32.
//!
//! Cost: `push_layout` is one compare, decided when a program is stored or loaded, never per draw or dispatch. An ordinary set
//! costs one `vkAllocateDescriptorSets` per draw or dispatch of a program over 32 descriptors; a frame's pools are reset with one
//! call per pool used (none when no set was taken).

use crate::gpu::native_frame::hostlife::vk_lost;
use super::compute::refusal;
use ash::vk;

/// The `maxPushDescriptors` every device that offers VK_KHR_push_descriptor has at least (the extension's limits table gives 32 as
/// the minimum). The store's one definition (`direct::store::compute`), read here so both stores and the draw path take the same.
pub(crate) use crate::gpu::native_pass::direct::store::compute::PUSH_DESCRIPTORS_GUARANTEED;

/// Whether a program of `total` descriptors (array elements counted, `direct::store::layout::descriptor_total`) is given a push
/// layout: at most [`PUSH_DESCRIPTORS_GUARANTEED`]. A device may report a larger `maxPushDescriptors`; a stored layout does not
/// follow it, so a layout stored on one device is the layout on every device. A program with more takes an ordinary set layout
/// and its draw or dispatch takes a set from the frame's pools ([`SetPool`]).
pub fn push_layout(total: u32) -> bool {
    total <= PUSH_DESCRIPTORS_GUARANTEED
}

// The switch (descriptors may be pushed: the device offers VK_KHR_push_descriptor) is `push_mode::push_switch`, a mode of the device's
// offer; off, every program takes an ordinary set layout.
#[path = "push_mode.rs"]
mod push_mode;
pub use push_mode::{device_extension, push_capacity, push_offered, push_switch};
#[allow(unused_imports)]
pub(crate) use push_mode::{push_capacity_with, push_program, push_switch_of, PUSH_EXTENSION};

/// The layout choice of one program: the switch (`push_switch`) and the one rule. The graphics store (`stagedecode::push_fits`) and the compute
/// store (`direct::store::compute::lower_with`) both ask it, so a total has one answer in both and on every device.
pub fn push_choice(switch: bool, total: u32) -> bool {
    switch && push_layout(total)
}

/// What one descriptor pool holds: `POOL_SETS` sets, each of up to the per-type counts below (a pair of stages has an
/// image table each, a per-mip storage image is 16 storage images; a program has a handful of buffers).
pub(crate) const POOL_SETS: u32 = 64;
pub(crate) const POOL_PER_SET: [(vk::DescriptorType, u32); 5] = [
    (vk::DescriptorType::SAMPLED_IMAGE, 4 * rdna::translate::IMAGE_TABLE_LEN),
    (vk::DescriptorType::STORAGE_IMAGE, 4 * rdna::translate::MIP_VIEWS),
    (vk::DescriptorType::STORAGE_BUFFER, 64),
    (vk::DescriptorType::UNIFORM_BUFFER, 4),
    (vk::DescriptorType::SAMPLER, 32),
];

/// What a descriptor pool does for the book: made, allocated from, reset, destroyed. The Vulkan device in production
/// ([`VkPools`]); a fake in the tests.
pub trait PoolDevice {
    /// A pool of `sets` sets holding `sizes` descriptors of each type (vkCreateDescriptorPool).
    fn create(&mut self, sets: u32, sizes: &[vk::DescriptorPoolSize]) -> Result<vk::DescriptorPool, vk::Result>;
    /// One set of `layout` from `pool` (vkAllocateDescriptorSets).
    fn allocate(&mut self, pool: vk::DescriptorPool, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, vk::Result>;
    /// Every set of `pool` is free again (vkResetDescriptorPool).
    fn reset(&mut self, pool: vk::DescriptorPool);
    fn destroy(&mut self, pool: vk::DescriptorPool);
}

/// The pool sizes of one pool: `POOL_SETS` sets of the per-set counts.
fn pool_sizes() -> Vec<vk::DescriptorPoolSize> {
    POOL_PER_SET.iter().map(|&(ty, n)| vk::DescriptorPoolSize { ty, descriptor_count: n * POOL_SETS }).collect()
}

/// The frame's pools of ordinary sets: the one being allocated from, and how many sets each has given out.
#[derive(Default)]
struct Book {
    pools: Vec<vk::DescriptorPool>,
    given: Vec<u32>,
    pool: usize,
}

impl Book {
    /// A set of `layout` from the frame's pools: the current pool, else the next (made when there is none). A set an empty
    /// pool cannot hold is refused by name.
    fn set_for(&mut self, dev: &mut dyn PoolDevice, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, &'static str> {
        loop {
            if self.pool == self.pools.len() {
                let pool = dev.create(POOL_SETS, &pool_sizes()).map_err(|_| refusal::DESCRIPTOR_SET_UNAVAILABLE)?;
                self.pools.push(pool);
                self.given.push(0);
            }
            match dev.allocate(self.pools[self.pool], layout) {
                Ok(set) => {
                    self.given[self.pool] += 1;
                    return Ok(set);
                }
                // This pool is used up (its sets, or one type's descriptors): the next one.
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) if self.given[self.pool] > 0 => self.pool += 1,
                Err(_) => return Err(refusal::DESCRIPTOR_SET_UNAVAILABLE),
            }
        }
    }

    /// Every set of the frame is free again: the pools that gave any are reset, all at once.
    fn reset(&mut self, dev: &mut dyn PoolDevice) {
        for (pool, given) in self.pools.iter().zip(self.given.iter_mut()) {
            if *given > 0 {
                dev.reset(*pool);
                *given = 0;
            }
        }
        self.pool = 0;
    }

    fn destroy(&mut self, dev: &mut dyn PoolDevice) {
        for pool in self.pools.drain(..) {
            dev.destroy(pool);
        }
        self.given.clear();
        self.pool = 0;
    }
}

/// The process's Vulkan device as a [`PoolDevice`].
pub(crate) struct VkPools;

impl PoolDevice for VkPools {
    fn create(&mut self, sets: u32, sizes: &[vk::DescriptorPoolSize]) -> Result<vk::DescriptorPool, vk::Result> {
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(sets).pool_sizes(sizes);
        #[cfg(test)]
        if let Some(error) = crate::gpu::vk::test_failure::take(crate::gpu::vk::test_failure::Call::CpDescriptorPool) {
            return Err(error);
        }
        unsafe { crate::gpu::vk::ctx().device.create_descriptor_pool(&info, None).map_err(vk_lost("vkCreateDescriptorPool")) }
    }

    fn allocate(&mut self, pool: vk::DescriptorPool, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, vk::Result> {
        let layouts = [layout];
        let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
        unsafe { crate::gpu::vk::ctx().device.allocate_descriptor_sets(&info).map_err(vk_lost("vkAllocateDescriptorSets")) }.and_then(|mut sets| sets.pop().ok_or(vk::Result::ERROR_UNKNOWN))
    }

    fn reset(&mut self, pool: vk::DescriptorPool) {
        let _ = unsafe { crate::gpu::vk::ctx().device.reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty()).map_err(vk_lost("vkResetDescriptorPool")) };
    }

    fn destroy(&mut self, pool: vk::DescriptorPool) {
        unsafe { crate::gpu::vk::ctx().device.destroy_descriptor_pool(pool, None) };
    }
}

/// The frame's pools of ordinary sets on the process's Vulkan device.
#[derive(Default)]
pub struct SetPool {
    book: Book,
}

impl SetPool {
    /// A set of `layout` from the frame's pools: the current pool, else the next (made when there is none). A set an empty
    /// pool cannot hold is refused by name.
    pub fn set_for(&mut self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, &'static str> {
        self.book.set_for(&mut VkPools, layout)
    }

    /// The earlier frame is complete: every set it took is free again, all at once.
    pub fn reset(&mut self) {
        self.book.reset(&mut VkPools);
    }
}

impl Drop for SetPool {
    fn drop(&mut self) {
        self.book.destroy(&mut VkPools);
    }
}

#[cfg(test)]
#[path = "setpool_tests.rs"]
mod setpool_tests;

#[cfg(test)]
#[path = "setpool_push_tests.rs"]
mod setpool_push_tests;

#[cfg(test)]
#[path = "push_mode_tests.rs"]
mod push_mode_tests;
