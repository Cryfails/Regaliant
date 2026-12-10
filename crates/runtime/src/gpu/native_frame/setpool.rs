//! Ordinary descriptor sets for a program whose layout is not a push layout.
//!
//! A program with more descriptors than the `maxPushDescriptors` every device has at least (32: VK_KHR_push_descriptor's
//! table of limits) is stored with an ordinary set layout (`direct::store::layout`), and the draw or dispatch that uses it
//! writes its descriptors into a set of its own (an image table is 64 sampled images, a per-mip storage image 16 views).
//! The sets come from pools made on demand and reset together when the frame starts over: the earlier frame is complete, so
//! every set it used is free again (`vkResetDescriptorPool`, one call per pool, nothing freed one by one).

use crate::gpu::native_frame::hostlife::vk_lost;
use super::compute::refusal;
use ash::vk;

/// What one descriptor pool holds: `POOL_SETS` sets, each of up to the per-type counts below (a pair of stages has an
/// image table each, a per-mip storage image is 16 storage images; a program has a handful of buffers).
const POOL_SETS: u32 = 64;
const POOL_PER_SET: [(vk::DescriptorType, u32); 5] = [
    (vk::DescriptorType::SAMPLED_IMAGE, 4 * rdna::translate::IMAGE_TABLE_LEN),
    (vk::DescriptorType::STORAGE_IMAGE, 4 * rdna::translate::MIP_VIEWS),
    (vk::DescriptorType::STORAGE_BUFFER, 64),
    (vk::DescriptorType::UNIFORM_BUFFER, 4),
    (vk::DescriptorType::SAMPLER, 32),
];

/// The frame's pools of ordinary sets: the one being allocated from, and how many sets each has given out.
#[derive(Default)]
pub struct SetPool {
    pools: Vec<vk::DescriptorPool>,
    given: Vec<u32>,
    pool: usize,
}

impl SetPool {
    /// A set of `layout` from the frame's pools: the current pool, else the next (made when there is none). A set an empty
    /// pool cannot hold is refused by name.
    pub fn set_for(&mut self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, &'static str> {
        let c = crate::gpu::vk::ctx();
        let layouts = [layout];
        loop {
            if self.pool == self.pools.len() {
                let sizes: Vec<vk::DescriptorPoolSize> = POOL_PER_SET.iter().map(|&(ty, n)| vk::DescriptorPoolSize { ty, descriptor_count: n * POOL_SETS }).collect();
                let info = vk::DescriptorPoolCreateInfo::default().max_sets(POOL_SETS).pool_sizes(&sizes);
                let pool = unsafe { c.device.create_descriptor_pool(&info, None).map_err(vk_lost("vkCreateDescriptorPool")) }.map_err(|_| refusal::DESCRIPTOR_SET_UNAVAILABLE)?;
                self.pools.push(pool);
                self.given.push(0);
            }
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pools[self.pool]).set_layouts(&layouts);
            match unsafe { c.device.allocate_descriptor_sets(&info).map_err(vk_lost("vkAllocateDescriptorSets")) } {
                Ok(mut sets) => {
                    self.given[self.pool] += 1;
                    return sets.pop().ok_or(refusal::DESCRIPTOR_SET_UNAVAILABLE);
                }
                // This pool is used up (its sets, or one type's descriptors): the next one.
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) if self.given[self.pool] > 0 => self.pool += 1,
                Err(_) => return Err(refusal::DESCRIPTOR_SET_UNAVAILABLE),
            }
        }
    }

    /// The earlier frame is complete: every set it took is free again, all at once.
    pub fn reset(&mut self) {
        let c = crate::gpu::vk::ctx();
        for (pool, given) in self.pools.iter().zip(self.given.iter_mut()) {
            if *given > 0 {
                let _ = unsafe { c.device.reset_descriptor_pool(*pool, vk::DescriptorPoolResetFlags::empty()).map_err(vk_lost("vkResetDescriptorPool")) };
                *given = 0;
            }
        }
        self.pool = 0;
    }
}

impl Drop for SetPool {
    fn drop(&mut self) {
        for pool in self.pools.drain(..) {
            unsafe { crate::gpu::vk::ctx().device.destroy_descriptor_pool(pool, None) };
        }
    }
}
