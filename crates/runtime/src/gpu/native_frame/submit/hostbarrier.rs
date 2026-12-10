//! The end-of-batch memory dependency to the HOST stage, as plain data (no device): what `device.rs` records at the end of each
//! batch's command buffer when live consumers write the game's imported memory.
//!
//! Sources (Vulkan specification, synchronization2): `VkMemoryBarrier2` carries srcStageMask/srcAccessMask/dstStageMask/
//! dstAccessMask and makes the writes of the first synchronization scope available and visible to the second.
//! `VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT` with `VK_ACCESS_2_MEMORY_WRITE_BIT` covers every earlier write of the command buffer
//! (shader or transfer); `VK_PIPELINE_STAGE_2_HOST_BIT` with `VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT` is the host
//! access the dependency makes them visible to (the spec: HOST_READ and HOST_WRITE access are valid only with the HOST stage).
//! The batch's timeline-semaphore signal (a signal operation's first scope covers everything submitted before it in the queue's
//! submission order) is what the host observes, so the device writes are available and visible once the signal value has passed.
//! Memory is host-coherent (live windows import only host-coherent types), so no vkInvalidateMappedMemoryRanges is needed.
//!
//! Rule: one barrier per batch (per submission item with a command buffer), never per command; none when the switch is off.
//! Cost: a few integer compares per batch; one `vkCmdPipelineBarrier2` with one memory barrier per batch when on.

use ash::vk;

/// The four masks of the one `VkMemoryBarrier2` that ends a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndBarrier {
    pub src_stage: vk::PipelineStageFlags2,
    pub src_access: vk::AccessFlags2,
    pub dst_stage: vk::PipelineStageFlags2,
    pub dst_access: vk::AccessFlags2,
}

/// The barrier that ends a batch: `Some` when the host barrier switch is on, `None` (the batch is submitted as recorded) when off.
pub fn end_barrier(host_barrier_on: bool) -> Option<EndBarrier> {
    host_barrier_on.then_some(EndBarrier {
        src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage: vk::PipelineStageFlags2::HOST,
        dst_access: vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE,
    })
}

impl EndBarrier {
    /// The Vulkan structure for these masks.
    pub fn to_vk(self) -> vk::MemoryBarrier2<'static> {
        vk::MemoryBarrier2::default()
            .src_stage_mask(self.src_stage)
            .src_access_mask(self.src_access)
            .dst_stage_mask(self.dst_stage)
            .dst_access_mask(self.dst_access)
    }
}
