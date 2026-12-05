//! The native frame's offscreen picture: an image of the display size that is cleared (until native draws, the
//! picture is the native clear, as the live present worker's) and read back to the CPU as RGBA8.
//!
//! Used by `dsport --native-replay` (no window, no swapchain). The image and the readback buffer belong to the
//! caller; `Offscreen` frees them when it is dropped.

use super::present::{MAX_SIDE, clear_colour};
use crate::gpu::vk::ctx;
use ash::vk as avk;

/// Opaque 8-bit RGBA (the live worker's format).
pub const FORMAT: avk::Format = avk::Format::R8G8B8A8_UNORM;

pub struct Offscreen {
    pub width: u32,
    pub height: u32,
    image: avk::Image,
    memory: avk::DeviceMemory,
    pool: avk::CommandPool,
    cmd: avk::CommandBuffer,
    fence: avk::Fence,
    readback: avk::Buffer,
    readback_mem: avk::DeviceMemory,
    mapped: *mut u8,
}

impl Offscreen {
    pub fn new(width: u32, height: u32) -> Result<Offscreen, String> {
        if !(1..=MAX_SIDE).contains(&width) || !(1..=MAX_SIDE).contains(&height) {
            return Err(format!("display size {width}x{height} is outside 1..={MAX_SIDE}"));
        }
        let c = ctx();
        let bytes = 4 * width as u64 * height as u64;
        unsafe {
            let ici = avk::ImageCreateInfo::default()
                .image_type(avk::ImageType::TYPE_2D)
                .format(FORMAT)
                .extent(avk::Extent3D { width, height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(avk::SampleCountFlags::TYPE_1)
                .tiling(avk::ImageTiling::OPTIMAL)
                .usage(avk::ImageUsageFlags::TRANSFER_DST | avk::ImageUsageFlags::TRANSFER_SRC);
            let image = c.device.create_image(&ici, None).map_err(|e| format!("create image {width}x{height}: {e}"))?;
            let memory = match c.alloc(c.device.get_image_memory_requirements(image), avk::MemoryPropertyFlags::DEVICE_LOCAL) {
                Ok(m) => m,
                Err(e) => {
                    c.device.destroy_image(image, None);
                    return Err(e);
                }
            };
            if let Err(e) = c.device.bind_image_memory(image, memory, 0) {
                c.device.destroy_image(image, None);
                c.device.free_memory(memory, None);
                return Err(format!("bind image: {e}"));
            }
            let (readback, readback_mem, mapped) = match c.host_buffer(bytes, avk::BufferUsageFlags::TRANSFER_DST) {
                Ok(x) => x,
                Err(e) => {
                    c.device.destroy_image(image, None);
                    c.device.free_memory(memory, None);
                    return Err(e);
                }
            };
            let pool = c
                .device
                .create_command_pool(&avk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None)
                .map_err(|e| format!("command pool: {e}"))?;
            let cmd = c
                .device
                .allocate_command_buffers(&avk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
                .map_err(|e| format!("command buffer: {e}"))?[0];
            let fence = c.device.create_fence(&avk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
            Ok(Offscreen { width, height, image, memory, pool, cmd, fence, readback, readback_mem, mapped })
        }
    }

    /// Clears the image to the native clear of flip `ordinal` (`present::clear_colour`) and returns its pixels,
    /// RGBA8, row after row.
    pub fn clear_and_read(&mut self, ordinal: u64) -> Result<Vec<u8>, String> {
        let c = ctx();
        let range = avk::ImageSubresourceRange { aspect_mask: avk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let bytes = 4 * self.width as usize * self.height as usize;
        unsafe {
            c.device.reset_fences(&[self.fence]).map_err(|e| format!("reset fence: {e}"))?;
            c.device.reset_command_buffer(self.cmd, avk::CommandBufferResetFlags::empty()).map_err(|e| format!("reset cmd: {e}"))?;
            c.device
                .begin_command_buffer(self.cmd, &avk::CommandBufferBeginInfo::default().flags(avk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(|e| format!("begin: {e}"))?;
            self.barrier(avk::ImageLayout::UNDEFINED, avk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let colour = avk::ClearColorValue { float32: clear_colour(ordinal) };
            c.device.cmd_clear_color_image(self.cmd, self.image, avk::ImageLayout::TRANSFER_DST_OPTIMAL, &colour, &[range]);
            self.barrier(avk::ImageLayout::TRANSFER_DST_OPTIMAL, avk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let region = avk::BufferImageCopy::default()
                .image_subresource(avk::ImageSubresourceLayers { aspect_mask: avk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(avk::Extent3D { width: self.width, height: self.height, depth: 1 });
            c.device.cmd_copy_image_to_buffer(self.cmd, self.image, avk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.readback, &[region]);
            let to_host = avk::MemoryBarrier::default().src_access_mask(avk::AccessFlags::TRANSFER_WRITE).dst_access_mask(avk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(self.cmd, avk::PipelineStageFlags::TRANSFER, avk::PipelineStageFlags::HOST, avk::DependencyFlags::empty(), &[to_host], &[], &[]);
            c.device.end_command_buffer(self.cmd).map_err(|e| format!("end: {e}"))?;
        }
        c.submit(self.cmd, &[], &[], self.fence)?;
        unsafe {
            c.device.wait_for_fences(&[self.fence], true, 30_000_000_000).map_err(|e| format!("the clear's fence did not signal in 30 s: {e}"))?;
            Ok(std::slice::from_raw_parts(self.mapped, bytes).to_vec())
        }
    }

    fn barrier(&self, old: avk::ImageLayout, new: avk::ImageLayout) {
        let c = ctx();
        let b = avk::ImageMemoryBarrier::default()
            .src_access_mask(avk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(avk::AccessFlags::MEMORY_READ | avk::AccessFlags::MEMORY_WRITE)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(avk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(avk::QUEUE_FAMILY_IGNORED)
            .image(self.image)
            .subresource_range(avk::ImageSubresourceRange { aspect_mask: avk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
        unsafe {
            c.device.cmd_pipeline_barrier(self.cmd, avk::PipelineStageFlags::ALL_COMMANDS, avk::PipelineStageFlags::ALL_COMMANDS, avk::DependencyFlags::empty(), &[], &[], &[b]);
        }
    }
}

impl Drop for Offscreen {
    fn drop(&mut self) {
        let c = ctx();
        unsafe {
            c.device.device_wait_idle().ok();
            c.device.destroy_fence(self.fence, None);
            c.device.destroy_command_pool(self.pool, None);
            c.device.destroy_buffer(self.readback, None);
            c.device.free_memory(self.readback_mem, None);
            c.device.destroy_image(self.image, None);
            c.device.free_memory(self.memory, None);
        }
    }
}
