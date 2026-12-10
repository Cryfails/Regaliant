//! Device memory of the presenter's, the frame watch's and the sharpening pass's images (`present.rs`, `framewatch.rs`,
//! `sharpen.rs`): in a native boot (`DS_NATIVE_FRAME=1`, `native_frame::selected()`) every one of them is a range of a
//! block of the one shared image placer (`native_frame::images::SharedPlacer`), so `maxMemoryAllocationCount` is spent
//! once for the whole process (the store's images, the present worker's image and the picture's image draw on the same
//! count). Outside a native boot (the old core's boot, which shares `present.rs`) the memory is the allocation of its
//! own that these images always had (`Ctx::alloc`, bound at offset 0), unchanged.
//!
//! Sources (Vulkan 1.3 specification): "Memory Allocation" (`maxMemoryAllocationCount`: the most `VkDeviceMemory` objects that
//! exist at once); `vkBindImageMemory` (`memoryOffset` a multiple of `VkMemoryRequirements::alignment`; the image uses `size`
//! bytes from it); memory an image was bound to is reused only after the image is destroyed and the work that used it is
//! done: every site waits the fences of the frames that may still read the image before it destroys it, as it did when the
//! memory was freed, and only then gives the range back.
//!
//! Cost: per image made, what `SharedPlacer::place_on` costs (one free-list search, one `vkGetImageMemoryRequirements2`,
//! one lock; a `vkAllocateMemory` only when a new block is needed); per image destroyed, one lock and a free-list join.
//! Per frame, per draw, per dispatch: nothing (the sites make images when a size changes or a feature is first used).

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::images::SharedPlacer;
use ash::vk;

/// Where an image's memory came from, so the site can give it back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImgMem {
    /// An allocation of its own (`Ctx::alloc`), bound at offset 0: freed with `vkFreeMemory`.
    Own(vk::DeviceMemory),
    /// A range of the shared placer's block (or its dedicated allocation): given back to the placer.
    Placed,
}

/// Where the images of these sites take their memory in a boot that is native (`true`) or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Placer,
    OwnAllocation,
}

/// The one rule: the shared placer in a native boot, an allocation of its own otherwise.
pub(crate) fn source_for(native_boot: bool) -> Source {
    if native_boot { Source::Placer } else { Source::OwnAllocation }
}

impl ImgMem {
    /// Memory for `image`, device-local, bound. On an error nothing is left held (the image is still the caller's to destroy).
    ///
    /// # Safety
    /// `image` is a valid, unbound image of `c`'s device.
    pub(crate) unsafe fn bind(c: &crate::gpu::vk::Ctx, image: vk::Image) -> Result<ImgMem, String> {
        match source_for(crate::gpu::native_frame::selected()) {
            Source::Placer => SharedPlacer::default().bind_on(c, image).map(|_| ImgMem::Placed),
            Source::OwnAllocation => {
                let memory = c.alloc(unsafe { c.device.get_image_memory_requirements(image) }, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
                if let Err(e) = unsafe { c.device.bind_image_memory(image, memory, 0).map_err(vk_lost("vkBindImageMemory")) } {
                    unsafe { c.device.free_memory(memory, None) };
                    return Err(e.to_string());
                }
                Ok(ImgMem::Own(memory))
            }
        }
    }

    /// Gives the memory back (call after `vkDestroyImage(image)`, once no pending work uses it).
    ///
    /// # Safety
    /// `image` is the image this memory was bound to, already destroyed; no pending work uses its memory.
    pub(crate) unsafe fn release(self, c: &crate::gpu::vk::Ctx, image: vk::Image) {
        match self {
            ImgMem::Own(memory) => unsafe { c.device.free_memory(memory, None) },
            ImgMem::Placed => {
                SharedPlacer::default().release_on(c, image);
            }
        }
    }
}

#[cfg(test)]
#[path = "imgmem_tests.rs"]
mod tests;
