//! The memory type chosen to import a window of the game's memory in place (VK_EXT_external_memory_host), as a pure rule
//! over what the device reports (piece fuex3window).
//!
//! Vulkan 1.3, `VkImportMemoryHostPointerInfoEXT` and `vkGetMemoryHostPointerPropertiesEXT`: the memory type of an import must be
//! one whose index is set in `VkMemoryHostPointerPropertiesEXT::memoryTypeBits` (the types the device can import the pointer
//! into) and in the buffer's `VkMemoryRequirements::memoryTypeBits`. Vulkan 1.3, "Host Write Ordering Guarantees" and
//! "Memory Domains": a write by the GPU in host-coherent memory is visible to the CPU without
//! `vkInvalidateMappedMemoryRanges` once the batch that made it is done. So work whose results the CPU reads in place
//! (native frame, live) imports only into a `HOST_VISIBLE | HOST_COHERENT` type, and a report that lists none refuses by
//! the name [`IMPORT_NOT_COHERENT`].
//!
//! The rule reads only the reported memory types (`VkPhysicalDeviceMemoryProperties`) and the two bit sets: no device id,
//! vendor, name or driver version. Cost: a scan of at most 32 types, once per import (not per draw or dispatch).

use ash::vk;

/// The name of the refusal when no host-coherent type is within the import bits (the boot's scorer matches this text).
pub const IMPORT_NOT_COHERENT: &str = "import_not_coherent";

/// Why no type was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportTypeRefusal {
    /// `coherent_only` and no host-visible, host-coherent type is within the bits: [`IMPORT_NOT_COHERENT`].
    NotCoherent,
    /// The plain import and no type at all is within the bits.
    NoType,
}

impl ImportTypeRefusal {
    /// The refusal's text: the name for [`ImportTypeRefusal::NotCoherent`], the bits for the other.
    pub fn text(self, bits: u32) -> String {
        match self {
            ImportTypeRefusal::NotCoherent => IMPORT_NOT_COHERENT.to_string(),
            ImportTypeRefusal::NoType => format!("no memory type for imported host memory (bits {bits:#x})"),
        }
    }
}

/// The first type of `props` (within `memory_type_count`) whose index is in `bits` and whose flags contain `want`.
fn first_type(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..props.memory_type_count.min(32)).find(|&i| bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(want))
}

/// The memory type index to import host memory into, from the device's reported `props` and the import `bits`
/// (the buffer's requirement bits ANDed with the host pointer's).
///
/// In order: a host-visible, host-coherent, host-cached type; a host-visible, host-coherent type; and, only when not
/// `coherent_only`, any type within the bits. With `coherent_only` a report with no coherent type is the named refusal
/// [`ImportTypeRefusal::NotCoherent`] and nothing is imported on a type the CPU would have to invalidate.
pub fn import_memory_type(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, coherent_only: bool) -> Result<u32, ImportTypeRefusal> {
    let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let ty = first_type(props, bits, hv | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| first_type(props, bits, hv));
    let ty = if coherent_only { ty } else { ty.or_else(|| first_type(props, bits, vk::MemoryPropertyFlags::empty())) };
    ty.ok_or(if coherent_only { ImportTypeRefusal::NotCoherent } else { ImportTypeRefusal::NoType })
}

#[cfg(test)]
impl super::Ctx {
    /// The import bits the device gives for `ptr`: the host pointer's memory type bits ANDed with those of a buffer of `size`
    /// and `usage` made for the import (the buffer is destroyed). Test-only: what the engine's import already computes.
    pub fn import_memory_bits(&self, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<u32, String> {
        let ext = self.ext_host.as_ref().ok_or("VK_EXT_external_memory_host not available")?;
        let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        unsafe {
            let mut props = vk::MemoryHostPointerPropertiesEXT::default();
            let r = (ext.fp().get_memory_host_pointer_properties_ext)(self.device.handle(), ht, ptr as *const std::ffi::c_void, &mut props);
            if r != vk::Result::SUCCESS {
                return Err(format!("vkGetMemoryHostPointerPropertiesEXT: {r}"));
            }
            let usage = if self.device_addresses { usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS } else { usage };
            let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
            let bi = self.shared(vk::BufferCreateInfo::default().size(size).usage(usage)).push_next(&mut ebi);
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buf);
            self.device.destroy_buffer(buf, None);
            Ok(req.memory_type_bits & props.memory_type_bits)
        }
    }
}
