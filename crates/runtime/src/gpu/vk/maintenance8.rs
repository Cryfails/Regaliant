//! Maintenance8 feature ABI, since the pinned ash predates the extension.

use ash::vk;
use std::{ffi::{c_void, CStr}, ptr};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const NAME: &CStr = c"VK_KHR_maintenance8";
static NATIVE_REPLAY: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_native_replay() {
    NATIVE_REPLAY.store(true, Ordering::Relaxed);
}

pub(super) fn native_replay() -> bool {
    NATIVE_REPLAY.load(Ordering::Relaxed)
}

// Khronos vk.xml defines this C layout and structure type (extension 575, offset 0).
#[repr(C)]
pub(crate) struct Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub(crate) maintenance8: vk::Bool32,
}

impl Features {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            s_type: Self::TYPE,
            p_next: ptr::null_mut(),
            maintenance8: enabled.into(),
        }
    }

    pub(crate) const TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_574_000);
}

// SAFETY: C ABI layout above, with the registry's common header and chains.
unsafe impl vk::TaggedStructure for Features {
    const STRUCTURE_TYPE: vk::StructureType = Self::TYPE;
}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for Features {}
