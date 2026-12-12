//! The cap on the sampler objects of the image store.
//!
//! Vulkan spec, `VkPhysicalDeviceLimits::maxSamplerAllocationCount`: "the maximum number of sampler objects, as created by
//! vkCreateSampler, which can simultaneously exist on a device". The store makes one `VkSampler` per distinct decoded state
//! (`NativeImages::sampler_inner`); a state that would be the one past the cap is refused by name, never given a near sampler.
//! The check is a pure function of the number of objects made and the limit the device reported, so a test can state any
//! made-up device report (the limit enters only as what the device offers, with a named refusal and no device id).
//!
//! Cost per frame: none (one integer compare, only when a sampler state is made for the first time).

use super::{name, rres_sampler};
use ash::vk;
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct SamplerCache {
    /// The field the last refused sampler named (`rres_sampler`'s refusal has a name and a field).
    pub(super) last_sampler_field: &'static str,
    pub(super) samplers: HashMap<([u32; 4], bool, Option<(u16, bool)>, bool, Option<u8>, bool, crate::gpu::native_pass::rres_sampler::Minmax, bool, crate::gpu::native_pass::rres_sampler::Unnorm, crate::gpu::native_pass::rres_sampler::BorderTable, bool, u16), vk::Sampler>,
    /// One VkSampler for each distinct Vulkan state (`rres_sampler::SamplerSpec`, which `create_info` is a function of), shared by every S# word
    /// set that decodes to it: `samplers` maps words to these, `sampler_states` owns them.
    pub(super) sampler_states: HashMap<(rres_sampler::SamplerSpec, Option<(u16, bool)>), vk::Sampler>,
    pub(super) compare_formats: HashMap<vk::Format, bool>,
}

/// The refusal for a new sampler state when `made` objects exist and the device reports `limit` as its
/// `maxSamplerAllocationCount`: the state would be object number `made + 1`, which the limit does not allow once `made >= limit`.
pub(super) fn sampler_allocation_refusal(made: usize, limit: u32) -> Option<&'static str> {
    (made as u64 >= u64::from(limit)).then_some(name::SAMPLER_ALLOCATION_LIMIT)
}

/// The refusal for a new sampler state with a custom border colour when `alive` such samplers exist and the device reports `limit` as
/// `maxCustomBorderColorSamplers` (Vulkan, VkPhysicalDeviceCustomBorderColorPropertiesEXT: "the maximum number of samplers with custom border
/// colors which can simultaneously exist on a device"). The state would be number `alive + 1`.
pub(super) fn custom_border_refusal(alive: usize, limit: u32) -> Option<&'static str> {
    (alive as u64 >= u64::from(limit)).then_some(name::SAMPLER_ALLOCATION_LIMIT)
}
