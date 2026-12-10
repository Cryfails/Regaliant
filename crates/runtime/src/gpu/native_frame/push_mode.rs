//! The push layout as a device offer (owner G372: a device fact enters only as what the device offers, with a named fallback, a test on
//! made-up reports, and the mode in the stores' key).
//!
//! Primary source, the Vulkan specification: VK_KHR_push_descriptor adds `vkCmdPushDescriptorSetKHR` and the descriptor set layout flag
//! `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR`; its limits table gives `maxPushDescriptors` a minimum of 32, the number of
//! descriptors a push layout may hold. A device that does not report the extension cannot create such a layout, so every program takes an
//! ordinary set layout (`setpool::SetPool`: a set from the frame's pools, written with `vkUpdateDescriptorSets`).
//!
//! One rule everywhere: [`push_offered`] reads a device's report; [`push_switch`] is that answer for this process (the mode
//! `offer_modes::Modes::push_descriptors`, one part of every store's key); the compute store (`direct::store::compute::lower_with`), the draw
//! store (`stagedecode::push_fits`) and the C2W prepare (`native_pass::packet::c2w::prepare`, [`push_capacity`]) all ask it, through
//! `setpool::push_choice` where a total is at stake. No device id, vendor, name or driver version is read.
//!
//! Cost: [`push_switch`] is one `OnceLock` read and a bool; [`push_offered`] runs once at device creation. The store build asks per program
//! (never per draw or dispatch); the C2W prepare asks once per part, not per descriptor.

use super::{push_choice, PUSH_DESCRIPTORS_GUARANTEED};
use crate::gpu::offer::Report;
use crate::gpu::offer_modes::{self, Modes};

/// The device extension whose layout flag a push layout needs.
pub const PUSH_EXTENSION: &str = "VK_KHR_push_descriptor";

// A bindless program has no push set and no set of its own: its layout is the table (set 0, an ordinary update-after-bind set
// `bindless::Table::create` makes once, with the UPDATE_AFTER_BIND and PARTIALLY_BOUND binding flags) and the one push constant range
// (`direct::store::layout::native_layout`; `direct::store::vulkan::create_layout`, `direct::store::computevk` give it no set layout,
// `native_frame::draw` and `native_frame::compute` make no descriptor call for it). So the push switch does not touch it: where the
// device does not offer push descriptors a bindless program runs as it does everywhere, and where the device lacks the descriptor
// indexing the table needs, the table's own named refusal (`bindless::UNAVAILABLE`, `bindless_unavailable: <what is missing>`) stands.

/// Whether a device report offers the push layout: the extension is reported and its `maxPushDescriptors` holds the 32 the limits
/// table makes its minimum ([`PUSH_DESCRIPTORS_GUARANTEED`]). A report that names the extension with a smaller limit (a report the
/// specification does not allow) offers nothing here: it takes the set layout.
pub fn push_offered(report: &Report) -> bool {
    report.extensions.contains(PUSH_EXTENSION) && report.limits.max_push_descriptors >= PUSH_DESCRIPTORS_GUARANTEED
}

/// The switch for the given modes: their `push_descriptors`. No modes (no device exists: a unit test or a tool that builds none) keep
/// the engine's push layout, as every store was made before the mode existed.
pub(crate) fn push_switch_of(modes: Option<&Modes>) -> bool {
    modes.is_none_or(|m| m.push_descriptors)
}

/// The device extension a device is created with for the push layout: `VK_KHR_push_descriptor` where the report offers the layout
/// ([`push_offered`]), none otherwise (device creation lists exactly what this answers, `vk::create`). Primary source, the Vulkan
/// specification (Extensions, "Extension Dependencies" and `vkCreateDevice`): an extension is used only if it is enabled at device
/// creation, and only an extension the physical device reports may be enabled.
pub fn device_extension(report: &Report) -> Option<&'static std::ffi::CStr> {
    push_offered(report).then_some(ash::khr::push_descriptor::NAME)
}

/// Whether descriptors may be pushed on this device (the one switch the draw store, the compute store and the C2W prepare ask).
pub fn push_switch() -> bool {
    push_switch_of(offer_modes::known().then(offer_modes::current))
}

/// Whether a program of `total` descriptors is stored with the push layout under `switch`: a bindless program always (its one fixed
/// layout is the table's set and the push constant range, no set of its own: the record is the same on every device,
/// `direct::store::layout::native_layout`), any other by the shared rule ([`push_choice`]). One decision, as the draw store's
/// `wholeset::relayout` (`push_fits || bindless`) takes it; the compute store asks this.
pub(crate) fn push_program(switch: bool, bindless: bool, total: u32) -> bool {
    bindless || push_choice(switch, total)
}

/// The most descriptors a push layout holds under the given switch: [`PUSH_DESCRIPTORS_GUARANTEED`], or 0 where the layout is not offered
/// (the largest total for which `push_choice` answers yes).
pub(crate) fn push_capacity_with(switch: bool) -> u32 {
    if push_choice(switch, PUSH_DESCRIPTORS_GUARANTEED) { PUSH_DESCRIPTORS_GUARANTEED } else { 0 }
}

/// [`push_capacity_with`] for this device: what the C2W prepare limits a program's pushed descriptors to (it asks once per part).
pub fn push_capacity() -> u32 {
    push_capacity_with(push_switch())
}
