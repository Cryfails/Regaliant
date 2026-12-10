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

/// The named refusal of a program whose fixed layout has a push-descriptor set of its own (the bindless programs' set 1,
/// `direct::store::layout::native_layout`) where the device does not offer push descriptors: it has no ordinary-set form yet, so it is
/// refused, never given a push layout the device cannot create.
pub const BINDLESS_NEEDS_PUSH_DESCRIPTORS: &str = "bindless_needs_push_descriptors";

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

/// Whether descriptors may be pushed on this device (the one switch the draw store, the compute store and the C2W prepare ask).
pub fn push_switch() -> bool {
    push_switch_of(offer_modes::known().then(offer_modes::current))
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
