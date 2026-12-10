//! The Vulkan queue family of each game queue slot, a pure function of the device report (no device, no card id).
//!
//! Source: the Vulkan specification, "Queue Family Properties" (vkGetPhysicalDeviceQueueFamilyProperties): a device reports its queue
//! families by index; a command pool is created for one family (VkCommandPoolCreateInfo::queueFamilyIndex) and its command buffers
//! may be submitted only to queues of that family (vkQueueSubmit2 and vkAllocateCommandBuffers, valid usage). So the family chosen
//! for a slot's pools must be the family of the VkQueue that slot submits to. The device report enters only as "the compute family
//! the device made available (None: it offers none)", read from `queue_family_properties` when the device is created
//! (`gpu::vk`: a family with COMPUTE and no GRAPHICS); nothing here depends on a card, vendor or driver.
//!
//! Rule: slot 0 (game graphics) is the main family. Every other slot uses the compute family when the device offers one, else the
//! main family (named fallback, `FALLBACK_NAME`, logged once at backend creation). A compute family equal to the main family is the
//! main family. Cost: once per slot at backend creation; none on a frame path.

/// The name of the fallback in the log: the game's compute queues share the main family's queue.
pub const FALLBACK_NAME: &str = "no_compute_family";

/// Whether `slot` submits to the compute family's VkQueue: any slot but 0, when the device offers a compute family.
pub fn on_compute(slot: usize, compute: Option<u32>) -> bool {
    slot != 0 && compute.is_some()
}

/// The queue family of `slot`'s command pools: `main` for slot 0 and for a device with no compute family, else the compute family.
pub fn family_for(slot: usize, main: u32, compute: Option<u32>) -> u32 {
    match compute {
        Some(c) if on_compute(slot, compute) => c,
        _ => main,
    }
}

/// VkQueueFamilyProperties::queueFlags indicates the "capabilities of the queues in this queue family".
/// Read the flags for the same family that owns the slot's command pools.
pub fn graphics_for_slot(families: &[ash::vk::QueueFamilyProperties], slot: usize, main: u32, compute: Option<u32>) -> bool {
    families.get(family_for(slot, main, compute) as usize).is_some_and(|family| family.queue_flags.contains(ash::vk::QueueFlags::GRAPHICS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::submit::MAX_QUEUES;

    #[test]
    fn slot_zero_is_always_the_main_family() {
        for compute in [None, Some(2), Some(0)] {
            assert_eq!(family_for(0, 0, compute), 0);
            assert!(!on_compute(0, compute));
        }
        assert_eq!(family_for(0, 5, Some(2)), 5);
    }

    #[test]
    fn a_compute_family_serves_every_other_slot() {
        for slot in 1..MAX_QUEUES {
            assert_eq!(family_for(slot, 0, Some(2)), 2, "slot {slot}");
            assert!(on_compute(slot, Some(2)));
        }
        assert_eq!(family_for(3, 0, Some(2)), 2);
    }

    #[test]
    fn no_compute_family_gives_the_main_family() {
        for slot in 0..MAX_QUEUES {
            assert_eq!(family_for(slot, 1, None), 1, "slot {slot}");
            assert!(!on_compute(slot, None));
        }
    }

    #[test]
    fn a_compute_family_equal_to_main_gives_main() {
        for slot in 0..MAX_QUEUES {
            assert_eq!(family_for(slot, 0, Some(0)), 0, "slot {slot}");
            assert_eq!(family_for(slot, 4, Some(4)), 4, "slot {slot}");
        }
    }
}
