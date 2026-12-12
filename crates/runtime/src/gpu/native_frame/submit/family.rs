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

/// The name of the fallback in the log: the graphics side batches share the main family's only queue.
pub const SIDE_ON_MAIN_NAME: &str = "graphics_side_on_main_queue";

/// The family of the graphics SIDE batches of `slot` (`side`): `Some(main)` when the slot's own family has no GRAPHICS capability and the main family has it,
/// else None (the slot's own family records depth and stencil copies itself, or the device offers no graphics family to move them to).
///
/// Source: Vulkan, VUID-vkCmdCopyBufferToImage-commandBuffer-07739: without GRAPHICS on the command pool's family (and without the
/// maintenance10 feature) the `aspectMask` of a copy into an image "must not be VK_IMAGE_ASPECT_DEPTH_BIT or VK_IMAGE_ASPECT_STENCIL_BIT". A family
/// with GRAPHICS is always allowed. Only the device report enters (`queue_family_properties`, G372): no card, vendor or driver.
pub fn side_family(families: &[ash::vk::QueueFamilyProperties], slot: usize, main: u32, compute: Option<u32>) -> Option<u32> {
    let has = |f: u32| families.get(f as usize).is_some_and(|p| p.queue_flags.contains(ash::vk::QueueFlags::GRAPHICS));
    (!has(family_for(slot, main, compute)) && has(main)).then_some(main)
}

/// Which VkQueue of the main family records the side batches: the second queue when the family offers two or more (the first is slot 0's, and
/// a side batch must not wait behind slot 0's stream), else the first (named fallback `SIDE_ON_MAIN_NAME`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideQueue {
    Second,
    Main,
}

pub fn side_queue(second_queue_offered: bool) -> SideQueue {
    if second_queue_offered { SideQueue::Second } else { SideQueue::Main }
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

    fn fam(flags: ash::vk::QueueFlags) -> ash::vk::QueueFamilyProperties {
        ash::vk::QueueFamilyProperties { queue_flags: flags, queue_count: 1, ..Default::default() }
    }

    #[test]
    fn side_family_from_made_up_reports() {
        use ash::vk::QueueFlags as F;
        // A report in the shape of a desktop card: [graphics+compute+transfer, transfer only, compute+transfer].
        let a = [fam(F::GRAPHICS | F::COMPUTE | F::TRANSFER), fam(F::TRANSFER), fam(F::COMPUTE | F::TRANSFER)];
        assert_eq!(side_family(&a, 0, 0, Some(2)), None, "slot 0 is on the main family, which records depth itself");
        for slot in 1..MAX_QUEUES {
            assert_eq!(side_family(&a, slot, 0, Some(2)), Some(0), "slot {slot}");
        }
        // No compute family: every slot is on the main family.
        for slot in 0..MAX_QUEUES {
            assert_eq!(side_family(&a, slot, 0, None), None, "slot {slot}");
        }
        // A compute family with GRAPHICS needs no side.
        let c = [fam(F::GRAPHICS | F::COMPUTE), fam(F::GRAPHICS | F::COMPUTE | F::TRANSFER)];
        assert_eq!(side_family(&c, 3, 0, Some(1)), None);
        // A main family without GRAPHICS offers nowhere to send the work.
        let d = [fam(F::COMPUTE | F::TRANSFER), fam(F::COMPUTE)];
        assert_eq!(side_family(&d, 3, 0, Some(1)), None);
        // A family index the report does not hold.
        assert_eq!(side_family(&a, 3, 0, Some(9)), Some(0));
        assert_eq!(side_family(&[], 3, 0, Some(2)), None);
    }

    #[test]
    fn side_queue_by_queue_count() {
        assert_eq!(side_queue(false), SideQueue::Main);
        assert_eq!(side_queue(true), SideQueue::Second);
    }
}
