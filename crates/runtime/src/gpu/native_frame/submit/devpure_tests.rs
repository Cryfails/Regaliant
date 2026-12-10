//! Device-free tests of the pure parts of `device.rs` (the end-of-batch host barrier). Vulkan specification, synchronization2:
//! VkMemoryBarrier2 masks; HOST_READ/HOST_WRITE access pairs with the HOST stage.

use super::hostbarrier::end_barrier;
use super::{host_barrier_on, set_host_barrier};
use ash::vk;

#[test]
fn the_end_barrier_is_all_writes_to_host_read_and_write() {
    let b = end_barrier(true).expect("a barrier when the switch is on");
    assert_eq!(b.src_stage, vk::PipelineStageFlags2::ALL_COMMANDS);
    assert_eq!(b.src_access, vk::AccessFlags2::MEMORY_WRITE);
    assert_eq!(b.dst_stage, vk::PipelineStageFlags2::HOST);
    assert_eq!(b.dst_access, vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE);
    // The Vulkan structure carries exactly these four masks, and no read access in the first scope.
    let v = b.to_vk();
    assert_eq!(v.src_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
    assert_eq!(v.src_access_mask, vk::AccessFlags2::MEMORY_WRITE);
    assert_eq!(v.dst_stage_mask, vk::PipelineStageFlags2::HOST);
    assert_eq!(v.dst_access_mask, vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE);
    assert!(!v.src_access_mask.contains(vk::AccessFlags2::MEMORY_READ));
    // The same data every time (one rule, no state).
    assert_eq!(end_barrier(true), Some(b));
}

#[test]
fn no_barrier_when_set_host_barrier_is_off() {
    // Off (the default): the batch is submitted as recorded.
    assert_eq!(end_barrier(false), None);
    // set_host_barrier flips the switch both ways and the barrier follows it (the only test that writes the switch).
    set_host_barrier(true);
    assert!(end_barrier(host_barrier_on()).is_some());
    set_host_barrier(false);
    assert_eq!(end_barrier(host_barrier_on()), None);
}
