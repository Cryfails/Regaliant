//! The order of `VkGpu`'s teardown: wait for the device to be idle, then free what the lane held.
//!
//! The Vulkan specification, vkDestroyBuffer, "Valid Usage": "All submitted commands that refer to buffer, either directly or via a
//! VkBufferView, must have completed execution". vkDestroyDescriptorPool has the same rule: "All submitted commands that refer to
//! descriptorPool (via any allocated descriptor sets) must have completed execution". vkFreeMemory: "All submitted commands that
//! refer to memory (via images or buffers) must have completed execution". Source: the Vulkan reference pages vkDestroyBuffer(3),
//! vkDestroyDescriptorPool(3), vkFreeMemory(3), registry.khronos.org/vulkan/specs/latest/man/html/. The sibling drops (`VkRecorder`,
//! `NativeImages`, `GpuArena`) call the context's `wait_idle` before they destroy; this one does the same. `VkGpu`'s `SetPool` and
//! `Resolver` fields drop after the body of `VkGpu::drop`, so the one wait made here covers their pools and buffers too.
//!
//! Cost: none on a frame path. One `vkDeviceWaitIdle` per `VkGpu` drop (once per replay session or live lane), then one free per
//! held buffer.

/// Waits (once, always, before the first free), then frees every held `(buffer, memory)` pair in order. The wait and the frees are
/// closures so a test can record their order.
pub(super) fn teardown<B, M>(wait_idle: impl FnOnce(), held: impl IntoIterator<Item = Option<(B, M)>>, mut free: impl FnMut(B, M)) {
    wait_idle();
    for (b, m) in held.into_iter().flatten() {
        free(b, m);
    }
}

#[cfg(test)]
mod tests {
    use super::teardown;
    use std::cell::RefCell;

    #[derive(Debug, PartialEq)]
    enum Ev {
        Wait,
        Free(u32, u32),
    }

    fn run(held: Vec<Option<(u32, u32)>>) -> Vec<Ev> {
        let log = RefCell::new(Vec::new());
        teardown(|| log.borrow_mut().push(Ev::Wait), held, |b, m| log.borrow_mut().push(Ev::Free(b, m)));
        log.into_inner()
    }

    #[test]
    fn teardown_waits_before_the_first_free() {
        let log = run(vec![Some((1, 10)), Some((2, 20))]);
        assert_eq!(log[0], Ev::Wait);
        assert!(log[1..].iter().all(|e| matches!(e, Ev::Free(..))));
    }

    #[test]
    fn teardown_frees_every_held_buffer_in_order() {
        let log = run(vec![Some((1, 10)), None, Some((3, 30)), Some((4, 40))]);
        assert_eq!(log, vec![Ev::Wait, Ev::Free(1, 10), Ev::Free(3, 30), Ev::Free(4, 40)]);
    }

    #[test]
    fn teardown_with_nothing_held_waits_once_and_frees_nothing() {
        // The SetPool and Resolver fields still drop after the body, so the wait is made even with no buffer held.
        assert_eq!(run(vec![None, None, None]), vec![Ev::Wait]);
        assert_eq!(run(vec![]), vec![Ev::Wait]);
    }

    #[test]
    fn teardown_calls_the_wait_exactly_once_for_many_buffers() {
        let log = run((0..16).map(|i| Some((i, i + 100))).collect());
        assert_eq!(log.iter().filter(|e| **e == Ev::Wait).count(), 1);
        assert_eq!(log.len(), 17);
    }
}
