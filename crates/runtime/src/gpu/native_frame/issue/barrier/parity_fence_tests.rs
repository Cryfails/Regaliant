use ash::vk;
use std::cell::Cell;

thread_local! {
    static TIMEOUT: Cell<bool> = const { Cell::new(false) };
}

pub(in crate::gpu::native_frame::issue) fn with_timeout(f: impl FnOnce()) -> bool {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TIMEOUT.set(false);
        }
    }
    assert!(!TIMEOUT.replace(true));
    let _reset = Reset;
    f();
    !TIMEOUT.get()
}

pub(super) fn maybe_timeout(
    device: &ash::Device,
    wait: Result<(), vk::Result>,
) -> Result<(), vk::Result> {
    if !TIMEOUT.replace(false) {
        return wait;
    }
    wait.expect("the real submission must finish before injecting a failed wait");
    // Vulkan Synchronization and Cache Control, vkWaitForFences: a timeout of zero
    // returns immediately. This fence is unsignaled and has no pending submission.
    unsafe {
        let probe = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .expect("timeout fence");
        let result = device.wait_for_fences(&[probe], true, 0);
        device.destroy_fence(probe, None);
        assert_eq!(result, Err(vk::Result::TIMEOUT));
        result
    }
}
