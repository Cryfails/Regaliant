//! Scoped Vulkan error responses for native-path unit tests.

use ash::vk;
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    ImageMemory { bytes: u64, dedicated: bool },
    HostBuffer(vk::BufferUsageFlags),
    AddressedBuffer(vk::BufferUsageFlags),
    DeviceBuffer(vk::BufferUsageFlags),
    CpDescriptorPool,
    CpEndCommand,
    CpResetFence,
    CpSubmit,
    CpResetCommand,
    DetilePipeline,
    BufferView(vk::Format),
}

thread_local! {
    static ARMED: RefCell<Vec<Call>> = const { RefCell::new(Vec::new()) };
}

struct Restore(Vec<Call>);

impl Drop for Restore {
    fn drop(&mut self) {
        ARMED.with(|armed| *armed.borrow_mut() = std::mem::take(&mut self.0));
    }
}

pub(crate) fn with_failures<T>(calls: &[Call], run: impl FnOnce() -> T) -> T {
    let _restore = Restore(ARMED.with(|armed| armed.replace(calls.to_vec())));
    let value = run();
    ARMED.with(|armed| assert!(armed.borrow().is_empty(), "unreached Vulkan calls: {:?}", armed.borrow()));
    value
}

pub(crate) fn armed(call: Call) -> bool {
    ARMED.with(|armed| armed.borrow().contains(&call))
}

pub(crate) fn take(call: Call) -> Option<vk::Result> {
    ARMED.with(|armed| {
        let mut armed = armed.borrow_mut();
        let index = armed.iter().position(|&next| next == call)?;
        armed.remove(index);
        // The Return Codes for vkAllocateMemory, vkCreateBuffer and
        // vkCreateComputePipelines and vkCreateBufferView each include "VK_ERROR_OUT_OF_HOST_MEMORY".
        Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
    })
}

#[test]
fn vulkan_failure_is_one_shot_thread_local_and_unwind_safe() {
    let call = Call::DetilePipeline;
    with_failures(&[call], || {
        assert_eq!(std::thread::spawn(move || take(call)).join().unwrap(), None);
        let inner = Call::HostBuffer(vk::BufferUsageFlags::STORAGE_BUFFER);
        assert!(std::panic::catch_unwind(|| with_failures(&[inner], || panic!("unwind before the call"))).is_err());
        assert_eq!(take(inner), None);
        assert_eq!(take(call), Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!(take(call), None);
    });
    assert_eq!(take(call), None);
}
