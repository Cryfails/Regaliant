//! Scoped Vulkan error responses for native-path unit tests.

use ash::vk;
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    CreateImage,
    BindImageMemory,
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
    DepthScratchView,
    DepthAttachmentView,
    ColorAttachmentView,
}

thread_local! {
    static ARMED: RefCell<Vec<Call>> = const { RefCell::new(Vec::new()) };
    static CP_HEAP: RefCell<Option<CpHeapProbe>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
pub(crate) struct CpHeapReport {
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub budget: Option<vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'static>>,
    pub requirements: vk::MemoryRequirements,
    pub eligible_types: u32,
}

struct CpHeapProbe {
    report: CpHeapReport,
    memory_type: Option<u32>,
}

pub(crate) fn with_cp_heap_report<T>(report: CpHeapReport, run: impl FnOnce() -> T) -> (T, Option<u32>) {
    struct Restore(Option<CpHeapProbe>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CP_HEAP.with(|probe| *probe.borrow_mut() = self.0.take());
        }
    }

    let _restore = Restore(CP_HEAP.with(|probe| probe.replace(Some(CpHeapProbe { report, memory_type: None }))));
    let result = run();
    let memory_type = CP_HEAP.with(|probe| probe.borrow().as_ref().unwrap().memory_type);
    (result, memory_type)
}

pub(super) fn cp_heap_report() -> Option<CpHeapReport> {
    CP_HEAP.with(|probe| probe.borrow().as_ref().map(|probe| probe.report))
}

pub(super) fn cp_heap_allocate(memory_type: u32) -> Option<vk::Result> {
    CP_HEAP.with(|probe| {
        let mut probe = probe.borrow_mut();
        let probe = probe.as_mut()?;
        assert_eq!(probe.memory_type.replace(memory_type), None, "multiple allocations in one CP attempt");
        // Do not pass a synthetic memory type index to the real device.
        Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
    })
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
        // The Vulkan Return Codes for these operations include "VK_ERROR_OUT_OF_HOST_MEMORY".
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
