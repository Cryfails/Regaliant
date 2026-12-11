//! Classes of the inputs offered to the native guards. The receipt comes
//! from the actual guard with its original return value.
use crate::translate::TestsDeclare;

// Vulkan Pipeline Layouts and Push Constants. Fixed layout and batch
// command selection are independently supplied to this guard.
pub fn fixed_batch_class(fixed: bool, batched: bool) -> &'static str {
    match (fixed, batched) {
        (false, false) => "push-single",
        (false, true) => "push-batched",
        (true, false) => "fixed-single",
        (true, true) => "fixed-batched",
    }
}

// Vulkan Fragment Operations and SPV_AMD_shader_early_and_late_fragment_tests.
// The native emitter admits one of three declaration modes. Independently,
// a program may write depth/stencil (including a device-dropped export).
pub fn depth_declaration_class(mode: TestsDeclare, exports: bool) -> &'static str {
    match (mode, exports) {
        (TestsDeclare::Nothing, false) => "ordinary-no-export",
        (TestsDeclare::Nothing, true) => "ordinary-export",
        (TestsDeclare::EarlyFragmentTests, false) => "early-no-export",
        (TestsDeclare::EarlyFragmentTests, true) => "early-export",
        (TestsDeclare::EarlyAndLateFragmentTests, false) => "early-late-no-export",
        (TestsDeclare::EarlyAndLateFragmentTests, true) => "early-late-export",
    }
}

// VK_KHR_vulkan_memory_model / SPV_KHR_vulkan_memory_model. The effect
// analysis and the device capability bit are independent operands.
pub fn pops_memory_class(needs_memory: bool, offered: bool) -> &'static str {
    match (needs_memory, offered) {
        (false, false) => "no-ordering-unoffered",
        (false, true) => "no-ordering-offered",
        (true, true) => "ordered-memory-offered",
        (true, false) => "ordered-memory-unoffered",
    }
}
