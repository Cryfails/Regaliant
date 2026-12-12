//! `NativeImages::drop` never panics and never reaches the device while its thread unwinds (the 0xc0000409 test-process aborts, fixm6abort).
//!
//! The Rust Reference ("Destructors"): a panic in a destructor that runs during unwinding aborts the process. A store that held surfaces made
//! without a device (the pure tests' stores) called `ctx()` in its destructor, which panics when no device was made in the process: a failing
//! test of such a store ended the whole test process (every other test's report with it) instead of failing alone. Each test runs in its own
//! child process (`test_state::isolated`), so no earlier test has made the process device: that state is what makes the fault certain.

use super::*;
use super::refill::{entry, layout_of};
use crate::mem::test_state;

const A: u64 = 0x40_0000;

/// A store that holds one surface with no device image (null handles).
fn held() -> NativeImages {
    let mut s = NativeImages::new();
    s.surf_insert(A, entry(A, layout_of(27, 56, 64, 64, 1, 1), vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    assert_eq!(s.active.surfaces.len(), 1);
    s
}

/// Must change: a thread that panics while a store holds surfaces unwinds to its catcher; the store's drop adds no second panic and no abort.
#[test]
fn a_store_dropped_by_an_unwinding_thread_does_not_abort_the_process() {
    if !test_state::isolated(concat!(module_path!(), "::a_store_dropped_by_an_unwinding_thread_does_not_abort_the_process")) { return }
    assert!(crate::gpu::vk::try_ctx().is_none(), "the child has no device");
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _s = held();
        panic!("the first panic of the thread");
    }));
    let payload = caught.expect_err("the first panic reaches the catcher");
    assert_eq!(payload.downcast_ref::<&str>().copied(), Some("the first panic of the thread"));
    // The same thread carries on and drops a store the ordinary way.
    drop(NativeImages::new());
}

/// Must change: a store that holds surfaces on a process with no device is dropped without a panic (there is no device object to destroy).
#[test]
fn a_store_of_surfaces_without_a_device_drops_quietly() {
    if !test_state::isolated(concat!(module_path!(), "::a_store_of_surfaces_without_a_device_drops_quietly")) { return }
    assert!(crate::gpu::vk::try_ctx().is_none(), "the child has no device");
    drop(held());
}

/// Must change nothing: an empty store drops without a log line or a device call, unwinding or not.
#[test]
fn an_empty_store_drops_the_same_way_unwinding_or_not() {
    if !test_state::isolated(concat!(module_path!(), "::an_empty_store_drops_the_same_way_unwinding_or_not")) { return }
    drop(NativeImages::new());
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _s = NativeImages::new();
        panic!("unwinding with an empty store");
    }));
    assert!(caught.is_err());
}
