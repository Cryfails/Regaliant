//! Tests of the lost-device funnel (`hostlife::lost`): every value of the result code, native and not, the pair form, the raw form,
//! and the made-up present and acquire. A recording sink stands in for the exit (`report_device_lost` on a made-up flag).

use super::lost::note_with;
use super::super::hostlife::{report_device_lost, vk_lost, vk_lost_pair, lost_code, is_lost_code, Sink, DEVICE_LOST_DELAY};
use ash::vk;
use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[derive(Default)]
struct Rec {
    kept: Mutex<Vec<String>>,
    logs: Mutex<Vec<String>>,
    ends: Mutex<Vec<(u32, String, Duration)>>,
}

impl Sink for Rec {
    fn keep_run(&self, reason: &str) {
        self.kept.lock().push(reason.to_string());
    }
    fn log(&self, line: &str) {
        self.logs.lock().push(line.to_string());
    }
    fn end(&self, code: u32, reason: &str, after: Duration) {
        self.ends.lock().push((code, reason.to_string(), after));
    }
    fn fault_report(&self) -> Vec<String> {
        vec!["(no VK_EXT_device_fault)".to_string()]
    }
}

/// Every result code the tests cover: the core range, and the swapchain, surface and full-screen codes a present or acquire returns.
fn every_code() -> Vec<vk::Result> {
    let mut v: Vec<vk::Result> = (-50..=50).map(vk::Result::from_raw).collect();
    for raw in [-1_000_000_000, -1_000_000_001, -1_000_001_003, -1_000_001_004, -1_000_255_000, 1_000_001_003, 1_000_268_000] {
        v.push(vk::Result::from_raw(raw));
    }
    v
}

#[test]
fn hostlife_lost_is_decided_by_the_code_for_every_value() {
    // Vulkan spec: VK_ERROR_DEVICE_LOST is -4; no other value is the loss.
    assert_eq!(vk::Result::ERROR_DEVICE_LOST.as_raw(), -4);
    for e in every_code() {
        assert_eq!(is_lost_code(e), e == vk::Result::ERROR_DEVICE_LOST, "{e:?}");
        let calls = Cell::new(0);
        let natives = Cell::new(0);
        let out = note_with(e, "x", || { natives.set(natives.get() + 1); true }, |_| { calls.set(calls.get() + 1); true });
        assert_eq!(out, e, "the result comes back unchanged ({e:?})");
        assert_eq!(calls.get(), usize::from(e == vk::Result::ERROR_DEVICE_LOST), "{e:?}");
        assert_eq!(natives.get(), usize::from(e == vk::Result::ERROR_DEVICE_LOST), "the native test is asked only for a loss ({e:?})");
    }
}

#[test]
fn hostlife_lost_text_of_the_error_never_names_it() {
    // Why the submit decision is by code: ash's text of the loss does not hold the name the old string match looked for.
    let text = format!("{}", vk::Result::ERROR_DEVICE_LOST);
    assert!(!text.contains("ERROR_DEVICE_LOST"), "{text}");
    assert!(text.contains("lost"), "{text}");
    let formatted = format!("vkQueueSubmit2: {}", vk::Result::ERROR_DEVICE_LOST);
    assert!(!formatted.contains("ERROR_DEVICE_LOST"));
    // The typed form keeps it: the code decides.
    assert_eq!(super::super::issue::barrier::submit_stop(vk::Result::ERROR_DEVICE_LOST, |_| true), "device_lost");
}

#[test]
fn hostlife_lost_an_old_core_run_reports_nothing() {
    // The shared call sites belong to the old core too: outside the native engine nothing is reported and nothing changes.
    let calls = Cell::new(0);
    let out = note_with(vk::Result::ERROR_DEVICE_LOST, "x", || false, |_| { calls.set(calls.get() + 1); true });
    assert_eq!(out, vk::Result::ERROR_DEVICE_LOST);
    assert_eq!(calls.get(), 0);
}

/// A made-up present: the shape of `vk::present`'s `queue_present` site (`Result<bool, vk::Result>` mapped by the funnel), reporting to a made-up flag and sink.
fn fake_present(result: Result<bool, vk::Result>, lost: &AtomicBool, sink: &Rec) -> Result<bool, vk::Result> {
    result.map_err(|e| note_with(e, "vkQueuePresentKHR", || true, |w| report_device_lost(lost, sink, w)))
}

/// A made-up acquire: `Result<(u32, bool), vk::Result>` as `acquire_next_image` returns.
fn fake_acquire(result: Result<(u32, bool), vk::Result>, lost: &AtomicBool, sink: &Rec) -> Result<(u32, bool), vk::Result> {
    result.map_err(|e| note_with(e, "vkAcquireNextImageKHR", || true, |w| report_device_lost(lost, sink, w)))
}

#[test]
fn hostlife_lost_at_present_reports_once_and_at_acquire_reports_once_more_does_nothing() {
    let lost = AtomicBool::new(false);
    let sink = Rec::default();
    assert_eq!(fake_present(Err(vk::Result::ERROR_DEVICE_LOST), &lost, &sink), Err(vk::Result::ERROR_DEVICE_LOST));
    assert!(lost.load(Ordering::SeqCst));
    assert_eq!(sink.ends.lock().len(), 1);
    assert_eq!(sink.ends.lock()[0], (crate::EXIT_DEVICE_LOST, "the GPU device was lost".to_string(), DEVICE_LOST_DELAY));
    assert!(sink.logs.lock()[0].contains("vkQueuePresentKHR"));
    // The acquire that sees the same loss next adds nothing.
    assert_eq!(fake_acquire(Err(vk::Result::ERROR_DEVICE_LOST), &lost, &sink), Err(vk::Result::ERROR_DEVICE_LOST));
    assert_eq!((sink.ends.lock().len(), sink.kept.lock().len(), sink.logs.lock().len()), (1, 1, 2));
    // Each path alone, on a fresh flag, reports exactly once.
    for acquire_first in [true, false] {
        let lost = AtomicBool::new(false);
        let sink = Rec::default();
        if acquire_first {
            fake_acquire(Err(vk::Result::ERROR_DEVICE_LOST), &lost, &sink).ok();
        } else {
            fake_present(Err(vk::Result::ERROR_DEVICE_LOST), &lost, &sink).ok();
        }
        assert_eq!((sink.ends.lock().len(), sink.kept.lock().len(), sink.logs.lock().len()), (1, 1, 2), "acquire_first {acquire_first}");
        assert!(sink.logs.lock()[0].contains(if acquire_first { "vkAcquireNextImageKHR" } else { "vkQueuePresentKHR" }));
    }
}

#[test]
fn hostlife_lost_a_working_device_and_other_errors_never_call_the_sink() {
    let lost = AtomicBool::new(false);
    let sink = Rec::default();
    assert_eq!(fake_present(Ok(true), &lost, &sink), Ok(true));
    assert_eq!(fake_present(Ok(false), &lost, &sink), Ok(false));
    assert_eq!(fake_acquire(Ok((2, false)), &lost, &sink), Ok((2, false)));
    for e in every_code().into_iter().filter(|&e| e != vk::Result::ERROR_DEVICE_LOST) {
        assert_eq!(fake_present(Err(e), &lost, &sink), Err(e), "{e:?}");
        assert_eq!(fake_acquire(Err(e), &lost, &sink), Err(e), "{e:?}");
    }
    // The out-of-date and surface-lost results of the swapchain are not a device loss.
    for e in [vk::Result::ERROR_OUT_OF_DATE_KHR, vk::Result::SUBOPTIMAL_KHR, vk::Result::ERROR_SURFACE_LOST_KHR, vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT] {
        assert_eq!(fake_present(Err(e), &lost, &sink), Err(e));
    }
    assert!(!lost.load(Ordering::SeqCst));
    assert!(sink.kept.lock().is_empty() && sink.logs.lock().is_empty() && sink.ends.lock().is_empty());
}

#[test]
fn hostlife_lost_the_host_funnels_report_a_loss_and_return_every_value_unchanged() {
    // The real funnels (in a test build `device_lost` counts its calls instead of ending the run).
    let before = super::super::hostlife::test_reports();
    assert_eq!(Err::<(), _>(vk::Result::ERROR_DEVICE_LOST).map_err(vk_lost("vkWaitForFences")), Err(vk::Result::ERROR_DEVICE_LOST));
    let after_one = super::super::hostlife::test_reports();
    assert!(after_one > before, "a lost device reached hostlife::device_lost");
    assert_eq!(lost_code(vk::Result::ERROR_DEVICE_LOST, "vkCreatePipelineBinariesKHR"), vk::Result::ERROR_DEVICE_LOST);
    assert!(super::super::hostlife::test_reports() > after_one);
    for e in every_code() {
        assert_eq!(Err::<u32, _>(e).map_err(vk_lost("vkX")), Err(e));
        assert_eq!(lost_code(e, "vkX"), e);
    }
    assert_eq!(Ok::<u32, vk::Result>(7).map_err(vk_lost("vkX")), Ok(7));
    assert_eq!(lost_code(vk::Result::SUCCESS, "vkX"), vk::Result::SUCCESS);
}

#[test]
fn hostlife_lost_pair_creators_keep_their_pair_and_report_a_loss() {
    // `vkCreateGraphicsPipelines`, `vkCreateComputePipelines`, `vkCreateShadersEXT`: `Err((objects made, result))`.
    let before = super::super::hostlife::test_reports();
    let r = Err::<Vec<u8>, _>((vec![1u8, 2], vk::Result::ERROR_DEVICE_LOST)).map_err(vk_lost_pair("vkCreateShadersEXT"));
    assert_eq!(r, Err((vec![1u8, 2], vk::Result::ERROR_DEVICE_LOST)));
    assert!(super::super::hostlife::test_reports() > before);
    for e in every_code().into_iter().filter(|&e| e != vk::Result::ERROR_DEVICE_LOST) {
        assert_eq!(Err::<Vec<u8>, _>((vec![9u8], e)).map_err(vk_lost_pair("vkCreateComputePipelines")), Err((vec![9u8], e)));
    }
    assert_eq!(Ok::<Vec<u8>, (Vec<u8>, vk::Result)>(vec![3u8]).map_err(vk_lost_pair("vkCreateComputePipelines")), Ok(vec![3u8]));
}

#[test]
fn hostlife_lost_present_acquire_and_submit_sites_carry_the_funnel() {
    // The sites the made-up present and acquire stand for: the real calls end in the funnel (the audit finds every other one).
    let src = |p: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(p)).unwrap();
    let present = src("src/gpu/vk/present.rs");
    // One wrapper makes the device call and ends in the funnel; both presenting sites (the legacy path and `present_with`) go through it.
    assert_eq!(present.matches(".queue_present(").count(), 1, "the only raw device present is in the wrapper");
    assert_eq!(present.matches("c.swapchain_d.queue_present(queue, info).map_err(vk_lost(\"vkQueuePresentKHR\"))").count(), 1, "the wrapper ends in the funnel");
    assert_eq!(present.matches("queue_present(Backend::Legacy, c, *q, &pi)").count() + present.matches("queue_present(backend, c, *q, &pi)").count(), 2, "both present calls");
    assert_eq!(present.matches(".acquire_next_image(").count(), 2);
    assert_eq!(present.matches(".acquire_next_image(").count(), present.matches("map_err(vk_lost(\"vkAcquireNextImage\"))").count());
    let vk = src("src/gpu/vk/mod.rs");
    assert!(vk.contains("pub fn submit_typed(") && vk.contains("pub fn submit_cmds_typed("));
    let barrier = src("src/gpu/native_frame/issue/barrier.rs");
    assert!(barrier.contains("c.submit_typed(self.cmd, &[], &[], self.fence)"), "the recorder submits with the typed result");
    assert!(!barrier.contains("e.contains(\"ERROR_DEVICE_LOST\")"), "no match on the text of the error");
}
