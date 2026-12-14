//! Tests of the host lifecycle rules (`hostlife`): the gate and engine decisions for every value, the first device-lost
//! report and the later ones, a failed Vulkan start-up, the free-path flag. A recording sink stands in for the exit.

use super::hostlife::*;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[derive(Default)]
struct Rec {
    kept: Mutex<Vec<String>>,
    logs: Mutex<Vec<String>>,
    ends: Mutex<Vec<(u32, String, Duration)>>,
    /// How many times the device's fault report was asked for, and the order of the sink's calls.
    faults: Mutex<u32>,
    order: Mutex<Vec<&'static str>>,
}

impl Sink for Rec {
    fn keep_run(&self, reason: &str) {
        self.kept.lock().push(reason.to_string());
        self.order.lock().push("keep");
    }
    fn log(&self, line: &str) {
        self.logs.lock().push(line.to_string());
        self.order.lock().push("log");
    }
    fn end(&self, code: u32, reason: &str, after: Duration) {
        self.ends.lock().push((code, reason.to_string(), after));
        self.order.lock().push("end");
    }
    fn fault_report(&self) -> Vec<String> {
        *self.faults.lock() += 1;
        self.order.lock().push("fault");
        vec!["device fault: 'made up' (1 address infos, 0 vendor infos)".to_string(), "address info 0: WRITE_INVALID_EXT at 0x1000: outside every engine allocation".to_string()]
    }
}

#[test]
fn hostlife_gate_by_every_value() {
    for player in [false, true] {
        assert!(gate_by(Some("1"), player), "DS_GPU=1 is on (player {player})");
        for other in ["0", "", "true", "2", "on", " 1"] {
            assert!(!gate_by(Some(other), player), "DS_GPU={other:?} is off (player {player})");
        }
    }
    assert!(gate_by(None, true), "unset is on for a player install");
    assert!(!gate_by(None, false), "unset is off for a development checkout (as before)");
}

#[test]
fn hostlife_native_wanted_every_value() {
    // A player install, the default flip given.
    assert!(native_wanted(None, true), "unset on a player install is native");
    assert!(native_wanted(Some("1"), true));
    assert!(!native_wanted(Some("0"), true), "DS_NATIVE_FRAME=0 selects the old core");
    for other in ["", "true", "2"] {
        assert!(!native_wanted(Some(other), true), "{other:?} is not 1");
    }
    // A development checkout: as `enabled_by` always was.
    assert!(!native_wanted(None, false), "unset on a development checkout is the old core");
    assert!(native_wanted(Some("1"), false));
    assert!(!native_wanted(Some("0"), false));
    for v in [None, Some(""), Some("0"), Some("true"), Some("2"), Some("1")] {
        assert_eq!(native_wanted(v, false), super::enabled_by(v), "a development checkout follows enabled_by for {v:?}");
    }
}

#[test]
fn hostlife_cutover_defaults_player_installs_to_native() {
    assert!(CUTOVER_DONE);
    assert!(default_native(true));
    assert!(!default_native(false));
    assert!(native_wanted(None, default_native(true)));
    assert!(!native_wanted(Some("0"), default_native(true)));
}

#[test]
fn hostlife_first_device_lost_ends_once_later_reports_do_nothing() {
    let lost = AtomicBool::new(false);
    let sink = Rec::default();
    assert!(free_allowed_by(&lost));
    assert!(report_device_lost(&lost, &sink, "vkQueueSubmit2"));
    assert!(lost.load(Ordering::SeqCst), "the process flag is set");
    assert!(!free_allowed_by(&lost), "every free path reads it");
    assert_eq!(*sink.kept.lock(), vec!["the GPU device was lost".to_string()], "the run directory is kept");
    // The loss line, then the device's fault report lines (the made-up sink's two), all before the end.
    assert_eq!(sink.logs.lock().len(), 3, "logged once: the loss line and the report's two lines");
    assert!(sink.logs.lock()[0].contains("vkQueueSubmit2"));
    assert_eq!(sink.logs.lock()[1], "hostlife: device fault: device fault: 'made up' (1 address infos, 0 vendor infos)");
    assert!(sink.logs.lock()[2].contains("WRITE_INVALID_EXT at 0x1000") && sink.logs.lock()[2].contains("outside every engine allocation"));
    assert_eq!(*sink.faults.lock(), 1, "the report is read once");
    assert_eq!(*sink.order.lock(), vec!["keep", "log", "fault", "log", "log", "end"], "the report is logged before the game ends");
    assert_eq!(*sink.ends.lock(), vec![(crate::EXIT_DEVICE_LOST, "the GPU device was lost".to_string(), Duration::from_secs(3))]);
    // A second and third report change nothing.
    assert!(!report_device_lost(&lost, &sink, "vkWaitSemaphores"));
    assert!(!report_device_lost(&lost, &sink, "vkGetSemaphoreCounterValue"));
    assert_eq!(sink.ends.lock().len(), 1);
    assert_eq!(sink.kept.lock().len(), 1);
    assert_eq!(sink.logs.lock().len(), 3);
    assert_eq!(*sink.faults.lock(), 1, "later reports do not read the device's report again");
    assert!(!free_allowed_by(&lost));
}

#[test]
fn hostlife_device_lost_player_message_is_the_graphics_card_text() {
    let text = crate::fatal_text(crate::EXIT_DEVICE_LOST, "the GPU device was lost");
    assert!(text.contains("The graphics card stopped responding"), "{text}");
    assert_eq!(crate::EXIT_DEVICE_LOST, 5, "the launcher's code");
}

#[test]
fn hostlife_vulkan_init_failure_ends_with_the_player_message() {
    let sink = Rec::default();
    vk_init_failed(&sink, "no device");
    assert_eq!(*sink.ends.lock(), vec![(crate::EXIT_NO_GPU, "Vulkan: no device".to_string(), Duration::ZERO)]);
    assert!(sink.kept.lock().is_empty() && sink.logs.lock().is_empty());
    let text = crate::fatal_text(crate::EXIT_NO_GPU, "Vulkan: no device");
    assert!(text.contains("could not start the graphics card (Vulkan: no device)"), "{text}");
}

#[test]
fn hostlife_working_device_calls_nothing() {
    // The change-nothing case: DS_NATIVE_FRAME=1, a working device: no report, no sink call, the flag stays clear.
    let lost = AtomicBool::new(false);
    let sink = Rec::default();
    assert!(native_wanted(Some("1"), false));
    assert!(gate_by(Some("1"), false));
    assert!(free_allowed_by(&lost));
    assert!(sink.kept.lock().is_empty() && sink.logs.lock().is_empty() && sink.ends.lock().is_empty());
    assert_eq!(*sink.faults.lock(), 0, "a working device never asks for the fault report");
    assert!(!lost.load(Ordering::SeqCst));
    assert!(free_allowed(), "the process flag is clear in a test build");
}

#[test]
fn hostlife_device_without_the_extension_logs_the_named_fallback_on_loss() {
    // A sink whose device does not offer VK_EXT_device_fault (`faultnames::fault_lines(None, ..)`): the fallback line is the report.
    struct NoExt(Rec);
    impl Sink for NoExt {
        fn keep_run(&self, r: &str) {
            self.0.keep_run(r)
        }
        fn log(&self, l: &str) {
            self.0.log(l)
        }
        fn end(&self, c: u32, r: &str, a: Duration) {
            self.0.end(c, r, a)
        }
        fn fault_report(&self) -> Vec<String> {
            super::faultnames::fault_lines(None, &|_, _, _| Vec::new())
        }
    }
    let lost = AtomicBool::new(false);
    let sink = NoExt(Rec::default());
    assert!(report_device_lost(&lost, &sink, "vkQueueSubmit2"));
    assert_eq!(sink.0.logs.lock().len(), 2);
    assert_eq!(sink.0.logs.lock()[1], "hostlife: device fault: (no VK_EXT_device_fault)");
    assert_eq!(sink.0.ends.lock().len(), 1, "the game still ends");
}

#[test]
fn hostlife_sources_are_wired() {
    let src = |p: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(p)).unwrap();
    let exec = src("src/gpu/exec.rs");
    assert!(exec.contains("hostlife::gate_by(std::env::var(\"DS_GPU\").ok().as_deref(), player_install())"), "wanted_on is the pure gate");
    assert!(exec.contains("hostlife::vk_init_failed("), "a failed vk::init goes through the sink");
    assert!(!exec.contains("crate::no_gpu_exit(&format!(\"Vulkan: {e}\"))"));
    let frame = src("src/gpu/native_frame/mod.rs");
    assert!(frame.contains("hostlife::native_wanted(setting.as_deref(), default)"), "selected() uses the pure engine rule");
    // The adapter is chosen once, before any device exists, and the output settings are probed on that same instance and adapter.
    assert!(frame.contains("native_device::RuntimeDevice::select(output_settings::Output::instance_extensions)"));
    assert!(frame.contains("device.selected_adapter()"));
    assert!(frame.contains("Output::probe(instance, adapter)"));
    // The device is then made on the adapter that was selected (the selection is consumed by `start`), never on a second choice.
    let host = src("src/gpu/native_frame/native_device.rs");
    assert!(host.contains("runtime_vk::select_native_adapter(instance_extensions)"));
    assert!(host.contains("runtime_vk::init_native_selected(adapter, needs)"));
    let main = src("src/main.rs");
    assert!(main.contains("gpu::native_frame::install_game_services()"));
    assert!(main.contains("runtime_host::services::start_game(cfg.headless, &eboot)"));
    let submit = src("src/gpu/native_frame/submit/mod.rs");
    let fail = &submit[submit.find("fn fail(&self").unwrap()..submit.find("fn fail_stop").unwrap()];
    assert!(fail.contains("if e == BackendError::DeviceLost") && fail.contains("hostlife::device_lost(what)"), "{fail}");
}

use super::issue::barrier::{submit_stop, wait_stop};

/// The recorder's `submit_wait` on a fake device: `submit_err` is the result `c.submit_typed` returns, `wait_err` the fence wait's result.
/// Returns the stop names of both paths. Each reports to the same made-up flag and sink (what `hostlife::device_lost` does for the process).
fn fake_submit_wait(lost: &AtomicBool, sink: &Rec, submit_err: Option<ash::vk::Result>, wait_err: Option<ash::vk::Result>) -> (Option<&'static str>, Option<&'static str>) {
    let rep = |w: &str| report_device_lost(lost, sink, w);
    (submit_err.map(|e| submit_stop(e, rep)), wait_err.map(|e| wait_stop(e, rep)))
}

#[test]
fn hostlife_barrier_submit_device_lost_sets_the_flag_and_ends_once() {
    let lost = AtomicBool::new(false);
    let sink = Rec::default();
    let (s, _) = fake_submit_wait(&lost, &sink, Some(ash::vk::Result::ERROR_DEVICE_LOST), None);
    assert_eq!(s, Some("device_lost"));
    assert!(lost.load(Ordering::SeqCst) && !free_allowed_by(&lost));
    assert_eq!(sink.ends.lock().len(), 1);
    assert_eq!(sink.ends.lock()[0].0, crate::EXIT_DEVICE_LOST);
    assert_eq!(sink.kept.lock().len(), 1);
    assert_eq!(sink.logs.lock().len(), 3);
}

#[test]
fn hostlife_barrier_fence_wait_device_lost_sets_the_flag_and_ends_once() {
    let lost = AtomicBool::new(false);
    let sink = Rec::default();
    let (_, w) = fake_submit_wait(&lost, &sink, None, Some(ash::vk::Result::ERROR_DEVICE_LOST));
    assert_eq!(w, Some("device_lost"));
    assert!(lost.load(Ordering::SeqCst));
    assert_eq!(sink.ends.lock().len(), 1);
    assert_eq!(sink.ends.lock()[0], (crate::EXIT_DEVICE_LOST, "the GPU device was lost".to_string(), DEVICE_LOST_DELAY));
}

#[test]
fn hostlife_two_paths_reporting_give_one_exit() {
    // The barrier's submit, its fence wait and the spine (here: a direct report, as `Spine::fail` calls) all see the loss: one exit.
    let lost = AtomicBool::new(false);
    let sink = Rec::default();
    let (s, w) = fake_submit_wait(&lost, &sink, Some(ash::vk::Result::ERROR_DEVICE_LOST), Some(ash::vk::Result::ERROR_DEVICE_LOST));
    assert_eq!((s, w), (Some("device_lost"), Some("device_lost")));
    assert!(!report_device_lost(&lost, &sink, "spine"), "a third path adds nothing");
    assert_eq!(sink.ends.lock().len(), 1);
    assert_eq!(sink.kept.lock().len(), 1);
    assert_eq!(sink.logs.lock().len(), 3);
}

#[test]
fn hostlife_barrier_other_errors_keep_their_names_and_call_nothing() {
    // Must change nothing: every other Vulkan result keeps its old stop name and never reaches the sink or the flag.
    let lost = AtomicBool::new(false);
    let sink = Rec::default();
    for r in [ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY, ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, ash::vk::Result::ERROR_UNKNOWN, ash::vk::Result::ERROR_INITIALIZATION_FAILED] {
        assert_eq!(submit_stop(r, |w| report_device_lost(&lost, &sink, w)), "vk_submit_failed", "{r:?}");
    }
    for r in [ash::vk::Result::TIMEOUT, ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY, ash::vk::Result::ERROR_UNKNOWN, ash::vk::Result::NOT_READY] {
        assert_eq!(wait_stop(r, |w| report_device_lost(&lost, &sink, w)), "vk_wait_failed", "{r:?}");
    }
    assert!(!lost.load(Ordering::SeqCst));
    assert!(sink.kept.lock().is_empty() && sink.logs.lock().is_empty() && sink.ends.lock().is_empty());
}

#[test]
fn hostlife_barrier_sources_report_to_hostlife() {
    let src = |p: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(p)).unwrap();
    let b = src("src/gpu/native_frame/issue/barrier.rs");
    let (_, rest) = b.split_once("fn submit_wait_with_draw_seal").unwrap();
    let (body, _) = rest.split_once("fn fail_next_draw_recording").unwrap();
    assert_eq!(body.matches("submitted, super::super::hostlife::device_lost)").count(), 2);
    assert!(body.contains("let waited = if IMAGE_SEAL"));
    assert!(body.contains("take_picture_fence("));
    assert!(!body.contains("ERROR_DEVICE_LOST"), "no path names the loss without reporting it");
    let (_, rest) = b.split_once("fn decide_picture_fence").unwrap();
    let (wait, take) = rest.split_once("fn take_picture_fence").unwrap();
    let (take, _) = take.split_once("impl VkRecorder").unwrap();
    assert!(take.contains("decide_picture_fence(evaluation, waited)"));
    assert!(wait.contains("wait_stop(error, super::super::hostlife::device_lost)"));
    let draw = src("src/gpu/native_frame/draw.rs");
    let (_, rest) = draw.split_once("fn queue_submit_result").unwrap();
    let (predicate, _) = rest.split_once("fn adopt_queue_submit_result").unwrap();
    assert!(predicate.contains("submit_stop(error, report_lost)"));
}
