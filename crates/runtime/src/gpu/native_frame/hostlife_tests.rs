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
fn hostlife_cutover_default_changes_nothing_until_the_owners_word() {
    // The flip of the default waits for the owner's cutover word: while CUTOVER_DONE is false neither install defaults to native.
    assert!(!CUTOVER_DONE);
    assert!(!default_native(true));
    assert!(!default_native(false));
    assert!(!native_wanted(None, default_native(true)), "unset stays the old core on a player install");
    assert!(native_wanted(Some("1"), default_native(true)), "DS_NATIVE_FRAME=1 selects native as before");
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
    assert_eq!(sink.logs.lock().len(), 1, "logged once");
    assert!(sink.logs.lock()[0].contains("vkQueueSubmit2"));
    assert_eq!(*sink.ends.lock(), vec![(crate::EXIT_DEVICE_LOST, "the GPU device was lost".to_string(), Duration::from_secs(3))]);
    // A second and third report change nothing.
    assert!(!report_device_lost(&lost, &sink, "vkWaitSemaphores"));
    assert!(!report_device_lost(&lost, &sink, "vkGetSemaphoreCounterValue"));
    assert_eq!(sink.ends.lock().len(), 1);
    assert_eq!(sink.kept.lock().len(), 1);
    assert_eq!(sink.logs.lock().len(), 1);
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
    assert!(!lost.load(Ordering::SeqCst));
    assert!(free_allowed(), "the process flag is clear in a test build");
}

#[test]
fn hostlife_sources_are_wired() {
    let src = |p: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(p)).unwrap();
    let exec = src("src/gpu/exec.rs");
    assert!(exec.contains("hostlife::gate_by(std::env::var(\"DS_GPU\").ok().as_deref(), player_install())"), "wanted_on is the pure gate");
    assert!(exec.contains("hostlife::vk_init_failed("), "a failed vk::init goes through the sink");
    assert!(!exec.contains("crate::no_gpu_exit(&format!(\"Vulkan: {e}\"))"));
    let frame = src("src/gpu/native_frame/mod.rs");
    assert!(frame.contains("hostlife::native_wanted(std::env::var(\"DS_NATIVE_FRAME\")"), "selected() is the pure engine rule");
    let submit = src("src/gpu/native_frame/submit/mod.rs");
    let fail = &submit[submit.find("fn fail(&self").unwrap()..submit.find("fn fail_stop").unwrap()];
    assert!(fail.contains("if e == BackendError::DeviceLost") && fail.contains("hostlife::device_lost(what)"), "{fail}");
}
