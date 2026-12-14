//! Host lifecycle rules of the native engine (lane ex1hostlife): which engine a start selects, what a lost device
//! and a failed Vulkan start-up do, and the one process-wide lost flag every free path reads.
//!
//! * Reference GPU gate (`gate_by`): GPU work is executed when `DS_GPU=1`, or when `DS_GPU` is unset on a player install.
//!   Any other value leaves the reference renderer decoding only. The native renderer starts its own Vulkan device.
//! * Engine (`native_wanted`): the native reader is the default engine of a player install; `DS_NATIVE_FRAME=0` selects
//!   the old core while it exists; a development checkout selects native only with `DS_NATIVE_FRAME=1` (as before).
//!   G478 made native the default for player installs.
//! * Lost device (`report_device_lost`): Vulkan spec, `VK_ERROR_DEVICE_LOST`: "the logical device ... has been lost";
//!   after a device loss the application destroys the device and treats its objects as invalid, nothing more can be
//!   drawn. A PC engine therefore ends the run: the first report sets the process flag, keeps the run directory
//!   (`crate::keep_run`), logs once, then ends the game with `EXIT_DEVICE_LOST` and the player message after the
//!   device's own reports are logged (`DEVICE_LOST_DELAY`, the old core's wait, `gpu::exec::lose_device`). Later
//!   reports do nothing. The old core's own flag and rule (`exec::lose_device`) are unchanged.
//! * Fault report: the first report also logs the device's own account of the loss before the game ends (`Sink::fault_report`:
//!   VK_EXT_device_fault, every address named by the native allocation that holds it, `faultnames`; a device without the
//!   extension logs `(no VK_EXT_device_fault)`). The live submit spine also freezes its bounded host record at the first loss
//!   and logs it alongside the driver report, including on devices without the extension. A working device never asks the driver.
//! * Failed start-up: `crate::no_gpu_exit` ends the game with `EXIT_NO_GPU` and a player message.
//!   The reference renderer reaches it through `vk_init_failed` and `HostSink`.
//! * Free paths (`is_lost`, `free_allowed`): after the flag no free path frees a Vulkan object (spec above: the
//!   objects are invalid, and the game ends within seconds).
//!
//! * Every path that learns of the loss reports it (Vulkan spec, same text: "the logical device ... has been lost" and a
//!   later call on it may return the same result, so any call can be the first to see it): `submit::Spine::fail` (the
//!   spine's `device::VkBackend`, whose every Vulkan result goes through `device::map`), and the recorder's own
//!   `issue::barrier::Recorder::submit_wait` (the walk's submit and its fence wait), through `stop_when_lost`.
//!
//! * Every Vulkan call that returns a `VkResult` ends in the funnel of `lost` (`vk_lost` on a `Result`, `lost_code` on a raw code):
//!   by the code, not the text, and for the native engine only (`lost` has the rules and the cost). `audit` is the source test that
//!   lists every such call in the native and shared Vulkan paths and fails on one that does not report.
//!
//! The exit and the message go through an injected `Sink` so the rules are tested without a process exit.
//! Cost: nothing per frame or per command (one atomic load in a free path, a set-once swap in a failure path; the fault report is
//! read once, in the first loss report).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

mod lost;
pub use lost::{is_lost as is_lost_code, lost_code, vk_lost, vk_lost_pair};
#[cfg(test)]
mod audit;
#[cfg(test)]
mod devicehold_audit;
#[cfg(test)]
mod lost_tests;

/// G478: a player install selects the native reader by default.
pub const CUTOVER_DONE: bool = true;

/// The time between the first device-lost report and the end of the game: the device's fault and checkpoint
/// reports are logged meanwhile (the old core's 3 s, `gpu::exec::lose_device`).
pub const DEVICE_LOST_DELAY: Duration = Duration::from_secs(3);

/// `v == 1` on, any other value off, unset the default.
fn on_by(value: Option<&str>, default: bool) -> bool {
    match value {
        Some(v) => v == "1",
        None => default,
    }
}

/// Reference GPU execution: `DS_GPU=1` on, any other value off, unset: on for a player install.
pub fn gate_by(env_ds_gpu: Option<&str>, player_install: bool) -> bool {
    on_by(env_ds_gpu, player_install)
}

/// The one decision which engine runs: `DS_NATIVE_FRAME=1` native, any other value the old core, unset: native on a
/// player install (`player_install` already reflects `default_native(...)`).
pub fn native_wanted(env_ds_native_frame: Option<&str>, player_install: bool) -> bool {
    on_by(env_ds_native_frame, player_install)
}

/// Whether an unset `DS_NATIVE_FRAME` means native: a player install, once the owner has given the cutover word.
pub fn default_native(player_install: bool) -> bool {
    player_install && CUTOVER_DONE
}

/// What the host does for the rules: the exit (after `after`), the log line, the kept run directory.
pub trait Sink {
    /// Keep this run's directory from pruning, naming why.
    fn keep_run(&self, reason: &str);
    /// One error line in the log.
    fn log(&self, line: &str);
    /// End the game with `code` and the player message for it, `reason` named in it, after `after` (zero: now).
    fn end(&self, code: u32, reason: &str, after: Duration);
    /// The device's own account of the loss, as log lines: its fault report with every faulting address named by the native
    /// allocation that holds it (`vk::fault_report_lines`; `faultnames::NO_DEVICE_FAULT` for a device without the extension).
    /// Called once, by the first report, before `end`.
    fn fault_report(&self) -> Vec<String>;
    /// Freeze and dump the native submit record independently of the driver offer.
    fn freeze_gpu_record(&self) {}
    fn log_gpu_record(&self) {}
}

/// The first device-lost report on `lost`: sets the flag, keeps the run directory, logs once, ends the game with
/// `EXIT_DEVICE_LOST` after `DEVICE_LOST_DELAY`. True for the first report, false (nothing done) for later ones.
pub fn report_device_lost(lost: &AtomicBool, sink: &dyn Sink, what: &str) -> bool {
    if lost.swap(true, Ordering::SeqCst) {
        return false;
    }
    sink.freeze_gpu_record();
    sink.keep_run("the GPU device was lost");
    sink.log(&format!("hostlife: the GPU device was lost ({what}): the game ends in {} s", DEVICE_LOST_DELAY.as_secs()));
    sink.log_gpu_record();
    // The device's own fault report, before the game ends (Vulkan spec, VK_EXT_device_fault: `vkGetDeviceFaultInfoEXT` is
    // for a device that returned VK_ERROR_DEVICE_LOST, which is why this is the first report and nothing earlier).
    for line in sink.fault_report() {
        sink.log(&format!("hostlife: device fault: {line}"));
    }
    sink.end(crate::EXIT_DEVICE_LOST, "the GPU device was lost", DEVICE_LOST_DELAY);
    true
}

/// The stop name for an error of a Vulkan call outside the spine: `lost_name` when the call returned
/// `VK_ERROR_DEVICE_LOST` (`is_lost`), else `other`. A lost device is first reported through `report` (the host:
/// `device_lost`; a test: `report_device_lost` on a made-up flag and sink), so the flag, the kept run directory and the
/// one exit happen whichever path saw it first. A working device (`is_lost` false) never calls `report`.
/// Cost: a compare on an error path only; nothing per frame or per command.
pub fn stop_when_lost(is_lost: bool, what: &str, report: impl FnOnce(&str) -> bool, lost_name: &'static str, other: &'static str) -> &'static str {
    if is_lost {
        report(what);
        lost_name
    } else {
        other
    }
}

/// A failed `vk::init`: the game ends at once with `EXIT_NO_GPU` and the player message.
pub fn vk_init_failed(sink: &dyn Sink, error: &str) {
    sink.end(crate::EXIT_NO_GPU, &format!("Vulkan: {error}"), Duration::ZERO);
}

/// Whether a free path may free a Vulkan object: not after the lost flag `lost`.
pub fn free_allowed_by(lost: &AtomicBool) -> bool {
    !lost.load(Ordering::Acquire)
}

/// The process-wide lost flag: set by the first `device_lost` report.
static LOST: AtomicBool = AtomicBool::new(false);

/// Whether the device was lost (the process flag).
#[allow(dead_code)] // read by the free paths (imagelife retire, window frees) as they land
pub fn is_lost() -> bool {
    LOST.load(Ordering::Acquire)
}

/// Whether a free path may free a Vulkan object now (the process flag).
#[allow(dead_code)] // read by the free paths (imagelife retire, window frees) as they land
pub fn free_allowed() -> bool {
    free_allowed_by(&LOST)
}

/// The host's sink: the real log, run directory, message box and exit.
pub struct HostSink;

impl Sink for HostSink {
    fn keep_run(&self, reason: &str) {
        crate::keep_run(reason);
    }

    fn log(&self, line: &str) {
        crate::error!("{line}");
    }

    fn fault_report(&self) -> Vec<String> {
        crate::gpu::vk::fault_report_lines()
    }

    fn freeze_gpu_record(&self) {
        super::submit::lossrec::freeze();
    }

    fn log_gpu_record(&self) {
        super::submit::lossrec::dump(|line| self.log(line));
    }

    fn end(&self, code: u32, reason: &str, after: Duration) {
        if code == crate::EXIT_DEVICE_LOST {
            super::live::report_gpu_refusal_census();
        }
        let reason = reason.to_string();
        if after.is_zero() {
            end_now(code, &reason);
        }
        // (The reporting thread is a game or completion thread that goes on meanwhile: the exit is its own thread.)
        let _ = std::thread::Builder::new().name("device-lost".into()).spawn(move || {
            std::thread::sleep(after);
            end_now(code, &reason);
        });
    }
}

/// `EXIT_NO_GPU` ends as `crate::no_gpu_exit` (its thread summary needs the Vulkan context that is missing), others by `fatal_exit`.
fn end_now(code: u32, reason: &str) -> ! {
    if code == crate::EXIT_NO_GPU {
        crate::no_gpu_exit(reason)
    }
    crate::fatal_exit(code, reason)
}

/// The native submit saw `BackendError::DeviceLost` (`submit::Spine::fail`): the first report ends the run. In a test
/// build nothing is set or ended; the reports are counted (`test_reports`).
pub fn device_lost(what: &str) -> bool {
    #[cfg(not(test))]
    {
        report_device_lost(&LOST, &HostSink, what)
    }
    #[cfg(test)]
    {
        let _ = what;
        TEST_REPORTS.fetch_add(1, Ordering::SeqCst);
        true
    }
}

#[cfg(test)]
static TEST_REPORTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Test builds: the number of `device_lost` calls so far (other tests only add to it).
#[cfg(test)]
pub fn test_reports() -> u64 {
    TEST_REPORTS.load(Ordering::SeqCst)
}

#[cfg(test)]
mod lossrec_tests {
    use super::*;
    use crate::gpu::native_frame::faultnames::{self, RawFault};
    use std::cell::{Cell, RefCell};

    #[test]
    fn lossrec_freezes_and_logs_once_independent_of_the_driver_offer() {
        struct FakeSink {
            enabled: bool,
            vendor_binary: bool,
            calls: Cell<u32>,
            events: RefCell<Vec<String>>,
        }

        impl Sink for FakeSink {
            fn keep_run(&self, _: &str) {}
            fn log(&self, line: &str) { self.events.borrow_mut().push(line.to_string()); }
            fn end(&self, _: u32, _: &str, _: Duration) { self.log("end"); }
            fn freeze_gpu_record(&self) { self.log("freeze"); }
            fn log_gpu_record(&self) { self.log("engine record"); }

            fn fault_report(&self) -> Vec<String> {
                let raw = self.enabled.then(|| {
                    self.calls.set(self.calls.get() + 1);
                    RawFault { addresses: vec![("READ_INVALID".into(), 0x1234, 1)], binary_len: 32 * usize::from(self.vendor_binary), ..Default::default() }
                });
                faultnames::fault_lines(raw.as_ref(), &|_, _, _| Vec::new())
            }
        }

        for (advertised, feature, binary) in [(false, false, false), (true, false, false), (true, true, false), (true, true, true)] {
            let sink = FakeSink { enabled: advertised && feature, vendor_binary: binary, calls: Cell::new(0), events: RefCell::new(Vec::new()) };
            let lost = AtomicBool::new(false);
            assert!(report_device_lost(&lost, &sink, "first"));
            assert!(!report_device_lost(&lost, &sink, "second"));
            let events = sink.events.borrow();
            assert_eq!(events.first().unwrap(), "freeze");
            assert_eq!(events[2], "engine record");
            assert_eq!(events.last().unwrap(), "end");
            assert_eq!(sink.calls.get(), u32::from(sink.enabled));
            assert_eq!(events.iter().any(|line| line.contains("READ_INVALID")), sink.enabled);
            assert_eq!(events.iter().any(|line| line.contains(faultnames::NO_DEVICE_FAULT)), !sink.enabled);
        }
    }
}
