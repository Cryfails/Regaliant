//! Control for native-pass diagnostics and the LEGACY hand-over.

use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::desc;
pub(crate) mod clip;
mod sw_feed;
mod census;
mod compare;
pub(in crate::gpu) mod setters;
pub(crate) mod fault;
#[path = "../direct/mod.rs"]
pub(crate) mod direct;
pub(crate) mod cost;
pub(crate) mod draw_sites;
pub(crate) mod spotcap;
mod game;
pub(crate) mod handover;
mod members;
pub(crate) mod packet;
pub(in crate::gpu) mod oldcore;
pub(in crate::gpu) mod rres_w;
pub(in crate::gpu) mod rres_w2;
pub(in crate::gpu) mod rres_settle;
pub(in crate::gpu) mod rres_sampler;
pub(in crate::gpu) mod rres_slot;
pub(in crate::gpu) mod rres_texture;
pub(crate) mod memory;
pub(crate) mod order;
pub(super) mod witness;
pub(crate) use witness::record_shader_origin;
pub(crate) use readers::proof::{active as shader_proof_epoch, programmed as record_programmed_shader};
mod predict;
pub(crate) mod readers;
pub(in crate::gpu) mod tables;
pub(super) mod price;
pub(super) mod rank;
mod runs;
pub(super) mod span;
pub(crate) mod statefn;
mod viewport;

pub(crate) use span::{
    ACTIVE_WALKS, ADMISSION, GATE, STAMP_BIT, OLDCORE_WALKS, ORDER_WALKS, PACKET_WALKS, WITNESSES, indexed_issue, SubmitEntry, WriterKind, cancel_fiber, handover_active, patch_mode_stamp, exposed_payload_address, exposed_payload_range, gate_address, reserve_sh_values,
    instance_bind_hook, instance_gate_address, lifetimes_active, mapping_changed, new_fiber_lifetime, sealing_active, witnesses_active,
    walk_entry_hook, walk_exit_hook,
};
pub(crate) use span::fam2::{
    SITES as FAM2_SITES, admit as fam2_admit, entry_gate_address as fam2_entry_gate, entry_hook as fam2_entry_hook,
    exit_gate_address as fam2_exit_gate, exit_hook as fam2_exit_hook, patch_refused as fam2_patch_refused,
};
pub(crate) use span::fam2::rows::{
    ROW_SITES as FAM2_ROW_SITES, admit as fam2_rows_admit, hook_spec as fam2_row_spec, installed as fam2_rows_installed,
    patch_refused as fam2_rows_refused,
};
pub(crate) mod report;

struct BootRequest {
    level: Option<u64>,
    prepare: bool,
    shadow: bool,
}

/// `DS_NATIVE_SHADOW=1`: the native frame's own shadow of the walk capture (`report::shadow_tick`). The title's walk
/// and reader hooks read the game's calls directly. The windows arm themselves on the native reader's flips, set no
/// native_pass level, own no packet and take nothing from the old command decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shadow {
    Off,
    On,
    Refused(&'static str),
}

/// The shadow request's rule. `native_frame`: `DS_NATIVE_FRAME=1` given explicitly (install checks
/// `native_frame::selected()` again). A legacy level at boot keeps the shadow off.
fn shadow_request(raw: Option<&str>, native_frame: bool, level: Option<u64>) -> Shadow {
    match raw {
        None | Some("0") => Shadow::Off,
        Some("1") if !native_frame => Shadow::Refused("native_frame_off"),
        Some("1") if level_becomes_nonzero(level) => Shadow::Refused("native_pass_level_set"),
        Some("1") => Shadow::On,
        Some(_) => Shadow::Refused("invalid_value"),
    }
}

/// Whether the boot installs the walk and reader hooks.
fn prepares(level: Option<u64>, hooks: bool, shadow: Shadow) -> bool {
    level_becomes_nonzero(level) || hooks || shadow == Shadow::On
}

static BOOT_REQUEST: OnceLock<BootRequest> = OnceLock::new();
static REJECTED_SITE: OnceLock<u64> = OnceLock::new();
pub(super) const MAX_SAMPLE_RATE: u64 = 64;

static INSTALLED: AtomicBool = AtomicBool::new(false);
static CB_INIT_INSTALLED: AtomicBool = AtomicBool::new(false);
const CB_INIT_RVA: u64 = 0x1d0a4fb;

pub(crate) fn cb_init_ready() {
    CB_INIT_INSTALLED.store(true, Ordering::Release);
}


pub(super) const fn valid_level(level: u64) -> bool {
    matches!(level, 0 | 1 | 3)
}

fn parse_level(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok().filter(|&level| valid_level(level))
}

/// The level DS_NATIVE_PASS asks for at boot: None when unset, 0 when invalid.
fn boot_level(raw: Result<String, std::env::VarError>) -> Option<u64> {
    match raw {
        Err(std::env::VarError::NotPresent) => None,
        raw => Some(raw.ok().and_then(|raw| parse_level(&raw)).unwrap_or_else(|| {
            crate::warn!("native_pass: invalid DS_NATIVE_PASS (expected 0, 1 or 3). Starting off.");
            0
        })),
    }
}

/// Whether a boot level ends in a nonzero native_pass level: install_ready sets 1, finish_startup_handover
/// sets 3. DS_NATIVE_PASS_HOOKS=1 alone installs hooks but sets no level.
fn level_becomes_nonzero(level: Option<u64>) -> bool {
    matches!(level, Some(1 | 3))
}

/// For code that runs before install (device creation), where `tune::native_pass()` still reads 0:
/// the boot request will make native_pass 1 or 3.
pub(crate) fn nonzero_level_at_boot() -> bool {
    level_becomes_nonzero(boot_request().level)
}

fn boot_request() -> &'static BootRequest {
    BOOT_REQUEST.get_or_init(|| {
        let level = boot_level(std::env::var("DS_NATIVE_PASS"));
        spotcap::requested();
        let native_frame = super::native_frame::enabled_by(std::env::var("DS_NATIVE_FRAME").ok().as_deref());
        let shadow = shadow_request(std::env::var("DS_NATIVE_SHADOW").ok().as_deref(), native_frame, level);
        if let Shadow::Refused(reason) = shadow {
            crate::warn!("NPASS SHADOW_GAP label=NS reason={reason} (DS_NATIVE_SHADOW=1 needs DS_NATIVE_FRAME=1 and no DS_NATIVE_PASS level)");
        }
        let prepare = prepares(level, std::env::var("DS_NATIVE_PASS_HOOKS").as_deref() == Ok("1"), shadow);
        crate::hle::libs::fiber::set_boot_diagnostics(prepare);
        BootRequest { level, prepare, shadow: shadow == Shadow::On }
    })
}

/// A native shadow boot (`DS_NATIVE_SHADOW=1`): the legacy level and window controls are refused.
pub(crate) fn shadow_requested() -> bool {
    boot_request().shadow
}

/// Read the startup request once. Only the loader can make it effective.
pub(super) fn initial_value() -> u64 {
    boot_request();
    0
}

pub(super) fn default_value(level: u64) -> u64 {
    boot_request().level.unwrap_or(level)
}

pub(crate) fn requested_at_boot() -> bool {
    boot_request().prepare
}

pub(crate) fn reject_site(rva: u64, reason: &str) {
    if REJECTED_SITE.set(rva).is_ok() {
        crate::warn!("native_pass: startup preflight rejected eboot+{rva:#x} ({reason})");
    }
}

pub(crate) static INDEXED_ISSUE_RETURN: AtomicU64 = AtomicU64::new(0);
pub(crate) static ATTACHMENT_TITLE_BASE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn install_ready(issue_return: Option<u64>) {
    INDEXED_ISSUE_RETURN.store(issue_return.unwrap_or(0), Ordering::Release);
    crate::mem::enable_walk_copy();
    span::install();
    super::flightrec::measurement_enable(super::flightrec::MeasurementOwner::NativePass, true);
    INSTALLED.store(true, Ordering::Release);
    if boot_request().shadow {
        report::shadow_ready();
    } else if boot_request().level == Some(1) {
        let _ = set_level(1);
    }
}

pub(crate) fn finish_startup_handover() {
    if boot_request().level == Some(3) && INSTALLED.load(Ordering::Acquire)
        && let Err(error) = set_level(3)
    {
        crate::warn!("{error}");
    }
}

/// How long a process end waits for the shadow's flush row (`flush_at_process_end`).
const FLUSH_WAIT: std::time::Duration = std::time::Duration::from_secs(1);

/// Whether a boot's request makes the process end owe the shadow a flush: only a native shadow boot ever arms a
/// window (`install_ready`). No request taken, or any other boot, owes nothing.
fn flush_owed(request: Option<&BootRequest>) -> bool {
    request.is_some_and(|request| request.shadow)
}

/// Runs `work` on its own thread and waits at most `wait` for it. `false` when it did not finish in time (or the
/// thread could not start): the caller goes on and the work is left to the process end. The ending path must
/// never hang on a lock the work needs (a process that cannot end held the GPU lost, 2026-11-11, `no_gpu_exit`).
fn bounded(work: impl FnOnce() + Send + 'static, wait: std::time::Duration) -> bool {
    let (done, finished) = std::sync::mpsc::channel();
    let started = std::thread::Builder::new().name("npass-flush".into()).spawn(move || {
        work();
        let _ = done.send(());
    });
    started.is_ok() && finished.recv_timeout(wait).is_ok()
}

/// The process is ending (`shutdown`, `fatal_exit`): a shadow window still open names its own tallies and flushes its
/// direct counts (`report::shadow_flush_open`), which the host tick otherwise draws only when the window closes.
/// pm11wi window 4 (flips 403 to 531) ended in `fatal_exit` at flip 529 and left `direct_input=pending_window_close`
/// as its last word. A no-op unless this boot is a native shadow boot, and it never creates the boot request.
/// Bounded by `FLUSH_WAIT`. These are checked reads: nothing here records, completes or presents GPU work.
pub(crate) fn flush_at_process_end() {
    if !flush_owed(BOOT_REQUEST.get()) {
        return;
    }
    if !bounded(report::shadow_flush_open, FLUSH_WAIT) {
        crate::warn!("NPASS SHADOW_FLUSH label=NS window=unknown reason=flush_not_finished scope=handling_only owner=none");
    }
}

pub(super) fn release_measurement() {
    use super::flightrec::{self, MeasurementOwner::NativePass};

    if flightrec::measurement_owned_by(NativePass) {
        flightrec::measurement_enable(NativePass, false);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LevelError {
    Reserved,
    Invalid,
    Unprepared,
    Site(u64),
    CheckUnavailable,
    Shadow,
}

impl fmt::Display for LevelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Reserved => "native_pass level 2 is reserved",
            Self::Invalid => "native_pass accepts 0, 1 or 3",
            Self::Unprepared => "native_pass requires DS_NATIVE_PASS_HOOKS=1, DS_NATIVE_PASS=1 or DS_NATIVE_PASS=3 at startup",
            Self::Site(rva) => return write!(f, "native_pass startup preflight failed at eboot+{rva:#x}"),
            Self::CheckUnavailable => "native_pass is unavailable because the required hooks are not installed",
            Self::Shadow => "native_pass levels are off in a native shadow boot (DS_NATIVE_SHADOW=1)",
        })
    }
}

pub(crate) fn set_level(level: u64) -> Result<(), LevelError> {
    if !valid_level(level) {
        return Err(if level == 2 { LevelError::Reserved } else { LevelError::Invalid });
    }
    // The shadow's admission is its own. A level change would end it or arm the old windows.
    if shadow_requested() {
        return Err(LevelError::Shadow);
    }
    if level != 0 {
        if let Some(&rva) = REJECTED_SITE.get() {
            return Err(LevelError::Site(rva));
        }
        if !INSTALLED.load(Ordering::Acquire) {
            return Err(if requested_at_boot() { LevelError::CheckUnavailable } else { LevelError::Unprepared });
        }
        if level == 3 && !CB_INIT_INSTALLED.load(Ordering::Acquire) {
            return Err(LevelError::Site(CB_INIT_RVA));
        }
        direct::capture::activate();
        if level == 3 {
            report::readers_off(|| {
                price::stop();
                cost::stop_diversions();
                statefn::stop();
                span::fam2::rows::stop();
                report::stop_legacy_timing();
                span::admission(level);
                super::tune::store_native_pass(level);
            });
        } else {
            static DEFAULTS_LOGGED: AtomicBool = AtomicBool::new(false);
            if !DEFAULTS_LOGGED.swap(true, Ordering::Relaxed) {
                let mut defaults = direct::record::DEFAULTS;
                defaults[direct::record::DefaultState::DepthClip as usize].source =
                    direct::record::DefaultSource::Unreadable("depth_clip_card_order_pending");
                for row in defaults {
                    crate::info!("{}", direct::counts::default_line(row));
                }
            }
            span::admission(level);
            super::tune::store_native_pass(level);
        }
    } else {
        report::readers_off(|| {
            if INSTALLED.load(Ordering::Relaxed) {
                span::admission(0);
                price::stop();
                cost::stop_diversions();
                statefn::stop();
                span::fam2::rows::stop();
            }
            super::tune::store_native_pass(0);
        });
    }
    Ok(())
}

#[cfg(test)]
mod flush_tests {
    use super::{BootRequest, bounded, flush_owed};
    use std::time::Duration;

    fn request(shadow: bool) -> BootRequest {
        BootRequest { level: None, prepare: shadow, shadow }
    }

    #[test]
    fn process_end_flush_is_owed_only_to_a_native_shadow_boot() {
        // Positive: a shadow boot armed windows, so its end owes the flush.
        assert!(flush_owed(Some(&request(true))));
        // Negative: a boot without the shadow, and a process whose request was never taken, owe nothing.
        assert!(!flush_owed(Some(&request(false))));
        assert!(!flush_owed(None));
    }

    #[test]
    fn process_end_flush_is_bounded() {
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen = ran.clone();
        // Positive: work that finishes in time is reported finished, and it ran.
        assert!(bounded(move || seen.store(true, std::sync::atomic::Ordering::SeqCst), Duration::from_secs(5)));
        assert!(ran.load(std::sync::atomic::Ordering::SeqCst));
        // Negative: work still blocked at the deadline is not reported finished, and the caller is not held for it.
        let start = std::time::Instant::now();
        assert!(!bounded(|| std::thread::sleep(Duration::from_millis(600)), Duration::from_millis(30)));
        assert!(start.elapsed() < Duration::from_millis(500));
    }
}

#[cfg(test)]
mod tests {
    use super::{LevelError, Shadow, boot_level, level_becomes_nonzero, parse_level, prepares, set_level, shadow_request};
    use crate::gpu::tune;

    #[test]
    fn native_shadow_needs_a_native_frame_boot_and_no_legacy_level() {
        // Positive: a native frame boot with the level unset or 0 takes the shadow, and the shadow alone installs the hooks.
        assert_eq!(shadow_request(Some("1"), true, None), Shadow::On);
        assert_eq!(shadow_request(Some("1"), true, Some(0)), Shadow::On);
        assert!(prepares(None, false, Shadow::On));
        // Negative: no request, the old core's boot, a legacy level and a malformed value each keep it off, by name.
        assert_eq!(shadow_request(None, true, None), Shadow::Off);
        assert_eq!(shadow_request(Some("0"), true, None), Shadow::Off);
        assert_eq!(shadow_request(Some("1"), false, None), Shadow::Refused("native_frame_off"));
        assert_eq!(shadow_request(Some("1"), true, Some(1)), Shadow::Refused("native_pass_level_set"));
        assert_eq!(shadow_request(Some("1"), true, Some(3)), Shadow::Refused("native_pass_level_set"));
        assert_eq!(shadow_request(Some("on"), true, None), Shadow::Refused("invalid_value"));
        assert!(!prepares(None, false, Shadow::Refused("native_frame_off")));
        assert!(!prepares(Some(0), false, Shadow::Off));
        // The existing routes still prepare as before.
        assert!(prepares(Some(1), false, Shadow::Off) && prepares(None, true, Shadow::Off));
    }

    #[test]
    fn the_boot_request_says_when_the_level_will_be_nonzero() {
        let var = |value: &str| Ok(value.to_owned());
        let nonzero = |raw| level_becomes_nonzero(boot_level(raw));
        assert!(!nonzero(Err(std::env::VarError::NotPresent)), "unset");
        assert!(!nonzero(var("0")), "0");
        assert!(nonzero(var("1")), "1");
        assert!(nonzero(var("3")), "3");
        assert!(!nonzero(var("2")) && !nonzero(var("junk")), "invalid starts off");
        // DS_NATIVE_PASS_HOOKS=1 alone leaves DS_NATIVE_PASS unset: hooks, but no level.
        assert_eq!(boot_level(Err(std::env::VarError::NotPresent)), None);
        assert!(!level_becomes_nonzero(None));
    }

    // These assertions fail compilation if the input and receipt become the
    // same type, if an implicit deref route appears, or if predict broadens
    // its required input type.
    const _: () = {
        trait Distinct {}
        impl Distinct for super::game::WalkInputs {}
        impl Distinct for super::witness::SettledWalk {}

        trait AmbiguousIfDeref<A> { fn check() {} }
        impl<T: ?Sized> AmbiguousIfDeref<()> for T {}
        impl<T: ?Sized + std::ops::Deref> AmbiguousIfDeref<u8> for T {}
        let _ = <super::witness::SettledWalk as AmbiguousIfDeref<_>>::check;
        let _: fn(&super::game::WalkInputs, &super::predict::GameMaps) -> super::predict::PredictedWalk =
            super::predict::predict;
    };

    #[test]
    fn startup_parser_accepts_zero_one_and_three() {
        assert_eq!(parse_level("0"), Some(0));
        assert_eq!(parse_level(" 1 "), Some(1));
        assert_eq!(parse_level("3"), Some(3));
        for invalid in ["2", "-1", "on", "", "18446744073709551615"] {
            assert_eq!(parse_level(invalid), None);
        }
    }

    #[test]
    fn all_live_control_paths_reject_reserved_level() {
        assert_eq!(set_level(2), Err(LevelError::Reserved));
        assert!(!tune::set("native_pass", 2));
        assert!(!tune::set_default("native_pass", 2));
        assert_eq!(tune::native_pass(), 0);
    }
}
