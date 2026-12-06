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
        let prepare = level_becomes_nonzero(level) || std::env::var("DS_NATIVE_PASS_HOOKS").as_deref() == Ok("1");
        crate::hle::libs::fiber::set_boot_diagnostics(prepare);
        BootRequest { level, prepare }
    })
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
    if boot_request().level == Some(1) {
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
}

impl fmt::Display for LevelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Reserved => "native_pass level 2 is reserved",
            Self::Invalid => "native_pass accepts 0, 1 or 3",
            Self::Unprepared => "native_pass requires DS_NATIVE_PASS_HOOKS=1, DS_NATIVE_PASS=1 or DS_NATIVE_PASS=3 at startup",
            Self::Site(rva) => return write!(f, "native_pass startup preflight failed at eboot+{rva:#x}"),
            Self::CheckUnavailable => "native_pass is unavailable because the required hooks are not installed",
        })
    }
}

pub(crate) fn set_level(level: u64) -> Result<(), LevelError> {
    if !valid_level(level) {
        return Err(if level == 2 { LevelError::Reserved } else { LevelError::Invalid });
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
mod tests {
    use super::{LevelError, boot_level, level_becomes_nonzero, parse_level, set_level};
    use crate::gpu::tune;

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
