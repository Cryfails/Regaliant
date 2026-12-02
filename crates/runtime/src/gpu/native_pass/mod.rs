//! Control for the strict, diagnostic-only native pass.

use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::desc;
mod compare;
pub(crate) mod cost;
mod game;
mod members;
pub(super) mod witness;
mod predict;
pub(crate) mod readers;
mod tables;
pub(super) mod price;
pub(super) mod rank;
mod runs;
pub(super) mod span;
pub(crate) mod statefn;

pub(crate) use span::{
    ACTIVE_WALKS, ADMISSION, GATE, WITNESSES, indexed_issue, SubmitEntry, WriterKind, cancel_fiber, exposed, exposed_payload_address, exposed_payload_range, gate_address, reserve_sh_values,
    instance_bind_hook, instance_gate_address, lifetimes_active, mapping_changed, new_fiber_lifetime, sealing_active, witnesses_active,
    walk_entry_hook, walk_exit_hook,
};
pub(crate) use span::fam2::{
    SITES as FAM2_SITES, admit as fam2_admit, entry_gate_address as fam2_entry_gate, entry_hook as fam2_entry_hook,
    exit_gate_address as fam2_exit_gate, exit_hook as fam2_exit_hook, patch_refused as fam2_patch_refused,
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

pub(super) const fn valid_level(level: u64) -> bool {
    level <= 1
}

fn parse_level(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok().filter(|&level| valid_level(level))
}

fn boot_request() -> &'static BootRequest {
    BOOT_REQUEST.get_or_init(|| {
        let level = match std::env::var("DS_NATIVE_PASS") {
            Err(std::env::VarError::NotPresent) => None,
            raw => Some(raw.ok().and_then(|raw| parse_level(&raw)).unwrap_or_else(|| {
                crate::warn!("native_pass: invalid DS_NATIVE_PASS (expected 0 or 1). Starting off.");
                0
            })),
        };
        let prepare = level == Some(1) || std::env::var("DS_NATIVE_PASS_HOOKS").as_deref() == Ok("1");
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
            Self::Invalid => "native_pass accepts 0 or 1",
            Self::Unprepared => "native_pass requires DS_NATIVE_PASS_HOOKS=1 or DS_NATIVE_PASS=1 at startup",
            Self::Site(rva) => return write!(f, "native_pass startup preflight failed at eboot+{rva:#x}"),
            Self::CheckUnavailable => "native_pass check is unavailable because the required hooks are not installed",
        })
    }
}

pub(crate) fn set_level(level: u64) -> Result<(), LevelError> {
    if !valid_level(level) {
        return Err(if level == 2 { LevelError::Reserved } else { LevelError::Invalid });
    }
    if level == 1 {
        if let Some(&rva) = REJECTED_SITE.get() {
            return Err(LevelError::Site(rva));
        }
        if !INSTALLED.load(Ordering::Acquire) {
            return Err(if requested_at_boot() { LevelError::CheckUnavailable } else { LevelError::Unprepared });
        }
        super::tune::store_native_pass(1);
        span::admission(true);
    } else {
        report::readers_off(|| {
            if INSTALLED.load(Ordering::Relaxed) {
                span::admission(false);
                price::stop();
                cost::stop_diversions();
                statefn::stop();
            }
            super::tune::store_native_pass(0);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{LevelError, parse_level, set_level};
    use crate::gpu::tune;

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
    fn startup_parser_accepts_only_zero_and_one() {
        assert_eq!(parse_level("0"), Some(0));
        assert_eq!(parse_level(" 1 "), Some(1));
        for invalid in ["2", "3", "-1", "on", "", "18446744073709551615"] {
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
