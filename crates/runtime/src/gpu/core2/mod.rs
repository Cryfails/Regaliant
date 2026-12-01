//! Core2: the new recording core (design: planner, recorders, committer).
//!
//! Step 1, slice S1: the switch, the start refusals and the shared types.
//! The modules are empty. Nothing here is entered while `tune core2` is 0.

pub mod committer;
pub mod piece;
pub mod planner;
pub mod recorder;
pub mod sets;

use std::sync::atomic::{AtomicU8, Ordering};

/// 0 not decided yet, 1 on, 2 off.
static STATE: AtomicU8 = AtomicU8::new(0);

/// The reason core2 cannot run with the current switches, or None.
/// Diagnostic and test modes, `rec_up` and the older memory modes are refused.
pub fn refusal() -> Option<&'static str> {
    let env = |n: &str| std::env::var(n).ok();
    if super::tune::rec_up() != 0 {
        return Some("rec_up is not 0");
    }
    if super::tune::split_every() != 0 {
        return Some("split_every is not 0");
    }
    if super::tune::xwait_skip() {
        return Some("xwait_skip is on");
    }
    if env("DS_GPU_SYNC").as_deref() == Some("1") {
        return Some("DS_GPU_SYNC is 1");
    }
    if super::resident::wanted() || super::resident::mirror_wanted() {
        return Some("DS_RESIDENT is set (residency or mirror mode)");
    }
    if env("DS_MM_LAZY").as_deref() == Some("1") {
        return Some("DS_MM_LAZY is 1");
    }
    if env("DS_CAPTURE").is_some() || super::capture::capturing() {
        return Some("frame capture is on");
    }
    None
}

/// Decides once at start whether core2 runs, and logs why not when it falls back.
/// With `tune core2` 0 this logs nothing and returns false.
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    if super::tune::core2() == 0 {
        // Not latched: the switch may be set later.
        return false;
    }
    let on = match refusal() {
        Some(why) => {
            crate::info!("core2: falling back to the old core: {why}");
            false
        }
        None => {
            crate::info!(
                "core2: on (piece {} commands, at most {} uncommitted pieces)",
                super::tune::core2_piece(),
                super::tune::core2_cap()
            );
            true
        }
    };
    STATE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
    on
}
