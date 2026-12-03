//! Test-only broken-shadow control (`npass fault_shadow <0|1>`).
//!
//! While the switch is 1 and a scored window is open, the old core skips each
//! draw the native pass places inside a first-family span (the static shadow
//! walk at +0xad8bc0: single mask, draw kind 0). No other family is touched.
//! The picture check of level 2 must fail in that stretch. With the switch at
//! 0 the only cost is one relaxed load per decoded draw.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static FAULT_SHADOW: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn armed() -> bool {
    FAULT_SHADOW.load(Relaxed) != 0
}

pub(crate) fn set(value: &str) -> Result<(), &'static str> {
    match value {
        "0" => FAULT_SHADOW.store(0, Relaxed),
        "1" => FAULT_SHADOW.store(1, Relaxed),
        _ => return Err("usage: npass fault_shadow <0|1>"),
    }
    Ok(())
}

/// A new window starts a new count.
pub(super) fn reset() {
    SKIPPED.store(0, Relaxed);
}

pub(super) fn note_skipped() {
    SKIPPED.fetch_add(1, Relaxed);
}

pub(super) fn skipped() -> u64 {
    SKIPPED.load(Relaxed)
}

/// Printed outside the measured flips, only when the switch is on or a draw
/// was skipped.
pub(super) fn render(out: &mut String, label: &str, flips: u64) {
    let skipped = skipped();
    if !armed() && skipped == 0 {
        return;
    }
    let per_flip = if flips == 0 { "unavailable".to_owned() } else { format!("{:.3}", skipped as f64 / flips as f64) };
    let _ = writeln!(out, "NPASS FAULT label={label} skipped={skipped} per_flip={per_flip} other_draws_touched=0");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_takes_only_zero_or_one_and_line_is_silent_when_off() {
        assert!(set("2").is_err());
        assert!(set("1").is_ok());
        assert!(armed());
        assert!(set("0").is_ok());
        assert!(!armed());
        reset();
        let mut out = String::new();
        render(&mut out, "A", 8);
        assert!(out.is_empty());
        note_skipped();
        note_skipped();
        render(&mut out, "A", 8);
        assert_eq!(out, "NPASS FAULT label=A skipped=2 per_flip=0.250 other_draws_touched=0\n");
        reset();
    }
}
