//! Native recorder shared by the observation lanes.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static BOOT_LEVEL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn initialize(boot_level: u64) {
    BOOT_LEVEL.store(boot_level, Relaxed);
}

pub(crate) fn boot_level() -> u64 {
    BOOT_LEVEL.load(Relaxed)
}

#[inline(always)]
pub(crate) fn level() -> u64 {
    // The loader initializes this word before starting the title.
    unsafe { (*super::tune::native_observe_word()).load(Relaxed) }
}

pub(super) fn set_level(value: u64) -> bool {
    if value > 2 {
        return false;
    }
    unsafe { (*super::tune::native_observe_word()).store(value, Relaxed) };
    true
}
