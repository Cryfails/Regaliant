//! The video-memory refusal window as pure functions of the window state and a clock reading (`gate_refuses` and
//! `Ctx::note_alloc_fail` in `mod.rs` keep the state in atomics and read the clock; the tests here pass a made-up clock).
//!
//! After a failed video-memory allocation, requests no smaller than the smallest size that failed in the last `GATE_MS` (250 ms) are
//! refused with no driver call; a smaller request goes through. A failure inside the window takes the smaller size and does not
//! restart the window; a failure outside it (or the first) begins a new window. Cost per frame: none added (the same two atomic loads
//! and, only with a window open, one clock read, per allocation).

use super::GATE_MS;

/// Whether a request of `size` bytes is refused: a window was begun at `at` (a clock reading plus 1, as `gate_clock_ms` gives it; 0:
/// never), the smallest failed size is `gate_size`, and `now()` is still inside the window. `now` is read only when a window is open
/// and the request is no smaller than the failed size.
pub(super) fn refuses(at: u64, gate_size: u64, size: u64, now: impl FnOnce() -> u64) -> bool {
    at != 0 && size >= gate_size && now() < at.saturating_add(GATE_MS)
}

/// What a failed allocation does to the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OnFailure {
    /// Begin a window at `now` with the failed size.
    Begin,
    /// Keep the window; the smallest failed size becomes the smaller of the two.
    Shrink,
}

/// A failure at `now` with the window begun at `at` (0: none).
pub(super) fn on_failure(at: u64, now: u64) -> OnFailure {
    if at == 0 || now >= at.saturating_add(GATE_MS) { OnFailure::Begin } else { OnFailure::Shrink }
}
