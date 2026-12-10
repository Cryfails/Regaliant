//! The refusal window on a made-up clock (rows 0100 and 0124): the window is `GATE_MS` = 250 ms from the failure, refuses requests at least
//! as large as the smallest size failed in it, lets a smaller one through, and a failure inside it only lowers the size.

use super::gate::{OnFailure, on_failure, refuses};
use super::GATE_MS;
use std::cell::Cell;

/// The window as `Ctx::note_alloc_fail` and `gate_refuses` keep it, over a clock the test sets.
struct Window {
    at: u64,
    size: u64,
}

impl Window {
    fn new() -> Window {
        Window { at: 0, size: u64::MAX }
    }
    fn fail(&mut self, now: u64, size: u64) {
        match on_failure(self.at, now) {
            OnFailure::Begin => {
                self.size = size;
                self.at = now;
            }
            OnFailure::Shrink => self.size = self.size.min(size),
        }
    }
    fn refuses(&self, now: u64, size: u64) -> bool {
        refuses(self.at, self.size, size, || now)
    }
}

#[test]
fn the_window_is_250_ms() {
    assert_eq!(GATE_MS, 250);
}

#[test]
fn no_failure_refuses_nothing_and_reads_no_clock() {
    let w = Window::new();
    let reads = Cell::new(0);
    assert!(!refuses(w.at, w.size, u64::MAX, || {
        reads.set(reads.get() + 1);
        1000
    }));
    assert_eq!(reads.get(), 0);
    for now in [1, 250, 10_000] {
        assert!(!w.refuses(now, 1 << 40));
    }
}

#[test]
fn a_request_at_least_the_failed_size_is_refused_for_250_ms_then_let_through() {
    let mut w = Window::new();
    w.fail(1000, 64 << 20);
    // Inside the window: equal and larger sizes are refused.
    for now in [1000, 1001, 1100, 1249] {
        assert!(w.refuses(now, 64 << 20), "equal at {now}");
        assert!(w.refuses(now, 65 << 20), "larger at {now}");
        assert!(w.refuses(now, u64::MAX), "largest at {now}");
    }
    // The window ends 250 ms after the failure: the request goes through to the driver again.
    for now in [1250, 1251, 5000] {
        assert!(!w.refuses(now, 64 << 20), "equal at {now}");
        assert!(!w.refuses(now, 1 << 40), "larger at {now}");
    }
}

#[test]
fn a_request_below_the_failed_size_is_not_refused() {
    let mut w = Window::new();
    w.fail(1000, 64 << 20);
    for size in [0, 1, 4096, (64 << 20) - 1] {
        for now in [1000, 1100, 1249, 1250, 2000] {
            assert!(!w.refuses(now, size), "size {size} at {now}");
        }
    }
}

#[test]
fn the_clock_is_read_only_for_a_request_the_window_may_refuse() {
    let mut w = Window::new();
    w.fail(1000, 1 << 20);
    let reads = Cell::new(0);
    let probe = |size: u64| {
        refuses(w.at, w.size, size, || {
            reads.set(reads.get() + 1);
            1100
        })
    };
    assert!(!probe(1 << 10));
    assert_eq!(reads.get(), 0);
    assert!(probe(1 << 20));
    assert_eq!(reads.get(), 1);
}

#[test]
fn a_failure_inside_the_window_takes_the_smaller_size_and_does_not_restart_it() {
    let mut w = Window::new();
    w.fail(1000, 64 << 20);
    // A smaller failure inside the window: the size drops, the window still ends at 1250.
    w.fail(1200, 16 << 20);
    assert_eq!((w.at, w.size), (1000, 16 << 20));
    assert!(w.refuses(1249, 16 << 20));
    assert!(!w.refuses(1250, 16 << 20));
    // A larger failure inside the window changes nothing.
    let mut w = Window::new();
    w.fail(1000, 16 << 20);
    w.fail(1100, 64 << 20);
    assert_eq!((w.at, w.size), (1000, 16 << 20));
    assert!(!w.refuses(1100, (16 << 20) - 1));
}

#[test]
fn a_failure_after_the_window_begins_a_new_one_with_its_own_size() {
    let mut w = Window::new();
    w.fail(1000, 16 << 20);
    // At 1250 the old window is over: this failure begins a new one, and the old, smaller size does not carry over.
    w.fail(1250, 64 << 20);
    assert_eq!((w.at, w.size), (1250, 64 << 20));
    assert!(!w.refuses(1300, 16 << 20));
    assert!(w.refuses(1300, 64 << 20));
    assert!(!w.refuses(1500, 64 << 20));
    assert_eq!(on_failure(0, 1), OnFailure::Begin);
    assert_eq!(on_failure(1000, 1249), OnFailure::Shrink);
    assert_eq!(on_failure(1000, 1250), OnFailure::Begin);
}
