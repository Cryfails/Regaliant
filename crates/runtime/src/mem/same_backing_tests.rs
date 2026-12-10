//! `same_backing` (the clamp a GPU window import takes before it walks the VMAs): the range handed back is the part of [lo, hi) around
//! `a` whose windows are all view windows or all private memory.
//!
//! Rule (Vulkan spec, VK_EXT_external_memory_host, `VkImportMemoryHostPointerInfoEXT`): one import is one allocation over one host
//! pointer range; here the range is of one kind of backing, either view windows of the direct-memory section or private committed
//! memory, because the host addresses of the two are separate mappings that cannot be one range.
//!
//! The clamp reads only the window bits (`MIXED_VIEW`), so an unmapped window reads as "not a view window": the VMA walk the caller does
//! after the clamp (`importrule::run_around`) finds the gap and ends the run there. The test that names a gap pins that split of work.
//! The window bits, `VIEWS_ON` and `MIXED_SHIFT` are process state: every test holds `MEM` for its length and puts all back.

use super::*;
use crate::gpu::native_frame::importrule;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

/// A first window far from the ends of the guest range, aligned for every window size (1 << 21 ..= 1 << 30).
const BASE: u64 = GUEST_BASE + (3 << 34);

/// The process state a test changes, put back on drop (also when an assertion fails).
struct Fixture {
    _lock: parking_lot::MutexGuard<'static, MemState>,
    shift: u32,
    views_on: bool,
    touched: Vec<u64>,
}

impl Fixture {
    fn new(shift: u32) -> Fixture {
        let lock = MEM.lock();
        let f = Fixture { _lock: lock, shift: MIXED_SHIFT.load(Relaxed), views_on: VIEWS_ON.load(Acquire), touched: Vec::new() };
        MIXED_SHIFT.store(shift, Relaxed);
        f
    }
    fn win(&self) -> u64 {
        mixed_window()
    }
    /// Window `i` counted from `BASE`, as a guest address.
    fn at(&self, i: u64) -> u64 {
        BASE + i * self.win()
    }
    /// Exactly the windows `views` (indexes from `BASE`) of the first `count` are view windows; the others are private.
    fn views(&mut self, count: u64, views: &[u64]) {
        for i in 0..count {
            let w = self.at(i);
            self.touched.push(w);
            set_view(w, views.contains(&i));
        }
        VIEWS_ON.store(!views.is_empty(), Release);
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for &w in &self.touched {
            set_view(w, false);
        }
        VIEWS_ON.store(self.views_on, Release);
        MIXED_SHIFT.store(self.shift, Relaxed);
    }
}

/// The smallest, the default and the largest window size the boot accepts (`DS_MIXED_SHIFT`).
const SHIFTS: [u32; 3] = [MIXED_MIN_SHIFT, 26, 30];

/// A range of only private memory comes back whole (must change nothing), with a view window elsewhere in the process.
#[test]
fn private_only_range_comes_back_whole() {
    for shift in SHIFTS {
        let mut f = Fixture::new(shift);
        f.views(6, &[5]);
        let (lo, hi) = (f.at(0) + 0x1000, f.at(4) - 0x1000);
        for a in [lo, f.at(1), f.at(2) + 0x40, hi - 1] {
            assert_eq!(same_backing(a, lo, hi), (lo, hi), "shift {shift} a {a:#x}");
        }
        assert_eq!(same_backing(f.at(2), f.at(0), f.at(4)), (f.at(0), f.at(4)), "whole windows, shift {shift}");
    }
}

/// A range of only one view window comes back whole; so does a range over several view windows next to each other.
#[test]
fn one_view_window_and_a_run_of_view_windows_come_back_whole() {
    for shift in SHIFTS {
        let mut f = Fixture::new(shift);
        f.views(6, &[2, 3, 4]);
        let (lo, hi) = (f.at(2) + 0x1000, f.at(3) - 0x1000);
        for a in [lo, f.at(2) + 0x2000, hi - 1] {
            assert_eq!(same_backing(a, lo, hi), (lo, hi), "one window, shift {shift} a {a:#x}");
        }
        assert_eq!(same_backing(f.at(2), f.at(2), f.at(3)), (f.at(2), f.at(3)), "exact window, shift {shift}");
        let (lo, hi) = (f.at(2), f.at(5));
        for a in [lo, f.at(3), hi - 1] {
            assert_eq!(same_backing(a, lo, hi), (lo, hi), "three windows, shift {shift} a {a:#x}");
        }
    }
}

/// A range that starts in private memory and runs into a view window is cut at the window's start; from the view window's side it is
/// cut the other way round; and the reverse order (view first, private after).
#[test]
fn private_into_view_and_view_into_private_are_cut_at_the_boundary() {
    for shift in SHIFTS {
        let mut f = Fixture::new(shift);
        f.views(4, &[2, 3]);
        let (lo, hi) = (f.at(0) + 0x3000, f.at(4) - 0x3000);
        let cut = f.at(2);
        assert_eq!(same_backing(lo, lo, hi), (lo, cut), "private side, a = lo, shift {shift}");
        assert_eq!(same_backing(cut - 1, lo, hi), (lo, cut), "private side, last byte, shift {shift}");
        assert_eq!(same_backing(f.at(1), lo, hi), (lo, cut), "private side, whole window, shift {shift}");
        assert_eq!(same_backing(cut, lo, hi), (cut, hi), "view side, first byte, shift {shift}");
        assert_eq!(same_backing(hi - 1, lo, hi), (cut, hi), "view side, a = hi - 1, shift {shift}");

        f.views(4, &[0, 1]);
        assert_eq!(same_backing(lo, lo, hi), (lo, cut), "view first, view side, shift {shift}");
        assert_eq!(same_backing(cut - 1, lo, hi), (lo, cut), "view first, last view byte, shift {shift}");
        assert_eq!(same_backing(cut, lo, hi), (cut, hi), "view first, private side, shift {shift}");
        assert_eq!(same_backing(hi - 1, lo, hi), (cut, hi), "view first, a = hi - 1, shift {shift}");
    }
}

/// Two view windows side by side count as one backing: the clamp does not split them (the import's one allocation is over the host
/// range of each, and the VMA walk and the alias slots tell them apart); between private windows the pair is cut on both sides.
#[test]
fn two_view_windows_side_by_side_stay_one_run() {
    for shift in SHIFTS {
        let mut f = Fixture::new(shift);
        f.views(5, &[1, 2]);
        let (lo, hi) = (f.at(1) + 0x10, f.at(3) - 0x10);
        for a in [lo, f.at(2), hi - 1] {
            assert_eq!(same_backing(a, lo, hi), (lo, hi), "shift {shift} a {a:#x}");
        }
        let (lo, hi) = (f.at(0), f.at(4));
        for a in [f.at(1), f.at(2) + 5] {
            assert_eq!(same_backing(a, lo, hi), (f.at(1), f.at(3)), "cut both sides, shift {shift} a {a:#x}");
        }
    }
}

/// Unmapped gaps carry no window bit, so they read as private; the clamp does not stop at them, the VMA walk after it does. A gap
/// between two private VMAs and a private VMA next to a view VMA of the same protection: the run the importer ends with is cut at the
/// gap, and at the backing change only because of the clamp.
#[test]
fn unmapped_gaps_are_the_vma_walks_to_cut_and_the_clamp_cuts_at_backing_changes() {
    use importrule::Class;
    for shift in SHIFTS {
        let mut f = Fixture::new(shift);
        f.views(6, &[4, 5]);
        let w = f.win();
        // Windows 0-1 a private VMA, 2 unmapped, 3 a private VMA, 4-5 a view VMA (a direct mapping).
        let mut st = MemState::for_test();
        let rw = PROT_CPU_READ | PROT_CPU_WRITE;
        for (i, n, kind) in [(0, 2, VmaKind::Flexible), (3, 1, VmaKind::Flexible), (4, 2, VmaKind::Direct)] {
            let v = Vma { start: f.at(i), size: n * w, kind, prot: rw, phys: 0, mtype: 0, name: String::new(), slots: 0, off: 0, born: 0 };
            st.vmas.insert(v.start, v);
        }
        let (lo, hi) = (f.at(0), f.at(6));
        let (l, h) = same_backing(f.at(0), lo, hi);
        assert_eq!((l, h), (f.at(0), f.at(4)), "the clamp reaches over the gap up to the view window, shift {shift}");
        assert_eq!(importrule::run_around(&st.vmas, f.at(0), l, h), Some((f.at(0), f.at(2), Class::Writable)), "shift {shift}");
        assert_eq!(importrule::run_around(&st.vmas, f.at(3), l, h), Some((f.at(3), f.at(4), Class::Writable)), "shift {shift}");
        assert_eq!(importrule::run_around(&st.vmas, f.at(2), l, h), None, "the gap itself, shift {shift}");
        // Without the clamp the walk joins the private VMA and the view VMA; with it the run ends at the change.
        assert_eq!(importrule::run_around(&st.vmas, f.at(3), f.at(3), f.at(6)), Some((f.at(3), f.at(6), Class::Writable)), "unclamped walk joins, shift {shift}");
        let (l, h) = same_backing(f.at(3), f.at(3), f.at(6));
        assert_eq!((l, h), (f.at(3), f.at(4)), "shift {shift}");
        assert_eq!(importrule::run_around(&st.vmas, f.at(3), l, h), Some((f.at(3), f.at(4), Class::Writable)), "clamped walk stops, shift {shift}");
        let (l, h) = same_backing(f.at(4), f.at(3), f.at(6));
        assert_eq!((l, h), (f.at(4), f.at(6)), "view side, shift {shift}");
        assert_eq!(importrule::run_around(&st.vmas, f.at(4), l, h), Some((f.at(4), f.at(6), Class::Writable)), "shift {shift}");
    }
}

/// The edges: a range one byte long on each side of a boundary, a range that ends exactly at a boundary, one that starts exactly at it.
#[test]
fn exact_edges() {
    for shift in SHIFTS {
        let mut f = Fixture::new(shift);
        f.views(3, &[1]);
        let (b0, b1) = (f.at(1), f.at(2)); // the view window is [b0, b1)
        assert_eq!(same_backing(b0 - 1, b0 - 1, b0 + 1), (b0 - 1, b0), "last private byte, shift {shift}");
        assert_eq!(same_backing(b0, b0 - 1, b0 + 1), (b0, b0 + 1), "first view byte, shift {shift}");
        assert_eq!(same_backing(b1 - 1, b1 - 1, b1 + 1), (b1 - 1, b1), "last view byte, shift {shift}");
        assert_eq!(same_backing(b1, b1 - 1, b1 + 1), (b1, b1 + 1), "first byte after, shift {shift}");
        assert_eq!(same_backing(f.at(0), f.at(0), b0), (f.at(0), b0), "ends at the boundary, shift {shift}");
        assert_eq!(same_backing(b1, b1, f.at(3)), (b1, f.at(3)), "starts at the boundary, shift {shift}");
        assert_eq!(same_backing(b0, b0, b0 + 1), (b0, b0 + 1), "one byte, shift {shift}");
        assert_eq!(same_backing(b0 + 5, b0 + 5, b0 + 6), (b0 + 5, b0 + 6), "one byte inside, shift {shift}");
    }
}

/// Without a view window the clamp returns the range as it was, whatever it spans (and whatever a window bit says while the switch is off).
#[test]
fn no_views_changes_nothing() {
    for shift in SHIFTS {
        let mut f = Fixture::new(shift);
        f.views(4, &[]);
        let (lo, hi) = (f.at(0) + 3, f.at(4) - 3);
        assert_eq!(same_backing(f.at(2), lo, hi), (lo, hi), "shift {shift}");
        set_view(f.at(1), true);
        assert_eq!(same_backing(f.at(2), lo, hi), (lo, hi), "switch off, shift {shift}");
        set_view(f.at(1), false);
        // An address below the guest range has no window bit and no window below it to read.
        VIEWS_ON.store(true, Release);
        assert_eq!(same_backing(0x1000, 0x1000, 0x3000), (0x1000, 0x3000), "below the guest range, shift {shift}");
        VIEWS_ON.store(false, Release);
    }
}

/// The ends of the guest range: view windows at its first and last window are not read past, and `hi` past the end changes nothing.
#[test]
fn guest_range_ends() {
    for shift in SHIFTS {
        let mut f = Fixture::new(shift);
        let (first, last) = (GUEST_BASE, GUEST_END - f.win());
        set_view(first, true);
        set_view(last, true);
        f.touched.extend([first, last]);
        VIEWS_ON.store(true, Release);
        let w = f.win();
        assert_eq!(same_backing(first, first, first + 0x2000), (first, first + 0x2000), "first window, shift {shift}");
        assert_eq!(same_backing(first + w, first, first + 2 * w), (first + w, first + 2 * w), "next to the first, shift {shift}");
        assert_eq!(same_backing(last, last, GUEST_END), (last, GUEST_END), "last window, shift {shift}");
        assert_eq!(same_backing(last - 1, last - 1, GUEST_END), (last - 1, last), "before the last, shift {shift}");
        assert_eq!(same_backing(last, last, GUEST_END + 3 * w), (last, GUEST_END), "hi past the end, shift {shift}");
    }
}

/// Every pattern of view and private windows over six windows, every window an import may start in, `lo` and `hi` at window starts and
/// inside windows, against a plain scan: the clamp is the run of the window of `a`, cut by [lo, hi), and always holds `a`.
#[test]
fn every_pattern_against_a_scan() {
    for shift in SHIFTS {
        let mut f = Fixture::new(shift);
        let w = f.win();
        for pattern in 0u32..64 {
            let views: Vec<u64> = (0..6).filter(|i| pattern >> i & 1 != 0).collect();
            f.views(6, &views);
            let is_view = |i: u64| pattern >> i & 1 != 0;
            let starts = |i: u64| [f.at(i), f.at(i) + 0x1000, f.at(i) + w - 1];
            for wa in 0..6u64 {
                let (mut first, mut last) = (wa, wa);
                while first > 0 && is_view(first - 1) == is_view(wa) {
                    first -= 1;
                }
                while last < 5 && is_view(last + 1) == is_view(wa) {
                    last += 1;
                }
                let (run_lo, run_hi) = (f.at(first), f.at(last + 1));
                for lw in 0..=wa {
                    for hw in wa..6 {
                        for lo in starts(lw) {
                            for hi in starts(hw).into_iter().map(|x| x + 1) {
                                for a in [f.at(wa), f.at(wa) + w - 1] {
                                    if !(lo <= a && a < hi) {
                                        continue;
                                    }
                                    let want = (lo.max(run_lo), hi.min(run_hi));
                                    let got = same_backing(a, lo, hi);
                                    assert_eq!(got, want, "shift {shift} pattern {pattern:06b} a {a:#x} lo {lo:#x} hi {hi:#x}");
                                    assert!(got.0 <= a && a < got.1, "the clamp holds `a`");
                                    if lo >= run_lo && hi <= run_hi {
                                        assert_eq!(got, (lo, hi), "a range of one backing comes back whole");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The fixture puts the window bits, the switch and the window size back: a later test sees the state it had.
#[test]
fn fixture_puts_state_back() {
    let before = {
        let _l = MEM.lock();
        (view_window(BASE), VIEWS_ON.load(Acquire), MIXED_SHIFT.load(Relaxed))
    };
    {
        let mut f = Fixture::new(21);
        f.views(2, &[0]);
        assert!(view_window(BASE) && views_on());
    }
    let _l = MEM.lock();
    assert_eq!((view_window(BASE), VIEWS_ON.load(Acquire), MIXED_SHIFT.load(Relaxed)), before);
}
