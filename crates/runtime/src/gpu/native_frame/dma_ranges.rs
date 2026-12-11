//! The guest ranges a DMA_DATA or COPY_DATA wrote: a bounded, sorted set of disjoint half-open intervals, merged on insert.
//!
//! The label book (`LabelBook::written`) names the words a WRITE_DATA or RELEASE_MEM label wrote; the copies and fills of DMA_DATA and
//! COPY_DATA are not entered there. A wait that times out on a word the book does not name is told apart by this set: the word is in a
//! range a copy wrote (`dma_label_book_not_reached`: the copy may have written it) or it is not (`wait_word_no_writer`: nothing in the
//! reader wrote it). Cost: one binary search and a short merge per write, one binary search per timed-out wait.
//!
//! The set lives as long as the label history beside it (`LabelBook::written`), which has no pruning point of its own, so there is none
//! here either. It holds at most `MAX_RANGES` intervals; one more disjoint write sets `overflowed`, after which every word answers as
//! written by a copy (the name the reader gave before this set existed): a fact the set cannot hold is never dropped into the weaker name.

use super::super::compute::At;
use super::super::issue::allwhy::what_if::{Outcome, Scope, wifcomp::{Check, Trace}};

/// The most disjoint intervals kept.
pub const MAX_RANGES: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Insert {
    Empty,
    Wrapped,
    AlreadyOverflowed,
    CapacityOverflow,
    Merged,
    Disjoint,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Coverage {
    Overflowed,
    Wrapped,
    Empty,
    Disjoint,
    Overlap,
}

impl Coverage {
    pub(super) fn may_cover(self) -> bool {
        matches!(self, Self::Overflowed | Self::Wrapped | Self::Overlap)
    }
}

/// The length predicates come from the same checked interval as coverage.
#[derive(Clone, Copy)]
pub struct TimeoutChecks {
    coverage: Coverage,
    end: bool,
    nonempty: bool,
}

impl TimeoutChecks {
    pub(in crate::gpu::native_frame) fn may_cover(self) -> bool {
        self.coverage.may_cover()
    }

    pub(in crate::gpu::native_frame) fn visits(self, at: u64, len: u64, mut check: impl FnMut(Check, Outcome, u64)) {
        check(Check::DmaRangeOverflow, Outcome::Exact(self.coverage != Coverage::Overflowed), at);
        check(Check::DmaRangeEnd, Outcome::Exact(self.end), len);
        check(Check::DmaRangeNonempty, Outcome::Exact(self.nonempty), len);
        let outcome = match self.coverage {
            Coverage::Overflowed => Outcome::Unresolved("dma_history_overflowed"),
            Coverage::Wrapped => Outcome::Unresolved("dma_range_wraps"),
            _ => Outcome::Exact(self.coverage.may_cover()),
        };
        check(Check::DmaRangeCovers, outcome, at);
    }

    pub(in crate::gpu::native_frame) fn record(self, scope: &mut Scope, at: At, base: u64, len: u64) {
        let mut trace = Trace::<true>::new(Some(scope), at);
        self.visits(base, len, |check, outcome, value| {
            trace.copy_predicate(check, value, 0, outcome, None);
        });
    }
}

impl Insert {
    /// Report whether the booking retained the write as an interval. A loss of
    /// precision keeps the native conservative timeout route.
    pub(in crate::gpu::native_frame) fn record(self, scope: &mut Scope, at: At, base: u64, len: u64) {
        let (outcome, reason) = match self {
            Self::Empty => (Outcome::NotApplicable("empty_dma_range"), None),
            Self::Wrapped => (Outcome::Exact(false), Some("wrapping_dma_range_ledger_overflow")),
            Self::AlreadyOverflowed | Self::CapacityOverflow => (Outcome::Exact(false), Some("dma_range_ledger_overflow")),
            Self::Merged | Self::Disjoint => (Outcome::Exact(true), None),
        };
        let mut trace = Trace::<true>::new(Some(scope), at);
        trace.copy_predicate(Check::DmaRangeInsert, base, 0, outcome, reason);
        trace.copy_predicate(Check::DmaRangeInsert, len, 1, outcome, reason);
    }
}

#[derive(Default)]
pub struct DmaRanges {
    /// Sorted by start; disjoint and not touching (touching and overlapping intervals are merged on insert).
    ranges: Vec<(u64, u64)>,
    overflowed: bool,
}

impl DmaRanges {
    /// A copy or fill wrote `[at, at + len)`. A zero length or a range past the address space writes nothing to record.
    pub fn insert(&mut self, at: u64, len: u64) -> Insert {
        let Some(end) = at.checked_add(len) else {
            self.overflowed = true; // A range that wraps cannot be held as an interval: answer as before.
            return Insert::Wrapped;
        };
        if len == 0 {
            return Insert::Empty;
        }
        if self.overflowed {
            return Insert::AlreadyOverflowed;
        }
        // The first interval that ends at or after `at` (it touches or overlaps, or lies wholly after).
        let lo = self.ranges.partition_point(|r| r.1 < at);
        // One past the last interval that starts at or before `end` (it touches or overlaps).
        let hi = self.ranges.partition_point(|r| r.0 <= end);
        if lo < hi {
            let start = at.min(self.ranges[lo].0);
            let stop = end.max(self.ranges[hi - 1].1);
            self.ranges[lo] = (start, stop);
            self.ranges.drain(lo + 1..hi);
            Insert::Merged
        } else if self.ranges.len() >= MAX_RANGES {
            self.overflowed = true;
            Insert::CapacityOverflow
        } else {
            self.ranges.insert(lo, (at, end));
            Insert::Disjoint
        }
    }

    /// Whether a copy may have written a byte of `[at, at + len)`.
    pub fn covers(&self, at: u64, len: u64) -> bool {
        self.coverage(at, len).may_cover()
    }

    pub(super) fn coverage(&self, at: u64, len: u64) -> Coverage {
        if self.overflowed {
            return Coverage::Overflowed;
        }
        self.coverage_for(at, at.checked_add(len), len != 0)
    }

    #[inline]
    fn coverage_for(&self, at: u64, end: Option<u64>, nonempty: bool) -> Coverage {
        let Some(end) = end else { return Coverage::Wrapped };
        if !nonempty {
            return Coverage::Empty;
        }
        if self.intersects(at, end) { Coverage::Overlap } else { Coverage::Disjoint }
    }

    fn intersects(&self, at: u64, end: u64) -> bool {
        let i = self.ranges.partition_point(|r| r.1 <= at);
        self.ranges.get(i).is_some_and(|r| r.0 < end)
    }

    /// Endpoint and emptiness do not read the range history. A lost history
    /// only blocks the overlap check, even when the native fallback says yes.
    pub(in crate::gpu::native_frame) fn timeout_checks(&self, at: u64, len: u64) -> TimeoutChecks {
        let end = at.checked_add(len);
        let nonempty = len != 0;
        let coverage = if self.overflowed { Coverage::Overflowed } else { self.coverage_for(at, end, nonempty) };
        TimeoutChecks { coverage, end: end.is_some(), nonempty }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty() && !self.overflowed
    }

    #[cfg(test)]
    pub fn overflowed(&self) -> bool {
        self.overflowed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_witness_matches_the_range_state() {
        let mut set = DmaRanges::default();
        assert_eq!(set.insert(4, 0), Insert::Empty);
        assert!(!set.covers(4, 1));
        assert_eq!(set.insert(4, 4), Insert::Disjoint);
        assert_eq!(set.insert(8, 4), Insert::Merged);
        assert!(set.covers(8, 1));
        assert!(!set.covers(12, 1));
        assert_eq!(set.insert(u64::MAX, 1), Insert::Wrapped);
        assert_eq!(set.insert(32, 4), Insert::AlreadyOverflowed);
        assert!(set.covers(12, 1));
    }

    #[test]
    fn inserts_merge_overlapping_and_touching_ranges() {
        let mut r = DmaRanges::default();
        r.insert(0x100, 0x10);
        r.insert(0x200, 0x10);
        assert_eq!(r.len(), 2);
        r.insert(0x110, 0x10); // touches the first
        assert_eq!(r.ranges, vec![(0x100, 0x120), (0x200, 0x210)]);
        r.insert(0x118, 0xF0); // bridges both
        assert_eq!(r.ranges, vec![(0x100, 0x210)]);
        r.insert(0x120, 0x10); // inside
        r.insert(0x50, 0x10); // before, apart
        assert_eq!(r.ranges, vec![(0x50, 0x60), (0x100, 0x210)]);
    }

    #[test]
    fn covers_is_exact_at_the_edges() {
        let mut r = DmaRanges::default();
        assert!(r.is_empty() && !r.covers(0x100, 4));
        r.insert(0x100, 0x10);
        assert!(!r.covers(0xFC, 4) && r.covers(0xFD, 4) && r.covers(0x10C, 4) && !r.covers(0x110, 4));
        assert!(!r.covers(0x100, 0));
    }

    #[test]
    fn a_zero_length_write_records_nothing() {
        let mut r = DmaRanges::default();
        r.insert(0x100, 0);
        assert!(r.is_empty() && r.len() == 0);
    }

    #[test]
    fn the_set_is_bounded_and_answers_as_before_when_full() {
        let mut r = DmaRanges::default();
        for i in 0..MAX_RANGES as u64 {
            r.insert(i * 0x100, 0x10);
        }
        assert_eq!((r.len(), r.overflowed()), (MAX_RANGES, false));
        // A write that merges into an existing range does not overflow.
        r.insert(0x8, 0x10);
        assert!(!r.overflowed());
        assert!(!r.covers(0x50, 4));
        r.insert(MAX_RANGES as u64 * 0x100, 0x10);
        assert!(r.overflowed() && r.len() == MAX_RANGES);
        assert!(r.covers(0x50, 4) && r.covers(u64::MAX - 1, 8));
    }

    #[test]
    fn coverage_routes_keep_empty_wrap_and_overflow_separate() {
        let mut ranges = DmaRanges::default();
        ranges.insert(100, 4);
        for (base, len, expected) in [
            (99, 2, Coverage::Overlap),
            (104, 1, Coverage::Disjoint),
            (100, 0, Coverage::Empty),
            (u64::MAX, 1, Coverage::Wrapped),
        ] {
            assert_eq!(ranges.coverage(base, len), expected);
            assert_eq!(ranges.covers(base, len), matches!(expected, Coverage::Overlap | Coverage::Wrapped));
        }
        ranges.insert(u64::MAX, 1);
        assert_eq!(ranges.coverage(100, 0), Coverage::Overflowed);
        assert!(ranges.covers(100, 0));
    }

    #[test]
    fn a_wrapping_range_overflows() {
        let mut r = DmaRanges::default();
        r.insert(u64::MAX - 4, 16);
        assert!(r.overflowed());
    }
}
