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
use super::super::issue::allwhy::ReplayDiagnostics;
use super::super::reader::Reader;
use rdna::seal::{Evaluation, EvaluationPolicy, RowKey};

const fn range_row(owner: &'static str, check: &'static str, prerequisite: &'static str) -> RowKey<'static> {
    RowKey { family: "wifcomp", owner, check, part: "0", prerequisite }
}

pub(in crate::gpu::native_frame) const INSERT: RowKey<'static> =
    range_row("dma_ranges.rs::DmaRanges::insert", "cp.dma.range.insert", "booked DMA_DATA or COPY_DATA range");
const OVERFLOW: RowKey<'static> =
    range_row("dma_ranges.rs::DmaRanges::covers", "cp.dma.range.overflow", "timeout range query");
const END: RowKey<'static> =
    range_row("dma_ranges.rs::DmaRanges::covers", "cp.dma.range.end", "timeout with a decoded address and fixed access width");
const NONEMPTY: RowKey<'static> =
    range_row("dma_ranges.rs::DmaRanges::covers", "cp.dma.range.nonempty", "timeout with known access width");
const COVERS: RowKey<'static> =
    range_row("dma_ranges.rs::DmaRanges::covers", "cp.dma.range.covers", "timeout range query");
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
    #[inline(always)]
    pub fn insert(&mut self, at: u64, len: u64) -> Insert {
        self.insert_with(at, len, &mut Evaluation::off())
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame) fn insert_with<P: EvaluationPolicy>(
        &mut self, at: u64, len: u64, evaluation: &mut Evaluation<'_, P>,
    ) -> Insert {
        let booking = self.decide_insert(at, len, evaluation);
        rdna::consume_decision!(P, evaluation, "wifcomp.dma.range.insert.use", booking)
    }

    #[inline(always)]
    fn decide_insert<P: EvaluationPolicy>(&mut self, at: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> Insert {
        let Some(end) = at.checked_add(len) else {
            self.overflowed = true; // A range that wraps cannot be held as an interval: answer as before.
            return rdna::decide!(P, evaluation, "wifcomp.dma.range.insert.wrapped", Insert::Wrapped);
        };
        if len == 0 {
            return rdna::decide!(P, evaluation, "wifcomp.dma.range.insert.empty", Insert::Empty);
        }
        if self.overflowed {
            return rdna::decide!(P, evaluation, "wifcomp.dma.range.insert.alreadyoverflowed", Insert::AlreadyOverflowed);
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
            rdna::decide!(P, evaluation, "wifcomp.dma.range.insert.merged", Insert::Merged)
        } else if self.ranges.len() >= MAX_RANGES {
            self.overflowed = true;
            rdna::decide!(P, evaluation, "wifcomp.dma.range.insert.capacityoverflow", Insert::CapacityOverflow)
        } else {
            self.ranges.insert(lo, (at, end));
            rdna::decide!(P, evaluation, "wifcomp.dma.range.insert.disjoint", Insert::Disjoint)
        }
    }

    /// Whether a copy may have written a byte of `[at, at + len)`.
    pub fn covers(&self, at: u64, len: u64) -> bool {
        self.coverage(at, len).may_cover()
    }

    pub(super) fn coverage(&self, at: u64, len: u64) -> Coverage {
        if !self.usable_with(&mut Evaluation::off()) {
            return Coverage::Overflowed;
        }
        self.coverage_for(at, endpoint_with(at, len, &mut Evaluation::off()),
            nonempty_with(len, &mut Evaluation::off()))
    }

    #[inline]
    fn coverage_for(&self, at: u64, end: Option<u64>, nonempty: bool) -> Coverage {
        let Some(end) = end else { return Coverage::Wrapped };
        if !nonempty {
            return Coverage::Empty;
        }
        self.overlap_with(at, end, &mut Evaluation::off())
    }

    #[inline(always)]
    fn usable_with<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>) -> bool {
        let usable = self.decide_usable(evaluation);
        rdna::consume_decision!(P, evaluation, "wifcomp.dma.range.overflow.use", usable)
    }

    #[inline(always)]
    fn decide_usable<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>) -> bool {
        if self.overflowed {
            return rdna::decide!(P, evaluation, "wifcomp.dma.range.overflow.lost", false);
        }
        rdna::decide!(P, evaluation, "wifcomp.dma.range.overflow.usable", true)
    }

    #[inline(always)]
    fn overlap_with<P: EvaluationPolicy>(&self, at: u64, end: u64, evaluation: &mut Evaluation<'_, P>) -> Coverage {
        let result = self.decide_overlap(at, end, evaluation);
        rdna::consume_decision!(P, evaluation, "wifcomp.dma.range.covers.use", result)
    }

    #[inline(always)]
    fn decide_overlap<P: EvaluationPolicy>(&self, at: u64, end: u64, evaluation: &mut Evaluation<'_, P>) -> Coverage {
        if self.intersects(at, end) {
            return rdna::decide!(P, evaluation, "wifcomp.dma.range.covers.overlap", Coverage::Overlap);
        }
        rdna::decide!(P, evaluation, "wifcomp.dma.range.covers.disjoint", Coverage::Disjoint)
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

    /// Follow the actual ledger lookup. The old timeout fields remain
    /// shadow facts when the lost ledger prevents the lookup.
    pub(in crate::gpu::native_frame) fn timeout_replay<D: ReplayDiagnostics>(
        &self, reader: &mut Reader<D>, at: u64, len: u64,
    ) -> TimeoutChecks {
        let usable = match reader.cp_evaluation(OVERFLOW, "DMA range ledger") {
            Some(mut evaluation) => self.usable_with(&mut evaluation),
            None => self.usable_with(&mut Evaluation::off()),
        };
        if !usable {
            return TimeoutChecks { coverage: Coverage::Overflowed, end: at.checked_add(len).is_some(), nonempty: len != 0 };
        }
        let end = match reader.cp_evaluation(END, "DMA range endpoint") {
            Some(mut evaluation) => endpoint_with(at, len, &mut evaluation),
            None => endpoint_with(at, len, &mut Evaluation::off()),
        };
        let nonempty = match reader.cp_evaluation(NONEMPTY, "DMA range access width") {
            Some(mut evaluation) => nonempty_with(len, &mut evaluation),
            None => nonempty_with(len, &mut Evaluation::off()),
        };
        let coverage = match (end, nonempty) {
            (None, _) => Coverage::Wrapped,
            (_, false) => Coverage::Empty,
            (Some(end), true) => match reader.cp_evaluation(COVERS, "DMA range overlap") {
                Some(mut evaluation) => self.overlap_with(at, end, &mut evaluation),
                None => self.overlap_with(at, end, &mut Evaluation::off()),
            },
        };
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

#[inline(always)]
fn endpoint_with<P: EvaluationPolicy>(at: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    let end = decide_endpoint(at, len, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.dma.range.end.use", end)
}

#[inline(always)]
fn decide_endpoint<P: EvaluationPolicy>(at: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> Option<u64> {
    if let Some(end) = at.checked_add(len) {
        return rdna::decide!(P, evaluation, "wifcomp.dma.range.end.fits", Some(end));
    }
    None
}

#[inline(always)]
fn nonempty_with<P: EvaluationPolicy>(len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let nonempty = decide_nonempty(len, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.dma.range.nonempty.use", nonempty)
}

#[inline(always)]
fn decide_nonempty<P: EvaluationPolicy>(len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if len != 0 {
        return rdna::decide!(P, evaluation, "wifcomp.dma.range.nonempty.positive", true);
    }
    false
}

#[cfg(test)]
#[path = "fixcompa_dma_ranges_witnesses.rs"]
pub(crate) mod fixcompa_dma_ranges_witnesses;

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
