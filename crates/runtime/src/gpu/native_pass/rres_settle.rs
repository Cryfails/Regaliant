//! transitional: old-core source, removed with the old core

use super::direct::bindings::ReadLog;
use super::direct::store_client::{SettleEpoch, SettleSource, Settled, SpanKind};
use crate::gpu::exec::settled::{self, GuestRange, MAX_RANGES, Reads, Span};

#[allow(dead_code)]
pub(in crate::gpu::native_pass) const RRES_SETTLE_SOURCE: &str = "rres_transitional";

/// Epoch stamps, unique across adapters (0 is never handed out).
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[allow(dead_code)]
pub(in crate::gpu::native_pass) struct RresSettle<'a, S: settled::SettleSource> {
    src: S,
    span: Span<'a>,
    held: Option<(SettleEpoch, S::Epoch)>,
}

impl<'a, S: settled::SettleSource> RresSettle<'a, S> {
    #[allow(dead_code)]
    pub(in crate::gpu::native_pass) fn new(src: S) -> Self {
        Self::with_span(src, Span::Unread)
    }

    pub(in crate::gpu::native_pass) fn with_span(src: S, span: Span<'a>) -> Self {
        Self { src, span, held: None }
    }
}

impl<S: settled::SettleSource> SettleSource for RresSettle<'_, S> {
    fn settle_epoch(&mut self) -> SettleEpoch {
        // Unique across adapters: one adapter never accepts another's epoch.
        let stamp = SettleEpoch::new(SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed).max(1));
        self.held = Some((stamp, settled::settle_epoch(&self.src)));
        stamp
    }

    fn settled(&mut self, log: &ReadLog, span: SpanKind, epoch: &SettleEpoch) -> Settled {
        let Some((stamp, source_epoch)) = self.held.take() else {
            return Settled::Unknown("epoch_stale");
        };
        if stamp != *epoch {
            return Settled::Unknown("epoch_stale");
        }
        let span = match (span, self.span) {
            (SpanKind::Point, _) => Span::Point,
            (SpanKind::Packets, span @ Span::Packets { .. }) => span,
            (SpanKind::Packets, _) => return Settled::Unknown("span_unlisted"),
        };
        let len = log.len();
        if len > MAX_RANGES {
            return Settled::Unknown("too_many_ranges");
        }

        let mut ranges = [(0, 0); MAX_RANGES];
        for (slot, (address, bytes)) in ranges.iter_mut().zip(log.ranges()) {
            *slot = (address, bytes.len() as u64);
        }
        // Treat every logged range as a guest read without forwarding credit.
        let full = &ranges[..len];
        let reads = Reads { full, uncovered: full };
        match settled::settled(&self.src, reads, span, &source_epoch) {
            settled::Settled::Proven(_) => Settled::Proven,
            settled::Settled::Unknown(why) => Settled::Unknown(why.name()),
        }
    }
}

/// The old image cache is the image source of the copied-range check. A compatibility query, removed with the old
/// core: the pass row prints `image_source=compat_image_cache`.
#[allow(dead_code)]
pub(in crate::gpu::native_pass) const RRES_IMAGE_SOURCE: &str = "compat_image_cache";

/// The refusal name of a settle cause: `rres_settle_<cause>`. Every `Unknown::name` and every adapter cause is listed.
macro_rules! refusal_names {
    ($($cause:literal),* $(,)?) => {
        fn refusal(cause: &str) -> &'static str {
            match cause {
                $($cause => concat!("rres_settle_", $cause),)*
                _ => "rres_settle_unknown",
            }
        }
    };
}

refusal_names!(
    "range", "epoch_foreign", "recorder2", "exec_state",
    "config_skip_read_waits", "config_rc3_rdexact", "config_foreign_gpu_wait", "config_gpu_stage_words", "config_other",
    "map_moved", "span_unread", "in_span_writer", "held_page", "home_stale",
    "busy_write_log", "busy_cp_log", "busy_homes", "busy_homes_snap", "busy_other",
    "open_batch", "closed_batch", "parked_batch", "cpw_open", "own_inflight", "queue_inflight", "cp_deferred",
    "run_writes", "earlier_part", "native_writer",
    "after_epoch_own_batch", "after_epoch_completed", "after_epoch_cp_log", "after_epoch_home_write_back",
    "after_epoch_held_release", "after_epoch_run_writes", "after_epoch_other",
    "epoch_stale", "span_unlisted", "too_many_ranges",
);

/// The exact guest ranges of `reads`: sorted by base, empty ranges dropped, ranges that overlap or touch merged.
/// Never merges across a gap. `base + len` past 2^64 refuses `rres_settle_range`; more than `MAX_RANGES` exact ranges
/// refuses `rres_settle_ranges_over_cap`.
#[allow(dead_code)]
pub(in crate::gpu::native_pass) fn coalesce(reads: &[GuestRange]) -> Result<Vec<GuestRange>, &'static str> {
    let mut sorted: Vec<GuestRange> = Vec::with_capacity(reads.len());
    for &(base, len) in reads {
        if base.checked_add(len).is_none() {
            return Err("rres_settle_range");
        }
        if len != 0 {
            sorted.push((base, len));
        }
    }
    sorted.sort_unstable();
    let mut merged: Vec<GuestRange> = Vec::with_capacity(sorted.len());
    for (base, len) in sorted {
        let end = base + len;
        match merged.last_mut() {
            Some(last) if base <= last.0 + last.1 => last.1 = last.1.max(end - last.0),
            _ => merged.push((base, len)),
        }
    }
    if merged.len() > MAX_RANGES {
        return Err("rres_settle_ranges_over_cap");
    }
    Ok(merged)
}

/// The image check: a range over an image the old cache holds GPU-written refuses `rres_settle_image_written`; a lock
/// the query will not wait for refuses `rres_settle_image_busy`.
fn image_gate(ranges: &[GuestRange], query: impl FnOnce(&[GuestRange]) -> Result<bool, ()>) -> Result<(), &'static str> {
    match query(ranges) {
        Ok(false) => Ok(()),
        Ok(true) => Err("rres_settle_image_written"),
        Err(()) => Err("rres_settle_image_busy"),
    }
}

/// Settles the copied guest ranges of a whole pass (part open to the last member). `span` must be `Packets`: a point
/// refuses `rres_settle_span_point`. No reads: Ok. `Ok(())` is a proof that no GPU-ordered write precedes or follows
/// the reads inside the span, and no image the old cache holds GPU-written covers them. Any other answer is a refusal
/// name. Nothing runs unless a caller calls it.
#[allow(dead_code)]
pub(in crate::gpu::native_pass) fn settle_copied<S: settled::SettleSource>(
    a: &mut RresSettle<'_, S>,
    reads: &[GuestRange],
    span: SpanKind,
    epoch: &SettleEpoch,
) -> Result<(), &'static str> {
    // (Compatibility query: the old image cache, try-locked.)
    settle_copied_with(a, reads, span, epoch, crate::gpu::images::gpu_written_overlap_try)
}

fn settle_copied_with<S: settled::SettleSource>(
    a: &mut RresSettle<'_, S>,
    reads: &[GuestRange],
    span: SpanKind,
    epoch: &SettleEpoch,
    image_query: impl FnOnce(&[GuestRange]) -> Result<bool, ()>,
) -> Result<(), &'static str> {
    if matches!(span, SpanKind::Point) {
        return Err("rres_settle_span_point");
    }
    if reads.is_empty() {
        return Ok(());
    }
    let Some((stamp, source_epoch)) = a.held.take() else {
        return Err(refusal("epoch_stale"));
    };
    if stamp != *epoch {
        return Err(refusal("epoch_stale"));
    }
    let ranges = coalesce(reads)?;
    if ranges.is_empty() {
        return Ok(());
    }
    image_gate(&ranges, image_query)?;
    let span = match a.span {
        span @ Span::Packets { .. } => span,
        _ => return Err(refusal("span_unlisted")),
    };
    // Every copied range is a guest read without forwarding credit.
    let reads = Reads { full: &ranges, uncovered: &ranges };
    match settled::settled(&a.src, reads, span, &source_epoch) {
        settled::Settled::Proven(_) => Ok(()),
        settled::Settled::Unknown(why) => Err(refusal(why.name())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::exec::settled::{EpochFacts, GuestRange, Moved, Unknown};
    use crate::gpu::forward::PacketWord;
    use crate::mem::GuestCopyError;
    use super::super::direct::bindings::{Cx, GuestWords, Tally};

    struct TickSource {
        tick: u64,
        mapped: bool,
        expected_ranges: usize,
    }

    impl settled::SettleSource for TickSource {
        type Epoch = u64;

        fn take_epoch(&self) -> u64 {
            self.tick
        }

        fn facts(&self, epoch: &u64) -> EpochFacts {
            EpochFacts { executor: 1, batch: 2, done: *epoch, map_gen: 3 }
        }

        fn clock(&self) -> (u64, u64) {
            (self.tick, self.tick + 1)
        }

        fn foreign(&self, epoch: &u64) -> bool { *epoch != self.tick }
        fn recorder2(&self) -> bool { false }
        fn exec_state(&self) -> bool { false }
        fn config(&self) -> Option<&'static str> { None }
        fn map_moved(&self, _: &u64) -> bool { !self.mapped }
        fn held_page(&self, _: &[GuestRange]) -> bool { false }
        fn home_stale(&self, _: &[GuestRange]) -> Result<bool, &'static str> { Ok(false) }
        fn open_batch(&self, _: &[GuestRange]) -> bool { false }
        fn closed_batch(&self, _: &[GuestRange]) -> bool { false }
        fn parked_batch(&self, _: &[GuestRange]) -> bool { false }
        fn cpw_open(&self, _: &[GuestRange]) -> bool { false }
        fn own_inflight(&self, _: &[GuestRange]) -> Option<u64> { None }
        fn queue_inflight(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> { Ok(None) }
        fn cp_deferred(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> { Ok(None) }
        fn run_writes(&self, full: &[GuestRange], uncovered: &[GuestRange]) -> bool {
            assert_eq!(full, uncovered);
            assert_eq!(full.len(), self.expected_ranges);
            for (i, &range) in full.iter().enumerate() {
                assert_eq!(range, test_range(i));
            }
            false
        }
        fn earlier_part(&self, _: &[GuestRange]) -> bool { false }
        fn native_writer(&self) -> bool { false }
        fn moved(&self, _: Moved, _: &u64, _: &[GuestRange]) -> Result<bool, &'static str> { Ok(false) }
    }

    struct GuestFixture;

    impl GuestWords for GuestFixture {
        fn copy(&mut self, _: u64, out: &mut [u8]) -> Result<(), GuestCopyError> {
            out.fill(0x7f);
            Ok(())
        }

        fn forwarded(&mut self, _: u64, _: u32) -> PacketWord {
            PacketWord::Uncovered
        }
    }

    fn test_range(i: usize) -> GuestRange {
        (0x1000 + 16 * i as u64, 4 * (1 + (i % 2) as u64))
    }

    fn read_log(count: usize) -> ReadLog {
        let mut log = ReadLog::default();
        let mut cx = Cx { mem: &mut GuestFixture, log: &mut log, tally: &mut Tally::default() };
        let mut bytes = [0; 8];
        for i in 0..count {
            let (address, len) = test_range(i);
            cx.copy(address, &mut bytes[..len as usize], false).unwrap();
        }
        log
    }

    fn adapter(expected_ranges: usize) -> RresSettle<'static, TickSource> {
        RresSettle::new(TickSource { tick: 5, mapped: true, expected_ranges })
    }

    #[test]
    fn rres293_adapter_refuses_a_stale_serial() {
        let mut adapter = adapter(1);
        let epoch = adapter.settle_epoch();
        let log = read_log(1);
        // (Serials start at 1 and never issue 0, so 0 is stale for every adapter.)
        let stale = SettleEpoch::new(0);
        assert_ne!(stale, epoch);
        assert_eq!(adapter.settled(&log, SpanKind::Point, &stale), Settled::Unknown("epoch_stale"));
        assert_eq!(adapter.settled(&log, SpanKind::Point, &epoch), Settled::Unknown("epoch_stale"));
    }

    #[test]
    fn rres293_adapter_a_new_epoch_replaces_the_old_one() {
        let mut adapter = adapter(1);
        let first = adapter.settle_epoch();
        let second = adapter.settle_epoch();
        assert_ne!(first, second);
        assert_eq!(adapter.settled(&read_log(1), SpanKind::Point, &first), Settled::Unknown("epoch_stale"));
    }

    #[test]
    fn rres293_adapter_refuses_without_an_epoch() {
        let mut adapter = adapter(1);
        assert_eq!(adapter.settled(&read_log(1), SpanKind::Point, &SettleEpoch::new(1)), Settled::Unknown("epoch_stale"));
    }

    #[test]
    fn rres293_adapter_refuses_65_ranges() {
        let mut adapter = adapter(65);
        let epoch = adapter.settle_epoch();
        assert_eq!(adapter.settled(&read_log(65), SpanKind::Point, &epoch), Settled::Unknown("too_many_ranges"));
    }

    #[test]
    fn rres293_adapter_accepts_64_ranges() {
        let mut adapter = adapter(64);
        let epoch = adapter.settle_epoch();
        assert_eq!(adapter.settled(&read_log(64), SpanKind::Point, &epoch), Settled::Proven);
    }

    #[test]
    fn rres293_adapter_refuses_unlisted_packets() {
        let mut adapter = adapter(1);
        let epoch = adapter.settle_epoch();
        assert_eq!(adapter.settled(&read_log(1), SpanKind::Packets, &epoch), Settled::Unknown("span_unlisted"));
    }

    #[test]
    fn c2w_38_rres_checks_the_ordered_packets_and_member_addresses() {
        use crate::gpu::exec::settled::SpanPacket;
        use crate::hle::libs::agc_cmd::op::{DRAW_INDEX_INDIRECT, WRITE_DATA};
        let at = 0x2000;
        let packet = |opcode| SpanPacket { at, header: crate::hle::libs::agc::pm4_hdr(opcode, 4, false), first: 0, second: 0 };
        let members = [at];
        let source = || TickSource { tick: 5, mapped: true, expected_ranges: 1 };
        let draw = [packet(DRAW_INDEX_INDIRECT)];
        let mut proven = RresSettle::with_span(source(), Span::Packets { packets: &draw, members: &members });
        let epoch = proven.settle_epoch();
        assert_eq!(proven.settled(&read_log(1), SpanKind::Packets, &epoch), Settled::Proven);
        let writer = [packet(WRITE_DATA)];
        let mut unknown = RresSettle::with_span(source(), Span::Packets { packets: &writer, members: &members });
        let epoch = unknown.settle_epoch();
        assert_eq!(unknown.settled(&read_log(1), SpanKind::Packets, &epoch), Settled::Unknown("in_span_writer"));
    }

    #[test]
    fn rres293_adapter_proves_a_point_once() {
        let mut adapter = adapter(1);
        let epoch = adapter.settle_epoch();
        let log = read_log(1);
        assert_eq!(adapter.settled(&log, SpanKind::Point, &epoch), Settled::Proven);
        assert_eq!(adapter.settled(&log, SpanKind::Point, &epoch), Settled::Unknown("epoch_stale"));
    }

    #[test]
    fn rres293_adapter_preserves_the_source_refusal_name() {
        let mut adapter = RresSettle::new(TickSource { tick: 5, mapped: false, expected_ranges: 1 });
        let epoch = adapter.settle_epoch();
        assert_eq!(
            adapter.settled(&read_log(1), SpanKind::Point, &epoch),
            Settled::Unknown(Unknown::MapMoved.name()),
        );
    }

    /// Review fix: one adapter never accepts an epoch another adapter handed out.
    #[test]
    fn rres_settle_epochs_are_unique_across_adapters() {
        let mut a = RresSettle::new(TickSource { tick: 1, mapped: true, expected_ranges: 0 });
        let mut b = RresSettle::new(TickSource { tick: 1, mapped: true, expected_ranges: 0 });
        let ea = a.settle_epoch();
        let eb = b.settle_epoch();
        assert_ne!(ea, eb);
        assert_eq!(b.settled(&ReadLog::default(), SpanKind::Point, &ea), Settled::Unknown("epoch_stale"));
    }

    // --- M3: settle_copied ---------------------------------------------------------------------------------

    #[test]
    fn m3_coalesce_merges_overlapping_ranges() {
        assert_eq!(coalesce(&[(0x100, 0x20), (0x110, 0x20)]), Ok(vec![(0x100, 0x30)]));
        // Contained, and out of order.
        assert_eq!(coalesce(&[(0x110, 4), (0x100, 0x40)]), Ok(vec![(0x100, 0x40)]));
    }

    #[test]
    fn m3_coalesce_merges_touching_ranges() {
        assert_eq!(coalesce(&[(0x100, 0x10), (0x110, 0x10), (0x120, 4)]), Ok(vec![(0x100, 0x24)]));
    }

    #[test]
    fn m3_coalesce_keeps_disjoint_ranges_apart_and_sorted() {
        // One byte of gap is not merged: no gap merging.
        assert_eq!(coalesce(&[(0x300, 4), (0x100, 0x10), (0x111, 4)]), Ok(vec![(0x100, 0x10), (0x111, 4), (0x300, 4)]));
    }

    #[test]
    fn m3_coalesce_drops_empty_ranges_and_refuses_overflow() {
        assert_eq!(coalesce(&[(0x100, 0), (0x200, 4)]), Ok(vec![(0x200, 4)]));
        assert_eq!(coalesce(&[]), Ok(vec![]));
        assert_eq!(coalesce(&[(u64::MAX - 3, 4)]), Err("rres_settle_range"));
        assert_eq!(coalesce(&[(u64::MAX, 1)]), Err("rres_settle_range"));
    }

    #[test]
    fn m3_coalesce_refuses_more_than_64_exact_ranges() {
        let disjoint = |n: u64| (0..n).map(|i| (0x1000 + 0x100 * i, 4)).collect::<Vec<_>>();
        assert_eq!(coalesce(&disjoint(64)).map(|v| v.len()), Ok(64));
        assert_eq!(coalesce(&disjoint(65)), Err("rres_settle_ranges_over_cap"));
        // A huge gap and small gaps alike: only exact ranges count.
        assert_eq!(coalesce(&[(0, 4), (4 << 20, 4)]).map(|v| v.len()), Ok(2));
        // 65 reads that merge down to 64 pass.
        let mut reads = disjoint(64);
        reads.push((0x1000, 2));
        assert_eq!(coalesce(&reads).map(|v| v.len()), Ok(64));
    }

    fn draw_span() -> ([crate::gpu::exec::settled::SpanPacket; 1], [u64; 1]) {
        use crate::gpu::exec::settled::SpanPacket;
        use crate::hle::libs::agc_cmd::op::DRAW_INDEX_INDIRECT;
        let at = 0x2000;
        ([SpanPacket { at, header: crate::hle::libs::agc::pm4_hdr(DRAW_INDEX_INDIRECT, 4, false), first: 0, second: 0 }], [at])
    }

    fn clear(_: &[GuestRange]) -> Result<bool, ()> {
        Ok(false)
    }

    #[test]
    fn m3_settle_copied_refuses_a_point_without_asking_anything() {
        let mut a = adapter(1);
        let epoch = a.settle_epoch();
        let never = |_: &[GuestRange]| -> Result<bool, ()> { panic!("a point never reaches the image query") };
        assert_eq!(settle_copied_with(&mut a, &[(0x1000, 4)], SpanKind::Point, &epoch, never), Err("rres_settle_span_point"));
        // Even with no reads, and the epoch is left held.
        assert_eq!(settle_copied_with(&mut a, &[], SpanKind::Point, &epoch, clear), Err("rres_settle_span_point"));
        assert!(a.held.is_some());
    }

    #[test]
    fn m3_settle_copied_no_reads_is_ok_and_proves_packets() {
        let (packets, members) = draw_span();
        let mut a = RresSettle::with_span(TickSource { tick: 5, mapped: true, expected_ranges: 0 }, Span::Packets { packets: &packets, members: &members });
        let epoch = a.settle_epoch();
        assert_eq!(settle_copied_with(&mut a, &[], SpanKind::Packets, &epoch, clear), Ok(()));

        // Two disjoint reads reach the source as they are (test_range(0) and test_range(1)).
        let mut a = RresSettle::with_span(TickSource { tick: 5, mapped: true, expected_ranges: 2 }, Span::Packets { packets: &packets, members: &members });
        let epoch = a.settle_epoch();
        assert_eq!(settle_copied_with(&mut a, &[(0x1000, 4), (0x1010, 8)], SpanKind::Packets, &epoch, clear), Ok(()));
    }

    #[test]
    fn m3_settle_copied_merges_before_asking_the_source() {
        struct Seen(std::cell::RefCell<Vec<GuestRange>>);
        impl settled::SettleSource for Seen {
            type Epoch = u64;
            fn take_epoch(&self) -> u64 { 5 }
            fn facts(&self, e: &u64) -> EpochFacts { EpochFacts { executor: 1, batch: 2, done: *e, map_gen: 3 } }
            fn clock(&self) -> (u64, u64) { (5, 6) }
            fn foreign(&self, _: &u64) -> bool { false }
            fn recorder2(&self) -> bool { false }
            fn exec_state(&self) -> bool { false }
            fn config(&self) -> Option<&'static str> { None }
            fn map_moved(&self, _: &u64) -> bool { false }
            fn held_page(&self, r: &[GuestRange]) -> bool { *self.0.borrow_mut() = r.to_vec(); false }
            fn home_stale(&self, _: &[GuestRange]) -> Result<bool, &'static str> { Ok(false) }
            fn open_batch(&self, _: &[GuestRange]) -> bool { false }
            fn closed_batch(&self, _: &[GuestRange]) -> bool { false }
            fn parked_batch(&self, _: &[GuestRange]) -> bool { false }
            fn cpw_open(&self, _: &[GuestRange]) -> bool { false }
            fn own_inflight(&self, _: &[GuestRange]) -> Option<u64> { None }
            fn queue_inflight(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> { Ok(None) }
            fn cp_deferred(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> { Ok(None) }
            fn run_writes(&self, _: &[GuestRange], _: &[GuestRange]) -> bool { false }
            fn earlier_part(&self, _: &[GuestRange]) -> bool { false }
            fn native_writer(&self) -> bool { false }
            fn moved(&self, _: Moved, _: &u64, _: &[GuestRange]) -> Result<bool, &'static str> { Ok(false) }
        }
        let (packets, members) = draw_span();
        let mut a = RresSettle::with_span(Seen(Default::default()), Span::Packets { packets: &packets, members: &members });
        let epoch = a.settle_epoch();
        let reads = [(0x1010, 8), (0x1000, 4), (0x1004, 4), (0x1006, 8)];
        assert_eq!(settle_copied_with(&mut a, &reads, SpanKind::Packets, &epoch, clear), Ok(()));
        assert_eq!(*a.src.0.borrow(), vec![(0x1000, 14), (0x1010, 8)]);
    }

    #[test]
    fn m3_settle_copied_refuses_over_the_range_cap_and_a_bad_range() {
        let (packets, members) = draw_span();
        let mut a = RresSettle::with_span(TickSource { tick: 5, mapped: true, expected_ranges: 0 }, Span::Packets { packets: &packets, members: &members });
        let epoch = a.settle_epoch();
        let reads: Vec<GuestRange> = (0..65).map(|i| (0x1000 + 0x100 * i, 4)).collect();
        assert_eq!(settle_copied_with(&mut a, &reads, SpanKind::Packets, &epoch, clear), Err("rres_settle_ranges_over_cap"));
        let mut a = RresSettle::with_span(TickSource { tick: 5, mapped: true, expected_ranges: 0 }, Span::Packets { packets: &packets, members: &members });
        let epoch = a.settle_epoch();
        assert_eq!(settle_copied_with(&mut a, &[(u64::MAX, 2)], SpanKind::Packets, &epoch, clear), Err("rres_settle_range"));
    }

    #[test]
    fn m3_settle_copied_refuses_a_stale_epoch_and_an_unlisted_span() {
        let (packets, members) = draw_span();
        let mut a = RresSettle::with_span(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, Span::Packets { packets: &packets, members: &members });
        let epoch = a.settle_epoch();
        let reads = [(0x1000, 4)];
        assert_eq!(settle_copied_with(&mut a, &reads, SpanKind::Packets, &SettleEpoch::new(0), clear), Err("rres_settle_epoch_stale"));
        // The held epoch was taken: it is one use.
        assert_eq!(settle_copied_with(&mut a, &reads, SpanKind::Packets, &epoch, clear), Err("rres_settle_epoch_stale"));
        // An adapter with no listed span.
        let mut a = adapter(1);
        let epoch = a.settle_epoch();
        assert_eq!(settle_copied_with(&mut a, &reads, SpanKind::Packets, &epoch, clear), Err("rres_settle_span_unlisted"));
    }

    #[test]
    fn m3_settle_copied_refuses_an_image_written_and_a_busy_cache() {
        let (packets, members) = draw_span();
        let reads = [(0x1000, 4)];
        let run = |query: fn(&[GuestRange]) -> Result<bool, ()>| {
            let mut a = RresSettle::with_span(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, Span::Packets { packets: &packets, members: &members });
            let epoch = a.settle_epoch();
            settle_copied_with(&mut a, &reads, SpanKind::Packets, &epoch, query)
        };
        assert_eq!(run(|_| Ok(false)), Ok(()));
        assert_eq!(run(|_| Ok(true)), Err("rres_settle_image_written"));
        assert_eq!(run(|_| Err(())), Err("rres_settle_image_busy"));
        // The query sees the exact merged ranges.
        assert_eq!(RRES_IMAGE_SOURCE, "compat_image_cache");
        assert_eq!(image_gate(&[(1, 2)], |r| { assert_eq!(r, [(1, 2)]); Ok(false) }), Ok(()));
    }

    #[test]
    fn m3_settle_copied_names_the_source_refusals() {
        use crate::gpu::exec::settled::SpanPacket;
        use crate::hle::libs::agc_cmd::op::WRITE_DATA;
        let (packets, members) = draw_span();
        let reads = [(0x1000, 4)];
        let mut a = RresSettle::with_span(TickSource { tick: 5, mapped: false, expected_ranges: 1 }, Span::Packets { packets: &packets, members: &members });
        let epoch = a.settle_epoch();
        assert_eq!(settle_copied_with(&mut a, &reads, SpanKind::Packets, &epoch, clear), Err("rres_settle_map_moved"));
        let writer = [SpanPacket { header: crate::hle::libs::agc::pm4_hdr(WRITE_DATA, 4, false), ..packets[0] }];
        let mut a = RresSettle::with_span(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, Span::Packets { packets: &writer, members: &members });
        let epoch = a.settle_epoch();
        assert_eq!(settle_copied_with(&mut a, &reads, SpanKind::Packets, &epoch, clear), Err("rres_settle_in_span_writer"));
    }

    /// Every cause the rule can return maps to its own name, through a source that answers one fact.
    struct CauseSource(&'static str);

    impl settled::SettleSource for CauseSource {
        type Epoch = u64;
        fn take_epoch(&self) -> u64 { 5 }
        fn facts(&self, e: &u64) -> EpochFacts { EpochFacts { executor: 1, batch: 2, done: *e, map_gen: 3 } }
        fn clock(&self) -> (u64, u64) { (5, 6) }
        fn foreign(&self, _: &u64) -> bool { self.0 == "epoch_foreign" }
        fn recorder2(&self) -> bool { self.0 == "recorder2" }
        fn exec_state(&self) -> bool { self.0 == "exec_state" }
        fn config(&self) -> Option<&'static str> { (self.0 == "config_skip_read_waits").then_some("skip_read_waits") }
        fn map_moved(&self, _: &u64) -> bool { self.0 == "map_moved" }
        fn held_page(&self, _: &[GuestRange]) -> bool { self.0 == "held_page" }
        fn home_stale(&self, _: &[GuestRange]) -> Result<bool, &'static str> {
            if self.0 == "busy_homes" { Err("homes") } else { Ok(self.0 == "home_stale") }
        }
        fn open_batch(&self, _: &[GuestRange]) -> bool { self.0 == "open_batch" }
        fn closed_batch(&self, _: &[GuestRange]) -> bool { self.0 == "closed_batch" }
        fn parked_batch(&self, _: &[GuestRange]) -> bool { self.0 == "parked_batch" }
        fn cpw_open(&self, _: &[GuestRange]) -> bool { self.0 == "cpw_open" }
        fn own_inflight(&self, _: &[GuestRange]) -> Option<u64> { (self.0 == "own_inflight").then_some(1) }
        fn queue_inflight(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> { Ok((self.0 == "queue_inflight").then_some(1)) }
        fn cp_deferred(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> { Ok((self.0 == "cp_deferred").then_some(1)) }
        fn run_writes(&self, _: &[GuestRange], _: &[GuestRange]) -> bool { self.0 == "run_writes" }
        fn earlier_part(&self, _: &[GuestRange]) -> bool { self.0 == "earlier_part" }
        fn native_writer(&self) -> bool { self.0 == "native_writer" }
        fn moved(&self, which: Moved, _: &u64, _: &[GuestRange]) -> Result<bool, &'static str> {
            match which {
                Moved::CpLog if self.0 == "after_epoch_cp_log" => Ok(true),
                Moved::HomeWriteBack if self.0 == "busy_homes_snap" => Err("homes_snap"),
                _ => Ok(false),
            }
        }
    }

    #[test]
    fn m3_settle_copied_maps_each_unknown_cause_to_its_name() {
        let (packets, members) = draw_span();
        let causes = [
            "epoch_foreign", "recorder2", "exec_state", "config_skip_read_waits", "map_moved", "held_page", "home_stale",
            "busy_homes", "open_batch", "closed_batch", "parked_batch", "cpw_open", "own_inflight", "queue_inflight",
            "cp_deferred", "run_writes", "earlier_part", "native_writer", "after_epoch_cp_log", "busy_homes_snap",
        ];
        for cause in causes {
            let mut a = RresSettle::with_span(CauseSource(cause), Span::Packets { packets: &packets, members: &members });
            let epoch = a.settle_epoch();
            let got = settle_copied_with(&mut a, &[(0x1000, 4)], SpanKind::Packets, &epoch, clear);
            assert_eq!(got.err().map(str::to_owned), Some(format!("rres_settle_{cause}")), "{cause}");
        }
        // And with nothing set, the same source proves.
        let mut a = RresSettle::with_span(CauseSource("none"), Span::Packets { packets: &packets, members: &members });
        let epoch = a.settle_epoch();
        assert_eq!(settle_copied_with(&mut a, &[(0x1000, 4)], SpanKind::Packets, &epoch, clear), Ok(()));
    }

    #[test]
    fn m3_every_unknown_name_has_a_refusal_name() {
        for name in Unknown::ALL.iter().chain(["epoch_stale", "span_unlisted", "too_many_ranges"].iter()) {
            assert_eq!(refusal(name), format!("rres_settle_{name}"), "{name}");
        }
        assert_eq!(refusal("something_new"), "rres_settle_unknown");
        assert_eq!(RRES_SETTLE_SOURCE, "rres_transitional");
    }
}
