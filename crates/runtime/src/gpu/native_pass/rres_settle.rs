//! transitional: old-core source, removed with the old core

use super::clip::stamp::reach::DrawWrites;
use super::direct::bindings::ReadLog;
use super::direct::store_client::{SettleEpoch, SettleSource, Settled, SpanKind};
use super::rres_slot::CopyReads;
use crate::gpu::exec::settled::{self, GuestRange, MAX_RANGES, OwnPacket, Reads, Span, SpanPacket};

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

/// An epoch the source gave before a pass's first guest read, kept by the caller until the pass closes (`RresSettle::hold`)
/// and answered then by an adapter over the same source (`RresSettle::resume`). The stamp is the adapter's own; the source's
/// epoch rides with it unread. Holding it takes nothing from the source and proves nothing.
pub(in crate::gpu::native_pass) struct HeldEpoch {
    stamp: SettleEpoch,
    source: Option<Box<dyn std::any::Any>>,
}

impl HeldEpoch {
    /// The stamp the pass's reads are bound under (`SlotEpoch::open`).
    pub(in crate::gpu::native_pass) fn stamp(&self) -> SettleEpoch {
        self.stamp
    }

    /// A stamp with no source epoch behind it: any adapter resumed from it refuses `epoch_stale`.
    #[cfg(test)]
    pub(in crate::gpu::native_pass) fn bare(stamp: SettleEpoch) -> Self {
        Self { stamp, source: None }
    }
}

impl<S: settled::SettleSource> RresSettle<'_, S>
where
    S::Epoch: 'static,
{
    /// Takes the source's epoch now and hands it out to be answered at the close. This adapter holds nothing afterwards.
    pub(in crate::gpu::native_pass) fn hold(&mut self) -> HeldEpoch {
        let stamp = SettleSource::settle_epoch(self);
        let source = self.held.take().map(|(_, epoch)| Box::new(epoch) as Box<dyn std::any::Any>);
        HeldEpoch { stamp, source }
    }
}

impl<'a, S: settled::SettleSource> RresSettle<'a, S>
where
    S::Epoch: 'static,
{
    /// An adapter over `src` that answers for an epoch `hold` took from a source of the same kind. A held epoch of another
    /// kind (or none) leaves the adapter holding nothing: every `settled` refuses `epoch_stale`. `src` itself decides whether
    /// the epoch is still its own (`foreign`) and whether anything moved after it.
    pub(in crate::gpu::native_pass) fn resume(src: S, span: Span<'a>, held: HeldEpoch) -> Self {
        let stamp = held.stamp;
        let held = held.source.and_then(|epoch| epoch.downcast::<S::Epoch>().ok()).map(|epoch| (stamp, *epoch));
        Self { src, span, held }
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
    "map_moved", "span_unread", "in_span_writer",
    "own_absent", "own_duplicate", "own_shape", "own_streamout", "own_stages", "own_fill_overlap", "own_fill_unproven",
    "held_page", "home_stale",
    "busy_write_log", "busy_cp_log", "busy_homes", "busy_homes_snap", "busy_other",
    "open_batch", "closed_batch", "parked_batch", "cpw_open", "own_inflight", "queue_inflight", "cp_deferred",
    "run_writes", "earlier_part", "native_writer",
    "after_epoch_own_batch", "after_epoch_completed", "after_epoch_cp_log", "after_epoch_home_write_back",
    "after_epoch_held_release", "after_epoch_run_writes", "after_epoch_other",
    "epoch_stale", "span_unlisted", "too_many_ranges", "copy_stamp",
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

/// The one-use token of a pass's copy settle: it comes out of `CopySettle::begin` with the settle's epoch and goes
/// through the resolver (`RresSlots::with_stamp`) and the close (`CopyReads`) back to `CopySettle::settle_copied`,
/// which refuses any other. Neither `Clone` nor `Copy`: there is no second one of a pass's.
#[allow(dead_code)]
#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct CopyStamp(u64);

impl CopyStamp {
    fn issue() -> Self {
        // Unique across settles (0 is never handed out).
        Self(SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed).max(1))
    }

    /// A stamp with a chosen number, for tests of the resolver. Never in a build that runs.
    #[cfg(test)]
    pub(in crate::gpu::native_pass) fn test(n: u64) -> Self {
        Self(n)
    }
}

/// The settle of a pass's copied ranges. `begin` takes the source's epoch at once (before any copy), so the epoch
/// is the pass's, not the settle's moment; the copies are settled once, by `settle_copied`, which consumes it.
#[allow(dead_code)]
pub(in crate::gpu::native_pass) struct CopySettle<S: settled::SettleSource> {
    src: S,
    epoch: S::Epoch,
    stamp: CopyStamp,
}

/// The span a copy settle covers. `Point` and `Unread` refuse (`rres_settle_span_point`, `rres_settle_span_unlisted`);
/// `Own` is the part from its open to its last member, with the packets the caller owns by exact address and role.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_pass) enum CopySpan<'a> {
    Unread,
    Point,
    Own { packets: &'a [SpanPacket], own: &'a [OwnPacket<'a>] },
}

#[allow(dead_code)]
impl<S: settled::SettleSource> CopySettle<S> {
    /// Takes the epoch now. Call it before the first copy of the pass; the stamp goes to the resolver.
    pub(in crate::gpu::native_pass) fn begin(src: S) -> (Self, CopyStamp) {
        let epoch = settled::settle_epoch(&src);
        let stamp = CopyStamp::issue();
        let theirs = CopyStamp(stamp.0);
        (Self { src, epoch, stamp }, theirs)
    }

    /// Settles the copied guest ranges of a whole pass (part open to the last member). `c.stamp` must be this settle's
    /// (`rres_settle_copy_stamp`). A point refuses `rres_settle_span_point`, an unlisted span `rres_settle_span_unlisted`.
    /// No reads: Ok. `Ok(())` is a proof that no GPU-ordered write precedes or follows the reads inside the span, and
    /// no image the old cache holds GPU-written covers them. Any other answer is a refusal name. Nothing runs unless a
    /// caller calls it.
    pub(in crate::gpu::native_pass) fn settle_copied(self, c: CopyReads<'_>, span: CopySpan<'_>) -> Result<(), &'static str> {
        // (Compatibility query: the old image cache, try-locked.)
        self.settle_copied_with(c, span, crate::gpu::images::gpu_written_overlap_try)
    }

    fn settle_copied_with(
        self,
        c: CopyReads<'_>,
        span: CopySpan<'_>,
        image_query: impl FnOnce(&[GuestRange]) -> Result<bool, ()>,
    ) -> Result<(), &'static str> {
        if c.stamp.as_ref() != Some(&self.stamp) {
            return Err(refusal("copy_stamp"));
        }
        let (packets, own) = match span {
            CopySpan::Point => return Err("rres_settle_span_point"),
            CopySpan::Unread => return Err(refusal("span_unlisted")),
            CopySpan::Own { packets, own } => (packets, own),
        };
        if c.reads.is_empty() {
            return Ok(());
        }
        let ranges = coalesce(c.reads)?;
        if ranges.is_empty() {
            return Ok(());
        }
        image_gate(&ranges, image_query)?;
        // Every copied range is a guest read without forwarding credit.
        let reads = Reads { full: &ranges, uncovered: &ranges };
        match settled::settled(&self.src, reads, Span::Own { packets, own }, &self.epoch) {
            settled::Settled::Proven(_) => Ok(()),
            settled::Settled::Unknown(why) => Err(refusal(why.name())),
        }
    }
}

/// The write set of a fill dispatch, from the write facts of that exact dispatch: every range its shaders can store to
/// through a binding and every range its fixed-function part writes, each inside `planes` (the pass's target planes).
/// `rres_settle_own_fill_unproven`: a shader may store through a raw address, a writing binding has no range, a range
/// is malformed, or the dispatch writes nothing. `rres_settle_own_fill_overlap`: a range is not inside one plane.
/// The result is the `writes` of `OwnRole::Fill`; the rule then refuses a copied range over it.
#[allow(dead_code)]
pub(in crate::gpu::native_pass) fn fill_writes(facts: &DrawWrites, planes: &[GuestRange]) -> Result<Vec<GuestRange>, &'static str> {
    if !facts.no_address_stores {
        return Err(refusal("own_fill_unproven"));
    }
    // Every binding a stage writes through has its range.
    for (stage, bits) in facts.write_bits.iter().enumerate() {
        for slot in 0..64u8 {
            if bits >> slot & 1 != 0 && !facts.bindings.iter().any(|b| usize::from(b.stage) == stage && b.slot == slot) {
                return Err(refusal("own_fill_unproven"));
            }
        }
    }
    let inside = |start: u64, end: u64| planes.iter().any(|&(b, n)| b <= start && u128::from(end) <= u128::from(b) + u128::from(n));
    let mut writes = Vec::with_capacity(facts.bindings.len() + facts.targets.len());
    for r in facts.bindings.iter().map(|b| &b.range).chain(facts.targets.iter()) {
        if r.start > r.end {
            return Err(refusal("own_fill_unproven"));
        }
        if r.start == r.end {
            continue;
        }
        if !inside(r.start, r.end) {
            return Err(refusal("own_fill_overlap"));
        }
        writes.push((r.start, r.end - r.start));
    }
    if writes.is_empty() {
        return Err(refusal("own_fill_unproven"));
    }
    Ok(writes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::exec::settled::SettleSource as _;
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
    fn a_held_epoch_is_answered_by_a_resumed_adapter_once_and_the_holder_keeps_nothing() {
        let mut holder = adapter(1);
        let held = holder.hold();
        let stamp = held.stamp();
        // The holder no longer has it.
        assert_eq!(holder.settled(&read_log(1), SpanKind::Point, &stamp), Settled::Unknown("epoch_stale"));
        let mut later = RresSettle::resume(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, Span::Unread, held);
        // A stamp that is not the held one refuses.
        assert_eq!(later.settled(&read_log(1), SpanKind::Point, &SettleEpoch::new(0)), Settled::Unknown("epoch_stale"));
    }

    #[test]
    fn a_resumed_adapter_proves_only_when_its_source_still_owns_the_epoch_and_the_mapping_held() {
        let resumed = |tick: u64, mapped: bool| {
            let held = adapter(1).hold();
            let stamp = held.stamp();
            (RresSettle::resume(TickSource { tick, mapped, expected_ranges: 1 }, Span::Unread, held), stamp)
        };
        let (mut same, stamp) = resumed(5, true);
        assert_eq!(same.settled(&read_log(1), SpanKind::Point, &stamp), Settled::Proven);
        // Answered once: the epoch is spent.
        assert_eq!(same.settled(&read_log(1), SpanKind::Point, &stamp), Settled::Unknown("epoch_stale"));
        // The source moved on after the epoch (a later tick), or the mapping moved: not proven.
        let (mut moved, stamp) = resumed(6, true);
        assert!(matches!(moved.settled(&read_log(1), SpanKind::Point, &stamp), Settled::Unknown(_)));
        let (mut unmapped, stamp) = resumed(5, false);
        assert!(matches!(unmapped.settled(&read_log(1), SpanKind::Point, &stamp), Settled::Unknown(_)));
    }

    #[test]
    fn a_held_epoch_with_no_source_epoch_or_of_another_kind_refuses_epoch_stale() {
        let bare = HeldEpoch::bare(SettleEpoch::new(9));
        let stamp = bare.stamp();
        let mut none = RresSettle::resume(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, Span::Unread, bare);
        assert_eq!(none.settled(&read_log(1), SpanKind::Point, &stamp), Settled::Unknown("epoch_stale"));
        let other = HeldEpoch { stamp: SettleEpoch::new(9), source: Some(Box::new("not a u64")) };
        let mut kind = RresSettle::resume(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, Span::Unread, other);
        assert_eq!(kind.settled(&read_log(1), SpanKind::Point, &stamp), Settled::Unknown("epoch_stale"));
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

    fn member_span() -> ([SpanPacket; 1], [OwnPacket<'static>; 1]) {
        use crate::gpu::exec::settled::{MemberProof, OwnRole};
        use crate::hle::libs::agc_cmd::op::DRAW_INDEX_OFFSET_2;
        let at = 0x2000;
        let proof = MemberProof { so_2e5: 0, so_2e6: 0, stage_290: 0, stage_2d5: 0 };
        (
            [SpanPacket { at, header: crate::hle::libs::agc::pm4_hdr(DRAW_INDEX_OFFSET_2, 4, false), first: 0, second: 0 }],
            [OwnPacket { at, role: OwnRole::Member { proof: Some(proof) } }],
        )
    }

    fn clear(_: &[GuestRange]) -> Result<bool, ()> {
        Ok(false)
    }

    /// A copy settle begun on `src`, its own stamp, settled over `reads` and `span` with `query`.
    fn copy_with<S: settled::SettleSource>(
        src: S,
        reads: &[GuestRange],
        span: CopySpan<'_>,
        query: impl FnOnce(&[GuestRange]) -> Result<bool, ()>,
    ) -> Result<(), &'static str> {
        let (copy, stamp) = CopySettle::begin(src);
        copy.settle_copied_with(CopyReads { stamp: Some(stamp), reads, written: &[] }, span, query)
    }

    fn own_span<'a>(packets: &'a [SpanPacket], own: &'a [OwnPacket<'a>]) -> CopySpan<'a> {
        CopySpan::Own { packets, own }
    }

    /// A source whose clock a test moves after the settle began, and that counts its epoch takes.
    struct Moving<'a> {
        tick: &'a std::cell::Cell<u64>,
        takes: &'a std::cell::Cell<u32>,
        expected_ranges: usize,
    }

    impl Moving<'_> {
        fn at_now(&self) -> TickSource {
            TickSource { tick: self.tick.get(), mapped: true, expected_ranges: self.expected_ranges }
        }
    }

    impl settled::SettleSource for Moving<'_> {
        type Epoch = u64;
        fn take_epoch(&self) -> u64 { self.takes.set(self.takes.get() + 1); self.tick.get() }
        fn facts(&self, e: &u64) -> EpochFacts { self.at_now().facts(e) }
        fn clock(&self) -> (u64, u64) { self.at_now().clock() }
        fn foreign(&self, e: &u64) -> bool { self.at_now().foreign(e) }
        fn recorder2(&self) -> bool { false }
        fn exec_state(&self) -> bool { false }
        fn config(&self) -> Option<&'static str> { None }
        fn map_moved(&self, _: &u64) -> bool { false }
        fn held_page(&self, _: &[GuestRange]) -> bool { false }
        fn home_stale(&self, _: &[GuestRange]) -> Result<bool, &'static str> { Ok(false) }
        fn open_batch(&self, _: &[GuestRange]) -> bool { false }
        fn closed_batch(&self, _: &[GuestRange]) -> bool { false }
        fn parked_batch(&self, _: &[GuestRange]) -> bool { false }
        fn cpw_open(&self, _: &[GuestRange]) -> bool { false }
        fn own_inflight(&self, _: &[GuestRange]) -> Option<u64> { None }
        fn queue_inflight(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> { Ok(None) }
        fn cp_deferred(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> { Ok(None) }
        fn run_writes(&self, full: &[GuestRange], uncovered: &[GuestRange]) -> bool { self.at_now().run_writes(full, uncovered) }
        fn earlier_part(&self, _: &[GuestRange]) -> bool { false }
        fn native_writer(&self) -> bool { false }
        fn moved(&self, _: Moved, _: &u64, _: &[GuestRange]) -> Result<bool, &'static str> { Ok(false) }
    }

    #[test]
    fn copy_settle_takes_its_epoch_at_begin() {
        use std::cell::Cell;
        let (tick, takes) = (Cell::new(5), Cell::new(0));
        let (packets, own) = member_span();
        let source = || Moving { tick: &tick, takes: &takes, expected_ranges: 1 };
        let reads = [(0x1000, 4)];
        let (copy, stamp) = CopySettle::begin(source());
        assert_eq!(takes.get(), 1, "the epoch is taken at begin");
        // The clock moves before the settle: the epoch is the pass's, so it is foreign now.
        tick.set(6);
        let got = copy.settle_copied_with(CopyReads { stamp: Some(stamp), reads: &reads, written: &[] }, own_span(&packets, &own), clear);
        assert_eq!(got, Err("rres_settle_epoch_foreign"));
        assert_eq!(takes.get(), 1, "the settle takes no epoch of its own");
        // The same pass with the clock where it was proves.
        tick.set(5);
        let (copy, stamp) = CopySettle::begin(source());
        let got = copy.settle_copied_with(CopyReads { stamp: Some(stamp), reads: &reads, written: &[] }, own_span(&packets, &own), clear);
        assert_eq!((got, takes.get()), (Ok(()), 2));
    }

    #[test]
    fn copy_settle_survives_the_slot_settle() {
        use std::cell::Cell;
        let (tick, takes) = (Cell::new(5), Cell::new(0));
        let (packets, own) = member_span();
        let source = || Moving { tick: &tick, takes: &takes, expected_ranges: 1 };
        let (copy, stamp) = CopySettle::begin(source());
        // A slot settle on the same clock proves a point; its held epoch is consumed.
        let mut slot = RresSettle::new(source());
        let epoch = slot.settle_epoch();
        assert_eq!(slot.settled(&read_log(1), SpanKind::Point, &epoch), Settled::Proven);
        assert_eq!(slot.settled(&read_log(1), SpanKind::Point, &epoch), Settled::Unknown("epoch_stale"));
        assert_eq!(takes.get(), 2);
        let got = copy.settle_copied_with(CopyReads { stamp: Some(stamp), reads: &[(0x1000, 4)], written: &[] }, own_span(&packets, &own), clear);
        assert_eq!(got, Ok(()));
    }

    #[test]
    fn copy_settle_refuses_a_foreign_or_missing_stamp() {
        let (packets, own) = member_span();
        let source = || TickSource { tick: 5, mapped: true, expected_ranges: 1 };
        let never = |_: &[GuestRange]| -> Result<bool, ()> { panic!("a refused stamp never reaches the image query") };
        let reads = [(0x1000, 4)];
        // Another settle's stamp, none, and a number no settle issued: all refuse first, whatever the span.
        let (a, stamp_a) = CopySettle::begin(source());
        let (b, _stamp_b) = CopySettle::begin(source());
        let got = b.settle_copied_with(CopyReads { stamp: Some(stamp_a), reads: &reads, written: &[] }, own_span(&packets, &own), never);
        assert_eq!(got, Err("rres_settle_copy_stamp"));
        let got = a.settle_copied_with(CopyReads { stamp: None, reads: &reads, written: &[] }, CopySpan::Point, never);
        assert_eq!(got, Err("rres_settle_copy_stamp"));
        let (c, _) = CopySettle::begin(source());
        let got = c.settle_copied_with(CopyReads { stamp: Some(CopyStamp::test(0)), reads: &[], written: &[] }, CopySpan::Unread, never);
        assert_eq!(got, Err("rres_settle_copy_stamp"));
        // Stamps are never zero, and are never equal.
        let (_, one) = CopySettle::begin(source());
        let (_, two) = CopySettle::begin(source());
        assert!(one != two && one != CopyStamp::test(0) && two != CopyStamp::test(0));
    }

    #[test]
    fn copy_settle_span_kinds() {
        let never = |_: &[GuestRange]| -> Result<bool, ()> { panic!("a point or an unlisted span never reaches the image query") };
        let source = || TickSource { tick: 5, mapped: true, expected_ranges: 1 };
        // A point refuses, with reads or without; so does an unlisted span.
        assert_eq!(copy_with(source(), &[(0x1000, 4)], CopySpan::Point, never), Err("rres_settle_span_point"));
        assert_eq!(copy_with(source(), &[], CopySpan::Point, never), Err("rres_settle_span_point"));
        assert_eq!(copy_with(source(), &[(0x1000, 4)], CopySpan::Unread, never), Err("rres_settle_span_unlisted"));
        assert_eq!(copy_with(source(), &[], CopySpan::Unread, never), Err("rres_settle_span_unlisted"));
    }

    /// The C2 adapter never runs the own rule: an own span under `SpanKind::Packets` is not a listed span.
    #[test]
    fn c2_adapter_never_runs_the_own_rule() {
        let (packets, own) = member_span();
        let mut a = RresSettle::with_span(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, Span::Own { packets: &packets, own: &own });
        let epoch = a.settle_epoch();
        assert_eq!(a.settled(&read_log(1), SpanKind::Packets, &epoch), Settled::Unknown("span_unlisted"));
    }

    #[test]
    fn m3_settle_copied_no_reads_is_ok_and_proves_own_packets() {
        let (packets, own) = member_span();
        let span = || own_span(&packets, &own);
        assert_eq!(copy_with(TickSource { tick: 5, mapped: true, expected_ranges: 0 }, &[], span(), clear), Ok(()));
        // Two disjoint reads reach the source as they are (test_range(0) and test_range(1)).
        assert_eq!(copy_with(TickSource { tick: 5, mapped: true, expected_ranges: 2 }, &[(0x1000, 4), (0x1010, 8)], span(), clear), Ok(()));
    }

    #[test]
    fn m3_settle_copied_merges_before_asking_the_source() {
        struct Seen<'a>(&'a std::cell::RefCell<Vec<GuestRange>>);
        impl settled::SettleSource for Seen<'_> {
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
        let (packets, own) = member_span();
        let seen = std::cell::RefCell::new(Vec::new());
        let reads = [(0x1010, 8), (0x1000, 4), (0x1004, 4), (0x1006, 8)];
        assert_eq!(copy_with(Seen(&seen), &reads, own_span(&packets, &own), clear), Ok(()));
        assert_eq!(*seen.borrow(), vec![(0x1000, 14), (0x1010, 8)]);
    }

    #[test]
    fn m3_settle_copied_refuses_over_the_range_cap_and_a_bad_range() {
        let (packets, own) = member_span();
        let source = || TickSource { tick: 5, mapped: true, expected_ranges: 0 };
        let reads: Vec<GuestRange> = (0..65).map(|i| (0x1000 + 0x100 * i, 4)).collect();
        assert_eq!(copy_with(source(), &reads, own_span(&packets, &own), clear), Err("rres_settle_ranges_over_cap"));
        assert_eq!(copy_with(source(), &[(u64::MAX, 2)], own_span(&packets, &own), clear), Err("rres_settle_range"));
    }

    #[test]
    fn m3_settle_copied_refuses_an_image_written_and_a_busy_cache() {
        let (packets, own) = member_span();
        let reads = [(0x1000, 4)];
        let run = |query: fn(&[GuestRange]) -> Result<bool, ()>| {
            copy_with(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, &reads, own_span(&packets, &own), query)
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
        use crate::hle::libs::agc_cmd::op::WRITE_DATA;
        let (packets, own) = member_span();
        let reads = [(0x1000, 4)];
        let got = copy_with(TickSource { tick: 5, mapped: false, expected_ranges: 1 }, &reads, own_span(&packets, &own), clear);
        assert_eq!(got, Err("rres_settle_map_moved"));
        // An unowned packet keeps the existing writer name: a CP write after the member.
        let end = packets[0].at + 20;
        let writer = [packets[0], SpanPacket { at: end, header: crate::hle::libs::agc::pm4_hdr(WRITE_DATA, 4, false), first: 0, second: 0 }];
        let got = copy_with(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, &reads, own_span(&writer, &own), clear);
        assert_eq!(got, Err("rres_settle_in_span_writer"));
        // An own refusal keeps its own name, with the settle's prefix.
        let bare = [OwnPacket { role: settled::OwnRole::Member { proof: None }, ..own[0] }];
        let got = copy_with(TickSource { tick: 5, mapped: true, expected_ranges: 1 }, &reads, own_span(&packets, &bare), clear);
        assert_eq!(got, Err("rres_settle_own_streamout"));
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
        let (packets, own) = member_span();
        let causes = [
            "epoch_foreign", "recorder2", "exec_state", "config_skip_read_waits", "map_moved", "held_page", "home_stale",
            "busy_homes", "open_batch", "closed_batch", "parked_batch", "cpw_open", "own_inflight", "queue_inflight",
            "cp_deferred", "run_writes", "earlier_part", "native_writer", "after_epoch_cp_log", "busy_homes_snap",
        ];
        for cause in causes {
            let got = copy_with(CauseSource(cause), &[(0x1000, 4)], own_span(&packets, &own), clear);
            assert_eq!(got.err().map(str::to_owned), Some(format!("rres_settle_{cause}")), "{cause}");
        }
        // And with nothing set, the same source proves.
        assert_eq!(copy_with(CauseSource("none"), &[(0x1000, 4)], own_span(&packets, &own), clear), Ok(()));
    }

    #[test]
    fn fill_writes_come_from_the_dispatch_facts() {
        use super::super::clip::stamp::reach::WritableBinding;
        let planes = [(0x9000, 0x1000), (0xB000, 0x100)];
        let facts = |bindings: Vec<(u8, u8, std::ops::Range<u64>)>, targets: Vec<std::ops::Range<u64>>| {
            let mut w = DrawWrites { no_address_stores: true, targets, ..Default::default() };
            for (stage, slot, range) in bindings {
                w.write_bits[usize::from(stage)] |= 1 << slot;
                w.bindings.push(WritableBinding { stage, slot, range });
            }
            w
        };
        // Inside the planes: the write set is the bindings and targets, as (base, len).
        let w = facts(vec![(5, 0, 0x9000..0x9400), (5, 2, 0xB000..0xB040)], vec![0x9800..0x9900]);
        assert_eq!(fill_writes(&w, &planes), Ok(vec![(0x9000, 0x400), (0xB000, 0x40), (0x9800, 0x100)]));
        // A shader that may store through an address, and a writing binding with no range, are unproven.
        let mut raw = w.clone();
        raw.no_address_stores = false;
        assert_eq!(fill_writes(&raw, &planes), Err("rres_settle_own_fill_unproven"));
        let mut bare = w.clone();
        bare.write_bits[5] |= 1 << 9;
        assert_eq!(fill_writes(&bare, &planes), Err("rres_settle_own_fill_unproven"));
        // Nothing written, and a backwards range, are unproven too.
        assert_eq!(fill_writes(&facts(vec![], vec![]), &planes), Err("rres_settle_own_fill_unproven"));
        assert_eq!(fill_writes(&facts(vec![(5, 0, 0x9400..0x9000)], vec![]), &planes), Err("rres_settle_own_fill_unproven"));
        // A range out of the planes (past the end, across two planes, unbounded) is an overlap with the rest of the pass.
        for range in [0x9000..0xA001, 0x8FFF..0x9010, 0x9F00..0xB040, 0..u64::MAX] {
            assert_eq!(fill_writes(&facts(vec![(5, 0, range.clone())], vec![]), &planes), Err("rres_settle_own_fill_overlap"), "{range:?}");
        }
        assert_eq!(fill_writes(&facts(vec![], vec![0x7000..0x7004]), &planes), Err("rres_settle_own_fill_overlap"));
        // The write set feeds the rule: a copy over it refuses, one beside it does not.
        let writes = fill_writes(&w, &planes).unwrap();
        let (member, own_member) = member_span();
        // The fill is 5 dwords, ending where the member starts.
        let fill_at = member[0].at - 20;
        let fill = SpanPacket { at: fill_at, header: crate::hle::libs::agc::pm4_hdr(crate::hle::libs::agc_cmd::op::DISPATCH_DIRECT, 4, true), first: 0, second: 0 };
        let own = [OwnPacket { at: fill_at, role: settled::OwnRole::Fill { writes: &writes } }, own_member[0]];
        let packets = [fill, member[0]];
        assert_eq!(copy_with(CauseSource("none"), &[(0x9100, 4)], own_span(&packets, &own), clear), Err("rres_settle_own_fill_overlap"));
        assert_eq!(copy_with(CauseSource("none"), &[(0x9600, 4)], own_span(&packets, &own), clear), Ok(()));
    }

    #[test]
    fn m3_every_unknown_name_has_a_refusal_name() {
        for name in Unknown::ALL.iter().chain(["epoch_stale", "span_unlisted", "too_many_ranges", "copy_stamp"].iter()) {
            assert_eq!(refusal(name), format!("rres_settle_{name}"), "{name}");
        }
        assert_eq!(refusal("something_new"), "rres_settle_unknown");
        assert_eq!(RRES_SETTLE_SOURCE, "rres_transitional");
    }
}
