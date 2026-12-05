//! transitional: old-core source, removed with the old core

use super::direct::bindings::ReadLog;
use super::direct::store_client::{SettleEpoch, SettleSource, Settled, SpanKind};
use crate::gpu::exec::settled::{self, MAX_RANGES, Reads, Span};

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
    }}
