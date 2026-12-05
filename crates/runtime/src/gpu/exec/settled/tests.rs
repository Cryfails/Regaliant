//! RRES.29 tests. No Exec is built here: the decision rule runs over fixture sources, and every
//! rule the Exec source applies is a free function tested on its own.
use super::*;
use crate::gpu::native_pass::direct::count_allocations;
use crate::hle::libs::agc_cmd::{op, DS_MAGIC};
use super::super::SpanMarks;

const FULL: [GuestRange; 1] = [(0x1000, 0x40)];

fn reads() -> Reads<'static> {
    Reads { full: &FULL, uncovered: &FULL }
}

fn epoch_at(done: u64, cp: &RangeLog) -> ExecEpoch {
    let mut e = ExecEpoch::take_with(OwnFacts { executor: 7, batch: 3, last_seq: 11, own_gen: 5, ev: 0, run_writes: 0 }, cp);
    e.done = done;
    e.next_seq = done + 1;
    e.map_gen = 99;
    e
}

fn epoch() -> ExecEpoch {
    static MARKS: SpanMarks = SpanMarks::new();
    static LOG: RangeLog = RangeLog::new(&MARKS);
    epoch_at(10, &LOG)
}

/// The sources in the order `settle` asks them: bit i is dirty source i.
const N: usize = 30;

fn table() -> [Unknown; N] {
    [
        Unknown::EpochForeign,
        Unknown::Recorder2,
        Unknown::ExecState,
        Unknown::Config("skip_read_waits"),
        Unknown::Config("rc3_rdexact"),
        Unknown::Config("foreign_gpu_wait"),
        Unknown::Config("gpu_stage_words"),
        Unknown::MapMoved,
        Unknown::HeldPage,
        Unknown::HomeStale,
        Unknown::Busy("homes"),
        Unknown::Busy("homes_snap"),
        Unknown::OpenBatch,
        Unknown::ClosedBatch,
        Unknown::ParkedBatch,
        Unknown::CpwOpen,
        Unknown::OwnInflight { seq: 7 },
        Unknown::QueueInflight { seq: 8 },
        Unknown::Busy("write_log"),
        Unknown::CpDeferred { seq: 9 },
        Unknown::Busy("cp_log"),
        Unknown::RunWrites,
        Unknown::EarlierPart,
        Unknown::NativeWriter,
        Unknown::AfterEpoch { source: "own_batch" },
        Unknown::AfterEpoch { source: "completed" },
        Unknown::AfterEpoch { source: "cp_log" },
        Unknown::AfterEpoch { source: "home_write_back" },
        Unknown::AfterEpoch { source: "held_release" },
        Unknown::AfterEpoch { source: "run_writes" },
    ]
}

/// A type-3 header of `opcode` with `payload` dwords after it.
fn t3(opcode: u32, payload: u32) -> u32 {
    (3 << 30) | (((payload - 1) & 0x3FFF) << 16) | (opcode << 8)
}

/// A plain type-3 packet at `at` with both payload dwords set to zero.
fn pk(at: u64, opcode: u32) -> SpanPacket {
    SpanPacket { at, header: t3(opcode, 3), first: 0, second: 0 }
}

fn bit(i: usize) -> u32 {
    1 << i
}

/// A source with every check clean except those in `dirty`.
#[derive(Clone, Copy)]
struct Fixture {
    dirty: u32,
}

impl Fixture {
    fn on(&self, i: usize) -> bool {
        self.dirty & bit(i) != 0
    }
}

impl SettleSource for Fixture {
    type Epoch = ExecEpoch;
    fn take_epoch(&self) -> ExecEpoch {
        epoch()
    }
    fn facts(&self, e: &ExecEpoch) -> EpochFacts {
        e.facts()
    }
    fn clock(&self) -> (u64, u64) {
        (12, 40)
    }
    fn foreign(&self, _: &ExecEpoch) -> bool {
        self.on(0)
    }
    fn recorder2(&self) -> bool {
        self.on(1)
    }
    fn exec_state(&self) -> bool {
        self.on(2)
    }
    fn config(&self) -> Option<&'static str> {
        (3..=6).find(|&i| self.on(i)).map(|i| CONFIGS[i - 3])
    }
    fn map_moved(&self, _: &ExecEpoch) -> bool {
        self.on(7)
    }
    fn held_page(&self, _: &[GuestRange]) -> bool {
        self.on(8)
    }
    fn home_stale(&self, _: &[GuestRange]) -> Result<bool, &'static str> {
        if self.on(9) {
            Ok(true)
        } else if self.on(10) {
            Err("homes")
        } else if self.on(11) {
            Err("homes_snap")
        } else {
            Ok(false)
        }
    }
    fn open_batch(&self, _: &[GuestRange]) -> bool {
        self.on(12)
    }
    fn closed_batch(&self, _: &[GuestRange]) -> bool {
        self.on(13)
    }
    fn parked_batch(&self, _: &[GuestRange]) -> bool {
        self.on(14)
    }
    fn cpw_open(&self, _: &[GuestRange]) -> bool {
        self.on(15)
    }
    fn own_inflight(&self, _: &[GuestRange]) -> Option<u64> {
        self.on(16).then_some(7)
    }
    fn queue_inflight(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> {
        if self.on(17) {
            Ok(Some(8))
        } else if self.on(18) {
            Err("write_log")
        } else {
            Ok(None)
        }
    }
    fn cp_deferred(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> {
        if self.on(19) {
            Ok(Some(9))
        } else if self.on(20) {
            Err("cp_log")
        } else {
            Ok(None)
        }
    }
    fn run_writes(&self, _: &[GuestRange], _: &[GuestRange]) -> bool {
        self.on(21)
    }
    fn earlier_part(&self, _: &[GuestRange]) -> bool {
        self.on(22)
    }
    fn native_writer(&self) -> bool {
        self.on(23)
    }
    fn moved(&self, which: Moved, _: &ExecEpoch, _: &[GuestRange]) -> Result<bool, &'static str> {
        let i = 24 + SOURCES.iter().position(|s| *s == which.token()).unwrap();
        Ok(self.on(i))
    }
}

fn ask(dirty: u32) -> Settled {
    settle(&Fixture { dirty }, reads(), Span::Point, &epoch())
}

fn expected(dirty: u32) -> Settled {
    let t = table();
    match (0..N).find(|&i| dirty & bit(i) != 0) {
        Some(i) => Settled::Unknown(t[i]),
        None => Settled::Proven(Proof { executor: 7, batch: 3, epoch_done: 10, done: 12, next_seq: 40, map_gen: epoch().map_gen, span_packets: 0 }),
    }
}

// --- the red test for the epoch -------------------------------------------------------------------------

/// A writer model: a sequence over a range. A write log answers `pending` while the sequence is above `done`,
/// and its page mark stays above any earlier epoch's `done` for ever.
struct Model<'a> {
    done: u64,
    writers: &'a [(u64, GuestRange)],
}

impl Model<'_> {
    fn hits(&self, reads: &[GuestRange], above: u64) -> Option<u64> {
        self.writers.iter().filter(|&&(s, (a, n))| s > above && reads.iter().any(|&(b, m)| a < b + m && b < a + n)).map(|&(s, _)| s).max()
    }
}

impl SettleSource for Model<'_> {
    type Epoch = ExecEpoch;
    fn take_epoch(&self) -> ExecEpoch {
        epoch()
    }
    fn facts(&self, e: &ExecEpoch) -> EpochFacts {
        e.facts()
    }
    fn clock(&self) -> (u64, u64) {
        (self.done, self.done + 1)
    }
    fn foreign(&self, _: &ExecEpoch) -> bool {
        false
    }
    fn recorder2(&self) -> bool {
        false
    }
    fn exec_state(&self) -> bool {
        false
    }
    fn config(&self) -> Option<&'static str> {
        None
    }
    fn map_moved(&self, _: &ExecEpoch) -> bool {
        false
    }
    fn held_page(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn home_stale(&self, _: &[GuestRange]) -> Result<bool, &'static str> {
        Ok(false)
    }
    fn open_batch(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn closed_batch(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn parked_batch(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn cpw_open(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn own_inflight(&self, _: &[GuestRange]) -> Option<u64> {
        None
    }
    fn queue_inflight(&self, r: &[GuestRange]) -> Result<Option<u64>, &'static str> {
        Ok(self.hits(r, self.done))
    }
    fn cp_deferred(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> {
        Ok(None)
    }
    fn run_writes(&self, _: &[GuestRange], _: &[GuestRange]) -> bool {
        false
    }
    fn earlier_part(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn native_writer(&self) -> bool {
        false
    }
    fn moved(&self, which: Moved, e: &ExecEpoch, r: &[GuestRange]) -> Result<bool, &'static str> {
        Ok(which == Moved::Completed && self.hits(r, e.done).is_some())
    }
}

#[test]
fn settle_rejects_a_write_completed_between_read_and_query() {
    // The epoch: done = 10. Writer 11 over the range is pending, the caller reads, the writer completes
    // (done = 11, no pending entry), then the query.
    let e = epoch();
    assert_eq!(e.done, 10);
    let writers = [(11, (0x1020, 8))];
    let pending = Model { done: 10, writers: &writers };
    assert_eq!(settle(&pending, reads(), Span::Point, &e), Settled::Unknown(Unknown::QueueInflight { seq: 11 }));
    let completed = Model { done: 11, writers: &writers };
    assert_eq!(completed.queue_inflight(&FULL), Ok(None), "no pending entry is left");
    assert_eq!(settle(&completed, reads(), Span::Point, &e), Settled::Unknown(Unknown::AfterEpoch { source: "completed" }));
}

#[test]
fn settle_accepts_a_write_completed_before_the_epoch() {
    // The twin: the same writer completed before the epoch (done = 11 then).
    let mut e = epoch();
    e.done = 11;
    let writers = [(11, (0x1020, 8))];
    let src = Model { done: 11, writers: &writers };
    assert!(matches!(settle(&src, reads(), Span::Point, &e), Settled::Proven(Proof { epoch_done: 11, done: 11, .. })));
}

// --- one test per cause --------------------------------------------------------------------------------

macro_rules! cause {
    ($name:ident, $i:expr) => {
        #[test]
        fn $name() {
            assert_eq!(ask(bit($i)), Settled::Unknown(table()[$i]), "{:?}", table()[$i]);
        }
    };
}

cause!(settle_refuses_epoch_foreign, 0);
cause!(settle_refuses_recorder2, 1);
cause!(settle_refuses_exec_state, 2);
cause!(settle_refuses_config_skip_read_waits, 3);
cause!(settle_refuses_config_rc3_rdexact, 4);
cause!(settle_refuses_config_foreign_gpu_wait, 5);
cause!(settle_refuses_config_gpu_stage_words, 6);
cause!(settle_refuses_map_moved, 7);
cause!(settle_refuses_held_page, 8);
cause!(settle_refuses_home_stale, 9);
cause!(settle_refuses_busy_homes, 10);
cause!(settle_refuses_busy_homes_snap, 11);
cause!(settle_refuses_open_batch, 12);
cause!(settle_refuses_closed_batch, 13);
cause!(settle_refuses_parked_batch, 14);
cause!(settle_refuses_cpw_open, 15);
cause!(settle_refuses_own_inflight, 16);
cause!(settle_refuses_queue_inflight, 17);
cause!(settle_refuses_busy_write_log, 18);
cause!(settle_refuses_cp_deferred, 19);
cause!(settle_refuses_busy_cp_log, 20);
cause!(settle_refuses_run_writes, 21);
cause!(settle_refuses_earlier_part, 22);
cause!(settle_refuses_native_writer, 23);
cause!(settle_refuses_after_epoch_own_batch, 24);
cause!(settle_refuses_after_epoch_completed, 25);
cause!(settle_refuses_after_epoch_cp_log, 26);
cause!(settle_refuses_after_epoch_home_write_back, 27);
cause!(settle_refuses_after_epoch_held_release, 28);
cause!(settle_refuses_after_epoch_run_writes, 29);

#[test]
fn settle_all_clean_is_proven_with_the_fixtures_fields() {
    let e = epoch();
    assert_eq!(ask(0), Settled::Proven(Proof { executor: 7, batch: 3, epoch_done: 10, done: 12, next_seq: 40, map_gen: e.map_gen, span_packets: 0 }));
    let span = [context_control(0x1ff0, SHADOW_DISABLE), pk(0x2000, op::SET_SH_REG), pk(0x2010, op::DRAW_INDEX_INDIRECT), pk(0x2020, op::NOP)];
    let got = settle(&Fixture { dirty: 0 }, reads(), Span::Packets { packets: &span, members: &[0x2010] }, &e);
    assert!(matches!(got, Settled::Proven(Proof { span_packets: 4, .. })), "{got:?}");
}

#[test]
fn settle_two_dirty_sources_give_the_earlier_name() {
    for i in 0..N {
        for j in i + 1..N {
            assert_eq!(ask(bit(i) | bit(j)), Settled::Unknown(table()[i]), "{:?} before {:?}", table()[i], table()[j]);
        }
    }
}

#[test]
fn settle_never_defaults_to_proven() {
    // Every single source and every pair, then seeded random masks: Proven if and only if all are clean.
    for i in 0..N {
        assert!(matches!(ask(bit(i)), Settled::Unknown(_)), "{:?}", table()[i]);
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut proven = 0;
    for _ in 0..100_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // Dense masks hit an early source at once; sparse ones reach the late sources and Proven.
        let dense = (state as u32) & ((state >> 16) as u32) & ((state >> 32) as u32);
        let mask = (if state >> 60 & 1 == 0 { dense } else { dense & (dense >> 3) }) & ((1 << N) - 1);
        let got = ask(mask);
        assert_eq!(got, expected(mask), "mask {mask:#x}");
        proven += matches!(got, Settled::Proven(_)) as u32;
    }
    assert!(proven > 100, "the random masks reach Proven {proven} times");
}

#[test]
fn unknown_names_are_stable_and_listed() {
    let mut seen = std::collections::HashSet::new();
    let mut all: Vec<Unknown> = table().to_vec();
    all.extend([Unknown::Range, Unknown::SpanUnread, Unknown::InSpanWriter { at: 0x10, opcode: op::WRITE_DATA }]);
    all.extend([
        Unknown::OwnAbsent { at: 1 },
        Unknown::OwnDuplicate { at: 2 },
        Unknown::OwnShape { at: 3, opcode: 4 },
        Unknown::OwnStreamout { at: 5 },
        Unknown::OwnStages { at: 6 },
        Unknown::OwnFillOverlap { at: 7 },
        Unknown::OwnFillUnproven { at: 8 },
    ]);
    for u in &all {
        assert!(Unknown::ALL.contains(&u.name()), "{u:?} {}", u.name());
        assert!(seen.insert(u.name()), "{u:?} repeats {}", u.name());
        assert_eq!(Unknown::ALL[u.slot()], u.name());
    }
    assert_eq!(Unknown::AfterEpoch { source: "cp_log" }.name(), "after_epoch_cp_log");
    let mut names: Vec<&str> = Unknown::ALL.to_vec();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), Unknown::ALL.len(), "every listed name is distinct");
}

// --- the range, forward narrowing (rule F) -----------------------------------------------------------------

#[test]
fn settle_range_check_refuses_uncovered_words_outside_full() {
    let e = epoch();
    let src = Fixture { dirty: 0 };
    let ask_with = |full: &[GuestRange], uncovered: &[GuestRange]| settle(&src, Reads { full, uncovered }, Span::Point, &e);
    let is_range = |s: Settled| s == Settled::Unknown(Unknown::Range);
    assert!(is_range(ask_with(&[(0x1000, 0x40)], &[(0x2000, 4)])));
    assert!(is_range(ask_with(&[(0x1000, 0x40)], &[(0x1030, 0x20)])), "pokes out of the end");
    assert!(is_range(ask_with(&[(u64::MAX - 3, 8)], &[])), "a range past 2^64");
    assert!(is_range(ask_with(&[], &[(0x1000, 4)])));
    // Inside, narrowed, empty, and spanning two abutting full ranges are not Range.
    assert!(!is_range(ask_with(&[(0x1000, 0x40)], &[(0x1010, 4)])));
    assert!(!is_range(ask_with(&[(0x1000, 0x40)], &[])));
    assert!(!is_range(ask_with(&[(0x1000, 0x40), (0x1040, 0x40)], &[(0x1030, 0x20)])));
}

// --- the span ----------------------------------------------------------------------------------------------

#[test]
fn span_class_clean_is_only_the_allowlist() {
    let clean = [op::SET_CONTEXT_REG, op::SET_SH_REG, op::SET_UCONFIG_REG, op::NOP, op::CONTEXT_CONTROL, op::DRAW_INDEX_INDIRECT];
    let disable = context_control(0x10, 0x8000_0000);
    let at = 0x20;
    for opcode in 0..=0xFFu32 {
        let packets = [disable, pk(at, opcode)];
        for members in [&[at][..], &[]] {
            let proven = clean.contains(&opcode) && (opcode != op::DRAW_INDEX_INDIRECT || !members.is_empty());
            let got = settle_span(&packets, members);
            if proven {
                assert!(matches!(got, Settled::Proven(_)), "opcode {opcode:#x}: {got:?}");
            } else {
                assert_eq!(got, Settled::Unknown(Unknown::InSpanWriter { at, opcode }), "opcode {opcode:#x}");
            }
        }
    }
    // Bit 1 selects compute shaders without predicating the packet.
    let compute = SpanPacket { header: t3(op::SET_SH_REG, 2) | 2, ..pk(at, op::SET_SH_REG) };
    assert!(matches!(settle_span(&[disable, compute], &[]), Settled::Proven(_)));
}

#[test]
fn settle_refuses_a_span_writer_at_its_packet() {
    let e = epoch();
    let src = Fixture { dirty: 0 };
    for opcode in [op::WRITE_DATA, op::WAIT_REG_MEM, op::DISPATCH_DIRECT, op::INDIRECT_BUFFER, op::RELEASE_MEM, op::DMA_DATA, op::COND_EXEC, 0xFE] {
        let span = [context_control(0x2ff0, SHADOW_DISABLE), pk(0x3000, op::SET_SH_REG), pk(0x3010, op::DRAW_INDEX_INDIRECT), pk(0x3020, opcode), pk(0x3030, op::NOP)];
        let got = settle(&src, reads(), Span::Packets { packets: &span, members: &[0x3010] }, &e);
        assert_eq!(got, Settled::Unknown(Unknown::InSpanWriter { at: 0x3020, opcode }), "{opcode:#x}");
    }
    assert_eq!(settle(&src, reads(), Span::Unread, &e), Settled::Unknown(Unknown::SpanUnread));
    // The walk comes after the executor checks and before the writer checks.
    let span = [pk(0x3000, op::WRITE_DATA)];
    let span = Span::Packets { packets: &span, members: &[] };
    assert_eq!(settle(&Fixture { dirty: bit(7) }, reads(), span, &e), Settled::Unknown(Unknown::MapMoved));
    assert_eq!(settle(&Fixture { dirty: bit(8) }, reads(), span, &e), Settled::Unknown(Unknown::InSpanWriter { at: 0x3000, opcode: op::WRITE_DATA }));
    assert_eq!(settle(&Fixture { dirty: bit(8) }, reads(), Span::Unread, &e), Settled::Unknown(Unknown::SpanUnread));
}

const SHADOWING_REPORT: u32 = 0x800;
const SET_OPCODES: [u32; 3] = [op::SET_CONTEXT_REG, op::SET_SH_REG, op::SET_UCONFIG_REG];

fn context_control(at: u64, second: u32) -> SpanPacket {
    SpanPacket { second, ..pk(at, op::CONTEXT_CONTROL) }
}

fn settle_span(packets: &[SpanPacket], members: &[u64]) -> Settled {
    settle(&Fixture { dirty: 0 }, reads(), Span::Packets { packets, members }, &epoch())
}

#[test]
fn rres293_shadowing_refuses_all_bare_sets() {
    for opcode in SET_OPCODES {
        let at = 0x3010;
        assert_eq!(
            settle_span(&[pk(at, opcode)], &[]),
            Settled::Unknown(Unknown::InSpanWriter { at, opcode: SHADOWING_REPORT | opcode }),
        );
    }
}

#[test]
fn rres293_shadowing_accepts_all_sets_after_disable() {
    for opcode in SET_OPCODES {
        let packets = [context_control(0x3000, 0x8000_0000), pk(0x3010, opcode)];
        let got = settle_span(&packets, &[]);
        assert!(matches!(got, Settled::Proven(Proof { span_packets: 2, .. })), "{got:?}");
    }
}

#[test]
fn rres293_shadowing_zero_control_preserves_state() {
    let at = 0x3020;
    let noop = context_control(0x3010, 0);
    for opcode in SET_OPCODES {
        let set = pk(at, opcode);
        assert_eq!(
            settle_span(&[noop, set], &[]),
            Settled::Unknown(Unknown::InSpanWriter { at, opcode: SHADOWING_REPORT | opcode }),
        );
        let got = settle_span(&[context_control(0x3000, 0x8000_0000), noop, set], &[]);
        assert!(matches!(got, Settled::Proven(Proof { span_packets: 3, .. })), "{got:?}");
    }
}

#[test]
fn rres293_shadowing_refuses_other_control_values() {
    let at = 0x3010;
    for second in [1 << 1, 0x8000_0002, 0x8000_0004] {
        let packets = [context_control(0x3000, 0x8000_0000), context_control(at, second)];
        assert_eq!(
            settle_span(&packets, &[]),
            Settled::Unknown(Unknown::InSpanWriter { at, opcode: SHADOWING_REPORT | op::CONTEXT_CONTROL }),
        );
    }
}

#[test]
fn rres293_shadowing_refuses_short_context_control() {
    let (at, opcode) = (0x3000, op::CONTEXT_CONTROL);
    let short = SpanPacket { header: t3(opcode, 1), ..pk(at, opcode) };
    assert_eq!(settle_span(&[short], &[]), Settled::Unknown(Unknown::InSpanWriter { at, opcode }));
}

#[test]
fn rres293_shadowing_refuses_maximum_encoded_count() {
    let (at, opcode) = (0x3000, op::NOP);
    let malformed = SpanPacket { header: t3(opcode, 0x4000), ..pk(at, opcode) };
    assert_eq!(settle_span(&[malformed], &[]), Settled::Unknown(Unknown::InSpanWriter { at, opcode }));
}

#[test]
fn rres293_shadowing_refuses_unordered_or_duplicate_addresses() {
    for at in [0x3000, 0x3010] {
        let packets = [context_control(0x3010, 0x8000_0000), pk(at, op::SET_CONTEXT_REG)];
        assert_eq!(settle_span(&packets, &[]), Settled::Unknown(Unknown::SpanUnread));
    }
    let packets = [pk(0x3010, op::WRITE_DATA), pk(0x3000, op::NOP)];
    assert_eq!(settle_span(&packets, &[]), Settled::Unknown(Unknown::SpanUnread));
}

/// RRES.29.2 (1): a draw that is not a listed member is a writer, wherever it sits in the span.
#[test]
fn settle_refuses_a_draw_that_is_not_a_member() {
    let e = epoch();
    let src = Fixture { dirty: 0 };
    let span = [context_control(0x2ff0, SHADOW_DISABLE), pk(0x3000, op::SET_SH_REG), pk(0x3010, op::DRAW_INDEX_INDIRECT), pk(0x3020, op::DRAW_INDEX_INDIRECT), pk(0x3030, op::NOP)];
    let got = settle(&src, reads(), Span::Packets { packets: &span, members: &[0x3010] }, &e);
    assert_eq!(got, Settled::Unknown(Unknown::InSpanWriter { at: 0x3020, opcode: op::DRAW_INDEX_INDIRECT }));
    // The first draw is a non-member when the list names another position; with no members, any draw refuses.
    let got = settle(&src, reads(), Span::Packets { packets: &span, members: &[0x3020] }, &e);
    assert_eq!(got, Settled::Unknown(Unknown::InSpanWriter { at: 0x3010, opcode: op::DRAW_INDEX_INDIRECT }));
    let got = settle(&src, reads(), Span::Packets { packets: &span, members: &[] }, &e);
    assert_eq!(got, Settled::Unknown(Unknown::InSpanWriter { at: 0x3010, opcode: op::DRAW_INDEX_INDIRECT }));
    // Every listed member: Proven. Another draw opcode is never a member.
    let got = settle(&src, reads(), Span::Packets { packets: &span, members: &[0x3010, 0x3020] }, &e);
    assert!(matches!(got, Settled::Proven(Proof { span_packets: 5, .. })), "{got:?}");
    let multi = [SpanPacket { at: 0x3010, header: t3(op::DRAW_INDEX_INDIRECT_MULTI, 9), first: 0, second: 0 }];
    let got = settle(&src, reads(), Span::Packets { packets: &multi, members: &[0x3010] }, &e);
    assert_eq!(got, Settled::Unknown(Unknown::InSpanWriter { at: 0x3010, opcode: op::DRAW_INDEX_INDIRECT_MULTI }));
}

/// A `Packets` span with no packet lists nothing (a part with a member has at least its own draw): refused, never
/// passed. A point read says so with `Span::Point`.
#[test]
fn settle_refuses_an_empty_packet_list() {
    let e = epoch();
    let src = Fixture { dirty: 0 };
    assert_eq!(settle(&src, reads(), Span::Packets { packets: &[], members: &[] }, &e), Settled::Unknown(Unknown::SpanUnread));
    assert_eq!(settle(&src, reads(), Span::Packets { packets: &[], members: &[0x3010] }, &e), Settled::Unknown(Unknown::SpanUnread));
    assert!(matches!(settle(&src, reads(), Span::Point, &e), Settled::Proven(_)));
}

/// RRES.29.2 (2): a private NOP is refused from its own payload, with no label from the caller.
#[test]
fn settle_refuses_a_ds_magic_nop_without_a_label() {
    let e = epoch();
    let src = Fixture { dirty: 0 };
    let private = SpanPacket { at: 0x3010, header: t3(op::NOP, 3), first: DS_MAGIC, second: 0 };
    let span = [context_control(0x2ff0, SHADOW_DISABLE), pk(0x3000, op::SET_SH_REG), private, pk(0x3020, op::NOP)];
    let got = settle(&src, reads(), Span::Packets { packets: &span, members: &[] }, &e);
    assert_eq!(got, Settled::Unknown(Unknown::InSpanWriter { at: 0x3010, opcode: REPORT_PRIVATE_NOP }));
    // The same NOP with an ordinary first dword is a plain NOP.
    let plain = [SpanPacket { first: DS_MAGIC ^ 1, ..private }];
    let got = settle(&src, reads(), Span::Packets { packets: &plain, members: &[] }, &e);
    assert!(matches!(got, Settled::Proven(_)), "{got:?}");
}

/// RRES.29.2 (2): a packet that is not type 3, or is predicated, is refused whatever its opcode.
#[test]
fn settle_refuses_predicated_and_non_type3_packets() {
    let e = epoch();
    let src = Fixture { dirty: 0 };
    let ask = |p: SpanPacket| settle(&src, reads(), Span::Packets { packets: &[p], members: &[0x3000] }, &e);
    for (opcode, name) in [(op::SET_SH_REG, "set"), (op::NOP, "nop"), (op::DRAW_INDEX_INDIRECT, "member draw")] {
        let predicated = SpanPacket { at: 0x3000, header: t3(opcode, 2) | 1, first: 0, second: 0 };
        assert_eq!(ask(predicated), Settled::Unknown(Unknown::InSpanWriter { at: 0x3000, opcode: REPORT_PREDICATED | opcode }), "predicated {name}");
    }
    for ty in [0u32, 1, 2] {
        // The opcode field of a non-type-3 header is not an opcode: a header shaped like a clean one is still refused.
        let header = (ty << 30) | (op::NOP << 8);
        assert_eq!(ask(SpanPacket { at: 0x3000, header, first: 0, second: 0 }), Settled::Unknown(Unknown::InSpanWriter { at: 0x3000, opcode: REPORT_NOT_TYPE3 | ty }), "type {ty}");
    }
    assert!(matches!(ask(pk(0x3000, op::DRAW_INDEX_INDIRECT)), Settled::Proven(_)), "the unpredicated member draw is clean");
}

// --- the epoch ----------------------------------------------------------------------------------------------

#[test]
fn settle_epoch_allocates_nothing_and_takes_no_lock() {
    use std::sync::mpsc;
    use std::time::Duration;
    static MARKS: SpanMarks = SpanMarks::new();
    static LOG: RangeLog = RangeLog::new(&MARKS);
    let own = OwnFacts { executor: 1, batch: 2, last_seq: 3, own_gen: 4, ev: 0, run_writes: 0 };
    let (held, release) = (mpsc::channel::<()>(), mpsc::channel::<()>());
    let holder = std::thread::spawn(move || {
        let _w = LOG.log.write();
        held.0.send(()).unwrap();
        let _ = release.1.recv_timeout(Duration::from_secs(5));
    });
    held.1.recv_timeout(Duration::from_secs(5)).unwrap();
    let (epoch, allocations) = count_allocations(|| ExecEpoch::take_with(own, &LOG));
    release.0.send(()).unwrap();
    holder.join().unwrap();
    assert_eq!(allocations, 0);
    assert_eq!((epoch.executor, epoch.batch, epoch.last_seq, epoch.own_gen), (1, 2, 3, 4));
}

#[test]
fn settle_cp_log_note_under_an_old_sequence_after_the_epoch_is_refused() {
    static MARKS: SpanMarks = SpanMarks::new();
    static LOG: RangeLog = RangeLog::new(&MARKS);
    let read = [(0x40000u64, 4u64)];
    let e = ExecEpoch::take_with(OwnFacts { executor: 1, batch: 1, last_seq: 1, own_gen: 1, ev: 0, run_writes: 0 }, &LOG);
    assert!(!cp_log_moved(&LOG, &e, &read));
    // Noted under the previous batch's sequence: no page mark above `epoch.done`.
    LOG.note(0, read[0]);
    assert!(!completed_since(&LOG, e.done, &read), "the mark is not above the epoch's done");
    assert!(cp_log_moved(&LOG, &e, &read), "the region's counter moved");
    // Another region is untouched; an epoch taken after the note is clean.
    assert!(!cp_log_moved(&LOG, &e, &[(0x40000 + (64 << 20), 4)]));
    let later = ExecEpoch::take_with(OwnFacts { executor: 1, batch: 1, last_seq: 1, own_gen: 1, ev: 0, run_writes: 0 }, &LOG);
    assert!(!cp_log_moved(&LOG, &later, &read));
    // A note in progress (odd counter) refuses, even when the epoch saw the same value.
    let mut mask = [0u64; NOTE_REGIONS / 64];
    region_mask(read[0].0, read[0].1, &mut mask);
    LOG.bump_regions(&mask);
    let during = ExecEpoch::take_with(OwnFacts { executor: 1, batch: 1, last_seq: 1, own_gen: 1, ev: 0, run_writes: 0 }, &LOG);
    assert!(cp_log_moved(&LOG, &during, &read), "odd counter");
    LOG.bump_regions(&mask);
    assert!(cp_log_moved(&LOG, &during, &read), "the note ended after the epoch");
}

#[test]
fn settle_completed_compares_page_marks_with_the_epochs_done() {
    static MARKS: SpanMarks = SpanMarks::new();
    static LOG: RangeLog = RangeLog::new(&MARKS);
    let read = [(0x80000u64, 4u64)];
    LOG.note(11, read[0]);
    assert!(completed_since(&LOG, 10, &read), "a writer above the epoch's done");
    assert!(!completed_since(&LOG, 11, &read), "completed before the epoch");
    assert!(!completed_since(&LOG, 10, &[(0x90000, 4)]), "another page");
}

// --- HeldRelease -------------------------------------------------------------------------------------------

/// RRES.29.2 (5): the front end 4 release generation is compared alone; `c4_on` is not part of the read.
#[test]
fn held_release_compares_the_gen_alone_with_c4_off() {
    use crate::gpu::fe2;
    assert!(!fe2::c4_on(), "this test needs front end 4 off");
    static MARKS: SpanMarks = SpanMarks::new();
    static LOG: RangeLog = RangeLog::new(&MARKS);
    let own = OwnFacts { executor: 1, batch: 1, last_seq: 1, own_gen: 1, ev: 0, run_writes: 0 };
    let e = ExecEpoch::take_with(own, &LOG);
    assert!(!held_release_moved(&e), "nothing released since the epoch");
    fe2::C4_RELEASE_GEN.fetch_add(1, Ordering::AcqRel);
    assert!(held_release_moved(&e), "a release after the epoch is seen with C4 off");
    assert!(!held_release_moved(&ExecEpoch::take_with(own, &LOG)), "an epoch taken after it is clean");
}

// --- the seam ------------------------------------------------------------------------------------------------

/// A native-shaped source: its epoch is a clock tick, not the old core's `ExecEpoch`.
struct Tick(u64);

struct TickSource {
    now: std::cell::Cell<u64>,
}

impl SettleSource for TickSource {
    type Epoch = Tick;
    fn take_epoch(&self) -> Tick {
        Tick(self.now.get())
    }
    fn facts(&self, e: &Tick) -> EpochFacts {
        EpochFacts { executor: 4, batch: 9, done: e.0, map_gen: 3 }
    }
    fn clock(&self) -> (u64, u64) {
        (self.now.get(), self.now.get() + 1)
    }
    fn foreign(&self, _: &Tick) -> bool {
        false
    }
    fn recorder2(&self) -> bool {
        false
    }
    fn exec_state(&self) -> bool {
        false
    }
    fn config(&self) -> Option<&'static str> {
        None
    }
    fn map_moved(&self, _: &Tick) -> bool {
        false
    }
    fn held_page(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn home_stale(&self, _: &[GuestRange]) -> Result<bool, &'static str> {
        Ok(false)
    }
    fn open_batch(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn closed_batch(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn parked_batch(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn cpw_open(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn own_inflight(&self, _: &[GuestRange]) -> Option<u64> {
        None
    }
    fn queue_inflight(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> {
        Ok(None)
    }
    fn cp_deferred(&self, _: &[GuestRange]) -> Result<Option<u64>, &'static str> {
        Ok(None)
    }
    fn run_writes(&self, _: &[GuestRange], _: &[GuestRange]) -> bool {
        false
    }
    fn earlier_part(&self, _: &[GuestRange]) -> bool {
        false
    }
    fn native_writer(&self) -> bool {
        false
    }
    fn moved(&self, which: Moved, e: &Tick, _: &[GuestRange]) -> Result<bool, &'static str> {
        Ok(which == Moved::Completed && self.now.get() != e.0)
    }
}

/// RRES.29.2 (4): the pure rule and the epoch entry run over a source whose `Epoch` is not the old core's.
#[test]
fn settle_is_driven_by_a_source_with_its_own_epoch_type() {
    let src = TickSource { now: std::cell::Cell::new(5) };
    let epoch: Tick = settle_epoch(&src);
    let got = settle(&src, reads(), Span::Point, &epoch);
    assert_eq!(got, Settled::Proven(Proof { executor: 4, batch: 9, epoch_done: 5, done: 5, next_seq: 6, map_gen: 3, span_packets: 0 }));
    src.now.set(6);
    assert_eq!(settle(&src, reads(), Span::Point, &epoch), Settled::Unknown(Unknown::AfterEpoch { source: "completed" }));
}

// --- the rules ---------------------------------------------------------------------------------------------

#[test]
fn rule_r_checks_run_writes_on_the_full_ranges() {
    let full = [(0x100u64, 8u64)];
    let covered_only = [(0x100u64, 4u64)];
    let uncovered = [(0x104u64, 4u64)];
    // A run write over a covered word only: refused.
    assert!(run_writes_refuse(&covered_only, |_| false, &full, &uncovered));
    // A run write elsewhere: not.
    assert!(!run_writes_refuse(&[(0x200, 8)], |_| false, &full, &uncovered));
    assert!(!run_writes_refuse(&[], |_| false, &full, &uncovered));
    // The held run's writes are checked on the uncovered words.
    let mut asked = Vec::new();
    assert!(run_writes_refuse(&[], |u| { asked = u.to_vec(); true }, &full, &uncovered));
    assert_eq!(asked, uncovered);
}

#[test]
fn rule_e_earlier_parts() {
    let known = |p: usize| [Some(false), Some(false), Some(false)][p];
    // Not a worker: no earlier part.
    assert!(!earlier_part_refuses(false, None, |_| None));
    // A worker with no run across events, or not yet past its first event: refused.
    assert!(earlier_part_refuses(true, None, known));
    assert!(earlier_part_refuses(true, Some((false, 3)), known));
    // A part not known (None): refused.
    assert!(earlier_part_refuses(true, Some((true, 3)), |p| if p == 1 { None } else { Some(false) }));
    // A part that overlaps: refused.
    assert!(earlier_part_refuses(true, Some((true, 3)), |p| Some(p == 2)));
    // All known and disjoint: not.
    assert!(!earlier_part_refuses(true, Some((true, 3)), known));
}

#[test]
fn rule_h_homes_never_refresh_wait_or_allocate() {
    use crate::gpu::homes::stale_try_in;
    use std::cell::RefCell;
    use std::sync::mpsc;
    use std::time::Duration;
    let read = [(0x5000u64, 16u64)];
    let fresh = RefCell::new((4u64, vec![(0x5000u64, 0x1000u64)], Vec::new()));
    let homes = parking_lot::Mutex::new(vec![(0x5000u64, 0x1000u64)]);
    let hit = |h: &Vec<(u64, u64)>| h.iter().any(|&(a, n)| a < read[0].0 + read[0].1 && read[0].0 < a + n);
    // Not any home at all: clean without a look.
    assert_eq!(stale_try_in(false, 4, &fresh, &homes, &read, hit), Ok(false));
    // A fresh snapshot over the read and a stale part: the answer.
    assert_eq!(count_allocations(|| stale_try_in(true, 4, &fresh, &homes, &read, hit)), (Ok(true), 0));
    // A snapshot of an older generation is not refreshed: busy, and nothing allocated.
    assert_eq!(count_allocations(|| stale_try_in(true, 5, &fresh, &homes, &read, hit)), (Err("homes_snap"), 0));
    assert_eq!(fresh.borrow().0, 4, "the snapshot was left alone");
    // No home over the read in the snapshot: clean without the lock.
    assert_eq!(stale_try_in(true, 4, &fresh, &homes, &[(0x9000, 4)], hit), Ok(false));
    // The ranges-only question (`overlaps_try`) shares the snapshot rule.
    use crate::gpu::homes::overlaps_try_in;
    assert_eq!(count_allocations(|| overlaps_try_in(true, 4, &fresh, &read)), (Ok(true), 0));
    assert_eq!(overlaps_try_in(true, 4, &fresh, &[(0x9000, 4)]), Ok(false));
    assert_eq!(overlaps_try_in(false, 4, &fresh, &read), Ok(false));
    assert_eq!(count_allocations(|| overlaps_try_in(true, 5, &fresh, &read)), (Err("homes_snap"), 0));
    // The lock held elsewhere: busy.
    let homes = std::sync::Arc::new(homes);
    let (held, release) = (mpsc::channel::<()>(), mpsc::channel::<()>());
    let other = homes.clone();
    let holder = std::thread::spawn(move || {
        let _g = other.lock();
        held.0.send(()).unwrap();
        let _ = release.1.recv_timeout(Duration::from_secs(5));
    });
    held.1.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(count_allocations(|| stale_try_in(true, 4, &fresh, &homes, &read, hit)), (Err("homes"), 0));
    release.0.send(()).unwrap();
    holder.join().unwrap();
}

#[test]
fn rule_h_front_end_4_on_with_no_held_map_is_held() {
    use crate::gpu::fe2::c4_held_verdict;
    assert!(c4_held_verdict(true, false, || false), "on, no map: unknown, never 'not held'");
    assert!(c4_held_verdict(true, true, || true));
    assert!(!c4_held_verdict(true, true, || false));
    assert!(!c4_held_verdict(false, false, || true), "off: nothing is held");
}

// --- the write logs ---------------------------------------------------------------------------------------

#[test]
fn write_log_lookups_name_a_busy_lock_a_pending_note_and_a_completed_one() {
    use std::sync::mpsc;
    use std::time::Duration;
    static MARKS: SpanMarks = SpanMarks::new();
    static LOG: RangeLog = RangeLog::new(&MARKS);
    let read = [(0x40000u64, 4u64)];
    let pending = done_seq() + 1;
    assert_eq!(log_latest(&LOG, "write_log", &read), Ok(None));
    // One completed before the epoch (its sequence is not above `done`): nothing pending.
    LOG.note(done_seq(), (0x40000, 4));
    assert_eq!(log_latest(&LOG, "write_log", &read), Ok(None));
    LOG.note(pending, (0x41000, 4));
    assert_eq!(log_latest(&LOG, "write_log", &[(0x41000, 4)]), Ok(Some(pending)));
    let (held, release) = (mpsc::channel::<()>(), mpsc::channel::<()>());
    let holder = std::thread::spawn(move || {
        let _w = LOG.log.write();
        held.0.send(()).unwrap();
        let _ = release.1.recv_timeout(Duration::from_secs(5));
    });
    held.1.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(count_allocations(|| log_latest(&LOG, "write_log", &[(0x41000, 4)])), (Err("write_log"), 0));
    assert_eq!(log_latest(&LOG, "write_log", &[(0x50000, 4)]), Ok(None), "an untouched page needs no lock");
    release.0.send(()).unwrap();
    holder.join().unwrap();
}

// --- check mode ----------------------------------------------------------------------------------------------

fn proof(next_seq: u64) -> Proof {
    Proof { executor: 7, batch: 3, epoch_done: 10, done: 12, next_seq, map_gen: 0, span_packets: 0 }
}

#[test]
fn check_mode_counts_a_change_with_no_later_writer_as_missed() {
    let mut ring = Ring::new();
    assert!(ring.note(&FULL, proof(20), 0xAAAA, 5));
    assert!(ring.note(&FULL, proof(30), 0xBBBB, 5));
    // Done is below the first entry's mark: nothing is rehashed.
    ring.complete(18, |_, _| panic!("too early"), |_, _| panic!("too early"));
    assert_eq!((ring.checked, ring.missed, ring.ambiguous), (0, 0, 0));
    // Done reaches next_seq - 1 of the first: it is rehashed; the hash changed; no writer at or above
    // its next_seq is noted over its ranges: missed.
    ring.complete(19, |_, _| Some((0xCCCC, 5)), |_, _| false);
    assert_eq!((ring.proven, ring.checked, ring.missed, ring.ambiguous, ring.dropped), (2, 1, 1, 0, 0));
    // The second: the same hash is a pass.
    ring.complete(40, |_, _| Some((0xBBBB, 5)), |_, _| false);
    assert_eq!((ring.checked, ring.missed, ring.ambiguous), (2, 1, 0));
    assert_eq!(ring.live(), 0, "entries leave the ring once checked");
}

#[test]
fn check_mode_counts_a_change_with_a_later_writer_as_ambiguous() {
    let mut ring = Ring::new();
    assert!(ring.note(&FULL, proof(20), 0xAAAA, 5));
    ring.complete(19, |_, _| Some((0xCCCC, 5)), |_, next| next == 20);
    assert_eq!((ring.checked, ring.missed, ring.ambiguous), (1, 0, 1));
    // Unreadable words are dropped, not checked.
    assert!(ring.note(&FULL, proof(27), 0xAAAA, 5));
    ring.complete(26, |_, _| None, |_, _| false);
    assert_eq!((ring.checked, ring.missed, ring.ambiguous, ring.dropped), (1, 0, 1, 1));
}

/// RRES.29.2 (3): the word generation also moves for CPU-performed CP writes and mapping changes
/// (`fe2::invalidate`), and nothing separates a proven CPU take from them. So a generation change with no later
/// writer is `missed`, never `ambiguous`.
#[test]
fn check_mode_counts_a_word_gen_change_as_missed() {
    let mut ring = Ring::new();
    assert!(ring.note(&FULL, proof(25), 0xAAAA, 5));
    ring.complete(24, |_, _| Some((0xCCCC, 6)), |_, _| false);
    assert_eq!((ring.checked, ring.missed, ring.ambiguous), (1, 1, 0));
    // A later writer noted over the ranges still explains the change (the proof's own batches are not the cause).
    assert!(ring.note(&FULL, proof(30), 0xAAAA, 5));
    ring.complete(29, |_, _| Some((0xCCCC, 6)), |_, next| next == 30);
    assert_eq!((ring.checked, ring.missed, ring.ambiguous), (2, 1, 1));
}

#[test]
fn check_mode_ring_is_fixed_and_off_means_untouched() {
    let mut ring = Ring::new();
    for i in 0..RING {
        assert!(ring.note(&FULL, proof(100 + i as u64), i as u64, 0), "{i}");
    }
    assert!(!ring.note(&FULL, proof(999), 1, 0), "full: dropped");
    assert_eq!((ring.proven, ring.dropped, ring.live()), (RING as u64 + 1, 1, RING));
    let many = [(0x1000u64, 8u64); MAX_RANGES + 1];
    let mut fresh = Ring::new();
    assert!(!fresh.note(&many, proof(1), 0, 0), "too many ranges: dropped");
    assert_eq!(fresh.dropped, 1);
    // Off: the entry points leave the ring alone.
    let mut off = Ring::new();
    off.note_if(false, &FULL, proof(1), || panic!("hashed while off"), || panic!("generations read while off"));
    assert_eq!((off.proven, off.live(), off.dropped), (0, 0, 0));
    off.note_if(true, &FULL, proof(1), || Some(1), || Some(2));
    assert_eq!((off.proven, off.live()), (1, 1));
}

/// Review fix: a span with a gap between two listed packets, or a member that is not listed, is not a listed span.
#[test]
fn settle_refuses_a_span_with_a_gap_or_an_unlisted_member() {
    let e = epoch();
    let src = Fixture { dirty: 0 };
    let whole = [context_control(0x2ff0, SHADOW_DISABLE), pk(0x3000, op::SET_SH_REG), pk(0x3010, op::DRAW_INDEX_INDIRECT)];
    assert!(matches!(settle(&src, reads(), Span::Packets { packets: &whole, members: &[0x3010] }, &e), Settled::Proven(_)));
    let gap = [context_control(0x2ff0, SHADOW_DISABLE), pk(0x3000, op::SET_SH_REG), pk(0x3020, op::DRAW_INDEX_INDIRECT)];
    assert_eq!(settle(&src, reads(), Span::Packets { packets: &gap, members: &[0x3020] }, &e), Settled::Unknown(Unknown::SpanUnread));
    assert_eq!(settle(&src, reads(), Span::Packets { packets: &whole, members: &[0x3010, 0x3040] }, &e), Settled::Unknown(Unknown::SpanUnread));
    let header_only = SpanPacket { at: 0x100, header: 0xC000_0000 | (0x3FFF << 16), first: 0, second: 0 };
    assert_eq!(packet_end(&header_only), Some(0x104));
    assert_eq!(packet_end(&SpanPacket { at: u64::MAX - 4, ..pk(0, op::NOP) }), None);
}

// --- Span::Own: the own-packet rule ------------------------------------------------------------------------

mod own {
    use super::*;
    use crate::hle::libs::agc::pm4_hdr;

    const LOAD: u32 = pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false);
    const OFFSET2: u32 = pm4_hdr(op::DRAW_INDEX_OFFSET_2, 4, false);
    const FILL: u32 = pm4_hdr(op::DISPATCH_DIRECT, 4, true);
    const OFF: u32 = SHADOW_DISABLE;
    const ZERO: MemberProof = MemberProof { so_2e5: 0, so_2e6: 0, stage_290: 0, stage_2d5: 0 };
    const WRITES: [GuestRange; 1] = [(0x9000, 0x100)];

    /// Packets laid back to back from 0x4000: (header, second dword).
    fn lay(items: &[(u32, u32)]) -> Vec<SpanPacket> {
        let mut at = 0x4000;
        items
            .iter()
            .map(|&(header, second)| {
                let p = SpanPacket { at, header, first: 0, second };
                at = packet_end(&p).unwrap();
                p
            })
            .collect()
    }

    fn cc(second: u32) -> (u32, u32) {
        (t3(op::CONTEXT_CONTROL, 3), second)
    }

    fn plain(opcode: u32) -> (u32, u32) {
        (t3(opcode, 3), 0)
    }

    /// CONTEXT_CONTROL off, LOAD, FILL, SET_CONTEXT_REG, OFFSET_2, NOP, OFFSET_2 (a spot pass).
    fn spot() -> Vec<SpanPacket> {
        lay(&[cc(OFF), (LOAD, 0), (FILL, 0), plain(op::SET_CONTEXT_REG), (OFFSET2, 0), plain(op::NOP), (OFFSET2, 0)])
    }

    fn member() -> OwnRole<'static> {
        OwnRole::Member { proof: Some(ZERO) }
    }

    fn fill() -> OwnRole<'static> {
        OwnRole::Fill { writes: &WRITES }
    }

    /// The spot pass's own list: the LOAD, the fill and both draws.
    fn spot_own(packets: &[SpanPacket]) -> Vec<OwnPacket<'static>> {
        vec![
            OwnPacket { at: packets[1].at, role: OwnRole::PairLoad },
            OwnPacket { at: packets[2].at, role: fill() },
            OwnPacket { at: packets[4].at, role: member() },
            OwnPacket { at: packets[6].at, role: member() },
        ]
    }

    fn run(packets: &[SpanPacket], own: &[OwnPacket<'_>]) -> Settled {
        settle(&Fixture { dirty: 0 }, reads(), Span::Own { packets, own }, &epoch())
    }

    fn named(at: u64, opcode: u32) -> Settled {
        Settled::Unknown(Unknown::InSpanWriter { at, opcode })
    }

    #[test]
    fn own_span_admits_a_spot_pass() {
        let packets = spot();
        let own = spot_own(&packets);
        let got = run(&packets, &own);
        assert!(matches!(got, Settled::Proven(Proof { span_packets: 7, .. })), "{got:?}");
        // Bit 23 of 0x2d5 writes nothing.
        let mut own = own;
        own[2].role = OwnRole::Member { proof: Some(MemberProof { stage_2d5: 1 << 23, ..ZERO }) };
        assert!(matches!(run(&packets, &own), Settled::Proven(_)));
    }

    #[test]
    fn c2_packets_span_is_not_loosened() {
        let packets = spot();
        let members = [packets[4].at, packets[6].at];
        let packets_span = |p: &[SpanPacket], members: &[u64]| settle(&Fixture { dirty: 0 }, reads(), Span::Packets { packets: p, members }, &epoch());
        // The LOAD stops it first, with its own opcode.
        assert_eq!(packets_span(&packets, &members), named(packets[1].at, op::LOAD_CONTEXT_REG_INDEX));
        // Without the LOAD, the DISPATCH.
        let no_load = lay(&[cc(OFF), (FILL, 0), plain(op::SET_CONTEXT_REG), (OFFSET2, 0), plain(op::NOP), (OFFSET2, 0)]);
        let members = [no_load[3].at, no_load[5].at];
        assert_eq!(packets_span(&no_load, &members), named(no_load[1].at, op::DISPATCH_DIRECT));
        // Without both, the first OFFSET_2: a member of another opcode is never clean.
        let draws = lay(&[cc(OFF), plain(op::SET_CONTEXT_REG), (OFFSET2, 0), plain(op::NOP), (OFFSET2, 0)]);
        let members = [draws[2].at, draws[4].at];
        assert_eq!(packets_span(&draws, &members), named(draws[2].at, op::DRAW_INDEX_OFFSET_2));
    }

    #[test]
    fn own_span_unowned_keeps_existing_names() {
        let packets = spot();
        let full_own = spot_own(&packets);
        // Each own opcode left out of the list (another member stays owned, so the list is still a part's).
        for (leave, opcode) in [(0, op::LOAD_CONTEXT_REG_INDEX), (1, op::DISPATCH_DIRECT), (2, op::DRAW_INDEX_OFFSET_2)] {
            let mut own = full_own.clone();
            let gone = own.remove(leave);
            assert_eq!(run(&packets, &own), named(gone.at, opcode), "{opcode:#x}");
        }
        // An unowned draw and a CP write keep their names; an owned member next to them does not help.
        for opcode in [op::DRAW_INDEX_INDIRECT, op::WRITE_DATA] {
            let with = lay(&[cc(OFF), (OFFSET2, 0), plain(opcode), plain(op::NOP)]);
            let own = [OwnPacket { at: with[1].at, role: member() }];
            assert_eq!(run(&with, &own), named(with[2].at, opcode), "{opcode:#x}");
        }
    }

    #[test]
    fn own_span_refuses_a_wrong_shape() {
        let shape = |at, opcode| Settled::Unknown(Unknown::OwnShape { at, opcode });
        let cases: [(u32, OwnRole<'static>); 5] = [
            (t3(op::DRAW_INDEX_INDIRECT, 5), member()),
            (OFFSET2 | 1, member()),
            (pm4_hdr(op::DRAW_INDEX_OFFSET_2, 3, false), member()),
            (pm4_hdr(op::LOAD_SH_REG_INDEX, 3, false), OwnRole::PairLoad),
            (pm4_hdr(op::DISPATCH_DIRECT, 4, false), fill()),
        ];
        for (header, role) in cases {
            // The shape case sits after a clean member, so the list has its member.
            let packets = lay(&[cc(OFF), (OFFSET2, 0), (header, 0), plain(op::NOP)]);
            let own = [OwnPacket { at: packets[1].at, role: member() }, OwnPacket { at: packets[2].at, role }];
            assert_eq!(run(&packets, &own), shape(packets[2].at, (header >> 8) & 0xFF), "{header:#x}");
        }
    }

    #[test]
    fn own_span_refuses_list_faults() {
        let packets = spot();
        let own = spot_own(&packets);
        let dup = |at| Settled::Unknown(Unknown::OwnDuplicate { at });
        // Unsorted, and repeated.
        let mut unsorted = own.clone();
        unsorted.swap(0, 1);
        assert_eq!(run(&packets, &unsorted), dup(own[0].at));
        let mut repeated = own.clone();
        repeated.insert(1, own[0]);
        assert_eq!(run(&packets, &repeated), dup(own[0].at));
        // An address inside a packet, or outside the span.
        for at in [packets[4].at + 4, 0x10, packets[6].at + 0x1000] {
            let mut absent = own.clone();
            absent.push(OwnPacket { at, role: member() });
            absent.sort_by_key(|o| o.at);
            assert_eq!(run(&packets, &absent), Settled::Unknown(Unknown::OwnAbsent { at }), "{at:#x}");
        }
        // No member, an empty list, an empty span, and a gap.
        let unread = Settled::Unknown(Unknown::SpanUnread);
        assert_eq!(run(&packets, &own[..2]), unread);
        assert_eq!(run(&packets, &[]), unread);
        assert_eq!(run(&[], &own), unread);
        let mut gap = packets.clone();
        gap.remove(3);
        assert_eq!(run(&gap, &own), unread);
        // The list is checked after the executor facts, like the packets rule.
        let src = Fixture { dirty: bit(7) };
        assert_eq!(settle(&src, reads(), Span::Own { packets: &gap, own: &own }, &epoch()), Settled::Unknown(Unknown::MapMoved));
    }

    #[test]
    fn own_span_load_before_shadow_off() {
        // No CONTEXT_CONTROL before the load, and one that does not disable shadowing.
        for first in [plain(op::NOP), cc(0)] {
            let packets = lay(&[first, (LOAD, 0), (OFFSET2, 0)]);
            let own = [OwnPacket { at: packets[1].at, role: OwnRole::PairLoad }, OwnPacket { at: packets[2].at, role: member() }];
            assert_eq!(run(&packets, &own), named(packets[1].at, REPORT_SHADOWING | op::LOAD_CONTEXT_REG_INDEX));
        }
        let packets = lay(&[cc(OFF), (LOAD, 0), (OFFSET2, 0)]);
        let own = [OwnPacket { at: packets[1].at, role: OwnRole::PairLoad }, OwnPacket { at: packets[2].at, role: member() }];
        assert!(matches!(run(&packets, &own), Settled::Proven(_)));
    }

    #[test]
    fn own_span_fill_and_streamout() {
        let packets = spot();
        let mut own = spot_own(&packets);
        let at_fill = own[1].at;
        let with_full = |own: &[OwnPacket<'_>], full: &[GuestRange]| {
            settle(&Fixture { dirty: 0 }, Reads { full, uncovered: full }, Span::Own { packets: &packets, own }, &epoch())
        };
        // A read over the fill's writes, by one byte at either end, but not beside them.
        for full in [[(0x9000, 4)], [(0x90FC, 8)], [(0x8000, 0x2000)]] {
            assert_eq!(with_full(&own, &full), Settled::Unknown(Unknown::OwnFillOverlap { at: at_fill }), "{full:?}");
        }
        for full in [[(0x8FFC, 4)], [(0x9100, 4)]] {
            assert!(matches!(with_full(&own, &full), Settled::Proven(_)), "{full:?}");
        }
        // No writes given is not a proof.
        own[1].role = OwnRole::Fill { writes: &[] };
        assert_eq!(run(&packets, &own), Settled::Unknown(Unknown::OwnFillUnproven { at: at_fill }));
        own[1].role = fill();
        // A member with no proof, or with a streamout register set; then stage mode.
        let at_member = own[2].at;
        let mut refused = |proof: Option<MemberProof>| {
            own[2].role = OwnRole::Member { proof };
            run(&packets, &own)
        };
        let so = Settled::Unknown(Unknown::OwnStreamout { at: at_member });
        let stages = Settled::Unknown(Unknown::OwnStages { at: at_member });
        assert_eq!(refused(None), so);
        assert_eq!(refused(Some(MemberProof { so_2e5: 1, ..ZERO })), so);
        assert_eq!(refused(Some(MemberProof { so_2e6: 0x10, ..ZERO })), so);
        assert_eq!(refused(Some(MemberProof { stage_290: 1, ..ZERO })), stages);
        assert_eq!(refused(Some(MemberProof { stage_2d5: 1, ..ZERO })), stages);
        assert_eq!(refused(Some(MemberProof { stage_2d5: (1 << 23) | 1, ..ZERO })), stages);
        // Streamout is named before stage mode.
        assert_eq!(refused(Some(MemberProof { so_2e5: 1, stage_290: 1, ..ZERO })), so);
        // The second member's proof counts too.
        own[2].role = member();
        own[3].role = OwnRole::Member { proof: Some(MemberProof { stage_290: 2, ..ZERO }) };
        assert_eq!(run(&packets, &own), Settled::Unknown(Unknown::OwnStages { at: own[3].at }));
        // Every new name has its own counter slot.
        let new = [
            Unknown::OwnAbsent { at: 0 }, Unknown::OwnDuplicate { at: 0 }, Unknown::OwnShape { at: 0, opcode: 0 },
            Unknown::OwnStreamout { at: 0 }, Unknown::OwnStages { at: 0 }, Unknown::OwnFillOverlap { at: 0 },
            Unknown::OwnFillUnproven { at: 0 },
        ];
        let mut slots: Vec<usize> = new.iter().map(Unknown::slot).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), new.len());
        assert!(slots.iter().all(|&s| s < REFUSED.len()));
        assert_eq!(REFUSED.len(), Unknown::ALL.len());
    }
}
