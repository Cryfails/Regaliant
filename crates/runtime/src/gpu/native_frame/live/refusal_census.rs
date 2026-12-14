//! Opt-in accounting of the first refusal of each live consumer call; the refusal books and execution decisions are unchanged.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::super::issue::seam::LiveLatest;
pub(super) use super::super::present::validation::attribute;
use super::{End, Link, Refused, RefusedRing, is_reader};

const GROUP_CAP: usize = 128;
const SPILL: usize = GROUP_CAP;
pub(super) const COPY_OF_UNRUN_SOURCE: &str = "cp_copy_of_unrun_source";

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_LIVE_REFUSAL_CENSUS").as_deref() == Ok("1"))
}

#[derive(Clone, Copy)]
pub(super) enum Command {
    Draw,
    Dispatch(u64),
    Cp,
}

impl Command {
    pub(super) fn program(self) -> u64 {
        match self {
            Self::Dispatch(program) => program,
            _ => 0,
        }
    }

    fn kind(self) -> usize {
        match self {
            Self::Draw => 0,
            Self::Dispatch(_) => 1,
            Self::Cp => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum Gap {
    Unbooked,
    InputUnknown,
    RangeUnbooked,
    Evicted,
    Overwritten,
    Unlinked,
    Unobserved,
}

impl Gap {
    fn from_end(end: End) -> Self {
        match end {
            End::Unbooked(_) => Self::Unbooked,
            End::InputUnknown => Self::InputUnknown,
            End::RangeUnbooked(_) => Self::RangeUnbooked,
            End::Evicted => Self::Evicted,
            End::Overwritten => Self::Overwritten,
            // A single-edge lookup cannot return Root, Cycle or Limit.
            _ => Self::Unlinked,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Unbooked => "writer_unbooked",
            Self::InputUnknown => super::name::WRITER_INPUT_UNKNOWN,
            Self::RangeUnbooked => super::name::WRITER_RANGE_UNBOOKED,
            Self::Evicted => "writer_evicted",
            Self::Overwritten => "writer_overwritten",
            Self::Unlinked => "writer_unlinked",
            Self::Unobserved => "writer_outside_census",
        }
    }
}

#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum Key {
    Root {
        refusal: &'static str,
        cause: Option<&'static str>,
    },
    Unresolved {
        refusal: &'static str,
        gap: Gap,
    },
}

impl Key {
    fn describe(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Root { refusal, cause } => ("root", refusal, cause.unwrap_or("-")),
            Self::Unresolved { refusal, gap } => ("unresolved", refusal, gap.name()),
        }
    }
}

#[derive(Clone, Copy)]
struct Example {
    kind: usize,
    queue: u32,
    slot: usize,
    seq: u64,
    packet: u64,
    program: u64,
    flip: u64,
    addr: u64,
    refusal: &'static str,
    detail: Option<u32>,
}

impl Example {
    fn new(r: &Refused, command: Command) -> Self {
        Self {
            kind: command.kind(),
            queue: r.queue,
            slot: r.slot,
            seq: r.seq,
            packet: r.packet,
            program: r.program,
            flip: r.flip,
            addr: r.addr,
            refusal: r.name,
            detail: r.detail.value(),
        }
    }
}

fn example(value: Option<Example>) -> String {
    value.map_or_else(
        || "-".into(),
        |e| {
            let kind = ["draw", "dispatch", "cp"][e.kind];
            let detail = e.detail.map_or_else(|| "-".into(), |v| v.to_string());
            format!(
                "{kind},{},{},{},{:#x},{:016x},{},{:#x},{},{detail}",
                e.queue, e.slot, e.seq, e.packet, e.program, e.flip, e.addr, e.refusal
            )
        },
    )
}

#[derive(Clone, Copy)]
enum Outcome {
    Root,
    Linked { group: usize, candidate: bool },
    Unresolved(Gap),
}

#[derive(Clone, Copy, Default)]
#[repr(u8)]
enum Lineage {
    #[default]
    Unobserved,
    RootGroup { group: u8, candidate: bool },
    Unresolved(Gap),
}

const _: () = assert!(SPILL <= u8::MAX as usize);

/// Retain census lineage with the booking that `RefusedRing::follow` can find.
/// Use the existing detail field's storage budget, including for non-census runs.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct BookingDetail {
    value: u32,
    lineage: Lineage,
    present: bool,
}

const _: () = {
    assert!(std::mem::size_of::<BookingDetail>() == std::mem::size_of::<Option<u32>>());
    assert!(std::mem::align_of::<BookingDetail>() == std::mem::align_of::<Option<u32>>());
};

impl BookingDetail {
    pub(super) fn new(detail: Option<u32>) -> Self {
        Self {
            value: detail.unwrap_or_default(),
            lineage: Lineage::Unobserved,
            present: detail.is_some(),
        }
    }

    pub(super) fn value(self) -> Option<u32> {
        self.present.then_some(self.value)
    }
}

impl std::fmt::Debug for BookingDetail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.value(), f)
    }
}

#[derive(Clone, Copy, Default)]
struct Counts {
    root: u64,
    linked: u64,
    candidate: u64,
    unresolved: u64,
}

impl Counts {
    fn bump(&mut self, outcome: Outcome) {
        let field = match outcome {
            Outcome::Root => &mut self.root,
            Outcome::Linked {
                candidate: false, ..
            } => &mut self.linked,
            Outcome::Linked {
                candidate: true, ..
            } => &mut self.candidate,
            Outcome::Unresolved(_) => &mut self.unresolved,
        };
        *field = field.saturating_add(1);
    }

    fn total(self) -> u64 {
        self.root
            .saturating_add(self.linked)
            .saturating_add(self.candidate)
            .saturating_add(self.unresolved)
    }
}

#[derive(Clone, Default)]
struct Group {
    counts: Counts,
    by_kind: [u64; 3],
    root_first: Option<Example>,
    root_last: Option<Example>,
    affected_first: Option<Example>,
    affected_last: Option<Example>,
}

impl Group {
    fn note(&mut self, outcome: Outcome, e: Example) {
        self.counts.bump(outcome);
        let kind = &mut self.by_kind[e.kind];
        *kind = kind.saturating_add(1);
        if matches!(outcome, Outcome::Root) {
            self.root_first.get_or_insert(e);
            self.root_last = Some(e);
        } else {
            self.affected_first.get_or_insert(e);
            self.affected_last = Some(e);
        }
    }

    fn row(&self, phase: &str, (kind, reason, cause): (&str, &str, &str)) -> String {
        let Counts {
            root,
            linked,
            candidate,
            unresolved,
        } = self.counts;
        let [draw, dispatch, cp] = self.by_kind;
        let derived = linked.saturating_add(candidate);
        format!(
            "NFRAME LIVE CENSUS_GROUP phase={phase} group={kind} reason={reason} cause={cause} root={root} derived={derived} linked={linked} candidate={candidate} unresolved={unresolved} draw={draw} dispatch={dispatch} cp={cp} root_first=[{}] root_last=[{}] affected_first=[{}] affected_last=[{}]",
            example(self.root_first),
            example(self.root_last),
            example(self.affected_first),
            example(self.affected_last)
        )
    }
}

#[derive(Default)]
pub(super) struct Census {
    index: HashMap<Key, usize>,
    snapshot: Snapshot,
}

impl Census {
    fn resolve(ring: &RefusedRing, r: &Refused, latest: Option<&LiveLatest>) -> Result<(usize, bool), Gap> {
        // A reader needs recorded input evidence to establish an edge.
        let edge = r.writer.ok_or(Gap::Unlinked)?;
        let (writer, candidate) = if let Link::Read { seen, .. } = edge {
            let selected = attribute(&seen, latest.or_else(|| ring.issue_latest.get(&r.id)));
            let stamp = selected.followed.ok_or(Gap::Unlinked)?;
            (ring.by_rseq.get(&stamp).copied().ok_or(Gap::Evicted)?, selected.candidate)
        } else {
            (ring.follow(r).map_err(Gap::from_end)?, edge.is_candidate())
        };
        if writer.id == 0 || writer.id > ring.next_id {
            return Err(Gap::Unobserved);
        }
        match writer.detail.lineage {
            Lineage::RootGroup {
                group,
                candidate: prior,
            } => Ok((usize::from(group), candidate || prior)),
            Lineage::Unresolved(gap) => Err(gap),
            Lineage::Unobserved => Err(Gap::Unobserved),
        }
    }

    fn classify(ring: &RefusedRing, r: &Refused, latest: Option<&LiveLatest>) -> Outcome {
        if is_reader(r.name) || r.name == COPY_OF_UNRUN_SOURCE {
            match Self::resolve(ring, r, latest) {
                Ok((group, candidate)) => Outcome::Linked { group, candidate },
                Err(gap) => Outcome::Unresolved(gap),
            }
        } else {
            Outcome::Root
        }
    }

    fn note(&mut self, outcome: Outcome, booked: bool, command: Command, r: &mut Refused) {
        let group = match outcome {
            Outcome::Linked { group, .. } => group,
            outcome => {
                let key = match outcome {
                    Outcome::Root => Key::Root {
                        refusal: r.name,
                        cause: r.cause,
                    },
                    Outcome::Unresolved(gap) => Key::Unresolved {
                        refusal: r.name,
                        gap,
                    },
                    Outcome::Linked { .. } => unreachable!(),
                };
                let group = self.snapshot.groups.len();
                if let Some(&existing) = self.index.get(&key) {
                    existing
                } else {
                    if group < GROUP_CAP {
                        self.snapshot.groups.push((key, Group::default()));
                        self.index.insert(key, group);
                    }
                    group
                }
            }
        };
        self.snapshot.counts.bump(outcome);
        let e = Example::new(r, command);
        if group == SPILL {
            self.snapshot.spill.note(outcome, e);
        } else {
            self.snapshot.groups[group].1.note(outcome, e);
        }
        if booked {
            r.detail.lineage = match outcome {
                Outcome::Root => Lineage::RootGroup {
                    group: group as u8,
                    candidate: false,
                },
                Outcome::Linked { candidate, .. } => Lineage::RootGroup {
                    group: group as u8,
                    candidate,
                },
                Outcome::Unresolved(gap) => Lineage::Unresolved(gap),
            };
        } else {
            self.snapshot.no_output_booking = self.snapshot.no_output_booking.saturating_add(1);
        }
    }
}

pub(super) fn observe(ring: &mut RefusedRing, booked: bool, command: Command, r: &mut Refused) {
    observe_with_latest(ring, booked, command, r, None);
}

/// A newly refused reader has no booking id yet. Pass its issue-time receipt
/// directly so ancestry is correct at the moment the census memoizes it.
pub(super) fn observe_with_latest(ring: &mut RefusedRing, booked: bool, command: Command, r: &mut Refused, latest: Option<&LiveLatest>) {
    if ring.census.is_none() {
        return;
    }
    let outcome = Census::classify(ring, r, latest);
    if let Some(census) = &mut ring.census {
        census.note(outcome, booked, command, r);
    }
}

#[derive(Clone, Default)]
pub(super) struct Snapshot {
    counts: Counts,
    groups: Vec<(Key, Group)>,
    spill: Group,
    no_output_booking: u64,
}

impl Snapshot {
    pub(super) fn take(ring: &RefusedRing) -> Option<Self> {
        ring.census.as_ref().map(|census| census.snapshot.clone())
    }

    pub(super) fn rows(mut self, phase: &str) -> Vec<String> {
        let Counts {
            root,
            linked,
            candidate,
            unresolved,
        } = self.counts;
        let observed = self.counts.total();
        let derived = linked.saturating_add(candidate);
        let group_omitted = self.spill.counts.total();
        let counter_saturated = observed == u64::MAX;
        let state = if candidate != 0 || unresolved != 0 || group_omitted != 0 || counter_saturated
        {
            "partial"
        } else {
            "complete"
        };
        let groups = self.groups.len();
        let no_output_booking = self.no_output_booking;
        let mut rows = Vec::with_capacity(groups + 2);
        rows.push(format!(
            "NFRAME LIVE CENSUS phase={phase} state={state} scope=command_skip_or_first_hole observed={observed} root={root} derived={derived} linked={linked} candidate={candidate} unresolved={unresolved} no_output_booking={no_output_booking} groups={groups} group_cap={GROUP_CAP} group_omitted={group_omitted} lineage_cap=0 lineage_retention=writer_booking counter_saturated={counter_saturated} examples=class,queue,slot,seq,packet,program,flip,addr,refusal,detail"
        ));
        self.groups
            .sort_unstable_by_key(|(key, group)| (std::cmp::Reverse(group.counts.total()), *key));
        rows.extend(
            self.groups
                .iter()
                .map(|(key, group)| group.row(phase, key.describe())),
        );
        if group_omitted != 0 {
            rows.push(self.spill.row(phase, ("spill", "-", "group_cap")));
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Link, Span, hole, refusal};
    use super::*;

    fn skipped(seq: u64, program: u64, name: &'static str, writer: Option<Link>) -> Refused {
        Refused {
            blocked_store: None,
            slot: 1,
            queue: 64,
            seq,
            packet: 0x4000 + seq,
            program,
            name,
            detail: BookingDetail::default(),
            id: 0,
            addr: 0x8000,
            flip: seq,
            writer,
            would: None,
            ranges: 0,
            cause: None,
        }
    }

    fn enabled_ring() -> RefusedRing {
        RefusedRing {
            census: Some(Box::default()),
            ..RefusedRing::default()
        }
    }

    fn book(
        ring: &mut RefusedRing,
        stamp: Option<u64>,
        mut r: Refused,
        spans: &[Span],
        command: Command,
    ) {
        observe(ring, true, command, &mut r);
        ring.book(stamp, r, spans);
    }

    #[test]
    fn census_retains_an_independent_root_after_its_image_link_is_overwritten() {
        let mut ring = enabled_ring();
        let span = Span {
            base: 0x8000,
            lo: 0,
            hi: 0,
            first: 0,
            count: 1,
        };
        let root = skipped(1, 0, "surface_alias_mismatch", None);
        book(&mut ring, None, root, &[span], Command::Draw);
        let image = ring
            .image_link(span.base, Some(span))
            .expect("image writer");
        let first = skipped(2, 0x1234, hole::READ_BEFORE_WRITE, Some(image));
        book(&mut ring, Some(2), first, &[], Command::Dispatch(0x1234));
        ring.clear_written(&span);

        let next = skipped(3, 0xfe, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(2)));
        assert_eq!(ring.walk(&next).end, End::Overwritten);
        book(&mut ring, Some(3), next, &[], Command::Dispatch(0xfe));
        let guess = skipped(
            4,
            0xff,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Unknown(Some(3))),
        );
        book(&mut ring, Some(4), guess, &[], Command::Dispatch(0xff));
        let mut inherited = skipped(5, 0, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(4)));
        observe(&mut ring, false, Command::Dispatch(0), &mut inherited);
        let mut independent = skipped(6, 0, "other_failure", None);
        observe(&mut ring, false, Command::Cp, &mut independent);

        let snapshot = Snapshot::take(&ring).expect("census");
        let rows = snapshot.rows("cpu_stop");
        assert!(rows[0].contains(
            "observed=6 root=2 derived=4 linked=2 candidate=2 unresolved=0 no_output_booking=2"
        ));
        assert!(rows[1].contains(
            "reason=surface_alias_mismatch cause=- root=1 derived=4 linked=2 candidate=2"
        ));
        assert!(rows[1].contains("affected_first=[dispatch,64,1,2,0x4002,0000000000001234,2"));
        assert!(rows[1].contains("affected_last=[dispatch,64,1,5,0x4005,0000000000000000,5"));
        assert!(rows[2].contains("reason=other_failure"));
    }

    #[test]
    fn census_keeps_missing_edges_and_spilled_identities_explicit() {
        let mut ring = enabled_ring();
        let reader = skipped(1, 0, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(900)));
        book(&mut ring, Some(1), reader, &[], Command::Dispatch(0));
        let mut no_edge = skipped(2, 0, COPY_OF_UNRUN_SOURCE, None);
        observe(&mut ring, false, Command::Cp, &mut no_edge);

        // Each root has a different cause. The first two group slots already belong to unresolved reads.
        for seq in 0..GROUP_CAP as u64 {
            let cause: &'static str = Box::leak(format!("test_cause_{seq}").into_boxed_str());
            let r = Refused {
                cause: Some(cause),
                ..skipped(seq + 3, 0, "root_failure", None)
            };
            book(&mut ring, Some(seq + 3), r, &[], Command::Draw);
        }
        let mut derived = skipped(
            999,
            0,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Rseq(GROUP_CAP as u64 + 2)),
        );
        observe(&mut ring, false, Command::Dispatch(0), &mut derived);
        let census = ring.census.as_ref().expect("census");
        assert_eq!(census.index.len(), GROUP_CAP);
        assert_eq!(census.snapshot.spill.counts.root, 2);
        assert_eq!(census.snapshot.spill.counts.linked, 1);
        let rows = Snapshot::take(&ring).expect("census").rows("status");
        assert!(rows[0].contains("state=partial"));
        assert!(rows[0].contains("group_omitted=3"));
        assert!(rows.iter().any(|row| row.contains("cause=writer_evicted")));
        assert!(rows.iter().any(|row| row.contains("cause=writer_unlinked")));
        assert!(rows.last().expect("spill").contains("group=spill"));
    }

    #[test]
    fn live_dependency_census_counts_partial_view_and_missing_input_separately() {
        let mut ring = enabled_ring();
        let requested = Span { base: 0x8000, lo: 0, hi: 3, first: 0, count: 1 };
        let root = skipped(1, 0, "texture_dcc", None);
        book(&mut ring, None, root, &[Span { lo: 1, ..requested }], Command::Draw);
        let link = ring.image_link(requested.base, Some(requested));
        let reader = skipped(2, 0, hole::READ_BEFORE_WRITE, link);
        book(&mut ring, Some(2), reader, &[], Command::Draw);
        let mut next = skipped(3, 0, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(2)));
        observe(&mut ring, false, Command::Dispatch(0), &mut next);
        let mut missing = skipped(4, 0, hole::READ_BEFORE_WRITE, Some(Link::InputUnknown));
        observe(&mut ring, false, Command::Draw, &mut missing);

        let rows = Snapshot::take(&ring).expect("census").rows("cpu_stop");
        assert!(rows[0].contains("observed=4 root=1 derived=2 linked=0 candidate=2 unresolved=1"));
        assert!(rows.iter().any(|row| row.contains("reason=read_before_write cause=writer_input_unknown")));
    }

    #[test]
    fn live_dependency_census_retains_lineage_past_the_old_memo_horizon() {
        let mut ring = enabled_ring();
        let root_span = Span { base: 0x8000, lo: 0, hi: 0, first: 0, count: 1 };
        let output = Span { base: 0x9000, ..root_span };
        let filler = Span { base: 0xa000, ..root_span };
        let root = skipped(1, 0, "root_failure", None);
        book(&mut ring, None, root, &[root_span], Command::Draw);
        let root_edge = ring.image_link(root_span.base, Some(root_span)).unwrap();
        let first_reader = skipped(2, 0, hole::READ_BEFORE_WRITE, Some(root_edge));
        book(&mut ring, Some(2), first_reader, &[output], Command::Draw);
        ring.clear_written(&root_span);

        let gap = skipped(3, 0, hole::READ_BEFORE_WRITE, Some(Link::InputUnknown));
        book(&mut ring, Some(3), gap, &[], Command::Draw);
        let unobserved = skipped(4, 0, "outside_census", None);
        ring.book(Some(4), unobserved, &[]);
        let candidate = skipped(
            5,
            0,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Unknown(Some(2))),
        );
        book(&mut ring, Some(5), candidate, &[], Command::Dispatch(0));

        // These bookings replace the same unrelated image. The older range and
        // image writers remain available even after the old 65,536-ID horizon.
        const FIRST_LATE: u64 = 6 + (1 << 16);
        for seq in 6..FIRST_LATE {
            let r = skipped(seq, 0, "other_failure", None);
            book(&mut ring, None, r, &[filler], Command::Draw);
        }

        let indirect = skipped(
            FIRST_LATE,
            0,
            refusal::INDIRECT_ARGS_UNRUN_WRITER,
            Some(Link::Rseq(2)),
        );
        assert_eq!(ring.walk(&indirect).end, End::Overwritten);
        book(&mut ring, Some(FIRST_LATE), indirect, &[], Command::Dispatch(0));
        let mut unrun = skipped(
            FIRST_LATE + 1,
            0,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Rseq(FIRST_LATE)),
        );
        observe(&mut ring, false, Command::Dispatch(0), &mut unrun);

        let mut image_read = skipped(
            FIRST_LATE + 2,
            0,
            hole::READ_BEFORE_WRITE,
            ring.image_link(output.base, Some(output)),
        );
        observe(&mut ring, false, Command::Draw, &mut image_read);
        let mut from_candidate = skipped(
            FIRST_LATE + 3,
            0,
            refusal::UNRUN_WRITER_READ,
            Some(Link::Rseq(5)),
        );
        observe(&mut ring, false, Command::Dispatch(0), &mut from_candidate);

        for (edge, gap) in [
            (Link::Rseq(3), Gap::InputUnknown),
            (Link::Rseq(4), Gap::Unobserved),
            (Link::Rseq(99), Gap::Evicted),
            (root_edge, Gap::Overwritten),
        ] {
            let r = skipped(FIRST_LATE + 4, 0, hole::READ_BEFORE_WRITE, Some(edge));
            assert!(matches!(Census::classify(&ring, &r, None), Outcome::Unresolved(actual) if actual == gap));
        }

        let rows = Snapshot::take(&ring).unwrap().rows("cpu_stop");
        assert!(rows[0].contains("lineage_cap=0 lineage_retention=writer_booking"));
        assert!(rows.iter().any(|row| row.contains(
            "reason=root_failure cause=- root=1 derived=6 linked=4 candidate=2 unresolved=0"
        )));
    }

    #[test]
    fn booking_detail_preserves_the_full_packet_detail() {
        for value in [None, Some(0), Some(u32::MAX)] {
            let mut detail = BookingDetail::new(value);
            detail.lineage = Lineage::RootGroup { group: SPILL as u8, candidate: true };
            assert_eq!(detail.value(), value);
            assert_eq!(format!("{detail:?}"), format!("{value:?}"));
        }
    }

    #[test]
    fn census_follows_the_complete_issue_time_writer_for_an_overwritten_read() {
        use super::super::super::compute::GuestRange;
        use super::super::super::issue::seam::{LastWriters, LiveRead};

        let range = GuestRange { base: 0x100ec7fd00, len: 16 };
        let mut ring = enabled_ring();
        let mut last = LastWriters::default();
        let (first, newest) = (280998, 288258);
        // Model two observed refusal groups, without asserting that either
        // hypothetical deeper cause is the terminal cause in pm12ci.
        let old = skipped(684593, 0, "fixture_earlier_refusal", None);
        let new = skipped(156120, 0, "fixture_newer_refusal", None);
        for (stamp, r) in [(first, old), (newest, new)] {
            book(&mut ring, Some(stamp), r, &[], Command::Dispatch(0));
            last.note(range.base, range.base + range.len, stamp);
        }
        let seen = LiveRead { range, first: Some(first), detail_stamp: None, unknown: None, known: true };
        let mut reader = skipped(73157, 0, refusal::UNRUN_WRITER_READ, Some(Link::Read { seen, latest: None }));
        let receipt = last.over(range);
        let unchanged = attribute(&seen, Some(&LiveLatest { complete: false, ..receipt }));
        assert_eq!((unchanged.followed, unchanged.earlier), (Some(first), None));

        // The new reader has no booking id until after observe.
        observe_with_latest(&mut ring, true, Command::Dispatch(0), &mut reader, Some(&receipt));
        assert_eq!(reader.id, 0);
        let rows = Snapshot::take(&ring).unwrap().rows("fixture");
        assert!(rows.iter().any(|r| r.contains("reason=fixture_newer_refusal cause=- root=1 derived=1 linked=1 candidate=0")));
        assert!(rows.iter().any(|r| r.contains("reason=fixture_earlier_refusal cause=- root=1 derived=0")));
        assert_eq!(ring.get(first).unwrap().seq, old.seq);
        assert!(matches!(Census::resolve(&ring, &reader, Some(&LiveLatest { stamp: Some(999999), ..receipt })), Err(Gap::Evicted)));
    }

    #[test]
    fn census_disabled_and_enabled_preserve_the_same_ring_and_walk() {
        let mut disabled = RefusedRing::default();
        let mut enabled = enabled_ring();
        let root = skipped(1, 42, "store_refused", None);
        let reader = skipped(2, 0, refusal::UNRUN_WRITER_READ, Some(Link::Rseq(1)));
        for ring in [&mut disabled, &mut enabled] {
            book(ring, Some(1), root, &[], Command::Dispatch(42));
            book(ring, Some(2), reader, &[], Command::Dispatch(0));
        }
        assert!(Snapshot::take(&disabled).is_none());
        assert_eq!(disabled.sizes(), enabled.sizes());
        let with = enabled.walk(enabled.get(2).expect("enabled reader"));
        let without = disabled.walk(disabled.get(2).expect("disabled reader"));
        assert_eq!(with.end, End::Root);
        assert_eq!(without.end, with.end);
        assert_eq!(format!("{:?}", with.steps), format!("{:?}", without.steps));
    }
}
