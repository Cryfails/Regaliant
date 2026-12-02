use super::super::{Row, Tag, U, code};
use super::{reconcile, repeat, wire};
use code::disposition as d;

#[derive(Default)]
struct Fixture(Vec<Row>);

impl Fixture {
    fn row(&mut self, tick: u64, tag: Tag, parent: u64, w: [u64; 8]) -> u64 {
        let id = (1 << 56) | (1 << 32) | (self.0.len() as u64 + 1);
        self.0.push(Row { tick, id, parent, w, epoch: 1, tag: tag as u16, writer: 0 });
        id
    }

    fn words(&mut self, tick: u64, parent: u64, kind: u64, data: &[u64]) -> u64 {
        let mut w = [U; 8];
        w[..3].copy_from_slice(&[kind, 0, data.len() as u64]);
        w[3..3 + data.len()].copy_from_slice(data);
        self.row(tick, Tag::Words, parent, w)
    }

    fn draw_owner(&mut self, stale: bool, copy: bool) {
        let range = [2000, 2004];
        self.row(110, Tag::Buffer, 0, [4000, range[0], range[1], range[0], 11, 1, 17, U]);
        let owner = self.row(111, Tag::Upper, 0, [0xaa, 17, 9, 3000, 3008, 0xbb, 0, U]);
        self.row(112, Tag::Identity, owner, [U, 3, 4, 5, 6, 7, 8, U]);
        self.row(113, Tag::Fiber, owner, [17, 1, 3000, 3100, 5, 0, U, U]);
        if stale {
            self.row(114, Tag::Fiber, 0, [17, 1, 3000, 3100, 2, 0, U, U]);
            self.row(115, Tag::Fiber, 0, [17, 2, 3000, 3100, 1, 0, U, U]);
            self.row(116, Tag::Buffer, 0, [4000, range[0], range[1], range[0], 12, 1, 17, U]);
        }
        let span = self.row(117, Tag::Span, owner, [4000, 11, range[0], range[1], 0xbb, 0, 9, 3]);
        self.row(118, Tag::Fiber, span, [17, 1, 3000, 3100, 5, 0, U, U]);
        if copy {
            self.row(119, Tag::Copy, 0, [range[0], 11, 5000, 12, 4, 1, U, U]);
        }
    }

    fn packet(&mut self, tick: u64, q: u64, submit: u64, base: u64, kind: u64) -> u64 {
        let api = if q == 0 { 2 } else { 4 };
        self.row(tick, Tag::Submit, 0, [q, submit, 3, 0, base, 1, api, d::ACCEPTED]);
        let root = self.row(tick + 1, Tag::Root, 0, [q, submit, 0, base, 4, submit, U, 0]);
        self.row(tick + 2, Tag::Packet, root, [base, 0, 1, 0xc0002700, U, 1, kind, 1])
    }

    fn outcome(&mut self, tick: u64, packet: u64, kind: u64, ordinal: u64, count: u64, attempt: u64) -> u64 {
        self.row(tick, Tag::Outcome, packet, [kind, d::KEPT, ordinal, U, U, count, 0, attempt])
    }

    fn settle(&mut self, first: u64, q: u64, attempt: u64, members: u64) {
        self.row(920, Tag::Batch, first, [attempt, attempt, q, d::SUBMITTED, U, first, members, U]);
    }

    fn signature(&mut self, tick: u64, id: u64, part: u64, value: u64) {
        let (component, definition, slots) = if part == 0 {
            let pipe = self.words(tick, id, code::words::PIPELINE_KEY, &[value]);
            (code::signature::PROGRAM, self.words(tick, id, code::words::PROGRAM, &[0, pipe]), U)
        } else {
            (code::signature::BOUND, self.words(tick, id, code::words::BOUND_SET, &[0]), 0)
        };
        self.row(tick + 1, Tag::Signature, id, [component, definition, 0xdead, 0xbeef, 1, slots, 0, U]);
    }
}

#[test]
fn preserves_multi_members_and_late_batch_disposition() {
    let mut f = Fixture::default();
    f.draw_owner(false, false);
    let packet = f.packet(120, 0, 30, 2000, 0);
    let first = f.outcome(130, packet, 0, 0, 3, 1);
    f.outcome(131, packet, 0, 1, 3, 1);
    f.outcome(132, packet, 0, 2, 3, 1);
    f.settle(first, 0, 1, 3);
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    assert!(lower.faults.is_empty());
    assert_eq!(lower.commands.iter().filter(|c| c.executed).map(|c| c.ordinal).collect::<Vec<_>>(), [0, 1, 2]);
    assert!(lower.commands.iter().all(|c| matches!(c.join, reconcile::Join::Incomplete(_))));
}

#[test]
fn translates_a_copy_to_its_source_span() {
    let mut f = Fixture::default();
    f.draw_owner(false, true);
    let packet = f.packet(120, 0, 30, 5000, 0);
    let id = f.outcome(130, packet, 0, 0, 1, 1);
    f.settle(id, 0, 1, 1);
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    assert!(lower.commands[0].copied);
    assert_eq!(lower.commands[0].candidates, 1);
    assert!(matches!(lower.commands[0].join, reconcile::Join::Incomplete(_)));
}

#[test]
fn reused_fiber_stack_and_cb_do_not_own_a_new_packet() {
    let mut f = Fixture::default();
    f.draw_owner(true, false);
    let packet = f.packet(120, 0, 30, 2000, 0);
    let id = f.outcome(130, packet, 0, 0, 1, 1);
    f.settle(id, 0, 1, 1);
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    assert_eq!(lower.commands[0].join, reconcile::Join::Unowned);
    assert_eq!(lower.commands[0].candidates, 0);
}

#[test]
fn acb_dispatch_has_lower_role_without_an_owner() {
    let mut f = Fixture::default();
    let packet = f.packet(120, 5, 30, 2000, 1);
    let id = f.outcome(130, packet, 1, 0, 1, 1);
    f.row(131, Tag::Stage, id, [2, 0x1008998c00, U, 0xb6fd993a465b22d9, U, U, 0, 0]);
    f.settle(id, 5, 1, 1);
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    let cmd = &lower.commands[0];
    assert!(cmd.executed);
    assert_eq!(cmd.origin.q, 5);
    assert_eq!(cmd.family, "triangle_index_cull_variant_unknown");
    assert_eq!(cmd.join, reconcile::Join::Unowned);
    assert_eq!(cmd.candidates, 0);
}

fn adjacent(changed: bool, skip: bool) -> repeat::Repeat {
    let mut f = Fixture::default();
    for (tick, submit, base, value) in [(120, 30, 2000, 7), (if skip { 320 } else { 220 }, 31, 8000, if changed { 8 } else { 7 })]
    {
        let packet = f.packet(tick, 5, submit, base, 1);
        let id = f.outcome(tick + 3, packet, 1, 0, 1, submit);
        f.signature(tick + 4, id, 0, value);
        f.signature(tick + 6, id, 1, 9);
        f.settle(id, 5, submit, 1);
    }
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    assert!(lower.faults.is_empty());
    repeat::collect(&cap, &lower)
}

#[test]
fn compares_lower_roles_across_adjacent_rotating_buffers_only() {
    let repeats = adjacent(false, false);
    let key = |flip, part| (flip, 5, "unknown".into(), 1, U, part);
    assert_eq!(repeats.counts[&key(1, 2)].no_previous, 1);
    assert_eq!(repeats.counts[&key(2, 2)].same, 1);
    let skipped = adjacent(false, true);
    assert_eq!(skipped.counts[&key(3, 2)].no_previous, 1);
}

#[test]
fn equal_digests_do_not_make_different_definitions_equal() {
    let repeats = adjacent(true, false);
    let key = |part| (2, 5, "unknown".into(), 1, U, part);
    assert_eq!(repeats.digest_collisions, 1);
    assert_eq!(repeats.counts[&key(0)].changed, 1);
    assert_eq!(repeats.counts[&key(1)].same, 1);
    assert_eq!(repeats.counts[&key(2)].changed, 1);
}
