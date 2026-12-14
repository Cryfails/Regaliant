//! The publication ledger against made-up backings (no kernel table is read: `current` is the test's own answer).

use super::*;

const TEX: u64 = 0x7000_0000;

fn backing(physical: u64, len: u64, lifetime: u64) -> DirectBacking {
    DirectBacking { physical, len, lifetime, exposure: 0 }
}

fn run(guest: u64, b: DirectBacking) -> BackingRun {
    BackingRun { guest, backing: b, writer_protected: true }
}

/// The kernel's answer: a backing is current while its lifetime is the one in `alive`.
fn alive(lifetimes: &'static [u64]) -> impl Fn(&[DirectBacking]) -> Vec<bool> {
    move |bs: &[DirectBacking]| bs.iter().map(|b| lifetimes.contains(&b.lifetime)).collect()
}

#[test]
fn a_published_chunk_whose_memory_kept_its_lifetime_is_served_once_at_the_first_use_of_its_texture() {
    let p = Publications::default();
    p.publish(TEX, TEX + 0x4000, 0x2000, 7, Some(vec![backing(0x10_0000, 0x2000, 3)]));
    let c = p.claim_first(TEX, &alive(&[3]));
    assert_eq!(c, Claim { current: 1, lifetime_stale: 0, unproven: 0 });
    assert_eq!(p.pending(), 0, "claimed: removed");
    // No second callback: the same use again finds nothing.
    assert_eq!(p.claim_first(TEX, &alive(&[3])), Claim::default());
    assert_eq!(p.counts().use_current, 1);
}

#[test]
fn a_chunk_whose_memory_was_released_or_reused_since_is_never_served_as_current() {
    let p = Publications::default();
    p.publish(TEX, TEX, 0x1000, 1, Some(vec![backing(0x10_0000, 0x1000, 3)]));
    // The allocation was freed and the physical memory given to another lifetime (4).
    let c = p.claim_first(TEX, &alive(&[4]));
    assert_eq!(c, Claim { current: 0, lifetime_stale: 1, unproven: 0 });
    // Two runs, the second one reused: the whole publication is stale.
    p.publish(TEX, TEX, 0x2000, 2, Some(vec![backing(0x10_0000, 0x1000, 3), backing(0x20_0000, 0x1000, 5)]));
    assert_eq!(p.claim_first(TEX, &alive(&[3])).lifetime_stale, 1);
    assert_eq!(p.counts().use_current, 0);
}

#[test]
fn a_chunk_with_no_lifetime_snapshot_is_counted_unproven_and_not_current() {
    let p = Publications::default();
    p.publish(TEX, TEX, 0x1000, 1, None);
    assert_eq!(p.counts().backing_unknown, 1);
    assert_eq!(p.claim_first(TEX, &|_: &[DirectBacking]| -> Vec<bool> { panic!("no backing to check") }), Claim { current: 0, lifetime_stale: 0, unproven: 1 });
}

#[test]
fn no_publication_claims_nothing_and_another_texture_is_not_claimed() {
    let p = Publications::default();
    assert_eq!(p.claim_first(TEX, &alive(&[3])), Claim::default());
    p.publish(TEX + 0x10_0000, TEX + 0x10_0000, 0x1000, 1, Some(vec![backing(0x10_0000, 0x1000, 3)]));
    assert_eq!(p.claim_first(TEX, &alive(&[3])), Claim::default());
    assert_eq!(p.pending(), 1, "the other texture's publication waits for its own use");
}

#[test]
fn a_stale_use_claims_only_publications_after_its_stamp_over_its_memory() {
    let p = Publications::default();
    let b = || Some(vec![backing(0x10_0000, 0x1000, 3)]);
    p.publish(TEX, TEX, 0x1000, 4, b()); // before the copy's stamp 5: already in the copy
    p.publish(TEX, TEX + 0x1000, 0x1000, 5, b()); // after it, over the copy
    p.publish(TEX, TEX + 0x8000, 0x1000, 6, b()); // after it, outside the copy's memory
    let c = p.claim_since(&[(TEX, 0x2000)], 5, &alive(&[3]));
    assert_eq!(c.current, 1);
    assert_eq!(p.pending(), 2, "the older one and the one elsewhere stay");
    // The range's last byte is the edge: a range ending where the publication starts does not meet it.
    assert_eq!(p.claim_since(&[(TEX + 0x7000, 0x1000)], 0, &alive(&[3])), Claim::default());
}

#[test]
fn republishing_a_range_supersedes_the_unclaimed_one_and_the_ledger_is_bounded() {
    let p = Publications::default();
    p.publish(TEX, TEX, 0x1000, 1, None);
    p.publish(TEX, TEX, 0x1000, 2, Some(vec![backing(0x10_0000, 0x1000, 3)]));
    assert_eq!((p.pending(), p.counts().superseded), (1, 1));
    assert_eq!(p.claim_first(TEX, &alive(&[3])).current, 1, "the newer publication is the one served");
    for i in 0..LIMIT as u64 + 3 {
        p.publish(TEX + (i + 1) * 0x10_0000, TEX + (i + 1) * 0x10_0000, 0x10, i, None);
    }
    assert_eq!((p.pending(), p.counts().dropped), (LIMIT, 3));
    assert_eq!(p.claim_first(TEX + 0x10_0000, &alive(&[])), Claim::default(), "the oldest went: never served");
}

#[test]
fn only_runs_back_to_back_over_the_whole_range_make_a_snapshot() {
    let (a, b) = (backing(0x10_0000, 0x1000, 3), backing(0x30_0000, 0x1000, 4));
    assert_eq!(covering(&[run(TEX, a), run(TEX + 0x1000, b)], TEX, TEX + 0x2000), Some(vec![a, b]));
    assert_eq!(covering(&[run(TEX, a)], TEX, TEX + 0x2000), None, "the tail is not direct memory");
    assert_eq!(covering(&[run(TEX, a), run(TEX + 0x1800, b)], TEX, TEX + 0x2800), None, "a gap");
    assert_eq!(covering(&[run(TEX + 0x10, a)], TEX, TEX + 0x1010), None, "the head is not direct memory");
    assert_eq!(covering(&[], TEX, TEX + 1), None);
}

#[test]
fn the_row_names_every_field() {
    let p = Publications::default();
    p.publish(TEX, TEX, 1, 0, None);
    let row = p.row();
    for f in ["stream_pub_published=1", "stream_pub_backing_unknown=1", "stream_pub_use_current=0", "stream_pub_pending=1", "stream_pub_gpu_newer_kept=0"] {
        assert!(row.contains(f), "{f}: {row}");
    }
    for f in ["stream_pub_order_settled=0", "stream_pub_order_unproven=0"] {
        assert!(row.contains(f), "{f}: {row}");
    }
}

fn one() -> Option<Vec<DirectBacking>> {
    Some(vec![backing(0x10_0000, 0x1000, 3)])
}

#[test]
fn a_settled_publication_is_above_exactly_the_stamps_below_its_event() {
    let p = Publications::default();
    // Entered at `before` 4; the chunk's event turned out to be number 7 (other events raced in between).
    p.publish_unsettled(TEX, TEX, 0x1000, 4, one());
    p.settle(TEX, 0x1000, 4, Some(7));
    assert_eq!((p.counts().order_settled, p.counts().order_unproven), (1, 0));
    // A copy stamped 7 already holds the event's bytes: the publication is not its.
    assert_eq!(p.claim_since(&[(TEX, 0x1000)], 7, &alive(&[3])), Claim::default());
    assert_eq!(p.pending(), 1);
    // A copy stamped 6 (before the event) claims it, once.
    assert_eq!(p.claim_since(&[(TEX, 0x1000)], 6, &alive(&[3])).current, 1);
    assert_eq!(p.pending(), 0);
}

#[test]
fn an_unsettled_publication_is_claimed_by_a_stale_copy_stamped_after_its_before_and_only_over_its_memory() {
    let p = Publications::default();
    p.publish_unsettled(TEX, TEX, 0x1000, 4, one());
    p.publish_unsettled(TEX, TEX + 0x8000, 0x1000, 4, one());
    // The stamp fell between the `before` read and the event: not stranded, claimed by the copy over it, not by one elsewhere.
    assert_eq!(p.claim_since(&[(TEX, 0x1000)], 5, &alive(&[3])).current, 1);
    assert_eq!(p.claim_since(&[(TEX + 0x1000, 0x1000)], 5, &alive(&[3])), Claim::default(), "the range's end is an edge");
    assert_eq!(p.pending(), 1);
    // A settled one numbered below the stamp is not claimed the same way.
    p.settle(TEX + 0x8000, 0x1000, 4, Some(5));
    assert_eq!(p.claim_since(&[(TEX + 0x8000, 0x1000)], 5, &alive(&[3])), Claim::default());
}

#[test]
fn settling_never_touches_a_claimed_replaced_or_unnamed_publication() {
    let p = Publications::default();
    p.publish_unsettled(TEX, TEX, 0x1000, 4, one());
    assert_eq!(p.claim_first(TEX, &alive(&[3])).current, 1);
    p.settle(TEX, 0x1000, 4, Some(9));
    assert_eq!((p.pending(), p.counts().order_settled), (0, 0), "claimed first: nothing to settle");
    // A newer publication of the range replaced the one this call entered.
    p.publish_unsettled(TEX, TEX, 0x1000, 4, one());
    p.publish_unsettled(TEX, TEX, 0x1000, 8, one());
    p.settle(TEX, 0x1000, 4, Some(9));
    assert_eq!(p.counts().order_settled, 0);
    // An event that could not be named, or numbered no higher than `before`, leaves it unsettled and says so.
    p.settle(TEX, 0x1000, 8, None);
    p.settle(TEX, 0x1000, 8, Some(8));
    assert_eq!((p.counts().order_settled, p.counts().order_unproven), (0, 2));
    // A chunk of no bytes raises no event and is not entered.
    p.publish_unsettled(TEX, TEX + 0x4000, 0, 8, None);
    assert_eq!((p.counts().published, p.pending()), (3, 1));
}

#[test]
fn the_event_is_numbered_from_the_log_only_when_it_is_named_once() {
    use crate::gpu::native_frame::copyfresh::{Event, Freshness};
    let t = Freshness::new();
    t.invalidate(0x1000, 0x10, Event::PortWrite);
    let before = t.latest();
    t.invalidate(0x2000, 0x10, Event::PortWrite); // another writer, raced in
    crate::gpu::native_frame::streamnote::chunk_done_into(&t, TEX, 0x1000);
    assert_eq!(event_number(&t, before, TEX, 0x1000), Some(before + 2));
    assert_eq!(event_number(&t, before, TEX + 0x10, 0x1000), None, "a range no event named");
    assert_eq!(event_number(&t, before, u64::MAX, 2), None, "an end that overflows names nothing");
    crate::gpu::native_frame::streamnote::chunk_done_into(&t, TEX, 0x1000);
    assert_eq!(event_number(&t, before, TEX, 0x1000), None, "the same range twice: which is ours is not named");
    let small = Freshness::with_limit(2);
    let start = small.latest();
    for i in 0..6u64 {
        small.invalidate(0x9000 + i * 0x100, 0x10, Event::PortWrite);
    }
    assert_eq!(event_number(&small, start, 0x9000, 0x10), None, "the log dropped it");
}

#[test]
fn a_kept_copy_claims_by_memory_the_chunks_published_under_another_base_before_its_stamp_only() {
    let p = Publications::default();
    // Published under `[texture+0x98]` = TEX; the descriptor's base is TEX + 0x100, so `claim_first` of it finds nothing.
    p.publish(TEX, TEX + 0x4000, 0x1000, 4, one());
    p.publish(TEX, TEX + 0x6000, 0x1000, 9, one());
    p.publish(TEX + 0x10_0000, TEX + 0x10_0000, 0x1000, 2, one());
    assert_eq!(p.claim_first(TEX + 0x100, &alive(&[3])), Claim::default());
    let copy = [(TEX + 0x100, 0x7000)];
    // Stamp 0: no order known, nothing claimed.
    assert_eq!(p.claim_held(&copy, 0, &alive(&[3])), Claim::default());
    // Stamp 5: only the chunk below it (before 4) is in the copy's bytes; the one at 9 is not, the one elsewhere is not.
    assert_eq!(p.claim_held(&copy, 5, &alive(&[3])), Claim { current: 1, lifetime_stale: 0, unproven: 0 });
    assert_eq!((p.pending(), p.counts().held_claims), (2, 1));
    // A stamp at the publication's `before` is not after the hook read it: not claimed.
    assert_eq!(p.claim_held(&copy, 9, &alive(&[3])), Claim::default());
    // Released memory is stale, never current.
    assert_eq!(p.claim_held(&copy, 10, &alive(&[8])), Claim { current: 0, lifetime_stale: 1, unproven: 0 });
    assert_eq!(p.pending(), 1);
}

#[test]
fn a_backing_is_kept_by_its_lifetime_and_mapping_not_by_its_writer_proof() {
    let b = DirectBacking { physical: 0x10_0000, len: 0x2000, lifetime: 3, exposure: 1 };
    // The title's CPU copy wrote it: writer unproven and exposure moved, the same allocation still; split at an alias edge.
    let w = |guest, physical, len, lifetime| BackingRun { guest, backing: DirectBacking { physical, len, lifetime, exposure: 4 }, writer_protected: false };
    assert!(lifetime_kept(b, &[w(TEX, 0x10_0000, 0x1000, 3), w(TEX + 0x1000, 0x10_1000, 0x1000, 3)], TEX, TEX + 0x2000));
    // The same run twice (two asked ranges over one view) is one run.
    assert!(lifetime_kept(b, &[w(TEX, 0x10_0000, 0x2000, 3), w(TEX, 0x10_0000, 0x2000, 3)], TEX, TEX + 0x2000));
    // Released and reused: a new lifetime.
    assert!(!lifetime_kept(b, &[w(TEX, 0x10_0000, 0x2000, 4)], TEX, TEX + 0x2000));
    // Remapped: other physical memory under the view.
    assert!(!lifetime_kept(b, &[w(TEX, 0x20_0000, 0x2000, 3)], TEX, TEX + 0x2000));
    // Partly unmapped.
    assert!(!lifetime_kept(b, &[w(TEX, 0x10_0000, 0x1000, 3)], TEX, TEX + 0x2000));
    assert!(!lifetime_kept(b, &[], TEX, TEX + 0x2000));
}

#[test]
fn the_guest_view_of_a_backing_is_a_direct_view_that_maps_it_whole() {
    let b = backing(0x10_1000, 0x1000, 3);
    // (direct and accessible, guest, size, physical)
    let views = [(false, 0x5000_0000, 0x4000, 0x10_0000), (true, 0x6000_0000, 0x1800, 0x10_0000), (true, 0x7000_0000, 0x4000, 0x10_0000)];
    assert_eq!(guest_view(views.into_iter(), b), Some((0x7000_1000, 0x7000_2000)), "not the non-direct view, not the one that ends inside it");
    assert_eq!(guest_view(views[..2].iter().copied(), b), None);
}

#[test]
fn a_chunk_raises_one_event_per_other_guest_view_of_its_physical_bytes() {
    use super::super::hook::alias_spans;
    // (guest, size, physical): A and B view the same 0x4000 bytes; C views other memory.
    let views = [(0x1000_0000, 0x4000, 0x80_0000), (0x2000_0000, 0x4000, 0x80_0000), (0x3000_0000, 0x4000, 0x90_0000)];
    assert_eq!(alias_spans(&views, 0x1000_1000, 0x1000), vec![(0x2000_1000, 0x1000)]);
    // Written through B: the event over A, never over C or B itself.
    assert_eq!(alias_spans(&views, 0x2000_0000, 0x4000), vec![(0x1000_0000, 0x4000)]);
    // No other view: nothing.
    assert_eq!(alias_spans(&views, 0x3000_0000, 0x4000), Vec::<(u64, u64)>::new());
    assert_eq!(alias_spans(&views, u64::MAX, 2), Vec::<(u64, u64)>::new(), "an end that overflows names nothing");
    // A chunk over the end of A spills into nothing else.
    assert_eq!(alias_spans(&views, 0x1000_3000, 0x2000), vec![(0x2000_3000, 0x1000)]);
}

#[test]
fn alias_events_retire_a_copy_made_through_the_other_view() {
    use crate::gpu::native_frame::copyfresh::Freshness;
    let t = Freshness::new();
    let stamp = t.latest();
    let views = [(0x1000_0000u64, 0x4000u64, 0x80_0000u64), (0x2000_0000, 0x4000, 0x80_0000)];
    crate::gpu::native_frame::streamnote::chunk_done_into(&t, 0x1000_0000, 0x1000);
    for (s, l) in super::super::hook::alias_spans(&views, 0x1000_0000, 0x1000) {
        t.invalidate(s, l, crate::gpu::native_frame::copyfresh::Event::StreamChunk);
    }
    assert!(t.changed_since(&[(0x2000_0000, 0x100)], stamp), "the copy at the alias is stale");
    assert!(!t.changed_since(&[(0x2000_1000, 0x100)], stamp), "past the chunk it is not");
    // The primary event is still named exactly once.
    assert_eq!(event_number(&t, stamp, 0x1000_0000, 0x1000), Some(stamp + 1));
}
