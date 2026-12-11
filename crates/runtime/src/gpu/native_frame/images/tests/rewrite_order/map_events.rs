//! Memory-map changes as events against held live images, and the prune at the flip (rows L1-trw-0005 and L1-trw-0006;
//! the rule is in `copyfresh/mapchange.rs`, the call in `mem::bump_gen`).
//!
//! Vulkan spec, `vkDestroyImage` valid usage: "All submitted commands that refer to image, either directly or via a VkImageView,
//! must have completed execution": the retire here is the existing one (`RetireGate`), nothing is freed in these tests.
//! The made-up map: a map call, an unmap call and a protect call are each `Freshness::map_changed(start, end)` (what `bump_gen`
//! gives the global table, the list test `mem::mapsites` checks the sites); a rewrite of the bytes is a port write.

use super::*;

fn ss() -> u64 {
    size()
}

#[test]
fn a_decommit_then_recommit_then_rewrite_inside_one_flip_retires_the_held_copy_at_its_next_use_not_at_the_flip() {
    let t = table();
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    // The title unmaps the pages of A (decommit), maps them again (zeroed pages), and its streaming code rewrites them: three calls.
    t.map_changed(A, A + ss());
    t.map_changed(A, A + ss());
    t.invalidate(A + 0x40, 0x100, Event::PortWrite);
    // No flip has run: the store has not even read the log.
    assert_eq!(s.freshness.fresh.pulls, 0);
    s.fresh_use(B);
    assert_eq!(image_of(&s, B), Some(0x22), "a range no map change touched is reused as it is");
    s.fresh_use(A);
    assert!(!held(&s, A), "retired at the use, before any flip");
    assert_eq!(s.retirement.doomed.len(), 1);
    assert_eq!(s.retirement.doomed[0].0.image, vk::Image::from_raw(0x11));
    assert_eq!(s.freshness.fresh.pulls, 0, "still no flip");
    // The use makes it again from the current bytes; the flip then judges the new copy by its stamp and leaves it.
    s.surf_insert(A, entry(A, 0x33));
    s.fresh_use(A);
    assert_eq!(s.fresh_flip().0, 0, "the made-again copy is newer than all three events");
    assert_eq!(image_of(&s, A), Some(0x33));
    assert!(held(&s, B));
    finish(s);
}

#[test]
fn a_map_change_alone_a_decommit_alone_and_a_protect_alone_each_retire_and_edges_of_the_range_are_exact() {
    // The first byte, the last byte, a change that covers it whole and one that starts before it: a copy is named.
    let named: &[(u64, u64)] = &[(A, A + 1), (A + ss() - 1, A + ss()), (A - 0x1000, A + 0x1000), (A, A + ss()), (A - 0x10_000, A + ss() + 0x10_000)];
    for &(from, to) in named {
        let t = table();
        let mut s = store(t, &[(A, 0x11)]);
        t.map_changed(from, to);
        s.fresh_use(A);
        assert!(!held(&s, A), "{from:#x}..{to:#x} names the copy");
        finish(s);
    }
    // Must change nothing: ends exactly at the start, starts exactly at the end, far away, and an empty call.
    let clear: &[(u64, u64)] = &[(A - 0x1000, A), (A + ss(), A + ss() + 0x1000), (0x7000_0000, 0x7001_0000), (A + 8, A + 8)];
    for &(from, to) in clear {
        let t = table();
        let mut s = store(t, &[(A, 0x11)]);
        t.map_changed(from, to);
        s.fresh_use(A);
        assert_eq!(image_of(&s, A), Some(0x11), "{from:#x}..{to:#x} does not name it");
        assert_eq!(s.fresh_flip().0, 0);
        assert_eq!(image_of(&s, A), Some(0x11));
        finish(s);
    }
}

#[test]
fn a_map_change_over_a_surface_a_command_wrote_is_applied_at_the_flip_not_at_a_use() {
    let t = table();
    let mut s = store(t, &[(A, 0x11)]);
    s.active.surfaces.get_mut(&A).unwrap().native_made = true;
    t.map_changed(A, A + ss());
    s.fresh_use(A);
    assert!(held(&s, A), "not under a command that may be recording into it");
    assert_eq!(s.fresh_flip().0, 1, "the flip retires it: its pages are other pages now");
    assert!(!held(&s, A));
    finish(s);
}

// ---- L1-trw-0006: the prune at the flip ----

#[test]
fn the_flip_prunes_what_no_held_copy_can_be_named_by_and_keeps_every_interval_newer_than_the_oldest_stamp() {
    let t = table();
    t.map_changed(0x4000_0000, 0x4000_1000);
    t.map_changed(0x4001_0000, 0x4001_1000);
    let mut s = store(t, &[(A, 0x11)]);
    assert_eq!(s.freshness.fresh.born_of(A), 2);
    t.map_changed(0x4002_0000, 0x4002_1000);
    t.map_changed(0x4003_0000, 0x4003_1000);
    assert_eq!(t.intervals(), 4);
    assert_eq!(s.fresh_flip().0, 0);
    assert_eq!(t.pruned_to(), 2, "the oldest stamp the store holds");
    assert_eq!(t.intervals(), 2, "the intervals numbered 3 and 4 stay, 1 and 2 are gone");
    assert_eq!(t.floor(), 0);
    // The copy is still named by a change after its stamp and by nothing else.
    t.map_changed(A + 0x10, A + 0x20);
    s.fresh_use(A);
    assert!(!held(&s, A));
    finish(s);
}

#[test]
fn a_copy_with_stamp_zero_blocks_the_prune_and_is_counted_and_the_prune_goes_on_when_it_is_gone() {
    let t = table();
    t.map_changed(0x3000_0000, 0x3000_1000);
    let mut s = store(t, &[(A, 0x11)]);
    // C is a copy no use of the store saw made: it has no stamp.
    s.surf_insert(C, entry(C, 0x33));
    assert_eq!(s.freshness.fresh.born_of(C), 0);
    for i in 0..5u64 {
        t.map_changed(0x4000_0000 + i * 0x1_0000, 0x4000_1000 + i * 0x1_0000);
    }
    s.fresh_flip();
    assert_eq!(t.pruned_to(), 0, "nothing is pruned");
    assert_eq!(t.intervals(), 6);
    let row = t.row();
    assert!(row.contains("copy_fresh_unseen_held=1") && row.contains("copy_fresh_prune_blocked=1"), "{row}");
    // A change over C retires it at the next flip; the flip after that prunes.
    t.map_changed(C, C + ss());
    assert_eq!(s.fresh_flip().0, 1);
    assert!(!held(&s, C) && held(&s, A));
    s.fresh_flip();
    assert!(t.row().contains("copy_fresh_unseen_held=0"));
    assert!(t.pruned_to() > 0, "{}", t.row());
    finish(s);
}

#[test]
fn a_store_that_holds_nothing_cannot_prune_past_another_stores_copy_and_a_dropped_store_holds_nothing_back() {
    let t = table();
    t.map_changed(0x4000_0000, 0x4000_1000);
    let mut x = store(t, &[(A, 0x11)]);
    let stamp = x.freshness.fresh.born_of(A);
    for i in 0..6u64 {
        t.map_changed(0x4001_0000 + i * 0x1_0000, 0x4001_1000 + i * 0x1_0000);
    }
    // Y holds nothing and flips: the table keeps what X's copy needs.
    let mut y = store(t, &[]);
    y.freshness.fresh.hold();
    y.fresh_flip();
    x.fresh_flip();
    assert_eq!(t.pruned_to(), stamp);
    assert!(t.row().contains("copy_fresh_holders=2"), "{}", t.row());
    finish(x);
    y.fresh_flip();
    assert!(t.row().contains("copy_fresh_holders=1"), "a dropped store is no holder: {}", t.row());
    assert!(t.pruned_to() > stamp, "Y alone: everything up to now");
    finish(y);
    assert!(t.row().contains("copy_fresh_holders=0"));
}

#[test]
fn a_store_that_is_not_a_live_engines_is_never_a_holder() {
    let t = table();
    let mut s = store(t, &[(A, 0x11)]);
    s.retirement.live_retire = false;
    let before = t.row();
    assert!(before.contains("copy_fresh_holders=1"), "the live store above registered at its first use");
    let mut cold = NativeImages::new();
    cold.freshness.fresh = Cursor::over(t);
    cold.fresh_use(A);
    cold.fresh_flip();
    assert!(t.row().contains("copy_fresh_holders=1"), "the replay store registered nothing: {}", t.row());
    finish(s);
    finish(cold);
}

#[test]
fn a_table_half_full_re_stamps_the_copies_no_event_named_so_the_prune_reaches_them_and_a_named_copy_is_retired_not_re_stamped() {
    let t: &'static Freshness = Box::leak(Box::new(Freshness::with_limit(8)));
    t.map_changed(0x4000_0000, 0x4000_1000);
    let mut s = store(t, &[(A, 0x11), (B, 0x22)]);
    assert_eq!(s.freshness.fresh.born_of(A), 1);
    // Four distinct changes elsewhere and one over B: the map is half full.
    for i in 0..4u64 {
        t.map_changed(0x4001_0000 + i * 0x1_0000, 0x4001_1000 + i * 0x1_0000);
    }
    t.map_changed(B + 8, B + 16);
    assert!(t.under_pressure());
    let now = t.latest();
    let (retired, _) = s.fresh_flip();
    assert_eq!(retired, 1, "B was named");
    assert!(held(&s, A) && !held(&s, B));
    assert_eq!(s.freshness.fresh.born_of(A), now, "A: judged unnamed as of the flip");
    assert_eq!(t.pruned_to(), now);
    assert_eq!(t.intervals(), 0, "every interval is at or below the oldest stamp now");
    assert_eq!(t.drops(), 0, "nothing was dropped whole");
    // The re-stamp claims nothing more: a change over A afterwards still names it.
    t.map_changed(A, A + 1);
    s.fresh_use(A);
    assert!(!held(&s, A));
    finish(s);
}

#[test]
fn a_table_under_half_full_leaves_the_stamps_as_they_are() {
    let t: &'static Freshness = Box::leak(Box::new(Freshness::with_limit(64)));
    t.map_changed(0x4000_0000, 0x4000_1000);
    let mut s = store(t, &[(A, 0x11)]);
    for i in 0..4u64 {
        t.map_changed(0x4001_0000 + i * 0x1_0000, 0x4001_1000 + i * 0x1_0000);
    }
    assert!(!t.under_pressure());
    s.fresh_flip();
    assert_eq!(s.freshness.fresh.born_of(A), 1, "no re-stamp without pressure");
    assert_eq!(t.pruned_to(), 1);
    assert_eq!(t.intervals(), 4);
    finish(s);
}

#[test]
fn seventy_thousand_distinct_map_events_with_a_flipping_store_never_drop_the_table_and_without_flips_one_drop_retires_the_copy() {
    const N: u64 = 70_000;
    let t = table();
    t.map_changed(0x2_0000_0000, 0x2_0000_1000);
    let mut s = store(t, &[(A, 0x11)]);
    for i in 0..N {
        t.map_changed(0x1_0000_0000 + i * 0x2000, 0x1_0000_0000 + i * 0x2000 + 0x1000);
        if i % 500 == 499 {
            s.fresh_flip();
        }
    }
    assert_eq!(t.floor(), 0, "the floor never rose: {}", t.row());
    assert_eq!(t.drops(), 0);
    assert!(t.intervals() < 40_000, "{}", t.intervals());
    s.fresh_use(A);
    assert_eq!(image_of(&s, A), Some(0x11), "the held copy was never rebuilt");
    finish(s);
    // The same events with no flip reach the limit: the table drops whole and the copy is rebuilt (the hitch the prune prevents).
    let u = table();
    u.map_changed(0x2_0000_0000, 0x2_0000_1000);
    let mut s = store(u, &[(A, 0x11)]);
    for i in 0..N {
        u.map_changed(0x1_0000_0000 + i * 0x2000, 0x1_0000_0000 + i * 0x2000 + 0x1000);
    }
    assert!(u.drops() >= 1 && u.floor() > 0);
    s.fresh_use(A);
    assert!(!held(&s, A), "one drop retires every held copy at once");
    finish(s);
}
