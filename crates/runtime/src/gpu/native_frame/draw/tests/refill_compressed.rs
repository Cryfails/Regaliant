//! A write over a surface with DCC or HTILE (`images/refill.rs`, `refill_mark`): the draw lane's group that holds it ends at the next joining
//! draw, and the resolve that follows is refused by the name of what cannot be given, `image_guest_bytes_compressed`, before any instance
//! begins. The lane is the same as for any owed refill (the fake store reports the owed use and the refusal); a draw that owes nothing is
//! unchanged (`a_draw_that_owes_nothing_keeps_the_group_and_counts_no_break`).

use super::*;

#[test]
fn a_joined_draw_whose_use_is_a_compressed_surface_ends_the_group_and_is_refused_by_the_compressed_name() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(BASE0);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.lane.is_open());
    // A write left the cells of the surface the group holds owed; the surface is compressed: its resolve cannot serve them.
    r.imgs.owed_words.push(0x1000);
    r.imgs.fail_texture = Some("image_guest_bytes_compressed");
    assert_eq!(r.auto(&regs), Verdict::Skip("image_guest_bytes_compressed"));
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (1, 1, 1), "the first group only, ended, no second draw: {log:#?}");
    assert!(!r.lane.is_open());
    assert_eq!(r.lane.refill_breaks(), 1);
    assert!(r.imgs.watch.is_none(), "the refused resolve keeps no watch");
}

#[test]
fn a_draw_over_a_surface_nothing_wrote_to_is_not_refused_whatever_the_stores_refusal_would_be() {
    // Must change nothing: nothing owed, the group is joined, the store is not asked again (its refusal is not reached).
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(BASE0);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (1, 0, 2), "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 0);
    r.close();
}
