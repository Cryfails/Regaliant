//! A draw that would join the open group while a use of the group owes a refill ends the group first (R18 step 2, `images/refill.rs`):
//! Vulkan records no transfer command inside a render pass instance, so the copy goes between two instances. The fake store reports the
//! uses the group asked for and which of them are owed (`Imgs::owed_words`, `Imgs::owed_targets`).

use super::*;

/// The guest base of the colour target the draws render into (`regs_with`).
const BASE0: u64 = 0x10d0980000;

/// `regs_with` plus the two raster-state fields `drawstate` requires set to 1 of every draw: PA_CL_VTE_CNTL.VTX_W0_FMT (bit 10, the
/// 1/w convention) and PA_SU_VTX_CNTL.PIX_CENTER (bit 0), and the four guard band factors at 1.0 (`drawstate::guard_band`).
fn regs_with(base: u64) -> Regs {
    let mut r = super::regs_with(base);
    set(&mut r, 0x28818, 0x43F);
    set(&mut r, 0x28BE4, 1);
    for a in [0x28BE8, 0x28BEC, 0x28BF0, 0x28BF4] {
        set(&mut r, a, 1f32.to_bits());
    }
    r
}

/// A first draw (opens the group), then `owe_after_first` (a write left cells owed), then a second draw of the same state.
fn two_draws_log(owe_after_first: impl FnOnce(&mut Rig)) -> (Rig, Vec<String>) {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(BASE0);
    assert_eq!(r.auto(&regs), Verdict::Done);
    owe_after_first(&mut r);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    (r, log)
}

fn at(log: &[String], prefix: &str) -> usize {
    log.iter().position(|l| l.starts_with(prefix)).unwrap_or_else(|| panic!("no `{prefix}` in {log:#?}"))
}

#[test]
fn a_joined_draw_whose_texture_owes_a_refill_ends_the_group_serves_it_then_begins_a_new_one() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (mut r, log) = two_draws_log(|r| r.imgs.owed_words.push(0x1000));
    // The first draw began the group; the second ends it, the resolve serves the cell, a new group begins: in that order.
    let first_begin = at(&log, "begin");
    let end = at(&log, "end");
    let refill = at(&log, "refill texture 0x1000");
    let second_begin = log.iter().rposition(|l| l.starts_with("begin")).unwrap();
    assert!(first_begin < end && end < refill && refill < second_begin, "{log:#?}");
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (2, 1, 2), "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 1);
    // What was served is not owed again: the next draw joins the new group.
    r.auto(&regs_with(BASE0));
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "refill")), (0, 1, 0), "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 1);
}

#[test]
fn a_target_that_owes_a_refill_ends_the_group_the_same_way() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (r, log) = two_draws_log(|r| r.imgs.owed_targets.push(BASE0));
    let end = at(&log, "end");
    let refill = at(&log, "refill target");
    let second_begin = log.iter().rposition(|l| l.starts_with("begin")).unwrap();
    assert!(end < refill && refill < second_begin, "{log:#?}");
    assert_eq!((count(&log, "begin"), count(&log, "end")), (2, 1), "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 1);
}

#[test]
fn a_draw_that_owes_nothing_keeps_the_group_and_counts_no_break() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (mut r, log) = two_draws_log(|_| {});
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw"), count(&log, "refill")), (1, 0, 2, 0), "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 0);
    r.close();
}

#[test]
fn a_refill_owed_an_image_the_group_does_not_hold_changes_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // Another texture's cell and another target's cell are owed: neither is a use of this group.
    let (mut r, log) = two_draws_log(|r| {
        r.imgs.owed_words.push(0x2000);
        r.imgs.owed_targets.push(0x10bf900000);
    });
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "refill")), (1, 0, 0), "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 0);
    r.close();
}

#[test]
fn every_group_breaks_for_its_own_debt_and_a_new_frame_counts_again() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(BASE0);
    r.auto(&regs);
    for _ in 0..2 {
        r.imgs.owed_words.push(0x1000);
        r.auto(&regs);
        r.auto(&regs);
    }
    assert_eq!(r.lane.refill_breaks(), 2);
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "refill")), (3, 2, 2), "{log:#?}");
    r.lane.begin_frame();
    assert_eq!(r.lane.refill_breaks(), 0);
}

#[test]
fn a_draw_that_began_a_group_is_not_counted_as_a_break() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // An owed cell met by the draw that opens the group is served by its resolve: the group was not open, nothing is added.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.owed_words.push(0x1000);
    assert_eq!(r.auto(&regs_with(BASE0)), Verdict::Done);
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "refill")), (1, 0, 1), "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 0);
    r.close();
}
