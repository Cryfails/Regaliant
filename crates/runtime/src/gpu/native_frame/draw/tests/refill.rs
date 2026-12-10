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

// ---------------------------------------------------------------------------------------------
// R18 step 4: the storage route, the route of a descriptor a shader wrote, and what cannot be served before the pass
// ---------------------------------------------------------------------------------------------

#[test]
fn a_storage_image_that_owes_a_refill_ends_the_group_before_the_copy() {
    let mut r = storing_rig(true);
    let mut regs = regs_with(BASE0);
    set(&mut regs, 0x2880C, 1 << 12);
    set(&mut regs, 0x28800, 1);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.imgs.owed_words.push(0x1234);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    let end = at(&log, "end");
    let refill = at(&log, "refill texture 0x1234");
    let second_begin = log.iter().rposition(|l| l.starts_with("begin")).unwrap();
    assert!(end < refill && refill < second_begin, "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 1);
    // Owing nothing, the next draw joins.
    r.auto(&regs);
    r.close();
    assert_eq!(r.lane.refill_breaks(), 1);
}

/// A pixel stage whose image and sampler a shader wrote (the device resolves them into the bind block, `an_image_and_a_sampler_a_shader_wrote...`).
fn script_gpu_written(r: &mut Rig) {
    use resolve::{Chain, Kind, Op, Src};
    r.live = true;
    r.ring = 1;
    r.joins.set(true);
    let (_, ps, mut named) = textured(0x1000, 0x10_0100);
    let mut vs = io(0xaa, vec![bind(0, BindingKind::SgprData)], vec![]);
    vs.sgpr_pc = Some(0);
    named.retain(|(stage, _)| *stage != GfxStage::Vertex);
    let mut ps = ps.unwrap();
    let words = |n: u32| (0..n).map(|k| Src::Chain(Chain { base: 0x10_0000, ops: vec![Op::Deref32(4 * k)] })).collect::<Vec<_>>();
    ps.gpu_res = vec![GpuRes { res: 0, kind: Kind::Image, words: words(8), table: false, written: false }, GpuRes { res: 1, kind: Kind::Sampler, words: words(4), table: false, written: false }];
    *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
    r.store = Store(Ok(bindless_program(named, vec![(GfxStage::Pixel, 0, 7), (GfxStage::Pixel, 1, 8)], vec![])));
}

#[test]
fn a_descriptor_a_shader_wrote_has_the_slots_served_before_the_pass_and_a_later_debt_ends_the_group() {
    let mut r = rig();
    script_gpu_written(&mut r);
    let regs = regs_with(BASE0);
    r.imgs.owed_slots = true;
    assert_eq!(r.auto(&regs), Verdict::Done);
    // The draw that opens the group serves what the slots owe before the instance begins, and it is no break.
    let log = r.take();
    assert!(at(&log, "slots") < at(&log, "refill slots") && at(&log, "refill slots") < at(&log, "begin"), "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 0);
    // Nothing owed: the next draw joins the group (asks the store once more, no copy).
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "refill")), (0, 0, 0), "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 0);
    // A write left a cell in the view of a slot owed: the draw that would join ends the group, the new group serves it before it begins.
    r.imgs.owed_slots = true;
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    let end = at(&log, "end");
    let refill = at(&log, "refill slots");
    let begin = log.iter().rposition(|l| l.starts_with("begin")).unwrap();
    assert!(end < refill && refill < begin, "{log:#?}");
    assert_eq!(r.lane.refill_breaks(), 1);
    r.close();
}

#[test]
fn a_slot_cell_that_cannot_be_given_refuses_the_draw_by_name_before_any_instance_begins() {
    let mut r = rig();
    script_gpu_written(&mut r);
    r.imgs.owed_slots = true;
    r.imgs.fail_slots = Some("image_refill_depth_range");
    assert_eq!(r.auto(&regs_with(BASE0)), Verdict::Skip("image_refill_depth_range"));
    let log = r.take();
    assert!(count(&log, "begin ") == 0 && count(&log, "draw") == 0 && count(&log, "refill") == 0 && !r.lane.is_open(), "{log:#?}");
    // The refused resolve keeps no watch: the uses of a later resolve (a dispatch's) are not piled onto it.
    assert!(r.imgs.watch.is_none());
}

#[test]
fn a_draw_without_a_shader_written_descriptor_never_asks_for_the_slots() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.owed_slots = true;
    assert_eq!(r.auto(&regs_with(BASE0)), Verdict::Done);
    let log = r.take();
    assert_eq!((count(&log, "slots"), count(&log, "refill")), (0, 0), "{log:#?}");
    r.close();
}

#[path = "refill_compressed.rs"]
mod compressed;
