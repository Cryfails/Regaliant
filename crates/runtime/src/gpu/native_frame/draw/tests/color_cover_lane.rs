//! The colour DONT_CARE load through the whole draw lane (piece fixm6a1): a draw proved to overwrite its target whole opens the
//! pass with DONT_CARE, and every state that keeps an old byte keeps today's load, in live and in replay.

use super::*;

const BASE: u64 = 0x10d0980000;

fn first_load(r: &Rig) -> ColorLoad {
    r.passes.borrow()[0].colors[0].unwrap().1
}

/// A full-screen draw over a target whose old contents are unproven: replay and live both open DONT_CARE (no hole, no refusal).
#[test]
fn a_full_overwrite_of_an_unproven_target_opens_dont_care_in_replay_and_live() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for live in [false, true] {
        let mut r = rig();
        r.live = live;
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.imgs.start = vec![(BASE, hole::IMAGE_CONTENTS_UNPROVEN)];
        // The big-triangle stand-in is a position the engine knows (no fetch), so live proves it too.
        assert_eq!(r.auto(&regs_with(BASE)), Verdict::Done, "live {live}");
        assert_eq!(first_load(&r), ColorLoad::DontCare, "live {live}");
        let pass = r.passes.borrow()[0].clone();
        let (view, load) = pass.colors[0].unwrap();
        assert_eq!(load.attachment(view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, None).load_op, vk::AttachmentLoadOp::DONT_CARE);
        assert!(r.holes.0.is_empty(), "no hole is named for bytes the draw overwrites");
    }
}

#[test]
fn colorload_full_overwrite_survives_pass_break_but_a_partial_write_does_not() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for live in [false, true] {
        for full in [true, false] {
            let mut r = rig();
            r.live = live;
            script_textured(&mut r, 0x1000, 0x10_0100);
            r.imgs.start = vec![(BASE, hole::IMAGE_CONTENTS_UNPROVEN)];
            let mut first = regs_with(BASE);
            if !full {
                covpairs_scissor(&mut first, (0, 0, 1920, 2160));
                r.imgs.initialize_color(BASE, 0, Some((0, 0, 1920, 2160)));
            }
            assert_eq!(r.auto(&first), Verdict::Done);
            r.close();
            r.seq += 1;
            let mut blend = regs_with(BASE);
            blend_on(&mut blend);
            if full {
                assert_eq!(first_load(&r), ColorLoad::DontCare);
                assert_eq!(r.auto(&blend), Verdict::Done);
                assert_eq!(r.passes.borrow()[1].colors[0].unwrap().1, ColorLoad::Load);
                assert_eq!(proved_covers(&r, BASE)[1].1, Must::Nothing);
            } else {
                assert_eq!(r.auto(&blend), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
            }
        }
    }
}

#[test]
fn colorload_partial_opening_overwrites_allow_only_covered_blends() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let left = (0, 0, 1920, 2160);
    let right = (1920, 0, 3840, 2160);
    for live in [false, true] {
        for second_overwrite in [false, true] {
            let mut r = rig();
            r.live = live;
            script_textured(&mut r, 0x1000, 0x10_0100);
            r.imgs.start = vec![(BASE, hole::IMAGE_CONTENTS_UNPROVEN)];
            let mut first = regs_with(BASE);
            covpairs_scissor(&mut first, left);
            assert_eq!(r.auto(&first), Verdict::Done);
            assert_eq!((r.passes.borrow()[0].area, first_load(&r)), (left, ColorLoad::DontCare));
            r.close();
            r.seq += 1;

            let mut next = regs_with(BASE);
            covpairs_scissor(&mut next, if second_overwrite { right } else { left });
            if !second_overwrite { blend_on(&mut next); }
            assert_eq!(r.auto(&next), Verdict::Done);
            assert_eq!(r.passes.borrow()[1].colors[0].unwrap().1,
                if second_overwrite { ColorLoad::DontCare } else { ColorLoad::Load });
            r.close();
            r.seq += 1;

            let mut blend = regs_with(BASE);
            blend_on(&mut blend);
            if second_overwrite {
                assert_eq!(r.auto(&blend), Verdict::Done);
                assert_eq!(r.passes.borrow()[2].colors[0].unwrap().1, ColorLoad::Load);
            } else {
                assert_eq!(r.auto(&blend), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
            }
        }
    }
}

/// Must change nothing: every state that can keep an old byte keeps the load (here a proven image, so the load is LOAD).
#[test]
fn a_state_that_keeps_an_old_byte_keeps_the_load() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    type Edit = fn(&mut Regs);
    let edits: [(&str, Edit); 7] = [
        ("blend", |r| blend_on(r)),
        ("write mask", |r| set(r, 0x28238, 0x1)),
        ("rop3 xor", |r| set(r, 0x28808, 0x0066_0010)),
        ("kill enable", |r| set(r, 0x2880C, 1 << 6)),
        ("clip distance", |r| set(r, 0x2881C, 1)),
        ("user clip plane", |r| set(r, 0x28810, (1 << 19) | 1)),
        ("scissor smaller than the viewport", |r| covpairs_scissor(r, (0, 0, 3000, 2160))),
    ];
    for (what, edit) in edits {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.imgs.initialize_color(BASE, 0, None);
        let mut regs = regs_with(BASE);
        edit(&mut regs);
        let verdict = r.auto(&regs);
        // (A refused state is not drawn at all: the point is that no pass opens with DONT_CARE.)
        assert!(r.passes.borrow().iter().all(|p| p.colors.iter().flatten().all(|(_, l)| *l != ColorLoad::DontCare)), "{what}: {verdict:?}");
    }
}

/// A draw whose pass area is narrower than the cover and a blending draw over unproven bytes still refuses (the load of old
/// bytes nothing proved), exactly as before.
#[test]
fn a_blending_draw_over_unproven_bytes_still_refuses() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for live in [false, true] {
        let mut r = rig();
        r.live = live;
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.imgs.start = vec![(BASE, hole::IMAGE_CONTENTS_UNPROVEN)];
        let mut regs = regs_with(BASE);
        blend_on(&mut regs);
        assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
        assert!(r.passes.borrow().is_empty());
    }
}

/// The depth path's cover and this proof agree: a depth-tested draw (compare LESS) can drop a pixel, so its colour keeps the load.
#[test]
fn a_depth_tested_draw_keeps_the_colour_load() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(BASE, hole::IMAGE_CONTENTS_UNPROVEN)];
    let regs = regs_with_depth(BASE, 0x12, false);
    let _ = r.auto(&regs);
    assert!(r.passes.borrow().iter().all(|p| p.colors.iter().flatten().all(|(_, l)| *l != ColorLoad::DontCare)));
}

/// The depth and stencil tests as the game's DB_DEPTH_CONTROL words decode them (Z_ENABLE bit 1, ZFUNC bits 6:4, STENCIL_ENABLE bit 0,
/// BACKFACE_ENABLE bit 7, STENCILFUNC bits 10:8, STENCILFUNC_BF bits 22:20; function 7 is ALWAYS): only a compare that always passes, a
/// test that is off, or no plane proves the overwrite (rows 13, 15).
#[test]
fn depth_and_stencil_compares_from_the_registers_only_always_passes() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let pixel = StageCover::Pixel(Ok(coverproof::Pixel::test_mrt0()));
    let facts = |dctl: u32, stencil_plane: bool| {
        let regs = regs_with_depth(BASE, dctl, stencil_plane);
        let sel = ColorSelect::of(&regs, 1);
        let (tgt, f) = targets::decode(&regs, sel).unwrap();
        let state = state_of(&regs, &tgt, &f, sel, false).unwrap();
        color_cover::draw_facts(&regs, &state, &tgt, Some(&pixel), false).map(|_| ())
    };
    let bad = Err(color_cover::name::DEPTH_STENCIL_TEST);
    assert_eq!(facts(0, false), Ok(()), "no test");
    for func in 0..8u32 {
        let want = if func == 7 { Ok(()) } else { bad };
        assert_eq!(facts((1 << 1) | (func << 4), false), want, "ZFUNC {func}");
        // Stencil front face, with the back face off then with the back face on and the other compare ALWAYS.
        assert_eq!(facts(1 | (func << 8), true), want, "STENCILFUNC {func}");
        assert_eq!(facts(1 | (1 << 7) | (7 << 8) | (func << 20), true), want, "STENCILFUNC_BF {func}");
    }
    // The same stencil compares with the plane unbound or the test off cannot drop a pixel.
    assert_eq!(facts(1 | (1 << 8), false), Ok(()), "no stencil plane");
    assert_eq!(facts(1 << 8, true), Ok(()), "stencil test off");
}

/// Rows 20 to 22 at the draw's own cover (`cover_of`): split faces, a vertex count outside 3..=6, a line list or line polygon mode.
#[test]
fn the_draw_cover_refuses_split_faces_other_topologies_and_vertex_counts() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(BASE);
    let (vertex, pixel, _) = textured(0x1000, 0x10_0100);
    let mut stages = FakeStages(Rc::new(RefCell::new(Some(Ok((vertex, pixel))))), Rc::new(Cell::new(Instance::NoSlot)));
    let r = rig();
    let mem = StageMem { arena: &r.arena, images: &r.imgs, sub: None, shaders: None };
    let pair = stages.prepare(&regs, &mem).unwrap();
    let sel = ColorSelect::of(&regs, 1);
    let (tgt, f) = targets::decode(&regs, sel).unwrap();
    let state = state_of(&regs, &tgt, &f, sel, false).unwrap();
    assert!(cover_of(&pair, &regs, &Issue::Auto(3), 1, &state, &tgt, false, None).is_ok());
    assert_eq!(cover_of(&pair, &regs, &Issue::Auto(3), 1, &state, &tgt, true, None), Err(coverproof::name::STATE));
    for vertices in [0, 1, 2, 7, 12] {
        assert_eq!(cover_of(&pair, &regs, &Issue::Auto(vertices), 1, &state, &tgt, false, None), Err(coverproof::name::DRAW_KIND), "{vertices}");
    }
    let mut lines = state.clone();
    lines.topology = vk::PrimitiveTopology::LINE_LIST;
    assert_eq!(cover_of(&pair, &regs, &Issue::Auto(3), 1, &lines, &tgt, false, None), Err(coverproof::name::STATE));
    let mut wire = state.clone();
    wire.polygon_mode = vk::PolygonMode::LINE;
    assert_eq!(cover_of(&pair, &regs, &Issue::Auto(3), 1, &wire, &tgt, false, None), Err(coverproof::name::STATE));
    let mut points = state;
    points.topology = vk::PrimitiveTopology::POINT_LIST;
    assert_eq!(cover_of(&pair, &regs, &Issue::Auto(3), 1, &points, &tgt, false, None), Err(coverproof::name::STATE));
}
