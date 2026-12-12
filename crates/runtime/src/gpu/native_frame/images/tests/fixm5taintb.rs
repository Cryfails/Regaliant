//! fixm5taintb (owner G271): the read sites the first pass left strict. In `--run-all` a read of bytes a refused or tainted writer owes
//! is a stand-in note beside `read_before_write`, never an `Err`, at the plane copy a draw samples (`preflight_side_plane`) and at the
//! sparse depth remap's source; strict and live keep every refusal. The note carries its writers' roots into the draw's and the
//! dispatch's taint (`note_stand_ins`). A clean writer names nothing.

use super::depthslice4::{DEPTH, attachment, db, empty, store_for, words};
use super::*;
use crate::gpu::native_frame::issue::seam::{Unrun, UnrunBook};

const BASE: u64 = 0x1040_0000_00;

/// The last layer of the rig's depth image as a T# with the swizzle mode `sw`.
fn tsharp(sw: u32) -> [u32; 8] {
    let mut last = words(DEPTH, 22, sw);
    last[3] = (last[3] & 0xfff) | (13 << 28) | (sw << 20);
    last[4] = 1 | (1 << 16);
    last[5] = 0;
    last
}

/// The plain-HTILE depth image of the depthfix test (z 3, one level): (store, base, its T# for one layer of two, HTILE range).
fn rig() -> (NativeImages, TargetSpec, DepthLayout, TextureSpec, GuestRange) {
    let mut regs = db(3, false, true, false);
    set(&mut regs, 0x28040, 3 | (24 << 4) | (1 << 29));
    set(&mut regs, 0x28008, 1 << 13);
    let (t, proof) = attachment(&regs).unwrap();
    let mut images = store_for(t, proof);
    images.unprove_shared(t.base);
    images.mark_depth_cover(t.base, 0, (0, 2), vk::ImageAspectFlags::DEPTH, Must::Whole);
    let spec = texture_spec(&tsharp(24)).unwrap();
    let htile = proof.depth.htile_layers((0, 1)).unwrap();
    (images, t, proof, spec, htile)
}

#[test]
fn a_plane_copy_of_bytes_a_tainted_writer_owes_is_a_run_all_taint_and_a_strict_refusal() {
    let arena = empty();
    for owed in [false, true] {
        for run_all in [false, true] {
            let (mut images, t, _, spec, htile) = rig();
            images.set_run_all(run_all);
            if owed {
                images.skipped_wrote(htile, false, &[]);
            }
            let got = images.preflight_side_plane(&arena, &spec).map(|_| ());
            let notes = images.take_stand_ins();
            let case = format!("owed {owed}, run_all {run_all}");
            match (owed, run_all) {
                (true, false) => assert_eq!(got, Err(hole::READ_BEFORE_WRITE), "{case}"),
                (true, true) => {
                    assert_eq!(got, Ok(()), "{case}");
                    assert_eq!(notes, [("stand_in:pre_draw_copy_owed".to_string(), t.base), (hole::READ_BEFORE_WRITE.to_string(), t.base)], "{case}");
                }
                // Must change nothing: a clean writer names nothing, in either mode.
                (false, _) => {
                    assert_eq!(got, Ok(()), "{case}");
                    assert!(notes.is_empty(), "{case}");
                }
            }
            if !(owed && run_all) {
                assert!(notes.is_empty(), "{case}");
            }
            images.active.surfaces.clear();
        }
    }
}

#[test]
fn a_plane_copy_level_a_refused_writer_owes_is_a_run_all_taint_and_every_other_refusal_stands() {
    let arena = empty();
    for run_all in [false, true] {
        // A layer of the copied range a refused writer owes (the ledger's own name for it).
        let (mut images, t, _, spec, _) = rig();
        images.set_run_all(run_all);
        images.refused_write_levels(t.base, 0, 0, (1, 1));
        let got = images.preflight_side_plane(&arena, &spec).map(|_| ());
        let notes = images.take_stand_ins();
        if run_all {
            assert_eq!(got, Ok(()));
            assert_eq!(notes.first().map(|n| n.0.as_str()), Some("stand_in:pre_draw_copy_owed"));
        } else {
            assert_eq!(got, Err(hole::READ_BEFORE_WRITE));
            assert!(notes.is_empty());
        }
        images.active.surfaces.clear();
        // Another refusal stands and leaves no note: another swizzle mode than the layout was written in, the owed bytes beside it.
        let (mut images, _, _, _, htile) = rig();
        images.set_run_all(run_all);
        images.skipped_wrote(htile, false, &[]);
        let bigger = texture_spec(&tsharp(27)).unwrap();
        // (The layout is proved before the owed bytes are looked at, in both modes: the same refusal order as before; fixm5depth names the
        // differing field of a refused sampled depth view, here the slice description, instead of the layout name.)
        assert_eq!(images.preflight_side_plane(&arena, &bigger).err(), Some(name::TEXTURE_DEPTH_VIEW_DESC), "run_all {run_all}");
        assert!(images.take_stand_ins().is_empty(), "run_all {run_all}");
        images.active.surfaces.clear();
        // The same refusal with nothing owed is the same in both modes.
        let (mut images, _, _, _, _) = rig();
        images.set_run_all(run_all);
        let bigger = texture_spec(&tsharp(27)).unwrap();
        assert_eq!(images.preflight_side_plane(&arena, &bigger).err(), Some(name::TEXTURE_DEPTH_VIEW_DESC), "clean, run_all {run_all}");
        assert!(images.take_stand_ins().is_empty());
        images.active.surfaces.clear();
    }
}

#[test]
fn a_remap_source_a_refused_writer_owes_is_a_run_all_taint_and_a_strict_refusal() {
    // The check `preserve_rectangle` makes of a non-plain depth source (`held_depth_texels`, `owed_ok = stand.on`).
    for run_all in [false, true] {
        let (mut images, t, proof, _, htile) = rig();
        images.set_run_all(run_all);
        images.skipped_wrote(htile, false, &[]);
        let range = proof.depth.range();
        let e = &images.active.surfaces[&t.base];
        let got = images.held_depth_texels(e, t.base, range, (0, 1), (0, 1), images.stand.on);
        assert_eq!(got, if run_all { Ok(true) } else { Err(hole::READ_BEFORE_WRITE) }, "run_all {run_all}");
        images.active.surfaces.clear();
    }
    // A clean source is no taint in either mode.
    let (mut images, t, proof, _, _) = rig();
    images.set_run_all(true);
    let e = &images.active.surfaces[&t.base];
    assert_eq!(images.held_depth_texels(e, t.base, proof.depth.range(), (0, 1), (0, 1), images.stand.on), Ok(false));
    images.active.surfaces.clear();
}

#[test]
fn an_owed_note_carries_the_roots_of_the_writer_into_the_taint_of_a_draw_and_a_dispatch() {
    // Both consumers drain the store through `note_stand_ins` (the draw's loop and the dispatch's), so one book test covers both.
    let draw = include_str!("../../draw.rs");
    let dispatch = include_str!("../../compute.rs");
    for (who, text) in [("draw", draw), ("dispatch", dispatch)] {
        assert!(text.contains("super::images::note_stand_ins(&mut cx.unrun, cx.images.take_stand_ins())"), "{who} drains through note_stand_ins");
        assert!(!text.contains("for (kind, addr) in cx.images.take_stand_ins()"), "{who} has no drain loop of its own");
    }
    let mut book = Unrun { run_all: true, cmd: 41, ..Unrun::default() };
    let mut unrun = UnrunBook::replay(&mut book);
    // A tainted writer (command 41) wrote the surface at BASE; another surface has no writer.
    unrun.taint_image(BASE, crate::gpu::native_frame::issue::taint::ALL);
    unrun.taint_begin();
    let notes = vec![
        ("stand_in:depth_texels_owed".to_string(), BASE),
        (hole::READ_BEFORE_WRITE.to_string(), BASE),
        ("stand_in:depth_restore_source_owed".to_string(), BASE),
        // Not owed: a stand-in of another kind, or a surface nothing wrote, carries none.
        ("stand_in:alias_copy".to_string(), BASE),
        ("stand_in:pre_draw_copy_owed".to_string(), BASE + 0x10_0000),
    ];
    crate::gpu::native_frame::images::note_stand_ins(&mut unrun, notes.clone());
    assert!(unrun.taint_finish(7));
    let cmds = &book.taint.cmds[&7];
    // The notes keep the order the store made them in.
    assert_eq!(cmds.iter().map(|r| r.kind.as_str()).collect::<Vec<_>>(), ["stand_in:depth_texels_owed", hole::READ_BEFORE_WRITE, "stand_in:depth_restore_source_owed", "stand_in:alias_copy", "stand_in:pre_draw_copy_owed"]);
    let roots: Vec<&[u64]> = cmds.iter().map(|r| r.roots.as_slice()).collect();
    assert_eq!(roots, [&[41][..], &[41][..], &[41][..], &[][..], &[][..]]);
    // The command is tainted by the writer: its origin is the writer.
    assert_eq!(book.taint.origin[&7].iter().copied().collect::<Vec<_>>(), [41]);
}
