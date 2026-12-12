//! fixm5taint (owner G271): in `--run-all` a read of bytes a refused or tainted writer owes is a taint, never a refusal. Strict keeps the
//! refusal; a clean writer names nothing.

use super::depthslice4::{attachment, db, store_for};
use super::refill::Arn;
use super::*;

const BASE: u64 = 0x1040_0000_00;

/// The surfaces here hold null images: leave none for the store's drop to free on a device.
fn done(mut images: NativeImages) {
    images.active.surfaces.clear();
}

/// A held HTILE depth image touched this frame: (store, base, data range, HTILE range).
fn held() -> (NativeImages, u64, GuestRange, GuestRange) {
    let (t, d) = attachment(&db(3, false, true, true)).unwrap();
    let mut images = store_for(t, d);
    let frame = images.contents.frame_no;
    images.active.surfaces.get_mut(&t.base).unwrap().touched = frame;
    let meta = d.depth.htile_layers((0, 1)).expect("an HTILE depth plane");
    (images, t.base, d.depth.range(), meta)
}

#[test]
fn a_depth_read_of_bytes_a_tainted_writer_owes_taints_in_run_all_and_refuses_in_strict() {
    for (case, data, htile) in [("clean", false, false), ("data", true, false), ("htile", false, true), ("both", true, true)] {
        let (mut images, base, range, meta) = held();
        if data {
            images.homes_skipped_wrote(range);
        }
        if htile {
            images.homes_skipped_wrote(meta);
        }
        let e = &images.active.surfaces[&base];
        let owed = data || htile;
        let strict = images.held_depth_texels(e, base, range, (0, 1), (0, 1), false);
        assert_eq!(strict, if owed { Err(hole::READ_BEFORE_WRITE) } else { Ok(false) }, "{case}: strict");
        assert_eq!(images.check_held_depth_texels(e, base, range, (0, 1), (0, 1)), strict.map(|_| ()), "{case}: the strict check is the strict answer");
        assert_eq!(images.held_depth_texels(e, base, range, (0, 1), (0, 1), true), Ok(owed), "{case}: run-all");
        done(images);
    }
}

#[test]
fn a_depth_level_a_refused_writer_owes_taints_in_run_all_and_every_other_refusal_stands() {
    let (mut images, base, range, _) = held();
    images.contents.ledger.refused.insert((base, 0, 0));
    let e = &images.active.surfaces[&base];
    assert_eq!(images.held_depth_texels(e, base, range, (0, 1), (0, 1), false), Err(hole::READ_BEFORE_WRITE));
    assert_eq!(images.held_depth_texels(e, base, range, (0, 1), (0, 1), true), Ok(true));
    done(images);
    // A carry the frame did not touch stays refused in both modes, owed or not.
    let (mut images, base, range, meta) = held();
    images.homes_skipped_wrote(range);
    images.homes_skipped_wrote(meta);
    images.active.surfaces.get_mut(&base).unwrap().touched += 1;
    let e = &images.active.surfaces[&base];
    for owed_ok in [false, true] {
        assert_eq!(images.held_depth_texels(e, base, range, (0, 1), (0, 1), owed_ok), Err(name::CARRY_INCOMPLETE));
    }
    done(images);
    // A level incomplete from an earlier frame (no refused writer) stays refused too.
    let (mut images, base, range, _) = held();
    images.active.surfaces.get_mut(&base).unwrap().incomplete = true;
    let e = &images.active.surfaces[&base];
    for owed_ok in [false, true] {
        assert_eq!(images.held_depth_texels(e, base, range, (0, 1), (0, 1), owed_ok), Err(name::CARRY_INCOMPLETE));
    }
    done(images);
}

#[test]
fn a_raw_depth_source_a_skipped_writer_owes_is_a_run_all_taint_only() {
    let range = GuestRange { base: BASE, len: 0x400 };
    let owed = Err(hole::READ_BEFORE_WRITE);
    for run_all in [false, true] {
        let mut images = NativeImages::new();
        images.set_run_all(run_all);
        let arena = Arn::new(BASE, 0x400);
        assert_eq!(images.owed_raw_source(Ok(()), &arena, range), Ok(()));
        assert_eq!(images.owed_raw_source(owed, &arena, range), if run_all { Ok(()) } else { owed }, "run_all {run_all}");
        // A refusal of another name is never touched.
        assert_eq!(images.owed_raw_source(Err(name::IMAGE_MSAA_DEPTH), &arena, range), Err(name::IMAGE_MSAA_DEPTH));
        let notes = images.take_stand_ins();
        if run_all {
            assert_eq!(notes, [("stand_in:depth_restore_source_owed".to_string(), BASE), (hole::READ_BEFORE_WRITE.to_string(), BASE)]);
        } else {
            assert!(notes.is_empty());
        }
        // Newer contents the skipped writer's bytes do not cover stay refused in both modes (the source is not the arena's).
        let arena = Arn::new(BASE, 0x400);
        arena.record_device_write(range);
        assert_eq!(images.owed_raw_source(owed, &arena, range), owed);
        assert!(images.take_stand_ins().is_empty());
    }
}

#[test]
fn a_view_of_levels_a_refused_writer_owes_is_a_run_all_taint_for_any_image_kind() {
    // A colour T#'s levels 0..=3 with none filled: read_before_write when a refused writer owes one of them, else unfilled.
    let none = |_: u32| false;
    for (owed, expect) in [(true, hole::READ_BEFORE_WRITE), (false, name::TEXTURE_VIEW_UNFILLED)] {
        let refusal = view_levels_check((0, 0), 1, 3, false, true, none, |l| owed && l == 2).expect("unfilled levels");
        assert_eq!(refusal, expect);
        let mut strict = NativeImages::new();
        assert_eq!(strict.unfilled_view_or_taint(BASE, refusal), Err(expect));
        assert!(strict.take_stand_ins().is_empty());
        let mut all = NativeImages::new();
        all.set_run_all(true);
        assert_eq!(all.unfilled_view_or_taint(BASE, refusal), Ok(()));
        assert_eq!(all.take_stand_ins(), [("stand_in:view_unfilled_pattern".to_string(), BASE), (expect.to_string(), BASE)]);
    }
    // A view whose levels are filled makes no refusal and so no note (must change nothing).
    assert_eq!(view_levels_check((0, 3), 1, 3, false, true, none, |_| true), None);
}
