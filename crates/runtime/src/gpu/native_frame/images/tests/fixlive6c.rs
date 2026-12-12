//! fixlive6c: the never-held rule (`images/heldlevels.rs`) over a render target's frame-start holes, over a depth image with no guest layout (D24,
//! stencil-only: no bind or T# makes one), and the stencil plane's write ledger (`images/heldstencil.rs`): a plane nothing wrote is the arena's,
//! given to a buffer reader as it is and copied into the stencil aspect for a texture read. Each rule has its must-change-nothing case.

use super::*;
use super::refill::{Arn, entry, layout_of};
use super::depthslice4::{attachment, db, empty, store_for};
use crate::gpu::native_frame::images::guestsync::guest_plane;
use crate::gpu::native_frame::images::ledger::homes::Home;
use crate::gpu::native_frame::images::refill::heldlevels::{pending_owner, HoleOwner};

const BASE: u64 = 0x10_0000;
const STENCIL_BASE: u64 = BASE + 0x100_0000;

/// A store holding one RGBA8 render target at `base` (3 levels, `layers` layers, nothing filled) with the frame-start holes `pending`.
fn target(pending: &[&str]) -> (NativeImages, Arn) {
    let layout = layout_of(27, 56, 512, 512, 3, 2);
    let ss = layout.slice_size;
    let mut s = NativeImages::new();
    let mut e = entry(BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 3, 2);
    e.filled = (0, 0);
    e.pending = pending.iter().map(|n| n.to_string()).collect();
    s.surf_insert(BASE, e);
    (s, Arn::new(BASE, 4 * ss as usize))
}

/// Every name a target's creation, a clear or an alias can leave in `Entry::pending`, with the owner `pending_owner` gives it.
fn owners() -> Vec<(&'static str, HoleOwner)> {
    use HoleOwner::{Cell, Image};
    vec![
        (hole::READ_BEFORE_WRITE, Cell),
        (crate::gpu::native_frame::compute::refusal::DESC_GPU_WRITTEN_LOAD, Cell),
        (crate::gpu::native_frame::live::name::DESC_BLOCK_GPU_WRITTEN, Cell),
        (name::IMAGE_TWO_HOMES, Cell),
        (name::IMAGE_GPU_DETILE_UNAVAILABLE, Cell),
        (name::TARGET_DCC, Image),
        (name::TARGET_HTILE, Image),
        ("target_depth", Image),
        (name::TARGET_STENCIL, Image),
        (name::IMAGE_MSAA_DEPTH, Image),
        (name::IMAGE_DEPTH_CLEAR_QUEUE, Image),
        (name::TARGET_DEPTH_LAYOUT_CHANGED, Image),
        (name::GPU_IMAGE_SAVED_SPEC_DIFFERS, Image),
        (name::CARRY_INCOMPLETE, Image),
        (hole::IMAGE_CONTENTS_UNPROVEN, Image),
        (hole::ARENA_GAP, Image),
        (name::IMAGE_GUEST_LAYOUT_UNKNOWN, Image),
        ("a_name_nobody_made", Image),
    ]
}

#[test]
fn fixlive6c_every_frame_start_hole_a_target_can_carry_has_one_owner() {
    let table = owners();
    for (n, owner) in &table {
        assert_eq!(pending_owner(n), *owner, "{n}");
    }
    let names: BTreeSet<&str> = table.iter().map(|(n, _)| *n).collect();
    assert_eq!(names.len(), table.len(), "a name is listed once");
    assert_eq!(table.iter().filter(|(_, o)| *o == HoleOwner::Cell).count(), 5, "the cell's names: a save hole or skipped writer, both spellings of a GPU write, two homes, no detile kernel");
}

#[test]
fn fixlive6c_a_targets_cell_owned_holes_are_served_like_any_never_held_level_and_the_images_keep_their_answer() {
    for (n, owner) in owners() {
        let (s, a) = target(&[n]);
        let asked = owner == HoleOwner::Cell;
        assert_eq!(s.never_held_mask(BASE, &s.active.surfaces[&BASE]), if asked { 0b110 } else { 0 }, "{n}");
        assert_eq!(s.serves_never_held(BASE, (1, 2), (0, 1)), asked, "{n}");
        assert_eq!(s.never_held_cells(&a, BASE, (1, 2), (0, 2)).is_some(), asked, "{n}");
        s_done(s);
    }
    // One hole of the image beside a cell's: the image's answer stands.
    let (s, a) = target(&[hole::READ_BEFORE_WRITE, name::TARGET_HTILE]);
    assert!(!s.serves_never_held(BASE, (1, 2), (0, 1)));
    assert!(s.never_held_cells(&a, BASE, (1, 2), (0, 2)).is_none());
    s_done(s);
    // The cell's own vouching still decides: a save hole under the cells keeps the view refused, whatever name the creation left.
    let (s, _) = target(&[hole::READ_BEFORE_WRITE]);
    let ss = s.active.surfaces[&BASE].slice.unwrap();
    let hole_arena = Arn::new(BASE, 4 * ss as usize).with_save_hole(GuestRange { base: BASE, len: 4 * ss }, "gpu_image_contents");
    assert!(s.never_held_cells(&hole_arena, BASE, (1, 2), (0, 2)).is_none());
    // A skipped writer's range, and a voided range, are not the arena's either.
    let (lo, hi) = (BASE, BASE + 4 * ss);
    let mut s = s;
    s.refills.voided.add(lo, hi);
    let (s2, a2) = target(&[hole::READ_BEFORE_WRITE]);
    assert!(s2.never_held_cells(&a2, BASE, (1, 2), (0, 2)).is_some(), "must change nothing: the same target with no voided range is served");
    assert!(s.never_held_cells(&a2, BASE, (1, 2), (0, 2)).is_none());
    s_done(s);
    s_done(s2);
    // Must change nothing: a target with no hole, and a texture, are asked as before (fixlive6, fixlive6b).
    let (s, a) = target(&[]);
    assert_eq!(s.never_held_cells(&a, BASE, (1, 2), (0, 2)).map(|c| c.len()), Some(4));
    s_done(s);
}

fn s_done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

#[test]
fn fixlive6c_no_bind_or_view_makes_a_d24_or_a_stencil_only_image_and_none_is_asked() {
    // The depth bind: every (Z format, stencil) pair the register fields can say. Only D16, D32 and D32 with stencil are made; Z_24 (2), stencil
    // alone (0 with stencil) and D16 with stencil are refused at the bind by name, so no image of those formats is ever held.
    let mut made = BTreeSet::new();
    for z in 0..4 {
        for stencil in [false, true] {
            match depth_target_spec(&db(z, stencil, false, false)).map(|t| t.format) {
                Ok(f) => {
                    made.insert(f);
                    assert!(guest_plane(&{
                        let mut e = entry(BASE, layout_of(27, 56, 64, 64, 1, 1), f, Made::Depth, 1, 1);
                        e.aspect = vkformat::image_aspects(f);
                        e
                    }).is_some(), "{f:?}: a format a bind makes has a guest layout");
                }
                Err(why) => assert!(matches!(why, name::TARGET_UNBOUND | name::TARGET_FORMAT | name::TARGET_ZS_FORMAT), "z {z} stencil {stencil}: {why}"),
            }
        }
    }
    assert_eq!(made, BTreeSet::from([vk::Format::D16_UNORM, vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT]));
    // The formats no bind makes have no guest layout (`guest_plane`) and are not asked, whatever else holds.
    for format in [vk::Format::X8_D24_UNORM_PACK32, vk::Format::D24_UNORM_S8_UINT, vk::Format::S8_UINT] {
        let layout = layout_of(27, 56, 64, 64, 3, 1);
        let mut s = NativeImages::new();
        let mut e = entry(BASE, layout, format, Made::Depth, 3, 1);
        e.aspect = vkformat::image_aspects(format);
        e.filled = (0, 0);
        assert!(guest_plane(&e).is_none(), "{format:?}");
        s.surf_insert(BASE, e);
        assert_eq!(s.never_held_mask(BASE, &s.active.surfaces[&BASE]), 0, "{format:?}");
        assert!(!s.serves_never_held(BASE, (1, 2), (0, 1)), "{format:?}");
        s_done(s);
    }
}

/// A depth image (D32 with a stencil plane of one byte a texel, mode 27, `layers` layers) at `BASE` and its stencil plane at `STENCIL_BASE`.
fn depth_image(layers: u32, shape: impl FnOnce(&mut Entry)) -> (NativeImages, Arn) {
    let layout = layout_of(27, 56, 128, 128, 1, layers);
    let desc = SurfaceDesc { sw_mode: 27, format: 56, width: 128, height: 128, levels: 1, slices: layers, linear_pitch: None };
    let sdesc = SurfaceDesc { sw_mode: 27, format: 1, width: 128, height: 128, levels: 1, slices: layers, linear_pitch: None };
    let slayout = NativeLayout::for_game(&sdesc).expect("stencil layout");
    let mut e = entry(BASE, layout.clone(), vk::Format::D32_SFLOAT_S8_UINT, Made::Depth, 1, layers);
    e.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    e.depth_layout = Some(DepthLayout {
        depth: depth_layout::PlaneLayout::from_native(BASE, desc, &layout, 1),
        stencil: Some(depth_layout::PlaneLayout::from_native(STENCIL_BASE, sdesc, &slayout, 1)),
    });
    e.stencil = Some((STENCIL_BASE, slayout.slice_size * u64::from(layers)));
    shape(&mut e);
    let mut s = NativeImages::new();
    s.surf_insert(BASE, e);
    s.depth_bindings.stencil_of.insert(STENCIL_BASE, BASE);
    (s, Arn::new(BASE, 0x200_0000))
}

fn held(s: &NativeImages) -> bool {
    s.stencil_never_held(BASE, &s.active.surfaces[&BASE])
}

#[test]
fn fixlive6c_the_stencil_planes_write_ledger_names_every_writer_that_makes_the_plane_held() {
    let (s, _a) = depth_image(2, |_| {});
    assert!(held(&s), "nothing wrote the image: the plane is the arena's");
    s_done(s);
    // Each writer (a row of the depth image is a possible stencil write; a clear of the aspect; a writer of unknown extent; a skipped writer; a
    // voided write) makes the plane held; each case changes one thing.
    type Case = (&'static str, Box<dyn Fn(&mut NativeImages)>);
    let (lo, hi) = (STENCIL_BASE, STENCIL_BASE + 64);
    let cases: Vec<Case> = vec![
        ("a draw attempted a write", Box::new(|s| { s.contents.ledger.attempted.insert((BASE, 0)); })),
        ("a draw's write was recorded", Box::new(|s| s.contents.ledger.record_levels(BASE, 0, 0, (0, 1)))),
        ("a stencil-only write was recorded", Box::new(|s| { s.mark_depth_cover(BASE, 0, (0, 1), vk::ImageAspectFlags::STENCIL, Must::Nothing); })),
        ("a writer was refused", Box::new(|s| { s.contents.ledger.refused.insert((BASE, 0, 1)); })),
        ("an earlier frame's book names the level", Box::new(|s| { s.contents.written_levels.insert(BASE, 1); })),
        ("a clear of the aspect", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().stencil_fill = Some(0))),
        ("a writer of unknown extent", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().incomplete = true)),
        ("the plane is carried by HTILE", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().stencil_tiled = true)),
        ("a multisampled image", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().samples = 4)),
        ("a skipped writer is over the memory", Box::new(move |s| s.contents.ledger.homes.put(lo, hi, Home::Unknown(hole::READ_BEFORE_WRITE), 1))),
        ("a voided write is over the memory", Box::new(move |s| { s.refills.voided.add(lo, hi); })),
        ("the image has no stencil plane", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().stencil = None)),
    ];
    for (what, change) in cases {
        let (mut s, _a) = depth_image(2, |_| {});
        change(&mut s);
        assert!(!held(&s), "{what}");
        s_done(s);
    }
    // A write of the depth plane alone is a row of the image too: the ledger takes it as a possible stencil write (the conservative side).
    let (mut s, _a) = depth_image(2, |_| {});
    s.mark_depth_cover(BASE, 0, (0, 1), vk::ImageAspectFlags::DEPTH, Must::Nothing);
    assert!(!held(&s));
    s_done(s);
}

#[test]
fn fixlive6c_a_buffer_reader_of_a_stencil_plane_nothing_wrote_is_given_the_arenas_bytes() {
    let plain = db(3, true, true, true);
    let (t, d) = attachment(&plain).unwrap();
    assert!(!t.stencil_tiled);
    let mut s = store_for(t, d);
    let arena = empty();
    let stencil = GuestRange { base: t.stencil_base + 2, len: 1 };
    assert_eq!(s.guest_sync_refusal_of(&arena, stencil), None, "the plane is the arena's: no refusal");
    // A stencil write is a row: the plane is the image's and the refusal is back.
    s.mark_depth_cover(t.base, 0, (0, 1), vk::ImageAspectFlags::STENCIL, Must::Nothing);
    assert_eq!(s.guest_sync_refusal_of(&arena, stencil), Some(name::IMAGE_GUEST_DEPTH_UNSERVED));
    s.active.surfaces.clear();
    // Must change nothing: the plane HTILE carries is not plain memory, never held or not.
    let (t, d) = attachment(&db(3, true, true, false)).unwrap();
    assert!(t.stencil_tiled);
    let s = store_for(t, d);
    assert_eq!(s.guest_sync_refusal_of(&arena, GuestRange { base: t.stencil_base + 2, len: 1 }), Some(name::IMAGE_GUEST_DEPTH_UNSERVED));
    let mut s = s;
    s.active.surfaces.clear();
}

#[test]
fn fixlive6c_a_stencil_planes_texture_read_is_served_when_the_plane_is_never_held_and_the_arena_vouches_for_it() {
    let (mut s, a) = depth_image(2, |_| {});
    assert!(s.serves_never_held_stencil(&a, BASE));
    // The plane's layout is the image's: the layout the serve detiles by has the plane's slice size.
    let plan = s.stencil_serve_plan(&a, BASE).expect("a plan");
    assert_eq!((plan.1, plan.2), (STENCIL_BASE, s.active.surfaces[&BASE].stencil.unwrap().1));
    // A buffer write over the plane is the refusal that is served; a write the image holds (the copy's stamp) is not one.
    let range = GuestRange { base: STENCIL_BASE, len: plan.2 };
    a.record_device_write(range);
    let e = &s.active.surfaces[&BASE];
    assert_eq!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_served = Some(crate::gpu::native_frame::issue::arena::write_stamp());
    let e = &s.active.surfaces[&BASE];
    assert!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)).is_ok(), "the copy holds the write");
    // A buffer write newer than the copy is a new refusal.
    a.record_device_write(range);
    let e = &s.active.surfaces[&BASE];
    assert_eq!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    // Must change nothing: a copy is not a proof for memory the image never took (the stamp is none), and the absorbed rule is as before.
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_served = None;
    let e = &s.active.surfaces[&BASE];
    assert_eq!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_absorbed = true;
    let e = &s.active.surfaces[&BASE];
    assert!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)).is_ok());
    s_done(s);
    // What the arena cannot vouch for is not served: a save hole over the plane, a held plane (a stencil row), a plane HTILE carries.
    let (s, _) = depth_image(2, |_| {});
    let hole_arena = Arn::new(BASE, 0x200_0000).with_save_hole(GuestRange { base: STENCIL_BASE, len: 16 }, "gpu_image_contents");
    assert!(!s.serves_never_held_stencil(&hole_arena, BASE));
    s_done(s);
    let (mut s, a) = depth_image(2, |_| {});
    s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
    assert!(!s.serves_never_held_stencil(&a, BASE));
    s_done(s);
    let (s, a) = depth_image(2, |e| e.stencil_tiled = true);
    assert!(!s.serves_never_held_stencil(&a, BASE));
    s_done(s);
    // Another image over the same memory that holds newer bytes: two homes, not served.
    let (mut s, a) = depth_image(2, |_| {});
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    s.surf_insert(STENCIL_BASE, entry(STENCIL_BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1));
    s.contents.ledger.record_levels(STENCIL_BASE, 0, 0, (0, 1));
    assert!(!s.serves_never_held_stencil(&a, BASE));
    s_done(s);
}
