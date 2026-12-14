//! fixlive6c: the never-held rule (`images/heldlevels.rs`) over frame-start holes and over the depth plane a target holds, and the stencil
//! plane's write ledger (`images/heldstencil.rs`): a plane nothing wrote is the arena's,
//! given to a buffer reader as it is and copied into the stencil aspect for a texture read. Each rule has its must-change-nothing case.

use super::*;
use ash::vk::Handle as _;
use super::refill::{Arn, entry, layout_of};
use super::depthslice4::{attachment, db, empty, store_for};
use crate::gpu::native_frame::images::guestsync::guest_plane;
use crate::gpu::native_frame::images::ledger::homes::Home;
use crate::gpu::native_frame::images::refill::heldlevels::{hole_owner, HoleOwner};
use crate::gpu::native_frame::images::refill::heldstencil::StencilServe;

pub(super) const BASE: u64 = 0x10_0000;
pub(super) const STENCIL_BASE: u64 = BASE + 0x100_0000;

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

/// Every name a target's creation, a clear or an alias can leave in `Entry::pending`, with the owner `hole_owner` gives it to a texture read through a T#
/// that enables compression (the strictest reader; fixlive6d's `Reader` splits the others). A surface that carried nothing owns `carry_incomplete`'s
/// cell (fixlive6d).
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
        (name::CARRY_INCOMPLETE, Cell),
        (hole::IMAGE_CONTENTS_UNPROVEN, Image),
        (hole::ARENA_GAP, Image),
        (name::IMAGE_GUEST_LAYOUT_UNKNOWN, Image),
        ("a_name_nobody_made", Image),
    ]
}

#[test]
fn fixlive6c_every_frame_start_hole_a_target_can_carry_has_one_owner() {
    let table = owners();
    let e = entry(BASE, layout_of(27, 56, 512, 512, 3, 2), vk::Format::R8G8B8A8_UNORM, Made::Color, 3, 2);
    for (n, owner) in &table {
        assert_eq!(hole_owner(n, META_TEXTURE, &e), *owner, "{n}");
    }
    let names: BTreeSet<&str> = table.iter().map(|(n, _)| *n).collect();
    assert_eq!(names.len(), table.len(), "a name is listed once");
    assert_eq!(table.iter().filter(|(_, o)| *o == HoleOwner::Cell).count(), 6, "the cell's names: a save hole or skipped writer, both spellings of a GPU write, two homes, no detile kernel, a carry that carried nothing");
}

#[test]
fn fixlive6c_a_targets_cell_owned_holes_are_served_like_any_never_held_level_and_the_images_keep_their_answer() {
    for (n, owner) in owners() {
        let (s, a) = target(&[n]);
        let asked = owner == HoleOwner::Cell;
        assert_eq!(s.never_held_mask(BASE, &s.active.surfaces[&BASE], META_TEXTURE), if asked { 0b110 } else { 0 }, "{n}");
        assert_eq!(s.serves_never_held(BASE, (1, 2), (0, 1), META_TEXTURE), asked, "{n}");
        assert_eq!(s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).is_some(), asked, "{n}");
        s_done(s);
    }
    // One hole of the image beside a cell's: the image's answer stands.
    let (s, a) = target(&[hole::READ_BEFORE_WRITE, name::TARGET_HTILE]);
    assert!(!s.serves_never_held(BASE, (1, 2), (0, 1), META_TEXTURE));
    assert!(s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).is_none());
    s_done(s);
    // The cell's own vouching still decides: a save hole under the cells keeps the view refused, whatever name the creation left.
    let (s, _) = target(&[hole::READ_BEFORE_WRITE]);
    let ss = s.active.surfaces[&BASE].slice.unwrap();
    let hole_arena = Arn::new(BASE, 4 * ss as usize).with_save_hole(GuestRange { base: BASE, len: 4 * ss }, "gpu_image_contents");
    assert!(s.never_held_cells(&hole_arena, BASE, (1, 2), (0, 2), META_TEXTURE).is_none());
    // A skipped writer's range, and a voided range, are not the arena's either.
    let (lo, hi) = (BASE, BASE + 4 * ss);
    let mut s = s;
    s.refills.voided.add(lo, hi);
    let (s2, a2) = target(&[hole::READ_BEFORE_WRITE]);
    assert!(s2.never_held_cells(&a2, BASE, (1, 2), (0, 2), META_TEXTURE).is_some(), "must change nothing: the same target with no voided range is served");
    assert!(s.never_held_cells(&a2, BASE, (1, 2), (0, 2), META_TEXTURE).is_none());
    s_done(s);
    s_done(s2);
    // Must change nothing: a target with no hole, and a texture, are asked as before (fixlive6, fixlive6b).
    let (s, a) = target(&[]);
    assert_eq!(s.never_held_cells(&a, BASE, (1, 2), (0, 2), META_TEXTURE).map(|c| c.len()), Some(4));
    s_done(s);
}

pub(super) fn s_done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

#[test]
fn fixlive6c_never_held_checks_the_guest_depth_route_of_a_bound_format() {
    use depth_formats::{DepthConv, DepthOffer, with_made_up_offer};
    use vk::{Format as F, ImageAspectFlags as A};
    let float_holders = DepthOffer { d32: true, d32_s8: true, ..DepthOffer::NONE };
    // The format of the image and the bytes the generic guest-depth reader can serve are distinct.
    for (z, stencil, offer, format, conv, guest_bytes) in [
        (1, false, DepthOffer::ALL, F::D16_UNORM, DepthConv::Exact, Some(2)),
        (3, true, DepthOffer::ALL, F::D32_SFLOAT_S8_UINT, DepthConv::Exact, Some(4)),
        (2, false, DepthOffer::ALL, F::X8_D24_UNORM_PACK32, DepthConv::Exact, None),
        (2, true, DepthOffer::ALL, F::D24_UNORM_S8_UINT, DepthConv::Exact, None),
        (2, false, float_holders, F::D32_SFLOAT, DepthConv::Unorm24InF32, Some(4)),
        (0, true, DepthOffer::ALL, F::S8_UINT, DepthConv::Exact, None),
        (0, true, float_holders, F::D32_SFLOAT_S8_UINT, DepthConv::StencilInCombined, None),
    ] {
        let mut regs = db(z, stencil, false, false);
        let z_info = ctx_reg(&regs, 0x28040) | (2 << 16);
        set(&mut regs, 0x28040, z_info);
        let (t, proof) = with_made_up_offer(offer, || attachment(&regs)).unwrap();
        assert_eq!((t.format, t.conv, proof.depth.is_some(), proof.stencil.is_some()),
            (format, conv, z != 0, stencil));
        let desc = target_desc(&t, true).unwrap();
        let mut e = entry(t.base, NativeLayout::for_game(&desc).unwrap(), t.format, Made::Depth, t.levels, t.layers);
        e.aspect = vkformat::image_aspects(t.format);
        e.depth_layout = Some(proof);
        e.stencil = proof.stencil.map(|p| { let r = p.range(); (r.base, r.len) });
        e.filled = (0, 0);
        assert_eq!(guest_plane(&e), guest_bytes.map(|bytes| (A::DEPTH, bytes)), "{format:?} {conv:?}");
        let mut s = NativeImages::new();
        s.surf_insert(t.base, e);
        let expected = if guest_bytes.is_some() { 0b110 } else { 0 };
        assert_eq!(s.never_held_mask(t.base, &s.active.surfaces[&t.base], META_TEXTURE), expected, "{format:?} {conv:?}");
        assert_eq!(s.serves_never_held(t.base, (1, 2), (0, 1), META_TEXTURE), guest_bytes.is_some(),
            "{format:?} {conv:?}");
        s_done(s);
    }
}

#[test]
fn fixlive6c_stencil_only_rebind_validates_only_the_present_plane() {
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
    use depth_formats::{DepthOffer, with_made_up_offer};
    use vk::{Format as F, ImageAspectFlags as A};
    let both = A::DEPTH | A::STENCIL;
    for (z, offer, format, view_aspect) in [
        (0, DepthOffer::ALL, F::S8_UINT, A::STENCIL),
        (0, DepthOffer { d32_s8: true, ..DepthOffer::NONE }, F::D32_SFLOAT_S8_UINT, A::STENCIL),
        (3, DepthOffer::ALL, F::D32_SFLOAT_S8_UINT, both),
    ] {
        with_made_up_offer(offer, || {
            let regs = db(z, true, false, false);
            let (t, proof) = attachment(&regs).unwrap();
            let mut s = store_for(t, proof);
            if z == 0 {
                s.depth_bindings.stencil_of.remove(&t.base);
            }
            let physical = vkformat::image_aspects(format);
            let cached_view = vk::ImageView::from_raw(0x500);
            let e = s.active.surfaces.get_mut(&t.base).unwrap();
            e.views.insert(ViewKey {
                ty: vk::ImageViewType::TYPE_2D.as_raw(), format: format.as_raw(),
                aspect: view_aspect.as_raw(), comps: [0; 4], levels: (0, 1), layers: (0, 1),
                min_lod: 0, slices: (0, 0), purpose: Purpose::Depth,
            }, cached_view);
            let mut rec = NoteRecorder::default();
            let arena = empty();
            let mut holes = HoleList::default();
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            let (surface, clear) = s.bind_depth(&mut io, &regs, false)
                .unwrap_or_else(|why| panic!("{format:?}, Z={z}: {why}"));
            assert!(clear.is_none());
            assert_eq!((surface.view, surface.format, surface.aspect, surface.image_aspect),
                (cached_view, format, view_aspect, physical));

            if z == 0 {
                s.depth_bindings.stencil_of.insert(t.base, t.base + 0x100_0000);
                assert_eq!(s.bind_depth(&mut io, &regs, false).err(), Some(name::SURFACE_ALIAS));
                s.depth_bindings.stencil_of.remove(&t.base);
            }

            let e = s.active.surfaces.get_mut(&t.base).unwrap();
            let stencil = e.stencil.take();
            assert_eq!(s.bind_depth(&mut io, &regs, false).err(), Some(name::TARGET_STENCIL_LAYOUT_CHANGED));
            if z != 0 {
                let e = s.active.surfaces.get_mut(&t.base).unwrap();
                e.stencil = stencil;
                e.range = None;
                assert_eq!(s.bind_depth(&mut io, &regs, false).err(), Some(name::TARGET_DEPTH_LAYOUT_CHANGED));
            }
            assert!(rec.0.is_empty());
            s_done(s);
        });
    }
}

#[test]
#[ignore = "needs the Vulkan device"]
fn fixlive6c_stencil_only_upload_and_held_rebind_on_the_device() {
    use crate::gpu::native_frame::issue::{arena::Written, barrier::VkRecorder, seam::fakes::{HoleList, OneRun}};
    use crate::gpu::vk::{VALIDATION_ERRORS, init};
    use depth_formats::{DepthOffer, current, held_with, with_made_up_offer};
    use std::sync::{Arc, atomic::Ordering};
    use vk::{BufferUsageFlags as B, Format as F, ImageAspectFlags as A};

    struct Source {
        raw: OneRun,
        stencil: Option<(SavedTexels, SavedPlaneLayouts)>,
    }

    impl Arena for Source {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> { self.raw.locate(r) }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> { self.raw.read(r, out) }
        fn save_hole(&self, r: GuestRange) -> Option<&str> { self.raw.save_hole(r) }
        fn gpu_plane_records<'a>(&'a self, base: u64, visit: &mut dyn FnMut(&'a SavedTexels, SavedPlaneLayouts)) {
            if let Some((texels, layout)) = self.stencil.as_ref().filter(|(t, _)| t.base == base) {
                visit(texels, *layout);
            }
        }
    }

    fn read(rec: &mut VkRecorder, s: &Surface, aspect: A, bytes: usize) -> Vec<u8> {
        let c = ctx();
        let (buffer, memory) = c.device_buffer(bytes as u64, B::TRANSFER_DST | B::TRANSFER_SRC).unwrap();
        let target = BufRef { buffer, offset: 0, len: bytes as u64 };
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(s.extent);
        rec.image_use(s.image, s.image_aspect, Use::TransferSrc);
        rec.buffer_use(target, Use::TransferDst);
        let mut actual = vec![0; bytes];
        unsafe {
            c.device.cmd_copy_image_to_buffer(rec.cmd(), s.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[copy]);
        }
        let result = rec.read_back(target, &mut actual);
        unsafe {
            c.device.destroy_buffer(buffer, None);
            c.device.free_memory(memory, None);
        }
        result.unwrap();
        actual
    }

    let run = |z, format| {
        let regs = db(z, true, false, false);
        let (t, layout) = attachment(&regs).unwrap();
        assert_eq!((t.format, t.samples, t.levels, t.layers), (format, 1, 1, 1));
        let (w, h) = (t.width, t.height);
        let stencil: Vec<u8> = (0..h).flat_map(|y| (0..w).map(move |x| (x * 7 + y * 11) as u8)).collect();
        let depth: Vec<u8> = (0..w * h).flat_map(|i| (((i % 251 + 1) as f32) / 256.0).to_le_bytes()).collect();
        let s_plane = layout.stencil.unwrap();
        let raw_plane = layout.depth.unwrap_or(s_plane);
        let range = raw_plane.range();
        let native = raw_plane.native_layout().unwrap();
        let mut raw = OneRun { base: range.base, bytes: vec![0; range.len as usize], save_holes: Vec::new() };
        native.tile_mip(if z == 0 { &stencil } else { &depth }, 0, 0, &mut raw.bytes).unwrap();
        // The combined control retains its ordinary raw depth and saved stencil sources.
        let saved_stencil = (z != 0).then(|| {
            let range = s_plane.range();
            raw.save_holes.push((range, name::TARGET_STENCIL.into()));
            let texels = SavedTexels {
                base: range.base, vkformat: F::R8_UINT.as_raw(), width: w, height: h,
                layers: 1, depth: 1, levels: 1, data: stencil.clone(),
            };
            let proof = SavedStencilLayout { sw_mode: s_plane.sw_mode(), bytes: range.len, htile: None };
            (texels, SavedPlaneLayouts { stencil: Some(proof), ..Default::default() })
        });
        let mut arena = Source { raw, stencil: saved_stencil };
        let mut images = NativeImages::new();
        let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        let mut holes = HoleList::default();
        let mut bind = |arena: &Source, rec: &mut VkRecorder| {
            let mut io = Io { arena, rec, holes: &mut holes };
            let (surface, clear) = images.bind_depth(&mut io, &regs, false).expect("bind depth target");
            let e = &images.active.surfaces[&t.base];
            assert!(clear.is_none() && !e.stencil_hole && e.pending.is_empty(), "{:?}", e.pending);
            surface
        };
        let both = A::DEPTH | A::STENCIL;
        let logical = if z == 0 { A::STENCIL } else { both };
        let physical = vkformat::image_aspects(format);
        let first = bind(&arena, &mut rec);
        assert_eq!((first.format, first.aspect, first.image_aspect), (format, logical, physical));
        assert_eq!(read(&mut rec, &first, A::STENCIL, stencil.len()), stencil, "first stencil upload: {format:?}, Z={z}");
        if z != 0 {
            assert_eq!(read(&mut rec, &first, A::DEPTH, depth.len()), depth, "combined depth upload");
        }

        // Change the arena's bytes without adding a writer. The held image must keep the old bytes.
        arena.raw.bytes.fill(0);
        if let Some((texels, _)) = &mut arena.stencil {
            texels.data.fill(0);
        }
        let held = bind(&arena, &mut rec);
        assert_eq!((held.image, held.view), (first.image, first.view));
        assert_eq!((held.format, held.aspect, held.image_aspect), (format, logical, physical));
        assert_eq!(read(&mut rec, &held, A::STENCIL, stencil.len()), stencil, "held stencil rebind: {format:?}, Z={z}");
        if z != 0 {
            assert_eq!(read(&mut rec, &held, A::DEPTH, depth.len()), depth, "held combined depth");
        }
    };

    init().expect("a Vulkan device with a graphics queue");
    let offer = current();
    let stencil = held_with(F::S8_UINT, &offer).expect("an offered stencil attachment format with transfer and sampling");
    let errors = VALIDATION_ERRORS.load(Ordering::Relaxed);
    run(0, stencil.format);
    if offer.d32_s8 {
        if offer.s8 {
            // Exercise the stencil-only logical view in a supported combined image as well.
            with_made_up_offer(DepthOffer { d32_s8: true, ..DepthOffer::NONE }, || run(0, F::D32_SFLOAT_S8_UINT));
        }
        run(3, F::D32_SFLOAT_S8_UINT);
    }
    assert_eq!(VALIDATION_ERRORS.load(Ordering::Relaxed), errors);
}

/// A depth image (D32 with a stencil plane of one byte a texel, mode 27, `layers` layers) at `BASE` and its stencil plane at `STENCIL_BASE`.
pub(super) fn depth_image(layers: u32, shape: impl FnOnce(&mut Entry)) -> (NativeImages, Arn) {
    let layout = layout_of(27, 56, 128, 128, 1, layers);
    let desc = SurfaceDesc { sw_mode: 27, format: 56, width: 128, height: 128, levels: 1, slices: layers, linear_pitch: None };
    let sdesc = SurfaceDesc { sw_mode: 27, format: 1, width: 128, height: 128, levels: 1, slices: layers, linear_pitch: None };
    let slayout = NativeLayout::for_game(&sdesc).expect("stencil layout");
    let mut e = entry(BASE, layout.clone(), vk::Format::D32_SFLOAT_S8_UINT, Made::Depth, 1, layers);
    e.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    e.depth_layout = Some(DepthLayout {
        depth: Some(depth_layout::PlaneLayout::from_native(BASE, desc, &layout, 1)),
        conv: depth_formats::DepthConv::Exact,
        stencil: Some(depth_layout::PlaneLayout::from_native(STENCIL_BASE, sdesc, &slayout, 1)),
    });
    e.stencil = Some((STENCIL_BASE, slayout.slice_size * u64::from(layers)));
    shape(&mut e);
    let mut s = NativeImages::new();
    s.surf_insert(BASE, e);
    s.depth_bindings.stencil_of.insert(STENCIL_BASE, BASE);
    (s, Arn::new(BASE, 0x200_0000))
}

pub(super) fn held(s: &NativeImages) -> bool {
    s.stencil_unwritten(BASE, &s.active.surfaces[&BASE])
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
        ("a draw attempted a write", Box::new(|s| { s.contents.ledger.attempted.insert((BASE, 0)); s.contents.ledger.stencil.insert((BASE, 0)); })),
        ("a draw's write was recorded", Box::new(|s| s.contents.ledger.record_levels(BASE, 0, 0, (0, 1)))),
        ("a stencil-only write was recorded", Box::new(|s| { s.mark_depth_cover(BASE, 0, (0, 1), vk::ImageAspectFlags::STENCIL, Must::Nothing); })),
        ("a writer was refused", Box::new(|s| { s.contents.ledger.refused.insert((BASE, 0, 1)); s.contents.ledger.stencil.insert((BASE, 0)); })),
        ("an earlier frame's book names the level", Box::new(|s| { s.contents.stencil_levels.insert(BASE, 1); })),
        ("a clear of the aspect", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().stencil_fill = Some(0))),
        ("a writer of unknown extent", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().incomplete = true)),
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
    // A write of the depth plane alone is a depth row only (fixlive6d, the per-aspect ledger): the plane stays never held.
    let (mut s, _a) = depth_image(2, |_| {});
    s.mark_depth_cover(BASE, 0, (0, 1), vk::ImageAspectFlags::DEPTH, Must::Nothing);
    assert!(held(&s), "a depth write is not a write of the stencil aspect");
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
    // The native aspect now owns the plain bytes and can write them back for the buffer reader.
    s.mark_depth_cover(t.base, 0, (0, 1), vk::ImageAspectFlags::STENCIL, Must::Nothing);
    assert_eq!(s.guest_sync_refusal_of(&arena, stencil), None);
    assert!(s.guest_sync_owed_of(&arena, stencil));
    s.active.surfaces.clear();
    // The plane HTILE carries is memory a buffer reads as stored (fixlive6d): nothing wrote it, so it is the arena's; a stencil row brings the refusal.
    let (t, d) = attachment(&db(3, true, true, false)).unwrap();
    assert!(t.stencil_tiled);
    let mut s = store_for(t, d);
    assert_eq!(s.guest_sync_refusal_of(&arena, GuestRange { base: t.stencil_base + 2, len: 1 }), None);
    s.mark_depth_cover(t.base, 0, (0, 1), vk::ImageAspectFlags::STENCIL, Must::Nothing);
    assert_eq!(s.guest_sync_refusal_of(&arena, GuestRange { base: t.stencil_base + 2, len: 1 }), Some(name::IMAGE_GUEST_DEPTH_UNSERVED));
    s.active.surfaces.clear();
}

#[test]
fn fixlive6c_a_stencil_planes_texture_read_is_served_when_the_plane_is_never_held_and_the_arena_vouches_for_it() {
    let (mut s, a) = depth_image(2, |_| {});
    assert!(s.serves_never_held_stencil(&a, BASE));
    // The plane's layout is the image's: the layout the serve detiles by has the plane's slice size.
    let plan = s.stencil_serve_plan(&a, BASE).expect("a plan");
    assert!(matches!(plan.0, StencilServe::Plain(_)));
    assert_eq!((plan.1, plan.2), (STENCIL_BASE, s.active.surfaces[&BASE].stencil.unwrap().1));
    // A buffer write over the plane is the refusal that is served; a write the image holds (the copy's stamp) is not one.
    let range = GuestRange { base: STENCIL_BASE, len: plan.2 };
    a.record_device_write(range);
    let e = &s.active.surfaces[&BASE];
    assert_eq!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_served = Some(a.stencil_copy_stamp());
    let e = &s.active.surfaces[&BASE];
    assert!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)).is_ok(), "the copy holds the write");
    a.record_device_write(GuestRange { base: range.base + range.len, len: 1 });
    assert!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)).is_ok(), "a write just beyond the plane leaves the copy current");
    // One newer byte makes the copy stale, even though the rest of the plane still has the copied bytes.
    a.record_device_write(GuestRange { base: STENCIL_BASE + 8, len: 1 });
    assert_eq!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    assert!(s.serves_never_held_stencil(&a, BASE), "the stale copy can be refilled");
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_served = Some(a.stencil_copy_stamp());
    let e = &s.active.surfaces[&BASE];
    assert!(e.check_stencil_read(&a, e.image, (0, 1), (0, 1)).is_ok(), "the refill holds the newer byte");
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
    // What the arena cannot vouch for is not served: a save hole over the plane, a held plane (a stencil row).
    let (s, _) = depth_image(2, |_| {});
    let hole_arena = Arn::new(BASE, 0x200_0000).with_save_hole(GuestRange { base: STENCIL_BASE, len: 16 }, "gpu_image_contents");
    assert!(!s.serves_never_held_stencil(&hole_arena, BASE));
    s_done(s);
    let (mut s, a) = depth_image(2, |_| {});
    s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
    assert!(!s.serves_never_held_stencil(&a, BASE));
    s_done(s);
    // (The entry's tiled flag is the bind's, not the plane's layout: the route follows the plane's HTILE, `fixlive6d`.)
    // Another image over the same memory that holds newer bytes: two homes, not served. Two homes is a query of the resource history
    // (da23fcafd): the other image's newer bytes are a published version of its own history, not a ledger level.
    let (mut s, a) = depth_image(2, |_| {});
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let mut holder = entry(STENCIL_BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1);
    holder.image = vk::Image::from_raw(0x77); // (`entry` gives a null image, and the history keys its versions by image)
    let image = holder.image;
    assert!(holder.range.is_some(), "`two_homes_at` skips an entry with no range");
    s.surf_insert(STENCIL_BASE, holder);
    s.contents.ledger.history.fixture_image_write(image, STENCIL_BASE);
    assert!(!s.serves_never_held_stencil(&a, BASE));
    s_done(s);
}

#[test]
fn fixlive6c_stencil_copy_overwrite_survives_the_arenas_write_reset() {
    let (mut s, a) = depth_image(2, |_| {});
    let (base, len) = s.active.surfaces[&BASE].stencil.unwrap();
    s.active.surfaces.get_mut(&BASE).unwrap().stencil_served = Some(a.stencil_copy_stamp());
    let frame = |frame| FrameStart { frame, changed: Default::default(), prev: Default::default(), memory: Default::default() };
    let read = |s: &NativeImages| {
        let e = &s.active.surfaces[&BASE];
        e.check_stencil_read(&a, e.image, (0, 1), (0, 1))
    };

    s.memory_written(GuestRange { base: base + len, len: 1 });
    s.begin_write_frame(&frame(1));
    assert_eq!(read(&s), Ok(base));

    // The old frame reported the overwrite. The new arena has the bytes, but no device-write record for them.
    s.memory_written(GuestRange { base: base + 8, len: 1 });
    s.begin_write_frame(&frame(2));
    assert!(!a.gpu_written(GuestRange { base, len }));
    assert_eq!(read(&s), Err(name::IMAGE_PLANE_BUFFER_WRITE));
    assert!(s.serves_never_held_stencil(&a, BASE));
    s_done(s);
}

#[test]
fn fixlive6c_a_successful_copy_seeds_each_layers_writeback_ownership() {
    use crate::gpu::native_frame::images::alias::stencil_home::{Mark, StencilLayer};
    use crate::gpu::native_frame::issue::arena::write_stamp;

    let (mut s, arena) = depth_image(2, |_| {});
    let written = GuestRange { base: STENCIL_BASE + 8, len: 4 };
    arena.record_device_write(written);
    s.memory_written(written);
    let copied_at = write_stamp();
    s.note_stencil_copy(BASE, arena.stencil_copy_stamp(), copied_at);
    let image = s.active.surfaces[&BASE].image.as_raw();
    for layer in 0..2 {
        assert_eq!(s.aliases.stencil_marks.peek(BASE, layer, image), Some(Mark::Equal(copied_at)));
    }

    s.mark_depth_cover(BASE, 0, (0, 1), vk::ImageAspectFlags::STENCIL, Must::Nothing);
    let e = &s.active.surfaces[&BASE];
    assert_eq!(s.stencil_layer_state(&arena, BASE, e, 0), StencilLayer::Image(None));
    assert_eq!(s.stencil_layer_state(&arena, BASE, e, 1), StencilLayer::Arena);
    s_done(s);
}

// ---- unit N20-DC2 (fixlist L13c): the slot stencil serve brings the memory to its newest bytes and serves every case of the plane ------------------

/// The route half of the stencil serve (`stencil_route_plan`) has no never-written test: a plane a draw wrote, an image whose writers are of unknown extent and a
/// plane a skipped writer may have changed all get the route the plane's layout gives, where `stencil_serve_plan` (the never-held serve) refuses them. Must change
/// nothing: a never-written plane gets the same route, base and length from both; memory the arena cannot vouch for (a save hole) gets none from either.
#[test]
fn n20dc2_the_stencil_route_plan_is_the_serve_plan_without_the_never_written_test() {
    let (s, a) = depth_image(2, |_| {});
    let serve = s.stencil_serve_plan(&a, BASE).expect("a never-written plane is served");
    let route = s.stencil_route_plan(&a, BASE, false).expect("and has its route");
    assert!(matches!((&serve.0, &route.0), (StencilServe::Plain(_), StencilServe::Plain(_))));
    assert_eq!((serve.1, serve.2), (route.1, route.2));
    assert_eq!((route.1, route.2), (STENCIL_BASE, s.active.surfaces[&BASE].stencil.unwrap().1));
    s_done(s);
    let (lo, hi) = (STENCIL_BASE, STENCIL_BASE + 64);
    type Case = (&'static str, Box<dyn Fn(&mut NativeImages)>);
    let cases: Vec<Case> = vec![
        ("a draw wrote the stencil aspect", Box::new(|s| { s.contents.ledger.record_levels(BASE, 0, 0, (0, 2)); s.contents.ledger.stencil.insert((BASE, 0)); })),
        ("a clear of the aspect", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().stencil_fill = Some(0))),
        ("a writer of unknown extent", Box::new(|s| s.active.surfaces.get_mut(&BASE).unwrap().incomplete = true)),
        ("a skipped writer is over the memory", Box::new(move |s| s.contents.ledger.homes.put(lo, hi, Home::Unknown(hole::READ_BEFORE_WRITE), 1))),
        ("a voided write is over the memory", Box::new(move |s| { s.refills.voided.add(lo, hi); })),
    ];
    for (what, change) in cases {
        let (mut s, a) = depth_image(2, |_| {});
        change(&mut s);
        assert!(s.stencil_serve_plan(&a, BASE).is_none(), "{what}: the never-held serve refuses");
        assert!(matches!(s.stencil_route_plan(&a, BASE, false), Some((StencilServe::Plain(_), STENCIL_BASE, _))), "{what}: the route is the plane's own");
        assert!(matches!(s.stencil_route_plan(&a, BASE, true), Some((StencilServe::Plain(_), STENCIL_BASE, _))), "{what}: carry changes nothing for a plain plane");
        s_done(s);
    }
    let (s, _) = depth_image(2, |_| {});
    let hole_arena = Arn::new(BASE, 0x200_0000).with_save_hole(GuestRange { base: STENCIL_BASE, len: 16 }, "gpu_image_contents");
    assert!(s.stencil_serve_plan(&hole_arena, BASE).is_none() && s.stencil_route_plan(&hole_arena, BASE, true).is_none());
    // No image and no stencil plane: no route.
    assert!(s.stencil_route_plan(&hole_arena, BASE + 0x4000_0000, true).is_none());
    s_done(s);
    let (s, a) = depth_image(2, |e| e.stencil = None);
    assert!(s.stencil_route_plan(&a, BASE, true).is_none());
    s_done(s);
}

/// Two homes (another image holds newer bytes of the plane's memory): the route has none until the other home was written back for this command under carry
/// (`carry_two_homes`), and then only for a carry caller. Must change nothing: a caller that does not carry (`carry` false) never passes it, and carry switched
/// off again takes the resolution away.
#[test]
fn n20dc2_the_stencil_route_plan_passes_two_homes_only_after_the_write_back_and_only_under_carry() {
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
    let (mut s, a) = depth_image(2, |_| {});
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let mut holder = entry(STENCIL_BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1);
    holder.image = vk::Image::from_raw(0x77);
    let image = holder.image;
    s.surf_insert(STENCIL_BASE, holder);
    s.contents.ledger.history.fixture_image_write(image, STENCIL_BASE);
    let len = s.active.surfaces[&BASE].stencil.unwrap().1;
    assert!(s.stencil_route_plan(&a, BASE, false).is_none(), "two homes, no carry");
    crate::gpu::native_frame::issue::seam::ImageStore::set_carry(&mut s, true);
    assert!(s.stencil_route_plan(&a, BASE, true).is_none(), "two homes, carry, not written back yet");
    let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
    s.carry_two_homes(&mut Io { arena: &a, rec: &mut rec, holes: &mut holes }, BASE, GuestRange { base: STENCIL_BASE, len });
    assert!(s.stencil_route_plan(&a, BASE, true).is_some(), "written back for this command");
    assert!(s.stencil_route_plan(&a, BASE, false).is_none(), "a caller that does not carry never passes two homes");
    crate::gpu::native_frame::issue::seam::ImageStore::set_carry(&mut s, false);
    assert!(s.stencil_route_plan(&a, BASE, true).is_none(), "carry off: no resolution");
    s_done(s);
}

/// `serve_newer_slot_stencil` serves nothing it cannot give and counts nothing then: carry off, an image with no stencil plane, no image, and memory the arena
/// cannot vouch for (a save hole) all answer Ok(false) with nothing recorded and no note of an owed plane. A two-homes plane over such memory has its other home
/// written back first and counted (`two_homes_owed`), and is still Ok(false). A device and a recorder serve the positive copy; that act is `serve_stencil_copy`'s,
/// the act `serve_never_held_stencil` runs and its tests cover.
#[test]
fn n20dc2_the_slot_stencil_serve_gives_what_it_can_and_counts_before_it_declines() {
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
    let hole_of = || Arn::new(BASE, 0x200_0000).with_save_hole(GuestRange { base: STENCIL_BASE, len: 16 }, "gpu_image_contents");
    let notes = |s: &mut NativeImages| s.take_stand_ins().into_iter().map(|(k, _)| k).collect::<Vec<_>>();
    // Carry off: nothing, whatever the plane.
    let (mut s, a) = depth_image(2, |_| {});
    let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
    assert_eq!(s.serve_newer_slot_stencil(&mut Io { arena: &a, rec: &mut rec, holes: &mut holes }, BASE), Ok(false));
    assert!(rec.0.is_empty() && notes(&mut s).is_empty());
    // Carry on: no image, no stencil plane, a save hole.
    crate::gpu::native_frame::issue::seam::ImageStore::set_carry(&mut s, true);
    assert_eq!(s.serve_newer_slot_stencil(&mut Io { arena: &a, rec: &mut rec, holes: &mut holes }, BASE + 0x4000_0000), Ok(false), "no image");
    let hole_arena = hole_of();
    assert_eq!(s.serve_newer_slot_stencil(&mut Io { arena: &hole_arena, rec: &mut rec, holes: &mut holes }, BASE), Ok(false), "a save hole");
    assert!(rec.0.is_empty(), "{:?}", rec.0);
    assert!(!notes(&mut s).iter().any(|k| k.contains("carry_contents")), "nothing served: no served-plane count");
    s_done(s);
    let (mut s, a) = depth_image(2, |e| e.stencil = None);
    crate::gpu::native_frame::issue::seam::ImageStore::set_carry(&mut s, true);
    assert_eq!(s.serve_newer_slot_stencil(&mut Io { arena: &a, rec: &mut rec, holes: &mut holes }, BASE), Ok(false), "no stencil plane");
    s_done(s);
    // Two homes over memory with a save hole: the other home is written back and counted, the plane is not served.
    let (mut s, _) = depth_image(2, |_| {});
    crate::gpu::native_frame::issue::seam::ImageStore::set_carry(&mut s, true);
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let mut holder = entry(STENCIL_BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Color, 1, 1);
    holder.image = vk::Image::from_raw(0x77);
    let image = holder.image;
    s.surf_insert(STENCIL_BASE, holder);
    s.contents.ledger.history.fixture_image_write(image, STENCIL_BASE);
    let hole_arena = hole_of();
    assert_eq!(s.serve_newer_slot_stencil(&mut Io { arena: &hole_arena, rec: &mut rec, holes: &mut holes }, BASE), Ok(false));
    assert!(notes(&mut s).iter().any(|k| k == "stand_in:two_homes_owed"), "the other home was written back and counted");
    s_done(s);
}
