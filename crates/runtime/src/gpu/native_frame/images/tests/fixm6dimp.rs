// A depth plane that a shader stored through a colour T# and the game binds as depth again keeps one proven depth image
// (`depth_lend.rs`): the export lends the HTILE-backed depth image, the bind takes it back. The reproduction (a written colour image
// at an HTILE-backed depth base, no lend) refuses by name `target_depth_storage_changed` (`PlaneLayout::colour_source`); with the lend
// the preflight passes, and every field of the HTILE (`Htile`), the layers, a writer of the HTILE bytes and the device's
// depth-range offer keep their own refusals. The copies themselves are `views.rs` (`the_depth_plane_copy_round_trips_*`,
// `a_lent_htile_depth_*`: the device halves, restore then read back, layers and D32S8). The store of these tests holds fake
// image handles, so it is never dropped (its `Drop` would destroy them on the device).
use super::*;
use crate::gpu::native_frame::issue::seam::FrameStart;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use crate::gpu::native_frame::images::ledger::homes::Home;
use ash::vk::Handle as _;

const DEPTH: u64 = 0x1040_0000_00;
const STENCIL: u64 = 0x1040_8000_00;
const META: u64 = 0x1041_0000_00;
const DEPTH_IMAGE: u64 = 0x11;
const COLOUR_IMAGE: u64 = 0x22;

/// A 64x64 depth target (`z`: DB_Z_INFO.FORMAT, 1 = Z_16, 3 = Z_32_FLOAT), HTILE at `meta` with the pipe alignment bit as asked.
fn db(z: u32, stencil: bool, htile: bool, meta: u64, pipe_aligned: bool) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, (63 << 16) | 63);
    set(&mut r, 0x28040, z | (24 << 4) | (u32::from(htile) << 29));
    // TILE_STENCIL_DISABLE (bit 29) set with a stencil plane: the plane is its own memory, the only stencil plane the export takes.
    set(&mut r, 0x28044, u32::from(stencil) | (24 << 4) | (u32::from(stencil) << 29));
    set(&mut r, 0x28ABC, u32::from(pipe_aligned) << 18);
    for (low, high, base) in [
        (0x28048, 0x28068, DEPTH), (0x28050, 0x28070, DEPTH),
        (0x2804C, 0x2806C, STENCIL), (0x28054, 0x28074, STENCIL),
        (0x28014, 0x28078, meta),
    ] {
        set(&mut r, low, (base >> 8) as u32);
        set(&mut r, high, (base >> 40) as u32);
    }
    r
}

fn attachment(r: &Regs) -> (TargetSpec, DepthLayout) {
    let t = depth_target_spec(r).unwrap();
    let meta = t.compressed.then(|| htile_bind(r, &t));
    let stencil = t.stencil.then(|| stencil_bytes(&t, ctx_reg(r, 0x28044), t.stencil_base)).transpose().unwrap();
    (t, DepthLayout::for_target(&t, meta.as_ref(), stencil).unwrap())
}

fn depth_entry(t: TargetSpec, proof: DepthLayout) -> Entry {
    let desc = target_desc(&t, true).unwrap();
    let layout = NativeLayout::for_game(&desc).unwrap();
    let mut e = refill::entry(t.base, layout, t.format, Made::Depth, 1, t.layers);
    (e.width, e.height, e.samples, e.aspect) = (t.width, t.height, t.samples, vkformat::image_aspects(t.format));
    e.depth_layout = Some(proof);
    e.image = vk::Image::from_raw(DEPTH_IMAGE);
    e
}

/// The colour image of the depth plane's T# (format 22 R32_FLOAT, 7 R16_UNORM), written by a store.
fn colour_entry(t: &TargetSpec, code: u32) -> Entry {
    let tex = texture_spec(&[
        (DEPTH >> 8) as u32, ((DEPTH >> 40) as u32 & 0xff) | (code << 20) | (3 << 30),
        15 | (63 << 14) | (1 << 31), 4 | (5 << 3) | (6 << 6) | (7 << 9) | (24 << 20) | (9 << 28), 0, 0, 0, 0,
    ]).unwrap();
    let mut e = refill::entry(DEPTH, tex.layout.unwrap(), tex.format, Made::Texture, 1, t.layers);
    (e.width, e.height, e.native_made) = (64, 64, true);
    e.image = vk::Image::from_raw(COLOUR_IMAGE);
    e
}

/// A store that is never dropped (fake image handles).
struct Store(ManuallyDrop<NativeImages>);
impl Deref for Store {
    type Target = NativeImages;
    fn deref(&self) -> &NativeImages { &self.0 }
}
impl DerefMut for Store {
    fn deref_mut(&mut self) -> &mut NativeImages { &mut self.0 }
}

/// A store whose depth image was exported to the colour image of the T# (`depth_plane_to_colour`): the depth image is lent when
/// `lend`, buried as the earlier route did when not.
fn exported(t: TargetSpec, proof: DepthLayout, code: u32, lend: bool) -> Store {
    let mut im = Store(ManuallyDrop::new(NativeImages::new()));
    im.refills.transfer_caps = Some(TransferCaps::of_device(true));
    let depth = depth_entry(t, proof);
    im.surf_insert(DEPTH, colour_entry(&t, code));
    if lend {
        im.lend_depth(DEPTH, depth);
    } else {
        im.bury(depth);
    }
    im
}

fn htile_of(proof: DepthLayout) -> GuestRange {
    proof.htile_range().expect("an HTILE-backed layout")
}

/// -01..-03: D32, D16 and D32 with an untiled stencil plane, HTILE on: the lent image passes the preflight where the earlier route
/// refused (-07, the reproduction: no lend, the same store).
#[test]
fn fixm6dimp_a_lent_htile_depth_plane_passes_where_the_colour_source_refused() {
    for (z, stencil, code) in [(3, false, 22), (1, false, 7), (3, true, 22)] {
        let (t, proof) = attachment(&db(z, stencil, true, META, true));
        let without = exported(t, proof, code, false);
        assert_eq!(without.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "z {z} stencil {stencil}: the reproduction");
        let lent = exported(t, proof, code, true);
        assert_eq!(lent.depth_bindings.lent.len(), 1);
        assert_eq!(lent.preflight_imports(&t, proof), Ok(()), "z {z} stencil {stencil}: lent back");
        assert!(lent.retirement.graveyard.is_empty(), "the lent image is not buried");
    }
}

/// -04, -11: a plain plane is not lent (its import already works): buried as before, no lend, the preflight as before.
#[test]
fn fixm6dimp_a_plain_depth_plane_is_not_lent_and_changes_nothing() {
    for (z, code) in [(3, 22), (1, 7)] {
        let (t, proof) = attachment(&db(z, false, false, META, true));
        let im = exported(t, proof, code, true);
        assert!(im.depth_bindings.lent.is_empty());
        assert_eq!(im.retirement.graveyard.len(), 1);
        assert_eq!(im.preflight_imports(&t, proof), Ok(()));
        assert!(!im.lend_matches(&t, proof, DEPTH, &im.active.surfaces[&DEPTH]));
    }
}

/// -06: a bind whose HTILE base or stencil flag differs from the lent image's is a real storage change: refused by
/// the earlier route's name. -05: a colour image of another layer count is not the lent image's plane.
#[test]
fn fixm6dimp_a_bind_with_another_htile_or_layer_count_does_not_take_the_lend() {
    let (t, proof) = attachment(&db(3, false, true, META, true));
    let im = exported(t, proof, 22, true);
    // (A bind with the other pipe alignment has no proof to compare: its HTILE extent is unproven, `htile_stride`.)
    let mut no_stencil_tiles = db(3, false, true, META, true);
    set(&mut no_stencil_tiles, 0x28044, (24 << 4) | (1 << 29));
    for (what, other) in [("base", db(3, false, true, META + 0x10000, true)), ("stencil flag", no_stencil_tiles)] {
        let (t2, p2) = attachment(&other);
        assert_ne!(p2, proof, "{what} differs");
        assert_eq!(im.preflight_imports(&t2, p2), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "{what}");
    }
    let mut two = exported(t, proof, 22, true);
    two.active.surfaces.get_mut(&DEPTH).unwrap().layers = 2;
    assert!(!two.lend_matches(&t, proof, DEPTH, &two.active.surfaces[&DEPTH]), "a colour image grown past the lent depth image");
    let mut other_image = exported(t, proof, 22, true);
    other_image.active.surfaces.get_mut(&DEPTH).unwrap().image = vk::Image::from_raw(0x33);
    assert_eq!(other_image.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "another colour image at the base");
}

/// -08: a recorded write or a skipped writer over the HTILE bytes since the lend drops it (the earlier refusal stands); a metadata
/// fill held in `refills.meta` does not (`meta_clear` applies it after the import). A write recorded BEFORE the lend in the frame
/// is the lend's baseline, not a change.
#[test]
fn fixm6dimp_a_writer_of_the_htile_after_the_lend_drops_it_but_a_held_fill_does_not() {
    let (t, proof) = attachment(&db(3, false, true, META, true));
    let meta = htile_of(proof);
    let end = meta.base + meta.len;
    let mut fill = exported(t, proof, 22, true);
    fill.refills.meta.add(meta.base, end, 0);
    assert_eq!(fill.preflight_imports(&t, proof), Ok(()), "a held metadata fill");
    let mut wrote = exported(t, proof, 22, true);
    wrote.contents.ledger.homes.put(meta.base, end, Home::Arena, 1 << 40);
    assert_eq!(wrote.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "a recorded write over the HTILE");
    let mut skipped = exported(t, proof, 22, true);
    skipped.contents.ledger.homes.put(meta.base, end, Home::Unknown(hole::READ_BEFORE_WRITE), 1 << 40);
    assert_eq!(skipped.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "a skipped writer");
    // A write put before the lend is its baseline; a later write over the same bytes changes the stamp.
    let mut before = Store(ManuallyDrop::new(NativeImages::new()));
    before.refills.transfer_caps = Some(TransferCaps::of_device(true));
    before.contents.ledger.homes.put(meta.base, end, Home::Arena, 5);
    before.surf_insert(DEPTH, colour_entry(&t, 22));
    before.lend_depth(DEPTH, depth_entry(t, proof));
    assert_eq!(before.preflight_imports(&t, proof), Ok(()), "a write before the lend is the baseline");
    before.contents.ledger.homes.put(meta.base, meta.base + 0x100, Home::Arena, 9);
    assert_eq!(before.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "a write after it");
}

fn frame(prev: PrevWrites, changed: &[u64], frame: usize) -> FrameStart {
    FrameStart { frame, changed: Arc::new(changed.iter().copied().collect()), prev, memory: Arc::default() }
}

/// -13 (the NARROW point 2): the HTILE stamp is checked at EVERY frame start a lend is carried through, not only in the lend's frame.
/// A write recorded in the frame that ended, a skipped writer, an unknown writer of the frame, a refused command's range over the
/// HTILE and a changed save block under it each drop the lend; a clean frame carries it with a fresh baseline, and a write in the
/// frame it was carried into drops it for the binds of that frame. Must change nothing: a clean carry keeps the lend and its memory.
#[test]
fn fixm6dimp_every_frame_a_lend_is_carried_through_is_checked() {
    let (t, proof) = attachment(&db(3, false, true, META, true));
    let meta = htile_of(proof);
    let end = meta.base + meta.len;
    let clean = || frame(PrevWrites::default(), &[], 1);
    // A clean frame: carried, again and again; the bytes of the lend stay.
    let mut im = exported(t, proof, 22, true);
    for n in 1..=3 {
        im.carry_lends(&clean());
        assert_eq!((im.depth_bindings.lent.len(), im.retirement.graveyard.len()), (1, 0), "clean frame {n}");
        assert_eq!(im.preflight_imports(&t, proof), Ok(()), "clean frame {n}");
    }
    assert_eq!(im.lent_bytes(), 64 * 64 * 4);
    // A write in the frame it was carried into: the binds of that frame refuse, the next frame start buries it.
    im.contents.ledger.homes.put(meta.base, meta.base + 0x40, Home::Arena, 7);
    assert_eq!(im.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "a write in a carried frame");
    im.carry_lends(&clean());
    assert_eq!((im.depth_bindings.lent.len(), im.retirement.graveyard.len(), im.lent_bytes()), (0, 1, 0), "buried at the frame start");
    // The same write in the lend's own frame is dropped at its frame start too (it was never carried clean).
    let mut same = exported(t, proof, 22, true);
    same.contents.ledger.homes.put(meta.base, end, Home::Arena, 1 << 40);
    same.carry_lends(&clean());
    assert_eq!(same.depth_bindings.lent.len(), 0);
    let mut skipped = exported(t, proof, 22, true);
    skipped.contents.ledger.homes.put(meta.base, end, Home::Unknown(hole::READ_BEFORE_WRITE), 1 << 40);
    skipped.carry_lends(&clean());
    assert_eq!(skipped.depth_bindings.lent.len(), 0, "a skipped writer");
    let mut unknown = exported(t, proof, 22, true);
    unknown.carry_lends(&frame(PrevWrites { unknown_writer: true, ..PrevWrites::default() }, &[], 1));
    assert_eq!(unknown.depth_bindings.lent.len(), 0, "an unknown writer of the frame");
    let mut ranges = RangeSet::default();
    ranges.add(meta.base + 0x10, meta.base + 0x20);
    let mut refused = exported(t, proof, 22, true);
    refused.carry_lends(&frame(PrevWrites { ranges: Arc::new(ranges), ..PrevWrites::default() }, &[], 1));
    assert_eq!(refused.depth_bindings.lent.len(), 0, "a refused command's range over the HTILE");
    let mut elsewhere = RangeSet::default();
    elsewhere.add(meta.base + meta.len + 0x10_0000, meta.base + meta.len + 0x10_1000);
    let mut apart = exported(t, proof, 22, true);
    apart.carry_lends(&frame(PrevWrites { ranges: Arc::new(elsewhere), ..PrevWrites::default() }, &[], 1));
    assert_eq!(apart.depth_bindings.lent.len(), 1, "a range elsewhere changes nothing");
    let mut changed = exported(t, proof, 22, true);
    changed.carry_lends(&frame(PrevWrites::default(), &[meta.base & !0xffff], 1));
    assert_eq!(changed.depth_bindings.lent.len(), 0, "a changed save block under the HTILE");
    let mut far = exported(t, proof, 22, true);
    far.carry_lends(&frame(PrevWrites::default(), &[(meta.base + meta.len + 0x100_0000) & !0xffff], 1));
    assert_eq!(far.depth_bindings.lent.len(), 1, "a changed block elsewhere changes nothing");
}

/// -14 (the NARROW point 4): the memory of a lend and its earliest free. The bytes a lend keeps are the depth aspect (plus one byte a
/// texel of a stencil aspect) of every layer; the colour image of the plane retired frees the lend at once; a plain plane keeps
/// nothing.
#[test]
fn fixm6dimp_the_memory_of_a_lend_is_counted_and_freed_when_the_colour_image_goes() {
    for (z, stencil, layers, code, want) in [(3, false, 1u32, 22, 64 * 64 * 4), (1, false, 1, 7, 64 * 64 * 2), (3, true, 1, 22, 64 * 64 * 5), (3, false, 4, 22, 64 * 64 * 4 * 4)] {
        let (t1, p1) = attachment(&db(z, stencil, true, META, true));
        let (t, proof) = if layers == 1 { (t1, p1) } else { (TargetSpec { layers, ..t1 }, p1.resized(layers).expect("room for the layers")) };
        let mut im = exported(t, proof, code, true);
        assert_eq!(im.lent_bytes(), want, "z {z} stencil {stencil} layers {layers}");
        let colour_image = im.active.surfaces[&DEPTH].image;
        // Another image's retire at another base, and the right base with another image, free nothing.
        im.drop_lend_of_colour(DEPTH + 0x1000, colour_image);
        im.drop_lend_of_colour(DEPTH, vk::Image::from_raw(0x99));
        assert_eq!(im.depth_bindings.lent.len(), 1);
        im.retire(DEPTH);
        assert_eq!((im.depth_bindings.lent.len(), im.lent_bytes()), (0, 0), "the colour image is retired: the lend goes with it");
        assert_eq!(im.retirement.graveyard.len(), 2, "the colour image and the lent depth image, both for the recorder");
    }
    let (t, proof) = attachment(&db(3, false, false, META, true));
    let plain = exported(t, proof, 22, true);
    assert_eq!(plain.lent_bytes(), 0, "a plain plane keeps no second image");
}

/// -15: every plane kind the export takes reaches the preflight the same way: D32, D16 and D32S8 (untiled stencil plane with its own
/// 8-bit colour image written), one layer and several. The lent depth plane passes; the stencil plane, plain, passes by its own proof;
/// the same stores with no lend refuse by name (the HTILE-backed depth plane).
#[test]
fn fixm6dimp_every_plane_kind_the_export_takes_is_lent_back() {
    for (z, stencil, layers, code) in [(3, false, 1u32, 22), (1, false, 1, 7), (3, true, 1, 22), (3, false, 2, 22), (3, false, 8, 22), (1, false, 3, 7)] {
        let (t1, p1) = attachment(&db(z, stencil, true, META, true));
        let (t, proof) = if layers == 1 { (t1, p1) } else { (TargetSpec { layers, ..t1 }, p1.resized(layers).expect("room for the layers")) };
        let mut with = exported(t, proof, code, true);
        let mut without = exported(t, proof, code, false);
        if stencil {
            let splane = proof.plane(DsPlane::Stencil).expect("a stencil plane");
            assert!(splane.is_plain(), "the exported stencil plane is not HTILE-tiled");
            for im in [&mut with, &mut without] {
                let mut s = refill::entry(splane.range().base, splane.remap_reference_layout().unwrap(), vk::Format::R8_UINT, Made::Texture, 1, 1);
                s.native_made = true;
                im.surf_insert(splane.range().base, s);
                im.depth_bindings.stencil_of.insert(t.stencil_base, t.base);
            }
        }
        assert_eq!(with.preflight_imports(&t, proof), Ok(()), "z {z} stencil {stencil} layers {layers}: lent back");
        assert_eq!(without.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "z {z} stencil {stencil} layers {layers}: no lend");
    }
}

/// -09: the device's depth-range offer (made-up reports): D32 without `VK_EXT_depth_range_unrestricted` keeps its own refusal, D16
/// does not need it, and with the offer both pass.
#[test]
fn fixm6dimp_the_device_depth_range_offer_keeps_its_refusal_for_a_lent_plane() {
    for (z, code, offered, want) in [
        (3, 22, false, Err(IMAGE_REFILL_DEPTH_RANGE)), (3, 22, true, Ok(())), (1, 7, false, Ok(())), (1, 7, true, Ok(())),
    ] {
        let (t, proof) = attachment(&db(z, false, true, META, true));
        let mut im = exported(t, proof, code, true);
        im.refills.transfer_caps = Some(TransferCaps::of_device(offered));
        assert_eq!(im.preflight_imports(&t, proof), want, "z {z} offered {offered}");
    }
}

/// -12: the take-back, the refused bind's give-back (`put_back_planes`) and the sweep. A lend whose colour image is still the image
/// at the base lives on; one whose colour image is gone is buried at the next frame start.
#[test]
fn fixm6dimp_restore_relend_and_sweep() {
    let (t, proof) = attachment(&db(3, false, true, META, true));
    let mut im = exported(t, proof, 22, true);
    let colour = im.take_surface(DEPTH).unwrap();
    assert!(im.restore_lent(DEPTH));
    assert_eq!(im.active.surfaces[&DEPTH].image, vk::Image::from_raw(DEPTH_IMAGE));
    assert_eq!(im.depth_bindings.lent.len(), 0);
    // The bind is refused: the colour image goes back, the depth image is lent again, nothing is buried.
    assert_eq!(im.put_back_planes(vec![(DEPTH, PlaneOf::Depth, colour)], "x"), "x");
    assert_eq!((im.active.surfaces[&DEPTH].image, im.depth_bindings.lent.len(), im.retirement.graveyard.len()), (vk::Image::from_raw(COLOUR_IMAGE), 1, 0));
    im.sweep_lends();
    assert_eq!((im.depth_bindings.lent.len(), im.retirement.graveyard.len()), (1, 0), "the colour image is still the image at the base");
    // Finished: the lend is the store's.
    let colour = im.take_surface(DEPTH).unwrap();
    assert!(im.restore_lent(DEPTH));
    im.lend_done(DEPTH);
    assert!(im.depth_bindings.lent.is_empty());
    drop(colour);
    // The colour image replaced: the lend is buried.
    let mut gone = exported(t, proof, 22, true);
    gone.active.surfaces.get_mut(&DEPTH).unwrap().image = vk::Image::from_raw(0x44);
    gone.sweep_lends();
    assert_eq!((gone.depth_bindings.lent.len(), gone.retirement.graveyard.len()), (0, 1));
    // Unknown writers and decommitted memory drop every lend.
    let mut unknown = exported(t, proof, 22, true);
    unknown.drop_all_lends();
    assert_eq!((unknown.depth_bindings.lent.len(), unknown.retirement.graveyard.len()), (0, 1));
    let mut decommit = exported(t, proof, 22, true);
    let htile = htile_of(proof);
    decommit.drop_lends_meeting(&|r| r.is_some_and(|(b, l)| b < htile.base + htile.len && htile.base < b + l));
    assert_eq!(decommit.depth_bindings.lent.len(), 0);
}

// ---------------------------------------------------------------------------------------------
// fixm6dimp3: every level, layer and the HTILE-tiled stencil plane
// ---------------------------------------------------------------------------------------------

/// A bind of 64x64 whose stencil plane HTILE tiles (DB_STENCIL_INFO.TILE_STENCIL_DISABLE clear, RDNA2 gfx103 register database bit 29).
fn db_tiled(z: u32, meta: u64) -> Regs {
    let mut r = db(z, true, true, meta, true);
    set(&mut r, 0x28044, 1 | (24 << 4));
    r
}

/// The 8-bit colour image of the stencil plane the export makes (one layer per depth layer), at the stencil base.
fn stencil_colour(proof: DepthLayout, layers: u32) -> Entry {
    let splane = proof.plane(DsPlane::Stencil).expect("a stencil plane");
    let mut s = refill::entry(splane.range().base, splane.remap_reference_layout().unwrap(), vk::Format::R8_UINT, Made::Texture, 1, layers);
    s.native_made = true;
    s.image = vk::Image::from_raw(0x55);
    s
}

/// fixm6dimp3-02: the copy regions of a plane through a buffer, one per level, any level count; one level is the one region at offset 0
/// the copy always had (must change nothing). Vulkan, VkBufferImageCopy: a region names one mip level, texels are packed layer after
/// layer, `bufferOffset` of a depth or stencil format image is a multiple of 4.
#[test]
fn fixm6dimp3_a_plane_copy_has_one_region_per_level() {
    for (w, h, layers, texel) in [(64u32, 64u32, 1u32, 4u64), (64, 64, 3, 2), (37, 21, 2, 1), (1, 1, 1, 2)] {
        let (one, bytes) = crate::gpu::native_frame::images::planes::level_plane_regions(w, h, 1, layers, texel);
        assert_eq!(one.len(), 1);
        assert_eq!((one[0].0, one[0].1, one[0].2.width, one[0].2.height), (0, 0, w, h), "one level: the old single region");
        assert_eq!(bytes, (u64::from(w) * u64::from(h) * u64::from(layers) * texel).next_multiple_of(4));
        for levels in [2u32, 3, 6] {
            let (spans, total) = crate::gpu::native_frame::images::planes::level_plane_regions(w, h, levels, layers, texel);
            assert_eq!(spans.len(), levels as usize, "{w}x{h} {levels} levels");
            let mut end = 0u64;
            for (k, (level, offset, extent)) in spans.iter().enumerate() {
                assert_eq!(*level as usize, k);
                assert_eq!((extent.width, extent.height), ((w >> k).max(1), (h >> k).max(1)), "level {k} extent");
                assert_eq!(offset % 4, 0, "level {k} offset is a multiple of 4");
                assert!(*offset >= end, "level {k} starts after the one before");
                end = offset + u64::from(extent.width) * u64::from(extent.height) * u64::from(layers) * texel;
            }
            assert!(total >= end && total % 4 == 0, "the buffer holds the last level");
        }
    }
}

/// fixm6dimp3-01: levels. The export names the levels it cannot copy: a T# of another level count, or one that does not start at the
/// base, is refused by `surface_alias_mismatch` before anything is made (the copy is level for level), and the depth image stays.
#[test]
fn fixm6dimp3_an_export_with_another_level_count_is_refused_and_changes_nothing() {
    let (t, proof) = attachment(&db(3, false, false, META, true));
    let base = TextureSpec { ..texture_spec(&plane_words_for(22)).unwrap() };
    for (what, held_levels, s) in [
        ("held 3, T# 1", 3u32, base.clone()),
        ("held 1, T# 3", 1, TextureSpec { levels: 3, ..base.clone() }),
        ("held 1, T# from level 1", 1, TextureSpec { base_level: 1, ..base.clone() }),
    ] {
        let mut im = Store(ManuallyDrop::new(NativeImages::new()));
        let mut depth = depth_entry(t, proof);
        depth.levels = held_levels;
        im.surf_insert(DEPTH, depth);
        let arena = crate::gpu::native_frame::issue::seam::fakes::OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let mut rec = crate::gpu::native_frame::issue::seam::fakes::NoteRecorder::default();
        let mut holes = crate::gpu::native_frame::issue::seam::fakes::HoleList::default();
        assert_eq!(im.depth_plane_to_colour(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &s), Err(name::SURFACE_ALIAS), "{what}");
        assert_eq!(im.active.surfaces[&DEPTH].image, vk::Image::from_raw(DEPTH_IMAGE), "{what}: the depth image stays");
        assert!(rec.0.is_empty() && im.retirement.graveyard.is_empty(), "{what}: nothing recorded or buried");
    }
}

fn plane_words_for(code: u32) -> [u32; 8] {
    [
        (DEPTH >> 8) as u32, ((DEPTH >> 40) as u32 & 0xff) | (code << 20) | (3 << 30),
        15 | (63 << 14) | (1 << 31), 4 | (5 << 3) | (6 << 6) | (7 << 9) | (24 << 20) | (9 << 28), 0, 0, 0, 0,
    ]
}

/// fixm6dimp3-03: the stencil plane of an image of several layers. An 8-bit image of the stencil plane with as many layers as the depth
/// image is the plane (every layer count the export takes); one with more layers than the bind's depth image is not (it stays the
/// foreign-image refusal); one layer is as before (must change nothing).
#[test]
fn fixm6dimp3_the_stencil_plane_of_an_image_of_several_layers_is_lent_back() {
    for layers in [1u32, 2, 3, 8] {
        let (t1, p1) = attachment(&db(3, true, true, META, true));
        let (t, proof) = if layers == 1 { (t1, p1) } else { (TargetSpec { layers, ..t1 }, p1.resized(layers).expect("room for the layers")) };
        let mut with = exported(t, proof, 22, true);
        let mut without = exported(t, proof, 22, false);
        for im in [&mut with, &mut without] {
            let s = stencil_colour(proof, layers);
            im.surf_insert(proof.plane(DsPlane::Stencil).unwrap().range().base, s);
            im.depth_bindings.stencil_of.insert(t.stencil_base, t.base);
        }
        assert_eq!(with.preflight_imports(&t, proof), Ok(()), "{layers} layers: lent back, the plain stencil plane by its own proof");
        assert_eq!(without.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "{layers} layers: no lend");
    }
    // More stencil layers than the bind's depth image has: not the plane of this bind.
    let (t, proof) = attachment(&db(3, true, true, META, true));
    let mut im = exported(t, proof, 22, true);
    let facts_of = |im: &Store, layers: u32| SurfaceFacts { layers, ..im.facts(t.base).unwrap() };
    let mut s = stencil_colour(proof, 1);
    s.layers = 4;
    im.surf_insert(t.stencil_base, s);
    let held = SurfaceFacts { layers: 4, format: vk::Format::R8_UINT, sw_mode: t.stencil_sw_mode, ..facts_of(&im, 4) };
    assert!(!im.holds_stencil_plane_here(&held, &t), "4 stencil layers, a one-layer depth bind");
    assert!(im.holds_stencil_plane_here(&SurfaceFacts { layers: 1, ..held }, &t), "one layer: as before");
    let three = TargetSpec { layers: 3, ..t };
    assert!(im.holds_stencil_plane_here(&SurfaceFacts { layers: 3, ..held }, &three), "3 layers under a 3-layer bind");
    assert!(!im.holds_stencil_plane_here(&SurfaceFacts { layers: 4, ..held }, &three), "4 layers under a 3-layer bind");
}

/// fixm6dimp3-04: the stencil plane HTILE tiles (TILE_STENCIL_DISABLE clear): its bytes are a plane of memory of their own (Mesa
/// `ac_init_gfx9_ds_surface`: `db_stencil_base = va + stencil_offset`, its own SW_MODE, set whether the HTILE tiles it or not), so it is
/// lent with the depth image: the lend passes the preflight where the earlier route refused by name, a writer over the plane's memory
/// or a skipped writer, in any frame it is carried through, drops it, and a clean carry keeps it. Must change nothing: the same plane
/// with no stencil lend refuses as before.
#[test]
fn fixm6dimp3_an_htile_tiled_stencil_plane_is_lent_with_its_depth_image() {
    for layers in [1u32, 3] {
        let (t1, p1) = attachment(&db_tiled(3, META));
        assert!(t1.stencil_tiled && !p1.plane(DsPlane::Stencil).unwrap().is_plain(), "the plane is HTILE-tiled");
        let (t, proof) = if layers == 1 { (t1, p1) } else { (TargetSpec { layers, ..t1 }, p1.resized(layers).expect("room for the layers")) };
        let sbase = proof.plane(DsPlane::Stencil).unwrap().range();
        let make = |lend_stencil: bool| {
            let mut im = exported(t, proof, 22, true);
            let s = stencil_colour(proof, layers);
            im.surf_insert(sbase.base, s);
            im.depth_bindings.stencil_of.insert(t.stencil_base, t.base);
            if lend_stencil {
                im.lend_stencil(t.base, sbase.base, sbase);
            }
            im
        };
        assert_eq!(make(false).preflight_imports(&t, proof), Err(DsPlane::Stencil.storage_error()), "{layers}: the earlier route, no stencil lend");
        let im = make(true);
        assert!(im.lend_stencil_matches(&t));
        assert_eq!(im.preflight_imports(&t, proof), Ok(()), "{layers}: lent back with its stencil plane");
        // A writer over the stencil plane's memory after the export, a skipped writer, another image at its base.
        let end = sbase.base + sbase.len;
        let mut wrote = make(true);
        wrote.contents.ledger.homes.put(sbase.base, end, Home::Arena, 1 << 40);
        assert_eq!(wrote.preflight_imports(&t, proof), Err(DsPlane::Stencil.storage_error()), "{layers}: a write over the stencil plane");
        let mut skipped = make(true);
        skipped.contents.ledger.homes.put(sbase.base, end, Home::Unknown(hole::READ_BEFORE_WRITE), 1 << 40);
        assert_eq!(skipped.preflight_imports(&t, proof), Err(DsPlane::Stencil.storage_error()), "{layers}: a skipped writer");
        let mut other = make(true);
        other.active.surfaces.get_mut(&sbase.base).unwrap().image = vk::Image::from_raw(0x66);
        assert!(!other.lend_stencil_matches(&t), "{layers}: another image at the stencil base");
        // Carried frames: a clean frame keeps the lend and its baseline; a write in the frame that ended, a changed save block under the
        // plane and a refused command's range over it drop the depth lend too (the stencil plane was part of what it proved).
        let clean = || frame(PrevWrites::default(), &[], 1);
        let mut carried = make(true);
        for n in 1..=3 {
            carried.carry_lends(&clean());
            assert_eq!(carried.depth_bindings.lent.len(), 1, "{layers}: clean frame {n}");
            assert!(carried.lend_stencil_matches(&t));
        }
        carried.contents.ledger.homes.put(sbase.base, sbase.base + 0x40, Home::Arena, 7);
        assert!(!carried.lend_stencil_matches(&t), "{layers}: a write in the carried frame");
        carried.carry_lends(&clean());
        assert_eq!(carried.depth_bindings.lent.len(), 0, "{layers}: dropped at the next frame start");
        let mut changed = make(true);
        changed.carry_lends(&frame(PrevWrites::default(), &[sbase.base & !0xffff], 1));
        assert_eq!(changed.depth_bindings.lent.len(), 0, "{layers}: a changed save block under the stencil plane");
        let mut ranges = RangeSet::default();
        ranges.add(sbase.base + 0x10, sbase.base + 0x20);
        let mut refused = make(true);
        refused.carry_lends(&frame(PrevWrites { ranges: Arc::new(ranges), ..PrevWrites::default() }, &[], 1));
        assert_eq!(refused.depth_bindings.lent.len(), 0, "{layers}: a refused command's range over the stencil plane");
        // The memory of the lend counts the stencil aspect of every layer; nothing for a lend without one.
        assert_eq!(make(true).lent_bytes(), 64 * 64 * u64::from(layers) * 5);
    }
    // An untiled stencil plane never records a stencil lend and its 8-bit image is imported as before.
    let (t, proof) = attachment(&db(3, true, true, META, true));
    assert!(!t.stencil_tiled);
    assert!(!exported(t, proof, 22, true).lend_stencil_matches(&t));
}
