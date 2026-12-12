// A depth plane that a shader stored through a colour T# and the game binds as depth again keeps one proven depth image
// (`depth_lend.rs`): the export lends the HTILE-backed depth image, the bind takes it back. The reproduction (a written colour image
// at an HTILE-backed depth base, no lend) refuses by name `target_depth_storage_changed` (`PlaneLayout::colour_source`); with the lend
// the preflight passes, and every field of the HTILE (`Htile`), the layers, a writer of the HTILE bytes and the device's
// depth-range offer keep their own refusals. The copies themselves are `views.rs` (`the_depth_plane_copy_round_trips_*`).
use super::*;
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
    set(&mut r, 0x28044, u32::from(stencil) | (24 << 4));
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

/// A store whose depth image was exported to the colour image of the T# (`depth_plane_to_colour`): the depth image is lent when
/// `lend`, buried as the earlier route did when not.
fn exported(t: TargetSpec, proof: DepthLayout, code: u32, lend: bool) -> NativeImages {
    let mut im = NativeImages::new();
    im.refills.transfer_caps = Some(TransferCaps::default());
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

/// -06: a bind whose HTILE base, pipe alignment or stencil flag differs from the lent image's is a real storage change: refused by
/// the earlier route's name. -05: a colour image of another layer count is not the lent image's plane.
#[test]
fn fixm6dimp_a_bind_with_another_htile_or_layer_count_does_not_take_the_lend() {
    let (t, proof) = attachment(&db(3, false, true, META, true));
    let im = exported(t, proof, 22, true);
    for (what, other) in [("base", db(3, false, true, META + 0x10000, true)), ("pipe alignment", db(3, false, true, META, false))] {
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
/// fill held in `refills.meta` does not (`meta_clear` applies it after the import). The stamp is of one frame: the next frame's
/// carry is `touch`'s.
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
    wrote.contents.frame_no += 1;
    assert_eq!(wrote.preflight_imports(&t, proof), Ok(()), "a later frame: the stamp is of the frame that wrote it");
    let mut skipped = exported(t, proof, 22, true);
    skipped.contents.ledger.homes.put(meta.base, end, Home::Unknown(hole::READ_BEFORE_WRITE), 1 << 40);
    skipped.contents.frame_no += 1;
    assert_eq!(skipped.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED), "a skipped writer, in any frame");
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
