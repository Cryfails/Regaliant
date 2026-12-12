// Depth arrays: a sampled depth view naming more layers than the held depth image grows it to the view's layer count, on the
// plain and the HTILE-backed route (`decide_texture_range`, `DepthLayout::resized`); its refusals are named by the field that
// differs (`PlaneLayout::view_field`), by the device's `maxImageArrayLayers` (`depth_layers_fit_device`), and by the storage
// field (HTILE flag, metadata base, compressed store). The device half (the image made larger, layer 0 kept) is
// `planes::fast_clear::depth_array`.
use super::*;
use crate::gpu::native_frame::images::depth_layout::PlaneLayout;
use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};
use crate::gpu::offer::{Offer, Report};
use rdna::seal::{Evaluation, Off as SealOff};

const DEPTH: u64 = 0x1040_0000_00;
const STENCIL: u64 = 0x1040_8000_00;
const META: u64 = 0x1041_0000_00;

/// A 64x64 depth target (`z`: DB_Z_INFO.FORMAT, 3 = Z_32_FLOAT) of one slice, with a stencil plane and HTILE when asked.
fn db(z: u32, stencil: bool, htile: bool) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, (63 << 16) | 63);
    set(&mut r, 0x28040, z | (24 << 4) | (u32::from(htile) << 29));
    set(&mut r, 0x28044, u32::from(stencil) | (24 << 4));
    set(&mut r, 0x28ABC, 1 << 18);
    for (low, high, base) in [
        (0x28048, 0x28068, DEPTH), (0x28050, 0x28070, DEPTH),
        (0x2804C, 0x2806C, STENCIL), (0x28054, 0x28074, STENCIL),
        (0x28014, 0x28078, META),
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

fn retained(t: TargetSpec, proof: DepthLayout) -> Entry {
    let desc = target_desc(&t, true).unwrap();
    let layout = NativeLayout::for_game(&desc).unwrap();
    let mut e = refill::entry(t.base, layout, t.format, Made::Depth, 1, t.layers);
    (e.width, e.height, e.samples, e.aspect) = (t.width, t.height, t.samples, vkformat::image_aspects(t.format));
    e.depth_layout = Some(proof);
    e.stencil = proof.stencil.map(|p| {
        let r = p.range();
        (r.base, r.len)
    });
    e.stencil_tiled = t.stencil_tiled;
    e.stencil_sw_mode = t.stencil_sw_mode;
    e
}

fn store_for(t: TargetSpec, proof: DepthLayout) -> NativeImages {
    let mut images = NativeImages::new();
    images.refills.transfer_caps = Some(TransferCaps::default());
    images.surf_insert(t.base, retained(t, proof));
    if t.stencil {
        images.depth_bindings.stencil_of.insert(t.stencil_base, t.base);
    }
    images
}

/// A 64x64 32_FLOAT T# at `base` (swizzle mode `sw`): a 2D view, or with `layers` a 2D_ARRAY of that many layers (RDNA2 ISA
/// Table 45: TYPE 13 is 2D_ARRAY, DEPTH is the last array slice).
fn words(base: u64, sw: u32, layers: Option<u32>) -> [u32; 8] {
    let components = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let ty = if layers.is_some() { 13 } else { 9 };
    [
        (base >> 8) as u32, ((base >> 40) as u32 & 0xff) | (22 << 20) | (3 << 30),
        15 | (63 << 14) | (1 << 31), components | (sw << 20) | (ty << 28), layers.map_or(0, |n| n - 1), 0, 0, 0,
    ]
}

/// COMPRESSION_EN with the metadata at `meta` (Mesa ac_set_mutable_tex_desc_fields: META_DATA_ADDRESS in 256-byte units,
/// w6 bits 24..31 and w7), pipe aligned when asked.
fn compressed(mut w: [u32; 8], meta: u64, pipe_aligned: bool) -> [u32; 8] {
    w[6] = DCC_ENABLE | if pipe_aligned { DCC_PIPE_ALIGNED } else { 0 } | (((meta >> 8) & 0xff) as u32) << 24;
    w[7] = (meta >> 16) as u32;
    w
}

fn range(e: &Entry, w: &[u32; 8], write: bool) -> Result<GuestRange, &'static str> {
    let s = texture_spec(w).unwrap();
    let native_only = e.native_only_depth_read(&s, write);
    e.take_texture_range(&mut Evaluation::<SealOff>::off(), DsPlane::Depth, &s, write, native_only)
}

/// (a), (b): a one-slice bind, then a T# naming 8 layers: the plain and the HTILE-backed plane both accept the view as the
/// grown plane (8 slices from the same base), the HTILE route included (it refused by the layout name before). The same-layer
/// T# changes nothing: the held plane's own one-slice range.
#[test]
fn fixm5depth_a_depth_array_view_grows_the_plane_on_the_plain_and_the_htile_route() {
    for htile in [false, true] {
        let (t, d) = attachment(&db(3, false, htile));
        assert_eq!((t.layers, d.htile_range().is_some()), (1, htile));
        let e = retained(t, d);
        let one = d.depth.range();
        let array = words(DEPTH, 24, Some(8));
        let grown = d.resized(8).unwrap();
        assert_eq!(range(&e, &array, false), Ok(grown.depth.range()), "htile {htile}");
        assert_eq!(grown.depth.range(), GuestRange { base: one.base, len: 8 * one.len });
        assert_eq!(grown.htile_range().map(|m| m.len), d.htile_range().map(|m| 8 * m.len));
        // Must change nothing: a view of the layer the plane has is the plane's own range, no growth.
        assert_eq!(range(&e, &words(DEPTH, 24, None), false), Ok(one));
        assert_eq!(range(&e, &words(DEPTH, 24, Some(1)), false), Ok(one));
    }
}

/// (c): growth that would reach the stencil plane or the HTILE refuses (`DepthLayout::resized`), on both routes, by the name
/// `resized` gives; a count that stays clear of them grows.
#[test]
fn fixm5depth_growth_over_the_stencil_plane_or_the_htile_refuses() {
    // The first count whose planes overlap is at most the slices between the depth base and the next plane.
    for (stencil, htile, next) in [(true, false, STENCIL), (false, true, META), (true, true, STENCIL)] {
        let (t, d) = attachment(&db(3, stencil, htile));
        let e = retained(t, d);
        let gap = ((next - DEPTH) / d.depth.slice_stride()) as u32;
        let over = (2..=gap + 1).find(|&n| d.resized(n).is_err()).expect("growth into the next plane refuses");
        let fits = over - 1;
        assert!(fits >= 2, "{stencil} {htile}: room for a growth");
        assert!(range(&e, &words(DEPTH, 24, Some(fits)), false).is_ok(), "{stencil} {htile} {fits}");
        let refused = d.resized(over).unwrap_err();
        assert_eq!(range(&e, &words(DEPTH, 24, Some(over)), false), Err(refused), "{stencil} {htile} {over}");
    }
}

/// (d): the device's `maxImageArrayLayers` from a made-up device report: a growth to more layers is the named stop, a growth
/// to the limit or fewer passes, and a run with no device report checks nothing here.
#[test]
fn fixm5depth_a_growth_past_the_device_layer_limit_is_named() {
    let (t, d) = attachment(&db(3, false, true));
    let mut images = store_for(t, d);
    assert_eq!(images.depth_layers_fit_device(80), Ok(()));
    for (limit, layers, want) in [
        (8, 8, Ok(())),
        (8, 9, Err(name::DEPTH_LAYERS_OVER_DEVICE_LIMIT)),
        (2048, 80, Ok(())),
        (1, 2, Err(name::DEPTH_LAYERS_OVER_DEVICE_LIMIT)),
    ] {
        let mut report = Report::everything();
        report.limits.max_image_array_layers = limit;
        images.active.create_offer = Some(Offer::from_report(report));
        assert_eq!(images.depth_layers_fit_device(layers), want, "limit {limit} layers {layers}");
    }
    images.active.surfaces.clear();
}

/// The refusal of a view is named by the field that differs: the slice description, the stride, the levels, the layers; a
/// base or a sample count stays the layout name. Through the texture path: a swizzle mode the plane does not have, more
/// levels than it has, and more layers than a depth image a texture made (it does not grow) has.
#[test]
fn fixm5depth_view_refusals_are_named_by_the_field() {
    let (t, d) = attachment(&db(3, false, true));
    let mut e = retained(t, d);
    assert_eq!(range(&e, &words(DEPTH, 27, None), false), Err(name::TEXTURE_DEPTH_VIEW_DESC));
    let mut two_levels = words(DEPTH, 24, None);
    two_levels[5] |= 1 << 4;
    assert_eq!(range(&e, &two_levels, false), Err(name::TEXTURE_DEPTH_VIEW_LEVELS));
    e.made = Made::Texture;
    assert_eq!(range(&e, &words(DEPTH, 24, Some(2)), false), Err(name::TEXTURE_DEPTH_VIEW_LAYERS));
    assert_eq!(range(&e, &words(DEPTH, 24, Some(1)), false), Ok(d.depth.range()));

    // Every value of `view_field` on planes made directly.
    let desc = SurfaceDesc { sw_mode: 24, format: 22, width: 64, height: 64, levels: 1, slices: 2, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc).unwrap();
    let held = PlaneLayout::from_native(DEPTH, desc, &layout, 1);
    let mut padded = layout.clone();
    padded.slice_size += 0x10000;
    let other_sw = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, ..desc }).unwrap();
    let more_levels = SurfaceDesc { levels: 2, ..desc };
    let more_levels_layout = NativeLayout::for_game(&more_levels).unwrap();
    for (asked, levels, layers, want) in [
        (PlaneLayout::from_native(DEPTH, SurfaceDesc { sw_mode: 27, ..desc }, &other_sw, 1), (0, 1), (0, 1), Some(name::TEXTURE_DEPTH_VIEW_DESC)),
        (PlaneLayout::from_native(DEPTH, desc, &padded, 1), (0, 1), (0, 1), Some(name::TEXTURE_DEPTH_VIEW_STRIDE)),
        (PlaneLayout::from_native(DEPTH, more_levels, &more_levels_layout, 1), (0, 2), (0, 1), Some(name::TEXTURE_DEPTH_VIEW_LEVELS)),
        (PlaneLayout::from_native(DEPTH, more_levels, &more_levels_layout, 1), (0, 1), (0, 1), Some(name::TEXTURE_DEPTH_VIEW_LEVELS)),
        (held, (0, 2), (0, 1), Some(name::TEXTURE_DEPTH_VIEW_LEVELS)),
        (held, (0, 0), (0, 1), Some(name::TEXTURE_DEPTH_VIEW_LEVELS)),
        (held, (0, 1), (1, 2), Some(name::TEXTURE_DEPTH_VIEW_LAYERS)),
        (held, (0, 1), (u32::MAX, 2), Some(name::TEXTURE_DEPTH_VIEW_LAYERS)),
        (PlaneLayout::from_native(DEPTH + 0x10000, desc, &layout, 1), (0, 1), (0, 1), None),
        (PlaneLayout::from_native(DEPTH, desc, &layout, 4), (0, 1), (0, 1), None),
        (held, (0, 1), (0, 2), None),
    ] {
        assert_eq!(held.view_field(asked, levels, layers), want, "{levels:?} {layers:?}");
        if want.is_some() {
            assert_eq!(held.check(DsPlane::Depth, asked, levels, layers), Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
        }
    }
}

/// B: the storage refusals of a depth plane, every value of the HTILE flag (plane HTILE-backed or plain), the view's
/// COMPRESSION_EN and WRITE_COMPRESS_ENABLE, read or store, and the metadata base: a depth-aspect use with compression off
/// ignores HTILE (read: `native_only`; store: the colour swap's copy of the depth aspect); a compressed read of the plane's
/// own HTILE is accepted; another metadata base, metadata over a plain plane and a compressed store are named.
#[test]
fn fixm5depth_storage_refusals_are_named_by_the_field() {
    let (t, d) = attachment(&db(3, false, true));
    let tiled = retained(t, d);
    let (pt, pd) = attachment(&db(3, false, false));
    let plain = retained(pt, pd);
    let off = words(DEPTH, 24, None);
    let own = compressed(off, META, true);
    // WRITE_COMPRESS_ENABLE (w6 bit 20) is a bit the strict T# decode refuses as unmapped (`texture_words_unmapped`); the plane
    // check still names it for a decode that reads it (`lax_unread`): the bit is set on the decoded words.
    assert_eq!(texture_spec(&{ let mut w = off; w[6] |= 1 << 20; w }).err(), Some(name::TEXTURE_WORDS));
    let with_bit20 = |w: [u32; 8]| {
        let mut s = texture_spec(&w).unwrap();
        s.t.raw[6] |= 1 << 20;
        s
    };
    let s = |w: &[u32; 8]| texture_spec(w).unwrap();
    let raw = |e: &Entry, s: &TextureSpec, write: bool, native_only: bool| {
        e.take_texture_range(&mut Evaluation::<SealOff>::off(), DsPlane::Depth, s, write, native_only)
    };
    for (e, spec, write, want) in [
        // HTILE-backed plane.
        (&tiled, s(&off), false, Ok(())),
        (&tiled, s(&off), true, Ok(())),
        (&tiled, with_bit20(off), true, Err(name::TEXTURE_DEPTH_COMPRESSED_STORE)),
        (&tiled, s(&own), false, Ok(())),
        (&tiled, s(&own), true, Err(name::TEXTURE_DEPTH_COMPRESSED_STORE)),
        (&tiled, with_bit20(own), false, Err(name::TARGET_DEPTH_STORAGE_CHANGED)),
        (&tiled, s(&compressed(off, META + 0x100, true)), false, Err(name::TEXTURE_DEPTH_METADATA_BASE)),
        (&tiled, s(&compressed(off, META, false)), false, Err(name::TEXTURE_DEPTH_METADATA_BASE)),
        // Plain plane.
        (&plain, s(&off), false, Ok(())),
        (&plain, s(&off), true, Ok(())),
        (&plain, s(&own), false, Err(name::TEXTURE_DEPTH_METADATA_ON_PLAIN)),
        (&plain, s(&own), true, Err(name::TEXTURE_DEPTH_COMPRESSED_STORE)),
    ] {
        let native_only = e.native_only_depth_read(&spec, write);
        assert_eq!(raw(e, &spec, write, native_only).map(|_| ()), want, "{:?} write {write} w6 {:#x}", e.depth_layout.unwrap().htile_range(), spec.t.raw[6]);
    }
    // A read of the HTILE-backed plane that does not take the native-only route (a caller asking for guest storage) keeps
    // the storage name; the plain plane's store is unchanged.
    assert_eq!(raw(&tiled, &s(&off), false, false).map(|_| ()), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
    assert!(raw(&plain, &s(&off), true, false).is_ok());
    assert!(tiled.check_texture_plane(DsPlane::Depth, &s(&off), true).is_ok());
}

/// B's store route: the swap of an HTILE-backed plane to a colour image is refused while a fill of its HTILE is owed (the
/// guest's tiles are in a state the native image does not hold), before anything is made or recorded.
#[test]
fn fixm5depth_a_store_into_an_htile_plane_with_an_owed_fill_is_refused() {
    let (t, d) = attachment(&db(3, false, true));
    let mut images = store_for(t, d);
    let meta = d.htile_range().unwrap();
    ImageStore::meta_filled(&mut images, meta, metaclear::htile_word(0.25, false));
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    let s = texture_spec(&words(DEPTH, 24, None)).unwrap();
    let held = images.active.surfaces[&DEPTH].image;
    assert_eq!(images.depth_plane_to_colour(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &s), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    assert_eq!(images.active.surfaces[&DEPTH].image, held);
    assert!(rec.0.is_empty());
    images.active.surfaces.clear();
}
