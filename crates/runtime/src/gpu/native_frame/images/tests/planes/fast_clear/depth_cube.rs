// Cube views of a depth image on the device: a depth target of six layers or more (square) is made `CUBE_COMPATIBLE` when the
// device lists its format and usage with the flag; a smaller one read through a cube T# grows once, the grown image carries the
// flag, layer 0 keeps what it held; an image made without the flag is made again once (`depth_cube_regrow`); the device not
// offering it is the named refusal and a fill line, nothing recorded; the 2D view of the same image binds as before. The pure half
// is `tests::fixm5cube`.
use super::*;
use super::depth_array::{array_tsharp, held, htile_one_slice, layer_depth, read};
use crate::gpu::native_frame::issue::seam::fakes::{HoleList, OneRun};

fn cube_tsharp(faces: u32) -> [u32; 8] {
    let mut w = array_tsharp(Some(faces));
    // RDNA2 ISA Table 45: TYPE 11 is CUBE (DEPTH w4 bits 0..12 the last slice).
    w[3] = (w[3] & !(15 << 28)) | (11 << 28);
    w
}

fn d32_usage() -> vk::ImageUsageFlags {
    crate::gpu::native_frame::images::createinfo::usage_by_features(vk::FormatFeatureFlags::empty(), vk::Format::D32_SFLOAT, false)
}

/// What the device itself says of a square D32 array of `layers` with the cube flag (an independent query).
fn device_offers(layers: u32) -> bool {
    let c = crate::gpu::vk::ctx();
    unsafe {
        c.instance.get_physical_device_image_format_properties(c.pdev, vk::Format::D32_SFLOAT, vk::ImageType::TYPE_2D,
            vk::ImageTiling::OPTIMAL, d32_usage(), vk::ImageCreateFlags::CUBE_COMPATIBLE)
    }.is_ok_and(|f| f.max_extent.width >= SIDE && f.max_extent.height >= SIDE && f.max_array_layers >= layers && f.max_mip_levels >= 1)
}

fn cube_ok(r: &Run) -> bool {
    r.im.active.surfaces[&DEPTH_BASE].cube_ok
}

fn plain_array(layers: u32) -> Run {
    let r = bind(depth_spec(vk::Format::D32_SFLOAT, layers, 0, 1), Made::Depth, &[], None);
    assert!(r.surface.is_ok(), "the {layers} layer bind: {:?}", r.surface.as_ref().err());
    r
}

/// The first command's own reads: the plain bind of `bind`, with the device's cube limits for D32 forced to `limits` before the bind.
fn bind_with_limits(layers: u32, limits: Option<(u32, u32, u32)>) -> Run {
    let t = TargetSpec { compressed: false, ..depth_spec(vk::Format::D32_SFLOAT, layers, 0, 1) };
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let mut holes = HoleList::default();
    let mut rec = Rec::new();
    let mut im = NativeImages::new();
    im.active.cube_limits.insert((vk::Format::D32_SFLOAT.as_raw(), d32_usage().as_raw()), limits);
    let before_bind = rec.events.len();
    let surface = {
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        im.target(&mut io, t, Made::Depth, None, None)
    };
    let after_bind = rec.events.len();
    let draw = rec.draw();
    assert!(surface.is_ok(), "the {layers} layer bind: {:?}", surface.as_ref().err());
    Run { t, made: Made::Depth, im, rec, surface, before_bind, after_bind, draw }
}

fn regrow(r: &mut Run, offered: bool) -> Result<(), &'static str> {
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let mut holes = HoleList::default();
    r.im.contents.ledger.cmd += 1;
    let mut io = Io { arena: &arena, rec: &mut r.rec, holes: &mut holes };
    r.im.depth_cube_regrow(&mut io, DEPTH_BASE, offered)
}

/// A square depth target of six layers or more is made with the flag where the device offers it, one of fewer layers is made as
/// before (plain). A made-up device report that lists none: made plain, with the named fill line.
#[test]
fn fixm5cube_a_square_depth_target_is_made_cube_compatible_when_offered() {
    let Some(_device) = device() else { return };
    for layers in [6, 7, 12] {
        let r = plain_array(layers);
        assert_eq!(held(&r).1, layers);
        assert_eq!(cube_ok(&r), device_offers(layers), "{layers} layers: the device's own answer");
        let made_up = bind_with_limits(layers, None);
        assert_eq!(held(&made_up).1, layers);
        assert!(!cube_ok(&made_up), "a device report that lists no cube compatible image: made plain");
        assert!(made_up.im.frame_census.fill_lines.iter().any(|l| l.starts_with(name::DEPTH_CUBE_NOT_OFFERED)), "{:?}", made_up.im.frame_census.fill_lines);
        let listed = bind_with_limits(layers, Some((8192, 2048, 14)));
        assert!(cube_ok(&listed), "a device report that lists it");
        assert!(!listed.im.frame_census.fill_lines.iter().any(|l| l.starts_with(name::DEPTH_CUBE_NOT_OFFERED)));
    }
    // Must change nothing: one to five layers is made plain and the device report is not even asked.
    for layers in [1, 2, 5] {
        let r = bind_with_limits(layers, None);
        assert!(!cube_ok(&r), "{layers} layers");
        assert!(!r.im.frame_census.fill_lines.iter().any(|l| l.starts_with(name::DEPTH_CUBE_NOT_OFFERED)), "{layers} layers: not a cube shape, nothing named");
    }
}

/// The HTILE-backed one layer target, then a cube T# of 6 layers: the image grows once (the copy of layer 0 outside a rendering
/// instance), the grown image carries the flag where the device offers it, layer 0 keeps the clear's 0.25, and the refusal is
/// never a cube, layout or alias name; where the device does not offer the flag it is the named cube refusal and the image is
/// as it was.
#[test]
fn fixm5cube_a_one_layer_htile_depth_target_read_as_a_cube_grows_once_with_the_flag() {
    let Some(_device) = device() else { return };
    let mut r = htile_one_slice();
    let (old, layers, _) = held(&r);
    assert_eq!((layers, cube_ok(&r)), (1, false));
    let grown = ImageStore::grown(&r.im);
    let got = read(&mut r, &cube_tsharp(6), false);
    let (image, layers, made) = held(&r);
    assert_eq!((layers, made), (6, Made::Depth), "{got:?}");
    assert_ne!(image, old);
    assert_eq!(ImageStore::grown(&r.im), grown + 1);
    if device_offers(6) {
        assert!(cube_ok(&r), "the grown image carries the flag");
        assert!(all_f32(&layer_depth(&mut r, 0), 0.25), "layer 0 keeps what it held");
        if let Err(n) = got {
            for bad in [name::IMAGE_CUBE_UNSUPPORTED, name::SURFACE_ALIAS, name::TARGET_DEPTH_LAYOUT_CHANGED, name::TEXTURE_DEPTH_CUBE_SHAPE, name::TEXTURE_DEPTH_VIEW_LAYERS] {
                assert_ne!(n, bad, "the cube view of the grown image is refused by its contents only");
            }
        }
        // A second read of the same cube grows nothing more.
        let again = ImageStore::grown(&r.im);
        let _ = read(&mut r, &cube_tsharp(6), false);
        assert_eq!(ImageStore::grown(&r.im), again);
        assert_eq!(held(&r).0, image);
    } else {
        assert_eq!(got.err(), Some(name::IMAGE_CUBE_UNSUPPORTED));
    }
}

/// The plain route: a one layer depth target read as a cube of 6 layers grows once and the read is a CUBE_ARRAY view of the grown image.
#[test]
fn fixm5cube_a_one_layer_plain_depth_target_read_as_a_cube_is_a_cube_view() {
    let Some(_device) = device() else { return };
    let mut r = plain_array(1);
    let (old, _, _) = held(&r);
    let got = read(&mut r, &cube_tsharp(6), false);
    let (image, layers, made) = held(&r);
    assert_eq!((layers, made), (6, Made::Depth));
    assert_ne!(image, old);
    if device_offers(6) {
        let surface = got.unwrap_or_else(|e| panic!("the plain cube read: {e}"));
        assert_eq!((surface.image, surface.aspect), (image, vk::ImageAspectFlags::DEPTH));
        assert_ne!(surface.view, vk::ImageView::null());
        assert!(cube_ok(&r));
    } else {
        assert_eq!(got.err(), Some(name::IMAGE_CUBE_UNSUPPORTED));
    }
}

/// An image of six layers made without the flag (a made-up report listed none) is made again once, with the flag, when the device
/// offers it (`depth_cube_regrow`): a new image, the same layers, the copy outside a rendering instance, layer 0 kept; the device not
/// offering it is the named refusal and a fill line, and the image, its handle and the recorder are as they were.
#[test]
fn fixm5cube_an_image_made_without_the_flag_is_made_again_once() {
    let Some(_device) = device() else { return };
    if !device_offers(6) {
        return;
    }
    let mut r = bind_with_limits(6, None);
    assert!(!cube_ok(&r));
    let (old, layers, _) = held(&r);
    let grown = ImageStore::grown(&r.im);
    let events = r.rec.events.len();
    assert_eq!(regrow(&mut r, false), Err(name::IMAGE_CUBE_UNSUPPORTED));
    assert_eq!((held(&r), ImageStore::grown(&r.im), r.rec.events.len()), ((old, layers, Made::Depth), grown, events));
    assert!(r.im.frame_census.fill_lines.iter().any(|l| l.starts_with(name::DEPTH_CUBE_NOT_OFFERED)));
    r.im.active.cube_limits.clear();
    assert_eq!(regrow(&mut r, true), Ok(()));
    let (image, layers, _) = held(&r);
    assert_eq!(layers, 6);
    assert_ne!(image, old, "a new image");
    assert!(cube_ok(&r));
    assert_eq!(ImageStore::grown(&r.im), grown + 1);
    // Once: the image that has the flag is never made again.
    let events = r.rec.events.len();
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let mut holes = HoleList::default();
    r.im.depth_make_cube_compatible(&mut Io { arena: &arena, rec: &mut r.rec, holes: &mut holes }, DEPTH_BASE).unwrap();
    assert_eq!((held(&r).0, r.rec.events.len(), ImageStore::grown(&r.im)), (image, events, grown + 1));
}

/// A non-square or too short image has no flag to give: the named shape refusal, nothing made or recorded; the same for a store.
#[test]
fn fixm5cube_an_image_that_cannot_be_a_cube_is_named_and_unchanged() {
    let Some(_device) = device() else { return };
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    for (width, layers, want) in [(SIDE / 2, 6, name::TEXTURE_DEPTH_CUBE_SHAPE), (SIDE, 5, name::TEXTURE_DEPTH_CUBE_SHAPE), (SIDE, 1, name::TEXTURE_DEPTH_CUBE_SHAPE)] {
        let mut r = bind_with_limits(layers, None);
        r.im.active.surfaces.get_mut(&DEPTH_BASE).unwrap().width = width;
        let (old, _, _) = held(&r);
        let events = r.rec.events.len();
        let mut holes = HoleList::default();
        let got = r.im.depth_make_cube_compatible(&mut Io { arena: &arena, rec: &mut r.rec, holes: &mut holes }, DEPTH_BASE);
        assert_eq!(got, Err(want), "{width} x{layers}");
        assert_eq!((held(&r).0, r.rec.events.len()), (old, events));
    }
    let mut r = bind_with_limits(6, None);
    r.im.active.surfaces.get_mut(&DEPTH_BASE).unwrap().samples = 4;
    let mut holes = HoleList::default();
    assert_eq!(r.im.depth_make_cube_compatible(&mut Io { arena: &arena, rec: &mut r.rec, holes: &mut holes }, DEPTH_BASE), Err(name::TEXTURE_DEPTH_CUBE_MSAA));
    // A store through a cube T# is no cube view.
    let mut r = plain_array(6);
    let (old, _, _) = held(&r);
    assert_eq!(read(&mut r, &cube_tsharp(6), true).err(), Some(name::SURFACE_ALIAS));
    assert_eq!(held(&r).0, old);
}

/// Must change nothing: the 2D array view of a six layer depth image (and the 2D view of layer 0) binds as before: no growth, no
/// image made again, the held image is the view's image.
#[test]
fn fixm5cube_a_two_d_array_read_of_a_cube_compatible_depth_image_binds_as_before() {
    let Some(_device) = device() else { return };
    let mut r = plain_array(6);
    let (old, _, _) = held(&r);
    let grown = ImageStore::grown(&r.im);
    let events = r.rec.events.len();
    for w in [array_tsharp(Some(6)), array_tsharp(None)] {
        let got = read(&mut r, &w, false).unwrap_or_else(|e| panic!("the 2D read: {e}"));
        assert_eq!((held(&r).0, got.image), (old, old));
    }
    assert_eq!(ImageStore::grown(&r.im), grown);
    assert!(!r.rec.events[events..].iter().any(|e| matches!(e, Ev::Use(i, u) if *i == old.as_raw() && u == "TransferSrc")));
}
