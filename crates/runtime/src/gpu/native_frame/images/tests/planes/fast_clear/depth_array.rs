// Depth arrays on the device: a one-slice depth bind, then a T# naming more layers than the held image. The image is made
// larger to the T#'s layer count (`grow`: a new image, the old layers copied with vkCmdCopyImage outside a rendering
// instance), on the HTILE-backed route as on the plain one; layer 0 keeps what it held, an added layer holds no guest data
// and is not proven by the growth; a count over the device's `maxImageArrayLayers` is the named stop and changes nothing; a
// T# of the layers the image has records nothing new. B: a store through a compression-off T# into an HTILE-backed plane
// gives the plane's values to the colour image (`depth_plane_to_colour`). The pure half is `tests::fixm5depth`.
use super::*;
use crate::gpu::offer::{Offer, Report};

pub(super) fn array_tsharp(layers: Option<u32>) -> [u32; 8] {
    let mut w = depthfix_tsharp(DEPTH_BASE, SIDE, 22, 24);
    if let Some(n) = layers {
        // RDNA2 ISA Table 45: TYPE 13 is 2D_ARRAY, DEPTH (w4 bits 0..12) the last array slice.
        w[3] = (w[3] & !(15 << 28)) | (13 << 28);
        w[4] = n - 1;
    }
    w
}

pub(super) fn held(r: &Run) -> (vk::Image, u32, Made) {
    let e = &r.im.active.surfaces[&DEPTH_BASE];
    (e.image, e.layers, e.made)
}

/// The depth aspect of layer `layer` of the image held now (after a growth, not the bind's image).
pub(super) fn layer_depth(r: &mut Run, layer: u32) -> Vec<u8> {
    let e = &r.im.active.surfaces[&DEPTH_BASE];
    let (image, aspect) = (e.image, e.aspect);
    r.rec.read(image, aspect, vk::ImageAspectFlags::DEPTH, layer, (SIDE, SIDE), (SIDE * SIDE) as usize * 4)
}

/// A one-slice D32 bind whose HTILE fill (depth 0.25) is the bind's clear.
pub(super) fn htile_one_slice() -> Run {
    let t = depth_spec(vk::Format::D32_SFLOAT, 1, 0, 1);
    let meta = htile_bind_of(&t, 0.25, 0, true);
    let r = bind(t, Made::Depth, &[(meta.base, meta.size.unwrap(), metaclear::htile_word(0.25, false))], Some(meta));
    assert!(r.im.refills.meta.is_empty(), "the bind's clear took the fill");
    r
}

/// The use, in a later command than the bind (the bind's own command writes the target: `bound_writer`).
pub(super) fn read(r: &mut Run, w: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
    r.im.contents.ledger.cmd += 1;
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let mut holes = HoleList::default();
    let mut io = Io { arena: &arena, rec: &mut r.rec, holes: &mut holes };
    let uses = if write { ImageUses { store: true, ..ImageUses::default() } } else { ImageUses::default() };
    r.im.texture_used(&mut io, w, write, uses)
}

const LAYOUT_NAMES: [&str; 6] = [
    name::TARGET_DEPTH_LAYOUT_CHANGED, name::TEXTURE_DEPTH_VIEW_LAYERS, name::TEXTURE_DEPTH_VIEW_LEVELS,
    name::TARGET_DEPTH_STORAGE_CHANGED, name::DEPTH_LAYERS_OVER_DEVICE_LIMIT, name::SURFACE_GROWN_IN_FETCH,
];

/// (b) The HTILE-backed route: the 8-layer read grows the image (it refused by `target_depth_layout_changed` before), layer 0
/// keeps the clear's 0.25, the added layer holds the made image's pattern and the read of the whole array stays refused by a
/// contents name (never proven by the growth, never a layout name).
#[test]
fn fixm5depth_htile_depth_array_read_grows_and_keeps_layer_zero() {
    let Some(_device) = device() else { return };
    let mut r = htile_one_slice();
    let (old, layers, _) = held(&r);
    assert_eq!(layers, 1);
    assert!(all_f32(&layer_depth(&mut r, 0), 0.25));
    let grown = ImageStore::grown(&r.im);
    let got = read(&mut r, &array_tsharp(Some(8)), false);
    let (image, layers, made) = held(&r);
    assert_eq!((layers, made), (8, Made::Depth));
    assert_ne!(image, old, "a new image of 8 layers");
    assert_eq!(ImageStore::grown(&r.im), grown + 1);
    assert!(all_f32(&layer_depth(&mut r, 0), 0.25), "layer 0 keeps what it held");
    assert!(all_f32(&layer_depth(&mut r, 1), 0.5), "an added layer holds the made image's pattern, no guest data");
    match got {
        Ok(_) => panic!("the added layers were proven by the growth"),
        Err(n) => assert!(!LAYOUT_NAMES.contains(&n), "the read is refused by its contents, not its layout: {n}"),
    }
}

/// (a) The plain route (no HTILE) grows the same way and the read is a view of the grown image.
#[test]
fn fixm5depth_plain_depth_array_read_grows() {
    let Some(_device) = device() else { return };
    let mut r = bind(depth_spec(vk::Format::D32_SFLOAT, 1, 0, 1), Made::Depth, &[], None);
    let (old, _, _) = held(&r);
    let got = read(&mut r, &array_tsharp(Some(8)), false).unwrap_or_else(|e| panic!("the plain array read: {e}"));
    let (image, layers, made) = held(&r);
    assert_eq!((layers, made, got.image), (8, Made::Depth, image));
    assert_ne!(image, old);
}

/// (d) over the device's `maxImageArrayLayers` (a made-up report of 4): the named stop, the image as it was, nothing
/// recorded for it.
#[test]
fn fixm5depth_a_depth_array_over_the_device_limit_changes_nothing() {
    let Some(_device) = device() else { return };
    let mut r = htile_one_slice();
    let mut report = Report::everything();
    report.limits.max_image_array_layers = 4;
    r.im.active.create_offer = Some(Offer::from_report(report));
    let (old, _, _) = held(&r);
    let events = r.rec.events.len();
    assert_eq!(read(&mut r, &array_tsharp(Some(8)), false).err(), Some(name::DEPTH_LAYERS_OVER_DEVICE_LIMIT));
    assert_eq!(held(&r), (old, 1, Made::Depth));
    assert!(!r.rec.events[events..].iter().any(|e| matches!(e, Ev::Use(i, u) if *i == old.as_raw() && u == "TransferSrc")));
}

/// Must change nothing: a T# of the one layer the image has (a 2D view and a one-layer array) grows nothing and copies
/// nothing; the read is the view of the held image.
#[test]
fn fixm5depth_a_same_layer_depth_read_does_not_grow() {
    let Some(_device) = device() else { return };
    for w in [array_tsharp(None), array_tsharp(Some(1))] {
        let mut r = htile_one_slice();
        let (old, _, _) = held(&r);
        let grown = ImageStore::grown(&r.im);
        let events = r.rec.events.len();
        let got = read(&mut r, &w, false).unwrap_or_else(|e| panic!("the same-layer read: {e}"));
        assert_eq!((held(&r), got.image), ((old, 1, Made::Depth), old));
        assert_eq!(ImageStore::grown(&r.im), grown);
        assert!(!r.rec.events[events..].iter().any(|e| matches!(e, Ev::Use(i, u) if *i == old.as_raw() && u == "TransferSrc")));
    }
}

/// B: a store through a compression-off T# into the HTILE-backed plane (refused by `target_depth_storage_changed` before):
/// the plane goes to the colour image of the T#, which holds the depth aspect's 0.25.
#[test]
fn fixm5depth_a_plain_store_into_an_htile_plane_takes_the_depth_values() {
    let Some(_device) = device() else { return };
    let mut r = htile_one_slice();
    let got = read(&mut r, &array_tsharp(None), true).unwrap_or_else(|e| panic!("the store: {e}"));
    let e = &r.im.active.surfaces[&DEPTH_BASE];
    assert_eq!((e.made, e.aspect, got.image), (Made::Texture, vk::ImageAspectFlags::COLOR, e.image));
    let image = e.image;
    let bytes = r.rec.read(image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, 0, (SIDE, SIDE), (SIDE * SIDE) as usize * 4);
    assert!(all_f32(&bytes, 0.25), "the colour image holds the plane's values");
}
