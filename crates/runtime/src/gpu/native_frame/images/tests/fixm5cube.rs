// Cube views of a depth image: a depth image the depth target made is made `CUBE_COMPATIBLE` when its shape allows and the
// device offers it (`ci::decide`, a made-up device report), a sampled CUBE or CUBE_ARRAY view of it is a view of its
// layers on the plain and the HTILE-backed route (`decide_texture_range`, `cube_view_refusal`), and what cannot be a cube is
// named (`texture_depth_cube_shape`, `texture_depth_cube_multisampled`). The device half (the image made with the flag, made
// again once without it, the view made) is `planes::fast_clear::depth_cube`.
use super::*;
use crate::gpu::native_frame::images::depth_layout::PlaneLayout;
use rdna::seal::{Evaluation, Off as SealOff};
use vk::Format as F;
use crate::gpu::native_frame::images::createinfo as ci;

const DEPTH: u64 = 0x1040_0000_00;
const STENCIL: u64 = 0x1040_8000_00;
const META: u64 = 0x1041_0000_00;

fn db(z: u32, htile: bool) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, (63 << 16) | 63);
    set(&mut r, 0x28040, z | (24 << 4) | (u32::from(htile) << 29));
    set(&mut r, 0x28044, 24 << 4);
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

/// The entry the depth target made, `layers` layers tall (the plane grown to them), square 64x64 and one sample.
fn held(htile: bool, layers: u32) -> (Entry, DepthLayout) {
    let t = depth_target_spec(&db(3, htile)).unwrap();
    let meta = t.compressed.then(|| htile_bind(&db(3, htile), &t));
    let d = DepthLayout::for_target(&t, meta.as_ref(), None).unwrap();
    let d = if layers > 1 { d.resized(layers).unwrap() } else { d };
    let desc = target_desc(&t, true).unwrap();
    let layout = NativeLayout::for_game(&desc).unwrap();
    let mut e = refill::entry(t.base, layout, t.format, Made::Depth, 1, layers);
    (e.width, e.height, e.samples, e.aspect) = (t.width, t.height, t.samples, vkformat::image_aspects(t.format));
    e.depth_layout = Some(d);
    let r = d.depth.range();
    e.range = Some((r.base, r.len));
    (e, d)
}

/// A 64x64 32_FLOAT T# at `base`: TYPE 11 (cube) naming `faces` layers from `base_array`, or TYPE 13 (2D_ARRAY) of that many layers
/// (RDNA2 ISA Table 45: TYPE 11 is CUBE, DEPTH w4 bits 0..12 the last slice, BASE_ARRAY w4 bits 16..28).
fn tsharp(base: u64, ty: u32, faces: u32, base_array: u32) -> [u32; 8] {
    let components = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    [
        (base >> 8) as u32, ((base >> 40) as u32 & 0xff) | (22 << 20) | (3 << 30),
        15 | (63 << 14) | (1 << 31), components | (24 << 20) | (ty << 28), (faces + base_array - 1) | (base_array << 16), 0, 0, 0,
    ]
}

fn range(e: &Entry, w: &[u32; 8], write: bool) -> Result<GuestRange, &'static str> {
    let s = texture_spec(w).unwrap();
    let native_only = e.native_only_depth_read(&s, write);
    e.take_texture_range(&mut Evaluation::<SealOff>::off(), DsPlane::Depth, &s, write, native_only)
}

/// A sampled cube (6 layers) and cube array (12) view of the depth image the depth target made is the plane of those layers, on
/// the plain and the HTILE-backed route; a base array slice of a cube is the same plane; a view of the layers a smaller image
/// has grows the plane as a 2D array's does. Must change nothing: the 2D array view of the same layers is the same range.
#[test]
fn fixm5cube_a_cube_view_of_a_depth_target_image_is_its_layers() {
    for htile in [false, true] {
        for layers in [6, 12] {
            let (e, d) = held(htile, layers);
            assert_eq!(e.depth_layout.unwrap().htile_range().is_some(), htile);
            let want = d.depth.range();
            let cube = tsharp(DEPTH, 11, layers, 0);
            assert_eq!(range(&e, &cube, false), Ok(want), "htile {htile} layers {layers}");
            assert_eq!(range(&e, &tsharp(DEPTH, 13, layers, 0), false), Ok(want), "the 2D array view: unchanged");
        }
        // A cube out of the middle of a 12 layer image: the plane of its own 6 layers.
        let (e, d) = held(htile, 12);
        let stride = d.depth.slice_stride();
        assert_eq!(range(&e, &tsharp(DEPTH, 11, 6, 6), false), Ok(GuestRange { base: DEPTH + 6 * stride, len: 6 * stride }));
        // The one layer image grows to the cube's layers (the plane the growth would hold), as an array read grows it.
        let (one, d1) = held(htile, 1);
        assert_eq!(range(&one, &tsharp(DEPTH, 11, 6, 0), false), Ok(d1.resized(6).unwrap().depth.range()));
        assert_eq!(range(&one, &tsharp(DEPTH, 13, 6, 0), false), Ok(d1.resized(6).unwrap().depth.range()));
    }
}

/// What cannot be a cube is named by the field: a non-square image or a view that is not whole cubes
/// (`texture_depth_cube_shape`), a multisampled image (`texture_depth_cube_multisampled`, VUID-VkImageCreateInfo-samples-02257);
/// a store through a cube T# stays `surface_alias_mismatch`, and a depth image a texture read made keeps its own rule
/// (it is not asked the target image's shape).
#[test]
fn fixm5cube_what_cannot_be_a_cube_is_named() {
    for htile in [false, true] {
        let (e, _) = held(htile, 6);
        let cube = tsharp(DEPTH, 11, 6, 0);
        let s = texture_spec(&cube).unwrap();
        assert_eq!(e.cube_view_refusal(&s), None);
        // Not square.
        let mut wide = held(htile, 6).0;
        wide.height = 32;
        assert_eq!(wide.cube_view_refusal(&s), Some(name::TEXTURE_DEPTH_CUBE_SHAPE));
        assert_eq!(range(&wide, &cube, false), Err(name::TEXTURE_DEPTH_CUBE_SHAPE));
        // Layers that are not whole cubes (no T# decodes to one; the check is the view's own).
        for layers in [0, 1, 5, 7, 11] {
            assert_eq!(e.cube_view_refusal(&TextureSpec { view_layers: layers, ..s.clone() }), Some(name::TEXTURE_DEPTH_CUBE_SHAPE), "{layers}");
        }
        for layers in [6, 12, 18] {
            assert_eq!(e.cube_view_refusal(&TextureSpec { view_layers: layers, ..s.clone() }), None, "{layers}");
        }
        // Multisampled.
        let mut ms = held(htile, 6).0;
        ms.samples = 4;
        assert_eq!(ms.cube_view_refusal(&s), Some(name::TEXTURE_DEPTH_CUBE_MSAA));
        // A store through a cube T# is no sampled cube view.
        assert_eq!(range(&e, &cube, true), Err(name::SURFACE_ALIAS));
        // A depth image a texture read made: the earlier rule, no shape check of the target's image.
        let mut texture = held(htile, 6).0;
        texture.height = 32;
        texture.made = Made::Texture;
        assert_ne!(range(&texture, &cube, false), Err(name::TEXTURE_DEPTH_CUBE_SHAPE));
        assert_ne!(range(&texture, &cube, true), Err(name::SURFACE_ALIAS));
    }
}

/// The create info of a depth image, on made-up device reports: a square image of six layers or more is `CUBE_COMPATIBLE` when
/// the device lists the format and usage with the flag and the image within its limits; otherwise it is plain. Must change nothing:
/// a one layer image, a five layer image and a non-square one are made exactly as before (plain, and the device is not asked);
/// a multisampled image is never made with the flag.
#[test]
fn fixm5cube_a_square_depth_array_is_made_cube_compatible_when_offered() {
    let features = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
    let req = |w: u32, h: u32, layers: u32| Request { format: F::D32_SFLOAT, volume: false, cube: false, width: w, height: h, depth: 1, levels: 1, layers, target: false };
    let fits = ci::CubeLimits { extent: 4096, layers: 256, mips: 13 };
    let asked = std::cell::Cell::new(Vec::new());
    for format in [F::D32_SFLOAT, F::D16_UNORM, F::D32_SFLOAT_S8_UINT, F::D24_UNORM_S8_UINT] {
        for layers in [6u32, 7, 80, 256] {
            let request = Request { format, ..req(1024, 1024, layers) };
            let offered = ci::decide(&request, features, |usage| {
                let mut v = asked.take();
                v.push(usage);
                asked.set(v);
                Some(fits)
            }).unwrap();
            assert!(offered.cube_ok, "{format:?} x{layers}");
            assert_eq!(offered.flags, vk::ImageCreateFlags::CUBE_COMPATIBLE);
            assert!(offered.usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED));
            assert_eq!((offered.image_type, offered.samples, offered.array_layers), (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, layers));
            // The device does not list the format and usage with the flag: made plain, as before.
            let refused = ci::decide(&request, features, |_| None).unwrap();
            assert!(!refused.cube_ok && refused.flags.is_empty(), "{format:?} x{layers}");
            // Listed, but the image is beyond the listed limits (layers, extent): plain.
            for limits in [ci::CubeLimits { layers: layers - 1, ..fits }, ci::CubeLimits { extent: 1023, ..fits }, ci::CubeLimits { mips: 0, ..fits }] {
                let over = ci::decide(&request, features, |_| Some(limits)).unwrap();
                assert!(!over.cube_ok && over.flags.is_empty(), "{limits:?}");
            }
            // The rest of the create info is the plain image's.
            assert_eq!(ci::CreateSpec { flags: vk::ImageCreateFlags::empty(), cube_ok: false, ..offered }, refused);
        }
    }
    assert!(!asked.take().is_empty());
    // Must change nothing.
    for (w, h, layers) in [(1024, 1024, 1), (1024, 1024, 5), (1024, 512, 6), (512, 1024, 80), (1024, 1023, 6)] {
        let spec = ci::decide(&req(w, h, layers), features, |_| panic!("the cube limits were asked for a shape that cannot be cube compatible")).unwrap();
        assert!(!spec.cube_ok && spec.flags.is_empty(), "{w}x{h} x{layers}");
    }
    // A multisampled depth image: the shape is the device's (`msaaimg::shape`), never cube compatible
    // (VUID-VkImageCreateInfo-samples-02257), whatever the layers.
    let counts = |_: vk::ImageUsageFlags, _: vk::ImageCreateFlags| vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
    let shape = msaaimg::shape(4, true, false, false, false, false, counts).unwrap();
    let ms = ci::create_msaa_spec(&NativeImages::new().contents.ledger.diagnostics, &req(1024, 1024, 6), &shape);
    assert!(!ms.cube_ok && !ms.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE));
}

/// The refusal comes before anything is held: a cube view over the plane's HTILE or stencil that the growth would overlap is the
/// layout's own refusal (`DepthLayout::resized`), as for a 2D array view.
#[test]
fn fixm5cube_a_cube_view_that_grows_into_the_htile_refuses_as_a_2d_array_does() {
    let (e, d) = held(true, 1);
    let gap = ((META - DEPTH) / d.depth.slice_stride()) as u32;
    let over = (6..=gap + 6).find(|&n| d.resized(n).is_err());
    if let Some(over) = over.filter(|n| n % 6 == 0) {
        let refused = d.resized(over).unwrap_err();
        assert_eq!(range(&e, &tsharp(DEPTH, 11, over, 0), false), Err(refused));
        assert_eq!(range(&e, &tsharp(DEPTH, 13, over, 0), false), Err(refused));
    }
}

/// `PlaneLayout` is untouched by the cube view: the held plane's own range for the same layers, the 2D view of layer 0.
#[test]
fn fixm5cube_a_two_d_view_of_a_cube_image_binds_as_before() {
    for htile in [false, true] {
        let (e, d) = held(htile, 6);
        let one: PlaneLayout = d.depth;
        let w2d = tsharp(DEPTH, 9, 1, 0);
        let s = texture_spec(&w2d).unwrap();
        assert_eq!(e.take_texture_range(&mut Evaluation::<SealOff>::off(), DsPlane::Depth, &s, false, e.native_only_depth_read(&s, false)).map(|r| r.base), Ok(one.range().base));
    }
}
