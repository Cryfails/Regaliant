use super::*;

#[test]
fn a_depth_bind_replaces_an_image_only_reads_made() {
    let t = title_depth();
    // The title: gfx #34 read the plane as R32 before any draw bound it, nothing wrote it.
    assert!(replaces_depth_read(&held(Made::Texture, vk::Format::R32_SFLOAT, false), &t));
    // Anything a write touched (recorded, attempted, or native work of an earlier frame) is not the save's: the depth image
    // is made from the save and takes the written image's bytes through a buffer (`holds_depth_plane` holds either way).
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R32_SFLOAT, true), &t));
    assert!(holds_depth_plane(&held(Made::Texture, vk::Format::R32_SFLOAT, true), &t));
    assert!(holds_depth_plane(&held(Made::Texture, vk::Format::R32_SFLOAT, false), &t));
    assert!(!holds_depth_plane(&held(Made::Color, vk::Format::R32_SFLOAT, true), &t));
    assert!(!holds_depth_plane(&SurfaceFacts { levels: 2, ..held(Made::Texture, vk::Format::R32_SFLOAT, true) }, &t));
    assert!(!holds_depth_plane(&SurfaceFacts { sw_mode: 27, ..held(Made::Texture, vk::Format::R32_SFLOAT, true) }, &t));
    // Not a read-made image, or not the depth family's colour format, or not the target's size.
    assert!(!replaces_depth_read(&held(Made::Depth, vk::Format::D32_SFLOAT, false), &t));
    assert!(!replaces_depth_read(&held(Made::Color, vk::Format::R32_SFLOAT, false), &t));
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R16_UNORM, false), &t));
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R8G8B8A8_UNORM, false), &t));
    assert!(!replaces_depth_read(&SurfaceFacts { width: 1920, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    // A read of more or fewer layers than the target names is replaced too: the depth image has the larger count.
    assert!(replaces_depth_read(&SurfaceFacts { layers: 80, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    assert!(!replaces_depth_read(&SurfaceFacts { levels: 2, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    assert!(!replaces_depth_read(&SurfaceFacts { sw_mode: 27, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    // The 16-bit family replaces for a 16-bit target only.
    let d16 = TargetSpec { format: vk::Format::D16_UNORM, ..t };
    assert!(replaces_depth_read(&held(Made::Texture, vk::Format::R16_UNORM, false), &d16));
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R32_SFLOAT, false), &d16));
}

#[test]
fn a_stencil_plane_image_only_reads_made_is_replaced_the_same_way() {
    let t = title_depth();
    assert!(replaces_stencil_read(&held(Made::Texture, vk::Format::R8_UINT, false), &t));
    assert!(!replaces_stencil_read(&held(Made::Texture, vk::Format::R8_UINT, true), &t), "written: not the save's");
    // A written plane image still holds the plane: its bytes are copied into the stencil aspect. The plane's own swizzle mode
    // (DB_STENCIL_INFO) must be the image's, else it is another interpretation of the memory.
    assert!(holds_stencil_plane(&held(Made::Texture, vk::Format::R8_UINT, true), &t));
    assert!(!holds_stencil_plane(&SurfaceFacts { sw_mode: 27, ..held(Made::Texture, vk::Format::R8_UINT, true) }, &t));
    assert!(!holds_stencil_plane(&SurfaceFacts { layers: 2, ..held(Made::Texture, vk::Format::R8_UINT, true) }, &t));
    assert!(!replaces_stencil_read(&held(Made::Texture, vk::Format::R8_UNORM, false), &t));
    assert!(!replaces_stencil_read(&held(Made::Color, vk::Format::R8_UINT, false), &t));
    assert!(!replaces_stencil_read(&SurfaceFacts { height: 1080, ..held(Made::Texture, vk::Format::R8_UINT, false) }, &t));
}

#[test]
fn the_planes_of_a_depth_image_are_read_through_the_depth_and_the_stencil_aspect() {
    // After the first bind (gfx #31) the image is the D32 with S8 the target made.
    let img = held(Made::Depth, vk::Format::D32_SFLOAT_S8_UINT, true);
    // gfx #34: the 32_FLOAT T# at the depth base is the depth plane.
    let depth = plane_tsharp(0x10c7880000, 22);
    assert_eq!(depth.format, vk::Format::R32_SFLOAT);
    assert!(reads_depth_plane(&img, &depth));
    assert!(!reads_depth_plane(&SurfaceFacts { sw_mode: 27, ..img }, &depth));
    // gfx #59: the 8_UINT T# at the stencil base is the stencil plane (unsigned, 8 bits, the image's size, one layer).
    let stencil = plane_tsharp(0x10c9860000, 5);
    assert_eq!(stencil.format, vk::Format::R8_UINT);
    assert!(stencil_fits(&img, &stencil, false));
    assert!(!stencil_fits(&img, &stencil, true), "a store through the stencil T# is not a read of the plane");
    assert!(!reads_depth_plane(&img, &stencil), "and the 8-bit T# is not the depth plane");
    // A T# of another size, another format or an array is not the plane.
    assert!(!stencil_fits(&SurfaceFacts { width: 1920, ..img }, &stencil, false));
    assert!(!stencil_fits(&img, &depth, false));
    // A colour image is no depth plane whatever the T# says.
    assert!(!reads_depth_plane(&held(Made::Texture, vk::Format::R32_SFLOAT, false), &depth));
}

#[test]
fn a_planes_start_holes_are_its_own_and_the_surfaces() {
    let pending: Vec<String> = [name::TARGET_HTILE, name::TARGET_STENCIL].iter().map(|s| s.to_string()).collect();
    let depth: Vec<&String> = plane_holes(&pending, false).collect();
    assert_eq!(depth, [&name::TARGET_HTILE.to_string()], "the depth plane names the HTILE, not the stencil");
    let stencil: Vec<&String> = plane_holes(&pending, true).collect();
    assert_eq!(stencil.len(), 2);
    // The reason a compressed depth target keeps `target_htile` is named, and no clear is made for it.
    assert_eq!(name::DEPTH_FAST_CLEAR_UNPROVEN, "depth_fast_clear_unproven");
    assert_eq!(name::IMAGE_PLANE_BUFFER_WRITE, "image_plane_buffer_write");
}

/// A fill of this frame over a DCC texture's metadata, whole or partial, is later than the frame start the old core's saved image is
/// of: `dcc_meta_touched` says so (so the saved record is not taken in its place); no fill, or a fill elsewhere, does not.
#[test]
fn a_fill_over_a_dcc_textures_metadata_comes_after_the_saved_image() {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (width, height) = (3840u32 - 1, 2160u32 - 1);
    let on = DCC_ENABLE | DCC_PIPE_ALIGNED;
    let words = [0x0010_0000, (71 << 20) | ((width & 3) << 30), (width >> 2) | (height << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (0x80 << 24), 0x0010_ea7f];
    let s = texture_spec(&words).unwrap();
    let mut im = NativeImages::new();
    assert!(!im.dcc_meta_touched(&s), "no fill held");
    im.refills.meta.add(0x10ea_7000_00, 0x10ea_7100_00, 0);
    assert!(!im.dcc_meta_touched(&s), "a fill elsewhere");
    // The whole extent (0x10ea7f8000 + 0x48000) and a part of it.
    im.refills.meta.add(0x10ea_7f80_00, 0x10ea_7f80_00 + 0x48000, 0);
    assert!(im.dcc_meta_touched(&s));
    let mut part = NativeImages::new();
    part.refills.meta.add(0x10ea_7f80_00 + 0x1000, 0x10ea_7f80_00 + 0x2000, 0);
    assert!(part.dcc_meta_touched(&s), "a partial fill replaced part of the record too");
    // A T# without compression names no metadata.
    let mut plain = words;
    plain[6] = 0;
    plain[7] = 0;
    assert!(!im.dcc_meta_touched(&texture_spec(&plain).unwrap()));
}

/// A DCC texture of T# format number `format` (64KB_R_X, 3840x2160, one level), the metadata extent its own, and a fill of exactly that extent
/// holding the code byte `code` in every byte: what `texture_dcc_clear` gives for it, and whether the fill is still held afterwards. The T#'s
/// word 6 has `Alpha is on MSB` set (the game sets it for a surface whose swap is not reversed).
fn dcc_texture_clear(format: u32, code: u8) -> (Option<vk::ClearColorValue>, bool, Vec<String>) {
    dcc_texture_fill(format, DCC_ALPHA_ON_MSB, |lo, size| (lo, lo + size), code, false).0
}

/// [`dcc_texture_clear`] with the T#'s word 6 `extra` bits, a fill `span(lo, size)` of the metadata (a range that is not the whole extent
/// is a partial fill), and the census asked (`on`): also the census row count of the partial fills.
fn dcc_texture_fill(format: u32, extra: u32, span: impl Fn(u64, u64) -> (u64, u64), code: u8, on_census: bool) -> ((Option<vk::ClearColorValue>, bool, Vec<String>), u64) {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (width, height) = (3840u32 - 1, 2160u32 - 1);
    let on = DCC_ENABLE | DCC_PIPE_ALIGNED | extra;
    let words = [0x0010_0000, (format << 20) | ((width & 3) << 30), (width >> 2) | (height << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (0x80 << 24), 0x0010_ea7f];
    let s = texture_spec(&words).unwrap();
    let (lo, size) = texture_dcc_meta(&s).unwrap();
    let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
    im.recorders.counts.set_on(on_census);
    let (a, b) = span(lo, size);
    im.refills.meta.add(a, b, u32::from_ne_bytes([code; 4]));
    let got = im.texture_dcc_clear(&s);
    if got.is_none() {
        // A second look at the same texture (a later draw of the frame) adds nothing to the count.
        im.texture_dcc_clear(&s);
    }
    let held = !matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::None);
    let partial = im.census_names().into_iter().find(|(n, _)| *n == name::TEXTURE_DCC_FILL_PARTIAL).map_or(0, |(_, c)| c);
    ((got, held, im.frame_census.fill_lines.clone()), partial)
}

/// A DCC texture whose metadata a proven fill holds with the code 0x40, 0x80 or 0xC0 is cleared to the code's value in the T#'s own format and number
/// kind (G391: a texture is the first user, no writing target names another format). Each field of a code and each number kind has a case, and the
/// codes that keep their refusal keep it and leave the fill pending (the same as before for the bytes that are no code).
#[test]
fn a_dcc_texture_is_cleared_by_the_code_in_its_own_format() {
    // T# format numbers: 56 RGBA8 UNORM, 20 R32 UINT, 12 R16 SINT, 14 RG8 UNORM, 54 RGB10A2 UINT, 71 RGBA16 float, 36 11_11_10 float, 1 R8 UNORM.
    unsafe {
        // 0xC0: RGBA8 UNORM 1.0, R32_UINT the maximum, R16_SINT the signed maximum.
        let (v, held, lines) = dcc_texture_clear(56, 0xC0);
        assert_eq!(v.unwrap().float32, [1.0; 4]);
        assert!(!held, "the clear took the fill");
        assert!(lines.iter().any(|l| l.contains(name::TEXTURE_DCC_CLEAR_VIEW_FORMAT)), "{lines:?}");
        assert_eq!(dcc_texture_clear(20, 0xC0).0.unwrap().uint32[0], 0xFFFF_FFFF);
        assert_eq!(dcc_texture_clear(12, 0xC0).0.unwrap().int32[0], 0x7FFF);
        assert_eq!(dcc_texture_clear(54, 0xC0).0.unwrap().uint32, [1023, 1023, 1023, 3]);
        assert_eq!(dcc_texture_clear(71, 0xC0).0.unwrap().float32, [1.0; 4]);
        assert_eq!(dcc_texture_clear(36, 0xC0).0.unwrap().float32, [1.0, 1.0, 1.0, 0.0]);
        // 0x40: alpha 1, colour 0. 0x80: colour 1, alpha 0.
        assert_eq!(dcc_texture_clear(56, 0x40).0.unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(dcc_texture_clear(56, 0x80).0.unwrap().float32, [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(dcc_texture_clear(54, 0x40).0.unwrap().uint32, [0, 0, 0, 3]);
        assert_eq!(dcc_texture_clear(14, 0x40).0.unwrap().float32, [0.0, 1.0, 0.0, 0.0]);
        // 0x00 is the zero it always was (must change nothing), in the format's number kind.
        let (v, held, lines) = dcc_texture_clear(56, 0x00);
        assert_eq!(v.unwrap().float32, [0.0; 4]);
        assert!(!held);
        assert!(lines.iter().any(|l| l.contains("cleared to zero")), "{lines:?}");
        assert_eq!(dcc_texture_clear(20, 0x00).0.unwrap().uint32, [0; 4]);
    }
    // 0x20 stays refused, by its new name, and the fill is left pending for a target that binds the image.
    let (v, held, lines) = dcc_texture_clear(56, 0x20);
    assert!(v.is_none() && held);
    assert!(lines.iter().any(|l| l.contains(metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD)), "{lines:?}");
    // A mixed code on a format with one channel or three has no alpha to name: refused, fill pending.
    for f in [20, 1, 36] {
        let (v, held, lines) = dcc_texture_clear(f, 0x40);
        assert!(v.is_none() && held, "format {f}");
        assert!(lines.iter().any(|l| l.contains(metaclear::name::TEXTURE_DCC_ALPHA_UNPROVEN)), "{lines:?}");
    }
    // Bytes that are no code keep the refusals they had (must change nothing).
    for (b, why) in [(0x10u8, metaclear::name::DCC_COMP_TO_SINGLE), (0xFF, metaclear::name::DCC_UNCOMPRESSED), (0x22, metaclear::name::DCC_CODE_UNKNOWN)] {
        let (v, held, lines) = dcc_texture_clear(56, b);
        assert!(v.is_none() && held, "byte {b:#x}");
        assert!(lines.iter().any(|l| l.contains(why)), "{lines:?}");
    }
    // The old name is gone: nothing of the frame's text names a writer's format.
    assert!(!dcc_texture_clear(56, 0xC0).2.iter().any(|l| l.contains("writer_unproven")));
}

/// A mixed code (0x40, 0x80) finds its alpha channel from the T# bit "Alpha is on MSB" (word 6 bit 22, RDNA2 ISA Table 45) and the layout
/// (Mesa `gfx8_get_dcc_clear_parameters`: the most significant stored channel when the swap is not reversed, else channel 0). A reversed
/// swap (bit clear) is a proven position, counted by `texture_dcc_clear_reversed_swap`; a layout with one narrow channel whose bit says
/// the alpha is elsewhere names no channel and is refused by `texture_dcc_alpha_layout_unproven`. The codes that name no alpha (0xC0,
/// 0x00) do not depend on the bit (must change nothing).
#[test]
fn a_dcc_texture_with_a_reversed_swap_has_its_alpha_on_channel_zero() {
    unsafe {
        // 56 RGBA8 UNORM, 71 RGBA16 float, 14 RG8 UNORM (two channels), 60 RGBA8 UINT: bit clear, alpha is stored channel 0.
        assert_eq!(dcc_texture_fill(56, 0, |lo, size| (lo, lo + size), 0x40, false).0 .0.unwrap().float32, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(dcc_texture_fill(56, 0, |lo, size| (lo, lo + size), 0x80, false).0 .0.unwrap().float32, [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(dcc_texture_fill(71, 0, |lo, size| (lo, lo + size), 0x40, false).0 .0.unwrap().float32, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(dcc_texture_fill(14, 0, |lo, size| (lo, lo + size), 0x40, false).0 .0.unwrap().float32, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(dcc_texture_fill(60, 0, |lo, size| (lo, lo + size), 0x80, false).0 .0.unwrap().uint32, [0, 255, 255, 255]);
        // The same textures with the bit set (not reversed): the last channel, as before (must change nothing).
        assert_eq!(dcc_texture_clear(56, 0x40).0.unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(dcc_texture_clear(14, 0x40).0.unwrap().float32, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(dcc_texture_clear(60, 0x80).0.unwrap().uint32, [255, 255, 255, 0]);
    }
    // 2_10_10_10 UINT (54): its narrow channel is the top one, so a reversed swap (alpha on channel 0, a 10 bit colour channel) has no clear.
    for code in [0x40u8, 0x80] {
        let (v, held, lines) = dcc_texture_fill(54, 0, |lo, size| (lo, lo + size), code, false).0;
        assert!(v.is_none() && held, "code {code:#x}");
        assert!(lines.iter().any(|l| l.contains(metaclear::name::TEXTURE_DCC_ALPHA_LAYOUT_UNPROVEN)), "{lines:?}");
    }
    assert_eq!(metaclear::name::TEXTURE_DCC_ALPHA_LAYOUT_UNPROVEN, "texture_dcc_alpha_layout_unproven");
    // 0xC0 and 0x00 name no alpha: the bit changes nothing.
    for f in [56u32, 54, 71, 14, 60] {
        for code in [0xC0u8, 0x00] {
            let (a, ha, _) = dcc_texture_fill(f, 0, |lo, size| (lo, lo + size), code, false).0;
            let (b, hb, _) = dcc_texture_fill(f, DCC_ALPHA_ON_MSB, |lo, size| (lo, lo + size), code, false).0;
            assert!(a.is_some() && b.is_some() && !ha && !hb, "format {f} code {code:#x}");
            unsafe { assert_eq!(a.unwrap().uint32, b.unwrap().uint32, "format {f} code {code:#x}") };
        }
    }
    // A format with no alpha channel to name keeps its own name whatever the bit says (the channel count is judged first).
    for bit in [0, DCC_ALPHA_ON_MSB] {
        let (v, held, lines) = dcc_texture_fill(20, bit, |lo, size| (lo, lo + size), 0x40, false).0;
        assert!(v.is_none() && held);
        assert!(lines.iter().any(|l| l.contains(metaclear::name::TEXTURE_DCC_ALPHA_UNPROVEN)), "{lines:?}");
    }
    // The census counts the reversed clears apart: one reversed mixed clear is one in each of the two rows; a bit-set clear only in the first.
    let count = |extra: u32, code: u8| {
        let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        let (width, height) = (3840u32 - 1, 2160u32 - 1);
        let on = DCC_ENABLE | DCC_PIPE_ALIGNED | extra;
        let words = [0x0010_0000, (56u32 << 20) | ((width & 3) << 30), (width >> 2) | (height << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (0x80 << 24), 0x0010_ea7f];
        let s = texture_spec(&words).unwrap();
        let (lo, size) = texture_dcc_meta(&s).unwrap();
        let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
        im.refills.meta.add(lo, lo + size, u32::from_ne_bytes([code; 4]));
        assert!(im.texture_dcc_clear(&s).is_some());
        let row = |n: &str| im.census_names().into_iter().find(|(m, _)| *m == n).unwrap().1;
        (row(name::TEXTURE_DCC_CLEAR_VIEW_FORMAT), row(name::TEXTURE_DCC_CLEAR_REVERSED_SWAP), im.frame_census.fill_lines.clone())
    };
    let (view, rev, lines) = count(0, 0x40);
    assert_eq!((view, rev), (1, 1));
    assert!(lines.iter().any(|l| l.contains(name::TEXTURE_DCC_CLEAR_REVERSED_SWAP)), "{lines:?}");
    assert_eq!((count(DCC_ALPHA_ON_MSB, 0x40).0, count(DCC_ALPHA_ON_MSB, 0x40).1), (1, 0));
    assert_eq!(count(0, 0xC0).1, 0, "0xC0 names no alpha: not a reversed read");
    assert_eq!(name::TEXTURE_DCC_CLEAR_REVERSED_SWAP, "texture_dcc_clear_reversed_swap");
}

/// The T# formats the old table has no Vulkan format for are mapped by the native path when the device offers them (`vkformat`), and a DCC
/// texture of one is cleared in the Vulkan format's own component order: 4_4_4_4 as A4B4G4R4 (identity) or, on a device without it, as
/// R4G4B4A4 (reversed); 5_5_5_1 as R5G5B5A1 (reversed); 1_5_5_5 as A1B5G5R5 (identity) or A1R5G5B5; 2_10_10_10 SNORM and SINT as the A2B10G10R10 forms.
#[test]
fn the_new_texture_formats_decode_and_clear_in_the_formats_own_order() {
    use crate::gpu::native_frame::images::tsharp::vkformat::made_up_device;
    use vk::Format as F;
    let ff = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
    let t = |fmt: u32| texture_spec(&with(1, (fmt << 20) | (3 << 30)));
    unsafe {
        // The unlimited device: every candidate offered, the best taken.
        made_up_device(None);
        let s = t(135).unwrap();
        assert_eq!((s.format, s.chan), (F::R5G5B5A1_UNORM_PACK16, [3, 2, 1, 0]));
        // dst_sel XYZW (stored x y z w) reads components A B G R of the format.
        assert_eq!((s.swizzle.r, s.swizzle.g, s.swizzle.b, s.swizzle.a), (vk::ComponentSwizzle::A, vk::ComponentSwizzle::B, vk::ComponentSwizzle::G, vk::ComponentSwizzle::R));
        let s = t(136).unwrap();
        assert_eq!((s.format, s.chan, s.swizzle.r), (F::A4B4G4R4_UNORM_PACK16, [0, 1, 2, 3], vk::ComponentSwizzle::R));
        assert_eq!(t(134).unwrap().format, F::A1B5G5R5_UNORM_PACK16_KHR);
        assert_eq!(t(51).unwrap().format, F::A2B10G10R10_SNORM_PACK32);
        assert_eq!(t(55).unwrap().format, F::A2B10G10R10_SINT_PACK32);
        // 10_10_10_2 is repacked into the A2B10G10R10 form of its number kind (`NativeLayout::repack`): stored channel 0 (the 2 bits) is the A
        // component, 1, 2, 3 are R, G, B. Its scaled kinds have no sampled Vulkan format whatever the device offers.
        for (id, f) in [(44u32, F::A2B10G10R10_UNORM_PACK32), (45, F::A2B10G10R10_SNORM_PACK32), (48, F::A2B10G10R10_UINT_PACK32), (49, F::A2B10G10R10_SINT_PACK32)] {
            let s = t(id).unwrap();
            assert_eq!((s.format, s.chan), (f, [3, 0, 1, 2]), "id {id}");
            assert!(s.layout.as_ref().unwrap().repack, "id {id}");
            assert_eq!((s.swizzle.r, s.swizzle.g, s.swizzle.b, s.swizzle.a), (vk::ComponentSwizzle::A, vk::ComponentSwizzle::R, vk::ComponentSwizzle::G, vk::ComponentSwizzle::B), "id {id}");
        }
        for id in [46u32, 47] {
            assert_eq!(t(id).err(), Some(name::TEXTURE_FORMAT), "id {id}");
        }
        // A DCC clear of a 10_10_10_2 texture: its alpha is stored channel 0 (the layout's narrow channel, the swap bit clear), which is the A
        // component of the repacked image; the 10-bit channels follow the repack (R = stored 1, G = 2, B = 3). UNORM 0x40 clears alpha to 1.
        assert_eq!(dcc_texture_fill(44, 0, |lo, size| (lo, lo + size), 0x40, false).0 .0.unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(dcc_texture_fill(44, 0, |lo, size| (lo, lo + size), 0x80, false).0 .0.unwrap().float32, [1.0, 1.0, 1.0, 0.0]);
        // SINT: the 10-bit channels hold the signed maximum 511, the 2-bit alpha channel 1 (stored channel 0 is the component A, so it is the last of int32).
        assert_eq!(dcc_texture_fill(49, 0, |lo, size| (lo, lo + size), 0xC0, false).0 .0.unwrap().int32, [511, 511, 511, 1]);
        // A DCC clear of each: stored order from the rule, component order from the format. 4_4_4_4 with the bit set: alpha is stored channel 3.
        assert_eq!(dcc_texture_clear(136, 0x40).0.unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
        // 5_5_5_1 (narrow channel 0), bit clear: alpha 1 is stored channel 0, which is the A component of R5G5B5A1.
        assert_eq!(dcc_texture_fill(135, 0, |lo, size| (lo, lo + size), 0x40, false).0 .0.unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(dcc_texture_fill(135, 0, |lo, size| (lo, lo + size), 0x80, false).0 .0.unwrap().float32, [1.0, 1.0, 1.0, 0.0]);
        // 5_5_5_1 with the bit set, or 1_5_5_5 with it clear: the layout and the bit disagree, no value.
        assert!(dcc_texture_clear(135, 0x40).0.is_none());
        assert!(dcc_texture_fill(134, 0, |lo, size| (lo, lo + size), 0x40, false).0 .0.is_none());
        assert_eq!(dcc_texture_clear(134, 0x40).0.unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
        // SINT: the signed maximum of 10 bits and 1 for the 2 bit alpha channel's 1.
        assert_eq!(dcc_texture_clear(55, 0xC0).0.unwrap().int32, [511, 511, 511, 1]);

        // A device that offers only the reversed 4444: the stored alpha (channel 3, the top nibble) is the R component of that format.
        made_up_device(Some((true, [(F::R4G4B4A4_UNORM_PACK16, ff)].into_iter().collect())));
        let s = t(136).unwrap();
        assert_eq!((s.format, s.chan, s.swizzle.r, s.swizzle.a), (F::R4G4B4A4_UNORM_PACK16, [3, 2, 1, 0], vk::ComponentSwizzle::A, vk::ComponentSwizzle::R));
        assert_eq!(dcc_texture_clear(136, 0x40).0.unwrap().float32, [1.0, 0.0, 0.0, 0.0]);
        // The others are not offered by that device: the named fallback, never a near format.
        for id in [51u32, 55, 134, 135, 44, 45, 48, 49] {
            assert_eq!(t(id).err(), Some(name::TEXTURE_FORMAT_NOT_OFFERED), "id {id}");
        }
        // Must change nothing: a format the old table maps asks nothing of the device and keeps the identity order.
        made_up_device(Some((false, std::collections::HashMap::new())));
        let s = t(56).unwrap();
        assert_eq!((s.format, s.chan), (F::R8G8B8A8_UNORM, [0, 1, 2, 3]));
        assert_eq!(t(50).unwrap().format, F::A2B10G10R10_UNORM_PACK32);
        made_up_device(None);
    }
}

/// A fill that covers the metadata of a DCC texture in part only (it starts after the first byte of the range, or ends before the last one) is the
/// named refusal `texture_dcc_fill_partial`: nothing is cleared, the fill stays pending, and the census counts the range once however often it is
/// looked at. A fill of the whole range (must change nothing) is the clear and counts nothing; a fill that covers the range and more is
/// `texture_dcc_clear_unproven` as before and is not a partial one.
#[test]
fn a_partial_fill_of_a_dcc_textures_metadata_is_counted_and_stays_pending() {
    for span in [(0x100u64, 0u64), (0, 0x100)] {
        let ((v, held, lines), partial) = dcc_texture_fill(56, DCC_ALPHA_ON_MSB, |lo, size| if span.0 != 0 { (lo + span.0, lo + size) } else { (lo, lo + size - span.1) }, 0xC0, true);
        assert!(v.is_none() && held, "{span:?}");
        assert!(lines.iter().any(|l| l.contains(name::TEXTURE_DCC_FILL_PARTIAL)), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains(name::TEXTURE_DCC_CLEAR)), "{lines:?}");
        assert_eq!(partial, 1, "{span:?}: counted once for two looks");
    }
    assert_eq!(name::TEXTURE_DCC_FILL_PARTIAL, "texture_dcc_fill_partial");
    // The whole range: cleared, nothing counted.
    let ((v, held, _), partial) = dcc_texture_fill(56, DCC_ALPHA_ON_MSB, |lo, size| (lo, lo + size), 0xC0, true);
    assert!(v.is_some() && !held);
    assert_eq!(partial, 0);
    // A fill that covers the range and more: the old refusal, not the partial one (must change nothing).
    let ((v, held, lines), partial) = dcc_texture_fill(56, DCC_ALPHA_ON_MSB, |lo, size| (lo, lo + size + 0x1000), 0xC0, true);
    assert!(v.is_none() && held);
    assert!(lines.iter().any(|l| l.contains(name::TEXTURE_DCC_CLEAR)), "{lines:?}");
    assert_eq!(partial, 0);
    // The count restarts with the frame.
    let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
    im.frame_census.dcc_partial.insert(0x1000);
    assert_eq!(im.census_names().into_iter().find(|(n, _)| *n == name::TEXTURE_DCC_FILL_PARTIAL).unwrap().1, 1);
    im.frame_census.dcc_partial.clear();
    assert_eq!(im.census_names().into_iter().find(|(n, _)| *n == name::TEXTURE_DCC_FILL_PARTIAL).unwrap().1, 0);
}

#[test]
fn a_whole_image_metadata_clear_drops_the_carried_name() {
    let p = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    // A carried D32 target and an HTILE clear: no names left.
    assert!(pending_after_meta_clear(&p(&[name::TARGET_HTILE, name::CARRY_INCOMPLETE]), &[name::TARGET_HTILE], true).is_empty());
    // A carried colour target and a DCC clear: no names left.
    assert!(pending_after_meta_clear(&p(&[name::TARGET_DCC, name::CARRY_INCOMPLETE]), &[name::TARGET_DCC], true).is_empty());
    // Must change nothing: a D32S8 target cleared with stencil None keeps the carried name and its stencil name.
    assert_eq!(pending_after_meta_clear(&p(&[name::TARGET_HTILE, name::TARGET_STENCIL, name::CARRY_INCOMPLETE]), &[name::TARGET_HTILE], false), p(&[name::TARGET_STENCIL, name::CARRY_INCOMPLETE]));
}

// ---------------------------------------------------------------------------------------------------------------------------
// The fast-clear order: a target bound while a proven metadata fill is pending takes it as a Vulkan clear recorded at the bind.
//
// Vulkan spec, "Clear Commands" (vkCmdClearColorImage, vkCmdClearDepthStencilImage): "This command must only be called outside of
// a render pass instance", and the image layout must be TRANSFER_DST_OPTIMAL or GENERAL (VK_IMAGE_USAGE_TRANSFER_DST_BIT). So the
// clear is recorded at the bind, before any draw of the recorder (a draw begins the rendering instance), in TRANSFER_DST_OPTIMAL.
//
// The tests run on the real device (a machine with none skips them and says so): the recorder logs every `cmd()` it hands out and
// every `image_use` it is asked for, in order, and the test's draw stands for the first draw of the frame. After the order is
// checked, the image is read back from the card, so the value a clear wrote is the value the fill word means (`metaclear.rs`:
// PAL `Gfx9Htile::GetClearValue`, Mesa `si_clear.c` for the DCC codes).
// ---------------------------------------------------------------------------------------------------------------------------
pub(in crate::gpu::native_frame::images) mod fast_clear {
    use super::*;
    use crate::gpu::native_frame::compute::GuestRange;
    use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};
    use crate::gpu::native_frame::issue::seam::{BufRef, Io, Recorder, Use};
    use crate::gpu::vk::ctx;
    use ash::vk::Handle;
    use std::collections::HashMap;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Ev {
        /// `image_use` of the image (raw handle) with the use's name.
        Use(u64, String),
        /// The n-th command buffer `cmd()` handed out.
        Cmd(u32),
        /// The test's draw stand-in, recorded through the n-th `cmd()`.
        Draw(u32),
    }

    /// A recorder over a real command buffer that logs the order of what the store asks of it. It never begins a rendering instance.
    pub(in crate::gpu::native_frame::images::tests) struct Rec {
        pool: vk::CommandPool,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        layouts: HashMap<vk::Image, vk::ImageLayout>,
        handed: u32,
        events: Vec<Ev>,
        /// The layout each image was in when the n-th `cmd()` was handed out (the layout the command after it is recorded in).
        layout_at: Vec<(u32, vk::Image, vk::ImageLayout)>,
    }

    impl Rec {
        pub(in crate::gpu::native_frame::images::tests) fn new() -> Rec {
            let c = ctx();
            unsafe {
                let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
                let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cmd")[0];
                let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
                let r = Rec { pool, cmd, fence, layouts: HashMap::new(), handed: 0, events: Vec::new(), layout_at: Vec::new() };
                r.begin();
                r
            }
        }

        fn begin(&self) {
            unsafe { ctx().device.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }.expect("begin");
        }

        /// The first draw of the frame, as far as the order goes: a command recorded through `cmd()` after the bind returned. A scissor
        /// is a legal command anywhere in a command buffer and changes no image.
        fn draw(&mut self) -> u32 {
            let cb = self.cmd();
            let n = self.handed;
            self.events.pop();
            self.events.push(Ev::Draw(n));
            unsafe { ctx().device.cmd_set_scissor(cb, 0, &[vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 1, height: 1 } }]) };
            n
        }

        /// The events with the image handles left out (two runs make two images).
        fn shape(&self) -> Vec<String> {
            self.events
                .iter()
                .map(|e| match e {
                    Ev::Use(_, u) => format!("use {u}"),
                    Ev::Cmd(n) => format!("cmd {n}"),
                    Ev::Draw(n) => format!("draw {n}"),
                })
                .collect()
        }

        /// How many `TransferDst` uses of any image were asked for (a new image's own first contents are one).
        fn dst_uses(&self) -> usize {
            self.events.iter().filter(|e| matches!(e, Ev::Use(_, u) if u == "TransferDst")).count()
        }

        /// Copies `bytes` of the image's `copy` aspect at `layer` to the host (one submit, waited).
        fn read(&mut self, image: vk::Image, barrier_aspect: vk::ImageAspectFlags, copy: vk::ImageAspectFlags, layer: u32, (w, h): (u32, u32), bytes: usize) -> Vec<u8> {
            self.image_use(image, barrier_aspect, Use::TransferSrc);
            let c = ctx();
            let (buf, mem, ptr) = c.host_buffer(bytes as u64, vk::BufferUsageFlags::TRANSFER_DST).expect("host buffer");
            unsafe {
                let region = vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: copy, mip_level: 0, base_array_layer: layer, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
                };
                c.device.cmd_copy_image_to_buffer(self.cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
                let to_host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                c.device.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[to_host], &[], &[]);
                c.device.end_command_buffer(self.cmd).expect("end");
                c.device.reset_fences(&[self.fence]).expect("reset fence");
                c.submit(self.cmd, &[], &[], self.fence).expect("submit");
                c.device.wait_for_fences(&[self.fence], true, 60_000_000_000).expect("fence");
                c.device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()).expect("reset pool");
                self.begin();
                let mut out = vec![0u8; bytes];
                std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), bytes);
                c.device.unmap_memory(mem);
                c.device.destroy_buffer(buf, None);
                c.device.free_memory(mem, None);
                out
            }
        }
    }

    impl Recorder for Rec {
        fn cmd(&mut self) -> vk::CommandBuffer {
            self.handed += 1;
            self.events.push(Ev::Cmd(self.handed));
            for (&image, &layout) in &self.layouts {
                self.layout_at.push((self.handed, image, layout));
            }
            self.cmd
        }
        fn buffer_use(&mut self, _b: BufRef, _u: Use) {}
        fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
            self.events.push(Ev::Use(image.as_raw(), format!("{u:?}")));
            let new = match u {
                Use::Read => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                Use::Write | Use::Indirect => vk::ImageLayout::GENERAL,
                Use::Color => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                Use::Depth { .. } | Use::DepthSplit { .. } => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                Use::TransferSrc => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                Use::TransferDst => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            };
            let old = self.layouts.insert(image, new).unwrap_or(vk::ImageLayout::UNDEFINED);
            let b = vk::ImageMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS });
            unsafe { ctx().device.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]) };
        }
        fn cp_write(&mut self, _dst: BufRef, _words: &[u32]) -> Result<(), &'static str> {
            Err("no_device")
        }
        fn cp_copy(&mut self, _src: BufRef, _dst: BufRef) -> Result<(), &'static str> {
            Err("no_device")
        }
        fn cp_fill(&mut self, _dst: BufRef, _value: u32) -> Result<(), &'static str> {
            Err("no_device")
        }
        fn read_back(&mut self, _src: BufRef, _out: &mut [u8]) -> Result<(), &'static str> {
            Err("no_device")
        }
    }

    impl Drop for Rec {
        fn drop(&mut self) {
            let c = ctx();
            unsafe {
                c.wait_idle();
                c.device.destroy_fence(self.fence, None);
                c.device.destroy_command_pool(self.pool, None);
            }
        }
    }

    /// The device, or why not (a machine with none skips these tests).
    fn device() -> Option<crate::mem::test_state::GroupGuard> {
        let guard = crate::mem::test_state::DEVICE.lock();
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("fast-clear order test skipped: no Vulkan device ({e})");
            return None;
        }
        Some(guard)
    }

    const DEPTH_BASE: u64 = 0x1102_5900_00;
    const DEPTH_HTILE: u64 = 0x1102_7900_00;
    const STENCIL_BASE: u64 = 0x1102_6900_00;
    const COLOR_BASE: u64 = 0x1103_1000_00;
    const COLOR_DCC: u64 = 0x1103_2000_00;
    const SIDE: u32 = 256;

    fn depthslice_stencil_regs(htile: bool, stencil_disabled: bool, sw_mode: u32) -> Regs {
        let mut r = Regs::new();
        set(&mut r, 0x2801C, ((SIDE - 1) << 16) | (SIDE - 1));
        set(&mut r, 0x28040, 3 | (24 << 4) | (u32::from(htile) << 29));
        set(&mut r, 0x28044, 1 | (sw_mode << 4) | (u32::from(stencil_disabled) << 29));
        set(&mut r, 0x28ABC, 1 << 18);
        for (lo, hi, base) in [(0x28048, 0x28068, DEPTH_BASE), (0x2804C, 0x2806C, STENCIL_BASE), (0x28014, 0x28078, DEPTH_HTILE)] {
            set(&mut r, lo, (base >> 8) as u32);
            set(&mut r, hi, (base >> 40) as u32);
        }
        r
    }

    #[test]
    fn depthslice_stencil_fresh_bind_propagates_layout_errors_before_recording() {
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let mut holes = HoleList::default();
        let mut rec = NoteRecorder::default();
        let mut images = NativeImages::new();
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let mut refused = Vec::new();
        // Keep stencil beyond the padded depth extent at every sample count.
        // This sweep isolates the stencil's own layout refusal.
        const TEST_STENCIL_BASE: u64 = DEPTH_BASE + 0x1000_0000;
        for log_samples in 0..4 {
            for sw_mode in 0..32 {
                let mut regs = depthslice_stencil_regs(false, false, sw_mode);
                set(&mut regs, 0x28040, 3 | (24 << 4) | (log_samples << 2));
                set(&mut regs, 0x2804C, (TEST_STENCIL_BASE >> 8) as u32);
                set(&mut regs, 0x2806C, (TEST_STENCIL_BASE >> 40) as u32);
                let t = depth_target_spec(&regs).unwrap();
                if let Err(why) = stencil_bytes(&t, ctx_reg(&regs, 0x28044), TEST_STENCIL_BASE) {
                    assert_eq!(images.depth_target(&mut io, &regs), Err(why), "mode {sw_mode}, samples {}", t.samples);
                    refused.push(why);
                }
            }
        }
        assert!(refused.contains(&"detile_msaa_unmodeled"));
        assert!(images.active.surfaces.is_empty());
        assert!(rec.0.is_empty());
    }

    struct StencilSave {
        inner: OneRun,
        records: Vec<(SavedTexels, SavedPlaneLayouts)>,
    }

    impl StencilSave {
        fn with_layouts(layouts: impl IntoIterator<Item = Option<SavedStencilLayout>>) -> Self {
            let record = SavedTexels {
                base: STENCIL_BASE,
                vkformat: vk::Format::R8_UINT.as_raw(),
                width: SIDE,
                height: SIDE,
                layers: 1,
                depth: 1,
                levels: 1,
                data: (0..SIDE * SIDE).map(|i| i.wrapping_mul(7) as u8).collect(),
            };
            Self {
                inner: OneRun { base: 0, bytes: Vec::new(), save_holes: vec![(GuestRange { base: STENCIL_BASE, len: 1 }, "target_stencil".into())] },
                records: layouts.into_iter().map(|stencil| (record.clone(), SavedPlaneLayouts { stencil, ..Default::default() })).collect(),
            }
        }
    }

    impl Arena for StencilSave {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> { self.inner.locate(r) }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> { self.inner.read(r, out) }
        fn save_hole(&self, r: GuestRange) -> Option<&str> { self.inner.save_hole(r) }
        fn gpu_plane_records<'a>(&'a self, base: u64, visit: &mut dyn FnMut(&'a SavedTexels, SavedPlaneLayouts)) {
            for (record, proof) in self.records.iter().filter(|(t, _)| t.base == base) {
                visit(record, *proof);
            }
        }
    }

    fn captured_stencil(htile: bool, sw_mode: u32) -> SavedStencilLayout {
        SavedStencilLayout {
            sw_mode,
            bytes: u64::from(SIDE * SIDE),
            htile: htile.then(|| SavedStencilHtile {
                base: DEPTH_HTILE,
                bytes: metaclear::htile_size(SIDE, SIDE, 1, 24, true).unwrap(),
                depth_sw_mode: 24,
                pipe_aligned: true,
            }),
        }
    }

    #[test]
    fn depthslice_stencil_fresh_bind_rejects_wrong_or_missing_save_layout_before_recording() {
        let plain = captured_stencil(false, 24);
        let tiled = captured_stencil(true, 24);
        let h = tiled.htile.unwrap();
        let layout = name::TARGET_STENCIL_LAYOUT_CHANGED;
        let storage = name::TARGET_STENCIL_STORAGE_CHANGED;
        let missing = name::SAVED_STENCIL_PRODUCER_UNIDENTIFIED;
        let cases = [
            (false, None, missing),
            (true, None, missing),
            (false, Some(tiled), storage),
            (true, Some(plain), storage),
            (false, Some(SavedStencilLayout { sw_mode: 27, ..plain }), layout),
            (false, Some(SavedStencilLayout { bytes: plain.bytes * 2, ..plain }), layout),
            (true, Some(SavedStencilLayout { htile: Some(SavedStencilHtile { base: h.base + 256, ..h }), ..tiled }), storage),
            (true, Some(SavedStencilLayout { htile: Some(SavedStencilHtile { pipe_aligned: false, ..h }), ..tiled }), storage),
            (true, Some(SavedStencilLayout { htile: Some(SavedStencilHtile { bytes: h.bytes + 256, ..h }), ..tiled }), layout),
            (true, Some(SavedStencilLayout { htile: Some(SavedStencilHtile { depth_sw_mode: 27, ..h }), ..tiled }), layout),
        ];
        for (htile, captured, why) in cases {
            let regs = depthslice_stencil_regs(htile, false, 24);
            let arena = StencilSave::with_layouts([captured]);
            let mut rec = NoteRecorder::default();
            let mut holes = HoleList::default();
            let mut images = NativeImages::new();
            assert_eq!(images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &regs), Err(why), "captured {captured:?}");
            assert!(images.active.surfaces.is_empty());
            assert!(rec.0.is_empty());
        }
    }

    #[test]
    fn depthslice_stencil_fresh_bind_uploads_matching_saved_texels() {
        let Some(_device) = device() else { return };
        for (htile, disabled, sw_mode) in [(false, false, 24), (true, true, 27), (true, false, 24), (true, false, 27)] {
            let regs = depthslice_stencil_regs(htile, disabled, sw_mode);
            let arena = StencilSave::with_layouts([None, Some(captured_stencil(htile && !disabled, sw_mode))]);
            let mut rec = Rec::new();
            let mut holes = HoleList::default();
            let mut images = NativeImages::new();
            let surface = images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &regs).unwrap();
            assert!(!images.active.surfaces[&DEPTH_BASE].stencil_hole);
            assert_eq!(rec.read(surface.image, surface.aspect, vk::ImageAspectFlags::STENCIL, 0, (SIDE, SIDE), (SIDE * SIDE) as usize), arena.records[1].0.data);
        }
    }

    #[test]
    fn depthslice6_saved_consumer_uploads_depth_and_stencil_and_counts_only_used_records() {
        let Some(_device) = device() else { return };
        for (htile, disabled, sw_mode) in [(false, false, 24), (true, true, 27), (true, false, 24), (true, false, 27)] {
            let regs = depthslice_stencil_regs(htile, disabled, sw_mode);
            let mut arena = StencilSave::with_layouts([None]);
            let legacy = SavedPlaneLayouts { allow_consumer_layout: true, ..Default::default() };
            arena.records[0].1 = legacy;
            let depth = SavedTexels {
                base: DEPTH_BASE, vkformat: vk::Format::R32_SFLOAT.as_raw(),
                data: 0.625f32.to_le_bytes().repeat((SIDE * SIDE) as usize), ..arena.records[0].0.clone()
            };
            arena.records.push((depth.clone(), legacy));
            let unconsumed = COLOR_BASE;
            arena.records.push((SavedTexels { base: unconsumed, ..depth }, legacy));

            let mut rec = Rec::new();
            let mut holes = HoleList::default();
            let mut images = NativeImages::<ImageCensusOnly>::with_diagnostics();
            let surface = images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &regs).unwrap();
            assert!(!images.active.surfaces.contains_key(&unconsumed));
            assert!(images.depth_start_holes(DEPTH_BASE, (0, 1), false).is_empty());
            assert!(images.depth_start_holes(DEPTH_BASE, (0, 1), true).is_empty());
            assert!(images.census_names().contains(&(name::SAVED_LAYOUT_FROM_CONSUMER, 2)));
            for (aspect, record) in [(vk::ImageAspectFlags::STENCIL, &arena.records[0].0), (vk::ImageAspectFlags::DEPTH, &arena.records[1].0)] {
                let got = rec.read(surface.image, surface.aspect, aspect, 0, (SIDE, SIDE), record.data.len());
                assert_eq!(got, record.data);
            }
        }
    }

    #[test]
    fn depthslice_stencil_growth_keeps_the_proven_prefix_and_refuses_a_new_base() {
        let Some(_device) = device() else { return };
        for htile in [false, true] {
            let first = depthslice_stencil_regs(htile, false, 24);
            let mut grow = depthslice_stencil_regs(htile, false, 24);
            set(&mut grow, 0x28008, 1 << 13);
            let mut moved = depthslice_stencil_regs(htile, false, 24);
            set(&mut moved, 0x2804C, ((STENCIL_BASE + 0x40000) >> 8) as u32);
            let arena = StencilSave::with_layouts([Some(captured_stencil(htile, 24))]);
            let mut rec = Rec::new();
            let mut holes = HoleList::default();
            let mut images = NativeImages::new();
            let small = images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &first).unwrap();
            let before = rec.events.len();
            assert_eq!(images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &moved), Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
            assert_eq!(rec.events.len(), before);
            images.contents.ledger.cmd = 1;
            let large = images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &grow).unwrap();
            assert_ne!(small.image, large.image);
            assert_eq!(images.active.surfaces[&DEPTH_BASE].stencil, Some((STENCIL_BASE, 2 * u64::from(SIDE * SIDE))));
            let narrowed = images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &first).unwrap();
            assert_eq!(narrowed.image, large.image);
            assert_eq!(images.active.surfaces[&DEPTH_BASE].stencil, Some((STENCIL_BASE, 2 * u64::from(SIDE * SIDE))));
            assert_eq!(rec.read(large.image, large.aspect, vk::ImageAspectFlags::STENCIL, 0, (SIDE, SIDE), (SIDE * SIDE) as usize), arena.records[0].0.data);
        }
    }

    #[test]
    fn depthslice_stencil_storage_change_refuses_before_recording() {
        let Some(_device) = device() else { return };
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let mut holes = HoleList::default();
        // Either enable bit can switch stencil backing. Test both directions through the native bind.
        for (before, after) in [((false, false), (true, false)), ((true, false), (false, false)), ((true, true), (true, false)), ((true, false), (true, true))] {
            let mut rec = Rec::new();
            let mut images = NativeImages::new();
            let old = depthslice_stencil_regs(before.0, before.1, 24);
            let new = depthslice_stencil_regs(after.0, after.1, 24);
            let first = images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &old).unwrap();
            assert!(images.depth_planned(&old));
            assert!(!images.depth_planned(&new));
            let recorded = rec.events.len();
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            assert_eq!(images.depth_target(&mut io, &new), Err(name::TARGET_STENCIL_STORAGE_CHANGED));
            assert_eq!(images.active.surfaces[&DEPTH_BASE].stencil_tiled, before.0 && !before.1);
            assert_eq!(images.depth_target(&mut io, &old), Ok(first));
            assert_eq!(rec.events.len(), recorded);
        }
    }

    #[test]
    fn depthslice_stencil_swizzle_change_does_not_reuse_equal_byte_ranges() {
        // AMD AddrLib modes 24 and 27 (64KB_Z_X and 64KB_R_X) have different address patterns.
        let old = depthslice_stencil_regs(false, false, 24);
        let new = depthslice_stencil_regs(false, false, 27);
        let range = |r: &Regs| stencil_bytes(&depth_target_spec(r).unwrap(), ctx_reg(r, 0x28044), STENCIL_BASE).unwrap();
        let plane = range(&new);
        assert_eq!(range(&old), plane);
        let Some(_device) = device() else { return };
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let mut rec = Rec::new();
        let mut holes = HoleList::default();
        let mut images = NativeImages::new();
        images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &old).unwrap();
        let recorded = rec.events.len();
        assert_eq!(images.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &new), Err(name::TARGET_STENCIL_LAYOUT_CHANGED));
        assert_eq!(rec.events.len(), recorded);
        assert_eq!(images.active.surfaces[&DEPTH_BASE].stencil_sw_mode, 24);

        let mut fresh = NativeImages::new();
        fresh.depth_target(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &new).unwrap();
        let e = &fresh.active.surfaces[&DEPTH_BASE];
        assert_eq!((e.stencil, e.stencil_sw_mode), (Some((plane.base, plane.len)), 27));
    }

    fn depth_spec(format: vk::Format, layers: u32, slice: u32, slice_count: u32) -> TargetSpec {
        TargetSpec {
            base: DEPTH_BASE, format, width: SIDE, height: SIDE, layers, slice, slice_count, sw_mode: 24, compressed: true,
            stencil: vkformat::image_aspects(format).contains(vk::ImageAspectFlags::STENCIL), stencil_base: STENCIL_BASE, stencil_tiled: false, stencil_sw_mode: 24, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact,
        }
    }

    fn color_spec() -> TargetSpec {
        TargetSpec { base: COLOR_BASE, format: vk::Format::R8G8B8A8_UNORM, width: 64, height: 64, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact }
    }

    fn htile_bind_of(t: &TargetSpec, depth: f32, stencil: u32, tile_stencil_disabled: bool) -> MetaBind {
        MetaBind {
            base: DEPTH_HTILE,
            size: metaclear::htile_size(t.width, t.height, t.layers, t.sw_mode, true),
            pipe_aligned: true,
            kind: MetaKind::Htile { depth_bits: depth.to_bits(), stencil_clear: stencil, tile_stencil_disabled },
        }
    }

    fn depthfix_tsharp(base: u64, side: u32, format: u32, swizzle: u32) -> [u32; 8] {
        let components = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        [
            (base >> 8) as u32, (base >> 40) as u32 | (format << 20) | (((side - 1) & 3) << 30),
            ((side - 1) >> 2) | ((side - 1) << 14) | (1 << 31), components | (swizzle << 20) | (9 << 28),
            0, 0, 0, 0,
        ]
    }

    pub(in crate::gpu::native_frame) fn with_depthfix_clear(test: impl FnOnce(&mut NativeImages, [u32; 8], Surface)) {
        let Some(_device) = device() else { return };
        let t = depth_spec(vk::Format::D32_SFLOAT, 1, 0, 1);
        let meta = htile_bind_of(&t, 0.25, 0, true);
        let mut r = bind(t, Made::Depth, &[(meta.base, meta.size.unwrap(), metaclear::htile_word(0.25, false))], Some(meta));
        let surface = r.surface.unwrap();
        assert!(all_f32(&depth_plane(&mut r, vk::ImageAspectFlags::DEPTH, 0, 4), 0.25));
        test(&mut r.im, depthfix_tsharp(t.base, t.width, 22, t.sw_mode), surface);
    }

    #[test]
    fn msaa_htile_needs_full_coverage_of_the_bound_slice_and_proves_each_aspect() {
        for samples in [2, 4, 8] {
            let t = TargetSpec { samples, stencil: true, ..depth_spec(vk::Format::D32_SFLOAT_S8_UINT, 4, 2, 1) };
            let depth_only = htile_bind_of(&t, 0.375, 0x5a, true);
            let both = htile_bind_of(&t, 0.375, 0x5a, false);
            let bytes = depth_only.size.unwrap() / u64::from(t.layers);
            let start = depth_only.base + 2 * bytes;
            let mut pending = metaclear::Pending::default();
            let word = metaclear::htile_word(0.375, false);
            pending.add(start, start + bytes / 2, word);
            assert!(depth_only.depth_clear(&pending, &t, t.layers).is_none());
            pending.add(start + bytes / 2, start + bytes, word);
            let (_, layers, value) = depth_only.depth_clear(&pending, &t, t.layers).unwrap();
            assert_eq!(layers, (2, 1));
            assert_eq!(value, metaclear::DepthClear { depth: 0.375, stencil: None });
            assert_eq!(depth_only.depth_clear(&pending, &t, t.layers + 1).unwrap().1, layers);
            assert!(depth_only.depth_clear(&pending, &t, t.layers - 1).is_none());
            assert!(both.depth_clear(&pending, &t, t.layers).is_none());
            let stencil_word = metaclear::htile_word(0.375, true);
            pending.add(start, start + bytes, stencil_word);
            assert_eq!(both.depth_clear(&pending, &t, t.layers).unwrap().2, metaclear::DepthClear { depth: 0.375, stencil: Some(0x5a) });
            assert_eq!(pending.len(), 1, "preflight leaves the pending fill for the recorder");
        }
    }

    fn dcc_bind_of(comp_swap: u32, words: [u32; 2], shared: bool) -> MetaBind {
        MetaBind { base: COLOR_DCC, size: Ok(0x1000), pipe_aligned: true, kind: MetaKind::Dcc { comp_swap, words, shared } }
    }

    /// One bind: the fills (range, word) are recorded the way the store's `meta_filled` records a proven fill, then the target binds
    /// with `meta`, then `draw` records the first draw. `events_at_bind` is how many events the bind added.
    struct Run {
        t: TargetSpec,
        made: Made,
        im: NativeImages,
        rec: Rec,
        surface: Result<Surface, &'static str>,
        before_bind: usize,
        after_bind: usize,
        draw: u32,
    }

    /// A guest run over every fill (range, word): the bytes the game's fill wrote, each fill's word repeated over its range, later fills over earlier.
    fn fill_arena(fills: &[(u64, u64, u32)]) -> OneRun {
        let Some((lo, hi)) = fills.iter().map(|&(base, len, _)| (base, base + len)).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1))) else {
            return OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        };
        let mut bytes = vec![0u8; (hi - lo) as usize];
        for &(base, len, word) in fills {
            for (i, byte) in bytes[(base - lo) as usize..(base - lo + len) as usize].iter_mut().enumerate() {
                *byte = word.to_le_bytes()[i % 4];
            }
        }
        OneRun { base: lo, bytes, save_holes: Vec::new() }
    }

    fn bind(mut t: TargetSpec, made: Made, fills: &[(u64, u64, u32)], meta: Option<MetaBind>) -> Run {
        if made == Made::Depth {
            t.compressed = meta.is_some();
            t.stencil_tiled = t.stencil && meta.as_ref().and_then(MetaBind::htile_layout).is_some_and(|h| !h.stencil_disabled);
        }
        let stencil = t.stencil.then(|| stencil_bytes(&t, t.stencil_sw_mode << 4, t.stencil_base).unwrap());
        // A colour DCC fill is a clear ordered after the game's own fill: the bind places the fill's bytes in the arena
        // (`target_fill_placement`), so the arena holds them (the fill word over its range). A depth fill is never placed.
        let arena = if made == Made::Color { fill_arena(fills) } else { OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() } };
        let mut holes = HoleList::default();
        let mut rec = Rec::new();
        let mut im = NativeImages::new();
        for &(base, len, word) in fills {
            ImageStore::meta_filled(&mut im, GuestRange { base, len }, word);
        }
        let before_bind = rec.events.len();
        let surface = {
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            im.target(&mut io, t, made, meta, stencil)
        };
        let after_bind = rec.events.len();
        let draw = rec.draw();
        Run { t, made, im, rec, surface, before_bind, after_bind, draw }
    }

    impl Run {
        fn image(&self) -> vk::Image {
            self.surface.as_ref().unwrap_or_else(|e| panic!("the bind refused: {e}")).image
        }

        fn cleared_lines(&self) -> Vec<&String> {
            self.im.frame_census.fill_lines.iter().filter(|l| l.contains(" cleared to ")).collect()
        }

        /// The events of the bind that are the clear: the `TransferDst` use of the image and the `cmd()` after it.
        fn clear_index(&self) -> u32 {
            let image = self.image().as_raw();
            let at = self.rec.events[self.before_bind..self.after_bind].iter().rposition(|e| matches!(e, Ev::Use(i, u) if *i == image && u == "TransferDst")).expect("the bind recorded a TransferDst use of the target image");
            match self.rec.events[self.before_bind + at + 1] {
                Ev::Cmd(n) => n,
                ref other => panic!("the use is followed by {other:?}, not a command"),
            }
        }

        /// The clear is recorded before the first draw, outside a rendering instance, in the layout a clear needs.
        fn assert_clear_before_the_first_draw(&self) {
            let image = self.image();
            let clear = self.clear_index();
            assert!(clear < self.draw, "the clear is command {clear}, the first draw command {}", self.draw);
            let first_draw = self.rec.events.iter().position(|e| matches!(e, Ev::Draw(_))).expect("a draw");
            let clear_at = self.rec.events.iter().position(|e| *e == Ev::Cmd(clear)).expect("the clear's command");
            assert!(clear_at < first_draw, "no draw is recorded before the clear");
            // The plain bind (no metadata) makes the image and records its own first contents; the clear is the one use more.
            let plain = bind(self.t, self.made, &[], None);
            assert_eq!(self.rec.dst_uses(), plain.rec.dst_uses() + 1, "one clear: one transfer-destination use more than the plain bind\nclear bind: {:?}\nplain bind: {:?}", self.rec.events, plain.rec.events);
            assert_eq!(self.rec.events.len(), plain.rec.events.len() + 2, "the clear is a use and a command, nothing else\nclear bind: {:?}\nplain bind: {:?}", self.rec.events, plain.rec.events);
            // Vulkan: a clear command takes the layout the image is in, TRANSFER_DST_OPTIMAL here (the recorder made it so with the use).
            assert!(self.rec.layout_at.iter().any(|&(n, i, l)| n == clear && i == image && l == vk::ImageLayout::TRANSFER_DST_OPTIMAL), "the clear's command sees the image in TRANSFER_DST_OPTIMAL");
            // The recorder never began a rendering instance: nothing but `cmd()` handouts and uses were asked of it.
            assert_eq!(self.cleared_lines().len(), 1, "one clear line in the frame's text: {:?}", self.im.frame_census.fill_lines);
        }
    }

    fn depth_plane(r: &mut Run, aspect: vk::ImageAspectFlags, layer: u32, texel: usize) -> Vec<u8> {
        let image = r.image();
        let barrier = r.im.active.surfaces[&DEPTH_BASE].aspect;
        r.rec.read(image, barrier, aspect, layer, (SIDE, SIDE), (SIDE * SIDE) as usize * texel)
    }

    fn all_f32(bytes: &[u8], v: f32) -> bool {
        bytes.chunks_exact(4).all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) == v)
    }

    /// Every form of the HTILE fast clear (HTILE without stencil results: D32 and D16; with stencil results: D32 with S8; the
    /// whole image and the slices of an array): the clear is recorded at the bind, before the first draw, and its value is the
    /// fill's.
    #[test]
    fn an_htile_fill_is_a_clear_recorded_at_the_bind_before_the_first_draw() {
        let Some(_g) = device() else { return };
        let f = metaclear::htile_word;
        let whole = |t: &TargetSpec| metaclear::htile_size(t.width, t.height, t.layers, t.sw_mode, true).unwrap();
        // The title's own fill: word 0 with a depth clear of 0, the HTILE without stencil results, D32.
        let t = depth_spec(vk::Format::D32_SFLOAT, 1, 0, 1);
        let mut r = bind(t, Made::Depth, &[(DEPTH_HTILE, whole(&t), 0)], Some(htile_bind_of(&t, 0.0, 0, true)));
        r.assert_clear_before_the_first_draw();
        assert!(r.cleared_lines()[0].contains("meta fill #0 htile") && r.cleared_lines()[0].contains("word 0x00000000") && r.cleared_lines()[0].contains("cleared to depth 0 stencil None"), "{:?}", r.im.frame_census.fill_lines);
        assert!(all_f32(&depth_plane(&mut r, vk::ImageAspectFlags::DEPTH, 0, 4), 0.0));
        // Another depth than the one the image started with, so the readback shows the clear and not a zero image.
        let mut r = bind(t, Made::Depth, &[(DEPTH_HTILE, whole(&t), f(0.5, false))], Some(htile_bind_of(&t, 0.5, 0, true)));
        r.assert_clear_before_the_first_draw();
        assert!(all_f32(&depth_plane(&mut r, vk::ImageAspectFlags::DEPTH, 0, 4), 0.5));
        let mut r = bind(t, Made::Depth, &[(DEPTH_HTILE, whole(&t), f(1.0, false))], Some(htile_bind_of(&t, 1.0, 0, true)));
        r.assert_clear_before_the_first_draw();
        assert!(all_f32(&depth_plane(&mut r, vk::ImageAspectFlags::DEPTH, 0, 4), 1.0));
        // D16: 1.0 is exact in 16 bits.
        let t16 = depth_spec(vk::Format::D16_UNORM, 1, 0, 1);
        let mut r = bind(t16, Made::Depth, &[(DEPTH_HTILE, whole(&t16), f(1.0, false))], Some(htile_bind_of(&t16, 1.0, 0, true)));
        r.assert_clear_before_the_first_draw();
        assert!(depth_plane(&mut r, vk::ImageAspectFlags::DEPTH, 0, 2).chunks_exact(2).all(|c| c == [0xFF, 0xFF]));
        // The HTILE with stencil results: the stencil plane is cleared with DB_STENCIL_CLEAR too.
        let ts = depth_spec(vk::Format::D32_SFLOAT_S8_UINT, 1, 0, 1);
        let mut r = bind(ts, Made::Depth, &[(DEPTH_HTILE, whole(&ts), f(0.5, true))], Some(htile_bind_of(&ts, 0.5, 0x15A, false)));
        r.assert_clear_before_the_first_draw();
        assert!(r.cleared_lines()[0].contains("depth 0.5 stencil Some(90)"), "{:?}", r.im.frame_census.fill_lines);
        assert!(all_f32(&depth_plane(&mut r, vk::ImageAspectFlags::DEPTH, 0, 4), 0.5));
        assert!(depth_plane(&mut r, vk::ImageAspectFlags::STENCIL, 0, 1).iter().all(|&b| b == 0x5A), "DB_STENCIL_CLEAR is its low 8 bits");
        // A target bound to one slice of an array takes the fill of that slice's HTILE run, and clears that slice.
        let ta = depth_spec(vk::Format::D32_SFLOAT, 2, 1, 1);
        let per = whole(&ta) / 2;
        let mut r = bind(ta, Made::Depth, &[(DEPTH_HTILE + per, per, f(0.5, false))], Some(htile_bind_of(&ta, 0.5, 0, true)));
        r.assert_clear_before_the_first_draw();
        assert!(r.cleared_lines()[0].contains("(slices 1..2)"), "{:?}", r.im.frame_census.fill_lines);
        assert!(all_f32(&depth_plane(&mut r, vk::ImageAspectFlags::DEPTH, 1, 4), 0.5));
    }

    /// Every DCC clear code (the fill byte of the DCC memory): zero, alpha one, colour one, all ones, and the colour in
    /// CB_COLORn_CLEAR_WORD0/1: the clear is recorded at the bind before the first draw, and its colour is the code's.
    #[test]
    fn a_dcc_fill_is_a_clear_recorded_at_the_bind_before_the_first_draw() {
        let Some(_g) = device() else { return };
        let t = color_spec();
        let cases: [(u32, [u32; 2], [u8; 4]); 4] = [
            (0x0000_0000, [0, 0], [0, 0, 0, 0]),
            (0x4040_4040, [0, 0], [0, 0, 0, 255]),
            (0x8080_8080, [0, 0], [255, 255, 255, 0]),
            (0xC0C0_C0C0, [0, 0], [255, 255, 255, 255]),
        ];
        for (word, words, texel) in cases {
            let mut r = bind(t, Made::Color, &[(COLOR_DCC, 0x1000, word)], Some(dcc_bind_of(0, words, false)));
            r.assert_clear_before_the_first_draw();
            let image = r.image();
            let got = r.rec.read(image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, 0, (64, 64), 64 * 64 * 4);
            assert!(got.chunks_exact(4).all(|c| c == texel), "fill word {word:#010x}: texel {:?}, wanted {texel:?}", &got[..4]);
        }
    }

    /// The fifth DCC code, the colour in CB_COLORn_CLEAR_WORD0/1 (0x20): a bind that holds no registers (this one carries only the words of its
    /// `MetaBind`) cannot prove them (`proven_clear_words` reads them only where the registers are proven), so the fill is no clear. The bind
    /// names why in the frame's text, makes up no colour, and records nothing beyond the image's own first contents. The live bind proves the words
    /// from the registers (`plan_color_clear`).
    #[test]
    fn a_dcc_register_fill_without_proven_registers_is_named_and_makes_up_no_clear() {
        let Some(_g) = device() else { return };
        let t = color_spec();
        let r = bind(t, Made::Color, &[(COLOR_DCC, 0x1000, 0x2020_2020)], Some(dcc_bind_of(0, [0x7F80_00FF, 0], false)));
        r.image();
        let plain = bind(t, Made::Color, &[], None);
        assert_eq!(r.rec.events.len(), plain.rec.events.len(), "no clear is recorded: {:?}", r.rec.events);
        assert!(r.cleared_lines().is_empty(), "{:?}", r.im.frame_census.fill_lines);
        assert!(r.im.frame_census.fill_lines.iter().any(|l| l.contains(metaclear::name::CLEAR_WORD_UNPROVEN)), "{:?}", r.im.frame_census.fill_lines);
    }

    /// A fill the next fill replaced gives one clear, with the second fill's value: the pending table keeps one fill per range, and
    /// the bind records one clear for it.
    #[test]
    fn a_fill_replaced_by_the_next_fill_gives_one_clear_of_the_next_value() {
        let Some(_g) = device() else { return };
        let f = metaclear::htile_word;
        let t = depth_spec(vk::Format::D32_SFLOAT, 1, 0, 1);
        let size = metaclear::htile_size(t.width, t.height, t.layers, t.sw_mode, true).unwrap();
        let mut r = bind(t, Made::Depth, &[(DEPTH_HTILE, size, f(1.0, false)), (DEPTH_HTILE, size, f(0.5, false))], Some(htile_bind_of(&t, 0.5, 0, true)));
        r.assert_clear_before_the_first_draw();
        assert!(r.cleared_lines()[0].starts_with("meta fill #1 htile"), "the second fill's number: {:?}", r.im.frame_census.fill_lines);
        assert!(all_f32(&depth_plane(&mut r, vk::ImageAspectFlags::DEPTH, 0, 4), 0.5));
        // The first fill alone would not have cleared to 0.5 (it is the word of 1.0 against a depth clear of 0.5): replaced, it is gone.
        let r = bind(t, Made::Depth, &[(DEPTH_HTILE, size, f(0.5, false)), (DEPTH_HTILE, size, f(1.0, false))], Some(htile_bind_of(&t, 0.5, 0, true)));
        assert_eq!(r.rec.dst_uses(), bind(t, Made::Depth, &[], None).rec.dst_uses(), "the replacing fill is not the clear word of the register: no clear");
        assert!(r.im.frame_census.fill_lines.iter().any(|l| l.contains("meta fill #1") && l.contains("not cleared (target_htile)")), "{:?}", r.im.frame_census.fill_lines);
    }

    /// Must change nothing: a bind with no pending fill, a bind whose metadata is not the fill's, a second bind of metadata a target
    /// already took, and every fill that is no clear (a word that is not the clear word, a partial fill, a DCC code that is no
    /// colour, a shared DCC, a swap whose alpha is not proven) records the same commands as a bind with no metadata at all.
    #[test]
    fn a_bind_with_no_clear_to_take_records_nothing_the_plain_bind_does_not() {
        let Some(_g) = device() else { return };
        let f = metaclear::htile_word;
        let td = depth_spec(vk::Format::D32_SFLOAT, 1, 0, 1);
        let size = metaclear::htile_size(td.width, td.height, td.layers, td.sw_mode, true).unwrap();
        let tc = color_spec();
        let plain_depth = bind(td, Made::Depth, &[], None).rec.shape();
        let plain_color = bind(tc, Made::Color, &[], None).rec.shape();
        let plain_dst = bind(td, Made::Depth, &[], None).rec.dst_uses();
        let plain_dst_c = bind(tc, Made::Color, &[], None).rec.dst_uses();
        let none_cleared = |r: &Run, what: &str| {
            let plain_dst = if r.made == Made::Color { plain_dst_c } else { plain_dst };
            assert_eq!(r.rec.dst_uses(), plain_dst, "{what}: no clear recorded");
            assert!(r.cleared_lines().is_empty(), "{what}: {:?}", r.im.frame_census.fill_lines);
        };
        // No fill pending, metadata bound.
        let r = bind(td, Made::Depth, &[], Some(htile_bind_of(&td, 0.5, 0, true)));
        none_cleared(&r, "no fill pending");
        assert_eq!(r.rec.shape(), plain_depth);
        assert!(r.im.frame_census.fill_lines.is_empty());
        // A fill of other memory.
        let r = bind(td, Made::Depth, &[(DEPTH_HTILE + 0x10_0000, size, f(0.5, false))], Some(htile_bind_of(&td, 0.5, 0, true)));
        none_cleared(&r, "a fill elsewhere");
        assert_eq!(r.rec.shape(), plain_depth);
        // Fills that are no clear of the registers' value, or only part of the metadata.
        let refused: Vec<(&str, Run)> = vec![
            ("an uncompressed HTILE word", bind(td, Made::Depth, &[(DEPTH_HTILE, size, 0xFFFC_000F)], Some(htile_bind_of(&td, 0.0, 0, true)))),
            ("the word of another depth", bind(td, Made::Depth, &[(DEPTH_HTILE, size, f(1.0, false))], Some(htile_bind_of(&td, 0.5, 0, true)))),
            ("a partial fill", bind(td, Made::Depth, &[(DEPTH_HTILE, size / 2, f(0.5, false))], Some(htile_bind_of(&td, 0.5, 0, true)))),
            ("a depth clear out of range", bind(td, Made::Depth, &[(DEPTH_HTILE, size, 0)], Some(htile_bind_of(&td, 2.0, 0, true)))),
            ("the stencil layout on a depth-only format", bind(td, Made::Depth, &[(DEPTH_HTILE, size, f(0.5, true))], Some(htile_bind_of(&td, 0.5, 0, false)))),
        ];
        for (what, r) in &refused {
            none_cleared(r, what);
            assert_eq!(r.rec.shape(), plain_depth, "{what}");
            assert_eq!(r.im.frame_census.fill_lines.len(), 1, "{what}: one line of the frame's text: {:?}", r.im.frame_census.fill_lines);
            assert!(r.im.frame_census.fill_lines[0].contains("not cleared"), "{what}: {:?}", r.im.frame_census.fill_lines);
        }
        // DCC fills that are no colour: a byte that is no code, bytes that differ, "comp to single", "uncompressed", a shared block,
        // a "1" code whose alpha is not proven, a register clear of a swap that is not proven.
        let dcc: Vec<(&str, Run)> = vec![
            ("an unknown byte", bind(tc, Made::Color, &[(COLOR_DCC, 0x1000, 0x3333_3333)], Some(dcc_bind_of(0, [0, 0], false)))),
            ("bytes that differ", bind(tc, Made::Color, &[(COLOR_DCC, 0x1000, 0x0000_0040)], Some(dcc_bind_of(0, [0, 0], false)))),
            ("comp to single", bind(tc, Made::Color, &[(COLOR_DCC, 0x1000, 0x1010_1010)], Some(dcc_bind_of(0, [0, 0], false)))),
            ("uncompressed", bind(tc, Made::Color, &[(COLOR_DCC, 0x1000, 0xFFFF_FFFF)], Some(dcc_bind_of(0, [0, 0], false)))),
            ("a shared block", bind(tc, Made::Color, &[(COLOR_DCC, 0x1000, 0)], Some(dcc_bind_of(0, [0, 0], true)))),
            ("alpha not proven", bind(tc, Made::Color, &[(COLOR_DCC, 0x1000, 0x4040_4040)], Some(dcc_bind_of(1, [0, 0], false)))),
            ("register clear, swap not proven", bind(tc, Made::Color, &[(COLOR_DCC, 0x1000, 0x2020_2020)], Some(dcc_bind_of(1, [0xFF, 0], false)))),
            ("a partial fill", bind(tc, Made::Color, &[(COLOR_DCC, 0x800, 0)], Some(dcc_bind_of(0, [0, 0], false)))),
        ];
        for (what, r) in &dcc {
            none_cleared(r, what);
            assert_eq!(r.rec.shape(), plain_color, "{what}");
            assert_eq!(r.im.frame_census.fill_lines.len(), 1, "{what}: {:?}", r.im.frame_census.fill_lines);
            assert!(r.im.frame_census.fill_lines[0].contains("not cleared"), "{what}: {:?}", r.im.frame_census.fill_lines);
        }
        // A second bind of the metadata a target already took: the fill is gone, no second clear.
        let mut r = bind(td, Made::Depth, &[(DEPTH_HTILE, size, f(0.5, false))], Some(htile_bind_of(&td, 0.5, 0, true)));
        r.assert_clear_before_the_first_draw();
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let mut holes = HoleList::default();
        let seen = r.rec.events.len();
        let dst_before = r.rec.dst_uses();
        {
            let mut io = Io { arena: &arena, rec: &mut r.rec, holes: &mut holes };
            r.im.target(&mut io, td, Made::Depth, Some(htile_bind_of(&td, 0.5, 0, true)), None).expect("the second bind");
        }
        assert_eq!(r.rec.dst_uses(), dst_before, "a second bind records no clear: {:?}", &r.rec.events[seen..]);
        assert_eq!(r.cleared_lines().len(), 1);
    }

    /// The T# of a 64x64 RGBA8 DCC texture at `COLOR_BASE` whose metadata is the one 4 KiB block at `COLOR_DCC`.
    fn dcc_texture_words() -> [u32; 8] {
        let (w, h) = (64u32 - 1, 64u32 - 1);
        let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        [(COLOR_BASE >> 8) as u32, (56 << 20) | ((w & 3) << 30), (w >> 2) | (h << 14), dst | (27 << 20) | (9 << 28), 0, 0,
            DCC_ENABLE | DCC_PIPE_ALIGNED | ((((COLOR_DCC >> 8) & 0xff) as u32) << 24), (COLOR_DCC >> 16) as u32]
    }

    /// n18u4: the first bind of a DCC texture. With the game's own fill of its metadata seen, the image is made cleared to the fill's value
    /// (the fill is the texture's clear, spent by it) and the decision is named; a later bind of the held image changes nothing.
    #[test]
    fn n18u4_the_first_bind_of_a_dcc_texture_takes_the_games_fill_as_its_clear() {
        let Some(_g) = device() else { return };
        let words = dcc_texture_words();
        let spec = texture_spec(&words).unwrap();
        assert_eq!(texture_dcc_meta(&spec), Ok((COLOR_DCC, 0x1000)));
        let arena = fill_arena(&[(COLOR_DCC, 0x1000, 0xC0C0_C0C0)]);
        let (mut holes, mut rec, mut im) = (HoleList::default(), Rec::new(), NativeImages::new());
        ImageStore::meta_filled(&mut im, GuestRange { base: COLOR_DCC, len: 0x1000 }, 0xC0C0_C0C0);
        let first = im.texture_surface(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &words, false, ImageUses::default(), None, None)
            .unwrap_or_else(|why| panic!("the first bind refused: {why}"));
        let case = |im: &NativeImages| im.refills.meta_writes.starts.said.iter().copied().collect::<Vec<_>>();
        assert_eq!(case(&im), [(COLOR_BASE, "game_fill_taken")]);
        assert!(!im.active.surfaces[&COLOR_BASE].pending.iter().any(|n| n == name::TEXTURE_DCC), "no start hole: the fill is the clear");
        assert!(matches!(im.refills.meta.find(COLOR_DCC, COLOR_DCC + 0x1000), metaclear::Found::None), "the fill is spent by the clear");
        let texels = rec.read(first.image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, 0, (64, 64), 64 * 64 * 4);
        assert!(texels.iter().all(|&b| b == 0xFF), "code 0xC0 is every channel one: {:?}", &texels[..4]);
        // A later bind of the held image: no second decision, no second clear, the same image.
        let (dst, events) = (rec.dst_uses(), rec.events.len());
        let again = im.texture_surface(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &words, false, ImageUses::default(), None, None)
            .unwrap_or_else(|why| panic!("the later bind refused: {why}"));
        assert_eq!(again.image, first.image);
        assert_eq!(case(&im), [(COLOR_BASE, "game_fill_taken")]);
        assert_eq!((rec.dst_uses(), rec.events.len()), (dst, events), "a later bind records nothing");
    }

    /// n18u4: the same first bind with no fill of the game seen takes the named path: no clear is made up, the start hole `texture_dcc` stays,
    /// and the decision says so. Must change nothing: no fill is taken or spent.
    #[test]
    fn n18u4_the_first_bind_of_a_dcc_texture_with_no_game_fill_keeps_the_named_hole() {
        let Some(_g) = device() else { return };
        let words = dcc_texture_words();
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let (mut holes, mut rec, mut im) = (HoleList::default(), Rec::new(), NativeImages::new());
        let result = im.texture_surface(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &words, false, ImageUses::default(), None, None);
        assert!(im.active.surfaces.contains_key(&COLOR_BASE), "the image was made: {result:?}");
        // The hole is named to the command that made the image (`created_holes`, the hole sink), not left in `pending`.
        assert!(holes.0.iter().any(|h| h.name == name::TEXTURE_DCC), "the start hole stays: {:?} {result:?}", holes.0.iter().map(|h| &h.name).collect::<Vec<_>>());
        assert_eq!(im.refills.meta_writes.starts.said.iter().copied().collect::<Vec<_>>(), [(COLOR_BASE, "no_game_fill")]);
        assert!(im.refills.meta.is_empty());
    }

    /// The claims of a recorder with no receipt of the game's fill: the clear is the plain one of the game's value (`planes::dcc_clear_unrecorded`).
    struct NoProducer;

    impl crate::gpu::native_frame::resource::WriteClaims for NoProducer {
        fn operation(&self, _: crate::gpu::native_frame::compute::At, _: u32) -> Result<crate::gpu::native_frame::resource::Operation, &'static str> {
            Err("resource_clear_producer_missing")
        }
        fn declare(&mut self, _: crate::gpu::native_frame::resource::WriteDeclaration, _: &crate::gpu::native_frame::resource::BindingProof) -> Result<crate::gpu::native_frame::resource::Claim, &'static str> { unreachable!() }
        fn reserve(&mut self, _: crate::gpu::native_frame::resource::Claim, _: vk::CommandBuffer, _: &[crate::gpu::native_frame::resource::Backing]) -> Result<(), &'static str> { unreachable!() }
        fn carry(&mut self, _: crate::gpu::native_frame::resource::Claim, _: crate::gpu::native_frame::resource::Operation, _: &crate::gpu::native_frame::resource::BindingProof) -> Result<crate::gpu::native_frame::resource::Claim, &'static str> { unreachable!() }
        fn recorded(&mut self, _: crate::gpu::native_frame::resource::Claim, _: vk::CommandBuffer, _: &[crate::gpu::native_frame::resource::Store], _: &mut Vec<crate::gpu::native_frame::resource::RecordedWrite>) -> Result<(), &'static str> { unreachable!() }
        fn cancel(&mut self, _: crate::gpu::native_frame::resource::Claim) -> Result<(), &'static str> { unreachable!() }
        fn no_draw(&mut self, _: crate::gpu::native_frame::compute::At, _: crate::gpu::native_frame::resource::NoDraw) -> Result<(), &'static str> { unreachable!() }
    }

    /// The device recorder inside an initialization scope (what a live bind runs under): the lifetime opens and closes, the claims have no producer.
    struct Scoped {
        rec: Rec,
        claims: NoProducer,
    }

    impl Recorder for Scoped {
        fn cmd(&mut self) -> vk::CommandBuffer { self.rec.cmd() }
        fn buffer_use(&mut self, b: BufRef, u: Use) { self.rec.buffer_use(b, u) }
        fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) { self.rec.image_use(image, aspect, u) }
        fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str> { self.rec.cp_write(dst, words) }
        fn cp_copy(&mut self, src: BufRef, dst: BufRef) -> Result<(), &'static str> { self.rec.cp_copy(src, dst) }
        fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> { self.rec.cp_fill(dst, value) }
        fn read_back(&mut self, src: BufRef, out: &mut [u8]) -> Result<(), &'static str> { self.rec.read_back(src, out) }
        fn begin_texture_lifetime(&mut self, _: crate::gpu::native_frame::compute::At) -> Result<u32, &'static str> { Ok(0) }
        fn finish_texture_lifetime(&mut self, _: bool) -> Result<(), &'static str> { Ok(()) }
        fn write_claims(&mut self) -> Result<&mut dyn crate::gpu::native_frame::resource::WriteClaims, &'static str> { Ok(&mut self.claims) }
    }

    /// n18u4, the live case: every DCC texture bind of the live engine runs inside an initialization scope, so a game fill seen at the first bind is
    /// the clear recorded at once after the image is made. The image must not name `texture_dcc` to the command that makes it: the clear takes the
    /// hole before any read. Must change nothing: the same bind with no fill seen names the hole.
    #[test]
    fn n18u4_a_game_fill_cleared_in_an_initialization_scope_names_no_texture_dcc_hole() {
        use crate::gpu::native_frame::compute::At;
        let Some(_g) = device() else { return };
        let words = dcc_texture_words();
        let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
        let arena = fill_arena(&[(COLOR_DCC, 0x1000, 0xC0C0_C0C0)]);
        let (mut holes, mut rec, mut im) = (HoleList::default(), Scoped { rec: Rec::new(), claims: NoProducer }, NativeImages::new());
        im.initialization_at = Some(at);
        ImageStore::meta_filled(&mut im, GuestRange { base: COLOR_DCC, len: 0x1000 }, 0xC0C0_C0C0);
        let surface = im.texture_surface(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &words, false, ImageUses::default(), None, None)
            .unwrap_or_else(|why| panic!("the bind refused: {why}"));
        let named: Vec<_> = holes.0.iter().map(|h| h.name.clone()).collect();
        assert!(named.is_empty(), "the fill is the clear: no hole is named, got {named:?}");
        assert_eq!(im.refills.meta_writes.starts.said.iter().copied().collect::<Vec<_>>(), [(COLOR_BASE, "game_fill_taken_in_scope")]);
        let e = &im.active.surfaces[&COLOR_BASE];
        assert!(e.pending.is_empty() && e.deferred.is_empty() && !e.created_holes, "{:?} {:?}", e.pending, e.deferred);
        assert!(matches!(im.refills.meta.find(COLOR_DCC, COLOR_DCC + 0x1000), metaclear::Found::None), "the fill is spent by the clear");
        let texels = rec.rec.read(surface.image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, 0, (64, 64), 64 * 64 * 4);
        assert!(texels.iter().all(|&b| b == 0xFF), "code 0xC0 is every channel one: {:?}", &texels[..4]);
        // No fill seen, the same scope: the named path.
        let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
        let (mut holes, mut rec, mut im) = (HoleList::default(), Scoped { rec: Rec::new(), claims: NoProducer }, NativeImages::new());
        im.initialization_at = Some(at);
        let _ = im.texture_surface(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, &words, false, ImageUses::default(), None, None);
        assert!(holes.0.iter().any(|h| h.name == name::TEXTURE_DCC), "{:?}", holes.0.iter().map(|h| &h.name).collect::<Vec<_>>());
        assert_eq!(im.refills.meta_writes.starts.said.iter().copied().collect::<Vec<_>>(), [(COLOR_BASE, "no_game_fill")]);
    }

    mod range;
    mod depth_array;
    mod depth_cube;
}

/// covdesc2t3 R24 (COVDESC-0024): a DCC texture whose metadata a whole proven fill sets to `DCC_UNCOMPRESSED` (0xFF in every byte: Mesa `si_pipe.h`, PAL `Gfx9DccClearColor`) is plain:
/// its data bytes are texels, so it has no start hole. A fill that covers more is as good; a partial one, a clear code, any other byte, a word that is not one byte four times, no
/// fill and a T# with no DCC are not plain (the hole `texture_dcc` or the clear route stays).
#[test]
fn covdesc2t3_a_dcc_texture_whose_metadata_is_filled_uncompressed_is_plain() {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (width, height) = (3840u32 - 1, 2160u32 - 1);
    let words_of = |dcc: bool| {
        let on = if dcc { DCC_ENABLE | DCC_PIPE_ALIGNED } else { 0 };
        [0x0010_0000, (56 << 20) | ((width & 3) << 30), (width >> 2) | (height << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (0x80 << 24), 0x0010_ea7f]
    };
    let s = texture_spec(&words_of(true)).unwrap();
    let (lo, size) = texture_dcc_meta(&s).unwrap();
    let run = |spec: &TextureSpec, fill: Option<(u64, u64, u32)>| {
        let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
        if let Some((a, b, word)) = fill {
            im.refills.meta.add(a, b, word);
        }
        let plain = im.texture_dcc_plain(spec);
        let held = !matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::None);
        (plain, held, im.frame_census.fill_lines.clone())
    };
    let uncompressed = u32::MAX;
    let (plain, held, lines) = run(&s, Some((lo, lo + size, uncompressed)));
    assert!(plain && held, "the fill stays pending for a target that binds it");
    assert!(lines.iter().any(|l| l.contains("plain (uncompressed metadata)")), "{lines:?}");
    // A fill that covers the range and more.
    assert!(run(&s, Some((lo, lo + size + 0x1000, uncompressed))).0);
    assert!(run(&s, Some((lo.saturating_sub(0x100), lo + size, uncompressed))).0);
    // Must change nothing: a partial fill, a clear code, another byte, a word that is not one byte four times, no fill and a T# with no DCC are not plain.
    assert!(!run(&s, Some((lo + 0x100, lo + size, uncompressed))).0, "partial");
    assert!(!run(&s, Some((lo, lo + size - 0x100, uncompressed))).0, "partial");
    for byte in [0x00u8, 0x20, 0x40, 0x80, 0xC0, 0x10, 0xFE, 0x7F] {
        assert!(!run(&s, Some((lo, lo + size, u32::from_ne_bytes([byte; 4])))).0, "code {byte:#x}");
    }
    assert!(!run(&s, Some((lo, lo + size, 0xFFFF_FF00))).0, "not one byte");
    assert!(!run(&s, None).0, "nobody filled it");
    let plain_t = texture_spec(&words_of(false)).unwrap();
    assert!(!run(&plain_t, Some((lo, lo + size, uncompressed))).0, "a T# with no DCC");
}

/// live17 unit D: a metadata word has one decision, the same for the word of a game fill (`texture_dcc_clear`) and for the game's own CPU-side bytes
/// (`dcc_word_start`): every clear code gives the fill rule's value in every format the T# table names (and the same refusals where the format has no
/// value for the code), 0xFF is plain, 0x20 is the clear words the game set, and every other word is the refusal `metaclear::dcc_code` names.
#[test]
fn n20d_a_metadata_word_has_one_decision_for_a_fill_and_for_the_games_own_bytes() {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (width, height) = (3840u32 - 1, 2160u32 - 1);
    let spec_of = |format: u32, extra: u32| {
        let on = DCC_ENABLE | DCC_PIPE_ALIGNED | extra;
        texture_spec(&[0x0010_0000, (format << 20) | ((width & 3) << 30), (width >> 2) | (height << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (0x80 << 24), 0x0010_ea7f]).unwrap()
    };
    let none = Err(metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD);
    let bits = |v: vk::ClearColorValue| unsafe { v.uint32 };
    // T# format numbers: 56 RGBA8 UNORM, 20 R32 UINT, 12 R16 SINT, 14 RG8 UNORM, 54 RGB10A2 UINT, 71 RGBA16 float, 36 11_11_10 float, 1 R8 UNORM.
    for format in [56u32, 20, 12, 14, 54, 71, 36, 1] {
        for extra in [DCC_ALPHA_ON_MSB, 0] {
            let s = spec_of(format, extra);
            for code in [0x00u8, 0x40, 0x80, 0xC0] {
                let word = u32::from_ne_bytes([code; 4]);
                let fill = dcc_texture_fill(format, extra, |lo, size| (lo, lo + size), code, false).0 .0;
                match (fill, dcc_word_start(&s, word, &none)) {
                    (Some(want), Ok(DccWordStart::Clear(got))) => assert_eq!(bits(got), bits(want), "format {format} extra {extra:#x} code {code:#x}"),
                    (None, Err(_)) => (),
                    (fill, word) => panic!("format {format} extra {extra:#x} code {code:#x}: fill {} word {}", fill.is_some(), word.is_ok()),
                }
            }
        }
    }
    let s = spec_of(56, DCC_ALPHA_ON_MSB);
    assert!(matches!(dcc_word_start(&s, u32::MAX, &none), Ok(DccWordStart::Plain)));
    // 0x20: the clear words the game set (the caller's `register_value`), or its own refusal.
    let value = vk::ClearColorValue { float32: [0.25, 0.5, 0.75, 1.0] };
    let Ok(DccWordStart::Clear(got)) = dcc_word_start(&s, 0x2020_2020, &Ok(value)) else { panic!("0x20 with the words") };
    assert_eq!(bits(got), bits(value));
    assert!(matches!(dcc_word_start(&s, 0x2020_2020, &none), Err(why) if why == metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD));
    assert!(matches!(dcc_word_start(&s, 0x2020_2020, &Err("texture_dcc_register_writer_format")), Err("texture_dcc_register_writer_format")));
    // Must change nothing: comp to single, a byte that is no code, and a word that is not one byte four times keep their refusals.
    for (word, why) in [(0x1010_1010, metaclear::name::DCC_COMP_TO_SINGLE), (0x2222_2222, metaclear::name::DCC_CODE_UNKNOWN), (0xFFFF_FF00, metaclear::name::DCC_CODE_UNKNOWN)] {
        assert!(matches!(dcc_word_start(&s, word, &none), Err(w) if w == why), "{word:#x}");
    }
}
