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
    im.meta.add(0x10ea_7000_00, 0x10ea_7100_00, 0);
    assert!(!im.dcc_meta_touched(&s), "a fill elsewhere");
    // The whole extent (0x10ea7f8000 + 0x48000) and a part of it.
    im.meta.add(0x10ea_7f80_00, 0x10ea_7f80_00 + 0x48000, 0);
    assert!(im.dcc_meta_touched(&s));
    let mut part = NativeImages::new();
    part.meta.add(0x10ea_7f80_00 + 0x1000, 0x10ea_7f80_00 + 0x2000, 0);
    assert!(part.dcc_meta_touched(&s), "a partial fill replaced part of the record too");
    // A T# without compression names no metadata.
    let mut plain = words;
    plain[6] = 0;
    plain[7] = 0;
    assert!(!im.dcc_meta_touched(&texture_spec(&plain).unwrap()));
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
