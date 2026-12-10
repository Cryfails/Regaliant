use super::*;

#[test]
fn detile_slice_gives_every_mip_back() {
    // 40x24 RGBA8 in 64 KiB S, three mips (inside one block so the tail rule is not involved).
    let desc = SurfaceDesc { sw_mode: 9, format: 56, width: 40, height: 24, levels: 3, slices: 1, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc).unwrap();
    let mut tiled = vec![0u8; layout.slice_size as usize];
    let mips: Vec<Vec<u8>> = layout.mips.iter().enumerate().map(|(i, m)| (0..m.width * m.height * 4).map(|k| (k as usize * 7 + i * 31) as u8).collect()).collect();
    for (i, lin) in mips.iter().enumerate() {
        layout.tile_mip(lin, i, 0, &mut tiled).unwrap();
    }
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    detile_slice(&layout, &tiled, 2, &mut staging, &mut regions);
    assert_eq!(regions.len(), 3);
    for (i, r) in regions.iter().enumerate() {
        assert_eq!((r.mip, r.layer, r.width, r.height), (i as u32, 2, (40u32 >> i).max(1), (24u32 >> i).max(1)));
        assert_eq!(r.buffer_offset % 16, 0);
        let n = mips[i].len();
        assert_eq!(&staging[r.buffer_offset as usize..r.buffer_offset as usize + n], mips[i].as_slice(), "mip {i}");
    }
}

#[test]
fn compressed_hole_is_all_ones_per_block() {
    let (mut staging, mut regions) = (vec![1u8; 5], Vec::new());
    // 10x6 BC1 (8 bytes a block), two mips, layers 1 and 3.
    compressed_hole(10, 6, 2, [1u32, 3], 8, &mut staging, &mut regions);
    assert_eq!(regions.len(), 4);
    assert_eq!((regions[0].mip, regions[0].layer, regions[0].width, regions[0].height, regions[0].buffer_offset), (0, 1, 10, 6, 16));
    // Mip 0: 3x2 blocks of 8 bytes; mip 1: 5x3 texels, 2x1 blocks.
    assert_eq!(regions[1].buffer_offset, 16 + 48);
    assert_eq!(regions[2].layer, 3);
    assert!(staging[16..].iter().all(|&b| b == 0xFF));
    assert_eq!(staging.len(), 16 + 2 * (48 + 16));
}

#[test]
fn saved_3d_texels_fit_only_a_3d_plan_of_the_same_depth_and_upload_as_one_region() {
    let fmt = vk::Format::R32G32_UINT;
    let vol = SavedTexels { base: 0x10_f84e_0000, vkformat: fmt.as_raw(), width: 8, height: 4, layers: 1, depth: 6, levels: 1, data: (0..8 * 4 * 6 * 8).map(|i| (i % 251) as u8).collect() };
    assert!(saved_texels_fit(&vol, fmt, 8, 4, 1, 6, 0));
    assert!(!saved_texels_fit(&vol, fmt, 8, 4, 1, 1, 0), "a 2D plan never takes a 3D save");
    assert!(!saved_texels_fit(&vol, fmt, 8, 4, 1, 5, 0), "another depth");
    assert!(!saved_texels_fit(&vol, fmt, 8, 4, 6, 6, 0), "a 3D plan has one layer");
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved(&vol, 0..=0, &mut staging, &mut regions);
    assert_eq!(regions, vec![Region { mip: 0, layer: 0, buffer_offset: 0, width: 8, height: 4, depth: 6 }]);
    assert_eq!(staging, vol.data, "the slices go up z-major as saved");
    // Where it must change nothing: a 2D save still fits a 2D plan and uploads regions of depth 1.
    let flat = SavedTexels { depth: 1, layers: 2, data: vol.data[..8 * 4 * 2 * 8].to_vec(), ..vol };
    assert!(saved_texels_fit(&flat, fmt, 8, 4, 2, 1, 0));
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved(&flat, 0..=0, &mut staging, &mut regions);
    assert!(regions.len() == 2 && regions.iter().all(|r| r.depth == 1), "{regions:?}");
}

#[test]
fn a_gpu_written_texture_takes_the_saved_texels_when_the_spec_matches() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let base = s.t.base;
    let holes = vec![(GuestRange { base, len: 3 * layout.slice_size }, "gpu_image_contents".to_string())];
    let arena = WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: holes.clone() }, texels: vec![saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw())] };
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = first_upload(&plan_of(&s), layout, &arena, &mut names, &mut staging, &mut regions);
    assert!(names.is_empty(), "no read_before_write, no other hole: {names:?}");
    assert_eq!(done.len(), 3);
    // The saved image holds all 6 levels of the plan: every level of each layer, the bytes the save holds, each region at
    // its own aligned offset.
    assert_eq!(regions.len(), 3 * 6);
    let saved = &arena.texels[0];
    for r in &regions {
        let (off, w, h) = saved.region(r.mip, r.layer).unwrap();
        assert_eq!((r.width, r.height), (w, h));
        assert_eq!(r.buffer_offset % STAGE_ALIGN as u64, 0);
        let n = w as usize * h as usize * 4;
        assert_eq!(&staging[r.buffer_offset as usize..r.buffer_offset as usize + n], &saved.data[off as usize..off as usize + n], "level {} layer {}", r.mip, r.layer);
    }
    assert!(regions.iter().all(|r| r.mip <= 5));
    let mut names2 = BTreeSet::new();
    let (_, range) = first_upload_range(&plan_of(&s), layout, &arena, &mut names2, &mut Vec::new(), &mut Vec::new());
    assert_eq!(range, Some((0, 5)), "the whole chain was filled");
    assert!(saved_whole(&arena, Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_some());
    // A colour target takes the saved texels only when it has DCC.
    assert!(saved_whole(&arena, Made::Color, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_none());
    // Where it must change nothing: a texture the save holds no texels for keeps the refusal, with no extra name.
    let none = WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: holes.clone() }, texels: Vec::new() };
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    first_upload(&plan_of(&s), layout, &none, &mut names, &mut staging, &mut regions);
    assert_eq!(names.iter().map(String::as_str).collect::<Vec<_>>(), vec![hole::READ_BEFORE_WRITE]);
    assert!(regions.is_empty());
    // A format that is not native's own, a size, a layer count or levels that do not reach the view: today's refusal stands,
    // and the reason is named.
    let other = |f: &dyn Fn(&mut SavedTexels)| {
        let mut t = saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw());
        f(&mut t);
        WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: holes.clone() }, texels: vec![t] }
    };
    let cases: Vec<WithTexels> = vec![
        other(&|t| t.vkformat = vk::Format::B8G8R8A8_UNORM.as_raw()),
        other(&|t| t.width = 128),
        other(&|t| t.layers = 2),
        other(&|t| {
            t.levels = 5;
            t.data.truncate(t.data.len() / 2);
        }),
    ];
    for (i, arena) in cases.iter().enumerate() {
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let done = first_upload(&plan_of(&s), layout, arena, &mut names, &mut staging, &mut regions);
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        assert_eq!(names, vec![name::GPU_IMAGE_SAVED_SPEC_DIFFERS, hole::READ_BEFORE_WRITE], "case {i}");
        assert!(done.is_empty() && regions.is_empty(), "case {i}");
    }
}

#[test]
fn a_surface_wholly_outside_the_save_takes_the_saved_record_of_its_spec() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let base = s.t.base;
    let run = |holes: Vec<(GuestRange, String)>| OneRun { base, bytes: Vec::new(), save_holes: holes };
    let take = |arena: &WithTexels, p: &Plan| {
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let (done, range) = first_upload_range(p, layout, arena, &mut names, &mut staging, &mut regions);
        (names.into_iter().collect::<Vec<_>>(), done.len(), range, regions.len(), staging.len())
    };
    // No hole of the save at the base, every byte of the surface outside the save, the record of its spec: the record is the
    // start contents, every level and layer, no hole named.
    let fits = WithTexels { run: run(Vec::new()), texels: vec![saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw())] };
    let (names, done, range, regions, staged) = take(&fits, &plan_of(&s));
    assert!(names.is_empty(), "{names:?}");
    assert_eq!((done, range, regions), (3, Some((0, 5)), 18));
    assert_eq!(staged, fits.texels[0].data.len());
    // The same for a colour target the save has no DCC name for, and for any plan kind.
    let color = Plan { made: Made::Color, ..plan_of(&s) };
    assert_eq!(take(&fits, &color).0, Vec::<String>::new());
    // A base with no save hole takes the save's record when it is this spec (one gimg list per frame). A record of another spec
    // is not taken and is named gpu_image_saved_spec_differs beside arena_gap. No record keeps the named hole alone.
    let none = WithTexels { run: run(Vec::new()), texels: Vec::new() };
    assert_eq!(take(&none, &plan_of(&s)).0, vec![hole::ARENA_GAP.to_string()]);
    let mut other = saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw());
    other.width = 128;
    let differs = WithTexels { run: run(Vec::new()), texels: vec![other] };
    let (names, done, _, regions, _) = take(&differs, &plan_of(&s));
    assert_eq!((names, done, regions), (vec![hole::ARENA_GAP.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()], 0, 0));
    // A surface with a hole of the save's own (`texture_unmapped`) or with a start hole of its own (DCC) is not this rule's.
    let held = WithTexels { run: run(vec![(GuestRange { base, len: 3 * layout.slice_size }, "texture_unmapped".to_string())]), texels: fits.texels.clone() };
    assert_eq!(take(&held, &plan_of(&s)).0, vec!["texture_unmapped".to_string()]);
    // A base the save names `target_contents` first and `gpu_image_contents` after (a target bound and read in the frame) is the
    // same image: the record is taken whichever name is listed first.
    let named = |kinds: &[&str]| WithTexels { run: run(kinds.iter().map(|k| (GuestRange { base, len: 3 * layout.slice_size }, k.to_string())).collect()), texels: fits.texels.clone() };
    for kinds in [vec!["target_contents", "gpu_image_contents"], vec!["gpu_image_contents"], vec!["target_contents"]] {
        let arena = named(&kinds);
        assert_eq!(take(&arena, &plan_of(&s)).0, Vec::<String>::new(), "{kinds:?}");
        assert!(saved_whole(&arena, Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_some(), "{kinds:?}");
    }
    // A record that fits only a plan of fewer levels than the view needs is not whole for the view.
    let mut short = saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw());
    short.levels = 5;
    short.data.truncate(short.data.len() / 2);
    let short = WithTexels { run: run(Vec::new()), texels: vec![short] };
    assert_eq!(take(&short, &plan_of(&s)).0, vec![hole::ARENA_GAP.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()]);
}

#[test]
fn a_dcc_texture_has_no_start_hole_only_when_saved_texels_fit_whole() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let base = s.t.base;
    let holes = vec![(GuestRange { base, len: 1 << 20 }, "gpu_image_contents".to_string())];
    let mk = |texels: Vec<SavedTexels>| WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: holes.clone() }, texels };
    let fits = mk(vec![saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw())]);
    assert!(saved_whole(&fits, Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_some());
    // No saved texels: the hole stays.
    assert!(saved_whole(&mk(Vec::new()), Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_none());
    // Saved levels that stop short of the plan's: not whole, the hole stays.
    let mut short = saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw());
    short.levels = 5;
    short.data.truncate(short.data.len() / 2);
    assert!(saved_whole(&mk(vec![short]), Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_none());
}

#[test]
fn a_depth_image_takes_the_saved_depth_plane_of_its_family_and_nothing_else() {
    use vk::Format as F;
    let f32s = |w: u32, h: u32, layers: u32| SavedTexels { base: 0x10_d296_0000, vkformat: F::R32_SFLOAT.as_raw(), width: w, height: h, layers, depth: 1, levels: 1, data: (0..w * h * layers * 4).map(|i| i as u8).collect() };
    let s = f32s(8, 4, 1);
    // R32 float texels are the depth plane of D32 and of D32 with stencil; both read 4 bytes a texel as a float.
    assert!(saved_depth_fits(&s, F::D32_SFLOAT, 8, 4, 1));
    assert!(saved_depth_fits(&s, F::D32_SFLOAT_S8_UINT, 8, 4, 1));
    // Another family, extent, layer count or texel size is not taken.
    assert!(!saved_depth_fits(&s, F::D16_UNORM, 8, 4, 1));
    assert!(!saved_depth_fits(&s, F::D32_SFLOAT, 8, 8, 1));
    assert!(!saved_depth_fits(&s, F::D32_SFLOAT, 8, 4, 2));
    assert!(!saved_depth_fits(&SavedTexels { data: vec![0; 8 * 4 * 2], ..s.clone() }, F::D32_SFLOAT, 8, 4, 1));
    // A 3D save and a colour format that is not a depth class are not taken.
    assert!(!saved_depth_fits(&SavedTexels { depth: 2, ..s.clone() }, F::D32_SFLOAT, 8, 4, 1));
    assert!(!saved_depth_fits(&SavedTexels { vkformat: F::R8G8B8A8_UNORM.as_raw(), ..s.clone() }, F::D32_SFLOAT, 8, 4, 1));
    // R16 unorm is the plane of D16; an array of layers uploads one region a layer.
    let h16 = SavedTexels { vkformat: F::R16_UNORM.as_raw(), layers: 2, data: vec![7; 8 * 4 * 2 * 2], ..s.clone() };
    assert!(saved_depth_fits(&h16, F::D16_UNORM, 8, 4, 2));
    assert!(!saved_depth_fits(&h16, F::D32_SFLOAT, 8, 4, 2));
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved(&h16, 0..=0, &mut staging, &mut regions);
    assert_eq!(regions.len(), 2);
    assert_eq!(staging.len(), 8 * 4 * 2 * 2 + (STAGE_ALIGN - (8 * 4 * 2) % STAGE_ALIGN) % STAGE_ALIGN);
    // The hole kinds that name the depth plane's frame-start contents.
    assert!(depth_hole_kind(Some("gpu_image_contents")) && depth_hole_kind(Some("target_depth")));
    assert!(!depth_hole_kind(Some("target_htile")) && !depth_hole_kind(Some("cpu_start_not_saved")) && !depth_hole_kind(None));
}

#[test]
fn a_plan_of_fewer_layers_takes_the_first_layers_of_a_saved_array_and_a_grown_one_only_its_new_layers() {
    use vk::Format as F;
    // The old core made one 4-layer array; a bind names the first 2 layers (every layer of an array has the same size, so layer l
    // is the same memory whatever the layer count).
    let arr = SavedTexels { base: 0x10_ab90_0000, vkformat: F::R32_SFLOAT.as_raw(), width: 8, height: 4, layers: 4, depth: 1, levels: 1, data: (0..8 * 4 * 4 * 4).map(|i| (i / (8 * 4 * 4)) as u8).collect() };
    assert!(saved_depth_fits(&arr, F::D32_SFLOAT, 8, 4, 4));
    assert!(saved_depth_fits(&arr, F::D32_SFLOAT, 8, 4, 2), "a prefix of the saved layers");
    assert!(!saved_depth_fits(&arr, F::D32_SFLOAT, 8, 4, 5), "more layers than the save holds");
    let colour = SavedTexels { vkformat: F::R32_UINT.as_raw(), ..arr.clone() };
    assert!(saved_texels_fit(&colour, F::R32_UINT, 8, 4, 2, 1, 0));
    assert!(!saved_texels_fit(&colour, F::R32_UINT, 8, 4, 5, 1, 0));
    // A volume of the same depth still needs one layer: a prefix is for arrays only.
    let vol = SavedTexels { layers: 1, depth: 6, ..colour.clone() };
    assert!(!saved_texels_fit(&vol, F::R32_UINT, 8, 4, 1, 1, 0));
    // The first layers' texels go up for layers 0..2, and a grown image (first 2 layers copied from the old image) takes layers 2..4.
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved_layers(&arr, 0..=0, 0..2, &mut staging, &mut regions);
    assert_eq!(regions.iter().map(|r| r.layer).collect::<Vec<_>>(), vec![0, 1]);
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved_layers(&arr, 0..=0, 2..4, &mut staging, &mut regions);
    assert_eq!(regions.iter().map(|r| r.layer).collect::<Vec<_>>(), vec![2, 3]);
    assert!(staging.iter().all(|b| *b >= 2), "only the texels of layers 2 and 3");
}

#[test]
fn saved_texels_are_the_contents_over_no_hole_or_a_gpu_contents_hole_only() {
    // No hole: the save names nothing missing at the base (the texels are the old core's image). The GPU-contents kinds the
    // surface's own kind adds are taken; any other kind is a real hole in the bytes.
    assert!(saved_kind_ok(None, &[]));
    assert!(saved_kind_ok(Some("gpu_image_contents"), &[]));
    assert!(saved_kind_ok(Some("target_contents"), &["target_contents"]));
    assert!(!saved_kind_ok(Some("target_contents"), &[]));
    assert!(!saved_kind_ok(Some("texture_unmapped"), &["target_contents"]));
    assert!(!saved_kind_ok(Some("cpu_rewrote_between_reads"), &[]));
}

#[test]
fn gpu_written_rows_of_a_linear_surface_are_copied_from_the_device() {
    use crate::gpu::native_frame::detile::Pipes;
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let desc = SurfaceDesc { sw_mode: 0, format: 56, width: 100, height: 10, levels: 1, slices: 1, linear_pitch: Some(128) };
    let layout = NativeLayout::new(&desc, Pipes::NonRbPlus { pipes_log2: 4 }).unwrap();
    assert_eq!(layout.slice_size, 128 * 10 * 4);
    let base = 0x10_0000u64;
    let arena = GpuWritten(OneRun { base, bytes: vec![0; 2 * layout.slice_size as usize], save_holes: Vec::new() });
    let none = BTreeSet::new();
    // Two layers: one copy each, rows of the pitch, from the layer's own place.
    let got = linear_copies(&arena, base, 2, vk::Format::R8G8B8A8_UNORM, false, &layout, &none).unwrap();
    assert_eq!(got.len(), 2);
    assert_eq!((got[1].0, got[1].1.offset, got[1].2.buffer_row_length, got[1].2.image_extent.width, got[1].2.image_extent.height), (1, layout.slice_size, 128, 100, 10));
    // A layer already made is not copied again.
    let done: BTreeSet<u32> = [0].into();
    assert_eq!(linear_copies(&arena, base, 2, vk::Format::R8G8B8A8_UNORM, false, &layout, &done).unwrap().len(), 1);
    // A save hole in a layer, a compressed format, a volume or depth image, or an unwritten layer: not copied.
    let holed = GpuWritten(OneRun { base, bytes: vec![0; 2 * layout.slice_size as usize], save_holes: vec![(GuestRange { base: base + layout.slice_size, len: 16 }, "texture_unmapped".to_string())] });
    assert!(linear_copies(&holed, base, 2, vk::Format::R8G8B8A8_UNORM, false, &layout, &none).is_none());
    assert!(linear_copies(&arena, base, 2, vk::Format::BC7_UNORM_BLOCK, false, &layout, &none).is_none());
    assert!(linear_copies(&arena, base, 2, vk::Format::R8G8B8A8_UNORM, true, &layout, &none).is_none());
    let unwritten = crate::gpu::native_frame::issue::seam::fakes::OneRun { base, bytes: vec![0; 2 * layout.slice_size as usize], save_holes: Vec::new() };
    assert!(linear_copies(&unwritten, base, 2, vk::Format::R8G8B8A8_UNORM, false, &layout, &none).is_none());
    // A tiled layout is not a copy: the bytes would need an address swizzle.
    let tiled = NativeLayout::new(&SurfaceDesc { sw_mode: 27, format: 56, width: 256, height: 256, levels: 1, slices: 1, linear_pitch: None }, Pipes::NonRbPlus { pipes_log2: 4 }).unwrap();
    assert!(linear_copies(&arena, base, 1, vk::Format::R8G8B8A8_UNORM, false, &tiled, &none).is_none());
}

/// A linear block-compressed surface (BC1, 100x60 texels, rows of 32 blocks) goes into an optimal image as its source blocks: the CPU upload
/// gives the blocks tightly packed, and the device copy reads the rows as they lie with a row length of 128 texels (32 blocks).
#[test]
fn a_linear_block_surface_uploads_as_its_source_blocks() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let words = [0x0010_0000u32, (169 << 20) | (3 << 30), 24 | (59 << 14) | (1 << 31), (4 | (5 << 3) | (6 << 6) | (7 << 9)) | (9 << 28), 0, 0, 0, 0];
    let s = texture_spec(&words).unwrap();
    let layout = s.layout.as_ref().unwrap();
    assert_eq!((layout.mips[0].pitch, layout.mips[0].width, layout.mips[0].height, layout.slice_size), (32, 25, 15, 32 * 15 * 8));
    let blocks: Vec<u8> = (0..25 * 15 * 8).map(|i: u32| (i.wrapping_mul(2654435761) >> 11) as u8).collect();
    let mut mem = vec![0u8; layout.slice_size as usize];
    layout.tile_mip(&blocks, 0, 0, &mut mem).unwrap();
    let base = s.t.base;
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers(base, 1, layout, None, &OneRun { base, bytes: mem.clone(), save_holes: Vec::new() }, &mut names, &mut staging, &mut regions);
    assert!(names.is_empty(), "{names:?}");
    assert_eq!(done.len(), 1);
    let r = &regions[0];
    assert_eq!((r.mip, r.layer, r.width, r.height), (0, 0, 100, 60));
    assert_eq!(&staging[r.buffer_offset as usize..r.buffer_offset as usize + blocks.len()], blocks.as_slice(), "the blocks, tightly packed, equal the source");
    // The device copy: rows of 32 blocks in memory, 128 texels a row; the extent is the texels.
    let arena = GpuWritten(OneRun { base, bytes: mem, save_holes: Vec::new() });
    let got = linear_copies(&arena, base, 1, vk::Format::BC1_RGBA_UNORM_BLOCK, false, layout, &BTreeSet::new()).unwrap();
    assert_eq!(got.len(), 1);
    let c = &got[0].2;
    assert_eq!((c.buffer_row_length, c.buffer_image_height, c.image_extent.width, c.image_extent.height), (128, 0, 100, 60));
    assert_eq!(c.buffer_row_length % 4, 0, "a multiple of the block width");
    assert_eq!(c.buffer_offset % 8, 0, "a multiple of the block size");
    // A plain layout under a block format (or the reverse) is not a block copy.
    let plain = NativeLayout::new(&SurfaceDesc { sw_mode: 0, format: 56, width: 100, height: 60, levels: 1, slices: 1, linear_pitch: Some(128) }, crate::gpu::native_frame::detile::Pipes::NonRbPlus { pipes_log2: 4 }).unwrap();
    assert!(linear_copies(&arena, base, 1, vk::Format::BC1_RGBA_UNORM_BLOCK, false, &plain, &BTreeSet::new()).is_none());
}

/// An image over memory the GPU wrote as a buffer takes the device path for every layout the upload path decodes (`device_layer`): one
/// region and one set of kernel words for each mip of the view, the source at the layer's own place; only a layer the rule cannot serve
/// is named, each by its reason.
#[test]
fn an_image_over_gpu_written_memory_takes_the_device_path_for_every_layout() {
    use crate::gpu::native_frame::detile::{Pipes, SurfaceDesc};
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let pipes = Pipes::NonRbPlus { pipes_log2: 4 };
    let base = 0x10_0000u64;
    let layout = |sw_mode: u32, format: u16, levels: u32, slices: u32| NativeLayout::new_evidence(&SurfaceDesc { sw_mode, format, width: 256, height: 128, levels, slices, linear_pitch: (sw_mode == 0).then_some(256) }, pipes).unwrap();
    // Linear, mode 27 with a tail, mode 24, a 4 KiB mode, a BCn block format, 1 and 2 byte elements: one plan per mip.
    for (sw, fmt, levels) in [(0u32, 56u16, 1u32), (27, 56, 9), (24, 64, 5), (5, 14, 4), (27, 182, 8), (27, 170, 3), (27, 1, 6), (9, 77, 2)] {
        let l = layout(sw, fmt, levels, 1);
        let arena = GpuWritten(OneRun { base, bytes: vec![0; 2 * l.slice_size as usize], save_holes: Vec::new() });
        let d = device_layer(&arena, base, &l, None, 1).unwrap_or_else(|e| panic!("mode {sw} format {fmt}: {e}"));
        assert_eq!((d.layer, d.src.offset, d.lo, d.mips.len()), (1, l.slice_size, 0, l.mips.len()), "mode {sw} format {fmt}");
        for (i, (r, w)) in d.mips.iter().enumerate() {
            assert_eq!((r.mip as usize, r.layer, r.width, r.height, r.depth), (i, 1, l.mips[i].texel_w, l.mips[i].texel_h, 1));
            assert_eq!(w[7] as u64 * 4, (l.mips[i].width as u64 * l.mips[i].height as u64 * (1u64 << l.elem_log2)).next_multiple_of(4));
        }
    }
    // A volume: one region of every slice.
    let vol = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 40, height: 30, levels: 1, slices: 9, linear_pitch: None }).unwrap();
    let arena = GpuWritten(OneRun { base, bytes: vec![0; vol.slice_size as usize], save_holes: Vec::new() });
    let d = device_layer(&arena, base, &vol, None, 0).unwrap();
    assert_eq!((d.mips.len(), d.mips[0].0.depth, d.mips[0].0.width, d.mips[0].0.height), (1, 9, 40, 30));
    // A view reads its interval and its mips only.
    let l = layout(27, 56, 9, 1);
    let view = ViewFill { lo: l.mips[2].offset, hi: l.mips[2].offset + 4096, base_level: 2, last_level: 3 };
    let arena = GpuWritten(OneRun { base, bytes: vec![0; l.slice_size as usize], save_holes: Vec::new() });
    let d = device_layer(&arena, base, &l, Some(&view), 0).unwrap();
    assert_eq!((d.lo, d.src.len, d.mips.iter().map(|m| m.0.mip).collect::<Vec<_>>()), (view.lo, 4096, vec![2, 3]));
    // Memory no buffer holds, a layer address that is not a multiple of 4: named by their reasons.
    let unmapped = GpuWritten(OneRun { base: base + 0x10_0000, bytes: vec![0; l.slice_size as usize], save_holes: Vec::new() });
    assert_eq!(device_layer(&unmapped, base, &l, None, 0).unwrap_err(), name::IMAGE_GPU_WRITTEN_RANGE);
    let odd = GpuWritten(OneRun { base: base - 2, bytes: vec![0; l.slice_size as usize + 2], save_holes: Vec::new() });
    assert_eq!(device_layer(&odd, base, &l, None, 0).unwrap_err(), name::IMAGE_GPU_WRITTEN_RANGE);
}

#[test]
fn a_non_resident_span_reads_as_zero_only_where_every_fetch_is_proven_and_else_the_layer_is_named() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 2)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let base = s.t.base;
    let slice = layout.slice_size;
    // Two layers of poison; the save names layer 1 non-resident (the whole slice), layer 0 resident.
    let arena = NonRes { run: OneRun { base, bytes: vec![0xEEu8; 2 * slice as usize], save_holes: Vec::new() }, nonres: vec![(base + slice, base + 2 * slice)] };
    // Proven: the layer is read, its bytes the zero of the span (nothing of the poison reaches the staging of layer 1).
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers_from(0, base, 2, layout, None, true, &arena, &mut names, &mut staging, &mut regions);
    assert!(names.is_empty(), "{names:?}");
    assert_eq!(done.len(), 2);
    for r in regions.iter().filter(|r| r.layer == 1) {
        let end = staging.len().min(r.buffer_offset as usize + (r.width * r.height * 4) as usize);
        assert!(staging[r.buffer_offset as usize..end].iter().all(|b| *b == 0), "layer 1 mip {} is the zero texel", r.mip);
    }
    assert!(regions.iter().any(|r| r.layer == 0), "the resident layer 0 is read");
    // Not proven (a fetch with the bit clear, a load, TFE): layer 1 is not read and the refusal is named; layer 0 (resident) still is.
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers_from(0, base, 2, layout, None, false, &arena, &mut names, &mut staging, &mut regions);
    assert_eq!(names.iter().map(String::as_str).collect::<Vec<_>>(), [name::PRT_NONRESIDENT_VALUE_UNPROVEN]);
    assert_eq!(done.into_iter().collect::<Vec<_>>(), [0]);
    assert!(regions.iter().all(|r| r.layer == 0));
}

/// An NFSAVE3 record of a block-compressed image is the image itself: saved in its own `VkFormat`, a level `ceil(w/4) x ceil(h/4)`
/// blocks, uploaded as those blocks with the level's size in texels as the extent (an edge level need not be a whole number of
/// blocks). The old uint-view route (`saved_block_fits`) still takes an NFSAVE2 record of uint blocks.
#[test]
fn a_block_compressed_record_is_uploaded_in_blocks_with_the_levels_texel_extent() {
    let f = vk::Format::BC1_RGBA_UNORM_BLOCK;
    // 10x6 texels: level 0 is 3x2 blocks (6 x 8 bytes), level 1 is 5x3 texels, 2x1 blocks (2 x 8 bytes).
    let rec = SavedTexels { base: 0x10_0000_0000, vkformat: f.as_raw(), width: 10, height: 6, layers: 1, depth: 1, levels: 2, data: (0..64).collect() };
    assert!(saved_texels_fit(&rec, f, 10, 6, 1, 1, 1));
    assert!(!saved_texels_fit(&rec, f, 10, 6, 1, 1, 2), "a level the record lacks");
    assert!(!saved_texels_fit(&rec, f, 12, 6, 1, 1, 0), "another size");
    assert!(!saved_texels_fit(&rec, vk::Format::BC1_RGBA_SRGB_BLOCK, 10, 6, 1, 1, 0), "another format");
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved_layers(&rec, 0..=1, 0..1, &mut staging, &mut regions);
    assert_eq!(regions.iter().map(|r| (r.mip, r.layer, r.width, r.height, r.depth)).collect::<Vec<_>>(), vec![(0, 0, 10, 6, 1), (1, 0, 5, 3, 1)]);
    assert_eq!(regions[0].buffer_offset, 0);
    assert_eq!(&staging[..48], &rec.data[..48], "level 0: its 6 blocks");
    let at = regions[1].buffer_offset as usize;
    assert_eq!((at % 16, &staging[at..at + 16]), (0, &rec.data[48..64]), "level 1: its 2 blocks");
    assert_eq!(staging.len(), at + 16);
    // The uint view of the same blocks (an NFSAVE2 record) is the old route's; a block record is not that route's record.
    let uint = SavedTexels { vkformat: vk::Format::R16G16B16A16_UINT.as_raw(), width: 3, height: 2, levels: 1, data: (0..48).collect(), ..rec.clone() };
    assert!(saved_block_fits(&uint, f, 10, 6, 1, 0));
    assert!(!saved_block_fits(&rec, f, 10, 6, 1, 0));
}

/// A layer over memory the save names non-resident has no bytes for the device detiler to read (a PRT aperture's unmapped span): the
/// layer is named `image_gpu_written_nonresident` and not read, and the layer next to it, resident, still is (COVERAGE mem-0022).
#[test]
fn a_layer_over_non_resident_memory_is_named_and_a_resident_one_is_not() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 2)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let (base, slice) = (s.t.base, layout.slice_size);
    let arena = NonRes { run: OneRun { base, bytes: vec![0u8; 2 * slice as usize], save_holes: Vec::new() }, nonres: vec![(base + slice + 0x100, base + slice + 0x200)] };
    assert_eq!(device_layer(&arena, base, layout, None, 1).unwrap_err(), name::IMAGE_GPU_WRITTEN_NONRESIDENT);
    assert!(device_layer(&arena, base, layout, None, 0).is_ok(), "layer 0 holds no non-resident byte");
}

/// A T# of the 64 KiB S 256x256 form `view_tsharp` makes, with FORMAT `fmt`.
fn view_tsharp_fmt(levels: u32, base: u32, last: u32, layers: u32, fmt: u32) -> [u32; 8] {
    let mut w = view_tsharp(levels, base, last, layers);
    w[1] = (w[1] & !(0x1ff << 20)) | (fmt << 20);
    w
}

/// A 10_10_10_2 texture (T# 44 to 49) is made of the guest's bytes with each texel rotated by two bits (`NativeLayout::repack`) in the
/// pass that detiles them; it takes no saved record of the old core's (the texels would go in unrotated), no device detile and no
/// direct linear copy (both move bytes and never convert), each by name; a 2_10_10_10 texture of the same element size (T# 50) does all of
/// those as before.
#[test]
fn a_10_10_10_2_texture_uploads_its_texels_rotated_and_takes_no_pass_that_would_move_them_unrotated() {
    use crate::gpu::native_frame::detile::Pipes;
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    use crate::gpu::native_frame::images::vkformat::made_up_device;
    made_up_device(None);
    let rot = |b: &[u8]| -> Vec<u8> { b.chunks_exact(4).flat_map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]).rotate_right(2).to_le_bytes()).collect() };
    // The CPU upload: every number kind that maps (44 UNORM, 45 SNORM, 48 UINT, 49 SINT) and the plain control (50).
    for fmt in [44u32, 45, 48, 49, 50] {
        let s = texture_spec(&view_tsharp_fmt(1, 0, 0, 1, fmt)).unwrap();
        let layout = s.layout.as_ref().unwrap();
        assert_eq!(layout.repack, fmt != 50, "format {fmt}");
        assert_eq!(s.chan, if fmt == 50 { [0, 1, 2, 3] } else { [3, 0, 1, 2] }, "format {fmt}");
        // The guest's bytes, tiled through the plain layout of the same element size (T# 50): the texels as the guest holds them.
        let plain = texture_spec(&view_tsharp_fmt(1, 0, 0, 1, 50)).unwrap();
        let (tiled, mips) = tiled_slice(plain.layout.as_ref().unwrap(), 0);
        let arena = OneRun { base: s.t.base, bytes: tiled, save_holes: Vec::new() };
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let done = first_upload(&plan_of(&s), layout, &arena, &mut names, &mut staging, &mut regions);
        assert!(names.is_empty(), "format {fmt}: {names:?}");
        assert_eq!(done.len(), 1);
        let r = regions[0];
        let n = mips[0].len();
        let want = if fmt == 50 { mips[0].clone() } else { rot(&mips[0]) };
        assert_eq!(&staging[r.buffer_offset as usize..r.buffer_offset as usize + n], want.as_slice(), "format {fmt}");
    }
    // The saved record of the old core's image of this memory (A2B10G10R10 UNORM, the guest's bits as they lie): taken by 2_10_10_10 as
    // before, never by 10_10_10_2 (the memory is then read as the guest holds it, and the save's hole is named).
    let holes = |base: u64, len: u64| vec![(GuestRange { base, len }, "gpu_image_contents".to_string())];
    for (fmt, takes) in [(50u32, true), (44, false)] {
        let s = texture_spec(&view_tsharp_fmt(6, 1, 5, 3, fmt)).unwrap();
        let layout = s.layout.as_ref().unwrap();
        let base = s.t.base;
        let arena = WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: holes(base, 3 * layout.slice_size) }, texels: vec![saved_rgba(base, vk::Format::A2B10G10R10_UNORM_PACK32.as_raw())] };
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let done = first_upload(&plan_of(&s), layout, &arena, &mut names, &mut staging, &mut regions);
        assert_eq!(done.len(), if takes { 3 } else { 0 }, "format {fmt}");
        assert_eq!(names.is_empty(), takes, "format {fmt}: {names:?}");
    }
    // The device paths: a layer over memory the GPU wrote.
    let base = 0x10_0000u64;
    let pipes = Pipes::NonRbPlus { pipes_log2: 4 };
    let sw27 = |fmt: u16| NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 27, format: fmt, width: 256, height: 128, levels: 1, slices: 1, linear_pitch: None }, pipes).unwrap();
    let (plain, packed) = (sw27(50), sw27(44));
    let gpu = |l: &NativeLayout| GpuWritten(OneRun { base, bytes: vec![0; 2 * l.slice_size as usize], save_holes: Vec::new() });
    assert!(device_layer(&gpu(&plain), base, &plain, None, 1).is_ok());
    assert_eq!(device_layer(&gpu(&packed), base, &packed, None, 1).unwrap_err(), name::IMAGE_REPACK_DEVICE);
    let lin = |fmt: u16| NativeLayout::new(&SurfaceDesc { sw_mode: 0, format: fmt, width: 100, height: 10, levels: 1, slices: 1, linear_pitch: Some(128) }, pipes).unwrap();
    let (plain, packed) = (lin(50), lin(44));
    let none = BTreeSet::new();
    assert_eq!(linear_copies(&gpu(&plain), base, 2, vk::Format::A2B10G10R10_UNORM_PACK32, false, &plain, &none).unwrap().len(), 2);
    assert!(linear_copies(&gpu(&packed), base, 2, vk::Format::A2B10G10R10_UNORM_PACK32, false, &packed, &none).is_none());
}

/// Bytes move between two cells of one guest span only where both hold them the same way: a repacked 10_10_10_2 image and an image that is
/// not (the same Vulkan format holds 2_10_10_10's own bits) are refused by name in both directions, a pair of repacked ones copies as
/// before (`Direct`), and every pair of images that are not repacked is decided as it was.
#[test]
fn a_repacked_image_is_copied_only_to_another_repacked_image() {
    let caps = TransferCaps::default();
    let plain = Family { repack: false, ..fam(vk::Format::A2B10G10R10_UNORM_PACK32, 256, 256) };
    let packed = Family { repack: true, ..plain };
    assert!(same_addressing(&plain, &plain) && same_addressing(&packed, &packed) && !same_addressing(&plain, &packed) && !same_addressing(&packed, &plain));
    assert_eq!(transfer_between(&packed, &packed, caps), Transfer::Direct);
    assert_eq!(transfer_between(&plain, &plain, caps), Transfer::Direct);
    assert_eq!(transfer_between(&packed, &plain, caps), Transfer::Refuse(name::IMAGE_REPACK_TRANSFER));
    assert_eq!(transfer_between(&plain, &packed, caps), Transfer::Refuse(name::IMAGE_REPACK_TRANSFER));
    // A repacked image's other shapes (size, format) go through the arena for no cell: refused too, not written back unrotated.
    let other = Family { repack: true, width: 128, ..packed };
    assert_eq!(transfer_between(&packed, &other, caps), Transfer::Refuse(name::IMAGE_REPACK_TRANSFER));
    // Must change nothing: pairs without a repack are decided as before (size-compatible same addressing is direct, the rest through the arena).
    assert_eq!(transfer_between(&plain, &fam(vk::Format::R8G8B8A8_UNORM, 256, 256), caps), Transfer::Direct);
    assert_eq!(transfer_between(&plain, &fam(vk::Format::R8G8B8A8_UNORM, 128, 256), caps), Transfer::ViaArena);
}

/// A texture plan made as the depth twin of a colour format (`Made::Texture`, a depth format), `w` x `h`, `layers` layers, one level.
fn twin_plan(s: &TextureSpec, format: vk::Format, w: u32, h: u32, layers: u32) -> Plan {
    Plan { format, width: w, height: h, levels: 1, layers, view: None, depth: 1, ..plan_of(s) }
}

/// A saved record: `w` x `h` x `layers`, one level, `texel` bytes a texel, in `vkformat`.
fn record(base: u64, vkformat: vk::Format, w: u32, h: u32, layers: u32, texel: u32) -> SavedTexels {
    SavedTexels { base, vkformat: vkformat.as_raw(), width: w, height: h, layers, depth: 1, levels: 1, data: (0..w * h * layers * texel).map(|i| (i as u8) | 1).collect() }
}

/// What a plan takes from the arena: (names, layers done, level range, regions, staged bytes).
fn take_first(arena: &WithTexels, p: &Plan, slice: u64) -> (Vec<String>, usize, Option<(u32, u32)>, usize, usize) {
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let mut layout = s.layout.clone().unwrap();
    layout.slice_size = slice;
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let (done, range) = first_upload_range(p, &layout, arena, &mut names, &mut staging, &mut regions);
    (names.into_iter().collect(), done.len(), range, regions.len(), staging.len())
}

#[test]
fn a_depth_twin_texture_picks_the_record_of_its_depth_family_in_the_pick_and_the_frame_start_rule() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    use vk::Format as F;
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let base = s.t.base;
    let slice = 1u64 << 12;
    // (a record the arena names GPU contents: the pick; no hole of the save at the base: the frame-start rule.)
    let picked = |texels: Vec<SavedTexels>| WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: vec![(GuestRange { base, len: 4 * slice }, "target_contents".to_string())] }, texels };
    let start = |texels: Vec<SavedTexels>| WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: Vec::new() }, texels };
    let rgba16f = record(base, F::R16G16B16A16_SFLOAT, 16, 8, 1, 8);
    let r32x4 = record(base, F::R32_SFLOAT, 8, 4, 4, 4);
    // (1) The RGBA16F record first, the R32 record of the plan's extent and four layers second: the D32 twin takes the second,
    // four layers, level range (0, 0), no name; the record order does not matter.
    let twin = twin_plan(&s, F::D32_SFLOAT, 8, 4, 4);
    for order in [vec![rgba16f.clone(), r32x4.clone()], vec![r32x4.clone(), rgba16f.clone()]] {
        let (names, done, range, regions, staged) = take_first(&picked(order), &twin, slice);
        assert_eq!((names, done, range, regions), (Vec::<String>::new(), 4, Some((0, 0)), 4));
        assert!(staged >= 8 * 4 * 4 * 4);
    }
    // D32 with stencil is the same family and the same record.
    let (names, done, range, _, _) = take_first(&picked(vec![rgba16f.clone(), r32x4.clone()]), &twin_plan(&s, F::D32_SFLOAT_S8_UINT, 8, 4, 4), slice);
    assert_eq!((names, done, range), (Vec::<String>::new(), 4, Some((0, 0))));
    // A plan of fewer layers takes the first layers of the four-layer record (any layer prefix).
    let (names, done, _, regions, _) = take_first(&picked(vec![rgba16f.clone(), r32x4.clone()]), &twin_plan(&s, F::D32_SFLOAT, 8, 4, 2), slice);
    assert_eq!((names, done, regions), (Vec::<String>::new(), 2, 2));
    // (2) The same through the frame-start rule: no save hole at the base, every byte outside the save (arena_gap alone): the
    // record is the start contents, no name.
    for order in [vec![rgba16f.clone(), r32x4.clone()], vec![r32x4.clone(), rgba16f.clone()]] {
        let (names, done, range, regions, _) = take_first(&start(order), &twin, slice);
        assert_eq!((names, done, range, regions), (Vec::<String>::new(), 4, Some((0, 0)), 4));
    }
    // (3) An R16_UNORM record and the D16 twin; the R32 record is not a D16 plane.
    let r16 = record(base, F::R16_UNORM, 8, 4, 1, 2);
    let d16 = twin_plan(&s, F::D16_UNORM, 8, 4, 1);
    for arena in [picked(vec![rgba16f.clone(), r16.clone()]), start(vec![rgba16f.clone(), r16.clone()])] {
        let (names, done, range, regions, _) = take_first(&arena, &d16, slice);
        assert_eq!((names, done, range, regions), (Vec::<String>::new(), 1, Some((0, 0)), 1));
    }
    let r32x1 = record(base, F::R32_SFLOAT, 8, 4, 1, 4);
    assert_eq!(take_first(&picked(vec![rgba16f.clone(), r32x1.clone()]), &d16, slice).1, 0);
    // (4) Only the RGBA16F record: no fit, today's names (gpu_image_saved_spec_differs beside the hole of the read; arena_gap
    // alone's companion in the frame-start rule).
    let (names, done, _, regions, _) = take_first(&picked(vec![rgba16f.clone()]), &twin, slice);
    assert_eq!((names, done, regions), (vec![name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string(), hole::READ_BEFORE_WRITE.to_string()], 0, 0));
    let (names, done, _, regions, _) = take_first(&start(vec![rgba16f.clone()]), &twin, slice);
    assert_eq!((names, done, regions), (vec![hole::ARENA_GAP.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()], 0, 0));
    // (6) A two-layer record for a four-layer twin: no fit, whatever its position.
    let r32x2 = record(base, F::R32_SFLOAT, 8, 4, 2, 4);
    for arena in [picked(vec![rgba16f.clone(), r32x2.clone()]), start(vec![r32x2.clone(), rgba16f.clone()])] {
        let (names, done, _, regions, _) = take_first(&arena, &twin, slice);
        assert!(names.contains(&name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()), "{names:?}");
        assert_eq!((done, regions), (0, 0));
    }
    // A record of another extent is no fit either.
    assert_eq!(take_first(&picked(vec![record(base, F::R32_SFLOAT, 16, 4, 4, 4)]), &twin, slice).1, 0);
    // A record whose levels stop short of the level the view reads is no fit (`t.levels > last`): a plan reading level 1.
    let two_levels = Plan { levels: 2, view: Some(ViewFill { lo: 0, hi: slice, base_level: 0, last_level: 1 }), ..twin_plan(&s, F::D32_SFLOAT, 8, 4, 4) };
    assert_eq!(take_first(&picked(vec![r32x4.clone()]), &two_levels, slice).1, 0);
}

#[test]
fn a_colour_texture_plan_still_takes_the_record_of_its_own_format_and_a_depth_plane_is_not_a_colour_record() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    use vk::Format as F;
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let base = s.t.base;
    let slice = 1u64 << 12;
    let picked = |texels: Vec<SavedTexels>| WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: vec![(GuestRange { base, len: 4 * slice }, "target_contents".to_string())] }, texels };
    let rgba16f = record(base, F::R16G16B16A16_SFLOAT, 16, 8, 1, 8);
    let r32x4 = record(base, F::R32_SFLOAT, 8, 4, 4, 4);
    // (5) Must change nothing: an R32_SFLOAT colour plan takes the R32 record through `saved_texels_fit`, the RGBA16F record
    // first; and takes the RGBA16F record when that is its own format, the R32 record first.
    let colour = twin_plan(&s, F::R32_SFLOAT, 8, 4, 4);
    let (names, done, range, regions, _) = take_first(&picked(vec![rgba16f.clone(), r32x4.clone()]), &colour, slice);
    assert_eq!((names, done, range, regions), (Vec::<String>::new(), 4, Some((0, 0)), 4));
    let rgba = twin_plan(&s, F::R16G16B16A16_SFLOAT, 16, 8, 1);
    let (names, done, range, regions, _) = take_first(&picked(vec![r32x4.clone(), rgba16f.clone()]), &rgba, slice);
    assert_eq!((names, done, range, regions), (Vec::<String>::new(), 1, Some((0, 0)), 1));
    // A colour plan of a format that is a depth family's colour class does not take a record by the depth test: a colour R16
    // plan over only the R32 record has no fit.
    assert_eq!(take_first(&picked(vec![r32x4.clone()]), &twin_plan(&s, F::R16_UNORM, 8, 4, 4), slice).1, 0);
    // A depth image (`Made::Depth`) still takes its record as before.
    let depth = Plan { made: Made::Depth, dcc_saved: true, ..twin_plan(&s, F::D32_SFLOAT, 8, 4, 4) };
    let arena = WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: vec![(GuestRange { base, len: 4 * slice }, "target_depth".to_string())] }, texels: vec![rgba16f, r32x4] };
    let (names, done, range, _, _) = take_first(&arena, &depth, slice);
    assert_eq!((names, done, range), (Vec::<String>::new(), 4, Some((0, 0))));
}
