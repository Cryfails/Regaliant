use super::*;

#[test]
fn allwhy_target_decode_keeps_independent_slot_and_plane_errors() {
    use crate::gpu::native_frame::issue::allwhy::Evidence;
    let mut regs = Regs::new();
    set(&mut regs, 0x28808, 1 << 4);
    for slot in 0..2 {
        set(&mut regs, 0x28C60 + slot * 0x3C, 0x100 + slot * 0x100);
        set(&mut regs, color_info_addr(slot), (10 << 2) | (4 << 8));
        set(&mut regs, 0x28EC0 + 4 * slot, 63 << 14 | 63);
    }
    let sibling = color_target_spec(&regs, 1).unwrap();
    let mut clean = Evidence::default();
    assert_eq!(observe_target_spec(&regs, Some(1), &mut clean), Ok(sibling));
    assert!(!clean.has_failure());

    set(&mut regs, color_info_addr(0), (10 << 2) | (4 << 8) | 3);
    set(&mut regs, 0x28C74, (2 << 12) | (1 << 15));
    let mut evidence = Evidence::default();
    let selection = targets::ColorSelect { write_masks: 0xFF, col_format: 0x11, mrt_mask: 3 };
    targets::observe_bound_image_specs(&regs, selection, &mut evidence);
    assert_eq!(color_target_spec(&regs, 0), Err(name::TARGET_ENDIAN));
    // Slot 0 stops at ENDIAN as strict does; its later EQAA field is a research line, not a failing rule (fixm4tgt).
    assert!(evidence.contains(name::TARGET_ENDIAN));
    assert!(!evidence.contains(name::TARGET_MSAA_EQAA));
    let research = format!("research {}: color slot 0: CB_COLOR_ATTRIB.NUM_SAMPLES differs from NUM_FRAGMENTS: after native stop at {}",
        name::TARGET_MSAA_EQAA, name::TARGET_ENDIAN);
    assert!(evidence.reason_lines().contains(&research), "{:#?}", evidence.reason_lines());
    // The sibling slot is its own decision: unchanged.
    assert_eq!(observe_target_spec(&regs, Some(1), &mut Evidence::default()), Ok(sibling));

    // Every bound DB_Z_INFO and DB_STENCIL_INFO format pair maps (S8_UINT alone since covdbz4), so the native stop is the first refused field after
    // the format: DB_DEPTH_VIEW's request; the two disabled backing addresses are research lines after it.
    set(&mut regs, 0x28040, 2 << 16);
    set(&mut regs, 0x28044, 1);
    set(&mut regs, 0x28008, (3 << 26) | 3);
    let mut depth = Evidence::default();
    assert_eq!(depth_target_spec(&regs), Err(name::TARGET_MIP_OUTSIDE_CHAIN));
    assert_eq!(observe_target_spec(&regs, None, &mut depth), Err(name::TARGET_MIP_OUTSIDE_CHAIN));
    // The depth decode stops at the view; the base is a research line after it, and the format is no refusal.
    assert!(depth.contains(name::TARGET_MIP_OUTSIDE_CHAIN));
    assert!(!depth.contains(name::TARGET_ZS_FORMAT));
    assert!(!depth.contains(DEPTH_BASE_UNPROVEN));
    let lines = depth.reason_lines();
    for later in [DEPTH_BASE_UNPROVEN] {
        assert!(lines.iter().any(|l| l.starts_with(&format!("research {later}: depth target: "))
            && l.ends_with(&format!("after native stop at {}", name::TARGET_MIP_OUTSIDE_CHAIN))), "{later}: {lines:#?}");
    }
}

/// The native decode stops at its first refused field; the run-all report keeps every later failing field as a research line after
/// that stop (fixm4tgt: never a failing rule), and the stop is the one failing rule. A clean decode has no research line (must change
/// nothing).
#[test]
fn fixm3b4b_target_decode_labels_findings_after_the_native_stop() {
    use crate::gpu::native_frame::issue::allwhy::Evidence;
    let mut regs = Regs::new();
    set(&mut regs, 0x28808, 1 << 4);
    set(&mut regs, 0x28C60, 0x100);
    set(&mut regs, color_info_addr(0), (10 << 2) | (4 << 8));
    set(&mut regs, 0x28EC0, 63 << 14 | 63);
    let mut clean = Evidence::default();
    assert!(observe_target_spec(&regs, Some(0), &mut clean).is_ok());
    assert!(clean.reason_lines().iter().all(|line| !line.contains("research")), "{:#?}", clean.reason_lines());
    set(&mut regs, color_info_addr(0), (10 << 2) | (4 << 8) | 3);
    set(&mut regs, 0x28C74, (2 << 12) | (1 << 15));
    let mut evidence = Evidence::default();
    assert_eq!(color_target_spec(&regs, 0), Err(name::TARGET_ENDIAN));
    assert_eq!(observe_target_spec(&regs, Some(0), &mut evidence), Err(name::TARGET_ENDIAN));
    let lines = evidence.reason_lines();
    let failures: Vec<_> = lines.iter().filter(|line| line.starts_with("failure ")).collect();
    assert_eq!(failures.len(), 1, "{lines:#?}");
    assert!(failures[0].starts_with(&format!("failure {} ", name::TARGET_ENDIAN)) && !failures[0].contains("research"), "{lines:#?}");
    assert!(lines.iter().any(|line| line.starts_with(&format!("research {}: ", name::TARGET_MSAA_EQAA))
        && line.ends_with(&format!("after native stop at {}", name::TARGET_ENDIAN))), "{lines:#?}");
}

/// fixm4tgt: every early refusal of the target decode (colour ENDIAN, colour format, colour view, colour EQAA, depth format, depth view)
/// gives the run-all decode strict's result and exactly one failing rule, that stop; every other line past it is research or not
/// evaluated. A clean colour and a clean depth decode are strict's spec with no failing rule and no research (must change nothing).
#[test]
fn fixm4tgt_target_decode_seals_only_the_native_stop() {
    use crate::gpu::native_frame::issue::allwhy::Evidence;
    let clean_color = || {
        let mut regs = Regs::new();
        set(&mut regs, 0x28808, 1 << 4);
        set(&mut regs, 0x28C60, 0x100);
        set(&mut regs, color_info_addr(0), (10 << 2) | (4 << 8));
        set(&mut regs, 0x28EC0, 63 << 14 | 63);
        regs
    };
    let check = |regs: &Regs, slot: Option<u32>| {
        let strict = match slot { Some(slot) => color_target_spec(regs, slot), None => depth_target_spec(regs) };
        let mut evidence = Evidence::default();
        let observed = observe_target_spec(regs, slot, &mut evidence);
        assert_eq!(observed, strict);
        let lines = evidence.reason_lines();
        let failures: Vec<_> = lines.iter().filter(|line| line.starts_with("failure ")).collect();
        match strict {
            Ok(_) => assert!(failures.is_empty() && !lines.iter().any(|line| line.starts_with("research ")), "{lines:#?}"),
            Err(stop) => {
                assert_eq!(failures.len(), 1, "{lines:#?}");
                assert!(failures[0].starts_with(&format!("failure {stop} ")), "{lines:#?}");
                for line in lines.iter().filter(|line| line.starts_with("research ")) {
                    assert!(line.ends_with(&format!("after native stop at {stop}")), "{line}");
                }
            }
        }
        strict
    };
    assert!(check(&clean_color(), Some(0)).is_ok());
    // ENDIAN, with EQAA and the metadata rule broken after it.
    let mut regs = clean_color();
    set(&mut regs, color_info_addr(0), (10 << 2) | (4 << 8) | 3 | (1 << 13));
    set(&mut regs, 0x28C74, (2 << 12) | (1 << 15));
    assert_eq!(check(&regs, Some(0)), Err(name::TARGET_ENDIAN));
    // The format (SRGB 8-bit, refused by the table) with a reversed view after it.
    let mut regs = clean_color();
    set(&mut regs, color_info_addr(0), (1 << 2) | (6 << 8));
    set(&mut regs, 0x28C6C, 3);
    assert!(check(&regs, Some(0)).is_err());
    // The view (MIP_LEVEL) with EQAA after it.
    let mut regs = clean_color();
    set(&mut regs, 0x28C6C, 1 << 26);
    set(&mut regs, 0x28C74, (2 << 12) | (1 << 15));
    assert_eq!(check(&regs, Some(0)), Err(name::TARGET_MIP_OUTSIDE_CHAIN));
    // EQAA alone.
    let mut regs = clean_color();
    set(&mut regs, 0x28C74, (2 << 12) | (1 << 15));
    assert_eq!(check(&regs, Some(0)), Err(name::TARGET_MSAA_EQAA));
    // Depth: the format (S8_UINT alone maps since covdbz4), then the view and the bases.
    let mut regs = Regs::new();
    set(&mut regs, 0x28040, 2 << 16);
    set(&mut regs, 0x28044, 1);
    set(&mut regs, 0x28008, (3 << 26) | 3);
    assert_eq!(check(&regs, None), Err(name::TARGET_MIP_OUTSIDE_CHAIN));
    // Depth: the view (MIPID) first.
    let mut regs = Regs::new();
    set(&mut regs, 0x28040, 3 | (27 << 4));
    set(&mut regs, 0x28048, 0x100);
    set(&mut regs, 0x2801C, 63 | (63 << 16));
    set(&mut regs, 0x28008, 1 << 26);
    assert_eq!(check(&regs, None), Err(name::TARGET_MIP_OUTSIDE_CHAIN));
    // Depth must change nothing: the same target with a clean view.
    set(&mut regs, 0x28008, 0);
    assert_eq!(check(&regs, None), depth_target_spec(&regs));
}

#[test]
fn color_target_from_cb_registers() {
    let mut r = Regs::new();
    // Slot 1: RGBA16F (format 12, float 7), base 0x10bf900000 >> 8, 3840x2160, swizzle mode 27, DCC.
    let slot = 1u32;
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28E40 + 4 * slot, 0);
    set(&mut r, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8) | (1 << 28));
    set(&mut r, 0x28EC0 + 4 * slot, (3839 << 14) | 2159);
    set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    // The slot's DCC has a base (a DCC with none is `target_base_unproven:dcc`, `colorproof.rs`), laid after the colour plane.
    set(&mut r, 0x28C94 + 0x3C * slot, 0x10ea_7f80_00u64.wrapping_shr(8) as u32);
    let t = color_target_spec(&r, slot).unwrap();
    assert_eq!(t, TargetSpec { base: 0x10bf900000, format: vk::Format::R16G16B16A16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact });
    assert_eq!(color_target_spec(&r, 0).unwrap_err(), name::TARGET_UNBOUND);
    assert_eq!(color_target_spec(&r, 8).unwrap_err(), name::TARGET_UNBOUND);
    // A format with no Vulkan format; a mip; an array.
    let info = 0x28C70 + 0x3C * slot;
    set(&mut r, info, (30 << 2) | (7 << 8));
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_FORMAT);
    set(&mut r, info, (12 << 2) | (7 << 8));
    set(&mut r, 0x28C6C + 0x3C * slot, 2 << 26);
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_MIP_OUTSIDE_CHAIN);
    // A 3D surface is a volume (covcb2t2r2a); RESOURCE_TYPE 3 names no image type; a view that ends before it starts.
    set(&mut r, 0x28C6C + 0x3C * slot, 0);
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (2 << 24));
    assert_eq!(color_target_spec(&r, slot).unwrap().form, ColorForm::Volume);
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (3 << 24));
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_VIEW);
    set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    set(&mut r, 0x28C6C + 0x3C * slot, 3 | (1 << 13));
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_VIEW);
}

#[test]
fn colour_target_refuses_endian_and_unproven_srgb_formats() {
    let mut r = Regs::new();
    let slot = 1u32;
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
    set(&mut r, 0x28EC0 + 4 * slot, (63 << 14) | 31);
    set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    let info = 0x28C70 + 0x3C * slot;
    // ENDIAN 2 is refused whatever the format; ENDIAN 0 is as before.
    set(&mut r, info, (10 << 2) | (6 << 8) | 2);
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_ENDIAN);
    set(&mut r, info, (10 << 2) | (6 << 8));
    assert_eq!(color_target_spec(&r, slot).unwrap().format, vk::Format::R8G8B8A8_SRGB);
    // SRGB number type on the 8 and 8_8 formats: the gfx10 image formats 8_SRGB (128) and 8_8_SRGB (129) are R8_SRGB and R8G8_SRGB (covcb;
    // a device that offers no COLOR_ATTACHMENT for either stops where the image is made, `image_format_usage_not_offered`).
    for (fmt, want) in [(1u32, vk::Format::R8_SRGB), (3, vk::Format::R8G8_SRGB)] {
        set(&mut r, info, (fmt << 2) | (6 << 8));
        assert_eq!(color_target_spec(&r, slot).unwrap().format, want, "format {fmt}");
    }
    // The same formats with another number type are as before.
    set(&mut r, info, (1 << 2) | (4 << 8));
    assert_eq!(color_target_spec(&r, slot).unwrap().format, vk::Format::R8_UINT);
}

#[test]
fn depth_target_with_stencil_needs_the_float_z_format() {
    // The held format is the device's (`depth_formats::held`): this test asks the guest's own formats of a device that offers them all, not
    // of whatever device report the process has (one without D16_UNORM_S8_UINT holds that guest as a D32 with stencil, covdbz4).
    crate::gpu::native_frame::images::depth_formats::with_made_up_offer(crate::gpu::native_frame::images::depth_formats::DepthOffer::ALL, depth_target_with_stencil_formats);
}

fn depth_target_with_stencil_formats() {
    let mut r = Regs::new();
    set(&mut r, 0x28048, 0x10d2_9600);
    set(&mut r, 0x2804C, 0x10c9_8600);
    set(&mut r, 0x2801C, 1919 | (1079 << 16));
    set(&mut r, 0x28044, 1);
    // Z_32_FLOAT (3) with stencil is D32S8; Z_16 (1) with stencil is D16S8 (covdbz2); Z_24 (2) with stencil is D24S8; FORMAT 0 with stencil (S8
    // alone, no depth plane) is S8_UINT (covdbz4).
    set(&mut r, 0x28040, 0x183);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D32_SFLOAT_S8_UINT);
    set(&mut r, 0x28040, 0x181);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D16_UNORM_S8_UINT);
    set(&mut r, 0x28040, 0x182);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D24_UNORM_S8_UINT);
    set(&mut r, 0x28040, 0x180);
    let alone = depth_target_spec(&r).unwrap();
    assert_eq!((alone.format, alone.has_depth(), alone.stencil), (vk::Format::S8_UINT, false, true));
    // Without stencil, Z_16 is still D16.
    set(&mut r, 0x28040, 0x181);
    set(&mut r, 0x28044, 0);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D16_UNORM);
}

#[test]
fn colour_slots_on_one_array_share_its_layers() {
    // The title's G3: slots 1 to 3 are slices 1, 2, 3 of one R32_UINT surface (CB_COLORn_VIEW = start | max << 13).
    let mut r = Regs::new();
    for slot in 1..=3u32 {
        set(&mut r, 0x28C60 + 0x3C * slot, 0x10d9_0400);
        set(&mut r, 0x28C70 + 0x3C * slot, (4 << 2) | (4 << 8));
        set(&mut r, 0x28C6C + 0x3C * slot, slot | (slot << 13));
        set(&mut r, 0x28EC0 + 4 * slot, (3839 << 14) | 2159);
        set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    }
    for slot in 1..=3u32 {
        let t = color_target_spec(&r, slot).unwrap();
        assert_eq!((t.base, t.format, t.layers, t.slice, t.slice_count), (0x10d9040000, vk::Format::R32_UINT, 4, slot, 1), "slot {slot}");
    }
}

#[test]
fn depth_target_from_db_registers() {
    let mut r = Regs::new();
    assert_eq!(depth_target_spec(&r).unwrap_err(), name::TARGET_UNBOUND);
    // D32 float, swizzle mode 24 (bits 8:4 of 0x183), HTILE on, 1920x1080, base 0x10d2960000.
    set(&mut r, 0x28040, 0xa000_0183);
    set(&mut r, 0x28048, 0x10d2_9600u32 >> 0);
    set(&mut r, 0x28068, 0);
    set(&mut r, 0x2801C, 1919 | (1079 << 16));
    let t = depth_target_spec(&r).unwrap();
    assert_eq!((t.format, t.width, t.height, t.sw_mode, t.compressed, t.stencil), (vk::Format::D32_SFLOAT, 1920, 1080, 24, true, false));
    assert_eq!(t.stencil_base, 0, "no stencil bound: no stencil plane");
    // Stencil bound: D32 with S8, its plane at DB_STENCIL_READ_BASE (the title's 0x10c9860000 = 0x10c98600 << 8).
    set(&mut r, 0x28044, 1);
    set(&mut r, 0x2804C, 0x10c9_8600);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D32_SFLOAT_S8_UINT);
    assert_eq!(depth_target_spec(&r).unwrap().stencil_base, 0x10c9860000);
    // A slice other than the first is not modelled.
    set(&mut r, 0x28008, 1);
    assert_eq!(depth_target_spec(&r).unwrap_err(), name::TARGET_VIEW);
}

#[test]
fn the_memory_a_surface_covers_counts_every_array_slice_and_names_what_it_cannot_size() {
    use super::super::compute::GuestRange;
    // good(): one 64 KiB slice at base 0x1000_0000.
    assert_eq!(texture_bytes(&good()), Ok(GuestRange { base: 0x1000_0000, len: 64 * 1024 }));
    // Mode 27 (the game's own record), four slices: the layout models the slice XOR, the extent is four slices.
    let one = SurfaceDesc { sw_mode: 27, format: 56, width: 256, height: 256, levels: 1, slices: 1, linear_pitch: None };
    let four = SurfaceDesc { slices: 4, ..one };
    assert_eq!(NativeLayout::for_game(&four).unwrap().slice_size, NativeLayout::for_game(&one).unwrap().slice_size);
    let slice = NativeLayout::for_game(&one).unwrap().slice_size;
    assert_eq!(extent_bytes(&four), Ok(4 * slice));
    // Every XOR mode with a pattern table takes the chip's one pipe input (`detile::game_pipes`), so mode 25 (64 KiB S_X, no game record of its
    // own) is sized by its layout like mode 27; a mode with no pattern table has no extent, by the layout's own name.
    let s_x = SurfaceDesc { sw_mode: 25, ..one };
    assert_eq!(extent_bytes(&s_x), NativeLayout::for_game(&s_x).map(|l| l.slice_size).map_err(|r| r.name()));
    assert_eq!(extent_bytes(&s_x), Ok(slice));
    assert_eq!(extent_bytes(&SurfaceDesc { sw_mode: 23, ..one }), Err("swizzle_mode_not_on_chip"));
    // A T# that is a volume has its own sizing (`a_volume_is_sized_by_the_thick_block_of_the_address_library`): 64x32 and
    // one slice round up to 64x32x16 elements of 4 bytes.
    assert_eq!(texture_bytes(&with(3, (good()[3] & 0x0fff_ffff) | (10 << 28))), Ok(GuestRange { base: 0x1000_0000, len: 64 * 32 * 16 * 4 }));
    // A 1D type in a mode outside the 1D mask (covdesc2t R6): the texture's own refusal.
    assert_eq!(texture_bytes(&with(3, (good()[3] & 0x0fff_ffff) | (8 << 28))), Err(name::TEXTURE_1D_LAYOUT));
    // A colour target: the base and the layout of its registers' size (3840x2160 RG16F in mode 27 pads to 128x128 blocks).
    let t = TargetSpec { base: 0x10d0980000, format: vk::Format::R16G16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: false, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
    assert_eq!(target_bytes(&t, false), Ok(GuestRange { base: 0x10d0980000, len: 3840 * 2176 * 4 }));
    // The stencil plane: one byte a texel, its own base and mode.
    let t = TargetSpec { format: vk::Format::D32_SFLOAT_S8_UINT, ..t };
    assert_eq!(stencil_bytes(&t, 27 << 4 | 1, 0x10e0000000).map(|r| r.base), Ok(0x10e0000000));
}

#[test]
fn a_stencil_fill_must_cover_every_sample_and_layer() {
    let mut regs = Regs::new();
    let plane = 0x30_0000;
    set(&mut regs, 0x28008, 1 << 13);
    set(&mut regs, 0x2801C, 255 | (255 << 16));
    set(&mut regs, 0x28048, 0x10_0000 >> 8);
    set(&mut regs, 0x2804C, (plane >> 8) as u32);
    for swizzle in [24, 27] {
        let sinfo = 1 | (swizzle << 4) | (1 << 29);
        set(&mut regs, 0x28044, sinfo);
        for log_samples in 0..4 {
            set(&mut regs, 0x28040, 3 | (log_samples << 2) | (1 << 29));
            let target = depth_target_spec(&regs).unwrap();
            let range = stencil_bytes(&target, sinfo, plane).unwrap();
            assert_eq!(range.len, 2 * 256 * 256 * (1 << log_samples));
            assert_eq!(target.stencil_fill(&[(plane, plane + range.len - 1, 0x80)], Some(range), 2), None);
            assert_eq!(target.stencil_fill(&[(plane, plane + range.len, 0x80)], Some(range), 2), Some(0x80));
        }
    }
    let target = depth_target_spec(&regs).unwrap();
    assert_eq!(stencil_bytes(&target, 1, plane), Err("detile_msaa_unmodeled"));
}

#[test]
fn modeled_slice_xor_keeps_the_surface_extent() {
    // An array of 4 slices of 3840x2160 R32_UINT in 64 KiB R_X (mode 27): the layout models the slice XOR, one slice is
    // 0x1fe0000 bytes, the stride of the game's own four fills of it, and no refusal is left to take an extent from.
    let desc = SurfaceDesc { sw_mode: 27, format: 56, width: 3840, height: 2160, levels: 1, slices: 4, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc);
    assert_eq!(layout.as_ref().unwrap().slice_size, 0x1fe0000);
    assert_eq!(slice_extent(&layout, &desc), None);
    assert_eq!(extent_bytes(&desc), Ok(4 * 0x1fe0000));
    // One slice has a layout: no extent is needed from the refusal. A mode with no table keeps its own refusal.
    let one = SurfaceDesc { slices: 1, ..desc };
    assert_eq!(slice_extent(&NativeLayout::for_game(&one), &one), None);
    let unmapped = SurfaceDesc { sw_mode: 3, ..desc };
    let layout = NativeLayout::for_game(&unmapped);
    assert!(layout.is_err() && layout.as_ref().unwrap_err() != &Refusal::SliceXorUnmodeled);
    assert_eq!(slice_extent(&layout, &unmapped), None);
    // Four fills of one slice each, side by side, are one fill over the whole array.
    let mut s = NativeImages::new();
    let base = 0x10_d904_0000u64;
    for i in 0..4 {
        s.fills_add(base + i * 0x1fe0000, base + (i + 1) * 0x1fe0000, 0);
    }
    assert_eq!(s.fill_over(base, base + 4 * 0x1fe0000), Some(0));
}

#[test]
fn a_targets_metadata_is_read_from_the_registers_the_game_sets() {
    // The title's 4K RGBA16F colour target (slot 1: swizzle 27, DCC, DCC_PIPE_ALIGNED) and its HTILE-enabled 1024x512
    // depth target (DB_Z_INFO 0xa0000183, DB_HTILE_SURFACE.PIPE_ALIGNED): the sizes the game's own fills have.
    let mut r = Regs::new();
    let slot = 1u32;
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8) | (1 << 28));
    set(&mut r, 0x28EC0 + 4 * slot, (3839 << 14) | 2159);
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (1 << 24) | (1 << 30));
    set(&mut r, 0x28C94 + 0x3C * slot, 0x10ea_7f80_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28C8C + 0x3C * slot, 0x1234);
    let t = color_target_spec(&r, slot).unwrap();
    let m = dcc_bind(&r, slot, &t);
    assert_eq!((m.base, m.size), (0x10ea7f8000, Ok(0x48000)));
    assert!(matches!(m.kind, MetaKind::Dcc { comp_swap: 0, words: [0x1234, 0], shared: false }));
    // A second slot on the same DCC with another image: the clear's image is not known.
    set(&mut r, 0x28C60, 0x10c1_2500_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28C70, (12 << 2) | (7 << 8) | (1 << 28));
    set(&mut r, 0x28C94, 0x10ea_7f80_00u64.wrapping_shr(8) as u32);
    assert!(matches!(dcc_bind(&r, slot, &t).kind, MetaKind::Dcc { shared: true, .. }));
    // Without the pipe alignment bit addrlib's metadata block is `Min(64 KiB block, 12)`: 4 KiB, the pipe aligned size here.
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (1 << 24));
    assert_eq!(dcc_bind(&r, slot, &t).size, Ok(0x48000));
    // A 3D resource of the thin 64KB_R_X mode is the 2D rule over its slices (addrlib `HwlComputeDccInfo`: `IsThick` is false for it, so `compressBlkDepth`
    // is 1 and the extent repeats per slice; `dccextent` tests the rule). This target has one slice, so it is the same 0x48000. A RESOURCE_TYPE no
    // image type names (3) stays unproven.
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (2 << 24) | (1 << 30));
    assert_eq!(dcc_bind(&r, slot, &t).size, Ok(0x48000));
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (3 << 24) | (1 << 30));
    assert_eq!(dcc_bind(&r, slot, &t).size, Err(metaclear::name::EXTENT_UNPROVEN));

    let mut r = Regs::new();
    set(&mut r, 0x28048, 0x1102_5900);
    set(&mut r, 0x2801C, 1023 | (511 << 16));
    set(&mut r, 0x28040, 0xa000_0183);
    set(&mut r, 0x28014, 0x1102_7900);
    set(&mut r, 0x28ABC, 1 << 18);
    set(&mut r, 0x2802C, 0.5f32.to_bits());
    set(&mut r, 0x28028, 0x77);
    set(&mut r, 0x28044, 1 << 29);
    let t = depth_target_spec(&r).unwrap();
    assert!(t.compressed);
    let m = htile_bind(&r, &t);
    assert_eq!((m.base, m.size), (0x1102790000, Ok(0x8000)));
    assert!(matches!(m.kind, MetaKind::Htile { depth_bits: 0x3F00_0000, stencil_clear: 0x77, tile_stencil_disabled: true }));
    set(&mut r, 0x28ABC, 0);
    assert_eq!(htile_bind(&r, &t).size, Err(metaclear::name::EXTENT_UNPROVEN));
}

#[test]
fn a_draw_that_was_not_recorded_voids_the_pending_metadata_fills_of_the_targets_it_would_have_written() {
    // The registers of the metadata test above: colour slot 1 (DCC 0x10ea7f8000 + 0x48000) and the HTILE depth target
    // (0x1102790000 + 0x8000).
    let mut r = Regs::new();
    let slot = 1u32;
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8) | (1 << 28));
    set(&mut r, 0x28EC0 + 4 * slot, (3839 << 14) | 2159);
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (1 << 24) | (1 << 30));
    set(&mut r, 0x28C94 + 0x3C * slot, 0x10ea_7f80_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28048, 0x1102_5900);
    set(&mut r, 0x2801C, 1023 | (511 << 16));
    set(&mut r, 0x28040, 0xa000_0183);
    set(&mut r, 0x28014, 0x1102_7900);
    set(&mut r, 0x28ABC, 1 << 18);
    let (dlo, dsize, hlo, hsize) = (0x10ea_7f80_00u64, 0x48000u64, 0x11_0279_0000u64, 0x8000u64);
    // The one rule: the extent of the metadata a target that binds voids (`MetaBind::void_range`).
    assert_eq!(color_meta_write_void(&r, slot), Some((dlo, dlo + dsize)));
    assert_eq!(depth_meta_write_void(&r), Some((hlo, hlo + hsize)));
    let filled = || {
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: dlo, len: dsize }, 0x1234_5678);
        s.meta_filled(GuestRange { base: hlo, len: hsize }, 0x9abc_def0);
        s.meta_filled(GuestRange { base: dlo + dsize, len: 0x100 }, 0x1111_1111);
        s
    };
    // The colour target: its DCC fill is gone, the HTILE fill and a fill just past the DCC stay.
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &r, Some(slot));
    assert_eq!(s.refills.meta.find(dlo, dlo + dsize), metaclear::Found::None);
    assert_ne!(s.refills.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    assert_ne!(s.refills.meta.find(dlo + dsize, dlo + dsize + 0x100), metaclear::Found::None);
    // The depth target: its HTILE fill is gone, the DCC fill stays.
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &r, None);
    assert_eq!(s.refills.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    assert_ne!(s.refills.meta.find(dlo, dlo + dsize), metaclear::Found::None);
    // A target whose spec the registers do not prove (a chain longer than 3840 x 2160 holds: MAX_MIP 12 is 13 levels, `target_mip_chain_past_extent`):
    // voided from its metadata base on, as far as any fill goes (the HTILE fill lies above it).
    let mut bad = r.clone();
    set(&mut bad, 0x28EC0 + 4 * slot, (3839 << 14) | 2159 | (12 << 28));
    assert!(color_target_spec(&bad, slot).is_err());
    assert_eq!(color_meta_write_void(&bad, slot), Some((dlo, u64::MAX)));
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &bad, Some(slot));
    assert_eq!(s.refills.meta.find(dlo, dlo + dsize + 0x100), metaclear::Found::None);
    assert_eq!(s.refills.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    // Where it must change nothing: a slot with no target, a target without DCC or HTILE, and no pending fill.
    assert_eq!(color_meta_write_void(&r, 0), None);
    let mut plain = r.clone();
    set(&mut plain, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8));
    set(&mut plain, 0x28040, 0x0000_0183);
    assert_eq!((color_meta_write_void(&plain, slot), depth_meta_write_void(&plain)), (None, None));
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &plain, Some(slot));
    ImageStore::unrun_target_write(&mut s, &plain, None);
    ImageStore::unrun_target_write(&mut s, &r, Some(0));
    assert_ne!(s.refills.meta.find(dlo, dlo + dsize), metaclear::Found::None);
    assert_ne!(s.refills.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    let mut s = NativeImages::new();
    ImageStore::unrun_target_write(&mut s, &r, Some(slot));
    assert!(s.refills.meta.is_empty());
}


/// A multisampled colour target: CB_COLORn_ATTRIB NUM_SAMPLES (bits 14:12) and NUM_FRAGMENTS (16:15) are each the log2 of the count; equal, the target has
/// that many samples; unequal (EQAA) it is a named refusal (FAST_CLEAR and COMPRESSION are `covcb2m_spec_flags_every_sample_count`'s). A one-sample
/// target is as it was.
#[test]
fn a_multisampled_color_target_names_its_samples_and_refuses_eqaa() {
    let slot = 2u32;
    let base_regs = || {
        let mut r = Regs::new();
        set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
        set(&mut r, 0x28C70 + 0x3C * slot, (10 << 2) | (0 << 8));
        set(&mut r, 0x28EC0 + 4 * slot, (127 << 14) | 63);
        set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
        r
    };
    let attrib = 0x28C74 + 0x3C * slot;
    assert_eq!(color_target_spec(&base_regs(), slot).unwrap().samples, 1);
    for log2 in 1u32..=3 {
        let mut r = base_regs();
        set(&mut r, attrib, (log2 << 12) | (log2 << 15));
        let t = color_target_spec(&r, slot).unwrap();
        assert_eq!((t.samples, t.width, t.height), (1 << log2, 128, 64), "log2 {log2}");
        assert_eq!(target_bytes(&t, false).unwrap().len, NativeLayout::for_game_msaa(&SurfaceDesc { sw_mode: 27, format: 56, width: 128, height: 64, levels: 1, slices: 1, linear_pitch: None }, 1 << log2).unwrap().slice_size);
    }
    // More samples than fragments (EQAA): the fragment planes are not the samples.
    let mut r = base_regs();
    set(&mut r, attrib, (3 << 12) | (2 << 15));
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_MSAA_EQAA);
}

/// A multisampled depth target: DB_Z_INFO NUM_SAMPLES (bits 3:2) is the log2 of the count.
#[test]
fn a_multisampled_depth_target_reads_db_z_info_samples() {
    for log2 in 0u32..=3 {
        let mut r = Regs::new();
        set(&mut r, 0x28040, 3 | (log2 << 2) | (24 << 4));
        set(&mut r, 0x28048, 0x10d2_9600);
        set(&mut r, 0x2801C, 1919 | (1079 << 16));
        assert_eq!(depth_target_spec(&r).unwrap().samples, 1 << log2, "log2 {log2}");
    }
}

/// A bound depth (and stencil) target of the game's own shape: 3840x2160, Z_32_FLOAT with stencil, 64 KiB Z_X for both planes, the
/// depth plane, the stencil plane and the HTILE laid end to end (the title, 1-1 and 4-2 words), HTILE on and PIPE_ALIGNED.
fn game_depth() -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x2801C, 0x086F_0EFF);
    set(&mut r, 0x28040, 0xA000_0183);
    set(&mut r, 0x28044, 0x2000_0181);
    set(&mut r, 0x28048, 0x10C7_8800);
    set(&mut r, 0x2804C, 0x10C9_8600);
    set(&mut r, 0x28014, 0x10CA_0D00);
    set(&mut r, 0x28ABC, 0x0004_0000);
    r
}

/// Rows L1-im1-0299 and 0314: a bound plane's base is non-zero and on its swizzle block (addrlib baseAlign = the block size of the
/// mode: 256 B, 4 KiB or 64 KiB). Every value of the swizzle-mode field, for the depth plane and for the stencil plane, with a base
/// that is zero, one that is on a smaller block only, and one on a 64 KiB block.
#[test]
fn a_plane_base_must_be_non_zero_and_on_its_swizzle_block() {
    // The game's own target changes nothing.
    assert!(depth_target_spec(&game_depth()).is_ok());
    let block = |sw: u32| -> Option<u64> {
        match sw {
            1..=3 => Some(256),
            4..=7 | 20..=23 => Some(4096),
            8..=11 | 16..=19 | 24..=27 => Some(65536),
            _ => None,
        }
    };
    for sw in 0..32u32 {
        // Depth plane in mode `sw`, no stencil, no HTILE, a base register value (the base is the register << 8).
        let depth_only = |reg: u32| {
            let mut r = Regs::new();
            set(&mut r, 0x2801C, 63 | (63 << 16));
            set(&mut r, 0x28040, 3 | (sw << 4));
            set(&mut r, 0x28048, reg);
            depth_target_spec(&r)
        };
        assert_eq!(depth_only(0).unwrap_err(), DEPTH_BASE_UNPROVEN, "mode {sw}: base 0");
        for (reg, base) in [(0x01u32, 0x100u64), (0x10, 0x1000), (0x100, 0x1_0000), (0x180, 0x1_8000)] {
            let ok = block(sw).is_none_or(|b| base % b == 0);
            let got = depth_only(reg);
            assert_eq!(got.is_ok(), ok, "mode {sw} base {base:#x}");
            if !ok {
                assert_eq!(got.unwrap_err(), DEPTH_BASE_UNPROVEN, "mode {sw} base {base:#x}");
            }
        }
        // The stencil plane with its own mode (DB_STENCIL_INFO bits 8:4), the depth plane on a 64 KiB base.
        let with_stencil = |reg: u32| {
            let mut r = Regs::new();
            set(&mut r, 0x2801C, 63 | (63 << 16));
            set(&mut r, 0x28040, 3 | (24 << 4));
            set(&mut r, 0x28044, 1 | (sw << 4));
            set(&mut r, 0x28048, 0x1000);
            set(&mut r, 0x2804C, reg);
            depth_target_spec(&r)
        };
        assert_eq!(with_stencil(0).unwrap_err(), DEPTH_BASE_UNPROVEN, "stencil mode {sw}: base 0");
        for (reg, base) in [(0x01u32, 0x100u64), (0x10, 0x1000), (0x100, 0x1_0000), (0x180, 0x1_8000)] {
            let ok = block(sw).is_none_or(|b| base % b == 0);
            let got = with_stencil(reg);
            assert_eq!(got.is_ok(), ok, "stencil mode {sw} base {base:#x}");
        }
    }
    // Stencil on with both bases 0 (the old core's StencilUnproven), and a zero depth base with a stencil plane that is bound.
    let mut r = game_depth();
    set(&mut r, 0x28048, 0);
    set(&mut r, 0x2804C, 0);
    assert_eq!(depth_target_spec(&r).unwrap_err(), DEPTH_BASE_UNPROVEN);
    // The high words count: a base above 4 GiB on a block is a base; one bit of BASE_HI moves nothing off the block.
    let mut r = game_depth();
    set(&mut r, 0x28068, 0x11);
    set(&mut r, 0x28048, 0x1000_0000);
    assert_eq!(depth_target_spec(&r).unwrap().base, (0x1000_0000u64 << 8) | (0x11u64 << 40));
    // Named refusals that were there come first: a view of a later mip is still `target_view_unmodeled`; Z_24 alone maps since covdbz3, so with
    // its base unproven the base is what is refused.
    let mut r = game_depth();
    set(&mut r, 0x28048, 0);
    set(&mut r, 0x28008, 2 << 26);
    assert_eq!(depth_target_spec(&r).unwrap_err(), name::TARGET_MIP_OUTSIDE_CHAIN);
    let mut r = game_depth();
    set(&mut r, 0x28048, 0);
    set(&mut r, 0x28040, 0xA000_0182);
    set(&mut r, 0x28044, 0x2000_0180);
    assert_eq!(depth_target_spec(&r).unwrap_err(), DEPTH_BASE_UNPROVEN);
}

/// Row L1-im1-0327: the depth plane, the stencil plane and the HTILE of one target are disjoint memory. The game's own target lays
/// them exactly end to end (depth 0x10c7880000 + 0x1fe0000 = the stencil base, + 0x870000 = the HTILE base), which is no overlap.
#[test]
fn the_depth_stencil_and_htile_ranges_of_a_target_must_not_overlap() {
    use super::super::target_spec::depthproof::ranges_overlap;
    let r = game_depth();
    // The sizes the game's own layout has.
    let t = depth_target_spec(&r).unwrap();
    assert_eq!(target_bytes(&t, true).unwrap().len, 0x1fe_0000);
    assert_eq!(stencil_bytes(&t, 0x181, t.stencil_base).unwrap().len, 0x87_0000);
    assert_eq!(metaclear::htile_size(t.width, t.height, t.layers, t.sw_mode, true), Ok(0xa_0000));
    // Each pair, moved one 64 KiB block into the other: refused by name; moved one block apart: nothing.
    let moved = |addr: u32, reg: u32| {
        let mut r = game_depth();
        set(&mut r, addr, reg);
        depth_target_spec(&r)
    };
    // Stencil base inside the depth plane; depth base inside the stencil plane.
    assert_eq!(moved(0x2804C, 0x10C9_8500).unwrap_err(), DEPTH_RANGES_OVERLAP);
    assert_eq!(moved(0x28048, 0x10C7_8900).unwrap_err(), DEPTH_RANGES_OVERLAP);
    // HTILE base inside the stencil plane, inside the depth plane, and one block before its end.
    assert_eq!(moved(0x28014, 0x10C9_8700).unwrap_err(), DEPTH_RANGES_OVERLAP);
    assert_eq!(moved(0x28014, 0x10C7_8800).unwrap_err(), DEPTH_RANGES_OVERLAP);
    assert_eq!(moved(0x28014, 0x10CA_0C00).unwrap_err(), DEPTH_RANGES_OVERLAP);
    // The depth plane over the HTILE: a depth plane that ends one block into the HTILE (its base moved up by 2 blocks with the stencil far away).
    let mut r = game_depth();
    set(&mut r, 0x2804C, 0x1100_0000);
    set(&mut r, 0x28048, 0x10C9_E000 + 0x100);
    assert_eq!(depth_target_spec(&r).unwrap_err(), DEPTH_RANGES_OVERLAP);
    // The same planes one block apart (a gap) or in another order are no overlap: HTILE first, then depth, then stencil.
    let mut r = game_depth();
    set(&mut r, 0x28014, 0x10C0_0000);
    set(&mut r, 0x28048, 0x10C1_0000);
    set(&mut r, 0x2804C, 0x10C5_0000);
    assert!(depth_target_spec(&r).is_ok());
    // The same words asked again, and another target between: the answer does not depend on the last one asked.
    let bad = moved(0x2804C, 0x10C9_8500);
    assert!(depth_target_spec(&game_depth()).is_ok());
    assert!(depth_target_spec(&game_depth()).is_ok());
    assert_eq!(bad.unwrap_err(), DEPTH_RANGES_OVERLAP);
    assert_eq!(moved(0x2804C, 0x10C9_8500).unwrap_err(), DEPTH_RANGES_OVERLAP);
    // A plane that is not on is not a range: no stencil, no HTILE, whatever the stencil and HTILE words say.
    let mut r = game_depth();
    set(&mut r, 0x28044, 0x2000_0180);
    set(&mut r, 0x2804C, 0x10C7_8900);
    set(&mut r, 0x28040, 0x0000_0183);
    set(&mut r, 0x28014, 0x10C7_8900);
    assert!(depth_target_spec(&r).is_ok());
    // An HTILE whose size is not proven (PIPE_ALIGNED clear) is not compared: its own name is the metadata rule's.
    let mut r = game_depth();
    set(&mut r, 0x28ABC, 0);
    set(&mut r, 0x28014, 0x10C7_8900);
    assert!(depth_target_spec(&r).is_ok());
    // The pure rule: half-open ranges, unknown ranges skipped, three ranges pairwise.
    assert!(!ranges_overlap(&[Some((0, 10)), Some((10, 20)), Some((20, 30))]));
    assert!(ranges_overlap(&[Some((0, 10)), Some((9, 20)), None]));
    assert!(ranges_overlap(&[None, Some((5, 10)), Some((0, 100))]));
    assert!(ranges_overlap(&[Some((0, 10)), None, Some((0, 10))]));
    assert!(!ranges_overlap(&[Some((0, 10)), None, None]));
    assert!(!ranges_overlap(&[None, None, None]));
}

fn colour_target(format: vk::Format, width: u32, height: u32, layers: u32, sw_mode: u32) -> TargetSpec {
    TargetSpec { base: 0x10_0000_0000, format, width, height, layers, slice: 0, slice_count: 1, sw_mode, compressed: false, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact }
}

/// ALIAS-10: every swizzle mode a colour target's registers can name (COLOR_SW_MODE is 5 bits) has a layout or a refusal by the layout's own name,
/// and a linear one (mode 0) has the natural pitch of its width (addrlib `HwlComputeSurfaceInfoLinear`: `PowTwoAlign(width, 256 / elementBytes)`,
/// Mesa `ac_init_cb_surface`: the CB has no pitch register, a custom pitch is a multiple of 256 B in MIP0_WIDTH).
#[test]
fn every_target_sw_mode_has_a_layout_or_a_named_refusal() {
    let formats = [
        (vk::Format::R8_UNORM, 1u32), (vk::Format::R8G8_UNORM, 2), (vk::Format::R8G8B8A8_UNORM, 4),
        (vk::Format::R16G16B16A16_SFLOAT, 8), (vk::Format::R32G32B32A32_SFLOAT, 16),
    ];
    for sw_mode in 0..32u32 {
        for (format, bytes) in formats {
            for layers in [1u32, 6] {
                let t = colour_target(format, 100, 50, layers, sw_mode);
                let desc = target_desc(&t, false).unwrap_or_else(|why| panic!("mode {sw_mode} {format:?}: {why}"));
                let want = 100u32.next_multiple_of(256 / bytes);
                assert_eq!(desc.linear_pitch, (sw_mode == 0).then_some(want), "mode {sw_mode} {format:?}");
                match NativeLayout::for_game(&desc) {
                    Ok(layout) if sw_mode == 0 => {
                        assert!(layout.linear);
                        assert_eq!((layout.mips[0].pitch, layout.slice_size), (want, u64::from(want) * 50 * u64::from(bytes)), "{format:?}");
                        assert_eq!(target_bytes(&t, false).map(|r| r.len), Ok(u64::from(layers) * u64::from(want) * 50 * u64::from(bytes)));
                    }
                    Ok(layout) => assert!(!layout.linear, "mode {sw_mode}"),
                    Err(why) => {
                        // A refusal is the layout's own name: never the missing pitch of a linear mode, never an unmodeled slice term.
                        assert_ne!(why.name(), "detile_linear_pitch_missing", "mode {sw_mode} {format:?}");
                        assert_ne!(why.name(), "detile_slice_xor_unmodeled", "mode {sw_mode} {format:?}");
                        assert!(sw_mode != 0, "the linear mode has a layout");
                    }
                }
            }
        }
    }
    // A width a custom pitch already aligned (a multiple of 256 B) is its own pitch.
    for (format, bytes) in formats {
        let width = 4096 / bytes;
        assert_eq!(target_desc(&colour_target(format, width, 8, 1, 0), false).unwrap().linear_pitch, Some(width));
    }
}

/// Must change nothing: a linear depth target has no source for its layout and refuses by the missing pitch; a tiled colour target's description
/// carries no pitch.
#[test]
fn a_linear_depth_target_and_a_tiled_colour_target_are_as_before() {
    let depth = TargetSpec { format: vk::Format::D32_SFLOAT, ..colour_target(vk::Format::R32_SFLOAT, 100, 50, 1, 0) };
    let desc = target_desc(&depth, true).unwrap();
    assert_eq!(desc.linear_pitch, None);
    assert_eq!(NativeLayout::for_game(&desc).unwrap_err().name(), "detile_linear_pitch_missing");
    assert_eq!(target_bytes(&depth, true), Err("detile_linear_pitch_missing"));
    for sw_mode in [25u32, 27] {
        assert_eq!(target_desc(&colour_target(vk::Format::R16G16B16A16_SFLOAT, 3840, 2160, 1, sw_mode), false).unwrap().linear_pitch, None);
    }
    // A linear multisampled colour target is still refused by the multisample layout.
    let msaa = TargetSpec { samples: 4, ..colour_target(vk::Format::R8G8B8A8_UNORM, 64, 64, 1, 0) };
    assert!(NativeLayout::for_game_msaa(&target_desc(&msaa, false).unwrap(), 4).is_err());
}

/// covcb2m, rows CB_COLORn_INFO FAST_CLEAR and COMPRESSION: every fragment count 1 to 8 with every flag value, DCC on and off: the spec is made, with the
/// samples the attribute says, and `compressed` is DCC or either flag (the guest bytes are the console's compressed storage). Flags off: as it was.
#[test]
fn covcb2m_spec_flags_every_sample_count() {
    let slot = 2u32;
    for log2 in 0u32..=3 {
        for flags in 0u32..4 {
            for dcc in [0u32, 1] {
                let mut r = Regs::new();
                set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
                set(&mut r, 0x28C70 + 0x3C * slot, (10 << 2) | (flags << 13) | (dcc << 28));
                set(&mut r, 0x28C74 + 0x3C * slot, (log2 << 12) | (log2 << 15));
                set(&mut r, 0x28EC0 + 4 * slot, (127 << 14) | 63);
                set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | if dcc != 0 { (1 << 24) | (1 << 30) } else { 0 });
                // Every plane the flags and DCC name has its own base.
                set(&mut r, 0x28C7C + 0x3C * slot, 0x2000_0000);
                set(&mut r, 0x28C84 + 0x3C * slot, 0x2100_0000);
                set(&mut r, 0x28C94 + 0x3C * slot, 0x2200_0000);
                let t = color_target_spec(&r, slot).unwrap_or_else(|e| panic!("log2 {log2} flags {flags} dcc {dcc}: {e}"));
                assert_eq!(t.samples, 1 << log2, "log2 {log2} flags {flags} dcc {dcc}");
                assert_eq!(t.compressed, flags != 0 || dcc != 0, "log2 {log2} flags {flags} dcc {dcc}");
                assert_eq!(dcc_on(&r, slot), dcc != 0);
            }
        }
    }
}

/// covcb2m: an unrun draw through a slot with CMASK or FMASK planes voids a pending fill over each present plane (from its base on), and only then;
/// flags off, a zero base, an unbound slot and a plane no fill reaches change nothing.
#[test]
fn covcb2m_unrun_draw_voids_cmask_fmask_fills() {
    let slot = 1u32;
    let (cmask, fmask) = (0x40_0000_0000u64, 0x41_0000_0000u64);
    let mut r = Regs::new();
    set(&mut r, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8));
    for (flags, want) in [(0u32, [None, None]), (1, [Some((cmask, u64::MAX)), None]), (2, [Some((cmask, u64::MAX)), Some((fmask, u64::MAX))]), (3, [Some((cmask, u64::MAX)), Some((fmask, u64::MAX))])] {
        let mut r = r.clone();
        set(&mut r, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8) | (flags << 13));
        set(&mut r, 0x28C7C + 0x3C * slot, (cmask >> 8) as u32);
        set(&mut r, 0x28E60 + 4 * slot, (cmask >> 40) as u32);
        set(&mut r, 0x28C84 + 0x3C * slot, (fmask >> 8) as u32);
        set(&mut r, 0x28E80 + 4 * slot, (fmask >> 40) as u32);
        assert_eq!(color_aux_write_void(&r, slot), want, "flags {flags}");
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: cmask, len: 0x100 }, 1);
        s.meta_filled(GuestRange { base: fmask, len: 0x100 }, 2);
        s.meta_filled(GuestRange { base: 0x1000, len: 0x100 }, 3);
        ImageStore::unrun_target_write(&mut s, &r, Some(slot));
        assert_eq!(s.refills.meta.find(cmask, cmask + 0x100) == metaclear::Found::None, want[0].is_some(), "flags {flags} cmask fill");
        // A fill below every plane stays.
        assert_ne!(s.refills.meta.find(0x1000, 0x1100), metaclear::Found::None, "flags {flags}");
        // A slot the draw does not bind (FORMAT 0) and a different slot: nothing.
        assert_eq!(color_aux_write_void(&r, 0), [None, None]);
    }
    // A zero base is no address: nothing to void.
    let mut z = r.clone();
    set(&mut z, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8) | (3 << 13));
    assert_eq!(color_aux_write_void(&z, slot), [None, None]);
}

/// A multisampled colour slot with CMASK and FMASK planes, the shape `covcb2m2`'s tests use: 4 samples, 128x64, 64KB_Z_X colour and FMASK, CMASK pipe
/// aligned, 2D, `flags` in INFO (13: FAST_CLEAR, 14: COMPRESSION). CMASK is 1 block of 4096 bytes, FMASK (8 bits a texel, 256x256 block) 0x10000.
fn msaa_aux_regs(slot: u32, flags: u32, cmask: u64, fmask: u64) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
    set(&mut r, 0x28C70 + 0x3C * slot, (10 << 2) | (flags << 13));
    set(&mut r, 0x28C74 + 0x3C * slot, (2 << 12) | (2 << 15));
    set(&mut r, 0x28EC0 + 4 * slot, (127 << 14) | 63);
    set(&mut r, 0x28EE0 + 4 * slot, (24 << 14) | (24 << 19) | (1 << 24) | (1 << 26));
    set(&mut r, 0x28C7C + 0x3C * slot, (cmask >> 8) as u32);
    set(&mut r, 0x28E60 + 4 * slot, (cmask >> 40) as u32);
    set(&mut r, 0x28C84 + 0x3C * slot, (fmask >> 8) as u32);
    set(&mut r, 0x28E80 + 4 * slot, (fmask >> 40) as u32);
    r
}

/// covcb2m2 (plane extents, addrlib `HwlComputeCmaskInfo` and `ComputeFmaskInfo`): a draw's write through a slot with planes voids each plane's own
/// bytes, so a fill just past a plane (a DCC fill above it, say) is kept; a plane whose extent is not proven voids from its base on. Flags off: nothing.
#[test]
fn covcb2m2_unrun_draw_void_is_bounded_to_the_plane() {
    let slot = 3u32;
    let (cmask, fmask) = (0x40_0000_0000u64, 0x41_0000_0000u64);
    for (flags, want) in [(0u32, [None, None]), (1, [Some((cmask, cmask + 0x1000)), None]),
        (2, [Some((cmask, cmask + 0x1000)), Some((fmask, fmask + 0x10000))]), (3, [Some((cmask, cmask + 0x1000)), Some((fmask, fmask + 0x10000))])] {
        let r = msaa_aux_regs(slot, flags, cmask, fmask);
        assert_eq!(color_aux_write_void(&r, slot), want, "flags {flags}");
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: cmask, len: 0x1000 }, 1);
        s.meta_filled(GuestRange { base: cmask + 0x1000, len: 0x100 }, 2);
        s.meta_filled(GuestRange { base: fmask, len: 0x10000 }, 3);
        s.meta_filled(GuestRange { base: fmask + 0x10000, len: 0x100 }, 4);
        ImageStore::unrun_target_write(&mut s, &r, Some(slot));
        let gone = |lo: u64, len: u64| s.refills.meta.find(lo, lo + len) == metaclear::Found::None;
        assert_eq!(gone(cmask, 0x1000), want[0].is_some(), "flags {flags} cmask fill");
        assert_eq!(gone(fmask, 0x10000), want[1].is_some(), "flags {flags} fmask fill");
        assert!(!gone(cmask + 0x1000, 0x100), "flags {flags}: a fill past the CMASK stays");
        assert!(!gone(fmask + 0x10000, 0x100), "flags {flags}: a fill past the FMASK stays");
    }
    // A mode addrlib's size rules do not cover (a 64KB_R_X colour with 4 samples has no Z order CMASK) voids from the base on.
    let mut r = msaa_aux_regs(slot, 3, cmask, fmask);
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (24 << 19) | (1 << 24) | (1 << 26));
    assert_eq!(color_aux_write_void(&r, slot), [Some((cmask, u64::MAX)), Some((fmask, fmask + 0x10000))]);
    // A linear CMASK (CMASK_IS_LINEAR, CMASK_ADDR_TYPE 1) or an unpipe-aligned one is not sized either; CMASK_ADDR_TYPE 0 and 2 are one extent.
    for (bits, sized) in [(1u32 << 19, false), (1 << 29, false), (2 << 29, true), (0, true)] {
        let mut r = msaa_aux_regs(slot, 3, cmask, fmask);
        or_bits(&mut r, 0x28C70 + 0x3C * slot, bits);
        assert_eq!(color_aux_write_void(&r, slot)[0], Some((cmask, if sized { cmask + 0x1000 } else { u64::MAX })), "INFO bits {bits:#x}");
    }
    let mut r = msaa_aux_regs(slot, 3, cmask, fmask);
    set(&mut r, 0x28EE0 + 4 * slot, (24 << 14) | (24 << 19) | (1 << 24));
    assert_eq!(color_aux_write_void(&r, slot)[0], Some((cmask, u64::MAX)));
}

fn or_bits(r: &mut Regs, addr: u32, bits: u32) {
    let word = ctx_reg(r, addr);
    set(r, addr, word | bits);
}

/// covcb2m2: a colour bind with a CMASK or FMASK plane and a pending fill. The FMASK fill (any word) is taken whole and names the image
/// `target_cmask_fmask_fill_unmodeled`; a fill that holds part of the plane `target_meta_fill_partial`; a plane whose extent is not proven the
/// extent's name; the CMASK of a target with no DCC is the clear job's (`color_clear_meta`), not taken here; flags off (the words are not read), a fill past
/// the plane and no pending fill change nothing.
#[test]
fn covcb2m2_pending_fill_on_a_plane() {
    let slot = 2u32;
    let (cmask, fmask, other) = (0x40_0000_0000u64, 0x41_0000_0000u64, 0x1000u64);
    for flags in 0u32..4 {
        let r = msaa_aux_regs(slot, flags, cmask, fmask);
        let t = color_target_spec(&r, slot).unwrap();
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: cmask, len: 0x1000 }, 0xDDDD_DDDD);
        s.meta_filled(GuestRange { base: fmask, len: 0x10000 }, 0x7654_3210);
        s.meta_filled(GuestRange { base: fmask + 0x10000, len: 0x100 }, 7);
        s.meta_filled(GuestRange { base: other, len: 0x100 }, 3);
        s.meta_aux_pending(&r, slot, &t);
        let gone = |base: u64, len: u64| s.refills.meta.find(base, base + len) == metaclear::Found::None;
        assert!(!gone(cmask, 0x1000), "flags {flags}: the CMASK of a target with no DCC is the clear job's");
        assert_eq!(gone(fmask, 0x10000), flags & 2 != 0, "flags {flags} fmask fill");
        assert!(!gone(fmask + 0x10000, 0x100), "flags {flags}: a fill past the FMASK stays");
        assert!(!gone(other, 0x100), "flags {flags}: a fill no plane holds stays");
    }
    // A fill that holds part of the plane is partial; the plane's extent is what a fill is looked up over.
    let r = msaa_aux_regs(slot, 2, cmask, fmask);
    let t = color_target_spec(&r, slot).unwrap();
    let mut s = NativeImages::new();
    s.meta_filled(GuestRange { base: fmask, len: 0x8000 }, 0x7654_3210);
    s.meta_aux_pending(&r, slot, &t);
    assert_eq!(s.refills.meta.find(fmask, fmask + 0x10000), metaclear::Found::None);
    // Nothing pending: nothing happens (and nothing panics on a bound slot of one sample, whose FMASK has no extent).
    let mut one = msaa_aux_regs(slot, 2, cmask, fmask);
    set(&mut one, 0x28C74 + 0x3C * slot, 0);
    set(&mut one, 0x28EE0 + 4 * slot, (27 << 14) | (24 << 19) | (1 << 24) | (1 << 26));
    let t = color_target_spec(&one, slot).unwrap();
    let mut s = NativeImages::new();
    s.meta_aux_pending(&one, slot, &t);
    s.meta_filled(GuestRange { base: fmask, len: 0x100 }, 1);
    s.meta_aux_pending(&one, slot, &t);
    assert_eq!(s.refills.meta.find(fmask, fmask + 0x100), metaclear::Found::None, "an unproven extent takes the fill from the base on");
}

/// covcb2m2: the planes' proven extents are what the overlap rule compares: a DCC base inside the CMASK's bytes overlaps it, one just past it does not,
/// and a plane that is not sized only has its base compared.
#[test]
fn covcb2m2_plane_extents_decide_overlap() {
    let slot = 5u32;
    let colour = 0x10bf_9000u64;
    let mut r = msaa_aux_regs(slot, 2, 0x4000_0000, 0x5000_0000);
    let t = color_target_spec(&r, slot).unwrap();
    assert_eq!(colorproof::proven(&r, slot, &t), Ok(()));
    // The FMASK 0x1000 bytes into the CMASK's 0x1000 would not overlap; 0x800 into it does (a plane with no size would not see it).
    set(&mut r, 0x28C84 + 0x3C * slot, ((0x4000_0000u64 + 0x800) >> 8) as u32);
    assert_eq!(colorproof::proven(&r, slot, &t), Err("target_ranges_overlap:cmask+fmask"));
    set(&mut r, 0x28C84 + 0x3C * slot, ((0x4000_0000u64 + 0x1000) >> 8) as u32);
    assert_eq!(colorproof::proven(&r, slot, &t), Ok(()));
    let _ = colour;
}

/// covcb2m3: the lines `meta_aux_pending` wrote for a plane's fills, in order ("unchanged (...)" or "not cleared (name)").
fn aux_lines(s: &NativeImages, what: &str) -> Vec<String> {
    s.frame_census.fill_lines.iter().filter(|l| l.contains(&format!(" {what} "))).cloned().collect()
}

/// covcb2m3 (FMASK fills): the identity map of the sample count (`0x02` bytes, `0xE4` bytes, `0x76543210`: Mesa `ac_descriptors.h`) means every sample holds its
/// own colour, no change, for the whole plane or a part of it; every other map is a gather of the samples over the pixels of the blocks the fill holds (the
/// image here is one 64 KiB FMASK block: the whole picture); a map over part of a block, a word whose bytes differ and an index no source defines are named.
/// Every fill is taken.
#[test]
fn covcb2m3_fmask_fill_words_every_sample_count() {
    let slot = 1u32;
    let (cmask, fmask) = (0x40_0000_0000u64, 0x41_0000_0000u64);
    for (log2, samples, identity) in [(1u32, 2u32, 0x0202_0202u32), (2, 4, 0xE4E4_E4E4), (3, 8, 0x7654_3210)] {
        let mut r = msaa_aux_regs(slot, 2, cmask, fmask);
        set(&mut r, 0x28C74 + 0x3C * slot, (log2 << 12) | (log2 << 15));
        let t = color_target_spec(&r, slot).unwrap();
        assert_eq!(t.samples, samples);
        assert!(metaclear::fmask_map(identity, samples).unwrap().is_identity());
        let plane = |s: &NativeImages| s.refills.meta.find(fmask, fmask + 0x10000) == metaclear::Found::None;
        // The identity map over the whole plane, and over half of it: no change, no gather.
        for len in [0x10000u64, 0x8000] {
            let mut s = NativeImages::new();
            s.meta_filled(GuestRange { base: fmask, len }, identity);
            let gathers = s.meta_aux_pending(&r, slot, &t);
            assert!(plane(&s) && gathers.is_empty(), "{samples}x len {len:#x}");
            let lines = aux_lines(&s, "fmask");
            assert!(lines.len() == 1 && lines[0].contains("unchanged (identity map)"), "{samples}x {lines:?}");
        }
        // Another map over the whole block: one gather of the picture's pixels (128 by 64), through that map.
        let swapped = if samples == 8 { 0x0123_4567u32 } else if samples == 4 { 0x1B1B_1B1B } else { 0x0101_0101 };
        for word in [0u32, swapped] {
            let mut s = NativeImages::new();
            s.meta_filled(GuestRange { base: fmask, len: 0x10000 }, word);
            let gathers = s.meta_aux_pending(&r, slot, &t);
            assert!(plane(&s));
            assert_eq!(gathers.len(), 1, "{samples}x {word:#x}");
            let g = &gathers[0];
            assert_eq!((g.plane, g.map, g.step, g.rects.clone()), ("fmask", metaclear::fmask_map(word, samples).unwrap(), 1,
                vec![metaclear::AreaRect { layer: 0, x: 0, y: 0, w: 128, h: 64 }]), "{samples}x {word:#x}");
            assert!(aux_lines(&s, "fmask").is_empty(), "the line is written when the gather is recorded");
        }
        // The same map over half a block (covcb2m4): the pixels whose elements lie in those bytes, placed by the FMASK's own swizzle pattern, gathered; the pixels of the
        // other half are not. The two halves together are the whole picture, and the half the picture's pixels are not in is no gather at all.
        let elem = metaclear::fmask_elem_log2(samples);
        let area_in = |lo: u32, hi: u32, gs: &[crate::gpu::native_frame::images::planes::SampleGather]| {
            let mut pixels = std::collections::BTreeSet::new();
            for g in gs {
                for r in &g.rects {
                    for j in 0..r.h {
                        for i in 0..r.w {
                            assert!(pixels.insert((r.x + i * g.step, r.y + j * g.step)), "gathered twice");
                        }
                    }
                }
            }
            let mut want = std::collections::BTreeSet::new();
            for y in 0..64u32 {
                for x in 0..128u32 {
                    let off = crate::gpu::native_frame::metapattern::fmask_blk_offset(elem, x, y, 0).unwrap();
                    if (lo..hi).contains(&off) {
                        want.insert((x, y));
                    }
                }
            }
            assert_eq!(pixels, want, "{samples}x {lo:#x}..{hi:#x}");
            want.len()
        };
        let mut covered = 0;
        for (lo, hi) in [(0u32, 0x8000u32), (0x8000, 0x10000)] {
            let mut s = NativeImages::new();
            s.meta_filled(GuestRange { base: fmask + lo as u64, len: (hi - lo) as u64 }, 0);
            let gathers = s.meta_aux_pending(&r, slot, &t);
            assert!(plane(&s));
            covered += area_in(lo, hi, &gathers);
            let lines = aux_lines(&s, "fmask");
            assert!(lines.is_empty() == !gathers.is_empty() && lines.iter().all(|l| l.contains("unchanged (no pixel of the picture)")), "{samples}x {lines:?}");
        }
        assert_eq!(covered, 128 * 64, "{samples}x");
        // A word of different bytes (2 and 4 samples): each byte is the map of the pixels it lies on, a gather for each lane that is no identity; an index no source defines.
        if samples != 8 {
            let word = if samples == 2 { 0x0300_0102u32 } else { 0xFF00_1BE4 };
            let mut s = NativeImages::new();
            s.meta_filled(GuestRange { base: fmask, len: 0x10000 }, word);
            let gathers = s.meta_aux_pending(&r, slot, &t);
            assert!(plane(&s) && aux_lines(&s, "fmask").is_empty());
            assert_eq!(gathers.len(), 3, "{samples}x lanes 1, 2 and 3 are no identity");
            assert!(gathers.iter().all(|g| g.step == 2 && g.plane == "fmask"));
            // Each lane is every second pixel of every second row of the picture: 64 columns, 32 rows.
            assert!(gathers.iter().all(|g| g.rects == vec![metaclear::AreaRect { layer: 0, x: (g.rects[0].x), y: g.rects[0].y, w: 64, h: 32 }] && g.rects[0].x < 2 && g.rects[0].y < 2));
        }
        let bad: &[(u32, &str)] = match samples {
            2 => &[(0x0404_0404, metaclear::name::FMASK_CODE_UNNAMED), (0x0202_0204, metaclear::name::FMASK_CODE_UNNAMED)],
            4 => &[],
            _ => &[(0x7654_3218, metaclear::name::FMASK_CODE_UNNAMED)],
        };
        for &(word, why) in bad {
            let mut s = NativeImages::new();
            s.meta_filled(GuestRange { base: fmask, len: 0x10000 }, word);
            assert!(s.meta_aux_pending(&r, slot, &t).is_empty());
            assert!(plane(&s));
            let lines = aux_lines(&s, "fmask");
            assert!(lines.len() == 1 && lines[0].contains(&format!("not cleared ({why})")), "{samples}x {word:#x} {lines:?}");
        }
        // Two pieces: the first half identity, the second half a clear to sample 0: one line for the identity, and the second half's pixels gathered.
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: fmask, len: 0x8000 }, identity);
        s.meta_filled(GuestRange { base: fmask + 0x8000, len: 0x8000 }, 0);
        let gathers = s.meta_aux_pending(&r, slot, &t);
        assert!(plane(&s));
        area_in(0x8000, 0x10000, &gathers);
        let lines = aux_lines(&s, "fmask");
        assert!(lines.len() == 1 && lines[0].contains("unchanged (identity map)"), "{lines:?}");
        // Nothing pending, or a fill past the plane: nothing is written.
        let mut s = NativeImages::new();
        s.meta_aux_pending(&r, slot, &t);
        s.meta_filled(GuestRange { base: fmask + 0x10000, len: 0x100 }, 0);
        s.meta_aux_pending(&r, slot, &t);
        assert!(aux_lines(&s, "fmask").is_empty());
        assert_eq!(s.refills.meta.find(fmask + 0x10000, fmask + 0x10100), metaclear::Found::Whole(metaclear::MetaFill { lo: fmask + 0x10000, hi: fmask + 0x10100, word: 0, index: 0 }));
    }
}

/// covcb2m3 (CMASK of a target with DCC): the fast clear is the DCC's. "Colour expanded" codes leave the colours as they are; "FMASK cleared to 0" is no change
/// beside the DCC's own pending fill and the samples are gathered from sample 0 without it; the clear registers' word is illegal with DCC (Mesa
/// `ac_descriptors.h`) and every other nibble is named.
#[test]
fn covcb2m3_cmask_beside_dcc_every_word() {
    let slot = 3u32;
    let (cmask, fmask, dcc) = (0x40_0000_0000u64, 0x41_0000_0000u64, 0x42_0000_0000u64);
    let mut r = msaa_aux_regs(slot, 2, cmask, fmask);
    or_bits(&mut r, 0x28C70 + 0x3C * slot, 1 << 28);
    set(&mut r, 0x28C94 + 0x3C * slot, (dcc >> 8) as u32);
    let t = color_target_spec(&r, slot).unwrap();
    let nibbles = |n: u32| n * 0x1111_1111;
    for (word, beside, want) in [
        (nibbles(0xC), true, Some("unchanged (FMASK reads sample 0, colour from the DCC clear)")),
        (nibbles(0xC), false, None),
        (nibbles(0xE), false, Some("unchanged (colours expanded)")),
        (nibbles(0xE), true, Some("unchanged (colours expanded)")),
        (nibbles(0xD), true, Some(metaclear::name::CMASK_CODE_UNNAMED)),
        (nibbles(0x4), true, Some(metaclear::name::CMASK_CODE_UNNAMED)),
        (0, true, Some(metaclear::name::CMASK_FMASK_FILL_UNMODELED)),
        // Nibbles that differ are placed tile by tile (covcb2m4): the nibble 0xD of 4 samples is no code, whichever tile it is on.
        (0xCCCC_CCCD, true, Some(metaclear::name::CMASK_CODE_UNNAMED)),
    ] {
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: cmask, len: 0x1000 }, word);
        if beside {
            s.meta_filled(GuestRange { base: dcc, len: 0x1000 }, 0);
        }
        let gathers = s.meta_aux_pending(&r, slot, &t);
        assert_eq!(s.refills.meta.find(cmask, cmask + 0x1000), metaclear::Found::None, "{word:#x} is taken");
        assert_eq!(s.refills.meta.find(dcc, dcc + 0x1000) != metaclear::Found::None, beside, "the DCC's own fill is the DCC clear's, not taken here");
        let lines = aux_lines(&s, "cmask");
        match want {
            Some(want) => assert!(lines.len() == 1 && lines[0].contains(want) && gathers.is_empty(), "{word:#x} beside {beside}: {lines:?}"),
            // FMASK cleared to 0, no DCC clear beside it: every sample reads sample 0 over the picture (128 by 64, one CMASK block).
            None => {
                assert!(lines.is_empty(), "{lines:?}");
                assert_eq!(gathers.len(), 1);
                assert_eq!((gathers[0].plane, gathers[0].map, gathers[0].rects.clone()), ("cmask", metaclear::SampleMap::zero(4),
                    vec![metaclear::AreaRect { layer: 0, x: 0, y: 0, w: 128, h: 64 }]));
            }
        }
    }
}

/// covcb2m5: the metadata of a CMASK or a DCC starts at the block origin under its base (the surface's pipe xor is in the base's low bits); an aligned base is its own origin (the old
/// range exactly) and an HTILE's range is its base's. The block both planes use is 4096 bytes, for every element size and alignment.
#[test]
fn covcb2m5_meta_ranges_start_at_the_block_origin() {
    let kinds = [
        MetaKind::Cmask { comp_swap: 0, words: [0, 0], samples: 4 },
        MetaKind::Dcc { comp_swap: 0, words: [0, 0], shared: false },
    ];
    for kind in kinds {
        let bind = |base| MetaBind { base, size: Ok(0x8000), pipe_aligned: true, kind };
        // Aligned: the old range.
        assert_eq!(bind(0x10_0000).void_range(), (0x10_0000, 0x10_8000));
        // With a pipe xor in the low bits: from the block start under the base, the same size.
        assert_eq!(bind(0x10_0500).void_range(), (0x10_0000, 0x10_8000));
        assert_eq!(bind(0x10_0F00).origin(), 0x10_0000);
        // No proven size: to the end of memory from the origin.
        assert_eq!(MetaBind { size: Err(metaclear::name::EXTENT_UNPROVEN), ..bind(0x10_0500) }.void_range(), (0x10_0000, u64::MAX));
    }
    // HTILE is not this piece's: its range is its base's.
    let htile = MetaBind { base: 0x10_0500, size: Ok(0x8000), pipe_aligned: true, kind: MetaKind::Htile { depth_bits: 0, stencil_clear: 0, tile_stencil_disabled: false } };
    assert_eq!(htile.void_range(), (0x10_0500, 0x10_8500));
    assert_eq!(metaclear::COLOR_META_BLOCK, 4096);
}


mod target_dcc_clear_recording {
    use super::*;
    use super::super::refill::{Arn, entry, layout_of};
    use crate::gpu::native_frame::issue::seam::fakes::NoteRecorder;

    const BASE: u64 = 0x10_0000;
    const META: GuestRange = GuestRange { base: 0x60_0000, len: 0x1000 };
    const END: u64 = META.base + META.len;
    const AREA: CoverRect = (0, 0, 64, 64);

    struct RecorderState {
        cmd: vk::CommandBuffer,
        error: Option<&'static str>,
        clears: usize,
    }

    impl Recorder for RecorderState {
        fn cmd(&mut self) -> vk::CommandBuffer { self.cmd }
        fn failed(&self) -> Option<&'static str> { self.error }
        fn buffer_use(&mut self, _: BufRef, usage: Use) { assert!(matches!(usage, Use::Read)); }
        fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, usage: Use) { assert!(matches!(usage, Use::TransferDst)); }
        fn clear_color_image(&mut self, cmd: vk::CommandBuffer, _: vk::Image, range: vk::ImageSubresourceRange, value: vk::ClearColorValue) {
            assert_eq!(cmd, self.cmd);
            assert_eq!((range.base_mip_level, range.level_count, range.base_array_layer, range.layer_count), (0, 1, 0, 1));
            assert_eq!(unsafe { value.uint32 }, [0; 4]);
            self.clears += 1;
        }
        fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { unreachable!() }
        fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { unreachable!() }
        fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { unreachable!() }
        fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
    }

    fn fixture() -> (NativeImages, TargetSpec, MetaBind) {
        let mut images = NativeImages::new();
        let format = vk::Format::R8G8B8A8_UINT;
        let mut held = entry(BASE, layout_of(27, layout_format(4).unwrap(), 64, 64, 1, 1), format, Made::Color, 1, 1);
        held.pending = vec![name::TARGET_DCC.to_string()];
        held.created_holes = true;
        images.surf_insert(BASE, held);
        images.note_compression(BASE, true);
        images.meta_note_dcc(BASE, META.base, META.len);
        let target = TargetSpec { base: BASE, format, width: 64, height: 64, layers: 1, slice: 0, slice_count: 1,
            sw_mode: 27, compressed: true, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0,
            samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: super::super::super::depth_formats::DepthConv::Exact };
        let meta = MetaBind { base: META.base, size: Ok(META.len), pipe_aligned: true,
            kind: MetaKind::Dcc { comp_swap: 0, words: [0, 0], shared: false } };
        (images, target, meta)
    }

    #[test]
    fn target_dcc_clear_keeps_its_fill_on_recorder_failure_and_commits_on_retry() {
        use ash::vk::Handle as _;
        use crate::gpu::native_frame::issue::seam::HoleSink;
        struct Sink;
        impl HoleSink for Sink { fn hole(&mut self, _: Hole) { unreachable!() } }
        let (mut images, target, meta) = fixture();
        ImageStore::meta_filled(&mut images, META, 0);
        let original = images.refills.meta.find(META.base, END);
        let arena = Arn::new(META.base, META.len as usize);
        let run = |images: &mut NativeImages, rec: &mut dyn Recorder| {
            images.meta_clear(&mut Io { arena: &arena, rec, holes: &mut Sink }, &target, meta)
        };
        assert_eq!(run(&mut images, &mut NoteRecorder::default()), Err(COLOR_CLEAR_CHANGED));
        assert_eq!(images.refills.meta.find(META.base, END), original);
        assert!(images.active.surfaces[&BASE].created_holes && !images.meta_cleared(BASE));
        let mut rec = RecorderState { cmd: vk::CommandBuffer::from_raw(1), error: Some("recording_failed"), clears: 0 };
        assert_eq!(run(&mut images, &mut rec), Err("recording_failed"));
        assert_eq!(images.refills.meta.find(META.base, END), original);
        assert!(images.active.surfaces[&BASE].created_holes);
        assert_eq!(rec.clears, 0);
        rec.error = None;
        assert_eq!(run(&mut images, &mut rec), Ok(()));
        assert!(images.refills.meta.is_empty() && images.meta_cleared(BASE));
        assert!(!images.active.surfaces[&BASE].created_holes);
        assert_eq!(run(&mut images, &mut rec), Ok(()));
        assert_eq!(rec.clears, 1);
    }

    #[test]
    fn target_dcc_clear_rejects_an_expired_claim_until_a_current_whole_replacement() {
        struct Unknown;
        impl crate::gpu::native_frame::images::refill::dcckeys::WriterProof for Unknown {
            fn generation(&self) -> u64 { 1 }
            fn backing(&self, _: u64, _: u64) -> Option<crate::mem::DirectBacking> { None }
            fn current(&self, _: &[crate::mem::DirectBacking]) -> Vec<bool> { unreachable!() }
        }
        let (mut images, target, meta) = fixture();
        images.retirement.live_retire = true;
        images.refills.meta_writes.writers = Some(Box::new(Unknown));
        let regs = Regs::unwritten();
        let job = |images: &NativeImages| images.color_clear_job(&regs, 0, target, vk::Image::null(), meta);
        ImageStore::meta_filled(&mut images, META, 0);
        let old = job(&images).unwrap().unwrap();
        images.meta_carried_flip(images.freshness.fresh.stamp());
        assert!(images.begin_color_pass(&[], AREA, &[old], None, &mut |_| panic!("expired clear was recorded")).is_err());
        ImageStore::meta_filled(&mut images, GuestRange { len: META.len / 2, ..META }, 0);
        assert!(images.stale_carried_meta(META.base, END).is_err());
        assert!(matches!(job(&images), Err(metaclear::name::FILL_PARTIAL)));
        assert!(images.active.surfaces[&BASE].created_holes);
        ImageStore::meta_filled(&mut images, META, 0);
        assert!(images.stale_carried_meta(META.base, END).is_ok());
        assert!(images.begin_color_pass(&[], AREA, &[old], None, &mut |_| panic!("superseded clear was recorded")).is_err());
        let fresh = job(&images).unwrap().unwrap();
        assert!(images.claim_attachment_clears(&[fresh], None).is_ok());
        assert!(!images.refills.meta.is_empty(), "validation keeps the fill pending");
        let mut began = false;
        assert!(images.begin_color_pass(&[], AREA, &[fresh], None, &mut |_| began = true).is_ok());
        assert!(began && images.refills.meta.is_empty());
        images.finish_color_clears(&[fresh], None);
        assert!(images.meta_cleared(BASE));
    }
}
