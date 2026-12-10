use super::*;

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
    let t = color_target_spec(&r, slot).unwrap();
    assert_eq!(t, TargetSpec { base: 0x10bf900000, format: vk::Format::R16G16B16A16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1 });
    assert_eq!(color_target_spec(&r, 0).unwrap_err(), name::TARGET_UNBOUND);
    assert_eq!(color_target_spec(&r, 8).unwrap_err(), name::TARGET_UNBOUND);
    // A format with no Vulkan format; a mip; an array.
    let info = 0x28C70 + 0x3C * slot;
    set(&mut r, info, (30 << 2) | (7 << 8));
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_FORMAT);
    set(&mut r, info, (12 << 2) | (7 << 8));
    set(&mut r, 0x28C6C + 0x3C * slot, 2 << 26);
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_VIEW);
    // A 3D surface; a view that ends before it starts.
    set(&mut r, 0x28C6C + 0x3C * slot, 0);
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (2 << 24));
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
    // SRGB number type on the 8 and 8_8 formats is refused; on 8_8_8_8 it is not.
    for fmt in [1u32, 3] {
        set(&mut r, info, (fmt << 2) | (6 << 8));
        assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_FORMAT, "format {fmt}");
    }
    // The same formats with another number type are as before.
    set(&mut r, info, (1 << 2) | (4 << 8));
    assert_eq!(color_target_spec(&r, slot).unwrap().format, vk::Format::R8_UINT);
}

#[test]
fn depth_target_with_stencil_needs_the_float_z_format() {
    let mut r = Regs::new();
    set(&mut r, 0x28048, 0x10d2_9600);
    set(&mut r, 0x2801C, 1919 | (1079 << 16));
    set(&mut r, 0x28044, 1);
    // Z_32_FLOAT (3) with stencil is D32S8; Z_16 (1) with stencil is refused.
    set(&mut r, 0x28040, 0x183);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D32_SFLOAT_S8_UINT);
    set(&mut r, 0x28040, 0x181);
    assert_eq!(depth_target_spec(&r).unwrap_err(), name::TARGET_ZS_FORMAT);
    // Without stencil, Z_16 is still D16.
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
    // A type that is no surface of either kind: the texture's own refusal.
    assert_eq!(texture_bytes(&with(3, (good()[3] & 0x0fff_ffff) | (8 << 28))), Err(name::TEXTURE_TYPE));
    // A colour target: the base and the layout of its registers' size (3840x2160 RG16F in mode 27 pads to 128x128 blocks).
    let t = TargetSpec { base: 0x10d0980000, format: vk::Format::R16G16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: false, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1 };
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
    let desc = SurfaceDesc { sw_mode: 27, format: layout_format(4), width: 3840, height: 2160, levels: 1, slices: 4, linear_pitch: None };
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
    // A 3D resource stays unproven (the register's RESOURCE_TYPE; the swizzle mode is the target's, tested in `metaclear`).
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (2 << 24) | (1 << 30));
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
    assert_eq!(s.meta.find(dlo, dlo + dsize), metaclear::Found::None);
    assert_ne!(s.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    assert_ne!(s.meta.find(dlo + dsize, dlo + dsize + 0x100), metaclear::Found::None);
    // The depth target: its HTILE fill is gone, the DCC fill stays.
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &r, None);
    assert_eq!(s.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    assert_ne!(s.meta.find(dlo, dlo + dsize), metaclear::Found::None);
    // A target whose spec the registers do not prove (a 3D view): voided from its metadata base on, as far as any fill goes (the HTILE fill lies above it).
    let mut bad = r.clone();
    set(&mut bad, 0x28EC0 + 4 * slot, (3839 << 14) | 2159 | (1 << 28));
    assert!(color_target_spec(&bad, slot).is_err());
    assert_eq!(color_meta_write_void(&bad, slot), Some((dlo, u64::MAX)));
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &bad, Some(slot));
    assert_eq!(s.meta.find(dlo, dlo + dsize + 0x100), metaclear::Found::None);
    assert_eq!(s.meta.find(hlo, hlo + hsize), metaclear::Found::None);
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
    assert_ne!(s.meta.find(dlo, dlo + dsize), metaclear::Found::None);
    assert_ne!(s.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    let mut s = NativeImages::new();
    ImageStore::unrun_target_write(&mut s, &r, Some(slot));
    assert!(s.meta.is_empty());
}


/// A multisampled colour target: CB_COLORn_ATTRIB NUM_SAMPLES (bits 14:12) and NUM_FRAGMENTS (16:15) are each the log2 of the count; equal, the target has
/// that many samples; unequal (EQAA) or with FMASK or CMASK on (INFO bits 13 and 14) it is a named refusal. A one-sample target is as it was.
#[test]
fn a_multisampled_color_target_names_its_samples_and_refuses_eqaa_and_metadata() {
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
        assert_eq!(target_bytes(&t, false).unwrap().len, NativeLayout::for_game_msaa(&SurfaceDesc { sw_mode: 27, format: layout_format(4), width: 128, height: 64, levels: 1, slices: 1, linear_pitch: None }, 1 << log2).unwrap().slice_size);
    }
    // More samples than fragments (EQAA): the fragment planes are not the samples.
    let mut r = base_regs();
    set(&mut r, attrib, (3 << 12) | (2 << 15));
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_MSAA_EQAA);
    // FMASK (INFO bit 14) or CMASK (bit 13) bytes on a multisampled target: not planes of samples.
    for bit in [13u32, 14] {
        let mut r = base_regs();
        set(&mut r, attrib, (2 << 12) | (2 << 15));
        set(&mut r, 0x28C70 + 0x3C * slot, (10 << 2) | (1 << bit));
        assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_MSAA_METADATA, "bit {bit}");
    }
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
