//! covcb2t2r2b (the third pass, part B, of the CB colour targets): the colour formats and orders no Vulkan format has the bytes of, taken the PC way:
//! the unsigned integer format of the element's size holding the PS5's bits, with the pixel stage's second form writing them as the CB would
//! (`rdna::translate::cbpack`).
//!
//! Sources: Mesa `ColorFormat`, `SurfaceNumber`, `SurfaceSwap` and `SurfaceEndian` (`gfx103.json`); Mesa `ac_translate_colorswap` (`ac_formats.c`);
//! Mesa `ac_descriptors.c` and PAL `gfx9ColorTargetView.cpp` (ROUND_MODE: nearest for UNORM, SNORM and sRGB, truncation for every other type);
//! Vulkan Formats and Fundamentals (the normalized, 11 and 10 bit float conversions).
//!
//! Cost per frame: none in the stored form; a draw whose colour target is packed asks for the pixel stage's second form (one translation per key,
//! on the worker) and pays one pass over at most 8 slots to build the key; the form has about ten instructions for each field of the element.

use super::*;
use crate::gpu::native_frame::images::format_table::{self, ColorPlan};
use ash::vk::Format as F;
use rdna::translate::cbpack;

fn plan(l: u32, k: u32, s: u32, e: u32) -> Result<ColorPlan, &'static str> {
    format_table::color_plan_endian(l, k, s, e)
}

fn packed(l: u32, k: u32, s: u32, e: u32, bytes: u8) -> Result<ColorPlan, &'static str> {
    Ok(ColorPlan { format: format_table::pack_format(bytes), swz: cbpack::code_of(l, k, s, e) })
}

/// COVCB-0025: the scaled types (USCALED 2, SSCALED 3) of every layout whose fields have a conversion are the unsigned format of the element with
/// the CB's float to integer conversion; no plain Vulkan format of them exists. A 32 bit field has no scaled conversion and the 24 bit layouts
/// (8_24, 24_8, X24_8_32_FLOAT) take only the types their names give them (`depth_like_formats_are_the_unsigned_format_of_the_element`): a scaled
/// type on them stays a named stop, for every swap and endian.
#[test]
fn scaled_types_are_the_unsigned_format_of_the_element() {
    let mut taken = 0;
    for (layout, bytes) in [(1u32, 1u8), (2, 2), (3, 2), (5, 4), (9, 4), (8, 4), (10, 4), (12, 8), (16, 2), (17, 2), (18, 2), (19, 2)] {
        for ntype in [2u32, 3] {
            for swap in 0..4u32 {
                let got = plan(layout, ntype, swap, 0);
                // The plain table has no scaled colour target.
                assert!(format_table::color_plan(layout, ntype, swap).is_err(), "({layout},{ntype},{swap}) has a plain plan");
                if cbpack::plan(layout, ntype, swap, 0).is_ok() {
                    assert_eq!(got, packed(layout, ntype, swap, 0, bytes), "({layout},{ntype},{swap})");
                    taken += 1;
                } else {
                    assert!(got.is_err(), "({layout},{ntype},{swap})");
                }
            }
        }
    }
    // 1 field x2, 2 fields x4 (x2), ... every layout takes both types and the orders its channel count defines (1 channel: 2 orders, 2: 4, 3: 2, 4: 4);
    // 1_5_5_5 and 5_5_5_1 have a one bit field: USCALED only.
    assert!(taken >= 50, "{taken}");
    // 32 bit fields, the 24 bit layouts and the shared exponent layout.
    for ntype in 0..8u32 {
        for swap in 0..4u32 {
            for endian in 0..4u32 {
                for layout in [24u32, 13, 15, 23, 25, 31] {
                    assert!(plan(layout, ntype, swap, endian).is_err() || (layout == 24 && ntype == 7 && swap == 0 && endian == 0), "({layout},{ntype},{swap},{endian})");
                }
                for layout in [20u32, 21, 22] {
                    if matches!(ntype, 2 | 3) {
                        assert!(plan(layout, ntype, swap, endian).is_err(), "({layout},{ntype},{swap},{endian})");
                    }
                }
            }
        }
        assert!(plan(4, 2, 0, 0).is_err() && plan(11, 3, 0, 0).is_err() && plan(14, 2, 0, 0).is_err());
    }
    assert_eq!(plan(1, 2, 0, 0).map(|p| p.format), Ok(F::R8_UINT));
    assert_eq!(plan(10, 2, 0, 0).map(|p| p.format), Ok(F::R32_UINT));
    assert_eq!(plan(12, 3, 3, 0).map(|p| p.format), Ok(F::R32G32_UINT));
    // Must change nothing: every pair the plain table maps keeps its Vulkan format and its order.
    for layout in 0..32u32 {
        for ntype in 0..8u32 {
            for swap in 0..4u32 {
                if let Ok(plain) = format_table::color_plan(layout, ntype, swap) {
                    assert_eq!(plan(layout, ntype, swap, 0), Ok(plain), "({layout},{ntype},{swap})");
                }
            }
        }
    }
}

/// COVCB-0025: the depth-like colour formats 8_24, 24_8 and X24_8_32_FLOAT: the unsigned element of their size (4, 4 and 8 bytes) with the CB's
/// conversion (G391, best evidence: the field order of the format names, UNORM and UINT as the matching texture formats 8_24_UNORM, 8_24_UINT,
/// 24_8_UNORM and 24_8_UINT name, FLOAT for X24_8_32_FLOAT); every other number type, and sRGB, stay named stops; ENDIAN composes as on any element.
#[test]
fn depth_like_formats_are_the_unsigned_format_of_the_element() {
    for (layout, bytes, types) in [(20u32, 4u8, [0u32, 4]), (21, 4, [0, 4]), (22, 8, [7, 7])] {
        for ntype in 0..8u32 {
            for swap in 0..4u32 {
                for endian in 0..4u32 {
                    let got = plan(layout, ntype, swap, endian);
                    let defined = types.contains(&ntype) && swap < 4 && cbpack::plan(layout, ntype, swap, endian).is_ok();
                    if defined {
                        assert_eq!(got, packed(layout, ntype, swap, endian, bytes), "({layout},{ntype},{swap},{endian})");
                    } else {
                        assert!(got.is_err(), "({layout},{ntype},{swap},{endian})");
                    }
                    assert!(format_table::color_plan(layout, ntype, swap).is_err(), "the plain table has no depth-like colour format");
                }
            }
        }
    }
    // The orders of two channels: STD, ALT, STD_REV and ALT_REV are all Mesa orders for two fields; they are defined for each.
    assert!(plan(20, 0, 0, 0).is_ok() && plan(20, 0, 2, 0).is_ok() && plan(21, 4, 3, 0).is_ok() && plan(22, 7, 1, 0).is_ok());
    // Must change nothing: the plain and packed targets of the other layouts are as before.
    assert_eq!(plan(10, 0, 0, 0), Ok(ColorPlan { format: F::R8G8B8A8_UNORM, swz: 0 }));
    assert_eq!(plan(12, 7, 0, 0), Ok(ColorPlan { format: F::R16G16B16A16_SFLOAT, swz: 0 }));
}

/// COVCB-0023: the packed orders no Vulkan format has (reversed 10_10_10_2 and 11_11_10, the other orders of 2_10_10_10, 10_11_11, 1_5_5_5 and
/// 5_5_5_1) are the unsigned format of the element; the orders Mesa never returns for the channel count stay refused; the native pairs are as they were.
#[test]
fn reversed_packed_orders_are_the_unsigned_format_of_the_element() {
    // 10_10_10_2 (the 2 bit field at the bottom): every number type with a field conversion, every order of four channels.
    for ntype in [0u32, 1, 2, 3, 4, 5] {
        for swap in 0..4u32 {
            assert_eq!(plan(8, ntype, swap, 0), packed(8, ntype, swap, 0, 4), "10_10_10_2 ({ntype},{swap})");
            assert!(format_table::color_plan(8, ntype, swap).is_err());
        }
    }
    // 11_11_10 and 10_11_11 are float only; three channels have STD and STD_REV.
    assert_eq!(plan(7, 7, 0, 0), packed(7, 7, 0, 0, 4));
    assert_eq!(plan(7, 7, 2, 0), packed(7, 7, 2, 0, 4));
    assert_eq!(plan(6, 7, 2, 0), packed(6, 7, 2, 0, 4));
    assert!(plan(7, 7, 1, 0).is_err() && plan(7, 7, 3, 0).is_err() && plan(6, 7, 1, 0).is_err() && plan(7, 0, 0, 0).is_err() && plan(6, 4, 0, 0).is_err());
    // 2_10_10_10 STD_REV and ALT_REV, 1_5_5_5 STD_REV and ALT_REV, 5_5_5_1 STD and ALT, 5_6_5 and the 4_4_4_4 orders.
    assert_eq!(plan(9, 0, 2, 0), packed(9, 0, 2, 0, 4));
    assert_eq!(plan(9, 4, 3, 0), packed(9, 4, 3, 0, 4));
    assert_eq!(plan(17, 0, 2, 0), packed(17, 0, 2, 0, 2));
    assert_eq!(plan(18, 0, 0, 0), packed(18, 0, 0, 0, 2));
    assert_eq!(plan(18, 0, 1, 0), packed(18, 0, 1, 0, 2));
    assert!(plan(16, 0, 1, 0).is_err() && plan(16, 0, 3, 0).is_err(), "no order Mesa names for three channels ALT and ALT_REV");
    assert_eq!(plan(16, 4, 0, 0), packed(16, 4, 0, 0, 2));
    // Must change nothing: the native pairs and the 11_11_10 STD of the title stay the Vulkan formats.
    assert_eq!(plan(9, 0, 0, 0), Ok(ColorPlan { format: F::A2B10G10R10_UNORM_PACK32, swz: 0 }));
    assert_eq!(plan(9, 0, 1, 0), Ok(ColorPlan { format: F::A2R10G10B10_UNORM_PACK32, swz: 0 }));
    assert_eq!(plan(6, 7, 0, 0), Ok(ColorPlan { format: F::B10G11R11_UFLOAT_PACK32, swz: 0 }));
    assert_eq!(plan(16, 0, 0, 0), Ok(ColorPlan { format: F::B5G6R5_UNORM_PACK16, swz: 0 }));
    assert_eq!(plan(19, 0, 2, 0), Ok(ColorPlan { format: F::R4G4B4A4_UNORM_PACK16, swz: 0 }));
}

/// COVCB-0022: every channel wider than a byte under ENDIAN, and 8IN64, are the unsigned format of the element; an ENDIAN unit longer than the element
/// (it spans pixels) stays a named stop; the one byte channels keep their channel permutation.
#[test]
fn wide_channels_under_endian_are_the_unsigned_format_of_the_element() {
    for (layout, ntype, bytes, max_endian) in [(2u32, 0u32, 2u8, 1u32), (2, 7, 2, 1), (5, 7, 4, 2), (4, 7, 4, 2), (11, 4, 8, 3), (12, 7, 8, 3), (12, 0, 8, 3), (14, 4, 16, 3), (9, 0, 4, 2), (16, 0, 2, 1), (6, 7, 4, 2)] {
        for endian in 1..4u32 {
            let got = plan(layout, ntype, 0, endian);
            if endian <= max_endian {
                // Every format with wide channels is the packed element (16 and 32 bit fields: no channel permutation reaches the bytes).
                assert_eq!(got, packed(layout, ntype, 0, endian, bytes), "({layout},{ntype}) 8IN{}", 8 << endian);
            } else {
                assert!(got.is_err(), "({layout},{ntype}) unit {endian} is longer than {bytes} bytes");
            }
        }
    }
    // One byte channels: the permutation of the plain format, as before.
    assert_eq!(plan(10, 0, 0, 2), Ok(ColorPlan { format: F::R8G8B8A8_UNORM, swz: u32::from(rdna::translate::mrt_swz_of([3, 2, 1, 0])) }));
    assert_eq!(plan(3, 0, 0, 1), Ok(ColorPlan { format: F::R8G8_UNORM, swz: u32::from(rdna::translate::mrt_swz_of([1, 0, 2, 3])) }));
    // Spanning pixels: one byte under any unit, 8_8 under 8IN32, 8_8_8_8 under 8IN64.
    assert!(plan(1, 0, 0, 1).is_err() && plan(3, 0, 0, 2).is_err() && plan(10, 0, 0, 3).is_err() && plan(4, 4, 0, 3).is_err());
    // sRGB has no pack: its 8_8_8_8 orders that move alpha stay refused.
    assert!(plan(10, 6, 0, 2).is_err());
}

/// The write mask and the stored components of a packed target: one channel for each 32 bit word of the element, written when every component its
/// fields hold is enabled; a mask that enables some of a word's components and not all is `packed_mask_partial` (no Vulkan colour write mask
/// selects fields of a channel).
#[test]
fn a_packed_targets_write_mask_is_read_by_word() {
    let code = |l, k, s, e| cbpack::code_of(l, k, s, e);
    // 16_16_16_16 under 8IN64 (words: R and G, then B and A).
    let wide = code(12, 4, 0, 3);
    for (mask, stored, partial) in [(0b0000u8, 0b00u8, false), (0b1111, 0b11, false), (0b0011, 0b01, false), (0b1100, 0b10, false), (0b0101, 0b00, true), (0b0001, 0b00, true),
        (0b1000, 0b00, true), (0b0111, 0b01, true)] {
        assert_eq!((format_table::stored_write_mask(mask, wide, 2), format_table::packed_mask_partial(mask, wide)), (stored, partial), "mask {mask:#06b}");
    }
    assert_eq!(format_table::stored_components(wide, 2), Some(0b1111));
    // One word of four components (10_10_10_2 STD_REV): all of them or none.
    let one = code(8, 4, 2, 0);
    for mask in 0..16u8 {
        let all = mask == 0b1111;
        assert_eq!(format_table::stored_write_mask(mask, one, 1), u8::from(all), "mask {mask:#06b}");
        assert_eq!(format_table::packed_mask_partial(mask, one), mask != 0 && !all, "mask {mask:#06b}");
    }
    // Three components (11_11_10 STD_REV): alpha is stored nowhere, so it is no part of a word; the three colours are the word.
    let three = code(7, 7, 2, 0);
    assert_eq!(format_table::stored_components(three, 1), Some(0b0111));
    for mask in 0..16u8 {
        assert_eq!(format_table::stored_write_mask(mask, three, 1), u8::from(mask & 0b0111 == 0b0111), "mask {mask:#06b}");
        assert_eq!(format_table::packed_mask_partial(mask, three), matches!(mask & 0b0111, 1..=6), "mask {mask:#06b}");
    }
    // Must change nothing: a permuted or plain target keeps its channel mask, and nothing is partial there.
    let alt = u32::from(rdna::translate::mrt_swz(4, 1).unwrap());
    assert_eq!((format_table::stored_write_mask(0b0011, alt, 4), format_table::packed_mask_partial(0b0011, alt), format_table::packed_mask_partial(0b0101, 0)), (0b0110, false, false));
    assert_eq!(format_table::stored_write_mask(0b0101, 0, 4), 0b0101);
}

/// Through the register decode (`color_target_spec`): the packed format is the image's format; a depth-like layout with a type no source gives it stays `target_format_unmapped`.
#[test]
fn the_register_decode_takes_the_packed_format() {
    let mut r = Regs::new();
    set(&mut r, 0x28C60, 0x10bf_9000);
    set(&mut r, 0x28EC0, (63 << 14) | 31);
    set(&mut r, 0x28EE0, 27 << 14);
    let info = |l: u32, k: u32, s: u32, e: u32| (l << 2) | (k << 8) | (s << 11) | e;
    for (word, want) in [
        (info(10, 2, 0, 0), Ok(F::R32_UINT)), (info(1, 3, 0, 0), Ok(F::R8_UINT)), (info(12, 2, 2, 0), Ok(F::R32G32_UINT)), (info(8, 0, 2, 0), Ok(F::R32_UINT)),
        (info(7, 7, 0, 0), Ok(F::R32_UINT)), (info(12, 7, 0, 3), Ok(F::R32G32_UINT)), (info(14, 4, 0, 3), Ok(F::R32G32B32A32_UINT)), (info(2, 7, 0, 1), Ok(F::R16_UINT)),
        (info(20, 0, 0, 0), Ok(F::R32_UINT)), (info(21, 4, 0, 0), Ok(F::R32_UINT)), (info(22, 7, 0, 0), Ok(F::R32G32_UINT)),
        (info(20, 7, 0, 0), Err(name::TARGET_FORMAT)), (info(22, 0, 0, 0), Err(name::TARGET_FORMAT)), (info(21, 2, 0, 0), Err(name::TARGET_FORMAT)),
        (info(4, 2, 0, 0), Err(name::TARGET_FORMAT)), (info(10, 0, 0, 3), Err(name::TARGET_ENDIAN)),
        // Must change nothing.
        (info(10, 0, 0, 0), Ok(F::R8G8B8A8_UNORM)), (info(5, 7, 0, 0), Ok(F::R16G16_SFLOAT)), (info(9, 0, 0, 0), Ok(F::A2B10G10R10_UNORM_PACK32)),
    ] {
        set(&mut r, 0x28C70, word);
        assert_eq!(color_target_spec(&r, 0).map(|t| t.format), want, "info {word:#x}");
    }
}

/// COVCB-0067: CB_COLORn_ATTRIB3.COLOR_SW_MODE is its own sealed target field (`draw.color.sw_mode`): the view check names it and accepts all 32
/// values, so the refusal of a mode with no layout stays the guest sync's (`swizzle_mode_not_on_chip`) and the order of the decode's refusals is
/// what it was: a refused mip, resource type or format still comes first whatever the mode is.
#[test]
fn the_colour_sw_mode_is_a_named_field_that_refuses_nothing() {
    use crate::gpu::native_frame::images::target_spec::TargetView;
    let view = |a2: u32, a3: u32| crate::gpu::native_frame::images::color_target_view(0, 0, a2, a3);
    for sw in 0..32u32 {
        assert_eq!(view(0, sw << 14), Ok(TargetView { first: 0, last: 0, mip: 0, levels: 1 }), "mode {sw}");
        // Must change nothing: the field before it (RESOURCE_TYPE 3 names no image type, bits 25:24) and the chain (MAX_MIP past the 1x1 extent)
        // still refuse, with the mode set, and by the names they had.
        assert_eq!(view(0, (3 << 24) | (sw << 14)), Err(name::TARGET_VIEW), "mode {sw}");
        assert!(view(1 << 28, sw << 14).is_err(), "mode {sw}");
    }
}
