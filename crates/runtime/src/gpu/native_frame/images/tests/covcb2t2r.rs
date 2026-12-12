//! covcb2t2r (third pass of the CB colour targets): every COMP_SWAP order a colour target can name, taken the PC way.
//!
//! Sources: Mesa 26.3.2 `ac_translate_colorswap` (`ac_formats.c`; the swizzle it tests maps each component to the channel holding it), checked
//! against `rdna::translate::mrt_swz` by `the_channel_order_of_each_swap_is_the_one_mesa_names` in the translator's tests; Vulkan Formats (each packed
//! format lists its components from the most significant bit down, an array format in memory order); Mesa radv `radv_cmd_buffer.c`
//! (`cb_target_mask = color_write_enable & color_write_mask`) for the write mask of a permuted target.
//!
//! Cost per frame: none in the stored form; a draw whose colour target has an order pays one pass over at most 8 slots to build its form key, and
//! the form (translated once per key, on the worker) has one extra composite per export.

use super::*;
use crate::gpu::native_frame::images::format_table::{self, ColorPlan};
use ash::vk::Format as F;

/// The component (0 R .. 3 A) each channel, least significant first, of a Vulkan format stores in the console's layouts the swapped pairs name.
fn channel_list(format: vk::Format) -> Vec<u8> {
    match format {
        F::A2B10G10R10_SNORM_PACK32 | F::A2B10G10R10_SINT_PACK32 | F::A1B5G5R5_UNORM_PACK16_KHR | F::A4B4G4R4_UNORM_PACK16 => vec![0, 1, 2, 3],
        F::A2R10G10B10_UNORM_PACK32 | F::A2R10G10B10_SNORM_PACK32 | F::A2R10G10B10_UINT_PACK32 | F::A2R10G10B10_SINT_PACK32
        | F::A1R5G5B5_UNORM_PACK16 | F::A4R4G4B4_UNORM_PACK16 | F::B8G8R8A8_UNORM | F::B8G8R8A8_SNORM | F::B8G8R8A8_UINT | F::B8G8R8A8_SINT
        | F::B8G8R8A8_SRGB => vec![2, 1, 0, 3],
        F::R5G6B5_UNORM_PACK16 => vec![2, 1, 0],
        // The packed formats whose alpha field is least significant: A at channel 0, then the colour fields upward.
        F::R5G5B5A1_UNORM_PACK16 | F::R4G4B4A4_UNORM_PACK16 => vec![3, 2, 1, 0],
        F::B5G5R5A1_UNORM_PACK16 | F::B4G4R4A4_UNORM_PACK16 => vec![3, 0, 1, 2],
        other => panic!("no channel list for {other:?}"),
    }
}

/// Step 1: every triple `format_table::swapped_color_pair` maps (its Vulkan format's channels, least significant first) is the swap Mesa's
/// function returns for that channel list, through `mrt_swz` (itself checked against the Mesa function).
#[test]
fn every_swapped_pair_is_the_order_mesa_names() {
    use rdna::translate::{mrt_swz, mrt_swz_source};
    let mut seen = 0;
    for layout in 0..32u32 {
        for kind in 0..8u32 {
            for swap in 0..4u32 {
                // `color_target` takes a pair that is a swapped pair or the plain table's: only the first have a channel list here.
                let Ok(plan) = format_table::color_plan(layout, kind, swap) else { continue };
                if !matches!(layout, 9 | 10 | 16..=19) || plan.swz != 0 || (swap == 0 && !matches!((layout, kind), (9, 1) | (9, 5) | (17, 0) | (19, 0))) {
                    continue;
                }
                let list = channel_list(plan.format);
                let swz = mrt_swz(list.len() as u8, swap as u8).unwrap_or_else(|| panic!("({layout},{kind},{swap}): no order"));
                let table: Vec<u8> = (0..list.len()).map(|j| mrt_swz_source(swz, j) as u8).collect();
                assert_eq!(list, table, "({layout},{kind},{swap}) -> {:?}", plan.format);
                assert_eq!(plan.swz, 0, "a native format needs no permutation ({layout},{kind},{swap})");
                seen += 1;
            }
        }
    }
    // 8_8_8_8 ALT x5, 2_10_10_10 STD x2 and ALT x4, 5_6_5, 1_5_5_5 x2, 5_5_5_1 x2, 4_4_4_4 x4.
    assert_eq!(seen, 5 + 2 + 4 + 1 + 2 + 2 + 4);
}

/// The plain layouts take every swap Mesa names as the plain format of the same bytes with a permutation, for every number type the layout
/// has; the orders no source defines, the packed layouts that have no plain format of their bytes, and the sRGB orders that would put alpha in an
/// encoded channel stay named stops.
#[test]
fn plain_layouts_take_every_defined_order_as_a_permutation() {
    use rdna::translate::mrt_swz;
    let plan = |l, k, s| format_table::color_plan(l, k, s);
    let p = |format, channels: u8, swap: u8| Ok(ColorPlan { format, swz: u32::from(mrt_swz(channels, swap).unwrap()) });
    // Four channels: 8, 16 and 32 bit fields.
    assert_eq!(plan(10, 0, 2), p(F::R8G8B8A8_UNORM, 4, 2));
    assert_eq!(plan(10, 0, 3), p(F::R8G8B8A8_UNORM, 4, 3));
    assert_eq!(plan(10, 1, 3), p(F::R8G8B8A8_SNORM, 4, 3));
    assert_eq!(plan(10, 4, 2), p(F::R8G8B8A8_UINT, 4, 2));
    assert_eq!(plan(10, 5, 3), p(F::R8G8B8A8_SINT, 4, 3));
    assert_eq!(plan(12, 7, 1), p(F::R16G16B16A16_SFLOAT, 4, 1));
    assert_eq!(plan(12, 0, 2), p(F::R16G16B16A16_UNORM, 4, 2));
    assert_eq!(plan(12, 5, 3), p(F::R16G16B16A16_SINT, 4, 3));
    assert_eq!(plan(14, 7, 1), p(F::R32G32B32A32_SFLOAT, 4, 1));
    assert_eq!(plan(14, 4, 3), p(F::R32G32B32A32_UINT, 4, 3));
    // The order that is the identity keeps no permutation, and the native swapped pairs keep their own format.
    assert_eq!(plan(12, 7, 0), p(F::R16G16B16A16_SFLOAT, 4, 0));
    assert_eq!(plan(10, 0, 1), p(F::B8G8R8A8_UNORM, 4, 0));
    assert_eq!(plan(10, 6, 1), p(F::B8G8R8A8_SRGB, 4, 0));
    // sRGB 8_8_8_8: STD_REV and ALT_REV put alpha in an encoded channel: a stop; the swap 0 and 1 forms are the native ones.
    assert!(plan(10, 6, 2).is_err() && plan(10, 6, 3).is_err());
    // Two channels: STD_REV, ALT (R and A) and ALT_REV (A and R).
    assert_eq!(plan(3, 0, 2), p(F::R8G8_UNORM, 2, 2));
    assert_eq!(plan(3, 0, 1), p(F::R8G8_UNORM, 2, 1));
    assert_eq!(plan(3, 4, 3), p(F::R8G8_UINT, 2, 3));
    assert_eq!(plan(5, 7, 1), p(F::R16G16_SFLOAT, 2, 1));
    assert_eq!(plan(11, 4, 3), p(F::R32G32_UINT, 2, 3));
    // One channel: the alpha-only target (ALT_REV) stores the alpha component in the plain format's one channel; ALT and STD_REV are no order Mesa names.
    assert_eq!(plan(1, 0, 3), p(F::R8_UNORM, 1, 3));
    assert_eq!(plan(2, 7, 3), p(F::R16_SFLOAT, 1, 3));
    assert_eq!(plan(4, 4, 3), p(F::R32_UINT, 1, 3));
    for (layout, kind) in [(1, 0), (2, 7), (4, 4)] {
        assert!(plan(layout, kind, 1).is_err() && plan(layout, kind, 2).is_err(), "({layout},{kind})");
    }
    // Three channels (5_6_5, 10_11_11, 11_11_10, 5_9_9_9): ALT and ALT_REV are no order Mesa names; the packed fields differ in width, so no
    // plain format has the bytes of an order the native pairs do not list.
    assert!(plan(16, 0, 1).is_err() && plan(16, 0, 3).is_err());
    assert!(plan(6, 7, 1).is_err() && plan(6, 7, 2).is_err() && plan(7, 7, 2).is_err() && plan(24, 7, 1).is_err());
    // 2_10_10_10 and 10_10_10_2 orders without a Vulkan packed format, and the 1_5_5_5 and 5_5_5_1 orders that put a colour in the one bit field.
    assert!(plan(9, 0, 2).is_err() && plan(9, 0, 3).is_err() && plan(8, 0, 1).is_err() && plan(8, 0, 2).is_err());
    assert!(plan(17, 0, 2).is_err() && plan(18, 0, 0).is_err() && plan(18, 0, 1).is_err());
    // Every plan with a permutation is a plain format whose channel count is the layout's, and its order is a defined one.
    for layout in 0..32u32 {
        for kind in 0..8u32 {
            for swap in 1..4u32 {
                let Ok(plan) = format_table::color_plan(layout, kind, swap) else { continue };
                if plan.swz == 0 {
                    continue;
                }
                let channels = format_table::target_channels(plan.format);
                assert_eq!(mrt_swz(channels, swap as u8).map(u32::from), Some(plan.swz), "({layout},{kind},{swap})");
            }
        }
    }
}

/// The write mask of a permuted target (its channels, from the mask of components) and the components it stores, for every mask and every order.
#[test]
fn the_write_mask_of_a_permuted_target_is_read_through_its_order() {
    use rdna::translate::mrt_swz;
    // (channels, swap, the component each channel stores)
    let orders: [(u8, u8, &[usize]); 9] = [
        (4, 1, &[2, 1, 0, 3]), (4, 2, &[3, 2, 1, 0]), (4, 3, &[3, 0, 1, 2]),
        (3, 2, &[2, 1, 0]), (2, 2, &[1, 0]), (2, 1, &[0, 3]), (2, 3, &[3, 0]), (1, 3, &[3]), (1, 0, &[0]),
    ];
    for (channels, swap, list) in orders {
        let swz = u32::from(mrt_swz(channels, swap).unwrap());
        for mask in 0..16u8 {
            let want = list.iter().enumerate().fold(0u8, |m, (j, &c)| m | (mask >> c & 1) << j);
            let got = format_table::stored_write_mask(mask, swz, channels);
            if swz == 0 {
                assert_eq!(got, mask, "no order keeps the mask");
            } else {
                assert_eq!(got, want, "{channels} channels swap {swap} mask {mask:#06b}");
            }
        }
        let components = list.iter().fold(0u8, |m, &c| m | 1 << c);
        assert_eq!(format_table::stored_components(swz, channels), (swz != 0).then_some(components), "{channels} {swap}");
    }
    // The alpha-only target: alpha is bit 3 of the mask and is its one channel; a draw that masks alpha off writes nothing.
    let alpha_only = format_table::color_plan(1, 0, 3).unwrap().swz;
    assert_eq!((format_table::stored_write_mask(0b1000, alpha_only, 1), format_table::stored_write_mask(0b0111, alpha_only, 1)), (1, 0));
    assert_eq!(format_table::stored_components(alpha_only, 1), Some(0b1000));
}

/// A blend on a permuted target is the fixed-function blend only where alpha stays in channel 3 and no factor reads the constant colour.
#[test]
fn a_blend_on_a_permuted_target_keeps_alpha_in_its_channel() {
    use crate::gpu::native_frame::drawstate::{refusal, swap_blend};
    use vk::BlendFactor as B;
    let order = |l, k, s| {
        let z = format_table::color_plan(l, k, s).unwrap().swz;
        (z, format_table::target_channels(format_table::color_plan(l, k, s).unwrap().format))
    };
    let plain = [B::SRC_ALPHA, B::ONE_MINUS_SRC_ALPHA, B::ONE, B::ZERO];
    // No order: any factor.
    assert_eq!(swap_blend(0, 4, [B::CONSTANT_COLOR; 4]), Ok(()));
    // 16_16_16_16 ALT (R and B exchanged, alpha in channel 3): the equations hold; a constant colour factor is the named stop.
    let (alt, n) = order(12, 7, 1);
    assert_eq!(swap_blend(alt, n, plain), Ok(()));
    assert_eq!(swap_blend(alt, n, [B::SRC_COLOR, B::DST_COLOR, B::DST_ALPHA, B::SRC_ALPHA_SATURATE]), Ok(()));
    assert_eq!(swap_blend(alt, n, [B::CONSTANT_ALPHA, B::ONE, B::ONE, B::ZERO]), Ok(()));
    assert_eq!(swap_blend(alt, n, [B::ONE, B::CONSTANT_COLOR, B::ONE, B::ZERO]), Err(refusal::BLEND_SWAP_CONSTANT));
    assert_eq!(swap_blend(alt, n, [B::ONE, B::ONE, B::ONE, B::ONE_MINUS_CONSTANT_COLOR]), Err(refusal::BLEND_SWAP_CONSTANT));
    // Alpha moved into a colour channel (STD_REV, ALT_REV, two channels with alpha, the alpha-only target): no fixed-function blend.
    for (l, k, s) in [(10, 0, 2), (10, 0, 3), (14, 7, 2), (3, 0, 1), (3, 0, 3), (5, 7, 2), (1, 0, 3)] {
        let (z, n) = order(l, k, s);
        assert_eq!(swap_blend(z, n, plain), Err(refusal::BLEND_SWAP_ALPHA_MOVED), "({l},{k},{s})");
    }
}

/// CB_COLORn_INFO.ENDIAN reverses the bytes of each 16 or 32 bit unit of the stored element after the swap places the channels (Mesa
/// `do_endian_swap`, `ac_formats.c`: 8_8_8_8 ALT_REV under 8IN32 is ALT, ALT under 8IN32 is ALT_REV, 8_8 STD_REV under 8IN16 is STD), so for the
/// formats whose channels are one byte it composes with the swap order as a permutation; every other endian is a named stop.
#[test]
fn endian_composes_with_the_swap_order_for_one_byte_channels() {
    use rdna::translate::{mrt_order, mrt_swz, mrt_swz_of};
    let plan = |l, k, s, e| format_table::color_plan_endian(l, k, s, e);
    // Must change nothing: endian 0 is `color_plan`.
    for (l, k, s) in [(10, 0, 0), (10, 0, 1), (10, 6, 1), (3, 0, 2), (12, 7, 3), (1, 0, 3), (16, 0, 2)] {
        assert_eq!(plan(l, k, s, 0), format_table::color_plan(l, k, s), "({l},{k},{s})");
    }
    // 8_8_8_8: 8IN32 reverses the four bytes, 8IN16 exchanges each pair. The Mesa folds: ALT_REV under 8IN32 is ALT, ALT is ALT_REV.
    let rgba = |s: u8, e: u32| plan(10, 0, u32::from(s), e);
    assert_eq!(rgba(0, 2), Ok(ColorPlan { format: F::R8G8B8A8_UNORM, swz: u32::from(mrt_swz_of([3, 2, 1, 0])) }));
    assert_eq!(rgba(3, 2), Ok(ColorPlan { format: F::R8G8B8A8_UNORM, swz: u32::from(mrt_swz(4, 1).unwrap()) }));
    assert_eq!(rgba(1, 2), Ok(ColorPlan { format: F::R8G8B8A8_UNORM, swz: u32::from(mrt_swz(4, 3).unwrap()) }));
    assert_eq!(rgba(2, 2), Ok(ColorPlan { format: F::R8G8B8A8_UNORM, swz: 0 }));
    assert_eq!(rgba(0, 1), Ok(ColorPlan { format: F::R8G8B8A8_UNORM, swz: u32::from(mrt_swz_of([1, 0, 3, 2])) }));
    // Every swap order of every number type under both: the order is the swap's order read through the byte permutation.
    for k in [0, 1, 4, 5] {
        for s in 0..4u8 {
            for (e, perm) in [(1u32, [1usize, 0, 3, 2]), (2, [3, 2, 1, 0])] {
                let order = mrt_order(4, s).unwrap();
                let want = mrt_swz_of([order[perm[0]], order[perm[1]], order[perm[2]], order[perm[3]]]);
                let got = plan(10, k, u32::from(s), e).unwrap();
                assert_eq!((got.swz, target_name(got.format)), (u32::from(want), target_name(format_table::color_plan(10, k, 0).unwrap().format)), "({k},{s},{e})");
            }
        }
    }
    // 8_8: 8IN16 exchanges the two channels, so STD_REV under it is STD.
    assert_eq!(plan(3, 0, 0, 1), Ok(ColorPlan { format: F::R8G8_UNORM, swz: u32::from(mrt_swz_of([1, 0, 2, 3])) }));
    assert_eq!(plan(3, 0, 2, 1), Ok(ColorPlan { format: F::R8G8_UNORM, swz: 0 }));
    assert_eq!(plan(3, 6, 0, 1), Ok(ColorPlan { format: F::R8G8_SRGB, swz: u32::from(mrt_swz_of([1, 0, 2, 3])) }));
    // sRGB 8_8_8_8 keeps alpha in channel 3 only where the byte order does: 8IN32 STD puts alpha first (stop), 8IN32 ALT_REV is ALT (admitted).
    assert!(plan(10, 6, 0, 2).is_err());
    assert_eq!(plan(10, 6, 3, 2), Ok(ColorPlan { format: F::R8G8B8A8_SRGB, swz: u32::from(mrt_swz(4, 1).unwrap()) }));
    // The stops: an ENDIAN unit longer than the element (it spans pixels: 8IN64 on 8_8_8_8, 8IN16 on one byte, 8IN32 on 8_8), sRGB with the
    // alpha in an encoded channel, and a field wider than its bits. Every channel wider than a byte, 8IN64 where the element has eight bytes and
    // the packed layouts are the unsigned format of the element with the CB's packing (covcb2t2r2b, `the_packed_orders...` below).
    for (l, k, s, e) in [(10, 0, 0, 3), (3, 0, 0, 3), (3, 0, 0, 2), (1, 0, 0, 1), (1, 0, 0, 2), (1, 0, 0, 3), (2, 0, 0, 2), (2, 0, 0, 3), (4, 4, 0, 3),
        (10, 6, 0, 2), (10, 0, 0, 4), (40, 0, 0, 1)] {
        assert!(plan(l, k, s, e).is_err(), "({l},{k},{s},{e})");
    }
    for (l, k, s, e, bytes) in [(12, 7, 0, 1, 8u8), (12, 7, 0, 2, 8), (12, 7, 0, 3, 8), (14, 7, 0, 2, 16), (2, 0, 0, 1, 2), (5, 7, 0, 1, 4), (9, 0, 0, 2, 4), (16, 0, 0, 1, 2), (6, 7, 0, 2, 4)] {
        let p = plan(l, k, s, e).unwrap_or_else(|why| panic!("({l},{k},{s},{e}): {why}"));
        assert_eq!(p.format, format_table::pack_format(bytes), "({l},{k},{s},{e})");
        assert_eq!(p.swz >> 16, (l | k << 5 | s << 8 | e << 10), "({l},{k},{s},{e}): the code");
    }
    // Through the store's entry point: the spec takes the plain format, or stops at `target_endian_unmapped`.
    let mut r = Regs::new();
    set(&mut r, 0x28C60, 0x10bf_9000);
    set(&mut r, 0x28EC0, (63 << 14) | 31);
    set(&mut r, 0x28EE0, 27 << 14);
    for (info, want) in [
        ((10 << 2) | 2, Ok(F::R8G8B8A8_UNORM)), ((10 << 2) | 1 | (1 << 11), Ok(F::R8G8B8A8_UNORM)), ((3 << 2) | 1, Ok(F::R8G8_UNORM)),
        ((10 << 2) | 3, Err(name::TARGET_ENDIAN)), ((12 << 2) | (7 << 8) | 1, Ok(F::R32G32_UINT)), ((10 << 2) | (6 << 8) | 2, Err(name::TARGET_ENDIAN)),
    ] {
        set(&mut r, 0x28C70, info);
        assert_eq!(color_target_spec(&r, 0).map(|t| t.format), want, "info {info:#x}");
    }
}

fn target_name(format: vk::Format) -> String {
    format!("{format:?}")
}
