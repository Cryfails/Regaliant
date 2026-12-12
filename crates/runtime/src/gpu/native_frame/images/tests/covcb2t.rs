//! covcb2t (second pass of the CB colour targets): the rows of CB_COLORn_* whose PS5 result the engine gives the PC way, and the ones that stay a
//! named refusal with the source.
//!
//! Sources: AMD gfx103 register database (`gfx103.json`, CB_COLOR0_INFO / ATTRIB3), Mesa `ac_translate_colorswap` for the COMP_SWAP orders
//! (`images::format_table::swapped_color_pair`), AMD addrlib `Gfx10Lib::ValidateSwModeParams` for the swizzle modes (`detile::on_chip_2d`).
//!
//! Cost per frame: none. These tests run no device and add no code to the frame path.

use super::*;

fn colour_regs(slot: u32) -> Regs {
    let mut r = Regs::new();
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
    set(&mut r, 0x28EC0 + 4 * slot, (63 << 14) | 31);
    set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    set(&mut r, 0x28C70 + 0x3C * slot, 10 << 2);
    r
}

/// COLOR_SW_MODE (CB_COLORn_ATTRIB3 bits 18:14) takes every value of its 5 bit field: the register decode keeps the value, and the layout of the
/// engine's own `detile` is either laid out (linear and the 14 thin modes addrlib offers on the console's non-RB+ chip) or refused as
/// `swizzle_mode_not_on_chip` (the R, Z, S and D modes addrlib's `Gfx10Rsrc2dSwModeMask` leaves out, and the VAR modes, which need the RB+ block
/// size). 0067: the console cannot make such a surface, so no PS5 result exists to give: the refusal is the sourced name.
#[test]
fn covcb2t_sw_mode_every_value_on_a_colour_target() {
    let slot = 1u32;
    let mut r = colour_regs(slot);
    let mut laid_out = 0;
    for sw in 0..32u32 {
        set(&mut r, 0x28EE0 + 4 * slot, sw << 14);
        let spec = color_target_spec(&r, slot).unwrap_or_else(|why| panic!("mode {sw}: {why}"));
        assert_eq!(spec.sw_mode, sw);
        let mut desc = crate::gpu::native_frame::images::target_spec::target_desc(&spec, false).unwrap();
        if sw == 0 {
            desc.linear_pitch = Some(spec.width);
        }
        let on = detile::on_chip_2d(sw);
        match NativeLayout::for_game(&desc) {
            Ok(_) => {
                assert!(on, "mode {sw}");
                laid_out += 1;
            }
            Err(e) => {
                assert!(!on, "mode {sw}: {e}");
                assert_eq!(e.name(), "swizzle_mode_not_on_chip", "mode {sw}");
            }
        }
    }
    // Linear and the 14 thin modes.
    assert_eq!(laid_out, 15);
    // Must change nothing: the saves' modes (24 to 27) are laid out.
    for sw in 24..=27u32 {
        assert!(detile::on_chip_2d(sw), "mode {sw}");
    }
}

/// COMP_SWAP orders that name a Vulkan packed format of the same bits are taken where the device reports the format (Vulkan 1.3 for the 4444
/// formats, Vulkan 1.4 or maintenance5 for A1B5G5R5), through the register decode; an unreported format is the unmapped stop `target_format_unmapped`.
/// Made-up device reports: the same code runs on every device.
#[test]
fn covcb2t_swapped_formats_follow_the_device_report() {
    let slot = 1u32;
    let mut r = colour_regs(slot);
    let info = 0x28C70 + 0x3C * slot;
    let word = |format: u32, kind: u32, swap: u32| (format << 2) | (kind << 8) | (swap << 11);
    for (m5, f4444) in [(false, false), (true, false), (false, true), (true, true)] {
        format_table::made_up_color_device(m5, f4444);
        // 4444 STD is A4B4G4R4 and ALT is A4R4G4B4 (Vulkan 1.3); STD_REV R4G4B4A4 and ALT_REV B4G4R4A4 are Vulkan 1.0 formats.
        for (swap, want, needs) in [(0u32, vk::Format::A4B4G4R4_UNORM_PACK16, f4444), (1, vk::Format::A4R4G4B4_UNORM_PACK16, f4444),
            (2, vk::Format::R4G4B4A4_UNORM_PACK16, true), (3, vk::Format::B4G4R4A4_UNORM_PACK16, true)] {
            set(&mut r, info, word(19, 0, swap));
            let got = color_target_spec(&r, slot).map(|t| t.format);
            // A format the device does not report is the unsigned format of the element's size with the CB's packing in the pixel stage's
            // second form (covcb2t2r2b: the named fallback, the same bytes).
            assert_eq!(got, if needs { Ok(want) } else { Ok(vk::Format::R16_UINT) }, "4_4_4_4 swap {swap} maintenance5 {m5} 4444 {f4444}");
        }
        // 1_5_5_5 STD is A1B5G5R5 (Vulkan 1.4 or maintenance5); ALT is A1R5G5B5 (Vulkan 1.0).
        set(&mut r, info, word(17, 0, 0));
        assert_eq!(color_target_spec(&r, slot).map(|t| t.format), if m5 { Ok(vk::Format::A1B5G5R5_UNORM_PACK16_KHR) } else { Ok(vk::Format::R16_UINT) });
        set(&mut r, info, word(17, 0, 1));
        assert_eq!(color_target_spec(&r, slot).map(|t| t.format), Ok(vk::Format::A1R5G5B5_UNORM_PACK16));
        // Must change nothing: the title's formats do not depend on the report.
        for (fmt, kind, want) in [(10u32, 0u32, vk::Format::R8G8B8A8_UNORM), (10, 6, vk::Format::R8G8B8A8_SRGB), (9, 0, vk::Format::A2B10G10R10_UNORM_PACK32)] {
            set(&mut r, info, word(fmt, kind, 0));
            assert_eq!(color_target_spec(&r, slot).map(|t| t.format), Ok(want));
        }
    }
    format_table::made_up_color_device(true, true);
}

/// Must change nothing: the registers the saves write decode to the same target as before (RGBA8 UNORM, mode 27, one slice, one sample).
#[test]
fn covcb2t_saves_words_unchanged() {
    let slot = 1u32;
    let r = colour_regs(slot);
    let spec = color_target_spec(&r, slot).unwrap();
    assert_eq!((spec.format, spec.width, spec.height, spec.layers, spec.slice, spec.slice_count, spec.sw_mode, spec.samples, spec.compressed),
        (vk::Format::R8G8B8A8_UNORM, 64, 32, 1, 0, 1, 27, 1, false));
}
