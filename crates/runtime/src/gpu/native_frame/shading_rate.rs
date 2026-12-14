//! The fragment shading rate of a draw (covdbz4, rows COVDBZ-0034 and the draw's own rate GE_VRS_RATE).
//!
//! The console combines up to four rates for a draw: the draw's own rate A (`GE_VRS_RATE` when `VGT_DRAW_PAYLOAD_CNTL.EN_VRS_RATE`), the
//! vertex and primitive rates (combiners `PA_CL_VRS_CNTL.VERTEX_RATE_COMBINER_MODE` and `PRIMITIVE_RATE_COMBINER_MODE`, rows ctx-0640 and 0641,
//! PASSTHRU for every draw the engine admits, and the game's stages export no rate), and the HTILE rate H (`HTILE_RATE_COMBINER_MODE`, row
//! ctx-0642), the rate the depth surface's HTILE holds per 8x8 pixels (`DB_HTILE_SURFACE.VRS_HTILE_ENCODING` 1 or 2).
//!
//! Sources, each quoted where the rule is used:
//! - Mesa 26.3.2 `src/amd/registers/registers-manually-defined.json` (read as web text through sources.debian.org on 2026-12-12):
//!   register `GE_VRS_RATE` at 199052 (0x3098C), type with `RATE_X` bits 0 to 1 and `RATE_Y` bits 4 to 5. (The local `gfx103.json` lacks it.)
//! - Mesa `radv_cmd_buffer.c` (`radv_emit_fragment_shading_rate`, local `r6c/mesa-radv_cmd_buffer.c`): the field is written as
//!   `MIN2(2, size) - 1` (0 is 1, 1 is 2), the HTILE combiner field is Vulkan's `combiner_ops[1]` unchanged, and "When the current subpass
//!   has no VRS attachment, the VRS rates are expected to be 1x1".
//! - PAL `gfx9AbiToPipelineRegisters.h` (local): `EN_VRS_RATE` "Enable draw call VRS rate from GE_VRS_RATE. 00 - Suppress draw VRS rates
//!   01 - Send draw VRS rates to the PA". The field is bit 6 of `VGT_DRAW_PAYLOAD_CNTL` (Mesa `gfx103.json`).
//! - Mesa `ac_descriptors.h` (local `r6c/mesa-htile-words.txt`): the Z + VRS HTILE dword `zmask` bits 3:0, `sr0` 5:4, `vrs_x` 7:6, `smem`
//!   9:8, `vrs_y` 11:10, `zdelta` 17:12, `zbase` 31:18; "VRS fields are 0-based: (0, 0) means VRS 1x1" and `ac_descriptors.c` prints
//!   `1 << vrs_x`, `1 << vrs_y`.
//!
//! Best evidence (owner G391), named: the 2-bit codes of `GE_VRS_RATE` and the HTILE fields are log2 sizes (0 1x, 1 2x, 2 4x, 3 8x); RADV
//! writes only 0 and 1 and no text says what the hardware does with 2 and 3, so they are taken as 4x and 8x. A device that cannot shade at a
//! size is given the nearest finer one (`vrs_rate_clamped_finer`: never coarser than the console shades), a device without
//! `pipelineFragmentShadingRate` shades every draw at full rate (`vrs_rate_full`).
//!
//! Cost: a draw reads two registers (`PA_CL_VRS_CNTL`, `VGT_DRAW_PAYLOAD_CNTL`, plus `GE_VRS_RATE` only when its enable is set); the dynamic
//! state is one `vkCmdSetFragmentShadingRateKHR` per change of rate (`direct::emit::State::visit`).

use super::regs::{Regs, Space};
use super::targets::ctx;
use crate::gpu::native_pass::direct::part::Fsr;

/// `VGT_DRAW_PAYLOAD_CNTL` (context 0x28A98) bit 6: the draw's rate is `GE_VRS_RATE`'s.
const EN_VRS_RATE: u32 = 1 << 6;
/// `GE_VRS_RATE` (uconfig 0x3098C): the dword index in the uconfig space.
pub(crate) const GE_VRS_RATE_INDEX: u32 = (0x3098C - 0x30000) / 4;

/// The draw's own rate A as log2 sizes: 1x1 when `EN_VRS_RATE` is clear (whatever `GE_VRS_RATE` holds), else `RATE_X` (bits 1:0) and
/// `RATE_Y` (bits 5:4) of `GE_VRS_RATE`.
pub(crate) fn draw_rate_log2(regs: &Regs) -> [u8; 2] {
    if ctx(regs, 0x28A98) & EN_VRS_RATE == 0 {
        return [0, 0];
    }
    let word = regs.get(Space::Uc, GE_VRS_RATE_INDEX);
    [(word & 3) as u8, ((word >> 4) & 3) as u8]
}

/// Whether the depth surface's HTILE holds a shading rate for this draw: HTILE on (`DB_Z_INFO.TILE_SURFACE_ENABLE`, bit 29, or a stencil
/// plane alone, taken as possibly tiled), `VRS_HTILE_ENCODING` 1 (2BIT) or 2 (4BIT), and the Z + stencil HTILE layout that has the
/// VRS fields (a Z-only HTILE has none: `ac_descriptors.c` asserts `!vrs` for Z only).
pub(crate) fn htile_rate_present(regs: &Regs) -> bool {
    let (zinfo, sinfo) = (ctx(regs, 0x28040), ctx(regs, 0x28044));
    let (z_bound, s_bound) = (zinfo & 3 != 0, sinfo & 1 != 0);
    let tiled = (z_bound && zinfo & (1 << 29) != 0) || (s_bound && !z_bound);
    let encoding = (ctx(regs, 0x28ABC) >> 19) & 3;
    tiled && matches!(encoding, 1 | 2)
}

/// The game's `PA_CL_VRS_CNTL.HTILE_RATE_COMBINER_MODE` (bits 8:6).
pub(crate) fn htile_combiner(regs: &Regs) -> u8 {
    ((ctx(regs, 0x28848) >> 6) & 7) as u8
}

/// The shading rate state of a draw (`Fsr`), from registers the gate (`targets::draw_fields`) has admitted. `htile` says the pass holds the
/// HTILE rate attachment for this draw.
pub(crate) fn fsr_of(regs: &Regs, htile: bool) -> Fsr {
    let op = htile_combiner(regs).min(4);
    Fsr { log2: draw_rate_log2(regs), op, htile: htile && op != 0 && htile_rate_present(regs) }
}

/// The 2-bit field of one 8x8 tile's HTILE dword, as a log2 size: `vrs_x` (bits 7:6) and `vrs_y` (bits 11:10).
pub(crate) fn htile_word_rate_log2(word: u32) -> [u8; 2] {
    [((word >> 6) & 3) as u8, ((word >> 10) & 3) as u8]
}

/// The one-bit field of each rate of one 8x8 tile's HTILE dword with the 2BIT encoding (`VRS_HTILE_ENCODING` 1), as a log2 size (covdbz6, row COVDBZ-0034).
/// Source: PAL `src/core/hw/gfxip/gfx9/gfx9MaskRam.cpp`, `Gfx9Htile::GetInitialValue`, the table "Z, stencil, 2 bit VRS encoding": "VRS Y-rate 0" is bit 11 and
/// "VRS X-rate 0" is bit 10, "unused bits used to encode the LSB of the VRS X and Y rates" (so each rate is 0 or 1: 1 or 2 pixels, the 0 based codes of the 4BIT
/// fields, Mesa `ac_descriptors.h`: "(0, 0) means VRS 1x1").
pub(crate) fn htile_word_rate_log2_2bit(word: u32) -> [u8; 2] {
    [((word >> 10) & 1) as u8, ((word >> 11) & 1) as u8]
}

/// The Vulkan shading rate attachment texel for a log2 rate: Vulkan, `VK_KHR_fragment_shading_rate` ("Attachment Shading Rate"): the texel's
/// bits 3:2 are log2 of the width, bits 1:0 log2 of the height (`texel = (log2(w) << 2) | log2(h)`), values above 2 (4x) not defined, so
/// the console's 8x is held as 4x.
pub(crate) fn attachment_texel_code(log2: [u8; 2]) -> u8 {
    (log2[0].min(2) << 2) | log2[1].min(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regs_with(payload: u32, ge: u32, vrs_cntl: u32) -> Regs {
        let mut r = Regs::new();
        r.set(Space::Ctx, (0x28A98 - 0x28000) / 4, payload);
        r.set(Space::Uc, GE_VRS_RATE_INDEX, ge);
        r.set(Space::Ctx, (0x28848 - 0x28000) / 4, vrs_cntl);
        r
    }

    /// Every value of the two 2-bit fields, with the enable on and off: the draw's own rate is 1x1 without the enable whatever the register
    /// holds (PAL), and `1 << code` with it (Mesa's `RATE_X` bits 1:0 and `RATE_Y` bits 5:4); other bits of the register are not read.
    #[test]
    fn covdbz4_ge_vrs_rate_every_value() {
        for x in 0..4u32 {
            for y in 0..4u32 {
                for junk in [0u32, 0xFFFF_FFCC] {
                    let ge = x | (y << 4) | junk;
                    assert_eq!(draw_rate_log2(&regs_with(0, ge, 0)), [0, 0], "enable clear, GE_VRS_RATE {ge:#x}");
                    assert_eq!(draw_rate_log2(&regs_with(EN_VRS_RATE, ge, 0)), [x as u8, y as u8], "enable set, GE_VRS_RATE {ge:#x}");
                    // The other bits of VGT_DRAW_PAYLOAD_CNTL do not matter.
                    assert_eq!(draw_rate_log2(&regs_with(EN_VRS_RATE | 0x1A, ge, 0)), [x as u8, y as u8]);
                    assert_eq!(draw_rate_log2(&regs_with(0x1A, ge, 0)), [0, 0]);
                }
            }
        }
    }

    #[test]
    fn covdbz4_htile_word_rate_and_texel_code() {
        // zmask 0xF, sr0 3, smem 3, zdelta 0x3F, zbase 0x3FFF, vrs 1x1: the uncompressed word of Mesa `HTILE_ZS_VRS_UNCOMPRESSED`.
        let uncompressed = 0xF | (3 << 4) | (3 << 8) | (0x3F << 12) | (0x3FFF << 18);
        assert_eq!(htile_word_rate_log2(uncompressed), [0, 0]);
        for x in 0..4u32 {
            for y in 0..4u32 {
                let w = uncompressed | (x << 6) | (y << 10);
                assert_eq!(htile_word_rate_log2(w), [x as u8, y as u8]);
                assert_eq!(attachment_texel_code([x as u8, y as u8]), ((x.min(2) << 2) | y.min(2)) as u8);
            }
        }
        assert_eq!(attachment_texel_code([0, 0]), 0);
        assert_eq!(attachment_texel_code([1, 1]), 0b0101);
    }

    /// covdbz6, row COVDBZ-0034: the 2BIT dword (x rate bit 10, y rate bit 11), every pair, against the attachment texel code; the bits the 4BIT fields use
    /// (7:6 and the high bit of 11:10) are not read.
    #[test]
    fn covdbz6_htile_word_rate_2bit_and_texel_code() {
        let uncompressed = 0xF | (3 << 4) | (3 << 8) | (0x3F << 12) | (0x3FFF << 18);
        assert_eq!(htile_word_rate_log2_2bit(uncompressed), [0, 0]);
        for x in 0..2u32 {
            for y in 0..2u32 {
                for noise in [0u32, 3 << 6] {
                    let w = uncompressed | noise | (x << 10) | (y << 11);
                    assert_eq!(htile_word_rate_log2_2bit(w), [x as u8, y as u8], "x {x} y {y} noise {noise:#x}");
                    assert_eq!(attachment_texel_code(htile_word_rate_log2_2bit(w)), ((x << 2) | y) as u8);
                    assert_eq!(rdna::kernels::word_map::htile_rate_texel_2bit(w), attachment_texel_code(htile_word_rate_log2_2bit(w)));
                }
            }
        }
    }

    /// The HTILE rate is present only with HTILE on, an encoding of 1 or 2 and the combiner not PASSTHRU; the saves' words (encoding 0, combiner 0) give none.
    #[test]
    fn covdbz4_fsr_of_the_saves_words_is_full_rate() {
        let mut r = Regs::new();
        for (a, v) in [(0x28040u32, 0xA000_0183u32), (0x28044, 0x2000_0181), (0x28ABC, 0x40000)] {
            r.set(Space::Ctx, (a - 0x28000) / 4, v);
        }
        assert_eq!(fsr_of(&r, true), Fsr::default());
        assert!(!htile_rate_present(&r));
        let mut enc = r.clone();
        enc.set(Space::Ctx, (0x28ABC - 0x28000) / 4, 0x40000 | (2 << 19));
        enc.set(Space::Ctx, (0x28848 - 0x28000) / 4, 3 << 6);
        assert!(htile_rate_present(&enc));
        assert_eq!(fsr_of(&enc, true), Fsr { log2: [0, 0], op: 3, htile: true });
        assert_eq!(fsr_of(&enc, false), Fsr { log2: [0, 0], op: 3, htile: false });
    }
}
