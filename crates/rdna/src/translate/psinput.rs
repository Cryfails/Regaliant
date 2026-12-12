//! The pixel stage's layout VGPRs the translation has no value for (`SPI_PS_INPUT_ADDR` bits 3, 7, 13 and 15).
//!
//! The decode (`stagedecode`) takes the layout bits: a program that never names the VGPR a bit lays out cannot read the value the hardware
//! started it with there (`vgprs::names_vgpr`), so the bit changes nothing it can see. A program that does name one is refused here, by the
//! name of what is missing, never given a zero or a guess:
//!
//! * PERSP_PULL_MODEL (bit 3, three VGPRs): RADV `radv_compute_spi_ps_input` sets it for `reads_barycentric_model`; the order of its
//!   {1/W, I/W, J/W} values is the NIR lowering of `load_barycentric_model` and LLPC's `evalIjOffsetSmooth`, which no local text holds
//!   (gitlab.freedesktop.org answers automated clients with an access wall, the GitHub paths 404): `ps_pull_model_order_unread`.
//! * LINE_STIPPLE_TEX (bit 7): RADV sets it only as a dummy ("uses the least number of initialized VGPRs"), never read. Vulkan gives
//!   stippling to the fixed-function rasterizer (VK_EXT_line_rasterization) and no shader-visible stipple coordinate; computing the
//!   hardware's stipple counter in the shader would imitate AMD hardware (not native): `ps_line_stipple_tex_read`.
//! * ANCILLARY (bit 13) outside a per-sample stage: only the sample id of a per-sample stage has a value (LLPC `BuiltInSampleId`); shading
//!   rate, layer and fully-covered fields have no source here: `ps_ancillary_read`.
//! * POS_FIXED_PT (bit 15): RADV sets it for `reads_pixel_coord`; the packing of the integer position is the NIR lowering of
//!   `load_pixel_coord`, not readable here: `ps_pos_fixed_pt_packing_unread`.
//!
//! A SAMPLE or CENTROID barycentric pair named by a stage that meets several samples is refused too (`INTERP_LOCATION_UNOFFERED`).
//!
//! Cost: nothing for a program whose layout has none of the four bits; otherwise one `names_vgpr` pass per bit, once per translation.

use super::{Spec, SampleMode};
use crate::Inst;

pub const PULL_MODEL_READ: &str = "ps_pull_model_order_unread";
pub const LINE_STIPPLE_TEX_READ: &str = "ps_line_stipple_tex_read";
pub const ANCILLARY_READ: &str = "ps_ancillary_read";
pub const POS_FIXED_PT_READ: &str = "ps_pos_fixed_pt_packing_unread";
/// A SAMPLE or CENTROID barycentric pair named by a stage that meets several samples: `mem::stage_inputs` fills those pairs with the pixel
/// center's coordinates, exact only for one sample per pixel. The native fix is the `Centroid` and `Sample` decorations of Vulkan's
/// `BaryCoordKHR` (Vulkan, Interfaces); named open for the lead (piece covspips3), not built here.
pub const INTERP_LOCATION_UNOFFERED: &str = "ps_interp_location_unoffered";

/// The VGPRs each `SPI_PS_INPUT_ADDR` bit lays out (the translation's own table, `mem::PS_INPUT_VGPRS`).
const VGPRS: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];

/// The refusal of the layout VGPRs `code` reads that the translation has no value for, or `None`. A program the decode could not size
/// gives the sizing refusal's name.
pub(super) fn layout_refusal(code: &[Inst], spec: &Spec) -> Result<Option<&'static str>, String> {
    let addr = spec.ps_input_addr;
    const UNVALUED: u32 = (1 << 3) | (1 << 7) | (1 << 13) | (1 << 15);
    // PERSP_SAMPLE, PERSP_CENTROID, LINEAR_SAMPLE, LINEAR_CENTROID.
    const LOCATIONS: u32 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6);
    let several = spec.sample_mode != SampleMode::Single;
    if addr & (UNVALUED | if several { LOCATIONS } else { 0 }) == 0 {
        return Ok(None);
    }
    let mut at = 0u32;
    for bit in 0..16u32 {
        if addr & (1 << bit) == 0 {
            continue;
        }
        let n = VGPRS[bit as usize];
        let name = match bit {
            0 | 2 | 4 | 6 if several => Some(INTERP_LOCATION_UNOFFERED),
            3 => Some(PULL_MODEL_READ),
            7 => Some(LINE_STIPPLE_TEX_READ),
            13 if spec.sample_mode != SampleMode::PerSample => Some(ANCILLARY_READ),
            15 => Some(POS_FIXED_PT_READ),
            _ => None,
        };
        if let Some(name) = name {
            for k in 0..n {
                if crate::vgprs::names_vgpr(code, at + k).map_err(|r| r.name.to_string())? {
                    return Ok(Some(name));
                }
            }
        }
        at += n;
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(words: &[u32]) -> Vec<Inst> {
        crate::decode_program(words).unwrap()
    }

    fn spec(addr: u32, mode: SampleMode) -> Spec {
        let mut s = crate::translate::tests::ps_spec(&[]);
        s.ps_input_addr = addr;
        s.sample_mode = mode;
        s
    }

    // v_mov_b32 v0, v3 ; s_endpgm        (names v0 and v3)
    const READ_V3: [u32; 2] = [0x7e00_0303, 0xbf81_0000];

    #[test]
    fn covspips2_layout_bits_none_of_the_four_change_nothing() {
        // POS_X (bit 8) and PERSP_CENTER (bit 1) only: the program is never scanned and nothing is refused.
        let c = code(&READ_V3);
        assert_eq!(layout_refusal(&c, &spec((1 << 1) | (1 << 8), SampleMode::Single)), Ok(None));
        assert_eq!(layout_refusal(&c, &spec(0, SampleMode::Single)), Ok(None));
    }

    #[test]
    fn covspips2_layout_bits_unread_vgpr_is_taken_and_read_vgpr_is_refused_by_name() {
        let c = code(&READ_V3);
        // PERSP_CENTER (2 VGPRs: v0, v1) then POS_FIXED_PT: v2. The program reads v3, which is not laid out by the fixed point bit.
        assert_eq!(layout_refusal(&c, &spec((1 << 1) | (1 << 15), SampleMode::Single)), Ok(None));
        // POS_FIXED_PT alone is v0: the program names v0 (its destination).
        assert_eq!(layout_refusal(&c, &spec(1 << 15, SampleMode::Single)), Ok(Some(POS_FIXED_PT_READ)));
        // PULL_MODEL is v0..v2 alone; with PERSP_CENTER before it, v2..v4, which holds v3.
        assert_eq!(layout_refusal(&c, &spec((1 << 1) | (1 << 3), SampleMode::Single)), Ok(Some(PULL_MODEL_READ)));
        assert_eq!(layout_refusal(&c, &spec(1 << 3, SampleMode::Single)), Ok(Some(PULL_MODEL_READ)));
        // LINE_STIPPLE_TEX after PERSP_CENTER and PERSP_CENTROID (4 VGPRs): v4; the program names v0 and v3 only.
        assert_eq!(layout_refusal(&c, &spec((1 << 1) | (1 << 2) | (1 << 7), SampleMode::Single)), Ok(None));
        assert_eq!(layout_refusal(&c, &spec(1 << 7, SampleMode::Single)), Ok(Some(LINE_STIPPLE_TEX_READ)));
    }

    #[test]
    fn covspips2_layout_bits_sample_and_centroid_pairs_are_refused_only_when_samples_are_met_and_named() {
        let c = code(&READ_V3);
        // PERSP_SAMPLE is v0, v1; the program names v0. PERSP_CENTER alone (bit 1) is v0 too but never refused.
        for mode in [SampleMode::Multi, SampleMode::PerSample] {
            assert_eq!(layout_refusal(&c, &spec(1 << 0, mode)), Ok(Some(INTERP_LOCATION_UNOFFERED)));
            assert_eq!(layout_refusal(&c, &spec(1 << 1, mode)), Ok(None));
            // LINEAR_CENTROID (bit 6) after PERSP_CENTER (2 VGPRs) is v2, v3: the program names v3.
            assert_eq!(layout_refusal(&c, &spec((1 << 1) | (1 << 6), mode)), Ok(Some(INTERP_LOCATION_UNOFFERED)));
            // CENTROID pair laid out but never named: taken.
            assert_eq!(layout_refusal(&c, &spec((1 << 1) | (1 << 2) | (1 << 6), mode)), Ok(Some(INTERP_LOCATION_UNOFFERED)));
        }
        // One sample per pixel: the center is exact for every pair, nothing changes.
        for bit in [0u32, 2, 4, 6] {
            assert_eq!(layout_refusal(&c, &spec(1 << bit, SampleMode::Single)), Ok(None));
        }
    }

    #[test]
    fn covspips2_layout_bits_ancillary_is_the_sample_id_only_for_a_per_sample_stage() {
        let c = code(&READ_V3);
        assert_eq!(layout_refusal(&c, &spec(1 << 13, SampleMode::Single)), Ok(Some(ANCILLARY_READ)));
        assert_eq!(layout_refusal(&c, &spec(1 << 13, SampleMode::Multi)), Ok(Some(ANCILLARY_READ)));
        assert_eq!(layout_refusal(&c, &spec(1 << 13, SampleMode::PerSample)), Ok(None));
    }
}
