//! The multisample state of a draw, from the CB, DB and PA registers, as Vulkan states it (or the name of the one thing it cannot).
//!
//! The state is Vulkan's multisample state of a draw into multisampled attachments: the rasterization sample count, the sample mask
//! (`drawstate::sample_mask`), alpha to coverage (`drawstate::alpha_to_coverage`), custom sample locations (VK_EXT_sample_locations,
//! `Locations::Custom`) and sample shading. Sources, each quoted where it is used:
//! * AMD's register database (Mesa `gfx103.json`: field names, bit positions) for what each register holds;
//! * RADV (AMD's own Vulkan driver, `radv_cmd_buffer.c`: `radv_emit_rasterization_samples`, `radv_emit_sample_locations_state`,
//!   `radv_convert_user_sample_locs`, `radv_compute_centroid_priority`) and radeonsi (`si_state.c` `si_emit_msaa_config`): what each
//!   writes for a Vulkan (or GL) multisample state is what that register word means in Vulkan. A word that is not one of theirs for any
//!   Vulkan state is a named refusal here, never a default;
//! * the Vulkan specification (primsrast: standard sample locations, custom sample locations; interfaces: SampleId and sample shading).
//!
//! Nothing here reads a device: `decide` is pure over the registers, and a device that does not offer the result refuses it at recording
//! (`direct::emit::State::validate`, the device's own report in `Capabilities`). A single-sample draw (PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES
//! clear, every written target one sample) takes the path it always took: `Raster::ONE`, no register beyond the ones it read before.
//!
//! Cost, per draw: single sample, none beyond one compare of PA_SC_AA_CONFIG (`log2_samples`) and the sample fields of the slot words
//! `slot_fields` already reads. Multisampled: about forty register loads and compares at state decode (`decide`), no allocation; the
//! custom locations path reads at most 32 more.

use super::regs::Regs;
use super::targets::{ctx, refusal as tr};

/// Refusal names of the multisample state (stable: holes-<i>.txt is matched by them).
pub mod refusal {
    /// PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES (bits 2:0, the log2 of the count) of 5 or more: the register database names no count above 16 samples (log2 4).
    /// 16 samples is a coverage count of the rasterizer (radeonsi `si_emit_msaa_config`: "S: Coverage samples (up to 16x)", colour fragments and Z
    /// samples "up to 8x"), so a draw that has a colour or depth attachment at 16 samples is EQAA (`target_eqaa_unmodeled`, or
    /// `msaa_target_samples_differ` for the 2-bit DB_Z_INFO.NUM_SAMPLES); a draw with no attachment is a 16-sample draw (`Raster::samples` 16).
    pub const SAMPLES_UNSUPPORTED: &str = "msaa_unsupported";
    /// A written colour slot's CB_COLORn_ATTRIB NUM_SAMPLES and NUM_FRAGMENTS (the log2 of each), or the bound depth plane's DB_Z_INFO.NUM_SAMPLES,
    /// is not the rasterization count: Vulkan requires the sample count of every attachment to be the rasterization sample count (VUID-vkCmdDraw-
    /// rasterizationSamples-07282 and its depth and stencil forms, with no mixed-samples extension enabled).
    pub const TARGET_SAMPLES_DIFFER: &str = "msaa_target_samples_differ";
    /// PA_SC_AA_CONFIG.MSAA_EXPOSED_SAMPLES (bits 22:20) is not MSAA_NUM_SAMPLES: fewer coverage bits are exposed to the shader than the
    /// rasterizer makes. Vulkan exposes one bit for each sample.
    pub const EXPOSED_SAMPLES: &str = "msaa_exposed_samples_differ";
    /// PA_SC_AA_CONFIG AA_MASK_CENTROID_DTMN (bit 4), DETAIL_TO_EXPOSED_MODE (25:24), SAMPLE_COVERAGE_ENCODING (bit 28), or a bit the register
    /// database names no field of, is set: RADV writes none of them for a Vulkan multisample state (the first two only for conservative
    /// rasterization).
    pub const AA_CONFIG_FIELD: &str = "msaa_aa_config_unmodeled";
    /// PA_SC_AA_CONFIG.MAX_SAMPLE_DIST (bits 16:13) is not the largest distance of a sample from the pixel centre in the game's own sample
    /// locations (RADV and radeonsi write that value, `radv_emit_rasterization_samples`).
    pub const MAX_SAMPLE_DIST: &str = "msaa_max_sample_dist_differs";
    /// PA_SC_MODE_CNTL_0.MSAA_ENABLE (bit 0) is clear for a multisampled draw: no longer a refusal (covpa2r). GL's multisample-disabled rasterization is
    /// fragment-centre rasterization with full coverage (OpenGL 4.6, 14.3.1; radeonsi `si_state.c` writes MSAA_ENABLE from the GL multisample enable), which
    /// `decide` gives as every sample at the pixel centre (custom locations of zero). The name stays for the tests and the holes files that name it.
    pub const MSAA_DISABLED: &str = "msaa_enable_clear";
    /// A one-sample draw (MSAA_ENABLE set: RADV `msaa_enable = rasterization_samples > 1 || enable_1x_user_sample_locs`, one sample at the application's
    /// location) with a sample location away from the pixel centre and a depth or stencil plane bound: the plane's depth history is tracked for the
    /// multisampled counts only (`depth_pattern`), so the draw is named; a colour-only draw takes the location as VK_EXT_sample_locations state with one sample.
    pub const ONE_SAMPLE_LOCATION_DEPTH: &str = "msaa_one_sample_location_depth";
    /// DB_EQAA MAX_ANCHOR_SAMPLES, MASK_EXPORT_NUM_SAMPLES or ALPHA_TO_MASK_NUM_SAMPLES (each the log2 of a count) is not the count RADV writes for
    /// the draw: the anchor count is the larger of the depth plane's and the rasterizer's, the other two the rasterizer's.
    pub const EQAA_SAMPLES: &str = "msaa_eqaa_samples_differ";
    /// DB_EQAA HIGH_QUALITY_INTERSECTIONS (bit 16) or STATIC_ANCHOR_ASSOCIATIONS (bit 20) clear for a multisampled draw: RADV writes both set, and no
    /// source says what the Vulkan coverage rules give with either clear.
    pub const EQAA_FLAGS: &str = "msaa_eqaa_flags_unproven";
    /// DB_EQAA.PS_ITER_SAMPLES (6:4) and PA_SC_MODE_CNTL_1.PS_ITER_SAMPLE (bit 16) disagree, or the iterated count is above the sample count: no
    /// RADV or radeonsi state writes that pair.
    pub const PS_ITER_INCONSISTENT: &str = "msaa_ps_iter_inconsistent";
    /// The pixel stage runs for some but not every sample of a pixel (DB_EQAA.PS_ITER_SAMPLES above 0 and below the sample count): RADV writes it
    /// for a Vulkan `minSampleShading` below 1 (`radv_get_ps_iter_samples`: the next power of two of `ceil(minSampleShading * samples)`). With shader
    /// objects (the device here) sample shading is not a state but a property of the program: "If a fragment shader entry point's interface
    /// includes an input variable decorated with SampleId, Sample Shading is considered enabled with a minSampleShading value of 1.0" (Vulkan,
    /// interfaces, SamplePosition; likewise SampleId), so only the full rate (`Raster::per_sample`) has a native form; an iteration count below the
    /// sample count stays this refusal.
    pub const PS_SAMPLE_RATE: &str = "ps_sample_rate_unmodeled";
    /// A per-sample draw (`Raster::per_sample`: its pixel stage reads SampleId) on a device that does not report the core feature `sampleRateShading`
    /// (Vulkan, VkPhysicalDeviceFeatures::sampleRateShading: "specifies whether Sample Shading and multisample interpolation are supported"; the SPIR-V
    /// capability SampleRateShading, which SampleId needs, requires it): the stage cannot be made, so the draw is stopped by name before its shader is.
    pub const PER_SAMPLE_SHADING_UNAVAILABLE: &str = "per_sample_shading_unavailable";
    /// A multisampled draw with more than one pixel of differing custom locations at 16 samples (a 2x2 grid is 64 locations; the deferred
    /// `ShaderState::SampleLocations` holds 32): refused by name, the 1x1 grid of 16 samples is a state.
    pub const LOCATIONS_GRID_16: &str = "msaa_locations_grid_16";
    /// PA_SC_CENTROID_PRIORITY_0 and _1 are not the priorities RADV derives from the sample locations (`radv_compute_centroid_priority`).
    pub const CENTROID_PRIORITY: &str = "msaa_centroid_priority_differs";
    /// A CB RESOLVE draw (CB_COLOR_CONTROL.MODE 3) whose registers are not the one form radeonsi's `si_do_CB_resolve` writes: slot 0 the source with
    /// more than one sample, slot 1 the one-sample destination, both written surfaces of one format and size in a single layer, the full channel
    /// mask on slot 1, no blend, no depth or stencil plane.
    pub const RESOLVE_FORM: &str = "msaa_resolve_form_unmodeled";
}

/// The two surfaces of a CB RESOLVE draw: `source` (slot 0, `1 << log2` samples) is resolved into `dest` (slot 1, one sample) by `mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvePair {
    pub source: super::targets::ColorTarget,
    pub dest: super::targets::ColorTarget,
    pub samples: u32,
    /// Vulkan's resolve mode of the pair (`resolve_mode`): AVERAGE for a format that is not an integer, SAMPLE_ZERO for one that is.
    pub mode: ash::vk::ResolveModeFlags,
}

/// Vulkan permits SAMPLE_ZERO for integer colour attachments. AMD's
/// radeonsi si_msaa_resolve_blit_via_CB excludes pure integers from CB resolve,
/// so the guest's result for that form is unproved. Noninteger CB resolve uses AVERAGE.
pub fn resolve_mode(integer: bool) -> Result<ash::vk::ResolveModeFlags, &'static str> {
    if integer { Err(refusal::RESOLVE_FORM) } else { Ok(ash::vk::ResolveModeFlags::AVERAGE) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachmentSamples {
    pub samples: u8,
    pub promotion: Option<SamplePromotion>,
}

/// Expand stored samples into a transient attachment on load, then select any
/// replica on store. This requires proof that replicas remain identical after
/// all updates, including masks, blending and tests, and that the shader sees
/// the original sample IDs and positions. A sample map alone is insufficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplePromotion {
    pub load_from: [u8; 16],
    pub identical_replicas_proven: bool,
}

impl SamplePromotion {
    /// Invert a surjective source map by selecting the first replica. This works
    /// for color, depth and stencil, including integer data, without averaging.
    pub fn store_from(self, raster: u8, stored: u8) -> Result<[u8; 16], &'static str> {
        if !valid_count(raster) || !valid_count(stored) || stored > raster {
            return Err(refusal::TARGET_SAMPLES_DIFFER);
        }
        if !self.identical_replicas_proven {
            return Err("msaa_sample_replicas_unproven");
        }
        let mut source = [u8::MAX; 16];
        for (sample, &slot) in (0..raster).zip(&self.load_from) {
            if slot >= stored {
                return Err("msaa_sample_map_invalid");
            }
            let first = &mut source[usize::from(slot)];
            *first = (*first).min(sample);
        }
        if source[..usize::from(stored)].contains(&u8::MAX) {
            return Err("msaa_sample_map_invalid");
        }
        Ok(source)
    }
}

fn valid_count(samples: u8) -> bool {
    samples.is_power_of_two() && samples <= 16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachmentSamplesPath {
    Matching,
    NativeMixed,
    PromoteToRaster,
}

/// Plan over all attached color, depth and stencil aspects. `exact_native_mixed`
/// is device support for the whole tuple and its source coverage/association
/// rules, not merely support for an extension. `common_offered` means every
/// mismatched aspect can be loaded and stored through its temporary at the
/// original raster count. Existing depth/stencil and color have separate maps.
pub fn attachment_samples_path(
    raster: u8, aspects: &[AttachmentSamples], exact_native_mixed: bool, common_offered: bool,
) -> Result<AttachmentSamplesPath, &'static str> {
    if !valid_count(raster) || aspects.iter().any(|a| !valid_count(a.samples)) {
        return Err(refusal::SAMPLES_UNSUPPORTED);
    }
    if aspects.iter().all(|a| a.samples == raster) {
        return Ok(AttachmentSamplesPath::Matching);
    }
    if exact_native_mixed {
        return Ok(AttachmentSamplesPath::NativeMixed);
    }
    if !common_offered {
        return Err(refusal::TARGET_SAMPLES_DIFFER);
    }
    for aspect in aspects.iter().filter(|a| a.samples != raster) {
        let promotion = aspect.promotion.ok_or("msaa_sample_map_unproven")?;
        promotion.store_from(raster, aspect.samples)?;
    }
    Ok(AttachmentSamplesPath::PromoteToRaster)
}

#[cfg(test)]
mod n13r_samples_tests {
    use super::*;

    #[test]
    fn n13r_mixed_attachments_need_exact_native_support_or_exact_transfer() {
        let full = AttachmentSamples { samples: 4, promotion: None };
        let mixed = AttachmentSamples { samples: 2, promotion: None };
        assert_eq!(attachment_samples_path(4, &[full], false, false), Ok(AttachmentSamplesPath::Matching));
        assert_eq!(attachment_samples_path(4, &[full, mixed], true, false), Ok(AttachmentSamplesPath::NativeMixed));
        assert_eq!(attachment_samples_path(4, &[full, mixed], false, false), Err(refusal::TARGET_SAMPLES_DIFFER));
        assert_eq!(attachment_samples_path(4, &[full, mixed], false, true), Err("msaa_sample_map_unproven"));
        assert_eq!(attachment_samples_path(3, &[mixed], true, true), Err(refusal::SAMPLES_UNSUPPORTED));

        let mut promotion = SamplePromotion { load_from: [0; 16], identical_replicas_proven: true };
        promotion.load_from[..4].copy_from_slice(&[1, 0, 0, 1]);
        let promoted = AttachmentSamples { promotion: Some(promotion), ..mixed };
        assert_eq!(attachment_samples_path(4, &[full, promoted], false, true), Ok(AttachmentSamplesPath::PromoteToRaster));
        let source = [36, 221];
        let temporary = promotion.load_from[..4].iter().map(|&i| source[usize::from(i)]).collect::<Vec<_>>();
        assert_eq!(temporary, [221, 36, 36, 221]);
        assert_eq!(promotion.store_from(4, 2).unwrap()[..2], [1, 0]);
        assert_eq!(SamplePromotion { identical_replicas_proven: false, ..promotion }.store_from(4, 2),
            Err("msaa_sample_replicas_unproven"));
        assert_eq!(SamplePromotion { load_from: [0; 16], ..promotion }.store_from(4, 2), Err("msaa_sample_map_invalid"));
        assert_eq!(SamplePromotion { load_from: [2; 16], ..promotion }.store_from(4, 2), Err("msaa_sample_map_invalid"));
    }
}

/// The samples of the rasterizer and where they are. `samples` is 1, 2, 4, 8 or 16 (16 only without an attachment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Raster {
    pub samples: u32,
    pub locations: Locations,
    /// The pixel stage runs once for every sample of a pixel (DB_EQAA.PS_ITER_SAMPLES the log2 of the count, PA_SC_MODE_CNTL_1.PS_ITER_SAMPLE set):
    /// sample shading at the full rate, which a shader-object pixel stage has by reading SampleId (the stage's `Spec::sample_mode`).
    pub per_sample: bool,
}

impl Raster {
    /// One sample per pixel: what every draw of the saved frames has.
    pub const ONE: Raster = Raster { samples: 1, locations: Locations::Standard, per_sample: false };
}

impl Default for Raster {
    fn default() -> Self {
        Raster::ONE
    }
}

/// Where the samples of a pixel are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Locations {
    /// The Vulkan standard locations of the sample count (`standard`), which `VkPhysicalDeviceLimits::standardSampleLocations` says the device uses.
    #[default]
    Standard,
    /// Locations of the game's own (VK_EXT_sample_locations): `packed[8 * pixel + sample]` holds the hardware's signed 4-bit x (low nibble) and y
    /// (high nibble), in sixteenths of a pixel from its centre, of each sample of pixel X0Y0, X1Y0, X0Y1, X1Y1 (a grid of 1x1 holds only pixel 0, whose
    /// entries are `packed[..samples]`: 16 samples fill 16 entries and have no 2x2 grid, `msaa_locations_grid_16`).
    Custom { grid2: bool, packed: [u8; 32] },
}

/// The Vulkan standard sample locations (primsrast, "Multisampling", the standard sample locations table; origin at the pixel's upper left):
/// 2 samples (0.75, 0.75) (0.25, 0.25); 4 samples (0.375, 0.125) (0.875, 0.375) (0.125, 0.625) (0.625, 0.875); 8 samples (0.5625, 0.3125)
/// (0.4375, 0.6875) (0.8125, 0.5625) (0.3125, 0.1875) (0.1875, 0.8125) (0.0625, 0.4375) (0.6875, 0.9375) (0.9375, 0.0625).
const STANDARD_2: [(f32, f32); 2] = [(0.75, 0.75), (0.25, 0.25)];
const STANDARD_4: [(f32, f32); 4] = [(0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)];
const STANDARD_8: [(f32, f32); 8] = [(0.5625, 0.3125), (0.4375, 0.6875), (0.8125, 0.5625), (0.3125, 0.1875), (0.1875, 0.8125), (0.0625, 0.4375), (0.6875, 0.9375), (0.9375, 0.0625)];
/// 16 samples (the same table, `VK_SAMPLE_COUNT_16_BIT`): (0.5625, 0.5625) (0.4375, 0.3125) (0.3125, 0.625) (0.75, 0.4375) (0.1875, 0.375) (0.625, 0.8125)
/// (0.8125, 0.6875) (0.6875, 0.1875) (0.375, 0.875) (0.5, 0.0625) (0.25, 0.125) (0.125, 0.75) (0.0, 0.5) (0.9375, 0.25) (0.875, 0.9375) (0.0625, 0.0).
const STANDARD_16: [(f32, f32); 16] = [
    (0.5625, 0.5625), (0.4375, 0.3125), (0.3125, 0.625), (0.75, 0.4375), (0.1875, 0.375), (0.625, 0.8125), (0.8125, 0.6875), (0.6875, 0.1875),
    (0.375, 0.875), (0.5, 0.0625), (0.25, 0.125), (0.125, 0.75), (0.0, 0.5), (0.9375, 0.25), (0.875, 0.9375), (0.0625, 0.0),
];

/// The Vulkan location of a hardware nibble pair (signed sixteenths of a pixel from the centre): `0.5 + v / 16`, the inverse of RADV's
/// `radv_convert_user_sample_locs` (`floorf((user - 0.5) * 16)`, clamped to -8..7), exact for every nibble.
pub fn vulkan_location(nibble: u8) -> (f32, f32) {
    let s = |v: u8| f32::from(((v & 0xF) as i8) << 4 >> 4) / 16.0 + 0.5;
    (s(nibble), s(nibble >> 4))
}

/// The locations to set as VK_EXT_sample_locations state for a draw of `samples` fragments, None for none: the game's own, or, on a device whose standard
/// locations are not the Vulkan table's (`standardSampleLocations` false), the table itself. One sample: only the game's own location (`one_sample`). The one rule of the draw's state
/// (`emit::State`) and of the depth image's layout transitions (`depth_locations`).
pub fn locations_to_set(samples: u32, locations: &Locations, standard_device: bool) -> Option<(bool, [u8; 32])> {
    if samples <= 1 && !matches!(locations, Locations::Custom { .. }) {
        return None;
    }
    match locations {
        Locations::Custom { grid2, packed } => Some((*grid2, *packed)),
        Locations::Standard if !standard_device => {
            let mut packed = [0u8; 32];
            packed[..16].copy_from_slice(&standard(samples)?);
            Some((false, packed))
        }
        Locations::Standard => None,
    }
}

/// Ordered sample locations used for depth history, including the Vulkan standard table.
/// A standard pattern is used only after `validate_samples` has proved the device uses it or can set it explicitly.
pub fn depth_pattern(samples: u32, locations: &Locations) -> Option<(u32, bool, [u8; 32])> {
    locations_to_set(samples, locations, false).map(|(grid2, mut packed)| {
        let per = samples as usize;
        if !grid2 {
            packed[per..].fill(0);
        } else {
            for pixel in packed.chunks_exact_mut(8) {
                pixel[per..].fill(0);
            }
        }
        (samples, grid2, packed)
    })
}

/// VUID-vkCmdDraw-sampleLocationsEnable-07485/07486: each requested grid dimension "must evenly divide"
/// the per-count grid dimension. VkPhysicalDeviceSampleLocationsPropertiesEXT reports the coordinate range
/// and subpixel precision. The input coordinates are exact multiples of 1/16.
pub fn locations_offered(caps: crate::gpu::native_pass::direct::device::Capabilities, samples: u32, grid2: bool, packed: &[u8; 32]) -> bool {
    if !matches!(samples, 1 | 2 | 4 | 8 | 16) || (grid2 && samples == 16) {
        return false;
    }
    let grid = if grid2 { 2 } else { 1 };
    let count_grid = caps.sample_location_grids[samples.trailing_zeros() as usize];
    if !(caps.sample_locations && caps.sample_location_counts.contains(ash::vk::SampleCountFlags::from_raw(samples)))
        || (0..2).any(|i| caps.sample_location_grid[i] < grid || count_grid[i] == 0 || count_grid[i] % grid != 0)
    {
        return false;
    }
    let multiple = 1 << (4 - caps.sample_location_bits.min(4));
    let [lo, hi] = caps.sample_location_range;
    let pixels = if grid2 { 4 } else { 1 };
    (0..pixels).all(|p| packed[8 * p..8 * p + samples as usize].iter().all(|&word| {
        let (x, y) = vulkan_location(word);
        [x, y].into_iter().all(|v| lo <= v && v <= hi && ((v * 16.0) as u32) % multiple == 0)
    }))
}

/// The Vulkan form of `locations_to_set`'s words: the location of sample `k` of the pixel at (x, y) of the grid is entry `(x + y * width) * samples + k`
/// (VkSampleLocationsInfoEXT; RADV `radv_convert_user_sample_locs`), the pixels in hardware order X0Y0, X1Y0, X0Y1, X1Y1; and the count of entries.
pub fn vulkan_locations(samples: u32, grid2: bool, packed: &[u8; 32]) -> ([ash::vk::SampleLocationEXT; 32], usize) {
    let per = samples as usize;
    let pixels = if grid2 { 4 } else { 1 };
    let mut locs = [ash::vk::SampleLocationEXT { x: 0.0, y: 0.0 }; 32];
    for p in 0..pixels {
        for k in 0..per {
            let (x, y) = vulkan_location(packed[8 * p + k]);
            locs[p * per + k] = ash::vk::SampleLocationEXT { x, y };
        }
    }
    (locs, pixels * per)
}

/// The hardware nibble of a Vulkan standard location: RADV's `floorf((u - 0.5) * 16)`, which is exact for the table's multiples of 1/16.
fn nibble_of(u: (f32, f32)) -> u8 {
    let c = |v: f32| (((v - 0.5) * 16.0).floor() as i32).clamp(-8, 7) as u8 & 0xF;
    c(u.0) | c(u.1) << 4
}

/// The standard locations of `samples` as hardware nibbles (the pair of each sample), None for a count with no standard locations here.
pub fn standard(samples: u32) -> Option<[u8; 16]> {
    let mut out = [0u8; 16];
    let table: &[(f32, f32)] = match samples {
        2 => &STANDARD_2,
        4 => &STANDARD_4,
        8 => &STANDARD_8,
        16 => &STANDARD_16,
        _ => return None,
    };
    for (o, &u) in out.iter_mut().zip(table) {
        *o = nibble_of(u);
    }
    Some(out)
}

/// PA_SC_AA_CONFIG (0x28BE0) MSAA_NUM_SAMPLES, bits 2:0, the log2 of the rasterizer's sample count: 0 to 4 (one to sixteen samples), else
/// `msaa_unsupported`. The one read a single-sample draw makes here.
pub fn log2_samples(regs: &Regs) -> Result<u32, &'static str> {
    log2_samples_field(ctx(regs, 0x28BE0) & 7)
}

pub(super) fn log2_samples_field(field: u32) -> Result<u32, &'static str> {
    match field {
        l @ 0..=4 => Ok(l),
        _ => Err(refusal::SAMPLES_UNSUPPORTED),
    }
}

/// A written colour slot's CB_COLORn_ATTRIB (bits 14:12 NUM_SAMPLES and 16:15 NUM_FRAGMENTS, each a log2) against the rasterizer's `log2`: more
/// samples than fragments is EQAA (`target_eqaa_unmodeled`, its FMASK maps them); a count that is not the rasterizer's is
/// `msaa_target_samples_differ`. With a rasterizer of one sample this is the old refusal for any count above one.
pub fn slot_samples(attrib: u32, log2: u32) -> Result<(), &'static str> {
    let (s, f) = ((attrib >> 12) & 7, (attrib >> 15) & 3);
    if s != f {
        return Err(tr::TARGET_EQAA_UNMODELED);
    }
    if f != log2 {
        return Err(refusal::TARGET_SAMPLES_DIFFER);
    }
    Ok(())
}

/// The bound depth plane's DB_Z_INFO.NUM_SAMPLES (bits 3:2, a log2) against the rasterizer's, for a plane the draw attaches.
pub fn plane_samples(zinfo: u32, log2: u32) -> Result<(), &'static str> {
    if (zinfo >> 2) & 3 != log2 {
        return Err(refusal::TARGET_SAMPLES_DIFFER);
    }
    Ok(())
}

/// DB_EQAA (0x28804) for a one-sample draw. PAL `gfx9MsaaState.cpp` and RADV
/// `radv_emit_rasterization_samples` set HIGH_QUALITY_INTERSECTIONS even at 1x,
/// independently of the sample counts. At 1x the Vulkan rasterizer supplies
/// the single sample's coverage for either setting of the hint.
pub fn eqaa_single(word: u32) -> Result<(), &'static str> {
    if word & EQAA_SINGLE_ZERO != 0 { Err(tr::TARGET_EQAA_UNMODELED) } else { Ok(()) }
}

const EQAA_NAMED: u32 = 0x0F3F_7777;
const HIGH_QUALITY_INTERSECTIONS: u32 = 1 << 16;
const EQAA_SINGLE_ZERO: u32 = EQAA_NAMED & !HIGH_QUALITY_INTERSECTIONS;

/// DB_EQAA of a multisampled draw. Values RADV writes for a Vulkan multisample state (`radv_emit_rasterization_samples`, the gfx10.3 branch):
/// HIGH_QUALITY_INTERSECTIONS (16), INCOHERENT_EQAA_READS (17) and STATIC_ANCHOR_ASSOCIATIONS (20) set; MAX_ANCHOR_SAMPLES (2:0) the log2 of the
/// larger of the depth samples and the rasterization samples (`log2_anchor`); PS_ITER_SAMPLES (6:4) the log2 of the iteration count (returned);
/// MASK_EXPORT_NUM_SAMPLES (10:8) and ALPHA_TO_MASK_NUM_SAMPLES (14:12) the log2 of the rasterization samples. OVERRASTERIZATION_AMOUNT
/// (26:24, conservative rasterization or smooth lines only), ENABLE_POSTZ_OVERRASTERIZATION (27), INTERPOLATE_COMP_Z (18), INTERPOLATE_SRC_Z (19)
/// and ALPHA_TO_MASK_EQAA_DISABLE (21) are zero. INCOHERENT_EQAA_READS is a cache-coherence setting of the colour block's reads of a surface
/// (RADV sets it on gfx10; radeonsi `si_emit_msaa_config` too) and either value is a Vulkan draw.
pub fn eqaa_multi(word: u32, log2: u32, log2_anchor: u32) -> Result<u32, &'static str> {
    eqaa_multi_into(word, log2, log2_anchor, &mut Err)
}

fn eqaa_multi_into(word: u32, log2: u32, log2_anchor: u32, refuse: &mut impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<u32, &'static str> {
    if word & (7 << 24 | 1 << 27 | 3 << 18 | 1 << 21) != 0 {
        refuse(tr::TARGET_EQAA_UNMODELED)?;
    }
    if word & 7 != log2_anchor || (word >> 8) & 7 != log2 || (word >> 12) & 7 != log2 {
        refuse(refusal::EQAA_SAMPLES)?;
    }
    if word & HIGH_QUALITY_INTERSECTIONS == 0 || word & (1 << 20) == 0 {
        refuse(refusal::EQAA_FLAGS)?;
    }
    Ok((word >> 4) & 7)
}

/// The fields of PA_SC_AA_CONFIG (0x28BE0) the register database names, bits: MSAA_NUM_SAMPLES 2:0, AA_MASK_CENTROID_DTMN 4, MAX_SAMPLE_DIST 16:13,
/// MSAA_EXPOSED_SAMPLES 22:20, DETAIL_TO_EXPOSED_MODE 25:24, COVERAGE_TO_SHADER_SELECT 27:26, SAMPLE_COVERAGE_ENCODING 28, COVERED_CENTROID_IS_CENTER 29.
const AA_CONFIG_NAMED: u32 = 7 | 1 << 4 | 0xF << 13 | 7 << 20 | 3 << 24 | 3 << 26 | 1 << 28 | 1 << 29;

/// The four pixels' sample locations as the registers hold them: PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0 (0x28BF8), X1Y0_0 (0x28C08), X0Y1_0 (0x28C18),
/// X1Y1_0 (0x28C28), each followed by its _1 to _3 words (samples 4 to 15, the registers are 0x10 bytes apart); sample `k` is in word `k / 4`, x at bits
/// `8 * (k % 4)` +3:0 and y at +7:4 (RADV `radv_compute_sample_locs_pixel`), signed. The nibble pair of sample `k` of pixel `p` is `out[p][k]`.
pub(super) const LOCATION_BASES: [u32; 4] = [0x28BF8, 0x28C08, 0x28C18, 0x28C28];

fn read_locations(regs: &Regs, samples: u32) -> [[u8; 16]; 4] {
    let mut out = [[0u8; 16]; 4];
    for (p, base) in LOCATION_BASES.into_iter().enumerate() {
        for w in 0..samples.div_ceil(4) {
            let word = ctx(regs, base + 4 * w);
            for k in 0..4u32.min(samples - 4 * w) {
                out[p][(4 * w + k) as usize] = (word >> (8 * k)) as u8;
            }
        }
    }
    out
}

/// RADV's PA_SC_CENTROID_PRIORITY_0 and _1 (`radv_compute_centroid_priority`, written for any count: `alloca(num_samples * ...)`) of pixel X0Y0's
/// locations: each sample's distance from the centre (squared, in sixteenths), then for rank `i` the not yet ranked sample of least distance (the
/// first of equals), the priorities of the eight 4-bit entries repeating the ranks modulo the sample count (`centroid_priorities[i & sample_mask]`,
/// so 16 samples keep the first eight ranks), and the 32 bits repeated in both words. `locs` holds at least `samples` entries.
pub fn centroid_priority(locs: &[u8], samples: u32) -> u64 {
    let s = |v: u8| i32::from(((v & 0xF) as i8) << 4 >> 4);
    let mut dist: Vec<u32> = locs[..samples as usize].iter().map(|&v| (s(v) * s(v) + s(v >> 4) * s(v >> 4)) as u32).collect();
    let mut ranks = [0u32; 16];
    for r in ranks.iter_mut().take(samples as usize) {
        let mut min = 0;
        for j in 1..dist.len() {
            if dist[j] < dist[min] {
                min = j;
            }
        }
        *r = min as u32;
        dist[min] = 0xFFFF_FFFF;
    }
    let mut word = 0u64;
    for i in 0..8 {
        word |= u64::from(ranks[i & (samples as usize - 1)]) << (4 * i);
    }
    word << 32 | word
}

/// The multisample state of a draw: `log2` is the rasterizer's (`log2_samples`), `colors` the number of written colour slots, `depth` whether a
/// depth or stencil plane is attached to the draw, `z_log2` the DB_Z_INFO.NUM_SAMPLES of the plane the registers bind (0 when none is bound).
/// Single sample: `Raster::ONE`, nothing read. Else every register that bears on the state is decided, each field a value or a named refusal.
pub fn decide(regs: &Regs, log2: u32, depth: bool, z_log2: u32) -> Result<Raster, &'static str> {
    decide_into(regs, log2, depth, z_log2, Err)
}

/// The raster sample decision in the native order (`decide` stops at its first refusal); the first refusal is the native stop unless an
/// earlier rule of the draw decode made it, every later one a research line (`NativeStop`).
pub(super) fn observe(regs: &Regs, log2: u32, depth: bool, z_log2: u32, stop: &mut super::issue::allwhy::NativeStop,
    evidence: &mut super::issue::allwhy::Evidence) {
    if let Err(name) = decide_into(regs, log2, depth, z_log2, |name| {
        stop.refuse(evidence, name, None);
        Ok(())
    }) {
        stop.refuse(evidence, name, None);
    }
}

fn decide_into(regs: &Regs, log2: u32, depth: bool, z_log2: u32, mut refuse: impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<Raster, &'static str> {
    // PA_SC_MODE_CNTL_0.MSAA_ENABLE (bit 0): RADV `msaa_enable = rasterization_samples > 1 || enable_1x_user_sample_locs` (`radv_cmd_buffer.c`
    // `radv_emit_msaa_state`); GL's multisample enable (radeonsi `si_state.c`). One load per decode.
    let enabled = ctx(regs, 0x28A48) & 1 != 0;
    if log2 == 0 {
        // One sample with the bit clear: what every draw of the saved frames is. With it set the sample is at the application's location.
        return if enabled { one_sample(regs, depth, &mut refuse) } else { Ok(Raster::ONE) };
    }
    let samples = 1u32 << log2;
    let aa = ctx(regs, 0x28BE0);
    if aa & !AA_CONFIG_NAMED != 0 || aa & (1 << 4 | 3 << 24 | 1 << 28) != 0 {
        refuse(refusal::AA_CONFIG_FIELD)?;
    }
    // (COVERAGE_TO_SHADER_SELECT, bits 27:26, is the raster table's `Is(0)`; COVERED_CENTROID_IS_CENTER, bit 29, is the hardware's choice of the
    // centroid inside a covered pixel, which RADV sets by hardware generation for the same Vulkan state: either value is one.)
    if (aa >> 20) & 7 != log2 {
        refuse(refusal::EXPOSED_SAMPLES)?;
    }
    // DB_EQAA: the anchor count is the larger of the depth plane's and the rasterizer's (RADV `z_samples`), the plane's own count only where one is bound.
    let anchor = if depth || z_log2 != 0 { z_log2.max(log2) } else { log2 };
    let ps_iter = eqaa_multi_into(ctx(regs, 0x28804), log2, anchor, &mut refuse)?;
    let iter_bit = ctx(regs, 0x28A4C) & (1 << 16) != 0;
    // RADV `radv_emit_rast_samples_state`: PS_ITER_SAMPLE is set exactly when the iteration count is above one (`ps_iter_samples > 1`), and
    // DB_EQAA.PS_ITER_SAMPLES is its log2 (`radv_emit_rasterization_samples`).
    if iter_bit != (ps_iter > 0) || ps_iter > log2 {
        refuse(refusal::PS_ITER_INCONSISTENT)?;
    }
    // Each pixel is shaded once for every sample (ps_iter is the sample count), or once; a count between is `minSampleShading` below 1.
    if ps_iter > 0 && ps_iter != log2 {
        refuse(refusal::PS_SAMPLE_RATE)?;
    }
    let per_sample = ps_iter > 0;
    if !enabled {
        // Multisampling off on a multisampled target (OpenGL 4.6, 14.3.1: "If MULTISAMPLE is disabled, multisample rasterization of all primitives is
        // equivalent to single-sample (fragment-centre) rasterization, except that the fragments' coverage is set to full coverage"): every sample at the
        // pixel centre, each covered exactly when the centre is. The locations, MAX_SAMPLE_DIST and centroid words are not used by the hardware then (best
        // evidence: radeonsi writes the locations only for an enabled state), so they are not read.
        return Ok(Raster { samples, locations: Locations::Custom { grid2: false, packed: [0; 32] }, per_sample });
    }
    // Sample locations of the four pixels of a quad, then what depends on them.
    let packed = read_locations(regs, samples);
    let std = standard(samples).ok_or(refusal::SAMPLES_UNSUPPORTED)?;
    let n = samples as usize;
    let is_std = packed.iter().all(|p| p[..n] == std[..n]);
    let max_dist = packed
        .iter()
        .flat_map(|p| p[..n].iter().copied())
        .map(|v| i32::from(((v & 0xF) as i8) << 4 >> 4).abs().max(i32::from(((v >> 4) as i8) << 4 >> 4).abs()))
        .max()
        .unwrap_or(0) as u32;
    if (aa >> 13) & 0xF != max_dist {
        refuse(refusal::MAX_SAMPLE_DIST)?;
    }
    let want = centroid_priority(&packed[0], samples);
    if (u64::from(ctx(regs, 0x28BD8)) << 32 | u64::from(ctx(regs, 0x28BD4))) != want {
        refuse(refusal::CENTROID_PRIORITY)?;
    }
    let locations = if is_std {
        Locations::Standard
    } else {
        let grid2 = packed[1..].iter().any(|p| p[..n] != packed[0][..n]);
        if grid2 && samples == 16 {
            return Err(refusal::LOCATIONS_GRID_16);
        }
        let mut out = [0u8; 32];
        if grid2 {
            for (p, locs) in packed.iter().enumerate() {
                out[8 * p..8 * p + n].copy_from_slice(&locs[..n]);
            }
        } else {
            out[..n].copy_from_slice(&packed[0][..n]);
        }
        Locations::Custom { grid2, packed: out }
    };
    Ok(Raster { samples, locations, per_sample })
}

/// A one-sample draw with PA_SC_MODE_CNTL_0.MSAA_ENABLE set (the register's first location word of each of the four pixels, `LOCATION_BASES`; RADV
/// `radv_emit_sample_locations_state` writes the 1x user location as sample 0): the centre in all four pixels is the standard one-sample rasterization
/// (`Raster::ONE`, the 1x standard location is the centre); another location is VK_EXT_sample_locations state with one sample (`Locations::Custom`, the
/// device's `sampleLocationSampleCounts` decides at recording, `sample_locations_not_offered`), with MAX_SAMPLE_DIST the largest distance as for more
/// samples. A depth or stencil plane bound with such a location is `msaa_one_sample_location_depth`.
fn one_sample(regs: &Regs, depth: bool, refuse: &mut impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<Raster, &'static str> {
    let packed = read_locations(regs, 1);
    if packed.iter().all(|p| p[0] == 0) {
        return Ok(Raster::ONE);
    }
    if depth {
        refuse(refusal::ONE_SAMPLE_LOCATION_DEPTH)?;
    }
    let dist = |v: u8| i32::from(((v & 0xF) as i8) << 4 >> 4).abs().max(i32::from(((v >> 4) as i8) << 4 >> 4).abs());
    let max_dist = packed.iter().map(|p| dist(p[0])).max().unwrap_or(0) as u32;
    if (ctx(regs, 0x28BE0) >> 13) & 0xF != max_dist {
        refuse(refusal::MAX_SAMPLE_DIST)?;
    }
    let grid2 = packed[1..].iter().any(|p| p[0] != packed[0][0]);
    let mut out = [0u8; 32];
    if grid2 {
        for (p, locs) in packed.iter().enumerate() {
            out[8 * p] = locs[0];
        }
    } else {
        out[0] = packed[0][0];
    }
    Ok(Raster { samples: 1, locations: Locations::Custom { grid2, packed: out }, per_sample: false })
}

/// How the pixel stage of a draw meets the samples (`rdna::translate::SampleMode`), from the same words `decide` reads and the layout word of the stage
/// (SPI_PS_INPUT_ADDR): one sample (or a rasterizer count the decode refuses): `Single`; DB_EQAA.PS_ITER_SAMPLES above zero (RADV
/// `radv_emit_rasterization_samples`: the log2 of the iteration count, which is the sample count here, `decide`): `PerSample`; else `Multi` when the layout
/// has the SAMPLE_COVERAGE VGPR (bit 14, ISA section on PS input VGPRs), and `Single` when it has not (the stage's translation does not depend on
/// the sample count then, so it is the same stage as the one-sample draw's). Pure; two register reads and a bit test, nothing for a one-sample draw.
pub fn pixel_mode(regs: &Regs, ps_input_addr: u32) -> rdna::translate::SampleMode {
    pixel_mode_with(&mut rdna::seal::Evaluation::off(), regs, ps_input_addr)
}

#[inline(always)]
pub(super) fn pixel_mode_with<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, ps_input_addr: u32,
) -> rdna::translate::SampleMode {
    check_pixel_mode(evaluation, ctx(regs, 0x28BE0) & 7, || (ctx(regs, 0x28804) >> 4) & 7, ps_input_addr)
}

#[inline]
pub(super) fn pixel_mode_fields(aa_log2: u32, iter: impl FnOnce() -> u32, ps_input_addr: u32) -> rdna::translate::SampleMode {
    check_pixel_mode(&mut rdna::seal::Evaluation::off(), aa_log2, iter, ps_input_addr)
}

/// The SPI_PS_INPUT_ADDR bits that make a multisampled per-pixel stage `Multi`: SAMPLE_COVERAGE, PERSP_SAMPLE and LINEAR_SAMPLE.
pub(super) const PIXEL_MULTI_BITS: u32 = (1 << 14) | (1 << 0) | (1 << 4);

#[inline(always)]
fn check_pixel_mode<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, aa_log2: u32, iter: impl FnOnce() -> u32, ps_input_addr: u32,
) -> rdna::translate::SampleMode {
    use rdna::translate::SampleMode;
    if matches!(log2_samples_field(aa_log2), Ok(1..)) {
        if iter() != 0 { return rdna::decide!(P, evaluation, "translation.pixel.mode.per_sample", SampleMode::PerSample); }
        // SAMPLE_COVERAGE (bit 14), and the SAMPLE barycentric pairs (PERSP_SAMPLE bit 0, LINEAR_SAMPLE bit 4, covspips3): a stage that lays one out meets
        // the samples of a multisampled pixel without sample shading, where the pair is the shaded sample's only in a per-sample stage
        // (radeonsi `si_state_shaders.cpp` 2374-2423: no driver lays a SAMPLE pair out without sample shading), so a one-sample stage's centre is not it.
        if ps_input_addr & PIXEL_MULTI_BITS != 0 { return rdna::decide!(P, evaluation, "translation.pixel.mode.multi", SampleMode::Multi); }
    }
    rdna::decide!(P, evaluation, "translation.pixel.mode.single", SampleMode::Single)
}

/// Whether the device runs a pixel stage for every sample of a pixel, from its own report (`Capabilities::sample_rate_shading`, the core feature
/// `sampleRateShading`; never a card name). A draw that is not per-sample asks nothing of the device. Cost per draw: one bool test.
pub fn sample_shading_offered(per_sample: bool, caps: crate::gpu::native_pass::direct::device::Capabilities) -> Result<(), &'static str> {
    admit_sample_shading(&mut rdna::seal::Evaluation::off(), per_sample, caps)
}

#[inline]
fn sample_shading_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, per_sample: bool, caps: crate::gpu::native_pass::direct::device::Capabilities,
) -> Result<(), &'static str> {
    if !per_sample || caps.sample_rate_shading {
        rdna::decide!(P, evaluation, "draw.state.sample_shading_offer.admitted", Ok(()))
    } else {
        rdna::decide!(P, evaluation, "draw.state.sample_shading_offer.unavailable", Err(refusal::PER_SAMPLE_SHADING_UNAVAILABLE))
    }
}

#[inline]
pub(super) fn admit_sample_shading<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, per_sample: bool, caps: crate::gpu::native_pass::direct::device::Capabilities,
) -> Result<(), &'static str> {
    let result = sample_shading_predicate(evaluation, per_sample, caps);
    rdna::consume_decision!(P, evaluation, "draw.state.sample_shading_offer.consume", result)
}

/// The registers RADV writes for a multisample state of `1 << l` samples at the standard locations (`radv_emit_rasterization_samples` and
/// `radv_emit_sample_locations_state`): MSAA_ENABLE, PA_SC_AA_CONFIG, DB_EQAA, the four pixels' locations, MAX_SAMPLE_DIST and the centroid
/// priorities. The made-up words of the tests of the decode.
#[cfg(test)]
pub(in crate::gpu) fn radv_words(r: &mut Regs, l: u32) {
    use super::regs::Space;
    let mut set = |a: u32, v: u32| r.set(Space::Ctx, (a - 0x28000) / 4, v);
    let samples = 1 << l;
    let std = standard(samples).unwrap();
    for base in LOCATION_BASES {
        for w in 0..samples.div_ceil(4) {
            let mut word = 0u32;
            for k in 0..4.min(samples - 4 * w) {
                word |= u32::from(std[(4 * w + k) as usize]) << (8 * k);
            }
            set(base + 4 * w, word);
        }
    }
    let nib = |v: u8| i32::from(((v & 0xF) as i8) << 4 >> 4).abs();
    let max_dist = std[..samples as usize].iter().map(|&v| nib(v).max(nib(v >> 4))).max().unwrap() as u32;
    set(0x28A48, 1);
    set(0x28BE0, l | l << 20 | max_dist << 13 | 1 << 29);
    set(0x28804, l | l << 8 | l << 12 | 1 << 16 | 1 << 17 | 1 << 20);
    let cp = centroid_priority(&std, samples);
    set(0x28BD4, cp as u32);
    set(0x28BD8, (cp >> 32) as u32);
}

/// RADV's words for a state with the locations `per_pixel(p)` for pixel `p` (the made-up game locations of the tests): the four pixels' location
/// words, MAX_SAMPLE_DIST of the largest of them and the centroid priorities of pixel X0Y0's, on top of `radv_words(r, l)`.
#[cfg(test)]
pub(in crate::gpu) fn custom_words(r: &mut Regs, l: u32, per_pixel: &dyn Fn(usize) -> [u8; 16]) {
    use super::regs::Space;
    radv_words(r, l);
    let samples = 1usize << l;
    let mut set = |a: u32, v: u32| r.set(Space::Ctx, (a - 0x28000) / 4, v);
    for (p, base) in LOCATION_BASES.into_iter().enumerate() {
        let locs = per_pixel(p);
        for w in 0..samples.div_ceil(4) {
            let mut word = 0u32;
            for k in 0..4.min(samples - 4 * w) {
                word |= u32::from(locs[4 * w + k]) << (8 * k);
            }
            set(base + 4 * w as u32, word);
        }
    }
    let nib = |v: u8| i32::from(((v & 0xF) as i8) << 4 >> 4).abs();
    let md = (0..4).flat_map(|p| per_pixel(p)[..samples].to_vec()).map(|v| nib(v).max(nib(v >> 4))).max().unwrap() as u32;
    set(0x28BE0, l | l << 20 | md << 13 | 1 << 29);
    let cp = centroid_priority(&per_pixel(0), samples as u32);
    set(0x28BD4, cp as u32);
    set(0x28BD8, (cp >> 32) as u32);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    fn radv(l: u32) -> Regs {
        let mut r = Regs::new();
        super::radv_words(&mut r, l);
        r
    }

    #[test]
    fn the_standard_locations_are_vulkans_table_as_hardware_nibbles() {
        // 2 samples: (0.75, 0.75) is +4 sixteenths, (0.25, 0.25) is -4.
        assert_eq!(standard(2).unwrap()[..2], [0x44, 0xCC]);
        // 4: (0.375, 0.125) = (-2, -6) -> x 0xE, y 0xA; (0.875, 0.375) = (6, -2); (0.125, 0.625) = (-6, 2); (0.625, 0.875) = (2, 6).
        assert_eq!(standard(4).unwrap()[..4], [0xAE, 0xE6, 0x2A, 0x62]);
        assert_eq!(standard(1), None);
        assert_eq!(standard(3), None);
        assert_eq!(standard(32), None);
        // 16 samples: (0.5625, 0.5625) is (+1, +1); (0.0, 0.5) is (-8, 0); (0.0625, 0.0) is (-7, -8).
        assert_eq!(standard(16).unwrap()[0], 0x11);
        assert_eq!(standard(16).unwrap()[12], 0x08);
        assert_eq!(standard(16).unwrap()[15], 0x89);
        // Every standard location is a multiple of a sixteenth: the nibble round trips to the Vulkan value.
        for (n, table) in [(2usize, &STANDARD_2[..]), (4, &STANDARD_4[..]), (8, &STANDARD_8[..]), (16, &STANDARD_16[..])] {
            let s = standard(n as u32).unwrap();
            for (i, &u) in table.iter().enumerate() {
                assert_eq!(vulkan_location(s[i]), u, "{n} samples, sample {i}");
            }
        }
    }

    #[test]
    fn the_rasterizer_count_is_the_log2_field_up_to_sixteen_samples() {
        for l in 0..=4 {
            let mut r = Regs::new();
            set(&mut r, 0x28BE0, l | 0xFFFF_FFF8);
            assert_eq!(log2_samples(&r), Ok(l));
        }
        for l in 5..=7 {
            let mut r = Regs::new();
            set(&mut r, 0x28BE0, l);
            assert_eq!(log2_samples(&r), Err(refusal::SAMPLES_UNSUPPORTED), "{l}");
        }
    }

    #[test]
    fn slots_and_planes_must_hold_the_rasterizers_count() {
        for log2 in 0..=4u32 {
            for ns in 0..8u32 {
                for nf in 0..4u32 {
                    let attrib = ns << 12 | nf << 15;
                    let want = if ns != nf { Err(tr::TARGET_EQAA_UNMODELED) } else if nf != log2 { Err(refusal::TARGET_SAMPLES_DIFFER) } else { Ok(()) };
                    assert_eq!(slot_samples(attrib, log2), want, "log2 {log2} samples {ns} fragments {nf}");
                }
            }
            // (16 samples have no DB_Z_INFO.NUM_SAMPLES: the 2-bit field ends at 8, so a plane is never the 16-sample rasterizer's.)
            for z in 0..4u32 {
                assert_eq!(plane_samples(z << 2 | 0xFFFF_FFF3, log2), if z == log2 { Ok(()) } else { Err(refusal::TARGET_SAMPLES_DIFFER) });
            }
        }
        // Other bits of the words are no part of the rule.
        assert_eq!(slot_samples(0xFFFF_FFFF & !(7 << 12 | 3 << 15), 0), Ok(()));
    }

    #[test]
    fn a_single_sample_draw_is_one_sample_with_nothing_read() {
        // Whatever the other words hold: log2 0 is `Raster::ONE`.
        let mut r = Regs::new();
        for a in [0x28A48, 0x28BE0, 0x28804, 0x28BD4, 0x28BD8, 0x28BF8, 0x28A4C] {
            set(&mut r, a, 0xFFFF_FFFF);
        }
        // (With MSAA_ENABLE set the first location word of each pixel is read, `one_sample`: the console's clear state has it clear.)
        set(&mut r, 0x28A48, 0xFFFF_FFFE);
        assert_eq!(decide(&r, 0, true, 0), Ok(Raster::ONE));
        assert_eq!(Raster::default(), Raster::ONE);
        let mut cleared = Regs::fresh();
        cleared.clear_context();
        let eqaa = ctx(&cleared, 0x28804);
        assert_eq!(eqaa, HIGH_QUALITY_INTERSECTIONS);
        for hint in [0, eqaa] {
            assert_eq!(eqaa_single(hint), Ok(()));
            assert_eq!(eqaa_single(hint | !EQAA_NAMED), Ok(()));
            for b in (0..3).chain(4..7).chain(8..11).chain(12..15).chain(17..22).chain(24..28) {
                assert_eq!(eqaa_single(hint | (1 << b)), Err(tr::TARGET_EQAA_UNMODELED), "bit {b}");
            }
        }
    }

    #[test]
    fn radvs_words_for_two_four_eight_and_sixteen_samples_are_standard_samples() {
        for l in 1..=4u32 {
            let r = radv(l);
            let ok = Raster { samples: 1 << l, locations: Locations::Standard, per_sample: false };
            // (A depth plane has at most 8 samples, `plane_samples`: the 16-sample draw is decided with none.)
            if l < 4 {
                assert_eq!(decide(&r, l, true, l), Ok(ok), "{} samples", 1 << l);
            }
            // The same without a depth plane.
            assert_eq!(decide(&r, l, false, 0), Ok(ok));
        }
    }

    #[test]
    fn every_value_of_each_multisample_field_is_a_value_or_a_named_refusal() {
        for l in 1..=4u32 {
            let ok = Raster { samples: 1 << l, locations: Locations::Standard, per_sample: false };
            // PA_SC_MODE_CNTL_0.MSAA_ENABLE
            // Clear: every sample at the pixel centre (covpa2r), whatever the location, MAX_SAMPLE_DIST and centroid words hold; the other fields still decide.
            let centre = Raster { samples: 1 << l, locations: Locations::Custom { grid2: false, packed: [0; 32] }, per_sample: false };
            let mut r = radv(l);
            set(&mut r, 0x28A48, 0);
            assert_eq!(decide(&r, l, false, 0), Ok(centre));
            for (a, v) in [(0x28BD4u32, 0x1234_5678u32), (0x28BD8, 0x8765_4321), (0x28BF8, 0x7777_7777), (0x28C08, 0x3333_3333)] {
                set(&mut r, a, v);
            }
            let w = ctx(&r, 0x28BE0) & !(0xF << 13) | 7 << 13;
            set(&mut r, 0x28BE0, w);
            assert_eq!(decide(&r, l, false, 0), Ok(centre), "unused words");
            let w = ctx(&r, 0x28BE0) & !(7 << 20);
            set(&mut r, 0x28BE0, w);
            assert_eq!(decide(&r, l, false, 0), Err(refusal::EXPOSED_SAMPLES), "the other fields still decide");
            // PA_SC_AA_CONFIG: EXPOSED_SAMPLES every value.
            for e in 0..8u32 {
                let mut r = radv(l);
                let w = ctx(&r, 0x28BE0) & !(7 << 20) | e << 20;
                set(&mut r, 0x28BE0, w);
                assert_eq!(decide(&r, l, false, 0), if e == l { Ok(ok) } else { Err(refusal::EXPOSED_SAMPLES) }, "exposed {e}");
            }
            // AA_MASK_CENTROID_DTMN, DETAIL_TO_EXPOSED_MODE, SAMPLE_COVERAGE_ENCODING and the unnamed bits.
            for bit in [4u32, 24, 25, 28, 3, 5, 8, 12, 17, 19, 30, 31] {
                let mut r = radv(l);
                let w = ctx(&r, 0x28BE0) | 1 << bit;
                set(&mut r, 0x28BE0, w);
                assert_eq!(decide(&r, l, false, 0), Err(refusal::AA_CONFIG_FIELD), "bit {bit}");
            }
            // COVERED_CENTROID_IS_CENTER either way (RADV by hardware generation).
            for c in [0u32, 1] {
                let mut r = radv(l);
                let w = ctx(&r, 0x28BE0) & !(1 << 29) | c << 29;
                set(&mut r, 0x28BE0, w);
                assert_eq!(decide(&r, l, false, 0), Ok(ok), "centroid is center {c}");
            }
            // MAX_SAMPLE_DIST every value.
            for d in 0..16u32 {
                let mut r = radv(l);
                let w = ctx(&r, 0x28BE0) & !(0xF << 13) | d << 13;
                set(&mut r, 0x28BE0, w);
                let want = ctx(&radv(l), 0x28BE0) >> 13 & 0xF;
                assert_eq!(decide(&r, l, false, 0), if d == want { Ok(ok) } else { Err(refusal::MAX_SAMPLE_DIST) }, "dist {d}");
            }
            // DB_EQAA: anchor, mask export, alpha to mask counts every value; the flags; the named zero fields.
            for v in 0..8u32 {
                for (lo, name) in [(0u32, refusal::EQAA_SAMPLES), (8, refusal::EQAA_SAMPLES), (12, refusal::EQAA_SAMPLES)] {
                    let mut r = radv(l);
                    let w = ctx(&r, 0x28804) & !(7 << lo) | v << lo;
                    set(&mut r, 0x28804, w);
                    assert_eq!(decide(&r, l, false, 0), if v == l { Ok(ok) } else { Err(name) }, "eqaa field at {lo} = {v}");
                }
            }
            for (bit, want) in [(16u32, Err(refusal::EQAA_FLAGS)), (20, Err(refusal::EQAA_FLAGS)), (17, Ok(ok))] {
                let mut r = radv(l);
                let w = ctx(&r, 0x28804) & !(1 << bit);
                set(&mut r, 0x28804, w);
                assert_eq!(decide(&r, l, false, 0), want, "eqaa bit {bit} clear");
            }
            for bit in [18u32, 19, 21, 24, 25, 26, 27] {
                let mut r = radv(l);
                let w = ctx(&r, 0x28804) | 1 << bit;
                set(&mut r, 0x28804, w);
                assert_eq!(decide(&r, l, false, 0), Err(tr::TARGET_EQAA_UNMODELED), "eqaa bit {bit}");
            }
            // The anchor count is the larger of the depth plane's and the rasterizer's: a bound plane of fewer samples gives the rasterizer's.
            let r = radv(l);
            assert_eq!(decide(&r, l, true, 0), Ok(ok));
            // Centroid priority: either word.
            for a in [0x28BD4u32, 0x28BD8] {
                let mut r = radv(l);
                let w = ctx(&r, a) ^ 0x10;
                set(&mut r, a, w);
                assert_eq!(decide(&r, l, false, 0), Err(refusal::CENTROID_PRIORITY), "{a:#x}");
            }
        }
    }

    #[test]
    fn the_pixel_stage_that_runs_for_every_sample_is_sample_shading_and_a_count_between_is_named() {
        for l in 1..=4u32 {
            // Iterating at every power of two up to the count: the PS_ITER_SAMPLE bit follows the field, as RADV writes them.
            for it in 0..8u32 {
                let mut r = radv(l);
                let w = ctx(&r, 0x28804) & !(7 << 4) | it << 4;
                set(&mut r, 0x28804, w);
                set(&mut r, 0x28A4C, if it > 0 { 1 << 16 } else { 0 });
                let want = if it > l {
                    Err(refusal::PS_ITER_INCONSISTENT)
                } else if it == l {
                    Ok(true)
                } else if it > 0 {
                    Err(refusal::PS_SAMPLE_RATE)
                } else {
                    Ok(false)
                };
                assert_eq!(decide(&r, l, false, 0).map(|r| r.per_sample), want, "log2 {l} iterations {it}");
                // Nothing else of the draw changes with the rate.
                if let Ok(r) = decide(&r, l, false, 0) {
                    assert_eq!((r.samples, r.locations), (1 << l, Locations::Standard));
                }
                // The bit alone, or the field alone: inconsistent.
                let mut r = radv(l);
                set(&mut r, 0x28A4C, 1 << 16);
                assert_eq!(decide(&r, l, false, 0), Err(refusal::PS_ITER_INCONSISTENT));
            }
        }
    }

    #[test]
    fn locations_that_are_not_the_standard_ones_are_custom_with_their_grid() {
        for l in 1..=4u32 {
            let samples = 1usize << l;
            // All four pixels the same, not the standard ones: a 1x1 grid. Sample k at (k - 4, 3 - k), clamped to the nibble.
            let mut locs = [0u8; 16];
            for k in 0..samples {
                locs[k] = ((k as i32 - 4) as u8 & 0xF) | (((3 - k as i32) as u8 & 0xF) << 4);
            }
            let build = |per_pixel: &dyn Fn(usize) -> [u8; 16]| {
                let mut r = Regs::new();
                custom_words(&mut r, l, per_pixel);
                r
            };
            let r = build(&|_| locs);
            let got = decide(&r, l, false, 0).unwrap();
            let Locations::Custom { grid2, packed } = got.locations else { panic!("custom") };
            assert!(!grid2);
            assert_eq!(&packed[..samples], &locs[..samples]);
            assert!(packed[samples..].iter().all(|&b| b == 0));
            // With a depth plane bound the custom locations are the draw's as well (the depth image is the image lane's: made for them).
            if l < 4 {
                assert_eq!(decide(&r, l, true, l).unwrap().locations, got.locations);
            }
            // Pixel X1Y1 different: a 2x2 grid with the four pixels (16 samples: 64 locations, named).
            let r = build(&|p| if p == 3 { let mut o = locs; o[0] ^= 0x11; o } else { locs });
            if l < 4 {
                let Locations::Custom { grid2, packed } = decide(&r, l, false, 0).unwrap().locations else { panic!("custom") };
                assert!(grid2);
                assert_eq!(packed[24], locs[0] ^ 0x11);
            } else {
                assert_eq!(decide(&r, l, false, 0), Err(refusal::LOCATIONS_GRID_16));
            }
            // The standard locations in pixel 0 and a different pixel 3: custom as well (every pixel must be standard).
            let std = standard(samples as u32).unwrap();
            let r = build(&|p| if p == 3 { let mut o = std; o[0] ^= 0x11; o } else { std });
            if l < 4 {
                assert!(matches!(decide(&r, l, false, 0).unwrap().locations, Locations::Custom { grid2: true, .. }));
            }
        }
    }

    #[test]
    fn the_centroid_priority_is_radvs_ranking_of_distances() {
        // 2 samples at (4, 4) and (-4, -4): equal distance, the first ranks first: ranks 0, 1, repeated.
        let two = standard(2).unwrap();
        let w = centroid_priority(&two, 2);
        assert_eq!(w >> 32, w & 0xFFFF_FFFF);
        assert_eq!(w & 0xFFFF_FFFF, 0x1010_1010);
        // 4 samples: distances 40, 40, 40, 40 (all equal for the standard table): ranks 0, 1, 2, 3.
        let four = standard(4).unwrap();
        assert_eq!(centroid_priority(&four, 4) & 0xFFFF_FFFF, 0x3210_3210);
        // 8 samples: the table's distances rank (1,-3)=10, (-1,3)=10, (5,1)=26, (-3,-5)=34, (-5,5)=50, (-7,-1)=50, (3,7)=58, (7,-7)=98.
        let eight = standard(8).unwrap();
        assert_eq!(centroid_priority(&eight, 8) & 0xFFFF_FFFF, 0x7654_3210);
    }

    /// Which draws set sample locations, and what the Vulkan form of them is: none for one sample; none for the standard ones on a device whose standard
    /// is the Vulkan table; the table itself where it is not; the game's own always (one sample too) (the one rule of the draw's state and of the depth image's transitions).
    #[test]
    fn the_locations_a_draw_sets_and_their_vulkan_form() {
        let custom = Locations::Custom { grid2: false, packed: [0x21; 32] };
        for standard_device in [true, false] {
            // (One sample at the game's own location, covpa2r: `one_sample`.)
            assert_eq!(locations_to_set(1, &custom, standard_device), Some((false, [0x21; 32])));
            assert_eq!(locations_to_set(1, &Locations::Standard, standard_device), None);
            assert_eq!(locations_to_set(4, &custom, standard_device), Some((false, [0x21; 32])));
        }
        assert_eq!(locations_to_set(4, &Locations::Standard, true), None);
        for samples in [2u32, 4, 8, 16] {
            let (grid2, packed) = locations_to_set(samples, &Locations::Standard, false).unwrap();
            assert!(!grid2 && packed[..samples as usize] == standard(samples).unwrap()[..samples as usize]);
        }
        // x low nibble, y high nibble, sixteenths from the centre: 0x21 is (1/16, 2/16) from (0.5, 0.5); 0xF8 is (-8/16, -1/16).
        let mut packed = [0u8; 32];
        packed[0] = 0x21;
        packed[1] = 0xF8;
        packed[8] = 0x77;
        let (locs, n) = vulkan_locations(2, false, &packed);
        assert_eq!(n, 2);
        assert_eq!((locs[0].x, locs[0].y, locs[1].x, locs[1].y), (0.5 + 1.0 / 16.0, 0.5 + 2.0 / 16.0, 0.0, 0.5 - 1.0 / 16.0));
        // A 2x2 grid has the four pixels' samples one after the other; 16 samples fill a 1x1 grid.
        let (locs, n) = vulkan_locations(2, true, &packed);
        assert_eq!((n, locs[2].x, locs[2].y), (8, 0.5 + 7.0 / 16.0, 0.5 + 7.0 / 16.0));
        let mut sixteen = [0u8; 32];
        sixteen[..16].copy_from_slice(&standard(16).unwrap());
        let (locs, n) = vulkan_locations(16, false, &sixteen);
        assert_eq!(n, 16);
        for (k, l) in locs[..16].iter().enumerate() {
            let want = [(0.5625, 0.5625), (0.4375, 0.3125), (0.3125, 0.625), (0.75, 0.4375), (0.1875, 0.375), (0.625, 0.8125), (0.8125, 0.6875), (0.6875, 0.1875), (0.375, 0.875), (0.5, 0.0625), (0.25, 0.125), (0.125, 0.75), (0.0, 0.5), (0.9375, 0.25), (0.875, 0.9375), (0.0625, 0.0)][k];
            assert_eq!((l.x, l.y), want, "sample {k}");
        }
    }

    /// A per-sample draw needs the device's own `sampleRateShading` (made-up reports, on and off); a draw that is not per-sample is the same on both.
    #[test]
    fn a_per_sample_draw_is_stopped_by_name_on_a_device_without_sample_rate_shading() {
        use crate::gpu::native_pass::direct::device::Capabilities;
        let on = Capabilities { sample_rate_shading: true, ..Capabilities::OFF };
        let off = Capabilities { sample_rate_shading: false, ..Capabilities::OFF };
        assert_eq!(sample_shading_offered(true, on), Ok(()));
        assert_eq!(sample_shading_offered(true, off), Err("per_sample_shading_unavailable"));
        for caps in [on, off] {
            assert_eq!(sample_shading_offered(false, caps), Ok(()), "a draw that runs once per pixel asks nothing");
        }
    }
}

/// fixm4tgt: the raster decision credits only its native stop (`decide`'s first refusal); a later field is a research line after it.
#[cfg(test)]
#[test]
fn allwhy_keeps_the_first_multisample_error_and_visits_independent_fields() {
    use super::issue::allwhy::{Evidence, NativeStop};
    use super::regs::Space;
    let mut regs = Regs::default();
    radv_words(&mut regs, 2);
    let aa = ctx(&regs, 0x28be0);
    let mut clean = Evidence::default();
    observe(&regs, 2, false, 0, &mut NativeStop::default(), &mut clean);
    assert!(!clean.has_failure());
    assert!(clean.reason_lines().is_empty(), "{:#?}", clean.reason_lines());
    // (MSAA_ENABLE clear is no refusal any more, covpa2r: the first error is an AA_CONFIG field, the second the exposed sample count.)
    regs.set(Space::Ctx, (0x28be0 - 0x28000) / 4, aa & !(7 << 20) | 1 << 4);
    assert_eq!(decide(&regs, 2, false, 0).err(), Some(refusal::AA_CONFIG_FIELD));
    let mut evidence = Evidence::default();
    let mut stop = NativeStop::default();
    observe(&regs, 2, false, 0, &mut stop, &mut evidence);
    assert_eq!(stop.at(), Some(refusal::AA_CONFIG_FIELD));
    assert!(evidence.contains(refusal::AA_CONFIG_FIELD));
    assert!(!evidence.contains(refusal::EXPOSED_SAMPLES));
    let research = format!("research {}: after native stop at {}", refusal::EXPOSED_SAMPLES, refusal::AA_CONFIG_FIELD);
    assert!(evidence.reason_lines().contains(&research), "{:#?}", evidence.reason_lines());
}

/// covpa2r: PA_SC_MODE_CNTL_0.MSAA_ENABLE of a one-sample draw. Clear (every draw of the saved frames): `Raster::ONE`, nothing else read. Set (RADV's one sample
/// at the application's location): the centre in the four pixels is `Raster::ONE` too; another location is one custom location (a 2x2 grid when the pixels
/// differ) with MAX_SAMPLE_DIST of the largest, and a bound depth plane names `msaa_one_sample_location_depth`.
#[cfg(test)]
#[test]
fn covpa2r_msaa_enable_one_sample() {
    use super::regs::Space;
    let set = |r: &mut Regs, a: u32, v: u32| r.set(Space::Ctx, (a - 0x28000) / 4, v);
    // Must change nothing: the bit clear with any location words, and the bit set with the centre in all four pixels (the console's clear state).
    for enable in [0u32, 1] {
        let mut r = Regs::new();
        set(&mut r, 0x28A48, 2 | enable);
        if enable == 0 {
            for a in [0x28BF8u32, 0x28C08, 0x28C18, 0x28C28] {
                set(&mut r, a, 0x7777_7777);
            }
        }
        for depth in [false, true] {
            assert_eq!(decide(&r, 0, depth, 0), Ok(Raster::ONE), "enable {enable} depth {depth}");
        }
    }
    // A location away from the centre in pixel 0 only (a 1x1 grid is the same location in all four): x = 3, y = 1 sixteenths, so MAX_SAMPLE_DIST 3.
    let mut r = Regs::new();
    set(&mut r, 0x28A48, 1);
    for a in [0x28BF8u32, 0x28C08, 0x28C18, 0x28C28] {
        set(&mut r, a, 0x13);
    }
    set(&mut r, 0x28BE0, 3 << 13);
    let mut packed = [0u8; 32];
    packed[0] = 0x13;
    assert_eq!(decide(&r, 0, false, 0), Ok(Raster { samples: 1, locations: Locations::Custom { grid2: false, packed }, per_sample: false }));
    assert_eq!(decide(&r, 0, true, 0), Err(refusal::ONE_SAMPLE_LOCATION_DEPTH));
    // MAX_SAMPLE_DIST must be the largest distance.
    set(&mut r, 0x28BE0, 2 << 13);
    assert_eq!(decide(&r, 0, false, 0), Err(refusal::MAX_SAMPLE_DIST));
    // The pixels differ: a 2x2 grid with each pixel's location; -8 sixteenths (nibble 8) is distance 8.
    set(&mut r, 0x28C28, 0x08);
    set(&mut r, 0x28BE0, 8 << 13);
    let mut grid = [0u8; 32];
    (grid[0], grid[8], grid[16], grid[24]) = (0x13, 0x13, 0x13, 0x08);
    assert_eq!(decide(&r, 0, false, 0), Ok(Raster { samples: 1, locations: Locations::Custom { grid2: true, packed: grid }, per_sample: false }));
    // The device side: one sample is a location count the caller may set only for the game's own location.
    assert_eq!(locations_to_set(1, &Locations::Standard, false), None);
    assert_eq!(locations_to_set(1, &Locations::Custom { grid2: false, packed }, true), Some((false, packed)));
}

/// covpa2r: the sample locations report of a made-up device with and without one sample (`locations_offered`): the count must be listed and a one-sample
/// location must lie in the device's range and precision.
#[cfg(test)]
#[test]
fn covpa2r_one_sample_locations_are_offered_only_from_the_device_report() {
    use crate::gpu::native_pass::direct::device::Capabilities;
    let mut packed = [0u8; 32];
    packed[0] = 0x13;
    let caps = |counts: u32| Capabilities {
        sample_locations: true, sample_location_counts: ash::vk::SampleCountFlags::from_raw(counts), sample_location_grid: [2, 2], sample_location_grids: [[2; 2]; 5],
        sample_location_range: [0.0, 0.9375], sample_location_bits: 4, variable_sample_locations: true, ..Capabilities::OFF
    };
    assert!(locations_offered(caps(0b1_1111), 1, false, &packed));
    assert!(!locations_offered(caps(0b1_1110), 1, false, &packed), "one sample not listed");
    assert!(!locations_offered(Capabilities { sample_location_range: [0.7, 0.9], ..caps(0b1_1111) }, 1, false, &packed), "location below the range");
    assert!(locations_offered(caps(0b1_1111), 1, true, &packed), "a 2x2 grid of one sample fits a grid of 2");
    assert!(!locations_offered(Capabilities { sample_location_grids: [[1; 2]; 5], ..caps(0b1_1111) }, 1, true, &packed));
    assert!(!locations_offered(caps(0b1_1111), 3, false, &packed), "a count that is no power of two");
}
