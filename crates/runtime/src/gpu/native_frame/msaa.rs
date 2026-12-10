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
    /// PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES (bits 2:0, the log2 of the count) of 4 or more: 16 samples and the values the register database does not
    /// name have no `MsaaLayout` and no multisampled image (`images::msaaimg`: 2, 4 and 8 samples).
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
    /// PA_SC_MODE_CNTL_0.MSAA_ENABLE (bit 0) is clear for a multisampled draw (GL's multisample-disabled rasterization of a multisampled target:
    /// every sample at the pixel centre, which Vulkan has no state for).
    pub const MSAA_DISABLED: &str = "msaa_enable_clear";
    /// DB_EQAA MAX_ANCHOR_SAMPLES, MASK_EXPORT_NUM_SAMPLES or ALPHA_TO_MASK_NUM_SAMPLES (each the log2 of a count) is not the count RADV writes for
    /// the draw: the anchor count is the larger of the depth plane's and the rasterizer's, the other two the rasterizer's.
    pub const EQAA_SAMPLES: &str = "msaa_eqaa_samples_differ";
    /// DB_EQAA HIGH_QUALITY_INTERSECTIONS (bit 16) or STATIC_ANCHOR_ASSOCIATIONS (bit 20) clear for a multisampled draw: RADV writes both set, and no
    /// source says what the Vulkan coverage rules give with either clear.
    pub const EQAA_FLAGS: &str = "msaa_eqaa_flags_unproven";
    /// DB_EQAA.PS_ITER_SAMPLES (6:4) and PA_SC_MODE_CNTL_1.PS_ITER_SAMPLE (bit 16) disagree, or the iterated count is above the sample count: no
    /// RADV or radeonsi state writes that pair.
    pub const PS_ITER_INCONSISTENT: &str = "msaa_ps_iter_inconsistent";
    /// The pixel stage runs more than once for a pixel (PS_ITER_SAMPLES above 0). Vulkan has sample shading for it, and with shader objects (the
    /// device here) it is not a state: "If a fragment shader entry point's interface includes an input variable decorated with SampleId, Sample
    /// Shading is considered enabled with a minSampleShading value of 1.0" (Vulkan, interfaces, SampleId; likewise SamplePosition). The
    /// translation gives the stage no such input (its sample-id VGPR is filled with zero, `stagedecode` `src::ADDR`), so the iteration has no
    /// native form yet.
    pub const PS_SAMPLE_RATE: &str = "ps_sample_rate_unmodeled";
    /// PA_SC_CENTROID_PRIORITY_0 and _1 are not the priorities RADV derives from the sample locations (`radv_compute_centroid_priority`).
    pub const CENTROID_PRIORITY: &str = "msaa_centroid_priority_differs";
    /// A multisampled draw whose sample locations are not the Vulkan standard ones, with a depth or stencil plane bound: a depth image used with
    /// custom sample locations is made with VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT and its layout transitions carry the
    /// locations (Vulkan, VkImageCreateInfo and VkSampleLocationsInfoEXT), which the image lane's depth images and barriers do not.
    pub const LOCATIONS_WITH_DEPTH: &str = "msaa_custom_locations_with_depth";
    /// A CB RESOLVE draw (CB_COLOR_CONTROL.MODE 3) whose registers are not the one form radeonsi's `si_do_CB_resolve` writes: slot 0 the source with
    /// more than one sample, slot 1 the one-sample destination, both written surfaces of one format and size in a single layer, the full channel
    /// mask on slot 1, no blend, no depth or stencil plane.
    pub const RESOLVE_FORM: &str = "msaa_resolve_form_unmodeled";
    /// A CB RESOLVE of an integer format: Vulkan resolves an integer colour attachment only by taking sample 0 (VkResolveModeFlagBits: AVERAGE is
    /// for non-integer formats), and the card's resolve of one is not that.
    pub const RESOLVE_INTEGER: &str = "msaa_resolve_integer_unproven";
}

/// The two surfaces of a CB RESOLVE draw: `source` (slot 0, `1 << log2` samples) is averaged into `dest` (slot 1, one sample).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvePair {
    pub source: super::targets::ColorTarget,
    pub dest: super::targets::ColorTarget,
    pub samples: u32,
}

/// The samples of the rasterizer and where they are. `samples` is 1, 2, 4 or 8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Raster {
    pub samples: u32,
    pub locations: Locations,
}

impl Raster {
    /// One sample per pixel: what every draw of the saved frames has.
    pub const ONE: Raster = Raster { samples: 1, locations: Locations::Standard };
}

impl Default for Raster {
    fn default() -> Self {
        Raster::ONE
    }
}

/// Where the samples of a pixel are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Locations {
    /// The Vulkan standard locations of the sample count (`standard`), which `VkPhysicalDeviceLimits::standardSampleLocations` says the device uses.
    Standard,
    /// Locations of the game's own (VK_EXT_sample_locations): `packed[8 * pixel + sample]` holds the hardware's signed 4-bit x (low nibble) and y
    /// (high nibble), in sixteenths of a pixel from its centre, of each sample of pixel X0Y0, X1Y0, X0Y1, X1Y1 (a grid of 1x1 holds only pixel 0).
    Custom { grid2: bool, packed: [u8; 32] },
}

/// The Vulkan standard sample locations (primsrast, "Multisampling", the standard sample locations table; origin at the pixel's upper left):
/// 2 samples (0.75, 0.75) (0.25, 0.25); 4 samples (0.375, 0.125) (0.875, 0.375) (0.125, 0.625) (0.625, 0.875); 8 samples (0.5625, 0.3125)
/// (0.4375, 0.6875) (0.8125, 0.5625) (0.3125, 0.1875) (0.1875, 0.8125) (0.0625, 0.4375) (0.6875, 0.9375) (0.9375, 0.0625).
const STANDARD_2: [(f32, f32); 2] = [(0.75, 0.75), (0.25, 0.25)];
const STANDARD_4: [(f32, f32); 4] = [(0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)];
const STANDARD_8: [(f32, f32); 8] = [(0.5625, 0.3125), (0.4375, 0.6875), (0.8125, 0.5625), (0.3125, 0.1875), (0.1875, 0.8125), (0.0625, 0.4375), (0.6875, 0.9375), (0.9375, 0.0625)];

/// The Vulkan location of a hardware nibble pair (signed sixteenths of a pixel from the centre): `0.5 + v / 16`, the inverse of RADV's
/// `radv_convert_user_sample_locs` (`floorf((user - 0.5) * 16)`, clamped to -8..7), exact for every nibble.
pub fn vulkan_location(nibble: u8) -> (f32, f32) {
    let s = |v: u8| f32::from(((v & 0xF) as i8) << 4 >> 4) / 16.0 + 0.5;
    (s(nibble), s(nibble >> 4))
}

/// The hardware nibble of a Vulkan standard location: RADV's `floorf((u - 0.5) * 16)`, which is exact for the table's multiples of 1/16.
fn nibble_of(u: (f32, f32)) -> u8 {
    let c = |v: f32| (((v - 0.5) * 16.0).floor() as i32).clamp(-8, 7) as u8 & 0xF;
    c(u.0) | c(u.1) << 4
}

/// The standard locations of `samples` as hardware nibbles (the pair of each sample), None for a count with no standard locations here.
pub fn standard(samples: u32) -> Option<[u8; 8]> {
    let mut out = [0u8; 8];
    let table: &[(f32, f32)] = match samples {
        2 => &STANDARD_2,
        4 => &STANDARD_4,
        8 => &STANDARD_8,
        _ => return None,
    };
    for (o, &u) in out.iter_mut().zip(table) {
        *o = nibble_of(u);
    }
    Some(out)
}

/// PA_SC_AA_CONFIG (0x28BE0) MSAA_NUM_SAMPLES, bits 2:0, the log2 of the rasterizer's sample count: 0 to 3 (one to eight samples), else
/// `msaa_unsupported`. The one read a single-sample draw makes here.
pub fn log2_samples(regs: &Regs) -> Result<u32, &'static str> {
    match ctx(regs, 0x28BE0) & 7 {
        l @ 0..=3 => Ok(l),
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

/// DB_EQAA (0x28804) for a draw that is not multisampled: no named field is set (bits 2:0, 6:4, 10:8, 14:12, 16 to 21, 26:24, 27).
pub fn eqaa_single(word: u32) -> Result<(), &'static str> {
    if word & EQAA_NAMED != 0 { Err(tr::TARGET_EQAA_UNMODELED) } else { Ok(()) }
}

const EQAA_NAMED: u32 = 0x0F3F_7777;

/// DB_EQAA of a multisampled draw. Values RADV writes for a Vulkan multisample state (`radv_emit_rasterization_samples`, the gfx10.3 branch):
/// HIGH_QUALITY_INTERSECTIONS (16), INCOHERENT_EQAA_READS (17) and STATIC_ANCHOR_ASSOCIATIONS (20) set; MAX_ANCHOR_SAMPLES (2:0) the log2 of the
/// larger of the depth samples and the rasterization samples (`log2_anchor`); PS_ITER_SAMPLES (6:4) the log2 of the iteration count (returned);
/// MASK_EXPORT_NUM_SAMPLES (10:8) and ALPHA_TO_MASK_NUM_SAMPLES (14:12) the log2 of the rasterization samples. OVERRASTERIZATION_AMOUNT
/// (26:24, conservative rasterization or smooth lines only), ENABLE_POSTZ_OVERRASTERIZATION (27), INTERPOLATE_COMP_Z (18), INTERPOLATE_SRC_Z (19)
/// and ALPHA_TO_MASK_EQAA_DISABLE (21) are zero. INCOHERENT_EQAA_READS is a cache-coherence setting of the colour block's reads of a surface
/// (RADV sets it on gfx10; radeonsi `si_emit_msaa_config` too) and either value is a Vulkan draw.
pub fn eqaa_multi(word: u32, log2: u32, log2_anchor: u32) -> Result<u32, &'static str> {
    if word & (7 << 24 | 1 << 27 | 3 << 18 | 1 << 21) != 0 {
        return Err(tr::TARGET_EQAA_UNMODELED);
    }
    if word & 7 != log2_anchor || (word >> 8) & 7 != log2 || (word >> 12) & 7 != log2 {
        return Err(refusal::EQAA_SAMPLES);
    }
    if word & (1 << 16) == 0 || word & (1 << 20) == 0 {
        return Err(refusal::EQAA_FLAGS);
    }
    Ok((word >> 4) & 7)
}

/// The fields of PA_SC_AA_CONFIG (0x28BE0) the register database names, bits: MSAA_NUM_SAMPLES 2:0, AA_MASK_CENTROID_DTMN 4, MAX_SAMPLE_DIST 16:13,
/// MSAA_EXPOSED_SAMPLES 22:20, DETAIL_TO_EXPOSED_MODE 25:24, COVERAGE_TO_SHADER_SELECT 27:26, SAMPLE_COVERAGE_ENCODING 28, COVERED_CENTROID_IS_CENTER 29.
const AA_CONFIG_NAMED: u32 = 7 | 1 << 4 | 0xF << 13 | 7 << 20 | 3 << 24 | 3 << 26 | 1 << 28 | 1 << 29;

/// The four pixels' sample locations as the registers hold them: PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0 (0x28BF8), X1Y0_0 (0x28C08), X0Y1_0 (0x28C18),
/// X1Y1_0 (0x28C28), each followed by its _1 word (samples 4 to 7); sample `k` is in word `k / 4`, x at bits `8 * (k % 4)` +3:0 and y at +7:4
/// (RADV `radv_compute_sample_locs_pixel`), signed. The nibble pair of sample `k` of pixel `p` is `packed[8 * p + k]`.
fn read_locations(regs: &Regs, samples: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (p, base) in [0x28BF8u32, 0x28C08, 0x28C18, 0x28C28].into_iter().enumerate() {
        for w in 0..samples.div_ceil(4) {
            let word = ctx(regs, base + 4 * w);
            for k in 0..4u32.min(samples - 4 * w) {
                out[8 * p + (4 * w + k) as usize] = (word >> (8 * k)) as u8;
            }
        }
    }
    out
}

/// RADV's PA_SC_CENTROID_PRIORITY_0 and _1 (`radv_compute_centroid_priority`) of pixel X0Y0's locations: each sample's distance from the centre
/// (squared, in sixteenths), then for rank `i` the not yet ranked sample of least distance (the first of equals), the priorities of the eight
/// 4-bit entries repeating the ranks modulo the sample count, and the 32 bits repeated in both words.
pub fn centroid_priority(locs: &[u8; 8], samples: u32) -> u64 {
    let s = |v: u8| i32::from(((v & 0xF) as i8) << 4 >> 4);
    let mut dist: Vec<u32> = locs[..samples as usize].iter().map(|&v| (s(v) * s(v) + s(v >> 4) * s(v >> 4)) as u32).collect();
    let mut ranks = [0u32; 8];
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
    if log2 == 0 {
        return Ok(Raster::ONE);
    }
    let samples = 1u32 << log2;
    // PA_SC_MODE_CNTL_0.MSAA_ENABLE: RADV `msaa_enable = rasterization_samples > 1`.
    if ctx(regs, 0x28A48) & 1 == 0 {
        return Err(refusal::MSAA_DISABLED);
    }
    let aa = ctx(regs, 0x28BE0);
    if aa & !AA_CONFIG_NAMED != 0 || aa & (1 << 4 | 3 << 24 | 1 << 28) != 0 {
        return Err(refusal::AA_CONFIG_FIELD);
    }
    // (COVERAGE_TO_SHADER_SELECT, bits 27:26, is the raster table's `Is(0)`; COVERED_CENTROID_IS_CENTER, bit 29, is the hardware's choice of the
    // centroid inside a covered pixel, which RADV sets by hardware generation for the same Vulkan state: either value is one.)
    if (aa >> 20) & 7 != log2 {
        return Err(refusal::EXPOSED_SAMPLES);
    }
    // DB_EQAA: the anchor count is the larger of the depth plane's and the rasterizer's (RADV `z_samples`), the plane's own count only where one is bound.
    let anchor = if depth || z_log2 != 0 { z_log2.max(log2) } else { log2 };
    let ps_iter = eqaa_multi(ctx(regs, 0x28804), log2, anchor)?;
    let iter_bit = ctx(regs, 0x28A4C) & (1 << 16) != 0;
    if iter_bit != (ps_iter > 0) || ps_iter > log2 {
        return Err(refusal::PS_ITER_INCONSISTENT);
    }
    if ps_iter > 0 {
        return Err(refusal::PS_SAMPLE_RATE);
    }
    // Sample locations of the four pixels of a quad, then what depends on them.
    let packed = read_locations(regs, samples);
    let std = standard(samples).ok_or(refusal::SAMPLES_UNSUPPORTED)?;
    let is_std = (0..4).all(|p| packed[8 * p..8 * p + samples as usize] == std[..samples as usize]);
    let max_dist = (0..4)
        .flat_map(|p| packed[8 * p..8 * p + samples as usize].iter().copied())
        .map(|v| i32::from(((v & 0xF) as i8) << 4 >> 4).abs().max(i32::from(((v >> 4) as i8) << 4 >> 4).abs()))
        .max()
        .unwrap_or(0) as u32;
    if (aa >> 13) & 0xF != max_dist {
        return Err(refusal::MAX_SAMPLE_DIST);
    }
    let mut first = [0u8; 8];
    first.copy_from_slice(&packed[..8]);
    let want = centroid_priority(&first, samples);
    if (u64::from(ctx(regs, 0x28BD8)) << 32 | u64::from(ctx(regs, 0x28BD4))) != want {
        return Err(refusal::CENTROID_PRIORITY);
    }
    let locations = if is_std {
        Locations::Standard
    } else {
        if depth {
            return Err(refusal::LOCATIONS_WITH_DEPTH);
        }
        let grid2 = (1..4).any(|p| packed[8 * p..8 * p + 8] != packed[..8]);
        let mut out = [0u8; 32];
        out[..if grid2 { 32 } else { 8 }].copy_from_slice(&packed[..if grid2 { 32 } else { 8 }]);
        Locations::Custom { grid2, packed: out }
    };
    Ok(Raster { samples, locations })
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
    for base in [0x28BF8u32, 0x28C08, 0x28C18, 0x28C28] {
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
        assert_eq!(standard(16), None);
        // Every standard location is a multiple of a sixteenth: the nibble round trips to the Vulkan value.
        for (n, table) in [(2usize, &STANDARD_2[..]), (4, &STANDARD_4[..]), (8, &STANDARD_8[..])] {
            let s = standard(n as u32).unwrap();
            for (i, &u) in table.iter().enumerate() {
                assert_eq!(vulkan_location(s[i]), u, "{n} samples, sample {i}");
            }
        }
    }

    #[test]
    fn the_rasterizer_count_is_the_log2_field_up_to_eight_samples() {
        for l in 0..=3 {
            let mut r = Regs::new();
            set(&mut r, 0x28BE0, l | 0xFFFF_FFF8);
            assert_eq!(log2_samples(&r), Ok(l));
        }
        for l in 4..=7 {
            let mut r = Regs::new();
            set(&mut r, 0x28BE0, l);
            assert_eq!(log2_samples(&r), Err(refusal::SAMPLES_UNSUPPORTED), "{l}");
        }
    }

    #[test]
    fn slots_and_planes_must_hold_the_rasterizers_count() {
        for log2 in 0..=3u32 {
            for ns in 0..8u32 {
                for nf in 0..4u32 {
                    let attrib = ns << 12 | nf << 15;
                    let want = if ns != nf { Err(tr::TARGET_EQAA_UNMODELED) } else if nf != log2 { Err(refusal::TARGET_SAMPLES_DIFFER) } else { Ok(()) };
                    assert_eq!(slot_samples(attrib, log2), want, "log2 {log2} samples {ns} fragments {nf}");
                }
            }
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
        assert_eq!(decide(&r, 0, true, 0), Ok(Raster::ONE));
        assert_eq!(Raster::default(), Raster::ONE);
        // DB_EQAA of a single-sample draw: every named field refused, the rest nothing.
        assert_eq!(eqaa_single(0), Ok(()));
        assert_eq!(eqaa_single(!EQAA_NAMED), Ok(()));
        for b in (0..3).chain(4..7).chain(8..11).chain(12..15).chain(16..22).chain(24..28) {
            assert_eq!(eqaa_single(1 << b), Err(tr::TARGET_EQAA_UNMODELED), "bit {b}");
        }
    }

    #[test]
    fn radvs_words_for_two_four_and_eight_samples_are_standard_samples() {
        for l in 1..=3u32 {
            let r = radv(l);
            assert_eq!(decide(&r, l, true, l), Ok(Raster { samples: 1 << l, locations: Locations::Standard }), "{} samples", 1 << l);
            // The same without a depth plane.
            assert_eq!(decide(&r, l, false, 0), Ok(Raster { samples: 1 << l, locations: Locations::Standard }));
        }
    }

    #[test]
    fn every_value_of_each_multisample_field_is_a_value_or_a_named_refusal() {
        for l in 1..=3u32 {
            let ok = Raster { samples: 1 << l, locations: Locations::Standard };
            // PA_SC_MODE_CNTL_0.MSAA_ENABLE
            let mut r = radv(l);
            set(&mut r, 0x28A48, 0);
            assert_eq!(decide(&r, l, false, 0), Err(refusal::MSAA_DISABLED));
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
    fn the_pixel_stage_that_runs_for_each_sample_has_no_native_form_yet_and_is_named() {
        for l in 1..=3u32 {
            // Iterating at every power of two up to the count: the PS_ITER_SAMPLE bit follows the field, as RADV writes them.
            for it in 0..8u32 {
                let mut r = radv(l);
                let w = ctx(&r, 0x28804) & !(7 << 4) | it << 4;
                set(&mut r, 0x28804, w);
                set(&mut r, 0x28A4C, if it > 0 { 1 << 16 } else { 0 });
                let want = if it > l { Err(refusal::PS_ITER_INCONSISTENT) } else if it > 0 { Err(refusal::PS_SAMPLE_RATE) } else { Ok(()) };
                assert_eq!(decide(&r, l, false, 0).map(|_| ()), want, "log2 {l} iterations {it}");
                // The bit alone, or the field alone: inconsistent.
                let mut r = radv(l);
                set(&mut r, 0x28A4C, 1 << 16);
                assert_eq!(decide(&r, l, false, 0), Err(refusal::PS_ITER_INCONSISTENT));
            }
        }
    }

    #[test]
    fn locations_that_are_not_the_standard_ones_are_custom_with_their_grid() {
        for l in 1..=3u32 {
            let samples = 1usize << l;
            // All four pixels the same, not the standard ones: a 1x1 grid. Sample k at (k - 4, 3 - k), clamped to the nibble.
            let mut locs = [0u8; 8];
            for k in 0..samples {
                locs[k] = ((k as i32 - 4) as u8 & 0xF) | (((3 - k as i32) as u8 & 0xF) << 4);
            }
            let build = |per_pixel: &dyn Fn(usize) -> [u8; 8]| {
                let mut r = radv(l);
                for (p, base) in [0x28BF8u32, 0x28C08, 0x28C18, 0x28C28].into_iter().enumerate() {
                    let locs = per_pixel(p);
                    for w in 0..samples.div_ceil(4) {
                        let mut word = 0u32;
                        for k in 0..4.min(samples - 4 * w) {
                            word |= u32::from(locs[4 * w + k]) << (8 * k);
                        }
                        set(&mut r, base + 4 * w as u32, word);
                    }
                }
                let md = (0..4).flat_map(|p| per_pixel(p)[..samples].to_vec()).map(|v| i32::from(((v & 0xF) as i8) << 4 >> 4).abs().max(i32::from(((v >> 4) as i8) << 4 >> 4).abs())).max().unwrap() as u32;
                let w = ctx(&r, 0x28BE0) & !(0xF << 13) | md << 13;
                set(&mut r, 0x28BE0, w);
                let first = per_pixel(0);
                let cp = centroid_priority(&first, samples as u32);
                set(&mut r, 0x28BD4, cp as u32);
                set(&mut r, 0x28BD8, (cp >> 32) as u32);
                r
            };
            let r = build(&|_| locs);
            let got = decide(&r, l, false, 0).unwrap();
            let Locations::Custom { grid2, packed } = got.locations else { panic!("custom") };
            assert!(!grid2);
            assert_eq!(&packed[..samples], &locs[..samples]);
            assert_eq!(&packed[8..], &[0u8; 24]);
            // With a depth plane bound the custom locations are refused by name.
            assert_eq!(decide(&r, l, true, l), Err(refusal::LOCATIONS_WITH_DEPTH));
            // Pixel X1Y1 different: a 2x2 grid with the four pixels.
            let r = build(&|p| if p == 3 { let mut o = locs; o[0] ^= 0x11; o } else { locs });
            let Locations::Custom { grid2, packed } = decide(&r, l, false, 0).unwrap().locations else { panic!("custom") };
            assert!(grid2);
            assert_eq!(packed[24] , locs[0] ^ 0x11);
            // The standard locations in pixel 0 and a different pixel 3: custom as well (every pixel must be standard).
            let std = standard(samples as u32).unwrap();
            let r = build(&|p| if p == 3 { let mut o = std; o[0] ^= 0x11; o } else { std });
            assert!(matches!(decide(&r, l, false, 0).unwrap().locations, Locations::Custom { grid2: true, .. }));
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
}
