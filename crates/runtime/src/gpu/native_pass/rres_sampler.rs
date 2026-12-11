//! The native sampler store of the owned pass close (R-RES): a pure S# decode, a frozen map of the engine's own
//! `VkSampler`s, and the refusal names. Nothing here calls the old core (`Images::sampler`, `sampler_try`).
//!
//! native: not yet checked (every item of this file).
//!
//! What the game does comes from the game's own words: the 4 S# dwords and the compare flag of the recipe row. How is
//! the engine's own Vulkan objects. The sampler is built from those words alone. It takes none of the three inputs the
//! old core adds (`sampler_key_extra`: PC anisotropy and upscale bias; `DS_CMP_ALWAYS`). Every S# bit the decode does
//! not read must be zero, and every value it cannot map exactly refuses by name. No silent fallback, no clamp, no
//! loosen switch.
//!
//! Compile once. `SamplerStore::build` makes every sampler it will ever hand out, from a key list, and the map is then
//! frozen: `get` takes no lock, allocates nothing and creates nothing. A key that is not in the map refuses
//! `rres_sampler_unlisted` and is counted, so the pass falls back to the old core and the draw is still drawn.
//!
//! CREATION TIMING SEAM (owner's choice, not decided here). The draft names two ways to fill the key list for words
//! that are not `Src::Const` in the recipe: (a) a sampler list file built offline from boots, or (b) creation on a
//! worker off the frame path, used from the next pass. This file has only the seam: `const_keys` lists what the
//! recipes' own constants give, `SamplerStore::build` builds a frozen map from any key list (so a file or a worker
//! batch both feed it), `install`/`installed` hold the one process-wide map. Nothing calls them yet: no startup call,
//! no worker, no list file, no device teardown (`handles` lists what to destroy). Off is zero work.

#![allow(dead_code)]

use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_branch;
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::Watch;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

use super::direct::plan::{Kind, LoweredResource, Src};

/// Address mode with no exact Vulkan sampler mode: half-border modes 4 and 5, mirror-once with border (7), or
/// mirror-once without the device feature.
pub(in crate::gpu::native_pass) const ADDR_MODE: &str = "rres_sampler_addr_mode";
/// Border colour type 3 (the border colour table): no table is read.
pub(in crate::gpu::native_pass) const BORDER_TABLE: &str = "rres_sampler_border_table";
/// A nonzero S# bit that the decode does not map, or a value it cannot map exactly. The row names the field.
pub(in crate::gpu::native_pass) const BITS_UNMAPPED: &str = "rres_sampler_bits_unmapped";
/// The words are valid, and the frozen map holds no sampler for them.
pub(in crate::gpu::native_pass) const UNLISTED: &str = "rres_sampler_unlisted";
/// The anisotropy and volume-filter rules the decode applies to the S# words, each counted by name when it fires (census line
/// `rules`, once per distinct S#). None of them refuses. Sources, all primary: RDNA2 ISA Table 46 (S#): "xy mag filter ...
/// Magnification filter: 0=point, 1=bilinear, 2=aniso-point, 3=aniso-linear", "xy min filter" (the same values), "max aniso
/// ratio" (0 = 1:1, 1 = 2:1, 2 = 4:1, 3 = 8:1, 4 = 16:1; 5 to 7 are not defined), "z filter ... Volume Filter: 0=none (use XY
/// min/mag filter), 1=point, 2=linear". The AMD Vulkan driver (xgl `VkToPalTexFilter`) and PAL (`GetAnisoRatio`) write the ratio
/// and the aniso-class filters together, so an aniso ratio rides with an aniso-class filter; the ISA names the aniso filters as the
/// filters that use it. Vulkan spec, `VkSamplerCreateInfo`: "anisotropyEnable is VK_TRUE to enable anisotropic filtering",
/// "maxAnisotropy is the anisotropy value clamp used by the sampler when anisotropyEnable is VK_TRUE", valid usage "If the
/// samplerAnisotropy feature is not enabled, anisotropyEnable must be VK_FALSE" and "If anisotropyEnable is VK_TRUE, maxAnisotropy
/// must be between 1.0 and VkPhysicalDeviceLimits::maxSamplerAnisotropy, inclusive".
///
/// A ratio above 0 with neither xy filter aniso-class: the ratio is inert (no filter uses it); Vulkan sampler with no anisotropy.
pub(in crate::gpu::native_pass) const RULE_ANISO_RATIO_INERT: &str = "sampler_aniso_ratio_inert";
/// A ratio above 0 with the min filter aniso-class and the mag filter not: anisotropy on (anisotropic filtering acts on a
/// minified footprint), the mag filter by its own class (bit 0: point or bilinear).
pub(in crate::gpu::native_pass) const RULE_ANISO_MIN_ONLY: &str = "sampler_aniso_min_only";
/// A ratio above 0 with the mag filter aniso-class and the min filter not: the ratio is inert (nothing minified is filtered
/// anisotropically), both filters by their class bit 0.
pub(in crate::gpu::native_pass) const RULE_ANISO_MAG_ONLY_INERT: &str = "sampler_aniso_mag_only_inert";
/// The ratio is above `maxSamplerAnisotropy` (or that limit is below 2): the device's own maximum is the anisotropy.
pub(in crate::gpu::native_pass) const RULE_ANISO_DEVICE_MAX: &str = "sampler_aniso_device_max";
/// `samplerAnisotropy` is not offered by the device: the plain filter (named fallback, any-device rule G372).
pub(in crate::gpu::native_pass) const RULE_ANISO_UNAVAILABLE: &str = "sampler_aniso_unavailable";
/// A z filter (1 point, 2 linear) that is not the xy request, on samplers every use of which is a view that is not a volume
/// (`SampleUses::non_volume`): the Volume Filter acts on the z axis of a volume only (RDNA2 ISA Table 46: "z filter ... Volume Filter:
/// 0=none (use XY min/mag filter), 1=point, 2=linear"), so on a view without a z axis it is inert.
pub(in crate::gpu::native_pass) const RULE_Z_FILTER_INERT: &str = "sampler_z_filter_inert";
/// A z filter that is not the xy request (z 1 or 2 against the other class, or the value 3 the ISA does not define) on a sampler that
/// is not proven to be used with non-volume views only: the xy filters decide all three axes of the volume. Owner G391: no console to
/// check the hardware's z blend, and no refusal for lack of one. Vulkan, `VkSamplerCreateInfo`: `magFilter` and `minFilter` are "the
/// magnification filter to apply to lookups" and "the minification filter to apply to lookups" and the sampler has no z filter of its
/// own, so a 3D image view is filtered on its third axis by the same filter. The sampler is the sampler of the same words with z 0.
pub(in crate::gpu::native_pass) const RULE_Z_FILTER_AS_XY: &str = "sampler_z_filter_as_xy";
/// The S# hint fields the card's own filter decides (owner G354: "no exact PC form, the card's filter decides"), each counted by name
/// when nonzero (`HINTS`). A Vulkan sampler has no state for any of them; the sampler is the sampler of the same words with the
/// field zero. The names are `sampler_hint_card_decides:<field>`.
pub(in crate::gpu::native_pass) const RULE_HINT_PERF_Z: &str = "sampler_hint_card_decides:perf_z";
pub(in crate::gpu::native_pass) const RULE_HINT_PERF_MIP: &str = "sampler_hint_card_decides:perf_mip";
pub(in crate::gpu::native_pass) const RULE_HINT_MIP_POINT_PRECLAMP: &str = "sampler_hint_card_decides:mip_point_preclamp";
pub(in crate::gpu::native_pass) const RULE_HINT_DERIV_ADJUST_EN: &str = "sampler_hint_card_decides:deriv_adjust_en";
pub(in crate::gpu::native_pass) const RULE_HINT_MC_COORD_TRUNC: &str = "sampler_hint_card_decides:mc_coord_trunc";
pub(in crate::gpu::native_pass) const RULE_HINT_ANISO_BIAS: &str = "sampler_hint_card_decides:aniso_bias";
pub(in crate::gpu::native_pass) const RULE_HINT_ANISO_OVERRIDE: &str = "sampler_hint_card_decides:aniso_override";
/// A nonzero border colour pointer beside a border colour type other than 3: the pointer is not read (RDNA2 ISA Table 46: "border color
/// type: Opaque-black, transparent-black, white, use border color ptr", so the pointer is used with type 3 only). With type 3 the
/// border table refusal (`BORDER_TABLE`) stands, whatever the pointer holds.
pub(in crate::gpu::native_pass) const RULE_BORDER_PTR_UNUSED: &str = "sampler_border_ptr_unused";
/// `lod_bias_sec` nonzero with the perf_mod of every T# the sampler is used with the same and known: the secondary bias, scaled by the
/// T#'s `perf_mod` (`lod_bias_sec_scaled`), is added to the LOD bias of the Vulkan sampler (`mipLodBias`).
pub(in crate::gpu::native_pass) const RULE_LOD_BIAS_SEC_FOLDED: &str = "sampler_lod_bias_sec_folded";
/// `force_degamma` (S# word 0 bit 20) set and the caller proved that every image it samples is viewed through the sRGB twin of its format
/// (`SampleUses::degamma_view`): the sampler is the sampler of the same words with the bit clear, and the sRGB view does the conversion.
pub(in crate::gpu::native_pass) const RULE_FORCE_DEGAMMA_SRGB_VIEW: &str = "sampler_force_degamma_srgb_view";
/// The startup list holds more distinct samplers than the cap.
pub(in crate::gpu::native_pass) const CAP: &str = "rres_sampler_cap";

/// One named refusal, with the field the row prints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct SamplerRefusal {
    pub name: &'static str,
    pub field: &'static str,
}

fn refuse<T>(name: &'static str, field: &'static str) -> Result<T, SamplerRefusal> {
    Err(SamplerRefusal { name, field })
}

/// Every field name `decode` can refuse under `BITS_UNMAPPED`, with the refusal name that carries the field:
/// `rres_sampler_bits_unmapped:<field>`. The names are static strings so a hole row says which S# field refused.
/// A field not listed keeps the plain `BITS_UNMAPPED` name (never silently another name).
const BITS_UNMAPPED_NAMED: [(&str, &str); 11] = [
    ("force_unnormalized", "rres_sampler_bits_unmapped:force_unnormalized"),
    ("force_degamma", "rres_sampler_bits_unmapped:force_degamma"),
    ("disable_cube_wrap", "rres_sampler_bits_unmapped:disable_cube_wrap"),
    ("filter_mode", "rres_sampler_bits_unmapped:filter_mode"),
    ("skip_degamma", "rres_sampler_bits_unmapped:skip_degamma"),
    ("lod_bias_sec", "rres_sampler_bits_unmapped:lod_bias_sec"),
    ("s3_reserved", "rres_sampler_bits_unmapped:s3_reserved"),
    ("mip_filter", "rres_sampler_bits_unmapped:mip_filter"),
    ("max_aniso_ratio", "rres_sampler_bits_unmapped:max_aniso_ratio"),
    ("lod_bias", "rres_sampler_bits_unmapped:lod_bias"),
    ("max_lod_below_min", "rres_sampler_bits_unmapped:max_lod_below_min"),
];


/// The hole name of a refusal: `rres_sampler_bits_unmapped:<field>` for a `BITS_UNMAPPED` refusal of a listed field,
/// else the refusal's own name (the other names already say what refused). Pure; it changes no decision.
pub(in crate::gpu) fn refusal_name(r: SamplerRefusal) -> &'static str {
    if r.name == BITS_UNMAPPED {
        if let Some(&(_, full)) = BITS_UNMAPPED_NAMED.iter().find(|&&(field, _)| field == r.field) {
            return full;
        }
    }
    r.name
}

/// What the device decides about a sampler. The decode takes them so it stays pure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::gpu) struct SamplerCaps {
    /// `samplerMirrorClampToEdge` is enabled (`vk::mirror_clamp`).
    pub mirror_once: bool,
    /// `maxSamplerLodBias`.
    pub max_lod_bias: f32,
    /// `maxSamplerAnisotropy`. A ratio whose `2^ratio` is above it gives the device's own maximum (`RULE_ANISO_DEVICE_MAX`).
    pub max_anisotropy: f32,
    /// `samplerAnisotropy` is enabled (`vk::sampler_anisotropy`). Without it the sampler has no anisotropy (`RULE_ANISO_UNAVAILABLE`).
    pub anisotropy: bool,
    /// `nonSeamlessCubeMap` is enabled (`vk::non_seamless_cube`) and the caller takes the S# DISABLE_CUBE_WRAP bit: it maps to
    /// the sampler flag `VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT`. Without it the bit refuses by name.
    pub non_seamless: bool,
}

/// Address mode, from the S# clamp field. 0 wrap, 1 mirror, 2 clamp to the last texel, 3 mirror once to the last
/// texel, 6 clamp to border. Modes 4, 5 and 7 have no exact Vulkan mode and refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu) enum Addr {
    Repeat,
    Mirror,
    ClampEdge,
    MirrorOnce,
    ClampBorder,
}

/// Mip filter, from s2[26:28): 0 none, 1 point, 2 linear. 3 refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu) enum Mip {
    None,
    Point,
    Linear,
}

/// Border colour type, from s3[30:32): 0 transparent black, 1 opaque black, 2 opaque white. 3 refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu) enum Border {
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
}

/// The decoded S#: only the game's words, in whole units (lod values in 1/256).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu) struct SamplerSpec {
    pub addr: [Addr; 3],
    pub mag_linear: bool,
    pub min_linear: bool,
    pub mip: Mip,
    /// The Vulkan `maxAnisotropy` when anisotropy is on (2..=16), 0 when it is off. From the S# max_aniso_ratio (2^ratio) under
    /// the rules of `aniso_rule`: on only with an aniso-class min filter, never above the device's limit.
    pub aniso: u8,
    pub lod_bias: i32,
    pub min_lod: u32,
    pub max_lod: u32,
    pub border: Border,
    /// The recipe row's flag: a depth-compare sample.
    pub compare: bool,
    /// The S# compare function (0 never .. 7 always). Applies only when `compare`.
    pub compare_func: u8,
    /// S# DISABLE_CUBE_WRAP (word 0 bit 28): no seamless cube filtering ("disables seamless DX10 cubemaps, allows cubemaps to
    /// clamp according to clamp_x and clamp_y fields", RDNA2 ISA Table 46). Vulkan filters cube maps seamlessly always, unless
    /// the sampler has `VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT` (VK_EXT_non_seamless_cube_map), which is that request.
    pub non_seamless_cube: bool,
}

/// Fields the decode does not read and cannot map. Any nonzero bit refuses `rres_sampler_bits_unmapped` with the field's
/// name. The names and bit positions are the gfx10 S# register's (Mesa `gfx10-rsrc.json` SQ_IMG_SAMP_WORD0..3, and PAL
/// `gfx10_sq_ko_reg.h` `sq_img_samp_t`; the two agree). Each is a B field: the game asks for it and Vulkan has no setting,
/// or no source says what it does. The fields the card's own filter decides (`PC_FILTER`, `HINTS`) are not in this table, nor are the
/// two the decode reads under a proof (`lod_bias_sec`, `force_degamma`: see `decode_for`), nor the border colour pointer (read with
/// border type 3 only).
const UNMAPPED: [&[(u32, &str)]; 4] = [
    &[
        // VkSamplerCreateInfo::unnormalizedCoordinates: has shader-side limits nobody has proved here.
        (1 << 15, "force_unnormalized"),
        // RDNA2 ISA Table 46: "force format to srgb if data_format allows": the sampled texels of an 8-bit UNORM view are read as its sRGB twin.
        // Vulkan has no sampler state for it: the route is an sRGB view of the image (`VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` and a format list,
        // made with the image: `images/create.rs`). The decode reads it only when the caller proves that every image the S# samples is viewed
        // that way (`SampleUses::degamma_view`, `decode_for`); every other caller keeps the refusal, which stays the name of a use no view covers.
        (1 << 20, "force_degamma"),
        // VK_EXT_non_seamless_cube_map is not enabled.
        // Taken when the device has VK_EXT_non_seamless_cube_map (`SamplerCaps::non_seamless`, `decode_for`).
        (1 << 28, "disable_cube_wrap"),
        // VkSamplerReductionMode: the key has no image format to prove FILTER_MINMAX.
        (0x3 << 29, "filter_mode"),
        (1 << 31, "skip_degamma"),
    ],
    &[],
    &[],
    &[(0x3_ffff << 12, "s3_reserved")],
];

/// The S# hint fields the card's own filter decides (owner G354). Each is how the hardware filters or tunes, not what the game asks
/// for, and a Vulkan sampler has no state for it, so the card's own Vulkan sampler does it the PC way: `decode` ignores the value, and
/// counts it by name when nonzero (census line `rules`, `sampler_hint_card_decides:<field>`, once per distinct S#). (word, mask, field,
/// count name, source text.) Sources: RDNA2 ISA Table 46 and the gfx10 S# register (Mesa `gfx10-rsrc.json` SQ_IMG_SAMP_WORD0..2, PAL
/// `gfx10_sq_ko_reg.h` `sq_img_samp_t`).
pub(in crate::gpu::native_pass) const HINTS: [(usize, u32, &str, &str, &str); 7] = [
    (1, 0xf << 28, "perf_z", RULE_HINT_PERF_Z,
        "RDNA2 ISA Table 46 lists the field (bits 63:60) with no description. Neither PAL nor Mesa writes it. T# perf_mod scales it. Nothing documents an effect"),
    (1, 0xf << 24, "perf_mip", RULE_HINT_PERF_MIP,
        "RDNA2 ISA Table 46 (bits 59:56): \"enables bilinear blend fraction truncation to 1 bit for motion compensation\". A filter-weight tuning of the card's own bilinear unit (the same kind of choice as trunc_coord), scaled by T# perf_mod"),
    (2, 1 << 28, "mip_point_preclamp", RULE_HINT_MIP_POINT_PRECLAMP,
        "gfx10 S# register word 2 bit 28. PAL writes 0 and documents nothing"),
    (2, 1 << 31, "deriv_adjust_en", RULE_HINT_DERIV_ADJUST_EN,
        "gfx10 S# register word 2 bit 31. No driver (PAL, xgl, Mesa) sets it and nothing documents it"),
    (0, 1 << 19, "mc_coord_trunc", RULE_HINT_MC_COORD_TRUNC,
        "RDNA2 ISA Table 46 (bit 19), the motion compensation counterpart of the texel coordinate rounding (trunc_coord). No driver (PAL, xgl, Mesa) sets it"),
    (0, 0x3f << 21, "aniso_bias", RULE_HINT_ANISO_BIAS,
        "RDNA2 ISA Table 46 (6 bits, u1.5): the anisotropic filter's own bias, scaled by T# perf_mod. PAL sets it only from a driver setting inside the !preciseAniso tuning block: a quality versus speed choice of the card's own anisotropic filter, which Vulkan leaves to the implementation (`maxAnisotropy` is a clamp, not a footprint)"),
    (2, 1 << 29, "aniso_override", RULE_HINT_ANISO_OVERRIDE,
        "RDNA2 ISA Table 46: \"Disable Aniso filtering if base_level = last_level\". PAL sets it only from a driver setting. A tuning of when the card's own anisotropic filter runs"),
];

/// The hint fields that are nonzero in `s`, as the names `decode_for` counts. Pure.
pub(in crate::gpu::native_pass) fn hint_rules(s: [u32; 4]) -> impl Iterator<Item = &'static str> {
    HINTS.iter().filter(move |h| s[h.0] & h.1 != 0).map(|h| h.3)
}

/// The border colour type of the S# (word 3 bits 31:30): 3 reads the border colour table through `border_color_ptr`.
fn border_type(s: [u32; 4]) -> u32 {
    field(s[3], 30, 2)
}

/// The S# `lod_bias_sec` field (word 2 bits 19:14), s2.4 signed fixed point (RDNA2 ISA Table 46: "bias added to computed LOD, scaled by
/// T#.perf_modulation. s2.4"), in sixteenths. Pure.
pub(in crate::gpu) fn lod_bias_sec_raw(s: [u32; 4]) -> i32 {
    ((field(s[2], 14, 6) << 26) as i32) >> 26
}

/// The S# `force_degamma` field (word 0 bit 20, RDNA2 ISA Table 46: "force format to srgb if data_format allows"; Mesa `gfx10-rsrc.json`
/// SQ_IMG_SAMP_WORD0 FORCE_DEGAMMA, bit 20). Pure.
pub(in crate::gpu) fn force_degamma(s: [u32; 4]) -> bool {
    s[0] & (1 << 20) != 0
}

/// Whether the decode of the S# reads what a caller proves of its uses (`SampleUses`): a z filter that is not the xy request (the count
/// names inert or as_xy by `non_volume`), a secondary LOD bias (scaled by `perf_mod`) or `force_degamma` (the views of its images,
/// `degamma_view`). A caller that makes the sampler before it knows its images may do so for every other S#. Pure.
pub(in crate::gpu) fn reads_uses(s: [u32; 4]) -> bool {
    (field(s[2], 24, 2) != 0 && !z_filter_is_xy_request(s)) || lod_bias_sec_raw(s) != 0 || force_degamma(s)
}

/// The T# `perf_mod` a sampler of this S# is scaled by for one image: `Some(perf_mod)` when the S# has a secondary LOD bias and the image's
/// T# is known, else None (no bias: the memo key has no perf_mod, so a sampler without the field stays one entry; or a T# the device reads).
/// One image is one use: a bound sampler that is held per image (`rdna::translate::sampler_pairs`) takes the perf_mod of its own image, so
/// one S# used with images of different perf_mod is one sampler object for each. Pure.
pub(in crate::gpu) fn perf_mod_of_use(s: [u32; 4], t: Option<&[u32; 8]>) -> Option<u8> {
    if lod_bias_sec_raw(s) == 0 {
        return None;
    }
    t.map(t_perf_mod)
}

/// The T# `perf_mod` (word 5 bits 22:20; RDNA2 ISA T# table: "perf mod ... scales sampler's perf Z, perf mip, aniso-bias, lod-bias-sec";
/// PAL `gfx10_sq_ko_reg.h` `sq_img_rsrc_t.perf_mod`, 3 bits). 0 to 7.
pub(in crate::gpu) fn t_perf_mod(t: &[u32; 8]) -> u8 {
    field(t[5], 20, 3) as u8
}

/// The perf_mod every T# of a sampler's uses has, or None: no use is known, a use is a T# the device reads (unknown), or two uses
/// differ (one sampler object cannot scale its secondary bias two ways in a fixed layout). Only needed when `lod_bias_sec_raw` is not 0,
/// so callers ask for it then and leave `SampleUses::perf_mod` None otherwise. Pure.
pub(in crate::gpu) fn common_perf_mod<'a>(uses: impl IntoIterator<Item = Option<&'a [u32; 8]>>) -> Option<u8> {
    let mut found: Option<u8> = None;
    for t in uses {
        let k = t_perf_mod(t?);
        if found.is_some_and(|f| f != k) {
            return None;
        }
        found = Some(k);
    }
    found
}

/// The secondary LOD bias, in 1/256 LOD, that a sampler with this `lod_bias_sec` adds when its images have `perf_mod` k: the field
/// (s2.4, sixteenths of a LOD) times k/7, rounded to the nearest 1/256. The ISA says only "scaled by T#.perf_modulation": no primary
/// source gives the scale of a perf_mod value. Owner G391 (best evidence, no console): the 3-bit field is taken as the fraction k/7 of
/// the full secondary bias, so 0 adds nothing and 7 (the value of the game's own render-target T#s) adds all of it; every use is
/// counted by name (`RULE_LOD_BIAS_SEC_FOLDED`). Pure; the integer arithmetic keeps the result exact for every field and k.
pub(in crate::gpu) fn lod_bias_sec_scaled(raw: i32, perf_mod: u8) -> i32 {
    let num = raw * 16 * i32::from(perf_mod.min(7));
    // Round half away from zero.
    (num * 2 + num.signum() * 7) / 14
}

/// The label of the two fields the card's own filter decides (owner G354: "no exact PC form, the card's filter decides").
pub(in crate::gpu::native_pass) const PC_FILTER_LABEL: &str = "no exact PC form, the card's filter decides";

/// The two fields the card's own filter decides (owner G354, desc-0092 and desc-0096). The game sets them, but each is how
/// the hardware filters, not what the game asks for. The label is [`PC_FILTER_LABEL`]: Vulkan has no sampler state for either, so
/// the card's own Vulkan sampler does it the PC way and there is no per-sample imitation. `decode` reads them, names them
/// here with the source, and ignores their values: they have no effect on the create info. Both are counted by name and by
/// value in every replay (`census_note`, the `sampler fields` line of `replay_cli`). (word, mask, field, source text).
///
/// The seven hint fields (`HINTS`) are the card's own filter as well, counted by name when nonzero. `lod_bias_sec` is not a hint: the
/// RDNA2 ISA says it is a bias added to the LOD, so it folds into `mipLodBias` where the T# perf_mod is known (`lod_bias_sec_scaled`).
/// `trunc_coord` also covers the old array-layer and gather caveat: all three are the same coordinate-rounding step.
pub(in crate::gpu::native_pass) const PC_FILTER: [(usize, u32, &str, &str); 2] = [
    (0, 1 << 27, "trunc_coord",
        "RDNA2 ISA Table 46 (bit 27): \"selects texel coordinate rounding or truncation\". PAL palDevice.h SamplerInfo: truncate the          mantissa instead of rounding to nearest even in the float to fixed coordinate step. The AMD Vulkan driver (xgl          ConvertSamplerCreateInfo) derives it from NEAREST/NEAREST and compare Never, so it is not an API field. Mesa sets it from          NEAREST/NEAREST or a kernel flag. A driver numeric choice"),
    (0, 0x7 << 16, "aniso_threshold",
        "RDNA2 ISA Table 46 (bits 18:16): \"threshold under which floor(aniso ratio) determines number of samples and step size\". PAL          palDevice.h SamplerInfo: tunes quality versus performance. A settings default in PAL, derived from the ratio in Mesa"),
];

/// The count, by field and value, of the distinct S# the decode has read, for the two `PC_FILTER` fields (owner G345: each is
/// counted by name in every census until closed, so nothing is silent). A struct so a test holds its own; the process keeps one.
#[derive(Default)]
pub(in crate::gpu::native_pass) struct FilterCensus {
    seen: std::collections::HashSet<[u32; 4]>,
    counts: BTreeMap<(&'static str, u32), u64>,
    /// The anisotropy and volume-filter rules that fired (`RULE_*`), by name, counted once per distinct S# and rule.
    rules: BTreeMap<&'static str, u64>,
    rules_seen: std::collections::HashSet<(&'static str, [u32; 4])>,
}

impl FilterCensus {
    /// Counts the S# once (the same four words again add nothing: the survey and the sampler creation both decode it).
    pub(in crate::gpu::native_pass) fn note(&mut self, s: [u32; 4]) {
        if self.seen.insert(s) {
            for &(word, mask, name, _) in &PC_FILTER {
                *self.counts.entry((name, (s[word] & mask) >> mask.trailing_zeros())).or_insert(0) += 1;
            }
        }
    }

    /// Counts the rules that fired for the S# (`rule_notes`), once per distinct S# and rule: a rule fires the same for the same words.
    pub(in crate::gpu::native_pass) fn note_rules(&mut self, s: [u32; 4], rules: &[&'static str]) {
        for &rule in rules {
            if self.rules_seen.insert((rule, s)) {
                *self.rules.entry(rule).or_insert(0) += 1;
            }
        }
    }

    /// `field value=count ...` for each field, the counts since the last call (the distinct S# stay noted), then the label, then
    /// `; rules name=count ...` for the anisotropy and volume-filter rules that fired since the last call.
    pub(in crate::gpu::native_pass) fn take_line(&mut self) -> String {
        let mut out = String::new();
        for &(_, _, name, _) in &PC_FILTER {
            out.push_str(name);
            for (&(_, v), n) in self.counts.iter().filter(|((f, _), _)| *f == name) {
                out.push_str(&format!(" {v}={n}"));
            }
            out.push_str("; ");
        }
        self.counts.clear();
        out.push_str(PC_FILTER_LABEL);
        if !self.rules.is_empty() {
            out.push_str("; rules");
            for (name, n) in &self.rules {
                out.push_str(&format!(" {name}={n}"));
            }
            self.rules.clear();
        }
        out
    }
}

static CENSUS: std::sync::Mutex<Option<FilterCensus>> = std::sync::Mutex::new(None);

/// Counts one S# the decode read. Cost: one lock and one set insert per decode, and a decode runs once per distinct sampler
/// (the draw path keeps the sampler it made for the words), never per draw or per frame. No allocation after the set has grown.
fn census_note(s: [u32; 4], rules: &[&'static str]) {
    if let Ok(mut c) = CENSUS.lock() {
        let c = c.get_or_insert_with(FilterCensus::default);
        c.note(s);
        c.note_rules(s, rules);
    }
}

/// The census line of the replay (`sampler fields` in `replay_cli`): per field, each value read and how many distinct S# carried it.
pub(in crate::gpu) fn take_census_line() -> String {
    CENSUS.lock().ok().map(|mut c| c.get_or_insert_with(FilterCensus::default).take_line()).unwrap_or_default()
}

/// What the S# says in the `PC_FILTER` fields, as (field, bits): read, never used.
pub(in crate::gpu::native_pass) fn pc_filter_fields(s: [u32; 4]) -> Vec<(&'static str, u32)> {
    PC_FILTER.iter().map(|&(word, mask, name, _)| (name, s[word] & mask)).collect()
}

/// What the caller proved about every instruction that samples with an S#. `decode` reads `non_volume` (the z filter count, `z_filter_rule`) and `perf_mod`; `plain_2d_only` guarded the coordinate rounding (`trunc_coord`), which is the card's own filter now
/// (`PC_FILTER`), and stays for the draw path's signatures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(in crate::gpu) struct SampleUses {
    /// Every use is a plain `image_sample*` (no gather, no get_lod) of a 2D (type 9) T# with MIMG dim 2D.
    pub plain_2d_only: bool,
    /// The T# DST_SEL (12 bits) of the image the S# is used with when its border colour is opaque black and that DST_SEL is not the
    /// identity: the sampler then carries the view's component mapping for its border colour (`VkSamplerBorderColorComponentMappingCreateInfoEXT`,
    /// `images.rs`) with the flag that the view's format is sRGB encoded; None when the border is not opaque black or the mapping is the identity (the sampler needs none).
    pub border_dst_sel: Option<(u16, bool)>,
    /// Every use of the S# (at least one) samples a view that is not a volume: the T# of each is resolved and its type is not 10
    /// (3D), and the instruction's MIMG dim is not 3D. False when any use is unproven (a T# the device reads, a use the stage could
    /// not place) or none is known. Only then does the Volume Filter (the S# z filter) have no axis to act on (`RULE_Z_FILTER_INERT`).
    pub non_volume: bool,
    /// The T# `perf_mod` every use of the S# has (`common_perf_mod`), set only when the S# `lod_bias_sec` is not 0 (it is what the decode
    /// reads it for, and a sampler without that field stays one memo entry whatever its images say). None: not needed, or not known.
    pub perf_mod: Option<u8>,
    /// Every image the S# is used with is viewed as the sRGB twin of its format (the caller made the views, `ImageUses::srgb_view`): the
    /// decode then takes `force_degamma` (word 0 bit 20) as that view and makes the sampler of the words with the bit clear. False for every
    /// caller that has no such views: the decode keeps its refusal of the bit (`rres_sampler_bits_unmapped:force_degamma`).
    pub degamma_view: bool,
}

/// Whether the z filter is the same request as the xy filters, so it maps exactly: PAL documents it as used for volume texture filtering,
/// and the AMD Vulkan driver never sets it, so it is the same request as Vulkan `LINEAR`/`NEAREST` (which filter the z axis of a 3D image
/// already). z 2 (linear) maps when both xy filters are linear-class (bit 0 set), z 1 (point) when both are point-class (bit 0 clear), aniso
/// classes (2, 3) included (their bit 0 gives the Vulkan filter). Every other nonzero value is a z filter apart from the xy request
/// (`z_filter_rule`).
fn z_filter_is_xy_request(s: [u32; 4]) -> bool {
    let (mag, min) = (field(s[2], 20, 2), field(s[2], 22, 2));
    match field(s[2], 24, 2) {
        2 => mag & 1 == 1 && min & 1 == 1,
        1 => mag & 1 == 0 && min & 1 == 0,
        _ => false,
    }
}

/// The rule a z filter that is not the xy request takes (`None` for z 0, the xy request, and nothing else: no value refuses). RDNA2 ISA
/// Table 46: "z filter ... Volume Filter: 0=none (use XY min/mag filter), 1=point, 2=linear" and the field "defines range of z fractions
/// that snap to nearest z layer z_filter=Linear": a filter along z, which a view without a z axis does not have. z 1 or 2 on a sampler
/// whose every use is such a view (`SampleUses::non_volume`) is inert (`RULE_Z_FILTER_INERT`). Anything else (a volume, an unproven use,
/// or the value 3, which the ISA does not define) takes the xy filters for all three axes (`RULE_Z_FILTER_AS_XY`, owner G391). The
/// sampler is the same in both: only the count differs. Cost: a few integer reads, once per distinct sampler.
fn z_filter_rule(s: [u32; 4], uses: SampleUses) -> Option<&'static str> {
    let z = field(s[2], 24, 2);
    if z == 0 || z_filter_is_xy_request(s) {
        None
    } else if uses.non_volume && matches!(z, 1 | 2) {
        Some(RULE_Z_FILTER_INERT)
    } else {
        Some(RULE_Z_FILTER_AS_XY)
    }
}

/// S# word 2 bit 30, `blend_zero_prt` (PAL `gfx10_sq_ko_reg.h`: `sq_img_samp_t` `blend_prt`, `SqImgSampTWord2BlendPrtShift = 30`,
/// set by `gfx9Device.cpp` `CreateSamplerSrds` from `pInfo->flags.prtBlendZeroMode`). RDNA 2 ISA, sampler word 2: "blend_zero_prt:
/// For PRT fetches, zero out texel if not resident". It affects fetches of partially resident textures only, so the decode takes it
/// whatever its value (a Vulkan sampler has no such state: a non-resident span of an image gives the device's value,
/// `prt_nonresident_device_value`, whatever the bit says; where the bit is set on a format whose zero bytes are not the zero texel the census
/// keeps the difference visible, `:blend_zero_prt`, `ImageUses::prt_proven`; owner G391). Mesa's GFX9 table
/// (`gfx9.json` `SQ_IMG_SAMP_WORD2`) has the field at bit 29 for GFX9 only; the RDNA 2 position is PAL's.
pub(in crate::gpu) fn blend_zero_prt(s: [u32; 4]) -> bool {
    s[2] & (1 << 30) != 0
}

/// One nonzero field the decode does not read: the word it is in, the register field name, and the field's own bits
/// (the word masked to the field, not shifted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct UnreadField {
    pub word: usize,
    pub name: &'static str,
    pub bits: u32,
}

/// Names every nonzero field of a 4-word S# that the decode refuses, in the order `decode` checks them: the unread
/// fields in word order then field order,
/// then `max_aniso_ratio` (word 0, the ratio bits) when the ratio is above 4. Pure: it reads only the game's
/// words. `decode` refuses on the first of these; this lists all of them, so a capture of real S# words says which
/// fields to decode next.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn unread_fields(s: [u32; 4]) -> Vec<UnreadField> {
    let mut out = Vec::new();
    for (word, (value, table)) in s.iter().zip(UNMAPPED.iter()).enumerate() {
        for &(mask, name) in *table {
            if value & mask != 0 {
                out.push(UnreadField { word, name, bits: value & mask });
            }
        }
    }
    // The ratio refuses by the words alone only when it is above 4 (the ISA defines 0 to 4). Every other ratio maps under
    // `aniso_rule`. (`lod_bias_sec` refuses by the uses, not the words, so it is not listed.)
    let ratio = field(s[0], 9, 3);
    if ratio > 4 {
        out.push(UnreadField { word: 0, name: "max_aniso_ratio", bits: s[0] & (0x7 << 9) });
    }
    out
}

/// The anisotropy of a ratio and the rules that fired: (`maxAnisotropy` or 0 for off, the rules). Pure, from the words and the device
/// report; never refuses (the ratio above 4 is refused before). Ratio r in 1..=4 asks 2^r. With an aniso-class min filter (2 or 3)
/// anisotropy is on (min only: `RULE_ANISO_MIN_ONLY`; the mag filter keeps its own class); with no aniso-class min filter the ratio
/// is inert (`RULE_ANISO_RATIO_INERT`, or `RULE_ANISO_MAG_ONLY_INERT` when the mag filter is aniso-class). On, the device decides: no
/// `samplerAnisotropy` is the plain filter (`RULE_ANISO_UNAVAILABLE`), a request above `maxSamplerAnisotropy` is the limit
/// (`RULE_ANISO_DEVICE_MAX`; a limit below 2 is the plain filter, counted the same). Ratio 0 is 1:1: off, no rule.
fn aniso_rule(s: [u32; 4], caps: SamplerCaps) -> (u8, [Option<&'static str>; 2]) {
    let ratio = field(s[0], 9, 3);
    let (mag_class, min_class) = (field(s[2], 20, 2) >= 2, field(s[2], 22, 2) >= 2);
    if ratio == 0 || ratio > 4 {
        return (0, [None, None]);
    }
    if !min_class {
        return (0, [Some(if mag_class { RULE_ANISO_MAG_ONLY_INERT } else { RULE_ANISO_RATIO_INERT }), None]);
    }
    let first = (!mag_class).then_some(RULE_ANISO_MIN_ONLY);
    if !caps.anisotropy {
        return (0, [first, Some(RULE_ANISO_UNAVAILABLE)]);
    }
    let want = 1u8 << ratio;
    // `as u8` saturates (a made-up limit of NaN is 0, of 1000.0 is 255), the min with `want` bounds it to 2..=16 or the limit.
    let limit = caps.max_anisotropy as u8;
    if limit < 2 {
        (0, [first, Some(RULE_ANISO_DEVICE_MAX)])
    } else if want > limit {
        (limit, [first, Some(RULE_ANISO_DEVICE_MAX)])
    } else {
        (want, [first, None])
    }
}

/// The rules that fire for these words under this device and these uses, in the order of the decode (anisotropy, z filter, hint fields,
/// border pointer, secondary LOD bias).
/// Pure; `decode_for` counts them, tests read them.
pub(in crate::gpu::native_pass) fn rule_notes(s: [u32; 4], caps: SamplerCaps, uses: SampleUses) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = aniso_rule(s, caps).1.into_iter().flatten().collect();
    out.extend(z_filter_rule(s, uses));
    out.extend(hint_rules(s));
    if border_type(s) != 3 && field(s[3], 0, 12) != 0 {
        out.push(RULE_BORDER_PTR_UNUSED);
    }
    if lod_bias_sec_raw(s) != 0 && uses.perf_mod.is_some() {
        out.push(RULE_LOD_BIAS_SEC_FOLDED);
    }
    if force_degamma(s) && uses.degamma_view {
        out.push(RULE_FORCE_DEGAMMA_SRGB_VIEW);
    }
    out
}

fn field(v: u32, lo: u32, n: u32) -> u32 {
    (v >> lo) & ((1 << n) - 1)
}


use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::seal_range;
use rdna::seal::{Evaluation, EvaluationPolicy};

/// The pure S# decode: the 4 words, the recipe's compare flag and the device's three limits in; a spec or a named
/// refusal out. Checks run in this order: unmapped bits (word order), address modes (u, v, w), border type, mip filter,
/// anisotropy (a ratio above 4; every other ratio maps under `aniso_rule`), lod bias, lod range. The `PC_FILTER` fields are not
/// checked: the card's own filter decides them.
///
/// native: not yet checked.
pub(in crate::gpu) fn decode(s: [u32; 4], compare: bool, caps: SamplerCaps) -> Result<SamplerSpec, SamplerRefusal> {
    decode_for(s, compare, caps, SampleUses::default())
}

/// `uses` is read for the z filter count (`z_filter_rule`) and for the perf_mod `lod_bias_sec` is scaled by: see `SampleUses`.

#[inline(always)]
fn decide_sampler_clamp<P: EvaluationPolicy>(input: (u32, bool), evaluation: &mut Evaluation<'_, P>) -> Option<Addr> {
    match address_mode(input.0, input.1) {
        value @ Some(_) => rdna::decide!(P, evaluation, "descriptor.ssharp.clamp.mapped", value),
        None => rdna::decide!(P, evaluation, "descriptor.ssharp.clamp.refused", None),
    }
}

#[inline(always)]
fn check_sampler_clamp<P: EvaluationPolicy>(input: (u32, bool), evaluation: &mut Evaluation<'_, P>) -> Option<Addr> {
    let result = decide_sampler_clamp(input, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.ssharp.clamp.use", result)
}

#[inline(always)]
fn decide_sampler_border<P: EvaluationPolicy>(input: u32, evaluation: &mut Evaluation<'_, P>) -> Option<Border> {
    match border_mode(input) {
        value @ Some(_) => rdna::decide!(P, evaluation, "descriptor.ssharp.border.mapped", value),
        None => rdna::decide!(P, evaluation, "descriptor.ssharp.border.refused", None),
    }
}

#[inline(always)]
fn check_sampler_border<P: EvaluationPolicy>(input: u32, evaluation: &mut Evaluation<'_, P>) -> Option<Border> {
    let result = decide_sampler_border(input, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.ssharp.border.use", result)
}

#[inline(always)]
fn decide_sampler_mip<P: EvaluationPolicy>(input: u32, evaluation: &mut Evaluation<'_, P>) -> Option<Mip> {
    match mip_mode(input) {
        value @ Some(_) => rdna::decide!(P, evaluation, "descriptor.ssharp.mip.mapped", value),
        None => rdna::decide!(P, evaluation, "descriptor.ssharp.mip.refused", None),
    }
}

#[inline(always)]
fn check_sampler_mip<P: EvaluationPolicy>(input: u32, evaluation: &mut Evaluation<'_, P>) -> Option<Mip> {
    let result = decide_sampler_mip(input, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.ssharp.mip.use", result)
}

#[inline(always)]
fn decide_sampler_ratio<P: EvaluationPolicy>(input: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    match ratio_valid(input) {
        true => rdna::decide!(P, evaluation, "descriptor.ssharp.anisotropy.valid", true),
        false => rdna::decide!(P, evaluation, "descriptor.ssharp.anisotropy.invalid", false),
    }
}

#[inline(always)]
fn check_sampler_ratio<P: EvaluationPolicy>(input: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_sampler_ratio(input, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.ssharp.anisotropy.use", result)
}

#[inline(always)]
fn decide_sampler_bits<P: EvaluationPolicy>(input: (bool, &str, bool, bool), evaluation: &mut Evaluation<'_, P>) -> bool {
    match sampler_flag_allowed(input.0, input.1, input.2, input.3) {
        true => rdna::decide!(P, evaluation, "descriptor.ssharp.unmapped_bits.valid", true),
        false => rdna::decide!(P, evaluation, "descriptor.ssharp.unmapped_bits.invalid", false),
    }
}

#[inline(always)]
fn check_sampler_bits<P: EvaluationPolicy>(input: (bool, &str, bool, bool), evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_sampler_bits(input, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.ssharp.unmapped_bits.use", result)
}

#[inline(always)]
fn decide_sampler_bias<P: EvaluationPolicy>(input: (i32, f32), evaluation: &mut Evaluation<'_, P>) -> bool {
    match !bias_exceeds_offer(input.0, input.1) {
        true => rdna::decide!(P, evaluation, "descriptor.ssharp.lod_bias.valid", true),
        false => rdna::decide!(P, evaluation, "descriptor.ssharp.lod_bias.invalid", false),
    }
}

#[inline(always)]
fn check_sampler_bias<P: EvaluationPolicy>(input: (i32, f32), evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_sampler_bias(input, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.ssharp.lod_bias.use", result)
}

#[inline(always)]
fn decide_sampler_lod<P: EvaluationPolicy>(input: (Mip, u32, u32), evaluation: &mut Evaluation<'_, P>) -> bool {
    match lod_order_valid(input.0, input.1, input.2) {
        true => rdna::decide!(P, evaluation, "descriptor.ssharp.lod_range.valid", true),
        false => rdna::decide!(P, evaluation, "descriptor.ssharp.lod_range.invalid", false),
    }
}

#[inline(always)]
fn check_sampler_lod<P: EvaluationPolicy>(input: (Mip, u32, u32), evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_sampler_lod(input, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.ssharp.lod_range.use", result)
}

#[inline(always)]
fn decide_sampler_offer<P: EvaluationPolicy>(input: ([u32; 4], SamplerCaps), evaluation: &mut Evaluation<'_, P>) -> u8 {
    match aniso_rule(input.0, input.1).0 {
        value @ 1..=u8::MAX => rdna::decide!(P, evaluation, "descriptor.ssharp.anisotropy_offer.enabled", value),
        0 => rdna::decide!(P, evaluation, "descriptor.ssharp.anisotropy_offer.plain", 0),
    }
}

#[inline(always)]
fn check_sampler_offer<P: EvaluationPolicy>(input: ([u32; 4], SamplerCaps), evaluation: &mut Evaluation<'_, P>) -> u8 {
    let result = decide_sampler_offer(input, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.ssharp.anisotropy_offer.use", result)
}
#[inline(always)]
fn decide_sampler_pair<P: EvaluationPolicy>(
    (secondary, perf_mod): (i32, Option<u8>), evaluation: &mut Evaluation<'_, P>,
) -> Option<i32> {
    match secondary_bias(secondary, perf_mod) {
        value @ Some(_) => rdna::decide!(P, evaluation, "descriptor.ssharp.pair.proved", value),
        None => rdna::decide!(P, evaluation, "descriptor.ssharp.pair.unproved", None),
    }
}

#[inline(always)]
fn check_sampler_pair<P: EvaluationPolicy>(
    operand: (i32, Option<u8>), evaluation: &mut Evaluation<'_, P>,
) -> Option<i32> {
    let bias = decide_sampler_pair(operand, evaluation);
    rdna::consume_decision!(P, evaluation, "descriptor.ssharp.pair.use", bias)
}

pub(in crate::gpu) fn decode_for(s: [u32; 4], compare: bool, caps: SamplerCaps, uses: SampleUses) -> Result<SamplerSpec, SamplerRefusal> {
    decode_for_with(s, compare, caps, uses, ())
}

pub(in crate::gpu) fn decode_for_with(
    s: [u32; 4], compare: bool, caps: SamplerCaps, uses: SampleUses, watch: impl Watch,
) -> Result<SamplerSpec, SamplerRefusal> {
    census_note(s, &rule_notes(s, caps, uses));
    for (index, (word, table)) in s.iter().zip(UNMAPPED.iter()).enumerate() {
        for &(mask, name) in *table {
            if !seal_range!(watch, "descriptor.ssharp.unmapped_bits", 32 * index + mask.trailing_zeros() as usize, (word & mask != 0, name, caps.non_seamless, uses.degamma_view), check_sampler_bits) {
                return refuse(BITS_UNMAPPED, name);
            }
        }
    }
    let addr = |lo: u32, axis: &'static str| -> Result<Addr, SamplerRefusal> {
        let mode = seal_range!(watch, "descriptor.ssharp.clamp", (lo / 3) as usize, (field(s[0], lo, 3), caps.mirror_once), check_sampler_clamp);
        #[cfg(test)]
        descriptor_branch!(SamplerAddress, mode.is_some());
        mode.ok_or(SamplerRefusal { name: ADDR_MODE, field: axis })
    };
    let addr = [addr(0, "clamp_x")?, addr(3, "clamp_y")?, addr(6, "clamp_z")?];
    let border = seal_range!(watch, "descriptor.ssharp.border", 0, border_type(s), check_sampler_border);
    #[cfg(test)]
    descriptor_branch!(SamplerBorder, border.is_some());
    let Some(border) = border else { return refuse(BORDER_TABLE, "border_color_type") };
    let mip = seal_range!(watch, "descriptor.ssharp.mip", 0, field(s[2], 26, 2), check_sampler_mip);
    #[cfg(test)]
    descriptor_branch!(SamplerMip, mip.is_some());
    let Some(mip) = mip else { return refuse(BITS_UNMAPPED, "mip_filter") };
    let (mag, min) = (field(s[2], 20, 2), field(s[2], 22, 2));
    let ratio = field(s[0], 9, 3);
    if !seal_range!(watch, "descriptor.ssharp.anisotropy", 0, ratio, check_sampler_ratio) {
        return refuse(BITS_UNMAPPED, "max_aniso_ratio");
    }
    // Ratio 0 is 1:1 (anisotropy off). A ratio 1..4 is `aniso_rule`: it never refuses (a named, counted rule).
    let aniso = seal_range!(watch, "descriptor.ssharp.anisotropy_offer", 0, (s, caps), check_sampler_offer);
    #[cfg(test)]
    if ratio > 0 { descriptor_branch!(SamplerAnisoOffer, aniso != 0); }
    // The secondary bias: scaled by the perf_mod of the T#s the sampler is used with, which must be known (`SampleUses::perf_mod`).
    let sec = lod_bias_sec_raw(s);
    let sec_bias = seal_range!(watch, "descriptor.ssharp.pair", 0, (sec, uses.perf_mod), check_sampler_pair);
    #[cfg(test)]
    descriptor_branch!(SamplerPair, sec_bias.is_some());
    let Some(sec_bias) = sec_bias else {
        return refuse(BITS_UNMAPPED, "lod_bias_sec");
    };
    let lod_bias = primary_bias(s[2]) + sec_bias;
    if !descriptor_branch!(SamplerBias, seal_range!(watch, "descriptor.ssharp.lod_bias", 0, (lod_bias, caps.max_lod_bias), check_sampler_bias)) {
        return refuse(BITS_UNMAPPED, "lod_bias");
    }
    let (min_lod, max_lod) = (field(s[1], 0, 12), field(s[1], 12, 12));
    if !descriptor_branch!(SamplerLod, seal_range!(watch, "descriptor.ssharp.lod_range", 0, (mip, min_lod, max_lod), check_sampler_lod)) {
        return refuse(BITS_UNMAPPED, "max_lod_below_min");
    }
    Ok(SamplerSpec {
        addr, mag_linear: mag & 1 != 0, min_linear: min & 1 != 0, mip, aniso, lod_bias, min_lod, max_lod, border,
        compare, compare_func: field(s[0], 12, 3) as u8, non_seamless_cube: caps.non_seamless && field(s[0], 28, 1) == 1,
    })
}

#[inline]
fn sampler_flag_allowed(set: bool, name: &str, non_seamless: bool, degamma_view: bool) -> bool {
    descriptor_branch!(SamplerBits, permits_flag(name, non_seamless, degamma_view) || !set)
}

fn permits_flag(name: &str, non_seamless: bool, degamma_view: bool) -> bool {
    (name == "disable_cube_wrap" && non_seamless) || (name == "force_degamma" && degamma_view)
}

#[cfg(test)]
pub(in crate::gpu) fn witness_unmapped_flags() {
    for cube in [false, true] {
        for degamma in [false, true] {
            let caps = SamplerCaps { non_seamless: cube, mirror_once: true,
                anisotropy: true, max_lod_bias: 16.0, max_anisotropy: 16.0 };
            let uses = SampleUses { degamma_view: degamma, ..Default::default() };
            for (index, fields) in UNMAPPED.into_iter().enumerate() {
                for &(mask, name) in fields {
                    // Table 46 fields have contiguous masks. The reserved
                    // word-3 range is a zero/nonzero test because no value
                    // of any reserved bit is accepted. Exercise its zero
                    // case, each set bit and the maximum encoding.
                    let values: Vec<u32> = if name == "s3_reserved" {
                        std::iter::once(0)
                            .chain((0..32).map(|shift| 1 << shift).filter(|bit| mask & bit != 0))
                            .chain(std::iter::once(mask)).collect()
                    } else {
                        let shift = mask.trailing_zeros();
                        (0..=mask >> shift).map(|value| value << shift).collect()
                    };
                    for value in values {
                        let mut raw = [0; 4];
                        raw[index] = value;
                        let allowed = value == 0 || match name {
                            "force_degamma" => degamma,
                            "disable_cube_wrap" => cube,
                            _ => false,
                        };
                        let result = decode_for(raw, false, caps, uses);
                        assert_eq!(result.is_ok(), allowed, "{name} {value:#x}");
                        if let Err(error) = result {
                            assert_eq!((error.name, error.field), (BITS_UNMAPPED, name));
                        }
                    }
                }
            }
        }
    }
}

fn address_mode(value: u32, mirror_once: bool) -> Option<Addr> {
    match value {
        0 => Some(Addr::Repeat),
        1 => Some(Addr::Mirror),
        2 => Some(Addr::ClampEdge),
        3 if mirror_once => Some(Addr::MirrorOnce),
        6 => Some(Addr::ClampBorder),
        _ => None,
    }
}

fn border_mode(value: u32) -> Option<Border> {
    match value {
        0 => Some(Border::TransparentBlack),
        1 => Some(Border::OpaqueBlack),
        2 => Some(Border::OpaqueWhite),
        _ => None,
    }
}

fn mip_mode(value: u32) -> Option<Mip> {
    match value {
        0 => Some(Mip::None),
        1 => Some(Mip::Point),
        2 => Some(Mip::Linear),
        _ => None,
    }
}

fn ratio_valid(ratio: u32) -> bool { descriptor_branch!(SamplerRatio, ratio <= 4) }

fn secondary_bias(sec: i32, perf_mod: Option<u8>) -> Option<i32> {
    if sec == 0 { Some(0) } else { perf_mod.map(|k| lod_bias_sec_scaled(sec, k)) }
}

fn primary_bias(word: u32) -> i32 { ((field(word, 0, 14) << 18) as i32) >> 18 }

fn bias_exceeds_offer(bias: i32, offer: f32) -> bool { (bias as f32 / 256.0).abs() > offer }

fn lod_order_valid(mip: Mip, min: u32, max: u32) -> bool { mip == Mip::None || max >= min }

pub(in crate::gpu) fn observe_native_fields(
    words: [Option<u32>; 4], uses: Option<SampleUses>,
    watch: impl crate::gpu::native_frame::issue::allwhy::what_if::wifrange::Watch,
) {
    observe_native_fields_with_caps(words, uses, crate::gpu::vk::try_ctx().map(native_caps), watch);
}

pub(in crate::gpu) fn native_caps(c: &crate::gpu::vk::Ctx) -> SamplerCaps {
    SamplerCaps {
        mirror_once: crate::gpu::vk::mirror_clamp(),
        max_lod_bias: c.limits.max_sampler_lod_bias,
        max_anisotropy: c.limits.max_sampler_anisotropy,
        anisotropy: crate::gpu::vk::sampler_anisotropy(),
        non_seamless: crate::gpu::vk::non_seamless_cube(),
    }
}

pub(in crate::gpu) fn observe_native_fields_with_caps(
    words: [Option<u32>; 4], uses: Option<SampleUses>, caps: Option<SamplerCaps>,
    watch: impl crate::gpu::native_frame::issue::allwhy::what_if::wifrange::Watch,
) {
    use crate::gpu::native_frame::issue::allwhy::what_if::{DescriptorDomain as D, Outcome as O, wifrange::RangeRule as R};
    // RDNA2 ISA Table 46: CLAMP_X/Y/Z are 3 bits, MAX_ANISO_RATIO is 3,
    // MIP_FILTER and BORDER_COLOR_TYPE are 2. Vary only the read field.
    fn encodings(value: Option<u32>, n: u8, accepts: impl Fn(u32) -> bool) -> O {
        value.map_or_else(|| O::Finite { encodings: n, pass_bits: (0..u32::from(n)).filter(|&v| accepts(v)).fold(0, |bits, v| bits | (1 << v)) },
            |v| O::Exact(accepts(v)))
    }
    for axis in 0..3 {
        let clamp = words[0].map(|w| field(w, 3 * axis, 3));
        let outcome = match caps {
            Some(caps) => encodings(clamp, 8, |v| address_mode(v, caps.mirror_once).is_some()),
            None => match clamp {
                Some(v) if v != 3 => O::Exact(address_mode(v, false).is_some()),
                _ => O::Unresolved("sampler_mirror_clamp_offer_unobserved"),
            },
        };
        watch.predicate("rres_sampler::address_mode").record(R::SamplerAddress, axis as u8, outcome, clamp.map(u64::from), Some(ADDR_MODE));
    }
    let ratio = words[0].map(|w| field(w, 9, 3));
    let mip = words[2].map(|w| field(w, 26, 2));
    let border = words[3].map(|w| field(w, 30, 2));
    watch.predicate("rres_sampler::ratio_valid").record(R::SamplerRatio, 0, encodings(ratio, 8, ratio_valid), ratio.map(u64::from), Some(BITS_UNMAPPED));
    watch.predicate("rres_sampler::mip_mode").record(R::SamplerMip, 0, encodings(mip, 4, |v| mip_mode(v).is_some()), mip.map(u64::from), Some(BITS_UNMAPPED));
    watch.predicate("rres_sampler::border_mode").record(R::SamplerBorder, 0, encodings(border, 4, |v| border_mode(v).is_some()), border.map(u64::from), Some(BORDER_TABLE));
    for (word, entries) in words.into_iter().zip(UNMAPPED) {
        for &(mask, name) in entries {
            let non_seamless = caps.map(|caps| caps.non_seamless);
            let degamma = uses.map(|u| u.degamma_view);
            let outcome = if word.is_some_and(|word| word & mask == 0) {
                O::Exact(true)
            } else if (name == "disable_cube_wrap" && non_seamless.is_none()) || (name == "force_degamma" && degamma.is_none()) {
                O::Unresolved("sampler_flag_applicability_unproved")
            } else if sampler_flag_allowed(true, name, non_seamless.unwrap_or(false), degamma.unwrap_or(false)) {
                O::NotApplicable("sampler_flag_has_native_equivalent")
            } else {
                word.map_or(O::MaskEqual { mask, expected: 0 }, |_| O::Exact(false))
            };
            watch.predicate("rres_sampler::sampler_flag_allowed").record(R::SamplerBits, 0, outcome, word.map(|w| u64::from(w & mask)), Some(BITS_UNMAPPED));
        }
    }
    // VUID-VkSamplerCreateInfo-mipLodBias-01069: the absolute value of
    // mipLodBias "must be less than or equal to" maxSamplerLodBias.
    // Table 46: the primary and secondary biases are signed 14- and 6-bit
    // fields. The T# PERF_MOD from Table 45 takes eight values.
    match (words[2], caps) {
        (Some(word), Some(caps)) => {
            let sec = ((field(word, 14, 6) << 26) as i32) >> 26;
            let perf_mod = uses.and_then(|u| u.perf_mod);
            let extra = secondary_bias(sec, perf_mod);
            if let Some(extra) = extra {
                watch.predicate("rres_sampler::bias_exceeds_offer").exact(R::SamplerBias, !bias_exceeds_offer(primary_bias(word) + extra, caps.max_lod_bias), Some(u64::from(word & 0xfffff)));
            } else {
                let pass_bits = (0..8).filter(|&perf_mod| {
                    !bias_exceeds_offer(primary_bias(word) + lod_bias_sec_scaled(sec, perf_mod), caps.max_lod_bias)
                }).fold(0, |mask, perf_mod| mask | (1 << perf_mod));
                watch.predicate("rres_sampler::bias_exceeds_offer").record(R::SamplerBias, 1, O::Finite { encodings: 8, pass_bits }, Some(u64::from(word & 0xfffff)),
                    Some("sampler_secondary_bias_over_texture_perf_mod"));
            }
        }
        (None, Some(caps)) => {
            let perf_mod = uses.and_then(|u| u.perf_mod);
            let min = -8192 + lod_bias_sec_scaled(-32, perf_mod.unwrap_or(7));
            let limit = caps.max_lod_bias;
            // The scaling is monotonic. The negative extreme has at least
            // the positive extreme's magnitude. Bias zero always passes.
            let outcome = if !bias_exceeds_offer(min, limit) {
                O::Finite { encodings: 1, pass_bits: 1 }
            } else {
                O::DescriptorDomain(D::SamplerBias { perf_mod, limit_256: (limit * 256.0) as u32 })
            };
            watch.predicate("rres_sampler::bias_exceeds_offer").record(R::SamplerBias, 2, outcome, Some((limit * 256.0) as u64), Some("sampler_mip_lod_bias_device_limit"));
            if let Some(perf_mod) = perf_mod {
                watch.predicate("rres_sampler::secondary_bias").assumed(R::SamplerPair, 1, true, "sampler_secondary_bias_nonzero", Some(u64::from(perf_mod)), None);
            }
        }
        (_, None) => watch.unknown(R::SamplerBias, "sampler_bias_device_offer_unproved"),
    }
    let lod = match (words[1], mip) {
        (_, Some(0)) => O::NotApplicable("mip_filter_none"),
        (Some(word), Some(mip)) => mip_mode(mip).map_or(O::NotApplicable("mip_filter_reserved"), |m| O::Exact(lod_order_valid(m, field(word, 0, 12), field(word, 12, 12)))),
        (Some(word), None) => encodings(None, 4, |v| mip_mode(v).is_some_and(|mode| {
            lod_order_valid(mode, field(word, 0, 12), field(word, 12, 12))
        })),
        (None, Some(3)) => O::NotApplicable("mip_filter_reserved"),
        (None, _) => O::DescriptorDomain(D::SamplerLod { mip }),
    };
    watch.predicate("rres_sampler::lod_order_valid").record(R::SamplerLod, 0, lod, words[1].map(u64::from), Some(BITS_UNMAPPED));
    match (ratio, words[0], words[2], caps) {
        (Some(0), _, _, _) => watch.predicate("rres_sampler::aniso_rule").record(R::SamplerAnisoOffer, 0, O::NotApplicable("sampler_anisotropy_disabled"), None, None),
        (Some(ratio), _, _, _) if !ratio_valid(ratio) =>
            watch.predicate("rres_sampler::aniso_rule").record(R::SamplerAnisoOffer, 0, O::NotApplicable("sampler_ratio_reserved"), None, None),
        (Some(_), Some(w0), Some(w2), Some(caps)) => {
            // VkSamplerCreateInfo-anisotropyEnable-01070 and
            // VkSamplerCreateInfo-anisotropyEnable-01071.
            let (effective, notes) = aniso_rule([w0, 0, w2, 0], caps);
            let route = notes[1].or(notes[0]).unwrap_or("sampler_anisotropy_offered");
            watch.predicate("rres_sampler::aniso_rule").record(R::SamplerAnisoOffer, 0, O::Selector { taken: effective != 0, route }, Some(u64::from(effective)), None);
        }
        (ratio, _, filter, Some(caps)) => {
            for r in ratio.map_or(1..5, |ratio| ratio..ratio + 1) {
                let accepts = |min_filter| aniso_rule([r << 9, 0, min_filter << 22, 0], caps).0 != 0;
                let outcome = encodings(filter.map(|word| field(word, 22, 2)), 4, accepts);
                watch.predicate("rres_sampler::aniso_rule").record(R::SamplerAnisoOffer, r as u8, outcome, Some(u64::from(r)), None);
            }
        }
        _ => watch.unknown(R::SamplerAnisoOffer, "sampler_anisotropy_device_offer_unproved"),
    }
    let sec = words[2].map(|word| lod_bias_sec_raw([0, 0, word, 0]));
    match (sec, uses.and_then(|u| u.perf_mod)) {
        (Some(0), _) => watch.predicate("rres_sampler::secondary_bias").record(R::SamplerPair, 0, O::NotApplicable("sampler_secondary_bias_disabled"), None, None),
        (Some(sec), Some(perf_mod)) => watch.predicate("rres_sampler::secondary_bias").exact(R::SamplerPair,
            secondary_bias(sec, Some(perf_mod)).is_some(), Some(u64::from(perf_mod))),
        (Some(sec), None) => {
            if uses.is_some() { watch.predicate("rres_sampler::secondary_bias").exact(R::SamplerPair, secondary_bias(sec, None).is_some(), None); }
            watch.predicate("rres_sampler::secondary_bias").assumed(R::SamplerPair, 0, true, "the_paired_texture_proves_perf_mod", None, None);
        }
        (None, perf_mod) => {
            // Pair applicability depends only on whether SECONDARY is 0.
            let classes = (0..2).filter(|&sec| secondary_bias(sec, perf_mod).is_some())
                .fold(0, |bits, sec| bits | (1 << sec));
            watch.predicate("rres_sampler::secondary_bias").record(R::SamplerPair, 0, O::Finite { encodings: 2, pass_bits: classes }, None,
                Some("secondary_bias_zero_bit0_nonzero_bit1_with_current_perf_mod_proof"));
            if perf_mod.is_none() {
                watch.under_proof("the_paired_texture_proves_perf_mod", || {
                    watch.predicate("rres_sampler::secondary_bias").record(R::SamplerPair, 0, O::Finite { encodings: 2, pass_bits: 0b11 }, None,
                        Some("secondary_bias_zero_bit0_nonzero_bit1"));
                });
            }
        }
    }
}

/// The LOD interval (1/256) the Vulkan sampler of `spec` clamps level selection to (`create_info`'s `minLod` and `maxLod`): the S#
/// `MIN_LOD` and `MAX_LOD`, or with mip filter none the `min + 0.25` recipe. One source for the sampler object and for the levels a
/// fetch through it can reach (`LevelReach::of_sampler`). Cost: two integer reads.
pub(in crate::gpu) fn lod_interval(spec: &SamplerSpec) -> (u32, u32) {
    (spec.min_lod, if spec.mip == Mip::None { spec.min_lod + 64 } else { spec.max_lod })
}

/// The Vulkan create info of a spec. A function of the spec alone: no PC anisotropy, no upscale bias, no compare
/// override. Mip filter none keeps the Vulkan `max_lod = min_lod + 0.25` recipe (the PC way, INFERRED).
///
/// native: not yet checked.
pub(in crate::gpu) fn create_info(spec: &SamplerSpec) -> vk::SamplerCreateInfo<'static> {
    let mode = |a: Addr| match a {
        Addr::Repeat => vk::SamplerAddressMode::REPEAT,
        Addr::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
        Addr::ClampEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        Addr::MirrorOnce => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        Addr::ClampBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    };
    let filter = |linear: bool| if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let (min_lod, max_lod) = lod_interval(spec);
    let (min_lod, max_lod) = (min_lod as f32 / 256.0, max_lod as f32 / 256.0);
    vk::SamplerCreateInfo::default()
        .flags(if spec.non_seamless_cube { vk::SamplerCreateFlags::from_raw(0x4) } else { vk::SamplerCreateFlags::empty() })
        .mag_filter(filter(spec.mag_linear))
        .min_filter(filter(spec.min_linear))
        .mipmap_mode(if spec.mip == Mip::Linear { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
        .address_mode_u(mode(spec.addr[0]))
        .address_mode_v(mode(spec.addr[1]))
        .address_mode_w(mode(spec.addr[2]))
        .mip_lod_bias(spec.lod_bias as f32 / 256.0)
        .anisotropy_enable(spec.aniso > 0)
        .max_anisotropy(f32::from(spec.aniso.max(1)))
        .compare_enable(spec.compare)
        .compare_op(match spec.compare_func {
            1 => vk::CompareOp::LESS,
            2 => vk::CompareOp::EQUAL,
            3 => vk::CompareOp::LESS_OR_EQUAL,
            4 => vk::CompareOp::GREATER,
            5 => vk::CompareOp::NOT_EQUAL,
            6 => vk::CompareOp::GREATER_OR_EQUAL,
            7 => vk::CompareOp::ALWAYS,
            _ => vk::CompareOp::NEVER,
        })
        .min_lod(min_lod)
        .max_lod(max_lod)
        .border_color(match spec.border {
            Border::TransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            Border::OpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            Border::OpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        })
        .unnormalized_coordinates(false)
}

/// The exact key of one engine sampler: the game's 4 words and the recipe's compare flag. Nothing else.
pub(in crate::gpu::native_pass) type SamplerKey = ([u32; 4], bool);

/// The keys the recipes' own constants give: a Sampler resource whose 4 words are all `Src::Const`. `load_sourced`
/// counts the sampler resources that have any other source (`User`, `Load`, ...): those are the owner's choice (list
/// file or worker), and the row prints their count.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ConstKeys {
    pub keys: Vec<SamplerKey>,
    pub load_sourced: usize,
}

/// Collects the constant sampler keys of some resources, sorted and without repeats.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn const_keys<'a>(resources: impl IntoIterator<Item = &'a LoweredResource>) -> ConstKeys {
    let mut set = BTreeSet::new();
    let mut load_sourced = 0;
    for resource in resources {
        let Kind::Sampler { compare } = resource.kind else { continue };
        let words = match &*resource.words {
            [Src::Const(a), Src::Const(b), Src::Const(c), Src::Const(d)] => Some([*a, *b, *c, *d]),
            _ => None,
        };
        match words {
            Some(words) => { set.insert((words, compare)); }
            None => load_sourced += 1,
        }
    }
    ConstKeys { keys: set.into_iter().collect(), load_sourced }
}

/// What `build` did: the keys it made, and each key it did not make with the name and the field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct BuildReport {
    pub created: usize,
    pub refused: Vec<(SamplerKey, SamplerRefusal)>,
    /// A key the decode accepted and the device refused to create. It stays out of the map, so it later counts as
    /// `rres_sampler_unlisted`.
    pub create_failed: Vec<(SamplerKey, String)>,
}

/// The frozen map. Built once; `get` never changes it, and takes no lock.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) struct SamplerStore {
    map: HashMap<SamplerKey, vk::Sampler>,
    caps: SamplerCaps,
    /// Refusals counted by `get`: addr mode, border table, bits unmapped, unlisted.
    counts: [AtomicU64; 4],
}

impl SamplerStore {
    /// Builds the frozen map. The keys are the game's own words (`const_keys`, a list file, or a worker's batch).
    /// Decode refusals leave a key out and are listed in the report. When the distinct keys the decode accepts are
    /// more than `cap`, nothing is created and the build refuses `rres_sampler_cap`. `create` makes one sampler: the
    /// device in production (`device_create`), a recorder in a test.
    pub(in crate::gpu::native_pass) fn build(
        keys: impl IntoIterator<Item = SamplerKey>, caps: SamplerCaps, cap: usize,
        create: &mut dyn FnMut(&vk::SamplerCreateInfo<'_>) -> Result<vk::Sampler, String>,
    ) -> Result<(Self, BuildReport), SamplerRefusal> {
        let mut report = BuildReport::default();
        let mut accepted = BTreeMap::new();
        for key in keys {
            match decode(key.0, key.1, caps) {
                Ok(spec) => { accepted.insert(key, spec); }
                Err(refusal) => if !report.refused.iter().any(|(k, _)| *k == key) { report.refused.push((key, refusal)); },
            }
        }
        if accepted.len() > cap {
            return refuse(CAP, "startup_list");
        }
        let mut map = HashMap::with_capacity(accepted.len());
        for (key, spec) in accepted {
            match create(&create_info(&spec)) {
                Ok(sampler) => { map.insert(key, sampler); report.created += 1; }
                Err(error) => report.create_failed.push((key, error)),
            }
        }
        Ok((Self { map, caps, counts: Default::default() }, report))
    }

    /// The sampler for the game's words. Decode refusals keep their own names; a valid key that is not in the map
    /// refuses `rres_sampler_unlisted`. Every refusal is counted. Nothing is created, locked or allocated.
    pub(in crate::gpu::native_pass) fn get(&self, words: [u32; 4], compare: bool) -> Result<vk::Sampler, SamplerRefusal> {
        let refusal = match decode(words, compare, self.caps) {
            Err(refusal) => refusal,
            Ok(_) => match self.map.get(&(words, compare)) {
                Some(&sampler) => return Ok(sampler),
                None => SamplerRefusal { name: UNLISTED, field: "words" },
            },
        };
        self.counts[Self::slot(refusal.name)].fetch_add(1, Relaxed);
        Err(refusal)
    }

    fn slot(name: &str) -> usize {
        match name {
            ADDR_MODE => 0,
            BORDER_TABLE => 1,
            BITS_UNMAPPED => 2,
            _ => 3,
        }
    }

    /// The count of refusals `get` gave, by name.
    pub(in crate::gpu::native_pass) fn refused(&self) -> [(&'static str, u64); 4] {
        [ADDR_MODE, BORDER_TABLE, BITS_UNMAPPED, UNLISTED].map(|name| (name, self.counts[Self::slot(name)].load(Relaxed)))
    }

    pub(in crate::gpu::native_pass) fn len(&self) -> usize { self.map.len() }

    /// Every sampler the map holds, for the device teardown to destroy (the seam leaves the call to its caller).
    pub(in crate::gpu::native_pass) fn handles(&self) -> impl Iterator<Item = vk::Sampler> + '_ { self.map.values().copied() }
}

/// The device's limits and features, for `decode` (None: no device yet).
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn device_caps() -> Option<SamplerCaps> {
    let ctx = crate::gpu::vk::try_ctx()?;
    Some(SamplerCaps {
        mirror_once: crate::gpu::vk::mirror_clamp(),
        max_lod_bias: ctx.limits.max_sampler_lod_bias,
        max_anisotropy: ctx.limits.max_sampler_anisotropy,
        anisotropy: crate::gpu::vk::sampler_anisotropy(),
        // (The owned pass keeps refusing DISABLE_CUBE_WRAP: only the native frame's own samplers take it.)
        non_seamless: false,
    })
}

/// The device's `maxSamplerAllocationCount`, the bound a startup cap stays below (the caller picks the cap).
pub(in crate::gpu::native_pass) fn device_allocation_limit() -> Option<u32> {
    Some(crate::gpu::vk::try_ctx()?.limits.max_sampler_allocation_count)
}

/// Creates one sampler on the engine's device. The production `create` of `SamplerStore::build`.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn device_create(ci: &vk::SamplerCreateInfo<'_>) -> Result<vk::Sampler, String> {
    let ctx = crate::gpu::vk::try_ctx().ok_or_else(|| "no device".to_string())?;
    unsafe { ctx.device.create_sampler(ci, None).map_err(vk_lost("vkCreateSampler")) }.map_err(|e| format!("sampler: {e}"))
}

static INSTALLED: OnceLock<SamplerStore> = OnceLock::new();

/// Installs the process-wide frozen map, once. A second call gives the store back. The seam: no caller yet.
pub(in crate::gpu::native_pass) fn install(store: SamplerStore) -> Result<(), SamplerStore> {
    INSTALLED.set(store)
}

/// The installed map, if any.
pub(in crate::gpu::native_pass) fn installed() -> Option<&'static SamplerStore> {
    INSTALLED.get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    const CAPS: SamplerCaps = SamplerCaps { mirror_once: true, max_lod_bias: 15.0, max_anisotropy: 16.0, anisotropy: true, non_seamless: false };

    /// A plain trilinear wrap sampler: bilinear mag and min, linear mips, lod 0..16.
    fn plain() -> [u32; 4] { [0, 2048 << 12, (2 << 26) | (1 << 22) | (1 << 20), 0] }

    fn refusal<T: std::fmt::Debug>(r: Result<T, SamplerRefusal>) -> (&'static str, &'static str) {
        match r { Err(e) => (e.name, e.field), Ok(v) => panic!("accepted {v:?}") }
    }

    fn with(s: [u32; 4], word: usize, value: u32) -> [u32; 4] {
        let mut s = s;
        s[word] = value;
        s
    }

    #[test]
    fn rres_sampler_decode_reads_the_games_words_only() {
        // Clamp u, mirror v, wrap w; aniso 1:1, compare func 3; max lod 5.0, min lod 0.5; bias -1.5; border opaque white.
        let s0 = 2 | (1 << 3) | (3 << 12);
        let s1 = 128 | ((5 * 256) << 12);
        let s2 = ((-384i32 as u32) & 0x3fff) | (3 << 20) | (3 << 22) | (2 << 26);
        let s3 = 2 << 30;
        let spec = decode([s0, s1, s2, s3], true, CAPS).unwrap();
        assert_eq!(spec.addr, [Addr::ClampEdge, Addr::Mirror, Addr::Repeat]);
        assert_eq!((spec.mag_linear, spec.min_linear, spec.mip), (true, true, Mip::Linear));
        assert_eq!((spec.aniso, spec.lod_bias, spec.min_lod, spec.max_lod), (0, -384, 128, 1280));
        assert_eq!((spec.border, spec.compare, spec.compare_func), (Border::OpaqueWhite, true, 3));
        let ci = create_info(&spec);
        assert_eq!(ci.address_mode_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(ci.address_mode_v, vk::SamplerAddressMode::MIRRORED_REPEAT);
        assert_eq!(ci.mip_lod_bias, -1.5);
        assert_eq!((ci.min_lod, ci.max_lod), (0.5, 5.0));
        assert_eq!(ci.border_color, vk::BorderColor::FLOAT_OPAQUE_WHITE);
        assert_eq!((ci.compare_enable, ci.compare_op), (vk::TRUE, vk::CompareOp::LESS_OR_EQUAL));
        assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::FALSE, 1.0));
    }

    /// The old core adds PC anisotropy, an upscale bias and a compare override. The native sampler never does: a
    /// trilinear non-aniso sampler stays that, whatever those switches would say.
    #[test]
    fn rres_sampler_takes_no_pc_anisotropy_bias_or_compare_override() {
        let spec = decode(plain(), false, CAPS).unwrap();
        let ci = create_info(&spec);
        assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::FALSE, 1.0));
        assert_eq!(ci.mip_lod_bias, 0.0);
        assert_eq!(ci.compare_enable, vk::FALSE);
        // A compare sampler with func 0 stays NEVER: no DS_CMP_ALWAYS.
        let compared = create_info(&decode(plain(), true, CAPS).unwrap());
        assert_eq!((compared.compare_enable, compared.compare_op), (vk::TRUE, vk::CompareOp::NEVER));
        // The set of keys has no extra field: the same words and flag are the same key.
        let mut seen = 0;
        let (store, _) = SamplerStore::build([(plain(), false)], CAPS, 8, &mut |_| { seen += 1; Ok(vk::Sampler::from_raw(seen)) }).unwrap();
        assert_eq!(store.get(plain(), false).unwrap(), vk::Sampler::from_raw(1));
    }

    /// A ratio 1..=4 maps to `maxAnisotropy = 2^ratio` with both xy filters aniso-class (each filter's bit 0 gives
    /// NEAREST or LINEAR). The other filter pairs follow `aniso_rule`; none refuses, and each says which rule fired.
    #[test]
    fn rres_sampler_aniso_ratio_maps_with_both_aniso_class_filters() {
        let filter = |linear_bit: u32| if linear_bit & 1 == 1 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        for ratio in 1..=4u32 {
            for (mag, min) in [(3u32, 3u32), (2, 2), (2, 3), (3, 2)] {
                let words = [ratio << 9, 0, (min << 22) | (mag << 20), 0];
                let spec = decode(words, false, CAPS).unwrap();
                assert_eq!(u32::from(spec.aniso), 1 << ratio);
                let ci = create_info(&spec);
                assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::TRUE, (1u32 << ratio) as f32), "ratio {ratio} {mag} {min}");
                assert_eq!((ci.mag_filter, ci.min_filter), (filter(mag), filter(min)));
                assert!(rule_notes(words, CAPS, SampleUses::default()).is_empty(), "both aniso-class fires no rule");
            }
        }
        // The reserved ratios keep their own name; ratio 0 keeps anisotropy off with any filter pair, with no rule.
        for ratio in 5..=7u32 {
            assert_eq!(refusal(decode([ratio << 9, 0, (3 << 22) | (3 << 20), 0], false, CAPS)), (BITS_UNMAPPED, "max_aniso_ratio"));
        }
        for s2 in [(1 << 22) | (1 << 20), (3 << 22) | (3 << 20), (3 << 22), (3 << 20), 0] {
            let ci = create_info(&decode([0, 0, s2, 0], false, CAPS).unwrap());
            assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::FALSE, 1.0));
            assert!(rule_notes([0, 0, s2, 0], CAPS, SampleUses::default()).is_empty());
        }
    }

    /// ISA Table 46: the ratio acts with an aniso-class filter. Neither xy filter aniso-class: inert (`sampler_aniso_ratio_inert`), the
    /// filters by their class; the filters of the create info are unchanged by the ratio. Every ratio 1..=4, every point/bilinear pair.
    #[test]
    fn rres_sampler_aniso_ratio_is_inert_without_an_aniso_class_filter() {
        for ratio in 1..=4u32 {
            for (mag, min) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
                let words = [ratio << 9, 0, (min << 22) | (mag << 20), 0];
                let spec = decode(words, false, CAPS).unwrap();
                let ci = create_info(&spec);
                assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::FALSE, 1.0), "ratio {ratio} {mag} {min}");
                // Must change nothing else: the same sampler as the 1:1 word with these filters.
                assert_eq!(spec, decode([0, 0, (min << 22) | (mag << 20), 0], false, CAPS).unwrap());
                assert_eq!(rule_notes(words, CAPS, SampleUses::default()), [RULE_ANISO_RATIO_INERT]);
            }
        }
    }

    /// Min filter aniso-class, mag filter not: anisotropy on, the mag filter by its class (`sampler_aniso_min_only`). Mag aniso-class,
    /// min not: inert, both filters by their class (`sampler_aniso_mag_only_inert`).
    #[test]
    fn rres_sampler_aniso_min_only_is_on_and_mag_only_is_inert() {
        for ratio in 1..=4u32 {
            for (mag, min) in [(0u32, 2u32), (0, 3), (1, 2), (1, 3)] {
                let words = [ratio << 9, 0, (min << 22) | (mag << 20), 0];
                let ci = create_info(&decode(words, false, CAPS).unwrap());
                assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::TRUE, (1u32 << ratio) as f32), "ratio {ratio} {mag} {min}");
                assert_eq!(ci.mag_filter, if mag == 1 { vk::Filter::LINEAR } else { vk::Filter::NEAREST });
                assert_eq!(ci.min_filter, if min == 3 { vk::Filter::LINEAR } else { vk::Filter::NEAREST });
                assert_eq!(rule_notes(words, CAPS, SampleUses::default()), [RULE_ANISO_MIN_ONLY]);
            }
            for (mag, min) in [(2u32, 0u32), (2, 1), (3, 0), (3, 1)] {
                let words = [ratio << 9, 0, (min << 22) | (mag << 20), 0];
                let spec = decode(words, false, CAPS).unwrap();
                let ci = create_info(&spec);
                assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::FALSE, 1.0), "ratio {ratio} {mag} {min}");
                assert_eq!(ci.mag_filter, if mag == 3 { vk::Filter::LINEAR } else { vk::Filter::NEAREST });
                assert_eq!(ci.min_filter, if min == 1 { vk::Filter::LINEAR } else { vk::Filter::NEAREST });
                assert_eq!(rule_notes(words, CAPS, SampleUses::default()), [RULE_ANISO_MAG_ONLY_INERT]);
            }
        }
    }

    /// The device decides, from its own report (made up here): no `samplerAnisotropy` is the plain filter (`sampler_aniso_unavailable`);
    /// a request above `maxSamplerAnisotropy` is the limit (`sampler_aniso_device_max`), at 4 and at 16 and between; a limit under 2
    /// (or not a number) is the plain filter. At the limit nothing is counted. The same words on another report give another sampler.
    #[test]
    fn rres_sampler_aniso_follows_the_device_report() {
        let both = (3 << 22) | (3 << 20);
        let maxof = |r: u32, caps: SamplerCaps| create_info(&decode([r << 9, 0, both, 0], false, caps).unwrap());
        let off = SamplerCaps { anisotropy: false, max_anisotropy: 16.0, ..CAPS };
        for r in 1..=4u32 {
            let ci = maxof(r, off);
            assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::FALSE, 1.0));
            assert_eq!(rule_notes([r << 9, 0, both, 0], off, SampleUses::default()), [RULE_ANISO_UNAVAILABLE]);
            // The min-only form notes both: the min-only rule and the missing feature.
            assert_eq!(rule_notes([r << 9, 0, 3 << 22, 0], off, SampleUses::default()), [RULE_ANISO_MIN_ONLY, RULE_ANISO_UNAVAILABLE]);
        }
        // Ratio 0 with the feature absent: nothing to give up, nothing counted.
        assert!(rule_notes([0, 0, both, 0], off, SampleUses::default()).is_empty());
        for (limit, want) in [(16.0f32, [2.0f32, 4.0, 8.0, 16.0]), (8.0, [2.0, 4.0, 8.0, 8.0]), (4.0, [2.0, 4.0, 4.0, 4.0]), (6.0, [2.0, 4.0, 6.0, 6.0]), (2.0, [2.0, 2.0, 2.0, 2.0])] {
            let caps = SamplerCaps { max_anisotropy: limit, ..CAPS };
            for r in 1..=4u32 {
                let ci = maxof(r, caps);
                assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::TRUE, want[r as usize - 1]), "limit {limit} ratio {r}");
                assert!(ci.max_anisotropy <= limit, "Vulkan valid usage: maxAnisotropy within the limit");
                let notes = rule_notes([r << 9, 0, both, 0], caps, SampleUses::default());
                if (1u32 << r) as f32 > limit { assert_eq!(notes, [RULE_ANISO_DEVICE_MAX], "limit {limit} ratio {r}"); } else { assert!(notes.is_empty()); }
            }
        }
        for limit in [1.0f32, 0.0, f32::NAN] {
            let caps = SamplerCaps { max_anisotropy: limit, ..CAPS };
            for r in 1..=4u32 {
                assert_eq!((maxof(r, caps).anisotropy_enable, maxof(r, caps).max_anisotropy), (vk::FALSE, 1.0), "limit {limit}");
                assert_eq!(rule_notes([r << 9, 0, both, 0], caps, SampleUses::default()), [RULE_ANISO_DEVICE_MAX]);
            }
        }
    }

    /// The rules are counted by name once per distinct S#, and the census line prints them after the label; a census with none
    /// prints the line it always did.
    #[test]
    fn rres_sampler_rules_are_counted_once_per_distinct_sampler() {
        let mut c = FilterCensus::default();
        let before = c.take_line();
        assert!(!before.contains("rules"));
        c.note_rules([1 << 9, 0, 0, 0], &[RULE_ANISO_RATIO_INERT]);
        c.note_rules([1 << 9, 0, 0, 0], &[RULE_ANISO_RATIO_INERT]);
        c.note_rules([2 << 9, 0, 0, 0], &[RULE_ANISO_RATIO_INERT, RULE_Z_FILTER_INERT]);
        let line = c.take_line();
        assert!(line.ends_with(&format!("; rules {RULE_ANISO_RATIO_INERT}=2 {RULE_Z_FILTER_INERT}=1")), "{line}");
        // The counts are since the last call.
        assert_eq!(c.take_line(), before);
    }

    #[test]
    fn rres_sampler_mip_none_keeps_the_vulkan_quarter_lod_recipe() {
        let spec = decode([0, 256 | (9 << 12), (1 << 22) | (1 << 20), 0], false, CAPS).unwrap();
        let ci = create_info(&spec);
        assert_eq!((ci.min_lod, ci.max_lod), (1.0, 1.25));
        assert_eq!(ci.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    }

    /// Each S# clamp mode (RDNA2 ISA Table 46) on each axis takes the Vulkan address mode that is exactly its own (Vulkan spec, "Wrapping
    /// Operation": repeat, mirrored repeat, clamp to edge, clamp to border, mirror clamp to edge) or the named refusal, field `clamp_x`, `clamp_y`
    /// or `clamp_z`: the half-border modes (4, 5: Mesa `si_tex_wrap` maps `PIPE_TEX_WRAP_CLAMP` and `_MIRROR_CLAMP` to them) and mirror once
    /// border (7) have no Vulkan address mode.
    #[test]
    fn every_s_sharp_clamp_mode_takes_its_vulkan_mode_or_a_named_refusal() {
        let want = [
            Some(vk::SamplerAddressMode::REPEAT),
            Some(vk::SamplerAddressMode::MIRRORED_REPEAT),
            Some(vk::SamplerAddressMode::CLAMP_TO_EDGE),
            Some(vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE),
            None,
            None,
            Some(vk::SamplerAddressMode::CLAMP_TO_BORDER),
            None,
        ];
        for (axis, lo) in [(0usize, 0u32), (1, 3), (2, 6)] {
            for (mode, want) in want.iter().enumerate() {
                let r = decode(with(plain(), 0, (mode as u32) << lo), false, CAPS);
                match want {
                    Some(v) => {
                        let ci = create_info(&r.unwrap());
                        assert_eq!([ci.address_mode_u, ci.address_mode_v, ci.address_mode_w][axis], *v, "mode {mode} axis {axis}");
                    }
                    None => assert_eq!(refusal(r), (ADDR_MODE, ["clamp_x", "clamp_y", "clamp_z"][axis]), "mode {mode} axis {axis}"),
                }
            }
        }
    }

    #[test]
    fn rres_sampler_addr_mode_refuses_by_name() {
        for mode in [4u32, 5, 7] {
            for lo in [0, 3, 6] {
                assert_eq!(refusal(decode(with(plain(), 0, mode << lo), false, CAPS)).0, ADDR_MODE, "mode {mode} at {lo}");
            }
        }
        // Mirror once without the device feature: refused, not turned into mirrored repeat.
        let no_feature = SamplerCaps { mirror_once: false, ..CAPS };
        assert_eq!(refusal(decode(with(plain(), 0, 3), false, no_feature)), (ADDR_MODE, "clamp_x"));
        assert_eq!(decode(with(plain(), 0, 3 << 6), false, CAPS).unwrap().addr[2], Addr::MirrorOnce);
        assert_eq!(decode(with(plain(), 0, 6 | (6 << 3) | (6 << 6)), false, CAPS).unwrap().addr, [Addr::ClampBorder; 3]);
    }

    #[test]
    fn rres_sampler_border_table_refuses_by_name() {
        assert_eq!(refusal(decode(with(plain(), 3, 3 << 30), false, CAPS)), (BORDER_TABLE, "border_color_type"));
        for kind in 0..3u32 {
            assert!(decode(with(plain(), 3, kind << 30), false, CAPS).is_ok());
        }
    }

    #[test]
    fn rres_sampler_disable_cube_wrap_maps_to_the_non_seamless_flag_where_the_device_has_it() {
        let words = with(plain(), 0, plain()[0] | (1 << 28));
        // Without the feature: refused by name, as before. With it: the flag, and only for the words that set the bit.
        assert_eq!(refusal(decode(words, false, CAPS)), (BITS_UNMAPPED, "disable_cube_wrap"));
        let on = SamplerCaps { non_seamless: true, ..CAPS };
        let spec = decode(words, false, on).unwrap();
        assert!(spec.non_seamless_cube);
        assert_eq!(create_info(&spec).flags, vk::SamplerCreateFlags::from_raw(0x4));
        let plain_spec = decode(plain(), false, on).unwrap();
        assert!(!plain_spec.non_seamless_cube);
        assert_eq!(create_info(&plain_spec).flags, vk::SamplerCreateFlags::empty());
    }

    #[test]
    fn rres_sampler_bits_unmapped_names_every_unread_field() {
        let cases: [(usize, u32, &str); 9] = [
            (0, 1 << 15, "force_unnormalized"), (0, 1 << 20, "force_degamma"),
            (0, 1 << 28, "disable_cube_wrap"), (0, 1 << 29, "filter_mode"), (0, 1 << 31, "skip_degamma"),
            (3, 1 << 12, "s3_reserved"), (3, 1 << 29, "s3_reserved"),
            // The secondary LOD bias refuses when no perf_mod is known (`SampleUses::perf_mod`).
            (2, 1 << 14, "lod_bias_sec"), (2, 1 << 19, "lod_bias_sec"),
        ];
        for (word, bit, name) in cases {
            let words = with(plain(), word, plain()[word] | bit);
            assert_eq!(refusal(decode(words, false, CAPS)), (BITS_UNMAPPED, name), "word {word} bit {bit:#x}");
        }
        // The card's own filter fields (`PC_FILTER`) are read and never refuse, whatever their value.
        for &(word, mask, name, source) in &PC_FILTER {
            assert!(!source.is_empty(), "{name}");
            assert!(decode(with(plain(), word, plain()[word] | mask), false, CAPS).is_ok(), "{name}");
        }
    }

    /// `blend_zero_prt` is read, not refused: the S# decodes the same with the bit set and clear (the Vulkan sampler has no state for it),
    /// `unread_fields` does not list it, and `blend_zero_prt` says what it holds.
    #[test]
    fn rres_sampler_blend_zero_prt_is_read_and_changes_no_sampler() {
        let set = with(plain(), 2, plain()[2] | (1 << 30));
        assert!(blend_zero_prt(set));
        assert!(!blend_zero_prt(plain()));
        assert_eq!(decode(set, false, CAPS).unwrap(), decode(plain(), false, CAPS).unwrap());
        assert!(unread_fields(set).is_empty());
        // Only bit 30 of word 2: the neighbours (mip_point_preclamp 28, aniso_override 29, deriv_adjust_en 31) are not it.
        for bit in [28u32, 29, 31] {
            assert!(!blend_zero_prt(with(plain(), 2, plain()[2] | (1 << bit))), "bit {bit}");
        }
        // The other words' bit 30 is not it either.
        assert!(!blend_zero_prt(with(plain(), 3, plain()[3] | (1 << 30))));
    }

    /// z_filter is the same request as the xy filters: z 2 with both xy filters linear-class (bit 0 set), z 1 with both
    /// point-class, aniso classes (2, 3) included: it maps with no rule. Every other value decodes to the same sampler and takes
    /// `sampler_z_filter_as_xy` with no proof of a non-volume use, `sampler_z_filter_inert` (z 1 and 2) with it. No value refuses.
    #[test]
    fn rres_sampler_z_filter_maps_when_it_is_the_xy_request() {
        let proof = SampleUses { non_volume: true, ..Default::default() };
        for mag in 0..4u32 {
            for min in 0..4u32 {
                let base = decode(with(plain(), 2, (min << 22) | (mag << 20)), false, CAPS).unwrap();
                for z in 0..4u32 {
                    let words = with(plain(), 2, (min << 22) | (mag << 20) | (z << 24));
                    let maps = z == 0 || (z == 2 && mag & 1 == 1 && min & 1 == 1) || (z == 1 && mag & 1 == 0 && min & 1 == 0);
                    // Never a refusal, and always the sampler of the same xy filters with z 0.
                    assert_eq!(decode(words, false, CAPS), Ok(base), "mag {mag} min {min} z {z}");
                    assert_eq!(decode_for(words, false, CAPS, proof), Ok(base), "mag {mag} min {min} z {z}");
                    assert!(unread_fields(words).is_empty(), "mag {mag} min {min} z {z}");
                    let (none, with_proof) = (rule_notes(words, CAPS, SampleUses::default()), rule_notes(words, CAPS, proof));
                    if maps {
                        assert!(none.is_empty() && with_proof.is_empty(), "mag {mag} min {min} z {z}");
                    } else {
                        assert_eq!(none, [RULE_Z_FILTER_AS_XY], "mag {mag} min {min} z {z}");
                        assert_eq!(with_proof, [if z == 3 { RULE_Z_FILTER_AS_XY } else { RULE_Z_FILTER_INERT }], "mag {mag} min {min} z {z}");
                    }
                }
            }
        }
    }

    /// The z filter beside an aniso-class xy filter (the first holes of `z_filter_with_aniso_filter_unproven`): z 1 (point) and 2 (linear) that
    /// are not the xy request are inert off volumes and the xy filters on a volume or an unproven use; z 3 (not defined by the ISA) is the xy
    /// filters; the ratio rules and the z rule apply together; another unread field still refuses first.
    #[test]
    fn rres_sampler_z_filter_beside_an_aniso_filter_takes_the_xy_filters_and_is_counted() {
        let proof = SampleUses { non_volume: true, ..Default::default() };
        let words = [3 << 9, 0, (1 << 24) | (3 << 22) | (1 << 20), 0];
        let spec = decode_for(words, false, CAPS, proof).unwrap();
        assert_eq!(spec.aniso, 8);
        assert_eq!(rule_notes(words, CAPS, proof), [RULE_ANISO_MIN_ONLY, RULE_Z_FILTER_INERT]);
        assert_eq!(rule_notes(words, CAPS, SampleUses::default()), [RULE_ANISO_MIN_ONLY, RULE_Z_FILTER_AS_XY]);
        assert_eq!(decode(words, false, CAPS), Ok(spec));
        // Aniso-linear both filters, z 1 (point): the filters stay linear on every axis (`create_info`).
        let both = [4 << 9, 2048 << 12, (1 << 24) | (2 << 26) | (3 << 22) | (3 << 20), 0];
        let ci = create_info(&decode(both, false, CAPS).unwrap());
        assert_eq!((ci.min_filter, ci.mag_filter), (vk::Filter::LINEAR, vk::Filter::LINEAR));
        // Another unread field still refuses first.
        assert_eq!(refusal(decode_for(with(words, 0, words[0] | (1 << 15)), false, CAPS, proof)), (BITS_UNMAPPED, "force_unnormalized"));
        // The census counts each rule once per distinct S# and rule, under its name.
        let mut c = FilterCensus::default();
        c.note_rules(both, &[RULE_Z_FILTER_AS_XY]);
        c.note_rules(both, &[RULE_Z_FILTER_AS_XY]);
        c.note_rules(words, &[RULE_Z_FILTER_INERT]);
        assert!(c.take_line().ends_with("; rules sampler_z_filter_as_xy=1 sampler_z_filter_inert=1"));
    }

    #[test]
    fn rres_sampler_unread_fields_names_every_nonzero_unread_field() {
        // A sampler with only read fields names nothing.
        assert!(unread_fields(plain()).is_empty());
        assert!(unread_fields([0, 0, 0, 0]).is_empty());
        // The card's own filter fields (`PC_FILTER`) and the hint fields (`HINTS`) are never named, at any value.
        let c = [(0x7 << 16) | (1 << 27) | (1 << 19) | (0x3f << 21), 0xff << 24, (1 << 28) | (1 << 29) | (1 << 31), 0xfff];
        assert!(unread_fields(c).is_empty());
        // Several unread fields at once, across words: all named, in word then field order, with their own bits.
        let words = [(1 << 15) | (1 << 31), 0xa << 28, (3 << 24) | (1 << 29) | (1 << 31) | (2 << 22), 0x123 | (1 << 20) | (1 << 14)];
        let got = unread_fields(words);
        let want = [(0, "force_unnormalized", 1 << 15), (0, "skip_degamma", 1 << 31), (3, "s3_reserved", (1 << 20) | (1 << 14))];
        assert_eq!(got.iter().map(|f| (f.word, f.name, f.bits)).collect::<Vec<_>>(), want);
        // `decode` refuses with the first name of the list.
        assert_eq!(refusal(decode(words, false, CAPS)), (BITS_UNMAPPED, got[0].name));
        // Fields the decode reads are never named, whatever their value.
        let read = [0x1ff | (0x7 << 12) | (0x7 << 16) | (1 << 27), 0x00ff_ffff, 0x3fff | (0xf << 20) | (0x3 << 26), 0xc000_0000];
        assert!(unread_fields(read).is_empty());
        // Every mask in the table is named by itself, so no unread bit is missed.
        for (word, table) in UNMAPPED.iter().enumerate() {
            for &(mask, name) in *table {
                let mut s = [0; 4];
                s[word] |= mask;
                assert_eq!(unread_fields(s), vec![UnreadField { word, name, bits: mask }], "{name}");
            }
        }
        // No PC_FILTER or hint mask overlaps an unread mask, and no two of them overlap.
        for &(word, mask, name, _) in &PC_FILTER {
            assert!(UNMAPPED[word].iter().all(|&(m, _)| m & mask == 0), "{name}");
            assert!(HINTS.iter().all(|h| h.0 != word || h.1 & mask == 0), "{name}");
        }
        for h in &HINTS {
            assert!(UNMAPPED[h.0].iter().all(|&(m, _)| m & h.1 == 0), "{}", h.2);
            assert!(HINTS.iter().filter(|o| o.0 == h.0).all(|o| o.2 == h.2 || o.1 & h.1 == 0), "{}", h.2);
        }
        // A ratio above 4 (not defined by the ISA) is listed last, after the unread fields, as `decode` checks it; ratios 0 to 4 are
        // read whatever the filters (`aniso_rule`) and are never listed.
        let words = [(5 << 9) | (1 << 15), 0, 0, 0];
        assert_eq!(unread_fields(words).iter().map(|f| (f.word, f.name, f.bits)).collect::<Vec<_>>(),
            [(0, "force_unnormalized", 1 << 15), (0, "max_aniso_ratio", 5 << 9)]);
        assert_eq!(refusal(decode(words, false, CAPS)), (BITS_UNMAPPED, "force_unnormalized"));
        assert_eq!(refusal(decode(with(words, 0, 5 << 9), false, CAPS)), (BITS_UNMAPPED, "max_aniso_ratio"));
        for ratio in 0..=4u32 {
            for (mag, min) in [(0u32, 0u32), (1, 1), (2, 0), (0, 2), (3, 3)] {
                assert!(unread_fields([ratio << 9, 0, (min << 22) | (mag << 20), 0]).is_empty(), "{ratio} {mag} {min}");
            }
        }
    }

    /// The real S# words of the Spot passes (SPOT_SMPWORDS, c2wsc spotcap build 193ffaa2, views 4-2/6 and 1-1/1): the
    /// 4 words, the binds that used them and the view they were seen in. Before the card's own filter fields were
    /// taken as such, every one was unmapped by the decode.
    const REAL_SPOT_WORDS: [([u32; 4], u32, &str); 3] = [
        ([0x0806_0000, 0x00ff_f000, 0x0650_0000, 0x4000_0000], 63 + 2944, "4-2 and 1-1"),
        ([0x0806_0400, 0x00ff_f000, 0x0af0_0000, 0x4000_0000], 2365 + 13941, "4-2 and 1-1"),
        ([0x0800_7492, 0x00ff_f000, 0x0af0_0000, 0x4000_0000], 128, "1-1"),
    ];

    #[test]
    fn rres_sampler_real_spot_words_now_map_and_name_nothing() {
        for (words, binds, views) in REAL_SPOT_WORDS.iter() {
            println!("REAL_S# {:08x},{:08x},{:08x},{:08x} binds={binds} views={views}", words[0], words[1], words[2], words[3]);
            assert!(unread_fields(*words).is_empty(), "{words:08x?}");
            let spec = decode(*words, false, CAPS).unwrap_or_else(|e| panic!("{words:08x?} refused {e:?}"));
            // Their C fields (trunc_coord, aniso_threshold) are read and change nothing in the create info.
            let mut cleared = *words;
            for &(word, mask, _, _) in &PC_FILTER {
                cleared[word] &= !mask;
            }
            assert_eq!(decode(cleared, false, CAPS).unwrap(), spec);
        }
        // The 4:1 word keeps the game's ratio on the card that has the feature and the limit; without it, the plain filter, counted.
        let aniso = decode(REAL_SPOT_WORDS[2].0, false, CAPS).unwrap();
        assert_eq!(aniso.aniso, 4);
        let off = SamplerCaps { anisotropy: false, ..CAPS };
        assert_eq!(decode(REAL_SPOT_WORDS[2].0, false, off).unwrap().aniso, 0);
        assert_eq!(rule_notes(REAL_SPOT_WORDS[2].0, off, SampleUses::default()), [RULE_ANISO_UNAVAILABLE]);
    }

    /// A 1:1 word whose every field is read or proven maps; its create info has no anisotropy and the game's filters.
    #[test]
    fn rres_sampler_a_one_to_one_word_with_only_proven_fields_maps() {
        let words = [0x0006_0000, 0x00ff_f000, 0x0650_0000, 0x4000_0000];
        assert!(unread_fields(words).is_empty());
        let spec = decode(words, false, CAPS).unwrap();
        assert_eq!((spec.mag_linear, spec.min_linear, spec.mip, spec.aniso), (true, true, Mip::Point, 0));
        assert_eq!(spec.border, Border::OpaqueBlack);
        let ci = create_info(&spec);
        assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::FALSE, 1.0));
        assert_eq!(ci.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
        // The frozen store builds it and hands it back for the same words.
        let (store, _) = SamplerStore::build([(words, false)], CAPS, 4, &mut |_| Ok(vk::Sampler::from_raw(7))).unwrap();
        assert_eq!(store.get(words, false).unwrap(), vk::Sampler::from_raw(7));
        // The same word with its trunc_coord bit set, as the game sent it, maps to the same create info (it is the
        // card's own filter) but is a different key, so the frozen map does not list it.
        let set = with(words, 0, words[0] | (1 << 27));
        assert_eq!(decode(set, false, CAPS).unwrap(), spec);
        assert_eq!(refusal(store.get(set, false)).0, UNLISTED);
    }

    /// The five samplers of the title frame (S1..S5), as the game sends them (trunc_coord set, aniso threshold 6 on S4):
    /// each maps to exactly what the game asks for. All five keep compare off, min lod 0, max lod 4095/256, no bias,
    /// opaque black border and normalized coordinates.
    #[test]
    fn rres_sampler_title_samplers_map_exactly() {
        use vk::{Filter as F, SamplerAddressMode as A, SamplerMipmapMode as M};
        let w1 = 0x00ff_f000;
        let table: [([u32; 4], F, M, A, bool, f32, vk::CompareOp); 5] = [
            ([0x0800_7000, w1, 0x0500_0000, 0x4000_0000], F::NEAREST, M::NEAREST, A::REPEAT, false, 1.0, vk::CompareOp::ALWAYS),
            ([0x0800_7492, w1, 0x0af0_0000, 0x4000_0000], F::LINEAR, M::LINEAR, A::CLAMP_TO_EDGE, true, 4.0, vk::CompareOp::ALWAYS),
            ([0x0800_7092, w1, 0x0500_0000, 0x4000_0000], F::NEAREST, M::NEAREST, A::CLAMP_TO_EDGE, false, 1.0, vk::CompareOp::ALWAYS),
            ([0x0806_0000, w1, 0x0650_0000, 0x4000_0000], F::LINEAR, M::NEAREST, A::REPEAT, false, 1.0, vk::CompareOp::NEVER),
            ([0x0800_7400, w1, 0x0af0_0000, 0x4000_0000], F::LINEAR, M::LINEAR, A::REPEAT, true, 4.0, vk::CompareOp::ALWAYS),
        ];
        for (i, (words, filter, mip, addr, aniso, ratio, op)) in table.iter().enumerate() {
            let ci = create_info(&decode(*words, false, CAPS).unwrap_or_else(|e| panic!("S{} refused {e:?}", i + 1)));
            assert_eq!((ci.mag_filter, ci.min_filter, ci.mipmap_mode), (*filter, *filter, *mip), "S{}", i + 1);
            assert_eq!((ci.address_mode_u, ci.address_mode_v, ci.address_mode_w), (*addr, *addr, *addr), "S{}", i + 1);
            assert_eq!((ci.anisotropy_enable == vk::TRUE, ci.max_anisotropy), (*aniso, *ratio), "S{}", i + 1);
            assert_eq!((ci.compare_enable, ci.compare_op), (vk::FALSE, *op), "S{}", i + 1);
            assert_eq!((ci.min_lod, ci.max_lod, ci.mip_lod_bias), (0.0, 4095.0 / 256.0, 0.0), "S{}", i + 1);
            assert_eq!((ci.border_color, ci.unnormalized_coordinates), (vk::BorderColor::FLOAT_OPAQUE_BLACK, vk::FALSE), "S{}", i + 1);
            assert!(unread_fields(*words).is_empty(), "S{}", i + 1);
        }
    }

    /// One word per B field still refuses by its name: the game asks for it and Vulkan has no setting, or no source
    /// says what it does.
    #[test]
    fn rres_sampler_b_fields_still_refuse_by_name() {
        for (word, table) in UNMAPPED.iter().enumerate() {
            for &(mask, name) in *table {
                assert_eq!(refusal(decode(with(plain(), word, plain()[word] | mask), false, CAPS)), (BITS_UNMAPPED, name), "{name}");
            }
        }
        let both = (3 << 22) | (3 << 20);
        // A ratio with one aniso-class and one plain xy filter (xgl never emits it) maps under `aniso_rule`.
        assert_eq!(decode([2 << 9, 0, (3 << 22) | (1 << 20), 0], false, CAPS).unwrap().aniso, 4);
        // z_filter 1 (point) with aniso-linear filters is not the xy request: the xy filters, counted.
        assert!(decode([0, 0, both | (1 << 24), 0], false, CAPS).is_ok());
        // Ratio 4 on a device without samplerAnisotropy: the plain filter, not a refusal.
        let off = SamplerCaps { anisotropy: false, ..CAPS };
        assert_eq!(decode([4 << 9, 0, both, 0], false, off).unwrap().aniso, 0);
        // Address modes 4, 5, 7 and border type 3.
        assert_eq!(refusal(decode(with(plain(), 0, 4), false, CAPS)), (ADDR_MODE, "clamp_x"));
        assert_eq!(refusal(decode(with(plain(), 3, 3 << 30), false, CAPS)), (BORDER_TABLE, "border_color_type"));
    }

    /// The card's own filter fields (`PC_FILTER`): flipping any of them, at any value, leaves the spec and the Vulkan
    /// create info bit-identical. Where it must change nothing else: the words of the title samplers still map.
    #[test]
    fn rres_sampler_pc_filter_fields_leave_the_create_info_alone() {
        let bases: [[u32; 4]; 4] = [
            [0x0000_7000, 0x00ff_f000, 0x0500_0000, 0x4000_0000],
            [0x0000_7492, 0x00ff_f000, 0x0af0_0000, 0x4000_0000],
            [0x0006_0000 & !(0x7 << 16), 0x00ff_f000, 0x0650_0000 & !(0x3f << 14), 0x4000_0000],
            plain(),
        ];
        for base in bases {
            let spec = decode(base, true, CAPS).unwrap();
            let want = format!("{:?}", create_info(&spec));
            for &(word, mask, name, _) in &PC_FILTER {
                assert_eq!(base[word] & mask, 0, "{name}");
                let mut values = vec![mask];
                values.extend((0..32).map(|b| 1u32 << b).filter(|b| b & mask != 0));
                for v in values {
                    let words = with(base, word, base[word] | v);
                    assert_eq!(decode(words, true, CAPS).unwrap(), spec, "{name} {v:#x}");
                    assert_eq!(format!("{:?}", create_info(&decode(words, true, CAPS).unwrap())), want, "{name} {v:#x}");
                }
            }
        }
        // `pc_filter_fields` reads them: S4's threshold is 6.
        let s4 = [0x0806_0000, 0x00ff_f000, 0x0650_0000, 0x4000_0000];
        let got = pc_filter_fields(s4);
        assert_eq!(got.iter().find(|f| f.0 == "aniso_threshold").unwrap().1, 6 << 16);
        assert_eq!(got.iter().find(|f| f.0 == "trunc_coord").unwrap().1, 1 << 27);
        assert!(got.iter().filter(|f| f.0 != "aniso_threshold" && f.0 != "trunc_coord").all(|f| f.1 == 0));
    }

    /// desc-0092 and desc-0096 (owner G354): ANISO_THRESHOLD (every value 0..7) and TRUNC_COORD (0 and 1) are the card's own
    /// filter: the label says so, each has a source text, every value decodes to the same spec and the same create info,
    /// and the census counts each by name and value, once per distinct S#.
    #[test]
    fn rres_sampler_card_filter_fields_are_labelled_and_counted_by_name_and_value() {
        assert_eq!(PC_FILTER_LABEL, "no exact PC form, the card's filter decides");
        assert_eq!(PC_FILTER.iter().map(|f| f.2).collect::<Vec<_>>(), ["trunc_coord", "aniso_threshold"]);
        assert!(PC_FILTER.iter().all(|f| f.3.contains("RDNA2 ISA Table 46") && f.3.contains("PAL")));
        let base = [0x0000_7492, 0x00ff_f000, 0x0af0_0000, 0x4000_0000];
        let want = create_info(&decode(base, false, CAPS).unwrap());
        for thr in 0..8u32 {
            for trunc in 0..2u32 {
                let words = with(base, 0, base[0] | (thr << 16) | (trunc << 27));
                let ci = create_info(&decode(words, false, CAPS).unwrap());
                assert_eq!(format!("{ci:?}"), format!("{want:?}"), "thr {thr} trunc {trunc}");
            }
        }
        // The census: the title's five S# (thr 0 x4 and 6 x1 as in the 4-2 words), the same words twice add nothing.
        let mut c = FilterCensus::default();
        let sets = [[0x0806_0000u32, 0x00ff_f000, 0x0650_0000, 0x4000_0000], [0x0800_7492, 0x00ff_f000, 0x0af0_0000, 0x4000_0000], [0x0800_7400, 0x00ff_f000, 0x0af0_0000, 0x4000_0000]];
        for s in sets.iter().chain(sets.iter()) {
            c.note(*s);
        }
        c.note(with(sets[0], 0, sets[0][0] & !(1 << 27)));
        let line = c.take_line();
        assert_eq!(line, "trunc_coord 0=1 1=3; aniso_threshold 0=2 6=2; no exact PC form, the card's filter decides");
        // Taken: the counts restart, the distinct S# stay noted.
        c.note(sets[0]);
        assert_eq!(c.take_line(), "trunc_coord; aniso_threshold; no exact PC form, the card's filter decides");
        // `pc_filter_fields` reads the raw bits of the same two fields.
        let got = pc_filter_fields(sets[0]);
        assert_eq!(got, [("trunc_coord", 1 << 27), ("aniso_threshold", 6 << 16)]);
    }

    /// The seven hint fields (owner G354, the card's own filter decides): every value of each decodes to the very sampler of the same
    /// words with the field zero (spec and create info), and counts under `sampler_hint_card_decides:<field>` when nonzero, once per distinct
    /// S#; none lists in `unread_fields`; zero counts nothing. The words of the saves (all zero) change nothing.
    #[test]
    fn rres_sampler_hint_fields_decode_as_zero_and_are_counted_by_name() {
        let names = ["perf_z", "perf_mip", "mip_point_preclamp", "deriv_adjust_en", "mc_coord_trunc", "aniso_bias", "aniso_override"];
        assert_eq!(HINTS.iter().map(|h| h.2).collect::<Vec<_>>(), names);
        assert!(HINTS.iter().all(|h| h.3 == format!("sampler_hint_card_decides:{}", h.2) && !h.4.is_empty()));
        for base in [plain(), [0x0800_7492, 0x00ff_f000, 0x0af0_0000, 0x4000_0000], [0, 0, 0, 0]] {
            for compare in [false, true] {
                let want = decode(base, compare, CAPS);
                assert!(rule_notes(base, CAPS, SampleUses::default()).iter().all(|r| !r.starts_with("sampler_hint_card_decides")));
                for &(word, mask, name, rule, _) in &HINTS {
                    assert_eq!(base[word] & mask, 0, "{name}");
                    // Every value of the field, from 1 to all ones.
                    for v in 1..=(mask >> mask.trailing_zeros()) {
                        let words = with(base, word, base[word] | (v << mask.trailing_zeros()));
                        assert_eq!(decode(words, compare, CAPS), want, "{name} {v}");
                        if let Ok(spec) = &want {
                            assert_eq!(format!("{:?}", create_info(&decode(words, compare, CAPS).unwrap())), format!("{:?}", create_info(spec)), "{name} {v}");
                        }
                        assert!(unread_fields(words).iter().all(|f| f.name != name), "{name} {v}");
                        assert_eq!(rule_notes(words, CAPS, SampleUses::default()).iter().filter(|r| **r == rule).count(), 1, "{name} {v}");
                        assert_eq!(rule_notes(words, CAPS, SampleUses::default()).len(), rule_notes(base, CAPS, SampleUses::default()).len() + 1, "{name} {v}");
                    }
                }
            }
        }
        // All seven at once: one sampler, seven names, in table order; the census counts each once per distinct S#.
        let all = with(with(with(plain(), 0, plain()[0] | (1 << 19) | (0x3f << 21)), 1, plain()[1] | (0xff << 24)), 2, plain()[2] | (1 << 28) | (1 << 29) | (1 << 31));
        assert_eq!(decode(all, false, CAPS), decode(plain(), false, CAPS));
        let notes = rule_notes(all, CAPS, SampleUses::default());
        assert_eq!(notes, HINTS.iter().map(|h| h.3).collect::<Vec<_>>());
        let mut c = FilterCensus::default();
        c.note_rules(all, &notes);
        c.note_rules(all, &notes);
        c.note_rules(with(all, 1, all[1] | 1), &notes);
        let line = c.take_line();
        for h in &HINTS {
            assert!(line.contains(&format!("{}=2", h.3)), "{line}");
        }
        for (words, _, _) in REAL_SPOT_WORDS.iter() {
            assert!(rule_notes(*words, CAPS, SampleUses::default()).iter().all(|r| !r.starts_with("sampler_hint")));
            assert!(decode(*words, false, CAPS).is_ok());
        }
    }

    /// `border_color_ptr` (S# word 3 bits 11:0) is read with border colour type 3 only (RDNA2 ISA Table 46, "border color type: ...
    /// use border color ptr"): with type 0, 1 and 2 every pointer value decodes as pointer 0 and counts `sampler_border_ptr_unused`; with type 3
    /// the border table refusal stands for pointer 0 and every other value alike.
    #[test]
    fn rres_sampler_border_color_ptr_is_inert_unless_the_type_is_the_table() {
        for ty in 0..3u32 {
            let base = with(plain(), 3, ty << 30);
            let want = decode(base, false, CAPS).unwrap();
            assert!(!rule_notes(base, CAPS, SampleUses::default()).contains(&RULE_BORDER_PTR_UNUSED));
            for ptr in 1..0x1000u32 {
                let words = with(base, 3, (ty << 30) | ptr);
                assert_eq!(decode(words, false, CAPS), Ok(want), "type {ty} ptr {ptr:#x}");
                assert_eq!(rule_notes(words, CAPS, SampleUses::default()), [RULE_BORDER_PTR_UNUSED], "type {ty} ptr {ptr:#x}");
                assert!(unread_fields(words).is_empty());
            }
        }
        for ptr in 0..0x1000u32 {
            let words = with(plain(), 3, (3 << 30) | ptr);
            assert_eq!(refusal(decode(words, false, CAPS)), (BORDER_TABLE, "border_color_type"), "ptr {ptr:#x}");
            assert!(!rule_notes(words, CAPS, SampleUses::default()).contains(&RULE_BORDER_PTR_UNUSED), "ptr {ptr:#x}");
        }
        // The reserved bits beside the pointer still refuse, with any type.
        for ty in 0..4u32 {
            assert_eq!(refusal(decode(with(plain(), 3, (ty << 30) | (1 << 12)), false, CAPS)), (BITS_UNMAPPED, "s3_reserved"), "type {ty}");
        }
    }

    /// `lod_bias_sec` (word 2 bits 19:14, s2.4) is added to the LOD bias, scaled by the T# perf_mod of every image the sampler is used with
    /// (`SampleUses::perf_mod`): perf_mod 0 adds nothing, 7 adds all of it (k/7 in between, rounded to 1/256); zero is the old sampler; with no
    /// perf_mod known it refuses `lod_bias_sec`; the sum is held to the device's bias limit (`lod_bias`).
    #[test]
    fn rres_sampler_lod_bias_sec_folds_scaled_by_the_perf_mod() {
        let s = |sec: u32, bias: i32| with(plain(), 2, (plain()[2] & !0x3fff & !(0x3f << 14)) | (sec << 14) | (bias as u32 & 0x3fff));
        let uses = |k: u8| SampleUses { perf_mod: Some(k), ..Default::default() };
        // The signed field: 0x20 is -2, 0x3f is -1/16, 0x1f is +31/16.
        assert_eq!((lod_bias_sec_raw(s(0x20, 0)), lod_bias_sec_raw(s(0x3f, 0)), lod_bias_sec_raw(s(0x1f, 0)), lod_bias_sec_raw(s(0, 0))), (-32, -1, 31, 0));
        for sec in 0..64u32 {
            let raw = lod_bias_sec_raw(s(sec, 0));
            for bias in [0i32, 300, -300] {
                for k in 0..8u8 {
                    let words = s(sec, bias);
                    let r = decode_for(words, false, CAPS, uses(k));
                    let got = r.unwrap_or_else(|e| panic!("sec {sec} bias {bias} k {k}: {e:?}")).lod_bias;
                    // Exact: the field in 1/256 is raw * 16, times k/7, nearest, half away from zero.
                    let exact = f64::from(raw) * 16.0 * f64::from(k) / 7.0;
                    assert_eq!(got, bias + exact.round() as i32, "sec {sec} bias {bias} k {k}");
                    assert_eq!(rule_notes(words, CAPS, uses(k)).contains(&RULE_LOD_BIAS_SEC_FOLDED), sec != 0, "sec {sec} k {k}");
                }
                // No perf_mod known: the name stays, for every nonzero value; zero never needs it.
                let words = s(sec, bias);
                if sec == 0 {
                    assert_eq!(decode(words, false, CAPS).unwrap().lod_bias, bias);
                } else {
                    assert_eq!(refusal(decode(words, false, CAPS)), (BITS_UNMAPPED, "lod_bias_sec"), "sec {sec}");
                    assert_eq!(refusal(decode_for(words, false, CAPS, SampleUses::default())), (BITS_UNMAPPED, "lod_bias_sec"));
                }
            }
        }
        // perf_mod 0 is the sampler of secondary bias 0; 7 with sec 16 (1.0) is a bias of exactly +1.
        assert_eq!(decode_for(s(0x1f, 0), false, CAPS, uses(0)), decode(s(0, 0), false, CAPS));
        assert_eq!(lod_bias_sec_scaled(16, 7), 256);
        assert_eq!(create_info(&decode_for(s(0x10, 0), false, CAPS, uses(7)).unwrap()).mip_lod_bias, 1.0);
        // The sum is held to the device's limit, on both signs.
        let tight = SamplerCaps { max_lod_bias: 1.0, ..CAPS };
        assert!(decode_for(s(0x10, 0), false, tight, uses(7)).is_ok());
        assert_eq!(refusal(decode_for(s(0x10, 1), false, tight, uses(7))), (BITS_UNMAPPED, "lod_bias"));
        assert_eq!(refusal(decode_for(s(0x30, -256), false, tight, uses(7))), (BITS_UNMAPPED, "lod_bias"));
        // The perf_mod of the T#s: one value for all uses, else none.
        let t = |k: u32| { let mut t = [0u32; 8]; t[5] = k << 20; t };
        assert_eq!((t_perf_mod(&t(7)), t_perf_mod(&t(0)), t_perf_mod(&[0xffff_ffff; 8])), (7, 0, 7));
        assert_eq!(common_perf_mod([Some(&t(3)), Some(&t(3))]), Some(3));
        assert_eq!(common_perf_mod([Some(&t(3)), Some(&t(4))]), None);
        assert_eq!(common_perf_mod([Some(&t(3)), None]), None);
        assert_eq!(common_perf_mod(std::iter::empty::<Option<&[u32; 8]>>()), None);
        // Which S# the decode reads uses for: a z filter apart from the xy request, or a secondary bias; nothing else.
        assert!(!reads_uses(plain()) && !reads_uses([0, 0, 0, 0]));
        assert!(reads_uses(s(1, 0)) && reads_uses(with(plain(), 2, plain()[2] | (1 << 24))));
        assert!(!reads_uses(with(plain(), 2, plain()[2] | (2 << 24))));
    }

    /// desc-0088: ANISO ratio 5, 6 and 7 (Table 46 lists 0..4) refuse by their own field name, whatever the filters; desc-0101
    /// FILTER_MODE 1, 2 and 3 and desc-0121 every reserved bit refuse by name (PERF_Z and the border pointer are read as the card's own
    /// filter and as unused: `rres_sampler_hint_fields_decode_as_zero_and_are_counted_by_name`); desc-0116 MIP_FILTER 3 refuses.
    #[test]
    fn rres_sampler_every_undefined_or_unmapped_value_of_a_field_refuses_by_its_name() {
        for ratio in 5..8u32 {
            for s2 in [0, (3 << 22) | (3 << 20), (1 << 22) | (1 << 20)] {
                assert_eq!(refusal(decode([ratio << 9, 0, s2, 0], false, CAPS)), (BITS_UNMAPPED, "max_aniso_ratio"), "ratio {ratio}");
            }
        }
        for mode in 1..4u32 {
            assert_eq!(refusal(decode(with(plain(), 0, plain()[0] | (mode << 29)), false, CAPS)), (BITS_UNMAPPED, "filter_mode"), "mode {mode}");
        }
        for v in 1..16u32 {
            assert!(decode(with(plain(), 1, plain()[1] | (v << 28)), false, CAPS).is_ok(), "perf_z {v}");
        }
        for bit in 0..12 {
            assert!(decode(with(plain(), 3, 1 << bit), false, CAPS).is_ok(), "bit {bit}");
        }
        for bit in 12..30 {
            assert_eq!(refusal(decode(with(plain(), 3, 1 << bit), false, CAPS)), (BITS_UNMAPPED, "s3_reserved"), "bit {bit}");
        }
        assert_eq!(refusal(decode(with(plain(), 2, (3 << 26) | (1 << 22) | (1 << 20)), false, CAPS)), (BITS_UNMAPPED, "mip_filter"));
        // The lod bias bound is the device's: a bias at the limit maps, one step past it refuses, on both signs (desc-0108).
        let limit = SamplerCaps { max_lod_bias: 2.0, ..CAPS };
        for bias in [512i32, -512] {
            assert!(decode(with(plain(), 2, plain()[2] | (bias as u32 & 0x3fff)), false, limit).is_ok(), "{bias}");
            let past = bias + bias.signum();
            assert_eq!(refusal(decode(with(plain(), 2, plain()[2] | (past as u32 & 0x3fff)), false, limit)), (BITS_UNMAPPED, "lod_bias"), "{past}");
        }
    }

    /// The hole name carries the refused field. Every field `decode` can refuse under `BITS_UNMAPPED` has a name, the
    /// full name is exactly `BITS_UNMAPPED:<field>`, other refusals keep their own names, and the real refused S#
    /// words of the title, 4-2 and 1-1 saves (4:1 aniso-linear, trunc_coord set) now decode.
    #[test]
    fn rres_sampler_refusal_name_says_which_field() {
        for &(field, full) in &BITS_UNMAPPED_NAMED {
            assert_eq!(full, format!("{BITS_UNMAPPED}:{field}"));
            assert_eq!(refusal_name(SamplerRefusal { name: BITS_UNMAPPED, field }), full);
        }
        // Every field the decode names is listed: the unread table, the value refusals, the aniso z_filter name.
        let listed = |f: &str| BITS_UNMAPPED_NAMED.iter().any(|&(field, _)| field == f);
        for table in UNMAPPED.iter() {
            for &(_, name) in *table {
                assert!(listed(name), "{name}");
            }
        }
        for f in ["mip_filter", "max_aniso_ratio", "lod_bias", "max_lod_below_min", "lod_bias_sec"] {
            assert!(listed(f), "{f}");
        }
        // A field that is not listed, and every other refusal, keep the name they have.
        assert_eq!(refusal_name(SamplerRefusal { name: BITS_UNMAPPED, field: "no_such_field" }), BITS_UNMAPPED);
        for (name, field) in [(ADDR_MODE, "clamp_x"), (BORDER_TABLE, "border_color_type"), (UNLISTED, "words")] {
            assert_eq!(refusal_name(SamplerRefusal { name, field }), name);
        }
        // The words the three saves' refused draws use (title S#, 4-2 and 1-1): 4:1 aniso-linear, z_filter 2, trunc_coord.
        // trunc_coord is the card's own filter now, so they decode, with or without the draw's proof.
        let proof = SampleUses { plain_2d_only: true, ..Default::default() };
        for words in [[0x0800_7492, 0x00ff_f000, 0x0af0_0000, 0x4000_0000], [0x0800_7400, 0x00ff_f000, 0x0af0_0000, 0x4000_0000]] {
            for uses in [SampleUses::default(), proof] {
                assert!(decode_for(words, false, CAPS, uses).is_ok(), "{words:08x?}");
            }
        }
        // An aniso z_filter that does not map is a rule now, not a hole.
        assert!(decode([0, 0, (3 << 22) | (3 << 20) | (1 << 24), 0], false, CAPS).is_ok());
        // Where it must change nothing: the decision is the same one as before (the same name and field), and a
        // mapped word still decodes.
        assert_eq!(refusal(decode(with(plain(), 0, 1 << 15), false, CAPS)), (BITS_UNMAPPED, "force_unnormalized"));
        assert!(decode(plain(), false, CAPS).is_ok());
    }

    /// A ratio above 4 refuses and is counted as bits unmapped; a ratio the store holds no sampler for (here 4:1 with plain filters,
    /// which maps as the 1:1 sampler) is `rres_sampler_unlisted`, not a refusal of the ratio.
    #[test]
    fn rres_sampler_ratio_refusal_is_counted_as_bits_unmapped() {
        let (store, _) = SamplerStore::build([(plain(), false)], CAPS, 4, &mut |_| Ok(vk::Sampler::from_raw(9))).unwrap();
        assert_eq!(refusal(store.get(with(plain(), 0, 5 << 9), false)), (BITS_UNMAPPED, "max_aniso_ratio"));
        assert_eq!(refusal(store.get(with(plain(), 0, 7 << 9), true)), (BITS_UNMAPPED, "max_aniso_ratio"));
        assert_eq!(refusal(store.get(with(plain(), 0, 2 << 9), false)), (UNLISTED, "words"));
        assert_eq!(store.refused().map(|(_, n)| n), [0, 0, 2, 1]);
    }

    #[test]
    fn rres_sampler_values_it_cannot_map_refuse_as_bits_unmapped() {
        assert_eq!(refusal(decode(with(plain(), 2, (3 << 26) | (1 << 22)), false, CAPS)), (BITS_UNMAPPED, "mip_filter"));
        assert_eq!(refusal(decode(with(plain(), 0, 5 << 9), false, CAPS)), (BITS_UNMAPPED, "max_aniso_ratio"));
        // Ratio 16 over a device that takes 8 is the device's 8, counted (`sampler_aniso_device_max`).
        let small = SamplerCaps { max_anisotropy: 8.0, ..CAPS };
        assert_eq!(decode([4 << 9, 0, 3 << 22, 0], false, small).unwrap().aniso, 8);
        // A bias of -20 (the old core clamped it to -15).
        let words = with(plain(), 2, plain()[2] | ((-20i32 * 256) as u32 & 0x3fff));
        assert_eq!(refusal(decode(words, false, CAPS)), (BITS_UNMAPPED, "lod_bias"));
        // Max lod under min lod (the old core raised it to min lod).
        assert_eq!(refusal(decode([0, 512 | (256 << 12), (2 << 26) | (1 << 22) | (1 << 20), 0], false, CAPS)), (BITS_UNMAPPED, "max_lod_below_min"));
        // With mip filter none the max lod word is not used.
        assert!(decode([0, 512 | (256 << 12), (1 << 22) | (1 << 20), 0], false, CAPS).is_ok());
    }

    #[test]
    fn rres_sampler_store_is_frozen_and_lists_only_what_was_built() {
        let (a, b) = (plain(), with(plain(), 0, 2));
        let mut made = 0u64;
        let (store, report) = SamplerStore::build([(a, false), (b, false), (a, false), (a, true)], CAPS, 16, &mut |_| { made += 1; Ok(vk::Sampler::from_raw(made)) }).unwrap();
        assert_eq!((report.created, store.len(), made), (3, 3, 3));
        assert!(report.refused.is_empty() && report.create_failed.is_empty());
        assert_ne!(store.get(a, false).unwrap(), store.get(a, true).unwrap());
        assert_eq!(store.get(b, false).unwrap(), store.get(b, false).unwrap());
        // Valid words that were not listed: refused and counted. Nothing is created.
        let c = with(plain(), 0, 1);
        assert_eq!(refusal(store.get(c, false)), (UNLISTED, "words"));
        assert_eq!(refusal(store.get(a, true).and_then(|_| store.get(b, true))), (UNLISTED, "words"));
        assert_eq!((store.len(), made), (3, 3));
        assert_eq!(store.refused()[3], (UNLISTED, 2));
        assert_eq!(store.handles().count(), 3);
    }

    #[test]
    fn rres_sampler_unlisted_refusal_is_the_name_for_a_miss_and_decode_names_win_first() {
        let (store, _) = SamplerStore::build([(plain(), false)], CAPS, 4, &mut |_| Ok(vk::Sampler::from_raw(9))).unwrap();
        assert_eq!(refusal(store.get(with(plain(), 0, 4), false)).0, ADDR_MODE);
        assert_eq!(refusal(store.get(with(plain(), 3, 3 << 30), false)).0, BORDER_TABLE);
        assert_eq!(refusal(store.get(with(plain(), 0, 1 << 15), false)).0, BITS_UNMAPPED);
        assert_eq!(refusal(store.get(with(plain(), 1, 1024 << 12), false)).0, UNLISTED);
        let counts = store.refused();
        assert_eq!(counts.map(|(_, n)| n), [1, 1, 1, 1]);
    }

    #[test]
    fn rres_sampler_cap_refuses_before_creating_anything() {
        let keys = [(plain(), false), (plain(), true), (with(plain(), 0, 2), false)];
        let mut made = 0;
        let result = SamplerStore::build(keys, CAPS, 2, &mut |_| { made += 1; Ok(vk::Sampler::null()) });
        assert_eq!(refusal(result.map(|(_, r)| r.created)), (CAP, "startup_list"));
        assert_eq!(made, 0);
        // At the cap exactly it builds; keys the decode refuses do not count against it.
        let keys = [(plain(), false), (plain(), true), (with(plain(), 0, 4), false)];
        assert_eq!(SamplerStore::build(keys, CAPS, 2, &mut |_| Ok(vk::Sampler::from_raw(1))).unwrap().1.created, 2);
    }

    #[test]
    fn rres_sampler_build_lists_refused_and_failed_keys() {
        let (bad, ok) = (with(plain(), 0, 5), plain());
        let mut n = 0;
        let (store, report) = SamplerStore::build([(bad, false), (ok, false), (bad, false), (ok, true)], CAPS, 8, &mut |_| {
            n += 1;
            if n == 2 { Err("lost".into()) } else { Ok(vk::Sampler::from_raw(n)) }
        }).unwrap();
        assert_eq!(report.refused, vec![((bad, false), SamplerRefusal { name: ADDR_MODE, field: "clamp_x" })]);
        assert_eq!(report.create_failed.len(), 1);
        assert_eq!((report.created, store.len()), (1, 1));
        // The one that failed to create is a miss later, not a guess.
        let missing = if report.create_failed[0].0 == (ok, true) { (ok, true) } else { (ok, false) };
        assert_eq!(refusal(store.get(missing.0, missing.1)).0, UNLISTED);
    }

    fn resource(kind: Kind, words: &[Src]) -> LoweredResource {
        LoweredResource {
            kind, resource: 0, binding: 0, info_dst: 0, written: false, global: None,
            words: words.into(), descriptor: Default::default(),
        }
    }

    #[test]
    fn rres_sampler_const_keys_take_only_all_const_sampler_words() {
        let k = |a, b, c, d| [Src::Const(a), Src::Const(b), Src::Const(c), Src::Const(d)];
        let list = [
            resource(Kind::Sampler { compare: false }, &k(1, 2, 3, 4)),
            resource(Kind::Sampler { compare: false }, &k(1, 2, 3, 4)),
            resource(Kind::Sampler { compare: true }, &k(1, 2, 3, 4)),
            resource(Kind::Sampler { compare: false }, &[Src::Const(1), Src::User(2), Src::Const(3), Src::Const(4)]),
            resource(Kind::Sampler { compare: true }, &[Src::Const(1)]),
            resource(Kind::Buffer, &k(9, 9, 9, 9)),
            resource(Kind::Image, &k(8, 8, 8, 8)),
        ];
        let got = const_keys(&list);
        assert_eq!(got.keys, vec![([1, 2, 3, 4], false), ([1, 2, 3, 4], true)]);
        assert_eq!(got.load_sourced, 2);
    }

    /// `force_degamma` (S# word 0 bit 20, RDNA2 ISA Table 46: "force format to srgb if data_format allows"): without the caller's proof that every image
    /// is viewed as its sRGB twin the decode refuses it by name, as it always did (the must-change-nothing case: every caller that makes no such
    /// view); with the proof (`SampleUses::degamma_view`) the sampler is the sampler of the same words with the bit clear, for both values of the
    /// field and with every other field it can be combined with, and the rule is counted. An S# without the bit never counts the rule.
    #[test]
    fn rres_sampler_force_degamma_is_read_only_under_the_proof_of_the_srgb_views() {
        let proof = SampleUses { degamma_view: true, ..Default::default() };
        let clear = plain();
        let set = with(plain(), 0, plain()[0] | (1 << 20));
        assert!(!force_degamma(clear) && force_degamma(set));
        assert!(!reads_uses(clear) && reads_uses(set), "a force-degamma S# is made after its images are bound");
        // No proof (default uses, or every use without the view): the refusal of the bit.
        assert_eq!(refusal(decode(set, false, CAPS)), (BITS_UNMAPPED, "force_degamma"));
        assert_eq!(refusal(decode_for(set, true, CAPS, SampleUses { non_volume: true, perf_mod: Some(7), ..Default::default() })), (BITS_UNMAPPED, "force_degamma"));
        assert_eq!(refusal_name(decode(set, false, CAPS).unwrap_err()), "rres_sampler_bits_unmapped:force_degamma");
        // The proof: the spec of the words with the bit clear (the sRGB view does the conversion), compare or not.
        for compare in [false, true] {
            assert_eq!(decode_for(set, compare, CAPS, proof).unwrap(), decode(clear, compare, CAPS).unwrap(), "compare {compare}");
        }
        assert_eq!(create_info(&decode_for(set, false, CAPS, proof).unwrap()).mip_lod_bias, create_info(&decode(clear, false, CAPS).unwrap()).mip_lod_bias);
        // The rule is counted with the proof, once per S#, and never for words without the bit (the proof alone changes nothing).
        assert_eq!(rule_notes(set, CAPS, proof), [RULE_FORCE_DEGAMMA_SRGB_VIEW]);
        assert!(rule_notes(set, CAPS, SampleUses::default()).is_empty());
        assert!(rule_notes(clear, CAPS, proof).is_empty());
        assert_eq!(decode_for(clear, false, CAPS, proof).unwrap(), decode(clear, false, CAPS).unwrap());
        // Every other unread field still refuses beside it, in the order of the table: the proof reads the one bit only.
        for (word, bit, name) in [(0usize, 1u32 << 15, "force_unnormalized"), (0, 1 << 28, "disable_cube_wrap"), (0, 1 << 29, "filter_mode"), (0, 1 << 31, "skip_degamma"), (3, 1 << 12, "s3_reserved")] {
            let words = with(set, word, set[word] | bit);
            assert_eq!(refusal(decode_for(words, false, CAPS, proof)), (BITS_UNMAPPED, name), "word {word} bit {bit:#x}");
        }
        // The unread-field list (the capture's) still names it, and a sampler used with a view is the one place the bit is read.
        assert!(unread_fields(set).iter().any(|f| f.name == "force_degamma"));
    }

    /// The perf_mod a sampler held per pair takes for one of its images (`perf_mod_of_use`): the image's own T# `perf_mod` (T# word 5 bits 22:20),
    /// every value 0 to 7, and only when the S# has a secondary LOD bias; an unknown T# gives none. Two images of different perf_mod give two
    /// samplers whose folded bias differs by the scale `perf_mod / 7` (owner G391: no PS5 to check, the scale stays), the S# words the same.
    #[test]
    fn rres_sampler_perf_mod_of_use_is_the_images_own_for_every_value() {
        let sec = with(plain(), 2, plain()[2] | (16 << 14));
        let tsharp = |k: u32| [0x1000, 0, 0, 9 << 28, 0, k << 20, 0, 0];
        for k in 0..8u32 {
            let t = tsharp(k);
            assert_eq!(perf_mod_of_use(sec, Some(&t)), Some(k as u8), "perf_mod {k}");
            // No secondary bias: none, whatever the image holds (the sampler is one memo entry).
            assert_eq!(perf_mod_of_use(plain(), Some(&t)), None);
            let spec = decode_for(sec, false, CAPS, SampleUses { perf_mod: perf_mod_of_use(sec, Some(&t)), ..Default::default() }).unwrap();
            assert_eq!(spec.lod_bias, lod_bias_sec_scaled(16, k as u8), "perf_mod {k}: the folded bias of its own image");
        }
        assert_eq!(perf_mod_of_use(sec, None), None);
        assert_eq!(perf_mod_of_use(plain(), None), None);
        // 16 sixteenths of a LOD is a whole LOD: the full bias at 7 and none at 0, so two images differ.
        let (full, none) = (decode_for(sec, false, CAPS, SampleUses { perf_mod: Some(7), ..Default::default() }).unwrap(), decode_for(sec, false, CAPS, SampleUses { perf_mod: Some(0), ..Default::default() }).unwrap());
        assert_eq!((full.lod_bias, none.lod_bias), (256, 0));
        // A field that has no bias is never read for the proof of a perf_mod: the plain S# is one spec for every image.
        assert_eq!(decode_for(plain(), false, CAPS, SampleUses { perf_mod: Some(3), ..Default::default() }).unwrap(), decode(plain(), false, CAPS).unwrap());
    }
}
