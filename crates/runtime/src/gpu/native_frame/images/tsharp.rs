use crate::gpu::native_frame::hostlife::{lost_code, vk_lost};
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_branch;
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::Watch;
use crate::gpu::native_frame::metaclear::{LifetimeClear, TextureClearRequest};
use crate::gpu::native_frame::resource::ViewDecision;
use super::*;
use refill::dcckeys::DccStart;
use rdna::seal::{Evaluation, EvaluationPolicy};

#[path = "envelope.rs"]
pub(super) mod envelope;
#[path = "declared_alias.rs"]
mod declared_alias;
#[path = "parked_compare.rs"]
mod parked_compare;
#[path = "srgbpair.rs"]
pub(in crate::gpu::native_frame) mod srgbpair;

/// The hardware LOD counter of a T#: `Some(bank)` when LOD_HDW_CNT_EN (word 5 bit 25) is set, with COUNTER_BANK_ID (word 6 bits 7:0), else
/// None. Mesa `gfx10-rsrc.json` names both fields; the RDNA2 ISA's Table 45 does not list them; the game's own test of the enable is
/// eboot 0xac91d5 and its `bextr` of the bank 0xac91e9. One decode for the feedback (`lodfeed`), every other bit of either word leaves it
/// unchanged. Cost: one bit test.
pub fn lod_counter(raw: &[u32; 8]) -> Option<u8> {
    (raw[5] >> 25 & 1 != 0).then_some((raw[6] & 0xFF) as u8)
}

// The row pitch of a linear (SW_MODE 0) 2D T# (a file beside this one; declared here so no other file takes a `mod` line).
#[path = "linearpitch.rs"]
mod linearpitch;
pub(super) use linearpitch::natural_pitch;
// Shared native format facts and the sampled-image offer policy.
#[path = "vkformat.rs"]
pub mod vkformat;
#[path = "format_table.rs"]
pub(crate) mod format_table;
// The caller-side proofs of a min or max FILTER_MODE and of SKIP_DEGAMMA (`rres_sampler::SampleUses::minmax`, `no_srgb_views`).
#[path = "minmax.rs"]
pub mod minmax;

#[derive(Default)]
pub(super) struct DecodeState {
    /// Test tool only (`--textures`): textures with unread T# bits are made instead of refused. Off in the store.
    pub(super) lax_unread: bool,
}

/// Whether this T# is a linear block-compressed 2D one with a custom pitch (the census row `texture_linear_bc_pitch_texels`).
pub(super) fn linear_bc_custom_pitch(t: &Tsharp) -> bool {
    linearpitch::custom_bc_pitch(t)
}

/// The bits of each T# word the decode does not read, with the field's name. This is not the R-RES table of the pass
/// close: w2 bit 31 (resource level) and
/// w5 bits 22:20 (perf_mod, which only scales sampler fields that are refused when nonzero) are read here and ignored.
///
/// w2 bit 31 (T# bit 95, "Resource level"). The rule rests on three AMD-authored sources and one fact about Vulkan.
/// 1. RDNA2 ISA Table 45 (Image Resource Definition): bit 95 "Resource level, Set to 1." Only the value 1 is defined; the
///    document gives 0 no meaning, so no use of the bit is described that a draw could ask for.
/// 2. PAL `gfx9Device.cpp` (`BuildImageViewSrd`, lines 4880 and 4966): `srd.gfx10.resource_level = 1` in every image
///    descriptor it builds; Mesa `ac_gpu_info.c` (`has_desc_resource_level`, GFX10 and GFX10.3 only, GFX11 has no such
///    field) writes it the same way (`gfx10-rsrc.json`: "must be 1").
/// 3. Vulkan has no such field: the VkImage, VkImageView and VkSampler come only from format, type, extent, levels, layers and
///    dst_sel, so the bit cannot reach the card. Both values are therefore taken and the bit is ignored.
/// Supporting claims, not the basis of the rule (CLAIMS in the lane's report): in the game's own descriptors bit 31 = 0
/// always comes with perf_mod 7 and bit 31 = 1 with perf_mod 0 (the bit tells which builder wrote the descriptor, not what
/// a use asks for); and probes on the AMD iGPU 1002:164e, an RDNA2 card of the PC family where the port runs
/// (`lodcnt_probe.rs`, `rl_probe/round4.rs`, test only, raw descriptors): bit 31 = 0 against 1 gives bit-identical texels
/// for sample at explicit LODs, gather, fetch and store through single-level and chain views. A probe on a PC card shows
/// what that family does; it cannot define a PS5 T# field, which is why the ISA table is the first leg.
///
/// The two hardware LOD counter fields, w5 bit 25 (LOD_HDW_CNT_EN) and w6 bits 7:0 (COUNTER_BANK_ID: Mesa
/// `gfx10-rsrc.json` names them; the ISA's Table 45 does not list them) are read and ignored for texel results.
/// They are not without meaning: the counters feed the hardware LOD statistics, which the game reads back on the CPU
/// (eboot 0xad504f). The live engine makes that output from the fixed layout's own feedback (`native_frame::lodfeed`: the card's
/// level of each sample on a counted T#, written to the game's entries at the LOD_STATS packet); a reader without a feedback buffer (a
/// replay) keeps the `lod_stats_not_written` skip. The texel results are measured on the same iGPU through raw
/// descriptors (`lodcnt_probe`, test only): for 8 textures (2D, array, 3D, depth, BC1, BC7; the RGBA16F one has w6 bit 21
/// COMPRESSION_EN set in the driver's own descriptor, the others clear) and a full and a sub-range view, all 2 x 256
/// values of (bit 25, bank) give bit-identical results, twice: in compute with explicit-LOD samples (driver and title
/// samplers, 7 LODs), gathers and fetches, and in pixel-shader draws with implicit-derivative LOD (7 samplers incl. an
/// anisotropic one, 6 screen-space scales, 4 to 6 distinct mips chosen). Controls (dst_sel swap, base level + 1) differ.
/// RDNA2 ISA Table 45 defines w6 bits 9:8 (LLC No-alloc) as cache allocation hints. All four values leave
/// the texels unchanged. Vulkan chooses placement and caching for its own images.
/// Every dword not listed is read whole.
const UNMAPPED: [&[(u32, &str)]; 8] = [
    &[],
    // (w1 bit 29, between FORMAT and WIDTH_LO, is read and ignored with a census line: `INERT`, covdesc2t R3.)
    &[],
    &[(0x3 << 12, "width_hi_gap"), (0x3 << 28, "height_hi_gap"), (1 << 30, "w2_bit30")],
    &[(0x7 << 25, "bc_swizzle")],
    // (w4 bits 15:14 and 31:29 are read and ignored with a census line: `INERT`, covdesc2t R3.)
    &[(1 << 13, "w4_gap")],
    // w5 bits 3:0 ARRAY_PITCH are type dependent (`array_pitch_inert`); bits 23, 24 and 26 stay refused (no row here). Bits 19:8 MIN_LOD_WARN,
    // 30:27 and 31 BIG_PAGE are read and ignored with a census line (`INERT`, covdesc2t R3 and R4).
    &[(0xf, "array_pitch"), ((1 << 23) | (1 << 24) | (1 << 26), "w5_upper")],
    &[(!0x3ff, "w6")],
    &[(!0, "w7")],
];

/// The T# bits read and ignored, each with a census row (covdesc2t R3 and R4, owner G397: a field or bit no AMD text defines is inert, never a refusal,
/// unless a source shows it changes the result): (word, mask, census name). RDNA2 ISA Table 45 and Mesa `gfx10-rsrc.json` (SQ_IMG_RSRC_WORD1/4/5:
/// FORMAT 28:20, WIDTH_LO 31:30, DEPTH 12:0, PITCH_MSB 13, BASE_ARRAY 28:16, PRT_DEFAULT 26, BIG_PAGE 31) list none of w1 bit 29, w4 bits 15:14 and 31:29,
/// w5 bits 30:27. BIG_PAGE (w5 bit 31), best evidence (G391, named): the same name is a cache page-size hint in CB_RMI_GL2_CACHE_CONTROL COLOR_BIG_PAGE,
/// DB_RMI_L2_CACHE_CONTROL Z_BIG_PAGE and GCR_GENERAL_CNTL BIG_PAGE_FILTER_DISABLE (Linux `gc_10_3_0_sh_mask.h`), and PAL `gfx10_sq_ko_reg.h` names it
/// beside the LLC no-alloc hint; Vulkan chooses placement and caching for its own images, so no texel changes. MIN_LOD_WARN (w5 bits 19:8, ISA Table 45
/// "feedback trigger for LOD"): its only outputs are the MIMG LWE status dword and the MODE register's LOD_CLAMPED bit (ISA 3.5). The engine makes
/// neither: a MIMG with LWE = 1 is refused by name before any T# is read (`rdna` `vgprs.rs` `vgpr_mimg_lwe_unsized`: "LWE (no status location in the ISA)"),
/// and `s_getreg_b32` of MODE serves the program's static MODE with LOD_CLAMPED 0 (`rdna` `floatmode.rs` `mode_register`). No program the engine runs can
/// see the field. One mask test per T# use, counted only when the census tool asked.
pub(super) const INERT: [(usize, u32, &str); 6] = [
    (1, 1 << 29, name::NOTED_T_W1_BIT29),
    (4, 0x3 << 14, name::NOTED_T_W4_BITS_15_14),
    (4, 0x7 << 29, name::NOTED_T_W4_BITS_31_29),
    (5, 0xf << 27, name::NOTED_T_W5_BITS_30_27),
    (5, 1 << 31, name::NOTED_T_BIG_PAGE),
    (5, 0xfff << 8, name::NOTED_T_MIN_LOD_WARN),
];

/// The census rows of one T# use: which of `INERT` hold a nonzero bit (bit i of the result is `INERT[i]`), plus bit 6 for ARRAY_PITCH bits the type does
/// not describe (`array_pitch_inert`), bit 7 for a BASE_LEVEL, LAST_LEVEL or MAX_MIP clamped into the chain (`mip_range_clamped`, R8),
/// bit 8 for the HEIGHT of a 1D T# (`noted_t_1d_height`, R6), bit 9 for a FORMAT id no AMD table defines (read as INVALID, R4), bit 10 for a DST_SEL of 3 (read as ONE,
/// R5b) bit 11 for an unbound resource (FORMAT INVALID or undefined, a stand-in image, R3) and bit 12 for a MIN_LOD past a multi-level view (the sampler's clamp, `sampler_lod_floor`). Pure.
pub(super) fn inert_notes(words: &[u32; 8]) -> u16 {
    let mut bits = 0u16;
    for (i, &(w, mask, _)) in INERT.iter().enumerate() {
        bits |= u16::from(words[w] & mask != 0) << i;
    }
    let ty = words[3] >> 28;
    bits |= u16::from(words[5] & array_pitch_inert(ty) != 0) << 6;
    // A BASE_LEVEL, LAST_LEVEL or MAX_MIP the view does not take as stated: the range is clamped into the chain (R8a and R8b, `effective_mips`).
    let t = Tsharp::decode(words);
    if !matches!(ty, 14 | 15) {
        bits |= u16::from(mips_clamped(t.base_level, t.last_level, t.max_mip, longest_side(&t))) << 7;
    }
    // A 1D T# is a height-1 image: its HEIGHT field is not read (R6).
    bits |= u16::from(matches!(ty, 8 | 12) && (words[2] >> 14) & 0x3fff != 0) << 8;
    // A FORMAT id no table defines is read as INVALID (R4); a DST_SEL of 3 is read as ONE (R5b); an INVALID or undefined FORMAT is an unbound resource (R3).
    let format = (words[1] >> 20) & 0x1ff;
    bits |= u16::from(!format_defined(format as u16)) << 9;
    bits |= u16::from((0..4).any(|i| (words[3] >> (3 * i)) & 7 == 3)) << 10;
    bits |= u16::from(is_unbound(words)) << 11;
    // Bit 12: a T# MIN_LOD past a multi-level view, which the sampler clamps (`sampler_lod_floor`, covdesc2t6 R1).
    bits |= u16::from(sampler_lod_floor(words) != 0) << 12;
    bits
}

/// Whether a T# FORMAT id is one an AMD table defines: RDNA2 ISA Table 47 and Mesa `gfx10-rsrc.json` `GFX10_FORMAT` name 0..=77, 128..=154, 156..=182 and 265..=292
/// (160 ids, INVALID is 0); every other id of the nine bits (78..=127, 155, 183..=264, 293..=511) is in no table.
pub(super) fn format_defined(id: u16) -> bool {
    matches!(id, 0..=77 | 128..=154 | 156..=182 | 265..=292)
}

/// Whether a T# is an unbound resource: FORMAT is INVALID (0), which the ISA says is an unbound resource ("INVALID data format ... unbound", and "A resource set to
/// all zeros acts as an unbound texture or buffer (return 0,0,0,0)"), or an id no AMD table defines. The undefined ids are read as INVALID: best evidence (G391),
/// named, since no text says what the hardware does with an id outside Table 47 and the only format meaning it can have is none. Cost: one shift and a range test.
pub(in crate::gpu::native_frame) fn is_unbound(words: &[u32; 8]) -> bool {
    let id = ((words[1] >> 20) & 0x1ff) as u16;
    id == 0 || !format_defined(id)
}

/// Where the 1x1 zero stand-in images of unbound resources live: a range of guest addresses no guest allocation reaches (the top of the 48-bit space the
/// T#'s 40-bit base in 256-byte units spans), one 1 MiB slot for each stand-in (a 64 KiB slice for each of up to 12 layers; an 8-sample plane set for the
/// multisampled ones).
pub(in crate::gpu::native_frame) const UNBOUND_BASE: u64 = 0x7e00_0000_0000;
const UNBOUND_SLOT: u64 = 0x10_0000;
/// 16 TYPE values for each of the four kinds of stand-in (`StandIn`), a read slot and a scratch slot for each.
const UNBOUND_SLOTS: u64 = 128;
/// After them, the NULL stand-ins (covdesc2t4): 16 TYPE values for each of the four kinds, one slot each. A null stand-in names no image: its T# is the words of
/// the spec and the key of the use, and the image store answers it with no image and no view (a Vulkan null descriptor, `ImageStore::null_stand_in`).
const NULL_SLOTS: u64 = 64;

/// What an unbound resource is bound as (covdesc2t3 R3b). Every kind is a 1x1 image whose four selects are the constant 0 (RDNA2 ISA, "A resource set to all zeros acts
/// as an unbound texture or buffer (return 0,0,0,0)"), so every read gives 0,0,0,0 whatever the image holds, and a store lands in the kind's scratch slot, which no
/// read sees:
/// * `Colour`: RGBA8 UNORM (T# format 56), every sample, gather, fetch and store.
/// * `Depth`: R32 float (T# format 22) made as its depth twin (`depth_twin`, D32): the image a depth-comparison sample needs, since Vulkan makes `OpImageSampleDref*` valid on a
///   depth format only (the compare result goes through the view's selects, which are the constant 0: Vulkan "Image Operations" does the depth comparison before the component
///   substitution, so the result is 0,0,0,0 as an unbound resource's read is).
/// * `Uint` and `Sint`: R32 UINT and SINT (T# formats 20 and 21), the 32-bit one-component integer image `OpImageTexelPointer` and the atomics need (Vulkan, SPIR-V environment
///   appendix "Image Format"): an atomic with no returned value changes nothing a read can see, since its image is never read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) enum StandIn {
    Colour = 0,
    Depth = 1,
    Uint = 2,
    Sint = 3,
}

impl StandIn {
    fn format(self) -> u32 {
        match self {
            StandIn::Colour => 56,
            StandIn::Depth => 22,
            StandIn::Uint => 20,
            StandIn::Sint => 21,
        }
    }

    /// The kind whose stand-in holds `base`, or None for any other address.
    pub(in crate::gpu::native_frame) fn of_base(base: u64) -> Option<StandIn> {
        if is_null_stand_in(base) {
            return Some(match (base - UNBOUND_BASE) / UNBOUND_SLOT - UNBOUND_SLOTS {
                0..=15 => StandIn::Colour,
                16..=31 => StandIn::Depth,
                32..=47 => StandIn::Uint,
                _ => StandIn::Sint,
            });
        }
        if !is_unbound_base(base) {
            return None;
        }
        Some(match (base - UNBOUND_BASE) / UNBOUND_SLOT / 32 {
            0 => StandIn::Colour,
            1 => StandIn::Depth,
            2 => StandIn::Uint,
            _ => StandIn::Sint,
        })
    }

    /// Whether a use of the kind's scratch slot reads it: an integer (atomic) stand-in is only ever bound for atomics that return no value (`stagedecode::bound_image_words`),
    /// so a use that is not a texel read (`other` is the atomic) reads nothing.
    pub(in crate::gpu::native_frame) fn scratch_read(self, uses: ImageUses) -> bool {
        match self {
            StandIn::Uint | StandIn::Sint => uses.sample || uses.gather || uses.fetch,
            // (A size or LOD query of the stand-in is still a use of it: the shape it answers is the stand-in's, not what the PS5 gives an unbound resource.
            // Unchanged from before; a packed store is a store and reads nothing.)
            _ => uses.reads_texels() || uses.queries_shape(),
        }
    }
}

/// Whether `base` is one of the stand-in images of unbound resources.
pub(in crate::gpu::native_frame) fn is_unbound_base(base: u64) -> bool {
    base >= UNBOUND_BASE && base < UNBOUND_BASE + UNBOUND_SLOT * UNBOUND_SLOTS
}

/// Whether `base` is the scratch stand-in a store to an unbound resource lands in (never read: the console drops the stores).
pub(in crate::gpu::native_frame) fn is_unbound_scratch(base: u64) -> bool {
    is_unbound_base(base) && (base - UNBOUND_BASE) / UNBOUND_SLOT & 1 == 1
}

/// Whether `base` is one of the NULL stand-ins of unbound resources (`unbound_null_words_of`): a T# of such a base is bound as a Vulkan null descriptor, never as an image
/// (no surface, no layout, no barrier, no ledger entry).
pub(in crate::gpu::native_frame) fn is_null_stand_in(base: u64) -> bool {
    base >= UNBOUND_BASE + UNBOUND_SLOT * UNBOUND_SLOTS && base < UNBOUND_BASE + UNBOUND_SLOT * (UNBOUND_SLOTS + NULL_SLOTS)
}

/// The surface a NULL stand-in T# is bound as (covdesc2t4): no image and no view, only the T#'s base (the mark `Surface::is_null`), Vulkan format and one texel of extent. None for any
/// other T#. The device must offer robustness2 `nullDescriptor` (`crate::gpu::vk::null_descriptor`); without it the use is the named refusal `texture_null_descriptor_unavailable`
/// (G372: the device's reported feature, a named stop when absent). Cost: one range test per image use; a compare and a format lookup for a null one; no device work.
pub(in crate::gpu::native_frame) fn null_stand_in(tsharp: &[u32; 8]) -> Result<Option<Surface>, &'static str> {
    let t = Tsharp::decode(tsharp);
    if !is_null_stand_in(t.base) {
        return Ok(None);
    }
    if !crate::gpu::vk::null_descriptor() {
        return Err(name::TEXTURE_NULL_DESCRIPTOR);
    }
    let s = texture_spec(tsharp)?;
    Ok(Some(Surface {
        base: t.base,
        image: vk::Image::null(),
        view: vk::ImageView::null(),
        format: s.format,
        extent: vk::Extent3D { width: 1, height: 1, depth: 1 },
        aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR,
    }))
}

/// The NULL stand-in T# a scratch stand-in's T# stands in for (unit FL item 3): the words of [`unbound_null_words_of`] of the same kind, TYPE and depth
/// (the spec, the number class and the translation are the scratch's own, only the base moves into the null range). None for any T# that is not a scratch
/// stand-in's. Pure.
pub(in crate::gpu::native_frame) fn scratch_null_twin(words: &[u32; 8]) -> Option<[u32; 8]> {
    let base = Tsharp::decode(words).base;
    if !is_unbound_scratch(base) {
        return None;
    }
    // (`stand_in_words` puts TYPE in bits 31:28 of word 3 and depth - 1 in word 4.)
    Some(unbound_null_words_of(StandIn::of_base(base)?, words[3] >> 28, words[4].checked_add(1)?))
}

/// What a use of a scratch stand-in that asks the image's SHAPE (a size or LOD query, no texel read) is bound as (unit FL item 3; DC's kept refusal).
/// A scratch stand-in is a 1x1 image whose shape is not the unbound resource's, and no source says what the PS5 gives for the shape of an unbound
/// resource; the PC way is the one the load already takes: the Vulkan null descriptor (VK_EXT_robustness2 `nullDescriptor`: a load or a query of a null descriptor
/// is well defined and returns zero, a store and an atomic write nothing), the same stand-in `bound_image_words` gives a store beside a load. `null_offered` is the device's
/// report (`crate::gpu::vk::null_descriptor`; a made-up report in a test). Ok(Some(words)) the null twin's T# to bind; Ok(None) not a use this decides (the caller goes on
/// as before); Err the named refusal `texture_unbound_storage_read` where the device does not offer `nullDescriptor`. Pure.
pub(in crate::gpu::native_frame) fn scratch_query_route(words: &[u32; 8], uses: ImageUses, null_offered: bool) -> Result<Option<[u32; 8]>, &'static str> {
    let Some(twin) = scratch_null_twin(words) else { return Ok(None) };
    let kind = StandIn::of_base(Tsharp::decode(words).base);
    if !(uses.queries_shape() && !uses.reads_texels() && kind.is_some_and(|kind| kind.scratch_read(uses))) {
        return Ok(None);
    }
    if null_offered { Ok(Some(twin)) } else { Err(name::TEXTURE_UNBOUND_STORAGE_READ) }
}

/// The T# of the colour stand-in of an unbound resource: [`unbound_words_of`] for `StandIn::Colour`.
pub(in crate::gpu::native_frame) fn unbound_words(ty: u32, depth: u32, written: bool) -> [u32; 8] {
    unbound_words_of(StandIn::Colour, ty, depth, written)
}

/// The T# of the stand-in an unbound resource is bound as: a 1x1 (one layer, or six for a cube, twelve for a cube array) one level image of the format of `kind`, of the
/// TYPE `ty` and `depth` (the shader's own dimension), whose four selects are all 0 (the constant zero: RDNA2 ISA Table 45 DST_SEL, 0 is 0), so every read is
/// 0,0,0,0 whatever the image holds, as an unbound resource returns. A store lands in the scratch slot, never in the one a read uses. A multisampled TYPE (14, 15) is the
/// one of 8 samples (LAST_LEVEL and MAX_MIP the log2, `msaaimg::samples_of_tsharp`): every sample index 0..8 reads zero. Pure.
pub(in crate::gpu::native_frame) fn unbound_words_of(kind: StandIn, ty: u32, depth: u32, written: bool) -> [u32; 8] {
    stand_in_words(kind, ty, depth, (kind as u64 * 16 + u64::from(ty)) * 2 + u64::from(written))
}

/// The T# of the NULL stand-in of an unbound resource (covdesc2t4): the words of [`unbound_words_of`] of `kind`, `ty` and `depth` (so the spec, the number class and the
/// translation are the stand-in's), at a base of the null range (`is_null_stand_in`). The device binds no image for it but a robustness2 null descriptor (Vulkan,
/// VK_EXT_robustness2 `nullDescriptor`: (Vulkan VK_EXT_robustness2: accesses to null descriptors are well defined; a load gives zero, a store and an atomic write nothing)), which is what the ISA says an
/// unbound resource does (RDNA2 ISA 8.1.4: an invalid T# returns zeros and writes nothing), for every use: a store beside a load, a returning atomic, a comparison of any
/// dimension. Pure.
pub(in crate::gpu::native_frame) fn unbound_null_words_of(kind: StandIn, ty: u32, depth: u32) -> [u32; 8] {
    stand_in_words(kind, ty, depth, UNBOUND_SLOTS + kind as u64 * 16 + u64::from(ty))
}

fn stand_in_words(kind: StandIn, ty: u32, depth: u32, slot: u64) -> [u32; 8] {
    let base = UNBOUND_BASE + slot * UNBOUND_SLOT;
    // A 1x1 resource of one level, RESOURCE_LEVEL set (w2 bit 31), in the 64 KiB S swizzle mode (9) (a 1D T# takes only the modes of its mask,
    // `one_d_swizzle_mode`, and a multisampled one the Z_X of `MsaaLayout::for_game`: 64 KiB Z_X, 24).
    let msaa = matches!(ty, 14 | 15);
    let sw = if matches!(ty, 8 | 12) || msaa { 24 } else { 9 };
    let (last_level, max_mip) = if msaa { (3, 3 << 4) } else { (0, 0) };
    [(base >> 8) as u32, (kind.format() << 20) | (base >> 40) as u32, 1 << 31, (sw << 20) | (ty << 28) | (last_level << 16), depth - 1, max_mip, 0, 0]
}

/// The ARRAY_PITCH bits (w5 bits 3:0) the T# type does not describe, read and ignored (RDNA2 ISA Table 45 bits 163:160: "array pitch for quilts ...
/// 8..15 reserved"; "For 3D, bit 0 indicates SRV or UAV"; Mesa `ac_descriptors.c` "ARRAY_PITCH is only meaningful for 3D images, 0 means SRV, 1 means
/// UAV"). The field is described for the array types only (11, 12, 13, 15: a quilt, refused by name when nonzero: no source gives a quilt layout) and,
/// bit 0, for a 3D T# (SRV or UAV); for 1D (8), 2D (9) and 2D MSAA (14) it is not described, and 3D bits 3:1 are not described. Every other type value is
/// refused by its own name, so its bits stay named too.
pub(super) fn array_pitch_inert(ty: u32) -> u32 {
    match ty {
        8 | 9 | 14 => 0xf,
        10 => 0xe,
        _ => 0,
    }
}

/// The ARRAY_PITCH bit a rule of the decode reads: bit 0 of a 3D T#, SRV (0) or UAV (1) (`volume_uav`); not refused, not counted.
pub(super) fn array_pitch_read(ty: u32) -> u32 {
    u32::from(ty == 10)
}

/// Whether a 3D T# is a UAV view (RDNA2 ISA Table 45 bits 163:160, ARRAY_PITCH: "For 3D, bit 0 indicates SRV or UAV ... 1: UAV (base_array and depth are first
/// and last layer in view, and w.r.t. mip level specified)"; Mesa `ac_descriptors.c` "ARRAY_PITCH is only meaningful for 3D images, 0 means SRV, 1 means UAV"). The
/// view is a window of slices BASE_ARRAY..=DEPTH of the one level the T# names. `texture_3d_view` decides what the engine makes of it (covdesc2t R7).
pub(super) fn volume_uav(t: &Tsharp) -> bool {
    t.ty == 10 && t.raw[5] & 1 != 0
}

/// The refusal of a 3D UAV T# the engine cannot make a view of (covdesc2t R7, covdesc2t2 R7b). RDNA2 ISA Table 45 bits 163:160: "UAV (base_array and depth are
/// first and last layer in view, and w.r.t. mip level specified)"; Mesa `ac_descriptors.c`: "In UAV mode, BASE_ARRAY is the first slice and DEPTH is the last
/// slice of the bound level" and "The hw doesn't need to know the total number of layers". So the T# states the window of slices of the one bound level and nothing of
/// the volume's own depth. The address of a slice of one level does not depend on the volume's depth (the pitch and height are the level's, `NativeLayout::for_game_3d`),
/// so:
/// * level 0 (BASE_LEVEL 0), whatever the chain (MAX_MIP: a storage view reads BASE_LEVEL only, ISA "largest miplevel in resource view"): the image holds the slices
///   0..=DEPTH of that one level (`TextureSpec::levels` is 1 for a storage use). A window from slice 0 is the plain 3D view of it; a window from BASE_ARRAY above 0 is a
///   sliced view (`VkImageViewSlicedCreateInfoEXT`, storage only, device feature `imageSlicedViewOf3D` enabled when offered, `sliced`): coordinates in the shader are
///   relative to the first slice, as the hardware adds BASE_ARRAY (the array T#'s rule), and an access past the window is out of bounds and dropped (Vulkan robustness; the
///   T#'s DEPTH is its last slice). Without the feature, or for a sampled use (a sampled view has no slice window in Vulkan), a window above slice 0 is
///   `texture_3d_slice_view_unavailable`; a chain on a sampled use stays `texture_3d_uav_depth_unknown` (no source gives the sampled result of a UAV T#).
/// * a level above 0: the byte offset of that level depends on the volume's depth at level 0 (3D mip levels are laid one after another and each is `depth >> level` deep),
///   which no field of the T# holds (the DEPTH field is the bound level's last slice, ISA and Mesa above; no AMD text gives another rule): the PS5's result needs a
///   number nothing carries, so it stays `texture_3d_uav_depth_unknown` (sources read: RDNA2 ISA Table 45 and 8.2, Mesa `ac_descriptors.c`, PAL `gfx10_sq_ko_reg.h`).
/// Cost: a few compares per 3D T#.
pub(super) fn volume_uav_refusal(t: &Tsharp, storage: bool, sliced: bool) -> Option<&'static str> {
    if !volume_uav(t) {
        None
    } else if t.base_level != 0 || (t.max_mip != 0 && !storage) {
        Some(name::TEXTURE_3D_UAV_DEPTH)
    } else if t.base_array != 0 && !(storage && sliced && t.base_array < t.depth) {
        Some(name::TEXTURE_3D_SLICE_VIEW)
    } else {
        None
    }
}

/// The slice window of a 3D UAV T# that a sliced view makes (offset, count), or (0, 0) for the whole image (a window from slice 0 is the plain 3D view of the
/// image holding exactly those slices). `depth` is the T#'s DEPTH + 1 (`Tsharp::depth`). A window whose first slice is past its last holds no slice: no view
/// can be made of it (a sliced view needs `sliceCount` of at least 1), so it is `texture_3d_slice_view_unavailable` (`volume_uav_refusal`).
pub(super) fn volume_window(t: &Tsharp) -> (u32, u32) {
    if volume_uav(t) && t.base_array != 0 && t.base_array < t.depth { (t.base_array, t.depth - t.base_array) } else { (0, 0) }
}

/// The T# of a volume of `depth` slices at level 0 and `levels` levels that a 3D UAV T# of a level above 0 names (covdesc2t4): the volume's own depth and chain, the T#'s base level
/// as the view's one level, the T# an SRV of the volume would be (base array 0, SRV). Pure.
fn volume_level_words(tsharp: &[u32; 8], t: &Tsharp, depth: u32, levels: u32) -> [u32; 8] {
    let mut w = *tsharp;
    w[4] = (w[4] & !(0x1fff | (0x1fff << 16))) | (depth - 1);
    w[5] = (w[5] & !(1 | (0xf << 4))) | ((levels - 1).min(15) << 4);
    w[3] = (w[3] & !(0xf << 16)) | (t.base_level << 16);
    w
}

// (w6 bits 31:15 and w7 are listed above and not refused: the DCC and compressed-write fields, `unread_fields`.)

/// T# word 6 bit 21: delta colour compression on (RDNA2 ISA Table 45, "compression enable"). DCC is lossless, so a
/// texture fetch returns the values written; with it set, the DCC fields (w6 bits 15 and up, all of w7) are read.
pub const DCC_ENABLE: u32 = 1 << 21;

/// T# word 6 bit 20: "Write compression enable: Enable compressed writes from shader" (RDNA2 ISA Table 45, bit 212).
const WRITE_COMPRESS_ENABLE: u32 = 1 << 20;

pub(super) fn guest_compression_enabled(words: &[u32; 8]) -> bool {
    words[6] & DCC_ENABLE != 0
}

/// T# word 6 bit 22: "Alpha is on MSB" (RDNA2 ISA Table 45, bit 214: "Set to 1 if the surface's component swap is not reversed
/// (DCC)"). Read by the DCC texture clear for a mixed code (`metaclear::dcc_clear_view`); the other bits of the DCC fields stay unread.
pub const DCC_ALPHA_ON_MSB: u32 = 1 << 22;

/// The first nonzero unread T# bit, as (field name, bits). For the rows; the refusal itself is [`name::TEXTURE_WORDS`].
pub fn unread_field(words: &[u32; 8]) -> Option<(&'static str, u32)> {
    unread_fields(words).next()
}

fn unread_fields(words: &[u32; 8]) -> impl Iterator<Item = (&'static str, u32)> {
    let mut words = *words;
    // w6 bits 31:15 and all of w7 are the T#'s DCC and compressed-write fields: RDNA2 ISA Table 45 bits 207 to 255 ("Maximum uncompressed block size
    // used for compressed shader writes", "Maximum compressed block size used for compressed shader writes", "Meta Pipe Aligned: Maintains pipe
    // alignment in metadata addressing (DCC and tiling)", "Write compression enable: Enable compressed writes from shader", "Compression Enable:
    // enable delta color compression (DCC)", "Alpha is on MSB ... (DCC)", "Color Transform ... (DCC)", "Meta Data Address: Upper bits of meta-data
    // address (DCC)"). Mesa writes them only for a DCC surface: `ac_build_gfx10_texture_descriptor` (the block sizes and ALPHA_IS_ON_MSB only
    // `if (state->dcc_enabled)`) and `ac_set_mutable_tex_desc_fields` (COMPRESSION_EN, META_PIPE_ALIGNED, META_DATA_ADDRESS_LO, WRITE_COMPRESS_ENABLE
    // and word 7 only `else if (meta_va)`, with COMPRESSION_EN set in the same statement). With COMPRESSION_EN set they are read (the DCC path); with it
    // clear the surface has no metadata, there is nothing compressed for the fields to describe, and Vulkan has no such state: they are
    // not read either way (covdesc R8). Bits 14:10 stay refused in both cases (no source lists 14:11; ITERATE_256 at 10 is an MSAA depth
    // compression property this decode does not take). WRITE_COMPRESS_ENABLE (bit 20) with COMPRESSION_EN clear stays refused: a compressed
    // shader write is a write property the depth plane check names (`fixm5depth`, `TEXTURE_DEPTH_COMPRESSED_STORE`), not a DCC read field.
    let write_compress = if words[6] & DCC_ENABLE == 0 { words[6] & WRITE_COMPRESS_ENABLE } else { 0 };
    words[6] = (words[6] & 0x7fff) | write_compress;
    words[7] = 0;
    // w4 bit 13 is PITCH_MSB, read for a linear 2D T# only (`linearpitch`); anywhere else it is the unread gap.
    if linearpitch::reads_pitch_msb(&words) {
        words[4] &= !linearpitch::PITCH_MSB;
    }
    // w5 bits 3:0 ARRAY_PITCH: read and ignored for the types that do not describe it (`array_pitch_inert`).
    words[5] &= !(array_pitch_inert(words[3] >> 28) | array_pitch_read(words[3] >> 28));
    words.into_iter().zip(UNMAPPED).flat_map(|(word, fields)| {
        fields.iter().filter_map(move |&(mask, field)| (word & mask != 0).then_some((field, word & mask)))
    })
}

fn observe_unread_fields(words: [Option<u32>; 8], watch: impl super::super::issue::allwhy::what_if::wifrange::Watch) {
    use super::super::issue::allwhy::what_if::{Outcome as O, wifrange::RangeRule as R};
    let watch = watch.predicate("tsharp::unread_fields");
    let compressed = words[6].map(|w| w & DCC_ENABLE != 0);
    let reads_pitch = words[3].map(linearpitch::reads_pitch_msb_word);
    let pitch_type = words[3].map(|w| w >> 28);
    let mut part = 0;
    for (index, fields) in UNMAPPED.iter().enumerate() {
        for &(mask, _) in *fields {
            // Some sites read different fields of the same word in these
            // forms. Preserve the selector before projecting the mask.
            let (definite, possible) = match index {
                4 if mask & linearpitch::PITCH_MSB != 0 => match reads_pitch {
                    Some(true) => (mask & !linearpitch::PITCH_MSB, mask & !linearpitch::PITCH_MSB),
                    Some(false) => (mask, mask),
                    None => (mask & !linearpitch::PITCH_MSB, mask),
                },
                // (covdesc R8: the DCC fields are not read with COMPRESSION_EN set or clear, `unread_fields`; WRITE_COMPRESS_ENABLE still
                // refuses with it clear.)
                6 => match compressed {
                    Some(true) => (mask & 0x7fff, mask & 0x7fff),
                    Some(false) => (mask & (0x7fff | WRITE_COMPRESS_ENABLE), mask & (0x7fff | WRITE_COMPRESS_ENABLE)),
                    None => (mask & 0x7fff, mask & (0x7fff | WRITE_COMPRESS_ENABLE) & !DCC_ENABLE),
                },
                7 => (0, 0),
                // (covdesc2t R3/R7: ARRAY_PITCH is read and ignored for the types that do not describe it.)
                5 if mask == 0xf => match pitch_type {
                    Some(ty) => (mask & !(array_pitch_inert(ty) | array_pitch_read(ty)), mask & !(array_pitch_inert(ty) | array_pitch_read(ty))),
                    None => (0, mask),
                },
                _ => (mask, mask),
            };
            let value = words[index];
            let outcome = match value {
                _ if possible == 0 => O::NotApplicable("word_used_by_descriptor_form"),
                Some(w) if w & definite != 0 => O::Exact(false),
                Some(w) if w & possible == 0 => O::Exact(true),
                None if possible == definite => O::MaskEqual { mask: definite, expected: 0 },
                _ => {
                    // The only shape-dependent masks are PITCH_MSB and the
                    // DCC payload. Quantify both selector branches. DCC is
                    // outside the masks being compared, so a missing word 6
                    // may supply the selector and either mask value.
                    for (branch, mask) in [definite, possible].into_iter().enumerate() {
                        let outcome = value.map_or_else(|| {
                            if mask == 0 { O::Finite { encodings: 1, pass_bits: 1 } }
                            else { O::MaskEqual { mask, expected: 0 } }
                        }, |w| O::Exact(w & mask == 0));
                        let form = match index {
                            4 => ["linear_2d_pitch", "not_linear_2d_pitch"],
                            5 => ["type_without_array_pitch", "type_describes_array_pitch"],
                            _ => ["compression_enabled", "compression_disabled"],
                        };
                        watch.record(R::ImageBits, 2 * part + branch as u8, outcome,
                            value.map(|w| u64::from(w & mask)), Some(form[branch]));
                    }
                    part += 1;
                    continue;
                }
            };
            watch.record(R::ImageBits, 2 * part, outcome, value.map(|w| u64::from(w & possible)), Some(name::TEXTURE_WORDS));
            part += 1;
        }
    }
}

/// T# word 6 bit 19, `Meta Pipe Aligned` (RDNA2 ISA Table 45, bit 211): the metadata keeps pipe alignment.
pub const DCC_PIPE_ALIGNED: u32 = 1 << 19;

/// The metadata a T# with `Compression Enable` names: its guest base and byte size, or why the size is not proven. The base
/// is the T#'s `Meta Data Address` (ISA Table 45, bits 255:216, address bits 47:8: word 6 bits 31:24 are its low byte, word 7
/// the rest). The size is addrlib's `HwlComputeDccInfo` (`dccextent::dcc_extent`, checked against the game's own fills: 3840x2160
/// RGBA16F = 0x48000, 1920x1080 RGBA16F of four levels = 0x1d000) for the allocation the T# describes: a one-sample thin
/// 2D resource of `levels` mip levels (T# MAX_MIP, the resource's count) and `layers` array slices, in a
/// render-target-optimized X mode (4 KiB or 64 KiB), pipe aligned or not (T# `Meta Pipe Aligned`). The mips the texel layout
/// keeps in its tail (`MipLayout::tail`) are addrlib's `firstMipIdInTail`. A volume, a compressed or depth format, a view that
/// or a chain whose size the T# does not prove (MAX_MIP 0 with a view above level 0) is `target_meta_extent_unproven`. A view that starts above level 0 names the
/// same metadata: WIDTH and HEIGHT are of mip 0 (ISA Table 45) and the Meta Data Address is the allocation's, whatever BASE_LEVEL is (Mesa `ac_descriptors.c`
/// `ac_set_mutable_tex_desc_fields`: `meta_va = va + meta_offset`, and only for gfx6..8 `+ dcc_level[base_level].dcc_offset`; covdesc2t2 R24). The T# has no
/// META_LINEAR bit. A new texture needs an exact fill. A held one may also match a previously placed plane and its block grid.
pub fn texture_dcc_meta(s: &TextureSpec) -> Result<(u64, u64), &'static str> {
    let t = &s.t;
    if !s.dcc || s.dim == Dim::D3 || is_compressed(s.format) || vkformat::is_depth_stencil(s.format) {
        return Err(metaclear::name::EXTENT_UNPROVEN);
    }
    texture_dcc_extent(t, s.layers, s.levels, || format_table::aspect_bytes(s.format, vk::ImageAspectFlags::COLOR), || s.layout.as_ref().ok().map(dcc_tail))
}

/// Resolve the image the clear would initialize, including the bytes outside
/// the sampled view. The metadata geometry describes single-sample images.
pub(crate) fn texture_clear_request(s: &TextureSpec) -> Result<TextureClearRequest, &'static str> {
    let (base, len) = texture_dcc_meta(s)?;
    let layout = s.layout.as_ref().map_err(|_| metaclear::name::EXTENT_UNPROVEN)?;
    if s.samples != 1 || layout.mips.len() != s.levels as usize || s.depth != 1 {
        return Err(metaclear::name::EXTENT_UNPROVEN);
    }
    let plane = GuestRange {
        base: s.t.base,
        len: layout.slice_size.checked_mul(u64::from(s.layers)).ok_or(metaclear::name::EXTENT_UNPROVEN)?,
    };
    let metadata_bytes = GuestRange { base, len };
    super::super::resource::checked_end(plane)?;
    super::super::resource::checked_end(metadata_bytes)?;
    Ok(TextureClearRequest {
        words: s.t.raw,
        plane,
        metadata_bytes,
        format: s.format,
        descriptor_format: s.t.format,
        alpha_on_msb: s.t.raw[6] & DCC_ALPHA_ON_MSB != 0,
        channels: s.chan,
    })
}

/// Integration connects the lifetime planner and the one resource history.
/// A plan must include E's current clear receipt before D can create the
/// replacement. None continues the existing reshape path.
pub(in crate::gpu::native_frame) trait TextureLifetime<D: ImageDiagnostics> {
    fn clear(
        &mut self,
        images: &NativeImages<D>,
        io: &Io<'_>,
        spec: &TextureSpec,
        request: TextureClearRequest,
        uses: ImageUses,
    ) -> Result<Option<LifetimeClear>, &'static str>;

    fn decide(
        &mut self,
        images: &NativeImages<D>,
        spec: &TextureSpec,
        clear: &LifetimeClear,
    ) -> Result<ViewDecision, &'static str>;

    /// Create empty native storage, record the exact clear, and publish full
    /// coverage through A/B/C. Revalidate the receipt at commit. H/J retire
    /// old owners only on success, keeping all prior GPU readers alive.
    fn initialize(
        &mut self,
        images: &mut NativeImages<D>,
        io: &mut Io<'_>,
        spec: &TextureSpec,
        clear: LifetimeClear,
    ) -> Result<(), &'static str>;
}

type InstalledTextureLifetime<D> = Box<dyn TextureLifetime<D> + Send + Sync>;

use crate::gpu::native_frame::resource as history;
use history::AliasInvalidation as _;
use metaclear::{ClearBacking, ClearProducer, OrderedClearFill};

/// The strict refusal of a fast-cleared plane whose producer is not proven (`NativeImages::clear_plane_unproven`).
const CLEAR_PLANE_PRODUCER_UNPROVEN: &str = "resource_clear_plane_producer_unproven";
/// G487 carry (unit N22-KD): the name a live call gives where strict gives `CLEAR_PLANE_PRODUCER_UNPROVEN`. It is the owed-read note of the command
/// (`stand_in:` and this name, drained by the consumer's `take_stand_ins`) and the one count of the status row. As an error it only tells
/// `bind_ordered_texture_lifetime` that the receipt route ended and the ordinary bind goes on; it is never given to the game's command.
pub(super) const CLEAR_PLANE_PRODUCER_CARRIED: &str = "resource_clear_plane_producer_carried";
/// G487 carry: the clear-plane producer proofs a live call went past since boot. For the status row.
pub static CLEAR_PLANE_PRODUCER_CARRIED_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct ClearCapture {
    fill: issue::seam::RecordedFill,
    operation: history::Operation,
    plane: Vec<ClearBacking>,
    metadata: Vec<ClearBacking>,
    writers: Vec<history::Operation>,
    cuts: Vec<history::Invalidation>,
}

struct StagedTextureClear {
    entry: Entry,
    previous: Option<vk::Image>,
    request: TextureClearRequest,
    destination: history::Region,
    proof: history::LifetimeClear,
    cuts: Vec<history::Invalidation>,
    writes: Vec<history::RecordedWrite>,
}

/// Run the transfer between the two image-store visits. The live store can
/// take its mutex separately for each visit. The recorder and order service
/// can also take that mutex.
pub(crate) fn bind_ordered_texture_lifetime(
    io: &mut Io<'_>, words: &[u32; 8], write: bool, uses: ImageUses,
    at: compute::At, ordinal: u32, cpu: &dyn history::CpuWriteHistory,
    mut visit: impl FnMut(&mut dyn FnMut(&mut NativeImages<NoDiag>) -> Result<(), &'static str>) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    if words[6] & DCC_ENABLE == 0 || uses.compared {
        return Ok(());
    }
    let mut pending = None;
    visit(&mut |images| {
        if images.refills.meta.is_empty() {
            return Ok(());
        }
        let spec = images.spec_face(words, uses, write)?;
        if is_unbound_base(spec.t.base) || storage_view_refusal(&spec, write).is_some()
            || images.facts(spec.t.base).is_some_and(|held| reads_depth_plane(&held, &spec))
            || images.active.surfaces.get(&spec.t.base).is_none_or(|entry| {
                family_of(entry) == family_of_spec(&spec) && entry.layers == spec.layers
            })
        {
            return Ok(());
        }
        let Ok(request) = texture_clear_request(&spec) else { return Ok(()) };
        if let Some(fill) = images.lifetime_metadata_fill(request.metadata_bytes)? {
            pending = Some((spec, request, fill));
        }
        Ok(())
    })?;
    let Some((spec, request, fill)) = pending else { return Ok(()) };
    let op = io.rec.write_claims()?.operation(at, ordinal)?;
    let access = history::Access::Gpu { op, usage: Use::TransferDst };
    let mut capture = None;
    // G487 carry: a fill that changed under the receipt (`resource_clear_fill_changed`) ends the receipt route, never the bind: the ordinary bind goes on and takes the
    // metadata as the game's memory and the held fills have it now (`carry_keys_start`). Nothing was staged or recorded before the checks that set this.
    let mut receipt_ended = false;
    visit(&mut |images| {
        let spans = [request.plane, request.metadata_bytes].map(clear_region);
        let plane = images.resource_backing(io.arena, spans[0])?;
        let metadata = images.resource_backing(io.arena, spans[1])?;
        let observed = match images.capture_clear(request, fill, access, &plane, &metadata) {
            Err(changed) if images.stand.carry && changed == refill::dcckeys::why::CLEAR_FILL_CHANGED => {
                receipt_ended = true;
                return Ok(());
            }
            // G487 carry: a plane whose producer is not proven (host bytes, unknown or pending contents) ends the receipt route the same way; counted by `clear_plane_unproven`.
            Err(carried) if carried == CLEAR_PLANE_PRODUCER_CARRIED => {
                receipt_ended = true;
                return Ok(());
            }
            other => other?,
        };
        let mut cuts = Vec::new();
        images.with_resource_alias_plan(|aliases| aliases.lifetime_cuts(io.arena, &spans[..1], &mut cuts))?;
        if cuts != observed.cuts {
            return Err("resource_version_changed");
        }
        capture = Some(observed);
        Ok(())
    })?;
    if receipt_ended {
        return Ok(());
    }
    let capture = capture.ok_or("resource_clear_producer_missing")?;
    let ordered = capture.prove(request, access, cpu, io.arena.queue_order()?)?;
    let mut staged = None;
    let mut clear = None;
    let mut ordered = Some(ordered);
    visit(&mut |images| {
        if !images.clear_fill_matches(request, fill)? {
            if images.stand.carry {
                receipt_ended = true;
                return Ok(());
            }
            return Err("resource_clear_fill_changed");
        }
        let proof = ordered.take().ok_or("resource_clear_lifetime_mismatch")?
            .finish(images.image_content_history())?;
        match images.stage_texture_clear(&spec, request, &proof, &capture.cuts) {
            Ok(done) => staged = Some(done),
            // G487 carry: no image version holds the plane (`plan_texture_clear`): the receipt route ends, the ordinary bind takes the plane as the memory holds it.
            // Nothing was recorded (`stage_texture_clear` buried its entry).
            Err(carried) if carried == CLEAR_PLANE_PRODUCER_CARRIED => {
                receipt_ended = true;
                return Ok(());
            }
            Err(why) => return Err(why),
        }
        clear = Some(proof);
        Ok(())
    })?;
    if receipt_ended {
        return Ok(());
    }
    let (Some(staged), Some(clear)) = (staged, clear) else { return Err("resource_clear_lifetime_missing") };
    let mut provider = OrderedTextureLifetime { staged: Some(staged), clear: Some(clear), cpu, fill };
    let result = provider.staged.as_mut().unwrap().record(io.rec, provider.clear.as_ref().unwrap());
    let result = result.and_then(|()| visit(&mut |images| {
        let clear = provider.clear(images, io, &spec, request, uses)?
            .ok_or("resource_clear_lifetime_missing")?;
        let decision = provider.decide(images, &spec, &clear)?;
        clear.value_for(request, decision)?;
        provider.initialize(images, io, &spec, clear)
    }));
    if let Some(staged) = provider.staged.take() {
        let mut entry = Some(staged.entry);
        visit(&mut |images| {
            if let Some(entry) = entry.take() {
                images.bury(entry);
            }
            Ok(())
        })?;
    }
    result
}

fn clear_region(bytes: GuestRange) -> history::Region {
    history::Region { resource: history::Resource::Host, bytes, rect: None, z: None, samples: None }
}

impl ClearCapture {
    fn prove(
        &self, request: TextureClearRequest, access: history::Access,
        cpu: &dyn history::CpuWriteHistory, order: &dyn history::QueueOrder,
    ) -> Result<OrderedClearFill, &'static str> {
        OrderedClearFill::prove(request, Some(ClearProducer {
            fill: self.fill, operation: self.operation, plane: &self.plane,
            metadata: &self.metadata, plane_writers: &self.writers,
        }), access, cpu, order)
    }
}

impl NativeImages<NoDiag> {
    fn stage_texture_clear(
        &mut self, spec: &TextureSpec, request: TextureClearRequest,
        clear: &LifetimeClear, cuts: &[history::Invalidation],
    ) -> Result<StagedTextureClear, &'static str> {
        let previous = self.color_replacement_owner(request.plane)?;
        let layout = spec.layout.as_ref().map_err(|why| why.name())?;
        // History's write declaration represents one mip. Shared mip tails
        // need a transaction that can publish overlapping logical mips.
        if spec.levels != 1 || layout.level_bytes(0) != Some((0, layout.slice_size)) {
            return Err(metaclear::name::EXTENT_UNPROVEN);
        }
        let plan = Plan {
            base: spec.t.base, format: spec.format, width: spec.t.width, height: spec.t.height,
            levels: spec.levels, layers: spec.layers, sw_mode: spec.t.sw_mode,
            cube: matches!(spec.dim, Dim::Cube | Dim::CubeArray),
            volume: false, depth: 1, samples: spec.samples, made: Made::Texture,
            layout: spec.layout.clone(), slice_extent: Some(layout.slice_size),
            start_hole: None, stencil_hole: false,
            depth_layout: None, stencil_plane: None, view: None, dcc_saved: false, dcc_clear: None,
            skip_layers: 0, locations: false,
        };
        let (entry, destination) = self.make_empty_color_lifetime(plan, Purpose::Sampled, Arc::from([request.metadata_bytes]))?;
        let result = self.plan_texture_clear(destination, request, clear, cuts);
        match result {
            Ok(proof) => Ok(StagedTextureClear {
                entry, previous, request, destination, proof, cuts: cuts.to_vec(), writes: Vec::new(),
            }),
            Err(why) => {
                self.bury(entry);
                Err(why)
            }
        }
    }

    fn plan_texture_clear(
        &self, destination: history::Region, request: TextureClearRequest,
        clear: &LifetimeClear, cuts: &[history::Invalidation],
    ) -> Result<history::LifetimeClear, &'static str> {
        let history::Resource::Image { id, .. } = destination.resource else {
            return Err("resource_clear_lifetime_mismatch");
        };
        let requested = self.image_content_history().layout(id, vk::ImageAspectFlags::COLOR)?;
        let inputs = clear.inputs();
        let runs: Vec<_> = inputs.plane.iter().map(|&(_, run)| run).collect();
        if self.clear_plane_cuts(request.plane, &runs)? != cuts {
            return Err("resource_version_changed");
        }
        let carry = self.carrying();
        for run in runs {
            let mut decision = None;
            self.contents.ledger.history.visit_backed(run, &mut |version| {
                if decision.is_none() && matches!(version.region.resource, history::Resource::Image { .. }) {
                    decision = Some(Self::plan_resource_view_in(
                        self.image_content_history(), None, version, run, id, run.allocation,
                        requested, None, None, None, inputs.reader, carry,
                    )?);
                }
                Ok(())
            })?;
            if let Some(decision) = decision {
                return history::LifetimeClear::from_ordered(id, requested, request, decision, clear);
            }
        }
        Err(self.clear_plane_unproven(request.plane))
    }

    /// The answer of a missing proof of a fast-cleared plane's producer (the four sites: no image version over the plane in `plan_texture_clear`, a host
    /// producer and a producer with unknown or pending contents in `capture_clear`, a blocker in `check_clear_plane`). Strict: the refusal
    /// `resource_clear_plane_producer_unproven`, nothing counted. G487 carry (`carrying()`, live): `resource_clear_plane_producer_carried`, noted as an owed
    /// read of the command with the plane's first byte, counted (`CLEAR_PLANE_PRODUCER_CARRIED_COUNT`) and printed for the first 16. The caller goes on with
    /// the plane as the game's memory holds it. Cost: strict nothing past a compare; carry one push, one add.
    fn clear_plane_unproven(&self, plane: GuestRange) -> &'static str {
        if !self.carrying() {
            return CLEAR_PLANE_PRODUCER_UNPROVEN;
        }
        self.owe_read(CLEAR_PLANE_PRODUCER_CARRIED, plane.base);
        let n = CLEAR_PLANE_PRODUCER_CARRIED_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 {
            crate::info!("NFRAME LIVE {} plane={:#x} len={:#x}", CLEAR_PLANE_PRODUCER_CARRIED, plane.base, plane.len);
        }
        CLEAR_PLANE_PRODUCER_CARRIED
    }

    fn clear_fill_matches(&self, request: TextureClearRequest, fill: issue::seam::RecordedFill) -> Result<bool, &'static str> {
        Ok(self.lifetime_metadata_fill(request.metadata_bytes)?.is_some_and(|current| {
            current.at == fill.at && current.point.version == fill.point.version && current.point.slot == fill.point.slot
                && current.point.batch == fill.point.batch && current.point.buffer == fill.point.buffer
        }))
    }

    fn capture_clear(
        &self, request: TextureClearRequest, fill: issue::seam::RecordedFill, access: history::Access,
        plane: &[history::Backing], metadata: &[history::Backing],
    ) -> Result<ClearCapture, &'static str> {
        let versions = &self.contents.ledger.history;
        let mut operation = None;
        let metadata = Self::clear_snapshots(request.metadata_bytes, metadata, |run, accept| {
            versions.visit_backed(run, &mut |version| {
                let history::Producer::Gpu { write, .. } = &version.producer else { return Ok(()) };
                let declaration = *write.declaration();
                let store = write.store();
                if Self::recorded_clear_fill(declaration, fill, store.region)
                    .is_ok_and(|expected| expected.content == store.content && store.origin.is_none())
                {
                    if operation.replace(declaration.op).is_some_and(|prior| prior != declaration.op) {
                        return Err("resource_clear_fill_changed");
                    }
                    accept(version.backing)?;
                }
                Ok(())
            })
        })?;
        let operation = operation.ok_or("resource_clear_producer_missing")?;
        let cuts = self.clear_plane_cuts(request.plane, plane)?;
        let mut writers = Vec::new();
        let plane_snapshots = Self::clear_snapshots(request.plane, plane, |run, accept| {
            versions.visit_backed(run, &mut |version| {
                let history::Producer::Gpu { write, .. } = &version.producer else {
                    return Err(self.clear_plane_unproven(request.plane));
                };
                if matches!(version.content, history::Content::Unknown(_) | history::Content::Pending { .. }) {
                    return Err(self.clear_plane_unproven(request.plane));
                }
                let writer = write.declaration().op;
                if !writers.contains(&writer) {
                    writers.push(writer);
                }
                accept(version.backing)
            })
        })?;
        self.check_clear_plane(request.plane, plane, access)?;
        Ok(ClearCapture { fill, operation, plane: plane_snapshots, metadata, writers, cuts })
    }

    fn check_clear_plane(
        &self, plane: GuestRange, runs: &[history::Backing], access: history::Access,
    ) -> Result<(), &'static str> {
        // G487 carry: a blocker over the plane is counted once and the check goes on (the clear overwrites the whole plane; the blocker only says a writer of the
        // old bytes did not run). Strict keeps the refusal.
        let mut carried = false;
        self.image_content_history().inspect(clear_region(plane), runs, access, &mut |_, evidence| match evidence {
            history::Evidence::Blocked(_) if carried => Ok(()),
            history::Evidence::Blocked(_) => match self.clear_plane_unproven(plane) {
                CLEAR_PLANE_PRODUCER_CARRIED => {
                    carried = true;
                    Ok(())
                }
                strict => Err(strict),
            },
            // This lookup checks blockers only. Every prior producer and
            // its own CPU cursor was checked independently of the load.
            _ => Ok(()),
        })
    }

    fn clear_plane_cuts(
        &self, bytes: GuestRange, runs: &[history::Backing],
    ) -> Result<Vec<history::Invalidation>, &'static str> {
        let backing = |_: &dyn Arena, _: history::Region| Err("resource_clear_backing_unproven");
        let versions = |run, visit: &mut dyn FnMut(&history::ResourceVersion) -> Result<(), &'static str>| {
            self.contents.ledger.history.visit_backed(run, visit)
        };
        let mut cuts = Vec::new();
        Self::alias_plan(&backing, &versions).cuts(clear_region(bytes), runs, &mut cuts)?;
        Ok(cuts)
    }

    /// Use producer snapshots for the destination footprint. A fresh watch
    /// at bind time would hide intervening CPU writes.
    fn clear_snapshots(
        bytes: GuestRange, runs: &[history::Backing],
        mut visit: impl FnMut(history::Backing, &mut dyn FnMut(history::Backing) -> Result<(), &'static str>) -> Result<(), &'static str>,
    ) -> Result<Vec<ClearBacking>, &'static str> {
        let mut snapshots = Vec::new();
        let mut start = bytes.base;
        let end = history::checked_end(bytes)?;
        for &run in runs {
            let current = super::alias::run_bytes(run);
            let limit = history::checked_end(current)?;
            if current.base != start || limit > end {
                return Err("resource_clear_backing_unproven");
            }
            let mut pieces = Vec::new();
            visit(run, &mut |prior| {
                let prior_bytes = super::alias::run_bytes(prior);
                let lo = prior_bytes.base.max(current.base);
                let hi = history::checked_end(prior_bytes)?.min(limit);
                if lo < hi {
                    let bytes = GuestRange { base: lo, len: hi - lo };
                    let clip = prior.clip(bytes)?;
                    if super::alias::same_mapping(clip, run.clip(bytes)?) {
                        pieces.push((lo, hi, clip));
                    }
                }
                Ok(())
            })?;
            pieces.sort_unstable_by_key(|&(lo, hi, run)| (lo, std::cmp::Reverse(hi), run.watch));
            for (lo, hi, prior) in pieces {
                if lo > start {
                    break;
                }
                if hi > start {
                    let bytes = GuestRange { base: start, len: hi - start };
                    snapshots.push(ClearBacking { bytes, at_fill: prior.clip(bytes)? });
                    start = hi;
                }
            }
            if start != limit {
                return Err("resource_clear_backing_unproven");
            }
        }
        if start != end {
            return Err("resource_clear_backing_unproven");
        }
        Ok(snapshots)
    }
}

impl StagedTextureClear {
    fn record(&mut self, rec: &mut dyn Recorder, clear: &LifetimeClear) -> Result<(), &'static str> {
        let history::Access::Gpu { op, usage: Use::TransferDst } = clear.inputs().reader else {
            return Err("resource_clear_lifetime_mismatch");
        };
        let cb = rec.cmd();
        let recorder = rec.write_claims()?;
        if recorder.operation(op.at, op.ordinal)? != op {
            return Err("write_recording_changed");
        }
        let declaration = history::WriteDeclaration {
            op, output: 0, usage: Use::TransferDst, reach: self.destination,
            load: history::Coverage::None, overwrite: history::Coverage::Whole,
        };
        let runs: Vec<_> = clear.inputs().plane.iter().map(|&(_, run)| run).collect();
        let claim = recorder.declare(declaration, &history::BindingProof::Prepared(op))?;
        if let Err(why) = recorder.reserve(claim, cb, &runs) {
            let _ = recorder.cancel(claim);
            return Err(why);
        }
        let store = match self.proof.record_in(rec, self.destination, Some((cb, op.recording))) {
            Ok(store) => store,
            Err(why) => {
                let _ = rec.write_claims()?.cancel(claim);
                return Err(why);
            }
        };
        let stores: Vec<_> = clear.inputs().plane.iter().map(|&(bytes, _)| history::Store {
            region: history::Region { bytes, ..store.region }, ..store
        }).collect();
        rec.write_claims()?.recorded(claim, cb, &stores, &mut self.writes)
    }
}

struct OrderedTextureLifetime<'a> {
    staged: Option<StagedTextureClear>,
    clear: Option<LifetimeClear>,
    cpu: &'a dyn history::CpuWriteHistory,
    fill: issue::seam::RecordedFill,
}

impl TextureLifetime<NoDiag> for OrderedTextureLifetime<'_> {
    fn clear(
        &mut self, images: &NativeImages<NoDiag>, _: &Io<'_>, _: &TextureSpec,
        request: TextureClearRequest, _: ImageUses,
    ) -> Result<Option<LifetimeClear>, &'static str> {
        if !images.clear_fill_matches(request, self.fill)? {
            return Err("resource_clear_fill_changed");
        }
        Ok(self.clear.take())
    }

    fn decide(&mut self, _: &NativeImages<NoDiag>, spec: &TextureSpec, clear: &LifetimeClear) -> Result<ViewDecision, &'static str> {
        let request = texture_clear_request(spec)?;
        let staged = self.staged.as_ref().ok_or("resource_clear_lifetime_missing")?;
        if staged.request != request || staged.proof.metadata != clear.inputs().sources {
            return Err("resource_clear_lifetime_mismatch");
        }
        Ok(ViewDecision::NewLifetime)
    }

    fn initialize(
        &mut self, images: &mut NativeImages<NoDiag>, _: &mut Io<'_>, _: &TextureSpec, clear: LifetimeClear,
    ) -> Result<(), &'static str> {
        self.commit(images, clear)
    }
}

impl OrderedTextureLifetime<'_> {
    fn commit(&mut self, images: &mut NativeImages<NoDiag>, clear: LifetimeClear) -> Result<(), &'static str> {
        let staged = self.staged.as_mut().ok_or("resource_clear_lifetime_missing")?;
        clear.revalidate(images.image_content_history(), self.cpu)?;
        let runs: Vec<_> = clear.inputs().plane.iter().map(|&(_, run)| run).collect();
        let plane = staged.request.plane;
        if images.color_replacement_owner(plane)? != staged.previous
            || images.clear_plane_cuts(plane, &runs)? != staged.cuts
        {
            return Err("resource_version_changed");
        }
        images.check_clear_plane(plane, &runs, clear.inputs().reader)?;
        let verified = history::VerifiedWrites::check(&mut staged.writes, |_| Err("resource_clear_lookup_unexpected"))?;
        #[cfg(test)]
        {
            use super::super::resource::fixtures::joined::proof::{Event, observe};
            if let Some(write) = verified.pieces().first() {
                observe(|| Event::LifetimeClear {
                    operation: write.declaration().op, metadata: staged.proof.metadata.clone(),
                });
            }
        }
        images.resource_history().publish(verified, &staged.cuts, &mut Vec::new())?;
        let StagedTextureClear { entry, request, .. } = self.staged.take().unwrap();
        images.install_cleared_lifetime(entry, request);
        Ok(())
    }
}

#[cfg(test)]
mod ordered_lifetime_tests {
    use super::*;
    use ash::vk::Handle as _;
    use crate::gpu::native_frame::submit::{Stop, pending::ReadRefusal};
    use history::{Access, Backing, Batch, ClearValue, Content, Coverage, Operation, Region, Resource, Store};
    use issue::seam::{FillPoint, FillStart, RangeMark, RecordedFill};

    struct Order {
        late: Option<Operation>,
    }

    impl history::QueueOrder for Order {
        fn phase(&self, _: Batch) -> Result<history::Phase, Stop> { Ok(history::Phase::Recorded) }
        fn dependency(&self, writer: Operation, reader: Access) -> Result<history::Dependency, Stop> {
            if matches!(reader, Access::Gpu { op, .. } if writer.at.seq < op.at.seq) && self.late != Some(writer) {
                Ok(history::Dependency::Ready)
            } else {
                Err(Stop("fixture_unordered_writer"))
            }
        }
        fn advance(&self, _: Batch, _: Access) -> Result<history::Dependency, Stop> { panic!("unexpected queue advance") }
        fn pending_word(&self, _: Access, _: GuestRange, _: ReadRefusal) -> Result<history::Dependency, Stop> {
            panic!("unexpected GPU readback")
        }
    }

    struct Cpu(Option<GuestRange>);

    impl history::CpuWriteHistory for Cpu {
        fn generation(&self) -> history::MappingGeneration { history::MappingGeneration(1) }
        fn capture(&self, bytes: GuestRange) -> Result<history::WriteCursor, &'static str> {
            Ok(history::WriteCursor { run: backing(bytes) })
        }
        fn record(&mut self, _: history::CpuChange) -> Result<(), &'static str> { unreachable!() }
        fn since(&self, cursor: history::WriteCursor, visit: &mut dyn FnMut(history::CpuChange) -> Result<(), &'static str>)
            -> Result<history::WriteCursor, &'static str>
        {
            if self.0.is_some_and(|bytes| cursor.run.clip(bytes).is_ok()) {
                visit(history::CpuChange::PossiblyWritten(cursor.run))?;
            }
            Ok(cursor)
        }
    }

    struct Recording {
        op: Operation,
        claim: Option<history::WriteDeclaration>,
        backing: Vec<Backing>,
        calls: Vec<(vk::Image, [u32; 4])>,
    }

    impl Recorder for Recording {
        fn write_claims(&mut self) -> Result<&mut dyn history::WriteClaims, &'static str> { Ok(self) }
        fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::from_raw(1) }
        fn recording(&self) -> u64 { self.op.recording }
        fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, usage: Use) { assert_eq!(usage, Use::TransferDst); }
        fn clear_color_image(&mut self, _: vk::CommandBuffer, image: vk::Image, range: vk::ImageSubresourceRange, value: vk::ClearColorValue) {
            assert_eq!((range.base_mip_level, range.level_count, range.base_array_layer, range.layer_count), (0, 1, 0, 1));
            self.calls.push((image, unsafe { value.uint32 }));
        }
        fn buffer_use(&mut self, _: BufRef, _: Use) { panic!("unexpected old-pixel import") }
        fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { panic!("unexpected upload") }
        fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { panic!("unexpected copy") }
        fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { panic!("unexpected fill") }
        fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { panic!("unexpected readback") }
    }

    impl history::WriteClaims for Recording {
        fn operation(&self, at: At, ordinal: u32) -> Result<Operation, &'static str> {
            assert_eq!((at, ordinal), (self.op.at, self.op.ordinal));
            Ok(self.op)
        }
        fn declare(&mut self, declaration: history::WriteDeclaration, _: &history::BindingProof) -> Result<history::Claim, &'static str> {
            declaration.validate()?;
            assert!(self.claim.replace(declaration).is_none());
            let store = Store { region: declaration.reach, overwrite: Coverage::Whole, content: Content::Native, origin: None };
            Ok(history::RecordedWrite::fixture(declaration, backing(store.region.bytes), store).claim())
        }
        fn reserve(&mut self, _: history::Claim, _: vk::CommandBuffer, pieces: &[Backing]) -> Result<(), &'static str> {
            self.backing.extend_from_slice(pieces);
            Ok(())
        }
        fn carry(&mut self, _: history::Claim, _: Operation, _: &history::BindingProof) -> Result<history::Claim, &'static str> { unreachable!() }
        fn recorded(&mut self, _: history::Claim, _: vk::CommandBuffer, stores: &[Store], out: &mut Vec<history::RecordedWrite>)
            -> Result<(), &'static str>
        {
            assert_eq!(self.calls.len(), 1);
            let declaration = self.claim.take().unwrap();
            assert_eq!(stores.len(), self.backing.len());
            out.extend(stores.iter().zip(&self.backing).map(|(&store, &backing)|
                history::RecordedWrite::fixture(declaration, backing, store)));
            Ok(())
        }
        fn cancel(&mut self, _: history::Claim) -> Result<(), &'static str> { self.claim.take(); Ok(()) }
        fn no_draw(&mut self, _: At, _: history::NoDraw) -> Result<(), &'static str> { unreachable!() }
    }

    fn backing(bytes: GuestRange) -> Backing {
        Backing {
            allocation: 1, storage: history::Storage::Owned { bytes, offset: bytes.base, lifetime: 1 },
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 }, watch: 0,
        }
    }

    fn register(images: &mut NativeImages, base: u64, spec: &TextureSpec, handle: u64, metadata: &[GuestRange]) -> (Entry, Region) {
        let layout = spec.layout.as_ref().unwrap().clone();
        let mut entry = super::super::tests::refill::entry(base, layout.clone(), spec.format, Made::Texture, 1, 1);
        entry.image = vk::Image::from_raw(handle);
        let bytes = GuestRange { base, len: layout.slice_size };
        let surface = Surface {
            base, image: entry.image, view: vk::ImageView::from_raw(handle), format: entry.format,
            extent: vk::Extent3D { width: entry.width, height: entry.height, depth: 1 },
            aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR,
        };
        let id = images.resource_history().register(entry.image, None, Arc::new(history::ImageLayout {
            format: surface.format, aspect: surface.aspect, extent: surface.extent, layers: 1, samples: 1,
            stride: layout.slice_size, layout: Arc::new(layout), plane: bytes, metadata: metadata.into(),
        })).unwrap();
        images.bind_resource_view(id, surface).unwrap();
        let span = Span { base, lo: 0, hi: 0, first: 0, count: 1 };
        (entry, Region { resource: Resource::Image { id, surface, span }, ..clear_region(bytes) })
    }

    fn seed(images: &mut NativeImages, op: Operation, usage: Use, region: Region, content: Content) {
        let declaration = history::WriteDeclaration { op, output: 0, usage, reach: region, load: Coverage::None, overwrite: Coverage::Whole };
        let store = Store { region, overwrite: Coverage::Whole, content, origin: None };
        let mut writes = vec![history::RecordedWrite::fixture(declaration, backing(region.bytes), store)];
        let verified = history::VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap();
        images.resource_history().publish(verified, &[], &mut Vec::new()).unwrap();
    }

    #[test]
    fn w6_recorded_layout_clear_transaction() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../temp/perf-runs/saves/4-2-v6-0e11cdec/cmd-3.nftrace");
        let trace = std::fs::read(&path).expect("4-2 frame three trace");
        assert_eq!(&trace[..8], crate::gpu::native_frame::trace::MAGIC);
        let word = |offset| u32::from_le_bytes(trace[offset..offset + 4].try_into().unwrap());
        let vsharp = crate::gpu::desc::Vsharp::decode(&std::array::from_fn::<_, 4, _>(|i| word(0x627b0 + 4 * i)));
        assert_eq!(word(0x59a00), 0xc0031502);
        assert_eq!(word(0x62848), 0xc0031502);
        assert_eq!(word(0x6284c), vsharp.num_records);
        assert_eq!(word(0x62f38), 0xc0029f00);
        assert_eq!(word(0x634e8), 0xc0026300);
        assert_eq!(word(0x635f8), 0xc0012d00);
        let saved = GuestRange { base: vsharp.base, len: u64::from(vsharp.stride) * u64::from(vsharp.num_records) };
        let table = crate::gpu::desc::buffer_address(word(0x63500), word(0x63504));
        let save = Arc::new(file_host::Save::open(path.parent().unwrap()).unwrap());
        let host = file_host::FileHost::new(save, 3).unwrap();
        let mut saved_descriptor = [0; 32];
        host.read_saved_exact(table + 14 * 4, &mut saved_descriptor).unwrap();
        let saved_words = std::array::from_fn(|i| u32::from_le_bytes(saved_descriptor[4*i..4*i+4].try_into().unwrap()));
        let op = |seq, packet, ordinal| Operation {
            at: At { queue: crate::gpu::GFX, submit: 1, seq, packet },
            batch: Batch { timeline: history::Timeline::Queue(0), value: 1 },
            recording: 1, ordinal,
        };
        let left_writer = op(1, 0x59a00, 0);
        let right_writer = op(1, 0x59a00, 1);
        let fill_writer = op(2, 0x62848, 0);
        let clear_op = op(3, 0x635f8, 0);
        let access = Access::Gpu { op: clear_op, usage: Use::TransferDst };
        for (base, metadata, w, h, typed) in [
            (0x10cf700000_u64, GuestRange { base: 0x10ea7e6000, len: 0x9000 }, 1280_u32, 720_u32, true),
            (0x10e0fc0000_u64, saved, 1920_u32, 1080_u32, false),
        ] {
            let mb = metadata.base >> 8;
            let width = w - 1;
            let words = if typed { [
                (base >> 8) as u32, (71 << 20) | ((width & 3) << 30), (width >> 2) | ((h - 1) << 14),
                4 | (5 << 3) | (6 << 6) | (7 << 9) | (27 << 20) | (9 << 28), 0, 0,
                DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB | (((mb as u32) & 0xff) << 24), (mb >> 8) as u32,
            ] } else { saved_words };
            let spec = texture_spec(&words).unwrap();
            let request = texture_clear_request(&spec).unwrap();
            assert_eq!(request.metadata_bytes, metadata);
            let narrow = texture_spec(&[words[0], (words[1] & !(0x1ff << 20)) | (56 << 20), words[2], words[3], 0, 0, 0, 0]).unwrap();
            let mut images = NativeImages::new();
            let (old, left) = register(&mut images, base, &narrow, 1, &[]);
            let (_, right) = register(&mut images, base + left.bytes.len, &narrow, 2, &[]);
            let right_overlap = GuestRange { base: right.bytes.base, len: request.plane.len - left.bytes.len };
            assert!(right_overlap.len <= right.bytes.len);
            images.surf_insert(base, old);
            seed(&mut images, left_writer, Use::Color, left, Content::Native);
            seed(&mut images, right_writer, Use::Color, right, Content::Native);
            let buffer = BufRef { buffer: vk::Buffer::from_raw(3), offset: 0, len: metadata.len };
            let fill = RecordedFill { at: fill_writer.at, range: metadata, word: 0,
                point: FillPoint { start: FillStart { before: 1, memory: 1, map: 1, events: 1 },
                    slot: 0, batch: fill_writer.batch.value, version: 1, buffer } };
            let metadata_region = Region { resource: if typed { Resource::Metadata(buffer) } else { Resource::Buffer(buffer) },
                ..clear_region(metadata) };
            let plane_runs = [backing(left.bytes), backing(right_overlap)];
            let meta_runs = [backing(metadata)];
            assert!(images.capture_clear(request, fill, access, &plane_runs, &meta_runs).is_err());
            seed(&mut images, fill_writer, Use::Write, metadata_region, Content::Clear(ClearValue::Fill(fill.word)));
            let captured = images.capture_clear(request, fill, access, &plane_runs, &meta_runs).unwrap();
            assert_eq!(captured.writers, [left_writer, right_writer]);
            assert_eq!(captured.prove(request, access, &Cpu(None), &Order { late: Some(right_writer) }).err(), Some("fixture_unordered_writer"));
            assert_eq!(captured.prove(request, access, &Cpu(Some(metadata)), &Order { late: None }).err(), Some("resource_metadata_backing_changed"));
            let clear = captured.prove(request, access, &Cpu(None), &Order { late: None }).unwrap()
                .finish(images.image_content_history()).unwrap();
            let (entry, destination) = register(&mut images, base, &spec, 4, &[metadata]);
            let proof = images.plan_texture_clear(destination, request, &clear, &captured.cuts).unwrap();
            let mut staged = StagedTextureClear {
                entry, previous: Some(vk::Image::from_raw(1)), request, destination, proof, cuts: captured.cuts, writes: Vec::new(),
            };
            let mut rec = Recording { op: clear_op, claim: None, backing: Vec::new(), calls: Vec::new() };
            staged.record(&mut rec, &clear).unwrap();
            assert_eq!(rec.calls, [(vk::Image::from_raw(4), [0; 4])]);
            assert_eq!(images.active.surfaces[&base].image, vk::Image::from_raw(1));
            let mut provider = OrderedTextureLifetime { staged: Some(staged), clear: None, cpu: &Cpu(None), fill };
            assert_eq!(provider.decide(&images, &spec, &clear), Ok(ViewDecision::NewLifetime));
            provider.commit(&mut images, clear).unwrap();
            assert_eq!(images.active.surfaces[&base].image, vk::Image::from_raw(4));
            assert!(images.meta_cleared(base));
            let reader = Access::Gpu { op: op(4, 0x635fc, 0), usage: Use::Read };
            images.image_content_history().inspect_image(destination, &plane_runs, reader, None, &mut |_, version| {
                assert!(matches!(version.content, Content::Clear(ClearValue::Color { words: [0, 0, 0, 0], .. })));
                assert_eq!(version.origin, None);
                Ok(())
            }).unwrap();
            for old in [left, right] {
                assert!(images.image_content_history().inspect_image(old, &[backing(old.bytes)], reader, None, &mut |_, _| Ok(())).is_err());
            }
            if right_overlap.len < right.bytes.len {
                let tail = GuestRange { base: right.bytes.base + right_overlap.len, len: right.bytes.len - right_overlap.len };
                images.image_content_history().inspect(Region { bytes: tail, ..right }, &[backing(tail)], reader, &mut |_, evidence| {
                    assert!(matches!(evidence, history::Evidence::Version(version) if version.content == Content::Native));
                    Ok(())
                }).unwrap();
            }
        }
    }

    // ---- N22-KD (G487 carry at the clear-plane producer proof). The fixture is the typed case of `w6_recorded_layout_clear_transaction`: a 1280x720 DCC
    // texture whose plane two narrow images wrote, one recorded metadata fill. Written, not run (G484).

    /// What wrote the plane before the clear.
    enum PlaneBy {
        /// Two colour writes through registered images, content native: every proof holds.
        Image,
        /// The left piece of the plane has the given contents (unknown or pending) and the right is native.
        Contents(Content),
        /// The left piece of the plane is host bytes (a CPU write), the right is native.
        Host,
        /// Two GPU writes through a buffer (no image version holds the plane), content native.
        Buffer,
        /// No version over the plane at all.
        Nothing,
    }

    struct ClearFx {
        images: NativeImages,
        request: TextureClearRequest,
        fill: RecordedFill,
        access: Access,
        plane_runs: [Backing; 2],
        meta_runs: [Backing; 1],
        spec: TextureSpec,
        base: u64,
        metadata: GuestRange,
    }

    fn clear_fx(plane: PlaneBy, carry: bool) -> ClearFx {
        let (base, metadata, w, h) = (0x10cf700000_u64, GuestRange { base: 0x10ea7e6000, len: 0x9000 }, 1280_u32, 720_u32);
        let mb = metadata.base >> 8;
        let width = w - 1;
        let words = [
            (base >> 8) as u32, (71 << 20) | ((width & 3) << 30), (width >> 2) | ((h - 1) << 14),
            4 | (5 << 3) | (6 << 6) | (7 << 9) | (27 << 20) | (9 << 28), 0, 0,
            DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB | (((mb as u32) & 0xff) << 24), (mb >> 8) as u32,
        ];
        let spec = texture_spec(&words).unwrap();
        let request = texture_clear_request(&spec).unwrap();
        assert_eq!(request.metadata_bytes, metadata);
        let narrow = texture_spec(&[words[0], (words[1] & !(0x1ff << 20)) | (56 << 20), words[2], words[3], 0, 0, 0, 0]).unwrap();
        let op = |seq, packet, ordinal| Operation {
            at: At { queue: crate::gpu::GFX, submit: 1, seq, packet },
            batch: Batch { timeline: history::Timeline::Queue(0), value: 1 },
            recording: 1, ordinal,
        };
        let (left_writer, right_writer, fill_writer, clear_op) = (op(1, 0x59a00, 0), op(1, 0x59a00, 1), op(2, 0x62848, 0), op(3, 0x635f8, 0));
        let mut images = NativeImages::new();
        images.stand.carry = carry;
        let (old, left) = register(&mut images, base, &narrow, 1, &[]);
        let (_, right) = register(&mut images, base + left.bytes.len, &narrow, 2, &[]);
        let right_overlap = GuestRange { base: right.bytes.base, len: request.plane.len - left.bytes.len };
        images.surf_insert(base, old);
        let through_buffer = |region: Region, raw| Region {
            resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(raw), offset: 0, len: region.bytes.len }), ..region
        };
        match plane {
            PlaneBy::Image => {
                seed(&mut images, left_writer, Use::Color, left, Content::Native);
                seed(&mut images, right_writer, Use::Color, right, Content::Native);
            }
            PlaneBy::Contents(content) => {
                seed(&mut images, left_writer, Use::Color, left, content);
                seed(&mut images, right_writer, Use::Color, right, Content::Native);
            }
            PlaneBy::Host => {
                images.resource_history().host_write(clear_region(left.bytes), backing(left.bytes), 7, &[]).unwrap();
                seed(&mut images, right_writer, Use::Color, right, Content::Native);
            }
            PlaneBy::Buffer => {
                seed(&mut images, left_writer, Use::Write, through_buffer(left, 5), Content::Native);
                seed(&mut images, right_writer, Use::Write, through_buffer(Region { bytes: right_overlap, ..right }, 6), Content::Native);
            }
            PlaneBy::Nothing => {}
        }
        let buffer = BufRef { buffer: vk::Buffer::from_raw(3), offset: 0, len: metadata.len };
        let fill = RecordedFill { at: fill_writer.at, range: metadata, word: 0,
            point: FillPoint { start: FillStart { before: 1, memory: 1, map: 1, events: 1 },
                slot: 0, batch: fill_writer.batch.value, version: 1, buffer } };
        let metadata_region = Region { resource: Resource::Metadata(buffer), ..clear_region(metadata) };
        seed(&mut images, fill_writer, Use::Write, metadata_region, Content::Clear(ClearValue::Fill(fill.word)));
        ClearFx {
            images, request, fill, access: Access::Gpu { op: clear_op, usage: Use::TransferDst },
            plane_runs: [backing(left.bytes), backing(right_overlap)], meta_runs: [backing(metadata)], spec, base, metadata,
        }
    }

    fn carried_notes(images: &NativeImages) -> Vec<(&'static str, u64)> {
        images.stand.owed.borrow().iter().copied().filter(|&(what, _)| what == CLEAR_PLANE_PRODUCER_CARRIED).collect()
    }

    /// Run `capture_clear` over the fixture strict and again under carry: strict refuses `resource_clear_plane_producer_unproven` and notes nothing; carry
    /// gives the carried name once, noted as an owed read at the plane's first byte.
    fn capture_strict_then_carry(plane: impl Fn() -> PlaneBy) {
        let strict = clear_fx(plane(), false);
        assert_eq!(strict.images.capture_clear(strict.request, strict.fill, strict.access, &strict.plane_runs, &strict.meta_runs).err(),
            Some("resource_clear_plane_producer_unproven"));
        assert!(carried_notes(&strict.images).is_empty(), "strict notes nothing");
        let live = clear_fx(plane(), true);
        assert_eq!(live.images.capture_clear(live.request, live.fill, live.access, &live.plane_runs, &live.meta_runs).err(),
            Some("resource_clear_plane_producer_carried"));
        assert_eq!(carried_notes(&live.images), [(CLEAR_PLANE_PRODUCER_CARRIED, live.request.plane.base)]);
    }

    /// Site `capture_clear`, a host producer over the plane (a CPU write): strict refuses; carry counts and ends the receipt route (the ordinary bind goes on).
    #[test]
    fn n22kd_clear_plane_host_producer_strict_refuses_carry_counts() {
        capture_strict_then_carry(|| PlaneBy::Host);
    }

    /// Site `capture_clear`, a producer whose contents are unknown or pending: strict refuses; carry counts and ends the receipt route.
    #[test]
    fn n22kd_clear_plane_unknown_or_pending_contents_strict_refuses_carry_counts() {
        capture_strict_then_carry(|| PlaneBy::Contents(Content::Unknown("fixture_unknown")));
        capture_strict_then_carry(|| PlaneBy::Contents(Content::Pending {
            source: history::VersionId(1),
            resolve: Operation {
                at: At { queue: crate::gpu::GFX, submit: 1, seq: 1, packet: 0x59a00 },
                batch: Batch { timeline: history::Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0,
            },
        }));
    }

    /// Site `plan_texture_clear`: the writers of the plane are GPU writes through a buffer, so no image version holds it. Strict refuses; carry gives the
    /// carried name (which `bind_ordered_texture_lifetime` turns into the end of the receipt route) and notes it once.
    #[test]
    fn n22kd_clear_plane_no_image_version_strict_refuses_carry_counts() {
        for carry in [false, true] {
            let mut fx = clear_fx(PlaneBy::Buffer, carry);
            let captured = fx.images.capture_clear(fx.request, fx.fill, fx.access, &fx.plane_runs, &fx.meta_runs).ok().expect("buffer writers prove the plane");
            let order = Order { late: None };
            let clear = captured.prove(fx.request, fx.access, &Cpu(None), &order).unwrap().finish(fx.images.image_content_history()).unwrap();
            let (_, destination) = register(&mut fx.images, fx.base, &fx.spec, 4, &[fx.metadata]);
            let planned = fx.images.plan_texture_clear(destination, fx.request, &clear, &captured.cuts);
            if carry {
                assert_eq!(planned.err(), Some("resource_clear_plane_producer_carried"));
                assert_eq!(carried_notes(&fx.images), [(CLEAR_PLANE_PRODUCER_CARRIED, fx.request.plane.base)]);
            } else {
                assert_eq!(planned.err(), Some("resource_clear_plane_producer_unproven"));
                assert!(carried_notes(&fx.images).is_empty(), "strict notes nothing");
            }
        }
    }

    /// Site `check_clear_plane`: a blocker over the plane. Strict refuses; carry passes the check and notes the carry once however many blocked pieces there are.
    #[test]
    fn n22kd_clear_plane_blocker_strict_refuses_carry_counts_once() {
        for carry in [false, true] {
            let mut fx = clear_fx(PlaneBy::Nothing, carry);
            let skipped = Operation {
                at: At { queue: crate::gpu::GFX, submit: 1, seq: 1, packet: 0x59a00 },
                batch: Batch { timeline: history::Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0,
            };
            for run in fx.plane_runs {
                let region = Region { resource: Resource::Host, ..clear_region(super::super::alias::run_bytes(run)) };
                fx.images.resource_history().block(history::Blocker::Skipped {
                    at: skipped.at, region, backing: Some(run), why: "fixture_skipped",
                }).unwrap();
            }
            let checked = fx.images.check_clear_plane(fx.request.plane, &fx.plane_runs, fx.access);
            if carry {
                assert_eq!(checked, Ok(()));
                assert_eq!(carried_notes(&fx.images), [(CLEAR_PLANE_PRODUCER_CARRIED, fx.request.plane.base)]);
            } else {
                assert_eq!(checked, Err("resource_clear_plane_producer_unproven"));
                assert!(carried_notes(&fx.images).is_empty(), "strict notes nothing");
            }
        }
    }

    /// Must change nothing: a plane every proof holds for is captured the same under carry and strict, nothing is noted, and the check over it passes.
    #[test]
    fn n22kd_clear_plane_proven_producer_carry_changes_nothing() {
        for carry in [false, true] {
            let fx = clear_fx(PlaneBy::Image, carry);
            let captured = fx.images.capture_clear(fx.request, fx.fill, fx.access, &fx.plane_runs, &fx.meta_runs).ok().expect("a proven plane captures");
            assert_eq!(fx.images.check_clear_plane(fx.request.plane, &fx.plane_runs, fx.access), Ok(()));
            assert!(carried_notes(&fx.images).is_empty(), "carry {carry}: a proven plane notes nothing");
            assert!(fx.images.stand.owed.borrow().is_empty(), "carry {carry}: nothing owed");
            drop(captured);
        }
    }

    /// The status row carries the count.
    #[test]
    fn n22kd_clear_plane_producer_carried_is_in_the_status_row() {
        assert!(dcc_carry_row().contains(" clear_plane_producer_carried="));
    }
}

fn dcc_tail(layout: &NativeLayout) -> (u32, u32) {
    let levels = layout.mips.len() as u32;
    (levels, layout.mips.iter().position(|m| m.tail.is_some()).map_or(levels, |i| i as u32))
}

#[inline]
fn texture_dcc_extent(
    t: &Tsharp, layers: u32, resource_levels: u32, element_bytes: impl FnOnce() -> Option<u32>,
    tail: impl FnOnce() -> Option<(u32, u32)>,
) -> Result<(u64, u64), &'static str> {
    let w = &t.raw;
    let base = ((u64::from(w[6] >> 24)) | (u64::from(w[7]) << 8)) << 8;
    if base == 0 {
        return Err(metaclear::name::EXTENT_UNPROVEN);
    }
    // The resource's mip count: MAX_MIP + 1 when set; without it only a view of level 0 alone proves a one level resource.
    let levels = if t.max_mip > 0 { t.max_mip + 1 } else if t.last_level == 0 { 1 } else { return Err(metaclear::name::EXTENT_UNPROVEN) };
    if levels != resource_levels {
        return Err(metaclear::name::EXTENT_UNPROVEN);
    }
    let first_tail = if levels > 1 {
        match tail() {
            Some((n, first)) if n == levels => first,
            _ => return Err(metaclear::name::EXTENT_UNPROVEN),
        }
    } else {
        1
    };
    let bytes = element_bytes().ok_or(metaclear::name::EXTENT_UNPROVEN)?;
    let size = dccextent::dcc_extent(t.width, t.height, layers, bytes, t.sw_mode, w[6] & DCC_PIPE_ALIGNED != 0, levels, first_tail)?;
    Ok((base, size))
}

/// The metadata range a shader write through this T# voids in the pending metadata fills (`metaclear::Pending`), or None when
/// the T# has no `Compression Enable` (a write then leaves no DCC state to differ from a fill's): a store through a DCC T# can
/// change the DCC state, so a fill from before it no longer describes the image. From the T#'s `Meta Data Address` to the end
/// of its metadata (`texture_dcc_meta`); a T# whose metadata size is not proven (`spec` None or refused) voids from its address
/// on, as far as any fill goes. One rule for a write that runs (`texture_surface_of`) and for one only noted from its plan
/// (`ImageStore::unrun_texture_write`). Cost: one decode of the T#'s own words, only when a fill is pending.
pub fn texture_dcc_write_void(words: &[u32; 8], spec: Option<&TextureSpec>) -> Option<(u64, u64)> {
    if words[6] & DCC_ENABLE == 0 {
        return None;
    }
    let first = ((u64::from(words[6] >> 24)) | (u64::from(words[7]) << 8)) << 8;
    let end = spec.and_then(|s| texture_dcc_meta(s).ok()).map_or(u64::MAX, |(lo, size)| lo + size);
    Some((first, end))
}

/// The metadata bytes of exactly the subresources a write can reach: `levels` (first, last) of `layers` (first, count), as addrlib places them
/// (`dccextent::dcc_chain`, the layout `dcckeymap` maps texels by): a level before the tail is its own blocks of the slice's chain, a tail level
/// is the tail block, and slice s starts `s * slice_bytes` on. None where the extent or shape is not proven (`texture_dcc_meta`, one sample, the
/// layout's tail agreeing with the levels), so the caller keeps `texture_dcc_write_void`'s whole range. Cost: one chain per call.
pub fn texture_dcc_view_parts(s: &TextureSpec, levels: (u32, u32), layers: (u32, u32)) -> Option<Vec<(u64, u64)>> {
    const MAX_PARTS: usize = 256;
    let (base, size) = texture_dcc_meta(s).ok()?;
    base.checked_add(size)?;
    let (n, first_tail) = dcc_tail(s.layout.as_ref().ok()?);
    if s.samples != 1 || n != s.levels {
        return None;
    }
    let first_tail = if s.levels > 1 { first_tail } else { 1 };
    let bytes = format_table::aspect_bytes(s.format, vk::ImageAspectFlags::COLOR)?;
    let t = &s.t;
    let chain = dccextent::dcc_chain(t.width, t.height, bytes, t.sw_mode, t.raw[6] & DCC_PIPE_ALIGNED != 0, s.levels, first_tail).ok()?;
    if chain.slice_bytes.checked_mul(u64::from(s.layers)) != Some(size) {
        return None;
    }
    let ((first, last), (layer, count)) = (levels, layers);
    if first > last || last >= s.levels || count == 0 || layer.checked_add(count)? > s.layers {
        return None;
    }
    let block = 1u64 << chain.block_log2;
    let (mut lo, mut hi) = (u64::MAX, 0u64);
    for level in first..=last {
        let (a, b) = if level >= first_tail {
            (0, block)
        } else {
            let end = if level == 0 { chain.slice_bytes } else { chain.mips[level as usize - 1].offset };
            (chain.mips[level as usize].offset, end)
        };
        lo = lo.min(a);
        hi = hi.max(b);
    }
    if lo >= hi || hi > chain.slice_bytes {
        return None;
    }
    let mut out: Vec<(u64, u64)> = Vec::new();
    for slice in layer..layer + count {
        let at = base + u64::from(slice) * chain.slice_bytes;
        let full = out.len() >= MAX_PARTS;
        match out.last_mut() {
            Some(last) if last.1 == at + lo => last.1 = at + hi,
            _ if full => return None,
            _ => out.push((at + lo, at + hi)),
        }
    }
    Some(out)
}

/// The resource's view type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    D2,
    D2Array,
    Cube,
    CubeArray,
    /// A volume (T# TYPE 10): one `VkImage` of `TYPE_3D`, one level, the T#'s depth in slices.
    D3,
    /// A multisampled 2D surface (T# TYPE 14) and its array (TYPE 15): one `VkImage` of `TYPE_2D` with the T#'s sample count, one level
    /// (`msaaimg`). Viewed as `TYPE_2D` or `TYPE_2D_ARRAY` (Vulkan VUID-VkImageViewCreateInfo-image-04972).
    D2Msaa,
    D2MsaaArray,
}

/// A T# that passed every check, with the layout `detile.rs` gives it (or the refusal that makes it a hole).
#[derive(Clone, Debug)]
pub struct TextureSpec {
    pub t: Tsharp,
    pub format: vk::Format,
    /// Where the T#'s stored channels sit in `format`'s components (`vkformat::NativeFormat::chan`): the identity for every format the old
    /// table maps. `swizzle` already goes through it.
    pub chan: [u8; 4],
    pub dim: Dim,
    /// The resource's mip count and layer count (the image's).
    pub levels: u32,
    pub layers: u32,
    /// The volume's depth in slices (a `Dim::D3` T#), else 1.
    pub depth: u32,
    /// Samples per pixel: 1, or 2, 4 or 8 for a multisampled T# (`Dim::D2Msaa`, `Dim::D2MsaaArray`).
    pub samples: u32,
    /// The view's range.
    pub base_level: u32,
    pub view_levels: u32,
    pub base_layer: u32,
    pub view_layers: u32,
    pub swizzle: vk::ComponentMapping,
    pub layout: Result<NativeLayout, Refusal>,
    pub dcc: bool,
    /// The surface the layout was made from.
    pub desc: SurfaceDesc,
    /// The window of slices of a 3D UAV view that is not the whole image: (first slice, count), a sliced view (`volume_window`); (0, 0) for every other view.
    pub slices: (u32, u32),
}

/// The part of each array slice a T#'s view reads, and the mip levels in it (RDNA2 ISA Table 45: BASE_LEVEL is the
/// view's largest mip, LAST_LEVEL its smallest). Only these bytes are read from the save and uploaded; the other
/// levels of the image keep the hole pattern and no view can reach them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewFill {
    /// Byte interval inside a slice: [lo, hi).
    pub lo: u64,
    pub hi: u64,
    pub base_level: u32,
    pub last_level: u32,
}

/// The exact byte interval of a view in each slice of the proved guest
/// layout. Saved memory uses absolute guest addresses. Each slice's
/// interval is accepted only when that complete range is readable.
pub fn view_fill(s: &TextureSpec) -> Option<ViewFill> {
    let layout = s.layout.as_ref().ok()?;
    if s.samples > 1 || layout.thick.is_some() || layout.msaa.is_some()
        || s.layers != s.desc.slices || s.levels as usize != layout.mips.len()
    {
        return None;
    }
    let (base, last) = (s.t.base_level, s.t.last_level);
    if last < base || last >= s.levels {
        return None;
    }
    let (first, first_bytes) = layout.level_bytes(0)?;
    if first.checked_add(first_bytes)? != layout.slice_size {
        return None;
    }
    let mut lo = layout.slice_size;
    let mut hi = 0;
    for level in base..=last {
        let (offset, bytes) = layout.level_bytes(level)?;
        lo = lo.min(offset);
        hi = hi.max(offset.checked_add(bytes)?);
    }
    if lo >= hi || hi > layout.slice_size {
        return None;
    }
    s.t.base.checked_add(u64::from(s.layers.checked_sub(1)?).checked_mul(layout.slice_size)?)?.checked_add(hi)?;
    Some(ViewFill { lo, hi, base_level: base, last_level: last })
}

/// Whether an image whose levels `filled.0..=filled.1` were uploaded holds every level a view of `base..=last` reads.
pub fn levels_filled(filled: (u32, u32), base: u32, last: u32) -> bool {
    filled.0 <= base && last <= filled.1
}

/// The levels of a new image whose bytes were looked up in the save and uploaded, or whose contents are the hole pattern
/// with its name already given: the creating T#'s view interval when the surface has a layout, no start hole and the save
/// proved everything it looked up; else every level (the hole pattern is everywhere and named, `holes_named`, and whether
/// a level holds anything is the contents proof's question: `WriteLedger::unproven`), so a store to any level of it is
/// not a view of levels nothing filled.
pub fn filled_interval(view: Option<(u32, u32)>, layout_ok: bool, start_hole: bool, holes_named: bool, levels: u32) -> (u32, u32) {
    match view {
        Some(v) if layout_ok && !start_hole && !holes_named => v,
        _ => (0, levels.saturating_sub(1)),
    }
}

/// The holes a new texture names for the command that makes it. The `texture_dcc` start hole of an image made by a store-only view
/// (`defer`) is left out: the store reads none of the old bytes (the T#'s compression state decides how a read of them is
/// decoded, and a store-only view reads nothing), so it is not the storing command's hole. The image still has its holes
/// (`created_holes`): a later read of a level no recorded write covers is `read_before_write` (the one write ledger). Every
/// other hole name stays. Pure; no cost beyond the creation.
pub fn defer_dcc_hole(names: Vec<String>, defer: bool) -> Vec<String> {
    if defer {
        names.into_iter().filter(|n| n != name::TEXTURE_DCC).collect()
    } else {
        names
    }
}

/// The holes a new texture made by a store-only view (`store_only`: a view that reads nothing) names for the command that makes
/// it, and the ones it keeps for later reads: (named now, deferred). Every name of the frame-start contents is deferred, not
/// only `texture_dcc`: the store reads none of the old bytes, so what they hold (a save hole, the texels the save could not
/// bring in, a block a recorded fill or write changed) is not the storing command's hole. The image still has its holes
/// (`created_holes`) and the ledger still proves per (level, layer): a read of a level or layer no recorded write covers is
/// refused as it was, and names the deferred holes when it is made (`NativeImages::name_deferred_holes`). Vulkan, Memory Aliasing:
/// writes through one alias make the contents of memory poison to the other alias; a store that reads nothing is the first
/// access of the bytes it writes, and only a read of bytes it did not write sees the older contents. `layout_name`, the
/// refusal of a surface whose layout is not known, stays named now: it is about where the image's bytes lie, not about what
/// they held. Pure; no cost beyond the creation.
pub fn defer_start_holes(names: Vec<String>, store_only: bool, layout_name: Option<&str>) -> (Vec<String>, Vec<String>) {
    if !store_only {
        return (names, Vec::new());
    }
    names.into_iter().partition(|n| Some(n.as_str()) == layout_name)
}

/// The refusal a view of an image whose levels `filled.0..=filled.1` were uploaded gets, or None when it may be made.
/// `write`: the view is a storage view. `reads`: it also reads (a store-only view reads nothing). The levels checked are
/// those the view reads: `base..=last` for a plain read, `base..=base` for a storage view that reads (it is one level),
/// none for a store-only view (a store fills what it writes, and the ledger records the write once it ran). A level
/// nothing filled is `texture_view_unfilled`, or `read_before_write` when a writer of it was refused or skipped this
/// frame (`refused`: the root is that writer, and the read still stays refused).
pub fn view_levels_check(filled: (u32, u32), base: u32, last: u32, write: bool, reads: bool, written: impl Fn(u32) -> bool, refused: impl Fn(u32) -> bool) -> Option<&'static str> {
    let hi = if write { base } else { last };
    // A bind that reads no texel (a store, a size or LOD query) checks no level: a store fills what it writes, and a size query reads the shape, which
    // every level has. The ledger proves every later read per level.
    if !reads {
        return None;
    }
    let unfilled = || (base..=hi.max(base)).filter(|&l| !((filled.0 <= l && l <= filled.1) || written(l)));
    unfilled().next().map(|_| if unfilled().any(&refused) { hole::READ_BEFORE_WRITE } else { name::TEXTURE_VIEW_UNFILLED })
}

/// The levels (first, last) of a view of the T# `t` that a read through it can reach, for [`view_levels_check`] and the contents check of the same
/// view (`fixlive6`): the levels a fetch of the program can reach (`LevelReach::levels`: a sample's sampler LOD range, a `_lz` sample's bias, a gather's
/// and a plain load's base level, the view's minimum LOD raising both ends), not every level of the view's chain. A storage view that reads is its base
/// level only (`write`). A reach that is not known or is the whole view keeps `base_level..=last_level`. Vulkan, "Image Level(s) Selection": the level
/// a sample or fetch reads is `d'` from the LOD clamped by the sampler and the view, so the other levels of the chain are not accessed; the
/// draw and dispatch checks of a read use the same reach (`draw.rs`, `compute.rs`). Cost: a few integer operations per T# use.
pub fn read_levels(t: &Tsharp, uses: ImageUses, write: bool) -> (u32, u32) {
    uses.reach.levels(t.base_level, if write { t.base_level } else { t.last_level }, t.min_lod)
}

/// [`levels_filled`] where a level outside the uploaded interval also counts when `written` says a command that ran
/// wrote it this frame (the write ledger's record).
pub fn levels_filled_or_written(filled: (u32, u32), base: u32, last: u32, written: impl Fn(u32) -> bool) -> bool {
    (base..=last).all(|l| (filled.0 <= l && l <= filled.1) || written(l))
}

/// The minimum LOD a sampled view of a T# carries, in 1/256 (the T# MIN_LOD field, unsigned 4.8 fixed point: RDNA2 ISA
/// Table 45 "min lod ... 4.8 (four uint bits, eight fraction bits)").
///
/// Its space is ABSOLUTE: counted from mip level 0 of the image, not from the view's BASE_LEVEL. The RDNA2 ISA states the
/// sampler's MIN_LOD space ("minimum LOD in resource view space (0.0 = T#.base_level)", the S#) but not the T#'s, so the answer
/// is the best evidence: AMD's own Vulkan driver stack hands the T# the Vulkan value untouched, and Vulkan's value is absolute.
/// PAL (`gfx9Device.cpp` `BuildImageSrd`) writes `srd.gfx10.min_lod = FloatToUFixed(viewInfo.minLod, 4, 8)` and
/// `srd.base_level = firstMipLevel` as separate fields with no offset between them; the PAL Vulkan layer (xgl `vk_image_view.cpp`)
/// copies `VkImageViewMinLodCreateInfoEXT::minLod` into `viewInfo.minLod` unchanged; and the Vulkan spec (`textures.adoc`, "Image
/// Level(s) Selection") defines `d' = max(level_base + clamp(lambda, 0, q), minLod_imageView)` with `level_base = baseMipLevel`
/// and the valid usage "minLod_imageView must be less than or equal to level_base + q", so `minLod` is a level index of the image,
/// the same index space as `level_base` (resources chapter: "minLod must be less than or equal to the index of the last mipmap
/// level accessible to the view"). So the field and the extension are the same request and the value passes raw. The engine's
/// image holds the T#'s whole mip chain from its level 0 and the view starts at BASE_LEVEL, so a nonzero BASE_LEVEL needs no
/// shift of the value. Every value 0 to 4095 maps: 0 needs no extension; a nonzero value needs the device's `minLod` feature
/// (`supported`), a sampled view (a storage view carries none, Ok(0)), and (VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456) a value no larger than the
/// absolute index of the view's last mip level, `base_level + view_levels - 1` (not `view_levels - 1`). Anything else refuses by
/// name. A value at or below BASE_LEVEL * 256 maps with no clamp at all and on every device (covdesc R3): Vulkan "Image Level(s) Selection"
/// is `d' = max(level_base + clamp(lambda, 0, q), minLod_imageView)` with `level_base = baseMipLevel`, and the first term is never below
/// `level_base`, so a `minLod_imageView` at or below it cannot change `d'`; a storage view reads `level_base` only (one level, BASE_LEVEL),
/// so it never sees a minLod either. The answer is 0 (no extension, no view key difference) for a sampled view, a storage view and a device
/// without the `minLod` feature alike. Above BASE_LEVEL * 256 the rules above stand.
/// Cost: once per view (nothing per draw; the view is made once and kept by `ViewKey`); one compare more.
pub fn view_min_lod(t: &Tsharp, view_levels: u32, write: bool, supported: bool, uses: ImageUses) -> Result<u32, &'static str> {
    if t.min_lod <= t.base_level * 256 {
        return Ok(0);
    }
    // A storage (write) view only loads, stores or atomics at the level its instruction names inside the view: image_load, image_store and the atomics
    // compute no LOD, so a T# MIN_LOD cannot reach them (RDNA2 ISA Tables 45 and 46, the same source as the rule above for a sampled view's fetch and
    // store uses). Vulkan's storage view does not use `minLod`. The view carries none (Ok(0)), on any device (G483, G397: the PC way, not a refusal).
    if write {
        return Ok(0);
    }
    let last = (t.base_level + view_levels.saturating_sub(1)) * 256;
    let past = t.min_lod > last;
    // MIN_LOD past the view's last level (covdesc2t R2, owner G397; covdesc2t2 R2b). The T# MIN_LOD is the lower clamp of the LOD a sampling instruction
    // computes (RDNA2 ISA Tables 45 and 46: the S# MIN_LOD and MAX_LOD are "in resource view space (0.0 = T#.base_level)" and the T# view runs
    // BASE_LEVEL..LAST_LEVEL; best evidence, G391, named), so:
    // * a view whose uses are samples, gathers and depth-comparison samples only takes the level clamp: Vulkan's own clamp is the same, "Image Level(s) Selection" gives
    //   `d' = max(level_base + clamp(lambda, 0, q), minLod_imageView)` with `level_base + q` the view's last level, so every `minLod` at or above `level_base + q`
    //   selects level `q` in both mip modes, and VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456 allows exactly `level_base + q`. The view carries `level_base + q`; a one
    //   level view needs no minLod at all (the level is the base on every device).
    // * a view whose uses are fetches and stores only computes no LOD: the level of a texel fetch is the instruction's operand, clamped into the view (ISA 8.2, image_load
    //   and image_load_mip address "the largest miplevel in resource view" or the named level), so no MIN_LOD can reach it and the view carries none (Ok(0)), on any device
    //   (Vulkan treats a fetched level below `minLod` as out of bounds, which is why none may be carried).
    // * a view that mixes the two, or any other use (atomics, resource info, LOD query: no source gives their result under a MIN_LOD past the view), cannot be one
    //   VkImageView (one carries the clamp, the other must not; the translator binds one view for each T#): `texture_min_lod_beyond_view`.
    // Cost: two compares more, once per view made.
    let sample_like = uses.sample || uses.gather || uses.compared;
    let other = uses.other && !uses.compared;
    if past && (uses.fetch || uses.store) && !sample_like && !other {
        return Ok(0);
    }
    let sample_only = sample_like && !uses.fetch && !other && !uses.store;
    // A view of one level (covdesc2t3 R2c): the clamp has no level to choose between. Vulkan's level selection `d' = max(level_base + clamp(lambda, 0, q), minLod_imageView)` has
    // `q = 0`, so a sample reads `level_base` with or without a minLod, and a fetch or a gather names the one level the view has: no use that computes a texel can tell
    // the clamp from none. So the view carries none, whatever mix of samples, gathers, fetches and compares the T# is read by (an `other` use, resource info or a LOD query,
    // reports the LOD itself, which a minLod past the view changes: those keep the rule below).
    if past && !other && last == t.base_level * 256 {
        return Ok(0);
    }
    // MIN_LOD past a multi-level view that the one view cannot carry: samples mixed with fetches or stores (the view carries no clamp for the fetch), or a device without
    // the view's `minLod` (covdesc2t6 R1, owner G397). The PC way is the SAMPLER's clamp, not the view's: Vulkan's level selection `d' = max(level_base + clamp(lambda, 0, q),
    // minLod_imageView)` takes `lambda` after the sampler's `minLod` and `maxLod` clamp (`lambda' = clamp(lambda, minLod_sampler, maxLod_sampler)`), so a sampler whose `minLod` and
    // `maxLod` are `q` (the view's last level in view space) selects level `q` for every sample and gather, and a texel fetch ignores the sampler, so it reads the level its
    // operand names. The view then carries none (Ok(0)) and the sampler of each (T#, S#) pair carries `sampler_lod_floor` (`SampleUses::lod_floor`; one stored program form
    // serves every clamp, G254). An `other` use (atomics, resource info, a LOD query) reports a LOD or writes, which no source gives under the clamp: it keeps its refusals.
    if past && sample_like && !other && !(sample_only && supported) {
        return Ok(0);
    }
    if !supported {
        return Err(name::TEXTURE_MIN_LOD);
    }
    match (past, sample_only) {
        (false, _) => Ok(t.min_lod),
        (true, true) => Ok(last),
        (true, false) => Err(name::TEXTURE_MIN_LOD_RANGE),
    }
}

/// The `NFRAME LIVE` status row's carry counts of the DCC key routes (G487, unit DK): the metadata the game wrote taken again from memory when an
/// image was made (`dcckeys::DCC_KEYS_RETAKEN`), the stale fills a bind went past (`dcckeys::DCC_STALE_PASSED`) and the parked tails dropped to be
/// made again from memory (`fresh::PARKED_TAIL_RETAKEN`), and the clear-plane producer proofs a bind went past (`CLEAR_PLANE_PRODUCER_CARRIED_COUNT`). Four relaxed
/// loads per status print, nothing per draw or dispatch. Leading space, as the row's other parts have.
pub fn dcc_carry_row() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    format!(" dcc_keys_retaken={} dcc_stale_passed={} parked_tail_retaken={} clear_plane_producer_carried={}",
        super::refill::dcckeys::DCC_KEYS_RETAKEN.load(Relaxed),
        super::refill::dcckeys::DCC_STALE_PASSED.load(Relaxed),
        super::fresh::PARKED_TAIL_RETAKEN.load(Relaxed),
        CLEAR_PLANE_PRODUCER_CARRIED_COUNT.load(Relaxed))
}

/// The minimum LOD a SAMPLER carries for the T# `raw` that a sampled view of it reads, in 1/256 of a LOD in the view's space (0.0 = BASE_LEVEL, as Vulkan's
/// `minLod` and `maxLod` of a sampler): the view's last level, `(LAST_LEVEL - BASE_LEVEL) * 256`, when the T# MIN_LOD is past it (`view_min_lod`; RDNA2 ISA Table 45
/// "min lod ... 4.8" is the lower clamp of the LOD a sampling instruction computes, so a MIN_LOD at or above the view's last level selects that level in both mip modes),
/// and 0 (no clamp: the sampler is the S#'s own) for every other T#. The sampler's `minLod` and `maxLod` are both set to it (`sampler_inner_with`): Vulkan clamps
/// the sample's LOD into `[minLod, maxLod]`, so the level selected is the last one whatever the S# range and the computed LOD are, and a one level view, a T# with
/// MIN_LOD at or below its BASE_LEVEL (the clamp never acts: `view_min_lod`) and an MSAA type (types 14 and 15 are fetched, never filtered) keep 0. The T# MIN_LOD is
/// counted from level 0 of the image (`view_min_lod`), so past the last level means above `LAST_LEVEL * 256`. Every T# value maps (0 to 4095). Pure.
/// Cost: one decode and two compares per pair or table entry when a sampler is chosen for it (once per stage build of a draw, once per dispatch), nothing per draw beyond.
pub fn sampler_lod_floor(raw: &[u32; 8]) -> u16 {
    if matches!(raw[3] >> 28, 14 | 15) {
        return 0;
    }
    let t = Tsharp::decode(raw);
    // The view's own range (`view_range`: LAST_LEVEL and MAX_MIP taken into the chain), the same `view_levels` `view_min_lod` is given by the image store.
    let (first, last) = view_range(&t);
    let q = last - first;
    if q == 0 || t.min_lod <= (t.base_level + q) * 256 {
        return 0;
    }
    (q * 256) as u16
}

/// The sampler state of `spec` under the T# MIN_LOD clamp `floor` (`sampler_lod_floor`; 0 returns the spec as it is): Vulkan's sampler `minLod` and `maxLod` are both the floor, so the
/// LOD of every sample and gather is clamped to the view's last level (Vulkan, "LOD Operation": `lambda'` is `lod_max` above `maxLod`, `lod_min` below `minLod`, with `lod_min` and `lod_max` the sampler's `minLod` and `maxLod`; then "Image Level(s) Selection":
/// `d' = max(level_base + clamp(lambda, 0, q), minLod_imageView)`; with `lambda' = q` and `q` the view's last level index, level `q` is chosen in both mip modes; a mip filter of
/// none, whose recipe is `[minLod, minLod + 0.25]`, still rounds to `q`). A sampler of unnormalized coordinates must have `minLod` and `maxLod` zero (VkSamplerCreateInfo valid usage for `unnormalizedCoordinates`) and
/// its views are one level (`unnorm_verdict`), which has no floor: reached only by a caller that broke that rule, refused by name. Cost: a compare; two stores when the floor is set.
pub(super) fn lod_floor_spec(spec: rres_sampler::SamplerSpec, floor: u16) -> Result<rres_sampler::SamplerSpec, &'static str> {
    if floor == 0 {
        return Ok(spec);
    }
    if spec.unnormalized {
        return Err(name::TEXTURE_MIN_LOD_RANGE);
    }
    Ok(rres_sampler::SamplerSpec { min_lod: u32::from(floor), max_lod: u32::from(floor), ..spec })
}

/// One DST_SEL component selector (3 bits, RDNA2 ISA Table 45 DST_SEL_X/Y/Z/W): 0 is 0, 1 is 1, 4 to 7 are X, Y, Z, W. 2 is `SQ_SEL_N_BC_1` (PAL
/// `gfx9_plus_merged_enum.h` `SQ_SEL_N_BC_1 = 2`: "N BC" read as "not border colour", one) and 3 is `SQ_SEL_RESERVED_1` (the same header). Best evidence (G391, named)
/// for 2: a constant 1 for every texel that is not a border-colour texel, so the component is ONE, exact where no border texel can be read (a fetch, or a
/// sample or gather whose S# addresses no border: `border_check` refuses the other case by name, `texture_dst_sel_n_bc_1_border`). 3 is read as ONE as well
/// (covdesc2t2, the rule covdesc2v used for the V#: the ISA defines only 0, 1 and 4 to 7, PAL names 2 and 3 `N_BC_1` and `RESERVED_1`, both end in the digit
/// 1 and both have the low bit of SEL_1 set, so both are the constant 1; no source gives the reserved value a border-dependent result, so it has no border
/// case). Every 3-bit value now has a meaning. Cost: none beyond the match.
fn component(sel: u16) -> Option<vk::ComponentSwizzle> {
    let result = match sel & 7 {
        0 => vk::ComponentSwizzle::ZERO,
        1..=3 => vk::ComponentSwizzle::ONE,
        4 => vk::ComponentSwizzle::R,
        5 => vk::ComponentSwizzle::G,
        6 => vk::ComponentSwizzle::B,
        _ => vk::ComponentSwizzle::A,
    };
    #[cfg(test)]
    descriptor_branch!(root TextureSelect, true);
    Some(result)
}

/// Whether the T#'s format makes a Vulkan view of an sRGB encoded format.
pub fn view_format_is_srgb(t: &[u32; 8]) -> bool {
    vkformat::kind_format(Tsharp::decode(t).format).is_some_and(is_srgb_format)
}

/// What a sample use tells the sampler decode (`rres_sampler::SampleUses`), for the compute lane, which names no `native_pass` module.
pub(in crate::gpu) type SampleUses = rres_sampler::SampleUses;

/// Bit 12 of the DST_SEL field of a border mapping (`border_map`): the view is an integer format, so its sampler object takes the INT
/// forms of the border colour. (A DST_SEL has 12 bits; the key word of a mapping, `bindless::border_word`, holds 16.)
pub const BORDER_INT: u16 = 0x1000;

/// Whether the T#'s format makes a Vulkan view of an integer format (UINT or SINT).
pub fn view_format_is_int(t: &[u32; 8]) -> bool {
    vkformat::kind_format(Tsharp::decode(t).format).is_some_and(is_int)
}

/// The border colour mapping a sampler needs when the S# `s` is used with the image whose T# is `t`: None when the sampler object of the S#
/// alone is the right one, else `Some((DST_SEL | BORDER_INT?, sRGB))`, the key of the sampler object that carries what this use needs:
/// * the component mapping, when the S# border is opaque black (BORDER_COLOR_TYPE 1, RDNA2 ISA, S# word 3 bits 31:30) and the view's DST_SEL
///   is not the identity (XYZW, 0xfac). Vulkan (VkSamplerBorderColorComponentMappingCreateInfoEXT, `borderColorSwizzle`): only an opaque black
///   (or custom) border colour is remapped to the view's components, and a view of the identity components needs none; a transparent black
///   or opaque white border holds one value in every component, so a selector of 0 or 1 gives its own constant whatever the border holds.
///   `borderColorSwizzleFromImage` makes the implementation read the view's mapping: the sampler needs none. The mapping is exactly the view's:
///   the sampler key is (S# state, DST_SEL, sRGB), so two views share a sampler object only when their mappings are one.
/// * the integer class (`BORDER_INT`), when the S# addresses with its border (`uses_border`), the view is an integer format and the border colour is one of the three predefined ones. Vulkan
///   (Image Operations, "Instruction/Format/Sampler/Image View Validation"): a sampler whose `borderColor` is an integer type used with an
///   image view whose format is not an integer one, and one whose `borderColor` is a float type used with a view that is not a float one,
///   return poison; "Border Replacement" gives the INT and FLOAT forms of each colour (`VK_BORDER_COLOR_INT_OPAQUE_BLACK`: [0, 0, 0, 1]).
///   A view of an integer format therefore takes the INT form of the border it states (transparent black, opaque black, opaque white).
/// A custom border (type 3) takes the same mapping and class as the opaque black one where it clamps to the border: the colour is the table's (`rres_sampler::BorderTable`),
/// and `border_check` names the use whose table the caller did not prove.
pub fn border_map(s: &[u32; 4], t: &[u32; 8]) -> Option<(u16, bool)> {
    const IDENTITY_DST_SEL: u16 = 0xfac;
    let ty = s[3] >> 30;
    // A custom border (type 3) is the colour of the border colour table where the S# clamps to its border (`uses_border`); otherwise the colour is never read.
    let custom = ty == 3 && uses_border(s);
    // The view's own components (a format whose Vulkan components run in another order than the T#'s channels: `vkformat`).
    let dst = if ty == 1 || custom { vkformat::view_dst_sel(&Tsharp::decode(t)) } else { (t[3] & 0xfff) as u16 };
    let int = (ty != 3 || custom) && uses_border(s) && view_format_is_int(t);
    let swizzle = (ty == 1 || custom) && dst != IDENTITY_DST_SEL && !crate::gpu::vk::border_color_swizzle_from_image();
    match (swizzle, int) {
        (false, false) => None,
        (true, _) => Some((dst | if int { BORDER_INT } else { 0 }, view_format_is_srgb(t))),
        (false, true) => Some((IDENTITY_DST_SEL | BORDER_INT, false)),
    }
}

/// Whether the S# addresses with the border colour on any of its three axes: a clamp mode of 4 to 7 (RDNA2 ISA Table 46, S# word 0, CLAMP_X
/// bits 2:0, CLAMP_Y 5:3, CLAMP_Z 8:6: 0 Wrap, 1 Mirror, 2 ClampLastTexel, 3 MirrorOnceLastTexel, 4 ClampHalfBorder, 5 MirrorOnceHalfBorder,
/// 6 ClampBorder, 7 MirrorOnceBorder). Mesa's `si_tex_wrap` (AMD-authored, radeonsi) makes the same four the modes that take the border
/// colour: `is_wrap_mode_legal` lists `PIPE_TEX_WRAP_CLAMP` (-> CLAMP_HALF_BORDER), `_CLAMP_TO_BORDER` (-> CLAMP_BORDER), `_MIRROR_CLAMP`
/// (-> MIRROR_ONCE_HALF_BORDER) and `_MIRROR_CLAMP_TO_BORDER` (-> MIRROR_ONCE_BORDER) together. The Vulkan wrapping operation (spec,
/// "Wrapping Operation": only "clamp to border" gives `clamp(i, -1, size)`, every other mode an `i` inside `[0, size - 1]`; "Border
/// Replacement": "out of bounds texels are replaced with a value based on the image format and the borderColor") reads the border for
/// `VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER` alone, the only one of the card's modes this gate sees served (`rres_sampler::decode_for` refuses
/// 4, 5 and 7 by name, `rres_sampler_addr_mode`, before any sampler object exists); the gate names all four, so the class of the border is
/// decided for every S# that can read one. Cost: three shifts and masks, on the CPU once per S# use and in the resolver kernel once per S#.
pub fn uses_border(s: &[u32; 4]) -> bool {
    (0..3).any(|axis| (s[0] >> (3 * axis)) & 4 != 0)
}

/// [`border_map`], or the named refusal `sampler_border_custom_mapped` for an S# whose border colour is the custom one (BORDER_COLOR_TYPE 3, read from the
/// border colour table: TA_BC_BASE_ADDR) used with a view whose DST_SEL is not the identity or whose format is an integer one, when the caller has no proof
/// of the table's colour (`border_check_proven` is the same without the refusal): the view would remap or reclass a colour nothing here knows. (An S# of type 3 whose
/// colour is not proven is refused when its sampler object is made, `rres_sampler_border_table`; this names it at the use, in graphics, compute and image tables alike.)
pub fn border_check(s: &[u32; 4], t: &[u32; 8]) -> Result<Option<(u16, bool)>, &'static str> {
    if has_n_bc_1(t) && uses_border(s) {
        return Err(name::TEXTURE_DST_SEL_N_BC_1_BORDER);
    }
    if s[3] >> 30 == 3 && ((t[3] & 0xfff) as u16 != 0xfac || view_format_is_int(t)) {
        return Err(name::SAMPLER_BORDER_CUSTOM_MAPPED);
    }
    Ok(border_map(s, t))
}

/// Whether a DST_SEL component of the T# is `SQ_SEL_N_BC_1` (2): the component is 1 except for a border-colour texel (`component`).
pub fn has_n_bc_1(t: &[u32; 8]) -> bool {
    (0..4).any(|c| (t[3] >> (3 * c)) & 7 == 2)
}

/// [`border_check`] for an S# whose border colour table entry the caller proved (`BorderTable::Colour`) or that needs none (no clamp-to-border axis): the
/// mapping and class of the view are `border_map`'s.
pub fn border_check_proven(s: &[u32; 4], t: &[u32; 8]) -> Option<(u16, bool)> {
    border_map(s, t)
}

/// The view's component mapping from the T#'s DST_SEL (x, y, z, w in 3 bits each). Every 3-bit value has a mapping (`component`, covdesc2t2 R5b), so the rule
/// `texture.component_select` accepts every selector and no T# is refused for its selects; the rule stays in the catalogue as an always-accepted guard.
pub fn swizzle_of(dst_sel: u16) -> Option<vk::ComponentMapping> {
    swizzle_of_evaluated(dst_sel, &mut Evaluation::off())
}

#[inline(always)]
pub(in crate::gpu::native_frame) fn swizzle_of_evaluated<P: EvaluationPolicy>(
    dst_sel: u16, evaluation: &mut Evaluation<'_, P>,
) -> Option<vk::ComponentMapping> {
    let result = decide_components(dst_sel, evaluation);
    adopt_components(result, evaluation)
}

#[inline(always)]
fn decide_components<P: EvaluationPolicy>(
    dst_sel: u16, evaluation: &mut Evaluation<'_, P>,
) -> Option<vk::ComponentMapping> {
    let selected = || Some(vk::ComponentMapping {
        r: component(dst_sel & 7)?,
        g: component((dst_sel >> 3) & 7)?,
        b: component((dst_sel >> 6) & 7)?,
        a: component((dst_sel >> 9) & 7)?,
    });
    rdna::decide!(P, evaluation, "range.tsharp.components.mapped", selected())
}

#[inline(always)]
fn adopt_components<P: EvaluationPolicy>(
    result: Option<vk::ComponentMapping>, evaluation: &mut Evaluation<'_, P>,
) -> Option<vk::ComponentMapping> {
    rdna::consume_decision!(P, evaluation, "range.tsharp.components.use", result)
}

pub(in crate::gpu::native_frame) fn what_if_components(
    shadow: &mut super::super::issue::allwhy::what_if::Scope, at: super::super::compute::At,
    selectors: [Option<u16>; 4],
) {
    use super::super::issue::allwhy::what_if::{Outcome, Rule};
    // RDNA2 ISA Table 45: DST_SEL_{X,Y,Z,W} are each three bits. Every value has a mapping (`component`), so every encoding passes.
    let pass_bits = (0..8).filter(|&sel| component(sel).is_some()).fold(0, |bits, sel| bits | (1 << sel));
    for (channel, selector) in selectors.into_iter().enumerate() {
        let outcome = selector.map_or(Outcome::Finite { encodings: 8, pass_bits },
            |sel| Outcome::Exact(component(sel).is_some()));
        shadow.predicate_check(at, Rule::TextureSelect, channel as u8, outcome, selector.map(u64::from), "tsharp::component");
    }
}

pub const IDENTITY: vk::ComponentMapping = vk::ComponentMapping { r: vk::ComponentSwizzle::IDENTITY, g: vk::ComponentSwizzle::IDENTITY, b: vk::ComponentSwizzle::IDENTITY, a: vk::ComponentSwizzle::IDENTITY };

/// The array layers a T#'s view names (first, count), as `texture_spec` derives them (a 2D or 3D view is layer 0 alone);
/// for the write ledger, which is by layer. The words are decoded the way `texture_spec` does and not checked.
pub fn texture_layers(words: &[u32; 8]) -> (u32, u32) {
    let t = Tsharp::decode(words);
    match t.ty {
        11 | 12 | 13 | 15 => (t.base_array, t.depth.max(1).saturating_sub(t.base_array).max(1)),
        _ => (0, 1),
    }
}

/// The refusal of a storage view (`write`) of a T# whose stored channels sit in other components of its Vulkan format than their own
/// (`TextureSpec::chan`): a storage view keeps the identity mapping, so the shader's channel x would be the format's R and not the stored
/// channel 0. A sampled view carries the order in its component mapping and has none. Cost: one comparison a view made.
pub fn storage_view_refusal(s: &TextureSpec, write: bool) -> Option<&'static str> {
    (write && s.chan != vkformat::IDENTITY_CHAN).then_some(name::TEXTURE_STORAGE_CHANNEL_ORDER)
}

/// The pure T# decode: the 8 words in, a checked description or a named refusal out. Checks run in this order:
/// unread bits, type, format, swizzle, mip range (the min lod is the view's: [`view_min_lod`]). The layout (`detile.rs`, the console's own pipe count) is
/// not a refusal here: a surface `detile.rs` cannot lay out is a hole.
pub fn texture_spec(words: &[u32; 8]) -> Result<TextureSpec, &'static str> {
    texture_spec_with(words, false, ImageUses::default())
}

/// [`texture_spec`] for a program that proved which image operations use the texture.
pub fn texture_spec_for(words: &[u32; 8], uses: ImageUses) -> Result<TextureSpec, &'static str> {
    texture_spec_with(words, false, uses)
}

/// [`texture_spec`]; `lax` skips the unread-bits check (the sheet tool only: it shows textures the strict store
/// refuses, and lists the bits it ignored).
pub fn texture_spec_with(words: &[u32; 8], lax: bool, uses: ImageUses) -> Result<TextureSpec, &'static str> {
    texture_spec_levels(words, lax, false, false, uses)
}

/// [`texture_spec_with`] for the T# of a storage view (`storage`: a shader stores through it). A storage view is one level:
/// RDNA2 ISA Table 4x (MIMG opcodes) says `image_load` and `image_store` address the "largest miplevel in resource view", T#
/// BASE_LEVEL (Table 45: "largest mip level in the resource view"); only the `_mip` variants take another level, and those
/// are the `storage_mips` binding the stores' own lowering refuses. So LAST_LEVEL is not read, whatever it holds (the game's
/// own UAV T#s of a mip chain carry a LAST_LEVEL past the resource's last level): the decode checks the base level against the
/// resource's chain and takes the view as that one level.
pub fn texture_spec_view(words: &[u32; 8], lax: bool, uses: ImageUses, storage: bool) -> Result<TextureSpec, &'static str> {
    texture_spec_levels(words, lax, false, storage, uses)
}

/// [`texture_spec_with`]. `all_levels`: the mip range is not read; the resource is taken to hold every level its size
/// allows (an upper bound of its memory, for the extent of a write whose T# names a range the decode does not map).
pub(super) fn texture_spec_levels(words: &[u32; 8], lax: bool, all_levels: bool, storage: bool, uses: ImageUses) -> Result<TextureSpec, &'static str> {
    let result = texture_spec_mapped(words, lax, all_levels, storage, uses, vkformat::resolve);
    #[cfg(test)]
    if !lax && !all_levels { descriptor_branch!(ImageSpec, result.is_ok()); }
    result
}

/// Guest allocation fields from RDNA2 ISA Table 45. DST_SEL, sampler state,
/// and the shader's Vulkan view type do not enter the byte layout.
pub(super) fn saved_texture_layout(t: &Tsharp) -> Result<(SurfaceDesc, u32), &'static str> {
    let (slices, volume, msaa) = match t.ty {
        9 => (1, false, false),
        10 => match volume_uav_refusal(t, true, true) {
            None => (t.depth, true, false),
            Some(why) => return Err(why),
        },
        11 | 12 | 13 | 15 if t.raw[5] & 0xf != 0 => return Err("saved_tsharp_array_pitch_layout"),
        11 | 12 | 13 => (t.depth, false, false),
        14 => (1, false, true),
        15 => (t.depth, false, true),
        8 if !one_d_swizzle_mode(t.sw_mode) => return Err(name::TEXTURE_1D_LAYOUT),
        12 if !one_d_swizzle_mode(t.sw_mode) => return Err(name::TEXTURE_1D_LAYOUT),
        8 => (1, false, false),
        _ => return Err(name::TEXTURE_TYPE),
    };
    if t.base == 0 {
        return Err(name::TEXTURE_BASE);
    }
    // The resource count is MAX_MIP + 1. A larger LAST_LEVEL can describe
    // a storage view. When MAX_MIP is zero it does not prove any extra mips.
    // (A 3D UAV T# is the slices of one level: `volume_uav_refusal`.)
    let levels = if msaa || volume_uav(t) { 1 } else { t.max_mip + 1 };
    // A 1D T# is a height-1 image: its HEIGHT field is not read (`one_d_height`).
    let height = one_d_height(t);
    let longest = t.width.max(height).max(if volume { slices } else { 1 });
    // A named chain longer than the size allows holds no more than the size's own levels (`effective_mips`).
    let levels = levels.min(32 - longest.leading_zeros());
    let samples = if msaa { super::msaaimg::samples_of_tsharp(t.base_level, t.last_level, t.max_mip)? } else { 1 };
    let desc = SurfaceDesc { sw_mode: t.sw_mode, format: t.format, width: t.width, height,
        levels, slices, linear_pitch: linearpitch::linear_pitch(t)? };
    Ok((desc, samples))
}

/// The swizzle modes a 1D or 1D-array T# can carry (covdesc2t R6): AMD's address library `Gfx10Lib::ValidateSwModeParams` takes a 1D resource in
/// `Gfx10Rsrc1dSwModeMask` only: `ADDR_SW_LINEAR`, the Z_X and R_X modes of 64 KiB (and the variable-size twins, which this engine does not lay out);
/// `addrtypes.h` numbers them 0, `ADDR_SW_64KB_Z_X` 24 and `ADDR_SW_64KB_R_X` 27. Every other mode is `texture_1d_layout_unmodeled`.
pub(super) fn one_d_swizzle_mode(sw: u32) -> bool {
    matches!(sw, 0 | 24 | 27)
}

/// The height the layout of a T# has: 1 for a 1D or 1D-array T# (RDNA2 ISA 8.2 MIMG address table: a 1D access has x only, so the HEIGHT field is not read
/// by it; AMD's address library lays a 1D resource out by the same code as a 2D one, `Gfx10Lib` has no 1D-specific surface path and only a 1D mode mask,
/// and `InitEquationTable` builds no equation of its own for 1D: the surface is the 2D one of height 1, best evidence, G391, named), else the field.
pub(super) fn one_d_height(t: &Tsharp) -> u32 {
    if matches!(t.ty, 8 | 12) { 1 } else { t.height }
}

pub(super) fn saved_texture_dcc(t: &Tsharp, desc: SurfaceDesc, samples: u32) -> Result<u64, &'static str> {
    if samples != 1 || !matches!(t.ty, 9 | 11 | 13) {
        return Err(metaclear::name::EXTENT_UNPROVEN);
    }
    let bytes = || super::detile::format_elem(t.format).ok()
        .and_then(|(log, block)| (!block).then_some(1 << log));
    texture_dcc_extent(t, desc.slices, desc.levels, bytes, || NativeLayout::for_game(&desc).ok().as_ref().map(dcc_tail))
        .map(|(_, bytes)| bytes)
}

fn texture_dim(t: &Tsharp) -> Result<Dim, &'static str> {
    texture_dim_of(t.ty, t.depth, t.base_array)
}

pub(in crate::gpu::native_frame) fn texture_dim_of(ty: u32, depth: u32, base_array: u32) -> Result<Dim, &'static str> {
    let dim = match ty {
        // 1D and 1D-array T#s (8, 12): the translator binds 1D shader images as 2D views of a height-1 image (`rdna::translate::bindless_dim`: "1D and 2D
        // images are 2D views"; a float coordinate is padded with the row centre 0.5 and an integer one with 0), so the image is a 2D image of height 1
        // (`one_d_swizzle_mode`, covdesc2t R6).
        8 | 9 => Some(Dim::D2),
        12 | 13 => Some(Dim::D2Array),
        11 if depth.saturating_sub(base_array) == 6 => Some(Dim::Cube),
        11 if depth.saturating_sub(base_array) % 6 == 0 && depth > base_array => Some(Dim::CubeArray),
        10 => Some(Dim::D3),
        14 => Some(Dim::D2Msaa),
        15 => Some(Dim::D2MsaaArray),
        _ => None,
    };
    #[cfg(test)]
    descriptor_branch!(ImageType, dim.is_some());
    dim.ok_or(name::TEXTURE_TYPE)
}

#[path = "tsharp/viewcheck.rs"]
mod viewcheck;
// The view of a T# the stage declares as another dimension than its own (`ViewForm`): its type, layers and what it asks of the image and the device.
#[path = "tsharp/viewform.rs"]
pub(in crate::gpu::native_frame) mod viewform;

fn texture_view_type(dim: Dim, write: bool) -> vk::ImageViewType {
    // A sampled cube uses the cube-array shader binding even for one cube.
    // VUID-VkImageViewCreateInfo-image-04972 limits multisampled views to
    // 2D or 2D_ARRAY, sampled or stored through (a storage view of a
    // multisampled T# is gated at its making, `msaaimg::store_view_refusal`).
    match dim {
        Dim::D2 | Dim::D2Msaa => vk::ImageViewType::TYPE_2D,
        Dim::D2Array | Dim::D2MsaaArray => vk::ImageViewType::TYPE_2D_ARRAY,
        Dim::Cube | Dim::CubeArray if !write => vk::ImageViewType::CUBE_ARRAY,
        Dim::Cube | Dim::CubeArray => vk::ImageViewType::TYPE_2D_ARRAY,
        Dim::D3 => vk::ImageViewType::TYPE_3D,
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn observe_texture_fields(
    words: [Option<u32>; 8], uses: Option<ImageUses>, storage: bool,
    watch: impl super::super::issue::allwhy::what_if::wifrange::Watch,
) {
    observe_texture_fields_in(words, uses, storage, None, watch);
}

pub(in crate::gpu::native_frame) fn observe_texture_fields_in(
    words: [Option<u32>; 8], uses: Option<ImageUses>, storage: bool, store: Option<&dyn ImageStore>,
    watch: impl super::super::issue::allwhy::what_if::wifrange::Watch,
) {
    use super::super::issue::allwhy::what_if::{Outcome as O, wifrange::RangeRule as R};
    // RDNA2 ISA Table 45. TYPE is word 3[31:28]. For cube views its
    // native shape also reads depth and base array from word 4.
    use super::super::issue::allwhy::what_if::DescriptorDomain as D;
    let type_field = words[3].map(|w| w >> 28);
    let layers = words[4].map(|w| ((w & 0x1fff) + 1, (w >> 16) & 0x1fff));
    let dim = |ty| {
        if ty == 11 { layers.map(|(depth, base)| texture_dim_of(ty, depth, base)) }
        else { Some(texture_dim_of(ty, 0, 0)) }
    };
    let type_outcome = match type_field {
        Some(ty) => dim(ty).map_or(O::DescriptorDomain(D::CubeLayers { ty: Some(ty) }), |result| O::Exact(result.is_ok())),
        None if layers.is_some() => {
            let pass_bits = (0..16).filter(|&ty| dim(ty).is_some_and(|d| d.is_ok())).fold(0, |bits, ty| bits | (1 << ty));
            O::Finite { encodings: 16, pass_bits }
        }
        None => O::DescriptorDomain(D::CubeLayers { ty: None }),
    };
    watch.predicate("tsharp::texture_dim_of").record(R::ImageType, 0, type_outcome, type_field.map(u64::from), Some(name::TEXTURE_TYPE));
    watch.texture_components(words[3].map(|w| (w & 0xfff) as u16));

    // BASE_ADDRESS is 40 encoded bits in 256-byte units (Table 45).
    // The native binding refuses zero. A known nonzero half proves it.
    let low = words[0];
    let high = words[1].map(|word| word & 0xff);
    let base = low.zip(high).map(|(lo, hi)| (u64::from(lo) | u64::from(hi) << 32) << 8);
    let base_result = match (low, high) {
        (Some(_), Some(_)) => O::Exact(base.is_some_and(texture_base_valid)),
        (Some(lo), _) if lo != 0 => O::Exact(true),
        (_, Some(hi)) if hi != 0 => O::Exact(true),
        (None, Some(0)) => O::UnsignedWindow { lo: 1, hi: u32::MAX.into(), max: u32::MAX.into() },
        (Some(0), None) => O::UnsignedWindow { lo: 1, hi: 255, max: 255 },
        _ => O::UnsignedWindow { lo: 1, hi: (1 << 40) - 1, max: (1 << 40) - 1 },
    };
    watch.predicate("tsharp::texture_base_valid").record(R::ImageBase, 0, base_result, base, Some(name::TEXTURE_BASE));

    let format = words[1].map(|w| ((w >> 20) & 0x1ff) as u16);
    let native = format.map(vkformat::what_if_resolve);
    if let Some(format) = format {
        let candidate = super::super::issue::allwhy::what_if::wifrange::evaluate_range!(
            watch, "images/tsharp.rs::texture_spec_mapped", "descriptor.tsharp.format_encoding",
            "the known nine-bit texture format before applying its device offer", vkformat::preferred_evaluated, format);
        watch.predicate("vkformat::preferred").exact(R::ImageFormatEncoding, candidate.is_ok(), Some(u64::from(format)));
    } else {
        static ENCODINGS: std::sync::OnceLock<[u64; 8]> = std::sync::OnceLock::new();
        let blocks = ENCODINGS.get_or_init(|| std::array::from_fn(|block| {
            (0..64u16).filter(|&i| vkformat::preferred(64 * block as u16 + i).is_ok()).fold(0, |mask, i| mask | (1 << i))
        }));
        for (block, &pass_bits) in blocks.iter().enumerate() {
            // The operand is the base of this 64-encoding block.
            watch.predicate("vkformat::preferred").record(R::ImageFormatEncoding, block as u8, O::Finite { encodings: 64, pass_bits }, Some((64 * block) as u64), None);
        }
    }
    match native {
        Some(Ok(Some(_))) => watch.predicate("vkformat::resolve").exact(R::ImageFormat, true, format.map(u64::from)),
        Some(Err(name)) => watch.predicate("vkformat::resolve").record(R::ImageFormat, 0, O::Exact(false), format.map(u64::from), Some(name)),
        Some(Ok(None)) => watch.unknown(R::ImageFormat, "image_format_offer_unobserved"),
        None => match vkformat::what_if_format_blocks() {
            Some(blocks) => {
                for (block, pass_bits) in blocks.into_iter().enumerate() {
                    watch.predicate("vkformat::resolve").record(R::ImageFormat, block as u8, O::Finite { encodings: 64, pass_bits }, Some((64 * block) as u64), None);
                }
            }
            None => watch.unknown(R::ImageFormat, "image_format_device_offer_unobserved"),
        },
    }

    observe_unread_fields(words, watch);
    viewcheck::observe(words, uses, storage, native, store, watch);
    let width_low = words[1].map(|word| word >> 30);
    let width_high = words[2].map(|word| (word & 0xfff) << 2);
    let width = width_low.zip(width_high).map(|(lo, hi)| (lo | hi) + 1);
    let min_width = (width_low.unwrap_or(0) | width_high.unwrap_or(0)) + 1;
    let max_width = (width_low.unwrap_or(3) | width_high.unwrap_or(0x3ffc)) + 1;
    let step = if width_low.is_some() && width_high.is_none() { 4 } else { 1 };
    match (words[3].map(linearpitch::reads_pitch_msb_word), format, width, words[4]) {
        (Some(false), ..) => watch.predicate("linearpitch::linear_pitch_fields").record(R::ImagePitch, 0, O::NotApplicable("texture_has_no_linear_2d_pitch"), None, None),
        (Some(true), Some(format), Some(width), Some(word4)) =>
            watch.predicate("linearpitch::linear_pitch_fields").result(R::ImagePitch, &linearpitch::linear_pitch_fields(format, width, word4)),
        (form, format, _, word4) => watch.predicate("linearpitch::linear_pitch_fields").record(
            R::ImagePitch, 0, linearpitch::what_if_partial_pitch(format, (min_width, max_width, step), word4),
            format.map(u64::from), Some(if form.is_none() {
                "when_type_is_2d_and_sw_mode_is_linear"
            } else {
                "texture_linear_pitch_domain"
            }),
        ),
    }

    let max_mip = words[5].map(|word| (word >> 4) & 15);
    let Some(word3) = words[3] else {
        observe_msaa_storage(format, storage, false, watch);
        let outcome = O::DescriptorDomain(D::MsaaSamples { max_mip });
        watch.predicate("msaaimg::samples_of_tsharp").record(R::ImageSamples, 0, outcome, max_mip.map(u64::from), Some(name::TEXTURE_MSAA_RANGE));
        image_forms(uses, true, watch);
        image_volume_fields(None, format, watch);
        observe_unread_mips(storage, watch);
        return;
    };
    let ty = word3 >> 28;
    let base_level = (word3 >> 12) & 15;
    let last_level = (word3 >> 16) & 15;
    let samples = |max_mip| super::msaaimg::samples_of_tsharp(base_level, last_level, max_mip);
    match dim(ty) {
        None => {
            observe_unread_mips(storage, watch);
        }
        Some(Err(_)) => {
            for rule in [R::ImageMips, R::ImageSamples, R::ImageForms, R::ImageVolumeMode, R::ImageVolumeFormat, R::ImageSpec] {
                watch.record(rule, 0, O::NotApplicable("texture_type_refused"), None, None);
            }
        }
        Some(Ok(Dim::D2Msaa | Dim::D2MsaaArray)) => {
            observe_msaa_storage(format, storage, true, watch);
            if let Some(max_mip) = max_mip {
                watch.predicate("msaaimg::samples_of_tsharp").result(R::ImageSamples, &samples(max_mip));
            } else {
                let pass_bits = (0..16).filter(|&mip| samples(mip).is_ok()).fold(0, |bits, mip| bits | (1 << mip));
                watch.predicate("msaaimg::samples_of_tsharp").record(R::ImageSamples, 2, O::Finite { encodings: 16, pass_bits }, None, Some(name::TEXTURE_MSAA_RANGE));
            }
        }
        Some(Ok(dim)) => {
            // A 1D T# is a height-1 image: its HEIGHT field is not read (`one_d_height`).
            let _word2 = if matches!(ty, 8 | 12) { words[2].map(|w| w & !(0x3fff << 14)) } else { words[2] };
            observe_unread_mips(storage, watch);
            if dim == Dim::D2 {
                image_forms(uses, false, watch);
            }
            if dim == Dim::D3 {
                image_volume_fields(Some((word3 >> 20) & 31), format, watch);
            }
        }
    }
}

/// The storage rule of a multisampled T# in the what-if: exact where the format code is known (`texture_storage_allowed`), one finite domain per 64
/// format encodings where it is not and the T# is stored through (a view that is not stored through has no storage rule to fail), unknown where neither
/// the type nor the format is.
fn observe_msaa_storage(format: Option<u16>, storage: bool, type_known: bool, watch: impl super::super::issue::allwhy::what_if::wifrange::Watch) {
    use super::super::issue::allwhy::what_if::{Outcome as O, wifrange::RangeRule as R};
    let watch = watch.predicate("tsharp::texture_storage_allowed");
    match (format, storage) {
        (Some(code), _) => {
            let pass = texture_storage_allowed(true, storage, code);
            if type_known {
                watch.exact(R::ImageMsaaStorage, pass, Some(u64::from(code)));
            } else {
                watch.assumed(R::ImageMsaaStorage, 0, pass, "texture_type_is_2d_msaa_or_msaa_array", Some(u64::from(code)), None);
            }
        }
        (None, false) => {
            let pass = texture_storage_allowed(true, false, 0);
            if type_known {
                watch.exact(R::ImageMsaaStorage, pass, None);
            } else {
                watch.assumed(R::ImageMsaaStorage, 0, pass, "texture_type_is_2d_msaa_or_msaa_array", None, None);
            }
        }
        (None, true) if type_known => {
            static ENCODINGS: std::sync::OnceLock<[u64; 8]> = std::sync::OnceLock::new();
            let blocks = ENCODINGS.get_or_init(|| std::array::from_fn(|block| {
                (0..64u16).filter(|&i| msaa_storage_form(64 * block as u16 + i)).fold(0, |mask, i| mask | (1 << i))
            }));
            for (block, &pass_bits) in blocks.iter().enumerate() {
                // The operand is the base of this 64-encoding block.
                watch.record(R::ImageMsaaStorage, block as u8, O::Finite { encodings: 64, pass_bits }, Some((64 * block) as u64), Some(name::IMAGE_MSAA_STORAGE));
            }
        }
        (None, true) => watch.unknown(R::ImageMsaaStorage, "texture_type_and_format_unobserved"),
    }
}

pub(super) fn degamma_uses_allowed(uses: ImageUses, storage: bool) -> bool {
    !uses.no_degamma && !storage
}

/// Whether every use of an image a skip-degamma S# samples can share the one UNORM view of it (`ImageUses::unorm_view`): no other use, no store.
pub(super) fn skip_uses_allowed(uses: ImageUses, storage: bool) -> bool {
    !uses.no_skip && !storage
}

fn texture_forms_allowed(uses: ImageUses) -> bool { descriptor_branch!(ImageForms, !(uses.array_form && uses.plain_form)) }

/// Whether a multisampled T# of `format` (the T#'s own format code) has a storage form: a store through it is a multisampled storage image, which the
/// engine makes only for a format that is not block compressed and whose texel has an unsigned integer view of its size (1, 2, 4, 8 or 16 bytes,
/// `msaaimg::uint_format`; `msaaimg::shape` asks the storage use only then, as the engine's own kernels move the contents through that view). Pure and
/// device free; the device's own report (`shaderStorageImageMultisample`, the count list, the format's storage feature) is asked at the view's making.
fn msaa_storage_form(format: u16) -> bool {
    super::detile::format_elem(format).is_ok_and(|(_, block)| !block)
}

fn texture_storage_allowed(msaa: bool, storage: bool, format: u16) -> bool { descriptor_branch!(ImageMsaaStorage, !(msaa && storage) || msaa_storage_form(format)) }

fn texture_base_valid(base: u64) -> bool { descriptor_branch!(ImageBase, base != 0) }

fn volume_format_allowed(format: u16) -> bool {
    descriptor_branch!(ImageVolumeFormat, !super::detile::format_elem(format).is_ok_and(|(_, block)| block))
}

fn image_forms(uses: Option<ImageUses>, assume_2d: bool, watch: impl super::super::issue::allwhy::what_if::wifrange::Watch) {
    use super::super::issue::allwhy::what_if::{Outcome as O, wifrange::RangeRule as R};
    let watch = watch.predicate("tsharp::texture_forms_allowed");
    match uses {
        Some(uses) if assume_2d => watch.assumed(R::ImageForms, 0, texture_forms_allowed(uses), "texture_type_is_2d", None, None),
        Some(uses) => watch.exact(R::ImageForms, texture_forms_allowed(uses), None),
        None => watch.record(R::ImageForms, 0, O::Finite { encodings: 4, pass_bits: 0b0111 }, None,
            Some("two_dimensional_texture_uses_plain_bit0_array_bit1")),
    }
}

fn image_volume_fields(mode: Option<u32>, format: Option<u16>, watch: impl super::super::issue::allwhy::what_if::wifrange::Watch) {
    use super::super::issue::allwhy::what_if::{Outcome as O, wifrange::RangeRule as R};
    let watch = watch.predicate("tsharp::volume_format_and_mode");
    if let Some(mode) = mode {
        watch.exact(R::ImageVolumeMode, super::detile::volume_mode(mode), Some(u64::from(mode)));
    } else {
        let pass_bits = (0..32).filter(|&mode| super::detile::volume_mode(mode)).fold(0, |bits, mode| bits | (1 << mode));
        watch.record(R::ImageVolumeMode, 0, O::Finite { encodings: 32, pass_bits }, None, Some(name::TEXTURE_3D_MODE));
    }
    let accepts = volume_format_allowed;
    if let Some(format) = format {
        watch.exact(R::ImageVolumeFormat, accepts(format), Some(u64::from(format)));
    } else {
        static FORMATS: std::sync::OnceLock<[u64; 8]> = std::sync::OnceLock::new();
        let masks = FORMATS.get_or_init(|| std::array::from_fn(|i| {
            (0..64).filter(|&code| accepts(i as u16 * 64 + code)).fold(0, |mask, code| mask | (1 << code))
        }));
        for (part, &pass_bits) in masks.iter().enumerate() {
            watch.record(R::ImageVolumeFormat, part as u8, O::Finite { encodings: 64, pass_bits },
                Some((part * 64) as u64), Some(name::TEXTURE_3D_MIPS));
        }
    }
}

/// The rule `descriptor.tsharp.mips` as run-all observes it (covdesc2t2 R8b): every BASE_LEVEL, LAST_LEVEL and MAX_MIP the T# can hold has a view inside the chain
/// the size allows (`effective_mips`), so the rule accepts every encoding of the fields, under any width, height and depth. Its one outcome is exact.
fn observe_unread_mips(storage: bool, watch: impl super::super::issue::allwhy::what_if::wifrange::Watch) {
    use super::super::issue::allwhy::what_if::{Outcome as O, wifrange::RangeRule as R};
    let watch = watch.predicate("tsharp::mips_have_a_view");
    watch.record(R::ImageMips, u8::from(storage), O::Exact(true), None, Some("every_mip_range_has_a_view"));
}

/// Whether the view `effective_mips` makes of the T#'s fields lies inside the chain: the invariant of that function, for every field value (a coverage probe in a
/// unit build). Always true.
pub(in crate::gpu::native_frame) fn mips_have_a_view(base: u32, last: u32, max_mip: u32, longest: u32) -> bool {
    let (levels, first, end) = effective_mips(base, last, max_mip, longest);
    descriptor_branch!(ImageMips, first <= end && end < levels && levels <= (32 - longest.leading_zeros()).max(1))
}

/// The mip levels of a T#'s view, as the resource holds them (covdesc2t R8 and covdesc2t2 R8b, owner G397: every BASE_LEVEL, LAST_LEVEL and MAX_MIP value gets a
/// result, none is a refusal). Returns (resource levels, first level, last level) for the named fields and the longest side of level 0 (`longest`).
///
/// RDNA2 ISA Table 45: BASE_LEVEL "largest mip level in the resource view", LAST_LEVEL "smallest mip level in resource view", MAX_MIP "Resource MipLevels-1.
/// Describes the resource, as opposed to base-level and last-level which describes the resource-view" (MAX_MIP 0 names no chain here: the count the T# states
/// is then the larger of the two view fields plus one, as the decode always read it). A level the resource does not hold has no texels, so the chain is the
/// named count, never longer than the size allows (`floor(log2(longest)) + 1`: past the 1x1 level nothing exists; Vulkan's own count for the size,
/// "Image Mip Levels"), and the view is a range of that chain. Best evidence (G391, named), one rule for the three cases no source orders:
///   * LAST_LEVEL past the chain ends the view at the chain's last level (the hardware level clamp "in resource view space"; Vulkan "Image Level(s)
///     Selection" `d' = level_base + clamp(lambda, 0, q)` gives the view's last level for every LOD above it);
///   * BASE_LEVEL past the chain is the chain's last level (the same clamp from the other side: the largest level the view may name is the last one);
///   * BASE_LEVEL above LAST_LEVEL is a view of one level, BASE_LEVEL (the two clamps cannot both hold; the base is the field every storage and fetch use
///     reads, ISA "largest miplevel in resource view", so the one level is the base).
/// Cost: a few compares and one leading_zeros per T# use, no allocation; the same rule answers the decode, the levels a read reaches and the write ledger.
pub(in crate::gpu::native_frame) fn effective_mips(base: u32, last: u32, max_mip: u32, longest: u32) -> (u32, u32, u32) {
    let named = if max_mip > 0 { max_mip + 1 } else { base.max(last) + 1 };
    let chain = (32 - longest.leading_zeros()).max(1);
    let levels = named.min(chain);
    let first = base.min(levels - 1);
    let end = last.max(first).min(levels - 1);
    (levels, first, end)
}

/// The longest side of a T# as the decode counts it (a volume's depth counts, a 1D T# is one texel high, a multisampled T# is one level).
fn longest_side(t: &Tsharp) -> u32 {
    let height = if matches!(t.ty, 8 | 12) { 1 } else { t.height };
    if t.ty == 10 { t.width.max(height).max(t.depth) } else { t.width.max(height) }
}

/// The (first, last) level of a sampled T#'s view: `effective_mips`; a multisampled T# is its one level.
pub fn view_range(t: &Tsharp) -> (u32, u32) {
    if matches!(t.ty, 14 | 15) {
        return (0, 0);
    }
    let (_, first, last) = effective_mips(t.base_level, t.last_level, t.max_mip, longest_side(t));
    (first, last)
}

/// The level a storage or fetch view of a T# reads (BASE_LEVEL, inside the chain).
pub fn view_base_level(t: &Tsharp) -> u32 {
    view_range(t).0
}

/// The last level of a sampled T#'s view (`view_range`).
pub fn view_last_level(t: &Tsharp) -> u32 {
    view_range(t).1
}

/// Whether the view the T#'s fields name is not the view the engine makes (a field was clamped), for the census (`noted_t_mip_range_clamped`).
pub(in crate::gpu::native_frame) fn mips_clamped(base: u32, last: u32, max_mip: u32, longest: u32) -> bool {
    let (_, first, end) = effective_mips(base, last, max_mip, longest);
    first != base || end != last
}

/// The texture decode as run-all observes it, in the native order (`decide_texture_spec`: unread bits, base, type, multisample storage,
/// the multisample fields, the view forms, the volume mode, the format, the volume format, DST_SEL, the mips, the linear pitch). The
/// first refusal is the native stop and the only failing rule; a later rule's refusal is a research line (`NativeStop`). A format
/// the device offer cannot answer yet (`observe_resolve` Ok(None)) is unevaluated, not a stop: the rules after it stay findings.
pub(super) fn observe_spec(words: &[u32; 8], uses: ImageUses, storage: bool, stop: &mut super::super::issue::allwhy::NativeStop,
    evidence: &mut super::super::issue::allwhy::Evidence) -> Option<TextureSpec> {
    // One predicate over every unread field (`unread_bits_clear`): each set field is a detail of the one refusal.
    let mut unread = unread_fields(words).into_iter();
    if let Some((field, bits)) = unread.next() {
        stop.refuse(evidence, name::TEXTURE_WORDS, Some(format!("{field}={bits:#x}")));
        for (field, bits) in unread {
            evidence.detail(name::TEXTURE_WORDS, format!("{field}={bits:#x}"));
        }
    }
    let mut t = Tsharp::decode(words);
    if t.base == 0 {
        stop.refuse(evidence, name::TEXTURE_BASE, None);
    }
    let dim = match texture_dim(&t) {
        Ok(dim) => dim,
        Err(name) => {
            stop.refuse(evidence, name, None);
            for check in ["texture_view_shape", "texture_msaa", "texture_mips", "texture_layout"] {
                evidence.unevaluated(format!("{check}:image_dimension"));
            }
            return None;
        }
    };
    if matches!(t.ty, 8 | 12) {
        if !one_d_swizzle_mode(t.sw_mode) {
            stop.refuse(evidence, name::TEXTURE_1D_LAYOUT, None);
        }
        t.height = 1;
    }
    let msaa = matches!(dim, Dim::D2Msaa | Dim::D2MsaaArray);
    if msaa {
        if storage && !msaa_storage_form(t.format) {
            stop.refuse(evidence, name::IMAGE_MSAA_STORAGE, None);
        }
        super::msaaimg::observe_tsharp_sample_fields(t.base_level, t.last_level, t.max_mip, stop, evidence);
    }
    if dim == Dim::D2 && uses.array_form && uses.plain_form {
        stop.refuse(evidence, name::IMAGE_VIEW_FORMS_DIFFER, None);
    }
    if dim == Dim::D3 && !super::detile::volume_mode(t.sw_mode) {
        stop.refuse(evidence, name::TEXTURE_3D_MODE, None);
    }
    if dim == Dim::D3 && let Some(why) = volume_uav_refusal(&t, storage, crate::gpu::vk::image_sliced_view_of_3d()) {
        stop.refuse(evidence, why, None);
    }
    let format = match vkformat::observe_resolve(t.format) {
        Ok(Some(format)) => Some(format),
        Ok(None) => {
            evidence.unevaluated("texture_format:device_offer");
            None
        }
        Err(name) => {
            stop.refuse(evidence, name, None);
            None
        }
    };
    if dim == Dim::D3 && super::detile::format_elem(t.format).is_ok_and(|(_, block)| block) {
        stop.refuse(evidence, name::TEXTURE_3D_MIPS, None);
    }
    if let Err(name) = linearpitch::linear_pitch(&t) {
        stop.refuse(evidence, name, None);
    }
    let Some(format) = format else {
        evidence.unevaluated("texture_bind:mapped_device_format");
        return None;
    };
    match texture_spec_mapped(words, false, false, storage, uses, |_| Ok(format)) {
        Ok(spec) => Some(spec),
        Err(_) => {
            evidence.unevaluated("texture_bind:valid_descriptor");
            None
        }
    }
}

fn texture_spec_mapped(words: &[u32; 8], lax: bool, all_levels: bool, storage: bool, uses: ImageUses, resolve: impl FnOnce(u16) -> Result<vkformat::NativeFormat, &'static str>) -> Result<TextureSpec, &'static str> {
    texture_spec_evaluated(words, lax, all_levels, storage, uses, resolve, &mut Evaluation::off())
}

#[inline(always)]
pub(in crate::gpu::native_frame) fn texture_spec_evaluated<P: EvaluationPolicy>(
    words: &[u32; 8], lax: bool, all_levels: bool, storage: bool, uses: ImageUses,
    resolve: impl FnOnce(u16) -> Result<vkformat::NativeFormat, &'static str>,
    evaluation: &mut Evaluation<'_, P>,
) -> Result<TextureSpec, &'static str> {
    let result = decide_texture_spec(words, lax, all_levels, storage, uses, resolve, evaluation);
    rdna::consume_decision!(P, evaluation, "range.tsharp.spec.use", result)
}

#[inline(always)]
fn decide_texture_spec<P: EvaluationPolicy>(
    words: &[u32; 8], lax: bool, all_levels: bool, storage: bool, uses: ImageUses,
    resolve: impl FnOnce(u16) -> Result<vkformat::NativeFormat, &'static str>,
    evaluation: &mut Evaluation<'_, P>,
) -> Result<TextureSpec, &'static str> {
    if !lax && !unread_bits_clear(words, evaluation) {
        return Err(name::TEXTURE_WORDS);
    }
    let t = Tsharp::decode(words);
    if !valid_texture_base(t.base, evaluation) {
        return Err(name::TEXTURE_BASE);
    }
    let dim = checked_texture_dim(&t, evaluation)?;
    let mut t = t;
    if matches!(t.ty, 8 | 12) {
        // A 1D or 1D-array T# (covdesc2t R6): the image is the 2D one of height 1, in a mode the 1D mask allows.
        if !one_d_swizzle_mode(t.sw_mode) {
            return Err(name::TEXTURE_1D_LAYOUT);
        }
        t.height = 1;
    }
    // A multisampled T#: the sample count is LAST_LEVEL's log2, BASE_LEVEL is 0 (RDNA2 ISA, image resource; `msaaimg::samples_of_tsharp`), and the
    // resource is one level. The view is that one level, so the level fields are read once here and are 0 and 0 below.
    let msaa = matches!(dim, Dim::D2Msaa | Dim::D2MsaaArray);
    if !valid_texture_storage(msaa, storage, t.format, evaluation) {
        // A store through a multisampled T# of a format that has no multisampled storage form (`msaa_storage_form`); the rest of the storage
        // rule is the device's, asked where the view is made.
        return Err(name::IMAGE_MSAA_STORAGE);
    }
    let samples = if msaa { checked_texture_samples(&t, evaluation)? } else { 1 };
    let mut t = t;
    if msaa {
        t.base_level = 0;
        t.last_level = 0;
        t.max_mip = 0;
    }
    // A 2D T# the stage's code reads as a 2D array of slice 0 (`stagedecode::dim_agrees`): the one-layer 2D-array view of its
    // layer, sampled or stored through (a storage view of a 2D image is a 2D-array view of layerCount 1 as well: Vulkan, "Image View
    // Type" table, a 2D-array view of a 2D image). A T# two bindings read in both forms is one view of one type, so it is refused.
    let array_view = dim == Dim::D2 && uses.array_form;
    if dim == Dim::D2 && !valid_texture_forms(uses, evaluation) {
        return Err(name::IMAGE_VIEW_FORMS_DIFFER);
    }
    if dim == Dim::D3 {
        // The same refusals as `texture_3d_bytes`: a mode `detile::volume_mode` lays out. (The T#'s SRV or UAV bit, w5 bit 0: a shader resource view
        // ignores BASE_ARRAY (ISA); a UAV is the window of slices 0..=DEPTH when it starts at 0, `volume_uav_refusal`, covdesc2t R7.)
        if !valid_volume_mode(t.sw_mode, evaluation) {
            return Err(name::TEXTURE_3D_MODE);
        }
        if let Some(why) = volume_uav_refusal(&t, storage, crate::gpu::vk::image_sliced_view_of_3d()) {
            return Err(why);
        }
        // (Every level of the volume is laid out: `detile::NativeLayout::for_game_3d` takes the mip chain of AMD's `ComputeSurfaceInfoMacroTiled`;
        // the level range is checked below as for any other T#, against the chain the volume's own size allows.)
    }
    let native = checked_texture_format(t.format, resolve, evaluation)?;
    let format = native.format;
    if dim == Dim::D3 && !valid_volume_format(t.format, evaluation) {
        return Err(name::TEXTURE_3D_MIPS);
    }
    let swizzle = vkformat::in_components(swizzle_of(t.dst_sel).ok_or(name::TEXTURE_DST_SEL)?, native.chan);
    // The resource's mip count (T# MAX_MIP) when it is set, else the view's last level, and the view's range in it (`effective_mips`: every value of
    // BASE_LEVEL, LAST_LEVEL and MAX_MIP has a result). (A volume's chain runs to 1x1x1: its depth counts in the longest side, Vulkan's
    // `floor(log2(max(width, height, depth))) + 1` levels.)
    let longest = if dim == Dim::D3 { t.width.max(t.height).max(t.depth) } else { t.width.max(t.height) };
    let (named_levels, first, end) = effective_mips(t.base_level, t.last_level, t.max_mip, longest);
    // A 3D UAV T# of level 0 holds the slices of that one level (`volume_uav_refusal`): the resource the engine makes is that level, whatever the chain.
    let levels = if all_levels { 32 - longest.leading_zeros() } else if dim == Dim::D3 && volume_uav(&t) && storage { 1 } else { named_levels };
    // A storage view reads BASE_LEVEL only (`texture_spec_view`): its LAST_LEVEL is not read and the view is that level.
    let mut t = t;
    if !all_levels {
        let viewable = valid_texture_mips(&t, longest, evaluation);
        debug_assert!(viewable, "every mip range has a view");
        t.base_level = first;
        t.last_level = if storage { first } else { end };
    }
    let layers = match dim {
        Dim::D2 | Dim::D3 | Dim::D2Msaa => 1,
        _ => t.depth.max(1),
    };
    let (base_layer, view_layers) = match dim {
        Dim::D2 | Dim::D3 | Dim::D2Msaa => (0, 1),
        _ => (t.base_array, layers.saturating_sub(t.base_array).max(1)),
    };
    let dim = if array_view { Dim::D2Array } else { dim };
    let depth = if dim == Dim::D3 { t.depth } else { 1 };
    let linear_pitch = checked_texture_pitch(&t, evaluation)?;
    let desc = SurfaceDesc { sw_mode: t.sw_mode, format: t.format, width: t.width, height: t.height, levels, slices: if dim == Dim::D3 { depth } else { layers }, linear_pitch };
    let layout = if dim == Dim::D3 {
        NativeLayout::for_game_3d(&desc)
    } else if msaa {
        NativeLayout::for_game_msaa(&desc, samples)
    } else {
        NativeLayout::for_game(&desc)
    };
    Ok(TextureSpec { t, format, chan: native.chan, dim, levels, layers, depth, samples, base_level: t.base_level, view_levels: t.last_level.saturating_sub(t.base_level) + 1, base_layer, view_layers, swizzle, layout, dcc: guest_compression_enabled(words), desc, slices: if dim == Dim::D3 { volume_window(&t) } else { (0, 0) } })
}

#[inline(always)]
fn unread_bits_clear<P: EvaluationPolicy>(words: &[u32; 8], evaluation: &mut Evaluation<'_, P>) -> bool {
    if descriptor_branch!(ImageBits, unread_field(words).is_none()) {
        rdna::decide!(P, evaluation, "range.tsharp.bits.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.tsharp.bits.refuse", false)
    }
}

#[inline(always)]
fn valid_texture_base<P: EvaluationPolicy>(base: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if texture_base_valid(base) {
        rdna::decide!(P, evaluation, "range.tsharp.base.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.tsharp.base.refuse", false)
    }
}

#[inline(always)]
fn valid_texture_storage<P: EvaluationPolicy>(msaa: bool, storage: bool, format: u16, evaluation: &mut Evaluation<'_, P>) -> bool {
    if texture_storage_allowed(msaa, storage, format) {
        rdna::decide!(P, evaluation, "range.tsharp.storage.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.tsharp.storage.refuse", false)
    }
}

#[inline(always)]
fn valid_texture_forms<P: EvaluationPolicy>(uses: ImageUses, evaluation: &mut Evaluation<'_, P>) -> bool {
    if texture_forms_allowed(uses) {
        rdna::decide!(P, evaluation, "range.tsharp.forms.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.tsharp.forms.refuse", false)
    }
}

#[inline(always)]
fn valid_volume_mode<P: EvaluationPolicy>(mode: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    if descriptor_branch!(ImageVolumeMode, super::detile::volume_mode(mode)) {
        rdna::decide!(P, evaluation, "range.tsharp.volume_mode.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.tsharp.volume_mode.refuse", false)
    }
}

#[inline(always)]
fn valid_volume_format<P: EvaluationPolicy>(format: u16, evaluation: &mut Evaluation<'_, P>) -> bool {
    if volume_format_allowed(format) {
        rdna::decide!(P, evaluation, "range.tsharp.volume_format.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.tsharp.volume_format.refuse", false)
    }
}

#[inline(always)]
fn checked_texture_dim<P: EvaluationPolicy>(t: &Tsharp, evaluation: &mut Evaluation<'_, P>) -> Result<Dim, &'static str> {
    match texture_dim(t) {
        Ok(value) => rdna::decide!(P, evaluation, "range.tsharp.type.accept", Ok(value)),
        Err(name) => rdna::decide!(P, evaluation, "range.tsharp.type.refuse", Err(name)),
    }
}

#[inline(always)]
fn checked_texture_samples<P: EvaluationPolicy>(t: &Tsharp, evaluation: &mut Evaluation<'_, P>) -> Result<u32, &'static str> {
    match super::msaaimg::samples_of_tsharp(t.base_level, t.last_level, t.max_mip) {
        Ok(value) => rdna::decide!(P, evaluation, "range.tsharp.samples.accept", Ok(value)),
        Err(name) => rdna::decide!(P, evaluation, "range.tsharp.samples.refuse", Err(name)),
    }
}

#[inline(always)]
fn checked_texture_format<P: EvaluationPolicy>(id: u16, resolve: impl FnOnce(u16) -> Result<vkformat::NativeFormat, &'static str>, evaluation: &mut Evaluation<'_, P>) -> Result<vkformat::NativeFormat, &'static str> {
    let native = resolve(id);
    #[cfg(test)]
    descriptor_branch!(ImageFormat, native.is_ok());
    match native {
        Ok(value) => rdna::decide!(P, evaluation, "range.tsharp.format.accept", Ok(value)),
        Err(name) => rdna::decide!(P, evaluation, "range.tsharp.format.refuse", Err(name)),
    }
}

/// The decision `range.tsharp.mips.accept` of a sampled or storage view's mip range (`mips_have_a_view`): taken for every T#.
#[inline(always)]
fn valid_texture_mips<P: EvaluationPolicy>(t: &Tsharp, longest: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    rdna::decide!(P, evaluation, "range.tsharp.mips.accept", mips_have_a_view(t.base_level, t.last_level, t.max_mip, longest))
}

#[inline(always)]
fn checked_texture_pitch<P: EvaluationPolicy>(
    t: &Tsharp, evaluation: &mut Evaluation<'_, P>,
) -> Result<Option<u32>, &'static str> {
    let pitch = linearpitch::linear_pitch(t);
    #[cfg(test)]
    if t.sw_mode == 0 && t.ty == 9 { descriptor_branch!(ImagePitch, pitch.is_ok()); }
    match pitch {
        Ok(value) => rdna::decide!(P, evaluation, "range.tsharp.pitch.accept", Ok(value)),
        Err(name) => rdna::decide!(P, evaluation, "range.tsharp.pitch.refuse", Err(name)),
    }
}

/// The guest memory a T# covers (every slice of its mip chain), or the name of why its extent is not known (the T#
/// or its layout is not modelled). The decode is the lax one: it only needs the geometry fields.
pub fn texture_bytes(words: &[u32; 8]) -> Result<super::compute::GuestRange, &'static str> {
    if Tsharp::decode(words).ty == 10 {
        return texture_3d_bytes(words);
    }
    let s = texture_spec_mapped(words, true, false, false, ImageUses::default(), vkformat::preferred)?;
    let len = target_spec::extent_bytes_with_samples(&s.desc, s.samples)?;
    s.t.base.checked_add(len).ok_or(name::TEXTURE_MIPS)?;
    Ok(super::compute::GuestRange { base: s.t.base, len })
}

/// The memory a shader store through this T# may write, for a command that was not recorded: [`texture_bytes`], and
/// where the T#'s mip range is not mapped (`texture_mip_range_unmapped`: the view's levels reach past the resource's
/// count as the T# names it) the memory of the whole chain the T#'s size allows. Every level of a resource lies in it,
/// whatever the range means, so it only ever bounds more than the exact extent would; a layout that cannot size that
/// chain refuses by its own name as before.
pub fn texture_write_bytes(words: &[u32; 8]) -> Result<super::compute::GuestRange, &'static str> {
    match texture_bytes(words) {
        Err(name::TEXTURE_MIPS) if Tsharp::decode(words).ty == 10 => texture_3d_bytes_levels(words, true),
        Err(name::TEXTURE_MIPS) => {
            let s = texture_spec_mapped(words, true, true, false, ImageUses::default(), vkformat::preferred)?;
            Ok(super::compute::GuestRange { base: s.t.base, len: extent_bytes(&s.desc)? })
        }
        other => other,
    }
}

/// The guest memory a T# covers as a command reads it (`texture_bytes`) with the volume of a 3D UAV T# of a level above 0 taken from the image store's creation record
/// (`ImageStore::uav_span_words`): ONE rule for a dispatch's image, a draw's storage image and a skipped command's, so a draw and a dispatch of one T# name the same bytes
/// (covdesc2t5). `write`: the T# is stored through. Where the store holds no such volume the span is the named `texture_3d_uav_depth_unknown`, never the T#'s own window geometry.
/// Cost: three compares per image (a map lookup for the named form).
pub fn texture_span(images: &dyn super::issue::seam::ImageStore, words: &[u32; 8], write: bool) -> Result<super::compute::GuestRange, &'static str> {
    match images.uav_span_words(words, write)? {
        Some(volume) => texture_bytes(&volume),
        None => texture_bytes(words),
    }
}

/// [`texture_span`] for the memory a skipped command's shader store may write ([`texture_write_bytes`]); `write` is always true.
pub fn texture_write_span(images: &dyn super::issue::seam::ImageStore, words: &[u32; 8]) -> Result<super::compute::GuestRange, &'static str> {
    match images.uav_span_words(words, true)? {
        Some(volume) => texture_write_bytes(&volume),
        None => texture_write_bytes(words),
    }
}

/// A 3D volume's memory (every level), from AMD's address library (`Lib::ComputeBlockDimensionForSurf`, `Gfx10Lib::ComputeSurfaceInfoMacroTiled`):
/// a thick mode (5, 9, 17, 21, 25, 26) has the block `Block1K_3d[element]` grown evenly over width, height and depth (the odd bit to depth
/// first, then height), a thin mode (24, 27) the 2D block with depth 1 (`detile::volume_block_log2`); the pitch and height round up to the
/// block, the depth to the block's slices, and a chain of several levels is the one of `NativeLayout::for_game_3d` (mip tail, slabs). Any other mode (`volume_mode`),
/// a block format, or an element that is not 1 to 16 plain bytes is refused by name.
fn texture_3d_bytes(words: &[u32; 8]) -> Result<super::compute::GuestRange, &'static str> {
    texture_3d_bytes_levels(words, false)
}

/// [`texture_3d_bytes`]; `all_levels`: the level range is not read, the volume is taken to hold every level its size allows (the bound of a
/// write whose T# names a range the decode does not map, `texture_write_bytes`).
fn texture_3d_bytes_levels(words: &[u32; 8], all_levels: bool) -> Result<super::compute::GuestRange, &'static str> {
    let t = Tsharp::decode(words);
    if t.base == 0 {
        return Err(name::TEXTURE_BASE);
    }
    if !super::detile::volume_mode(t.sw_mode) {
        return Err(name::TEXTURE_3D_MODE);
    }
    // The resource's level count: the same rule the 2D decode reads it by (`effective_mips`: T# MAX_MIP, else the larger view field, never longer than the
    // volume's size allows; every range has a count, covdesc2t2 R8b).
    let side = t.width.max(t.height).max(t.depth);
    let chain = 32 - side.leading_zeros();
    let levels = if all_levels { chain } else { effective_mips(t.base_level, t.last_level, t.max_mip, side).0 };
    let f = format_table::color(vkformat::preferred(t.format)?.format).ok_or(name::TEXTURE_FORMAT)?;
    if f.compressed() {
        return Err(name::TEXTURE_3D_MIPS);
    }
    // The whole chain (`NativeLayout::for_game_3d`: mips, the mip tail and the slabs of `blockSlices`); one level is the one mip.
    let layout = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: t.sw_mode, format: t.format, width: t.width, height: t.height, levels, slices: t.depth, linear_pitch: None }).map_err(|r| r.name())?;
    t.base.checked_add(layout.slice_size).ok_or(name::TEXTURE_MIPS)?;
    Ok(super::compute::GuestRange { base: t.base, len: layout.slice_size })
}

/// The sRGB twin of a UNORM format: the format of the same texel layout whose texels the sampler decodes from sRGB (Vulkan, "Format
/// Compatibility Classes": a `_UNORM` and its `_SRGB` format of one name are in one compatibility class, so an image made as one can be
/// viewed as the other when it is made with `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`). The formats the port's T# decode makes that have a twin:
/// the 8-bit ones and the block-compressed BC1, BC2, BC3 and BC7 (the ones `view_format_is_srgb` lists as sRGB). None for every other.
pub(super) use format_table::srgb_twin;

/// Whether forcing sRGB decode leaves the format unchanged.
pub(super) fn is_srgb_format(format: vk::Format) -> bool {
    format_table::color(format).is_some_and(|c| c.kind == rdna::format::Num::Srgb)
}

/// The sRGB twin an image of `format` is declared viewable as when it is made (`MUTABLE_FORMAT` and a format list of exactly the format and
/// its twin): the twin of `format` when the device offers image format lists (`vk::image_format_list`, Vulkan 1.2 core) and an image of the
/// shape can be made so (`supported`); None otherwise (a device without lists keeps every image as it was: a force-degamma use of it is
/// `texture_force_degamma_no_view_format`). Pure.
pub(super) fn srgb_pair_of(format: vk::Format, lists: bool, supported: bool) -> Option<vk::Format> {
    srgb_twin(format).filter(|_| lists && supported)
}

pub(super) fn is_int(format: vk::Format) -> bool {
    format_table::is_integer_color(format)
}

/// Whether an image of `format` holding all-zero bytes gives the zero texel (0, 0, 0, 0) to every fetch, so the value the device gives for a
/// non-resident region equals "zero out texel" (RDNA 2 ISA, sampler word 2 `blend_zero_prt`: "For PRT fetches, zero out texel if
/// not resident"). Vulkan, `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`: "access to non-resident regions of resources
/// will be guaranteed to return values as if the resource was populated with 0", so the engine's own zero bytes and a sparse image
/// give the same value, the format's reading of zero bytes. That is the zero texel only for an uncompressed format of four
/// components, alpha included: a block-compressed zero block decodes to a colour of its own (BC1 to opaque black), and a format with
/// fewer than four components returns its missing components as the format's own constants (alpha 1), which no source says the
/// hardware zero shares. It decides no refusal (owner G391): only the census suffix `:blend_zero_prt` (`count_device_value`), which keeps
/// the difference between the S# bit's zero texel and the device value visible for every other format.
pub(super) fn prt_zero_exact(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R4G4B4A4_UNORM_PACK16 | F::B4G4R4A4_UNORM_PACK16 | F::A4R4G4B4_UNORM_PACK16 | F::A4B4G4R4_UNORM_PACK16
            | F::R5G5B5A1_UNORM_PACK16 | F::B5G5R5A1_UNORM_PACK16 | F::A1R5G5B5_UNORM_PACK16
            | F::R8G8B8A8_UNORM | F::R8G8B8A8_SNORM | F::R8G8B8A8_USCALED | F::R8G8B8A8_SSCALED | F::R8G8B8A8_UINT | F::R8G8B8A8_SINT | F::R8G8B8A8_SRGB
            | F::B8G8R8A8_UNORM | F::B8G8R8A8_SNORM | F::B8G8R8A8_UINT | F::B8G8R8A8_SINT | F::B8G8R8A8_SRGB
            | F::A8B8G8R8_UNORM_PACK32 | F::A8B8G8R8_SNORM_PACK32 | F::A8B8G8R8_UINT_PACK32 | F::A8B8G8R8_SINT_PACK32 | F::A8B8G8R8_SRGB_PACK32
            | F::A2R10G10B10_UNORM_PACK32 | F::A2R10G10B10_SNORM_PACK32 | F::A2R10G10B10_UINT_PACK32 | F::A2R10G10B10_SINT_PACK32
            | F::A2B10G10R10_UNORM_PACK32 | F::A2B10G10R10_SNORM_PACK32 | F::A2B10G10R10_UINT_PACK32 | F::A2B10G10R10_SINT_PACK32
            | F::R16G16B16A16_UNORM | F::R16G16B16A16_SNORM | F::R16G16B16A16_UINT | F::R16G16B16A16_SINT | F::R16G16B16A16_SFLOAT
            | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT
    )
}

/// Whether a view's component mapping keeps the zero texel of `prt_zero_exact` a zero texel: no component is the constant one (a T#
/// DST_SEL of 1 returns 1 whatever the memory holds; no source says whether the hardware zero comes before or after it). A selector of
/// zero or of a component of the image gives zero. Like `prt_zero_exact` it only splits the census (`:blend_zero_prt`), it refuses nothing.
pub(super) fn prt_view_ok(m: &vk::ComponentMapping) -> bool {
    ![m.r, m.g, m.b, m.a].contains(&vk::ComponentSwizzle::ONE)
}

/// What a read (or store) through a view of `layers` (first, count) of an image of `format` that holds the non-resident layers `runs`
/// (`Entry::device_value`) adds to the census `prt_nonresident_device_value`: None when the view meets none of them; else the suffix bits
/// (`DV_BLEND_ZERO_PRT` for a fetch with the S# bit set where the zero texel is not what zero bytes decode to, `DV_TFE` for a TFE or LWE
/// fetch, `DV_WRITE` for a store) and the number of non-resident layers the view meets. Pure; never a refusal (owner G391).
pub(super) fn device_value_census(runs: &[(u32, u32)], format: vk::Format, layers: (u32, u32), swizzle: &vk::ComponentMapping, write: bool, uses: ImageUses) -> Option<(u8, u64)> {
    let met = device_layers_in(runs, layers.0, layers.1);
    if met == 0 {
        return None;
    }
    let mut bits = 0;
    if uses.prt_proven && !(prt_zero_exact(format) && prt_view_ok(swizzle)) {
        bits |= DV_BLEND_ZERO_PRT;
    }
    if uses.prt_tfe {
        bits |= DV_TFE;
    }
    if write {
        bits |= DV_WRITE;
    }
    Some((bits, met))
}

pub(super) fn is_compressed(format: vk::Format) -> bool {
    format_table::color(format).is_some_and(format_table::Color::compressed)
}

/// Whether an image is made cube compatible: a cube T# made it, or it is a 2D image of at least six layers whose width and
/// height are equal. Vulkan (VkImageCreateInfo, `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`): "imageType must be VK_IMAGE_TYPE_2D,
/// extent.width and extent.height must be equal, arrayLayers must be greater than or equal to 6", and the flag is what lets
/// a CUBE or CUBE_ARRAY view be made of the layers later. A game renders the faces of a cube map (a shadow map of a point
/// light) as the layers of an array target, and then reads the same memory through a cube T#; the image is made before
/// either use is known, so every square array of six layers or more is made so. The flag costs nothing per frame.
pub(super) fn cube_compatible(p: &Plan) -> bool {
    super::createinfo::cube_shape(p.cube, p.volume, p.depth, p.layers, p.width, p.height)
}

#[inline(always)]
fn device_view_result<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    create_view: impl FnOnce() -> Result<vk::ImageView, vk::Result>,
) -> Result<vk::ImageView, vk::Result> {
    match create_view() {
        Ok(view) => rdna::decide!(P, evaluation, "draw.target.device_view.created", Ok(view)),
        Err(why) => rdna::decide!(P, evaluation, "draw.target.device_view.failed", Err(why)),
    }
}

#[inline(always)]
fn take_device_view<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    create_view: impl FnOnce() -> Result<vk::ImageView, vk::Result>,
) -> Result<vk::ImageView, vk::Result> {
    let result = device_view_result(evaluation, create_view);
    rdna::consume_decision!(P, evaluation, "draw.target.device_view.consume", result)
}

/// Whether a view's result is the refusal of a sampled or storage 2D view of a volume made without `2D_VIEW_COMPATIBLE`
/// (`createinfo::view2d_refusal`): the T# history now shows the game views that volume as 2D.
fn refused_2d_view_of_volume<T>(view: &Result<T, &'static str>) -> bool {
    matches!(view, Err(why) if *why == super::createinfo::VIEW_2D_OF_3D_NOT_COMPATIBLE)
}

fn view_region(base: u64, image: vk::Image, key: ViewKey) -> super::super::issue::allwhy::ImageRegion {
    super::super::issue::allwhy::ImageRegion { base, image, aspect: key.aspect, levels: key.levels,
        layers: key.layers, rect: None, samples: None }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    fn texture_compare_candidate(s: &TextureSpec, write: bool, uses: ImageUses) -> Option<vk::Format> {
        if uses.compared && !write && !s.dcc && matches!(s.dim, Dim::D2 | Dim::D2Array | Dim::Cube | Dim::CubeArray) {
            depth_twin(s.format)
        } else {
            None
        }
    }

    pub(super) fn observed_texture_format(&self, s: &TextureSpec, write: bool, uses: ImageUses) -> vk::Format {
        Self::texture_compare_candidate(s, write, uses)
            .filter(|format| self.sampler_cache.compare_formats.get(format).copied().unwrap_or_else(|| Self::depth_compare_offer(*format)))
            .filter(|format| !self.compare_twin_unfed(s.t.base, &family_of_spec(s), *format))
            .unwrap_or(s.format)
    }

    /// A sampler from the S# and the recipe's compare flag (the seam's `sampler` has no flag: it passes false).
    pub fn sampler_cmp(&mut self, s: &[u32; 4], compare: bool) -> Result<vk::Sampler, &'static str> {
        self.sampler_inner(s, compare, rres_sampler::SampleUses::default())
    }

    #[inline]
    pub(super) fn sampler_spec_check<const OBSERVE: bool>(
        s: &[u32; 4], compare: bool, uses: rres_sampler::SampleUses, limits: vk::PhysicalDeviceLimits,
    ) -> super::super::draw::ProductionCheck<Result<rres_sampler::SamplerSpec, rres_sampler::SamplerRefusal>> {
        let caps = SamplerCaps { mirror_once: crate::gpu::vk::mirror_clamp(), max_lod_bias: limits.max_sampler_lod_bias, max_anisotropy: limits.max_sampler_anisotropy, anisotropy: crate::gpu::vk::sampler_anisotropy(), non_seamless: crate::gpu::vk::non_seamless_cube() };
        super::super::draw::sampler_spec_check::<OBSERVE>(s, compare, caps, uses)
    }

    pub(super) fn sampler_inner(&mut self, s: &[u32; 4], compare: bool, uses: rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        self.sampler_inner_with::<false>(s, compare, uses, None)
    }

    pub(super) fn sampler_inner_with<const OBSERVE: bool>(
        &mut self, s: &[u32; 4], compare: bool, uses: rres_sampler::SampleUses,
        visit: Option<&mut super::super::issue::allwhy::what_if::wifdraw::Visit<'_>>,
    ) -> Result<vk::Sampler, &'static str> {
        let border = uses.border_dst_sel;
        // The memo key holds what the decode reads of the uses (the border mapping, `non_volume`, `perf_mod` and `degamma_view`): a sampler
        // made under the proof of non-volume views, or under one perf_mod, is not handed to a use without it (the count by name and the
        // secondary bias differ), and the S# bit `force_degamma` makes a sampler only under the proof of the sRGB views (else it is refused).
        // The Vulkan sampler of a force-degamma S# is the one of the same words with the bit clear (`sampler_states`): the view is what differs.
        let key = (*s, compare, border, uses.non_volume, uses.perf_mod, uses.degamma_view, uses.minmax, uses.no_srgb_views, uses.unnorm, uses.border_table, uses.unorm_view, uses.lod_floor);
        if let Some(&v) = self.sampler_cache.samplers.get(&key) {
            return Ok(v);
        }
        let c = ctx();
        let caps = rres_sampler::native_caps(c);
        let mut decode = || if D::WHAT_IF && let Some(replay) = self.contents.ledger.diagnostics.range_replay() {
            let capture = super::super::issue::allwhy::what_if::wifrange::SamplerCapture::new(
                &mut replay.batch, replay.capture, replay.device_offer, self.contents.ledger.cmd,
            );
            rres_sampler::decode_for_with(*s, compare, caps, uses, &capture)
        } else {
            super::super::draw::sampler_spec_check::<false>(s, compare, caps, uses).value
        };
        let decoded = if OBSERVE && let Some(visit) = visit {
            super::super::draw::sampler_spec_at_with(s, compare, caps, uses, visit, decode)
        } else {
            decode()
        };
        let spec = decoded.map_err(|r| {
            self.sampler_cache.last_sampler_field = r.field;
            rres_sampler::refusal_name(r)
        })?;
        // The T# MIN_LOD past the view (`sampler_lod_floor`, covdesc2t6 R1): the sampler selects the view's last level, its `minLod` and `maxLod` both the level's index in the
        // view's space. A spec of an unnormalized-coordinates sampler has LOD 0 to 0 by Vulkan's rule (`unnorm_verdict` proves one level views only), so it cannot hold the clamp:
        // never reached (a one level view has no floor), and refused by name if it ever is.
        let spec = lod_floor_spec(spec, uses.lod_floor)?;
        // A state made before (another word set, the same Vulkan sampler): no new object.
        if let Some(&v) = self.sampler_cache.sampler_states.get(&(spec, border)) {
            self.sampler_cache.samplers.insert(key, v);
            return Ok(v);
        }
        // Vulkan spec, `VkPhysicalDeviceLimits::maxSamplerAllocationCount`: "the maximum number of sampler objects, as created by
        // vkCreateSampler, which can simultaneously exist on a device". A state past it is refused by name, never given a near sampler.
        if let Some(why) = super::samplercap::sampler_allocation_refusal(self.sampler_cache.sampler_states.len(), c.limits.max_sampler_allocation_count) {
            return Err(why);
        }
        // Vulkan, VkPhysicalDeviceCustomBorderColorPropertiesEXT::maxCustomBorderColorSamplers: how many samplers with a custom border colour may exist at once.
        if spec.border == rres_sampler::Border::Table {
            let alive = self.sampler_cache.sampler_states.keys().filter(|(s, _)| s.border == rres_sampler::Border::Table).count();
            if let Some(why) = super::samplercap::custom_border_refusal(alive, crate::gpu::vk::custom_border_offer().max_samplers) {
                self.sampler_cache.last_sampler_field = "border_table_device_limit";
                return Err(why);
            }
        }
        let mut ci = rres_sampler::create_info(&spec);
        let (dst, srgb, int) = match border {
            Some((d, srgb)) => (d & 0xfff, srgb, d & BORDER_INT != 0),
            None => (0xfac, false, false),
        };
        // The integer class of the border colour (`border_map`): the INT form of the colour the S# states (Vulkan, `VkBorderColor`:
        // `VK_BORDER_COLOR_INT_TRANSPARENT_BLACK`, `_INT_OPAQUE_BLACK`, `_INT_OPAQUE_WHITE`).
        if int {
            ci = ci.border_color(match spec.border {
                rres_sampler::Border::TransparentBlack => vk::BorderColor::INT_TRANSPARENT_BLACK,
                rres_sampler::Border::OpaqueBlack => vk::BorderColor::INT_OPAQUE_BLACK,
                rres_sampler::Border::OpaqueWhite => vk::BorderColor::INT_OPAQUE_WHITE,
                rres_sampler::Border::Table => vk::BorderColor::INT_CUSTOM_EXT,
            });
        }
        // The border colour's remapping from the T# DST_SEL (`StageIo::uses_of`): the view's own components (Vulkan,
        // VkSamplerBorderColorComponentMappingCreateInfoEXT: "a remapping from components of the border color to components of the vector
        // returned by shader image instructions"; `srgb`: the sampler is combined with an image view of an sRGB encoded format).
        let mut mapping;
        let ci = if matches!(spec.border, rres_sampler::Border::OpaqueBlack | rres_sampler::Border::Table) && dst != 0xfac {
            if !crate::gpu::vk::border_color_swizzle() {
                return Err(name::BORDER_SWIZZLE_UNSUPPORTED);
            }
            let comps = swizzle_of(dst).ok_or(name::TEXTURE_DST_SEL)?;
            mapping = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default().components(comps).srgb(srgb);
            ci.push_next(&mut mapping)
        } else {
            ci
        };
        // The custom border colour of a type 3 S# (`rres_sampler::custom_border_info`, `VK_EXT_custom_border_color`): the colour read from the table.
        let mut custom = rres_sampler::custom_border_info(&spec);
        let ci = match custom.as_mut() {
            Some(c) => ci.push_next(c),
            None => ci,
        };
        // A min or max reduction of the S# FILTER_MODE (`rres_sampler::reduction_info`, core Vulkan 1.2): chained after the border mapping.
        // The decode made the spec only under the caller's proof of `samplerFilterMinmax` and of the views' format feature.
        let mut reduction = rres_sampler::reduction_info(&spec);
        let ci = match reduction.as_mut() {
            Some(r) => ci.push_next(r),
            None => ci,
        };
        let sampler = unsafe { c.device.create_sampler(&ci, None).map_err(vk_lost("vkCreateSampler")) }.map_err(|e| {
            crate::warn!("native images: vkCreateSampler: {e}");
            name::IMAGE_CREATE
        })?;
        self.sampler_cache.sampler_states.insert((spec, border), sampler);
        self.sampler_cache.samplers.insert(key, sampler);
        Ok(sampler)
    }

    pub(super) fn view(&mut self, base: u64, key: ViewKey) -> Result<vk::ImageView, &'static str> {
        self.admit_target_view(&mut rdna::seal::Evaluation::off(), &mut rdna::seal::Evaluation::off(), base, key)
    }

    #[inline(always)]
    pub(super) fn admit_target_view<P: rdna::seal::EvaluationPolicy, Q: rdna::seal::EvaluationPolicy>(&mut self,
        evaluation: &mut rdna::seal::Evaluation<'_, P>, device: &mut rdna::seal::Evaluation<'_, Q>,
        base: u64, key: ViewKey,
    ) -> Result<vk::ImageView, &'static str> {
        let view = self.view_predicate(evaluation, device, base, key);
        rdna::consume_decision!(P, evaluation, "draw.target.view_creation.consume", view)
    }

    #[inline(always)]
    fn view_predicate<P: rdna::seal::EvaluationPolicy, Q: rdna::seal::EvaluationPolicy>(&mut self,
        evaluation: &mut rdna::seal::Evaluation<'_, P>, device: &mut rdna::seal::Evaluation<'_, Q>,
        base: u64, key: ViewKey,
    ) -> Result<vk::ImageView, &'static str> {
        use super::super::issue::allwhy::{ImageResult, ImageStage};
        let Some(e) = self.active.surfaces.get_mut(&base) else {
            self.contents.ledger.diagnostics.record(|out| {
                let region = Some(view_region(base, vk::Image::null(), key));
                out.image_finding(ImageStage::ViewImage, region, ImageResult::Failed(name::IMAGE_CREATE));
                out.image_finding(ImageStage::CreateView, region, ImageResult::Blocked(ImageStage::ViewImage));
            });
            return Err(name::IMAGE_CREATE);
        };
        let view = Self::view_recorded_with(evaluation, device, e, base, key, &mut self.contents.ledger.diagnostics);
        // A sampled or storage 2D view of a volume the store made sparse (so with no `2D_VIEW_COMPATIBLE`) is refused here. The game has now viewed the
        // volume at `base` as 2D: the next image made there takes the dense route (`sparse::attempt::volume_view2d_dense`). One set insert per refused
        // view, never per frame.
        if refused_2d_view_of_volume(&view) {
            self.sparse_note_volume_view_2d(base);
        }
        view
    }

    pub(super) fn view_recorded(e: &mut Entry, base: u64, key: ViewKey, diagnostics: &mut D) -> Result<vk::ImageView, &'static str> {
        Self::view_recorded_with(&mut rdna::seal::Evaluation::off(), &mut rdna::seal::Evaluation::off(), e, base, key, diagnostics)
    }

    #[inline(always)]
    fn view_recorded_with<P: rdna::seal::EvaluationPolicy, Q: rdna::seal::EvaluationPolicy>(
        evaluation: &mut rdna::seal::Evaluation<'_, P>, device: &mut rdna::seal::Evaluation<'_, Q>,
        e: &mut Entry, base: u64, key: ViewKey, diagnostics: &mut D,
    ) -> Result<vk::ImageView, &'static str> {
        use super::super::issue::allwhy::ImageResult;
        if D::ENABLED {
            Self::view_in_with::<true, P, Q>(evaluation, device, e, base, key, |stage, result, image| {
                diagnostics.record(|out| {
                    out.image_finding(stage, Some(view_region(base, image, key)), result);
                });
            })
        } else {
            Self::view_in_with::<false, P, Q>(evaluation, device, e, base, key, |_, _, _| {})
        }
    }

    /// The view `key` of an entry's image, made once.
    pub(super) fn view_in(e: &mut Entry, base: u64, key: ViewKey) -> Result<vk::ImageView, &'static str> {
        Self::view_in_with::<false, _, _>(&mut rdna::seal::Evaluation::off(), &mut rdna::seal::Evaluation::off(), e, base, key, |_, _, _| {})
    }

    fn view_in_with<const OBSERVE: bool, P: rdna::seal::EvaluationPolicy, Q: rdna::seal::EvaluationPolicy>(
        evaluation: &mut rdna::seal::Evaluation<'_, P>, device: &mut rdna::seal::Evaluation<'_, Q>, e: &mut Entry, base: u64, key: ViewKey, mut finding: impl FnMut(super::super::issue::allwhy::ImageStage, super::super::issue::allwhy::ImageResult, vk::Image)) -> Result<vk::ImageView, &'static str> {
        use super::super::issue::allwhy::{ImageResult, ImageStage};
        if let Some(&v) = e.views.get(&key) {
            return rdna::decide!(P, evaluation, "draw.target.view_creation.cached", Ok(v));
        }
        // Vulkan spec, VkImageViewCreateInfo valid usage: a `CUBE` or `CUBE_ARRAY` view needs an image created with
        // `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`.
        let cube_invalid = matches!(vk::ImageViewType::from_raw(key.ty), vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY) && !e.cube_ok;
        // Vulkan VkImageViewCreateInfo requires a compatible format.
        let format = vk::Format::from_raw(key.format);
        if cube_invalid {
            if OBSERVE {
                finding(ImageStage::ViewCube, ImageResult::Failed(name::IMAGE_CUBE_UNSUPPORTED), e.image);
                // Research after the native stop: the format rule's own predicate on the same key and image (pure; no
                // device work and no effect on the result, which is the cube refusal), a research line only.
                if !view_format_declared(e, &key, format) {
                    finding(ImageStage::ViewFormat, ImageResult::Research { name: name::IMAGE_FORMAT_USAGE, after: name::IMAGE_CUBE_UNSUPPORTED }, e.image);
                }
            }
            return Err(name::IMAGE_CUBE_UNSUPPORTED);
        }
        // Vulkan, VUID-VkImageViewCreateInfo-image-06728 and VUID-VkDescriptorImageInfo-imageView-07796: a sampled or storage 2D view of a 3D image needs
        // an image made with `2D_VIEW_COMPATIBLE` (`createinfo::view2d_flag`).
        if let Some(why) = super::createinfo::view2d_refusal(e.volume, vk::ImageViewType::from_raw(key.ty), matches!(key.purpose, Purpose::Sampled | Purpose::Storage), e.view2d_ok) {
            return Err(why);
        }
        if !view_format_declared(e, &key, format) {
            if OBSERVE { finding(ImageStage::ViewFormat, ImageResult::Failed(name::IMAGE_FORMAT_USAGE), e.image); }
            return Err(name::IMAGE_FORMAT_USAGE);
        }
        let comps = vk::ComponentMapping { r: vk::ComponentSwizzle::from_raw(key.comps[0]), g: vk::ComponentSwizzle::from_raw(key.comps[1]), b: vk::ComponentSwizzle::from_raw(key.comps[2]), a: vk::ComponentSwizzle::from_raw(key.comps[3]) };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(match key.purpose {
            Purpose::Sampled => vk::ImageUsageFlags::SAMPLED,
            Purpose::Storage => vk::ImageUsageFlags::STORAGE,
            // An attachment view of an image made for the feedback loop has the loop's usage, which Vulkan asks of the view too
            // (VUID-VkRenderingAttachmentInfo-imageView-10780: "imageView must have been created with a usage value including
            // VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT, either VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT or ...DEPTH_STENCIL_ATTACHMENT_BIT, and
            // either VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT or VK_IMAGE_USAGE_SAMPLED_BIT"). Every other view is made as it was.
            Purpose::Color if e.feedback == Feedback::Made => vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT,
            Purpose::Color => vk::ImageUsageFlags::COLOR_ATTACHMENT,
            Purpose::Depth => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        });
        let ci = vk::ImageViewCreateInfo::default()
            .image(e.image)
            .view_type(vk::ImageViewType::from_raw(key.ty))
            .format(format)
            .components(comps)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::from_raw(key.aspect), base_mip_level: key.levels.0, level_count: key.levels.1, base_array_layer: key.layers.0, layer_count: key.layers.1 })
            .push_next(&mut usage);
        // Vulkan VK_EXT_image_view_min_lod: `minLod` is the value that clamps the minimum LOD accessible by this view, an absolute
        // level index of the image (the T# MIN_LOD's space too, `view_min_lod`), so the T# value goes in with no BASE_LEVEL shift.
        let mut min_lod = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(key.min_lod as f32 / 256.0);
        let ci = if key.min_lod != 0 { ci.push_next(&mut min_lod) } else { ci };
        // Vulkan VK_EXT_image_sliced_view_of_3d (a storage view of a 3D image over a window of its slices: the T# UAV window, `volume_window`): the window is
        // `sliceOffset`/`sliceCount` of a `TYPE_3D` view, whose shader coordinates start at the first slice.
        let mut sliced = vk::ImageViewSlicedCreateInfoEXT::default().slice_offset(key.slices.0).slice_count(key.slices.1);
        let ci = if key.slices.1 != 0 { ci.push_next(&mut sliced) } else { ci };
        let create_view = || {
            #[cfg(test)]
            {
                use crate::gpu::vk::test_failure::{Call, take};
                let injected = match key.purpose {
                    Purpose::Depth => take(Call::DepthAttachmentView),
                    Purpose::Color => take(Call::ColorAttachmentView),
                    _ => None,
                };
                if let Some(why) = injected { return Err(lost_code(why, "vkCreateImageView")); }
            }
            unsafe { ctx().device.create_image_view(&ci, None).map_err(vk_lost("vkCreateImageView")) }
        };
        // vkCreateImageView returns a view on VK_SUCCESS. Publish it only after
        // the native cache owns it. A failed call leaves that cache untouched.
        match take_device_view(device, create_view) {
            Ok(view) => {
                e.views.insert(key, view);
                super::bindless::note_view(view, super::bindless::ViewInfo { image: e.image, base, levels: key.levels, layers: key.layers, aspect: key.aspect, volume: e.volume });
                rdna::decide!(P, evaluation, "draw.target.view_creation.created", Ok(view))
            }
            Err(why) => {
                crate::warn!("native images: vkCreateImageView {key:?}: {why}");
                if OBSERVE { finding(ImageStage::CreateView, ImageResult::Failed(name::IMAGE_CREATE), e.image); }
                rdna::decide!(P, evaluation, "draw.target.view_creation.failed", Err(name::IMAGE_CREATE))
            }
        }
    }

    /// A 3D UAV T# of a level above 0 (covdesc2t4, COVDESC-0017): the T#'s words as the plain storage view of that level of the volume the engine already made, and the
    /// slice window of the view. RDNA2 ISA Table 45 bits 163:160 and Mesa `ac_descriptors.c` ("In UAV mode, BASE_ARRAY is the first slice and DEPTH is the last slice of the bound
    /// level"): the T# gives the window of slices of the one bound level (so `DEPTH + 1` is at most that level's depth) and no field gives the volume's depth at level 0 (the depth of
    /// a level is `max(1, depth0 >> level)`: 2^level values of depth0 give one level depth, and the byte offset of the level depends on every lower level's depth). The image
    /// store's own record of the volume at this base (its creation extent: a chain image of the T#'s width and height with the level) fixes it: depth0 is the record's, the view is
    /// level `BASE_LEVEL` of it, and the window is `BASE_ARRAY..=DEPTH` of that level (None, the whole level, when it is exactly its slices; else a sliced view, a device feature:
    /// `texture_3d_slice_view_unavailable` without it, Vulkan `VkImageViewSlicedCreateInfoEXT`: the window must lie inside the level). Where the store holds no such record
    /// the use stays `texture_3d_uav_depth_unknown`: the fields cannot fix depth0 (above), and a one-level image the same T# made at level 0 is not a chain. Ok(None): not a 3D UAV
    /// T# of a level above 0 used for a store (every other T# is unchanged). Cost: three compares per 3D T#; one map lookup for the named form.
    pub(super) fn resolve_volume_uav_level(&self, tsharp: &[u32; 8], write: bool) -> Result<Option<([u32; 8], (u32, u32))>, &'static str> {
        let t = Tsharp::decode(tsharp);
        let Some((depth, levels)) = self.volume_uav_record(&t, write)? else { return Ok(None) };
        let level_depth = (depth >> t.base_level).max(1);
        if t.depth > level_depth {
            return Err(name::TEXTURE_3D_UAV_WINDOW);
        }
        let sliced = crate::gpu::vk::image_sliced_view_of_3d();
        let whole = t.base_array == 0 && t.depth == level_depth;
        if t.base_array >= t.depth || (!whole && !sliced) {
            return Err(name::TEXTURE_3D_SLICE_VIEW);
        }
        Ok(Some((volume_level_words(tsharp, &t, depth, levels), if whole { (0, 0) } else { (t.base_array, t.depth - t.base_array) })))
    }

    /// The creation record (depth at level 0, levels) of the volume a 3D UAV T# of a level above 0 names (covdesc2t4): None for every other T# (not a store, not a 3D UAV, level 0), the
    /// named `texture_3d_uav_depth_unknown` where the store holds no chain image of that base and size (the fields of the T# cannot fix depth0, `resolve_volume_uav_level`). Cost: three
    /// compares, and one map lookup for the named form.
    fn volume_uav_record(&self, t: &Tsharp, write: bool) -> Result<Option<(u32, u32)>, &'static str> {
        if !(write && volume_uav(t) && t.base_level != 0) {
            return Ok(None);
        }
        let e = self.active.surfaces.get(&t.base).filter(|e| e.volume && e.levels > t.base_level && (e.width, e.height) == (t.width, t.height) && e.depth >= 1);
        e.map(|e| Some((e.depth, e.levels))).ok_or(name::TEXTURE_3D_UAV_DEPTH)
    }

    /// The words the memory of a 3D UAV T# of a level above 0 is read by, everywhere a command's byte range or taint is taken (`texture_bytes`, `texture_write_bytes`: a draw's
    /// storage image, a dispatch's, a skipped command's stores, covdesc2t5): the volume the store holds, whole (`volume_level_words`), with no check of the window of slices (the
    /// bytes of the volume do not depend on the view, so a device without the sliced view still has its span). None for every other T#; the named `texture_3d_uav_depth_unknown`
    /// where the store holds no such volume (the T#'s own geometry would name the wrong bytes: it holds a window of one level, not the volume). Cost: as `volume_uav_record`.
    pub(super) fn uav_span_words(&self, tsharp: &[u32; 8], write: bool) -> Result<Option<[u32; 8]>, &'static str> {
        let t = Tsharp::decode(tsharp);
        Ok(self.volume_uav_record(&t, write)?.map(|(depth, levels)| volume_level_words(tsharp, &t, depth, levels)))
    }

    /// Resolve a pending exact clear before dropping an earlier metadata value for a storage view.
    /// A store-only view can leave pixels untouched, so it also keeps a proved initialization.
    pub(in crate::gpu::native_frame::images) fn texture_dcc_bind_clear(&mut self, s: &TextureSpec, may_clear: bool, storage_reads: Option<bool>) -> Result<Option<super::planes::TextureDccClear>, &'static str> {
        self.texture_dcc_bind_clear_for(s, may_clear, storage_reads, true)
    }

    /// Whether the texture bind asks the game's clear of the texture (`texture_dcc_bind_clear_for`'s `may_clear`): no fill covers its data bytes (`no_data_fill`), or a whole
    /// comp to single (0x10) fill covers its metadata and the data bytes are one held byte fill the game's own dispatch made, whose clear value is exact
    /// (`texture_single_fill_value`: every block's first texel is the byte, so the image is that value); never for an unbound resource's stand-in. Cost: nothing without a
    /// held fill; else one metadata lookup and one search of the held fills, only for a DCC texture whose data a fill covers.
    pub(in crate::gpu::native_frame::images) fn texture_bind_may_clear(&self, s: &TextureSpec, no_data_fill: bool, unbound: bool) -> bool {
        (no_data_fill || (s.dcc && !self.refills.meta.is_empty() && self.texture_single_fill_value(s).is_ok())) && !unbound
    }

    /// [`NativeImages::texture_dcc_bind_clear`] for a bind whose program `reads_texels` or not. A bind that reads none (a store, a size or LOD query) has no use for
    /// a fill's colour, so a fill that supplies none (`require_native_dcc_color`) is no reason to refuse it.
    pub(in crate::gpu::native_frame::images) fn texture_dcc_bind_clear_for(&mut self, s: &TextureSpec, may_clear: bool, storage_reads: Option<bool>, reads_texels: bool) -> Result<Option<super::planes::TextureDccClear>, &'static str> {
        if !s.dcc || self.refills.meta.is_empty() {
            return Ok(None);
        }
        let storage = storage_reads.and_then(|reads| texture_dcc_write_void(&s.t.raw, Some(s)).map(|(first, end)| (reads, first, end)));
        // A store-only bind can already have deferred its refill to a whole fill. If the proof of that fill expired since, the bind is refused and the debt
        // kept, before the candidate (which treats a stale span as no fill and would let the bind take the fill away below).
        if may_clear && let Some((false, first, end)) = storage && matches!(self.refills.meta.find(first, end), metaclear::Found::Whole(_)) {
            self.refresh_carried_meta();
            self.stale_held_meta(s.t.base)?;
            self.stale_carried_meta(first, end)?;
        }
        if may_clear && storage.is_none_or(|(_, lo, hi)| {
            // The candidate checks the placement before accepting a wider fill.
            matches!(self.refills.meta.find(lo, hi), metaclear::Found::Whole(_))
        }) && let Some(clear) = self.texture_dcc_clear_candidate(s) {
            // A store-only bind can already have deferred its refill to this clear.
            // If the proof expired since then, refuse the bind and keep the debt.
            if let Some((false, first, end)) = storage {
                self.refresh_carried_meta();
                self.stale_held_meta(s.t.base)?;
                self.stale_carried_meta(first, end)?;
            }
            return Ok(Some(clear));
        }
        if storage_reads != Some(false) && reads_texels {
            self.require_native_dcc_color(s)?;
        }
        if let Some((reads, first, end)) = storage {
            if self.refills.meta_writes.probing_dcc() {
                let before = match self.refills.meta.find(first, end) {
                    metaclear::Found::Whole(f) => ("take-whole", Some(u64::from(f.word))),
                    metaclear::Found::Partial(f) => ("take-partial", Some(u64::from(f.word))),
                    metaclear::Found::None => ("take-none", None),
                };
                let source = if reads { before.0 } else { match before.0 {
                    "take-whole" => "store-only-whole", "take-partial" => "store-only-partial", _ => "store-only-none",
                }};
                self.refills.meta_writes.probe_note(first, end, source, before.1);
            }
            self.refills.meta.take(first, end);
        }
        Ok(None)
    }

    pub(in crate::gpu::native_frame) fn set_texture_lifetime(&mut self, provider: InstalledTextureLifetime<D>) {
        self.refills.meta_states.lifetime = Some(Box::new(provider));
    }

    /// Ask the provider before refill reads from a previous incarnation.
    pub(super) fn initialize_texture_lifetime(
        &mut self, io: &mut Io<'_>, words: &[u32; 8], write: bool, uses: ImageUses,
        checked: Option<&TextureSpec>,
    ) -> Result<bool, &'static str> {
        if words[6] & DCC_ENABLE == 0 || uses.compared || checked.is_some() {
            return Ok(false);
        }
        let Some(lifetime) = self.refills.meta_states.lifetime.take() else { return Ok(false) };
        let mut lifetime = match lifetime.downcast::<InstalledTextureLifetime<D>>() {
            Ok(lifetime) => lifetime,
            Err(lifetime) => {
                self.refills.meta_states.lifetime = Some(lifetime);
                return Err("resource_clear_lifetime_provider_mismatch");
            }
        };
        let initialized = (|| {
            let spec = self.spec_face(words, uses, write)?;
            if is_unbound_base(spec.t.base)
                || storage_view_refusal(&spec, write).is_some()
                || self.facts(spec.t.base).is_some_and(|held| reads_depth_plane(&held, &spec))
            {
                return Ok(false);
            }
            let Ok(request) = texture_clear_request(&spec) else { return Ok(false) };
            let Some(clear) = lifetime.clear(self, io, &spec, request, uses)? else { return Ok(false) };
            let decision = lifetime.decide(self, &spec, &clear)?;
            clear.value_for(request, decision)?;
            let previous = self.active.surfaces.get(&spec.t.base).map(|entry| entry.image);
            lifetime.initialize(self, io, &spec, clear)?;
            let next = self.active.surfaces.get(&spec.t.base).ok_or("resource_clear_lifetime_missing")?;
            if Some(next.image) == previous || family_of(next) != family_of_spec(&spec) || next.layers != spec.layers {
                return Err("resource_clear_lifetime_mismatch");
            }
            let meta = request.metadata_bytes;
            self.refills.meta.take(meta.base, super::super::resource::checked_end(meta)?);
            self.meta_set_cleared(spec.t.base);
            Ok(true)
        })();
        self.refills.meta_states.lifetime = Some(lifetime);
        initialized
    }

    /// The surface of a T# (made at its first use), without the read check.
    #[cfg(test)]
    pub(super) fn texture_surface(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses, checked: Option<TextureSpec>, window: Option<(u32, u32)>) -> Result<Surface, &'static str> {
        self.texture_surface_after_refill(io, tsharp, write, uses, checked, window, false)
    }

    pub(super) fn texture_surface_after_refill(
        &mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses,
        checked: Option<TextureSpec>, window: Option<(u32, u32)>, initialized: bool,
    ) -> Result<Surface, &'static str> {
        match self.texture_surface_of(io, tsharp, write, uses, checked, window, initialized) {
            // `--run-all`: a reader of memory another description of it made or a buffer wrote gets an image of its own description
            // made from the arena's bytes (`side_texture`); a strict run keeps the refusal.
            // (A force-degamma use is refused: the made image has no sRGB view, `texture_force_degamma_no_view_format`.)
            Err(why) if self.stand.on && !write && !uses.degamma && matches!(why, name::SURFACE_ALIAS | name::IMAGE_PLANE_BUFFER_WRITE) => {
                let s = self.spec_face(tsharp, uses, write)?;
                // The stand-in image is made of the spec and has the spec's view: a form the spec does not describe keeps its refusal.
                if viewform::foreign(&s.t, uses) {
                    return Err(why);
                }
                self.side_texture(io, &s, why)
            }
            r => r,
        }
    }

    fn check_texture_carried_meta(&self, s: &TextureSpec, write: bool) -> Result<(), &'static str> {
        if self.has_stale_carried_meta() {
            // A sample of a native depth plane can prove its contents independently.
            let native = self.active.surfaces.get(&s.t.base).is_some_and(|e| e.native_only_depth_read(s, write))
                && s.view_levels > 0 && s.base_level.checked_add(s.view_levels - 1).is_some_and(|last|
                    self.raw_depth_meta_only(s.t.base, (s.base_level, last), (s.base_layer, s.view_layers)));
            if !native {
                self.stale_held_meta(s.t.base)?;
            }
            if let Some((lo, hi)) = texture_dcc_write_void(&s.t.raw, Some(s)) {
                self.stale_carried_meta(lo, hi)?;
            }
        }
        Ok(())
    }

    fn texture_surface_of(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses, checked: Option<TextureSpec>, window: Option<(u32, u32)>, initialized: bool) -> Result<Surface, &'static str> {
        // A storage view reads existing contents only when its instructions also read.
        // The view reads when its uses say so; no declared use is taken as a read.
        let reads = uses.reads_texels();
        let declared = uses;
        let declared_uses = uses;
        let dcc_storage_reads = write.then_some(reads);
        let uses = if write { ImageUses { store: true, ..uses } } else { uses };
        let mut s = match checked {
            Some(s) => s,
            None => self.spec_face(tsharp, uses, write)?,
        };
        // The slice window of a 3D UAV T# of a level above 0 (`resolve_volume_uav_level`): the view is the window of that level's slices.
        if let Some(window) = window {
            s.slices = window;
        }
        // The view of the form the stage reads the T# in (`ViewForm`): the T#'s own for every stage that agrees with it. A form the device or the
        // T#'s layers cannot give is refused by name here, before the image is touched.
        // (The device's offer is asked only for a form that is not the T#'s own: the frame's ordinary binds ask nothing.)
        let form = uses.key_form();
        let shape = viewform::form_view(&s, form, write, &if form == ViewForm::Unset { Default::default() } else { super::view_offer() })?;
        // A storage view keeps the identity mapping (`name::TEXTURE_STORAGE_CHANNEL_ORDER`): a format whose stored channels sit in other
        // components has no storage view that reads or writes them in the shader's order.
        if let Some(why) = storage_view_refusal(&s, write) {
            return Err(why);
        }
        let overwrite_volume = !reads && self.volume_overwrite_armed(tsharp, write, uses);
        let t = &s.t;
        if reads && !initialized {
            self.refresh_carried_meta();
            self.check_texture_carried_meta(&s, write)?;
        }
        // The scratch stand-in of an unbound resource takes stores only (the console drops them): a read of it would see what a store wrote (covdesc2t2 R3).
        // (An integer stand-in is bound only for atomics that return no value: a use of it that reads no texel reads nothing, `StandIn::scratch_read`.)
        if is_unbound_scratch(t.base) && StandIn::of_base(t.base).is_some_and(|kind| kind.scratch_read(declared)) {
            return Err(name::TEXTURE_UNBOUND_STORAGE_READ);
        }
        // A force-degamma S# reads the image through the sRGB twin of its format (`srgbpair::held_view_format`): one view for every use of the image
        // (a use that is not such a sample, or a store, is `texture_force_degamma_mixed_uses`), a format with a twin, and never a depth plane.
        if uses.degamma {
            if !degamma_uses_allowed(uses, write) {
                return Err(name::TEXTURE_DEGAMMA_MIXED);
            }
            if !is_srgb_format(s.format) && srgb_twin(s.format).is_none() {
                return Err(name::TEXTURE_DEGAMMA_NO_PAIR);
            }
            // The guest image is read through an sRGB view: from now on every image made of it is viewable as the twin (`srgb_family`), so an
            // image made for this use has the pair at once and one held plain is made again by `srgb_remake`.
            if srgb_twin(s.format).is_some() {
                self.srgb_views.srgb_family.insert(t.base);
            }
        }
        // A skip-degamma S# reads an sRGB T# through the UNORM couple of its format (RDNA2 ISA Table 46: "disabled degamma (sRGBLinear) conversion": the
        // stored bytes without the sRGB curve): one view for every use of the image, a format with a couple. A T# whose format is not sRGB has nothing to disable
        // (the sampler's `no_srgb_views` proof), so its view is the plain one.
        if uses.skip && is_srgb_format(s.format) {
            if !skip_uses_allowed(uses, write) {
                return Err(name::TEXTURE_SKIP_DEGAMMA_MIXED);
            }
            if srgbpair::unorm_couple_of(s.format).is_none() {
                return Err(name::TEXTURE_SKIP_DEGAMMA_NO_PAIR);
            }
            // From now on every image made of this guest image is viewable as the UNORM couple (`unorm_family`), as for the sRGB twin above.
            self.srgb_views.unorm_family.insert(t.base);
        }
        // The view's minimum LOD (the T# MIN_LOD field): a clamp on the sampled view, or a named refusal.
        let min_lod = view_min_lod(t, s.view_levels, write, crate::gpu::vk::image_view_min_lod(), uses)?;
        // The stencil plane of a depth image: the T# at its base reads the image's stencil aspect.
        if let Some(&dbase) = self.depth_bindings.stencil_of.get(&t.base) {
            if uses.degamma {
                return Err(name::TEXTURE_DEGAMMA_NO_PAIR);
            }
            self.touch(io, dbase, true, false);
            if let Some(f) = self.facts(dbase) {
                // The stencil plane is read as the T#'s own plain 2D view only (`stencil_fits`): a form of another view of it stays `surface_alias_mismatch`.
                if !shape.own {
                    return Err(name::SURFACE_ALIAS);
                }
                return match self.stencil_surface(io, &s, write, dbase, &f) {
                    // `--run-all`: the reader gets an image of its own description made from the arena's bytes.
                    Err(why) if self.stand.on && !write && !viewform::foreign(&s.t, uses) => self.side_texture(io, &s, why),
                    r => r,
                };
            }
        }
        // The image's home by use: an image the stage samples with depth comparison lives as the depth format of its bytes (a
        // shadow map is a depth image whether the frame wrote it or an earlier frame did). Vulkan makes a Dref sample valid on
        // the depth aspect of a depth format (`SAMPLED_IMAGE_DEPTH_COMPARISON`), and the compare sampler reads that aspect with the
        // card's own comparison, so no copy and no shader work. A 2D, 2D-array, cube or cube-array T# (every level the T# has) without
        // DCC and a colour format with a depth twin only; a T# a storage view writes (a depth format has no storage use, so one
        // image cannot be written as colour and read as depth: Vulkan leaves aliased images of different formats undefined), a
        // 3D one, one with DCC and any other format stay colour images and the draw's named refusal.
        // A twin the held image's bytes cannot be moved into (`compare_twin_unfed`) leaves the colour image, whose comparison the shader makes.
        let twin = Self::texture_compare_candidate(&s, write, uses)
            .filter(|f| self.depth_compare_format(*f))
            .filter(|f| !self.compare_twin_unfed(t.base, &family_of_spec(&s), *f));
        // A colour image of this shape an earlier read of the frame made from the save, which nothing wrote: its bytes are the
        // save's, so the depth image made from the same save replaces it (the earlier reads used the old image, still alive).
        if twin.is_some()
            && self.facts(t.base).is_some_and(|f| f.made == Made::Texture && f.format == s.format && !f.written && !f.volume && (f.width, f.height, f.sw_mode, f.levels, f.layers) == (t.width, t.height, t.sw_mode, s.levels, s.layers))
            && self.active.surfaces.get(&t.base).is_some_and(|e| e.aspect == vk::ImageAspectFlags::COLOR && e.stencil.is_none())
        {
            self.retire(t.base);
        }
        // A held copy of bytes an event rewrote since is not used again (`streamnote`): it is retired and made again below.
        self.fresh_use(t.base);
        // A T# of another format or size over memory an image of this base holds: see `reshape_of`.
        let held = self.facts(t.base);
        let plane_of_held = held.as_ref().is_some_and(|f| reads_depth_plane(f, &s));
        // A read in the other format declared on this same image only needs a view.
        let declared = held.filter(|f| !plane_of_held && (f.format != s.format || f.levels != s.levels))
            .and_then(|_| self.resolve_texture_alias(io, &s, write, uses));
        // The other format of the held image's sRGB pair over a refused writer's cells: that writer names the read, and the held
        // image keeps the base (`twin_view_refusal`).
        if declared.is_none() && !plane_of_held {
            if let Some(why) = self.twin_view_refusal(&s, write, uses) {
                return Err(why);
            }
        }
        let family = match declared {
            Some(family) => family,
            None => self.parked_compare_family(&s, twin)?,
        };
        let stencil = vkformat::image_aspects(s.format).contains(vk::ImageAspectFlags::STENCIL);
        let ask = AskedShape { family, stencil, plane_of_held, write };
        let unproven = if initialized {
            None
        } else {
            // The write-only volume starts with empty storage. All Z slices
            // are covered by the launch, so the predecessor needs no write-back.
            if !overwrite_volume {
                self.reshape_sync_for(io, t.base, &ask, twin.unwrap_or(family.format), uses.compared);
            }
            let unproven = self.reshape(t.base, &ask)?;
            if reads && self.has_stale_carried_meta() {
                self.stale_held_meta(t.base)?;
            }
            unproven
        };
        let same = self.active.surfaces.get(&t.base).is_some_and(|e| {
            if plane_of_held {
                e.levels >= s.levels && (e.layers >= s.layers || e.made == Made::Depth)
            } else {
                family_of(e) == family && e.layers >= s.layers
            }
        });
        if !initialized {
            self.touch(io, t.base, same, s.dcc);
        }
        let depth_read = self.facts(t.base).is_some_and(|f| reads_depth_plane(&f, &s));
        // (A depth plane, a compare twin or a depth image has no sRGB twin: `srgbpair::held_view_format`.)
        if uses.degamma && (depth_read || twin.is_some()) {
            return Err(name::TEXTURE_DEGAMMA_NO_PAIR);
        }
        // A CUBE or CUBE_ARRAY view of a depth image: only a sampled read of the image the depth target made (`decide_texture_range`,
        // `cube_view_refusal`); a cube store and a cube view of any other depth image stay `surface_alias_mismatch`.
        let cube_view = matches!(shape.ty, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY);
        if depth_read && cube_view && (write || self.active.surfaces.get(&t.base).is_none_or(|e| e.made != Made::Depth)) {
            return Err(name::SURFACE_ALIAS);
        }
        // A read or a store of more layers than the depth target's image has (a bind of one slice came first): the image grows.
        // (The plain and the HTILE-backed plane alike, `decide_texture_range`; never past the device's `maxImageArrayLayers`.)
        if depth_read && self.active.surfaces.get(&t.base).is_some_and(|e| e.made == Made::Depth && e.levels >= s.levels && e.layers < s.layers) {
            self.depth_layers_fit_device(s.layers)?;
            self.grow(io, t.base, s.layers)?;
        }
        // A cube view needs an image made `CUBE_COMPATIBLE`, and create flags cannot be added later (VUID-VkImageViewCreateInfo-
        // image-01003): a depth image made without the flag (it was made before the device's offer was known, or by a route that
        // did not ask) is made again once, as `grow` makes it, with the flag where the device offers it.
        if depth_read && cube_view {
            self.depth_make_cube_compatible(io, t.base)?;
        }
        // A T# of the held colour image's own shape (format, size, levels, tiling) naming more array layers than the image has: the
        // memory is the same bytes, the T# only reaches further along the slices (every slice has the same size, `slice_size`), so
        // the image grows by the layers (`grow`, vkCmdCopyImage of the old ones) as a depth target's does. Cost: once per image
        // and growth, never in a frame that asks the layers it has.
        if !depth_read
            && matches!(s.dim, Dim::D2 | Dim::D2Array)
            && self.active.surfaces.get(&t.base).is_some_and(|e| e.aspect == vk::ImageAspectFlags::COLOR && !e.volume && e.stencil.is_none() && family_of(e) == family && e.layers < s.layers)
        {
            self.grow(io, t.base, s.layers)?;
        }
        // A DCC texture's metadata fills (one rule, `texture_dcc_clear`, with addrlib's extent `texture_dcc_meta`): a shader write
        // through the T# can change the DCC state, so a later sample cannot use a fill from before it (the fill is dropped); an
        // image already made with this T#'s shape is cleared by the whole fill that followed it. Cost: only when a fill is held.
        // The place of its metadata is the engine's knowledge of the surface's metadata state (`metastate.rs`, ALIAS-12): a T# without DCC has none
        // (`texture_dcc_meta` answers at its first test). Cost: one extent and one map insert per DCC texture bind, a comparison otherwise.
        // Check a grouped fill against the prior placement before publishing this
        // descriptor's range. A descriptor cannot witness its own placement.
        let mut held_clear = None;
        if !initialized && s.dcc && !self.refills.meta.is_empty() {
            if let Some(e) = self.active.surfaces.get(&t.base) {
                let matching_image = e.aspect == vk::ImageAspectFlags::COLOR
                    && (e.volume, e.depth) == (s.dim == Dim::D3, s.depth)
                    && (e.format, e.width, e.height, e.levels, e.layers) == (s.format, t.width, t.height, s.levels, s.layers)
                    && family_of(e).repack == family_of_spec(&s).repack;
                held_clear = self.texture_dcc_bind_clear_for(&s, matching_image, dcc_storage_reads, reads)?;
            }
        }
        if let Ok((lo, size)) = texture_dcc_meta(&s) {
            self.meta_note_dcc(t.base, lo, size);
        }
        if let Some(clear) = held_clear {
            self.clear_texture_dcc(io, t.base, clear, &s)?;
        }
        // A store through a float T# into the depth plane of the depth image held at the base (a compute pass writing the depth
        // buffer): the depth image becomes the colour image of the T#, which holds its bytes (`depth_plane_to_colour`).
        let depth_read = if depth_read && write {
            self.depth_plane_to_colour(io, &s)?;
            false
        } else {
            depth_read
        };
        if let Some(e) = self.active.surfaces.get(&t.base) {
            // A depth target sampled as a float texture (R32 over D32, R16 over D16): the view is of the depth plane.
            if depth_read {
                if write || e.levels < s.levels || e.layers < s.layers {
                    return Err(name::SURFACE_ALIAS);
                }
                // A recorded buffer write over the plane's memory is not in the image.
                if e.made == Made::Depth && e.range.is_some_and(|(base, len)| io.arena.gpu_written(GuestRange { base, len })) {
                    return Err(name::IMAGE_PLANE_BUFFER_WRITE);
                }
                self.count_device_value(t.base, &s, write, uses);
                return self.depth_plane_surface(t.base, &s, min_lod, &shape);
            }
            if family_of(e) != family || e.layers < s.layers {
                return Err(name::SURFACE_ALIAS);
            }
            // (A layer the image holds as the device's value for a non-resident region is no reason to refuse a read of it: the read is
            // accepted and counted below, `count_device_value`; owner G391.)
            // Only the creating T#'s view interval was filled: a view of other levels would read the hole pattern as data.
            // A level a command that ran wrote this frame holds data too (the ledger is the one record of that).
            let layers = (s.base_layer, s.view_layers);
            // Only the levels a fetch of the program reaches (`read_levels`); a level of them that nothing ever wrote into the image is the
            // arena's, and is served before the command (`serve_never_held`, fixlive6); else the view stays refused as it was.
            let levels = read_levels(&s.t, uses, write);
            let check = |me: &Self, e: &Entry| view_levels_check(e.filled, levels.0, levels.1, write, reads, |l| me.contents.ledger.level_recorded(t.base, l, layers), |l| layer_span(layers).any(|y| me.contents.ledger.refused.contains(&(t.base, l, y))));
            if let Some(initial) = check(self, e) {
                use refill::heldlevels::{NeverHeldProbe, Reader};
                let probe = NeverHeldProbe::begin(self, t.base, &t.raw, levels, layers, write, reads, initial);
                let mut refusal = Some(initial);
                if initial == name::TEXTURE_VIEW_UNFILLED && reads {
                    if self.serve_never_held(io, t.base, levels, layers, Reader::of_tsharp(&t.raw), probe.as_ref())? {
                        refusal = self.active.surfaces.get(&t.base).and_then(|e| check(self, e));
                        if let Some(probe) = &probe {
                            probe.view_refused(self, t.base, levels, layers, "after_refill", refusal);
                        }
                    }
                } else if let Some(probe) = &probe {
                    probe.view_refused(self, t.base, levels, layers, "before_refill", Some(initial));
                }
                if let Some(refusal) = refusal {
                    self.unfilled_view_or_taint(t.base, refusal)?;
                }
            }
        } else {
            // A DCC texture whose old-core image the save holds whole: the native image is plain and takes the saved values.
            // A recorded one-byte fill over its memory keeps the DCC hole (the fill wrote the data bytes, not the DCC keys).
            // (The saved texels need hold the levels this T#'s view reads, as a plain texture's do (`first_upload_range`): a view of
            // some levels of a longer chain is no reason to refuse an image whose texels cover those. A later view of a level the
            // image was not filled for is refused by the ledger, `texture_view_unfilled`.)
            let view = view_fill(&s);
            let view_levels = view.map_or(s.levels, |v| v.last_level + 1);
            // A DCC texture the frame's own fill of its metadata cleared whole is that clear (and has no start hole). The fill ran in
            // this frame, after the frame start the saved record is of, so it comes first: the record is the image the fill
            // replaced. A fill of the metadata the clear rule cannot take (a partial one, a code that is not proven) replaced the
            // record's contents too, so the record is not taken either (`dcc_meta_touched`).
            let no_data_fill = s.dcc && s.layout.as_ref().is_ok_and(|l| self.fill_over(t.base, t.base + l.slice_size * s.layers as u64).is_none());
            // An unbound resource's stand-in is made by a zero clear: nothing of the save is in it (covdesc2t2 R3).
            let unbound = is_unbound_base(t.base);
            let dcc_meta_touched = no_data_fill && self.dcc_meta_touched(&s);
            // A whole comp to single (0x10) fill over data bytes that are one held byte fill the game's own dispatch made gives the texture that fill's clear value (every block's
            // first texel is the byte, `texture_single_fill_value`): the candidate is asked for it too, though a fill covers the data (`no_data_fill` is false then). Asked only
            // with a fill held; no other data fill is asked.
            let may_clear = self.texture_bind_may_clear(&s, no_data_fill, unbound);
            let pending_clear = self.texture_dcc_bind_clear_for(&s, may_clear, dcc_storage_reads, reads)?;
            let deferred_clear = self.initialization_at.is_some() && pending_clear.is_some() && twin.is_none();
            let dcc_clear = if unbound {
                Some(vk::ClearColorValue { float32: [0.0; 4] })
            } else if deferred_clear {
                None
            } else {
                pending_clear.map(|clear| clear.value)
            };
            // Metadata a whole proven fill says is uncompressed: the data bytes are plain texels, no start hole (covdesc2t3 R24, `texture_dcc_plain`).
            let dcc_plain = no_data_fill && !deferred_clear && dcc_clear.is_none() && self.texture_dcc_plain(&s);
            let dcc_saved = no_data_fill && !deferred_clear && dcc_clear.is_none() && !dcc_meta_touched && saved_whole(io.arena, Made::Texture, false, t.base, s.format, t.width, t.height, s.layers, s.depth, view_levels).is_some();
            // Metadata that nothing of this engine wrote or filled (`NoFill`) and that no GPU command was booked over: the game's own CPU-side bytes, read once
            // here, when they are one code, give the first contents a fill of that code gives (`cpu_meta_start`). Asked only where every case above took
            // nothing and the start hole would stay; live engine only (a replay's arena is a save, and it records no booking to prove "no GPU command").
            // (A bind that reads no texel makes the image store-only: the metadata lines of this decision say `deferred` and count no texel read.)
            self.refills.meta_writes.starts.deferring = !reads;
            let cpu_meta = if s.dcc && no_data_fill && !unbound && !overwrite_volume && !deferred_clear && pending_clear.is_none() && !dcc_plain && !dcc_saved
                && !gpu_produced(io.arena.save_hole_at(t.base))
            {
                self.cpu_meta_start(io.arena, &s)
            } else {
                None
            };
            self.refills.meta_writes.starts.deferring = false;
            // G487 carry (`stand.carry`, live): where the strict rule took nothing for want of a proof of the keys (a stale fill, a writer that is unknown or never ran, a
            // partial fill, keys of more than one value), the keys are taken again from the game's memory, or the data bytes are taken as plain texels (`carry_keys_start`).
            // The same guard as above (`no_data_fill` holds the T#'s DCC bit), and only a bind that reads texels: a store-only bind keeps its deferred hole.
            let mut carry_keys = if self.stand.carry && reads && cpu_meta.is_none() && no_data_fill && !unbound && !overwrite_volume && !deferred_clear
                && pending_clear.is_none() && !dcc_plain && !dcc_saved && !gpu_produced(io.arena.save_hole_at(t.base))
            {
                self.carry_keys_start(io.arena, &s)
            } else {
                None
            };
            let (dcc_clear, dcc_plain) = match (cpu_meta, carry_keys.as_ref().map(|k| &k.keys)) {
                (Some(super::planes::DccWordStart::Clear(value)), _) => (Some(value), false),
                (Some(super::planes::DccWordStart::Plain), _) => (None, true),
                (None, Some(refill::dcckeys::KeysMade::Clear(value))) => (Some(*value), false),
                (None, Some(refill::dcckeys::KeysMade::Plain | refill::dcckeys::KeysMade::Compose(_))) => (None, true),
                _ => (dcc_clear, dcc_plain),
            };
            let start_hole = if overwrite_volume {
                Some(hole::IMAGE_CONTENTS_UNPROVEN)
            } else if deferred_clear {
                Some(name::TEXTURE_DCC)
            } else {
                (s.dcc && !dcc_saved && !dcc_plain && dcc_clear.is_none() && !gpu_produced(io.arena.save_hole_at(t.base))).then_some(name::TEXTURE_DCC)
            };
            if s.dcc {
                // The one line of this decision (live15 U4): which case gave the texture its first contents. A fill the game issued is the clear
                // (`GameFill`); with none, the game's own metadata bytes when one code fills them (`CpuMetaClear`, `CpuMetaPlain`); else the start hole
                // stays and no metadata is made up (`NoFill`, `ProducerBooked`, `FillNotTaken`).
                let start = if unbound {
                    DccStart::StandIn
                } else if overwrite_volume {
                    DccStart::VolumeOverwrite
                } else if deferred_clear {
                    DccStart::GameFillScoped
                } else if pending_clear.is_some() {
                    DccStart::GameFill
                } else if let Some(word) = cpu_meta {
                    match word {
                        super::planes::DccWordStart::Clear(_) => DccStart::CpuMetaClear,
                        super::planes::DccWordStart::Plain => DccStart::CpuMetaPlain,
                    }
                } else if let Some(k) = &carry_keys {
                    DccStart::KeysRetaken(k.why)
                } else if dcc_plain {
                    DccStart::GameFillPlain
                } else if dcc_saved {
                    DccStart::Saved
                } else if start_hole.is_none() {
                    DccStart::GpuProduced
                } else if !no_data_fill {
                    DccStart::DataFilled
                } else {
                    self.dcc_unfilled_start(&s)
                };
                // A bind that reads no texel (a store, a size or LOD query, a packed store) makes the image store-only: whatever kept its start hole, the hole is
                // deferred to the first read of a level no recorded write covers, and the game's own generator that stores into the texture runs (`StoreOnly`).
                let start = start.when_store_only(reads);
                let levels = (s.base_level, s.base_level + s.view_levels.saturating_sub(1));
                self.dcc_start_note_bind(&s, start, Some(refill::dcckeys::StartBind { write, uses: declared_uses, levels, cmd: self.contents.ledger.cmd }));
            }
            let plan = Plan {
                base: t.base,
                format: twin.unwrap_or(s.format),
                width: t.width,
                height: t.height,
                levels: s.levels,
                layers: s.layers,
                sw_mode: t.sw_mode,
                cube: matches!(s.dim, Dim::Cube | Dim::CubeArray),
                volume: s.dim == Dim::D3,
                depth: s.depth,
                made: Made::Texture,
                layout: s.layout.clone(),
                slice_extent: slice_extent(&s.layout, &s.desc),
                start_hole,
                stencil_hole: false,
                depth_layout: twin.map(|_| DepthLayout::for_twin(&s)).transpose()?,
                stencil_plane: None,
                view,
                dcc_saved,
                dcc_clear,
                skip_layers: 0,
                samples: s.samples,
                locations: false,
            };
            // A store-only view reads nothing (`view_levels_check`): the DCC start hole of the image it makes is not its own. Nor is it the hole of a
            // bind whose game fill clears the image at once (`deferred_clear`): the clear below writes every byte, and `after_meta_clear` takes the
            // image's deferred holes with it. Naming the hole at the creation, before the clear, refused the command of a texture the game's own
            // fill had initialized (live15 U4: `hole texture_dcc ... area` at the first dispatch, the fill seen and taken a moment later).
            self.active.store_only_maker = !reads || deferred_clear;
            let made = self.create_reshaped(io, plan, unproven);
            self.active.store_only_maker = false;
            if made.is_err() && let Some(k) = carry_keys.take() {
                // The compose's scratch images were made before the texture (`carry_keys_start`): the texture was not made, so they go back.
                self.carry_keys_abandon(k);
            }
            made?;
            if cpu_meta.is_some() {
                // The image holds the game's own bytes of the metadata, as a taken fill is held: a CPU write over them later drops it (`judge_carried_meta`,
                // `cpu_marked`), and a GPU writer of them stops this route for the next texture (`touched`).
                if let Some((lo, hi)) = texture_dcc_meta(&s).ok().and_then(|(lo, size)| Some((lo, lo.checked_add(size)?))) {
                    self.meta_carry_note(lo, hi);
                }
            }
            if let Some(k) = carry_keys.as_mut() {
                // The keys of a texture made under carry are the game's own bytes when they were read (held like a carried fill, as above); a compose is recorded over
                // the plain upload (`dcccompose.rs`), and a failure of it is this bind's refusal with the texture left a hole.
                if k.held && let Some((lo, hi)) = texture_dcc_meta(&s).ok().and_then(|(lo, size)| Some((lo, lo.checked_add(size)?))) {
                    self.meta_carry_note(lo, hi);
                }
                self.carry_keys_apply(io, t.base, k)?;
            }
            if let Some(clear) = pending_clear {
                if deferred_clear {
                    self.clear_texture_dcc(io, t.base, clear, &s)?;
                } else {
                    self.consume_texture_dcc_clear(&s, clear);
                }
            }
            if D::WHAT_IF && dcc_clear.is_some() {
                let e = &self.active.surfaces[&t.base];
                let source = texture_dcc_meta(&s).ok().and_then(|(base, len)| Some((base, base.checked_add(len)?)));
                writer_spans::transfer_clear(io.rec, e, full_range(e.aspect, e.levels, e.layers), source);
            }
            if self.stand.on && write && s.dcc && self.frame_census.target_lines.len() < 96 {
                // The frame's text names the decode of the program's own uses of every DCC image a storage view makes (what the store-only rule rests on).
                self.frame_census.target_lines.push(format!("storage view made {:#x} {:?} {}x{} lv{}: uses sample {} gather {} fetch {} other {} store {}, store-only {}", t.base, s.format, t.width, t.height, s.levels, uses.sample, uses.gather, uses.fetch, uses.other, uses.store, !reads));
            }
            if twin.is_some() {
                // The image just made is the depth image of the T#'s bytes: it is read through its depth aspect.
                self.count_device_value(t.base, &s, write, uses);
                return self.depth_plane_surface(t.base, &s, min_lod, &shape);
            }
        }
        // fixlive5: a store through a DCC T# changes the keys the PS5 holds and the engine keeps images plain: the game's memory no longer says what the
        // metadata is (`dcckeys.rs`). Noted after the image decision, so the store's own creation was judged on the keys before the store.
        if write {
            if let Some((first, end)) = texture_dcc_write_void(&t.raw, Some(&s)) {
                self.refills.meta_writes.probe_note(first, end, "storage", Some(t.base));
                self.meta_writes_note(first, end);
            }
        }
        self.count_device_value(t.base, &s, write, uses);
        // A storage view is single level and keeps the identity mapping; a sampled view carries the T#'s swizzle.
        let ty = shape.ty;
        let (comps, levels) = if write { (IDENTITY, (s.base_level, 1)) } else { (s.swizzle, (s.base_level, s.view_levels)) };
        let aspect = self.active.surfaces[&t.base].aspect;
        // The sRGB view of a force-degamma sampler: the twin of the T#'s format, which the image must have been declared with.
        let view_format = if uses.degamma {
            self.degamma_held_view(io, t.base, s.format)?
        } else if uses.skip && is_srgb_format(s.format) {
            // The UNORM couple of a skip-degamma use (the same image, declared with it).
            self.unorm_held_view(io, t.base, s.format)?
        } else {
            s.format
        };
        let key = ViewKey {
            ty: ty.as_raw(),
            format: view_format.as_raw(),
            aspect: aspect.as_raw(),
            comps: [comps.r.as_raw(), comps.g.as_raw(), comps.b.as_raw(), comps.a.as_raw()],
            levels,
            layers: shape.layers,
            min_lod,
            slices: shape.slices,
            purpose: if write { Purpose::Storage } else { Purpose::Sampled },
        };
        // A storage view of a multisampled image (a shader store through a multisampled T#): the device's report decides, once per new view (a cached
        // view is passed again at no cost). Cost: one cached format-features lookup per view made.
        if write && s.samples > 1 && !self.active.surfaces[&t.base].views.contains_key(&key) {
            let e = &self.active.surfaces[&t.base];
            if let Some(why) = msaaimg::store_view_refusal(e.msaa_storage, viewcheck::format_features(ctx(), view_format)) {
                return Err(why);
            }
        }
        let view = self.view(t.base, key)?;
        let image = self.active.surfaces[&t.base].image;
        // The direct walk's home of this T# (`stagingretire::LIVE_IMAGES`): the T#'s own sampled view of an image whose content is its tied
        // guest upload. A storage view may write the image, so it withdraws the upload and every home over it.
        if write {
            self.image_home_written(image);
        } else if self.facts(t.base).is_some_and(|f| f.written) {
            // Recorded work of the frame wrote the image: what it holds is not its upload alone.
            self.image_home_written(image);
        } else if view_format == s.format && declared.is_none() && !s.dcc {
            // The words name the view alone only when no part of its key comes from the call: a T# MIN_LOD at or below BASE_LEVEL gives every
            // use the same clamp (none, `view_min_lod`), and no slice window was given. Two views of one image for the same words are caught
            // where they are published (`ImageHomes::publish`).
            let keyed = window.is_none() && t.min_lod <= t.base_level * 256;
            let class = if keyed { super::super::compute::image_num_class(t.format).map(|c| c.code()) } else { Err(super::stagingretire::home_refusal::VIEW_KEY) };
            self.publish_image_home(tsharp, image, view, class);
        }
        let extent = vk::Extent3D { width: (t.width >> s.base_level).max(1), height: (t.height >> s.base_level).max(1), depth: s.depth };
        let surface = Surface { base: t.base, image, view, format: s.format, extent, aspect, image_aspect: aspect };
        // (The sRGB view of a force-degamma use is no image's representative view: `remember` keeps the first plain one.)
        if view_format != s.format || declared.is_some() {
            return Ok(surface);
        }
        Ok(self.remember(surface, write))
    }

    /// A read (or store) through the view `s` of the image at `base` that meets a layer the image holds as the device's value for a non-resident
    /// region (`Entry::device_value`): counted once, by the image's format, under `prt_nonresident_device_value`, with the suffixes that keep a
    /// difference from the source visible: `:blend_zero_prt` (an S# fetch with the bit set, where the zero texel is not what zero bytes decode to,
    /// `prt_zero_exact`, `prt_view_ok`), `:tfe` (a fetch with TFE or LWE set), `:write` (a store). Never a refusal (owner G391). Cost: nothing for an
    /// image with no such layer (one empty-slice test); else a pass over its few runs and one map update, per read.
    fn count_device_value(&mut self, base: u64, s: &TextureSpec, write: bool, uses: ImageUses) {
        let Some(e) = self.active.surfaces.get(&base) else { return };
        if e.device_value.is_empty() {
            return;
        }
        let format = e.format;
        if let Some((bits, met)) = device_value_census(&e.device_value, format, (s.base_layer, s.view_layers), &s.swizzle, write, uses) {
            self.contents.ledger.note_device_value(format, bits, met);
        }
    }

    /// The view of the depth plane of the depth image held at `base` that a T# reads (R32 over D32, R16 over D16): the image's own
    /// format and its depth aspect, the T#'s swizzle, levels and layers.
    fn depth_plane_surface(&mut self, base: u64, s: &TextureSpec, min_lod: u32, shape: &viewform::ViewShape) -> Result<Surface, &'static str> {
        let t = &s.t;
        let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_CREATE)?;
        // `--run-all`: bytes a refused or tainted writer owes are read as the image holds them, and the read is a taint (owner G271). Under carry (G487, live) the
        // same arm runs for the bytes a skipped writer owes: the sample reads what the depth image holds, and the read is counted (`depth_texels_owed`).
        let owed = self.check_sampled_depth_owed(e, s, self.stand.on || self.stand.carry)?;
        let (image, format, image_aspect) = (e.image, e.format, e.aspect);
        if owed {
            self.note_owed_read("depth_texels_owed", base);
        }
        let ty = if shape.own {
            match s.dim {
                Dim::D2 | Dim::D2Msaa => vk::ImageViewType::TYPE_2D,
                // The one form of a sampled cube is a cube array (`stagedecode`): a single cube is its layer 0.
                Dim::Cube | Dim::CubeArray => vk::ImageViewType::CUBE_ARRAY,
                _ => vk::ImageViewType::TYPE_2D_ARRAY,
            }
        } else {
            shape.ty
        };
        let key = ViewKey {
            ty: ty.as_raw(),
            format: format.as_raw(),
            aspect: vk::ImageAspectFlags::DEPTH.as_raw(),
            comps: [s.swizzle.r.as_raw(), s.swizzle.g.as_raw(), s.swizzle.b.as_raw(), s.swizzle.a.as_raw()],
            levels: (s.base_level, s.view_levels),
            layers: shape.layers,
            min_lod,
            slices: (0, 0),
            purpose: Purpose::Sampled,
        };
        let view = self.view(base, key)?;
        let extent = vk::Extent3D { width: (t.width >> s.base_level).max(1), height: (t.height >> s.base_level).max(1), depth: 1 };
        Ok(self.remember(Surface { base, image, view, format, extent, aspect: vk::ImageAspectFlags::DEPTH, image_aspect }, false))
    }

    /// The stencil plane of the depth image at `dbase` read through the T# `s` at the plane's base: a stencil-aspect view
    /// of the same image (the depth and stencil attachment of a draw must be one image, and a copy of the plane would be a
    /// second one, so there is no copy). A T# that is not a plain read of the plane is `surface_alias_mismatch`.
    fn stencil_surface(&mut self, io: &mut Io<'_>, s: &TextureSpec, write: bool, dbase: u64, f: &SurfaceFacts) -> Result<Surface, &'static str> {
        if !stencil_fits(f, s, write) {
            return Err(name::SURFACE_ALIAS);
        }
        let e = &self.active.surfaces[&dbase];
        // Direct stencil binding may be reached without the preflight's
        // plain-plane compression guard.
        let row = depth_layout::TEXTURE_STENCIL;
        crate::gpu::native_frame::issue::allwhy::what_if::wifimg::with_image_evaluation(
            &self.contents.ledger.diagnostics, row, row.prerequisite,
            |evaluation| e.take_texture_range(evaluation, DsPlane::Stencil, s, write, false).map(|_| ()),
            || e.check_texture_plane(DsPlane::Stencil, s, write),
        )?;
        e.check_stencil_read(io.arena, e.image, (s.base_level, s.view_levels), (s.base_layer, s.view_layers))?;
        let (image, format, image_aspect) = (e.image, e.format, e.aspect);
        let key = ViewKey {
            ty: vk::ImageViewType::TYPE_2D.as_raw(),
            format: format.as_raw(),
            aspect: vk::ImageAspectFlags::STENCIL.as_raw(),
            comps: [s.swizzle.r.as_raw(), s.swizzle.g.as_raw(), s.swizzle.b.as_raw(), s.swizzle.a.as_raw()],
            levels: (0, 1),
            layers: (0, 1),
            // (A nonzero T# min lod never reaches here: the one level view's last index is 0, `view_min_lod`.)
            min_lod: 0,
            slices: (0, 0),
            purpose: Purpose::Sampled,
        };
        let view = self.view(dbase, key)?;
        let extent = vk::Extent3D { width: s.t.width, height: s.t.height, depth: 1 };
        Ok(Surface { base: s.t.base, image, view, format, extent, aspect: vk::ImageAspectFlags::STENCIL, image_aspect })
    }
}

#[cfg(test)]
#[test]
fn fix2_lighting_mips_use_exact_recorded_metadata_extent() {
    // The four-level RGBA16F target of the first partial lighting launch.
    let words = [0x10e91200, 0xc4700000, 0x010dc1df, 0x91b30fac, 0, 0x00700030, 0x307b0000, 0x0010ea73];
    let spec = texture_spec(&words).unwrap();
    let request = texture_clear_request(&spec).unwrap();
    assert_eq!(spec.levels, 4);
    assert_eq!(request.metadata_bytes, GuestRange { base: 0x10ea733000, len: 0x1d000 });
    let mut images = NativeImages::new();
    ImageStore::meta_filled(&mut images, request.metadata_bytes, 0);
    assert!(images.texture_dcc_bind_clear(&spec, true, Some(false)).unwrap().is_some());
    let mut images = NativeImages::new();
    let short = GuestRange { len: request.metadata_bytes.len - 4, ..request.metadata_bytes };
    ImageStore::meta_filled(&mut images, short, 0);
    assert!(images.texture_dcc_bind_clear(&spec, true, Some(false)).unwrap().is_none());
}

#[cfg(test)]
#[test]
fn current_texture_dcc_clear_survives_storage_binding() {
    // RGBA16F 2560x1440, one level, with an exact DCC metadata fill.
    let words = [0x10bf9000, 0xc4700000, 0x0167c27f, 0x91b00fac, 0, 0x00700000, 0x207b0000, 0x0010ea82];
    let spec = texture_spec(&words).unwrap();
    let meta = GuestRange { base: 0x10ea822000, len: 0x1e000 };
    assert_eq!(texture_dcc_meta(&spec), Ok((meta.base, meta.len)));
    for reads in [None, Some(true), Some(false)] {
        let mut images = NativeImages::new();
        ImageStore::meta_filled(&mut images, meta, 0);
        let clear = images.texture_dcc_bind_clear(&spec, true, reads).unwrap().expect("the exact clear supplies initial texels");
        // SAFETY: the descriptor is RGBA16F.
        assert_eq!(unsafe { clear.value.float32 }, [0.0; 4]);
        assert!(images.texture_dcc_bind_clear(&spec, true, reads).unwrap().is_some(), "no clear was recorded yet");
        images.consume_texture_dcc_clear(&spec, clear);
        assert!(images.texture_dcc_bind_clear(&spec, true, reads).unwrap().is_none());

        ImageStore::meta_filled(&mut images, meta, 0);
        ImageStore::unrun_texture_write(&mut images, &words);
        assert!(images.texture_dcc_bind_clear(&spec, true, reads).unwrap().is_none());

        ImageStore::meta_filled(&mut images, GuestRange { len: meta.len - 4, ..meta }, 0);
        assert!(images.texture_dcc_bind_clear(&spec, true, reads).unwrap().is_none());

        ImageStore::meta_filled(&mut images, meta, 0x1010_1010);
        let result = images.texture_dcc_bind_clear(&spec, true, reads);
        if reads == Some(false) {
            assert!(result.unwrap().is_none());
        } else {
            assert_eq!(result.err(), Some(metaclear::name::DCC_COMP_TO_SINGLE));
            assert!(matches!(images.refills.meta.find(meta.base, meta.base + meta.len), metaclear::Found::Whole(_)));
        }
    }
    let mut images = NativeImages::new();
    ImageStore::meta_filled(&mut images, meta, 0);
    assert!(images.texture_dcc_bind_clear(&spec, false, Some(true)).unwrap().is_none());
    assert!(images.texture_dcc_bind_clear(&spec, true, None).unwrap().is_none());
    for (word, why) in [
        (0x2020_2020, metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD),
        (0x2222_2222, metaclear::name::DCC_CODE_UNKNOWN),
    ] {
        ImageStore::meta_filled(&mut images, meta, word);
        assert_eq!(images.texture_dcc_bind_clear(&spec, true, None).err(), Some(why));
    }
    ImageStore::meta_filled(&mut images, meta, 0xc0c0_c0c0);
    let clear = images.texture_dcc_bind_clear(&spec, true, Some(false)).unwrap().unwrap();
    assert_eq!(unsafe { clear.value.float32 }, [1.0; 4]);
}

#[cfg(test)]
#[test]
fn store_only_clear_refuses_expiry_between_refill_and_bind() {
    use std::sync::{Arc, atomic::{AtomicU64, Ordering::Relaxed}};
    use super::refill::dcckeys::{WriterProof, why};

    struct MapWriters(Arc<AtomicU64>);

    impl WriterProof for MapWriters {
        fn generation(&self) -> u64 { self.0.load(Relaxed) }
        fn backing(&self, lo: u64, hi: u64) -> Option<crate::mem::DirectBacking> {
            Some(crate::mem::DirectBacking { physical: lo, len: hi - lo, lifetime: 1, exposure: 0 })
        }
        fn current(&self, backings: &[crate::mem::DirectBacking]) -> Vec<bool> {
            vec![self.generation() == 1; backings.len()]
        }
    }

    let words = [0x10bf9000, 0xc4700000, 0x0167c27f, 0x91b00fac, 0, 0x00700000, 0x207b0000, 0x0010ea82];
    let spec = texture_spec(&words).unwrap();
    let (lo, len) = texture_dcc_meta(&spec).unwrap();
    let generation = Arc::new(AtomicU64::new(1));
    let mut images = NativeImages::new();
    images.retirement.live_retire = true;
    let table = Box::leak(Box::new(crate::gpu::native_frame::copyfresh::Freshness::new()));
    images.freshness.fresh = crate::gpu::native_frame::streamnote::Cursor::over(table);
    images.refills.meta_writes.writers = Some(Box::new(MapWriters(generation.clone())));
    ImageStore::meta_filled(&mut images, GuestRange { base: lo, len }, 0);
    images.meta_carried_flip(images.freshness.fresh.stamp());
    assert!(images.texture_dcc_bind_clear(&spec, true, Some(false)).unwrap().is_some());

    generation.store(2, Relaxed);
    assert!(matches!(images.texture_dcc_bind_clear(&spec, true, Some(false)), Err(why::FILL_STALE)));
    assert!(images.texture_dcc_clear_candidate(&spec).is_none());
    // The span stays stale after the refusal (nothing took it away), so a read of the held image is refused as well.
    assert_eq!(images.stale_carried_meta(lo, lo + len), Err(why::FILL_STALE));
    // Must change nothing: a store that reads (`Some(true)`) and a bind with no storage view keep their answers over the stale span (not this refusal).
    for reads in [Some(true), None] {
        assert!(!matches!(images.texture_dcc_bind_clear(&spec, true, reads), Err(why::FILL_STALE)), "{reads:?}: not a store-only bind");
    }
}

/// G487 carry: the bind the stale span refused (`store_only_clear_refuses_expiry_between_refill_and_bind`) goes on under `stand.carry` and the pass is counted; with carry off
/// the refusal is the same as before (checked there).
#[cfg(test)]
#[test]
fn dcc_key_carry_a_stale_fill_no_longer_refuses_the_bind() {
    use std::sync::{Arc, atomic::{AtomicU64, Ordering::Relaxed}};
    use super::refill::dcckeys::{WriterProof, why};

    struct MapWriters(Arc<AtomicU64>);

    impl WriterProof for MapWriters {
        fn generation(&self) -> u64 { self.0.load(Relaxed) }
        fn backing(&self, lo: u64, hi: u64) -> Option<crate::mem::DirectBacking> {
            Some(crate::mem::DirectBacking { physical: lo, len: hi - lo, lifetime: 1, exposure: 0 })
        }
        fn current(&self, backings: &[crate::mem::DirectBacking]) -> Vec<bool> {
            vec![self.generation() == 1; backings.len()]
        }
    }

    let words = [0x10bf9000, 0xc4700000, 0x0167c27f, 0x91b00fac, 0, 0x00700000, 0x207b0000, 0x0010ea82];
    let spec = texture_spec(&words).unwrap();
    let (lo, len) = texture_dcc_meta(&spec).unwrap();
    let generation = Arc::new(AtomicU64::new(1));
    let mut images = NativeImages::new();
    images.retirement.live_retire = true;
    images.stand.carry = true;
    let table = Box::leak(Box::new(crate::gpu::native_frame::copyfresh::Freshness::new()));
    images.freshness.fresh = crate::gpu::native_frame::streamnote::Cursor::over(table);
    images.refills.meta_writes.writers = Some(Box::new(MapWriters(generation.clone())));
    ImageStore::meta_filled(&mut images, GuestRange { base: lo, len }, 0);
    images.meta_carried_flip(images.freshness.fresh.stamp());
    assert!(images.texture_dcc_bind_clear(&spec, true, Some(false)).unwrap().is_some());

    generation.store(2, Relaxed);
    assert!(!matches!(images.texture_dcc_bind_clear(&spec, true, Some(false)), Err(why::FILL_STALE)), "carry: the stale fill is no refusal");
    assert!(images.stale_carried_meta(lo, lo + len).is_ok());
    assert!(images.refills.meta_writes.stale_passed.load(Relaxed) >= 1, "the pass is counted");
}

#[cfg(test)]
#[test]
fn allwhy_visits_unread_texture_bits_and_invalid_address_independently() {
    let words = [0, 0, 1 << 30, 0, 0, 0, 0, 0];
    assert_eq!(texture_spec_view(&words, false, ImageUses::default(), false).unwrap_err(), name::TEXTURE_WORDS);
    let mut evidence = super::super::issue::allwhy::Evidence::default();
    let stop = &mut super::super::issue::allwhy::NativeStop::default();
    assert!(observe_spec(&words, ImageUses::default(), false, stop, &mut evidence).is_none());
    // The native decode stops at the unread bits; the base and the type are the research pass's lines, not failing rules.
    assert_eq!(stop.at(), Some(name::TEXTURE_WORDS));
    assert!(evidence.contains(name::TEXTURE_WORDS));
    assert!(!evidence.contains(name::TEXTURE_BASE));
    assert!(!evidence.contains(name::TEXTURE_TYPE));
    let lines = evidence.reason_lines();
    for later in [name::TEXTURE_BASE, name::TEXTURE_TYPE] {
        let research = format!("research {later}: after native stop at {}", name::TEXTURE_WORDS);
        assert!(lines.contains(&research), "{lines:#?}");
    }
    let mut only_type = super::super::issue::allwhy::Evidence::default();
    let words = [4096, 0, 0, 0, 0, 0, 0, 0];
    observe_spec(&words, ImageUses::default(), false, &mut Default::default(), &mut only_type);
    assert!(!only_type.contains(name::TEXTURE_WORDS));
    assert!(!only_type.contains(name::TEXTURE_BASE));
}

/// n18u4: the case of a DCC texture's first bind that no clear, plain or saved proof covers (`dcc_unfilled_start`): the start hole stays on a named
/// path, whichever it is, and a fill the game issued is named when it was seen and not taken. Pure: the engine's own records only.
#[cfg(test)]
#[test]
fn n18u4_a_first_bind_with_no_taken_fill_names_which_path_its_hole_stays_on() {
    let words = [0x1103_1000, (56 << 20) | (3 << 30), 15 | (63 << 14), 4 | (5 << 3) | (6 << 6) | (7 << 9) | (27 << 20) | (9 << 28), 0, 0,
        DCC_ENABLE | DCC_PIPE_ALIGNED, 0x0011_0320];
    let spec = texture_spec(&words).unwrap();
    let (lo, size) = texture_dcc_meta(&spec).unwrap();
    assert_eq!((lo, size), (0x11_0320_0000, 0x1000));
    let fresh = || {
        let mut images = NativeImages::new();
        images.retirement.live_retire = true;
        images
    };
    // Nothing of the game wrote or filled the metadata: the named path, nothing made up.
    assert_eq!(fresh().dcc_unfilled_start(&spec), DccStart::NoFill);
    // A command that wrote or may have written the metadata was booked (refused or skipped): the hole is that command's.
    let mut images = fresh();
    images.meta_writes_note(lo, lo + size);
    assert_eq!(images.dcc_unfilled_start(&spec), DccStart::ProducerBooked(refill::dcckeys::why::DEVICE_WRITTEN));
    let mut images = fresh();
    images.meta_writes_note(lo + size, lo + 2 * size);
    assert_eq!(images.dcc_unfilled_start(&spec), DccStart::NoFill, "a write beside the metadata is no producer of it");
    let mut images = fresh();
    images.meta_writes_unknown();
    assert_eq!(images.dcc_unfilled_start(&spec), DccStart::ProducerBooked(refill::dcckeys::why::WRITER_UNKNOWN));
    // A fill the game issued that this bind cannot take: named by what stops it.
    let mut images = fresh();
    ImageStore::meta_filled(&mut images, GuestRange { base: lo, len: size / 2 }, 0);
    assert_eq!(images.dcc_unfilled_start(&spec), DccStart::FillNotTaken(name::TEXTURE_DCC_FILL_PARTIAL));
    let mut images = fresh();
    ImageStore::meta_filled(&mut images, GuestRange { base: lo, len: size + 0x1000 }, 0);
    assert_eq!(images.dcc_unfilled_start(&spec), DccStart::FillNotTaken(name::TEXTURE_DCC_CLEAR), "a wider fill needs the placed image of a later bind");
    let mut images = fresh();
    ImageStore::meta_filled(&mut images, GuestRange { base: lo, len: size }, 0x2222_2222);
    assert_eq!(images.dcc_unfilled_start(&spec), DccStart::FillNotTaken(metaclear::name::DCC_CODE_UNKNOWN));
    // The exact fill of a code is a clear: the bind takes it, so the hole path is never asked.
    let mut images = fresh();
    ImageStore::meta_filled(&mut images, GuestRange { base: lo, len: size }, 0xC0C0_C0C0);
    assert!(images.texture_dcc_bind_clear(&spec, true, Some(false)).unwrap().is_some());
    // The line is said once for a texture and case; a second case of the same texture is another line.
    let mut images = fresh();
    images.dcc_start_note(&spec, DccStart::NoFill);
    images.dcc_start_note(&spec, DccStart::NoFill);
    images.dcc_start_note(&spec, DccStart::GameFill);
    assert_eq!(images.refills.meta_writes.starts.said.iter().map(|&(base, case)| (base, case)).collect::<Vec<_>>(),
        [(spec.t.base, "game_fill_taken"), (spec.t.base, "no_game_fill")]);
}

/// Vulkan VkImageViewCreateInfo: a view format other than the image's must be compatible. Only the declared sRGB twin and the MSAA
/// storage view are offered (pure).
fn view_format_declared(e: &Entry, key: &ViewKey, format: vk::Format) -> bool {
    if format == e.format {
        return true;
    }
    if key.purpose == Purpose::Storage
        && createinfo::class_view_declared(e.format, e.class_list.as_ref().map(|list| &list[..]), format)
    {
        return true;
    }
    // The unsigned integer view of the multisample kernels: a storage view of an image made with the storage use, or a colour attachment or sampled view
    // of one made for the attachment route (`msaaroute`).
    let storage = ((e.msaa_storage && key.purpose == Purpose::Storage) || (e.msaa_attach && matches!(key.purpose, Purpose::Color | Purpose::Sampled)))
        && msaaimg::storage_key(e.format, e.layers).is_ok_and(|k| k.format == key.format);
    if storage {
        format_table::view_compatible(e.format, format)
    } else {
        srgbpair::sampled_view_declared(e.format, e.srgb_pair, format)
    }
}

/// Unit FL item 3: the size or LOD query of a scratch stand-in reads the Vulkan null descriptor where the device offers it, and keeps the named refusal where it does not.
#[cfg(test)]
mod fl_scratch_query_tests {
    use super::*;
    use super::envelope::{F_GET_LOD, F_RESINFO, F_STORE_PCK, F_LOAD};

    const KINDS: [StandIn; 4] = [StandIn::Colour, StandIn::Depth, StandIn::Uint, StandIn::Sint];
    const TYPES: [u32; 8] = [8, 9, 10, 11, 12, 13, 14, 15];

    fn query() -> ImageUses { ImageUses { other: true, forms: F_RESINFO, ..Default::default() } }

    #[test]
    fn a_scratch_t_sharp_has_a_null_twin_of_its_own_kind_type_and_depth_and_nothing_else_has() {
        for kind in KINDS {
            for ty in TYPES {
                for depth in [1, 6, 12] {
                    let scratch = unbound_words_of(kind, ty, depth, true);
                    let twin = scratch_null_twin(&scratch).unwrap_or_else(|| panic!("{kind:?} {ty} {depth}"));
                    assert_eq!(twin, unbound_null_words_of(kind, ty, depth), "{kind:?} {ty} {depth}");
                    assert!(is_null_stand_in(Tsharp::decode(&twin).base) && !is_unbound_scratch(Tsharp::decode(&twin).base));
                    // The spec the shader's translation and the bind read is the scratch's own.
                    let (a, b) = (texture_spec(&scratch), texture_spec(&twin));
                    let shape = |s: &TextureSpec| (s.format, format!("{:?}", s.dim), s.levels, s.layers, s.depth, s.samples, s.view_layers);
                    assert_eq!(a.as_ref().map(shape).ok(), b.as_ref().map(shape).ok(), "{kind:?} {ty} {depth}");
                    // The read stand-in, the null one and an ordinary T# have no twin.
                    assert_eq!(scratch_null_twin(&unbound_words_of(kind, ty, depth, false)), None);
                    assert_eq!(scratch_null_twin(&twin), None);
                }
            }
        }
        assert_eq!(scratch_null_twin(&[0; 8]), None);
        assert_eq!(scratch_null_twin(&[0x1000, 56 << 20, 1 << 31, (9 << 28) | (9 << 20), 0, 0, 0, 0]), None);
    }

    #[test]
    fn a_size_or_lod_query_of_a_scratch_colour_or_depth_stand_in_takes_the_null_twin_where_the_device_offers_it() {
        for kind in [StandIn::Colour, StandIn::Depth] {
            let scratch = unbound_words_of(kind, 9, 1, true);
            let twin = unbound_null_words_of(kind, 9, 1);
            for uses in [query(), ImageUses { other: true, forms: F_GET_LOD, ..Default::default() }, ImageUses { other: true, forms: F_RESINFO | F_GET_LOD, ..Default::default() },
                ImageUses { store: true, ..query() }, ImageUses { other: true, forms: F_RESINFO | F_STORE_PCK, ..Default::default() }] {
                // A made-up device report that offers nullDescriptor: the twin. One that does not: the named refusal, as before.
                assert_eq!(scratch_query_route(&scratch, uses, true), Ok(Some(twin)), "{kind:?} {uses:?}");
                assert_eq!(scratch_query_route(&scratch, uses, false), Err(name::TEXTURE_UNBOUND_STORAGE_READ), "{kind:?} {uses:?}");
            }
        }
    }

    #[test]
    fn every_other_use_of_a_scratch_stand_in_and_every_other_t_sharp_is_decided_as_before() {
        let scratch = unbound_words_of(StandIn::Colour, 9, 1, true);
        for offered in [true, false] {
            // A texel read beside the query, a texel read alone, and no named use are reads: the old refusal in `texture_surface_of` still names them.
            for uses in [ImageUses { fetch: true, ..query() }, ImageUses { sample: true, ..query() }, ImageUses { other: true, forms: F_RESINFO | F_LOAD | 0x1000, ..Default::default() },
                ImageUses { fetch: true, ..Default::default() }, ImageUses::default(), ImageUses { store: true, ..Default::default() },
                ImageUses { other: true, forms: F_STORE_PCK, ..Default::default() }] {
                assert_eq!(scratch_query_route(&scratch, uses, offered), Ok(None), "{uses:?} {offered}");
            }
            // An integer scratch is bound only for atomics: a query of it is not a scratch read, so it is not decided here.
            for kind in [StandIn::Uint, StandIn::Sint] {
                assert_eq!(scratch_query_route(&unbound_words_of(kind, 9, 1, true), query(), offered), Ok(None), "{kind:?}");
            }
            // The read stand-in, the null stand-in and a bound T# are never a scratch.
            for words in [unbound_words_of(StandIn::Colour, 9, 1, false), unbound_null_words_of(StandIn::Colour, 9, 1), [0x1000, 56 << 20, 1 << 31, (9 << 28) | (9 << 20), 0, 0, 0, 0]] {
                assert_eq!(scratch_query_route(&words, query(), offered), Ok(None));
            }
        }
    }
}

#[cfg(test)]
mod n20lz_view2d_tests {
    use super::*;
    use crate::gpu::native_frame::images::sparse::{attempt::volume_view2d_dense, make};

    /// The refusal `view_in_with` gives a 2D view of a volume without the flag is the one the store notes; no other result is. The decision it feeds
    /// (`volume_view2d_dense`) flips for that base only: the next image made there is dense, any other base and any other device report are as before.
    #[test]
    fn a_refused_2d_view_of_a_volume_notes_its_base_and_the_next_creation_is_dense() {
        use super::super::createinfo::view2d_refusal;
        let offered = crate::gpu::native_frame::images::view_offer_of(true, true, false);
        let none = crate::gpu::native_frame::images::view_offer_of(true, false, false);
        let mut state = make::State::default();
        let (base, other) = (0x30_0000u64, 0x50_0000u64);
        // A sparse volume (no flag) viewed as a sampled or storage 2D image: the refusal, noted.
        let refused: Result<(), &'static str> = view2d_refusal(true, vk::ImageViewType::TYPE_2D, true, false).map_or(Ok(()), Err);
        assert!(refused_2d_view_of_volume(&refused));
        if refused_2d_view_of_volume(&refused) {
            state.note_volume_viewed_2d(base);
        }
        // The next creation of that volume, with blocks the game left unbound: dense where the device offers the view, sparse where it does not.
        assert!(volume_view2d_dense(true, &offered, true, state.volume_viewed_2d(base)));
        assert!(!volume_view2d_dense(true, &none, true, state.volume_viewed_2d(base)));
        // Before the note, and for another volume, a volume with unbound blocks stays sparse.
        assert!(!volume_view2d_dense(true, &offered, true, state.volume_viewed_2d(other)));
        assert!(!volume_view2d_dense(true, &offered, true, make::State::default().volume_viewed_2d(base)));
    }

    /// Must change nothing: a view that is made, a view of a volume that has the flag, a view of anything that is not a sampled or storage 2D view
    /// of a volume, and every other refusal note nothing.
    #[test]
    fn every_other_view_result_notes_nothing() {
        use super::super::createinfo::view2d_refusal;
        let result = |volume, ty, sampled_or_storage, ok| view2d_refusal(volume, ty, sampled_or_storage, ok).map_or(Ok(()), Err);
        assert!(!refused_2d_view_of_volume(&result(true, vk::ImageViewType::TYPE_2D, true, true)), "the volume has the flag");
        assert!(!refused_2d_view_of_volume(&result(false, vk::ImageViewType::TYPE_2D, true, false)), "not a volume");
        assert!(!refused_2d_view_of_volume(&result(true, vk::ImageViewType::TYPE_3D, true, false)), "a 3D view of a volume");
        assert!(!refused_2d_view_of_volume(&result(true, vk::ImageViewType::TYPE_2D, false, false)), "an attachment view");
        assert!(!refused_2d_view_of_volume(&Ok::<_, &'static str>(vk::ImageView::null())));
        assert!(!refused_2d_view_of_volume(&Err::<(), _>(name::IMAGE_CUBE_UNSUPPORTED)));
        assert!(!refused_2d_view_of_volume(&Err::<(), _>(name::IMAGE_FORMAT_USAGE)));
        assert!(refused_2d_view_of_volume(&Err::<(), _>("image_view_2d_of_3d_image_not_compatible")));
    }
}
