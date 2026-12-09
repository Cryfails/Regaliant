//! M1 lane D: the seam's [`ImageStore`] (`issue/seam.rs`): textures, samplers, colour and depth targets from saved
//! memory and registers, as `VkImage`s with views, filled through `detile.rs`.
//!
//! What the game does comes from the game's words: the T# (8 dwords), the S# (4 dwords), the CB and DB registers.
//! How it is done is the PC way: one `VkImage` per guest surface, uncompressed, found again by its guest base.
//!
//! STRICT (owner): nothing is guessed. A T# bit this decode does not read, a type, format, mip range or tiling it
//! cannot lay out, is an `Err(name)` (the consumer that skips the command names the hole). A surface whose
//! frame-start bytes the save does not prove is handed out filled with the hole pattern and named (a [`Hole`] with
//! the surface's area): `read_before_write` for the GPU-written kinds (`gpu_image_contents`, `target_contents`),
//! else the save's own kind (`texture_unmapped`, `cpu_write_during_frame`, ...), `arena_gap` for bytes outside
//! every saved block, the `detile.rs` refusal's name (`detile_slice_xor_unmodeled`, ...), and `target_dcc`,
//! `target_htile`, `target_stencil` for the metadata native does not use.
//!
//! When the name is given: a texture's holes are named when it is made (a texture is made by its first read). A
//! colour or depth target is made by the draw that renders into it, and whether that draw reads the old contents
//! (blend, depth or stencil test) is the draw's own state, which only lane B knows. So a target's holes are kept
//! on the surface and handed out by [`NativeImages::start_holes`]; lane B names them when its draw reads the
//! target (naming them at creation would mark every fully overwritten target, the display buffer first).
//!
//! The hole pattern: colour formats cleared to (1, 0, 1, 1) (float and integer alike), block compressed formats
//! filled with 0xFF bytes, depth cleared to 0.5 and stencil to 0.
//!
//! Recording: `texture`, `color_target` and `depth_target` record the clear and the upload of a new surface into
//! `io.rec.cmd()` (declaring `Use::TransferDst` first), so call them while no rendering instance is open (lane B
//! declares a draw's uses before it begins rendering). The staging buffers live until [`NativeImages::release_staging`]
//! (after the submit that used them completed) or drop.
//!
//! Seam additions (own file only): [`NativeImages::sampler_cmp`] takes the compare flag the seam's `sampler`
//! cannot carry (`sampler` is `sampler_cmp(.., false)`); [`NativeImages::release_staging`].

#![allow(dead_code)]

mod alias;
mod cover;
mod envelope;
mod guestsync;
mod sheet;
mod standin;

use super::dccextent;

use alias::{AliasHoles, CreatedHoles, Extent, Reach};
use cover::Cover;
pub use cover::{Must, Rect as CoverRect};

use super::compute::GuestRange;
use super::detile::{NativeLayout, Refusal, SurfaceDesc};
use super::metaclear;
use super::issue::arena::RangeSet;
use super::issue::seam::{Arena, Area, BufRef, CompareFacts, DumpFacts, FrameStart, Hole, ImageStore, ImageUses, Io, PrevWrites, Recorder, Surface, Unrun, Use, hole};
use super::regs::Regs;
use crate::gpu::desc::Tsharp;
use crate::gpu::native_pass::rres_sampler::{self, SamplerCaps};
use crate::gpu::vk::ctx;
use crate::gpu::images as old;
use super::savefmt::SavedTexels;
use ash::vk;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

pub use envelope::{Fetch, describe_read, fetches, image_uses, is_compare_sample, reach_of_fetches};
pub use sheet::hook as sheet_hook;

// ---------------------------------------------------------------------------------------------
// Names (stable: rows and holes-<i>.txt are matched by them)
// ---------------------------------------------------------------------------------------------

pub mod name {
    /// The T# has a nonzero bit the decode does not read (w6, w7, the gaps and the unread fields).
    pub const TEXTURE_WORDS: &str = "texture_words_unmapped";
    /// The T# min lod is nonzero and the view cannot carry it: the device has no `VK_EXT_image_view_min_lod`, or the view is a
    /// storage view (a minimum LOD clamps sampling; nothing in Vulkan gives a store one).
    pub const TEXTURE_MIN_LOD: &str = "texture_min_lod";
    /// The T# min lod is above the index of the view's last mip level (Vulkan VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456).
    pub const TEXTURE_MIN_LOD_RANGE: &str = "texture_min_lod_beyond_view";
    /// 1D, 1D array, MSAA or no type.
    pub const TEXTURE_TYPE: &str = "texture_type_unmapped";
    /// A 2D T# two bindings of one draw read in two forms, a plain 2D image and a one-layer 2D array (`ImageUses`): one view cannot be both.
    pub const IMAGE_VIEW_FORMS_DIFFER: &str = "image_view_forms_differ";
    /// A 3D volume the store does not model (kept as a name: the T# reads as a volume only in the 64 KiB S mode, one level).
    pub const TEXTURE_3D: &str = "texture_3d_unmodeled";
    /// A 3D T# whose swizzle mode is not the one the extent is sized for (64 KiB S, mode 9).
    pub const TEXTURE_3D_MODE: &str = "texture_3d_mode_unmodeled";
    /// A 3D T# of more than one level (the chain's layout is not sized), or whose element is not 1 to 16 bytes plain.
    pub const TEXTURE_3D_MIPS: &str = "texture_3d_mips_unmodeled";
    /// The T# format has no Vulkan format here.
    pub const TEXTURE_FORMAT: &str = "texture_format_unmapped";
    /// A swizzle selector the view cannot express (not 0, 1, 4 to 7).
    pub const TEXTURE_DST_SEL: &str = "texture_dst_sel_unmapped";
    /// The base or last level is outside the resource's mip chain, or the chain is longer than the size allows.
    pub const TEXTURE_MIPS: &str = "texture_mip_range_unmapped";
    /// A texture base of 0.
    pub const TEXTURE_BASE: &str = "texture_base_null";
    /// A surface already made at this base has another format, size, mip count or layer count and cannot be told apart
    /// from the memory the request names: a volume against a 2D image, a depth or stencil plane, fewer levels or layers,
    /// or an image of another format or size that a command wrote (its bytes are not those of the shape asked for; see
    /// [`reshape_of`]).
    pub const SURFACE_ALIAS: &str = "surface_alias_mismatch";
    /// A command fetched surfaces one after another and a later fetch made an earlier one's image larger in layers
    /// (`NativeImages::grow`): the earlier handle is the image that was replaced. The next command finds the larger one.
    pub const SURFACE_GROWN_IN_FETCH: &str = "surface_grown_in_fetch";
    /// A T# views mip levels of a surface that were not filled: the surface was made by an earlier T# of the same
    /// base whose view interval (BASE_LEVEL..=LAST_LEVEL) did not hold them, and only that interval was read from the save.
    pub const TEXTURE_VIEW_UNFILLED: &str = "texture_view_unfilled";
    /// No colour target in this slot (CB_COLORn_INFO format 0).
    pub const TARGET_UNBOUND: &str = "target_not_bound";
    /// The CB format and number type have no Vulkan format.
    pub const TARGET_FORMAT: &str = "target_format_unmapped";
    /// CB_COLORn_INFO.ENDIAN is not 0 (a byte swap of the stored colour; no native equivalent is proven).
    pub const TARGET_ENDIAN: &str = "target_endian_unmapped";
    /// DB_Z_INFO.FORMAT is a depth format with a stencil plane that is not Z_32_FLOAT (the only one whose Vulkan format is proven).
    pub const TARGET_ZS_FORMAT: &str = "target_depth_stencil_format_unmapped";
    /// A target view this store does not model (3D, an array, a mip or a slice other than the first).
    pub const TARGET_VIEW: &str = "target_view_unmodeled";
    /// The Vulkan device refused the image, its memory or its views.
    pub const IMAGE_CREATE: &str = "image_create_failed";
    /// More distinct sampler states than the device's `maxSamplerAllocationCount` (never a near sampler in their place).
    pub const SAMPLER_ALLOCATION_LIMIT: &str = "sampler_allocation_limit";
    /// A cube T# (or a CUBE view of a square array) asks for an image the device does not support as cube compatible for the
    /// format and usage (`vkGetPhysicalDeviceImageFormatProperties` with `CUBE_COMPATIBLE` fails or its limits are short).
    pub const IMAGE_CUBE_UNSUPPORTED: &str = "image_cube_compatible_unsupported";
    /// A custom border colour (S# BORDER_COLOR_TYPE 3) under a view whose DST_SEL is not the identity or whose format is an integer one.
    pub const SAMPLER_BORDER_CUSTOM_MAPPED: &str = "sampler_border_custom_mapped";
    /// A sampler that needs a border colour component mapping on a device without `borderColorSwizzle`.
    pub const BORDER_SWIZZLE_UNSUPPORTED: &str = "sampler_border_swizzle_unsupported";
    /// An image made over memory the GPU wrote as a buffer (`desc_gpu_written_load` when the CPU reads it) takes its first contents from
    /// the device's copy of that memory, put in the image's order on the device (`gpudetile.rs`, every layout the upload path decodes:
    /// linear, thin patterned modes with mip tails and slice XOR, thick 3D, element sizes 1 to 16 bytes, block formats). The cases the
    /// rule cannot serve are named, each by its reason: the memory is not on the device in one buffer, the layout is past the kernel's
    /// 32-bit arithmetic (a layer of 4 GiB or more), or the layer's device address is not a multiple of 4,
    pub const IMAGE_GPU_WRITTEN_RANGE: &str = "image_gpu_written_range";
    /// bytes the save names non-resident (a partially resident texture's unmapped part reads as zero; the device copy holds other bytes there),
    pub const IMAGE_GPU_WRITTEN_NONRESIDENT: &str = "image_gpu_written_nonresident";
    /// a texture over memory the save names non-resident (a PRT aperture's unmapped part) whose fetches are not all proven to read
    /// the zero (`ImageUses::prt_zero_ok`: every fetch a sampler fetch whose S# has `blend_zero_prt`, TFE and LWE clear), or whose
    /// format or view does not make the zero a zero texel (`prt_zero_exact`, `prt_view_ok`): what a fetch of a non-resident texel returns
    /// is not defined by a source the port holds. The image is not made, or a later use of one made with the zero is refused,
    pub const PRT_NONRESIDENT_VALUE_UNPROVEN: &str = "prt_nonresident_value_unproven";
    /// the device has no buffer device addresses or the kernel's pipeline could not be made,
    pub const IMAGE_GPU_DETILE_UNAVAILABLE: &str = "image_gpu_detile_unavailable";
    /// and memory that has two homes: a recorded storage-image write to the same memory (another image's store) and a recorded buffer
    /// write over it, with no order between them (the arena's written set holds no stamps and the arena holds no image writes), so the
    /// device's copy of the memory is not the one true contents.
    pub const IMAGE_TWO_HOMES: &str = "image_two_homes";
    /// A buffer reader meets memory whose newest bytes are an image's, and the image's guest-layout bytes cannot be given exactly: the
    /// memory is DCC, HTILE, FMASK/CMASK or MSAA-metadata compressed and no recorded decompress made it plain (the console's compressor
    /// produced those bytes; the engine cannot reproduce them).
    pub const IMAGE_GUEST_BYTES_COMPRESSED: &str = "image_guest_bytes_compressed";
    /// A buffer reader meets memory the save names GPU-image memory (`gpu_image_contents`, a target's contents) at a base no image of the
    /// store covers yet, so no layout (swizzle, pitch, mip chain) says where its texels lie: the save's `gimg` lines carry none.
    pub const IMAGE_GUEST_LAYOUT_UNKNOWN: &str = "image_guest_layout_unknown";
    /// A buffer reader meets a depth or stencil image's memory: the engine gives guest bytes of colour images only.
    pub const IMAGE_GUEST_DEPTH_UNSERVED: &str = "image_guest_depth_unserved";
    /// A buffer reader meets an image whose texel size is not the guest element size of its layout (a format the engine converted).
    pub const IMAGE_GUEST_FORMAT: &str = "image_guest_format_unserved";
    /// A buffer reader of this frame read memory above the base of a save-named GPU image (`gpu_image_contents`, a target's contents) before the
    /// store held that image, so no surface said how far the image reaches (the save carries no extent): the arena's bytes it read are the save's
    /// stale ones of memory the image owns. Named when the image is made and its range shows the read inside it; a surface-level hole
    /// (the reader had run: its inputs, not its refusal, are what the hole names).
    pub const IMAGE_GUEST_READ_BEFORE_REGISTERED: &str = "image_guest_read_before_registered";
    /// The staging buffer for the upload could not be made.
    pub const IMAGE_UPLOAD: &str = "image_upload_failed";
    /// Frame-start colour contents are DCC compressed (native does not use DCC).
    pub const TARGET_DCC: &str = "target_dcc";
    /// Frame-start texture contents are DCC compressed (native does not use DCC).
    pub const TEXTURE_DCC: &str = "texture_dcc";
    /// A DCC texture whose metadata the T# names was not proven cleared: the T# metadata address and extent are not the
    /// extent of a recorded fill (the extent is addrlib's for the allocation the T# describes: `texture_dcc_meta`). The
    /// frame's text says which.
    pub const TEXTURE_DCC_CLEAR: &str = "texture_dcc_clear_unproven";
    /// A DCC texture whose metadata a proven fill holds with a clear code that means a colour in the format of the surface
    /// that was written (0x40, 0x80, 0xC0: "one" is the format's own one, so it depends on the writer's number type; 0x20: the
    /// colour is in the writing target's CB_COLORn_CLEAR_WORD registers). The texture is the first user of the image: no
    /// target of this frame wrote it, so neither the writer's format nor its registers are proven. A target that binds the
    /// image takes the same fill (`meta_clear`) with the CB format and registers.
    pub const TEXTURE_DCC_WRITER: &str = "texture_dcc_writer_unproven";
    /// The save holds texels read back from the old core's GPU image at this base, and they are not native's own image spec
    /// (format, size, layers, levels): the save's refusal of the GPU-written contents stands.
    pub const GPU_IMAGE_SAVED_SPEC_DIFFERS: &str = "gpu_image_saved_spec_differs";
    /// Frame-start depth contents are HTILE compressed (native does not use HTILE).
    pub const TARGET_HTILE: &str = "target_htile";
    /// The stencil plane's frame-start contents are not read yet.
    pub const TARGET_STENCIL: &str = "target_stencil";
    /// A proven fill of a surface's memory whose byte has no exact clear value in the surface's format (a float or snorm
    /// format with the byte 0xFF).
    pub const FILL_CLEAR_INEXACT: &str = "fill_clear_inexact";
    /// A proven fill of a surface's memory with a byte this store has no proven clear value for.
    pub const FILL_VALUE_UNPROVEN: &str = "fill_value_unproven";
    /// A proven fill of a depth or compressed surface's memory (no clear is modelled).
    pub const FILL_FORMAT: &str = "fill_format_unproven";
    /// A recorded buffer write (a shader store to a storage buffer) covered the memory of a depth or stencil plane in
    /// this frame, and a shader reads the plane as an image. Vulkan does not mirror a buffer write into a separate
    /// optimal-tiling image (the image is its own allocation), and a buffer to image copy would be a second copy of the
    /// same bytes through a layout native does not model, so the read is refused by this name. The title's stencil
    /// plane is memset by a compute program (`cs_set_uint4_c`) just before it is read.
    pub const IMAGE_PLANE_BUFFER_WRITE: &str = "image_plane_buffer_write";
    /// Why a depth surface whose HTILE the game bound stays `target_htile` (its reads name that): the game's depth
    /// contents at the start of the draws are a fast clear (HTILE = 0 is the driver library's fast-clear value for depth
    /// 0.0 with the stencil tiles off; the decompress draw then writes DB_DEPTH_CLEAR), and turning HTILE into a native
    /// clear value is not proven yet: the HTILE extent at the console's settings, and what the memset program writes from
    /// its own bytes, are both open. No clear is recorded for it.
    pub const DEPTH_FAST_CLEAR_UNPROVEN: &str = "depth_fast_clear_unproven";
    /// A surface a session kept from an earlier frame (the save names its contents as the GPU's, which it could not
    /// save): its contents are what native drew, and that drawing was not whole (the frame that wrote it had holes, or
    /// the surface was made with holes, so what it covers is unknown).
    pub const CARRY_INCOMPLETE: &str = "carry_incomplete";
}

/// The census tool (`--native-replay`) asks every image store for its frame's guest-sync counts (`guestsync::Counts`); the game never calls this,
/// and then its queries count nothing.
pub fn census_counts_on() {
    guestsync::ask_for_counts();
}

/// The hole a save hole kind (meta.txt) becomes: the GPU-written contents are `read_before_write`, the others
/// keep the save's own name.
pub fn hole_name_of_save_kind(kind: &str) -> String {
    match kind {
        "gpu_image_contents" | "target_contents" => hole::READ_BEFORE_WRITE.to_string(),
        other => other.to_string(),
    }
}

// ---------------------------------------------------------------------------------------------
// T# decode (pure)
// ---------------------------------------------------------------------------------------------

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
/// (eboot 0xad504f). That output is not made here and stays refused (the reader's `lod_stats_not_written` skip; the
/// native store never builds `lod_stats`). The texel results are measured on the same iGPU through raw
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
    &[(1 << 29, "format_bit29")],
    &[(0x3 << 12, "width_hi_gap"), (0x3 << 28, "height_hi_gap"), (1 << 30, "w2_bit30")],
    &[(0x7 << 25, "bc_swizzle")],
    &[(0x7 << 13, "w4_gap"), (0x7 << 29, "w4_upper")],
    &[(0xf, "array_pitch"), (!0xff & !(0x7 << 20) & !(1 << 25), "w5_upper")],
    &[(!0x3ff, "w6")],
    &[(!0, "w7")],
];

/// T# word 6 bit 21: delta colour compression on (RDNA2 ISA Table 45, "compression enable"). DCC is lossless, so a
/// texture fetch returns the values written; with it set, the DCC fields (w6 bits 15 and up, all of w7) are read.
pub const DCC_ENABLE: u32 = 1 << 21;

/// The first nonzero unread T# bit, as (field name, bits). For the rows; the refusal itself is [`name::TEXTURE_WORDS`].
pub fn unread_field(words: &[u32; 8]) -> Option<(&'static str, u32)> {
    let mut words = *words;
    if words[6] & DCC_ENABLE != 0 {
        words[6] &= 0x7fff;
        words[7] = 0;
    }
    for (w, table) in words.iter().zip(UNMAPPED.iter()) {
        for &(mask, field) in *table {
            if w & mask != 0 {
                return Some((field, w & mask));
            }
        }
    }
    None
}

/// T# word 6 bit 19, `Meta Pipe Aligned` (RDNA2 ISA Table 45, bit 211): the metadata keeps pipe alignment.
pub const DCC_PIPE_ALIGNED: u32 = 1 << 19;

/// The metadata a T# with `Compression Enable` names: its guest base and byte size, or why the size is not proven. The base
/// is the T#'s `Meta Data Address` (ISA Table 45, bits 255:216, address bits 47:8: word 6 bits 31:24 are its low byte, word 7
/// the rest). The size is addrlib's `HwlComputeDccInfo` (`dccextent::dcc_extent`, checked against the game's own fills: 3840x2160
/// RGBA16F = 0x48000, 1920x1080 RGBA16F of four levels = 0x1d000) for the allocation the T# describes: a one-sample thin
/// 2D resource of `levels` mip levels (T# MAX_MIP, the resource's count; BASE_LEVEL 0) and `layers` array slices, in a
/// render-target-optimized X mode (4 KiB or 64 KiB), pipe aligned or not (T# `Meta Pipe Aligned`). The mips the texel layout
/// keeps in its tail (`MipLayout::tail`) are addrlib's `firstMipIdInTail`. A volume, a compressed or depth format, a view that
/// does not start at level 0 or a chain whose size the T# does not prove is `target_meta_extent_unproven`. The T# has no
/// META_LINEAR bit (a colour target's register has), so the caller asks that a recorded fill has exactly this size.
pub fn texture_dcc_meta(s: &TextureSpec) -> Result<(u64, u64), &'static str> {
    let w = &s.t.raw;
    let t = &s.t;
    if !s.dcc || s.dim == Dim::D3 || t.base_level != 0 || is_compressed(s.format) || old::is_depth(s.format) {
        return Err(metaclear::name::EXTENT_UNPROVEN);
    }
    let base = ((u64::from(w[6] >> 24)) | (u64::from(w[7]) << 8)) << 8;
    if base == 0 {
        return Err(metaclear::name::EXTENT_UNPROVEN);
    }
    // The resource's mip count: MAX_MIP + 1 when set; without it only a view of level 0 alone proves a one level resource.
    let levels = if t.max_mip > 0 { t.max_mip + 1 } else if t.last_level == 0 { 1 } else { return Err(metaclear::name::EXTENT_UNPROVEN) };
    if levels != s.levels {
        return Err(metaclear::name::EXTENT_UNPROVEN);
    }
    let first_tail = if levels > 1 {
        match &s.layout {
            Ok(l) if l.mips.len() as u32 == levels => l.mips.iter().position(|m| m.tail.is_some()).unwrap_or(l.mips.len()) as u32,
            _ => return Err(metaclear::name::EXTENT_UNPROVEN),
        }
    } else {
        1
    };
    let size = dccextent::dcc_extent(t.width, t.height, s.layers, old::texel_bytes(s.format), t.sw_mode, w[6] & DCC_PIPE_ALIGNED != 0, levels, first_tail)?;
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

/// The resource's view type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    D2,
    D2Array,
    Cube,
    CubeArray,
    /// A volume (T# TYPE 10): one `VkImage` of `TYPE_3D`, one level, the T#'s depth in slices.
    D3,
}

/// A T# that passed every check, with the layout `detile.rs` gives it (or the refusal that makes it a hole).
#[derive(Clone, Debug)]
pub struct TextureSpec {
    pub t: Tsharp,
    pub format: vk::Format,
    pub dim: Dim,
    /// The resource's mip count and layer count (the image's).
    pub levels: u32,
    pub layers: u32,
    /// The volume's depth in slices (a `Dim::D3` T#), else 1.
    pub depth: u32,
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

/// The view interval of a decoded T#, from the same `guest_view_extent` the save tool used to choose the bytes it
/// saved. None (the whole slice is read, as before) when that function has no interval (3D, no layout, a level range
/// outside the resource) or when it disagrees with this layout: another slice size or layer count, or a view mip
/// whose bytes are not inside [lo, hi). A disagreement is never trusted either way.
pub fn view_fill(s: &TextureSpec) -> Option<ViewFill> {
    let layout = s.layout.as_ref().ok()?;
    let (slice, layers, lo, hi) = old::guest_view_extent(&s.t)?;
    if slice != layout.slice_size || layers != s.layers || hi > slice || lo >= hi {
        return None;
    }
    let (base, last) = (s.t.base_level, s.t.last_level);
    if last < base || last as usize >= layout.mips.len() {
        return None;
    }
    for m in &layout.mips[base as usize..=last as usize] {
        let (start, end) = if m.tail.is_some() { (0, 1u64 << layout.block_log2) } else { (m.offset, m.offset + ((m.pitch as u64 * m.padded_height as u64) << layout.elem_log2)) };
        if start < lo || end > hi {
            return None;
        }
    }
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
    if write && !reads {
        return None;
    }
    let unfilled = || (base..=hi.max(base)).filter(|&l| !((filled.0 <= l && l <= filled.1) || written(l)));
    unfilled().next().map(|_| if unfilled().any(&refused) { hole::READ_BEFORE_WRITE } else { name::TEXTURE_VIEW_UNFILLED })
}

/// [`levels_filled`] where a level outside the uploaded interval also counts when `written` says a command that ran
/// wrote it this frame (the write ledger's record).
pub fn levels_filled_or_written(filled: (u32, u32), base: u32, last: u32, written: impl Fn(u32) -> bool) -> bool {
    (base..=last).all(|l| (filled.0 <= l && l <= filled.1) || written(l))
}

/// The minimum LOD a sampled view of a T# carries, in 1/256 (the T# MIN_LOD field, unsigned 4.8 fixed point: RDNA2 ISA
/// Table 45 "min lod ... 4.8 (four uint bits, eight fraction bits)"). PAL writes it from the Vulkan view's own minimum LOD
/// (`gfx9Device.cpp` `BuildImageSrd`: `FloatToUFixed(viewInfo.minLod, 4, 8)` into `srd.gfx10.min_lod`), and Vulkan's
/// `VkImageViewMinLodCreateInfoEXT::minLod` is "the value to clamp the minimum LOD accessible by this VkImageView" during
/// level selection, gathers and integer texel operations, so the field and the extension are the same request. Every value
/// 0 to 4095 maps: 0 needs no extension; a nonzero value needs the device's `minLod` feature (`supported`), a sampled
/// (not storage) view, and (VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456) a value no larger than the index of the
/// view's last mip level, `view_levels - 1`. Anything else refuses by name.
pub fn view_min_lod(t: &Tsharp, view_levels: u32, write: bool, supported: bool) -> Result<u32, &'static str> {
    if t.min_lod == 0 {
        return Ok(0);
    }
    if write || !supported {
        return Err(name::TEXTURE_MIN_LOD);
    }
    if t.min_lod > view_levels.saturating_sub(1) * 256 {
        return Err(name::TEXTURE_MIN_LOD_RANGE);
    }
    Ok(t.min_lod)
}

fn component(sel: u16) -> Option<vk::ComponentSwizzle> {
    Some(match sel {
        0 => vk::ComponentSwizzle::ZERO,
        1 => vk::ComponentSwizzle::ONE,
        4 => vk::ComponentSwizzle::R,
        5 => vk::ComponentSwizzle::G,
        6 => vk::ComponentSwizzle::B,
        7 => vk::ComponentSwizzle::A,
        _ => return None,
    })
}

/// Whether the T#'s format makes a Vulkan view of an sRGB encoded format.
pub fn view_format_is_srgb(t: &[u32; 8]) -> bool {
    use vk::Format as F;
    matches!(
        old::vk_format(Tsharp::decode(t).format),
        Some(F::R8_SRGB | F::R8G8_SRGB | F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB | F::BC1_RGB_SRGB_BLOCK | F::BC1_RGBA_SRGB_BLOCK | F::BC2_SRGB_BLOCK | F::BC3_SRGB_BLOCK | F::BC7_SRGB_BLOCK)
    )
}

/// What a sample use tells the sampler decode (`rres_sampler::SampleUses`), for the compute lane, which names no `native_pass` module.
pub(in crate::gpu) type SampleUses = rres_sampler::SampleUses;

/// Bit 12 of the DST_SEL field of a border mapping (`border_map`): the view is an integer format, so its sampler object takes the INT
/// forms of the border colour. (A DST_SEL has 12 bits; the key word of a mapping, `bindless::border_word`, holds 16.)
pub const BORDER_INT: u16 = 0x1000;

/// Whether the T#'s format makes a Vulkan view of an integer format (UINT or SINT).
pub fn view_format_is_int(t: &[u32; 8]) -> bool {
    old::vk_format(Tsharp::decode(t).format).is_some_and(is_int)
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
/// A custom border (type 3) is never mapped here: `border_check` names it.
pub fn border_map(s: &[u32; 4], t: &[u32; 8]) -> Option<(u16, bool)> {
    const IDENTITY_DST_SEL: u16 = 0xfac;
    let ty = s[3] >> 30;
    let dst = (t[3] & 0xfff) as u16;
    let int = ty != 3 && uses_border(s) && view_format_is_int(t);
    let swizzle = ty == 1 && dst != IDENTITY_DST_SEL && !crate::gpu::vk::border_color_swizzle_from_image();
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

/// [`border_map`], or the named refusal `sampler_border_custom_mapped` for an S# whose border colour is the custom one (BORDER_COLOR_TYPE 3: the
/// colour comes from the border colour table the reader does not capture, TA_BC_BASE_ADDR) used with a view whose DST_SEL is not the identity
/// or whose format is an integer one: the view would remap or reclass a colour nothing here knows. (Every S# of type 3 is refused when its
/// sampler object is made, `rres_sampler_border_table`; this names it at the use, in graphics, compute and image tables alike.)
pub fn border_check(s: &[u32; 4], t: &[u32; 8]) -> Result<Option<(u16, bool)>, &'static str> {
    if s[3] >> 30 == 3 && ((t[3] & 0xfff) as u16 != 0xfac || view_format_is_int(t)) {
        return Err(name::SAMPLER_BORDER_CUSTOM_MAPPED);
    }
    Ok(border_map(s, t))
}

/// The view's component mapping from the T#'s DST_SEL (x, y, z, w in 3 bits each).
pub fn swizzle_of(dst_sel: u16) -> Option<vk::ComponentMapping> {
    Some(vk::ComponentMapping {
        r: component(dst_sel & 7)?,
        g: component((dst_sel >> 3) & 7)?,
        b: component((dst_sel >> 6) & 7)?,
        a: component((dst_sel >> 9) & 7)?,
    })
}

pub const IDENTITY: vk::ComponentMapping = vk::ComponentMapping { r: vk::ComponentSwizzle::IDENTITY, g: vk::ComponentSwizzle::IDENTITY, b: vk::ComponentSwizzle::IDENTITY, a: vk::ComponentSwizzle::IDENTITY };

/// The array layers a T#'s view names (first, count), as `texture_spec` derives them (a 2D or 3D view is layer 0 alone);
/// for the write ledger, which is by layer. The words are decoded the way `texture_spec` does and not checked.
pub fn texture_layers(words: &[u32; 8]) -> (u32, u32) {
    let t = Tsharp::decode(words);
    match t.ty {
        11 | 13 => (t.base_array, t.depth.max(1).saturating_sub(t.base_array).max(1)),
        _ => (0, 1),
    }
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
fn texture_spec_levels(words: &[u32; 8], lax: bool, all_levels: bool, storage: bool, uses: ImageUses) -> Result<TextureSpec, &'static str> {
    if !lax && unread_field(words).is_some() {
        return Err(name::TEXTURE_WORDS);
    }
    let t = Tsharp::decode(words);
    if t.base == 0 {
        return Err(name::TEXTURE_BASE);
    }
    let dim = match t.ty {
        9 => Dim::D2,
        13 => Dim::D2Array,
        11 if t.depth.saturating_sub(t.base_array) == 6 => Dim::Cube,
        11 if t.depth.saturating_sub(t.base_array) % 6 == 0 && t.depth > t.base_array => Dim::CubeArray,
        10 => Dim::D3,
        _ => return Err(name::TEXTURE_TYPE),
    };
    // A 2D T# the stage's code reads as a 2D array of slice 0 (`stagedecode::dim_agrees`): the one-layer 2D-array view of its
    // layer, sampled or stored through (a storage view of a 2D image is a 2D-array view of layerCount 1 as well: Vulkan, "Image View
    // Type" table, a 2D-array view of a 2D image). A T# two bindings read in both forms is one view of one type, so it is refused.
    let array_view = dim == Dim::D2 && uses.array_form;
    if dim == Dim::D2 && uses.array_form && uses.plain_form {
        return Err(name::IMAGE_VIEW_FORMS_DIFFER);
    }
    if dim == Dim::D3 {
        // The same refusals as `texture_3d_bytes`: the 64 KiB S mode (9) and one level. (The T#'s SRV or UAV bit, w5 bit 0,
        // is an unread bit here, so only a shader resource view reaches this point, where the ISA says "base_array ignored".)
        if t.sw_mode != 9 {
            return Err(name::TEXTURE_3D_MODE);
        }
        if (if t.max_mip > 0 { t.max_mip + 1 } else { t.last_level + 1 }) != 1 || t.base_level != 0 {
            return Err(name::TEXTURE_3D_MIPS);
        }
    }
    let format = old::vk_format(t.format).filter(|f| old::texel_bytes(*f) != 0).ok_or(name::TEXTURE_FORMAT)?;
    if dim == Dim::D3 && super::detile::format_elem(t.format).is_ok_and(|(_, block)| block) {
        return Err(name::TEXTURE_3D_MIPS);
    }
    let swizzle = swizzle_of(t.dst_sel).ok_or(name::TEXTURE_DST_SEL)?;
    // The resource's mip count (T# MAX_MIP) when it is set, else the view's last level.
    let longest = t.width.max(t.height);
    let levels = if all_levels { 32 - longest.leading_zeros() } else if t.max_mip > 0 { t.max_mip + 1 } else { (t.last_level + 1).max(1) };
    // A storage view reads BASE_LEVEL only (`texture_spec_view`): its LAST_LEVEL is not checked and the view is that level.
    let mut t = t;
    if storage && !all_levels {
        if t.base_level >= levels || levels > 32 - longest.leading_zeros() {
            return Err(name::TEXTURE_MIPS);
        }
        t.last_level = t.base_level;
    } else if !all_levels && (t.last_level < t.base_level || t.last_level >= levels || levels > 32 - longest.leading_zeros()) {
        return Err(name::TEXTURE_MIPS);
    }
    let layers = match dim {
        Dim::D2 | Dim::D3 => 1,
        _ => t.depth.max(1),
    };
    let (base_layer, view_layers) = match dim {
        Dim::D2 | Dim::D3 => (0, 1),
        _ => (t.base_array, layers.saturating_sub(t.base_array).max(1)),
    };
    let dim = if array_view { Dim::D2Array } else { dim };
    let depth = if dim == Dim::D3 { t.depth } else { 1 };
    let desc = SurfaceDesc { sw_mode: t.sw_mode, format: t.format, width: t.width, height: t.height, levels, slices: if dim == Dim::D3 { depth } else { layers }, linear_pitch: None };
    let layout = if dim == Dim::D3 { NativeLayout::for_game_3d(&desc) } else { NativeLayout::for_game(&desc) };
    Ok(TextureSpec { t, format, dim, levels, layers, depth, base_level: t.base_level, view_levels: t.last_level.saturating_sub(t.base_level) + 1, base_layer, view_layers, swizzle, layout, dcc: words[6] & DCC_ENABLE != 0, desc })
}

// ---------------------------------------------------------------------------------------------
// Targets from registers (pure)
// ---------------------------------------------------------------------------------------------

fn ctx_reg(regs: &Regs, addr: u32) -> u32 {
    regs.ctx.get(((addr - 0x28000) / 4) as usize).copied().unwrap_or(0)
}

/// A gfx10 T# format code of the element size (`bytes`), for the layout: only the element size matters to
/// `detile.rs` for an uncompressed surface.
fn layout_format(bytes: u32) -> u16 {
    match bytes {
        1 => 1,
        2 => 14,
        4 => 56,
        8 => 64,
        _ => 77,
    }
}

/// What the CB or DB registers say about a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetSpec {
    pub base: u64,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    /// The image's layers: what the registers of this target (and of the other slots on the same base) need.
    pub layers: u32,
    /// The view's first layer and layer count.
    pub slice: u32,
    pub slice_count: u32,
    pub sw_mode: u32,
    /// DCC (colour) or HTILE (depth) is on: the frame-start contents are metadata native does not use.
    pub compressed: bool,
    /// Depth only: the stencil plane is bound.
    pub stencil: bool,
    /// Depth only: the guest base of the stencil plane (DB_STENCIL_READ_BASE) when it is bound, else 0.
    pub stencil_base: u64,
    /// Depth only: HTILE is on and DB_STENCIL_INFO.TILE_STENCIL_DISABLE is 0, so the HTILE tiles carry stencil and the
    /// plane's memory alone is not the stencil's contents.
    pub stencil_tiled: bool,
    /// Depth only: the swizzle mode of the stencil plane (DB_STENCIL_INFO bits 8:4, its own field), 0 without a stencil plane.
    pub stencil_sw_mode: u32,
}

/// The slice range a CB or DB view register names: (first, last).
pub(super) fn view_slices(view: u32) -> (u32, u32) {
    ((view & 0x7FF) | (((view >> 11) & 3) << 11), ((view >> 13) & 0x7FF) | (((view >> 30) & 3) << 11))
}

/// Colour target `slot` from CB_COLORn_*: a named refusal, or the spec. A 2D surface with a view of its first mip
/// (a 3D surface or another mip is [`name::TARGET_VIEW`]). The image has the layers the slots on this base name.
pub fn color_target_spec(regs: &Regs, slot: u32) -> Result<TargetSpec, &'static str> {
    if slot >= 8 {
        return Err(name::TARGET_UNBOUND);
    }
    let one = |slot: u32| -> Option<(u64, u32, u32, u32, u32)> {
        let r = |o: u32| ctx_reg(regs, 0x28C60 + 0x3C * slot + o);
        let info = r(0x10);
        if (info >> 2) & 0x1F == 0 {
            return None;
        }
        let base = ((r(0) as u64) << 8) | ((ctx_reg(regs, 0x28E40 + 4 * slot) as u64 & 0xFF) << 40);
        let (first, last) = view_slices(r(0xC));
        Some((base, info, first, last, (ctx_reg(regs, 0x28EE0 + 4 * slot) & 0x1FFF) + 1))
    };
    let (base, info, first, last, a3_layers) = one(slot).ok_or(name::TARGET_UNBOUND)?;
    // CB_COLORn_INFO bits 1:0 are ENDIAN (Linux gc_10_3_0_sh_mask.h `CB_COLOR0_INFO__ENDIAN_MASK` 0x3): a swapped colour
    // is not a Vulkan format, so any value but 0 is refused before the format is looked up.
    if info & 3 != 0 {
        return Err(name::TARGET_ENDIAN);
    }
    // NUMBER_TYPE 6 (SRGB) with the 8 or 8_8 formats (CB format 1, 3): the old core's table maps them, nothing proves them.
    if (info >> 8) & 7 == 6 && matches!((info >> 2) & 0x1F, 1 | 3) {
        return Err(name::TARGET_FORMAT);
    }
    let format = old::cb_format((info >> 2) & 0x1F, (info >> 8) & 7, (info >> 11) & 3).ok_or(name::TARGET_FORMAT)?;
    let r = |o: u32| ctx_reg(regs, 0x28C60 + 0x3C * slot + o);
    let a2 = ctx_reg(regs, 0x28EC0 + 4 * slot);
    let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
    let (levels, ty3d, mip) = ((a2 >> 28) + 1, (a3 >> 24) & 3 == 2, (r(0xC) >> 26) & 0xF);
    if ty3d || levels != 1 || mip != 0 || last < first {
        return Err(name::TARGET_VIEW);
    }
    // The image must hold every slice any slot on this base views.
    let layers = (0..8).filter_map(one).filter(|o| o.0 == base).map(|o| (o.3 + 1).max(o.4)).max().unwrap_or(1).max(last + 1).max(a3_layers);
    Ok(TargetSpec { base, format, width: ((a2 >> 14) & 0x3FFF) + 1, height: (a2 & 0x3FFF) + 1, layers, slice: first, slice_count: last - first + 1, sw_mode: (a3 >> 14) & 0x1F, compressed: info & (1 << 28) != 0, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0 })
}

/// The depth (and stencil) target from DB_*: D16, D32, or D32 with the stencil plane.
pub fn depth_target_spec(regs: &Regs) -> Result<TargetSpec, &'static str> {
    let zinfo = ctx_reg(regs, 0x28040);
    let sinfo = ctx_reg(regs, 0x28044);
    let format = match (zinfo & 3, sinfo & 1) {
        (0, 0) => return Err(name::TARGET_UNBOUND),
        (1, 0) => vk::Format::D16_UNORM,
        (3, 0) => vk::Format::D32_SFLOAT,
        // DB_Z_INFO FORMAT is bits 1:0 (`DB_Z_INFO__FORMAT_MASK` 0x3, Linux gc_10_3_0_sh_mask.h); Z_32_FLOAT is 3 (Mesa
        // gfx103.json ZFormat). Another Z format with a stencil plane has no proven Vulkan format.
        (3, 1) => vk::Format::D32_SFLOAT_S8_UINT,
        (_, 1) => return Err(name::TARGET_ZS_FORMAT),
        _ => return Err(name::TARGET_FORMAT),
    };
    let stencil_base = ((ctx_reg(regs, 0x2804C) as u64) << 8) | ((ctx_reg(regs, 0x2806C) as u64 & 0xFF) << 40);
    let base = if zinfo & 3 != 0 { ((ctx_reg(regs, 0x28048) as u64) << 8) | ((ctx_reg(regs, 0x28068) as u64 & 0xFF) << 40) } else { stencil_base };
    let size = ctx_reg(regs, 0x2801C);
    let view = ctx_reg(regs, 0x28008);
    let (slice, slice_max) = view_slices(view);
    let (levels, mip) = (((zinfo >> 16) & 0xF) + 1, (view >> 26) & 0xF);
    if slice_max < slice || mip != 0 || levels != 1 {
        return Err(name::TARGET_VIEW);
    }
    Ok(TargetSpec {
        base,
        format,
        width: (size & 0x3FFF) + 1,
        height: ((size >> 16) & 0x3FFF) + 1,
        layers: slice_max + 1,
        slice,
        slice_count: slice_max - slice + 1,
        // DB_Z_INFO bits 8:4: the swizzle mode (gfx10 layout).
        sw_mode: (zinfo >> 4) & 0x1F,
        compressed: zinfo & (1 << 29) != 0,
        stencil: sinfo & 1 != 0,
        stencil_base: if sinfo & 1 != 0 { stencil_base } else { 0 },
        // DB_STENCIL_INFO bit 29, TILE_STENCIL_DISABLE (the bit `htile_bind` reads).
        stencil_tiled: zinfo & (1 << 29) != 0 && sinfo & (1 << 29) == 0,
        // DB_STENCIL_INFO bits 8:4: the stencil plane's own swizzle mode (Mesa gfx103.json DB_STENCIL_INFO.SW_MODE).
        stencil_sw_mode: if sinfo & 1 != 0 { (sinfo >> 4) & 0x1F } else { 0 },
    })
}

/// What the registers of a target say about its metadata (DCC or HTILE): where it is, how big it is, and what a clear of
/// it asks for (`metaclear.rs`).
struct MetaBind {
    /// The metadata's guest base and byte size (or why the size is not proven).
    base: u64,
    size: Result<u64, &'static str>,
    /// The PIPE_ALIGNED bit the size rule was asked with (for the frame's text when it refuses).
    pipe_aligned: bool,
    kind: MetaKind,
}

impl MetaBind {
    /// The metadata bytes a write through the target can change: the metadata's own extent, or from its base on as far as any
    /// fill goes when its size is not proven. One rule for a target that binds (`meta_clear`) and one that was only noted from
    /// its registers (`ImageStore::unrun_target_write`).
    fn void_range(&self) -> (u64, u64) {
        (self.base, self.size.map_or(u64::MAX, |size| self.base.saturating_add(size)))
    }
}

enum MetaKind {
    Dcc {
        comp_swap: u32,
        /// CB_COLORn_CLEAR_WORD0/1.
        words: [u32; 2],
        /// Another colour slot of the same draw sits on the same DCC base with another image.
        shared: bool,
    },
    Htile {
        /// DB_DEPTH_CLEAR (an f32's bits) and DB_STENCIL_CLEAR.
        depth_bits: u32,
        stencil_clear: u32,
        /// DB_STENCIL_INFO.TILE_STENCIL_DISABLE.
        tile_stencil_disabled: bool,
    },
}

/// Colour slot `slot`'s DCC base (CB_COLORn_DCC_BASE and its high bits, Mesa gfx103.json).
fn color_dcc_base(regs: &Regs, slot: u32) -> u64 {
    ((ctx_reg(regs, 0x28C94 + 0x3C * slot) as u64) << 8) | ((ctx_reg(regs, 0x28EA0 + 4 * slot) as u64 & 0xFF) << 40)
}

/// The HTILE base (DB_HTILE_DATA_BASE and its high bits, Mesa gfx103.json).
fn htile_base(regs: &Regs) -> u64 {
    ((ctx_reg(regs, 0x28014) as u64) << 8) | ((ctx_reg(regs, 0x28078) as u64 & 0xFF) << 40)
}

/// The DCC metadata range a draw's write through colour slot `slot` can change, None when the slot binds no target or its
/// target has no DCC (CB_COLORn_INFO FORMAT 0 is no target; COMPRESSION, bit 28, is the DCC). The same range a target
/// that binds voids (`MetaBind::void_range`); a target whose spec the registers do not prove (`color_target_spec` refuses)
/// cannot give its metadata size, so the range runs from its DCC base on as far as any fill goes. Cost: a few register
/// reads, only when a fill is pending.
pub fn color_meta_write_void(regs: &Regs, slot: u32) -> Option<(u64, u64)> {
    let info = ctx_reg(regs, 0x28C70 + 0x3C * slot);
    if (info >> 2) & 0x1F == 0 || info & (1 << 28) == 0 {
        return None;
    }
    Some(match color_target_spec(regs, slot) {
        Ok(t) => dcc_bind(regs, slot, &t).void_range(),
        Err(_) => (color_dcc_base(regs, slot), u64::MAX),
    })
}

/// The HTILE range a draw's write through the depth and stencil target can change, None when the target has no HTILE
/// (DB_Z_INFO TILE_SURFACE_ENABLE, bit 29). As `color_meta_write_void`, a target whose spec the registers do not prove voids
/// from its HTILE base on.
pub fn depth_meta_write_void(regs: &Regs) -> Option<(u64, u64)> {
    if ctx_reg(regs, 0x28040) & (1 << 29) == 0 {
        return None;
    }
    Some(match depth_target_spec(regs) {
        Ok(t) => htile_bind(regs, &t).void_range(),
        Err(_) => (htile_base(regs), u64::MAX),
    })
}

/// Colour slot `slot`'s DCC (CB_COLORn_DCC_BASE and its high bits, CB_COLORn_ATTRIB3's DCC_PIPE_ALIGNED, META_LINEAR and
/// RESOURCE_TYPE; Mesa gfx103.json).
fn dcc_bind(regs: &Regs, slot: u32, t: &TargetSpec) -> MetaBind {
    let dcc_base = |s: u32| color_dcc_base(regs, s);
    let base = dcc_base(slot);
    let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
    let info = ctx_reg(regs, 0x28C70 + 0x3C * slot);
    let bytes = old::texel_bytes(t.format).min(16);
    let pipe_aligned = a3 & (1 << 30) != 0;
    let size = metaclear::dcc_size(t.width, t.height, t.layers, bytes, t.sw_mode, pipe_aligned, (a3 >> 24) & 3, a3 & (1 << 13) != 0);
    let image_base = |s: u32| ((ctx_reg(regs, 0x28C60 + 0x3C * s) as u64) << 8) | ((ctx_reg(regs, 0x28E40 + 4 * s) as u64 & 0xFF) << 40);
    let shared = (0..8).filter(|&o| o != slot).any(|o| {
        let oi = ctx_reg(regs, 0x28C70 + 0x3C * o);
        (oi >> 2) & 0x1F != 0 && oi & (1 << 28) != 0 && dcc_base(o) == base && image_base(o) != t.base
    });
    let words = [ctx_reg(regs, 0x28C8C + 0x3C * slot), ctx_reg(regs, 0x28C90 + 0x3C * slot)];
    MetaBind { base, size, pipe_aligned, kind: MetaKind::Dcc { comp_swap: (info >> 11) & 3, words, shared } }
}

/// The depth target's HTILE (DB_HTILE_DATA_BASE and its high bits, DB_HTILE_SURFACE.PIPE_ALIGNED, DB_DEPTH_CLEAR,
/// DB_STENCIL_CLEAR, DB_STENCIL_INFO.TILE_STENCIL_DISABLE; Mesa gfx103.json).
fn htile_bind(regs: &Regs, t: &TargetSpec) -> MetaBind {
    let base = htile_base(regs);
    // DB_HTILE_SURFACE (0x28ABC) bit 18, PIPE_ALIGNED.
    let pipe_aligned = ctx_reg(regs, 0x28ABC) & (1 << 18) != 0;
    let size = metaclear::htile_size(t.width, t.height, t.layers, t.sw_mode, pipe_aligned);
    MetaBind {
        base,
        size,
        pipe_aligned,
        kind: MetaKind::Htile { depth_bits: ctx_reg(regs, 0x2802C), stencil_clear: ctx_reg(regs, 0x28028), tile_stencil_disabled: ctx_reg(regs, 0x28044) & (1 << 29) != 0 },
    }
}

/// The surface description a target's layout is made from (the one `NativeImages::target` uses).
fn target_desc(t: &TargetSpec, depth: bool) -> SurfaceDesc {
    let bytes = old::texel_bytes(t.format).min(if depth { 4 } else { 16 });
    SurfaceDesc { sw_mode: t.sw_mode, format: layout_format(bytes), width: t.width, height: t.height, levels: 1, slices: t.layers, linear_pitch: None }
}

/// The bytes a surface's array slices cover: `slices` times the size of the padded mip chain. The slice XOR
/// permutes addresses inside the selected block and leaves the extent unchanged. An unknown layout names its refusal.
pub fn extent_bytes(desc: &SurfaceDesc) -> Result<u64, &'static str> {
    let one = SurfaceDesc { slices: 1, ..*desc };
    let layout = NativeLayout::for_game(&one).map_err(|r| r.name())?;
    layout.slice_size.checked_mul(u64::from(desc.slices.max(1))).ok_or("extent_overflow")
}

/// The bytes of one array slice of a surface whose layout refused as `detile_slice_xor_unmodeled`, and only then. The
/// fallback accepts the extent of a proven one-slice layout of the same description. Other refusals leave the extent unknown.
fn slice_extent(layout: &Result<NativeLayout, Refusal>, desc: &SurfaceDesc) -> Option<u64> {
    match layout {
        Err(Refusal::SliceXorUnmodeled) => NativeLayout::for_game(&SurfaceDesc { slices: 1, ..*desc }).ok().map(|l| l.slice_size),
        _ => None,
    }
}

/// The guest memory a target covers, or the name of why its extent is not known.
pub fn target_bytes(t: &TargetSpec, depth: bool) -> Result<super::compute::GuestRange, &'static str> {
    Ok(super::compute::GuestRange { base: t.base, len: extent_bytes(&target_desc(t, depth))? })
}

/// The guest memory of a depth target's stencil plane (one byte a texel, DB_STENCIL_INFO's own swizzle mode, bits 8:4
/// like DB_Z_INFO's), or why its extent is not known.
pub fn stencil_bytes(t: &TargetSpec, sinfo: u32, base: u64) -> Result<super::compute::GuestRange, &'static str> {
    let desc = SurfaceDesc { sw_mode: (sinfo >> 4) & 0x1F, format: layout_format(1), width: t.width, height: t.height, levels: 1, slices: t.layers, linear_pitch: None };
    Ok(super::compute::GuestRange { base, len: extent_bytes(&desc)? })
}

/// The guest memory a T# covers (every slice of its mip chain), or the name of why its extent is not known (the T#
/// or its layout is not modelled). The decode is the lax one: it only needs the geometry fields.
pub fn texture_bytes(words: &[u32; 8]) -> Result<super::compute::GuestRange, &'static str> {
    if Tsharp::decode(words).ty == 10 {
        return texture_3d_bytes(words);
    }
    let s = texture_spec_with(words, true, ImageUses::default())?;
    Ok(super::compute::GuestRange { base: s.t.base, len: extent_bytes(&s.desc)? })
}

/// The memory a shader store through this T# may write, for a command that was not recorded: [`texture_bytes`], and
/// where the T#'s mip range is not mapped (`texture_mip_range_unmapped`: the view's levels reach past the resource's
/// count as the T# names it) the memory of the whole chain the T#'s size allows. Every level of a resource lies in it,
/// whatever the range means, so it only ever bounds more than the exact extent would; a layout that cannot size that
/// chain refuses by its own name as before.
pub fn texture_write_bytes(words: &[u32; 8]) -> Result<super::compute::GuestRange, &'static str> {
    match texture_bytes(words) {
        Err(name::TEXTURE_MIPS) => {
            let s = texture_spec_levels(words, true, true, false, ImageUses::default())?;
            Ok(super::compute::GuestRange { base: s.t.base, len: extent_bytes(&s.desc)? })
        }
        other => other,
    }
}

/// A 3D volume's memory (single level, thick standard swizzle), from AMD's address library
/// (`Lib::ComputeThickBlockDimension`, `Gfx10Lib::ComputeSurfaceInfoMacroTiled`): the block is `Block1K_3d[element]`
/// grown evenly over width, height and depth (the odd bit to depth first, then height); the pitch and height round up
/// to the block, the depth to the block's slices, and the surface is pitch x height x slices elements. Any other mode,
/// more than one level, or an element that is not 1 to 16 plain bytes is refused by name.
fn texture_3d_bytes(words: &[u32; 8]) -> Result<super::compute::GuestRange, &'static str> {
    let t = Tsharp::decode(words);
    if t.base == 0 {
        return Err(name::TEXTURE_BASE);
    }
    // 64 KiB S (9): the thick standard mode of the 64 KiB block (the one the game's volumes are in); the 4 KiB, the
    // transposed and the XOR variants have the same sizing rule but are not covered here.
    let block_log2 = match t.sw_mode {
        9 => 16,
        _ => return Err(name::TEXTURE_3D_MODE),
    };
    // One level: the same rule the 2D decode reads the level count by (T# MAX_MIP, else the last level).
    let levels = if t.max_mip > 0 { t.max_mip + 1 } else { t.last_level + 1 };
    if levels != 1 || t.base_level != 0 {
        return Err(name::TEXTURE_3D_MIPS);
    }
    let (elem_log2, block) = super::detile::format_elem(t.format).map_err(|r| r.name())?;
    if block {
        return Err(name::TEXTURE_3D_MIPS);
    }
    const BLOCK_1K_3D: [(u32, u32, u32); 5] = [(16, 8, 8), (8, 8, 8), (8, 8, 4), (8, 4, 4), (4, 4, 4)];
    let (w0, h0, d0) = BLOCK_1K_3D[elem_log2 as usize];
    let in_1k = block_log2 - 10;
    let (avg, rest) = (in_1k / 3, in_1k % 3);
    let (bw, bh, bd) = (w0 << avg, h0 << (avg + rest / 2), d0 << (avg + u32::from(rest != 0)));
    let (pitch, height, slices) = (u64::from(t.width.next_multiple_of(bw)), u64::from(t.height.next_multiple_of(bh)), u64::from(t.depth.next_multiple_of(bd)));
    let len = pitch.checked_mul(height).and_then(|v| v.checked_mul(slices)).and_then(|v| v.checked_mul(1 << elem_log2)).ok_or("extent_overflow")?;
    Ok(super::compute::GuestRange { base: t.base, len })
}

// ---------------------------------------------------------------------------------------------
// Upload planning (pure)
// ---------------------------------------------------------------------------------------------

/// One buffer to image copy of an upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub mip: u32,
    pub layer: u32,
    pub buffer_offset: u64,
    /// The mip's size in texels.
    pub width: u32,
    pub height: u32,
    /// Slices the copy covers: 1, except one region of a whole volume mip (slices z-major, tightly packed).
    pub depth: u32,
}

/// Alignment of each copy's start in the staging buffer (a multiple of every texel and block size, and of 4).
const STAGE_ALIGN: usize = 16;

/// Detiles array slice `layer` of the resource (`slice` holds its whole mip chain, tiled) into `staging` at its
/// end: one packed region per mip, in mip order.
pub fn detile_slice(layout: &NativeLayout, slice: &[u8], layer: u32, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    detile_slice_levels(layout, slice, layer, 0..layout.mips.len(), staging, regions)
}

/// [`detile_slice`] for the mips in `mips` only (a view's levels): the bytes of the other mips are never read.
pub fn detile_slice_levels(layout: &NativeLayout, slice: &[u8], layer: u32, mips: std::ops::Range<usize>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for mip in mips {
        let m = &layout.mips[mip];
        let at = staging.len().next_multiple_of(STAGE_ALIGN);
        staging.resize(at, 0);
        let bytes = m.width as usize * m.height as usize * (1usize << layout.elem_log2);
        staging.resize(at + bytes, 0);
        layout.detile_mip_of_slice_into(slice, mip, layer, &mut staging[at..at + bytes]);
        regions.push(Region { mip: mip as u32, layer, buffer_offset: at as u64, width: m.texel_w, height: m.texel_h, depth: 1 });
    }
}

/// The hole pattern as compressed-format bytes (`levels` mips of each of `layers`), as one region per (mip, layer).
pub fn compressed_hole(width: u32, height: u32, levels: u32, layers: impl IntoIterator<Item = u32>, block_bytes: u32, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for layer in layers {
        compressed_hole_mips(width, height, 0..levels, layer, block_bytes, staging, regions);
    }
}

/// The hole pattern for the mips in `mips` of one layer.
pub fn compressed_hole_mips(width: u32, height: u32, mips: impl IntoIterator<Item = u32>, layer: u32, block_bytes: u32, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for mip in mips {
        let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
        let at = staging.len().next_multiple_of(STAGE_ALIGN);
        staging.resize(at + w.div_ceil(4) as usize * h.div_ceil(4) as usize * block_bytes as usize, 0xFF);
        regions.push(Region { mip, layer, buffer_offset: at as u64, width: w, height: h, depth: 1 });
    }
}

/// The save hole kind a GPU-written texture's base carries; the save tool reads such an image back when it can (`gimg-<i>.bin`).
const GPU_IMAGE_HOLE: &str = "gpu_image_contents";

/// Whether the saved texels are the contents of a native image of this spec: native's own format, size and layer count, the
/// texel size that format has, and levels that reach `last_level` (the last level the view reads). Nothing is converted.
/// `depth` is the slice count of a 3D plan (1 for 2D, arrays and cubes): a 3D image fits only a 3D save of that depth, one
/// layer and one level, and a 2D plan never takes a 3D save. A plan of fewer array layers than the save holds takes the first
/// layers of it (every layer of an array has the same size, so layer `l` is the same memory whatever the layer count: the old
/// core made one array image and a bind names a prefix of it).
pub fn saved_texels_fit(t: &SavedTexels, format: vk::Format, width: u32, height: u32, layers: u32, depth: u32, last_level: u32) -> bool {
    let bytes = old::texel_bytes(format);
    // (A volume of several levels: each level halves the slice count, and the texels of a level are its slices one after another.)
    let shape = depth == t.depth.max(1) && (depth <= 1 || layers == 1);
    bytes != 0 && !old::is_depth(format) && shape && t.vkformat == format.as_raw() && (t.width, t.height) == (width, height) && (t.layers == layers || (depth <= 1 && t.layers > layers)) && t.levels > last_level && t.texel_bytes() == Some(bytes)
}

/// Copies the levels `mips` of every layer of saved texels into the staging buffer and the copy list (level `mip` of layer
/// `layer` is one region; each region starts aligned). The caller checked `saved_texels_fit`.
pub fn upload_saved(t: &SavedTexels, mips: std::ops::RangeInclusive<u32>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    upload_saved_layers(t, mips, 0..t.layers, staging, regions)
}

/// [`upload_saved`] for the layers `layers` of the saved image only (a plan of fewer layers than the save holds, or one whose
/// first layers are copied from an older image).
pub fn upload_saved_layers(t: &SavedTexels, mips: std::ops::RangeInclusive<u32>, layers: std::ops::Range<u32>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for layer in layers.start..layers.end.min(t.layers) {
        for mip in mips.clone() {
            let Some((off, w, h)) = t.region(mip, layer) else { continue };
            let depth = super::savefmt::level_extent3(t.width, t.height, mip, t.depth).2;
            // (A block-compressed record's level is `ceil(w/4) x ceil(h/4)` blocks of the format's own size: `level_len`; its region
            // extent is the level's size in texels, which at the edge of the subresource need not be a whole number of blocks.)
            let Some(bytes) = t.level_len(mip).map(|n| n as usize) else { continue };
            let at = staging.len().next_multiple_of(STAGE_ALIGN);
            staging.resize(at, 0);
            staging.extend_from_slice(&t.data[off as usize..off as usize + bytes]);
            regions.push(Region { mip, layer, buffer_offset: at as u64, width: w, height: h, depth });
        }
    }
}

/// Whether the saved texels are the 4x4 blocks of a block-compressed native image of this spec, held by the old core as the
/// uncompressed format of the same texel size: a block of BC1 and BC4 is 64 bits and one of BC2, BC3, BC5, BC6H and BC7 is 128, and
/// those formats are in the same format compatibility class as `R16G16B16A16_UINT` and `R32G32_UINT` (64 bits) and
/// `R32G32B32A32_UINT` (128 bits) (Vulkan spec, "Format Compatibility Classes", the table of compatible formats; "Size-compatible
/// block-compressed and uncompressed formats": a texel of the uncompressed image is one block, so its extent is the block extent).
/// `vkCmdCopyBufferToImage` reads the buffer as the blocks the image's format has, tightly packed. The saved image holds one
/// texel a block at every level: level `m` of the native image is `ceil(max(1, w >> m) / 4)` by `ceil(max(1, h >> m) / 4)` blocks.
/// Nothing is converted: the bytes are the blocks. `last_level` is the last level the view reads.
pub fn saved_block_fits(t: &SavedTexels, format: vk::Format, width: u32, height: u32, layers: u32, last_level: u32) -> bool {
    let bb = old::texel_bytes(format);
    let same_class = matches!(t.vkformat, v if (v == vk::Format::R32G32B32A32_UINT.as_raw() && bb == 16) || ((v == vk::Format::R32G32_UINT.as_raw() || v == vk::Format::R16G16B16A16_UINT.as_raw()) && bb == 8));
    is_compressed(format)
        && same_class
        && t.depth.max(1) == 1
        && t.layers == layers
        && t.levels > last_level
        && t.texel_bytes() == Some(bb)
        && (0..=last_level).all(|m| {
            let (w, h) = ((width >> m).max(1), (height >> m).max(1));
            super::savefmt::level_extent(t.width, t.height, m) == (w.div_ceil(4), h.div_ceil(4))
        })
}

/// Copies the levels `mips` of every layer of saved blocks (`saved_block_fits`) into the staging buffer and the copy list: each
/// region is the level's texel extent in the native image and the saved level's bytes (its blocks) in the buffer.
pub fn upload_saved_blocks(t: &SavedTexels, width: u32, height: u32, mips: std::ops::RangeInclusive<u32>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for layer in 0..t.layers {
        for mip in mips.clone() {
            let Some((off, bw, bh)) = t.region(mip, layer) else { continue };
            let bytes = bw as usize * bh as usize * t.texel_bytes().unwrap_or(0) as usize;
            let at = staging.len().next_multiple_of(STAGE_ALIGN);
            staging.resize(at, 0);
            staging.extend_from_slice(&t.data[off as usize..off as usize + bytes]);
            regions.push(Region { mip, layer, buffer_offset: at as u64, width: (width >> mip).max(1), height: (height >> mip).max(1), depth: 1 });
        }
    }
}

/// The saved texels a new image of this spec is made from: the texels the save tool read back from the old core's image at
/// `base` when they are this image's spec with every one of its `levels` (`saved_texels_fit` with the last level: nothing
/// converted). A texture takes them when the save names `gpu_image_contents` at its base. A colour target takes them only
/// when it has DCC (`color_dcc`; its DCC bytes are never decoded: the native image is plain and holds the saved values)
/// and the save names `gpu_image_contents` or `target_contents` at its base.
#[allow(clippy::too_many_arguments)]
fn saved_whole<'a>(arena: &'a dyn Arena, made: Made, color_dcc: bool, base: u64, format: vk::Format, width: u32, height: u32, layers: u32, depth: u32, levels: u32) -> Option<&'a SavedTexels> {
    let kind_ok = match (made, arena.save_hole_at(base)) {
        (Made::Texture, k) => saved_kind_ok(k, &["target_contents"]),
        (Made::Color, k) => color_dcc && saved_kind_ok(k, &["target_contents"]),
        _ => false,
    };
    if !kind_ok {
        return None;
    }
    arena.gpu_image_where(base, &|t| saved_texels_fit(t, format, width, height, layers, depth, levels.saturating_sub(1)))
}

/// Whether the save hole kind at a surface's base (None: no hole) leaves the saved GPU texels at that base as the surface's
/// frame-start contents: no hole at all (the save tool read the old core's image back and names nothing missing there, as a
/// save with one `gimg` list per frame does), the save's own `gpu_image_contents`, or one of the `also` kinds that name the
/// same GPU-written contents for this kind of surface (`target_contents`, `target_depth`). A base the frame both binds as a colour
/// target and reads as a texture carries two names (`target_contents` for the bind, `gpu_image_contents` for the read): the save
/// lists them in the order its walk met them, and either one names the one image the old core's record is of, so a texture takes
/// `target_contents` as well and the first listed does not decide. Any other kind is a real hole in
/// the bytes (`texture_unmapped`, `cpu_rewrote_between_reads`, ...) and the texels are not taken over it.
fn saved_kind_ok(kind: Option<&str>, also: &[&str]) -> bool {
    kind.is_none_or(|k| k == GPU_IMAGE_HOLE || also.contains(&k))
}

/// Whether the save names the memory at a texture's base as the contents of a GPU image (`gpu_image_contents`, or
/// `target_contents` for a render target the GPU wrote): the guest bytes there are not what the game's GPU made (the old core
/// renders into its own images and never into guest memory), so whether those bytes would have been DCC compressed is moot: the
/// frame-start contents are the GPU image's, which the save holds as texels (`gpu_image`) or names as the hole it lists
/// (`hole_name_of_save_kind`, `read_before_write`). `texture_dcc` names bytes of memory that are the game's own and carry DCC
/// compression that native does not decode; it is not a second name for the same missing GPU contents.
fn gpu_produced(kind: Option<&str>) -> bool {
    matches!(kind, Some(GPU_IMAGE_HOLE | "target_contents"))
}

/// The save hole kinds at a depth target's base that name its frame-start depth as GPU contents the save could not hold
/// (`save.rs`: `target_depth` for the bound depth target, `gpu_image_contents` for the image the old core holds there).
fn depth_hole_kind(kind: Option<&str>) -> bool {
    matches!(kind, Some(GPU_IMAGE_HOLE | "target_depth"))
}

/// Whether the saved texels are the depth plane of a native depth image of `format`, `width` x `height` and `layers`
/// layers: the old core reads a depth surface as the colour format of its family (R32 float for D32 and D32 with stencil,
/// R16 unorm for D16: `Images::depth_family`), one level, one slice, same extent and layer count, tightly packed at that
/// format's texel size. The texels are the values of the depth plane; HTILE is never decoded (the old core's image is
/// plain). Vulkan `vkCmdCopyBufferToImage` on the depth aspect of D32_SFLOAT (also in D32_SFLOAT_S8_UINT) reads 4 bytes
/// a texel as a float and on D16_UNORM 2 bytes as a unorm, so nothing is converted. Anything else is not taken.
pub fn saved_depth_fits(t: &SavedTexels, format: vk::Format, width: u32, height: u32, layers: u32) -> bool {
    let (class, bytes) = match t.vkformat {
        v if v == vk::Format::R32_SFLOAT.as_raw() => (vk::Format::R32_SFLOAT, 4),
        v if v == vk::Format::R16_UNORM.as_raw() => (vk::Format::R16_UNORM, 2),
        _ => return false,
    };
    old::Images::depth_family(class).contains(&format) && t.depth.max(1) == 1 && t.levels >= 1 && (t.width, t.height) == (width, height) && t.layers >= layers && t.texel_bytes() == Some(bytes)
}

/// The saved texels a new depth image is made from (see [`saved_depth_fits`]): the save names the depth contents GPU
/// contents at the target's base and the save tool read the old core's image back at that base.
fn saved_depth<'a>(arena: &'a dyn Arena, base: u64, format: vk::Format, width: u32, height: u32, layers: u32) -> Option<&'a SavedTexels> {
    if !saved_kind_ok(arena.save_hole_at(base), &["target_depth"]) {
        return None;
    }
    arena.gpu_image_where(base, &|t| saved_depth_fits(t, format, width, height, layers))
}

/// The saved stencil plane a new depth image of the plan takes (`Plan::stencil_base` names it): the old core holds the stencil
/// aspect of a depth and stencil image as the image's stencil plane, and the save tool reads it back as `R8_UINT` texels at the
/// plane's own guest base, one level, the image's size and layers (`Images::read_back_cached`: `vkCmdCopyImageToBuffer` of the
/// stencil aspect). `vkCmdCopyBufferToImage` on the stencil aspect of a `*_S8_UINT` format reads one byte a texel (Vulkan spec,
/// "Buffer and Image Addressing": a stencil aspect's texel size is 1 byte), so nothing is converted. The save names the plane's
/// contents at its base `target_stencil` or, for a save that did not, `gpu_image_contents`.
fn saved_stencil<'a>(arena: &'a dyn Arena, p: &Plan) -> Option<&'a SavedTexels> {
    if p.stencil_base == 0 || !matches!(arena.save_hole_at(p.stencil_base), Some(GPU_IMAGE_HOLE | "target_stencil")) {
        return None;
    }
    arena.gpu_image_where(p.stencil_base, &|t| t.vkformat == vk::Format::R8_UINT.as_raw() && t.depth.max(1) == 1 && t.levels >= 1 && (t.width, t.height, t.layers) == (p.width, p.height, p.layers) && t.texel_bytes() == Some(1))
}

/// The first contents of a texture that has a layout: a texture the GPU wrote (the save names `gpu_image_contents` at its
/// base) takes the texels the save tool read back from the old core's image when they are this image's spec
/// (`saved_texels_fit`: nothing converted, no hole named); else, and for every other texture, what the save proves read
/// from the arena and detiled (`upload_layers`), the holes named, and for saved texels that are not this spec also
/// `gpu_image_saved_spec_differs`. Returns the layers uploaded.
fn first_upload(p: &Plan, layout: &NativeLayout, arena: &dyn Arena, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> BTreeSet<u32> {
    first_upload_range(p, layout, arena, names, staging, regions).0
}

/// [`first_upload`] and the level range the saved texels filled: every level of the image when the saved image holds all
/// its levels (the saved image is the whole chain), else the view's levels. None when nothing was taken from the save's
/// texels.
fn first_upload_range(p: &Plan, layout: &NativeLayout, arena: &dyn Arena, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> (BTreeSet<u32>, Option<(u32, u32)>) {
    let kind = arena.save_hole_at(p.base);
    let uint_route = arena.uint_block_route();
    let kind_ok = match p.made {
        Made::Texture => saved_kind_ok(kind, &["target_contents"]),
        Made::Color => p.dcc_saved && saved_kind_ok(kind, &["target_contents"]),
        Made::Depth => p.dcc_saved && saved_kind_ok(kind, &["target_depth"]),
    };
    // (The image of the spec when the save holds one at this base; else the first saved there, which the spec check below names.)
    let spec_fits = |t: &SavedTexels| match p.made {
        Made::Depth => saved_depth_fits(t, p.format, p.width, p.height, p.layers),
        _ => {
            let last = p.view.as_ref().map_or(p.levels.saturating_sub(1), |v| v.last_level);
            saved_texels_fit(t, p.format, p.width, p.height, p.layers, p.depth, last) || (uint_route && saved_block_fits(t, p.format, p.width, p.height, p.layers, last))
        }
    };
    let last = p.view.as_ref().map_or(p.levels.saturating_sub(1), |v| v.last_level);
    let first = p.view.as_ref().map_or(0, |v| v.base_level);
    // The texels are the frame's start: a buffer write recorded over the memory since is not in them (the layers read from memory
    // below name it).
    let rewritten = layout.slice_size > 0 && arena.gpu_written(GuestRange { base: p.base + p.skip_layers as u64 * layout.slice_size, len: layout.slice_size * (p.layers - p.skip_layers.min(p.layers)) as u64 });
    let saved = if kind_ok && !rewritten { arena.gpu_image_where(p.base, &spec_fits).or_else(|| arena.gpu_image(p.base)) } else { None };
    if let Some(r) = saved.and_then(|t| upload_record(p, t, first, last, uint_route, staging, regions)) {
        return r;
    }
    // Not saved as GPU contents (or not this spec): what the save proves, read from the arena and detiled.
    let (staged, planned) = (staging.len(), regions.len());
    let mut read_names = BTreeSet::new();
    let done = upload_layers_from(p.skip_layers, p.base, p.layers, layout, p.view.as_ref(), p.prt_zero, arena, &mut read_names, staging, regions);
    // The frame-start rule: a surface the device held at the frame's start whose every byte is outside the save (`arena_gap`: no
    // layer was read, no other hole named) and for which the save holds the old core's whole image of this spec (`gimg-<i>`,
    // the device's own contents at the hold that starts the session): the image is made from that record, the way a texture
    // the save names `gpu_image_contents` is, whatever the kind of the surface (texture, colour or depth target, array, volume,
    // block compressed). It reads saved files only. The record counts only while no command of an earlier frame wrote the
    // surface (`Arena::gpu_image_where`) and no buffer write recorded since replaced it (`rewritten`); a surface with a hole of
    // its own (`start_hole`) is not this rule's.
    if done.is_empty() && !rewritten && p.start_hole.is_none() && !read_names.is_empty() && read_names.iter().all(|n| n == hole::ARENA_GAP) {
        if let Some(r) = arena.gpu_image_where(p.base, &spec_fits).and_then(|t| {
            staging.truncate(staged);
            regions.truncate(planned);
            upload_record(p, t, first, last, uint_route, staging, regions)
        }) {
            return r;
        }
    }
    names.extend(read_names);
    if saved.is_some() {
        names.insert(name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string());
    }
    (done, None)
}

/// A saved record of the old core's image taken as the first contents of the plan's image: the levels and layers it holds, by the
/// kind of the image. A depth image takes level 0 of every layer of the saved depth plane (it has one level); a block-compressed
/// image the old core holds as its blocks (`saved_block_fits`) takes every level it has, as does any saved image: when the saved
/// image holds all the levels the plan has, every level is uploaded, so no view of this image reads a level nothing filled, else
/// the view's levels. Returns the layers uploaded and the level range, None when the record is not this plan's spec.
fn upload_record(p: &Plan, t: &SavedTexels, first: u32, last: u32, uint_route: bool, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> Option<(BTreeSet<u32>, Option<(u32, u32)>)> {
    // A depth image takes level 0 of every layer of the saved depth plane (it has one level).
    if p.made == Made::Depth {
        if !saved_depth_fits(t, p.format, p.width, p.height, p.layers) {
            return None;
        }
        upload_saved_layers(t, 0..=0, p.skip_layers..p.layers, staging, regions);
        return Some(((0..p.layers).collect(), Some((0, 0))));
    }
    // A texture made as the depth twin of its colour format (`depth_twin`) takes the saved texels of its levels as a depth image
    // does: the same bytes, copied through the depth aspect (`saved_depth_fits`); every level the plan has when the saved image
    // holds them all, else the view's.
    if p.made == Made::Texture && old::is_depth(p.format) && p.depth <= 1 && t.levels > last && saved_depth_fits(t, p.format, p.width, p.height, p.layers) {
        let range = if t.levels >= p.levels { (0, p.levels.saturating_sub(1)) } else { (first, last) };
        upload_saved(t, range.0..=range.1, staging, regions);
        return Some(((0..p.layers).collect(), Some(range)));
    }
    // A block-compressed image the old core holds as its blocks (`saved_block_fits`): every level it has, as for any saved image.
    if uint_route && p.made == Made::Texture && saved_block_fits(t, p.format, p.width, p.height, p.layers, last) {
        let whole = saved_block_fits(t, p.format, p.width, p.height, p.layers, p.levels.saturating_sub(1));
        let range = if whole { (0, p.levels.saturating_sub(1)) } else { (first, last) };
        upload_saved_blocks(t, p.width, p.height, range.0..=range.1, staging, regions);
        return Some(((0..p.layers).collect(), Some(range)));
    }
    if saved_texels_fit(t, p.format, p.width, p.height, p.layers, p.depth, last) {
        let whole = saved_texels_fit(t, p.format, p.width, p.height, p.layers, p.depth, p.levels.saturating_sub(1));
        let range = if whole { (0, p.levels.saturating_sub(1)) } else { (first, last) };
        upload_saved_layers(t, range.0..=range.1, p.skip_layers..p.layers, staging, regions);
        return Some(((0..p.layers).collect(), Some(range)));
    }
    None
}

/// The first contents of a texture's layers: what the save proves, read from the arena and detiled; the holes named.
/// With a view interval only [lo, hi) of each layer is looked up and read, and only the view's mips are detiled
/// (the rest of the slice buffer stays zero and is never read). Returns the layers that were uploaded.
pub fn upload_layers(base: u64, layers: u32, layout: &NativeLayout, view: Option<&ViewFill>, arena: &dyn Arena, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> BTreeSet<u32> {
    upload_layers_from(0, base, layers, layout, view, true, arena, names, staging, regions)
}

/// The copies that make the layers of a LINEAR image that `done` lacks from the device's copy of their memory, when the GPU wrote
/// bytes there (the arena refused to read them): one `vkCmdCopyBufferToImage` per layer. Vulkan, `VkBufferImageCopy`:
/// "bufferRowLength and bufferImageHeight specify in texels a subregion of a larger two- or three-dimensional image in buffer
/// memory"; a linear surface is rows of `pitch` elements, `slice_size` bytes a layer, so the copy of a layer reads its rows
/// as they lie (no address swizzle in between). `bufferOffset` must be a multiple of the texel size and of 4. None unless every
/// missing layer can be copied (an uncompressed 2D surface of one level, mapped, with no save hole in it).
fn linear_device_copies(arena: &dyn Arena, p: &Plan, layout: &NativeLayout, done: &BTreeSet<u32>) -> Option<Vec<(u32, BufRef, vk::BufferImageCopy)>> {
    linear_copies(arena, p.base, p.layers, p.format, p.depth > 1 || p.made == Made::Depth, layout, done)
}

/// [`linear_device_copies`] on the plan's facts: `not_2d_colour` for a volume or a depth image.
fn linear_copies(arena: &dyn Arena, base: u64, layers: u32, format: vk::Format, not_2d_colour: bool, layout: &NativeLayout, done: &BTreeSet<u32>) -> Option<Vec<(u32, BufRef, vk::BufferImageCopy)>> {
    if !layout.linear || layout.mips.len() != 1 || layout.thick.is_some() || is_compressed(format) || not_2d_colour {
        return None;
    }
    let m = &layout.mips[0];
    let texel = 1u64 << layout.elem_log2;
    let mut out = Vec::new();
    for layer in (0..layers).filter(|l| !done.contains(l)) {
        let range = GuestRange { base: base + layer as u64 * layout.slice_size, len: layout.slice_size };
        if arena.save_hole(range).is_some() || !arena.gpu_written(range) {
            return None;
        }
        let b = arena.locate(range).ok()?;
        if b.offset % texel != 0 || b.offset % 4 != 0 {
            return None;
        }
        let copy = vk::BufferImageCopy::default()
            .buffer_offset(b.offset)
            .buffer_row_length(m.pitch)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: layer, layer_count: 1 })
            .image_extent(vk::Extent3D { width: m.texel_w, height: m.texel_h, depth: 1 });
        out.push((layer, b, copy));
    }
    Some(out)
}

/// [`NativeImages::two_homes`] on the other surfaces' (base, memory range), the ledger's recorded writes and the stamp of each
/// surface's latest one (a surface with rows and no stamp counts as the newest), and `buffer_newer(start, end, stamp)`: whether buffer
/// writes newer than `stamp` cover all of `start..end`. A write through another image counts when it meets `[lo, hi)` and buffer writes
/// newer than it do not cover the memory it meets.
fn two_homes_among(surfaces: impl Iterator<Item = (u64, (u64, u64))>, recorded: &BTreeSet<(u64, u32, u32)>, latest: &BTreeMap<u64, u64>, buffer_newer: &dyn Fn(u64, u64, u64) -> bool, base: u64, lo: u64, hi: u64) -> bool {
    surfaces.into_iter().any(|(b, (rb, rl))| {
        if b == base || rb >= hi || lo >= rb.saturating_add(rl) || !any_layer(recorded, b) {
            return false;
        }
        let stamp = latest.get(&b).copied().unwrap_or(u64::MAX);
        !buffer_newer(rb.max(lo), rb.saturating_add(rl).min(hi), stamp)
    })
}

/// One layer of an image over GPU-written memory, ready for the device detiler: its source in the arena and, for each mip of the view,
/// the region to copy and the kernel's words.
#[derive(Debug)]
struct DeviceLayer {
    layer: u32,
    src: BufRef,
    /// The first byte of the layer the kernel may read (the view's interval; the layer's byte 0 is `lo` before `src.offset`).
    lo: u64,
    mips: Vec<(Region, [u32; 28])>,
}

/// The plan of [`DeviceLayer`] for `layer`, or the name of the reason the device rule cannot serve it: the layer's bytes (the view's
/// interval, as the CPU path reads) are not on the device in one buffer, the layout is past the kernel's arithmetic (`device_words`), the
/// layer's address is not a multiple of 4 (the kernel loads dwords), or a part of it is non-resident. Nothing is converted.
fn device_layer(arena: &dyn Arena, base: u64, layout: &NativeLayout, view: Option<&ViewFill>, layer: u32) -> Result<DeviceLayer, &'static str> {
    let (lo, hi, mips) = match view {
        Some(v) => (v.lo, v.hi, v.base_level as usize..v.last_level as usize + 1),
        None => (0, layout.slice_size, 0..layout.mips.len()),
    };
    let range = GuestRange { base: base + layer as u64 * layout.slice_size + lo, len: hi - lo };
    if arena.non_resident(range) {
        return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
    }
    let src = arena.locate(range).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
    if src.offset.wrapping_sub(lo) % 4 != 0 {
        return Err(name::IMAGE_GPU_WRITTEN_RANGE);
    }
    let mut out = Vec::new();
    for mip in mips {
        let m = layout.mips.get(mip).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
        let words = layout.device_words(mip, layer, lo, hi).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
        let depth = layout.thick.as_ref().map_or(1, |t| t.depth);
        out.push((Region { mip: mip as u32, layer, buffer_offset: 0, width: m.texel_w, height: m.texel_h, depth }, words));
    }
    Ok(DeviceLayer { layer, src, lo, mips: out })
}

/// [`upload_layers`] for the layers from `first` on: the layers before it are counted done and nothing is read for them (a
/// copy of an older image overwrites them, `NativeImages::grow`).
#[allow(clippy::too_many_arguments)]
pub fn upload_layers_from(first: u32, base: u64, layers: u32, layout: &NativeLayout, view: Option<&ViewFill>, prt_zero: bool, arena: &dyn Arena, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> BTreeSet<u32> {
    let mut done: BTreeSet<u32> = (0..first.min(layers)).collect();
    let (lo, hi, mips) = match view {
        Some(v) => (v.lo, v.hi, v.base_level as usize..v.last_level as usize + 1),
        None => (0, layout.slice_size, 0..layout.mips.len()),
    };
    for layer in first..layers {
        let start = base + layer as u64 * layout.slice_size;
        // A hole the save names at the T#'s base (`gpu_image_contents`) lies below a view that starts above it.
        if layer == 0 && lo > 0 {
            if let Some(kind) = arena.save_hole_at(base) {
                names.insert(hole_name_of_save_kind(kind));
                continue;
            }
        }
        let range = GuestRange { base: start + lo, len: hi - lo };
        if let Some(kind) = arena.save_hole(range) {
            names.insert(hole_name_of_save_kind(kind));
            continue;
        }
        // A span the save names non-resident (a PRT aperture's unmapped memory) reads as zero only where the zero is the value of every
        // fetch of the image (`Plan::prt_zero`); else the layer is not read and the name says why. Cost: one binary search a layer.
        if !prt_zero && arena.non_resident(range) {
            names.insert(name::PRT_NONRESIDENT_VALUE_UNPROVEN.to_string());
            continue;
        }
        let mut bytes = vec![0u8; layout.slice_size as usize];
        match arena.read_texture(range, &mut bytes[lo as usize..hi as usize]) {
            Ok(()) => {
                if let Some(thick) = &layout.thick {
                    // A volume: one region, every slice of it (`for_game_3d`).
                    let m = &layout.mips[0];
                    let at = staging.len().next_multiple_of(STAGE_ALIGN);
                    staging.resize(at + m.texel_w as usize * m.texel_h as usize * thick.depth as usize * (1usize << layout.elem_log2), 0);
                    layout.detile_volume_into(&bytes, &mut staging[at..]);
                    regions.push(Region { mip: 0, layer, buffer_offset: at as u64, width: m.texel_w, height: m.texel_h, depth: thick.depth });
                } else {
                    detile_slice_levels(layout, &bytes, layer, mips.clone(), staging, regions);
                }
                done.insert(layer);
            }
            Err(e) => {
                names.insert(e.to_string());
            }
        }
    }
    done
}

// ---------------------------------------------------------------------------------------------
// The device store
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Made {
    Texture,
    Color,
    Depth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ViewKey {
    ty: i32,
    format: i32,
    aspect: u32,
    comps: [i32; 4],
    levels: (u32, u32),
    layers: (u32, u32),
    /// The view's minimum LOD in 1/256 (`view_min_lod`; 0 adds nothing to the create info).
    min_lod: u32,
    /// What the view is for.
    purpose: Purpose,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Purpose {
    Sampled,
    Storage,
    Color,
    Depth,
}

/// Which surfaces the frame's recorded work wrote, apart from which ones a writer only tried to write. A target is
/// made by the draw that renders into it, and that draw can still be refused afterwards (or refused before it got
/// that far), so making a target proves nothing: only work that was recorded counts as a write.
///
/// What was recorded or refused is by (surface base, mip level, array layer): a write names the levels and the layers
/// it wrote, so a layer of an array surface that nothing wrote is not proven by a write of another. `read_needs_name`,
/// `is_recorded` and the `read_before_write` naming are surface-wide: any level, any layer.
/// [`ImageStore::unproven_contents`] and the view check ask per level and layer: the one contents proof.
#[derive(Default)]
struct WriteLedger {
    /// A level a draw or dispatch fetched for writing, or one a refused or skipped draw would have written.
    attempted: BTreeSet<(u64, u32)>,
    /// A (level, layer) work was recorded to: an upper bound of what was written (the rules that need to know where a writer
    /// may have reached use it). It proves nothing about contents: `cover` does.
    recorded: BTreeSet<(u64, u32, u32)>,
    /// The texels of a (level, layer) recorded writes are proven to have overwritten (`images/cover.rs`): a read reaches the
    /// whole level, so a (level, layer) is proven by a write only when this is the whole level. No entry: nothing proven.
    cover: BTreeMap<(u64, u32, u32), Cover>,
    /// The stamp (`arena::write_stamp`, one clock for buffer and image writes in the order recorded) of the latest recorded write of
    /// each surface, any level or layer. 16 bytes per surface written, one map insert per recorded write.
    latest: BTreeMap<u64, u64>,
    /// The same stamp by (surface, array layer): the latest recorded write that reached the layer. A layer no write of this frame
    /// reached has none (0: older than every write of the frame). 16 bytes per layer written, one more map insert per layer written.
    latest_layer: BTreeMap<(u64, u32), u64>,
    /// A (level, layer) a refused or skipped writer would have written since the last recorded write of it (a recorded
    /// write clears it: that command ran, and the contents are what the commands that ran left).
    refused: BTreeSet<(u64, u32, u32)>,
    /// A surface whose `read_before_write` is already named (by its creation or by a read).
    named: BTreeSet<u64>,
    /// Replay test tool (`--dump-image`), off otherwise: the commands whose recorded work wrote each (base, level, layer)
    /// this frame, by the command the walk was at (`cmd`). Nothing reads it but the dump.
    log_on: bool,
    cmd: u64,
    writers: BTreeMap<(u64, u32, u32), BTreeSet<u64>>,
    /// With `log_on`: the command (`cmd`) of the first refused or skipped writer of each (base, level, layer) since its last
    /// recorded write (a recorded write clears it).
    first_refused: BTreeMap<(u64, u32, u32), u64>,
    /// With `log_on`: what took the ledger rows of a base away (alias write, park, same-base reshape), in order, by base.
    removals: BTreeMap<u64, Vec<String>>,
    /// With `log_on`: the reads (`unproven_contents`) of a base that named its contents unproven, by base, with the rows they met.
    checks: std::cell::RefCell<BTreeMap<u64, Vec<String>>>,
    /// With `log_on`: the reads of an image made with the zero under a non-resident span that `prt_nonresident_value_unproven` refused,
    /// by the image's format (`vk::Format` raw value).
    prt_refused: BTreeMap<i32, u32>,
    /// With `log_on`: the images made this frame with the `prt_nonresident_value_unproven` hole (a layer over a span the save names
    /// non-resident, with no proof of the zero), by the image's format.
    prt_images: BTreeMap<i32, u32>,
    /// With `log_on`: the T# and S# fields of the reads of each image (by base), the levels they asked (`LevelReach`); first 64 per base.
    read_fields: std::cell::RefCell<BTreeMap<u64, Vec<String>>>,
    /// With `log_on`: every image (by base) whose contents a read named unproven this frame: (name) -> (reads, first command, the commands, first 40).
    named_by_image: std::cell::RefCell<BTreeMap<u64, (&'static str, u32, Vec<u64>)>>,
    /// With `log_on` (`--compare-gimg`): the images (guest bases) each command read through a texture, by command key.
    reads: BTreeMap<u64, BTreeSet<u64>>,
}

/// The ledger rows of one base: kept with an image that another shape of the base took the place of.
#[derive(Default)]
struct Rows {
    attempted: Vec<(u64, u32)>,
    recorded: Vec<(u64, u32, u32)>,
    refused: Vec<(u64, u32, u32)>,
    named: bool,
    writers: Vec<((u64, u32, u32), BTreeSet<u64>)>,
    cover: Vec<((u64, u32, u32), Cover)>,
}

/// Whether `set` holds any level of the surface `base`.
fn any_level(set: &BTreeSet<(u64, u32)>, base: u64) -> bool {
    set.range((base, 0)..=(base, u32::MAX)).next().is_some()
}

/// Whether `set` holds any level and layer of the surface `base`.
fn any_layer(set: &BTreeSet<(u64, u32, u32)>, base: u64) -> bool {
    set.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).next().is_some()
}

/// The layers `first..first + count` of a (first, count) pair; a count of 0 is one layer.
fn layer_span(layers: (u32, u32)) -> std::ops::Range<u32> {
    layers.0..layers.0.saturating_add(layers.1.max(1))
}

impl WriteLedger {
    /// A surface fetched for writing, levels not known: level 0 stands for it.
    fn attempt(&mut self, base: u64) {
        self.attempted.insert((base, 0));
    }

    /// Work was recorded to levels `lo..=hi` and the layers `layers` (first, count) and overwrote all of them.
    fn record_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        self.record_levels_must(base, lo, hi, layers, &Must::Whole);
    }

    /// Work was recorded to levels `lo..=hi` and the layers `layers` (first, count) and is proven to have overwritten `must`
    /// of each. The write is always recorded as having touched them; the cover grows by `must` only. A refused or skipped
    /// writer's mark clears only when the cover of its (level, layer) is the whole level: the texels it would have written are
    /// not known to be the texels this write overwrote.
    fn record_levels_must(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: &Must) {
        let stamp = super::issue::arena::write_stamp();
        self.latest.insert(base, stamp);
        for y in layer_span(layers) {
            self.latest_layer.insert((base, y), stamp);
        }
        for l in lo..=hi.max(lo) {
            self.attempted.insert((base, l));
            for y in layer_span(layers) {
                let k = (base, l, y);
                self.recorded.insert(k);
                if !matches!(must, Must::Nothing) {
                    if let Some(c) = Cover::with(self.cover.remove(&k), must) {
                        let full = c.is_full();
                        self.cover.insert(k, c);
                        if full {
                            let cleared = self.refused.remove(&k);
                            if cleared && self.log_on {
                                self.log_removal(base, format!("recorded write (proved full cover) cleared the refused row of level {l} layer {y}"));
                            }
                        }
                    }
                }
                if self.log_on {
                    self.writers.entry((base, l, y)).or_default().insert(self.cmd);
                    self.first_refused.remove(&(base, l, y));
                }
            }
        }
    }

    /// A writer of levels `lo..=hi` and the layers `layers` (first, count) was refused or skipped.
    fn refuse_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        for l in lo..=hi.max(lo) {
            self.attempted.insert((base, l));
            for y in layer_span(layers) {
                if self.log_on && !self.refused.contains(&(base, l, y)) {
                    self.log_removal(base, format!("refused or skipped writer made the refused row of level {l} layer {y}"));
                }
                // What was proven before the refused writer is no longer known to be what the level holds: the writer may have
                // changed any texel of it. Later writes prove their own texels again, and the mark clears when they are all.
                self.cover.remove(&(base, l, y));
                self.refused.insert((base, l, y));
                if self.log_on {
                    self.first_refused.entry((base, l, y)).or_insert(self.cmd);
                }
            }
        }
    }

    fn is_recorded(&self, base: u64) -> bool {
        any_layer(&self.recorded, base)
    }

    /// Replay test tool (`--dump-image`), off otherwise: a read of `base` (levels `lo..=hi`, `layers`) that was named unproven by
    /// `res` (the name, the level, and whether a refused writer is the reason), with the rows, the holes and the image's own facts.
    fn log_check(&self, image: u64, base: u64, lo: u32, hi: u32, layers: (u32, u32), created_holes: bool, alias_cells: usize, incomplete: bool, res: Option<(&'static str, u32, bool)>) {
        let Some((name, level, refused)) = res else { return };
        if !self.log_on {
            return;
        }
        {
            let mut n = self.named_by_image.borrow_mut();
            let e = n.entry(image).or_insert((name, 0, Vec::new()));
            e.1 += 1;
            if e.2.len() < 40 && e.2.last() != Some(&self.cmd) {
                e.2.push(self.cmd);
            }
        }
        let rows = |it: Vec<(u64, u32, u32)>| it.iter().take(8).map(|k| format!("L{}A{}", k.1, k.2)).collect::<Vec<_>>().join(",");
        let rec: Vec<(u64, u32, u32)> = self.recorded.range((image, 0, 0)..=(image, u32::MAX, u32::MAX)).copied().collect();
        let refu: Vec<(u64, u32, u32)> = self.refused.range((image, 0, 0)..=(image, u32::MAX, u32::MAX)).copied().collect();
        let c = if self.cmd == Unrun::NO_CMD { "no command".to_string() } else { super::compute::cmd_name(self.cmd) };
        let mut m = self.checks.borrow_mut();
        let v = m.entry(image).or_default();
        // Only a read whose answer or rows differ from the one before it (the same state named again adds nothing).
        let what = format!("read of {base:#x} levels {lo}..{hi} layers ({},{}) named {name} at level {level} (refused writer {refused}); recorded rows [{}] refused rows [{}] created_holes {created_holes} overlapped cells {alias_cells} incomplete {incomplete} named {} attempted {}", layers.0, layers.1, rows(rec), rows(refu), self.named.contains(&base), any_level(&self.attempted, image));
        if v.len() < 64 && !v.last().is_some_and(|l| l.ends_with(&what)) {
            v.push(format!("{c}: {what}"));
        }
    }

    /// Replay test tool (`--dump-image`), off otherwise: notes that `what` took the rows of `base` away (or left them), with the
    /// command the walk is at and the rows held now.
    fn log_removal(&mut self, base: u64, what: String) {
        if !self.log_on {
            return;
        }
        let rec = self.recorded.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).count();
        let refu = self.refused.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).count();
        let v = self.removals.entry(base).or_default();
        if v.len() < 96 {
            let c = if self.cmd == Unrun::NO_CMD { "no command".to_string() } else { super::compute::cmd_name(self.cmd) };
            v.push(format!("{c}: {what}; rows before: {rec} recorded, {refu} refused"));
        }
    }

    /// Takes every row of `base` out (the image at `base` is being parked).
    fn take_rows(&mut self, base: u64) -> Rows {
        let attempted: Vec<(u64, u32)> = self.attempted.range((base, 0)..=(base, u32::MAX)).copied().collect();
        let recorded: Vec<(u64, u32, u32)> = self.recorded.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).copied().collect();
        let refused: Vec<(u64, u32, u32)> = self.refused.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).copied().collect();
        let writers: Vec<((u64, u32, u32), BTreeSet<u64>)> = self.writers.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).map(|(k, v)| (*k, v.clone())).collect();
        let cover: Vec<((u64, u32, u32), Cover)> = self.cover.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).map(|(k, v)| (*k, v.clone())).collect();
        for (k, _) in &cover {
            self.cover.remove(k);
        }
        for k in &attempted {
            self.attempted.remove(k);
        }
        for k in &recorded {
            self.recorded.remove(k);
        }
        for k in &refused {
            self.refused.remove(k);
        }
        for (k, _) in &writers {
            self.writers.remove(k);
        }
        Rows { attempted, recorded, refused, named: self.named.remove(&base), writers, cover }
    }

    /// Puts the rows of a parked image back (it is the image at its base again).
    fn put_rows(&mut self, base: u64, r: Rows) {
        self.attempted.extend(r.attempted);
        self.recorded.extend(r.recorded);
        self.refused.extend(r.refused);
        if r.named {
            self.named.insert(base);
        }
        self.writers.extend(r.writers);
        self.cover.extend(r.cover);
    }

    /// Whether recorded writes are proven to have overwritten every texel of `level` of `base` in every layer of `layers`
    /// (first, count).
    fn level_recorded(&self, base: u64, level: u32, layers: (u32, u32)) -> bool {
        layer_span(layers).all(|y| self.cover_full(&(base, level, y)))
    }

    /// The covers of `base` below layer `layers` (kept across the creation of an image over them).
    fn cover_below(&self, base: u64, layers: u32) -> Vec<((u64, u32, u32), Cover)> {
        self.cover.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).filter(|(k, _)| k.2 < layers).map(|(k, v)| (*k, v.clone())).collect()
    }

    /// Replaces the covers of `base` below layer `layers` by `kept` (what [`WriteLedger::cover_below`] kept).
    fn put_cover_below(&mut self, base: u64, layers: u32, kept: Vec<((u64, u32, u32), Cover)>) {
        let old: Vec<(u64, u32, u32)> = self.cover.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).filter(|(k, _)| k.2 < layers).map(|(k, _)| *k).collect();
        for k in old {
            self.cover.remove(&k);
        }
        self.cover.extend(kept);
    }

    /// Whether recorded writes are proven to have overwritten every texel of the (level, layer) `k`.
    fn cover_full(&self, k: &(u64, u32, u32)) -> bool {
        self.cover.get(k).is_some_and(Cover::is_full)
    }

    /// A write through another alias, or a creation over written bytes, took the proof of the (level, layer) `k`: what recorded
    /// writes covered of it no longer holds.
    fn unprove_cell(&mut self, k: &(u64, u32, u32)) {
        self.recorded.remove(k);
        self.cover.remove(k);
    }

    /// The first (level, layer) of `lo..=hi` and `layers` (first, count) of `base` whose contents nothing proved, with
    /// the name a reader of it is refused by ([`unproven_name`]). A level and layer is proven by a command that ran and
    /// wrote it this frame (and no writer of it was refused or skipped since), else by the save: the surface was made
    /// with no named holes and was not carried incomplete from an earlier frame. `created_holes` and `incomplete` are
    /// the surface's own.
    fn unproven<'a>(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32), created_holes: impl Into<CreatedHoles<'a>>, incomplete: bool) -> Option<(&'static str, u32)> {
        self.unproven_of(base, base, lo, hi, layers, created_holes, incomplete)
    }

    /// [`WriteLedger::unproven`] for a read through `key` of the surface at `base` (a depth image's stencil plane is named
    /// once of its own, by [`WriteLedger::read_needs_name_of`]).
    #[allow(clippy::too_many_arguments)]
    fn unproven_of<'a>(&self, base: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32), created_holes: impl Into<CreatedHoles<'a>>, incomplete: bool) -> Option<(&'static str, u32)> {
        self.unproven_of_why(base, key, lo, hi, layers, created_holes, incomplete).map(|(n, l, _)| (n, l))
    }

    /// [`WriteLedger::unproven_of`] with whether the first unproven (level, layer) is so because a writer of it was refused
    /// or skipped.
    #[allow(clippy::too_many_arguments)]
    fn unproven_of_why<'a>(&self, base: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32), created_holes: impl Into<CreatedHoles<'a>>, incomplete: bool) -> Option<(&'static str, u32, bool)> {
        let named = self.named.contains(&key);
        let holes: CreatedHoles<'a> = created_holes.into();
        (lo..=hi.max(lo)).find_map(|l| {
            layer_span(layers).find_map(|y| {
                let k = (base, l, y);
                let refused = self.refused.contains(&k);
                unproven_name(self.cover_full(&k) && !refused, refused, named, holes.at(l, y), incomplete).map(|n| (n, l, refused))
            })
        })
    }

    /// A read of `base`: true once when a writer tried to write it and none of that was recorded, so the read sees
    /// contents the frame did not produce.
    fn read_needs_name(&mut self, base: u64) -> bool {
        self.read_needs_name_of(base, base)
    }

    /// [`WriteLedger::read_needs_name`] for a read through `key` of the surface at `base` (a depth image's stencil
    /// plane is read by its own base and named once of its own).
    fn read_needs_name_of(&mut self, base: u64, key: u64) -> bool {
        any_level(&self.attempted, base) && !any_layer(&self.recorded, base) && self.named.insert(key)
    }
}

struct Entry {
    /// The image was made with `CUBE_COMPATIBLE`: a CUBE or CUBE_ARRAY view of it can be made.
    cube_ok: bool,
    image: vk::Image,
    memory: vk::DeviceMemory,
    format: vk::Format,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    sw_mode: u32,
    /// A volume (`TYPE_3D`, one layer) and its depth in slices; 1 and false for every other surface.
    depth: u32,
    volume: bool,
    aspect: vk::ImageAspectFlags,
    made: Made,
    views: HashMap<ViewKey, vk::ImageView>,
    last: Option<Surface>,
    /// The command that last bound this image for writing, while its write ledger is still keyed by base.
    bound_writer: Option<(u64, u64)>,
    /// A target's frame-start holes (names), not yet named: see the module doc.
    pending: Vec<String>,
    /// A texture made by a store-only view: the frame-start hole names of its old bytes, not yet named (`defer_start_holes`).
    /// The first read that reaches a (level, layer) the ledger finds unproven names them (`NativeImages::name_deferred_holes`).
    deferred: Vec<String>,
    /// The mip levels (first, last) whose bytes were looked up in the save and uploaded: the creating T#'s view
    /// interval, or every level. A later T# of this base may only view levels inside it.
    filled: (u32, u32),
    /// DCC or HTILE metadata is on (its frame-start contents are not the memory's bytes).
    metadata: bool,
    /// The frame (of the store's frames) that last asked for it.
    touched: u64,
    /// Recorded work of an earlier frame wrote it.
    native_made: bool,
    /// It was made with holes named: what the contents cover is unknown.
    created_holes: bool,
    /// The (level, layer) subresources another surface's write over shared bytes reached (`images/alias.rs`): unproven like
    /// `created_holes`, for those subresources only.
    alias_holes: AliasHoles,
    /// A preceding shape wrote the backing bytes before this image was created.
    prior_shape_wrote: bool,
    /// A block of its range differs in the save from the one it was filled from.
    stale: bool,
    /// An earlier frame may have written this surface incompletely.
    incomplete: bool,
    /// It was made whole from the GPU texels the save holds for it (`gimg`: the contents the device had when the save was
    /// taken), so a later frame of a session meets it holding exactly those, until a command that ran or may have run writes it.
    saved_gpu: bool,
    /// Its guest range (base, bytes) and the stride of a layer; None when `detile.rs` has no layout for it.
    range: Option<(u64, u64)>,
    slice: Option<u64>,
    /// The bytes of one array slice when the layout refused only as `detile_slice_xor_unmodeled` (see `slice_extent`).
    slice_extent: Option<u64>,
    /// A depth image's stencil plane: its guest base and bytes. The T# at that base reads the image's stencil aspect.
    stencil: Option<(u64, u64)>,
    /// The detile layout it was made with (its slice size is what a grown image's range is made of).
    layout: Result<NativeLayout, Refusal>,
    /// A depth image's stencil plane exists and its contents were a hole when it was made.
    stencil_hole: bool,
    /// The byte a whole-plane one-byte fill of the stencil plane's memory was recorded into the image's stencil aspect
    /// as (a `vkCmdClearDepthStencilImage` of the STENCIL aspect). None: no such clear was made.
    stencil_fill: Option<u8>,
    /// Every recorded buffer write over the stencil plane's memory is in the stencil aspect: a whole-plane fill was recorded
    /// into it as a clear (`clear_stencil_plane`) and no buffer write that is not a fill came since (`memory_written`). Later
    /// writes by draws are writes of the image itself and keep it. Else a read of the plane as a texture is
    /// `image_plane_buffer_write` when a buffer write covered the plane (Vulkan does not mirror a buffer write into an image).
    stencil_absorbed: bool,
    /// The bind's HTILE carries stencil ([`TargetSpec::stencil_tiled`]).
    stencil_tiled: bool,
    /// The swizzle mode of the stencil plane's memory (DB_STENCIL_INFO, [`TargetSpec::stencil_sw_mode`]): what an image that
    /// takes the plane (`depth_plane_to_colour`) is made with, so the depth bind that follows finds it (`holds_stencil_plane`).
    stencil_sw_mode: u32,
}

/// An image of a base that another shape (format or size) of the same memory took the place of: its ledger rows, and
/// whether a later shape's writer may have overwritten its memory (then its bytes are not the memory's).
struct Parked {
    e: Entry,
    rows: Rows,
    shadowed: bool,
}

/// Ledger rows (base, level, layer) of the layers below `layers`, kept across the creation of an image over them.
struct KeptRows {
    recorded: Vec<(u64, u32, u32)>,
    refused: Vec<(u64, u32, u32)>,
    cover: Vec<((u64, u32, u32), Cover)>,
    layers: u32,
}

/// Which plane of a depth target a colour image held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlaneOf {
    Depth,
    Stencil,
}

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// What it holds of the budget (`memstat`).
    bytes: u64,
}

/// The seam's [`ImageStore`] on the Vulkan device.
pub struct NativeImages {
    /// Test tool only (`--textures`): textures with unread T# bits are made instead of refused. Off in the store.
    pub lax_unread: bool,
    /// The image being made is made by a store-only view (a view that reads nothing): the holes of its old bytes are not holes of
    /// the storing command, only of a later read of what the store did not write (`defer_start_holes`).
    store_only_maker: bool,
    /// The field the last refused sampler named (`rres_sampler`'s refusal has a name and a field).
    pub last_sampler_field: &'static str,
    surfaces: HashMap<u64, Entry>,
    /// Images of a base whose memory a later shape took (see [`reshape_of`]): a native engine gives each use of a memory
    /// block its own image.
    parked: HashMap<u64, Vec<Parked>>,
    /// Images made larger in layers (`grow`) so far: a fetch that spans one may hold the image it replaced.
    grown: u64,
    ledger: WriteLedger,
    samplers: HashMap<([u32; 4], bool, Option<(u16, bool)>), vk::Sampler>,
    /// One VkSampler for each distinct Vulkan state (`rres_sampler::SamplerSpec`, which `create_info` is a function of), shared by every S# word
    /// set that decodes to it: `samplers` maps words to these, `sampler_states` owns them.
    sampler_states: HashMap<(rres_sampler::SamplerSpec, Option<(u16, bool)>), vk::Sampler>,
    compare_formats: HashMap<vk::Format, bool>,
    /// The bases of the images made with the zero under a non-resident span of their memory (`Plan::prt_zero`): a later fetch of one
    /// with a use that is not proven to read that zero is `prt_nonresident_value_unproven`.
    prt_zero_filled: BTreeSet<u64>,
    staging: Vec<Staging>,
    /// Bytes of `staging`: what `held_bytes` says.
    staging_bytes: u64,
    /// The device buffer plane copies go through: one, as large as the largest copy so far, reused (`scratch_for`).
    scratch: Option<(vk::Buffer, vk::DeviceMemory, u64)>,
    /// The frame of a session the store is in (0 for the first).
    frame_no: u64,
    /// Surfaces a later frame replaced: kept until the store goes (the recorder still knows their handles' layouts).
    graveyard: Vec<Entry>,
    /// The guest base of each depth image's stencil plane, to the depth image's base.
    stencil_of: HashMap<u64, u64>,
    /// This frame's first touches of surfaces of earlier frames: kept, kept named, replaced; and of those, by whether
    /// native had written the surface.
    touches: [u32; 3],
    touches_native: [u32; 3],
    /// The surfaces (guest base) a command of an earlier frame wrote, tried to write, or a refused or skipped one would have
    /// written: the save's GPU texels (`Arena::gpu_image`) are not their contents any more.
    session_written: BTreeSet<u64>,
    /// The guest memory of those surfaces: another surface that shares it holds what they wrote.
    session_written_ranges: RangeSet,
    /// Guest memory a recorded buffer write wrote and a skipped command wrote after it (`ImageStore::skipped_wrote`): its bytes
    /// are the skipped command's, so an image made over it is named by that writer (`read_before_write`) and not read from the
    /// arena. Reset with the frame.
    voided: RangeSet,
    /// Guest ranges (start, end, byte) a recorded dispatch proved filled with one byte this frame, with no later write
    /// recorded over them: a surface made from such memory is cleared, not uploaded.
    fills: Vec<(u64, u64, u8)>,
    /// What the frame's fills did (for the frame's text), without repeats.
    fill_lines: Vec<String>,
    /// Replay text of `--run-all` only: why a target with DCC or HTILE metadata kept its start hole (`target_meta_why`) and what a DCC
    /// storage view's program uses, one line each.
    target_lines: Vec<String>,
    /// Metadata (DCC, HTILE) ranges a proven fill wrote that no target has bound yet (`metaclear.rs`). A clear still
    /// pending at a frame's end carries over to the next frame.
    meta: metaclear::Pending,
    /// What the device allows of a cube-compatible 2D image by (format, usage): (largest side, array layers, mip levels), or none.
    cube_limits: HashMap<(i32, u32), Option<(u32, u32, u32)>>,
    /// The surfaces whose guest memory overlaps another surface's at a different base (a transient resource pool puts
    /// several shapes over one block): each base to the bases it shares bytes with, made when an image is made.
    overlap: HashMap<u64, Vec<u64>>,
    /// The surface and extent a write was last reported for (consecutive writes of one extent of one surface report once).
    alias_last: (u64, Extent),
    /// `--run-all` stand-ins (`images/standin.rs`): off unless `ImageStore::set_run_all` turned them on.
    stand: standin::State,
    /// A number that changes whenever a surface is inserted or taken out (`surf_insert`, `surf_remove`) or made larger: the sorted index of
    /// the surfaces' guest ranges (`guestsync::Homes`) is built again when it differs.
    surf_epoch: u64,
    /// The sorted index of the surfaces' guest ranges, for the buffer readers' queries (`guestsync`).
    homes: parking_lot::Mutex<guestsync::Homes>,
    /// The frame's census counts of the buffer readers' queries (`guestsync::Counts`): kept only when the census tool asked, else untouched.
    counts: guestsync::Counts,
    /// The frame's buffer readers over memory no surface of the store held when they ran and no recorded write covered: (first byte, end).
    /// Pushed by a reader that is kept, read by `early_readers_named` when an image is made over a save-named GPU base. No lock: one queue
    /// thread uses the store at a time.
    readers: std::cell::RefCell<Vec<(u64, u64)>>,
    /// This frame's syncs of image bytes into the arena (`guestsync`): images, layers, guest bytes written.
    syncs: [u64; 3],
}

impl Default for NativeImages {
    fn default() -> Self {
        Self::new()
    }
}

fn is_int(format: vk::Format) -> bool {
    let n = format!("{format:?}");
    n.contains("UINT") || n.contains("SINT")
}

/// The clear value whose stored bits are `byte` in every byte of the texel, for a colour format: the exactness rule.
/// Byte 0x00 is zero bits in every colour format (integer zero, +0.0, normalized zero). Byte 0xFF is all ones: 1.0 in
/// UNORM and SRGB (every component at its maximum code), the component maximum in UINT, -1 in SINT. FLOAT and SNORM
/// have no exact value for all ones (a NaN, and a code that is not -1.0), so 0xFF is refused there; any other byte
/// has no proven value here. Depth and compressed formats are not modelled.
pub fn fill_clear_value(format: vk::Format, byte: u8) -> Result<vk::ClearColorValue, &'static str> {
    if old::is_depth(format) || is_compressed(format) {
        return Err(name::FILL_FORMAT);
    }
    let int = is_int(format);
    match byte {
        0 => Ok(if int { vk::ClearColorValue { uint32: [0; 4] } } else { vk::ClearColorValue { float32: [0.0; 4] } }),
        0xFF => {
            let n = format!("{format:?}");
            if n.contains("FLOAT") || n.contains("SNORM") || n.contains("SSCALED") || n.contains("USCALED") {
                return Err(name::FILL_CLEAR_INEXACT);
            }
            if n.contains("UNORM") || n.contains("SRGB") {
                return Ok(vk::ClearColorValue { float32: [1.0; 4] });
            }
            if n.contains("SINT") {
                return Ok(vk::ClearColorValue { int32: [-1; 4] });
            }
            if n.contains("UINT") {
                // Each component's maximum code (components are 8, 16 or 32 bits, or the 10 10 10 2 packing).
                let max = if n.starts_with("A2") {
                    [1023, 1023, 1023, 3]
                } else if n.starts_with("R8") {
                    [255; 4]
                } else if n.starts_with("R16") {
                    [65535; 4]
                } else if n.starts_with("R32") {
                    [u32::MAX; 4]
                } else {
                    return Err(name::FILL_VALUE_UNPROVEN);
                };
                return Ok(vk::ClearColorValue { uint32: max });
            }
            Err(name::FILL_VALUE_UNPROVEN)
        }
        _ => Err(name::FILL_VALUE_UNPROVEN),
    }
}

/// Whether an image of `format` holding all-zero bytes gives the zero texel (0, 0, 0, 0) to every fetch, so the zero the upload puts
/// under a non-resident span is "zero out texel" (RDNA 2 ISA, sampler word 2 `blend_zero_prt`: "For PRT fetches, zero out texel if
/// not resident"). Vulkan, `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`: "access to non-resident regions of resources
/// will be guaranteed to return values as if the resource was populated with 0", so the engine's own exact fill and a sparse image
/// give the same value, the format's reading of zero bytes. That is the zero texel only for an uncompressed format of four
/// components, alpha included: a block-compressed zero block decodes to a colour of its own (BC1 to opaque black), and a format with
/// fewer than four components returns its missing components as the format's own constants (alpha 1), which no source says the
/// hardware zero shares. Every other format is `prt_nonresident_value_unproven`.
fn prt_zero_exact(format: vk::Format) -> bool {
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
/// zero or of a component of the image gives zero.
fn prt_view_ok(m: &vk::ComponentMapping) -> bool {
    ![m.r, m.g, m.b, m.a].contains(&vk::ComponentSwizzle::ONE)
}

fn is_compressed(format: vk::Format) -> bool {
    (vk::Format::BC1_RGB_UNORM_BLOCK.as_raw()..=vk::Format::BC7_SRGB_BLOCK.as_raw()).contains(&format.as_raw())
}

/// The metadata bytes (start, end) of the slices `slice..slice + count` of an array target whose metadata is `size` bytes from
/// `lo` for `layers` slices (`dcc_size_chain` and `htile_size` size a surface as one slice's bytes times the slices): None when
/// the slices are not a proper part of the array or the bytes do not divide evenly by the slices.
fn slice_run(lo: u64, size: u64, layers: u32, slice: u32, count: u32) -> Option<(u64, u64)> {
    if layers <= 1 || count == 0 || count >= layers || slice.checked_add(count)? > layers || size % u64::from(layers) != 0 {
        return None;
    }
    let per = size / u64::from(layers);
    Some((lo + u64::from(slice) * per, lo + u64::from(slice + count) * per))
}

/// `range` restricted to the layers `first..first + count` when `slices` names them.
fn layers_range(mut range: vk::ImageSubresourceRange, slices: Option<(u32, u32)>) -> vk::ImageSubresourceRange {
    if let Some((first, count)) = slices {
        range.base_array_layer = first;
        range.layer_count = count;
    }
    range
}

fn full_range(aspect: vk::ImageAspectFlags, levels: u32, layers: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: levels, base_array_layer: 0, layer_count: layers }
}

/// Whether an image is made cube compatible: a cube T# made it, or it is a 2D image of at least six layers whose width and
/// height are equal. Vulkan (VkImageCreateInfo, `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`): "imageType must be VK_IMAGE_TYPE_2D,
/// extent.width and extent.height must be equal, arrayLayers must be greater than or equal to 6", and the flag is what lets
/// a CUBE or CUBE_ARRAY view be made of the layers later. A game renders the faces of a cube map (a shadow map of a point
/// light) as the layers of an array target, and then reads the same memory through a cube T#; the image is made before
/// either use is known, so every square array of six layers or more is made so. The flag costs nothing per frame.
fn cube_compatible(p: &Plan) -> bool {
    p.cube || (!p.volume && p.depth == 1 && p.layers >= 6 && p.width == p.height)
}

/// What a new surface is, before the device sees it.
struct Plan {
    base: u64,
    format: vk::Format,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    sw_mode: u32,
    cube: bool,
    /// A volume: a `TYPE_3D` image of `depth` slices (one layer, one level).
    volume: bool,
    depth: u32,
    made: Made,
    /// The detile layout, or why there is none.
    layout: Result<NativeLayout, Refusal>,
    /// The bytes of one array slice when `layout` refused only as `detile_slice_xor_unmodeled` ([`slice_extent`]).
    slice_extent: Option<u64>,
    /// The frame-start contents are not usable whatever the save holds (DCC, HTILE): the hole's name.
    start_hole: Option<&'static str>,
    /// A depth image's stencil plane exists and its contents are a hole.
    stencil_hole: bool,
    /// The guest base of the stencil plane when `stencil_hole` is set (the base the saved stencil texels lie at), else 0.
    stencil_base: u64,
    /// A texture T#'s view interval: only those levels are read and uploaded. None: every level.
    view: Option<ViewFill>,
    /// The DCC start hole was not set because the saved texels of the old core's image fit this plan whole (a colour
    /// target takes saved texels only then).
    dcc_saved: bool,
    /// A DCC texture whose metadata a recorded fill cleared whole: the image is made by this clear (`texture_dcc_clear`).
    dcc_clear: Option<vk::ClearColorValue>,
    /// The first layers of the image that a copy of an older image overwrites after the image is made (`grow`): their first
    /// contents are never read, so neither the save, nor memory, nor a fill is asked for them.
    skip_layers: u32,
    /// The zero under a non-resident span of the texture's memory (`Arena::read_texture`) is the value of every fetch of the image
    /// (`prt_zero_ok`, `prt_zero_exact`, `prt_view_ok`): the upload keeps it. False: a layer over such a span is not read
    /// (`prt_nonresident_value_unproven`).
    prt_zero: bool,
}

// ---------------------------------------------------------------------------------------------
// A later frame of a session meets a surface an earlier frame made (pure)
// ---------------------------------------------------------------------------------------------

/// The save hole kinds that name GPU-image contents the save could not hold (`save.rs`: a texture the GPU owns, a render
/// target's colour, its DCC, a depth target's depth, stencil and HTILE).
pub fn is_gpu_kind(kind: &str) -> bool {
    matches!(kind, "gpu_image_contents" | "target_contents" | "target_dcc" | "target_htile" | "target_depth" | "target_stencil")
}

/// What the save says of one layer's range of a surface in this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// The save holds the bytes and names no hole on them.
    Proven,
    /// The save names GPU contents there, or holds no bytes at all (the contents are not the save's to give).
    Gpu,
    /// The save names another hole kind there (its bytes are held but not proven).
    Other,
}

/// The class of a layer's range: the first save hole on it, and whether the arena holds all of it.
pub fn classify_layer(save_hole: Option<&str>, held: bool) -> Layer {
    match save_hole {
        Some(k) if is_gpu_kind(k) => Layer::Gpu,
        Some(_) => Layer::Other,
        None if held => Layer::Proven,
        None => Layer::Gpu,
    }
}

/// What a later frame does with a surface made in an earlier one, at its first use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Touch {
    /// Keep the surface as it is (its contents are right, or native's own and whole).
    Keep,
    /// Keep native's own contents and name the hole [`name::CARRY_INCOMPLETE`] (they may not cover the surface).
    KeepNamed,
    /// Make it new from the save, as in a one-frame run.
    Replace,
}

/// What is known of a kept surface at its first use in a later frame.
#[derive(Clone, Copy, Debug)]
pub struct TouchFacts<'a> {
    /// The format, size, levels and layers are what the surface was made with.
    pub same_spec: bool,
    /// Recorded work of an earlier frame wrote it.
    pub native_made: bool,
    /// It was made whole from the GPU texels the save holds for it (and no recorded work wrote it since).
    pub saved_gpu: bool,
    /// Each layer's range, by what this frame's save says.
    pub layers: &'a [Layer],
    /// It was made with holes named.
    pub created_holes: bool,
    /// A block of its range changed in the save after it was filled.
    pub stale: bool,
    /// An earlier frame may have written this surface incompletely.
    pub incomplete: bool,
}

/// The rule (STRICT: the save wins wherever it proves bytes; native's own earlier drawing fills only what the save names
/// as GPU contents it could not save):
/// 1. another format, size, levels or layers: replace;
/// 2. native wrote it and no layer has bytes the save proves: keep it, named when the drawing is not known whole;
/// 3. native wrote it and the save proves some layer, or names another hole there: replace (the save wins);
/// 4. native did not write it, it was made with no hole, no block of its range changed, and the save still proves every
///    layer: keep it (nothing to upload);
/// 5. native did not write it, it was made whole from the GPU texels the save holds (`saved_gpu`), no block of its range
///    changed, and this frame's save again names GPU contents on every layer: the device still holds those texels (the save
///    holds them once, at the first frame; a device image is not loaded again), kept, named when a command that did not run may
///    have written it since (`incomplete`);
/// 6. otherwise replace.
pub fn first_touch(f: &TouchFacts<'_>) -> Touch {
    if !f.same_spec || f.layers.is_empty() {
        return Touch::Replace;
    }
    if f.native_made {
        return if f.layers.iter().all(|l| *l == Layer::Gpu) {
            if f.created_holes || f.incomplete { Touch::KeepNamed } else { Touch::Keep }
        } else {
            Touch::Replace
        };
    }
    if !f.created_holes && !f.stale && f.layers.iter().all(|l| *l == Layer::Proven) {
        return Touch::Keep;
    }
    if f.saved_gpu && !f.created_holes && !f.stale && f.layers.iter().all(|l| *l == Layer::Gpu) {
        return if f.incomplete { Touch::KeepNamed } else { Touch::Keep };
    }
    Touch::Replace
}

// ---------------------------------------------------------------------------------------------
// Depth and stencil planes (pure)
// ---------------------------------------------------------------------------------------------

/// What the store knows of a surface it holds, for the rules below.
#[derive(Clone, Copy, Debug)]
struct SurfaceFacts {
    made: Made,
    format: vk::Format,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    sw_mode: u32,
    /// A volume (`TYPE_3D`): never a depth plane or a stencil plane. Its depth in slices.
    volume: bool,
    /// A recorded or attempted write of this frame, or recorded work of an earlier frame wrote it.
    written: bool,
}

/// Whether a T# reads the depth plane of a depth image: a float (or 16-bit unorm) texture of the image's own size over
/// the memory of a depth format of its family (R32 over D32 and D32 with stencil, R16 over D16). The view is of the
/// image's depth aspect.
fn reads_depth_plane(e: &SurfaceFacts, s: &TextureSpec) -> bool {
    !e.volume && s.dim != Dim::D3 && old::is_depth(e.format) && (e.width, e.height, e.sw_mode) == (s.t.width, s.t.height, s.t.sw_mode) && old::Images::depth_family(s.format).contains(&e.format)
}

/// The depth format whose bytes are the colour format's, for an image that is sampled with depth comparison: D16_UNORM holds
/// 16-bit unorm texels (R16_UNORM's bytes) and D32_SFLOAT 32-bit float texels (R32_SFLOAT's). Vulkan: "VK_FORMAT_D16_UNORM: a
/// one-component, 16-bit unsigned normalized format that has a single 16-bit depth component", "VK_FORMAT_D32_SFLOAT: a
/// one-component, 32-bit signed floating-point format that has 32-bits in the depth component"; `vkCmdCopyBufferToImage` on the
/// depth aspect of either reads those texels as they are (`saved_depth_fits`). The same family `old::Images::depth_family` reads.
/// Any other colour format has no depth twin: its compare read is the named refusal `compare_on_color_format`.
fn depth_twin(format: vk::Format) -> Option<vk::Format> {
    match format {
        vk::Format::R16_UNORM => Some(vk::Format::D16_UNORM),
        vk::Format::R32_SFLOAT => Some(vk::Format::D32_SFLOAT),
        _ => None,
    }
}

/// A depth bind over a surface an earlier read made: the read made a colour image (R32 over the depth plane) because no
/// bind had come yet (the first frame of a session, or a one-frame replay). It is replaced by the depth image when
/// everything that image holds came from reads only (never written, by a recorded or an attempted write, in this frame
/// or an earlier one), its format is the depth family's colour format, and its size is the target's. The
/// depth image is filled from the same source (the save), and has as many layers as the larger of the read's and the
/// target's (one array image, each slice rendered through a layer view). Anything else keeps `surface_alias_mismatch`.
fn replaces_depth_read(e: &SurfaceFacts, t: &TargetSpec) -> bool {
    !e.written && holds_depth_plane(e, t)
}

/// The image a read made of a depth target's depth plane (see [`replaces_depth_read`]) whether or not a command wrote it: a
/// colour image of the depth family's colour format, the target's size and swizzle mode, one level. A written one hands its
/// bytes to the depth image (`NativeImages::import_plane`); an unwritten one is the save's, which the depth image is made
/// from. Another shape of the memory is the reshape rule's.
fn holds_depth_plane(e: &SurfaceFacts, t: &TargetSpec) -> bool {
    e.made == Made::Texture
        && !e.volume
        && e.format != t.format
        && old::Images::depth_family(e.format).contains(&t.format)
        && (e.width, e.height, e.levels, e.sw_mode) == (t.width, t.height, 1, t.sw_mode)
}

/// A depth bind whose stencil plane has an image of its own made by a read (an 8-bit texture of the plane's memory):
/// replaced by the stencil aspect of the depth image under the same rule as [`replaces_depth_read`].
fn replaces_stencil_read(e: &SurfaceFacts, t: &TargetSpec) -> bool {
    !e.written && holds_stencil_plane(e, t)
}

/// The image a read or a clear made of a depth target's stencil plane, written or not: an 8-bit unsigned texture of the
/// target's size with one level and one layer, in the stencil plane's own swizzle mode (DB_STENCIL_INFO). A written one
/// hands its bytes to the stencil aspect of the depth image (`NativeImages::import_plane`).
fn holds_stencil_plane(e: &SurfaceFacts, t: &TargetSpec) -> bool {
    e.made == Made::Texture && !e.volume && e.format == vk::Format::R8_UINT && (e.width, e.height, e.levels, e.layers) == (t.width, t.height, 1, 1) && e.sw_mode == t.stencil_sw_mode
}

/// Whether a T# at a depth image's stencil base reads that image's stencil plane: a plain 8-bit unsigned 2D texture of
/// the image's own size, one level and one layer, read and not stored to. Vulkan reads the stencil aspect of a depth and
/// stencil format as an unsigned integer image of 8 bits, so the T#'s class is the aspect's.
fn stencil_fits(e: &SurfaceFacts, s: &TextureSpec, write: bool) -> bool {
    !write && s.format == vk::Format::R8_UINT && s.dim == Dim::D2 && (s.t.width, s.t.height) == (e.width, e.height) && s.levels == 1 && s.layers == 1 && e.layers >= 1
}

/// A target's frame-start names after a metadata clear: the names of the metadata cleared (`dropped`) are gone, and so is
/// [`name::CARRY_INCOMPLETE`] when the clear covered every aspect of the image (`whole`): a whole-image clear writes what
/// the earlier frame's native draws may have left unwritten, so nothing of the carried contents is read any more.
fn pending_after_meta_clear(pending: &[String], dropped: &[&str], whole: bool) -> Vec<String> {
    pending.iter().filter(|n| !dropped.contains(&n.as_str()) && !(whole && n.as_str() == name::CARRY_INCOMPLETE)).cloned().collect()
}

/// The start holes of a depth image that matter to a read of one plane: the stencil plane's contents are
/// `target_stencil`, the depth plane's `target_depth`; the others are of the surface as a whole.
fn plane_holes(pending: &[String], stencil: bool) -> impl Iterator<Item = &String> {
    pending.iter().filter(move |n| match n.as_str() {
        name::TARGET_STENCIL => stencil,
        "target_depth" => !stencil,
        _ => true,
    })
}

/// The byte one proven fill still holds over all of `lo..hi`.
fn fill_in(fills: &[(u64, u64, u8)], lo: u64, hi: u64) -> Option<u8> {
    fills.iter().find(|&&(a, b, _)| a <= lo && hi <= b).map(|f| f.2)
}

/// The stencil value a proven whole-plane one-byte fill gives a depth image's stencil plane (guest base, bytes). A fill of
/// every byte of the plane with `b` makes the stencil of every sample `b` (the plane is one byte a texel). None when no
/// proven fill covers the whole plane, or when the bind's HTILE carries stencil: then the plane's memory is not the
/// stencil's contents.
fn stencil_plane_fill(fills: &[(u64, u64, u8)], plane: (u64, u64), tiled: bool) -> Option<u8> {
    if tiled || plane.1 == 0 {
        return None;
    }
    fill_in(fills, plane.0, plane.0.saturating_add(plane.1))
}

/// Whether the image's stencil aspect holds what the plane's memory holds as far as buffer writes go: the image was cleared
/// to the byte a proven whole-plane fill still holds (a later write over the plane drops that proof). Without it, a
/// recorded buffer write over the plane is not in the image.
fn stencil_plane_in_image(fills: &[(u64, u64, u8)], plane: (u64, u64), tiled: bool, image_fill: Option<u8>) -> bool {
    image_fill.is_some() && image_fill == stencil_plane_fill(fills, plane, tiled)
}

/// The refusal of a stencil-plane T# read: a recorded buffer write over the plane that the image does not hold.
fn stencil_plane_refusal(gpu_written: bool, in_image: bool) -> Option<&'static str> {
    (gpu_written && !in_image).then_some(name::IMAGE_PLANE_BUFFER_WRITE)
}

/// The clear of the stencil aspect a whole-plane fill with `byte` is. The depth member is not read (the range's aspect is
/// STENCIL alone; Vulkan vkCmdClearDepthStencilImage: "pRanges is a pointer to an array of VkImageSubresourceRange structures that describe the range of mip levels, array layers, and aspects to be cleared").
fn stencil_plane_clear(byte: u8) -> (vk::ClearDepthStencilValue, vk::ImageAspectFlags) {
    (vk::ClearDepthStencilValue { depth: 0.0, stencil: u32::from(byte) }, vk::ImageAspectFlags::STENCIL)
}

/// Guest address interpretation of an image's plane. AMD AddrLib's macro-tiled layout uses the swizzle
/// mode, element size, extent and mip count. Array layers repeat that layout at its slice stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Family {
    format: vk::Format,
    width: u32,
    height: u32,
    volume_depth: Option<u32>,
    levels: u32,
    sw_mode: u32,
}

/// The bytes of a texel of the depth aspect of a depth format, when a colour image of the same-size float format can take the
/// plane by a buffer copy: D32_SFLOAT and D32_SFLOAT_S8_UINT are packed 32-bit float, D16_UNORM and D16_UNORM_S8_UINT 16-bit
/// unorm (Vulkan spec, "Depth/Stencil Aspect Copies"). Any other depth format (a 24-bit packing) is not taken.
fn depth_aspect_texel(format: vk::Format) -> Option<u32> {
    match format {
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => Some(4),
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => Some(2),
        _ => None,
    }
}

/// What the store knows of the image at a base, for [`reshape_of`].
#[derive(Clone, Copy, Debug)]
struct HeldShape {
    family: Family,
    stencil: bool,
    /// A command fetched it for writing, or a writer of it was refused or skipped, in this frame, or recorded work of an
    /// earlier frame wrote it: the memory is no longer what the save holds.
    wrote: bool,
    /// A recorded command (this frame's or an earlier frame's) wrote it: its bytes are what that work left, held by the image.
    /// Not set when every writer of it was refused or skipped: then the memory holds what those writers left, which nothing holds.
    recorded: bool,
}

/// What a bind or a T# asks of a base.
#[derive(Clone, Copy, Debug)]
struct AskedShape {
    family: Family,
    stencil: bool,
    /// A T# reading the depth plane of the depth image held at the base (a float texture of the image's own size over
    /// its depth format family): the held image holds it, the depth rules decide.
    plane_of_held: bool,
    /// A colour bind or a store through the T#: it writes. Else it reads.
    write: bool,
}

/// What the store does with a request of another shape at a base that already holds an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reshape {
    /// The image fits, or the request reads the held depth image's own plane (the depth, level and layer checks decide):
    /// nothing here.
    Keep,
    /// The parked image `i` of that shape becomes the image of the base (its contents are the memory's: nothing wrote
    /// the memory since).
    Restore(usize),
    /// A new image of this shape is made and the held one is parked. `unproven`: a command wrote the held one, so the
    /// memory is not the save's and the new image's contents are named unproven until a recorded write.
    New { unproven: bool },
    /// As [`Reshape::New`], and the parked image `i` of the shape is dropped first: a writer overwrote its memory.
    Replace(usize),
    /// `surface_alias_mismatch`: a read of memory a command wrote through another shape.
    Refuse,
}

/// One memory block used as two images in one frame (the title's 0x10d54d0000 is a 1024x1024 R32 array for one command
/// and the 1920x1080 RGBA16F scene target for others). A PC engine gives each use its own `VkImage` and never reads the
/// bytes one image's writer left through another image's format: Vulkan leaves the contents of an image undefined after
/// its memory is written through a different image (Vulkan spec, "Memory Aliasing"). So:
/// * a shape the base had before comes back as its own image, when no other shape's writer ran since;
/// * a shape the base never had is a new image, made as a first touch is (from the save: nothing wrote the held one),
///   or with its contents named unproven (a command wrote the held one, the save does not say what is there now);
/// * a read of a shape that a recorded writer of another shape overwrote is `surface_alias_mismatch`; a write of such a
///   shape makes it a new image whose contents are unproven, and so does a read after writers of another shape that were all
///   refused or skipped (their refusal names the bytes).
///
/// Single-plane depth images, colour images, textures and volumes can each have their own `VkImage`. A matching depth
/// read uses the held image's depth aspect. Changes involving a separate stencil plane stay with the plane checks.
/// Vulkan, Memory Aliasing: "they interpret the contents of the memory in consistent ways, and data written to one
/// alias can be read by the other alias" under the identical-image conditions. Changing shape here creates a separate
/// allocation, so the previous image or the original bytes must prove the new image's contents.
fn reshape_of(held: &HeldShape, ask: &AskedShape, parked: &[(Family, bool)]) -> Reshape {
    if held.family == ask.family || (ask.plane_of_held && !ask.write) {
        return Reshape::Keep;
    }
    if held.stencil || ask.stencil || ask.plane_of_held {
        return Reshape::Keep;
    }
    match parked.iter().position(|(f, _)| *f == ask.family) {
        Some(i) => {
            if !(parked[i].1 || held.wrote) {
                Reshape::Restore(i)
            } else if ask.write {
                Reshape::Replace(i)
            } else {
                Reshape::Refuse
            }
        }
        None if ask.write => Reshape::New { unproven: held.wrote },
        // Only refused or skipped writers wrote the held shape: the memory holds what they would have written, which is the
        // writer's refusal to name; a read through the other shape is a new image with unproven contents.
        None if held.wrote && held.recorded => Reshape::Refuse,
        None if held.wrote => Reshape::New { unproven: true },
        None => Reshape::New { unproven: false },
    }
}
/// Whether the held shape's latest writers ran (`HeldShape::recorded`): a recorded write or a native image, with no refused
/// or skipped writer since (a recorded write clears the ledger's refused rows).
fn held_recorded(recorded_rows: bool, native_made: bool, refused_rows: bool) -> bool {
    (recorded_rows || native_made) && !refused_rows
}

/// The shape of the memory an image holds.
fn family_of(e: &Entry) -> Family {
    Family { format: e.format, width: e.width, height: e.height, volume_depth: e.volume.then_some(e.depth), levels: e.levels, sw_mode: e.sw_mode }
}

/// The shape a T# asks for.
fn family_of_spec(s: &TextureSpec) -> Family {
    Family { format: s.format, width: s.t.width, height: s.t.height, volume_depth: (s.dim == Dim::D3).then_some(s.depth), levels: s.levels, sw_mode: s.t.sw_mode }
}

impl NativeImages {
    pub fn new() -> NativeImages {
        NativeImages { lax_unread: false, store_only_maker: false, last_sampler_field: "", surfaces: HashMap::new(), parked: HashMap::new(), grown: 0, ledger: WriteLedger::default(), samplers: HashMap::new(), sampler_states: HashMap::new(), compare_formats: HashMap::new(), prt_zero_filled: BTreeSet::new(), staging: Vec::new(), staging_bytes: 0, scratch: None, frame_no: 0, graveyard: Vec::new(), stencil_of: HashMap::new(), touches: [0; 3], touches_native: [0; 3], session_written: BTreeSet::new(), session_written_ranges: RangeSet::default(), voided: RangeSet::default(), fills: Vec::new(), fill_lines: Vec::new(), target_lines: Vec::new(), meta: metaclear::Pending::default(), overlap: HashMap::new(), alias_last: (0, None), stand: standin::State::default(), cube_limits: HashMap::new(), surf_epoch: 0, homes: parking_lot::Mutex::new(guestsync::Homes::default()), counts: { let mut c = guestsync::Counts::default(); c.new_frame(); c }, readers: std::cell::RefCell::new(Vec::new()), syncs: [0; 3] }
    }

    /// Removes `lo..hi` from the proven fills (a write was recorded there).
    fn fills_subtract(&mut self, lo: u64, hi: u64) {
        if self.fills.is_empty() {
            return;
        }
        let mut out = Vec::with_capacity(self.fills.len() + 1);
        for &(a, b, v) in &self.fills {
            if b <= lo || a >= hi {
                out.push((a, b, v));
                continue;
            }
            if a < lo {
                out.push((a, lo, v));
            }
            if b > hi {
                out.push((hi, b, v));
            }
        }
        self.fills = out;
    }

    /// A recorded write through the surface at `base` of `extent` (levels and layers; None: not named) leaves a proven fill of
    /// the bytes it reached standing only around them: the surface's whole memory for an extent not named or one the layout does
    /// not give (`Entry::reach`), else the spans of the levels and layers written (a superset of the bytes they cover, so
    /// never less than the write reached). A surface with no range or none held: nothing. Cost: nothing while no fill is held,
    /// else one span per layer written and one pass over the held fills for each.
    fn fills_subtract_written(&mut self, base: u64, extent: Extent) {
        if self.fills.is_empty() {
            return;
        }
        let Some(e) = self.surfaces.get(&base) else { return };
        let Some((b, l)) = e.range else { return };
        match e.reach(extent) {
            Reach::Unknown => self.fills_subtract(b, b + l),
            Reach::Spans(spans) => {
                for (lo, hi) in spans {
                    self.fills_subtract(lo, hi);
                }
            }
        }
    }

    /// Notes `lo..hi` filled with `byte` (over whatever was proven there before).
    fn fills_add(&mut self, lo: u64, hi: u64, byte: u8) {
        self.fills_subtract(lo, hi);
        self.fills.push((lo, hi, byte));
        self.fills.sort();
        let mut merged: Vec<(u64, u64, u8)> = Vec::with_capacity(self.fills.len());
        for &f in &self.fills {
            match merged.last_mut() {
                Some(l) if l.2 == f.2 && f.0 <= l.1 => l.1 = l.1.max(f.1),
                _ => merged.push(f),
            }
        }
        self.fills = merged;
    }

    /// The byte a proven fill still holds over all of `lo..hi`.
    fn fill_over(&self, lo: u64, hi: u64) -> Option<u8> {
        fill_in(&self.fills, lo, hi)
    }

    fn fill_line(&mut self, line: String) {
        if self.fill_lines.len() < 96 && !self.fill_lines.contains(&line) {
            self.fill_lines.push(line);
        }
    }

    /// Every layer of the surface at `base` (first, count): one when the store holds none.
    fn whole_layers(&self, base: u64) -> (u32, u32) {
        (0, self.surfaces.get(&base).map_or(1, |e| e.layers))
    }

    fn facts(&self, base: u64) -> Option<SurfaceFacts> {
        let e = self.surfaces.get(&base)?;
        Some(SurfaceFacts { made: e.made, format: e.format, width: e.width, height: e.height, levels: e.levels, layers: e.layers, sw_mode: e.sw_mode, volume: e.volume, written: self.wrote(base, e) })
    }

    /// The base of the image whose memory `base` is: the depth image's own base for its stencil plane, else `base`.
    fn canon(&self, base: u64) -> u64 {
        match self.stencil_of.get(&base) {
            Some(d) if self.surfaces.contains_key(d) => *d,
            _ => base,
        }
    }

    /// Whether the image `e` at `base` was fetched for writing, or a writer of it refused or skipped, in this frame, or
    /// recorded work of an earlier frame wrote it (the save of a later frame is the authority on the rest: a parked image
    /// that comes back goes through `touch`, which keeps it only when the save still proves its bytes).
    fn wrote(&self, base: u64, e: &Entry) -> bool {
        any_level(&self.ledger.attempted, base) || e.native_made || e.prior_shape_wrote
    }

    /// The family and parked facts [`reshape_of`] decides on for `base`; None when no image is held there.
    fn reshape_facts(&self, base: u64) -> Option<(HeldShape, Vec<(Family, bool)>)> {
        let e = self.surfaces.get(&base)?;
        // `recorded`: the latest writers of the held shape ran. A refused or skipped writer since the last recorded write (the
        // ledger's `refused` rows, which a recorded write clears) left bytes nobody proves, whatever shape it wrote: a read of
        // another shape then is of unproven contents, which that writer's refusal names (`reshape_of`), not a cross-format read
        // of recorded bytes.
        let held = HeldShape { family: family_of(e), stencil: e.aspect.contains(vk::ImageAspectFlags::STENCIL), wrote: self.wrote(base, e), recorded: held_recorded(any_layer(&self.ledger.recorded, base), e.native_made, any_layer(&self.ledger.refused, base)) };
        let parked = self.parked.get(&base).map(|v| v.iter().map(|p| (family_of(&p.e), p.shadowed)).collect()).unwrap_or_default();
        Some((held, parked))
    }

    /// Parks the image at `base` with its ledger rows. A writer of it overwrote the memory of every image parked before.
    fn park_current(&mut self, base: u64) {
        let wrote = self.surfaces.get(&base).is_some_and(|e| self.wrote(base, e));
        let Some(cur) = self.surf_remove(&base) else { return };
        let rows = self.ledger.take_rows(base);
        let list = self.parked.entry(base).or_default();
        if wrote {
            for p in list.iter_mut() {
                p.shadowed = true;
            }
        }
        list.push(Parked { e: cur, rows, shadowed: false });
    }

    /// Makes the base hold the image the request needs (see [`reshape_of`]): `Ok(Some(unproven))` when a new image is to be
    /// made now (the base holds none; the caller makes it and calls [`NativeImages::unprove`] when `unproven`).
    fn reshape(&mut self, base: u64, ask: &AskedShape) -> Result<Option<bool>, &'static str> {
        let Some(e) = self.surfaces.get(&base) else {
            if self.parked.get(&base).is_some_and(|parked| parked.iter().any(|p| p.shadowed || p.e.native_made || p.e.prior_shape_wrote || !p.rows.attempted.is_empty())) {
                return Err(name::SURFACE_ALIAS);
            }
            return Ok(None);
        };
        if family_of(e) == ask.family || (ask.plane_of_held && !ask.write) {
            return Ok(None);
        }
        // Two shapes bound for writing by one command would both report their writes to the same ledger row.
        if ask.write && e.bound_writer == Some((self.frame_no, self.ledger.cmd)) {
            return Err(name::SURFACE_ALIAS);
        }
        let Some((held, parked)) = self.reshape_facts(base) else { return Ok(None) };
        match reshape_of(&held, ask, &parked) {
            Reshape::Keep => Ok(None),
            Reshape::Refuse => {
                Err(name::SURFACE_ALIAS)
            }
            Reshape::Restore(i) => {
                let p = self.parked.get_mut(&base).map(|v| v.remove(i)).ok_or(name::SURFACE_ALIAS)?;
                self.ledger.log_removal(base, "reshape Restore: park_current took the held image's rows, the parked image's rows put back".to_string());
                self.park_current(base);
                self.ledger.put_rows(base, p.rows);
                self.surf_insert(base, p.e);
                Ok(None)
            }
            Reshape::Replace(i) => {
                if let Some(p) = self.parked.get_mut(&base).map(|v| v.remove(i)) {
                    self.bury(p.e);
                }
                self.ledger.log_removal(base, "reshape Replace: park_current took the held image's rows (the new image is unproven)".to_string());
                self.park_current(base);
                Ok(Some(true))
            }
            Reshape::New { unproven } => {
                self.ledger.log_removal(base, format!("reshape New (unproven {unproven}): park_current took the held image's rows"));
                self.park_current(base);
                Ok(Some(unproven))
            }
        }
    }

    /// Create a new interpretation. If Vulkan creation fails, put back the image and write rows the reshape parked.
    fn create_reshaped(&mut self, io: &mut Io<'_>, plan: Plan, reshaped: Option<bool>) -> Result<(), &'static str> {
        let base = plan.base;
        if let Err(why) = self.create(io, plan) {
            if reshaped.is_some() {
                if let Some(p) = self.parked.get_mut(&base).and_then(Vec::pop) {
                    self.ledger.put_rows(base, p.rows);
                    self.surf_insert(base, p.e);
                }
            }
            return Err(why);
        }
        if reshaped == Some(true) {
            // A fill during creation cannot certify bytes after the preceding shape's writer.
            self.ledger.log_removal(base, "create_reshaped(Replace): take_rows after the creation, the new image unproven".to_string());
            self.ledger.take_rows(base);
            self.unprove(base);
        } else if !self.ledger.is_recorded(base) {
            // Made from the save over bytes another surface's writer wrote: the save does not hold them (the subresources those
            // writers reached; every one where a writer's extent is not known).
            if let Some(marks) = self.marks_at_creation(base) {
                self.apply_marks(base, marks);
            }
        }
        self.early_readers_named(io, base);
        Ok(())
    }

    /// The image just made at `base` holds memory another shape's writer wrote: until a recorded write, its contents are
    /// unproven (a read of it is `image_contents_unproven`, a draw's destination read names it).
    fn unprove(&mut self, base: u64) {
        let mut pushed = false;
        if let Some(e) = self.surfaces.get_mut(&base) {
            e.created_holes = true;
            e.prior_shape_wrote = true;
            if e.made != Made::Texture && !e.pending.iter().any(|n| n == hole::IMAGE_CONTENTS_UNPROVEN) {
                e.pending.push(hole::IMAGE_CONTENTS_UNPROVEN.to_string());
                pushed = true;
            }
        }
        if self.ledger.log_on {
            let m = self.surfaces.get(&base).map(|e| e.made);
            self.ledger.log_removal(base, format!("unprove (new shape over written memory): made {m:?} pending image_contents_unproven added {pushed}; created_holes now true"));
        }
    }

    /// A recorded write or fill of `lo..hi` happened: the memory of every parked image over it is no longer theirs.
    fn shadow_parked(&mut self, lo: u64, hi: u64) {
        for p in self.parked.values_mut().flatten() {
            if p.e.range.is_some_and(|(b, l)| b < hi && lo < b + l) {
                p.shadowed = true;
            }
        }
    }

    /// Takes the surface at `base` out of the store (its handles stay known to the recorder until the store goes).
    fn retire(&mut self, base: u64) {
        if let Some(old) = self.surf_remove(&base) {
            // The surface's views take their table slots (and keys) out: a slot is handed out again only after the
            // fence of the last frame that used it (`bindless::Slots`).
            if let Some(mut table) = super::bindless::existing() {
                for v in old.views.values() {
                    table.release_view(*v);
                }
            }
            self.bury(old);
        }
        self.stencil_of.retain(|_, d| *d != base);
    }

    /// A surface made in an earlier frame of a session, asked for the first time in this one: kept, kept named, or
    /// replaced by a new one made from the save (see [`first_touch`]). `metadata`: this frame's registers say its contents
    /// are DCC or HTILE metadata, which native does not use (the save cannot give them either).
    fn touch(&mut self, io: &mut Io<'_>, base: u64, same_spec: bool, metadata: bool) {
        let Some(e) = self.surfaces.get(&base) else { return };
        if e.touched == self.frame_no {
            return;
        }
        // A surface of an earlier frame whose whole memory a recorded dispatch filled since: made again (cleared).
        let refilled = !metadata && !e.metadata && e.range.is_some_and(|(b, l)| self.fill_over(b, b + l).is_some_and(|byte| fill_clear_value(e.format, byte).is_ok()));
        let layers: Vec<Layer> = (0..e.layers as u64)
            .map(|l| match (metadata, e.slice) {
                (false, Some(size)) => {
                    let r = GuestRange { base: base + l * size, len: size };
                    classify_layer(io.arena.save_hole(r), io.arena.locate(r).is_ok())
                }
                _ => Layer::Gpu,
            })
            .collect();
        let facts = TouchFacts { same_spec, native_made: e.native_made, saved_gpu: e.saved_gpu, layers: &layers, created_holes: e.any_created_holes(), stale: e.stale, incomplete: e.incomplete };
        let verdict = if refilled { Touch::Replace } else { first_touch(&facts) };
        let slot = match verdict {
            Touch::Keep => 0,
            Touch::KeepNamed => 1,
            Touch::Replace => 2,
        };
        self.touches[slot] += 1;
        if facts.native_made {
            self.touches_native[slot] += 1;
        }
        match verdict {
            Touch::Replace => self.retire(base),
            t => {
                let frame_no = self.frame_no;
                let Some(e) = self.surfaces.get_mut(&base) else { return };
                e.touched = frame_no;
                e.pending.clear();
                e.deferred.clear();
                if t == Touch::KeepNamed {
                    e.pending.push(name::CARRY_INCOMPLETE.to_string());
                }
            }
        }
    }

    /// Replay test tool (`--dump-image`): from now on the ledger keeps which commands wrote each level and layer. Set before
    /// the first frame; the store behaves the same with it on or off.
    pub fn log_writers(&mut self) {
        self.ledger.log_on = true;
        self.ledger.cmd = Unrun::NO_CMD;
    }

    /// Frees the staging buffers of uploads whose submit has completed.
    pub fn release_staging(&mut self) {
        let c = ctx();
        let (mut bytes, mut n) = (0, 0);
        for s in self.staging.drain(..) {
            bytes += s.bytes;
            n += 1;
            unsafe {
                c.device.destroy_buffer(s.buffer, None);
                c.device.free_memory(s.memory, None);
            }
        }
        self.staging_bytes = 0;
        super::memstat::freed(bytes, n);
    }

    /// A buffer the recorded work reads or writes: held until a submit has completed.
    fn hold(&mut self, kind: super::memstat::Kind, buffer: vk::Buffer, memory: vk::DeviceMemory, bytes: u64) {
        super::memstat::held(kind, bytes);
        self.staging_bytes += bytes;
        self.staging.push(Staging { buffer, memory, bytes });
    }

    /// A device buffer of at least `bytes` for a copy that goes through a buffer (a depth plane to a colour image and back: the
    /// texel layouts differ, so Vulkan has no image to image copy for it). One buffer serves every such copy of the frame, as
    /// large as the largest so far: a copy waits for the earlier one that read it (the barrier below), where a buffer a copy was
    /// held until the frame's end made a frame of many copies as large as all of them together. A larger one replaces it and the
    /// old one goes with the other buffers held until a submit has completed.
    fn scratch_for(&mut self, io: &mut Io<'_>, bytes: u64) -> Result<vk::Buffer, String> {
        let c = ctx();
        if let Some((buffer, _, size)) = self.scratch {
            if size >= bytes {
                // Vulkan spec, "Synchronization": a write after a read needs an execution dependency; the earlier copy out of the
                // buffer is a transfer read, this one a transfer write.
                let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                unsafe { c.device.cmd_pipeline_barrier(io.rec.cmd(), vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[barrier], &[], &[]) };
                return Ok(buffer);
            }
        }
        let size = bytes.next_multiple_of(16 << 20);
        let (buffer, memory) = c.device_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)?;
        if let Some((b, m, old)) = self.scratch.replace((buffer, memory, size)) {
            self.hold(super::memstat::Kind::PlaneCopy, b, m, old);
        }
        Ok(buffer)
    }

    /// A surface taken out of the store: kept until the store goes (the recorder still knows its handles).
    fn bury(&mut self, e: Entry) {
        let bytes = u64::from(e.width) * u64::from(e.height) * u64::from(e.layers) * u64::from(old::texel_bytes(e.format));
        super::memstat::made(super::memstat::Kind::Retired, bytes);
        self.graveyard.push(e);
    }

    /// The image behind a guest base (read back, copies).
    pub fn image_at(&self, base: u64) -> Option<(vk::Image, vk::Format, vk::ImageAspectFlags)> {
        self.surfaces.get(&base).map(|e| (e.image, e.format, e.aspect))
    }

    /// The frame-start holes of the target at `base` (the pattern it was made with: unproven contents, DCC, HTILE,
    /// stencil), each with the surface's whole area. Lane B names them when its draw reads the target's old contents.
    pub fn start_holes(&self, base: u64) -> Vec<Hole> {
        let Some(e) = self.surfaces.get(&base) else { return Vec::new() };
        if self.ledger.log_on && !e.pending.is_empty() {
            // Replay test tool (`--dump-image`): a draw that reads a target's old contents asked for its start holes.
            let c = if self.ledger.cmd == Unrun::NO_CMD { "no command".to_string() } else { super::compute::cmd_name(self.ledger.cmd) };
            let mut m = self.ledger.checks.borrow_mut();
            let v = m.entry(base).or_default();
            let what = format!("start_holes asked (a draw reading the target's old contents): pending {:?}", e.pending);
            if v.len() < 64 && !v.last().is_some_and(|l| l.ends_with(&what)) {
                v.push(format!("{c}: {what}"));
            }
        }
        e.pending.iter().map(|n| Hole { name: n.clone(), addr: base, at: None, area: Some(Area { surface: base, x: 0, y: 0, w: e.width, h: e.height }), detail: None }).collect()
    }

    /// Guest bases of every surface made so far, in address order.
    pub fn bases(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.surfaces.keys().copied().collect();
        v.sort();
        v
    }

    /// A sampler from the S# and the recipe's compare flag (the seam's `sampler` has no flag: it passes false).
    pub fn sampler_cmp(&mut self, s: &[u32; 4], compare: bool) -> Result<vk::Sampler, &'static str> {
        self.sampler_inner(s, compare, rres_sampler::SampleUses::default())
    }

    fn sampler_inner(&mut self, s: &[u32; 4], compare: bool, uses: rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        let border = uses.border_dst_sel;
        if let Some(&v) = self.samplers.get(&(*s, compare, border)) {
            return Ok(v);
        }
        let c = ctx();
        let caps = SamplerCaps { mirror_once: crate::gpu::vk::mirror_clamp(), max_lod_bias: c.limits.max_sampler_lod_bias, max_anisotropy: c.limits.max_sampler_anisotropy, anisotropy: crate::gpu::vk::sampler_anisotropy(), non_seamless: crate::gpu::vk::non_seamless_cube() };
        let spec = rres_sampler::decode_for(*s, compare, caps, uses).map_err(|r| {
            self.last_sampler_field = r.field;
            rres_sampler::refusal_name(r)
        })?;
        // A state made before (another word set, the same Vulkan sampler): no new object.
        if let Some(&v) = self.sampler_states.get(&(spec, border)) {
            self.samplers.insert((*s, compare, border), v);
            return Ok(v);
        }
        // Vulkan spec, `VkPhysicalDeviceLimits::maxSamplerAllocationCount`: "the maximum number of sampler objects, as created by
        // vkCreateSampler, which can simultaneously exist on a device". A state past it is refused by name, never given a near sampler.
        if self.sampler_states.len() as u64 >= u64::from(c.limits.max_sampler_allocation_count) {
            return Err(name::SAMPLER_ALLOCATION_LIMIT);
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
            });
        }
        // The border colour's remapping from the T# DST_SEL (`StageIo::uses_of`): the view's own components (Vulkan,
        // VkSamplerBorderColorComponentMappingCreateInfoEXT: "a remapping from components of the border color to components of the vector
        // returned by shader image instructions"; `srgb`: the sampler is combined with an image view of an sRGB encoded format).
        let mut mapping;
        let ci = if spec.border == rres_sampler::Border::OpaqueBlack && dst != 0xfac {
            if !crate::gpu::vk::border_color_swizzle() {
                return Err(name::BORDER_SWIZZLE_UNSUPPORTED);
            }
            let comps = swizzle_of(dst).ok_or(name::TEXTURE_DST_SEL)?;
            mapping = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default().components(comps).srgb(srgb);
            ci.push_next(&mut mapping)
        } else {
            ci
        };
        let sampler = unsafe { c.device.create_sampler(&ci, None) }.map_err(|e| {
            crate::warn!("native images: vkCreateSampler: {e}");
            name::IMAGE_CREATE
        })?;
        self.sampler_states.insert((spec, border), sampler);
        self.samplers.insert((*s, compare, border), sampler);
        Ok(sampler)
    }

    /// Whether the device creates a 2D optimal-tiling image of `format` and `usage` with `CUBE_COMPATIBLE` at the plan's size and
    /// layer count. Vulkan spec, `vkGetPhysicalDeviceImageFormatProperties`: it returns `VK_ERROR_FORMAT_NOT_SUPPORTED` "if the
    /// combination of parameters is not supported by the implementation for use in vkCreateImage", and its `maxExtent` and
    /// `maxArrayLayers` bound the image (VkImageCreateInfo valid usage: `extent.width` and `arrayLayers` must not exceed them
    /// for the flags used). The answer is kept by format and usage: one driver call the first time a cube-compatible image of
    /// the pair is made, none after.
    fn cube_supported(&mut self, format: vk::Format, usage: vk::ImageUsageFlags, p: &Plan) -> bool {
        let c = ctx();
        let limits = *self.cube_limits.entry((format.as_raw(), usage.as_raw())).or_insert_with(|| {
            unsafe { c.instance.get_physical_device_image_format_properties(c.pdev, format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::CUBE_COMPATIBLE) }
                .ok()
                .map(|f| (f.max_extent.width.min(f.max_extent.height), f.max_array_layers, f.max_mip_levels))
        });
        limits.is_some_and(|(extent, layers, mips)| p.width <= extent && p.height <= extent && p.layers <= layers && p.levels <= mips)
    }

    fn usage_of(format: vk::Format, depth: bool) -> vk::ImageUsageFlags {
        let c = ctx();
        let f = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features;
        let mut u = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        if depth {
            return u | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        }
        if f.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
            u |= vk::ImageUsageFlags::STORAGE;
        }
        if f.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) && !is_compressed(format) {
            u |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        u
    }

    /// Makes the image and fills it: clear and upload recorded through `io.rec`, holes named through `io.holes`.
    fn create(&mut self, io: &mut Io<'_>, p: Plan) -> Result<(), &'static str> {
        let (entry, cleared, _) = self.build(io, &p, true)?;
        // `--compare-gimg` only (the recorder's default does nothing): the frame-start contents, before any command writes the image.
        if !entry.volume {
            io.rec.frame_start_snapshot(p.base, entry.image, entry.format, entry.aspect, entry.width, entry.height, entry.levels, entry.layers);
        }
        self.surf_insert(p.base, entry);
        if cleared {
            // A clear of the whole surface wrote every level: the one per-level ledger records them all.
            self.ledger.record_levels(p.base, 0, p.levels.saturating_sub(1), (0, p.layers));
        }
        self.link_overlaps(p.base);
        Ok(())
    }

    /// [`NativeImages::create`] without taking the surface into the store: the entry, whether a recorded fill made it by a
    /// clear, and (with `name_holes` false: a `--run-all` stand-in's image) the names of the holes it was made with, which the
    /// caller notes as reasons of its command instead of naming them as holes of the frame.
    fn build(&mut self, io: &mut Io<'_>, p: &Plan, name_holes: bool) -> Result<(Entry, bool, Vec<String>), &'static str> {
        let c = ctx();
        let store_only = std::mem::take(&mut self.store_only_maker);
        let depth = old::is_depth(p.format);
        let aspect = old::aspects(p.format);
        let usage = if p.volume { Self::usage_of(p.format, depth) & !vk::ImageUsageFlags::COLOR_ATTACHMENT } else { Self::usage_of(p.format, depth) };
        // `CUBE_COMPATIBLE` is asked for only where the device supports the format and usage with it. A cube T# that cannot have
        // it is refused by name; a square array that only could be read as a cube is made without it, and a cube view of it is
        // refused by the same name (`view_in`).
        let cube_ok = cube_compatible(&p) && self.cube_supported(p.format, usage, &p);
        if p.cube && !cube_ok {
            return Err(name::IMAGE_CUBE_UNSUPPORTED);
        }
        let ci = vk::ImageCreateInfo::default()
            .flags(if cube_ok { vk::ImageCreateFlags::CUBE_COMPATIBLE } else { vk::ImageCreateFlags::empty() })
            .image_type(if p.volume { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
            .format(p.format)
            .extent(vk::Extent3D { width: p.width, height: p.height, depth: p.depth })
            .mip_levels(p.levels)
            .array_layers(p.layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { c.device.create_image(&ci, None) }.map_err(|e| {
            crate::warn!("native images: vkCreateImage {:?} {}x{} lv{} x{}: {e}", p.format, p.width, p.height, p.levels, p.layers);
            name::IMAGE_CREATE
        })?;
        let memory = match c.alloc(unsafe { c.device.get_image_memory_requirements(image) }, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            Ok(m) => m,
            Err(e) => {
                crate::warn!("native images: image memory: {e}");
                unsafe { c.device.destroy_image(image, None) };
                return Err(name::IMAGE_CREATE);
            }
        };
        if let Err(e) = unsafe { c.device.bind_image_memory(image, memory, 0) } {
            crate::warn!("native images: bind image memory: {e}");
            unsafe {
                c.device.destroy_image(image, None);
                c.device.free_memory(memory, None);
            }
            return Err(name::IMAGE_CREATE);
        }
        let (range, slice) = match &p.layout {
            Ok(l) => (Some((p.base, l.slice_size * p.layers as u64)), Some(l.slice_size)),
            Err(_) => (None, None),
        };
        // The extent of a layout that refused only as `detile_slice_xor_unmodeled`: enough to say whether one byte fills
        // the whole surface, since a surface whose every byte is one value reads the same under any address order.
        let free = p.slice_extent.map(|sz| ((p.base, sz * p.layers as u64), sz));
        // Memory a recorded dispatch filled with one byte over the surface's whole extent: the clear value that byte
        // means in the format, recorded instead of an upload (nothing of the save or the hole pattern is in it).
        let fill_byte = match range.or(free.map(|f| f.0)) {
            Some((base, len)) if p.start_hole.is_none() && p.dcc_clear.is_none() => match (p.skip_layers, slice) {
                (0, _) => self.fill_over(base, base + len),
                (n, Some(sl)) if (n as u64) * sl < len => self.fill_over(base + n as u64 * sl, base + len),
                _ => None,
            },
            _ => None,
        };
        let filled_with = if p.dcc_clear.is_some() { p.dcc_clear } else { match fill_byte.map(|b| (b, fill_clear_value(p.format, b))) {
            Some((b, Ok(v))) => {
                self.fill_line(format!("fill byte {b:#04x}: surface {:#x} {:?} made by a clear", p.base, p.format));
                Some(v)
            }
            Some((b, Err(why))) => {
                self.fill_line(format!("fill byte {b:#04x}: surface {:#x} {:?} made from the save, not cleared ({why})", p.base, p.format));
                None
            }
            None => None,
        } };
        let names = match filled_with {
            Some(value) => {
                io.rec.image_use(image, aspect, Use::TransferDst);
                let cmd = io.rec.cmd();
                let mut range = full_range(aspect, p.levels, p.layers);
                if p.dcc_clear.is_none() && p.skip_layers > 0 {
                    // The layers a copy overwrites after this are not cleared.
                    range.base_array_layer = p.skip_layers;
                    range.layer_count = p.layers - p.skip_layers;
                }
                unsafe { c.device.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[range]) };
                Ok((Vec::new(), None))
            }
            None => {
                let arena: &dyn Arena = io.arena;
                let stencil = if depth && p.stencil_hole { saved_stencil(arena, p) } else { None };
                self.fill(io, image, p, aspect, depth, stencil)
            }
        };
        let (names, uploaded) = match names {
            Ok(n) => n,
            Err(e) => {
                unsafe {
                    c.device.destroy_image(image, None);
                    c.device.free_memory(memory, None);
                }
                return Err(e);
            }
        };
        // The stencil plane came from the save's texels (`saved_stencil`): it is no hole.
        let stencil_taken = depth && p.stencil_hole && !names.iter().any(|n| n == name::TARGET_STENCIL);
        // A surface a recorded fill made by a clear is whole; else the upload's interval (the ledger proves the rest).
        let filled = if filled_with.is_some() {
            (0, p.levels.saturating_sub(1))
        } else if let Some(all) = uploaded.filter(|_| names.is_empty()) {
            // The saved image was the whole chain: every level it holds was uploaded.
            all
        } else {
            filled_interval(p.view.as_ref().map(|v| (v.base_level, v.last_level)), p.layout.is_ok(), p.start_hole.is_some(), !names.is_empty(), p.levels)
        };
        // Made whole from the GPU texels the save holds (`first_upload_range` took them: a depth image's plane is another rule).
        let saved_gpu = p.made != Made::Depth && uploaded.is_some() && filled_with.is_none() && p.start_hole.is_none() && names.is_empty();
        // The texels are the session's start, and a command of an earlier frame that did not run may have written the surface since:
        // what it holds is the save's texels where nothing wrote it, so it is made as the save's, and named `carry_incomplete`.
        let had_holes = !names.is_empty();
        let carry_dirty = uploaded.is_some() && filled_with.is_none() && p.start_hole.is_none() && !had_holes && match &p.layout {
            Ok(l) => io.arena.gpu_image_dirty(GuestRange { base: p.base, len: l.slice_size.saturating_mul(p.layers as u64) }),
            Err(_) => false,
        };
        let mut named_any = false;
        let mut unnamed: Vec<String> = Vec::new();
        let mut deferred: Vec<String> = Vec::new();
        let pending = if p.made == Made::Texture {
            // A texture is made by its first read: its holes are named now. The holes of the old bytes of an image a store-only view
            // makes are named by the first read that reaches what no recorded write covers (`defer_start_holes`); the ledger names
            // `read_before_write` for such a read from the creation on, as it did when the hole was named here.
            named_any = !names.is_empty();
            let read_before_write = names.iter().any(|n| n == hole::READ_BEFORE_WRITE);
            if name_holes {
                let layout_name = p.layout.as_ref().err().map(|r| r.name());
                let (now, held) = defer_start_holes(names, store_only, layout_name);
                deferred = held;
                if read_before_write {
                    self.ledger.named.insert(p.base);
                }
                for n in now {
                    io.holes.hole(Hole { name: n, addr: p.base, at: None, area: Some(Area { surface: p.base, x: 0, y: 0, w: p.width, h: p.height }), detail: None });
                }
            } else {
                unnamed = defer_dcc_hole(names, store_only);
            }
            Vec::new()
        } else if carry_dirty {
            vec![name::CARRY_INCOMPLETE.to_string()]
        } else {
            names
        };
        let created_holes = if p.made == Made::Texture { named_any } else { had_holes };
        Ok((
            Entry {
                image,
                memory,
                format: p.format,
                width: p.width,
                height: p.height,
                levels: p.levels,
                layers: p.layers,
                sw_mode: p.sw_mode,
                depth: p.depth,
                volume: p.volume,
                aspect,
                made: p.made,
                views: HashMap::new(),
                last: None,
                bound_writer: None,
                pending,
                deferred,
                filled,
                metadata: p.start_hole.is_some(),
                touched: self.frame_no,
                native_made: false,
                cube_ok,
                created_holes,
                alias_holes: AliasHoles::default(),
                prior_shape_wrote: false,
                stale: false,
                incomplete: carry_dirty,
                saved_gpu,
                range: range.or(free.filter(|_| filled_with.is_some()).map(|f| f.0)),
                slice: slice.or(free.filter(|_| filled_with.is_some()).map(|f| f.1)),
                slice_extent: p.slice_extent,
                stencil: None,
                layout: p.layout.clone(),
                stencil_hole: p.stencil_hole && !stencil_taken,
                stencil_fill: None,
                stencil_absorbed: false,
                stencil_tiled: false,
                stencil_sw_mode: 0,
            },
            filled_with.is_some(),
            unnamed,
        ))
    }

    /// Names the deferred frame-start holes of the texture at `image` (made by a store-only view, `defer_start_holes`) once, when
    /// a read of the levels `lo..=hi` and `layers` (through `key`) reaches a (level, layer) the ledger finds unproven: nothing
    /// that ran wrote it and a refused or skipped writer or the hole pattern is what it holds. A read of what a recorded write
    /// covers names nothing. Cost: nothing for an image with no deferred holes; for one, a ledger lookup per level and layer
    /// of the read, once per bind of a read of it.
    fn name_deferred_holes(&mut self, io: &mut Io<'_>, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let Some((names, w, h)) = self.take_deferred_holes(image, key, lo, hi, layers) else { return };
        for n in names {
            io.holes.hole(Hole { name: n, addr: image, at: None, area: Some(Area { surface: image, x: 0, y: 0, w, h }), detail: None });
        }
    }

    /// The deferred holes `name_deferred_holes` names (taken: each is named once) and the image's size, or None when the read
    /// reaches only what the ledger proves or the image has none.
    fn take_deferred_holes(&mut self, image: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(Vec<String>, u32, u32)> {
        let e = self.surfaces.get(&image)?;
        if e.deferred.is_empty() || self.ledger.unproven_of(image, key, lo, hi, layers, e.holes(), e.incomplete).is_none() {
            return None;
        }
        let e = self.surfaces.get_mut(&image)?;
        Some((std::mem::take(&mut e.deferred), e.width, e.height))
    }

    /// Notes which other surfaces share guest bytes with the surface at `base` (its range against theirs): the base of a
    /// surface that another shape's bytes lie in is not the base of those bytes' image. Cost: once per image made, one
    /// pass over the surfaces.
    fn link_overlaps(&mut self, base: u64) {
        if let Some(old) = self.overlap.remove(&base) {
            for b in old {
                if let Some(v) = self.overlap.get_mut(&b) {
                    v.retain(|x| *x != base);
                }
            }
        }
        let Some((lo, len)) = self.surfaces.get(&base).and_then(|e| e.range) else { return };
        let hi = lo.saturating_add(len);
        let partners: Vec<u64> = self.surfaces.iter().filter(|(b, e)| **b != base && e.range.is_some_and(|(rb, rl)| rb < hi && lo < rb.saturating_add(rl))).map(|(b, _)| *b).collect();
        for b in &partners {
            self.overlap.entry(*b).or_default().push(base);
        }
        if !partners.is_empty() {
            self.overlap.insert(base, partners);
        }
    }

    /// The image at `base` shares bytes another surface's write changed: its contents are unproven (a read of it is
    /// `image_contents_unproven`) until a write of its own is recorded. It is not a same-base shape change, so its own
    /// base's reshape rule still sees the image as it was.
    fn unprove_shared(&mut self, base: u64) {
        let mut pushed = false;
        if let Some(e) = self.surfaces.get_mut(&base) {
            e.created_holes = true;
            if e.made != Made::Texture && !e.pending.iter().any(|n| n == hole::IMAGE_CONTENTS_UNPROVEN) {
                e.pending.push(hole::IMAGE_CONTENTS_UNPROVEN.to_string());
                pushed = true;
            }
        }
        if self.ledger.log_on {
            let m = self.surfaces.get(&base).map(|e| e.made);
            let partners: Vec<String> = self.overlap.get(&base).map(|ps| ps.iter().map(|b| format!("{b:#x}(wrote {})", self.surfaces.get(b).is_some_and(|e| self.wrote(*b, e)))).collect()).unwrap_or_default();
            self.ledger.log_removal(base, format!("unprove_shared: made {m:?} pending image_contents_unproven added {pushed}; created_holes now true (whole image); overlap partners {partners:?}"));
        }
    }

    /// Whether the guest range holds bytes a recorded command wrote and every one of those bytes was written again by a skipped
    /// command (`voided`).
    fn voided_over(&self, arena: &dyn Arena, base: u64, len: u64) -> bool {
        let pieces = arena.gpu_written_pieces(GuestRange { base, len });
        !pieces.is_empty() && pieces.iter().all(|&(a, b)| self.voided.covers(a, b))
    }

    /// The first contents of a new image: the proven bytes of each layer detiled, the hole pattern under everything
    /// that is not proven, the holes named.
    fn fill(&mut self, io: &mut Io<'_>, image: vk::Image, p: &Plan, aspect: vk::ImageAspectFlags, depth: bool, stencil: Option<&SavedTexels>) -> Result<(Vec<String>, Option<(u32, u32)>), &'static str> {
        let mut names: BTreeSet<String> = BTreeSet::new();
        let (mut staging, mut regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
        let mut done: BTreeSet<u32> = BTreeSet::new();
        let mut uploaded: Option<(u32, u32)> = None;
        let mut device_copies: Vec<(BufRef, vk::BufferImageCopy)> = Vec::new();
        let mut device_stage: Option<(vk::Buffer, Vec<Region>)> = None;
        match (&p.start_hole, &p.layout) {
            (Some(n), _) => {
                names.insert(n.to_string());
            }
            (None, Err(r)) => {
                names.insert(r.name().to_string());
            }
            (None, Ok(layout)) if self.voided_over(io.arena, p.base, layout.slice_size.saturating_mul(p.layers as u64)) => {
                // Every byte a recorded command wrote here a skipped command wrote after it: nothing the arena holds is the contents.
                names.insert(hole::READ_BEFORE_WRITE.to_string());
            }
            (None, Ok(layout)) => {
                (done, uploaded) = first_upload_range(p, layout, io.arena, &mut names, &mut staging, &mut regions);
                // The zero the upload kept under a non-resident span: later uses of this image answer for it (`prt_zero_filled`).
                let whole = GuestRange { base: p.base, len: layout.slice_size.saturating_mul(p.layers as u64) };
                if p.prt_zero && !done.is_empty() && io.arena.non_resident(whole) {
                    self.prt_zero_filled.insert(p.base);
                } else {
                    self.prt_zero_filled.remove(&p.base);
                }
                // Bytes the GPU wrote of a LINEAR surface are the image's rows as they stand: they go from the device's copy of
                // the memory into the image (`vkCmdCopyBufferToImage`), not through the CPU. Every other layer of memory the GPU wrote is
                // put in the image's order on the device first (`gpudetile.rs`), then copied.
                if names.contains(super::compute::refusal::DESC_GPU_WRITTEN_LOAD) {
                    names.remove(super::compute::refusal::DESC_GPU_WRITTEN_LOAD);
                    match linear_device_copies(io.arena, p, layout, &done) {
                        Some(copies) => {
                            for (layer, b, copy) in copies {
                                done.insert(layer);
                                device_copies.push((b, copy));
                            }
                        }
                        None => device_stage = self.device_layers(io, p, layout, &mut done, &mut names)?,
                    }
                }
            }
        }
        // Levels outside the view interval were not read: they stay the hole pattern (no view reaches them). The saved
        // image's upload of every level leaves none outside.
        let outside: Vec<u32> = match (&p.view, &p.layout) {
            (Some(v), Ok(_)) if p.start_hole.is_none() => (0..p.levels).filter(|m| *m < v.base_level || *m > v.last_level).filter(|m| uploaded.is_none_or(|(a, b)| *m < a || *m > b)).collect(),
            _ => Vec::new(),
        };
        let whole = done.len() as u32 == p.layers;
        // The stencil plane the old core's image held (`saved_stencil`): its bytes are the plane's contents, uploaded into the
        // stencil aspect after the depth plane (a stencil hole only when the save has no such texels).
        let mut stencil_regions: Vec<Region> = Vec::new();
        let stencil_open = p.stencil_hole && stencil.is_none();
        if let Some(t) = stencil {
            upload_saved(t, 0..=0, &mut staging, &mut stencil_regions);
        }
        if stencil_open {
            names.insert(name::TARGET_STENCIL.to_string());
        }
        let c = ctx();
        let range = full_range(aspect, p.levels, p.layers);
        io.rec.image_use(image, aspect, Use::TransferDst);
        let cmd = io.rec.cmd();
        let mut cleared = false;
        let partial = !outside.is_empty();
        if depth && (!whole || partial || stencil_open) || !depth && (!whole || partial) && !is_compressed(p.format) {
            // The pattern under what is not proven.
            if depth {
                unsafe { c.device.cmd_clear_depth_stencil_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearDepthStencilValue { depth: 0.5, stencil: 0 }, &[range]) };
            } else {
                let value = if is_int(p.format) { vk::ClearColorValue { uint32: [1, 0, 1, 1] } } else { vk::ClearColorValue { float32: [1.0, 0.0, 1.0, 1.0] } };
                unsafe { c.device.cmd_clear_color_image(cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[range]) };
            }
            cleared = true;
        } else if (!whole || partial) && is_compressed(p.format) {
            // A compressed format has no clear: its pattern is bytes, copied for the layers that did not upload and,
            // for the layers that did, for the levels outside the view.
            let bb = old::texel_bytes(p.format);
            for layer in 0..p.layers {
                if done.contains(&layer) {
                    compressed_hole_mips(p.width, p.height, outside.iter().copied(), layer, bb, &mut staging, &mut regions);
                } else {
                    compressed_hole_mips(p.width, p.height, 0..p.levels, layer, bb, &mut staging, &mut regions);
                }
            }
        }
        if cleared && (!regions.is_empty() || !device_copies.is_empty() || device_stage.is_some()) {
            // The clear and the copies both write the image.
            io.rec.image_use(image, aspect, Use::TransferDst);
        }
        for (b, copy) in &device_copies {
            io.rec.buffer_use(*b, Use::TransferSrc);
            unsafe { c.device.cmd_copy_buffer_to_image(io.rec.cmd(), b.buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, std::slice::from_ref(copy)) };
        }
        if !regions.is_empty() || !stencil_regions.is_empty() {
            let (buffer, memory, ptr) = c.host_buffer(staging.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
                crate::warn!("native images: staging {} bytes: {e}", staging.len());
                name::IMAGE_UPLOAD
            })?;
            unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), ptr, staging.len()) };
            self.hold(super::memstat::Kind::Upload, buffer, memory, staging.len() as u64);
            let copy_aspect = if depth { vk::ImageAspectFlags::DEPTH } else { aspect };
            let copies: Vec<vk::BufferImageCopy> = regions
                .iter()
                .map(|r| (r, copy_aspect))
                .chain(stencil_regions.iter().map(|r| (r, vk::ImageAspectFlags::STENCIL)))
                .map(|(r, aspect_mask)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(r.buffer_offset)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
                })
                .collect();
            unsafe { c.device.cmd_copy_buffer_to_image(io.rec.cmd(), buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
        }
        if let Some((buffer, regions)) = &device_stage {
            // The layers the device put in the image's order (`device_layers`): the same regions, from the device's staging buffer.
            let copy_aspect = if depth { vk::ImageAspectFlags::DEPTH } else { aspect };
            let copies: Vec<vk::BufferImageCopy> = regions
                .iter()
                .map(|r| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(r.buffer_offset)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: copy_aspect, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
                })
                .collect();
            unsafe { c.device.cmd_copy_buffer_to_image(io.rec.cmd(), *buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
        }
        if self.ledger.log_on && names.contains(name::PRT_NONRESIDENT_VALUE_UNPROVEN) {
            // Replay test tool: the images made with the hole, by format.
            *self.ledger.prt_images.entry(p.format.as_raw()).or_default() += 1;
        }
        Ok((names.into_iter().collect(), uploaded))
    }

    /// Whether memory two images hold has two homes: a recorded write through another image whose memory meets `[lo, hi)` that is
    /// not older than the buffer writes over the part it meets. The arena holds buffer writes only; each carries the stamp of its
    /// place in the recording order (`arena::write_stamp`), as does each image's latest write (`WriteLedger::latest`). An image write
    /// older than the buffer writes that cover its overlap with the range was overwritten by them: the device's copy is the one true
    /// contents there. Any other (newer, or over bytes no buffer wrote, or a buffer write of unknown extent) is `image_two_homes`.
    /// Cost: one pass over the surfaces, and for each that meets the range one walk of the arena's stamped writes inside the overlap,
    /// once per image made over written memory.
    fn two_homes(&self, arena: &dyn Arena, base: u64, lo: u64, hi: u64) -> bool {
        two_homes_among(self.surfaces.iter().filter_map(|(b, e)| e.range.map(|r| (*b, r))), &self.ledger.recorded, &self.ledger.latest, &|a, b, stamp| arena.gpu_written_newer(GuestRange { base: a, len: b - a }, stamp), base, lo, hi)
    }

    /// The layers of an image over memory the GPU wrote as a buffer that `done` lacks, put in the image's order on the device: one
    /// `gpudetile` dispatch per (mip, layer) from the arena's buffer into one device staging buffer (released at the frame's fence),
    /// recorded here; the regions to copy from it are returned. Each layer the rule cannot serve is named by its reason and stays out
    /// of `done` (`device_layer`, `two_homes`, `gpudetile::available`). A layer no buffer write touched keeps the name its own read gave.
    fn device_layers(&mut self, io: &mut Io<'_>, p: &Plan, layout: &NativeLayout, done: &mut BTreeSet<u32>, names: &mut BTreeSet<String>) -> Result<Option<(vk::Buffer, Vec<Region>)>, &'static str> {
        let mut layers: Vec<DeviceLayer> = Vec::new();
        for layer in (p.skip_layers..p.layers).filter(|l| !done.contains(l)) {
            let (lo, hi) = p.view.as_ref().map_or((0, layout.slice_size), |v| (v.lo, v.hi));
            let start = p.base + layer as u64 * layout.slice_size;
            if !io.arena.gpu_written(GuestRange { base: start + lo, len: hi - lo }) {
                continue;
            }
            if !super::gpudetile::available() {
                names.insert(name::IMAGE_GPU_DETILE_UNAVAILABLE.to_string());
                continue;
            }
            if self.two_homes(io.arena, p.base, start + lo, start + hi) {
                names.insert(name::IMAGE_TWO_HOMES.to_string());
                continue;
            }
            match device_layer(io.arena, p.base, layout, p.view.as_ref(), layer) {
                Ok(l) => layers.push(l),
                Err(n) => {
                    names.insert(n.to_string());
                }
            }
        }
        if layers.is_empty() {
            return Ok(None);
        }
        let c = ctx();
        let mut at = 0u64;
        for l in &mut layers {
            for (r, w) in &mut l.mips {
                r.buffer_offset = at;
                at += super::gpudetile::slot_bytes(w[7]);
            }
        }
        let (buffer, memory, addr) = c.device_buffer_addressed(at, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
            crate::warn!("native images: device staging {at} bytes: {e}");
            name::IMAGE_UPLOAD
        })?;
        self.hold(super::memstat::Kind::Upload, buffer, memory, at);
        let mut jobs = Vec::new();
        let mut regions = Vec::new();
        for l in &layers {
            io.rec.buffer_use(l.src, Use::Read);
            let src = c.buffer_address(l.src.buffer).wrapping_add(l.src.offset).wrapping_sub(l.lo);
            for (r, w) in &l.mips {
                jobs.push(super::gpudetile::Job { src, dst: addr + r.buffer_offset, words: *w });
                regions.push(*r);
            }
            done.insert(l.layer);
        }
        super::gpudetile::record(io.rec.cmd(), &jobs)?;
        Ok(Some((buffer, regions)))
    }

    fn view(&mut self, base: u64, key: ViewKey) -> Result<vk::ImageView, &'static str> {
        let e = self.surfaces.get_mut(&base).ok_or(name::IMAGE_CREATE)?;
        Self::view_in(e, base, key)
    }

    /// The view `key` of an entry's image, made once.
    fn view_in(e: &mut Entry, base: u64, key: ViewKey) -> Result<vk::ImageView, &'static str> {
        if let Some(&v) = e.views.get(&key) {
            return Ok(v);
        }
        // Vulkan spec, VkImageViewCreateInfo valid usage: a `CUBE` or `CUBE_ARRAY` view needs an image created with
        // `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`.
        if matches!(vk::ImageViewType::from_raw(key.ty), vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY) && !e.cube_ok {
            return Err(name::IMAGE_CUBE_UNSUPPORTED);
        }
        let comps = vk::ComponentMapping { r: vk::ComponentSwizzle::from_raw(key.comps[0]), g: vk::ComponentSwizzle::from_raw(key.comps[1]), b: vk::ComponentSwizzle::from_raw(key.comps[2]), a: vk::ComponentSwizzle::from_raw(key.comps[3]) };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(match key.purpose {
            Purpose::Sampled => vk::ImageUsageFlags::SAMPLED,
            Purpose::Storage => vk::ImageUsageFlags::STORAGE,
            Purpose::Color => vk::ImageUsageFlags::COLOR_ATTACHMENT,
            Purpose::Depth => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        });
        let ci = vk::ImageViewCreateInfo::default()
            .image(e.image)
            .view_type(vk::ImageViewType::from_raw(key.ty))
            .format(vk::Format::from_raw(key.format))
            .components(comps)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::from_raw(key.aspect), base_mip_level: key.levels.0, level_count: key.levels.1, base_array_layer: key.layers.0, layer_count: key.layers.1 })
            .push_next(&mut usage);
        // Vulkan VK_EXT_image_view_min_lod: `minLod` is the value that clamps the minimum LOD accessible by this view.
        let mut min_lod = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(key.min_lod as f32 / 256.0);
        let ci = if key.min_lod != 0 { ci.push_next(&mut min_lod) } else { ci };
        let v = unsafe { ctx().device.create_image_view(&ci, None) }.map_err(|er| {
            crate::warn!("native images: vkCreateImageView {key:?}: {er}");
            name::IMAGE_CREATE
        })?;
        e.views.insert(key, v);
        super::bindless::note_view(v, super::bindless::ViewInfo { image: e.image, base, levels: key.levels, layers: key.layers, aspect: key.aspect });
        Ok(v)
    }

    fn remember(&mut self, s: Surface, written: bool) -> Surface {
        if let Some(e) = self.surfaces.get_mut(&s.base) {
            if written {
                // Fetched for writing: not yet a write (`mark_written` is, once the work is recorded).
                if self.ledger.cmd != Unrun::NO_CMD {
                    e.bound_writer = Some((self.frame_no, self.ledger.cmd));
                }
                self.ledger.attempt(s.base);
            }
            if written || e.last.is_none() {
                e.last = Some(s);
            }
        }
        s
    }

    fn target(&mut self, io: &mut Io<'_>, t: TargetSpec, made: Made, meta: Option<MetaBind>, stencil: Option<GuestRange>) -> Result<Surface, &'static str> {
        let depth = made == Made::Depth;
        // A bind of another format or size over memory an image of this base holds: a native engine's own image of the shape.
        // The planes of a depth target are the memory an earlier read or write made a colour image of (R32 over the depth
        // plane, R8 over the stencil plane): the depth image replaces each (see `holds_depth_plane`, `holds_stencil_plane`).
        // An image only reads made is the save's own and the depth image is made from the save; a written one hands its
        // bytes over (`import_plane`, recorded after the depth image exists). The depth image has as many layers as the
        // larger of the read's and the target's. Any other held image of another shape is parked below by `reshape`.
        let mut layers = t.layers;
        let mut planes: Vec<(u64, PlaneOf, Entry)> = Vec::new();
        if depth {
            // An image of an earlier frame meets this frame's save first (`touch`): it may be replaced by a fresh one.
            if self.facts(t.base).is_some_and(|f| holds_depth_plane(&f, &t)) {
                self.touch(io, t.base, true, false);
            }
            if let Some(f) = self.facts(t.base).filter(|f| holds_depth_plane(f, &t)) {
                if self.surfaces.get(&t.base).is_some_and(|e| e.bound_writer == Some((self.frame_no, self.ledger.cmd))) {
                    return Err(name::SURFACE_ALIAS);
                }
                layers = layers.max(f.layers);
                if let Some(old) = self.take_surface(t.base) {
                    planes.push((t.base, PlaneOf::Depth, old));
                }
            }
        }
        let family = Family { format: t.format, width: t.width, height: t.height, volume_depth: None, levels: 1, sw_mode: t.sw_mode };
        // The planes the bind covers were taken above. A bind of a depth-and-stencil format is a shape like any other here
        // (the AskedShape `stencil` flag is for a texture read of a stencil format); a held depth-and-stencil image of
        // another shape stays with the checks below, which refuse it by name.
        let unproven = match self.reshape(t.base, &AskedShape { family, stencil: false, plane_of_held: false, write: true }) {
            Ok(u) => u,
            Err(e) => return Err(self.put_back_planes(planes, e)),
        };
        // A target's image that has fewer layers than this bind names is made larger below (`grow`), so its first touch
        // of a later frame keeps it as it keeps any other image of the spec.
        let same = self.surfaces.get(&t.base).is_some_and(|e| family_of(e) == family && (e.layers >= t.layers || e.made == made));
        // An image of an earlier frame this frame meets for the first time: a whole-plane fill of its stencil plane that came
        // before this bind (a fill after it clears the image in `memory_filled`).
        let first_use = self.surfaces.get(&t.base).is_some_and(|e| e.touched != self.frame_no);
        self.touch(io, t.base, same, t.compressed);
        if depth && t.stencil_base != 0 && t.stencil_base != t.base && self.stencil_of.get(&t.stencil_base) != Some(&t.base) {
            if self.facts(t.stencil_base).is_some_and(|f| holds_stencil_plane(&f, &t)) {
                self.touch(io, t.stencil_base, true, false);
            }
            match self.facts(t.stencil_base) {
                Some(f) if holds_stencil_plane(&f, &t) => {
                    if self.surfaces.get(&t.stencil_base).is_some_and(|e| e.bound_writer == Some((self.frame_no, self.ledger.cmd))) {
                        return Err(self.put_back_planes(planes, name::SURFACE_ALIAS));
                    }
                    if let Some(old) = self.take_surface(t.stencil_base) {
                        planes.push((t.stencil_base, PlaneOf::Stencil, old));
                    }
                }
                Some(_) => return Err(self.put_back_planes(planes, name::SURFACE_ALIAS)),
                None => {}
            }
        }
        if let Some(e) = self.surfaces.get(&t.base) {
            // The same base, format, size and level count with more layers than the image has: the image grows. A texture's
            // image does not (its layers are what its T# named); anything else is a real reinterpretation.
            if family_of(e) != family || (e.layers < t.layers && e.made != made) {
                return Err(self.put_back_planes(planes, name::SURFACE_ALIAS));
            }
            if e.layers < t.layers {
                if let Err(why) = self.grow(io, t.base, t.layers) {
                    return Err(self.put_back_planes(planes, why));
                }
            }
            let e = self.surfaces.get_mut(&t.base).expect("target image exists after growth");
            let mut stencil_changed = false;
            if depth && t.stencil {
                let plane = stencil.filter(|_| e.layers == t.layers && t.stencil_base != 0 && t.stencil_base != t.base).map(|r| (r.base, r.len));
                if e.stencil != plane || e.stencil_tiled != t.stencil_tiled {
                    stencil_changed = true;
                    e.stencil = plane;
                    e.stencil_tiled = t.stencil_tiled;
                    e.stencil_sw_mode = t.stencil_sw_mode;
                    e.stencil_fill = None;
                    e.stencil_absorbed = false;
                    e.stencil_hole = true;
                    e.created_holes = true;
                    if !e.pending.iter().any(|n| n == name::TARGET_STENCIL) {
                        e.pending.push(name::TARGET_STENCIL.to_string());
                    }
                }
            }
            // An image of an earlier frame this bind meets first, after a whole-plane fill of its stencil plane: the stencil
            // aspect is made the fill's byte.
            if (first_use || stencil_changed) && self.surfaces[&t.base].layers == t.layers {
                if let Some(b) = stencil.filter(|_| depth && t.stencil_base != 0 && t.stencil_base != t.base).and_then(|r| stencil_plane_fill(&self.fills, (t.stencil_base, r.len), t.stencil_tiled)) {
                    self.clear_stencil_plane(io, t.base, b);
                }
            }
        } else {
            let desc = target_desc(&TargetSpec { layers, ..t }, depth);
            let layout = NativeLayout::for_game(&desc);
            // A whole-plane one-byte fill of the stencil plane the bind names: the stencil aspect is cleared to that byte
            // after the image is made, so the plane is no hole.
            let plane_fill = stencil.filter(|_| depth && layers == t.layers && t.stencil_base != 0 && t.stencil_base != t.base).and_then(|r| stencil_plane_fill(&self.fills, (t.stencil_base, r.len), t.stencil_tiled));
            let slice_extent = slice_extent(&layout, &desc);
            // A colour target with DCC whose old-core image the save holds whole: the native image is plain and takes
            // the saved values; no DCC byte is decoded. Else the DCC start hole stays. A recorded one-byte fill over its
            // memory keeps the hole too: the fill wrote the data bytes, not the DCC keys, so neither it nor the save is proven.
            // A depth target takes the saved depth plane of the old core's image the same way, with or without HTILE
            // (`saved_depth`): HTILE is never decoded, and a metadata fill of this frame is read after the image is made.
            let no_fill = layout.as_ref().is_ok_and(|l| self.fill_over(t.base, t.base + l.slice_size * layers as u64).is_none());
            let dcc_saved = no_fill && if depth { saved_depth(io.arena, t.base, t.format, t.width, t.height, layers).is_some() } else { saved_whole(io.arena, made, true, t.base, t.format, t.width, t.height, layers, 1, 1).is_some() };
            // Replay text only (`--run-all`): the live game builds no line.
            if self.stand.on && t.compressed && !dcc_saved && self.target_lines.len() < 96 {
                let why = self.target_meta_why(io.arena, &t, depth, layers, no_fill);
                self.target_lines.push(why);
            }
            let plan = Plan {
                base: t.base,
                format: t.format,
                width: t.width,
                height: t.height,
                levels: 1,
                layers,
                sw_mode: t.sw_mode,
                cube: false,
                volume: false,
                depth: 1,
                made,
                layout,
                slice_extent,
                start_hole: (t.compressed && !dcc_saved).then_some(if depth { name::TARGET_HTILE } else { name::TARGET_DCC }),
                stencil_hole: depth && t.stencil && plane_fill.is_none(),
                stencil_base: if depth && t.stencil && plane_fill.is_none() { t.stencil_base } else { 0 },
                view: None,
                dcc_saved,
                dcc_clear: None,
                skip_layers: 0,
                prt_zero: false,
            };
            // The rows the ledger kept for the imported depth plane (what the read image's writers did) outlive the new image's
            // own creation records, as `grow` keeps them.
            let kept = planes.iter().find(|p| p.1 == PlaneOf::Depth && self.wrote(p.0, &p.2)).map(|p| self.keep_rows(t.base, p.2.layers));
            if let Err(why) = self.create_reshaped(io, plan, unproven) {
                return Err(self.put_back_planes(planes, why));
            }
            if let Some(kept) = kept {
                self.restore_rows(t.base, kept);
            }
            if let Some(b) = plane_fill {
                self.clear_stencil_plane(io, t.base, b);
            }
        }
        self.import_planes(io, &t, planes)?;
        // The stencil plane of a depth image is the image's stencil aspect: the T# at its base reads through it.
        if let (true, Some(r)) = (depth && t.stencil_base != 0 && t.stencil_base != t.base, stencil) {
            self.stencil_of.insert(t.stencil_base, t.base);
            if let Some(e) = self.surfaces.get_mut(&t.base) {
                if e.layers == t.layers {
                    e.stencil = Some((t.stencil_base, r.len));
                }
                e.stencil_tiled = t.stencil_tiled;
                e.stencil_sw_mode = t.stencil_sw_mode;
            }
        }
        if let Some(m) = meta {
            self.meta_clear(io, &t, m);
        }
        let aspect = self.surfaces[&t.base].aspect;
        let ty = if t.slice_count == 1 { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY };
        let view = self.view(
            t.base,
            ViewKey { ty: ty.as_raw(), format: t.format.as_raw(), aspect: aspect.as_raw(), comps: [0; 4], levels: (0, 1), layers: (t.slice, t.slice_count), min_lod: 0, purpose: if depth { Purpose::Depth } else { Purpose::Color } },
        )?;
        let image = self.surfaces[&t.base].image;
        Ok(self.remember(Surface { base: t.base, image, view, format: t.format, extent: vk::Extent3D { width: t.width, height: t.height, depth: 1 }, aspect, image_aspect: aspect }, true))
    }

    /// The frame's line for a target whose DCC or HTILE start hole stays: which condition of the whole-record rule failed (a
    /// fill over its memory, the save's hole kind at its base, the saved image records at the base and their specs). Once per
    /// target image made; text only.
    fn target_meta_why(&self, arena: &dyn Arena, t: &TargetSpec, depth: bool, layers: u32, no_fill: bool) -> String {
        let records = arena.gpu_image_where(t.base, &|_| true).map_or_else(|| "none".to_string(), |s| format!("{} {}x{} x{} lv{} texel {:?}", s.vkformat, s.width, s.height, s.layers, s.levels, s.texel_bytes()));
        let fits = if depth { arena.gpu_image_where(t.base, &|s| saved_depth_fits(s, t.format, t.width, t.height, layers)).is_some() } else { arena.gpu_image_where(t.base, &|s| saved_texels_fit(s, t.format, t.width, t.height, layers, 1, 0)).is_some() };
        format!(
            "target {:#x} {} {:?} {}x{} x{} sw {}: {} start hole stays: fill over its memory {}, save hole kind {:?}, saved record [{}], record fits {}",
            t.base,
            if depth { "depth" } else { "colour" },
            t.format,
            t.width,
            t.height,
            layers,
            t.sw_mode,
            if depth { "htile" } else { "dcc" },
            !no_fill,
            arena.save_hole_at(t.base),
            records,
            fits
        )
    }

    /// Takes the image at `base` out of the store for good (its handles stay known to the recorder; the caller owns the
    /// entry): like [`NativeImages::retire`], which sends it to the graveyard, but the caller still needs it.
    fn take_surface(&mut self, base: u64) -> Option<Entry> {
        let old = self.surf_remove(&base)?;
        self.stencil_of.retain(|_, d| *d != base);
        Some(old)
    }

    /// An image taken by [`NativeImages::take_surface`] for a depth bind that did not happen: back in the store, and the
    /// depth image the bind made (if it got that far) in the graveyard. Returns the refusal to give.
    fn put_back_planes(&mut self, planes: Vec<(u64, PlaneOf, Entry)>, why: &'static str) -> &'static str {
        for (base, plane, old) in planes {
            if plane == PlaneOf::Depth {
                self.retire(base);
            }
            self.surf_insert(base, old);
        }
        why
    }

    /// The ledger's recorded and refused rows of `base` for layers below `layers` (a plane image's writers).
    fn keep_rows(&self, base: u64, layers: u32) -> KeptRows {
        let of = |set: &BTreeSet<(u64, u32, u32)>| -> Vec<(u64, u32, u32)> { set.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).filter(|k| k.2 < layers).copied().collect() };
        KeptRows { recorded: of(&self.ledger.recorded), refused: of(&self.ledger.refused), cover: self.ledger.cover_below(base, layers), layers }
    }

    /// Puts the rows [`NativeImages::keep_rows`] kept back over what the creation of the image recorded.
    fn restore_rows(&mut self, base: u64, kept: KeptRows) {
        let layers = kept.layers;
        let of = |set: &BTreeSet<(u64, u32, u32)>| -> Vec<(u64, u32, u32)> { set.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).filter(|k| k.2 < layers).copied().collect() };
        for k in of(&self.ledger.recorded) {
            self.ledger.recorded.remove(&k);
        }
        for k in of(&self.ledger.refused) {
            self.ledger.refused.remove(&k);
        }
        self.ledger.recorded.extend(kept.recorded);
        self.ledger.refused.extend(kept.refused);
        self.ledger.put_cover_below(base, layers, kept.cover);
    }

    /// The planes of a depth target that colour images held (`holds_depth_plane`, `holds_stencil_plane`): the bytes of each
    /// written one are copied into the depth image's depth or stencil aspect, and its flags carry over. An image only reads
    /// made (nothing wrote it) is the save's own, and the depth image already holds the save, so it only leaves.
    ///
    /// The copy is the one a native engine makes between a colour image and a depth or stencil aspect: Vulkan does not allow
    /// `vkCmdCopyImage` between them (VUID-vkCmdCopyImage-srcImage-01548: the formats must match), but a buffer carries
    /// the texels: `vkCmdCopyImageToBuffer` of the colour image, a transfer barrier, then `vkCmdCopyBufferToImage` into the
    /// aspect. The buffer's texels are the plane's format (R32_SFLOAT and D32_SFLOAT are both 32-bit floats, R16_UNORM and
    /// D16_UNORM both 16-bit unorm, R8_UINT and the stencil aspect both 8 bits; Vulkan spec, "Depth/Stencil Aspect
    /// Copies"). Cost: once per plane when the depth image is first bound over a written plane image, one device-local
    /// buffer of the plane's bytes and two transfer commands; a carried frame pays nothing.
    fn import_planes(&mut self, io: &mut Io<'_>, t: &TargetSpec, planes: Vec<(u64, PlaneOf, Entry)>) -> Result<(), &'static str> {
        let mut rest = planes;
        while let Some((base, plane, old)) = rest.pop() {
            let written = self.wrote(base, &old);
            if !written {
                self.bury(old);
                continue;
            }
            if let Err(why) = self.import_plane(io, t, plane, &old) {
                // The depth image holds the save, not what the plane image held: it is not kept, and the images go back.
                rest.push((base, plane, old));
                return Err(self.put_back_planes(rest, why));
            }
            if let Some(new) = self.surfaces.get_mut(&t.base) {
                if plane == PlaneOf::Stencil {
                    // The aspect now holds the plane image's bytes, not the byte a whole-plane fill cleared it to.
                    new.stencil_fill = None;
                    new.stencil_absorbed = false;
                }
                new.created_holes |= old.any_created_holes();
                new.native_made |= old.native_made;
                new.prior_shape_wrote |= old.prior_shape_wrote;
                new.stale |= old.stale;
                new.incomplete |= old.incomplete;
            }
            self.bury(old);
        }
        Ok(())
    }

    /// A shader store through a float T# (R32 over D32, R16_UNORM over D16) into the depth plane of the depth image held at the
    /// base: a native engine cannot store into a depth image (a depth format has no storage-image feature, Vulkan spec,
    /// "Format Features": `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT` is not required of the depth formats), and an image of another
    /// format over the same memory reads it as undefined (Vulkan spec, "Memory Aliasing": the contents of aliased images of
    /// different formats are undefined). So the depth image gives its plane to a colour image of the T#: the bytes go over on
    /// the GPU, through a buffer, `vkCmdCopyImageToBuffer` of the depth aspect, a transfer barrier, `vkCmdCopyBufferToImage`
    /// into the colour image (Vulkan spec, "Depth/Stencil Aspect Copies": the depth aspect of D32_SFLOAT and of
    /// D32_SFLOAT_S8_UINT is packed 32-bit float, of D16_UNORM and D16_UNORM_S8_UINT 16-bit unorm; the texel sizes of the two
    /// planes are the same, checked here). A depth image with a stencil plane gives that plane as well, as the 8-bit colour
    /// image of the plane's memory that a read of the plane makes (`holds_stencil_plane`: R8_UINT, the target's size, the
    /// stencil plane's own swizzle mode): the stencil aspect is one byte a texel (Vulkan spec, "Depth/Stencil Aspect Copies",
    /// `VK_IMAGE_ASPECT_STENCIL_BIT` is 8-bit unsigned integer), copied the same way. The depth image goes to the graveyard,
    /// its flags and the ledger's rows of its writers carry to the colour images (the stencil plane's refused rows too); a
    /// later depth bind over these images takes the bytes back (`import_planes`, the same copies the other way, the depth
    /// image's stencil aspect from the 8-bit image). Not taken, and named `surface_alias_mismatch`: a stencil plane that HTILE
    /// carries (`stencil_tiled`: its bytes are not a plane of memory of their own), one the image does not know the memory of,
    /// a stencil plane of an image with more than one layer, more than one level or a base level over the T#'s, a T# with DCC,
    /// a volume or cube. Layers: an image with fewer layers than the T# names is made larger first (`grow`, the caller).
    /// Cost: once per swap, one device-local buffer of the plane's bytes per plane (8 MiB for 1920x1080 D32, 2 MiB for its
    /// stencil) and two transfer commands each, no CPU read and no upload (the colour images are cleared, not made from the
    /// save: the copy overwrites every texel); a frame that does not store into a depth plane pays nothing.
    fn depth_plane_to_colour(&mut self, io: &mut Io<'_>, s: &TextureSpec) -> Result<(), &'static str> {
        let base = s.t.base;
        let Some(e) = self.surfaces.get(&base) else { return Err(name::SURFACE_ALIAS) };
        let Some(texel) = depth_aspect_texel(e.format) else { return Err(name::SURFACE_ALIAS) };
        if e.made != Made::Depth
            || e.volume
            || e.levels != 1
            || s.levels != 1
            || s.base_level != 0
            || e.layers < s.layers
            || s.dcc
            || !matches!(s.dim, Dim::D2 | Dim::D2Array)
            || old::texel_bytes(s.format) != texel
            || e.bound_writer == Some((self.frame_no, self.ledger.cmd))
        {
            return Err(name::SURFACE_ALIAS);
        }
        // The stencil plane of a depth-and-stencil image: its memory, when it is a plane of its own that another image does not hold.
        let stencil_at: Option<u64> = if e.aspect.contains(vk::ImageAspectFlags::STENCIL) {
            match e.stencil {
                Some((sbase, _)) if sbase != base && !e.stencil_tiled && e.layers == 1 && !self.surfaces.contains_key(&sbase) && self.parked.get(&sbase).is_none_or(Vec::is_empty) => Some(sbase),
                _ => return Err(name::SURFACE_ALIAS),
            }
        } else {
            None
        };
        let (layers, extent, stencil_sw) = (e.layers, (e.width, e.height), e.stencil_sw_mode);
        let Some(old_entry) = self.take_surface(base) else { return Err(name::SURFACE_ALIAS) };
        // The colour images are made by a clear, not from the save (`dcc_clear`): the copies overwrite every texel, so nothing of
        // the save is read, nothing is uploaded and no hole is named for the creation.
        let zero = vk::ClearColorValue { uint32: [0; 4] };
        let mut made: Vec<u64> = Vec::new();
        let mut fail = |this: &mut Self, old_entry: Entry, made: &[u64], why: &'static str| -> &'static str {
            for b in made {
                this.retire(*b);
            }
            this.surf_insert(base, old_entry);
            if let Some(sbase) = stencil_at {
                this.stencil_of.insert(sbase, base);
            }
            why
        };
        if let Some(sbase) = stencil_at {
            let desc = SurfaceDesc { sw_mode: stencil_sw, format: layout_format(1), width: extent.0, height: extent.1, levels: 1, slices: 1, linear_pitch: None };
            let layout = NativeLayout::for_game(&desc);
            let plan = Plan {
                base: sbase,
                format: vk::Format::R8_UINT,
                width: extent.0,
                height: extent.1,
                levels: 1,
                layers: 1,
                sw_mode: stencil_sw,
                cube: false,
                volume: false,
                depth: 1,
                made: Made::Texture,
                slice_extent: slice_extent(&layout, &desc),
                layout,
                start_hole: None,
                stencil_hole: false,
                stencil_base: 0,
                view: None,
                dcc_saved: false,
                dcc_clear: Some(zero),
                skip_layers: 0,
                prt_zero: false,
            };
            let kept = self.keep_rows(sbase, 1);
            if let Err(why) = self.create_reshaped(io, plan, None) {
                return Err(fail(self, old_entry, &made, why));
            }
            self.restore_rows(sbase, kept);
            made.push(sbase);
        }
        let plan = Plan {
            base,
            format: s.format,
            width: s.t.width,
            height: s.t.height,
            levels: 1,
            layers,
            sw_mode: s.t.sw_mode,
            cube: false,
            volume: false,
            depth: s.depth,
            made: Made::Texture,
            layout: s.layout.clone(),
            slice_extent: slice_extent(&s.layout, &s.desc),
            start_hole: None,
            stencil_hole: false,
            stencil_base: 0,
            view: view_fill(s),
            dcc_saved: false,
            dcc_clear: Some(zero),
            skip_layers: 0,
            prt_zero: false,
        };
        let kept = self.keep_rows(base, layers);
        if let Err(why) = self.create_reshaped(io, plan, None) {
            return Err(fail(self, old_entry, &made, why));
        }
        self.restore_rows(base, kept);
        made.push(base);
        if let Err(why) = self.export_plane(io, &old_entry, base, vk::ImageAspectFlags::DEPTH) {
            return Err(fail(self, old_entry, &made, why));
        }
        if let Some(sbase) = stencil_at {
            if let Err(why) = self.export_plane(io, &old_entry, sbase, vk::ImageAspectFlags::STENCIL) {
                return Err(fail(self, old_entry, &made, why));
            }
        }
        if let Some(new) = self.surfaces.get_mut(&base) {
            // The copy overwrote every texel of the plane: what the colour image holds, and what is unproven of it, is what the
            // depth image held (the clear that made the image is not its contents).
            new.created_holes = old_entry.any_created_holes();
            new.native_made |= old_entry.native_made;
            new.prior_shape_wrote |= old_entry.prior_shape_wrote;
            new.stale = old_entry.stale;
            new.incomplete |= old_entry.incomplete;
            new.pending = old_entry.pending.clone();
            new.touched = self.frame_no;
        }
        if let Some(sbase) = stencil_at {
            // The stencil plane holds what the depth image's stencil aspect held: a hole where it was one, and every writer of the
            // depth image that was refused or skipped (the ledger does not tell the planes apart, so the plane is named for all of them).
            let refused = self.ledger.refused.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).next().is_some();
            let hole = old_entry.any_created_holes() || old_entry.stencil_hole || old_entry.pending.iter().any(|n| n == name::TARGET_STENCIL);
            if refused {
                self.ledger.refused.insert((sbase, 0, 0));
            }
            if let Some(new) = self.surfaces.get_mut(&sbase) {
                new.created_holes = hole;
                // The bytes are the image's, not the save's: the depth bind that follows takes them (`import_planes`).
                new.native_made = true;
                new.prior_shape_wrote |= old_entry.prior_shape_wrote;
                new.stale = old_entry.stale;
                new.incomplete |= old_entry.incomplete;
                new.touched = self.frame_no;
            }
        }
        self.bury(old_entry);
        self.grown += 1;
        self.fill_line(format!(
            "plane export of {base:#x}: depth plane {}x{} x{} copied through a buffer to a colour image{}",
            s.t.width,
            s.t.height,
            layers,
            stencil_at.map_or(String::new(), |b| format!(", stencil plane {b:#x} to an 8-bit colour image"))
        ));
        Ok(())
    }

    /// The copy of [`NativeImages::depth_plane_to_colour`]: the `aspect` (depth or stencil) of `old` into the colour image now held
    /// at `base`.
    fn export_plane(&mut self, io: &mut Io<'_>, old: &Entry, base: u64, aspect: vk::ImageAspectFlags) -> Result<(), &'static str> {
        let Some(new) = self.surfaces.get(&base) else { return Err(name::IMAGE_CREATE) };
        let texel = u64::from(old::texel_bytes(new.format));
        let (new_image, new_aspect) = (new.image, new.aspect);
        let layers_n = if aspect == vk::ImageAspectFlags::STENCIL { 1 } else { old.layers };
        let bytes = old.width as u64 * old.height as u64 * layers_n as u64 * texel;
        let c = ctx();
        let buffer = self.scratch_for(io, bytes).map_err(|e| {
            crate::warn!("native images: plane copy buffer {bytes} bytes: {e}");
            name::IMAGE_UPLOAD
        })?;
        io.rec.image_use(old.image, old.aspect, Use::TransferSrc);
        io.rec.image_use(new_image, new_aspect, Use::TransferDst);
        let extent = vk::Extent3D { width: old.width, height: old.height, depth: 1 };
        let layers = |aspect_mask| vk::ImageSubresourceLayers { aspect_mask, mip_level: 0, base_array_layer: 0, layer_count: layers_n };
        let out = vk::BufferImageCopy::default().image_subresource(layers(aspect)).image_extent(extent);
        let back = vk::BufferImageCopy::default().image_subresource(layers(vk::ImageAspectFlags::COLOR)).image_extent(extent);
        let cmd = io.rec.cmd();
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, old.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[out]);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            c.device.cmd_copy_buffer_to_image(cmd, buffer, new_image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[back]);
        }
        Ok(())
    }

    fn import_plane(&mut self, io: &mut Io<'_>, t: &TargetSpec, plane: PlaneOf, old: &Entry) -> Result<(), &'static str> {
        let (aspect, texel) = match plane {
            PlaneOf::Depth => (vk::ImageAspectFlags::DEPTH, if t.format == vk::Format::D16_UNORM { 2 } else { 4 }),
            PlaneOf::Stencil => (vk::ImageAspectFlags::STENCIL, 1),
        };
        let Some(new) = self.surfaces.get(&t.base) else { return Err(name::IMAGE_CREATE) };
        if !new.aspect.contains(aspect) || old.levels != 1 {
            return Err(name::SURFACE_ALIAS);
        }
        let (new_image, new_aspect) = (new.image, new.aspect);
        let bytes = old.width as u64 * old.height as u64 * old.layers as u64 * texel;
        let c = ctx();
        let buffer = self.scratch_for(io, bytes).map_err(|e| {
            crate::warn!("native images: plane copy buffer {bytes} bytes: {e}");
            name::IMAGE_UPLOAD
        })?;
        io.rec.image_use(old.image, vk::ImageAspectFlags::COLOR, Use::TransferSrc);
        io.rec.image_use(new_image, new_aspect, Use::TransferDst);
        let extent = vk::Extent3D { width: old.width, height: old.height, depth: 1 };
        let layers = |aspect_mask| vk::ImageSubresourceLayers { aspect_mask, mip_level: 0, base_array_layer: 0, layer_count: old.layers };
        let out = vk::BufferImageCopy::default().image_subresource(layers(vk::ImageAspectFlags::COLOR)).image_extent(extent);
        let back = vk::BufferImageCopy::default().image_subresource(layers(aspect)).image_extent(extent);
        let cmd = io.rec.cmd();
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        unsafe {
            c.device.cmd_copy_image_to_buffer(cmd, old.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[out]);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            c.device.cmd_copy_buffer_to_image(cmd, buffer, new_image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[back]);
        }
        self.fill_line(format!("plane import {aspect:?} of {:#x}: {:?} {}x{} x{} copied through a buffer ({} KiB)", t.base, old.format, old.width, old.height, old.layers, bytes >> 10));
        Ok(())
    }

    /// The image at `base` made larger: the same base, format, size and level count with `layers` layers (a later slice's
    /// bind, or a read of the whole array, named more layers than the image the first bind made). A native engine
    /// makes one 2D-array image and renders each slice through a layer view; the registers of a bind carry no array
    /// size, so the image grows when a later bind or read names more.
    ///
    /// The new image is made as the first was (its layers from the save or the hole pattern, its holes named), and the
    /// old layers are copied into it on the GPU with `vkCmdCopyImage`, outside a rendering instance (the caller ended
    /// the group). Vulkan spec, VUID-vkCmdCopyImage-srcImage-01548: the source and destination formats are the same,
    /// so they are size-compatible, and `aspectMask` of both is the old image's own aspects. The old image goes to the
    /// graveyard. The surface's holes are the union of both images' (its new layers' start holes stay named), its other
    /// flags carry over, and the write ledger (by base, level and layer) is kept: a layer nothing wrote stays unproven.
    /// Cost: once per surface and growth; a carried frame pays nothing.
    fn grow(&mut self, io: &mut Io<'_>, base: u64, layers: u32) -> Result<(), &'static str> {
        if self.surfaces.get(&base).is_some_and(|e| e.bound_writer == Some((self.frame_no, self.ledger.cmd))) {
            return Err(name::SURFACE_ALIAS);
        }
        let Some(old) = self.surf_remove(&base) else { return Ok(()) };
        // The copied layers hold what the old image held, so their ledger stays what it was: a clear `create` makes of
        // the new image records every layer, the copied ones too, and would drop a refused writer of one of them.
        let old_layers = old.layers;
        let of_old = |set: &BTreeSet<(u64, u32, u32)>| -> Vec<(u64, u32, u32)> { set.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).filter(|k| k.2 < old_layers).copied().collect() };
        let (kept_recorded, kept_refused, kept_cover) = (of_old(&self.ledger.recorded), of_old(&self.ledger.refused), self.ledger.cover_below(base, old_layers));
        // The grown image's layers are made as a target's are (`target`): a colour or depth target the save holds whole at this size
        // (every layer, plain values: no DCC or HTILE byte is decoded) takes the saved texels, and the old layers are copied over them
        // below, so the layers the earlier image held keep what it held and the new ones start as the old core's image did.
        let no_fill = old.layout.as_ref().is_ok_and(|l| self.fill_over(base, base + l.slice_size * layers as u64).is_none());
        let dcc_saved = no_fill
            && match old.made {
                Made::Depth => saved_depth(io.arena, base, old.format, old.width, old.height, layers).is_some(),
                Made::Color => saved_whole(io.arena, Made::Color, true, base, old.format, old.width, old.height, layers, 1, 1).is_some(),
                Made::Texture => false,
            };
        let plan = Plan {
            base,
            format: old.format,
            width: old.width,
            height: old.height,
            levels: old.levels,
            layers,
            sw_mode: old.sw_mode,
            cube: false,
            volume: false,
            depth: 1,
            made: old.made,
            layout: old.layout.clone(),
            slice_extent: old.slice_extent,
            start_hole: (old.metadata && !dcc_saved).then_some(match old.made {
                Made::Depth => name::TARGET_HTILE,
                Made::Color => name::TARGET_DCC,
                Made::Texture => name::TEXTURE_DCC,
            }),
            // A new layer's stencil was not cleared by the fill: it stays a named hole.
            stencil_hole: old.stencil_hole || old.stencil_fill.is_some(),
            stencil_base: 0,
            view: None,
            dcc_saved,
            dcc_clear: None,
            skip_layers: old_layers.min(layers),
            prt_zero: false,
        };
        if let Err(e) = self.create(io, plan) {
            self.surf_insert(base, old);
            return Err(e);
        }
        for k in of_old(&self.ledger.recorded) {
            self.ledger.recorded.remove(&k);
        }
        for k in of_old(&self.ledger.refused) {
            self.ledger.refused.remove(&k);
        }
        self.ledger.recorded.extend(kept_recorded);
        self.ledger.refused.extend(kept_refused);
        self.ledger.put_cover_below(base, old_layers, kept_cover);
        let c = ctx();
        let Some(new) = self.surfaces.get_mut(&base) else { return Err(name::IMAGE_CREATE) };
        new.prior_shape_wrote = old.prior_shape_wrote;
        io.rec.image_use(old.image, old.aspect, Use::TransferSrc);
        io.rec.image_use(new.image, new.aspect, Use::TransferDst);
        let regions: Vec<vk::ImageCopy> = (0..old.levels)
            .map(|level| {
                let sub = vk::ImageSubresourceLayers { aspect_mask: old.aspect, mip_level: level, base_array_layer: 0, layer_count: old.layers };
                vk::ImageCopy { src_subresource: sub, src_offset: vk::Offset3D::default(), dst_subresource: sub, dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: (old.width >> level).max(1), height: (old.height >> level).max(1), depth: 1 } }
            })
            .collect();
        let cmd = io.rec.cmd();
        unsafe { c.device.cmd_copy_image(cmd, old.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, new.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions) };
        for n in &old.pending {
            if !new.pending.contains(n) {
                new.pending.push(n.clone());
            }
        }
        // The image grown keeps the holes of its old bytes not yet named (they are the same bytes' holes).
        for n in &old.deferred {
            if !new.deferred.contains(n) {
                new.deferred.push(n.clone());
            }
        }
        new.created_holes |= old.any_created_holes();
        new.native_made = old.native_made;
        new.stale = old.stale;
        new.incomplete = old.incomplete;
        // The old bound stencil range covers only the copied layers. A bind with the new extent must prove a new range.
        new.stencil = None;
        new.touched = self.frame_no;
        let (from, to, bytes) = (old.layers, layers, old.range.map_or(0, |(_, l)| l));
        self.bury(old);
        self.grown += 1;
        self.fill_line(format!("grow surface {base:#x}: {from} -> {to} layers, {} MiB copied on the GPU", bytes >> 20));
        Ok(())
    }

    /// A fill of the metadata a target binds was found and could not be turned into a clear (`why`): the game fast-cleared
    /// some or all of the image's tiles to a state native has no value for, so the contents the image holds (made from the
    /// save, or carried from an earlier frame) are no longer what the game's image holds. The image is named `why` for
    /// the draws that read it, unless its metadata start hole already names it.
    fn meta_unresolved(&mut self, base: u64, why: &'static str) {
        let Some(e) = self.surfaces.get_mut(&base) else { return };
        if e.pending.iter().any(|n| n == name::TARGET_HTILE || n == name::TARGET_DCC || n == why) {
            return;
        }
        e.pending.push(why.to_string());
        e.created_holes = true;
        self.ledger.log_removal(base, format!("meta_unresolved {why}: created_holes now true"));
    }

    /// A target bound its DCC or HTILE: a fill of exactly that metadata, proven earlier and not yet taken by a target,
    /// is a clear of the whole image to the value its word means (`metaclear.rs`), recorded before the draw as a Vulkan
    /// clear of this image. The target's start hole for the metadata is gone and the surface counts as written. Any
    /// refusal is a line of the frame's text and leaves the surface as it was.
    fn meta_clear(&mut self, io: &mut Io<'_>, t: &TargetSpec, m: MetaBind) {
        let what = if matches!(m.kind, MetaKind::Dcc { .. }) { "dcc" } else { "htile" };
        let Ok(size) = m.size else {
            // An unbounded metadata write can spoil later pending fills. Its base still bounds it from below.
            let found = self.meta.find(m.base, u64::MAX);
            if let (metaclear::Found::Whole(f) | metaclear::Found::Partial(f), Err(why)) = (found, m.size) {
                let (lo, hi) = m.void_range();
                self.meta.take(lo, hi);
                self.fill_line(format!("meta fill #{} {what} {:#x}: target {:#x} {:?} {}x{} sw_mode {} pipe_aligned {} not cleared ({why})", f.index, m.base, t.base, t.format, t.width, t.height, t.sw_mode, m.pipe_aligned as u8));
                self.meta_unresolved(t.base, why);
            }
            return;
        };
        let (lo, hi) = (m.base, m.base + size);
        let found = self.meta.find(lo, hi);
        // A target bound to some slices of an array (a shadow map's faces are cleared and drawn one slice at a time) has the
        // metadata of those slices cleared: addrlib sizes DCC and HTILE as the bytes of one slice times the slices
        // (`dcc_size_chain`, `htile_size`), each slice in its own run. A fill that holds the whole run of the bound slices
        // clears those layers of the image.
        let mut slices: Option<(u32, u32)> = None;
        let found = match found {
            metaclear::Found::Partial(_) => match slice_run(lo, size, t.layers, t.slice, t.slice_count) {
                Some((slo, shi)) => match self.meta.find(slo, shi) {
                    metaclear::Found::Whole(f) => {
                        slices = Some((t.slice, t.slice_count));
                        metaclear::Found::Whole(f)
                    }
                    _ => found,
                },
                None => found,
            },
            other => other,
        };
        if found != metaclear::Found::None {
            // A bind of writable metadata may overwrite any byte in this extent, including a pending fill after a gap.
            self.meta.take(lo, hi);
        }
        let f = match found {
            metaclear::Found::Whole(f) => f,
            metaclear::Found::Partial(f) => {
                self.fill_line(format!("meta fill #{} {what} {lo:#x}+{size:#x}: target {:#x} {:?} not cleared ({})", f.index, t.base, t.format, metaclear::name::FILL_PARTIAL));
                self.meta_unresolved(t.base, metaclear::name::FILL_PARTIAL);
                return;
            }
            metaclear::Found::None => return,
        };
        let head = format!("meta fill #{} {what} {lo:#x}+{size:#x} word {:#010x}: target {:#x} {:?}", f.index, f.word, t.base, t.format);
        let c = ctx();
        let Some(e) = self.surfaces.get_mut(&t.base) else { return };
        // Addrlib reports metadata bytes for the described slices only. A smaller bind cannot clear a larger held image.
        let aspect = if matches!(m.kind, MetaKind::Htile { .. }) { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        if e.layers != t.layers || !e.aspect.contains(aspect) {
            self.fill_line(format!("{head} not cleared ({})", metaclear::name::EXTENT_UNPROVEN));
            self.meta_unresolved(t.base, metaclear::name::EXTENT_UNPROVEN);
            return;
        }
        match m.kind {
            MetaKind::Dcc { comp_swap, words, shared } => {
                let range = layers_range(full_range(e.aspect, e.levels, e.layers), slices);
                let value = if shared { Err(metaclear::name::DCC_SHARED_UNRESOLVED) } else { metaclear::dcc_code(f.word).and_then(|code| metaclear::dcc_clear(code, t.format, comp_swap, Some(words))) };
                let value = match value {
                    Ok(v) => v,
                    Err(why) => {
                        let line = format!("{head} not cleared ({why})");
                        self.fill_line(line);
                        self.meta_unresolved(t.base, why);
                        return;
                    }
                };
                io.rec.image_use(e.image, e.aspect, Use::TransferDst);
                let cmd = io.rec.cmd();
                unsafe { c.device.cmd_clear_color_image(cmd, e.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[range]) };
                // The colour plane is the image's only aspect: the clear covers the whole image, or the bound slices of it.
                e.pending = pending_after_meta_clear(&e.pending, &[name::TARGET_DCC], slices.is_none());
                let bits = unsafe { value.uint32 };
                let line = format!("{head} cleared to {bits:08x?}{}", slices.map_or(String::new(), |s| format!(" (slices {}..{})", s.0, s.0 + s.1)));
                self.after_meta_clear(t.base, Some(slices.unwrap_or((0, 0))));
                self.fill_line(line);
            }
            MetaKind::Htile { depth_bits, stencil_clear, tile_stencil_disabled } => {
                let c2 = match metaclear::htile_clear(f.word, depth_bits, stencil_clear, tile_stencil_disabled, t.format) {
                    Ok(c2) => c2,
                    Err(why) => {
                        let line = format!("{head} not cleared ({why})");
                        self.fill_line(line);
                        self.meta_unresolved(t.base, why);
                        return;
                    }
                };
                // The layout without stencil results covers the depth plane only: the stencil plane is not touched.
                let aspect = if c2.stencil.is_some() { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH };
                io.rec.image_use(e.image, e.aspect, Use::TransferDst);
                let cmd = io.rec.cmd();
                let value = vk::ClearDepthStencilValue { depth: c2.depth, stencil: c2.stencil.unwrap_or(0) };
                unsafe { c.device.cmd_clear_depth_stencil_image(cmd, e.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[layers_range(full_range(aspect, e.levels, e.layers), slices)]) };
                // The clear covers the whole image when every aspect it has is cleared: the depth plane always, the stencil
                // plane when HTILE proves it or an independent whole-plane fill still proves it.
                let stencil_proven = c2.stencil.is_some() || (e.stencil.is_some() && !e.stencil_tiled && e.stencil_absorbed);
                let whole = stencil_proven || !e.aspect.contains(vk::ImageAspectFlags::STENCIL);
                let dropped: &[&str] = if stencil_proven { &[name::TARGET_HTILE, "target_depth", name::TARGET_STENCIL] } else { &[name::TARGET_HTILE, "target_depth"] };
                if c2.stencil.is_some() {
                    e.stencil_fill = None;
                    e.stencil_absorbed = false;
                }
                e.pending = pending_after_meta_clear(&e.pending, dropped, whole && slices.is_none());
                let line = format!("{head} cleared to depth {} stencil {:?}{}", c2.depth, c2.stencil, slices.map_or(String::new(), |s| format!(" (slices {}..{})", s.0, s.0 + s.1)));
                self.after_meta_clear(t.base, if whole { slices.or(Some((0, 0))) } else { None });
                self.fill_line(line);
            }
        }
    }

    /// The stencil aspect of the depth image at `base` cleared to `byte`: a whole-plane one-byte fill of its stencil plane
    /// (the plane is one byte a texel, so every sample's stencil is `byte`). Only the stencil aspect is cleared. Cost: one
    /// clear command per fill and image.
    fn clear_stencil_plane(&mut self, io: &mut Io<'_>, base: u64, byte: u8) {
        let Some(e) = self.surfaces.get_mut(&base) else { return };
        if !e.aspect.contains(vk::ImageAspectFlags::STENCIL) {
            return;
        }
        let (value, aspect) = stencil_plane_clear(byte);
        io.rec.image_use(e.image, e.aspect, Use::TransferDst);
        let cmd = io.rec.cmd();
        unsafe { ctx().device.cmd_clear_depth_stencil_image(cmd, e.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[full_range(aspect, e.levels, e.layers)]) };
        e.stencil_fill = Some(byte);
        e.stencil_absorbed = true;
        if e.pending.iter().any(|n| n == name::TARGET_STENCIL) {
            e.pending.retain(|n| n != name::TARGET_STENCIL);
            e.created_holes = !e.pending.is_empty();
        }
        self.fill_line(format!("fill byte {byte:#04x}: depth image {base:#x} stencil plane made by a stencil-aspect clear"));
    }

    fn clear_texture_dcc(&mut self, io: &mut Io<'_>, base: u64, value: vk::ClearColorValue) {
        let e = self.surfaces.get_mut(&base).expect("texture DCC clear needs a matching image");
        io.rec.image_use(e.image, e.aspect, Use::TransferDst);
        let cmd = io.rec.cmd();
        unsafe { ctx().device.cmd_clear_color_image(cmd, e.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[full_range(e.aspect, e.levels, e.layers)]) };
        e.pending = pending_after_meta_clear(&e.pending, &[name::TEXTURE_DCC, name::TARGET_DCC], true);
        self.after_meta_clear(base, Some((0, 0)));
    }

    /// A metadata clear establishes whole-image provenance only when it proves every aspect. The level ledger has no planes.
    /// `cleared`: None, the clear did not cover every aspect; Some((0, 0)), it wrote every byte of the image; Some((first,
    /// count)), it wrote every byte of those layers (the other layers keep what they held and their names).
    fn after_meta_clear(&mut self, base: u64, cleared: Option<(u32, u32)>) {
        let Some(e) = self.surfaces.get_mut(&base) else { return };
        let range = e.range;
        match cleared {
            Some((0, 0)) => {
                e.filled = (0, e.levels.saturating_sub(1));
                // The clear wrote every byte of the image: what another shape's writer left under it is gone.
                e.pending.retain(|n| n != hole::IMAGE_CONTENTS_UNPROVEN);
                e.deferred.clear();
                e.alias_holes.clear();
                e.created_holes = !e.pending.is_empty();
                e.incomplete = false;
                self.ledger.record_levels(base, 0, e.levels.saturating_sub(1), (0, e.layers));
            }
            Some(layers) => {
                e.created_holes = !e.pending.is_empty();
                e.alias_holes.retain_layers(layer_span(layers));
                self.ledger.record_levels(base, 0, e.levels.saturating_sub(1), layers);
            }
            None => {}
        }
        if let Some((b, l)) = range {
            self.fills_subtract(b, b + l);
        }
    }

    /// Whether a proven fill of this frame touches the metadata a DCC texture's T# names (its extent `texture_dcc_meta`, else the
    /// first byte the T# names): the fill ran after the frame start, so the old core's saved image of the texture is no longer what
    /// the memory holds. Cost: a binary search when a fill is held, nothing otherwise.
    fn dcc_meta_touched(&self, s: &TextureSpec) -> bool {
        if !s.dcc || self.meta.is_empty() {
            return false;
        }
        let first = ((u64::from(s.t.raw[6] >> 24)) | (u64::from(s.t.raw[7]) << 8)) << 8;
        if first == 0 {
            return false;
        }
        let hi = texture_dcc_meta(s).map_or(first + 1, |(lo, size)| lo + size);
        !matches!(self.meta.find(first, hi), metaclear::Found::None)
    }

    /// A texture whose T# has `Compression Enable` and whose metadata a proven fill of the frame cleared whole: the value the
    /// image holds. The fill is the dispatch the dataflow proved (`fillproof.rs`) writing one word over the T#'s own metadata
    /// range, exactly its extent (`texture_dcc_meta`); the word is a DCC clear code (`metaclear::dcc_code`). Only code 0x00 is
    /// taken: every bit zero is a zero in every format, so it does not depend on which format the surface was written in
    /// (the T# names the view's format; "1" and the register colour are the surface's format and the CB registers, which
    /// no T# carries). A fill that does not match stays pending for a target that binds it, and the texture keeps
    /// `texture_dcc`, the frame's text naming why. Cost: once per DCC texture made, a few comparisons and one clear.
    fn texture_dcc_clear(&mut self, s: &TextureSpec) -> Option<vk::ClearColorValue> {
        let t = &s.t;
        let (lo, size) = match texture_dcc_meta(s) {
            Ok(m) => m,
            Err(why) => {
                // Only a T# whose metadata a fill holds has a line (the survey of every other one is the hole itself).
                let first = if s.dcc { ((u64::from(t.raw[6] >> 24)) | (u64::from(t.raw[7]) << 8)) << 8 } else { 0 };
                if first != 0 {
                    if let metaclear::Found::Whole(f) | metaclear::Found::Partial(f) = self.meta.find(first, first + 1) {
                        self.fill_line(format!("meta fill #{} dcc {first:#x}: texture {:#x} {:?} {}x{} lv{} sw_mode {} not cleared ({why})", f.index, t.base, s.format, t.width, t.height, s.levels, t.sw_mode));
                    }
                }
                return None;
            }
        };
        let hi = lo + size;
        let f = match self.meta.find(lo, hi) {
            metaclear::Found::None => return None,
            metaclear::Found::Whole(f) if f.lo == lo && f.hi == hi => f,
            metaclear::Found::Whole(f) | metaclear::Found::Partial(f) => {
                self.fill_line(format!("meta fill #{} dcc {lo:#x}+{size:#x}: texture {:#x} {:?} not cleared ({})", f.index, t.base, s.format, name::TEXTURE_DCC_CLEAR));
                return None;
            }
        };
        let head = format!("meta fill #{} dcc {lo:#x}+{size:#x} word {:#010x}: texture {:#x} {:?}", f.index, f.word, t.base, s.format);
        match metaclear::dcc_code(f.word) {
            Ok(metaclear::DccCode::C0000) => {
                self.meta.take(lo, hi);
                let value = metaclear::dcc_clear(metaclear::DccCode::C0000, s.format, 0, None).ok()?;
                self.fill_line(format!("{head} cleared to zero"));
                Some(value)
            }
            Ok(_) => {
                self.fill_line(format!("{head} not cleared ({}: a nonzero clear code means the writing target's format and registers, which a T# does not carry)", name::TEXTURE_DCC_WRITER));
                None
            }
            Err(why) => {
                self.fill_line(format!("{head} not cleared ({why})"));
                None
            }
        }
    }

    /// The surface of a T# (made at its first use), without the read check of [`ImageStore::texture`].
    fn texture_surface(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Result<Surface, &'static str> {
        match self.texture_surface_of(io, tsharp, write, uses) {
            // `--run-all`: a reader of memory another description of it made or a buffer wrote gets an image of its own description
            // made from the arena's bytes (`side_texture`); a strict run keeps the refusal.
            Err(why) if self.stand.on && !write && matches!(why, name::SURFACE_ALIAS | name::IMAGE_PLANE_BUFFER_WRITE) => {
                let s = self.spec_face(tsharp, uses, write)?;
                self.side_texture(io, &s, why)
            }
            r => r,
        }
    }

    fn texture_surface_of(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Result<Surface, &'static str> {
        // A storage view reads existing contents only when its instructions also read.
        // The view reads when its uses say so; no declared use is taken as a read.
        let reads = uses.sample || uses.gather || uses.fetch || uses.other || ImageUses { array_form: false, plain_form: false, ..uses } == ImageUses::default();
        let uses = if write { ImageUses { store: true, ..uses } } else { uses };
        let s = self.spec_face(tsharp, uses, write)?;
        let t = &s.t;
        // The view's minimum LOD (the T# MIN_LOD field): a clamp on the sampled view, or a named refusal.
        let min_lod = view_min_lod(t, s.view_levels, write, crate::gpu::vk::image_view_min_lod())?;
        // The stencil plane of a depth image: the T# at its base reads the image's stencil aspect.
        if let Some(&dbase) = self.stencil_of.get(&t.base) {
            self.touch(io, dbase, true, false);
            if let Some(f) = self.facts(dbase) {
                return match self.stencil_surface(io, &s, write, dbase, &f) {
                    // `--run-all`: the reader gets an image of its own description made from the arena's bytes.
                    Err(why) if self.stand.on && !write => self.side_texture(io, &s, why),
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
        let twin = (uses.compared && !write && !s.dcc && matches!(s.dim, Dim::D2 | Dim::D2Array | Dim::Cube | Dim::CubeArray))
            .then(|| depth_twin(s.format))
            .flatten()
            .filter(|f| self.depth_compare_format(*f));
        // A colour image of this shape an earlier read of the frame made from the save, which nothing wrote: its bytes are the
        // save's, so the depth image made from the same save replaces it (the earlier reads used the old image, still alive).
        if twin.is_some()
            && self.facts(t.base).is_some_and(|f| f.made == Made::Texture && f.format == s.format && !f.written && !f.volume && (f.width, f.height, f.sw_mode, f.levels, f.layers) == (t.width, t.height, t.sw_mode, s.levels, s.layers))
            && self.surfaces.get(&t.base).is_some_and(|e| e.aspect == vk::ImageAspectFlags::COLOR && e.stencil.is_none())
        {
            self.retire(t.base);
        }
        // A T# of another format or size over memory an image of this base holds: see `reshape_of`.
        let family = family_of_spec(&s);
        let plane_of_held = self.facts(t.base).is_some_and(|f| reads_depth_plane(&f, &s));
        let stencil = old::aspects(s.format).contains(vk::ImageAspectFlags::STENCIL);
        let unproven = self.reshape(t.base, &AskedShape { family, stencil, plane_of_held, write })?;
        let same = self.surfaces.get(&t.base).is_some_and(|e| {
            if plane_of_held {
                e.levels >= s.levels && (e.layers >= s.layers || e.made == Made::Depth)
            } else {
                family_of(e) == family && e.layers >= s.layers
            }
        });
        self.touch(io, t.base, same, s.dcc);
        let depth_read = self.facts(t.base).is_some_and(|f| reads_depth_plane(&f, &s));
        if depth_read && matches!(s.dim, Dim::Cube | Dim::CubeArray) {
            return Err(name::SURFACE_ALIAS);
        }
        // A read or a store of more layers than the depth target's image has (a bind of one slice came first): the image grows.
        if depth_read && self.surfaces.get(&t.base).is_some_and(|e| e.made == Made::Depth && e.levels >= s.levels && e.layers < s.layers) {
            self.grow(io, t.base, s.layers)?;
        }
        // A T# of the held colour image's own shape (format, size, levels, tiling) naming more array layers than the image has: the
        // memory is the same bytes, the T# only reaches further along the slices (every slice has the same size, `slice_size`), so
        // the image grows by the layers (`grow`, vkCmdCopyImage of the old ones) as a depth target's does. Cost: once per image
        // and growth, never in a frame that asks the layers it has.
        if !depth_read
            && matches!(s.dim, Dim::D2 | Dim::D2Array)
            && self.surfaces.get(&t.base).is_some_and(|e| e.aspect == vk::ImageAspectFlags::COLOR && !e.volume && e.stencil.is_none() && family_of(e) == family && e.layers < s.layers)
        {
            self.grow(io, t.base, s.layers)?;
        }
        // A DCC texture's metadata fills (one rule, `texture_dcc_clear`, with addrlib's extent `texture_dcc_meta`): a shader write
        // through the T# can change the DCC state, so a later sample cannot use a fill from before it (the fill is dropped); an
        // image already made with this T#'s shape is cleared by the whole fill that followed it. Cost: only when a fill is held.
        if s.dcc && !self.meta.is_empty() {
            if write {
                if let Some((first, end)) = texture_dcc_write_void(&t.raw, Some(&s)) {
                    self.meta.take(first, end);
                }
            } else if self.surfaces.get(&t.base).is_some_and(|e| {
                e.aspect == vk::ImageAspectFlags::COLOR && (e.volume, e.depth) == (s.dim == Dim::D3, s.depth) && (e.format, e.width, e.height, e.levels, e.layers) == (s.format, t.width, t.height, s.levels, s.layers)
            }) {
                if let Some(value) = self.texture_dcc_clear(&s) {
                    self.clear_texture_dcc(io, t.base, value);
                }
            }
        }
        // A store through a float T# into the depth plane of the depth image held at the base (a compute pass writing the depth
        // buffer): the depth image becomes the colour image of the T#, which holds its bytes (`depth_plane_to_colour`).
        let depth_read = if depth_read && write {
            self.depth_plane_to_colour(io, &s)?;
            false
        } else {
            depth_read
        };
        if let Some(e) = self.surfaces.get(&t.base) {
            // A depth target sampled as a float texture (R32 over D32, R16 over D16): the view is of the depth plane.
            if depth_read {
                if write || e.levels < s.levels || e.layers < s.layers {
                    return Err(name::SURFACE_ALIAS);
                }
                // A recorded buffer write over the plane's memory is not in the image.
                if e.made == Made::Depth && e.range.is_some_and(|(base, len)| io.arena.gpu_written(GuestRange { base, len })) {
                    return Err(name::IMAGE_PLANE_BUFFER_WRITE);
                }
                return self.depth_plane_surface(t.base, &s, min_lod);
            }
            if family_of(e) != family || e.layers < s.layers {
                return Err(name::SURFACE_ALIAS);
            }
            // The image was made with the zero under a non-resident span of its memory: only a use proven to read that zero may fetch it.
            if self.prt_zero_filled.contains(&t.base) && (write || !uses.prt_zero_ok() || !prt_view_ok(&s.swizzle)) {
                if self.ledger.log_on {
                    // Replay test tool: the refused reads by the image's format.
                    *self.ledger.prt_refused.entry(e.format.as_raw()).or_default() += 1;
                }
                return Err(name::PRT_NONRESIDENT_VALUE_UNPROVEN);
            }
            // Only the creating T#'s view interval was filled: a view of other levels would read the hole pattern as data.
            // A level a command that ran wrote this frame holds data too (the ledger is the one record of that).
            let layers = (s.base_layer, s.view_layers);
            if let Some(refusal) = view_levels_check(e.filled, s.t.base_level, s.t.last_level, write, reads, |l| self.ledger.level_recorded(t.base, l, layers), |l| layer_span(layers).any(|y| self.ledger.refused.contains(&(t.base, l, y)))) {
                // `--run-all`: the view reads the hole pattern the levels hold, and the command is tainted by the refusal's name.
                if !self.stand.on {
                    return Err(refusal);
                }
                self.stand_note("view_unfilled_pattern", t.base, refusal);
            }
        } else {
            // A DCC texture whose old-core image the save holds whole: the native image is plain and takes the saved values.
            // A recorded one-byte fill over its memory keeps the DCC hole (the fill wrote the data bytes, not the DCC keys).
            // (The saved texels need hold the levels this T#'s view reads, as a plain texture's do (`first_upload_range`): a view of
            // some levels of a longer chain is no reason to refuse an image whose texels cover those. A later view of a level the
            // image was not filled for is refused by the ledger, `texture_view_unfilled`.)
            let view_levels = view_fill(&s).map_or(s.levels, |v| v.last_level + 1);
            // A DCC texture the frame's own fill of its metadata cleared whole is that clear (and has no start hole). The fill ran in
            // this frame, after the frame start the saved record is of, so it comes first: the record is the image the fill
            // replaced. A fill of the metadata the clear rule cannot take (a partial one, a code that is not proven) replaced the
            // record's contents too, so the record is not taken either (`dcc_meta_touched`).
            let no_data_fill = s.dcc && s.layout.as_ref().is_ok_and(|l| self.fill_over(t.base, t.base + l.slice_size * s.layers as u64).is_none());
            let dcc_clear = if no_data_fill { self.texture_dcc_clear(&s) } else { None };
            let dcc_saved = no_data_fill && dcc_clear.is_none() && !self.dcc_meta_touched(&s) && saved_whole(io.arena, Made::Texture, false, t.base, s.format, t.width, t.height, s.layers, s.depth, view_levels).is_some();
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
                start_hole: (s.dcc && !dcc_saved && dcc_clear.is_none() && !gpu_produced(io.arena.save_hole_at(t.base))).then_some(name::TEXTURE_DCC),
                stencil_hole: false,
                stencil_base: 0,
                view: view_fill(&s),
                dcc_saved,
                dcc_clear,
                skip_layers: 0,
                prt_zero: !write && uses.prt_zero_ok() && prt_zero_exact(twin.unwrap_or(s.format)) && prt_view_ok(&s.swizzle),
            };
            // A store-only view reads nothing (`view_levels_check`): the DCC start hole of the image it makes is not its own.
            self.store_only_maker = write && !reads;
            let made = self.create_reshaped(io, plan, unproven);
            self.store_only_maker = false;
            made?;
            if self.stand.on && write && s.dcc && self.target_lines.len() < 96 {
                // The frame's text names the decode of the program's own uses of every DCC image a storage view makes (what the store-only rule rests on).
                self.target_lines.push(format!("storage view made {:#x} {:?} {}x{} lv{}: uses sample {} gather {} fetch {} other {} store {}, store-only {}", t.base, s.format, t.width, t.height, s.levels, uses.sample, uses.gather, uses.fetch, uses.other, uses.store, !reads));
            }
            if twin.is_some() {
                // The image just made is the depth image of the T#'s bytes: it is read through its depth aspect.
                return self.depth_plane_surface(t.base, &s, min_lod);
            }
        }
        // A storage view is single level and keeps the identity mapping; a sampled view carries the T#'s swizzle.
        let ty = match s.dim {
            Dim::D2 if !write => vk::ImageViewType::TYPE_2D,
            Dim::D2 | Dim::D2Array => if write && s.dim == Dim::D2 { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY },
            // The one form of a sampled cube is a cube array (`stagedecode`): a single cube is its layer 0 (Vulkan,
            // textures.adoc: the layer is `clamp(RNE(a), 0, layerCount - 1)`; spirvenv.adoc: Dim Cube with Arrayed 1 reads a
            // CUBE_ARRAY view).
            Dim::Cube | Dim::CubeArray if !write => vk::ImageViewType::CUBE_ARRAY,
            Dim::Cube | Dim::CubeArray => vk::ImageViewType::TYPE_2D_ARRAY,
            // A volume is viewed as a volume, sampled or stored.
            Dim::D3 => vk::ImageViewType::TYPE_3D,
        };
        let (comps, levels) = if write { (IDENTITY, (s.base_level, 1)) } else { (s.swizzle, (s.base_level, s.view_levels)) };
        let aspect = self.surfaces[&t.base].aspect;
        let key = ViewKey {
            ty: ty.as_raw(),
            format: s.format.as_raw(),
            aspect: aspect.as_raw(),
            comps: [comps.r.as_raw(), comps.g.as_raw(), comps.b.as_raw(), comps.a.as_raw()],
            levels,
            layers: (s.base_layer, s.view_layers),
            min_lod,
            purpose: if write { Purpose::Storage } else { Purpose::Sampled },
        };
        let view = self.view(t.base, key)?;
        let image = self.surfaces[&t.base].image;
        let extent = vk::Extent3D { width: (t.width >> s.base_level).max(1), height: (t.height >> s.base_level).max(1), depth: s.depth };
        Ok(self.remember(Surface { base: t.base, image, view, format: s.format, extent, aspect, image_aspect: aspect }, write))
    }

    /// The view of the depth plane of the depth image held at `base` that a T# reads (R32 over D32, R16 over D16): the image's own
    /// format and its depth aspect, the T#'s swizzle, levels and layers.
    fn depth_plane_surface(&mut self, base: u64, s: &TextureSpec, min_lod: u32) -> Result<Surface, &'static str> {
        let t = &s.t;
        let e = self.surfaces.get(&base).ok_or(name::IMAGE_CREATE)?;
        let (image, format, image_aspect) = (e.image, e.format, e.aspect);
        let ty = match s.dim {
            Dim::D2 => vk::ImageViewType::TYPE_2D,
            // The one form of a sampled cube is a cube array (`stagedecode`): a single cube is its layer 0.
            Dim::Cube | Dim::CubeArray => vk::ImageViewType::CUBE_ARRAY,
            _ => vk::ImageViewType::TYPE_2D_ARRAY,
        };
        let key = ViewKey {
            ty: ty.as_raw(),
            format: format.as_raw(),
            aspect: vk::ImageAspectFlags::DEPTH.as_raw(),
            comps: [s.swizzle.r.as_raw(), s.swizzle.g.as_raw(), s.swizzle.b.as_raw(), s.swizzle.a.as_raw()],
            levels: (s.base_level, s.view_levels),
            layers: (s.base_layer, s.view_layers),
            min_lod,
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
        let e = &self.surfaces[&dbase];
        // A recorded buffer write over the plane's memory is not in the image, unless it is a whole-plane one-byte fill the
        // image's stencil aspect was cleared to (the title memsets the plane with a compute program).
        if let Some((base, len)) = e.stencil.filter(|(base, _)| *base == s.t.base) {
            let in_image = !e.stencil_tiled && e.stencil_absorbed;
            if let Some(n) = stencil_plane_refusal(io.arena.gpu_written(GuestRange { base, len }), in_image) {
                return Err(n);
            }
        } else {
            return Err(name::SURFACE_ALIAS);
        }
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
            purpose: Purpose::Sampled,
        };
        let view = self.view(dbase, key)?;
        let extent = vk::Extent3D { width: s.t.width, height: s.t.height, depth: 1 };
        Ok(Surface { base: s.t.base, image, view, format, extent, aspect: vk::ImageAspectFlags::STENCIL, image_aspect })
    }
}

impl NativeImages {
    /// A recorded or skipped command wrote the guest memory `r`: a fill proven earlier no longer holds where `r` lies. A buffer
    /// write (`buffer`) over a stencil plane that is not a fill (a fill is taken by `memory_filled` right after) is not in the
    /// stencil aspect; a write of the image itself (a skipped draw's target) is. Cost: a pass over the depth images with a
    /// stencil plane, a few, per buffer write.
    fn void_memory(&mut self, r: GuestRange, buffer: bool) {
        self.stand.epoch += 1;
        let end = r.base.saturating_add(r.len);
        if buffer {
            for db in self.stencil_of.values() {
                if let Some(e) = self.surfaces.get_mut(db) {
                    if e.stencil.is_some_and(|(b, l)| b < end && r.base < b.saturating_add(l)) {
                        e.stencil_absorbed = false;
                    }
                }
            }
        }
        self.shadow_parked(r.base, end);
        self.fills_subtract(r.base, end);
        self.meta.subtract(r.base, end);
    }
}

impl ImageStore for NativeImages {
    fn held_bytes(&self) -> u64 {
        self.staging_bytes
    }

    fn settled(&mut self, _rec: &mut dyn Recorder) {
        // Every submit made so far has completed: the staging buffers (uploads, a replaced plane scratch) are no longer read.
        // The images taken out of the store (`graveyard`) stay until the store goes: a mid-frame free of them was tried
        // (views released, handles forgotten) and a replay with the budget at 0 lost the device, cause not found.
        self.release_staging();
        super::memstat::settled();
    }

    fn set_run_all(&mut self, on: bool) {
        self.stand.on = on;
    }

    fn take_stand_ins(&mut self) -> Vec<(String, u64)> {
        std::mem::take(&mut self.stand.notes)
    }

    fn sampler_compare_stand_in(&mut self, ssharp: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        if !self.stand.on {
            return Err("sampler_unresolved");
        }
        let smp = self.sampler_cmp(ssharp, true)?;
        self.stand_note("compare_sampler_bound", 0, "compare_sampler");
        Ok(smp)
    }

    fn texture_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        self.copy_for_target_read(io, tsharp, uses)
    }

    fn texture_pre_draw_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        self.pre_draw_copy(io, tsharp, uses)
    }

    fn texture(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
        self.texture_used(io, tsharp, write, ImageUses::default())
    }

    fn texture_used(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Result<Surface, &'static str> {
        let s = self.texture_surface(io, tsharp, write, uses)?;
        // A read of a surface only refused or skipped writers touched: the frame did not produce its contents. A depth
        // image's two planes are read by their own bases (the stencil plane's base is not the image's), each named once.
        let image = self.canon(s.base);
        if self.ledger.log_on && !write {
            let cmd = self.ledger.cmd;
            self.ledger.reads.entry(cmd).or_default().insert(image);
        }
        if (uses.sample || uses.gather || uses.fetch || uses.other || (!write && ImageUses { array_form: false, plain_form: false, ..uses } == ImageUses::default())) && image == s.base {
            if let Some(e) = self.surfaces.get_mut(&image).filter(|e| e.made == Made::Texture) {
                if let Some(i) = e.pending.iter().position(|n| n == name::CARRY_INCOMPLETE) {
                    let name = e.pending.remove(i);
                    io.holes.hole(Hole { name, addr: image, at: None, area: Some(Area { surface: image, x: 0, y: 0, w: e.width, h: e.height }), detail: None });
                }
            }
        }
        // A read of a texture a store-only view made names its deferred holes when it reaches what no recorded write covers.
        if (uses.sample || uses.gather || uses.fetch || uses.other || (!write && ImageUses { array_form: false, plain_form: false, ..uses } == ImageUses::default())) && self.surfaces.get(&image).is_some_and(|e| !e.deferred.is_empty()) {
            let t = Tsharp::decode(tsharp);
            let (lo, hi) = if write { (t.base_level, t.base_level) } else { (t.base_level, t.last_level) };
            self.name_deferred_holes(io, image, s.base, lo, hi, texture_layers(tsharp));
        }
        if !write && self.ledger.read_needs_name_of(image, s.base) {
            let (w, h) = self.surfaces.get(&image).map_or((s.extent.width, s.extent.height), |e| (e.width, e.height));
            let mut names = vec![hole::READ_BEFORE_WRITE.to_string()];
            if let Some(e) = self.surfaces.get(&image) {
                let stencil = s.aspect == vk::ImageAspectFlags::STENCIL;
                names.extend(plane_holes(&e.pending, stencil).filter(|n| n.as_str() != hole::READ_BEFORE_WRITE).cloned());
            }
            for n in names {
                io.holes.hole(Hole { name: n, addr: s.base, at: None, area: Some(Area { surface: s.base, x: 0, y: 0, w, h }), detail: None });
            }
        }
        Ok(s)
    }

    fn color_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32) -> Result<Surface, &'static str> {
        let t = color_target_spec(regs, slot)?;
        let meta = if t.compressed && !self.meta.is_empty() { Some(dcc_bind(regs, slot, &t)) } else { None };
        self.target(io, t, Made::Color, meta, None)
    }

    fn depth_target(&mut self, io: &mut Io<'_>, regs: &Regs) -> Result<Surface, &'static str> {
        let t = depth_target_spec(regs)?;
        let meta = if !self.meta.is_empty() { Some(htile_bind(regs, &t)) } else { None };
        if let Some(m) = &meta {
            // A depth target bound while fills wait: when the registers say it has no HTILE, or no pending fill holds the
            // HTILE's first byte, the frame's text says so (once).
            if !t.compressed || self.meta.find(m.base, m.base.saturating_add(1)) == metaclear::Found::None {
                let line = format!("meta htile: depth target {:#x} {:?}, TILE_SURFACE_ENABLE {}, htile base {:#x}: no pending fill holds it ({} pending)", t.base, t.format, t.compressed as u8, m.base, self.meta.len());
                self.fill_line(line);
            }
        }
        let meta = meta.filter(|_| t.compressed);
        let stencil = if t.stencil && t.stencil_base != 0 { stencil_bytes(&t, ctx_reg(regs, 0x28044), t.stencil_base).ok() } else { None };
        self.target(io, t, Made::Depth, meta, stencil)
    }

    fn depth_planned(&self, regs: &Regs) -> bool {
        let Ok(t) = depth_target_spec(regs) else { return true };
        if t.compressed && !self.meta.is_empty() {
            let m = htile_bind(regs, &t);
            if self.meta.find(m.base, m.size.map_or(u64::MAX, |size| m.base + size)) != metaclear::Found::None {
                return false;
            }
        }
        let stencil_ok = t.stencil_base == 0 || self.stencil_of.get(&t.stencil_base) == Some(&t.base);
        stencil_ok
            && self.surfaces.get(&t.base).is_some_and(|e| {
                e.touched == self.frame_no && !e.volume && (e.format, e.width, e.height, e.levels, e.sw_mode) == (t.format, t.width, t.height, 1, t.sw_mode) && e.layers >= t.layers
            })
    }

    fn sampler(&mut self, ssharp: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        self.sampler_cmp(ssharp, false)
    }

    fn sampler_used(&mut self, ssharp: &[u32; 4], uses: rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        self.sampler_inner(ssharp, false, uses)
    }

    fn sampler_compare(&mut self, ssharp: &[u32; 4], compare: bool, uses: rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        self.sampler_inner(ssharp, compare, uses)
    }

    fn depth_compare_format(&mut self, format: vk::Format) -> bool {
        *self.compare_formats.entry(format).or_insert_with(|| {
            let c = ctx();
            let mut p3 = vk::FormatProperties3::default();
            let mut p2 = vk::FormatProperties2::default().push_next(&mut p3);
            unsafe { c.instance.get_physical_device_format_properties2(c.pdev, format, &mut p2) };
            p3.optimal_tiling_features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON)
        })
    }

    fn grown(&self) -> u64 {
        self.grown
    }

    fn mark_written(&mut self, base: u64) {
        self.stand.epoch += 1;
        self.alias_write_extent(base, None);
        let layers = self.whole_layers(base);
        self.ledger.record_levels(base, 0, 0, layers);
        // A write through the surface leaves a proven fill of its memory standing only around it.
        self.fills_subtract_written(base, None);
    }

    fn skipped_wrote(&mut self, r: GuestRange, image: bool, over: &[(u64, u64)]) {
        for &(a, b) in over {
            self.voided.add(a, b);
        }
        // A skipped draw's target write is the image's own write, not a buffer write over its memory.
        self.void_memory(r, !image);
    }

    fn memory_written(&mut self, r: GuestRange) {
        // A recorded write after a skipped one makes the bytes its own.
        self.voided.remove(r.base, r.base.saturating_add(r.len));
        self.void_memory(r, true);
    }

    fn memory_write_unknown(&mut self) {
        for e in self.surfaces.values_mut() {
            e.stencil_absorbed = false;
        }
        self.fills.clear();
        self.meta = metaclear::Pending::default();
    }

    fn unrun_texture_write(&mut self, tsharp: &[u32; 8]) {
        if self.meta.is_empty() {
            return;
        }
        // The decode is the lax one (the geometry the metadata size needs), as for the extent of the write itself.
        let spec = texture_spec_view(tsharp, true, ImageUses::default(), true).ok();
        if let Some((first, end)) = texture_dcc_write_void(tsharp, spec.as_ref()) {
            self.meta.take(first, end);
        }
    }

    fn unrun_target_write(&mut self, regs: &Regs, color_slot: Option<u32>) {
        if self.meta.is_empty() {
            return;
        }
        let range = match color_slot {
            Some(slot) => color_meta_write_void(regs, slot),
            None => depth_meta_write_void(regs),
        };
        if let Some((first, end)) = range {
            self.meta.take(first, end);
        }
    }

    fn meta_filled(&mut self, r: GuestRange, word: u32) {
        self.meta.add(r.base, r.base.saturating_add(r.len), word);
    }

    fn memory_filled(&mut self, io: &mut Io<'_>, r: GuestRange, byte: u8) {
        let (lo, hi) = (r.base, r.base.saturating_add(r.len));
        self.shadow_parked(lo, hi);
        self.fills_add(lo, hi, byte);
        // The surfaces this frame has used whose whole memory the fill covers.
        let bases: Vec<u64> = self.surfaces.iter().filter(|(_, e)| e.touched == self.frame_no && !e.metadata && e.range.is_some_and(|(b, l)| lo <= b && b + l <= hi)).map(|(b, _)| *b).collect();
        let (mut cleared, mut refused) = (0u32, 0u32);
        for base in bases {
            let Some(e) = self.surfaces.get_mut(&base) else { continue };
            match fill_clear_value(e.format, byte) {
                Ok(value) => {
                    io.rec.image_use(e.image, e.aspect, Use::TransferDst);
                    let cmd = io.rec.cmd();
                    unsafe { ctx().device.cmd_clear_color_image(cmd, e.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[full_range(e.aspect, e.levels, e.layers)]) };
                    e.filled = (0, e.levels.saturating_sub(1));
                    e.pending.clear();
                    e.deferred.clear();
                    e.created_holes = false;
                    e.alias_holes.clear();
                    e.incomplete = false;
                    let (levels, layers) = (e.levels, e.layers);
                    self.ledger.record_levels(base, 0, levels.saturating_sub(1), (0, layers));
                    cleared += 1;
                }
                Err(why) => {
                    refused += 1;
                    // The memory of the surface was rewritten and the image was not: what the image holds is no longer what
                    // the game's memory holds. It is named `why` for the commands that read it (a target's `pending`, and
                    // `created_holes` for every kind of surface).
                    if !e.pending.iter().any(|n| n == why) {
                        e.pending.push(why.to_string());
                    }
                    e.created_holes = true;
                    let line = format!("fill {lo:#x}+{:#x} byte {byte:#04x}: surface {base:#x} {:?} not cleared ({why})", hi - lo, e.format);
                    self.fill_line(line);
                }
            }
        }
        // The depth images this frame has used whose stencil plane the fill covers whole: their stencil aspect is that byte.
        let planes: Vec<u64> = self.surfaces.iter().filter(|(_, e)| e.touched == self.frame_no && e.stencil.is_some_and(|(b, l)| lo <= b && b.saturating_add(l) <= hi)).map(|(b, _)| *b).collect();
        for base in planes {
            if self.surfaces.get(&base).is_some_and(|e| !e.stencil_tiled) {
                self.clear_stencil_plane(io, base, byte);
            }
        }
        self.fill_line(format!("fill {lo:#x}+{:#x} byte {byte:#04x}: accepted by the proof, {cleared} surfaces cleared, {refused} refused", hi - lo));
    }

    fn note_fill(&mut self, line: String) {
        self.fill_line(line);
    }

    fn fill_notes(&self) -> Vec<String> {
        self.fill_lines.iter().chain(self.target_lines.iter()).cloned().chain(self.counts.on().then(|| self.sync_line())).collect()
    }

    fn guest_cut(&self, arena: &dyn Arena, base: u64) -> Option<u64> {
        self.guest_cut_of(arena, base)
    }

    fn guest_sync_owed(&self, arena: &dyn Arena, r: GuestRange) -> bool {
        self.guest_sync_owed_of(arena, r)
    }

    fn guest_sync_refusal(&self, arena: &dyn Arena, r: GuestRange) -> Option<&'static str> {
        self.guest_sync_refusal_of(arena, r)
    }

    fn sync_to_arena(&mut self, io: &mut Io<'_>, r: GuestRange) -> Result<u32, &'static str> {
        self.sync_to_arena_of(io, r)
    }

    fn guest_syncs(&self) -> (u64, u64) {
        (self.syncs[0], self.syncs[2])
    }

    fn start_holes(&self, base: u64) -> Vec<Hole> {
        NativeImages::start_holes(self, base)
    }

    fn refused_write(&mut self, base: u64) {
        self.alias_write_extent(base, None);
        let base = self.canon(base);
        let layers = self.whole_layers(base);
        self.ledger.refuse_levels(base, 0, 0, layers);
    }

    fn mark_written_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        self.mark_written_cover(base, lo, hi, layers, Must::Whole);
    }

    fn mark_written_cover(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: Must) {
        self.stand.epoch += 1;
        self.alias_write_extent(base, Some((lo, hi, layers)));
        // A rectangle names texels of one level, in that level's extent; a surface whose levels have no 2D extent (a volume), or
        // that is not held, proves nothing.
        let must = match must {
            Must::Rect { rect, .. } => match self.surfaces.get(&base) {
                Some(e) if lo == hi && !e.volume && lo < e.levels => Must::Rect { rect, extent: ((e.width >> lo).max(1), (e.height >> lo).max(1)) },
                _ => Must::Nothing,
            },
            m => m,
        };
        self.ledger.record_levels_must(base, lo, hi, layers, &must);
        // The same rule as `mark_written`, over the bytes of the levels and layers recorded.
        self.fills_subtract_written(base, Some((lo, hi, layers)));
    }

    fn refused_write_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        self.alias_write_extent(base, Some((lo, hi, layers)));
        let base = self.canon(base);
        self.ledger.refuse_levels(base, lo, hi, layers);
    }

    fn set_command(&mut self, seq: u64) {
        self.ledger.cmd = seq;
    }

    fn log_read(&self, base: u64, line: &dyn Fn() -> String) {
        if !self.ledger.log_on {
            return;
        }
        let c = if self.ledger.cmd == Unrun::NO_CMD { "no command".to_string() } else { super::compute::cmd_name(self.ledger.cmd) };
        let mut m = self.ledger.read_fields.borrow_mut();
        let v = m.entry(self.canon(base)).or_default();
        let line = format!("{c}: read of {base:#x}: {}", line());
        if v.len() < 64 && !v.last().is_some_and(|l| l.ends_with(&line[line.find(':').map_or(0, |i| i + 1)..])) {
            v.push(line);
        }
    }

    fn dump_facts(&self, base: u64, level: u32, layer: u32) -> Option<DumpFacts> {
        let e = self.surfaces.get(&base)?;
        let key = (base, level, layer);
        Some(DumpFacts {
            image: e.image,
            format: e.format,
            aspect: e.aspect,
            width: e.width,
            height: e.height,
            levels: e.levels,
            layers: e.layers,
            volume_depth: if e.volume { e.depth } else { 0 },
            unproven: self.ledger.unproven_of_why(base, base, level, level, (layer, 1), e.holes(), e.incomplete).map(|(n, _, refused)| (n, refused)),
            writers: self.ledger.writers.get(&key).map(|w| w.iter().copied().collect()).unwrap_or_default(),
            refused_writer: self.ledger.refused.contains(&key),
            first_refused: self.ledger.first_refused.get(&key).copied(),
            first_refused_any: self.ledger.first_refused.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).next().map(|(k, c)| (*k, *c)),
            removals: self.ledger.removals.get(&base).cloned().unwrap_or_default(),
            checks: self.ledger.checks.borrow().get(&base).cloned().unwrap_or_default(),
            named_by_image: self.ledger.named_by_image.borrow().iter().map(|(b, (n, c, v))| (*b, n.to_string(), *c, v.clone())).collect(),
            read_fields: self.ledger.read_fields.borrow().get(&base).cloned().unwrap_or_default(),
            prt_images: self.ledger.prt_images.iter().map(|(f, n)| (format!("{:?}{}", vk::Format::from_raw(*f), if is_compressed(vk::Format::from_raw(*f)) { " (block-compressed)" } else { "" }), *n)).collect(),
            prt_refused: self.ledger.prt_refused.iter().map(|(f, n)| (format!("{:?}{}", vk::Format::from_raw(*f), if is_compressed(vk::Format::from_raw(*f)) { " (block-compressed)" } else { "" }), *n)).collect(),
            start_holes: e.pending.clone(),
        })
    }

    fn compare_facts(&self, base: u64) -> Option<CompareFacts> {
        let e = self.surfaces.get(&base)?;
        let writers: BTreeSet<u64> = self.ledger.writers.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).flat_map(|(_, w)| w.iter().copied()).collect();
        Some(CompareFacts {
            image: e.image,
            format: e.format,
            aspect: e.aspect,
            width: e.width,
            height: e.height,
            levels: e.levels,
            layers: e.layers,
            volume_depth: if e.volume { e.depth } else { 0 },
            writers: writers.into_iter().collect(),
            refused_writer: any_layer(&self.ledger.refused, base),
            guest_range: e.range,
        })
    }

    fn command_reads(&self) -> BTreeMap<u64, BTreeSet<u64>> {
        self.ledger.reads.clone()
    }

    fn unproven_contents(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32)> {
        let image = self.canon(base);
        let e = self.surfaces.get(&image)?;
        if self.ledger.log_on {
            let r = self.ledger.unproven_of_why(image, base, lo, hi, layers, e.holes(), e.incomplete);
            self.ledger.log_check(image, base, lo, hi, layers, e.created_holes, e.alias_holes.len(), e.incomplete, r);
        }
        self.ledger.unproven_of(image, base, lo, hi, layers, e.holes(), e.incomplete)
    }

    fn unproven_contents_why(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        let image = self.canon(base);
        let e = self.surfaces.get(&image)?;
        let r = self.ledger.unproven_of_why(image, base, lo, hi, layers, e.holes(), e.incomplete);
        self.ledger.log_check(image, base, lo, hi, layers, e.created_holes, e.alias_holes.len(), e.incomplete, r);
        r
    }

    fn survey_texture(&self, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Vec<&'static str> {
        // The checks of `texture_surface` that come before it makes or changes anything, for a surface this frame already
        // touched; a surface it would make, take from an earlier frame or view as a stencil or depth plane is not simulated.
        let reads = uses.sample || uses.gather || uses.fetch || uses.other || ImageUses { array_form: false, plain_form: false, ..uses } == ImageUses::default();
        let uses = if write { ImageUses { store: true, ..uses } } else { uses };
        let s = match texture_spec_view(tsharp, self.lax_unread, uses, write) {
            Ok(s) => s,
            Err(n) => return vec![n],
        };
        let t = &s.t;
        if let Err(n) = view_min_lod(t, s.view_levels, write, crate::gpu::vk::image_view_min_lod()) {
            return vec![n];
        }
        if self.stencil_of.contains_key(&t.base) {
            return Vec::new();
        }
        let (Some(e), Some(f)) = (self.surfaces.get(&t.base), self.facts(t.base)) else { return Vec::new() };
        if e.touched != self.frame_no {
            return Vec::new();
        }
        let plane_of_held = reads_depth_plane(&f, &s);
        if plane_of_held {
            return if write || matches!(s.dim, Dim::Cube | Dim::CubeArray) { vec![name::SURFACE_ALIAS] } else { Vec::new() };
        }
        if family_of(e) != family_of_spec(&s) {
            // Another shape of the memory: the reshape rule decides (a refusal is the only thing it can say before it acts).
            let Some((held, parked)) = self.reshape_facts(t.base) else { return Vec::new() };
            let ask = AskedShape { family: family_of_spec(&s), stencil: old::aspects(s.format).contains(vk::ImageAspectFlags::STENCIL), plane_of_held, write };
            return match reshape_of(&held, &ask, &parked) {
                Reshape::Refuse | Reshape::Keep => vec![name::SURFACE_ALIAS],
                _ => Vec::new(),
            };
        }
        if e.layers < s.layers {
            return vec![name::SURFACE_ALIAS];
        }
        let layers = (s.base_layer, s.view_layers);
        if let Some(refusal) = view_levels_check(e.filled, s.t.base_level, s.t.last_level, write, reads, |l| self.ledger.level_recorded(t.base, l, layers), |l| layer_span(layers).any(|y| self.ledger.refused.contains(&(t.base, l, y)))) {
            return vec![refusal];
        }
        Vec::new()
    }

    fn survey_sampler(&self, ssharp: &[u32; 4], uses: rres_sampler::SampleUses) -> Option<&'static str> {
        self.survey_sampler_compare(ssharp, false, uses)
    }

    fn survey_sampler_compare(&self, ssharp: &[u32; 4], compare: bool, uses: rres_sampler::SampleUses) -> Option<&'static str> {
        if self.samplers.contains_key(&(*ssharp, compare, uses.border_dst_sel)) {
            return None;
        }
        let c = ctx();
        let caps = SamplerCaps { mirror_once: crate::gpu::vk::mirror_clamp(), max_lod_bias: c.limits.max_sampler_lod_bias, max_anisotropy: c.limits.max_sampler_anisotropy, anisotropy: crate::gpu::vk::sampler_anisotropy(), non_seamless: crate::gpu::vk::non_seamless_cube() };
        rres_sampler::decode_for(*ssharp, compare, caps, uses).err().map(rres_sampler::refusal_name)
    }

    fn written(&self, base: u64) -> Option<Surface> {
        self.surfaces.get(&base).filter(|_| self.ledger.is_recorded(base)).and_then(|e| e.last)
    }

    fn held(&self, base: u64) -> Option<Surface> {
        self.surfaces.get(&base).and_then(|e| e.last)
    }

    fn written_bases(&self) -> BTreeSet<u64> {
        self.session_written.clone()
    }

    fn written_ranges(&self) -> RangeSet {
        self.session_written_ranges.clone()
    }

    fn carry_note(&self) -> Option<String> {
        let (t, n) = (self.touches, self.touches_native);
        Some(format!("surfaces of earlier frames met: kept {} (native-made {}), kept named {} (native-made {}), replaced {} (native-made {})", t[0], n[0], t[1], n[1], t[2], n[2]))
    }

    fn begin_frame(&mut self, f: &FrameStart) {
        self.touches = [0; 3];
        self.touches_native = [0; 3];
        // The uploads of the frame that ended completed with its final submit.
        self.release_staging();
        self.stand_begin_frame();
        for (base, e) in self.surfaces.iter_mut() {
            // The frame's fills end with it: the stencil aspect no longer holds a fill's byte as a proof.
            e.stencil_fill = None;
            e.stencil_absorbed = false;
            if self.ledger.is_recorded(*base) {
                e.native_made = true;
            }
            // What native holds of a surface is complete only where every command that may have written it ran.
            if e.native_made && carried_incomplete(&f.prev, *base, e.range, e.stencil, any_layer(&self.ledger.refused, *base)) {
                e.incomplete = true;
            }
            // A surface made from the save's GPU texels that no command recorded a write to: the device holds those texels, unless
            // a command of the frame that did not run (or one that was fetched for writing and not recorded) may have written it.
            if e.saved_gpu && !e.native_made && carried_incomplete(&f.prev, *base, e.range, e.stencil, any_layer(&self.ledger.refused, *base) || any_level(&self.ledger.attempted, *base)) {
                e.incomplete = true;
            }
            // Memory something other than a recorded image write changed since the session started (a shader, copy or DMA write to a
            // buffer over it, a CPU write, a block whose bytes changed, another surface's write over the same memory): the save's
            // texels are not what it holds.
            if e.saved_gpu && !e.native_made && !e.incomplete {
                let meets = |(start, len): (u64, u64)| f.memory.overlaps(start, start.saturating_add(len)) || self.session_written_ranges.overlaps(start, start.saturating_add(len));
                if e.range.map_or(f.memory.len() > 0, meets) || e.stencil.is_some_and(meets) {
                    e.incomplete = true;
                }
            }
            match e.range {
                Some((start, len)) => e.stale |= meets_block(&f.changed, start, len),
                None => e.stale = true,
            }
        }
        // The rows of an image parked this frame are of this frame too.
        for (base, list) in self.parked.iter_mut() {
            for p in list.iter_mut() {
                if !p.rows.recorded.is_empty() {
                    p.e.native_made = true;
                    if carried_incomplete(&f.prev, *base, p.e.range, p.e.stencil, !p.rows.refused.is_empty()) {
                        p.e.incomplete = true;
                    }
                }
                p.rows = Rows::default();
                // The next frame's save says what the memory holds at its start; the image's own first touch checks it against that.
                p.shadowed = false;
                match p.e.range {
                    Some((start, len)) => p.e.stale |= meets_block(&f.changed, start, len),
                    None => p.e.stale = true,
                }
            }
        }
        // The surfaces this frame's commands wrote or tried to write: the save's texels are no longer theirs.
        let l = &self.ledger;
        let mut now: BTreeSet<u64> = l.attempted.iter().map(|k| k.0).chain(l.recorded.iter().map(|k| k.0)).chain(l.refused.iter().map(|k| k.0)).collect();
        for (b, list) in &self.parked {
            if list.iter().any(|p| !p.rows.attempted.is_empty() || !p.rows.recorded.is_empty() || !p.rows.refused.is_empty()) {
                now.insert(*b);
            }
        }
        for b in &now {
            let shapes = self.surfaces.get(b).into_iter().map(|e| (e.range, e.stencil)).chain(self.parked.get(b).into_iter().flatten().map(|p| (p.e.range, p.e.stencil)));
            for (range, plane) in shapes {
                for (start, len) in range.into_iter().chain(plane) {
                    self.session_written_ranges.add(start, start.saturating_add(len));
                }
            }
        }
        self.session_written.extend(now);
        // `written()` and the final copy mean the frame's own writes: the record starts empty.
        self.ledger = WriteLedger { log_on: self.ledger.log_on, cmd: Unrun::NO_CMD, ..WriteLedger::default() };
        self.fills.clear();
        self.voided = RangeSet::default();
        self.meta = metaclear::Pending::default();
        self.fill_lines.clear();
        self.target_lines.clear();
        self.syncs = [0; 3];
        self.readers.get_mut().clear();
        self.counts.new_frame();
        self.frame_no += 1;
        // The frame that ended is finished (its final submit completed): the slots it was the last user of are free.
        if let Some(mut table) = super::bindless::existing() {
            table.frame_start(self.frame_no);
        }
    }
}

/// Whether a surface native made is only partly right at the end of a frame: a writer of it was refused or skipped (`refused`:
/// the image store's own record), or the frame left a skipped command that may have written anywhere, or one of the
/// frame's refused or skipped commands wrote or should have written its guest memory (`range`, and a depth image's stencil
/// plane `plane`) or it by base (the replay's taint book). A writer that ran with every input proven leaves nothing to
/// name: its contents are what the commands that ran wrote.
fn carried_incomplete(prev: &PrevWrites, base: u64, range: Option<(u64, u64)>, plane: Option<(u64, u64)>, refused: bool) -> bool {
    let meets = |(start, len): (u64, u64)| prev.ranges.overlaps(start, start.saturating_add(len));
    refused || prev.unknown_writer || prev.surfaces.contains(&base) || range.map_or(prev.ranges.len() > 0, meets) || plane.is_some_and(meets)
}

/// The refusal name for a command that runs and reads a surface, or None when the contents are proven. A surface a
/// recorded command wrote this frame is proven. Otherwise it is unproven when a writer of it was refused or skipped
/// (`skipped`), when it was made with named holes (`created_holes`: the hole pattern is what it holds), or when
/// it was carried from a frame that wrote it incompletely (`incomplete`). `named`: its `read_before_write` is named.
fn unproven_name(recorded: bool, skipped: bool, named: bool, created_holes: bool, incomplete: bool) -> Option<&'static str> {
    if recorded || !(skipped || created_holes || incomplete) {
        return None;
    }
    Some(if skipped || named { hole::READ_BEFORE_WRITE } else if incomplete && !created_holes { name::CARRY_INCOMPLETE } else { hole::IMAGE_CONTENTS_UNPROVEN })
}

/// Whether any 64 KiB block of `changed` overlaps the guest range `start..start + len`.
pub fn meets_block(changed: &Arc<BTreeSet<u64>>, start: u64, len: u64) -> bool {
    const BLOCK: u64 = super::file_host::BLOCK_BYTES;
    changed.range((start & !(BLOCK - 1))..start.saturating_add(len)).next().is_some()
}

impl Drop for NativeImages {
    fn drop(&mut self) {
        if self.scratch.is_none() && self.surfaces.is_empty() && self.parked.is_empty() && self.graveyard.is_empty() && self.samplers.is_empty() && self.sampler_states.is_empty() && self.staging.is_empty() && self.stand.side.is_empty() {
            return;
        }
        let c = ctx();
        unsafe {
            c.wait_idle();
            let sides: Vec<Entry> = self.stand.side.drain().map(|(_, sd)| sd.entry).collect();
            for e in self.graveyard.drain(..).chain(self.parked.drain().flat_map(|(_, v)| v.into_iter().map(|p| p.e))).chain(sides).chain(self.surfaces.drain().map(|(_, e)| e)) {
                for v in e.views.values() {
                    c.device.destroy_image_view(*v, None);
                }
                c.device.destroy_image(e.image, None);
                c.device.free_memory(e.memory, None);
            }
            self.samplers.clear();
            for (_, s) in self.sampler_states.drain() {
                c.device.destroy_sampler(s, None);
            }
        }
        self.release_staging();
        if let Some((buffer, memory, _)) = self.scratch.take() {
            unsafe {
                c.device.destroy_buffer(buffer, None);
                c.device.free_memory(memory, None);
            }
        }
    }
}

#[cfg(test)]
mod tests;
