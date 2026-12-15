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

mod create;
pub(crate) mod native_conversion;
pub(crate) mod native_sampler;
#[cfg(test)]
#[path = "images/wifimg_fixture.rs"]
mod wifimg_fixture;
pub(crate) use create::{CreateProof, memplace::PlacementProof};
#[cfg(test)]
pub(in crate::gpu::native_frame) use create::wifimg_create_witnesses;
#[cfg(test)]
pub(crate) use create::{cube_extent_domains, fiximga_domains, fiximga_witnesses, fixm2a2_writer_batches};
#[cfg(test)]
mod fixm2a2_writers;
#[cfg(test)]
mod fixm3b3_guestsync;
#[cfg(test)]
pub(crate) use fixm3b3_guestsync::sync_cases as fixm3b3_sync_cases;
#[cfg(test)]
mod fixm3b1_attachments;
#[cfg(test)]
pub(crate) use fixm3b1_attachments::{AttachmentRig as Fixm3b1AttachmentRig, carried_cover_writers as fixm3b1_carried_cover_writers};
#[cfg(test)]
pub(crate) use fixm3b1_attachments::{absent_span_input as fixm3b1b_absent_span_input, other_cell_input as fixm3b1b_other_cell_input,
    attachment_view as fixm3b1b_attachment_view};
mod depthcopy;
mod diagnostics;
pub(crate) mod depth_formats;
#[cfg(test)]
pub(crate) use target_spec::prt_fault_asked as prt_fault_asked_for_tests;
#[cfg(test)]
pub(crate) mod depth_format_proof;
pub(super) mod depth_layout;
mod evict;
mod guestsync;
mod ledger;
pub(super) mod version;
pub(super) mod alias_probe;
mod rgb;
mod msaaattach;
mod msaamove;
mod msaaroute;
mod prtfault;
mod prtscratch;
pub use prtscratch::{census_row as prt_scratch_row, note_draw as prt_scratch_note_draw};
pub use prtfault::name as prt_fault_name;
pub use prtfault::{census_row as prt_fault_row, EXTRA_DRAWS as PRT_FAULT_EXTRA_DRAWS};
pub use prtfault::{AskMore as PrtAskMore, ScratchAsk as PrtScratchAsk, ScratchPlan as PrtScratchPlan, Stored as PrtStored, ZRange as PrtZRange};
pub use prtfault::{Ask as PrtFaultAsk, Cut as PrtFaultCut, Fault as PrtFault, Fill as PrtFaultFill, Piece as PrtFaultPiece, Px as PrtFaultPx};
mod refill;
mod reachbacking;
mod samplercap;
/// The samplers the store holds for S# words alone, for the owners of the direct walk's sampler homes (`direct::resident::owners`).
pub(crate) use samplercap::LIVE_SAMPLERS;
pub mod sparse;
#[cfg(test)]
pub(crate) use ledger::alias::fiximgc_witnesses as fiximgc_alias_witnesses;
#[cfg(test)]
pub(crate) use ledger::fiximgc_witnesses as fiximgc_ledger_witnesses;
pub mod stagingretire;
mod stagingpool;
mod partclear;
pub(super) mod shadow;
mod samplemap;
mod target_spec;
mod vrsrate;
pub use vrsrate::{RateAttachment, RateSource};
#[cfg(test)]
pub(in crate::gpu::native_frame) use target_spec::{seal_target_fields_fixture, what_if_target_extent_witnesses};
#[cfg(test)]
pub(crate) use target_spec::COLOR_SW_MODE_PROOF;
mod tsharp;
mod writer_spans;
pub(crate) use writer_spans::ImageWrite;
#[cfg(test)]
#[path = "images/tests/parity_pictures.rs"]
mod parity_pictures;

use create::{createinfo, memplace};
pub(super) use createinfo::{CUBE_EXTENT_NOT_SQUARE, image_create_shape_violation};
use depth_layout::{msaaimg, plane_msaa, planes};
pub(in crate::gpu) use depth_layout::depth_restore;
pub(crate) use depth_layout::depth_restore::RestoreProof;
#[cfg(test)]
pub(crate) use depth_layout::depth_restore::fiximgb;
use diagnostics::{sheet, standin};
pub(super) use diagnostics::standin::note_stand_ins;
pub(crate) use diagnostics::{Diagnostics as ImageDiagnostics, ImageCensusOnly, NoDiag, WithImageWhatIf, WithPictures};
#[cfg(test)]
pub(super) use diagnostics::WithoutCensus as ImageAllWhyOnly;
pub(crate) use diagnostics::tool_rgba8::tool_rgba8;
pub use evict::evict_counts;
use guestsync::fresh;
use ledger::{alias, attachment, cover};
pub(super) use ledger::alias::publish_cut_gaps;
pub(super) use ledger::Observed as ImageDiagnosticsOn;
#[cfg(test)]
pub(super) use cover::Cover as TestCover;
pub(crate) use memplace::SharedPlacer;
#[cfg(test)]
use refill::refill_overwrite;
#[cfg(test)]
pub use refill_overwrite::covered_layers as covered_layers_of;
use stagingretire::upload;
use tsharp::envelope;
pub(in crate::gpu::native_frame) use tsharp::srgbpair;
pub use srgbpair::HeldSrgbVisitor;
#[cfg(test)]
pub use srgbpair::HeldSrgbImage;

use super::prtpics::policy::Policy as PicturePolicy;
use super::dccextent;
// The moved items name native_frame's modules as `super::x`; the children reach the same modules through these.
use super::{bindless, compute, detile, file_host, gpudetile, imagelife, issue, memstat, savefmt, targets};

use depth_layout::{DepthContents, DepthLayout, DsPlane};
use depth_formats::DepthConv;
use alias::{in_device_runs, AliasHoles, CreatedHoles, Extent, Reach};
use cover::Cover;
use createinfo::*;
pub use cover::{Must, Rect as CoverRect};

use super::compute::{At, GuestRange};
use super::detile::{NativeLayout, Refusal, SurfaceDesc};
use super::metaclear;
use super::issue::arena::RangeSet;
use super::issue::seam::{Arena, Area, BufRef, CompareFacts, DumpFacts, FeedbackAsk, FrameStart, Hole, ImageStore, ImageUses, Io, PrevWrites, Recorder, RefillUse, Span, Surface, Unrun, Use, ViewForm, hole};

#[inline(always)]
pub(super) fn texture_used_watched(images: &mut dyn ImageStore, io: &mut Io<'_>, words: &[u32; 8], write: bool,
    uses: ImageUses, watch: impl super::issue::allwhy::what_if::wifrange::Watch,
) -> Result<Surface, &'static str> {
    if let Some(input) = watch.texture_operand(words, write) {
        images.texture_used_range(io, words, write, uses, input)
    } else {
        images.texture_used(io, words, write, uses)
    }
}
/// Whether the view of a T# of dimension `from` as dimension `to` is one the engine makes: `images/tsharp.rs` builds the view of the stage's `ViewForm`
/// (`tsharp::viewform::form_view`: the view type and the layers it takes from the T# and the form) and the images it makes carry the flags the view
/// needs, so every pair `translate::view_need` has a view for is built but one:
///
/// * `Plain` pairs (a 2D, 1D or multisampled 2D T# as the one-layer array, an array as the 2D view of its base layer, a cube or cube array as 2D or 2D array,
///   a cube as a cube array and back): the image's own type allows the view.
/// * `CubeCompatible` (a 2D-array T# as a cube array): the image is made `CUBE_COMPATIBLE` by its shape (`createinfo::cube_shape`: square, 6 layers or
///   more) where the device offers it, and the view maker refuses a T# whose layer count is no multiple of 6 or an image without the flag, by name.
/// * `TwoDOfThreeD` (a 3D T# as 2D): the image is made with `VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT` (VUID-VkDescriptorImageInfo-imageView-07796) where the
///   device offers a 2D view of a volume (`createinfo::view2d_flag`, recorded as `Entry::view2d_ok`), and the view maker asks it where the view is made
///   (`createinfo::view2d_refusal`). The decode asks the device's two features (`translate::declared_view_offered`); a made-up device without them refuses by name.
///
/// A pure function of the two dimensions: no device.
pub(crate) fn view_form_built(from: rdna::translate::ImageDim, to: rdna::translate::ImageDim) -> bool {
    use rdna::translate::ViewNeed;
    from == to || matches!(rdna::translate::view_need(from, to), Some(ViewNeed::Plain | ViewNeed::CubeCompatible | ViewNeed::TwoDOfThreeD))
}

/// What the device offers for views of an image as another type (`translate::ViewOffer`): the device's own report, the Vulkan features it enabled at
/// creation. `imageCubeArray` is the offer's core feature; `sampler2DViewOf3D` and `image2DViewOf3D` are those of `VK_EXT_image_2d_view_of_3d`
/// (`vk::image_2d_view_of_3d`). Before a device exists (a unit test with no device) nothing is offered. One atomic load each; the decode asks once per stage.
pub(crate) fn view_offer() -> rdna::translate::ViewOffer {
    let (sampled, storage) = crate::gpu::vk::image_2d_view_of_3d();
    view_offer_of(crate::gpu::offer::current().is_some_and(|offer| offer.report.features.image_cube_array), sampled, storage)
}

/// `view_offer` from a device's report (`imageCubeArray`, `sampler2DViewOf3D`, `image2DViewOf3D`): the one place the three answers become the offer, so a
/// made-up report decides the same on every device.
pub(crate) fn view_offer_of(image_cube_array: bool, sampler_2d_view_of_3d: bool, image_2d_view_of_3d: bool) -> rdna::translate::ViewOffer {
    rdna::translate::ViewOffer { cube_array: image_cube_array, sampled_2d_of_3d: sampler_2d_view_of_3d, storage_2d_of_3d: image_2d_view_of_3d }
}

use super::regs::Regs;
use crate::gpu::desc::Tsharp;
pub(super) use crate::gpu::native_pass::rres_sampler;
use rres_sampler::SamplerCaps;
use crate::gpu::vk::ctx;
use super::savefmt::{SavedPlaneLayouts, SavedStencilHtile, SavedStencilLayout, SavedTexels};
use ash::vk;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

pub use envelope::{Fetch, degamma_of_fetches, skip_of_fetches, describe_read, fetches, image_uses, is_compare_sample, reach_of_fetches};
pub use sheet::hook as sheet_hook;
pub use tsharp::*;
pub use target_spec::*;

pub(super) mod predicate;

/// Whether the device keeps a float that only passes through a shader as it is (`shaderDenormPreserveFloat32` and `shaderSignedZeroInfNanPreserveFloat32`, the
/// device's own report, read once): the depth copy kernel (`rdna::kernels::plane_copy`) declares the float controls only then.
pub(in crate::gpu::native_frame) fn plane_float32_exact() -> bool {
    depth_layout::plane_msaa::PlaneMsaaOffer::of_device().float32_exact
}
use planes::*;
pub use ledger::*;
pub use upload::*;
pub use msaaimg::samples_of_tsharp;

// ---------------------------------------------------------------------------------------------
// Names (stable: rows and holes-<i>.txt are matched by them)
// ---------------------------------------------------------------------------------------------

pub mod name {
    /// The T# has a nonzero bit the decode does not read (w6, w7, the gaps and the unread fields).
    pub const TEXTURE_WORDS: &str = "texture_words_unmapped";
    /// The T# min lod is nonzero and the view cannot carry it: the device has no `VK_EXT_image_view_min_lod`, or the view is a
    /// storage view (a minimum LOD clamps sampling; nothing in Vulkan gives a store one).
    pub const TEXTURE_MIN_LOD: &str = "texture_min_lod";
    /// The T# min lod (absolute level index of the image, `view_min_lod`) is above the index of the view's last mip level, `base_level + levels - 1`
    /// (Vulkan VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456).
    pub const TEXTURE_MIN_LOD_RANGE: &str = "texture_min_lod_beyond_view";
    /// No type (T# types 0 to 7; 1D and 1D-array are the 2D images of height 1, `tsharp::one_d_swizzle_mode`; MSAA T# types 14 and 15 are `msaaimg`'s).
    pub const TEXTURE_TYPE: &str = "texture_type_unmapped";
    /// A 1D or 1D-array T# whose swizzle mode is outside the 1D mask of AMD's address library (`Gfx10Rsrc1dSwModeMask`: linear, 64 KiB Z_X, 64 KiB R_X).
    pub const TEXTURE_1D_LAYOUT: &str = "texture_1d_layout_unmodeled";
    /// A replay's copy of a plane the draw also writes is an image of the T#'s spec with the spec's view (`standin::side_texture`); the T# read as another
    /// dimension than the spec's (`ImageUses::key_form`) has no such copy, and the read of the target itself stays the refusal.
    pub const TEXTURE_FORM_NO_COPY: &str = "texture_is_target";
    /// A 2D T# two bindings of one draw read in two forms, a plain 2D image and a one-layer 2D array (`ImageUses`): one view cannot be both.
    pub const IMAGE_VIEW_FORMS_DIFFER: &str = "image_view_forms_differ";
    /// A 3D volume the store does not model (kept as a name: the T# reads as a volume only in the 64 KiB S mode, one level).
    pub const TEXTURE_3D: &str = "texture_3d_unmodeled";
    /// A 3D T# whose swizzle mode is not the one the extent is sized for (64 KiB S, mode 9).
    pub const TEXTURE_3D_MODE: &str = "texture_3d_mode_unmodeled";
    /// A 3D UAV T# (ARRAY_PITCH bit 0, RDNA2 ISA Table 45) of another level than 0 or of a resource with a mip chain read as a texture: in UAV mode the T#'s DEPTH is the last slice of
    /// the bound level, not "Depth-1 of Mip0" (ISA Table 45 bits 163:160 "depth w.r.t. mip level specified"; Mesa `ac_descriptors.c`: "In SRV mode, BASE_ARRAY is ignored and DEPTH is the
    /// last slice of mipmap level 0. In UAV mode, BASE_ARRAY is the first slice and DEPTH is the last slice of the bound level"), so the volume's level 0 depth, which the byte
    /// offset of a level past 0 needs, is in no field of the T# (covdesc2t3 R7c).
    pub const TEXTURE_3D_UAV_DEPTH: &str = "texture_3d_uav_depth_unknown";
    /// A 3D UAV T# of a level above 0 whose window of slices (`DEPTH + 1`) is deeper than that level of the volume the image store made (covdesc2t4, `resolve_volume_uav_level`):
    /// the T# and the image disagree, so no view is made.
    pub const TEXTURE_3D_UAV_WINDOW: &str = "texture_3d_uav_window_past_level";
    /// A 3D UAV T# whose window of slices does not start at slice 0 (BASE_ARRAY nonzero): a sliced view (`VkImageViewSlicedCreateInfoEXT`, `VK_EXT_image_sliced_view_of_3d`), which the
    /// device layer does not enable.
    pub const TEXTURE_3D_SLICE_VIEW: &str = "texture_3d_slice_view_unavailable";
    /// A 3D T# whose element is a block format (every level of a plain volume is laid out, `detile::NativeLayout::for_game_3d`).
    pub const TEXTURE_3D_MIPS: &str = "texture_3d_mips_unmodeled";
    /// The T# format has no Vulkan format here.
    pub const TEXTURE_FORMAT: &str = "texture_format_unmapped";
    /// The T# format has a Vulkan format (`images/vkformat.rs`) but the device reports none of its candidates with the features a sampled
    /// texture needs (sampled, transfer source and destination, linear filtering for a non-integer one): the named fallback of a
    /// format the device does not offer. The T# is a hole; no near format is made.
    pub const TEXTURE_FORMAT_NOT_OFFERED: &str = "texture_format_not_offered";
    /// A storage view (a shader stores or loads through the image) of a T# format whose stored channels sit in other components of the
    /// Vulkan format than their own (`vkformat::NativeFormat::chan` is not the identity: 5_5_5_1, 10_10_10_2, the reversed fallbacks of
    /// 4_4_4_4 and 1_5_5_5). A storage view has no component mapping (Vulkan, `VkWriteDescriptorSet` valid usage: an image view
    /// written as a `STORAGE_IMAGE` descriptor "must have been created with the identity swizzle"), so the shader's channel x would be the format's R, not the stored channel 0; only a
    /// translation that permutes the access itself could serve it, and none is made.
    pub const TEXTURE_STORAGE_CHANNEL_ORDER: &str = "texture_storage_channel_order_unproven";
    /// A 10_10_10_2 image (`NativeLayout::repack`: its texels are rotated by two bits as they are uploaded) over memory the GPU wrote as a
    /// buffer: the device detiler and the direct linear copy move bytes and never convert them, so the repack has no pass there.
    pub const IMAGE_REPACK_DEVICE: &str = "image_repack_device_unmapped";
    /// A transfer of bytes between a repacked 10_10_10_2 image and an image that is not repacked, or one that goes through the guest memory
    /// (a write back or a refill from the arena of a repacked image): the guest bytes of the two are not the same bytes (the image holds
    /// them rotated), and the kernels that write back move bytes without converting.
    pub const IMAGE_REPACK_TRANSFER: &str = "image_repack_transfer";
    /// A swizzle selector the view cannot express (not 0, 1, 2, 4 to 7: 3 is `SQ_SEL_RESERVED_1`).
    pub const TEXTURE_DST_SEL: &str = "texture_dst_sel_unmapped";
    /// A T# whose DST_SEL holds `SQ_SEL_N_BC_1` (2: one, except for a border-colour texel) sampled through an S# that addresses with its border (a
    /// clamp mode 4 to 7): the value of a border texel in that component has no source (covdesc2t R5).
    pub const TEXTURE_DST_SEL_N_BC_1_BORDER: &str = "texture_dst_sel_n_bc_1_border";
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
    /// CB_COLORn_INFO.ENDIAN is not 0 and is no permutation of the format's byte channels that composes with its COMP_SWAP (covcb2t2r: 8_8 under 8IN16 and 8_8_8_8 under 8IN16 or 8IN32 are; every other endian has no native equivalent).
    pub const TARGET_ENDIAN: &str = "target_endian_unmapped";
    /// DB_Z_INFO.FORMAT is a depth format with a stencil plane that is not Z_32_FLOAT (the only one whose Vulkan format is proven).
    pub const TARGET_ZS_FORMAT: &str = "target_depth_stencil_format_unmapped";
    /// A target view this store does not model (3D, an array, a mip or a slice other than the first).
    pub const TARGET_VIEW: &str = "target_view_unmodeled";
    /// CB_COLORn_VIEW.MIP_LEVEL or DB_DEPTH_VIEW.MIPID names a level past the chain CB_COLORn_ATTRIB2.MAX_MIP or DB_Z_INFO.MAXMIP gives
    /// (PAL and Mesa program a level only inside the chain, `PC-covcb2t2m`: no text defines a level past it).
    pub const TARGET_MIP_OUTSIDE_CHAIN: &str = "target_mip_outside_chain";
    /// A mip chain (MAX_MIP or MAXMIP above 0) on a target of more than one sample (AddrLib `ValidateNonSwModeParams` rejects msaa with mipmap;
    /// Vulkan VUID-VkImageCreateInfo-samples-02257: mipLevels must be 1).
    pub const TARGET_MIP_CHAIN_MSAA: &str = "target_mip_chain_msaa";
    /// A mip chain longer than the level-0 extent allows (Vulkan VUID-VkImageCreateInfo-mipLevels-00958).
    pub const TARGET_MIP_CHAIN_PAST_EXTENT: &str = "target_mip_chain_past_extent";
    /// The Vulkan device refused the image, its memory or its views.
    pub const IMAGE_CREATE: &str = "image_create_failed";
    /// The image's extent or layer count is above the device's `maxImageDimension2D`/`3D`/`Cube` or `maxImageArrayLayers` (read
    /// from the device's report before the image is asked for, `offer::Offer::image_extent_fits`).
    pub const IMAGE_OVER_LIMIT: &str = "image_over_limit";
    /// The format's optimal tiling features do not hold a usage the image is made for (`offer::Offer::image_usage_refusal`).
    pub const IMAGE_FORMAT_USAGE: &str = "image_format_usage_not_offered";
    /// A colour target that is a volume (`ColorForm::Volume`) whose 3D image the device does not make with the colour attachment usage and
    /// `2D_ARRAY_COMPATIBLE` (`vkGetPhysicalDeviceImageFormatProperties` of the format, `TYPE_3D`, OPTIMAL, the usage and the flag returned an error): asked
    /// once per (format, usage), the device's own answer (`createinfo::decide_volume_target`).
    pub const TARGET_VOLUME_UNOFFERED: &str = "target_volume_unoffered";
    /// More distinct sampler states than the device's `maxSamplerAllocationCount` (never a near sampler in their place).
    pub const SAMPLER_ALLOCATION_LIMIT: &str = "sampler_allocation_limit";
    /// A cube T# (or a CUBE view of a square array) asks for an image the device does not support as cube compatible for the
    /// format and usage (`vkGetPhysicalDeviceImageFormatProperties` with `CUBE_COMPATIBLE` fails or its limits are short).
    pub const IMAGE_CUBE_UNSUPPORTED: &str = "image_cube_compatible_unsupported";
    /// An image sampled through a force-degamma S# (S# word 0 bit 20) is also read some other way: by a sampler without the bit, a gather, a
    /// load or a store (or by another binding of the T# in the draw). One view is the sRGB twin of the format or it is not: the use is refused.
    pub const TEXTURE_DEGAMMA_MIXED: &str = "texture_force_degamma_mixed_uses";
    /// A force-degamma S# (RDNA2 ISA Table 46: "force format to srgb if data_format allows") with a T# whose Vulkan format has no sRGB twin
    /// (the engine's table `tsharp::srgb_twin`): no source says what the hardware does with it, so no view is made.
    pub const TEXTURE_DEGAMMA_NO_PAIR: &str = "texture_force_degamma_no_srgb_pair";
    /// An image of an sRGB format sampled through a skip-degamma S# (S# word 0 bit 31) is also read some other way (a sampler without the bit, a gather, a
    /// load or a store, or another binding of the T# in the draw): one view is the UNORM couple of the format or it is not.
    pub const TEXTURE_SKIP_DEGAMMA_MIXED: &str = "texture_skip_degamma_mixed_uses";
    /// A skip-degamma S# (RDNA2 ISA Table 46: "disabled degamma (sRGBLinear) conversion") with an sRGB T# whose Vulkan format has no UNORM couple (the
    /// engine's table `srgbpair::unorm_couple_of`, the reverse of `tsharp::srgb_twin`).
    pub const TEXTURE_SKIP_DEGAMMA_NO_PAIR: &str = "texture_skip_degamma_no_pair";
    /// A skip-degamma use of an sRGB image no UNORM view can be made of (a copy of a target, a stand-in, a device without image format lists).
    pub const TEXTURE_SKIP_DEGAMMA_NO_VIEW_FORMAT: &str = "texture_skip_degamma_no_view_format";
    /// A force-degamma S# with a T# whose format has an sRGB twin, on an image that was not made viewable as it: the device offers no image
    /// format lists (`vk::image_format_list`), or no image of the format, usage and size could be made with one, or the image is a volume,
    /// or it was made by a path that has no list (a copy or a stand-in).
    pub const TEXTURE_DEGAMMA_NO_VIEW_FORMAT: &str = "texture_force_degamma_no_view_format";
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
    /// bytes the save names non-resident (a partially resident texture's unmapped part, whose fetch gets the device's value for a non-resident region,
    /// `prt_nonresident_device_value`; the device copy holds other bytes there),
    pub const IMAGE_GPU_WRITTEN_NONRESIDENT: &str = "image_gpu_written_nonresident";
    // ---- sparse residency of partially-resident textures (`images/sparse`; DRAFT-B, owner G391: a read of a non-resident layer is accepted
    // and counted, never refused for want of a console; an image the device cannot make sparse takes the named dense route, never a refusal of the read).
    /// A read of a non-resident layer of a PRT texture, given the value the device gives (Vulkan `residencyNonResidentStrict`: "as if the
    /// resource was populated with 0", the format's decoding of zero bytes); counted by image format on one census line, never refused.
    /// Owner G391 (12-10): the engine does not stop for want of a console; the value is the device's, the best evidence there is, named.
    /// Replaces the refusal `prt_nonresident_value_unproven`.
    pub const PRT_NONRESIDENT_DEVICE_VALUE: &str = "prt_nonresident_device_value";
    /// Census suffix on `prt_nonresident_device_value`: a fetch whose S# has `BLEND_ZERO_PRT` set (RDNA 2 ISA, sampler word 2: "For PRT fetches,
    /// zero out texel if not resident") on a format or view where the zero texel is not what the device's zero bytes decode to
    /// (`prt_zero_exact`, `prt_view_ok` false; BC1 decodes zero bytes to opaque black). The read is accepted; the source difference stays visible.
    pub const PRT_DEVICE_VALUE_BLEND_ZERO_PRT: &str = ":blend_zero_prt";
    /// Census suffix: a fetch with TFE or LWE set (MIMG dword 0 bits 16 and 17) of a layer the device gave its value. The texture-fail status the
    /// instruction also returns is the translator's own question, not this rule's; the fetch is accepted and counted.
    pub const PRT_DEVICE_VALUE_TFE: &str = ":tfe";
    /// Census suffix: a store through a storage view reached a non-resident layer. A sparse device discards the write (Vulkan, "as if the region
    /// was bound to memory populated with all zeros; writes will be discarded"); a dense image takes it (route C). Accepted and counted.
    pub const PRT_DEVICE_VALUE_WRITE: &str = ":write";
    /// The device does not report `residencyNonResidentStrict` (`VkPhysicalDeviceSparseProperties`): Vulkan leaves a non-resident read undefined, so the image takes the dense route.
    pub const PRT_DEVICE_NOT_STRICT: &str = "prt_device_not_strict";
    /// The device offers no `sparseBinding`, or no `sparseResidencyImage2D` (`sparseResidencyImage3D` for a volume, `sparseResidencyImageNSamples` for MSAA): dense route.
    pub const PRT_SPARSE_UNSUPPORTED: &str = "prt_sparse_unsupported";
    /// `vkGetPhysicalDeviceSparseImageFormatProperties` returns no entry for the image's format, type, samples, usage and tiling: dense route.
    pub const PRT_SPARSE_FORMAT_UNSUPPORTED: &str = "prt_sparse_format_unsupported";
    /// A colour target's volume (`ColorForm::Volume`) over bytes the game has not mapped: its image has `2D_ARRAY_COMPATIBLE`, which no sparse image has
    /// (Vulkan VUID-VkImageCreateInfo-flags-09403), so it is made dense, named (the route of a format with no sparse entry).
    pub const PRT_VOLUME_TARGET_DENSE: &str = "prt_volume_target_dense";
    /// A volume the game views as 2D (a sampled or storage 2D view, refused `image_view_2d_of_3d_image_not_compatible` on a sparse image): made dense, route C
    /// (`sparse::dense::route_of`), so it can carry `2D_VIEW_COMPATIBLE`. Vulkan forbids that flag on a sparse image (VUID-VkImageCreateInfo-imageType-10197),
    /// and a sampled or storage 2D view of a 3D image needs it (VUID-VkImageViewCreateInfo-image-06728, VUID-VkDescriptorImageInfo-imageView-07796). Decided by
    /// `sparse::attempt::volume_view2d_dense`.
    pub const PRT_VOLUME_VIEW2D_DENSE: &str = "prt_volume_view2d_dense";
    /// No queue family has `VK_QUEUE_SPARSE_BINDING_BIT` (`vkQueueBindSparse` needs one): dense route.
    pub const PRT_SPARSE_NO_QUEUE: &str = "prt_sparse_no_queue";
    /// The format has `VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT` ("a single mip tail region for all array layers") on an array whose layers differ in residency: one tail cannot be per layer; dense route.
    pub const PRT_SPARSE_SINGLE_MIPTAIL: &str = "prt_sparse_single_miptail";
    /// A map or unmap edge cuts a residency unit (a sparse image block, or a level's or layer's mip tail): Vulkan binds whole blocks and whole tails only; dense route for the image.
    pub const PRT_BIND_GRANULARITY: &str = "prt_bind_granularity";
    /// A sparse bind names a subresource the image has not (`VkSparseImageMemoryBind`: "subresource must be a valid image subresource for image"): a
    /// level or layer past the create info, a level in the mip tail, a region past the level's edge, an aspect no requirements entry names (`sparse::bindcheck`); dense route.
    pub const PRT_BIND_OUTSIDE_SUBRESOURCE: &str = "prt_bind_outside_subresource";
    /// An opaque sparse bind that is not exactly one requirements entry's mip tail inside `VkMemoryRequirements::size`, or a metadata range without
    /// `VK_SPARSE_MEMORY_BIND_METADATA_BIT` (`sparse::bindcheck`); dense route.
    pub const PRT_BIND_TAIL_RANGE: &str = "prt_bind_tail_range";
    /// A sparse bind's memory range is past its chunk, off `VkMemoryRequirements::alignment`, or the sparse images outgrow `sparseAddressSpaceSize` (`sparse::bindcheck`); dense route.
    pub const PRT_BIND_MEMORY_RANGE: &str = "prt_bind_memory_range";
    /// A sparse bind's memory is of a type not in the image's `VkMemoryRequirements::memoryTypeBits` (`sparse::bindcheck`); dense route.
    pub const PRT_BIND_MEMORY_TYPE: &str = "prt_bind_memory_type";
    /// A sparse bind's memory range meets a range already bound and the device has not enabled `sparseResidencyAliased` (`sparse::bindcheck`); dense route.
    pub const PRT_BIND_ALIAS: &str = "prt_bind_alias";
    /// Stop, not a fallback: a `vkQueueBindSparse` batch's timeline values break `VkTimelineSemaphoreSubmitInfo`'s rules (counts, a signal not above the
    /// current value, a value past `maxTimelineSemaphoreValueDifference`): the spine's own ordering, not a bind's content (`sparse::bindcheck::check_timeline`).
    pub const PRT_BIND_TIMELINE: &str = "prt_bind_timeline";
    /// The engine's sparse page pool cannot grow (device memory refused): dense route for the image.
    pub const PRT_PAGE_POOL_FULL: &str = "prt_page_pool_full";
    /// Note, not a fallback: an image whose first byte lies in a PRT aperture has no guest layout (its own refusal names why), so its span cannot be asked of the
    /// map and no unit can be formed; it is made by the plain path and the game's map changes under it are not followed. The read keeps the layout's refusal.
    pub const PRT_LAYOUT_UNAVAILABLE: &str = "prt_layout_unavailable";
    /// Replay note, not a fallback: a `mapchg` line of the save meets a sparse image; the save gives ranges, not the state after, so the units keep their frame-start residency and are counted.
    pub const PRT_REPLAY_MAP_CHANGE: &str = "prt_replay_map_change";
    /// Saved map changes cannot be ordered against this image's submissions.
    pub const PRT_REPLAY_MAP_ORDER_UNPROVEN: &str = "prt_replay_map_order_unproven";
    /// Live note, not a fallback: the kernel's change log overflowed between two reads, so every sparse image is queried again in full.
    pub const PRT_CHANGE_LOG_OVERFLOW: &str = "prt_change_log_overflow";
    /// the device has no buffer device addresses or the kernel's pipeline could not be made,
    pub const IMAGE_GPU_DETILE_UNAVAILABLE: &str = "image_gpu_detile_unavailable";
    /// and memory that has two homes: a recorded storage-image write to the same memory (another image's store) and a recorded buffer
    /// write over it, with no order between them (the arena's written set holds no stamps and the arena holds no image writes), so the
    /// device's copy of the memory is not the one true contents.
    pub const IMAGE_TWO_HOMES: &str = "image_two_homes";
    /// A buffer reader meets memory whose newest bytes cannot be given as the image's plain guest-layout bytes: FMASK/CMASK or DCC/HTILE
    /// memory the save holds with no image of the store over it (no image, so no plain contents), or bytes the game wrote over a compressed
    /// surface that a use would take as texels (`refill.rs`: the console's compressed bytes, which the engine does not decode). (A layer of a
    /// compressed surface whose bytes are in part newer buffer writes is given merged: `IMAGE_GUEST_BYTES_COMPRESSED_MERGED`.)
    pub const IMAGE_GUEST_BYTES_COMPRESSED: &str = "image_guest_bytes_compressed";
    /// A buffer reader meets a DCC or HTILE surface whose newest bytes are the engine's own image: the engine keeps no compression, so the
    /// image's plain guest-layout bytes are given as for an uncompressed surface (census row: layers served; best evidence, G391: PAL and
    /// Mesa decompress before a raw access, the DCC encoding is not public).
    pub const IMAGE_GUEST_BYTES_COMPRESSED_AS_PLAIN: &str = "image_guest_bytes_compressed_as_plain";
    /// A buffer reader meets a DCC or HTILE surface whose layer is in part newer buffer writes: the layer is given merged, the image's plain
    /// bytes outside the written parts and the buffer's inside them, as an uncompressed surface's (census row: layers merged).
    pub const IMAGE_GUEST_BYTES_COMPRESSED_MERGED: &str = "image_guest_bytes_compressed_merged";
    /// A buffer reader meets a depth surface (HTILE or not) whose newest bytes are the engine's image: the depth plane's guest bytes are given in its
    /// swizzle layout, Z_16 or Z_32_FLOAT texels unconverted (census row: layers served).
    pub const IMAGE_GUEST_DEPTH_PLANE_SERVED: &str = "image_guest_depth_plane_served";
    /// A buffer reader meets memory the save names GPU-image memory (`gpu_image_contents`, a target's contents) at a base no image of the
    /// store covers yet, so no layout (swizzle, pitch, mip chain) says where its texels lie: the save's `gimg` lines carry none.
    pub const IMAGE_GUEST_LAYOUT_UNKNOWN: &str = "image_guest_layout_unknown";
    /// A buffer reader meets a depth image's stencil plane, or an image of a depth format with no console layout (a packed 24-bit depth, a
    /// stencil-only image): the engine gives guest bytes of colour images and of the depth plane of Z_16 and Z_32_FLOAT images
    /// (`IMAGE_GUEST_DEPTH_PLANE_SERVED`). The stencil plane's newest bytes are not proven: no write of the stencil aspect is recorded apart from
    /// the depth image's (`WriteLedger` has no planes).
    pub const IMAGE_GUEST_DEPTH_UNSERVED: &str = "image_guest_depth_unserved";
    /// A recorded colour draw's compression words (its DCC range) lie over bytes the engine cannot give: the bytes the console's colour
    /// compressor wrote are not texels of any image (ALIAS-08, `alias/meta.rs`).
    pub const IMAGE_GUEST_DCC_UNSERVED: &str = "image_guest_dcc_unserved";
    /// A volume of several levels whose chain has a mip in the tail: the device detiler's volume form has no room for a tail mip's coordinates
    /// (`NativeLayout::device_words`), so the memory is not put in the image's order on the device; the CPU detiler lays the mip out.
    pub const IMAGE_GUEST_VOLUME_TAIL: &str = "image_guest_volume_tail_unserved";
    /// A multisampled T# (type 14 or 15) whose view fields are not what the ISA defines for one: BASE_LEVEL other than 0, LAST_LEVEL not
    /// the log2 of 2, 4 or 8 samples, or a MAX_MIP past the same count (RDNA2 ISA, T# word 3 BASE_LEVEL/LAST_LEVEL, word 5 MAX_MIP).
    pub const TEXTURE_MSAA_RANGE: &str = "texture_msaa_range_unmodeled";
    /// The device's report (`vkGetPhysicalDeviceImageFormatProperties`, `sampleCounts` for the image's format, usage and flags) does not list the
    /// surface's sample count: no multisampled image of it is made (Vulkan, VkImageCreateInfo: `samples` must be a count the format supports).
    pub const IMAGE_MSAA_SAMPLES: &str = "image_msaa_samples_unsupported";
    /// The device does not enable `shaderStorageImageMultisample` (or reports no storage use for the format's size class): a multisampled image
    /// cannot be given the guest bytes nor give them back, since `vkCmdCopyBufferToImage` and `vkCmdCopyImageToBuffer` need a one-sample image.
    /// The same name stops a shader store through a multisampled T# (covmsaast): a format with no multisampled storage form (a block-compressed one, or a
    /// texel size with no unsigned integer view, `msaaimg::uint_format`: such an image is made with no storage use), and a view over an image made
    /// with no storage use (`msaaimg::store_view_refusal`).
    pub const IMAGE_MSAA_STORAGE: &str = "image_msaa_storage_unsupported";
    /// A storage view's format has no `STORAGE_IMAGE` feature in the device's report (Vulkan VUID-VkImageViewCreateInfo-usage-02275: the view's format
    /// features must contain `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT` for a view with storage usage). The live gate of a store through a multisampled T#
    /// (`msaaimg::store_view_refusal`) and the what-if preflight (`viewcheck`) share the name.
    pub const IMAGE_VIEW_STORAGE_FEATURE: &str = "image_view_storage_format_feature_missing";
    /// A multisampled depth image has no contents from guest bytes and gives none back: a depth format is no storage-image format and no
    /// buffer copy takes a multisampled image, so a target's start is a named hole and a texture of it is refused.
    pub const IMAGE_MSAA_DEPTH: &str = "image_msaa_depth_contents_unserved";
    /// A multisampled depth image rendered under custom sample locations needs `SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT`, and the device's list of
    /// sample counts for the format, usage and that flag (`vkGetPhysicalDeviceImageFormatProperties`) does not have the count: no such image is made.
    pub const IMAGE_DEPTH_LOCATIONS: &str = "image_depth_sample_locations_unsupported";
    /// A multisampled surface whose samples and fragments differ (EQAA: `CB_COLORn_ATTRIB` NUM_SAMPLES above NUM_FRAGMENTS): the fragment
    /// plane count is not the sample count, and FMASK (which maps them) is its own mechanism.
    pub const TARGET_MSAA_EQAA: &str = "target_eqaa_unmodeled";
    /// A copy between a multisampled image and a differently shaped one (a refill of a stale multisampled cell through the arena, a stand-in's
    /// copy): only a direct copy of an image of the same shape is made, since the buffer copies take a one-sample image.
    pub const IMAGE_MSAA_COPY: &str = "image_msaa_copy_unserved";
    /// A multisampled depth or stencil plane and its colour image whose formats Vulkan does not list as size-compatible for a bit-wise
    /// depth-stencil to colour copy (Vulkan Formats, "Compatible Formats for Depth-Stencil to/from Color Copies"): no route moves the samples
    /// exactly (`plane_msaa.rs`).
    pub const IMAGE_MSAA_PLANE_FORMAT: &str = "image_msaa_plane_format_unpaired";
    /// A multisampled 32-bit float depth plane moved by the sample pass on a device that does not preserve float denormals, signed zero, infinity
    /// and NaN (`shaderDenormPreserveFloat32`, `shaderSignedZeroInfNanPreserveFloat32`): a shader may flush or change them (`plane_msaa.rs`).
    pub const IMAGE_MSAA_PLANE_FLOAT: &str = "image_msaa_plane_float_inexact";
    /// A multisampled 16-bit (or 24-bit) depth plane without the maintenance8 copy: a sampled UNORM depth is a float and a float to UNORM write is
    /// only "one of the two closest" values, so the pass is not proven exact (`plane_msaa.rs`).
    pub const IMAGE_MSAA_PLANE_UNORM: &str = "image_msaa_plane_unorm_inexact";
    /// A multisampled 32-bit depth import without the maintenance8 copy: writing `FragDepth` of a colour plane's float, which may be a NaN or an
    /// infinity, is poison outside the depth range, and no CPU read may prove it holds none (`plane_msaa.rs`).
    pub const IMAGE_MSAA_PLANE_DEPTH: &str = "image_msaa_plane_depth_nonfinite";
    /// A multisampled plane move whose colour format has no `COLOR_ATTACHMENT` and `SAMPLED_IMAGE` use on the device (a guard: Vulkan's mandatory
    /// format support lists both for the formats the move uses).
    pub const IMAGE_MSAA_PLANE_ATTACHMENT: &str = "image_msaa_plane_attachment_unoffered";
    /// A multisampled stencil plane moved by the sample pass to or from an 8-bit colour format other than R8_UINT: the conversion of a byte to a
    /// signed or normalised value is not proven exact (`plane_msaa.rs`); the maintenance8 copy is.
    pub const IMAGE_MSAA_PLANE_CONVERSION: &str = "image_msaa_plane_conversion_unproven";
    pub const IMAGE_MSAA_STENCIL_CLEAR_QUEUE: &str = "image_msaa_stencil_clear_queue";
    /// Graphics-only work of a multisample move on a live compute queue whose device offers no graphics side batch (`Recorder::graphics_work_offered`): the
    /// sample-masked attachment pass (a render pass: VUID-vkCmdBeginRendering-commandBuffer-cmdpool) and the copy between a depth plane's scratch and the depth
    /// aspect of a multisample image (VUID-vkCmdCopyImage-commandBuffer-12449) need a pool that supports GRAPHICS (`msaamove.rs`).
    pub const IMAGE_MSAA_MOVE_QUEUE: &str = "image_msaa_move_graphics_queue";
    /// A copy between a buffer and a depth or stencil plane of a one-sample image (VUID-vkCmdCopyBufferToImage-commandBuffer-07739,
    /// VUID-vkCmdCopyImageToBuffer-commandBuffer-10216: the pool needs GRAPHICS) on a live compute queue whose device offers no graphics side batch
    /// (`Recorder::graphics_work_offered`): the plane regrow's buffer copies, the refill and the write back of a depth image (`depthcopy.rs`).
    pub const IMAGE_PLANE_BUFFER_QUEUE: &str = "image_depth_plane_buffer_copy_graphics_queue";
    pub const IMAGE_STENCIL_CLEAR_QUEUE: &str = "image_stencil_clear_queue";
    pub const IMAGE_DEPTH_CLEAR_QUEUE: &str = "image_depth_clear_queue";
    /// A PRT depth/stencil upload needs the graphics capability of its recording family.
    pub const IMAGE_MAP_DEPTH_STENCIL_COPY_QUEUE: &str = "image_map_depth_stencil_copy_queue";
    /// A shader stores through a multisampled T#. No rule makes it since covmsaast (the translator writes a multisampled storage image with the
    /// `Sample` operand, the decode accepts the T#, the view is gated by `msaaimg::store_view_refusal`); the name stays so that a record or a test
    /// that names it still compiles.
    pub const TEXTURE_MSAA_STORE: &str = "texture_msaa_store_unmodeled";
    /// A buffer reader meets an image whose texel size is not the guest element size of its layout (a format the engine converted).
    pub const IMAGE_GUEST_FORMAT: &str = "image_guest_format_unserved";
    /// A buffer, CP, DMA or fill write over the memory of an image cell the engine cannot apply to the image: the cell's guest bytes are not given by
    /// its layout (no layout or layer stride), or its bytes could not be read to be refilled (`images/refill.rs`). Vulkan does not mirror a buffer write into an
    /// optimal-tiling image; the use that would read or write the cell is refused by this name.
    pub const IMAGE_MEMORY_WRITE_NOT_APPLIED: &str = "image_memory_write_not_applied";
    /// A buffer reader of this frame read memory above the base of a save-named GPU image (`gpu_image_contents`, a target's contents) before the
    /// store held that image, so no surface said how far the image reaches (the save carries no extent): the arena's bytes it read are the save's
    /// stale ones of memory the image owns. Named when the image is made and its range shows the read inside it; a surface-level hole
    /// (the reader had run: its inputs, not its refusal, are what the hole names).
    pub const IMAGE_GUEST_READ_BEFORE_REGISTERED: &str = "image_guest_read_before_registered";
    /// The staging buffer for the upload could not be made.
    pub const IMAGE_UPLOAD: &str = "image_upload_failed";
    /// Frame-start colour contents are DCC compressed, or the target has CMASK or FMASK planes (FAST_CLEAR or COMPRESSION): native uses neither.
    pub const TARGET_DCC: &str = "target_dcc";
    /// Frame-start texture contents are DCC compressed (native does not use DCC).
    pub const TEXTURE_DCC: &str = "texture_dcc";
    /// A DCC texture whose metadata the T# names was not proven cleared: the T# metadata address and extent are not the
    /// extent of a recorded fill (the extent is addrlib's for the allocation the T# describes: `texture_dcc_meta`). The
    /// frame's text says which.
    pub const TEXTURE_DCC_CLEAR: &str = "texture_dcc_clear_unproven";
    /// A DCC texture whose metadata the T# names was touched by a fill that does not cover the whole metadata range (it starts after
    /// the first byte of the range or ends before the last one): the fill stays pending for a target that binds the image, the
    /// texture keeps `texture_dcc`, and nothing is cleared. A named refusal with its own census count (once per metadata range and
    /// frame, counted only when the census tool asked); a fill that covers the range and more is `TEXTURE_DCC_CLEAR`.
    pub const TEXTURE_DCC_FILL_PARTIAL: &str = "texture_dcc_fill_partial";
    /// Census count, never a refusal (G391, `cgimgdcctex`): a DCC texture whose metadata a proven fill holds with the clear code 0x40,
    /// 0x80 or 0xC0 was cleared to the value that code means in the T#'s own format and number kind (`metaclear::dcc_clear_view`:
    /// "1" is 1.0 for a normalized or float channel, the maximum for an unsigned and the maximum of size minus one bits for a
    /// signed integer channel). The texture is the first user of the image: no target wrote it, so the T#'s format is the one the
    /// code is read in. The code 0x20 (the colour is in the writing target's clear registers, which a T# cannot read) is
    /// `metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD`.
    pub const TEXTURE_DCC_CLEAR_VIEW_FORMAT: &str = "texture_dcc_clear_view_format";
    /// Census count, never a refusal (`cgimgdcctex3`): the part of `TEXTURE_DCC_CLEAR_VIEW_FORMAT` whose mixed code (0x40, 0x80) was read with the
    /// T#'s "Alpha is on MSB" bit clear (a reversed component swap), where the alpha is stored channel 0 (`metaclear::dcc_clear_view`).
    pub const TEXTURE_DCC_CLEAR_REVERSED_SWAP: &str = "texture_dcc_clear_reversed_swap";
    /// The save holds texels read back from the old core's GPU image at this base, and they are not native's own image spec
    /// (format, size, layers, levels): the save's refusal of the GPU-written contents stands.
    pub const GPU_IMAGE_SAVED_SPEC_DIFFERS: &str = "gpu_image_saved_spec_differs";
    /// Frame-start depth contents are HTILE compressed (native does not use HTILE).
    pub const TARGET_HTILE: &str = "target_htile";
    /// The stencil plane's frame-start contents are not read yet.
    pub const TARGET_STENCIL: &str = "target_stencil";
    /// A held stencil aspect cannot supply the values of another metadata backing.
    pub const TARGET_STENCIL_STORAGE_CHANGED: &str = "target_stencil_storage_changed";
    /// A stencil aspect cannot be reused without proof of the same guest layout.
    pub const TARGET_STENCIL_LAYOUT_CHANGED: &str = "target_stencil_layout_changed";
    pub const TARGET_DEPTH_LAYOUT_CHANGED: &str = "target_depth_layout_changed";
    pub const SAVED_LAYOUT_FROM_CONSUMER: &str = "saved_layout_from_consumer";
    pub const SAVED_DEPTH_PRODUCER_UNIDENTIFIED: &str = "saved_depth_producer_unidentified";
    pub const SAVED_STENCIL_PRODUCER_UNIDENTIFIED: &str = "saved_stencil_producer_unidentified";
    pub const TARGET_DEPTH_STORAGE_CHANGED: &str = "target_depth_storage_changed";
    /// A sampled view of a held depth plane, refused by the field of its plane that differs (`PlaneLayout::view_field`): the
    /// view's layers reach past the plane's (after any growth the depth image may take), its levels are not the plane's, its
    /// slice description (swizzle mode, element size, size, linear pitch) is another, or its slice stride is another.
    pub const TEXTURE_DEPTH_VIEW_LAYERS: &str = "texture_depth_view_layers_beyond_plane";
    pub const TEXTURE_DEPTH_VIEW_LEVELS: &str = "texture_depth_view_levels_beyond_plane";
    pub const TEXTURE_DEPTH_VIEW_DESC: &str = "texture_depth_view_desc_changed";
    pub const TEXTURE_DEPTH_VIEW_STRIDE: &str = "texture_depth_view_stride_changed";
    /// A sampled depth view names more layers than the device's `maxImageArrayLayers` (VkPhysicalDeviceLimits, read from the
    /// device's report): the depth image cannot grow to them.
    pub const DEPTH_LAYERS_OVER_DEVICE_LIMIT: &str = "depth_layers_over_device_limit";
    /// A CUBE or CUBE_ARRAY view of a held depth image whose shape cannot be a cube (VkImageCreateInfo valid usage for
    /// `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`: "extent.width and extent.height must be equal, arrayLayers must be greater than
    /// or equal to 6"; VkImageViewCreateInfo: a cube array view's layerCount is a multiple of 6): a non-square image or a
    /// view whose layers are not whole cubes.
    pub const TEXTURE_DEPTH_CUBE_SHAPE: &str = "texture_depth_cube_shape";
    /// A CUBE or CUBE_ARRAY view of a multisampled depth image: VUID-VkImageCreateInfo-samples-02257 gives a multisampled image
    /// no `CUBE_COMPATIBLE`, so no cube view of it exists.
    pub const TEXTURE_DEPTH_CUBE_MSAA: &str = "texture_depth_cube_multisampled";
    /// A fill line, not a refusal: a square depth image of six layers or more made without `CUBE_COMPATIBLE` because the device
    /// does not offer the format and usage with it (`vkGetPhysicalDeviceImageFormatProperties`). A cube view of it later is
    /// refused `image_cube_compatible_unsupported`.
    pub const DEPTH_CUBE_NOT_OFFERED: &str = "depth_cube_not_offered";
    /// A compressed view (T# COMPRESSION_EN) of a depth plane names metadata (META_DATA_ADDRESS, META_PIPE_ALIGNED) other than
    /// the HTILE the depth target bound: another allocation.
    pub const TEXTURE_DEPTH_METADATA_BASE: &str = "texture_depth_metadata_base_differs";
    /// A compressed view (T# COMPRESSION_EN) of a depth plane the depth target bound without HTILE: the metadata it names is
    /// no allocation of this plane.
    pub const TEXTURE_DEPTH_METADATA_ON_PLAIN: &str = "texture_depth_metadata_on_plain_plane";
    /// A shader store into a depth plane through a T# with COMPRESSION_EN or WRITE_COMPRESS_ENABLE set (RDNA2 ISA Table 45
    /// bits 213, 212): a compressed store native has no form of.
    pub const TEXTURE_DEPTH_COMPRESSED_STORE: &str = "texture_depth_compressed_store";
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
    pub const TEXTURE_STENCIL_COMPRESSION_ON_PLAIN_PLANE: &str = "texture_stencil_compression_on_plain_plane";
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
    /// Census counts, never refusals (a name here is counted in the frame's summary line and nothing is refused for it): the T# uses the
    /// survey met with RESOURCE_LEVEL (w2 bit 31) = 0 (desc-0158: no public source defines 0; owner G345), and all T# uses it met.
    pub const NOTED_T_RESOURCE_LEVEL_0: &str = "noted_t_resource_level_0";
    pub const NOTED_T_RESOURCE_LEVEL_0_COMMANDS: &str = "noted_t_resource_level_0_commands";
    pub const NOTED_T_USES: &str = "noted_t_uses";
    /// Census counts, never refusals (covdesc2t R3, R4, R6, R7, R8; owner G397: a field or bit no AMD text defines is inert, counted): the T# uses the survey met
    /// with a nonzero value in a bit no source defines or none can see (`tsharp::INERT`, one count per use per row), with ARRAY_PITCH bits the T# type does not
    /// describe, with a LAST_LEVEL past the resource's chain taken as the chain's last level, and with the HEIGHT of a 1D T# (not read by a 1D access).
    pub const NOTED_T_W1_BIT29: &str = "noted_t_w1_bit29";
    pub const NOTED_T_W4_BITS_15_14: &str = "noted_t_w4_bits_15_14";
    pub const NOTED_T_W4_BITS_31_29: &str = "noted_t_w4_bits_31_29";
    pub const NOTED_T_W5_BITS_30_27: &str = "noted_t_w5_bits_30_27";
    pub const NOTED_T_BIG_PAGE: &str = "noted_t_big_page";
    pub const NOTED_T_MIN_LOD_WARN: &str = "noted_t_min_lod_warn";
    pub const NOTED_T_ARRAY_PITCH_INERT: &str = "noted_t_array_pitch_inert";
    pub const NOTED_T_MIP_RANGE_CLAMPED: &str = "noted_t_mip_range_clamped";
    pub const NOTED_T_1D_HEIGHT: &str = "noted_t_1d_height";
    /// A T# whose FORMAT id no AMD table defines (RDNA2 ISA Table 47, Mesa `GFX10_FORMAT`): read as INVALID, an unbound resource (covdesc2t2 R4). Counted per use.
    pub const NOTED_T_FORMAT_UNDEFINED: &str = "noted_t_format_undefined_as_unbound";
    /// A T# with a DST_SEL of 3, `SQ_SEL_RESERVED_1` (PAL), read as ONE (covdesc2t2 R5b). Counted per use.
    pub const NOTED_T_DST_SEL_RESERVED: &str = "noted_t_dst_sel_reserved_as_one";
    /// A T# whose FORMAT is INVALID (0) or undefined: an unbound resource, which returns 0,0,0,0 (RDNA2 ISA, "A resource set to all zeros acts as an unbound
    /// texture"), made as a 1x1 zero stand-in image of the shader's own dimension (covdesc2t2 R3). Counted per use (defined behavior, not an inert bit).
    pub const NOTED_T_UNBOUND: &str = "noted_t_unbound_resource";
    /// A T# whose MIN_LOD is past its multi-level view: the sampler of each (T#, S#) pair clamps to the view's last level (`tsharp::sampler_lod_floor`, covdesc2t6 R1). Counted per use.
    pub const NOTED_T_MIN_LOD_SAMPLER_CLAMP: &str = "noted_t_min_lod_sampler_clamp";
    /// An unbound resource that a shader both stores to and loads from: the stores are dropped and the loads return zero on the console, which one scratch
    /// image cannot give (a load would read what a store wrote): refused by name (covdesc2t2 R3). The PC way is a null storage image descriptor (robustness2
    /// `nullDescriptor`: reads zero, writes discarded), which the image store has no surface for (every surface is a `VkImage` with a layout and a barrier); an integer scratch
    /// stand-in of an atomic that returns no value (covdesc2t3 R3b) reads nothing and is not this refusal.
    pub const TEXTURE_UNBOUND_STORAGE_READ: &str = "texture_unbound_storage_read";
    /// An unbound T# (FORMAT INVALID or in no AMD table) that the PS5 reads as zeros and drops the writes of, in a form no image can serve (a returning atomic, a store beside a
    /// load, a depth comparison of a 3D or multisampled resource): the PC way is a null descriptor (VK_EXT_robustness2 `nullDescriptor`: loads return zero, stores and atomics are
    /// discarded), and this device does not offer the feature (covdesc2t4).
    pub const TEXTURE_NULL_DESCRIPTOR: &str = "texture_null_descriptor_unavailable";
    /// Census count, never a refusal (G391, `cgimgpipes`): the surfaces the frame put in the store whose layout takes the chip-wide pipe input without a
    /// game record of its own (`detile::pipes_chip_wide`: an XOR mode with a pattern table at an element size the game's records of modes 24 and 27
    /// do not cover), once each by base.
    pub const DETILE_PIPES_CHIP_WIDE: &str = "detile_pipes_chip_wide";
    /// Census count, never a refusal (a device that offers neither an f32 flush nor an f32 preserve mode, the owner's choice (c) of 12-09, G374): the
    /// modules, once each, of the frame's draws and dispatches whose f32 denormals were left to the device (`spirv_code::denorm32_left`). The
    /// same row, from the same name, is counted at module load and in a store build's output (`rdna::translate::floatmode::refusal`).
    pub const FLOAT_DENORM32_DEVICE_CHOICE: &str = rdna::translate::floatmode::refusal::DENORM32_DEVICE_CHOICE;
    /// Census count, never a refusal: the buffers of the frame's draws and dispatches bound by the arena run behind their base, a V# that checks no
    /// byte offset (RDNA2 ISA 8.1, Table 35, OOB_SELECT 1 and 2) or a pointer no proof bounds. The translation names each lane that leaves the run to
    /// the refusal ring (`buffer_unchecked_out_of_extent`, `global_out_of_extent`). Counted at 0 in a frame whose V#s all check the offset.
    pub const BUFFER_UNBOUNDED_ARENA_RUN: &str = "buffer_unbounded_arena_run";
    /// Census count, never a refusal: the surfaces (by T# base, once each a frame) read through a linear block-compressed 2D T# with a custom
    /// pitch, whose field the engine takes as texels (`images/linearpitch.rs`, rule 5).
    pub const TEXTURE_LINEAR_BC_PITCH_TEXELS: &str = "texture_linear_bc_pitch_texels";
    /// Census count, never a refusal (cgimgscaled, owner G391): the modules, once each, of the frame's draws and dispatches that store a
    /// scaled texel buffer format (USCALED, SSCALED) through the raw route, which converts the float as the ISA's `V_CVT_U32_F32` /
    /// `V_CVT_I32_F32` do and saturates to the component (`mem::raw_encode`); `fmtbuf::raw_is_scaled`.
    pub const TEXEL_SCALED_STORE_CVT_RULE: &str = "texel_scaled_store_cvt_rule";
    /// Census count, never a refusal (owner G391): the pre-draw plane copies the frame's draws sampled instead of the depth or stencil plane they
    /// also write (`standin::PREDRAW_COPY`).
    pub const TEXTURE_IS_TARGET_PREDRAW_COPY: &str = super::standin::PREDRAW_COPY;
    /// Census counts, never refusals, of the compute launch (`compute::direct_launch`, `compute::wave_order`; owner G391): the dispatches whose
    /// program's result can depend on the order of its waves and ran as ordinary dispatches (the ISA promises no order, so any order is a valid
    /// result); the dispatches with COMPUTE_SHADER_EN clear, which launch no waves; the dispatches whose DIM is below COMPUTE_START on some
    /// axis, which launch nothing.
    pub const DISPATCH_ORDER_ANY_VALID: &str = "dispatch_order_any_valid";
    pub const COMPUTE_SHADER_EN_CLEAR_NOOP: &str = "compute_shader_en_clear_noop";
    pub const DISPATCH_START_PAST_END: &str = "dispatch_start_past_end";
    /// Census counts of the dispatch initiator bits that change nothing a program can read (`compute::launch_rule_notes`; owner G391): ORDERED_APPEND_ENBL or
    /// ORDERED_APPEND_MODE set on a program with no ordered-count instruction, and TUNNEL_ENABLE set.
    pub const DISPATCH_ORDERED_APPEND_NOOP: &str = "dispatch_ordered_append_noop";
    pub const DISPATCH_TUNNEL_NOOP: &str = "dispatch_tunnel_noop";
    /// Census counts of the second pass of the compute dispatch registers (`compute::launch_rule_notes`, covcomp2): dispatch initiator bits 12 (RESERVED)
    /// and 14 (RESTORE), taken as no effect (best evidence, owner G391: named by Mesa and Linux, no source gives an effect); a dispatch whose last
    /// thread group is partial and was launched the PC way (`compute::whole_launch`, `Launch::Tail`); NUM_THREAD_PARTIAL halves with PARTIAL_TG_EN clear,
    /// taken as no effect (the bit is the enable); and an indirect dispatch in threads, whose last group the device makes (covcomp3: the arguments job writes the counts the module reads; a count, not a gap).
    pub const DISPATCH_INITIATOR_RESERVED_INERT: &str = "dispatch_initiator_reserved_inert";
    pub const DISPATCH_INITIATOR_RESTORE_INERT: &str = "dispatch_initiator_restore_inert";
    pub const DISPATCH_PARTIAL_TAIL: &str = "dispatch_partial_tail";
    pub const DISPATCH_PARTIAL_COUNT_WITHOUT_ENABLE: &str = "dispatch_partial_count_without_enable";
    pub const DISPATCH_INDIRECT_THREAD_DIMS_TAIL: &str = "dispatch_indirect_thread_dims_tail";
    /// A dispatch with PARTIAL_TG_EN and a count of 0 on an axis (covcomp4): the last group of that axis has no threads and the launch has one group less
    /// on it (`PartialTail::empty_last`, best evidence `partial_count_zero_last_group_empty`). A count of the census, not a gap.
    pub const DISPATCH_PARTIAL_EMPTY_LAST: &str = "dispatch_partial_empty_last";
    /// The launch rows, in the order `launch_counts` keeps them.
    pub const LAUNCH_ROWS: [&str; 11] = [DISPATCH_ORDER_ANY_VALID, COMPUTE_SHADER_EN_CLEAR_NOOP, DISPATCH_START_PAST_END, DISPATCH_ORDERED_APPEND_NOOP, DISPATCH_TUNNEL_NOOP,
        DISPATCH_INITIATOR_RESERVED_INERT, DISPATCH_INITIATOR_RESTORE_INERT, DISPATCH_PARTIAL_TAIL, DISPATCH_PARTIAL_COUNT_WITHOUT_ENABLE, DISPATCH_INDIRECT_THREAD_DIMS_TAIL, DISPATCH_PARTIAL_EMPTY_LAST];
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


































// ---------------------------------------------------------------------------------------------
// Targets from registers (pure)
// ---------------------------------------------------------------------------------------------

























// ---------------------------------------------------------------------------------------------
// Upload planning (pure)
// ---------------------------------------------------------------------------------------------






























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
    /// The window of slices (first, count) of a storage view of a 3D image that is not the whole volume (`VkImageViewSlicedCreateInfoEXT`); (0, 0) adds nothing.
    slices: (u32, u32),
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








struct Entry {
    /// The image was made with `CUBE_COMPATIBLE`: a CUBE or CUBE_ARRAY view of it can be made.
    cube_ok: bool,
    /// The image was made with `2D_VIEW_COMPATIBLE` (`createinfo::view2d_flag`: a volume, where the device offers a 2D view of a volume; never a sparse image):
    /// a sampled or storage 2D view of it can be made (`createinfo::view2d_refusal`, asked where the view is made).
    view2d_ok: bool,
    /// The layers of the image that hold the device's value for a non-resident region (`Layer::DeviceValue`), as sorted disjoint runs
    /// `[first, end)`: the upload read the arena's zero bytes under a span the save names non-resident (Vulkan, `residencyNonResidentStrict`: "as if the
    /// resource was populated with 0"). A read through a view that meets a run is counted (`prt_nonresident_device_value`), never refused; the
    /// layers of a sparse image that are unbound are the same runs. Empty for every image with no non-resident byte.
    device_value: Vec<(u32, u32)>,
    /// The image's sparse-residency record (`images/sparse`): None for every image made as before (placer-bound dense memory). Set only by the
    /// sparse creation path (piece prtb2make); until then it is None everywhere.
    sparse: Option<sparse::SparseId>,
    /// The sRGB twin of the image's format the image was made viewable as (`MUTABLE_FORMAT` and a format list of exactly the format and
    /// its twin, `images/create.rs`): an sRGB view of the image (`ViewKey::format`) can be made. None: it was not.
    srgb_pair: Option<vk::Format>,
    /// DC3: R32 storage view formats admitted when this image was created (`images/create.rs` storage_class_list); None: no class list.
    class_list: Option<[vk::Format; 3]>,
    /// The record of an image made dense by a named fallback of the sparse route (`images/sparse/dense.rs`, route C): None for every other image.
    dense: Option<sparse::dense::Dense>,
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
    /// The hole names a later frame's first touch carried instead of `pending` (fixlive6d, `heldlevels.rs`): when `touch` replaces the pending names by
    /// `carry_incomplete`, the names it replaced (and the names an earlier carry held), so the owner of `carry_incomplete` is the owner of what it
    /// carried. Empty for a surface that was never carried, or carried with nothing pending.
    carried: Vec<String>,
    /// A texture made by a store-only view: the frame-start hole names of its old bytes, not yet named (`defer_start_holes`).
    /// The first read that reaches a (level, layer) the ledger finds unproven names them (`NativeImages::name_deferred_holes`).
    deferred: Vec<String>,
    /// The mip levels (first, last) whose bytes were looked up in the save and uploaded: the creating T#'s view
    /// interval, or every level. A later T# of this base may only view levels inside it.
    filled: (u32, u32),
    /// DCC or HTILE metadata is on (its frame-start contents are not the memory's bytes).
    metadata: bool,
    /// The surface's compression is on for its whole life: set by the T# (`Compression Enable`) or the target registers (DCC, HTILE) of any use of it, and
    /// by a start hole, never cleared (`NativeImages::note_compression`). `metadata` is only the frame-start hole (a proven or saved start has none);
    /// this flag stays, so bytes the arena holds over the surface are never taken for its texels (`refill.rs`, `refill_plan`).
    dcc: bool,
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
    /// The arena's write stamp at which the stencil plane's never-held bytes were copied into the stencil aspect
    /// (`heldstencil.rs`, fixlive6c): the aspect holds the memory's bytes as of that stamp, so a buffer write over the plane that is not newer than it is
    /// in the image (`check_stencil_read`). None means no such copy. Zero marks a copy invalidated by a write,
    /// so the plane still owes a refill after the arena drops its write record.
    stencil_served: Option<u64>,
    /// The bind's HTILE carries stencil ([`TargetSpec::stencil_tiled`]).
    stencil_tiled: bool,
    /// The swizzle mode of the stencil plane's memory (DB_STENCIL_INFO, [`TargetSpec::stencil_sw_mode`]): what an image that
    /// takes the plane (`depth_plane_to_colour`) is made with, so the depth bind that follows finds it (`holds_stencil_plane`).
    stencil_sw_mode: u32,
    /// Checked allocation identity for every native depth or stencil aspect.
    depth_layout: Option<DepthLayout>,
    depth_contents: Option<Box<DepthContents>>,
    /// Samples per pixel: 1, or 2, 4 or 8 for a multisampled image (`msaaimg`).
    samples: u32,
    /// A multisampled colour image made with the storage use (the engine's kernels can write and read its fragments); false for a plain image.
    msaa_storage: bool,
    /// A multisampled colour image made for the attachment route (`msaaroute`): `MUTABLE_FORMAT` and a colour attachment use, no storage use, on a device without
    /// `shaderStorageImageMultisample` (or one that lists no count with it); its integer views are written by a sample-masked draw and read by a fetch.
    msaa_attach: bool,
    /// Whether a draw may read the cell of this image it renders into (`draw::bind_texture`): decided by the image's own life, see [`Feedback`].
    feedback: Feedback,
    /// A multisampled depth image made with `SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT` (`msaaimg::create_flags`): it can be rendered under custom locations.
    locations: bool,
}

/// The attachment feedback loop (VK_EXT_attachment_feedback_loop_layout) state of an image. A usage bit cannot be added to a live image, so an
/// image a draw feeds back is made again with it (`NativeImages::regrow`), once in its life; every other image is made as it always was.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Feedback {
    /// Never asked for: made without `ATTACHMENT_FEEDBACK_LOOP`.
    #[default]
    No,
    /// A draw met the image's own colour cell as its texture on a device that offers the loop (`ImageStore::want_feedback`): the next bind of
    /// the target makes the image again with the usage bit.
    Asked,
    /// Made with `ATTACHMENT_FEEDBACK_LOOP` (and COLOR_ATTACHMENT, SAMPLED).
    Made,
    /// Made again for the loop and the device did not list the usage for its shape: the draw keeps its named refusal.
    Unavailable,
}

/// An image of a base that another shape (format or size) of the same memory took the place of: its ledger rows, and
/// whether a later shape's writer may have overwritten its memory (then its bytes are not the memory's).
struct Parked<D: ImageDiagnostics = NoDiag> {
    e: Entry,
    rows: Rows<D>,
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
    /// The colour image of a lent depth image's HTILE-tiled stencil plane (`depth_lend.rs`): dropped at the bind, not copied.
    StencilKept,
}

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// What it holds of the budget (`memstat`).
    bytes: u64,
    /// The queue slot whose call recorded the work that reads it (`ledger.slot`): a live engine ties it to that queue's timeline
    /// (`stagingretire`).
    slot: usize,
    /// A buffer of the staging list (`stagingpool`), with its GPU address: it goes back to the list when freed, not to the device.
    pooled: Option<u64>,
}

/// The seam's [`ImageStore`] on the Vulkan device.
#[derive(Default)]
pub(super) struct NativeImages<D: ImageDiagnostics = NoDiag> {
    initialization_at: Option<compute::At>,
    initialization_writes: Vec<Vec<super::resource::RecordedWrite>>,
    initialization_sources: Vec<vk::Image>,
    color_replacements: Vec<target_spec::ColorReplacement>,
    texture_decode: tsharp::DecodeState,
    depth_bindings: depth_layout::DepthBindings,
    /// The engine-made images of a form (`images/shadow.rs`, unit N20-DC3): a volume read as 2D, an image read in another class. Empty for every dispatch that names none.
    shadows: shadow::Shadows,
    sampler_cache: samplercap::SamplerCache,
    contents: ledger::Contents<D>,
    transfers: stagingretire::TransferStaging,
    retirement: evict::Retirement,
    freshness: fresh::Freshness,
    active: create::ActiveImages,
    aliases: alias::Overlaps,
    /// `--run-all` stand-ins (`images/standin.rs`): off unless `ImageStore::set_run_all` turned them on.
    stand: standin::State,
    /// The sparse residency state (`images/sparse/make.rs`): what the device offers, the binder and page pool, the records of the sparse images.
    sparse: sparse::make::State,
    recorders: diagnostics::RecorderState<D>,
    guest_reads: guestsync::GuestReads,
    srgb_views: srgbpair::ViewFamily,
    refills: refill::RefillState,
    frame_census: diagnostics::FrameCensus,
    /// The swizzle mode of the colour target a draw last bound at each guest base (`note_display_sw`; N8c): the first source of the mode a display
    /// buffer read from memory is laid out in (`display_memory::display_sw_mode`). Bounded (`display_memory::SW_MEMORY_CAP`); not part of any proof.
    display_sw: HashMap<u64, u32>,
    /// The process device, set by the first store method that makes or hands out a device object (`device`). A store that never made one
    /// (the pure tests' stores hold made-up handles that no device made) has none: its drop, its reaper and its flip's reap never reach
    /// the process device, which another test may be using. Vulkan, vkDestroyImage: the image "must be a valid VkImage handle".
    device: std::sync::OnceLock<&'static crate::gpu::vk::Ctx>,
}

/// Surfaces a live engine retired, freed, and holds waiting for their queues (the `NFRAME LIVE` row).
static BURIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FREED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WAITING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Surfaces and parked images retired because the game gave their memory back.
static DECOMMIT_RETIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn decommit_retired() -> u64 {
    DECOMMIT_RETIRED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether guest [start, end) meets a range of `gone` (sorted by start, no two overlapping): one binary search.
fn meets_sorted(gone: &[(u64, u64)], start: u64, end: u64) -> bool {
    let i = gone.partition_point(|&(_, e)| e <= start);
    gone.get(i).is_some_and(|&(s, _)| s < end)
}

/// (surfaces retired, images freed, retired images still waiting) of a live engine since the process began.
pub fn retire_counts() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (BURIED.load(Relaxed), FREED.load(Relaxed), WAITING.load(Relaxed))
}

/// G487 carry: a flip presented a display image no proof backs (`display_source`: a color load hole, or an image no command that ran wrote).
/// Counted under `present_display_unproven` (the present row's counter), and the first few are logged by address and reason. One relaxed add
/// on the unproven path only.
fn note_present_display_unproven(base: u64, reason: &'static str) {
    static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    super::livepresent::note_display_unproven();
    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        crate::info!("NFRAME LIVE present_display_unproven base={base:#x} reason={reason}");
    }
}

/// A surface retired at reap `at` may be freed from reap `at + 2` on, once the queues are done with it.
fn retired_long_enough(at: u64, now: u64) -> bool {
    at.saturating_add(2) <= now
}

/// The clear value whose stored bits are `byte` in every byte of the texel, for a colour format: the exactness rule.
/// Byte 0x00 is zero bits in every colour format (integer zero, +0.0, normalized zero). Byte 0xFF is all ones: 1.0 in
/// UNORM and SRGB (every component at its maximum code), the component maximum in UINT, -1 in SINT. FLOAT and SNORM
/// have no exact value for all ones (a NaN, and a code that is not -1.0), so 0xFF is refused there; any other byte
/// has no proven value here. Depth and compressed formats are not modelled.
pub fn fill_clear_value(format: vk::Format, byte: u8) -> Result<vk::ClearColorValue, &'static str> {
    use rdna::format::Num;
    let color = format_table::color(format).filter(|f| !f.compressed()).ok_or(name::FILL_FORMAT)?;
    match (byte, color.kind) {
        (0, Num::Uint | Num::Sint) => Ok(vk::ClearColorValue { uint32: [0; 4] }),
        (0, _) => Ok(vk::ClearColorValue { float32: [0.0; 4] }),
        (0xFF, Num::Unorm | Num::Srgb) => Ok(vk::ClearColorValue { float32: [1.0; 4] }),
        (0xFF, Num::Sint) => Ok(vk::ClearColorValue { int32: [-1; 4] }),
        (0xFF, Num::Uint) => {
            let max = format_table::all_ones_uint(format).ok_or(name::FILL_VALUE_UNPROVEN)?;
            Ok(vk::ClearColorValue { uint32: max })
        }
        (0xFF, _) => Err(name::FILL_CLEAR_INEXACT),
        _ => Err(name::FILL_VALUE_UNPROVEN),
    }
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
    depth_layout: Option<DepthLayout>,
    /// A depth target's stencil plane in the game's memory: its guest base and DB_STENCIL_INFO swizzle mode (one byte a texel, `levels` 1, `layers` as the image's), set
    /// whether or not its contents are a hole. The sparse path (`sparse::attempt`) follows the plane's own residency; None where the target names no plane of its own.
    stencil_plane: Option<(u64, u32)>,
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
    /// Samples per pixel: 1, or 2, 4 or 8 (`msaaimg`); the layout is then `NativeLayout::for_game_msaa`'s.
    samples: u32,
    /// A multisampled depth image made with `SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT` (`msaaimg::create_flags`).
    locations: bool,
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
    /// A layer the save names non-resident (a PRT aperture's unmapped memory) that the image holds as the device's value for a non-resident
    /// region (`Entry::device_value`): a read of it gives that value (Vulkan, `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`:
    /// "access to non-resident regions of resources will be guaranteed to return values as if the resource was populated with 0"), counted
    /// under `prt_nonresident_device_value`, never refused (owner G391). `classify_layer` does not make it (it needs the image's own marks:
    /// `NativeImages::touch` does); `first_touch` keeps a surface whose layer is one when the layer is still non-resident, as it keeps a
    /// `Proven` one (the bytes the image holds there are the zero bytes the device would give), and for a surface native wrote it is
    /// `Gpu`-like (the save proves nothing there).
    DeviceValue,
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

/// [`classify_layer`] for a layer of an image that may hold the device's value there (`Entry::device_value`): `marked` (the image made the layer so) and the
/// layer still non-resident (`still_non_resident`) is `Layer::DeviceValue`; a marked layer that is now mapped is `Other` (the image holds zero bytes, not the
/// save's, so the surface is made again); an unmarked layer is the save's own class, as before.
pub fn classify_marked_layer(marked: bool, still_non_resident: bool, save_hole: Option<&str>, held: bool) -> Layer {
    match (marked, still_non_resident) {
        (true, true) => Layer::DeviceValue,
        (true, false) => Layer::Other,
        (false, _) => classify_layer(save_hole, held),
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
///
/// A `Layer::DeviceValue` layer (non-resident then and now, the image holds the device's value there) counts as `Proven` in rule 4 and as `Gpu` in
/// rules 2 and 5: the save proves no byte there and none is owed.
pub fn first_touch(f: &TouchFacts<'_>) -> Touch {
    if !f.same_spec || f.layers.is_empty() {
        return Touch::Replace;
    }
    if f.native_made {
        return if f.layers.iter().all(|l| matches!(*l, Layer::Gpu | Layer::DeviceValue)) {
            if f.created_holes || f.incomplete { Touch::KeepNamed } else { Touch::Keep }
        } else {
            Touch::Replace
        };
    }
    if !f.created_holes && !f.stale && f.layers.iter().all(|l| matches!(*l, Layer::Proven | Layer::DeviceValue)) {
        return Touch::Keep;
    }
    if f.saved_gpu && !f.created_holes && !f.stale && f.layers.iter().all(|l| matches!(*l, Layer::Gpu | Layer::DeviceValue)) {
        return if f.incomplete { Touch::KeepNamed } else { Touch::Keep };
    }
    Touch::Replace
}

// ---------------------------------------------------------------------------------------------
// Depth and stencil planes (pure)
// ---------------------------------------------------------------------------------------------
























impl NativeImages {
    pub fn new() -> Self {
        Self::default()
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(super) fn capture_initializations<T>(
        &mut self, at: compute::At, bind: impl FnOnce(&mut Self) -> T,
    ) -> (T, Vec<Vec<super::resource::RecordedWrite>>, Vec<vk::Image>) {
        self.initialization_at = Some(at);
        let result = bind(self);
        self.initialization_at = None;
        (result, std::mem::take(&mut self.initialization_writes), std::mem::take(&mut self.initialization_sources))
    }

    fn resource_backing(
        &self, arena: &dyn Arena, reach: super::resource::Region,
    ) -> Result<Vec<super::resource::Backing>, &'static str> {
        self.resource_backing_parts(arena, reach).map(|backed| backed.runs)
    }

    /// The runs of the guest bytes of `reach` that have memory, and the device ranges of the rest (unit FL). The one place a sparse image's
    /// non-resident blocks are told from a gap: `resource_bound_ranges` names the bytes some block is bound to, the runs are asked for those
    /// bytes only, and the device ranges are the bytes of the reach in none of them, from the same answer (one map state). A case that is no
    /// device value (`arena_gap`, with its case printed) is refused as before. A reach that is not a sparse image's, or has no unbound block,
    /// has no device range and its runs are what the old whole-reach question gave. A caller that walks the runs and expects the whole reach
    /// covered must take the device ranges too (`reachbacking.rs`); one that builds a store for each run it is given needs nothing more.
    fn resource_backing_parts(
        &self, arena: &dyn Arena, reach: super::resource::Region,
    ) -> Result<reachbacking::ReachBacking, &'static str> {
        use super::resource::{CpuWriteHistory, Resource, checked_end};
        let end = checked_end(reach.bytes)?;
        let mut bound = vec![(reach.bytes.base, end)];
        if let Resource::Image { surface, id, .. } = reach.resource {
            use super::resource::ResourceHistory;
            if self.contents.ledger.history.identity(surface)? != id {
                return Err("resource_image_inactive");
            }
            let held = self.active.surfaces.get(&self.canon(surface.base))
                .filter(|entry| entry.image == surface.image)
                .ok_or("resource_image_inactive")?;
            if held.sparse.is_some() || held.dense.is_some() {
                bound = self.resource_bound_ranges(held, reach)?;
            }
        }
        let cpu = super::cpu_writes::CpuWrites;
        let mark = arena.range_mark().ok_or("resource_backing_mark_unavailable")?;
        let direct = crate::mem::direct_backing_runs(mark.map, &bound)
            .ok_or("cpu_write_mapping_changed")?;
        let mut runs = Vec::with_capacity(direct.len());
        for run in direct {
            let mut captured = cpu.capture(GuestRange { base: run.guest, len: run.backing.len })?.run;
            if captured.mark.map != mark.map || captured.storage != super::resource::Storage::Direct(run) {
                return Err("cpu_write_mapping_changed");
            }
            captured.mark = mark;
            runs.push(captured);
        }
        if cpu.generation().0 != mark.map {
            return Err("cpu_write_mapping_changed");
        }
        Ok(reachbacking::ReachBacking { runs, device: reachbacking::unbound_parts(reach.bytes, &bound)? })
    }

    /// E calls this for an incompatible view before the legacy reshape
    /// check. The destination layout belongs to the requested lifetime. The
    /// held version contributes only to D's decision and supplies no texels.
    pub(super) fn prepare_lifetime_clear(
        &self, held: &super::resource::ResourceVersion, current: super::resource::Backing,
        target: super::resource::ImageId, allocation: u64, requested: &super::resource::ImageLayout,
        access: super::resource::Access, evidence: Option<super::resource::LifetimeClearEvidence<'_>>,
    ) -> Result<super::resource::LifetimeClear, &'static str> {
        let decision = Self::plan_resource_view_in(
            &self.contents.ledger.history, None, held, current, target, allocation,
            requested, None, None, None, access, self.carrying(),
        )?;
        super::resource::LifetimeClear::prove(decision, target, requested, evidence, access)
    }

    fn register_bound_surface(&mut self, surface: Surface) -> Result<Surface, &'static str> {
        self.register_bound_surface_related(surface, None)
    }

    fn register_bound_surface_related(
        &mut self, surface: Surface, related: Option<super::resource::ImageId>,
    ) -> Result<Surface, &'static str> {
        use super::resource::{ImageLayout, ResourceHistory};
        if !self.retirement.live_retire || surface.is_null() {
            return Ok(surface);
        }
        let base = self.canon(surface.base);
        let held = self.active.surfaces.get(&base).filter(|entry| entry.image == surface.image)
            .ok_or("resource_image_inactive")?;
        for aspect in [vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
            if !surface.aspect.contains(aspect) {
                continue;
            }
            let plane_view = Surface { aspect, ..surface };
            if self.contents.ledger.history.identity(plane_view).is_ok() {
                continue;
            }
            let layout = if aspect == vk::ImageAspectFlags::STENCIL {
                held.depth_layout.and_then(|layout| layout.stencil).ok_or("resource_image_layout_unavailable")?
                    .raw_db_layout(DsPlane::Stencil, held.samples > 1)?
            } else {
                held.layout.as_ref().map_err(|why| why.name())?.clone()
            };
            let (base, len) = if aspect == vk::ImageAspectFlags::STENCIL { held.stencil } else { held.range }
                .ok_or("resource_image_layout_unavailable")?;
            let metadata: Arc<[GuestRange]> = self.meta_span(surface.base, held)
                .map_or_else(|| Arc::from([]), |(start, end)| Arc::from([GuestRange { base: start, len: end - start }]));
            let layout = Arc::new(ImageLayout {
                format: held.format, aspect,
                extent: vk::Extent3D { width: held.width, height: held.height, depth: held.depth },
                layers: held.layers, samples: held.samples, stride: layout.slice_size,
                layout: Arc::new(layout), plane: GuestRange { base, len }, metadata,
            });
            let id = self.contents.ledger.history.register_view_layout(surface.image, related, layout)?;
            self.contents.ledger.history.bind_view(id, plane_view)?;
        }
        Ok(surface)
    }

    fn color_replacement_owner(&self, plane: GuestRange) -> Result<Option<vk::Image>, &'static str> {
        let Some(entry) = self.active.surfaces.get(&plane.base) else { return Ok(None) };
        let end = super::resource::checked_end(plane)?;
        // Retiring the same-base entry would also retire any surviving
        // planes or tails. That case needs to park the owner instead.
        if entry.range.is_none() || entry.backing_ranges().any(|(base, len)| {
            base < plane.base || base.checked_add(len).is_none_or(|last| last > end)
        }) {
            return Err("resource_replacement_retained_tail");
        }
        Ok(Some(entry.image))
    }

    /// Allocation only. There is no initial upload or diagnostic pattern in
    /// a lifetime whose first producer is already identified.
    fn make_empty_color_lifetime(
        &mut self, plan: Plan, purpose: Purpose, metadata: Arc<[GuestRange]>,
    ) -> Result<(Entry, super::resource::Region), &'static str> {
        use super::resource::{ImageLayout, Region, Resource, checked_end};
        let aspect = vk::ImageAspectFlags::COLOR;
        let layout = plan.layout.as_ref().map_err(|why| why.name())?.clone();
        let stride = layout.slice_size;
        let plane = GuestRange {
            base: plan.base,
            len: stride.checked_mul(u64::from(plan.layers)).ok_or(metaclear::name::EXTENT_UNPROVEN)?,
        };
        checked_end(plane)?;
        if plan.samples != 1 || plan.volume || plan.levels != 1 || layout.level_bytes(0) != Some((0, stride)) {
            return Err(metaclear::name::EXTENT_UNPROVEN);
        }
        let request = createinfo::Request::of(&plan);
        let spec = self.create_spec(&request)?;
        if crate::gpu::offer::current().is_some_and(|offer| !request.extent_fits(offer, spec.cube_ok)) {
            return Err(name::IMAGE_OVER_LIMIT);
        }
        let usage = if purpose == Purpose::Color { vk::ImageUsageFlags::COLOR_ATTACHMENT }
            else { vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED };
        if !spec.usage.contains(usage) {
            return Err(name::IMAGE_FORMAT_USAGE);
        }
        let unorm = self.srgb_views.unorm_family.contains(&plan.base);
        let byte_pair = srgbpair::byte_sample_format(plan.format, false, plan.layers, plan.levels);
        let srgb_pair = if byte_pair.is_some() || unorm || self.srgb_views.srgb_family.contains(&plan.base) {
            self.srgb_pair_for(plan.format, spec.usage, spec.cube_ok, false,
                (plan.width, plan.height, plan.layers, plan.levels), unorm)
        } else {
            None
        };
        let (image, memory) = self.make_image(&spec, srgb_pair, &self.sharing_for_new_image())?;
        let mut entry = Entry {
            image, memory, format: plan.format, width: plan.width, height: plan.height,
            levels: plan.levels, layers: plan.layers, sw_mode: plan.sw_mode, depth: 1,
            volume: false, aspect, made: plan.made, views: HashMap::new(),
            last: None, bound_writer: None, pending: Vec::new(), carried: Vec::new(),
            deferred: Vec::new(), filled: (1, 0), metadata: false, dcc: false,
            touched: self.contents.frame_no, native_made: false, created_holes: true,
            alias_holes: AliasHoles::default(), prior_shape_wrote: false, stale: false,
            incomplete: false, saved_gpu: false, range: Some((plane.base, plane.len)),
            slice: Some(stride), slice_extent: plan.slice_extent, stencil: None,
            layout: plan.layout, stencil_hole: false, stencil_fill: None,
            stencil_absorbed: false, stencil_served: None, stencil_tiled: false, stencil_sw_mode: 0,
            depth_layout: None, depth_contents: None, samples: 1, msaa_storage: false, msaa_attach: false,
            feedback: Feedback::No, locations: false, cube_ok: spec.cube_ok, view2d_ok: spec.view2d_ok(),
            device_value: Vec::new(), sparse: None, srgb_pair, class_list: create::storage_class_list(&spec, srgb_pair), dense: None,
        };
        let result = (|| {
            let key = ViewKey {
                ty: if entry.layers == 1 { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY }.as_raw(),
                format: entry.format.as_raw(), aspect: aspect.as_raw(), comps: [0; 4],
                levels: (0, 1), layers: (0, entry.layers), min_lod: 0, slices: (0, 0), purpose,
            };
            let view = Self::view_in(&mut entry, plane.base, key)?;
            let surface = Surface { base: plane.base, image, view, format: plan.format, extent: spec.extent, aspect, image_aspect: aspect };
            let layout = Arc::new(ImageLayout {
                format: plan.format, aspect, extent: spec.extent, layers: entry.layers,
                samples: entry.samples, stride, layout: Arc::new(layout), plane, metadata,
            });
            Self::check_resource_layout(&layout)?;
            let id = self.resource_history().register(image, None, layout)?;
            self.bind_resource_view(id, surface)?;
            let span = Span { base: plane.base, lo: 0, hi: 0, first: 0, count: entry.layers };
            Ok(Region { resource: Resource::Image { id, surface, span }, bytes: plane, rect: None, z: None, samples: None })
        })();
        match result {
            Ok(region) => Ok((entry, region)),
            Err(why) => {
                self.bury(entry);
                Err(why)
            }
        }
    }

    /// The process device, for a store method that makes or hands out a device object: the store remembers that it owns some from now on
    /// (`owned_device`). Cost: one atomic load after the first call; nothing per draw or dispatch.
    #[inline]
    pub(super) fn device(&self) -> &'static crate::gpu::vk::Ctx {
        self.device.get_or_init(ctx)
    }

    /// The device if this store ever made a device object, else None: what a destroy, a reap or a drop may touch.
    #[inline]
    pub(super) fn owned_device(&self) -> Option<&'static crate::gpu::vk::Ctx> {
        self.device.get().copied()
    }

    /// What the store holds at a flip's display address, as `livepresent::Absence::classify` takes it (read only, nothing is chosen or
    /// replaced): an image bound at exactly this base; another base's backing range that holds the address (an overlap is named, never taken);
    /// whether a command fetched it for writing this frame (`attempted`); and authority of an earlier frame or shape, or of a saved block
    /// that differs. Cost: three ledger lookups, and one pass over the surfaces only when none is at the address.
    pub(super) fn display_facts(&self, base: u64) -> super::livepresent::DisplayFacts {
        let entry = self.active.surfaces.get(&base);
        let image = entry.is_some_and(|e| e.last.is_some());
        super::livepresent::DisplayFacts {
            address: base,
            image,
            inside_other: !image && self.active.surfaces.iter().any(|(&other, e)| other != base && e.range.is_some_and(|(at, len)| base >= at && base - at < len)),
            attempted: self.contents.ledger.attempted.range((base, 0)..=(base, u32::MAX)).next().is_some(),
            earlier_authority: entry.is_some_and(|e| e.native_made || e.prior_shape_wrote || e.stale),
        }
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// `ImageStore::mark_written_cover`; `handoff` false is the write that only unproves its partners (a test of that rule).
    pub(super) fn mark_written_cover_with(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: Must, handoff: bool) {
        self.note_depth_gpu_write(base, lo, hi, layers);
        self.stand.epoch += 1;
        // A write that overwrote every texel of the cells it names (a clear, a whole cover) put those cells' bytes in the surface's image: a
        // partner over them is owed them. A write of part of a cell leaves the rest of its bytes to whoever held them: today's mark.
        if handoff && must == Must::Whole {
            self.alias_wrote(base, Some((lo, hi, layers)));
        } else if handoff {
            // A part of the cells (ALIAS-11): handed over whole where each cell held the memory's newest bytes before the write.
            self.alias_wrote_part(base, Some((lo, hi, layers)));
        } else {
            self.alias_write_extent(base, Some((lo, hi, layers)));
        }
        // A rectangle names texels of one level, in that level's extent; a surface whose levels have no 2D extent (a volume), or
        // that is not held, proves nothing.
        let must = match must {
            Must::Rect { rect, .. } => match self.active.surfaces.get(&base) {
                Some(e) if lo == hi && !e.volume && lo < e.levels => Must::Rect { rect, extent: ((e.width >> lo).max(1), (e.height >> lo).max(1)) },
                _ => Must::Nothing,
            },
            m => m,
        };
        self.contents.ledger.record_command_write(base, lo, hi, layers, must);
        // A clear or a fill of exactly these cells wrote every texel: the arena's older bytes are not owed them.
        if must == Must::Whole {
            self.refill_cleared(base, lo, hi, layers);
        }
        // A full depth-only or colour rectangle also supersedes earlier CPU texel
        // writes. It says nothing about padding, a stencil plane or refill debt. The
        // watch dates only eligible layers, after validating the actual extent.
        if must == Must::Whole || (matches!(must, Must::Rect { .. }) && self.rect_may_date(base)) {
            self.date_whole_write(base, lo, hi, layers, must);
        }
        // The same rule as `mark_written`, over the bytes of the levels and layers recorded.
        self.fills_subtract_written(base, Some((lo, hi, layers)));
    }

    pub(super) fn with_diagnostics() -> Self {
        Self::default()
    }

    #[inline(always)]
    fn census_on(&self) -> bool {
        D::CENSUS && self.recorders.counts.on()
    }

    #[inline(always)]
    fn observe_image_result<T>(&mut self, stage: issue::allwhy::ImageStage, result: &Result<T, &'static str>, region: impl FnOnce() -> Option<issue::allwhy::ImageRegion>) {
        self.contents.ledger.diagnostics.record(|out| {
            if let Err(name) = result {
                out.image_finding(stage, region(), issue::allwhy::ImageResult::Failed(name));
            }
        });
    }

    #[inline(always)]
    fn note_bind(&mut self, stand_before: usize, succeeded: impl FnOnce() -> bool, work: impl FnOnce() -> issue::allwhy::ImageWork) {
        use issue::allwhy::{ImageCheck, ImageWork};
        self.contents.ledger.diagnostics.record(|out| {
            if succeeded() && self.stand.notes.len() == stand_before {
                let work = work();
                let check = match work {
                    ImageWork::Texture(..) => ImageCheck::TextureMemoryBind,
                    ImageWork::Target(..) => ImageCheck::TargetMemoryBind,
                    ImageWork::Refill(..) => return,
                };
                out.completed.push((work, check));
            }
        });
    }

    #[inline(always)]
    fn refuse_view(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        let span = Span { base, lo, hi: hi.max(lo), first: layers.0, count: layers.1.max(1) };
        if D::ENABLED {
            let image = self.active.surfaces.get(&base).map(|entry| entry.image);
            self.contents.ledger.diagnostics.record(|out| out.refuse(span, self.contents.ledger.cmd, image));
        }
        self.contents.ledger.refuse_span(span);
        // The refused or skipped writer is newer than any bytes a buffer write left the arena over those cells (`refill_refused`).
        self.refill_refused(base, lo, hi.max(lo), (layers.0, layers.1.max(1)));
    }
















    /// A surface leaves the store for good (replaced, grown, its plane taken). A replay keeps it in the graveyard until the store goes
    /// (the recorder still knows its handles' layouts). A live engine (`ImageStore::set_live_retire`) takes its views' table slots (and
    /// keys) out (a slot is handed out again only after the last frame that used it is finished, `bindless::Slots`) and frees the
    /// image in `reap` once every queue has finished its last use.
    fn bury(&mut self, e: Entry) {
        if !self.initialization_sources.contains(&e.image) {
            self.retire_resource_image(e.image);
        }
        self.withdraw_image_home(e.image);
        if !self.stand.side.is_empty() && e.format == vk::Format::R16_UNORM {
            self.retire_snapshots(e.image);
        }
        self.contents.ledger.diagnostics.record(|out| { out.deferred_contents.remove(&e.image); });
        // The change feed stops following it (a sparse image's units, a dense image's layers).
        self.sparse_unfollow(&e);
        if let Some(bytes) = format_table::retirement_block(e.format)
            .and_then(|b| b.area_bytes(e.width, e.height))
            .and_then(|area| area.checked_mul(u64::from(e.layers)))
        {
            super::memstat::made(super::memstat::Kind::Retired, bytes);
        }
        if self.retirement.live_retire {
            if let Some(mut table) = super::bindless::existing() {
                for v in e.views.values() {
                    table.release_view(*v);
                }
            }
            // The image is replaced: a use of it from now on is refused by name (`imagelife::Refuse::Buried`).
            if let Some(l) = &self.retirement.life {
                l.bury(e.image);
            }
            BURIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WAITING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Retired at the tick of the newest call to begin (`Flight`): freed once no call that began at or before it is still running.
            let at = self.retirement.flight.as_ref().map_or(self.retirement.reaps, |f| f.now());
            self.retirement.doomed.push((e, at, false));
        } else {
            self.retirement.graveyard.push(e);
        }
    }

    /// The game gave back guest `gone` (sorted, joined): the memory of every surface that meets it, and of every parked image, is no
    /// longer the surface's, so each is retired (`bury`). A native engine's resource goes with the memory it was made over. One
    /// binary search per held surface per flip that had a decommit; nothing otherwise.
    fn retire_gone(&mut self, gone: &[(u64, u64)]) {
        let n = self.retire_meeting(gone);
        DECOMMIT_RETIRED.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Retires every surface and parked image that meets `gone` (sorted, joined); how many.
    fn retire_meeting(&mut self, gone: &[(u64, u64)]) -> u64 {
        let meets = |r: Option<(u64, u64)>| r.is_some_and(|(b, l)| meets_sorted(gone, b, b.saturating_add(l)));
        let bases: Vec<u64> = self.active.surfaces.iter().filter(|(_, e)| e.backing_ranges().any(|r| meets(Some(r)))).map(|(b, _)| *b).collect();
        let n = bases.len() as u64;
        for b in bases {
            self.srgb_views.srgb_family.remove(&b);
            self.srgb_views.unorm_family.remove(&b);
            self.retire(b);
        }
        self.drop_lends_meeting(&meets);
        n + self.retire_parked_meeting(gone)
    }

    /// Retires every parked image that meets `gone` (sorted, joined); how many.
    fn retire_parked_meeting(&mut self, gone: &[(u64, u64)]) -> u64 {
        let meets = |r: Option<(u64, u64)>| r.is_some_and(|(b, l)| meets_sorted(gone, b, b.saturating_add(l)));
        let mut n = 0;
        let parked_bases: Vec<u64> = self.contents.parked.iter().filter(|(_, v)| v.iter().any(|p| p.e.backing_ranges().any(|r| meets(Some(r))))).map(|(b, _)| *b).collect();
        for b in parked_bases {
            self.srgb_views.srgb_family.remove(&b);
            self.srgb_views.unorm_family.remove(&b);
            let Some(list) = self.contents.parked.remove(&b) else { continue };
            let (go, keep): (Vec<Parked<D>>, Vec<Parked<D>>) = list.into_iter().partition(|p| p.e.backing_ranges().any(|r| meets(Some(r))));
            if !keep.is_empty() {
                self.contents.parked.insert(b, keep);
            }
            n += go.len() as u64;
            for p in go {
                self.bury(p.e);
            }
        }
        n
    }

    /// The retired images the device is finished with, for the reaper to free (`evict.rs`: the frees run on its thread, not here). One
    /// pass over the retired list, which is short (images retired and not yet free); no device call. The recorder's gate forgets each
    /// image here, before it can leave this store's books.
    fn reap_retired(&mut self, gate: &dyn super::issue::seam::RetireGate) -> Vec<Entry> {
        let mut ready = Vec::new();
        self.retirement.reaps += 1;
        let now = self.retirement.reaps;
        let mut i = 0;
        while i < self.retirement.doomed.len() {
            // With the engine's in-flight record (`Flight`) the grace is exact: no call that began before the image was retired is still
            // running (it may have taken the image from the store and not yet entered it in its batch, `imagelife`). Without one (a
            // test store) two reaps of grace.
            let past = match &self.retirement.flight {
                Some(f) => {
                    let clear = f.clear(self.retirement.doomed[i].1);
                    if !clear && !self.retirement.doomed[i].2 && gate.passed(self.retirement.doomed[i].0.image) {
                        self.retirement.doomed[i].2 = true;
                        super::lockstat::EBR_DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    clear
                }
                None => retired_long_enough(self.retirement.doomed[i].1, now),
            };
            if past && gate.passed(self.retirement.doomed[i].0.image) {
                let (e, _, _) = self.retirement.doomed.swap_remove(i);
                gate.forget(e.image);
                FREED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                WAITING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                ready.push(e);
            } else {
                i += 1;
            }
        }
        ready
    }



    /// Replay test tool (`--dump-image`): from now on the ledger keeps which commands wrote each level and layer. Set before
    /// the first frame; the store behaves the same with it on or off.
    pub fn log_writers(&mut self) {
        self.contents.ledger.log_on = true;
        self.contents.ledger.cmd = Unrun::NO_CMD;
    }

    /// Frees the staging buffers of uploads whose submit has completed.
    pub fn release_staging(&mut self) {
        let device = self.owned_device();
        let (mut bytes, mut n) = (0, 0);
        for s in self.transfers.staging.drain(..) {
            bytes += s.bytes;
            n += 1;
            // A buffer held by a store that made no device object is a made-up handle: nothing to destroy or give back.
            if device.is_some() {
                stagingretire::release(stagingretire::Held { buffer: s.buffer, memory: s.memory, bytes: s.bytes, pooled: s.pooled });
            }
        }
        self.transfers.staging_bytes = 0;
        super::memstat::freed(bytes, n);
    }

    /// A buffer the recorded work reads or writes: held until a submit has completed.
    fn hold(&mut self, kind: super::memstat::Kind, buffer: vk::Buffer, memory: vk::DeviceMemory, bytes: u64) {
        self.hold_as(kind, buffer, memory, bytes, None);
    }

    /// A buffer of the staging list (`stagingpool::take`): held until a submit has completed, then given back to the list.
    fn hold_pooled(&mut self, kind: super::memstat::Kind, b: stagingpool::Buf) {
        self.hold_as(kind, b.buffer, b.memory, b.size, Some(b.addr));
    }

    fn hold_as(&mut self, kind: super::memstat::Kind, buffer: vk::Buffer, memory: vk::DeviceMemory, bytes: u64, pooled: Option<u64>) {
        super::memstat::held(kind, bytes);
        // Fault names query Vulkan only for staging on this store's device.
        if let Some(device) = self.owned_device() {
            super::faultnames::note_held(device, buffer, bytes, kind.name(), self.contents.ledger.slot);
        }
        self.transfers.staging_bytes += bytes;
        self.transfers.staging.push(Staging { buffer, memory, bytes, slot: self.contents.ledger.slot, pooled });
    }

    /// Allocate before opening any graphics side batch. The reuse barrier belongs in the command buffer that actually copies.
    fn scratch_for(&mut self, bytes: u64) -> Result<stagingretire::PlaneUse, String> {
        let c = self.device();
        self.scratch_with(bytes, |size| {
            let pair = c.device_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)?;
            super::faultnames::note_scratch(pair.0, size);
            Ok(pair)
        })
    }

    /// The image behind a guest base (read back, copies).
    pub fn image_at(&self, base: u64) -> Option<(vk::Image, vk::Format, vk::ImageAspectFlags)> {
        // (The sheet tool copies the image to a buffer, which Vulkan takes only from a one-sample image: a multisampled surface is not listed.)
        self.active.surfaces.get(&base).filter(|e| e.samples == 1).map(|e| (e.image, e.format, e.aspect))
    }

    /// The frame-start holes of the target at `base` (the pattern it was made with: unproven contents, DCC, HTILE,
    /// stencil), each with the surface's whole area. Lane B names them when its draw reads the target's old contents.
    pub fn start_holes(&self, base: u64) -> Vec<Hole> {
        let Some(e) = self.active.surfaces.get(&base) else { return Vec::new() };
        if self.contents.ledger.log_on && !e.pending.is_empty() {
            // Replay test tool (`--dump-image`): a draw that reads a target's old contents asked for its start holes.
            let c = if self.contents.ledger.cmd == Unrun::NO_CMD { "no command".to_string() } else { super::compute::cmd_name(self.contents.ledger.cmd) };
            let mut m = self.contents.ledger.checks.borrow_mut();
            let v = m.entry(base).or_default();
            let what = format!("start_holes asked (a draw reading the target's old contents): pending {:?}", e.pending);
            if v.len() < 64 && !v.last().is_some_and(|l| l.ends_with(&what)) {
                v.push(format!("{c}: {what}"));
            }
        }
        e.pending.iter().map(|n| Hole { name: n.clone(), addr: base, at: None, area: Some(Area { surface: base, x: 0, y: 0, w: e.width, h: e.height }), detail: None, span: None }).collect()
    }

    /// Guest bases of every surface made so far, in address order.
    pub fn bases(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.active.surfaces.keys().copied().collect();
        v.sort();
        v
    }







































}

impl<D: ImageDiagnostics> NativeImages<D> {
    // Failure-only. Pair source candidates with the failed bind by command and
    // range. Rejecting one candidate does not prove which branch propagated.
    #[cold]
    fn trace_depth_failure(&self, site: &'static str, reader: bool, details: impl FnOnce() -> String) {
        use std::sync::{OnceLock, atomic::{AtomicUsize, Ordering::Relaxed}};
        static ENABLED: OnceLock<bool> = OnceLock::new();
        static SOURCES: AtomicUsize = AtomicUsize::new(0);
        static READERS: AtomicUsize = AtomicUsize::new(0);
        if !self.retirement.live_retire || !*ENABLED.get_or_init(|| std::env::var("DS_LIVE_DEPTH_TRACE").as_deref() == Ok("1")) {
            return;
        }
        let (counter, cap) = if reader { (&READERS, 16) } else { (&SOURCES, 64) };
        if counter.load(Relaxed) >= cap || counter.fetch_add(1, Relaxed) >= cap { return; }
        crate::info!("NFRAME LIVE depth_probe cmd={} site={site} {}", super::compute::cmd_name(self.contents.ledger.cmd), details());
    }

    fn trace_depth_reader(&self, words: &[u32; 8], write: bool, uses: ImageUses, site: &'static str, why: &'static str) {
        if why == name::SURFACE_ALIAS { self.trace_alias_binding(words, write, uses, site); }
        if why != name::IMAGE_GUEST_DEPTH_UNSERVED { return; }
        self.trace_depth_failure(site, true, || {
            let t = Tsharp::decode(words);
            let owner = self.canon(t.base);
            let held = self.active.surfaces.get(&owner).map(|e| (e.format, e.width, e.height, e.samples, e.range, e.stencil));
            format!("texture={:#x} write={write} dims={}x{} format={} words={words:x?} owner={owner:#x} held={held:x?}",
                t.base, t.width, t.height, t.format)
        });
    }

    /// A recorded or skipped command wrote the guest memory `r`: a fill proven earlier no longer holds where `r` lies. A buffer
    /// write (`buffer`) over a stencil plane that is not a fill (a fill is taken by `memory_filled` right after) is not in the
    /// stencil aspect; a write of the image itself (a skipped draw's target) is. Cost: a pass over the depth images with a
    /// stencil plane, a few, per buffer write.
    fn void_memory(&mut self, r: GuestRange, buffer: bool) {
        self.stand.epoch += 1;
        let end = r.base.saturating_add(r.len);
        if buffer && r.base < end {
            for db in self.depth_bindings.stencil_of.values() {
                if let Some(e) = self.active.surfaces.get_mut(db) {
                    if e.stencil.is_some_and(|(b, l)| b < end && r.base < b.saturating_add(l)) {
                        e.stencil_absorbed = false;
                        e.invalidate_stencil_copy();
                    }
                }
            }
        }
        self.shadow_parked(r.base, end);
        self.fills_subtract(r.base, end);
        self.refills.meta.subtract(r.base, end);
        // A write over a surface's metadata ends what the engine knew of it (`images/metastate.rs`, ALIAS-12).
        self.meta_reset_over(r.base, end);
        // fixlive5: the game's memory no longer holds what a GPU command wrote there (live only, `images/dcckeys.rs`).
        self.meta_writes_note(r.base, end);
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    fn survey_texture_impl<const OBSERVE: bool>(&self, tsharp: &[u32; 8], write: bool, uses: ImageUses, known: Option<TextureSpec>) -> Vec<&'static str> {
        // The checks of `texture_surface` that come before it makes or changes anything, for a surface this frame already
        // touched; a surface it would make, take from an earlier frame or view as a stencil or depth plane is not simulated.
        let reads = uses.reads_texels();
        if !OBSERVE && self.census_on() {
            // desc-0158: T# w2 bit 31 (RESOURCE_LEVEL) = 0 is read and ignored (`tsharp.rs` UNMAPPED doc); every use is counted by name.
            self.frame_census.rl_uses[1].set(self.frame_census.rl_uses[1].get() + 1);
            if tsharp[2] >> 31 == 0 {
                self.frame_census.rl_uses[0].set(self.frame_census.rl_uses[0].get() + 1);
                self.frame_census.rl_cmds.borrow_mut().insert(self.contents.ledger.cmd);
            }
            // covdesc2t R3: the bits read and ignored, one count per use per row (`tsharp::inert_notes`).
            let notes = inert_notes(tsharp);
            if notes != 0 {
                for (i, cell) in self.frame_census.t_inert.iter().enumerate() {
                    cell.set(cell.get() + u64::from(notes >> i & 1));
                }
            }
        }
        let uses = if write { ImageUses { store: true, ..uses } } else { uses };
        let s = match known.map_or_else(|| texture_spec_view(tsharp, self.texture_decode.lax_unread, uses, write), Ok) {
            Ok(s) => s,
            Err(n) => return vec![n],
        };
        let t = &s.t;
        // (The force-degamma checks `texture_surface_of` makes first: one view, and a format with an sRGB twin.)
        let mut reasons = Vec::new();
        if OBSERVE {
            reasons.extend(tsharp::storage_view_refusal(&s, write));
        }
        if uses.degamma {
            if !tsharp::degamma_uses_allowed(uses, write) {
                if !OBSERVE { return vec![name::TEXTURE_DEGAMMA_MIXED]; }
                reasons.push(name::TEXTURE_DEGAMMA_MIXED);
            }
            if !tsharp::is_srgb_format(s.format) && tsharp::srgb_twin(s.format).is_none() {
                if !OBSERVE { return vec![name::TEXTURE_DEGAMMA_NO_PAIR]; }
                reasons.push(name::TEXTURE_DEGAMMA_NO_PAIR);
            }
        }
        // (The skip-degamma checks `texture_surface_of` makes: one view, and a UNORM couple of the sRGB format.)
        if uses.skip && tsharp::is_srgb_format(s.format) {
            if !tsharp::skip_uses_allowed(uses, write) {
                if !OBSERVE { return vec![name::TEXTURE_SKIP_DEGAMMA_MIXED]; }
                reasons.push(name::TEXTURE_SKIP_DEGAMMA_MIXED);
            }
            if srgbpair::unorm_couple_of(s.format).is_none() {
                if !OBSERVE { return vec![name::TEXTURE_SKIP_DEGAMMA_NO_PAIR]; }
                reasons.push(name::TEXTURE_SKIP_DEGAMMA_NO_PAIR);
            }
        }
        if !OBSERVE && self.census_on() && linear_bc_custom_pitch(t) {
            self.frame_census.bc_pitch_texels.borrow_mut().insert(t.base);
        }
        if let Err(n) = view_min_lod(t, s.view_levels, write, crate::gpu::vk::image_view_min_lod(), uses) {
            if !OBSERVE { return vec![n]; }
            reasons.push(n);
        }
        if let Some(owner) = self.depth_bindings.stencil_of.get(&t.base) {
            reasons.extend(self.active.surfaces.get(owner).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)
                .and_then(|e| e.check_texture_plane(DsPlane::Stencil, &s, write)).err());
            return reasons;
        }
        let (Some(e), Some(f)) = (self.active.surfaces.get(&t.base), self.facts(t.base)) else { return reasons };
        if e.touched != self.contents.frame_no {
            return reasons;
        }
        let plane_of_held = reads_depth_plane(&f, &s);
        if plane_of_held {
            let proof = if write {
                e.check_texture_plane(DsPlane::Depth, &s, true).and_then(|()| self.check_htile_store(t.base, e))
            } else if matches!(s.dim, Dim::Cube | Dim::CubeArray) && e.made != Made::Depth {
                Err(name::SURFACE_ALIAS)
            } else {
                self.check_sampled_depth(e, &s)
            };
            reasons.extend(proof.err());
            return reasons;
        }
        if family_of(e) != family_of_spec(&s)
            && self.declared_texture_alias(&s, write, uses).is_none()
            && !self.may_remake_texture_alias(&s, write, uses)
        {
            // The other format of the held image's sRGB pair over a refused writer's cells: that writer names it (`twin_view_refusal`).
            if let Some(why) = self.twin_view_refusal(&s, write, uses) {
                reasons.push(why);
                return reasons;
            }
            // Another shape of the memory: the reshape rule decides (a refusal is the only thing it can say before it acts).
            let Some((held, parked)) = self.reshape_facts(t.base) else { return reasons };
            let twin = if uses.compared && !write && !parked.is_empty() && self.owned_device().is_some() {
                Some(self.observed_texture_format(&s, write, uses)).filter(|&format| format != s.format)
            } else { None };
            let family = match self.parked_compare_family(&s, twin) {
                Ok(family) => family,
                Err(why) => {
                    reasons.push(why);
                    return reasons;
                }
            };
            let ask = AskedShape { family, stencil: vkformat::has_stencil(s.format), plane_of_held, write };
            match reshape_of(&held, &ask, &parked) {
                // A read the arena transfer serves (`read_reshape_served`) is not a refusal; the act still refuses where the write-back does.
                Reshape::Refuse if !self.read_reshape_served_for(t.base, &ask, self.observed_texture_format(&s, write, uses), uses.compared) => reasons.push(reshape_refusal(&held.family, &ask.family, self.transfer_caps())),
                Reshape::Refuse => {}
                Reshape::Keep => reasons.push(name::SURFACE_ALIAS),
                _ => {},
            }
            return reasons;
        }
        if e.layers < s.layers {
            if !OBSERVE { return vec![name::SURFACE_ALIAS]; }
            reasons.push(name::SURFACE_ALIAS);
        }
        let layers = (s.base_layer, s.view_layers);
        // Only the levels a fetch of the program reaches; a level of them nothing ever wrote into the image is the arena's and the act serves it
        // (`serve_never_held`, fixlive6), so the survey names neither check for it.
        let (lo, hi) = tsharp::read_levels(&s.t, uses, write);
        let reader = refill::heldlevels::Reader::of_tsharp(&s.t.raw);
        let served = reads && self.serves_never_held(t.base, (lo, hi), layers, reader);
        // A kind the device has no refill route for is refused by that route's own name (`never_held_refusal`), as the act does.
        if let Some(why) = served.then(|| self.never_held_refusal(e)).flatten() {
            reasons.push(why);
            if !OBSERVE { return reasons; }
        }
        if !served {
            if let Some(refusal) = view_levels_check(e.filled, lo, hi, write, reads, |l| self.contents.ledger.level_recorded(t.base, l, layers), |l| layer_span(layers).any(|y| self.contents.ledger.refused.contains(&(t.base, l, y)))) {
                reasons.push(refusal);
                if !OBSERVE { return reasons; }
            }
        }
        if reads {
            let runs = if served { refill::heldlevels::runs_without(lo, hi, |l| self.level_never_held(t.base, e, l, reader)) } else { vec![(lo, hi)] };
            if let Some((why, _, _)) = runs.into_iter().find_map(|(a, b)| self.unproven_view(t.base, t.base, a, b, layers)) {
                reasons.push(why);
            }
        }
        reasons
    }

}

impl<D: ImageDiagnostics> NativeImages<D> {
    fn bind_texture(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Result<Surface, &'static str> {
        // A form the engine serves from an image of its own (`ViewForm::Shadow`, `ViewForm::Class`; unit N20-DC3): the T# is bound as its own first, with every check and
        // record of that bind, and the surface returned is the shadow's, or the class view of the same image (`shadow_serve`).
        if uses.form.0.is_shadow() {
            let mut backing = *tsharp;
            let mut source_uses = uses.with_form(ViewForm::Unset);
            if uses.form.0.volume_shadow() {
                if write {
                    backing = shadow::backing_words(self, tsharp)?;
                }
                // The transfer reads texels, not the sampled view of them.
                // The shadow supplies the clamp and the conversion.
                backing[1] &= !(0xfff << 8);
                source_uses.degamma = false;
                source_uses.skip = false;
            }
            let own = self.bind_texture(io, &backing, write, source_uses)?;
            return self.shadow_serve(io, own, tsharp, uses, write);
        }
        // A NULL stand-in of an unbound resource (covdesc2t4) names no image: no surface is made, no use declared, no layout changed, nothing entered in the ledger.
        if let Some(null) = null_stand_in(tsharp)? {
            return Ok(null);
        }
        // A size or LOD query of the scratch stand-in of an unbound resource (unit FL): the scratch image's 1x1 shape is not the unbound resource's, so the query
        // reads the null descriptor like a load beside a store does (`scratch_query_route`); a device without `nullDescriptor` keeps the named refusal.
        if let Some(twin) = scratch_query_route(tsharp, uses, crate::gpu::vk::null_descriptor())? {
            return null_stand_in(&twin)?.ok_or(name::TEXTURE_NULL_DESCRIPTOR);
        }
        // A 3D UAV T# of a level above 0 is the plain storage view of that level of the volume the store made, over a window of its slices (covdesc2t4).
        let (resolved, window) = match self.resolve_volume_uav_level(tsharp, write)? {
            Some((words, window)) => (words, Some(window)),
            None => (*tsharp, None),
        };
        let tsharp = &resolved;
        self.stand.carry_unfilled.clear();
        let stand_before = if D::ENABLED { self.stand.notes.len() } else { 0 };
        // The T#'s compression flag is set before the first check of the use (`dccflag.rs`), then the cells a buffer write left the arena
        // newer bytes of are served before it (outside any rendering instance).
        let checked = self.preflight_texture_planes(io.arena, tsharp, write, uses)
            .inspect_err(|&why| self.trace_depth_reader(tsharp, write, uses, "preflight", why))?;
        // A distinct colour shape's compression state belongs to the image
        // selected by reshape, not the depth image that may be parked there.
        if checked.is_some() || tsharp[6] & DCC_ENABLE == 0
            || !self.active.surfaces.get(&Tsharp::decode(tsharp).base).is_some_and(|e| e.aspect.contains(vk::ImageAspectFlags::DEPTH))
        {
            self.note_texture_compression(tsharp)?;
        }
        let initialized = self.initialize_texture_lifetime(io, tsharp, write, uses, checked.as_ref())?;
        if !initialized {
            self.refill_for_texture(io, tsharp, write, uses, checked.as_ref())
                .inspect_err(|&why| self.trace_depth_reader(tsharp, write, uses, "refill", why))?;
        }
        let s = self.texture_surface_after_refill(io, tsharp, write, uses, checked, window, initialized)
            .inspect_err(|&why| self.trace_depth_reader(tsharp, write, uses, "surface", why))?;
        // G487 carry: the unfilled views this bind met (`unfilled_view_or_taint`) take their levels from the game's memory now, once.
        if !self.stand.carry_unfilled.is_empty() {
            let levels = tsharp::read_levels(&Tsharp::decode(tsharp), uses, write);
            self.flush_carry_unfilled(io, levels, texture_layers(tsharp))?;
        }
        self.note_compression(s.base, tsharp[6] & DCC_ENABLE != 0);
        // A read of a surface only refused or skipped writers touched: the frame did not produce its contents. A depth
        // image's two planes are read by their own bases (the stencil plane's base is not the image's), each named once.
        let image = self.canon(s.base);
        self.stamp_use(image);
        if self.contents.ledger.log_on && !write {
            let cmd = self.contents.ledger.cmd;
            self.contents.ledger.reads.entry(cmd).or_default().insert(image);
            // Includes compute image tables, whose successful entries resolve
            // here without going through the direct-texture log_read call.
            D::Pictures::note(&self.recorders.prt_reads, || s.base);
        }
        if (uses.names_texel_read() || (!write && uses.without_forms() == ImageUses::default())) && image == s.base {
            if let Some(e) = self.active.surfaces.get_mut(&image).filter(|e| e.made == Made::Texture) {
                if let Some(i) = e.pending.iter().position(|n| n == name::CARRY_INCOMPLETE) {
                    let name = e.pending.remove(i);
                    io.holes.hole(Hole { name, addr: image, at: None, area: Some(Area { surface: image, x: 0, y: 0, w: e.width, h: e.height }), detail: None, span: None });
                }
            }
        }
        // A read of a texture a store-only view made names its deferred holes when it reaches what no recorded write covers.
        if (uses.names_texel_read() || (!write && uses.without_forms() == ImageUses::default())) && self.active.surfaces.get(&image).is_some_and(|e| !e.deferred.is_empty()) {
            let t = Tsharp::decode(tsharp);
            let (lo, hi) = tsharp::read_levels(&t, uses, write);
            self.name_deferred_holes(io, image, s.base, lo, hi, texture_layers(tsharp));
        }
        // Replay inspects the shader's actual reach and preserves its reason roots.
        // Live resolved views must also fail closed before a shader can read them.
        if self.retirement.live_retire && s.aspect == vk::ImageAspectFlags::COLOR
            && (uses.names_texel_read() || (!write && uses.without_forms() == ImageUses::default()))
        {
            let v = Tsharp::decode(tsharp);
            let (lo, hi) = tsharp::read_levels(&v, uses, write);
            if let Some((why, _, refused)) = self.unproven_view(image, s.base, lo, hi, texture_layers(tsharp)) {
                if write || refused || image != s.base || (lo, hi) != (0, 0) || texture_layers(tsharp) != (0, 1)
                    || !matches!(why, hole::IMAGE_CONTENTS_UNPROVEN | hole::READ_BEFORE_WRITE)
                    || uses.key_form() != ViewForm::Unset
                    || !self.rgb_sample(&s, uses)
                {
                    // G487 carry (live): the proof is missing, not the memory. Take the never-written levels from memory, count what is
                    // still unproven, and go on. Strict and replays keep the refusal.
                    if self.stand.carry && !self.stand.on {
                        self.carry_unproven_view(io, image, s.base, (lo, hi), texture_layers(tsharp))?;
                    } else {
                        return Err(why);
                    }
                }
            }
        }
        if !write && uses.reads_texels() && self.contents.ledger.read_needs_name_of(image, s.base) {
            let (w, h) = self.active.surfaces.get(&image).map_or((s.extent.width, s.extent.height), |e| (e.width, e.height));
            let mut names = vec![hole::READ_BEFORE_WRITE.to_string()];
            if let Some(e) = self.active.surfaces.get(&image) {
                let stencil = s.aspect == vk::ImageAspectFlags::STENCIL;
                names.extend(plane_holes(&e.pending, stencil).filter(|n| n.as_str() != hole::READ_BEFORE_WRITE).cloned());
            }
            for n in names {
                io.holes.hole(Hole { name: n, addr: s.base, at: None, area: Some(Area { surface: s.base, x: 0, y: 0, w, h }), detail: None, span: None });
            }
        }
        if D::ENABLED {
            self.note_bind(stand_before, || true, || issue::allwhy::ImageWork::Texture(*tsharp, write));
        }
        self.register_bound_surface(s)
    }
}

impl<D: ImageDiagnostics> ImageStore for NativeImages<D> {
    fn with_history(&mut self, visit: &mut dyn FnMut(&mut dyn super::resource::ResourceHistory)
        -> Result<(), &'static str>) -> Result<(), &'static str> {
        visit(self.resource_history())
    }

    fn with_aliases(&self, visit: &mut dyn FnMut(&dyn super::resource::AliasInvalidation)
        -> Result<(), &'static str>) -> Result<(), &'static str> {
        self.with_resource_alias_plan(|aliases| visit(aliases))
    }

    fn publish_image_write(&self, log: &mut issue::allwhy::writer_log::RecordedWrites<'_>, surface: Surface, write: ImageWrite) {
        if D::WHAT_IF {
            if let Some(e) = self.active.surfaces.get(&surface.base).filter(|e| e.image == surface.image) {
                writer_spans::resident(log, e, write, None);
            } else {
                log.unknown();
            }
        }
    }

    fn publish_pass_clears(&self, log: &mut issue::allwhy::writer_log::RecordedWrites<'_>, clears: &[ColorClearJob],
        depth: Option<&DepthClearJob>, area: CoverRect,
    ) {
        if D::WHAT_IF {
            for clear in clears {
                self.publish_color_clear(log, clear, Some(area));
            }
            if let Some(clear) = depth {
                use issue::allwhy::writer_log::Strength;
                if let Some(e) = self.active.surfaces.get(&clear.target.base).filter(|e| e.image == clear.image) {
                    let mut aspects = vk::ImageAspectFlags::DEPTH;
                    if clear.value.stencil.is_some() {
                        aspects |= vk::ImageAspectFlags::STENCIL;
                    }
                    let mut write = ImageWrite::new(aspects, 0, clear.slices, Strength::Definite);
                    write.area = Some(area);
                    let origin = writer_spans::buffer_origin(log, clear.fill.lo, clear.fill.hi);
                    writer_spans::resident(log, e, write, origin);
                }
            }
        }
    }
    fn held_bytes(&self) -> u64 {
        self.transfers.staging_bytes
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

    /// G487: carry mode of the live image store (`stand.carry`): the owed-read arms count instead of refusing and the never-written levels
    /// of a view are taken from the game's memory once. It never turns on a stand-in.
    fn set_carry(&mut self, on: bool) {
        self.stand.carry = on;
    }

    /// K1 (G487): a colour pass whose earlier contents are unproven begins with LOAD on the memory as it stands in a live carry store.
    fn color_load_carry(&self) -> bool {
        self.carrying()
    }

    fn carry_contents(&mut self, io: &mut Io<'_>, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Result<(), &'static str> {
        self.carry_upload(io, base, lo, hi, layers)
    }

    fn take_stand_ins(&mut self) -> Vec<(String, u64)> {
        self.flush_owed();
        std::mem::take(&mut self.stand.notes)
    }

    fn texture_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        // The copy is an image of the spec with the spec's view: a form of the T# the spec does not describe keeps the refusal that asked for the copy.
        if tsharp::viewform::foreign(&Tsharp::decode(tsharp), uses) {
            return Err(name::TEXTURE_FORM_NO_COPY);
        }
        self.copy_for_target_read(io, tsharp, uses)
    }

    fn texture_pre_draw_copy(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], uses: ImageUses) -> Result<Surface, &'static str> {
        if tsharp::viewform::foreign(&Tsharp::decode(tsharp), uses) {
            return Err(name::TEXTURE_FORM_NO_COPY);
        }
        self.pre_draw_copy(io, tsharp, uses)
    }

    fn want_feedback(&mut self, base: u64) -> FeedbackAsk {
        let Some(e) = self.active.surfaces.get_mut(&base) else { return FeedbackAsk::Unavailable };
        match e.feedback {
            Feedback::Made => FeedbackAsk::Ready,
            // A colour image of any sample count, a volume made as a target's image among them (Vulkan names no limit of the loop for a 3D image: the per-pixel overlap of Render
            // Pass, "Non-Overlapping Access Between Resources"; the device lists the usage for it or the remake is `Unavailable`), or a depth/stencil image of one sample (the usage is asked of the
            // device for the shape and the count, `build_with_target`; a multisampled depth image keeps the copy route: the layout change of its
            // image carries sample locations); the mark lives and dies with the entry.
            Feedback::No if (e.samples == 1 || !e.aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)) => {
                e.feedback = Feedback::Asked;
                FeedbackAsk::Remake
            }
            Feedback::No | Feedback::Asked | Feedback::Unavailable => FeedbackAsk::Unavailable,
        }
    }

    fn texture(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
        self.texture_used(io, tsharp, write, ImageUses::default())
    }

    fn texture_used_range(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses,
        input: rdna::seal::Input,
    ) -> Result<Surface, &'static str> {
        if D::WHAT_IF && let Some(replay) = self.contents.ledger.diagnostics.range_replay() {
            replay.texture = Some(input);
        }
        let result = self.texture_used(io, tsharp, write, uses);
        if D::WHAT_IF && let Some(replay) = self.contents.ledger.diagnostics.range_replay() {
            replay.texture = None;
        }
        result
    }

    fn texture_used(&mut self, io: &mut Io<'_>, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Result<Surface, &'static str> {
        let result = self.bind_texture(io, tsharp, write, uses);
        self.refills.refill.armed_volume = None;
        result
    }

    fn color_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32) -> Result<Surface, &'static str> {
        let surface = self.bind_color(io, regs, slot, None).and_then(|(surface, _)| self.register_bound_surface(surface))?;
        self.note_display_sw(&surface);
        Ok(surface)
    }
    fn color_target_what_if(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>) -> Result<Surface, &'static str> {
        self.bind_color_with::<true>(io, regs, slot, None, Some(visit)).map(|(surface, _)| surface)
    }

    fn color_pass_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(CoverRect, u32)>)
        -> Result<(Surface, Option<ColorClearJob>), &'static str>
    {
        let (surface, clear) = self.bind_color(io, regs, slot, begin)?;
        let surface = self.register_bound_surface(surface)?;
        self.note_display_sw(&surface);
        Ok((surface, clear))
    }
    fn color_pass_target_what_if(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(CoverRect, u32)>,
        visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>) -> Result<(Surface, Option<ColorClearJob>), &'static str> {
        self.bind_color_with::<true>(io, regs, slot, begin, Some(visit))
    }

    fn claim_attachment_clears(&mut self, colors: &[ColorClearJob], depth: Option<&DepthClearJob>) -> Result<super::targets::DepthLoad, &'static str> {
        if !colors.is_empty() {
            self.refresh_carried_meta();
        }
        let validate = self.validate_color_clears(colors).and_then(|()| {
            if let Some(clear) = depth {
                let (lo, hi) = clear.meta.void_range();
                if colors.iter().any(|color| !self.admit_color_clear_claim(&mut rdna::seal::Evaluation::off(), color,
                    target_spec::ColorClearCheck::DepthOverlap((lo, hi)))) { return Err(COLOR_CLEAR_CHANGED); }
            }
            Ok(())
        });
        if D::ENABLED && validate.is_err() { self.observe_clear_claims(colors, depth); }
        validate?;
        depth.map_or(Ok(Default::default()), |clear| {
            let result = self.validate_depth_clear_claim(clear);
            self.observe_image_result(issue::allwhy::ImageStage::DepthClearClaim, &result, || Some(clear.region()));
            result.map(|()| clear.load())
        })
    }

    fn take_attachment_clears(&mut self, colors: &[ColorClearJob], depth: Option<&DepthClearJob>) {
        // LiveImages holds the image lock across the begin and the consumption.
        for clear in colors {
            self.take_color_clear(clear);
        }
        if let Some(clear) = depth {
            let (lo, hi) = clear.meta.void_range();
            self.refills.meta.take(lo, hi);
        }
    }

    fn finish_color_clears(&mut self, clears: &[ColorClearJob], end: Option<&Arc<super::draw::color_pass::End>>) {
        for &clear in clears {
            self.complete_color_clear(clear, end);
        }
    }

    fn refuse_color_area(&mut self, base: u64, level: u32, layers: (u32, u32), area: CoverRect) {
        let base = self.canon(base);
        let Some(e) = self.active.surfaces.get(&base) else { return };
        // The area is texels of the one level, in that level's extent (Vulkan "Conventional Images").
        let extent = target_spec::mip_extent(e.width, e.height, level);
        let Some(area) = cover::clip(area, extent) else { return };
        self.alias_refused_extent(base, Some((level, level, layers)));
        self.contents.ledger.refuse_color_area(base, level, layers, area, extent);
        if D::ENABLED {
            let image = self.active.surfaces[&base].image;
            self.contents.ledger.diagnostics.record(|out| out.refuse_color(base, layers, area, extent, self.contents.ledger.cmd, image));
        }
    }

    fn record_color_resolve(&mut self, surface: Surface, level: u32, layer: u32, at: compute::At) {
        if self.active.surfaces.get(&surface.base).is_some_and(|e| e.image == surface.image) {
            self.mark_written_cover(surface.base, level, level, (layer, 1), Must::Whole);
            self.contents.ledger.color_producer(surface.base, (level, level), (layer, 1), ColorStore::Resolve(at));
        }
    }

    fn fresh_rgb_target(&self, surface: &Surface) -> bool {
        self.rgb_start(surface)
    }

    fn sampled_rgb_current(&self, surface: &Surface, uses: ImageUses) -> bool {
        uses.key_form() == ViewForm::Unset && self.rgb_sample(surface, uses)
    }

    fn record_color_stores(&mut self, writes: &[Option<super::draw::color_pass::Read>], end: &Arc<super::draw::color_pass::End>, at: compute::At) {
        for write in writes.iter().flatten() {
            let base = write.surface.base;
            if self.active.surfaces.get(&base).is_some_and(|e| e.image == write.surface.image) {
                if end.rgb_image.is_some() {
                    // Invalidate overlapping cells, never lend, alias-copy,
                    // or publish the backing bytes of an RGB-only result.
                    let eligible = writes.len() == 1 && end.rgb_image == Some(write.surface.image)
                        && write.level == 0 && write.layers == (0, 1) && write.samples == 1
                        && self.rgb_start(&write.surface);
                    self.mark_written_cover_with(base, write.level, write.level, write.layers, Must::Nothing, false);
                    let ledger = &mut self.contents.ledger;
                    let cell = (base, write.level, write.layers.0);
                    ledger.unprove_rgb_start(cell);
                    if let Some((a, b)) = self.active.surfaces[&base].cell_span(0, 0) {
                        let stamp = ledger.latest.get(&base).copied().unwrap_or(0);
                        ledger.homes.put(a, b, ledger::Home::Unknown(hole::IMAGE_CONTENTS_UNPROVEN), stamp);
                        if eligible && stamp != 0 {
                            ledger.color_store(base, write.level, write.layers, end, at);
                        }
                    }
                } else {
                    let mut must = end.first_cover(at, write);
                    if let Must::Rect { rect, extent } = must {
                        let e = &self.active.surfaces[&base];
                        // A write to an unbound sparse block is discarded: the rectangle is kept only where every block under it is bound.
                        let unbacked = e.sparse.and_then(|_| self.sparse_opening_unbacked(e, write.level, write.layers.0, rect, extent));
                        if e.sparse.is_some() && self.retirement.live_retire {
                            static REPORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                            if crate::gpu::native_frame::draw::attachment_probe(base, &REPORTS) {
                                crate::info!("NFRAME LIVE sparse_opening cell={:x?} rect={rect:?} extent={extent:?} image={:?} refused={unbacked:?}",
                                    (base, write.level, write.layers.0), e.image);
                            }
                        }
                        if self.stand.on || self.canon(base) != base || e.volume
                            || write.samples != 1 || e.samples != write.samples
                            || write.layers.1 != 1 || write.layers.0 >= e.layers || write.level >= e.levels
                            || target_spec::mip_extent(e.width, e.height, write.level) != extent
                            || e.format != write.surface.format || e.aspect != vk::ImageAspectFlags::COLOR
                            || write.surface.aspect != e.aspect || write.surface.image_aspect != e.aspect
                            // A sparse layer with unmapped bytes elsewhere is settled block by block by `unbacked`.
                            || unbacked.is_some() || e.dense.is_some() || (e.sparse.is_none() && !e.device_value.is_empty())
                            || e.stale || e.incomplete || e.replay_map_order_unproven()
                            || self.refill_view_owed(base, (write.level, write.level), write.layers)
                        {
                            must = Must::Nothing;
                        }
                    }
                    // A kept opening proof over the level's whole extent also rewrote the cell's DCC keys (`dcckeys::target_proved_dcc_overwrite`).
                    let whole = matches!(must, Must::Rect { rect, extent } if rect == (0, 0, extent.0, extent.1));
                    self.mark_written_cover(base, write.level, write.level, write.layers, must);
                    self.contents.ledger.color_store(base, write.level, write.layers, end, at);
                    if whole {
                        self.target_proved_dcc_overwrite(base, write.level, write.layers.0);
                    }
                }
            }
        }
    }

    fn htile_rate_attachment(&mut self, io: &mut Io<'_>, source: RateSource, caps: &crate::gpu::offer::FsrCaps) -> Result<RateAttachment, &'static str> {
        self.build_htile_rate(io, source, caps)
    }

    fn depth_preflight(&self, rec: &dyn Recorder, regs: &Regs, range: super::issue::barrier::Subresources, pattern: super::issue::barrier::Held, custom: bool, caps: crate::gpu::native_pass::direct::device::Capabilities) -> Result<(), &'static str> {
        use super::issue::barrier::ClearEvidence;
        let t = depth_target_spec(regs)?;
        let Some(e) = self.active.surfaces.get(&t.base).filter(|e| e.samples > 1 && e.aspect.contains(vk::ImageAspectFlags::DEPTH)) else { return Ok(()) };
        if e.locations && !custom && !super::msaa::locations_offered(caps, pattern.0, pattern.1, &pattern.2) {
            return Err("standard_sample_locations_not_offered");
        }
        // A pending HTILE fill is clear evidence only if it covers every layer in the rendering.
        let mut evidence = ClearEvidence::Recorded;
        if t.compressed && !self.refills.meta.is_empty() {
            let meta = htile_bind(regs, &t);
            let (lo, hi) = meta.void_range();
            if self.refills.meta.find(lo, hi) != metaclear::Found::None {
                let stencil = t.stencil.then(|| stencil_bytes(&t, ctx_reg(regs, 0x28044), t.stencil_base)).transpose()?;
                let layout = DepthLayout::for_target(&t, Some(&meta), stencil)?;
                let held = e.depth_layout.ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED)?;
                held.check_rebind(layout)?;
                evidence = if meta.depth_clear(&self.refills.meta, &t, e.layers.max(t.layers)).is_some_and(|(_, (base, count), value)| {
                    base <= range.layer && range.layer + range.layers <= base + count
                        && (e.layers < t.layers || e.check_htile_clear(meta, &t, (base, count), value).is_ok())
                }) {
                    ClearEvidence::PendingFull
                } else {
                    ClearEvidence::PendingUnproven
                };
            }
        }
        rec.depth_pattern_check(e.image, range, pattern, evidence)?;
        if custom && !e.locations && !rec.depth_copy_locations_offered(e.image, caps) {
            // A replacement can carry ordinary standard depth into a compatible image. Its
            // old positions must have a legal representation in any later preserving barrier.
            return Err("standard_sample_locations_not_offered");
        }
        Ok(())
    }

    fn depth_target(&mut self, io: &mut Io<'_>, regs: &Regs) -> Result<Surface, &'static str> {
        self.bind_depth(io, regs, false).and_then(|(surface, _)| self.register_bound_surface(surface))
    }
    fn depth_target_what_if(&mut self, io: &mut Io<'_>, regs: &Regs, visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>) -> Result<Surface, &'static str> {
        self.bind_depth_with::<true, true>(io, regs, false, Some(visit)).map(|(surface, _)| surface)
    }

    fn refill_watch_begin(&mut self) {
        NativeImages::refill_watch_begin(self)
    }

    fn refill_watch_end(&mut self) -> Vec<RefillUse> {
        NativeImages::refill_watch_end(self)
    }

    fn refill_owed(&self, uses: &[RefillUse]) -> bool {
        NativeImages::refill_owed(self, uses)
    }

    fn refill_overwrite(&mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, CoverRect)>) {
        NativeImages::refill_overwrite(self, tsharp, rects)
    }

    fn refill_overwritten(&mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, CoverRect)>) {
        NativeImages::refill_overwritten(self, base, level, rects)
    }

    fn refill_overwrite_sealed(
        &mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, CoverRect)>,
        evaluation: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
    ) {
        self.refill_overwrite_evaluated::<false, _>(tsharp, rects, &mut |_, _| {}, evaluation);
    }

    fn refill_overwritten_sealed(
        &mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, CoverRect)>,
        evaluation: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
    ) {
        self.refill_overwritten_evaluated::<false, _>(base, level, rects, &mut |_, _| {}, evaluation);
    }

    fn store_proved_dcc_overwrite(&mut self, words: &[u32; 8], base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, CoverRect)>) {
        NativeImages::store_proved_dcc_overwrite(self, words, base, level, rects)
    }

    fn refill_for_slots(&mut self, io: &mut Io<'_>) -> Result<(), &'static str> {
        NativeImages::refill_for_slots(self, io)
    }

    fn depth_start_holes(&self, base: u64, layers: (u32, u32), stencil: bool) -> Vec<Hole> {
        let mut holes = self.start_holes(base);
        if let Some(contents) = self.active.surfaces.get(&base).and_then(|e| e.depth_contents.as_deref()) {
            let plane = if stencil { DsPlane::Stencil } else { DsPlane::Depth };
            if !contents.missing(plane, layers) {
                holes.retain(|h| {
                    if contents.restore_gap_only && h.name == hole::ARENA_GAP { return false }
                    if stencil { h.name != name::TARGET_STENCIL } else { !matches!(h.name.as_str(), name::TARGET_HTILE | "target_depth") }
                });
            }
        }
        holes
    }

    fn group_refill_owed(&self, uses: &[RefillUse], depth: Option<Surface>) -> bool {
        depth.is_some_and(|s| self.active.surfaces.get(&s.base)
            .is_none_or(|e| e.image != s.image || e.depth_layout.is_none() || e.touched != self.contents.frame_no))
            || NativeImages::refill_owed(self, uses)
    }

    fn depth_plane_view(&mut self, base: u64, aspect: vk::ImageAspectFlags, layers: (u32, u32), arrayed: bool) -> Result<Surface, &'static str> {
        // The plane of the draw's own depth attachment, sampled through a single-aspect view of the same image (the view cache of the image's other views): the
        // image's own format and the plane's aspect, identity components, the first level, the layers of the draw's rendering.
        let e = self.active.surfaces.get(&base).ok_or(super::targets::refusal::DB_COPY_PLANE_UNREADABLE)?;
        let (image, format, image_aspect, width, height) = (e.image, e.format, e.aspect, e.width, e.height);
        if !(aspect == vk::ImageAspectFlags::DEPTH || aspect == vk::ImageAspectFlags::STENCIL) || !image_aspect.contains(aspect) {
            return Err(super::targets::refusal::DB_COPY_PLANE_UNREADABLE);
        }
        let ty = if arrayed { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let key = ViewKey { ty: ty.as_raw(), format: format.as_raw(), aspect: aspect.as_raw(), comps: [0; 4], levels: (0, 1), layers, min_lod: 0, slices: (0, 0), purpose: Purpose::Sampled };
        let view = self.view(base, key)?;
        self.register_bound_surface(Surface { base, image, view, format, extent: vk::Extent3D { width, height, depth: 1 }, aspect, image_aspect })
    }

    fn depth_planned(&self, regs: &Regs) -> bool {
        let Ok(t) = depth_target_spec(regs) else { return false };
        if t.compressed && !self.refills.meta.is_empty() {
            let m = htile_bind(regs, &t);
            if self.refills.meta.find(m.base, m.size.map_or(u64::MAX, |size| m.base + size)) != metaclear::Found::None {
                return false;
            }
        }
        let stencil_ok = t.stencil_base == 0 || self.depth_bindings.stencil_of.get(&t.stencil_base) == Some(&t.base);
        let htile = t.compressed.then(|| htile_layout(regs, ctx_reg(regs, 0x28044)));
        stencil_ok
            && self.active.surfaces.get(&t.base).is_some_and(|e| {
                e.touched == self.contents.frame_no && !e.volume && (e.format, e.width, e.height, e.levels, e.sw_mode, e.samples) == (t.format, t.width, t.height, t.levels, t.sw_mode, t.samples) && e.layers >= t.layers
                    && e.depth_layout.is_some_and(|proof| proof.matches_target(&t, htile))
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

    fn sampler_compare_what_if(
        &mut self, words: &[u32; 4], compare: bool, uses: rres_sampler::SampleUses,
        visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>,
    ) -> Result<vk::Sampler, &'static str> {
        self.sampler_inner_with::<true>(words, compare, uses, Some(visit))
    }

    fn compare_snapshot(&mut self, io: &mut Io<'_>, words: &[u32; 8], source: Surface) -> Result<Option<Surface>, &'static str> {
        self.d16_snapshot(io, words, source)
    }

    fn depth_compare_format(&mut self, format: vk::Format) -> bool {
        *self.sampler_cache.compare_formats.entry(format).or_insert_with(|| Self::depth_compare_offer(format))
    }

    fn grown(&self) -> u64 {
        self.contents.grown
    }

    fn depth_target_draw(&mut self, io: &mut Io<'_>, regs: &Regs, pattern: Option<(issue::barrier::Held, bool)>, defer: bool) -> Result<(Surface, Option<DepthClearJob>), &'static str> {
        let (surface, clear) = self.bind_depth_draw_with::<false>(io, regs, pattern, defer, None)?;
        Ok((self.register_bound_surface(surface)?, clear))
    }

    fn depth_target_draw_what_if(&mut self, io: &mut Io<'_>, regs: &Regs, pattern: Option<(issue::barrier::Held, bool)>, defer: bool,
        visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>) -> Result<(Surface, Option<DepthClearJob>), &'static str> {
        self.bind_depth_draw_with::<true>(io, regs, pattern, defer, Some(visit))
    }

    fn claim_depth_clear(&mut self, clear: &DepthClearJob) -> Result<super::targets::DepthLoad, &'static str> {
        let result = self.validate_depth_clear_claim(clear);
        self.observe_image_result(issue::allwhy::ImageStage::DepthClearClaim, &result, || Some(clear.region()));
        result?;
        let (lo, hi) = clear.meta.void_range();
        self.refills.meta.take(lo, hi);
        Ok(clear.load())
    }

    fn finish_depth_clear(&mut self, clear: DepthClearJob) {
        let Some(e) = self.active.surfaces.get(&clear.target.base).filter(|e| e.image == clear.image) else { return };
        let all = clear.slices == (0, e.layers);
        let head = format!("meta fill #{} htile {:#x} word {:#010x}: target {:#x} {:?}", clear.fill.index, clear.meta.base, clear.fill.word, clear.target.base, clear.target.format);
        self.after_htile_clear(clear.target.base, clear.value, (!all).then_some(clear.slices), clear.fill, &head);
    }

    fn mark_written(&mut self, base: u64) {
        self.stand.epoch += 1;
        let layers = self.whole_layers(base);
        // The write names no level: its extent is the whole surface, handled as a write of part of its cells (ALIAS-11; `mark_written` has
        // no production caller, the seam default and the live path's tests reach it). A surface not held keeps the unknown extent.
        let last = self.active.surfaces.get(&self.canon(base)).map(|e| e.levels.saturating_sub(1));
        match last {
            Some(last) if self.canon(base) == base => self.alias_wrote_part(base, Some((0, last, layers))),
            _ => self.alias_write_extent(base, None),
        }
        self.contents.ledger.record_command_write(base, 0, 0, layers, Must::Whole);
        // A write through the surface leaves a proven fill of its memory standing only around it.
        self.fills_subtract_written(base, None);
    }

    fn skipped_wrote(&mut self, r: GuestRange, image: bool, over: &[(u64, u64)]) {
        for &(a, b) in over {
            self.refills.voided.add(a, b);
        }
        // A skipped draw's target write is the image's own write, not a buffer write over its memory.
        self.refills.meta_writes.probe_note(r.base, r.base.saturating_add(r.len), if image { "skip-image" } else { "skip-buffer" }, None);
        self.void_memory(r, !image);
        self.homes_skipped_wrote(r);
        // A skipped draw's target write is the image's own: only a command that is not an image write puts words over a DCC range.
        if !image {
            self.count_dcc_buffer_write(r, true);
        }
    }

    fn dispatch_fill(
        &mut self, io: &mut Io<'_>, r: GuestRange, word: u32, byte: Option<u8>, receipt: Option<issue::seam::RecordedFill>,
        regs: Option<metaclear::ClearRegs>,
    ) {
        self.publish_fill(io, r, word, byte, receipt, regs);
    }

    fn memory_written(&mut self, r: GuestRange) {
        // A recorded write after a skipped one makes the bytes its own.
        self.refills.voided.remove(r.base, r.base.saturating_add(r.len));
        self.refills.meta_writes.probe_note(r.base, r.base.saturating_add(r.len), "buffer", None);
        self.void_memory(r, true);
        self.stencil_meta_memory_written(r.base, r.base.saturating_add(r.len));
        self.homes_memory_written(r);
        self.count_dcc_buffer_write(r, false);
        // The cells of the images over those bytes hold older ones: refilled from the arena where they are read or written next.
        self.refill_mark(r);
    }

    fn memory_write_unknown(&mut self) {
        self.forget_dispatch_fills();
        self.void_unknown_writes(None);
    }

    fn memory_write_unknown_reach(&mut self, reach: &RangeSet) {
        self.forget_dispatch_fills();
        self.void_unknown_writes(Some(reach));
    }

    fn unrun_texture_write(&mut self, tsharp: &[u32; 8]) {
        // (A live engine records the write for the DCC keys of the game's memory, `images/dcckeys.rs`, whether a fill is held or not.)
        if self.refills.meta.is_empty() && !self.retirement.live_retire {
            return;
        }
        // The decode is the lax one (the geometry the metadata size needs), as for the extent of the write itself.
        let spec = texture_spec_view(tsharp, true, ImageUses::default(), true).ok();
        let Some(whole) = texture_dcc_write_void(tsharp, spec.as_ref()) else { return };
        // The store may reach the levels and layers its T# views (the ones `refused_storage_write` refuses), so only their metadata is voided; a
        // shape whose per-subresource place is not proven keeps the whole range from the T#'s address.
        if spec.as_ref().is_none_or(|s| s.levels == 1 && s.layers == 1) {
            let (first, end) = whole;
            self.refills.meta.take(first, end);
            self.refills.meta_writes.probe_skip_storage(first, end, tsharp, spec.as_ref());
            self.meta_writes_note(first, end);
            return;
        }
        let parts = spec.as_ref()
            .and_then(|s| texture_dcc_view_parts(s, view_range(&Tsharp::decode(tsharp)), texture_layers(tsharp)))
            .unwrap_or_else(|| vec![whole]);
        for (first, end) in parts {
            self.refills.meta.take(first, end);
            self.refills.meta_writes.probe_skip_storage(first, end, tsharp, spec.as_ref());
            self.meta_writes_note(first, end);
        }
    }

    fn register_clear_words_changed(&self, regs: &Regs) -> bool {
        NativeImages::register_clear_words_changed(self, regs)
    }

    fn target_meta_written(&mut self, regs: &Regs, slot: u32) {
        self.color_meta_written(regs, slot);
    }

    fn arm_color_word(&mut self, regs: &Regs, slot: u32, export: (bool, u8, [u32; 4]), cover: Option<bool>) {
        self.color_word_arm(regs, slot, export, cover);
    }

    fn disarm_color_words(&mut self) {
        self.aliases.write_words.clear();
        self.aliases.cover_why = None;
    }

    fn color_cover_why(&mut self, why: &'static str) {
        self.aliases.cover_why = Some(why);
    }

    fn color_word_partner(&self, regs: &Regs) -> bool {
        Self::color_word_partner(self, regs)
    }

    fn image_word_partner(&self, base: u64) -> bool {
        !self.aliases.overlap.is_empty() && self.has_htile_partner(self.canon(base))
    }

    fn arm_image_word(&mut self, base: u64, word: u32) {
        self.image_word_arm(base, word);
    }

    fn image_fill_refused(&mut self, why: &'static str) {
        self.refills.refill.alias3.image_fill_why.note(why);
    }

    fn unrun_target_write(&mut self, regs: &Regs, color_slot: Option<u32>) {
        // (A live engine records the write for the DCC keys of the game's memory, `images/dcckeys.rs`, whether a fill is held or not.)
        if self.refills.meta.is_empty() && !self.retirement.live_retire {
            return;
        }
        let range = match color_slot {
            Some(slot) => color_meta_write_void(regs, slot),
            None => depth_meta_write_void(regs),
        };
        if let Some((first, end)) = range {
            self.refills.meta.take(first, end);
            self.refills.meta_writes.probe_note(first, end, "skip-target", None);
            self.meta_writes_note(first, end);
        }
        // The CMASK and FMASK planes of a colour target the draw would have written (covcb2m).
        if let Some(slot) = color_slot {
            for (first, end) in color_aux_write_void(regs, slot).into_iter().flatten() {
                self.refills.meta.take(first, end);
                self.refills.meta_writes.probe_note(first, end, "skip-aux", None);
                self.meta_writes_note(first, end);
            }
        }
    }

    fn meta_filled(&mut self, r: GuestRange, word: u32) {
        self.meta_filled_with(r, word, None);
    }

    fn meta_filled_with(&mut self, r: GuestRange, word: u32, regs: Option<metaclear::ClearRegs>) {
        self.refills.meta.add_with_regs(r.base, r.base.saturating_add(r.len), word, regs);
        self.refills.meta_writes.probe_note(r.base, r.base.saturating_add(r.len), "fill", Some(u64::from(word)));
        self.meta_carry_note(r.base, r.base.saturating_add(r.len));
        // The fill is a GPU write of those bytes: the game's memory does not hold them (`images/dcckeys.rs`).
        self.meta_writes_note(r.base, r.base.saturating_add(r.len));
        // A whole fill of a compressed surface's metadata with an uncompressed word makes its data bytes plain (`images/metastate.rs`, ALIAS-12).
        self.meta_fill_state(r, word);
    }

    fn texture_booker(&self, base: u64) -> Option<u64> {
        self.dcc_booked_by(base)
    }

    fn memory_filled(&mut self, io: &mut Io<'_>, r: GuestRange, byte: u8) {
        let (lo, hi) = (r.base, r.base.saturating_add(r.len));
        self.shadow_parked(lo, hi);
        self.fills_add(lo, hi, byte);
        // The surfaces this frame has used whose whole memory the fill covers and whose bytes are texels (`dccflag.rs`).
        let bases = self.fill_clear_bases(lo, hi);
        let (mut cleared, mut refused) = (0u32, 0u32);
        for base in bases {
            let Some(e) = self.active.surfaces.get_mut(&base) else { continue };
            match fill_clear_value(e.format, byte) {
                Ok(value) => {
                    io.rec.image_use(e.image, e.aspect, Use::TransferDst);
                    let cmd = io.rec.cmd();
                    if cmd == vk::CommandBuffer::null() || io.rec.failed().is_some() {
                        continue;
                    }
                    unsafe { ctx().device.cmd_clear_color_image(cmd, e.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &value, &[full_range(e.aspect, e.levels, e.layers)]) };
                    if D::WHAT_IF && let Some(mut log) = io.rec.writer_log().and_then(|w| w.recorded(None)) {
                        let origin = writer_spans::buffer_origin(&mut log, lo, hi);
                        writer_spans::resident(&mut log, e, ImageWrite {
                            range: full_range(e.aspect, e.levels, e.layers), area: None, channels: None,
                            strength: issue::allwhy::writer_log::Strength::Definite,
                        }, origin);
                    }
                    e.filled = (0, e.levels.saturating_sub(1));
                    e.pending.clear();
                    e.deferred.clear();
                    e.created_holes = false;
                    e.alias_holes.clear();
                    e.incomplete = false;
                    let (levels, layers) = (e.levels, e.layers);
                    self.contents.ledger.record_levels(base, 0, levels.saturating_sub(1), (0, layers));
                    if e.aspect == vk::ImageAspectFlags::COLOR {
                        self.contents.ledger.color_producer(base, (0, levels.saturating_sub(1)), (0, layers),
                            ColorStore::Transfer { recording: io.rec.recording() });
                    }
                    // The clear is the image's own newest write of every cell: the arena's fill is not owed it.
                    self.refill_dropped(base);
                    cleared += 1;
                }
                Err(why) => {
                    refused += 1;
                    // The fill is a buffer write like any other (`memory_written` marked every cell it reached): its bytes move into the
                    // image from the arena where a cell is read or written next (`images/refill.rs`), whatever the format and the value
                    // (mem-0046 to mem-0048: no clear value is needed, nothing is converted). The image is not made unproven by it.
                    let line = format!("fill {lo:#x}+{:#x} byte {byte:#04x}: surface {base:#x} {:?} not cleared ({why}); its cells are refilled from the arena where they are read or written", hi - lo, e.format);
                    self.fill_line(line);
                }
            }
        }
        // Every sample of a wholly covered plain stencil plane gets the fill byte.
        for base in self.fill_stencil_planes(lo, hi) {
            self.clear_stencil_plane(io, base, byte);
        }
        self.fill_line(format!("fill {lo:#x}+{:#x} byte {byte:#04x}: accepted by the proof, {cleared} surfaces cleared, {refused} refused", hi - lo));
    }

    fn note_fill(&mut self, line: String) {
        self.fill_line(line);
    }

    fn fill_notes(&self) -> Vec<String> {
        let rl = self.census_on().then(|| format!("t_resource_level_0 commands (desc-0158; sequence numbers as `set_command`): {}", self.frame_census.rl_cmds.borrow().iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" ")));
        self.frame_census.fill_lines.iter().chain(self.frame_census.target_lines.iter()).cloned().chain(self.census_on().then(|| self.sync_line())).chain(self.census_on().then(|| self.refills.refill.line())).chain(rl).collect()
    }

    fn census_names(&self) -> Vec<(&'static str, u64)> {
        if !self.census_on() {
            return Vec::new();
        }
        let mut rows = vec![
            (name::NOTED_T_RESOURCE_LEVEL_0, self.frame_census.rl_uses[0].get()),
            (name::NOTED_T_RESOURCE_LEVEL_0_COMMANDS, self.frame_census.rl_cmds.borrow().len() as u64),
            (name::NOTED_T_USES, self.frame_census.rl_uses[1].get()),
            (name::NOTED_T_W1_BIT29, self.frame_census.t_inert[0].get()),
            (name::NOTED_T_W4_BITS_15_14, self.frame_census.t_inert[1].get()),
            (name::NOTED_T_W4_BITS_31_29, self.frame_census.t_inert[2].get()),
            (name::NOTED_T_W5_BITS_30_27, self.frame_census.t_inert[3].get()),
            (name::NOTED_T_BIG_PAGE, self.frame_census.t_inert[4].get()),
            (name::NOTED_T_MIN_LOD_WARN, self.frame_census.t_inert[5].get()),
            (name::NOTED_T_ARRAY_PITCH_INERT, self.frame_census.t_inert[6].get()),
            (name::NOTED_T_MIP_RANGE_CLAMPED, self.frame_census.t_inert[7].get()),
            (name::NOTED_T_1D_HEIGHT, self.frame_census.t_inert[8].get()),
            (name::NOTED_T_FORMAT_UNDEFINED, self.frame_census.t_inert[9].get()),
            (name::NOTED_T_DST_SEL_RESERVED, self.frame_census.t_inert[10].get()),
            (name::NOTED_T_UNBOUND, self.frame_census.t_inert[11].get()),
            (name::NOTED_T_MIN_LOD_SAMPLER_CLAMP, self.frame_census.t_inert[12].get()),
            (name::FLOAT_DENORM32_DEVICE_CHOICE, self.frame_census.float_left.len() as u64),
            (name::IMAGE_GUEST_BYTES_COMPRESSED_AS_PLAIN, self.recorders.counts.plain()),
            (name::IMAGE_GUEST_BYTES_COMPRESSED_MERGED, self.recorders.counts.merged()),
            (name::IMAGE_GUEST_DEPTH_PLANE_SERVED, self.recorders.counts.depth()),
            (name::SAVED_LAYOUT_FROM_CONSUMER, self.frame_census.saved_layout_from_consumer),
            (name::TEXTURE_DCC_CLEAR_VIEW_FORMAT, self.frame_census.dcc_view_clears),
            (name::TEXTURE_DCC_CLEAR_REVERSED_SWAP, self.frame_census.dcc_reversed_clears),
            (name::TEXTURE_DCC_FILL_PARTIAL, self.frame_census.dcc_partial.len() as u64),
            (name::DETILE_PIPES_CHIP_WIDE, self.frame_census.pipes_wide.len() as u64),
            (name::BUFFER_UNBOUNDED_ARENA_RUN, self.frame_census.arena_runs),
            (name::TEXTURE_LINEAR_BC_PITCH_TEXELS, self.frame_census.bc_pitch_texels.borrow().len() as u64),
            (name::TEXEL_SCALED_STORE_CVT_RULE, self.recorders.counts.scaled_modules()),
            (name::TEXTURE_IS_TARGET_PREDRAW_COPY, self.stand.predraw),
            (name::LAUNCH_ROWS[0], self.frame_census.launch_counts[0]),
            (name::LAUNCH_ROWS[1], self.frame_census.launch_counts[1]),
            (name::LAUNCH_ROWS[2], self.frame_census.launch_counts[2]),
            (name::LAUNCH_ROWS[3], self.frame_census.launch_counts[3]),
            (name::LAUNCH_ROWS[4], self.frame_census.launch_counts[4]),
            (name::LAUNCH_ROWS[5], self.frame_census.launch_counts[5]),
            (name::LAUNCH_ROWS[6], self.frame_census.launch_counts[6]),
            (name::LAUNCH_ROWS[7], self.frame_census.launch_counts[7]),
            (name::LAUNCH_ROWS[8], self.frame_census.launch_counts[8]),
            (name::LAUNCH_ROWS[9], self.frame_census.launch_counts[9]),
            (name::LAUNCH_ROWS[10], self.frame_census.launch_counts[10]),
        ];
        // The first three rows are printed even when their count is zero.
        rows.extend(targets::ps_rows::NAMES.iter().zip(&self.frame_census.ps_order_rows).enumerate()
            .filter(|&(i, (_, &n))| i <= targets::ps_rows::NO_STAGE || n != 0)
            .map(|(_, (&name, &n))| (name, n)));
        rows
    }

    fn note_arena_runs(&mut self, n: u32) {
        if self.census_on() {
            self.frame_census.arena_runs += u64::from(n);
        }
    }

    fn note_scaled_store_module(&mut self, handle: u64) {
        if self.census_on() {
            self.recorders.counts.note_scaled_module(handle);
        }
    }

    fn note_compute_launch(&mut self, row: &'static str) {
        if self.census_on() {
            if let Some(i) = name::LAUNCH_ROWS.iter().position(|r| *r == row) {
                self.frame_census.launch_counts[i] += 1;
            }
        }
    }

    fn note_ps_order(&mut self, row: usize) {
        if self.census_on() {
            if let Some(n) = self.frame_census.ps_order_rows.get_mut(row) {
                *n += 1;
            }
        }
    }

    fn note_float_module(&mut self, handle: u64) {
        if self.census_on() {
            self.frame_census.float_left.insert(handle);
        }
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

    fn guest_sync_branch(&self, arena: &dyn Arena, r: GuestRange) -> Option<super::draw::DrawBranch> {
        Some(NativeImages::guest_sync_branch(self, arena, r))
    }

    fn guest_sync_sealed(&self, evaluation: &mut rdna::seal::Evaluation<'_, rdna::seal::On>, arena: &dyn Arena, r: GuestRange) {
        let _ = self.adopt_guest_sync::<rdna::seal::On, false>(evaluation, arena, r);
    }

    fn sync_to_arena(&mut self, io: &mut Io<'_>, r: GuestRange) -> Result<u32, &'static str> {
        self.sync_to_arena_of(io, r)
    }

    fn guest_syncs(&self) -> (u64, u64) {
        (self.guest_reads.syncs[0], self.guest_reads.syncs[2])
    }

    fn start_holes(&self, base: u64) -> Vec<Hole> {
        NativeImages::start_holes(self, base)
    }

    fn prt_fault_pieces(&self, arena: &dyn Arena, base: u64, layers: (u32, u32), ask: &PrtFaultAsk) -> Result<Option<PrtFaultCut>, &'static str> {
        NativeImages::prt_fault_pieces(self, arena, base, layers, ask)
    }

    fn prt_fault_scratch_plan(&self, arena: &dyn Arena, base: u64, layers: (u32, u32), ask: &PrtScratchAsk) -> Result<Option<PrtScratchPlan>, &'static str> {
        NativeImages::prt_fault_scratch_plan(self, arena, base, layers, ask)
    }

    fn prt_fault_scratch(&mut self, base: u64, layers: (u32, u32), level: u32) -> Result<Surface, &'static str> {
        NativeImages::prt_fault_scratch(self, base, layers, level)
    }

    fn refused_write(&mut self, base: u64) {
        self.alias_refused_extent(base, None);
        let base = self.canon(base);
        let layers = self.whole_layers(base);
        self.refuse_view(base, 0, 0, layers);
    }

    fn mark_written_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        self.mark_written_cover(base, lo, hi, layers, Must::Whole);
    }

    fn mark_written_cover(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: Must) {
        self.mark_written_cover_with(base, lo, hi, layers, must, true);
    }

    fn stencil_db_write(&mut self, base: u64, layers: (u32, u32), compress_disabled: bool) {
        self.stencil_meta_db_write_with(base, layers, compress_disabled);
    }

    fn stencil_decompress_wanted(&self, regs: &Regs) -> bool {
        self.stencil_meta_decompress_wanted(regs)
    }

    fn stencil_decompressed(&mut self, regs: &Regs) {
        self.stencil_meta_decompressed(regs);
    }

    fn stencil_expand_refused(&mut self, why: &'static str) {
        self.refills.refill.alias3.stencil_expand_why.note(why);
    }

    fn mark_depth_cover(&mut self, base: u64, level: u32, layers: (u32, u32), aspects: vk::ImageAspectFlags, must: Must) {
        self.alias_depth_dependencies(base, layers, aspects);
        // The write's own aspects say whether its row may have reached the STENCIL aspect (`heldstencil.rs`, the per-aspect ledger).
        let saved = self.contents.ledger.depth_only_of;
        self.contents.ledger.depth_only_of = (!aspects.contains(vk::ImageAspectFlags::STENCIL)).then_some(base);
        if aspects.contains(vk::ImageAspectFlags::DEPTH) {
            self.mark_written_cover(base, level, level, layers, must);
        } else {
            self.stand.epoch += 1;
            self.contents.ledger.record_plane_cover(base, (level, level), layers, &Must::Nothing, false);
        }
        self.contents.ledger.depth_only_of = saved;
    }

    fn refused_color_target(&mut self, spec: &TargetSpec, regs: &Regs, slot: u32) {
        self.alias_refused_color_target(spec, regs, slot);
        self.refuse_view(self.canon(spec.base), spec.mip, spec.mip, spec.store_layers());
    }

    fn refused_storage_group(&mut self, t: &Tsharp, group: &issue::seam::SkippedStorageGroup) {
        let (lo, hi) = view_range(t);
        let layers = texture_layers(&t.raw);
        self.alias_refused_group(t, Some((lo, hi, layers)), group);
        self.refuse_view(self.canon(t.base), lo, hi, layers);
    }

    fn refused_storage_with_colors(&mut self, t: &Tsharp, regs: &Regs) {
        let (lo, hi) = view_range(t);
        let layers = texture_layers(&t.raw);
        self.alias_refused_storage_with_colors(t, Some((lo, hi, layers)), regs);
        self.refuse_view(self.canon(t.base), lo, hi, layers);
    }

    fn refused_storage_write(&mut self, t: &Tsharp) {
        let (lo, hi) = view_range(t);
        let layers = texture_layers(&t.raw);
        self.alias_refused_storage(t, Some((lo, hi, layers)));
        self.refuse_view(self.canon(t.base), lo, hi, layers);
    }

    fn refused_write_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        self.alias_refused_extent(base, Some((lo, hi, layers)));
        let base = self.canon(base);
        self.refuse_view(base, lo, hi, layers);
    }

    fn refused_depth_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), aspects: vk::ImageAspectFlags) {
        let saved = self.contents.ledger.depth_only_of;
        // The canonical base is the one the row is made under (`refused_write_levels`).
        let canon = self.canon(base);
        self.contents.ledger.depth_only_of = (!aspects.contains(vk::ImageAspectFlags::STENCIL)).then_some(canon);
        self.refused_write_levels(base, lo, hi, layers);
        self.contents.ledger.depth_only_of = saved;
    }

    fn set_command(&mut self, seq: u64) {
        self.contents.ledger.cmd = seq;
    }

    fn log_read(&self, base: u64, line: &dyn Fn() -> String) {
        if !self.contents.ledger.log_on {
            return;
        }
        D::Pictures::note(&self.recorders.prt_reads, || base);
        let c = if self.contents.ledger.cmd == Unrun::NO_CMD { "no command".to_string() } else { super::compute::cmd_name(self.contents.ledger.cmd) };
        let mut m = self.contents.ledger.read_fields.borrow_mut();
        let v = m.entry(self.canon(base)).or_default();
        let line = format!("{c}: read of {base:#x}: {}", line());
        if v.len() < 64 && !v.last().is_some_and(|l| l.ends_with(&line[line.find(':').map_or(0, |i| i + 1)..])) {
            v.push(line);
        }
    }

    fn dump_facts(&self, base: u64, level: u32, layer: u32) -> Option<DumpFacts> {
        let e = self.active.surfaces.get(&base)?;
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
            unproven: self.unproven_view(base, base, level, level, (layer, 1)).map(|(n, _, refused)| (n, refused)),
            writers: self.contents.ledger.writers.get(&key).map(|w| w.iter().copied().collect()).unwrap_or_default(),
            refused_writer: self.contents.ledger.refused.contains(&key),
            first_refused: self.contents.ledger.first_refused.get(&key).copied(),
            first_refused_any: self.contents.ledger.first_refused.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).next().map(|(k, c)| (*k, *c)),
            removals: self.contents.ledger.removals.get(&base).cloned().unwrap_or_default(),
            checks: self.contents.ledger.checks.borrow().get(&base).cloned().unwrap_or_default(),
            named_by_image: self.contents.ledger.named_by_image.borrow().iter().map(|(b, (n, c, v))| (*b, n.to_string(), *c, v.clone())).collect(),
            read_fields: self.contents.ledger.read_fields.borrow().get(&base).cloned().unwrap_or_default(),
            prt_device_value: self.contents.ledger.prt_device_value_lines(),
            start_holes: e.pending.clone(),
        })
    }

    fn compare_facts(&self, base: u64) -> Option<CompareFacts> {
        let e = self.active.surfaces.get(&base)?;
        let writers: BTreeSet<u64> = self.contents.ledger.writers.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).flat_map(|(_, w)| w.iter().copied()).collect();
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
            refused_writer: any_layer(&self.contents.ledger.refused, base),
            guest_range: e.range,
        })
    }

    fn take_prt_reads(&mut self) -> super::prtpics::Reads {
        if D::Pictures::ENABLED { D::Pictures::take(&mut self.recorders.prt_reads) } else { Default::default() }
    }

    fn note_prt_resolver_reads(&mut self) {
        D::Pictures::note_resolver(&mut self.recorders.prt_reads);
    }

    fn prt_picture_key(&self, arena: &dyn Arena, base: u64) -> Option<super::prtpics::ImageKey> {
        if D::Pictures::ENABLED { self.picture_key(arena, base) } else { None }
    }

    fn prt_picture_slot(&self, arena: &dyn Arena, view: bindless::ViewInfo) -> Option<super::prtpics::ImageKey> {
        if D::Pictures::ENABLED { self.picture_slot(arena, view) } else { None }
    }

    fn prt_picture_facts(&self, key: super::prtpics::ImageKey) -> Option<super::prtpics::Facts> {
        if D::Pictures::ENABLED { self.picture_facts(key) } else { None }
    }

    fn command_reads(&self) -> BTreeMap<u64, BTreeSet<u64>> {
        self.contents.ledger.reads.clone()
    }

    fn unproven_contents(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32)> {
        let image = self.canon(base);
        let e = self.active.surfaces.get(&image)?;
        let r = self.unproven_view(image, base, lo, hi, layers);
        self.contents.ledger.log_check(image, base, lo, hi, layers, e.created_holes, e.alias_holes.len(), e.incomplete, r);
        r.map(|(name, level, _)| (name, level))
    }

    fn survey_color_target(&self, regs: &Regs, slot: u32, layers: u32, area: CoverRect) -> Option<Vec<Hole>> {
        self.survey_color_load(regs, slot, layers, area)
    }

    fn color_pass_holes(&self, requests: &[Option<super::draw::color_pass::Read>], area: CoverRect) -> Vec<Vec<Hole>> {
        requests.iter().map(|request| request.map_or_else(Vec::new, |r| {
            if self.active.surfaces.get(&self.canon(r.surface.base)).is_some_and(|e| e.samples == r.samples) {
                attachment::holes_at(self, &r.surface, r.level, r.layers, area)
            } else {
                vec![Hole::new(hole::IMAGE_CONTENTS_UNPROVEN, r.surface.base)]
            }
        })).collect()
    }

    fn color_load_holes(&self, surface: &Surface, layers: (u32, u32), rect: CoverRect) -> Vec<Hole> {
        attachment::holes(self, surface, layers, rect)
    }

    fn unproven_contents_why(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32, bool)> {
        let image = self.canon(base);
        let e = self.active.surfaces.get(&image)?;
        let r = self.unproven_view(image, base, lo, hi, layers);
        self.contents.ledger.log_check(image, base, lo, hi, layers, e.created_holes, e.alias_holes.len(), e.incomplete, r);
        r
    }

    fn unproven_draw_view(
        &self, base: u64, lo: u32, hi: u32, layers: (u32, u32), reader: u8,
        visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>,
    ) -> Option<(&'static str, u32, bool)> {
        let image = self.canon(base);
        let entry = self.active.surfaces.get(&image)?;
        let status = if let Some(mut evaluation) = visit.texture_view_evaluation(reader) {
            self.admit_view_contents(&mut evaluation, entry, image, base, (lo, hi), layers)
        } else {
            self.unproven_view(image, base, lo, hi, layers)
        };
        self.contents.ledger.log_check(image, base, lo, hi, layers, entry.created_holes, entry.alias_holes.len(), entry.incomplete, status);
        status
    }

    fn held_srgb_image(&self, base: u64, visit: &mut HeldSrgbVisitor<'_>) -> bool {
        let Some((held, offers)) = self.held_srgb_image_at(base) else { return false };
        visit(held, offers);
        true
    }

    fn survey_texture(&self, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> Vec<&'static str> {
        match self.resolve_volume_uav_level(tsharp, write) {
            Err(why) => vec![why],
            Ok(Some((words, _))) => self.survey_texture_impl::<false>(&words, write, uses, None),
            Ok(None) => self.survey_texture_impl::<false>(tsharp, write, uses, None),
        }
    }

    fn uav_span_words(&self, tsharp: &[u32; 8], write: bool) -> Result<Option<[u32; 8]>, &'static str> {
        NativeImages::uav_span_words(self, tsharp, write)
    }

    fn observe_texture(&self, arena: &dyn Arena, tsharp: &[u32; 8], write: bool, uses: ImageUses, evidence: &mut super::issue::allwhy::Evidence) {
        use super::issue::allwhy::{ImageCheck, ImageWork};
        let uses = if write { ImageUses { store: true, ..uses } } else { uses };
        // The use in the native order (`texture_used`): the decode and the depth or stencil plane checks (`preflight_texture_planes`), the
        // refill, then the surface's own checks (`texture_surface_of`) and its creation. The first refusal is the native stop; a later
        // step's refusals are research lines (`NativeStop`).
        let mut stop = super::issue::allwhy::NativeStop::default();
        // A 3D UAV T# of a level above 0 is observed as the storage view of that level of the volume the store made (`resolve_volume_uav_level`, covdesc2t4).
        let resolved = match self.resolve_volume_uav_level(tsharp, write) {
            Ok(r) => r.map(|(words, _)| words),
            Err(why) => {
                stop.refuse(evidence, why, None);
                return;
            }
        };
        let tsharp = resolved.as_ref().unwrap_or(tsharp);
        let spec = tsharp::observe_spec(tsharp, uses, write, &mut stop, evidence);
        self.observe_texture_planes(arena, tsharp, write, spec.as_ref(), &mut stop, evidence);
        let Some(spec) = spec else { return };
        let key = self.canon(spec.t.base);
        stop.nested(evidence, |evidence| self.observe_texture_refill(arena, &spec, write, evidence));
        // `texture_surface_of`'s checks come before it makes the image.
        for name in self.survey_texture_impl::<true>(tsharp, write, uses, Some(spec.clone())) {
            stop.refuse(evidence, name, None);
        }
        let work = ImageWork::Texture(*tsharp, write);
        if write && self.refill_will_serve(key) && self.refill_view_owed(key, (spec.base_level, spec.base_level), (spec.base_layer, spec.view_layers)) {
            evidence.image_pending(work, ImageCheck::StorageOverwrite);
        }
        if self.active.surfaces.get(&key).is_none() {
            let cube = matches!(spec.dim, Dim::Cube | Dim::CubeArray);
            let volume = spec.dim == Dim::D3;
            let format = self.observed_texture_format(&spec, write, uses);
            let wants_twin = D::WHAT_IF && ((uses.degamma && !uses.no_degamma && !write) || self.srgb_views.srgb_family.contains(&spec.t.base));
            stop.nested(evidence, |evidence| self.observe_create_request(&Request { format, cube, volume, width: spec.t.width, height: spec.t.height, depth: spec.depth, levels: spec.levels, layers: spec.layers, target: false },
                spec.samples, false, wants_twin, work, evidence));
            if !write || uses.names_texel_read() {
                evidence.image_pending(work, ImageCheck::TextureInitialContents);
            }
            evidence.image_pending(work, ImageCheck::TextureMemoryBind);
        } else if self.active.surfaces.get(&key).is_some_and(|e| e.touched != self.contents.frame_no || e.layers < spec.layers || family_of(e) != family_of_spec(&spec)) {
            evidence.image_pending(work, ImageCheck::TextureRebind);
        }
    }

    fn observe_target(&self, io: &Io<'_>, regs: &Regs, slot: Option<u32>, locations: Option<bool>, evidence: &mut super::issue::allwhy::Evidence) {
        self.observe_target_bind(io.arena, &*io.rec, regs, slot, locations, evidence, None);
    }

    fn observe_target_what_if(&self, io: &Io<'_>, regs: &Regs, slot: Option<u32>, locations: Option<bool>, evidence: &mut super::issue::allwhy::Evidence, visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>) {
        self.observe_target_bind(io.arena, &*io.rec, regs, slot, locations, evidence, Some(visit));
    }

    fn observe_refill_slots(&self, arena: &dyn Arena, evidence: &mut super::issue::allwhy::Evidence) {
        self.observe_slot_refills(arena, evidence);
    }

    fn observe_guest_sync_range(&self, arena: &dyn Arena, range: GuestRange, evidence: &mut super::issue::allwhy::Evidence) {
        self.observe_guest_sync(arena, range, evidence);
    }

    fn observe_image_frame(&mut self, frame: usize) {
        self.contents.ledger.diagnostics.record(|out| {
            out.frame = frame;
            out.image_owner = None;
            out.image_occurrence = 0;
        });
    }

    fn observe_image_command(&mut self, at: At) {
        self.contents.ledger.diagnostics.what_if(|visits| visits.set_owner(Some(at)));
        self.contents.ledger.diagnostics.record(|out| {
            out.image_owner = Some(issue::allwhy::ImageOrigin { frame: out.frame, at });
        });
    }

    fn finish_image_findings(&mut self, allwhy: &mut issue::allwhy::Frame) {
        self.contents.ledger.diagnostics.record(|out| {
            for finding in out.image_boundary_findings.drain(..).chain(out.image_findings.drain(..)) {
                allwhy.image_finding(finding);
            }
        });
    }

    fn picture_what_if_visits(&mut self) -> Option<&mut issue::allwhy::what_if::wifimg::Visits> {
        self.contents.ledger.diagnostics.what_if_visits()
    }

    fn begin_range_replay(&mut self, identity: Option<(u64, u64)>) {
        self.contents.ledger.diagnostics.begin_range_replay(identity);
    }

    fn finish_image_what_if(&mut self, scope: &mut issue::allwhy::what_if::Scope) {
        self.contents.ledger.diagnostics.what_if(|visits| visits.drain_to(scope));
        if let Some(recording) = self.contents.ledger.diagnostics.range_replay() {
            scope.append_range_batch(std::mem::take(&mut recording.batch));
        }
    }

    fn observe_image_writes(&mut self, cmd: u64, ran: bool, evidence: &mut issue::allwhy::Evidence, holes: Option<issue::allwhy::CommandHoles<'_>>) {
        self.contents.ledger.diagnostics.what_if(|visits| visits.set_owner(None));
        self.contents.ledger.diagnostics.record(|observed| {
            if let Some(holes) = holes { evidence.actual_image_command_holes(holes, &observed.unowned_image_holes); }
            for (work, check) in observed.completed.drain(..) {
                evidence.image_completed(work, check);
            }
            for name in observed.taints.drain(..) {
                evidence.taint_name(&name, false);
            }
            observed.finish(&self.active.surfaces, cmd, ran && evidence.has_failure());
            let owner = observed.image_owner.take().filter(|owner| owner.at.cmd() == cmd);
            for finding in observed.image_findings.drain(..) {
                if owner.is_some() && finding.owner == owner {
                    evidence.image_finding(finding);
                } else {
                    observed.image_boundary_findings.push(finding);
                }
            }
        });
    }

    fn observed_attachment_refused(&self, base: u64, layer: u32) -> bool {
        self.contents.ledger.refused.contains(&(self.canon(base), 0, layer))
    }

    fn replay_map_order_unproven(&self, base: u64, image: Option<vk::Image>) -> bool {
        D::SAVED_REPLAY && self.active.surfaces.get(&self.canon(base)).is_some_and(|entry|
            image.is_none_or(|image| entry.image == image) && entry.replay_map_order_unproven())
    }

    fn observe_attachment_history(&self, surface: &Surface, level: u32, layer: u32, rect: CoverRect, evidence: &mut super::issue::allwhy::Evidence) {
        use ash::vk::Handle as _;
        let base = self.canon(surface.base);
        let extent = (surface.extent.width, surface.extent.height);
        let Some(rect) = cover::clip(rect, extent) else { return };
        if self.active.surfaces.get(&base).is_none_or(|e| e.image != surface.image || layer >= e.layers) {
            return;
        }
        let Some(observed) = self.contents.ledger.diagnostics.state() else { return };
        if let Some(cell) = observed.cells.get(&(base, level, layer)) {
            let mut writers = cell.writers.iter().filter(|cmd| {
                cell.clean_by_writer.get(cmd).and_then(Option::as_ref).is_none_or(|c| !c.covers(rect, extent))
            }).copied().peekable();
            if writers.peek().is_some() {
                evidence.dependency(hole::READ_BEFORE_WRITE, writers);
                evidence.detail(hole::READ_BEFORE_WRITE, format!("attachment_layer:{layer}"));
            }
        }
        if let Some(cell) = observed.carry.get(&(base, surface.image.as_raw(), level, layer)) {
            let mut writers = cell.writers.iter().filter(|writer| {
                cell.clean_by_writer.get(writer).and_then(Option::as_ref).is_none_or(|c| !c.covers(rect, extent))
            }).copied().peekable();
            if writers.peek().is_some() {
                evidence.carried(name::CARRY_INCOMPLETE, writers);
            }
        }
    }

    fn what_if_color_attachment(&self, surface: &Surface, level: u32, layers: (u32, u32), rect: CoverRect, part: u8, visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>) {
        self.what_if_color_load(surface, level, layers, rect, part, visit);
    }

    fn what_if_clear_claims(&self, color: &[ColorClearJob], depth: Option<&DepthClearJob>, visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>) {
        self.what_if_target_clear_claims(color, depth, visit);
    }

    fn observed_carried_writers(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Vec<super::issue::allwhy::WriterRef> {
        use ash::vk::Handle as _;
        let base = self.canon(base);
        let Some(observed) = self.contents.ledger.diagnostics.state() else { return Vec::new() };
        let Some(e) = self.active.surfaces.get(&base) else { return Vec::new() };
        let image = e.image.as_raw();
        let end = layers.0.saturating_add(layers.1.max(1));
        observed.carry
            .range((base, image, lo, 0)..=(base, image, hi.max(lo), u32::MAX))
            .filter(|(key, _)| (layers.0..end).contains(&key.3))
            .flat_map(|(_, cell)| cell.writers.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    fn observed_refused_writers(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) -> Vec<u64> {
        let Some(observed) = self.contents.ledger.diagnostics.state() else { return Vec::new() };
        let base = self.canon(base);
        let end = layers.0.saturating_add(layers.1.max(1));
        observed.cells
            .range((base, lo, 0)..=(base, hi.max(lo), u32::MAX))
            .filter(|(key, _)| (layers.0..end).contains(&key.2))
            .flat_map(|(_, cell)| cell.writers.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    fn observe_image_reads(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32), evidence: &mut super::issue::allwhy::Evidence) {
        use ash::vk::Handle as _;
        let image = self.canon(base);
        let Some(e) = self.active.surfaces.get(&image) else {
            evidence.unevaluated("image_contents:surface_allocation");
            return;
        };
        let which = if image == base { DsPlane::Depth } else { DsPlane::Stencil };
        let plane_holes = e.holes_for_plane(which, layers);
        self.contents.ledger.observe_image_reads(image, base, e.image.as_raw(), lo, hi, layers, plane_holes, e.incomplete, evidence);
    }

    fn what_if_read_view(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32), visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>) {
        self.visit_read_view(base, lo, hi, layers, visit);
    }

    fn attachment_cells(&self, surface: &Surface, (first, count): (u32, u32))
        -> Vec<(std::ops::Range<u64>, super::issue::allwhy::writer_log::ReadVersion)>
    {
        let Some(e) = self.active.surfaces.get(&self.canon(surface.base)).filter(|e| e.image == surface.image) else {
            return Vec::new();
        };
        (first..first.saturating_add(count).min(e.layers))
            .map_while(|layer| attachment::carried_cover_read(e, (surface.base, 0, layer))).collect()
    }

    fn what_if_carried_cover(&self, frame: &FrameStart, prev: Option<&super::issue::allwhy::WriterView>, scope: &mut super::issue::allwhy::what_if::Scope) {
        self.visit_carried_cover(frame, prev, scope);
    }

    fn survey_sampler(&self, ssharp: &[u32; 4], uses: rres_sampler::SampleUses) -> Option<&'static str> {
        self.survey_sampler_compare(ssharp, false, uses)
    }

    fn survey_sampler_branch(&self, ssharp: &[u32; 4], compare: bool, uses: rres_sampler::SampleUses) -> Option<super::draw::DrawBranch> {
        Some(Self::sampler_spec_check::<true>(ssharp, compare, uses, ctx().limits).branch.expect("sampler decode was observed"))
    }

    fn survey_sampler_compare(&self, ssharp: &[u32; 4], compare: bool, uses: rres_sampler::SampleUses) -> Option<&'static str> {
        if self.sampler_cache.samplers.contains_key(&(*ssharp, compare, uses.border_dst_sel, uses.non_volume, uses.perf_mod, uses.degamma_view, uses.minmax, uses.no_srgb_views, uses.unnorm, uses.border_table, uses.unorm_view, uses.lod_floor)) {
            return None;
        }
        let c = ctx();
        let caps = rres_sampler::native_caps(c);
        rres_sampler::decode_for(*ssharp, compare, caps, uses).err().map(rres_sampler::refusal_name)
    }

    fn written(&self, base: u64) -> Option<Surface> {
        self.active.surfaces.get(&base).filter(|_| self.contents.ledger.is_recorded(base)).and_then(|e| e.last)
    }

    /// The image a flip presents. Strict: the surface a command that ran wrote, with every texel of it proven (a load hole is the refusal
    /// `read_before_write` or `color_load_unproven`). G487 carry (live, `stand.carry`): the PS5 scans out what display memory holds, so the
    /// engine's image is presented as it is. A surface with a load hole is presented and counted (`present_display_unproven`); a display
    /// address no command that ran wrote, with an image held at it, presents the held image, counted the same way (`present_not_written`).
    /// With no image at all there is nothing to present from here (`display_source` has no `Io`, so it cannot make one from memory): the
    /// absence is noted as before and the answer is `Ok(None)`. The flip path that has an `Io` asks `display_memory::display_pick` instead
    /// (N8 round 2: it calls this first, then makes the picture from guest memory). Cost: one flag test when strict; one count per unproven present.
    fn display_source(&self, base: u64) -> Result<Option<Surface>, &'static str> {
        let carry = self.stand.carry && !self.stand.on;
        let written = self.written(base);
        let (surface, unwritten) = match written {
            Some(surface) => (surface, false),
            None => match carry.then(|| self.held(base)).flatten() {
                Some(surface) => (surface, true),
                None => {
                    super::livepresent::note_absence(super::livepresent::Absence::classify(self.display_facts(base)));
                    return Ok(None);
                }
            },
        };
        let mut unproven = unwritten.then_some(super::livepresent::name::PRESENT_NOT_WRITTEN);
        if surface.aspect == vk::ImageAspectFlags::COLOR {
            let area = (0, 0, surface.extent.width, surface.extent.height);
            if let Some(hole) = self.color_load_holes(&surface, (0, 1), area).first() {
                let reason = match hole.name.as_str() {
                    hole::READ_BEFORE_WRITE => hole::READ_BEFORE_WRITE,
                    _ => super::draw::refusal::COLOR_LOAD_UNPROVEN,
                };
                if !carry {
                    return Err(reason);
                }
                unproven = Some(reason);
            }
        }
        if let Some(reason) = unproven {
            note_present_display_unproven(base, reason);
        }
        Ok(Some(surface))
    }

    fn display_region(&self, surface: Surface) -> Result<super::resource::Region, &'static str> {
        use super::resource::{Region, Resource, ResourceHistory};
        let history = &self.contents.ledger.history;
        let id = history.identity(surface)?;
        let layout = history.layout(id, surface.aspect)?;
        let (offset, len) = layout.layout.level_bytes(0).ok_or(hole::IMAGE_CONTENTS_UNPROVEN)?;
        if layout.samples != 1 || surface.aspect != vk::ImageAspectFlags::COLOR || surface.extent != layout.extent {
            return Err(hole::IMAGE_CONTENTS_UNPROVEN);
        }
        let base = layout.plane.base.checked_add(offset).ok_or(hole::IMAGE_CONTENTS_UNPROVEN)?;
        Ok(Region {
            resource: Resource::Image { id, surface, span: Span { base: surface.base, lo: 0, hi: 0, first: 0, count: 1 } },
            bytes: GuestRange { base, len }, rect: None, z: None, samples: None,
        })
    }

    fn held(&self, base: u64) -> Option<Surface> {
        self.active.surfaces.get(&base).and_then(|e| e.last)
    }

    fn what_if_sampler_count(&self) -> Option<usize> {
        Some(self.sampler_cache.sampler_states.len())
    }

    fn what_if_color_source(&self, spec: &TextureSpec) -> Option<Result<vk::Image, &'static str>> {
        let base = spec.t.base;
        let entry = self.active.surfaces.get(&base)?;
        let mips = (spec.base_level, spec.t.last_level);
        let layers = (spec.base_layer, spec.view_layers);
        Some(if entry.aspect != vk::ImageAspectFlags::COLOR || family_of(entry) != family_of_spec(spec)
            || entry.layers < spec.layers || entry.samples != 1 || entry.sparse.is_some() || !entry.device_value.is_empty()
        {
            Err("probe_held_image_copy_shape_unproved")
        } else if entry.stale || spec.dcc && self.dcc_meta_touched(spec)
            || self.refill_view_owed(base, mips, layers) || self.unproven_view(base, base, mips.0, mips.1, layers).is_some()
        {
            Err("probe_held_image_copy_contents_unproved")
        } else {
            Ok(entry.image)
        })
    }

    fn what_if_image_source(&self, arena: &dyn Arena, spec: &TextureSpec) -> Option<Result<super::issue::seam::ProbeImageSource, &'static str>> {
        use super::issue::seam::ProbeImageSource;
        let base = spec.t.base;
        let owner = self.canon(base);
        let entry = self.active.surfaces.get(&owner)?;
        let color = vk::ImageAspectFlags::COLOR;
        let layers = (spec.base_layer, spec.view_layers);
        let levels = (spec.base_level, spec.view_levels);
        Some((|| {
            if entry.sparse.is_some() || !entry.device_value.is_empty() || entry.stale
                || entry.samples != spec.samples || entry.volume
                || entry.width != spec.t.width || entry.height != spec.t.height
                || entry.levels < spec.levels || entry.layers < spec.layers
            {
                return Err("probe_held_image_copy_shape_unproved");
            }
            let aspect = if entry.aspect == color {
                if family_of(entry) != family_of_spec(spec) || entry.format != spec.format {
                    return Err("probe_held_image_copy_shape_unproved");
                }
                if spec.dcc && self.dcc_meta_touched(spec)
                    || self.refill_view_owed(base, (levels.0, levels.0 + levels.1 - 1), layers)
                    || self.unproven_view(base, base, levels.0, levels.0 + levels.1 - 1, layers).is_some()
                {
                    return Err("probe_held_image_copy_contents_unproved");
                }
                color
            } else {
                let which = if owner == base { DsPlane::Depth } else { DsPlane::Stencil };
                if which == DsPlane::Depth {
                    if !self.facts(owner).is_some_and(|facts| reads_depth_plane(&facts, spec)) {
                        return Err("probe_held_image_depth_plane_unproved");
                    }
                    self.check_sampled_depth(entry, spec)?;
                    if entry.depth_layout.is_some_and(|layout| layout.depth.is_some_and(|z| arena.gpu_written(z.range()))) {
                        return Err(name::IMAGE_PLANE_BUFFER_WRITE);
                    }
                } else {
                    entry.check_texture_plane(which, spec, false)?;
                    entry.check_stencil_read(arena, entry.image, levels, layers)?;
                }
                if self.contents.ledger.unproven_of(owner, base, levels.0, levels.0 + levels.1 - 1,
                    layers, entry.holes_for_plane(which, layers), entry.incomplete).is_some()
                {
                    return Err("probe_held_image_copy_contents_unproved");
                }
                if which == DsPlane::Depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::STENCIL }
            };
            Ok(ProbeImageSource { image: entry.image, format: entry.format, aspect, image_aspect: entry.aspect })
        })())
    }

    fn what_if_buffer_readable(&self, arena: &dyn Arena, range: GuestRange) -> bool {
        !self.guest_sync_state(arena, range).1
    }

    fn held_ranges(&self) -> Vec<(u64, u64)> {
        self.active.surfaces.values().flat_map(Entry::backing_ranges).collect()
    }

    fn set_live_retire(&mut self) {
        self.retirement.live_retire = true;
        self.refills.meta_writes.enable_dcc_probe();
    }

    fn set_live_flight(&mut self, flight: Arc<super::lockstat::Flight>) {
        self.retirement.flight = Some(flight);
    }

    fn live_cell_range(&self, surface: Surface, layer: u32) -> Option<GuestRange> {
        self.live_view_layer(surface, layer, (layer, 1))
    }

    fn live_view_layer(&self, surface: Surface, layer: u32, layers: (u32, u32)) -> Option<GuestRange> {
        let e = self.active.surfaces.get(&surface.base)?;
        let end = layers.0.checked_add(layers.1)?;
        if layers.0 > layer || layer >= end || end > e.layers { return None; }
        if !self.contents.ledger.track || D::SAVED_REPLAY || e.image != surface.image
            || e.levels != 1 || layer >= e.layers || e.samples != 1
            || (e.volume && (e.depth != surface.extent.depth || e.layers != 1 || e.levels != 1))
            || e.aspect != vk::ImageAspectFlags::COLOR || surface.image_aspect != e.aspect || surface.aspect != e.aspect
            || (surface.extent.width, surface.extent.height) != (e.width, e.height)
        { return None; }
        if e.layers > 1 {
            // The command must name this exact view. Being in the same
            // image, or in some larger view, does not establish a write.
            let key = ViewKey {
                ty: vk::ImageViewType::TYPE_2D_ARRAY.as_raw(), format: surface.format.as_raw(), aspect: e.aspect.as_raw(),
                comps: [0; 4], levels: (0, 1), layers, min_lod: 0, slices: (0, 0), purpose: Purpose::Storage,
            };
            if surface.view == vk::ImageView::null() || e.views.get(&key) != Some(&surface.view) { return None; }
        }
        if e.layers > 1 || e.volume || e.sparse.is_some() || e.dense.is_some() {
            let range = if e.compressed() {
                if !self.meta_plain_of(surface.base, e) { return None; }
                e.ordered_source_shape(surface.base, layer)?
            } else { e.ordered_source_layer(surface.base, layer)? };
            return self.ordered_bound_cell(e, surface.base, 0, layer, range).then_some(range);
        }
        let (base, end) = e.cell_span(0, 0)?;
        (base == surface.base && base < end).then(|| GuestRange { base, len: end - base })
    }

    fn live_cell_stamps(&self, surface: Surface, layer: u32, rect: CoverRect) -> Option<(GuestRange, u64, u64)> {
        self.live_view_stamps(surface, layer, (layer, 1), rect)
    }

    fn live_view_stamps(&self, surface: Surface, layer: u32, layers: (u32, u32), rect: CoverRect) -> Option<(GuestRange, u64, u64)> {
        let (w, h) = (surface.extent.width, surface.extent.height);
        if cover::clip(rect, (w, h)) != Some((0, 0, w, h)) { return None; }
        self.live_complete_stamps(surface, layer, layers)
    }

    fn live_dispatch_prior(&self, base: u64, image: vk::Image, layers: (u32, u32)) -> bool {
        if !self.retirement.live_retire || !self.contents.ledger.track || D::SAVED_REPLAY || layers.1 == 0 { return false; }
        let Some(end) = layers.0.checked_add(layers.1) else { return false };
        let Some(e) = self.active.surfaces.get(&base) else { return false };
        if end > e.layers || e.image != image || image == vk::Image::null() || e.levels != 1 || e.samples != 1
            || e.aspect != vk::ImageAspectFlags::COLOR || e.stale || e.incomplete || e.prior_shape_wrote
            || !e.pending.is_empty() || !e.carried.is_empty() || !e.deferred.is_empty()
            || (e.compressed() && !self.meta_plain_of(base, e))
        { return false; }
        let ledger = &self.contents.ledger;
        (layers.0..end).all(|layer| {
            let k = (base, 0, layer);
            ledger.recorded.contains(&k) && ledger.cover_full(&k)
                && !ledger.dropped.contains(&k) && !ledger.refused.contains(&k) && !ledger.pending_color_store(k)
                && self.writer_cell_proven(base, e, 0, layer)
        })
    }

    fn live_complete_stamps(&self, surface: Surface, layer: u32, layers: (u32, u32)) -> Option<(GuestRange, u64, u64)> {
        let r = self.live_view_layer(surface, layer, layers)?;
        let ledger = &self.contents.ledger;
        let key = (surface.base, 0, layer);
        if !ledger.recorded.contains(&key) || !ledger.cover_full(&key) || ledger.refused.contains(&key)
        { return None; }
        let stamp = *ledger.latest_layer.get(&(surface.base, layer))?;
        let (rows, more) = ledger.homes.trace_sample(r.base, r.base + r.len);
        let &[(lo, hi, ledger::homes::Home::Cell { base, level: 0, layer: owner }, home)] = rows.as_slice() else { return None };
        (!more && base == surface.base && owner == layer && (lo, hi) == (r.base, r.base + r.len)).then_some((r, stamp, home))
    }

    fn live_caller(&mut self, slot: usize) {
        // The staging the call before this one held is recorded: it waits for its queue's timeline now (`stagingretire`).
        self.stamp_staging();
        self.contents.ledger.slot = slot;
    }

    fn attach_sparse(&mut self, host: Option<sparse::host::SharedBinder>, lane: Arc<sparse::feed::SparseLane>, pending: Arc<sparse::host::PendingMaps>) {
        // A binder works on the process device: the store owns device objects from here on.
        if host.is_some() {
            self.device();
        }
        self.sparse.host = host;
        self.sparse.lane = Some(lane);
        self.sparse.pending = Some(pending);
    }

    fn map_work(&mut self, io: &mut Io<'_>) {
        // What the apply did is left for the live engine's line (`sparse::remap::take_map_applied`: the events and changes taken, the dense images
        // met, the images left not current). An error names the images it left not current: each one is refused by its own name and retired, so its
        // next bind takes it again, never a store-wide flag.
        if let Err(n) = self.apply_map_work(io) {
            let summary = sparse::remap::peek_map_applied();
            crate::warn!("native images: the game's map change was not applied to every image: {n}; {}", summary.text());
        }
    }

    fn preserve_sparse_depth(&mut self, io: &mut Io<'_>, change: &sparse::feed::ImageChange) -> bool {
        self.preserve_depth_remap(io, change)
    }

    fn abandon_sparse_depth(&mut self) {
        self.abandon_unsubmitted_depth_remaps();
    }

    fn apply_sparse_depth(&mut self, io: &mut Io<'_>, changes: &[sparse::feed::ImageChange]) {
        // The live feed delivers depth changes here without going through queued map work.
        self.invalidate_remapped_lends(&[], changes);
        if let Err(why) = self.sparse_remap(io, changes) {
            io.holes.hole(Hole::new(why, 0));
        }
    }

    fn set_live_life(&mut self, life: Arc<super::imagelife::ImageLife>) {
        self.retirement.life = Some(life);
    }

    fn track_writers(&mut self) {
        self.contents.ledger.track = true;
    }

    fn take_attempted(&mut self, slot: usize, attempted: &mut Vec<Span>, written: &mut Vec<Span>) {
        attempted.clear();
        written.clear();
        if let Some(list) = self.contents.ledger.fresh.get_mut(slot) {
            attempted.append(list);
        }
        if let Some(list) = self.contents.ledger.wrote.get_mut(slot) {
            written.append(list);
        }
    }

    fn reap(&mut self, gate: &dyn super::issue::seam::RetireGate) {
        self.forget_dispatch_fills();
        self.stamp_staging();
        self.depth_bindings.depth_moves.reap(gate, &self.active.placer);
        self.shadow_reap(gate);
        // Surfaces over memory an event rewrote (`streamnote`) are retired first; the gate frees them once every queue is done with them.
        self.fresh_flip();
        self.reap_evict(gate);
    }

    fn retire_ranges(&mut self, gone: &[(u64, u64)]) {
        self.forget_dispatch_fills();
        self.retire_gone(gone);
    }

    fn written_bases(&self) -> BTreeSet<u64> {
        self.contents.session_written.clone()
    }

    fn written_ranges(&self) -> RangeSet {
        self.contents.session_written_ranges.clone()
    }

    fn carry_note(&self) -> Option<String> {
        let (t, n) = (self.frame_census.touches, self.frame_census.touches_native);
        Some(format!("surfaces of earlier frames met: kept {} (native-made {}), kept named {} (native-made {}), replaced {} (native-made {})", t[0], n[0], t[1], n[1], t[2], n[2]))
    }

    fn begin_frame(&mut self, f: &FrameStart) {
        self.frame_census.touches = [0; 3];
        self.frame_census.touches_native = [0; 3];
        self.refills.refill.new_frame();
        self.carry_lends(f);
        self.refill_prune();
        // The uploads of the frame that ended completed with its final submit.
        self.release_staging();
        self.stand_begin_frame();
        self.begin_write_frame(f);
        self.contents.ledger.diagnostics.what_if(|v| {
            for (&base, entry) in &self.active.surfaces {
                v.replay_planes.register_carried(base, entry);
                Self::observe_saved_residency_layout(&self.sparse, base, entry, &mut v.replay_planes);
            }
            for (&base, parked) in &self.contents.parked {
                for entry in parked.iter().filter(|entry| !entry.shadowed) {
                    v.replay_planes.register_carried(base, &entry.e);
                    Self::observe_saved_residency_layout(&self.sparse, base, &entry.e, &mut v.replay_planes);
                }
            }
        });
        self.refills.fills.clear();
        self.refills.voided = RangeSet::default();
        self.frame_start_meta();
        self.frame_census.fill_lines.clear();
        self.frame_census.target_lines.clear();
        self.forget_dispatch_fills();
        self.guest_reads.syncs = [0; 3];
        self.guest_reads.readers.get_mut().clear();
        if D::CENSUS {
            self.frame_census.reset(&mut self.recorders.counts, &mut self.stand.predraw);
        }
        self.contents.frame_no += 1;
        // The frame that ended is finished (its final submit completed): the slots it was the last user of are free.
        if let Some(mut table) = super::bindless::existing() {
            table.frame_start(self.contents.frame_no);
        }
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    fn depth_compare_offer(format: vk::Format) -> bool {
        let c = ctx();
        let mut p3 = vk::FormatProperties3::default();
        let mut p2 = vk::FormatProperties2::default().push_next(&mut p3);
        unsafe { c.instance.get_physical_device_format_properties2(c.pdev, format, &mut p2) };
        p3.optimal_tiling_features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON)
    }
}




impl<D: ImageDiagnostics> Drop for NativeImages<D> {
    fn drop(&mut self) {
        // Rust Reference, "Destructors": a panic in a destructor that runs while the thread unwinds from another panic aborts the process
        // (exit code 0xc0000409 on Windows: the one failing test ends the whole test process and every other test's report with it).
        // Nothing here may reach the device then: `ctx()` panics without one, and a store made without a device holds handles no device
        // made. Vulkan, vkDestroyImage: the image "must be a valid VkImage handle". An unwinding thread leaves what the store holds, counted
        // in one line (the thread is ending, the process device lives on); the cost is one thread-state read per store drop.
        if std::thread::panicking() {
            let held = self.active.surfaces.len() + self.contents.parked.len() + self.retirement.graveyard.len() + self.retirement.doomed.len() + self.sparse.discarded.len();
            if held != 0 || self.transfers.scratch.is_some() {
                crate::warn!("native images: dropped while the thread unwinds from a panic: {held} images and the transfer scratch are left to the device");
            }
            return;
        }
        let owned = self.owned_device();
        self.stop_reaper();
        if D::SAVED_REPLAY && let Some(host) = &self.sparse.host
            && let Err(why) = host.lock().submit_pending()
        {
            crate::warn!("native images: replay sparse binds at teardown: {why}");
        }
        if self.transfers.scratch.is_none() && self.depth_bindings.depth_moves.is_empty() && self.depth_bindings.prt_scratch.is_empty() && self.shadows.is_empty() && self.sparse.discarded.is_empty() && self.active.surfaces.is_empty() && self.contents.parked.is_empty() && self.retirement.graveyard.is_empty() && self.retirement.doomed.is_empty() && self.depth_bindings.lent.is_empty() && self.sampler_cache.samplers.is_empty() && self.sampler_cache.sampler_states.is_empty() && self.transfers.staging.is_empty() && self.stand.side.is_empty() && self.active.placer.is_empty() {
            return;
        }
        // Device objects exist only in a store that made one (`device`): a store that holds entries and made none holds handles no device
        // made (a store of the pure tests), so there is nothing to destroy, whether or not the process has a device (another test's), and
        // `ctx()` would panic in a destructor.
        let Some(c) = owned else {
            crate::warn!("native images: dropped holding {} surfaces and no device object of its own: nothing to destroy", self.active.surfaces.len());
            return;
        };
        unsafe {
            c.wait_idle();
            self.depth_bindings.depth_moves.free(&self.active.placer);
            self.depth_bindings.prt_scratch.free(&self.active.placer);
            self.shadow_free_all(c);
            let mut sides: Vec<Entry> = self.stand.side.drain().map(|(_, sd)| sd.entry).collect();
            sides.extend(self.depth_bindings.lent.entries());
            for e in self.retirement.graveyard.drain(..).chain(self.retirement.doomed.drain(..).map(|d| d.0)).chain(self.contents.parked.drain().flat_map(|(_, v)| v.into_iter().map(|p| p.e))).chain(sides).chain(self.active.surfaces.drain().map(|(_, e)| e)) {
                for v in e.views.values() {
                    bindless::destroy_view(&c.device, *v);
                }
                // A sparse image's pages return to the pool now (the device is idle): no bind is queued.
                if let (Some(id), Some(host)) = (e.sparse, self.sparse.host.as_ref()) {
                    host.lock().forget(id, e.image);
                }
                bindless::destroy_owned_image(&c.device, e.image);
                // An image the placer placed gives its range back (its block is freed below); any other has memory of its own.
                if !self.active.placer.release_on(c, e.image) {
                    c.device.free_memory(e.memory, None);
                }
            }
            for (image, _) in self.sparse.discarded.drain(..) {
                bindless::destroy_owned_image(&c.device, image);
            }
            self.active.placer.free_idle_on(c);
            self.sampler_cache.samplers.clear();
            for (_, s) in self.sampler_cache.sampler_states.drain() {
                c.device.destroy_sampler(s, None);
            }
        }
        self.release_staging();
        let Some(slots) = self.transfers.scratch.take() else { return };
        for (buffer, memory, _) in (*slots).into_iter().flatten() {
            super::faultnames::forget(buffer);
            unsafe {
                c.device.destroy_buffer(buffer, None);
                c.device.free_memory(memory, None);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// N8 round 2 (G487): a flip's display address no engine image covers is presented from the game's memory
// ---------------------------------------------------------------------------------------------

/// The display of a flip with no written engine image. The PS5 scans out what display memory holds, and a CPU or the movie decoder may have
/// written those bytes; so when `display_source` finds nothing the picture is made from guest memory (G487: the bytes are the game's, the run
/// is counted unproven), by the flip's own size, pixel format word and tiling mode. Black stays only where the address is not mapped at all.
///
/// Two routes read the bytes. The store's own texture path (`bind_texture`: the upload from the arena and the detile, no new detiler) takes a
/// buffer a T# can describe: a base that is a multiple of 256 and, for a linear buffer, a row pitch that is a multiple of 256 bytes. Every other
/// value is read straight from guest memory at its exact byte address (`display_direct`, N8c): a buffer-to-image copy at the byte offset, with
/// the buffer's own row length (Vulkan `VkBufferImageCopy::bufferRowLength`) for a linear buffer, the store's CPU detile for a tiled one.
///
/// Each field of the registered buffer and what is done for every value it can hold:
/// * `address`: 0 and no showable size never reach here (`Flip::refusal`). A multiple of 256 below 2^48 is written into the descriptor's base
///   (word 0 and word 1 bits 7:0) and read by the store's texture path; any other value below 2^48 is read at its exact byte address by the
///   direct route (the descriptor cannot hold it: a T# holds the base shifted by 8, RDNA2 ISA Table 45); a value with bits above 47 names no
///   memory (x86-64 user addresses are 47-bit) and is `Unmapped`.
/// * `width`, `height`: 1 to `present::MAX_SIDE`; others refused `display_memory_size` (no image of that size can be made).
/// * `pitch` (pixels): below the width is the width (a pitch below the width describes no surface); a tiled buffer takes it as the width of the
///   surface it lays out (the blocks per row follow the pitch), a linear one as the row pitch: the descriptor's custom pitch when it is a
///   multiple of 256 bytes (Mesa `ac_set_mutable_tex_desc_fields`, addrlib `ApplyCustomizedPitchHeight`), else the direct route's
///   `bufferRowLength` (the T# cannot hold it, the buffer can).
/// * `tiling`: the SDK's two values, TILE (0) and LINEAR (1); any other value is refused `display_memory_tiling_unknown` (the SDK defines no
///   other). A TILE buffer is laid out in the swizzle mode of the colour target the game last rendered at its address (`note_display_sw`), else in
///   mode 27 (64 KiB R_X, `TILE_SW_MODE`): the SDK's TILE names no swizzle mode and the registered attribute holds none.
/// * `pixel_format`: by the word's size class (tag 0x80 8-bit, 0x81 10:10:10:2, 0xC0 16-bit float) for the twelve public words and every
///   unlisted word that has a class; another tag is refused `display_memory_word_size_class` (no texel size to read memory by). A B-first word
///   (pixel byte 0x00) reads as the red-first image shown through the red-blue swap (`livepresent::prepare_copy`, `prepare_staged`).
pub(super) mod display_memory {
    use super::*;
    use super::super::effects::FlipInfo;
    use super::super::livepresent::{self, Source, SrcAt};
    use super::super::offscreen::{self, DisplayLayout};

    /// Names of what this path refuses (counted `display_memory_refused`, logged once each).
    pub(in crate::gpu::native_frame) mod refusal {
        pub const TILING: &str = "display_memory_tiling_unknown";
        pub const WORD: &str = "display_memory_word_size_class";
        /// A descriptor was asked for a base it cannot hold (`display_tsharp`); the flip path reads such a base directly and never asks.
        pub const BASE: &str = "display_memory_base_unaligned";
        pub const SIZE: &str = "display_memory_size";
        /// The direct route met bytes the CPU may not read (a device write is pending over them) in a layout a device copy cannot carry (a tiled
        /// or repacked one: the detile kernels take descriptors at 256-aligned bases only).
        pub const GPU_WRITTEN: &str = "display_memory_direct_gpu_written";
        /// The device holds the bytes at an offset that is not a multiple of the texel size (Vulkan `vkCmdCopyBufferToImage`: `bufferOffset`).
        pub const DEVICE_OFFSET: &str = "display_memory_device_offset";
    }

    /// `SceVideoOutTilingMode`: TILE (the GPU's tiled layout) and LINEAR (public SDK constants).
    pub(in crate::gpu::native_frame) const TILING_TILE: u32 = 0;
    pub(in crate::gpu::native_frame) const TILING_LINEAR: u32 = 1;
    /// The swizzle mode of a TILE display buffer when the game rendered no colour target at its address: gfx10 SW_64KB_R_X. Best evidence
    /// (G391, named): the SDK's TILE and the registered attribute name no swizzle mode, the title's own textures and render targets in the saves
    /// use mode 27 (and 24), and AMD's display engine scans RDNA2 surfaces in the R_X modes. The first choice is the game's own render target
    /// (`display_sw_mode`).
    pub(in crate::gpu::native_frame) const TILE_SW_MODE: u32 = 27;
    /// T# formats of the three size classes (gfx10 IMG_FORMAT: 8_8_8_8_UNORM, 10_10_10_2_UNORM, 16_16_16_16_FLOAT; `format_table`), red first.
    const FORMAT_8: u32 = 56;
    const FORMAT_10: u32 = 50;
    const FORMAT_16F: u32 = 71;
    /// T# word 3: DST_SEL identity (X, Y, Z, W = 4, 5, 6, 7), TYPE 2D (9).
    const DST_SEL_IDENTITY: u32 = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    const TYPE_2D: u32 = 9;
    /// Named in the unproven counter's log line.
    const MEMORY_UNPROVEN: &str = "display_from_memory";
    const WINDOW_UNPROVEN: &str = "display_window";
    /// The most guest bytes the direct route reads for one flip: 1 GiB. The largest display there is, 8K in 16-bit float, is 265 MB; a bigger
    /// buffer is a host memory limit, not a layout (refused `display_memory_size`).
    const DIRECT_MAX_BYTES: u64 = 1 << 30;
    /// The pieces a partly mapped buffer is read in once the whole read found a gap: one page, the granularity memory is mapped in.
    const PIECE: usize = 4 << 10;
    /// The colour targets whose swizzle mode is remembered (`remember_sw`); the map is cleared when it is full.
    pub(in crate::gpu::native_frame) const SW_MEMORY_CAP: usize = 1024;

    /// A flip's display buffer as the game registered it (`sceVideoOutRegisterBuffers2`: the buffer's attribute and address).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::gpu::native_frame) struct DisplayBuffer {
        pub address: u64,
        pub width: u32,
        pub height: u32,
        /// Pixels per row.
        pub pitch: u32,
        pub pixel_format: u64,
        pub tiling: u32,
    }

    impl DisplayBuffer {
        pub(in crate::gpu::native_frame) fn of(info: &FlipInfo, tiling: u32) -> DisplayBuffer {
            DisplayBuffer { address: info.address, width: info.width, height: info.height, pitch: info.pitch, pixel_format: info.pixel_format, tiling }
        }

        /// The flip's buffer with the tiling mode its registration set (`registered_tiling`; TILE where the registry names none).
        pub(in crate::gpu::native_frame) fn registered(info: &FlipInfo) -> DisplayBuffer {
            Self::of(info, registered_tiling(info.address).unwrap_or(TILING_TILE))
        }
    }

    /// The tiling mode of the attribute the buffer at `address` was registered with: one lock of the video-out port per slot, only for a flip no
    /// engine image covers.
    pub(in crate::gpu::native_frame) fn registered_tiling(address: u64) -> Option<u32> {
        (0..16).find_map(|i| crate::hle::libs::videoout::display_buffer(i).and_then(|(b, a)| (b.addr == address).then_some(a.tiling)))
    }

    /// A buffer the flip's batch copies into the ring image (`PresentOps::copy_buffer`): the direct route's answer.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::gpu::native_frame) struct Staged {
        /// A host buffer the store holds until the batch is done, or the arena's own device buffer.
        pub buffer: vk::Buffer,
        /// Byte offset of the first texel in `buffer`: a multiple of the texel size.
        pub offset: u64,
        /// The ring image's format: the texel's own Vulkan format (the store's format table).
        pub format: vk::Format,
        /// The picture's size (the flip's rectangle).
        pub width: u32,
        pub height: u32,
        /// `bufferRowLength` in texels: the distance between two rows of `buffer`.
        pub row_length: u32,
    }

    /// What the store's texture path makes of a flip with no image.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::gpu::native_frame) enum Picked {
        /// A surface to copy from `at`: an image made from memory (`Source::Memory`), or one of another base that holds the address (`Window`),
        /// or the display's own surface (`Game`, what `display_source` answers).
        Surface { surface: Surface, at: SrcAt, from: Source },
        /// The bytes at the display address, read from guest memory by the direct route (`display_direct`): a buffer the present copies into its
        /// ring image (`Presenter::prepare_staged`). Counted `display_from_memory` and `display_direct`.
        Staged(Staged),
        /// The address is not mapped at all: nothing to read; the present shows black (`display_unmapped`).
        Unmapped,
        /// The store makes no memory picture here (strict mode keeps `display_source`'s answer): the caller does what it did before.
        NoImage,
    }

    /// The texels of a word's size class: the T# format and the texel size, and whether the word names blue first.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Texels {
        pub format: u32,
        pub bytes: u32,
        pub b_first: bool,
    }

    /// The size class of a registered pixel format word. Every value: the twelve public words by their layout, an unlisted word by its tag,
    /// another tag refused by name.
    pub(super) fn texels_of(word: u64) -> Result<Texels, &'static str> {
        let tag = (word >> 56) as u8;
        let (format, bytes) = match offscreen::decode(word).layout {
            Some(DisplayLayout::Rgba8 | DisplayLayout::Bgra8) => (FORMAT_8, 4),
            Some(DisplayLayout::A2B10G10R10 | DisplayLayout::A2R10G10B10) => (FORMAT_10, 4),
            Some(DisplayLayout::Rgba16F) => (FORMAT_16F, 8),
            None => match tag {
                0x80 => (FORMAT_8, 4),
                0x81 => (FORMAT_10, 4),
                0xC0 => (FORMAT_16F, 8),
                _ => return Err(refusal::WORD),
            },
        };
        Ok(Texels { format, bytes, b_first: (word >> 24) as u8 == 0x00 })
    }

    /// The row pitch of the surface in pixels: the registered pitch, never below the width.
    fn pitch_of(b: &DisplayBuffer) -> u32 {
        b.pitch.max(b.width)
    }

    /// The surface description of a buffer (what `buffer_bytes` sizes) laid out in the tiled swizzle mode `sw_mode` (a linear buffer has none).
    pub(super) fn desc_of_sw(b: &DisplayBuffer, t: Texels, sw_mode: u32) -> Result<SurfaceDesc, &'static str> {
        let linear = match b.tiling {
            TILING_TILE => false,
            TILING_LINEAR => true,
            _ => return Err(refusal::TILING),
        };
        let side = 1..=super::super::present::MAX_SIDE;
        let pitch = pitch_of(b);
        if !side.contains(&b.width) || !side.contains(&b.height) || !side.contains(&pitch) {
            return Err(refusal::SIZE);
        }
        Ok(SurfaceDesc {
            sw_mode: if linear { 0 } else { sw_mode },
            format: t.format as u16,
            width: if linear { b.width } else { pitch },
            height: b.height,
            levels: 1,
            slices: 1,
            linear_pitch: linear.then_some(pitch),
        })
    }

    /// [`desc_of_sw`] in the default tiled mode.
    #[cfg(test)]
    fn desc_of(b: &DisplayBuffer, t: Texels) -> Result<SurfaceDesc, &'static str> {
        desc_of_sw(b, t, TILE_SW_MODE)
    }

    /// The guest bytes the buffer covers by its own layout (the extent of one slice), or why its layout refuses.
    #[cfg(test)]
    pub(super) fn buffer_bytes(b: &DisplayBuffer, t: Texels) -> Result<u64, &'static str> {
        extent_bytes(&desc_of(b, t)?)
    }

    /// The 2D T# of the buffer in swizzle mode `sw_mode`: the descriptor the store's texture path takes, built from the registered attributes (the
    /// store's own idiom for a surface it describes itself: it builds twin descriptors the same way). Linear buffers carry the row pitch (DEPTH
    /// and PITCH_MSB, RDNA2 ISA Table 45; `linearpitch.rs`), tiled ones the pitch as their width. A base that is not a multiple of 256 is refused
    /// here (`display_memory_base_unaligned`): the T# cannot hold it, and `route_of` sends such a buffer to the direct route instead.
    pub(super) fn display_tsharp_sw(b: &DisplayBuffer, t: Texels, sw_mode: u32) -> Result<[u32; 8], &'static str> {
        let d = desc_of_sw(b, t, sw_mode)?;
        if b.address & 0xFF != 0 || b.address >> 48 != 0 {
            return Err(refusal::BASE);
        }
        let linear = d.linear_pitch.is_some();
        let w = d.width - 1;
        let w0 = (b.address >> 8) as u32;
        let w1 = ((b.address >> 40) & 0xFF) as u32 | (t.format << 20) | ((w & 3) << 30);
        // Word 2 bit 31 is the resource level (RDNA2 ISA Table 45: "Set to 1").
        let w2 = (w >> 2) | ((d.height - 1) << 14) | (1 << 31);
        let w3 = DST_SEL_IDENTITY | (d.sw_mode << 20) | (TYPE_2D << 28);
        let w4 = d.linear_pitch.map_or(0, |p| ((p - 1) & 0x1FFF) | ((((p - 1) >> 13) & 1) << 13));
        debug_assert_eq!(linear, d.sw_mode == 0);
        Ok([w0, w1, w2, w3, w4, 0, 0, 0])
    }

    /// [`display_tsharp_sw`] in the default tiled mode.
    #[cfg(test)]
    pub(super) fn display_tsharp(b: &DisplayBuffer, t: Texels) -> Result<[u32; 8], &'static str> {
        display_tsharp_sw(b, t, TILE_SW_MODE)
    }

    /// How a buffer is read.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Route {
        /// The store's texture path, with this descriptor (a base that is a multiple of 256, and for a linear buffer a pitch that is a multiple of
        /// 256 bytes: the only values the descriptor holds).
        Store([u32; 8]),
        /// Straight from guest memory at the exact byte address (`display_direct`).
        Direct,
    }

    /// The route of a buffer (pure): refusals of the tiling and the size are the same on both routes, as is the layout (`desc_of_sw`). Every
    /// base and every row pitch has a route.
    pub(super) fn route_of(b: &DisplayBuffer, t: Texels, sw_mode: u32) -> Result<Route, &'static str> {
        let d = desc_of_sw(b, t, sw_mode)?;
        let base_holds = b.address & 0xFF == 0 && b.address >> 48 == 0;
        let pitch_holds = d.linear_pitch.is_none_or(|p| (u64::from(p) * u64::from(t.bytes)) % 256 == 0);
        if base_holds && pitch_holds {
            Ok(Route::Store(display_tsharp_sw(b, t, sw_mode)?))
        } else {
            Ok(Route::Direct)
        }
    }

    /// What the direct route reads and how it reaches the ring image (pure, from the layout).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct DirectPlan {
        /// A linear layout the buffer-to-image copy takes as the guest holds it (rows `row_texels` apart): no CPU pass over the bytes. Else the
        /// bytes are detiled (or repacked) on the CPU into tight rows of `row_texels`.
        pub raw: bool,
        /// The guest bytes read at the exact address.
        pub len: u64,
        /// `bufferRowLength`.
        pub row_texels: u32,
    }

    pub(super) fn direct_plan(b: &DisplayBuffer, t: Texels, layout: &NativeLayout) -> Result<DirectPlan, &'static str> {
        let m = layout.mips.first().ok_or(refusal::SIZE)?;
        let raw = layout.linear && !layout.repack;
        let (len, row_texels) = if raw {
            // The last row needs its width only: `(rows - 1)` pitches and one row of texels.
            let pitch = u64::from(pitch_of(b));
            ((u64::from(b.height.saturating_sub(1)) * pitch + u64::from(b.width)) * u64::from(t.bytes), pitch as u32)
        } else {
            (layout.slice_size, m.width)
        };
        if len == 0 || len > DIRECT_MAX_BYTES {
            return Err(refusal::SIZE);
        }
        Ok(DirectPlan { raw, len, row_texels })
    }

    /// The guest bytes of `r` as the CPU sees a texture (`Arena::read_texture`). A buffer part of which is outside every block of memory is read
    /// in pieces and the pieces nothing is mapped under read as zero (nothing is there; the caller has already answered `Unmapped` where the
    /// whole buffer is unmapped). Err: a refusal that is not a gap (a device write is pending over the bytes).
    pub(super) fn read_display_bytes(arena: &dyn Arena, r: GuestRange) -> Result<Vec<u8>, &'static str> {
        let n = usize::try_from(r.len).map_err(|_| refusal::SIZE)?;
        let mut out = vec![0u8; n];
        match arena.read_texture(r, &mut out) {
            Ok(()) => return Ok(out),
            Err(e) if e == hole::ARENA_GAP => {}
            Err(e) => return Err(e),
        }
        out.fill(0);
        for (i, piece) in out.chunks_mut(PIECE).enumerate() {
            let at = GuestRange { base: r.base + (i * PIECE) as u64, len: piece.len() as u64 };
            match arena.read_texture(at, piece) {
                Ok(()) => {}
                Err(e) if e == hole::ARENA_GAP => piece.fill(0),
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    /// Whether nothing at the buffer's first byte, and (when its size is known) its last byte, is mapped: `hole::ARENA_GAP` is the arena's
    /// name for memory outside every block. A buffer mapped at either end is read (the store names its own gaps).
    fn unmapped(arena: &dyn Arena, address: u64, bytes: Option<u64>) -> bool {
        let gap = |at: u64| matches!(arena.read(GuestRange { base: at, len: 1 }, &mut [0u8; 1]), Err(e) if e == hole::ARENA_GAP);
        gap(address) && bytes.map_or(true, |n| n == 0 || gap(address.saturating_add(n - 1)))
    }

    /// Remembers the swizzle mode `sw` of the colour target bound at `base` (pure; the map is cleared when full).
    pub(super) fn remember_sw(map: &mut HashMap<u64, u32>, base: u64, sw: u32) {
        if map.get(&base) == Some(&sw) {
            return;
        }
        if map.len() >= SW_MEMORY_CAP {
            map.clear();
        }
        map.insert(base, sw);
    }

    /// Logs (the first few times) which source named the swizzle mode of a tiled display buffer.
    fn note_display_sw_source(address: u64, sw: u32, from_target: bool) {
        static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
            let why = if from_target {
                "the swizzle mode of the colour target the game last rendered at that address"
            } else {
                "no colour target of the game was rendered at that address, the registered attribute names no swizzle mode: the default 64 KiB R_X"
            };
            crate::info!("live present: display address {address:#x} read from memory in swizzle mode {sw}: {why}");
        }
    }

    /// Where in an image's own layout (level 0) guest byte offset `off` is, when it is the start of a texel the layout can name: the first
    /// texel of array layer `off / slice_size`, or inside a layer the texel that starts a row of a linear layout, or that starts a tile block of
    /// a tiled one (checked against the layout's own offset function, so a block whose first texel is not at the block's first byte is not
    /// taken). None where the offset is not such a start (the memory route reads it instead). Pure.
    pub(super) fn window_origin(layout: &NativeLayout, off: u64, layers: u32) -> Option<SrcAt> {
        if layout.thick.is_some() || layout.msaa.is_some() {
            return None;
        }
        let slice = layout.slice_size;
        if slice == 0 {
            return None;
        }
        let layer = u32::try_from(off / slice).ok().filter(|&l| l < layers.max(1))?;
        let rem = off % slice;
        if rem == 0 {
            return Some(SrcAt { layer, ..SrcAt::default() });
        }
        let m = layout.mips.first()?;
        if m.tail.is_some() {
            return None;
        }
        let (x, y) = if layout.linear {
            let elem = 1u64 << layout.elem_log2;
            let row = u64::from(m.pitch) * elem;
            if row == 0 || rem % elem != 0 {
                return None;
            }
            (u32::try_from((rem % row) / elem).ok()?, u32::try_from(rem / row).ok()?)
        } else {
            let block = 1u64 << layout.block_log2;
            if rem % block != 0 || layout.block_w == 0 || layout.block_h == 0 {
                return None;
            }
            let n = rem >> layout.block_log2;
            let per_row = u64::from((m.pitch / layout.block_w).max(1));
            (u32::try_from((n % per_row) * u64::from(layout.block_w)).ok()?, u32::try_from((n / per_row) * u64::from(layout.block_h)).ok()?)
        };
        if x >= m.pitch || y >= m.padded_height || x >= m.texel_w || y >= m.texel_h {
            return None;
        }
        (layout.offset(0, layer, x, y) == off).then_some(SrcAt { x, y, z: 0, layer })
    }

    impl<D: ImageDiagnostics> NativeImages<D> {
        /// A draw bound `surface` as a colour target: its swizzle mode is what a display buffer at the same address is laid out in (the game's own
        /// render target is the display's source, the way a PC engine's swapchain image is its last render target). Two hash lookups per bind;
        /// nothing for a depth image, a multisampled one or a volume.
        pub(super) fn note_display_sw(&mut self, surface: &Surface) {
            let base = self.canon(surface.base);
            let Some(e) = self.active.surfaces.get(&base) else { return };
            if e.aspect != vk::ImageAspectFlags::COLOR || e.samples != 1 || e.volume {
                return;
            }
            let sw = e.sw_mode;
            remember_sw(&mut self.display_sw, base, sw);
        }

        /// The swizzle mode a TILE display buffer at `address` is laid out in, and whether the game's own render target named it. First choice: the
        /// colour target the game last rendered at that address (a mode this engine lays out as a tiled 2D surface). Else the default
        /// (`TILE_SW_MODE`): the SDK's TILE and the registered attribute (`videoout` `BufferAttr`) name no swizzle mode.
        pub(super) fn display_sw_mode(&self, address: u64) -> (u32, bool) {
            let target = self.display_sw.get(&address).copied().filter(|&sw| sw != 0 && detile::has_layout(sw));
            (target.unwrap_or(TILE_SW_MODE), target.is_some())
        }

        /// An image of another base that holds the display address inside it, and where its picture starts (`window_origin`): the nearest base
        /// below the address, a held single-sample colour image of its own layout. None when no image holds the address at a texel start.
        fn display_window(&self, address: u64) -> Option<(Surface, SrcAt)> {
            let mut best: Option<(u64, Surface, SrcAt)> = None;
            for (&base, e) in self.active.surfaces.iter() {
                let Some((_, len)) = e.range else { continue };
                if base >= address || address - base >= len || best.as_ref().is_some_and(|b| b.0 > base) {
                    continue;
                }
                if e.aspect != vk::ImageAspectFlags::COLOR || e.samples != 1 || e.volume || e.image == vk::Image::null() {
                    continue;
                }
                let (Some(last), Ok(layout)) = (e.last, e.layout.as_ref()) else { continue };
                let Some(at) = window_origin(layout, address - base, e.layers) else { continue };
                let surface = Surface { base, image: e.image, view: last.view, format: e.format, extent: vk::Extent3D { width: e.width, height: e.height, depth: 1 }, aspect: vk::ImageAspectFlags::COLOR, image_aspect: e.aspect };
                best = Some((base, surface, at));
            }
            best.map(|(_, surface, at)| (surface, at))
        }

        /// The picture of a flip, chosen in this order. (1) The display's own surface (`display_source`: a command wrote it, or the store held it
        /// under carry), as before. (2) Under carry only (G487: the proof is missing, not the memory), an image of another base that holds the
        /// address at a texel start, read from there by its own pitch and layout (`Source::Window`, counted unproven). (3) The game's memory at the
        /// address: through the store's texture path from the flip's own size, pixel word and tiling (`Source::Memory`, counted unproven) where a
        /// descriptor holds the buffer (`route_of`), else read at its exact byte address (`display_direct`: `Picked::Staged`). Memory not mapped at
        /// all answers `Unmapped` (black). A word, tiling or size the path cannot describe is refused by name (`refusal`) and counted
        /// `display_memory_refused`; so is a refusal of the store's own texture path.
        /// Strict mode answers `NoImage` where `display_source` finds none, as before. Cost: the same as `display_source` when an image covers
        /// the address; otherwise one pass over the surfaces and one texture bind (or one read of the buffer and one host copy), on a flip with
        /// no image only.
        pub(in crate::gpu::native_frame) fn display_pick(&mut self, io: &mut Io<'_>, b: &DisplayBuffer) -> Result<Picked, &'static str> {
            if let Some(surface) = self.display_source(b.address)? {
                return Ok(Picked::Surface { surface, at: SrcAt::default(), from: Source::Game });
            }
            if !(self.stand.carry && !self.stand.on) {
                return Ok(Picked::NoImage);
            }
            if let Some((surface, at)) = self.display_window(b.address) {
                note_present_display_unproven(b.address, WINDOW_UNPROVEN);
                return Ok(Picked::Surface { surface, at, from: Source::Window });
            }
            let refused = |why: &'static str| {
                livepresent::note_memory_refused(why);
                why
            };
            let texels = texels_of(b.pixel_format).map_err(refused)?;
            let (sw, from_target) = self.display_sw_mode(b.address);
            let route = route_of(b, texels, sw).map_err(refused)?;
            // No user address has bits above 47: nothing is mapped there.
            if b.address >> 48 != 0 {
                return Ok(Picked::Unmapped);
            }
            let desc = desc_of_sw(b, texels, sw).map_err(refused)?;
            if unmapped(io.arena, b.address, extent_bytes(&desc).ok()) {
                return Ok(Picked::Unmapped);
            }
            if b.tiling == TILING_TILE {
                note_display_sw_source(b.address, sw, from_target);
            }
            note_present_display_unproven(b.address, MEMORY_UNPROVEN);
            match route {
                Route::Store(words) => {
                    let made = self.bind_texture(io, &words, false, ImageUses::default());
                    self.refills.refill.armed_volume = None;
                    let surface = made.map_err(refused)?;
                    Ok(Picked::Surface { surface, at: SrcAt::default(), from: Source::Memory })
                }
                Route::Direct => self.display_direct(io, b, texels, &desc).map_err(refused),
            }
        }

        /// The direct route (N8c): the buffer's bytes read at their exact byte address and handed to the present as a buffer. A buffer-to-image
        /// copy at the byte offset: a base the descriptor cannot hold is no problem for a copy, and a linear buffer's own row pitch is Vulkan's
        /// `bufferRowLength`. Linear rows are copied as the guest holds them (a device write over them is copied on the device, from the arena's
        /// own buffer); a tiled buffer is detiled by the store's CPU detile (`upload::detile_slice`, the same code its texture upload uses) into
        /// tight rows first. The staging buffer is held by the store until the batch that copies from it is done (`hold`). Cost per flip: one read of
        /// the buffer, one host buffer, one copy (and the detile for a tiled buffer); the picture is read again at every flip (the game may change
        /// the bytes between flips, as the display engine would see).
        fn display_direct(&mut self, io: &mut Io<'_>, b: &DisplayBuffer, t: Texels, desc: &SurfaceDesc) -> Result<Picked, &'static str> {
            let format = vkformat::resolve(t.format as u16)?.format;
            let layout = NativeLayout::for_game(desc).map_err(|r| r.name())?;
            let plan = direct_plan(b, t, &layout)?;
            let range = GuestRange { base: b.address, len: plan.len };
            let texel = u64::from(t.bytes);
            // The batch the copy goes in is opened before the staging is held (the store ties it to the queue's open batch, `stamp_staging`).
            if io.rec.cmd() == vk::CommandBuffer::null() {
                return Err(livepresent::name::PRESENT_NO_COMMAND_BUFFER);
            }
            let (buffer, offset) = match read_display_bytes(io.arena, range) {
                Ok(bytes) => {
                    let data = if plan.raw {
                        bytes
                    } else {
                        let (mut staging, mut regions) = (Vec::new(), Vec::new());
                        upload::detile_slice(&layout, &bytes, 0, &mut staging, &mut regions);
                        staging
                    };
                    let c = self.device();
                    let (buffer, memory, ptr) = c.host_buffer(data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|_| name::IMAGE_UPLOAD)?;
                    // SAFETY: `ptr` is the start of a mapped host-visible buffer of `data.len()` bytes made just above.
                    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len()) };
                    self.hold(memstat::Kind::Upload, buffer, memory, data.len() as u64);
                    (buffer, 0)
                }
                // A device write is pending over the bytes: the CPU may not read them. A linear buffer is copied from the arena's own device
                // buffer (`vkCmdCopyBufferToImage`, source offset = the guest address's place in it).
                Err(_) if plan.raw => {
                    let at = io.arena.locate(range)?;
                    if at.offset % texel != 0 {
                        return Err(refusal::DEVICE_OFFSET);
                    }
                    io.rec.buffer_use(at, Use::TransferSrc);
                    (at.buffer, at.offset)
                }
                Err(_) => return Err(refusal::GPU_WRITTEN),
            };
            Ok(Picked::Staged(Staged { buffer, offset, format, width: b.width, height: b.height, row_length: plan.row_texels }))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const RGBA8: u64 = 0x8000_0000_2200_0000;
        const BGRA8: u64 = 0x8000_0000_0000_0000;
        const A2B10: u64 = 0x8100_0000_2200_0000;
        const HDR: u64 = 0x8100_0704_2200_0000;
        const F16: u64 = 0xC001_0006_2200_0000;
        const F16_B: u64 = 0xC001_0006_0000_0000;

        fn buf(w: u32, h: u32, pitch: u32, word: u64, tiling: u32) -> DisplayBuffer {
            DisplayBuffer { address: 0x10_c125_0000, width: w, height: h, pitch, pixel_format: word, tiling }
        }

        /// Every pixel word: its size class, texel size and blue-first flag. The twelve public words, unlisted words by tag, other tags refused.
        #[test]
        fn display_memory_a_word_gives_its_size_class_and_b_first_and_an_unknown_tag_is_refused_by_name() {
            let t = |w| texels_of(w);
            assert_eq!(t(RGBA8), Ok(Texels { format: FORMAT_8, bytes: 4, b_first: false }));
            assert_eq!(t(BGRA8), Ok(Texels { format: FORMAT_8, bytes: 4, b_first: true }));
            assert_eq!(t(A2B10), Ok(Texels { format: FORMAT_10, bytes: 4, b_first: false }));
            assert_eq!(t(0x8100_0000_0000_0000), Ok(Texels { format: FORMAT_10, bytes: 4, b_first: true }));
            assert_eq!(t(HDR), Ok(Texels { format: FORMAT_10, bytes: 4, b_first: false }));
            assert_eq!(t(0x8100_0704_0000_0000), Ok(Texels { format: FORMAT_10, bytes: 4, b_first: true }));
            assert_eq!(t(F16), Ok(Texels { format: FORMAT_16F, bytes: 8, b_first: false }));
            assert_eq!(t(F16_B), Ok(Texels { format: FORMAT_16F, bytes: 8, b_first: true }));
            assert_eq!(t(0xC001_0707_2200_0000), Ok(Texels { format: FORMAT_16F, bytes: 8, b_first: false }));
            assert_eq!(t(0x8100_0006_2200_0000), Ok(Texels { format: FORMAT_10, bytes: 4, b_first: false }));
            assert_eq!(t(0x8000_0000_0000_0000 | 0x2200_0000), t(RGBA8));
            // Unlisted words take their class from the tag (the engine draws them by their image's own format and counts them).
            assert_eq!(t(0x8000_0000_2300_0000).map(|x| x.format), Ok(FORMAT_8));
            assert_eq!(t(0x8101_0000_2200_0000).map(|x| x.format), Ok(FORMAT_10));
            assert_eq!(t(0xC000_0000_2200_0000).map(|x| x.format), Ok(FORMAT_16F));
            // A tag with no size class, and the empty word, are refused by name.
            for word in [0u64, u64::MAX, 0x4800_0006_2200_0000, 0x8200_0000_2200_0000, 0x7F00_0000_0000_0000] {
                assert_eq!(t(word), Err(refusal::WORD), "{word:#018x}");
            }
        }

        /// The descriptor of a tiled and of a linear buffer, read back by the store's own decode (`texture_spec`): base, size, format, swizzle mode,
        /// pitch, and the layout's bytes are the ones `buffer_bytes` says.
        #[test]
        fn display_memory_the_descriptor_decodes_to_the_registered_size_format_tiling_and_pitch() {
            let t8 = texels_of(RGBA8).unwrap();
            let tiled = display_tsharp(&buf(1920, 1080, 1920, RGBA8, TILING_TILE), t8).unwrap();
            let spec = texture_spec(&tiled).unwrap();
            assert_eq!((spec.t.base, spec.t.width, spec.t.height, spec.t.sw_mode, spec.t.ty), (0x10_c125_0000, 1920, 1080, TILE_SW_MODE, 9));
            assert_eq!(spec.format, vk::Format::R8G8B8A8_UNORM);
            assert_eq!(spec.layout.as_ref().unwrap().slice_size, buffer_bytes(&buf(1920, 1080, 1920, RGBA8, TILING_TILE), t8).unwrap());
            // A pitch wider than the width: a tiled surface lays out its blocks by the pitch, shown as the width-by-height corner of it.
            let wide = buf(1900, 1080, 1920, RGBA8, TILING_TILE);
            assert_eq!(texture_spec(&display_tsharp(&wide, t8).unwrap()).unwrap().t.width, 1920);
            assert_eq!(buffer_bytes(&wide, t8), buffer_bytes(&buf(1920, 1080, 1920, RGBA8, TILING_TILE), t8));
            // A pitch below the width is the width.
            assert_eq!(display_tsharp(&buf(1920, 1080, 100, RGBA8, TILING_TILE), t8), display_tsharp(&buf(1920, 1080, 1920, RGBA8, TILING_TILE), t8));
            // Linear: swizzle mode 0 and the row pitch in the descriptor (a multiple of 256 bytes: 1920 * 4 = 30 * 256).
            let linear = display_tsharp(&buf(1920, 1080, 1920, RGBA8, TILING_LINEAR), t8).unwrap();
            let spec = texture_spec(&linear).unwrap();
            assert_eq!((spec.t.sw_mode, spec.t.width, spec.t.height), (0, 1920, 1080));
            assert_eq!(spec.layout.as_ref().unwrap().mips[0].pitch, 1920);
            assert_eq!(spec.layout.as_ref().unwrap().slice_size, 1920 * 1080 * 4);
            let padded = display_tsharp(&buf(1920, 1080, 2048, RGBA8, TILING_LINEAR), t8).unwrap();
            assert_eq!(texture_spec(&padded).unwrap().layout.as_ref().unwrap().mips[0].pitch, 2048);
            // The other size classes: 10-bit and 16-bit float, tiled; the swizzle is the buffer's, whatever the class.
            let spec = texture_spec(&display_tsharp(&buf(3840, 2160, 3840, F16, TILING_TILE), texels_of(F16).unwrap()).unwrap()).unwrap();
            assert_eq!((spec.format, spec.t.width, spec.t.height), (vk::Format::R16G16B16A16_SFLOAT, 3840, 2160));
            let spec = texture_spec(&display_tsharp(&buf(1280, 720, 1280, A2B10, TILING_TILE), texels_of(A2B10).unwrap()).unwrap()).unwrap();
            assert_eq!((spec.t.width, spec.t.height, spec.t.sw_mode), (1280, 720, TILE_SW_MODE));
            // A B-first word reads as the red-first image (the swap is the output pass's): the descriptor does not differ.
            assert_eq!(display_tsharp(&buf(64, 64, 64, BGRA8, TILING_TILE), texels_of(BGRA8).unwrap()), display_tsharp(&buf(64, 64, 64, RGBA8, TILING_TILE), t8));
        }

        /// A value the path cannot describe is refused by name, never guessed: tiling modes the SDK does not define, sizes, an unaligned base.
        #[test]
        fn display_memory_values_no_descriptor_holds_are_refused_by_name() {
            let t8 = texels_of(RGBA8).unwrap();
            for tiling in [2u32, 3, 7, u32::MAX] {
                assert_eq!(display_tsharp(&buf(64, 64, 64, RGBA8, tiling), t8), Err(refusal::TILING), "tiling {tiling}");
                assert_eq!(buffer_bytes(&buf(64, 64, 64, RGBA8, tiling), t8), Err(refusal::TILING));
            }
            let side = super::super::super::present::MAX_SIDE;
            for (w, h, pitch) in [(0, 64, 64), (64, 0, 64), (side + 1, 64, side + 1), (64, side + 1, 64), (64, 64, side + 1)] {
                assert_eq!(display_tsharp(&buf(w, h, pitch, RGBA8, TILING_TILE), t8), Err(refusal::SIZE), "{w}x{h} pitch {pitch}");
            }
            let mut b = buf(64, 64, 64, RGBA8, TILING_TILE);
            for address in [0x10_c125_0004u64, 0x10_c125_0080, 1, 1 << 48] {
                b.address = address;
                assert_eq!(display_tsharp(&b, t8), Err(refusal::BASE), "{address:#x}");
            }
            b.address = 1 << 40;
            assert!(display_tsharp(&b, t8).is_ok(), "bits 47:40 go to word 1");
            assert_eq!(Tsharp::decode(&display_tsharp(&b, t8).unwrap()).base, 1 << 40);
            // The largest side is a surface: the descriptor holds it (14 bits of height, 12 + 2 of width).
            let t = display_tsharp(&buf(side, side, side, RGBA8, TILING_TILE), t8).unwrap();
            assert_eq!((Tsharp::decode(&t).width, Tsharp::decode(&t).height), (side, side));
        }

        /// Memory that is nowhere (the arena's gap at both ends) is unmapped; mapped at either end is read.
        #[test]
        fn display_memory_an_address_with_nothing_mapped_at_its_first_and_last_byte_is_unmapped() {
            use crate::gpu::native_frame::issue::seam::fakes::OneRun;
            let arena = OneRun { base: 0x1000, bytes: vec![0; 0x100], save_holes: vec![] };
            assert!(unmapped(&arena, 0x9000, Some(0x100)), "both ends outside");
            assert!(unmapped(&arena, 0x9000, None), "size unknown: the first byte decides");
            assert!(!unmapped(&arena, 0x1000, Some(0x100)));
            assert!(!unmapped(&arena, 0x1000, Some(0x4000)), "mapped at the first byte");
            assert!(!unmapped(&arena, 0x0F00, Some(0x200)), "mapped at the last byte only");
            assert!(unmapped(&arena, 0x9000, Some(0)), "an empty extent has no last byte");
        }

        const LINEAR_ODD_NOTE: &str = "texture_linear_pitch_unaligned";

        /// Every buffer has a route: the store's texture path where a descriptor holds it (a base that is a multiple of 256 and, for a linear buffer,
        /// a pitch that is a multiple of 256 bytes), the direct read of the exact byte address for every other base and pitch. The two refusals both
        /// routes share (the tiling, the size) stay on both. The store still refuses the unaligned pitch for any other texture (nothing changed there).
        #[test]
        fn display_memory_the_route_is_the_store_where_a_descriptor_holds_the_buffer_and_the_direct_read_for_every_other_base_and_pitch() {
            let t8 = texels_of(RGBA8).unwrap();
            let t16 = texels_of(F16).unwrap();
            let is_store = |b: &DisplayBuffer, t| matches!(route_of(b, t, TILE_SW_MODE), Ok(Route::Store(_)));
            let is_direct = |b: &DisplayBuffer, t| route_of(b, t, TILE_SW_MODE) == Ok(Route::Direct);
            // Aligned: the store, with the very descriptor `display_tsharp` built before (must change nothing for what the store served).
            let tiled = buf(1920, 1080, 1920, RGBA8, TILING_TILE);
            assert_eq!(route_of(&tiled, t8, TILE_SW_MODE), Ok(Route::Store(display_tsharp(&tiled, t8).unwrap())));
            let linear = buf(1920, 1080, 1920, RGBA8, TILING_LINEAR);
            assert_eq!(route_of(&linear, t8, TILE_SW_MODE), Ok(Route::Store(display_tsharp(&linear, t8).unwrap())));
            assert!(is_store(&buf(1920, 1080, 2048, RGBA8, TILING_LINEAR), t8));
            assert!(is_store(&buf(1920, 1080, 1920, F16, TILING_LINEAR), t16), "1920 * 8 bytes is 60 * 256");
            // A tiled buffer has no pitch limit: any pitch is the width of the surface it lays out.
            assert!(is_store(&buf(1900, 1080, 1901, RGBA8, TILING_TILE), t8));
            // A linear pitch that is not a multiple of 256 bytes is read directly (a pitch below the width is the width).
            for (width, pitch, word, t) in [(1900, 1900, RGBA8, t8), (1900, 1921, RGBA8, t8), (1900, 1921, F16, t16), (1900, 1925, F16, t16), (1900, 100, RGBA8, t8)] {
                let b = buf(width, 1080, pitch, word, TILING_LINEAR);
                assert!(is_direct(&b, t), "pitch {pitch}");
                // The store refuses the same descriptor by its own name, for this texture and every other one.
                let words = display_tsharp(&b, t).unwrap();
                assert_eq!(texture_spec(&words).err(), Some(LINEAR_ODD_NOTE), "pitch {pitch}");
            }
            // A base that is not a multiple of 256, tiled or linear: read directly (the descriptor refuses it by name).
            for address in [0x10_c125_0004u64, 0x10_c125_0080, 0x10_c125_00ff, 0x10_c125_0101, 1, 3] {
                for tiling in [TILING_TILE, TILING_LINEAR] {
                    let b = DisplayBuffer { address, ..buf(1920, 1080, 1920, RGBA8, tiling) };
                    assert_eq!(display_tsharp(&b, t8), Err(refusal::BASE), "{address:#x}");
                    assert!(is_direct(&b, t8), "{address:#x} tiling {tiling}");
                }
            }
            // Bits above 47: no descriptor holds them; the pick answers `Unmapped` before it reads.
            assert!(is_direct(&DisplayBuffer { address: 1 << 48, ..tiled }, t8));
            // The shared refusals, on an aligned and an unaligned base alike.
            let side = super::super::super::present::MAX_SIDE;
            for address in [0x10_c125_0000u64, 0x10_c125_0004] {
                for (w, h, pitch, tiling, why) in [
                    (64, 64, 64, 2, refusal::TILING), (64, 64, 64, u32::MAX, refusal::TILING),
                    (0, 64, 64, TILING_TILE, refusal::SIZE), (64, 0, 64, TILING_LINEAR, refusal::SIZE),
                    (64, 64, side + 1, TILING_LINEAR, refusal::SIZE), (side + 1, 64, side + 1, TILING_TILE, refusal::SIZE),
                ] {
                    let b = DisplayBuffer { address, ..buf(w, h, pitch, RGBA8, tiling) };
                    assert_eq!(route_of(&b, t8, TILE_SW_MODE), Err(why), "{address:#x} {w}x{h} pitch {pitch} tiling {tiling}");
                }
            }
        }

        /// The direct read lays a buffer out exactly as the store's texture path does where both can (same slice, pitch and width), and holds the
        /// pitch the descriptor cannot.
        #[test]
        fn display_memory_the_direct_route_lays_a_buffer_out_exactly_as_the_store_does_and_holds_the_pitch_the_descriptor_cannot() {
            let t8 = texels_of(RGBA8).unwrap();
            for b in [
                buf(1920, 1080, 1920, RGBA8, TILING_TILE), buf(1900, 1080, 2048, RGBA8, TILING_TILE),
                buf(1920, 1080, 1920, RGBA8, TILING_LINEAR), buf(1920, 1080, 2048, RGBA8, TILING_LINEAR),
            ] {
                let spec = texture_spec(&display_tsharp(&b, t8).unwrap()).unwrap();
                let store = spec.layout.as_ref().unwrap();
                let direct = NativeLayout::for_game(&desc_of_sw(&b, t8, TILE_SW_MODE).unwrap()).unwrap();
                assert_eq!((direct.slice_size, direct.mips[0].pitch, direct.mips[0].width, direct.linear), (store.slice_size, store.mips[0].pitch, store.mips[0].width, store.linear), "{b:?}");
            }
            let odd = buf(1900, 1080, 1900, RGBA8, TILING_LINEAR);
            let l = NativeLayout::for_game(&desc_of_sw(&odd, t8, TILE_SW_MODE).unwrap()).unwrap();
            assert_eq!((l.mips[0].pitch, l.mips[0].width, l.slice_size), (1900, 1900, 1900 * 1080 * 4));
            // The CPU form of the same rows (the repack and tiled path) is the guest's rows cut to the width: a 4 x 3 picture on a pitch of 6.
            let b = DisplayBuffer { address: 0x1001, ..buf(4, 3, 6, RGBA8, TILING_LINEAR) };
            let layout = NativeLayout::for_game(&desc_of_sw(&b, t8, TILE_SW_MODE).unwrap()).unwrap();
            let guest: Vec<u8> = (0..layout.slice_size as u8).collect();
            let (mut staging, mut regions) = (Vec::new(), Vec::new());
            upload::detile_slice(&layout, &guest, 0, &mut staging, &mut regions);
            let want: Vec<u8> = (0..3usize).flat_map(|y| guest[y * 24..y * 24 + 16].to_vec()).collect();
            assert_eq!(staging, want);
            assert_eq!((regions[0].width, regions[0].height), (4, 3));
        }

        /// What the direct route reads: a linear buffer as the guest holds its rows (the last row needs its width only), a tiled one the whole
        /// slice; the largest buffer is the host limit and no more.
        #[test]
        fn display_memory_the_direct_read_takes_the_rows_as_they_lie_for_linear_and_the_whole_slice_for_tiled() {
            let (t8, t16) = (texels_of(RGBA8).unwrap(), texels_of(F16).unwrap());
            let plan = |b: &DisplayBuffer, t: Texels| direct_plan(b, t, &NativeLayout::for_game(&desc_of_sw(b, t, TILE_SW_MODE).unwrap()).unwrap());
            assert_eq!(plan(&buf(1900, 1080, 1900, RGBA8, TILING_LINEAR), t8), Ok(DirectPlan { raw: true, len: 1900 * 1080 * 4, row_texels: 1900 }));
            assert_eq!(plan(&buf(1900, 1080, 2000, RGBA8, TILING_LINEAR), t8), Ok(DirectPlan { raw: true, len: (1079 * 2000 + 1900) * 4, row_texels: 2000 }));
            assert_eq!(plan(&buf(1900, 1080, 100, RGBA8, TILING_LINEAR), t8), Ok(DirectPlan { raw: true, len: 1900 * 1080 * 4, row_texels: 1900 }), "a pitch below the width is the width");
            assert_eq!(plan(&buf(1280, 720, 1281, F16, TILING_LINEAR), t16).map(|p| p.len), Ok((719 * 1281 + 1280) * 8));
            assert_eq!(plan(&buf(64, 1, 64, RGBA8, TILING_LINEAR), t8).map(|p| p.len), Ok(64 * 4));
            let tiled = buf(1920, 1080, 1920, RGBA8, TILING_TILE);
            let p = plan(&tiled, t8).unwrap();
            assert_eq!((p.raw, p.row_texels), (false, 1920));
            assert_eq!(Ok(p.len), buffer_bytes(&tiled, t8));
            assert_eq!(plan(&buf(1900, 1080, 2048, RGBA8, TILING_TILE), t8).map(|p| (p.raw, p.row_texels)), Ok((false, 2048)));
            let side = super::super::super::present::MAX_SIDE;
            assert!(plan(&buf(side, side, side, RGBA8, TILING_LINEAR), t8).is_ok(), "1 GiB is the limit and fits");
            assert_eq!(plan(&buf(side, side, side, F16, TILING_LINEAR), t16), Err(refusal::SIZE));
        }

        /// The bytes are read at the exact byte address (any address, not only a multiple of 256); a gap inside the buffer reads as zero and
        /// the part that is mapped is read.
        #[test]
        fn display_memory_the_bytes_are_read_at_the_exact_address_and_a_gap_inside_the_buffer_reads_as_zero() {
            use crate::gpu::native_frame::issue::seam::fakes::OneRun;
            let bytes: Vec<u8> = (0..0x30000u32).map(|i| (i % 251) as u8 + 1).collect();
            let arena = OneRun { base: 0x10_0000, bytes: bytes.clone(), save_holes: vec![] };
            for at in [0u64, 1, 3, 255, 257, 0x1234] {
                let r = read_display_bytes(&arena, GuestRange { base: 0x10_0000 + at, len: 100 }).unwrap();
                assert_eq!(&r[..], &bytes[at as usize..at as usize + 100], "at +{at}");
            }
            // Past the end of the memory: the pieces that are mapped are read, the one nothing is mapped under is zero.
            let r = read_display_bytes(&arena, GuestRange { base: 0x10_0000, len: 0x40000 }).unwrap();
            assert_eq!(r.len(), 0x40000);
            assert_eq!(&r[..0x30000], &bytes[..]);
            assert!(r[0x30000..].iter().all(|&b| b == 0));
            // Nothing mapped at all: zeros (the pick answers `Unmapped` before it asks).
            assert!(read_display_bytes(&arena, GuestRange { base: 0x90_0000, len: 0x100 }).unwrap().iter().all(|&b| b == 0));
        }

        /// A tiled buffer is laid out in the swizzle mode the game rendered it in, else in the default; a linear buffer has none.
        #[test]
        fn display_memory_a_tiled_buffer_is_laid_out_in_the_swizzle_mode_the_game_rendered_it_in_else_the_default() {
            let t8 = texels_of(RGBA8).unwrap();
            let b = buf(1920, 1080, 1920, RGBA8, TILING_TILE);
            // The descriptor and the layout carry the mode asked for.
            for sw in [24u32, 27] {
                let words = display_tsharp_sw(&b, t8, sw).unwrap();
                assert_eq!(texture_spec(&words).unwrap().t.sw_mode, sw);
                assert_eq!(route_of(&b, t8, sw), Ok(Route::Store(words)));
            }
            for sw in [5u32, 9, 10, 24, 25, 26, 27] {
                assert_eq!(desc_of_sw(&b, t8, sw).unwrap().sw_mode, sw);
            }
            let linear = buf(1920, 1080, 1920, RGBA8, TILING_LINEAR);
            assert_eq!(display_tsharp_sw(&linear, t8, 24), display_tsharp(&linear, t8), "a linear buffer has no swizzle mode");
            // Must change nothing: the default is mode 27 as it was.
            assert_eq!(display_tsharp(&b, t8), display_tsharp_sw(&b, t8, TILE_SW_MODE));
            assert_eq!(TILE_SW_MODE, 27);
            // The store's pick: the last colour target's mode where it is a tiled mode this engine lays out, else the default.
            let mut s = NativeImages::new();
            for (base, sw) in [(0x1000_0000u64, 24u32), (0x2000_0000, 0), (0x3000_0000, 31), (0x4000_0000, 9)] {
                s.display_sw.insert(base, sw);
            }
            assert_eq!(s.display_sw_mode(0x1000_0000), (24, true));
            assert_eq!(s.display_sw_mode(0x2000_0000), (TILE_SW_MODE, false), "a linear target names no tiled mode");
            assert_eq!(s.display_sw_mode(0x3000_0000), (TILE_SW_MODE, false), "a mode this engine has no layout for");
            assert_eq!(s.display_sw_mode(0x4000_0000), (9, true));
            assert_eq!(s.display_sw_mode(0x5000_0000), (TILE_SW_MODE, false), "no target was rendered there");
            // The memory of targets is the last one bound, and is bounded.
            let mut m = HashMap::new();
            remember_sw(&mut m, 0x10, 27);
            remember_sw(&mut m, 0x10, 27);
            assert_eq!(m.len(), 1);
            remember_sw(&mut m, 0x10, 24);
            assert_eq!(m.get(&0x10), Some(&24));
            for i in 0..SW_MEMORY_CAP as u64 {
                remember_sw(&mut m, 0x1000 + i, 27);
            }
            remember_sw(&mut m, 0x9_0000, 27);
            assert!(m.len() <= SW_MEMORY_CAP && m.get(&0x9_0000) == Some(&27));
        }

        /// The start of an address inside a larger image, by that image's own layout: a layer start, a row of a linear image, a tile block of a
        /// tiled one. Never another texel than the one the layout puts at that byte.
        #[test]
        fn display_memory_a_window_start_is_the_texel_the_images_own_layout_puts_there() {
            // Linear 256 x 64 RGBA8 (natural pitch 256 texels = 1024 bytes, a multiple of 256).
            let desc = SurfaceDesc { sw_mode: 0, format: 56, width: 256, height: 64, levels: 1, slices: 1, linear_pitch: Some(256) };
            let linear = NativeLayout::for_game(&desc).unwrap();
            assert_eq!(window_origin(&linear, 0, 1), Some(SrcAt::default()));
            assert_eq!(window_origin(&linear, 3 * 1024, 1), Some(SrcAt { y: 3, ..SrcAt::default() }));
            assert_eq!(window_origin(&linear, 3 * 1024 + 40 * 4, 1), Some(SrcAt { x: 40, y: 3, z: 0, layer: 0 }));
            assert_eq!(window_origin(&linear, 3 * 1024 + 2, 1), None, "inside a texel");
            assert_eq!(window_origin(&linear, 64 * 1024, 1), None, "past the image");
            // Layers: the start of layer k, and a row in layer k; a layer the image has not.
            let layers = linear.slice_size;
            assert_eq!(window_origin(&linear, 2 * layers, 3), Some(SrcAt { layer: 2, ..SrcAt::default() }));
            assert_eq!(window_origin(&linear, 2 * layers + 1024, 3), Some(SrcAt { y: 1, z: 0, x: 0, layer: 2 }));
            assert_eq!(window_origin(&linear, 3 * layers, 3), None);
            // Tiled 512 x 512 RGBA8 mode 27: at the corner, at the start of every block (kept only where the layout puts the block's first texel on
            // the block's first byte), and at no other byte.
            let desc = SurfaceDesc { sw_mode: TILE_SW_MODE, format: 56, width: 512, height: 512, levels: 1, slices: 1, linear_pitch: None };
            let tiled = NativeLayout::for_game(&desc).unwrap();
            assert_eq!(window_origin(&tiled, 0, 1), Some(SrcAt::default()));
            let (bw, bh) = (tiled.block_w, tiled.block_h);
            let mut seen = 0;
            for by in 0..(512 / bh) {
                for bx in 0..(512 / bw) {
                    let (x, y) = (bx * bw, by * bh);
                    let off = tiled.offset(0, 0, x, y);
                    match window_origin(&tiled, off, 1) {
                        Some(at) => {
                            assert_eq!(at, SrcAt { x, y, z: 0, layer: 0 }, "block ({bx}, {by})");
                            seen += 1;
                        }
                        None => assert_ne!(off % (1 << tiled.block_log2), 0, "a block start the layout puts on its first byte is found: ({bx}, {by})"),
                    }
                }
            }
            assert!(seen >= 1, "at least the corner block");
            assert_eq!(window_origin(&tiled, 4, 1), None, "inside a texel, inside a block");
        }
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(super) use tests::refill::overwrite_request_fixtures;
#[cfg(test)]
pub(super) use tests::witness_targets;
#[cfg(test)]
pub(crate) use tests::witness_targets::fixdrawsb;

#[cfg(test)]
pub(super) fn wifimg_fence_witnesses(witnesses: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::Witnesses) {
    tests::wifimg_fence_witnesses(witnesses);
    sparse::wifimg_fence_witnesses(witnesses);
}

#[cfg(test)]
pub(super) use tests::planes::fast_clear::with_depthfix_clear;

#[cfg(test)]
mod extent_memo_tests {
    use super::*;

    /// The memo answers what the layout answers, for a description it has seen and one it has not, and a refusal by its name.
    #[test]
    fn extent_bytes_is_the_layouts_slice_size_times_the_slices_whether_or_not_it_was_asked_before() {
        let d = SurfaceDesc { sw_mode: 27, format: 56, width: 1920, height: 1080, levels: 1, slices: 1, linear_pitch: None };
        let want = NativeLayout::for_game(&d).map(|l| l.slice_size).map_err(|r| r.name());
        assert_eq!(extent_bytes(&d), want);
        assert_eq!(extent_bytes(&d), want, "asked again");
        let three = SurfaceDesc { slices: 3, ..d };
        assert_eq!(extent_bytes(&three), want.map(|s| s * 3));
        let bad = SurfaceDesc { sw_mode: 31, ..d };
        let refused = NativeLayout::for_game(&bad).map(|l| l.slice_size).map_err(|r| r.name());
        assert_eq!(extent_bytes(&bad), refused);
        assert_eq!(extent_bytes(&bad), refused, "a refusal is kept by its name");
    }
}
