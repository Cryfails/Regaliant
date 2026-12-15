use super::*;
use ash::vk::Handle as _;
use super::predicate::ImagePredicate;
use super::super::issue::allwhy::{Evidence, ImageCheck, ImageRegion, ImageResult, ImageStage, NativeStop};
use super::super::issue::allwhy::what_if::{Outcome, Scope, wifdraw::{self, Domain, DrawRule, REGISTERS, Visit}};
use rdna::seal::{Evaluation, EvaluationPolicy, Provenance, RowKey};

const ADDRLIB: &str = "AMD AddrLib Gfx10Lib::HwlComputeSurfaceInfo and AddrSwizzleMode; Metaclear plane extents";
const DB_FORMAT: DrawRule = DrawRule::new("draw.depth.bind_format", name::TARGET_FORMAT, REGISTERS);
const CB_FORMAT: DrawRule = DrawRule::new("draw.color.bind_format", name::TARGET_FORMAT, REGISTERS);
const CLEAR_SOURCE: &str = "AMD AddrLib DCC/HTILE and ordered pending clear claims";
const DEPTH_CLAIM: DrawRule = DrawRule::new("draw.clear.depth_claim", "msaa_depth_clear_changed_before_recording", CLEAR_SOURCE);
const BOUND: DrawRule = DrawRule::new("draw.target.bound", name::TARGET_UNBOUND, REGISTERS);
const TARGET_VK: &str = "Vulkan VkImageCreateInfo, VkImageViewCreateInfo and VkAttachmentLoadOp; native image ledger";
const COLOR_BIND: DrawRule = DrawRule::new("draw.target.color_bind_and_refill", "-", ADDRLIB);
const DEPTH_BIND: DrawRule = DrawRule::new("draw.target.depth_bind_and_refill", "-", ADDRLIB);
const INITIAL_CONTENTS: DrawRule = DrawRule::new("draw.target.initial_contents", "-", TARGET_VK);
const CLEAR_JOB: DrawRule = DrawRule::new("draw.target.color_clear_job", "-", "AMD AddrLib DCC codes and command-ordered fills");
const REFILL: DrawRule = DrawRule::new("draw.target.refill_result", "-", TARGET_VK);
pub(super) const CREATE: DrawRule = DrawRule::new("draw.target.create_attempt", "-", "VkImageCreateInfo, device offer and native target creation");
pub(super) const IMPORT: DrawRule = DrawRule::new("draw.target.import_planes", "-", TARGET_VK);
const VIEW: DrawRule = DrawRule::new("draw.target.view_creation", "-", TARGET_VK);
const FILL_PLACEMENT: DrawRule = DrawRule::new("draw.target.color_clear_fill_placement", "-", TARGET_VK);

const DESCENDANT_PART: &str = "color slot or depth plane";
const DESCENDANT: &str = "applicable target bind descendant";
const COLOR_BIND_OWNER: &str = "images/target_spec.rs::bind_color_with";
const DEPTH_BIND_OWNER: &str = "images/target_spec.rs::bind_depth_with";
const MATERIALIZE_OWNER: &str = "images/target_spec.rs::target_with_clear";

const COLOR_BIND_ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: COLOR_BIND_OWNER,
    check: "draw.target.color_bind_and_refill", part: "route/occurrence",
    prerequisite: "color target description, initial_contents, color_clear_job, color_clear_fill_placement, color_clear_deferred and refill_result" };
const DEPTH_BIND_ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: DEPTH_BIND_OWNER,
    check: "draw.target.depth_bind_and_refill", part: "route/occurrence",
    prerequisite: "depth target description, stencil_backing, initial_contents and refill_result" };
pub(super) const CONTENTS_ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: MATERIALIZE_OWNER,
    check: "draw.target.initial_contents", part: "route/occurrence",
    prerequisite: "target materialization and view success; reshape_alias, saved_compressed_color, create_or_restore, import_planes, view_creation" };
/// fixm4gap: the T input of `draw.target.initial_contents`, the one known executed producer of a held target's cells.
pub(super) const CONTENTS_T_SCENARIO: &str = "ordered_target_contents";
pub(super) const CONTENTS_T_CLASS: &str = "held_target_cells";
/// A pending metadata clear gives the target's first contents: no producer is asked.
pub(in crate::gpu::native_frame) const CONTENTS_CLEAR_PENDING: &str = "target_contents_clear_pending";
const BIND_DESCENDANTS: DrawRule = DrawRule::new("draw.target.bind_descendants", "-", TARGET_VK);
const BIND_DESCENDANTS_ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: TARGET_BIND_OWNER,
    check: "draw.target.bind_descendants", part: "route/occurrence",
    prerequisite: "bind_description, held_incarnation, refill_plan, bind_layout, rebind_preflight, bound_plane, resize_preflight, import_layout_resize, import_plane_preflight, creation_extent_offer, create_attempt" };
pub(super) const DEVICE_RESULT_ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: TARGET_BIND_OWNER,
    check: "draw.target.unattempted_device_result", part: "missing input",
    prerequisite: "runtime allocation, memory bind, view, import or refill result unavailable; eligibility checked against the device report" };
/// fixm4gap: the view-create refusal of a target's device result is reached only when the device runs out of memory.
/// Vulkan, vkCreateImageView Return Codes: "On failure, this command returns VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS_KHR,
/// VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_OUT_OF_HOST_MEMORY". The engine never sets
/// VK_IMAGE_VIEW_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT, the only use that returns the capture-address code, so
/// the branch is out of memory alone: the live game's, never a saved replay's. The unit fixture still drives it by an
/// injected failure; in a replay the row is counted LIVE-ONLY on this one branch and its other branch is witnessed.
pub(crate) const DEVICE_VIEW_LIVE_ONLY: crate::seal_audit::LiveOnlyBranchProof<'static> = crate::seal_audit::LiveOnlyBranchProof {
    row: DEVICE_RESULT_ROW,
    branch: "draw.target.device_view.failed",
    boundary: rdna::seal::registry::SiteOwner {
        file: "crates/runtime/src/gpu/native_frame/images/tsharp.rs",
        function: "device_view_result",
    },
    reason: "device_out_of_memory_live_only",
    reference: "Vulkan vkCreateImageView Return Codes; images/tsharp.rs::device_view_result",
};

const CLEAR_JOB_ROW: RowKey<'static> = target_descendant(COLOR_BIND_OWNER, "draw.target.color_clear_job");
const REFILL_RESULT_ROW: RowKey<'static> = target_descendant(COLOR_BIND_OWNER, "draw.target.refill_result");
const ALIAS_ROW: RowKey<'static> = target_descendant(MATERIALIZE_OWNER, "draw.target.reshape_alias");
const VIEW_ROW: RowKey<'static> = target_descendant(MATERIALIZE_OWNER, "draw.target.view_creation");

const fn target_descendant(owner: &'static str, check: &'static str) -> RowKey<'static> {
    RowKey { family: "wifdraw", owner, check, part: DESCENDANT_PART, prerequisite: DESCENDANT }
}

pub(super) fn target_slot(part: u8) -> &'static str {
    colorproof::PAIR_SLOTS.get(part as usize).copied().unwrap_or("depth")
}

// Used at a shared target gate that consumes the result. Keeping the caller
// location distinguishes different decisions with identical Result types.
#[track_caller]
#[inline(always)]
pub(super) fn target_gate<const MARK: bool, T>(shadow: Option<&mut Visit<'_>>, rule: DrawRule, part: u8,
    result: Result<T, &'static str>, value: Option<u64>) -> Result<T, &'static str> {
    ImagePredicate::check_result::<MARK, _>(rule.id(), result, |marker, refusal| {
        if let Some(visit) = shadow {
            visit.image_predicate(rule, part, value, refusal.unwrap_or(rule.reason()), marker);
        }
    })
}

#[path = "depthproof.rs"]
pub(in crate::gpu::native_frame::images) mod depthproof;
pub use depthproof::{DEPTH_BASE_UNPROVEN, DEPTH_RANGES_OVERLAP};
#[path = "colorproof.rs"]
pub(in crate::gpu::native_frame::images) mod colorproof;

pub(super) fn ctx_reg(regs: &Regs, addr: u32) -> u32 {
    regs.ctx.get(((addr - 0x28000) / 4) as usize).copied().unwrap_or(0)
}

/// A gfx10 T# format code of the element size (`bytes`), for the layout: only the element size matters to
/// `detile.rs` for an uncompressed surface.
pub(super) fn layout_format(bytes: u32) -> Option<u16> {
    Some(match bytes {
        1 => 1,
        2 => 14,
        4 => 56,
        8 => 64,
        16 => 77,
        _ => return None,
    })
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
    /// Samples per pixel: 1, or 2, 4 or 8 (CB_COLORn_ATTRIB NUM_SAMPLES and NUM_FRAGMENTS, or DB_Z_INFO NUM_SAMPLES: each the log2 of the count).
    pub samples: u32,
    /// The level the draw renders to (CB_COLORn_VIEW.MIP_LEVEL or DB_DEPTH_VIEW.MIPID): the view's one level of the image's chain.
    pub mip: u32,
    /// The levels of the image's chain (CB_COLORn_ATTRIB2.MAX_MIP + 1 or DB_Z_INFO.MAXMIP + 1). `width` and `height` are level 0's.
    pub levels: u32,
    pub form: ColorForm,
    /// Depth only (covdbz4): how the guest depth or stencil is held in `format`, which is the Vulkan format the device holds it as
    /// (`depth_formats::held_with`): `Exact` when `format` is the guest's own format. `Exact` for a colour target.
    pub conv: DepthConv,
}

/// What a colour target's registers make of the image it renders to. PAL `gfx9ColorTargetView.cpp`, `Gfx10ColorTargetView::InitRegisters`:
/// `RESOURCE_TYPE = static_cast<uint32>(imageType)` ("no HW enums"; Tex1d 0, Tex2d 1, Tex3d 2) with `MIP0_DEPTH = ((imageType == Tex3d) ?
/// extent.depth : arraySize) - 1`, and for a typed buffer as a target (`isBufferView`, `InitCommonBufferView`) `LINEAR_GENERAL = 1` with the byte
/// address in BASE * 256 + SLICE_START.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ColorForm {
    /// A 2D image of `layers` array layers (RESOURCE_TYPE 0 and 1, LINEAR_GENERAL 0): every depth target and every colour target before this form.
    #[default]
    Plain,
    /// RESOURCE_TYPE 2: a `TYPE_3D` image of `layers` slices (MIP0_DEPTH + 1) made with `2D_ARRAY_COMPATIBLE`, rendered through a 2D array view of
    /// the slices SLICE_START..=SLICE_MAX (Vulkan, `VkImageViewCreateInfo`: a 2D or 2D array view of a 3D image names slices by `baseArrayLayer`
    /// and `layerCount`).
    Volume,
    /// LINEAR_GENERAL 1 with the words of PAL's buffer view: one row of MIP0_WIDTH + 1 texels in linear memory at `base`, which is BASE * 256 + SLICE_START
    /// (a byte address, not 256 aligned). The image is a one row optimal image; guest sync lays the bytes out linear (`NativeLayout::new_linear`).
    LinearRow,
}

impl TargetSpec {
    /// The layers of the image store the target covers (ledger rows, refills, writers): a volume is one layer of the store (`guestsync.rs`, `Entry::volume`),
    /// every other target its view's layers.
    pub fn store_layers(&self) -> (u32, u32) {
        if self.form == ColorForm::Volume { (0, 1) } else { (self.slice, self.slice_count.max(1)) }
    }

    /// The `layers` an image made for the target has (`Entry::layers`): 1 for a volume, whose depth is `layers` here.
    pub(super) fn image_layers(&self) -> u32 {
        if self.form == ColorForm::Volume { 1 } else { self.layers }
    }

    /// The extent of the level the draw renders to: Vulkan "Conventional Images", level n is `max(floor(extent / 2^n), 1)` per axis.
    pub fn level_extent(&self) -> (u32, u32) {
        mip_extent(self.width, self.height, self.mip)
    }

    /// Whether the guest surface has a depth plane: false only for a stencil-only guest (DB_Z_INFO.FORMAT 0 with stencil, `S8_UINT`), held as
    /// `S8_UINT` or as a combined format whose depth aspect is unused. A stencil-only target's `base` is its stencil plane's, `sw_mode` is the
    /// stencil plane's own.
    pub fn has_depth(&self) -> bool {
        self.format != vk::Format::S8_UINT && self.conv != DepthConv::StencilInCombined
    }

    /// The guest depth format of a depth target (`format` itself unless the device holds it in another).
    pub fn guest_format(&self) -> vk::Format {
        depth_formats::guest_of(self.format, self.conv)
    }

    pub(super) fn stencil_fill(&self, fills: &[(u64, u64, u8)], plane: Option<GuestRange>, image_layers: u32) -> Option<u8> {
        if !self.stencil || self.layers != image_layers || self.stencil_base == 0 || self.stencil_base == self.base {
            return None;
        }
        let r = plane.filter(|r| r.base == self.stencil_base)?;
        stencil_plane_fill(fills, (r.base, r.len), self.stencil_tiled)
    }
}

/// The extent of level `level` of a chain whose level 0 is `w0` by `h0`: Vulkan "Conventional Images" (resources, image extents):
/// `max(floor(extent / 2^level), 1)` per axis. Two shifts and two maxima.
pub(in crate::gpu::native_frame) fn mip_extent(w0: u32, h0: u32, level: u32) -> (u32, u32) {
    ((w0 >> level.min(31)).max(1), (h0 >> level.min(31)).max(1))
}

/// Why a mip chain of `max_mip + 1` levels cannot be the image of a target (None: it can). Pure, on the words of the registers.
/// - More than one sample (`log_samples` > 0) with a chain: AMD AddrLib `ValidateNonSwModeParams` rejects msaa with mipmap, and Vulkan
///   VUID-VkImageCreateInfo-samples-02257 "mipLevels must be equal to 1" (`target_mip_chain_msaa`).
/// - A chain longer than `floor(log2(max(w0, h0))) + 1`: VUID-VkImageCreateInfo-mipLevels-00958 and the chain length of Vulkan
///   "Conventional Images" (`target_mip_chain_past_extent`).
pub(in crate::gpu::native_frame) fn mip_chain_refusal(max_mip: u32, log_samples: u32, w0: u32, h0: u32) -> Option<&'static str> {
    if max_mip == 0 {
        None
    } else if log_samples != 0 {
        Some(name::TARGET_MIP_CHAIN_MSAA)
    } else if max_mip + 1 > w0.max(h0).max(1).ilog2() + 1 {
        Some(name::TARGET_MIP_CHAIN_PAST_EXTENT)
    } else {
        None
    }
}

/// The slice range a CB_COLORn_VIEW names: (first, last). AMD's register database (Mesa `gfx103.json` type CB_COLOR0_VIEW): SLICE_START
/// bits 12:0, SLICE_MAX bits 25:13, MIP_LEVEL bits 29:26; bits 31:30 are not a field and read as nothing. Two shifts and two masks per
/// colour slot of a draw.
pub(in crate::gpu::native_frame) fn color_view_slices(view: u32) -> (u32, u32) {
    (view & 0x1FFF, (view >> 13) & 0x1FFF)
}

/// The form of a colour target and where its bytes are, from the slot's registers (`info` CB_COLORn_INFO, `view` CB_COLORn_VIEW, `attrib`
/// CB_COLORn_ATTRIB, `a2` CB_COLORn_ATTRIB2, `a3` CB_COLORn_ATTRIB3, `base` BASE * 256 | BASE_EXT << 40). One pure function of six words, the one
/// home of the rule for `targets::color_slot` and `color_target_spec_checked`; a few bit tests per written colour slot of a draw.
///
/// Sources (coverage public folder `r6c/`, AMD PAL `pal-gfx9ColorTargetView.cpp`, Mesa `mesa-ac_descriptors.c`):
/// * RESOURCE_TYPE (ATTRIB3 bits 25:24) is PAL's `ImageType` (`InitRegisters`: `RESOURCE_TYPE = static_cast<uint32>(imageType); // no HW enums`;
///   Mesa `ac_init_gfx10_cb_surface`: `RESOURCE_TYPE(surf->u.gfx9.resource_type)`), and `MIP0_DEPTH = ((imageType == Tex3d) ? extent.depth :
///   arraySize) - 1`: 2 is a volume of MIP0_DEPTH + 1 slices. `InitCommonImageView` programs a 3D view as SLICE_START = zRange.offset and
///   SLICE_MAX = offset + extent - 1, the slices of the volume. A SLICE_MAX at or past the depth names no slice (Vulkan VUID-VkImageViewCreateInfo-
///   subresourceRange-02725: baseArrayLayer + layerCount must not exceed the depth): `target_view`. A multisampled volume has no image: Vulkan
///   `VkImageCreateInfo` allows samples above one only for `VK_IMAGE_TYPE_2D`: `target_volume_msaa_unmodeled`.
/// * LINEAR_GENERAL (INFO bit 7): PAL's buffer view (`InitCommonBufferView` and the buffer branch of `InitRegisters`) writes the byte address as
///   BASE_256B of `bufferAddr & ~0xFF` and SLICE_START = `bufferAddr & 0xFF` ("The view slice_start is overloaded to specify the base offset"),
///   SLICE_MAX 0, MIP_LEVEL 0, MAX_MIP 0, MIP0_HEIGHT 0, MIP0_WIDTH = extent - 1, MIP0_DEPTH 0, COLOR_SW_MODE SW_LINEAR, RESOURCE_TYPE Tex1d, NUM_SAMPLES 0,
///   NUM_FRAGMENTS 0, no DCC, and no pitch or slice register: one row of MIP0_WIDTH + 1 texels at BASE * 256 + SLICE_START. Any other word with the
///   bit set (SLICE_START above 255, SLICE_MAX or MIP0_DEPTH not 0, MIP0_HEIGHT not 0, a swizzle mode, RESOURCE_TYPE 2 or 3, samples or fragments, DCC)
///   is a surface no PAL code makes and no source says what the CB does with: `target_linear_general_unmodeled` (read: PAL
///   `gfx9ColorTargetView.cpp`, Mesa `ac_descriptors.c` and `radv_cmd_buffer.c`, which never set the bit, and `gfx103.json`, which only names it).
///   A RESOURCE_TYPE of 1 is taken with MIP0_HEIGHT 0 (one row either way; best evidence, G391).
/// RESOURCE_TYPE 3 is `targets::refusal::TARGET_RESOURCE_TYPE_UNMODELED`, decided before this function by `slot_fields`.
pub(in crate::gpu::native_frame) fn color_form(info: u32, view: u32, attrib: u32, a2: u32, a3: u32, base: u64) -> Result<ColorShape, &'static str> {
    use super::super::targets::refusal;
    let resource = (a3 >> 24) & 3;
    let (first, last) = color_view_slices(view);
    if info & (1 << 7) != 0 {
        // MIP_LEVEL and MAX_MIP are 0 in PAL's buffer view (a chain is not a row: the row has one level, `covcb2t2m` keeps every chain for the plain images).
        let buffer_view = first <= 255 && last == 0 && a2 & 0x3FFF == 0 && (a3 >> 14) & 0x1F == 0 && a3 & 0x1FFF == 0 && resource < 2
            && attrib & 0x1F000 == 0 && info & (1 << 28) == 0 && view >> 26 & 0xF == 0 && a2 >> 28 == 0;
        return if buffer_view {
            Ok(ColorShape { form: ColorForm::LinearRow, base: base + u64::from(first), view: view & !0x1FFF })
        } else {
            Err(refusal::TARGET_LINEAR_GENERAL_UNMODELED)
        };
    }
    if resource == 2 {
        if attrib & 0x1F000 != 0 {
            return Err(refusal::TARGET_VOLUME_MSAA_UNMODELED);
        }
        if last > (a3 & 0x1FFF) {
            return Err(name::TARGET_VIEW);
        }
        // A volume's chain (MIP_LEVEL or MAX_MIP above 0) stays refused as a view the target cannot name, as before volumes were built: the 3D chain's levels halve
        // the depth too, and no rule of the level extents and slice ranges of a volume is written (merge of `covcb2t2m` and `covcb2t2r2a`).
        if view >> 26 & 0xF != 0 || a2 >> 28 != 0 {
            return Err(name::TARGET_VIEW);
        }
        return Ok(ColorShape { form: ColorForm::Volume, base, view });
    }
    Ok(ColorShape { form: ColorForm::Plain, base, view })
}

/// What `color_form` decides: the form, the base of the bytes (a linear row's includes SLICE_START), and the view word the slice checks
/// read (a linear row's SLICE_START is a byte offset, not a slice: it is cleared).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct ColorShape {
    pub form: ColorForm,
    pub base: u64,
    pub view: u32,
}

/// The slice range a DB_DEPTH_VIEW names: (first, last). Mesa `gfx103.json` type DB_DEPTH_VIEW: SLICE_START bits 10:0 with SLICE_START_HI
/// bits 12:11, SLICE_MAX bits 23:13 with SLICE_MAX_HI bits 31:30 (bits 24 and 25 are Z_READ_ONLY and STENCIL_READ_ONLY, not slices).
pub(in crate::gpu::native_frame) fn depth_view_slices(view: u32) -> (u32, u32) {
    ((view & 0x7FF) | (((view >> 11) & 3) << 11), ((view >> 13) & 0x7FF) | (((view >> 30) & 3) << 11))
}

/// What the view registers of a target name: the slice interval, the level it renders to and the levels of the image's chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct TargetView {
    pub first: u32,
    pub last: u32,
    pub mip: u32,
    pub levels: u32,
}

impl TargetView {
    pub(in crate::gpu::native_frame) fn slices(self) -> (u32, u32) {
        (self.first, self.last)
    }
}

/// CB_COLORn_VIEW.MIP_LEVEL (bits 29:26) of a view word.
#[inline(always)]
fn color_view_level(view: u32) -> u32 {
    (view >> 26) & 0xF
}

/// CB_COLORn_ATTRIB2: MIP0_HEIGHT bits 13:0, MIP0_WIDTH bits 27:14 (both minus one), MAX_MIP bits 31:28 (AMD gfx103.json).
#[inline(always)]
fn color_chain_words(attrib2: u32) -> (u32, u32, u32) {
    (attrib2 >> 28, ((attrib2 >> 14) & 0x3FFF) + 1, (attrib2 & 0x3FFF) + 1)
}

/// Validate the view at draw decode as well as at bind, since a draw can reuse an open rendering instance. `attrib` is CB_COLORn_ATTRIB
/// (NUM_FRAGMENTS, bits 16:15, the log2 of the image's samples: the chain rule needs it).
pub(in crate::gpu::native_frame) fn color_target_view(view: u32, attrib: u32, attrib2: u32, attrib3: u32) -> Result<TargetView, &'static str> {
    color_target_view_checked(view, attrib, attrib2, attrib3, &mut TargetChecks::<false>::default())?.ok_or(name::TARGET_VIEW)
}

fn color_target_view_checked<const OBSERVE: bool>(view: u32, attrib: u32, attrib2: u32, attrib3: u32, checks: &mut TargetChecks<OBSERVE>) -> Result<Option<TargetView>, &'static str> {
    let (first, last) = color_view_slices(view);
    // AMD gc_10_3_0_sh_mask.h: CB_COLORn_VIEW.MIP_LEVEL (29:26), CB_COLORn_ATTRIB2.MAX_MIP (31:28)
    // and CB_COLORn_ATTRIB3.RESOURCE_TYPE (25:24). PAL InitCommonImageView: MAX_MIP = mipLevels - 1 and MIP_LEVEL = the view's base level;
    // Mesa ac_init_gfx10_cb_surface: MIP_LEVEL_GFX10(base_level), MAX_MIP(num_levels - 1). The image holds every level and the draw binds
    // a one-level view of the level MIP_LEVEL names (VUID-VkRenderingAttachmentInfo-imageView-12486: a single mip level).
    let (level, (max_mip, w0, h0)) = (color_view_level(view), color_chain_words(attrib2));
    let (_, log_frags) = color_sample_fields(attrib);
    let mip = checks.require_field(TargetField::ColorMip { level, max_mip }, name::TARGET_MIP_OUTSIDE_CHAIN, "CB_COLOR_VIEW.MIP_LEVEL")?;
    let chain = mip_chain_refusal(max_mip, log_frags, w0, h0);
    let chain_ok = checks.require_field(TargetField::ColorMaxMip { attrib2, log_frags }, chain.unwrap_or(name::TARGET_MIP_CHAIN_PAST_EXTENT), "CB_COLOR_ATTRIB2.MAX_MIP")?;
    let resource = checks.require_field(TargetField::ColorResource(attrib3), name::TARGET_VIEW, "CB_COLOR_ATTRIB3.RESOURCE_TYPE")?;
    let sw_mode = checks.require_field(TargetField::ColorSwMode(attrib3), name::TARGET_VIEW, "CB_COLOR_ATTRIB3.COLOR_SW_MODE")?;
    let slices = checks.require_field(TargetField::ColorOrder(first, last), name::TARGET_VIEW, "CB_COLOR_VIEW.SLICE_MAX precedes SLICE_START")?;
    Ok((mip && chain_ok && resource && sw_mode && slices).then_some(TargetView { first, last, mip: level, levels: max_mip + 1 }))
}

/// RESOURCE_TYPE 0, 1 and 2 are the image rule's (`color_form`: a volume is a 3D image with 2D array views); 3 names no PAL image type (`ImageType` is 0, 1,
/// 2): it is refused here as a view the target cannot name, and by its own name earlier in the draw's decode (`targets::slot_fields`, which comes first).
#[inline(always)]
fn color_resource_supported(encoding: u32) -> bool {
    encoding != 3
}

// CB_COLORn_INFO FAST_CLEAR (bit 13) and COMPRESSION (bit 14) name where the card keeps a colour target's samples (CMASK tile state, the FMASK
// sample-to-fragment map), not what the samples are: AMD's own Vulkan driver sets them for plain VkImages whose contents the application reads as
// plain samples (Mesa `ac_descriptors.c`, PAL `gfx9ColorTargetView.cpp`), and the Vulkan specification makes the arrangement of an optimal-tiling
// image implementation-dependent (Resources, "Image layout"). The native image is uncompressed, one plane per fragment (`msaaimg.rs`), so every
// fragment count with every flag value is taken (covcb2m, rows CB_COLORn_INFO FAST_CLEAR and COMPRESSION): there is no rule row for it. The guest
// bytes of such a surface are the console's compressed storage: `TargetSpec::compressed` (set by these flags too) gives it the start hole
// `target_dcc`, and a base word is read only for a plane its flag names (`colorproof::aux_planes`).

/// CB_COLORn_ATTRIB3.COLOR_SW_MODE (bits 18:14, Mesa `gfx103.json` type CB_COLOR0_ATTRIB3) is a field of its own at the view: every one of its 32
/// values names a surface layout (AMD `ADDR_SW_MODE`), so the field is named and never refused here. Which modes the guest surface has a layout
/// for is the guest sync's refusal (`image_guest_layout_unknown`, `swizzle_mode_not_on_chip`), which stays the first stop of a mode with none
/// (covcb2t2r2b: no target decode refusal comes before it).
#[inline(always)]
fn color_sw_mode_named(_value: u32) -> bool {
    true
}

/// DB_DEPTH_VIEW.MIPID (bits 29:26) of a view word.
#[inline(always)]
fn depth_view_level(view: u32) -> u32 {
    (view >> 26) & 0xF
}

/// DB_Z_INFO.MAXMIP (bits 19:16), NUM_SAMPLES (bits 3:2) and DB_DEPTH_SIZE_XY X_MAX (13:0), Y_MAX (29:16) (AMD gfx103.json): the chain's
/// MAXMIP, the log2 of the samples and level 0's extent.
#[inline(always)]
fn depth_chain_words(zinfo: u32, size: u32) -> (u32, u32, u32, u32) {
    ((zinfo >> 16) & 0xF, (zinfo >> 2) & 3, (size & 0x3FFF) + 1, ((size >> 16) & 0x3FFF) + 1)
}

pub(in crate::gpu::native_frame) fn depth_target_view(view: u32, zinfo: u32, size: u32) -> Result<TargetView, &'static str> {
    depth_target_view_checked(view, zinfo, size, &mut TargetChecks::<false>::default())?.ok_or(name::TARGET_VIEW)
}

fn depth_target_view_checked<const OBSERVE: bool>(view: u32, zinfo: u32, size: u32, checks: &mut TargetChecks<OBSERVE>) -> Result<Option<TargetView>, &'static str> {
    let (first, last) = depth_view_slices(view);
    // AMD gc_10_3_0_sh_mask.h: DB_DEPTH_VIEW.MIPID (bits 29:26) and DB_Z_INFO.MAXMIP (bits 19:16). Mesa ac_init_gfx9_ds_surface:
    // MIPID_GFX9(level), MAXMIP(num_levels - 1) and X_MAX/Y_MAX(width - 1) of the surface. DB_STENCIL_INFO has no MAXMIP (gfx103.json):
    // the stencil plane takes DB_Z_INFO.MAXMIP and DB_DEPTH_VIEW.MIPID. Best evidence for the extent (owner G391): the DB finds level
    // MIPID by the addrlib chain rule, which takes level 0's dimensions and the level count (`detile.rs` ComputeSurfaceInfoMacroTiled).
    let (max_mip, log_samples, w0, h0) = depth_chain_words(zinfo, size);
    let level = depth_view_level(view);
    let mip = checks.require_field(TargetField::DepthMip { level, max_mip }, name::TARGET_MIP_OUTSIDE_CHAIN, "DB_DEPTH_VIEW.MIPID")?;
    let chain = mip_chain_refusal(max_mip, log_samples, w0, h0);
    let chain_ok = checks.require_field(TargetField::DepthMaxMip { zinfo, size }, chain.unwrap_or(name::TARGET_MIP_CHAIN_PAST_EXTENT), "DB_Z_INFO.MAXMIP")?;
    let slices = checks.require_field(TargetField::DepthOrder(first, last), name::TARGET_VIEW, "DB_DEPTH_VIEW.SLICE_MAX precedes SLICE_START")?;
    Ok((mip && chain_ok && slices).then_some(TargetView { first, last, mip: level, levels: max_mip + 1 }))
}

#[derive(Clone, Copy)]
enum TargetField {
    ColorEndian(u32),
    /// MIP_LEVEL and the chain's MAX_MIP: the level is in the chain.
    ColorMip { level: u32, max_mip: u32 },
    /// CB_COLORn_ATTRIB2 (MAX_MIP with the level-0 extent) and the log2 of the fragments: the chain can be an image.
    ColorMaxMip { attrib2: u32, log_frags: u32 },
    ColorResource(u32),
    ColorSwMode(u32),
    ColorOrder(u32, u32),
    DepthMip { level: u32, max_mip: u32 },
    /// DB_Z_INFO (MAXMIP, NUM_SAMPLES) and DB_DEPTH_SIZE_XY (the level-0 extent).
    DepthMaxMip { zinfo: u32, size: u32 },
    DepthOrder(u32, u32),
    SampleMatch(u32, u32),
}

/// CB_COLORn_INFO.ENDIAN of the word `info` is none, or a permutation of the format's channels that composes with its COMP_SWAP.
fn color_endian_ok(info: u32) -> bool {
    info & 3 == 0 || format_table::color_plan_endian((info >> 2) & 31, (info >> 8) & 7, (info >> 11) & 3, info & 3).is_ok()
}

#[inline(always)]
fn target_field_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, field: TargetField,
) -> bool {
    let supported = match field {
        TargetField::ColorEndian(value) => color_endian_ok(value),
        TargetField::ColorMip { level, max_mip } => level <= max_mip,
        TargetField::ColorMaxMip { attrib2, log_frags } => {
            let (max_mip, w0, h0) = color_chain_words(attrib2);
            mip_chain_refusal(max_mip, log_frags, w0, h0).is_none()
        }
        TargetField::ColorResource(value) => color_resource_supported((value >> 24) & 3),
        TargetField::ColorSwMode(value) => color_sw_mode_named(value),
        TargetField::ColorOrder(first, last) => last >= first,
        TargetField::DepthMip { level, max_mip } => level <= max_mip,
        TargetField::DepthMaxMip { zinfo, size } => {
            let (max_mip, log_samples, w0, h0) = depth_chain_words(zinfo, size);
            mip_chain_refusal(max_mip, log_samples, w0, h0).is_none()
        }
        TargetField::DepthOrder(first, last) => last >= first,
        TargetField::SampleMatch(samples, fragments) => samples == fragments,
    };
    if supported {
        rdna::decide!(P, evaluation, "draw.target.field.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.target.field.refuse", false)
    }
}

#[inline(always)]
fn admit_target_field<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, field: TargetField,
) -> bool {
    let supported = target_field_predicate(evaluation, field);
    rdna::consume_decision!(P, evaluation, "draw.target.field.admission", supported)
}

/// The checks of one target decode. `OBSERVE = false` is live and strict: the first refusal is the `Err`. `OBSERVE = true` (run-all
/// evidence and the what-if survey) makes the same decision: `first` is the native stop, the decode's result, and the only check
/// sealed (`record_what_if_inner` with its partition) or credited (`Evidence::failure`) as refused. Every check after it is the
/// research pass's: its own predicate on the same command-time words, reported as a diagnostic line only (`Evidence::research`), and in
/// the survey as `earlier_target_predicate_refused` (or, when the stop's operand was not proved, under the assumption that the earlier
/// predicate passes), never sealed, never a witness, never a failing rule of the command.
#[derive(Default)]
struct TargetChecks<'a, const OBSERVE: bool> {
    evidence: Option<&'a mut Evidence>,
    shadow: Option<(&'a Regs, super::compute::At, &'a mut Scope)>,
    first: Option<&'static str>,
    /// The survey's stop had no proved operand (its row is a domain, not this command's refusal): later rows keep their outcome under
    /// the assumption that the earlier predicate passes.
    stop_assumed: bool,
    slot: Option<u32>,
}

impl<'a> TargetChecks<'a, true> {
    fn what_if(regs: &'a Regs, slot: Option<u32>, visit: &'a mut Visit<'_>) -> Self {
        Self { evidence: None, shadow: Some((regs, visit.at, &mut *visit.scope)), first: None, stop_assumed: false, slot }
    }

    fn observe(evidence: &'a mut Evidence, slot: Option<u32>) -> Self {
        Self { evidence: Some(evidence), shadow: None, first: None, stop_assumed: false, slot }
    }
}

impl<const OBSERVE: bool> TargetChecks<'_, OBSERVE> {
    #[inline(always)]
    fn require_field(&mut self, operand: TargetField, name: &'static str, field: &'static str) -> Result<bool, &'static str> {
        let passed = admit_target_field(&mut rdna::seal::Evaluation::off(), operand);
        self.require(passed, name, field)
    }

    #[track_caller]
    #[inline(always)]
    fn require(&mut self, passed: bool, name: &'static str, field: &'static str) -> Result<bool, &'static str> {
        if !OBSERVE {
            return if passed { Ok(true) } else { Err(name) };
        }
        // The native decision: up to and including the first refusal, exactly strict's order (`Err` above).
        let Some(stop) = self.first else {
            self.record_what_if_inner(passed, name, field, true);
            if !passed {
                self.first = Some(name);
                self.stop_assumed = self.shadow.as_ref().is_some_and(|(regs, _, _)| {
                    target_requirement(regs, self.slot, field, false).is_some_and(|(_, outcome, _)| !matches!(outcome, Outcome::Exact(_)))
                });
                let place = self.place(field);
                if let Some(evidence) = &mut self.evidence {
                    evidence.failure(name);
                    evidence.detail(name, place);
                }
            }
            return Ok(passed);
        };
        // The research pass after the native stop: a diagnostic line, nothing sealed or credited, no effect on the result.
        self.record_after_stop(passed, name, field);
        if !passed {
            let place = self.place(field);
            if let Some(evidence) = &mut self.evidence {
                evidence.research(format!("{name}: {place}: after native stop at {stop}"));
            }
        }
        Ok(passed)
    }

    fn place(&self, field: &str) -> String {
        match self.slot {
            Some(slot) => format!("color slot {slot}: {field}"),
            None => format!("depth target: {field}"),
        }
    }

    /// The survey row of a check after the native stop: `earlier_target_predicate_refused` (the operand of the stop was proved, so this
    /// command never reaches the check), or its own outcome under the assumption that the earlier predicate passes when the stop was a
    /// domain. Never a partition (no seal events), never `Exact` on its own.
    fn record_after_stop(&mut self, passed: bool, name: &'static str, field: &'static str) {
        let assumed = self.stop_assumed;
        if let Some((regs, at, scope)) = &mut self.shadow
            && let Some((id, outcome, operand)) = target_requirement(regs, self.slot, field, passed)
        {
            let mut visit = Visit { at: *at, scope };
            let rule = DrawRule::new(id, name, REGISTERS);
            let part = self.slot.unwrap_or(8) as u8;
            if assumed {
                visit.assuming("earlier_target_predicate_passes", |visit| visit.check(rule, part, outcome, operand));
            } else {
                visit.check(rule, part, Outcome::Unresolved("earlier_target_predicate_refused"), operand);
            }
        }
    }

    /// A survey row recorded without the decode (CB_COLOR_INFO not proved): a domain, never a partition; after a stop the decode made
    /// in between it is the research pass's row (`record_after_stop`).
    fn record_what_if(&mut self, passed: bool, name: &'static str, field: &'static str) {
        if self.first.is_some() {
            self.record_after_stop(passed, name, field);
        } else {
            self.record_what_if_inner(passed, name, field, false);
        }
    }

    #[track_caller]
    fn record_what_if_inner(&mut self, passed: bool, name: &'static str, field: &'static str, concrete: bool) {
        if let Some((regs, at, scope)) = &mut self.shadow
            && let Some((id, outcome, operand)) = target_requirement(regs, self.slot, field, passed)
        {
            let mut visit = Visit { at: *at, scope };
            let rule = DrawRule::new(id, name, REGISTERS);
            let part = self.slot.unwrap_or(8) as u8;
            if concrete {
                target_field_partition(regs, self.slot, rule, field, &mut visit);
            }
            visit.check(rule, part, outcome, operand);
        }
    }

    /// The colour target's form (`color_form`): its refusal is a check of the target like the format's.
    #[inline(always)]
    fn shape(&mut self, result: Result<ColorShape, &'static str>) -> Result<Option<ColorShape>, &'static str> {
        match result {
            Ok(shape) => Ok(Some(shape)),
            Err(name) => {
                self.require(false, name, "color target form")?;
                Ok(None)
            }
        }
    }

    #[inline(always)]
    fn format(&mut self, result: Result<vk::Format, &'static str>) -> Result<Option<vk::Format>, &'static str> {
        match result {
            Ok(format) => Ok(Some(format)),
            Err(name) => {
                self.require(false, name, "format selection")?;
                Ok(None)
            }
        }
    }

    fn blocked(&mut self, check: &str, prerequisite: &str) {
        if let Some(evidence) = &mut self.evidence {
            let target = self.slot.map_or_else(|| "depth target".to_owned(), |slot| format!("color slot {slot}"));
            evidence.unevaluated(format!("{target}:{check}:{prerequisite}"));
        }
    }
}

fn target_field_partition(
    regs: &Regs, slot: Option<u32>, rule: DrawRule, field: &'static str, visit: &mut Visit<'_>,
) {
    let n = slot.unwrap_or(0);
    let view = 0x28c6c + 0x3c * n;
    let a2 = 0x28ec0 + 4 * n;
    let a3 = 0x28ee0 + 4 * n;
    let attr = 0x28c74 + 0x3c * n;
    let info = color_info_addr(n);
    let mut check = |value, class, pass| {
        if let Some(mut evaluation) = visit.target_field_evaluation(rule, slot, field, class) {
            if admit_target_field(&mut evaluation, value) != pass {
                return false;
            }
        }
        true
    };
    // The masks, ordered endpoints and joint sample fields are documented in
    // target_requirement. These representatives change only the absent input.
    let agrees = match field {
        "CB_COLOR_INFO.ENDIAN" if !regs.proven_addr(info) => [(0x0, "accepted", true), (0x1, "refused", false), (0x2, "refused", false), (0x3, "refused", false)].into_iter().all(|(word, class, pass)| check(TargetField::ColorEndian(word), class, pass)),
        // The level and the chain are joint (`level <= max_mip`): the representatives take the proven operand's value, else 0.
        "CB_COLOR_VIEW.MIP_LEVEL" if !regs.proven_addr(view) => {
            let max_mip = target_word(regs, a2).map_or(0, |word| word >> 28);
            [(0, "accepted", true), (max_mip + 1, "refused", false)].into_iter().filter(|(level, ..)| *level <= 15)
                .all(|(level, class, pass)| check(TargetField::ColorMip { level, max_mip }, class, pass))
        }
        // The chain is joint with the extent and the fragments in the same and the attribute words: word 0 is one level of 1x1, and
        // MAX_MIP 15 is 16 levels, past the extent of every image (the width and height fields are 14 bits).
        "CB_COLOR_ATTRIB2.MAX_MIP" if !regs.proven_addr(a2) => {
            let log_frags = target_word(regs, attr).map_or(0, |word| color_sample_fields(word).1);
            [(0x0, "accepted", true), (0xF000_0000, "refused", false)].into_iter()
                .all(|(attrib2, class, pass)| check(TargetField::ColorMaxMip { attrib2, log_frags }, class, pass))
        }
        "CB_COLOR_ATTRIB3.RESOURCE_TYPE" if !regs.proven_addr(a3) => [(0x0, "accepted", true), (0x1000000, "accepted", true), (0x2000000, "accepted", true), (0x3000000, "refused", false)].into_iter().all(|(word, class, pass)| check(TargetField::ColorResource(word), class, pass)),
        "CB_COLOR_ATTRIB3.COLOR_SW_MODE" if !regs.proven_addr(a3) => [(0x0, "accepted", true), (0x4000, "accepted", true), (27 << 14, "accepted", true), (0x7c000, "accepted", true)].into_iter().all(|(word, class, pass)| check(TargetField::ColorSwMode(word), class, pass)),
        "CB_COLOR_VIEW.SLICE_MAX precedes SLICE_START" if !regs.proven_addr(view) => [(0x0, "accepted", true), (0x1, "refused", false)].into_iter().all(|(word, class, pass)| check(TargetField::ColorOrder(word, 0), class, pass)),
        "DB_DEPTH_VIEW.MIPID" if !regs.proven_addr(0x28008) => {
            let max_mip = target_word(regs, 0x28040).map_or(0, |word| (word >> 16) & 0xF);
            [(0, "accepted", true), (max_mip + 1, "refused", false)].into_iter().filter(|(level, ..)| *level <= 15)
                .all(|(level, class, pass)| check(TargetField::DepthMip { level, max_mip }, class, pass))
        }
        "DB_Z_INFO.MAXMIP" if !regs.proven_addr(0x28040) => {
            // MAXMIP 15 is 16 levels: past the extent of every depth image (X_MAX is 14 bits, so 15 levels at most).
            let size = target_word(regs, 0x2801C).unwrap_or(0);
            [(0x0, "accepted", true), (0xF_0000, "refused", false)].into_iter()
                .all(|(zinfo, class, pass)| check(TargetField::DepthMaxMip { zinfo, size }, class, pass))
        }
        "DB_DEPTH_VIEW.SLICE_MAX precedes SLICE_START" if !regs.proven_addr(0x28008) => [(0x0, "accepted", true), (0x1, "refused", false)].into_iter().all(|(word, class, pass)| check(TargetField::DepthOrder(word, 0), class, pass)),
        "CB_COLOR_ATTRIB.NUM_SAMPLES differs from NUM_FRAGMENTS" if !regs.proven_addr(attr) => [(0x0, "accepted", true), (0x1f000, "refused", false)].into_iter().all(|(word, class, pass)| check(TargetField::SampleMatch((word >> 12) & 7, (word >> 15) & 3), class, pass)),
        _ => true,
    };
    if !agrees {
        visit.check(rule, slot.unwrap_or(8) as u8, Outcome::Unresolved("target_field_partition_disagrees_with_native_predicate"), None);
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_target_fields_fixture() -> rdna::seal::WitnessBatch {
    let mut scope = Scope::seal_fixture();
    let at = super::compute::At { queue: 0, submit: 1, seq: 1, packet: 0x20 };
    let mut visit = Visit { at, scope: &mut scope };
    let regs = Regs::unwritten();
    for (rule, field, depth) in [
        ("draw.color.endian", "CB_COLOR_INFO.ENDIAN", false),
        ("draw.color.view_mip", "CB_COLOR_VIEW.MIP_LEVEL", false),
        ("draw.color.max_mip", "CB_COLOR_ATTRIB2.MAX_MIP", false),
        ("draw.color.resource_type", "CB_COLOR_ATTRIB3.RESOURCE_TYPE", false),
        ("draw.color.sw_mode", "CB_COLOR_ATTRIB3.COLOR_SW_MODE", false),
        ("draw.color.slice_order", "CB_COLOR_VIEW.SLICE_MAX precedes SLICE_START", false),
        ("draw.depth.view_mip", "DB_DEPTH_VIEW.MIPID", true),
        ("draw.depth.max_mip", "DB_Z_INFO.MAXMIP", true),
        ("draw.depth.slice_order", "DB_DEPTH_VIEW.SLICE_MAX precedes SLICE_START", true),
        ("draw.color.sample_fragment_match", "CB_COLOR_ATTRIB.NUM_SAMPLES differs from NUM_FRAGMENTS", false),
    ] {
        let rule = DrawRule::new(rule, "-", REGISTERS);
        if depth {
            target_field_partition(&regs, None, rule, field, &mut visit);
        } else {
            for slot in 0..8 {
                target_field_partition(&regs, Some(slot), rule, field, &mut visit);
            }
        }
    }
    scope.take_sealed()
}

const SW_MODE_PREMISES: &str = "CB_COLOR_ATTRIB3.COLOR_SW_MODE (bits 18:14) of a written colour slot, every one of its 32 encodings";
const SW_MODE_CLASSES: &[(&str, &str)] = &[
    ("slot0", "accepted"), ("slot1", "accepted"), ("slot2", "accepted"), ("slot3", "accepted"),
    ("slot4", "accepted"), ("slot5", "accepted"), ("slot6", "accepted"), ("slot7", "accepted"),
];

/// covcb2t2r2b: COLOR_SW_MODE is a named field whose every encoding the decode accepts, so its row has one side only; this is its domain proof
/// (the sealed rows, `draw.color.sw_mode`, are the `accepted` class of each slot).
#[cfg(test)]
pub(crate) const COLOR_SW_MODE_PROOF: crate::seal_audit::DomainProof<'static> = crate::seal_audit::DomainProof {
    row: RowKey { family: "wifdraw", owner: "images/target_spec.rs::target_requirement", check: "draw.color.sw_mode",
        part: "slot or depth part 8", prerequisite: "CB_COLOR_ATTRIB3.COLOR_SW_MODE" },
    direction: crate::seal_audit::Direction::PassesForAll,
    predicate: "draw.target.field", branch: "draw.target.field.accept",
    source: "AMD Mesa gfx103.json and AGC register provenance",
    premises: SW_MODE_PREMISES, classes: SW_MODE_CLASSES,
    exclusion: "COLOR_SW_MODE is a 5 bit field and every one of its 32 values names a surface layout (AMD ADDR_SW_MODE): the decode never refuses it. A mode with no addrlib layout is refused at guest sync (`image_guest_layout_unknown`), the first stop of such a mode, so no decode refusal comes before it.",
    test: "seal_target_fields_fixture", executable: prove_color_sw_mode,
    earlier_stop: None, stop_inputs: &[],
};

#[cfg(test)]
fn prove_color_sw_mode(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == SW_MODE_CLASSES && premises == SW_MODE_PREMISES
        && (0..32u32).all(|mode| admit_target_field(&mut Evaluation::off(), TargetField::ColorSwMode(mode << 14)))
}

fn target_word(regs: &Regs, addr: u32) -> Option<u32> {
    regs.proven_addr(addr).then(|| ctx_reg(regs, addr))
}

/// The level of a view against the chain of its image: the two words are joint (`level <= max_mip`), each 4 bits.
fn mip_level_outcome(level: Option<u32>, max_mip: Option<u32>, pass: bool) -> Outcome {
    match (level, max_mip) {
        (Some(_), Some(_)) => Outcome::Exact(pass),
        (Some(level), None) => wifdraw::field(None, 16, |max_mip| level <= max_mip),
        (None, Some(max_mip)) => wifdraw::field(None, 16, |level| level <= max_mip),
        (None, None) => Outcome::Relation { domain: "MIP_LEVEL and MAX_MIP, 4 bits each", passes_if: "MIP_LEVEL <= MAX_MIP" },
    }
}

/// Zero-mask partitions are exhaustive because the gates read no unmasked
/// bit. Endpoint order partitions the two independently decoded 13-bit fields
/// into last >= first and last < first. The sample partition covers all 8 x 4
/// encodings because only equality of the two decoded counts affects EQAA.
/// Concrete marks still require the shared gate on proved operands.
fn target_requirement(regs: &Regs, slot: Option<u32>, field: &'static str, pass: bool) -> Option<(&'static str, Outcome, Option<u64>)> {
    let word = |addr| target_word(regs, addr);
    let slot = slot.unwrap_or(0);
    let view = 0x28c6c + 0x3c * slot;
    let a2 = 0x28ec0 + 4 * slot;
    let a3 = 0x28ee0 + 4 * slot;
    let attr = 0x28c74 + 0x3c * slot;
    let info = color_info_addr(slot);
    let known = |addr, bits, expected| {
        let value = word(addr);
        let answer = value.map_or(Outcome::MaskEqual { mask: bits, expected }, |_| Outcome::Exact(pass));
        (answer, value.map(u64::from))
    };
    let ordered = |addr| {
        let value = word(addr);
        (value.map_or(Outcome::DrawDomain(Domain::OrderedEndpoints { max: 8191 }), |_| Outcome::Exact(pass)), value.map(u64::from))
    };
    let (id, (outcome, value)) = match field {
        "CB_COLOR_INFO.ENDIAN" => ("draw.color.endian", known(info, 3, 0)),
        "CB_COLOR_VIEW.MIP_LEVEL" => ("draw.color.view_mip", (mip_level_outcome(word(view).map(color_view_level), word(a2).map(|word| word >> 28), pass), None)),
        "CB_COLOR_ATTRIB2.MAX_MIP" => ("draw.color.max_mip", {
            let outcome = match (word(a2), word(attr).map(|word| color_sample_fields(word).1)) {
                (Some(attrib2), _) if attrib2 >> 28 == 0 => Outcome::Exact(true),
                (Some(_), Some(_)) => Outcome::Exact(pass),
                (Some(attrib2), None) => wifdraw::field(None, 4, |log_frags| {
                    let (max_mip, w0, h0) = color_chain_words(attrib2);
                    mip_chain_refusal(max_mip, log_frags, w0, h0).is_none()
                }),
                (None, _) => Outcome::Relation {
                    domain: "MAX_MIP, MIP0_WIDTH, MIP0_HEIGHT and NUM_FRAGMENTS",
                    passes_if: "MAX_MIP == 0 or (NUM_FRAGMENTS == 0 and MAX_MIP <= floor(log2(max(MIP0_WIDTH, MIP0_HEIGHT))))",
                },
            };
            (outcome, None)
        }),
        "CB_COLOR_ATTRIB3.RESOURCE_TYPE" => ("draw.color.resource_type", {
            let value = word(a3).map(|word| (word >> 24) & 3);
            (wifdraw::field(value, 4, color_resource_supported), value.map(u64::from))
        }),
        "CB_COLOR_ATTRIB3.COLOR_SW_MODE" => ("draw.color.sw_mode", {
            let value = word(a3).map(|word| (word >> 14) & 31);
            (wifdraw::field(value, 32, |_| true), value.map(u64::from))
        }),
        "CB_COLOR_VIEW.SLICE_MAX precedes SLICE_START" => ("draw.color.slice_order", ordered(view)),
        "DB_DEPTH_VIEW.MIPID" => ("draw.depth.view_mip", (mip_level_outcome(word(0x28008).map(depth_view_level), word(0x28040).map(|word| (word >> 16) & 0xF), pass), None)),
        "DB_Z_INFO.MAXMIP" => ("draw.depth.max_mip", {
            let outcome = match (word(0x28040), word(0x2801C)) {
                (Some(zinfo), _) if (zinfo >> 16) & 0xF == 0 => Outcome::Exact(true),
                (Some(_), Some(_)) => Outcome::Exact(pass),
                _ => Outcome::Relation {
                    domain: "MAXMIP, NUM_SAMPLES, X_MAX and Y_MAX",
                    passes_if: "MAXMIP == 0 or (NUM_SAMPLES == 0 and MAXMIP <= floor(log2(max(X_MAX + 1, Y_MAX + 1))))",
                },
            };
            (outcome, None)
        }),
        "DB_DEPTH_VIEW.SLICE_MAX precedes SLICE_START" => ("draw.depth.slice_order", ordered(0x28008)),
        "CB_COLOR_ATTRIB.NUM_SAMPLES differs from NUM_FRAGMENTS" => ("draw.color.sample_fragment_match", {
            let value = word(attr);
            (value.map_or(Outcome::DrawDomain(Domain::EqualSampleCounts { sample_max: 7, fragment_max: 3 }), |_| Outcome::Exact(pass)), value.map(u64::from))
        }),
        // Plane tests have per-plane operands and an applicability guard. Their visitors own the records.
        _ => return None,
    };
    Some((id, outcome, value))
}

#[cfg(test)]
mod view_tests {
    use super::*;

    #[test]
    fn what_if_target_sample_partition_matches_real_color_gate_on_all_encodings() {
        use super::super::super::compute::At;
        use super::super::super::issue::allwhy::what_if::wifdraw::test_checks;
        use super::super::super::regs::Space;
        let at = At { queue: 0, submit: 0, seq: 1, packet: 0 };
        let mut regs = Regs::unwritten();
        let write = |regs: &mut Regs, addr: u32, value| regs.set(Space::Ctx, (addr - 0x28000) / 4, value);
        write(&mut regs, 0x28c60, 0x1000);
        write(&mut regs, 0x28c70, 10 << 2);
        write(&mut regs, 0x28ee0, 27 << 14);
        let mut scope = Scope::default();
        what_if_target_spec(&regs, Some(0), &mut Visit { at, scope: &mut scope });
        assert_eq!(test_checks(&scope, at, "draw.color.sample_fragment_match"),
            [(0, Outcome::DrawDomain(Domain::EqualSampleCounts { sample_max: 7, fragment_max: 3 }), None)]);
        for fragments in 0..=3 {
            for samples in 0..=7 {
                write(&mut regs, 0x28c74, (fragments << 15) | (samples << 12));
                let result = color_target_spec(&regs, 0);
                if samples == fragments {
                    assert_eq!(result.unwrap().samples, 1 << samples);
                } else {
                    assert_eq!(result.err(), Some(name::TARGET_MSAA_EQAA));
                }
            }
        }
    }

    #[test]
    fn target_creation_extent_uses_fabricated_device_offer_on_each_boundary() {
        super::what_if_target_extent_witnesses(&mut |_| {});
    }

    /// CB_COLORn_VIEW (row ctx-1000, ctx-0999): SLICE_MAX is bits 25:13, so bits 24 and 25 are slice bits and bits 31:30 are no field;
    /// DB_DEPTH_VIEW keeps its own layout (bits 24 and 25 are the read-only flags, SLICE_MAX_HI is 31:30).
    #[test]
    fn the_colour_view_reads_slice_max_from_bits_25_to_13_and_the_depth_view_keeps_its_own() {
        assert_eq!(color_view_slices(3 | (7 << 13)), (3, 7));
        assert_eq!(color_view_slices((0x1FFF) | (0x1FFF << 13)), (0x1FFF, 0x1FFF));
        // Bit 24 of the colour view is a SLICE_MAX bit (2^11); the depth view reads it as Z_READ_ONLY.
        assert_eq!(color_view_slices(1 << 24), (0, 1 << 11));
        assert_eq!(depth_view_slices(1 << 24), (0, 0));
        // Bits 31:30 are no colour field; the depth view takes them as SLICE_MAX_HI.
        assert_eq!(color_view_slices(3 << 30), (0, 0));
        assert_eq!(depth_view_slices(3 << 30), (0, 3 << 11));
        // The mip level (29:26) is in neither range.
        assert_eq!(color_view_slices(0xF << 26), (0, 0));
        assert_eq!(depth_view_slices(0xF << 26), (0, 0));
        // SLICE_START: 12:0 of the colour view, 10:0 plus 12:11 of the depth view (the same slices).
        assert_eq!(color_view_slices(0x1FFF).0, depth_view_slices(0x1FFF).0);
    }

    #[test]
    fn depthslice_view_decodes_each_endpoint_including_the_high_bits() {
        for slice in 0..=0x1FFF {
            let depth_end = ((slice & 0x7FF) << 13) | ((slice >> 11) << 30);
            assert_eq!(depth_target_view(depth_end, 0, 0).map(TargetView::slices), Ok((0, slice)));
            assert_eq!(depth_target_view(depth_end | slice, 0, 0).map(TargetView::slices), Ok((slice, slice)));
            let color_end = slice << 13;
            assert_eq!(color_target_view(color_end, 0, 0, 0).map(TargetView::slices), Ok((0, slice)));
            assert_eq!(color_target_view(color_end | slice, 0, 0, 0).map(TargetView::slices), Ok((slice, slice)));
        }
        for flags in 0..=3 {
            // Depth read-only state and the unused high color bits do not select another view.
            assert_eq!(depth_target_view(flags << 24, 0, 0).map(TargetView::slices), Ok((0, 0)));
            assert_eq!(color_target_view(flags << 30, 0, 0, 0).map(TargetView::slices), Ok((0, 0)));
        }
    }
}

pub(in crate::gpu::native_frame) fn color_info_addr(slot: u32) -> u32 {
    0x28C70 + 0x3C * slot
}

pub(in crate::gpu::native_frame) fn color_view_inputs(slot: u32) -> [u32; 4] {
    [0x28C60 + 0x3C * slot, 0x28E40 + 4 * slot, 0x28C6C + 0x3C * slot, 0x28EE0 + 4 * slot]
}

pub(in crate::gpu::native_frame) fn color_dcc_inputs(slot: u32) -> [u32; 2] {
    [0x28C94 + 0x3C * slot, 0x28EA0 + 4 * slot]
}

/// Colour target `slot` from CB_COLORn_*: a named refusal, or the spec. A 2D surface with a view of its first mip
/// (a 3D surface or another mip is [`name::TARGET_VIEW`]). The image has the layers the slots on this base name.
pub fn color_target_spec(regs: &Regs, slot: u32) -> Result<TargetSpec, &'static str> {
    color_target_spec_checked(regs, slot, &mut TargetChecks::<false>::default())
}

fn mapped_color_format(format: u32, number: u32, swap: u32, endian: u32) -> Result<vk::Format, &'static str> {
    mapped_color_format_with::<false>(format, number, swap, endian, None, 0, None)
}

#[inline]
fn mapped_color_format_with<const MARK: bool>(format: u32, number: u32, swap: u32, endian: u32,
    visit: Option<&mut Visit<'_>>, part: u8, raw: Option<u64>) -> Result<vk::Format, &'static str> {
    let result = admit_color_target_format(&mut rdna::seal::Evaluation::off(), format, number, swap, endian);
    target_gate::<MARK, _>(visit, CB_FORMAT, part, result, raw)
}

fn mapped_depth_format(format: u32, stencil: bool) -> Result<vk::Format, &'static str> {
    mapped_depth_format_with::<false>(format, stencil, None, None)
}

/// The bind's two format questions for one (DB_Z_INFO.FORMAT, stencil) pair, asked as the bind asks them: `None` when no surface is bound (the
/// format is never asked), else the format decision. The branch proof `covdbz3_depth_only_unmapped_unreachable` walks every pair through it.
#[cfg(test)]
pub(in crate::gpu::native_frame::images) fn depth_pair_decision(format: u32, stencil: bool) -> Option<Result<vk::Format, &'static str>> {
    admit_target_bound(&mut rdna::seal::Evaluation::off(), format, stencil).then(|| mapped_depth_format(format, stencil))
}

#[inline]
fn mapped_depth_format_with<const MARK: bool>(format: u32, stencil: bool,
    visit: Option<&mut Visit<'_>>, raw: Option<u64>) -> Result<vk::Format, &'static str> {
    let result = admit_depth_target_format(&mut rdna::seal::Evaluation::off(), format, stencil);
    target_gate::<MARK, _>(visit, DB_FORMAT, 8, result, raw)
}

// CB_COLORn_INFO.FORMAT, NUMBER_TYPE and COMP_SWAP are the joint
// operands in gfx103.json. The platform table is the sole Vulkan map.
#[inline]
fn color_target_format_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, format: u32, number: u32, swap: u32, endian: u32,
) -> Result<vk::Format, &'static str> {
    match format_table::color_plan_endian(format, number, swap, endian).map(|plan| plan.format) {
        Ok(mapped) => rdna::decide!(P, evaluation, "draw.color.bind_format.mapped", Ok(mapped)),
        Err(_) => rdna::decide!(P, evaluation, "draw.color.bind_format.unmapped", Err(name::TARGET_FORMAT)),
    }
}

#[inline]
fn admit_color_target_format<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, format: u32, number: u32, swap: u32, endian: u32,
) -> Result<vk::Format, &'static str> {
    let result = color_target_format_predicate(evaluation, format, number, swap, endian);
    rdna::consume_decision!(P, evaluation, "draw.color.bind_format.consume", result)
}

#[inline]
fn depth_target_format_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, format: u32, stencil: bool,
) -> Result<vk::Format, &'static str> {
    match format_table::depth_target_pc(format, stencil) {
        // The formats a target's planes are laid out for: the depth plane is a 2 or 4 byte element (D16, D24 as a 32-bit word, D32) and the
        // stencil plane is its own memory. S8_UINT alone (DB_Z_INFO.FORMAT 0 with stencil, covdbz4) has no depth plane: its one plane is the stencil's
        // and it maps (`depth_formats::held_with` holds it as S8_UINT or in a combined format).
        Ok(f @ (vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::S8_UINT)) => {
            rdna::decide!(P, evaluation, "draw.depth.bind_format.mapped", Ok(f))
        }
        _ if stencil => rdna::decide!(P, evaluation, "draw.depth.bind_format.unmapped_combined", Err(name::TARGET_ZS_FORMAT)),
        _ => rdna::decide!(P, evaluation, "draw.depth.bind_format.unmapped_depth", Err(name::TARGET_FORMAT)),
    }
}

#[inline]
fn admit_depth_target_format<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, format: u32, stencil: bool,
) -> Result<vk::Format, &'static str> {
    let result = depth_target_format_predicate(evaluation, format, stencil);
    rdna::consume_decision!(P, evaluation, "draw.depth.bind_format.consume", result)
}

#[inline]
fn target_bound_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, format: u32, stencil: bool,
) -> bool {
    if format != 0 || stencil {
        rdna::decide!(P, evaluation, "draw.target.bound.present", true)
    } else {
        rdna::decide!(P, evaluation, "draw.target.bound.absent", false)
    }
}

#[inline]
fn admit_target_bound<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, format: u32, stencil: bool,
) -> bool {
    let bound = target_bound_predicate(evaluation, format, stencil);
    rdna::consume_decision!(P, evaluation, "draw.target.bound.consume", bound)
}

fn color_sample_fields(attrib: u32) -> (u32, u32) {
    ((attrib >> 12) & 7, (attrib >> 15) & 3)
}

fn color_bound(info: u32) -> bool {
    color_bound_with::<false>(info, 0, None)
}

#[inline(always)]
fn color_bound_with<const MARK: bool>(info: u32, part: u8, visit: Option<&mut Visit<'_>>) -> bool {
    let bound = admit_target_bound(&mut rdna::seal::Evaluation::off(), (info >> 2) & 31, false);
    ImagePredicate::legacy_branch::<MARK>(BOUND.id(), bound, "bound", "unbound", |marker| {
        if let Some(visit) = visit { visit.image_predicate(BOUND, part, Some(u64::from(info)), BOUND.reason(), marker); }
    })
}

fn depth_bound(format: u32, stencil: bool) -> bool {
    depth_bound_with::<false>(format, stencil, None)
}

#[inline(always)]
fn depth_bound_with<const MARK: bool>(format: u32, stencil: bool, visit: Option<&mut Visit<'_>>) -> bool {
    let bound = admit_target_bound(&mut rdna::seal::Evaluation::off(), format, stencil);
    ImagePredicate::legacy_branch::<MARK>(BOUND.id(), bound, "bound", "unbound", |marker| {
        let raw = format | (u32::from(stencil) << 2);
        if let Some(visit) = visit { visit.image_predicate(BOUND, 8, Some(u64::from(raw)), BOUND.reason(), marker); }
    })
}

fn color_target_spec_checked<const OBSERVE: bool>(regs: &Regs, slot: u32, checks: &mut TargetChecks<OBSERVE>) -> Result<TargetSpec, &'static str> {
    if slot >= 8 {
        return Err(name::TARGET_UNBOUND);
    }
    let one = |slot: u32| -> Option<(u64, u32, u32, u32)> {
        let info = ctx_reg(regs, color_info_addr(slot));
        if !color_bound(info) {
            return None;
        }
        let [lo, hi, view, attrib3] = color_view_inputs(slot);
        let base = ((ctx_reg(regs, lo) as u64) << 8) | ((ctx_reg(regs, hi) as u64 & 0xFF) << 40);
        Some((base, info, ctx_reg(regs, view), (ctx_reg(regs, attrib3) & 0x1FFF) + 1))
    };
    let (base, info, view, a3_layers) = one(slot).ok_or(name::TARGET_UNBOUND)?;
    // CB_COLORn_INFO bits 1:0 are ENDIAN (Linux gc_10_3_0_sh_mask.h `CB_COLOR0_INFO__ENDIAN_MASK` 0x3): an ENDIAN is admitted where it is a
    // permutation of the format's one byte channels (`format_table::color_plan_endian`, composed with COMP_SWAP) and refused otherwise, before
    // the format is looked up.
    checks.require_field(TargetField::ColorEndian(info), name::TARGET_ENDIAN, "CB_COLOR_INFO.ENDIAN")?;
    // NUMBER_TYPE 6 (SRGB) with the 8 or 8_8 formats (CB format 1, 3): the old core's table maps them, nothing proves them.
    let format = checks.format(mapped_color_format((info >> 2) & 0x1F, (super::super::targets::slot_info(regs, slot, info) >> 8) & 7, (info >> 11) & 3, if color_endian_ok(info) { info & 3 } else { 0 }))?;
    let r = |o: u32| ctx_reg(regs, 0x28C60 + 0x3C * slot + o);
    let a2 = ctx_reg(regs, 0x28EC0 + 4 * slot);
    let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
    // The form is decided here and refused after the view and sample fields below, so every refusal that came before it still comes first.
    let shape = color_form(info, view, r(0x14), a2, a3, base);
    let view_fields = color_target_view_checked(shape.map_or(view, |s| s.view), r(0x14), a2, a3, checks)?;
    // The image must hold every slice any slot on this base views.
    // CB_COLORn_ATTRIB (0x28C74 + 0x3C n) NUM_SAMPLES bits 14:12 and NUM_FRAGMENTS bits 16:15 (AMD's gfx10.3 register database, `CB_COLOR0_ATTRIB`): each
    // the log2 of its count. One fragment per sample is plain multisampling (`MsaaLayout`: one plane per sample); more samples than fragments is EQAA,
    // whose FMASK maps them (its own mechanism). FAST_CLEAR (INFO bit 13) and COMPRESSION (bit 14) mean CMASK and FMASK bytes, not planes of samples.
    let (log_samples, log_frags) = color_sample_fields(r(0x14));
    let plain_msaa = checks.require_field(TargetField::SampleMatch(log_samples, log_frags), name::TARGET_MSAA_EQAA, "CB_COLOR_ATTRIB.NUM_SAMPLES differs from NUM_FRAGMENTS")?;
    let sw_mode = (a3 >> 14) & 0x1F;
    // DCC_ENABLE (bit 28) is the DCC plane; FAST_CLEAR (13) or COMPRESSION (14) is CMASK/FMASK metadata (`colorproof::aux_planes`). Either way the
    // guest colour bytes are the console's compressed storage, not samples: `compressed` (the start hole and the saved-image rules), while the DCC
    // plane's own rules key on `dcc` alone.
    let dcc = info & (1 << 28) != 0;
    let compressed = dcc || info & (3 << 13) != 0;
    let shape = checks.shape(shape)?;
    if OBSERVE {
        colorproof::observe_bases(regs, slot, checks, base, sw_mode, dcc)?;
    }
    let (Some(format), Some(TargetView { first, last, mip, levels }), true, Some(shape)) = (format, view_fields, plain_msaa, shape) else {
        if OBSERVE {
            colorproof::observe_overlaps(regs, slot, checks, base, dcc, None)?;
            checks.blocked("color_plane_spans", "mapped format, valid view and plain multisampling");
            checks.blocked("image_bind", "valid CB target description");
        }
        return Err(checks.first.unwrap_or(name::TARGET_VIEW));
    };
    // A volume has exactly its depth in slices (`color_form` kept SLICE_MAX inside it) and a linear row one layer: no other slot's view makes either larger.
    let layers = match shape.form {
        ColorForm::Plain => (0..8)
            .filter_map(one)
            .filter(|o| o.0 == base)
            .map(|(_, _, view, layers)| (color_view_slices(view).1 + 1).max(layers))
            .max().unwrap_or(1).max(last + 1).max(a3_layers),
        ColorForm::Volume => a3_layers,
        ColorForm::LinearRow => 1,
    };
    let height = if shape.form == ColorForm::LinearRow { 1 } else { (a2 & 0x3FFF) + 1 };
    let spec = TargetSpec { base: shape.base, format, width: ((a2 >> 14) & 0x3FFF) + 1, height, layers, slice: first, slice_count: last - first + 1, sw_mode, compressed, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1 << log_frags, mip, levels, form: shape.form, conv: DepthConv::Exact };
    // The colour plane's base and the slot's planes (colour, CMASK, FMASK, DCC) are proven as the depth target's are (`colorproof.rs`).
    if OBSERVE {
        colorproof::observe_overlaps(regs, slot, checks, base, dcc, Some(&spec))?;
        if let Some(first) = checks.first {
            checks.blocked("image_bind", "valid CB target description");
            return Err(first);
        }
    } else {
        colorproof::proven(regs, slot, &spec)?;
    }
    Ok(spec)
}

/// The depth (and stencil) target from DB_*: D16, D32, or D32 with the stencil plane.
pub fn depth_target_spec(regs: &Regs) -> Result<TargetSpec, &'static str> {
    depth_target_spec_checked(regs, &mut TargetChecks::<false>::default())
}

fn depth_target_spec_checked<const OBSERVE: bool>(regs: &Regs, checks: &mut TargetChecks<OBSERVE>) -> Result<TargetSpec, &'static str> {
    let zinfo = ctx_reg(regs, 0x28040);
    let sinfo = ctx_reg(regs, 0x28044);
    let zfmt = zinfo & 3;
    let stencil = sinfo & 1 != 0;
    if !depth_bound(zfmt, stencil) {
        return Err(name::TARGET_UNBOUND);
    }
    let format = checks.format(mapped_depth_format(zfmt, stencil))?;
    let stencil_base = ((ctx_reg(regs, 0x2804C) as u64) << 8) | ((ctx_reg(regs, 0x2806C) as u64 & 0xFF) << 40);
    let base = if zinfo & 3 != 0 { ((ctx_reg(regs, 0x28048) as u64) << 8) | ((ctx_reg(regs, 0x28068) as u64 & 0xFF) << 40) } else { stencil_base };
    let size = ctx_reg(regs, 0x2801C);
    let view_fields = depth_target_view_checked(ctx_reg(regs, 0x28008), zinfo, size, checks)?;
    let stencil_sw_mode = (sinfo >> 4) & 0x1F;
    // A stencil-only guest has no depth plane: its one plane is the stencil's and the surface's swizzle mode is the stencil's (the DB_Z_INFO
    // swizzle field of an unbound depth plane names no surface; addrlib `HwlComputeHtileInfo` takes the ds surface's own swizzle).
    let sw_mode = if zfmt != 0 { (zinfo >> 4) & 0x1F } else { stencil_sw_mode };
    // The format the device holds the guest as (`depth_formats::held`): the guest's own where it offers it. A guest no device format holds keeps
    // the guest format, and the bind stops by name (`depth_format_unoffered`, `materialize_target`).
    let (format, conv) = match format {
        Some(guest) => {
            let held = depth_formats::held(guest).unwrap_or(depth_formats::Held { format: guest, conv: DepthConv::Exact });
            (Some(held.format), held.conv)
        }
        None => (None, DepthConv::Exact),
    };
    if OBSERVE {
        depthproof::observe_bases(checks, (zfmt != 0).then_some((base, sw_mode)), stencil.then_some((stencil_base, stencil_sw_mode)))?;
    }
    let (Some(format), Some(TargetView { first: slice, last: slice_max, mip, levels })) = (format, view_fields) else {
        if OBSERVE {
            checks.blocked("depth_plane_spans", "mapped depth format and valid view");
            checks.blocked("image_bind", "valid DB target description");
        }
        return Err(checks.first.unwrap_or(name::TARGET_VIEW));
    };
    let spec = TargetSpec {
        base,
        format,
        width: (size & 0x3FFF) + 1,
        height: ((size >> 16) & 0x3FFF) + 1,
        layers: slice_max + 1,
        slice,
        slice_count: slice_max - slice + 1,
        // DB_Z_INFO bits 8:4: the swizzle mode (gfx10 layout).
        sw_mode,
        compressed: depth_htile_enabled(zinfo),
        stencil: sinfo & 1 != 0,
        stencil_base: if sinfo & 1 != 0 { stencil_base } else { 0 },
        // Linux gc_10_3_0_sh_mask.h gives TILE_STENCIL_DISABLE mask 0x20000000. Mesa gfx103.json names
        // bit 29 "TILE_SURFACE_ENABLE" in DB_Z_INFO and "TILE_STENCIL_DISABLE" in DB_STENCIL_INFO.
        // RADV radv_image_tile_stencil_disabled describes using "the entire HTILE buffer ... for depth".
        // radv_get_htile_initial_value selects HTILE_Z_UNCOMPRESSED then, and HTILE_ZS_UNCOMPRESSED for regular Z/S HTILE.
        stencil_tiled: depth_htile_enabled(zinfo) && !htile_stencil_disabled(sinfo),
        // DB_STENCIL_INFO bits 8:4: the stencil plane's own swizzle mode (Mesa gfx103.json DB_STENCIL_INFO.SW_MODE).
        stencil_sw_mode: if stencil { stencil_sw_mode } else { 0 },
        // DB_Z_INFO NUM_SAMPLES (bits 3:2, Mesa gfx103.json `DB_Z_INFO`): the log2 of the sample count.
        samples: 1 << ((zinfo >> 2) & 3),
        mip,
        levels,
        form: ColorForm::Plain,
        conv,
    };
    // Rows L1-im1-0299, 0314 and 0327: every bound plane has a base (non-zero, on its swizzle block), and the planes and the HTILE are
    // disjoint memory (`depthproof.rs`).
    if OBSERVE {
        depthproof::observe_overlaps(checks, &spec, htile_base(regs), ctx_reg(regs, 0x28ABC) & (1 << 18) != 0)?;
        if let Some(first) = checks.first {
            checks.blocked("image_bind", "valid DB target description");
            return Err(first);
        }
    } else {
        depthproof::bases_proven(&spec)?;
        depthproof::planes_disjoint(&spec, htile_base(regs), ctx_reg(regs, 0x28ABC) & (1 << 18) != 0)?;
    }
    Ok(spec)
}

// AMD gc_10_3_0_sh_mask.h: DB_Z_INFO.TILE_SURFACE_ENABLE and DB_STENCIL_INFO.TILE_STENCIL_DISABLE.
pub(in crate::gpu::native_frame) fn depth_htile_enabled(zinfo: u32) -> bool {
    zinfo & (1 << 29) != 0
}

fn htile_stencil_disabled(sinfo: u32) -> bool {
    sinfo & (1 << 29) != 0
}

/// The backing selected by an enabled HTILE binding. Mesa ac_init_gfx9_ds_surface programs its
/// base, PIPE_ALIGNED and TILE_STENCIL_DISABLE separately from the depth and stencil data bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct HtileLayout {
    pub(in crate::gpu::native_frame) base: u64,
    pub(super) pipe_aligned: bool,
    pub(super) stencil_disabled: bool,
    pub(in crate::gpu::native_frame) vrs_encoding: u8,
}

pub(in crate::gpu::native_frame) fn htile_layout(regs: &Regs, sinfo: u32) -> HtileLayout {
    HtileLayout {
        base: htile_base(regs),
        pipe_aligned: ctx_reg(regs, 0x28ABC) & (1 << 18) != 0,
        stencil_disabled: htile_stencil_disabled(sinfo),
        vrs_encoding: ((ctx_reg(regs, 0x28ABC) >> 19) & 3) as u8,
    }
}

/// What the registers of a target say about its metadata (DCC or HTILE): where it is, how big it is, and what a clear of
/// it asks for (`metaclear.rs`).
#[derive(Clone, Copy)]
pub(super) struct MetaBind {
    /// The metadata's guest base and byte size (or why the size is not proven).
    pub(super) base: u64,
    pub(super) size: Result<u64, &'static str>,
    /// The PIPE_ALIGNED bit the size rule was asked with (for the frame's text when it refuses).
    pub(super) pipe_aligned: bool,
    pub(super) kind: MetaKind,
}

impl MetaBind {
    pub(super) fn htile_layout(&self) -> Option<HtileLayout> {
        match self.kind {
            MetaKind::Htile { tile_stencil_disabled, .. } => Some(HtileLayout {
                base: self.base,
                pipe_aligned: self.pipe_aligned,
                stencil_disabled: tile_stencil_disabled,
                // htile_bind supplies a size only for non-VRS metadata.
                vrs_encoding: if self.size.is_ok() { 0 } else { u8::MAX },
            }),
            MetaKind::Dcc { .. } | MetaKind::Cmask { .. } => None,
        }
    }

    pub(super) fn depth_clear(&self, pending: &metaclear::Pending, target: &TargetSpec, layers: u32) -> Option<(metaclear::MetaFill, (u32, u32), metaclear::DepthClear)> {
        if layers < target.layers {
            return None;
        }
        let size = self.size.ok()?;
        let (metaclear::Found::Whole(fill), slices) = super::planes::find_fill(pending, self.base, size, target.layers, target.slice, target.slice_count) else { return None };
        let MetaKind::Htile { depth_bits, stencil_clear, tile_stencil_disabled } = self.kind else { return None };
        let value = metaclear::htile_clear(fill.word, depth_bits, stencil_clear, tile_stencil_disabled, target.guest_format()).ok()?;
        Some((fill, slices.unwrap_or((0, target.layers)), value))
    }

    /// The metadata bytes a write through the target can change: the metadata's own extent, or from its base on as far as any
    /// fill goes when its size is not proven. One rule for a target that binds (`meta_clear`) and one that was only noted from
    /// its registers (`ImageStore::unrun_target_write`).
    pub(super) fn void_range(&self) -> (u64, u64) {
        let origin = self.origin();
        (origin, self.size.map_or(u64::MAX, |size| origin.saturating_add(size)))
    }

    /// Where the plane's bytes start: the base of an HTILE, and for a CMASK or a DCC the block start under the base (the surface's pipe xor is in the low bits of the base register,
    /// `metaclear::plane_origin`; `COLOR_META_BLOCK` is the 4096 byte block of both planes). An aligned base is its own origin.
    pub(super) fn origin(&self) -> u64 {
        match self.kind {
            MetaKind::Htile { .. } => self.base,
            MetaKind::Dcc { .. } | MetaKind::Cmask { .. } => self.base & !(metaclear::COLOR_META_BLOCK - 1),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum MetaKind {
    Dcc {
        comp_swap: u32,
        /// CB_COLORn_CLEAR_WORD0/1.
        words: [u32; 2],
        /// Another colour slot of the same draw sits on the same DCC base with another image.
        shared: bool,
    },
    /// The CMASK plane of a multisampled colour target (`cmask_bind`): its fill word is a state of the card's tile map
    /// (`metaclear::cmask_state`), and the fast clear colour is the clear registers' (`words`, as for DCC code 0x20).
    Cmask {
        comp_swap: u32,
        /// CB_COLORn_CLEAR_WORD0/1.
        words: [u32; 2],
        /// The target's sample count.
        samples: u32,
    },
    Htile {
        /// DB_DEPTH_CLEAR (an f32's bits) and DB_STENCIL_CLEAR.
        depth_bits: u32,
        stencil_clear: u32,
        /// DB_STENCIL_INFO.TILE_STENCIL_DISABLE.
        tile_stencil_disabled: bool,
    },
}

/// A proved HTILE clear that covers exactly the layer opened by this rendering instance.
/// The pending fill is consumed only when the instance actually opens.
pub struct DepthClearJob {
    pub(super) image: vk::Image,
    pub(super) target: TargetSpec,
    pub(super) meta: MetaBind,
    pub(super) fill: metaclear::MetaFill,
    pub(super) slices: (u32, u32),
    pub(super) value: metaclear::DepthClear,
}

pub(in crate::gpu::native_frame) fn observe_target_spec(regs: &Regs, slot: Option<u32>, evidence: &mut Evidence) -> Result<TargetSpec, &'static str> {
    let mut checks = TargetChecks::observe(evidence, slot);
    let result = match slot {
        Some(slot) => color_target_spec_checked(regs, slot, &mut checks),
        None => depth_target_spec_checked(regs, &mut checks),
    };
    if let Err(name) = result { evidence.failure(name); }
    result
}

pub(in crate::gpu::native_frame) fn what_if_target_spec(regs: &Regs, slot: Option<u32>, visit: &mut Visit<'_>) {
    const SUMMARY: DrawRule = DrawRule::new("draw.target.description", "-", ADDRLIB);
    let word = |addr| target_word(regs, addr);
    if let Some(slot) = slot {
        let info = word(color_info_addr(slot));
        let bound = info.map(|info| color_bound_with::<true>(info, slot as u8, Some(visit)));
        if info.is_none() {
            let mut outcomes = 0;
            for (format, class) in [(0, "unbound"), (1, "bound")] {
                let taken = if let Some(mut evaluation) = visit.target_format_evaluation(BOUND, slot as u8, class) {
                    admit_target_bound(&mut evaluation, format, false)
                } else {
                    color_bound(format << 2)
                };
                if taken { outcomes = 0xffff_fffe; }
            }
            visit.check(BOUND, slot as u8, Outcome::Finite { encodings: 32, pass_bits: outcomes }, None);
        }
        let inspect = |visit: &mut Visit<'_>| {
            if let Some(info) = info {
                // Only the live format gate consumes mapped formats. Keep checking independent
                // fields below to explain which register operands would block a target.
                if color_endian_ok(info) {
                    let _ = mapped_color_format_with::<true>((info >> 2) & 31, (super::super::targets::slot_info(regs, slot, info) >> 8) & 7, (info >> 11) & 3, info & 3,
                        Some(visit), (slot * 32 + ((info >> 2) & 31)) as u8, Some(u64::from(info)));
                }
                let _ = color_target_spec_checked(regs, slot, &mut TargetChecks::what_if(regs, Some(slot), visit));
                let _ = target_description::<true>(regs, Some(slot), &[SUMMARY], Some(visit));
            } else {
                // One row per FORMAT encoding under FORMAT!=0. The 32 bits in each row classify
                // NUMBER_TYPE | COMP_SWAP << 3, including every unmapped combination.
                // Every operand is unknown together because all three fields
                // belong to CB_COLORn_INFO. Walk the complete domain for the
                // report. Seal just one representative at each available arm.
                let mut representatives = [None; 3];
                for format in 1..32 {
                    let mut pass_bits = 0;
                    for word in 0..32 {
                        let (number, swap) = (word & 7, word >> 3);
                        let mapped = mapped_color_format(format, number, swap, 0).is_ok();
                        let class = if mapped { 0 } else { 2 };
                        representatives[class].get_or_insert((format, number, swap));
                        pass_bits |= u64::from(mapped) << word;
                    }
                    visit.check(CB_FORMAT, (slot * 32 + format) as u8, Outcome::Finite {
                        encodings: 32, pass_bits,
                    }, None);
                }
                for (format, number, swap) in representatives.into_iter().flatten() {
                    if let Some(mut evaluation) = visit.target_format_evaluation(CB_FORMAT, slot as u8, "active_format") {
                        let _ = admit_color_target_format(&mut evaluation, format, number, swap, 0);
                    }
                }
                let mut checks = TargetChecks::what_if(regs, Some(slot), visit);
                let r = |addr| ctx_reg(regs, addr);
                checks.record_what_if(false, name::TARGET_ENDIAN, "CB_COLOR_INFO.ENDIAN");
                let _ = color_target_view_checked(r(0x28c6c + 0x3c * slot), r(0x28c74 + 0x3c * slot), r(0x28ec0 + 4 * slot), r(0x28ee0 + 4 * slot), &mut checks);
                let (log_samples, log_frags) = color_sample_fields(r(0x28c74 + 0x3c * slot));
                checks.record_what_if(log_samples == log_frags, name::TARGET_MSAA_EQAA, "CB_COLOR_ATTRIB.NUM_SAMPLES differs from NUM_FRAGMENTS");
            }
            colorproof::what_if_planes(regs, slot, visit);
        };
        match bound {
            Some(true) => inspect(visit),
            Some(false) => visit.check(SUMMARY, slot as u8, Outcome::NotApplicable("CB_COLOR_INFO.FORMAT=0"), None),
            None => visit.guarded("CB_COLOR_INFO.FORMAT!=0", inspect),
        }
    } else {
        let zfmt = word(0x28040).map(|word| word & 3);
        let stencil = word(0x28044).map(|word| word & 1 != 0);
        let bound = match (zfmt, stencil) {
            (Some(0), Some(false)) => Some(false),
            (Some(1..=3), _) | (_, Some(true)) => Some(true),
            _ => None,
        };
        let raw = zfmt.zip(stencil).map(|(zfmt, stencil)| zfmt | (u32::from(stencil) << 2));
        let bound_outcome = match (bound, zfmt, stencil) {
            (Some(bound), _, _) => Outcome::Exact(bound),
            (None, Some(0), _) => wifdraw::field(None, 2, |stencil| depth_bound(0, stencil != 0)),
            (None, None, Some(false)) => wifdraw::field(None, 4, |zfmt| depth_bound(zfmt, false)),
            _ => wifdraw::field(None, 8, |format| depth_bound(format & 3, format & 4 != 0)),
        };
        if let (Some(zfmt), Some(stencil)) = (zfmt, stencil) {
            depth_bound_with::<true>(zfmt, stencil, Some(visit));
        } else {
            for bits in 0..8 {
                let (format, has_stencil) = (bits & 3, bits & 4 != 0);
                if zfmt.is_some_and(|known| known != format) || stencil.is_some_and(|known| known != has_stencil) {
                    continue;
                }
                if let Some(mut evaluation) = visit.target_format_evaluation(BOUND, 8, "depth_selector") {
                    admit_target_bound(&mut evaluation, format, has_stencil);
                }
            }
            visit.check(BOUND, 8, bound_outcome, raw.map(u64::from));
        }
        let inspect = |visit: &mut Visit<'_>| {
            match (zfmt, stencil) {
                (Some(zfmt), Some(stencil)) => {
                    let _ = mapped_depth_format_with::<true>(zfmt, stencil, Some(visit), raw.map(u64::from));
                    let _ = depth_target_spec_checked(regs, &mut TargetChecks::what_if(regs, None, visit));
                    let _ = target_description::<true>(regs, None, &[SUMMARY], Some(visit));
                }
                _ => {
                    // Each stencil encoding retains its own refusal and the matching feasible depth encodings.
                    for s in [false, true].into_iter().filter(|s| stencil.is_none_or(|known| *s == known)) {
                        let evaluate = |visit: &mut Visit<'_>| {
                            let source = if s { name::TARGET_ZS_FORMAT } else { name::TARGET_FORMAT };
                            if !s && zfmt == Some(0) { return; }
                            for z in u32::from(!s)..4 {
                                if zfmt.is_some_and(|known| known != z) { continue; }
                                let class = if s { "depth_stencil" } else { "depth_only" };
                                if let Some(mut evaluation) = visit.target_format_evaluation(DB_FORMAT, 8, class) {
                                    let _ = admit_depth_target_format(&mut evaluation, z, s);
                                }
                            }
                            let value = zfmt.map_or_else(|| wifdraw::field_subset(if s { 0xf } else { 0xe }, |z| mapped_depth_format(z, s).is_ok()),
                                |z| Outcome::Exact(mapped_depth_format(z, s).is_ok()));
                            visit.named(DB_FORMAT, u8::from(s), value, zfmt.map(u64::from), source);
                        };
                        if stencil.is_none() {
                            visit.guarded(if s { "DB_STENCIL_INFO.FORMAT=1" } else { "DB_STENCIL_INFO.FORMAT=0" }, evaluate);
                        } else {
                            evaluate(visit);
                        }
                    }
                    let _ = depth_target_view_checked(ctx_reg(regs, 0x28008), ctx_reg(regs, 0x28040), ctx_reg(regs, 0x2801C), &mut TargetChecks::what_if(regs, None, visit));
                    depthproof::what_if_planes(regs, visit);
                }
            }
        };
        match bound {
            Some(true) => inspect(visit),
            Some(false) => visit.check(SUMMARY, 8, Outcome::NotApplicable("depth_and_stencil_unbound"), None),
            None => visit.guarded("depth_or_stencil_bound", inspect),
        }
    }
}

#[inline]
fn target_description<const MARK: bool>(regs: &Regs, slot: Option<u32>, rules: &[DrawRule], shadow: Option<&mut Visit<'_>>)
    -> Result<TargetSpec, &'static str> {
    if MARK && let Some(visit) = shadow {
        let part = slot.unwrap_or(8) as u8;
        if target_description_proved(regs, slot) {
            if let [rule] = rules {
                let row = target_description_row(*rule);
                let description = if let Some(mut evaluation) = visit.evaluation(row, target_slot(part), "target_description",
                    Provenance::Exact { facts: "proved AMD target registers and the engine's plane layout rules" },
                    0, "draw_target") {
                    admit_target_description(&mut evaluation, regs, slot)
                } else {
                    admit_target_description(&mut Evaluation::off(), regs, slot)
                };
                visit.named(*rule, part, Outcome::Exact(description.is_ok()), None, description.as_ref().err().copied().unwrap_or("-"));
                return description;
            }
        } else {
            for &rule in rules {
                visit.check(rule, part, Outcome::Unresolved("target_description_registers_unproved"), None);
            }
        }
    }
    admit_target_description(&mut Evaluation::off(), regs, slot)
}

fn target_description_row(rule: DrawRule) -> RowKey<'static> {
    if rule.id() == "draw.target.bind_description" {
        RowKey { family: "wifdraw", owner: "images/target_spec.rs::observe_target_bind", check: rule.id(),
            part: "slot or 8", prerequisite: "target requested at preflight" }
    } else {
        RowKey { family: "wifdraw", owner: "images/target_spec.rs::what_if_target_spec", check: rule.id(),
            part: "predicate part", prerequisite: "inactive target" }
    }
}

#[inline(always)]
fn target_description_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, regs: &Regs, slot: Option<u32>) -> Result<TargetSpec, &'static str> {
    let decoded = match slot {
        Some(slot) => color_target_spec(regs, slot),
        None => depth_target_spec(regs),
    };
    match decoded {
        Ok(target) => rdna::decide!(P, evaluation, "draw.target.description.accepted", Ok(target)),
        Err(why) => rdna::decide!(P, evaluation, "draw.target.description.refused", Err(why)),
    }
}

#[inline(always)]
fn admit_target_description<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, regs: &Regs, slot: Option<u32>) -> Result<TargetSpec, &'static str> {
    let target = target_description_predicate(evaluation, regs, slot);
    rdna::consume_decision!(P, evaluation, "draw.target.description.admission", target)
}

#[inline(always)]
fn descendant_route<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    result: Result<TargetSpec, &'static str>,
) -> Result<TargetSpec, &'static str> {
    match result {
        Ok(target) => rdna::decide!(P, evaluation, "draw.target.bind_descendants.enter", Ok(target)),
        Err(why) => rdna::decide!(P, evaluation, "draw.target.bind_descendants.stop", Err(why)),
    }
}

#[inline(always)]
fn admit_descendant_route<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    description: Result<TargetSpec, &'static str>,
) -> Result<TargetSpec, &'static str> {
    let target = descendant_route(evaluation, description);
    rdna::consume_decision!(P, evaluation, "draw.target.bind_descendants.consume", target)
}

#[inline(always)]
fn enter_target_descendants<const MARK: bool>(description: Result<TargetSpec, &'static str>, part: u8,
    shadow: Option<&mut Visit<'_>>, assumed: bool,
) -> Result<TargetSpec, &'static str> {
    if MARK && let Some(visit) = shadow {
        let (scenario, provenance) = if assumed {
            ("assume_target_bind", Provenance::Premise { missing: "the command reaches target binding",
                preserved: "the proved target registers and ordered command-local state" })
        } else {
            ("target_bind", Provenance::Exact { facts: "the actual native target description" })
        };
        if let Some(mut evaluation) = visit.evaluation(BIND_DESCENDANTS_ROW, scenario, target_slot(part), provenance, 0, "draw_target") {
            return admit_descendant_route(&mut evaluation, description);
        }
    }
    admit_descendant_route(&mut Evaluation::off(), description)
}

fn target_description_proved(regs: &Regs, slot: Option<u32>) -> bool {
    let proved = |addr| regs.proven_addr(addr);
    if let Some(slot) = slot {
        let [base, hi, view, a3] = color_view_inputs(slot);
        let [dcc, dcc_hi] = color_dcc_inputs(slot);
        [base, hi, view, a3, color_info_addr(slot), 0x28c74 + 0x3c * slot, 0x28ec0 + 4 * slot,
            0x28c7c + 0x3c * slot, 0x28e60 + 4 * slot, 0x28c84 + 0x3c * slot, 0x28e80 + 4 * slot, dcc, dcc_hi]
            .into_iter().all(proved)
            && (0..8).all(|other| {
                let info = color_info_addr(other);
                proved(info) && (!color_bound(ctx_reg(regs, info)) || color_view_inputs(other).into_iter().all(proved))
            })
    } else {
        [0x28008, 0x2801c, 0x28040, 0x28044, 0x28048, 0x28068, 0x2804c, 0x2806c, 0x28014, 0x28078, 0x28abc]
            .into_iter().all(proved)
    }
}

fn what_if_target_extent(req: &Request, offer: Option<&crate::gpu::offer::Offer>, samples: u32, part: u8, base: u64, visit: &mut Visit<'_>) {
    let Some(offer) = offer else {
        visit.check(create::TARGET_EXTENT, part, Outcome::Unresolved("device_extent_offer_missing"), Some(base));
        return;
    };
    // VkPhysicalDeviceLimits: maxImageDimension2D is the maximum 2D image width or height.
    let can_request_cube = samples == 1 && createinfo::cube_shape(req.cube, req.volume, req.depth, req.layers, req.width, req.height);
    if can_request_cube {
        // CreateInfo selects the cube-compatible form using the format/usage report.
        let evaluate = |visit: &mut Visit<'_>, cube| {
            let fits = create::target_extent_fits::<false>(req, offer, cube, None);
            visit.check(create::TARGET_EXTENT, part, Outcome::Exact(fits), Some(base));
        };
        visit.guarded("create_info_is_cube_compatible", |visit| evaluate(visit, true));
        visit.guarded("create_info_is_plain_2d", |visit| evaluate(visit, false));
    } else {
        let fits = req.extent_fits(offer, false);
        visit.check(create::TARGET_EXTENT, part, Outcome::Exact(fits), Some(base));
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn what_if_target_extent_witnesses(record: &mut dyn FnMut(&Scope)) {
    use crate::gpu::{offer::{Offer, Report}, native_frame::{compute::At, issue::allwhy::what_if::wifdraw::test_checks}};
    let req = Request { format: vk::Format::R8G8B8A8_UNORM, volume: false, cube: false,
        width: 373, height: 181, depth: 1, levels: 1, layers: 17, target: false };
    let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
    for (dimension, layers, pass) in [(373, 17, true), (372, 17, false), (373, 16, false), (374, 18, true)] {
        let mut report = Report::everything();
        report.limits.max_image_dimension_2d = dimension;
        report.limits.max_image_array_layers = layers;
        let offer = Offer::from_report(report);
        let mut scope = Scope::default();
        assert_eq!(req.extent_fits(&offer, false), pass);
        what_if_target_extent(&req, Some(&offer), 1, 1, 0x1000, &mut Visit { at, scope: &mut scope });
        assert_eq!(test_checks(&scope, at, "draw.target.creation_extent_offer"), [(1, Outcome::Exact(pass), Some(0x1000))]);
        record(&scope);
    }
}

const HELD: DrawRule = DrawRule::new("draw.target.held_incarnation", "-", "command-time bound surface ledger");
const HELD_ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: "images/target_spec.rs::observe_target_bind",
    check: "draw.target.held_incarnation", part: "slot or 8", prerequisite: "command-time attachment identity" };
const SAVED_ROW: RowKey<'static> = RowKey { family: "wifdraw", owner: "images/target_spec.rs::target_with_clear",
    check: "draw.target.saved_compressed_color", part: "color slot or depth plane", prerequisite: "applicable target bind descendant" };
const LAYOUT: DrawRule = DrawRule::new("draw.depth.bind_layout", "-", ADDRLIB);
const REBIND: DrawRule = DrawRule::new("draw.depth.rebind_preflight", "-", ADDRLIB);
const PLANES: DrawRule = DrawRule::new("draw.depth.bound_plane", "-", ADDRLIB);
const GROW: DrawRule = DrawRule::new("draw.depth.resize_preflight", "-", ADDRLIB);
const IMPORT_LAYOUT: DrawRule = DrawRule::new("draw.depth.import_layout_resize", "-", ADDRLIB);

const STENCIL_BACKING: DrawRule = DrawRule::new("draw.target.stencil_backing", "-", ADDRLIB);
const TARGET_BIND_OWNER: &str = "images/target_spec.rs::observe_target_bind";

fn depth_target_candidate<'a>(visit: &'a mut Visit<'_>, rule: DrawRule, part: &'static str,
    prerequisite: &'static str, scenario: &'static str, class: &'static str,
) -> Option<Evaluation<'a, rdna::seal::On>> {
    visit.evaluation(RowKey { family: "wifdraw", owner: TARGET_BIND_OWNER, check: rule.id(), part, prerequisite },
        scenario, class, Provenance::Premise { missing: "the proposed depth bind reaches this validation",
            preserved: "the decoded DB target and the current image-store layout, if held" }, 0, "depth_target_bind")
}

#[inline(always)]
fn target_stencil_backing<const MARK: bool>(regs: &Regs, t: &TargetSpec, shadow: Option<&mut Visit<'_>>, conditional: bool) -> Result<Option<GuestRange>, &'static str> {
    if MARK && t.stencil && let Some(visit) = shadow {
        let row = RowKey { family: "wifdraw", owner: "images/target_spec.rs::bind_depth_with",
            check: "draw.target.stencil_backing", part: "color slot or depth plane", prerequisite: "applicable target bind descendant" };
        let (scenario, provenance) = if conditional { ("assume_stencil_backing", Provenance::Premise {
            missing: "the draw reaches binding of the active stencil plane",
            preserved: "active stencil format, swizzle, layers and byte base from the command registers",
        }) } else { ("stencil_backing", Provenance::Exact {
            facts: "active stencil format, swizzle, layers and byte base from the command registers",
        }) };
        let result = if let Some(mut evaluation) = visit.evaluation(row, scenario, "stencil", provenance, 0, "depth_target_bind") {
            admit_stencil_backing(&mut evaluation, regs, t)
        } else {
            admit_stencil_backing(&mut Evaluation::off(), regs, t)
        };
        visit.named(STENCIL_BACKING, 8, Outcome::Exact(result.is_ok()), Some(t.stencil_base), result.err().unwrap_or("-"));
        return result;
    }
    admit_stencil_backing(&mut Evaluation::off(), regs, t)
}

#[inline(always)]
fn stencil_backing_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, regs: &Regs, t: &TargetSpec) -> Result<Option<GuestRange>, &'static str> {
    if !t.stencil { return Ok(None); }
    match stencil_bytes(t, ctx_reg(regs, 0x28044), t.stencil_base) {
        Ok(range) => rdna::decide!(P, evaluation, "draw.target.stencil_backing.proved", Ok(Some(range))),
        Err(why) => rdna::decide!(P, evaluation, "draw.target.stencil_backing.unproved", Err(why)),
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_stencil_backing<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    regs: &Regs, t: &TargetSpec,
) -> Result<Option<GuestRange>, &'static str> {
    let stencil = stencil_backing_predicate(evaluation, regs, t);
    rdna::consume_decision!(P, evaluation, "draw.target.stencil_backing.admission", stencil)
}

#[inline(always)]
fn target_depth_layout<const MARK: bool>(t: &TargetSpec, meta: Option<&MetaBind>, stencil: Result<Option<GuestRange>, &'static str>,
    shadow: Option<&mut Visit<'_>>) -> Result<DepthLayout, &'static str> {
    if MARK && let Some(visit) = shadow {
        let result = if let Some(mut evaluation) = depth_target_candidate(visit, LAYOUT, "8", "DB target layout and active stencil plane",
            "assume_depth_layout", "db_layout") {
            admit_target_layout(&mut evaluation, t, meta, stencil)
        } else {
            admit_target_layout(&mut Evaluation::off(), t, meta, stencil)
        };
        visit.named(LAYOUT, 8, Outcome::Exact(result.is_ok()), Some(t.base), result.err().unwrap_or("-"));
        return result;
    }
    admit_target_layout(&mut Evaluation::off(), t, meta, stencil)
}

#[inline(always)]
fn target_layout_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, t: &TargetSpec,
    meta: Option<&MetaBind>, stencil: Result<Option<GuestRange>, &'static str>,
) -> Result<DepthLayout, &'static str> {
    let plane = stencil?;
    match DepthLayout::for_target(t, meta, plane) {
        Ok(layout) => rdna::decide!(P, evaluation, "draw.depth.bind_layout.proved", Ok(layout)),
        Err(why) => rdna::decide!(P, evaluation, "draw.depth.bind_layout.unproved", Err(why)),
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_target_layout<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, t: &TargetSpec,
    meta: Option<&MetaBind>, stencil: Result<Option<GuestRange>, &'static str>,
) -> Result<DepthLayout, &'static str> {
    let layout = target_layout_predicate(evaluation, t, meta, stencil);
    rdna::consume_decision!(P, evaluation, "draw.depth.bind_layout.admission", layout)
}

#[inline(always)]
fn target_rebind_layout<const MARK: bool>(e: &Entry, layout: DepthLayout, base: u64, shadow: Option<&mut Visit<'_>>, diag: &impl ImageDiagnostics) -> Result<(), &'static str> {
    if MARK && let Some(visit) = shadow {
        let result = if let Some(mut evaluation) = depth_target_candidate(visit, REBIND, "color slot or depth plane",
            "applicable target bind descendant", "assume_depth_rebind", "held_depth") {
            admit_target_rebind(&mut evaluation, e, layout, diag)
        } else {
            admit_target_rebind(&mut Evaluation::off(), e, layout, diag)
        };
        visit.named(REBIND, 8, Outcome::Exact(result.is_ok()), Some(base), result.err().unwrap_or("-"));
        return result;
    }
    admit_target_rebind(&mut Evaluation::off(), e, layout, diag)
}

#[inline(always)]
fn target_rebind_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, e: &Entry, next: DepthLayout, diag: &impl ImageDiagnostics) -> Result<(), &'static str> {
    let Some(held) = e.depth_layout else {
        return rdna::decide!(P, evaluation, "draw.depth.rebind.layout_missing", Err(name::TARGET_DEPTH_LAYOUT_CHANGED));
    };
    if let Err(why) = held.check_rebind_with(next, diag) {
        return rdna::decide!(P, evaluation, "draw.depth.rebind.layout_changed", Err(why));
    }
    rdna::decide!(P, evaluation, "draw.depth.rebind.layout_compatible", Ok(()))
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_target_rebind<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    e: &Entry, next: DepthLayout, diag: &impl ImageDiagnostics,
) -> Result<(), &'static str> {
    let result = target_rebind_predicate(evaluation, e, next, diag);
    rdna::consume_decision!(P, evaluation, "draw.depth.rebind.admission", result)
}

#[inline(always)]
fn target_bound_plane<const MARK: bool>(e: &Entry, plane: DsPlane, base: u64, shadow: Option<&mut Visit<'_>>) -> Result<(), &'static str> {
    if MARK && let Some(visit) = shadow {
        let stencil = plane == DsPlane::Stencil;
        let result = if let Some(mut evaluation) = depth_target_candidate(visit, PLANES, "0 or 1",
            "held DB image and matched active plane", "assume_bound_plane", if stencil { "stencil" } else { "depth" }) {
            admit_target_bound_plane(&mut evaluation, e, plane)
        } else {
            admit_target_bound_plane(&mut Evaluation::off(), e, plane)
        };
        visit.named(PLANES, u8::from(stencil), Outcome::Exact(result.is_ok()), Some(base), result.err().unwrap_or("-"));
        return result;
    }
    admit_target_bound_plane(&mut Evaluation::off(), e, plane)
}

#[inline(always)]
fn target_plane_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, e: &Entry, plane: DsPlane) -> Result<(), &'static str> {
    if let Err(why) = e.checked_plane(plane, e.image, (0, 1), (0, e.layers)) {
        return rdna::decide!(P, evaluation, "draw.depth.bound_plane.unproved", Err(why));
    }
    rdna::decide!(P, evaluation, "draw.depth.bound_plane.proved", Ok(()))
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_target_bound_plane<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    e: &Entry, plane: DsPlane,
) -> Result<(), &'static str> {
    let result = target_plane_predicate(evaluation, e, plane);
    rdna::consume_decision!(P, evaluation, "draw.depth.bound_plane.admission", result)
}

#[inline(always)]
fn target_import_layout<const MARK: bool>(layout: DepthLayout, layers: u32, shadow: Option<&mut Visit<'_>>) -> Result<DepthLayout, &'static str> {
    if MARK && let Some(visit) = shadow {
        let result = if let Some(mut evaluation) = depth_target_candidate(visit, IMPORT_LAYOUT, "8",
            "depth target and known layers", "assume_import_resize", "depth_import_layers") {
            admit_target_import_layout(&mut evaluation, layout, layers)
        } else {
            admit_target_import_layout(&mut Evaluation::off(), layout, layers)
        };
        visit.named(IMPORT_LAYOUT, 8, Outcome::Exact(result.is_ok()), Some(u64::from(layers)), result.err().unwrap_or("-"));
        return result;
    }
    admit_target_import_layout(&mut Evaluation::off(), layout, layers)
}

#[inline(always)]
fn target_import_layout_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, layout: DepthLayout,
    layers: u32,
) -> Result<DepthLayout, &'static str> {
    match layout.resized(layers) {
        Ok(resized) => rdna::decide!(P, evaluation, "draw.depth.import_layout.proved", Ok(resized)),
        Err(why) => rdna::decide!(P, evaluation, "draw.depth.import_layout.unproved", Err(why)),
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_target_import_layout<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    layout: DepthLayout, layers: u32,
) -> Result<DepthLayout, &'static str> {
    let result = target_import_layout_predicate(evaluation, layout, layers);
    rdna::consume_decision!(P, evaluation, "draw.depth.import_layout.admission", result)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    #[inline(always)]
    fn target_growth<const MARK: bool>(&self, base: u64, layers: u32, remake: bool, rec: &dyn Recorder,
        has_pattern: impl FnOnce() -> bool, shadow: Option<&mut Visit<'_>>, assumed: bool) -> Result<Option<DepthLayout>, &'static str> {
        if MARK && let Some(visit) = shadow {
            let row = RowKey { family: "wifdraw", owner: TARGET_BIND_OWNER, check: GROW.id(),
                part: "8", prerequisite: "held depth needs more layers or sample-location recreation" };
            let generation = self.active.surfaces.get(&base).map_or(0, |entry| entry.image.as_raw());
            let (scenario, provenance) = if assumed {
                ("assume_depth_resize", Provenance::Premise { missing: "the held depth target reaches resize",
                    preserved: "current DB layout, target layers, sample-location choice and recorder history" })
            } else {
                ("depth_resize", Provenance::Device { offer: 0,
                    observation: "the actual recorder and held depth image at the resize preflight" })
            };
            let growth = if let Some(mut evaluation) = visit.resource_evaluation(row, scenario, "depth_resize",
                provenance, generation, 0, "draw_target") {
                self.admit_preflight_growth(&mut evaluation, base, layers, remake, rec, has_pattern)
            } else {
                self.preflight_growth_with(base, layers, remake, rec, has_pattern)
            };
            visit.named(GROW, 8, Outcome::Exact(growth.is_ok()), Some(base), growth.err().unwrap_or("-"));
            return growth;
        }
        self.preflight_growth_with(base, layers, remake, rec, has_pattern)
    }

    #[inline(always)]
    fn held_target<const MARK: bool>(&self, base: u64, part: u8, shadow: Option<&mut Visit<'_>>) -> Option<&Entry> {
        if MARK && let Some(visit) = shadow {
            // This preflight assumes the decoded attachment reaches binding.
            // The lookup still uses the command-local store without a substitute.
            let entry = if let Some(mut evaluation) = visit.evaluation(HELD_ROW, target_slot(part), "target_base",
                Provenance::Premise { missing: "the draw reaches attachment binding",
                    preserved: "decoded target base and command-local image store" },
                0, "draw_target") {
                self.admit_held_target(&mut evaluation, base)
            } else {
                self.admit_held_target(&mut Evaluation::off(), base)
            };
            visit.check(HELD, part, Outcome::Selector { taken: entry.is_some(), route: "existing_target_incarnation" }, Some(base));
            return entry;
        }
        self.admit_held_target(&mut Evaluation::off(), base)
    }

    #[inline(always)]
    fn held_target_predicate<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, base: u64) -> Option<&Entry> {
        match self.active.surfaces.get(&base) {
            Some(entry) => rdna::decide!(P, evaluation, "draw.target.held.present", Some(entry)),
            None => rdna::decide!(P, evaluation, "draw.target.held.absent", None),
        }
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame::images) fn admit_held_target<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, base: u64) -> Option<&Entry> {
        let held = self.held_target_predicate(evaluation, base);
        rdna::consume_decision!(P, evaluation, "draw.target.held.admission", held)
    }

    #[inline(always)]
    fn create_target<const MARK: bool>(&mut self, io: &mut Io<'_>, plan: Plan, unproven: Option<bool>, plain_attachment: bool, mut shadow: Option<&mut Visit<'_>>, part: u8)
        -> Result<(), &'static str> {
        const MAKE: DrawRule = DrawRule::new("draw.target.create_or_restore", "-", TARGET_VK);
        let base = plan.base;
        if MARK && let Some(visit) = shadow.as_deref_mut() {
            let row = RowKey { family: "wifdraw", owner: "images/target_spec.rs::target_with_clear",
                check: MAKE.id(), part: "color slot or depth plane", prerequisite: "applicable target bind descendant" };
            let result = visit.with_target_evaluation(row, target_slot(part), "create_target",
                Provenance::Exact { facts: "actual target allocation plan and any parked predecessor" }, 0, 0,
                (self, io, plan),
                |evaluation, visit, (images, io, plan)| images.admit_create_reshaped::<MARK, _>(evaluation, io, plan, unproven, plain_attachment, Some((part, visit))),
                |visit, (images, io, plan)| images.admit_create_reshaped::<MARK, _>(&mut Evaluation::off(), io, plan, unproven, plain_attachment, Some((part, visit))));
            visit.named(MAKE, part, Outcome::Exact(result.is_ok()), Some(base), result.err().unwrap_or("-"));
            return result;
        }
        self.admit_create_reshaped::<false, _>(&mut Evaluation::off(), io, plan, unproven, plain_attachment, None)
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(super) fn observe_target_bind(&self, arena: &dyn Arena, rec: &dyn Recorder, regs: &Regs, slot: Option<u32>, locations: Option<bool>, evidence: &mut Evidence, mut shadow: Option<&mut Visit<'_>>) {
        const SPEC: DrawRule = DrawRule::new("draw.target.bind_description", "-", ADDRLIB);
        let part = slot.unwrap_or(8) as u8;
        let observed = observe_target_spec(regs, slot, evidence);
        let description = if let Some(visit) = &mut shadow {
            if !target_description_proved(regs, slot) {
                // The decoded description can use unwritten replay defaults. Those values
                // may help census, but they cannot prove any bind descendant.
                visit.check(SPEC, part, Outcome::Unresolved("target_description_registers_unproved"), None);
                shadow = None;
                observed
            } else {
                target_description::<true>(regs, slot, &[SPEC], Some(visit))
            }
        } else {
            observed
        };
        let Ok(t) = enter_target_descendants::<true>(description, part, shadow.as_deref_mut(), true) else { return; };
        let layers = t.store_layers();
        let held = self.held_target::<true>(t.base, part, shadow.as_deref_mut());
        // The bind in the native order (`finish_depth_bind`, `finish_color_bind`, `materialize_target`): the depth layout, the held depth
        // image's rebind and bound planes, the import layout and plane imports, the growth, the creation, then the target's refill. The
        // first refusal is the native stop (`NativeStop`); a later step is the research pass's: its refusals are research lines and its
        // survey rows are never sealed (`path_proved`).
        let mut stop = NativeStop::default();
        if slot.is_none() {
            let stencil = target_stencil_backing::<true>(regs, &t, shadow.as_deref_mut(), true);
            let meta = t.compressed.then(|| htile_bind(regs, &t));
            let layout = target_depth_layout::<true>(&t, meta.as_ref(), stencil, shadow.as_deref_mut());
            match layout {
                Ok(layout) => {
                    let mut path_proved = true;
                    let layers = self.facts(t.base).filter(|f| holds_depth_plane(f, &t)).map_or(t.layers, |f| t.layers.max(f.layers));
                    let held_depth = held.filter(|e| e.made == Made::Depth);
                    if let Some(e) = held_depth {
                        if let Some(visit) = &mut shadow {
                            path_proved = target_rebind_layout::<true>(e, layout, t.base, Some(visit), &NoDiag::default()).is_ok();
                        }
                        match e.depth_layout {
                            Some(held) => held.observe_rebind(layout, &mut stop, evidence),
                            None => stop.refuse(evidence, name::TARGET_DEPTH_LAYOUT_CHANGED, None),
                        }
                        path_proved &= stop.at().is_none();
                        for plane in [t.has_depth().then_some(DsPlane::Depth), t.stencil.then_some(DsPlane::Stencil)].into_iter().flatten() {
                            let visit = if path_proved { shadow.as_deref_mut() } else { None };
                            let bound = target_bound_plane::<true>(e, plane, t.base, visit);
                            if let Err(n) = bound {
                                path_proved = false;
                                stop.refuse(evidence, n, None);
                            }
                        }
                    } else if let Some(visit) = &mut shadow {
                        visit.check(REBIND, part, Outcome::NotApplicable("no_held_depth_incarnation"), Some(t.base));
                    }
                    let visit = if path_proved { shadow.as_deref_mut() } else { None };
                    let resized = target_import_layout::<true>(layout, layers, visit);
                    match resized {
                        Ok(layout) => {
                            let visit = if path_proved { shadow.as_deref_mut() } else { None };
                            if stop.nested(evidence, |evidence| self.observe_preflight_imports(&t, layout, evidence, visit)) {
                                path_proved = false;
                            }
                        }
                        Err(n) => {
                            path_proved = false;
                            stop.refuse(evidence, n, None);
                            evidence.unevaluated("depth_target:import_layout_extent");
                        }
                    }
                    if let Some(e) = held_depth {
                        let remake = e.samples > 1 && !e.locations && locations == Some(true);
                        let missing_locations = e.samples > 1 && !e.locations && locations.is_none();
                        // The bind's own remake for the attachment feedback loop (`materialize_target`): the same growth preflight, `locations` unchanged.
                        let feedback_remake = e.feedback == Feedback::Asked;
                        if e.layers < t.layers || remake || feedback_remake {
                            let visit = if path_proved && layout.resized(layers).is_ok() { shadow.as_deref_mut() } else { None };
                            let growth = self.target_growth::<true>(t.base, t.layers.max(e.layers), remake, rec, || locations == Some(true), visit, true);
                            if let Err(n) = growth {
                                stop.refuse(evidence, n, None);
                            }
                        } else if let Some(visit) = &mut shadow {
                            let outcome = if missing_locations { Outcome::Unresolved("depth_sample_location_choice_absent") }
                                else { Outcome::NotApplicable("held_depth_has_required_shape") };
                            visit.check(GROW, part, outcome, Some(t.base));
                        }
                    }
                }
                Err(name) => {
                    stop.refuse(evidence, name, None);
                    evidence.unevaluated("depth_target:plane_import_and_rebind");
                }
            }
        }
        if held.is_none() {
            let work = super::super::issue::allwhy::ImageWork::Target(slot);
            let volume = t.form == ColorForm::Volume;
            let req = Request { format: t.format, volume, cube: false, width: t.width, height: t.height, depth: if volume { t.layers } else { 1 }, levels: t.levels, layers: t.image_layers(), target: volume };
            if let Some(visit) = &mut shadow {
                if stop.at().is_none() {
                    what_if_target_extent(&req, crate::gpu::offer::current(), t.samples, part, t.base, visit);
                } else {
                    visit.check(create::TARGET_EXTENT, part, Outcome::Unresolved("earlier_target_predicate_refused"), Some(t.base));
                }
            }
            if slot.is_some() || t.samples == 1 || locations.is_some() {
                let wants_twin = D::WHAT_IF && self.srgb_views.srgb_family.contains(&t.base);
                stop.nested(evidence, |evidence| self.observe_create_request(&req, t.samples, locations.unwrap_or(false), wants_twin, work, evidence));
            } else {
                evidence.unevaluated("depth_target_create:sample_locations");
            }
            evidence.image_pending(work, ImageCheck::TargetMemoryBind);
            evidence.image_pending(work, ImageCheck::TargetInitialContents);
            if let Some(visit) = &mut shadow {
                let why = if stop.at().is_none() { "native_image_allocation_or_bind_result_not_attempted" } else { "earlier_target_predicate_refused" };
                visit.check(CREATE, part, Outcome::Unresolved(why), Some(t.base));
            }
        } else if let Some(visit) = &mut shadow {
            visit.check(CREATE, part, Outcome::NotApplicable("held_incarnation_available_at_preflight"), Some(t.base));
        }
        // The target's refill is the bind's last step (`target_refill` after `target_with_clear`).
        stop.nested(evidence, |evidence| self.observe_refill_view_with(arena, t.base, (t.mip, t.mip), layers, false, evidence, shadow.as_deref_mut().map(|visit| (visit, part))));
    }

}

impl DepthClearJob {
    pub(in crate::gpu::native_frame) fn load(&self) -> super::super::targets::DepthLoad {
        super::super::targets::DepthLoad { depth: Some(self.value.depth.to_bits()), stencil: self.value.stencil }
    }

    pub(super) fn region(&self) -> ImageRegion {
        let mut aspects = vk::ImageAspectFlags::DEPTH;
        if self.value.stencil.is_some() { aspects |= vk::ImageAspectFlags::STENCIL; }
        ImageRegion { base: self.target.base, image: self.image, aspect: aspects.as_raw(), levels: (self.target.mip, 1),
            layers: self.slices, rect: None, samples: None }
    }
}

/// A single DCC fill that can initialize a colour attachment at rendering begin.
#[derive(Clone, Copy)]
pub struct ColorClearJob {
    image: vk::Image,
    target: TargetSpec,
    range: (u64, u64),
    fill: metaclear::MetaFill,
    layers: (u32, u32),
    bits: [u32; 4],
    /// CB_COLORn_CLEAR_WORD0/1 in force at the bind when the fill is a register clear (DCC code 0x20): what the colour was taken from.
    register_words: Option<[u32; 2]>,
    /// CB_COLORn_INFO's component swap (with the DCC bits as `MetaKind::Dcc` carries it) the words were packed for (`RegisterClear`).
    comp_swap: u32,
}

impl ColorClearJob {
    pub(super) fn overlaps(&self, lo: u64, hi: u64) -> bool {
        self.range.0 < hi && lo < self.range.1
    }

    pub(in crate::gpu::native_frame) fn bits(&self) -> [u32; 4] {
        self.bits
    }

    fn region(&self) -> ImageRegion {
        // The DCC fill clears the metadata of every level of its layers (`dcc_size_chain`): the region is the whole chain.
        ImageRegion { base: self.target.base, image: self.image, aspect: vk::ImageAspectFlags::COLOR.as_raw(),
            levels: (0, self.target.levels), layers: self.layers, rect: None, samples: None }
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) enum ColorClearCheck {
    Incarnation,
    Fill,
    Refill,
    ColorOverlap((u64, u64)),
    DepthOverlap((u64, u64)),
}

impl ColorClearCheck {
    pub(in crate::gpu::native_frame::images) fn row(self) -> RowKey<'static> {
        let check = match self {
            Self::Incarnation => "draw.clear.color_incarnation",
            Self::Fill => "draw.clear.color_fill",
            Self::Refill => "draw.clear.color_refill",
            Self::ColorOverlap(_) => "draw.clear.color_claims_disjoint",
            Self::DepthOverlap(_) => return RowKey { family: "wifdraw", owner: "images/target_spec.rs::observe_clear_claims",
                check: "draw.clear.color_depth_claims_disjoint", part: "predicate part", prerequisite: "DCC and HTILE claims in same pass" },
        };
        RowKey { family: "wifdraw", owner: "images/target_spec.rs::check_color_clears", check,
            part: "claim occurrence", prerequisite: "candidate DCC claim" }
    }
}

#[inline(always)]
fn saved_target_color_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena,
    t: &TargetSpec, made: Made, no_fill: bool,
) -> bool {
    // (The old core's saved image records are 2D arrays: a volume's or a linear row's start is its guest bytes, never a saved record.)
    if made != Made::Depth && t.form == ColorForm::Plain && no_fill && saved_whole(arena, made, true, t.base, t.format, t.width, t.height, t.layers, 1, 1).is_some() {
        rdna::decide!(P, evaluation, "draw.target.saved_color.available", true)
    } else {
        rdna::decide!(P, evaluation, "draw.target.saved_color.unavailable", false)
    }
}

#[inline(always)]
fn admit_saved_target_color<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena,
    t: &TargetSpec, made: Made, no_fill: bool,
) -> bool {
    let saved = saved_target_color_predicate(evaluation, arena, t, made, no_fill);
    rdna::consume_decision!(P, evaluation, "draw.target.saved_color.admission", saved)
}

/// The family of the image a bind of `t` asks for (`target_with_clear`, `reshape_of`).
fn bind_family(t: &TargetSpec) -> Family {
    let volume = t.form == ColorForm::Volume;
    Family { format: t.format, width: t.width, height: t.height, volume_depth: volume.then_some(t.layers), levels: t.levels, sw_mode: t.sw_mode, repack: false, samples: t.samples }
}

/// A stale held image is never a source. A differently sized color write
/// can proceed only by constructing a new, initially unproven image.
fn replaces_held_view(held: &HeldShape, asked: Family, parked: &[(Family, bool)]) -> bool {
    let shape = AskedShape { family: asked, stencil: false, plane_of_held: false, write: true };
    matches!(reshape_of(held, &shape, parked), Reshape::Replace(_) | Reshape::New { .. })
}

#[cfg(test)]
mod reshape_meta_tests {
    use super::*;

    #[test]
    fn smaller_dynamic_resolution_bind_replaces_held_view_and_same_family_keeps_it() {
        let family = Family { format: vk::Format::R16G16B16A16_SFLOAT, width: 2560, height: 1440,
            volume_depth: None, levels: 1, sw_mode: 27, repack: false, samples: 1 };
        let smaller = Family { width: 1152, height: 648, ..family };
        let mut held = HeldShape { family, stencil: false, wrote: true, recorded: true };
        assert!(replaces_held_view(&held, smaller, &[]));
        assert!(replaces_held_view(&held, smaller, &[(smaller, true)]));
        assert!(!replaces_held_view(&held, family, &[]));
        held.wrote = false;
        assert!(!replaces_held_view(&held, smaller, &[(smaller, false)]));
        held.stencil = true;
        assert!(!replaces_held_view(&held, smaller, &[]));
    }
}

pub(super) const COLOR_CLEAR_CHANGED: &str = "color_attachment_clear_changed_before_recording";
/// The graphics recording selected for an attachment clear could not open.
pub(super) const COLOR_CLEAR_QUEUE: &str = "color_attachment_clear_graphics_queue";
pub(super) const COLOR_CLEAR_MSAA_STORAGE_UNOFFERED: &str = "color_clear_msaa_storage_unoffered";
pub(super) const COLOR_CLEAR_MSAA_VIEW_UNOFFERED: &str = "color_clear_msaa_uint_view_unoffered";
pub(super) const COLOR_CLEAR_MSAA_PIPELINE: &str = "color_clear_msaa_pipeline_unavailable";

use crate::gpu::native_frame::resource as recorded;
use super::super::draw::color_pass::{AttachmentReplacement, attachment_store_bytes};

/// A detached attachment and its exact output declaration. The draw reserves
/// these runs, records all exports and publishes its receipt set together.
#[must_use]
pub(crate) struct ColorReplacement {
    pub(in crate::gpu::native_frame::images) entry: Entry,
    previous: Option<vk::Image>,
    pub declaration: recorded::WriteDeclaration,
    pub backing: Vec<recorded::Backing>,
    metadata: Option<GuestRange>,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(crate) fn stage_color_replacement(
        &mut self, arena: &dyn Arena, regs: &Regs, slot: u32,
        op: recorded::Operation, overwrite: Must,
    ) -> Result<Option<ColorReplacement>, &'static str> {
        use recorded::{Coverage, Resource};
        let target = target_description::<false>(regs, Some(slot), &[], None)?;
        if self.active.surfaces.get(&target.base).is_some_and(|entry| {
            family_of(entry) == bind_family(&target) && entry.layers == target.layers
        }) {
            return Ok(None);
        }
        let extent = target.level_extent();
        let whole = Must::Rect { rect: (0, 0, extent.0, extent.1), extent };
        if !(overwrite == whole || overwrite == Must::Whole) {
            // Partial coverage must follow the normal load or genuine
            // initialization path. Do not suppress its refill.
            return Ok(None);
        }
        if target.form != ColorForm::Plain || target.mip != 0 || target.levels != 1
            || target.samples != 1 || target.store_layers() != (0, target.layers)
        {
            return Ok(None);
        }
        let desc = target_desc(&target, false)?;
        let layout = target_layout(&target, &desc).map_err(|why| why.name())?;
        let plane = GuestRange {
            base: target.base,
            len: layout.slice_size.checked_mul(u64::from(target.layers)).ok_or(name::SURFACE_ALIAS)?,
        };
        let range = recorded::Region { resource: Resource::Host, bytes: plane, rect: None, z: None, samples: None };
        let previous_owner = self.color_replacement_owner(plane)?;
        if arena.non_resident(plane) {
            return Err(hole::ARENA_GAP);
        }
        let backing = self.resource_backing(arena, range)?;
        let mut previous = None;
        for &run in &backing {
            self.contents.ledger.history.visit_backed(run, &mut |version| {
                if let Resource::Image { id, .. } = version.region.resource {
                    previous.get_or_insert(id);
                }
                Ok(())
            })?;
        }
        let Some(previous) = previous else { return Ok(None) };
        let metadata = if target.compressed {
            let meta = dcc_bind(regs, slot, &target);
            let bytes = GuestRange { base: meta.base, len: meta.size.map_err(|_| metaclear::name::EXTENT_UNPROVEN)? };
            recorded::checked_end(bytes)?;
            let runs = self.resource_backing(arena, recorded::Region { bytes, ..range })?;
            for &plane_run in &backing {
                for &meta_run in &runs {
                    if plane_run.overlaps(meta_run)? {
                        return Err("resource_clear_metadata_alias");
                    }
                }
            }
            Some(bytes)
        } else { None };
        let plan = Plan {
            base: target.base, format: target.format, width: target.width, height: target.height,
            levels: target.levels, layers: target.layers, sw_mode: target.sw_mode, cube: false,
            volume: false, depth: 1, samples: target.samples, made: Made::Color,
            slice_extent: Some(layout.slice_size), layout: Ok(layout), start_hole: None,
            stencil_hole: false, depth_layout: None, stencil_plane: None, view: None,
            dcc_saved: false, dcc_clear: None, skip_layers: 0, locations: false,
        };
        let (entry, reach) = self.make_empty_color_lifetime(plan, Purpose::Color, metadata.as_slice().into())?;
        let declaration = recorded::WriteDeclaration {
            op, output: slot, usage: Use::Color, reach, load: Coverage::None, overwrite: Coverage::Whole,
        };
        match Self::plan_color_replacement(self.image_content_history(), previous, &declaration) {
            Ok(recorded::ViewDecision::NewLifetime) => Ok(Some(ColorReplacement {
                entry, previous: previous_owner, declaration, backing, metadata,
            })),
            decision => {
                self.bury(entry);
                Err(decision.err().unwrap_or("color_attachment_load_unproven"))
            }
        }
    }

    pub(in crate::gpu::native_frame) fn bind_proved_color_output(
        &mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(CoverRect, u32)>,
        op: recorded::Operation, proof: AttachmentReplacement,
    ) -> Result<(Surface, Option<ColorClearJob>), &'static str> {
        use recorded::Resource;
        if let Some(staged) = self.stage_color_replacement(io.arena, regs, slot, op, Must::Whole)? {
            let result = (|| {
                let Resource::Image { id, surface, .. } = staged.declaration.reach.resource else { unreachable!() };
                let layout = self.image_content_history().layout(id, surface.aspect)?;
                if proof.declaration(op, id, layout, surface)? != staged.declaration {
                    return Err("draw_attachment_replacement_changed");
                }
                Ok(surface)
            })();
            match result {
                Ok(surface) => {
                    self.color_replacements.push(staged);
                    return Ok((surface, None));
                }
                Err(why) => {
                    self.discard_color_replacement(staged);
                    return Err(why);
                }
            }
        }
        let target = target_description::<false>(regs, Some(slot), &[], None)?;
        let compatible = self.active.surfaces.get(&target.base).is_some_and(|entry| {
            family_of(entry) == bind_family(&target) && entry.layers == target.layers
        });
        let (surface, clear) = if compatible {
            self.bind_color_with_output(io, regs, slot, begin, op, proof)?
        } else {
            self.bind_color(io, regs, slot, begin)?
        };
        Ok((self.register_bound_surface(surface)?, clear))
    }

    pub(in crate::gpu::native_frame) fn validate_recorded_color_replacements(
        &self, op: recorded::Operation, writes: &[recorded::RecordedWrite],
    ) -> Result<(), &'static str> {
        if !writes.iter().any(|write| write.declaration().usage == Use::Color) {
            return Ok(());
        }
        let mut owners = std::collections::BTreeSet::new();
        for staged in self.color_replacements.iter().filter(|item| item.declaration.op.at == op.at) {
            self.validate_color_replacement(staged)?;
            if !owners.insert(staged.declaration.reach.bytes.base) {
                return Err("publication_overlapping_outputs");
            }
            let declaration = recorded::WriteDeclaration { op, ..staged.declaration };
            // The bytes the texels occupy must hold this draw's whole stores (allocation padding is no store, and another
            // image's live version over it is not cut: `AliasInvalidation::resident_stores`). A layout this cannot prove
            // needs the whole run, as before.
            let recorded::Resource::Image { id, surface, .. } = declaration.reach.resource else { unreachable!() };
            let texels = attachment_store_bytes(self.image_content_history().layout(id, surface.aspect)?, declaration.reach)?;
            for &run in &staged.backing {
                let span = super::alias::run_bytes(run);
                let span_end = recorded::checked_end(span)?;
                let mut needed = Vec::new();
                match &texels {
                    Some(texels) => for &texel in texels {
                        let (base, end) = (span.base.max(texel.base), span_end.min(recorded::checked_end(texel)?));
                        if base < end { needed.push((base, end)); }
                    },
                    None => needed.push((span.base, span_end)),
                }
                let mut stored = Vec::new();
                for write in writes {
                    let bytes = write.store().region.bytes;
                    if write.declaration() == &declaration && write.store().overwrite == recorded::Coverage::Whole
                        && run.clip(bytes).is_ok_and(|clip| write.backing() == clip)
                    {
                        stored.push((bytes.base, recorded::checked_end(bytes)?));
                    }
                }
                stored.sort_unstable();
                for (base, end) in needed {
                    let mut at = base;
                    for &(lo, hi) in &stored {
                        if lo <= at && hi > at { at = hi.min(end); }
                        if at == end { break; }
                    }
                    if at != end {
                        return Err("color_attachment_receipt_missing");
                    }
                }
            }
        }
        Ok(())
    }

    pub(in crate::gpu::native_frame) fn publish_recorded_images(
        &mut self, op: recorded::Operation, writes: recorded::VerifiedWrites<'_>,
        cuts: &[recorded::Invalidation], ids: &mut Vec<recorded::VersionId>,
        before_install: impl FnOnce() -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let replace_color = self.color_replacements.iter().any(|item| item.declaration.op.at == op.at)
            && writes.pieces().iter().any(|write| write.declaration().usage == Use::Color);
        // Bind the same live CPU history as the normal resource publisher.
        self.resource_history();
        if replace_color {
            self.validate_recorded_color_replacements(op, writes.pieces())?;
        }
        let history = &mut self.contents.ledger.history;
        let plan = history.prepare_publication(&writes, cuts)?;
        if replace_color {
            for staged in self.color_replacements.iter().filter(|item| item.declaration.op.at == op.at) {
                let declaration = recorded::WriteDeclaration { op, ..staged.declaration };
                history.validate_color_receipt(&plan, &writes, declaration, &staged.backing)?;
            }
        }
        before_install()?;
        history.install_publication(writes, plan, ids);
        if !replace_color {
            return Ok(());
        }
        while let Some(index) = self.color_replacements.iter().position(|item| item.declaration.op.at == op.at) {
            let staged = self.color_replacements.swap_remove(index);
            self.install_color_replacement(staged);
        }
        Ok(())
    }

    pub(in crate::gpu::native_frame) fn cancel_recorded_color_replacements(&mut self, at: compute::At) {
        while let Some(index) = self.color_replacements.iter().position(|item| item.declaration.op.at == at) {
            let staged = self.color_replacements.swap_remove(index);
            self.discard_color_replacement(staged);
        }
    }

    /// Check again in the publisher's commit lock before it cuts any prior
    /// versions. All staged attachments are checked before publishing any.
    pub(crate) fn validate_color_replacement(
        &self, replacement: &ColorReplacement,
    ) -> Result<(), &'static str> {
        if self.color_replacement_owner(replacement.declaration.reach.bytes)? != replacement.previous {
            return Err("resource_version_changed");
        }
        Ok(())
    }

    fn install_color_replacement(&mut self, replacement: ColorReplacement) {
        let ColorReplacement { entry, declaration, metadata, .. } = replacement;
        let recorded::Resource::Image { surface, span, .. } = declaration.reach.resource else { unreachable!() };
        self.note_initialized_color(entry, surface.base);
        let base = surface.base;
        if let Some(bytes) = metadata {
            self.meta_note_dcc(base, bytes.base, bytes.len);
            self.meta_writes_note(bytes.base, bytes.base + bytes.len);
            self.note_compression(base, true);
        }
        self.remember(surface, true);
        let extent = (surface.extent.width, surface.extent.height);
        let rect = (0, 0, extent.0, extent.1);
        self.mark_written_cover_with(base, span.lo, span.hi, (span.first, span.count), Must::Rect { rect, extent }, true);
    }

    pub(crate) fn discard_color_replacement(&mut self, replacement: ColorReplacement) {
        self.bury(replacement.entry);
    }
}

#[cfg(test)]
mod publication_tests {
    use super::*;
    use crate::gpu::native_frame::{detile::SurfaceDesc, issue::seam::RangeMark, resource as proof};
    use std::mem::ManuallyDrop;

    fn stage(store: &mut NativeImages, op: proof::Operation, base: u64, output: u32)
        -> (proof::WriteDeclaration, proof::Backing, vk::Image)
    {
        let layout = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 56, width: 64, height: 64, levels: 1, slices: 1, linear_pitch: None,
        }).unwrap();
        let mut entry = super::super::alias::tests::entry(base, layout.clone(), 1, 1, Made::Color);
        let mut owner = super::super::alias::tests::entry(base, layout.clone(), 1, 1, Made::Color);
        let old_image = vk::Image::from_raw(101 + u64::from(output));
        owner.image = old_image;
        store.surf_insert(base, owner);
        entry.image = vk::Image::from_raw(201 + u64::from(output));
        entry.width = 64;
        entry.height = 64;
        let surface = Surface {
            base, image: entry.image, view: vk::ImageView::from_raw(entry.image.as_raw()),
            format: entry.format, extent: vk::Extent3D { width: 64, height: 64, depth: 1 },
            aspect: entry.aspect, image_aspect: entry.aspect,
        };
        let bytes = GuestRange { base, len: layout.slice_size };
        let id = store.resource_history().register(surface.image, None, Arc::new(proof::ImageLayout {
            format: surface.format, aspect: surface.aspect, extent: surface.extent,
            layers: 1, samples: 1, stride: layout.slice_size, plane: bytes,
            layout: Arc::new(layout), metadata: Arc::from([]),
        })).unwrap();
        store.bind_resource_view(id, surface).unwrap();
        let region = proof::Region {
            resource: proof::Resource::Image { id, surface, span: Span { base, lo: 0, hi: 0, first: 0, count: 1 } },
            bytes, rect: None, z: None, samples: None,
        };
        let declaration = proof::WriteDeclaration {
            op, output, usage: Use::Color, reach: region, load: proof::Coverage::None, overwrite: proof::Coverage::Whole,
        };
        let backing = proof::Backing {
            allocation: base,
            storage: proof::Storage::Owned { bytes, offset: 0, lifetime: 1 },
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 },
            watch: 0,
        };
        store.color_replacements.push(ColorReplacement {
            entry, previous: Some(old_image), declaration, backing: vec![backing], metadata: None,
        });
        (declaration, backing, old_image)
    }

    #[test]
    fn n23sp1b_invalid_second_color_keeps_both_owners_history_and_receipts() {
        // The fake handles model ownership without creating or destroying Vulkan objects.
        let mut store = ManuallyDrop::new(NativeImages::new());
        let op = proof::Operation {
            at: compute::At { queue: 0, submit: 1, seq: 1, packet: 4 },
            batch: proof::Batch { timeline: proof::Timeline::Queue(0), value: 1 },
            recording: 1, ordinal: 0,
        };
        let (a, ar, old_a) = stage(&mut store, op, 0x1000_0000, 0);
        let (b, br, old_b) = stage(&mut store, op, 0x2000_0000, 1);
        let write = |declaration: proof::WriteDeclaration, run, content| proof::RecordedWrite::fixture(
            declaration, run, proof::Store {
                region: declaration.reach, overwrite: proof::Coverage::Whole, content, origin: None,
            });
        let mut writes = vec![write(a, ar, proof::Content::Native), write(b, br, proof::Content::Unknown("fixture_color_unknown"))];
        let mut ids = vec![proof::VersionId(90)];
        let verified = proof::VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap();
        assert_eq!(store.publish_recorded_images(op, verified, &[], &mut ids, || Ok(())), Err("fixture_color_unknown"));
        assert_eq!(store.color_replacement_owner(a.reach.bytes), Ok(Some(old_a)));
        assert_eq!(store.color_replacement_owner(b.reach.bytes), Ok(Some(old_b)));
        assert_eq!(store.color_replacements.len(), 2);
        assert_eq!(ids, [proof::VersionId(90)]);
        assert_eq!(writes.len(), 2);
        let reader = proof::Access::Gpu { op: proof::Operation { ordinal: 1, ..op }, usage: Use::Read };
        store.image_content_history().inspect(a.reach, &[ar], reader, &mut |_, evidence| {
            assert!(matches!(evidence, proof::Evidence::Missing("read_before_write")));
            Ok(())
        }).unwrap();

        writes[1] = write(b, br, proof::Content::Native);
        let verified = proof::VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap();
        store.publish_recorded_images(op, verified, &[], &mut ids, || Ok(())).unwrap();
        assert!(writes.is_empty());
        assert!(store.color_replacements.is_empty());
        assert_eq!(ids, [proof::VersionId(90), proof::VersionId(1), proof::VersionId(2)]);
        for (declaration, raw) in [(a, 201), (b, 202)] {
            assert_eq!(store.active.surfaces[&declaration.reach.bytes.base].image, vk::Image::from_raw(raw));
        }
    }
}



impl<D: ImageDiagnostics> NativeImages<D> {
    pub(super) fn bind_color(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(CoverRect, u32)>) -> Result<(Surface, Option<ColorClearJob>), &'static str> {
        self.bind_color_with::<false>(io, regs, slot, begin, None)
    }

    pub(crate) fn bind_color_with_output(
        &mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(CoverRect, u32)>,
        op: recorded::Operation, output: AttachmentReplacement,
    ) -> Result<(Surface, Option<ColorClearJob>), &'static str> {
        self.finish_color_bind::<false, _>(&mut Evaluation::off(), io, regs, slot, begin, None, Some((op, output)))
    }

    pub(super) fn bind_color_with<const WHAT_IF: bool>(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(CoverRect, u32)>, mut shadow: Option<&mut Visit<'_>>) -> Result<(Surface, Option<ColorClearJob>), &'static str> {
        if WHAT_IF && let Some(visit) = &mut shadow {
            let result = visit.with_target_evaluation(COLOR_BIND_ROW, "target_bind", target_slot(slot as u8),
                Provenance::Exact { facts: "proved color registers, the image ledger and the ordered native bind" }, 0, 0,
                (self, io),
                |evaluation, visit, (images, io)| images.admit_color_bind::<WHAT_IF, _>(evaluation, io, regs, slot, begin, Some(visit)),
                |visit, (images, io)| images.admit_color_bind::<WHAT_IF, _>(&mut Evaluation::off(), io, regs, slot, begin, Some(visit)));
            visit.named(COLOR_BIND, slot as u8, Outcome::Exact(result.is_ok()), None, result.as_ref().err().copied().unwrap_or("-"));
            return result;
        }
        self.admit_color_bind::<WHAT_IF, _>(&mut Evaluation::off(), io, regs, slot, begin, shadow)
    }

    #[inline(always)]
    fn admit_color_bind<const WHAT_IF: bool, P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(CoverRect, u32)>, shadow: Option<&mut Visit<'_>>,
    ) -> Result<(Surface, Option<ColorClearJob>), &'static str> {
        let result = self.finish_color_bind::<WHAT_IF, P>(evaluation, io, regs, slot, begin, shadow, None);
        rdna::consume_decision!(P, evaluation, "draw.target.color_bind.consume", result)
    }

    fn prepare_color_metadata(&mut self, regs: &Regs, slot: u32, target: &TargetSpec, clearing: Option<MetaBind>) -> Result<Option<MetaBind>, &'static str> {
        self.refresh_carried_meta();
        if self.has_stale_carried_meta() {
            let stale = self.stale_held_meta(target.base).err();
            if let Some(why) = stale {
                let can_replace = target.compressed
                    && self.active.surfaces.get(&target.base).is_some_and(|e| e.aspect == vk::ImageAspectFlags::COLOR)
                    && self.reshape_facts(target.base).is_some_and(|(held, parked)| {
                        replaces_held_view(&held, bind_family(target), &parked)
                    });
                if !can_replace {
                    self.probe_stale_color(regs, target, slot, clearing.as_ref().map(MetaBind::void_range), "held");
                    return Err(why);
                }
            }
            if let Some(meta) = clearing {
                let (lo, hi) = meta.void_range();
                if let Err(why) = self.stale_carried_meta(lo, hi) {
                    self.probe_stale_color(regs, target, slot, Some((lo, hi)), "incoming");
                    return Err(why);
                }
            }
            if let Some(why) = stale {
                let meta = dcc_bind(regs, slot, target);
                // Hold the original association until the new image exists.
                // Unbounded incoming metadata cannot establish independence.
                if !matches!(meta.size, Ok(size) if size > 0 && meta.base.checked_add(size).is_some()) {
                    return Err(why);
                }
                let (lo, hi) = meta.void_range();
                self.stale_carried_meta(lo, hi)?;
                self.refills.meta_writes.probe_note(lo, hi, "color-bind", Some(target.base));
                self.meta_writes_note(lo, hi);
                return Ok(Some(meta));
            }
        }
        // The surface does not keep where its DCC lies: the engine's knowledge of its metadata (`metastate.rs`, ALIAS-12) learns it here.
        if target.compressed {
            let meta = dcc_bind(regs, slot, target);
            if let Ok(size) = meta.size {
                self.meta_note_dcc(target.base, meta.base, size);
            }
            // The draws through the bind change the keys: the game's memory no longer holds them (`images/dcckeys.rs`).
            let (first, end) = meta.void_range();
            self.refills.meta_writes.probe_note(first, end, "color-bind", Some(target.base));
            self.meta_writes_note(first, end);
        }
        Ok(None)
    }

    fn finish_color_bind<const WHAT_IF: bool, P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, regs: &Regs, slot: u32, begin: Option<(CoverRect, u32)>, mut shadow: Option<&mut Visit<'_>>,
        output: Option<(recorded::Operation, AttachmentReplacement)>,
    ) -> Result<(Surface, Option<ColorClearJob>), &'static str> {
        let stand_before = if D::ENABLED { self.stand.notes.len() } else { 0 };
        let description = target_description::<false>(regs, Some(slot), &[], None);
        let target = match enter_target_descendants::<WHAT_IF>(description, slot as u8, shadow.as_deref_mut(), false) {
            Ok(target) => target,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.color_bind.description_refused", Err(why)),
        };
        // A colour target's DCC metadata clear is applied after materialization (`color_clear_job_with` below): its pending
        // fill gives the target's first contents, so the contents question asks no producer under it. WhatIf only.
        let clearing = color_clear_meta(regs, slot, &target);
        let colour_clear = clearing.filter(|_| WHAT_IF);
        let contents = self.prepare_color_metadata(regs, slot, &target, clearing).and_then(|replacement| {
            let base = target.base;
            let result = self.target_with_clear::<WHAT_IF>(io, target, Made::Color, None, None, false,
                shadow.as_deref_mut(), slot as u8, colour_clear, replacement.is_some())?;
            if let Some(meta) = replacement && let Ok(size) = meta.size {
                self.meta_note_dcc(base, meta.base, size);
            }
            Ok(result)
        });
        let (surface, _) = match contents {
            Ok(target) => target,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.color_bind.contents_refused", Err(why)),
        };
        let layers = target.store_layers();
        self.note_compression(surface.base, target.compressed);
        let mut deferred = None;
        // CMASK and FMASK planes (FAST_CLEAR or COMPRESSION): a pending fill that reaches one changed the card's samples. The CMASK of a
        // target with no DCC is the clearing plane below (`color_clear_meta`); the planes this takes are the ones no clear job covers.
        // The pieces that map samples to other samples are gathered through the map (`samplemap.rs`), in live play and in the strict replay alike.
        let mut gathers = if self.refills.meta.is_empty() { Vec::new() } else { self.meta_aux_pending(regs, slot, &target) };
        if let Some(meta) = clearing.filter(|m| matches!(m.kind, MetaKind::Cmask { .. }) && !self.refills.meta.is_empty()) {
            gathers.extend(self.meta_cmask_unchanged(regs, slot, &target, &meta));
        }
        self.record_sample_gathers(io, slot, &target, gathers);
        if let Some(meta) = clearing {
            if let Some(watch) = &mut self.refills.refill.watch {
                let (lo, hi) = meta.void_range();
                watch.push(RefillUse::ColorMeta { lo, hi });
            }
            let job = self.color_clear_job_with::<WHAT_IF>(regs, slot, target, surface.image, meta, shadow.as_deref_mut());
            if WHAT_IF && let Some(visit) = &mut shadow {
                if let Ok(job) = &job {
                    visit.check(CLEAR_JOB, 8 + slot as u8, Outcome::Selector { taken: job.is_some(), route: "dcc_metadata_clear_available" }, Some(target.base));
                }
            }
            let failure = 'record: {
                match job {
                    Ok(Some(clear)) => {
                        // The fill is a recorded guest buffer producer. On live queues the
                        // recorder attaches its submission dependency before the native clear.
                        let bytes = GuestRange { base: clear.range.0, len: clear.range.1 - clear.range.0 };
                        let source = match target_fill_placement::<WHAT_IF>(io.arena, bytes, slot as u8, shadow.as_deref_mut()) {
                            Ok(source) => source,
                            Err(why) => return rdna::decide!(P, evaluation, "draw.target.color_bind.fill_refused", Err(why)),
                        };
                        io.rec.buffer_use(source, Use::Read);
                        // The replay recorder inherits Recorder::failed = None.
                        // A live submission failure still stops the native bind here.
                        if let Some(why) = io.rec.failed() {
                            return Err(why);
                        }
                        // The DCC fill clears every level of the chain (`dcc_size_chain`); a loadOp CLEAR of the one bound level would clear only
                        // that level, so a chain is cleared by the transfer below, whole (`e.levels`).
                        let begin = begin.filter(|_| target.levels == 1);
                        let full = (0, 0, target.width, target.height);
                        let refill_owed = || self.refill_view_owed(target.base, (target.mip, target.mip), clear.layers);
                        const DEFER: DrawRule = DrawRule::new("draw.target.color_clear_deferred", "-", TARGET_VK);
                        let defer = if WHAT_IF && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                            visit.exact_guard_evaluation(DEFER.id(), 0, COLOR_CLEAR_SLOTS.get(slot as usize).copied())
                        }) {
                            admit_color_clear_deferral(&mut evaluation, begin, full, target.slice, clear.layers, refill_owed)
                        } else {
                            admit_color_clear_deferral(&mut rdna::seal::Evaluation::off(), begin, full, target.slice, clear.layers, refill_owed)
                        };
                        if WHAT_IF && let Some(visit) = &mut shadow {
                            visit.check(DEFER, slot as u8, Outcome::Selector {
                                taken: defer, route: "full_area_clear_without_refill",
                            }, Some(target.base));
                        }
                        if defer {
                            deferred = Some(clear);
                        } else {
                            let e = &self.active.surfaces[&target.base];
                            let range = vk::ImageSubresourceRange { aspect_mask: e.aspect, base_mip_level: 0, level_count: e.levels,
                                base_array_layer: clear.layers.0, layer_count: clear.layers.1 };
                            let value = vk::ClearColorValue { uint32: clear.bits };
                            if let Err(why) = self.record_target_color_clear(io, target.base, e.image, range, value, clear.range, clear.fill) {
                                break 'record Some(why);
                            }
                            if D::WHAT_IF && let Some(mut log) = io.rec.writer_log().and_then(|w| w.recorded(None)) {
                                self.publish_color_clear(&mut log, &clear, None);
                            }
                            self.take_color_clear(&clear);
                            self.complete_color_clear(clear, None);
                        }
                    }
                    Ok(None) => {}
                    // A fill of some of the metadata's blocks clears the pixels of those blocks (`partclear.rs`); what it cannot place is the named hole.
                    Err(why) => {
                        let why = if why == metaclear::name::FILL_PARTIAL {
                            match self.partial_meta_clear(io, regs, slot, &target, meta) {
                                Ok(()) => None,
                                // A DCC fill whose clear cannot be recorded refuses the bind by the recorder's own name (a lost device, a ring that is full, or a
                                // recorder that hands out no command buffer): the fill stays pending for the next bind. Live, a null command buffer always comes with
                                // the recorder's own `failed()` name, so `COLOR_CLEAR_CHANGED` from a null buffer is only seen on a test recorder.
                                Err(super::partclear::PartialClearError::Recording(why)) if matches!(meta.kind, MetaKind::Dcc { .. }) => {
                                    break 'record Some(why);
                                }
                                Err(error) => Some(error.reason()),
                            }
                        } else {
                            Some(why)
                        };
                        let (lo, hi) = meta.void_range();
                        self.refills.meta.take(lo, hi);
                        if let Some(why) = why {
                            let e = self.active.surfaces.get_mut(&target.base).expect("bound colour target");
                            e.created_holes = true;
                            if !e.pending.iter().any(|n| n == why) {
                                e.pending.push(why.to_string());
                            }
                            self.contents.ledger.discard_cover(target.base);
                        }
                    }
                }
                None
            };
            if let Some(why) = failure {
                return rdna::decide!(P, evaluation, "draw.target.color_bind.clear_refused", Err(why));
            }
        } else if WHAT_IF && let Some(visit) = &mut shadow {
            visit.check(CLEAR_JOB, slot as u8, Outcome::NotApplicable("color_target_uncompressed"), Some(target.base));
        }
        if self.initialization_at.is_some() && target.format == vk::Format::R16G16B16A16_SFLOAT
            && !target.compressed && target.mip == 0 && self.refill_view_owed(surface.base, (0, 0), layers)
        {
            self.register_bound_surface(surface)?;
        }
        let output = output.and_then(|(op, proof)| {
            // The last registered view of this image may belong to a sampler
            // or another mip. The attachment declaration uses the actual bind.
            let surface = self.register_bound_surface(surface).ok()?;
            let history = self.image_content_history();
            let id = history.identity(surface).ok()?;
            let layout = history.layout(id, surface.aspect).ok()?;
            let output = proof.declaration(op, id, layout, surface).ok()?;
            let recorded::Resource::Image { span, .. } = output.reach.resource else { return None };
            (output.output == slot && span.lo == target.mip && (span.first, span.count) == layers).then_some(output)
        });
        let refill = if let Some(output) = output {
            self.refill_color_declaration(io, &output)
        } else {
            self.target_refill::<WHAT_IF>(io, surface.base, target.mip, layers, slot as u8, shadow)
        };
        // Unit N2c, G487 carry: a refill refused for bytes with two homes does not skip the draw. The refill carries the refusals it raises itself
        // (`refill.rs`: the layer sync owed, the fill route's fallback); one that still reaches here is counted `stand_in:two_homes_owed` and the target is
        // bound as it is, its cells read from the memory as it stands. Strict, run-all stand-ins and replays keep the refusal below.
        let refill = match refill {
            Err(why) if why == name::IMAGE_TWO_HOMES && self.carrying() => {
                self.stand_note(super::create::TWO_HOMES_OWED, surface.base, name::IMAGE_TWO_HOMES);
                Ok(())
            }
            other => other,
        };
        if let Err(why) = refill {
            if why == name::IMAGE_TWO_HOMES && self.refills.meta_writes.probing_dcc() && self.contents.ledger.home_trace_active() {
                use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
                static REPORTS: AtomicUsize = AtomicUsize::new(0);
                if REPORTS.load(Relaxed) < 24 && REPORTS.fetch_add(1, Relaxed) < 24 {
                    // A render area and MRT masks alone cannot prove full overwrite.
                    let cmd = crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd);
                    let raw = |addr| (ctx_reg(regs, addr), regs.proven_addr(addr));
                    let db_render = raw(0x28000);
                    let db_depth = raw(0x28800);
                    let db_shader = raw(0x2880c);
                    let col_format = raw(0x28714);
                    let clip = raw(0x28810);
                    let vs_out = raw(0x2881c);
                    crate::info!("NFRAME LIVE home_color {cmd} base={:#x} slot={slot} extent={}x{} mip={} layers={layers:?} begin={begin:?} target_mask={:08x} shader_mask={:08x} blend={:08x} control={:08x} db_render_word_proven={db_render:x?} db_depth_word_proven={db_depth:x?} db_shader_word_proven={db_shader:x?} col_format_word_proven={col_format:x?} clip_word_proven={clip:x?} vs_out_word_proven={vs_out:x?}",
                        surface.base, target.width, target.height, target.mip, ctx_reg(regs, 0x28238), ctx_reg(regs, 0x2823c),
                        ctx_reg(regs, 0x28780 + 4 * slot), ctx_reg(regs, 0x28808));
                }
            }
            return rdna::decide!(P, evaluation, "draw.target.color_bind.refill_refused", Err(why));
        }
        if D::ENABLED {
            self.note_bind(stand_before, || true, || super::super::issue::allwhy::ImageWork::Target(Some(slot)));
        }
        rdna::decide!(P, evaluation, "draw.target.color_bind.bound", Ok((surface, deferred)))
    }

    /// The recorder may split or fail while establishing the source dependency and destination layout.
    pub(super) fn record_target_color_clear(&mut self, io: &mut Io<'_>, base: u64, image: vk::Image, range: vk::ImageSubresourceRange,
        value: vk::ClearColorValue, bytes: (u64, u64), fill: metaclear::MetaFill,
    ) -> Result<(), &'static str> {
        io.rec.image_use(image, range.aspect_mask, Use::TransferDst);
        let cmd = io.rec.cmd();
        if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(COLOR_CLEAR_CHANGED)) {
            return Err(why);
        }
        self.refresh_carried_meta();
        if self.has_stale_carried_meta() {
            self.stale_carried_meta(bytes.0, bytes.1)?;
            self.stale_held_meta(base)?;
        }
        if self.refills.meta.find(bytes.0, bytes.1) != metaclear::Found::Whole(fill) {
            return Err(COLOR_CLEAR_CHANGED);
        }
        // Vulkan Clear Commands: the same value is written to all samples.
        io.rec.clear_color_image(cmd, image, range, value);
        Ok(())
    }

    pub(super) fn color_clear_job(&self, regs: &Regs, slot: u32, target: TargetSpec, image: vk::Image, meta: MetaBind) -> Result<Option<ColorClearJob>, &'static str> {
        self.color_clear_job_with::<false>(regs, slot, target, image, meta, None)
    }

    #[inline]
    fn color_clear_job_with<const MARK: bool>(&self, regs: &Regs, slot: u32, target: TargetSpec, image: vk::Image, meta: MetaBind,
        shadow: Option<&mut Visit<'_>>) -> Result<Option<ColorClearJob>, &'static str> {
        if MARK && let Some(visit) = shadow {
            let result = if let Some(mut evaluation) = visit.resource_evaluation(CLEAR_JOB_ROW, "color_clear_job", target_slot(slot as u8),
                Provenance::Exact { facts: "held target, pending metadata fill and clear registers" }, image.as_raw(), 0, "draw_target") {
                self.admit_color_clear_job(&mut evaluation, regs, slot, target, image, meta)
            } else {
                self.admit_color_clear_job(&mut Evaluation::off(), regs, slot, target, image, meta)
            };
            visit.named(CLEAR_JOB, slot as u8, Outcome::Exact(result.is_ok()), Some(target.base), result.as_ref().err().copied().unwrap_or("-"));
            return result;
        }
        self.admit_color_clear_job(&mut Evaluation::off(), regs, slot, target, image, meta)
    }

    #[inline(always)]
    fn admit_color_clear_job<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        regs: &Regs, slot: u32, target: TargetSpec, image: vk::Image, meta: MetaBind,
    ) -> Result<Option<ColorClearJob>, &'static str> {
        let job = self.plan_color_clear(evaluation, regs, slot, target, image, meta);
        rdna::consume_decision!(P, evaluation, "draw.target.color_clear_job.consume", job)
    }

    fn plan_color_clear<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, regs: &Regs, slot: u32, target: TargetSpec, image: vk::Image, meta: MetaBind) -> Result<Option<ColorClearJob>, &'static str> {
        let (lo, hi) = meta.void_range();
        if self.refills.meta.find(lo, hi) == metaclear::Found::None {
            return rdna::decide!(P, evaluation, "draw.target.color_clear_job.no_pending_fill", Ok(None));
        }
        let size = match meta.size {
            Ok(size) => size,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.color_clear_job.metadata_size", Err(why)),
        };
        if lo.checked_add(size) != Some(hi) || self.active.surfaces[&target.base].layers != target.layers {
            return rdna::decide!(P, evaluation, "draw.target.color_clear_job.extent", Err(metaclear::name::EXTENT_UNPROVEN));
        }
        let (found, slices) = super::planes::find_fill(&self.refills.meta, lo, size, target.layers, target.slice, target.slice_count);
        let fill = match found {
            metaclear::Found::Whole(fill) => fill,
            metaclear::Found::Partial(_) => return rdna::decide!(P, evaluation, "draw.target.color_clear_job.partial_fill", Err(metaclear::name::FILL_PARTIAL)),
            // The same full range was found above. find_fill only
            // replaces a partial result with a proven whole slice run.
            metaclear::Found::None => return Ok(None),
        };
        // The fill word's meaning: DCC's byte table (`metaclear::dcc_code`), or the CMASK plane's tile-map nibble (`metaclear::cmask_state`),
        // where only the clear registers' fast clear is a clear and every other state is a named hole.
        let coded = match meta.kind {
            MetaKind::Dcc { comp_swap, words, shared } => {
                if shared {
                    return rdna::decide!(P, evaluation, "draw.target.color_clear_job.shared", Err(metaclear::name::DCC_SHARED_UNRESOLVED));
                }
                // The format table and AMD's DCC byte table are applied by dcc_clear.
                metaclear::dcc_code(fill.word).map(|code| (comp_swap, words, code))
            }
            MetaKind::Cmask { comp_swap, words, samples } => match metaclear::cmask_state(fill.word, samples) {
                Ok(metaclear::CmaskState::ColorClearReg) => Ok((comp_swap, words, metaclear::DccCode::Register)),
                // The colours stay as they are in memory: no clear (the bind takes the fill, `meta_cmask_unchanged`).
                Ok(metaclear::CmaskState::Uncompressed { .. }) => return Ok(None),
                // Every logical sample reads physical sample 0, with no clear of the colour beside it: no clear, the samples are gathered from sample 0
                // (`meta_cmask_unchanged`, `samplemap.rs`).
                Ok(metaclear::CmaskState::Fmask0ColorExpanded) => return Ok(None),
                // A word whose nibbles differ is a fill of tiles in different states: the pixels of the tiles each nibble is for are cleared, gathered or left
                // as they are, as a fill of part of the plane (`partclear.rs`, addrlib's CMASK pattern table).
                Err(metaclear::name::CMASK_FMASK_FILL_UNMODELED) => Err(metaclear::name::FILL_PARTIAL),
                Err(why) => Err(why),
            },
            // Both callers obtain this metadata from `color_clear_meta`.
            MetaKind::Htile { .. } => return Err(metaclear::name::EXTENT_UNPROVEN),
        };
        let (comp_swap, words, code) = match coded {
            Ok(coded) => coded,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.color_clear_job.code", Err(why)),
        };
        let word0 = 0x28C8C + 0x3C * slot;
        let words = proven_clear_words(regs, slot, target.format, words);
        let value = match metaclear::dcc_clear(code, target.format, comp_swap, words) {
            Ok(value) => value,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.color_clear_job.value", Err(why)),
        };
        let layers = slices.unwrap_or((0, target.layers));
        let range = if slices.is_none() {
            (lo, hi)
        } else {
            match slice_run(lo, size, target.layers, layers.0, layers.1) {
                Some(range) => range,
                // find_fill returned these slices only after checking this
                // same range calculation with the same geometry.
                None => return Err(metaclear::name::EXTENT_UNPROVEN),
            }
        };
        rdna::decide!(P, evaluation, "draw.target.color_clear_job.selected", Ok(Some(ColorClearJob { image, target, range, fill, layers, bits: unsafe { value.uint32 }, comp_swap,
            register_words: (code == metaclear::DccCode::Register).then(|| [ctx_reg(regs, word0), ctx_reg(regs, word0 + 4)]) })))
    }

    pub(super) fn survey_color_load(&self, regs: &Regs, slot: u32, layers: u32, area: CoverRect) -> Option<Vec<Hole>> {
        let t = color_target_spec(regs, slot).ok()?;
        let e = self.active.surfaces.get(&t.base)?;
        if (e.format, e.width, e.height, e.samples) != (t.format, t.width, t.height, t.samples) {
            return None;
        }
        let last = e.last?;
        // The surface of the draw's own level: its extent is that level's (the last bound surface may be another level's).
        let (width, height) = t.level_extent();
        let surface = Surface { extent: vk::Extent3D { width, height, depth: 1 }, ..last };
        // A volume is one layer of the store, whatever its slices (`TargetSpec::store_layers`).
        let (first, layers) = if t.form == ColorForm::Volume { (0, 1) } else { (t.slice, layers) };
        if let Some(meta) = color_clear_meta(regs, slot, &t).filter(|_| !self.refills.meta.is_empty()) {
            match self.color_clear_job(regs, slot, t, e.image, meta) {
                Ok(Some(job)) if first.checked_add(layers)? <= job.layers.0.checked_add(job.layers.1)? && first >= job.layers.0 => {
                    return Some(Vec::new());
                }
                Ok(_) => {}
                Err(why) => return Some(vec![Hole::new(why, t.base)]),
            }
        }
        Some(super::attachment::holes_at(self, &surface, t.mip, (first, layers), area))
    }

    pub(super) fn validate_color_clears(&self, clears: &[ColorClearJob]) -> Result<(), &'static str> {
        self.check_color_clears::<false>(clears, None, |_, _, _, pass| {
            if pass == Some(false) { Err(COLOR_CLEAR_CHANGED) } else { Ok(()) }
        })
    }

    fn check_color_clears<const MARK: bool>(&self, clears: &[ColorClearJob], mut shadow: Option<&mut Visit<'_>>,
        mut check: impl FnMut(usize, ImageStage, &ColorClearJob, Option<bool>) -> Result<(), &'static str>) -> Result<(), &'static str> {
        macro_rules! claim {
            ($kind:expr, $stage:ident, $i:expr, $clear:expr) => {{
                let pass = self.color_clear_guard::<MARK>($clear, $kind, $i as u8, shadow.as_deref_mut());
                check($i, ImageStage::$stage, $clear, Some(pass))?;
                pass
            }};
        }
        for (i, clear) in clears.iter().enumerate() {
            let same_image = claim!(ColorClearCheck::Incarnation, ColorClearImage, i, clear);
            claim!(ColorClearCheck::Fill, ColorClearFill, i, clear);
            if same_image {
                claim!(ColorClearCheck::Refill, ColorClearRefill, i, clear);
            } else {
                check(i, ImageStage::ColorClearRefill, clear, None)?;
            }
            for other in &clears[..i] {
                claim!(ColorClearCheck::ColorOverlap(other.range), ColorClearOverlap, i, clear);
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn color_clear_guard<const MARK: bool>(&self, clear: &ColorClearJob, kind: ColorClearCheck, part: u8,
        shadow: Option<&mut Visit<'_>>,
    ) -> bool {
        if MARK && let Some(visit) = shadow {
            let row = kind.row();
            let cross = matches!(kind, ColorClearCheck::DepthOverlap(_));
            let scenario = if cross { "selected_metadata_claims" } else { "assume_clear_claim" };
            let provenance = if cross {
                Provenance::Exact { facts: "the selected DCC and HTILE claim intervals" }
            } else {
                Provenance::Premise { missing: "the DCC job reaches clear-claim validation",
                    preserved: "the selected job, held surface and command-local refill and metadata ledgers" }
            };
            let pass = if let Some(mut evaluation) = visit.resource_evaluation(row, scenario, "metadata_claim", provenance,
                clear.image.as_raw(), 0, "draw_clear_claim") {
                self.admit_color_clear_claim(&mut evaluation, clear, kind)
            } else {
                self.admit_color_clear_claim(&mut Evaluation::off(), clear, kind)
            };
            visit.check(DrawRule::new(row.check, COLOR_CLEAR_CHANGED, CLEAR_SOURCE), part, Outcome::Exact(pass), Some(clear.target.base));
            return pass;
        }
        self.admit_color_clear_claim(&mut Evaluation::off(), clear, kind)
    }

    #[inline(always)]
    fn color_clear_claim_predicate<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, clear: &ColorClearJob, kind: ColorClearCheck) -> bool {
        let valid = match kind {
            ColorClearCheck::Incarnation => self.active.surfaces.get(&clear.target.base).is_some_and(|e| e.image == clear.image),
            ColorClearCheck::Fill => (!self.has_stale_carried_meta() || (self.stale_carried_meta(clear.range.0, clear.range.1).is_ok()
                && self.stale_held_meta(clear.target.base).is_ok()))
                && self.refills.meta.find(clear.range.0, clear.range.1) == metaclear::Found::Whole(clear.fill),
            ColorClearCheck::Refill => !self.refill_view_owed(clear.target.base, (0, 0), clear.layers),
            ColorClearCheck::ColorOverlap((lo, hi)) | ColorClearCheck::DepthOverlap((lo, hi)) => !clear.overlaps(lo, hi),
        };
        if valid {
            rdna::decide!(P, evaluation, "draw.clear.color_claim.valid", true)
        } else {
            rdna::decide!(P, evaluation, "draw.clear.color_claim.changed", false)
        }
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame::images) fn admit_color_clear_claim<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        clear: &ColorClearJob, kind: ColorClearCheck,
    ) -> bool {
        let valid = self.color_clear_claim_predicate(evaluation, clear, kind);
        rdna::consume_decision!(P, evaluation, "draw.clear.color_claim.admission", valid)
    }

    pub(super) fn observe_clear_claims(&mut self, colors: &[ColorClearJob], depth: Option<&DepthClearJob>) {
        let mut failed = Vec::new();
        let _ = self.check_color_clears::<false>(colors, None, |_, stage, clear, pass| {
            if pass == Some(false) { failed.push((stage, clear.region(), COLOR_CLEAR_CHANGED)); }
            Ok(())
        });
        if let Some(clear) = depth {
            let (lo, hi) = clear.meta.void_range();
            for color in colors.iter().filter(|c| c.overlaps(lo, hi)) {
                failed.push((ImageStage::ColorClearOverlap, color.region(), COLOR_CLEAR_CHANGED));
            }
            if let Err(name) = self.validate_depth_clear_claim(clear) {
                failed.push((ImageStage::DepthClearClaim, clear.region(), name));
            }
        }
        self.contents.ledger.diagnostics.record(|out| {
            for (stage, region, name) in failed {
                out.image_finding(stage, Some(region), ImageResult::Failed(name));
                if stage == ImageStage::ColorClearImage {
                    out.image_finding(ImageStage::ColorClearRefill, Some(region), ImageResult::Blocked(ImageStage::ColorClearImage));
                }
            }
        });
    }

    pub(super) fn what_if_target_clear_claims(&self, colors: &[ColorClearJob], depth: Option<&DepthClearJob>, visit: &mut Visit<'_>) {
        let checked = self.check_color_clears::<true>(colors, Some(visit), |_, _, _, pass| {
            if pass == Some(false) { Err(COLOR_CLEAR_CHANGED) } else { Ok(()) }
        });
        if checked.is_err() {
            return;
        }
        if let Some(clear) = depth {
            let (lo, hi) = clear.meta.void_range();
            for (part, color) in colors.iter().enumerate() {
                if !self.color_clear_guard::<true>(color, ColorClearCheck::DepthOverlap((lo, hi)), part as u8, Some(visit)) {
                    return;
                }
            }
            let _ = self.validate_depth_clear_claim_with::<true>(clear, Some(visit));
        } else {
            visit.check(DEPTH_CLAIM, 8, Outcome::NotApplicable("no_depth_clear_claim"), None);
        }
    }

    pub(super) fn validate_depth_clear_claim(&self, clear: &DepthClearJob) -> Result<(), &'static str> {
        self.validate_depth_clear_claim_with::<false>(clear, None)
    }

    #[inline]
    fn validate_depth_clear_claim_with<const MARK: bool>(&self, clear: &DepthClearJob, shadow: Option<&mut Visit<'_>>) -> Result<(), &'static str> {
        if MARK && let Some(visit) = shadow {
            let row = RowKey { family: "wifdraw", owner: "images/target_spec.rs::validate_depth_clear_claim",
                check: "draw.clear.depth_claim", part: "predicate part", prerequisite: "bound depth clear and pending claim" };
            let result = if let Some(mut evaluation) = visit.resource_evaluation(row, "assume_depth_clear", "htile_claim",
                Provenance::Premise { missing: "the selected depth clear reaches claim validation",
                    preserved: "bound depth surface, pending HTILE record, value and subresource range" },
                clear.image.as_raw(), 0, "draw_clear_claim") {
                self.admit_depth_clear_claim(&mut evaluation, clear)
            } else {
                self.admit_depth_clear_claim(&mut Evaluation::off(), clear)
            };
            visit.named(DEPTH_CLAIM, 8, Outcome::Exact(result.is_ok()), Some(clear.target.base), result.err().unwrap_or("-"));
            return result;
        }
        self.admit_depth_clear_claim(&mut Evaluation::off(), clear)
    }

    #[inline(always)]
    fn admit_depth_clear_claim<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, clear: &DepthClearJob) -> Result<(), &'static str> {
        let result = self.check_depth_clear_claim(evaluation, clear);
        rdna::consume_decision!(P, evaluation, "draw.clear.depth_claim.admission", result)
    }

    fn check_depth_clear_claim<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>, clear: &DepthClearJob) -> Result<(), &'static str> {
        let Some(e) = self.active.surfaces.get(&clear.target.base).filter(|e| e.image == clear.image) else {
            return rdna::decide!(P, evaluation, "draw.clear.depth_claim.incarnation_changed", Err("msaa_depth_clear_changed_before_recording"));
        };
        if clear.meta.depth_clear(&self.refills.meta, &clear.target, e.layers) != Some((clear.fill, clear.slices, clear.value)) {
            return rdna::decide!(P, evaluation, "draw.clear.depth_claim.fill_changed", Err("msaa_depth_clear_changed_before_recording"));
        }
        if let Err(why) = e.check_htile_clear(clear.meta, &clear.target, clear.slices, clear.value) {
            return rdna::decide!(P, evaluation, "draw.clear.depth_claim.layout_unproved", Err(why));
        }
        rdna::decide!(P, evaluation, "draw.clear.depth_claim.accepted", Ok(()))
    }

    /// Whether a fast-clear eliminate or DCC decompress pass (CB_COLOR_CONTROL.MODE 2 or 6) would expand a register clear (DCC code 0x20) with other
    /// words than the one this store applied: a bound slot whose target had its register clear applied here with CB_COLORn_CLEAR_WORD0/1 that
    /// the registers no longer hold. The card expands the surface's 0x20 blocks with the words in force at the pass (PAL `gfx9ColorTargetView.cpp`
    /// writes them per target; the pass has no other source), and the native image holds the colour converted at the fill, so a pass over words
    /// that differ is not nothing to do. A slot whose clear this store never applied by register has no record and no such difference. One map
    /// lookup per bound slot of the pass, per eliminate pass (not per draw).
    pub(super) fn register_clear_words_changed(&self, regs: &Regs) -> bool {
        if self.active.register_clear_words.is_empty() {
            return false;
        }
        (0..8u32).any(|slot| {
            if (ctx_reg(regs, color_info_addr(slot)) >> 2) & 0x1F == 0 {
                return false;
            }
            let base = ((ctx_reg(regs, 0x28C60 + 0x3C * slot) as u64) << 8) | ((ctx_reg(regs, 0x28E40 + 4 * slot) as u64 & 0xFF) << 40);
            self.active.register_clear_words.get(&base).is_some_and(|rec| {
                rec.words != [ctx_reg(regs, 0x28C8C + 0x3C * slot), ctx_reg(regs, 0x28C90 + 0x3C * slot)]
            })
        })
    }

    pub(super) fn take_color_clear(&mut self, clear: &ColorClearJob) {
        self.refills.meta.take(clear.range.0, clear.range.1);
    }

    pub(super) fn complete_color_clear(&mut self, clear: ColorClearJob, end: Option<&Arc<super::super::draw::color_pass::End>>) {
        let base = clear.target.base;
        match clear.register_words {
            Some(words) => { self.active.register_clear_words.insert(base, create::RegisterClear { words, format: clear.target.format, comp_swap: clear.comp_swap }); }
            None => { self.active.register_clear_words.remove(&base); }
        }
        let Some(e) = self.active.surfaces.get_mut(&base).filter(|e| e.image == clear.image) else { return };
        let all = clear.layers == (0, e.layers);
        if all {
            e.pending = super::planes::pending_after_meta_clear(&e.pending, &[name::TARGET_DCC, name::TEXTURE_DCC], true);
        }
        self.alias_wrote(base, Some((0, 0, clear.layers)));
        self.after_meta_clear(base, Some(if all { (0, 0) } else { clear.layers }));
        self.contents.ledger.color_producer(base, (0, 0), clear.layers, ColorStore::Dcc { end: end.cloned(), index: clear.fill.index });
        self.refill_cleared(base, 0, 0, clear.layers);
    }

    pub(super) fn publish_color_clear(&self, log: &mut super::super::issue::allwhy::writer_log::RecordedWrites<'_>,
        clear: &ColorClearJob, area: Option<super::CoverRect>,
    ) {
        let Some(e) = self.active.surfaces.get(&clear.target.base).filter(|e| e.image == clear.image) else { return };
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: if area.is_some() { 1 } else { e.levels },
            base_array_layer: clear.layers.0,
            layer_count: clear.layers.1,
        };
        let origin = super::writer_spans::buffer_origin(log, clear.range.0, clear.range.1);
        super::writer_spans::resident(log, e, super::ImageWrite {
            range, area, channels: None, strength: super::super::issue::allwhy::writer_log::Strength::Definite,
        }, origin);
    }
}

#[inline(always)]
fn color_fill_placement_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, bytes: GuestRange) -> Result<BufRef, &'static str> {
    match arena.locate(bytes) {
        Ok(source) => rdna::decide!(P, evaluation, "draw.target.clear_fill.placed", Ok(source)),
        Err(why) => rdna::decide!(P, evaluation, "draw.target.clear_fill.unplaced", Err(why)),
    }
}

#[inline(always)]
fn admit_color_fill_placement<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, bytes: GuestRange) -> Result<BufRef, &'static str> {
    let source = color_fill_placement_predicate(evaluation, arena, bytes);
    rdna::consume_decision!(P, evaluation, "draw.target.clear_fill.admission", source)
}

#[inline(always)]
pub(super) fn target_fill_placement<const MARK: bool>(arena: &dyn Arena, bytes: GuestRange, slot: u8, shadow: Option<&mut Visit<'_>>) -> Result<BufRef, &'static str> {
    if MARK && let Some(visit) = shadow {
        let row = RowKey { family: "wifdraw", owner: "images/target_spec.rs::bind_color_with", check: FILL_PLACEMENT.id(),
            part: "color slot or depth plane", prerequisite: "applicable target bind descendant" };
        let source = if let Some(mut evaluation) = visit.evaluation(row, target_slot(slot), "dcc_fill_range", Provenance::Exact {
            facts: "selected DCC fill interval and the command's native arena",
        }, 0, "draw_target") {
            admit_color_fill_placement(&mut evaluation, arena, bytes)
        } else {
            admit_color_fill_placement(&mut Evaluation::off(), arena, bytes)
        };
        visit.named(FILL_PLACEMENT, slot, Outcome::Exact(source.is_ok()), Some(bytes.base), source.as_ref().err().copied().unwrap_or("-"));
        return source;
    }
    admit_color_fill_placement(&mut Evaluation::off(), arena, bytes)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(super) fn bind_depth(&mut self, io: &mut Io<'_>, regs: &Regs, defer: bool) -> Result<(Surface, Option<DepthClearJob>), &'static str> {
        self.bind_depth_with::<false, false>(io, regs, defer, None)
    }

    pub(super) fn bind_depth_draw_with<const WHAT_IF: bool>(&mut self, io: &mut Io<'_>, regs: &Regs, pattern: Option<(super::super::issue::barrier::Held, bool)>, defer: bool,
        shadow: Option<&mut Visit<'_>>) -> Result<(Surface, Option<DepthClearJob>), &'static str> {
        let stand_before = if D::ENABLED { self.stand.notes.len() } else { 0 };
        self.depth_bindings.depth_pattern = pattern;
        let surface = self.bind_depth_with::<WHAT_IF, false>(io, regs, defer, shadow);
        self.depth_bindings.depth_pattern = None;
        if D::ENABLED {
            self.note_bind(stand_before, || surface.is_ok(), || super::super::issue::allwhy::ImageWork::Target(None));
        }
        surface
    }

    pub(super) fn bind_depth_with<const WHAT_IF: bool, const INERT: bool>(&mut self, io: &mut Io<'_>, regs: &Regs, defer: bool, shadow: Option<&mut Visit<'_>>) -> Result<(Surface, Option<DepthClearJob>), &'static str> {
        // The draw's own depth and stencil decision (`DsRegs::facts`, the one the draw and its cover use): a draw that writes no stencil and clears none
        // leaves the STENCIL aspect's rows alone, so its bind's attempt is a depth-only row. About ten register words, once per depth bind.
        let saved = std::mem::replace(&mut self.contents.ledger.depth_bind_no_stencil, writes_no_stencil(regs));
        let result = self.bind_depth_checked::<WHAT_IF, INERT>(io, regs, defer, shadow);
        self.contents.ledger.depth_bind_no_stencil = saved;
        result
    }

    fn bind_depth_checked<const WHAT_IF: bool, const INERT: bool>(&mut self, io: &mut Io<'_>, regs: &Regs, defer: bool, mut shadow: Option<&mut Visit<'_>>) -> Result<(Surface, Option<DepthClearJob>), &'static str> {
        let mut off = Evaluation::off();
        let result = if WHAT_IF && !INERT && let Some(visit) = &mut shadow {
            visit.with_target_evaluation(DEPTH_BIND_ROW, "target_bind", "depth",
                Provenance::Exact { facts: "proved depth and stencil registers, the image ledger and the ordered native bind" },
                0, 0, (self, io),
                |evaluation, visit, (images, io)| images.admit_depth_bind::<WHAT_IF, INERT, _>(evaluation, io, regs, defer, Some(visit)),
                |visit, (images, io)| images.admit_depth_bind::<WHAT_IF, INERT, _>(&mut off, io, regs, defer, Some(visit)))
        } else {
            self.admit_depth_bind::<WHAT_IF, INERT, _>(&mut off, io, regs, defer, shadow.as_deref_mut())
        };
        if WHAT_IF && INERT && let Some(visit) = &mut shadow {
            visit.result(wifdraw::INERT_DEPTH_SETUP, 1, &result, result.as_ref().ok().map(|(surface, _)| surface.base));
        }
        if WHAT_IF && !INERT && let Some(visit) = shadow {
            visit.named(DEPTH_BIND, 8, Outcome::Exact(result.is_ok()), None, result.as_ref().err().copied().unwrap_or("-"));
        }
        result
    }

    #[inline(always)]
    fn admit_depth_bind<const WHAT_IF: bool, const INERT: bool, P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, regs: &Regs, defer: bool, shadow: Option<&mut Visit<'_>>,
    ) -> Result<CompletedDepthBind, &'static str> {
        let result = self.finish_depth_bind::<WHAT_IF, INERT, P>(evaluation, io, regs, defer, shadow);
        rdna::consume_decision!(P, evaluation, "draw.target.depth_bind.consume", result)
    }

    fn finish_depth_bind<const WHAT_IF: bool, const INERT: bool, P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, io: &mut Io<'_>, regs: &Regs, defer: bool, mut shadow: Option<&mut Visit<'_>>) -> Result<(Surface, Option<DepthClearJob>), &'static str> {
        let description = target_description::<false>(regs, None, &[], None);
        let bind_visit = if INERT { None } else { shadow.as_deref_mut() };
        let t = match enter_target_descendants::<WHAT_IF>(description, 8, bind_visit, false) {
            Ok(target) => target,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.depth_bind.description_refused", Err(why)),
        };
        let bind_visit = if INERT { None } else { shadow.as_deref_mut() };
        let stencil = match target_stencil_backing::<WHAT_IF>(regs, &t, bind_visit, false) {
            Ok(stencil) => stencil,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.depth_bind.stencil_refused", Err(why)),
        };
        let fills_pending = !self.refills.meta.is_empty();
        let meta = (t.compressed || fills_pending).then(|| htile_bind(regs, &t));
        if let Some(m) = meta.as_ref().filter(|_| fills_pending) {
            if !t.compressed || self.refills.meta.find(m.base, m.base.saturating_add(1)) == metaclear::Found::None {
                let line = format!("meta htile: depth target {:#x} {:?}, TILE_SURFACE_ENABLE {}, htile base {:#x}: no pending fill holds it ({} pending)", t.base, t.format, t.compressed as u8, m.base, self.refills.meta.len());
                self.fill_line(line);
            }
        }
        let meta = meta.filter(|_| t.compressed);
        if let Some(m) = meta.as_ref() {
            // The draws through the bind change the HTILE (`images/dcckeys.rs`).
            let (first, end) = m.void_range();
            self.refills.meta_writes.probe_note(first, end, "depth-bind", Some(t.base));
            self.meta_writes_note(first, end);
        }
        // Inert setup has its own admission at the completed bind below. It
        // supplies no target selected for rendering and no draw-bind credit.
        let bind_visit = if INERT { None } else { shadow.as_deref_mut() };
        // The PRT fault behaviour of a plane is the draw's (covdbz4, `images/prtfault.rs`): the draw is cut over the pages that are not resident, so the
        // bind admits every value of the field and asks nothing of the image's route.
        let made = self.target_with_clear::<WHAT_IF>(io, t, Made::Depth, meta, stencil, defer, bind_visit, 8, None, false);
        let (surface, clear) = match made {
            Ok(target) => target,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.depth_bind.contents_refused", Err(why)),
        };
        self.note_compression(surface.base, t.compressed);
        let bind_visit = if INERT { None } else { shadow.as_deref_mut() };
        let refill = self.target_refill::<WHAT_IF>(io, surface.base, t.mip, (t.slice, t.slice_count.max(1)), 8, bind_visit);
        if WHAT_IF && INERT && let Some(mut evaluation) = shadow.as_deref_mut().and_then(Visit::completed_depth_evaluation) {
            return admit_completed_depth(&mut evaluation, (surface, clear), refill);
        }
        if INERT {
            return admit_completed_depth(&mut Evaluation::off(), (surface, clear), refill);
        }
        match refill {
            Ok(()) => rdna::decide!(P, evaluation, "draw.target.depth_bind.bound", Ok((surface, clear))),
            Err(why) => rdna::decide!(P, evaluation, "draw.target.depth_bind.refill_refused", Err(why)),
        }
    }
}

type CompletedDepthBind = (Surface, Option<DepthClearJob>);

/// Whether a bound plane's PRT state is `PARTIALLY_RESIDENT` (bit 12 of DB_Z_INFO or DB_STENCIL_INFO) with a `FAULT_BEHAVIOR` (bits 10:9) of 1 FAULT_ONE,
/// 2 FAULT_FAIL or 3 FAULT_PASS (Mesa `gfx103.json` enum DbPRTFaultBehavior). The plane is bound when the format field (Z) or the stencil format bit is set.
pub(crate) fn prt_fault_asked(zinfo: u32, sinfo: u32) -> bool {
    let asks = |info: u32| info & (1 << 12) != 0 && (info >> 9) & 3 != 0;
    (zinfo & 3 != 0 && asks(zinfo)) || (sinfo & 1 != 0 && asks(sinfo))
}

/// Whether an image holds no non-resident byte: it has no sparse record (route B), no dense record (route C) and no layer that holds the device's
/// value for a non-resident region (`Entry::device_value`). The one creation makes every image so that has nothing missing (`images/create.rs`).
pub(in crate::gpu::native_frame::images) fn holds_no_nonresident_byte(sparse: bool, dense: bool, device_value: bool) -> bool {
    !sparse && !dense && !device_value
}

const COLOR_CLEAR_SLOTS: [&str; 8] = ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7"];

#[inline]
fn color_clear_deferral_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, begin: Option<(CoverRect, u32)>,
    full: CoverRect, slice: u32, layers: (u32, u32), refill_owed: impl FnOnce() -> bool,
) -> bool {
    if !begin.is_some_and(|(area, count)| area == full && layers == (slice, count)) {
        return rdna::decide!(P, evaluation, "draw.target.color_clear_deferred.transfer_area", false);
    }
    if refill_owed() {
        rdna::decide!(P, evaluation, "draw.target.color_clear_deferred.transfer_refill", false)
    } else {
        rdna::decide!(P, evaluation, "draw.target.color_clear_deferred.deferred", true)
    }
}

#[inline]
pub(in crate::gpu::native_frame::images) fn admit_color_clear_deferral<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, begin: Option<(CoverRect, u32)>,
    full: CoverRect, slice: u32, layers: (u32, u32), refill_owed: impl FnOnce() -> bool,
) -> bool {
    let deferred = color_clear_deferral_predicate(evaluation, begin, full, slice, layers, refill_owed);
    rdna::consume_decision!(P, evaluation, "draw.target.color_clear_deferred.consume", deferred)
}

#[inline]
fn depth_refill_admission<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, binding: CompletedDepthBind, refill: Result<(), &'static str>,
) -> Result<CompletedDepthBind, &'static str> {
    match refill {
        Ok(()) => rdna::decide!(P, evaluation, "draw.inert_depth.bind.completed", Ok(binding)),
        Err(why) => rdna::decide!(P, evaluation, "draw.inert_depth.bind.refill_refused", Err(why)),
    }
}

#[inline]
fn admit_completed_depth<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, binding: CompletedDepthBind, refill: Result<(), &'static str>,
) -> Result<CompletedDepthBind, &'static str> {
    let result = depth_refill_admission(evaluation, binding, refill);
    rdna::consume_decision!(P, evaluation, "draw.inert_depth.bind.admission", result)
}

/// Colour slot `slot`'s DCC base (CB_COLORn_DCC_BASE and its high bits, Mesa gfx103.json).
fn color_dcc_base(regs: &Regs, slot: u32) -> u64 {
    let [lo, hi] = color_dcc_inputs(slot);
    ((ctx_reg(regs, lo) as u64) << 8) | ((ctx_reg(regs, hi) as u64 & 0xFF) << 40)
}

/// The HTILE base (DB_HTILE_DATA_BASE and its high bits, Mesa gfx103.json).
fn htile_base(regs: &Regs) -> u64 {
    ((ctx_reg(regs, 0x28014) as u64) << 8) | ((ctx_reg(regs, 0x28078) as u64 & 0xFF) << 40)
}

/// Whether colour slot `slot`'s CB_COLORn_INFO has DCC_ENABLE (bit 28, Mesa `gfx103.json`): the DCC plane's own switch, apart from the
/// CMASK and FMASK flags that also make the guest bytes compressed storage (`TargetSpec::compressed`).
pub(super) fn dcc_on(regs: &Regs, slot: u32) -> bool {
    ctx_reg(regs, color_info_addr(slot)) & (1 << 28) != 0
}

/// The guest ranges a draw's write through colour slot `slot` can change in its CMASK and FMASK planes (`colorproof::aux_planes`): each
/// plane's own extent (`cmask_bind`, `fmask_extent`: addrlib `HwlComputeCmaskInfo`, `ComputeFmaskInfo`), so a fill above or below a plane
/// (a DCC fill, say) is kept. A plane whose extent is not proven, or a slot whose spec the registers do not prove, voids from its base on
/// as far as any fill goes. Cost: a few register reads and two size sums, only when a fill is pending.
pub fn color_aux_write_void(regs: &Regs, slot: u32) -> [Option<(u64, u64)>; 2] {
    if (ctx_reg(regs, color_info_addr(slot)) >> 2) & 0x1F == 0 {
        return [None, None];
    }
    let planes = colorproof::aux_planes(regs, slot);
    let spec = color_target_spec(regs, slot).ok();
    let range = |base: u64, size: Option<Result<u64, &'static str>>| (base, size.and_then(Result::ok).map_or(u64::MAX, |size| base.saturating_add(size)));
    [
        planes[0].filter(|base| *base != 0).map(|base| range(base, spec.as_ref().map(|t| cmask_bind(regs, slot, t).size))),
        planes[1].filter(|base| *base != 0).map(|base| range(base, spec.as_ref().map(|t| fmask_extent(regs, slot, t).1))),
    ]
}

/// The metadata of colour slot `slot` whose pending fill is a fast clear of the image: its DCC, or (with no DCC) its CMASK plane
/// (`aux_planes`, a nonzero base). None for a target with neither. One of the two at a time: AMD's drivers fast clear through DCC when
/// the image has it (Mesa `radv_get_cmask_fast_clear_value`).
pub(super) fn color_clear_meta(regs: &Regs, slot: u32, t: &TargetSpec) -> Option<MetaBind> {
    if dcc_on(regs, slot) {
        return Some(dcc_bind(regs, slot, t));
    }
    colorproof::aux_planes(regs, slot)[0].filter(|base| *base != 0).map(|_| cmask_bind(regs, slot, t))
}

/// The clear registers' words a register clear (DCC code 0x20, CMASK state 0x0) reads, when the registers prove them: CB_COLORn_CLEAR_WORD0 (and WORD1
/// for a format of more than 32 bits a texel). `words` are the two registers' values at the bind.
pub(super) fn proven_clear_words(regs: &Regs, slot: u32, format: vk::Format, words: [u32; 2]) -> Option<[u32; 2]> {
    let word0 = 0x28C8C + 0x3C * slot;
    metaclear::register_clear_words(format).and_then(|count| (regs.proven_addr(word0) && (count == 1 || regs.proven_addr(word0 + 4))).then_some(words))
}

/// Colour slot `slot`'s CMASK geometry (`metaclear::cmask_geometry`): the registers `cmask_bind` sizes the plane with.
pub(super) fn cmask_geometry_of(regs: &Regs, slot: u32, t: &TargetSpec) -> Result<metaclear::MetaGeometry, &'static str> {
    let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
    let info = ctx_reg(regs, color_info_addr(slot));
    let linear = a3 & (1 << 13) != 0 || info & (1 << 19) != 0 || (info >> 29) & 3 == 1;
    metaclear::cmask_geometry(t.width, t.height, t.sw_mode, a3 & (1 << 26) != 0, (a3 >> 24) & 3, linear)
}

/// Colour slot `slot`'s DCC geometry (`metaclear::dcc_geometry`): the registers `dcc_bind` sizes the plane with.
pub(super) fn dcc_geometry_of(regs: &Regs, slot: u32, t: &TargetSpec) -> Result<metaclear::MetaGeometry, &'static str> {
    let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
    format_table::color(t.format).filter(|c| !c.compressed()).ok_or(metaclear::name::EXTENT_UNPROVEN)
        .and_then(|c| metaclear::dcc_geometry(t.width, t.height, c.block.bytes, t.sw_mode, a3 & (1 << 30) != 0, (a3 >> 24) & 3, a3 & (1 << 13) != 0))
}

/// Colour slot `slot`'s CMASK plane (CB_COLORn_CMASK and CB_COLORn_CMASK_BASE_EXT, CB_COLORn_ATTRIB3's CMASK_PIPE_ALIGNED, META_LINEAR and
/// RESOURCE_TYPE, CB_COLORn_INFO's CMASK_IS_LINEAR and CMASK_ADDR_TYPE; Mesa `gfx103.json`). Its size is addrlib's (`metaclear::cmask_size`).
/// CMASK_ADDR_TYPE 0 (tiled) and 2 (compatible, Mesa `ac_descriptors.c` sets it for TC compatible CMASK) are one extent: `HwlComputeCmaskInfo`
/// has no input for the address type; 1 (linear) is a layout no source sizes, as is CMASK_IS_LINEAR.
pub(super) fn cmask_bind(regs: &Regs, slot: u32, t: &TargetSpec) -> MetaBind {
    let base = colorproof::aux_base(regs, 0x28C7C + 0x3C * slot, 0x28E60 + 4 * slot);
    let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
    let info = ctx_reg(regs, color_info_addr(slot));
    let pipe_aligned = a3 & (1 << 26) != 0;
    let linear = a3 & (1 << 13) != 0 || info & (1 << 19) != 0 || (info >> 29) & 3 == 1;
    let size = metaclear::cmask_size(t.width, t.height, t.layers, t.sw_mode, pipe_aligned, (a3 >> 24) & 3, linear);
    let words = [ctx_reg(regs, 0x28C8C + 0x3C * slot), ctx_reg(regs, 0x28C90 + 0x3C * slot)];
    MetaBind { base, size, pipe_aligned, kind: MetaKind::Cmask { comp_swap: (info >> 11) & 3, words, samples: t.samples } }
}

/// Colour slot `slot`'s FMASK plane: its base and byte size (addrlib `ComputeFmaskInfo`, `metaclear::fmask_size`, in the FMASK_SW_MODE of
/// CB_COLORn_ATTRIB3). An FMASK is only for a multisampled target: a target of one sample has none to size.
pub(super) fn fmask_extent(regs: &Regs, slot: u32, t: &TargetSpec) -> (u64, Result<u64, &'static str>) {
    let base = colorproof::aux_base(regs, 0x28C84 + 0x3C * slot, 0x28E80 + 4 * slot);
    let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
    let size = if t.samples < 2 {
        Err(metaclear::name::EXTENT_UNPROVEN)
    } else {
        metaclear::fmask_size(t.width, t.height, t.layers, t.samples, t.samples, (a3 >> 19) & 0x1F, (a3 >> 24) & 3, a3 & (1 << 13) != 0)
    };
    (base, size)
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
        Err(_) => (color_dcc_base(regs, slot) & !(metaclear::COLOR_META_BLOCK - 1), u64::MAX),
    })
}

/// The field that keeps colour slot `slot`'s DCC extent unproven (ALIAS-08c), None when the registers prove it: a target spec the registers
/// do not prove is `Shape`. Counted by name (`alias_dcc_extent_unproven`). Cost: a few register reads, only for a target whose range has no end.
pub fn dcc_unproven_field(regs: &Regs, slot: u32) -> Option<crate::gpu::native_frame::dccextent::DccField> {
    use crate::gpu::native_frame::dccextent::{target_dcc_extent, DccField};
    let Ok(t) = color_target_spec(regs, slot) else { return Some(DccField::Shape) };
    let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
    let bytes = format_table::color(t.format).filter(|c| !c.compressed()).map_or(0, |c| c.block.bytes);
    target_dcc_size(&t, bytes, a3).err()
}

/// The DCC bytes of colour target `t` (`a3` is CB_COLORn_ATTRIB3): [`target_dcc_extent_chain`] over the target's mip chain, the tail level from the
/// target's own layout (`chain_first_tail`), or the field that keeps it unproven.
fn target_dcc_size(t: &TargetSpec, bytes: u32, a3: u32) -> Result<u64, crate::gpu::native_frame::dccextent::DccField> {
    use crate::gpu::native_frame::dccextent::{target_dcc_extent_chain, DccField};
    let tail = if t.levels == 1 { 1 } else { target_desc(t, false).and_then(|d| chain_first_tail(&d)).map_err(|_| DccField::Shape)? };
    target_dcc_extent_chain(t.width, t.height, t.layers, bytes, t.sw_mode, a3 & (1 << 30) != 0, (a3 >> 24) & 3, a3 & (1 << 13) != 0, t.levels, tail)
}

/// The guest base of colour slot `slot`'s image (CB_COLORn_BASE and CB_COLORn_BASE_EXT: `color_target_spec`'s base), whether or not the rest of
/// its spec is proven.
pub fn color_image_base(regs: &Regs, slot: u32) -> u64 {
    let [lo, hi, ..] = color_view_inputs(slot);
    ((ctx_reg(regs, lo) as u64) << 8) | ((ctx_reg(regs, hi) as u64 & 0xFF) << 40)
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
pub(super) fn dcc_bind(regs: &Regs, slot: u32, t: &TargetSpec) -> MetaBind {
    let dcc_base = |s: u32| color_dcc_base(regs, s);
    let base = dcc_base(slot);
    let a3 = ctx_reg(regs, 0x28EE0 + 4 * slot);
    let info = ctx_reg(regs, 0x28C70 + 0x3C * slot);
    let pipe_aligned = a3 & (1 << 30) != 0;
    // ALIAS-08c: the extent is addrlib's `HwlComputeDccInfo` for either render-target-optimized X mode (4KB_R_X and 64KB_R_X), a chain (MAX_MIP above 0)
    // with the tail level from the target's own layout (the texture chain's rule); what the registers leave unproven (VAR_R_X, another mode, a volume,
    // META_LINEAR) is a named field (`dcc_unproven_field`), the refusal as before.
    let size = format_table::color(t.format).filter(|c| !c.compressed()).ok_or(metaclear::name::EXTENT_UNPROVEN)
        .and_then(|c| target_dcc_size(t, c.block.bytes, a3).map_err(|_| metaclear::name::EXTENT_UNPROVEN));
    let image_base = |s: u32| ((ctx_reg(regs, 0x28C60 + 0x3C * s) as u64) << 8) | ((ctx_reg(regs, 0x28E40 + 4 * s) as u64 & 0xFF) << 40);
    let shared = (0..8).filter(|&o| o != slot).any(|o| {
        let oi = ctx_reg(regs, color_info_addr(o));
        (oi >> 2) & 0x1F != 0 && oi & (1 << 28) != 0 && dcc_base(o) == base && image_base(o) != t.base
    });
    let words = [ctx_reg(regs, 0x28C8C + 0x3C * slot), ctx_reg(regs, 0x28C90 + 0x3C * slot)];
    MetaBind { base, size, pipe_aligned, kind: MetaKind::Dcc { comp_swap: ((info >> 11) & 3) | if info & 3 != 0 { 4 } else { 0 }, words, shared } }
}

/// The depth target's HTILE (DB_HTILE_DATA_BASE and its high bits, DB_HTILE_SURFACE.PIPE_ALIGNED, DB_DEPTH_CLEAR,
/// DB_STENCIL_CLEAR, DB_STENCIL_INFO.TILE_STENCIL_DISABLE; Mesa gfx103.json).
pub(super) fn htile_bind(regs: &Regs, t: &TargetSpec) -> MetaBind {
    let HtileLayout { base, pipe_aligned, stencil_disabled, vrs_encoding } = htile_layout(regs, ctx_reg(regs, 0x28044));
    // Mesa gfx103.json: DB_HTILE_SURFACE.VRS_HTILE_ENCODING selects a
    // metadata representation independent of the pipe alignment bit.
    let size = if vrs_encoding != 0 {
        Err(metaclear::name::EXTENT_UNPROVEN)
    } else {
        depth_layout::htile_stride(t, pipe_aligned)
            .and_then(|stride| stride.checked_mul(u64::from(t.layers)).ok_or(metaclear::name::EXTENT_UNPROVEN))
    };
    MetaBind {
        base,
        size,
        pipe_aligned,
        kind: MetaKind::Htile { depth_bits: ctx_reg(regs, 0x2802C), stencil_clear: ctx_reg(regs, 0x28028), tile_stencil_disabled: stencil_disabled },
    }
}

/// The surface description a target's layout is made from (the one `NativeImages::target` uses).
pub(super) fn target_desc(t: &TargetSpec, depth: bool) -> Result<SurfaceDesc, &'static str> {
    // A stencil-only guest's one plane is the stencil's: one byte a texel, its own swizzle mode (`stencil_desc`).
    if depth && !t.has_depth() {
        return Ok(stencil_desc(t));
    }
    let bytes = if depth {
        format_table::target_depth_bytes(t.guest_format())
    } else {
        format_table::color(t.format).filter(|c| !c.compressed()).map(|c| c.block.bytes)
    };
    let format = bytes.and_then(layout_format).ok_or(name::TARGET_FORMAT)?;
    // A linear colour target (COLOR_SW_MODE 0) has no pitch register on gfx10 (ALIAS-10): its row pitch is the natural one of its MIP0_WIDTH
    // (`linearpitch::natural_pitch`, Mesa ac_descriptors.c `ac_init_cb_surface`: a custom pitch is set "in MIP0_WIDTH" and is a multiple of
    // 256 B, which the same alignment leaves). A linear depth target keeps `detile_linear_pitch_missing`: no local source defines a gfx10
    // linear Z surface (the layout names the gap).
    let linear_pitch = (t.sw_mode == 0 && !depth).then(|| bytes.map(|b| super::tsharp::natural_pitch(b.trailing_zeros(), t.width))).flatten();
    // A linear row's rows are not padded (`linearpitch`, rule 3: `actualHeight = height`; PAL's buffer view has one row of MIP0_WIDTH + 1 texels): the pitch is the width.
    let linear_pitch = if t.form == ColorForm::LinearRow { Some(t.width) } else { linear_pitch };
    Ok(SurfaceDesc { sw_mode: t.sw_mode, format, width: t.width, height: t.height, levels: t.levels, slices: t.layers, linear_pitch })
}

/// The first mip level of a chain that lies in the mip tail (addrlib `firstMipIdInTail`): `levels` when there is none. The same rule
/// as the texture chain's (`dcc_tail`); made once per description on each thread and kept (at most [`EXTENT_MEMO_MAX`], then it starts
/// over): a draw of a chain target asks at every bind.
pub(super) fn chain_first_tail(desc: &SurfaceDesc) -> Result<u32, &'static str> {
    type Key = (u32, u16, u32, u32, u32, Option<u32>);
    thread_local! {
        static TAIL: std::cell::RefCell<std::collections::HashMap<Key, Result<u32, &'static str>>> = std::cell::RefCell::new(std::collections::HashMap::new());
    }
    let key: Key = (desc.sw_mode, desc.format, desc.width, desc.height, desc.levels, desc.linear_pitch);
    TAIL.with(|m| {
        if let Some(&hit) = m.borrow().get(&key) {
            return hit;
        }
        let made = NativeLayout::for_game(&SurfaceDesc { slices: 1, ..*desc }).map_err(|r| r.name())
            .map(|l| l.mips.iter().position(|m| m.tail.is_some()).map_or(desc.levels, |i| i as u32));
        let mut m = m.borrow_mut();
        if m.len() >= EXTENT_MEMO_MAX {
            m.clear();
        }
        m.insert(key, made);
        made
    })
}

/// The guest layout of a target's image: addrlib's 3D layout for a volume (`NativeLayout::for_game_3d`, `desc.slices` is the depth), the multisampled
/// layout for samples above one, else the 2D one (a linear row is `desc.linear_pitch`'s linear layout).
pub(super) fn target_layout(t: &TargetSpec, desc: &SurfaceDesc) -> Result<NativeLayout, Refusal> {
    if t.form == ColorForm::Volume {
        NativeLayout::for_game_3d(desc)
    } else if t.samples > 1 {
        NativeLayout::for_game_msaa(desc, t.samples)
    } else {
        NativeLayout::for_game(desc)
    }
}

/// The bytes a surface's array slices cover: `slices` times the size of the padded mip chain. The slice XOR
/// permutes addresses inside the selected block and leaves the extent unchanged. An unknown layout names its refusal.
///
/// The size of one slice is a function of the description alone (the layout's tables are made from the swizzle mode, the format and
/// the size: `NativeLayout::for_game` builds an offset table per row and column, tens of microseconds for a screen-sized target),
/// so it is made once per description on each thread and kept (at most [`EXTENT_MEMO_MAX`] descriptions, then the memo starts over).
/// A draw the engine does not run names its targets' memory at every draw; a target repeats for thousands of them.
pub fn extent_bytes(desc: &SurfaceDesc) -> Result<u64, &'static str> {
    extent_bytes_with_samples(desc, 1)
}

pub(super) fn extent_bytes_with_samples(desc: &SurfaceDesc, samples: u32) -> Result<u64, &'static str> {
    type Key = (u32, u16, u32, u32, u32, Option<u32>, u32);
    thread_local! {
        static ONE_SLICE: std::cell::RefCell<std::collections::HashMap<Key, Result<u64, &'static str>>> = std::cell::RefCell::new(std::collections::HashMap::new());
    }
    let key: Key = (desc.sw_mode, desc.format, desc.width, desc.height, desc.levels, desc.linear_pitch, samples);
    let slice = ONE_SLICE.with(|m| {
        if let Some(&hit) = m.borrow().get(&key) {
            return hit;
        }
        let one = SurfaceDesc { slices: 1, ..*desc };
        let layout = if samples == 1 { NativeLayout::for_game(&one) } else { NativeLayout::for_game_msaa(&one, samples) };
        let made = layout.map_err(|r| r.name()).map(|l| l.slice_size);
        let mut m = m.borrow_mut();
        if m.len() >= EXTENT_MEMO_MAX {
            m.clear();
        }
        m.insert(key, made);
        made
    })?;
    slice.checked_mul(u64::from(desc.slices.max(1))).ok_or("extent_overflow")
}

/// How many descriptions a thread's extent memo keeps (`extent_bytes`).
const EXTENT_MEMO_MAX: usize = 4096;

/// The bytes of one array slice of a surface whose layout refused as `detile_slice_xor_unmodeled`, and only then. The
/// fallback accepts the extent of a proven one-slice layout of the same description. Other refusals leave the extent unknown.
pub(super) fn slice_extent(layout: &Result<NativeLayout, Refusal>, desc: &SurfaceDesc) -> Option<u64> {
    match layout {
        Err(Refusal::SliceXorUnmodeled) => NativeLayout::for_game(&SurfaceDesc { slices: 1, ..*desc }).ok().map(|l| l.slice_size),
        _ => None,
    }
}

/// The guest memory a target covers, or the name of why its extent is not known.
pub fn target_bytes(t: &TargetSpec, depth: bool) -> Result<super::compute::GuestRange, &'static str> {
    // A multisampled target's slice holds every fragment plane (`MsaaLayout`: `pitch * height * element bytes * fragments`).
    let desc = target_desc(t, depth)?;
    let len = if t.form == ColorForm::Volume { extent_bytes_volume(&desc)? } else { extent_bytes_with_samples(&desc, t.samples)? };
    Ok(super::compute::GuestRange { base: t.base, len })
}

/// The bytes of a volume (`NativeLayout::for_game_3d`: `slice_size` is the whole surface), made once per description on each thread like `extent_bytes`'s.
pub(super) fn extent_bytes_volume(desc: &SurfaceDesc) -> Result<u64, &'static str> {
    type Key = (u32, u16, u32, u32, u32);
    thread_local! {
        static VOLUMES: std::cell::RefCell<std::collections::HashMap<Key, Result<u64, &'static str>>> = std::cell::RefCell::new(std::collections::HashMap::new());
    }
    let key: Key = (desc.sw_mode, desc.format, desc.width, desc.height, desc.slices);
    VOLUMES.with(|m| {
        if let Some(&hit) = m.borrow().get(&key) {
            return hit;
        }
        let made = NativeLayout::for_game_3d(desc).map_err(|r| r.name()).map(|l| l.slice_size);
        let mut m = m.borrow_mut();
        if m.len() >= EXTENT_MEMO_MAX {
            m.clear();
        }
        m.insert(key, made);
        made
    })
}

/// The guest memory of a depth target's stencil plane (one byte a texel, DB_STENCIL_INFO's own swizzle mode, bits 8:4
/// like DB_Z_INFO's), or why its extent is not known.
pub fn stencil_bytes(t: &TargetSpec, sinfo: u32, base: u64) -> Result<super::compute::GuestRange, &'static str> {
    let desc = SurfaceDesc { sw_mode: (sinfo >> 4) & 0x1F, ..stencil_desc(t) };
    // AMD AddrLib, Gfx10Lib::ComputeSurfaceInfoMacroTiled: the padded slice size includes numFrags.
    Ok(super::compute::GuestRange { base, len: extent_bytes_with_samples(&desc, t.samples)? })
}

pub(super) fn stencil_desc(t: &TargetSpec) -> SurfaceDesc {
    SurfaceDesc {
        sw_mode: t.stencil_sw_mode, format: 1, width: t.width, height: t.height,
        levels: t.levels, slices: t.layers, linear_pitch: None,
    }
}

/// Whether the draw whose depth and stencil registers are `regs` writes no stencil and clears none: the draw's own decision (`DsRegs::facts`, the one the
/// draw and its cover use: DB_DEPTH_CONTROL STENCIL_ENABLE with a nonzero stencil write mask and a stencil operation other than KEEP, and
/// DB_RENDER_CONTROL STENCIL_CLEAR_ENABLE; Mesa `gfx103.json`). A bind of such a draw makes a depth-only attempt (`heldstencil.rs`, the per-aspect
/// ledger). About ten register words.
pub(in crate::gpu::native_frame::images) fn writes_no_stencil(regs: &Regs) -> bool {
    let facts = super::super::targets::ds_regs(regs, ctx_reg(regs, 0x28040) & 3 != 0, ctx_reg(regs, 0x28044) & 1 != 0).facts();
    !(facts.s_write || facts.clear_s)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(super) fn remember(&mut self, s: Surface, written: bool) -> Surface {
        if let Some(e) = self.active.surfaces.get_mut(&s.base) {
            if written {
                // Fetched for writing: not yet a write (`mark_written` is, once the work is recorded).
                if self.contents.ledger.cmd != Unrun::NO_CMD {
                    e.bound_writer = Some((self.contents.frame_no, self.contents.ledger.cmd));
                }
                // A depth target's bind of a draw that writes no stencil is a depth-only attempt (`heldstencil.rs`, the per-aspect ledger).
                let saved = self.contents.ledger.depth_only_of;
                if self.contents.ledger.depth_bind_no_stencil {
                    self.contents.ledger.depth_only_of = Some(s.base);
                }
                self.contents.ledger.attempt(s.base);
                self.contents.ledger.depth_only_of = saved;
            }
            if written || e.last.is_none() {
                e.last = Some(s);
            }
        }
        s
    }

    #[cfg(test)]
    pub(super) fn target(&mut self, io: &mut Io<'_>, t: TargetSpec, made: Made, meta: Option<MetaBind>, stencil: Option<GuestRange>) -> Result<Surface, &'static str> {
        self.target_with_clear::<false>(io, t, made, meta, stencil, false, None, 0, None, false).map(|(surface, _)| surface)
    }

    #[inline(always)]
    pub(super) fn saved_target_color<const WHAT_IF: bool>(&self, arena: &dyn Arena, t: TargetSpec, made: Made, layout: &Result<NativeLayout, Refusal>,
        shadow: Option<&mut Visit<'_>>, part: u8) -> (bool, bool) {
        let depth = made == Made::Depth;
        let no_fill = layout.as_ref().is_ok_and(|l| self.fill_over(t.base, t.base + l.slice_size * u64::from(t.image_layers())).is_none());
        const SAVED: DrawRule = DrawRule::new("draw.target.saved_compressed_color", "-", "AMD AddrLib DCC layout and exact saved image format/extent");
        if WHAT_IF && let Some(visit) = shadow {
            if depth || !t.compressed {
                let saved = admit_saved_target_color(&mut Evaluation::off(), arena, &t, made, no_fill);
                visit.check(SAVED, part, Outcome::NotApplicable("no_dcc_contents_required"), Some(t.base));
                return (saved, no_fill);
            }
            let saved = if let Some(mut evaluation) = visit.evaluation(SAVED_ROW, target_slot(part), "dcc_color",
                Provenance::Exact { facts: "target format and extent, overlapping fills, and available saved texels" },
                0, "draw_target") {
                admit_saved_target_color(&mut evaluation, arena, &t, made, no_fill)
            } else {
                admit_saved_target_color(&mut Evaluation::off(), arena, &t, made, no_fill)
            };
            visit.check(SAVED, part, Outcome::Exact(saved), Some(t.base));
            return (saved, no_fill);
        }
        (admit_saved_target_color(&mut Evaluation::off(), arena, &t, made, no_fill), no_fill)
    }

    #[inline(always)]
    pub(super) fn target_refill<const MARK: bool>(&mut self, io: &mut Io<'_>, base: u64, level: u32, layers: (u32, u32), part: u8, shadow: Option<&mut Visit<'_>>)
        -> Result<(), &'static str> {
        if MARK && let Some(visit) = shadow {
            let generation = self.active.surfaces.get(&base).map_or(0, |entry| entry.image.as_raw());
            let result = visit.with_target_evaluation(REFILL_RESULT_ROW, "target_refill", target_slot(part),
                Provenance::Exact { facts: "actual target image, selected subresources, refill plan and recording" },
                generation, 0, (self, io),
                |evaluation, visit, (images, io)| images.refill_for_draw_target(evaluation, io, base, level, layers, Some((part, visit))),
                |_, (images, io)| images.refill_for_draw_target(&mut Evaluation::off(), io, base, level, layers, None));
            visit.named(REFILL, part, Outcome::Exact(result.is_ok()), Some(base), result.err().unwrap_or("-"));
            return result;
        }
        self.refill_for_draw_target(&mut Evaluation::off(), io, base, level, layers, None)
    }

    #[inline(always)]
    pub(super) fn import_target_planes<const WHAT_IF: bool>(&mut self, io: &mut Io<'_>, t: &TargetSpec,
        planes: Vec<(u64, PlaneOf, Entry)>, shadow: Option<&mut Visit<'_>>, part: u8) -> Result<(), &'static str> {
        self.import_planes_with::<WHAT_IF>(io, t, planes, shadow, part)
    }

    #[inline(always)]
    pub(super) fn target_view<const WHAT_IF: bool>(&mut self, base: u64, key: ViewKey, shadow: Option<&mut Visit<'_>>, part: u8)
        -> Result<vk::ImageView, &'static str> {
        if WHAT_IF && let Some(visit) = shadow {
            let generation = self.active.surfaces.get(&base).map_or(0, |entry| entry.image.as_raw());
            let result = visit.with_target_evaluation(VIEW_ROW, "target_view", target_slot(part),
                Provenance::Exact { facts: "the actual bound image, its view key and view cache" }, generation, 0, self,
                |evaluation, visit, images| {
                    let mut off = Evaluation::off();
                    let offer = crate::gpu::offer::current().map_or(0, |o| {
                        u64::from(o.report.limits.max_image_array_layers) << 32 | u64::from(o.report.limits.max_image_dimension_2d)
                    });
                    if let Some(mut device) = visit.resource_evaluation(DEVICE_RESULT_ROW, "target_device", "view",
                        Provenance::Device { offer, observation: "vkCreateImageView for the current bound image" },
                        generation, offer, target_slot(part)) {
                        images.admit_target_view(evaluation, &mut device, base, key)
                    } else {
                        images.admit_target_view(evaluation, &mut off, base, key)
                    }
                },
                |_, images| images.view(base, key));
            visit.named(VIEW, part, Outcome::Exact(result.is_ok()), Some(base), result.err().unwrap_or("-"));
            return result;
        }
        self.view(base, key)
    }

    /// The held target image's bound cells, one list per plane the target binds (fixm4gapb): layers
    /// `slice..slice + slice_count` of level 0, each with the resident subresource of that plane's aspect the
    /// executed-write log publishes writes under (`writer_spans::resident` publishes the depth and the stencil plane as
    /// two aspects, never as their union). The planes are the target format's aspects: a colour target has one plane
    /// ("color", the held image's own aspect); a depth target has "depth" (cells by the span rule of an attachment LOAD,
    /// `attachment::carried_cover_read`) and, when its format has stencil, "stencil" (the plane's own layer range as
    /// `resident` publishes it: the layout's stencil layer range, else the image's stencil range); a stencil-only
    /// format has the stencil plane alone. A bound plane the held image has no aspect for, or one with a cell that has no
    /// guest span, has an empty list: its first contents are the save's or a new image's, which no executed command
    /// produced. No image held at the base: no plane.
    pub(super) fn target_contents_planes(&self, t: &TargetSpec)
        -> Vec<(&'static str, Vec<(std::ops::Range<u64>, super::super::issue::allwhy::writer_log::ReadVersion)>)>
    {
        use super::super::issue::allwhy::writer_log::{Home, ReadVersion};
        let Some(e) = self.active.surfaces.get(&t.base) else { return Vec::new() };
        let (first, count) = t.store_layers();
        let end = first.saturating_add(count).min(e.layers);
        // The planes the target binds are its format's aspects (DB_Z_INFO.FORMAT and DB_STENCIL_INFO.FORMAT make
        // `t.format`, `depth_target_spec`); a colour target binds the held image's one colour aspect.
        // (A guest the device holds in another format binds the guest's planes: a stencil-only one has no depth plane though its held
        // combined format has a depth aspect.)
        let bound = if t.stencil || t.has_depth() && t.conv != DepthConv::Exact { super::vkformat::image_aspects(t.guest_format()) } else { super::vkformat::image_aspects(t.format) };
        let mut planes: Vec<(&'static str, vk::ImageAspectFlags)> = Vec::with_capacity(2);
        if bound.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
            if bound.contains(vk::ImageAspectFlags::DEPTH) {
                planes.push(("depth", vk::ImageAspectFlags::DEPTH));
            }
            if bound.contains(vk::ImageAspectFlags::STENCIL) {
                planes.push(("stencil", vk::ImageAspectFlags::STENCIL));
            }
        } else {
            planes.push(("color", e.aspect));
        }
        planes.into_iter().map(|(name, aspect)| {
            let mut cells: Vec<(std::ops::Range<u64>, ReadVersion)> = Vec::with_capacity(end.saturating_sub(first) as usize);
            for layer in first..end {
                let span = if aspect == vk::ImageAspectFlags::STENCIL {
                    e.depth_layout.and_then(|d| d.stencil).and_then(|p| p.layer_range(layer))
                        .or_else(|| e.stencil.map(|(base, len)| GuestRange { base, len }))
                        .and_then(|r| Some((r.base, r.base.checked_add(r.len)?)))
                } else {
                    e.cell_span(t.mip, layer).or_else(|| e.range.and_then(|(base, len)| Some((base, base.checked_add(len)?))))
                };
                let held = e.aspect.contains(aspect);
                let Some((start, stop)) = span.filter(|(start, stop)| held && start < stop) else {
                    cells.clear();
                    break;
                };
                let version = super::writer_spans::resource(e.image, aspect, t.mip, layer, Home::Resident);
                // The layout gives one span for every layer (the fallback, a plane with no per-layer range): one question for
                // that span, not one per layer, which could never read as one contiguous operand
                // (`attach_t::attachment_writer`). `writer_spans::resident` publishes such a plane's whole span under each
                // written layer's own resource, so the question is asked under the last bound layer's: a write of an earlier
                // layer lies before it (the later write covers the same span), a later write of any other layer's resource
                // over the span is not visible there and is a later candidate, the named `writer_ambiguous`. Per-layer spans
                // (the layout's `layer_range`, a depth cell) differ, so each layer keeps its own question.
                match cells.last_mut() {
                    Some(last) if last.0 == (start..stop) => *last = (start..stop, ReadVersion::Ordered(version)),
                    _ => cells.push((start..stop, ReadVersion::Ordered(version))),
                }
            }
            (name, cells)
        }).collect()
    }

    /// Every bound plane's cells in one list (the one plane of a colour target; the depth plane's, then the stencil
    /// plane's of a depth target). Empty when no plane has a cell.
    #[cfg(test)]
    pub(super) fn target_contents_cells(&self, t: &TargetSpec)
        -> Vec<(std::ops::Range<u64>, super::super::issue::allwhy::writer_log::ReadVersion)>
    {
        self.target_contents_planes(t).into_iter().flat_map(|(_, cells)| cells).collect()
    }

    /// fixm4gap, `draw.target.initial_contents` T: where the engine picks a target's first contents. A pending
    /// metadata clear over the target's metadata (the depth target's HTILE, cleared here, or the colour target's DCC,
    /// cleared by its clear job right after) gives them (a CLEAR reads nothing, so no producer is asked). Otherwise a
    /// held image's bound cells keep what the last executed command wrote: the command's held executed-write view is
    /// asked once for their one known producer (the same attribution as an attachment LOAD, `attach_t::attachment_writer`).
    /// Its named refusal (`writer_ambiguous`, `writer_unrecorded`, `writer_multiple_versions`) or no held cell makes no T
    /// witness, and the decision is made on its exact input as before. WhatIf replay only: one attribution query over the
    /// bound cells per target bind; live and strict never reach it.
    pub(super) fn target_contents_writer(&self, t: &TargetSpec, meta: Option<&MetaBind>,
        view: &super::super::issue::allwhy::WriterView, game: &mut super::super::issue::allwhy::what_if::game_memory::Tally,
    ) -> Result<super::super::issue::allwhy::what_if::wifdraw::attach_t::AttachmentWriter,
        super::super::issue::allwhy::what_if::wifdraw::attach_t::PlaneRefusal>
    {
        use super::super::issue::allwhy::what_if::wifdraw::attach_t::{PlaneRefusal, planes_writer};
        if meta.is_some_and(|m| {
            let (lo, hi) = m.void_range();
            self.refills.meta.find(lo, hi) != metaclear::Found::None
        }) {
            return Err(PlaneRefusal { plane: "-", reason: CONTENTS_CLEAR_PENDING });
        }
        planes_writer(view, &self.target_contents_planes(t), game)
    }

    fn target_with_clear<const WHAT_IF: bool>(&mut self, io: &mut Io<'_>, t: TargetSpec, made: Made, meta: Option<MetaBind>, stencil: Option<GuestRange>, defer_clear: bool, mut shadow: Option<&mut Visit<'_>>, part: u8, colour_clear: Option<MetaBind>, replace_stale: bool) -> Result<(Surface, Option<DepthClearJob>), &'static str> {
        if made == Made::Depth { self.refresh_carried_meta(); }
        if self.has_stale_carried_meta() {
            if !replace_stale { self.stale_held_meta(t.base)?; }
            if let Some(meta) = &meta {
                let (lo, hi) = meta.void_range();
                self.stale_carried_meta(lo, hi)?;
            }
        }
        if WHAT_IF && let Some(visit) = shadow.as_deref_mut() {
            let generation = self.active.surfaces.get(&t.base).map_or(0, |entry| entry.image.as_raw());
            let clear = meta.as_ref().or(colour_clear.as_ref());
            let mut game = super::super::issue::allwhy::what_if::game_memory::Tally::default();
            let writer = visit.scope.attachment_writers.as_ref().map(|view| self.target_contents_writer(&t, clear, view, &mut game));
            // The bound cells no executed command wrote are the game's own memory: one counted line of the command.
            visit.scope.game_memory.add(Some(visit.at), &game);
            if let Some(Err(refusal)) = writer {
                // A refused plane is a named line of the draw's report (never dropped); the decision runs on its exact input.
                visit.report_plane_refusal(part, t.base, refusal);
            }
            let (scenario, class, provenance, generation) = match writer {
                Some(Ok(writer)) => (CONTENTS_T_SCENARIO, CONTENTS_T_CLASS, writer.provenance, writer.generation),
                _ => ("target_materialization", target_slot(part),
                    Provenance::Exact { facts: "the requested target, held image state and real materialization and view results" },
                    generation),
            };
            let result = visit.with_target_evaluation(CONTENTS_ROW, scenario, class, provenance,
                generation, 0, (self, io, meta),
                |evaluation, visit, (images, io, meta)| images.admit_target_contents::<WHAT_IF, _>(
                    evaluation, io, t, made, meta, stencil, defer_clear, Some(visit), part, replace_stale),
                |visit, (images, io, meta)| images.admit_target_contents::<WHAT_IF, _>(
                    &mut Evaluation::off(), io, t, made, meta, stencil, defer_clear, Some(visit), part, replace_stale));
            visit.named(INITIAL_CONTENTS, part, Outcome::Exact(result.is_ok()), Some(t.base), result.as_ref().err().copied().unwrap_or("-"));
            return result;
        }
        self.admit_target_contents::<WHAT_IF, _>(&mut Evaluation::off(), io, t, made, meta, stencil, defer_clear, shadow, part, replace_stale)
    }

    #[inline(always)]
    fn admit_target_contents<const WHAT_IF: bool, P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, t: TargetSpec, made: Made, meta: Option<MetaBind>, stencil: Option<GuestRange>, defer_clear: bool,
        shadow: Option<&mut Visit<'_>>, part: u8, replace_stale: bool,
    ) -> Result<CompletedDepthBind, &'static str> {
        let contents = self.materialize_target::<WHAT_IF, P>(evaluation, io, t, made, meta, stencil, defer_clear, shadow, part, replace_stale);
        rdna::consume_decision!(P, evaluation, "draw.target.initial_contents.consume", contents)
    }

    #[cold]
    fn trace_depth_target_storage(&self, site: &'static str, why: &'static str, t: &TargetSpec,
        asked: Option<DepthLayout>, meta: Option<&MetaBind>,
    ) {
        if why != name::TARGET_DEPTH_STORAGE_CHANGED { return; }
        self.trace_depth_failure(site, true, || {
            let held = self.active.surfaces.get(&t.base).map(|entry| {
                (entry.made, entry.format, entry.range, entry.compressed(), entry.depth_layout)
            });
            let htile = meta.and_then(MetaBind::htile_layout);
            format!("owner={:#x} bind={t:?} asked={asked:x?} held={held:x?} htile={htile:x?}", t.base)
        });
    }

    fn materialize_target<const WHAT_IF: bool, P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>,
        io: &mut Io<'_>, t: TargetSpec, made: Made, meta: Option<MetaBind>, stencil: Option<GuestRange>, defer_clear: bool,
        mut shadow: Option<&mut Visit<'_>>, part: u8, replace_stale: bool,
    ) -> Result<CompletedDepthBind, &'static str> {
        const ALIAS: DrawRule = DrawRule::new("draw.target.reshape_alias", "-", TARGET_VK);
        let depth = made == Made::Depth;
        // The depth format the device is asked to hold (covdbz2): an optional one it does not offer is a named stop before any image is touched.
        if depth {
            depth_formats::held(t.guest_format())?;
        }
        let mut depth_layout = depth.then(|| target_depth_layout::<false>(&t, meta.as_ref(), Ok(stencil), None)
            .inspect_err(|&why| self.trace_depth_target_storage("target_storage_layout", why, &t, None, meta.as_ref()))).transpose()?;
        let mut whole_clear = None;
        if let Some(asked) = depth_layout {
            if let Some(e) = self.active.surfaces.get(&t.base).filter(|e| e.made == Made::Depth) {
                target_rebind_layout::<false>(e, asked, t.base, None, &self.contents.ledger.diagnostics)
                    .inspect_err(|&why| self.trace_depth_target_storage("target_storage_rebind", why, &t, Some(asked), meta.as_ref()))?;
                if t.has_depth() {
                    target_bound_plane::<false>(e, DsPlane::Depth, t.base, None)
                        .inspect_err(|&why| self.trace_depth_target_storage("target_storage_plane", why, &t, Some(asked), meta.as_ref()))?;
                }
                if t.stencil {
                    target_bound_plane::<false>(e, DsPlane::Stencil, t.base, None)?;
                }
            }
            let layers = self.facts(t.base).filter(|f| holds_depth_plane(f, &t)).map_or(t.layers, |f| t.layers.max(f.layers));
            depth_layout = Some(target_import_layout::<false>(asked, layers, None)?);
            let proof = depth_layout.expect("target proof");
            let clear = self.whole_depth_clear(&*io.rec, &t, meta.as_ref(), proof);
            whole_clear = clear;
            self.preflight_imports_for_bind::<WHAT_IF>(&t, proof, shadow.as_deref_mut(), clear)
                .inspect_err(|&why| self.trace_depth_target_storage("target_storage_import", why, &t, depth_layout, meta.as_ref()))?;
            if let Some(e) = self.active.surfaces.get(&t.base).filter(|e| e.made == Made::Depth) {
                let remake = self.depth_bindings.depth_pattern.is_some_and(|(_, custom)| custom) && e.samples > 1 && !e.locations;
                // An image a draw asked to feed back is made again with the loop's usage bit at the bind below (`regrow`): its preflight is asked here as a growth's is.
                let feedback_remake = e.feedback == Feedback::Asked;
                if e.layers < t.layers || remake || feedback_remake {
                    self.target_growth::<WHAT_IF>(t.base, t.layers.max(e.layers), remake, io.rec,
                        || self.depth_bindings.depth_pattern.is_some_and(|(_, custom)| custom), shadow.as_deref_mut(), false)?;
                }
                if let Some(s) = e.depth_layout.and_then(|d| d.stencil) {
                    let r = s.range();
                    let held = TargetSpec { layers: e.layers, ..t };
                    if self.refills.refill.stencil.contains(&r.base) && !e.stencil_absorbed
                        && held.stencil_fill(&self.refills.fills, Some(r), e.layers).is_none()
                    {
                        return Err(name::IMAGE_PLANE_BUFFER_WRITE);
                    }
                }
            }
        }
        // A bind of another format or size over memory an image of this base holds: a native engine's own image of the shape.
        // The planes of a depth target are the memory an earlier read or write made a colour image of (R32 over the depth
        // plane, R8 over the stencil plane): the depth image replaces each (see `holds_depth_plane`, `holds_stencil_plane`).
        // An image only reads made is the save's own and the depth image is made from the save; a written one hands its
        // bytes over (`import_plane`, recorded after the depth image exists). The depth image has as many layers as the
        // larger of the read's and the target's. Any other held image of another shape is parked below by `reshape`.
        let mut layers = t.layers;
        let mut planes: Vec<(u64, PlaneOf, Entry)> = Vec::new();
        // The HTILE-tiled stencil plane of a depth image this bind takes back from its lend: the lent image holds the plane.
        let mut stencil_kept = false;
        if depth {
            // An image of an earlier frame meets this frame's save first (`touch`): it may be replaced by a fresh one.
            if self.facts(t.base).is_some_and(|f| holds_depth_plane(&f, &t)) {
                self.touch(io, t.base, true, false);
            }
            if let Some(f) = self.facts(t.base).filter(|f| holds_depth_plane(f, &t)) {
                if self.active.surfaces.get(&t.base).is_some_and(|e| e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd))) {
                    return Err(name::SURFACE_ALIAS);
                }
                layers = layers.max(f.layers);
                if let Some(old) = self.take_surface(t.base) {
                    // The depth image the colour image's plane was exported from, lent and proved by the preflight
                    // (`depth_lend.rs`), is the image of the bind again: the plane's bytes are copied into it below.
                    let lent = self.wrote(t.base, &old) && depth_layout.is_some_and(|p| self.depth_import_matches(&t, p, t.base, &old));
                    planes.push((t.base, PlaneOf::Depth, old));
                    if lent {
                        stencil_kept = self.lend_stencil_matches(&t);
                        self.restore_lent(t.base);
                    }
                }
            }
        }
        let volume = t.form == ColorForm::Volume;
        let family = bind_family(&t);
        // The layers an image of this bind has (1 for a volume, whose slices are its depth), what the held image's layers are compared with.
        let held_layers = t.image_layers();
        // The planes the bind covers were taken above. A bind of a depth-and-stencil format is a shape like any other here
        // (the AskedShape `stencil` flag is for a texture read of a stencil format); a held depth-and-stencil image of
        // another shape stays with the checks below, which refuse it by name.
        let shape = AskedShape { family, stencil: false, plane_of_held: false, write: true };
        // Never write back a stale interpretation, even if the incoming range is current.
        if replace_stale {
            self.refills.refill.reshape_synced = None;
        } else {
            self.reshape_sync(io, t.base, &shape);
        }
        let mut off = Evaluation::off();
        let reshape = if WHAT_IF && let Some(visit) = &mut shadow {
            let generation = self.active.surfaces.get(&t.base).map_or(0, |entry| entry.image.as_raw());
            let result = if let Some(mut evaluation) = visit.resource_evaluation(ALIAS_ROW, "target_reshape", target_slot(part),
                Provenance::Exact { facts: "actual requested family, active and parked surfaces, and the command's binding" },
                generation, 0, "draw_target") {
                self.admit_reshape(&mut evaluation, t.base, &shape)
            } else {
                self.admit_reshape(&mut off, t.base, &shape)
            };
            visit.named(ALIAS, part, Outcome::Exact(result.is_ok()), Some(t.base), result.err().unwrap_or("-"));
            result
        } else {
            self.admit_reshape(&mut off, t.base, &shape)
        };
        let unproven = match reshape {
            Ok(Some(_)) if replace_stale => {
                // A stale view cannot be restored later through the new view's keys.
                if let Some(prior) = self.contents.parked.get_mut(&t.base).and_then(|v| v.last_mut()) {
                    prior.shadowed = true;
                    // The metadata invalidated this interpretation as a whole. No tail may survive.
                    prior.e.stale = true;
                }
                Some(true)
            }
            Ok(None) if replace_stale => return Err(self.put_back_planes(planes, name::SURFACE_ALIAS)),
            Ok(u) => u,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.initial_contents.reshape_refused", Err(self.put_back_planes(planes, why))),
        };
        // A target's image that has fewer layers than this bind names is made larger below (`grow`), so its first touch
        // of a later frame keeps it as it keeps any other image of the spec.
        let same = self.active.surfaces.get(&t.base).is_some_and(|e| family_of(e) == family && (e.layers >= held_layers || e.made == made));
        // An image of an earlier frame this frame meets for the first time: a whole-plane fill of its stencil plane that came
        // before this bind (a fill after it clears the image in `memory_filled`).
        let first_use = self.active.surfaces.get(&t.base).is_some_and(|e| e.touched != self.contents.frame_no);
        self.touch(io, t.base, same, t.compressed);
        if depth && t.stencil_base != 0 && t.stencil_base != t.base && self.depth_bindings.stencil_of.get(&t.stencil_base) != Some(&t.base) {
            if self.facts(t.stencil_base).is_some_and(|f| self.holds_stencil_plane_here(&f, &t)) {
                self.touch(io, t.stencil_base, true, false);
            }
            match self.facts(t.stencil_base) {
                Some(f) if self.holds_stencil_plane_here(&f, &t) => {
                    let (bound, compressed, wrote, range, held_layers) = {
                        let e = &self.active.surfaces[&t.stencil_base];
                        (e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd)), e.compressed(), self.wrote(t.stencil_base, e), e.range, e.layers)
                    };
                    if bound {
                        return Err(self.put_back_planes(planes, name::SURFACE_ALIAS));
                    }
                    // A lent depth image's tiled stencil plane (`StencilLend`): the image's own stencil aspect holds the values and the
                    // colour copy, which no one wrote since the export, is dropped.
                    let kept = stencil_kept && !compressed;
                    if !kept && wrote {
                        // A colour image supplies a plain stencil plane. AMD
                        // DB_STENCIL_INFO.TILE_STENCIL_DISABLE controls whether
                        // the plane's bytes alone hold its values.
                        if t.stencil_tiled || compressed {
                            return Err(self.put_back_planes(planes, name::TARGET_STENCIL_STORAGE_CHANGED));
                        }
                        let slice = stencil.map(|r| (r.base, r.len / u64::from(t.layers) * u64::from(held_layers)));
                        if range != slice || slice.is_none() {
                            return Err(self.put_back_planes(planes, name::TARGET_STENCIL_LAYOUT_CHANGED));
                        }
                    }
                    if let Some(old) = self.take_surface(t.stencil_base) {
                        planes.push((t.stencil_base, if kept { PlaneOf::StencilKept } else { PlaneOf::Stencil }, old));
                    }
                }
                Some(_) => return Err(self.put_back_planes(planes, name::SURFACE_ALIAS)),
                None => {}
            }
        }
        // A volume a texture made has no colour attachment usage and no 2D array compatibility (`createinfo::usage_by_features`): it is made again once as a
        // target's image, its slices copied on the GPU (`regrow_volume_target`).
        if volume && self.active.surfaces.get(&t.base).is_some_and(|e| e.volume && e.made == Made::Texture && family_of(e) == family) {
            if let Err(why) = self.regrow_volume_target(io, t.base) {
                return Err(self.put_back_planes(planes, why));
            }
        }
        if let Some(e) = self.held_target::<false>(t.base, part, None) {
            // The same base, format, size and level count with more layers than the image has: the image grows. A texture's
            // image does not (its layers are what its T# named); anything else is a real reinterpretation.
            if family_of(e) != family || (e.layers < held_layers && e.made != made) {
                return Err(self.put_back_planes(planes, name::SURFACE_ALIAS));
            }
            // A multisampled depth image rendered under custom sample locations has the flag for them (`msaaimg::create_flags`): one made without it
            // is made again, with its layers and contents (`regrow`), the first time it is so rendered.
            let remake = depth && self.depth_bindings.depth_pattern.is_some_and(|(_, custom)| custom) && e.samples > 1 && !e.locations;
            // An image a draw asked to feed back (`want_feedback`), colour or depth, is made again, once, with the loop's usage bit (`regrow`).
            let feedback_remake = e.feedback == Feedback::Asked;
            if e.layers < held_layers || remake || feedback_remake {
                if let Err(why) = self.regrow(io, t.base, t.layers.max(e.layers), remake) {
                    return Err(self.put_back_planes(planes, why));
                }
            }
            // A whole-plane fill on first touch applies only to the checked allocation.
            if first_use {
                let e = &self.active.surfaces[&t.base];
                let stencil = e.depth_layout.and_then(|d| d.stencil).map(|s| s.range());
                let t = TargetSpec { layers: e.layers, ..t };
                if let Some(b) = t.stencil_fill(&self.refills.fills, stencil, self.active.surfaces[&t.base].layers) {
                    self.clear_stencil_plane(io, t.base, b);
                }
            }
        } else {
            let depth_layout = depth_layout.map(|proof| proof.resized(layers)).transpose()?;
            let desc = target_desc(&TargetSpec { layers, ..t }, depth)?;
            let layout = target_layout(&t, &desc);
            // A whole-plane one-byte fill of the stencil plane the bind names: the stencil aspect is cleared to that byte
            // after the image is made, so the plane is no hole.
            let stencil = depth_layout.and_then(|d| d.stencil).map(|p| p.range());
            let t = TargetSpec { layers, ..t };
            let plane_fill = t.stencil_fill(&self.refills.fills, stencil, layers);
            let slice_extent = slice_extent(&layout, &desc);
            // A colour target with DCC whose old-core image the save holds whole: the native image is plain and takes
            // the saved values; no DCC byte is decoded. Else the DCC start hole stays. A recorded one-byte fill over its
            // memory keeps the hole too: the fill wrote the data bytes, not the DCC keys, so neither it nor the save is proven.
            // A depth target takes the saved depth plane of the old core's image the same way, with or without HTILE
            // (`saved_depth`): HTILE is never decoded, and a metadata fill of this frame is read after the image is made.
            let (dcc_saved, no_fill) = self.saved_target_color::<WHAT_IF>(io.arena, t, made, &layout, shadow.as_deref_mut(), part);
            // Replay text only (`--run-all`): the live game builds no line.
            if self.stand.on && t.compressed && !dcc_saved && self.frame_census.target_lines.len() < 96 {
                let why = self.target_meta_why(io.arena, &t, depth, layers, no_fill);
                self.frame_census.target_lines.push(why);
            }
            let plan = Plan {
                base: t.base,
                format: t.format,
                width: t.width,
                height: t.height,
                levels: t.levels,
                layers: if volume { 1 } else { layers },
                sw_mode: t.sw_mode,
                cube: false,
                volume,
                depth: if volume { t.layers } else { 1 },
                made,
                layout,
                slice_extent,
                start_hole: (t.compressed && !dcc_saved).then_some(if depth { name::TARGET_HTILE } else { name::TARGET_DCC }),
                stencil_hole: depth && t.stencil && plane_fill.is_none(),
                depth_layout,
                stencil_plane: if depth && t.stencil { Some((t.stencil_base, t.stencil_sw_mode)) } else { None },
                view: None,
                dcc_saved,
                dcc_clear: None,
                skip_layers: 0,
                samples: t.samples,
                locations: self.depth_bindings.depth_pattern.is_some_and(|(_, custom)| custom),
            };
            // The rows the ledger kept for the imported depth plane (what the read image's writers did) outlive the new image's
            // own creation records, as `grow` keeps them.
            let kept = planes.iter().find(|p| p.1 == PlaneOf::Depth && self.wrote(p.0, &p.2)).map(|p| self.keep_rows(t.base, p.2.layers));
            if let Err(why) = self.create_target::<WHAT_IF>(io, plan, unproven, !depth && !t.compressed, shadow.as_deref_mut(), part) {
                return rdna::decide!(P, evaluation, "draw.target.initial_contents.create_refused", Err(self.put_back_planes(planes, why)));
            }
            if let Some(kept) = kept {
                self.restore_rows(t.base, kept);
            }
            if let Some(b) = plane_fill {
                self.clear_stencil_plane(io, t.base, b);
            }
        }
        // A recorded whole-plane clear replaces this source. Avoid copying
        // obsolete values, which could require unrestricted depth transfers.
        if let Some((m, layers, index)) = meta.zip(whole_clear).and_then(|(m, layers)| {
            let plane = depth_layout?.depth?;
            let index = planes.iter().position(|(base, kind, old)| {
                *kind == PlaneOf::Depth && self.wrote(*base, old)
                    && plane.colour_source_cleared(DsPlane::Depth, *base, old, layers).is_ok()
            })?;
            Some((m, layers, index))
        }) {
            let recorded = match m.depth_clear(&self.refills.meta, &t, self.active.surfaces[&t.base].layers) {
                Some((fill, actual, value)) if actual == layers && value.stencil.is_none() => {
                    self.try_record_htile_clear(io, &t, m, fill, value, Some(layers), "depth import replacement")
                }
                _ => Err(name::TARGET_HTILE),
            };
            if let Err(why) = recorded {
                return Err(self.put_back_planes(planes, why));
            }
            let (base, _, old) = planes.swap_remove(index);
            self.drop_lend_of_colour(base, old.image);
            self.bury(old);
        }
        if let Err(why) = self.import_target_planes::<WHAT_IF>(io, &t, planes, shadow.as_deref_mut(), part) {
            return rdna::decide!(P, evaluation, "draw.target.initial_contents.import_refused", Err(why));
        }
        self.lend_done(t.base);
        // The stencil plane of a depth image is the image's stencil aspect: the T# at its base reads through it.
        // (A stencil-only target's stencil plane is the surface itself: its base is the image's base, nothing to alias.)
        if depth && t.stencil && t.has_depth() {
            self.depth_bindings.stencil_of.insert(t.stencil_base, t.base);
        }
        let mut clear = None;
        if let Some(m) = meta.filter(|_| !self.refills.meta.is_empty()) {
            let e = &self.active.surfaces[&t.base];
            if defer_clear && e.samples > 1 && e.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                if let Some((fill, slices, value)) = m.depth_clear(&self.refills.meta, &t, e.layers).filter(|(_, slices, value)| {
                    *slices == (t.slice, 1)
                        && e.check_htile_clear(m, &t, *slices, *value).is_ok()
                        && !self.refill_view_owed(t.base, (0, 0), *slices)
                }) {
                    clear = Some(DepthClearJob { image: e.image, target: t, meta: m, fill, slices, value });
                }
            }
            if clear.is_none() {
                self.meta_clear(io, &t, m)?;
            }
        }
        let image_aspect = self.active.surfaces[&t.base].aspect;
        // A combined host format can back a stencil-only guest. Only the stencil aspect is attached.
        let aspect = if depth && !t.has_depth() { vk::ImageAspectFlags::STENCIL } else { image_aspect };
        let ty = if t.slice_count == 1 { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY };
        let view = match self.target_view::<WHAT_IF>(
            t.base,
            ViewKey { ty: ty.as_raw(), format: t.format.as_raw(), aspect: aspect.as_raw(), comps: [0; 4], levels: (t.mip, 1), layers: (t.slice, t.slice_count), min_lod: 0, slices: (0, 0), purpose: if depth { Purpose::Depth } else { Purpose::Color } },
            shadow, part,
        ) {
            Ok(view) => view,
            Err(why) => return rdna::decide!(P, evaluation, "draw.target.initial_contents.view_refused", Err(why)),
        };
        let image = self.active.surfaces[&t.base].image;
        let surface = self.remember(Surface { base: t.base, image, view, format: t.format, extent: { let (width, height) = t.level_extent(); vk::Extent3D { width, height, depth: 1 } }, aspect, image_aspect }, true);
        rdna::decide!(P, evaluation, "draw.target.initial_contents.ready", Ok((surface, clear)))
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
}

/// Q asks for the native view of a checked subresource. The tiling tag
/// describes a same-texel-size native view. It never describes guest bytes
/// that a CPU upload can decode.
impl crate::gpu::native_frame::resource::ConversionTarget for crate::gpu::native_frame::resource::ImageLayout {
    fn target(
        &self,
        _profile: &crate::gpu::native_frame::resource::DeviceProfile,
        region: crate::gpu::native_frame::resource::Region,
    ) -> Result<crate::gpu::native_frame::resource::ConversionView, &'static str> {
        use crate::gpu::native_frame::resource::{ByteForm, ConversionView, Resource};
        self.check_native_region(region)?;
        let Resource::Image { span, .. } = region.resource else { return Err("conversion_requires_image") };
        let layout = &self.layout;
        let mip = &layout.mips[span.lo as usize];
        let bytes = format_table::aspect_bytes(self.format, self.aspect).ok_or("conversion_unknown_format")?;
        let block = format_table::color(self.format).map_or(
            format_table::Block { width: 1, height: 1, bytes },
            |color| color.block,
        );
        if layout.repack
            || mip.width != mip.texel_w.div_ceil(block.width)
            || mip.height != mip.texel_h.div_ceil(block.height)
            || 1u32.checked_shl(layout.elem_log2) != Some(block.bytes)
        {
            return Err("conversion_block_mismatch");
        }
        let form = if layout.linear && self.metadata.is_empty() {
            ByteForm::PlainLinear
        } else {
            ByteForm::Tiled(block)
        };
        Ok(ConversionView { format: self.format, aspect: self.aspect, form })
    }
}

#[cfg(test)]
#[test]
fn zreal80_replaces_four_depth_layers_without_unrestricted_copy() {
    use crate::gpu::native_frame::issue::{
        arena::Written, barrier::VkRecorder, seam::fakes::{HoleList, OneRun},
    };
    use crate::gpu::vk as gvk;
    use std::sync::Arc;

    let _device = crate::mem::test_state::DEVICE.lock();
    if let Err(why) = gvk::init() {
        eprintln!("depth clear readback skipped: {why}");
        return;
    }
    const BASE: u64 = 0x1000_0000;
    const META: u64 = BASE + 0x10_0000;
    const LAYERS: u32 = 4;
    let arena = OneRun { base: BASE, bytes: vec![0; 0x20_0000], save_holes: Vec::new() };
    let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    let mut holes = HoleList::default();
    let mut io = Io { arena: &arena, rec: &mut recorder, holes: &mut holes };
    let mut store = NativeImages::new();
    store.refills.transfer_caps = Some(TransferCaps::of_device(false));
    let t = TargetSpec {
        base: BASE, format: vk::Format::D32_SFLOAT, width: 64, height: 64, layers: LAYERS,
        slice: 0, slice_count: LAYERS, sw_mode: 24, compressed: true, stencil: false,
        stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1,
        form: ColorForm::Plain, conv: DepthConv::Exact,
    };
    let size = depth_layout::htile_stride(&t, true).unwrap() * u64::from(LAYERS);
    let meta = |depth: f32| MetaBind {
        base: META, size: Ok(size), pipe_aligned: true,
        kind: MetaKind::Htile { depth_bits: depth.to_bits(), stencil_clear: 0, tile_stencil_disabled: true },
    };

    store.refills.meta.add(META, META + size, metaclear::htile_word(0.125, false));
    let first = store.target(&mut io, t, Made::Depth, Some(meta(0.125)), None).unwrap();
    store.contents.ledger.cmd += 1;
    let words = [
        (BASE >> 8) as u32, (22 << 20) | (3 << 30), 15 | (63 << 14) | (1 << 31),
        4 | (5 << 3) | (6 << 6) | (7 << 9) | (24 << 20) | (13 << 28), LAYERS - 1, 0, 0, 0,
    ];
    let texture = texture_spec(&words).unwrap();
    store.depth_plane_to_colour(&mut io, &texture).unwrap();
    store.contents.ledger.record_levels(BASE, 0, 0, (0, LAYERS));
    store.contents.ledger.cmd += 1;
    assert_eq!(store.target(&mut io, t, Made::Depth, Some(meta(0.625)), None).err(),
        Some(IMAGE_REFILL_DEPTH_RANGE), "a depth import without a recorded clear still needs the copy offer");

    store.refills.meta.add(META, META + size, metaclear::htile_word(0.625, false));
    let restored = store.target(&mut io, t, Made::Depth, Some(meta(0.625)), None).unwrap();
    assert_eq!(restored.image, first.image);
    let layer_bytes = 64 * 64 * 4;
    let regions: Vec<_> = (0..LAYERS).map(|layer| (0, layer, 64, 64, layer_bytes * u64::from(layer))).collect();
    let bytes = recorder.read_image_regions(restored.image, restored.image_aspect,
        vk::ImageAspectFlags::DEPTH, &regions, layer_bytes * u64::from(LAYERS)).unwrap();
    assert_eq!(bytes.len() as u64, layer_bytes * u64::from(LAYERS));
    assert!(bytes.chunks_exact(4).all(|texel| texel == 0.625f32.to_le_bytes()));
    eprintln!("DEVICE-RUN depth clear compared {} bytes from four layers", bytes.len());

    // A later DB lifetime has its own clear. The previous color image can
    // carry compression state and have no usable lend. Its texels are irrelevant
    // only if that new clear covers the entire old range.
    let mut io = Io { arena: &arena, rec: &mut recorder, holes: &mut holes };
    store.contents.ledger.cmd += 1;
    store.depth_plane_to_colour(&mut io, &texture).unwrap();
    store.active.surfaces.get_mut(&BASE).unwrap().dcc = true;
    store.contents.ledger.record_levels(BASE, 0, 0, (0, LAYERS));
    store.contents.ledger.cmd += 1;
    let late = meta(0.375);
    assert_eq!(store.target(&mut io, t, Made::Depth, Some(late), None).err(), Some(name::TARGET_DEPTH_STORAGE_CHANGED));
    store.refills.meta.add(META, META + size / u64::from(LAYERS), metaclear::htile_word(0.375, false));
    assert_eq!(store.target(&mut io, t, Made::Depth, Some(late), None).err(), Some(name::TARGET_DEPTH_STORAGE_CHANGED));
    store.refills.meta.add(META, META + size, metaclear::htile_word(0.375, false));
    let replaced = store.target(&mut io, t, Made::Depth, Some(late), None).unwrap();
    assert_ne!(replaced.image, first.image);
    let bytes = recorder.read_image_regions(replaced.image, replaced.image_aspect,
        vk::ImageAspectFlags::DEPTH, &regions, layer_bytes * u64::from(LAYERS)).unwrap();
    assert!(bytes.chunks_exact(4).all(|texel| texel == 0.375f32.to_le_bytes()));
}
