//! M1 lane B: the colour and depth targets of a draw, from the CB and DB registers.
//!
//! Pure decoding, no device: which colour slots a draw writes, which depth and stencil aspects it tests or writes,
//! the formats (the native tables, `native_pass::tables`, which refuse what Vulkan cannot express), the pass identity
//! (consecutive draws with an equal [`Targets`] share one rendering instance), and the render area. The surfaces
//! themselves come from the seam's `ImageStore` (lane D); nothing here creates an image.
//!
//! Register addresses are the old core's, read from its draw path (`exec/draw.rs` `color_surface`, `depth_surface`,
//! `gfx_key_ahead`): CB_COLORn_BASE 0x28C60 + 0x3C n, _INFO +0x10, _VIEW +0xC (Mesa `gfx103.json` CB_COLOR0_VIEW: SLICE_START bits 12:0, SLICE_MAX bits 25:13), _BASE_EXT 0x28E40 + 4 n, _ATTRIB2 0x28EC0 + 4 n
//! (width and height), _ATTRIB3 0x28EE0 + 4 n (swizzle mode); DB_Z_INFO 0x28040, DB_STENCIL_INFO 0x28044,
//! DB_DEPTH_SIZE_XY 0x2801C, DB_Z_READ_BASE 0x28048 (+ HI 0x28068), DB_STENCIL_READ_BASE 0x2804C (+ HI 0x2806C).

#![allow(dead_code)]

use super::regs::Regs;
use crate::gpu::native_pass::direct::part::{scissor_of, stencil_consumed, DsFacts, DsRegs};
use crate::gpu::native_pass::tables;
use crate::gpu::offer_modes::Modes;
use ash::vk;

mod stencil_export;

mod reserved_bits;

pub const MAX_COLOR: usize = 8;

/// Refusal names of the target decode (stable: holes-<i>.txt is matched by them).
pub mod refusal {
    /// CB_COLOR_CONTROL.MODE is neither disabled nor normal (a metadata pass: eliminate, decompress, resolve).
    pub const CB_MODE_UNSUPPORTED: &str = "cb_mode_unsupported";
    /// A colour format, number type and swap pair the native table does not admit.
    pub const COLOR_FORMAT_UNMAPPED: &str = "color_format_unmapped";
    pub const DEPTH_FORMAT_UNMAPPED: &str = "depth_format_unmapped";
    /// Two written colour slots name one surface and an overlapping slice range (Vulkan has no defined result for one
    /// image subresource in two attachments). Slots on one base with disjoint slice ranges are layers of one array.
    pub const COLOR_SLOTS_ALIAS: &str = "color_slots_alias";
    /// More than one sample per pixel (PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES).
    pub const MSAA_UNSUPPORTED: &str = "msaa_unsupported";
    /// The draw is a depth or stencil clear (DB_RENDER_CONTROL): native has no clear of a region yet.
    pub const DEPTH_CLEAR_UNSUPPORTED: &str = "depth_clear_unsupported";
    /// A draw with no attachment whose render area (the game's scissors) is larger than the device's maxFramebufferWidth or
    /// maxFramebufferHeight (VUID-VkRenderingInfo-renderArea-07815 and -07816).
    pub const ATTACHLESS_AREA_OVER_DEVICE: &str = "attachless_area_over_device";
    /// A draw with no attachment, with a depth or stencil plane bound in DB_Z_INFO or DB_STENCIL_INFO, has DB_RENDER_CONTROL bits outside
    /// 4 to 6 and 13 set (a depth or stencil clear, a copy, DECOMPRESS_ENABLE): the registers act on that plane, which no
    /// native draw clears or copies; or any draw with no attachment has a bit above 13 set (no field of the register database). With no
    /// plane bound, bits 12:0 act on no surface and PS_INVOKE_DISABLE is a rasterizer discard; with one bound it is a depth and stencil
    /// only draw (`targetstate`).
    pub const ATTACHLESS_DB_RENDER_CONTROL: &str = "attachless_db_render_control";
    /// The pixel stage exports the stencil test or op value (DB_SHADER_CONTROL bits 1 and 2), stencil is tested, and the stencil
    /// test or an operation reads a reference value (not both faces ALWAYS with every operation KEEP).
    pub const STENCIL_EXPORT_UNSUPPORTED: &str = "stencil_export_unsupported";
    /// The pixel stage exports the stencil test value alone (DB_SHADER_CONTROL bit 1) on a device that offers VK_EXT_shader_stencil_export,
    /// and a stencil operation that Vulkan makes a REPLACE (ONES, REPLACE_TEST, REPLACE_OP, a logic operation as REPLACE) can run with a
    /// nonzero write mask: Vulkan stores the exported reference there, AMD stores the register's op value (or 0xFF).
    pub const STENCIL_EXPORT_REPLACE_OPVAL: &str = "stencil_export_replace_opval";
    /// A render target larger than 16384 or of no size.
    pub const TARGET_SIZE: &str = "target_size";
    /// DB_RENDER_CONTROL (0x28000) has a bit outside 4 to 6, 12 and 13 set on a draw that has an attachment and a depth or stencil plane bound
    /// (a copy, COPY_CENTROID, COPY_SAMPLE), or a bit above 13 set: `ATTACHLESS_DB_RENDER_CONTROL`'s rule for a draw
    /// that has one. With no plane bound the bits 12:0 are inert and PS_INVOKE_DISABLE is a rasterizer discard (`targetstate`).
    pub const DB_RENDER_CONTROL_UNSUPPORTED: &str = "db_render_control_unsupported";
    /// DB_DEPTH_CONTROL ENABLE_COLOR_WRITES_ON_DEPTH_FAIL (bit 30) or DISABLE_COLOR_WRITES_ON_DEPTH_PASS (bit 31) with a colour
    /// slot written and a depth or stencil test that can fail: Vulkan writes colour only for a fragment that passed every test.
    pub const DEPTH_RESULT_COLOR_WRITE_UNSUPPORTED: &str = "depth_result_color_write_unsupported";
    /// CB_COLOR_CONTROL.DEGAMMA_ENABLE (bit 3) with a colour slot written.
    pub const CB_DEGAMMA_UNSUPPORTED: &str = "cb_degamma_unsupported";
    /// A written depth or stencil plane whose write base (DB_Z_WRITE_BASE, DB_STENCIL_WRITE_BASE, with their HI words) is not its
    /// read base: Vulkan has one image address for the read and the write of an attachment.
    pub const DEPTH_WRITE_BASE_DIFFERS: &str = "depth_write_base_differs";
    /// A bound depth or stencil plane marked PARTIALLY_RESIDENT (DB_Z_INFO bit 12, DB_STENCIL_INFO bit 12).
    pub const TARGET_PARTIALLY_RESIDENT: &str = "target_partially_resident";
    /// A written slot whose CB_COLORn_INFO FAST_CLEAR (bit 13) or COMPRESSION (bit 14) is set, or whose CMASK or FMASK base is not
    /// zero: surface contents that live partly in colour-clear and fragment-mask metadata the native image does not carry.
    pub const TARGET_CMASK_FMASK_UNMODELED: &str = "target_cmask_fmask_unmodeled";
    /// A written slot whose CB_COLORn_INFO LINEAR_GENERAL (bit 7) is set.
    pub const TARGET_LINEAR_GENERAL_UNMODELED: &str = "target_linear_general_unmodeled";
    /// A written slot whose CB_COLORn_ATTRIB FORCE_DST_ALPHA_1 (bit 17) is set.
    pub const TARGET_FORCE_DST_ALPHA_UNSUPPORTED: &str = "target_force_dst_alpha_unsupported";
    /// A written slot whose CB_COLORn_ATTRIB3 RESOURCE_TYPE is 3 (the values 0, 1 and 2 are the image rule's).
    pub const TARGET_RESOURCE_TYPE_UNMODELED: &str = "target_resource_type_unmodeled";
    /// A written slot whose CB_COLORn_VIEW SLICE_MAX (bits 25:13, Mesa gfx103.json) names a layer of 2048 or more, or has a bit set
    /// in 31:30 that the image rule's view-slice reader takes as a high bit of its own.
    pub const TARGET_VIEW_SLICE_MAX_WIDE: &str = "target_view_slice_max_wide";
    /// Variable rate shading state set: CB_COLORn_ATTRIB3.VRS_RATE_HINT_ENABLE, DB_HTILE_SURFACE.VRS_HTILE_ENCODING, or
    /// DB_VRS_OVERRIDE_CNTL's combiner mode not PASSTHRU.
    pub const VRS_UNSUPPORTED: &str = "vrs_unsupported";
    /// CB_COVERAGE_OUT_CONTROL.COVERAGE_OUT_ENABLE with a colour slot written.
    pub const COVERAGE_OUT_UNSUPPORTED: &str = "coverage_out_unsupported";
    /// SX_PS_DOWNCONVERT names an export conversion (a value other than 0, NO_CONVERSION) for a written slot.
    pub const SX_DOWNCONVERT_UNSUPPORTED: &str = "sx_downconvert_unsupported";
    /// DB_SHADER_CONTROL.PRIMITIVE_ORDERED_PIXEL_SHADER (bit 16).
    pub const POPS_UNSUPPORTED: &str = "pops_unsupported";
    /// DB_SHADER_CONTROL.PRE_SHADER_DEPTH_COVERAGE_ENABLE (bit 23).
    pub const POST_DEPTH_COVERAGE_UNSUPPORTED: &str = "post_depth_coverage_unsupported";
    /// CB_COLORn_INFO.BLEND_OPT_DONT_RD_DST (22:20) or BLEND_OPT_DISCARD_PIXEL (25:23) with a value of 2 to 7 on a written slot: the
    /// `BlendOpt` enum (`FORCE_OPT_ENABLE_IF_SRC_A_0` ...) forces the destination read or the pixel to be skipped for a source value; 0
    /// (AUTO) and 1 (FORCE_OPT_DISABLE, the plain path) are the admitted values.
    pub const TARGET_BLEND_OPT_FORCED: &str = "target_blend_opt_forced";
    /// CB_COLORn_INFO.NBC_TILING (bit 31) on a written slot: a tiling variant of the surface, the layout the image rule reads from the swizzle mode.
    pub const TARGET_NBC_TILING_UNMODELED: &str = "target_nbc_tiling_unmodeled";
    /// CB_COLORn_INFO.DCC_ENABLE with CB_COLORn_DCC_CONTROL.LOSSY_RGB_PRECISION or LOSSY_ALPHA_PRECISION not zero: lossy colour compression
    /// changes the stored colours.
    pub const TARGET_DCC_LOSSY_UNMODELED: &str = "target_dcc_lossy_unmodeled";
    /// CB_COLORn_PITCH.TILE_MAX or CB_COLORn_SLICE.TILE_MAX not zero on a written slot: a pitch or slice the native image (width and height from
    /// CB_COLORn_ATTRIB2, layout from the swizzle mode) does not take.
    pub const TARGET_PITCH_SLICE_UNMODELED: &str = "target_pitch_slice_unmodeled";
    /// SX_MRTn_BLEND_OPT not zero, or SX_BLEND_OPT_EPSILON's field for the slot not zero, on a written slot: the export unit is told which
    /// components the blend may ignore, or treats values within an epsilon of 0 or 1 as exact.
    pub const SX_BLEND_OPT_UNMODELED: &str = "sx_blend_opt_unmodeled";
    /// CB_COLORn_INFO.BLEND_CLAMP (bit 15) is 0 on a slot that blends a UNORM, SNORM or SRGB format (the AMD driver rule sets it, see
    /// `conversion_holes`): the draw is made as Vulkan makes it, which clamps a fixed-point attachment before the blend. A named hole, not a refusal.
    pub const BLEND_CLAMP_OFF: &str = "blend_clamp_off_vulkan_clamps";
    /// CB_COLORn_INFO.BLEND_CLAMP is 1 on a slot that blends a format that is not UNORM, SNORM or SRGB (the AMD driver rule clears it):
    /// Vulkan clamps no floating-point or integer attachment, so the draw is made without the clamp the game asked for. A named hole.
    pub const BLEND_CLAMP_ON_UNCLAMPED: &str = "blend_clamp_on_vulkan_does_not_clamp";
    /// CB_COLORn_INFO.ROUND_MODE (bit 18) is not the AMD driver rule for the slot's format (0 for UNORM, SNORM and SRGB, 1 otherwise): the
    /// draw is made with the card's own per-format conversion. A named hole, not a refusal.
    pub const ROUND_MODE_OFF: &str = "round_mode_off_format_rule";
    /// DB_RENDER_OVERRIDE.FORCE_COLOR_KILL (bit 10) or DB_RENDER_OVERRIDE2.DISABLE_COLOR_ON_VALIDATION (bit 7) with a colour slot written.
    pub const TARGET_COLOR_KILL_UNMODELED: &str = "target_color_kill_unmodeled";
    /// DB_SHADER_CONTROL.EXEC_ON_HIER_FAIL (bit 9) or EXEC_IF_OVERLAPPED (bit 17), or DB_RENDER_OVERRIDE.FORCE_SHADER_Z_ORDER (bit 6): the
    /// depth block is told to run the pixel stage for fragments it would skip, or to order the test against the shader.
    pub const DB_SHADER_ORDER_UNMODELED: &str = "db_shader_order_unmodeled";
    /// DB_SHADER_CONTROL.CONSERVATIVE_Z_EXPORT value 3, EXPORT_RESERVED (0, 1 and 2 are the promises `ConservativeZExport` names).
    pub const CONSERVATIVE_Z_EXPORT_RESERVED: &str = "conservative_z_export_reserved";
    /// DB_SHADER_CONTROL.ALPHA_TO_MASK_DISABLE (bit 11) with DB_ALPHA_TO_MASK.ALPHA_TO_MASK_ENABLE (bit 0) set: alpha to mask is enabled and
    /// disabled for the shader at once; the native alpha to coverage reads the enable alone.
    pub const ALPHA_TO_MASK_DISABLE_WITH_ENABLE: &str = "alpha_to_mask_disable_with_enable";
    /// DB_EQAA (0x28804) with a named field not zero: the sample configuration of an EQAA surface (anchor samples, iterated samples,
    /// over-rasterization, coverage-to-mask sample counts).
    pub const TARGET_EQAA_UNMODELED: &str = "target_eqaa_unmodeled";
    /// DB_SRESULTS_COMPARE_STATE0 or 1 with ENABLE (bit 24) set while a depth or stencil plane is bound: a stencil-results compare.
    pub const DB_SRESULTS_COMPARE_UNMODELED: &str = "db_sresults_compare_unmodeled";
    /// DB_SHADER_CONTROL.Z_ORDER 2 (RE_Z) or 3 (EARLY_Z_THEN_RE_Z) with DEPTH_BEFORE_SHADER clear and a pixel program that writes memory: Mesa's
    /// table says re-Z "doesn't make sense" for such a program, and no source gives what a re-test does to its writes (round R6c).
    pub const Z_ORDER_REZ_WITH_MEMORY_WRITES: &str = "z_order_rez_with_memory_writes";
    /// DB_SHADER_CONTROL.Z_ORDER 1 (EARLY_Z_THEN_LATE_Z) with DEPTH_BEFORE_SHADER clear and a pixel program that writes memory, where neither
    /// Vulkan form of "tests before the shader" gives the hardware's result: the program exports a depth or stencil value, or it can change the
    /// late test (kill, sample mask, coverage to mask, alpha to mask) while the draw writes depth or stencil and the device has no
    /// EarlyAndLateFragmentTests.
    pub const Z_ORDER_EARLY_WITH_MEMORY_WRITES_UNEXPRESSIBLE: &str = "z_order_early_with_memory_writes_unexpressible";
    /// DB_SHADER_CONTROL.EXEC_ON_NOOP clear with tests before the shader, a pixel program that writes memory and no colour slot written: PAL says
    /// the depth block then "turns off the PS" (its memory writes with it); Vulkan runs the program.
    pub const EXEC_ON_NOOP_OFF_WITH_MEMORY_WRITES: &str = "exec_on_noop_off_with_memory_writes";
    /// A pixel stage known only by its analysis (`StageIo::of_plan`): whether its program writes memory is not known, so the order of the
    /// depth and stencil tests against it is not decided (nothing of such a stage runs).
    pub const PIXEL_WRITES_MEMORY_UNKNOWN: &str = "pixel_writes_memory_unknown";
}

/// Context register by byte address (0x28000..).
#[inline]
pub fn ctx(regs: &Regs, a: u32) -> u32 {
    a.checked_sub(0x28000).and_then(|o| regs.ctx.get((o / 4) as usize)).copied().unwrap_or(0)
}

/// What decides which colour slots a draw writes: CB_TARGET_MASK & CB_SHADER_MASK, SPI_SHADER_COL_FORMAT, and the
/// pixel stage's MRT mask (`Output::mrt_mask`). The old core's rule (`gfx_key_ahead`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorSelect {
    pub write_masks: u32,
    pub col_format: u32,
    pub mrt_mask: u32,
}

impl ColorSelect {
    pub fn of(regs: &Regs, mrt_mask: u32) -> ColorSelect {
        ColorSelect { write_masks: ctx(regs, 0x28238) & ctx(regs, 0x2823C), col_format: ctx(regs, 0x28714), mrt_mask }
    }

    /// The channels slot `i` writes (4 bits), 0: the slot is not drawn to.
    pub fn mask(&self, i: usize) -> u8 {
        if self.mrt_mask & (1 << i) == 0 || (self.col_format >> (4 * i)) & 0xF == 0 {
            return 0;
        }
        ((self.write_masks >> (4 * i)) & 0xF) as u8
    }
}

/// One colour attachment: what identifies its surface and what it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTarget {
    pub slot: u8,
    pub base: u64,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    /// CB_COLORn_ATTRIB3 swizzle mode (the surface identity, with the base).
    pub sw_mode: u32,
    /// CB_COLORn_VIEW SLICE_START and SLICE_MAX: the array layers the slot renders to (the pass identity, with the base).
    pub slices: (u32, u32),
}

/// The depth and stencil attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthTarget {
    pub base: u64,
    /// 0 when the surface has no stencil plane.
    pub stencil_base: u64,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub has_depth: bool,
    pub has_stencil: bool,
}

/// The attachments of one draw. Equal values share a rendering instance (a pass group).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Targets {
    pub colors: [Option<ColorTarget>; MAX_COLOR],
    pub depth: Option<DepthTarget>,
    /// The render area of a draw with no attachment (a rendering instance with no colour, depth or stencil attachment), from the
    /// game's scissors (`attachless_area`). None for every draw that has an attachment, so those draws' equality, and with it their
    /// pass identity, is what it was.
    pub attachless: Option<(u32, u32)>,
    /// The rasterizer's samples and where they are (`msaa::decide`): one sample for every draw of the saved frames. Part of the pass identity: a
    /// draw of another sample count or other sample locations cannot share a rendering instance (Vulkan: every attachment has the rasterization
    /// count, and with `variableSampleLocations` false the locations hold for the whole instance).
    pub raster: super::msaa::Raster,
}

impl Targets {
    /// Highest written slot + 1 (the colour attachment count of the rendering, interior holes included).
    pub fn color_count(&self) -> usize {
        self.colors.iter().rposition(Option::is_some).map_or(0, |i| i + 1)
    }

    /// The render area: the smallest attachment extent (all of a draw's attachments have the pass's size), or, for a draw with no
    /// attachment, the area its scissors give (`attachless_area`).
    pub fn area(&self) -> Option<(u32, u32)> {
        let sizes = self.colors.iter().flatten().map(|c| (c.width, c.height)).chain(self.depth.map(|d| (d.width, d.height)));
        sizes.reduce(|a, b| (a.0.min(b.0), a.1.min(b.1))).or(self.attachless)
    }

    /// The guest base of the first surface (a hole's `Area::surface`).
    pub fn first_base(&self) -> Option<u64> {
        self.colors.iter().flatten().next().map(|c| c.base).or(self.depth.map(|d| d.base))
    }
}

/// The planes the draw's depth view makes read-only: DB_DEPTH_VIEW (0x28008) bit 24 `Z_READ_ONLY` and bit 25
/// `STENCIL_READ_ONLY` (AMD's register database, `gfx10.json` `DB_DEPTH_VIEW`). A read-only plane is tested and never written,
/// whatever DB_DEPTH_CONTROL and DB_STENCIL_CONTROL say: it is Vulkan's read-only attachment layout for that plane. Pure.
pub(in crate::gpu) fn depth_view_read_only(regs: &Regs) -> (bool, bool) {
    let view = ctx(regs, 0x28008);
    (view & (1 << 24) != 0, view & (1 << 25) != 0)
}

/// DB_STENCIL_CONTROL (0x2842C) as the draw's stencil operations: every operation KEEP (0) when the view makes the stencil
/// plane read-only (the test still runs; no operation writes).
pub(in crate::gpu) fn stencil_control(regs: &Regs) -> u32 {
    if depth_view_read_only(regs).1 { 0 } else { ctx(regs, 0x2842C) }
}

/// The depth and stencil registers of a draw as `DsRegs` takes them, for the bound format's aspects. A plane the depth view
/// makes read-only is not written: the depth write enable (DB_DEPTH_CONTROL bit 2) reads clear and the stencil operations
/// read KEEP.
pub(in crate::gpu) fn ds_regs(regs: &Regs, depth_aspect: bool, stencil_aspect: bool) -> DsRegs {
    let (z_ro, _) = depth_view_read_only(regs);
    let dctl = ctx(regs, 0x28800);
    DsRegs {
        depth_aspect,
        stencil_aspect,
        zinfo: ctx(regs, 0x28040),
        dctl: if z_ro { dctl & !4 } else { dctl },
        db_render: ctx(regs, 0x28000),
        sctl: stencil_control(regs),
        refm: ctx(regs, 0x28430),
        refm_bf: ctx(regs, 0x28434),
        shader_control: ctx(regs, 0x2880C),
        export_tune: false,
    }
}

/// The fields of a written colour slot's registers that no native image can express, each refused by name (the rows of coverage
/// round R6; `FIELDS` lists them with the others). One read of each of the slot's six registers; no allocation. The values are
/// the register database's (Mesa `gfx103.json`, AMD's `gc_10_3_0_sh_mask.h` names), the consequence is Vulkan's: the native image is a
/// plain single-sample image of `sw_mode`'s layout with no colour-clear or fragment-mask metadata (the DCC metadata is the image
/// rule's, `images::target_spec`).
fn slot_fields(regs: &Regs, n: u32, log2: u32) -> Result<(), &'static str> {
    let info = ctx(regs, 0x28C70 + 0x3C * n);
    if info & (1 << 7) != 0 {
        return Err(refusal::TARGET_LINEAR_GENERAL_UNMODELED);
    }
    let attrib = ctx(regs, 0x28C74 + 0x3C * n);
    // CB_COLORn_ATTRIB NUM_SAMPLES (bits 14:12) and NUM_FRAGMENTS (16:15), each a log2: both the rasterizer's count (`msaa::slot_samples`);
    // more samples than fragments is EQAA. With a one-sample rasterizer this is the refusal of every count above one it always was.
    super::msaa::slot_samples(attrib, log2)?;
    if attrib & (1 << 17) != 0 {
        return Err(refusal::TARGET_FORCE_DST_ALPHA_UNSUPPORTED);
    }
    if info & (3 << 13) != 0
        || ctx(regs, 0x28C7C + 0x3C * n) != 0
        || ctx(regs, 0x28C84 + 0x3C * n) != 0
        || ctx(regs, 0x28E60 + 4 * n) & 0xFF != 0
        || ctx(regs, 0x28E80 + 4 * n) & 0xFF != 0
    {
        return Err(refusal::TARGET_CMASK_FMASK_UNMODELED);
    }
    let a3 = ctx(regs, 0x28EE0 + 4 * n);
    if (a3 >> 24) & 3 == 3 {
        return Err(refusal::TARGET_RESOURCE_TYPE_UNMODELED);
    }
    if a3 >> 31 != 0 {
        return Err(refusal::VRS_UNSUPPORTED);
    }
    // CB_COLORn_VIEW (Mesa `gfx103.json`): SLICE_START bits 12:0, SLICE_MAX bits 25:13, MIP_LEVEL bits 29:26; bits 31:30 are no field and
    // `images::color_view_slices` reads nothing from them. Vulkan, Image Creation Limits: "VkImageFormatProperties::maxArrayLayers is
    // VkPhysicalDeviceLimits::maxImageArrayLayers", a device limit; a SLICE_MAX of 2048 or more (bits 25:24) is not a layer the native
    // image is sized for (`images::color_target_spec` takes the slices the slots name), so it is refused by name.
    if ctx(regs, 0x28C6C + 0x3C * n) & (3 << 24) != 0 {
        return Err(refusal::TARGET_VIEW_SLICE_MAX_WIDE);
    }
    // The fields below name no Vulkan state and no source defines them on a written slot (rows of round R6b, `FIELDS`). Per written slot
    // a dozen word reads and compares, all at state decode.
    // CB_COLORn_INFO (Mesa `gfx103.json`): BLEND_OPT_DONT_RD_DST 22:20 and BLEND_OPT_DISCARD_PIXEL 25:23 (enum BlendOpt:
    // 0 FORCE_OPT_AUTO, 1 FORCE_OPT_DISABLE, 2 to 7 FORCE_OPT_ENABLE_IF_SRC_*), DCC_ENABLE 28, NBC_TILING 31.
    // SIMPLE_FLOAT (bit 17) 0 and 1 are both taken, and BLEND_BYPASS (bit 16) is the draw's blend rule for the slot: `targetstate`.
    if (info >> 20) & 7 >= 2 || (info >> 23) & 7 >= 2 {
        return Err(refusal::TARGET_BLEND_OPT_FORCED);
    }
    if info >> 31 != 0 {
        return Err(refusal::TARGET_NBC_TILING_UNMODELED);
    }
    // DCC_ENABLE with a lossy precision: CB_COLORn_DCC_CONTROL LOSSY_RGB_PRECISION bits 13:10, LOSSY_ALPHA_PRECISION bits 17:14.
    if info & (1 << 28) != 0 && ctx(regs, 0x28C78 + 0x3C * n) & (0xFF << 10) != 0 {
        return Err(refusal::TARGET_DCC_LOSSY_UNMODELED);
    }
    // CB_COLORn_PITCH.TILE_MAX bits 10:0 and CB_COLORn_SLICE.TILE_MAX bits 21:0.
    if ctx(regs, 0x28C64 + 0x3C * n) & 0x7FF != 0 || ctx(regs, 0x28C68 + 0x3C * n) & 0x3F_FFFF != 0 {
        return Err(refusal::TARGET_PITCH_SLICE_UNMODELED);
    }
    // SX_MRTn_BLEND_OPT: the six named option fields (bits 2:0, 6:4, 10:8, 18:16, 22:20, 26:24); SX_BLEND_OPT_EPSILON: slot n's nibble.
    if ctx(regs, 0x28760 + 4 * n) & 0x0777_0777 != 0 || (ctx(regs, 0x28758) >> (4 * n)) & 0xF != 0 {
        return Err(refusal::SX_BLEND_OPT_UNMODELED);
    }
    Ok(())
}

/// What the pixel stage's program must declare so Vulkan orders the depth and stencil tests against it as the hardware does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Declare {
    /// Nothing: Vulkan's default order (the program runs, then the tests), the order LATE_Z names, or an order that cannot be seen because the
    /// program writes no memory.
    Nothing,
    /// EarlyFragmentTests (SPIR-V execution mode 9): DEPTH_BEFORE_SHADER, or EARLY_Z_THEN_LATE_Z for a program that writes memory where the late
    /// test cannot change the result.
    EarlyFragmentTests,
    /// EarlyAndLateFragmentTests (the AMD or EXT execution mode, for a device that offers it): the early test culls the program, the late test
    /// follows it, as EARLY_Z_THEN_LATE_Z does.
    EarlyAndLateFragmentTests,
}

/// DB_SHADER_CONTROL's Z_ORDER (bits 5:4), DEPTH_BEFORE_SHADER (12) and EXEC_ON_NOOP (10) against the pixel program, rows ctx-0499 and ctx-0504
/// (round R6c). `writes_memory` is `rdna::translate::writes_memory` of the pixel code, `color_written` whether the draw writes any colour slot
/// (`Targets::color_count() > 0`), `facts` the depth decision, `early_and_late` whether the device offers EarlyAndLateFragmentTests. One
/// register read and about ten bit tests per draw whose program writes memory; a draw whose program writes none returns at once (no GPU work:
/// the declaration is part of the program, and it makes the hardware run fewer invocations, never more).
///
/// Sources (saved under the coverage public folder, `r6c/`):
/// * Mesa `si_state_shaders.cpp`, the table above the DB_SHADER_CONTROL setup: (early Z/S, writes_mem) 1b false false: Z_ORDER EarlyZ_Then_LateZ,
///   EXEC_ON_HIER_FAIL 0, EXEC_ON_NOOP 0; 2 false true: LateZ, 1, 0; 3 true false: EarlyZ_Then_LateZ, 0, 0; 4 true true: EarlyZ_Then_LateZ, 0, 1.
///   "In cases 3 and 4, HW will force Z_ORDER to EarlyZ regardless of what's set in the register. In case 2, NOOP_CULL is a don't care field. In
///   case 2, 3 and 4, ReZ doesn't make sense." The same program-to-register mapping in Mesa `radv_shader_graphics.c` (z_order is LATE_Z only for
///   a program that writes memory without early tests). Enum ZOrder: LATE_Z 0, EARLY_Z_THEN_LATE_Z 1, RE_Z 2, EARLY_Z_THEN_RE_Z 3.
/// * PAL `gfx9AbiToPipelineRegisters.h`: "Set EXEC_ON_NOOP to 1 to disallow the DB from turning off the PS entirely ... Without this bit set,
///   the DB will check the CB_TARGET_MASK and turn off the PS if no consumers of the shader are present." PAL `PsAllowsPunchout` reads
///   EXEC_ON_HIER_FAIL, EXEC_ON_NOOP and Z_ORDER together.
/// * Vulkan, Fragment Operations: the depth and stencil tests follow fragment shading unless the program declares EarlyFragmentTests ("fragment
///   shading ... operations must be performed after sample counting"); with EarlyAndLateFragmentTests and no DepthReplacing or
///   StencilRefReplacing, shading is likewise performed after sample counting and the late test still runs.
///
/// The rule:
/// * DEPTH_BEFORE_SHADER set: the hardware forces the early test whatever Z_ORDER says (Mesa, cases 3 and 4): EarlyFragmentTests, Z_ORDER
///   ignored (a Z_ORDER of RE_Z is read the same: "regardless of what's set in the register"). This is the program's `Spec::early_tests` already.
/// * Clear, program writes no memory: no order of the tests can be seen in what is drawn (Mesa picks EarlyZ_Then_LateZ or EarlyZ_Then_ReZ for one
///   program by speed alone, rows 1a and 1b): every Z_ORDER value declares nothing.
/// * Clear, program writes memory: LATE_Z (0) is the order Vulkan has by default and what Mesa writes for that case: nothing. EARLY_Z_THEN_LATE_Z
///   (1) lets the early test keep the program from running for a fragment it rejects, which Vulkan gives only with a declared early test:
///   EarlyAndLateFragmentTests when the device offers it (the late test also stays), else EarlyFragmentTests when the late test cannot change the
///   result, else refused by name. RE_Z (2) and EARLY_Z_THEN_RE_Z (3) have no source for a memory-writing program: refused by name.
/// * EXEC_ON_NOOP clear, tests before the shader, program writes memory, no colour slot written: the hardware may turn the program off; refused
///   by name. With a colour slot written there is a consumer and the program runs for every fragment that passes, as in Vulkan. With the late
///   order (case 2) the field is a don't care (Mesa). A program that writes no memory has nothing to lose when it is turned off. EXEC_ON_NOOP
///   set runs the program for every fragment the tests let through, as Vulkan does.
pub(in crate::gpu) fn pixel_order(regs: &Regs, facts: &DsFacts, color_written: bool, writes_memory: bool, early_and_late: bool) -> Result<Declare, &'static str> {
    pixel_order_words(ctx(regs, 0x2880C), ctx(regs, 0x28B70), facts, color_written, writes_memory, early_and_late)
}

/// `pixel_order` over the two words it reads, DB_SHADER_CONTROL (`shader`) and DB_ALPHA_TO_MASK (`alpha_to_mask`).
fn pixel_order_words(shader: u32, alpha_to_mask: u32, facts: &DsFacts, color_written: bool, writes_memory: bool, early_and_late: bool) -> Result<Declare, &'static str> {
    if !writes_memory {
        return Ok(if shader & (1 << 12) != 0 { Declare::EarlyFragmentTests } else { Declare::Nothing });
    }
    let declare = match (shader >> 4) & 3 {
        _ if shader & (1 << 12) != 0 => Declare::EarlyFragmentTests,
        0 => Declare::Nothing,
        1 => {
            // The program exports a depth or stencil value (bits 0 to 2): neither Vulkan form tests before such a program.
            if shader & 7 != 0 {
                return Err(refusal::Z_ORDER_EARLY_WITH_MEMORY_WRITES_UNEXPRESSIBLE);
            }
            // The late test of the hardware can drop a fragment after the program (KILL_ENABLE bit 6, COVERAGE_TO_MASK_ENABLE bit 7,
            // MASK_EXPORT_ENABLE bit 8, DB_ALPHA_TO_MASK bit 0), which matters only when it also decides a depth or stencil write.
            let late_matters = (facts.z_write || facts.s_write) && (shader & 0x1C0 != 0 || alpha_to_mask & 1 != 0);
            if early_and_late {
                Declare::EarlyAndLateFragmentTests
            } else if late_matters {
                return Err(refusal::Z_ORDER_EARLY_WITH_MEMORY_WRITES_UNEXPRESSIBLE);
            } else {
                Declare::EarlyFragmentTests
            }
        }
        _ => return Err(refusal::Z_ORDER_REZ_WITH_MEMORY_WRITES),
    };
    if declare != Declare::Nothing && shader & (1 << 10) == 0 && !color_written {
        return Err(refusal::EXEC_ON_NOOP_OFF_WITH_MEMORY_WRITES);
    }
    Ok(declare)
}

/// The depth and stencil decision of a draw from its own registers, as `decode` makes it (`depth_of`: the planes the surface registers
/// bind, `ds_regs`), without the surface: the facts `pixel_order` reads, for a caller that has no `Targets` (the stage decode). A few register
/// reads.
pub(in crate::gpu) fn ds_facts_of(regs: &Regs) -> DsFacts {
    let (zfmt, stencil) = (ctx(regs, 0x28040) & 3, ctx(regs, 0x28044) & 1 != 0);
    ds_regs(regs, zfmt != 0, stencil).facts()
}

/// What the draw's pixel stage declares for the order of its tests (`pixel_order`), for a draw whose targets are decoded: `writes_memory` is
/// `StageIo::writes_memory` (None, a stage known only by its analysis: refused by name, nothing of it runs), `early_and_late` the device's
/// offer (`offer_modes::Modes::early_and_late`). The refusal names are `pixel_order`'s. One call per draw: a draw whose program writes no memory
/// returns at once (the order of the tests cannot be seen in what it draws).
pub(in crate::gpu) fn pixel_order_of(regs: &Regs, facts: &DsFacts, t: &Targets, writes_memory: Option<bool>, early_and_late: bool) -> Result<Declare, &'static str> {
    let writes = writes_memory.ok_or(refusal::PIXEL_WRITES_MEMORY_UNKNOWN)?;
    pixel_order(regs, facts, t.color_count() > 0, writes, early_and_late)
}

/// The declaration a pixel program carries in its spec (`Spec::tests_declare`) for the order of the tests, from the program and the draw's
/// DB_SHADER_CONTROL word alone, so that one program has one form whatever the draw binds (the store's key holds it, and the stage decode and the
/// store builder both make it here): only a program that writes memory, with DEPTH_BEFORE_SHADER clear (that bit is `Spec::early_tests`, whose
/// keys stay as they were) and an EARLY_Z_THEN_LATE_Z order, declares anything. It is `pixel_order` for a draw that writes neither depth nor
/// stencil and has a colour consumer: what depends on the draw (a late test that matters to a depth or stencil write, a missing colour consumer)
/// is the draw's refusal (`pixel_order_of`, which a draw that does not get this declaration cannot pass), never a second form of the program.
pub(in crate::gpu) fn tests_declare_of(shader: u32, writes_memory: bool, early_and_late: bool) -> rdna::translate::TestsDeclare {
    use rdna::translate::TestsDeclare;
    const NO_DEPTH_WRITES: DsFacts = DsFacts { has_z: false, has_s: false, z_test: false, z_write: false, s_test: false, s_write: false, clear_z: false, clear_s: false, refm: 0, refm_bf: 0 };
    if !writes_memory || shader & (1 << 12) != 0 {
        return TestsDeclare::Nothing;
    }
    match pixel_order_words(shader, 0, &NO_DEPTH_WRITES, true, true, early_and_late) {
        Ok(Declare::EarlyFragmentTests) => TestsDeclare::EarlyFragmentTests,
        Ok(Declare::EarlyAndLateFragmentTests) => TestsDeclare::EarlyAndLateFragmentTests,
        _ => TestsDeclare::Nothing,
    }
}

/// The state fields of a draw (not of one surface) that no native draw can express, refused by name once per draw: one read each of
/// CB_COLOR_CONTROL, SX_PS_DOWNCONVERT, CB_COVERAGE_OUT_CONTROL, DB_DEPTH_CONTROL, DB_SHADER_CONTROL, DB_VRS_OVERRIDE_CNTL and, with a
/// plane bound, DB_Z_INFO, DB_STENCIL_INFO and DB_HTILE_SURFACE. `colors` are the written slots, `facts` the depth decision.
fn draw_fields(regs: &Regs, colors: &[Option<ColorTarget>; MAX_COLOR], facts: &DsFacts, log2: u32) -> Result<(), &'static str> {
    let any_color = colors.iter().any(Option::is_some);
    if any_color {
        if ctx(regs, 0x28808) & (1 << 3) != 0 {
            return Err(refusal::CB_DEGAMMA_UNSUPPORTED);
        }
        if ctx(regs, 0x28428) & 1 != 0 {
            return Err(refusal::COVERAGE_OUT_UNSUPPORTED);
        }
        let down = ctx(regs, 0x28754);
        if down != 0 && colors.iter().flatten().any(|c| (down >> (4 * c.slot as u32)) & 0xF != 0) {
            return Err(refusal::SX_DOWNCONVERT_UNSUPPORTED);
        }
        // A colour write that depends on the depth or stencil result. Vulkan, Fragment Operations: "If a fragment operation results in
        // all bits of the coverage mask being 0, the fragment is discarded, and no further operations are performed", so a fragment
        // that fails a test writes no colour and ENABLE_COLOR_WRITES_ON_DEPTH_FAIL (bit 30) has no form; the same holds for
        // DISABLE_COLOR_WRITES_ON_DEPTH_PASS (bit 31) turning a passed fragment's colour write off. Field names and bits: Mesa
        // `gfx103.json` type DB_DEPTH_CONTROL.
        if (facts.z_test || facts.s_test) && ctx(regs, 0x28800) >> 30 != 0 {
            return Err(refusal::DEPTH_RESULT_COLOR_WRITE_UNSUPPORTED);
        }
    }
    let shader = ctx(regs, 0x2880C);
    if shader & (1 << 16) != 0 {
        return Err(refusal::POPS_UNSUPPORTED);
    }
    if shader & (1 << 23) != 0 {
        return Err(refusal::POST_DEPTH_COVERAGE_UNSUPPORTED);
    }
    // Rows of round R6b. DB_SHADER_CONTROL (Mesa `gfx103.json`): EXEC_ON_HIER_FAIL bit 9, EXEC_IF_OVERLAPPED bit 17, CONSERVATIVE_Z_EXPORT
    // bits 14:13 (enum ConservativeZExport: 0 EXPORT_ANY_Z, 1 EXPORT_LESS_THAN_Z, 2 EXPORT_GREATER_THAN_Z, 3 EXPORT_RESERVED), ALPHA_TO_MASK_DISABLE
    // bit 11; DB_RENDER_OVERRIDE bits 6 (FORCE_SHADER_Z_ORDER) and 10 (FORCE_COLOR_KILL), DB_RENDER_OVERRIDE2 bit 7 (DISABLE_COLOR_ON_VALIDATION).
    // Values 1 and 2 of CONSERVATIVE_Z_EXPORT are a promise about the exported depth, as Vulkan's DepthLess and DepthGreater are: Vulkan,
    // Fragment Operations: with those modes "the implementation may perform depth bounds test before fragment shading and perform an
    // additional depth test immediately after that using the interpolated depth value", an extra test that leaves the result alone.
    let (over, over2) = (ctx(regs, 0x2800C), ctx(regs, 0x28010));
    if shader & ((1 << 9) | (1 << 17)) != 0 || over & (1 << 6) != 0 {
        return Err(refusal::DB_SHADER_ORDER_UNMODELED);
    }
    if (shader >> 13) & 3 == 3 {
        return Err(refusal::CONSERVATIVE_Z_EXPORT_RESERVED);
    }
    // Alpha to mask enabled (DB_ALPHA_TO_MASK bit 0) and disabled for the shader: the native alpha to coverage reads the enable alone.
    // With the enable clear the disable bit has nothing to switch off.
    if shader & (1 << 11) != 0 && ctx(regs, 0x28B70) & 1 != 0 {
        return Err(refusal::ALPHA_TO_MASK_DISABLE_WITH_ENABLE);
    }
    if any_color && (over & (1 << 10) != 0 || over2 & (1 << 7) != 0) {
        return Err(refusal::TARGET_COLOR_KILL_UNMODELED);
    }
    // DB_EQAA (0x28804): every named field (bits 2:0, 6:4, 10:8, 14:12, 16 to 21, 26:24, 27) clear for a one-sample draw; a multisampled draw's
    // is `msaa::decide`'s.
    if log2 == 0 && (any_color || ctx(regs, 0x28040) & 3 != 0 || ctx(regs, 0x28044) & 1 != 0) {
        super::msaa::eqaa_single(ctx(regs, 0x28804))?;
    }
    if ctx(regs, 0x28064) & 7 != 0 {
        return Err(refusal::VRS_UNSUPPORTED);
    }
    let (zinfo, sinfo) = (ctx(regs, 0x28040), ctx(regs, 0x28044));
    let (z_bound, s_bound) = (zinfo & 3 != 0, sinfo & 1 != 0);
    if z_bound || s_bound {
        // DB_Z_INFO NUM_SAMPLES (bits 3:2, a log2) of a bound depth plane is the rasterizer's, whether or not the draw attaches it (with a
        // one-sample rasterizer: the refusal of every count above one it always was).
        if z_bound {
            super::msaa::plane_samples(zinfo, log2)?;
        }
        if (z_bound && zinfo & (1 << 12) != 0) || (s_bound && sinfo & (1 << 12) != 0) {
            return Err(refusal::TARGET_PARTIALLY_RESIDENT);
        }
        if ctx(regs, 0x28ABC) & (3 << 19) != 0 {
            return Err(refusal::VRS_UNSUPPORTED);
        }
        // DB_SRESULTS_COMPARE_STATE0 and 1, ENABLE bit 24.
        if (ctx(regs, 0x28AC0) | ctx(regs, 0x28AC4)) & (1 << 24) != 0 {
            return Err(refusal::DB_SRESULTS_COMPARE_UNMODELED);
        }
        // A written plane is read at DB_*_READ_BASE and written at DB_*_WRITE_BASE; the native attachment has one address.
        let word = |lo: u32, hi: u32| (ctx(regs, lo), ctx(regs, hi) & 0xFF);
        if (facts.z_write && word(0x28050, 0x28070) != word(0x28048, 0x28068)) || (facts.s_write && word(0x28054, 0x28074) != word(0x2804C, 0x2806C)) {
            return Err(refusal::DEPTH_WRITE_BASE_DIFFERS);
        }
    }
    Ok(())
}

/// One colour slot from its registers (`log2`: the rasterizer's sample count): None when its format is 0 (no surface), else the target or the
/// refusal of a field of it.
fn color_slot(regs: &Regs, n: u32, log2: u32) -> Result<Option<ColorTarget>, &'static str> {
    let info = ctx(regs, 0x28C70 + 0x3C * n);
    let fmt = (info >> 2) & 0x1F;
    if fmt == 0 {
        return Ok(None);
    }
    let format = tables::color_format(fmt, (info >> 8) & 7, (info >> 11) & 3).map_err(|_| refusal::COLOR_FORMAT_UNMAPPED)?;
    slot_fields(regs, n, log2)?;
    let a2 = ctx(regs, 0x28EC0 + 4 * n);
    let a3 = ctx(regs, 0x28EE0 + 4 * n);
    let (width, height) = (((a2 >> 14) & 0x3FFF) + 1, (a2 & 0x3FFF) + 1);
    Ok(Some(ColorTarget {
        slot: n as u8,
        base: ((ctx(regs, 0x28C60 + 0x3C * n) as u64) << 8) | ((ctx(regs, 0x28E40 + 4 * n) as u64 & 0xFF) << 40),
        width,
        height,
        format,
        sw_mode: (a3 >> 14) & 0x1F,
        slices: super::images::color_view_slices(ctx(regs, 0x28C6C + 0x3C * n)),
    }))
}

/// CB_COLOR_CONTROL.MODE of a CB RESOLVE draw (the register database's CB_RESOLVE).
pub const CB_MODE_RESOLVE: u32 = 3;

/// The surfaces of a CB RESOLVE draw (`msaa::ResolvePair`), from the one form of registers radeonsi writes for it (`si_do_CB_resolve`: two
/// colour buffers, the multisampled source in slot 0 and the one-sample destination in slot 1, the surface's full size, no blending, no depth plane).
/// Anything else is `msaa_resolve_form_unmodeled`; EQAA (more samples than fragments) the EQAA refusal. Vulkan's form of it is a render pass
/// resolve attachment (`PassViews::resolves`; the mode is `msaa::resolve_mode` of the format: AVERAGE, SAMPLE_ZERO for an integer one).
pub fn decode_resolve(regs: &Regs) -> Result<super::msaa::ResolvePair, &'static str> {
    use super::msaa::refusal as mr;
    let a0 = ctx(regs, 0x28C74);
    let (ns, nf) = ((a0 >> 12) & 7, (a0 >> 15) & 3);
    if ns != nf {
        return Err(refusal::TARGET_EQAA_UNMODELED);
    }
    if !(1..=3).contains(&nf) {
        return Err(mr::RESOLVE_FORM);
    }
    let (Some(source), Some(dest)) = (color_slot(regs, 0, nf)?, color_slot(regs, 1, 0)?) else { return Err(mr::RESOLVE_FORM) };
    let single_layer = |t: &ColorTarget| t.slices.0 == t.slices.1;
    let no_depth = ctx(regs, 0x28040) & 3 == 0 && ctx(regs, 0x28044) & 1 == 0;
    // CB_TARGET_MASK slot 1's four channels (nibble 1), CB_BLEND1_CONTROL.ENABLE (bit 30), the logic op of CB_COLOR_CONTROL.ROP3 (bits 23:16: COPY, 0xCC).
    if (source.format, source.width, source.height) != (dest.format, dest.width, dest.height)
        || !single_layer(&source)
        || !single_layer(&dest)
        || !no_depth
        || (ctx(regs, 0x28238) >> 4) & 0xF != 0xF
        || ctx(regs, 0x28784) & (1 << 30) != 0
        || (ctx(regs, 0x28808) >> 16) & 0xFF != 0xCC
    {
        return Err(mr::RESOLVE_FORM);
    }
    let mode = super::msaa::resolve_mode(super::drawstate::is_integer(source.format));
    Ok(super::msaa::ResolvePair { source, dest, samples: 1 << nf, mode })
}

/// The colour slots a draw writes. `Ok(all None)`: colour is disabled (CB_COLOR_CONTROL.MODE 0) or no slot is
/// written.
fn colors_of(regs: &Regs, sel: ColorSelect, log2: u32) -> Result<[Option<ColorTarget>; MAX_COLOR], &'static str> {
    let mut out = [None; MAX_COLOR];
    let cb_mode = (ctx(regs, 0x28808) >> 4) & 7;
    if cb_mode > 1 {
        return Err(refusal::CB_MODE_UNSUPPORTED);
    }
    if cb_mode == 0 {
        return Ok(out);
    }
    for (i, slot) in out.iter_mut().enumerate() {
        if sel.mask(i) == 0 {
            continue;
        }
        *slot = color_slot(regs, i as u32, log2)?;
    }
    // Two written slots on one surface and the same layers: the hole `color_slots_alias`. Slots on one base whose slice
    // ranges are disjoint render to different layers of one array image (the G-buffer: CB_COLORn_VIEW selects the
    // slice); `images::color_target_spec` sizes that image for every slice any slot on the base names.
    for i in 0..MAX_COLOR {
        for j in i + 1..MAX_COLOR {
            if let (Some(a), Some(b)) = (out[i], out[j]) {
                let layers_of_one_array = (a.format, a.width, a.height, a.sw_mode) == (b.format, b.width, b.height, b.sw_mode) && (a.slices.1 < b.slices.0 || b.slices.1 < a.slices.0);
                if a.base == b.base && !layers_of_one_array {
                    return Err(refusal::COLOR_SLOTS_ALIAS);
                }
            }
        }
    }
    Ok(out)
}

/// The depth and stencil surface, when the draw tests or writes one of its aspects.
fn depth_of(regs: &Regs, modes: &Modes) -> Result<(Option<DepthTarget>, DsFacts), &'static str> {
    let zinfo = ctx(regs, 0x28040);
    let sinfo = ctx(regs, 0x28044);
    let (zfmt, stencil) = (zinfo & 3, sinfo & 1 != 0);
    if zfmt == 0 && !stencil {
        // No depth surface bound: the facts of a draw with no aspect.
        return Ok((None, ds_regs(regs, false, false).facts()));
    }
    let format = tables::depth_format(zfmt, stencil).map_err(|_| refusal::DEPTH_FORMAT_UNMAPPED)?;
    let has_depth = zfmt != 0;
    let facts = ds_regs(regs, has_depth, stencil).facts();
    if facts.clear_z || facts.clear_s {
        return Err(refusal::DEPTH_CLEAR_UNSUPPORTED);
    }
    // A plane the draw only bounds-tests is still bound: the depth bounds test reads the stored depth (Vulkan, Fragment Operations: it
    // is skipped only with no depth attachment), and DEPTH_BOUNDS_ENABLE is independent of Z_ENABLE (PAL `SetupDbDepthControl`).
    let bounds_only = has_depth && ctx(regs, 0x28800) & (1 << 3) != 0;
    if !(facts.z_test || facts.s_test || facts.z_write || facts.s_write || bounds_only) {
        return Ok((None, facts));
    }
    // The exported test and op values reach a result only through the stencil test and its operations. With both faces
    // comparing ALWAYS and every operation KEEP (`stencil_consumed` false, the same case the native part proves), neither value
    // is read and the stencil planes and the test outcome are those of the game's words whatever the shader exports.
    // Otherwise the form is the device's (`Modes::stencil_export`: the export kept where VK_EXT_shader_stencil_export is offered, dropped
    // for every program where it is not: `Spec::stencil_dropped`, one module per program on a device, never decided by this draw's state)
    // and `stencil_export::decide` runs the draw or refuses it by name: the test value export alone is `FragStencilRefEXT` and exact when no
    // operation that can run stores the reference; the op value export, a device without the extension and a REPLACE are named refusals.
    let shader_control = ctx(regs, 0x2880C);
    if facts.s_test && shader_control & 6 != 0 && stencil_consumed(ctx(regs, 0x28800), stencil_control(regs)) {
        let dctl = ctx(regs, 0x28800);
        // The draw's own words for `drawstate::stencil` (`draw::record`): the bounds bit from the planes bound.
        let stencil_dctl = (dctl & !(1 << 3)) | (u32::from(tests_can_reject_of(dctl, has_depth, stencil).bounds) << 3);
        let words = stencil_export::Words { shader_control, dctl: stencil_dctl, sctl: stencil_control(regs), refm: facts.refm, refm_bf: facts.refm_bf, z_test: facts.z_test };
        stencil_export::decide(&words, modes.stencil_export)?;
    }
    let size = ctx(regs, 0x2801C);
    let stencil_base = ((ctx(regs, 0x2804C) as u64) << 8) | ((ctx(regs, 0x2806C) as u64 & 0xFF) << 40);
    let base = if has_depth { ((ctx(regs, 0x28048) as u64) << 8) | ((ctx(regs, 0x28068) as u64 & 0xFF) << 40) } else { stencil_base };
    Ok((
        Some(DepthTarget {
            base,
            stencil_base: if stencil { stencil_base } else { 0 },
            width: (size & 0x3FFF) + 1,
            height: ((size >> 16) & 0x3FFF) + 1,
            format,
            has_depth,
            has_stencil: stencil,
        }),
        facts,
    ))
}

/// The scissor rectangles of a draw as `scissor_of` takes them: the (top-left, bottom-right) words of PA_SC_SCREEN_SCISSOR (0x28030),
/// the window (0x28204), generic (0x28240) and viewport-0 (0x28250) scissors, and whether the viewport scissor counts
/// (PA_SC_MODE_CNTL_0 bit 1). The one place a draw's scissor words are read.
pub(in crate::gpu) fn scissor_words(regs: &Regs) -> ([(u32, u32); 4], bool) {
    let rect_of = |tl: u32, br: u32| (ctx(regs, tl), ctx(regs, br));
    let vport = ctx(regs, 0x28A48) & 2 != 0;
    ([rect_of(0x28030, 0x28034), rect_of(0x28204, 0x28208), rect_of(0x28240, 0x28244), if vport { rect_of(0x28250, 0x28254) } else { (0, 0) }], vport)
}

/// The largest coordinate PA_SC_SCREEN_SCISSOR_BR holds: its X and Y fields are 16 bits wide (PAL, `gfx9_plus_merged_registers.h`
/// `PA_SC_SCREEN_SCISSOR_BR`, BR_X and BR_Y), the bound the screen scissor starts from when nothing narrower is programmed.
const SCISSOR_MAX: u32 = 65535;

/// The render area of a draw that has no attachment: Vulkan's `renderArea` is at offset 0 and its extent is the bottom-right of the
/// intersection of the game's enabled scissors (`scissor_of`, the same rectangles the draw's own scissor state is made from), from the
/// 16-bit field maximum. Rendering is restricted to the render area (Vulkan, `VkRenderingInfo`), so an area at least the scissor's
/// bottom-right loses no pixel the scissor would keep, and the draw's own scissor does the clipping inside it. An empty scissor gives a
/// zero or negative corner: the draw records nothing (`Recorded::Nothing`) and the area is never begun.
pub(in crate::gpu) fn attachless_area(regs: &Regs) -> (u32, u32) {
    let (rects, vport) = scissor_words(regs);
    let s = scissor_of(rects, vport, (SCISSOR_MAX, SCISSOR_MAX));
    (s.2.max(0) as u32, s.3.max(0) as u32)
}

/// The depth and stencil tests of a draw that can discard a fragment, for the planes its rendering instance binds
/// (`Targets::depth`). Vulkan (Fragment Operations): "If the depth bounds test is disabled, or if there is no depth attachment, the
/// coverage mask is unmodified by this operation"; "If there is no depth attachment then the depth test is skipped"; the stencil test
/// likewise leaves the coverage mask unmodified with no stencil attachment. A plane that is not bound therefore tests nothing, whatever
/// DB_DEPTH_CONTROL asks (AMD's own driver programs a null depth view with DB_Z_INFO and DB_STENCIL_INFO invalid and builds
/// DB_DEPTH_CONTROL from the depth-stencil state alone, PAL `gfx9UniversalCmdBuffer.cpp` `WriteNullDepthTarget` and
/// `gfx9DepthStencilState.cpp` `SetupDbDepthControl`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rejects {
    /// The depth test is on and its compare is not ALWAYS.
    pub depth: bool,
    /// The depth bounds test is on.
    pub bounds: bool,
    /// The stencil test is on and a face's compare is not ALWAYS (or the back face is not known to compare ALWAYS).
    pub stencil: bool,
}

impl Rejects {
    /// Whether any test can discard a fragment.
    pub fn any(self) -> bool {
        self.depth || self.bounds || self.stencil
    }
}

/// DB_DEPTH_CONTROL (PAL `gfx9_plus_merged_registers.h`, `DB_DEPTH_CONTROL`): STENCIL_ENABLE bit 0, Z_ENABLE bit 1, DEPTH_BOUNDS_ENABLE
/// bit 3, ZFUNC bits 6:4 (FRAG_ALWAYS = 7), BACKFACE_ENABLE bit 7, STENCILFUNC bits 10:8 and STENCILFUNC_BF bits 22:20 (REF_ALWAYS = 7).
/// With both stencil functions ALWAYS and BACKFACE_ENABLE set, the stencil compare passes for every face; with BACKFACE_ENABLE clear
/// the meaning of STENCILFUNC_BF is not proven here (PAL always sets the bit), so the test stays one that may reject. Pure.
pub fn tests_can_reject_of(dctl: u32, has_depth: bool, has_stencil: bool) -> Rejects {
    const STENCIL_ALWAYS_BOTH: u32 = 0x0070_0780;
    Rejects {
        depth: has_depth && dctl & 2 != 0 && (dctl >> 4) & 7 != 7,
        bounds: has_depth && dctl & (1 << 3) != 0,
        stencil: has_stencil && dctl & 1 != 0 && dctl & STENCIL_ALWAYS_BOTH != STENCIL_ALWAYS_BOTH,
    }
}

/// `tests_can_reject_of` for the planes the draw's `Targets` binds (none: nothing can reject).
pub fn tests_can_reject(dctl: u32, t: &Targets) -> Rejects {
    let (has_depth, has_stencil) = t.depth.map_or((false, false), |d| (d.has_depth, d.has_stencil));
    tests_can_reject_of(dctl, has_depth, has_stencil)
}

/// The colour write conversion of a drawn draw: what CB_COLORn_INFO.BLEND_CLAMP (bit 15) and ROUND_MODE (bit 18) ask for against what
/// the card's own Vulkan conversion does, as named holes (one for each written slot that differs). Never a refusal: the draw is made.
///
/// The rule is the AMD driver rule, the one every AMD driver programs for the format, so the game's value equals it when the game asks
/// for what the Vulkan driver of the card gives. With `norm` true for the number types UNORM (0), SNORM (1) and SRGB (6) of
/// CB_COLORn_INFO.NUMBER_TYPE (bits 10:8; enum SurfaceNumber, PAL `gfx9_plus_merged_enum.h`):
/// * ROUND_MODE: PAL `gfx9ColorTargetView.cpp` (about 233): "Round mode must be set to ROUND_BY_HALF if any component is UNORM, SNORM or
///   SRGB otherwise ROUND_TRUNCATE" (ROUND_BY_HALF 0, ROUND_TRUNCATE 1); Mesa `ac_descriptors.c` (about 1601): `round_mode` is set exactly
///   when the number type is none of UNORM, SNORM, SRGB (and the 8_24 and 24_8 formats, which the native colour table does not admit).
///   A slot whose bit differs counts `round_mode_off_format_rule`.
/// * BLEND_CLAMP: PAL (about 225): "Blend clamp must be cleared if blend_bypass is set. Otherwise, it must be set iff any component is
///   SNORM, UNORM, or SRGB"; Mesa (about 1586): set for UNORM, SNORM and SRGB, cleared with BLEND_BYPASS. The bit clamps the blender's
///   inputs, so it is read on a slot whose blend is enabled (CB_BLENDn_CONTROL.ENABLE, bit 30; a set BLEND_BYPASS beside it is refused in
///   `slot_fields`, so the rule there is `norm`). Vulkan, Framebuffer chapter, Blending (blend clamp of fixed-point attachments): "If the color attachment is
///   fixed-point, the components of the source and destination values and blend factors are each clamped to [0,1] or [-1,1] ... prior to
///   evaluating the blend operations. If the color attachment is floating-point, no clamping occurs." So Vulkan clamps exactly the
///   fixed-point attachments: a game value of 0 on one counts `blend_clamp_off_vulkan_clamps`, a game value of 1 on any other format
///   counts `blend_clamp_on_vulkan_does_not_clamp`. A slot with the blend off has no blend to clamp for: no hole.
/// No shader clamp or rounding is built: the fixed-function blend and the format's conversion are the card's.
///
/// Cost (CPU, per drawn draw): per written slot two register loads (CB_COLORn_INFO, CB_BLENDn_CONTROL) and four compares; no allocation
/// unless a slot differs; no GPU work.
pub fn conversion_holes(regs: &Regs, t: &Targets, out: &mut Vec<&'static str>) {
    for c in t.colors.iter().flatten() {
        let n = c.slot as u32;
        let info = ctx(regs, 0x28C70 + 0x3C * n);
        // NUMBER_UNORM 0, NUMBER_SNORM 1, NUMBER_SRGB 6.
        let norm = matches!((info >> 8) & 7, 0 | 1 | 6);
        // ROUND_MODE 1 is ROUND_TRUNCATE: the rule is truncate for every format that is not normalized.
        if (info & (1 << 18) != 0) == norm {
            out.push(refusal::ROUND_MODE_OFF);
        }
        if ctx(regs, 0x28780 + 4 * n) & (1 << 30) != 0 {
            let clamp = info & (1 << 15) != 0;
            let want = norm && info & (1 << 16) == 0;
            if clamp != want {
                out.push(if clamp { refusal::BLEND_CLAMP_ON_UNCLAMPED } else { refusal::BLEND_CLAMP_OFF });
            }
        }
    }
}

/// DB_RENDER_CONTROL on a draw: `allowed` are the bits a draw with a plane bound passes (a clear of a bound plane is refused before this).
/// With a plane bound a bit outside `allowed` refuses by `name`; with none bound bits 12:0 act on no surface and PS_INVOKE_DISABLE is a
/// rasterizer discard (`targetstate`), so only a bit above the register's named 13 refuses. Pure; two compares.
fn db_control(db: u32, plane_bound: bool, allowed: u32, name: &'static str) -> Result<(), &'static str> {
    let refused = if plane_bound { db & !allowed } else { db & !super::targetstate::DB_NAMED_BITS };
    if refused != 0 { Err(name) } else { Ok(()) }
}

/// The attachments of a draw and its depth and stencil decision. Errors are hole names. A draw with no colour slot and no depth or
/// stencil plane to test or write is no refusal: it renders with no attachment (`Targets::attachless`).
pub(in crate::gpu) fn decode(regs: &Regs, sel: ColorSelect) -> Result<(Targets, DsFacts), &'static str> {
    decode_with(regs, sel, crate::gpu::offer_modes::current())
}

/// `decode` under the modes of a device (the device's: `offer_modes::current`; a test's: a made-up report's).
pub(in crate::gpu) fn decode_with(regs: &Regs, sel: ColorSelect, modes: &Modes) -> Result<(Targets, DsFacts), &'static str> {
    // MSAA: PA_SC_AA_CONFIG (0x28BE0) MSAA_NUM_SAMPLES in bits 2:0, the log2 of the rasterizer's sample count (`msaa`).
    let log2 = super::msaa::log2_samples(regs)?;
    let colors = colors_of(regs, sel, log2)?;
    let (depth, facts) = depth_of(regs, modes)?;
    draw_fields(regs, &colors, &facts, log2)?;
    reserved_bits::check(regs, &colors, depth.as_ref())?;
    let zinfo = ctx(regs, 0x28040);
    let raster = super::msaa::decide(regs, log2, depth.is_some(), if zinfo & 3 != 0 { (zinfo >> 2) & 3 } else { 0 })?;
    let mut t = Targets { colors, depth, attachless: None, raster };
    match t.area() {
        Some((w, h)) => {
            if w == 0 || h == 0 || w > 16384 || h > 16384 {
                return Err(refusal::TARGET_SIZE);
            }
            // DB_RENDER_CONTROL on a draw that has an attachment. With a depth or stencil plane bound: bits 4 to 6 (see below) and
            // DECOMPRESS_ENABLE (bit 12) pass; a clear of a bound plane was refused by name above (`DEPTH_CLEAR_UNSUPPORTED`).
            // DECOMPRESS_ENABLE is an in-place decompress of the depth surface's HTILE (radeonsi `si_blit_decompress_zs_planes_in_place`,
            // RADV `radv_expand_depth_stencil`, cited at `draw::inert`): a native depth image has no HTILE, so on a draw that has an
            // attachment it has nothing to apply and the word is read as it was. The copies (2, 3, 7, 11:8) and PS_INVOKE_DISABLE (13)
            // have no such source and refuse. With no plane bound every bit of 12:0 acts on no surface and PS_INVOKE_DISABLE is a
            // rasterizer discard (`targetstate`); a bit above 13 has no field and refuses.
            db_control(ctx(regs, 0x28000), super::targetstate::plane_bound(regs), 0x1070 | super::targetstate::PS_INVOKE_DISABLE, refusal::DB_RENDER_CONTROL_UNSUPPORTED)?;
        }
        // (An instance with no attachment has the rasterizer's sample count: `raster.samples`.)
        None => {
            // DB_RENDER_CONTROL (0x28000) with a plane bound: only bits 4 to 6 (RESUMMARIZE_ENABLE, STENCIL_COMPRESS_DISABLE,
            // DEPTH_COMPRESS_DISABLE) are left out of the clears, copies and DECOMPRESS_ENABLE (the set `inert_regs` calls effects, AMD
            // field names, gc_10_1_0_sh_mask.h). With no plane bound `targetstate`'s rule.
            db_control(ctx(regs, 0x28000), super::targetstate::plane_bound(regs), 0x70 | super::targetstate::PS_INVOKE_DISABLE, refusal::ATTACHLESS_DB_RENDER_CONTROL)?;
            t.attachless = Some(attachless_area(regs));
        }
    }
    Ok((t, facts))
}

/// The rendering attachments a begin needs: each colour slot's view (None: a hole in the instance), and the
/// depth and stencil view with its aspects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassViews {
    pub area: (u32, u32),
    pub colors: Vec<Option<vk::ImageView>>,
    /// The view each colour attachment is resolved into when the instance ends, and the resolve mode (VkRenderingAttachmentInfo::resolveImageView,
    /// `msaa::resolve_mode`: AVERAGE, or SAMPLE_ZERO for an integer format): empty for a draw, one entry for each attachment of a CB RESOLVE
    /// (`decode_resolve`).
    pub resolves: Vec<Option<(vk::ImageView, vk::ResolveModeFlags)>>,
    pub depth: Option<(vk::ImageView, bool, bool)>,
    /// How the depth and stencil attachment is held (the image is also sampled by the draws when it is not `Attachment`: `DescWrite::DepthRead`).
    pub depth_form: DepthForm,
}

/// How a rendering instance holds its depth and stencil attachment, by the planes the group samples of its own depth target.
/// Vulkan (Synchronization, "Depth/Stencil and Input Attachments"): "to read from depth while writing stencil, the attachment must
/// be in VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL (or equivalent), and depth write enable must be VK_FALSE";
/// to read stencil while writing depth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL and a zero stencil write mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthForm {
    /// No plane of the depth target is sampled: the layout every use of a surface leaves it in (GENERAL).
    Attachment,
    /// A plane is sampled and the group writes neither plane: DEPTH_STENCIL_READ_ONLY_OPTIMAL, the form `depth_ro_probe` measured.
    ReadOnly,
    /// The depth plane is sampled, depth is not written, stencil is: DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL.
    StencilWritable,
    /// The stencil plane is sampled, stencil is not written, depth is: DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL.
    DepthWritable,
}

impl DepthForm {
    /// The form a group that samples `sampled` planes of its depth target is begun in, for a first draw writing the planes
    /// `(depth, stencil)`. A plane both sampled and written is no form (the caller refused it).
    pub fn of(sampled: vk::ImageAspectFlags, writes: (bool, bool)) -> DepthForm {
        if sampled.is_empty() {
            DepthForm::Attachment
        } else if sampled == vk::ImageAspectFlags::DEPTH && writes.1 {
            DepthForm::StencilWritable
        } else if sampled == vk::ImageAspectFlags::STENCIL && writes.0 {
            DepthForm::DepthWritable
        } else {
            DepthForm::ReadOnly
        }
    }

    /// Whether a draw writing the planes `(depth, stencil)` may join a group in this form: a plane the layout holds read-only is not written.
    pub fn admits(self, writes: (bool, bool)) -> bool {
        match self {
            DepthForm::Attachment => true,
            DepthForm::ReadOnly => !(writes.0 || writes.1),
            DepthForm::StencilWritable => !writes.0,
            DepthForm::DepthWritable => !writes.1,
        }
    }

    /// The layout the attachment info of the rendering instance names (None: GENERAL, as every other attachment).
    pub fn layout(self) -> Option<vk::ImageLayout> {
        match self {
            DepthForm::Attachment => None,
            DepthForm::ReadOnly => Some(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
            DepthForm::StencilWritable => Some(vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL),
            DepthForm::DepthWritable => Some(vk::ImageLayout::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL),
        }
    }
}

/// The `VkRenderingAttachmentInfo` of an attachment: contents are loaded and stored (the surface holds the frame's
/// work so far). `layout` is the layout the recorder has the image in for this use (`issue::barrier::layout_of`: the one
/// source of an image's layout), so the rendering info and the barriers never disagree.
/// VUID-vkCmdBeginRendering-pRenderingInfo-09592: "For each element of pRenderingInfo->pColorAttachments, if imageView is not
/// VK_NULL_HANDLE, when that image view is accessed it must be in the layout specified by the imageLayout member of that same
/// element of pRenderingInfo->pColorAttachments" (the same rule holds for the depth and stencil attachments).
pub fn attachment(view: Option<vk::ImageView>, layout: vk::ImageLayout) -> vk::RenderingAttachmentInfo<'static> {
    match view {
        Some(v) => vk::RenderingAttachmentInfo::default()
            .image_view(v)
            .image_layout(layout)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE),
        None => vk::RenderingAttachmentInfo::default().image_view(vk::ImageView::null()),
    }
}

/// `attachment` of a colour attachment that is resolved into `resolve` when the instance ends, by `mode` (`msaa::resolve_mode`: AVERAGE for a non-integer
/// colour format, SAMPLE_ZERO for an integer one; VUID-VkRenderingAttachmentInfo-imageView-06129 and the resolve mode rules); the resolve view's layout
/// is the attachment's. The multisampled contents are kept (STORE): a later draw of the surface reads them.
pub fn attachment_resolve(view: Option<vk::ImageView>, resolve: Option<vk::ImageView>, mode: vk::ResolveModeFlags, layout: vk::ImageLayout) -> vk::RenderingAttachmentInfo<'static> {
    let a = attachment(view, layout);
    match (view, resolve) {
        (Some(_), Some(r)) => a.resolve_mode(mode).resolve_image_view(r).resolve_image_layout(layout),
        _ => a,
    }
}

/// One row of coverage round R6: a field of a colour or depth target register, with what the decode does with its value.
/// `count` instances `stride` bytes apart (CB_COLORn_*); the field is bits `lo..=hi`; `name` is the register database's name for it
/// (Mesa `gfx103.json`, the register type of `reg`).
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu) struct Field { pub id: &'static str, pub reg: &'static str, pub name: &'static str, pub addr: u32, pub count: u32, pub stride: u32, pub lo: u8, pub hi: u8, pub disp: Disp }

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu) enum Disp {
    /// A decode reads the field and the value reaches a Vulkan word (the reader is named).
    Applied(&'static str),
    /// A value outside what the decode applies is refused by this name (a stopping refusal in `decode`).
    Refused(&'static str),
    /// The field is a hardware-only knob no Vulkan state has a form for, with the group's reason and source (`Why`); no decode reads it
    /// and the draw does not depend on its value.
    Inert(Why),
}

/// Why a field is inert: the group of hardware-only knobs it belongs to. `reason` is what the knob does, `source` the text it rests on.
/// A field's own reason is its Mesa name with its group's (`Field::why`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Why {
    CacheControl, Reserved, Occlusion, DepthAccel, HtileEncoding, DccMetadata, MetaAbsent, PrtGated, VrsGated, CoverageGated,
    DownconvertGated, SxOptDisable, Dfsm, DualQuad, SResults, Preload, PopsGated, MsaaGated, ResourceLevel, Legacy, FetchSize,
}

impl Why {
    pub(in crate::gpu) fn reason(self) -> &'static str {
        match self {
            Why::CacheControl => "an L2 or GL2 cache policy (write policy, read policy, no-alloc, big page, L3 bypass): where the card keeps the data, never what the data is; Vulkan has no cache-policy state",
            Why::Reserved => "a field the register database names RESERVED or FIELD_n: it defines no meaning, so no draw asks for anything with it",
            Why::Occlusion => "which samples the occlusion (ZPASS) counters count: it reaches the counters the occlusion events write (rows sh-0699 to sh-0707, round R12), never a colour or depth value",
            Why::DepthAccel => "forces or disables a depth-block accelerator or its tile state (HiZ, HiStencil, fast Z or stencil, tile summaries, z range, compression state, quad launch): the depth and stencil tests give the same fragments with an accelerator on or off, and Vulkan states no accelerator",
            Why::HtileEncoding => "a parameter of the depth plane's HTILE or compression state (z range precision, express clear, iteration, decompress count, read size, cache use): native keeps no HTILE (its contents are the image rule's `target_htile` hole)",
            Why::DccMetadata => "a parameter of how the card encodes DCC metadata (block sizes, constant encoding, overwrite combiner, transform): native keeps no DCC (a DCC target's frame-start contents are the image rule's `target_dcc` hole), and the lossy precisions that change stored colours are refused by name",
            Why::MetaAbsent => "describes a CMASK or FMASK surface: a written slot's CMASK and FMASK bases, FAST_CLEAR and COMPRESSION are refused unless zero (`target_cmask_fmask_unmodeled`), so no such surface exists for the field to describe",
            Why::PrtGated => "what a partially resident plane returns for a missing page: a plane marked PARTIALLY_RESIDENT is refused (`target_partially_resident`), so no page is missing",
            Why::VrsGated => "a shading rate used only when the override combiner is not PASSTHRU: that is refused (`vrs_unsupported`)",
            Why::CoverageGated => "a parameter of coverage output, used only with COVERAGE_OUT_ENABLE, which is refused with a colour slot written (`coverage_out_unsupported`)",
            Why::DownconvertGated => "switches the export format mapping of a slot that has an export conversion: every conversion but 0 (NO_CONVERSION) is refused (`sx_downconvert_unsupported`)",
            Why::SxOptDisable => "turns an export-unit blend optimization off: the optimization only removes work, and its non-zero settings are refused (`sx_blend_opt_unmodeled`)",
            Why::Dfsm => "the deferred-shading punch-out mode and its overflow and drain behaviour (AUTO, FORCE_ON, FORCE_OFF): a culling accelerator of the depth block, and POPS shaders, the only use of the drain bit, are refused (`pops_unsupported`)",
            Why::DualQuad => "whether the pixel stage launches a pair of quads: a scheduling choice, not a value",
            Why::SResults => "a parameter of the stencil-results compare, active only with its ENABLE bit, which is refused (`db_sresults_compare_unmodeled`)",
            Why::Preload => "the region the depth block preloads into its cache: a cache preload hint, not a value",
            Why::PopsGated => "the sample count of primitive-ordered pixel shaders: those are refused (`pops_unsupported`)",
            Why::MsaaGated => "the one-fragment pixel-stage invoke of a multi-fragment surface: a pixel stage that runs once for a pixel of a multisampled target is the Vulkan default (sample shading off); the iteration count that would make it run for each sample is refused (`ps_sample_rate_unmodeled`)",
            Why::ResourceLevel => "the descriptor's RESOURCE_LEVEL, written 1 by every driver builder and absent from Vulkan: the same rule as the T# bit (`images/tsharp.rs`: ISA Table 45 \"Set to 1\", PAL and Mesa write 1, Vulkan has no such field)",
            Why::Legacy => "the index into the gfx6 to gfx8 tile-mode table; the swizzle mode (CB_COLORn_ATTRIB3.COLOR_SW_MODE) gives the layout on this chip family",
            Why::FetchSize => "limits the colour fetch size of the card's memory access (a granularity hint), not a value",
        }
    }

    pub(in crate::gpu) fn source(self) -> &'static str {
        match self {
            Why::CacheControl => "Mesa gfx103.json types DB_RMI_L2_CACHE_CONTROL and CB_RMI_GL2_CACHE_CONTROL (enums WritePolicy, ReadPolicy; fields *_WR_POLICY, *_RD_POLICY, *_NOALLOC, *_BIG_PAGE, *_L3_BYPASS)",
            Why::Reserved => "Mesa gfx103.json field names RESERVED_FIELD_n, FIELD_n of DB_RESERVED_REG_1 to 3 and the *_RESERVED fields",
            Why::Occlusion => "Mesa gfx103.json type DB_COUNT_CONTROL (ZPASS_INCREMENT_DISABLE, PERFECT_ZPASS_COUNTS, SAMPLE_RATE, ZPASS/ZFAIL/SFAIL/DBFAIL_ENABLE, SLICE_EVEN/ODD_ENABLE)",
            Why::DepthAccel => "Mesa gfx103.json types DB_RENDER_OVERRIDE and DB_RENDER_OVERRIDE2 (enums ForceControl FORCE_OFF/FORCE_ENABLE/FORCE_DISABLE, ZLimitSumm, DbPSLControl; FORCE_*, DISABLE_*, PRESERVE_*); Vulkan, Fragment Operations (fragops.txt): the operations \"adhere to rasterization order\"",
            Why::HtileEncoding => "Mesa gfx103.json types DB_Z_INFO, DB_STENCIL_INFO, DB_HTILE_SURFACE (TILE_SURFACE_ENABLE, ZRANGE_PRECISION, ALLOW_EXPCLEAR, ITERATE_*, DECOMPRESS_ON_N_ZPLANES, READ_SIZE, FULL_CACHE, DST_OUTSIDE_ZERO_TO_ONE); the image rule's target_htile hole (images.rs)",
            Why::DccMetadata => "Mesa gfx103.json types CB_DCC_CONTROL and CB_COLOR0_DCC_CONTROL (enums CB_COLOR_DCC_CONTROL__MAX_UNCOMPRESSED_BLOCK_SIZE, __MIN_COMPRESSED_BLOCK_SIZE); the image rule's target_dcc hole (images.rs)",
            Why::MetaAbsent => "Mesa gfx103.json types CB_COLOR0_INFO, CB_COLOR0_ATTRIB, CB_COLOR0_ATTRIB3, CB_COLOR0_PITCH, CB_COLOR0_CMASK_SLICE (CMASK_*, FMASK_* names); slot_fields' TARGET_CMASK_FMASK_UNMODELED gate",
            Why::PrtGated => "Mesa gfx103.json DB_Z_INFO.FAULT_BEHAVIOR (enum DbPRTFaultBehavior FAULT_ZERO/ONE/FAIL/PASS) with PARTIALLY_RESIDENT; draw_fields' TARGET_PARTIALLY_RESIDENT gate",
            Why::VrsGated => "Mesa gfx103.json type DB_VRS_OVERRIDE_CNTL (VRS_OVERRIDE_RATE_X, _Y beside the combiner modes); draw_fields' VRS_UNSUPPORTED gate",
            Why::CoverageGated => "Mesa gfx103.json type CB_COVERAGE_OUT_CONTROL (COVERAGE_OUT_ENABLE, _MRT, _CHANNEL, _SAMPLES); draw_fields' COVERAGE_OUT_UNSUPPORTED gate",
            Why::DownconvertGated => "Mesa gfx103.json types SX_PS_DOWNCONVERT_CONTROL (MRTn_FMT_MAPPING_DISABLE) and SX_PS_DOWNCONVERT; draw_fields' SX_DOWNCONVERT_UNSUPPORTED gate",
            Why::SxOptDisable => "Mesa gfx103.json type SX_BLEND_OPT_CONTROL (MRTn_COLOR_OPT_DISABLE, MRTn_ALPHA_OPT_DISABLE, PIXEN_ZERO_OPT_DISABLE); slot_fields' SX_BLEND_OPT_UNMODELED gate",
            Why::Dfsm => "Mesa gfx103.json type DB_DFSM_CONTROL (enum DB_DFSM_CONTROL__PUNCHOUT_MODE AUTO/FORCE_ON/FORCE_OFF, POPS_DRAIN_PS_ON_OVERLAP, DISALLOW_OVERFLOW); draw_fields' POPS_UNSUPPORTED gate",
            Why::DualQuad => "Mesa gfx103.json CB_COLOR_CONTROL.DISABLE_DUAL_QUAD and DB_SHADER_CONTROL.DUAL_QUAD_DISABLE",
            Why::SResults => "Mesa gfx103.json types DB_SRESULTS_COMPARE_STATE0 and 1 (COMPAREFUNCn enum CompareFrag, COMPAREVALUEn, COMPAREMASKn, ENABLEn)",
            Why::Preload => "Mesa gfx103.json type DB_PRELOAD_CONTROL (START_X, START_Y, MAX_X, MAX_Y)",
            Why::PopsGated => "Mesa gfx103.json DB_SHADER_CONTROL.POPS_OVERLAP_NUM_SAMPLES beside PRIMITIVE_ORDERED_PIXEL_SHADER; draw_fields' POPS_UNSUPPORTED gate",
            Why::MsaaGated => "Mesa gfx103.json CB_COLOR_CONTROL.ENABLE_1FRAG_PS_INVOKE; `msaa::decide`'s PS_ITER_SAMPLES gate (DB_EQAA, PA_SC_MODE_CNTL_1.PS_ITER_SAMPLE); Vulkan, interfaces, SampleId: sample shading is on only when the stage reads SampleId or SamplePosition",
            Why::ResourceLevel => "RDNA2 ISA Table 45 (bit \"Resource level, Set to 1\"), PAL gfx9Device.cpp and Mesa ac_gpu_info.c as cited in images/tsharp.rs; Mesa gfx103.json CB_COLOR0_ATTRIB3.RESOURCE_LEVEL; the saves write 1 on every written slot of every draw",
            Why::Legacy => "Mesa gfx103.json CB_COLOR0_ATTRIB.TILE_MODE_INDEX beside CB_COLOR0_ATTRIB3.COLOR_SW_MODE",
            Why::FetchSize => "Mesa gfx103.json CB_COLOR0_ATTRIB.LIMIT_COLOR_FETCH_TO_256B_MAX",
        }
    }
}

impl Field {
    /// The row's own reason for its disposition: the group's reason for an inert field, led by the field's Mesa name.
    pub(in crate::gpu) fn why(&self) -> String {
        match self.disp {
            Disp::Inert(w) => format!("{}.{} (bits {}:{}): {}; source: {}", self.reg, self.name, self.hi, self.lo, w.reason(), w.source()),
            Disp::Refused(n) => format!("{}.{} (bits {}:{}): a value outside what is applied refuses as {}", self.reg, self.name, self.hi, self.lo, n),
            Disp::Applied(r) => format!("{}.{} (bits {}:{}): applied by {}", self.reg, self.name, self.hi, self.lo, r),
        }
    }
}

/// Every ctx field of coverage round R6, by row id (COVERAGE.tsv `ctx-NNNN`).
pub(in crate::gpu) const FIELDS: &[Field] = &[
    Field { id: "ctx-0002", reg: "DB_RENDER_CONTROL", name: "DEPTH_CLEAR_ENABLE", addr: 0x28000, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Refused(refusal::DEPTH_CLEAR_UNSUPPORTED) },
    Field { id: "ctx-0003", reg: "DB_RENDER_CONTROL", name: "STENCIL_CLEAR_ENABLE", addr: 0x28000, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Refused(refusal::DEPTH_CLEAR_UNSUPPORTED) },
    Field { id: "ctx-0004", reg: "DB_RENDER_CONTROL", name: "DEPTH_COPY", addr: 0x28000, count: 1, stride: 0x0, lo: 2, hi: 2, disp: Disp::Refused(refusal::DB_RENDER_CONTROL_UNSUPPORTED) },
    Field { id: "ctx-0005", reg: "DB_RENDER_CONTROL", name: "STENCIL_COPY", addr: 0x28000, count: 1, stride: 0x0, lo: 3, hi: 3, disp: Disp::Refused(refusal::DB_RENDER_CONTROL_UNSUPPORTED) },
    Field { id: "ctx-0009", reg: "DB_RENDER_CONTROL", name: "COPY_CENTROID", addr: 0x28000, count: 1, stride: 0x0, lo: 7, hi: 7, disp: Disp::Refused(refusal::DB_RENDER_CONTROL_UNSUPPORTED) },
    Field { id: "ctx-0010", reg: "DB_RENDER_CONTROL", name: "COPY_SAMPLE", addr: 0x28000, count: 1, stride: 0x0, lo: 8, hi: 11, disp: Disp::Refused(refusal::DB_RENDER_CONTROL_UNSUPPORTED) },
    Field { id: "ctx-0011", reg: "DB_RENDER_CONTROL", name: "DECOMPRESS_ENABLE", addr: 0x28000, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Refused(refusal::ATTACHLESS_DB_RENDER_CONTROL) },
    Field { id: "ctx-0012", reg: "DB_RENDER_CONTROL", name: "PS_INVOKE_DISABLE", addr: 0x28000, count: 1, stride: 0x0, lo: 13, hi: 13, disp: Disp::Applied("draw.rs state_of_faces (no plane bound: rasterizerDiscardEnable) and StagePair::drop_uninvoked_pixel (a plane bound: no fragment shader object, depth and stencil only); targetstate::ps_invoke_disabled, ps_depth_only") },
    Field { id: "ctx-0013", reg: "DB_COUNT_CONTROL", name: "ZPASS_INCREMENT_DISABLE", addr: 0x28004, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0014", reg: "DB_COUNT_CONTROL", name: "PERFECT_ZPASS_COUNTS", addr: 0x28004, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0015", reg: "DB_COUNT_CONTROL", name: "DISABLE_CONSERVATIVE_ZPASS_COUNTS", addr: 0x28004, count: 1, stride: 0x0, lo: 2, hi: 2, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0016", reg: "DB_COUNT_CONTROL", name: "ENHANCED_CONSERVATIVE_ZPASS_COUNTS", addr: 0x28004, count: 1, stride: 0x0, lo: 3, hi: 3, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0017", reg: "DB_COUNT_CONTROL", name: "SAMPLE_RATE", addr: 0x28004, count: 1, stride: 0x0, lo: 4, hi: 6, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0018", reg: "DB_COUNT_CONTROL", name: "ZPASS_ENABLE", addr: 0x28004, count: 1, stride: 0x0, lo: 8, hi: 11, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0019", reg: "DB_COUNT_CONTROL", name: "ZFAIL_ENABLE", addr: 0x28004, count: 1, stride: 0x0, lo: 12, hi: 15, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0020", reg: "DB_COUNT_CONTROL", name: "SFAIL_ENABLE", addr: 0x28004, count: 1, stride: 0x0, lo: 16, hi: 19, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0021", reg: "DB_COUNT_CONTROL", name: "DBFAIL_ENABLE", addr: 0x28004, count: 1, stride: 0x0, lo: 20, hi: 23, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0022", reg: "DB_COUNT_CONTROL", name: "SLICE_EVEN_ENABLE", addr: 0x28004, count: 1, stride: 0x0, lo: 24, hi: 27, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0023", reg: "DB_COUNT_CONTROL", name: "SLICE_ODD_ENABLE", addr: 0x28004, count: 1, stride: 0x0, lo: 28, hi: 31, disp: Disp::Inert(Why::Occlusion) },
    Field { id: "ctx-0031", reg: "DB_RENDER_OVERRIDE", name: "FORCE_HIZ_ENABLE", addr: 0x2800C, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0032", reg: "DB_RENDER_OVERRIDE", name: "FORCE_HIS_ENABLE0", addr: 0x2800C, count: 1, stride: 0x0, lo: 2, hi: 3, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0033", reg: "DB_RENDER_OVERRIDE", name: "FORCE_HIS_ENABLE1", addr: 0x2800C, count: 1, stride: 0x0, lo: 4, hi: 5, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0034", reg: "DB_RENDER_OVERRIDE", name: "FORCE_SHADER_Z_ORDER", addr: 0x2800C, count: 1, stride: 0x0, lo: 6, hi: 6, disp: Disp::Refused(refusal::DB_SHADER_ORDER_UNMODELED) },
    Field { id: "ctx-0035", reg: "DB_RENDER_OVERRIDE", name: "FAST_Z_DISABLE", addr: 0x2800C, count: 1, stride: 0x0, lo: 7, hi: 7, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0036", reg: "DB_RENDER_OVERRIDE", name: "FAST_STENCIL_DISABLE", addr: 0x2800C, count: 1, stride: 0x0, lo: 8, hi: 8, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0037", reg: "DB_RENDER_OVERRIDE", name: "NOOP_CULL_DISABLE", addr: 0x2800C, count: 1, stride: 0x0, lo: 9, hi: 9, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0038", reg: "DB_RENDER_OVERRIDE", name: "FORCE_COLOR_KILL", addr: 0x2800C, count: 1, stride: 0x0, lo: 10, hi: 10, disp: Disp::Refused(refusal::TARGET_COLOR_KILL_UNMODELED) },
    Field { id: "ctx-0039", reg: "DB_RENDER_OVERRIDE", name: "FORCE_Z_READ", addr: 0x2800C, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0040", reg: "DB_RENDER_OVERRIDE", name: "FORCE_STENCIL_READ", addr: 0x2800C, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0041", reg: "DB_RENDER_OVERRIDE", name: "FORCE_FULL_Z_RANGE", addr: 0x2800C, count: 1, stride: 0x0, lo: 13, hi: 14, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0042", reg: "DB_RENDER_OVERRIDE", name: "FORCE_QC_SMASK_CONFLICT", addr: 0x2800C, count: 1, stride: 0x0, lo: 15, hi: 15, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0044", reg: "DB_RENDER_OVERRIDE", name: "IGNORE_SC_ZRANGE", addr: 0x2800C, count: 1, stride: 0x0, lo: 17, hi: 17, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0045", reg: "DB_RENDER_OVERRIDE", name: "DISABLE_FULLY_COVERED", addr: 0x2800C, count: 1, stride: 0x0, lo: 18, hi: 18, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0046", reg: "DB_RENDER_OVERRIDE", name: "FORCE_Z_LIMIT_SUMM", addr: 0x2800C, count: 1, stride: 0x0, lo: 19, hi: 20, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0047", reg: "DB_RENDER_OVERRIDE", name: "MAX_TILES_IN_DTT", addr: 0x2800C, count: 1, stride: 0x0, lo: 21, hi: 25, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0048", reg: "DB_RENDER_OVERRIDE", name: "DISABLE_TILE_RATE_TILES", addr: 0x2800C, count: 1, stride: 0x0, lo: 26, hi: 26, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0049", reg: "DB_RENDER_OVERRIDE", name: "FORCE_Z_DIRTY", addr: 0x2800C, count: 1, stride: 0x0, lo: 27, hi: 27, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0050", reg: "DB_RENDER_OVERRIDE", name: "FORCE_STENCIL_DIRTY", addr: 0x2800C, count: 1, stride: 0x0, lo: 28, hi: 28, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0051", reg: "DB_RENDER_OVERRIDE", name: "FORCE_Z_VALID", addr: 0x2800C, count: 1, stride: 0x0, lo: 29, hi: 29, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0052", reg: "DB_RENDER_OVERRIDE", name: "FORCE_STENCIL_VALID", addr: 0x2800C, count: 1, stride: 0x0, lo: 30, hi: 30, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0053", reg: "DB_RENDER_OVERRIDE", name: "PRESERVE_COMPRESSION", addr: 0x2800C, count: 1, stride: 0x0, lo: 31, hi: 31, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0054", reg: "DB_RENDER_OVERRIDE2", name: "PARTIAL_SQUAD_LAUNCH_CONTROL", addr: 0x28010, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0055", reg: "DB_RENDER_OVERRIDE2", name: "PARTIAL_SQUAD_LAUNCH_COUNTDOWN", addr: 0x28010, count: 1, stride: 0x0, lo: 2, hi: 4, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0056", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_ZMASK_EXPCLEAR_OPTIMIZATION", addr: 0x28010, count: 1, stride: 0x0, lo: 5, hi: 5, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0057", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_SMEM_EXPCLEAR_OPTIMIZATION", addr: 0x28010, count: 1, stride: 0x0, lo: 6, hi: 6, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0058", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_COLOR_ON_VALIDATION", addr: 0x28010, count: 1, stride: 0x0, lo: 7, hi: 7, disp: Disp::Refused(refusal::TARGET_COLOR_KILL_UNMODELED) },
    Field { id: "ctx-0059", reg: "DB_RENDER_OVERRIDE2", name: "DECOMPRESS_Z_ON_FLUSH", addr: 0x28010, count: 1, stride: 0x0, lo: 8, hi: 8, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0060", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_REG_SNOOP", addr: 0x28010, count: 1, stride: 0x0, lo: 9, hi: 9, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0061", reg: "DB_RENDER_OVERRIDE2", name: "DEPTH_BOUNDS_HIER_DEPTH_DISABLE", addr: 0x28010, count: 1, stride: 0x0, lo: 10, hi: 10, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0062", reg: "DB_RENDER_OVERRIDE2", name: "SEPARATE_HIZS_FUNC_ENABLE", addr: 0x28010, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0063", reg: "DB_RENDER_OVERRIDE2", name: "HIZ_ZFUNC", addr: 0x28010, count: 1, stride: 0x0, lo: 12, hi: 14, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0064", reg: "DB_RENDER_OVERRIDE2", name: "HIS_SFUNC_FF", addr: 0x28010, count: 1, stride: 0x0, lo: 15, hi: 17, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0065", reg: "DB_RENDER_OVERRIDE2", name: "HIS_SFUNC_BF", addr: 0x28010, count: 1, stride: 0x0, lo: 18, hi: 20, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0066", reg: "DB_RENDER_OVERRIDE2", name: "PRESERVE_ZRANGE", addr: 0x28010, count: 1, stride: 0x0, lo: 21, hi: 21, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0067", reg: "DB_RENDER_OVERRIDE2", name: "PRESERVE_SRESULTS", addr: 0x28010, count: 1, stride: 0x0, lo: 22, hi: 22, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0068", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_FAST_PASS", addr: 0x28010, count: 1, stride: 0x0, lo: 23, hi: 23, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0069", reg: "DB_RENDER_OVERRIDE2", name: "ALLOW_PARTIAL_RES_HIER_KILL", addr: 0x28010, count: 1, stride: 0x0, lo: 25, hi: 25, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0070", reg: "DB_RENDER_OVERRIDE2", name: "FORCE_VRS_RATE_FINE", addr: 0x28010, count: 1, stride: 0x0, lo: 26, hi: 26, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0071", reg: "DB_RENDER_OVERRIDE2", name: "CENTROID_COMPUTATION_MODE", addr: 0x28010, count: 1, stride: 0x0, lo: 27, hi: 28, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0083", reg: "DB_DFSM_CONTROL", name: "PUNCHOUT_MODE", addr: 0x28038, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Inert(Why::Dfsm) },
    Field { id: "ctx-0084", reg: "DB_DFSM_CONTROL", name: "POPS_DRAIN_PS_ON_OVERLAP", addr: 0x28038, count: 1, stride: 0x0, lo: 2, hi: 2, disp: Disp::Inert(Why::Dfsm) },
    Field { id: "ctx-0085", reg: "DB_DFSM_CONTROL", name: "DISALLOW_OVERFLOW", addr: 0x28038, count: 1, stride: 0x0, lo: 3, hi: 3, disp: Disp::Inert(Why::Dfsm) },
    Field { id: "ctx-0086", reg: "DB_RESERVED_REG_2", name: "FIELD_1", addr: 0x2803C, count: 1, stride: 0x0, lo: 0, hi: 3, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0087", reg: "DB_RESERVED_REG_2", name: "FIELD_2", addr: 0x2803C, count: 1, stride: 0x0, lo: 4, hi: 7, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0088", reg: "DB_RESERVED_REG_2", name: "FIELD_3", addr: 0x2803C, count: 1, stride: 0x0, lo: 8, hi: 12, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0089", reg: "DB_RESERVED_REG_2", name: "FIELD_4", addr: 0x2803C, count: 1, stride: 0x0, lo: 13, hi: 14, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0090", reg: "DB_RESERVED_REG_2", name: "FIELD_5", addr: 0x2803C, count: 1, stride: 0x0, lo: 15, hi: 16, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0091", reg: "DB_RESERVED_REG_2", name: "FIELD_6", addr: 0x2803C, count: 1, stride: 0x0, lo: 17, hi: 18, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0092", reg: "DB_RESERVED_REG_2", name: "FIELD_7", addr: 0x2803C, count: 1, stride: 0x0, lo: 19, hi: 20, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0093", reg: "DB_RESERVED_REG_2", name: "RESOURCE_LEVEL", addr: 0x2803C, count: 1, stride: 0x0, lo: 28, hi: 31, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0094", reg: "DB_Z_INFO", name: "FORMAT", addr: 0x28040, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Refused(refusal::DEPTH_FORMAT_UNMAPPED) },
    Field { id: "ctx-0095", reg: "DB_Z_INFO", name: "NUM_SAMPLES", addr: 0x28040, count: 1, stride: 0x0, lo: 2, hi: 3, disp: Disp::Applied("nf/msaa.rs (the rasterizer count, every target equal or a named refusal)") },
    Field { id: "ctx-0097", reg: "DB_Z_INFO", name: "FAULT_BEHAVIOR", addr: 0x28040, count: 1, stride: 0x0, lo: 9, hi: 10, disp: Disp::Inert(Why::PrtGated) },
    Field { id: "ctx-0098", reg: "DB_Z_INFO", name: "ITERATE_FLUSH", addr: 0x28040, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0099", reg: "DB_Z_INFO", name: "PARTIALLY_RESIDENT", addr: 0x28040, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Refused(refusal::TARGET_PARTIALLY_RESIDENT) },
    Field { id: "ctx-0100", reg: "DB_Z_INFO", name: "RESERVED_FIELD_1", addr: 0x28040, count: 1, stride: 0x0, lo: 13, hi: 15, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0102", reg: "DB_Z_INFO", name: "ITERATE_256", addr: 0x28040, count: 1, stride: 0x0, lo: 20, hi: 20, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0103", reg: "DB_Z_INFO", name: "DECOMPRESS_ON_N_ZPLANES", addr: 0x28040, count: 1, stride: 0x0, lo: 23, hi: 26, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0104", reg: "DB_Z_INFO", name: "ALLOW_EXPCLEAR", addr: 0x28040, count: 1, stride: 0x0, lo: 27, hi: 27, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0105", reg: "DB_Z_INFO", name: "READ_SIZE", addr: 0x28040, count: 1, stride: 0x0, lo: 28, hi: 28, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0107", reg: "DB_Z_INFO", name: "ZRANGE_PRECISION", addr: 0x28040, count: 1, stride: 0x0, lo: 31, hi: 31, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0110", reg: "DB_STENCIL_INFO", name: "FAULT_BEHAVIOR", addr: 0x28044, count: 1, stride: 0x0, lo: 9, hi: 10, disp: Disp::Inert(Why::PrtGated) },
    Field { id: "ctx-0111", reg: "DB_STENCIL_INFO", name: "ITERATE_FLUSH", addr: 0x28044, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0112", reg: "DB_STENCIL_INFO", name: "PARTIALLY_RESIDENT", addr: 0x28044, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Refused(refusal::TARGET_PARTIALLY_RESIDENT) },
    Field { id: "ctx-0113", reg: "DB_STENCIL_INFO", name: "RESERVED_FIELD_1", addr: 0x28044, count: 1, stride: 0x0, lo: 13, hi: 15, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0114", reg: "DB_STENCIL_INFO", name: "ITERATE_256", addr: 0x28044, count: 1, stride: 0x0, lo: 20, hi: 20, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0115", reg: "DB_STENCIL_INFO", name: "ALLOW_EXPCLEAR", addr: 0x28044, count: 1, stride: 0x0, lo: 27, hi: 27, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0119", reg: "DB_Z_WRITE_BASE", name: "BASE_ADDR", addr: 0x28050, count: 1, stride: 0x0, lo: 0, hi: 31, disp: Disp::Refused(refusal::DEPTH_WRITE_BASE_DIFFERS) },
    Field { id: "ctx-0120", reg: "DB_STENCIL_WRITE_BASE", name: "BASE_ADDR", addr: 0x28054, count: 1, stride: 0x0, lo: 0, hi: 31, disp: Disp::Refused(refusal::DEPTH_WRITE_BASE_DIFFERS) },
    Field { id: "ctx-0121", reg: "DB_RESERVED_REG_1", name: "FIELD_1", addr: 0x28058, count: 1, stride: 0x0, lo: 0, hi: 10, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0122", reg: "DB_RESERVED_REG_1", name: "FIELD_2", addr: 0x28058, count: 1, stride: 0x0, lo: 11, hi: 21, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0123", reg: "DB_RESERVED_REG_3", name: "FIELD_1", addr: 0x2805C, count: 1, stride: 0x0, lo: 0, hi: 21, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0124", reg: "DB_VRS_OVERRIDE_CNTL", name: "VRS_OVERRIDE_RATE_COMBINER_MODE", addr: 0x28064, count: 1, stride: 0x0, lo: 0, hi: 2, disp: Disp::Refused(refusal::VRS_UNSUPPORTED) },
    Field { id: "ctx-0125", reg: "DB_VRS_OVERRIDE_CNTL", name: "VRS_OVERRIDE_RATE_X", addr: 0x28064, count: 1, stride: 0x0, lo: 4, hi: 5, disp: Disp::Inert(Why::VrsGated) },
    Field { id: "ctx-0126", reg: "DB_VRS_OVERRIDE_CNTL", name: "VRS_OVERRIDE_RATE_Y", addr: 0x28064, count: 1, stride: 0x0, lo: 6, hi: 7, disp: Disp::Inert(Why::VrsGated) },
    Field { id: "ctx-0129", reg: "DB_Z_WRITE_BASE_HI", name: "BASE_ADDR_HI", addr: 0x28070, count: 1, stride: 0x0, lo: 0, hi: 7, disp: Disp::Refused(refusal::DEPTH_WRITE_BASE_DIFFERS) },
    Field { id: "ctx-0130", reg: "DB_STENCIL_WRITE_BASE_HI", name: "BASE_ADDR_HI", addr: 0x28074, count: 1, stride: 0x0, lo: 0, hi: 7, disp: Disp::Refused(refusal::DEPTH_WRITE_BASE_DIFFERS) },
    Field { id: "ctx-0132", reg: "DB_RMI_L2_CACHE_CONTROL", name: "Z_WR_POLICY", addr: 0x2807C, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0133", reg: "DB_RMI_L2_CACHE_CONTROL", name: "S_WR_POLICY", addr: 0x2807C, count: 1, stride: 0x0, lo: 2, hi: 3, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0134", reg: "DB_RMI_L2_CACHE_CONTROL", name: "HTILE_WR_POLICY", addr: 0x2807C, count: 1, stride: 0x0, lo: 4, hi: 5, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0135", reg: "DB_RMI_L2_CACHE_CONTROL", name: "ZPCPSD_WR_POLICY", addr: 0x2807C, count: 1, stride: 0x0, lo: 6, hi: 7, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0136", reg: "DB_RMI_L2_CACHE_CONTROL", name: "Z_RD_POLICY", addr: 0x2807C, count: 1, stride: 0x0, lo: 16, hi: 17, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0137", reg: "DB_RMI_L2_CACHE_CONTROL", name: "S_RD_POLICY", addr: 0x2807C, count: 1, stride: 0x0, lo: 18, hi: 19, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0138", reg: "DB_RMI_L2_CACHE_CONTROL", name: "HTILE_RD_POLICY", addr: 0x2807C, count: 1, stride: 0x0, lo: 20, hi: 21, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0139", reg: "DB_RMI_L2_CACHE_CONTROL", name: "Z_BIG_PAGE", addr: 0x2807C, count: 1, stride: 0x0, lo: 24, hi: 24, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0140", reg: "DB_RMI_L2_CACHE_CONTROL", name: "S_BIG_PAGE", addr: 0x2807C, count: 1, stride: 0x0, lo: 25, hi: 25, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0141", reg: "DB_RMI_L2_CACHE_CONTROL", name: "Z_NOALLOC", addr: 0x2807C, count: 1, stride: 0x0, lo: 26, hi: 26, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0142", reg: "DB_RMI_L2_CACHE_CONTROL", name: "S_NOALLOC", addr: 0x2807C, count: 1, stride: 0x0, lo: 27, hi: 27, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0143", reg: "DB_RMI_L2_CACHE_CONTROL", name: "HTILE_NOALLOC", addr: 0x2807C, count: 1, stride: 0x0, lo: 28, hi: 28, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0144", reg: "DB_RMI_L2_CACHE_CONTROL", name: "ZPCPSD_NOALLOC", addr: 0x2807C, count: 1, stride: 0x0, lo: 29, hi: 29, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0239", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "CMASK_WR_POLICY", addr: 0x28410, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0240", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "FMASK_WR_POLICY", addr: 0x28410, count: 1, stride: 0x0, lo: 2, hi: 3, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0241", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "DCC_WR_POLICY", addr: 0x28410, count: 1, stride: 0x0, lo: 4, hi: 5, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0242", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "COLOR_WR_POLICY", addr: 0x28410, count: 1, stride: 0x0, lo: 6, hi: 7, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0243", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "CMASK_RD_POLICY", addr: 0x28410, count: 1, stride: 0x0, lo: 16, hi: 17, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0244", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "FMASK_RD_POLICY", addr: 0x28410, count: 1, stride: 0x0, lo: 18, hi: 19, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0245", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "DCC_RD_POLICY", addr: 0x28410, count: 1, stride: 0x0, lo: 20, hi: 21, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0246", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "COLOR_RD_POLICY", addr: 0x28410, count: 1, stride: 0x0, lo: 22, hi: 23, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0247", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "CMASK_L3_BYPASS", addr: 0x28410, count: 1, stride: 0x0, lo: 24, hi: 24, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0248", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "FMASK_L3_BYPASS", addr: 0x28410, count: 1, stride: 0x0, lo: 25, hi: 25, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0249", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "DCC_L3_BYPASS", addr: 0x28410, count: 1, stride: 0x0, lo: 26, hi: 26, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0250", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "COLOR_L3_BYPASS", addr: 0x28410, count: 1, stride: 0x0, lo: 27, hi: 27, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0251", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "FMASK_BIG_PAGE", addr: 0x28410, count: 1, stride: 0x0, lo: 30, hi: 30, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0252", reg: "CB_RMI_GL2_CACHE_CONTROL", name: "COLOR_BIG_PAGE", addr: 0x28410, count: 1, stride: 0x0, lo: 31, hi: 31, disp: Disp::Inert(Why::CacheControl) },
    Field { id: "ctx-0257", reg: "CB_DCC_CONTROL", name: "OVERWRITE_COMBINER_DISABLE", addr: 0x28424, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-0258", reg: "CB_DCC_CONTROL", name: "OVERWRITE_COMBINER_WATERMARK", addr: 0x28424, count: 1, stride: 0x0, lo: 2, hi: 6, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-0259", reg: "CB_DCC_CONTROL", name: "DISABLE_CONSTANT_ENCODE_AC01", addr: 0x28424, count: 1, stride: 0x0, lo: 8, hi: 8, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-0260", reg: "CB_DCC_CONTROL", name: "DISABLE_CONSTANT_ENCODE_SINGLE", addr: 0x28424, count: 1, stride: 0x0, lo: 9, hi: 9, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-0261", reg: "CB_DCC_CONTROL", name: "DISABLE_CONSTANT_ENCODE_REG", addr: 0x28424, count: 1, stride: 0x0, lo: 10, hi: 10, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-0262", reg: "CB_DCC_CONTROL", name: "DISABLE_ELIMFC_SKIP_OF_AC01", addr: 0x28424, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-0263", reg: "CB_DCC_CONTROL", name: "DISABLE_ELIMFC_SKIP_OF_SINGLE", addr: 0x28424, count: 1, stride: 0x0, lo: 13, hi: 13, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-0264", reg: "CB_DCC_CONTROL", name: "ENABLE_ELIMFC_SKIP_OF_REG", addr: 0x28424, count: 1, stride: 0x0, lo: 14, hi: 14, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-0265", reg: "CB_COVERAGE_OUT_CONTROL", name: "COVERAGE_OUT_ENABLE", addr: 0x28428, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Refused(refusal::COVERAGE_OUT_UNSUPPORTED) },
    Field { id: "ctx-0266", reg: "CB_COVERAGE_OUT_CONTROL", name: "COVERAGE_OUT_MRT", addr: 0x28428, count: 1, stride: 0x0, lo: 1, hi: 3, disp: Disp::Inert(Why::CoverageGated) },
    Field { id: "ctx-0267", reg: "CB_COVERAGE_OUT_CONTROL", name: "COVERAGE_OUT_CHANNEL", addr: 0x28428, count: 1, stride: 0x0, lo: 4, hi: 5, disp: Disp::Inert(Why::CoverageGated) },
    Field { id: "ctx-0268", reg: "CB_COVERAGE_OUT_CONTROL", name: "COVERAGE_OUT_SAMPLES", addr: 0x28428, count: 1, stride: 0x0, lo: 8, hi: 11, disp: Disp::Inert(Why::CoverageGated) },
    Field { id: "ctx-0279", reg: "DB_STENCILREFMASK_BF", name: "STENCILTESTVAL_BF", addr: 0x28434, count: 1, stride: 0x0, lo: 0, hi: 7, disp: Disp::Applied("direct/part.rs RasterFacts::facts (face)") },
    Field { id: "ctx-0280", reg: "DB_STENCILREFMASK_BF", name: "STENCILMASK_BF", addr: 0x28434, count: 1, stride: 0x0, lo: 8, hi: 15, disp: Disp::Applied("direct/part.rs RasterFacts::facts (face)") },
    Field { id: "ctx-0281", reg: "DB_STENCILREFMASK_BF", name: "STENCILWRITEMASK_BF", addr: 0x28434, count: 1, stride: 0x0, lo: 16, hi: 23, disp: Disp::Applied("direct/part.rs RasterFacts::facts (face)") },
    Field { id: "ctx-0282", reg: "DB_STENCILREFMASK_BF", name: "STENCILOPVAL_BF", addr: 0x28434, count: 1, stride: 0x0, lo: 24, hi: 31, disp: Disp::Applied("targets.rs decode (stencil_consumed gate; the op value is read only through the exported op, refused)") },
    Field { id: "ctx-0396", reg: "SX_PS_DOWNCONVERT_CONTROL", name: "MRT0_FMT_MAPPING_DISABLE", addr: 0x28750, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Inert(Why::DownconvertGated) },
    Field { id: "ctx-0397", reg: "SX_PS_DOWNCONVERT_CONTROL", name: "MRT1_FMT_MAPPING_DISABLE", addr: 0x28750, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Inert(Why::DownconvertGated) },
    Field { id: "ctx-0398", reg: "SX_PS_DOWNCONVERT_CONTROL", name: "MRT2_FMT_MAPPING_DISABLE", addr: 0x28750, count: 1, stride: 0x0, lo: 2, hi: 2, disp: Disp::Inert(Why::DownconvertGated) },
    Field { id: "ctx-0399", reg: "SX_PS_DOWNCONVERT_CONTROL", name: "MRT3_FMT_MAPPING_DISABLE", addr: 0x28750, count: 1, stride: 0x0, lo: 3, hi: 3, disp: Disp::Inert(Why::DownconvertGated) },
    Field { id: "ctx-0400", reg: "SX_PS_DOWNCONVERT_CONTROL", name: "MRT4_FMT_MAPPING_DISABLE", addr: 0x28750, count: 1, stride: 0x0, lo: 4, hi: 4, disp: Disp::Inert(Why::DownconvertGated) },
    Field { id: "ctx-0401", reg: "SX_PS_DOWNCONVERT_CONTROL", name: "MRT5_FMT_MAPPING_DISABLE", addr: 0x28750, count: 1, stride: 0x0, lo: 5, hi: 5, disp: Disp::Inert(Why::DownconvertGated) },
    Field { id: "ctx-0402", reg: "SX_PS_DOWNCONVERT_CONTROL", name: "MRT6_FMT_MAPPING_DISABLE", addr: 0x28750, count: 1, stride: 0x0, lo: 6, hi: 6, disp: Disp::Inert(Why::DownconvertGated) },
    Field { id: "ctx-0403", reg: "SX_PS_DOWNCONVERT_CONTROL", name: "MRT7_FMT_MAPPING_DISABLE", addr: 0x28750, count: 1, stride: 0x0, lo: 7, hi: 7, disp: Disp::Inert(Why::DownconvertGated) },
    Field { id: "ctx-0404", reg: "SX_PS_DOWNCONVERT", name: "MRT0", addr: 0x28754, count: 1, stride: 0x0, lo: 0, hi: 3, disp: Disp::Refused(refusal::SX_DOWNCONVERT_UNSUPPORTED) },
    Field { id: "ctx-0405", reg: "SX_PS_DOWNCONVERT", name: "MRT1", addr: 0x28754, count: 1, stride: 0x0, lo: 4, hi: 7, disp: Disp::Refused(refusal::SX_DOWNCONVERT_UNSUPPORTED) },
    Field { id: "ctx-0406", reg: "SX_PS_DOWNCONVERT", name: "MRT2", addr: 0x28754, count: 1, stride: 0x0, lo: 8, hi: 11, disp: Disp::Refused(refusal::SX_DOWNCONVERT_UNSUPPORTED) },
    Field { id: "ctx-0407", reg: "SX_PS_DOWNCONVERT", name: "MRT3", addr: 0x28754, count: 1, stride: 0x0, lo: 12, hi: 15, disp: Disp::Refused(refusal::SX_DOWNCONVERT_UNSUPPORTED) },
    Field { id: "ctx-0408", reg: "SX_PS_DOWNCONVERT", name: "MRT4", addr: 0x28754, count: 1, stride: 0x0, lo: 16, hi: 19, disp: Disp::Refused(refusal::SX_DOWNCONVERT_UNSUPPORTED) },
    Field { id: "ctx-0409", reg: "SX_PS_DOWNCONVERT", name: "MRT5", addr: 0x28754, count: 1, stride: 0x0, lo: 20, hi: 23, disp: Disp::Refused(refusal::SX_DOWNCONVERT_UNSUPPORTED) },
    Field { id: "ctx-0410", reg: "SX_PS_DOWNCONVERT", name: "MRT6", addr: 0x28754, count: 1, stride: 0x0, lo: 24, hi: 27, disp: Disp::Refused(refusal::SX_DOWNCONVERT_UNSUPPORTED) },
    Field { id: "ctx-0411", reg: "SX_PS_DOWNCONVERT", name: "MRT7", addr: 0x28754, count: 1, stride: 0x0, lo: 28, hi: 31, disp: Disp::Refused(refusal::SX_DOWNCONVERT_UNSUPPORTED) },
    Field { id: "ctx-0412", reg: "SX_BLEND_OPT_EPSILON", name: "MRT0_EPSILON", addr: 0x28758, count: 1, stride: 0x0, lo: 0, hi: 3, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0413", reg: "SX_BLEND_OPT_EPSILON", name: "MRT1_EPSILON", addr: 0x28758, count: 1, stride: 0x0, lo: 4, hi: 7, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0414", reg: "SX_BLEND_OPT_EPSILON", name: "MRT2_EPSILON", addr: 0x28758, count: 1, stride: 0x0, lo: 8, hi: 11, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0415", reg: "SX_BLEND_OPT_EPSILON", name: "MRT3_EPSILON", addr: 0x28758, count: 1, stride: 0x0, lo: 12, hi: 15, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0416", reg: "SX_BLEND_OPT_EPSILON", name: "MRT4_EPSILON", addr: 0x28758, count: 1, stride: 0x0, lo: 16, hi: 19, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0417", reg: "SX_BLEND_OPT_EPSILON", name: "MRT5_EPSILON", addr: 0x28758, count: 1, stride: 0x0, lo: 20, hi: 23, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0418", reg: "SX_BLEND_OPT_EPSILON", name: "MRT6_EPSILON", addr: 0x28758, count: 1, stride: 0x0, lo: 24, hi: 27, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0419", reg: "SX_BLEND_OPT_EPSILON", name: "MRT7_EPSILON", addr: 0x28758, count: 1, stride: 0x0, lo: 28, hi: 31, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0420", reg: "SX_BLEND_OPT_CONTROL", name: "MRT0_COLOR_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0421", reg: "SX_BLEND_OPT_CONTROL", name: "MRT0_ALPHA_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0422", reg: "SX_BLEND_OPT_CONTROL", name: "MRT1_COLOR_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 4, hi: 4, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0423", reg: "SX_BLEND_OPT_CONTROL", name: "MRT1_ALPHA_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 5, hi: 5, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0424", reg: "SX_BLEND_OPT_CONTROL", name: "MRT2_COLOR_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 8, hi: 8, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0425", reg: "SX_BLEND_OPT_CONTROL", name: "MRT2_ALPHA_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 9, hi: 9, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0426", reg: "SX_BLEND_OPT_CONTROL", name: "MRT3_COLOR_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0427", reg: "SX_BLEND_OPT_CONTROL", name: "MRT3_ALPHA_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 13, hi: 13, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0428", reg: "SX_BLEND_OPT_CONTROL", name: "MRT4_COLOR_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 16, hi: 16, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0429", reg: "SX_BLEND_OPT_CONTROL", name: "MRT4_ALPHA_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 17, hi: 17, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0430", reg: "SX_BLEND_OPT_CONTROL", name: "MRT5_COLOR_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 20, hi: 20, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0431", reg: "SX_BLEND_OPT_CONTROL", name: "MRT5_ALPHA_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 21, hi: 21, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0432", reg: "SX_BLEND_OPT_CONTROL", name: "MRT6_COLOR_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 24, hi: 24, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0433", reg: "SX_BLEND_OPT_CONTROL", name: "MRT6_ALPHA_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 25, hi: 25, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0434", reg: "SX_BLEND_OPT_CONTROL", name: "MRT7_COLOR_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 28, hi: 28, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0435", reg: "SX_BLEND_OPT_CONTROL", name: "MRT7_ALPHA_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 29, hi: 29, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0436", reg: "SX_BLEND_OPT_CONTROL", name: "PIXEN_ZERO_OPT_DISABLE", addr: 0x2875C, count: 1, stride: 0x0, lo: 31, hi: 31, disp: Disp::Inert(Why::SxOptDisable) },
    Field { id: "ctx-0437", reg: "SX_MRTn_BLEND_OPT", name: "COLOR_SRC_OPT", addr: 0x28760, count: 8, stride: 0x4, lo: 0, hi: 2, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0438", reg: "SX_MRTn_BLEND_OPT", name: "COLOR_DST_OPT", addr: 0x28760, count: 8, stride: 0x4, lo: 4, hi: 6, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0439", reg: "SX_MRTn_BLEND_OPT", name: "COLOR_COMB_FCN", addr: 0x28760, count: 8, stride: 0x4, lo: 8, hi: 10, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0440", reg: "SX_MRTn_BLEND_OPT", name: "ALPHA_SRC_OPT", addr: 0x28760, count: 8, stride: 0x4, lo: 16, hi: 18, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0441", reg: "SX_MRTn_BLEND_OPT", name: "ALPHA_DST_OPT", addr: 0x28760, count: 8, stride: 0x4, lo: 20, hi: 22, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0442", reg: "SX_MRTn_BLEND_OPT", name: "ALPHA_COMB_FCN", addr: 0x28760, count: 8, stride: 0x4, lo: 24, hi: 26, disp: Disp::Refused(refusal::SX_BLEND_OPT_UNMODELED) },
    Field { id: "ctx-0477", reg: "DB_DEPTH_CONTROL", name: "ENABLE_COLOR_WRITES_ON_DEPTH_FAIL", addr: 0x28800, count: 1, stride: 0x0, lo: 30, hi: 30, disp: Disp::Refused(refusal::DEPTH_RESULT_COLOR_WRITE_UNSUPPORTED) },
    Field { id: "ctx-0478", reg: "DB_DEPTH_CONTROL", name: "DISABLE_COLOR_WRITES_ON_DEPTH_PASS", addr: 0x28800, count: 1, stride: 0x0, lo: 31, hi: 31, disp: Disp::Refused(refusal::DEPTH_RESULT_COLOR_WRITE_UNSUPPORTED) },
    Field { id: "ctx-0479", reg: "DB_EQAA", name: "MAX_ANCHOR_SAMPLES", addr: 0x28804, count: 1, stride: 0x0, lo: 0, hi: 2, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0480", reg: "DB_EQAA", name: "PS_ITER_SAMPLES", addr: 0x28804, count: 1, stride: 0x0, lo: 4, hi: 6, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0481", reg: "DB_EQAA", name: "MASK_EXPORT_NUM_SAMPLES", addr: 0x28804, count: 1, stride: 0x0, lo: 8, hi: 10, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0482", reg: "DB_EQAA", name: "ALPHA_TO_MASK_NUM_SAMPLES", addr: 0x28804, count: 1, stride: 0x0, lo: 12, hi: 14, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0483", reg: "DB_EQAA", name: "HIGH_QUALITY_INTERSECTIONS", addr: 0x28804, count: 1, stride: 0x0, lo: 16, hi: 16, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0484", reg: "DB_EQAA", name: "INCOHERENT_EQAA_READS", addr: 0x28804, count: 1, stride: 0x0, lo: 17, hi: 17, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0485", reg: "DB_EQAA", name: "INTERPOLATE_COMP_Z", addr: 0x28804, count: 1, stride: 0x0, lo: 18, hi: 18, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0486", reg: "DB_EQAA", name: "INTERPOLATE_SRC_Z", addr: 0x28804, count: 1, stride: 0x0, lo: 19, hi: 19, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0487", reg: "DB_EQAA", name: "STATIC_ANCHOR_ASSOCIATIONS", addr: 0x28804, count: 1, stride: 0x0, lo: 20, hi: 20, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0488", reg: "DB_EQAA", name: "ALPHA_TO_MASK_EQAA_DISABLE", addr: 0x28804, count: 1, stride: 0x0, lo: 21, hi: 21, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0489", reg: "DB_EQAA", name: "OVERRASTERIZATION_AMOUNT", addr: 0x28804, count: 1, stride: 0x0, lo: 24, hi: 26, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0490", reg: "DB_EQAA", name: "ENABLE_POSTZ_OVERRASTERIZATION", addr: 0x28804, count: 1, stride: 0x0, lo: 27, hi: 27, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0491", reg: "CB_COLOR_CONTROL", name: "DISABLE_DUAL_QUAD", addr: 0x28808, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Inert(Why::DualQuad) },
    Field { id: "ctx-0492", reg: "CB_COLOR_CONTROL", name: "ENABLE_1FRAG_PS_INVOKE", addr: 0x28808, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Inert(Why::MsaaGated) },
    Field { id: "ctx-0493", reg: "CB_COLOR_CONTROL", name: "DEGAMMA_ENABLE", addr: 0x28808, count: 1, stride: 0x0, lo: 3, hi: 3, disp: Disp::Refused(refusal::CB_DEGAMMA_UNSUPPORTED) },
    Field { id: "ctx-0494", reg: "CB_COLOR_CONTROL", name: "MODE", addr: 0x28808, count: 1, stride: 0x0, lo: 4, hi: 6, disp: Disp::Refused(refusal::CB_MODE_UNSUPPORTED) },
    Field { id: "ctx-0497", reg: "DB_SHADER_CONTROL", name: "STENCIL_TEST_VAL_EXPORT_ENABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Refused(refusal::STENCIL_EXPORT_UNSUPPORTED) },
    Field { id: "ctx-0498", reg: "DB_SHADER_CONTROL", name: "STENCIL_OP_VAL_EXPORT_ENABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 2, hi: 2, disp: Disp::Refused(refusal::STENCIL_EXPORT_UNSUPPORTED) },
    Field { id: "ctx-0499", reg: "DB_SHADER_CONTROL", name: "Z_ORDER", addr: 0x2880C, count: 1, stride: 0x0, lo: 4, hi: 5, disp: Disp::Applied("targets.rs pixel_order (the program's declaration from Z_ORDER with DEPTH_BEFORE_SHADER and a memory-writing program; round R6c)") },
    Field { id: "ctx-0503", reg: "DB_SHADER_CONTROL", name: "EXEC_ON_HIER_FAIL", addr: 0x2880C, count: 1, stride: 0x0, lo: 9, hi: 9, disp: Disp::Refused(refusal::DB_SHADER_ORDER_UNMODELED) },
    Field { id: "ctx-0504", reg: "DB_SHADER_CONTROL", name: "EXEC_ON_NOOP", addr: 0x2880C, count: 1, stride: 0x0, lo: 10, hi: 10, disp: Disp::Applied("targets.rs pixel_order (EXEC_ON_NOOP clear with a memory-writing program and no colour slot refuses; round R6c)") },
    Field { id: "ctx-0505", reg: "DB_SHADER_CONTROL", name: "ALPHA_TO_MASK_DISABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Refused(refusal::ALPHA_TO_MASK_DISABLE_WITH_ENABLE) },
    Field { id: "ctx-0507", reg: "DB_SHADER_CONTROL", name: "CONSERVATIVE_Z_EXPORT", addr: 0x2880C, count: 1, stride: 0x0, lo: 13, hi: 14, disp: Disp::Refused(refusal::CONSERVATIVE_Z_EXPORT_RESERVED) },
    Field { id: "ctx-0508", reg: "DB_SHADER_CONTROL", name: "DUAL_QUAD_DISABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 15, hi: 15, disp: Disp::Inert(Why::DualQuad) },
    Field { id: "ctx-0509", reg: "DB_SHADER_CONTROL", name: "PRIMITIVE_ORDERED_PIXEL_SHADER", addr: 0x2880C, count: 1, stride: 0x0, lo: 16, hi: 16, disp: Disp::Refused(refusal::POPS_UNSUPPORTED) },
    Field { id: "ctx-0510", reg: "DB_SHADER_CONTROL", name: "EXEC_IF_OVERLAPPED", addr: 0x2880C, count: 1, stride: 0x0, lo: 17, hi: 17, disp: Disp::Refused(refusal::DB_SHADER_ORDER_UNMODELED) },
    Field { id: "ctx-0511", reg: "DB_SHADER_CONTROL", name: "POPS_OVERLAP_NUM_SAMPLES", addr: 0x2880C, count: 1, stride: 0x0, lo: 20, hi: 22, disp: Disp::Inert(Why::PopsGated) },
    Field { id: "ctx-0512", reg: "DB_SHADER_CONTROL", name: "PRE_SHADER_DEPTH_COVERAGE_ENABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 23, hi: 23, disp: Disp::Refused(refusal::POST_DEPTH_COVERAGE_UNSUPPORTED) },
    Field { id: "ctx-0776", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_1", addr: 0x28ABC, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0777", reg: "DB_HTILE_SURFACE", name: "FULL_CACHE", addr: 0x28ABC, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0778", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_2", addr: 0x28ABC, count: 1, stride: 0x0, lo: 2, hi: 2, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0779", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_3", addr: 0x28ABC, count: 1, stride: 0x0, lo: 3, hi: 3, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0780", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_4", addr: 0x28ABC, count: 1, stride: 0x0, lo: 4, hi: 9, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0781", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_5", addr: 0x28ABC, count: 1, stride: 0x0, lo: 10, hi: 15, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0782", reg: "DB_HTILE_SURFACE", name: "DST_OUTSIDE_ZERO_TO_ONE", addr: 0x28ABC, count: 1, stride: 0x0, lo: 16, hi: 16, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0783", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_6", addr: 0x28ABC, count: 1, stride: 0x0, lo: 17, hi: 17, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0785", reg: "DB_HTILE_SURFACE", name: "VRS_HTILE_ENCODING", addr: 0x28ABC, count: 1, stride: 0x0, lo: 19, hi: 20, disp: Disp::Refused(refusal::VRS_UNSUPPORTED) },
    Field { id: "ctx-0786", reg: "DB_SRESULTS_COMPARE_STATE0", name: "COMPAREFUNC0", addr: 0x28AC0, count: 1, stride: 0x0, lo: 0, hi: 2, disp: Disp::Inert(Why::SResults) },
    Field { id: "ctx-0787", reg: "DB_SRESULTS_COMPARE_STATE0", name: "COMPAREVALUE0", addr: 0x28AC0, count: 1, stride: 0x0, lo: 4, hi: 11, disp: Disp::Inert(Why::SResults) },
    Field { id: "ctx-0788", reg: "DB_SRESULTS_COMPARE_STATE0", name: "COMPAREMASK0", addr: 0x28AC0, count: 1, stride: 0x0, lo: 12, hi: 19, disp: Disp::Inert(Why::SResults) },
    Field { id: "ctx-0789", reg: "DB_SRESULTS_COMPARE_STATE0", name: "ENABLE0", addr: 0x28AC0, count: 1, stride: 0x0, lo: 24, hi: 24, disp: Disp::Refused(refusal::DB_SRESULTS_COMPARE_UNMODELED) },
    Field { id: "ctx-0790", reg: "DB_SRESULTS_COMPARE_STATE1", name: "COMPAREFUNC1", addr: 0x28AC4, count: 1, stride: 0x0, lo: 0, hi: 2, disp: Disp::Inert(Why::SResults) },
    Field { id: "ctx-0791", reg: "DB_SRESULTS_COMPARE_STATE1", name: "COMPAREVALUE1", addr: 0x28AC4, count: 1, stride: 0x0, lo: 4, hi: 11, disp: Disp::Inert(Why::SResults) },
    Field { id: "ctx-0792", reg: "DB_SRESULTS_COMPARE_STATE1", name: "COMPAREMASK1", addr: 0x28AC4, count: 1, stride: 0x0, lo: 12, hi: 19, disp: Disp::Inert(Why::SResults) },
    Field { id: "ctx-0793", reg: "DB_SRESULTS_COMPARE_STATE1", name: "ENABLE1", addr: 0x28AC4, count: 1, stride: 0x0, lo: 24, hi: 24, disp: Disp::Refused(refusal::DB_SRESULTS_COMPARE_UNMODELED) },
    Field { id: "ctx-0794", reg: "DB_PRELOAD_CONTROL", name: "START_X", addr: 0x28AC8, count: 1, stride: 0x0, lo: 0, hi: 7, disp: Disp::Inert(Why::Preload) },
    Field { id: "ctx-0795", reg: "DB_PRELOAD_CONTROL", name: "START_Y", addr: 0x28AC8, count: 1, stride: 0x0, lo: 8, hi: 15, disp: Disp::Inert(Why::Preload) },
    Field { id: "ctx-0796", reg: "DB_PRELOAD_CONTROL", name: "MAX_X", addr: 0x28AC8, count: 1, stride: 0x0, lo: 16, hi: 23, disp: Disp::Inert(Why::Preload) },
    Field { id: "ctx-0797", reg: "DB_PRELOAD_CONTROL", name: "MAX_Y", addr: 0x28AC8, count: 1, stride: 0x0, lo: 24, hi: 31, disp: Disp::Inert(Why::Preload) },
    Field { id: "ctx-0902", reg: "PA_SC_AA_CONFIG", name: "MSAA_NUM_SAMPLES", addr: 0x28BE0, count: 1, stride: 0x0, lo: 0, hi: 2, disp: Disp::Applied("nf/msaa.rs (the rasterizer count, every target equal or a named refusal)") },
    Field { id: "ctx-0996", reg: "CB_COLORn_PITCH", name: "TILE_MAX", addr: 0x28C64, count: 8, stride: 0x3C, lo: 0, hi: 10, disp: Disp::Refused(refusal::TARGET_PITCH_SLICE_UNMODELED) },
    Field { id: "ctx-0997", reg: "CB_COLORn_PITCH", name: "FMASK_TILE_MAX", addr: 0x28C64, count: 8, stride: 0x3C, lo: 20, hi: 30, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-0998", reg: "CB_COLORn_SLICE", name: "TILE_MAX", addr: 0x28C68, count: 8, stride: 0x3C, lo: 0, hi: 21, disp: Disp::Refused(refusal::TARGET_PITCH_SLICE_UNMODELED) },
    Field { id: "ctx-1000", reg: "CB_COLORn_VIEW", name: "SLICE_MAX", addr: 0x28C6C, count: 8, stride: 0x3C, lo: 13, hi: 25, disp: Disp::Refused(refusal::TARGET_VIEW_SLICE_MAX_WIDE) },
    Field { id: "ctx-1003", reg: "CB_COLORn_INFO", name: "FORMAT", addr: 0x28C70, count: 8, stride: 0x3C, lo: 2, hi: 6, disp: Disp::Refused(refusal::COLOR_FORMAT_UNMAPPED) },
    Field { id: "ctx-1004", reg: "CB_COLORn_INFO", name: "LINEAR_GENERAL", addr: 0x28C70, count: 8, stride: 0x3C, lo: 7, hi: 7, disp: Disp::Refused(refusal::TARGET_LINEAR_GENERAL_UNMODELED) },
    Field { id: "ctx-1005", reg: "CB_COLORn_INFO", name: "NUMBER_TYPE", addr: 0x28C70, count: 8, stride: 0x3C, lo: 8, hi: 10, disp: Disp::Refused(refusal::COLOR_FORMAT_UNMAPPED) },
    Field { id: "ctx-1006", reg: "CB_COLORn_INFO", name: "COMP_SWAP", addr: 0x28C70, count: 8, stride: 0x3C, lo: 11, hi: 12, disp: Disp::Refused(refusal::COLOR_FORMAT_UNMAPPED) },
    Field { id: "ctx-1007", reg: "CB_COLORn_INFO", name: "FAST_CLEAR", addr: 0x28C70, count: 8, stride: 0x3C, lo: 13, hi: 13, disp: Disp::Refused(refusal::TARGET_CMASK_FMASK_UNMODELED) },
    Field { id: "ctx-1008", reg: "CB_COLORn_INFO", name: "COMPRESSION", addr: 0x28C70, count: 8, stride: 0x3C, lo: 14, hi: 14, disp: Disp::Refused(refusal::TARGET_CMASK_FMASK_UNMODELED) },
    Field { id: "ctx-1009", reg: "CB_COLORn_INFO", name: "BLEND_CLAMP", addr: 0x28C70, count: 8, stride: 0x3C, lo: 15, hi: 15, disp: Disp::Applied("targets.rs conversion_holes (named holes blend_clamp_off_vulkan_clamps and blend_clamp_on_vulkan_does_not_clamp; the draw is made)") },
    Field { id: "ctx-1010", reg: "CB_COLORn_INFO", name: "BLEND_BYPASS", addr: 0x28C70, count: 8, stride: 0x3C, lo: 16, hi: 16, disp: Disp::Applied("draw.rs state_of_faces (the slot is drawn with blend off; targetstate::slot_bypasses_blend, census blend_bypass_writes_source)") },
    Field { id: "ctx-1011", reg: "CB_COLORn_INFO", name: "SIMPLE_FLOAT", addr: 0x28C70, count: 8, stride: 0x3C, lo: 17, hi: 17, disp: Disp::Applied("targetstate::rows_of (both values taken, no Vulkan word; census target_simple_float:<v>)") },
    Field { id: "ctx-1012", reg: "CB_COLORn_INFO", name: "ROUND_MODE", addr: 0x28C70, count: 8, stride: 0x3C, lo: 18, hi: 18, disp: Disp::Applied("targets.rs conversion_holes (named hole round_mode_off_format_rule; the draw is made)") },
    Field { id: "ctx-1013", reg: "CB_COLORn_INFO", name: "CMASK_IS_LINEAR", addr: 0x28C70, count: 8, stride: 0x3C, lo: 19, hi: 19, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1014", reg: "CB_COLORn_INFO", name: "BLEND_OPT_DONT_RD_DST", addr: 0x28C70, count: 8, stride: 0x3C, lo: 20, hi: 22, disp: Disp::Refused(refusal::TARGET_BLEND_OPT_FORCED) },
    Field { id: "ctx-1015", reg: "CB_COLORn_INFO", name: "BLEND_OPT_DISCARD_PIXEL", addr: 0x28C70, count: 8, stride: 0x3C, lo: 23, hi: 25, disp: Disp::Refused(refusal::TARGET_BLEND_OPT_FORCED) },
    Field { id: "ctx-1016", reg: "CB_COLORn_INFO", name: "FMASK_COMPRESSION_DISABLE", addr: 0x28C70, count: 8, stride: 0x3C, lo: 26, hi: 26, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1017", reg: "CB_COLORn_INFO", name: "FMASK_COMPRESS_1FRAG_ONLY", addr: 0x28C70, count: 8, stride: 0x3C, lo: 27, hi: 27, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1019", reg: "CB_COLORn_INFO", name: "CMASK_ADDR_TYPE", addr: 0x28C70, count: 8, stride: 0x3C, lo: 29, hi: 30, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1020", reg: "CB_COLORn_INFO", name: "NBC_TILING", addr: 0x28C70, count: 8, stride: 0x3C, lo: 31, hi: 31, disp: Disp::Refused(refusal::TARGET_NBC_TILING_UNMODELED) },
    Field { id: "ctx-1021", reg: "CB_COLORn_ATTRIB", name: "TILE_MODE_INDEX", addr: 0x28C74, count: 8, stride: 0x3C, lo: 0, hi: 4, disp: Disp::Inert(Why::Legacy) },
    Field { id: "ctx-1022", reg: "CB_COLORn_ATTRIB", name: "FMASK_TILE_MODE_INDEX", addr: 0x28C74, count: 8, stride: 0x3C, lo: 5, hi: 9, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1023", reg: "CB_COLORn_ATTRIB", name: "FMASK_BANK_HEIGHT", addr: 0x28C74, count: 8, stride: 0x3C, lo: 10, hi: 11, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1024", reg: "CB_COLORn_ATTRIB", name: "NUM_SAMPLES", addr: 0x28C74, count: 8, stride: 0x3C, lo: 12, hi: 14, disp: Disp::Applied("nf/msaa.rs (the rasterizer count, every target equal or a named refusal)") },
    Field { id: "ctx-1025", reg: "CB_COLORn_ATTRIB", name: "NUM_FRAGMENTS", addr: 0x28C74, count: 8, stride: 0x3C, lo: 15, hi: 16, disp: Disp::Applied("nf/msaa.rs (the rasterizer count, every target equal or a named refusal)") },
    Field { id: "ctx-1026", reg: "CB_COLORn_ATTRIB", name: "FORCE_DST_ALPHA_1", addr: 0x28C74, count: 8, stride: 0x3C, lo: 17, hi: 17, disp: Disp::Refused(refusal::TARGET_FORCE_DST_ALPHA_UNSUPPORTED) },
    Field { id: "ctx-1027", reg: "CB_COLORn_ATTRIB", name: "DISABLE_FMASK_NOFETCH_OPT", addr: 0x28C74, count: 8, stride: 0x3C, lo: 18, hi: 18, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1028", reg: "CB_COLORn_ATTRIB", name: "LIMIT_COLOR_FETCH_TO_256B_MAX", addr: 0x28C74, count: 8, stride: 0x3C, lo: 19, hi: 19, disp: Disp::Inert(Why::FetchSize) },
    Field { id: "ctx-1029", reg: "CB_COLORn_DCC_CONTROL", name: "OVERWRITE_COMBINER_DISABLE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 0, hi: 0, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1030", reg: "CB_COLORn_DCC_CONTROL", name: "KEY_CLEAR_ENABLE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 1, hi: 1, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1031", reg: "CB_COLORn_DCC_CONTROL", name: "MAX_UNCOMPRESSED_BLOCK_SIZE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 2, hi: 3, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1032", reg: "CB_COLORn_DCC_CONTROL", name: "MIN_COMPRESSED_BLOCK_SIZE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 4, hi: 4, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1033", reg: "CB_COLORn_DCC_CONTROL", name: "MAX_COMPRESSED_BLOCK_SIZE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 5, hi: 6, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1034", reg: "CB_COLORn_DCC_CONTROL", name: "COLOR_TRANSFORM", addr: 0x28C78, count: 8, stride: 0x3C, lo: 7, hi: 8, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1035", reg: "CB_COLORn_DCC_CONTROL", name: "INDEPENDENT_64B_BLOCKS", addr: 0x28C78, count: 8, stride: 0x3C, lo: 9, hi: 9, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1036", reg: "CB_COLORn_DCC_CONTROL", name: "LOSSY_RGB_PRECISION", addr: 0x28C78, count: 8, stride: 0x3C, lo: 10, hi: 13, disp: Disp::Refused(refusal::TARGET_DCC_LOSSY_UNMODELED) },
    Field { id: "ctx-1037", reg: "CB_COLORn_DCC_CONTROL", name: "LOSSY_ALPHA_PRECISION", addr: 0x28C78, count: 8, stride: 0x3C, lo: 14, hi: 17, disp: Disp::Refused(refusal::TARGET_DCC_LOSSY_UNMODELED) },
    Field { id: "ctx-1038", reg: "CB_COLORn_DCC_CONTROL", name: "DISABLE_CONSTANT_ENCODE_REG", addr: 0x28C78, count: 8, stride: 0x3C, lo: 18, hi: 18, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1039", reg: "CB_COLORn_DCC_CONTROL", name: "ENABLE_CONSTANT_ENCODE_REG_WRITE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 19, hi: 19, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1040", reg: "CB_COLORn_DCC_CONTROL", name: "INDEPENDENT_128B_BLOCKS", addr: 0x28C78, count: 8, stride: 0x3C, lo: 20, hi: 20, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1041", reg: "CB_COLORn_DCC_CONTROL", name: "SKIP_LOW_COMP_RATIO", addr: 0x28C78, count: 8, stride: 0x3C, lo: 21, hi: 21, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1042", reg: "CB_COLORn_DCC_CONTROL", name: "DCC_COMPRESS_DISABLE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 22, hi: 22, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1043", reg: "CB_COLORn_CMASK", name: "CMASK_BASE", addr: 0x28C7C, count: 8, stride: 0x3C, lo: 0, hi: 31, disp: Disp::Refused(refusal::TARGET_CMASK_FMASK_UNMODELED) },
    Field { id: "ctx-1044", reg: "CB_COLORn_CMASK_SLICE", name: "TILE_MAX", addr: 0x28C80, count: 8, stride: 0x3C, lo: 0, hi: 13, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1045", reg: "CB_COLORn_FMASK", name: "FMASK_BASE", addr: 0x28C84, count: 8, stride: 0x3C, lo: 0, hi: 31, disp: Disp::Refused(refusal::TARGET_CMASK_FMASK_UNMODELED) },
    Field { id: "ctx-1046", reg: "CB_COLORn_FMASK_SLICE", name: "TILE_MAX", addr: 0x28C88, count: 8, stride: 0x3C, lo: 0, hi: 21, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1051", reg: "CB_COLORn_CMASK_BASE_EXT", name: "BASE_ADDR_HI", addr: 0x28E60, count: 8, stride: 0x4, lo: 0, hi: 7, disp: Disp::Refused(refusal::TARGET_CMASK_FMASK_UNMODELED) },
    Field { id: "ctx-1052", reg: "CB_COLORn_FMASK_BASE_EXT", name: "BASE_ADDR_HI", addr: 0x28E80, count: 8, stride: 0x4, lo: 0, hi: 7, disp: Disp::Refused(refusal::TARGET_CMASK_FMASK_UNMODELED) },
    Field { id: "ctx-1060", reg: "CB_COLORn_ATTRIB3", name: "FMASK_SW_MODE", addr: 0x28EE0, count: 8, stride: 0x4, lo: 19, hi: 23, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1061", reg: "CB_COLORn_ATTRIB3", name: "RESOURCE_TYPE", addr: 0x28EE0, count: 8, stride: 0x4, lo: 24, hi: 25, disp: Disp::Refused(refusal::TARGET_RESOURCE_TYPE_UNMODELED) },
    Field { id: "ctx-1062", reg: "CB_COLORn_ATTRIB3", name: "CMASK_PIPE_ALIGNED", addr: 0x28EE0, count: 8, stride: 0x4, lo: 26, hi: 26, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1063", reg: "CB_COLORn_ATTRIB3", name: "RESOURCE_LEVEL", addr: 0x28EE0, count: 8, stride: 0x4, lo: 27, hi: 29, disp: Disp::Inert(Why::ResourceLevel) },
    Field { id: "ctx-1065", reg: "CB_COLORn_ATTRIB3", name: "VRS_RATE_HINT_ENABLE", addr: 0x28EE0, count: 8, stride: 0x4, lo: 31, hi: 31, disp: Disp::Refused(refusal::VRS_UNSUPPORTED) },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    /// RG16F colour 0 at 0x10d0980000, 3840x2160, mode 27, with the draw writing slot 0.
    fn color0(r: &mut Regs) {
        set(r, 0x28808, 0x00CC0010);
        set(r, 0x28238, 0xF);
        set(r, 0x2823C, 0xF);
        set(r, 0x28714, 0x4);
        set(r, 0x28C60, (0x10d0980000u64 >> 8) as u32);
        set(r, 0x28E40, (0x10d0980000u64 >> 40) as u32);
        set(r, 0x28C70, (5 << 2) | (7 << 8));
        set(r, 0x28EC0, ((3840 - 1) << 14) | (2160 - 1));
        set(r, 0x28EE0, 27 << 14);
    }

    fn sel(r: &Regs) -> ColorSelect {
        ColorSelect::of(r, 1)
    }

    #[test]
    fn a_written_colour_slot_decodes() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        color0(&mut r);
        let (t, _) = decode(&r, sel(&r)).unwrap();
        let c = t.colors[0].unwrap();
        assert_eq!((c.base, c.width, c.height, c.sw_mode), (0x10d0980000, 3840, 2160, 27));
        assert_eq!(c.format, vk::Format::R16G16_SFLOAT);
        assert!(t.colors[1..].iter().all(Option::is_none));
        assert_eq!((t.color_count(), t.area(), t.depth), (1, Some((3840, 2160)), None));
        assert_eq!(t.first_base(), Some(0x10d0980000));
    }

    /// The game's screen scissor, 0 to `w` by `h`.
    fn screen_scissor(r: &mut Regs, w: u32, h: u32) {
        set(r, 0x28030, 0);
        set(r, 0x28034, (h << 16) | w);
    }

    /// A draw with no slot written and no plane bound renders with no attachment: no refusal, an area from the scissors.
    fn attachless(r: &Regs, sel: ColorSelect) -> Targets {
        let (t, _) = decode(r, sel).unwrap();
        assert_eq!((t.color_count(), t.depth, t.first_base()), (0, None, None));
        t
    }

    #[test]
    fn the_old_cores_slot_rule_holds() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        color0(&mut r);
        screen_scissor(&mut r, 3840, 2160);
        // The pixel stage exports no MRT 0: no slot, so no attachment.
        assert_eq!(attachless(&r, ColorSelect::of(&r, 0)).area(), Some((3840, 2160)));
        // SPI_SHADER_COL_FORMAT of slot 0 is zero: no slot.
        set(&mut r, 0x28714, 0);
        assert_eq!(attachless(&r, sel(&r)).attachless, Some((3840, 2160)));
        set(&mut r, 0x28714, 4);
        // The target mask names no channel: no slot.
        set(&mut r, 0x28238, 0);
        attachless(&r, sel(&r));
        set(&mut r, 0x28238, 0xF);
        // Colour disabled by CB_COLOR_CONTROL.MODE 0.
        set(&mut r, 0x28808, 0x00CC0000);
        attachless(&r, sel(&r));
        // A metadata mode is refused by name.
        set(&mut r, 0x28808, 0x00CC0030);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::CB_MODE_UNSUPPORTED));
        // CB_NORMAL with a written slot has its attachment and no attachless area.
        set(&mut r, 0x28808, 0x00CC0010);
        let (t, _) = decode(&r, sel(&r)).unwrap();
        assert_eq!((t.color_count(), t.attachless), (1, None));
    }

    #[test]
    fn a_draw_with_no_attachment_takes_its_area_from_the_scissors() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        // The title's two draws: DB_DEPTH_CONTROL 0x007007f3 (stencil and Z enabled, every compare ALWAYS), no plane bound, 3840x2160.
        set(&mut r, 0x28800, 0x007007f3);
        screen_scissor(&mut r, 3840, 2160);
        let (t, f) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert_eq!((t.colors, t.depth, t.attachless, t.area()), ([None; MAX_COLOR], None, Some((3840, 2160)), Some((3840, 2160))));
        assert!(!(f.has_z || f.has_s || f.z_test || f.s_test));
        // The bottom-right of the intersection of the enabled scissors: a narrower window scissor, then generic, then viewport 0 (only
        // with PA_SC_MODE_CNTL_0 bit 1).
        set(&mut r, 0x28204, 0);
        set(&mut r, 0x28208, (1000 << 16) | 2000);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.area(), Some((2000, 1000)));
        set(&mut r, 0x28240, (10 << 16) | 10);
        set(&mut r, 0x28244, (900 << 16) | 1500);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.area(), Some((1500, 900)));
        set(&mut r, 0x28250, 0);
        set(&mut r, 0x28254, (500 << 16) | 600);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.area(), Some((1500, 900)), "viewport 0 scissor counts only with its enable");
        set(&mut r, 0x28A48, 2);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.area(), Some((600, 500)));
        // Nothing programmed: the starting bound, the 16-bit field maximum (the device limit refuses it by name where it is over).
        let r = Regs::new();
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.attachless, Some((65535, 65535)));
        // Two scissors that do not meet: the corner is the smaller one's and the draw's own scissor is empty (it records nothing).
        let mut r = Regs::new();
        set(&mut r, 0x28204, 0);
        set(&mut r, 0x28208, (1 << 16) | 1);
        set(&mut r, 0x28240, 0x0003_0003);
        set(&mut r, 0x28244, 0x0005_0005);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.attachless, Some((1, 1)));
    }

    #[test]
    fn a_draw_with_no_attachment_and_db_render_control_effect_bits_is_inert_unless_a_plane_is_bound() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        screen_scissor(&mut r, 3840, 2160);
        // Bits 4 to 6 only (the title's resummarize word 0x10 among them) leave it a plain draw.
        for word in [0u32, 0x10, 0x20, 0x40, 0x70] {
            set(&mut r, 0x28000, word);
            assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok(), "DB_RENDER_CONTROL {word:#x}");
        }
        // A clear, a copy, a centroid or sample copy, DECOMPRESS_ENABLE with no plane bound: they act on no surface (`targetstate`).
        for bit in [0x1u32, 0x2, 0x4, 0x8, 0x80, 0x100, 0x1000] {
            set(&mut r, 0x28000, 0x10 | bit);
            assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok(), "DB_RENDER_CONTROL {:#x}", 0x10 | bit);
        }
        // With a plane bound the same words refuse by name (the clears by the attachless row; the plane is not tested or written).
        set(&mut r, 0x28040, 1);
        for bit in [0x1u32, 0x2, 0x4, 0x8, 0x80, 0x100, 0x1000] {
            set(&mut r, 0x28000, 0x10 | bit);
            // A depth clear of the bound depth plane is named for the plane; the others by the attachless row.
            let want = if bit == 1 { refusal::DEPTH_CLEAR_UNSUPPORTED } else { refusal::ATTACHLESS_DB_RENDER_CONTROL };
            assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(want), "DB_RENDER_CONTROL {:#x}", 0x10 | bit);
        }
        // Must change nothing for a draw with an attachment and a plane bound: the word is read as it was.
        let mut r = all_targets();
        set(&mut r, 0x28000, 0x1000);
        assert!(decode(&r, all_sel(&r)).is_ok());
    }

    #[test]
    fn two_draws_with_one_attachless_area_are_one_pass_and_another_area_is_another() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        screen_scissor(&mut r, 3840, 2160);
        let a = decode(&r, ColorSelect::of(&r, 0)).unwrap().0;
        assert_eq!(a, decode(&r, ColorSelect::of(&r, 0)).unwrap().0);
        screen_scissor(&mut r, 1920, 1080);
        assert_ne!(a, decode(&r, ColorSelect::of(&r, 0)).unwrap().0);
        // A draw with an attachment never carries one, so the targets of such draws compare as they did.
        color0(&mut r);
        assert_eq!(decode(&r, sel(&r)).unwrap().0.attachless, None);
    }

    /// Every combination of the planes bound and DB_DEPTH_CONTROL: the tests that can reject (`tests_can_reject_of`).
    #[test]
    fn the_tests_that_can_reject_follow_the_planes_bound() {
        let always = |f: u32| (f << 8) | (f << 20);
        for (has_depth, has_stencil) in [(false, false), (true, false), (false, true), (true, true)] {
            for stencil_en in [0u32, 1] {
                for z_en in [0u32, 2] {
                    for bounds in [0u32, 8] {
                        for zfunc in 0..8u32 {
                            for back in [0u32, 0x80] {
                                for sfunc in [7u32, 3] {
                                    for sfunc_bf in [7u32, 3] {
                                        let dctl = stencil_en | z_en | bounds | (zfunc << 4) | back | (sfunc << 8) | (sfunc_bf << 20);
                                        let got = tests_can_reject_of(dctl, has_depth, has_stencil);
                                        let want = Rejects {
                                            depth: has_depth && z_en != 0 && zfunc != 7,
                                            bounds: has_depth && bounds != 0,
                                            stencil: has_stencil && stencil_en != 0 && !(back != 0 && sfunc == 7 && sfunc_bf == 7),
                                        };
                                        assert_eq!(got, want, "dctl {dctl:#x} depth {has_depth} stencil {has_stencil}");
                                        if !has_depth && !has_stencil {
                                            assert!(!got.any(), "no plane bound: nothing can reject, dctl {dctl:#x}");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Both stencil functions ALWAYS with the back face on: cannot reject. The back face off: not proven.
        assert!(!tests_can_reject_of(1 | 0x80 | always(7), false, true).any());
        assert!(tests_can_reject_of(1 | always(7), false, true).stencil);
        // The title's two draws: every enable bit set, no plane.
        assert!(!tests_can_reject_of(0x007007f3, false, false).any());
        // The same word over bound planes: ZFUNC ALWAYS, bounds off, both stencil functions ALWAYS with the back face on.
        assert!(!tests_can_reject_of(0x007007f3, true, true).any());
        // With the depth bounds bit (bit 3) set it can reject through the bounds, whatever the planes.
        assert_eq!(tests_can_reject_of(0x007007fb, true, true), Rejects { depth: false, bounds: true, stencil: false });
    }

    #[test]
    fn the_tests_that_can_reject_read_the_targets_planes() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (511 << 16) | 1023);
        set(&mut r, 0x28048, (0x1102590000u64 >> 8) as u32);
        set(&mut r, 0x2804C, (0x1102790000u64 >> 8) as u32);
        set(&mut r, 0x28800, 1 | 2 | (3 << 4));
        let (t, _) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert_eq!(tests_can_reject(ctx(&r, 0x28800), &t), Rejects { depth: true, bounds: false, stencil: true });
        // The same register word with no plane bound.
        let (t, _) = decode(&Regs::new(), ColorSelect::of(&Regs::new(), 0)).unwrap();
        assert!(!tests_can_reject(1 | 2 | (3 << 4) | 8, &t).any());
    }

    #[test]
    fn a_plane_only_bounds_tested_stays_bound() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x2801C, (511 << 16) | 1023);
        set(&mut r, 0x28048, (0x1102590000u64 >> 8) as u32);
        // Z_ENABLE clear, ZFUNC ALWAYS, depth bounds on: the plane is bound, tested by the bounds only.
        set(&mut r, 0x28800, 8 | (7 << 4));
        let (t, f) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert!(t.depth.is_some() && !f.z_test && !f.z_write, "{t:?} {f:?}");
        assert_eq!(tests_can_reject(ctx(&r, 0x28800), &t), Rejects { depth: false, bounds: true, stencil: false });
        // Bounds off: the plane is dropped, as before, and the draw has no attachment.
        set(&mut r, 0x28800, 7 << 4);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.depth, None);
    }

    #[test]
    fn interior_holes_keep_their_place_and_aliases_refuse() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        color0(&mut r);
        // Slot 2 on another surface (R32_UINT, number type 4), slot 1 unwritten.
        set(&mut r, 0x28238, 0xF0F);
        set(&mut r, 0x2823C, 0xFFF);
        set(&mut r, 0x28714, 0x404);
        let n = 2u32;
        set(&mut r, 0x28C60 + 0x3C * n, (0x10d9040000u64 >> 8) as u32);
        set(&mut r, 0x28E40 + 4 * n, (0x10d9040000u64 >> 40) as u32);
        set(&mut r, 0x28C70 + 0x3C * n, (4 << 2) | (4 << 8));
        set(&mut r, 0x28EC0 + 4 * n, ((3840 - 1) << 14) | (2160 - 1));
        let (t, _) = decode(&r, ColorSelect::of(&r, 0b101)).unwrap();
        assert!(t.colors[1].is_none() && t.colors[0].is_some() && t.colors[2].is_some());
        assert_eq!(t.color_count(), 3);
        assert_eq!(t.colors[2].unwrap().format, vk::Format::R32_UINT);
        // Slot 2 on slot 0's surface: refused.
        set(&mut r, 0x28C60 + 0x3C * n, (0x10d0980000u64 >> 8) as u32);
        set(&mut r, 0x28E40 + 4 * n, (0x10d0980000u64 >> 40) as u32);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0b101)), Err(refusal::COLOR_SLOTS_ALIAS));
    }

    /// Slots 0 and 1 on one R16G16B16A16 surface (`color0`), slot 1 with the view register `view1`.
    fn two_slots_one_base(view1: u32) -> Regs {
        let mut r = Regs::new();
        color0(&mut r);
        set(&mut r, 0x28238, 0xFF);
        set(&mut r, 0x2823C, 0xFF);
        set(&mut r, 0x28714, 0x44);
        let n = 1u32;
        set(&mut r, 0x28C60 + 0x3C * n, (0x10d0980000u64 >> 8) as u32);
        set(&mut r, 0x28E40 + 4 * n, (0x10d0980000u64 >> 40) as u32);
        set(&mut r, 0x28C70 + 0x3C * n, (5 << 2) | (7 << 8));
        set(&mut r, 0x28EC0 + 4 * n, ((3840 - 1) << 14) | (2160 - 1));
        set(&mut r, 0x28EE0 + 4 * n, 27 << 14);
        set(&mut r, 0x28C6C + 0x3C * n, view1);
        r
    }

    #[test]
    fn slots_on_one_base_with_disjoint_slices_are_layers_of_one_array() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // The game's G-buffer: slot n views slice n (SLICE_START n, SLICE_MAX n).
        let r = two_slots_one_base((1 << 13) | 1);
        let (t, _) = decode(&r, ColorSelect::of(&r, 0b11)).unwrap();
        let (a, b) = (t.colors[0].unwrap(), t.colors[1].unwrap());
        assert_eq!((a.base, a.slices, b.base, b.slices), (0x10d0980000, (0, 0), 0x10d0980000, (1, 1)));
        // The slice range is part of the pass identity.
        let r2 = two_slots_one_base((2 << 13) | 2);
        let (t2, _) = decode(&r2, ColorSelect::of(&r2, 0b11)).unwrap();
        assert_ne!(t, t2);
    }

    #[test]
    fn slots_on_one_base_with_overlapping_slices_or_another_layout_still_refuse() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // Slot 1 views slices 0 to 1, slot 0 slice 0: slice 0 is in both attachments.
        let r = two_slots_one_base(1 << 13);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0b11)), Err(refusal::COLOR_SLOTS_ALIAS));
        // Disjoint slices but another swizzle mode: not the same array.
        let mut r = two_slots_one_base((1 << 13) | 1);
        set(&mut r, 0x28EE0 + 4, 26 << 14);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0b11)), Err(refusal::COLOR_SLOTS_ALIAS));
    }

    #[test]
    fn an_unmapped_colour_format_is_named() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        color0(&mut r);
        // 16_16_16_16 with number type 2 (uscaled) is not admitted.
        set(&mut r, 0x28C70, (12 << 2) | (2 << 8));
        assert_eq!(decode(&r, sel(&r)), Err(refusal::COLOR_FORMAT_UNMAPPED));
    }

    #[test]
    fn depth_only_pass() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        // D32 + stencil 8 at 0x1102590000, 1024x512, depth test + write, no colour.
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (511 << 16) | 1023);
        set(&mut r, 0x28048, (0x1102590000u64 >> 8) as u32);
        set(&mut r, 0x28050, (0x1102590000u64 >> 8) as u32);
        set(&mut r, 0x28068, (0x1102590000u64 >> 40) as u32);
        set(&mut r, 0x2804C, (0x1102790000u64 >> 8) as u32);
        set(&mut r, 0x28054, (0x1102790000u64 >> 8) as u32);
        set(&mut r, 0x2806C, (0x1102790000u64 >> 40) as u32);
        set(&mut r, 0x28800, 2 | 4 | (1 << 4));
        let (t, facts) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        let d = t.depth.unwrap();
        assert_eq!((d.base, d.stencil_base, d.width, d.height), (0x1102590000, 0x1102790000, 1024, 512));
        assert_eq!(d.format, vk::Format::D32_SFLOAT_S8_UINT);
        assert!(d.has_depth && d.has_stencil && facts.z_test && facts.z_write && !facts.s_test);
        assert_eq!((t.color_count(), t.area()), (0, Some((1024, 512))));
        // Neither tested nor written: no depth attachment, so no attachment at all (an attachless pass).
        set(&mut r, 0x28800, 0);
        set(&mut r, 0x28034, (512 << 16) | 1024);
        let (t, _) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert_eq!((t.depth, t.area()), (None, Some((1024, 512))));
        // Z_24 is not admitted.
        set(&mut r, 0x28040, 2);
        set(&mut r, 0x28044, 0);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::DEPTH_FORMAT_UNMAPPED));
    }

    #[test]
    fn a_plane_the_depth_view_makes_read_only_is_not_written() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (511 << 16) | 1023);
        set(&mut r, 0x28048, (0x1102590000u64 >> 8) as u32);
        set(&mut r, 0x28050, (0x1102590000u64 >> 8) as u32);
        set(&mut r, 0x2804C, (0x1102790000u64 >> 8) as u32);
        set(&mut r, 0x28054, (0x1102790000u64 >> 8) as u32);
        // Depth test and write, stencil enabled with a REPLACE operation (ZPASS) and a write mask: both planes are written.
        set(&mut r, 0x28800, 2 | 4 | 1);
        set(&mut r, 0x2842C, 3 << 4);
        set(&mut r, 0x28430, 0xFF << 16);
        let f = decode(&r, ColorSelect::of(&r, 0)).unwrap().1;
        assert!(f.z_write && f.s_write);
        // Z_READ_ONLY (DB_DEPTH_VIEW bit 24): the depth plane is tested, not written; the stencil plane still is.
        set(&mut r, 0x28008, 1 << 24);
        let f = decode(&r, ColorSelect::of(&r, 0)).unwrap().1;
        assert!(f.z_test && !f.z_write && f.s_write);
        // STENCIL_READ_ONLY (bit 25): the stencil plane is tested, every operation reads KEEP, depth is written.
        set(&mut r, 0x28008, 1 << 25);
        let f = decode(&r, ColorSelect::of(&r, 0)).unwrap().1;
        assert!(f.z_write && f.s_test && !f.s_write);
        assert_eq!(stencil_control(&r), 0);
        set(&mut r, 0x28008, 0);
        assert_eq!(stencil_control(&r), 3 << 4);
    }

    /// The registers of a draw of the 1-1 frame that samples a stencil plane while it writes it (`texture_is_target:depth_written`): the
    /// back face has its own operations (BACKFACE_ENABLE), every operation ZERO, with write mask 0x80; the front face keeps. The
    /// back faces are not culled (CULL_FRONT only), the colour write mask is empty, depth is tested and not written. The registers
    /// say the stencil plane is written (no read-only view): the named refusal stands, it is a feedback loop the game asks for.
    #[test]
    fn a_back_face_stencil_zero_with_a_write_mask_is_a_stencil_write() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        set(&mut r, 0x28040, 0xA000_0183);
        set(&mut r, 0x28044, 0x2000_0181);
        set(&mut r, 0x2801C, (2159 << 16) | 3839);
        set(&mut r, 0x28048, 0x10c7_8800);
        set(&mut r, 0x28050, 0x10c7_8800);
        set(&mut r, 0x2804C, 0x10c9_8600);
        set(&mut r, 0x28054, 0x10c9_8600);
        set(&mut r, 0x28800, 0x0060_07B3);
        set(&mut r, 0x2842C, 0x0011_1000);
        set(&mut r, 0x28430, 0x0180_C343);
        set(&mut r, 0x28434, 0x0180_C343);
        let f = decode(&r, ColorSelect::of(&r, 0)).unwrap().1;
        assert!(f.s_test && f.s_write && f.z_test && !f.z_write);
        // The front face's operations are all KEEP, the back face's are ZERO.
        assert_eq!(stencil_control(&r) & 0xFFF, 0);
        assert_eq!(stencil_control(&r) >> 12, 0x111);
        // A read-only stencil view is the only register that makes it a read.
        set(&mut r, 0x28008, 1 << 25);
        assert!(!decode(&r, ColorSelect::of(&r, 0)).unwrap().1.s_write);
    }

    #[test]
    fn depth_clears_and_stencil_exports_and_msaa_refuse_by_name() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        color0(&mut r);
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28800, 2);
        set(&mut r, 0x2801C, (2159 << 16) | 3839);
        set(&mut r, 0x28000, 1);
        assert_eq!(decode(&r, sel(&r)), Err(refusal::DEPTH_CLEAR_UNSUPPORTED));
        set(&mut r, 0x28000, 0);
        assert!(decode(&r, sel(&r)).unwrap().0.depth.is_some());
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x28800, 1);
        // The test value export alone, the stencil test reading it (NEVER on both faces): `FragStencilRefEXT` where the device offers the
        // extension, refused by name where it does not.
        set(&mut r, 0x2880C, 2);
        assert_eq!(decode_with(&r, sel(&r), &modes_offering(false)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
        // Op value export, front face EQUAL: no source for its channel, refused on every device.
        set(&mut r, 0x2880C, 4);
        set(&mut r, 0x28800, 1 | (2 << 8));
        for offered in [true, false] {
            assert_eq!(decode_with(&r, sel(&r), &modes_offering(offered)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        }
        // Both faces ALWAYS and every operation KEEP: the exported values are never read, the draw is not refused.
        set(&mut r, 0x2880C, 6);
        set(&mut r, 0x28800, 1 | (1 << 7) | (7 << 8) | (7 << 20));
        for offered in [true, false] {
            assert!(decode_with(&r, sel(&r), &modes_offering(offered)).is_ok());
        }
        // The same with one operation REPLACE_TEST: read again (both bits: the op value export is refused).
        set(&mut r, 0x2842C, 3 << 4);
        assert_eq!(decode_with(&r, sel(&r), &modes_offering(true)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        // The test value alone with the write mask clear: REPLACE writes no bit, the draw runs; with a write mask it is the named refusal.
        set(&mut r, 0x2880C, 2);
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
        set(&mut r, 0x28430, 0xFF << 16);
        assert_eq!(decode_with(&r, sel(&r), &modes_offering(true)), Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL));
        set(&mut r, 0x28430, 0);
        set(&mut r, 0x2880C, 6);
        set(&mut r, 0x2842C, 0);
        // Back face off: the back face's function field is not the front's, so the proof does not hold.
        set(&mut r, 0x28800, 1 | (7 << 8) | (7 << 20));
        assert_eq!(decode_with(&r, sel(&r), &modes_offering(true)), Err(refusal::STENCIL_EXPORT_UNSUPPORTED));
        set(&mut r, 0x2880C, 0);
        set(&mut r, 0x28800, 1);
        // A rasterizer of 4 samples over a one-sample slot: Vulkan's rule that every attachment has the rasterization count.
        set(&mut r, 0x28BE0, 2);
        assert_eq!(decode(&r, sel(&r)), Err(crate::gpu::native_frame::msaa::refusal::TARGET_SAMPLES_DIFFER));
        // 16 samples over one-sample slots: the rule every attachment has (a draw with attachments is at most 8 samples, `msaa::decide`); the values the
        // register database does not name: no layout and no image.
        set(&mut r, 0x28BE0, 4);
        assert_eq!(decode(&r, sel(&r)), Err(crate::gpu::native_frame::msaa::refusal::TARGET_SAMPLES_DIFFER));
        for l in 5..8 {
            set(&mut r, 0x28BE0, l);
            assert_eq!(decode(&r, sel(&r)), Err(refusal::MSAA_UNSUPPORTED), "{l}");
        }
    }

    /// The modes of a made-up device report that does or does not offer VK_EXT_shader_stencil_export (the rest as the report gives it).
    fn modes_offering(stencil_export: bool) -> Modes {
        use crate::gpu::offer::{Offer, Report};
        let mut report = Report::everything();
        if !stencil_export {
            report.extensions.remove("VK_EXT_shader_stencil_export");
        }
        crate::gpu::offer_modes::modes(&Offer::from_report(report), &crate::gpu::spirv_code::FloatFacts::NONE)
    }

    /// The registers of a draw with a depth and stencil plane: DB_SHADER_CONTROL, DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_DEPTH_VIEW,
    /// DB_STENCILREFMASK and _BF.
    fn stencil_draw(dsc: u32, dctl: u32, sctl: u32, view: u32, refm: u32, refm_bf: u32) -> Regs {
        let mut r = Regs::new();
        color0(&mut r);
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (2159 << 16) | 3839);
        set(&mut r, 0x2880C, dsc);
        set(&mut r, 0x28800, dctl);
        set(&mut r, 0x2842C, sctl);
        set(&mut r, 0x28008, view);
        set(&mut r, 0x28430, refm);
        set(&mut r, 0x28434, refm_bf);
        r
    }

    /// The draw that consumes the exported stencil reference, in every state with no operation that stores a reference: every value of the
    /// two export bits (and the bits around them) against every stencil state (no plane, test off, a compare that reads the reference,
    /// ALWAYS with every operation KEEP, a read-only stencil view, with an operation REPLACE on a clear write mask). The op value export and
    /// a device without the extension are refused by name (`stencil_export_unsupported`); the test value export alone on a device that
    /// offers it runs; a draw whose program exports no stencil value is never refused for it, whatever the state and the device.
    #[test]
    fn a_draw_that_consumes_the_exported_reference_refuses_by_name_or_runs_by_the_device_and_the_bits() {
        const ENABLE: u32 = 1;
        const ALWAYS: u32 = ENABLE | 1 << 7 | 7 << 8 | 7 << 20;
        const EQUAL: u32 = ENABLE | 1 << 7 | 2 << 8 | 7 << 20;
        const REPLACE_TEST: u32 = 3 << 4;
        // (DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_DEPTH_VIEW, plane, whether the reference is read)
        let states = [
            (0, 0, 0, true, false),
            (2 | 4, 0x321, 0, true, false),
            (ENABLE, 0, 0, true, true),
            (EQUAL, 0, 0, true, true),
            (ALWAYS, 0, 0, true, false),
            (ALWAYS, REPLACE_TEST, 0, true, true),
            (ALWAYS, REPLACE_TEST << 12, 0, true, true),
            (ENABLE | 7 << 8 | 7 << 20, 0, 0, true, true),
            (ALWAYS, REPLACE_TEST, 1 << 25, true, false),
            (EQUAL, REPLACE_TEST, 1 << 25, true, true),
        ];
        let (offered, withheld) = (modes_offering(true), modes_offering(false));
        for dsc in [0u32, 1, 2, 4, 6, 3, 7, 1 << 6, 1 << 12, 2 | 1 << 12, 6 | 1 << 6 | 1 << 7, 0x10, 0x52, 0x810] {
            let exports = dsc & 6 != 0;
            for (dctl, sctl, view, plane, reads) in states {
                let mut r = stencil_draw(dsc, dctl, sctl, view, 0, 0);
                set(&mut r, 0x28044, u32::from(plane));
                let enabled = dctl & ENABLE != 0;
                for (name, modes) in [("offered", &offered), ("withheld", &withheld)] {
                    let out = decode_with(&r, sel(&r), modes).map(|_| ());
                    let refused = exports && enabled && reads && (dsc & 4 != 0 || name == "withheld");
                    assert_eq!(out, if refused { Err(refusal::STENCIL_EXPORT_UNSUPPORTED) } else { Ok(()) }, "{name} dsc {dsc:#x} dctl {dctl:#x} sctl {sctl:#x} view {view:#x}");
                }
            }
        }
    }

    /// The test value export alone on a device that offers the extension: the draw runs unless an operation that can run stores the
    /// reference. Every selector of every operation (the 16 values of the field), in each of the three events, on the front face and on the
    /// back face (own, and the front's copied), under every compare function (which events can run), a depth test that can and cannot
    /// fail, three write masks and three op values: the refusal is exactly a Vulkan REPLACE (by the draw's own stencil decision,
    /// `drawstate::stencil`) that runs under a nonzero write mask; a program that exports nothing runs in every one of them.
    #[test]
    fn the_test_value_export_alone_runs_unless_an_operation_stores_the_reference() {
        use super::super::drawstate as ds;
        const ENABLE: u32 = 1;
        let offered = modes_offering(true);
        let mut refused_count = 0u32;
        let mut ran_count = 0u32;
        for back_on in [false, true] {
            for func in 0..8u32 {
                // The depth test: off, on with ALWAYS (cannot fail), on with LESS (can fail).
                for zmode in 0..3u32 {
                    for sel_v in 0..16u32 {
                        for slot in 0..3u32 {
                            for write in [0u32, 0x0F, 0xFF] {
                                for opv in [0u32, 0x0F, 0xFF] {
                                    let ops = sel_v << (4 * slot);
                                    // The face under test is the front (back off: the back is its copy) or the back (the front all KEEP).
                                    let faces: &[(u32, u32)] = if back_on { &[(ops, 0), (0, ops << 12)] } else { &[(ops, 0)] };
                                    for &(front_ops, back_ops) in faces {
                                        let sctl = front_ops | back_ops;
                                        let (dctl, refm, refm_bf) = {
                                            // front function `func`, back function `func` too, so both faces can run the same events
                                            let z = [0, 2 | (7 << 4), 2 | (1 << 4)][zmode as usize];
                                            let base = ENABLE | z | (func << 8) | if back_on { (1 << 7) | (func << 20) } else { 0 };
                                            (base, (write << 16) | (opv << 24), (write << 16) | (opv << 24))
                                        };
                                        let r = stencil_draw(2, dctl, sctl, 0, refm, refm_bf);
                                        let got = decode_with(&r, sel(&r), &offered).map(|_| ());
                                        let silent = stencil_draw(0, dctl, sctl, 0, refm, refm_bf);
                                        assert!(decode_with(&silent, sel(&silent), &offered).is_ok(), "no export: sel {sel_v}");
                                        // Oracle: the draw's own mapping, and the events that can run.
                                        let bounds = false;
                                        let stencil_dctl = (dctl & !(1 << 3)) | (u32::from(bounds) << 3);
                                        let z_test = zmode > 0;
                                        let words = ds::stencil(stencil_dctl, sctl, refm, refm_bf, true, z_test);
                                        let depth_can_fail = zmode == 2;
                                        let reach = [func != 7, func != 0, func != 0 && depth_can_fail];
                                        let consumed = crate::gpu::native_pass::direct::part::stencil_consumed(dctl, sctl);
                                        let stores = |face: &crate::gpu::native_pass::direct::part::StencilWords| {
                                            let (f, p, zf, _) = face.ops;
                                            face.write_mask != 0 && [f, p, zf].iter().zip(reach).any(|(&o, on)| on && o == vk::StencilOp::REPLACE)
                                        };
                                        match (&words, consumed) {
                                            (_, false) => assert_eq!(got, Ok(()), "not consumed: sel {sel_v}"),
                                            (Ok(w), true) => {
                                                let expect = w.iter().any(stores);
                                                assert_eq!(got, if expect { Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL) } else { Ok(()) },
                                                    "sel {sel_v} slot {slot} func {func} z {zmode} back {back_on} write {write:#x} opv {opv:#x} face ops {front_ops:#x}/{back_ops:#x}");
                                                if expect { refused_count += 1 } else { ran_count += 1 }
                                            }
                                            // The draw's own stencil decision refuses this state by its name; the export decision may name it first.
                                            (Err(_), true) => {
                                                assert!(got == Ok(()) || got == Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL), "{got:?}");
                                                // The selectors that are REPLACE on their own (ONES, REPLACE_TEST, REPLACE_OP) are named whenever they can run.
                                                let any_replace = [front_ops, if back_on { back_ops >> 12 } else { front_ops }].iter().any(|o| (2..=4).contains(&((o >> (4 * slot)) & 0xF)));
                                                if any_replace && reach[slot as usize] && write != 0 {
                                                    assert_eq!(got, Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL), "sel {sel_v}");
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Both outcomes were exercised (the loops reach REPLACE under a mask and KEEP, INCR, INVERT and the rest).
        assert!(refused_count > 100 && ran_count > 100, "{refused_count} {ran_count}");
    }


    #[test]
    fn equal_targets_are_one_pass_group() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        color0(&mut r);
        let a = decode(&r, sel(&r)).unwrap().0;
        // A different blend or write mask is state, not identity.
        set(&mut r, 0x28238, 0x7);
        let b = decode(&r, sel(&r)).unwrap().0;
        assert_eq!(a, b);
        set(&mut r, 0x28C60, (0x10bf900000u64 >> 8) as u32);
        assert_ne!(a, decode(&r, sel(&r)).unwrap().0);
    }

    #[test]
    fn attachments_load_and_store_in_the_layout_given() {
        let v = vk::ImageView::null();
        let a = attachment(Some(v), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!((a.load_op, a.store_op, a.image_layout), (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL));
        assert_eq!(attachment(None, vk::ImageLayout::GENERAL).image_view, vk::ImageView::null());
    }

    // ---- coverage round R6: the field table and its gates ----

    /// One colour slot `n` written: its own surface base, 256x128, RG16F (mode 27), the draw's masks and export format naming it.
    fn color_n(r: &mut Regs, n: u32) {
        set(r, 0x28808, 0x00CC0010);
        let (m, f) = (ctx(r, 0x28238) | (0xF << (4 * n)), ctx(r, 0x28714) | (4 << (4 * n)));
        set(r, 0x28238, m);
        set(r, 0x2823C, m);
        set(r, 0x28714, f);
        let base = 0x10d0_0000_0000u64 + 0x100_0000 * n as u64;
        set(r, 0x28C60 + 0x3C * n, (base >> 8) as u32);
        set(r, 0x28E40 + 4 * n, (base >> 40) as u32);
        set(r, 0x28C70 + 0x3C * n, (5 << 2) | (7 << 8));
        set(r, 0x28EC0 + 4 * n, (255 << 14) | 127);
        set(r, 0x28EE0 + 4 * n, 27 << 14);
    }

    /// The base state of the field tests: all eight colour slots written, a D32 plane with an S8 plane tested and written (depth
    /// LESS, stencil REPLACE with a write mask), read and write bases equal, no clear. It decodes.
    fn all_targets() -> Regs {
        let mut r = Regs::new();
        for n in 0..8 {
            color_n(&mut r, n);
        }
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (127 << 16) | 255);
        for (read, write, hi_read, hi_write, base) in [(0x28048, 0x28050, 0x28068, 0x28070, 0x1102_5900u32), (0x2804C, 0x28054, 0x2806C, 0x28074, 0x1102_7900)] {
            set(&mut r, read, base);
            set(&mut r, write, base);
            set(&mut r, hi_read, 0);
            set(&mut r, hi_write, 0);
        }
        set(&mut r, 0x28800, 1 | 2 | 4 | (1 << 4));
        set(&mut r, 0x2842C, 3 << 4);
        set(&mut r, 0x28430, 0xFF << 16);
        r
    }

    /// `bits` set in the register at `a`, the rest kept.
    fn or_bits(r: &mut Regs, a: u32, bits: u32) {
        let w = ctx(r, a) | bits;
        set(r, a, w);
    }

    fn all_sel(r: &Regs) -> ColorSelect {
        ColorSelect::of(r, 0xFF)
    }

    /// The field value `v` written into bits `lo..=hi` of the register of instance `k`.
    fn put_field(r: &mut Regs, f: &Field, k: u32, v: u32) {
        let a = f.addr + k * f.stride;
        let mask = if f.hi - f.lo == 31 { u32::MAX } else { ((1u32 << (f.hi - f.lo + 1)) - 1) << f.lo };
        let w = (ctx(r, a) & !mask) | ((v << f.lo) & mask);
        set(r, a, w);
    }

    #[test]
    fn the_field_table_is_one_row_per_id_and_every_field_fits_its_register() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut seen = std::collections::HashSet::new();
        for f in FIELDS {
            assert!(seen.insert(f.id), "{} twice", f.id);
            assert!(f.lo <= f.hi && f.hi < 32 && f.addr >= 0x28000 && f.addr % 4 == 0 && f.count >= 1, "{}", f.id);
            assert!(f.count == 1 || f.stride >= 4, "{}", f.id);
        }
        assert_eq!(FIELDS.len(), 293);
        let count = |pred: fn(&Disp) -> bool| FIELDS.iter().filter(|f| pred(&f.disp)).count();
        assert_eq!(
            (count(|d| matches!(d, Disp::Applied(_))), count(|d| matches!(d, Disp::Refused(_))), count(|d| matches!(d, Disp::Inert(_)))),
            (15, 89, 189)
        );
        // Every row has a Mesa name and a stated reason; an inert group has a reason and a source, an owner question has its text.
        for f in FIELDS {
            assert!(!f.name.is_empty() && f.name != "?", "{} has no name", f.id);
            assert!(f.why().len() > 40, "{}", f.id);
            match f.disp {
                Disp::Inert(w) => assert!(w.reason().len() > 20 && w.source().contains("Mesa") || w.source().contains("RDNA2"), "{}", f.id),
                _ => {}
            }
        }
        assert!(decode(&all_targets(), all_sel(&all_targets())).is_ok());
    }

    /// Every row that names a refusal: with the field set to its smallest value outside what the decode applies, on every instance
    /// of the register the draw writes, the decode refuses by that name. The rows whose trigger is not one field value (a format
    /// pair, a stencil export that needs a consumed stencil test) are checked by name in the tests after this one.
    #[test]
    fn every_refused_field_refuses_by_its_name_on_every_written_instance() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let special = ["ctx-0011", "ctx-0094", "ctx-0494", "ctx-0497", "ctx-0498", "ctx-1003", "ctx-1005", "ctx-1006"];
        let mut exercised = 0;
        for f in FIELDS {
            let Disp::Refused(name) = f.disp else { continue };
            if special.contains(&f.id) {
                continue;
            }
            // The smallest value outside what is applied: 1, except where the field is a width of a count (SLICE_MAX 2048 and up, a
            // RESOURCE_TYPE of 3, whose 0..2 the image rule reads).
            let v = match f.id {
                "ctx-1000" => 1 << 11,
                "ctx-1061" => 3,
                // BLEND_OPT_*: 1 is FORCE_OPT_DISABLE, the plain path; CONSERVATIVE_Z_EXPORT 1 and 2 are promises, 3 is reserved.
                "ctx-1014" | "ctx-1015" => 2,
                "ctx-0507" => 3,
                _ => 1,
            };
            for k in 0..f.count {
                let mut r = all_targets();
                // The rows that act only beside another bit: lossy DCC with DCC_ENABLE, the disable bit
                // with the alpha to mask enable, the SRESULTS enables with a plane bound (all_targets has one).
                match f.id {
                    "ctx-1036" | "ctx-1037" => or_bits(&mut r, 0x28C70 + 0x3C * k, (1 << 28)),
                    "ctx-0505" => set(&mut r, 0x28B70, 1),
                    _ => {}
                }
                put_field(&mut r, f, k, v);
                let got = decode(&r, all_sel(&r)).err();
                // A clear of a bound plane is named for the plane (`depth_clear_unsupported`); the rest by the row's own name.
                assert_eq!(got, Some(name), "{} instance {} value {}", f.id, k, v);
                exercised += 1;
            }
        }
        // 45 rows by one value each, the instanced ones on all eight slots.
        assert!(exercised >= 190, "{exercised}");
    }

    #[test]
    fn the_rows_with_a_format_pair_or_a_consumed_stencil_refuse_by_name() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // ctx-0011 DECOMPRESS_ENABLE: refused with no attachment and a plane bound (`ATTACHLESS_DB_RENDER_CONTROL`), read as it was with an
        // attachment, and inert with no plane bound (`targetstate`).
        let mut r = all_targets();
        set(&mut r, 0x28000, 1 << 12);
        assert!(decode(&r, all_sel(&r)).is_ok());
        let mut r = Regs::new();
        set(&mut r, 0x28034, (64 << 16) | 64);
        set(&mut r, 0x28000, 1 << 12);
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        set(&mut r, 0x28040, 1);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::ATTACHLESS_DB_RENDER_CONTROL));
        // ctx-0094 DB_Z_INFO.FORMAT Z_24 (2): not admitted. Z_INVALID (0) with no stencil: no depth plane. Z_16 and Z_32_FLOAT: admitted.
        let mut r = all_targets();
        for (z, ok) in [(0u32, true), (1, true), (2, false), (3, true)] {
            set(&mut r, 0x28040, z);
            set(&mut r, 0x28044, if z == 1 { 0 } else { 1 });
            let d = decode(&r, all_sel(&r));
            assert_eq!(d.is_ok(), ok, "format {z}");
            if !ok {
                assert_eq!(d, Err(refusal::DEPTH_FORMAT_UNMAPPED));
            }
        }
        // ctx-0494 CB_COLOR_CONTROL.MODE 2..7 refuse; 0 and 1 are the two applied modes.
        let mut r = all_targets();
        for mode in 0..8u32 {
            set(&mut r, 0x28808, 0x00CC0000 | (mode << 4));
            assert_eq!(decode(&r, all_sel(&r)).is_ok(), mode < 2, "mode {mode}");
            if mode > 1 {
                assert_eq!(decode(&r, all_sel(&r)), Err(refusal::CB_MODE_UNSUPPORTED));
            }
        }
        // ctx-0497 and ctx-0498: the exported stencil test or op value with a consumed stencil test.
        for bit in [1u32, 2] {
            let mut r = all_targets();
            set(&mut r, 0x2880C, 1 << bit);
            // Bit 1 (the test value) alone is `FragStencilRefEXT` where the device offers VK_EXT_shader_stencil_export and no operation that
            // can run stores the reference (`stencil_export::decide`: here the compare is NEVER, so only the STENCILFAIL operation, KEEP,
            // runs); refused on a device that does not offer it. Bit 2 (the op value) is refused on every device.
            for offered in [true, false] {
                let got = decode_with(&r, all_sel(&r), &modes_offering(offered)).map(|_| ());
                assert_eq!(got, if bit == 1 && offered { Ok(()) } else { Err(refusal::STENCIL_EXPORT_UNSUPPORTED) }, "bit {bit} offered {offered}");
            }
            // Not consumed (both faces ALWAYS, every operation KEEP): admitted.
            set(&mut r, 0x2842C, 0);
            set(&mut r, 0x28800, 1 | 2 | 4 | (1 << 4) | (7 << 8) | (7 << 20) | (1 << 7));
            assert!(decode(&r, all_sel(&r)).is_ok(), "bit {bit} not consumed");
        }
        // ctx-1003, 1005, 1006: the colour format, number type and swap triple is the native table's. Format 31 is no format;
        // 16_16_16_16 with USCALED (2) and 16_16 with swap 2 (STD_REV) are not admitted; RG16F (5, 7, 0) is; SWAP_ALT (1) is admitted for 8_8_8_8 UNORM only of these two.
        for (info, ok) in [((5 << 2) | (7 << 8), true), (31 << 2, false), ((12 << 2) | (2 << 8), false), ((5 << 2) | (7 << 8) | (2 << 11), false), ((10 << 2) | (1 << 11), true), ((5 << 2) | (7 << 8) | (1 << 11), false)] {
            let mut r = all_targets();
            set(&mut r, 0x28C70, info);
            let d = decode(&r, all_sel(&r));
            assert_eq!(d.is_ok(), ok, "info {info:#x}");
            if !ok {
                assert_eq!(d, Err(refusal::COLOR_FORMAT_UNMAPPED));
            }
        }
    }

    /// The bits the gates leave alone: every inert field, set to all ones on each instance one field at a
    /// time, changes nothing in the decode (the must-change-nothing test of the round R6b), and so do the admitted values of the rows
    /// that refuse only some values.
    #[test]
    fn an_inert_or_listed_field_changes_nothing_in_the_decode() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        let mut n = 0;
        for f in FIELDS {
            if !matches!(f.disp, Disp::Inert(_)) && !matches!(f.id, "ctx-0499" | "ctx-0504" | "ctx-1009" | "ctx-1012") {
                continue;
            }
            for k in 0..f.count {
                let mut r = all_targets();
                let ones = if f.hi - f.lo == 31 { u32::MAX } else { (1u32 << (f.hi - f.lo + 1)) - 1 };
                put_field(&mut r, f, k, ones);
                assert_eq!(decode(&r, all_sel(&r)), Ok(want), "{} instance {}", f.id, k);
                n += 1;
            }
        }
        assert!(n >= 175, "{n}");
        // The DCC fields beside DCC_ENABLE, every slot: the encoding fields still change nothing; only the lossy precisions refuse.
        let mut with_dcc = all_targets();
        for k in 0..8 {
            or_bits(&mut with_dcc, 0x28C70 + 0x3C * k, (1 << 28));
        }
        let want_dcc = decode(&with_dcc, all_sel(&with_dcc)).unwrap();
        for f in FIELDS.iter().filter(|f| matches!(f.disp, Disp::Inert(Why::DccMetadata)) && f.addr == 0x28C78) {
            for k in 0..f.count {
                let mut r = with_dcc.clone();
                put_field(&mut r, f, k, (1u32 << (f.hi - f.lo + 1)) - 1);
                assert_eq!(decode(&r, all_sel(&r)), Ok(want_dcc), "{} instance {}", f.id, k);
            }
        }
        // The admitted values of the partly refused rows: BLEND_OPT 0 and 1, CONSERVATIVE_Z_EXPORT 0 to 2.
        for (a, lo, v) in [(0x28C70u32, 20u32, 0u32), (0x28C70, 20, 1), (0x28C70, 23, 0), (0x28C70, 23, 1), (0x2880C, 13, 0), (0x2880C, 13, 1), (0x2880C, 13, 2)] {
            let mut r = all_targets();
            or_bits(&mut r, a, (v << lo));
            assert_eq!(decode(&r, all_sel(&r)), Ok(want), "{a:#x} bit {lo} value {v}");
        }
    }

    /// The holes `conversion_holes` names for the draw `r` writing the slots of `sel` (decoded first, as a draw is).
    fn conv(r: &Regs, sel: u32) -> Vec<&'static str> {
        let (t, _) = decode(r, ColorSelect::of(r, sel)).unwrap();
        let mut out = Vec::new();
        conversion_holes(r, &t, &mut out);
        out
    }

    /// A draw writing slot 0 only, with the slot's INFO number type, BLEND_CLAMP, BLEND_BYPASS and ROUND_MODE and its blend enable as given.
    /// Decoded with the float word the table maps, then the word changed: the holes read the register, as the decode of a real draw left it.
    fn conv_slot(ntype: u32, clamp: u32, bypass: u32, round: u32, blend: u32) -> Vec<&'static str> {
        let mut r = Regs::new();
        color_n(&mut r, 0);
        let (t, _) = decode(&r, ColorSelect::of(&r, 1)).unwrap();
        set(&mut r, 0x28C70, (5 << 2) | (ntype << 8) | (clamp << 15) | (bypass << 16) | (round << 18));
        set(&mut r, 0x28780, blend << 30);
        let mut out = Vec::new();
        conversion_holes(&r, &t, &mut out);
        out
    }

    /// Every value of every field the rule reads (NUMBER_TYPE 0 to 7, BLEND_CLAMP, BLEND_BYPASS, ROUND_MODE, blend enable): the AMD driver
    /// rule (PAL `gfx9ColorTargetView.cpp`, Mesa `ac_descriptors.c`) gives no hole, any other value the named hole, and a slot with the blend
    /// off has no clamp hole. NUMBER_TYPE 0 UNORM, 1 SNORM, 6 SRGB are the normalized ones.
    #[test]
    fn the_colour_write_conversion_bits_match_the_amd_driver_rule_or_name_a_hole() {
        let mut checked = 0;
        for ntype in 0..8u32 {
            let norm = matches!(ntype, 0 | 1 | 6);
            for clamp in 0..2 {
                for bypass in 0..2 {
                    for round in 0..2 {
                        for blend in 0..2 {
                            let mut want = Vec::new();
                            // ROUND_MODE: 0 (ROUND_BY_HALF) for the normalized types, 1 (ROUND_TRUNCATE) for the rest.
                            if round != (!norm) as u32 {
                                want.push(refusal::ROUND_MODE_OFF);
                            }
                            // BLEND_CLAMP: set for the normalized types unless BLEND_BYPASS is set; read only with the blend on.
                            if blend == 1 {
                                let rule = (norm && bypass == 0) as u32;
                                if clamp != rule {
                                    want.push(if clamp == 1 { refusal::BLEND_CLAMP_ON_UNCLAMPED } else { refusal::BLEND_CLAMP_OFF });
                                }
                            }
                            assert_eq!(conv_slot(ntype, clamp, bypass, round, blend), want, "ntype {ntype} clamp {clamp} bypass {bypass} round {round} blend {blend}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 128);
        // The named cases: UNORM with the blend on, clamp 1 gives no hole and clamp 0 the count; float with ROUND_MODE 1 gives no hole,
        // UNORM with ROUND_MODE 1 the count.
        assert!(conv_slot(0, 1, 0, 0, 1).is_empty());
        assert_eq!(conv_slot(0, 0, 0, 0, 1), vec![refusal::BLEND_CLAMP_OFF]);
        assert!(conv_slot(7, 0, 0, 1, 1).is_empty());
        assert_eq!(conv_slot(0, 1, 0, 1, 1), vec![refusal::ROUND_MODE_OFF]);
        assert_eq!(conv_slot(7, 1, 0, 1, 1), vec![refusal::BLEND_CLAMP_ON_UNCLAMPED]);
    }

    /// Each written slot is read on its own, once, and a slot the draw does not write is not read; the decode of the draw does not change
    /// with the two bits (the holes are outside it).
    #[test]
    fn the_conversion_holes_count_each_written_slot_and_change_nothing_in_the_decode() {
        let mut r = all_targets();
        // The game's own words: float slots, ROUND_MODE 1 (truncate), blend off: no hole on any slot.
        for n in 0..8 {
            or_bits(&mut r, 0x28C70 + 0x3C * n, 1 << 18);
        }
        assert!(conv(&r, 0xFF).is_empty());
        let want = decode(&r, all_sel(&r)).unwrap();
        // Slots 1 and 4 as float with ROUND_MODE 0 (the rule says 1): one hole each.
        set(&mut r, 0x28C70 + 0x3C, (5 << 2) | (7 << 8));
        set(&mut r, 0x28C70 + 0x3C * 4, (5 << 2) | (7 << 8));
        assert_eq!(conv(&r, 0xFF), vec![refusal::ROUND_MODE_OFF; 2]);
        // A slot the draw does not write is not read: the draw of slots 0 and 2 sees none.
        assert!(conv(&r, 0b101).is_empty());
        // Slot 6 as UNORM with ROUND_MODE 0 (the rule) and the blend on without a clamp (read from the register, as the draw has it after
        // the decode): one clamp hole, after the two round holes in slot order.
        let (t, _) = decode(&r, all_sel(&r)).unwrap();
        set(&mut r, 0x28C70 + 0x3C * 6, 5 << 2);
        set(&mut r, 0x28780 + 4 * 6, 1 << 30);
        let mut out = Vec::new();
        conversion_holes(&r, &t, &mut out);
        assert_eq!(out, vec![refusal::ROUND_MODE_OFF, refusal::ROUND_MODE_OFF, refusal::BLEND_CLAMP_OFF]);
        // The decode of the same draw with either bit flipped on every slot is the decode it was.
        let mut flipped = all_targets();
        for n in 0..8 {
            or_bits(&mut flipped, 0x28C70 + 0x3C * n, (1 << 15) | (1 << 18));
        }
        assert_eq!(decode(&flipped, all_sel(&flipped)), Ok(want));
        // The owner questions of the two rows are gone: both rows are applied.
        for id in ["ctx-1009", "ctx-1012"] {
            assert!(matches!(FIELDS.iter().find(|f| f.id == id).unwrap().disp, Disp::Applied(_)), "{id}");
        }
    }

    /// The rows that refuse only beside another bit, and the slot or plane they look at.
    #[test]
    fn the_r6b_gates_act_beside_their_condition_and_only_on_what_the_draw_uses() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // BLEND_BYPASS (INFO bit 16) with the blend off is the state the slot is in: admitted. With CB_BLENDn_CONTROL.ENABLE it is admitted
        // too: the slot is drawn with blend off (`targetstate`, `draw::state_of`).
        let mut r = all_targets();
        or_bits(&mut r, 0x28C70, (1 << 16));
        assert!(decode(&r, all_sel(&r)).is_ok());
        set(&mut r, 0x28780, 1 << 30);
        assert!(decode(&r, all_sel(&r)).is_ok());
        // ALPHA_TO_MASK_DISABLE (DB_SHADER_CONTROL bit 11) with the alpha to mask enable clear: admitted; with it set: refused.
        let mut r = all_targets();
        set(&mut r, 0x2880C, 1 << 11);
        assert!(decode(&r, all_sel(&r)).is_ok());
        set(&mut r, 0x28B70, 1);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::ALPHA_TO_MASK_DISABLE_WITH_ENABLE));
        // The enable alone is the alpha to coverage rule's.
        set(&mut r, 0x2880C, 0);
        assert!(decode(&r, all_sel(&r)).is_ok());
        // Lossy DCC: the precision words with DCC_ENABLE refuse, without it they are not read; a slot not written is not read.
        let mut r = all_targets();
        set(&mut r, 0x28C78 + 0x3C * 2, 0xF << 14);
        assert!(decode(&r, all_sel(&r)).is_ok());
        or_bits(&mut r, 0x28C70 + 0x3C * 2, (1 << 28));
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_DCC_LOSSY_UNMODELED));
        assert!(decode(&r, ColorSelect::of(&r, 0xFB)).is_ok());
        // SX_BLEND_OPT_EPSILON: slot n's nibble, nothing for another slot's.
        let mut r = all_targets();
        set(&mut r, 0x28758, 0xF << 12);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::SX_BLEND_OPT_UNMODELED));
        assert!(decode(&r, ColorSelect::of(&r, 0xF7)).is_ok());
        // The colour-kill overrides need a colour slot; the shader order bits and EQAA need nothing but a draw.
        let mut r = all_targets();
        set(&mut r, 0x2800C, 1 << 10);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_COLOR_KILL_UNMODELED));
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        let mut r = Regs::new();
        set(&mut r, 0x28034, (64 << 16) | 64);
        set(&mut r, 0x2880C, 1 << 9);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::DB_SHADER_ORDER_UNMODELED));
        // DB_EQAA with no colour slot and no plane: no surface it describes.
        let mut r = Regs::new();
        set(&mut r, 0x28034, (64 << 16) | 64);
        set(&mut r, 0x28804, 0x7);
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        // The SRESULTS enables need a bound plane: refused with one, read with none as nothing.
        let mut r = all_targets();
        set(&mut r, 0x28AC4, 1 << 24);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::DB_SRESULTS_COMPARE_UNMODELED));
        set(&mut r, 0x28040, 0);
        set(&mut r, 0x28044, 0);
        assert!(decode(&r, all_sel(&r)).is_ok());
        // View slices (row ctx-1000): bits 31:30 of CB_COLORn_VIEW are no field, so they are reserved bits (row L1-im1-0298: refused by the
        // register's name, `reserved_bits.rs`); bit 24 is SLICE_MAX 2048 and refuses.
        let mut r = all_targets();
        set(&mut r, 0x28C6C, 3 << 30);
        assert_eq!(decode(&r, all_sel(&r)), Err("reserved_bits:CB_COLORn_VIEW"));
        set(&mut r, 0x28C6C, 1 << 24);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_VIEW_SLICE_MAX_WIDE));
        // A SLICE_MAX bit above bit 23 is a slice of the colour view (13 bits), not the depth view's read-only flag.
        set(&mut r, 0x28C6C, 5 << 13);
        assert_eq!(decode(&r, all_sel(&r)).unwrap().0.colors[0].unwrap().slices, (0, 5));
    }

    /// FMASK, CMASK and multisampled surfaces have no native image (the image store holds single-sample images with no fragment-mask metadata, so a
    /// buffer reader never meets one's guest bytes as an image's): every value of each field that makes a written slot or the depth plane one is
    /// refused by its name, on every slot, and the zero values change nothing. Values (Mesa `gfx103.json`): CB_COLORn_ATTRIB NUM_SAMPLES 3 bits and
    /// NUM_FRAGMENTS 2 bits, DB_Z_INFO NUM_SAMPLES 2 bits, PA_SC_AA_CONFIG MSAA_NUM_SAMPLES 3 bits (`msaa_unsupported`); CB_COLORn_INFO
    /// FAST_CLEAR and COMPRESSION, the CMASK and FMASK bases and their high bytes (`target_cmask_fmask_unmodeled`).
    #[test]
    fn fmask_cmask_and_msaa_fields_refuse_by_their_names_on_every_slot() {
        let base = all_targets();
        assert!(decode(&base, all_sel(&base)).is_ok(), "zero values change nothing");
        for n in 0..8u32 {
            let attrib = 0x28C74 + 0x3C * n;
            let info = 0x28C70 + 0x3C * n;
            // Each sample count and each fragment count above one, on a one-sample draw: a count that differs from the other field is EQAA
            // (`msaa::slot_samples`), and equal counts that are not the rasterizer's are `msaa_target_samples_differ`.
            for v in 1..8u32 {
                let mut r = all_targets();
                or_bits(&mut r, attrib, v << 12);
                assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_EQAA_UNMODELED), "slot {n} NUM_SAMPLES {v}");
            }
            for v in 1..4u32 {
                let mut r = all_targets();
                or_bits(&mut r, attrib, v << 15);
                assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_EQAA_UNMODELED), "slot {n} NUM_FRAGMENTS {v}");
                let mut r = all_targets();
                or_bits(&mut r, attrib, (v << 12) | (v << 15));
                assert_eq!(decode(&r, all_sel(&r)), Err(crate::gpu::native_frame::msaa::refusal::TARGET_SAMPLES_DIFFER), "slot {n} NUM_SAMPLES and NUM_FRAGMENTS {v}");
            }
            // The fast-clear and compression flags, the CMASK and FMASK bases and their high bytes (any non-zero value of a byte).
            for (what, a, bits) in [
                ("FAST_CLEAR", info, 1u32 << 13),
                ("COMPRESSION", info, 1 << 14),
                ("CMASK_BASE", 0x28C7C + 0x3C * n, 1),
                ("CMASK_BASE high", 0x28C7C + 0x3C * n, 0x8000_0000),
                ("FMASK_BASE", 0x28C84 + 0x3C * n, 1),
                ("FMASK_BASE high", 0x28C84 + 0x3C * n, 0x8000_0000),
                ("CMASK_BASE_EXT", 0x28E60 + 4 * n, 1),
                ("CMASK_BASE_EXT top bit of the byte", 0x28E60 + 4 * n, 0x80),
                ("FMASK_BASE_EXT", 0x28E80 + 4 * n, 1),
                ("FMASK_BASE_EXT top bit of the byte", 0x28E80 + 4 * n, 0x80),
            ] {
                let mut r = all_targets();
                or_bits(&mut r, a, bits);
                assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_CMASK_FMASK_UNMODELED), "slot {n} {what}");
                // A slot the draw does not write: the field changes nothing.
                let others: u32 = 0xFF & !(1 << n);
                assert!(decode(&r, ColorSelect::of(&r, others)).is_ok(), "slot {n} {what}: unwritten");
            }
            // A bit above the high byte of an EXT register is no field of the address: nothing changes.
            let mut r = all_targets();
            or_bits(&mut r, 0x28E60 + 4 * n, 0x100);
            or_bits(&mut r, 0x28E80 + 4 * n, 0x100);
            assert!(decode(&r, all_sel(&r)).is_ok(), "slot {n}: bits above the EXT byte");
        }
        // The depth plane's sample count (DB_Z_INFO bits 3:2) and the draw's (PA_SC_AA_CONFIG bits 2:0).
        for v in 1..4u32 {
            let mut r = all_targets();
            set(&mut r, 0x28040, 3 | (v << 2));
            assert_eq!(decode(&r, all_sel(&r)), Err(crate::gpu::native_frame::msaa::refusal::TARGET_SAMPLES_DIFFER), "DB_Z_INFO NUM_SAMPLES {v}");
        }
        for v in 1..8u32 {
            let mut r = all_targets();
            set(&mut r, 0x28BE0, v);
            // 2 to 16 samples is a multisampled rasterizer over the one-sample slots of the draw (`msaa::slot_samples`); 32 and more is none.
            let want = if v <= 4 { crate::gpu::native_frame::msaa::refusal::TARGET_SAMPLES_DIFFER } else { refusal::MSAA_UNSUPPORTED };
            assert_eq!(decode(&r, all_sel(&r)), Err(want), "PA_SC_AA_CONFIG MSAA_NUM_SAMPLES {v}");
        }
    }

    /// The conditions the gates have: a field acts only on the surface or slot the draw uses.
    #[test]
    fn the_gates_look_only_at_what_the_draw_uses() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // A slot the draw does not write: its field changes nothing.
        let mut r = all_targets();
        set(&mut r, 0x28808, 0x00CC0010);
        let ok = decode(&r, ColorSelect::of(&r, 0x01)).unwrap();
        set(&mut r, 0x28C70 + 0x3C * 3, ((5 << 2) | (7 << 8)) | (1 << 13));
        set(&mut r, 0x28C74 + 0x3C * 3, 1 << 12);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0x01)), Ok(ok));
        // (2 samples of 1 fragment: EQAA.)
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_EQAA_UNMODELED));
        // No colour slot: DEGAMMA, coverage out and the depth-result colour writes have no colour write to act on.
        let mut r = all_targets();
        set(&mut r, 0x28808, 0x00CC0018);
        set(&mut r, 0x28428, 1);
        let dctl = ctx(&r, 0x28800) | (3 << 30);
        set(&mut r, 0x28800, dctl);
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::CB_DEGAMMA_UNSUPPORTED));
        // A write base other than the read base is no matter for a plane the draw does not write (depth read-only: DB_DEPTH_VIEW bit 24).
        let mut r = all_targets();
        set(&mut r, 0x28050, 0x1234);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::DEPTH_WRITE_BASE_DIFFERS));
        set(&mut r, 0x28008, 1 << 24);
        assert!(decode(&r, all_sel(&r)).is_ok());
        // The depth-result colour bits only when a test can fail: depth and stencil tests off.
        let mut r = all_targets();
        set(&mut r, 0x28800, 3 << 30);
        assert!(decode(&r, all_sel(&r)).is_ok());
    }

    /// DB_STENCILREFMASK_BF (0x28434) as the back face's Vulkan words: reference bits 7:0, compare mask 15:8, write mask 23:16; the
    /// op value (31:24) is read only through the exported stencil op, which a consumed stencil test refuses, so it changes no word.
    #[test]
    fn the_back_face_stencil_fields_reach_the_vulkan_words() {
        use crate::gpu::native_pass::direct::part::RasterRegs;
        let words = |bf: u32, back: bool| {
            let dctl = 1 | (if back { 1 << 7 } else { 0 }) | (7 << 8) | (7 << 20);
            RasterRegs {
                mode: 0, rect: false, prim: 0, indexed: false, restart_word: 0, dctl, sctl: 0, z_test: false, z_write: false,
                refm: 0x0011_2233, refm_bf: bf, poly: [0; 5], depth_clear: 0, eq_bias: None,
            }
            .facts()
            .stencil
        };
        let s = words(0x7A_5C_3E_91, true);
        assert_eq!((s[1].reference, s[1].compare_mask, s[1].write_mask), (0x91, 0x3E, 0x5C));
        // The front face keeps its own register.
        assert_eq!((s[0].reference, s[0].compare_mask, s[0].write_mask), (0x33, 0x22, 0x11));
        // The op value does not reach a word.
        assert_eq!(words(0x7A_5C_3E_91, true), words(0xFF_5C_3E_91, true));
        // With BACKFACE_ENABLE clear the back face takes the front words and the BF register is not read.
        assert_eq!(words(0x7A_5C_3E_91, false)[1], words(0, false)[1]);
    }

    /// The three fmt rows of the downconvert values: 0 (NO_CONVERSION) is applied (nothing converts), every other value of the 4-bit
    /// field, 1..11 named by Mesa and 12..15 unnamed, refuses on a written slot.
    #[test]
    fn sx_ps_downconvert_values_refuse_except_no_conversion() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        for slot in 0..8u32 {
            for v in 0..16u32 {
                let mut r = all_targets();
                set(&mut r, 0x28754, v << (4 * slot));
                let d = decode(&r, all_sel(&r));
                assert_eq!(d.is_ok(), v == 0, "slot {slot} value {v}");
                if v != 0 {
                    assert_eq!(d, Err(refusal::SX_DOWNCONVERT_UNSUPPORTED));
                }
            }
        }
        // A slot the draw does not write: not read.
        let mut r = all_targets();
        set(&mut r, 0x28754, 0xFFFF_FFF0);
        assert!(decode(&r, ColorSelect::of(&r, 0x01)).is_ok());
    }

    /// Slot 0 and the depth plane of `all_targets` as a multisampled draw of `1 << l` samples with RADV's words for the state.
    fn multisampled(l: u32) -> Regs {
        let mut r = all_targets();
        crate::gpu::native_frame::msaa::radv_words(&mut r, l);
        for n in 0..8u32 {
            let a = ctx(&r, 0x28C74 + 0x3C * n) & !((7 << 12) | (3 << 15)) | (l << 12) | (l << 15);
            set(&mut r, 0x28C74 + 0x3C * n, a);
        }
        let z = ctx(&r, 0x28040) & !(3 << 2) | (l << 2);
        set(&mut r, 0x28040, z);
        r
    }

    #[test]
    fn a_multisampled_draw_decodes_to_the_rasterizer_samples_and_every_target_must_hold_them() {
        use crate::gpu::native_frame::msaa::{Locations, Raster, refusal as mr};
        for l in 1..=3u32 {
            let r = multisampled(l);
            let (t, _) = decode(&r, all_sel(&r)).unwrap();
            assert_eq!(t.raster, Raster { samples: 1 << l, locations: Locations::Standard, per_sample: false }, "{} samples", 1 << l);
            // One written slot over a one-sample slot, or a slot of another count: the Vulkan rule.
            for bad in [0u32, l % 3 + 1] {
                let mut r = multisampled(l);
                let a = ctx(&r, 0x28C74 + 0x3C * 2) & !((7 << 12) | (3 << 15)) | (bad << 12) | (bad << 15);
                set(&mut r, 0x28C74 + 0x3C * 2, a);
                assert_eq!(decode(&r, all_sel(&r)), Err(mr::TARGET_SAMPLES_DIFFER), "{} samples, slot of {bad}", 1 << l);
            }
            // The same slot not written: no refusal.
            let mut r2 = multisampled(l);
            let a = ctx(&r2, 0x28C74 + 0x3C * 2) & !((7 << 12) | (3 << 15));
            set(&mut r2, 0x28C74 + 0x3C * 2, a);
            let sel = ColorSelect::of(&r2, 0xFF & !(1 << 2));
            assert_eq!(decode(&r2, sel).unwrap().0.raster.samples, 1 << l);
            // EQAA: fewer fragments than samples on a written slot.
            let mut r = multisampled(l);
            let a = ctx(&r, 0x28C74) & !(3 << 15);
            set(&mut r, 0x28C74, a);
            assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_EQAA_UNMODELED));
            // The depth plane of another count.
            let mut r = multisampled(l);
            let z = ctx(&r, 0x28040) & !(3 << 2) | (((l % 3) + 1) << 2);
            set(&mut r, 0x28040, z);
            assert_eq!(decode(&r, all_sel(&r)), Err(mr::TARGET_SAMPLES_DIFFER));
            // The passes of two sample counts are two passes.
            let one = decode(&all_targets(), all_sel(&all_targets())).unwrap().0;
            assert_ne!(one, t);
        }
    }

    #[test]
    fn a_one_sample_draw_decodes_as_it_did_and_a_stale_multisample_word_changes_nothing() {
        use crate::gpu::native_frame::msaa::Raster;
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        assert_eq!(want.0.raster, Raster::ONE);
        // Every multisample word a one-sample draw may still hold (MSAA_ENABLE clear, the locations and centroid priorities of an earlier draw):
        // not read, so not a field of the draw.
        let mut r = all_targets();
        for (a, v) in [(0x28BF8u32, 0x1234_5678u32), (0x28C08, 0x1111_1111), (0x28BD4, 0xFFFF_FFFF), (0x28BD8, 0x7654_3210), (0x28A4C, 1 << 16)] {
            set(&mut r, a, v);
        }
        // (PA_SC_AA_CONFIG's other fields and PS_ITER are checked by the raster table, not here.)
        assert_eq!(decode(&r, all_sel(&r)), Ok(want));
        // DB_EQAA of a one-sample draw: any named field refuses as it did.
        set(&mut r, 0x28804, 1 << 20);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_EQAA_UNMODELED));
    }

    fn resolve_regs() -> Regs {
        let mut r = Regs::new();
        for (n, l) in [(0u32, 2u32), (1, 0)] {
            let base = 0x1100_0000u64 + 0x40_0000 * u64::from(n);
            set(&mut r, 0x28C60 + 0x3C * n, (base >> 8) as u32);
            set(&mut r, 0x28E40 + 4 * n, (base >> 40) as u32);
            set(&mut r, 0x28C70 + 0x3C * n, 10 << 2);
            set(&mut r, 0x28C74 + 0x3C * n, (l << 12) | (l << 15));
            set(&mut r, 0x28EC0 + 4 * n, (255 << 14) | 127);
            set(&mut r, 0x28EE0 + 4 * n, 27 << 14);
        }
        set(&mut r, 0x28808, 0x00CC0000 | (CB_MODE_RESOLVE << 4));
        set(&mut r, 0x28238, 0xFF);
        r
    }

    #[test]
    fn a_cb_resolve_is_two_surfaces_of_one_format_and_every_other_form_is_named() {
        use crate::gpu::native_frame::msaa::refusal as mr;
        let r = resolve_regs();
        let p = decode_resolve(&r).unwrap();
        assert_eq!((p.samples, p.source.slot, p.dest.slot), (4, 0, 1));
        assert_eq!((p.source.format, p.source.width, p.source.height), (p.dest.format, p.dest.width, p.dest.height));
        assert_ne!(p.source.base, p.dest.base);
        // The sample counts 2 and 8.
        for l in [1u32, 3] {
            let mut r = resolve_regs();
            set(&mut r, 0x28C74, (l << 12) | (l << 15));
            assert_eq!(decode_resolve(&r).unwrap().samples, 1 << l);
        }
        // A one-sample source, a destination of several samples, EQAA, a missing slot, other formats or sizes, layers, depth, mask, blend, ROP.
        let cases: Vec<(&str, Box<dyn Fn(&mut Regs)>, &str)> = vec![
            ("one-sample source", Box::new(|r| set(r, 0x28C74, 0)), mr::RESOLVE_FORM),
            ("multisampled destination", Box::new(|r| set(r, 0x28C74 + 0x3C, (2 << 12) | (2 << 15))), mr::TARGET_SAMPLES_DIFFER),
            ("EQAA source", Box::new(|r| set(r, 0x28C74, 2 << 12)), refusal::TARGET_EQAA_UNMODELED),
            ("no destination", Box::new(|r| set(r, 0x28C70 + 0x3C, 0)), mr::RESOLVE_FORM),
            ("no source", Box::new(|r| set(r, 0x28C70, 0)), mr::RESOLVE_FORM),
            ("another format", Box::new(|r| set(r, 0x28C70 + 0x3C, (5 << 2) | (7 << 8))), mr::RESOLVE_FORM),
            ("another size", Box::new(|r| set(r, 0x28EC0 + 4, (127 << 14) | 127)), mr::RESOLVE_FORM),
            ("layers", Box::new(|r| set(r, 0x28C6C, 1 << 13)), mr::RESOLVE_FORM),
            ("depth plane", Box::new(|r| set(r, 0x28040, 3)), mr::RESOLVE_FORM),
            ("mask", Box::new(|r| set(r, 0x28238, 0x0F)), mr::RESOLVE_FORM),
            ("blend", Box::new(|r| set(r, 0x28784, 1 << 30)), mr::RESOLVE_FORM),
            ("rop", Box::new(|r| set(r, 0x28808, 0x00AA0030)), mr::RESOLVE_FORM),
        ];
        for (what, edit, name) in cases {
            let mut r = resolve_regs();
            edit(&mut r);
            assert_eq!(decode_resolve(&r), Err(name), "{what}");
        }
        // The resolve mode follows the format: an integer one resolves by sample zero (the one mode Vulkan has for it), any other by the average.
        let mut modes = Vec::new();
        for number in 0..8u32 {
            let mut r = resolve_regs();
            for n in 0..2u32 {
                set(&mut r, 0x28C70 + 0x3C * n, (10 << 2) | (number << 8));
            }
            if let Ok(p) = decode_resolve(&r) {
                assert_eq!(p.mode, crate::gpu::native_frame::msaa::resolve_mode(crate::gpu::native_frame::drawstate::is_integer(p.source.format)), "number type {number}");
                modes.push((number, p.mode));
            }
        }
        assert!(modes.contains(&(4, vk::ResolveModeFlags::SAMPLE_ZERO)) && modes.contains(&(5, vk::ResolveModeFlags::SAMPLE_ZERO)), "UINT and SINT: {modes:?}");
        assert!(modes.contains(&(0, vk::ResolveModeFlags::AVERAGE)), "UNORM: {modes:?}");
        // Every other check is unchanged for an integer pair: a different size is still the form refusal.
        let mut r = resolve_regs();
        for n in 0..2u32 {
            set(&mut r, 0x28C70 + 0x3C * n, (10 << 2) | (4 << 8));
        }
        set(&mut r, 0x28EC0 + 4, (127 << 14) | 127);
        assert_eq!(decode_resolve(&r), Err(mr::RESOLVE_FORM));
    }

    #[test]
    fn the_resolve_attachment_resolves_into_the_given_view_by_the_given_mode() {
        use ash::vk::Handle;
        let (v, d) = (vk::ImageView::from_raw(5), vk::ImageView::from_raw(6));
        let z = attachment_resolve(Some(v), Some(d), vk::ResolveModeFlags::SAMPLE_ZERO, vk::ImageLayout::GENERAL);
        assert_eq!((z.resolve_mode, z.resolve_image_view), (vk::ResolveModeFlags::SAMPLE_ZERO, d));
        let a = attachment_resolve(Some(v), Some(d), vk::ResolveModeFlags::AVERAGE, vk::ImageLayout::GENERAL);
        assert_eq!((a.image_view, a.resolve_image_view, a.resolve_mode, a.resolve_image_layout), (v, d, vk::ResolveModeFlags::AVERAGE, vk::ImageLayout::GENERAL));
        assert_eq!((a.load_op, a.store_op), (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE));
        // No resolve view: the plain attachment of a draw, byte for byte.
        let p = attachment_resolve(Some(v), None, vk::ResolveModeFlags::AVERAGE, vk::ImageLayout::GENERAL);
        let q = attachment(Some(v), vk::ImageLayout::GENERAL);
        assert_eq!((p.resolve_mode, p.resolve_image_view, p.image_view, p.load_op, p.store_op), (q.resolve_mode, q.resolve_image_view, q.image_view, q.load_op, q.store_op));
    }


    #[test]
    fn blend_clamp_and_round_mode_take_their_rule_per_class_and_value() {
        for fmt in 0..32u32 {
            for ntype in 0..8u32 {
                if tables::color_format(fmt, ntype, 0).is_err() {
                    continue;
                }
                let normalized = matches!(ntype, 0 | 1 | 6);
                for blend in [0u32, 1] {
                    for (clamp, round) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
                        let mut r = all_targets();
                        set(&mut r, 0x28C70, (fmt << 2) | (ntype << 8) | (clamp << 15) | (round << 18));
                        set(&mut r, 0x28780, blend << 30);
                        let mut expected = Vec::new();
                        if round != u32::from(!normalized) {
                            expected.push(refusal::ROUND_MODE_OFF);
                        }
                        if blend == 1 && clamp != u32::from(normalized) {
                            expected.push(if normalized { refusal::BLEND_CLAMP_OFF } else { refusal::BLEND_CLAMP_ON_UNCLAMPED });
                        }
                        assert_eq!(conv(&r, 1), expected, "format {fmt} type {ntype} clamp {clamp} round {round} blend {blend}");
                    }
                }
            }
        }
    }

    fn ds_facts(z_write: bool, s_write: bool) -> DsFacts {
        DsFacts { has_z: true, has_s: true, z_test: true, z_write, s_test: false, s_write, clear_z: false, clear_s: false, refm: 0, refm_bf: 0 }
    }

    /// DB_SHADER_CONTROL word of Z_ORDER `z`, DEPTH_BEFORE_SHADER `dbs`, EXEC_ON_NOOP `noop`, plus other bits.
    fn shader_word(z: u32, dbs: bool, noop: bool, other: u32) -> u32 {
        (z << 4) | (u32::from(dbs) << 12) | (u32::from(noop) << 10) | other
    }

    fn order(word: u32, facts: &DsFacts, color: bool, writes: bool, early_and_late: bool) -> Result<Declare, &'static str> {
        let mut r = Regs::new();
        set(&mut r, 0x2880C, word);
        pixel_order(&r, facts, color, writes, early_and_late)
    }

    /// Z_ORDER (rows ctx-0499) and EXEC_ON_NOOP (ctx-0504): every value, with and without the early-test bit, the memory-writing program,
    /// the colour consumer and a device that offers EarlyAndLateFragmentTests or not (a made-up device report, the same code for both).
    #[test]
    fn z_order_and_exec_on_noop_take_their_rule_per_value() {
        let f = ds_facts(false, false);
        for z in 0..4u32 {
            for noop in [false, true] {
                for color in [false, true] {
                    for device in [false, true] {
                        // A program that writes no memory: no order is seen, whatever the two fields say; DEPTH_BEFORE_SHADER is the program's early test.
                        assert_eq!(order(shader_word(z, false, noop, 0), &f, color, false, device), Ok(Declare::Nothing), "z {z} noop {noop}");
                        assert_eq!(order(shader_word(z, true, noop, 0), &f, color, false, device), Ok(Declare::EarlyFragmentTests), "z {z} noop {noop}");
                        // A program that writes memory with DEPTH_BEFORE_SHADER: early tests whatever Z_ORDER says; EXEC_ON_NOOP clear and no colour refuses.
                        let want = if noop || color { Ok(Declare::EarlyFragmentTests) } else { Err(refusal::EXEC_ON_NOOP_OFF_WITH_MEMORY_WRITES) };
                        assert_eq!(order(shader_word(z, true, noop, 0), &f, color, true, device), want, "z {z} noop {noop} color {color}");
                    }
                }
            }
        }
        // A program that writes memory, DEPTH_BEFORE_SHADER clear.
        for noop in [false, true] {
            for color in [false, true] {
                // LATE_Z: Vulkan's default order, EXEC_ON_NOOP a don't care.
                assert_eq!(order(shader_word(0, false, noop, 0), &f, color, true, false), Ok(Declare::Nothing));
                // EARLY_Z_THEN_LATE_Z: the early declaration the device offers; EXEC_ON_NOOP clear with no colour refuses.
                let (plain, both) = if noop || color {
                    (Ok(Declare::EarlyFragmentTests), Ok(Declare::EarlyAndLateFragmentTests))
                } else {
                    (Err(refusal::EXEC_ON_NOOP_OFF_WITH_MEMORY_WRITES), Err(refusal::EXEC_ON_NOOP_OFF_WITH_MEMORY_WRITES))
                };
                assert_eq!(order(shader_word(1, false, noop, 0), &f, color, true, false), plain);
                assert_eq!(order(shader_word(1, false, noop, 0), &f, color, true, true), both);
                // RE_Z and EARLY_Z_THEN_RE_Z: no source for a program that writes memory.
                for z in [2, 3] {
                    for device in [false, true] {
                        assert_eq!(order(shader_word(z, false, noop, 0), &f, color, true, device), Err(refusal::Z_ORDER_REZ_WITH_MEMORY_WRITES));
                    }
                }
            }
        }
        // EARLY_Z_THEN_LATE_Z with an exported depth, stencil test value or stencil op value: neither form tests before such a program.
        for bit in [0u32, 1, 2] {
            for device in [false, true] {
                assert_eq!(order(shader_word(1, false, true, 1 << bit), &f, true, true, device), Err(refusal::Z_ORDER_EARLY_WITH_MEMORY_WRITES_UNEXPRESSIBLE), "bit {bit}");
            }
        }
        // A late test that can change a depth or stencil write (kill bit 6, coverage to mask 7, mask export 8, alpha to mask): plain early tests
        // do not give the hardware's result, EarlyAndLateFragmentTests does, and a draw that writes neither depth nor stencil does not care.
        for bit in [6u32, 7, 8] {
            let w = shader_word(1, false, true, 1 << bit);
            for facts in [ds_facts(true, false), ds_facts(false, true)] {
                assert_eq!(order(w, &facts, true, true, false), Err(refusal::Z_ORDER_EARLY_WITH_MEMORY_WRITES_UNEXPRESSIBLE), "bit {bit}");
                assert_eq!(order(w, &facts, true, true, true), Ok(Declare::EarlyAndLateFragmentTests), "bit {bit}");
            }
            assert_eq!(order(w, &f, true, true, false), Ok(Declare::EarlyFragmentTests), "bit {bit}");
        }
        let mut r = Regs::new();
        set(&mut r, 0x2880C, shader_word(1, false, true, 0));
        set(&mut r, 0x28B70, 1);
        assert_eq!(pixel_order(&r, &ds_facts(true, false), true, true, false), Err(refusal::Z_ORDER_EARLY_WITH_MEMORY_WRITES_UNEXPRESSIBLE));
        assert_eq!(pixel_order(&r, &f, true, true, false), Ok(Declare::EarlyFragmentTests));
        // The must-change-nothing case: the default word (LATE_Z, no early test, EXEC_ON_NOOP clear) declares nothing for any program and
        // refuses nothing.
        for writes in [false, true] {
            assert_eq!(pixel_order(&Regs::new(), &f, false, writes, false), Ok(Declare::Nothing));
        }
    }

    /// The program's declaration (`tests_declare_of`, the spec word and so the store key) from the DB_SHADER_CONTROL word, the program and the
    /// device's offer, on a made-up device report both ways (`offer_modes::modes`): only a program that writes memory with Z_ORDER 1 and
    /// DEPTH_BEFORE_SHADER clear declares anything (the early form where the device does not offer the early and late one); every other word
    /// and program declares nothing, so the keys of programs that did not declare stay as they were.
    #[test]
    fn the_program_declaration_follows_the_word_the_program_and_the_devices_offer() {
        use crate::gpu::offer::{Offer, Report};
        use crate::gpu::offer_modes::modes;
        use crate::gpu::spirv_code::{FloatFacts, Independence};
        use rdna::translate::TestsDeclare;
        let float = FloatFacts { snz: 7, preserve: 7, flush: 7, rte: 7, rtz: 7, denorm_independence: Independence::All, rounding_independence: Independence::All, shader: 31 };
        let mut without = Report::everything();
        without.extensions.remove("VK_AMD_shader_early_and_late_fragment_tests");
        without.features.shader_early_and_late_fragment_tests = false;
        for (report, offered) in [(Report::everything(), true), (without, false)] {
            let device = modes(&Offer::from_report(report), &float).early_and_late;
            assert_eq!(device, offered);
            let want = if offered { TestsDeclare::EarlyAndLateFragmentTests } else { TestsDeclare::EarlyFragmentTests };
            for noop in [false, true] {
                for other in [0u32, 1 << 6, 1 << 7, 1 << 8, 1 << 11] {
                    // Writes memory, EARLY_Z_THEN_LATE_Z, no DEPTH_BEFORE_SHADER: the declaration (EXEC_ON_NOOP and a late test that may matter are the draw's).
                    assert_eq!(tests_declare_of(shader_word(1, false, noop, other), true, device), want, "noop {noop} other {other:#x}");
                    // Writes no memory: nothing, whatever the word says.
                    assert_eq!(tests_declare_of(shader_word(1, false, noop, other), false, device), TestsDeclare::Nothing);
                    // LATE_Z, and the orders that are refused for such a program (RE_Z, the program that exports depth): nothing declared.
                    for z in [0, 2, 3] {
                        assert_eq!(tests_declare_of(shader_word(z, false, noop, other), true, device), TestsDeclare::Nothing, "z {z}");
                    }
                    assert_eq!(tests_declare_of(shader_word(1, false, noop, other | 1), true, device), TestsDeclare::Nothing);
                    // DEPTH_BEFORE_SHADER is `Spec::early_tests`, whose keys do not change.
                    assert_eq!(tests_declare_of(shader_word(1, true, noop, other), true, device), TestsDeclare::Nothing);
                }
            }
        }
    }

    /// The facts the stage decode reads (`ds_facts_of`) are those `decode` makes, and the draw's answer (`pixel_order_of`) counts the colour slots
    /// the draw's targets have and refuses a stage whose memory writes are not known.
    #[test]
    fn the_draw_answer_reads_the_decoded_targets_and_the_stage() {
        let base = all_targets();
        let (t, facts) = decode(&base, all_sel(&base)).unwrap();
        assert_eq!(ds_facts_of(&base), facts);
        let mut depth = all_targets();
        set(&mut depth, 0x28800, 0x2 | 0x4 | (1 << 4));
        let (_, facts) = decode(&depth, all_sel(&depth)).unwrap();
        assert_eq!(ds_facts_of(&depth), facts);
        assert_eq!(pixel_order_of(&base, &facts, &t, None, false), Err(refusal::PIXEL_WRITES_MEMORY_UNKNOWN));
        // EXEC_ON_NOOP clear with a program that writes memory: a colour slot is a consumer, a draw with none is refused.
        let mut early = all_targets();
        set(&mut early, 0x2880C, shader_word(1, false, false, 0));
        let (t, facts) = decode(&early, all_sel(&early)).unwrap();
        assert!(t.color_count() > 0);
        assert_eq!(pixel_order_of(&early, &facts, &t, Some(true), true), Ok(Declare::EarlyAndLateFragmentTests));
        let none = Targets { colors: Default::default(), ..t };
        assert_eq!(pixel_order_of(&early, &facts, &none, Some(true), true), Err(refusal::EXEC_ON_NOOP_OFF_WITH_MEMORY_WRITES));
        assert_eq!(pixel_order_of(&early, &facts, &none, Some(false), true), Ok(Declare::Nothing));
    }

    /// The register-only decode does not read Z_ORDER, DEPTH_BEFORE_SHADER or EXEC_ON_NOOP: the program-dependent rule is `pixel_order`'s.
    #[test]
    fn the_target_decode_does_not_depend_on_the_pixel_order_bits() {
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        for word in [shader_word(1, false, false, 0), shader_word(2, false, true, 0), shader_word(3, true, false, 0), shader_word(0, true, true, 0)] {
            let mut r = all_targets();
            set(&mut r, 0x2880C, word);
            assert_eq!(decode(&r, all_sel(&r)), Ok(want), "{word:#x}");
        }
    }
}
