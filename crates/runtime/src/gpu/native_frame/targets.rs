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
use crate::gpu::native_pass::direct::part::{stencil_consumed, DsFacts, DsRegs};
use crate::gpu::native_pass::tables;
use crate::gpu::offer_modes::Modes;
use ash::vk;

mod reserved_bits;

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_reserved_bit_fixtures() -> rdna::seal::WitnessBatch {
    reserved_bits::seal_fixtures()
}
pub(in crate::gpu) mod stencil_export;
pub(in crate::gpu::native_frame) mod depth_block;

pub const MAX_COLOR: usize = 8;

/// Refusal names of the target decode (stable: holes-<i>.txt is matched by them).
pub mod refusal {
    /// CB_COLOR_CONTROL.MODE is neither disabled nor normal (a metadata pass: eliminate, decompress, resolve).
    pub const CB_MODE_UNSUPPORTED: &str = "cb_mode_unsupported";
    /// A fast-clear eliminate or DCC decompress pass (CB_COLOR_CONTROL.MODE 2 or 6) over a target whose register clear (DCC code 0x20) was applied with
    /// CB_COLORn_CLEAR_WORD0/1 other than the registers hold now (`images::register_clear_words_changed`).
    pub const FAST_CLEAR_ELIMINATE_WORD_CHANGED: &str = "fast_clear_eliminate_word_changed";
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
    /// RETIRED by covdbz4 (no draw or bind produces it now): a bound depth or stencil plane marked PARTIALLY_RESIDENT (DB_Z_INFO bit 12,
    /// DB_STENCIL_INFO bit 12) whose FAULT_BEHAVIOR (bits 10:9) is not FAULT_ZERO was refused for want of a form. The draw is cut over the pages
    /// that are not resident instead (`images/prtfault.rs`, whose own `target_prt_fault_*` names are the stops left).
    pub const TARGET_PRT_FAULT_UNMODELED: &str = "target_prt_fault_unmodeled";
    /// A written slot whose CB_COLORn_INFO LINEAR_GENERAL (bit 7) is set with any word PAL's buffer view does not write. PAL (AMD
    /// `gfx9ColorTargetView.cpp`, `InitCommonBufferView` and the buffer branch of `InitRegisters`) makes a typed buffer render target as: base = CB_COLORn_BASE * 256
    /// + SLICE_START (SLICE_START is "overloaded to specify the base offset", 0 to 255 bytes), SLICE_MAX 0, MIP_LEVEL 0, MAX_MIP 0, MIP0_HEIGHT 0, MIP0_DEPTH 0,
    /// linear mode, RESOURCE_TYPE Tex1d, no samples or fragments, no DCC: that is built (`images::ColorForm::LinearRow`, one row of MIP0_WIDTH + 1 texels in an
    /// image the guest sync lays out linear). Any other word with the bit set (SLICE_START above 255, a slice range, a second row, a swizzle mode, a volume,
    /// samples, DCC) is a surface no PAL code makes and no read source says what the CB does with, so no PS5 result is known: this refusal.
    pub const TARGET_LINEAR_GENERAL_UNMODELED: &str = "target_linear_general_unmodeled";
    /// A written slot whose CB_COLORn_ATTRIB3 RESOURCE_TYPE is 3 (the values 0, 1 and 2 are the image rule's). What the field holds (AMD PAL
    /// `gfx9ColorTargetView.cpp`, `Gfx10ColorTargetView::InitRegisters`: `RESOURCE_TYPE = static_cast<uint32>(imageType)`, "no HW enums", with
    /// PAL's `ImageType` 0 Tex1d, 1 Tex2d, 2 Tex3d; Mesa `ac_descriptors.c` `ac_init_gfx10_cb_surface`: `RESOURCE_TYPE(surf->u.gfx9.resource_type)`):
    /// the image's type, so 3 names no image type and no PC image has it (a named refusal, nothing to render to). The value 2 (a volume target:
    /// MIP0_DEPTH is the volume's depth, SLICE_START and SLICE_MAX are its z slices) is built, as a 3D image created with
    /// `2D_ARRAY_COMPATIBLE` and a 2D array view (`images::ColorForm::Volume`).
    pub const TARGET_RESOURCE_TYPE_UNMODELED: &str = "target_resource_type_unmodeled";
    /// A written slot whose CB_COLORn_ATTRIB3 RESOURCE_TYPE is 2 (a volume, `images::ColorForm::Volume`) and whose CB_COLORn_ATTRIB NUM_SAMPLES or NUM_FRAGMENTS is not 0.
    /// A volume is a `TYPE_3D` image and Vulkan has no multisampled 3D image (`VkImageCreateInfo`: samples other than `VK_SAMPLE_COUNT_1_BIT` need
    /// `VK_IMAGE_TYPE_2D`), so no PC image holds it; PAL's `ImageCreateInfo` makes a volume with one sample and one fragment.
    pub const TARGET_VOLUME_MSAA_UNMODELED: &str = "target_volume_msaa_unmodeled";
    /// Variable rate shading state set: CB_COLORn_ATTRIB3.VRS_RATE_HINT_ENABLE, DB_HTILE_SURFACE.VRS_HTILE_ENCODING, or
    /// DB_VRS_OVERRIDE_CNTL's combiner mode not PASSTHRU.
    pub const VRS_UNSUPPORTED: &str = "vrs_unsupported";
    /// PA_CL_VRS_CNTL.HTILE_RATE_COMBINER_MODE (bits 8:6) of 5, 6 or 7: Mesa `gfx103.json` enum VRSCombinerModeSC names 0 to 4 only, so no
    /// source gives these a meaning.
    pub const VRS_HTILE_COMBINER_RESERVED: &str = "vrs_htile_combiner_reserved";
    /// DB_HTILE_SURFACE.VRS_HTILE_ENCODING 3 on a depth surface with HTILE, read by a draw whose HTILE combiner is not PASSTHRU: Mesa `gfx103.json`
    /// enum VRSHtileEncoding names 0 DISABLE, 1 2BIT and 2 4BIT only.
    pub const VRS_HTILE_ENCODING_RESERVED: &str = "vrs_htile_encoding_reserved";
    /// CB_COVERAGE_OUT_CONTROL.COVERAGE_OUT_ENABLE with a colour slot written.
    pub const COVERAGE_OUT_UNSUPPORTED: &str = "coverage_out_unsupported";
    /// SX_PS_DOWNCONVERT names an export conversion (a value other than 0, NO_CONVERSION) for a written slot.
    pub const SX_DOWNCONVERT_UNSUPPORTED: &str = "sx_downconvert_unsupported";
    /// DB_SHADER_CONTROL.POPS_OVERLAP_NUM_SAMPLES (bits 22:20) with primitive ordered pixel shading on and a value of 5 to 7: Mesa
    /// `radv_cmd_buffer.c` writes `util_logbase2(rasterization_samples)` (1 to 16 samples, 0 to 4), and no source names the others.
    pub const DB_SHADER_ORDER_UNMODELED: &str = "db_shader_order_unmodeled";
    pub const PS_OVERLAP_ORDER_UNOFFERED: &str = "ps_overlap_order_unoffered";
    pub const POPS_OVERLAP_SAMPLES_RESERVED: &str = "pops_overlap_samples_reserved";
    /// DB_SHADER_CONTROL.PRE_SHADER_DEPTH_COVERAGE_ENABLE (bit 23) with a pixel program that receives the coverage input (SAMPLE_COVERAGE, bit 14 of SPI_PS_INPUT_ENA or ADDR).
    pub const POST_DEPTH_COVERAGE_UNSUPPORTED: &str = "post_depth_coverage_unsupported";
    /// The draw asks for the coverage after the depth and stencil tests (bit 23, early tests, multisampled) and the device does not offer VK_EXT_post_depth_coverage.
    pub const POST_DEPTH_COVERAGE_UNOFFERED: &str = "post_depth_coverage_unoffered";
    /// CB_COLORn_INFO.BLEND_OPT_DONT_RD_DST (22:20) or BLEND_OPT_DISCARD_PIXEL (25:23) with a value of 2 to 7 on a written slot: the
    /// `BlendOpt` enum (`FORCE_OPT_ENABLE_IF_SRC_A_0` ...) forces the destination read or the pixel to be skipped for a source value; 0
    /// (AUTO) and 1 (FORCE_OPT_DISABLE, the plain path) are the admitted values.
    pub const TARGET_BLEND_OPT_FORCED: &str = "target_blend_opt_forced";
    /// A written colour target whose COMP_SWAP order the pixel stage's second form cannot take: the pixel stage keeps no source to
    /// translate again (`forms`), or the order is one no source defines (`rdna::translate::mrt_swz`).
    pub const TARGET_SWAP_UNMAPPED: &str = "target_swap_unmapped";
    /// CB_COLORn_INFO.NBC_TILING (bit 31) on a written slot: a tiling variant of the surface, the layout the image rule reads from the swizzle mode.
    /// No text defines it: the bit is named (never described) in Mesa `gfx103.json` and Linux `gc_10_3_0_sh_mask.h`; Mesa `ac_init_gfx10_cb_surface`
    /// (`ac_descriptors.c`), `radv_cmd_buffer.c`, PAL `gfx9ColorTargetView.cpp`, `gfx9GraphicsPipeline.cpp` and the PAL gfx10 headers never set or
    /// read it (Mesa's `nbc_view` is a mip and layer window of a block-compressed image, with no CB_COLOR_INFO bit), so the PS5's result is unknowable.
    /// Counted in the saved captures (covcb2t2r2b): the command scan of the saved frames (coverage/cmdscan/regvals.tsv, 7 saves, 216805 draws and 9431
    /// dispatches with a colour target in force) holds 24 distinct CB_COLOR0..7_INFO words and none has bit 31 set: the count is 0, so the refusal stays.
    pub const TARGET_NBC_TILING_UNMODELED: &str = "target_nbc_tiling_unmodeled";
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
    /// DB_RENDER_OVERRIDE2.DISABLE_COLOR_ON_VALIDATION (bit 7) with a colour slot written ("validation" is defined by no source), or
    /// DB_RENDER_OVERRIDE.FORCE_COLOR_KILL (bit 10) / the depth-result colour kill (`depth_block::color_killed`) that removes the only consumer of a
    /// pixel program that EXEC_ON_NOOP clear would otherwise turn off: whether the depth block turns the pixel stage off for a killed colour has no source.
    pub const TARGET_COLOR_KILL_UNMODELED: &str = "target_color_kill_unmodeled";
    /// DB_DFSM_CONTROL.PUNCHOUT_MODE FORCE_ON (1) or RESERVED (3) on a draw whose pixel stage runs: a forced punch-out removes pixel-stage launches by a
    /// rule no source gives (AUTO and FORCE_OFF, what RADV writes, launch for every fragment the tests pass).
    pub const DFSM_PUNCHOUT_FORCED: &str = "dfsm_punchout_forced";
    /// DB_RENDER_OVERRIDE FORCE_HIZ_ENABLE, FORCE_HIS_ENABLE0, FORCE_HIS_ENABLE1 or FORCE_FULL_Z_RANGE with the value FORCE_RESERVED (3), or a forced
    /// hierarchical depth (stencil) test (FORCE_ENABLE) beside a pixel program that exports the depth (the stencil value), with a plane bound.
    pub const DB_HIER_FORCE_UNMODELED: &str = "db_hier_force_unmodeled";
    /// DB_RENDER_OVERRIDE2.SEPARATE_HIZS_FUNC_ENABLE with a hierarchical compare function (HIZ_ZFUNC, HIS_SFUNC_FF, HIS_SFUNC_BF) that is not the draw's own
    /// (ZFUNC, STENCILFUNC, STENCILFUNC_BF) for a test that runs, with a plane bound.
    pub const DB_HIER_FUNC_SEPARATE: &str = "db_hier_func_separate";
    /// DB_RENDER_CONTROL.DEPTH_COPY and STENCIL_COPY both set (covdbs4): radeonsi copies both planes only into its packed depth and stencil colour formats
    /// (COLOR_8_24 and its family); no source gives the packing into any other colour format, and Vulkan has no such colour format.
    pub const DB_COPY_BOTH_PLANES: &str = "db_copy_both_planes";
    /// A copy of a plane the draw has no surface for (DB_Z_INFO.FORMAT or DB_STENCIL_INFO.FORMAT invalid): a copy of nothing, no source says what the colour receives.
    pub const DB_COPY_PLANE_ABSENT: &str = "db_copy_plane_absent";
    /// A copy of a plane the same draw writes or clears: whether the copy reads before or after the draw's own write is in no source (radeonsi's copy writes no plane),
    /// and Vulkan leaves the read of an attachment the same draw writes undefined (Synchronization, Feedback Loops).
    pub const DB_COPY_PLANE_WRITTEN: &str = "db_copy_plane_written";
    /// The sample a copy reads (COPY_CENTROID, COPY_SAMPLE) against the draw's covered samples: a sample the plane has not, or a centroid or other sample while
    /// more than one sample of the draw is covered. radeonsi's only form covers one sample (`1 << COPY_SAMPLE`) with the centroid bit set.
    pub const DB_COPY_SAMPLE: &str = "db_copy_sample";
    /// The colour target of a copy: not exactly colour slot 0 (the game's own export must write slot 0 and no other, and SPI_SHADER_COL_FORMAT's slot 0 must
    /// export: radeonsi's copy program exports MRT0), blending on, a written component other than the first of a multi-component format, or a number class the
    /// plane has no value in (a depth to an integer format, a stencil to a float format): no source gives those conversions. A draw with no pixel program has no
    /// export: no source says the CB receives the copy without one.
    pub const DB_COPY_TARGET: &str = "db_copy_target";
    /// A copy draw that also needs a generated pixel-stage output (the depth offset of a line or point, `pastate::para_bias`, a `FragDepth` output): the fetch stage
    /// would also write it, but composing that output with the copy stage is a second mechanism, and radeonsi's copy is a rectangle with no line offset.
    pub const DB_COPY_PIXEL_OUTPUT: &str = "db_copy_pixel_output";
    /// A copy draw whose game pixel program has an effect the replaced pixel stage would lose (a depth, stencil or sample mask export, a kill, a coverage to
    /// mask or an alpha to mask, a memory write, or a stage that is not invoked): how a copy meets those is in no source.
    pub const DB_COPY_PROGRAM_EFFECTS: &str = "db_copy_program_effects";
    /// A copy draw of a layered rendering on a device without the geometry capability (the `Layer` input of a fragment stage needs it: the device's own report).
    pub const DB_COPY_LAYERED_UNOFFERED: &str = "db_copy_layered_unoffered";
    /// A copy draw while WhatIf is on: the copy form has no receipt in the seal.
    pub const DB_COPY_WHAT_IF: &str = "db_copy_what_if";
    /// The image store holds no readable view of the plane a copy draw reads (the depth image is not held, or has no such plane).
    pub const DB_COPY_PLANE_UNREADABLE: &str = "db_copy_plane_unreadable";
    /// DB_SHADER_CONTROL.CONSERVATIVE_Z_EXPORT value 3, EXPORT_RESERVED (0, 1 and 2 are the promises `ConservativeZExport` names).
    pub const CONSERVATIVE_Z_EXPORT_RESERVED: &str = "conservative_z_export_reserved";
    /// DB_SHADER_CONTROL.ALPHA_TO_MASK_DISABLE (bit 11) with DB_ALPHA_TO_MASK.ALPHA_TO_MASK_ENABLE (bit 0) set: alpha to mask is enabled and
    /// disabled for the shader at once; the native alpha to coverage reads the enable alone.
    pub const ALPHA_TO_MASK_DISABLE_WITH_ENABLE: &str = "alpha_to_mask_disable_with_enable";
    /// DB_EQAA (0x28804) with an unsupported field value: the sample configuration of an EQAA surface (anchor samples, iterated samples,
    /// over-rasterization, coverage-to-mask sample counts).
    pub const TARGET_EQAA_UNMODELED: &str = "target_eqaa_unmodeled";
    /// DB_SRESULTS_COMPARE_STATE0 or 1 with ENABLE (bit 24) set while a depth or stencil plane is bound: a stencil-results compare.
    pub const DB_SRESULTS_COMPARE_UNMODELED: &str = "db_sresults_compare_unmodeled";
    /// A pixel stage known only by its analysis (`StageIo::of_plan`): whether its program writes memory is not known, so the order of the
    /// depth and stencil tests against it is not decided (nothing of such a stage runs).
    pub const PIXEL_WRITES_MEMORY_UNKNOWN: &str = "pixel_writes_memory_unknown";
    /// The pixel program of a stored pair declares the order of the depth and stencil tests (`Spec::tests_declare`) that the draw's own
    /// DB_SHADER_CONTROL does not give: one program met with two different order values (Z_ORDER, EXEC_ON_HIER_FAIL, KILL_ENABLE, the coverage
    /// exports, the depth and stencil exports).
    pub const PS_SHADER_CONTROL_DIFFERS: &str = "ps_shader_control_differs";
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
    /// A killed colour (`depth_block::color_killed`: DB_RENDER_OVERRIDE.FORCE_COLOR_KILL, or the depth-result bits of DB_DEPTH_CONTROL that write no colour
    /// on any outcome) is every write mask 0, the same path a zero CB_TARGET_MASK nibble takes: no slot is drawn to. Two register reads a draw; the
    /// depth facts only when DB_DEPTH_CONTROL bit 31 is set with bit 30 clear.
    pub fn of(regs: &Regs, mrt_mask: u32) -> ColorSelect {
        let killed = depth_block::color_killed(ctx(regs, 0x28800), ctx(regs, 0x2800C), || {
            let facts = ds_facts_of(regs);
            facts.z_test || facts.s_test
        });
        let write_masks = if killed { 0 } else { ctx(regs, 0x28238) & ctx(regs, 0x2823C) };
        ColorSelect { write_masks, col_format: ctx(regs, 0x28714), mrt_mask }
    }

    #[inline]
    fn select_slot<P: rdna::seal::EvaluationPolicy>(&self, evaluation: &mut rdna::seal::Evaluation<'_, P>, slot: usize) -> bool {
        if self.mask(slot) != 0 {
            rdna::decide!(P, evaluation, "draw.color.slot.selected", true)
        } else {
            rdna::decide!(P, evaluation, "draw.color.slot.unselected", false)
        }
    }

    #[inline]
    fn admit_slot<P: rdna::seal::EvaluationPolicy>(&self, evaluation: &mut rdna::seal::Evaluation<'_, P>, slot: usize) -> bool {
        let selected = self.select_slot(evaluation, slot);
        rdna::consume_decision!(P, evaluation, "draw.color.slot.admission", selected)
    }

    fn selects<const REPORT: bool>(&self, slot: usize, visit: Option<&mut DrawVisit<'_>>) -> bool {
        let selected = self.admit_slot(&mut rdna::seal::Evaluation::off(), slot);
        if REPORT && let Some(visit) = visit {
            visit.check(COLOR_SLOT, slot as u8, DrawOutcome::Selector { taken: selected, route: "selected_color_slot" }, None);
        }
        selected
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
    /// How the CB's COMP_SWAP and ENDIAN permute the pixel stage's channels before they reach `format` (`format_table::ColorPlan::swz`,
    /// `rdna::translate::MrtSpec::swz`): 0 for every target whose format holds the components in their own order (the stored form of the pixel
    /// stage serves it), else the pixel stage's second form permutes its output (`forms::FormKey::swz`) and the write mask and blend are read
    /// through the order. Bits 16 to 31 are the CB's conversion and packing of a target whose bytes no Vulkan format has (`format` is then the
    /// unsigned integer format of the element; `rdna::translate::cbpack`).
    pub swz: u32,
    /// CB_COLORn_ATTRIB3 swizzle mode (the surface identity, with the base).
    pub sw_mode: u32,
    /// CB_COLORn_VIEW SLICE_START and SLICE_MAX: the array layers the slot renders to (the pass identity, with the base).
    pub slices: (u32, u32),
    /// CB_COLORn_VIEW.MIP_LEVEL: the level of the image's chain the slot renders to. `width` and `height` are that level's extent
    /// (the render area, Vulkan "Conventional Images"), so two slots of one base at different levels are two subresources.
    pub mip: u32,
    /// The slot is a volume (CB_COLORn_ATTRIB3.RESOURCE_TYPE 2, `images::ColorForm::Volume`): `slices` are z slices of a `TYPE_3D` image, which the store,
    /// the barriers and the ledger keep as one layer (`first_layer`, `layers_of`). Part of the pass identity: a volume is another image than an array at its base.
    pub volume: bool,
}

impl ColorTarget {
    /// The first layer of the image the draw's writes, barriers and ledger rows name: a volume is one layer of the store (Vulkan: a barrier or a copy of a
    /// 3D image names layer 0, count 1; the slices are the view's), every other target its first array layer.
    pub fn first_layer(&self) -> u32 {
        if self.volume { 0 } else { self.slices.0 }
    }

    /// The layer count of a draw that renders `layers` layers of the view (`Targets::layered`), as the image's layers: 1 for a volume.
    pub fn layers_of(&self, layers: u32) -> u32 {
        if self.volume { 1 } else { layers }
    }
}

/// The depth and stencil attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthTarget {
    pub base: u64,
    /// 0 when the surface has no stencil plane.
    pub stencil_base: u64,
    pub width: u32,
    pub height: u32,
    /// The Vulkan format the device holds the surface as (`images::depth_formats::held`): the guest's own where the device offers it, else a
    /// wider one that holds its values (covdbz4); the depth bias unit reads this.
    pub format: vk::Format,
    /// The guest's depth format: what the console's depth buffer is (its range and its unit), whatever `format` the device holds it as.
    pub guest: vk::Format,
    pub has_depth: bool,
    pub has_stencil: bool,
    /// DB_DEPTH_VIEW SLICE_START and SLICE_MAX, including the high bits. VkImageSubresourceRange:
    /// "baseArrayLayer is the first array layer accessible to the view."
    pub slices: (u32, u32),
    /// DB_DEPTH_VIEW.MIPID: the level of the image's chain the draw renders to; `width` and `height` are that level's extent.
    pub mip: u32,
    /// The guest layout of each bound plane (AMD gc_10_3_0_sh_mask.h: DB_Z_INFO and DB_STENCIL_INFO SW_MODE).
    pub sw_modes: [u8; 2],
    /// Guest metadata backing is part of the binding only while TILE_SURFACE_ENABLE is set.
    pub(in crate::gpu::native_frame) htile: Option<super::images::HtileLayout>,
}

impl DepthTarget {
    /// The format the depth bias reads: the held format of the depth plane, or None where the surface has no depth plane (a stencil-only
    /// guest, covdbz4: a draw with no depth attachment has nothing to bias, `drawstate::depth_bias`).
    pub fn bias_format(&self) -> Option<vk::Format> {
        self.has_depth.then_some(self.format)
    }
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
    /// The layers of the rendering when the vertex stage writes `Layer` and every attachment views the same n > 1 array slices
    /// (`drawstate::vs_out_layers`); None for every other draw (one layer, as it always was), so their equality, and with it their pass
    /// identity, is what it was. A draw with layers is not in a rendering instance of one layer.
    pub layered: Option<u32>,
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
#[inline]
fn slot_fields(regs: &Regs, n: u32, log2: u32) -> Result<(), &'static str> {
    slot_fields_into(regs, n, Some(log2), Err)
}

fn slot_fields_into(regs: &Regs, n: u32, log2: Option<u32>, mut refuse: impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<(), &'static str> {
    let info = ctx(regs, 0x28C70 + 0x3C * n);
    let attrib = ctx(regs, 0x28C74 + 0x3C * n);
    // LINEAR_GENERAL with the words of PAL's buffer view is a one row target (`images::color_form`); with any other it is this refusal, at the place the bit
    // was refused before.
    if info & (1 << 7) != 0 {
        let (view, a2, a3) = (ctx(regs, 0x28C6C + 0x3C * n), ctx(regs, 0x28EC0 + 4 * n), ctx(regs, 0x28EE0 + 4 * n));
        if let Err(name) = super::images::color_form(info, view, attrib, a2, a3, 0) { refuse(name)?; }
    }
    // CB_COLORn_ATTRIB NUM_SAMPLES (bits 14:12) and NUM_FRAGMENTS (16:15), each a log2: both the rasterizer's count (`msaa::slot_samples`);
    // more samples than fragments is EQAA. With a one-sample rasterizer this is the refusal of every count above one it always was.
    if let Some(log2) = log2 {
        if let Err(name) = super::msaa::slot_samples(attrib, log2) { refuse(name)?; }
    } else if let Err(name) = super::msaa::slot_samples(attrib, (attrib >> 12) & 7) {
        // EQAA can be decided from the slot even if the rasterizer count is invalid.
        refuse(name)?;
    }
    // FORCE_DST_ALPHA_1 (bit 17) is the blend's rule: `drawstate::forced_dst_alpha_equation` (the draw's state), not a refusal of the slot.
    // FAST_CLEAR (bit 13), COMPRESSION (bit 14) and the CMASK and FMASK base words (CB_COLORn_CMASK, _FMASK, their _BASE_EXT low bytes) are no refusal
    // (covcb2m): they say where the card keeps the colour target's samples, not what the samples are, and the native image holds the samples. The guest
    // bytes of such a target are the console's compressed storage (`images::target_spec`: `TargetSpec::compressed`, the start hole `target_dcc`), a
    // base word is read only for a plane its flag names (`images::colorproof::aux_planes`), and a metadata fill over a plane is named at the bind
    // (`planes::meta_aux_pending`). Sources: Mesa `ac_descriptors.c` and PAL `gfx9ColorTargetView.cpp` set the flags for plain images; Vulkan, Resources:
    // the arrangement of an optimal-tiling image is implementation-dependent. Rows ctx-1007, 1008, 1043, 1045, 1051, 1052.
    let a3 = ctx(regs, 0x28EE0 + 4 * n);
    if (a3 >> 24) & 3 == 3 {
        refuse(refusal::TARGET_RESOURCE_TYPE_UNMODELED)?;
    }
    // A volume (RESOURCE_TYPE 2) is a 3D image, and Vulkan has no multisampled 3D image: the decode of the form names it (`images::color_form`).
    if (a3 >> 24) & 3 == 2 && info & (1 << 7) == 0 && attrib & 0x1F000 != 0 {
        refuse(refusal::TARGET_VOLUME_MSAA_UNMODELED)?;
    }
    // CB_COLORn_ATTRIB3.VRS_RATE_HINT_ENABLE (bit 31) is inert (covcb2b, ctx-1065). Best evidence (owner G391), named: the bit sets no shading
    // rate. RADV offers VK_KHR_fragment_shading_rate on gfx10.3 and never sets the bit (Mesa `ac_descriptors.c` builds CB_COLORn_ATTRIB3
    // without it; `radv_cmd_buffer.c` sets the rate through PA_CL_VRS_CNTL and DB_VRS_OVERRIDE_CNTL); the sibling field
    // PA_CL_VRS_CNTL.CMASK_RATE_HINT_FORCE_ZERO (Mesa `gfx103.json`) shows the hint lives in the CMASK, and a written slot with a CMASK is
    // `target_cmask_fmask_unmodeled`. Rendering at the rate the game asks for is the rate registers' own rows (`vrs_unsupported`, below);
    // setting a rate for the hint would ask for one the game did not. Cost: one compare fewer.
    // CB_COLORn_VIEW (Mesa `gfx103.json`): SLICE_START bits 12:0, SLICE_MAX bits 25:13 (0..8191), MIP_LEVEL bits 29:26; bits 31:30 are no
    // field and `images::color_view_slices` reads nothing from them. Every SLICE_MAX the field holds is the array layers the slot renders to
    // (Vulkan: VkImageSubresourceRange layerCount); the layer count that the device's image cannot hold is the device's own limit, named when
    // the image is asked for (Vulkan, Image Creation Limits: "VkImageFormatProperties::maxArrayLayers is VkPhysicalDeviceLimits::maxImageArrayLayers";
    // `images::create` refuses it as `image_over_limit`), so this decode no longer refuses a SLICE_MAX of 2048 or more by a name of its own.
    // The fields below name no Vulkan state and no source defines them on a written slot (rows of round R6b, `FIELDS`). Per written slot
    // a dozen word reads and compares, all at state decode.
    // CB_COLORn_INFO (Mesa `gfx103.json`): BLEND_OPT_DONT_RD_DST 22:20 and BLEND_OPT_DISCARD_PIXEL 25:23 (enum BlendOpt:
    // 0 FORCE_OPT_AUTO, 1 FORCE_OPT_DISABLE, 2 to 7 FORCE_OPT_ENABLE_IF_SRC_*), DCC_ENABLE 28, NBC_TILING 31.
    // SIMPLE_FLOAT (bit 17) 0 and 1 are both taken, and BLEND_BYPASS (bit 16) is the draw's blend rule for the slot: `targetstate`.
    // covcb2b: a value of 2 to 7 is a speed hint the card may take; it is taken exactly where `tables::blend_opt_holds` shows it changes no
    // result under the blend equation of the draw, and refused by name where it is not consistent with it (`blend_opt_consistent`).
    if ((info >> 20) & 7 >= 2 || (info >> 23) & 7 >= 2) && !blend_opt_consistent(regs, n, info) {
        refuse(refusal::TARGET_BLEND_OPT_FORCED)?;
    }
    if info >> 31 != 0 {
        refuse(refusal::TARGET_NBC_TILING_UNMODELED)?;
    }
    // DCC_ENABLE with a lossy precision (CB_COLORn_DCC_CONTROL LOSSY_RGB_PRECISION bits 13:10, LOSSY_ALPHA_PRECISION bits 17:14, Mesa `gfx103.json`) is no
    // refusal (covcb2m, rows ctx-1036 and ctx-1037, every value 0 to 15 of each): the lossy encoder is a storage artifact of the card's DCC and AMD's
    // drivers never program it (Mesa `ac_descriptors.c` builds the gfx10 cb_dcc_control without it); a Vulkan image holds exactly the colour written
    // (Vulkan, Fragment Operations / format conversion), so the native image stores exact colour, as it does for DCC off. Imitating the encoder is
    // not native. The census line is `target_dcc_lossy_exact` (`images::note_dcc_lossy`).
    // CB_COLORn_PITCH.TILE_MAX bits 10:0 and CB_COLORn_SLICE.TILE_MAX bits 21:0.
    if ctx(regs, 0x28C64 + 0x3C * n) & 0x7FF != 0 || ctx(regs, 0x28C68 + 0x3C * n) & 0x3F_FFFF != 0 {
        refuse(refusal::TARGET_PITCH_SLICE_UNMODELED)?;
    }
    // SX_MRTn_BLEND_OPT: the six named option fields (bits 2:0, 6:4, 10:8, 18:16, 22:20, 26:24); SX_BLEND_OPT_EPSILON: slot n's nibble.
    if ctx(regs, 0x28760 + 4 * n) & 0x0777_0777 != 0 || (ctx(regs, 0x28758) >> (4 * n)) & 0xF != 0 {
        refuse(refusal::SX_BLEND_OPT_UNMODELED)?;
    }
    Ok(())
}

/// How the depth and stencil tests are ordered against a pixel program, from DB_SHADER_CONTROL's Z_ORDER (bits 5:4), EXEC_ON_HIER_FAIL (9),
/// DEPTH_BEFORE_SHADER (12) and the program's own exports (rows ctx-0499 and ctx-0503, round cgimgpsorder over round R6c).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum PsOrder {
    /// The program writes no memory: no order of the tests can be seen in what is drawn, so the program declares nothing.
    Unseen,
    /// DEPTH_BEFORE_SHADER: EarlyFragmentTests (`Spec::early_tests`, the game's own bit).
    ByGame,
    /// LATE_Z (0) or RE_Z (2), or EXEC_ON_HIER_FAIL set: the program runs for every fragment and the tests follow it, which is Vulkan's default
    /// order for a program that writes to storage resources. Declares nothing; exact.
    Late,
    /// EARLY_Z_THEN_LATE_Z (1) or EARLY_Z_THEN_RE_Z (3), EXEC_ON_HIER_FAIL clear: a fragment that fails the depth or stencil test runs no
    /// stores. `EarlyAndLateFragmentTestsAMD`, on a device that offers it: exact (the early test culls the program, the late test follows).
    EarlyAndLate,
    /// The same order, no EarlyAndLate offer, and the program cannot change the late test (KILL_ENABLE, COVERAGE_TO_MASK_ENABLE and
    /// MASK_EXPORT_ENABLE clear, no depth or stencil export): `EarlyFragmentTests` gives the same fragments the stores. Exact.
    EarlyOnly,
    /// The same order, and neither form above: late tests (the Vulkan default); a fragment that fails the early test runs its stores
    /// (census `ps_store_late_fallback`). Best evidence, counted.
    LateFallback,
}

/// The order of the tests against the program, from the program's DB_SHADER_CONTROL word, whether the program writes memory
/// (`rdna::translate::writes_memory`) and whether the device offers EarlyAndLateFragmentTests (`offer_modes::Modes::early_and_late`). A few
/// bit tests, at store build and once per pixel stage in the stage decode; per draw only for a program that writes memory (`ps_draw_of`).
///
/// Sources (saved under the coverage public folder, `r6c/`):
/// * Mesa `si_state_shaders.cpp`, the table above the DB_SHADER_CONTROL setup: (early Z/S, writes_mem) 1b false false: Z_ORDER EarlyZ_Then_LateZ,
///   EXEC_ON_HIER_FAIL 0, EXEC_ON_NOOP 0; 2 false true: LateZ, 1, 0; 3 true false: EarlyZ_Then_LateZ, 0, 0; 4 true true: EarlyZ_Then_LateZ, 0, 1.
///   "In cases 3 and 4, HW will force Z_ORDER to EarlyZ regardless of what's set in the register. In case 2, NOOP_CULL is a don't care field. In
///   case 2, 3 and 4, ReZ doesn't make sense." AMD's driver gives a program that writes memory and has no early test the late order with
///   EXEC_ON_HIER_FAIL set (case 2), because EARLY_Z_THEN_LATE_Z drops the writes of the fragments the early test rejects. Enum ZOrder: LATE_Z 0,
///   EARLY_Z_THEN_LATE_Z 1, RE_Z 2, EARLY_Z_THEN_RE_Z 3.
/// * PAL `gfx9GraphicsPipeline.cpp` `PsAllowsPunchout` reads EXEC_ON_HIER_FAIL, EXEC_ON_NOOP and Z_ORDER together: the depth block punches out
///   a pixel stage only for EXEC_ON_HIER_FAIL 0 and Z_ORDER EARLY_Z_THEN_LATE_Z.
/// * Vulkan, Fragment Operations (`fragops.txt`): "A fragment shader must not be executed if a fragment operation that executes before fragment
///   shading discards the fragment"; it "may not be executed" when a later operation discards the fragment only if "the shader either declares
///   EarlyAndLateFragmentTestsAMD or EarlyAndLateFragmentTestsEXT or does not write to any storage resources", so a program that writes memory
///   and declares neither runs for every fragment and the tests follow it (the late order); with EarlyAndLateFragmentTests and no
///   DepthReplacing or StencilRefReplacingEXT "fragment shading and multisample coverage operations are instead performed after sample
///   counting" and the late test still runs; with EarlyFragmentTests the tests are performed before fragment shading.
///
/// The rule: DEPTH_BEFORE_SHADER set: early tests, Z_ORDER ignored (Mesa, cases 3 and 4). Z_ORDER LATE_Z or RE_Z, or EXEC_ON_HIER_FAIL set: the
/// late order. Z_ORDER 1 or 3 with EXEC_ON_HIER_FAIL clear: the early-then-late order, by the first form that gives it: EarlyAndLate where the
/// device offers it and the program exports no depth or stencil (`DepthReplacing` and `StencilRefReplacingEXT` take the early test away, and
/// the translation refuses to declare with them); else EarlyFragmentTests where the program cannot change the late test; else the late order.
pub(in crate::gpu) fn ps_order(shader: u32, writes_memory: bool, early_and_late: bool) -> PsOrder {
    if !writes_memory {
        return PsOrder::Unseen;
    }
    if shader & (1 << 12) != 0 {
        return PsOrder::ByGame;
    }
    let z_order = (shader >> 4) & 3;
    if shader & (1 << 9) != 0 || z_order == 0 || z_order == 2 {
        return PsOrder::Late;
    }
    // Z_EXPORT_ENABLE, STENCIL_TEST_VAL_EXPORT_ENABLE, STENCIL_OP_VAL_EXPORT_ENABLE (bits 0 to 2): no early test against such a program.
    if shader & 7 != 0 {
        return PsOrder::LateFallback;
    }
    if early_and_late {
        PsOrder::EarlyAndLate
    // KILL_ENABLE (6), COVERAGE_TO_MASK_ENABLE (7), MASK_EXPORT_ENABLE (8): the program can drop a fragment the early test passed.
    } else if shader & 0x1C0 == 0 {
        PsOrder::EarlyOnly
    } else {
        PsOrder::LateFallback
    }
}

/// The declaration a pixel program carries in its spec (`Spec::tests_declare`) for the order of the tests, from the program and the draw's
/// DB_SHADER_CONTROL word alone, so that one program has one form whatever the draw binds (the store's key holds it, and the stage decode and the
/// store builder both make it here): `ps_order`'s form. The part that depends on the draw (an alpha to mask that can change a depth or stencil write
/// under the early form, no consumer for the program) is the draw's own (`ps_draw_of`), never a second form of the program.
pub(in crate::gpu) fn tests_declare_of(shader: u32, writes_memory: bool, early_and_late: bool) -> rdna::translate::TestsDeclare {
    use rdna::translate::TestsDeclare;
    match ps_order(shader, writes_memory, early_and_late) {
        PsOrder::EarlyAndLate => TestsDeclare::EarlyAndLateFragmentTests,
        PsOrder::EarlyOnly => TestsDeclare::EarlyFragmentTests,
        PsOrder::Unseen | PsOrder::ByGame | PsOrder::Late | PsOrder::LateFallback => TestsDeclare::Nothing,
    }
}

/// The census rows of the pixel order (counts of draws, never refusals, `images::NativeImages::census_names`), the draw's own call
/// `ImageStore::note_ps_order(row)`: `EARLY_LATE` the early-then-late order the program carries exactly, `LATE_FALLBACK` the same order given by
/// late tests, `NO_STAGE` a draw built with no fragment stage, `EARLY_ALPHA_TO_MASK` a draw under EarlyFragmentTests whose alpha to mask can change
/// a depth or stencil write; then, from `SPLIT`, one row for each draw whose pixel program writes memory, split by Z_ORDER, EXEC_ON_HIER_FAIL and
/// EXEC_ON_NOOP (`ps_split_row`, the draws with DEPTH_BEFORE_SHADER set in the last).
pub(in crate::gpu) mod ps_rows {
    pub const EARLY_LATE: usize = 0;
    pub const LATE_FALLBACK: usize = 1;
    pub const NO_STAGE: usize = 2;
    pub const EARLY_ALPHA_TO_MASK: usize = 3;
    pub const SPLIT: usize = 4;
    /// The last split row is DEPTH_BEFORE_SHADER; the row after it counts the draws whose DEPTH_BEFORE_SHADER word also exports depth or stencil.
    pub const DEPTH_BEFORE_SHADER_SPLIT: usize = SPLIT + 16;
    pub const EXPORT_INERT_EARLY: usize = SPLIT + 17;
    /// Draws whose primitive ordered pixel shading uses the pixel interlock.
    pub const OVERLAP_INTERLOCK: usize = SPLIT + 18;
    pub const COUNT: usize = SPLIT + 19;
    /// The rows' names; the first three are printed whenever the census asks, the others when counted.
    pub const NAMES: [&str; COUNT] = [
        "ps_store_early_late", "ps_store_late_fallback", "ps_noop_no_fragment_stage", "ps_store_early_alpha_to_mask",
        "ps_mem_z0_hier0_noop0", "ps_mem_z0_hier0_noop1", "ps_mem_z0_hier1_noop0", "ps_mem_z0_hier1_noop1",
        "ps_mem_z1_hier0_noop0", "ps_mem_z1_hier0_noop1", "ps_mem_z1_hier1_noop0", "ps_mem_z1_hier1_noop1",
        "ps_mem_z2_hier0_noop0", "ps_mem_z2_hier0_noop1", "ps_mem_z2_hier1_noop0", "ps_mem_z2_hier1_noop1",
        "ps_mem_z3_hier0_noop0", "ps_mem_z3_hier0_noop1", "ps_mem_z3_hier1_noop0", "ps_mem_z3_hier1_noop1",
        "ps_mem_depth_before_shader", "ps_export_inert_early", "ps_overlap_interlock",
    ];
}

/// DB_SHADER_CONTROL, including the packet admission fields for primitive ordered pixel shading.
pub(super) const DB_SHADER_CONTROL: u32 = 0x2880C;

/// The fragment order requested by DB_SHADER_CONTROL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PopsRequest {
    Off,
    Required,
}

/// The fragment order admitted for a draw on this device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum PopsForm {
    Off,
    Interlock,
}

/// AMD's gc_10_3_0_sh_mask.h gives bits 16, 17 and 22:20. RDNA 2 ISA §3.12.2 describes the collision
/// inputs (the collision VGPR's DidOverlap bit) and S_ENDPGM_ORDERED_PS_DONE signals completion of the critical section.
/// Second pass (covdbs2, rows 81 and 82). EXEC_IF_OVERLAPPED picks when an overlapped wave launches; the ordered
/// sections stay in primitive order either way, which Vulkan's PixelInterlockOrderedEXT gives for every overlap of the pixel
/// (best evidence, named `exec_if_overlapped_is_launch_timing`: the RDNA2 ISA collision text; no source gives it another result), so the bit beside the
/// ordered shader is the same ordered form. Mesa RADV sets PRIMITIVE_ORDERED_PIXEL_SHADER from the shader's POPS use and programs the sample
/// field as 0 for PixelInterlock or log2(samples) for SampleInterlock; the pixel interlock orders every overlap any sample granularity orders
/// (Vulkan, Fragment Operations, Interlocked Operations: "cover at least one sample in the same pixel"), so the encodings 5 to 7 are the same form
/// (best evidence, named `overlap_samples_are_granularity`). The device offer is the remaining stop (`ps_overlap_order_unoffered`).
///
/// EXEC_IF_OVERLAPPED (bit 17) is read as a run-anyway bit and changes nothing (best evidence, G391, named
/// `exec_if_overlapped_is_a_run_anyway_bit`; no AMD text defines it beyond the field name):
///  a. Vulkan "Fragment Shading" (Fragment Operations): a fragment shader must not run only when an earlier
///     fragment operation discards the fragment, and may be skipped only when a later primitive overwrites
///     all of its results. Every fragment that passes the tests runs the program or its results are invisible, so
///     the Vulkan result is the result of a bit that can only add runs of that kind, for both values.
///  b. "Overlap" is the POPS collision term of RDNA2 ISA 3.12.2 (DidOverlap, Overlapped WaveID); the bit sits with
///     PRIMITIVE_ORDERED_PIXEL_SHADER and the overlap sample count in gfx103.json.
///  c. The PC drivers get the ordered result on gfx10.3 without it: RADV programs only the ordered-pixel bit and the
///     sample field, PAL's register builder never sets it.
///  d. The game sets it beside EXEC_ON_HIER_FAIL and EXEC_ON_NOOP, the run-anyway bits RADV sets for a program that
///     writes memory.
/// With bit 16 the order is the interlock form exactly as with bit 16 alone.
pub(super) fn pops_request(shader: u32) -> Result<PopsRequest, &'static str> {
    pops_checks(shader, Err)
}

fn pops_checks(shader: u32, mut refuse: impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<PopsRequest, &'static str> {
    let ordered = shader & (1 << 16) != 0;
    if ordered && !admit_pops_samples(&mut rdna::seal::Evaluation::off(), (shader >> 20) & 7) {
        refuse(refusal::POPS_OVERLAP_SAMPLES_RESERVED)?;
    }
    Ok(if ordered { PopsRequest::Required } else { PopsRequest::Off })
}

/// POPS_OVERLAP_NUM_SAMPLES (22:20) is a three-bit field and every one of its eight encodings is the one ordered form (covdbs2 row 82).
#[inline]
const fn pops_samples_encoded(log2: u32) -> bool {
    log2 <= 7
}

#[inline]
fn pops_samples_supported<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, log2: u32) -> bool {
    rdna::decide!(P, evaluation, "draw.pops.samples.accept", pops_samples_encoded(log2))
}

#[inline]
fn admit_pops_samples<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, log2: u32) -> bool {
    let pass = pops_samples_supported(evaluation, log2);
    rdna::consume_decision!(P, evaluation, "draw.pops.samples.admission", pass)
}

pub(super) fn observe_pops(shader: u32, resolve: Option<bool>, pixel_interlock: impl FnOnce() -> bool, evidence: &mut super::issue::allwhy::Evidence) {
    let request = pops_checks(shader, |name| {
        evidence.failure(name);
        Ok(())
    }).expect("observation checks all fields");
    if request == PopsRequest::Required {
        match resolve {
            Some(true) => {}
            Some(false) => {
                if let Err(name) = request.resolve(pixel_interlock) { evidence.failure(name); }
            }
            None => evidence.unevaluated("pops_device_offer:cb_mode"),
        }
    }
}

impl PopsRequest {
    /// Vulkan, Fragment Operations, Interlocked Operations: PixelInterlockOrderedEXT orders interlocked
    /// operations by "rasterization order" for invocations that "cover at least one sample in the same pixel".
    /// This covers every same-sample overlap for every admitted sample count.
    pub(super) fn resolve(self, pixel_interlock: impl FnOnce() -> bool) -> Result<PopsForm, &'static str> {
        self.resolve_with::<false>(pixel_interlock, None)
    }

    pub(super) fn resolve_with<const REPORT: bool>(self, pixel_interlock: impl FnOnce() -> bool, visit: Option<&mut DrawVisit<'_>>) -> Result<PopsForm, &'static str> {
        match self {
            Self::Off => Ok(PopsForm::Off),
            Self::Required => {
                let offered = pixel_interlock();
                if REPORT && let Some(visit) = visit && let Some(mut evaluation) = visit.pops_interlock_evaluation(offered) {
                    return admit_pops_interlock(&mut evaluation, offered);
                }
                admit_pops_interlock(&mut rdna::seal::Evaluation::off(), offered)
            }
        }
    }
}

#[inline]
fn pops_interlock<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, offered: bool) -> Result<PopsForm, &'static str> {
    if offered {
        rdna::decide!(P, evaluation, "draw.pops.interlock.offered", Ok(PopsForm::Interlock))
    } else {
        rdna::decide!(P, evaluation, "draw.pops.interlock.unavailable", Err(refusal::PS_OVERLAP_ORDER_UNOFFERED))
    }
}

#[inline]
fn admit_pops_interlock<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, offered: bool) -> Result<PopsForm, &'static str> {
    let interlock = pops_interlock(evaluation, offered);
    rdna::consume_decision!(P, evaluation, "draw.pops.interlock.admission", interlock)
}

pub(in crate::gpu) fn pops_form(shader: u32, pixel_interlock: bool) -> Result<PopsForm, &'static str> {
    decide_pops_form(&mut rdna::seal::Evaluation::off(), shader, pixel_interlock)
}

#[inline]
pub(super) fn decide_pops_form<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, shader: u32, pixel_interlock: bool,
) -> Result<PopsForm, &'static str> {
    match pops_request(shader).and_then(|request| request.resolve(|| pixel_interlock)) {
        Ok(form) => rdna::decide!(P, evaluation, "translation.stage.pops_form.accepted", Ok(form)),
        Err(reason) => rdna::decide!(P, evaluation, "translation.stage.pops_form.refused", Err(reason)),
    }
}

/// PA_SC_SHADER_CONTROL at context register index 0x310.
pub(in crate::gpu) const PA_SC_SHADER_CONTROL: u32 = 0x28C40;

/// Check the particular draw's producer, including whether the register was written.
pub(in crate::gpu) fn pops_delivery(regs: &Regs, required: u32) -> Result<(), &'static str> {
    pops_delivery_check::<false>(regs, required).value
}

pub(super) fn pops_delivery_what_if(
    regs: &Regs, required: u32,
    key: &super::issue::seam::GraphicsKey, shader: Option<vk::ShaderEXT>,
    visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>,
) -> Result<(), &'static str> {
    use super::issue::allwhy::what_if::translation_seal;
    pops_delivery_with(regs, required, |control| {
        match shader {
            Some(shader) => translation_seal::delivery(visit.scope, visit.at, key, shader, required, control),
            None => rdna::translate::pops::check_delivery(required, control),
        }
    })
}

#[inline]
fn pops_delivery_with(regs: &Regs, required: u32, decide: impl FnOnce(u32) -> Result<(), &'static str>) -> Result<(), &'static str> {
    if required == 0 {
        return Ok(());
    }
    // An unknown producer word cannot establish delivery of a required input.
    if !regs.proven_addr(PA_SC_SHADER_CONTROL) {
        return Err(rdna::translate::pops::INPUT_UNAVAILABLE);
    }
    decide(ctx(regs, PA_SC_SHADER_CONTROL))
}

#[inline]
pub(super) fn pops_delivery_check<const OBSERVE: bool>(regs: &Regs, required: u32) -> super::draw::ProductionCheck<Result<(), &'static str>> {
    let result = pops_delivery_with(regs, required, |control| {
        rdna::translate::pops::check_delivery(required, control)
    });
    super::draw::ProductionCheck::new::<OBSERVE>("targets.rs::pops_delivery_check", result,
        |result| result.as_ref().map(|_| ()).map_err(|&name| name))
}

/// DEPTH_BEFORE_SHADER (bit 12) with Z_EXPORT_ENABLE, STENCIL_TEST_VAL_EXPORT_ENABLE or STENCIL_OP_VAL_EXPORT_ENABLE (bits 0 to 2): the console forces
/// early Z (radeonsi `si_state_shaders.cpp`: "HW will force Z_ORDER to EarlyZ regardless of what's set in the register"), so the export reaches no
/// test, and the translation keeps `EarlyFragmentTests` (`Spec::early_tests`, the game's own bit) beside `DepthReplacing` and
/// `StencilRefReplacingEXT`. A few bit tests per draw with a pixel stage; the census counts it (`ps_export_inert_early`).
pub(in crate::gpu) fn early_export_is_inert(shader: u32) -> bool {
    shader & (1 << 12) != 0 && shader & 7 != 0
}

/// The split row of a draw whose pixel program writes memory (`ps_rows::SPLIT` plus 4 times Z_ORDER, 2 times EXEC_ON_HIER_FAIL, EXEC_ON_NOOP;
/// the last for DEPTH_BEFORE_SHADER set).
pub(in crate::gpu) fn ps_split_row(shader: u32) -> usize {
    if shader & (1 << 12) != 0 {
        return ps_rows::DEPTH_BEFORE_SHADER_SPLIT;
    }
    ps_rows::SPLIT + ((shader >> 4) & 3) as usize * 4 + ((shader >> 9) & 1) as usize * 2 + ((shader >> 10) & 1) as usize
}

/// What the draw does with its pixel stage (`ps_draw_of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct PsDraw {
    /// No consumer of the pixel program (`ps_no_consumer`): the draw is built with no fragment stage.
    pub no_stage: bool,
    /// The order of the tests against the program (`ps_order`); `Unseen` without a stage or a program that writes memory.
    pub order: PsOrder,
    /// The draw runs under EarlyFragmentTests and DB_ALPHA_TO_MASK can drop a sample after the early test while the draw writes depth or stencil.
    pub early_alpha_to_mask: bool,
}

/// DB_SHADER_CONTROL's EXEC_ON_NOOP (bit 10) against the draw: with it clear and no consumer of the pixel program the depth block turns the
/// pixel stage off, with its memory writes. PAL `gfx9AbiToPipelineRegisters.h`: "Set EXEC_ON_NOOP to 1 to disallow the DB from turning off the
/// PS entirely ... Without this bit set, the DB will check the CB_TARGET_MASK and turn off the PS if no consumers of the shader are present."
/// A consumer is a written colour slot (CB_TARGET_MASK and CB_SHADER_MASK with the program's exports and SPI_SHADER_COL_FORMAT, `ColorSelect`,
/// `Targets::color_count`), a depth or stencil export (DB_SHADER_CONTROL bits 0 to 2), or a program that can change a depth or stencil write: the
/// draw writes depth or stencil and the program can kill (KILL_ENABLE, bit 6), export a coverage mask (COVERAGE_TO_MASK_ENABLE 7,
/// MASK_EXPORT_ENABLE 8) or the draw's alpha to mask is on (DB_ALPHA_TO_MASK bit 0). Vulkan defines a pipeline with no fragment shader (Fragment
/// Operations: the fragment shader stage is optional), which is the draw this gives. A few bit tests per draw with a pixel stage.
pub(in crate::gpu) fn ps_no_consumer(shader: u32, alpha_to_mask: u32, facts: &DsFacts, color_written: bool) -> bool {
    !pixel_invocation_check::<false>(shader, alpha_to_mask, facts, color_written).value
}

#[inline]
pub(super) fn pixel_invocation_check<const OBSERVE: bool>(
    shader: u32, alpha_to_mask: u32, facts: &DsFacts, color_written: bool,
) -> super::draw::ProductionCheck<bool> {
    let invoked = admit_pixel_invocation(&mut rdna::seal::Evaluation::off(), shader, alpha_to_mask, facts, color_written);
    super::draw::ProductionCheck::new::<OBSERVE>("targets.rs::pixel_invocation_check", invoked, |invoked| {
        if *invoked { Ok(()) } else { Err("pixel_stage_not_invoked") }
    })
}

#[inline]
fn pixel_invocation_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, shader: u32, alpha_to_mask: u32, facts: &DsFacts, color_written: bool,
) -> bool {
    if shader & (1 << 10) != 0 || color_written || shader & 7 != 0 {
        return rdna::decide!(P, evaluation, "draw.stage.pixel_invocation.consumer", true);
    }
    let changes_write = shader & 0x1C0 != 0 || super::drawstate::alpha_to_mask_on(alpha_to_mask, shader);
    if (facts.z_write || facts.s_write) && changes_write {
        rdna::decide!(P, evaluation, "draw.stage.pixel_invocation.changes_write", true)
    } else {
        rdna::decide!(P, evaluation, "draw.stage.pixel_invocation.off", false)
    }
}

#[inline]
pub(super) fn admit_pixel_invocation<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, shader: u32, alpha_to_mask: u32, facts: &DsFacts, color_written: bool,
) -> bool {
    let result = pixel_invocation_predicate(evaluation, shader, alpha_to_mask, facts, color_written);
    rdna::consume_decision!(P, evaluation, "draw.stage.pixel_invocation.consume", result)
}

/// The pixel stage of a draw (`PsDraw`): `writes_memory` is `StageIo::writes_memory` (None, a stage known only by its analysis: refused by name,
/// nothing of it runs, unless the draw has no stage anyway), `early_and_late` the device's offer. The draw's two inputs beyond the program's own
/// word are DB_ALPHA_TO_MASK and the decoded targets.
pub(in crate::gpu) fn ps_draw_of(regs: &Regs, facts: &DsFacts, t: &Targets, writes_memory: Option<bool>, early_and_late: bool) -> Result<PsDraw, &'static str> {
    ps_draw_of_check::<false>(regs, facts, t, writes_memory, early_and_late).value
}

#[inline]
pub(super) fn ps_draw_of_check<const OBSERVE: bool>(regs: &Regs, facts: &DsFacts, t: &Targets, writes_memory: Option<bool>, early_and_late: bool) -> super::draw::ProductionCheck<Result<PsDraw, &'static str>> {
    let result = admit_ps_draw(&mut rdna::seal::Evaluation::off(), regs, facts, t, writes_memory, early_and_late);
    super::draw::ProductionCheck::new::<OBSERVE>("targets.rs::ps_draw_of_check", result,
        |result| result.as_ref().map(|_| ()).map_err(|&name| name))
}

#[inline]
fn ps_draw_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, facts: &DsFacts, t: &Targets,
    writes_memory: Option<bool>, early_and_late: bool,
) -> Result<PsDraw, &'static str> {
    let (shader, alpha_to_mask) = (ctx(regs, 0x2880C), ctx(regs, 0x28B70));
    if ps_no_consumer(shader, alpha_to_mask, facts, t.color_count() > 0) {
        // The draw recorder strips this stage before it reaches the execution check.
        return Ok(PsDraw { no_stage: true, order: PsOrder::Unseen, early_alpha_to_mask: false });
    }
    let Some(writes_memory) = writes_memory else {
        return rdna::decide!(P, evaluation, "draw.state.pixel_execution.writes_unknown",
            Err(refusal::PIXEL_WRITES_MEMORY_UNKNOWN));
    };
    let order = ps_order(shader, writes_memory, early_and_late);
    let early_alpha_to_mask = order == PsOrder::EarlyOnly && (facts.z_write || facts.s_write) && super::drawstate::alpha_to_mask_on(alpha_to_mask, shader);
    rdna::decide!(P, evaluation, "draw.state.pixel_execution.invoked",
        Ok(PsDraw { no_stage: false, order, early_alpha_to_mask }))
}

#[inline]
pub(super) fn admit_ps_draw<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, facts: &DsFacts, t: &Targets,
    writes_memory: Option<bool>, early_and_late: bool,
) -> Result<PsDraw, &'static str> {
    let result = ps_draw_predicate(evaluation, regs, facts, t, writes_memory, early_and_late);
    rdna::consume_decision!(P, evaluation, "draw.state.pixel_execution.consume", result)
}

/// The depth and stencil decision of a draw from its own registers, as `decode` makes it (`depth_of`: the planes the surface registers
/// bind, `ds_regs`), without the surface: the facts `ps_draw_of` reads, for a caller that has no `Targets`. A few register reads.
pub(in crate::gpu) fn ds_facts_of(regs: &Regs) -> DsFacts {
    let (zfmt, stencil) = (ctx(regs, 0x28040) & 3, ctx(regs, 0x28044) & 1 != 0);
    ds_regs(regs, zfmt != 0, stencil).facts()
}

/// The state fields of a draw (not of one surface) that no native draw can express, refused by name once per draw: one read each of
/// CB_COLOR_CONTROL, SX_PS_DOWNCONVERT, CB_COVERAGE_OUT_CONTROL, DB_DEPTH_CONTROL, DB_SHADER_CONTROL, DB_VRS_OVERRIDE_CNTL and, with a
/// plane bound, DB_Z_INFO, DB_STENCIL_INFO and DB_HTILE_SURFACE. `colors` are the written slots, `facts` the depth decision.
#[inline]
fn draw_fields(regs: &Regs, colors: &[Option<ColorTarget>; MAX_COLOR], facts: &DsFacts, log2: u32) -> Result<(), &'static str> {
    draw_fields_into(regs, colors, facts, Some(log2), Err)
}

/// The reserved depth and stencil register fields (Mesa `gfx10.json`, `gfx103.json` RESERVED_FIELD_n), one census slot each, in this order.
const DB_RESERVED_NAMES: [&str; 8] = ["DB_Z_INFO[15:13]", "DB_STENCIL_INFO[15:13]", "DB_HTILE_SURFACE[0]", "DB_HTILE_SURFACE[2]", "DB_HTILE_SURFACE[3]", "DB_HTILE_SURFACE[9:4]", "DB_HTILE_SURFACE[15:10]", "DB_HTILE_SURFACE[17]"];
static DB_RESERVED_SEEN: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Which of the eight reserved fields (in `DB_RESERVED_NAMES` order) the three words set.
fn reserved_hits(zinfo: u32, sinfo: u32, htile: u32) -> [bool; 8] {
    let masks = [(zinfo, 0xE000u32), (sinfo, 0xE000), (htile, 1 << 0), (htile, 1 << 2), (htile, 1 << 3), (htile, 0x3F0), (htile, 0xFC00), (htile, 1 << 17)];
    masks.map(|(word, mask)| word & mask != 0)
}

/// Counts the reserved fields a bound plane's words set (one relaxed add per set field; cold: a game that sets none never reaches it).
#[cold]
#[inline(never)]
fn note_db_reserved(zinfo: u32, sinfo: u32, htile: u32) {
    for (i, hit) in reserved_hits(zinfo, sinfo, htile).into_iter().enumerate() {
        if hit {
            DB_RESERVED_SEEN[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// The census row of the reserved fields: `db_reserved_field_seen=0`, or the fields and their counts.
pub(in crate::gpu) fn db_reserved_seen_row() -> String {
    let seen: Vec<String> = DB_RESERVED_NAMES.iter().zip(DB_RESERVED_SEEN.iter())
        .filter_map(|(n, c)| { let c = c.load(std::sync::atomic::Ordering::Relaxed); (c != 0).then(|| format!("{n}:{c}")) }).collect();
    if seen.is_empty() { " db_reserved_field_seen=0".to_string() } else { format!(" db_reserved_field_seen={}", seen.join(",")) }
}

fn draw_fields_into(regs: &Regs, colors: &[Option<ColorTarget>; MAX_COLOR], facts: &DsFacts, log2: Option<u32>, mut refuse: impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<(), &'static str> {
    let any_color = colors.iter().any(Option::is_some);
    if any_color {
        // CB_COLOR_CONTROL.DEGAMMA_ENABLE (bit 3) is not a refusal any more: `degamma_info` decodes the slot's number type (covcb2b).
        if ctx(regs, 0x28428) & 1 != 0 {
            refuse(refusal::COVERAGE_OUT_UNSUPPORTED)?;
        }
        let down = ctx(regs, 0x28754);
        if down != 0 && colors.iter().flatten().any(|c| (down >> (4 * c.slot as u32)) & 0xF != 0) {
            refuse(refusal::SX_DOWNCONVERT_UNSUPPORTED)?;
        }
        // A colour write that depends on the depth or stencil result. Vulkan, Fragment Operations: "If a fragment operation results in
        // all bits of the coverage mask being 0, the fragment is discarded, and no further operations are performed", so a fragment
        // that fails a test writes no colour and ENABLE_COLOR_WRITES_ON_DEPTH_FAIL (bit 30) has no form; the same holds for
        // DISABLE_COLOR_WRITES_ON_DEPTH_PASS (bit 31) turning a passed fragment's colour write off. Field names and bits: Mesa
        // `gfx103.json` type DB_DEPTH_CONTROL.
        // Bit 31 alone (no colour on a pass, none on a fail) is a killed colour (`ColorSelect::of`), so no slot is written here; bit 30 is the refusal.
        // Second pass (covdbs2 rows 68 and 69): `depth_block::depth_result_form` is the draw state that gives the colour of a failing fragment; a draw it has
        // no form for is the named refusal. (The split of a program that writes memory is refused with the draw's stages, `draw::decode_draw_faces`.)
        if let Err(name) = depth_block::depth_result_form(ctx(regs, 0x28800), facts.z_test, facts.z_write, facts.s_test, facts.has_z) {
            refuse(name)?;
        }
    }
    let shader = ctx(regs, 0x2880C);
    // Check register encodings here. Draw admission checks the device offer.
    if let Err(name) = pops_request(shader) { refuse(name)?; }
    // PRE_SHADER_DEPTH_COVERAGE_ENABLE (bit 23) changes the one value a pixel program can see of it: the coverage input (SAMPLE_COVERAGE, bit 14 of
    // SPI_PS_INPUT_ENA and SPI_PS_INPUT_ADDR, the delivery the translation reads). RADV writes it from the SPIR-V PostDepthCoverage mode (`radv_shader_graphics.c`),
    // the input's coverage taken after the early depth test. A program that does not receive the coverage has nothing the bit changes: handled for both values;
    // one that does needs PostDepthCoverage (VK_EXT_post_depth_coverage) in a translated form this draw state does not give: refused.
    // Second pass (covdbs2, row 83): with the tests early (DEPTH_BEFORE_SHADER, bit 12) a multisampled draw is the second form that declares
    // `PostDepthCoverage` (`draw/dbforms.rs`) and a one-sample draw is the same draw with the bit either way; late tests stay refused.
    if shader & (1 << 23) != 0 && shader & (1 << 12) == 0 && (ctx(regs, 0x286CC) | ctx(regs, 0x286D0)) & (1 << 14) != 0 {
        refuse(refusal::POST_DEPTH_COVERAGE_UNSUPPORTED)?;
    }
    // Rows of round R6b. DB_SHADER_CONTROL (Mesa `gfx103.json`):
    // CONSERVATIVE_Z_EXPORT bits 14:13 (enum ConservativeZExport: 0 EXPORT_ANY_Z, 1 EXPORT_LESS_THAN_Z, 2 EXPORT_GREATER_THAN_Z, 3 EXPORT_RESERVED),
    // ALPHA_TO_MASK_DISABLE bit 11; DB_RENDER_OVERRIDE bit 10 (FORCE_COLOR_KILL), DB_RENDER_OVERRIDE2 bit 7 (DISABLE_COLOR_ON_VALIDATION).
    // (EXEC_ON_HIER_FAIL bit 9 and DB_RENDER_OVERRIDE bit 6, FORCE_SHADER_Z_ORDER, are `ps_order`'s: the first picks the late order, the second is a
    // hint PAL derives from Z_ORDER.)
    // Values 1 and 2 of CONSERVATIVE_Z_EXPORT are a promise about the exported depth, as Vulkan's DepthLess and DepthGreater are: Vulkan,
    // Fragment Operations: with those modes "the implementation may perform depth bounds test before fragment shading and perform an
    // additional depth test immediately after that using the interpolated depth value", an extra test that leaves the result alone.
    let (over, over2) = (ctx(regs, 0x2800C), ctx(regs, 0x28010));
    // Second pass (covdbs2, row 78): the enum qualifies the depth the program exports (DB_SHADER_CONTROL.Z_EXPORT_ENABLE, bit 0) for the depth test
    // that compares it: with no export, or no depth test to compare it in, every value names nothing (best evidence, named `conservative_z_qualifies_export`).
    if (shader >> 13) & 3 == 3 && shader & 1 != 0 && facts.z_test {
        refuse(refusal::CONSERVATIVE_Z_EXPORT_RESERVED)?;
    }
    // ALPHA_TO_MASK_DISABLE (bit 11) is no refusal: with or without the enable it is "no alpha to mask", `drawstate::alpha_to_mask_on`.
    // A killed colour (FORCE_COLOR_KILL, DB_DEPTH_CONTROL bit 31 alone, rows 27 and 69) writes no slot (`ColorSelect::of`): every write mask is 0, the path a zero
    // CB_TARGET_MASK nibble takes. Second pass (covdbs2): the pixel stage then runs exactly when EXEC_ON_NOOP says it does (RADV `radv_shader_graphics.c` sets
    // EXEC_ON_NOOP from `writes_memory`, so a program with another consumer keeps its stage and a program with none is exact either way: best evidence, named
    // `kill_is_noop`), which `invoked` already decides for a draw with no colour slot. No refusal.
    let dctl = ctx(regs, 0x28800);
    let killed = depth_block::color_killed(dctl, over, || facts.z_test || facts.s_test);
    let alpha_to_mask = ctx(regs, 0x28B70);
    let invoked = |color: bool| admit_pixel_invocation(&mut rdna::seal::Evaluation::off(), shader, alpha_to_mask, facts, color);
    // Third pass (covdbs3, row 47): DISABLE_COLOR_ON_VALIDATION stays refused with a colour slot. The sources that name the field: Mesa `gfx103.json` and AMD
    // `gc_10_3_0_sh_mask.h` (bit 7 of DB_RENDER_OVERRIDE2, no description), radeonsi `si_state.c` (the whole page text searched in four parts: no write of the field; only
    // `R_02800C_DB_RENDER_OVERRIDE` is reset to 0 in the preamble and `si_emit_db_render_state` writes DB_RENDER_CONTROL and DB_RENDER_OVERRIDE2's other fields),
    // RADV `radv_cmd_buffer.c` and PAL `gfx9GraphicsPipeline.cpp` (no write). No text says what "validation" is or which colour it disables, so the PS5's result is
    // unknowable and no PC form exists for an unknown meaning. The saved frames set it in no draw: DB_RENDER_OVERRIDE2 (0x28010) is 0 in all 56892 draws and 36084
    // dispatches of the four saves scanned (`coverage/cmdscan-pair/regvals.tsv`), so the count of draws that set it is 0.
    if any_color && over2 & (1 << 7) != 0 {
        refuse(refusal::TARGET_COLOR_KILL_UNMODELED)?;
    }
    // DB_DFSM_CONTROL.PUNCHOUT_MODE FORCE_ON and RESERVED on a pixel stage that runs.
    if depth_block::dfsm_punchout_forced(ctx(regs, 0x28038), ctx(regs, 0x28C44), depth_block::ps_allows_punchout(ctx(regs, 0x2823C), shader)) && invoked(any_color || killed) {
        refuse(refusal::DFSM_PUNCHOUT_FORCED)?;
    }
    // DB_EQAA (0x28804): the one-sample rule admits the intersection hint with the EQAA fields clear.
    // The multisampled draw's settings are checked by `msaa::decide`.
    if log2 == Some(0) && (any_color || ctx(regs, 0x28040) & 3 != 0 || ctx(regs, 0x28044) & 1 != 0) {
        // OVERRASTERIZATION_AMOUNT (26:24) beside the conservative mode RADV writes it with (`pastate::conservative` requires the 4 of RADV's overestimate and underestimate
        // states, `radv_emit_msaa_state`) is that mode's companion word, served by Vulkan's conservative rasterization state; with no such mode it is refused as before.
        let eqaa = ctx(regs, 0x28804);
        let eqaa = if eqaa & (7 << 24) != 0 && super::pastate::conservative(regs).is_ok_and(|c| c != super::pastate::Conservative::Off) { eqaa & !(7 << 24) } else { eqaa };
        if let Err(name) = super::msaa::eqaa_single(eqaa) { refuse(name)?; }
    }
    if ctx(regs, 0x28064) & 7 != 0 {
        refuse(refusal::VRS_UNSUPPORTED)?;
    }
    // PA_CL_VRS_CNTL.HTILE_RATE_COMBINER_MODE (covdbz3, row ctx-0642): 5 to 7 have no meaning in any source, with or without a depth surface.
    let combiner = (ctx(regs, 0x28848) >> 6) & 7;
    if combiner > 4 {
        refuse(refusal::VRS_HTILE_COMBINER_RESERVED)?;
    }
    let (zinfo, sinfo) = (ctx(regs, 0x28040), ctx(regs, 0x28044));
    let (z_bound, s_bound) = (zinfo & 3 != 0, sinfo & 1 != 0);
    if z_bound || s_bound {
        // DB_Z_INFO NUM_SAMPLES (bits 3:2, a log2) of a bound depth plane is the rasterizer's, whether or not the draw attaches it (with a
        // one-sample rasterizer: the refusal of every count above one it always was).
        // Mesa `ac_init_gfx9_ds_surface` writes NUM_SAMPLES (log2 of the sample count) into DB_Z_INFO of every depth or stencil surface,
        // a stencil-only one included (the stencil plane has no sample field of its own), so it is the rasterizer's for either plane.
        if let Some(log2) = log2.filter(|_| z_bound || s_bound) {
            if let Err(name) = super::msaa::plane_samples(zinfo, log2) { refuse(name)?; }
        }
        // The fields Mesa `gfx10.json` and `gfx103.json` name RESERVED_FIELD_n define no value: DB_Z_INFO and DB_STENCIL_INFO 15:13
        // (mask 0xE000), DB_HTILE_SURFACE 0, 2, 3, 9:4, 15:10 and 17 (mask 0x2FFFD; bit 1 FULL_CACHE, 16 DST_OUTSIDE_ZERO_TO_ONE, 18
        // PIPE_ALIGNED and 20:19 VRS_HTILE_ENCODING have names). Linux `gc_10_3_0_sh_mask.h` masks agree. Best evidence (owner G391, no text
        // gives a reserved bit a meaning): a bit AMD's register text calls reserved has no effect the engine can model, so the draw runs as it
        // always did and the bit is counted by field in the `db_reserved_field_seen` census line, so a game that sets one shows in a boot.
        // Nothing reads the count to decide.
        if ((zinfo | sinfo) & 0xE000) | (ctx(regs, 0x28ABC) & 0x2_FFFD) != 0 {
            note_db_reserved(zinfo, sinfo, ctx(regs, 0x28ABC));
        }
        if let Some(name) = depth_block::hier_refusal(over, over2, shader, dctl, zinfo, sinfo, facts.z_test, facts.s_test) {
            refuse(name)?;
        }
        // PARTIALLY_RESIDENT (bit 12) with FAULT_BEHAVIOR (bits 10:9, Mesa `gfx103.json` enum DbPRTFaultBehavior 0 FAULT_ZERO, 1 FAULT_ONE, 2
        // FAULT_FAIL, 3 FAULT_PASS; PAL `gfx9_plus_merged_enum.h` types the field so and gives the four names, no result) acts only on a tile that is
        // not resident. The target image is made by the one creation every image has: a span that holds bytes the game has not mapped is made
        // sparse where the device offers it (route B) or dense with zero bytes under every non-resident span (route C), and a span with none is
        // plain (`images/create.rs`, `sparse/dense.rs`); Vulkan `residencyNonResidentStrict` reads a non-resident region "as if the resource was
        // populated with 0". So FAULT_ZERO (0) is what the image gives a missing page, and PARTIALLY_RESIDENT 0 or 1 makes the same image. Best
        // evidence (owner G391): FAULT_ONE reads one, FAULT_FAIL fails and FAULT_PASS passes the plane's test on a page that is not resident; covdbz4
        // gives the last two (and FAULT_ONE where its compare against one is constant) by cutting the draw over those pages.
        // covdbz3: the register's value is not what decides, the image is. A fault behaviour acts only on a tile that is not resident, and an
        // image the one creation made plain holds no non-resident byte (no sparse record, no dense record, no device-value layer), so for
        // such an image every FAULT_BEHAVIOR value gives the result the console gives (nothing is missing). The bind asks the image's route
        // (`images/prtfault.rs`: the draw is cut over the pages that are not resident); this gate reads nothing of it.
        // DB_HTILE_SURFACE.VRS_HTILE_ENCODING (bits 20:19) says how the HTILE holds a shading rate; that rate reaches a draw only through
        // PA_CL_VRS_CNTL.HTILE_RATE_COMBINER_MODE (bits 8:6, Mesa `gfx103.json` enum VRSCombinerModeSC, 0 = SC_VRS_COMB_MODE_PASSTHRU, which
        // keeps the incoming rate as Vulkan's VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR does, "combine(A, B) = A"). With the combiner at 0
        // (the value every covdbz2 draw has) the encoding feeds nothing, so every encoding draws at the rate the draw has
        // without the HTILE, full rate. The HTILE metadata of an encoding other than 0 keeps its unproven size (`htile_bind`), so no guest
        // HTILE word of one is read.
        // covdbz3: the combiner values. Mesa `gfx103.json` VRSCombinerModeSC names 0 PASSTHRU, 1 OVERRIDE, 2 MIN, 3 MAX, 4 SATURATE; 5 to 7 have
        // no name and no source gives them a meaning (`vrs_htile_combiner_reserved`). RADV `radv_cmd_buffer.c` (`radv_emit_fragment_shading_rate`)
        // writes the Vulkan combiner op of the pipeline-to-attachment stage (`combiner_ops[1]`) unchanged into this field, so field value v is
        // `VkFragmentShadingRateCombinerOpKHR` v (0 KEEP, 1 REPLACE, 2 MIN, 3 MAX, 4 MUL), and it states what a draw with no HTILE rate gets:
        // that a draw with no VRS attachment has rates expected to be 1x1 (min and replace of 1x1 give 1x1, max and keep give the draw's own
        // rate). The HTILE gives a rate only with HTILE on (DB_Z_INFO.TILE_SURFACE_ENABLE, bit 29; a stencil plane alone is
        // taken as possibly tiled) and an encoding of 1 (2BIT) or 2 (4BIT); a draw without one has H = 1x1, and the engine's draw rate A is
        // 1x1 when VGT_DRAW_PAYLOAD_CNTL.EN_VRS_RATE is clear and GE_VRS_RATE's otherwise (covdbz4: `shading_rate.rs`, the pipeline rate of the device
        // with the combiner folded in: MIN and OVERRIDE give 1x1, MAX, SATURATE and PASSTHRU the draw's own rate; best evidence, owner G391). A draw that does have an HTILE rate with a combiner other than PASSTHRU stays `vrs_unsupported`
        // (the rate attachment is not built); encoding 3 there is `vrs_htile_encoding_reserved`.
        // covdbz4: a draw that does have an HTILE rate (encoding 1 or 2) with a combiner other than PASSTHRU is drawn. The pass binds the rate as a
        // fragment shading rate attachment built on the device from the guest's HTILE (`images::vrsrate`: a gather of the HTILE dwords, a kernel,
        // one copy) and the combiner is the pipeline's second Vulkan combiner op (`direct::emit::Fsr`); where the device or the HTILE layout cannot give
        // the attachment the draw shades at the HTILE rate 1x1, never coarser than the console (`vrs_htile_rate_full`). Encoding 3 is reserved.
        let encoding = (ctx(regs, 0x28ABC) >> 19) & 3;
        if combiner != 0 && encoding == 3 && ((z_bound && zinfo & (1 << 29) != 0) || (s_bound && !z_bound)) {
            refuse(refusal::VRS_HTILE_ENCODING_RESERVED)?;
        }
        // DB_SRESULTS_COMPARE_STATE0 and 1, ENABLE bit 24.
        if (ctx(regs, 0x28AC0) | ctx(regs, 0x28AC4)) & (1 << 24) != 0 {
            refuse(refusal::DB_SRESULTS_COMPARE_UNMODELED)?;
        }
        // A written plane is read at DB_*_READ_BASE and written at DB_*_WRITE_BASE; the native attachment has one address.
        let word = |lo: u32, hi: u32| (ctx(regs, lo), ctx(regs, hi) & 0xFF);
        if (facts.z_write && word(0x28050, 0x28070) != word(0x28048, 0x28068)) || (facts.s_write && word(0x28054, 0x28074) != word(0x2804C, 0x2806C)) {
            refuse(refusal::DEPTH_WRITE_BASE_DIFFERS)?;
        }
    }
    Ok(())
}

/// CB_COLOR_CONTROL.DEGAMMA_ENABLE (bit 3) applied to a CB_COLORn_INFO word: the word with the number type the slot is decoded with.
/// Best evidence (owner G391), named, not a local copy (the AMD R6xx/R7xx 3D register reference is hosted outside amd.com; the lead asks the
/// owner to confirm the wording): CB_COLOR_CONTROL.DEGAMMA_ENABLE, "If true, then each UNORM format COLOR_8_8_8_8 MRT is treated as an SRGB format
/// instead. This affects both normal draw and resolve. This bit exists for compatibility with older architectures that did not have an SRGB
/// number type." (the bit is the same field of Mesa `gfx103.json` CB_COLOR_CONTROL). So with the bit set, FORMAT COLOR_8_8_8_8 (10) with
/// NUMBER_UNORM (0) is decoded as NUMBER_SRGB (6), whatever the swap; every other pair is unchanged. The pair (10, 6) is a Vulkan sRGB
/// attachment (`format_table::color_target`): Vulkan, Fragment Operations, Blending: "If the color attachment uses sRGB encoding, the R, G, and
/// B destination color values ... are linearized prior to their use in blending" and the result is encoded on the write, which is "treated as
/// an SRGB format" exactly. (The sRGB view of other formats is wider than the text and is not taken.) A logic op on the sRGB slot is
/// UNORM view with an sRGB-encoding pixel stage (`degamma_logic`, `slot_info`). Cost: two compares per written slot at state decode.
pub(in crate::gpu) fn degamma_info(color_control: u32, info: u32) -> u32 {
    if color_control & (1 << 3) != 0 && (info >> 2) & 31 == 10 && (info >> 8) & 7 == 0 { info | (6 << 8) } else { info }
}

/// The slot `n` of CB_COLOR_CONTROL.DEGAMMA_ENABLE beside a logic operation it takes (covcb2b2): an 8_8_8_8 UNORM slot, the bit set, a ROP3 that is a
/// logic operation (`drawstate::logic_op` Some), and the slot's CB_BLENDn_CONTROL.DISABLE_ROP3 (bit 31) clear. Vulkan applies no logic operation to
/// an sRGB attachment (Vulkan, Framebuffer, Logical operations), so the slot is a UNORM attachment of the same image (`slot_info` leaves its
/// NUMBER_TYPE) and the draw's pixel stage writes the colour sRGB encoded (`rdna::translate::AlphaFold::srgb`; the console converts the
/// colour to sRGB before the ROP: best evidence, named: the register's text "treated as an SRGB format ... affects both normal draw and
/// resolve", and the ROP operates on the stored bits of the format). Cost: a few compares and one table lookup per written slot at state decode.
pub(in crate::gpu) fn degamma_logic(regs: &Regs, n: u32, info: u32) -> bool {
    let control = ctx(regs, 0x28808);
    control & (1 << 3) != 0
        && (info >> 2) & 31 == 10
        && (info >> 8) & 7 == 0
        && ctx(regs, 0x28780 + 4 * n) & (1 << 31) == 0
        && matches!(super::drawstate::logic_op((control >> 16) & 0xFF), Ok(Some(_)))
}

/// `degamma_info` for slot `n` of the draw: the word with the number type the slot is decoded with (`degamma_logic`: UNORM, not sRGB, where the
/// slot takes a logic operation).
pub(in crate::gpu) fn slot_info(regs: &Regs, n: u32, info: u32) -> u32 {
    if degamma_logic(regs, n, info) { info } else { degamma_info(ctx(regs, 0x28808), info) }
}

/// Whether the two BLEND_OPT hints of slot `n` (`info` is its CB_COLORn_INFO) are consistent with the blend the draw makes: the equation of
/// CB_BLENDn_CONTROL with the FORCE_DST_ALPHA_1 substitution, the logic op of CB_COLOR_CONTROL, the blend constants and the slot's write mask
/// (CB_TARGET_MASK), judged by `tables::blend_opt_holds`. An equation or logic op that is itself refused is not judged here: its own refusal
/// comes later in the decode. Six register reads and the table rule, only for a slot whose field is 2 to 7.
fn blend_opt_consistent(regs: &Regs, n: u32, info: u32) -> bool {
    let control = ctx(regs, 0x28780 + 4 * n);
    let mask = ((ctx(regs, 0x28238) >> (4 * n)) & 0xF) as u8;
    let blends = control & (1 << 30) != 0 && !super::targetstate::slot_bypasses_blend(info);
    let mut eq = None;
    if blends {
        let Ok(mut e) = tables::blend_equation(control) else { return true };
        let attrib = ctx(regs, 0x28C74 + 0x3C * n);
        if attrib & super::drawstate::FORCE_DST_ALPHA_1 != 0 {
            let Ok(format) = tables::color_format((info >> 2) & 31, (slot_info(regs, n, info) >> 8) & 7, (info >> 11) & 3) else { return true };
            let constants = [0x28414, 0x28418, 0x2841C, 0x28420].map(|a| ctx(regs, a));
            // A fold of the pixel stage's export (covcb2b2, `forced_dst_alpha_plan`) is not judged against a hint: refused as not consistent.
            match super::drawstate::forced_dst_alpha_plan(e, format, attrib, mask, constants, n as usize) {
                Ok((forced, None)) => e = forced,
                Ok((_, Some(_))) => return false,
                Err(_) => return true,
            }
        }
        eq = Some(e);
    }
    let logic = control & (1 << 31) == 0 && !matches!(super::drawstate::logic_op((ctx(regs, 0x28808) >> 16) & 0xFF), Ok(None));
    let constants = [0x28414, 0x28418, 0x2841C, 0x28420].map(|a| ctx(regs, a));
    tables::blend_opt_holds(false, (info >> 20) & 7, eq, logic, constants, mask)
        && tables::blend_opt_holds(true, (info >> 23) & 7, eq, logic, constants, mask)
}

/// One colour slot from its registers (`log2`: the rasterizer's sample count): None when its format is 0 (no surface), else the target or the
/// refusal of a field of it.
fn color_slot(regs: &Regs, n: u32, log2: u32) -> Result<Option<ColorTarget>, &'static str> {
    let info = ctx(regs, 0x28C70 + 0x3C * n);
    let fmt = (info >> 2) & 0x1F;
    if fmt == 0 {
        return Ok(None);
    }
    // An ENDIAN that is no channel permutation of the format is the bind's refusal (`target_endian_unmapped`), as it always was: the decode
    // keeps the order of its COMP_SWAP and the bind stops it.
    let plan = super::images::format_table::color_plan_endian(fmt, (slot_info(regs, n, info) >> 8) & 7, (info >> 11) & 3, info & 3)
        .or_else(|why| if info & 3 != 0 { super::images::format_table::color_plan(fmt, (slot_info(regs, n, info) >> 8) & 7, (info >> 11) & 3) } else { Err(why) })
        .map_err(|_| refusal::COLOR_FORMAT_UNMAPPED)?;
    let (format, swz) = (plan.format, plan.swz);
    slot_fields(regs, n, log2)?;
    let a2 = ctx(regs, 0x28EC0 + 4 * n);
    let a3 = ctx(regs, 0x28EE0 + 4 * n);
    let (width, height) = color_extent(a2);
    let base = ((ctx(regs, 0x28C60 + 0x3C * n) as u64) << 8) | ((ctx(regs, 0x28E40 + 4 * n) as u64 & 0xFF) << 40);
    // The form (`images::color_form`): a volume's slices are z slices; a linear row's base holds SLICE_START as a byte offset, and no slice.
    let shape = super::images::color_form(info, ctx(regs, 0x28C6C + 0x3C * n), ctx(regs, 0x28C74 + 0x3C * n), a2, a3, base)
        .map_err(|why| super::images::color_target_spec(regs, n).err().unwrap_or(why))?;
    let view = super::images::color_target_view(shape.view, ctx(regs, 0x28C74 + 0x3C * n), a2, a3)
        // On refusal, keep the bind's precedence for a slot with more than one invalid field.
        .or_else(|why| Err(super::images::color_target_spec(regs, n).err().unwrap_or(why)))?;
    // MIP0_WIDTH and MIP0_HEIGHT are level 0 of the chain (PAL gfx9ColorTargetView.cpp: the base extent): the render area is the level's.
    let (width, height) = super::images::mip_extent(width, height, view.mip);
    Ok(Some(ColorTarget {
        slot: n as u8,
        base: shape.base,
        width,
        height,
        format,
        swz,
        sw_mode: (a3 >> 14) & 0x1F,
        slices: view.slices(),
        mip: view.mip,
        volume: shape.form == super::images::ColorForm::Volume,
    }))
}

/// CB_COLOR_CONTROL.MODE of a CB RESOLVE draw (the register database's CB_RESOLVE).
pub const CB_MODE_RESOLVE: u32 = 3;
pub(super) const CB_COLOR_CONTROL: u32 = 0x28808;

pub(super) fn cb_mode(regs: &Regs) -> u32 {
    (ctx(regs, CB_COLOR_CONTROL) >> 4) & 7
}

pub(super) fn is_cb_resolve_mode(mode: u32) -> bool {
    super::draw::resolve_route::<false>(mode, None)
}

fn color_extent(attrib2: u32) -> (u32, u32) {
    (((attrib2 >> 14) & 0x3FFF) + 1, (attrib2 & 0x3FFF) + 1)
}

const RESOLVE_SAMPLES: DrawRule = DrawRule::new("draw.resolve.source_samples", super::msaa::refusal::RESOLVE_FORM, REGISTERS);
const RESOLVE_EQAA: DrawRule = DrawRule::new("draw.resolve.source_fragments_match", refusal::TARGET_EQAA_UNMODELED, REGISTERS);
const RESOLVE_SHAPE: DrawRule = DrawRule::new("draw.resolve.pair_form", super::msaa::refusal::RESOLVE_FORM, "AMD radeonsi si_do_CB_resolve; VkRenderingAttachmentInfo");

// si_do_CB_resolve binds no depth or blending, writes all four channels of slot 1,
// and copies the source. Entries retain their order in the replay report.
const RESOLVE_CONTROLS: [(u32, u32, u32); 5] = [
    (0x28040, 3, 0), (0x28044, 1, 0), (0x28238, 0xf0, 0xf0),
    (0x28784, 1 << 30, 0), (CB_COLOR_CONTROL, 0xff0000, 0xcc0000),
];

#[inline]
fn resolve_samples_supported<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, fragments: u32) -> bool {
    if (1..=3).contains(&fragments) {
        rdna::decide!(P, evaluation, "draw.resolve.samples.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.resolve.samples.refuse", false)
    }
}

#[inline]
fn admit_resolve_samples_supported<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, fragments: u32) -> bool {
    let valid = resolve_samples_supported(evaluation, fragments);
    rdna::consume_decision!(P, evaluation, "draw.resolve.samples.admission", valid)
}

#[inline]
fn resolve_samples_match<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, samples: u32, fragments: u32) -> bool {
    if samples == fragments {
        rdna::decide!(P, evaluation, "draw.resolve.fragment_match.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.resolve.fragment_match.refuse", false)
    }
}

#[inline]
fn admit_resolve_samples_match<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, samples: u32, fragments: u32) -> bool {
    let valid = resolve_samples_match(evaluation, samples, fragments);
    rdna::consume_decision!(P, evaluation, "draw.resolve.fragment_match.admission", valid)
}

#[inline]
fn resolve_single_layer<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, (first, last): (u32, u32)) -> bool {
    if first == last {
        rdna::decide!(P, evaluation, "draw.resolve.single_layer.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.resolve.single_layer.refuse", false)
    }
}

#[inline]
fn admit_resolve_single_layer<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, slices: (u32, u32)) -> bool {
    let valid = resolve_single_layer(evaluation, slices);
    rdna::consume_decision!(P, evaluation, "draw.resolve.single_layer.admission", valid)
}

#[inline]
fn resolve_extent_matches<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, source: (u32, u32), dest: (u32, u32)) -> bool {
    if source == dest {
        rdna::decide!(P, evaluation, "draw.resolve.equal_extent.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.resolve.equal_extent.refuse", false)
    }
}

#[inline]
fn admit_resolve_extent_matches<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, source: (u32, u32), dest: (u32, u32)) -> bool {
    let valid = resolve_extent_matches(evaluation, source, dest);
    rdna::consume_decision!(P, evaluation, "draw.resolve.equal_extent.admission", valid)
}

#[inline]
fn resolve_control_matches<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, part: usize) -> bool {
    let (_, mask, required) = RESOLVE_CONTROLS[part];
    if word & mask == required {
        rdna::decide!(P, evaluation, "draw.resolve.control.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.resolve.control.refuse", false)
    }
}

#[inline]
fn admit_resolve_control_matches<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, part: usize) -> bool {
    let valid = resolve_control_matches(evaluation, word, part);
    rdna::consume_decision!(P, evaluation, "draw.resolve.control.admission", valid)
}

/// Inputs of resolve admission and setup before selecting view and metadata fields. The image
/// layout scan in images/target_spec.rs reads every slot's format, including unused MRTs.
pub(super) fn resolve_inputs() -> impl Iterator<Item = u32> {
    let control = [CB_COLOR_CONTROL, DB_SHADER_CONTROL, 0x28040, 0x28044, 0x28238, 0x28758, 0x28784];
    let colors = (0..2).flat_map(|slot| {
        let base = 0x28C60 + 0x3C * slot;
        [base + 4, base + 8, base + 0x14, base + 0x1C, base + 0x24,
            0x28760 + 4 * slot, 0x28E60 + 4 * slot, 0x28E80 + 4 * slot, 0x28EC0 + 4 * slot]
    });
    control.into_iter().chain(colors).chain((0..MAX_COLOR as u32).map(super::images::color_info_addr))
}

pub(super) fn resolve_dcc_inputs(slot: u32, primary: bool) -> impl Iterator<Item = u32> {
    let [lo, hi] = super::images::color_dcc_inputs(slot);
    let base = 0x28C60 + 0x3C * slot;
    [lo, hi].into_iter().chain([base + 0x18, base + 0x2C, base + 0x30].into_iter().filter(move |_| primary))
}

/// The surfaces of a CB RESOLVE draw (`msaa::ResolvePair`), from the one form of registers radeonsi writes for it (`si_do_CB_resolve`: two
/// colour buffers, the multisampled source in slot 0 and the one-sample destination in slot 1, the surface's full size, no blending, no depth plane).
/// Anything else is `msaa_resolve_form_unmodeled`; EQAA (more samples than fragments) the EQAA refusal. Vulkan's form of it is a render pass
/// resolve attachment (`PassViews::resolves`; the mode is `msaa::resolve_mode` of the format: AVERAGE, SAMPLE_ZERO for an integer one).
pub fn decode_resolve(regs: &Regs) -> Result<super::msaa::ResolvePair, &'static str> {
    use super::msaa::refusal as mr;
    let a0 = ctx(regs, 0x28C74);
    let (ns, nf) = ((a0 >> 12) & 7, (a0 >> 15) & 3);
    if !admit_resolve_samples_match(&mut rdna::seal::Evaluation::off(), ns, nf) {
        return Err(refusal::TARGET_EQAA_UNMODELED);
    }
    if !admit_resolve_samples_supported(&mut rdna::seal::Evaluation::off(), nf) {
        return Err(mr::RESOLVE_FORM);
    }
    let (Some(source), Some(dest)) = (color_slot(regs, 0, nf)?, color_slot(regs, 1, 0)?) else { return Err(mr::RESOLVE_FORM) };
    if source.format != dest.format
        || !admit_resolve_extent_matches(&mut rdna::seal::Evaluation::off(), (source.width, source.height), (dest.width, dest.height))
        || !admit_resolve_single_layer(&mut rdna::seal::Evaluation::off(), source.slices)
        || !admit_resolve_single_layer(&mut rdna::seal::Evaluation::off(), dest.slices)
        || !RESOLVE_CONTROLS.into_iter().enumerate().all(|(part, (addr, _, _))| admit_resolve_control_matches(&mut rdna::seal::Evaluation::off(), ctx(regs, addr), part))
    {
        return Err(mr::RESOLVE_FORM);
    }
    let mode = super::msaa::resolve_mode(super::drawstate::is_integer(source.format))?;
    Ok(super::msaa::ResolvePair { source, dest, samples: 1 << nf, mode })
}

pub(super) fn geometry_mode_supported(mode: u32) -> bool {
    geometry_mode_check::<false>(mode).value
}

#[inline]
pub(super) fn admit_geometry_color_mode<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32,
) -> bool {
    let result = geometry_mode_predicate(evaluation, mode);
    rdna::consume_decision!(P, evaluation, "draw.geometry.cb_mode.consume", result)
}

#[inline]
fn geometry_mode_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32,
) -> bool {
    if mode <= 1 {
        rdna::decide!(P, evaluation, "draw.geometry.cb_mode.supported", true)
    } else {
        rdna::decide!(P, evaluation, "draw.geometry.cb_mode.unsupported", false)
    }
}

#[inline]
pub(super) fn geometry_mode_check<const OBSERVE: bool>(mode: u32) -> super::draw::ProductionCheck<bool> {
    let supported = admit_geometry_color_mode(&mut rdna::seal::Evaluation::off(), mode);
    super::draw::ProductionCheck::new::<OBSERVE>("targets.rs::geometry_mode_check", supported, |supported| {
        if *supported { Ok(()) } else { Err(refusal::CB_MODE_UNSUPPORTED) }
    })
}

/// The colour slots a draw writes. `Ok(all None)`: colour is disabled (CB_COLOR_CONTROL.MODE 0) or no slot is
/// written.
fn colors_of(regs: &Regs, sel: ColorSelect, log2: u32) -> Result<[Option<ColorTarget>; MAX_COLOR], &'static str> {
    let mut out = [None; MAX_COLOR];
    let cb_mode = cb_mode(regs);
    if !geometry_mode_supported(cb_mode) {
        return Err(refusal::CB_MODE_UNSUPPORTED);
    }
    if cb_mode == 0 {
        return Ok(out);
    }
    for (i, slot) in out.iter_mut().enumerate() {
        if !sel.selects::<false>(i, None) {
            continue;
        }
        *slot = color_slot(regs, i as u32, log2)?;
    }
    // Two written slots on one surface and the same layers: the hole `color_slots_alias`. Slots on one base whose slice
    // ranges are disjoint render to different layers of one array image (the G-buffer: CB_COLORn_VIEW selects the
    // slice); `images::color_target_spec` sizes that image for every slice any slot on the base names.
    if colors_alias(&out) {
        return Err(refusal::COLOR_SLOTS_ALIAS);
    }
    Ok(out)
}

fn colors_alias(colors: &[Option<ColorTarget>; MAX_COLOR]) -> bool {
    for i in 0..MAX_COLOR {
        for j in i + 1..MAX_COLOR {
            if let (Some(a), Some(b)) = (colors[i], colors[j]) {
                let layers_of_one_array = (a.format, a.width, a.height, a.sw_mode) == (b.format, b.width, b.height, b.sw_mode) && (a.slices.1 < b.slices.0 || b.slices.1 < a.slices.0);
                // Two levels of one chain are two subresources: they never alias (Vulkan image subresources are (level, layer)).
                if a.base == b.base && a.mip == b.mip && !layers_of_one_array {
                    return true;
                }
            }
        }
    }
    false
}


/// The depth and stencil surface, when the draw tests or writes one of its aspects.
fn depth_of(regs: &Regs, modes: &Modes) -> Result<(Option<DepthTarget>, DsFacts), &'static str> {
    depth_of_with::<false>(regs, modes, None)
}

fn depth_of_with<const REPORT: bool>(regs: &Regs, modes: &Modes, visit: Option<&mut DrawVisit<'_>>) -> Result<(Option<DepthTarget>, DsFacts), &'static str> {
    if REPORT && let Some(visit) = visit {
        let result = if let Some(mut evaluation) = visit.evaluation(DEPTH_FORM_ROW, "assume_depth_attachment", "db_register_form",
            rdna::seal::Provenance::Premise { missing: "the draw reaches depth/stencil attachment assembly",
                preserved: "proved DB registers and the device's stencil-export mode" },
            u64::from(modes.stencil_export), "depth_attachment_form") {
            admit_depth_attachment(&mut evaluation, regs, modes)
        } else {
            admit_depth_attachment(&mut rdna::seal::Evaluation::off(), regs, modes)
        };
        visit.named(DEPTH_FORM, 8, DrawOutcome::Exact(result.is_ok()), None, result.as_ref().err().copied().unwrap_or("-"));
        return result;
    }
    admit_depth_attachment(&mut rdna::seal::Evaluation::off(), regs, modes)
}

pub(super) const DEPTH_FORM_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey { family: "wifdraw",
    owner: "targets.rs::depth_of", check: "draw.depth.attachment_form", part: "predicate part",
    prerequisite: "depth attachment required with register proof" };

#[inline(always)]
pub(super) fn admit_depth_attachment<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    regs: &Regs, modes: &Modes,
) -> Result<(Option<DepthTarget>, DsFacts), &'static str> {
    let attachment = depth_attachment(evaluation, regs, modes);
    rdna::consume_decision!(P, evaluation, "draw.depth.form.admission", attachment)
}

/// The words `stencil_export::decide` reads, or None for a draw the export does not reach: the stencil test runs, a program bit of
/// DB_SHADER_CONTROL (bit 1 or 2) says the program exports, and the stencil state reads the reference (`stencil_consumed`).
fn stencil_export_words(regs: &Regs, facts: &DsFacts, has_depth: bool, stencil: bool) -> Option<stencil_export::Words> {
    let shader_control = ctx(regs, 0x2880C);
    if !(facts.s_test && shader_control & 6 != 0 && stencil_consumed(ctx(regs, 0x28800), stencil_control(regs))) {
        return None;
    }
    let dctl = ctx(regs, 0x28800);
    // The draw's own words for `drawstate::stencil` (`draw::record`): the bounds bit from the planes bound.
    let stencil_dctl = (dctl & !(1 << 3)) | (u32::from(tests_can_reject_of(dctl, has_depth, stencil).bounds) << 3);
    Some(stencil_export::Words { shader_control, dctl: stencil_dctl, sctl: stencil_control(regs), refm: facts.refm, refm_bf: facts.refm_bf, z_test: facts.z_test })
}

/// The module form a draw needs of a pixel program that exports a stencil value (`stencil_export::decide`): `Keep` for every draw the export
/// does not reach (the stored form serves it), else the verdict of the registers. Gates: the stencil test runs, a program bit of DB_SHADER_CONTROL
/// (bit 1 or 2) says the program exports, and the stencil state reads the reference (`stencil_consumed`). A few ANDs per draw decode.
///
/// A draw this refuses as `stencil_export_unsupported` on a device without VK_EXT_shader_stencil_export may be one the bit-pass form draws
/// (`stencil_export_plan`): this function answers the single-pass forms only, and stays the answer of every caller that records one draw.
pub(in crate::gpu) fn stencil_export_form(regs: &Regs, modes: &Modes, facts: &DsFacts, has_depth: bool, stencil: bool) -> Result<stencil_export::Form, &'static str> {
    let Some(words) = stencil_export_words(regs, facts, has_depth, stencil) else { return Ok(stencil_export::Form::Keep) };
    stencil_export::decide(&words, modes.stencil_export)
}

/// How a draw whose pixel program exports a stencil value is drawn (L13a): the single-pass form of `stencil_export_form`, or, where the
/// device does not offer VK_EXT_shader_stencil_export, the passes of a plan (`StencilBitPlan`, `StencilClassPlan`). A device that offers the
/// extension never gets a plan: its `stencil_export_form` is the export itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum StencilExportPlan {
    Single(stencil_export::Form),
    Bits(StencilBitPlan),
    Classes(StencilClassPlan),
}

impl StencilExportPlan {
    /// The draws of the draw's geometry one unit of the plan records: the passes, and for the bit plan the draw itself after them (the class passes are the
    /// draw). A unit is the whole draw (`StencilOrder::PerDraw`) or one primitive group (`PerPrimitive`).
    pub(in crate::gpu) fn draws_per_unit(&self) -> u64 {
        match self {
            StencilExportPlan::Single(_) => 1,
            StencilExportPlan::Bits(plan) => plan.passes().len() as u64 + 1,
            StencilExportPlan::Classes(plan) => plan.passes().len() as u64,
        }
    }

    /// The order the recorder runs the plan in for a draw of this shape (`Single` has no passes: per draw).
    pub(in crate::gpu) fn order(&self, shape: StencilExportShape) -> StencilOrder {
        match self {
            StencilExportPlan::Single(_) => StencilOrder::PerDraw,
            StencilExportPlan::Bits(plan) => plan.order(shape),
            StencilExportPlan::Classes(plan) => plan.order(shape),
        }
    }
}

/// What the draw recorder knows of a draw that decides how a plan's passes are ordered against its fragments (`StencilBitPlan::order`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct StencilExportShape {
    /// The number of primitive groups of the draw that can overlap each other at a pixel, as the recorder counts them from the topology and the count: a
    /// triangle, a line or a point is one; a RECT_LIST rectangle (and a quad of two triangles) is one, its two triangles sharing no pixel. `u32::MAX` for a
    /// count the recorder does not know at record time (an indirect draw).
    pub primitive_groups: u32,
    /// Every fragment of the draw exports the same stencil value (`rdna::translate::stencil_export_uniform`: the pixel program exports one constant or
    /// user-data value and nothing else varies it).
    pub value_uniform: bool,
}

impl StencilExportShape {
    /// Nothing known: the order that is exact for every draw.
    pub(in crate::gpu) const UNKNOWN: StencilExportShape = StencilExportShape { primitive_groups: u32::MAX, value_uniform: false };
}

/// How a plan's passes run against the draw's primitives. The fragments of one primitive group never meet at a pixel, so a pass over one group is
/// exact. `PerDraw`: every pass runs over the whole draw, then the draw itself (the bit plan), or each class pass over the whole draw (the class plan);
/// exact only where no two fragments of different groups meet at a pixel with a result the order changes (one group; or one value for every fragment,
/// see `StencilBitPlan::order` and `StencilClassPlan::order`). `PerPrimitive`: the passes run group after group, in the draw's order, each group's
/// passes (and its own draw, the bit plan) finished before the next group's start: the result at a pixel is the last fragment's, the depth test of a
/// fragment sees the depth the earlier groups wrote, and a compare reads the stencil the earlier groups left, as the game's single draw has it. Always
/// exact; it costs `StencilExportPlan::draws_per_unit` draws for each group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum StencilOrder {
    PerDraw,
    PerPrimitive,
}

/// One pass of a stencil export drawn as bit passes (`StencilBitPlan::passes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct StencilBitPass {
    /// `None`: the pixel module with no stencil export (`Spec::stencil_dropped`, the module the store holds on a device without the extension).
    /// `Some(b)`: the same module that discards every fragment whose exported stencil value has bit `b` clear (`rdna::translate::PaForm::stencil_bit`,
    /// bit `b` of the Z export's stencil channel).
    pub module_bit: Option<u8>,
    /// The stencil reference of the pass: 0 for the pass that clears the bits, 0xFF for a bit pass. Both faces.
    pub reference: u8,
    /// The stencil write mask of the faces (front, back) in this pass: the game's write mask for the clearing pass, that mask and `1 << b` for bit `b`.
    pub write_masks: [u8; 2],
}

impl StencilBitPass {
    /// The form of the pass's pixel module (`rdna::translate::Spec::pa_form`): the default (the stored module) for the clearing pass. The form key of
    /// the pass is `forms::FormKey::with_stencil_pass` of the draw's own key with this form.
    pub(in crate::gpu) fn pa_form(&self) -> rdna::translate::PaForm {
        rdna::translate::PaForm { stencil_bit: self.module_bit, ..Default::default() }
    }
}

/// A draw whose pixel program exports a stencil value that the stencil state reads only as the value a REPLACE stores (REPLACE_TEST with
/// DB_SHADER_CONTROL bit 1, REPLACE_OP with bit 2) and whose compares are NEVER or ALWAYS (a compare that reads no reference), drawn where the device has no
/// shader stencil export. The value a REPLACE stores is the exported one in every bit the face's write mask has; a bit is stored by drawing with that bit
/// alone in the write mask and REPLACE of 0xFF where the fragment's exported bit is set, the fragments whose bit is clear discarded (a discarded fragment
/// stores nothing: Vulkan, Fragment Operations, Shader Termination and Demotion). A first pass REPLACE of 0 under the whole write mask makes the bits the
/// passes do not set zero, so the result is the exported value in every bit of the write mask (a clear bit needs the zero, and a pass cannot store a zero
/// for one fragment and a one for another).
///
/// What the plan asks of the recorder: each pass of `passes` runs the draw's own geometry, scissor and depth test with the depth write off and every colour
/// write mask 0; its operations are REPLACE where `stores[face][event]` and KEEP elsewhere (the compare is the game's, NEVER or ALWAYS, which reads no
/// reference), the reference and write masks the pass says; the stencil compare mask is the game's. Then the draw itself runs with the module that has no
/// export (the stored form on this device), its operations at `stores` KEEP and every other operation as the game has it, its depth write and colour as the
/// game's. The stages must be inert (no memory write: the program runs `passes().len() + 1` times per unit), and the passes are outside any occlusion
/// query. The unit is the whole draw or one primitive group (`order`).
///
/// Operations beside the stores (INCR, DECR, ZERO, INVERT, the wrap forms and the logic forms that never store the reference) are not read by the passes:
/// they run once, in the draw itself, as the game has them. A fragment's event (STENCILFAIL, STENCILZPASS, STENCILZFAIL) is the same in every pass and
/// in the draw (a compare that reads no reference and a depth that the passes leave as it is), so each fragment stores in the passes exactly when the game's
/// operation for its event is a store.
///
/// Cost: a few ANDs per draw decode; at draw time up to nine passes and the draw itself for each unit, only for a draw with this state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct StencilBitPlan {
    /// The write mask of each face (front, back) that has an export store that can run (0: none).
    pub write_masks: [u8; 2],
    /// Per face and event (STENCILFAIL, STENCILZPASS, STENCILZFAIL): whether that operation stores the exported value.
    pub stores: [[bool; 3]; 2],
    /// Whether a draw whose fragments all export one value is exact in `StencilOrder::PerDraw` for this state: no operation beside the stores can run
    /// (their order against the stores of other fragments would show), and the depth write is off or no depth test (or bounds test) can fail (the
    /// passes run before the draw, so a later fragment of the draw would meet a depth the game's draw has already changed in the single draw).
    pub exact_when_uniform: bool,
}

impl StencilBitPlan {
    /// The passes to run before the draw itself, in order: the clearing pass, then one pass for each bit that any face's write mask has.
    pub(in crate::gpu) fn passes(&self) -> Vec<StencilBitPass> {
        let any = self.write_masks[0] | self.write_masks[1];
        if any == 0 {
            return Vec::new();
        }
        let mut passes = vec![StencilBitPass { module_bit: None, reference: 0, write_masks: self.write_masks }];
        for bit in 0..8u8 {
            if any >> bit & 1 != 0 {
                passes.push(StencilBitPass { module_bit: Some(bit), reference: 0xFF, write_masks: self.write_masks.map(|mask| mask & (1u8 << bit)) });
            }
        }
        passes
    }

    /// The order that is exact for a draw of this shape: per draw when the draw is one primitive group (its fragments never meet), or when every fragment
    /// exports one value and the state is `exact_when_uniform` (any fragment that stores at a pixel stores that value, in the pass or the draw, whatever the
    /// order); else per primitive group.
    pub(in crate::gpu) fn order(&self, shape: StencilExportShape) -> StencilOrder {
        if shape.primitive_groups <= 1 || (shape.value_uniform && self.exact_when_uniform) { StencilOrder::PerDraw } else { StencilOrder::PerPrimitive }
    }
}

/// One pass of a stencil export drawn as class passes (`StencilClassPlan::passes`): the draw itself, for the fragments whose exported value is in the class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct StencilClassPass {
    /// The class: the fragments whose exported value `v` has `v & mask == value & mask` (`rdna::translate::PaForm::stencil_class`); a `mask` of 0 is every
    /// fragment (the stored module, no discard).
    pub value: u8,
    pub mask: u8,
}

impl StencilClassPass {
    /// The stencil reference of the pass (both faces): the class value. The compare reads `reference & compare mask`, a REPLACE from the exported value stores
    /// `reference` under the write mask; both are inside `mask` (`StencilClassPlan::mask`), so they are the exported value's own.
    pub(in crate::gpu) fn reference(&self) -> u8 {
        self.value
    }

    /// The form of the pass's pixel module: the default (the stored module) for a pass of every fragment.
    pub(in crate::gpu) fn pa_form(&self) -> rdna::translate::PaForm {
        rdna::translate::PaForm { stencil_class: (self.mask != 0).then_some((self.value & self.mask, self.mask)), ..Default::default() }
    }
}

/// A draw whose pixel program exports a stencil value that a stencil compare reads as its reference (a compare other than NEVER and ALWAYS with
/// DB_SHADER_CONTROL bit 1), and whose every other reader of the reference is the export too (REPLACE_TEST with bit 1, REPLACE_OP with bit 2: the two
/// references of `stencil_export_replace_opval` stay refused on every device), drawn where the device has no shader stencil export. Vulkan's compare reads one
/// reference for the draw, so the draw is drawn once for each value the exported value can take that matters: the bits of the compare masks and of the write
/// masks of the stores (`mask`: the exported value outside them changes no compare and no stored bit). Each class pass is the game's own draw, complete (depth
/// write, colour, every operation), with the stencil reference register set to the class value for both faces, every REPLACE of the exported value as a
/// Vulkan REPLACE (it stores that reference), and the module that discards the fragments outside the class (`PaForm::stencil_class`). Every fragment is in one
/// class, so it meets the compare, the depth test and the operations once, with the reference its own program exported, as the game's draw has it; the
/// order of fragments at a pixel is the order of the groups within one class pass.
///
/// What the plan asks of the recorder: each pass of `passes`, for the unit (the whole draw or one primitive group, `order`), the game's draw as it is with
/// the reference `StencilClassPass::reference` and the module of `StencilClassPass::pa_form` (the draw's own form key with the pass's stencil form,
/// `forms::FormKey::with_stencil_pass`). The stages must be inert (the program runs `passes().len()` times per unit), and the passes are outside any
/// occlusion query but the last (an occlusion count would be the sum of the passes' counts: the recorder counts one pass, the one sample count of a
/// fragment being the pass it is in).
///
/// Cost: a few ANDs per draw decode; at draw time `2^popcount(mask)` draws (1 to 256) for each unit, only for a draw with this state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct StencilClassPlan {
    /// The bits of the exported value that a compare mask reads (a face whose compare reads the reference) or a store writes (a face's write mask).
    pub mask: u8,
}

impl StencilClassPlan {
    /// The passes, in order of class value: every subset of `mask`, the empty one first (one pass of every fragment for a `mask` of 0).
    pub(in crate::gpu) fn passes(&self) -> Vec<StencilClassPass> {
        let mask = self.mask;
        let mut passes = Vec::with_capacity(1usize << mask.count_ones());
        let mut value = 0u8;
        loop {
            passes.push(StencilClassPass { value, mask });
            if value == mask {
                return passes;
            }
            // The next subset of `mask` above `value`.
            value = (value | !mask).wrapping_add(1) & mask;
        }
    }

    /// The order that is exact for a draw of this shape: per draw when the draw is one primitive group, or when every fragment exports one value (all of
    /// them are in one class pass, in the draw's own order); else per primitive group.
    pub(in crate::gpu) fn order(&self, shape: StencilExportShape) -> StencilOrder {
        if shape.primitive_groups <= 1 || shape.value_uniform { StencilOrder::PerDraw } else { StencilOrder::PerPrimitive }
    }
}

/// The plan of a draw's stencil state, which `stencil_export::decide` has refused as `stencil_export_unsupported` for a device without the extension (every
/// reader of the reference takes the export, none takes the register's). Pure. Every value of every field it reads is in the plan: STENCILFUNC and
/// STENCILFUNC_BF 0 to 7 (NEVER and ALWAYS read no reference; 1 to 6 are the class plan), every operation selector 0 to 15 of the three events (3 and 4 are
/// the export stores, the others are no reader of the reference: KEEP changes nothing and the rest run once in the draw itself), the write masks and compare
/// masks of both faces (0 to 255), Z_WRITE with ZFUNC and the bounds test (the order of `StencilBitPlan::exact_when_uniform`).
///
/// A write mask of 0 stores nothing (the event is no store); a compare mask of 0 reads nothing of the reference.
fn stencil_passes_plan(w: &stencil_export::Words) -> Result<StencilExportPlan, &'static str> {
    let (test_export, op_export) = (w.shader_control & 2 != 0, w.shader_control & 4 != 0);
    let depth_can_fail = (w.z_test && (w.dctl >> 4) & 7 != 7) || w.dctl & (1 << 3) != 0;
    let depth_writes = w.z_test && w.dctl & 4 != 0;
    let back_on = w.dctl & (1 << 7) != 0;
    let faces = [(w.sctl & 0xFFF, w.dctl >> 8, w.refm), if back_on { ((w.sctl >> 12) & 0xFFF, w.dctl >> 20, w.refm_bf) } else { (w.sctl & 0xFFF, w.dctl >> 8, w.refm) }];
    let mut bits = StencilBitPlan { write_masks: [0; 2], stores: [[false; 3]; 2], exact_when_uniform: !(depth_writes && depth_can_fail) };
    let (mut compare_reads, mut compare_masks) = (false, 0u8);
    for (face, (ops, func, refm)) in faces.into_iter().enumerate() {
        let (write_mask, compare_mask) = (((refm >> 16) & 0xFF) as u8, ((refm >> 8) & 0xFF) as u8);
        let func = func & 7;
        // A compare that reads a reference (neither NEVER nor ALWAYS) takes the per-fragment exported value (bit 1).
        if !matches!(func, 0 | 7) && test_export {
            compare_reads = true;
            compare_masks |= compare_mask;
        }
        let reach = [func != 7, func != 0, func != 0 && depth_can_fail];
        for (event, on) in reach.into_iter().enumerate() {
            let sel = (ops >> (4 * event)) & 0xF;
            if !on || sel == 0 || write_mask == 0 {
                continue;
            }
            if (sel == 3 && test_export) || (sel == 4 && op_export) {
                bits.stores[face][event] = true;
                bits.write_masks[face] = write_mask;
            } else {
                // An operation that never stores the reference and changes the stencil: it runs once, in the draw itself.
                bits.exact_when_uniform = false;
            }
        }
    }
    if compare_reads {
        return Ok(StencilExportPlan::Classes(StencilClassPlan { mask: compare_masks | bits.write_masks[0] | bits.write_masks[1] }));
    }
    if bits.write_masks == [0, 0] {
        // No reader of the exported value can run: `stencil_export::decide` answers such a draw with the module that drops the export, never with this.
        return Err(refusal::STENCIL_EXPORT_UNSUPPORTED);
    }
    Ok(StencilExportPlan::Bits(bits))
}

/// How a draw whose pixel program exports a stencil value is drawn (L13a): `stencil_export_form` where that answers, and the passes of a plan
/// (`StencilBitPlan`, `StencilClassPlan`) for the draw it refuses as `stencil_export_unsupported` on a device that does not offer
/// VK_EXT_shader_stencil_export (`modes.stencil_export`, the device's own report: no card, vendor or driver is named). A device that offers the
/// extension never gets a plan: its `stencil_export_form` is the export itself. Every other refusal of `stencil_export_form` (the two references,
/// `stencil_export_replace_opval`) is this function's, on every device: a compare that reads the exported reference beside a store of the register's
/// reference has no fixed-function form (the compare of one pass would read the stencil another pass changed), and the module has no way to read the buffer.
pub(in crate::gpu) fn stencil_export_plan(regs: &Regs, modes: &Modes, facts: &DsFacts, has_depth: bool, stencil: bool) -> Result<StencilExportPlan, &'static str> {
    match stencil_export_form(regs, modes, facts, has_depth, stencil) {
        Ok(form) => Ok(StencilExportPlan::Single(form)),
        Err(refusal::STENCIL_EXPORT_UNSUPPORTED) if !modes.stencil_export => {
            let words = stencil_export_words(regs, facts, has_depth, stencil).ok_or(refusal::STENCIL_EXPORT_UNSUPPORTED)?;
            stencil_passes_plan(&words)
        }
        Err(why) => Err(why),
    }
}

fn depth_attachment<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    regs: &Regs, modes: &Modes,
) -> Result<(Option<DepthTarget>, DsFacts), &'static str> {
    let zinfo = ctx(regs, 0x28040);
    let sinfo = ctx(regs, 0x28044);
    let (zfmt, stencil) = (zinfo & 3, sinfo & 1 != 0);
    if zfmt == 0 && !stencil {
        // No depth surface bound: the facts of a draw with no aspect.
        return Ok((None, ds_regs(regs, false, false).facts()));
    }
    let Ok(format) = super::images::format_table::depth_target_pc(zfmt, stencil) else {
        return rdna::decide!(P, evaluation, "draw.depth.form.format_unmapped", Err(refusal::DEPTH_FORMAT_UNMAPPED));
    };
    // The format the device holds the guest as (covdbz4, `depth_formats::held`): the depth bias and the range rules read the held format.
    let guest = format;
    let format = super::images::depth_formats::held(format).map_or(format, |held| held.format);
    let has_depth = zfmt != 0;
    let facts = ds_regs(regs, has_depth, stencil).facts();
    // The DB_RENDER_CONTROL clears (covdbs2 rows 1 and 2): the draw state of `depth_block::apply_clear` inside the domain of
    // `depth_block::clear_refusal`, the named refusal outside it.
    let clearing = facts.clear_z || facts.clear_s;
    if clearing && let Some(why) = depth_block::clear_refusal(
        facts.clear_z, facts.clear_s, ctx(regs, 0x28800), ctx(regs, 0x2880C), ctx(regs, 0x28814), ctx(regs, 0x28008), facts.refm, facts.refm_bf,
        ctx(regs, depth_block::DB_DEPTH_CLEAR), facts.s_test,
    ) {
        return rdna::decide!(P, evaluation, "draw.depth.form.legacy_clear", Err(why));
    }
    // A plane the draw only bounds-tests is still bound: the depth bounds test reads the stored depth (Vulkan, Fragment Operations: it
    // is skipped only with no depth attachment), and DEPTH_BOUNDS_ENABLE is independent of Z_ENABLE (PAL `SetupDbDepthControl`).
    // A copy draw (DB_RENDER_CONTROL.DEPTH_COPY or STENCIL_COPY, covdbs4c) reads the plane it names: that plane is bound whatever the draw tests or writes (a
    // draw that sets neither copy bit is unchanged; `copy_of_draw` names the draw whose plane is not the one bound).
    let copying = ctx(regs, 0x28000) & 0xC != 0;
    if !clearing && !copying && !uses_depth_attachment::<false>(regs, has_depth, &facts, None) {
        return Ok((None, facts));
    }
    // The exported test and op values reach a result only through the stencil test and its operations. With both faces
    // comparing ALWAYS and every operation KEEP (`stencil_consumed` false, the same case the native part proves), neither value
    // is read and the stencil planes and the test outcome are those of the game's words whatever the shader exports.
    // Otherwise `stencil_export_form` says which module the draw needs (`stencil_export::decide`: the one that keeps the export, or the one
    // that drops it, a second form of the program, `forms::kind::STENCIL_DROP`) or refuses it by name.
    // On a device without VK_EXT_shader_stencil_export the draw `stencil_export_form` refuses as `stencil_export_unsupported` is admitted when
    // `stencil_export_plan` has passes for it (L13a, unit N22-PS4: the recorder in `draw.rs` draws the plan's passes, then the draw itself). Every
    // other refusal (`stencil_export_replace_opval`, a plan with no reader that can run) is the plan's and is unchanged.
    if let Err(why) = stencil_export_plan(regs, modes, &facts, has_depth, stencil) {
        return rdna::decide!(P, evaluation, "draw.depth.form.stencil_export_unavailable", Err(why));
    }
    let size = ctx(regs, 0x2801C);
    let stencil_base = ((ctx(regs, 0x2804C) as u64) << 8) | ((ctx(regs, 0x2806C) as u64 & 0xFF) << 40);
    let base = if has_depth { ((ctx(regs, 0x28048) as u64) << 8) | ((ctx(regs, 0x28068) as u64 & 0xFF) << 40) } else { stencil_base };
    let view = match super::images::depth_target_view(ctx(regs, 0x28008), zinfo, size) {
        Ok(view) => view,
        Err(why) => return rdna::decide!(P, evaluation, "draw.depth.form.view_unproved",
            Err(super::images::depth_target_spec(regs).err().unwrap_or(why))),
    };
    rdna::decide!(P, evaluation, "draw.depth.form.bound", Ok((
        Some(DepthTarget {
            base,
            stencil_base: if stencil { stencil_base } else { 0 },
            // X_MAX and Y_MAX are level 0 of the chain (Mesa ac_init_gfx9_ds_surface): the render area is the level's.
            width: super::images::mip_extent((size & 0x3FFF) + 1, ((size >> 16) & 0x3FFF) + 1, view.mip).0,
            height: super::images::mip_extent((size & 0x3FFF) + 1, ((size >> 16) & 0x3FFF) + 1, view.mip).1,
            format,
            guest,
            has_depth,
            has_stencil: stencil,
            slices: view.slices(),
            mip: view.mip,
            sw_modes: [((zinfo >> 4) & 0x1F) as u8, if stencil { ((sinfo >> 4) & 0x1F) as u8 } else { 0 }],
            htile: super::images::depth_htile_enabled(zinfo).then(|| super::images::htile_layout(regs, sinfo)),
        }),
        facts,
    )))
}

/// The scissor rectangles of a draw: the (top-left, bottom-right) words of PA_SC_SCREEN_SCISSOR (0x28030),
/// the window (0x28204), generic (0x28240) and viewport-0 (0x28250) scissors, and whether the viewport scissor counts
/// (PA_SC_MODE_CNTL_0 bit 1). The one place a draw's scissor words are read.
pub(in crate::gpu) fn scissor_words(regs: &Regs) -> ([(u32, u32); 4], bool) {
    scissor_words_at(regs, 0)
}

/// `scissor_words` for viewport `n`: its own viewport scissor, PA_SC_VPORT_SCISSOR_n_TL and _BR at 0x28250 + 8 n and 0x28254 + 8 n (the
/// register database's array of sixteen, AMD's `gfx103.json`). The first three rectangles are every viewport's.
pub(in crate::gpu) fn scissor_words_at(regs: &Regs, n: u32) -> ([(u32, u32); 4], bool) {
    let rect_of = |tl: u32, br: u32| (ctx(regs, tl), ctx(regs, br));
    let vport = ctx(regs, 0x28A48) & 2 != 0;
    ([rect_of(0x28030, 0x28034), rect_of(0x28204, 0x28208), rect_of(0x28240, 0x28244), if vport { rect_of(0x28250 + 8 * n, 0x28254 + 8 * n) } else { (0, 0) }], vport)
}

/// The device's `maxFramebufferLayers` (the offer the process's Vulkan context holds); no limit before a context exists (unit tests of the
/// pure rules pass their own made-up limit to `drawstate::vs_out_layers`).
fn layer_limit() -> u32 {
    crate::gpu::vk::try_ctx().map_or(u32::MAX, |c| c.vs_out.max_framebuffer_layers)
}

/// The largest coordinate PA_SC_SCREEN_SCISSOR_BR holds: its X and Y fields are 16 bits wide (PAL, `gfx9_plus_merged_registers.h`
/// `PA_SC_SCREEN_SCISSOR_BR`, BR_X and BR_Y), the bound the screen scissor starts from when nothing narrower is programmed.
const SCISSOR_MAX: u32 = 65535;

/// The render area of a draw that has no attachment: Vulkan's `renderArea` is at offset 0 and its extent is the bottom-right of the
/// intersection of the game's enabled scissors, with the same window offset as the dynamic scissor (`pastate::window_scissor`).
/// Start with the 16-bit screen scissor bound. Vulkan restricts rendering to `VkRenderingInfo::renderArea`, so an area
/// covering that corner keeps every pixel the dynamic scissor admits.
///
/// A draw whose vertex stage writes `ViewportIndex` (`drawstate::vs_out_viewports`) draws through any of the sixteen viewport scissors
/// (`scissor_words_at`): the area is the largest bottom-right of the sixteen intersections (an empty one counts as nothing), so no viewport
/// loses a pixel its scissor keeps.
pub(in crate::gpu) fn attachless_area(regs: &Regs) -> (u32, u32) {
    let n = if super::drawstate::vs_out_viewports(ctx(regs, 0x2881C)) { super::drawstate::VIEWPORTS as u32 } else { 1 };
    let offset = super::pastate::window_offset(regs);
    let mut area = (0i32, i32::MIN);
    let mut first = true;
    for v in 0..n {
        let (rects, vport) = scissor_words_at(regs, v);
        let s = super::pastate::window_scissor(rects, vport, (SCISSOR_MAX, SCISSOR_MAX), offset);
        if first {
            area = (s.2, s.3);
            first = false;
        } else {
            area = (area.0.max(s.2), area.1.max(s.3));
        }
    }
    (area.0.max(0) as u32, area.1.max(0) as u32)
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
        let norm = matches!((slot_info(regs, n, info) >> 8) & 7, 0 | 1 | 6);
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

/// The copy a draw with DEPTH_COPY or STENCIL_COPY and a plane bound makes (`depth_block::copy_of`), from its decoded targets and facts.
pub(super) fn copy_of_draw(regs: &Regs, db: u32, t: &Targets, facts: &DsFacts, sel: ColorSelect) -> Result<depth_block::Copy, &'static str> {
    let slots = t.colors.iter().flatten().count();
    let slot0 = t.colors[0].map(|c| c.format);
    let target = depth_block::CopyTarget { slots, slot0, write_mask: sel.mask(0), blend: ctx(regs, 0x28780) & (1 << 30) != 0 };
    let planes = t.depth.map_or((false, false), |d| (d.has_depth, d.has_stencil));
    // The four pixel masks of the draw (PA_SC_AA_MASK_X0Y0_X1Y0 and PA_SC_AA_MASK_X0Y1_X1Y1), 16 bits each, as `pastate::aa_masks` reads them.
    let (w0, w1) = (ctx(regs, 0x28C38), ctx(regs, 0x28C3C));
    let masks = [w0 & 0xFFFF, w0 >> 16, w1 & 0xFFFF, w1 >> 16];
    let samples = (t.raster.samples, depth_block::plane_samples(ctx(regs, 0x28040)));
    depth_block::copy_of(db, planes, (facts.z_write || facts.clear_z, facts.s_write || facts.clear_s), samples, masks, target)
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
    let mut t = Targets { colors, depth, attachless: None, raster, layered: None };
    // The layers of a rendering whose vertex stage writes the layer (`drawstate::vs_out_layers`): every attachment views the same slice
    // count, the colour slots' CB_COLORn_VIEW and the depth view's DB_DEPTH_VIEW. The counts are read only by a draw with the layer output.
    let slices = t.colors.iter().flatten().map(|c| c.slices.1.wrapping_sub(c.slices.0).wrapping_add(1)).chain(t.depth.map(|_| {
        let (a, b) = super::images::depth_view_slices(ctx(regs, 0x28008));
        b.wrapping_sub(a).wrapping_add(1)
    }));
    t.layered = super::drawstate::vs_out_layers(ctx(regs, 0x2881C), slices, layer_limit())?;
    match t.area() {
        Some((w, h)) => {
            if w == 0 || h == 0 || w > 16384 || h > 16384 {
                return Err(refusal::TARGET_SIZE);
            }
            // DB_RENDER_CONTROL on a draw that has an attachment. With a depth or stencil plane bound: bits 4 to 6 (see below) and
            // DECOMPRESS_ENABLE (bit 12) pass; a clear of a bound plane was refused by name above (`DEPTH_CLEAR_UNSUPPORTED`).
            // DECOMPRESS_ENABLE is an in-place decompress of the depth surface's HTILE (radeonsi `si_blit_decompress_zs_planes_in_place`,
            // RADV `radv_expand_depth_stencil`, cited at `draw::inert`): a native depth image has no HTILE, so on a draw that has an
            // attachment it has nothing to apply and the word is read as it was. The copies (2, 3, 7, 11:8) are `depth_block::copy_of`'s
            // (below: a draw that sets a copy bit is admitted or refused by a db_copy_* name) and PS_INVOKE_DISABLE (13) has no such source
            // and refuses. With no plane bound every bit of 12:0 acts on no surface and PS_INVOKE_DISABLE is a rasterizer discard
            // (`targetstate`); a bit above 13 has no field and refuses.
            let db = ctx(regs, 0x28000);
            let mut allowed = depth_block::render_control_allowed(db, 0x1073 | super::targetstate::PS_INVOKE_DISABLE);
            // DEPTH_COPY and STENCIL_COPY with a plane bound (covdbs4, rows 3 and 4): the copy draw `depth_block::copy_of` admits; its bits and the copy
            // parameters pass, any other draw with a copy bit is refused by the copy's own name. One test for every other draw.
            if db & depth_block::COPY_BITS != 0 && super::targetstate::plane_bound(regs) {
                copy_of_draw(regs, db, &t, &facts, sel)?;
                allowed |= depth_block::COPY_BITS | depth_block::COPY_PARAMS;
            }
            db_control(db, super::targetstate::plane_bound(regs), allowed, refusal::DB_RENDER_CONTROL_UNSUPPORTED)?;
        }
        // (An instance with no attachment has the rasterizer's sample count: `raster.samples`.)
        None => {
            // DB_RENDER_CONTROL (0x28000) with a plane bound: only bits 4 to 6 (RESUMMARIZE_ENABLE, STENCIL_COMPRESS_DISABLE,
            // DEPTH_COMPRESS_DISABLE) are left out of the clears, copies and DECOMPRESS_ENABLE (the set `inert_regs` calls effects, AMD
            // field names, gc_10_1_0_sh_mask.h). With no plane bound `targetstate`'s rule.
            let db = ctx(regs, 0x28000);
            db_control(db, super::targetstate::plane_bound(regs), depth_block::render_control_allowed(db, 0x1070 | super::targetstate::PS_INVOKE_DISABLE), refusal::ATTACHLESS_DB_RENDER_CONTROL)?;
            t.attachless = Some(attachless_area(regs));
        }
    }
    Ok((t, facts))
}

use super::issue::allwhy::{Evidence, NativeStop};
use super::issue::allwhy::what_if::{Outcome as DrawOutcome, wifdraw::{self, DecisionForm, DrawRule, REGISTERS, Visit as DrawVisit, decide}};

const POPS_SAMPLES: DrawRule = DrawRule::new("draw.pops.overlap_samples", refusal::POPS_OVERLAP_SAMPLES_RESERVED, "AMD gfx103 DB_SHADER_CONTROL.PRIMITIVE_ORDERED_PIXEL_SHADER and OVERLAP_SAMPLE_COUNT");
const INTERLOCK: DrawRule = DrawRule::new("draw.pops.interlock_offer", refusal::PS_OVERLAP_ORDER_UNOFFERED, "Vulkan Fragment Operations / Interlocked Operations; PixelInterlockOrderedEXT");

pub(super) fn what_if_pops(regs: &Regs, mode: Option<u32>, offer: impl Fn() -> bool, visit: &mut DrawVisit<'_>) {
    let word = regs.proven_addr(DB_SHADER_CONTROL).then(|| ctx(regs, DB_SHADER_CONTROL));
    let ordered = |visit: &mut DrawVisit<'_>| {
        let samples = word.map(|word| (word >> 20) & 7);
        if let Some(samples) = samples {
            let supported = admit_pops_samples(&mut rdna::seal::Evaluation::off(), samples);
            visit.check(POPS_SAMPLES, 0, DrawOutcome::Exact(supported), Some(u64::from(samples)));
        } else {
            let cases = ["samples_0", "samples_1", "samples_2", "samples_3", "samples_4", "samples_5", "samples_6", "samples_7"];
            let mut pass_bits = 0;
            for (log2, case) in cases.into_iter().enumerate() {
                let pass = if let Some(mut evaluation) = visit.pops_field_evaluation(POPS_SAMPLES, case) {
                    admit_pops_samples(&mut evaluation, log2 as u32)
                } else {
                    admit_pops_samples(&mut rdna::seal::Evaluation::off(), log2 as u32)
                };
                if pass { pass_bits |= 1 << log2; }
            }
            visit.check(POPS_SAMPLES, 0, DrawOutcome::Finite { encodings: 8, pass_bits }, None);
        }
        let device = |visit: &mut DrawVisit<'_>| {
            let result = PopsRequest::Required.resolve(&offer);
            visit.result(INTERLOCK, 0, &result, None);
        };
        match mode {
            Some(CB_MODE_RESOLVE) => visit.check(INTERLOCK, 0, DrawOutcome::NotApplicable("cb_resolve"), None),
            Some(_) => device(visit),
            None => visit.guarded("CB_COLOR_CONTROL.MODE!=3", device),
        }
    };
    match word {
        Some(word) if word & (1 << 16) != 0 => ordered(visit),
        Some(_) => {
            for rule in [POPS_SAMPLES, INTERLOCK] { visit.check(rule, 0, DrawOutcome::NotApplicable("primitive_ordered_pixel_shader_disabled"), None); }
        }
        None => visit.guarded("PRIMITIVE_ORDERED_PIXEL_SHADER=1", ordered),
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_pops_fixtures() -> rdna::seal::WitnessBatch {
    use super::issue::allwhy::what_if::Scope;
    let mut scope = Scope::seal_fixture();
    let at = super::compute::At { queue: 0, submit: 1, seq: 1, packet: 0x20 };
    let mut visit = DrawVisit { at, scope: &mut scope };
    what_if_pops(&Regs::unwritten(), Some(CB_MODE_RESOLVE), || unreachable!("resolve has no fragment work"), &mut visit);
    assert_eq!(PopsRequest::Off.resolve_with::<true>(|| unreachable!("no offer query"), Some(&mut visit)), Ok(PopsForm::Off));
    for (offered, expected) in [(true, Ok(PopsForm::Interlock)), (false, Err(refusal::PS_OVERLAP_ORDER_UNOFFERED))] {
        assert_eq!(PopsRequest::Required.resolve_with::<true>(|| offered, Some(&mut visit)), expected);
    }
    let batch = scope.take_sealed();
    assert_eq!(batch.events().count(), 10); // the four EXEC_IF_OVERLAPPED events went with its retirement (fixlive4)
    batch
}

/// Whether every encoding of POPS_OVERLAP_NUM_SAMPLES (22:20) is admitted (covdbs2 row 82): the walk of the domain proof of `draw.pops.overlap_samples`.
#[cfg(test)]
pub(in crate::gpu::native_frame) fn every_overlap_sample_encoding_is_admitted() -> bool {
    (0..8).all(|log2| admit_pops_samples(&mut rdna::seal::Evaluation::off(), log2))
}

const COLOR_SLOT: DrawRule = DrawRule::new("draw.color.slot_selected", "-", REGISTERS);
const DEPTH_SLOT: DrawRule = DrawRule::new("draw.depth.attachment_selected", "-", REGISTERS);
const DEPTH_FORM: DrawRule = DrawRule::new("draw.depth.attachment_form", "-", "AMD DB_DEPTH_CONTROL and DB_Z_INFO; Vulkan depth/stencil attachments");

pub(super) fn what_if_targets(regs: &Regs, opcode: u32, select: Option<ColorSelect>, modes: &Modes, visit: &mut DrawVisit<'_>) {
    let mode = regs.proven_addr(CB_COLOR_CONTROL).then(|| cb_mode(regs));
    let resolve = |visit: &mut DrawVisit<'_>| {
        for slot in [0, 1] {
            super::images::what_if_target_spec(regs, Some(slot), visit);
        }
        what_if_resolve(regs, visit);
    };
    let geometry = |visit: &mut DrawVisit<'_>| {
        let color = |visit: &mut DrawVisit<'_>| {
            for slot in 0..MAX_COLOR as u32 {
                let shift = 4 * slot;
                let nibble = |addr| regs.proven_addr(addr).then(|| (ctx(regs, addr) >> shift) & 15);
                let target = nibble(0x28238);
                let shader = nibble(0x2823c);
                let format = nibble(0x28714).map(|n| n != 0);
                let masks = target.zip(shader).map(|(target, shader)| target & shader);
                let active = if let Some(select) = select.filter(|_| masks.is_some() && format.is_some()) {
                    Some(select.selects::<true>(slot as usize, Some(visit)))
                } else {
                    // The two four-bit channel masks affect this gate only
                    // through whether their intersection is empty. All ones
                    // and zero give its two extremes for either missing mask.
                    // Format and the pixel export each contribute one boolean.
                    let intersection = if target.unwrap_or(15) & shader.unwrap_or(15) == 0 {
                        Some(false)
                    } else {
                        masks.map(|mask| mask != 0)
                    };
                    let export = select.map(|select| select.mrt_mask & (1 << slot) != 0);
                    let inputs = [intersection, format, export];
                    let feasible = (0..8).filter(|&case| inputs.iter().enumerate().all(|(bit, input)|
                        input.is_none_or(|v| v == (case & (1 << bit) != 0))
                    )).fold(0u64, |bits, case| bits | (1 << case));
                    let mut pass = 0;
                    for case in 0..8 {
                        if feasible & (1 << case) == 0 { continue; }
                        let candidate = ColorSelect {
                            write_masks: (case & 1) << shift, col_format: ((case >> 1) & 1) << shift,
                            mrt_mask: ((case >> 2) & 1) << slot,
                        };
                        let selected = if let Some(mut evaluation) = visit.attachment_selection_evaluation(COLOR_SLOT, slot as u8, case as u8) {
                            candidate.admit_slot(&mut evaluation, slot as usize)
                        } else {
                            candidate.selects::<false>(slot as usize, None)
                        };
                        if selected { pass |= 1 << case; }
                    }
                    let domain = DrawOutcome::DrawDomain(wifdraw::Domain::EnumSubset { feasible, pass });
                    let active = match domain {
                        DrawOutcome::DrawDomain(wifdraw::Domain::EnumSubset { pass: 0, .. }) => Some(false),
                        DrawOutcome::DrawDomain(wifdraw::Domain::EnumSubset { feasible, pass }) if pass == feasible => Some(true),
                        _ => None,
                    };
                    visit.check(COLOR_SLOT, slot as u8, domain, None);
                    active
                };
                let describe = |visit: &mut DrawVisit<'_>| {
                    let format = super::images::color_info_addr(slot);
                    let bound = regs.proven_addr(format).then(|| (ctx(regs, format) >> 2) & 31 != 0);
                    reserved_bits::what_if_slot(regs, slot, bound, visit);
                    super::images::what_if_target_spec(regs, Some(slot), visit);
                };
                match active {
                    Some(false) => reserved_bits::what_if_slot(regs, slot, Some(false), visit),
                    Some(true) => describe(visit),
                    None => visit.guarded("slot_has_nonzero_target_shader_mask_format_and_pixel_export", describe),
                }
            }
        };
        match mode {
            Some(1) => color(visit),
            Some(_) => visit.check(COLOR_SLOT, 0, DrawOutcome::NotApplicable("CB_COLOR_CONTROL.MODE!=1"), None),
            None => visit.guarded("CB_COLOR_CONTROL.MODE=1", color),
        }

        let select_inputs = [0x28040, 0x28044, 0x28800];
        let selected = select_inputs.into_iter().all(|addr| regs.proven_addr(addr)).then(|| {
            uses_depth_attachment::<true>(regs, ctx(regs, 0x28040) & 3 != 0, &ds_facts_of(regs), Some(visit))
        });
        if selected.is_none() {
            // DsRegs::facts permits each plane write only when its plane test
            // is active. Therefore only plane presence, Z/S test enables and
            // the independent depth-bounds bit can affect selection. All
            // five booleans form a complete product, restricted by known words.
            let known = |addr, mask| regs.proven_addr(addr).then(|| ctx(regs, addr) & mask != 0);
            let inputs = [known(0x28040, 3), known(0x28044, 1), known(0x28800, 1),
                known(0x28800, 2), known(0x28800, 8)];
            let feasible = (0..32).filter(|&case| inputs.iter().enumerate().all(|(bit, input)|
                input.is_none_or(|v| v == (case & (1 << bit) != 0))
            )).fold(0u64, |bits, case| bits | (1 << case));
            let mut pass = 0;
            for case in 0..32 {
                if feasible & (1 << case) == 0 { continue; }
                let mut candidate = regs.clone();
                let has_depth = case & 1 != 0;
                if !regs.proven_addr(0x28040) {
                    candidate.write_by_addr(0x28040, u32::from(has_depth));
                }
                if !regs.proven_addr(0x28044) {
                    candidate.write_by_addr(0x28044, (case >> 1) & 1);
                }
                if !regs.proven_addr(0x28800) {
                    candidate.write_by_addr(0x28800, ((case >> 2) & 3) | ((case >> 1) & 8));
                }
                let facts = ds_facts_of(&candidate);
                let selected = if let Some(mut evaluation) = visit.attachment_selection_evaluation(DEPTH_SLOT, 8, case as u8) {
                    admit_depth_usage(&mut evaluation, &candidate, has_depth, &facts)
                } else {
                    uses_depth_attachment::<false>(&candidate, has_depth, &facts, None)
                };
                if selected { pass |= 1 << case; }
            }
            let domain = DrawOutcome::DrawDomain(wifdraw::Domain::EnumSubset { feasible, pass });
            visit.check(DEPTH_SLOT, 8, domain, None);
        }
        let describe = |visit: &mut DrawVisit<'_>| {
            reserved_bits::what_if_depth(regs, visit);
            super::images::what_if_target_spec(regs, None, visit);
            if super::regs::regvalid::draw(regs, opcode).is_ok_and(|proof| !proof.is_resolve()) {
                let _ = depth_of_with::<true>(regs, modes, Some(visit));
            } else {
                visit.check(DEPTH_FORM, 8, DrawOutcome::Unresolved("depth_target_form_registers_incomplete"), None);
            }
        };
        match selected {
            Some(true) => describe(visit),
            Some(false) => visit.check(DEPTH_FORM, 8, DrawOutcome::NotApplicable("depth_attachment_unused"), None),
            None => visit.guarded("draw_requires_depth_or_stencil_attachment", describe),
        }
    };
    match mode {
        Some(CB_MODE_RESOLVE) => resolve(visit),
        Some(_) => geometry(visit),
        None => {
            visit.guarded("CB_COLOR_CONTROL.MODE=3", resolve);
            visit.guarded("CB_COLOR_CONTROL.MODE!=3", geometry);
        }
    }
}

#[cfg(test)]
pub(super) fn what_if_reserved_target(regs: &Regs, slot: Option<(u32, bool)>, visit: &mut DrawVisit<'_>) {
    if let Some((slot, selected)) = slot {
        reserved_bits::what_if_slot(regs, slot, Some(selected), visit);
    } else {
        reserved_bits::what_if_depth(regs, visit);
    }
}

fn what_if_resolve(regs: &Regs, visit: &mut DrawVisit<'_>) {
    let word = |addr| regs.proven_addr(addr).then(|| ctx(regs, addr));
    if let Some(attr) = word(0x28c74) {
        let fragments = (attr >> 15) & 3;
        let samples = (attr >> 12) & 7;
        let supported = admit_resolve_samples_supported(&mut rdna::seal::Evaluation::off(), fragments);
        let equal = admit_resolve_samples_match(&mut rdna::seal::Evaluation::off(), samples, fragments);
        visit.check(RESOLVE_SAMPLES, 0, DrawOutcome::Exact(supported), Some(u64::from(fragments)));
        visit.check(RESOLVE_EQAA, 0, DrawOutcome::Exact(equal), Some(u64::from(attr)));
    } else {
        let mut pass_bits = 0;
        for (n, class) in ["zero_fragments", "two_fragments", "four_fragments", "eight_fragments"].into_iter().enumerate() {
            let pass = if let Some(mut evaluation) = visit.resolve_field_evaluation(RESOLVE_SAMPLES, "source_fragments", class) {
                admit_resolve_samples_supported(&mut evaluation, n as u32)
            } else {
                admit_resolve_samples_supported(&mut rdna::seal::Evaluation::off(), n as u32)
            };
            if pass { pass_bits |= 1 << n; }
        }
        visit.check(RESOLVE_SAMPLES, 0, DrawOutcome::Finite { encodings: 4, pass_bits }, None);
        let mut unconditional = true;
        for samples in 0..8 {
            for fragments in 0..4 {
                let class = if samples == fragments { "equal" } else { "unequal" };
                let equal = if let Some(mut evaluation) = visit.resolve_field_evaluation(RESOLVE_EQAA, "sample_and_fragment_counts", class) {
                    admit_resolve_samples_match(&mut evaluation, samples, fragments)
                } else {
                    admit_resolve_samples_match(&mut rdna::seal::Evaluation::off(), samples, fragments)
                };
                unconditional &= equal == (samples == fragments);
            }
        }
        let domain = if unconditional {
            DrawOutcome::DrawDomain(wifdraw::Domain::EqualSampleCounts { sample_max: 7, fragment_max: 3 })
        } else {
            DrawOutcome::Unresolved("resolve_sample_partition_does_not_match_predicate")
        };
        visit.check(RESOLVE_EQAA, 0, domain, None);
    }

    let controls = ["z_disabled", "stencil_disabled", "destination_channel_mask", "blend_disabled", "source_copy_operation"];
    for (part, (addr, mask, want)) in RESOLVE_CONTROLS.into_iter().enumerate() {
        if let Some(value) = word(addr) {
            let allowed = admit_resolve_control_matches(&mut rdna::seal::Evaluation::off(), value, part);
            visit.check(RESOLVE_SHAPE, part as u8, DrawOutcome::Exact(allowed), Some(u64::from(value)));
            continue;
        }
        // The unmasked register bits cannot affect the control predicate.
        let mut probe = |value, class| {
            if let Some(mut evaluation) = visit.resolve_field_evaluation(RESOLVE_SHAPE, controls[part], class) {
                admit_resolve_control_matches(&mut evaluation, value, part)
            } else {
                admit_resolve_control_matches(&mut rdna::seal::Evaluation::off(), value, part)
            }
        };
        let allowed = probe(want, "equal");
        let refused = !probe(want ^ (1 << mask.trailing_zeros()), "unequal");
        let outcome = if allowed && refused { DrawOutcome::MaskEqual { mask, expected: want } }
            else { DrawOutcome::Unresolved("resolve_control_partition_disagrees_with_native_predicate") };
        visit.check(RESOLVE_SHAPE, part as u8, outcome, None);
    }
    for (slot, scenario) in ["source_layer_span", "destination_layer_span"].into_iter().enumerate() {
        let view = word(0x28c6c + 0x3c * slot as u32);
        if let Some(view) = view {
            let single = admit_resolve_single_layer(&mut rdna::seal::Evaluation::off(), super::images::color_view_slices(view));
            visit.check(RESOLVE_SHAPE, 5 + slot as u8, DrawOutcome::Exact(single), None);
        } else {
            let mut pass_bits = 0;
            for (last, class) in ["equal", "unequal"].into_iter().enumerate() {
                let single = if let Some(mut evaluation) = visit.resolve_field_evaluation(RESOLVE_SHAPE, scenario, class) {
                    admit_resolve_single_layer(&mut evaluation, (0, last as u32))
                } else {
                    admit_resolve_single_layer(&mut rdna::seal::Evaluation::off(), (0, last as u32))
                };
                if single { pass_bits |= 1 << last; }
            }
            visit.check(RESOLVE_SHAPE, 5 + slot as u8, DrawOutcome::Finite { encodings: 2, pass_bits }, None);
        }
    }
    let src = word(0x28ec0);
    let dst = word(0x28ec4);
    if let Some((src, dst)) = src.zip(dst) {
        let equal = admit_resolve_extent_matches(&mut rdna::seal::Evaluation::off(), color_extent(src), color_extent(dst));
        visit.check(RESOLVE_SHAPE, 7, DrawOutcome::Exact(equal), None);
    } else {
        // Preserve an available extent. The absent extent can equal it or
        // differ in at least one coordinate. Each 14-bit extent offers both.
        let extent = src.or(dst).map(color_extent).unwrap_or((1, 1));
        let other = (if extent.0 == 1 { 2 } else { 1 }, extent.1);
        let mut pass_bits = 0;
        for (index, (dest, class)) in [(extent, "equal"), (other, "unequal")].into_iter().enumerate() {
            let equal = if let Some(mut evaluation) = visit.resolve_field_evaluation(RESOLVE_SHAPE, "image_extent", class) {
                admit_resolve_extent_matches(&mut evaluation, extent, dest)
            } else {
                admit_resolve_extent_matches(&mut rdna::seal::Evaluation::off(), extent, dest)
            };
            if equal { pass_bits |= 1 << index; }
        }
        visit.check(RESOLVE_SHAPE, 7, DrawOutcome::Finite { encodings: 2, pass_bits }, None);
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_resolve_forms_fixture() -> rdna::seal::WitnessBatch {
    use super::issue::allwhy::what_if::Scope;

    let mut scope = Scope::seal_fixture();
    let at = super::compute::At { queue: 0, submit: 1, seq: 1, packet: 0x20 };
    what_if_resolve(&Regs::unwritten(), &mut DrawVisit { at, scope: &mut scope });
    let batch = scope.take_sealed();
    assert_eq!(batch.events().count(), 4 + 8 * 4 + 2 * 8);
    batch
}

#[inline]
fn uses_depth_attachment<const REPORT: bool>(regs: &Regs, has_depth: bool, facts: &DsFacts, visit: Option<&mut DrawVisit<'_>>) -> bool {
    let selected = admit_depth_usage(&mut rdna::seal::Evaluation::off(), regs, has_depth, facts);
    if REPORT && let Some(visit) = visit {
        visit.check(DEPTH_SLOT, 8, DrawOutcome::Selector { taken: selected, route: "depth_attachment_used" }, None);
    }
    selected
}

#[inline]
fn depth_usage<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, has_depth: bool, facts: &DsFacts,
) -> bool {
    let bounds_only = has_depth && ctx(regs, 0x28800) & (1 << 3) != 0;
    if facts.z_test || facts.s_test || facts.z_write || facts.s_write || bounds_only {
        rdna::decide!(P, evaluation, "draw.depth.slot.selected", true)
    } else {
        rdna::decide!(P, evaluation, "draw.depth.slot.unselected", false)
    }
}

#[inline]
fn admit_depth_usage<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, has_depth: bool, facts: &DsFacts,
) -> bool {
    let selected = depth_usage(evaluation, regs, has_depth, facts);
    rdna::consume_decision!(P, evaluation, "draw.depth.slot.admission", selected)
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_attachment_selection_fixture() -> rdna::seal::WitnessBatch {
    use super::issue::allwhy::what_if::Scope;
    let mut scope = Scope::seal_fixture();
    let at = super::compute::At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let modes = crate::gpu::offer_modes::current();
    let mut regs = Regs::unwritten();
    regs.write_by_addr(CB_COLOR_CONTROL, 1 << 4);
    what_if_targets(&regs, crate::hle::libs::agc_cmd::op::DRAW_INDEX_AUTO, None, &modes, &mut DrawVisit { at, scope: &mut scope });
    scope.take_sealed()
}

/// Inspect just the bound descriptions when another part of draw-state decode refused.
/// The caller has proved the draw's register inputs. Native binding is still blocked.
pub(super) fn observe_bound_image_specs(regs: &Regs, select: ColorSelect, evidence: &mut Evidence) {
    if cb_mode(regs) == 1 {
        for slot in 0..MAX_COLOR {
            if select.mask(slot) != 0 && (ctx(regs, super::images::color_info_addr(slot as u32)) >> 2) & 31 != 0 {
                let _ = super::images::observe_target_spec(regs, Some(slot as u32), evidence);
            }
        }
    }
    let facts = ds_facts_of(regs);
    if uses_depth_attachment::<false>(regs, ctx(regs, 0x28040) & 3 != 0, &facts, None) {
        let _ = super::images::observe_target_spec(regs, None, evidence);
    }
}

/// Called with the geometry register proof. A rejected slot leaves the others' inputs intact.
///
/// The decode in the native order (`decode_with`): the rasterizer's sample count, the colour mode and every written slot (`colors_of`:
/// format, slot fields, view), the slot alias, the depth attachment (`depth_of`), the draw fields, the reserved bits (slots, then the
/// depth rows) and the raster samples (`msaa::decide`). The first refusal is the native stop and the only failing rule; every refusal
/// after it is a research line (`NativeStop`). A slot's or the depth target's other description rules are the bind's
/// (`observe_bound_image_specs`), not this decode's.
pub(super) fn observe_geometry(regs: &Regs, select: Option<ColorSelect>, modes: &Modes, evidence: &mut Evidence) {
    let mut stop = NativeStop::default();
    let log2 = match super::msaa::log2_samples(regs) {
        Ok(log2) => Some(log2),
        Err(name) => {
            stop.refuse(evidence, name, None);
            None
        }
    };
    let mut colors = [None; MAX_COLOR];
    let mut written = Vec::new();
    let mode = cb_mode(regs);
    if !geometry_mode_supported(mode) {
        stop.refuse(evidence, refusal::CB_MODE_UNSUPPORTED, None);
    }
    if let Some(sel) = select.filter(|_| mode == 1) {
        for (i, color) in colors.iter_mut().enumerate() {
            let slot = i as u32;
            if sel.mask(i) == 0 || (ctx(regs, super::images::color_info_addr(slot)) >> 2) & 31 == 0 {
                continue;
            }
            observe_color_slot(regs, slot, log2, &mut stop, evidence);
            written.push(slot);
            *color = log2.and_then(|samples| color_slot(regs, slot, samples).ok().flatten());
        }
    } else if select.is_none() && mode == 1 {
        evidence.unevaluated("color_slots:pixel_exports");
    }
    if colors_alias(&colors) {
        stop.refuse(evidence, refusal::COLOR_SLOTS_ALIAS, None);
    }
    let facts = ds_facts_of(regs);
    let depth = match depth_of(regs, modes) {
        Ok((depth, _)) => depth,
        Err(name) => {
            stop.refuse(evidence, name, None);
            evidence.unevaluated("depth_attachment:target_view");
            None
        }
    };
    let _ = draw_fields_into(regs, &colors, &facts, log2, |name| {
        stop.refuse(evidence, name, None);
        Ok(())
    });
    for &slot in &written {
        reserved_bits::observe_slot(regs, slot, &mut stop, evidence);
    }
    reserved_bits::observe(regs, &colors, depth.as_ref(), &mut stop, evidence);
    if let Some(log2) = log2 {
        let zinfo = ctx(regs, 0x28040);
        super::msaa::observe(regs, log2, depth.is_some(), if zinfo & 3 != 0 { (zinfo >> 2) & 3 } else { 0 }, &mut stop, evidence);
    } else {
        evidence.unevaluated("raster_samples:sample_count");
    }
}

/// One written colour slot in the native order (`color_slot`): the format, the slot fields (`slot_fields_into`, which stops at its first
/// field), then the view (`color_target_view`, named by the description's refusal when that is first, as `color_slot` does).
fn observe_color_slot(regs: &Regs, slot: u32, log2: Option<u32>, stop: &mut NativeStop, evidence: &mut Evidence) {
    let info = ctx(regs, super::images::color_info_addr(slot));
    if super::images::format_table::color_plan_endian((info >> 2) & 31, (slot_info(regs, slot, info) >> 8) & 7, (info >> 11) & 3, 0).is_err() {
        stop.refuse(evidence, refusal::COLOR_FORMAT_UNMAPPED, None);
    }
    let _ = slot_fields_into(regs, slot, log2, |name| {
        stop.refuse(evidence, name, Some(format!("color_slot:{slot}")));
        Ok(())
    });
    if log2.is_none() {
        evidence.unevaluated(format!("color_slot_samples:{slot}:raster_samples"));
    }
    let (a2, a3) = (ctx(regs, 0x28EC0 + 4 * slot), ctx(regs, 0x28EE0 + 4 * slot));
    if let Err(why) = super::images::color_target_view(ctx(regs, 0x28C6C + 0x3C * slot), ctx(regs, 0x28C74 + 0x3C * slot), a2, a3) {
        stop.refuse(evidence, super::images::color_target_spec(regs, slot).err().unwrap_or(why), None);
    }
}

/// A CB RESOLVE in the native order (`decode_resolve`): the sample match, the supported count, the two slots, then the pair's form.
pub(super) fn observe_resolve(regs: &Regs, evidence: &mut Evidence) {
    let mut stop = NativeStop::default();
    let a0 = ctx(regs, 0x28c74);
    let ns = (a0 >> 12) & 7;
    let nf = (a0 >> 15) & 3;
    if ns != nf {
        stop.refuse(evidence, refusal::TARGET_EQAA_UNMODELED, None);
    }
    if !(1..=3).contains(&nf) {
        stop.refuse(evidence, super::msaa::refusal::RESOLVE_FORM, None);
    }
    for (slot, samples) in [(0, (1..=3).contains(&nf).then_some(nf)), (1, Some(0))] {
        if (ctx(regs, super::images::color_info_addr(slot)) >> 2) & 31 != 0 {
            observe_color_slot(regs, slot, samples, &mut stop, evidence);
        } else {
            stop.refuse(evidence, super::msaa::refusal::RESOLVE_FORM, None);
        }
    }
    if let Err(name) = decode_resolve(regs) {
        stop.refuse(evidence, name, None);
    }
}

/// `VkAttachmentFeedbackLoopInfoEXT` (VK_KHR_unified_image_layouts with VK_EXT_attachment_feedback_loop_layout), chained to a
/// `VkRenderingAttachmentInfo`. The `ash` this port builds with predates it, so it is declared here with the layout the Vulkan
/// specification gives it (`sType`, `pNext`, `feedbackLoopEnable`) and the `sType` of the registry's header
/// (`VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT = 1000527001`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttachmentFeedbackLoopInfo {
    s_type: vk::StructureType,
    p_next: *const std::ffi::c_void,
    feedback_loop_enable: vk::Bool32,
}

impl AttachmentFeedbackLoopInfo {
    pub const ENABLED: AttachmentFeedbackLoopInfo =
        AttachmentFeedbackLoopInfo { s_type: vk::StructureType::from_raw(1_000_527_001), p_next: std::ptr::null(), feedback_loop_enable: vk::TRUE };
}

/// The rendering attachments a begin needs: each colour slot's view (None: a hole in the instance), and the
/// depth and stencil view with its aspects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassViews {
    pub area: super::images::CoverRect,
    /// The rendering's `layerCount`: 1, or `Targets::layered` (every attachment view has exactly this many layers).
    pub layers: u32,
    pub colors: Vec<Option<(vk::ImageView, ColorLoad)>>,
    /// The colour slots whose image the draws of the instance also sample or store to on other cells (`draw::Group::shared`): the attachment is
    /// in GENERAL (`ImageIntent::ColorAttachment::general`, the layout the recorder holds the image in), not COLOR_ATTACHMENT_OPTIMAL.
    pub general: [bool; 8],
    /// The colour slots whose attachment has the feedback loop enabled (`VkAttachmentFeedbackLoopInfoEXT::feedbackLoopEnable`, `draw::Group::feedback`):
    /// a draw of the instance reads, as a texture, the cell of the image it renders into. Such a slot is in GENERAL too (`general`).
    pub feedback: [bool; 8],
    /// The depth and stencil attachment has the feedback loop enabled (the draws of the instance read a plane of it on the cell they render into,
    /// `draw::Group::depth_loop`): `VkAttachmentFeedbackLoopInfoEXT` on each of its attachment infos (the GENERAL route), or the layout alone
    /// (`loop_optimal`).
    pub depth_feedback: bool,
    /// The loop is enabled by the layout (`Capabilities::feedback_loop_optimal`): a `feedback` colour slot is in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
    /// (`ImageIntent::ColorLoopOptimal`), the depth form is `DepthForm::LoopOptimal`, and no info structure is chained (VUID-VkAttachmentFeedbackLoopInfoEXT-unifiedImageLayouts-10782).
    pub loop_optimal: bool,
    /// The view each colour attachment is resolved into when the instance ends, and the resolve mode (VkRenderingAttachmentInfo::resolveImageView,
    /// `msaa::resolve_mode`: AVERAGE for the sourced noninteger form): empty for a draw, one entry for each attachment of a CB RESOLVE
    /// (`decode_resolve`).
    pub resolves: Vec<Option<(vk::ImageView, vk::ResolveModeFlags)>>,
    pub depth: Option<(vk::ImageView, bool, bool)>,
    pub depth_load: DepthLoad,
    /// How the depth and stencil attachment is held (the image is also sampled by the draws when it is not `Attachment`: `DescWrite::DepthRead`).
    pub depth_form: DepthForm,
    /// The shading rate attachment the instance binds (covdbz4: the view of the HTILE rate of the depth surface and its texel size in pixels);
    /// None for every instance of the saved frames.
    pub vrs: Option<(vk::ImageView, u32)>,
}

/// The content decision for one bound colour slot at pass setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorLoad {
    Load,
    /// The clear value's Vulkan union bits, decoded from an ordered game clear.
    Clear([u32; 4]),
    /// Run-all's defined diagnostic contents. The pass and its outputs are tainted.
    Diagnostic,
    /// The draw is proved to write every channel of every sample of the render area and to read none of the old bytes
    /// (`draw::color_cover`). Vulkan, VkAttachmentLoadOp: "VK_ATTACHMENT_LOAD_OP_DONT_CARE specifies that the previous contents
    /// within the area need not be preserved; the contents of the attachment will be poison inside the render area". The draw
    /// overwrites all of that area, so no poison survives and the result is the guest's (its old bytes overwritten).
    DontCare,
}

impl ColorLoad {
    pub fn attachment(self, view: vk::ImageView, layout: vk::ImageLayout, resolve: Option<(vk::ImageView, vk::ResolveModeFlags)>) -> vk::RenderingAttachmentInfo<'static> {
        let info = match resolve {
            Some((dst, mode)) => attachment_resolve(Some(view), Some(dst), mode, layout),
            None => attachment(Some(view), layout),
        };
        // VkAttachmentLoadOp: “the contents within the render area will be cleared
        // to a uniform value”. DONT_CARE is taken only for a slot a draw is proved to overwrite whole
        // (`ColorLoad::DontCare`); the diagnostic path uses zero in each Vulkan clear-value type.
        // VkAttachmentStoreOp: with STORE the contents generated within the
        // render area are written to memory. No guest command requests a discard here.
        match self {
            Self::Load => info,
            Self::Clear(bits) => info.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(vk::ClearValue { color: vk::ClearColorValue { uint32: bits } }),
            Self::Diagnostic => info.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(vk::ClearValue { color: vk::ClearColorValue { uint32: [0; 4] } }),
            Self::DontCare => info.load_op(vk::AttachmentLoadOp::DONT_CARE),
        }
    }
}

/// A clear value is supplied independently for each aspect. Depth keeps the game's exact f32 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DepthLoad {
    pub depth: Option<u32>,
    pub stencil: Option<u32>,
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
    /// A plane that the group writes is sampled on other cells (levels or layers) than the group's attachment: the image is held in GENERAL, the
    /// layout Vulkan allows both an attachment and a sampled view of disjoint subresources in (`ImageIntent::DepthGeneral`, `draw::Group::depth_general`).
    General,
    /// The same on a device without `unifiedImageLayouts` where a plane the group writes is read on the cell it renders into (the feedback loop,
    /// `Capabilities::feedback_loop_optimal`): the image is held in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, the layout whose use as the attachment enables the
    /// loop (`ImageIntent::DepthLoopOptimal`, `draw::Group::depth_loop`).
    LoopOptimal,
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
            DepthForm::Attachment | DepthForm::General | DepthForm::LoopOptimal => true,
            DepthForm::ReadOnly => !(writes.0 || writes.1),
            DepthForm::StencilWritable => !writes.0,
            DepthForm::DepthWritable => !writes.1,
        }
    }

    /// The layout the attachment info of the rendering instance names (None: GENERAL, as every other attachment).
    pub fn layout(self) -> Option<vk::ImageLayout> {
        match self {
            DepthForm::Attachment => None,
            DepthForm::General => Some(vk::ImageLayout::GENERAL),
            DepthForm::LoopOptimal => Some(vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT),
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

/// VkAttachmentLoadOp: LOAD preserves each plane, CLEAR writes its value over the render area.
pub fn depth_attachments(view: vk::ImageView, layout: vk::ImageLayout, load: DepthLoad) -> [vk::RenderingAttachmentInfo<'static>; 2] {
    let mut depth = attachment(Some(view), layout);
    let mut stencil = depth;
    if let Some(bits) = load.depth {
        depth = depth.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: f32::from_bits(bits), stencil: 0 } });
    }
    if let Some(value) = load.stencil {
        stencil = stencil.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: value } });
    }
    [depth, stencil]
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
    /// A decode uses the field to construct or validate native drawing state (the reader is named).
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
    CacheControl, Reserved, Occlusion, DepthAccel, HtileEncoding, DccMetadata, DccLossy, MetaAbsent, PrtGated, VrsGated, CoverageGated, ShaderZOrderHint,
    DownconvertGated, SxOptDisable, Dfsm, DualQuad, SResults, Preload, PopsGated, MsaaGated, ResourceLevel, Legacy, FetchSize,
    HtileState, CentroidMode, ExecOverlap,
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
            Why::DccLossy => "the precision of the card's lossy DCC encoder (LOSSY_RGB_PRECISION, LOSSY_ALPHA_PRECISION): a storage artifact of the card's compressed colour that a Vulkan image does not have, so the native image stores exact colour for every value 0 to 15 (census `target_dcc_lossy_exact`); AMD's drivers never program the fields",
            Why::MetaAbsent => "describes the layout of a CMASK or FMASK plane (tile size, pipe alignment, swizzle mode, bank height): native keeps no such plane (its samples are the image's own planes, `msaaimg.rs`), so no draw depends on the value; the plane's base and extent (`cmask_bind`, `fmask_extent`) only bound a pending metadata fill (`planes::meta_aux_pending`); the fields that make the extent are applied rows",
            Why::PrtGated => "marks the plane partially resident: the target image is the one creation every image has (sparse where the device offers it, dense with zero bytes under a missing span, else plain), the same image whether the bit is set or not; what a missing page returns is FAULT_BEHAVIOR (FAULT_ZERO is the image's own zero; FAULT_ONE, FAULT_FAIL and FAULT_PASS cut the draw over the pages that are not resident, `images/prtfault.rs`)",
            Why::VrsGated => "a shading rate used only when the override combiner is not PASSTHRU: that is refused (`vrs_unsupported`)",
            Why::CoverageGated => "a parameter of coverage output, used only with COVERAGE_OUT_ENABLE, which is refused with a colour slot written (`coverage_out_unsupported`)",
            Why::ShaderZOrderHint => "DB_RENDER_OVERRIDE.FORCE_SHADER_Z_ORDER: a scheduling hint PAL sets whenever Z_ORDER is RE_Z (RE_Z takes the late order, `ps_order`), so it names no order of its own and no Vulkan state has a form for it",
            Why::DownconvertGated => "switches the export format mapping of a slot that has an export conversion: every conversion but 0 (NO_CONVERSION) is refused (`sx_downconvert_unsupported`)",
            Why::SxOptDisable => "turns an export-unit blend optimization off: the optimization only removes work, and its non-zero settings are refused (`sx_blend_opt_unmodeled`)",
            Why::Dfsm => "the deferred-shading bin overflow and the drain bit of the depth block's culling accelerator (the punch-out mode is its own refusal, `dfsm_punchout_forced`): the drain bit is the workaround of a hardware bug of the console's own primitive ordering (Mesa `has_pops_missed_overlap_bug`), which Vulkan's interlock does not need",
            Why::HtileState => "the state or use of the depth plane's HTILE, tile summaries or compression (valid, dirty, preserve, decompress, express clear, SMEM clear): a native plane keeps no HTILE (the image rule `target_htile`), so its tile state is always \"valid and decompressed\" and the tests give the same fragments",
            Why::CentroidMode => "which sample the centroid of a multisampled pixel is computed at: a single-sample pixel has one centroid, and where the centroid of several samples lies is the card's own sample pattern, how the PC does it (owner G251 and G268: the sample pattern is the PC card's, not imitated); the Vulkan section is Rasterization, Interpolation (not in the local spec copy)",
            Why::DualQuad => "whether the pixel stage launches a pair of quads: a scheduling choice, not a value",
            Why::SResults => "a parameter of the stencil-results compare, active only with its ENABLE bit, which is refused (`db_sresults_compare_unmodeled`)",
            Why::Preload => "the region the depth block preloads into its cache: a cache preload hint, not a value",
            Why::PopsGated => "the sample count of primitive-ordered pixel shaders: the interlock's pixel granule orders at least what any sample count asks (`pops_form`)",
            Why::MsaaGated => "the one-fragment pixel-stage invoke of a multi-fragment surface: a pixel stage that runs once for a pixel of a multisampled target is the Vulkan default (sample shading off); the iteration count that would make it run for each sample is refused (`ps_sample_rate_unmodeled`)",
            Why::ResourceLevel => "the descriptor's RESOURCE_LEVEL, written 1 by every driver builder and absent from Vulkan: the same rule as the T# bit (`images/tsharp.rs`: ISA Table 45 \"Set to 1\", PAL and Mesa write 1, Vulkan has no such field)",
            Why::Legacy => "the index into the gfx6 to gfx8 tile-mode table; the swizzle mode (CB_COLORn_ATTRIB3.COLOR_SW_MODE) gives the layout on this chip family",
            Why::FetchSize => "limits the colour fetch size of the card's memory access (a granularity hint), not a value",
            Why::ExecOverlap => "a run-anyway bit for overlapped quads: Vulkan runs, or skips with its results invisible, every fragment that passes the tests, so the bit changes no fragment, colour or depth value; the ordered form is the interlock `pops_form` already asks for",
        }
    }

    pub(in crate::gpu) fn source(self) -> &'static str {
        match self {
            Why::CacheControl => "Mesa gfx103.json types DB_RMI_L2_CACHE_CONTROL and CB_RMI_GL2_CACHE_CONTROL (enums WritePolicy, ReadPolicy; fields *_WR_POLICY, *_RD_POLICY, *_NOALLOC, *_BIG_PAGE, *_L3_BYPASS)",
            Why::Reserved => "Mesa gfx103.json field names RESERVED_FIELD_n, FIELD_n of DB_RESERVED_REG_1 to 3 and the *_RESERVED fields",
            Why::Occlusion => "Mesa gfx103.json type DB_COUNT_CONTROL (ZPASS_INCREMENT_DISABLE, PERFECT_ZPASS_COUNTS, SAMPLE_RATE, ZPASS/ZFAIL/SFAIL/DBFAIL_ENABLE, SLICE_EVEN/ODD_ENABLE)",
            Why::DepthAccel => "Mesa gfx103.json types DB_RENDER_OVERRIDE and DB_RENDER_OVERRIDE2 (enums ForceControl FORCE_OFF/FORCE_ENABLE/FORCE_DISABLE, ZLimitSumm, DbPSLControl; FORCE_*, DISABLE_*, PRESERVE_*); Vulkan, Fragment Operations (fragops.txt): the operations \"adhere to rasterization order\"",
            Why::HtileEncoding => "Mesa gfx103.json types DB_Z_INFO, DB_STENCIL_INFO, DB_HTILE_SURFACE (TILE_SURFACE_ENABLE, ZRANGE_PRECISION, ALLOW_EXPCLEAR, ITERATE_*, DECOMPRESS_ON_N_ZPLANES, READ_SIZE, FULL_CACHE, DST_OUTSIDE_ZERO_TO_ONE); the image rule's target_htile hole (images.rs); Mesa ac_descriptors.c (ac_init_gfx9_ds_surface, ac_set_mutable_ds_surface_fields, ac_get_decompress_on_z_planes) writes ALLOW_EXPCLEAR only with HTILE, FULL_CACHE 1 with every HTILE, DECOMPRESS_ON_N_ZPLANES as the count of compressed Z planes (\"0 = full compression. N = only compress up to N-1 Z planes\"), ITERATE_FLUSH and ITERATE_256 only for TC-compatible HTILE and ZRANGE_PRECISION as a choice of the HTILE word's range encoding; the reads native makes of HTILE (metaclear.rs, a fast-clear word with zdelta 0) are the same for both ZRANGE_PRECISION values; READ_SIZE and DST_OUTSIDE_ZERO_TO_ONE are written by no driver text in the coverage sources and name no Vulkan state, so they stay inert with the group",
            Why::DccMetadata => "Mesa gfx103.json types CB_DCC_CONTROL and CB_COLOR0_DCC_CONTROL (enums CB_COLOR_DCC_CONTROL__MAX_UNCOMPRESSED_BLOCK_SIZE, __MIN_COMPRESSED_BLOCK_SIZE); the image rule's target_dcc hole (images.rs)",
            Why::DccLossy => "Mesa gfx103.json CB_COLOR0_DCC_CONTROL LOSSY_RGB_PRECISION (bits 13:10) and LOSSY_ALPHA_PRECISION (bits 17:14); Mesa ac_descriptors.c (the gfx10 cb_dcc_control is built without them); Vulkan, format conversion rules (the value written is the value held)",
            Why::MetaAbsent => "Mesa gfx103.json types CB_COLOR0_INFO, CB_COLOR0_ATTRIB, CB_COLOR0_ATTRIB3, CB_COLOR0_PITCH, CB_COLOR0_CMASK_SLICE (CMASK_*, FMASK_* names); Vulkan, Resources: the arrangement of an optimal-tiling image is implementation-dependent",
            Why::PrtGated => "Mesa gfx103.json DB_Z_INFO.FAULT_BEHAVIOR (enum DbPRTFaultBehavior FAULT_ZERO/ONE/FAIL/PASS, typed so in PAL gfx9_plus_merged_enum.h, whose text gives the four names and no result) with PARTIALLY_RESIDENT; draw_fields' PRT fault note (covdbz4: the draw's own cut, `images/prtfault.rs`); Vulkan, Sparse Resources: with `residencyNonResidentStrict` a non-resident region reads \"as if the resource was populated with 0\"",
            Why::VrsGated => "Mesa gfx103.json type DB_VRS_OVERRIDE_CNTL (VRS_OVERRIDE_RATE_X, _Y beside the combiner modes); draw_fields' VRS_UNSUPPORTED gate; DB_HTILE_SURFACE.VRS_HTILE_ENCODING reaches a draw only through PA_CL_VRS_CNTL.HTILE_RATE_COMBINER_MODE (Mesa gfx103.json enum VRSCombinerModeSC, 0 = SC_VRS_COMB_MODE_PASSTHRU), which Vulkan VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR (combine(A, B) = A) matches",
            Why::CoverageGated => "Mesa gfx103.json type CB_COVERAGE_OUT_CONTROL (COVERAGE_OUT_ENABLE, _MRT, _CHANNEL, _SAMPLES); draw_fields' COVERAGE_OUT_UNSUPPORTED gate",
            Why::ShaderZOrderHint => "PAL gfx9GraphicsPipeline.cpp (coverage public r6c): \"On recommendation from h/ware team FORCE_SHADER_Z_ORDER will be set whenever Re-Z is being used\", dbRenderOverride.bits.FORCE_SHADER_Z_ORDER = (Z_ORDER == RE_Z); Mesa gfx103.json DB_RENDER_OVERRIDE.FORCE_SHADER_Z_ORDER",
            Why::DownconvertGated => "Mesa gfx103.json types SX_PS_DOWNCONVERT_CONTROL (MRTn_FMT_MAPPING_DISABLE) and SX_PS_DOWNCONVERT; draw_fields' SX_DOWNCONVERT_UNSUPPORTED gate",
            Why::SxOptDisable => "Mesa gfx103.json type SX_BLEND_OPT_CONTROL (MRTn_COLOR_OPT_DISABLE, MRTn_ALPHA_OPT_DISABLE, PIXEN_ZERO_OPT_DISABLE); slot_fields' SX_BLEND_OPT_UNMODELED gate",
            Why::Dfsm => "Mesa gfx103.json type DB_DFSM_CONTROL (enum DB_DFSM_CONTROL__PUNCHOUT_MODE AUTO/FORCE_ON/FORCE_OFF, POPS_DRAIN_PS_ON_OVERLAP, DISALLOW_OVERFLOW); Mesa radv_cmd_buffer.c POPS_DRAIN_PS_ON_OVERLAP under has_pops_missed_overlap_bug",
            Why::DualQuad => "Mesa gfx103.json CB_COLOR_CONTROL.DISABLE_DUAL_QUAD and DB_SHADER_CONTROL.DUAL_QUAD_DISABLE",
            Why::SResults => "Mesa gfx103.json types DB_SRESULTS_COMPARE_STATE0 and 1 (COMPAREFUNCn enum CompareFrag, COMPAREVALUEn, COMPAREMASKn, ENABLEn)",
            Why::Preload => "Mesa gfx103.json type DB_PRELOAD_CONTROL (START_X, START_Y, MAX_X, MAX_Y)",
            Why::PopsGated => "Mesa gfx103.json DB_SHADER_CONTROL.POPS_OVERLAP_NUM_SAMPLES beside PRIMITIVE_ORDERED_PIXEL_SHADER; Mesa radv_cmd_buffer.c (0 for PixelInterlock, log2 of the samples for SampleInterlock); draw_fields' POPS_OVERLAP_SAMPLES_RESERVED gate",
            Why::MsaaGated => "Mesa gfx103.json CB_COLOR_CONTROL.ENABLE_1FRAG_PS_INVOKE; `msaa::decide`'s PS_ITER_SAMPLES gate (DB_EQAA, PA_SC_MODE_CNTL_1.PS_ITER_SAMPLE); Vulkan, interfaces, SampleId: sample shading is on only when the stage reads SampleId or SamplePosition",
            Why::ResourceLevel => "RDNA2 ISA Table 45 (bit \"Resource level, Set to 1\"), PAL gfx9Device.cpp and Mesa ac_gpu_info.c as cited in images/tsharp.rs; Mesa gfx103.json CB_COLOR0_ATTRIB3.RESOURCE_LEVEL; the saves write 1 on every written slot of every draw",
            Why::Legacy => "Mesa gfx103.json CB_COLOR0_ATTRIB.TILE_MODE_INDEX beside CB_COLOR0_ATTRIB3.COLOR_SW_MODE",
            Why::FetchSize => "Mesa gfx103.json CB_COLOR0_ATTRIB.LIMIT_COLOR_FETCH_TO_256B_MAX",
            Why::HtileState => "Mesa gfx103.json types DB_RENDER_CONTROL (DECOMPRESS_ENABLE), DB_RENDER_OVERRIDE (FORCE_Z_DIRTY, FORCE_STENCIL_DIRTY, FORCE_Z_VALID, FORCE_STENCIL_VALID, PRESERVE_COMPRESSION) and DB_RENDER_OVERRIDE2 (DISABLE_ZMASK_EXPCLEAR_OPTIMIZATION, DISABLE_SMEM_EXPCLEAR_OPTIMIZATION, DECOMPRESS_Z_ON_FLUSH, DISABLE_REG_SNOOP, PRESERVE_ZRANGE, PRESERVE_SRESULTS, DISABLE_FAST_PASS); radeonsi si_blit_decompress_zs_planes_in_place and RADV radv_expand_depth_stencil; the image rule's target_htile hole (images.rs)",
            Why::CentroidMode => "Mesa gfx103.json DB_RENDER_OVERRIDE2.CENTROID_COMPUTATION_MODE; the native sample rule of `msaa.rs`",
            Why::ExecOverlap => "Vulkan Fragment Operations, Fragment Shading (fragops.txt: a shader must not run only after an earlier discard and may be skipped only when a later primitive overwrites all its results); Mesa gfx103.json DB_SHADER_CONTROL.EXEC_IF_OVERLAPPED beside PRIMITIVE_ORDERED_PIXEL_SHADER; RDNA2 ISA 3.12.2 (overlap is the POPS collision term); RADV radv_shader_graphics.c and PAL gfx9AbiToPipelineRegisters.h never set it; best evidence, G391, `exec_if_overlapped_is_a_run_anyway_bit`",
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
    Field { id: "ctx-0004", reg: "DB_RENDER_CONTROL", name: "DEPTH_COPY", addr: 0x28000, count: 1, stride: 0x0, lo: 2, hi: 2, disp: Disp::Applied("targets/depth_block.rs copy_of and draw/dbcopy.rs (the plane-fetch copy form: the pixel stage fetches the bound plane and writes it as colour, `forms_copy.rs`; every other draw with a plane bound and a copy bit is refused by a db_copy_* name)") },
    Field { id: "ctx-0005", reg: "DB_RENDER_CONTROL", name: "STENCIL_COPY", addr: 0x28000, count: 1, stride: 0x0, lo: 3, hi: 3, disp: Disp::Applied("targets/depth_block.rs copy_of and draw/dbcopy.rs (the plane-fetch copy form: the pixel stage fetches the bound plane and writes it as colour, `forms_copy.rs`; every other draw with a plane bound and a copy bit is refused by a db_copy_* name)") },
    Field { id: "ctx-0009", reg: "DB_RENDER_CONTROL", name: "COPY_CENTROID", addr: 0x28000, count: 1, stride: 0x0, lo: 7, hi: 7, disp: Disp::Applied("targets/depth_block.rs copy_of and draw/dbcopy.rs (the plane-fetch copy form: the pixel stage fetches the bound plane and writes it as colour, `forms_copy.rs`; every other draw with a plane bound and a copy bit is refused by a db_copy_* name)") },
    Field { id: "ctx-0010", reg: "DB_RENDER_CONTROL", name: "COPY_SAMPLE", addr: 0x28000, count: 1, stride: 0x0, lo: 8, hi: 11, disp: Disp::Applied("targets/depth_block.rs copy_of and draw/dbcopy.rs (the plane-fetch copy form: the pixel stage fetches the bound plane and writes it as colour, `forms_copy.rs`; every other draw with a plane bound and a copy bit is refused by a db_copy_* name)") },
    Field { id: "ctx-0011", reg: "DB_RENDER_CONTROL", name: "DECOMPRESS_ENABLE", addr: 0x28000, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Inert(Why::HtileState) },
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
    Field { id: "ctx-0031", reg: "DB_RENDER_OVERRIDE", name: "FORCE_HIZ_ENABLE", addr: 0x2800C, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Refused(refusal::DB_HIER_FORCE_UNMODELED) },
    Field { id: "ctx-0032", reg: "DB_RENDER_OVERRIDE", name: "FORCE_HIS_ENABLE0", addr: 0x2800C, count: 1, stride: 0x0, lo: 2, hi: 3, disp: Disp::Refused(refusal::DB_HIER_FORCE_UNMODELED) },
    Field { id: "ctx-0033", reg: "DB_RENDER_OVERRIDE", name: "FORCE_HIS_ENABLE1", addr: 0x2800C, count: 1, stride: 0x0, lo: 4, hi: 5, disp: Disp::Refused(refusal::DB_HIER_FORCE_UNMODELED) },
    Field { id: "ctx-0034", reg: "DB_RENDER_OVERRIDE", name: "FORCE_SHADER_Z_ORDER", addr: 0x2800C, count: 1, stride: 0x0, lo: 6, hi: 6, disp: Disp::Inert(Why::ShaderZOrderHint) },
    Field { id: "ctx-0035", reg: "DB_RENDER_OVERRIDE", name: "FAST_Z_DISABLE", addr: 0x2800C, count: 1, stride: 0x0, lo: 7, hi: 7, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0036", reg: "DB_RENDER_OVERRIDE", name: "FAST_STENCIL_DISABLE", addr: 0x2800C, count: 1, stride: 0x0, lo: 8, hi: 8, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0037", reg: "DB_RENDER_OVERRIDE", name: "NOOP_CULL_DISABLE", addr: 0x2800C, count: 1, stride: 0x0, lo: 9, hi: 9, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0038", reg: "DB_RENDER_OVERRIDE", name: "FORCE_COLOR_KILL", addr: 0x2800C, count: 1, stride: 0x0, lo: 10, hi: 10, disp: Disp::Applied("targets.rs ColorSelect::of with depth_block::color_killed (every slot's write mask 0, the path a zero CB_TARGET_MASK nibble takes); the pixel stage then runs exactly when EXEC_ON_NOOP says it does, `ps_no_consumer`: covdbs2 rows 27 and 69, `kill_is_noop`") },
    Field { id: "ctx-0039", reg: "DB_RENDER_OVERRIDE", name: "FORCE_Z_READ", addr: 0x2800C, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0040", reg: "DB_RENDER_OVERRIDE", name: "FORCE_STENCIL_READ", addr: 0x2800C, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0041", reg: "DB_RENDER_OVERRIDE", name: "FORCE_FULL_Z_RANGE", addr: 0x2800C, count: 1, stride: 0x0, lo: 13, hi: 14, disp: Disp::Refused(refusal::DB_HIER_FORCE_UNMODELED) },
    Field { id: "ctx-0042", reg: "DB_RENDER_OVERRIDE", name: "FORCE_QC_SMASK_CONFLICT", addr: 0x2800C, count: 1, stride: 0x0, lo: 15, hi: 15, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0044", reg: "DB_RENDER_OVERRIDE", name: "IGNORE_SC_ZRANGE", addr: 0x2800C, count: 1, stride: 0x0, lo: 17, hi: 17, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0045", reg: "DB_RENDER_OVERRIDE", name: "DISABLE_FULLY_COVERED", addr: 0x2800C, count: 1, stride: 0x0, lo: 18, hi: 18, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0046", reg: "DB_RENDER_OVERRIDE", name: "FORCE_Z_LIMIT_SUMM", addr: 0x2800C, count: 1, stride: 0x0, lo: 19, hi: 20, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0047", reg: "DB_RENDER_OVERRIDE", name: "MAX_TILES_IN_DTT", addr: 0x2800C, count: 1, stride: 0x0, lo: 21, hi: 25, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0048", reg: "DB_RENDER_OVERRIDE", name: "DISABLE_TILE_RATE_TILES", addr: 0x2800C, count: 1, stride: 0x0, lo: 26, hi: 26, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0049", reg: "DB_RENDER_OVERRIDE", name: "FORCE_Z_DIRTY", addr: 0x2800C, count: 1, stride: 0x0, lo: 27, hi: 27, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0050", reg: "DB_RENDER_OVERRIDE", name: "FORCE_STENCIL_DIRTY", addr: 0x2800C, count: 1, stride: 0x0, lo: 28, hi: 28, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0051", reg: "DB_RENDER_OVERRIDE", name: "FORCE_Z_VALID", addr: 0x2800C, count: 1, stride: 0x0, lo: 29, hi: 29, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0052", reg: "DB_RENDER_OVERRIDE", name: "FORCE_STENCIL_VALID", addr: 0x2800C, count: 1, stride: 0x0, lo: 30, hi: 30, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0053", reg: "DB_RENDER_OVERRIDE", name: "PRESERVE_COMPRESSION", addr: 0x2800C, count: 1, stride: 0x0, lo: 31, hi: 31, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0054", reg: "DB_RENDER_OVERRIDE2", name: "PARTIAL_SQUAD_LAUNCH_CONTROL", addr: 0x28010, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0055", reg: "DB_RENDER_OVERRIDE2", name: "PARTIAL_SQUAD_LAUNCH_COUNTDOWN", addr: 0x28010, count: 1, stride: 0x0, lo: 2, hi: 4, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0056", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_ZMASK_EXPCLEAR_OPTIMIZATION", addr: 0x28010, count: 1, stride: 0x0, lo: 5, hi: 5, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0057", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_SMEM_EXPCLEAR_OPTIMIZATION", addr: 0x28010, count: 1, stride: 0x0, lo: 6, hi: 6, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0058", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_COLOR_ON_VALIDATION", addr: 0x28010, count: 1, stride: 0x0, lo: 7, hi: 7, disp: Disp::Refused(refusal::TARGET_COLOR_KILL_UNMODELED) },
    Field { id: "ctx-0059", reg: "DB_RENDER_OVERRIDE2", name: "DECOMPRESS_Z_ON_FLUSH", addr: 0x28010, count: 1, stride: 0x0, lo: 8, hi: 8, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0060", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_REG_SNOOP", addr: 0x28010, count: 1, stride: 0x0, lo: 9, hi: 9, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0061", reg: "DB_RENDER_OVERRIDE2", name: "DEPTH_BOUNDS_HIER_DEPTH_DISABLE", addr: 0x28010, count: 1, stride: 0x0, lo: 10, hi: 10, disp: Disp::Inert(Why::DepthAccel) },
    Field { id: "ctx-0062", reg: "DB_RENDER_OVERRIDE2", name: "SEPARATE_HIZS_FUNC_ENABLE", addr: 0x28010, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Refused(refusal::DB_HIER_FUNC_SEPARATE) },
    Field { id: "ctx-0063", reg: "DB_RENDER_OVERRIDE2", name: "HIZ_ZFUNC", addr: 0x28010, count: 1, stride: 0x0, lo: 12, hi: 14, disp: Disp::Refused(refusal::DB_HIER_FUNC_SEPARATE) },
    Field { id: "ctx-0064", reg: "DB_RENDER_OVERRIDE2", name: "HIS_SFUNC_FF", addr: 0x28010, count: 1, stride: 0x0, lo: 15, hi: 17, disp: Disp::Refused(refusal::DB_HIER_FUNC_SEPARATE) },
    Field { id: "ctx-0065", reg: "DB_RENDER_OVERRIDE2", name: "HIS_SFUNC_BF", addr: 0x28010, count: 1, stride: 0x0, lo: 18, hi: 20, disp: Disp::Refused(refusal::DB_HIER_FUNC_SEPARATE) },
    Field { id: "ctx-0066", reg: "DB_RENDER_OVERRIDE2", name: "PRESERVE_ZRANGE", addr: 0x28010, count: 1, stride: 0x0, lo: 21, hi: 21, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0067", reg: "DB_RENDER_OVERRIDE2", name: "PRESERVE_SRESULTS", addr: 0x28010, count: 1, stride: 0x0, lo: 22, hi: 22, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0068", reg: "DB_RENDER_OVERRIDE2", name: "DISABLE_FAST_PASS", addr: 0x28010, count: 1, stride: 0x0, lo: 23, hi: 23, disp: Disp::Inert(Why::HtileState) },
    Field { id: "ctx-0069", reg: "DB_RENDER_OVERRIDE2", name: "ALLOW_PARTIAL_RES_HIER_KILL", addr: 0x28010, count: 1, stride: 0x0, lo: 25, hi: 25, disp: Disp::Inert(Why::PrtGated) },
    Field { id: "ctx-0070", reg: "DB_RENDER_OVERRIDE2", name: "FORCE_VRS_RATE_FINE", addr: 0x28010, count: 1, stride: 0x0, lo: 26, hi: 26, disp: Disp::Inert(Why::VrsGated) },
    Field { id: "ctx-0071", reg: "DB_RENDER_OVERRIDE2", name: "CENTROID_COMPUTATION_MODE", addr: 0x28010, count: 1, stride: 0x0, lo: 27, hi: 28, disp: Disp::Inert(Why::CentroidMode) },
    Field { id: "ctx-0083", reg: "DB_DFSM_CONTROL", name: "PUNCHOUT_MODE", addr: 0x28038, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Refused(refusal::DFSM_PUNCHOUT_FORCED) },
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
    Field { id: "ctx-0094", reg: "DB_Z_INFO", name: "FORMAT", addr: 0x28040, count: 1, stride: 0x0, lo: 0, hi: 1, disp: Disp::Applied("format_table::depth_target_pc (Z_16, Z_24 and Z_32_FLOAT map alone and with stencil; Z_24 alone is X8_D24_UNORM_PACK32, covdbz3) and images/depth_formats.rs held (a format the device does not offer is depth_format_unoffered)") },
    Field { id: "ctx-0095", reg: "DB_Z_INFO", name: "NUM_SAMPLES", addr: 0x28040, count: 1, stride: 0x0, lo: 2, hi: 3, disp: Disp::Applied("nf/msaa.rs (the rasterizer count, every target equal or a named refusal)") },
    Field { id: "ctx-0097", reg: "DB_Z_INFO", name: "FAULT_BEHAVIOR", addr: 0x28040, count: 1, stride: 0x0, lo: 9, hi: 10, disp: Disp::Applied("images/prtfault.rs: a draw is cut over the pages of the plane that are not resident (FAULT_FAIL: no fragment there; FAULT_PASS: that plane's test passes there; FAULT_ONE: the compare against one where it is constant); FAULT_ZERO is the image's own zero") },
    Field { id: "ctx-0098", reg: "DB_Z_INFO", name: "ITERATE_FLUSH", addr: 0x28040, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0099", reg: "DB_Z_INFO", name: "PARTIALLY_RESIDENT", addr: 0x28040, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Inert(Why::PrtGated) },
    Field { id: "ctx-0100", reg: "DB_Z_INFO", name: "RESERVED_FIELD_1", addr: 0x28040, count: 1, stride: 0x0, lo: 13, hi: 15, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0102", reg: "DB_Z_INFO", name: "ITERATE_256", addr: 0x28040, count: 1, stride: 0x0, lo: 20, hi: 20, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0103", reg: "DB_Z_INFO", name: "DECOMPRESS_ON_N_ZPLANES", addr: 0x28040, count: 1, stride: 0x0, lo: 23, hi: 26, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0104", reg: "DB_Z_INFO", name: "ALLOW_EXPCLEAR", addr: 0x28040, count: 1, stride: 0x0, lo: 27, hi: 27, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0105", reg: "DB_Z_INFO", name: "READ_SIZE", addr: 0x28040, count: 1, stride: 0x0, lo: 28, hi: 28, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0107", reg: "DB_Z_INFO", name: "ZRANGE_PRECISION", addr: 0x28040, count: 1, stride: 0x0, lo: 31, hi: 31, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0110", reg: "DB_STENCIL_INFO", name: "FAULT_BEHAVIOR", addr: 0x28044, count: 1, stride: 0x0, lo: 9, hi: 10, disp: Disp::Applied("images/prtfault.rs: a draw is cut over the pages of the plane that are not resident (FAULT_FAIL: no fragment there; FAULT_PASS: that plane's test passes there; FAULT_ONE: the compare against one where it is constant); FAULT_ZERO is the image's own zero") },
    Field { id: "ctx-0111", reg: "DB_STENCIL_INFO", name: "ITERATE_FLUSH", addr: 0x28044, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0112", reg: "DB_STENCIL_INFO", name: "PARTIALLY_RESIDENT", addr: 0x28044, count: 1, stride: 0x0, lo: 12, hi: 12, disp: Disp::Inert(Why::PrtGated) },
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
    Field { id: "ctx-0282", reg: "DB_STENCILREFMASK_BF", name: "STENCILOPVAL_BF", addr: 0x28434, count: 1, stride: 0x0, lo: 24, hi: 31, disp: Disp::Applied("direct/part.rs RasterFacts::facts (face): the back face's stencil reference, mask, write mask and, read by REPLACE_OP and the logic operations, the op value (BACKFACE_ENABLE, DB_DEPTH_CONTROL bit 7); an op value taken from the pixel program's export is refused (stencil_export_unsupported)") },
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
    Field { id: "ctx-0478", reg: "DB_DEPTH_CONTROL", name: "DISABLE_COLOR_WRITES_ON_DEPTH_PASS", addr: 0x28800, count: 1, stride: 0x0, lo: 31, hi: 31, disp: Disp::Applied("targets.rs ColorSelect::of with depth_block::color_killed (bit 31 with bit 30 clear and a test that can fail: colour is written on no outcome, so no slot is written)") },
    Field { id: "ctx-0479", reg: "DB_EQAA", name: "MAX_ANCHOR_SAMPLES", addr: 0x28804, count: 1, stride: 0x0, lo: 0, hi: 2, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0480", reg: "DB_EQAA", name: "PS_ITER_SAMPLES", addr: 0x28804, count: 1, stride: 0x0, lo: 4, hi: 6, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0481", reg: "DB_EQAA", name: "MASK_EXPORT_NUM_SAMPLES", addr: 0x28804, count: 1, stride: 0x0, lo: 8, hi: 10, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0482", reg: "DB_EQAA", name: "ALPHA_TO_MASK_NUM_SAMPLES", addr: 0x28804, count: 1, stride: 0x0, lo: 12, hi: 14, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0483", reg: "DB_EQAA", name: "HIGH_QUALITY_INTERSECTIONS", addr: 0x28804, count: 1, stride: 0x0, lo: 16, hi: 16, disp: Disp::Applied("msaa::eqaa_single admits either value at 1x (PAL and RADV both set it at 1x), msaa::eqaa_multi requires it for MSAA") },
    Field { id: "ctx-0484", reg: "DB_EQAA", name: "INCOHERENT_EQAA_READS", addr: 0x28804, count: 1, stride: 0x0, lo: 17, hi: 17, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0485", reg: "DB_EQAA", name: "INTERPOLATE_COMP_Z", addr: 0x28804, count: 1, stride: 0x0, lo: 18, hi: 18, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0486", reg: "DB_EQAA", name: "INTERPOLATE_SRC_Z", addr: 0x28804, count: 1, stride: 0x0, lo: 19, hi: 19, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0487", reg: "DB_EQAA", name: "STATIC_ANCHOR_ASSOCIATIONS", addr: 0x28804, count: 1, stride: 0x0, lo: 20, hi: 20, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0488", reg: "DB_EQAA", name: "ALPHA_TO_MASK_EQAA_DISABLE", addr: 0x28804, count: 1, stride: 0x0, lo: 21, hi: 21, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0489", reg: "DB_EQAA", name: "OVERRASTERIZATION_AMOUNT", addr: 0x28804, count: 1, stride: 0x0, lo: 24, hi: 26, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0490", reg: "DB_EQAA", name: "ENABLE_POSTZ_OVERRASTERIZATION", addr: 0x28804, count: 1, stride: 0x0, lo: 27, hi: 27, disp: Disp::Refused(refusal::TARGET_EQAA_UNMODELED) },
    Field { id: "ctx-0491", reg: "CB_COLOR_CONTROL", name: "DISABLE_DUAL_QUAD", addr: 0x28808, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Inert(Why::DualQuad) },
    Field { id: "ctx-0492", reg: "CB_COLOR_CONTROL", name: "ENABLE_1FRAG_PS_INVOKE", addr: 0x28808, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Inert(Why::MsaaGated) },
    Field { id: "ctx-0493", reg: "CB_COLOR_CONTROL", name: "DEGAMMA_ENABLE", addr: 0x28808, count: 1, stride: 0x0, lo: 3, hi: 3, disp: Disp::Applied("targets::slot_info (FORMAT COLOR_8_8_8_8 with NUMBER_UNORM is decoded as NUMBER_SRGB, or stays UNORM with an sRGB-encoding pixel stage beside a logic operation: color_slot, conversion_holes, images::target_spec, draw::fold_need)") },
    Field { id: "ctx-0494", reg: "CB_COLOR_CONTROL", name: "MODE", addr: 0x28808, count: 1, stride: 0x0, lo: 4, hi: 6, disp: Disp::Refused(refusal::CB_MODE_UNSUPPORTED) },
    Field { id: "ctx-0497", reg: "DB_SHADER_CONTROL", name: "STENCIL_TEST_VAL_EXPORT_ENABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Applied("targets/stencil_export.rs decide (the compare and REPLACE_TEST read the exported value with this bit; the stored form keeps the export or the second form drops it, forms::kind::STENCIL_DROP; two references are stencil_export_replace_opval)") },
    Field { id: "ctx-0498", reg: "DB_SHADER_CONTROL", name: "STENCIL_OP_VAL_EXPORT_ENABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 2, hi: 2, disp: Disp::Applied("targets/stencil_export.rs decide (REPLACE_OP reads the exported value with this bit, the Z export having one stencil channel; same forms as ctx-0497)") },
    Field { id: "ctx-0499", reg: "DB_SHADER_CONTROL", name: "Z_ORDER", addr: 0x2880C, count: 1, stride: 0x0, lo: 4, hi: 5, disp: Disp::Applied("targets.rs ps_order (the program's declaration, or the late order, from Z_ORDER with DEPTH_BEFORE_SHADER and a memory-writing program; cgimgpsorder over round R6c)") },
    Field { id: "ctx-0503", reg: "DB_SHADER_CONTROL", name: "EXEC_ON_HIER_FAIL", addr: 0x2880C, count: 1, stride: 0x0, lo: 9, hi: 9, disp: Disp::Applied("targets.rs ps_order (set: the late order for a program that writes memory; cgimgpsorder over round R6c)") },
    Field { id: "ctx-0504", reg: "DB_SHADER_CONTROL", name: "EXEC_ON_NOOP", addr: 0x2880C, count: 1, stride: 0x0, lo: 10, hi: 10, disp: Disp::Applied("targets.rs ps_no_consumer (EXEC_ON_NOOP clear and no consumer of the program: the draw is built with no fragment stage, draw.rs issue; cgimgpsorder over round R6c)") },
    Field { id: "ctx-0505", reg: "DB_SHADER_CONTROL", name: "ALPHA_TO_MASK_DISABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 11, hi: 11, disp: Disp::Applied("drawstate.rs alpha_to_mask_on (the shader turns alpha to mask off: no alphaToCoverageEnable, whatever DB_ALPHA_TO_MASK says); read by alpha_to_coverage, ps_no_consumer, ps_draw_predicate and the stage decode") },
    Field { id: "ctx-0507", reg: "DB_SHADER_CONTROL", name: "CONSERVATIVE_Z_EXPORT", addr: 0x2880C, count: 1, stride: 0x0, lo: 13, hi: 14, disp: Disp::Refused(refusal::CONSERVATIVE_Z_EXPORT_RESERVED) },
    Field { id: "ctx-0508", reg: "DB_SHADER_CONTROL", name: "DUAL_QUAD_DISABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 15, hi: 15, disp: Disp::Inert(Why::DualQuad) },
    Field { id: "ctx-0509", reg: "DB_SHADER_CONTROL", name: "PRIMITIVE_ORDERED_PIXEL_SHADER", addr: 0x2880C, count: 1, stride: 0x0, lo: 16, hi: 16, disp: Disp::Applied("targets.rs pops_form (ordered pixel interlock where offered, ps_overlap_order_unoffered otherwise)") },
    Field { id: "ctx-0510", reg: "DB_SHADER_CONTROL", name: "EXEC_IF_OVERLAPPED", addr: 0x2880C, count: 1, stride: 0x0, lo: 17, hi: 17, disp: Disp::Inert(Why::ExecOverlap) },
    Field { id: "ctx-0511", reg: "DB_SHADER_CONTROL", name: "POPS_OVERLAP_NUM_SAMPLES", addr: 0x2880C, count: 1, stride: 0x0, lo: 20, hi: 22, disp: Disp::Applied("targets.rs pops_form: every overlap sample encoding (0 to 7) is the ordered pixel interlock form (covdbs2 row 82; Vulkan PixelInterlockOrderedEXT orders every overlap of a pixel)") },
    Field { id: "ctx-0512", reg: "DB_SHADER_CONTROL", name: "PRE_SHADER_DEPTH_COVERAGE_ENABLE", addr: 0x2880C, count: 1, stride: 0x0, lo: 23, hi: 23, disp: Disp::Refused(refusal::POST_DEPTH_COVERAGE_UNSUPPORTED) },
    Field { id: "ctx-0776", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_1", addr: 0x28ABC, count: 1, stride: 0x0, lo: 0, hi: 0, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0777", reg: "DB_HTILE_SURFACE", name: "FULL_CACHE", addr: 0x28ABC, count: 1, stride: 0x0, lo: 1, hi: 1, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0778", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_2", addr: 0x28ABC, count: 1, stride: 0x0, lo: 2, hi: 2, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0779", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_3", addr: 0x28ABC, count: 1, stride: 0x0, lo: 3, hi: 3, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0780", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_4", addr: 0x28ABC, count: 1, stride: 0x0, lo: 4, hi: 9, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0781", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_5", addr: 0x28ABC, count: 1, stride: 0x0, lo: 10, hi: 15, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0782", reg: "DB_HTILE_SURFACE", name: "DST_OUTSIDE_ZERO_TO_ONE", addr: 0x28ABC, count: 1, stride: 0x0, lo: 16, hi: 16, disp: Disp::Inert(Why::HtileEncoding) },
    Field { id: "ctx-0783", reg: "DB_HTILE_SURFACE", name: "RESERVED_FIELD_6", addr: 0x28ABC, count: 1, stride: 0x0, lo: 17, hi: 17, disp: Disp::Inert(Why::Reserved) },
    Field { id: "ctx-0785", reg: "DB_HTILE_SURFACE", name: "VRS_HTILE_ENCODING", addr: 0x28ABC, count: 1, stride: 0x0, lo: 19, hi: 20, disp: Disp::Inert(Why::VrsGated) },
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
    Field { id: "ctx-1000", reg: "CB_COLORn_VIEW", name: "SLICE_MAX", addr: 0x28C6C, count: 8, stride: 0x3C, lo: 13, hi: 25, disp: Disp::Applied("images::color_view_slices and images::create (every SLICE_MAX 0..8191 is the slot's array layers; a count above the device's maxImageArrayLayers is image_over_limit)") },
    Field { id: "ctx-1003", reg: "CB_COLORn_INFO", name: "FORMAT", addr: 0x28C70, count: 8, stride: 0x3C, lo: 2, hi: 6, disp: Disp::Refused(refusal::COLOR_FORMAT_UNMAPPED) },
    Field { id: "ctx-1004", reg: "CB_COLORn_INFO", name: "LINEAR_GENERAL", addr: 0x28C70, count: 8, stride: 0x3C, lo: 7, hi: 7, disp: Disp::Refused(refusal::TARGET_LINEAR_GENERAL_UNMODELED) },
    Field { id: "ctx-1005", reg: "CB_COLORn_INFO", name: "NUMBER_TYPE", addr: 0x28C70, count: 8, stride: 0x3C, lo: 8, hi: 10, disp: Disp::Refused(refusal::COLOR_FORMAT_UNMAPPED) },
    Field { id: "ctx-1006", reg: "CB_COLORn_INFO", name: "COMP_SWAP", addr: 0x28C70, count: 8, stride: 0x3C, lo: 11, hi: 12, disp: Disp::Refused(refusal::COLOR_FORMAT_UNMAPPED) },
    Field { id: "ctx-1007", reg: "CB_COLORn_INFO", name: "FAST_CLEAR", addr: 0x28C70, count: 8, stride: 0x3C, lo: 13, hi: 13, disp: Disp::Applied("images::target_spec compressed (the start hole target_dcc) and the colour bind's CMASK/FMASK plane check (planes::meta_aux_pending; a fill that maps samples to other samples is gathered by images::samplemap); the samples are the native image's") },
    Field { id: "ctx-1008", reg: "CB_COLORn_INFO", name: "COMPRESSION", addr: 0x28C70, count: 8, stride: 0x3C, lo: 14, hi: 14, disp: Disp::Applied("images::target_spec compressed (the start hole target_dcc), colorproof::aux_planes (the FMASK plane) and planes::meta_aux_pending (a fill that maps samples to other samples is gathered by images::samplemap); the samples are the native image\'s") },
    Field { id: "ctx-1009", reg: "CB_COLORn_INFO", name: "BLEND_CLAMP", addr: 0x28C70, count: 8, stride: 0x3C, lo: 15, hi: 15, disp: Disp::Applied("targets.rs conversion_holes (named holes blend_clamp_off_vulkan_clamps and blend_clamp_on_vulkan_does_not_clamp; the draw is made)") },
    Field { id: "ctx-1010", reg: "CB_COLORn_INFO", name: "BLEND_BYPASS", addr: 0x28C70, count: 8, stride: 0x3C, lo: 16, hi: 16, disp: Disp::Applied("draw.rs state_of_faces (the slot is drawn with blend off; targetstate::slot_bypasses_blend, census blend_bypass_writes_source)") },
    Field { id: "ctx-1011", reg: "CB_COLORn_INFO", name: "SIMPLE_FLOAT", addr: 0x28C70, count: 8, stride: 0x3C, lo: 17, hi: 17, disp: Disp::Applied("targetstate::rows_of (both values taken, no Vulkan word; census target_simple_float:<v>)") },
    Field { id: "ctx-1012", reg: "CB_COLORn_INFO", name: "ROUND_MODE", addr: 0x28C70, count: 8, stride: 0x3C, lo: 18, hi: 18, disp: Disp::Applied("targets.rs conversion_holes (named hole round_mode_off_format_rule; the draw is made)") },
    Field { id: "ctx-1013", reg: "CB_COLORn_INFO", name: "CMASK_IS_LINEAR", addr: 0x28C70, count: 8, stride: 0x3C, lo: 19, hi: 19, disp: Disp::Applied("images::target_spec::cmask_bind (CMASK_IS_LINEAR: a linear CMASK has no extent any source gives, `target_meta_extent_unproven`)") },
    Field { id: "ctx-1014", reg: "CB_COLORn_INFO", name: "BLEND_OPT_DONT_RD_DST", addr: 0x28C70, count: 8, stride: 0x3C, lo: 20, hi: 22, disp: Disp::Applied("targets::blend_opt_consistent via tables::blend_opt_holds (2 to 7 taken where the blend equation shows it changes no result; else target_blend_opt_forced)") },
    Field { id: "ctx-1015", reg: "CB_COLORn_INFO", name: "BLEND_OPT_DISCARD_PIXEL", addr: 0x28C70, count: 8, stride: 0x3C, lo: 23, hi: 25, disp: Disp::Applied("targets::blend_opt_consistent via tables::blend_opt_holds (2 to 7 taken where the blend equation shows it changes no result; else target_blend_opt_forced)") },
    Field { id: "ctx-1016", reg: "CB_COLORn_INFO", name: "FMASK_COMPRESSION_DISABLE", addr: 0x28C70, count: 8, stride: 0x3C, lo: 26, hi: 26, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1017", reg: "CB_COLORn_INFO", name: "FMASK_COMPRESS_1FRAG_ONLY", addr: 0x28C70, count: 8, stride: 0x3C, lo: 27, hi: 27, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1019", reg: "CB_COLORn_INFO", name: "CMASK_ADDR_TYPE", addr: 0x28C70, count: 8, stride: 0x3C, lo: 29, hi: 30, disp: Disp::Applied("images::target_spec::cmask_bind (CMASK_ADDR_TYPE: 0 tiled and 2 compatible share addrlib HwlComputeCmaskInfo extent, 1 linear is `target_meta_extent_unproven`)") },
    Field { id: "ctx-1020", reg: "CB_COLORn_INFO", name: "NBC_TILING", addr: 0x28C70, count: 8, stride: 0x3C, lo: 31, hi: 31, disp: Disp::Refused(refusal::TARGET_NBC_TILING_UNMODELED) },
    Field { id: "ctx-1021", reg: "CB_COLORn_ATTRIB", name: "TILE_MODE_INDEX", addr: 0x28C74, count: 8, stride: 0x3C, lo: 0, hi: 4, disp: Disp::Inert(Why::Legacy) },
    Field { id: "ctx-1022", reg: "CB_COLORn_ATTRIB", name: "FMASK_TILE_MODE_INDEX", addr: 0x28C74, count: 8, stride: 0x3C, lo: 5, hi: 9, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1023", reg: "CB_COLORn_ATTRIB", name: "FMASK_BANK_HEIGHT", addr: 0x28C74, count: 8, stride: 0x3C, lo: 10, hi: 11, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1024", reg: "CB_COLORn_ATTRIB", name: "NUM_SAMPLES", addr: 0x28C74, count: 8, stride: 0x3C, lo: 12, hi: 14, disp: Disp::Applied("nf/msaa.rs (the rasterizer count, every target equal or a named refusal)") },
    Field { id: "ctx-1025", reg: "CB_COLORn_ATTRIB", name: "NUM_FRAGMENTS", addr: 0x28C74, count: 8, stride: 0x3C, lo: 15, hi: 16, disp: Disp::Applied("nf/msaa.rs (the rasterizer count, every target equal or a named refusal)") },
    Field { id: "ctx-1026", reg: "CB_COLORn_ATTRIB", name: "FORCE_DST_ALPHA_1", addr: 0x28C74, count: 8, stride: 0x3C, lo: 17, hi: 17, disp: Disp::Applied("drawstate::forced_dst_alpha_equation and native_pass::tables::force_dst_alpha_one (the blend reads the destination alpha as 1; the inexact forms are force_dst_alpha_unexpressible)") },
    Field { id: "ctx-1027", reg: "CB_COLORn_ATTRIB", name: "DISABLE_FMASK_NOFETCH_OPT", addr: 0x28C74, count: 8, stride: 0x3C, lo: 18, hi: 18, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1028", reg: "CB_COLORn_ATTRIB", name: "LIMIT_COLOR_FETCH_TO_256B_MAX", addr: 0x28C74, count: 8, stride: 0x3C, lo: 19, hi: 19, disp: Disp::Inert(Why::FetchSize) },
    Field { id: "ctx-1029", reg: "CB_COLORn_DCC_CONTROL", name: "OVERWRITE_COMBINER_DISABLE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 0, hi: 0, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1030", reg: "CB_COLORn_DCC_CONTROL", name: "KEY_CLEAR_ENABLE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 1, hi: 1, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1031", reg: "CB_COLORn_DCC_CONTROL", name: "MAX_UNCOMPRESSED_BLOCK_SIZE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 2, hi: 3, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1032", reg: "CB_COLORn_DCC_CONTROL", name: "MIN_COMPRESSED_BLOCK_SIZE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 4, hi: 4, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1033", reg: "CB_COLORn_DCC_CONTROL", name: "MAX_COMPRESSED_BLOCK_SIZE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 5, hi: 6, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1034", reg: "CB_COLORn_DCC_CONTROL", name: "COLOR_TRANSFORM", addr: 0x28C78, count: 8, stride: 0x3C, lo: 7, hi: 8, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1035", reg: "CB_COLORn_DCC_CONTROL", name: "INDEPENDENT_64B_BLOCKS", addr: 0x28C78, count: 8, stride: 0x3C, lo: 9, hi: 9, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1036", reg: "CB_COLORn_DCC_CONTROL", name: "LOSSY_RGB_PRECISION", addr: 0x28C78, count: 8, stride: 0x3C, lo: 10, hi: 13, disp: Disp::Inert(Why::DccLossy) },
    Field { id: "ctx-1037", reg: "CB_COLORn_DCC_CONTROL", name: "LOSSY_ALPHA_PRECISION", addr: 0x28C78, count: 8, stride: 0x3C, lo: 14, hi: 17, disp: Disp::Inert(Why::DccLossy) },
    Field { id: "ctx-1038", reg: "CB_COLORn_DCC_CONTROL", name: "DISABLE_CONSTANT_ENCODE_REG", addr: 0x28C78, count: 8, stride: 0x3C, lo: 18, hi: 18, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1039", reg: "CB_COLORn_DCC_CONTROL", name: "ENABLE_CONSTANT_ENCODE_REG_WRITE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 19, hi: 19, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1040", reg: "CB_COLORn_DCC_CONTROL", name: "INDEPENDENT_128B_BLOCKS", addr: 0x28C78, count: 8, stride: 0x3C, lo: 20, hi: 20, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1041", reg: "CB_COLORn_DCC_CONTROL", name: "SKIP_LOW_COMP_RATIO", addr: 0x28C78, count: 8, stride: 0x3C, lo: 21, hi: 21, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1042", reg: "CB_COLORn_DCC_CONTROL", name: "DCC_COMPRESS_DISABLE", addr: 0x28C78, count: 8, stride: 0x3C, lo: 22, hi: 22, disp: Disp::Inert(Why::DccMetadata) },
    Field { id: "ctx-1043", reg: "CB_COLORn_CMASK", name: "CMASK_BASE", addr: 0x28C7C, count: 8, stride: 0x3C, lo: 0, hi: 31, disp: Disp::Applied("images::colorproof::aux_planes (read only for a plane its flag names; zero is target_base_unproven) and planes::meta_aux_pending") },
    Field { id: "ctx-1044", reg: "CB_COLORn_CMASK_SLICE", name: "TILE_MAX", addr: 0x28C80, count: 8, stride: 0x3C, lo: 0, hi: 13, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1045", reg: "CB_COLORn_FMASK", name: "FMASK_BASE", addr: 0x28C84, count: 8, stride: 0x3C, lo: 0, hi: 31, disp: Disp::Applied("images::colorproof::aux_planes (read only for a plane its flag names; zero is target_base_unproven) and planes::meta_aux_pending") },
    Field { id: "ctx-1046", reg: "CB_COLORn_FMASK_SLICE", name: "TILE_MAX", addr: 0x28C88, count: 8, stride: 0x3C, lo: 0, hi: 21, disp: Disp::Inert(Why::MetaAbsent) },
    Field { id: "ctx-1051", reg: "CB_COLORn_CMASK_BASE_EXT", name: "BASE_ADDR_HI", addr: 0x28E60, count: 8, stride: 0x4, lo: 0, hi: 7, disp: Disp::Applied("images::colorproof::aux_planes (the base extension, read with its plane)") },
    Field { id: "ctx-1052", reg: "CB_COLORn_FMASK_BASE_EXT", name: "BASE_ADDR_HI", addr: 0x28E80, count: 8, stride: 0x4, lo: 0, hi: 7, disp: Disp::Applied("images::colorproof::aux_planes (the base extension, read with its plane)") },
    Field { id: "ctx-1060", reg: "CB_COLORn_ATTRIB3", name: "FMASK_SW_MODE", addr: 0x28EE0, count: 8, stride: 0x4, lo: 19, hi: 23, disp: Disp::Applied("images::target_spec::fmask_extent (FMASK_SW_MODE: the swizzle mode of metaclear::fmask_size; every mode but 64KB_Z_X is outside addrlib Gfx10ZSwModeMask or has no block size on the console's non RB+ library: `target_meta_layout_invalid`)") },
    Field { id: "ctx-1061", reg: "CB_COLORn_ATTRIB3", name: "RESOURCE_TYPE", addr: 0x28EE0, count: 8, stride: 0x4, lo: 24, hi: 25, disp: Disp::Refused(refusal::TARGET_RESOURCE_TYPE_UNMODELED) },
    Field { id: "ctx-1062", reg: "CB_COLORn_ATTRIB3", name: "CMASK_PIPE_ALIGNED", addr: 0x28EE0, count: 8, stride: 0x4, lo: 26, hi: 26, disp: Disp::Applied("images::target_spec::cmask_bind (CMASK_PIPE_ALIGNED: addrlib HwlComputeCmaskInfo needs a pipe aligned CMASK, metaclear::cmask_size; clear is `target_meta_layout_invalid`)") },
    Field { id: "ctx-1063", reg: "CB_COLORn_ATTRIB3", name: "RESOURCE_LEVEL", addr: 0x28EE0, count: 8, stride: 0x4, lo: 27, hi: 29, disp: Disp::Inert(Why::ResourceLevel) },
    Field { id: "ctx-1065", reg: "CB_COLORn_ATTRIB3", name: "VRS_RATE_HINT_ENABLE", addr: 0x28EE0, count: 8, stride: 0x4, lo: 31, hi: 31, disp: Disp::Inert(Why::MetaAbsent) },
];

#[cfg(test)]
pub(in crate::gpu::native_frame) mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    /// `export_enable_empty_color_no_write`: the write mask of every location follows the program's real outputs. A pixel program whose only
    /// export to slot 0 has EN=0 (and a real one to slot 2) gets mask 0 at slot 0 and every slot it never exports, while the draw's
    /// CB_TARGET_MASK and SPI_SHADER_COL_FORMAT would otherwise write them; a program with a real slot-0 export is unchanged.
    #[test]
    fn a_no_write_export_gives_its_location_a_zero_write_mask() {
        let mut spec = crate::gpu::native_frame::stagedecode::common_spec_of(&crate::gpu::native_frame::stagedecode::DeviceFacts::default(), rdna::translate::Stage::Fragment);
        for slot in 0..8 {
            spec.mrt[slot] = rdna::translate::MrtSpec { export_format: 1, class: 0, swz: 0 };
        }
        let export = |target: u32, en: u32| 0xf800_0000 | 1 << 11 | target << 4 | en;
        let mut regs = Regs::default();
        set(&mut regs, 0x28238, 0xFFFF_FFFF);
        set(&mut regs, 0x2823C, 0xFFFF_FFFF);
        set(&mut regs, 0x28714, 0x1111_1111);
        for (words, expected) in [
            ([export(0, 0), 0, export(2, 0xf), 0, 0xbf81_0000], [0u8, 0, 0xF, 0, 0, 0, 0, 0]),
            ([export(0, 0xf), 0, export(2, 0xf), 0, 0xbf81_0000], [0xF, 0, 0xF, 0, 0, 0, 0, 0]),
        ] {
            let code = rdna::decode_native_program(&words).unwrap();
            let out = rdna::translate::translate_for_stage(&code, &rdna::analysis::Plan::default(), &spec, rdna::translate::SgFrame::Exact32, 32, false).unwrap();
            let sel = ColorSelect::of(&regs, out.mrt_mask);
            assert_eq!(std::array::from_fn::<u8, 8, _>(|i| sel.mask(i)), expected, "{words:x?}");
        }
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

    /// covcb2t 0039: CB_COLORn_INFO.NBC_TILING (bit 31) 0 decodes; 1 stays `target_nbc_tiling_unmodeled`. The register database
    /// (`gfx103.json`, Linux `gc_10_3_0_sh_mask.h`) names the bit and no enum, and neither Mesa `ac_init_gfx10_cb_surface` nor PAL's colour target
    /// view ever sets it (Mesa places a non block compressed view by base offset and MIP_LEVEL): no text says what it changes, so no PS5 result
    /// is known and the refusal stays. Every other INFO bit that is no refusal keeps decoding.
    #[test]
    fn covcb2t_nbc_tiling_both_values() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        color0(&mut r);
        assert!(decode(&r, sel(&r)).is_ok());
        let info = ctx(&r, 0x28C70);
        set(&mut r, 0x28C70, info | (1 << 31));
        assert_eq!(decode(&r, sel(&r)).err(), Some(refusal::TARGET_NBC_TILING_UNMODELED));
        set(&mut r, 0x28C70, info);
        assert!(decode(&r, sel(&r)).is_ok());
    }

    /// covcb2t2r: a colour target whose COMP_SWAP has no Vulkan format of its bytes decodes to the plain format of the bytes with its order
    /// (`ColorTarget::swap`, the form key's nibble); a native swapped format and the identity keep nibble 0, and an order no source defines
    /// (one channel ALT) stays `color_format_unmapped`. Must change nothing: the title's RG16F target decodes as it did.
    #[test]
    fn covcb2t2r_colour_target_order_is_decoded() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let decoded = |layout: u32, kind: u32, swap: u32| {
            let mut r = Regs::new();
            color0(&mut r);
            set(&mut r, 0x28C70, (layout << 2) | (kind << 8) | (swap << 11));
            decode(&r, sel(&r)).map(|(t, _)| t.colors[0].map(|c| (c.format, c.swz)))
        };
        let z = |channels: u8, swap: u8| u32::from(rdna::translate::mrt_swz(channels, swap).unwrap());
        assert_eq!(decoded(5, 7, 0), Ok(Some((vk::Format::R16G16_SFLOAT, 0))));
        assert_eq!(decoded(5, 7, 1), Ok(Some((vk::Format::R16G16_SFLOAT, z(2, 1)))));
        assert_eq!(decoded(5, 7, 2), Ok(Some((vk::Format::R16G16_SFLOAT, z(2, 2)))));
        assert_eq!(decoded(12, 7, 3), Ok(Some((vk::Format::R16G16B16A16_SFLOAT, z(4, 3)))));
        assert_eq!(decoded(10, 0, 1), Ok(Some((vk::Format::B8G8R8A8_UNORM, 0))));
        assert_eq!(decoded(10, 0, 2), Ok(Some((vk::Format::R8G8B8A8_UNORM, z(4, 2)))));
        assert_eq!(decoded(1, 0, 3), Ok(Some((vk::Format::R8_UNORM, z(1, 3)))));
        assert_eq!(decoded(1, 0, 1), Err(refusal::COLOR_FORMAT_UNMAPPED));
    }

    /// covcb2t2r2b: a colour target whose bytes no Vulkan format has decodes to the unsigned format of the element with the pack code in `swz`
    /// (the form key's high bits); an ENDIAN no rule defines keeps the plan without it (the bind refuses it, as it always did); a depth-like layout
    /// with a type no source gives it stays `color_format_unmapped`. Must change nothing: the plain and permuted targets decode as they did.
    #[test]
    fn covcb2t2r2b_packed_colour_target_is_decoded() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let decoded = |layout: u32, kind: u32, swap: u32, endian: u32| {
            let mut r = Regs::new();
            color0(&mut r);
            set(&mut r, 0x28C70, (layout << 2) | (kind << 8) | (swap << 11) | endian);
            decode(&r, sel(&r)).map(|(t, _)| t.colors[0].map(|c| (c.format, c.swz)))
        };
        let code = rdna::translate::cbpack::code_of;
        assert_eq!(decoded(10, 2, 0, 0), Ok(Some((vk::Format::R32_UINT, code(10, 2, 0, 0)))));
        assert_eq!(decoded(1, 3, 3, 0), Ok(Some((vk::Format::R8_UINT, code(1, 3, 3, 0)))));
        assert_eq!(decoded(8, 4, 2, 0), Ok(Some((vk::Format::R32_UINT, code(8, 4, 2, 0)))));
        assert_eq!(decoded(12, 7, 0, 3), Ok(Some((vk::Format::R32G32_UINT, code(12, 7, 0, 3)))));
        assert_eq!(decoded(14, 4, 0, 2), Ok(Some((vk::Format::R32G32B32A32_UINT, code(14, 4, 0, 2)))));
        // The ENDIAN no rule defines (8IN64 on 8_8_8_8): the plan without it, which the bind refuses (`target_endian_unmapped`).
        assert_eq!(decoded(10, 0, 0, 3), Ok(Some((vk::Format::R8G8B8A8_UNORM, 0))));
        // The depth-like layouts take UNORM and UINT (8_24, 24_8) and FLOAT (X24_8_32_FLOAT); other types stay unmapped, as do the layouts past them.
        assert_eq!(decoded(20, 0, 0, 0), Ok(Some((vk::Format::R32_UINT, code(20, 0, 0, 0)))));
        assert_eq!(decoded(22, 7, 0, 0), Ok(Some((vk::Format::R32G32_UINT, code(22, 7, 0, 0)))));
        for (layout, kind) in [(20, 7), (21, 1), (22, 0), (23, 0), (24, 0), (31, 0)] {
            assert_eq!(decoded(layout, kind, 0, 0), Err(refusal::COLOR_FORMAT_UNMAPPED), "layout {layout} type {kind}");
        }
        assert_eq!(decoded(5, 7, 0, 0), Ok(Some((vk::Format::R16G16_SFLOAT, 0))));
        assert_eq!(decoded(10, 0, 2, 0), Ok(Some((vk::Format::R8G8B8A8_UNORM, u32::from(rdna::translate::mrt_swz(4, 2).unwrap())))));
    }

    /// fixm4tgt: the run-all geometry decode credits only the native stop (`decode_with`'s first refusal); a refusal after it (the draw's
    /// post-depth coverage field, after the slot's field) is a research line. A clean slot is strict's decode with no failing rule and no research.
    #[test]
    fn fixm4tgt_geometry_observe_seals_only_the_native_stop() {
        use crate::gpu::native_frame::issue::allwhy::Evidence;
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let modes = crate::gpu::offer_modes::current();
        let mut r = Regs::new();
        color0(&mut r);
        assert!(decode(&r, sel(&r)).is_ok());
        let mut clean = Evidence::default();
        observe_geometry(&r, Some(sel(&r)), &modes, &mut clean);
        assert!(!clean.has_failure());
        assert!(!clean.reason_lines().iter().any(|line| line.starts_with("research ")), "{:#?}", clean.reason_lines());
        set(&mut r, 0x28C70, (5 << 2) | (7 << 8) | (1 << 7));
        set(&mut r, 0x2880C, 1 << 23);
        set(&mut r, 0x286CC, 1 << 14);
        assert_eq!(decode(&r, sel(&r)).err(), Some(refusal::TARGET_LINEAR_GENERAL_UNMODELED));
        let mut evidence = Evidence::default();
        observe_geometry(&r, Some(sel(&r)), &modes, &mut evidence);
        let lines = evidence.reason_lines();
        assert!(evidence.contains(refusal::TARGET_LINEAR_GENERAL_UNMODELED));
        assert!(!evidence.contains(refusal::POST_DEPTH_COVERAGE_UNSUPPORTED));
        assert_eq!(lines.iter().filter(|line| line.starts_with("failure ")).count(), 1, "{lines:#?}");
        let research = format!("research {}: after native stop at {}", refusal::POST_DEPTH_COVERAGE_UNSUPPORTED, refusal::TARGET_LINEAR_GENERAL_UNMODELED);
        assert!(lines.contains(&research), "{lines:#?}");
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

    /// covcb2t2r2a COVCB-0024 and COVCB-0069: a volume slot (RESOURCE_TYPE 2) and a linear-general buffer view decode to the slot the draw binds: the volume with
    /// its z slices as `slices` and `volume` set, the row at the byte base BASE * 256 + SLICE_START with one slice; a plain 2D slot is as it was.
    #[test]
    fn a_volume_slot_and_a_linear_row_slot_decode() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        color0(&mut r);
        set(&mut r, 0x28C6C, 2 | (4 << 13));
        set(&mut r, 0x28EE0, (9 << 14) | (2 << 24) | 15);
        let c = decode(&r, sel(&r)).unwrap().0.colors[0].unwrap();
        assert_eq!((c.base, c.slices, c.volume, c.sw_mode, c.first_layer(), c.layers_of(3)), (0x10d0980000, (2, 4), true, 9, 0, 1));
        // The same words with RESOURCE_TYPE 1 are the array they were (a 2D array of 16 layers), and 3 stays refused.
        set(&mut r, 0x28EE0, (9 << 14) | (1 << 24) | 15);
        let c = decode(&r, sel(&r)).unwrap().0.colors[0].unwrap();
        assert_eq!((c.slices, c.volume, c.first_layer(), c.layers_of(3)), ((2, 4), false, 2, 3));
        set(&mut r, 0x28EE0, (9 << 14) | (3 << 24) | 15);
        assert_eq!(decode(&r, sel(&r)).err(), Some(refusal::TARGET_RESOURCE_TYPE_UNMODELED));
        // A slice past the depth.
        set(&mut r, 0x28EE0, (9 << 14) | (2 << 24) | 3);
        assert_eq!(decode(&r, sel(&r)).err(), Some(crate::gpu::native_frame::images::name::TARGET_VIEW));

        let mut r = Regs::new();
        color0(&mut r);
        set(&mut r, 0x28C70, (5 << 2) | (7 << 8) | (1 << 7));
        set(&mut r, 0x28C6C, 5);
        set(&mut r, 0x28EC0, 99 << 14);
        set(&mut r, 0x28EE0, 0);
        let c = decode(&r, sel(&r)).unwrap().0.colors[0].unwrap();
        assert_eq!((c.base, c.width, c.height, c.slices, c.sw_mode, c.volume), (0x10d0980005, 100, 1, (0, 0), 0, false));
        // Any word PAL's buffer view does not write keeps the refusal: a swizzle mode, a second row, a slice range.
        for (addr, word) in [(0x28EE0u32, 27u32 << 14), (0x28EC0, (99 << 14) | 1), (0x28C6C, 5 | (1 << 13))] {
            let mut q = r.clone();
            set(&mut q, addr, word);
            assert_eq!(decode(&q, sel(&q)).err(), Some(refusal::TARGET_LINEAR_GENERAL_UNMODELED), "{addr:#x}");
        }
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
    fn attachment_free_area_contains_the_window_adjusted_scissor() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        screen_scissor(&mut r, 0x4000, 0x4000);
        set(&mut r, 0x28204, 0x8000_0000);
        set(&mut r, 0x28208, 0x4000_4000);
        set(&mut r, 0x28240, 0x8000_0000);
        set(&mut r, 0x28244, 0x0870_0F00);
        set(&mut r, 0x28200, (32 << 16) | 64);
        let area = |r: &Regs| decode(r, ColorSelect::of(r, 0)).unwrap().0.attachless;
        assert_eq!(area(&r), Some((3840, 2160)), "the saved scissor words opt out");

        set(&mut r, 0x28240, 0);
        set(&mut r, 0x28244, 0x0438_0780);
        assert_eq!(area(&r), Some((1984, 1112)));

        set(&mut r, 0x28200, (u32::from((-32i16) as u16) << 16) | u32::from((-64i16) as u16));
        assert_eq!(area(&r), Some((1856, 1048)));

        set(&mut r, 0x28200, 0);
        assert_eq!(area(&r), Some((1920, 1080)));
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
        // With a plane bound the clears refuse by the attachless row (the plane is not tested or written); the copies are the copy draw's (covdbs4c,
        // `depth_block::copy_of`: the plane a copy bit names is read, so the draw is not attachless) and the copy's own rule names what this draw lacks: it
        // writes no colour slot (`db_copy_target`), or the plane it names is not the one bound (`db_copy_plane_absent`, the stencil copy of a depth-only
        // plane). The copy parameters (COPY_CENTROID, COPY_SAMPLE) with both copy bits clear name nothing, and DECOMPRESS_ENABLE is HTILE only
        // (`depth_block`): admitted.
        set(&mut r, 0x28040, 1);
        for bit in [0x1u32, 0x2, 0x4, 0x8] {
            set(&mut r, 0x28000, 0x10 | bit);
            if bit == 1 {
                // Second pass (covdbs2 row 1): a depth clear of the bound depth plane is the draw state of `depth_block::clear_refusal`'s domain, so the word is
                // not refused as a DB_RENDER_CONTROL bit; with a depth test that can fail it is named for the plane.
                assert_ne!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::DB_RENDER_CONTROL_UNSUPPORTED), "DB_RENDER_CONTROL {:#x}", 0x10 | bit);
                set(&mut r, 0x28800, 2 | (1 << 4));
                assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::DEPTH_CLEAR_UNSUPPORTED), "DB_RENDER_CONTROL {:#x}, ZFUNC LESS", 0x10 | bit);
                set(&mut r, 0x28800, 0);
                continue;
            }
            let got = decode(&r, ColorSelect::of(&r, 0));
            match bit {
                // A depth copy of the bound depth plane with no colour slot to write.
                0x4 => assert_eq!(got, Err(refusal::DB_COPY_TARGET), "DB_RENDER_CONTROL {:#x}", 0x10 | bit),
                // A stencil copy of a plane with no stencil aspect.
                0x8 => assert_eq!(got, Err(refusal::DB_COPY_PLANE_ABSENT), "DB_RENDER_CONTROL {:#x}", 0x10 | bit),
                // A stencil clear of a plane with no stencil aspect (bit 1), by the attachless row.
                _ => assert_eq!(got, Err(refusal::ATTACHLESS_DB_RENDER_CONTROL), "DB_RENDER_CONTROL {:#x}", 0x10 | bit),
            }
        }
        for word in [0x80u32, 0x100, 0xF00, 0x1000, 0x1F80] {
            set(&mut r, 0x28000, 0x10 | word);
            assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok(), "DB_RENDER_CONTROL {:#x}", 0x10 | word);
            // With a copy bit beside them the draw is a copy and the copy's rule refuses it by name (`depth_block::copy_of`, in its order): the stencil copy
            // of this depth-only plane has no plane; the depth copy reads a sample of the one-sample plane (COPY_CENTROID set, or COPY_SAMPLE 0, else
            // `db_copy_sample`), then has no colour slot to write.
            let (centroid, sample) = (word & 0x80 != 0, (word >> 8) & 0xF);
            set(&mut r, 0x28000, 0x10 | word | 0x4);
            let want = if centroid || sample == 0 { refusal::DB_COPY_TARGET } else { refusal::DB_COPY_SAMPLE };
            assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(want), "DB_RENDER_CONTROL {:#x}", 0x10 | word | 0x4);
            set(&mut r, 0x28000, 0x10 | word | 0x8);
            assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Err(refusal::DB_COPY_PLANE_ABSENT), "DB_RENDER_CONTROL {:#x}", 0x10 | word | 0x8);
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
        // 16_16_16_16 with number type 6 (sRGB) is not admitted (covcb2t2r2b: its USCALED is).
        set(&mut r, 0x28C70, (12 << 2) | (6 << 8));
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
        // Z_24 alone is X8_D24_UNORM_PACK32 (covdbz3, see `format_table::depth_target_pc`); with stencil it is D24_UNORM_S8_UINT (covdbz2).
        set(&mut r, 0x28040, 2);
        set(&mut r, 0x28044, 0);
        set(&mut r, 0x28800, 1 | 2 | 4);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.depth.unwrap().format, vk::Format::X8_D24_UNORM_PACK32);
        set(&mut r, 0x28044, 1);
        assert_eq!(decode(&r, ColorSelect::of(&r, 0)).unwrap().0.depth.unwrap().format, vk::Format::D24_UNORM_S8_UINT);
    }

    /// covdbz4: the stencil alone (DB_Z_INFO.FORMAT 0 with DB_STENCIL_INFO.FORMAT 1) is a depth target with the stencil plane only: the surface's
    /// base is the stencil plane's, the depth plane is not bound, and the depth bias has no attachment to read (nothing to bias).
    #[test]
    fn covdbz4_stencil_only_decodes_without_a_depth_plane() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = Regs::new();
        set(&mut r, 0x28040, 0);
        set(&mut r, 0x28044, 1);
        set(&mut r, 0x2801C, (511 << 16) | 1023);
        set(&mut r, 0x2804C, (0x1102790000u64 >> 8) as u32);
        set(&mut r, 0x28054, (0x1102790000u64 >> 8) as u32);
        set(&mut r, 0x2806C, (0x1102790000u64 >> 40) as u32);
        // Stencil test on, stencil write mask set (DB_DEPTH_CONTROL STENCIL_ENABLE bit 0); no depth test.
        set(&mut r, 0x28800, 1);
        let (t, facts) = decode(&r, ColorSelect::of(&r, 0)).unwrap();
        let d = t.depth.unwrap();
        assert_eq!((d.base, d.stencil_base, d.width, d.height), (0x1102790000, 0x1102790000, 1024, 512));
        assert_eq!((d.format, d.guest, d.has_depth, d.has_stencil), (vk::Format::S8_UINT, vk::Format::S8_UINT, false, true));
        assert!(!facts.z_test);
        assert_eq!(d.bias_format(), None, "no depth plane: nothing to bias");
        // With the depth plane bound the format is the bias's.
        let mut both = r.clone();
        set(&mut both, 0x28040, 3);
        set(&mut both, 0x28048, (0x1102590000u64 >> 8) as u32);
        set(&mut both, 0x28050, (0x1102590000u64 >> 8) as u32);
        set(&mut both, 0x28068, (0x1102590000u64 >> 40) as u32);
        let d = decode(&both, ColorSelect::of(&both, 0)).unwrap().0.depth.unwrap();
        assert_eq!((d.bias_format(), d.guest), (Some(vk::Format::D32_SFLOAT_S8_UINT), vk::Format::D32_SFLOAT_S8_UINT));
        // Under a made-up device report the held format is the one that device offers, the guest format stays the guest's.
        use super::super::images::depth_formats::{with_made_up_offer, DepthOffer};
        let d = with_made_up_offer(DepthOffer { d24_s8: true, ..DepthOffer::NONE }, || decode(&r, ColorSelect::of(&r, 0)).unwrap().0.depth.unwrap());
        assert_eq!((d.format, d.guest, d.has_depth, d.bias_format()), (vk::Format::D24_UNORM_S8_UINT, vk::Format::S8_UINT, false, None));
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
        // The test value export alone with NEVER on the compare (it reads no reference) and KEEP operations: nothing reads the exported value, so the
        // draw runs on every device (second pass, row 70).
        set(&mut r, 0x2880C, 2);
        assert!(decode_with(&r, sel(&r), &modes_offering(false)).is_ok());
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
        // The test value export with the compare EQUAL (it reads the exported value): `FragStencilRefEXT` where the device offers the extension,
        // run as the passes of the class plan where it does not (`stencil_export_plan`, unit N22-PS4: the recorder draws the passes, then the draw).
        set(&mut r, 0x28800, 1 | (2 << 8));
        assert!(decode_with(&r, sel(&r), &modes_offering(false)).is_ok());
        assert!(matches!(
            stencil_export_plan(&r, &modes_offering(false), &ds_regs(&r, true, true).facts(), true, true),
            Ok(StencilExportPlan::Classes(_))
        ));
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
        // Op value export, front face EQUAL: the compare reads the register's test value (bit 1 clear), and no operation reads the op value: the module
        // without the export (`Form::Drop`), on every device (second pass, row 71).
        set(&mut r, 0x2880C, 4);
        for offered in [true, false] {
            assert!(decode_with(&r, sel(&r), &modes_offering(offered)).is_ok());
        }
        // Both faces ALWAYS and every operation KEEP: the exported values are never read, the draw is not refused.
        set(&mut r, 0x2880C, 6);
        set(&mut r, 0x28800, 1 | (1 << 7) | (7 << 8) | (7 << 20));
        for offered in [true, false] {
            assert!(decode_with(&r, sel(&r), &modes_offering(offered)).is_ok());
        }
        // The same with one operation REPLACE_TEST on a clear write mask: it stores no bit, the draw runs.
        set(&mut r, 0x2842C, 3 << 4);
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
        // With a write mask the REPLACE_TEST store reads the test value: the exported one with bit 1 (where the extension is offered), the register's without.
        set(&mut r, 0x28430, 0xFF << 16);
        set(&mut r, 0x2880C, 2);
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
        assert!(decode_with(&r, sel(&r), &modes_offering(false)).is_ok());
        set(&mut r, 0x2880C, 4);
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
        // Both kinds of reader that can run (the compare reads the exported test value, the REPLACE_OP stores the register's op value): two references, named.
        set(&mut r, 0x2842C, 4 << 4);
        set(&mut r, 0x28800, 1 | (2 << 8));
        set(&mut r, 0x2880C, 2);
        assert_eq!(decode_with(&r, sel(&r), &modes_offering(true)), Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL));
        set(&mut r, 0x28800, 1 | (1 << 7) | (7 << 8) | (7 << 20));
        set(&mut r, 0x28430, 0);
        set(&mut r, 0x2880C, 6);
        set(&mut r, 0x2842C, 0);
        // Back face off with ALWAYS compares and every operation KEEP: no reader of the reference.
        set(&mut r, 0x28800, 1 | (7 << 8) | (7 << 20));
        assert!(decode_with(&r, sel(&r), &modes_offering(true)).is_ok());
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

    /// L13a, the decision for the bit plan: a stencil store of the exported value (REPLACE_TEST with DB_SHADER_CONTROL bit 1, REPLACE_OP with bit 2) under a
    /// compare that reads no reference is drawn as the clearing pass, one pass for each bit of the write mask and the draw itself on a device whose report
    /// lacks VK_EXT_shader_stencil_export, and by the export itself on a device whose report has it (the made-up reports of `modes_offering`: the one input
    /// is the report). The operations beside the store (ADD_WRAP on a depth fail) and the depth write beside a depth test that can fail are in the plan
    /// now: they change its order (`exact_when_uniform`), not its passes. Must change nothing: a draw `stencil_export_form` runs (no reader of the
    /// export, the register's reference, a write mask of 0, a program that exports nothing) keeps its single form on both devices.
    #[test]
    fn a_stencil_store_of_the_exported_value_is_drawn_as_bit_passes_where_the_device_has_no_export() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use super::stencil_export::Form;
        const ENABLE: u32 = 1;
        const Z_ENABLE: u32 = 2;
        const Z_WRITE: u32 = 4;
        const BOUNDS: u32 = 1 << 3;
        const ALWAYS: u32 = ENABLE | 1 << 7 | 7 << 8 | 7 << 20;
        const NEVER: u32 = ENABLE | 1 << 7;
        const REPLACE_TEST: u32 = 3;
        const REPLACE_OP: u32 = 4;
        const ADD_WRAP: u32 = 8;
        let (offered, withheld) = (modes_offering(true), modes_offering(false));
        let plan = |r: &Regs, modes: &Modes| stencil_export_plan(r, modes, &ds_facts_of(r), true, true);
        let bits_of = |r: &Regs| match plan(r, &withheld) {
            Ok(StencilExportPlan::Bits(bits)) => bits,
            other => panic!("{other:?}"),
        };
        // The Z export's op value (DB_SHADER_CONTROL bit 2) stored by REPLACE_OP when the depth passes (event 1 of both faces), write mask 0xFF.
        let r = stencil_draw(4, ALWAYS, REPLACE_OP << 4 | REPLACE_OP << 16, 0, 0xFF << 16, 0xFF << 16);
        assert_eq!(plan(&r, &offered), Ok(StencilExportPlan::Single(Form::Keep)));
        let bits = bits_of(&r);
        assert_eq!(bits, StencilBitPlan { write_masks: [0xFF, 0xFF], stores: [[false, true, false]; 2], exact_when_uniform: true });
        let passes = bits.passes();
        assert_eq!(passes.len(), 9);
        assert_eq!(passes[0], StencilBitPass { module_bit: None, reference: 0, write_masks: [0xFF, 0xFF] });
        for bit in 0..8u8 {
            assert_eq!(passes[1 + usize::from(bit)], StencilBitPass { module_bit: Some(bit), reference: 0xFF, write_masks: [1 << bit; 2] });
        }
        // The device's report is the one input: the same registers, the two reports.
        assert!(!withheld.stencil_export && offered.stencil_export);

        // The faces have their own write masks and operations: front 0x05 (REPLACE_TEST on a failed stencil test, NEVER), back 0x30.
        let r = stencil_draw(2, NEVER, REPLACE_TEST | REPLACE_TEST << 12, 0, 0x05 << 16, 0x30 << 16);
        let bits = bits_of(&r);
        assert_eq!(bits, StencilBitPlan { write_masks: [0x05, 0x30], stores: [[true, false, false]; 2], exact_when_uniform: true });
        assert_eq!(bits.passes(), vec![
            StencilBitPass { module_bit: None, reference: 0, write_masks: [0x05, 0x30] },
            StencilBitPass { module_bit: Some(0), reference: 0xFF, write_masks: [0x01, 0] },
            StencilBitPass { module_bit: Some(2), reference: 0xFF, write_masks: [0x04, 0] },
            StencilBitPass { module_bit: Some(4), reference: 0xFF, write_masks: [0, 0x10] },
            StencilBitPass { module_bit: Some(5), reference: 0xFF, write_masks: [0, 0x20] },
        ]);

        // Operations beside the store (ADD_WRAP on a depth fail) run once, in the draw: in the plan, with the order that does not trust a uniform value.
        let depth_fail = ALWAYS | Z_ENABLE | 1 << 4;
        let r = stencil_draw(4, depth_fail, REPLACE_OP << 4 | ADD_WRAP << 8 | REPLACE_OP << 16 | ADD_WRAP << 20, 0, 0xFF << 16, 0xFF << 16);
        let bits = bits_of(&r);
        assert_eq!(bits, StencilBitPlan { write_masks: [0xFF, 0xFF], stores: [[false, true, false]; 2], exact_when_uniform: false });
        // The same operation on an event the state cannot reach (ALWAYS compares never fail the stencil test: event 0) changes nothing in the plan's order.
        let r = stencil_draw(4, ALWAYS, REPLACE_OP << 4 | ADD_WRAP | REPLACE_OP << 16 | ADD_WRAP << 12, 0, 0xFF << 16, 0xFF << 16);
        assert!(bits_of(&r).exact_when_uniform);
        // The depth write beside a depth test that can fail (the depth-write-with-failing-test case): in the plan, ordered by primitive for a varying
        // value. ZFUNC ALWAYS cannot fail; a depth write with no depth test is no write; the depth bounds test can fail whatever Z_ENABLE says.
        for (dctl, uniform) in [
            (depth_fail | Z_WRITE, false),
            (ALWAYS | Z_ENABLE | Z_WRITE | 7 << 4, true),
            (ALWAYS | Z_WRITE, true),
            (depth_fail, true),
            (ALWAYS | BOUNDS | Z_WRITE, true),
            (ALWAYS | Z_ENABLE | Z_WRITE | 7 << 4 | BOUNDS, false),
        ] {
            let r = stencil_draw(4, dctl, REPLACE_OP << 4 | REPLACE_OP << 8, 0, 0xFF << 16, 0xFF << 16);
            assert_eq!(bits_of(&r).exact_when_uniform, uniform, "dctl {dctl:#x}");
        }
        let both_faces = REPLACE_OP << 4 | REPLACE_OP << 8;
        let r = stencil_draw(4, depth_fail, both_faces | both_faces << 12, 0, 0xFF << 16, 0xFF << 16);
        assert_eq!(bits_of(&r).stores, [[false, true, true]; 2]);

        // Every operation selector 0 to 15 at the depth-pass event (both exports on): 3 and 4 store the exported value, none of the others reads the
        // reference (KEEP changes nothing, the rest run once in the draw), so the draw is the single module that drops the export.
        for sel in 0..16u32 {
            let r = stencil_draw(6, ALWAYS, sel << 4 | sel << 16, 0, 0xFF << 16, 0xFF << 16);
            match sel {
                3 | 4 => assert_eq!(bits_of(&r).stores, [[false, true, false]; 2], "sel {sel}"),
                _ => assert!(matches!(plan(&r, &withheld), Ok(StencilExportPlan::Single(_))), "sel {sel}: {:?}", plan(&r, &withheld)),
            }
            assert!(matches!(plan(&r, &offered), Ok(StencilExportPlan::Single(_))), "offered sel {sel}");
        }

        // Must change nothing: no reader of the export (a write mask of 0; the REPLACE_OP read with only the test value exported, which stores the
        // register's op value; a program that exports nothing; both faces ALWAYS with KEEP everywhere) keeps its single form on both devices.
        for (dsc, dctl, sctl, mask, on_offered, on_withheld) in [
            (4, ALWAYS, REPLACE_OP << 4, 0u32, Form::Keep, Form::Drop),
            (2, ALWAYS, REPLACE_OP << 4 | REPLACE_OP << 16, 0xFF, Form::Drop, Form::Drop),
            (0, ALWAYS, REPLACE_OP << 4 | REPLACE_OP << 16, 0xFF, Form::Keep, Form::Keep),
            (6, ALWAYS, 0, 0xFF, Form::Keep, Form::Keep),
        ] {
            let r = stencil_draw(dsc, dctl, sctl, 0, mask << 16, mask << 16);
            assert_eq!(plan(&r, &offered), Ok(StencilExportPlan::Single(on_offered)), "offered dsc {dsc} sctl {sctl:#x}");
            assert_eq!(plan(&r, &withheld), Ok(StencilExportPlan::Single(on_withheld)), "withheld dsc {dsc} sctl {sctl:#x}");
            // The single-form function answers exactly what the plan wraps.
            assert_eq!(stencil_export_form(&r, &withheld, &ds_facts_of(&r), true, true), Ok(on_withheld));
        }
    }

    /// L13a, the passes: the clearing pass first, then the set bits in order, nothing for a plan that stores nothing; each pass's form is the stored module
    /// (clearing pass) or the module of its bit.
    #[test]
    fn the_bit_passes_are_the_clear_and_each_bit_of_either_faces_write_mask() {
        let none = StencilBitPlan { write_masks: [0, 0], stores: [[false; 3]; 2], exact_when_uniform: true };
        assert!(none.passes().is_empty());
        let plan = StencilBitPlan { write_masks: [0x80, 0x01], stores: [[true, false, false], [false, true, false]], exact_when_uniform: true };
        let passes = plan.passes();
        assert_eq!(passes.len(), 3);
        assert_eq!(passes[1], StencilBitPass { module_bit: Some(0), reference: 0xFF, write_masks: [0, 0x01] });
        assert_eq!(passes[2], StencilBitPass { module_bit: Some(7), reference: 0xFF, write_masks: [0x80, 0] });
        // Every bit of a pass's masks is in the clearing pass's masks, and the bit passes together set exactly the faces' bits.
        for face in 0..2 {
            let union = passes[1..].iter().fold(0u8, |bits, pass| bits | pass.write_masks[face]);
            assert_eq!(union, plan.write_masks[face]);
            assert!(passes[1..].iter().all(|pass| pass.write_masks[face] & !passes[0].write_masks[face] == 0));
        }
        assert_eq!(passes[0].pa_form(), rdna::translate::PaForm::default());
        for (pass, bit) in passes[1..].iter().zip([0u8, 7]) {
            assert_eq!(pass.pa_form(), rdna::translate::PaForm { stencil_bit: Some(bit), ..Default::default() });
        }
        // Every one of the eight bits alone, and all of them.
        for bit in 0..8u8 {
            let one = StencilBitPlan { write_masks: [1 << bit, 0], stores: [[true, false, false], [false; 3]], exact_when_uniform: true };
            assert_eq!(one.passes().len(), 2);
            assert_eq!(one.passes()[1].module_bit, Some(bit));
        }
        assert_eq!(StencilBitPlan { write_masks: [0xFF, 0xFF], ..plan.clone() }.passes().len(), 9);
    }

    /// L13a, the class plan: a compare other than NEVER and ALWAYS that reads the exported value (DB_SHADER_CONTROL bit 1), on a device without the
    /// extension, is drawn once for each value of the bits the compare masks and the stored write masks name (`mask`), the draw itself with the reference
    /// set to the class value. Every STENCILFUNC value 0 to 7 of each face; the compare mask and the write mask of each face, 0 to 255; the made-up device
    /// that offers the export keeps its single form; a draw whose compares are NEVER or ALWAYS never gets a class plan.
    #[test]
    fn a_compare_that_reads_the_exported_value_is_drawn_as_class_passes_where_the_device_has_no_export() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use super::stencil_export::Form;
        const ENABLE: u32 = 1;
        const REPLACE_TEST: u32 = 3;
        let (offered, withheld) = (modes_offering(true), modes_offering(false));
        let plan = |r: &Regs, modes: &Modes| stencil_export_plan(r, modes, &ds_facts_of(r), true, true);
        // STENCILFUNC of the front face 0 to 7 (bits 8 to 10 of DB_DEPTH_CONTROL, the back face 20 to 22 with bit 7 on), both faces alike.
        for func in 0..8u32 {
            let dctl = ENABLE | 1 << 7 | func << 8 | func << 20;
            // Compare mask 0x03, write mask 0x0C, front; compare mask 0x30, write mask 0xC0, back. REPLACE_TEST at the stencil-pass event.
            let r = stencil_draw(2, dctl, REPLACE_TEST << 4 | REPLACE_TEST << 16, 0, 0x03 << 8 | 0x0C << 16, 0x30 << 8 | 0xC0 << 16);
            match (func, plan(&r, &withheld)) {
                (1..=6, Ok(StencilExportPlan::Classes(classes))) => {
                    assert_eq!(classes.mask, 0x03 | 0x0C | 0x30 | 0xC0, "func {func}");
                    assert_eq!(classes.passes().len(), 256);
                }
                // ALWAYS reads no reference: the store at the depth-pass event is a bit plan.
                (7, Ok(StencilExportPlan::Bits(bits))) => assert_eq!(bits.write_masks, [0x0C, 0xC0]),
                // NEVER never reaches the depth-pass event: nothing reads the exported value, so there is no plan (the single module that drops the export, or a refusal).
                (0, other) => assert!(!matches!(other, Ok(StencilExportPlan::Classes(_) | StencilExportPlan::Bits(_))), "func 0: {other:?}"),
                (_, other) => panic!("func {func}: {other:?}"),
            }
            if func != 0 {
                assert!(matches!(plan(&r, &offered), Ok(StencilExportPlan::Single(Form::Keep))), "offered func {func}");
            }
        }
        // Every compare function of the front face alone, the back face off (its own fields are then the front's): the class mask is the front's.
        for func in 1..=6u32 {
            let r = stencil_draw(2, ENABLE | func << 8, REPLACE_TEST << 4, 0, 0x0F << 8 | 0xF0 << 16, 0);
            let Ok(StencilExportPlan::Classes(classes)) = plan(&r, &withheld) else { panic!("func {func}: {:?}", plan(&r, &withheld)) };
            assert_eq!(classes.mask, 0xFF);
        }
        // The mask: compare mask 0x06 and write mask 0x01 of the one face is 0x07, eight passes; a write mask of 0 and a compare mask of 0x80 is one bit.
        let r = stencil_draw(2, ENABLE | 2 << 8, REPLACE_TEST << 4, 0, 0x06 << 8 | 0x01 << 16, 0);
        let Ok(StencilExportPlan::Classes(classes)) = plan(&r, &withheld) else { panic!("{:?}", plan(&r, &withheld)) };
        assert_eq!(classes.mask, 0x07);
        let values: Vec<u8> = classes.passes().iter().map(|p| p.value).collect();
        assert_eq!(values, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(classes.passes().iter().all(|pass| pass.mask == 0x07 && pass.reference() == pass.value));
        let r = stencil_draw(2, ENABLE | 2 << 8, 0, 0, 0x80 << 8, 0);
        // The store-less state: only a compare reads the exported value; the passes are the two classes of bit 7.
        let Ok(StencilExportPlan::Classes(classes)) = plan(&r, &withheld) else { panic!("{:?}", plan(&r, &withheld)) };
        assert_eq!((classes.mask, classes.passes().iter().map(|p| p.value).collect::<Vec<_>>()), (0x80, vec![0, 0x80]));
        // A mask of 0 (a compare mask of 0 reads nothing of the reference, a write mask of 0 stores nothing): one pass of every fragment (no discard).
        let classes = StencilClassPlan { mask: 0 };
        assert_eq!(classes.passes(), vec![StencilClassPass { value: 0, mask: 0 }]);
        assert_eq!(classes.passes()[0].pa_form(), rdna::translate::PaForm::default());
        // The sparse mask 0x81: the four subsets in order.
        let sparse = StencilClassPlan { mask: 0x81 };
        assert_eq!(sparse.passes().iter().map(|p| p.value).collect::<Vec<_>>(), vec![0x00, 0x01, 0x80, 0x81]);
        assert_eq!(sparse.passes()[2].pa_form(), rdna::translate::PaForm { stencil_class: Some((0x80, 0x81)), ..Default::default() });
        // The whole mask: 256 passes, each value once, and the largest plan.
        let all = StencilClassPlan { mask: 0xFF }.passes();
        assert_eq!(all.len(), 256);
        assert!(all.iter().enumerate().all(|(i, pass)| usize::from(pass.value) == i));
        // Every subset of every mask is a class once and only once (the class value never has a bit outside the mask).
        for mask in [0x00u8, 0x01, 0x02, 0x03, 0x55, 0x7F, 0x80, 0xAA, 0xF0, 0xFE] {
            let passes = StencilClassPlan { mask }.passes();
            assert_eq!(passes.len(), 1usize << mask.count_ones(), "mask {mask:#x}");
            assert!(passes.iter().all(|pass| pass.value & !mask == 0 && pass.mask == mask));
            let mut seen: Vec<u8> = passes.iter().map(|pass| pass.value).collect();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), passes.len());
        }
        // The compare reads the register's reference when only the op value is exported (DB_SHADER_CONTROL bit 1 clear): not a class plan on any device.
        let r = stencil_draw(4, ENABLE | 2 << 8, REPLACE_TEST << 4, 0, 0xFF << 8 | 0xFF << 16, 0);
        assert!(!matches!(plan(&r, &withheld), Ok(StencilExportPlan::Classes(_))));
    }

    /// The order of the passes of a plan (`StencilExportPlan::order`): a draw of at most one primitive group, and a draw whose fragments all export one
    /// value where the state allows it, run each pass over the whole draw; every other draw (varying value, unknown primitive count) runs the plan primitive
    /// group by group. The cost line of the plan (`draws_per_unit`) for each plan shape.
    #[test]
    fn the_passes_of_a_plan_run_per_draw_where_that_is_exact_and_per_primitive_otherwise() {
        use super::stencil_export::Form;
        let shape = |primitive_groups, value_uniform| StencilExportShape { primitive_groups, value_uniform };
        let bits = |exact_when_uniform| StencilBitPlan { write_masks: [0x03, 0], stores: [[false, true, false], [false; 3]], exact_when_uniform };
        for uniform_state in [true, false] {
            let plan = StencilExportPlan::Bits(bits(uniform_state));
            assert_eq!(plan.draws_per_unit(), 4, "the clearing pass, bits 0 and 1, the draw");
            for groups in [0u32, 1] {
                for uniform in [false, true] {
                    assert_eq!(plan.order(shape(groups, uniform)), StencilOrder::PerDraw, "groups {groups}");
                }
            }
            for groups in [2u32, 1000, u32::MAX] {
                assert_eq!(plan.order(shape(groups, false)), StencilOrder::PerPrimitive, "groups {groups}");
                assert_eq!(plan.order(shape(groups, true)), if uniform_state { StencilOrder::PerDraw } else { StencilOrder::PerPrimitive }, "groups {groups}");
            }
        }
        assert_eq!(StencilExportPlan::Bits(bits(true)).order(StencilExportShape::UNKNOWN), StencilOrder::PerPrimitive);
        let classes = StencilExportPlan::Classes(StencilClassPlan { mask: 0x07 });
        assert_eq!(classes.draws_per_unit(), 8);
        assert_eq!(StencilExportPlan::Classes(StencilClassPlan { mask: 0 }).draws_per_unit(), 1);
        for groups in [0u32, 1] {
            assert_eq!(classes.order(shape(groups, false)), StencilOrder::PerDraw);
        }
        assert_eq!(classes.order(shape(2, true)), StencilOrder::PerDraw);
        assert_eq!(classes.order(shape(2, false)), StencilOrder::PerPrimitive);
        assert_eq!(classes.order(StencilExportShape::UNKNOWN), StencilOrder::PerPrimitive);
        let single = StencilExportPlan::Single(Form::Keep);
        assert_eq!((single.draws_per_unit(), single.order(StencilExportShape::UNKNOWN)), (1, StencilOrder::PerDraw));
        // A plan that stores nothing has no pass and its draw alone.
        assert_eq!(StencilExportPlan::Bits(StencilBitPlan { write_masks: [0, 0], stores: [[false; 3]; 2], exact_when_uniform: true }).draws_per_unit(), 1);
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
    /// ALWAYS with every operation KEEP, a read-only stencil view, with an operation REPLACE on a clear write mask). Second pass: a compare that
    /// reads the exported test value (bit 1) on a device without the extension is refused by name (`stencil_export_unsupported`); every other
    /// state runs, the form being the one that keeps the export or the one that drops it; a draw whose program exports no stencil value is never
    /// refused for it, whatever the state and the device.
    #[test]
    fn a_draw_that_consumes_the_exported_reference_refuses_by_name_or_runs_by_the_device_and_the_bits() {
        const ENABLE: u32 = 1;
        const ALWAYS: u32 = ENABLE | 1 << 7 | 7 << 8 | 7 << 20;
        const EQUAL: u32 = ENABLE | 1 << 7 | 2 << 8 | 7 << 20;
        const REPLACE_TEST: u32 = 3 << 4;
        // (DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_DEPTH_VIEW, plane, whether a compare that can run reads the reference). The write mask is clear in every
        // state, so no operation stores the reference; the compare NEVER and ALWAYS read none (second pass: `stencil_export::decide`).
        let states = [
            (0, 0, 0, true, false),
            (2 | 4, 0x321, 0, true, false),
            (ENABLE, 0, 0, true, false),
            (EQUAL, 0, 0, true, true),
            (ALWAYS, 0, 0, true, false),
            (ALWAYS, REPLACE_TEST, 0, true, false),
            (ALWAYS, REPLACE_TEST << 12, 0, true, false),
            (ENABLE | 7 << 8 | 7 << 20, 0, 0, true, false),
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
                    // The compare reads the exported value with bit 1 and the register's without: a device with no export serves the first as the
                    // passes of the class plan (unit N22-PS4), so no state here is refused any more (the plan is Ok whenever a compare reads the value).
                    let _ = (exports, enabled, reads);
                    assert_eq!(out, Ok(()), "{name} dsc {dsc:#x} dctl {dctl:#x} sctl {sctl:#x} view {view:#x}");
                }
            }
        }
    }

    /// The test value export alone on a device that offers the extension: the draw runs unless a compare that reads the exported value runs beside an
    /// operation that stores the register's reference (two references, `stencil_export_replace_opval`). Every selector of every operation (the 16 values of the field), in each of the three events, on the front face and on the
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
                                        // The readers of the reference that can run (second pass): the compare unless it is NEVER or ALWAYS, and each Vulkan REPLACE
                                        // under a nonzero write mask (the slot's selector: REPLACE_TEST takes the test value, which bit 1 exports; every other store
                                        // takes the register's value, bit 2 being clear here).
                                        let compare_reads = !matches!(func, 0 | 7);
                                        match (&words, consumed) {
                                            (_, false) => assert_eq!(got, Ok(()), "not consumed: sel {sel_v}"),
                                            (Ok(w), true) => {
                                                let stored = w.iter().any(stores);
                                                let takes_export = compare_reads || (stored && sel_v == 3);
                                                let takes_register = stored && sel_v != 3;
                                                let expect = takes_export && takes_register;
                                                assert_eq!(got, if expect { Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL) } else { Ok(()) },
                                                    "sel {sel_v} slot {slot} func {func} z {zmode} back {back_on} write {write:#x} opv {opv:#x} face ops {front_ops:#x}/{back_ops:#x}");
                                                if expect { refused_count += 1 } else { ran_count += 1 }
                                            }
                                            // The draw's own stencil decision refuses this state by its name; the export decision may name it first.
                                            (Err(_), true) => {
                                                assert!(got == Ok(()) || got == Err(refusal::STENCIL_EXPORT_REPLACE_OPVAL), "{got:?}");
                                                // ONES and REPLACE_OP stored while the compare reads the exported value are two references: named whenever they can run.
                                                let any_replace = [front_ops, if back_on { back_ops >> 12 } else { front_ops }].iter().any(|o| matches!((o >> (4 * slot)) & 0xF, 2 | 4));
                                                if any_replace && reach[slot as usize] && write != 0 && !matches!(func, 0 | 7) {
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
            (46, 65, 182)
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
        // The covdbs rows whose refusal needs more than the field alone (a plane and an exporting program, a pixel stage that runs, the ordered
        // pixel shader bit) are checked by value in `covdbs_depth_block_rows_by_value`.
        let special = ["ctx-0031", "ctx-0032", "ctx-0033", "ctx-0041", "ctx-0062", "ctx-0063", "ctx-0064", "ctx-0065", "ctx-0083", "ctx-0510", "ctx-0511", "ctx-0512",
            "ctx-0011", "ctx-0094", "ctx-0494", "ctx-0497", "ctx-0498", "ctx-0507", "ctx-0002", "ctx-0003", "ctx-0477", "ctx-1003", "ctx-1005", "ctx-1006", "ctx-0097", "ctx-0110"];
        let mut exercised = 0;
        for f in FIELDS {
            let Disp::Refused(name) = f.disp else { continue };
            if special.contains(&f.id) {
                continue;
            }
            // The smallest value outside what is applied: 1, except where the field is a width of a count (a RESOURCE_TYPE of 3,
            // whose 0..2 the image rule reads).
            let v = match f.id {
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
                    _ => {}
                }
                put_field(&mut r, f, k, v);
                let got = decode(&r, all_sel(&r)).err();
                // A clear of a bound plane is named for the plane (`depth_clear_unsupported`); the rest by the row's own name.
                assert_eq!(got, Some(name), "{} instance {} value {}", f.id, k, v);
                exercised += 1;
            }
        }
        // The rows by one value each, the instanced ones on all eight slots (covcb2m: the CMASK, FMASK and lossy rows are applied or inert now).
        // Count refused instances after the depth surface, stencil copy and colour field changes.
        assert!(exercised >= 124, "{exercised}");
    }

    #[test]
    fn the_rows_with_a_format_pair_or_a_consumed_stencil_refuse_by_name() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // ctx-0011 DECOMPRESS_ENABLE: a decompress of the plane's metadata, with no plane or with one: no change to what the draw makes (inert, `Why::HtileState`).
        let mut r = all_targets();
        set(&mut r, 0x28000, 1 << 12);
        assert!(decode(&r, all_sel(&r)).is_ok());
        let mut r = Regs::new();
        set(&mut r, 0x28034, (64 << 16) | 64);
        set(&mut r, 0x28000, 1 << 12);
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        set(&mut r, 0x28040, 1);
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        // ctx-0094 DB_Z_INFO.FORMAT: every value maps with stencil (Z_24 is D24_UNORM_S8_UINT) and alone (Z_24 is X8_D24_UNORM_PACK32, covdbz3).
        let mut r = all_targets();
        for z in 0u32..4 {
            for stencil in [0u32, 1] {
                if z == 0 && stencil == 0 { continue; }
                set(&mut r, 0x28040, z);
                set(&mut r, 0x28044, stencil);
                let d = decode(&r, all_sel(&r));
                assert!(d.is_ok(), "format {z} stencil {stencil}: {d:?}");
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
            // Second pass (rows 70 and 71, `stencil_export::decide`): here the compare is NEVER (it reads no reference) and the operation that can run
            // is KEEP, so no reader of the reference exists: either bit, on every device, is the same draw.
            for offered in [true, false] {
                let got = decode_with(&r, all_sel(&r), &modes_offering(offered)).map(|_| ());
                assert_eq!(got, Ok(()), "bit {bit} offered {offered}");
            }
            // Not consumed (both faces ALWAYS, every operation KEEP): admitted.
            set(&mut r, 0x2842C, 0);
            set(&mut r, 0x28800, 1 | 2 | 4 | (1 << 4) | (7 << 8) | (7 << 20) | (1 << 7));
            assert!(decode(&r, all_sel(&r)).is_ok(), "bit {bit} not consumed");
        }
        // ctx-1003, 1005, 1006: the colour format, number type and swap triple is the native table's. Format 31 is no format;
        // 16_16_16_16 with sRGB (6) and 5_6_5 with swap 3 (ALT_REV) are not admitted; RG16F (5, 7, 0) is; SWAP_ALT (1) is admitted for 8_8_8_8 UNORM only of these two.
        for (info, ok) in [((5 << 2) | (7 << 8), true), (31 << 2, false), ((12 << 2) | (6 << 8), false), ((5 << 2) | (7 << 8) | (2 << 11), true), ((10 << 2) | (1 << 11), true), ((5 << 2) | (7 << 8) | (1 << 11), true), ((1 << 2) | (1 << 11), false), ((16 << 2) | (3 << 11), false)] {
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
            if !matches!(f.disp, Disp::Inert(_)) && !matches!(f.id, "ctx-0499" | "ctx-0503" | "ctx-0504" | "ctx-1009" | "ctx-1012") {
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

    /// covcb: every inert field of the colour block's registers (CB_DCC_CONTROL, CB_COLOR_CONTROL's launch bits and every CB_COLORn_* row the field
    /// table marks inert: the DCC encoding knobs, the CMASK and FMASK descriptions of a surface that cannot exist, the legacy tile mode index, the fetch
    /// size hint, RESOURCE_LEVEL), in every value of its width (all values for 8 bits or fewer; 0, 1, the top bit and all ones for wider ones), on
    /// every instance: the decode is exactly the base decode. The meaning each is inert by is the row's `Why` (source in `Why::source`).
    #[test]
    fn covcb_inert_fields_every_value() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        let mut dcc = all_targets();
        for k in 0..8 {
            or_bits(&mut dcc, 0x28C70 + 0x3C * k, 1 << 28);
        }
        let want_dcc = decode(&dcc, all_sel(&dcc)).unwrap();
        let (mut rows, mut checks) = (0, 0);
        for f in FIELDS {
            let mine = f.reg == "CB_DCC_CONTROL" || f.reg == "CB_COLOR_CONTROL" || f.reg.starts_with("CB_COLORn_");
            if !mine || !matches!(f.disp, Disp::Inert(_)) {
                continue;
            }
            rows += 1;
            let bits = f.hi - f.lo + 1;
            let values: Vec<u32> = if bits <= 8 { (0..1u32 << bits).collect() } else { vec![0, 1, 1u32 << (bits - 1), if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 }] };
            for k in 0..f.count {
                for &v in &values {
                    // A DCC encoding field is read beside DCC_ENABLE too (the lossy precisions are inert rows now, covcb2m).
                    for (start, expect) in [(&base, &want), (&dcc, &want_dcc)] {
                        let mut r = start.clone();
                        put_field(&mut r, f, k, v);
                        assert_eq!(decode(&r, all_sel(&r)), Ok(*expect), "{} instance {k} value {v:#x}", f.id);
                        checks += 1;
                    }
                }
            }
        }
        assert_eq!(rows, 36, "inert colour-block rows (37 and the two lossy precisions, covcb2m, less the four plane extent rows covcb2m2 applies, and VRS_RATE_HINT_ENABLE joined in covcb2b)");
        assert!(checks > 1000, "{checks}");
    }

    /// covcb2b: CB_COLOR_CONTROL.DEGAMMA_ENABLE (bit 3) on a written slot, every FORMAT 0 to 31, NUMBER_TYPE 0 to 7 and COMP_SWAP 0 to 3: only
    /// FORMAT COLOR_8_8_8_8 (10) with NUMBER_UNORM (0) is decoded as NUMBER_SRGB (6), the other 1023 words decode exactly as with the bit clear.
    #[test]
    fn covcb2b_degamma_every_format() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let format_of = |regs: &Regs| color_slot(regs, 0, 0).map(|c| c.map(|c| c.format));
        let (mut changed, mut same) = (0, 0);
        for fmt in 0..32u32 {
            for ntype in 0..8u32 {
                for swap in 0..4u32 {
                    let info = (fmt << 2) | (ntype << 8) | (swap << 11);
                    let mut off = all_targets();
                    set(&mut off, 0x28C70, info);
                    let mut on = off.clone();
                    or_bits(&mut on, 0x28808, 1 << 3);
                    let want = if fmt == 10 && ntype == 0 {
                        // The pair the bit asks for: the same word with NUMBER_SRGB.
                        let mut srgb = off.clone();
                        set(&mut srgb, 0x28C70, info | (6 << 8));
                        changed += 1;
                        format_of(&srgb)
                    } else {
                        same += 1;
                        format_of(&off)
                    };
                    assert_eq!(format_of(&on), want, "FORMAT {fmt} NUMBER_TYPE {ntype} COMP_SWAP {swap}");
                }
            }
        }
        assert_eq!((changed, same), (4, 1020));
        for (swap, want) in [(0u32, vk::Format::R8G8B8A8_SRGB), (1, vk::Format::B8G8R8A8_SRGB)] {
            let mut on = all_targets();
            set(&mut on, 0x28C70, (10 << 2) | (swap << 11));
            or_bits(&mut on, 0x28808, 1 << 3);
            assert_eq!(format_of(&on), Ok(Some(want)), "swap {swap}");
        }
        // A draw through the whole decode with the bit set and the saves' slots is the base decode (the bit changes only the 8_8_8_8 UNORM slot).
        let mut r = all_targets();
        or_bits(&mut r, 0x28808, 1 << 3);
        assert_eq!(decode(&r, all_sel(&r)), decode(&all_targets(), all_sel(&r)));
    }

    /// covcb2b2: DEGAMMA_ENABLE beside a logic operation (`degamma_logic`, `slot_info`): the 8_8_8_8 UNORM slot stays UNORM (Vulkan applies no
    /// logic operation to an sRGB attachment; the pixel stage encodes, `draw::fold_need`) for every ROP3 byte that is a logic operation (0 to 255,
    /// the byte that reduces to COPY not), with DISABLE_ROP3 clear; with DISABLE_ROP3 set, a COPY, the bit clear or any other format it is the base
    /// decode (`covcb2b_degamma_every_format`).
    #[test]
    fn covcb2b2_degamma_beside_a_logic_operation_keeps_the_unorm_view() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let format_of = |regs: &Regs| color_slot(regs, 0, 0).map(|c| c.map(|c| c.format));
        let (mut logic, mut copy) = (0, 0);
        for rop3 in 0..=255u32 {
            let is_logic = matches!(crate::gpu::native_frame::drawstate::logic_op(rop3), Ok(Some(_)));
            for swap in 0..2u32 {
                for disable in [false, true] {
                    let mut r = all_targets();
                    set(&mut r, 0x28C70, (10 << 2) | (swap << 11));
                    set(&mut r, 0x28808, 0x10 | (1 << 3) | (rop3 << 16));
                    if disable {
                        set(&mut r, 0x28780, 1 << 31);
                    }
                    let unorm = if swap == 0 { vk::Format::R8G8B8A8_UNORM } else { vk::Format::B8G8R8A8_UNORM };
                    let srgb = if swap == 0 { vk::Format::R8G8B8A8_SRGB } else { vk::Format::B8G8R8A8_SRGB };
                    let taken = is_logic && !disable;
                    assert_eq!(format_of(&r), Ok(Some(if taken { unorm } else { srgb })), "rop3 {rop3:#x} swap {swap} disable {disable}");
                    assert_eq!(degamma_logic(&r, 0, (10 << 2) | (swap << 11)), taken);
                    // The bit clear: the UNORM word whatever the operation.
                    let mut off = r.clone();
                    set(&mut off, 0x28808, 0x10 | (rop3 << 16));
                    assert_eq!(format_of(&off), Ok(Some(unorm)));
                    assert!(!degamma_logic(&off, 0, (10 << 2) | (swap << 11)));
                    logic += usize::from(taken);
                    copy += usize::from(!taken);
                }
            }
        }
        assert_eq!((logic, copy), (240 * 2, 16 * 2 * 2 + 240 * 2), "240 bytes are logic operations (256 less the 16 that reduce to COPY)");
        // Any other FORMAT / NUMBER_TYPE is the base decode, logic operation or not.
        for (fmt, ntype) in [(10u32, 6u32), (10, 1), (4, 0), (1, 0), (9, 0)] {
            let info = (fmt << 2) | (ntype << 8);
            let mut r = all_targets();
            set(&mut r, 0x28C70, info);
            let mut on = r.clone();
            set(&mut on, 0x28808, 0x10 | (1 << 3) | (0x88 << 16));
            assert_eq!(format_of(&on), format_of(&r), "FORMAT {fmt} NUMBER_TYPE {ntype}");
            assert!(!degamma_logic(&on, 0, info));
        }
    }

    /// covcb2b: BLEND_OPT_DONT_RD_DST and BLEND_OPT_DISCARD_PIXEL through the slot decode (`blend_opt_consistent`): 0 and 1 change nothing whatever the
    /// blend; 2 to 7 are taken where the equation of the draw shows the hint changes no result (source over destination: DISCARD_PIXEL beside A = 0,
    /// DONT_RD_DST beside A = 1), and refused as `target_blend_opt_forced` where it does not, with the blend off, beside a logic op, or under a blend
    /// constant that is not exact; DISABLE_ROP3 keeps the slot out of the logic op.
    #[test]
    fn covcb2b_blend_opt_through_the_decode() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let slot = |dont: u32, discard: u32, control: u32, rop3: u32, alpha_constant: f32| {
            let mut r = all_targets();
            set(&mut r, 0x28C70, (5 << 2) | (7 << 8) | (dont << 20) | (discard << 23));
            set(&mut r, 0x28780, control);
            set(&mut r, 0x28808, 0x0000_0010 | (rop3 << 16));
            set(&mut r, 0x28420, alpha_constant.to_bits());
            color_slot(&r, 0, 0).map(|_| ())
        };
        let forced = Err(refusal::TARGET_BLEND_OPT_FORCED);
        // ENABLE (bit 30), COLOR_SRCBLEND SRC_ALPHA (4), COLOR_DESTBLEND ONE_MINUS_SRC_ALPHA (5), ADD: source over destination.
        let over = (1u32 << 30) | 4 | (5 << 8);
        // Every value 0 and 1 of both fields, whatever the blend: the base decode.
        for (dont, discard) in [(0, 0), (1, 1), (0, 1), (1, 0)] {
            for control in [0, over, over | (1 << 31)] {
                for rop3 in [0xCC, 0x88] {
                    assert_eq!(slot(dont, discard, control, rop3, 0.0), Ok(()), "{dont} {discard} {control:#x} {rop3:#x}");
                }
            }
        }
        // Source over destination: the hints that hold, and the ones that would change the result.
        assert_eq!(slot(0, 2, over, 0xCC, 0.0), Ok(()), "DISCARD_PIXEL if A is 0: nothing is written");
        assert_eq!(slot(5, 0, over, 0xCC, 0.0), Ok(()), "DONT_RD_DST if A is 1: the destination weighs 0");
        assert_eq!(slot(5, 2, over, 0xCC, 0.0), Ok(()), "both together");
        assert_eq!(slot(2, 0, over, 0xCC, 0.0), forced, "DONT_RD_DST if A is 0 drops a destination that weighs 1");
        assert_eq!(slot(0, 5, over, 0xCC, 0.0), forced, "DISCARD_PIXEL if A is 1 drops a pixel that is written");
        for v in [3u32, 4, 6, 7] {
            // RGB conditions say nothing about the alpha the factors read; the A = 0 or 1 conditions of 4 and 7 are the same as 2 and 5.
            let (a_known, rgb_only) = (v == 4 || v == 7, v == 3 || v == 6);
            assert_eq!(slot(0, v, over, 0xCC, 0.0).is_ok(), a_known && v == 4, "DISCARD_PIXEL {v}");
            assert_eq!(slot(v, 0, over, 0xCC, 0.0).is_ok(), a_known && v == 7, "DONT_RD_DST {v}");
            assert!(!rgb_only || slot(0, v, over, 0xCC, 0.0).is_err());
        }
        // The blend off (the result is the source), a logic op on the slot (DISABLE_ROP3 keeps the slot out of it) and a blend constant.
        assert_eq!(slot(0, 2, 0, 0xCC, 0.0), forced);
        assert_eq!(slot(0, 2, over, 0x88, 0.0), forced);
        assert_eq!(slot(0, 2, over | (1 << 31), 0x88, 0.0), Ok(()));
        // COLOR_SRCBLEND CONSTANT_ALPHA (19), COLOR_DESTBLEND ONE (1): a source term of a constant 0 is nothing, one of 1 or 0.3 is not.
        let constant = (1u32 << 30) | 19 | (1 << 8);
        assert_eq!(slot(0, 3, constant, 0xCC, 0.0), Ok(()), "the constant 0 makes every source term 0");
        assert_eq!(slot(0, 2, constant, 0xCC, 0.0), Ok(()), "the same beside A = 0");
        assert_eq!(slot(0, 2, constant, 0xCC, 1.0), forced, "a constant 1 keeps the source term of the colour channels");
        assert_eq!(slot(0, 3, constant, 0xCC, 1.0), forced, "RGB = 0 does not make the alpha channel's source term 0");
        assert_eq!(slot(0, 2, constant, 0xCC, 0.3), forced, "a constant that is neither 0 nor 1 is not judged");
    }

    /// covcb: the CB words the saves write (regvals of the seven saves) change nothing: CB_DCC_CONTROL 0x10, CB_COLOR_CONTROL MODE 1 with ROP3 0xCC,
    /// the written FORMAT x NUMBER_TYPE pairs with BLEND_CLAMP, BLEND_BYPASS, ROUND_MODE and DCC_ENABLE each 0 or 1, the ATTRIB, CMASK and FMASK words
    /// the game writes (zero) and ATTRIB3 with SW_MODE 27, FMASK_SW_MODE 24 and RESOURCE_LEVEL 1: each mapped pair decodes to its Vulkan format on every
    /// slot, each unmapped pair refuses as `color_format_unmapped`, and the rest of the decode is the base decode.
    #[test]
    fn covcb_game_words_change_nothing() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut game = all_targets();
        set(&mut game, 0x28424, 0x10);
        set(&mut game, 0x28808, 0x00CC0010);
        for k in 0..8u32 {
            set(&mut game, 0x28C74 + 0x3C * k, 0);
            set(&mut game, 0x28C7C + 0x3C * k, 0);
            set(&mut game, 0x28C84 + 0x3C * k, 0);
            set(&mut game, 0x28E60 + 4 * k, 0);
            set(&mut game, 0x28E80 + 4 * k, 0);
            set(&mut game, 0x28EE0 + 4 * k, (27 << 14) | (24 << 19) | (1 << 24) | (1 << 27));
            set(&mut game, 0x28C78 + 0x3C * k, (2 << 2) | (1 << 5) | (1 << 19) | (1 << 20));
        }
        let (mut mapped, mut refused) = (0, 0);
        for fmt in [1u32, 4, 5, 9, 10, 12] {
            for ntype in [0u32, 4, 7] {
                for flags in 0..32u32 {
                    // BLEND_CLAMP 15, BLEND_BYPASS 16, SIMPLE_FLOAT 17, ROUND_MODE 18, DCC_ENABLE 28 (each is the blend's or the conversion's rule, not the decode's).
                    let info = (fmt << 2) | (ntype << 8) | ((flags & 1) << 15) | (((flags >> 1) & 1) << 16) | (((flags >> 4) & 1) << 17) | (((flags >> 2) & 1) << 18) | (((flags >> 3) & 1) << 28);
                    let mut r = game.clone();
                    for k in 0..8u32 { set(&mut r, 0x28C70 + 0x3C * k, info); }
                    let got = decode(&r, all_sel(&r)).map(|(t, _)| t.colors.iter().flatten().map(|c| c.format).collect::<Vec<_>>());
                    match crate::gpu::native_pass::tables::color_format(fmt, ntype, 0) {
                        Ok(format) => { assert_eq!(got, Ok(vec![format; 8]), "FORMAT {fmt} NUMBER_TYPE {ntype} flags {flags:#x}"); mapped += 1; }
                        Err(_) => { assert_eq!(got, Err(refusal::COLOR_FORMAT_UNMAPPED), "FORMAT {fmt} NUMBER_TYPE {ntype}"); refused += 1; }
                    }
                }
            }
        }
        // Every pair the saves reach maps; the pairs of the cross product that no game writes (a 32-bit float, a 10_11_11 UNORM, ...) are named refusals.
        assert!(mapped >= 32 * 8 && refused > 0, "{mapped} mapped, {refused} refused");
        // The ordinary game draw decodes as it did at the base: the same targets as the plain `all_targets`.
        let plain = decode(&all_targets(), all_sel(&all_targets())).unwrap();
        assert_eq!(decode(&game, all_sel(&game)), Ok(plain));
    }

    /// covcb: CB_COLORn_ATTRIB.NUM_SAMPLES (bits 14:12) and NUM_FRAGMENTS (16:15), every value of both against every rasterizer count the one-sample and
    /// the multisample draws name (`msaa::slot_samples`): a slot is a draw's target only when its samples and fragments are equal (more samples than
    /// fragments is EQAA, whose fragment mask native images do not have: named) and equal to the rasterizer's count (named otherwise); the saves' value
    /// (both 0 beside a one-sample rasterizer) is the one the decode takes unchanged.
    #[test]
    fn covcb_num_samples_and_fragments_every_value() {
        for samples in 0..8u32 {
            for fragments in 0..4u32 {
                for log2 in 0..8u32 {
                    let attrib = (samples << 12) | (fragments << 15);
                    let want = if samples != fragments {
                        Err(refusal::TARGET_EQAA_UNMODELED)
                    } else if fragments != log2 {
                        Err(crate::gpu::native_frame::msaa::refusal::TARGET_SAMPLES_DIFFER)
                    } else {
                        Ok(())
                    };
                    assert_eq!(super::super::msaa::slot_samples(attrib, log2), want, "NUM_SAMPLES {samples} NUM_FRAGMENTS {fragments} rasterizer {log2}");
                }
            }
        }
        // The saves: both 0 with a one-sample rasterizer decode, on every slot, as the base does.
        let r = all_targets();
        assert!(decode(&r, all_sel(&r)).is_ok());
    }

    /// covcb: CB_COLORn_VIEW.SLICE_MAX (bits 25:13) of every width the decode meets: 0, 1, 2046 to 2049 (the old refusal's edge), 4095 and 8191 are the
    /// slot's slices, and SLICE_MAX below SLICE_START is the one named refusal of the view (`target_view_unmodeled`).
    #[test]
    fn covcb_slice_max_decode_every_width() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        for slice_max in [0u32, 1, 5, 2046, 2047, 2048, 2049, 4095, 4096, 8190, 8191] {
            for start in [0u32, 1, 2047, 2048, 8191] {
                let mut r = all_targets();
                set(&mut r, 0x28C6C, (slice_max << 13) | start);
                let got = decode(&r, all_sel(&r));
                if start <= slice_max {
                    assert_eq!(got.unwrap().0.colors[0].unwrap().slices, (start, slice_max), "SLICE_MAX {slice_max} SLICE_START {start}");
                } else {
                    assert_eq!(got.err(), Some(crate::gpu::native_frame::images::name::TARGET_VIEW), "SLICE_MAX {slice_max} SLICE_START {start}");
                }
            }
        }
    }

    /// Piece covdbs, rows ctx-0083 and the DB_DFSM_CONTROL rows 61 to 63: PUNCHOUT_MODE AUTO (0) and FORCE_OFF (2, the game's word and RADV's) change nothing; FORCE_ON (1) and
    /// RESERVED (3) are refused on a draw whose pixel stage runs and read as nothing on one that has none; the drain and overflow bits change nothing.
    #[test]
    fn covdbs_dfsm_punchout_every_value() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        for mode in 0..4u32 {
            let mut r = all_targets();
            set(&mut r, 0x28038, mode);
            let got = decode(&r, all_sel(&r));
            assert_eq!(got, if mode == 1 || mode == 3 { Err(refusal::DFSM_PUNCHOUT_FORCED) } else { Ok(want) }, "mode {mode}");
            // Second pass (row 61): with the binner disabled (PA_SC_BINNER_CNTL_0.BINNING_MODE 2 or 3) there is no batch to cull in: every mode is the plain launch.
            for binner in [2u32, 3] {
                let mut b = all_targets();
                set(&mut b, 0x28038, mode);
                set(&mut b, 0x28C44, binner);
                assert_eq!(decode(&b, all_sel(&b)), Ok(want), "mode {mode} binning mode {binner}");
            }
            for binner in [0u32, 1] {
                let mut b = all_targets();
                set(&mut b, 0x28038, mode);
                set(&mut b, 0x28C44, binner);
                assert_eq!(decode(&b, all_sel(&b)), if mode == 1 || mode == 3 { Err(refusal::DFSM_PUNCHOUT_FORCED) } else { Ok(want) }, "mode {mode} binning mode {binner}");
            }
            // No colour slot, no consumer of the program (EXEC_ON_NOOP clear, nothing that changes a write): no pixel stage runs, so nothing is forced.
            let none = ColorSelect::of(&r, 0);
            assert!(decode(&r, none).is_ok(), "mode {mode} without a pixel stage");
            // EXEC_ON_NOOP keeps the stage that runs with no colour.
            or_bits(&mut r, 0x2880C, 1 << 10);
            assert_eq!(decode(&r, none).is_ok(), mode == 0 || mode == 2, "mode {mode} with EXEC_ON_NOOP");
        }
        // Third pass (covdbs3, row 61): with binning allowed or forced, FORCE_ON on a program PAL's `PsAllowsPunchout` allows (CB_SHADER_MASK set, no KILL_ENABLE, no
        // EXEC_ON_HIER_FAIL or EXEC_ON_NOOP, Z_ORDER EARLY_Z_THEN_LATE_Z) is the plain launch the engine reads AUTO as; one it does not allow, and RESERVED, stay refused.
        let mut checked = 0;
        for (shader, mask, mode, refused) in [
            (1u32 << 4, 0xFu32, 1u32, false), (1 << 4, 0xF, 3, true), (1 << 4, 0xF, 0, false), (1 << 4, 0xF, 2, false),
            (0, 0xF, 1, true), (1 << 5, 0xF, 1, true), ((1 << 4) | (1 << 6), 0xF, 1, true), ((1 << 4) | (1 << 9), 0xF, 1, true),
            ((1 << 4) | (1 << 10), 0xF, 1, true), (1 << 4, 0, 1, true),
        ] {
            for binner in [0u32, 1, 2, 3] {
                let mut plain = all_targets();
                set(&mut plain, 0x2880C, shader);
                set(&mut plain, 0x2823C, mask);
                set(&mut plain, 0x28C44, binner);
                set(&mut plain, 0x28038, 2);
                let want = decode(&plain, all_sel(&plain));
                let mut r = plain.clone();
                set(&mut r, 0x28038, mode);
                let got = decode(&r, all_sel(&r));
                if want.is_ok() {
                    checked += 1;
                    // With CB_SHADER_MASK 0 the draw has no colour target and no depth result: its pixel stage is not invoked, so there is nothing to cull
                    // and the decode has no punch-out refusal to give (the pure rule below still names the program as not allowed).
                    assert_eq!(got, if refused && binner < 2 && mask != 0 { Err(refusal::DFSM_PUNCHOUT_FORCED) } else { want }, "shader {shader:#x} mask {mask:#x} mode {mode} binning mode {binner}");
                }
                assert_eq!(depth_block::dfsm_punchout_forced(mode, binner, depth_block::ps_allows_punchout(mask, shader)), refused && binner < 2, "pure rule: shader {shader:#x} mask {mask:#x} mode {mode} binning {binner}");
            }
        }
        assert!(checked >= 16, "the decode of the plain draw ran for {checked} cases");
        // The game's word (FORCE_OFF) with every other bit pattern of the register: POPS_DRAIN_PS_ON_OVERLAP and DISALLOW_OVERFLOW change nothing.
        for word in [0x2u32, 0x6, 0xA, 0xE, 0xFFFF_FFF2] {
            let mut r = all_targets();
            set(&mut r, 0x28038, word);
            assert_eq!(decode(&r, all_sel(&r)), Ok(want), "{word:#x}");
        }
    }

    /// Piece covdbs, rows ctx-0031 to 0033, 0041, 0062 to 0065: the forced hierarchical tests and the separate hierarchical functions.
    #[test]
    fn covdbs_hier_force_every_value_with_and_without_export() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        // FORCE_HIZ_ENABLE (1:0), FORCE_HIS_ENABLE0 (3:2), FORCE_HIS_ENABLE1 (5:4), FORCE_FULL_Z_RANGE (14:13): 0, 1 (alone) and 2 change nothing; 3 is reserved.
        for lo in [0u32, 2, 4, 13] {
            for v in 0..4u32 {
                let mut r = all_targets();
                set(&mut r, 0x2800C, v << lo);
                let got = decode(&r, all_sel(&r));
                // Second pass (rows 20 to 22, 30): the plane of `all_targets` has no tile surface, so no value of a hierarchical field reads anything.
                assert_eq!(got, Ok(want), "field at {lo} value {v}");
                // With a tile surface the reserved value is refused (the pure rule, `hier_refusal`).
                assert_eq!(depth_block::hier_refusal(v << lo, 0, 0, 0, 3 | (1 << 29), 1, true, true), (v == 3).then_some(refusal::DB_HIER_FORCE_UNMODELED), "tiled, field at {lo} value {v}");
                assert_eq!(depth_block::hier_refusal(v << lo, 0, 0, 0, 3, 1, true, true), None, "untiled, field at {lo} value {v}");
                // Not a plane bound: the field acts on no surface.
                let mut r = Regs::new();
                set(&mut r, 0x28034, (64 << 16) | 64);
                set(&mut r, 0x2800C, v << lo);
                assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok(), "no plane, field at {lo} value {v}");
            }
        }
        // FORCE_ENABLE beside the program's depth export (DB_SHADER_CONTROL bit 0) with a plane bound; the stencil value exports (bits 1, 2) by the pure rule
        // (the draw decode refuses a consumed stencil test beside them on its own, `stencil_export`).
        let mut r = all_targets();
        set(&mut r, 0x2880C, 1);
        let with_export = decode(&r, all_sel(&r)).unwrap();
        for (lo, exports, ok) in [(0u32, 1u32, false), (2, 1, true), (4, 1, true), (13, 1, true)] {
            let mut r = all_targets();
            set(&mut r, 0x2880C, exports);
            set(&mut r, 0x2800C, 1 << lo);
            // No tile surface on the plane of `all_targets`: inert for every field; the pure rule with one: refused for the field the export meets.
            assert_eq!(decode(&r, all_sel(&r)), Ok(with_export), "field at {lo} with a depth export");
            assert_eq!(depth_block::hier_refusal(1 << lo, 0, exports, 0, 3 | (1 << 29), 1, true, true).is_none(), ok, "tiled, field at {lo} with a depth export");
        }
        use depth_block::hier_refusal as hr;
        for (lo, shader, refused) in [(0u32, 2u32, false), (0, 4, false), (2, 1, false), (2, 2, true), (2, 4, true), (4, 2, true), (4, 4, true), (4, 1, false), (13, 7, false)] {
            assert_eq!(hr(1 << lo, 0, shader, 0, 3 | (1 << 29), 1, true, true).is_some(), refused, "field at {lo} shader {shader:#x}");
            assert!(hr(1 << lo, 0, shader, 0, 3, 1, true, true).is_none(), "no tile surface, field at {lo} shader {shader:#x}");
        }
        // SEPARATE_HIZS_FUNC_ENABLE (bit 11 of DB_RENDER_OVERRIDE2): HIZ_ZFUNC (14:12), HIS_SFUNC_FF (17:15), HIS_SFUNC_BF (20:18) against ZFUNC (6:4),
        // STENCILFUNC (10:8) and STENCILFUNC_BF (22:20). all_targets: ZFUNC LESS (1), both stencil functions NEVER (0), both tests running.
        let word = |z: u32, ff: u32, bf: u32| (1u32 << 11) | (z << 12) | (ff << 15) | (bf << 18);
        // Third pass (covdbs3): a hierarchical function that accepts every relation the per-pixel one accepts (`covers`: ALWAYS, and LESS_EQUAL beside LESS) skips nothing
        // the per-pixel test passes, so only a function that refuses a relation the per-pixel function accepts (EQUAL beside LESS) is refused.
        for (over2, refused) in [(word(1, 0, 0), false), (word(2, 0, 0), true), (word(1, 3, 0), false), (word(1, 0, 7), false), (word(7, 7, 7), false), (word(3, 0, 0), false), (word(0, 0, 0), true), (word(4, 0, 0), true), (0x1F_F000, false)] {
            let mut r = all_targets();
            set(&mut r, 0x28010, over2);
            // Second pass (rows 51 to 54): the plane has no tile surface, so no hierarchical test exists to have a function; with one the functions are compared.
            assert_eq!(decode(&r, all_sel(&r)), Ok(want), "{over2:#x}");
            assert_eq!(depth_block::hier_refusal(0, over2, 0, ctx(&r, 0x28800), 3 | (1 << 29), 1, true, true), refused.then_some(refusal::DB_HIER_FUNC_SEPARATE), "tiled {over2:#x}");
        }
        // The relation sets, every pair: `covers(own, per_pixel)` is "own accepts at least what per_pixel accepts" (CompareFrag is the bit set less 1, equal 2, greater 4).
        for own in 0..8u32 {
            for per_pixel in 0..8u32 {
                let accepts = |f: u32, rel: u32| f & rel != 0;
                assert_eq!(depth_block::covers(own, per_pixel), [1u32, 2, 4].into_iter().all(|rel| !accepts(per_pixel, rel) || accepts(own, rel)), "own {own} per-pixel {per_pixel}");
            }
        }
        // The stencil functions take the same rule: STENCILFUNC (10:8) and STENCILFUNC_BF (22:20) against HIS_SFUNC_FF and HIS_SFUNC_BF, with the depth function equal.
        {
            let mut r = all_targets();
            set(&mut r, 0x28800, 1 | 2 | 4 | (1 << 4) | (1 << 7) | (3 << 8) | (1 << 20));
            let dctl = ctx(&r, 0x28800);
            let tiled = 3 | (1 << 29);
            let over2 = |z: u32, ff: u32, bf: u32| (1u32 << 11) | (z << 12) | (ff << 15) | (bf << 18);
            for (ff, bf, refused) in [(3u32, 1u32, false), (7, 7, false), (3, 3, false), (2, 1, true), (3, 2, true), (1, 1, true)] {
                assert_eq!(depth_block::hier_refusal(0, over2(1, ff, bf), 0, dctl, tiled, 1, true, true), refused.then_some(refusal::DB_HIER_FUNC_SEPARATE), "ff {ff} bf {bf}");
            }
        }
        // FORCE_HIZ_ENABLE beside a depth export (third pass): a promise against the depth function leaves the hierarchical test exact (`conservative_matches`):
        // GREATER_THAN_Z (2) beside LESS (1) and LESS_EQUAL (3), LESS_THAN_Z (1) beside GREATER (4) and GREATER_EQUAL (6); every other pairing, and no promise, stays refused.
        for promise in 0..4u32 {
            for zfunc in 0..8u32 {
                let shader = 1 | (promise << 13);
                let dctl = 1 | 2 | (zfunc << 4);
                let exact = matches!((promise, zfunc), (1, 4 | 6) | (2, 1 | 3));
                assert_eq!(depth_block::conservative_matches(shader, dctl), exact, "promise {promise} zfunc {zfunc}");
                let got = depth_block::hier_refusal(1, 0, shader, dctl, 3 | (1 << 29), 1, true, true);
                assert_eq!(got.is_none(), exact, "FORCE_ENABLE beside the export, promise {promise} zfunc {zfunc}");
                // A depth test that is off has no direction to promise against; a stencil export is not helped by the depth promise.
                assert!(depth_block::hier_refusal(1, 0, shader, dctl, 3 | (1 << 29), 1, false, true).is_some());
                assert!(depth_block::hier_refusal(1 << 2, 0, shader | 2, dctl, 3 | (1 << 29), 1, true, true).is_some(), "HiS forced beside a stencil export");
            }
        }
        // A function of a test that does not run is read by nothing; the enable clear leaves every function alone.
        let mut r = all_targets();
        set(&mut r, 0x28800, 2 | 4 | (1 << 4));
        set(&mut r, 0x28010, word(1, 5, 6));
        assert!(decode(&r, all_sel(&r)).is_ok(), "stencil test off");
        set(&mut r, 0x28800, 1 | (1 << 4));
        set(&mut r, 0x28010, word(5, 0, 0));
        assert!(decode(&r, all_sel(&r)).is_ok(), "depth test off");
    }

    /// Piece covdbs, rows 27, 47, 68, 69: FORCE_COLOR_KILL and the depth-result bits of DB_DEPTH_CONTROL kill the colour (every write mask 0); ENABLE_COLOR_WRITES_ON_DEPTH_FAIL with a
    /// test that can fail stays refused; DISABLE_COLOR_ON_VALIDATION stays refused with a colour slot.
    #[test]
    fn covdbs_color_kill_and_depth_result_bits() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let base = all_targets();
        let (want, _) = decode(&base, all_sel(&base)).unwrap();
        assert_eq!(want.color_count(), 8);
        // The kill by the override: no slot is drawn to (rows 27 and 69, second pass: a kill that leaves the program no consumer is the stage-less draw, `kill_is_noop`).
        let mut r = all_targets();
        set(&mut r, 0x2800C, 1 << 10);
        assert_eq!(ColorSelect::of(&r, 0xFF).write_masks, 0);
        assert_eq!(decode(&r, all_sel(&r)).unwrap().0.color_count(), 0);
        // A program that is a consumer by another way (EXEC_ON_NOOP, KILL_ENABLE with a depth write): exact, no colour attachment.
        for shader in [1u32 << 10, 1 << 6] {
            let mut r = all_targets();
            set(&mut r, 0x2800C, 1 << 10);
            set(&mut r, 0x2880C, shader);
            let (t, f) = decode(&r, all_sel(&r)).unwrap();
            assert_eq!((t.color_count(), t.depth.is_some(), f.z_write), (0, true, true), "shader {shader:#x}");
        }
        // The same by DB_DEPTH_CONTROL bit 31 with bit 30 clear while a test can fail; the override's other bits change nothing.
        let mut r = all_targets();
        let dctl = ctx(&r, 0x28800) | (1 << 31);
        set(&mut r, 0x28800, dctl);
        set(&mut r, 0x2880C, 1 << 10);
        assert_eq!(decode(&r, all_sel(&r)).unwrap().0.color_count(), 0);
        // Bit 30 alone, and bits 30 and 31: colour on a failing fragment, which Vulkan discards: refused by name; with no test that can fail they change nothing.
        for bits in [1u32 << 30, 3 << 30] {
            let mut r = all_targets();
            let dctl = ctx(&r, 0x28800) | (bits << 0);
            set(&mut r, 0x28800, dctl);
            assert_eq!(decode(&r, all_sel(&r)), Err(refusal::DEPTH_RESULT_COLOR_WRITE_UNSUPPORTED), "bits {bits:#x}");
            let mut r = all_targets();
            set(&mut r, 0x28800, bits);
            let t = decode(&r, all_sel(&r)).unwrap().0;
            assert_eq!(t.color_count(), 8, "no test can fail: colour unchanged, bits {bits:#x}");
        }
        // DISABLE_COLOR_ON_VALIDATION (DB_RENDER_OVERRIDE2 bit 7) with a colour slot: refused; without one nothing is written.
        let mut r = all_targets();
        set(&mut r, 0x28010, 1 << 7);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_COLOR_KILL_UNMODELED));
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        // The pure rule: the two forms and what they need.
        assert!(depth_block::color_killed(0, 1 << 10, || unreachable!()));
        assert!(depth_block::color_killed(1 << 31, 0, || true));
        assert!(!depth_block::color_killed(1 << 31, 0, || false));
        assert!(!depth_block::color_killed(3 << 30, 0, || true));
        assert!(!depth_block::color_killed(0, 0, || true));
    }

    /// Piece covdbs, rows 9 to 19 (DB_COUNT_CONTROL), the game's words of the override registers and DB_STENCILREFMASK_BF: any word decodes as the base does.
    #[test]
    fn covdbs_count_control_and_game_words_change_nothing() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        // DB_COUNT_CONTROL: the reset word the game keeps (0x11000100), all ones and each field alone at each of its values.
        for word in [0x1100_0100u32, 0, u32::MAX, 0x1, 0x2, 0x4, 0x8, 0x70, 0xF00, 0xF000, 0xF_0000, 0xF0_0000, 0xF00_0000, 0xF000_0000, 0x5555_5555, 0xAAAA_AAAA] {
            let mut r = all_targets();
            set(&mut r, 0x28004, word);
            assert_eq!(decode(&r, all_sel(&r)), Ok(want), "DB_COUNT_CONTROL {word:#x}");
        }
        // DB_RENDER_OVERRIDE 0 and 0x20000000 (FORCE_Z_VALID), DB_RENDER_OVERRIDE2 0, DB_DFSM_CONTROL 2, DB_RENDER_CONTROL 0x10 and 0x60 (the game's words).
        for (a, w) in [(0x2800Cu32, 0u32), (0x2800C, 0x2000_0000), (0x28010, 0), (0x28038, 2), (0x28000, 0x10), (0x28000, 0x60)] {
            let mut r = all_targets();
            set(&mut r, a, w);
            assert_eq!(decode(&r, all_sel(&r)), Ok(want), "{a:#x} = {w:#x}");
        }
        // DB_STENCILREFMASK_BF (0x0180C340 to 0x01FFFFFF in the saves): the decode does not read it; the back face's words are `facts` (the face tests).
        for w in [0x0180_C340u32, 0x01FF_FF44, 0x01FF_FFFF, 0, u32::MAX] {
            let mut r = all_targets();
            set(&mut r, 0x28434, w);
            assert!(decode(&r, all_sel(&r)).is_ok(), "{w:#x}");
        }
    }

    /// Piece covdbs, rows 80 to 83: EXEC_IF_OVERLAPPED (bit 17) beside PRIMITIVE_ORDERED_PIXEL_SHADER (bit 16), POPS_OVERLAP_NUM_SAMPLES (22:20) and PRE_SHADER_DEPTH_COVERAGE_ENABLE (bit 23).
    #[test]
    fn covdbs_pops_and_post_depth_coverage_rows() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // The four encodings of bits 17 and 16: both set is the ordered form (covdbs2 row 81: the bit picks when an overlapped wave launches).
        for (word, want) in [(0u32, Ok(PopsRequest::Off)), (1 << 16, Ok(PopsRequest::Required)), (1 << 17, Ok(PopsRequest::Off)), (3 << 16, Ok(PopsRequest::Required))] {
            assert_eq!(pops_request(word), want, "{word:#x}");
            // The game's word 0x20600 (EXEC_IF_OVERLAPPED with the ordered shader off, the saves' 1-1): admitted.
        }
        assert_eq!(pops_request(0x20600), Ok(PopsRequest::Off));
        // The overlap samples: read only with the ordered shader; 0 to 4 are log2 of 1 to 16 samples (RADV), 5 to 7 the same ordered form (covdbs2 row 82).
        for v in 0..8u32 {
            assert_eq!(pops_request(v << 20), Ok(PopsRequest::Off), "ordered off, samples {v}");
            assert_eq!(pops_request((1 << 16) | (v << 20)), Ok(PopsRequest::Required), "ordered on, samples {v}");
        }
        // PRE_SHADER_DEPTH_COVERAGE_ENABLE: read only by a program that receives the coverage input (SPI_PS_INPUT_ENA or ADDR bit 14).
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        for (ena, addr, refused) in [(0u32, 0u32, false), (1 << 14, 0, true), (0, 1 << 14, true), (0x7FFF & !(1 << 14), 0x7FFF & !(1 << 14), false)] {
            let mut r = all_targets();
            set(&mut r, 0x286CC, ena);
            set(&mut r, 0x286D0, addr);
            set(&mut r, 0x2880C, 1 << 23);
            assert_eq!(decode(&r, all_sel(&r)), if refused { Err(refusal::POST_DEPTH_COVERAGE_UNSUPPORTED) } else { Ok(want) }, "ENA {ena:#x} ADDR {addr:#x}");
            set(&mut r, 0x2880C, 0);
            assert_eq!(decode(&r, all_sel(&r)), Ok(want), "bit 23 clear, ENA {ena:#x} ADDR {addr:#x}");
        }
        // CONSERVATIVE_Z_EXPORT (14:13): 0 any, 1 less-than and 2 greater-than are promises that leave the result alone (Vulkan DepthLess and DepthGreater); 3 is reserved.
        for v in 0..4u32 {
            let mut r = all_targets();
            set(&mut r, 0x2880C, 1 | (v << 13));
            assert_eq!(decode(&r, all_sel(&r)), if v == 3 { Err(refusal::CONSERVATIVE_Z_EXPORT_RESERVED) } else { Ok(decode(&{ let mut z = all_targets(); set(&mut z, 0x2880C, 1); z }, all_sel(&r)).unwrap()) }, "value {v}");
        }
    }

    /// Covdbs2 row 78: CONSERVATIVE_Z_EXPORT 3 qualifies the depth the program exports for the depth test that compares it: with no export, or no depth test, every value
    /// is read by nothing; with both it stays the named reserved value. Must change nothing: the values 0 to 2 with the export.
    #[test]
    fn covdbs2_conservative_z_export_three_needs_an_export_and_a_depth_test() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let tested = all_targets();
        let mut untested = all_targets();
        set(&mut untested, 0x28800, 0);
        for (name, regs) in [("tested", &tested), ("untested", &untested)] {
            for export in [0u32, 1] {
                let mut r = regs.clone();
                set(&mut r, 0x2880C, export);
                let plain = decode(&r, all_sel(&r));
                for v in 0..3u32 {
                    let mut z = regs.clone();
                    set(&mut z, 0x2880C, export | (v << 13));
                    assert_eq!(decode(&z, all_sel(&z)), plain, "{name} export {export} value {v}");
                }
                let mut z = regs.clone();
                set(&mut z, 0x2880C, export | (3 << 13));
                let want = if name == "tested" && export == 1 { Err(refusal::CONSERVATIVE_Z_EXPORT_RESERVED) } else { plain };
                assert_eq!(decode(&z, all_sel(&z)), want, "{name} export {export} value 3");
            }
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
        // ALPHA_TO_MASK_DISABLE (DB_SHADER_CONTROL bit 11), with the alpha to mask enable clear or set, is no refusal (`drawstate::alpha_to_mask_on`).
        let mut r = all_targets();
        let want = decode(&r, all_sel(&r)).unwrap();
        set(&mut r, 0x2880C, 1 << 11);
        assert_eq!(decode(&r, all_sel(&r)), Ok(want));
        set(&mut r, 0x28B70, 1);
        assert_eq!(decode(&r, all_sel(&r)), Ok(want));
        set(&mut r, 0x2880C, 0);
        assert_eq!(decode(&r, all_sel(&r)), Ok(want));
        // Lossy DCC (covcb2m): the precision words are taken with and without DCC_ENABLE (`covcb2m_dcc_lossy_every_precision`).
        let mut r = all_targets();
        set(&mut r, 0x28C78 + 0x3C * 2, 0xF << 14);
        or_bits(&mut r, 0x28C70 + 0x3C * 2, (1 << 28));
        assert!(decode(&r, all_sel(&r)).is_ok());
        // SX_BLEND_OPT_EPSILON: slot n's nibble, nothing for another slot's.
        let mut r = all_targets();
        set(&mut r, 0x28758, 0xF << 12);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::SX_BLEND_OPT_UNMODELED));
        assert!(decode(&r, ColorSelect::of(&r, 0xF7)).is_ok());
        // DISABLE_COLOR_ON_VALIDATION needs a colour slot (no source defines "validation"); the shader order bits and EQAA need nothing but a draw.
        let mut r = all_targets();
        set(&mut r, 0x28010, 1 << 7);
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::TARGET_COLOR_KILL_UNMODELED));
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        let mut r = Regs::new();
        set(&mut r, 0x28034, (64 << 16) | 64);
        // EXEC_IF_OVERLAPPED is inert, with or without an attachment, alone or beside the ordered shader (fixlive4, covdbs2 row 81).
        set(&mut r, 0x2880C, 1 << 17);
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        set(&mut r, 0x2880C, 3 << 16);
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        // EXEC_ON_HIER_FAIL and FORCE_SHADER_Z_ORDER are the draw's order, not refusals.
        set(&mut r, 0x2880C, 1 << 9);
        set(&mut r, 0x2800C, 1 << 6);
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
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
        // register's name, `reserved_bits.rs`); bit 24 is SLICE_MAX 2048, a slice of the view like any other (the device limit is the image's).
        let mut r = all_targets();
        set(&mut r, 0x28C6C, 3 << 30);
        assert_eq!(decode(&r, all_sel(&r)), Err("reserved_bits:CB_COLORn_VIEW"));
        set(&mut r, 0x28C6C, 1 << 24);
        assert_eq!(decode(&r, all_sel(&r)).unwrap().0.colors[0].unwrap().slices, (0, 2048));
        // A SLICE_MAX bit above bit 23 is a slice of the colour view (13 bits), not the depth view's read-only flag.
        set(&mut r, 0x28C6C, 5 << 13);
        assert_eq!(decode(&r, all_sel(&r)).unwrap().0.colors[0].unwrap().slices, (0, 5));
    }

    /// covcb2m, rows ctx-1007, 1008, 1043, 1045, 1051, 1052 (CB_COLORn_INFO FAST_CLEAR and COMPRESSION, the CMASK and FMASK base words and their
    /// extensions): every slot, both flags, five base words and four extension bytes decode, and the decoded colours are the flags-off decode's
    /// (nothing in the state changes: the flags say where the card keeps the samples, not what they are). A slot the draw does not write is not read.
    #[test]
    fn covcb2m_cmask_fmask_words_every_value() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let plain = all_targets();
        let want = decode(&plain, all_sel(&plain)).unwrap();
        for n in 0..8u32 {
            for flags in 0..4u32 {
                for base in [0u32, 1, 0x10_0000, 0x8000_0000, 0xFFFF_FFFF] {
                    for ext in [0u32, 1, 0x80, 0xFF] {
                        let mut r = all_targets();
                        or_bits(&mut r, 0x28C70 + 0x3C * n, flags << 13);
                        for (word, ext_word) in [(0x28C7C + 0x3C * n, 0x28E60 + 4 * n), (0x28C84 + 0x3C * n, 0x28E80 + 4 * n)] {
                            or_bits(&mut r, word, base);
                            or_bits(&mut r, ext_word, ext);
                        }
                        let got = decode(&r, all_sel(&r)).unwrap_or_else(|e| panic!("slot {n} flags {flags} base {base:#x} ext {ext:#x}: {e}"));
                        assert_eq!(got.0.colors, want.0.colors, "slot {n} flags {flags} base {base:#x} ext {ext:#x}");
                        assert!(decode(&r, ColorSelect::of(&r, 0xFF & !(1 << n))).is_ok(), "slot {n}: unwritten");
                    }
                }
            }
        }
    }

    /// covcb2m2: the four rows that make a CMASK or FMASK plane's extent (CMASK_IS_LINEAR, CMASK_ADDR_TYPE, FMASK_SW_MODE, CMASK_PIPE_ALIGNED) are
    /// applied, and with every value of each on every slot the decode is the flags-off decode (the extent bounds a metadata fill; it is not read by the
    /// decode).
    #[test]
    fn covcb2m2_extent_rows_are_applied_and_change_nothing_in_the_decode() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        for id in ["ctx-1013", "ctx-1019", "ctx-1060", "ctx-1062"] {
            let f = FIELDS.iter().find(|f| f.id == id).unwrap();
            assert!(matches!(f.disp, Disp::Applied(_)), "{id}");
            for k in 0..f.count {
                for v in 0..(1u32 << (f.hi - f.lo + 1)) {
                    let mut r = all_targets();
                    put_field(&mut r, f, k, v);
                    assert_eq!(decode(&r, all_sel(&r)), Ok(want), "{id} instance {k} value {v}");
                }
            }
        }
    }

    /// covcb2m, rows ctx-1036 and ctx-1037 (DCC_CONTROL LOSSY_RGB_PRECISION bits 13:10 and LOSSY_ALPHA_PRECISION bits 17:14): every value 0 to 15 of
    /// each, with and without DCC_ENABLE, on every slot, decodes to the precision-0 state (the native image stores exact colour).
    #[test]
    fn covcb2m_dcc_lossy_every_precision() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        for n in 0..8u32 {
            for dcc in [0u32, 1] {
                let mut zero = all_targets();
                or_bits(&mut zero, 0x28C70 + 0x3C * n, dcc << 28);
                let want = decode(&zero, all_sel(&zero)).unwrap();
                for rgb in 0..16u32 {
                    for alpha in 0..16u32 {
                        let mut r = zero.clone();
                        or_bits(&mut r, 0x28C78 + 0x3C * n, (rgb << 10) | (alpha << 14));
                        let got = decode(&r, all_sel(&r)).unwrap_or_else(|e| panic!("slot {n} dcc {dcc} rgb {rgb} alpha {alpha}: {e}"));
                        assert_eq!(got.0.colors, want.0.colors, "slot {n} dcc {dcc} rgb {rgb} alpha {alpha}");
                    }
                }
            }
        }
    }

    /// Multisampled surfaces: every value of each field that makes a written slot or the depth plane one is refused by its name where the engine
    /// does not run it, on every slot, and the zero values change nothing. Values (Mesa `gfx103.json`): CB_COLORn_ATTRIB NUM_SAMPLES 3 bits and
    /// NUM_FRAGMENTS 2 bits, DB_Z_INFO NUM_SAMPLES 2 bits, PA_SC_AA_CONFIG MSAA_NUM_SAMPLES 3 bits (`msaa_unsupported`). The CMASK and FMASK
    /// words are `covcb2m_cmask_fmask_words_every_value`'s.
    #[test]
    fn msaa_fields_refuse_by_their_names_on_every_slot() {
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
            // The joined reserved-bit gate checks the bits above the address byte on a written slot.
            for (addr, name) in [
                (0x28E60, "reserved_bits:CB_COLORn_CMASK_BASE_EXT"),
                (0x28E80, "reserved_bits:CB_COLORn_FMASK_BASE_EXT"),
            ] {
                let mut r = all_targets();
                or_bits(&mut r, addr + 4 * n, 0x100);
                assert_eq!(decode(&r, all_sel(&r)), Err(name), "slot {n}");
                assert!(decode(&r, ColorSelect::of(&r, 0xFF & !(1 << n))).is_ok(), "slot {n}: unwritten");
            }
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
        // No colour slot: coverage out and the depth-result colour writes have no colour write to act on (DEGAMMA is applied with a slot, covcb2b).
        let mut r = all_targets();
        set(&mut r, 0x28808, 0x00CC0018);
        set(&mut r, 0x28428, 1);
        let dctl = ctx(&r, 0x28800) | (3 << 30);
        set(&mut r, 0x28800, dctl);
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
        // DEGAMMA is no refusal any more: the written slots (format 5, number type 7) decode as they did, and coverage out refuses.
        assert_eq!(decode(&r, all_sel(&r)), Err(refusal::COVERAGE_OUT_UNSUPPORTED));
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
        // The anchor association flag still refuses for a one-sample draw.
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
    fn depthslice4_db_copies_refuse_and_inert_htile_controls_pass() {
        let allowed = |word: u32| depth_block::render_control_allowed(word, 0x1070);
        // A copy refuses, alone or with its parameters; the parameters alone (no copy bit) are read as nothing (covdbs rows 5 and 6).
        for word in [1 << 2, 1 << 3, (1 << 2) | (1 << 7), (1 << 3) | (0xF << 8), (1 << 2) | (1 << 3) | (1 << 7) | (0xF << 8)] {
            assert_eq!(db_control(word, true, allowed(word), refusal::DB_RENDER_CONTROL_UNSUPPORTED), Err(refusal::DB_RENDER_CONTROL_UNSUPPORTED), "{word:#x}");
        }
        for word in [1 << 4, 1 << 5, 1 << 6, 1 << 12, 1 << 7, 1 << 8, 1 << 9, 1 << 10, 1 << 11, 0xF80, 0x1FF0] {
            assert_eq!(db_control(word, true, allowed(word), refusal::DB_RENDER_CONTROL_UNSUPPORTED), Ok(()), "{word:#x}");
        }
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
            ("stencil plane", Box::new(|r| set(r, 0x28044, 1)), mr::RESOLVE_FORM),
            ("mask", Box::new(|r| set(r, 0x28238, 0x0F)), mr::RESOLVE_FORM),
            ("blend", Box::new(|r| set(r, 0x28784, 1 << 30)), mr::RESOLVE_FORM),
            ("rop", Box::new(|r| set(r, 0x28808, 0x00AA0030)), mr::RESOLVE_FORM),
        ];
        for (what, edit, name) in cases {
            let mut r = resolve_regs();
            edit(&mut r);
            assert_eq!(decode_resolve(&r), Err(name), "{what}");
        }
        // Vulkan provides SAMPLE_ZERO for these formats, but there is no sourced AMD CB result.
        let mut modes = Vec::new();
        for number in 0..8u32 {
            let mut r = resolve_regs();
            for n in 0..2u32 {
                set(&mut r, 0x28C70 + 0x3C * n, (10 << 2) | (number << 8));
            }
            let result = decode_resolve(&r);
            if matches!(number, 4 | 5) {
                assert_eq!(result, Err(mr::RESOLVE_FORM), "integer number type {number}");
            }
            if let Ok(pair) = result {
                assert_eq!(pair.mode, vk::ResolveModeFlags::AVERAGE, "number type {number}");
                modes.push(number);
            }
        }
        assert!(modes.contains(&0), "UNORM: {modes:?}");
        // Every other check is unchanged for an integer pair: a different size is still the form refusal.
        let mut r = resolve_regs();
        for n in 0..2u32 {
            set(&mut r, 0x28C70 + 0x3C * n, (10 << 2) | (4 << 8));
        }
        set(&mut r, 0x28EC0 + 4, (127 << 14) | 127);
        assert_eq!(decode_resolve(&r), Err(mr::RESOLVE_FORM));
    }

    #[test]
    fn a_depth_clear_loads_live_stencil_and_each_plane_uses_its_game_value() {
        use ash::vk::Handle as _;
        let view = vk::ImageView::from_raw(7);
        let layout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        let [d, s] = depth_attachments(view, layout, DepthLoad::default());
        assert_eq!([d.load_op, s.load_op], [vk::AttachmentLoadOp::LOAD; 2]);
        let [d, s] = depth_attachments(view, layout, DepthLoad { depth: Some(0.375_f32.to_bits()), stencil: None });
        assert_eq!([d.load_op, s.load_op], [vk::AttachmentLoadOp::CLEAR, vk::AttachmentLoadOp::LOAD]);
        assert_eq!(unsafe { d.clear_value.depth_stencil.depth }.to_bits(), 0.375_f32.to_bits());
        let [d, s] = depth_attachments(view, layout, DepthLoad { depth: None, stencil: Some(0xab) });
        assert_eq!([d.load_op, s.load_op], [vk::AttachmentLoadOp::LOAD, vk::AttachmentLoadOp::CLEAR]);
        assert_eq!(unsafe { s.clear_value.depth_stencil.stencil }, 0xab);
        assert_eq!([d.image_view, s.image_view], [view; 2]);
        assert_eq!([d.image_layout, s.image_layout], [layout; 2]);
        assert_eq!([d.store_op, s.store_op], [vk::AttachmentStoreOp::STORE; 2]);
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

    const HIER: u32 = 1 << 9;
    const KILL: u32 = 1 << 6;
    const COVERAGE_TO_MASK: u32 = 1 << 7;
    const MASK_EXPORT: u32 = 1 << 8;

    /// Z_ORDER (ctx-0499) and EXEC_ON_HIER_FAIL (ctx-0503): every value of each, the program that writes memory or not, DEPTH_BEFORE_SHADER, the
    /// program's exports and kills, and a device that offers EarlyAndLateFragmentTests or not (a made-up device report, the same code for both).
    #[test]
    fn z_order_and_exec_on_hier_fail_take_their_rule_per_value() {
        for z in 0..4u32 {
            for hier in [0, HIER] {
                for noop in [false, true] {
                    for device in [false, true] {
                        let w = |other: u32| shader_word(z, false, noop, other | hier);
                        // A program that writes no memory: no order is seen, whatever the fields say.
                        assert_eq!(ps_order(w(0), false, device), PsOrder::Unseen);
                        assert_eq!(ps_order(shader_word(z, true, noop, hier), false, device), PsOrder::Unseen);
                        // DEPTH_BEFORE_SHADER with a program that writes memory: the game's early tests, whatever Z_ORDER and the hierarchy bit say.
                        assert_eq!(ps_order(shader_word(z, true, noop, hier), true, device), PsOrder::ByGame, "z {z}");
                        // LATE_Z, RE_Z, and EXEC_ON_HIER_FAIL for every Z_ORDER: the late order, with no refusal, whatever else the word holds.
                        if z == 0 || z == 2 || hier != 0 {
                            for other in [0, 1, 2, 4, KILL, COVERAGE_TO_MASK, MASK_EXPORT] {
                                assert_eq!(ps_order(w(other), true, device), PsOrder::Late, "z {z} hier {hier:#x} other {other:#x}");
                            }
                            continue;
                        }
                        // EARLY_Z_THEN_LATE_Z and EARLY_Z_THEN_RE_Z with EXEC_ON_HIER_FAIL clear: a fragment that fails the early test runs no stores.
                        let both = if device { PsOrder::EarlyAndLate } else { PsOrder::EarlyOnly };
                        assert_eq!(ps_order(w(0), true, device), both, "z {z}");
                        // A program that can change the late test: the offer still gives the order; without it, the late fallback.
                        for bit in [KILL, COVERAGE_TO_MASK, MASK_EXPORT] {
                            assert_eq!(ps_order(w(bit), true, device), if device { PsOrder::EarlyAndLate } else { PsOrder::LateFallback }, "z {z} bit {bit:#x}");
                        }
                        // A program that exports depth or stencil: neither declared form tests early against it.
                        for bit in [1u32, 2, 4] {
                            assert_eq!(ps_order(w(bit), true, device), PsOrder::LateFallback, "z {z} export {bit:#x}");
                        }
                    }
                }
            }
        }
        // The must-change-nothing case: the default word (LATE_Z) is the late order for a program that writes memory and unseen for one that does not.
        assert_eq!(ps_order(0, true, true), PsOrder::Late);
        assert_eq!(ps_order(0, false, true), PsOrder::Unseen);
    }

    /// The program's declaration (`tests_declare_of`, the spec word and so the store key) from the DB_SHADER_CONTROL word, the program and the
    /// device's offer, on a made-up device report both ways (`offer_modes::modes`): a program that writes memory with Z_ORDER 1 or 3,
    /// EXEC_ON_HIER_FAIL clear and DEPTH_BEFORE_SHADER clear declares the early and late form where the device offers it, the early form where
    /// the program cannot change the late test; every other word and program declares nothing, so the keys of programs that did not declare stay
    /// as they were.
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
            for noop in [false, true] {
                for z in [1, 3] {
                    // Writes memory, early then late, no DEPTH_BEFORE_SHADER: the offer's form, else the early form where the program cannot kill.
                    let both = if offered { TestsDeclare::EarlyAndLateFragmentTests } else { TestsDeclare::EarlyFragmentTests };
                    assert_eq!(tests_declare_of(shader_word(z, false, noop, 0), true, device), both, "z {z} noop {noop}");
                    assert_eq!(tests_declare_of(shader_word(z, false, noop, 1 << 11), true, device), both, "ALPHA_TO_MASK_DISABLE is not the program's");
                    for bit in [KILL, COVERAGE_TO_MASK, MASK_EXPORT] {
                        let w = shader_word(z, false, noop, bit);
                        assert_eq!(tests_declare_of(w, true, device), if offered { TestsDeclare::EarlyAndLateFragmentTests } else { TestsDeclare::Nothing }, "z {z} bit {bit:#x}");
                    }
                    // Writes no memory: nothing, whatever the word says.
                    assert_eq!(tests_declare_of(shader_word(z, false, noop, 0), false, device), TestsDeclare::Nothing);
                    // The program that exports depth or stencil: nothing (the translation refuses to declare with them).
                    for bit in [1u32, 2, 4] {
                        assert_eq!(tests_declare_of(shader_word(z, false, noop, bit), true, device), TestsDeclare::Nothing, "export {bit:#x}");
                    }
                    // EXEC_ON_HIER_FAIL: the late order, nothing declared. DEPTH_BEFORE_SHADER is `Spec::early_tests`, whose keys do not change.
                    assert_eq!(tests_declare_of(shader_word(z, false, noop, HIER), true, device), TestsDeclare::Nothing);
                    assert_eq!(tests_declare_of(shader_word(z, true, noop, 0), true, device), TestsDeclare::Nothing);
                }
                // LATE_Z and RE_Z: nothing declared.
                for z in [0, 2] {
                    assert_eq!(tests_declare_of(shader_word(z, false, noop, 0), true, device), TestsDeclare::Nothing, "z {z}");
                }
            }
            // One program met with two different order values has two different declarations: the draw's check (`ps_shader_control_differs`)
            // is on this inequality.
            assert_ne!(tests_declare_of(shader_word(1, false, true, 0), true, true), tests_declare_of(shader_word(1, false, true, HIER), true, true));
        }
    }

    /// The pixel stage of a draw (`ps_draw_of`): EXEC_ON_NOOP (ctx-0504) clear with no consumer gives no fragment stage; every consumer keeps the
    /// stage; a stage whose memory writes are not known is refused by name unless the draw has no stage anyway.
    #[test]
    fn a_draw_with_no_consumer_and_exec_on_noop_clear_has_no_fragment_stage() {
        let color = all_targets();
        let (tc, fc) = decode(&color, all_sel(&color)).unwrap();
        assert!(tc.color_count() > 0);
        let none = Targets { colors: Default::default(), ..tc };
        let writes_depth = ds_facts(true, false);
        let writes_stencil = ds_facts(false, true);
        let no_write = DsFacts { z_write: false, s_write: false, ..ds_facts(false, false) };
        let word = |noop: bool, other: u32| shader_word(1, false, noop, other);
        let ps = |shader: u32, a2m: u32, facts: &DsFacts, t: &Targets, writes: Option<bool>, device: bool| {
            let mut r = Regs::new();
            set(&mut r, 0x2880C, shader);
            set(&mut r, 0x28B70, a2m);
            ps_draw_of(&r, facts, t, writes, device)
        };
        for noop in [false, true] {
            // A colour slot written is a consumer: the stage stays, whatever the other bits say.
            assert!(!ps(word(noop, 0), 0, &fc, &tc, Some(true), true).unwrap().no_stage);
            assert!(!ps(word(noop, KILL), 0, &writes_depth, &tc, Some(false), false).unwrap().no_stage);
        }
        // EXEC_ON_NOOP set: the depth block never turns the stage off, with or without a consumer.
        assert!(!ps(word(true, 0), 0, &no_write, &none, Some(true), true).unwrap().no_stage);
        // EXEC_ON_NOOP clear and nothing written: the stage is gone, whatever Z_ORDER, DEPTH_BEFORE_SHADER and the program's memory writes say.
        for z in 0..4u32 {
            for dbs in [false, true] {
                for writes in [Some(true), Some(false), None] {
                    let d = ps(shader_word(z, dbs, false, 0), 0, &no_write, &none, writes, true).unwrap();
                    assert_eq!((d.no_stage, d.order), (true, PsOrder::Unseen), "z {z} dbs {dbs}");
                }
            }
        }
        // A kill, a coverage export or an alpha to mask changes a depth or stencil write: a consumer when the draw writes one, not when it does not.
        for bit in [KILL, COVERAGE_TO_MASK, MASK_EXPORT] {
            for facts in [&writes_depth, &writes_stencil] {
                assert!(!ps(word(false, bit), 0, facts, &none, Some(true), true).unwrap().no_stage, "bit {bit:#x}");
            }
            assert!(ps(word(false, bit), 0, &no_write, &none, Some(true), true).unwrap().no_stage, "bit {bit:#x}");
        }
        assert!(!ps(word(false, 0), 1, &writes_depth, &none, Some(true), true).unwrap().no_stage);
        assert!(ps(word(false, 0), 1, &no_write, &none, Some(true), true).unwrap().no_stage);
        // Writing depth with nothing that can change it: no consumer.
        assert!(ps(word(false, 0), 0, &writes_depth, &none, Some(true), true).unwrap().no_stage);
        // A depth or stencil export is a consumer.
        for bit in [1u32, 2, 4] {
            assert!(!ps(word(false, bit), 0, &no_write, &none, Some(true), true).unwrap().no_stage, "export {bit:#x}");
        }
        // A stage known only by its analysis: refused by name when the draw keeps it.
        assert_eq!(ps(word(true, 0), 0, &fc, &tc, None, true), Err(refusal::PIXEL_WRITES_MEMORY_UNKNOWN));
        // The early form's alpha to mask: counted only for a draw under EarlyFragmentTests that writes depth or stencil with alpha to mask on.
        let d = ps(word(true, 0), 1, &writes_depth, &tc, Some(true), false).unwrap();
        assert_eq!((d.order, d.early_alpha_to_mask), (PsOrder::EarlyOnly, true));
        for (a2m, facts, device) in [(0, &writes_depth, false), (1, &no_write, false), (1, &writes_depth, true)] {
            assert!(!ps(word(true, 0), a2m, facts, &tc, Some(true), device).unwrap().early_alpha_to_mask);
        }
        // The default word with a colour slot: nothing happens to a draw (the must-change-nothing case).
        assert_eq!(ps(0, 0, &fc, &tc, Some(true), true), Ok(PsDraw { no_stage: false, order: PsOrder::Late, early_alpha_to_mask: false }));
    }

    /// The census rows of the pixel order: one split row for every combination, DEPTH_BEFORE_SHADER in the last, and the names are the census's.
    #[test]
    fn the_pixel_order_census_rows_split_the_draws_by_z_order_hier_fail_and_noop() {
        let mut seen = std::collections::BTreeSet::new();
        for z in 0..4u32 {
            for hier in [0, HIER] {
                for noop in [false, true] {
                    let row = ps_split_row(shader_word(z, false, noop, hier));
                    assert_eq!(ps_rows::NAMES[row], format!("ps_mem_z{z}_hier{}_noop{}", hier >> 9, u32::from(noop)), "row {row}");
                    assert!(seen.insert(row));
                }
            }
        }
        assert_eq!(ps_split_row(shader_word(2, true, true, HIER)), ps_rows::DEPTH_BEFORE_SHADER_SPLIT);
        assert_eq!(ps_rows::NAMES[ps_rows::DEPTH_BEFORE_SHADER_SPLIT], "ps_mem_depth_before_shader");
        assert_eq!(ps_rows::NAMES[ps_rows::EXPORT_INERT_EARLY], "ps_export_inert_early");
        assert_eq!(ps_rows::EXPORT_INERT_EARLY, ps_rows::DEPTH_BEFORE_SHADER_SPLIT + 1);
        assert_eq!(ps_rows::OVERLAP_INTERLOCK + 1, ps_rows::COUNT);
        assert_eq!(seen.len(), 16);
        assert_eq!(&ps_rows::NAMES[..4], ["ps_store_early_late", "ps_store_late_fallback", "ps_noop_no_fragment_stage", "ps_store_early_alpha_to_mask"]);
    }

    /// The facts the stage decode reads (`ds_facts_of`) are those `decode` makes.
    #[test]
    fn the_stage_decode_facts_are_the_targets_decode_facts() {
        let base = all_targets();
        let (_, facts) = decode(&base, all_sel(&base)).unwrap();
        assert_eq!(ds_facts_of(&base), facts);
        let mut depth = all_targets();
        set(&mut depth, 0x28800, 0x2 | 0x4 | (1 << 4));
        let (_, facts) = decode(&depth, all_sel(&depth)).unwrap();
        assert_eq!(ds_facts_of(&depth), facts);
    }

    /// The register-only decode does not read Z_ORDER, DEPTH_BEFORE_SHADER, EXEC_ON_HIER_FAIL or EXEC_ON_NOOP, nor DB_RENDER_OVERRIDE's
    /// FORCE_SHADER_Z_ORDER (inert, ctx-0034): the program-dependent rule is `ps_order`'s. EXEC_IF_OVERLAPPED is inert too (ctx-0510).
    #[test]
    fn the_target_decode_does_not_depend_on_the_pixel_order_bits() {
        let base = all_targets();
        let want = decode(&base, all_sel(&base)).unwrap();
        for word in [shader_word(1, false, false, 0), shader_word(2, false, true, HIER), shader_word(3, true, false, HIER), shader_word(0, true, true, 0)] {
            let mut r = all_targets();
            set(&mut r, 0x2880C, word);
            assert_eq!(decode(&r, all_sel(&r)), Ok(want), "{word:#x}");
        }
        let mut r = all_targets();
        set(&mut r, 0x2800C, 1 << 6);
        assert_eq!(decode(&r, all_sel(&r)), Ok(want), "FORCE_SHADER_Z_ORDER");
        // EXEC_IF_OVERLAPPED is inert (ctx-0510): the same decode as the word without it.
        let mut r = all_targets();
        set(&mut r, 0x2880C, 1 << 17);
        assert_eq!(decode(&r, all_sel(&r)), Ok(want), "EXEC_IF_OVERLAPPED without the ordered shader is read by nothing");
        set(&mut r, 0x2880C, 3 << 16);
        assert_eq!(decode(&r, all_sel(&r)), Ok(want), "EXEC_IF_OVERLAPPED beside the ordered shader is inert (covdbs2 row 81, fixlive4)");
    }

    /// The proof of the retirement of the rows of `draw.pops.exec_if_overlapped` (`catalogue/retired.tsv`): EXEC_IF_OVERLAPPED
    /// (DB_SHADER_CONTROL bit 17, ctx-0510) is a run-anyway bit (`exec_if_overlapped_is_a_run_anyway_bit`, best evidence G391), so for
    /// every word over bits 16 and 17, the sample field 0 to 7 and the words the game writes, the request, the register decode and the
    /// admitted form (offered or not) are those of the word with the bit clear.
    pub(crate) fn exec_if_overlapped_has_no_draw_consumer() -> bool {
        let bit = 1u32 << 17;
        let mut words = vec![0x20600, 0x0, 0x10, 0x50, 0x52, 0x810, 0x1410, bit, bit | (1 << 16)];
        for ordered in [0u32, 1 << 16] {
            for samples in 0..8u32 {
                words.push(ordered | bit | (samples << 20));
                words.push(ordered | (samples << 20));
            }
        }
        let base = all_targets();
        for word in words {
            let clear = word & !bit;
            if pops_request(word | bit) != pops_request(clear) || pops_request(word) != pops_request(clear) {
                return false;
            }
            for offered in [false, true] {
                if pops_form(word | bit, offered) != pops_form(clear, offered) {
                    return false;
                }
            }
            let (mut with, mut without) = (base.clone(), base.clone());
            set(&mut with, 0x2880C, word | bit);
            set(&mut without, 0x2880C, clear);
            if decode(&with, all_sel(&with)) != decode(&without, all_sel(&without)) {
                return false;
            }
        }
        FIELDS.iter().filter(|f| f.name == "EXEC_IF_OVERLAPPED").all(|f| matches!(f.disp, Disp::Inert(Why::ExecOverlap)))
    }

    #[test]
    fn exec_if_overlapped_has_no_draw_consumer_for_every_word() {
        assert!(exec_if_overlapped_has_no_draw_consumer());
        // The game's word is a draw now: it asks for no order and keeps the form of the word without the bit.
        assert_eq!(pops_request(0x20600), Ok(PopsRequest::Off));
        assert_eq!(pops_form(0x20600, false), Ok(PopsForm::Off));
        // With the ordered-pixel bit the interlock form is asked and a device without it stops by its own name (G372).
        assert_eq!(pops_form((1 << 17) | (1 << 16), true), Ok(PopsForm::Interlock));
        assert_eq!(pops_form((1 << 17) | (1 << 16), false), Err(refusal::PS_OVERLAP_ORDER_UNOFFERED));
        // Every sample encoding is the ordered form (covdbs2 row 82), with the bit set or clear.
        for samples in 5..8u32 {
            for word in [(1 << 16) | (samples << 20), (1 << 17) | (1 << 16) | (samples << 20)] {
                assert_eq!(pops_request(word), Ok(PopsRequest::Required), "{word:#x}");
            }
            // Without the ordered bit the sample field is not read.
            assert_eq!(pops_request((1 << 17) | (samples << 20)), Ok(PopsRequest::Off));
        }
    }

    #[test]
    fn primitive_ordered_pixel_shading_admission_covers_every_register_encoding() {
        let mut regs = Regs::new();
        set(&mut regs, 0x28034, (64 << 16) | 64);
        for ordered in [false, true] {
            for exec_if_overlapped in [false, true] {
                for samples in 0..8 {
                    let word = (u32::from(ordered) << 16) | (u32::from(exec_if_overlapped) << 17) | (samples << 20);
                    // Covdbs2 rows 81 and 82: every encoding of the ordered shader is the one ordered form; EXEC_IF_OVERLAPPED (ctx-0510) changes nothing (fixlive4).
                    let request: Result<PopsRequest, &'static str> = if ordered { Ok(PopsRequest::Required) } else { Ok(PopsRequest::Off) };
                    set(&mut regs, 0x2880C, word);
                    assert_eq!(pops_request(word), request, "{word:#x}");
                    assert_eq!(decode(&regs, ColorSelect::of(&regs, 0)).map(|_| ()), request.map(|_| ()), "{word:#x}");
                    for offered in [false, true] {
                        let form = match request {
                            Err(name) => Err(name),
                            Ok(PopsRequest::Off) => Ok(PopsForm::Off),
                            Ok(PopsRequest::Required) if offered => Ok(PopsForm::Interlock),
                            Ok(PopsRequest::Required) => Err(refusal::PS_OVERLAP_ORDER_UNOFFERED),
                        };
                        assert_eq!(pops_form(word, offered), form, "{word:#x}, offered {offered}");
                        assert_eq!(pops_form(word | (1 << 12) | 1, offered), form, "with early tests and depth export");
                    }
                }
            }
        }
        let row = |id: &str| FIELDS.iter().find(|f| f.id == id).unwrap_or_else(|| panic!("{id}"));
        assert!(matches!(row("ctx-0509").disp, Disp::Applied(_)));
        assert!(matches!(row("ctx-0510").disp, Disp::Inert(Why::ExecOverlap)));
        assert!(matches!(row("ctx-0511").disp, Disp::Applied(_)));
        assert_eq!(ps_rows::NAMES[ps_rows::OVERLAP_INTERLOCK], "ps_overlap_interlock");
    }

    /// DEPTH_BEFORE_SHADER with an export (`early_export_is_inert`): every combination of bits 0 to 2 with the bit set is counted, the bit clear
    /// or no export is not.
    #[test]
    fn an_export_under_early_tests_is_counted_and_nothing_else_is() {
        for export in 0..8u32 {
            assert_eq!(early_export_is_inert((1 << 12) | export), export != 0, "export {export}");
            assert!(!early_export_is_inert(export), "export {export} without the bit");
        }
        // Other bits do not matter (Z_ORDER, KILL_ENABLE, POPS).
        assert!(early_export_is_inert((1 << 12) | 1 | (3 << 4) | (1 << 6) | (1 << 16)));
        assert!(!early_export_is_inert((3 << 4) | (1 << 6) | (1 << 16)));
    }

    #[test]
    fn the_pixel_order_rows_are_applied_or_inert_and_exec_if_overlapped_is_inert() {
        let row = |id: &str| FIELDS.iter().find(|f| f.id == id).unwrap_or_else(|| panic!("{id}"));
        for id in ["ctx-0499", "ctx-0503", "ctx-0504"] {
            assert!(matches!(row(id).disp, Disp::Applied(_)), "{id}");
        }
        assert!(matches!(row("ctx-0034").disp, Disp::Inert(Why::ShaderZOrderHint)));
        assert!(matches!(row("ctx-0510").disp, Disp::Inert(Why::ExecOverlap)));
        assert!(row("ctx-0510").why().contains("run-anyway"));
        assert!(row("ctx-0034").why().contains("RE_Z"));
    }

    /// The register half of a depth or stencil copy (covdbs4): every value of the rule, each refusal by its name, and the order they come in.
    #[test]
    fn covdbs4_copy_of_every_value() {
        use depth_block::{copy_of, Copy, CopyTarget};
        use rdna::kernels::plane_copy::Plane;
        let tgt = |format: vk::Format, mask: u8| CopyTarget { slots: 1, slot0: Some(format), write_mask: mask, blend: false };
        let depth_t = tgt(vk::Format::R32_SFLOAT, 1);
        let stencil_t = tgt(vk::Format::R8_UINT, 1);
        let (zs, z, s, none) = ((true, true), (true, false), (false, true), (false, false));
        // One sample: sample 0 (COPY_SAMPLE 0) or COPY_CENTROID.
        assert_eq!(copy_of(4, z, none, (1, 1), [!0; 4], depth_t), Ok(Copy { plane: Plane::Depth, multisampled: false }));
        assert_eq!(copy_of(8, s, none, (1, 1), [!0; 4], stencil_t), Ok(Copy { plane: Plane::Stencil, multisampled: false }));
        assert_eq!(copy_of(4 | (3 << 8), z, none, (1, 1), [!0; 4], depth_t), Err(refusal::DB_COPY_SAMPLE));
        assert_eq!(copy_of(4 | (3 << 8) | (1 << 7), z, none, (1, 1), [!0; 4], depth_t).map(|c| c.plane), Ok(Plane::Depth));
        // The other plane may be written; the named one may not.
        assert_eq!(copy_of(4, zs, (false, true), (1, 1), [!0; 4], depth_t).map(|c| c.plane), Ok(Plane::Depth));
        assert_eq!(copy_of(8, zs, (true, false), (1, 1), [!0; 4], stencil_t).map(|c| c.plane), Ok(Plane::Stencil));
        assert_eq!(copy_of(4, zs, (true, false), (1, 1), [!0; 4], depth_t), Err(refusal::DB_COPY_PLANE_WRITTEN));
        assert_eq!(copy_of(8, zs, (false, true), (1, 1), [!0; 4], stencil_t), Err(refusal::DB_COPY_PLANE_WRITTEN));
        // The plane must be bound, and exactly one bit is set.
        assert_eq!(copy_of(4, s, none, (1, 1), [!0; 4], depth_t), Err(refusal::DB_COPY_PLANE_ABSENT));
        assert_eq!(copy_of(8, z, none, (1, 1), [!0; 4], stencil_t), Err(refusal::DB_COPY_PLANE_ABSENT));
        assert_eq!(copy_of(12, zs, none, (1, 1), [!0; 4], depth_t), Err(refusal::DB_COPY_BOTH_PLANES));
        assert_eq!(copy_of(12, none, none, (1, 1), [!0; 4], depth_t), Err(refusal::DB_COPY_BOTH_PLANES), "both bits are named before the planes");
        // More samples: the sample mask leaves one covered sample, and COPY_CENTROID is set or COPY_SAMPLE names it.
        let ms = |db: u32, mask: u32| copy_of(db, z, none, (4, 4), [mask; 4], depth_t);
        assert_eq!(ms(4 | (1 << 7), 1 << 2), Ok(Copy { plane: Plane::Depth, multisampled: true }));
        assert_eq!(ms(4 | (2 << 8), 1 << 2).map(|c| c.multisampled), Ok(true));
        assert_eq!(ms(4 | (1 << 8), 1 << 2), Err(refusal::DB_COPY_SAMPLE));
        assert_eq!(ms(4 | (1 << 7), 0xF), Err(refusal::DB_COPY_SAMPLE), "four covered samples are no one sample");
        assert_eq!(ms(4 | (1 << 7), 0), Err(refusal::DB_COPY_SAMPLE), "no covered sample");
        assert_eq!(ms(4 | (1 << 7), 1 << 6).map(|c| c.multisampled), Err(refusal::DB_COPY_SAMPLE), "a bit beyond the plane's samples covers none");
        // The colour surface: one slot, no blend, the plane's class, no sRGB, the first component only unless the format has one.
        let g = |t: CopyTarget| copy_of(4, z, none, (1, 1), [!0; 4], t);
        assert_eq!(g(CopyTarget { slots: 2, ..depth_t }), Err(refusal::DB_COPY_TARGET));
        assert_eq!(g(CopyTarget { slots: 0, ..depth_t }), Err(refusal::DB_COPY_TARGET));
        assert_eq!(g(CopyTarget { slot0: None, ..depth_t }), Err(refusal::DB_COPY_TARGET));
        assert_eq!(g(CopyTarget { blend: true, ..depth_t }), Err(refusal::DB_COPY_TARGET));
        assert_eq!(g(stencil_t), Err(refusal::DB_COPY_TARGET), "a depth copy into an unsigned format");
        assert_eq!(copy_of(8, s, none, (1, 1), [!0; 4], depth_t), Err(refusal::DB_COPY_TARGET), "a stencil copy into a float format");
        // An sRGB format is taken: the colour export goes through the format's own conversion (covdbs4c).
        assert_eq!(g(tgt(vk::Format::R8G8B8A8_SRGB, 1)).map(|c| c.plane), Ok(Plane::Depth));
        assert_eq!(g(CopyTarget { write_mask: 0, ..depth_t }), Err(refusal::DB_COPY_TARGET));
        assert_eq!(g(CopyTarget { write_mask: 0xF, ..depth_t }).map(|c| c.plane), Ok(Plane::Depth), "a one component format writes its component");
        assert_eq!(g(tgt(vk::Format::R16G16_SFLOAT, 0xF)), Err(refusal::DB_COPY_TARGET));
        assert_eq!(g(tgt(vk::Format::R8G8B8A8_UNORM, 0xF)), Err(refusal::DB_COPY_TARGET));
        assert_eq!(g(tgt(vk::Format::R8G8B8A8_UNORM, 3)), Err(refusal::DB_COPY_TARGET));
        assert_eq!(g(tgt(vk::Format::R8G8B8A8_UNORM, 1)).map(|c| c.plane), Ok(Plane::Depth), "the first component of a unorm surface");
        assert_eq!(g(tgt(vk::Format::R16_UNORM, 1)).map(|c| c.plane), Ok(Plane::Depth));
    
        // The four pixel masks must be one mask (radeonsi writes one for all pixels; the Vulkan sample mask is one mask): any pixel that differs is no one covered sample.
        let masks = |m: [u32; 4]| copy_of(4 | (1 << 7), z, none, (4, 4), m, depth_t);
        assert_eq!(masks([4, 4, 4, 4]).map(|c| c.multisampled), Ok(true));
        for odd in 0..4 {
            let mut m = [4u32; 4];
            m[odd] = 8;
            assert_eq!(masks(m), Err(refusal::DB_COPY_SAMPLE), "pixel {odd} of the quad covers another sample");
            m[odd] = 0;
            assert_eq!(masks(m), Err(refusal::DB_COPY_SAMPLE), "pixel {odd} of the quad covers none");
        }
        // Bits above the rasterizer's samples are no sample: they differ without effect.
        assert_eq!(masks([4, 4 | 0x10, 4 | 0x20, 4 | 0x8000]).map(|c| c.multisampled), Ok(true));
        // COPY_SAMPLE names the covered sample when COPY_CENTROID is clear: every value of the field, 0 to 15, against the covered sample 2 of four.
        for sample in 0..16u32 {
            let got = copy_of(4 | (sample << 8), z, none, (4, 4), [1 << 2; 4], depth_t);
            assert_eq!(got.is_ok(), sample == 2, "COPY_SAMPLE {sample}");
            // With COPY_CENTROID set the sample field is not read.
            assert!(copy_of(4 | (sample << 8) | (1 << 7), z, none, (4, 4), [1 << 2; 4], depth_t).is_ok(), "COPY_CENTROID with COPY_SAMPLE {sample}");
        }
        // The plane's samples, not the rasterizer's: a plane of 4 under a rasterizer of 8 takes covered samples 0..3 only.
        let eqaa = |mask: u32| copy_of(4 | (1 << 7), z, none, (8, 4), [mask; 4], depth_t);
        assert_eq!(eqaa(1 << 2), Ok(Copy { plane: Plane::Depth, multisampled: true }));
        assert_eq!(eqaa(1 << 6), Err(refusal::DB_COPY_SAMPLE), "sample 6 is a sample the plane has not");
        assert_eq!(eqaa(1 << 2 | 1 << 6), Err(refusal::DB_COPY_SAMPLE), "two covered samples");
        assert_eq!(copy_of(4 | (5 << 8), z, none, (8, 4), [1 << 2; 4], depth_t), Err(refusal::DB_COPY_SAMPLE), "COPY_SAMPLE 5 is no sample of the plane or the covered one");
        // A one-sample plane under a multisampled rasterizer: the one value goes to every covered sample, whatever the mask.
        for mask in [1u32, 0xF, 0xA] {
            assert_eq!(copy_of(4 | (1 << 7), z, none, (4, 1), [mask; 4], depth_t), Ok(Copy { plane: Plane::Depth, multisampled: false }), "mask {mask:#x}");
        }
        assert_eq!(copy_of(4 | (3 << 8), z, none, (4, 1), [0xF; 4], depth_t), Err(refusal::DB_COPY_SAMPLE), "COPY_SAMPLE 3 of a one-sample plane");
        // The plane's own sample count is DB_Z_INFO.NUM_SAMPLES (bits 3:2), every value.
        for log2 in 0..4u32 {
            assert_eq!(depth_block::plane_samples(log2 << 2 | 0x3), 1 << log2);
        }
        // Number classes: a stencil into a float, unorm or signed format is refused, a depth into an integer format is refused.
        for f in [vk::Format::R32_SINT, vk::Format::R8_SINT, vk::Format::R16_UNORM, vk::Format::R32_SFLOAT, vk::Format::R8_UNORM] {
            assert_eq!(copy_of(8, s, none, (1, 1), [!0; 4], tgt(f, 1)), Err(refusal::DB_COPY_TARGET), "stencil into {f:?}");
        }
        for f in [vk::Format::R32_UINT, vk::Format::R32_SINT, vk::Format::R8_UINT, vk::Format::R8_SINT, vk::Format::R16_UINT] {
            assert_eq!(copy_of(4, z, none, (1, 1), [!0; 4], tgt(f, 1)), Err(refusal::DB_COPY_TARGET), "depth into {f:?}");
        }
        // Every one-component format writes its component with a full mask (the class of the plane); a format of more components takes the first only.
        let one = [
            vk::Format::R8_UNORM, vk::Format::R8_SNORM, vk::Format::R8_SRGB, vk::Format::R16_UNORM, vk::Format::R16_SNORM, vk::Format::R16_SFLOAT, vk::Format::R32_SFLOAT,
        ];
        for f in one {
            assert!(depth_block::one_component(f), "{f:?}");
            assert_eq!(copy_of(4, z, none, (1, 1), [!0; 4], tgt(f, 0xF)).map(|c| c.plane), Ok(Plane::Depth), "depth into {f:?}");
        }
        for f in [vk::Format::R8_UINT, vk::Format::R16_UINT, vk::Format::R32_UINT] {
            assert!(depth_block::one_component(f), "{f:?}");
            assert_eq!(copy_of(8, s, none, (1, 1), [!0; 4], tgt(f, 0xF)).map(|c| c.plane), Ok(Plane::Stencil), "stencil into {f:?}");
        }
        for f in [vk::Format::R8G8_UNORM, vk::Format::R16G16_UNORM, vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB, vk::Format::B8G8R8A8_UNORM, vk::Format::R32G32_SFLOAT] {
            assert!(!depth_block::one_component(f), "{f:?}");
            assert_eq!(copy_of(4, z, none, (1, 1), [!0; 4], tgt(f, 0xF)), Err(refusal::DB_COPY_TARGET), "all components of {f:?}");
            assert_eq!(copy_of(4, z, none, (1, 1), [!0; 4], tgt(f, 1)).map(|c| c.plane), Ok(Plane::Depth), "first component of {f:?}");
        }
    }

    /// A copy draw as the target decode takes it (covdbs4): one colour slot of the plane's class, the plane neither tested nor written; each way it is not is
    /// named by the copy's own name, and with the copy bits clear nothing changes (the copy parameters are read by no copy).
    #[test]
    fn covdbs4_copy_targets() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let regs_of = |db: u32| {
            let mut r = all_targets();
            // One 32-bit float colour slot, written; depth plane only, not tested or written.
            for a in [0x28238, 0x2823C] {
                set(&mut r, a, 0xF);
            }
            set(&mut r, 0x28714, 4);
            set(&mut r, 0x28C70, (4 << 2) | (7 << 8));
            set(&mut r, 0x28800, 0);
            set(&mut r, 0x28044, 0);
            set(&mut r, 0x28000, db);
            r
        };
        let go = |r: &Regs| decode(r, ColorSelect::of(r, 1));
        // The draw without a copy bit decodes; the copy parameters alone change nothing in what it decodes to.
        let plain = go(&regs_of(0x10));
        assert!(plain.is_ok(), "{:?}", plain.as_ref().err());
        assert_eq!(go(&regs_of(0x10 | COPY_PARAMS_ALL)), plain, "COPY_CENTROID and COPY_SAMPLE with no copy bit read nothing");
        assert_eq!(go(&regs_of(0x10 | 0x1000)), plain, "DECOMPRESS_ENABLE is HTILE only");
        // The depth copy decodes, with and without its parameters.
        for db in [0x10 | 4, 0x10 | 4 | (1 << 7), 0x10 | 4 | COPY_PARAMS_ALL] {
            let got = go(&regs_of(db));
            assert!(got.is_ok(), "DB_RENDER_CONTROL {db:#x}: {:?}", got.as_ref().err());
        }
        // The named failures.
        assert_eq!(go(&regs_of(0x10 | 8)), Err(refusal::DB_COPY_PLANE_ABSENT), "a stencil copy of an unbound stencil plane");
        assert_eq!(go(&regs_of(0x10 | 12)), Err(refusal::DB_COPY_BOTH_PLANES));
        let mut r = regs_of(0x10 | 4);
        set(&mut r, 0x28800, 2 | 4);
        assert_eq!(go(&r), Err(refusal::DB_COPY_PLANE_WRITTEN), "the draw writes the depth it copies");
        let mut r = regs_of(0x10 | 4);
        set(&mut r, 0x28780, 1 << 30);
        assert_eq!(go(&r), Err(refusal::DB_COPY_TARGET), "blending on");
        let mut r = regs_of(0x10 | 4);
        set(&mut r, 0x28C70, (5 << 2) | (7 << 8));
        assert_eq!(go(&r), Err(refusal::DB_COPY_TARGET), "a two component colour surface written in full");
        let mut r = regs_of(0x10 | 4);
        set(&mut r, 0x28714, 0x44);
        set(&mut r, 0x28238, 0xFF);
        set(&mut r, 0x2823C, 0xFF);
        assert_eq!(decode(&r, ColorSelect::of(&r, 3)), Err(refusal::DB_COPY_TARGET), "two colour slots");
        // A bit above 13 keeps its refusal beside a copy.
        assert_eq!(go(&regs_of(0x10 | 4 | (1 << 14))), Err(refusal::DB_RENDER_CONTROL_UNSUPPORTED));
    }

    /// COPY_CENTROID (bit 7) with COPY_SAMPLE (bits 11:8).
    const COPY_PARAMS_ALL: u32 = 0xF80;

}

#[cfg(test)]
#[test]
fn allwhy_observes_pops_fields_and_the_injected_offer_only_for_geometry() {
    let ordered = 1 << 16;
    let shader = ordered | (1 << 17) | (7 << 20);
    assert_eq!(pops_request(shader), Ok(PopsRequest::Required));
    let mut evidence = Evidence::default();
    observe_pops(shader, Some(false), || false, &mut evidence);
    assert!(!evidence.contains(refusal::POPS_OVERLAP_SAMPLES_RESERVED));
    // EXEC_IF_OVERLAPPED (bit 17) is no refusal and leaves no evidence of one.
    assert!(!evidence.contains(refusal::DB_SHADER_ORDER_UNMODELED));
    assert!(evidence.contains(refusal::PS_OVERLAP_ORDER_UNOFFERED));
    for (resolve, offered) in [(true, false), (true, true), (false, true)] {
        let mut evidence = Evidence::default();
        observe_pops(ordered, Some(resolve), || offered, &mut evidence);
        assert!(!evidence.contains(refusal::PS_OVERLAP_ORDER_UNOFFERED));
    }
}

/// covdbz: the depth and stencil surface fields (DB_Z_INFO, DB_STENCIL_INFO, DB_HTILE_SURFACE, the write bases), every value of each.
/// Sources: Mesa `gfx10.json` and `gfx103.json` (fields), Linux `gc_10_3_0_sh_mask.h` (masks), Mesa `ac_descriptors.c` (what a driver writes).
#[cfg(test)]
mod covdbz_tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    /// The depth draw of the saves: DB_Z_INFO 0xA0000183 (32_FLOAT, mode 24, HTILE), DB_STENCIL_INFO 0x20000181, DB_HTILE_SURFACE 0x40000,
    /// depth and stencil both written, the write bases equal to the read bases.
    fn game() -> Regs {
        let mut r = Regs::new();
        set(&mut r, 0x28040, 0xA000_0183);
        set(&mut r, 0x28044, 0x2000_0181);
        set(&mut r, 0x28ABC, 0x0004_0000);
        set(&mut r, 0x2801C, (127 << 16) | 255);
        for (read, write, hi_read, hi_write, base) in [(0x28048, 0x28050, 0x28068, 0x28070, 0x1102_5900u32), (0x2804C, 0x28054, 0x2806C, 0x28074, 0x1102_7900)] {
            set(&mut r, read, base);
            set(&mut r, write, base);
            set(&mut r, hi_read, 0);
            set(&mut r, hi_write, 0);
        }
        set(&mut r, 0x28014, 0x1103_0000);
        set(&mut r, 0x28800, 1 | 2 | 4 | (1 << 4));
        set(&mut r, 0x2842C, 3 << 4);
        set(&mut r, 0x28430, 0xFF << 16);
        r
    }

    fn bits(r: &mut Regs, a: u32, lo: u32, hi: u32, v: u32) {
        let mask = if hi - lo == 31 { u32::MAX } else { ((1u32 << (hi - lo + 1)) - 1) << lo };
        let w = (ctx(r, a) & !mask) | ((v << lo) & mask);
        set(r, a, w);
    }

    fn facts_of(r: &Regs) -> DsFacts {
        ds_regs(r, ctx(r, 0x28040) & 3 != 0, ctx(r, 0x28044) & 1 != 0).facts()
    }

    /// The draw-level field gates (`draw_fields`) of a draw with no colour slot, under a rasterizer of 2^`log2` samples.
    fn gates(r: &Regs, log2: u32) -> Result<(), &'static str> {
        draw_fields(r, &[None; MAX_COLOR], &facts_of(r), log2)
    }

    /// Z only: no stencil plane. Stencil only: DB_Z_INFO.FORMAT 0.
    fn z_only() -> Regs {
        let mut r = game();
        set(&mut r, 0x28044, 0);
        r
    }

    fn stencil_only() -> Regs {
        let mut r = game();
        let z = ctx(&r, 0x28040) & !3;
        set(&mut r, 0x28040, z);
        r
    }

    #[test]
    fn covdbz_game_words_pass_the_gates() {
        let r = game();
        let f = facts_of(&r);
        assert!(f.z_write && f.s_write);
        assert_eq!(gates(&r, 0), Ok(()));
        assert!(decode(&r, ColorSelect::of(&r, 0)).is_ok());
    }

    /// Rows COVDBZ-0008, 0019, 0026, 0028 to 0031, 0033 (covdbz2): the reserved fields. Every value passes the gates (a reserved bit has no
    /// effect the engine can model, owner G391), a non zero one is counted in its own census slot, and a draw of the saves' words counts none.
    #[test]
    fn covdbz2_reserved_every_value_passes_and_is_counted() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // (register, lo, hi, census slot): DB_Z_INFO and DB_STENCIL_INFO 15:13; DB_HTILE_SURFACE 0, 2, 3, 9:4, 15:10, 17.
        let fields = [(0x28040u32, 13u32, 15u32, 0usize), (0x28044, 13, 15, 1), (0x28ABC, 0, 0, 2), (0x28ABC, 2, 2, 3), (0x28ABC, 3, 3, 4), (0x28ABC, 4, 9, 5), (0x28ABC, 10, 15, 6), (0x28ABC, 17, 17, 7)];
        let mut cases = 0;
        for (name, base) in [("both", game()), ("z only", z_only()), ("stencil only", stencil_only())] {
            for &(addr, lo, hi, slot) in &fields {
                for v in 0..(1u32 << (hi - lo + 1)) {
                    let mut r = base.clone();
                    bits(&mut r, addr, lo, hi, v);
                    assert_eq!(gates(&r, 0), Ok(()), "{name} {addr:#x} {lo}:{hi} value {v}");
                    let hits = reserved_hits(ctx(&r, 0x28040), ctx(&r, 0x28044), ctx(&r, 0x28ABC));
                    for (i, hit) in hits.into_iter().enumerate() {
                        // The saves' words set no reserved bit but the one under test (a stencil-only base has DB_Z_INFO bits 12:13 clear).
                        assert_eq!(hit, i == slot && v != 0, "{name} {addr:#x} {lo}:{hi} value {v} slot {i}");
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 456, "{cases}");
        // The counter moves for a bound plane that sets one, by that slot only, and the row names the field.
        let before: Vec<u64> = DB_RESERVED_SEEN.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
        let mut r = game();
        bits(&mut r, 0x28ABC, 17, 17, 1);
        assert_eq!(gates(&r, 0), Ok(()));
        let after: Vec<u64> = DB_RESERVED_SEEN.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
        assert!(after[7] > before[7]);
        assert!(db_reserved_seen_row().contains("DB_HTILE_SURFACE[17]:"));
        // The saves' words count nothing; no plane bound: nothing is read, nothing counted.
        assert_eq!(reserved_hits(0xA000_0183, 0x2000_0181, 0x0004_0000), [false; 8]);
        let mut r = Regs::new();
        set(&mut r, 0x28040, 0xE000);
        set(&mut r, 0x28ABC, 0x2FFFD);
        assert_eq!(gates(&r, 0), Ok(()));
        // The named neighbours are not reserved: FULL_CACHE (1), DST_OUTSIDE_ZERO_TO_ONE (16), PIPE_ALIGNED (18) pass and count nothing.
        assert_eq!(reserved_hits(0, 0, (1 << 1) | (1 << 16) | (1 << 18)), [false; 8]);
        // The rows are inert rows of the table again.
        for id in ["ctx-0100", "ctx-0113", "ctx-0776", "ctx-0778", "ctx-0779", "ctx-0780", "ctx-0781", "ctx-0783"] {
            let f = FIELDS.iter().find(|f| f.id == id).unwrap();
            assert!(matches!(f.disp, Disp::Inert(Why::Reserved)), "{id}");
        }
    }

    /// Rows 0003: DB_Z_INFO.NUM_SAMPLES (a log2) is the rasterizer's for a bound depth plane and, as Mesa writes it for every depth or stencil
    /// surface, for a stencil-only one; every pair of the two 2-bit values passes when equal and names TARGET_SAMPLES_DIFFER otherwise.
    #[test]
    fn covdbz_num_samples_every_value_matches_the_rasterizer_or_is_named() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        for (name, base) in [("z only", z_only()), ("both", game()), ("stencil only", stencil_only())] {
            for ns in 0..4u32 {
                for log2 in 0..4u32 {
                    let mut r = base.clone();
                    bits(&mut r, 0x28040, 2, 3, ns);
                    let want = if ns == log2 { Ok(()) } else { Err(super::super::msaa::refusal::TARGET_SAMPLES_DIFFER) };
                    assert_eq!(gates(&r, log2), want, "{name} samples {ns} rasterizer {log2}");
                }
            }
        }
        // No plane bound: the field reads nothing.
        let mut r = Regs::new();
        set(&mut r, 0x28040, 3 << 2);
        assert_eq!(gates(&r, 0), Ok(()));
    }

    /// Rows 0007, 0018 (covdbz2, covdbz3) and FAULT_BEHAVIOR 0005, 0016: the register gate passes every value on either plane (the bind asks the image's
    /// route: `images::target_spec::prt_fault_asked` and the image tests of covdbz3); the word of an unbound plane is not read.
    #[test]
    fn covdbz2_prt_every_fault_value_on_each_plane() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut cases = 0;
        for (addr, base) in [(0x28040u32, game()), (0x28044, game()), (0x28040, z_only()), (0x28044, stencil_only())] {
            for resident in 0..2u32 {
                for fault in 0..4u32 {
                    let mut r = base.clone();
                    bits(&mut r, addr, 12, 12, resident);
                    bits(&mut r, addr, 9, 10, fault);
                    let plane_bound = if addr == 0x28040 { ctx(&r, 0x28040) & 3 != 0 } else { ctx(&r, 0x28044) & 1 != 0 };
                    assert_eq!(gates(&r, 0), Ok(()), "{addr:#x} resident {resident} fault {fault}");
                    // The bind's question: asked of a bound, partially resident plane with fault 1 to 3 only.
                    let asked = super::super::images::prt_fault_asked_for_tests(ctx(&r, 0x28040), ctx(&r, 0x28044));
                    assert_eq!(asked, plane_bound && resident == 1 && fault != 0, "{addr:#x} resident {resident} fault {fault}");
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 32);
        // The word of an unbound plane is not read: stencil bits with no stencil plane, depth bits with FORMAT 0.
        let mut r = z_only();
        set(&mut r, 0x28044, (1 << 12) | (3 << 9));
        assert_eq!(gates(&r, 0), Ok(()));
        let mut r = stencil_only();
        let z = ctx(&r, 0x28040) | (1 << 12) | (3 << 9);
        set(&mut r, 0x28040, z);
        assert_eq!(gates(&r, 0), Ok(()));
        // The rows: PARTIALLY_RESIDENT inert (the one creation makes the image), FAULT_BEHAVIOR applied by the bind's route rule.
        for id in ["ctx-0099", "ctx-0112"] {
            assert!(matches!(FIELDS.iter().find(|f| f.id == id).unwrap().disp, Disp::Inert(Why::PrtGated)), "{id}");
        }
        for id in ["ctx-0097", "ctx-0110"] {
            assert!(matches!(FIELDS.iter().find(|f| f.id == id).unwrap().disp, Disp::Applied(text) if text.contains("images/prtfault.rs")), "{id}");
        }
    }

    /// Rows 0022 to 0025: a write base equal to the read base passes; a differing one refuses for a plane the draw writes and is not read for a
    /// plane it does not write (Z_READ_ONLY, STENCIL_READ_ONLY of DB_DEPTH_VIEW).
    #[test]
    fn covdbz_write_bases_equal_differ_with_and_without_writes() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // (write register, view bit that makes the plane read only)
        for (addr, read_only) in [(0x28050u32, 1u32 << 24), (0x28054, 1 << 25), (0x28070, 1 << 24), (0x28074, 1 << 25)] {
            for v in [0u32, 1, 0x100, 0x55, 0xFF] {
                let mut r = game();
                assert_eq!(gates(&r, 0), Ok(()));
                let was = ctx(&r, addr);
                set(&mut r, addr, v);
                let differs = v != was;
                // The HI words carry bits 7:0 only.
                let differs = if addr >= 0x28070 { (v & 0xFF) != (was & 0xFF) } else { differs };
                let want = if differs { Err(refusal::DEPTH_WRITE_BASE_DIFFERS) } else { Ok(()) };
                assert_eq!(gates(&r, 0), want, "{addr:#x} value {v:#x} written");
                set(&mut r, 0x28008, read_only);
                let f = facts_of(&r);
                assert!(!(if addr == 0x28050 || addr == 0x28070 { f.z_write } else { f.s_write }));
                assert_eq!(gates(&r, 0), Ok(()), "{addr:#x} value {v:#x} read only");
            }
        }
    }

    /// Row 0034 (covdbz2, covdbz3): VRS_HTILE_ENCODING 0, 1, 2 and 3 all pass with the HTILE combiner at PASSTHRU (0). A combiner of 5 to 7 is
    /// `vrs_htile_combiner_reserved` whatever the encoding. A combiner of 1 to 4 passes when no HTILE rate exists (encoding 0) and, with an
    /// encoding of 1 or 2 on a surface with HTILE, passes too since covdbz4 (the rate attachment is built from the HTILE); encoding 3 there is
    /// `vrs_htile_encoding_reserved`. Without HTILE (TILE_SURFACE_ENABLE 0) or without a depth surface there is no HTILE rate: 1 to 4 pass.
    #[test]
    fn covdbz2_vrs_encoding_every_value_with_each_htile_combiner() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut cases = 0;
        for v in 0..4u32 {
            for combiner in 0..8u32 {
                let mut r = game();
                bits(&mut r, 0x28ABC, 19, 20, v);
                bits(&mut r, 0x28848, 6, 8, combiner);
                let want = if combiner > 4 {
                    Err(refusal::VRS_HTILE_COMBINER_RESERVED)
                } else if v == 3 && combiner != 0 {
                    Err(refusal::VRS_HTILE_ENCODING_RESERVED)
                } else {
                    Ok(())
                };
                assert_eq!(gates(&r, 0), want, "encoding {v} combiner {combiner}");
                cases += 1;
                // HTILE off (TILE_SURFACE_ENABLE 0): no HTILE rate, so only the reserved combiner values stop.
                let mut off = r.clone();
                bits(&mut off, 0x28040, 29, 29, 0);
                let want_off = if combiner > 4 { Err(refusal::VRS_HTILE_COMBINER_RESERVED) } else { Ok(()) };
                assert_eq!(gates(&off, 0), want_off, "no HTILE: encoding {v} combiner {combiner}");
                cases += 1;
                // No depth or stencil surface: nothing carries a rate.
                let mut none = r.clone();
                set(&mut none, 0x28040, 0);
                set(&mut none, 0x28044, 0);
                assert_eq!(gates(&none, 0), want_off, "no surface: encoding {v} combiner {combiner}");
                cases += 1;
            }
        }
        assert_eq!(cases, 96);
        let f = FIELDS.iter().find(|f| f.id == "ctx-0785").unwrap();
        assert!(matches!(f.disp, Disp::Inert(Why::VrsGated)));
    }

    /// Rows 0005, 0006, 0010 to 0014, 0016, 0017, 0020, 0021, 0027, 0032: the fields that parameterise the card's own HTILE and compression
    /// (Mesa `ac_set_mutable_ds_surface_fields`): every value of each, set in the game's own words, changes nothing in the decode.
    #[test]
    fn covdbz_htile_and_fault_fields_change_nothing_with_the_games_words() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let base = game();
        let want = decode(&base, ColorSelect::of(&base, 0)).unwrap();
        let fields = [
            // DB_Z_INFO
            (0x28040u32, 9u32, 10u32), (0x28040, 11, 11), (0x28040, 20, 20), (0x28040, 23, 26), (0x28040, 27, 27), (0x28040, 28, 28), (0x28040, 31, 31),
            // DB_STENCIL_INFO
            (0x28044, 9, 10), (0x28044, 11, 11), (0x28044, 20, 20), (0x28044, 27, 27),
            // DB_HTILE_SURFACE FULL_CACHE and DST_OUTSIDE_ZERO_TO_ONE
            (0x28ABC, 1, 1), (0x28ABC, 16, 16),
        ];
        let mut cases = 0;
        for (addr, lo, hi) in fields {
            for v in 0..(1u32 << (hi - lo + 1)) {
                let mut r = base.clone();
                bits(&mut r, addr, lo, hi, v);
                assert_eq!(decode(&r, ColorSelect::of(&r, 0)), Ok(want), "{addr:#x} {lo}:{hi} value {v}");
                cases += 1;
            }
        }
        assert_eq!(cases, 44, "{cases}");
    }
}
