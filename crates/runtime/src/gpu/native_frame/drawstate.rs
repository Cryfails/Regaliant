//! The register-only part of a native draw's pipeline state: what the registers say about the primitive, the
//! rasterizer, the depth bias and the stencil, as values Vulkan expresses, or the name of the one thing it cannot.
//!
//! Each function reads one register family and decides over every value of its fields. A value a cited source does not
//! define, or that Vulkan has no single state for, is a named refusal here; nothing falls to a default. Sources:
//! * AMD's register database (the Mesa `src/amd/registers` gfx10.3 json: field names, bit positions, enum values);
//! * RADV, which writes these registers from Vulkan state (`radv_emit_depth_bias_state`, `radv_emit_raster_state` in
//!   `radv_cmd_buffer.c`): what it writes for a Vulkan value is what that register value means in Vulkan;
//! * the Vulkan specification.
//! The functions are pure: a handful of bit operations per draw, no allocation.

use super::regs::Regs;
use super::targets::ctx;
use crate::gpu::native_pass::direct::part::{BiasUnit, EmitState, StencilWords};
use crate::gpu::native_pass::tables::{self, ReplaceRef};
use ash::vk;

/// Refusal names of this module (stable: the replay's hole files are matched by them).
pub mod refusal {
    /// A stencil operation Vulkan has no operation for (`tables::stencil_op`): the name carries the operation.
    pub const STENCIL_OP: &str = "stencil_op_unsupported";
    /// A face whose test reference and replace reference (DB_STENCILREFMASK TESTVAL and OPVAL) both matter and differ:
    /// Vulkan has one reference per face.
    pub const STENCIL_REFERENCE_DIFFERS: &str = "stencil_reference_differs";
    /// A face whose stencil operations that change the buffer need different write masks (a logic operation changes only the
    /// bits its operand selects, `logic_stencil_op`): Vulkan has one write mask per face.
    pub const STENCIL_LOGIC_MASKS: &str = "stencil_op_write_masks_differ";
    /// Depth bias on one rasterized face and not the other, or with other scale and offset words, in a draw whose result
    /// does depend on the order its two faces' fragments arrive in (`faces_commute` does not hold): Vulkan has one depth bias
    /// state for both faces, and the one-draw-for-each-face form (`faces_differ`) is exact only when the order cannot matter
    /// (the draw is then recorded with the front face's state, and this named hole).
    pub const DEPTH_BIAS_FACES: &str = "depth_bias_faces_differ";
    /// Legacy line/point reader's refusal (pastate.rs). Polygon bias decodes the defined fields only.
    pub const DEPTH_BIAS_FORMAT: &str = "depth_bias_format_reserved_bits";
    /// A depth attachment whose bit count or mantissa this file does not know (every Vulkan depth format is one of the six it lists).
    pub const DEPTH_BIAS_ATTACHMENT: &str = "depth_bias_attachment_format_unknown";
    /// A float depth bias word (DB_IS_FLOAT_FMT 1: r follows the exponent) on a fixed-point depth attachment: Vulkan has no representation of a
    /// floating-point r for a fixed-point attachment (a Vulkan gap).
    pub const DEPTH_BIAS_FLOAT_ON_UNORM: &str = "depth_bias_float_word_on_unorm";
    /// The dual polygon mode with another type for each rasterized face, in a draw whose result depends on the order of its
    /// two faces' fragments (`faces_commute` does not hold): Vulkan has one polygon mode for a draw.
    pub const POLYGON_FACES: &str = "polygon_mode_faces_differ";
    /// A polygon type (PA_SU_SC_MODE_CNTL.POLYMODE_*_PTYPE) the register database does not define.
    pub const POLYGON_PTYPE: &str = "polygon_mode_type_undefined";
    /// A primitive type of the register database Vulkan has no topology for, or one it does not define.
    pub const PRIMITIVE_NONE: &str = "primitive_unsupported:none";
    pub const PRIMITIVE_PATCH: &str = "primitive_unsupported:patch";
    pub const PRIMITIVE_ADJACENCY: &str = "primitive_unsupported:adjacency";
    pub const PRIMITIVE_TRI_WFLAGS: &str = "primitive_unsupported:tri_wflags";
    pub const PRIMITIVE_LINE_LOOP: &str = "primitive_unsupported:line_loop";
    pub const PRIMITIVE_QUAD: &str = "primitive_unsupported:quad";
    pub const PRIMITIVE_POLYGON: &str = "primitive_unsupported:polygon";
    pub const PRIMITIVE_UNDEFINED: &str = "primitive_unsupported:undefined";
    /// PA_CL_VTE_CNTL with a scale or offset enable clear (kept: the name of the old table).
    pub const VIEWPORT_TRANSFORM: &str = "viewport_transform_disabled";
    pub const VIEWPORT_VERTEX_FORMAT: &str = "viewport_vertex_format_unmapped";
    pub const VIEWPORT_SCALE: &str = "viewport_scale_unusable";
    pub const VIEWPORT_DEPTH_RANGE: &str = "viewport_depth_range_outside_unit";
    pub const CLIP_SPACE: &str = "clip_space_minus_one_to_one";
    pub const CLIP_DISABLED: &str = "clip_disabled";
    pub const CLIP_PLANES: &str = "user_clip_plane";
    pub const CLIP_EDGE_FLAG: &str = "boundary_edge_flag";
    pub const CLIP_PLANES_DIFFER: &str = "depth_clip_near_far_differ";
    /// DB_RENDER_OVERRIDE.DISABLE_VIEWPORT_CLAMP (bit 16) set on a draw whose depth can leave the viewport's range (a ZCLIP disable set, or a depth export) and is
    /// tested, with a depth attachment that is not a 32-bit float: no source gives the console's result for a fixed-point depth with no clamp (`viewport_clamp`).
    pub const CLAMP_OFF: &str = "depth_clip_off_clamp_off";
    pub const CLAMP_RANGE: &str = "depth_clamp_range_differs";
    pub const SAMPLE_MASK_PIXELS: &str = "sample_mask_pixels_differ";
    /// Retired (covdbs round): the dither words of DB_ALPHA_TO_MASK no longer refuse (`alpha_to_coverage`: the dither is the card's own conversion of alpha to a
    /// coverage mask, Vulkan fragops "No specific algorithm is specified"). The name stays for the old hole files that carry it.
    pub const ALPHA_TO_MASK_DITHER: &str = "alpha_to_mask_dither_unmodeled";
    pub const LOGIC_OP_SLOTS: &str = "logic_op_slots_differ";
    pub const LOGIC_OP_BLEND: &str = "logic_op_with_blend";
    pub const LOGIC_OP_FLOAT: &str = "logic_op_float_target";
    /// A blend on a colour format whose features do not say it can blend (`blendable`: COLOR_ATTACHMENT_BLEND), read from the device.
    pub const BLEND_FORMAT: &str = "blend_format_not_offered";
    /// A slot with CB_COLORn_ATTRIB.FORCE_DST_ALPHA_1 whose blend or logic operation reads a destination alpha that Vulkan's attachment holds
    /// as a stored value, in a form no Vulkan equation reproduces (`tables::force_dst_alpha_one`; a logic op beside the bit: no source says
    /// whether the colour block's ROP reads the forced alpha).
    pub const FORCE_DST_ALPHA_UNEXPRESSIBLE: &str = "force_dst_alpha_unexpressible";
    /// A blend on a colour target whose CB component order puts alpha in another channel than Vulkan's alpha (covcb2t2r: a permuted plain
    /// format, `ColorTarget::swap`): Vulkan blends the colour equation in channels 0 to 2 and the alpha equation in channel 3, and a factor
    /// that reads the source or destination alpha reads channel 3, so no fixed-function blend reproduces the CB's.
    pub const BLEND_SWAP_ALPHA_MOVED: &str = "blend_target_swap_alpha_moved";
    /// A write mask that enables some but not all of the components one 32 bit word of a packed colour target's element stores
    /// (`format_table::packed_mask_partial`, covcb2t2r2b): the CB writes those fields and keeps the word's others, and a Vulkan colour write
    /// mask selects whole channels, so no native way writes only some fields of a word.
    pub const PACK_MASK_PARTIAL: &str = "target_pack_write_mask_partial";
    /// A blend on a permuted colour target (alpha kept in channel 3) whose factor reads the constant colour: the constant's channels would
    /// have to be permuted too, which the engine does not do (the blend constants are set per draw from the registers).
    pub const BLEND_SWAP_CONSTANT: &str = "blend_target_swap_constant_color";
    /// A blend factor reads the second colour output (SRC1: the game's blend state with a second source, which the hardware takes
    /// from the pixel stage's export 1 for target 0). Vulkan expresses it only as output Index 1 at the Location of attachment 0
    /// (interfaces.adoc, Fragment Output Interface: "Outputs identified with an Index of one are directed to the second input of the
    /// corresponding blending unit") and then limits the whole shader: VUID-vkCmdDraw-maxFragmentDualSrcAttachments-09239, "the
    /// maximum value of Location for any output attachment statically used in the Fragment Execution Model ... must be less than
    /// maxFragmentDualSrcAttachments" (1 on the RTX 4090). The program's stored form declares each exported slot at a Location of its
    /// own, so a draw of this blend is served by the program's dual-source second form (`forms`, `rdna::translate::MRT_SRC1`). This
    /// refusal remains only for a store with no second-form service, or a device whose `maxFragmentDualSrcAttachments` is 0.
    pub const BLEND_DUAL_SOURCE: &str = "blend_dual_source_unsupported";
    /// The second source is read by an attachment after the first (Vulkan's second input is the blend unit of Location 0 only,
    /// VUID-vkCmdDraw-maxFragmentDualSrcAttachments-09239: no Location of the shader may reach `maxFragmentDualSrcAttachments`, 1).
    pub const BLEND_DUAL_NOT_TARGET0: &str = "blend_dual_source_not_target0";
    /// The program does not export both slots the second source needs (slot 0 and 1), or slot 1 cannot be a float.
    pub const BLEND_DUAL_NO_SECOND_EXPORT: &str = "blend_dual_source_no_second_export";
    /// A target after the first is bound, exported and written by the draw: the dual-source form has no output at its Location.
    pub const BLEND_DUAL_OTHER_TARGET_WRITTEN: &str = "blend_dual_source_other_target_written";
    pub const DEPTH_BOUNDS_RANGE: &str = "depth_bounds_outside_unit";
    pub const LINE_WIDTH_ZERO: &str = "line_width_zero";
    /// PA_SC_LINE_CNTL with both DX10_DIAMOND_TEST_ENA (bit 12) and PERPENDICULAR_ENDCAP_ENA (bit 11) set (`line_mode`): the diamond
    /// test names Vulkan's Bresenham mode and the perpendicular end caps its rectangular mode, and no source defines the two together.
    pub const LINE_MODE_COMBINED: &str = "line_state_diamond_with_perpendicular_endcap";
    pub const STREAMOUT: &str = "streamout_unsupported";
    pub const PROVOKING_LAST: &str = "provoking_vertex_last";
    pub const PERSP_CORR_OFF: &str = "perspective_correction_disabled";
    pub const WINDOW_OFFSET: &str = "window_offset_nonzero";
    /// A hole, not a refusal (`scissor_beyond_viewport`): the draw's scissor, clamped to the framebuffer, reaches outside the
    /// viewport rectangle, so the console's guard band may keep geometry there that Vulkan's clip volume removes.
    pub const SCISSOR_BEYOND_VIEWPORT: &str = "scissor_wider_than_viewport";
    /// A census name, not a refusal: the pixel stage exports the alpha channel to the Z target (EXP target 8, EN bit 3). The alpha to coverage reads it only
    /// with DB_SHADER_CONTROL.COVERAGE_TO_MASK_ENABLE (bit 7; Mesa `radv_cmd_buffer.c` and `si_state_shaders.cpp`), and a draw with that bit and alpha to
    /// mask on is refused (`PS_COVERAGE_TO_MASK`), so the dropped export is read by nothing.
    pub const MRTZ_ALPHA_IGNORED: &str = "mrtz_alpha_ignored";
    /// A census name, not a refusal: the pixel stage has an export with no enabled channel (EN=0) to a colour target or MRTZ, which the strict
    /// translation lowers as a no-write export (`rdna::translate::EXPORT_ENABLE_EMPTY_COLOR_NO_WRITE`; RDNA 2 ISA Table 106 gives EN=0 the
    /// meaning "no channel is written" for the NULL export, and the game's own pixel programs emit the form to MRT0).
    pub const EXPORT_NO_WRITE: &str = "export_enable_empty_color_no_write";
    /// The vertex stage's layer output (PA_CL_VS_OUT_CNTL.USE_VTX_RENDER_TARGET_INDX) with attachments that do not all have the same number of
    /// array slices (CB_COLORn_VIEW and DB_DEPTH_VIEW, SLICE_START to SLICE_MAX): Vulkan's rendering has one layer count for every attachment,
    /// and a layer past a smaller attachment's last slice has no state the console's one slice window per attachment maps to (`vs_out_layers`).
    pub const VS_OUT_LAYER_COUNTS: &str = "vs_out_layer_slice_counts_differ";
    /// The vertex stage's layer output with more slices than the device's `maxFramebufferLayers` (Vulkan's limit of the layers of a rendering).
    pub const VS_OUT_DEVICE_LAYERS: &str = "vs_out_device:maxFramebufferLayers";
    /// The vertex stage's viewport index output with a depth clamp whose range is not what Vulkan clamps viewport `n` to: the console clamps to
    /// PA_SC_VPORT_ZMIN_n and ZMAX_n; Vulkan to the viewport's own depth range, or one user range for every viewport (`viewport_clamp_matches`).
    pub const VS_OUT_VIEWPORT_CLAMP: &str = "vs_out_viewport_clamp_range";
    /// A hole, not a refusal: the vertex stage's viewport index output with a viewport slot whose six transform words are all zero (never
    /// programmed; PA_CL_VPORT_*SCALE 0 is no Vulkan viewport). The slot gets viewport 0's values and an empty scissor, so a primitive that
    /// selects it is drawn nowhere here; the console collapses it onto the offset point.
    pub const VS_OUT_VIEWPORT_SLOT: &str = "vs_out_viewport_slot_unprogrammed";
    /// The edge flag (USE_VTX_EDGE_FLAG) with a polygon mode other than fill: the edge flag marks which edges the line and point modes draw.
    /// Vulkan has no edge flag: "VK_POLYGON_MODE_LINE specifies that polygon edges are drawn as line segments" and "VK_POLYGON_MODE_POINT
    /// specifies that polygon vertices are drawn as points" (primsrast.adoc, Polygon Mode), every edge and every vertex, so a flag that is
    /// clear on some vertex has no Vulkan state (no shader can skip an edge of a primitive the rasterizer made); named, not drawn.
    pub const VS_OUT_EDGE_FLAG: &str = "vs_out_edge_flag_non_fill";
    /// The vertex stage's kill flag output (PA_CL_VS_OUT_CNTL.USE_VTX_KILL_FLAG, bit 20): a named refusal, counted (covpa2v3): 0 of the game's 1275 distinct vertex programs
    /// set it (the whole-game census of the programs' own PA_CL_VS_OUT_CNTL words), and 0 draws of the saved frames; and no local source (AMD's register database, the RDNA 2
    /// ISA text, PAL, the Mesa radeonsi and RADV export code) says which channel of which position export carries the flag (Mesa never writes it), so the PC way (a
    /// `CullDistance` from the flag) has no channel to read.
    pub const VS_OUT_KILL: &str = "vs_out_unsupported:kill_flag";
    /// The vertex stage's shading rate output (PA_CL_VS_OUT_CNTL.USE_VTX_VRS_RATE, bit 28) is not a refusal: the rate it exports reaches the
    /// draw only through PA_CL_VRS_CNTL.VERTEX_RATE_COMBINER_MODE, which `FIELDS` holds at PASSTHRU (`raster_state:PA_CL_VRS_CNTL.VERTEX_RATE_COMBINER_MODE`
    /// for any other value), so with the bit set the export changes nothing (test `pastate_tests::covpa_vrs_rate_is_kept_under_passthru`).
    pub const CLIPRECT_RULE: &str = "cliprect_rule_unmodeled";
    /// PA_CL_VS_OUT_CNTL.USE_VTX_LINE_WIDTH (bit 27) on a line draw: the vertex program's own line width. The census of the game's own shader files
    /// (`direct::store::wholeset::pa_census`, test `covpa2r3_census_of_vs_out_line_width`, 6430 bundles read) finds 1275 distinct vertex-stage programs that
    /// hold the register (1273 object stage 2, 2 object stage 6), with the bit set in none: 1274 hold 0 and one holds 0x01240000. The saves' draws set it
    /// in none (`coverage/cmdscan` regvals: PA_CL_VS_OUT_CNTL 0 and 0x01240000 only). No source names the export channel of the width on gfx10.3, and no
    /// program of the game reaches it: the count is zero, so the refusal stays, named; a live boot shows any hit.
    pub const VS_OUT_LINE_WIDTH: &str = "vs_out_unsupported:line_width";
    /// PA_SU_POINT_SIZE with HEIGHT and WIDTH apart: Vulkan's points are square.
    pub const POINT_SIZE_RECT: &str = "point_size_not_square";
    /// PA_SU_POINT_MINMAX with MIN_SIZE above MAX_SIZE: no source defines the clamp of such a pair.
    pub const POINT_SIZE_LIMITS: &str = "point_size_limits_inverted";
    /// A point of size zero after the limits (the hardware's rule for it is in no source; Vulkan clamps it up to pointSizeRange).
    pub const POINT_SIZE_ZERO: &str = "point_size_zero";
    /// DB_SHADER_CONTROL.MASK_EXPORT_ENABLE (bit 8) against the pixel program's own mask export (`mask_export`): the bit is set and the program exports no
    /// mask (what the hardware then reads is no source's), or the program exports one and the bit is clear (whether the hardware drops the export has no
    /// source text either).
    pub const PS_MASK_EXPORT: &str = "ps_sample_mask_export";
    /// DB_SHADER_CONTROL.COVERAGE_TO_MASK_ENABLE (bit 7) with the draw's alpha to mask on: the bit makes alpha to coverage read MRTZ.a (RADV and radeonsi write it
    /// only for that), and Vulkan's alpha to coverage reads the Location 0 output's alpha alone. With alpha to mask off the bit is read by nothing (`shader_control`).
    pub const PS_COVERAGE_TO_MASK: &str = "ps_coverage_to_mask"; 
    /// A guard band factor (PA_CL_GB_*_CLIP_ADJ, *_DISC_ADJ) below 1 or not a finite number (`guard_band`).
    pub const GUARD_BAND: &str = "guard_band_below_viewport";
    /// A raster state field refused without a field of its own (cannot occur while every checked field has an entry).
    pub const RASTER_STATE: &str = "raster_state_unnamed";
}

/// The primitive type (VGT_PRIMITIVE_TYPE.PRIM_TYPE, enum `VGT_DI_PRIM_TYPE`): its Vulkan topology, or `Rect` (the rectangle
/// types 7 and 17, drawn through the rect form: a geometry stage adds the fourth corner), or `LineLoop` (18, the line strip closed by an index
/// rewrite), or the named reason there is none
/// (`tables::primitive_topology`, which holds the enum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prim {
    Topology(vk::PrimitiveTopology),
    Rect,
    /// DI_PT_LINELOOP (18): the line strip over the draw's indices closed by the first one (`draw/indexform.rs`).
    LineLoop,
}

pub fn primitive(prim: u32) -> Result<Prim, &'static str> {
    use refusal as r;
    if matches!(prim, 7 | 17) {
        return Ok(Prim::Rect);
    }
    if prim == 18 {
        return Ok(Prim::LineLoop);
    }
    match tables::primitive_topology(prim) {
        Ok(t) => Ok(Prim::Topology(t)),
        Err(_) => Err(match prim {
            0 => r::PRIMITIVE_NONE,
            9 => r::PRIMITIVE_PATCH,
            10..=13 => r::PRIMITIVE_ADJACENCY,
            16 => r::PRIMITIVE_TRI_WFLAGS,
            19 | 20 => r::PRIMITIVE_QUAD,
            21 => r::PRIMITIVE_POLYGON,
            _ => r::PRIMITIVE_UNDEFINED,
        }),
    }
}

/// `primitive` for a draw of the tessellation set (`vgt::StageSet::Tess`): type 9 `DI_PT_PATCH` is Vulkan's `PATCH_LIST` there (the patch size is
/// `VGT_LS_HS_CONFIG.HS_NUM_INPUT_CP`, which the engine's generated vertex stage turns into one control point per patch: `tess_form`), and every other
/// type is what `primitive` says, so a patch type stays refused (`primitive_unsupported:patch`) in every other stage set and a tessellation
/// draw of any other type is refused by `vgt::tess_gate` first. Cost: one compare.
pub fn primitive_in(tess: bool, prim: u32) -> Result<Prim, &'static str> {
    if tess && prim == 9 {
        return Ok(Prim::Topology(vk::PrimitiveTopology::PATCH_LIST));
    }
    primitive(prim)
}

/// Primitive restart: GE_MULTI_PRIM_IB_RESET_EN.RESET_EN (bit 0) on an indexed draw (a draw that is not indexed has no index to compare).
/// Vulkan's restart applies to the strip and fan topologies, and to the list topologies with `primitiveTopologyListRestart`
/// (VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT: "list type primitives ... can use the primitive restart index value in index
/// buffers"); a device without it refuses the draw by the name `primitive_restart_list_unoffered` (`State::validate`, where the device's
/// capabilities are). The reset index is Vulkan's fixed all-ones value for every topology (`index_state_ok`). Cost: one bit test.
pub fn restart(reset_en: u32, indexed: bool) -> bool {
    reset_en & 1 != 0 && indexed
}

/// What a fetched index must be to restart the primitive, for the register pair `GE_MULTI_PRIM_IB_RESET_EN` / `VGT_MULTI_PRIM_IB_RESET_INDX`
/// (context 0x28A94 and 0x2840C) at an index width of 1, 2 or 4 bytes.
///
/// The compare, in AMD's own words (Mesa `radv_emit_primitive_restart`, the comment above `R_02840C_VGT_MULTI_PRIM_IB_RESET_INDX`, the register
/// definition `VGT_MULTI_PRIM_IB_RESET_EN.MATCH_ALL_BITS` bit 1 of Mesa `gfx103.json`): "GFX6-7: All 32 bits are compared. GFX8: Only index type
/// bits are compared. GFX9+: Default is same as GFX8, MATCH_ALL_BITS=1 selects GFX6-7 behavior". The fetched index is the index type's width wide
/// (zero extended in the all-bits compare). With `MATCH_ALL_BITS` clear the reset word's low `width` bytes are the compare value; set, the
/// whole word is.
///
/// Vulkan has one restart value, all ones of the index type: "the restart index is 0xFFFFFFFF, 0xFFFF or 0xFF" (Vulkan, Fixed-Function Vertex
/// Processing, Primitive Restart, by `indexType`). The compare value is that value (`AllOnes`: Vulkan's own restart), or it is a value no index of
/// the width can have (`Off`: every index is a vertex, which is what Vulkan does with the restart disabled), or it is some other value (`Custom`:
/// the index it names is turned into the all-ones one first: an 8 or 16-bit range is rewritten on the device, `draw/indexform.rs`; a 32-bit range stops
/// by name, `restart_index_custom_32bit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Restart {
    Off,
    AllOnes,
    Custom,
}

/// All ones of an index of `width` bytes (1, 2, anything else 4).
#[inline(always)]
pub const fn index_ones(width: u64) -> u32 {
    match width {
        1 => 0xFF,
        2 => 0xFFFF,
        _ => u32::MAX,
    }
}

/// `Restart` of an index of `width` bytes under the register words. RESET_EN (bit 0) clear: no compare (`Off`). Cost: two ANDs and a compare.
#[inline]
pub fn restart_mode(reset_en: u32, reset_index: u32, width: u64) -> Restart {
    if reset_en & 1 == 0 {
        return Restart::Off;
    }
    let ones = index_ones(width);
    if reset_en & 2 != 0 {
        // MATCH_ALL_BITS: the whole word against the zero extended index.
        if reset_index == ones { Restart::AllOnes } else if reset_index > ones { Restart::Off } else { Restart::Custom }
    } else if reset_index & ones == ones {
        Restart::AllOnes
    } else {
        Restart::Custom
    }
}

/// Whether Vulkan's primitive restart is enabled for the draw: an indexed draw whose compare value is not one no index can match. A `Custom`
/// compare value counts as enabled (the draw is rewritten to the all-ones restart index, or stopped by name for a 32-bit range: `restart_index_ok`).
#[inline]
pub fn restart_enabled(reset_en: u32, reset_index: u32, width: u64, indexed: bool) -> bool {
    indexed && restart_mode(reset_en, reset_index, width) != Restart::Off
}

/// The index width in bytes of a `VGT_INDEX_TYPE` word (bits 1:0: 0 16-bit, 1 32-bit, 2 8-bit; the undefined 3 reads as the 16-bit width, the draw
/// is refused for it before it is issued).
#[inline]
pub const fn index_width_of(index_type: u32) -> u64 {
    match index_type & 3 {
        1 => 4,
        2 => 1,
        _ => 2,
    }
}

// ---------------------------------------------------------------------------------------------
// Stencil
// ---------------------------------------------------------------------------------------------

/// The refusal name of a stencil operation selector Vulkan has no operation for (enum `StencilOp`, Mesa register database).
fn stencil_op_name(sel: u32) -> &'static str {
    match sel {
        10 => "stencil_op_unsupported:and",
        11 => "stencil_op_unsupported:or",
        12 => "stencil_op_unsupported:xor",
        13 => "stencil_op_unsupported:nand",
        14 => "stencil_op_unsupported:nor",
        15 => "stencil_op_unsupported:xnor",
        _ => refusal::STENCIL_OP,
    }
}

/// The one Vulkan reference of a face (`VkStencilOpState::reference`), or `None` when no single value serves: the compare reads
/// `test_val` (TESTVAL) and the REPLACE operations write `op_val` (OPVAL, REPLACE_OP), `test_val` (REPLACE_TEST) or 0xFF (`ones`:
/// ONES and the logic operations that set bits).
///
/// The Vulkan specification (fragops, Stencil Test) compares `reference & compareMask` with `stored & compareMask`, and a
/// REPLACE stores `reference` and then the write mask picks the bits that change (`value & writeMask | stored & !writeMask`). So
/// one reference serves when, on the bits that both masks have, the value the compare reads and the value the replace writes
/// agree; the bits only the compare mask has come from the test value, the bits only the write mask has from the replace
/// value, and the bits neither has are unused. Two replace values must agree on the write mask's bits. Pure: a few bit
/// operations.
fn stencil_reference(test_val: u32, op_val: u32, compare_mask: u32, write_mask: u32, test_reads: bool, uses: &[ReplaceRef], ones: bool) -> Option<u32> {
    let mut replace: Option<u32> = ones.then_some(0xFF);
    for u in uses {
        let v = match u {
            ReplaceRef::None => continue,
            ReplaceRef::Test => test_val,
            ReplaceRef::Op => op_val,
        };
        match replace {
            Some(prev) if (prev ^ v) & write_mask != 0 => return None,
            Some(_) => {}
            None => replace = Some(v),
        }
    }
    let mut reference = replace.unwrap_or(test_val) & 0xFF;
    if test_reads {
        reference = reference & !compare_mask | test_val & compare_mask;
        if replace.is_some_and(|r| (r ^ reference) & write_mask != 0) {
            return None;
        }
    }
    Some(reference)
}

/// A bitwise logic stencil operation (`StencilOp` selectors 10..15: AND, OR, XOR, NAND, NOR, XNOR) as the Vulkan operation and
/// write mask that leave the same buffer: `(operation, the write mask it needs, whether it writes the reference 0xFF)`, or `None`
/// for a NAND or NOR whose operand has some bits of the write mask set and some clear (the bits then need two different
/// operations).
///
/// Meaning (AMD's `AMD_stencil_operation_extended` OpenGL extension, which exposes these operations of the hardware: each takes
/// the operation source value, the register's STENCILOPVAL, whose initial value 1 is what `radeonsi` writes, `si_state.c`; not
/// the test reference, and the write mask applies to the result): the new stencil value is `old OP v`. Under the write mask `w`,
/// a bit changes only when `w` has it, so for the bits of `w`:
/// * AND: a bit changes (to 0) where `v` is 0, the rest keep: ZERO with the write mask `w & !v`;
/// * OR: a bit changes (to 1) where `v` is 1: REPLACE of 0xFF with `w & v`;
/// * XOR: a bit flips where `v` is 1: INVERT with `w & v`; XNOR flips where `v` is 0: INVERT with `w & !v`;
/// * NAND (`!(old & v)`): where `v` is 1 the bit flips, where `v` is 0 it becomes 1; one operation when `v` is all set or all
///   clear on the write mask: INVERT with `w`, or REPLACE of 0xFF with `w`;
/// * NOR (`!(old | v)`): where `v` is 1 the bit becomes 0, where `v` is 0 it flips: ZERO with `w` or INVERT with `w`.
/// Vulkan's write mask (fragops, Stencil Test) restricts which bits of the stored value change; INVERT, ZERO and REPLACE are
/// bitwise. Pure: a few bit operations.
fn logic_stencil_op(sel: u32, w: u32, v: u32) -> Option<(vk::StencilOp, u32, bool)> {
    use vk::StencilOp as S;
    let v = v & 0xFF;
    let w = w & 0xFF;
    let vw = v & w;
    Some(match sel {
        10 => (S::ZERO, w & !v & 0xFF, false),
        11 => (S::REPLACE, vw, true),
        12 => (S::INVERT, vw, false),
        13 if vw == w => (S::INVERT, w, false),
        13 if vw == 0 => (S::REPLACE, w, true),
        14 if vw == w => (S::ZERO, w, false),
        14 if vw == 0 => (S::INVERT, w, false),
        15 => (S::INVERT, w & !v & 0xFF, false),
        _ => return None,
    })
}

/// One face of the stencil state from DB_STENCIL_CONTROL's operation nibbles (`ops`: STENCILFAIL, STENCILZPASS,
/// STENCILZFAIL), the face's compare function (DB_DEPTH_CONTROL STENCILFUNC, enum `CompareFrag`) and DB_STENCILREFMASK
/// (TESTVAL 0..7, MASK 8..15, WRITEMASK 16..23, OPVAL 24..31).
///
/// An operation runs only when its event can happen: STENCILFAIL when the compare can fail (not ALWAYS), STENCILZPASS when it
/// can pass (not NEVER), STENCILZFAIL when it can pass and the depth test can fail (`depth_can_fail`). An operation that
/// cannot run is mapped when Vulkan has an operation for its selector (so the state carries what the register says), and is
/// KEEP when it has none, and neither makes a refusal or uses a reference; one that can run goes through `tables::stencil_op`
/// and is refused by name when Vulkan has none (the logic operations; ONES is REPLACE of 0xFF). The one Vulkan reference is the test value when the compare reads
/// it and the replace value of every REPLACE_OP: they must agree (`tables::stencil_reference`).
fn face(ops: u32, func: u32, refmask: u32, depth_can_fail: bool) -> Result<StencilWords, &'static str> {
    let cmp = tables::compare_op(func & 7).map_err(|_| refusal::STENCIL_OP)?;
    let can_fail = func & 7 != 7;
    let can_pass = func & 7 != 0;
    let reach = [can_fail, can_pass, can_pass && depth_can_fail];
    let mut mapped = [vk::StencilOp::KEEP; 3];
    let mut uses: [ReplaceRef; 3] = [ReplaceRef::None; 3];
    let mut ones = false;
    let write_mask = (refmask >> 16) & 0xFF;
    // The write mask each operation that changes the buffer needs (Vulkan has one write mask for the face): the face's own for
    // an ordinary operation, the bits a logic operation changes (`logic_stencil_op`) for that one.
    let mut need: [Option<u32>; 3] = [None; 3];
    for k in 0..3 {
        let sel = (ops >> (4 * k)) & 0xF;
        if !reach[k] {
            if let Ok(m) = tables::stencil_op(sel) {
                mapped[k] = m.op;
            }
            continue;
        }
        // ONES (selector 2, enum `StencilOp` of the register database, `STENCIL_ONES`) sets every bit of the stencil value: the
        // write mask picks the bits that change, so it is Vulkan's REPLACE of the reference 0xFF (the reference value is
        // masked by the write mask like any other, Vulkan fragops, Stencil Test).
        if sel == 2 {
            mapped[k] = vk::StencilOp::REPLACE;
            ones = true;
            need[k] = Some(write_mask);
            continue;
        }
        if (10..=15).contains(&sel) {
            let (op, mask, sets) = logic_stencil_op(sel, write_mask, refmask >> 24).ok_or_else(|| stencil_op_name(sel))?;
            mapped[k] = op;
            if mask == 0 {
                // No bit of the write mask changes: the operation leaves the buffer as it is.
                mapped[k] = vk::StencilOp::KEEP;
            } else {
                need[k] = Some(mask);
                ones |= sets;
            }
            continue;
        }
        let m = tables::stencil_op(sel).map_err(|_| stencil_op_name(sel))?;
        mapped[k] = m.op;
        uses[k] = m.reference;
        if m.op != vk::StencilOp::KEEP {
            need[k] = Some(write_mask);
        }
    }
    let mut masks = need.iter().flatten().copied();
    let write_mask = match masks.next() {
        Some(first) if masks.all(|m| m == first) => first,
        Some(_) => return Err(refusal::STENCIL_LOGIC_MASKS),
        None => write_mask,
    };
    let compare_mask = (refmask >> 8) & 0xFF;
    // (A compare that reads the reference: neither ALWAYS nor NEVER.)
    let test_reads = !matches!(func & 7, 0 | 7);
    let reference = stencil_reference(refmask & 0xFF, refmask >> 24, compare_mask, write_mask, test_reads, &uses, ones).ok_or(refusal::STENCIL_REFERENCE_DIFFERS)?;
    Ok(StencilWords {
        ops: (mapped[0], mapped[1], mapped[2], cmp),
        compare_mask,
        write_mask,
        reference: u32::from(reference),
    })
}

/// Both stencil faces of a draw that tests stencil (`s_test`: the stencil aspect is bound and DB_DEPTH_CONTROL.STENCIL_ENABLE
/// is set). The back face is the front face unless DB_DEPTH_CONTROL.BACKFACE_ENABLE (bit 7) is set: then it has its own
/// compare function (STENCILFUNC_BF, bits 20..22), operations (DB_STENCIL_CONTROL bits 12..23) and DB_STENCILREFMASK_BF. A
/// draw that does not test stencil has no stencil state to read: the default words.
pub fn stencil(dctl: u32, sctl: u32, refm: u32, refm_bf: u32, s_test: bool, z_test: bool) -> Result<[StencilWords; 2], &'static str> {
    admit_stencil(&mut rdna::seal::Evaluation::off(), dctl, sctl, refm, refm_bf, s_test, z_test)
}

#[inline]
pub(super) fn admit_stencil<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, dctl: u32, sctl: u32, refm: u32, refm_bf: u32, s_test: bool, z_test: bool,
) -> Result<[StencilWords; 2], &'static str> {
    let result = stencil_predicate(evaluation, dctl, sctl, refm, refm_bf, s_test, z_test);
    rdna::consume_decision!(P, evaluation, "draw.state.stencil.consume", result)
}

#[inline]
fn stencil_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, dctl: u32, sctl: u32, refm: u32, refm_bf: u32, s_test: bool, z_test: bool,
) -> Result<[StencilWords; 2], &'static str> {
    if !s_test {
        return rdna::decide!(P, evaluation, "draw.state.stencil.disabled", Ok([StencilWords::default(); 2]));
    }
    // The depth test can reject a fragment when it is on and not ALWAYS (ZFUNC bits 4..6), or the depth bounds test is on
    // (bit 3).
    let depth_can_fail = (z_test && (dctl >> 4) & 7 != 7) || dctl & (1 << 3) != 0;
    let front = match face(sctl & 0xFFF, dctl >> 8, refm, depth_can_fail) {
        Ok(state) => state,
        Err(name) => return rdna::decide!(P, evaluation, "draw.state.stencil.front_refused", Err(name)),
    };
    let back = if dctl & (1 << 7) != 0 {
        match face((sctl >> 12) & 0xFFF, dctl >> 20, refm_bf, depth_can_fail) {
            Ok(state) => state,
            Err(name) => return rdna::decide!(P, evaluation, "draw.state.stencil.back_refused", Err(name)),
        }
    } else {
        front
    };
    rdna::decide!(P, evaluation, "draw.state.stencil.admitted", Ok([front, back]))
}

// ---------------------------------------------------------------------------------------------
// Rasterizer faces: culling decides which faces a state has to be right for
// ---------------------------------------------------------------------------------------------

/// Which faces rasterize: (front, back), from PA_SU_SC_MODE_CNTL CULL_FRONT (bit 0) and CULL_BACK (bit 1). A rectangle list
/// is not culled (the lane's cull mode for it is none).
fn visible_faces(mode: u32, rect: bool) -> (bool, bool) {
    if rect {
        (true, true)
    } else {
        (mode & 1 == 0, mode & 2 == 0)
    }
}

/// The polygon mode (PA_SU_SC_MODE_CNTL): POLY_MODE (bits 3..4; 0 `X_DISABLE_POLY_MODE`, 1 `X_DUAL_MODE`) off draws triangles
/// as fill. In the dual mode each face has a type (POLYMODE_FRONT_PTYPE bits 5..7, POLYMODE_BACK_PTYPE bits 8..10: 0
/// `X_DRAW_POINTS`, 1 `X_DRAW_LINES`, 2 `X_DRAW_TRIANGLES`), which is Vulkan's POINT, LINE and FILL (RADV writes
/// `POLY_MODE = polygon_mode != X_DRAW_TRIANGLES` and both types from the Vulkan polygon mode, `radv_emit_raster_state`). Vulkan
/// has one polygon mode: the two types must agree for the faces that rasterize. Any other type value is not defined.
pub fn polygon_mode(mode: u32, rect: bool) -> Result<vk::PolygonMode, &'static str> {
    admit_polygon_mode(&mut rdna::seal::Evaluation::off(), mode, rect)
}

#[inline]
pub(super) fn admit_polygon_mode<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32, rect: bool,
) -> Result<vk::PolygonMode, &'static str> {
    let result = polygon_mode_predicate(evaluation, mode, rect);
    rdna::consume_decision!(P, evaluation, "draw.state.polygon.consume", result)
}

#[inline]
fn polygon_mode_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32, rect: bool,
) -> Result<vk::PolygonMode, &'static str> {
    match (mode >> 3) & 3 {
        0 => return rdna::decide!(P, evaluation, "draw.state.polygon.fixed", Ok(vk::PolygonMode::FILL)),
        1 => {}
        _ => return rdna::decide!(P, evaluation, "draw.state.polygon.unknown_mode", Err("polygon_mode_unsupported")),
    }
    let ty = |t: u32| match t & 7 {
        0 => Ok(vk::PolygonMode::POINT),
        1 => Ok(vk::PolygonMode::LINE),
        2 => Ok(vk::PolygonMode::FILL),
        _ => Err(refusal::POLYGON_PTYPE),
    };
    let front = match ty(mode >> 5) {
        Ok(polygon) => polygon,
        Err(name) => return rdna::decide!(P, evaluation, "draw.state.polygon.front_type", Err(name)),
    };
    let back = match ty(mode >> 8) {
        Ok(polygon) => polygon,
        Err(name) => return rdna::decide!(P, evaluation, "draw.state.polygon.back_type", Err(name)),
    };
    match visible_faces(mode, rect) {
        (true, true) if front != back => rdna::decide!(P, evaluation, "draw.state.polygon.different_faces", Err(refusal::POLYGON_FACES)),
        (true, _) => rdna::decide!(P, evaluation, "draw.state.polygon.front", Ok(front)),
        (false, true) => rdna::decide!(P, evaluation, "draw.state.polygon.back", Ok(back)),
        (false, false) => rdna::decide!(P, evaluation, "draw.state.polygon.culled", Ok(vk::PolygonMode::FILL)),
    }
}

// ---------------------------------------------------------------------------------------------
// Depth bias
// ---------------------------------------------------------------------------------------------

/// The depth attachment's number format as Vulkan's depth bias sees it (Vulkan, Formats: a fixed-point depth of n bits, or `D32_SFLOAT`'s
/// 23-bit mantissa).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthUnit {
    Unorm(u8),
    Float,
}

pub fn depth_unit(format: vk::Format) -> Option<DepthUnit> {
    match format {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => Some(DepthUnit::Unorm(16)),
        vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D24_UNORM_S8_UINT => Some(DepthUnit::Unorm(24)),
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => Some(DepthUnit::Float),
        _ => None,
    }
}

/// Constant part of depth bias for a prepared raster path. The source depth
/// exponent is from the primitive before bias, independent of the target's
/// storage format. The prepared path still adds the slope term, applies the
/// signed clamp and performs the original depth test and representation.
pub fn prepared_depth_bias_constant(
    fmt_cntl: u32, offset: f32, primitive_depth_exponent: Option<i16>,
) -> Result<f32, &'static str> {
    let (neg, float) = depth_bias_fields(fmt_cntl);
    let mut exponent = i32::from(neg);
    if float && offset != 0.0 {
        let source = primitive_depth_exponent
            .filter(|e| (-149..=127).contains(e))
            .ok_or("depth_bias_primitive_exponent_unproven")?;
        exponent += i32::from(source);
    }
    let result = f64::from(offset) * 2f64.powi(exponent);
    let word = result as f32;
    if !word.is_finite() || f64::from(word) != result {
        return Err("depth_bias_unit_out_of_range");
    }
    Ok(word)
}

/// The unit of the depth bias the word PA_SU_POLY_OFFSET_DB_FMT_CNTL gives, against Vulkan's own for the attachment.
///
/// The word (register database gfx103: POLY_OFFSET_NEG_NUM_DB_BITS bits 0..7, a signed count, and POLY_OFFSET_DB_IS_FLOAT_FMT bit 8) is the unit r of
/// the offset: for a fixed-point format (DB_IS_FLOAT_FMT 0) the constant r = 2^NEG_NUM_DB_BITS (NEG_NUM_DB_BITS is -n for an n-bit depth), for a float
/// format r follows the exponent e of the primitive's depths, 2^(e + NEG_NUM_DB_BITS) (-23 for the 23-bit mantissa). RADV (`radv_emit_depth_bias_state`,
/// r6c) writes (-16, 0) for D16, (-24, 0) for the unorm form of a D32 float (VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT),
/// (-23, 1) for D32 float, and 0 (r = 1) for VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT ("a factor of constant r equal to 1"): the same reading.
/// * the word of Vulkan's own unit for the attachment (D16: -16 and unorm, D24: -24 and unorm, D32 float: -23 and float): `BiasUnit::Format`,
///   the offset is the constant factor as it is (what the saves write);
/// * any other unorm word: the constant r = 2^NEG_NUM_DB_BITS: `BiasUnit::Constant` (`State::validate` and the recorder make it exactly with the
///   FLOAT representation, constant factor = offset * r, where the device offers VK_EXT_depth_bias_control; else rescale the factor by
///   2^(NEG_NUM_DB_BITS + n) on an n-bit unorm attachment, whose Vulkan r is 2^-n; and refuse `depth_bias_unorm_word_on_float` on a float
///   attachment, where Vulkan's r is not constant);
/// * a float word on a float attachment: Vulkan's own rule, rescaled by 2^(NEG_NUM_DB_BITS + 23) when NEG_NUM_DB_BITS is not -23: `BiasUnit::Mantissa`;
/// * a float word on a fixed-point attachment: `depth_bias_float_word_on_unorm` (a Vulkan gap);
/// * only bits 0–8 define the unit (the GFX10.3 masks and the refusal trace).
pub fn depth_bias_unit(fmt_cntl: u32, format: vk::Format) -> Result<BiasUnit, &'static str> {
    let (neg, float) = depth_bias_fields(fmt_cntl);
    let unit = depth_unit(format).ok_or(refusal::DEPTH_BIAS_ATTACHMENT)?;
    match (float, unit) {
        (false, DepthUnit::Unorm(n)) if i16::from(neg) == -i16::from(n) => Ok(BiasUnit::Format),
        (false, DepthUnit::Unorm(n)) => Ok(BiasUnit::Constant { exp: neg, bits: n }),
        (false, DepthUnit::Float) => Ok(BiasUnit::Constant { exp: neg, bits: 0 }),
        (true, DepthUnit::Float) if neg == -23 => Ok(BiasUnit::Format),
        (true, DepthUnit::Float) => Ok(BiasUnit::Mantissa { exp: neg }),
        (true, DepthUnit::Unorm(_)) => Err(refusal::DEPTH_BIAS_FLOAT_ON_UNORM),
    }
}

/// Decode NEG_NUM_DB_BITS and DB_IS_FLOAT_FMT for any native bias form.
pub(crate) fn depth_bias_fields(word: u32) -> (i8, bool) {
    let defined = word & 0x1ff;
    (defined as i8, defined & 0x100 != 0)
}

/// The depth bias state: (enabled, [constant factor, clamp, slope factor] as f32 bits, approximated, the unit of the constant factor).
///
/// PA_SU_SC_MODE_CNTL POLY_OFFSET_FRONT_ENABLE (bit 11) and POLY_OFFSET_BACK_ENABLE (bit 12) are one Vulkan `depthBiasEnable`
/// (RADV writes both from it, `radv_emit_raster_state`), and PA_SU_POLY_OFFSET_{FRONT,BACK}_SCALE and _OFFSET one slope and
/// constant factor (`radv_emit_depth_bias_state` writes the same words to both faces, and the scale as slope * 16). The
/// faces that rasterize (`visible_faces`) are the ones the state must be right for: a culled face has no pixels. When the
/// faces that rasterize disagree on the enable or on the words, Vulkan has no state for both: the front face's is taken (the
/// project's host mapping, which the old core made the same way) and the third value is true, so that the draw is recorded
/// with the named hole `depth_bias_faces_differ` (the exact form is one draw for each face, which changes the order of the
/// pixels). Vulkan's text (fragops, depth bias): the bias is added to a fragment's depth by `depthBiasConstantFactor`,
/// `depthBiasSlopeFactor` and `depthBiasClamp` of the one pipeline state, with no per-face value, so no single pipeline
/// state carries two different face states; the draw is therefore refused-as-approximated only when the faces that rasterize
/// disagree (`visible_faces` keeps a culled face out of that test), and never otherwise. The offset's unit is set by
/// PA_SU_POLY_OFFSET_DB_FMT_CNTL (NEG_NUM_DB_BITS bits 0..7, DB_IS_FLOAT_FMT bit 8): RADV writes -16 (not float) for a D16
/// depth format and -23 (float) for a D32 float one, which is Vulkan's least representable value (`radv_emit_depth_bias_state`);
/// any other word for the bound format is a unit this state does not express and is refused. A draw with no depth
/// attachment has nothing to bias.
pub fn depth_bias(regs: &Regs, mode: u32, rect: bool, depth: Option<vk::Format>) -> Result<(bool, Option<[u32; 3]>, bool, BiasUnit), &'static str> {
    admit_depth_bias(&mut rdna::seal::Evaluation::off(), regs, mode, rect, depth)
}

#[inline]
pub(super) fn admit_depth_bias<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, mode: u32, rect: bool, depth: Option<vk::Format>,
) -> Result<(bool, Option<[u32; 3]>, bool, BiasUnit), &'static str> {
    let result = depth_bias_predicate(evaluation, regs, mode, rect, depth);
    rdna::consume_decision!(P, evaluation, "draw.state.depth_bias.consume", result)
}

#[inline]
fn depth_bias_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, mode: u32, rect: bool, depth: Option<vk::Format>,
) -> Result<(bool, Option<[u32; 3]>, bool, BiasUnit), &'static str> {
    // A draw with no depth attachment has nothing to bias (whatever the faces say).
    let Some(format) = depth else {
        return rdna::decide!(P, evaluation, "draw.state.depth_bias.no_attachment", Ok((false, None, false, BiasUnit::Format)));
    };
    let (front, back) = visible_faces(mode, rect);
    let [clamp, front_scale, front_offset, back_scale, back_offset] = [0x28B7C, 0x28B80, 0x28B84, 0x28B88, 0x28B8C].map(|a| ctx(regs, a));
    // Both signs of zero disable the entire offset for that face. Its unit
    // and clamp are irrelevant when neither term can change the depth.
    let en = |bit: u32, scale: u32, offset: u32| mode & (1 << bit) != 0 && (scale | offset) & 0x7fff_ffff != 0;
    let front_on = en(11, front_scale, front_offset);
    let back_on = en(12, back_scale, back_offset);
    // The face the state is taken from, and whether the other rasterized face has the same state.
    let (enabled, scale, offset, approx) = match (front, back) {
        (false, false) => return rdna::decide!(P, evaluation, "draw.state.depth_bias.culled", Ok((false, None, false, BiasUnit::Format))),
        (true, false) => (front_on, front_scale, front_offset, false),
        (false, true) => (back_on, back_scale, back_offset, false),
        (true, true) => {
            let same = front_on == back_on && (!front_on || (front_scale, front_offset) == (back_scale, back_offset));
            (front_on, front_scale, front_offset, !same)
        }
    };
    if !enabled {
        return rdna::decide!(P, evaluation, "draw.state.depth_bias.disabled", Ok((false, None, approx, BiasUnit::Format)));
    }
    let unit = match depth_bias_unit(ctx(regs, 0x28B78), format) {
        Ok(unit) => unit,
        Err(name) => return rdna::decide!(P, evaluation, "draw.state.depth_bias.unit", Err(name)),
    };
    rdna::decide!(P, evaluation, "draw.state.depth_bias.bias", Ok((true, Some([offset, clamp, (f32::from_bits(scale) / 16.0).to_bits()]), approx, unit)))
}

// ---------------------------------------------------------------------------------------------
// The two faces of one draw as two draws
// ---------------------------------------------------------------------------------------------

/// PA_SU_SC_MODE_CNTL with CULL_BACK set and CULL_FRONT clear: only the front faces rasterize (CULL_FRONT is bit 0, CULL_BACK
/// bit 1, as `visible_faces` reads them).
pub const FRONT_FACES_ONLY: u32 = 2;
/// PA_SU_SC_MODE_CNTL with CULL_FRONT set and CULL_BACK clear: only the back faces rasterize.
pub const BACK_FACES_ONLY: u32 = 1;

/// Whether the draw rasterizes both faces and the two have different per-draw Vulkan state: a depth bias on one and not the
/// other, other scale or offset words (`depth_bias`'s third value), or another polygon type for each face (`polygon_mode`'s
/// `polygon_mode_faces_differ`). Vulkan has one depth bias and one polygon mode for a draw. The exact form is the draw made twice
/// with the same vertices, once for each face: cull mode back with the front face's state, and cull mode front with the back
/// face's (`mode & !3 | FRONT_FACES_ONLY` and `BACK_FACES_ONLY`, which `depth_bias` and `polygon_mode` then read for the one
/// face that rasterizes). The Vulkan specification (rasterization, Basic Polygon Rasterization) makes a primitive's face the sign
/// of its area with the front face state, and culls a face by that: the two draws rasterize exactly the primitives the one
/// draw does, each with its own face's state. The pure function costs a few bit operations a draw.
pub fn faces_differ(regs: &Regs, mode: u32, depth: Option<vk::Format>) -> bool {
    visible_faces(mode, false) == (true, true)
        && (matches!(polygon_mode(mode, false), Err(refusal::POLYGON_FACES)) || depth_bias(regs, mode, false, depth).is_ok_and(|b| b.2))
}

/// Whether the two face draws of a draw (`faces_differ`) leave exactly what the one draw leaves, whichever of the two faces'
/// fragments of a pixel come first: the draw's state cannot make a pixel's final value depend on the order of its fragments.
/// The one draw takes the fragments in primitive order; the two take all front-face ones and then all back-face ones. The final
/// colour, depth and stencil of a pixel are the same, for any order, when:
/// * no colour attachment is written (every written slot has an empty write mask): a colour is the last fragment's, or a blend
///   of them in order;
/// * the depth bounds test is off: it tests the stored depth, which the draw's own earlier fragments change;
/// * the stencil buffer is not changed (the test is off, or every write mask is zero, or every operation of both faces is KEEP):
///   the test is then a function of the fragment and the unchanging stored stencil, the same in any order; or it is changed
///   only by operations that commute (`stencil_ops_commute`) while the depth buffer is not written;
/// * and the depth buffer is not written (nothing is left that the draw writes), or it is written under a compare that is
///   order-free: LESS, LESS_OR_EQUAL, GREATER and GREATER_OR_EQUAL leave the least (or greatest) of the stored value and every
///   fragment value that passes the other tests, whatever the order, and EQUAL and NEVER change nothing. ALWAYS and NOT_EQUAL leave
///   the last (or an order-dependent) value.
///
/// The format of the depth attachment does not matter, fixed point included. The Vulkan specification (fragops, Depth Test: Depth
/// Comparison and Depth Attachment Writes) compares the fragment's depth zf with the stored za and, when the test passes, stores zf
/// in the attachment's format; a fixed-point format stores q(zf), the conversion to the format (round to nearest, in the
/// specification's normalized fixed-point conversion), which is non-decreasing in zf and leaves a value of the format unchanged
/// (q(s) = s, the stored values and the cleared value being values of the format). The fragment's zf is a function of the
/// fragment alone (the depth bias of its face included), the same in both orders. For LESS, with s the stored value before a
/// fragment: when zf < s it passes and stores q(zf) <= q(s) = s, so the new value is min(s, q(zf)); when zf >= s it fails and
/// q(zf) >= q(s) = s, so min(s, q(zf)) is s again. So after any set of fragments the stored value is min(s0, q(zf) of every
/// fragment), whatever the order. LESS_OR_EQUAL is the same with <= (a tie stores q(zf) = s at most), and GREATER and
/// GREATER_OR_EQUAL are the maximum. A float format is the case q = identity. For EQUAL a passing fragment has zf = s and stores
/// q(s) = s.
/// The stages' stores (a shader that writes memory would run twice, or in another order) are the caller's: see
/// `StageIo::is_inert`. Pure: a few comparisons a draw.
pub fn faces_commute(state: &EmitState) -> bool {
    use vk::CompareOp as C;
    let colour_written = state.colors.iter().take(state.color_count.into()).any(|c| !c.write_mask.is_empty());
    if colour_written || state.depth_bounds_test {
        return false;
    }
    let keep = |ops: (vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp)| ops.0 == vk::StencilOp::KEEP && ops.1 == vk::StencilOp::KEEP && ops.2 == vk::StencilOp::KEEP;
    let stencil_changes = state.stencil_test && state.stencil_values().iter().any(|&(ops, _, write_mask, _)| write_mask & 0xFF != 0 && !keep(ops));
    if stencil_changes {
        // The depth buffer must not change either: which fragments pass the depth test, and so run a stencil operation, would
        // depend on the order.
        return !state.depth_write && stencil_ops_commute(state);
    }
    !state.depth_write || matches!(state.depth_compare, C::LESS | C::LESS_OR_EQUAL | C::GREATER | C::GREATER_OR_EQUAL | C::EQUAL | C::NEVER)
}

/// Whether the stencil operations of a draw that changes the stencil buffer (with the depth buffer unchanged) leave the same
/// buffer in any order of the fragments that run them.
///
/// First, whether a fragment runs an operation must not depend on the stored stencil, which the operations change: the compare
/// function of both faces is ALWAYS or NEVER (it reads neither the stored value nor the reference); the depth test then
/// decides alone, and the unchanged depth buffer makes that a function of the fragment. Then the operations that change the
/// buffer (each face's write mask is applied to the bits it changes) must all be of one class whose operations commute with each
/// other in every order and number:
/// * INCREMENT_AND_WRAP and DECREMENT_AND_WRAP with write masks of all eight bits: addition modulo 256;
/// * INVERT: the exclusive or with the write mask, which commutes with itself;
/// * ZERO and REPLACE where every written value is the same (ZERO is 0, REPLACE is the face's reference): each written bit is
///   set to the same value by every operation, whichever runs first.
/// Any other mix (a clamp, which saturates, or an invert with an increment, or two different replace values) has an order that
/// shows. Pure: a few comparisons.
pub fn stencil_ops_commute(state: &EmitState) -> bool {
    use vk::CompareOp as C;
    use vk::StencilOp as S;
    let faces = state.stencil_values();
    if !faces.iter().all(|&(ops, ..)| matches!(ops.3, C::ALWAYS | C::NEVER)) {
        return false;
    }
    // The operations that change the buffer: (operation, write mask, the value a REPLACE writes).
    let changing = faces.iter().filter(|&&(_, _, write_mask, _)| write_mask & 0xFF != 0).flat_map(|&(ops, _, write_mask, reference)| {
        [ops.0, ops.1, ops.2].into_iter().filter(|&op| op != S::KEEP).map(move |op| (op, write_mask & 0xFF, reference & write_mask & 0xFF))
    });
    let ops: Vec<(S, u32, u32)> = changing.collect();
    if ops.iter().all(|&(op, mask, _)| matches!(op, S::INCREMENT_AND_WRAP | S::DECREMENT_AND_WRAP) && mask == 0xFF) {
        return true;
    }
    if ops.iter().all(|&(op, ..)| op == S::INVERT) {
        return true;
    }
    let value = |&(op, _, reference): &(S, u32, u32)| match op {
        S::ZERO => Some(0),
        S::REPLACE => Some(reference),
        _ => None,
    };
    let first = ops.first().and_then(value);
    first.is_some() && ops.iter().all(|o| value(o) == first)
}

// ---------------------------------------------------------------------------------------------
// Viewport, clip volume, depth clamp
// ---------------------------------------------------------------------------------------------

/// The Vulkan viewport 0 from PA_CL_VTE_CNTL and the transform words PA_CL_VPORT_{X,Y,Z}{SCALE,OFFSET} (f32 bits, in the
/// register order XSCALE, XOFFSET, YSCALE, YOFFSET, ZSCALE, ZOFFSET): x, y, width, height, min depth, max depth as f32 bits.
///
/// RADV writes the hardware transform from a Vulkan viewport as scale = extent / 2, offset = origin + extent / 2 for x and y
/// and scale = maxDepth - minDepth, offset = minDepth for z (`radv_emit_viewport`, the non-negative-one-to-one branch), with
/// all six VPORT_*_ENA bits set; the inverse of that is this mapping. A transform with an enable bit clear (the position is
/// then already in window space: no Vulkan viewport does that), a vertex format bit (VTX_XY_FMT bit 8, VTX_Z_FMT bit 9:
/// positions not divided by w) or a zero scale is not a Vulkan viewport. VTX_W0_FMT (bit 10) is the 1/w convention RADV sets
/// and is not read. The depth range: the Vulkan specification gives minDepth and maxDepth the range [0, 1] unless
/// VK_EXT_depth_range_unrestricted is enabled (the device enables it where the card offers it, and `EmitState::validate` names
/// the draw's state when it does not); but a depth attachment of a fixed-point format needs the fragment's depth in [0, 1]: the
/// specification's Depth Clamping and Range Adjustment makes a fragment depth outside it poison there (the floating-point format
/// takes the range as it is). `range_free` says the depth attachment is not fixed-point (a float format, or none): only then is
/// a range outside [0, 1] taken, and then it must be finite.
pub fn viewport(vte: u32, console: [u32; 6], range_free: bool, negative_one: bool) -> Result<[u32; 6], &'static str> {
    admit_viewport(&mut rdna::seal::Evaluation::off(), vte, console, range_free, negative_one)
}

#[inline]
pub(super) fn admit_viewport<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, vte: u32, console: [u32; 6], range_free: bool, negative_one: bool,
) -> Result<[u32; 6], &'static str> {
    let result = viewport_predicate(evaluation, vte, console, range_free, negative_one);
    rdna::consume_decision!(P, evaluation, "draw.state.viewport.consume", result)
}

#[inline]
fn viewport_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, vte: u32, console: [u32; 6], range_free: bool, negative_one: bool,
) -> Result<[u32; 6], &'static str> {
    if vte & 0x3F != 0x3F {
        return rdna::decide!(P, evaluation, "draw.state.viewport.partial_transform", Err(refusal::VIEWPORT_TRANSFORM));
    }
    if vte & 0x300 != 0 {
        return rdna::decide!(P, evaluation, "draw.state.viewport.vertex_format", Err(refusal::VIEWPORT_VERTEX_FORMAT));
    }
    let [xs, xo, ys, yo, zs, zo] = console.map(f32::from_bits);
    if xs == 0.0 || ys == 0.0 || !xs.is_finite() || !ys.is_finite() || !xo.is_finite() || !yo.is_finite() {
        return rdna::decide!(P, evaluation, "draw.state.viewport.scale", Err(refusal::VIEWPORT_SCALE));
    }
    // The viewport transform of a Vulkan viewport (Vulkan, Controlling the Viewport): oz = minDepth and pz = maxDepth - minDepth,
    // or with negativeOneToOne (VK_EXT_depth_clip_control) oz = (maxDepth + minDepth) / 2 and pz = (maxDepth - minDepth) / 2
    // (RADV, `radv_get_viewport_zscale_ztranslate`, writes the same halves).
    let (zmin, zmax) = if negative_one { (zo - zs, zo + zs) } else { (zo, zo + zs) };
    let unit = (0.0..=1.0).contains(&zmin) && (0.0..=1.0).contains(&zmax);
    if !unit && !(range_free && zmin.is_finite() && zmax.is_finite()) {
        return rdna::decide!(P, evaluation, "draw.state.viewport.depth_range", Err(refusal::VIEWPORT_DEPTH_RANGE));
    }
    rdna::decide!(P, evaluation, "draw.state.viewport.mapped", Ok([xo - xs, yo - ys, 2.0 * xs, 2.0 * ys, zmin, zmax].map(f32::to_bits)))
}

/// What PA_CL_CLIP_CNTL, DB_RENDER_OVERRIDE and PA_SC_VPORT_ZMIN/ZMAX say about the clip volume, as Vulkan's three states:
/// (depth clamp, depth clip, rasterizer discard).
///
/// RADV writes `PA_CL_CLIP_CNTL` from Vulkan state as DX_RASTERIZATION_KILL = rasterizerDiscardEnable (bit 22),
/// ZCLIP_NEAR_DISABLE = ZCLIP_FAR_DISABLE = !depthClipEnable (bits 26, 27), DX_CLIP_SPACE_DEF = !depthClipNegativeOneToOne
/// (bit 19) and DX_LINEAR_ATTR_CLIP_ENA = 1 (`radv_emit_clipping`). So:
/// * DX_CLIP_SPACE_DEF clear is the -1..1 clip space: `clip_negative_one` (VK_EXT_depth_clip_control, the viewport depth
///   transform of `viewport`); refused only with a one-sided z clip disable (below);
/// * CLIP_DISABLE (bit 16), a user clip plane (UCP_ENA bits 0..5) and the boundary edge flag (bit 18) have no Vulkan state
///   here: refused;
/// * both Z clip disables clear: the clip volume is clipped in z: depth clip on, no clamp (`depthClampEnable` off);
/// * both set: nothing clips in z, so the depth must be clamped: Vulkan's depthClampEnable clamps to the viewport range, and
///   the hardware clamps to PA_SC_VPORT_ZMIN_0 and ZMAX_0 unless DB_RENDER_OVERRIDE.DISABLE_VIEWPORT_CLAMP (bit 16) is set
///   (RADV writes the ZMIN and ZMAX of the viewport range, `radv_emit_viewport`): the clamp must be on and its range the
///   viewport's (min and max of the two depth values), else the depth outside the range would be undefined in Vulkan;
/// * Vulkan's text (primitive clipping): with depth clip enabled a primitive is clipped to 0 <= zc <= wc, and with depth
///   clamp enabled (and no depthClipEnable state) the clip is off and the fragment depth is clamped to the viewport's range;
///   there is one enable for both z planes, so a near-only disable has no exact state (below);
/// * exactly one set (the game sends the near plane's disable alone): Vulkan has one depthClipEnable for both planes, so no
///   Vulkan state clips one plane and not the other. The mapping is the clamp's (both off, the one the project's host mapping
///   has always had): it draws what the console clips at the other plane unclipped, so [`clip_approximated`] is true for the
///   state and the draw is recorded with that named hole (`depth_clip_near_far_differ`); the exact form needs a clip distance
///   in the translated vertex stage (the translator lane).
pub fn clip_volume(clip: u32, render_override: u32, zmin: u32, zmax: u32, depth: [u32; 2]) -> Result<(bool, bool, bool), &'static str> {
    admit_clip_volume(&mut rdna::seal::Evaluation::off(), clip, render_override, zmin, zmax, depth)
}

#[inline]
pub(super) fn admit_clip_volume<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clip: u32, render_override: u32, zmin: u32, zmax: u32, depth: [u32; 2],
) -> Result<(bool, bool, bool), &'static str> {
    let result = clip_volume_predicate(evaluation, clip, render_override, zmin, zmax, depth);
    rdna::consume_decision!(P, evaluation, "draw.state.clip_volume.consume", result)
}

#[inline]
fn clip_volume_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clip: u32, render_override: u32, zmin: u32, zmax: u32, depth: [u32; 2],
) -> Result<(bool, bool, bool), &'static str> {
    // DX_CLIP_SPACE_DEF clear is the clip volume -w <= z <= w, which VK_EXT_depth_clip_control's `negativeOneToOne` is (RADV writes
    // DX_CLIP_SPACE_DEF = !negativeOneToOne). Its near plane is z = -w, where the vertex stage's clip distance for a one-sided z
    // clip disable (`clip_plane_bits`) is z: that combination is refused; both planes clipped or both unclipped need none.
    if clip & (1 << 19) == 0 && clip_approximated(clip) {
        return rdna::decide!(P, evaluation, "draw.state.clip_volume.clip_space", Err(refusal::CLIP_SPACE));
    }
    if clip & (1 << 16) != 0 {
        return rdna::decide!(P, evaluation, "draw.state.clip_volume.clip_disabled", Err(refusal::CLIP_DISABLED));
    }
    if clip & 0x3F != 0 {
        return rdna::decide!(P, evaluation, "draw.state.clip_volume.user_planes", Err(refusal::CLIP_PLANES));
    }
    if clip & (1 << 18) != 0 {
        return rdna::decide!(P, evaluation, "draw.state.clip_volume.edge_flag", Err(refusal::CLIP_EDGE_FLAG));
    }
    let discard = clip & (1 << 22) != 0;
    if clip & (3 << 26) == 0 {
        return rdna::decide!(P, evaluation, "draw.state.clip_volume.normal_clip", Ok((false, true, discard)));
    }
    // DB_RENDER_OVERRIDE.DISABLE_VIEWPORT_CLAMP (bit 16) is `viewport_clamp::decide`'s: it needs what the draw does with its depth.
    let _ = render_override;
    // The hardware clamps to PA_SC_VPORT_ZMIN_0 and ZMAX_0, which must be an ordered range of numbers; when it is not the
    // viewport's, the draw has its own clamp range (`clamp_range`).
    let _ = depth;
    if !(f32::from_bits(zmin) <= f32::from_bits(zmax)) {
        return rdna::decide!(P, evaluation, "draw.state.clip_volume.reversed_range", Err(refusal::CLAMP_RANGE));
    }
    rdna::decide!(P, evaluation, "draw.state.clip_volume.clamped", Ok((true, false, discard)))
}

/// The depth clamp range of a draw whose clamp is on (a Z clip disable is set, `clip_volume`) when it is not the viewport's range:
/// `Some([min, max])` as f32 bits, Vulkan's VK_EXT_depth_clamp_control `USER_DEFINED_RANGE` with `minDepthClamp` and
/// `maxDepthClamp`. RADV writes the clamp registers from it (`radv_get_viewport_zmin_zmax`: PA_SC_VPORT_ZMIN and ZMAX are the
/// user range's two values for the user-defined mode and the viewport's min and max otherwise), so the hardware's clamp range and
/// Vulkan's are the same two numbers. `None`: the viewport's range (the mode `VIEWPORT_RANGE`, which is Vulkan's default and
/// what `clip_volume` accepted alone before). Pure.
pub fn clamp_range(clip: u32, zmin: u32, zmax: u32, depth: [u32; 2]) -> Option<[u32; 2]> {
    let [a, b] = depth.map(f32::from_bits);
    let (lo, hi) = (a.min(b), a.max(b));
    (clip & (3 << 26) != 0 && (f32::from_bits(zmin), f32::from_bits(zmax)) != (lo, hi)).then_some([zmin, zmax])
}

/// Whether the clip volume is -w <= z <= w (PA_CL_CLIP_CNTL.DX_CLIP_SPACE_DEF, bit 19, clear): Vulkan's `negativeOneToOne`.
pub fn clip_negative_one(clip: u32) -> bool {
    clip & (1 << 19) == 0
}

/// Convert the depth coordinate before ordinary 0..w clipping on a device
/// without negative-one-to-one clip control. Keep the original depth endpoints
/// in the viewport and evaluate other source clip distances before this map.
pub fn clip_z_zero_to_one(z: f32, w: f32, negative_one: bool) -> f32 {
    if negative_one { ((f64::from(z) + f64::from(w)) * 0.5) as f32 } else { z }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViewportDepthPath {
    Native([f32; 2]),
    /// Use a unit host viewport. Reconstruct source window depth before all
    /// original depth tests, bounds checks, exports and storage conversions.
    PreparedWindowDepth([f32; 2]),
}

/// Decide the representation of source window depth. X/Y and the individual
/// transform enables are already handled by `pastate::geometry`. A float
/// attachment (or an attachmentless draw) can use unrestricted depth.
pub fn viewport_depth_path(
    window: [f32; 2], range_free: bool, unrestricted: bool, prepared_depth_exact: bool,
) -> Result<ViewportDepthPath, &'static str> {
    if window.iter().any(|d| !d.is_finite()) {
        return Err(refusal::VIEWPORT_DEPTH_RANGE);
    }
    if window.iter().all(|d| (0.0..=1.0).contains(d)) || (range_free && unrestricted) {
        return Ok(ViewportDepthPath::Native(window));
    }
    if range_free && prepared_depth_exact {
        return Ok(ViewportDepthPath::PreparedWindowDepth(window));
    }
    Err(refusal::VIEWPORT_DEPTH_RANGE)
}

/// Whether the clip volume maps to Vulkan only approximately: exactly one of the two Z clip disables is set (see `clip_volume`).
/// Only for a vertex stage without the clip planes as clip distances (`Spec::clip_planes`): with them, `clip_plane_bits` makes
/// it exact.
pub fn clip_approximated(clip: u32) -> bool {
    (clip >> 26) & 1 != (clip >> 27) & 1
}

/// The planes a vertex stage with `Spec::clip_planes` clips against as clip distances (bit 0 the near plane, bit 1 the far
/// plane), for PA_CL_CLIP_CNTL's ZCLIP_NEAR_DISABLE (bit 26) and ZCLIP_FAR_DISABLE (bit 27), with the state `clip_volume` gives.
///
/// * both clear: Vulkan's own depth clip clips both planes (depth clamp off): no clip distance clips (0);
/// * both set: nothing clips in z and the depth is clamped (depth clamp on, depth clip off): none (0);
/// * the near plane's disable alone: the clamp is on and Vulkan's depth clip is off, so the far plane is the clip distance
///   w - z (bit 1). A primitive is clipped to the half-space where the distance is not negative (Vulkan, clipping.adoc,
///   Primitive Clipping), which is the hardware's clip against the plane, and the depth beyond the near plane is clamped to
///   the viewport's range as the console clamps it (`clip_volume` refuses a clamp that is off or has another range);
/// * the far plane's disable alone: the near plane is the clip distance z (bit 0).
///
/// Exact for every combination: no combination is a named hole.
pub fn clip_plane_bits(clip: u32) -> u32 {
    match ((clip >> 26) & 1 != 0, (clip >> 27) & 1 != 0) {
        (true, false) => 0b10,
        (false, true) => 0b01,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------------------------
// Fixed-function state that is one Vulkan value or a refusal
// ---------------------------------------------------------------------------------------------

/// The sample mask from PA_SC_AA_MASK_X0Y0_X1Y0 (0x28C38) and PA_SC_AA_MASK_X0Y1_X1Y1 (0x28C3C): four 16-bit masks, one for
/// each pixel of a 2x2 quad. RADV writes the one Vulkan mask into all four (`radv_emit_sample_mask`: `mask | mask << 16`,
/// twice), so a state whose four masks differ has no Vulkan mask. The mask returned is the two Vulkan words: the 16 bits
/// (the hardware has at most 16 samples) with the bits above them set, which Vulkan ignores for a sample count of at most 16.
/// `sample_mask` compares all sixteen bits (a draw of 16 samples); `sample_mask_of` only the bits of the draw's sample count.
pub fn sample_mask(w0: u32, w1: u32) -> Result<[u32; 2], &'static str> {
    sample_mask_of(w0, w1, 16)
}

/// `sample_mask` for a draw of `samples` (covpa2r): only the first `samples` bits of each pixel's mask are samples of the draw (Vulkan, fragops, Sample Mask:
/// "bit i of the mask ... sample i"; a bit at or above the count selects no sample, and RADV's one mask written to all four pixels has no pixel to differ in
/// them), so masks that differ only above the count are one mask. The returned words are the first pixel's, as before. Cost: one `and`.
pub fn sample_mask_of(w0: u32, w1: u32, samples: u32) -> Result<[u32; 2], &'static str> {
    admit_sample_mask(&mut rdna::seal::Evaluation::off(), w0, w1, samples)
}

#[inline]
pub(super) fn admit_sample_mask<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, w0: u32, w1: u32, samples: u32,
) -> Result<[u32; 2], &'static str> {
    let result = sample_mask_predicate(evaluation, w0, w1, samples);
    rdna::consume_decision!(P, evaluation, "draw.state.sample_mask.consume", result)
}

#[inline]
fn sample_mask_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, w0: u32, w1: u32, samples: u32,
) -> Result<[u32; 2], &'static str> {
    let m = w0 & 0xFFFF;
    let keep = if samples >= 16 { 0xFFFF } else { (1u32 << samples) - 1 };
    if [w0 >> 16, w1 & 0xFFFF, w1 >> 16].iter().any(|&x| (x ^ m) & keep != 0) {
        return rdna::decide!(P, evaluation, "draw.state.sample_mask.nonuniform", Err(refusal::SAMPLE_MASK_PIXELS));
    }
    rdna::decide!(P, evaluation, "draw.state.sample_mask.uniform", Ok([m | 0xFFFF_0000, !0]))
}

/// Whether the draw's alpha to mask is on (rows R1 and R2 of the covdbs piece): DB_ALPHA_TO_MASK.ALPHA_TO_MASK_ENABLE (bit 0 of 0x28B70) set
/// and DB_SHADER_CONTROL.ALPHA_TO_MASK_DISABLE (bit 11 of 0x2880C) clear. Mesa `gfx103.json` names DB_SHADER_CONTROL bit 11 ALPHA_TO_MASK_DISABLE:
/// the shader turns the draw's alpha to mask off, so the PS5's result for a set bit is no alpha to mask, whatever the enable says. One AND and one
/// compare per draw; the one reader every site that asks "is alpha to mask on" calls (the draw state, the pixel invocation, the order census).
#[inline]
pub fn alpha_to_mask_on(alpha_to_mask: u32, shader_control: u32) -> bool {
    alpha_to_mask & 1 != 0 && shader_control & (1 << 11) == 0
}

/// Alpha to coverage from DB_ALPHA_TO_MASK (0x28B70) and DB_SHADER_CONTROL (0x2880C) (`alpha_to_mask_on`), for every value of the register.
/// The offsets (ALPHA_TO_MASK_OFFSET0 to 3, bits 8..15) and OFFSET_ROUND (bit 16) are the dither of the conversion of alpha to a coverage mask
/// per pixel of a quad (Mesa `gfx103.json` DB_ALPHA_TO_MASK; RADV writes offsets 3, 1, 0, 2 and rounding 1 for its Vulkan state,
/// `radv_emit_alpha_to_coverage_enable`). Vulkan, Fragment Operations (`fragops.txt`, "Multisample Coverage"): "No specific algorithm is
/// specified for converting the alpha value to a temporary coverage mask ... The algorithm may be different at different framebuffer coordinates."
/// The dither is therefore how the card converts alpha to a mask, the card's own fixed-function way, and what the game asks for is the on or off
/// the enable and the shader's disable bit give: every offset and rounding value is handled by the same Vulkan `alphaToCoverageEnable` (owner G251:
/// the PS5's result for what the game asks, the PC's way for how). No shader that copies the AMD dither is built (not native).
/// The result is never a refusal; the type stays a `Result` for the callers that carry it.
pub fn alpha_to_coverage(word: u32, shader_control: u32) -> Result<bool, &'static str> {
    admit_alpha_to_coverage(&mut rdna::seal::Evaluation::off(), word, shader_control)
}

#[inline]
pub(super) fn admit_alpha_to_coverage<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, shader_control: u32,
) -> Result<bool, &'static str> {
    let result = alpha_to_coverage_predicate(evaluation, word, shader_control);
    rdna::consume_decision!(P, evaluation, "draw.state.alpha_to_coverage.consume", result)
}

#[inline]
fn alpha_to_coverage_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, shader_control: u32,
) -> Result<bool, &'static str> {
    // One accepting decision: every register word is a value of the one PC state (alpha to coverage on or off), never a refusal.
    rdna::decide!(P, evaluation, "draw.state.alpha_to_coverage.accepted", Ok(alpha_to_mask_on(word, shader_control)))
}

/// The Vulkan logic op for a ROP3 byte (CB_COLOR_CONTROL bits 16..23, enum `ROP3` of the register database): COPY (0xCC) is
/// no logic op (RADV writes it when the logic op is off, `radv_emit_logic_op`); the other fifteen named values are
/// `si_translate_blend_logic_op`'s inverse (each Vulkan op to its ROP3 of the same name).
/// The enum names 28 bytes (Mesa `gfx103.json` enum ROP3): the sixteen functions of the source and the destination and twelve more (X_0X05,
/// X_0X0A, X_0X0F, X_0X50, X_0X5A, X_0X5F, X_0XA0, X_0XA5, X_0XAF, X_0XF0, X_0XF5, X_0XFA) that are the functions of the pattern (brush) and the
/// destination; none reads the pattern and the source together. The register database has no pattern or brush register in the colour
/// block. Best evidence (owner G391), named: the AMD R6xx 3D register reference for CB_COLOR_CONTROL.ROP3 says the 28 operations combine "either
/// source and dest or brush and dest, with brush provided by the shader in place of source" (recalled wording, not a local copy; the lead
/// confirms), so the pattern operand is the pixel stage's colour, the same operand as the source: P := S. With the Windows operand bytes
/// (P = 0xF0, S = 0xCC, D = 0xAA) the byte b, as a table over (P, S, D) at bit P*4 + S*2 + D, becomes the two-operand table c with
/// c(S, D) = b(S, S, D), which is one of the sixteen named functions (0x05 is NOR, 0x0A AND_INVERTED, 0x0F COPY_INVERTED, 0x50 AND_REVERSE, 0x5A XOR,
/// 0x5F NAND, 0xA0 AND, 0xA5 EQUIVALENT, 0xAF OR_INVERTED, 0xF0 COPY, 0xF5 OR_REVERSE, 0xFA OR). Vulkan applies the logic op with the
/// fragment output as source (Vulkan, Framebuffer, Logical operations): exact.
/// covcb2b2: the same reduction holds for every one of the 256 bytes, not the 28 the enum names. The field is the eight-bit ROP3 of the
/// Windows raster-operation codes (the 28 names are those codes: ROP3_COPY 0xCC is SRCCOPY, X_0XF0 is PATCOPY, ROP3_NOR 0x11 is NOTSRCERASE,
/// ROP3_XOR 0x66 is SRCINVERT, ROP3_INVERT 0x55 is DSTINVERT ...), so every byte is a truth table of (P, S, D) and, with the pattern the
/// source (no pattern register exists on gfx10.3), a function of (S, D): one of the sixteen two-operand functions, hence one of the sixteen
/// Vulkan logic operations (the Vulkan logical operation table is exactly those sixteen). A byte the enum does not name is the same table
/// read the same way (best evidence, named: the Windows ROP3 truth-table meaning of the byte, which the enum's 28 names follow without
/// exception; no source gives the hardware a different reading of an unnamed byte, and the saves never write one). No byte is refused.
/// Cost: one table lookup per draw state of a written slot.
pub fn logic_op(rop3: u32) -> Result<Option<vk::LogicOp>, &'static str> {
    admit_logic_op(&mut rdna::seal::Evaluation::off(), rop3)
}

#[inline]
pub(super) fn admit_logic_op<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, rop3: u32,
) -> Result<Option<vk::LogicOp>, &'static str> {
    let result = logic_op_predicate(evaluation, rop3);
    rdna::consume_decision!(P, evaluation, "draw.state.logic_operation.consume", result)
}

/// The catalogue's proof that the logic operation decision passes for every ROP3 byte (covcb2b2: no byte is refused, so the row has no failing
/// branch): the executable check decides every one of the 256 bytes and finds each a pass, a COPY (`draw.state.logic_operation.copy`) or a named
/// Vulkan operation (`draw.state.logic_operation.named`), the two the catalogue's rows give. The field is eight bits wide (CB_COLOR_CONTROL.ROP3,
/// bits 23:16, `gfx103.json`), so the 256 bytes are the whole input.
pub(crate) fn logic_operation_domain_proof() -> crate::seal_audit::DomainProof<'static> {
    use crate::seal_audit::{Direction, DomainProof};
    use rdna::seal::{Evaluation, RowKey};
    const CLASSES: &[(&str, &str)] = &[("native_guard", "rop3")];
    const PREMISE: &str = "draw state descendant with proved register and route inputs";
    fn prove(classes: &[(&str, &str)], premises: &str) -> bool {
        classes == CLASSES && premises == PREMISE
            && (0..256u32).all(|rop3| admit_logic_op(&mut Evaluation::off(), rop3).is_ok())
            && admit_logic_op(&mut Evaluation::off(), 0xCC) == Ok(None)
            && admit_logic_op(&mut Evaluation::off(), 0x88) == Ok(Some(vk::LogicOp::AND))
    }
    DomainProof {
        row: RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::logic_operation",
            check: "draw.state.logic_operation", part: "occurrence", prerequisite: PREMISE },
        direction: Direction::PassesForAll,
        predicate: "draw.state.logic_operation", branch: "draw.state.logic_operation.named",
        source: "AMD Mesa gfx103.json and AGC register provenance", premises: PREMISE, classes: CLASSES,
        exclusion: "the field is eight bits (bits 23:16) and every one of the 256 bytes is a truth table of two operands once the pattern is the source: one of the sixteen Vulkan logic operations",
        test: "seal_fixed_draw_state_fixture", executable: prove, earlier_stop: None, stop_inputs: &[],
    }
}

#[inline]
fn logic_op_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, rop3: u32,
) -> Result<Option<vk::LogicOp>, &'static str> {
    use vk::LogicOp as L;
    // Every byte b is the truth table of f(P, S, D) (Windows operand bytes P = 0xF0, S = 0xCC, D = 0xAA). The colour block has no brush register
    // (`gfx103.json` CB_COLOR_CONTROL has no pattern field), so the pattern is the pixel stage's colour, P := S (see above), and the byte
    // reduces to the two-operand function c(S, D) = b(S, S, D) of source and destination: one of the sixteen Vulkan logic operations, for
    // every byte (the sixteen two-operand bytes are their own reduction: they do not depend on P).
    let c = rop3_pattern_is_source(rop3 & 0xFF);
    // The low nibble of c is the function over (S, D) at bit S*2 + D; its Vulkan name, in nibble order (0xC, the source, is no logic operation).
    const BY_NIBBLE: [Option<vk::LogicOp>; 16] = [
        Some(L::CLEAR), Some(L::NOR), Some(L::AND_INVERTED), Some(L::COPY_INVERTED), Some(L::AND_REVERSE), Some(L::INVERT), Some(L::XOR), Some(L::NAND),
        Some(L::AND), Some(L::EQUIVALENT), Some(L::NO_OP), Some(L::OR_INVERTED), None, Some(L::OR_REVERSE), Some(L::OR), Some(L::SET),
    ];
    match BY_NIBBLE[(c & 0xF) as usize] {
        None => rdna::decide!(P, evaluation, "draw.state.logic_operation.copy", Ok(None)),
        Some(mapped) => rdna::decide!(P, evaluation, "draw.state.logic_operation.named", Ok(Some(mapped))),
    }
}

/// A ROP3 byte b read with the pattern operand equal to the source operand: the byte c with c(P, S, D) = b(S, S, D) for every P (bit index
/// P*4 + S*2 + D, P = 0xF0, S = 0xCC, D = 0xAA), whose two nibbles are equal.
pub(super) const fn rop3_pattern_is_source(b: u32) -> u32 {
    let mut c = 0u32;
    let mut i = 0;
    while i < 8 {
        let (s, d) = ((i >> 1) & 1, i & 1);
        c |= ((b >> (s * 4 + s * 2 + d)) & 1) << i;
        i += 1;
    }
    c
}

/// Whether a colour format takes a logic op in Vulkan: the specification says logic operations are not applied to
/// floating-point or sRGB attachments, so a draw with one on such a target has no Vulkan meaning here.
pub fn takes_logic_op(format: vk::Format) -> bool {
    admit_logic_format(&mut rdna::seal::Evaluation::off(), format)
}

#[inline]
pub(super) fn admit_logic_format<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, format: vk::Format,
) -> bool {
    let result = logic_format_predicate(evaluation, format);
    rdna::consume_decision!(P, evaluation, "draw.state.logic_format.consume", result)
}

#[inline]
fn logic_format_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, format: vk::Format,
) -> bool {
    if super::images::format_table::color(format)
        .is_some_and(|c| !matches!(c.kind, rdna::format::Num::Float | rdna::format::Num::Srgb))
    {
        rdna::decide!(P, evaluation, "draw.state.logic_format.supported", true)
    } else {
        rdna::decide!(P, evaluation, "draw.state.logic_format.unsupported", false)
    }
}

/// Whether the device lets a colour attachment of `format` blend (`COLOR_ATTACHMENT_BLEND` in its optimal tiling features,
/// `offer::Offer::blend_offered`). One driver query per format, kept: a draw's blended slot reads one atomic.
// 0 not asked, 1 offered, 2 not offered; the formats of the core list (raw values below 512).
static BLEND_OFFER: [std::sync::atomic::AtomicU8; 512] = [const { std::sync::atomic::AtomicU8::new(0) }; 512];

pub fn blendable(format: vk::Format) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // (No device yet, as in a unit test that draws nothing: nothing to ask, nothing refused.)
    let Some(c) = crate::gpu::vk::try_ctx() else { return true };
    let ask = || {
        crate::gpu::offer::Offer::blend_offered(unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features)
    };
    match usize::try_from(format.as_raw()).ok().and_then(|i| BLEND_OFFER.get(i)) {
        Some(slot) => match slot.load(Relaxed) {
            1 => true,
            2 => false,
            _ => {
                let offered = ask();
                slot.store(if offered { 1 } else { 2 }, Relaxed);
                offered
            }
        },
        None => ask(),
    }
}

pub(super) fn observed_blend_offer(format: vk::Format) -> Option<bool> {
    let slot = usize::try_from(format.as_raw()).ok().and_then(|i| BLEND_OFFER.get(i))?;
    match slot.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

/// Whether a colour format is an integer one (`UINT` or `SINT`): blending is not defined for it and a resolve of it takes one sample
/// (`msaa::resolve_mode`).
pub fn is_integer(format: vk::Format) -> bool {
    super::images::format_table::is_integer_color(format)
}

/// CB_COLORn_ATTRIB bit 17, FORCE_DST_ALPHA_1.
pub const FORCE_DST_ALPHA_1: u32 = 1 << 17;

/// The blend equation of a slot whose CB_COLORn_ATTRIB is `attrib`: the equation as it is when FORCE_DST_ALPHA_1 is clear, the equation with
/// the destination alpha read as 1 when it is set (`tables::force_dst_alpha_one`), or the refusal by name. `write_mask` is the slot's channel
/// mask (bit 3 is alpha). A compare and, with the bit set, a few compares, once per draw state of a blending slot.
pub fn forced_dst_alpha_equation(
    equation: super::super::native_pass::tables::BlendEquation, format: vk::Format, attrib: u32, write_mask: u8,
) -> Result<super::super::native_pass::tables::BlendEquation, &'static str> {
    if attrib & FORCE_DST_ALPHA_1 == 0 {
        return Ok(equation);
    }
    super::super::native_pass::tables::force_dst_alpha_one(equation, format, write_mask & 8 != 0)
        .map_err(|_| refusal::FORCE_DST_ALPHA_UNEXPRESSIBLE)
}

/// `forced_dst_alpha_equation` with the fold form (`tables::force_dst_alpha_fold`, covcb2b2): the Vulkan equation of the slot and, where the
/// console's result is not an equation alone, the fold of the pixel stage's colour export (`slot` filled in) the draw is served by (`forms`).
/// `constants`: CB_BLEND_RED, GREEN, BLUE, ALPHA. A few compares per blending slot with the bit set; nothing when the bit is clear.
pub fn forced_dst_alpha_plan(
    equation: super::super::native_pass::tables::BlendEquation, format: vk::Format, attrib: u32, write_mask: u8, constants: [u32; 4], slot: usize,
) -> Result<(super::super::native_pass::tables::BlendEquation, Option<rdna::translate::AlphaFold>), &'static str> {
    let mut equation = super::draw::output_conversion::drop_inactive_src1(equation, write_mask);
    if attrib & FORCE_DST_ALPHA_1 == 0 {
        return Ok((equation, None));
    }
    // The fold must not allocate a carry for color channels the draw cannot write.
    if write_mask & 7 == 0 {
        equation.src_color = vk::BlendFactor::ONE;
        equation.dst_color = vk::BlendFactor::ZERO;
        equation.color_op = vk::BlendOp::ADD;
    }
    super::super::native_pass::tables::force_dst_alpha_fold(equation, format, write_mask & 8 != 0, constants)
        .map(|(e, fold)| (e, fold.map(|f| rdna::translate::AlphaFold { slot: slot as u8, ..f })))
        .map_err(|_| refusal::FORCE_DST_ALPHA_UNEXPRESSIBLE)
}

/// A slot that takes the draw's logic operation `op` with FORCE_DST_ALPHA_1 set. A logic operation is bitwise per channel (Vulkan, Framebuffer,
/// Logical operations), so the forced alpha can change only the alpha result, and only when the operation reads the destination. Fine
/// (`Ok`): the bit is clear; the format has no A component (nothing stored to read: `images-component-substitution` gives A_d = 1 already);
/// the slot does not write A (`write_mask` bit 3: an alpha that is not written cannot be seen); or `op` reads no destination (CLEAR, SET, COPY,
/// COPY_INVERTED). covcb2b2: every other case is taken as well, the logic operation Vulkan applies to the stored alpha (the colour result is
/// op(S, D) exactly). Best evidence, named: the drivers set the bit exactly for a format whose alpha is not stored data, PAL
/// (`gfx9ColorTargetView.cpp`: `FORCE_DST_ALPHA_1 = Formats::HasUnusedAlpha(m_swizzledFormat)`) and Mesa (`ac_descriptors.c`: `force_dst_alpha_1 =
/// desc->swizzle[3] == PIPE_SWIZZLE_1 || util_format_is_intensity`), so the alpha channel the bit forces is one nothing reads as data (a read of it is
/// the constant 1 by the descriptor's swizzle), and what a logic operation writes there (op(S, D) here, op(S, 1) on the console, if the ROP reads
/// the forced value at all, which no AMD text says) is never seen through the format. Deviation named: the stored alpha bits of such a target may
/// differ from the console's. No cost.
pub fn forced_dst_alpha_logic(_attrib: u32, _op: vk::LogicOp, _format: vk::Format, _write_mask: u8) -> Result<(), &'static str> {
    Ok(())
}

/// Whether a blend on a colour target with component order `swz` (`ColorTarget::swz`, 0: none) of a format of `channels` channels is one fixed-function blend reproduces.
/// The pixel stage's second form writes the target's channel `j` from the component the order names, and Vulkan blends channel `j` with
/// the equation of channel `j` and the factors of its channel (SRC_COLOR and DST_COLOR, per channel), so the equations hold while alpha
/// stays in channel 3 (the alpha factors and the alpha equation read it there) and no factor reads the constant colour.
pub(crate) fn swap_blend(swz: u32, channels: u8, factors: [vk::BlendFactor; 4]) -> Result<(), &'static str> {
    if swz == 0 {
        return Ok(());
    }
    // A packed target (`cbpack`) is an unsigned integer image: Vulkan defines no blend of it (the draw refuses it as `blend_format` before this).
    if swz >> rdna::translate::cbpack::CODE_SHIFT != 0 {
        return Err(refusal::BLEND_FORMAT);
    }
    if channels != 4 || rdna::translate::mrt_swz_source(swz, 3) != 3 {
        return Err(refusal::BLEND_SWAP_ALPHA_MOVED);
    }
    if factors.into_iter().any(|f| matches!(f, vk::BlendFactor::CONSTANT_COLOR | vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR)) {
        return Err(refusal::BLEND_SWAP_CONSTANT);
    }
    Ok(())
}

/// Select one Vulkan blend constant vector for the active blend equations.
/// Provide the color factors first and the alpha factors second for each slot.
/// An alpha equation always reads the fourth constant. Only the color
/// equations that actually read constant RGB can constrain the permutation.
pub(crate) fn shared_blend_constants(
    constants: [u32; 4], slots: &[(u32, u8, [vk::BlendFactor; 4])],
) -> Result<[u32; 4], &'static str> {
    use vk::BlendFactor as F;
    let constant_rgb = |factor| matches!(factor, F::CONSTANT_COLOR | F::ONE_MINUS_CONSTANT_COLOR);
    let mut required = [None; 3];
    for &(order, channels, factors) in slots {
        // Check that the other requirements of fixed-function blending hold.
        swap_blend(order, channels, factors.map(|factor| if constant_rgb(factor) { F::ONE } else { factor }))?;
        if !factors[..2].iter().copied().any(constant_rgb) {
            continue;
        }
        for (channel, required) in required.iter_mut().enumerate().take(usize::from(channels)) {
            let source = rdna::translate::mrt_swz_source(order, channel);
            let value = *constants.get(source).ok_or(refusal::BLEND_SWAP_CONSTANT)?;
            if required.is_some_and(|old| old != value) {
                return Err(refusal::BLEND_SWAP_CONSTANT);
            }
            *required = Some(value);
        }
    }
    let mut result = constants;
    for (channel, value) in required.into_iter().enumerate() {
        if let Some(bits) = value {
            result[channel] = bits;
        }
    }
    Ok(result)
}

/// Whether a blend factor reads the second fragment output (dual-source blending): the translator exports one colour
/// output for each slot.
pub fn dual_source(f: vk::BlendFactor) -> bool {
    matches!(f, vk::BlendFactor::SRC1_COLOR | vk::BlendFactor::ONE_MINUS_SRC1_COLOR | vk::BlendFactor::SRC1_ALPHA | vk::BlendFactor::ONE_MINUS_SRC1_ALPHA)
}

/// The depth bounds test (DB_DEPTH_CONTROL.DEPTH_BOUNDS_ENABLE, bit 3) and its range (DB_DEPTH_BOUNDS_MIN and MAX, f32 bits):
/// the Vulkan specification keeps both within [0, 1] unless VK_EXT_depth_range_unrestricted is enabled (valid usage of
/// vkCmdSetDepthBounds); the test compares the stored depth with the range for any range, so a range outside [0, 1] is taken
/// here and `EmitState::validate` names the draw's state on a device without the extension. A NaN bound is refused. With the
/// test off the range is not read.
pub fn depth_bounds(dctl: u32, min: u32, max: u32) -> Result<(bool, [u32; 2]), &'static str> {
    admit_depth_bounds(&mut rdna::seal::Evaluation::off(), dctl, min, max)
}

#[inline]
pub(super) fn admit_depth_bounds<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, dctl: u32, min: u32, max: u32,
) -> Result<(bool, [u32; 2]), &'static str> {
    let result = depth_bounds_predicate(evaluation, dctl, min, max);
    rdna::consume_decision!(P, evaluation, "draw.state.depth_bounds.consume", result)
}

#[inline]
fn depth_bounds_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, dctl: u32, min: u32, max: u32,
) -> Result<(bool, [u32; 2]), &'static str> {
    if dctl & (1 << 3) == 0 {
        return rdna::decide!(P, evaluation, "draw.state.depth_bounds.disabled", Ok((false, [0; 2])));
    }
    let ok = |w: u32| !f32::from_bits(w).is_nan();
    if ok(min) && ok(max) {
        rdna::decide!(P, evaluation, "draw.state.depth_bounds.range", Ok((true, [min, max])))
    } else {
        rdna::decide!(P, evaluation, "draw.state.depth_bounds.nan", Err(refusal::DEPTH_BOUNDS_RANGE))
    }
}

/// The Vulkan line rasterization mode of a draw (`VK_EXT_line_rasterization`, `vkCmdSetLineRasterizationModeEXT`) from
/// PA_SC_LINE_CNTL (0x28BDC): DX10_DIAMOND_TEST_ENA (bit 12) and PERPENDICULAR_ENDCAP_ENA (bit 11). Only a draw that rasterizes
/// lines (`lines`: a line topology, or the line polygon mode) has a line mode; any other draw is `DEFAULT`, as RADV's
/// `radv_get_line_mode` (`radv_raster_prim_is_line ? mode : VK_LINE_RASTERIZATION_MODE_DEFAULT`).
///
/// The sources, each read in full:
/// * RADV `radv_emit_raster_state` programs `PA_SC_LINE_CNTL = S_028BDC_PERPENDICULAR_ENDCAP_ENA(mode == RECTANGULAR)` and nothing
///   else ("The DX10 diamond test is unnecessary with Vulkan and it decreases line rasterization performance"): so
///   (diamond 0, end caps 0) is what Vulkan's `DEFAULT` (and `BRESENHAM` with a driver that does not use the test) draws, and
///   (diamond 0, end caps 1) is `RECTANGULAR`.
/// * PAL (`GraphicsPipeline::SetupNonShaderRegisters`, `DX10_DIAMOND_TEST_ENA = dx10DiamondTestDisable ? 0 : 1`; `palPipeline.h`
///   "Disable DX10 diamond test during line rasterization", `perpLineEndCapsEnable` "Forces the use of perpendicular line end caps as
///   opposed to axis-aligned line end caps during line rasterization"): the field set is the Direct3D 10 diamond test.
/// * Direct3D 10 rasterization rules (Microsoft Learn, "Line Rasterization Rules (Aliased, Without Multisampling)"): "a line covers
///   a pixel if the line exits the pixel's diamond test area when traveling along the line from the start towards the end".
/// * The Vulkan specification (primsrast, "Bresenham Line Segment Rasterization"): "Ideally, Vulkan uses a diamond-exit rule to
///   determine those fragments that are produced by rasterizing a line segment", half-open (the final fragment is not drawn), and
///   (VkLineRasterizationMode) `RECTANGULAR` lines have "two of the edges parallel to the specified line segment" and "the other two
///   edges pass through the line endpoints and are perpendicular to the direction of the specified line segment".
///
/// So: (0, 0) is `DEFAULT` (the mode every draw had before this rule: no state set); (diamond 1, end caps 0) is `BRESENHAM`, the
/// diamond-exit rule; (0, end caps 1) is `RECTANGULAR`; both set is refused by name (`LINE_MODE_COMBINED`), no source defines it. The
/// device offers the mode or not (`Capabilities::line_bresenham`, `line_rectangular`): `emit::State::validate` refuses a draw whose
/// mode the device does not offer by name. The other fields of the register (EXPAND_LINE_WIDTH, LAST_PIXEL, EXTRA_DX_DY_PRECISION)
/// are `Kind::Is(0)` rows of `FIELDS`. The mode is dynamic state of the shader objects: it is in no pipeline or store key.
///
/// Cost (CPU, per draw): two bit tests; GPU: none beyond one `vkCmdSetLineRasterizationModeEXT` when the mode changes from the
/// command buffer's last (`emit::State::visit`).
pub fn line_mode(word: u32, lines: bool) -> Result<vk::LineRasterizationModeEXT, &'static str> {
    admit_line_mode(&mut rdna::seal::Evaluation::off(), word, lines)
}

#[inline]
pub(super) fn admit_line_mode<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, lines: bool,
) -> Result<vk::LineRasterizationModeEXT, &'static str> {
    let result = line_mode_predicate(evaluation, word, lines);
    rdna::consume_decision!(P, evaluation, "draw.state.line_mode.consume", result)
}

#[inline]
fn line_mode_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, lines: bool,
) -> Result<vk::LineRasterizationModeEXT, &'static str> {
    use vk::LineRasterizationModeEXT as M;
    if !lines {
        return rdna::decide!(P, evaluation, "draw.state.line_mode.not_lines", Ok(M::DEFAULT));
    }
    match (word & (1 << 12) != 0, word & (1 << 11) != 0) {
        (false, false) => rdna::decide!(P, evaluation, "draw.state.line_mode.default", Ok(M::DEFAULT)),
        (true, false) => rdna::decide!(P, evaluation, "draw.state.line_mode.diamond", Ok(M::BRESENHAM)),
        (false, true) => rdna::decide!(P, evaluation, "draw.state.line_mode.endcaps", Ok(M::RECTANGULAR)),
        (true, true) => rdna::decide!(P, evaluation, "draw.state.line_mode.combined", Err(refusal::LINE_MODE_COMBINED)),
    }
}

/// The line width: PA_SU_LINE_CNTL.WIDTH (bits 0..15) in eighths of a pixel (RADV writes `width * 8`, `radv_emit_line_width`;
/// radeonsi a 12.4 fixed point of half the width, the same number). Only a draw that rasterizes lines has one (line
/// topologies, or the line polygon mode); any other draw leaves Vulkan's 1.0. A width of zero is not one Vulkan takes.
pub fn line_width(word: u32, lines: bool) -> Result<u32, &'static str> {
    admit_line_width(&mut rdna::seal::Evaluation::off(), word, lines)
}

#[inline]
pub(super) fn admit_line_width<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, lines: bool,
) -> Result<u32, &'static str> {
    let result = line_width_predicate(evaluation, word, lines);
    rdna::consume_decision!(P, evaluation, "draw.state.line_width.consume", result)
}

#[inline]
fn line_width_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, lines: bool,
) -> Result<u32, &'static str> {
    if !lines {
        return rdna::decide!(P, evaluation, "draw.state.line_width.not_lines", Ok(1f32.to_bits()));
    }
    match word & 0xFFFF {
        0 => rdna::decide!(P, evaluation, "draw.state.line_width.zero", Err(refusal::LINE_WIDTH_ZERO)),
        w => rdna::decide!(P, evaluation, "draw.state.line_width.width", Ok((w as f32 / 8.0).to_bits())),
    }
}

/// The primitive-assembly state the translated stages and the Vulkan fixed function do not model, each a named refusal when
/// set (the field names are the register database's):
/// * PA_SU_SC_MODE_CNTL PERSP_CORR_DIS (bit 20, no Vulkan state), VTX_WINDOW_OFFSET_ENABLE (bit 16) with a nonzero PA_SC_WINDOW_OFFSET (a
///   window offset moves the vertices and the window scissor);
/// * PA_CL_VS_OUT_CNTL: the kill flag output (bit 20) and the vertex line width for a line (bit 27): the translated stages write
///   neither, so a state that reads them would draw with the wrong value. The shading rate output (bit 28) is not one of them: the
///   rate reaches the draw only through PA_CL_VRS_CNTL's combiner modes, held at PASSTHRU by `FIELDS` (test `pastate_tests::covpa_vrs_rate_is_kept_under_passthru`). The clip and
///   cull distances (bits 0..15), the render target index and viewport index (bits 18, 19) and the edge flag (17) are the
///   translated stages' outputs (`rdna::translate::posexport`, `vs_out_outputs`), and so is the vertex point size (bit 16), the stage's
///   one `PointSize` write (`points`);
/// * VGT_STRMOUT_CONFIG (0x28B94) other than 0: stream output is not enabled on the device;
/// * PA_SC_CLIPRECT_RULE (0x2820C) CLIP_RULE (bits 0..15) other than 0xFFFF: the clip rectangles (0x28210..) then clip, and
///   no Vulkan state does that (0xFFFF passes a pixel whichever rectangles it is in).
pub fn assembly(mode: u32, window_offset: u32, vs_out: u32, strmout: u32, cliprect_rule: u32, lines: bool) -> Result<(), &'static str> {
    admit_assembly(&mut rdna::seal::Evaluation::off(), mode, window_offset, vs_out, strmout, cliprect_rule, lines)
}

pub(super) fn assembly_checks(mode: u32, window_offset: u32, vs_out: u32, strmout: u32, cliprect_rule: u32, lines: bool, refuse: impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<(), &'static str> {
    assembly_predicate(&mut rdna::seal::Evaluation::off(), mode, window_offset, vs_out, strmout, cliprect_rule, lines, refuse)
}

#[inline]
pub(super) fn admit_assembly<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32, window_offset: u32, vs_out: u32, strmout: u32, cliprect_rule: u32, lines: bool,
) -> Result<(), &'static str> {
    let result = assembly_predicate(evaluation, mode, window_offset, vs_out, strmout, cliprect_rule, lines, Err);
    rdna::consume_decision!(P, evaluation, "draw.state.assembly.consume", result)
}

#[inline]
fn assembly_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32, window_offset: u32, vs_out: u32, strmout: u32, cliprect_rule: u32, lines: bool, mut refuse: impl FnMut(&'static str) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    use refusal as r;
    if strmout != 0 && let Err(reason) = refuse(r::STREAMOUT) {
        return rdna::decide!(P, evaluation, "draw.state.assembly.streamout", Err(reason));
    }
    if cliprect_rule & 0xFFFF != 0xFFFF && let Err(reason) = refuse(r::CLIPRECT_RULE) {
        return rdna::decide!(P, evaluation, "draw.state.assembly.cliprect", Err(reason));
    }
    if mode & (1 << 20) != 0 && let Err(reason) = refuse(r::PERSP_CORR_OFF) {
        return rdna::decide!(P, evaluation, "draw.state.assembly.perspective", Err(reason));
    }
    if mode & (1 << 16) != 0 && window_offset != 0 && let Err(reason) = refuse(r::WINDOW_OFFSET) {
        return rdna::decide!(P, evaluation, "draw.state.assembly.window_offset", Err(reason));
    }
    let named = [
        (1 << 20, r::VS_OUT_KILL),
        (if lines { 1 << 27 } else { 0 }, r::VS_OUT_LINE_WIDTH),
    ];
    for (mask, name) in named {
        if vs_out & mask != 0 && let Err(reason) = refuse(name) {
            return rdna::decide!(P, evaluation, "draw.state.assembly.vertex_output", Err(reason));
        }
    }
    rdna::decide!(P, evaluation, "draw.state.assembly.admitted", Ok(()))
}

/// The vertex stage's edge flag output (PA_CL_VS_OUT_CNTL bit 17, USE_VTX_EDGE_FLAG): the edge flag marks the edges the line and point
/// polygon modes draw (the register database's field name; Mesa `ac_nir_export_position` writes it for the hardware's own polygon mode
/// handling). In fill mode no edge is drawn by it, so the flag is inert there and nothing is written; in any other mode Vulkan has no
/// state for it (`refusal::VS_OUT_EDGE_FLAG`, the polygon mode text). `fill`: the polygon mode is fill (`PolygonMode::FILL`). The layer
/// and the viewport index are `vs_out_layers` and `vs_out_viewports`' rules. Cost: one compare per draw.
pub fn vs_out_outputs(vs_out: u32, fill: bool) -> Result<(), &'static str> {
    admit_vs_out_outputs(&mut rdna::seal::Evaluation::off(), vs_out, fill)
}

#[inline]
pub(super) fn admit_vs_out_outputs<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, vs_out: u32, fill: bool,
) -> Result<(), &'static str> {
    let result = vs_out_outputs_predicate(evaluation, vs_out, fill);
    rdna::consume_decision!(P, evaluation, "draw.state.vertex_outputs.consume", result)
}

#[inline]
fn vs_out_outputs_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, vs_out: u32, fill: bool,
) -> Result<(), &'static str> {
    if vs_out & (1 << 17) != 0 && !fill {
        return rdna::decide!(P, evaluation, "draw.state.vertex_outputs.edge_flag", Err(refusal::VS_OUT_EDGE_FLAG));
    }
    rdna::decide!(P, evaluation, "draw.state.vertex_outputs.admissible", Ok(()))
}

/// The layers of the rendering a draw whose vertex stage writes `Layer` needs: `None` for every draw that writes no layer (the rendering is
/// one layer, as it always was, and the stage's primitives go to the view's first slice) and for one whose attachments are each one slice
/// (the only defined layer is 0); `Some(n)` the layer count of the rendering when every attachment views the same `n` slices.
///
/// Vulkan: the Layer built-in selects the layer of "the framebuffer" as an index from each attachment view's first layer (the view
/// is made over SLICE_START to SLICE_MAX, so layer `k` is slice SLICE_START + k, the way AMD's own driver programs a view: PAL
/// `gfx9ColorTargetView.cpp` sets SLICE_START to the view's base array slice and SLICE_MAX to base + count - 1), and the rendering's
/// `layerCount` is the one count every attachment view is made with (the views here are exactly the slice range, so none is shorter) and is
/// at most the device's `maxFramebufferLayers`; "If the Layer value is less than 0
/// or greater than or equal to the number of layers in the framebuffer" the framebuffer values for all layers are poison (interfaces.adoc,
/// Layer), so a layer the game's data names outside the range is the game's own error here and there, and every layer inside is defined.
/// `slices`: the slice count of each attachment (colour slots, then the depth view); `limit`: `maxFramebufferLayers`. Cost: one pass over
/// at most nine counts, only for a draw with the layer output.
pub fn vs_out_layers(vs_out: u32, slices: impl IntoIterator<Item = u32>, limit: u32) -> Result<Option<u32>, &'static str> {
    if !rdna::translate::posexport::Layout::of(vs_out).layer() {
        return Ok(None);
    }
    let mut counts = slices.into_iter();
    let Some(n) = counts.next() else { return Ok(None) };
    if counts.any(|c| c != n) {
        return Err(refusal::VS_OUT_LAYER_COUNTS);
    }
    if n <= 1 {
        return Ok(None);
    }
    if n > limit {
        return Err(refusal::VS_OUT_DEVICE_LAYERS);
    }
    Ok(Some(n))
}

/// Whether the vertex stage writes `ViewportIndex` (PA_CL_VS_OUT_CNTL USE_VTX_VIEWPORT_INDX, bit 19, with the misc vector): the draw then
/// sets all `VIEWPORTS` viewports and scissors (the field is four bits), each from its own PA_CL_VPORT_* words and PA_SC_VPORT_SCISSOR_n.
pub fn vs_out_viewports(vs_out: u32) -> bool {
    rdna::translate::posexport::Layout::of(vs_out).viewport()
}

/// The viewports a draw whose vertex stage writes `ViewportIndex` sets: the index field's sixteen (`posexport::VIEWPORTS`).
pub const VIEWPORTS: usize = rdna::translate::posexport::VIEWPORTS as usize;

/// The transform words of viewport `n` (PA_CL_VPORT_XSCALE_n at 0x2843C + 0x18 n, then XOFFSET, YSCALE, YOFFSET, ZSCALE, ZOFFSET).
pub fn viewport_words(regs: &Regs, n: u32) -> [u32; 6] {
    std::array::from_fn(|k| ctx(regs, 0x2843C + 0x18 * n + 4 * k as u32))
}

/// Whether viewport slot `n` was never programmed: all six transform words zero (the register reset; a scale of zero is no viewport).
pub fn viewport_unprogrammed(console: [u32; 6]) -> bool {
    console == [0; 6]
}

/// Whether the depth clamp of viewport `n` is what Vulkan clamps it to. The console clamps to PA_SC_VPORT_ZMIN_n and ZMAX_n (an ordered
/// range, else refused as for viewport 0) when a Z clip disable is set; Vulkan's depth clamp clamps to the viewport's own `[minDepth, maxDepth]`,
/// or with VK_EXT_depth_clamp_control's user range to that one range for every viewport (`user`, viewport 0's `clamp_range`). No clamp
/// (both Z clip disables clear): always true. `depth`: the viewport's own depth range words (`viewport`'s fifth and sixth). Pure.
pub fn viewport_clamp_matches(clip: u32, zmin: u32, zmax: u32, depth: [u32; 2], user: Option<[u32; 2]>) -> bool {
    admit_viewport_clamp_matches(&mut rdna::seal::Evaluation::off(), clip, zmin, zmax, depth, user)
}

#[inline]
pub(super) fn admit_viewport_clamp_matches<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clip: u32, zmin: u32, zmax: u32, depth: [u32; 2], user: Option<[u32; 2]>,
) -> bool {
    let result = viewport_clamp_matches_predicate(evaluation, clip, zmin, zmax, depth, user);
    rdna::consume_decision!(P, evaluation, "draw.state.viewport_clamp.consume", result)
}

#[inline]
fn viewport_clamp_matches_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, clip: u32, zmin: u32, zmax: u32, depth: [u32; 2], user: Option<[u32; 2]>,
) -> bool {
    if clip & (3 << 26) == 0 {
        return rdna::decide!(P, evaluation, "draw.state.viewport_clamp.clip_enabled", true);
    }
    let (lo, hi) = (f32::from_bits(zmin), f32::from_bits(zmax));
    if !(lo <= hi) {
        return rdna::decide!(P, evaluation, "draw.state.viewport_clamp.unordered", false);
    }
    let [a, b] = depth.map(f32::from_bits);
    let own = (a.min(b), a.max(b));
    let wanted = match user {
        Some(r) => (f32::from_bits(r[0]), f32::from_bits(r[1])),
        None => own,
    };
    if wanted == (lo, hi) {
        rdna::decide!(P, evaluation, "draw.state.viewport_clamp.range_matches", true)
    } else {
        rdna::decide!(P, evaluation, "draw.state.viewport_clamp.range_mismatch", false)
    }
}

/// Whether the provoking vertex of a primitive is its last: PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST (bit 19). RADV writes it from
/// Vulkan's provoking vertex mode (`radv_emit_raster_state`: `PROVOKING_VTX_LAST = provoking_vtx_mode == LAST_VERTEX`), which
/// VK_EXT_provoking_vertex's `provokingVertexLast` is.
pub fn provoking_last(mode: u32) -> bool {
    mode & (1 << 19) != 0
}

/// A point's size, in PA_SU_POINT_SIZE's unit (12.4 fixed point of the half size, so `size / 8` pixels; 8 is one pixel), for the draws that rasterize
/// points: a point list, and the point polygon mode (Vulkan, VK_POLYGON_MODE_POINT: "polygon vertices are drawn as points"; the vertices are
/// rasterized as points with the vertex stage's `PointSize`). Any other draw has the size of one pixel and reads no point register.
///
/// The size the console draws is PA_SU_POINT_SIZE (HEIGHT bits 0..15 and WIDTH bits 16..31, the half size) clamped to PA_SU_POINT_MINMAX (MIN_SIZE bits
/// 0..15, MAX_SIZE bits 16..31, the same unit), or the vertex stage's size when PA_CL_VS_OUT_CNTL.USE_VTX_POINT_SIZE (bit 16) is set. radeonsi writes a
/// size of one pixel as 8 in both fields of the size register and in both limits (`si_state.c`, the point size words: `HEIGHT = WIDTH = size * 8`, the
/// limits `si_pack_float_12p4(size / 2)`), so the unit is that code's. A stage whose layout has bit 16 exports the size itself and writes it to `PointSize`
/// at that export (`rdna::translate::posexport`); any other translated vertex stage writes `PointSize` from the draw's control dword
/// (`rdna::translate::Spec::clip_planes`): one write of the variable by one source, the program's where the bit is set and the registers' otherwise.
/// Vulkan takes the size from the vertex stage's PointSize, clamps it to pointSizeRange, and supports a size other than 1.0 only with largePoints
/// (`State::validate`: `point_size_unoffered`).
/// Every value of the fields: bit 16 set: the size is the program's (`POINT_SIZE_VERTEX`, a value the draw cannot read, so `largePoints`; PA_SU_POINT_SIZE
/// is not read, PA_SU_POINT_MINMAX still clamps it, `State::point_limits`: `point_size_vertex_limits_narrower` where the pair is narrower than the device's
/// pointSizeRange) and MIN_SIZE above MAX_SIZE `point_size_limits_inverted`; bit 16 clear: HEIGHT and WIDTH apart (a rectangle: Vulkan's points are
/// square) `point_size_not_square`; MIN_SIZE above MAX_SIZE `point_size_limits_inverted`; the clamped size zero `point_size_zero` (no source defines a point
/// of no size; Vulkan would clamp it up). Cost: a dozen bit operations per draw that has points, none for any other.
pub fn points(topology: vk::PrimitiveTopology, polygon: vk::PolygonMode, vs_out: u32, size: u32, minmax: u32) -> Result<u16, &'static str> {
    admit_points(&mut rdna::seal::Evaluation::off(), topology, polygon, vs_out, size, minmax)
}

/// The half extents in window pixels for point expansion. Pass the vertex size
/// when the shader exports it. A pre-raster stage expands the point only after
/// applying the source point's clip and cull tests.
pub fn point_half_extent(
    vs_out: u32, size: u32, minmax: u32, vertex_size: Option<f32>,
) -> Result<[f32; 2], &'static str> {
    let (min, max) = ((minmax & 0xFFFF) as f32 / 16.0, (minmax >> 16) as f32 / 16.0);
    if min > max {
        return Err(refusal::POINT_SIZE_LIMITS);
    }
    let extent = if vs_out & (1 << 16) != 0 {
        let half = vertex_size
            .filter(|value| value.is_finite())
            .ok_or("point_size_vertex_unproven")? * 0.5;
        [half; 2]
    } else {
        [(size >> 16) as f32 / 16.0, (size & 0xFFFF) as f32 / 16.0]
    };
    let extent = extent.map(|axis| axis.clamp(min, max));
    if extent.contains(&0.0) {
        return Err(refusal::POINT_SIZE_ZERO);
    }
    Ok(extent)
}

/// Corners in window coordinates, in triangle-strip order. The prepared stage
/// keeps one point's depth, flat inputs and primitive ID and supplies point
/// coordinates from the same corners.
pub fn point_quad(center: [f32; 2], half_extent: [f32; 2]) -> [[f32; 2]; 4] {
    let [x, y] = center;
    let [hx, hy] = half_extent;
    [[x - hx, y - hy], [x + hx, y - hy], [x - hx, y + hy], [x + hx, y + hy]]
}

/// A clipped line segment's perpendicular-cap trapezoid, in triangle-strip
/// order. Widths are full widths in window pixels. This is also candidate
/// geometry for coverage shaders when widened to cover all candidate samples.
/// Diamond-exit, stipple and endpoint ownership still need their prepared
/// coverage rules. This routine only defines the perpendicular-cap geometry.
pub fn rectangular_line_quad(
    start: [f32; 2], end: [f32; 2], widths: [f32; 2],
) -> Result<[[f32; 2]; 4], &'static str> {
    if !widths.iter().all(|&w| w.is_finite() && w > 0.0) {
        return Err("line_expansion_width_unproven");
    }
    let dx = f64::from(end[0]) - f64::from(start[0]);
    let dy = f64::from(end[1]) - f64::from(start[1]);
    let length = dx.hypot(dy);
    if !length.is_finite() || length == 0.0 {
        return Err("line_expansion_segment_unproven");
    }
    let normal = [-dy / length, dx / length];
    let offset = |p: [f32; 2], width: f32| {
        std::array::from_fn(|i| (f64::from(p[i]) + normal[i] * f64::from(width) * 0.5) as f32)
    };
    let corners = [
        offset(start, widths[0]), offset(start, -widths[0]),
        offset(end, widths[1]), offset(end, -widths[1]),
    ];
    if !corners.iter().flatten().all(|v| v.is_finite()) {
        return Err("line_expansion_extent_unproven");
    }
    Ok(corners)
}

/// Test one source-generated stipple step. The prepared coverage path supplies
/// the phase from the source line mode, including clipping and strip resets.
pub fn line_stipple_step(step: u64, stipple: crate::gpu::native_pass::direct::part::LineStipple) -> Result<bool, &'static str> {
    if !(1..=256).contains(&stipple.factor) {
        return Err("line_stipple_factor_undefined");
    }
    let bit = (step / u64::from(stipple.factor)) % 16;
    Ok(stipple.pattern & (1 << bit) != 0)
}

#[cfg(test)]
mod n13r_raster_tests {
    use super::*;

    #[test]
    fn n13r_point_expansion_uses_both_extents_and_vertex_limits() {
        let minmax = (32 << 16) | 8;
        let extent = point_half_extent(0, (48 << 16) | 16, minmax, None).unwrap();
        assert_eq!(extent, [2.0, 1.0]);
        assert_eq!(point_quad([4.0, 6.0], extent), [[2.0, 5.0], [6.0, 5.0], [2.0, 7.0], [6.0, 7.0]]);
        assert_eq!(point_half_extent(1 << 16, 0, minmax, Some(0.25)), Ok([0.5; 2]));
        assert_eq!(point_half_extent(1 << 16, 0, minmax, None), Err("point_size_vertex_unproven"));
        assert_eq!(point_half_extent(0, 0, 0, None), Err(refusal::POINT_SIZE_ZERO));
        assert_eq!(point_half_extent(0, 0, 9, None), Err(refusal::POINT_SIZE_LIMITS));
        let native = points(vk::PrimitiveTopology::POINT_LIST, vk::PolygonMode::FILL, 0, (8 << 16) | 8, minmax);
        assert_eq!(native, Ok(8));
    }

    #[test]
    fn n13r_line_expansion_and_stipple_preserve_caps_and_phase() {
        assert_eq!(rectangular_line_quad([2.0, 3.0], [8.0, 3.0], [2.0, 4.0]),
            Ok([[2.0, 4.0], [2.0, 2.0], [8.0, 5.0], [8.0, 1.0]]));
        assert_eq!(rectangular_line_quad([0.0; 2], [0.0; 2], [2.0; 2]), Err("line_expansion_segment_unproven"));
        use crate::gpu::native_pass::direct::part::LineStipple;
        let stipple = LineStipple { factor: 2, pattern: 0x8001 };
        assert_eq!([0, 1, 2, 29, 30, 31, 32].map(|i| line_stipple_step(i, stipple).unwrap()),
            [true, true, false, false, true, true, true]);
        assert_eq!(line_stipple_step(u64::MAX, LineStipple { factor: 256, pattern: u16::MAX }), Ok(true));
        assert_eq!(line_stipple_step(0, LineStipple { factor: 0, ..stipple }), Err("line_stipple_factor_undefined"));
    }

    #[test]
    fn n13r_viewport_and_bias_keep_the_source_depth_convention() {
        assert_eq!([-4.0, 0.0, 4.0].map(|z| clip_z_zero_to_one(z, 4.0, true)), [0.0, 2.0, 4.0]);
        let tiny = f32::from_bits(1);
        assert_eq!(clip_z_zero_to_one(tiny, tiny, true), tiny);
        assert_eq!(clip_z_zero_to_one(-0.0, 4.0, false).to_bits(), (-0.0f32).to_bits());
        assert_eq!(viewport_depth_path([1.0, 0.0], false, false, false), Ok(ViewportDepthPath::Native([1.0, 0.0])));
        let window = [1.5, -0.5];
        assert_eq!(viewport_depth_path(window, true, false, true), Ok(ViewportDepthPath::PreparedWindowDepth(window)));
        assert_eq!(viewport_depth_path(window, false, true, true), Err(refusal::VIEWPORT_DEPTH_RANGE));

        let exp = u32::from((-23i8) as u8);
        assert_eq!(prepared_depth_bias_constant(exp, 2.0, None), Ok(2f32.powi(-22)));
        assert_eq!(prepared_depth_bias_constant(0x100 | exp, 2.0, Some(-5)), Ok(2f32.powi(-27)));
        assert_eq!(prepared_depth_bias_constant(0x100 | exp, 2.0, None), Err("depth_bias_primitive_exponent_unproven"));
        assert_eq!(prepared_depth_bias_constant(0x100, 1.0, Some(-149)), Ok(f32::from_bits(1)));
        assert_eq!(prepared_depth_bias_constant(0x100 | exp, 1.0, Some(-149)), Err("depth_bias_unit_out_of_range"));
        assert_eq!(prepared_depth_bias_constant(0x100 | exp, -0.0, None).unwrap().to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn n13r_blend_constants_can_follow_a_compatible_component_order() {
        use vk::BlendFactor as F;
        let constants = [1, 2, 3, 4];
        let order = u32::from(rdna::translate::mrt_swz(4, 1).unwrap());
        let src = [F::CONSTANT_COLOR, F::ONE, F::ONE, F::ONE];
        let alpha = [F::DST_COLOR, F::CONSTANT_ALPHA, F::CONSTANT_COLOR, F::ONE];
        assert_eq!(shared_blend_constants(constants, &[(order, 4, src), (0, 4, alpha)]), Ok([3, 2, 1, 4]));
        assert_eq!(shared_blend_constants(constants, &[(order, 4, src), (0, 4, src)]), Err(refusal::BLEND_SWAP_CONSTANT));
        assert_eq!(shared_blend_constants([1, 2, 1, 4], &[(order, 4, src), (0, 4, src)]), Ok([1, 2, 1, 4]));
        assert_eq!(shared_blend_constants(constants, &[(0, 4, src)]), Ok(constants));
        let alpha_moved = u32::from(rdna::translate::mrt_swz(4, 2).unwrap());
        assert_eq!(shared_blend_constants(constants, &[(alpha_moved, 4, src)]), Err(refusal::BLEND_SWAP_ALPHA_MOVED));
    }
}

#[inline]
pub(super) fn admit_points<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, topology: vk::PrimitiveTopology, polygon: vk::PolygonMode, vs_out: u32, size: u32, minmax: u32,
) -> Result<u16, &'static str> {
    let result = points_predicate(evaluation, topology, polygon, vs_out, size, minmax);
    rdna::consume_decision!(P, evaluation, "draw.state.point_size.consume", result)
}

#[inline]
fn points_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, topology: vk::PrimitiveTopology, polygon: vk::PolygonMode, vs_out: u32, size: u32, minmax: u32,
) -> Result<u16, &'static str> {
    use crate::gpu::native_pass::direct::part::{POINT_SIZE_ONE, POINT_SIZE_VERTEX};
    if topology != vk::PrimitiveTopology::POINT_LIST && polygon != vk::PolygonMode::POINT {
        return rdna::decide!(P, evaluation, "draw.state.point_size.inactive", Ok(POINT_SIZE_ONE));
    }
    let (min, max) = (minmax & 0xFFFF, minmax >> 16);
    if min > max {
        return rdna::decide!(P, evaluation, "draw.state.point_size.reversed_limits", Err(refusal::POINT_SIZE_LIMITS));
    }
    if vs_out & (1 << 16) != 0 {
        return rdna::decide!(P, evaluation, "draw.state.point_size.shader_size", Ok(POINT_SIZE_VERTEX));
    }
    let (height, width) = (size & 0xFFFF, size >> 16);
    if height != width {
        return rdna::decide!(P, evaluation, "draw.state.point_size.rectangular", Err(refusal::POINT_SIZE_RECT));
    }
    match width.clamp(min, max) {
        0 => rdna::decide!(P, evaluation, "draw.state.point_size.zero", Err(refusal::POINT_SIZE_ZERO)),
        n => rdna::decide!(P, evaluation, "draw.state.point_size.fixed_size", Ok(n as u16)),
    }
}

/// The registers Mesa's gfx10 database has and its gfx103 database does not (PA_SC_RIGHT_VERT_GRID 0x283A0, PA_SC_LEFT_VERT_GRID 0x283A4,
/// PA_SC_HORIZ_GRID 0x283A8, and PA_CL_OBJPRIM_ID_CNTL 0x28834 bits 0..1; rows ctx-1072..1085): the first of them that holds a nonzero value, by its
/// name, for a draw to count. They have no register on the console's GPU layout (gfx103), so no value of them is a state the draw needs: the value
/// is counted (the draw's hole, `register_layout_gfx10_only:<register>`), never refused. Cost: four register loads and masks per draw.
pub fn gfx10_only_register(regs: &Regs) -> Option<&'static str> {
    const WORDS: [(u32, u32, &str); 4] = [
        (0x283A0, !0, "register_layout_gfx10_only:PA_SC_RIGHT_VERT_GRID"),
        (0x283A4, !0, "register_layout_gfx10_only:PA_SC_LEFT_VERT_GRID"),
        (0x283A8, !0, "register_layout_gfx10_only:PA_SC_HORIZ_GRID"),
        (0x28834, 3, "register_layout_gfx10_only:PA_CL_OBJPRIM_ID_CNTL"),
    ];
    WORDS.iter().find(|&&(addr, mask, _)| ctx(regs, addr) & mask != 0).map(|&(_, _, name)| name)
}

/// DB_SHADER_CONTROL bits the translated pixel stage does not honour: COVERAGE_TO_MASK_ENABLE (bit 7) with the draw's alpha to mask on
/// (`alpha_to_mask_on`) is refused by name (`PS_COVERAGE_TO_MASK`); MASK_EXPORT_ENABLE (bit 8) is `mask_export`'s, decided where the program is known.
///
/// COVERAGE_TO_MASK_ENABLE selects the alpha that alpha to coverage reads: Mesa writes it for "the alpha value from MRTZ.a for alpha-to-coverage when
/// alpha-to-one is also enabled" (RADV `radv_cmd_buffer.c`, gfx level below 11) and radeonsi from `alpha_to_coverage_via_mrtz` (`si_state_shaders.cpp`,
/// gfx 10.3 and below), so with alpha to coverage off it names no alpha anything reads and both values are the same draw (best evidence, named: PAL's
/// `DetermineBinningOnOff` counts the bit beside KILL_ENABLE as a way the pixel stage can kill, which the pipeline's own alpha to mask enable gates in
/// every driver that writes it). With alpha to coverage on, Vulkan's alpha to coverage reads the alpha of the Location 0 output alone and no Vulkan
/// state picks another source, so the MRTZ alpha form is a translator form this draw state does not give: refused.
pub fn shader_control(word: u32, alpha_to_mask: u32) -> Result<(), &'static str> {
    admit_shader_control(&mut rdna::seal::Evaluation::off(), word, alpha_to_mask)
}

#[inline]
pub(super) fn admit_shader_control<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, alpha_to_mask: u32,
) -> Result<(), &'static str> {
    let result = shader_control_predicate(evaluation, word, alpha_to_mask);
    rdna::consume_decision!(P, evaluation, "draw.state.shader_control.consume", result)
}

#[inline]
fn shader_control_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, alpha_to_mask: u32,
) -> Result<(), &'static str> {
    if word & 0x80 != 0 && alpha_to_mask_on(alpha_to_mask, word) {
        rdna::decide!(P, evaluation, "draw.state.shader_control.unsupported", Err(refusal::PS_COVERAGE_TO_MASK))
    } else {
        rdna::decide!(P, evaluation, "draw.state.shader_control.supported", Ok(()))
    }
}

/// DB_SHADER_CONTROL.MASK_EXPORT_ENABLE (bit 8) against the program: RADV sets it exactly when the program writes the sample mask
/// (`S_02880C_MASK_EXPORT_ENABLE(ps->info.ps.writes_sample_mask)`, radv_pipeline_graphics), and the pixel program exports the mask in its Z export
/// (`rdna::translate::exports_sample_mask`: EN bit 2, or the Y half of a compressed export), which the translation gives the stage as the SPIR-V
/// `SampleMask` output, "where each bit represents coverage as computed by the shader" (Vulkan, interfaces, SampleMask). So the bit and the export
/// agree, and the mask reaches the draw by the translation alone: the rasterization sample count, DB_EQAA.MASK_EXPORT_NUM_SAMPLES (`msaa::eqaa_multi`)
/// and the sample mask state of the draw are the draw's own. A set bit with no export is `ps_sample_mask_export` (nothing writes the channel the depth block
/// reads). Second pass (covdbs2, row 74): a clear bit with an export is the draw whose depth block reads no mask channel, so the program's export changes no
/// coverage: the second form without the `SampleMask` output (`forms::kind::MASK_DROP`, `draw/dbforms.rs`), no refusal here.
/// Cost: one bit test a draw.
pub fn mask_export(word: u32, program_exports_mask: bool) -> Result<(), &'static str> {
    if word & 0x100 != 0 && !program_exports_mask {
        Err(refusal::PS_MASK_EXPORT)
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The raster state registers no other rule reads (round R7)
// ---------------------------------------------------------------------------------------------

/// When a field of `FIELDS` is read by a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// Every draw.
    Always,
    /// A draw that rasterizes lines (a line topology, or the line polygon mode).
    Lines,
    /// A draw that rasterizes points (a point list, or the point polygon mode).
    Points,
    /// A draw whose pixel stage has a linear (noperspective) barycentric input: SPI_PS_INPUT_ENA (0x286CC) LINEAR_SAMPLE_ENA,
    /// LINEAR_CENTER_ENA or LINEAR_CENTROID_ENA (bits 4..6, `gfx103.json` type SPI_PS_INPUT_ENA; `pastate::linear_inputs`).
    LinearInputs,
}

/// What a field of a raster state register means for a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// No Vulkan state and no effect the Vulkan specification defines: any value is taken and none is read. The groups, each with
    /// the reason it holds:
    /// * hardware scheduling: how the card walks, bins, distributes and retires the work (PA_SC_MODE_CNTL_1 walk, tile and
    ///   end-of-vector fields, the multi-engine primitive discard, PA_SC_BINNER_CNTL_0/1, PA_SC_NGG_MODE_CNTL, the dquad and wave
    ///   break fields of PA_SC_SHADER_CONTROL, the keep-together and cmask-hint bits). The specification (fragops, "The following
    ///   fragment operations adhere to rasterization order") defines the result of a draw in rasterization order and leaves
    ///   everything about how the work is scheduled to the implementation;
    /// * the layout of the card (PA_SC_RASTER_CONFIG and _1, PA_SC_SCREEN_EXTENT_CONTROL, PA_SC_TILE_STEERING_OVERRIDE: which
    ///   render backend, packer and shader engine owns which tile): a property of the GPU, not of what the game draws;
    /// * quantization and tie rules (PA_SU_VTX_CNTL ROUND_MODE and QUANT_MODE, PA_SC_EDGERULE): the
    ///   specification leaves the sub-pixel precision of the viewport transform (`subPixelPrecisionBits`) and the choice of the
    ///   fragment on an edge two primitives share to the implementation, within rules that hold for any value;
    /// * PA_SU_HARDWARE_SCREEN_OFFSET (rows ctx-0168 and ctx-0169, list R28): the placement of the viewport inside the hardware's fixed point
    ///   coordinate range, a guard band choice that moves no pixel (the source note is above the two rows in `FIELDS`);
    /// * the five fields only Mesa's gfx10 table names (rows ctx-1086 to ctx-1090, list R27; the console's own layout, gfx103, has no field at
    ///   these bits, so each is a reserved bit there): hardware scheduling and layout fields and one vertex stage output the Vulkan stages have no
    ///   form of, every value taken, each with its source above its row in `FIELDS`;
    /// * the small primitive filter (PA_SU_SMALL_PRIM_FILTER_CNTL): it drops only primitives that cover no sample, which
    ///   rasterization turns into no fragment as well (RADV writes SMALL_PRIM_FILTER_ENABLE set for Vulkan, so Vulkan's result
    ///   holds with the filter on; with it off the same primitives rasterize to nothing);
    /// * PA_CL_VTE_CNTL.PERFCOUNTER_REF: a performance counter reference;
    /// * the fields `pastate` reads itself (the covpa2v pass), each with its own rule and census name: PA_SU_VTX_CNTL.PIX_CENTER (the half pixel of the
    ///   viewport, `pastate::geometry`), PA_CL_CLIP_CNTL.DIS_CLIP_ERR_DETECT (error detection, no effect on the picture), VTE_VPORT_PROVOKE_DISABLE and
    ///   DX_LINEAR_ATTR_CLIP_ENA (`pastate::clip_notes`); and the fields of the second forms (the covpa2v2 pass, `pastate::pa_form`): PA_CL_CLIP_CNTL.ZCLIP_PROG_NEAR_ENA
    ///   (the programmable near plane is the vertex form's `prog_near`, with its plane at PA_CL_PROG_NEAR_CLIP_Z) and PA_CL_VTE_CNTL.VTX_W0_FMT (the w format
    ///   of the window-space position transform: the draw's own W0_FMT is read where the transform is made);
    /// * PA_SC_SHADER_CONTROL.LOAD_COLLISION_WAVEID and LOAD_INTRAWAVE_COLLISION deliver separate inputs. An admitted native POPS
    ///   wait checks the live wave producer enable at draw admission. The shader proof consumes no quad overlap data.
    Free,
    /// The field is read only where another rule has already refused every value that makes it matter, so no value of the field
    /// is read: the user clip plane words behind PA_CL_CLIP_CNTL.UCP_ENA, the viewports above zero behind the vertex stage's
    /// viewport index (read only by a draw that writes it: `vs_out_viewports`, `viewport_words`; a draw without it reads none of them), the clip
    /// rectangles behind PA_SC_CLIPRECT_RULE (`cliprect_rule_unmodeled`), the line stipple behind
    /// PA_SC_MODE_CNTL_0.LINE_STIPPLE_ENABLE, the sample locations, centroid priorities and MSAA fields behind
    /// PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES (a one-sample draw never reads them; a multisampled draw's are `msaa::decide`'s, each a value or a named
    /// refusal, and the draw's sample locations, centroid priorities and AA_CONFIG fields are there decided), the conservative rasterization parameters
    /// behind OVER_RAST_ENABLE and UNDER_RAST_ENABLE, the stereo state behind GE_STEREO_CNTL (`vgt_state_unproven`: PA_STEREO_CNTL's five fields), the geometry stage's cut flag (PA_CL_VS_OUT_CNTL.USE_VTX_GS_CUT_FLAG) behind the refused GS_EN, the shading rate combiners behind
    /// the vertex shading rate output, the HTILE rate combiner behind `targets.rs`'s own rule (`draw_fields_into`: reserved values, the HTILE rate).
    Gated,
    /// The field must hold this value (an enable or mode field of a hardware function Vulkan has no state for is 0, by the
    /// register database's field name; RADV's value for the others): any other value is refused by name.
    Is(u32),
    /// The field is a part of the draw's Vulkan line rasterization mode, decided by `line_mode` for a draw that rasterizes lines
    /// (PA_SC_LINE_CNTL.PERPENDICULAR_ENDCAP_ENA and DX10_DIAMOND_TEST_ENA): `raster_registers` does not read it.
    Mode,
}

/// One field of a raster state register the engine takes a decision on: `count` instances `stride` bytes apart from `addr`.
#[derive(Clone, Copy, Debug)]
pub struct Field {
    /// The row of the coverage list.
    pub row: &'static str,
    /// `REGISTER.FIELD`, the register database's names.
    pub name: &'static str,
    /// The named refusal of a value the field must not hold (`raster_state:` and the name).
    pub refusal: &'static str,
    pub addr: u32,
    pub count: u32,
    pub stride: u32,
    pub lo: u32,
    pub bits: u32,
    pub kind: Kind,
    pub when: Need,
}

macro_rules! f {
    ($kind:expr, $when:expr, $row:literal, $name:literal, $addr:literal, $count:literal, $stride:literal, $lo:literal, $bits:literal) => {
        Field { row: $row, name: $name, refusal: concat!("raster_state:", $name), addr: $addr, count: $count, stride: $stride, lo: $lo, bits: $bits, kind: $kind, when: $when }
    };
}

/// The fields of the raster state registers (Mesa gfx10.3 register database: names, bit positions) the engine decides on in
/// `raster_registers`, one entry for each row of the coverage list that is not decided by an earlier rule of this file. A register
/// whose rows belong to an earlier rule (the viewport, the clip volume, the polygon mode, the points and the line width, the
/// assembly refusals, the alpha to mask word, the depth bias format, the sample mask, the logic op) is not here.
pub static FIELDS: &[Field] = &[
    // PA_SC_CLIPRECT_[0..3]_TL
    f!(Kind::Gated, Need::Always, "ctx-0157", "PA_SC_CLIPRECT_[0..3]_TL.TL_X", 0x28210, 4, 0x8, 0, 15),
    f!(Kind::Gated, Need::Always, "ctx-0158", "PA_SC_CLIPRECT_[0..3]_TL.TL_Y", 0x28210, 4, 0x8, 16, 15),
    // PA_SC_CLIPRECT_[0..3]_BR
    f!(Kind::Gated, Need::Always, "ctx-0159", "PA_SC_CLIPRECT_[0..3]_BR.BR_X", 0x28214, 4, 0x8, 0, 15),
    f!(Kind::Gated, Need::Always, "ctx-0160", "PA_SC_CLIPRECT_[0..3]_BR.BR_Y", 0x28214, 4, 0x8, 16, 15),
    // PA_SC_EDGERULE
    f!(Kind::Free, Need::Always, "ctx-0161", "PA_SC_EDGERULE.ER_TRI", 0x28230, 1, 0x0, 0, 4),
    f!(Kind::Free, Need::Always, "ctx-0162", "PA_SC_EDGERULE.ER_POINT", 0x28230, 1, 0x0, 4, 4),
    f!(Kind::Free, Need::Always, "ctx-0163", "PA_SC_EDGERULE.ER_RECT", 0x28230, 1, 0x0, 8, 4),
    f!(Kind::Free, Need::Always, "ctx-0164", "PA_SC_EDGERULE.ER_LINE_LR", 0x28230, 1, 0x0, 12, 6),
    f!(Kind::Free, Need::Always, "ctx-0165", "PA_SC_EDGERULE.ER_LINE_RL", 0x28230, 1, 0x0, 18, 6),
    f!(Kind::Free, Need::Always, "ctx-0166", "PA_SC_EDGERULE.ER_LINE_TB", 0x28230, 1, 0x0, 24, 4),
    f!(Kind::Free, Need::Always, "ctx-0167", "PA_SC_EDGERULE.ER_LINE_BT", 0x28230, 1, 0x0, 28, 4),
    // PA_SU_HARDWARE_SCREEN_OFFSET (rows ctx-0168 and ctx-0169, list R28). Source note: the layout is AMD's (Linux gc_10_3_0_sh_mask.h, the register's
    // masks: HW_SCREEN_OFFSET_X bits 8:0 = 0x000001FF, HW_SCREEN_OFFSET_Y bits 24:16 = 0x01FF0000; no other field, bits 31:25 and 15:9 reserved; Mesa
    // gfx10.json and gfx103.json agree). Meaning: RADV writes it only from the viewport rectangle, in `radv_emit_guardband_state` (Mesa radv_cmd_buffer.c,
    // r6c copy lines 6395 to 6443): `ac_compute_guardband(.., AC_QUANT_MODE_16_8_FIXED_POINT_1_256TH, ..)` returns `hw_screen_offset_x/y`, written as
    // `S_028234_HW_SCREEN_OFFSET_X(hw_screen_offset_x >> 4) | S_028234_HW_SCREEN_OFFSET_Y(hw_screen_offset_y >> 4)` in one emit with PA_CL_GB_VERT_CLIP_ADJ,
    // VERT_DISC_ADJ, HORZ_CLIP_ADJ and HORZ_DISC_ADJ (the same register file the engine's `guard_band` reads). So the word is the driver's own choice of where
    // the viewport sits in the fixed point (16.8) coordinate range, a different value for every viewport rectangle, and a Vulkan image never depends on it:
    // the picture is given by the viewport transform (PA_CL_VPORT_*SCALE and *OFFSET, read by their own rules), the scissors and the window offset
    // (`window_offset`), none of which reads this word. The title's values (X 32, 60, 120; Y 16, 32, 68, the saves' census) are what that rule writes for a
    // viewport centred at half of 1024, 1920 and 3840 wide, and 512, 1024 and 2160 high, in units of 16 pixels (best evidence: the arithmetic of the values,
    // the viewport extents were not measured for this note). Nothing else in the engine reads address 0x28234. Every value of both 9 bit fields (0 to
    // 511) is taken and moves nothing (test `n20nc_hardware_screen_offset_moves_nothing_for_every_value`).
    f!(Kind::Free, Need::Always, "ctx-0168", "PA_SU_HARDWARE_SCREEN_OFFSET.HW_SCREEN_OFFSET_X", 0x28234, 1, 0x0, 0, 9),
    f!(Kind::Free, Need::Always, "ctx-0169", "PA_SU_HARDWARE_SCREEN_OFFSET.HW_SCREEN_OFFSET_Y", 0x28234, 1, 0x0, 16, 9),
    // PA_SC_VPORT_SCISSOR_[1..15]_TL
    f!(Kind::Gated, Need::Always, "ctx-0196", "PA_SC_VPORT_SCISSOR_[1..15]_TL.TL_X", 0x28258, 15, 0x8, 0, 15),
    f!(Kind::Gated, Need::Always, "ctx-0197", "PA_SC_VPORT_SCISSOR_[1..15]_TL.TL_Y", 0x28258, 15, 0x8, 16, 15),
    f!(Kind::Gated, Need::Always, "ctx-0198", "PA_SC_VPORT_SCISSOR_[1..15]_TL.WINDOW_OFFSET_DISABLE", 0x28258, 15, 0x8, 31, 1),
    // PA_SC_VPORT_SCISSOR_[1..15]_BR
    f!(Kind::Gated, Need::Always, "ctx-0199", "PA_SC_VPORT_SCISSOR_[1..15]_BR.BR_X", 0x2825C, 15, 0x8, 0, 15),
    f!(Kind::Gated, Need::Always, "ctx-0200", "PA_SC_VPORT_SCISSOR_[1..15]_BR.BR_Y", 0x2825C, 15, 0x8, 16, 15),
    // PA_SC_VPORT_ZMIN_[1..15]
    f!(Kind::Gated, Need::Always, "ctx-0203", "PA_SC_VPORT_ZMIN_[1..15].raw", 0x282D8, 15, 0x8, 0, 32),
    // PA_SC_VPORT_ZMAX_[1..15]
    f!(Kind::Gated, Need::Always, "ctx-0204", "PA_SC_VPORT_ZMAX_[1..15].raw", 0x282DC, 15, 0x8, 0, 32),
    // PA_SC_RASTER_CONFIG
    f!(Kind::Free, Need::Always, "ctx-0205", "PA_SC_RASTER_CONFIG.RB_MAP_PKR0", 0x28350, 1, 0x0, 0, 2),
    f!(Kind::Free, Need::Always, "ctx-0206", "PA_SC_RASTER_CONFIG.RB_MAP_PKR1", 0x28350, 1, 0x0, 2, 2),
    f!(Kind::Free, Need::Always, "ctx-0207", "PA_SC_RASTER_CONFIG.RB_XSEL2", 0x28350, 1, 0x0, 4, 2),
    f!(Kind::Free, Need::Always, "ctx-0208", "PA_SC_RASTER_CONFIG.RB_XSEL", 0x28350, 1, 0x0, 6, 1),
    f!(Kind::Free, Need::Always, "ctx-0209", "PA_SC_RASTER_CONFIG.RB_YSEL", 0x28350, 1, 0x0, 7, 1),
    f!(Kind::Free, Need::Always, "ctx-0210", "PA_SC_RASTER_CONFIG.PKR_MAP", 0x28350, 1, 0x0, 8, 2),
    f!(Kind::Free, Need::Always, "ctx-0211", "PA_SC_RASTER_CONFIG.PKR_XSEL", 0x28350, 1, 0x0, 10, 2),
    f!(Kind::Free, Need::Always, "ctx-0212", "PA_SC_RASTER_CONFIG.PKR_YSEL", 0x28350, 1, 0x0, 12, 2),
    f!(Kind::Free, Need::Always, "ctx-0213", "PA_SC_RASTER_CONFIG.PKR_XSEL2", 0x28350, 1, 0x0, 14, 2),
    f!(Kind::Free, Need::Always, "ctx-0214", "PA_SC_RASTER_CONFIG.SC_MAP", 0x28350, 1, 0x0, 16, 2),
    f!(Kind::Free, Need::Always, "ctx-0215", "PA_SC_RASTER_CONFIG.SC_XSEL", 0x28350, 1, 0x0, 18, 2),
    f!(Kind::Free, Need::Always, "ctx-0216", "PA_SC_RASTER_CONFIG.SC_YSEL", 0x28350, 1, 0x0, 20, 2),
    f!(Kind::Free, Need::Always, "ctx-0217", "PA_SC_RASTER_CONFIG.SE_MAP", 0x28350, 1, 0x0, 24, 2),
    f!(Kind::Free, Need::Always, "ctx-0218", "PA_SC_RASTER_CONFIG.SE_XSEL", 0x28350, 1, 0x0, 26, 2),
    f!(Kind::Free, Need::Always, "ctx-0219", "PA_SC_RASTER_CONFIG.SE_YSEL", 0x28350, 1, 0x0, 28, 2),
    // PA_SC_RASTER_CONFIG_1
    f!(Kind::Free, Need::Always, "ctx-0220", "PA_SC_RASTER_CONFIG_1.SE_PAIR_MAP", 0x28354, 1, 0x0, 0, 2),
    f!(Kind::Free, Need::Always, "ctx-0221", "PA_SC_RASTER_CONFIG_1.SE_PAIR_XSEL", 0x28354, 1, 0x0, 2, 2),
    f!(Kind::Free, Need::Always, "ctx-0222", "PA_SC_RASTER_CONFIG_1.SE_PAIR_YSEL", 0x28354, 1, 0x0, 4, 2),
    // PA_SC_SCREEN_EXTENT_CONTROL
    f!(Kind::Free, Need::Always, "ctx-0223", "PA_SC_SCREEN_EXTENT_CONTROL.SLICE_EVEN_ENABLE", 0x28358, 1, 0x0, 0, 2),
    f!(Kind::Free, Need::Always, "ctx-0224", "PA_SC_SCREEN_EXTENT_CONTROL.SLICE_ODD_ENABLE", 0x28358, 1, 0x0, 2, 2),
    // PA_SC_TILE_STEERING_OVERRIDE
    f!(Kind::Free, Need::Always, "ctx-0225", "PA_SC_TILE_STEERING_OVERRIDE.ENABLE", 0x2835C, 1, 0x0, 0, 1),
    f!(Kind::Free, Need::Always, "ctx-0226", "PA_SC_TILE_STEERING_OVERRIDE.NUM_SE", 0x2835C, 1, 0x0, 1, 2),
    f!(Kind::Free, Need::Always, "ctx-0227", "PA_SC_TILE_STEERING_OVERRIDE.NUM_RB_PER_SE", 0x2835C, 1, 0x0, 5, 2),
    f!(Kind::Free, Need::Always, "ctx-0228", "PA_SC_TILE_STEERING_OVERRIDE.NUM_SC", 0x2835C, 1, 0x0, 12, 2),
    f!(Kind::Free, Need::Always, "ctx-0229", "PA_SC_TILE_STEERING_OVERRIDE.NUM_RB_PER_SC", 0x2835C, 1, 0x0, 16, 2),
    f!(Kind::Free, Need::Always, "ctx-0230", "PA_SC_TILE_STEERING_OVERRIDE.NUM_PACKER_PER_SC", 0x2835C, 1, 0x0, 20, 2),
    // PA_CL_VPORT_XSCALE_[1..15]
    f!(Kind::Gated, Need::Always, "ctx-0289", "PA_CL_VPORT_XSCALE_[1..15].raw", 0x28454, 15, 0x18, 0, 32),
    // PA_CL_VPORT_XOFFSET_[1..15]
    f!(Kind::Gated, Need::Always, "ctx-0290", "PA_CL_VPORT_XOFFSET_[1..15].raw", 0x28458, 15, 0x18, 0, 32),
    // PA_CL_VPORT_YSCALE_[1..15]
    f!(Kind::Gated, Need::Always, "ctx-0291", "PA_CL_VPORT_YSCALE_[1..15].raw", 0x2845C, 15, 0x18, 0, 32),
    // PA_CL_VPORT_YOFFSET_[1..15]
    f!(Kind::Gated, Need::Always, "ctx-0292", "PA_CL_VPORT_YOFFSET_[1..15].raw", 0x28460, 15, 0x18, 0, 32),
    // PA_CL_VPORT_ZSCALE_[1..15]
    f!(Kind::Gated, Need::Always, "ctx-0293", "PA_CL_VPORT_ZSCALE_[1..15].raw", 0x28464, 15, 0x18, 0, 32),
    // PA_CL_VPORT_ZOFFSET_[1..15]
    f!(Kind::Gated, Need::Always, "ctx-0294", "PA_CL_VPORT_ZOFFSET_[1..15].raw", 0x28468, 15, 0x18, 0, 32),
    // PA_CL_UCP_[0..5]_X
    f!(Kind::Gated, Need::Always, "ctx-0295", "PA_CL_UCP_[0..5]_X.raw", 0x285BC, 6, 0x10, 0, 32),
    // PA_CL_UCP_[0..5]_Y
    f!(Kind::Gated, Need::Always, "ctx-0296", "PA_CL_UCP_[0..5]_Y.raw", 0x285C0, 6, 0x10, 0, 32),
    // PA_CL_UCP_[0..5]_Z
    f!(Kind::Gated, Need::Always, "ctx-0297", "PA_CL_UCP_[0..5]_Z.raw", 0x285C4, 6, 0x10, 0, 32),
    // PA_CL_UCP_[0..5]_W
    f!(Kind::Gated, Need::Always, "ctx-0298", "PA_CL_UCP_[0..5]_W.raw", 0x285C8, 6, 0x10, 0, 32),
    // PA_CL_PROG_NEAR_CLIP_Z
    f!(Kind::Gated, Need::Always, "ctx-0299", "PA_CL_PROG_NEAR_CLIP_Z.raw", 0x2861C, 1, 0x0, 0, 32),
    // PA_CL_POINT_X_RAD
    f!(Kind::Is(0), Need::Points, "ctx-0454", "PA_CL_POINT_X_RAD.raw", 0x287D4, 1, 0x0, 0, 32),
    // PA_CL_POINT_Y_RAD
    f!(Kind::Is(0), Need::Points, "ctx-0455", "PA_CL_POINT_Y_RAD.raw", 0x287D8, 1, 0x0, 0, 32),
    // PA_CL_POINT_SIZE
    f!(Kind::Is(0), Need::Points, "ctx-0456", "PA_CL_POINT_SIZE.raw", 0x287DC, 1, 0x0, 0, 32),
    // PA_CL_POINT_CULL_RAD
    f!(Kind::Is(0), Need::Points, "ctx-0457", "PA_CL_POINT_CULL_RAD.raw", 0x287E0, 1, 0x0, 0, 32),
    // PA_CL_CLIP_CNTL
    f!(Kind::Gated, Need::Always, "ctx-0519", "PA_CL_CLIP_CNTL.PS_UCP_Y_SCALE_NEG", 0x28810, 1, 0x0, 13, 1),
    f!(Kind::Gated, Need::Always, "ctx-0520", "PA_CL_CLIP_CNTL.PS_UCP_MODE", 0x28810, 1, 0x0, 14, 2),
    f!(Kind::Gated, Need::Always, "ctx-0522", "PA_CL_CLIP_CNTL.UCP_CULL_ONLY_ENA", 0x28810, 1, 0x0, 17, 1),
    // DX_LINEAR_ATTR_CLIP_ENA (bit 24, the row ctx-0528): the clip rule of linear (noperspective) attributes. RADV writes 1 for every Vulkan draw
    // (`radv_emit_clipping`, DX_LINEAR_ATTR_CLIP_ENA(1)); the bit changes only what a linear barycentric input reads, so a draw with no such input
    // (SPI_PS_INPUT_ENA bits 4..6 clear) takes either value and a draw with one must hold 1 (no source defines the clip rule of 0).
    f!(Kind::Free, Need::LinearInputs, "ctx-0528", "PA_CL_CLIP_CNTL.DX_LINEAR_ATTR_CLIP_ENA", 0x28810, 1, 0x0, 24, 1),
    f!(Kind::Free, Need::Always, "ctx-0525", "PA_CL_CLIP_CNTL.DIS_CLIP_ERR_DETECT", 0x28810, 1, 0x0, 20, 1),
    f!(Kind::Gated, Need::Always, "ctx-0526", "PA_CL_CLIP_CNTL.VTX_KILL_OR", 0x28810, 1, 0x0, 21, 1),
    f!(Kind::Free, Need::Always, "ctx-0529", "PA_CL_CLIP_CNTL.VTE_VPORT_PROVOKE_DISABLE", 0x28810, 1, 0x0, 25, 1),
    f!(Kind::Free, Need::Always, "ctx-0532", "PA_CL_CLIP_CNTL.ZCLIP_PROG_NEAR_ENA", 0x28810, 1, 0x0, 28, 1),
    // PA_SU_SC_MODE_CNTL
    // POLY_OFFSET_PARA_ENABLE (covpa2r): depth bias of line and point primitives, read by `pastate::para_bias` (RADV writes 0 for every Vulkan state, `radv_cmd_buffer.c` PA_SU_SC_MODE_CNTL; Vulkan, primsrast, Depth Bias: a polygon's fragments only).
    f!(Kind::Free, Need::Always, "ctx-0541", "PA_SU_SC_MODE_CNTL.POLY_OFFSET_PARA_ENABLE", 0x28814, 1, 0x0, 13, 1),
    // MULTI_PRIM_IB_ENA (covpa2r, best evidence: the register database's field name, a multi primitive index buffer): restart is VGT_MULTI_PRIM_IB_RESET_EN's (`restart`), stipple reset PA_SC_LINE_STIPPLE.AUTO_RESET_CNTL's (`pastate::line_stipple`); RADV writes 0 (`radv_cmd_buffer.c` PA_SU_SC_MODE_CNTL).
    f!(Kind::Free, Need::Always, "ctx-0545", "PA_SU_SC_MODE_CNTL.MULTI_PRIM_IB_ENA", 0x28814, 1, 0x0, 21, 1),
    // RIGHT_TRIANGLE_ALTERNATE_GRADIENT_REF (covpa2r, best evidence: the field name, the reference vertex of the attribute gradient of a right triangle): Vulkan leaves interpolation precision to the implementation (primsrast, Interpolation); RADV writes 0.
    f!(Kind::Free, Need::Always, "ctx-0546", "PA_SU_SC_MODE_CNTL.RIGHT_TRIANGLE_ALTERNATE_GRADIENT_REF", 0x28814, 1, 0x0, 22, 1),
    // NEW_QUAD_DECOMPOSITION (covpa2r, best evidence: the field name): quad and polygon primitive types are refused by the primitive rule; a rectangle list is a parallelogram whose two triangle splits are one plane, so the split changes neither coverage (the tie rule) nor interpolation; RADV writes 0.
    f!(Kind::Free, Need::Always, "ctx-0547", "PA_SU_SC_MODE_CNTL.NEW_QUAD_DECOMPOSITION", 0x28814, 1, 0x0, 23, 1),
    f!(Kind::Free, Need::Always, "ctx-0548", "PA_SU_SC_MODE_CNTL.KEEP_TOGETHER_ENABLE", 0x28814, 1, 0x0, 24, 1),
    // PA_CL_VTE_CNTL
    f!(Kind::Free, Need::Always, "ctx-0557", "PA_CL_VTE_CNTL.VTX_W0_FMT", 0x28818, 1, 0x0, 10, 1),
    f!(Kind::Free, Need::Always, "ctx-0558", "PA_CL_VTE_CNTL.PERFCOUNTER_REF", 0x28818, 1, 0x0, 11, 1),
    // PA_CL_VS_OUT_CNTL
    f!(Kind::Gated, Need::Always, "ctx-0576", "PA_CL_VS_OUT_CNTL.USE_VTX_EDGE_FLAG", 0x2881C, 1, 0x0, 17, 1),
    f!(Kind::Gated, Need::Always, "ctx-0580", "PA_CL_VS_OUT_CNTL.VS_OUT_MISC_VEC_ENA", 0x2881C, 1, 0x0, 21, 1),
    f!(Kind::Gated, Need::Always, "ctx-0581", "PA_CL_VS_OUT_CNTL.VS_OUT_CCDIST0_VEC_ENA", 0x2881C, 1, 0x0, 22, 1),
    f!(Kind::Gated, Need::Always, "ctx-0582", "PA_CL_VS_OUT_CNTL.VS_OUT_CCDIST1_VEC_ENA", 0x2881C, 1, 0x0, 23, 1),
    f!(Kind::Gated, Need::Always, "ctx-0583", "PA_CL_VS_OUT_CNTL.VS_OUT_MISC_SIDE_BUS_ENA", 0x2881C, 1, 0x0, 24, 1),
    // USE_VTX_GS_CUT_FLAG (covpa2r): a GS cut flag exists only with a geometry stage, and VGT_SHADER_STAGES_EN.GS_EN is refused (`vgt_state_unproven`, draw/vgt.rs); gated behind that refusal.
    f!(Kind::Gated, Need::Always, "ctx-0584", "PA_CL_VS_OUT_CNTL.USE_VTX_GS_CUT_FLAG", 0x2881C, 1, 0x0, 25, 1),
    f!(Kind::Gated, Need::Always, "ctx-0587", "PA_CL_VS_OUT_CNTL.BYPASS_VTX_RATE_COMBINER", 0x2881C, 1, 0x0, 29, 1),
    f!(Kind::Gated, Need::Always, "ctx-0588", "PA_CL_VS_OUT_CNTL.BYPASS_PRIM_RATE_COMBINER", 0x2881C, 1, 0x0, 30, 1),
    // PA_CL_NANINF_CNTL
    f!(Kind::Is(0), Need::Always, "ctx-0589", "PA_CL_NANINF_CNTL.VTE_XY_INF_DISCARD", 0x28820, 1, 0x0, 0, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0590", "PA_CL_NANINF_CNTL.VTE_Z_INF_DISCARD", 0x28820, 1, 0x0, 1, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0591", "PA_CL_NANINF_CNTL.VTE_W_INF_DISCARD", 0x28820, 1, 0x0, 2, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0592", "PA_CL_NANINF_CNTL.VTE_0XNANINF_IS_0", 0x28820, 1, 0x0, 3, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0593", "PA_CL_NANINF_CNTL.VTE_XY_NAN_RETAIN", 0x28820, 1, 0x0, 4, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0594", "PA_CL_NANINF_CNTL.VTE_Z_NAN_RETAIN", 0x28820, 1, 0x0, 5, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0595", "PA_CL_NANINF_CNTL.VTE_W_NAN_RETAIN", 0x28820, 1, 0x0, 6, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0596", "PA_CL_NANINF_CNTL.VTE_W_RECIP_NAN_IS_0", 0x28820, 1, 0x0, 7, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0597", "PA_CL_NANINF_CNTL.VS_XY_NAN_TO_INF", 0x28820, 1, 0x0, 8, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0598", "PA_CL_NANINF_CNTL.VS_XY_INF_RETAIN", 0x28820, 1, 0x0, 9, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0599", "PA_CL_NANINF_CNTL.VS_Z_NAN_TO_INF", 0x28820, 1, 0x0, 10, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0600", "PA_CL_NANINF_CNTL.VS_Z_INF_RETAIN", 0x28820, 1, 0x0, 11, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0601", "PA_CL_NANINF_CNTL.VS_W_NAN_TO_INF", 0x28820, 1, 0x0, 12, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0602", "PA_CL_NANINF_CNTL.VS_W_INF_RETAIN", 0x28820, 1, 0x0, 13, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0603", "PA_CL_NANINF_CNTL.VS_CLIP_DIST_INF_DISCARD", 0x28820, 1, 0x0, 14, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0604", "PA_CL_NANINF_CNTL.VTE_NO_OUTPUT_NEG_0", 0x28820, 1, 0x0, 20, 1),
    // PA_SU_LINE_STIPPLE_CNTL
    f!(Kind::Gated, Need::Always, "ctx-0605", "PA_SU_LINE_STIPPLE_CNTL.LINE_STIPPLE_RESET", 0x28824, 1, 0x0, 0, 2),
    f!(Kind::Gated, Need::Always, "ctx-0606", "PA_SU_LINE_STIPPLE_CNTL.EXPAND_FULL_LENGTH", 0x28824, 1, 0x0, 2, 1),
    f!(Kind::Gated, Need::Always, "ctx-0607", "PA_SU_LINE_STIPPLE_CNTL.FRACTIONAL_ACCUM", 0x28824, 1, 0x0, 3, 1),
    f!(Kind::Gated, Need::Always, "ctx-0608", "PA_SU_LINE_STIPPLE_CNTL.DIAMOND_ADJUST", 0x28824, 1, 0x0, 4, 1),
    // PA_SU_LINE_STIPPLE_SCALE
    f!(Kind::Gated, Need::Always, "ctx-0609", "PA_SU_LINE_STIPPLE_SCALE.raw", 0x28828, 1, 0x0, 0, 32),
    // PA_SU_PRIM_FILTER_CNTL
    f!(Kind::Is(0), Need::Always, "ctx-0610", "PA_SU_PRIM_FILTER_CNTL.TRIANGLE_FILTER_DISABLE", 0x2882C, 1, 0x0, 0, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0611", "PA_SU_PRIM_FILTER_CNTL.LINE_FILTER_DISABLE", 0x2882C, 1, 0x0, 1, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0612", "PA_SU_PRIM_FILTER_CNTL.POINT_FILTER_DISABLE", 0x2882C, 1, 0x0, 2, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0613", "PA_SU_PRIM_FILTER_CNTL.RECTANGLE_FILTER_DISABLE", 0x2882C, 1, 0x0, 3, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0614", "PA_SU_PRIM_FILTER_CNTL.TRIANGLE_EXPAND_ENA", 0x2882C, 1, 0x0, 4, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0615", "PA_SU_PRIM_FILTER_CNTL.LINE_EXPAND_ENA", 0x2882C, 1, 0x0, 5, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0616", "PA_SU_PRIM_FILTER_CNTL.POINT_EXPAND_ENA", 0x2882C, 1, 0x0, 6, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0617", "PA_SU_PRIM_FILTER_CNTL.RECTANGLE_EXPAND_ENA", 0x2882C, 1, 0x0, 7, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0618", "PA_SU_PRIM_FILTER_CNTL.PRIM_EXPAND_CONSTANT", 0x2882C, 1, 0x0, 8, 8),
    f!(Kind::Is(0), Need::Always, "ctx-0619", "PA_SU_PRIM_FILTER_CNTL.XMAX_RIGHT_EXCLUSION", 0x2882C, 1, 0x0, 30, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0620", "PA_SU_PRIM_FILTER_CNTL.YMAX_BOTTOM_EXCLUSION", 0x2882C, 1, 0x0, 31, 1),
    // PA_SU_SMALL_PRIM_FILTER_CNTL
    f!(Kind::Free, Need::Always, "ctx-0621", "PA_SU_SMALL_PRIM_FILTER_CNTL.SMALL_PRIM_FILTER_ENABLE", 0x28830, 1, 0x0, 0, 1),
    f!(Kind::Free, Need::Always, "ctx-0622", "PA_SU_SMALL_PRIM_FILTER_CNTL.TRIANGLE_FILTER_DISABLE", 0x28830, 1, 0x0, 1, 1),
    f!(Kind::Free, Need::Always, "ctx-0623", "PA_SU_SMALL_PRIM_FILTER_CNTL.LINE_FILTER_DISABLE", 0x28830, 1, 0x0, 2, 1),
    f!(Kind::Free, Need::Always, "ctx-0624", "PA_SU_SMALL_PRIM_FILTER_CNTL.POINT_FILTER_DISABLE", 0x28830, 1, 0x0, 3, 1),
    f!(Kind::Free, Need::Always, "ctx-0625", "PA_SU_SMALL_PRIM_FILTER_CNTL.RECTANGLE_FILTER_DISABLE", 0x28830, 1, 0x0, 4, 1),
    // PA_CL_NGG_CNTL
    f!(Kind::Free, Need::Always, "ctx-0626", "PA_CL_NGG_CNTL.VERTEX_REUSE_OFF", 0x28838, 1, 0x0, 0, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0627", "PA_CL_NGG_CNTL.INDEX_BUF_EDGE_FLAG_ENA", 0x28838, 1, 0x0, 1, 1),
    f!(Kind::Free, Need::Always, "ctx-0628", "PA_CL_NGG_CNTL.VERTEX_REUSE_DEPTH", 0x28838, 1, 0x0, 2, 8),
    // PA_SU_OVER_RASTERIZATION_CNTL
    f!(Kind::Is(0), Need::Always, "ctx-0629", "PA_SU_OVER_RASTERIZATION_CNTL.DISCARD_0_AREA_TRIANGLES", 0x2883C, 1, 0x0, 0, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0630", "PA_SU_OVER_RASTERIZATION_CNTL.DISCARD_0_AREA_LINES", 0x2883C, 1, 0x0, 1, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0631", "PA_SU_OVER_RASTERIZATION_CNTL.DISCARD_0_AREA_POINTS", 0x2883C, 1, 0x0, 2, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0632", "PA_SU_OVER_RASTERIZATION_CNTL.DISCARD_0_AREA_RECTANGLES", 0x2883C, 1, 0x0, 3, 1),
    f!(Kind::Is(0), Need::Always, "ctx-0633", "PA_SU_OVER_RASTERIZATION_CNTL.USE_PROVOKING_ZW", 0x2883C, 1, 0x0, 4, 1),
    // PA_STEREO_CNTL
    // PA_STEREO_CNTL (covpa2r): the second view of a stereo draw (PAL gfx9GraphicsPipeline.cpp: GE_STEREO_CNTL.EN_STEREO is the enable; VP_ID_OFFSET and RT_SLICE_OFFSET act only on the second view it makes). Any GE_STEREO_CNTL word but 0 is refused (`vgt_state_unproven:GE_STEREO_CNTL`), so the five fields are gated behind it. The PC way of EN_STEREO (a multiview view mask for the slices, ViewportIndex for the offset) belongs to GE_STEREO_CNTL.
    f!(Kind::Gated, Need::Always, "ctx-0634", "PA_STEREO_CNTL.STEREO_MODE", 0x28840, 1, 0x0, 1, 4),
    f!(Kind::Gated, Need::Always, "ctx-0635", "PA_STEREO_CNTL.RT_SLICE_MODE", 0x28840, 1, 0x0, 5, 3),
    f!(Kind::Gated, Need::Always, "ctx-0636", "PA_STEREO_CNTL.RT_SLICE_OFFSET", 0x28840, 1, 0x0, 8, 4),
    f!(Kind::Gated, Need::Always, "ctx-0637", "PA_STEREO_CNTL.VP_ID_MODE", 0x28840, 1, 0x0, 16, 3),
    f!(Kind::Gated, Need::Always, "ctx-0638", "PA_STEREO_CNTL.VP_ID_OFFSET", 0x28840, 1, 0x0, 19, 4),
    // PA_STATE_STEREO_X
    f!(Kind::Gated, Need::Always, "ctx-0639", "PA_STATE_STEREO_X.raw", 0x28844, 1, 0x0, 0, 32),
    // PA_CL_VRS_CNTL
    f!(Kind::Is(0), Need::Always, "ctx-0640", "PA_CL_VRS_CNTL.VERTEX_RATE_COMBINER_MODE", 0x28848, 1, 0x0, 0, 3),
    f!(Kind::Is(0), Need::Always, "ctx-0641", "PA_CL_VRS_CNTL.PRIMITIVE_RATE_COMBINER_MODE", 0x28848, 1, 0x0, 3, 3),
    // Read by `targets.rs` (`draw_fields_into`, covdbz3): 0 to 4 are named by Mesa, 5 to 7 are `vrs_htile_combiner_reserved`; with an HTILE rate present
    // a value above 0 is `vrs_unsupported`; with none the draw's rate is the one it has.
    f!(Kind::Gated, Need::Always, "ctx-0642", "PA_CL_VRS_CNTL.HTILE_RATE_COMBINER_MODE", 0x28848, 1, 0x0, 6, 3),
    f!(Kind::Is(0), Need::Always, "ctx-0643", "PA_CL_VRS_CNTL.SAMPLE_ITER_COMBINER_MODE", 0x28848, 1, 0x0, 9, 3),
    f!(Kind::Is(0), Need::Always, "ctx-0644", "PA_CL_VRS_CNTL.EXPOSE_VRS_PIXELS_MASK", 0x28848, 1, 0x0, 13, 1),
    f!(Kind::Free, Need::Always, "ctx-0645", "PA_CL_VRS_CNTL.CMASK_RATE_HINT_FORCE_ZERO", 0x28848, 1, 0x0, 14, 1),
    // PA_SC_LINE_STIPPLE
    f!(Kind::Gated, Need::Always, "ctx-0651", "PA_SC_LINE_STIPPLE.LINE_PATTERN", 0x28A0C, 1, 0x0, 0, 16),
    f!(Kind::Gated, Need::Always, "ctx-0652", "PA_SC_LINE_STIPPLE.REPEAT_COUNT", 0x28A0C, 1, 0x0, 16, 8),
    f!(Kind::Gated, Need::Always, "ctx-0653", "PA_SC_LINE_STIPPLE.PATTERN_BIT_ORDER", 0x28A0C, 1, 0x0, 28, 1),
    f!(Kind::Gated, Need::Always, "ctx-0654", "PA_SC_LINE_STIPPLE.AUTO_RESET_CNTL", 0x28A0C, 1, 0x0, 29, 2),
    // PA_SC_MODE_CNTL_0
    // MSAA_ENABLE (covpa2r): `msaa::decide` reads it for every sample count (RADV `msaa_enable`: more than one sample, or one sample at the application's location).
    f!(Kind::Gated, Need::Always, "ctx-0698", "PA_SC_MODE_CNTL_0.MSAA_ENABLE", 0x28A48, 1, 0x0, 0, 1),
    f!(Kind::Free, Need::Always, "ctx-0700", "PA_SC_MODE_CNTL_0.LINE_STIPPLE_ENABLE", 0x28A48, 1, 0x0, 2, 1),
    f!(Kind::Free, Need::Always, "ctx-0701", "PA_SC_MODE_CNTL_0.SEND_UNLIT_STILES_TO_PKR", 0x28A48, 1, 0x0, 3, 1),
    f!(Kind::Free, Need::Always, "ctx-0702", "PA_SC_MODE_CNTL_0.ALTERNATE_RBS_PER_TILE", 0x28A48, 1, 0x0, 5, 1),
    f!(Kind::Free, Need::Always, "ctx-0703", "PA_SC_MODE_CNTL_0.COARSE_TILE_STARTS_ON_EVEN_RB", 0x28A48, 1, 0x0, 6, 1),
    // PA_SC_MODE_CNTL_1
    f!(Kind::Free, Need::Always, "ctx-0704", "PA_SC_MODE_CNTL_1.WALK_SIZE", 0x28A4C, 1, 0x0, 0, 1),
    f!(Kind::Free, Need::Always, "ctx-0705", "PA_SC_MODE_CNTL_1.WALK_ALIGNMENT", 0x28A4C, 1, 0x0, 1, 1),
    f!(Kind::Free, Need::Always, "ctx-0706", "PA_SC_MODE_CNTL_1.WALK_ALIGN8_PRIM_FITS_ST", 0x28A4C, 1, 0x0, 2, 1),
    f!(Kind::Free, Need::Always, "ctx-0707", "PA_SC_MODE_CNTL_1.WALK_FENCE_ENABLE", 0x28A4C, 1, 0x0, 3, 1),
    f!(Kind::Free, Need::Always, "ctx-0708", "PA_SC_MODE_CNTL_1.WALK_FENCE_SIZE", 0x28A4C, 1, 0x0, 4, 3),
    f!(Kind::Free, Need::Always, "ctx-0709", "PA_SC_MODE_CNTL_1.SUPERTILE_WALK_ORDER_ENABLE", 0x28A4C, 1, 0x0, 7, 1),
    f!(Kind::Free, Need::Always, "ctx-0710", "PA_SC_MODE_CNTL_1.TILE_WALK_ORDER_ENABLE", 0x28A4C, 1, 0x0, 8, 1),
    f!(Kind::Free, Need::Always, "ctx-0711", "PA_SC_MODE_CNTL_1.TILE_COVER_DISABLE", 0x28A4C, 1, 0x0, 9, 1),
    f!(Kind::Free, Need::Always, "ctx-0712", "PA_SC_MODE_CNTL_1.TILE_COVER_NO_SCISSOR", 0x28A4C, 1, 0x0, 10, 1),
    // ZMM_LINE_EXTENT, ZMM_LINE_OFFSET, ZMM_RECT_EXTENT (covpa2r, best evidence: the field names, the Z min and max extent of a line or rectangle for the hierarchical Z range): RADV writes none of them and passes Vulkan's line and rectangle tests with 0 (`radv_cmd_buffer.c` PA_SC_MODE_CNTL_1); Vulkan's fragment result does not depend on early-test acceleration (fragops).
    f!(Kind::Free, Need::Always, "ctx-0713", "PA_SC_MODE_CNTL_1.ZMM_LINE_EXTENT", 0x28A4C, 1, 0x0, 11, 1),
    f!(Kind::Free, Need::Always, "ctx-0714", "PA_SC_MODE_CNTL_1.ZMM_LINE_OFFSET", 0x28A4C, 1, 0x0, 12, 1),
    f!(Kind::Free, Need::Always, "ctx-0715", "PA_SC_MODE_CNTL_1.ZMM_RECT_EXTENT", 0x28A4C, 1, 0x0, 13, 1),
    // KILL_PIX_POST_HI_Z: read by `pastate::decide` (only where EXEC_ON_HIER_FAIL is set).
    f!(Kind::Free, Need::Always, "ctx-0716", "PA_SC_MODE_CNTL_1.KILL_PIX_POST_HI_Z", 0x28A4C, 1, 0x0, 14, 1),
    // KILL_PIX_POST_DETAIL_MASK (covpa2r, best evidence): pixels whose AA mask leaves no sample are dropped before shading, which Vulkan's sample mask test does too (fragops, Sample mask test precedes fragment shading); RADV writes 0.
    f!(Kind::Free, Need::Always, "ctx-0717", "PA_SC_MODE_CNTL_1.KILL_PIX_POST_DETAIL_MASK", 0x28A4C, 1, 0x0, 15, 1),
    // PS_ITER_SAMPLE (covpa2r): one sample is one invocation whatever the bit (Vulkan, primsrast, Sample Shading: max(ceil(minSampleShading x rasterizationSamples), 1)); a multisampled draw's is `msaa::decide`'s (`msaa_ps_iter_inconsistent`). RADV writes it only for more than one iterated sample.
    f!(Kind::Free, Need::Always, "ctx-0718", "PA_SC_MODE_CNTL_1.PS_ITER_SAMPLE", 0x28A4C, 1, 0x0, 16, 1),
    f!(Kind::Free, Need::Always, "ctx-0719", "PA_SC_MODE_CNTL_1.MULTI_SHADER_ENGINE_PRIM_DISCARD_ENABLE", 0x28A4C, 1, 0x0, 17, 1),
    // MULTI_GPU_SUPERTILE_ENABLE, GPU_ID_OVERRIDE_ENABLE, GPU_ID_OVERRIDE, MULTI_GPU_PRIM_DISCARD_ENABLE (covpa2r, best evidence: the field names and PAL's counter PERF_PAPC_SU_MULTI_GPU_PRIM_FILTER_CULL): the split of one frame's work between GPUs. The engine renders on one device (a Vulkan device group of one covers the whole render area). RADV writes none (`radv_cmd_buffer.c` PA_SC_MODE_CNTL_1).
    f!(Kind::Free, Need::Always, "ctx-0720", "PA_SC_MODE_CNTL_1.MULTI_GPU_SUPERTILE_ENABLE", 0x28A4C, 1, 0x0, 18, 1),
    f!(Kind::Free, Need::Always, "ctx-0721", "PA_SC_MODE_CNTL_1.GPU_ID_OVERRIDE_ENABLE", 0x28A4C, 1, 0x0, 19, 1),
    f!(Kind::Free, Need::Always, "ctx-0722", "PA_SC_MODE_CNTL_1.GPU_ID_OVERRIDE", 0x28A4C, 1, 0x0, 20, 4),
    f!(Kind::Free, Need::Always, "ctx-0723", "PA_SC_MODE_CNTL_1.MULTI_GPU_PRIM_DISCARD_ENABLE", 0x28A4C, 1, 0x0, 24, 1),
    f!(Kind::Free, Need::Always, "ctx-0724", "PA_SC_MODE_CNTL_1.FORCE_EOV_CNTDWN_ENABLE", 0x28A4C, 1, 0x0, 25, 1),
    f!(Kind::Free, Need::Always, "ctx-0725", "PA_SC_MODE_CNTL_1.FORCE_EOV_REZ_ENABLE", 0x28A4C, 1, 0x0, 26, 1),
    // OUT_OF_ORDER_PRIMITIVE_ENABLE (bit 27): RADV sets it only for VK_AMD_rasterization_order RELAXED (`uses_out_of_order_rast`, r6c radv_cmd_buffer.c
    // 4970), which "specifies that operations for each primitive in a subpass may not occur in primitive order": Vulkan's strict order is one
    // of the orders it allows, so either value gives a result the console's own setting allows (test `pastate_tests::covpa_out_of_order_is_free`).
    f!(Kind::Free, Need::Always, "ctx-0726", "PA_SC_MODE_CNTL_1.OUT_OF_ORDER_PRIMITIVE_ENABLE", 0x28A4C, 1, 0x0, 27, 1),
    f!(Kind::Free, Need::Always, "ctx-0727", "PA_SC_MODE_CNTL_1.OUT_OF_ORDER_WATER_MARK", 0x28A4C, 1, 0x0, 28, 3),
    // PA_SC_CENTROID_PRIORITY_0
    f!(Kind::Gated, Need::Always, "ctx-0881", "PA_SC_CENTROID_PRIORITY_0.DISTANCE_0", 0x28BD4, 1, 0x0, 0, 4),
    f!(Kind::Gated, Need::Always, "ctx-0882", "PA_SC_CENTROID_PRIORITY_0.DISTANCE_1", 0x28BD4, 1, 0x0, 4, 4),
    f!(Kind::Gated, Need::Always, "ctx-0883", "PA_SC_CENTROID_PRIORITY_0.DISTANCE_2", 0x28BD4, 1, 0x0, 8, 4),
    f!(Kind::Gated, Need::Always, "ctx-0884", "PA_SC_CENTROID_PRIORITY_0.DISTANCE_3", 0x28BD4, 1, 0x0, 12, 4),
    f!(Kind::Gated, Need::Always, "ctx-0885", "PA_SC_CENTROID_PRIORITY_0.DISTANCE_4", 0x28BD4, 1, 0x0, 16, 4),
    f!(Kind::Gated, Need::Always, "ctx-0886", "PA_SC_CENTROID_PRIORITY_0.DISTANCE_5", 0x28BD4, 1, 0x0, 20, 4),
    f!(Kind::Gated, Need::Always, "ctx-0887", "PA_SC_CENTROID_PRIORITY_0.DISTANCE_6", 0x28BD4, 1, 0x0, 24, 4),
    f!(Kind::Gated, Need::Always, "ctx-0888", "PA_SC_CENTROID_PRIORITY_0.DISTANCE_7", 0x28BD4, 1, 0x0, 28, 4),
    // PA_SC_CENTROID_PRIORITY_1
    f!(Kind::Gated, Need::Always, "ctx-0889", "PA_SC_CENTROID_PRIORITY_1.DISTANCE_8", 0x28BD8, 1, 0x0, 0, 4),
    f!(Kind::Gated, Need::Always, "ctx-0890", "PA_SC_CENTROID_PRIORITY_1.DISTANCE_9", 0x28BD8, 1, 0x0, 4, 4),
    f!(Kind::Gated, Need::Always, "ctx-0891", "PA_SC_CENTROID_PRIORITY_1.DISTANCE_10", 0x28BD8, 1, 0x0, 8, 4),
    f!(Kind::Gated, Need::Always, "ctx-0892", "PA_SC_CENTROID_PRIORITY_1.DISTANCE_11", 0x28BD8, 1, 0x0, 12, 4),
    f!(Kind::Gated, Need::Always, "ctx-0893", "PA_SC_CENTROID_PRIORITY_1.DISTANCE_12", 0x28BD8, 1, 0x0, 16, 4),
    f!(Kind::Gated, Need::Always, "ctx-0894", "PA_SC_CENTROID_PRIORITY_1.DISTANCE_13", 0x28BD8, 1, 0x0, 20, 4),
    f!(Kind::Gated, Need::Always, "ctx-0895", "PA_SC_CENTROID_PRIORITY_1.DISTANCE_14", 0x28BD8, 1, 0x0, 24, 4),
    f!(Kind::Gated, Need::Always, "ctx-0896", "PA_SC_CENTROID_PRIORITY_1.DISTANCE_15", 0x28BD8, 1, 0x0, 28, 4),
    // PA_SC_LINE_CNTL
    f!(Kind::Is(0), Need::Lines, "ctx-0897", "PA_SC_LINE_CNTL.EXPAND_LINE_WIDTH", 0x28BDC, 1, 0x0, 9, 1),
    f!(Kind::Is(0), Need::Lines, "ctx-0898", "PA_SC_LINE_CNTL.LAST_PIXEL", 0x28BDC, 1, 0x0, 10, 1),
    f!(Kind::Mode, Need::Lines, "ctx-0899", "PA_SC_LINE_CNTL.PERPENDICULAR_ENDCAP_ENA", 0x28BDC, 1, 0x0, 11, 1),
    f!(Kind::Mode, Need::Lines, "ctx-0900", "PA_SC_LINE_CNTL.DX10_DIAMOND_TEST_ENA", 0x28BDC, 1, 0x0, 12, 1),
    f!(Kind::Is(0), Need::Lines, "ctx-0901", "PA_SC_LINE_CNTL.EXTRA_DX_DY_PRECISION", 0x28BDC, 1, 0x0, 13, 1),
    // PA_SC_AA_CONFIG
    f!(Kind::Gated, Need::Always, "ctx-0903", "PA_SC_AA_CONFIG.AA_MASK_CENTROID_DTMN", 0x28BE0, 1, 0x0, 4, 1),
    f!(Kind::Gated, Need::Always, "ctx-0904", "PA_SC_AA_CONFIG.MAX_SAMPLE_DIST", 0x28BE0, 1, 0x0, 13, 4),
    f!(Kind::Gated, Need::Always, "ctx-0905", "PA_SC_AA_CONFIG.MSAA_EXPOSED_SAMPLES", 0x28BE0, 1, 0x0, 20, 3),
    f!(Kind::Gated, Need::Always, "ctx-0906", "PA_SC_AA_CONFIG.DETAIL_TO_EXPOSED_MODE", 0x28BE0, 1, 0x0, 24, 2),
    f!(Kind::Is(0), Need::Always, "ctx-0907", "PA_SC_AA_CONFIG.COVERAGE_TO_SHADER_SELECT", 0x28BE0, 1, 0x0, 26, 2),
    f!(Kind::Gated, Need::Always, "ctx-0908", "PA_SC_AA_CONFIG.SAMPLE_COVERAGE_ENCODING", 0x28BE0, 1, 0x0, 28, 1),
    f!(Kind::Gated, Need::Always, "ctx-0909", "PA_SC_AA_CONFIG.COVERED_CENTROID_IS_CENTER", 0x28BE0, 1, 0x0, 29, 1),
    // PA_SU_VTX_CNTL
    f!(Kind::Free, Need::Always, "ctx-0910", "PA_SU_VTX_CNTL.PIX_CENTER", 0x28BE4, 1, 0x0, 0, 1),
    f!(Kind::Free, Need::Always, "ctx-0911", "PA_SU_VTX_CNTL.ROUND_MODE", 0x28BE4, 1, 0x0, 1, 2),
    f!(Kind::Free, Need::Always, "ctx-0912", "PA_SU_VTX_CNTL.QUANT_MODE", 0x28BE4, 1, 0x0, 3, 3),
    // PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#
    f!(Kind::Gated, Need::Always, "ctx-0917", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S0_X", 0x28BF8, 4, 0x10, 0, 4),
    f!(Kind::Gated, Need::Always, "ctx-0918", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S0_Y", 0x28BF8, 4, 0x10, 4, 4),
    f!(Kind::Gated, Need::Always, "ctx-0919", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S1_X", 0x28BF8, 4, 0x10, 8, 4),
    f!(Kind::Gated, Need::Always, "ctx-0920", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S1_Y", 0x28BF8, 4, 0x10, 12, 4),
    f!(Kind::Gated, Need::Always, "ctx-0921", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S2_X", 0x28BF8, 4, 0x10, 16, 4),
    f!(Kind::Gated, Need::Always, "ctx-0922", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S2_Y", 0x28BF8, 4, 0x10, 20, 4),
    f!(Kind::Gated, Need::Always, "ctx-0923", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S3_X", 0x28BF8, 4, 0x10, 24, 4),
    f!(Kind::Gated, Need::Always, "ctx-0924", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S3_Y", 0x28BF8, 4, 0x10, 28, 4),
    f!(Kind::Gated, Need::Always, "ctx-0925", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S4_X", 0x28BFC, 4, 0x10, 0, 4),
    f!(Kind::Gated, Need::Always, "ctx-0926", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S4_Y", 0x28BFC, 4, 0x10, 4, 4),
    f!(Kind::Gated, Need::Always, "ctx-0927", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S5_X", 0x28BFC, 4, 0x10, 8, 4),
    f!(Kind::Gated, Need::Always, "ctx-0928", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S5_Y", 0x28BFC, 4, 0x10, 12, 4),
    f!(Kind::Gated, Need::Always, "ctx-0929", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S6_X", 0x28BFC, 4, 0x10, 16, 4),
    f!(Kind::Gated, Need::Always, "ctx-0930", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S6_Y", 0x28BFC, 4, 0x10, 20, 4),
    f!(Kind::Gated, Need::Always, "ctx-0931", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S7_X", 0x28BFC, 4, 0x10, 24, 4),
    f!(Kind::Gated, Need::Always, "ctx-0932", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S7_Y", 0x28BFC, 4, 0x10, 28, 4),
    f!(Kind::Gated, Need::Always, "ctx-0933", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S8_X", 0x28C00, 4, 0x10, 0, 4),
    f!(Kind::Gated, Need::Always, "ctx-0934", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S8_Y", 0x28C00, 4, 0x10, 4, 4),
    f!(Kind::Gated, Need::Always, "ctx-0935", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S9_X", 0x28C00, 4, 0x10, 8, 4),
    f!(Kind::Gated, Need::Always, "ctx-0936", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S9_Y", 0x28C00, 4, 0x10, 12, 4),
    f!(Kind::Gated, Need::Always, "ctx-0937", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S10_X", 0x28C00, 4, 0x10, 16, 4),
    f!(Kind::Gated, Need::Always, "ctx-0938", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S10_Y", 0x28C00, 4, 0x10, 20, 4),
    f!(Kind::Gated, Need::Always, "ctx-0939", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S11_X", 0x28C00, 4, 0x10, 24, 4),
    f!(Kind::Gated, Need::Always, "ctx-0940", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S11_Y", 0x28C00, 4, 0x10, 28, 4),
    f!(Kind::Gated, Need::Always, "ctx-0941", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S12_X", 0x28C04, 4, 0x10, 0, 4),
    f!(Kind::Gated, Need::Always, "ctx-0942", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S12_Y", 0x28C04, 4, 0x10, 4, 4),
    f!(Kind::Gated, Need::Always, "ctx-0943", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S13_X", 0x28C04, 4, 0x10, 8, 4),
    f!(Kind::Gated, Need::Always, "ctx-0944", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S13_Y", 0x28C04, 4, 0x10, 12, 4),
    f!(Kind::Gated, Need::Always, "ctx-0945", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S14_X", 0x28C04, 4, 0x10, 16, 4),
    f!(Kind::Gated, Need::Always, "ctx-0946", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S14_Y", 0x28C04, 4, 0x10, 20, 4),
    f!(Kind::Gated, Need::Always, "ctx-0947", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S15_X", 0x28C04, 4, 0x10, 24, 4),
    f!(Kind::Gated, Need::Always, "ctx-0948", "PA_SC_AA_SAMPLE_LOCS_PIXEL_X#Y#_#.S15_Y", 0x28C04, 4, 0x10, 28, 4),
    // PA_SC_SHADER_CONTROL
    f!(Kind::Free, Need::Always, "ctx-0953", "PA_SC_SHADER_CONTROL.REALIGN_DQUADS_AFTER_N_WAVES", 0x28C40, 1, 0x0, 0, 2),
    f!(Kind::Free, Need::Always, "ctx-0954", "PA_SC_SHADER_CONTROL.LOAD_COLLISION_WAVEID", 0x28C40, 1, 0x0, 2, 1),
    f!(Kind::Free, Need::Always, "ctx-0955", "PA_SC_SHADER_CONTROL.LOAD_INTRAWAVE_COLLISION", 0x28C40, 1, 0x0, 3, 1),
    f!(Kind::Free, Need::Always, "ctx-0956", "PA_SC_SHADER_CONTROL.WAVE_BREAK_REGION_SIZE", 0x28C40, 1, 0x0, 5, 2),
    // PA_SC_BINNER_CNTL_0
    f!(Kind::Free, Need::Always, "ctx-0957", "PA_SC_BINNER_CNTL_0.BINNING_MODE", 0x28C44, 1, 0x0, 0, 2),
    f!(Kind::Free, Need::Always, "ctx-0958", "PA_SC_BINNER_CNTL_0.BIN_SIZE_X", 0x28C44, 1, 0x0, 2, 1),
    f!(Kind::Free, Need::Always, "ctx-0959", "PA_SC_BINNER_CNTL_0.BIN_SIZE_Y", 0x28C44, 1, 0x0, 3, 1),
    f!(Kind::Free, Need::Always, "ctx-0960", "PA_SC_BINNER_CNTL_0.BIN_SIZE_X_EXTEND", 0x28C44, 1, 0x0, 4, 3),
    f!(Kind::Free, Need::Always, "ctx-0961", "PA_SC_BINNER_CNTL_0.BIN_SIZE_Y_EXTEND", 0x28C44, 1, 0x0, 7, 3),
    f!(Kind::Free, Need::Always, "ctx-0962", "PA_SC_BINNER_CNTL_0.CONTEXT_STATES_PER_BIN", 0x28C44, 1, 0x0, 10, 3),
    f!(Kind::Free, Need::Always, "ctx-0963", "PA_SC_BINNER_CNTL_0.PERSISTENT_STATES_PER_BIN", 0x28C44, 1, 0x0, 13, 5),
    f!(Kind::Free, Need::Always, "ctx-0964", "PA_SC_BINNER_CNTL_0.DISABLE_START_OF_PRIM", 0x28C44, 1, 0x0, 18, 1),
    f!(Kind::Free, Need::Always, "ctx-0965", "PA_SC_BINNER_CNTL_0.FPOVS_PER_BATCH", 0x28C44, 1, 0x0, 19, 8),
    f!(Kind::Free, Need::Always, "ctx-0966", "PA_SC_BINNER_CNTL_0.OPTIMAL_BIN_SELECTION", 0x28C44, 1, 0x0, 27, 1),
    f!(Kind::Free, Need::Always, "ctx-0967", "PA_SC_BINNER_CNTL_0.FLUSH_ON_BINNING_TRANSITION", 0x28C44, 1, 0x0, 28, 1),
    // BIN_MAPPING_MODE (bits 30:29, covpa2r): NONE 0, RTA_INDEX 1 and POPS 2 are how the binner orders its bins (scheduling; Vulkan's rasterization order result and
    // its fragment shader interlock hold without it: RADV never sets the field, `radv_cmd_buffer.c` binner words and POPS); 3 has no name in the register database
    // (`gfx103.json`) and is refused by `pastate::decide` as `binner_mapping_undefined`. Read by `pastate::decide`.
    f!(Kind::Free, Need::Always, "ctx-0968", "PA_SC_BINNER_CNTL_0.BIN_MAPPING_MODE", 0x28C44, 1, 0x0, 29, 2),
    // PA_SC_BINNER_CNTL_1
    f!(Kind::Free, Need::Always, "ctx-0969", "PA_SC_BINNER_CNTL_1.MAX_ALLOC_COUNT", 0x28C48, 1, 0x0, 0, 16),
    f!(Kind::Free, Need::Always, "ctx-0970", "PA_SC_BINNER_CNTL_1.MAX_PRIM_PER_BATCH", 0x28C48, 1, 0x0, 16, 16),
    // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL: the two enables and the three overrides (ctx-0971, 0973, 0986..0988) are read by `pastate::conservative`
    // (Vulkan's conservative rasterization mode, or `conservative_word_unsourced`), not by this table; so is the stipple enable (ctx-0700) by
    // `pastate::line_stipple`.
    f!(Kind::Free, Need::Always, "ctx-0971", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.OVER_RAST_ENABLE", 0x28C4C, 1, 0x0, 0, 1),
    f!(Kind::Gated, Need::Always, "ctx-0972", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.OVER_RAST_SAMPLE_SELECT", 0x28C4C, 1, 0x0, 1, 4),
    f!(Kind::Free, Need::Always, "ctx-0973", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.UNDER_RAST_ENABLE", 0x28C4C, 1, 0x0, 5, 1),
    f!(Kind::Gated, Need::Always, "ctx-0974", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.UNDER_RAST_SAMPLE_SELECT", 0x28C4C, 1, 0x0, 6, 4),
    f!(Kind::Gated, Need::Always, "ctx-0975", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.PBB_UNCERTAINTY_REGION_ENABLE", 0x28C4C, 1, 0x0, 10, 1),
    f!(Kind::Gated, Need::Always, "ctx-0976", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.ZMM_TRI_EXTENT", 0x28C4C, 1, 0x0, 11, 1),
    f!(Kind::Gated, Need::Always, "ctx-0977", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.ZMM_TRI_OFFSET", 0x28C4C, 1, 0x0, 12, 1),
    f!(Kind::Gated, Need::Always, "ctx-0978", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.OVERRIDE_OVER_RAST_INNER_TO_NORMAL", 0x28C4C, 1, 0x0, 13, 1),
    f!(Kind::Gated, Need::Always, "ctx-0979", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.OVERRIDE_UNDER_RAST_INNER_TO_NORMAL", 0x28C4C, 1, 0x0, 14, 1),
    f!(Kind::Gated, Need::Always, "ctx-0980", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.DEGENERATE_OVERRIDE_INNER_TO_NORMAL_DISABLE", 0x28C4C, 1, 0x0, 15, 1),
    f!(Kind::Gated, Need::Always, "ctx-0981", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.UNCERTAINTY_REGION_MODE", 0x28C4C, 1, 0x0, 16, 2),
    f!(Kind::Gated, Need::Always, "ctx-0982", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.OUTER_UNCERTAINTY_EDGERULE_OVERRIDE", 0x28C4C, 1, 0x0, 18, 1),
    f!(Kind::Gated, Need::Always, "ctx-0983", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.INNER_UNCERTAINTY_EDGERULE_OVERRIDE", 0x28C4C, 1, 0x0, 19, 1),
    // NULL_SQUAD_AA_MASK_ENABLE (covpa2r, best evidence): RADV writes 1 for its off form and the console's clear state is 0; the field is no more than the null primitive's AA mask. Read by `pastate::conservative`, which takes both values in the off form and matches the two on words exactly.
    f!(Kind::Free, Need::Always, "ctx-0984", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.NULL_SQUAD_AA_MASK_ENABLE", 0x28C4C, 1, 0x0, 20, 1),
    // COVERAGE_AA_MASK_ENABLE: read by `pastate::conservative` (bit 21 stays `conservative_word_unsourced`: no AMD-authored code writes it).
    f!(Kind::Free, Need::Always, "ctx-0985", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.COVERAGE_AA_MASK_ENABLE", 0x28C4C, 1, 0x0, 21, 1),
    f!(Kind::Free, Need::Always, "ctx-0986", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.PREZ_AA_MASK_ENABLE", 0x28C4C, 1, 0x0, 22, 1),
    f!(Kind::Free, Need::Always, "ctx-0987", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.POSTZ_AA_MASK_ENABLE", 0x28C4C, 1, 0x0, 23, 1),
    f!(Kind::Free, Need::Always, "ctx-0988", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.CENTROID_SAMPLE_OVERRIDE", 0x28C4C, 1, 0x0, 24, 1),
    f!(Kind::Gated, Need::Always, "ctx-0989", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.UNCERTAINTY_REGION_MULT", 0x28C4C, 1, 0x0, 25, 2),
    f!(Kind::Gated, Need::Always, "ctx-0990", "PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.UNCERTAINTY_REGION_PBB_MULT", 0x28C4C, 1, 0x0, 27, 2),
    // PA_SC_NGG_MODE_CNTL
    f!(Kind::Free, Need::Always, "ctx-0991", "PA_SC_NGG_MODE_CNTL.MAX_DEALLOCS_IN_WAVE", 0x28C50, 1, 0x0, 0, 11),
    f!(Kind::Free, Need::Always, "ctx-0992", "PA_SC_NGG_MODE_CNTL.MAX_FPOVS_IN_WAVE", 0x28C50, 1, 0x0, 16, 8),
    // The registers Mesa's gfx10.json names and gfx103.json does not (rows ctx-1072..1085: names and bit positions from
    // gfx10.json), none of them on the console's layout (gfx103):
    // PA_SC_RIGHT_VERT_GRID, PA_SC_LEFT_VERT_GRID, PA_SC_HORIZ_GRID (the quarter-pixel grid fields, every 8-bit value) and
    // PA_CL_OBJPRIM_ID_CNTL. A register that does not exist there decides nothing: every value is accepted and a nonzero one is counted
    // by the draw (`gfx10_only_register`), never refused.
    // PA_SC_RIGHT_VERT_GRID
    f!(Kind::Free, Need::Always, "ctx-1072", "PA_SC_RIGHT_VERT_GRID.LEFT_QTR", 0x283A0, 1, 0x0, 0, 8),
    f!(Kind::Free, Need::Always, "ctx-1073", "PA_SC_RIGHT_VERT_GRID.LEFT_HALF", 0x283A0, 1, 0x0, 8, 8),
    f!(Kind::Free, Need::Always, "ctx-1074", "PA_SC_RIGHT_VERT_GRID.RIGHT_HALF", 0x283A0, 1, 0x0, 16, 8),
    f!(Kind::Free, Need::Always, "ctx-1075", "PA_SC_RIGHT_VERT_GRID.RIGHT_QTR", 0x283A0, 1, 0x0, 24, 8),
    // PA_SC_LEFT_VERT_GRID
    f!(Kind::Free, Need::Always, "ctx-1076", "PA_SC_LEFT_VERT_GRID.LEFT_QTR", 0x283A4, 1, 0x0, 0, 8),
    f!(Kind::Free, Need::Always, "ctx-1077", "PA_SC_LEFT_VERT_GRID.LEFT_HALF", 0x283A4, 1, 0x0, 8, 8),
    f!(Kind::Free, Need::Always, "ctx-1078", "PA_SC_LEFT_VERT_GRID.RIGHT_HALF", 0x283A4, 1, 0x0, 16, 8),
    f!(Kind::Free, Need::Always, "ctx-1079", "PA_SC_LEFT_VERT_GRID.RIGHT_QTR", 0x283A4, 1, 0x0, 24, 8),
    // PA_SC_HORIZ_GRID
    f!(Kind::Free, Need::Always, "ctx-1080", "PA_SC_HORIZ_GRID.TOP_QTR", 0x283A8, 1, 0x0, 0, 8),
    f!(Kind::Free, Need::Always, "ctx-1081", "PA_SC_HORIZ_GRID.TOP_HALF", 0x283A8, 1, 0x0, 8, 8),
    f!(Kind::Free, Need::Always, "ctx-1082", "PA_SC_HORIZ_GRID.BOT_HALF", 0x283A8, 1, 0x0, 16, 8),
    f!(Kind::Free, Need::Always, "ctx-1083", "PA_SC_HORIZ_GRID.BOT_QTR", 0x283A8, 1, 0x0, 24, 8),
    // PA_CL_OBJPRIM_ID_CNTL
    f!(Kind::Free, Need::Always, "ctx-1084", "PA_CL_OBJPRIM_ID_CNTL.OBJ_ID_SEL", 0x28834, 1, 0x0, 0, 1),
    f!(Kind::Free, Need::Always, "ctx-1085", "PA_CL_OBJPRIM_ID_CNTL.ADD_PIPED_PRIM_ID", 0x28834, 1, 0x0, 1, 1),
    // The five fields only Mesa's gfx10.json names inside registers the console's layout (gfx103) has (rows ctx-1086 to ctx-1090, list R27, coverage
    // lint G398). Common source: gfx103.json and AMD's own Linux gc_10_3_0_sh_mask.h name no field at any of these bits (they are reserved there), so the
    // console's layout gives each no meaning; the register layer (`regs/regdisp`, test `covpa_the_gfx10_only_bits_are_counted_when_set_and_never_refused`)
    // already counts a write that sets one (`register_layout_one_table:<address>`), keeps its value and never refuses it. Each row is `Free` and not read:
    // no Vulkan state exists for it and RADV (`radv_shader_graphics.c` lines 244 to 255, `radv_cmd_buffer.c` lines 14264 to 14297) and radeonsi
    // (`si_state_shaders.cpp` lines 985 to 993) both write the registers without these bits and pass Vulkan's tests, so a draw with the bit 0 or 1 is the same
    // Vulkan draw. Every value (0 and 1) of each is tested (`n20nc_the_gfx10_named_context_bits_are_free_rows`).
    // ctx-1086 PA_CL_VS_OUT_CNTL.USE_VTX_SHD_OBJPRIM_ID (0x2881C bit 26): the vertex stage's exported object and primitive id. Vulkan has no vertex stage output of
    // a primitive id (a fragment stage's `PrimitiveId` input is the primitive's own index; only a mesh stage writes one), so a draw with the bit set takes the
    // primitive's own index; a pixel program that reads a primitive id the vertex program wrote is the translator's business (the pixel stage's input
    // declaration), not a draw state. Seen: value 0 in every vertex program of the saves (coverage row, written 18478 times with 0).
    f!(Kind::Free, Need::Always, "ctx-1086", "PA_CL_VS_OUT_CNTL.USE_VTX_SHD_OBJPRIM_ID", 0x2881C, 1, 0x0, 26, 1),
    // ctx-1087 PA_SC_MODE_CNTL_0.SCALE_LINE_WIDTH_PAD (0x28A48 bit 4): a pad of the scan converter's line width scale. The engine's line width is
    // PA_SU_LINE_CNTL.WIDTH through `line_width`, and RADV writes PA_SC_MODE_CNTL_0 with ALTERNATE_RBS_PER_TILE, VPORT_SCISSOR_ENABLE, LINE_STIPPLE_ENABLE
    // and MSAA_ENABLE only, on every chip (best evidence: the field name and RADV's write; no AMD text defines the pad).
    f!(Kind::Free, Need::Always, "ctx-1087", "PA_SC_MODE_CNTL_0.SCALE_LINE_WIDTH_PAD", 0x28A48, 1, 0x0, 4, 1),
    // ctx-1088 PA_SC_TILE_STEERING_OVERRIDE.DISABLE_SRBSL_DB_OPTIMIZED_PACKING (0x2835C bit 8): a render backend and depth block packing choice, in the register whose other
    // fields are the card's layout (ctx-0225 to ctx-0230, `Free` as the layout of the card). Its row is in the coverage list as ctx-1088 and was not on the
    // lane's list; it is the same family and the same rule, so it is taken here.
    f!(Kind::Free, Need::Always, "ctx-1088", "PA_SC_TILE_STEERING_OVERRIDE.DISABLE_SRBSL_DB_OPTIMIZED_PACKING", 0x2835C, 1, 0x0, 8, 1),
    // ctx-1089 PA_SU_SMALL_PRIM_FILTER_CNTL.SC_1XMSAA_COMPATIBLE_DISABLE (0x28830 bit 6) and ctx-1090 .SRBSL_ENABLE (bit 5): the small primitive filter's
    // neighbours, a scan converter compatibility mode for one sample draws and the render backend packing enable the field above names. The console's own
    // clear state for the register is 0x21 (`hle/libs/agc_defaults.rs` line 43, `regvalid_clear_values.rs` line 534), which sets SRBSL_ENABLE (bit 5) with
    // SMALL_PRIM_FILTER_ENABLE, so the first draw of every queue holds ctx-1090 = 1 and it must be taken: it is (the test words of
    // `the_console_words_of_the_saves_are_all_accepted` hold 0x28830 = 0x21). The small primitive filter's own reason (`Free` group above) applies to the
    // register: it drops only primitives that cover no sample.
    f!(Kind::Free, Need::Always, "ctx-1089", "PA_SU_SMALL_PRIM_FILTER_CNTL.SC_1XMSAA_COMPATIBLE_DISABLE", 0x28830, 1, 0x0, 6, 1),
    f!(Kind::Free, Need::Always, "ctx-1090", "PA_SU_SMALL_PRIM_FILTER_CNTL.SRBSL_ENABLE", 0x28830, 1, 0x0, 5, 1),
];

/// The Vulkan-expressible form of the registers the fields above stand for, per register: the bits that must hold `want`
/// (`Kind::Is`), for the draws that read them. Built once.
#[derive(Clone, Copy, Debug)]
struct Check {
    addr: u32,
    mask: u32,
    want: u32,
    when: Need,
}

fn checks() -> &'static [Check] {
    static CHECKS: std::sync::OnceLock<Vec<Check>> = std::sync::OnceLock::new();
    CHECKS.get_or_init(|| {
        let mut v: Vec<Check> = Vec::new();
        for f in FIELDS {
            let Kind::Is(want) = f.kind else { continue };
            let mask = (if f.bits >= 32 { !0 } else { (1u32 << f.bits) - 1 }) << f.lo;
            match v.iter_mut().find(|c| c.addr == f.addr && c.when == f.when) {
                Some(c) => {
                    c.mask |= mask;
                    c.want |= want << f.lo;
                }
                None => v.push(Check { addr: f.addr, mask, want: want << f.lo, when: f.when }),
            }
        }
        v
    })
}

/// The refusal of the first field of register `addr` that does not hold its value in `word` (only reached on a refusal), leaving out the
/// bits of `skip` (the fields a multisampled draw's `msaa::decide` decides).
fn first_bad(addr: u32, when: Need, word: u32, skip: u32) -> &'static str {
    bad_raster_fields(addr, when, word, skip).next().unwrap_or(refusal::RASTER_STATE)
}

fn bad_raster_fields(addr: u32, when: Need, word: u32, skip: u32) -> impl Iterator<Item = &'static str> {
    FIELDS.iter().filter_map(move |f| {
        let Kind::Is(want) = f.kind else { return None };
        let m = if f.bits >= 32 { !0 } else { (1u32 << f.bits) - 1 };
        (f.addr == addr && f.when == when && (word >> f.lo) & m != want && (m << f.lo) & !skip != 0).then_some(f.refusal)
    })
}

/// The window offset (PA_SC_WINDOW_OFFSET, X in bits 0..15 and Y in bits 16..31) moves the scissor of every scissor register that
/// does not disable it (WINDOW_OFFSET_DISABLE, bit 31 of the register's TL word: the window scissor 0x28204, the generic scissor
/// 0x28240 and the viewport scissor 0 at 0x28250, which a draw takes only with PA_SC_MODE_CNTL_0.VPORT_SCISSOR_ENABLE, bit 1).
/// The engine's scissor is the rectangle as written (`scissor_of` masks the bit off), so a nonzero offset that one of the scissors
/// takes has no Vulkan state here and is refused. The offset that the vertices take (PA_SU_SC_MODE_CNTL.VTX_WINDOW_OFFSET_ENABLE)
/// is `assembly`'s.
fn window_offset(regs: &Regs) -> Result<(), &'static str> {
    if ctx(regs, 0x28200) == 0 {
        return Ok(());
    }
    let takes = |tl: u32| tl >> 31 == 0;
    let vport = ctx(regs, 0x28A48) & 2 != 0;
    if takes(ctx(regs, 0x28204)) || takes(ctx(regs, 0x28240)) || (vport && takes(ctx(regs, 0x28250))) {
        return Err(refusal::WINDOW_OFFSET);
    }
    Ok(())
}

/// The guard band (PA_CL_GB_VERT_CLIP_ADJ, VERT_DISC_ADJ, HORZ_CLIP_ADJ, HORZ_DISC_ADJ, f32): the factors of the clip and discard
/// bands the clipper keeps around the viewport's extent. A factor of at least 1 keeps the viewport's whole extent (the clip
/// volume the Vulkan specification clips to, primitive clipping), so no primitive that reaches the viewport is clipped away or
/// discarded; a factor below 1, or one that is not a number, would cut geometry inside the viewport. Refused by name.
fn guard_band(regs: &Regs) -> Result<(), &'static str> {
    for a in [0x28BE8, 0x28BEC, 0x28BF0, 0x28BF4] {
        let v = f32::from_bits(ctx(regs, a));
        if !(v >= 1.0) || !v.is_finite() {
            return Err(refusal::GUARD_BAND);
        }
    }
    Ok(())
}

/// Whether the draw's scissor reaches outside the viewport rectangle, as a hole of the draw (`refusal::SCISSOR_BEYOND_VIEWPORT`).
///
/// Vulkan's primitive clipping keeps a primitive inside the clip volume, whose x and y planes the viewport transform maps to the
/// edges of the viewport (the Vulkan specification, Primitive Clipping and Controlling the Viewport), so a fragment outside the
/// viewport rectangle does not exist whatever the scissor says; the scissor test only removes samples from the rest. The console
/// clips at the guard band (PA_CL_GB_*_CLIP_ADJ, `guard_band`: a factor of at least 1 of the viewport's extent), which can keep
/// geometry outside the viewport rectangle, and the scissor is then the only edge: the pixels between the viewport and the scissor
/// are drawn there and not in Vulkan. Both agree for every geometry exactly when the scissor, clamped to the framebuffer `area`
/// (`scissor_of`), lies inside the viewport rectangle; when it does not, whether they differ depends on the vertices, which no
/// register tells (and Vulkan has no state that widens its clip volume), so the draw is made and the hole is named.
///
/// The viewport rectangle is x, y, width, height of `viewport` (a negative height or width is the flipped rectangle). A viewport
/// the transform bits do not make is `viewport`'s refusal, not read here. An empty scissor draws nothing: no hole.
///
/// Cost (CPU, per drawn draw, once): ten register loads, four f32 operations, `scissor_of` over four rectangles and four
/// compares; no allocation, no GPU work.
pub fn scissor_beyond_viewport(regs: &Regs, area: (u32, u32)) -> bool {
    scissor_beyond_viewport_n(regs, area, 0)
}

/// `scissor_beyond_viewport` for viewport `n` (its transform words and its own viewport scissor, PA_SC_VPORT_SCISSOR_n at 0x28250 + 8 n): the
/// draws that write a viewport index test the sixteen. A slot that was never programmed (`viewport_unprogrammed`) is no viewport: no hole of its
/// own (its own hole is `refusal::VS_OUT_VIEWPORT_SLOT`). Same cost per viewport.
pub fn scissor_beyond_viewport_n(regs: &Regs, area: (u32, u32), n: u32) -> bool {
    use super::pastate as pa;
    // The viewport and the scissor as the draw has them (`pastate::geometry`: the transform enables, the half pixel, the vertex window offset; the
    // window offset of the scissors, the guard band): a draw that rasterizes nothing has no hole.
    let g = pa::geometry(regs, n, area, || pa::plain_triangles(regs));
    if g.vte & 0x3F != 0x3F || g.vte & 0x300 != 0 || g.discard.is_some() {
        return false;
    }
    if viewport_unprogrammed(viewport_words(regs, n)) {
        return false;
    }
    let [xs, xo, ys, yo] = [g.words[0], g.words[1], g.words[2], g.words[3]].map(f32::from_bits);
    let (rects, vport) = super::targets::scissor_words_at(regs, n);
    let rect = pa::shifted([(xo - xs).to_bits(), (yo - ys).to_bits(), (2.0 * xs).to_bits(), (2.0 * ys).to_bits(), 0, 0], g.shift);
    let scissor = pa::band_scissor(pa::window_scissor(rects, vport, area, pa::window_offset(regs)), rect, pa::guard_band(regs, false).unwrap_or_default());
    scissor_exceeds(scissor, [f32::from_bits(rect[0]), f32::from_bits(rect[1]), f32::from_bits(rect[2]), f32::from_bits(rect[3])])
}

/// `scissor_beyond_viewport` over the two rectangles: `scissor` is x0, y0, x1, y1 in pixels and `rect` the viewport's x, y,
/// width, height. Pure.
pub fn scissor_exceeds(scissor: (i32, i32, i32, i32), rect: [f32; 4]) -> bool {
    let (x0, y0, x1, y1) = scissor;
    if x1 <= x0 || y1 <= y0 {
        return false;
    }
    let [x, y, w, h] = rect;
    let (vx0, vx1) = (x.min(x + w), x.max(x + w));
    let (vy0, vy1) = (y.min(y + h), y.max(y + h));
    // (A comparison with a NaN is false: `!(inside)` is true, so a viewport that is not a rectangle is a hole.)
    !(vx0 <= x0 as f32 && x1 as f32 <= vx1 && vy0 <= y0 as f32 && y1 as f32 <= vy1)
}

/// The raster state registers of the coverage rows `FIELDS` names and the two words above. Every field of `Kind::Is` holds its
/// value or the draw is refused by name; `Free` and `Gated` fields are not read. Cost (CPU, per draw): one pass over the
/// `Check` list (about twenty registers, five of them only for line or point draws): a load, an exclusive or and a mask each,
/// plus the window offset word and the four guard band words; no allocation, no GPU work, nothing recorded.
pub fn raster_registers(regs: &Regs, lines: bool, points: bool) -> Result<(), &'static str> {
    raster_registers_ms(regs, lines, points, false)
}

/// `raster_registers` for a draw of `msaa` (more than one sample, `msaa::decide`): PA_SC_MODE_CNTL_0.MSAA_ENABLE (bit 0, row ctx-0698) and
/// PA_SC_MODE_CNTL_1.PS_ITER_SAMPLE (bit 16, row ctx-0718) are the multisample state's own, decided there for every count (`msaa::decide`,
/// `PS_ITER_INCONSISTENT`), and neither is in the table (covpa2r), so the draw's count changes nothing here. Same cost.
pub fn raster_registers_ms(regs: &Regs, lines: bool, points: bool, msaa: bool) -> Result<(), &'static str> {
    admit_raster_registers_ms(&mut rdna::seal::Evaluation::off(), regs, lines, points, msaa, Handled::NONE)
}

/// The two raster state checks that a rule of `pastate` (the covpa2v pass) takes over for a draw: the window offset (`pastate::window_scissor` and the
/// vertex offset of the viewport) and the guard band (`pastate::guard_band`, with its own named refusals, asked at this check's place). A check taken
/// over is not made here; the sealed predicate keeps both of its branches (the seal fixtures pass `Handled::NONE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Handled {
    pub window_offset: bool,
    pub guard_band: bool,
}

impl Handled {
    /// Neither: the checks as they were.
    pub const NONE: Handled = Handled { window_offset: false, guard_band: false };
    /// What the draw path hands the predicate: both are `pastate`'s.
    pub const PASS_TWO: Handled = Handled { window_offset: true, guard_band: true };
}

#[inline]
pub(super) fn admit_raster_registers_ms<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, lines: bool, points: bool, msaa: bool, handled: Handled,
) -> Result<(), &'static str> {
    let result = raster_registers_ms_predicate(evaluation, regs, lines, points, msaa, handled);
    rdna::consume_decision!(P, evaluation, "draw.state.raster_registers.consume", result)
}

/// `raster_registers_ms` with the checks `handled` names left to `pastate`.
pub fn raster_registers_handled(regs: &Regs, lines: bool, points: bool, msaa: bool, handled: Handled) -> Result<(), &'static str> {
    admit_raster_registers_ms(&mut rdna::seal::Evaluation::off(), regs, lines, points, msaa, handled)
}

#[inline]
fn raster_registers_ms_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, lines: bool, points: bool, msaa: bool, handled: Handled,
) -> Result<(), &'static str> {
    for c in checks() {
        let read = match c.when {
            Need::Always => true,
            Need::Lines => lines,
            Need::Points => points,
            Need::LinearInputs => super::pastate::linear_inputs(ctx(regs, super::pastate::SPI_PS_INPUT_ENA)),
        };
        if read {
            let word = ctx(regs, c.addr);
            let skip = raster_skip(msaa, c.addr);
            if (word ^ c.want) & c.mask & !skip != 0 {
                return rdna::decide!(P, evaluation, "draw.state.raster_registers.register", Err(first_bad(c.addr, c.when, word, skip)));
            }
        }
    }
    if let Err(name) = if handled.window_offset { Ok(()) } else { window_offset(regs) } {
        return rdna::decide!(P, evaluation, "draw.state.raster_registers.window_offset", Err(name));
    }
    match if handled.guard_band { Ok(()) } else { guard_band(regs) } {
        Ok(()) => rdna::decide!(P, evaluation, "draw.state.raster_registers.admitted", Ok(())),
        Err(name) => rdna::decide!(P, evaluation, "draw.state.raster_registers.guard_band", Err(name)),
    }
}

fn raster_skip(_msaa: bool, _address: u32) -> u32 {
    // No field is left out for a multisampled draw any more: MSAA_ENABLE is `Gated` and PS_ITER_SAMPLE `Free` (covpa2r), both `msaa::decide`'s.
    0
}

pub(super) fn observe_raster(regs: &Regs, lines: Option<bool>, points: Option<bool>, msaa: bool, handled: Handled, evidence: &mut super::issue::allwhy::Evidence) {
    for c in checks() {
        let need = match c.when {
            Need::Always => Some(true),
            Need::Lines => lines,
            Need::Points => points,
            Need::LinearInputs => Some(super::pastate::linear_inputs(ctx(regs, super::pastate::SPI_PS_INPUT_ENA))),
        };
        if need.is_none() {
            evidence.unevaluated(format!("raster_field:{:#x}:primitive", c.addr));
        }
        if need != Some(true) {
            continue;
        }
        let word = ctx(regs, c.addr);
        let skip = raster_skip(msaa, c.addr);
        if (word ^ c.want) & c.mask & !skip != 0 {
            for name in bad_raster_fields(c.addr, c.when, word, skip) {
                evidence.failure(name);
            }
        }
    }
    for check in [if handled.window_offset { Ok(()) } else { window_offset(regs) }, if handled.guard_band { Ok(()) } else { guard_band(regs) }] {
        if let Err(name) = check { evidence.failure(name); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::direct::part::POINT_SIZE_VERTEX;
    use crate::gpu::native_frame::regs::Space;
    use vk::CompareOp as C;
    use vk::StencilOp as S;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    #[test]
    fn every_primitive_type_is_a_topology_a_rectangle_or_a_named_refusal() {
        use vk::PrimitiveTopology as P;
        let ok = [(1, P::POINT_LIST), (2, P::LINE_LIST), (3, P::LINE_STRIP), (4, P::TRIANGLE_LIST), (5, P::TRIANGLE_FAN), (6, P::TRIANGLE_STRIP)];
        for (p, t) in ok {
            assert_eq!(primitive(p), Ok(Prim::Topology(t)), "type {p}");
        }
        assert_eq!(primitive(7), Ok(Prim::Rect));
        assert_eq!(primitive(17), Ok(Prim::Rect));
        assert_eq!(primitive(18), Ok(Prim::LineLoop));
        let named = [
            (0, refusal::PRIMITIVE_NONE),
            (8, refusal::PRIMITIVE_UNDEFINED),
            (9, refusal::PRIMITIVE_PATCH),
            (10, refusal::PRIMITIVE_ADJACENCY),
            (13, refusal::PRIMITIVE_ADJACENCY),
            (14, refusal::PRIMITIVE_UNDEFINED),
            (15, refusal::PRIMITIVE_UNDEFINED),
            (16, refusal::PRIMITIVE_TRI_WFLAGS),
            (19, refusal::PRIMITIVE_QUAD),
            (20, refusal::PRIMITIVE_QUAD),
            (21, refusal::PRIMITIVE_POLYGON),
            (22, refusal::PRIMITIVE_UNDEFINED),
            (63, refusal::PRIMITIVE_UNDEFINED),
            (64, refusal::PRIMITIVE_UNDEFINED),
        ];
        for (p, n) in named {
            assert_eq!(primitive(p), Err(n), "type {p}");
        }
    }
    #[test]
    fn patch_primitive_is_taken_only_in_the_tess_set() {
        use vk::PrimitiveTopology as P;
        assert_eq!(primitive_in(true, 9), Ok(Prim::Topology(P::PATCH_LIST)));
        // Every other set keeps the refusal, and every other type is `primitive`'s answer in both.
        assert_eq!(primitive_in(false, 9), Err(refusal::PRIMITIVE_PATCH));
        for p in (0..70).filter(|&p| p != 9) {
            assert_eq!(primitive_in(true, p), primitive(p), "type {p}");
            assert_eq!(primitive_in(false, p), primitive(p), "type {p}");
        }
    }

    #[test]
    fn restart_mode_is_the_compare_of_the_reset_word_at_each_index_width() {
        // Mesa radv_emit_primitive_restart: with MATCH_ALL_BITS clear only the index type's bytes are compared, set all 32 bits are.
        for (width, ones) in [(1u64, 0xFFu32), (2, 0xFFFF), (4, u32::MAX)] {
            assert_eq!(index_ones(width), ones);
            for word in [0, 1, ones - 1, ones, 0x1234_0000 | ones, 0x1234_0000 | (ones - 1), u32::MAX, u32::MAX - 1, ones.wrapping_add(1)] {
                // RESET_EN clear: nothing is compared, MATCH_ALL_BITS or not.
                for en in [0, 2] {
                    assert_eq!(restart_mode(en, word, width), Restart::Off, "en {en} word {word:#x} width {width}");
                    assert!(!restart_enabled(en, word, width, true));
                }
                let narrow = if word & ones == ones { Restart::AllOnes } else { Restart::Custom };
                assert_eq!(restart_mode(1, word, width), narrow, "word {word:#x} width {width}");
                let wide = if word == ones { Restart::AllOnes } else if word > ones { Restart::Off } else { Restart::Custom };
                assert_eq!(restart_mode(3, word, width), wide, "match all, word {word:#x} width {width}");
                assert_eq!(restart_enabled(1, word, width, true), true);
                assert_eq!(restart_enabled(1, word, width, false), false);
                assert_eq!(restart_enabled(3, word, width, true), wide != Restart::Off);
            }
        }
        // The widths of the VGT_INDEX_TYPE encodings: 16-bit, 32-bit, 8-bit, and the undefined 3 (refused before the draw issues).
        assert_eq!([0, 1, 2, 3].map(index_width_of), [2, 4, 1, 2]);
        assert_eq!(index_width_of(1 << 14 | 1), 4);
    }

    #[test]
    fn restart_is_the_reset_bit_of_an_indexed_draw() {
        // The bit decides, not the topology (a list needs the device's feature, which `State::validate` checks: see `a_list_restart_is_the_devices`).
        assert!(restart(1, true));
        assert!(!restart(0, true));
        assert!(!restart(1, false));
        // Only bit 0 is RESET_EN.
        assert!(!restart(0xFFFF_FFFE, true));
    }

    /// DB_STENCIL_CONTROL word with the same three operations on both faces.
    fn sctl(fail: u32, pass: u32, zfail: u32) -> u32 {
        let f = fail | (pass << 4) | (zfail << 8);
        f | (f << 12)
    }

    #[test]
    fn a_stencil_face_maps_every_operation_the_table_defines() {
        // Every operation of the enum on the pass slot of a face that compares LESS: the defined ones map, ONES maps with its own
        // reference (below), the logic operations are named.
        let want = [
            (0, Ok(S::KEEP)),
            (1, Ok(S::ZERO)),
            (3, Ok(S::REPLACE)),
            (4, Ok(S::REPLACE)),
            (5, Ok(S::INCREMENT_AND_CLAMP)),
            (6, Ok(S::DECREMENT_AND_CLAMP)),
            (7, Ok(S::INVERT)),
            (8, Ok(S::INCREMENT_AND_WRAP)),
            (9, Ok(S::DECREMENT_AND_WRAP)),
            // The logic operations (operand 5 on write mask 0xFF): AND, XOR and XNOR map with a narrower write mask; OR writes the
            // reference 0xFF on its 5 bits, which the LESS compare (compare mask 0) does not read; NAND and NOR with a mixed operand are named.
            (10, Ok(S::ZERO)),
            (11, Ok(S::REPLACE)),
            (12, Ok(S::INVERT)),
            (13, Err("stencil_op_unsupported:nand")),
            (14, Err("stencil_op_unsupported:nor")),
            (15, Ok(S::INVERT)),
        ];
        for (sel, w) in want {
            // TESTVAL = OPVAL so a replace of either kind has one reference.
            let r = stencil(1 | (1 << 8), sctl(0, sel, 0), 0x05FF_0005, 0, true, false).map(|f| f[0].ops.1);
            assert_eq!(r, w, "selector {sel}");
        }
    }

    #[test]
    fn an_operation_that_cannot_run_is_not_read() {
        // A NAND with a mixed operand (selector 13, operand 5 on write mask 0xFF) on the fail slot of a face that always passes the
        // compare (ALWAYS 7): the fail operation cannot run.
        let mixed = (5 << 24) | (0xFF << 16) | 0xFF;
        let f = stencil(1 | (7 << 8), sctl(13, 0, 0), mixed, 0, true, false).unwrap();
        assert_eq!(f[0].ops, (S::KEEP, S::KEEP, S::KEEP, C::ALWAYS), "NAND of a mixed operand has no Vulkan operation: KEEP");
        // A mappable operation that cannot run is carried as the register has it.
        let f = stencil(1 | (7 << 8), sctl(3, 0, 0), 0x0505, 0, true, false).unwrap();
        assert_eq!(f[0].ops.0, S::REPLACE);
        // The same word on a compare that can fail is refused.
        assert_eq!(stencil(1 | (1 << 8), sctl(13, 0, 0), mixed, 0, true, false), Err("stencil_op_unsupported:nand"));
        // NOR on the depth-fail slot: it runs only when the depth test can fail.
        assert!(stencil(1 | (1 << 8), sctl(0, 0, 14), mixed, 0, true, false).is_ok(), "no depth test: no depth fail");
        assert_eq!(stencil(1 | (1 << 8), sctl(0, 0, 14), mixed, 0, true, true), Err("stencil_op_unsupported:nor"), "a depth test can fail");
        assert!(stencil(1 | (1 << 8) | (7 << 4), sctl(0, 0, 14), mixed, 0, true, true).is_ok(), "ZFUNC ALWAYS cannot fail");
        // A compare of NEVER never passes: the pass and depth-fail operations cannot run.
        assert!(stencil(1, sctl(0, 15, 15), 0xFF, 0, true, true).is_ok());
    }

    #[test]
    fn a_logic_stencil_operation_is_the_vulkan_operation_on_the_bits_it_changes() {
        // Compare ALWAYS (7), so the pass slot runs and the test reads no reference. Operand v, write mask w.
        let run = |sel: u32, v: u32, w: u32| {
            let refm = (v << 24) | (w << 16) | 0xFF00;
            stencil(1 | (7 << 8), sctl(0, sel, 0), refm, 0, true, false).map(|f| (f[0].ops.1, f[0].write_mask, f[0].reference))
        };
        // AND clears the bits the operand has clear: ZERO on w & !v. OR sets the bits it has set: REPLACE 0xFF on w & v.
        assert_eq!(run(10, 0x0F, 0xFF), Ok((S::ZERO, 0xF0, 0)));
        assert_eq!(run(11, 0x0F, 0xFF), Ok((S::REPLACE, 0x0F, 0xFF)));
        // XOR flips where the operand is set, XNOR where it is clear, within the write mask.
        assert_eq!(run(12, 0x0F, 0x3C), Ok((S::INVERT, 0x0C, 0)));
        assert_eq!(run(15, 0x0F, 0x3C), Ok((S::INVERT, 0x30, 0)));
        // NAND and NOR: one operation when the operand is all set or all clear on the write mask.
        assert_eq!(run(13, 0xFF, 0x3C), Ok((S::INVERT, 0x3C, 0)));
        assert_eq!(run(13, 0xC3, 0x3C), Ok((S::REPLACE, 0x3C, 0xFF)), "the operand has none of the write mask's bits");
        assert_eq!(run(14, 0x3C, 0x3C), Ok((S::ZERO, 0x3C, 0)));
        assert_eq!(run(14, 0x00, 0x3C), Ok((S::INVERT, 0x3C, 0)));
        assert_eq!(run(13, 0x04, 0x3C), Err("stencil_op_unsupported:nand"));
        assert_eq!(run(14, 0x04, 0x3C), Err("stencil_op_unsupported:nor"));
        // An operation that changes no bit of the write mask is KEEP.
        assert_eq!(run(10, 0xFF, 0xFF).map(|r| r.0), Ok(S::KEEP));
        assert_eq!(run(12, 0x00, 0xFF).map(|r| r.0), Ok(S::KEEP));
        // Operations that need different write masks on one face are named (Vulkan has one write mask for the face); the same
        // mask or an ordinary operation on the same mask is one face.
        let refm = (0x0F << 24) | (0xFF << 16) | 0xFF00;
        assert_eq!(stencil(1 | (7 << 8), sctl(0, 10, 7), refm, 0, true, false).map(|f| f[0].ops.1), Ok(S::ZERO));
        let both = stencil(1 | (7 << 8), sctl(0, 10, 12), refm, 0, true, true);
        assert_eq!(both, Err(refusal::STENCIL_LOGIC_MASKS), "AND needs 0xF0, XOR needs 0x0F");
        let same = stencil(1 | (7 << 8), sctl(0, 10, 15), refm, 0, true, true).unwrap();
        assert_eq!((same[0].ops.1, same[0].ops.2, same[0].write_mask), (S::ZERO, S::INVERT, 0xF0), "AND and XNOR both need 0xF0");
    }

    #[test]
    fn ones_is_a_replace_of_all_ones_through_the_one_reference() {
        // TESTVAL 5, OPVAL 9, mask 0xFF, write mask 0x3C.
        let refm = (9 << 24) | (0x3C << 16) | (0xFF << 8) | 5;
        // The compare ALWAYS reads no reference: ONES is REPLACE of 0xFF whatever the registers hold; the write mask picks the bits.
        let f = stencil(1 | (7 << 8), sctl(0, 2, 0), refm, 0, true, false).unwrap();
        assert_eq!((f[0].ops.1, f[0].reference, f[0].write_mask), (S::REPLACE, 0xFF, 0x3C));
        // On the fail slot and the depth-fail slot too.
        let f = stencil(1 | (1 << 4) | (3 << 8), sctl(2, 0, 2), refm, 0, true, true).unwrap_err();
        assert_eq!(f, refusal::STENCIL_REFERENCE_DIFFERS, "LESS reads the test value 5: it cannot be 0xFF too");
        // A test value of 0xFF is the reference ONES writes.
        let refm = (9 << 24) | (0xFF << 16) | (0xFF << 8) | 0xFF;
        let f = stencil(1 | (1 << 8), sctl(0, 2, 0), refm, 0, true, false).unwrap();
        assert_eq!((f[0].ops.1, f[0].reference), (S::REPLACE, 0xFF));
        // ONES with a REPLACE_OP of another value is a conflict.
        assert_eq!(stencil(1 | (7 << 8), sctl(0, 2, 4), refm, 0, true, true), Err(refusal::STENCIL_REFERENCE_DIFFERS));
    }

    #[test]
    fn the_replace_reference_is_the_one_vulkan_reference_or_a_refusal() {
        // TESTVAL 5, OPVAL 9, mask 0xFF, write mask 0xFF.
        let refm = (9 << 24) | (0xFF << 16) | (0xFF << 8) | 5;
        // REPLACE_TEST with a LESS compare: both read the test value.
        let f = stencil(1 | (1 << 8), sctl(0, 3, 0), refm, 0, true, false).unwrap();
        assert_eq!((f[0].reference, f[0].compare_mask, f[0].write_mask), (5, 0xFF, 0xFF));
        // REPLACE_OP alone with a compare that does not read the reference (ALWAYS): the replace value.
        let f = stencil(1 | (7 << 8), sctl(0, 4, 0), refm, 0, true, false).unwrap();
        assert_eq!(f[0].reference, 9);
        // REPLACE_OP with a LESS compare: the compare reads 5 and the replace writes 9.
        assert_eq!(stencil(1 | (1 << 8), sctl(0, 4, 0), refm, 0, true, false), Err(refusal::STENCIL_REFERENCE_DIFFERS));
        // Equal values are one reference.
        let same = (5 << 24) | (0xFF << 16) | (0xFF << 8) | 5;
        assert_eq!(stencil(1 | (1 << 8), sctl(0, 4, 0), same, 0, true, false).unwrap()[0].reference, 5);
    }

    #[test]
    fn the_reference_serves_a_compare_and_a_replace_on_the_bits_each_reads() {
        // LESS (compare mask 0x0F, reads TESTVAL 0x35) and REPLACE_OP (write mask 0xF0, OPVAL 0xA9): the compare reads the low
        // nibble 5, the replace writes the high nibble A: one reference 0xA5 serves both.
        let refm = (0xA9 << 24) | (0xF0 << 16) | (0x0F << 8) | 0x35;
        let f = stencil(1 | (1 << 8), sctl(0, 4, 0), refm, 0, true, false).unwrap();
        assert_eq!((f[0].reference, f[0].compare_mask, f[0].write_mask), (0xA5, 0x0F, 0xF0));
        // The masks overlap on 0x0C, where the compare reads 5 (0101: 0100 under the mask) and the replace writes 9 (1001: 1000):
        // they disagree.
        let refm = (0xA9 << 24) | (0xFC << 16) | (0x0F << 8) | 0x35;
        assert_eq!(stencil(1 | (1 << 8), sctl(0, 4, 0), refm, 0, true, false), Err(refusal::STENCIL_REFERENCE_DIFFERS));
        // Two replace values (OPVAL and TESTVAL) that differ only outside the write mask are one.
        let refm = (0x51 << 24) | (0x0F << 16) | (0xFF << 8) | 0xA1;
        let f = stencil(1 | (7 << 8), sctl(0, 4, 3), refm, 0, true, true).unwrap();
        assert_eq!(f[0].write_mask, 0x0F);
    }

    #[test]
    fn the_back_face_is_its_own_only_with_the_backface_bit() {
        // Front: KEEP, compare LESS; back (with the bit): ZERO on pass, compare GREATER, its own words.
        let front_ops = 0u32;
        let back_ops = 1 << 4;
        let sc = front_ops | (back_ops << 12);
        let dctl = 1 | (1 << 8) | (1 << 7) | (4 << 20);
        let f = stencil(dctl, sc, 0x00FF_FF01, 0x00FF_FF02, true, false).unwrap();
        assert_eq!(f[0].ops, (S::KEEP, S::KEEP, S::KEEP, C::LESS));
        assert_eq!((f[1].ops, f[1].reference), ((S::KEEP, S::ZERO, S::KEEP, C::GREATER), 2));
        // Without the bit the back face is the front face.
        let f = stencil(dctl & !(1 << 7), sc, 0x00FF_FF01, 0x00FF_FF02, true, false).unwrap();
        assert_eq!(f[1], f[0]);
        // A draw that does not test stencil has no stencil words, whatever the registers hold.
        assert_eq!(stencil(0, sctl(2, 2, 2), 0xFFFF_FFFF, 0xFFFF_FFFF, false, true).unwrap(), [StencilWords::default(); 2]);
    }

    #[test]
    fn the_polygon_mode_follows_the_faces_that_rasterize() {
        let dual = |front: u32, back: u32, cull: u32| (1 << 3) | (front << 5) | (back << 8) | cull;
        assert_eq!(polygon_mode(0, false), Ok(vk::PolygonMode::FILL));
        // The types are ignored while the dual mode is off.
        assert_eq!(polygon_mode(1 << 5 | 1 << 8, false), Ok(vk::PolygonMode::FILL));
        assert_eq!(polygon_mode(dual(2, 2, 0), false), Ok(vk::PolygonMode::FILL));
        assert_eq!(polygon_mode(dual(1, 1, 0), false), Ok(vk::PolygonMode::LINE));
        assert_eq!(polygon_mode(dual(0, 0, 0), false), Ok(vk::PolygonMode::POINT));
        assert_eq!(polygon_mode(dual(1, 2, 0), false), Err(refusal::POLYGON_FACES));
        // The face that differs is culled: the other one decides.
        assert_eq!(polygon_mode(dual(1, 2, 1), false), Ok(vk::PolygonMode::FILL));
        assert_eq!(polygon_mode(dual(1, 2, 2), false), Ok(vk::PolygonMode::LINE));
        // A rectangle list is not culled.
        assert_eq!(polygon_mode(dual(1, 2, 1), true), Err(refusal::POLYGON_FACES));
        // Both culled: nothing rasterizes.
        assert_eq!(polygon_mode(dual(1, 2, 3), false), Ok(vk::PolygonMode::FILL));
        // Types the register database does not define, and POLY_MODE values it does not define.
        assert_eq!(polygon_mode(dual(3, 3, 0), false), Err(refusal::POLYGON_PTYPE));
        assert_eq!(polygon_mode(2 << 3, false), Err("polygon_mode_unsupported"));
    }

    fn bias_regs(fmt_cntl: u32) -> Regs {
        let mut r = Regs::new();
        set(&mut r, 0x28B7C, 0f32.to_bits());
        set(&mut r, 0x28B80, 32f32.to_bits());
        set(&mut r, 0x28B84, 3f32.to_bits());
        set(&mut r, 0x28B88, 32f32.to_bits());
        set(&mut r, 0x28B8C, 3f32.to_bits());
        set(&mut r, 0x28B78, fmt_cntl);
        r
    }

    #[test]
    fn n13r_inert_depth_bias_does_not_read_the_format_word() {
        let mut regs = bias_regs((1 << 31) | 0x1E9);
        let format = Some(vk::Format::D32_SFLOAT);
        let front = (1 << 11) | 2;
        set(&mut regs, 0x28B80, (-0.0f32).to_bits());
        set(&mut regs, 0x28B84, 0.0f32.to_bits());
        assert_eq!(depth_bias(&regs, front, false, format), Ok((false, None, false, BiasUnit::Format)));
        set(&mut regs, 0x28B80, 16.0f32.to_bits());
        assert_eq!(depth_bias(&regs, front, false, format), Ok((true, Some([0, 0, 1.0f32.to_bits()]), false, BiasUnit::Format)));
    }

    #[test]
    fn depth_bias_is_one_state_for_the_rasterized_faces_in_the_units_of_the_bound_format() {
        let d32 = Some(vk::Format::D32_SFLOAT);
        let d16 = Some(vk::Format::D16_UNORM);
        let f32_units = 0xE9 | (1 << 8);
        let on = 3 << 11;
        let r = bias_regs(f32_units);
        // Off: nothing.
        assert_eq!(depth_bias(&r, 0, false, d32), Ok((false, None, false, BiasUnit::Format)));
        // On for both faces with the same words, D32 float units: offset, clamp, slope = scale / 16; Vulkan's own unit.
        assert_eq!(depth_bias(&r, on, false, d32), Ok((true, Some([3f32.to_bits(), 0, 2f32.to_bits()]), false, BiasUnit::Format)));
        // D16 with a float word: a Vulkan gap, named.
        assert_eq!(depth_bias(&r, on, false, d16), Err(refusal::DEPTH_BIAS_FLOAT_ON_UNORM));
        assert_eq!(depth_bias(&bias_regs(0xF0), on, false, d16).map(|b| (b.0, b.3)), Ok((true, BiasUnit::Format)));
        // Bits outside the two fields do not change the active unit.
        assert_eq!(depth_bias(&bias_regs(f32_units | (1 << 9)), on, false, d32), depth_bias(&r, on, false, d32));
        assert_eq!(depth_bias(&bias_regs(0xF0 | (1 << 31)), on, false, d16), depth_bias(&bias_regs(0xF0), on, false, d16));
        // No depth attachment: nothing to bias.
        assert_eq!(depth_bias(&bias_regs(0), on, false, None), Ok((false, None, false, BiasUnit::Format)));
        // One face on, the other off: the front's state, approximate, unless the other face is culled.
        assert_eq!(depth_bias(&r, 1 << 11, false, d32).map(|b| (b.0, b.2)), Ok((true, true)));
        assert_eq!(depth_bias(&r, 1 << 12, false, d32).map(|b| (b.0, b.2)), Ok((false, true)));
        assert_eq!(depth_bias(&r, (1 << 11) | 2, false, d32).map(|b| (b.0, b.2)), Ok((true, false)), "the back face is culled");
        assert_eq!(depth_bias(&r, (1 << 11) | 1, false, d32).map(|b| (b.0, b.2)), Ok((false, false)), "the front face is culled and the back is off");
        // Different words on the faces: approximate, unless one is culled (then the one that rasterizes decides).
        let mut other = bias_regs(f32_units);
        set(&mut other, 0x28B8C, 4f32.to_bits());
        assert_eq!(depth_bias(&other, on, false, d32).map(|b| (b.1.map(|v| v[0]), b.2)), Ok((Some(3f32.to_bits()), true)));
        assert_eq!(depth_bias(&other, on | 2, false, d32).map(|b| (b.1.map(|v| v[0]), b.2)), Ok((Some(3f32.to_bits()), false)));
        assert_eq!(depth_bias(&other, on | 1, false, d32).map(|b| (b.1.map(|v| v[0]), b.2)), Ok((Some(4f32.to_bits()), false)));
    }

    /// Every value of the format word against every depth format (rows of PA_SU_POLY_OFFSET_DB_FMT_CNTL): the unit, or the named refusal.
    #[test]
    fn the_depth_bias_word_is_a_unit_for_every_value_and_depth_format() {
        use BiasUnit as U;
        let f = |neg: i8, float: bool| u32::from(neg as u8) | (u32::from(float) << 8);
        // The words of Vulkan's own units are the format's: nothing changes for the words RADV writes (and the saves).
        assert_eq!(depth_bias_unit(f(-16, false), vk::Format::D16_UNORM), Ok(U::Format));
        assert_eq!(depth_bias_unit(f(-16, false), vk::Format::D16_UNORM_S8_UINT), Ok(U::Format));
        assert_eq!(depth_bias_unit(f(-24, false), vk::Format::X8_D24_UNORM_PACK32), Ok(U::Format));
        assert_eq!(depth_bias_unit(f(-24, false), vk::Format::D24_UNORM_S8_UINT), Ok(U::Format));
        assert_eq!(depth_bias_unit(f(-23, true), vk::Format::D32_SFLOAT), Ok(U::Format));
        assert_eq!(depth_bias_unit(f(-23, true), vk::Format::D32_SFLOAT_S8_UINT), Ok(U::Format));
        // (-16, 0) on D32 float, (-24, 0) on D32 float: a constant r, which only the FLOAT representation makes exactly.
        assert_eq!(depth_bias_unit(f(-24, false), vk::Format::D32_SFLOAT), Ok(U::Constant { exp: -24, bits: 0 }));
        assert_eq!(depth_bias_unit(f(0, false), vk::Format::D32_SFLOAT), Ok(U::Constant { exp: 0, bits: 0 }), "r = 1");
        // Another unorm word on a fixed-point attachment: the constant r with the attachment's bit count.
        assert_eq!(depth_bias_unit(f(-24, false), vk::Format::D16_UNORM), Ok(U::Constant { exp: -24, bits: 16 }));
        assert_eq!(depth_bias_unit(f(-16, false), vk::Format::D24_UNORM_S8_UINT), Ok(U::Constant { exp: -16, bits: 24 }));
        // A float word on a float attachment: Vulkan's own rule, rescaled when the mantissa count is not 23.
        assert_eq!(depth_bias_unit(f(-20, true), vk::Format::D32_SFLOAT), Ok(U::Mantissa { exp: -20 }));
        // A float word on a fixed-point attachment: a Vulkan gap, named.
        for fmt in [vk::Format::D16_UNORM, vk::Format::X8_D24_UNORM_PACK32, vk::Format::D24_UNORM_S8_UINT] {
            assert_eq!(depth_bias_unit(f(-23, true), fmt), Err(refusal::DEPTH_BIAS_FLOAT_ON_UNORM), "{fmt:?}");
        }
        // A depth format the file does not know, and the bits above the fields.
        assert_eq!(depth_bias_unit(f(-16, false), vk::Format::R8_UNORM), Err(refusal::DEPTH_BIAS_ATTACHMENT));
        assert_eq!(depth_bias_unit(f(-16, false) | (1 << 9), vk::Format::D16_UNORM), Ok(U::Format));
        // Every NEG_NUM_DB_BITS value on each class: a unit or a named refusal, never a panic, and the format's own word is the only Format.
        for neg in i8::MIN..=i8::MAX {
            for float in [false, true] {
                for (fmt, own) in [(vk::Format::D16_UNORM, (-16, false)), (vk::Format::D32_SFLOAT, (-23, true))] {
                    let got = depth_bias_unit(f(neg, float), fmt);
                    assert_eq!(got == Ok(U::Format), (neg, float) == own, "{neg} {float} {fmt:?}");
                    if float && fmt == vk::Format::D16_UNORM {
                        assert_eq!(got, Err(refusal::DEPTH_BIAS_FLOAT_ON_UNORM));
                    } else {
                        assert!(got.is_ok());
                    }
                }
            }
        }
        // The unit rides the draw's bias: the unit of the draw, with the words as they are.
        let on = 3 << 11;
        let r = bias_regs(f(-24, false));
        assert_eq!(
            depth_bias(&r, on, false, Some(vk::Format::D32_SFLOAT)),
            Ok((true, Some([3f32.to_bits(), 0, 2f32.to_bits()]), false, U::Constant { exp: -24, bits: 0 }))
        );
    }

    fn console(xs: f32, ys: f32, zs: f32, zo: f32) -> [u32; 6] {
        [xs, xs, ys, ys, zs, zo].map(f32::to_bits)
    }

    #[test]
    fn the_viewport_is_the_inverse_of_radvs_transform_or_a_named_refusal() {
        let v = viewport(0x43F, console(960.0, 540.0, 1.0, 0.0), false, false).unwrap().map(f32::from_bits);
        assert_eq!(v, [0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0]);
        // A flipped y (negative scale) is a negative height; the depth range is offset to offset + scale.
        let v = viewport(0x3F, console(960.0, -540.0, 0.5, 0.5), false, false).unwrap().map(f32::from_bits);
        assert_eq!(v, [0.0, 0.0, 1920.0, -1080.0, 0.5, 1.0]);
        // A reversed range (scale below zero) stays inside [0, 1].
        assert!(viewport(0x3F, console(1.0, 1.0, -1.0, 1.0), false, false).is_ok());
        // An enable clear, a vertex format bit, a zero scale and a depth range outside the unit range.
        for bit in 0..6 {
            assert_eq!(viewport(0x3F & !(1 << bit), console(1.0, 1.0, 1.0, 0.0), true, false), Err(refusal::VIEWPORT_TRANSFORM), "bit {bit}");
        }
        assert_eq!(viewport(0x13F, console(1.0, 1.0, 1.0, 0.0), true, false), Err(refusal::VIEWPORT_VERTEX_FORMAT));
        assert_eq!(viewport(0x23F, console(1.0, 1.0, 1.0, 0.0), true, false), Err(refusal::VIEWPORT_VERTEX_FORMAT));
        assert_eq!(viewport(0x3F, console(0.0, 1.0, 1.0, 0.0), true, false), Err(refusal::VIEWPORT_SCALE));
        // A depth range outside [0, 1]: a fixed-point depth attachment makes it poison (refused); a float one or none takes it.
        assert_eq!(viewport(0x3F, console(1.0, 1.0, 1.0, 0.5), false, false), Err(refusal::VIEWPORT_DEPTH_RANGE));
        assert_eq!(viewport(0x3F, console(1.0, 1.0, 1.0, -0.5), false, false), Err(refusal::VIEWPORT_DEPTH_RANGE));
        let v = viewport(0x3F, console(1.0, 1.0, 1.0, -0.5), true, false).unwrap().map(f32::from_bits);
        assert_eq!((v[4], v[5]), (-0.5, 0.5));
        assert_eq!(viewport(0x3F, console(1.0, 1.0, f32::INFINITY, 0.0), true, false), Err(refusal::VIEWPORT_DEPTH_RANGE));
        assert_eq!(viewport(0x3F, console(1.0, 1.0, f32::NAN, 0.0), true, false), Err(refusal::VIEWPORT_DEPTH_RANGE));
    }

    #[test]
    fn the_clip_volume_is_radvs_clip_word_or_a_named_refusal() {
        let dx = 1u32 << 19;
        let range = [0f32.to_bits(), 1f32.to_bits()];
        let (zmin, zmax) = (0f32.to_bits(), 1f32.to_bits());
        // Z clip on: clip, no clamp; the kill bit is the discard.
        assert_eq!(clip_volume(dx, 0, zmin, zmax, range), Ok((false, true, false)));
        assert_eq!(clip_volume(dx | (1 << 22), 0, zmin, zmax, range), Ok((false, true, true)));
        // Both disables: the clamp, when it is on and over the viewport's range (either order of the depth values).
        assert_eq!(clip_volume(dx | (3 << 26), 0, zmin, zmax, range), Ok((true, false, false)));
        assert_eq!(clip_volume(dx | (3 << 26), 0, zmin, zmax, [range[1], range[0]]), Ok((true, false, false)));
        // DISABLE_VIEWPORT_CLAMP is `viewport_clamp::decide`'s now (it needs the draw's depth use): this function's answer does not depend on it.
        assert_eq!(clip_volume(dx | (3 << 26), 1 << 16, zmin, zmax, range), Ok((true, false, false)));
        // Another range than the viewport's is the draw's own clamp range; an unordered one or a NaN is not a range.
        assert_eq!(clip_volume(dx | (3 << 26), 0, 0.5f32.to_bits(), zmax, range), Ok((true, false, false)));
        assert_eq!(clamp_range(dx | (3 << 26), 0.5f32.to_bits(), zmax, range), Some([0.5f32.to_bits(), zmax]));
        assert_eq!(clamp_range(dx | (3 << 26), zmin, zmax, range), None);
        assert_eq!(clamp_range(dx | (3 << 26), zmin, zmax, [range[1], range[0]]), None, "the viewport's range, either order");
        assert_eq!(clamp_range(dx, 0.5f32.to_bits(), zmax, range), None, "no clamp: no range");
        assert_eq!(clip_volume(dx | (3 << 26), 0, 1f32.to_bits(), 0.5f32.to_bits(), range), Err(refusal::CLAMP_RANGE));
        assert_eq!(clip_volume(dx | (3 << 26), 0, f32::NAN.to_bits(), zmax, range), Err(refusal::CLAMP_RANGE));
        // One disable alone: the clamp mapping, flagged as approximate.
        assert_eq!(clip_volume(dx | (1 << 26), 0, zmin, zmax, range), Ok((true, false, false)));
        assert!(clip_approximated(dx | (1 << 26)) && clip_approximated(dx | (1 << 27)));
        assert!(!clip_approximated(dx) && !clip_approximated(dx | (3 << 26)));
        // The planes as clip distances: every combination of the two disables, with the clamp and clip state of each.
        for (disables, clamp, clip, planes) in [(0u32, false, true, 0), (3, true, false, 0), (1, true, false, 0b10), (2, true, false, 0b01)] {
            let word = dx | (disables << 26);
            assert_eq!(clip_volume(word, 0, zmin, zmax, range), Ok((clamp, clip, false)), "disables {disables}");
            assert_eq!(clip_plane_bits(word), planes, "disables {disables}");
        }
        // The -1..1 clip space, the clip disable, a user plane and the edge flag.
        assert_eq!(clip_volume(0, 0, zmin, zmax, range), Ok((false, true, false)), "-w <= z <= w with both planes clipped");
        assert_eq!(clip_volume(3 << 26, 0, zmin, zmax, range), Ok((true, false, false)), "both unclipped");
        assert_eq!(clip_volume(1 << 26, 0, zmin, zmax, range), Err(refusal::CLIP_SPACE), "one plane unclipped: the clip distance is for 0 <= z");
        assert!(clip_negative_one(0) && !clip_negative_one(dx));
        assert_eq!(clip_volume(dx | (1 << 16), 0, zmin, zmax, range), Err(refusal::CLIP_DISABLED));
        for plane in 0..6 {
            assert_eq!(clip_volume(dx | (1 << plane), 0, zmin, zmax, range), Err(refusal::CLIP_PLANES), "plane {plane}");
        }
        assert_eq!(clip_volume(dx | (1 << 18), 0, zmin, zmax, range), Err(refusal::CLIP_EDGE_FLAG));
    }

    #[test]
    fn the_sample_mask_is_one_mask_for_the_four_pixels() {
        assert_eq!(sample_mask(!0, !0), Ok([!0, !0]));
        // RADV's `mask | mask << 16` twice, for a one-sample mask of 0 and 1.
        assert_eq!(sample_mask(0, 0), Ok([0xFFFF_0000, !0]));
        assert_eq!(sample_mask(0x0001_0001, 0x0001_0001), Ok([0xFFFF_0001, !0]));
        // The pixels' masks differ: no Vulkan mask.
        for (a, b) in [(0xFFFF, !0), (0xFFFF_0000, !0), (!0, 0xFFFF), (!0, 0xFFFF_0000)] {
            assert_eq!(sample_mask(a, b), Err(refusal::SAMPLE_MASK_PIXELS));
        }
    }

    #[test]
    fn a2m_reset_word_aa00_unchanged() {
        // The title's word (the reset value: enable clear, offsets 2, 2, 2, 2, round 0) and RADV's own enabled word are what they always were.
        let radv = (3 << 8) | (1 << 10) | (2 << 14) | (1 << 16);
        assert_eq!(alpha_to_coverage(0xAA00, 0), Ok(false), "the title's disabled word");
        assert_eq!(alpha_to_coverage(0, 0), Ok(false));
        assert_eq!(alpha_to_coverage(radv | 1, 0), Ok(true));
        // The shader words the saves write (0, 0x10, 0x50, 0x52, 0x810, 0x1410, 0x20600) do not change the disabled word's result.
        for shader in [0u32, 0x10, 0x50, 0x52, 0x810, 0x1410, 0x20600] {
            assert_eq!(alpha_to_coverage(0xAA00, shader), Ok(false), "shader {shader:#x}");
        }
    }

    /// Rows R1 of the covdbs piece (DB_ALPHA_TO_MASK ALPHA_TO_MASK_OFFSET0 to 3 and OFFSET_ROUND, rows 84 to 88): every one of the 2^9 dither words
    /// is the card's own alpha to coverage when the enable is set, and off when it is clear; never a refusal.
    #[test]
    fn a2m_every_offset_and_round_value_is_alpha_to_coverage() {
        for dither in 0..(1u32 << 9) {
            let word = dither << 8;
            assert_eq!(alpha_to_coverage(word | 1, 0), Ok(true), "enable set, dither {dither:#x}");
            assert_eq!(alpha_to_coverage(word, 0), Ok(false), "enable clear, dither {dither:#x}");
            assert_eq!(alpha_to_coverage(word | 1, 1 << 11), Ok(false), "disabled for the shader, dither {dither:#x}");
        }
        // The fields one at a time, every value of each (offsets are two bits from bit 8, OFFSET_ROUND is bit 16).
        for (lo, bits) in [(8u32, 2u32), (10, 2), (12, 2), (14, 2), (16, 1)] {
            for v in 0..(1u32 << bits) {
                assert_eq!(alpha_to_coverage(1 | (v << lo), 0), Ok(true), "field at {lo} = {v}");
            }
        }
    }

    /// Row R2 (DB_SHADER_CONTROL.ALPHA_TO_MASK_DISABLE, row 77): the four pairs of the enable and the disable bit; the other bits of the shader word change nothing.
    #[test]
    fn a2m_disable_bit_turns_alpha_to_coverage_off() {
        for (enable, disable, want) in [(0u32, 0u32, false), (1, 0, true), (0, 1, false), (1, 1, false)] {
            for other in [0u32, 0x10, 0x52, 0x1410, 0x20600, !(1 << 11)] {
                let shader = other & !(1 << 11) | (disable << 11);
                assert_eq!(alpha_to_coverage(0x1AA00 | enable, shader), Ok(want), "enable {enable} disable {disable} other {other:#x}");
                assert_eq!(alpha_to_mask_on(0x1AA00 | enable, shader), want);
            }
        }
    }

    #[test]
    fn a_rop3_is_a_vulkan_logic_op_by_name_or_refused() {
        use vk::LogicOp as L;
        assert_eq!(logic_op(0xCC), Ok(None));
        let named = [
            (0x00, L::CLEAR), (0x11, L::NOR), (0x22, L::AND_INVERTED), (0x33, L::COPY_INVERTED), (0x44, L::AND_REVERSE), (0x55, L::INVERT),
            (0x66, L::XOR), (0x77, L::NAND), (0x88, L::AND), (0x99, L::EQUIVALENT), (0xAA, L::NO_OP), (0xBB, L::OR_INVERTED),
            (0xDD, L::OR_REVERSE), (0xEE, L::OR), (0xFF, L::SET),
        ];
        for (rop, op) in named {
            assert_eq!(logic_op(rop), Ok(Some(op)), "{rop:#x}");
        }
        // The enum's other twelve names read the pattern operand, which is the pixel stage's colour (covcb2b, `logic_op_predicate`).
        for (rop, op) in [(0x05, Some(L::NOR)), (0x0A, Some(L::AND_INVERTED)), (0x0F, Some(L::COPY_INVERTED)), (0x50, Some(L::AND_REVERSE)),
            (0x5A, Some(L::XOR)), (0x5F, Some(L::NAND)), (0xA0, Some(L::AND)), (0xA5, Some(L::EQUIVALENT)), (0xAF, Some(L::OR_INVERTED)),
            (0xF0, None), (0xF5, Some(L::OR_REVERSE)), (0xFA, Some(L::OR))] {
            assert_eq!(logic_op(rop), Ok(op), "{rop:#x}");
        }
        // No enum name (covcb2b2): the byte is read as a function of the source and the destination with the pattern the source (`covcb_rop3_every_byte`
        // checks all 256 against the Vulkan table).
        for (rop, op) in [(0x01, Some(L::NOR)), (0x02, Some(L::AND_INVERTED)), (0x10, Some(L::CLEAR)), (0x12, Some(L::AND_INVERTED)), (0xFE, Some(L::OR)),
            (0xE2, Some(L::OR)), (0x80, Some(L::AND))] {
            assert_eq!(logic_op(rop), Ok(op), "{rop:#x}");
        }
        assert!(takes_logic_op(vk::Format::R8G8B8A8_UNORM) && takes_logic_op(vk::Format::R32_UINT));
        assert!(!takes_logic_op(vk::Format::R16G16B16A16_SFLOAT) && !takes_logic_op(vk::Format::R8G8B8A8_SRGB) && !takes_logic_op(vk::Format::B10G11R11_UFLOAT_PACK32));
        assert!(dual_source(vk::BlendFactor::SRC1_ALPHA) && !dual_source(vk::BlendFactor::SRC_ALPHA));
    }

    /// covcb2b2: FORCE_DST_ALPHA_1 beside a logic operation (`forced_dst_alpha_logic`), every Vulkan logic op x formats with and without an A
    /// component (and an integer one) x every write mask (0 to 15) x the bit clear and set: every case is taken (the unused alpha of a bit-set
    /// format is not data, best evidence named on the function); nothing is refused.
    #[test]
    fn covcb2b_forced_alpha_logic_every_op() {
        use vk::LogicOp as L;
        let ops = [L::CLEAR, L::AND, L::AND_REVERSE, L::COPY, L::AND_INVERTED, L::NO_OP, L::XOR, L::OR, L::NOR, L::EQUIVALENT, L::INVERT,
            L::OR_REVERSE, L::COPY_INVERTED, L::OR_INVERTED, L::NAND, L::SET];
        for op in ops {
            for (format, has_alpha) in [(vk::Format::R8G8B8A8_UNORM, true), (vk::Format::R8G8_UNORM, false), (vk::Format::R8G8B8A8_UINT, true),
                (vk::Format::B8G8R8A8_UNORM, true), (vk::Format::R32_UINT, false)] {
                for mask in 0..16u8 {
                    for bit in [0u32, FORCE_DST_ALPHA_1] {
                        let _ = has_alpha;
                        assert_eq!(forced_dst_alpha_logic(bit | 0x1234, op, format, mask), Ok(()), "{op:?} {format:?} mask {mask:#x} bit {bit:#x}");
                    }
                }
            }
        }
    }

    /// CB_COLOR_CONTROL.ROP3 (bits 23:16), every byte 0 to 255 (covcb2b2: none is refused). A ROP3 byte is the truth table of f(P, S, D) with the
    /// operands as the Windows raster operation indexes them (P = 0xF0, S = 0xCC, D = 0xAA; Mesa `gfx103.json` enum ROP3 names 28 bytes: ROP3_CLEAR
    /// 0x00, ROP3_NOR 0x11, ... ROP3_COPY 0xCC ... ROP3_SET 0xFF, and X_0X05 ... X_0XFA). The colour block has no pattern register, so the pattern is the
    /// pixel stage's colour (P := S, best evidence named in `logic_op_predicate`) and each byte is the table evaluated at P = S, a function of
    /// (S, D): one of the sixteen Vulkan logic operations (or, for the source alone, no logic operation). The oracle derives each byte from the Vulkan
    /// table itself, evaluating the byte's own truth table bit by bit (not through `rop3_pattern_is_source`).
    #[test]
    fn covcb_rop3_every_byte() {
        use vk::LogicOp as L;
        // (S, D) -> result, from the Vulkan logical operation table (s = source, d = destination).
        let table = |op: L, s: bool, d: bool| -> bool {
            match op {
                L::CLEAR => false,
                L::AND => s && d,
                L::AND_REVERSE => s && !d,
                L::COPY => s,
                L::AND_INVERTED => !s && d,
                L::NO_OP => d,
                L::XOR => s ^ d,
                L::OR => s || d,
                L::NOR => !(s || d),
                L::EQUIVALENT => !(s ^ d),
                L::INVERT => !d,
                L::OR_REVERSE => s || !d,
                L::COPY_INVERTED => !s,
                L::OR_INVERTED => !s || d,
                L::NAND => !(s && d),
                L::SET => true,
                other => panic!("{other:?}"),
            }
        };
        let ops = [L::CLEAR, L::AND, L::AND_REVERSE, L::COPY, L::AND_INVERTED, L::NO_OP, L::XOR, L::OR, L::NOR, L::EQUIVALENT, L::INVERT,
            L::OR_REVERSE, L::COPY_INVERTED, L::OR_INVERTED, L::NAND, L::SET];
        // The sixteen functions as one byte: the operation's truth table over the Windows operands S = 0xCC, D = 0xAA (equal nibbles).
        let byte_of = |op: L| (0..8).fold(0u32, |byte, i| {
            let (s, d) = ((0xCCu32 >> i) & 1 == 1, (0xAAu32 >> i) & 1 == 1);
            byte | u32::from(table(op, s, d)) << i
        });
        let mut per_op = std::collections::HashMap::new();
        for rop in 0..=255u32 {
            // The byte as a function of (S, D) with the pattern operand equal to the source operand: bit P*4 + S*2 + D at P = S, written out.
            let reduced = (0..8).fold(0u32, |byte, i| {
                let (s, d) = ((i >> 1) & 1, i & 1);
                byte | ((rop >> (s * 4 + s * 2 + d)) & 1) << i
            });
            assert_eq!(reduced & 0xF, reduced >> 4, "{rop:#x} reduces to a two-operand function");
            let independent_of_pattern = rop & 0xF == rop >> 4;
            if independent_of_pattern {
                assert_eq!(reduced, rop, "{rop:#x}: no pattern, must change nothing");
            }
            let want = ops.iter().copied().find(|&op| byte_of(op) == reduced).unwrap_or_else(|| panic!("{rop:#x} is a two-operand function"));
            assert_eq!(logic_op(rop), Ok(if want == L::COPY { None } else { Some(want) }), "{rop:#x}");
            *per_op.entry(want.as_raw()).or_insert(0) += 1;
        }
        // Each of the sixteen operations is read by exactly sixteen bytes (the 16 pattern-and-source combinations of the other nibble half).
        assert_eq!(per_op.len(), 16);
        assert!(per_op.values().all(|&n| n == 16), "{per_op:?}");
        // The 28 bytes of the enum keep the meaning covcb2b gave them; 0xCC and 0xF0 are COPY (no operation), the others Vulkan operations.
        let want = [(0x05u32, L::NOR), (0x0A, L::AND_INVERTED), (0x0F, L::COPY_INVERTED), (0x50, L::AND_REVERSE), (0x5A, L::XOR), (0x5F, L::NAND),
            (0xA0, L::AND), (0xA5, L::EQUIVALENT), (0xAF, L::OR_INVERTED), (0xF5, L::OR_REVERSE), (0xFA, L::OR)];
        for (rop, op) in want { assert_eq!(logic_op(rop), Ok(Some(op)), "{rop:#x}"); }
        assert_eq!(logic_op(0xF0), Ok(None));
        // The field is eight bits: the bits above it are not read.
        assert_eq!(logic_op(0x1CC), Ok(None));
        // Must change nothing: the byte the saves write (0xCC) and the table of the old test.
        assert_eq!(logic_op(0xCC), Ok(None));
    }

    #[test]
    fn the_depth_bounds_and_the_line_width_and_the_rest_of_the_assembly() {
        let (lo, hi) = (0.25f32.to_bits(), 0.75f32.to_bits());
        assert_eq!(depth_bounds(0, 7, 7), Ok((false, [0; 2])), "off: not read");
        assert_eq!(depth_bounds(1 << 3, lo, hi), Ok((true, [lo, hi])));
        assert_eq!(depth_bounds(1 << 3, lo, 2f32.to_bits()), Ok((true, [lo, 2f32.to_bits()])), "outside [0, 1]: the device's extension decides");
        assert_eq!(depth_bounds(1 << 3, (-1f32).to_bits(), hi), Ok((true, [(-1f32).to_bits(), hi])));
        assert_eq!(depth_bounds(1 << 3, f32::NAN.to_bits(), hi), Err(refusal::DEPTH_BOUNDS_RANGE));
        assert_eq!(line_width(8, true), Ok(1f32.to_bits()));
        assert_eq!(line_width(20, true), Ok(2.5f32.to_bits()));
        assert_eq!(line_width(0, true), Err(refusal::LINE_WIDTH_ZERO));
        assert_eq!(line_width(0, false), Ok(1f32.to_bits()), "not a line draw");
        let ok = |mode, off, out, so, rule, lines| assembly(mode, off, out, so, rule, lines);
        assert_eq!(ok(0, 0, 0, 0, 0xFFFF, false), Ok(()));
        assert_eq!(ok(0x1000248, 0, 0, 0, 0xFFFF, false), Ok(()), "the title frame's mode word");
        assert_eq!(ok(0, 0, 0, 1, 0xFFFF, false), Err(refusal::STREAMOUT));
        assert_eq!(ok(0, 0, 0, 0, 0xFFFE, false), Err(refusal::CLIPRECT_RULE));
        assert_eq!(ok(1 << 19, 0, 0, 0, 0xFFFF, false), Ok(()), "the last provoking vertex is a state (`provoking_last`)");
        assert!(provoking_last(1 << 19) && !provoking_last(0x1000248));
        assert_eq!(ok(1 << 20, 0, 0, 0, 0xFFFF, false), Err(refusal::PERSP_CORR_OFF));
        assert_eq!(ok(1 << 16, 5, 0, 0, 0xFFFF, false), Err(refusal::WINDOW_OFFSET));
        assert_eq!(ok(0, 5, 0, 0, 0xFFFF, false), Ok(()), "the offset moves nothing while the vertices ignore it");
        assert_eq!(ok(1 << 16, 0, 0, 0, 0xFFFF, false), Ok(()));
        // The clip and cull distances, the layer, the viewport index and the edge flag are the translated stages' outputs, no longer refused here.
        for bit in [0, 15, 17, 18, 19] {
            assert_eq!(ok(0, 0, 1 << bit, 0, 0xFFFF, false), Ok(()), "bit {bit}");
        }
        assert_eq!(ok(0, 0, 1 << 20, 0, 0xFFFF, false), Err(refusal::VS_OUT_KILL));
        assert_eq!(ok(0, 0, 1 << 28, 0, 0xFFFF, false), Ok(()), "the shading rate output is kept under PASSTHRU (test `pastate_tests::covpa_vrs_rate_is_kept_under_passthru`)");
        // The vertex line width matters to a line only; the position-only misc enables (bits 21..24) to nothing.
        assert_eq!(ok(0, 0, 1 << 27, 0, 0xFFFF, false), Ok(()));
        assert_eq!(ok(0, 0, 1 << 27, 0, 0xFFFF, true), Err(refusal::VS_OUT_LINE_WIDTH));
        assert_eq!(ok(0, 0, 0x1240000 & !(1 << 18), 0, 0xFFFF, false), Ok(()));
        let (p, l) = (vk::PrimitiveTopology::POINT_LIST, vk::PolygonMode::FILL);
        let unit = (8 | (8 << 16), 8 | (8 << 16));
        assert_eq!(points(p, l, 0, 0, 0), Err(refusal::POINT_SIZE_ZERO), "size 0");
        assert_eq!(points(p, l, 0, unit.0, unit.1), Ok(8), "one pixel, limits 8..8: Vulkan's default size");
        assert_eq!(points(p, l, 0, unit.0, 4 | (16 << 16)), Ok(8), "inside wider limits");
        assert_eq!(points(p, l, 0, unit.0, 9 | (16 << 16)), Ok(9), "the limit raises it");
        assert_eq!(points(p, l, 0, unit.0, 2 | (7 << 16)), Ok(7), "the limit lowers it");
        assert_eq!(points(p, l, 0, 16 | (16 << 16), unit.1), Ok(8), "limits 8..8 bound two pixels to one");
        assert_eq!(points(p, l, 0, 16 | (16 << 16), 0xFFFF_0000), Ok(16), "two pixels");
        assert_eq!(points(p, l, 1 << 16, unit.0, unit.1), Ok(POINT_SIZE_VERTEX), "the vertex stage's size");
        assert_eq!(points(vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::POINT, 0, 8 | (8 << 16), 8 | (8 << 16)), Ok(8));
        assert_eq!(points(vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::LINE, 0, 0, 0), Ok(8));
        assert_eq!(shader_control(0x1410, 0), Ok(()));
        // COVERAGE_TO_MASK_ENABLE (bit 7, covdbs row 73): refused only with the draw's alpha to mask on (the enable set, DB_SHADER_CONTROL bit 11 clear).
        assert_eq!(shader_control(0x80, 0), Ok(()), "alpha to mask off: the bit is read by nothing");
        assert_eq!(shader_control(0x180, 0xAA00), Ok(()));
        assert_eq!(shader_control(0x80, 1), Err(refusal::PS_COVERAGE_TO_MASK));
        assert_eq!(shader_control(0x180, 0x1AA01), Err(refusal::PS_COVERAGE_TO_MASK));
        assert_eq!(shader_control(0x80 | (1 << 11), 1), Ok(()), "disabled for the shader: no alpha to mask");
        // The mask export bit is the program's: both values with and without the export.
        assert_eq!(shader_control(0x100, 1), Ok(()));
        for word in [0u32, 0x1410, 0x100, 0x1510, 0xFFFF_FE7F] {
            assert_eq!(mask_export(word, word & 0x100 != 0), Ok(()), "{word:#x}");
            // A clear bit with an export is the mask-dropped form (`forms::kind::MASK_DROP`), not a refusal; a set bit with no export is.
            assert_eq!(mask_export(word, word & 0x100 == 0), if word & 0x100 != 0 { Err(refusal::PS_MASK_EXPORT) } else { Ok(()) }, "{word:#x}");
        }
    }

    // -----------------------------------------------------------------------------------------
    // Round R7: the raster state rows
    // -----------------------------------------------------------------------------------------

    /// The register file of a draw whose raster state registers all hold the value the engine accepts: every `Is` field its value,
    /// the guard band words 1.0, everything else clear.
    fn raster_baseline() -> Regs {
        let mut r = Regs::new();
        for f in FIELDS {
            if let Kind::Is(v) = f.kind {
                let cur = r.ctx[((f.addr - 0x28000) / 4) as usize];
                set(&mut r, f.addr, cur | v << f.lo);
            }
        }
        for a in [0x28BE8, 0x28BEC, 0x28BF0, 0x28BF4] {
            set(&mut r, a, 1f32.to_bits());
        }
        // PA_SU_VTX_CNTL.PIX_CENTER = 1, the game's value (no longer a checked field: `pastate::geometry` reads it).
        set(&mut r, 0x28BE4, 1);
        r
    }

    fn field_mask(f: &Field) -> u32 {
        (if f.bits >= 32 { !0 } else { (1u32 << f.bits) - 1 }) << f.lo
    }

    fn put(r: &mut Regs, f: &Field, instance: u32, v: u32) {
        let a = f.addr + instance * f.stride;
        let cur = r.ctx[((a - 0x28000) / 4) as usize];
        set(r, a, cur & !field_mask(f) | (v << f.lo) & field_mask(f));
    }

    /// The values of a `bits` wide field a test tries: every value of a narrow field, else the walking ones, all ones, a
    /// checkerboard and the neighbours of zero.
    fn values(bits: u32) -> Vec<u32> {
        let max = if bits >= 32 { !0u32 } else { (1u32 << bits) - 1 };
        if bits <= 8 {
            return (0..=max).collect();
        }
        let mut v: Vec<u32> = (0..bits).map(|i| 1u32 << i).collect();
        v.extend([0, 1, 2, max, max - 1, 0x5555_5555 & max, 0xAAAA_AAAA & max]);
        v
    }

    #[test]
    fn the_table_rows_are_unique_and_the_baseline_is_accepted() {
        let mut rows: Vec<&str> = FIELDS.iter().map(|f| f.row).collect();
        let n = rows.len();
        rows.sort();
        rows.dedup();
        assert_eq!(rows.len(), n, "a row is in the table once");
        assert_eq!(raster_registers(&raster_baseline(), true, true), Ok(()));
        // The fields that share one register are checked together: no overlap of two fields of one register.
        for (i, a) in FIELDS.iter().enumerate() {
            for b in &FIELDS[i + 1..] {
                if a.addr == b.addr {
                    assert_eq!(field_mask(a) & field_mask(b), 0, "{} and {} overlap", a.name, b.name);
                }
            }
        }
    }

    #[test]
    fn raster_table_every_checked_field_refuses_every_other_value() {
        let mut tried = 0;
        for f in FIELDS {
            let Kind::Is(want) = f.kind else { continue };
            let (lines, points) = (f.when == Need::Lines, f.when == Need::Points);
            for v in values(f.bits) {
                let mut r = raster_baseline();
                put(&mut r, f, 0, v);
                if f.when == Need::LinearInputs {
                    // Read only by a draw whose pixel stage has a linear (noperspective) barycentric input: SPI_PS_INPUT_ENA bits 4..6.
                    set(&mut r, 0x286CC, 0x70);
                }
                let got = raster_registers(&r, lines, points);
                if v == want {
                    assert_eq!(got, Ok(()), "{} = {v}", f.name);
                } else {
                    assert_eq!(got, Err(f.refusal), "{} = {v:#x}", f.name);
                    if f.when == Need::LinearInputs {
                        set(&mut r, 0x286CC, 0);
                        assert_eq!(raster_registers(&r, false, false), Ok(()), "{} unread without a linear input", f.name);
                    } else if f.when != Need::Always {
                        // A field only a line or point draw reads is not read by a draw of another kind.
                        assert_eq!(raster_registers(&r, !lines && f.when == Need::Points, !points && f.when == Need::Lines), Ok(()), "{} unread", f.name);
                    }
                    tried += 1;
                }
            }
        }
        assert!(tried > 100);
    }

    /// Rows ctx-1072..1085 (the gfx10-only grid and object id registers): every value of every field is accepted by the raster state (no register
    /// of the console's layout: no state), and the draw counts a nonzero one by the register's name; the neighbouring registers and the other bits
    /// of the same word change nothing.
    #[test]
    fn the_gfx10_only_grid_and_object_id_fields_are_counted_not_refused() {
        let rows: [(&str, u32, u32, u32, &str); 14] = [
            ("ctx-1072", 0x283A0, 0, 8, "register_layout_gfx10_only:PA_SC_RIGHT_VERT_GRID"),
            ("ctx-1073", 0x283A0, 8, 8, "register_layout_gfx10_only:PA_SC_RIGHT_VERT_GRID"),
            ("ctx-1074", 0x283A0, 16, 8, "register_layout_gfx10_only:PA_SC_RIGHT_VERT_GRID"),
            ("ctx-1075", 0x283A0, 24, 8, "register_layout_gfx10_only:PA_SC_RIGHT_VERT_GRID"),
            ("ctx-1076", 0x283A4, 0, 8, "register_layout_gfx10_only:PA_SC_LEFT_VERT_GRID"),
            ("ctx-1077", 0x283A4, 8, 8, "register_layout_gfx10_only:PA_SC_LEFT_VERT_GRID"),
            ("ctx-1078", 0x283A4, 16, 8, "register_layout_gfx10_only:PA_SC_LEFT_VERT_GRID"),
            ("ctx-1079", 0x283A4, 24, 8, "register_layout_gfx10_only:PA_SC_LEFT_VERT_GRID"),
            ("ctx-1080", 0x283A8, 0, 8, "register_layout_gfx10_only:PA_SC_HORIZ_GRID"),
            ("ctx-1081", 0x283A8, 8, 8, "register_layout_gfx10_only:PA_SC_HORIZ_GRID"),
            ("ctx-1082", 0x283A8, 16, 8, "register_layout_gfx10_only:PA_SC_HORIZ_GRID"),
            ("ctx-1083", 0x283A8, 24, 8, "register_layout_gfx10_only:PA_SC_HORIZ_GRID"),
            ("ctx-1084", 0x28834, 0, 1, "register_layout_gfx10_only:PA_CL_OBJPRIM_ID_CNTL"),
            ("ctx-1085", 0x28834, 1, 1, "register_layout_gfx10_only:PA_CL_OBJPRIM_ID_CNTL"),
        ];
        // The clear state counts nothing.
        assert_eq!(gfx10_only_register(&raster_baseline()), None);
        for (row, addr, lo, bits, name) in rows {
            let f = FIELDS.iter().find(|f| f.row == row).unwrap_or_else(|| panic!("{row} is in the table"));
            assert_eq!((f.addr, f.lo, f.bits), (addr, lo, bits), "{row}");
            assert!(matches!(f.kind, Kind::Free) && f.when == Need::Always, "{row}");
            for v in 0..1u32 << bits {
                let mut r = raster_baseline();
                put(&mut r, f, 0, v);
                assert_eq!(raster_registers(&r, true, true), Ok(()), "{row} = {v:#x}");
                assert_eq!(gfx10_only_register(&r), if v == 0 { None } else { Some(name) }, "{row} = {v:#x}");
            }
        }
        // Must change nothing: the neighbouring registers (0x2839C, 0x283AC, 0x283B0) and the other bits of PA_CL_OBJPRIM_ID_CNTL are not counted.
        for a in [0x2839C, 0x283AC, 0x283B0] {
            let mut r = raster_baseline();
            set(&mut r, a, 0xFFFF_FFFF);
            assert_eq!(raster_registers(&r, false, false), Ok(()), "{a:#x}");
            assert_eq!(gfx10_only_register(&r), None, "{a:#x}");
        }
        let mut r = raster_baseline();
        set(&mut r, 0x28834, 0xFFFF_FFFC);
        assert_eq!(raster_registers(&r, false, false), Ok(()));
        assert_eq!(gfx10_only_register(&r), None);
        // A word that holds two nonzero registers counts the first by address.
        let mut r = raster_baseline();
        set(&mut r, 0x283A8, 1);
        set(&mut r, 0x283A0, 0x0100_0100);
        assert_eq!(gfx10_only_register(&r), Some("register_layout_gfx10_only:PA_SC_RIGHT_VERT_GRID"));
    }

    /// Rows ctx-1086 to ctx-1090 (list R27, unit NC): the five fields only Mesa's gfx10 table names inside registers the console's layout has. Each is
    /// in the table once, as a one bit `Free` row that every draw kind reads, and both values of each are taken for every draw kind; the other bits of the
    /// same words, the neighbouring rows and the checked rows are untouched.
    #[test]
    fn n20nc_the_gfx10_named_context_bits_are_free_rows() {
        let rows: [(&str, &str, u32, u32); 5] = [
            ("ctx-1086", "PA_CL_VS_OUT_CNTL.USE_VTX_SHD_OBJPRIM_ID", 0x2881C, 26),
            ("ctx-1087", "PA_SC_MODE_CNTL_0.SCALE_LINE_WIDTH_PAD", 0x28A48, 4),
            ("ctx-1088", "PA_SC_TILE_STEERING_OVERRIDE.DISABLE_SRBSL_DB_OPTIMIZED_PACKING", 0x2835C, 8),
            ("ctx-1089", "PA_SU_SMALL_PRIM_FILTER_CNTL.SC_1XMSAA_COMPATIBLE_DISABLE", 0x28830, 6),
            ("ctx-1090", "PA_SU_SMALL_PRIM_FILTER_CNTL.SRBSL_ENABLE", 0x28830, 5),
        ];
        for (row, name, addr, bit) in rows {
            let found: Vec<&Field> = FIELDS.iter().filter(|f| f.row == row).collect();
            assert_eq!(found.len(), 1, "{row} is in the table once");
            let f = found[0];
            assert_eq!((f.name, f.addr, f.count, f.stride, f.lo, f.bits), (name, addr, 1, 0, bit, 1), "{row}");
            assert!(matches!(f.kind, Kind::Free) && f.when == Need::Always, "{row}");
            // No other row of the table sits on the bit.
            for g in FIELDS.iter().filter(|g| g.row != row) {
                let overlap = (0..g.count).any(|i| g.addr + i * g.stride == addr && field_mask(g) & field_mask(f) != 0);
                assert!(!overlap, "{row} overlaps {}", g.name);
            }
            // Both values, for a triangle, a line, a point and both.
            for v in 0..2u32 {
                for (lines, points) in [(false, false), (true, false), (false, true), (true, true)] {
                    let mut r = raster_baseline();
                    put(&mut r, f, 0, v);
                    assert_eq!(raster_registers(&r, lines, points), Ok(()), "{row} = {v} lines {lines} points {points}");
                    assert_eq!(raster_registers_ms(&r, lines, points, true), Ok(()), "{row} = {v} multisampled");
                }
            }
        }
        // The five bits set together beside the baseline: taken, as is every other bit of their four words.
        let mut all = raster_baseline();
        for (_, _, addr, bit) in rows {
            let cur = all.ctx[((addr - 0x28000) / 4) as usize];
            set(&mut all, addr, cur | 1 << bit);
        }
        assert_eq!(raster_registers(&all, true, true), Ok(()));
        // Must change nothing: a checked field of another register still refuses by its own name with the five bits set (PA_CL_NANINF_CNTL.VTE_XY_INF_DISCARD
        // is `Is(0)`), and the console's clear state word of the small primitive filter (0x21, which holds ctx-1090 = 1) and the saves' words are taken.
        let mut bad = all;
        set(&mut bad, 0x28820, 1);
        assert_eq!(raster_registers(&bad, false, false), Err("raster_state:PA_CL_NANINF_CNTL.VTE_XY_INF_DISCARD"));
        for (addr, word) in [(0x28830u32, 0x21u32), (0x28830, 0x7F), (0x28A48, 2), (0x28A48, 0x7F), (0x2881C, 0x0124_0000), (0x2881C, 0x0124_0000 | 1 << 26), (0x2835C, 0x100)] {
            let mut r = raster_baseline();
            set(&mut r, addr, word);
            assert_eq!(raster_registers(&r, true, true), Ok(()), "{addr:#x} = {word:#x}");
        }
        // The neighbouring bits keep their rows: the small primitive filter's own five bits and the mode word's four are still the rows they were.
        for (row, addr, lo) in [("ctx-0621", 0x28830u32, 0u32), ("ctx-0625", 0x28830, 4), ("ctx-0703", 0x28A48, 6), ("ctx-0701", 0x28A48, 3), ("ctx-0230", 0x2835C, 20)] {
            let f = FIELDS.iter().find(|f| f.row == row).unwrap_or_else(|| panic!("{row}"));
            assert_eq!((f.addr, f.lo, f.kind), (addr, lo, Kind::Free), "{row}");
        }
    }

    /// Rows ctx-0168 and ctx-0169 (PA_SU_HARDWARE_SCREEN_OFFSET, list R28, unit NC): the two 9 bit fields are `Free` rows, and every one of the 512 values of
    /// each, in every pairing, is taken by the raster state and changes no answer; the word's reserved bits are not this table's; the registers around it
    /// (the window offset, the guard band words and the scissors that make the picture) still decide as they did.
    #[test]
    fn n20nc_hardware_screen_offset_moves_nothing_for_every_value() {
        let fx = FIELDS.iter().find(|f| f.row == "ctx-0168").unwrap();
        let fy = FIELDS.iter().find(|f| f.row == "ctx-0169").unwrap();
        assert_eq!((fx.addr, fx.lo, fx.bits, fy.addr, fy.lo, fy.bits), (0x28234, 0, 9, 0x28234, 16, 9));
        assert!(matches!(fx.kind, Kind::Free) && matches!(fy.kind, Kind::Free) && fx.when == Need::Always && fy.when == Need::Always);
        assert_eq!(field_mask(fx), 0x0000_01FF);
        assert_eq!(field_mask(fy), 0x01FF_0000);
        let mut r = raster_baseline();
        let want = raster_registers(&r, true, true);
        assert_eq!(want, Ok(()));
        for x in 0..512u32 {
            for y in 0..512u32 {
                set(&mut r, 0x28234, y << 16 | x);
                assert_eq!(raster_registers(&r, true, true), want, "x {x} y {y}");
            }
        }
        // The values the title sends (saves' census: X 32, 60, 120; Y 16, 32, 68), and the reserved bits (31:25 and 15:9).
        for (x, y) in [(32u32, 16u32), (60, 32), (120, 68), (120, 16), (32, 68)] {
            set(&mut r, 0x28234, y << 16 | x);
            assert_eq!(raster_registers(&r, false, false), Ok(()), "x {x} y {y}");
        }
        for word in [0xFFFF_FFFFu32, 0xFE00_FE00, 0x0000_FE00, 0xFE00_0000] {
            set(&mut r, 0x28234, word);
            assert_eq!(raster_registers(&r, true, true), Ok(()), "{word:#x}");
        }
        // Must change nothing: with the largest offset the window offset, guard band and checked rows decide exactly as they do with none.
        let words: [(u32, u32); 6] = [(0x28200, 0x0010_0020), (0x28204, 0), (0x28BE8, 0.5f32.to_bits()), (0x28BEC, 0.5f32.to_bits()), (0x28820, 1), (0x28A48, 2)];
        for (addr, word) in words {
            let mut a = raster_baseline();
            let mut b = raster_baseline();
            set(&mut a, addr, word);
            set(&mut b, addr, word);
            set(&mut b, 0x28234, 0x01FF_01FF);
            assert_eq!(raster_registers(&a, true, true), raster_registers(&b, true, true), "{addr:#x} = {word:#x}");
            assert_eq!(raster_registers(&a, false, false), raster_registers(&b, false, false), "{addr:#x} = {word:#x}");
        }
    }

    #[test]
    fn raster_table_free_and_gated_fields_change_nothing() {
        let mut tried = 0;
        for f in FIELDS {
            if matches!(f.kind, Kind::Is(_) | Kind::Mode) {
                continue;
            }
            for i in 0..f.count {
                for v in values(f.bits) {
                    let mut r = raster_baseline();
                    put(&mut r, f, i, v);
                    assert_eq!(raster_registers(&r, true, true), Ok(()), "{} instance {i} = {v:#x}", f.name);
                    tried += 1;
                }
            }
        }
        assert!(tried > 1000);
    }

    #[test]
    fn a_multisampled_draw_leaves_the_two_multisample_rows_to_the_multisample_decode_and_changes_nothing_else() {
        // One sample: `raster_registers_ms(false)` is `raster_registers` for every word of the two rows and of every checked row.
        let mut tried = 0;
        for f in FIELDS.iter().filter(|f| matches!(f.kind, Kind::Is(_))) {
            for i in 0..f.count {
                for v in values(f.bits) {
                    let mut r = raster_baseline();
                    put(&mut r, f, i, v);
                    for (lines, points) in [(false, false), (true, true)] {
                        assert_eq!(raster_registers_ms(&r, lines, points, false), raster_registers(&r, lines, points), "{} instance {i} = {v:#x}", f.name);
                    }
                    tried += 1;
                }
            }
        }
        assert!(tried > 100);
        // Multisampled: MSAA_ENABLE (ctx-0698, bit 0 of 0x28A48) and PS_ITER_SAMPLE (ctx-0718, bit 16 of 0x28A4C) are not this table's for any count
        // (covpa2r: `msaa::decide` reads them), so either value is taken at one sample and at several; every checked row refuses as before.
        for (addr, bit) in [(0x28A48u32, 0u32), (0x28A4C, 16)] {
            let mut r = raster_baseline();
            let w = ctx(&r, addr) ^ (1 << bit);
            set(&mut r, addr, w);
            assert_eq!(raster_registers(&r, false, false), Ok(()), "{addr:#x} bit {bit} one sample");
            assert_eq!(raster_registers_ms(&r, false, false, true), Ok(()), "{addr:#x} bit {bit} multisampled");
        }
        for f in FIELDS.iter().filter(|f| matches!(f.kind, Kind::Is(_))) {
            for i in 0..f.count {
                for v in values(f.bits) {
                    let mut r = raster_baseline();
                    put(&mut r, f, i, v);
                    assert_eq!(raster_registers_ms(&r, true, true, true), raster_registers(&r, true, true), "{} instance {i} = {v:#x}", f.name);
                }
            }
        }
    }

    #[test]
    fn the_gates_of_the_gated_fields_refuse_what_makes_them_matter() {
        // A gated field is read by nothing while its gate is closed; here is what opens each gate.
        let ok = |mode, off, out, so, rule, lines| assembly(mode, off, out, so, rule, lines);
        // The viewports above zero are reached only through the vertex stage's viewport index: it opens them to `state_of_faces`' reading.
        assert!(!vs_out_viewports(1 << 19) && !vs_out_viewports(1 << 21) && vs_out_viewports(1 << 19 | 1 << 21));
        // The clip rectangles only through a clip rule other than pass-all.
        assert_eq!(ok(0, 0, 0, 0, 0xFFFE, false), Err(refusal::CLIPRECT_RULE));
        // The user clip plane words only through an enabled plane; the programmable near plane through its enable.
        let (zmin, zmax) = (0f32.to_bits(), 1f32.to_bits());
        for plane in 0..6 {
            assert_eq!(clip_volume((1 << 19) | (1 << plane), 0, zmin, zmax, [zmin, zmax]), Err(refusal::CLIP_PLANES));
        }
        let mut r = raster_baseline();
        set(&mut r, 0x28810, (1 << 19) | (1 << 28));
        // ZCLIP_PROG_NEAR_ENA is `pastate`'s (the vertex form's programmable near plane): the register table no longer refuses it.
        assert_eq!(raster_registers(&r, false, false), Ok(()));
        // The kill flag word through its vertex stage output; the shading rate output is kept under PASSTHRU, and any other combiner mode is the table's.
        assert_eq!(ok(0, 0, 1 << 20, 0, 0xFFFF, false), Err(refusal::VS_OUT_KILL));
        assert_eq!(ok(0, 0, 1 << 28, 0, 0xFFFF, false), Ok(()));
        // The stereo state through its modes and the shading rate combiners through their modes (the line stipple and the conservative
        // rasterization have their own rules, `pastate`).
        // (PA_STEREO_CNTL is behind GE_STEREO_CNTL, refused by `vgt_state_unproven`; MSAA_ENABLE is `msaa::decide`'s: covpa2r.)
        for (addr, bit, name) in [
            (0x28848, 0, "raster_state:PA_CL_VRS_CNTL.VERTEX_RATE_COMBINER_MODE"),
        ] {
            let mut r = raster_baseline();
            set(&mut r, addr, 1 << bit);
            assert_eq!(raster_registers(&r, false, false), Err(name));
        }
    }

    /// PA_SC_SHADER_CONTROL.LOAD_COLLISION_WAVEID (bit 2) and LOAD_INTRAWAVE_COLLISION (bit 3), the two enables the console's primitive ordered pixel
    /// shading needs beside the pixel stage's own (`translate::RSRC2_LOAD_COLLISION_WAVEID`): every value of the pair is taken (cgshdpopsxlate),
    /// beside the other fields of the word (REALIGN_DQUADS_AFTER_N_WAVES bits 1:0, WAVE_BREAK_REGION_SIZE bits 6:5), which stay free as before.
    #[test]
    fn the_pops_collision_enables_of_pa_sc_shader_control_are_taken_in_every_combination() {
        for word in 0u32..0x80 {
            let mut r = raster_baseline();
            set(&mut r, 0x28C40, word);
            assert_eq!(raster_registers(&r, true, true), Ok(()), "{word:#x}");
        }
        for id in ["ctx-0954", "ctx-0955"] {
            let f = FIELDS.iter().find(|f| f.row == id).unwrap_or_else(|| panic!("{id}"));
            assert_eq!(f.kind, Kind::Free, "{id}");
        }
    }

    #[test]
    fn the_console_words_of_the_saves_are_all_accepted() {
        // The words the saves' draws carry (in force at every draw): the table changes nothing for them, a draw of any topology.
        let words: &[(u32, u32)] = &[
            (0x28204, 0x8000_0000), (0x28240, 0x8000_0000), (0x28250, 0x8000_0000), (0x2820C, 0xFFFF),
            (0x28234, 0x0010_003C), (0x28810, 0x0408_0000), (0x28818, 0x43F), (0x2881C, 0), (0x28830, 0x21),
            (0x28840, 0x0400_0000), (0x28A48, 2), (0x28A4C, 0x0602_0000), (0x28BE4, 0x2D), (0x28C40, 0),
            (0x28C44, 0x01FD_2002), (0x28C48, 0x03FF_0080), (0x28C4C, 0x6000), (0x28C50, 0x202),
            (0x28BE8, 0x41EA_AAAB), (0x28BEC, 0x3F80_0000), (0x28BF0, 0x4180_8887), (0x28BF4, 0x3F80_0000),
            (0x28814, 0x0100_024A), (0x28814, 0x0100_1A48), (0x28814, 0x240),
        ];
        let mut r = raster_baseline();
        for &(a, v) in words {
            set(&mut r, a, v);
            assert_eq!(raster_registers(&r, true, true), Ok(()), "{a:#x} = {v:#x}");
        }
        // The clip word: both z clip disables and the DX clip space.
        set(&mut r, 0x28810, 0x0408_0000);
        assert_eq!(raster_registers(&r, true, true), Ok(()));
    }

    #[test]
    fn window_offset_applies_to_every_scissor_that_takes_it() {
        let mut r = raster_baseline();
        for a in [0x28204, 0x28240, 0x28250] {
            set(&mut r, a, 0x8000_0000);
        }
        // No offset: any scissor words.
        set(&mut r, 0x28204, 0);
        assert_eq!(raster_registers(&r, false, false), Ok(()));
        set(&mut r, 0x28204, 0x8000_0000);
        // An offset every scissor disables is not applied.
        for off in [1, 0x10000, 0x7FFF_7FFF, 0xFFFF_FFFF] {
            set(&mut r, 0x28200, off);
            assert_eq!(raster_registers(&r, false, false), Ok(()), "{off:#x}");
        }
        // One scissor that takes it refuses the draw: the window scissor, the generic scissor, the viewport scissor (only with
        // VPORT_SCISSOR_ENABLE).
        set(&mut r, 0x28200, 0x0004_0003);
        for a in [0x28204, 0x28240] {
            let mut t = r.clone();
            set(&mut t, a, 0);
            assert_eq!(raster_registers(&t, false, false), Err(refusal::WINDOW_OFFSET), "{a:#x}");
        }
        let mut t = r.clone();
        set(&mut t, 0x28250, 0);
        assert_eq!(raster_registers(&t, false, false), Ok(()), "viewport scissor 0 is not taken without its enable");
        set(&mut t, 0x28A48, 2);
        assert_eq!(raster_registers(&t, false, false), Err(refusal::WINDOW_OFFSET));
        // The vertex window offset is `assembly`'s.
        assert_eq!(assembly(1 << 16, 0x0004_0003, 0, 0, 0xFFFF, false), Err(refusal::WINDOW_OFFSET));
    }

    #[test]
    fn a_scissor_wider_than_the_viewport_is_a_named_hole() {
        // The viewport rectangle 100, 50, 200 by 100 (x 100..300, y 50..150), the scissor in pixels x0, y0, x1, y1.
        let vp = [100.0, 50.0, 200.0, 100.0];
        for (s, hole) in [
            ((100, 50, 300, 150), false), // the same rectangle
            ((120, 60, 280, 140), false), // inside
            ((0, 0, 300, 150), true),     // reaches left and up
            ((99, 50, 300, 150), true),   // one pixel left
            ((100, 49, 300, 150), true),  // one pixel up
            ((100, 50, 301, 150), true),  // one pixel right
            ((100, 50, 300, 151), true),  // one pixel down
            ((0, 0, 1920, 1080), true),   // the whole framebuffer
            ((200, 60, 200, 140), false), // empty in x: draws nothing
            ((100, 90, 300, 90), false),  // empty in y
            ((300, 150, 100, 50), false), // inverted
        ] {
            assert_eq!(scissor_exceeds(s, vp), hole, "{s:?}");
        }
        // A flipped viewport (a negative height, the y flip of the transform) is the same rectangle.
        assert!(!scissor_exceeds((100, 50, 300, 150), [100.0, 150.0, 200.0, -100.0]));
        assert!(scissor_exceeds((100, 49, 300, 150), [100.0, 150.0, 200.0, -100.0]));
        // A viewport that is not a number is a hole for any scissor that draws.
        assert!(scissor_exceeds((0, 0, 1, 1), [f32::NAN, 0.0, 1.0, 1.0]));
    }

    #[test]
    fn the_scissor_registers_make_the_hole_after_the_framebuffer_clamp() {
        // The transform of a 1920 by 1080 viewport at the origin: scale half the extent, offset the origin plus the half extent
        // (the y scale is negative for a flip, which is the same rectangle).
        let words = |xs: f32, xo: f32, ys: f32, yo: f32| {
            let mut r = raster_baseline();
            set(&mut r, 0x28818, 0x43F);
            for (a, v) in [(0x2843C, xs), (0x28440, xo), (0x28444, ys), (0x28448, yo)] {
                set(&mut r, a, v.to_bits());
            }
            r
        };
        let area = (1920, 1080);
        let mut r = words(960.0, 960.0, -540.0, 540.0);
        // No scissor programmed: the scissor is the framebuffer, which is the viewport.
        assert!(!scissor_beyond_viewport(&r, area));
        // The window scissor narrower than the viewport: no hole.
        set(&mut r, 0x28204, 0x8000_0000 | (10 << 16) | 10);
        set(&mut r, 0x28208, (1000 << 16) | 1000);
        assert!(!scissor_beyond_viewport(&r, area));
        // A viewport smaller than the framebuffer with no scissor programmed: the scissor is the framebuffer, wider than the viewport.
        let r = words(480.0, 480.0, -270.0, 270.0);
        assert!(scissor_beyond_viewport(&r, area));
        // A scissor words that clamp to the viewport (the generic scissor 0..960 by 0..540): none.
        let mut t = r.clone();
        set(&mut t, 0x28240, 0x8000_0000);
        set(&mut t, 0x28244, (540 << 16) | 960);
        assert!(!scissor_beyond_viewport(&t, area));
        // One pixel wider.
        set(&mut t, 0x28244, (540 << 16) | 961);
        assert!(scissor_beyond_viewport(&t, area));
        // The viewport scissor counts only with its enable (PA_SC_MODE_CNTL_0.VPORT_SCISSOR_ENABLE).
        let mut t = r.clone();
        set(&mut t, 0x28250, 0x8000_0000);
        set(&mut t, 0x28254, (540 << 16) | 960);
        assert!(scissor_beyond_viewport(&t, area), "not taken without its enable");
        set(&mut t, 0x28A48, 2);
        assert!(!scissor_beyond_viewport(&t, area));
        // The scissor words wider than the framebuffer clamp to it (the area): a viewport as large as the framebuffer has no hole.
        let mut t = words(960.0, 960.0, -540.0, 540.0);
        set(&mut t, 0x28240, 0x8000_0000);
        set(&mut t, 0x28244, (4000 << 16) | 4000);
        assert!(!scissor_beyond_viewport(&t, area));
        // A transform that is not a viewport is `viewport`'s refusal, not a hole.
        set(&mut t, 0x28818, 0x41F);
        assert!(!scissor_beyond_viewport(&t, area));
    }

    #[test]
    fn the_layer_count_of_a_rendering_is_the_slice_count_every_attachment_shares() {
        // The layer output is the misc vector (bit 21) with USE_VTX_RENDER_TARGET_INDX (bit 18).
        let layer = 1 << 21 | 1 << 18;
        // A draw without the layer output: one layer, whatever the attachments' slices (as before).
        assert_eq!(vs_out_layers(0, [1, 4, 9], 256), Ok(None));
        assert_eq!(vs_out_layers(1 << 21 | 1 << 19, [4, 4], 256), Ok(None), "the viewport index is no layer");
        assert_eq!(vs_out_layers(1 << 18, [4, 4], 256), Ok(None), "the layer bit without the misc vector writes nothing");
        // The layer output with one slice on every attachment (or none): the only layer is 0, the rendering is as it was.
        assert_eq!(vs_out_layers(layer, [1, 1, 1], 256), Ok(None));
        assert_eq!(vs_out_layers(layer, [], 256), Ok(None));
        // The same count on every attachment: that many layers, any count up to the device's limit.
        for n in [2u32, 3, 6, 255, 256] {
            assert_eq!(vs_out_layers(layer, [n], 256), Ok(Some(n)), "{n}");
            assert_eq!(vs_out_layers(layer, [n, n, n], 256), Ok(Some(n)), "{n}");
            assert_eq!(vs_out_layers(layer | 1 << 16 | 1 << 19 | 0xFF, [n, n], 256), Ok(Some(n)), "other outputs change nothing");
        }
        // Counts that differ, in either order and anywhere in the list: no state.
        for counts in [[4, 1], [1, 4], [4, 5], [2, 2]] {
            let want = if counts[0] == counts[1] { Ok(Some(2)) } else { Err(refusal::VS_OUT_LAYER_COUNTS) };
            assert_eq!(vs_out_layers(layer, counts, 256), want, "{counts:?}");
        }
        assert_eq!(vs_out_layers(layer, [4, 4, 5], 256), Err(refusal::VS_OUT_LAYER_COUNTS));
        // A made-up device report: more layers than maxFramebufferLayers, and a report with no limit stated.
        assert_eq!(vs_out_layers(layer, [257, 257], 256), Err(refusal::VS_OUT_DEVICE_LAYERS));
        assert_eq!(vs_out_layers(layer, [2], 0), Err(refusal::VS_OUT_DEVICE_LAYERS));
        assert_eq!(vs_out_layers(layer, [1], 0), Ok(None), "one slice needs no layer limit");
        assert_eq!(vs_out_layers(0, [2], 0), Ok(None), "no layer output asks nothing of the device");
    }

    #[test]
    fn the_depth_clamp_of_a_viewport_is_the_range_vulkan_clamps_it_to() {
        let (z0, z1, half) = (0f32.to_bits(), 1f32.to_bits(), 0.5f32.to_bits());
        let clamp = 3 << 26;
        // No Z clip disable: no clamp, whatever the registers say.
        assert!(viewport_clamp_matches(0, f32::NAN.to_bits(), z0, [z0, z1], None));
        for clip in [1 << 26, 1 << 27, clamp] {
            // The viewport's own range: [min, max] of its depth words, either order.
            assert!(viewport_clamp_matches(clip, z0, z1, [z0, z1], None), "{clip:#x}");
            assert!(viewport_clamp_matches(clip, z0, z1, [z1, z0], None), "{clip:#x}");
            assert!(!viewport_clamp_matches(clip, z0, half, [z0, z1], None), "another range than the viewport's: {clip:#x}");
            assert!(!viewport_clamp_matches(clip, half, z1, [z0, z1], None), "{clip:#x}");
            // One user range for every viewport (VK_EXT_depth_clamp_control): the viewport's registers must be that range.
            assert!(viewport_clamp_matches(clip, z0, half, [z0, z1], Some([z0, half])), "{clip:#x}");
            assert!(!viewport_clamp_matches(clip, z0, z1, [z0, z1], Some([z0, half])), "{clip:#x}");
            // An unordered or non-number range is not a clamp.
            assert!(!viewport_clamp_matches(clip, z1, z0, [z0, z1], None), "{clip:#x}");
            assert!(!viewport_clamp_matches(clip, f32::NAN.to_bits(), z1, [z0, z1], None), "{clip:#x}");
        }
    }

    #[test]
    fn a_viewport_slot_is_unprogrammed_only_with_all_six_words_zero() {
        assert!(viewport_unprogrammed([0; 6]));
        for k in 0..6 {
            for w in [1u32, 0x8000_0000, 0x3F80_0000, u32::MAX] {
                let mut words = [0u32; 6];
                words[k] = w;
                assert!(!viewport_unprogrammed(words), "word {k} = {w:#x}");
            }
        }
        // The six words of slot n are at 0x2843C + 0x18 n (slot 0 the draw's own).
        let mut r = raster_baseline();
        for n in 0..VIEWPORTS as u32 {
            for k in 0..6u32 {
                set(&mut r, 0x2843C + 0x18 * n + 4 * k, (n << 8) | k);
            }
        }
        for n in 0..VIEWPORTS as u32 {
            assert_eq!(viewport_words(&r, n), [0, 1, 2, 3, 4, 5].map(|k| (n << 8) | k), "slot {n}");
        }
    }

    #[test]
    fn each_viewport_has_its_own_scissor_hole() {
        // Viewport 0 is a 1920 by 1080 rectangle at the origin and viewport 2 a 100 by 100 one at (200, 200).
        let mut r = raster_baseline();
        set(&mut r, 0x28818, 0x43F);
        for (a, v) in [(0x2843C, 960.0f32), (0x28440, 960.0), (0x28444, -540.0), (0x28448, 540.0)] {
            set(&mut r, a, v.to_bits());
        }
        for (k, v) in [50.0f32, 250.0, -50.0, 250.0].into_iter().enumerate() {
            set(&mut r, 0x2843C + 0x18 * 2 + 4 * k as u32, v.to_bits());
        }
        let area = (1920, 1080);
        // No scissor programmed: viewport 0's rectangle is the framebuffer, viewport 2's is smaller than the framebuffer the scissor falls back to.
        assert!(!scissor_beyond_viewport_n(&r, area, 0));
        assert!(scissor_beyond_viewport_n(&r, area, 2));
        // Viewport 1 was never programmed: it is no viewport, so it makes no hole of its own.
        assert!(!scissor_beyond_viewport_n(&r, area, 1));
        // The viewport scissors count with their enable; viewport 2's own scissor is 0x28250 + 16.
        set(&mut r, 0x28A48, 2);
        set(&mut r, 0x28250 + 16, (200 << 16) | 200);
        set(&mut r, 0x28254 + 16, (300 << 16) | 300);
        assert!(!scissor_beyond_viewport_n(&r, area, 2), "the scissor is the viewport's rectangle");
        set(&mut r, 0x28254 + 16, (300 << 16) | 301);
        assert!(scissor_beyond_viewport_n(&r, area, 2), "one pixel wider than viewport 2");
        assert!(!scissor_beyond_viewport_n(&r, area, 0), "viewport 0's scissor is its own (unprogrammed: the framebuffer)");
        assert_eq!(scissor_beyond_viewport(&r, area), scissor_beyond_viewport_n(&r, area, 0));
        // The transform bits of PA_CL_VTE_CNTL are every viewport's: with the Z offset disabled (a transform of its own, `pastate::vte_words`) the hole stays;
        // with a vertex format bit the viewport is the refusal's, no hole.
        set(&mut r, 0x28818, 0x41F);
        assert!(scissor_beyond_viewport_n(&r, area, 2));
        set(&mut r, 0x28818, 0x53F);
        assert!(!scissor_beyond_viewport_n(&r, area, 2));
    }

    #[test]
    fn the_guard_band_is_at_least_the_viewport() {
        for a in [0x28BE8, 0x28BEC, 0x28BF0, 0x28BF4] {
            for (v, ok) in [(1f32, true), (8190f32, true), (1.5, true), (0.99, false), (0.0, false), (-1.0, false), (f32::NAN, false), (f32::INFINITY, false), (f32::NEG_INFINITY, false)] {
                let mut r = raster_baseline();
                set(&mut r, a, v.to_bits());
                assert_eq!(raster_registers(&r, false, false), if ok { Ok(()) } else { Err(refusal::GUARD_BAND) }, "{a:#x} = {v}");
            }
        }
    }

    #[test]
    fn viewports_above_zero_are_not_reached() {
        // The viewport index is the only way a draw reaches viewport 1..15 (`vs_out_viewports`); a draw without it reads none of them, so the
        // scissor, depth range and transform words of viewports 1..15 hold any value it does not read.
        assert!(!vs_out_viewports(0) && !vs_out_viewports(1 << 19), "the index bit alone, without the misc vector, writes nothing");
        let mut r = raster_baseline();
        for i in 1..16 {
            set(&mut r, 0x28250 + 8 * i, 0x1234_5678 ^ i);
            set(&mut r, 0x28254 + 8 * i, 0x7654_3210 ^ i);
            set(&mut r, 0x282D0 + 8 * i, 0x7FC0_0000);
            set(&mut r, 0x282D4 + 8 * i, 0x7F80_0000);
            for k in 0..6 {
                set(&mut r, 0x2843C + 0x18 * i + 4 * k, 0x7FC0_0000 | i);
            }
        }
        assert_eq!(raster_registers(&r, true, true), Ok(()));
    }

    #[test]
    fn every_clip_rule_but_pass_all_is_refused() {
        let ok = |rule| assembly(0, 0, 0, 0, rule, false);
        assert_eq!(ok(0xFFFF), Ok(()));
        assert_eq!(ok(0xFFFF | 0xABCD_0000), Ok(()), "the rule is the low sixteen bits");
        for i in 0..16 {
            assert_eq!(ok(1 << i), Err(refusal::CLIPRECT_RULE), "rule {:#x}", 1 << i);
            assert_eq!(ok(0xFFFF & !(1 << i)), Err(refusal::CLIPRECT_RULE), "rule {:#x}", 0xFFFF & !(1 << i));
        }
        assert_eq!(ok(0), Err(refusal::CLIPRECT_RULE));
        // With the pass-all rule the four rectangles' corners are not read (`Kind::Gated`, in the table test).
    }

    #[test]
    fn every_vs_out_bit_is_refused_alone() {
        let (tri, lines) = (false, true);
        for bit in 0..16 {
            assert_eq!(assembly(0, 0, 1 << bit, 0, 0xFFFF, tri), Ok(()), "clip or cull distance bit {bit} is an output of the stage");
        }
        // The edge flag: an output where the polygon mode is fill (inert), a named refusal in any other mode. The layer and the viewport index are
        // `vs_out_layers` and `vs_out_viewports`' rules, no refusal of this function.
        assert_eq!(vs_out_outputs(1 << 17, false), Err(refusal::VS_OUT_EDGE_FLAG));
        assert_eq!(vs_out_outputs(1 << 17, true), Ok(()));
        for bit in [16, 18, 19, 21, 22, 23] {
            assert_eq!(vs_out_outputs(1 << bit, false), Ok(()), "bit {bit} is not the edge flag");
        }
        assert_eq!(vs_out_outputs(0x00EF_FFFF & !(1 << 17), false), Ok(()), "every other bit with a mode that is not fill");
        assert_eq!(vs_out_outputs(0, false), Ok(()), "no output, nothing to place");
        for (bit, name) in [(20, refusal::VS_OUT_KILL)] {
            assert_eq!(assembly(0, 0, 1 << bit, 0, 0xFFFF, tri), Err(name), "bit {bit}");
        }
        assert_eq!(assembly(0, 0, 1 << 27, 0, 0xFFFF, lines), Err(refusal::VS_OUT_LINE_WIDTH));
        assert_eq!(assembly(0, 0, 1 << 27, 0, 0xFFFF, tri), Ok(()));
        // The vertex point size (bit 16) matters to a point draw only.
        let p = vk::PrimitiveTopology::POINT_LIST;
        let unit = (8 | (8 << 16), 8 | (8 << 16));
        assert_eq!(points(p, vk::PolygonMode::FILL, 1 << 16, unit.0, unit.1), Ok(POINT_SIZE_VERTEX));
        assert_eq!(points(vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::FILL, 1 << 16, unit.0, unit.1), Ok(8));
        // The geometry cut flag output (bit 25) is gated behind the refused geometry stage (covpa2r); the misc, clip distance slot and side bus enables and
        // the shading rate combiner bypasses are carried by the outputs above and read by nothing alone.
        for bit in [17, 21, 22, 23, 24, 25, 29, 30] {
            let mut r = raster_baseline();
            set(&mut r, 0x2881C, 1 << bit);
            assert_eq!(raster_registers(&r, false, false), Ok(()), "bit {bit}");
            assert_eq!(assembly(0, 0, 1 << bit, 0, 0xFFFF, lines), Ok(()), "bit {bit}");
        }
    }

    #[test]
    fn each_point_size_field_is_a_size_a_clamp_or_a_named_refusal() {
        let p = vk::PrimitiveTopology::POINT_LIST;
        let fill = vk::PolygonMode::FILL;
        let wide = 0xFFFF_0000u32; // the register's default limits: 0..65535
        // WIDTH and HEIGHT each value, together: the half size in 12.4 fixed point (size / 8 pixels); apart: a rectangle, named.
        for v in 0..64u32 {
            let both = v | (v << 16);
            assert_eq!(points(p, fill, 0, both, wide), if v == 0 { Err(refusal::POINT_SIZE_ZERO) } else { Ok(v as u16) }, "size {v}");
            if v != 8 {
                assert_eq!(points(p, fill, 0, v | (8 << 16), wide), Err(refusal::POINT_SIZE_RECT), "HEIGHT {v}");
                assert_eq!(points(p, fill, 0, 8 | (v << 16), wide), Err(refusal::POINT_SIZE_RECT), "WIDTH {v}");
            }
        }
        // The largest value of the fields.
        assert_eq!(points(p, fill, 0, 0xFFFF | (0xFFFF << 16), wide), Ok(0xFFFF));
        // MIN_SIZE and MAX_SIZE against a size of 8 (one pixel): the limits clamp it; a minimum above the maximum is named.
        let one = 8 | (8 << 16);
        for v in 0..64u32 {
            assert_eq!(points(p, fill, 0, one, v | (16 << 16)), if v > 16 { Err(refusal::POINT_SIZE_LIMITS) } else { Ok(v.max(8) as u16) }, "MIN_SIZE {v}");
            assert_eq!(points(p, fill, 0, one, (v << 16) | 4), if v >= 4 { Ok(v.min(8).max(4) as u16) } else { Err(refusal::POINT_SIZE_LIMITS) }, "MAX_SIZE {v}");
        }
        // A limit that makes the size zero: named.
        assert_eq!(points(p, fill, 0, one, 0), Err(refusal::POINT_SIZE_ZERO));
        // The vertex stage's size (USE_VTX_POINT_SIZE): the program's, whatever PA_SU_POINT_SIZE holds (a rectangle, zero); the limits still clamp it
        // (`State::point_limits`), and a pair with MIN_SIZE above MAX_SIZE has no clamp.
        for size in [one, 0, 8 | (16 << 16), 3 | (0xFFFF << 16)] {
            assert_eq!(points(p, fill, 1 << 16, size, wide), Ok(POINT_SIZE_VERTEX), "size word {size:#x}");
            assert_eq!(points(p, fill, 1 << 16, size, 9 | (8 << 16)), Err(refusal::POINT_SIZE_LIMITS), "size word {size:#x}");
        }
        for v in 0..64u32 {
            let limits = v | (16 << 16);
            assert_eq!(points(p, fill, 1 << 16, one, limits), if v > 16 { Err(refusal::POINT_SIZE_LIMITS) } else { Ok(POINT_SIZE_VERTEX) }, "MIN_SIZE {v}");
        }
        assert_eq!(points(vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::POINT, 1 << 16, 0, wide), Ok(POINT_SIZE_VERTEX), "the point polygon mode too");
        // Bit 16 alone is no point draw: a list or fill draw reads no point register.
        assert_eq!(points(vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::FILL, 1 << 16, 0, 0), Ok(8));
        // The point polygon mode takes the same size, with any topology; a draw of neither reads no point register.
        assert_eq!(points(vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::POINT, 0, 16 | (16 << 16), wide), Ok(16));
        assert_eq!(points(vk::PrimitiveTopology::LINE_STRIP, vk::PolygonMode::POINT, 0, 0, 0), Err(refusal::POINT_SIZE_ZERO));
        for t in [vk::PrimitiveTopology::LINE_LIST, vk::PrimitiveTopology::TRIANGLE_LIST, vk::PrimitiveTopology::TRIANGLE_STRIP] {
            assert_eq!(points(t, fill, 1 << 16, 3, 0x0001_0002), Ok(8), "{t:?} reads none");
        }
        // The point clip radius words are the table's: read by a point draw only.
        for a in [0x287D4, 0x287D8, 0x287DC, 0x287E0] {
            let mut r = raster_baseline();
            set(&mut r, a, 1f32.to_bits());
            assert!(raster_registers(&r, false, true).is_err(), "{a:#x}");
            assert_eq!(raster_registers(&r, true, false), Ok(()), "{a:#x}");
        }
    }

    #[test]
    fn each_viewport_word_is_a_unit_or_refused() {
        let ok = console(960.0, 540.0, 1.0, 0.0);
        let [xs, xo, ys, yo, zs, zo] = [0, 1, 2, 3, 4, 5];
        for (i, name) in [(xs, "xscale"), (xo, "xoffset"), (ys, "yscale"), (yo, "yoffset")] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut w = ok;
                w[i] = bad.to_bits();
                assert_eq!(viewport(0x3F, w, true, false), Err(refusal::VIEWPORT_SCALE), "{name} {bad}");
            }
        }
        for i in [xs, ys] {
            let mut w = ok;
            w[i] = 0f32.to_bits();
            assert_eq!(viewport(0x3F, w, true, false), Err(refusal::VIEWPORT_SCALE));
        }
        for i in [zs, zo] {
            for bad in [f32::NAN, f32::INFINITY, 4.0, -4.0] {
                let mut w = ok;
                w[i] = bad.to_bits();
                assert_eq!(viewport(0x3F, w, false, false), Err(refusal::VIEWPORT_DEPTH_RANGE), "fixed point depth, word {i} = {bad}");
            }
            let mut w = ok;
            w[i] = f32::NAN.to_bits();
            assert_eq!(viewport(0x3F, w, true, false), Err(refusal::VIEWPORT_DEPTH_RANGE), "float depth, word {i} = NaN");
        }
    }

    #[test]
    fn every_aa_mask_pixel_must_equal_the_first() {
        // PA_SC_AA_MASK_X1Y0 is the high half of the first word, X0Y1 the low and X1Y1 the high half of the second.
        let m = 0x1234u32;
        let same = (m | m << 16, m | m << 16);
        assert_eq!(sample_mask(same.0, same.1), Ok([m | 0xFFFF_0000, !0]));
        for bit in 0..16 {
            for (w0, w1) in [(same.0 ^ (1 << (16 + bit)), same.1), (same.0, same.1 ^ (1 << bit)), (same.0, same.1 ^ (1 << (16 + bit)))] {
                assert_eq!(sample_mask(w0, w1), Err(refusal::SAMPLE_MASK_PIXELS), "{w0:#x} {w1:#x}");
            }
        }
    }

    #[test]
    fn each_alpha_to_mask_field_changes_nothing_but_the_enable() {
        // ALPHA_TO_MASK_OFFSET0..3 are two bits each from bit 8, OFFSET_ROUND is bit 16; RADV's words are 3, 1, 0, 2 and 1. Any value of any field is the
        // same alpha to coverage as RADV's word (the dither is the card's own conversion).
        let radv = [(8, 2, 3), (10, 2, 1), (12, 2, 0), (14, 2, 2), (16, 1, 1)];
        let word = radv.iter().fold(1u32, |w, &(lo, _, v)| w | v << lo);
        assert_eq!(alpha_to_coverage(word, 0), Ok(true));
        for &(lo, bits, _) in &radv {
            for v in 0..(1u32 << bits) {
                let w = word & !(((1 << bits) - 1) << lo) | v << lo;
                assert_eq!(alpha_to_coverage(w, 0), Ok(true), "field at {lo} = {v}");
            }
        }
    }

    #[test]
    fn each_streamout_config_field_is_refused_alone() {
        // STREAMOUT_0..3_EN bits 0..3, RAST_STREAM bits 4..6, EN_PRIMS_NEEDED_CNT bit 7, RAST_STREAM_MASK bits 8..11, and
        // USE_RAST_STREAM_MASK bit 31: any set bit is stream output, which the device is not brought up with.
        assert_eq!(assembly(0, 0, 0, 0, 0xFFFF, false), Ok(()));
        for (lo, bits) in [(0, 1), (1, 1), (2, 1), (3, 1), (4, 3), (7, 1), (8, 4), (31, 1)] {
            for v in 1..(1u32 << bits) {
                assert_eq!(assembly(0, 0, 0, v << lo, 0xFFFF, false), Err(refusal::STREAMOUT), "field at {lo} = {v}");
            }
        }
    }

    #[test]
    fn the_uconfig_raster_state_registers_are_stored_and_read_by_nothing_in_the_draw_state() {
        // PA_SU_LINE_STIPPLE_VALUE, PA_SC_LINE_STIPPLE_STATE, PA_SC_SCREEN_EXTENT_MIN/MAX_0/1 and the three trap screen register
        // sets (uconfig registers 0x30A00..0x30AD0): the register file stores them and returns them by address, and no
        // draw-state rule reads them.
        let addrs = [
            0x30A00, 0x30A04, 0x30A10, 0x30A14, 0x30A18, 0x30A2C, 0x30A80, 0x30A84, 0x30A88, 0x30A8C, 0x30A90, 0x30AA0, 0x30AA4, 0x30AA8, 0x30AAC,
            0x30AB0, 0x30AC0, 0x30AC4, 0x30AC8, 0x30ACC, 0x30AD0,
        ];
        let mut r = raster_baseline();
        for (i, a) in addrs.into_iter().enumerate() {
            for v in [0, !0, 0x1234_5678 ^ i as u32] {
                assert!(r.write_by_addr(a, v), "{a:#x}");
                assert_eq!(r.by_addr(a), v, "{a:#x} read back");
                assert_eq!(raster_registers(&r, true, true), Ok(()), "{a:#x} = {v:#x}");
            }
        }
    }

    /// The production register states the draw path starts from: a new queue, a new queue after its first CLEAR_STATE (the console's values, then
    /// Mesa's, then AMD's reset value), and a queue after an ACB_RESET (the context file as it was).
    fn production_states() -> Vec<(&'static str, Regs)> {
        let mut cleared = Regs::fresh();
        cleared.clear_context();
        let mut reset = Regs::fresh();
        reset.clear_sh();
        vec![("fresh", Regs::fresh()), ("cleared", cleared), ("acb reset", reset)]
    }

    /// Every field of `FIELDS` that must hold a value (`Kind::Is`), on every register instance the production states hold a value of, holds
    /// it: a console default, Mesa's clear-state value or AMD's reset value that met a refusing rule would refuse the first draw of a queue
    /// that never wrote the register. The fields are checked for every draw kind (lines and points too).
    #[test]
    fn every_context_default_of_the_production_states_meets_the_raster_rules() {
        let mut bad = Vec::new();
        let mut checked = 0;
        for (state, r) in production_states() {
            for f in FIELDS {
                let Kind::Is(want) = f.kind else { continue };
                // The linear-attribute clip rule is read only for a pixel stage with a linear input; a default queue has none (SPI_PS_INPUT_ENA 0).
                if matches!(f.when, Need::LinearInputs) && !crate::gpu::native_frame::pastate::linear_inputs(r.get(Space::Ctx, (crate::gpu::native_frame::pastate::SPI_PS_INPUT_ENA - 0x28000) / 4)) {
                    continue;
                }
                let m = if f.bits >= 32 { !0 } else { (1u32 << f.bits) - 1 };
                for k in 0..f.count {
                    let a = f.addr + k * f.stride;
                    let i = (a - 0x28000) / 4;
                    if !r.proven(Space::Ctx, i) {
                        continue;
                    }
                    checked += 1;
                    let got = (r.get(Space::Ctx, i) >> f.lo) & m;
                    if got != want {
                        bad.push(format!("{} [{a:#x}] = {got:#x}, must be {want:#x}", f.name));
                    }
                }
            }
        }
        assert!(checked > 100, "{checked}");
        // No exception: every console default meets its rule (the PA_SC_LINE_CNTL default 0x1000 sets DX10_DIAMOND_TEST_ENA, which is
        // the Vulkan Bresenham line mode by `line_mode`, not a refusal).
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// PA_SC_LINE_CNTL.DX10_DIAMOND_TEST_ENA and PERPENDICULAR_ENDCAP_ENA (rows ctx-0900 and ctx-0899): every combination of the two fields
    /// maps to the Vulkan line mode `line_mode` documents, in every state of the other bits of the word; a draw without lines has the
    /// default mode whatever the register holds.
    #[test]
    fn the_line_cntl_fields_map_to_the_vulkan_line_rasterization_mode() {
        use vk::LineRasterizationModeEXT as M;
        // (diamond, end caps) -> mode: (0, 0) is DEFAULT (RADV writes 0 for DEFAULT), (1, 0) the diamond-exit Bresenham mode,
        // (0, 1) RECTANGULAR (RADV: PERPENDICULAR_ENDCAP_ENA = RECTANGULAR); both is a named refusal.
        let rows = [
            (0, 0, Ok(M::DEFAULT)),
            (1, 0, Ok(M::BRESENHAM)),
            (0, 1, Ok(M::RECTANGULAR)),
            (1, 1, Err(refusal::LINE_MODE_COMBINED)),
        ];
        // The other fields of the register (EXPAND_LINE_WIDTH 9, LAST_PIXEL 10, EXTRA_DX_DY_PRECISION 13) and the unnamed bits do not
        // change the mode (the `Kind::Is(0)` rows refuse them separately, in `raster_registers`).
        let others = [0u32, 1 << 9, 1 << 10, 1 << 13, 0xFFFF_E1FF, 0xFFFF_0000, 0x1FF];
        for (diamond, endcap, want) in rows {
            for other in others {
                let word = other & !(3 << 11) | (diamond << 12) | (endcap << 11);
                assert_eq!(line_mode(word, true), want, "{word:#x}");
                assert_eq!(line_mode(word, false), Ok(M::DEFAULT), "{word:#x} without lines");
            }
        }
        // Rows ctx-0899 and ctx-0900 are the mode's fields: not read by `raster_registers` whatever they hold, the neighbours still are.
        for row in ["ctx-0899", "ctx-0900"] {
            let f = FIELDS.iter().find(|f| f.row == row).unwrap();
            assert!(matches!(f.kind, Kind::Mode) && f.when == Need::Lines && f.addr == 0x28BDC, "{row}");
            for v in 0..2 {
                let mut r = raster_baseline();
                put(&mut r, f, 0, v);
                assert_eq!(raster_registers(&r, true, true), Ok(()), "{row} = {v}");
            }
        }
        for row in ["ctx-0897", "ctx-0898", "ctx-0901"] {
            let f = FIELDS.iter().find(|f| f.row == row).unwrap();
            let mut r = raster_baseline();
            put(&mut r, f, 0, 1);
            assert_eq!(raster_registers(&r, true, false), Err(f.refusal), "{row}");
        }
    }

    /// The console's queue-start line state (PA_SC_LINE_CNTL 0x1000, DX10_DIAMOND_TEST_ENA 1): a line draw that never writes the register
    /// is the Bresenham mode, and a triangle draw is the default mode; the raster rules accept it for a line draw.
    #[test]
    fn a_line_draw_that_never_writes_pa_sc_line_cntl_takes_the_console_default_line_mode() {
        use vk::LineRasterizationModeEXT as M;
        for (state, r) in production_states() {
            let i = (0x28BDC - 0x28000) / 4;
            if !r.proven(Space::Ctx, i) {
                continue;
            }
            let word = r.get(Space::Ctx, i);
            assert_eq!(line_mode(word, true), Ok(if word & (1 << 12) != 0 { M::BRESENHAM } else { M::DEFAULT }), "{state} {word:#x}");
            assert_eq!(line_mode(word, false), Ok(M::DEFAULT), "{state}");
            assert!(word == 0x1000 || word == 0, "{state} {word:#x}");
        }
        let fresh = Regs::fresh();
        assert_eq!(fresh.get(Space::Ctx, (0x28BDC - 0x28000) / 4), 0x1000);
        // The register's other fields at their console value (zero): the line draw is not refused by `raster_registers`.
        let mut r = raster_baseline();
        set(&mut r, 0x28BDC, 0x1000);
        assert_eq!(raster_registers(&r, true, false), Ok(()));
    }

    /// The rules that are functions of a register's value (`assembly`, `points`, `line_width`, `sample_mask`, `alpha_to_coverage`, `logic_op`,
    /// `shader_control`, `viewport`) met with the value the production states hold in the registers they read: a value the console names (nonzero
    /// or zero) is in force at queue start, so each rule must take it (the registers are named in each rule's own doc).
    #[test]
    fn every_context_default_of_the_production_states_meets_the_value_rules() {
        let at = |r: &Regs, a: u32| r.get(Space::Ctx, (a - 0x28000) / 4);
        let named = |r: &Regs, a: u32| r.proven(Space::Ctx, (a - 0x28000) / 4);
        for (state, r) in production_states() {
            // Registers a rule reads that this state holds a value for are all taken; a register not held is not the state's (the draw refuses it unwritten).
            if named(&r, 0x28B70) {
                assert_eq!(alpha_to_coverage(at(&r, 0x28B70), at(&r, 0x2880C)), Ok(false), "{state} DB_ALPHA_TO_MASK");
            }
            if named(&r, 0x28C38) && named(&r, 0x28C3C) {
                assert!(sample_mask(at(&r, 0x28C38), at(&r, 0x28C3C)).is_ok(), "{state} PA_SC_AA_MASK");
            }
            if named(&r, 0x28808) {
                assert!(logic_op((at(&r, 0x28808) >> 16) & 0xFF).is_ok(), "{state} CB_COLOR_CONTROL ROP3");
            }
            if named(&r, 0x28A08) {
                for lines in [false, true] {
                    assert!(line_width(at(&r, 0x28A08), lines).is_ok(), "{state} PA_SU_LINE_CNTL lines={lines}");
                }
            }
            if named(&r, 0x28A00) && named(&r, 0x28A04) && named(&r, 0x2881C) {
                for t in [vk::PrimitiveTopology::POINT_LIST, vk::PrimitiveTopology::TRIANGLE_LIST] {
                    assert!(points(t, vk::PolygonMode::FILL, at(&r, 0x2881C), at(&r, 0x28A00), at(&r, 0x28A04)).is_ok(), "{state} points {t:?}");
                }
            }
            if named(&r, 0x2880C) {
                assert_eq!(shader_control(at(&r, 0x2880C), at(&r, 0x28B70)), Ok(()), "{state} DB_SHADER_CONTROL");
            }
            if named(&r, 0x28814) && named(&r, 0x2881C) && named(&r, 0x28B94) && named(&r, 0x2820C) && named(&r, 0x28238) {
                for lines in [false, true] {
                    assert_eq!(assembly(at(&r, 0x28814), at(&r, 0x28238), at(&r, 0x2881C), at(&r, 0x28B94), at(&r, 0x2820C), lines), Ok(()), "{state} assembly lines={lines}");
                }
            }
            if named(&r, 0x28818) {
                let vte = at(&r, 0x28818);
                assert_eq!(vte & 0x3F, 0x3F, "{state} PA_CL_VTE_CNTL transform enables");
                assert_eq!(vte & 0x300, 0, "{state} PA_CL_VTE_CNTL vertex formats");
            }
        }
    }
}
