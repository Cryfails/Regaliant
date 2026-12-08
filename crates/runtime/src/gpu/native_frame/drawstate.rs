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
use crate::gpu::native_pass::direct::part::StencilWords;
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
    /// Depth bias with a PA_SU_POLY_OFFSET_DB_FMT_CNTL that is not the one RADV writes for the bound depth format.
    pub const DEPTH_BIAS_FORMAT: &str = "depth_bias_format_unproven";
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
    /// Primitive restart enabled for a list topology: where the hardware restarts a list is not defined by a source.
    pub const RESTART_LIST: &str = "primitive_restart_list_unproven";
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
    pub const CLAMP_OFF: &str = "depth_clip_off_clamp_off";
    pub const CLAMP_RANGE: &str = "depth_clamp_range_differs";
    pub const SAMPLE_MASK_PIXELS: &str = "sample_mask_pixels_differ";
    pub const ALPHA_TO_MASK_DITHER: &str = "alpha_to_mask_dither_unmodeled";
    pub const LOGIC_OP_UNNAMED: &str = "logic_op_unnamed";
    pub const LOGIC_OP_SLOTS: &str = "logic_op_slots_differ";
    pub const LOGIC_OP_BLEND: &str = "logic_op_with_blend";
    pub const LOGIC_OP_FLOAT: &str = "logic_op_float_target";
    pub const BLEND_INTEGER: &str = "blend_integer_target";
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
    pub const STREAMOUT: &str = "streamout_unsupported";
    pub const PROVOKING_LAST: &str = "provoking_vertex_last";
    pub const PERSP_CORR_OFF: &str = "perspective_correction_disabled";
    pub const WINDOW_OFFSET: &str = "window_offset_nonzero";
    pub const VS_OUT_DISTANCE: &str = "vs_out_unsupported:clip_cull_distance";
    pub const VS_OUT_LAYER: &str = "vs_out_unsupported:render_target_index";
    pub const VS_OUT_VIEWPORT: &str = "vs_out_unsupported:viewport_index";
    pub const VS_OUT_KILL: &str = "vs_out_unsupported:kill_flag";
    pub const VS_OUT_RATE: &str = "vs_out_unsupported:shading_rate";
    pub const CLIPRECT_RULE: &str = "cliprect_rule_unmodeled";
    pub const VS_OUT_LINE_WIDTH: &str = "vs_out_unsupported:line_width";
    pub const POINT_SIZE: &str = "point_size_unwritten";
    pub const PS_MASK_EXPORT: &str = "ps_sample_mask_export";
}

/// The primitive type (VGT_PRIMITIVE_TYPE.PRIM_TYPE, enum `VGT_DI_PRIM_TYPE`): its Vulkan topology, or `Rect` (the rectangle
/// types 7 and 17, which the translator lane's rectangle expansion owns), or the named reason there is none
/// (`tables::primitive_topology`, which holds the enum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prim {
    Topology(vk::PrimitiveTopology),
    Rect,
}

pub fn primitive(prim: u32) -> Result<Prim, &'static str> {
    use refusal as r;
    if matches!(prim, 7 | 17) {
        return Ok(Prim::Rect);
    }
    match tables::primitive_topology(prim) {
        Ok(t) => Ok(Prim::Topology(t)),
        Err(_) => Err(match prim {
            0 => r::PRIMITIVE_NONE,
            9 => r::PRIMITIVE_PATCH,
            10..=13 => r::PRIMITIVE_ADJACENCY,
            16 => r::PRIMITIVE_TRI_WFLAGS,
            18 => r::PRIMITIVE_LINE_LOOP,
            19 | 20 => r::PRIMITIVE_QUAD,
            21 => r::PRIMITIVE_POLYGON,
            _ => r::PRIMITIVE_UNDEFINED,
        }),
    }
}

/// Whether the topology is a strip or fan (Vulkan's restart applies to these without a feature).
pub fn restarts(topology: vk::PrimitiveTopology) -> bool {
    matches!(topology, vk::PrimitiveTopology::LINE_STRIP | vk::PrimitiveTopology::TRIANGLE_STRIP | vk::PrimitiveTopology::TRIANGLE_FAN)
}

/// Primitive restart: GE_MULTI_PRIM_IB_RESET_EN.RESET_EN (bit 0) on an indexed draw. Vulkan's restart is defined for the strip
/// and fan topologies (a list needs `primitiveTopologyListRestart`, which the device is not brought up with), so a list
/// with the restart enabled is refused by name. A draw that is not indexed has no index to compare.
pub fn restart(reset_en: u32, topology: vk::PrimitiveTopology, indexed: bool) -> Result<bool, &'static str> {
    if reset_en & 1 == 0 || !indexed {
        return Ok(false);
    }
    if restarts(topology) {
        Ok(true)
    } else {
        Err(refusal::RESTART_LIST)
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
    if !s_test {
        return Ok([StencilWords::default(); 2]);
    }
    // The depth test can reject a fragment when it is on and not ALWAYS (ZFUNC bits 4..6), or the depth bounds test is on
    // (bit 3).
    let depth_can_fail = (z_test && (dctl >> 4) & 7 != 7) || dctl & (1 << 3) != 0;
    let front = face(sctl & 0xFFF, dctl >> 8, refm, depth_can_fail)?;
    let back = if dctl & (1 << 7) != 0 { face((sctl >> 12) & 0xFFF, dctl >> 20, refm_bf, depth_can_fail)? } else { front };
    Ok([front, back])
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
    match (mode >> 3) & 3 {
        0 => return Ok(vk::PolygonMode::FILL),
        1 => {}
        _ => return Err("polygon_mode_unsupported"),
    }
    let ty = |t: u32| match t & 7 {
        0 => Ok(vk::PolygonMode::POINT),
        1 => Ok(vk::PolygonMode::LINE),
        2 => Ok(vk::PolygonMode::FILL),
        _ => Err(refusal::POLYGON_PTYPE),
    };
    let (front, back) = (ty(mode >> 5)?, ty(mode >> 8)?);
    match visible_faces(mode, rect) {
        (true, true) if front != back => Err(refusal::POLYGON_FACES),
        (true, _) => Ok(front),
        (false, true) => Ok(back),
        (false, false) => Ok(vk::PolygonMode::FILL),
    }
}

// ---------------------------------------------------------------------------------------------
// Depth bias
// ---------------------------------------------------------------------------------------------

/// The depth bias state: (enabled, [constant factor, clamp, slope factor] as f32 bits, approximated).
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
pub fn depth_bias(regs: &Regs, mode: u32, rect: bool, depth: Option<vk::Format>) -> Result<(bool, Option<[u32; 3]>, bool), &'static str> {
    // A draw with no depth attachment has nothing to bias (whatever the faces say).
    if depth.is_none() {
        return Ok((false, None, false));
    }
    let (front, back) = visible_faces(mode, rect);
    let en = |bit: u32| mode & (1 << bit) != 0;
    let [clamp, front_scale, front_offset, back_scale, back_offset] = [0x28B7C, 0x28B80, 0x28B84, 0x28B88, 0x28B8C].map(|a| ctx(regs, a));
    // The face the state is taken from, and whether the other rasterized face has the same state.
    let (enabled, scale, offset, approx) = match (front, back) {
        (false, false) => return Ok((false, None, false)),
        (true, false) => (en(11), front_scale, front_offset, false),
        (false, true) => (en(12), back_scale, back_offset, false),
        (true, true) => {
            let same = en(11) == en(12) && (!en(11) || (front_scale, front_offset) == (back_scale, back_offset));
            (en(11), front_scale, front_offset, !same)
        }
    };
    if !enabled {
        return Ok((false, None, approx));
    }
    let Some(format) = depth else { return Ok((false, None, approx)) };
    let fmt_cntl = ctx(regs, 0x28B78);
    let (neg_bits, float) = ((fmt_cntl & 0xFF) as u8 as i8, (fmt_cntl >> 8) & 1 != 0);
    let want = match format {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => (-16, false),
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => (-23, true),
        _ => return Err(refusal::DEPTH_BIAS_FORMAT),
    };
    if (neg_bits, float) != want || fmt_cntl >> 9 != 0 {
        return Err(refusal::DEPTH_BIAS_FORMAT);
    }
    Ok((true, Some([offset, clamp, (f32::from_bits(scale) / 16.0).to_bits()]), approx))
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
pub fn faces_commute(state: &crate::gpu::native_pass::direct::part::EmitState) -> bool {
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
pub fn stencil_ops_commute(state: &crate::gpu::native_pass::direct::part::EmitState) -> bool {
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
    if vte & 0x3F != 0x3F {
        return Err(refusal::VIEWPORT_TRANSFORM);
    }
    if vte & 0x300 != 0 {
        return Err(refusal::VIEWPORT_VERTEX_FORMAT);
    }
    let [xs, xo, ys, yo, zs, zo] = console.map(f32::from_bits);
    if xs == 0.0 || ys == 0.0 || !xs.is_finite() || !ys.is_finite() || !xo.is_finite() || !yo.is_finite() {
        return Err(refusal::VIEWPORT_SCALE);
    }
    // The viewport transform of a Vulkan viewport (Vulkan, Controlling the Viewport): oz = minDepth and pz = maxDepth - minDepth,
    // or with negativeOneToOne (VK_EXT_depth_clip_control) oz = (maxDepth + minDepth) / 2 and pz = (maxDepth - minDepth) / 2
    // (RADV, `radv_get_viewport_zscale_ztranslate`, writes the same halves).
    let (zmin, zmax) = if negative_one { (zo - zs, zo + zs) } else { (zo, zo + zs) };
    let unit = (0.0..=1.0).contains(&zmin) && (0.0..=1.0).contains(&zmax);
    if !unit && !(range_free && zmin.is_finite() && zmax.is_finite()) {
        return Err(refusal::VIEWPORT_DEPTH_RANGE);
    }
    Ok([xo - xs, yo - ys, 2.0 * xs, 2.0 * ys, zmin, zmax].map(f32::to_bits))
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
    // DX_CLIP_SPACE_DEF clear is the clip volume -w <= z <= w, which VK_EXT_depth_clip_control's `negativeOneToOne` is (RADV writes
    // DX_CLIP_SPACE_DEF = !negativeOneToOne). Its near plane is z = -w, where the vertex stage's clip distance for a one-sided z
    // clip disable (`clip_plane_bits`) is z: that combination is refused; both planes clipped or both unclipped need none.
    if clip & (1 << 19) == 0 && clip_approximated(clip) {
        return Err(refusal::CLIP_SPACE);
    }
    if clip & (1 << 16) != 0 {
        return Err(refusal::CLIP_DISABLED);
    }
    if clip & 0x3F != 0 {
        return Err(refusal::CLIP_PLANES);
    }
    if clip & (1 << 18) != 0 {
        return Err(refusal::CLIP_EDGE_FLAG);
    }
    let discard = clip & (1 << 22) != 0;
    if clip & (3 << 26) == 0 {
        return Ok((false, true, discard));
    }
    if render_override & (1 << 16) != 0 {
        return Err(refusal::CLAMP_OFF);
    }
    // The hardware clamps to PA_SC_VPORT_ZMIN_0 and ZMAX_0, which must be an ordered range of numbers; when it is not the
    // viewport's, the draw has its own clamp range (`clamp_range`).
    let _ = depth;
    if !(f32::from_bits(zmin) <= f32::from_bits(zmax)) {
        return Err(refusal::CLAMP_RANGE);
    }
    Ok((true, false, discard))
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
pub fn sample_mask(w0: u32, w1: u32) -> Result<[u32; 2], &'static str> {
    let m = w0 & 0xFFFF;
    if [w0 >> 16, w1 & 0xFFFF, w1 >> 16].iter().any(|&x| x != m) {
        return Err(refusal::SAMPLE_MASK_PIXELS);
    }
    Ok([m | 0xFFFF_0000, !0])
}

/// Alpha to coverage from DB_ALPHA_TO_MASK (0x28B70). ALPHA_TO_MASK_ENABLE (bit 0) clear is off whatever the dither words are.
/// Set, the hardware dithers the coverage by the offsets (bits 8..15) and OFFSET_ROUND (bit 16): RADV writes the Vulkan
/// state as offsets 3, 1, 0, 2 and OFFSET_ROUND 1 (`radv_emit_alpha_to_coverage_enable`, and radeonsi's `si_state.c` the same
/// words). Any other dither is a coverage pattern Vulkan does not specify and is refused.
pub fn alpha_to_coverage(word: u32) -> Result<bool, &'static str> {
    if word & 1 == 0 {
        return Ok(false);
    }
    let rada = (3 << 8) | (1 << 10) | (2 << 14) | (1 << 16);
    if word & !1 == rada {
        Ok(true)
    } else {
        Err(refusal::ALPHA_TO_MASK_DITHER)
    }
}

/// The Vulkan logic op for a ROP3 byte (CB_COLOR_CONTROL bits 16..23, enum `ROP3` of the register database): COPY (0xCC) is
/// no logic op (RADV writes it when the logic op is off, `radv_emit_logic_op`); the other fifteen named values are
/// `si_translate_blend_logic_op`'s inverse (each Vulkan op to its ROP3 of the same name); the unnamed values of the enum
/// (X_0X05 and the like) are not a Vulkan op.
pub fn logic_op(rop3: u32) -> Result<Option<vk::LogicOp>, &'static str> {
    use vk::LogicOp as L;
    Ok(Some(match rop3 & 0xFF {
        0xCC => return Ok(None),
        0x00 => L::CLEAR,
        0x11 => L::NOR,
        0x22 => L::AND_INVERTED,
        0x33 => L::COPY_INVERTED,
        0x44 => L::AND_REVERSE,
        0x55 => L::INVERT,
        0x66 => L::XOR,
        0x77 => L::NAND,
        0x88 => L::AND,
        0x99 => L::EQUIVALENT,
        0xAA => L::NO_OP,
        0xBB => L::OR_INVERTED,
        0xDD => L::OR_REVERSE,
        0xEE => L::OR,
        0xFF => L::SET,
        _ => return Err(refusal::LOGIC_OP_UNNAMED),
    }))
}

/// Whether a colour format takes a logic op in Vulkan: the specification says logic operations are not applied to
/// floating-point or sRGB attachments, so a draw with one on such a target has no Vulkan meaning here. The format's name
/// carries its number type (`SFLOAT`, `UFLOAT`, `SRGB`).
pub fn takes_logic_op(format: vk::Format) -> bool {
    let n = format!("{format:?}");
    !(n.contains("FLOAT") || n.contains("SRGB"))
}

/// Whether a colour format is an integer one (`UINT` or `SINT`): blending is not defined for it.
pub fn is_integer(format: vk::Format) -> bool {
    let n = format!("{format:?}");
    n.contains("UINT") || n.contains("SINT")
}

/// Whether a blend that is enabled on an integer colour attachment can be drawn as no blend: `written` is false (the slot's
/// write mask is empty: the attachment is not changed whatever the equation says), or the equation passes the source through,
/// whichever way the hardware evaluates a blend on integers (`color` and `alpha`: source factor, destination factor,
/// operation): ADD of the source times ONE and the destination times ZERO is the source for each of the channels.
///
/// The Vulkan specification says "Blending is only defined for floating-point, UNORM, SNORM, and sRGB formats" (fragops, Blending),
/// so Vulkan has no state for any other blend on an integer attachment, and no cited source says what the console's blender does
/// with one (radeonsi's `si_is_format_supported` leaves pure integer formats out of PIPE_BIND_BLENDABLE and says no more). Any other
/// equation stays refused (`blend_integer_target`).
pub fn integer_blend(written: bool, color: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp), alpha: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp)) -> bool {
    let identity = |(src, dst, op): (vk::BlendFactor, vk::BlendFactor, vk::BlendOp)| src == vk::BlendFactor::ONE && dst == vk::BlendFactor::ZERO && op == vk::BlendOp::ADD;
    !written || (identity(color) && identity(alpha))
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
    if dctl & (1 << 3) == 0 {
        return Ok((false, [0; 2]));
    }
    let ok = |w: u32| !f32::from_bits(w).is_nan();
    if ok(min) && ok(max) {
        Ok((true, [min, max]))
    } else {
        Err(refusal::DEPTH_BOUNDS_RANGE)
    }
}

/// The line width: PA_SU_LINE_CNTL.WIDTH (bits 0..15) in eighths of a pixel (RADV writes `width * 8`, `radv_emit_line_width`;
/// radeonsi a 12.4 fixed point of half the width, the same number). Only a draw that rasterizes lines has one (line
/// topologies, or the line polygon mode); any other draw leaves Vulkan's 1.0. A width of zero is not one Vulkan takes.
pub fn line_width(word: u32, lines: bool) -> Result<u32, &'static str> {
    if !lines {
        return Ok(1f32.to_bits());
    }
    match word & 0xFFFF {
        0 => Err(refusal::LINE_WIDTH_ZERO),
        w => Ok((w as f32 / 8.0).to_bits()),
    }
}

/// The primitive-assembly state the translated stages and the Vulkan fixed function do not model, each a named refusal when
/// set (the field names are the register database's):
/// * PA_SU_SC_MODE_CNTL PERSP_CORR_DIS (bit 20, no Vulkan state), VTX_WINDOW_OFFSET_ENABLE (bit 16) with a nonzero PA_SC_WINDOW_OFFSET (a
///   window offset moves the vertices and the window scissor);
/// * PA_CL_VS_OUT_CNTL: a clip or cull distance (bits 0..15), the render target index, viewport index and kill flag outputs
///   (bits 18..20), the shading rate (bit 28), the vertex point size for a point and the vertex line width for a line
///   (bit 27): the translated stages write none of them (a position export other than the first is dropped), so a state that
///   reads them would draw with the wrong value (the vertex point size, bit 16, only matters to a point, and points are
///   `points`' refusal);
/// * VGT_STRMOUT_CONFIG (0x28B94) other than 0: stream output is not enabled on the device;
/// * PA_SC_CLIPRECT_RULE (0x2820C) CLIP_RULE (bits 0..15) other than 0xFFFF: the clip rectangles (0x28210..) then clip, and
///   no Vulkan state does that (0xFFFF passes a pixel whichever rectangles it is in).
pub fn assembly(mode: u32, window_offset: u32, vs_out: u32, strmout: u32, cliprect_rule: u32, lines: bool) -> Result<(), &'static str> {
    use refusal as r;
    if strmout != 0 {
        return Err(r::STREAMOUT);
    }
    if cliprect_rule & 0xFFFF != 0xFFFF {
        return Err(r::CLIPRECT_RULE);
    }
    if mode & (1 << 20) != 0 {
        return Err(r::PERSP_CORR_OFF);
    }
    if mode & (1 << 16) != 0 && window_offset != 0 {
        return Err(r::WINDOW_OFFSET);
    }
    let named = [
        (0x0000_FFFF, r::VS_OUT_DISTANCE),
        (1 << 18, r::VS_OUT_LAYER),
        (1 << 19, r::VS_OUT_VIEWPORT),
        (1 << 20, r::VS_OUT_KILL),
        (1 << 28, r::VS_OUT_RATE),
        (if lines { 1 << 27 } else { 0 }, r::VS_OUT_LINE_WIDTH),
    ];
    match named.iter().find(|(m, _)| vs_out & m != 0) {
        Some((_, name)) => Err(name),
        None => Ok(()),
    }
}

/// Whether the provoking vertex of a primitive is its last: PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST (bit 19). RADV writes it from
/// Vulkan's provoking vertex mode (`radv_emit_raster_state`: `PROVOKING_VTX_LAST = provoking_vtx_mode == LAST_VERTEX`), which
/// VK_EXT_provoking_vertex's `provokingVertexLast` is.
pub fn provoking_last(mode: u32) -> bool {
    mode & (1 << 19) != 0
}

/// A point's size. Vulkan takes it from the vertex shader's PointSize output and uses 1.0 when no stage writes it (the Vulkan
/// specification, Built-in Variables, PointSize: "If PointSize is not written, a default value of 1.0 is used"); the translated
/// stages write none. The console's point is the vertex stage's size when PA_CL_VS_OUT_CNTL.USE_VTX_POINT_SIZE (bit 16) is set, and
/// else PA_SU_POINT_SIZE (HEIGHT bits 0..15 and WIDTH bits 16..31, in 12.4 fixed point of the half size), in both cases clamped
/// to PA_SU_POINT_MINMAX (MIN_SIZE bits 0..15, MAX_SIZE bits 16..31, the same unit). radeonsi writes a size of one pixel as 8 in
/// both fields of the size register and in both limits (`si_state.c`, the point size words: `HEIGHT = WIDTH = size * 8`, the
/// limits `si_pack_float_12p4(size / 2)` and, without a per-vertex size, the min and the max both that size). So a point list
/// whose vertex stage does not write the size, with both fields 8 and 8 inside the limits, is a point of one pixel: Vulkan's
/// default. Any other point size, and the point polygon mode (the hardware's size for it is not one cited source), is refused
/// by name.
pub fn points(topology: vk::PrimitiveTopology, polygon: vk::PolygonMode, vs_out: u32, size: u32, minmax: u32) -> Result<(), &'static str> {
    if polygon == vk::PolygonMode::POINT {
        return Err(refusal::POINT_SIZE);
    }
    if topology != vk::PrimitiveTopology::POINT_LIST {
        return Ok(());
    }
    let one_pixel = vs_out & (1 << 16) == 0 && size & 0xFFFF == 8 && size >> 16 == 8 && (minmax & 0xFFFF) <= 8 && (minmax >> 16) >= 8;
    if one_pixel { Ok(()) } else { Err(refusal::POINT_SIZE) }
}

/// DB_SHADER_CONTROL bits the translated pixel stage does not honour: COVERAGE_TO_MASK_ENABLE (bit 7) and MASK_EXPORT_ENABLE
/// (bit 8) make the stage's output a sample mask (the translator drops a mask export).
pub fn shader_control(word: u32) -> Result<(), &'static str> {
    if word & 0x180 != 0 {
        Err(refusal::PS_MASK_EXPORT)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let named = [
            (0, refusal::PRIMITIVE_NONE),
            (8, refusal::PRIMITIVE_UNDEFINED),
            (9, refusal::PRIMITIVE_PATCH),
            (10, refusal::PRIMITIVE_ADJACENCY),
            (13, refusal::PRIMITIVE_ADJACENCY),
            (14, refusal::PRIMITIVE_UNDEFINED),
            (15, refusal::PRIMITIVE_UNDEFINED),
            (16, refusal::PRIMITIVE_TRI_WFLAGS),
            (18, refusal::PRIMITIVE_LINE_LOOP),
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
    fn restart_is_vulkans_for_strips_and_fans_and_named_for_lists() {
        use vk::PrimitiveTopology as P;
        for t in [P::LINE_STRIP, P::TRIANGLE_STRIP, P::TRIANGLE_FAN] {
            assert_eq!(restart(1, t, true), Ok(true));
            assert_eq!(restart(0, t, true), Ok(false));
            assert_eq!(restart(1, t, false), Ok(false));
        }
        for t in [P::POINT_LIST, P::LINE_LIST, P::TRIANGLE_LIST] {
            assert_eq!(restart(1, t, true), Err(refusal::RESTART_LIST));
            assert_eq!(restart(1, t, false), Ok(false));
            assert_eq!(restart(0, t, true), Ok(false));
        }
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
    fn a_blend_on_an_integer_target_is_a_pass_through_or_unwritten_or_refused() {
        use vk::{BlendFactor as F, BlendOp as O};
        let pass = (F::ONE, F::ZERO, O::ADD);
        let over = (F::SRC_ALPHA, F::ONE_MINUS_SRC_ALPHA, O::ADD);
        assert!(integer_blend(true, pass, pass));
        assert!(!integer_blend(true, over, pass));
        assert!(!integer_blend(true, pass, over));
        assert!(!integer_blend(true, (F::ONE, F::ONE, O::ADD), pass));
        assert!(!integer_blend(true, (F::ONE, F::ZERO, O::MAX), pass));
        assert!(integer_blend(false, over, over), "nothing is written: the blend cannot show");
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
    fn depth_bias_is_one_state_for_the_rasterized_faces_in_the_units_of_the_bound_format() {
        let d32 = Some(vk::Format::D32_SFLOAT);
        let d16 = Some(vk::Format::D16_UNORM);
        let f32_units = 0xE9 | (1 << 8);
        let on = 3 << 11;
        let r = bias_regs(f32_units);
        // Off: nothing.
        assert_eq!(depth_bias(&r, 0, false, d32), Ok((false, None, false)));
        // On for both faces with the same words, D32 float units: offset, clamp, slope = scale / 16.
        assert_eq!(depth_bias(&r, on, false, d32), Ok((true, Some([3f32.to_bits(), 0, 2f32.to_bits()]), false)));
        // D16 wants -16 and not float.
        assert_eq!(depth_bias(&r, on, false, d16), Err(refusal::DEPTH_BIAS_FORMAT));
        assert_eq!(depth_bias(&bias_regs(0xF0), on, false, d16).map(|b| b.0), Ok(true));
        // Another unit word for D32 is refused, as is a word with bits outside the two fields.
        assert_eq!(depth_bias(&bias_regs(0xE8 | (1 << 8)), on, false, d32), Err(refusal::DEPTH_BIAS_FORMAT));
        assert_eq!(depth_bias(&bias_regs(0xE9), on, false, d32), Err(refusal::DEPTH_BIAS_FORMAT));
        assert_eq!(depth_bias(&bias_regs(f32_units | (1 << 9)), on, false, d32), Err(refusal::DEPTH_BIAS_FORMAT));
        // No depth attachment: nothing to bias.
        assert_eq!(depth_bias(&bias_regs(0), on, false, None), Ok((false, None, false)));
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
        assert_eq!(clip_volume(dx | (3 << 26), 1 << 16, zmin, zmax, range), Err(refusal::CLAMP_OFF));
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
    fn alpha_to_coverage_is_radvs_dither_or_off() {
        let radv = (3 << 8) | (1 << 10) | (2 << 14) | (1 << 16);
        assert_eq!(alpha_to_coverage(0xAA00), Ok(false), "the title's disabled word");
        assert_eq!(alpha_to_coverage(0), Ok(false));
        assert_eq!(alpha_to_coverage(radv | 1), Ok(true));
        assert_eq!(alpha_to_coverage(0xAA01), Err(refusal::ALPHA_TO_MASK_DITHER));
        assert_eq!(alpha_to_coverage(1), Err(refusal::ALPHA_TO_MASK_DITHER));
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
        // The enum's unnamed values.
        for rop in [0x05, 0x0A, 0x0F, 0x50, 0x5A, 0x5F, 0xA0, 0xA5, 0xAF, 0xF0, 0xF5, 0xFA, 0x01] {
            assert_eq!(logic_op(rop), Err(refusal::LOGIC_OP_UNNAMED), "{rop:#x}");
        }
        assert!(takes_logic_op(vk::Format::R8G8B8A8_UNORM) && takes_logic_op(vk::Format::R32_UINT));
        assert!(!takes_logic_op(vk::Format::R16G16B16A16_SFLOAT) && !takes_logic_op(vk::Format::R8G8B8A8_SRGB) && !takes_logic_op(vk::Format::B10G11R11_UFLOAT_PACK32));
        assert!(is_integer(vk::Format::R32_UINT) && is_integer(vk::Format::R8_SINT) && !is_integer(vk::Format::R8_UNORM));
        assert!(dual_source(vk::BlendFactor::SRC1_ALPHA) && !dual_source(vk::BlendFactor::SRC_ALPHA));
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
        assert_eq!(ok(0, 0, 1, 0, 0xFFFF, false), Err(refusal::VS_OUT_DISTANCE));
        assert_eq!(ok(0, 0, 1 << 15, 0, 0xFFFF, false), Err(refusal::VS_OUT_DISTANCE));
        assert_eq!(ok(0, 0, 1 << 18, 0, 0xFFFF, false), Err(refusal::VS_OUT_LAYER));
        assert_eq!(ok(0, 0, 1 << 19, 0, 0xFFFF, false), Err(refusal::VS_OUT_VIEWPORT));
        assert_eq!(ok(0, 0, 1 << 20, 0, 0xFFFF, false), Err(refusal::VS_OUT_KILL));
        assert_eq!(ok(0, 0, 1 << 28, 0, 0xFFFF, false), Err(refusal::VS_OUT_RATE));
        // The vertex line width matters to a line only; the position-only misc enables (bits 21..24) to nothing.
        assert_eq!(ok(0, 0, 1 << 27, 0, 0xFFFF, false), Ok(()));
        assert_eq!(ok(0, 0, 1 << 27, 0, 0xFFFF, true), Err(refusal::VS_OUT_LINE_WIDTH));
        assert_eq!(ok(0, 0, 0x1240000 & !(1 << 18), 0, 0xFFFF, false), Ok(()));
        let (p, l) = (vk::PrimitiveTopology::POINT_LIST, vk::PolygonMode::FILL);
        let unit = (8 | (8 << 16), 8 | (8 << 16));
        assert_eq!(points(p, l, 0, 0, 0), Err(refusal::POINT_SIZE), "size 0");
        assert_eq!(points(p, l, 0, unit.0, unit.1), Ok(()), "one pixel, limits 8..8: Vulkan's default size");
        assert_eq!(points(p, l, 0, unit.0, 4 | (16 << 16)), Ok(()), "inside wider limits");
        assert_eq!(points(p, l, 0, unit.0, 9 | (16 << 16)), Err(refusal::POINT_SIZE), "the limit raises it");
        assert_eq!(points(p, l, 0, unit.0, 2 | (7 << 16)), Err(refusal::POINT_SIZE), "the limit lowers it");
        assert_eq!(points(p, l, 0, 16 | (16 << 16), unit.1), Err(refusal::POINT_SIZE), "two pixels");
        assert_eq!(points(p, l, 1 << 16, unit.0, unit.1), Err(refusal::POINT_SIZE), "the vertex stage's size");
        assert_eq!(points(vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::POINT, 0, 8 | (8 << 16), 8 | (8 << 16)), Err(refusal::POINT_SIZE));
        assert_eq!(points(vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::LINE, 0, 0, 0), Ok(()));
        assert_eq!(shader_control(0x1410), Ok(()));
        assert_eq!(shader_control(0x80), Err(refusal::PS_MASK_EXPORT));
        assert_eq!(shader_control(0x100), Err(refusal::PS_MASK_EXPORT));
    }
}
