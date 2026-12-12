//! Tessellation draws: what the registers say, and the generated stages around the game's domain program.
//!
//! The game's tessellation set is a hull program (the LS and HS halves merged, run by the hardware before the tessellator) and a domain
//! program (the ES stage of an NGG draw, `VGT_SHADER_STAGES_EN.ES_EN` 1 `ES_STAGE_DS`). Vulkan has no stage that can be that hull
//! program: it is a workgroup program with LDS and a barrier, and a tessellation control stage may not use workgroup storage nor order
//! its stores against the evaluation stage of the same draw. The PC way (owner G397) is therefore: the engine runs the hull program as a
//! compute dispatch that writes the game's own off-chip and factor rings, then draws the patches through the card's tessellator with
//!
//! * a generated vertex stage ([`tess_vs`]) that reads a block of the draw's tessellation words by device address and forwards them,
//! * a generated control stage ([`tess_tcs`]) of one invocation per patch that reads the patch's factors from the factor ring, applies the
//!   tessellator's culling and clamping and forwards the words the domain program needs, and declares the tessellator's modes
//!   ([`tf_modes`], from `VGT_TF_PARAM`), and
//! * the game's domain program translated as a Vulkan tessellation evaluation stage (`Stage::TessEval`).
//!
//! This file holds the pure parts: the register decode, the three interfaces and the two generated modules. Cost per draw: the decode is a
//! few shifts at draw time; the two modules are made once per distinct (modes, patches per group) and cached by the caller.

use super::{e, EmissionHook, R, T};
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, StorageClass, Word};

/// A tessellation evaluation translation of a program that is not in the fixed bindless layout, or is batched (a batch is a vertex stage's).
pub const TESS_EVAL_LAYOUT: &str = "tess_eval_layout";
/// A domain program that reads an image table or a global pointer of unproven extent: those write the refusal ring, whose sequence number
/// and address are push constants, and the layout's push range has no tessellation stage (`native_frame::bindless::PUSH_RANGE`).
pub const TESS_EVAL_TABLE_ACCESS: &str = "tess_eval_table_access";
/// A domain program that uses subgroup operations: the engine's offers (`lodfeed::LodOffer`) name the vertex, pixel and compute stages only.
pub const TESS_EVAL_SUBGROUP: &str = "tess_eval_subgroup_not_offered";

/// `VGT_TF_PARAM.TYPE` 3 (`gfx103.json` `VGT_TESS_TYPE` names 0 TESS_ISOLINE, 1 TESS_TRIANGLE, 2 TESS_QUAD).
pub const TYPE_UNDEFINED: &str = "tess_type_undefined";
/// `VGT_TF_PARAM.PARTITIONING` 1 (`PART_POW2`): Vulkan has no power-of-two spacing, and radv never programs it
/// (`radv_emit_tess_domain_origin_state` maps SpacingEqual, SpacingFractionalOdd and SpacingFractionalEven only).
pub const PARTITION_POW2: &str = "tess_partition_pow2";
/// `VGT_TF_PARAM.PARTITIONING` 4 to 7 (`gfx103.json` `VGT_TESS_PARTITION` names 0 to 3).
pub const PARTITION_UNDEFINED: &str = "tess_partition_undefined";
/// A `VGT_TF_PARAM.TOPOLOGY` the domain cannot produce: radv programs POINT for point mode, LINE for isolines and TRIANGLE_CW or
/// TRIANGLE_CCW for triangles and quads, and no other pair; 4 to 7 are not named in `gfx103.json` `VGT_TESS_TOPOLOGY`.
pub const TOPOLOGY_MISMATCH: &str = "tess_topology_mismatch";
/// A bit of `VGT_TF_PARAM` that no source defines a result for (RESERVED_REDUC_AXIS, DEPRECATED, DETECT_ONE, DETECT_ZERO and the bits above
/// MTYPE): zero only.
pub const TF_PARAM_UNPROVEN: &str = "vgt_state_unproven:VGT_TF_PARAM";
/// A `VGT_LS_HS_CONFIG` with a zero patch count or control point count, or a bit above its three fields.
pub const LS_HS_UNPROVEN: &str = "tess_ls_hs_config_unproven";
/// A `VGT_LS_HS_CONFIG` patch size or hull thread count above 32: the hull wave's `rel_ids` VGPR holds the control point in five bits
/// (Mesa `radv_nir_to_llvm.c` unpacks it with `ac_unpack_param(rel_ids, 8, 5)`), and Vulkan's `maxTessellationPatchSize` is at most 32 to
/// be useful (its required minimum is 32).
pub const LS_HS_CP_OVER: &str = "tess_control_points_over_32";

/// The domain of the tessellator (`VGT_TF_PARAM.TYPE`, `gfx103.json` `VGT_TESS_TYPE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Domain {
    Isolines,
    Triangles,
    Quads,
}

impl Domain {
    /// The dwords a patch takes in the factor ring: outer levels then inner ones (triangle 3 + 1, quad 4 + 2, isolines 2 + 0).
    pub fn factor_dwords(self) -> u32 {
        match self {
            Domain::Isolines => 2,
            Domain::Triangles => 4,
            Domain::Quads => 6,
        }
    }
}

/// The spacing of the tessellator (`VGT_TF_PARAM.PARTITIONING`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Spacing {
    Equal,
    FractionalOdd,
    FractionalEven,
}

/// The primitives the tessellator generates (`VGT_TF_PARAM.TOPOLOGY`): points, or lines (isolines), or triangles wound as stated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Output {
    Points,
    Lines,
    TrianglesCw,
    TrianglesCcw,
}

/// The tessellator's modes as `VGT_TF_PARAM` states them: what a Vulkan tessellation stage declares as execution modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TesModes {
    pub domain: Domain,
    pub spacing: Spacing,
    pub output: Output,
}

/// What `VGT_TF_PARAM` says, by field. Source of the mapping: AMD's own Vulkan driver (Mesa `radv_cmd_buffer.c`,
/// `radv_emit_tess_domain_origin_state`) writes the register from the Vulkan modes: TYPE from the domain (TESS_TRIANGLE, TESS_QUAD,
/// TESS_ISOLINE), PARTITIONING from the spacing (equal -> PART_INTEGER, fractional odd -> PART_FRAC_ODD, fractional even ->
/// PART_FRAC_EVEN), TOPOLOGY OUTPUT_POINT for point mode, else OUTPUT_LINE for isolines, else OUTPUT_TRIANGLE_CCW or OUTPUT_TRIANGLE_CW
/// by the winding; with the upper-left domain origin the winding is as declared (radv flips it only for another origin), and the
/// generated control stage declares that origin. The fields that pace the hardware and change no generated vertex are taken without a
/// read: NUM_DS_WAVES_PER_SIMD (bits 13:10), DISABLE_DONUTS (bit 14), RDREQ_POLICY (16:15), DISTRIBUTION_MODE (18:17) and MTYPE (25:23)
/// (PAL `VgtTfParam` fills them from metadata, radv from a device default; AMD `gc_10_3_0_sh_mask.h` names each). The bits no source
/// defines a result for are zero only.
pub fn tf_modes(word: u32) -> Result<TesModes, &'static str> {
    // RESERVED_REDUC_AXIS (8), DEPRECATED (9), DETECT_ONE (19), DETECT_ZERO (20), bits 21 and 22 (no field), bits 26 to 31 (no field).
    const UNDEFINED: u32 = 1 << 8 | 1 << 9 | 1 << 19 | 1 << 20 | 3 << 21 | 0x3F << 26;
    let domain = match word & 3 {
        0 => Domain::Isolines,
        1 => Domain::Triangles,
        2 => Domain::Quads,
        _ => return Err(TYPE_UNDEFINED),
    };
    let spacing = match word >> 2 & 7 {
        0 => Spacing::Equal,
        1 => return Err(PARTITION_POW2),
        2 => Spacing::FractionalOdd,
        3 => Spacing::FractionalEven,
        _ => return Err(PARTITION_UNDEFINED),
    };
    let output = match (word >> 5 & 7, domain) {
        (0, _) => Output::Points,
        (1, Domain::Isolines) => Output::Lines,
        (2, Domain::Triangles | Domain::Quads) => Output::TrianglesCw,
        (3, Domain::Triangles | Domain::Quads) => Output::TrianglesCcw,
        _ => return Err(TOPOLOGY_MISMATCH),
    };
    if word & UNDEFINED != 0 {
        return Err(TF_PARAM_UNPROVEN);
    }
    Ok(TesModes { domain, spacing, output })
}

/// `VGT_LS_HS_CONFIG` (`gfx103.json`: NUM_PATCHES bits 7:0, HS_NUM_INPUT_CP 13:8, HS_NUM_OUTPUT_CP 19:14), read as Mesa `radv_emit_ls_hs_config`
/// writes it: the patches per thread group, the patch size of the draw (`patch_control_points`) and the hull threads per patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LsHsConfig {
    pub patches: u32,
    pub input_cp: u32,
    pub output_cp: u32,
}

pub fn ls_hs_config(word: u32) -> Result<LsHsConfig, &'static str> {
    let c = LsHsConfig { patches: word & 0xFF, input_cp: word >> 8 & 0x3F, output_cp: word >> 14 & 0x3F };
    if c.patches == 0 || c.input_cp == 0 || c.output_cp == 0 || word >> 20 != 0 {
        return Err(LS_HS_UNPROVEN);
    }
    if c.input_cp > 32 || c.output_cp > 32 {
        return Err(LS_HS_CP_OVER);
    }
    Ok(c)
}

// ---- the domain program's interface ---------------------------------------------------------------------------------------------

/// The words a tessellation evaluation stage takes from the control stage as patch inputs: two `uvec4` at Locations 0 and 1, in the order
/// of the `W_` indices (the SGPR data's offset and device address, the off-chip base the hull program wrote the patch's data under, the
/// patch's index in its thread group and its id in its instance).
pub const PATCH_WORD_COUNT: usize = 6;
pub const PATCH_LOCATIONS: u32 = 2;
pub const W_SGPR_BASE: usize = 0;
pub const W_SGPR_ADDR_LO: usize = 1;
pub const W_SGPR_ADDR_HI: usize = 2;
pub const W_OC_BASE: usize = 3;
pub const W_REL_PATCH: usize = 4;
pub const W_PATCH_ID: usize = 5;

/// Declare the patch inputs of a tessellation evaluation stage and load its words (Vulkan, Shader Interfaces: a `Patch` input is per
/// patch, not per vertex of it).
pub(super) fn patch_words<H: EmissionHook>(tr: &mut T<'_, H>) -> R<[Word; PATCH_WORD_COUNT]> {
    let mut words = [0; PATCH_WORD_COUNT];
    for location in 0..PATCH_LOCATIONS {
        let var = tr.input(tr.t.v4u, None, Some(location));
        tr.b.decorate(var, Decoration::Patch, []);
        let v = e(tr.b.load(tr.t.v4u, None, var, None, []))?;
        let count = if location == 0 { 4 } else { PATCH_WORD_COUNT as u32 - 4 };
        for k in 0..count {
            words[(location * 4 + k) as usize] = e(tr.b.composite_extract(tr.t.u32, None, v, [k]))?;
        }
    }
    Ok(words)
}

// ---- the hull program: the LS half joined to the HS half -------------------------------------------------------------------------

/// A first-stage (LS) program that is not the one form the join proves: see [`join_ls_hs`].
pub const LS_JOIN_UNPROVEN: &str = "tess_ls_join_unproven";
/// A first-stage (LS) half that touches vector registers: its wave's VGPRs after the patch id and `rel_ids` (the vertex id, the relative patch id, the
/// instance id, as many as `SPI_SHADER_PGM_RSRC1_HS.LS_VGPR_COMP_CNT` loads) have a layout no source read here gives (AMD RDNA 2 ISA 3.12.2 lists the
/// front-end SGPRs and no VGPR; Mesa `radv_shader_args.c` is not in the local text and its public page refuses automated clients), and an indexed draw's
/// vertex id is an index the hull pass would have to fetch. The half is therefore proven only when it uses no vector instruction at all.
pub const LS_VGPR_UNPROVEN: &str = "tess_ls_vgpr_inputs_unproven";

/// The scalar register a decoded instruction writes first, for the encodings that can name one (scalar ALU and memory, `v_readfirstlane`,
/// and the VOP3 forms with a scalar destination: `v_readlane`, compares, the carry forms).
fn scalar_dst(ins: &crate::Inst) -> Option<u16> {
    use crate::Enc;
    match ins.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Smem => Some(ins.sdst()),
        Enc::Vop1 if ins.base_name() == Some("v_readfirstlane_b32") => Some(crate::bits(ins.w0, 17, 8) as u16),
        Enc::Vop3 if ins.is_vop3b() => Some(ins.sdst()),
        Enc::Vop3 if ins.base_name().is_some_and(|n| n.starts_with("v_readlane") || n.starts_with("v_readfirstlane") || n.starts_with("v_cmp")) => {
            Some(crate::bits(ins.w0, 0, 8) as u16)
        }
        _ => None,
    }
}

/// The merged LS+HS program, from the LS half's words and the HS half's. AMD RDNA 2 ISA 3.12.2, "Front End Shader (LS+HS)", gives the HS
/// shader's address to the first stage in s[6:7] and the first stage ends by jumping there (Mesa `radv_emit_vgt_shader_config`'s neighbour,
/// `radv_cmd_buffer.c` around `radv_emit_tess_ctrl_shader`: "the VS will jump to the TCS"); the hull compute pass runs the two halves as
/// one program, so the jump becomes the fall-through into the HS code. This is proven for exactly one form of the LS half: its last
/// instruction is `s_setpc_b64 s[6:7]`, it has no other exit (`s_endpgm`, another `s_setpc_b64`, `s_swappc_b64`, `s_rfe_b64`, `s_call_b64`)
/// and no instruction writes s6 or s7 (so the jump goes to the HS address the hardware gave), and every branch of the LS half lands inside
/// it or on the jump, which is now the first instruction of the HS half. Anything else is the named refusal [`LS_JOIN_UNPROVEN`]. The
/// branches of the HS half are relative and stay as they were. Cost: once per pair of programs, a decode and a copy.
pub fn join_ls_hs(ls: &[u32], hs: &[u32]) -> Result<Vec<u32>, &'static str> {
    use crate::Enc;
    let mut at = 0;
    let mut insts = Vec::new();
    while at < ls.len() {
        let ins = crate::decode(ls, at).map_err(|_| LS_JOIN_UNPROVEN)?;
        at += ins.len.max(1) as usize;
        insts.push(ins);
    }
    let Some(last) = insts.last() else { return Err(LS_JOIN_UNPROVEN) };
    if last.enc != Enc::Sop1 || last.base_name() != Some("s_setpc_b64") || last.ssrc0() != 6 {
        return Err(LS_JOIN_UNPROVEN);
    }
    let jump_pc = last.pc;
    let vector = |ins: &crate::Inst| !matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk | Enc::Sopp | Enc::Smem);
    if insts.iter().any(vector) {
        return Err(LS_VGPR_UNPROVEN);
    }
    for ins in &insts[..insts.len() - 1] {
        let exit = ins.is_endpgm() || matches!(ins.base_name(), Some("s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64"));
        let writes_pair = scalar_dst(ins).is_some_and(|d| d == 6 || d == 7);
        let branch_out = ins.branch_target().is_some_and(|t| t > jump_pc || (t as usize) % 4 != 0);
        if exit || writes_pair || branch_out {
            return Err(LS_JOIN_UNPROVEN);
        }
    }
    let mut words = ls[..ls.len() - last.len.max(1) as usize].to_vec();
    words.extend_from_slice(hs);
    Ok(words)
}

// ---- the hull pass: the front-end wave state the engine gives a joined LS+HS program ---------------------------------------------

/// The marker of a hull-pass translation in [`Spec::cs_rsrc2`](super::Spec::cs_rsrc2): a compute translation (`Stage::Compute`, one workgroup
/// per thread group of the draw) whose scalar and vector inputs are the front-end wave state of an LS+HS wave and not a compute wave's.
/// Bit 31 is no field of `COMPUTE_PGM_RSRC2` (`gfx103.json`: EXCP_EN ends at bit 30), so no register word carries it.
pub const RSRC2_HULL: u32 = 1 << 31;
/// The hull block is not laid out as the SGPR data requires (`Spec::user_base` 0 and 16 to 32 user words).
pub const HULL_LAYOUT: &str = "hull_layout";
/// The words of the front-end state before the HS shader's user data (AMD RDNA 2 ISA 3.12.2, "Front End Shader (LS+HS)": s0 and s1 the user
/// data address, s2 the off-chip LDS base, s3 the wave counts, s4 the TF buffer base, s5 the scratch offset, s6 and s7 the HS address).
pub const HULL_PREFIX_DWORDS: u32 = 8;
/// The per-draw words after the user data, the last [`HULL_BLOCK_DWORDS`] of the stage's `user_sgprs` words: the off-chip ring's slots and the
/// bytes of one, the factor ring's slots and the bytes one thread group takes in it, the patches of the chunk, the geometry
/// ([`hull_geometry`]), the chunk's first patch and the patches of one instance.
pub const HULL_BLOCK_DWORDS: u32 = 8;
pub const H_OC_SLOTS: u32 = 0;
pub const H_OC_SLOT_BYTES: u32 = 1;
pub const H_TF_SLOTS: u32 = 2;
pub const H_TF_GROUP_BYTES: u32 = 3;
pub const H_TOTAL_PATCHES: u32 = 4;
pub const H_GEOMETRY: u32 = 5;
pub const H_FIRST_PATCH: u32 = 6;
pub const H_PATCHES_PER_INSTANCE: u32 = 7;
/// The most hull user data words the layout holds (8 before them and the block after, in 32 words).
pub const HULL_USER_MAX: u32 = 32 - HULL_PREFIX_DWORDS - HULL_BLOCK_DWORDS;

/// The geometry word of the hull block: patches per thread group in bits 7:0, the patch size in bits 13:8, the hull threads per patch in 19:14
/// (the fields of `VGT_LS_HS_CONFIG` as [`ls_hs_config`] reads them).
pub fn hull_geometry(c: LsHsConfig) -> u32 {
    c.patches | c.input_cp << 8 | c.output_cp << 14
}

/// An HS program whose `SPI_SHADER_PGM_RSRC2_HS` turns scratch on: the wave then starts with a scratch offset in s5 (ISA 3.12.2: "Shared Scratch Offset", enabled
/// by `SCRATCH_EN`) and the engine has no scratch ring.
pub const HULL_SCRATCH: &str = "hull_scratch_unsupported";
/// An HS program with more user data words than the hull layout holds ([`HULL_USER_MAX`]).
pub const HULL_USER_OVER: &str = "hull_user_data_over";

/// What `SPI_SHADER_PGM_RSRC2_HS` (`gfx103.json`: SCRATCH_EN bit 0, USER_SGPR 5:1, USER_SGPR_MSB 27) asks of the hull pass that it cannot give, by name.
pub fn hull_rsrc2_refusal(rsrc2: u32) -> Option<&'static str> {
    if rsrc2 & 1 != 0 {
        return Some(HULL_SCRATCH);
    }
    let user = (rsrc2 >> 1 & 0x1F) | (rsrc2 >> 27 & 1) << 5;
    (user > HULL_USER_MAX).then_some(HULL_USER_OVER)
}

/// Start state of an LS+HS wave, from the thread group's number and the invocation's index in the group (AMD RDNA 2 ISA 3.12.2, "Front End
/// Shader (LS+HS)": s2 the off-chip LDS base, s3 `{first_wave, lshs_TGsize[6:0], lshs_PatchCount[7:0], HS_vertCount[7:0], LS_vertCount[7:0]}`,
/// s4 the TF buffer base; Mesa `radv_nir_to_llvm.c`/`ac_nir` for the VGPRs: v0 the patch id, v1 `rel_ids` = the patch's index in the group
/// in bits 7:0 and the control point (the hull invocation) in 12:8, and the per-wave thread counts that the merged program's
/// `thread id < count` tests read). Each invocation is a wave of its own scalars, as `tg_size_sgpr` is. The thread group `g` of the draw's
/// chunk takes the off-chip slot `g mod oc_slots` and the factor-ring slot `g mod tf_slots`; its patches are `[g * patches, ..)` of the
/// chunk, the last group holding what is left. Counts: the group's LS threads are `patches * input_cp` and its HS threads
/// `patches * output_cp`, packed into waves of the stage's size in thread order, so wave `w` holds `clamp(total - w * wave, 0, wave)` of each
/// (the merged-wave counts of Mesa's `ac_nir` merged-stage prologue). `lshs_TGsize` is the group's wave count (best evidence, G391: the ISA
/// names the field and gives it no unit; the programs read the counts, and the hull program of the game does not read it). Cost: about
/// forty scalar integer operations at the start of the shader, none per thread of the group after that.
pub(super) fn hull_inputs<H: EmissionHook>(tr: &mut T<'_, H>, idx: Word, wg: Word) -> R<()> {
    let words = u32::from(tr.spec.user_sgprs);
    if tr.spec.user_base != 0 || !(HULL_PREFIX_DWORDS + HULL_BLOCK_DWORDS..=32).contains(&words) {
        return Err(HULL_LAYOUT.into());
    }
    let first = words - HULL_BLOCK_DWORDS;
    let (u, boolean) = (tr.t.u32, tr.t.bool_);
    let mut w = [0; HULL_BLOCK_DWORDS as usize];
    for (k, slot) in w.iter_mut().enumerate() {
        *slot = tr.sgpr_data(first + k as u32)?;
    }
    let g = e(tr.b.composite_extract(u, None, wg, [0]))?;
    let (shift, wave_size) = if tr.spec.wave64 { (6, 64) } else { (5, 32) };
    let (zero, one) = (tr.u(0), tr.u(1));
    // Small helpers: all unsigned 32-bit.
    fn sel<H: EmissionHook>(tr: &mut T<'_, H>, c: Word, a: Word, b: Word) -> R<Word> {
        e(tr.b.select(tr.t.u32, None, c, a, b))
    }
    fn umin<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
        let c = e(tr.b.u_less_than(tr.t.bool_, None, a, b))?;
        sel(tr, c, a, b)
    }
    fn umax<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
        let c = e(tr.b.u_less_than(tr.t.bool_, None, a, b))?;
        sel(tr, c, b, a)
    }
    fn sub_sat<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
        let c = e(tr.b.u_less_than(tr.t.bool_, None, a, b))?;
        let d = e(tr.b.i_sub(tr.t.u32, None, a, b))?;
        let z = tr.u(0);
        sel(tr, c, z, d)
    }
    fn nonzero<H: EmissionHook>(tr: &mut T<'_, H>, n: Word) -> R<Word> {
        let z = tr.u(0);
        let one = tr.u(1);
        let c = e(tr.b.i_equal(tr.t.bool_, None, n, z))?;
        sel(tr, c, one, n)
    }
    let mask = |tr: &mut T<'_, H>, v: Word, shift: u32, bits: u32| -> R<Word> {
        let k = tr.u(shift);
        let m = tr.u((1u32 << bits) - 1);
        let sh = e(tr.b.shift_right_logical(tr.t.u32, None, v, k))?;
        e(tr.b.bitwise_and(tr.t.u32, None, sh, m))
    };
    let ppg = mask(tr, w[H_GEOMETRY as usize], 0, 8)?;
    let in_cp = mask(tr, w[H_GEOMETRY as usize], 8, 6)?;
    let out_cp = mask(tr, w[H_GEOMETRY as usize], 14, 6)?;
    // The group's patches: what is left of the chunk after the groups before it, at most `ppg`.
    let start = e(tr.b.i_mul(u, None, g, ppg))?;
    let left = sub_sat(tr, w[H_TOTAL_PATCHES as usize], start)?;
    let gp = umin(tr, left, ppg)?;
    // s2, s4: the group's slots in the two rings.
    let oc_n = nonzero(tr, w[H_OC_SLOTS as usize])?;
    let oc_slot = e(tr.b.u_mod(u, None, g, oc_n))?;
    let s2 = e(tr.b.i_mul(u, None, oc_slot, w[H_OC_SLOT_BYTES as usize]))?;
    let tf_n = nonzero(tr, w[H_TF_SLOTS as usize])?;
    let tf_slot = e(tr.b.u_mod(u, None, g, tf_n))?;
    let s4 = e(tr.b.i_mul(u, None, tf_slot, w[H_TF_GROUP_BYTES as usize]))?;
    // s3: this wave's thread counts.
    let ks = tr.u(shift);
    let wave = e(tr.b.shift_right_logical(u, None, idx, ks))?;
    let wave_base = e(tr.b.shift_left_logical(u, None, wave, ks))?;
    let kw = tr.u(wave_size);
    let ls_total = e(tr.b.i_mul(u, None, gp, in_cp))?;
    let hs_total = e(tr.b.i_mul(u, None, gp, out_cp))?;
    let ls_left = sub_sat(tr, ls_total, wave_base)?;
    let ls_vert = umin(tr, ls_left, kw)?;
    let hs_left = sub_sat(tr, hs_total, wave_base)?;
    let hs_vert = umin(tr, hs_left, kw)?;
    let widest = umax(tr, ls_total, hs_total)?;
    let round = tr.u(wave_size - 1);
    let widest = e(tr.b.i_add(u, None, widest, round))?;
    let waves = e(tr.b.shift_right_logical(u, None, widest, ks))?;
    let (k24, k16, k8, k7f, kff) = (tr.u(24), tr.u(16), tr.u(8), tr.u(0x7F), tr.u(0xFF));
    let waves = e(tr.b.bitwise_and(u, None, waves, k7f))?;
    let waves = e(tr.b.shift_left_logical(u, None, waves, k24))?;
    let gp8 = e(tr.b.bitwise_and(u, None, gp, kff))?;
    let gp8 = e(tr.b.shift_left_logical(u, None, gp8, k16))?;
    let hs8 = e(tr.b.bitwise_and(u, None, hs_vert, kff))?;
    let hs8 = e(tr.b.shift_left_logical(u, None, hs8, k8))?;
    let ls8 = e(tr.b.bitwise_and(u, None, ls_vert, kff))?;
    let is_first = e(tr.b.i_equal(boolean, None, wave, zero))?;
    let top = tr.u(1 << 31);
    let top = sel(tr, is_first, top, zero)?;
    let mut s3 = e(tr.b.bitwise_or(u, None, top, waves))?;
    for part in [gp8, hs8, ls8] {
        s3 = e(tr.b.bitwise_or(u, None, s3, part))?;
    }
    // v0, v1: the patch id and the relative ids of this hull invocation (thread `idx`: patch idx / output_cp, control point idx % output_cp).
    let out_n = nonzero(tr, out_cp)?;
    let rel_patch = e(tr.b.u_div(u, None, idx, out_n))?;
    let cp = e(tr.b.u_mod(u, None, idx, out_n))?;
    let (kff, k1f) = (tr.u(0xFF), tr.u(0x1F));
    let rp = e(tr.b.bitwise_and(u, None, rel_patch, kff))?;
    let cp5 = e(tr.b.bitwise_and(u, None, cp, k1f))?;
    let cp5 = e(tr.b.shift_left_logical(u, None, cp5, k8))?;
    let rel_ids = e(tr.b.bitwise_or(u, None, rp, cp5))?;
    let global = e(tr.b.i_add(u, None, w[H_FIRST_PATCH as usize], start))?;
    let global = e(tr.b.i_add(u, None, global, rel_patch))?;
    let per = w[H_PATCHES_PER_INSTANCE as usize];
    let per_n = nonzero(tr, per)?;
    let wrapped = e(tr.b.u_mod(u, None, global, per_n))?;
    let has_per = e(tr.b.i_equal(boolean, None, per, zero))?;
    let patch_id = sel(tr, has_per, global, wrapped)?;
    let _ = one;
    tr.set_sreg(2, s2)?;
    tr.set_sreg(3, s3)?;
    tr.set_sreg(4, s4)?;
    tr.set_sreg(5, zero)?;
    tr.set_vreg_raw(0, patch_id)?;
    tr.set_vreg_raw(1, rel_ids)?;
    Ok(())
}

// ---- the block of the draw's tessellation words -----------------------------------------------------------------------------------

/// The words of the block the generated vertex stage reads by device address (16 dwords, 16-byte aligned), in order: the factor ring's
/// address (low, high), the factor ring's slots (thread groups it holds), the off-chip ring's slots, the bytes of one off-chip slot, the
/// patches of one instance, the chunk's first patch (its index in the draw), `VGT_HOS_MIN_TESS_LEVEL` and `VGT_HOS_MAX_TESS_LEVEL` (the
/// words as floats), the domain stage's SGPR data offset and the SGPR data's device address (low, high).
pub const BLOCK_DWORDS: u32 = 16;
pub const B_TF_LO: usize = 0;
pub const B_TF_HI: usize = 1;
pub const B_TF_SLOTS: usize = 2;
pub const B_OC_SLOTS: usize = 3;
pub const B_OC_SLOT_BYTES: usize = 4;
pub const B_PATCHES_PER_INSTANCE: usize = 5;
pub const B_FIRST_PATCH: usize = 6;
pub const B_HOS_MIN: usize = 7;
pub const B_HOS_MAX: usize = 8;
pub const B_SGPR_BASE: usize = 9;
pub const B_SGPR_ADDR_LO: usize = 10;
pub const B_SGPR_ADDR_HI: usize = 11;
/// The vertex stage's outputs and the control stage's inputs: the block as four `uvec4` at Locations 0 to 3.
pub const BLOCK_LOCATIONS: u32 = 4;

struct Ty {
    void: Word,
    f32: Word,
    u32: Word,
    u64: Word,
    bool_: Word,
    v4u: Word,
}

fn types(b: &mut Builder) -> Ty {
    Ty { void: b.type_void(), f32: b.type_float(32, None), u32: b.type_int(32, 0), u64: b.type_int(64, 0), bool_: b.type_bool(), v4u: { let u = b.type_int(32, 0); b.type_vector(u, 4) } }
}

fn global(b: &mut Builder, ptr: Word, sc: StorageClass) -> Word {
    let id = b.id();
    let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(ptr), Some(id), vec![Operand::StorageClass(sc)]);
    b.module_mut().types_global_values.push(inst);
    id
}

fn physical_header(b: &mut Builder, tess: bool) {
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    if tess {
        b.capability(Capability::Tessellation);
    }
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
}

/// The generated vertex stage of a tessellation draw. It reads the draw's block (`BLOCK_DWORDS`) at the device address held in the push
/// constant u64 at byte `block_address_offset` of the fixed layout's block (`native_frame::bindless::PUSH_RANGE`) and writes it as four
/// `uvec4` outputs at Locations 0 to 3. One invocation per patch (a patch is one control point: `patch_control_points` 1), so the cost
/// per draw is one 64-byte read per patch from one cache line and no position: the control stage consumes the words and the domain
/// program writes the positions. Vulkan, Pre-Rasterization Shader Interfaces: a tessellation pipeline's vertex stage need not write `Position`.
pub fn tess_vs(block_address_offset: u32) -> Vec<u32> {
    let mut b = Builder::new();
    physical_header(&mut b, false);
    let t = types(&mut b);
    let st = b.type_struct([t.u64]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(block_address_offset)]);
    let p_push = b.type_pointer(None, StorageClass::PushConstant, st);
    let push = global(&mut b, p_push, StorageClass::PushConstant);
    let p_push_u64 = b.type_pointer(None, StorageClass::PushConstant, t.u64);
    let p_out = b.type_pointer(None, StorageClass::Output, t.v4u);
    let p_psb = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, t.v4u);
    let outs: Vec<Word> = (0..BLOCK_LOCATIONS)
        .map(|l| {
            let v = global(&mut b, p_out, StorageClass::Output);
            b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
            v
        })
        .collect();
    let fn_ty = b.type_function(t.void, []);
    let func = b.begin_function(t.void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let k0 = b.constant_bit32(t.u32, 0);
    let p = b.access_chain(p_push_u64, None, push, [k0]).unwrap();
    let address = b.load(t.u64, None, p, None, []).unwrap();
    for (l, &out) in outs.iter().enumerate() {
        let at = if l == 0 {
            address
        } else {
            let k = b.constant_bit64(t.u64, 16 * l as u64);
            b.i_add(t.u64, None, address, k).unwrap()
        };
        let ptr = b.convert_u_to_ptr(p_psb, None, at).unwrap();
        let v = b.load(t.v4u, None, ptr, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(16)]).unwrap();
        b.store(out, v, None, []).unwrap();
    }
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Vertex, func, "main", outs);
    b.module().assemble()
}

/// The generated control stage of a tessellation draw: one output vertex per patch (`OutputVertices` 1), no barrier, no per-vertex output.
///
/// For patch `p` (`PrimitiveId`, the patch's index in the draw, whose first patch is the first of a whole thread group) with `patches`
/// patches per thread group: group `g = p / patches`, `rel = p % patches`. The hull program wrote the patch's factors at the factor ring's
/// slot `g % tf_slots`, patch `rel` of it, `domain.factor_dwords()` dwords each, outer levels then inner levels, isolines as
/// (outer[1], outer[0]) (Mesa `ac_nir_lower_tess_io_to_mem`/`radeonsi` `si_write_tess_factors`, the writer of the layout the fixed-function
/// tessellator reads). This stage reads them and sets `TessLevelOuter` and `TessLevelInner`:
///
/// * an outer level at or below zero, or NaN, is written as 0: Vulkan's tessellator discards a patch whose outer level is zero or less or
///   NaN (Vulkan Tessellation chapter, the tessellator; web text, not among the local copies), and the test reads the level as the hull
///   program wrote it, before any clamp (best evidence, owner G391: radeonsi programs `VGT_HOS_MIN_TESS_LEVEL` 0, so on AMD the cull
///   reads the raw factor);
/// * every other level is clamped to `[VGT_HOS_MIN_TESS_LEVEL, VGT_HOS_MAX_TESS_LEVEL]` (the block's words);
///
/// and forwards the patch outputs the domain program needs (`PATCH_WORD_COUNT` words at Locations 0 and 1): its SGPR data offset and address
/// from the block, the off-chip base `(g % oc_slots) * oc_slot_bytes` the hull program wrote the patch's data under, `rel`, and the patch's
/// id in its instance `(first_patch + p) % patches_per_instance`. The modes are declared here (`TesModes`): the domain, the spacing, the
/// winding (not for points or lines) or point mode, and the upper-left domain origin which Vulkan makes the default (the evaluation
/// stage need declare none: radv takes spacing and winding from either stage, `radv_emit_tess_domain_origin_state`).
pub fn tess_tcs(modes: TesModes, patches: u32) -> Vec<u32> {
    let mut b = Builder::new();
    physical_header(&mut b, true);
    let t = types(&mut b);
    let arr_len = b.constant_bit32(t.u32, 32);
    let arr_v4u = b.type_array(t.v4u, arr_len);
    let p_in_arr = b.type_pointer(None, StorageClass::Input, arr_v4u);
    let p_in_v4u = b.type_pointer(None, StorageClass::Input, t.v4u);
    let p_in_u32 = b.type_pointer(None, StorageClass::Input, t.u32);
    let p_out_v4u = b.type_pointer(None, StorageClass::Output, t.v4u);
    let four = b.constant_bit32(t.u32, 4);
    let two = b.constant_bit32(t.u32, 2);
    let arr_f4 = b.type_array(t.f32, four);
    let arr_f2 = b.type_array(t.f32, two);
    let p_out_f4 = b.type_pointer(None, StorageClass::Output, arr_f4);
    let p_out_f2 = b.type_pointer(None, StorageClass::Output, arr_f2);
    let p_out_f = b.type_pointer(None, StorageClass::Output, t.f32);
    let p_psb_u32 = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, t.u32);

    let mut iface = Vec::new();
    let block_in: Vec<Word> = (0..BLOCK_LOCATIONS)
        .map(|l| {
            let v = global(&mut b, p_in_arr, StorageClass::Input);
            b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
            v
        })
        .collect();
    iface.extend(&block_in);
    let prim_id = global(&mut b, p_in_u32, StorageClass::Input);
    b.decorate(prim_id, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::PrimitiveId)]);
    iface.push(prim_id);
    let outer = global(&mut b, p_out_f4, StorageClass::Output);
    b.decorate(outer, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::TessLevelOuter)]);
    b.decorate(outer, Decoration::Patch, []);
    let inner = global(&mut b, p_out_f2, StorageClass::Output);
    b.decorate(inner, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::TessLevelInner)]);
    b.decorate(inner, Decoration::Patch, []);
    iface.push(outer);
    iface.push(inner);
    let patch_out: Vec<Word> = (0..PATCH_LOCATIONS)
        .map(|l| {
            let v = global(&mut b, p_out_v4u, StorageClass::Output);
            b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
            b.decorate(v, Decoration::Patch, []);
            v
        })
        .collect();
    iface.extend(&patch_out);

    let fn_ty = b.type_function(t.void, []);
    let func = b.begin_function(t.void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let k = |b: &mut Builder, v: u32| b.constant_bit32(t.u32, v);
    let k0 = k(&mut b, 0);
    let kf = |b: &mut Builder, v: f32| b.constant_bit32(t.f32, v.to_bits());
    // The block: four words vectors of the control point 0.
    let mut w = Vec::new();
    for &var in &block_in {
        let p = b.access_chain(p_in_v4u, None, var, [k0]).unwrap();
        w.push(b.load(t.v4u, None, p, None, []).unwrap());
    }
    let word = |b: &mut Builder, i: usize| b.composite_extract(t.u32, None, w[i / 4], [i as u32 % 4]).unwrap();
    let tf_lo = word(&mut b, B_TF_LO);
    let tf_hi = word(&mut b, B_TF_HI);
    let tf_slots = word(&mut b, B_TF_SLOTS);
    let oc_slots = word(&mut b, B_OC_SLOTS);
    let oc_slot_bytes = word(&mut b, B_OC_SLOT_BYTES);
    let per_instance = word(&mut b, B_PATCHES_PER_INSTANCE);
    let first = word(&mut b, B_FIRST_PATCH);
    let min_bits = word(&mut b, B_HOS_MIN);
    let max_bits = word(&mut b, B_HOS_MAX);
    let sgpr_base = word(&mut b, B_SGPR_BASE);
    let sgpr_lo = word(&mut b, B_SGPR_ADDR_LO);
    let sgpr_hi = word(&mut b, B_SGPR_ADDR_HI);
    let min = b.bitcast(t.f32, None, min_bits).unwrap();
    let max = b.bitcast(t.f32, None, max_bits).unwrap();

    let p = b.load(t.u32, None, prim_id, None, []).unwrap();
    let n = k(&mut b, patches);
    let g = b.u_div(t.u32, None, p, n).unwrap();
    let rel = b.u_mod(t.u32, None, p, n).unwrap();
    // A slot count of zero (a ring register nothing wrote) is read as one: an unsigned modulo by zero is undefined (SPIR-V OpUMod).
    let k1 = k(&mut b, 1);
    let nonzero = |b: &mut Builder, v: Word| {
        let z = b.i_equal(t.bool_, None, v, k0).unwrap();
        b.select(t.u32, None, z, k1, v).unwrap()
    };
    let tf_slots = nonzero(&mut b, tf_slots);
    let oc_slots = nonzero(&mut b, oc_slots);
    let per_instance = nonzero(&mut b, per_instance);
    let slot = b.u_mod(t.u32, None, g, tf_slots).unwrap();
    let at = b.i_mul(t.u32, None, slot, n).unwrap();
    let at = b.i_add(t.u32, None, at, rel).unwrap();
    // The patch's factors: base + index * stride, in 64 bits.
    let lo = b.u_convert(t.u64, None, tf_lo).unwrap();
    let hi = b.u_convert(t.u64, None, tf_hi).unwrap();
    let k32 = k(&mut b, 32);
    let hi = b.shift_left_logical(t.u64, None, hi, k32).unwrap();
    let base = b.bitwise_or(t.u64, None, lo, hi).unwrap();
    let index = b.u_convert(t.u64, None, at).unwrap();
    let stride = b.constant_bit64(t.u64, u64::from(modes.domain.factor_dwords()) * 4);
    let offset = b.i_mul(t.u64, None, index, stride).unwrap();
    let patch_at = b.i_add(t.u64, None, base, offset).unwrap();
    let dwords = modes.domain.factor_dwords();
    let mut raw = Vec::new();
    for d in 0..dwords {
        let a = if d == 0 {
            patch_at
        } else {
            let o = b.constant_bit64(t.u64, u64::from(d) * 4);
            b.i_add(t.u64, None, patch_at, o).unwrap()
        };
        let ptr = b.convert_u_to_ptr(p_psb_u32, None, a).unwrap();
        let v = b.load(t.u32, None, ptr, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]).unwrap();
        raw.push(b.bitcast(t.f32, None, v).unwrap());
    }
    let (outer_n, inner_n) = match modes.domain {
        Domain::Isolines => (2, 0),
        Domain::Triangles => (3, 1),
        Domain::Quads => (4, 2),
    };
    // Outer level i of the domain: isolines hold (outer[1], outer[0]) in the ring.
    let outer_raw = |i: usize| if modes.domain == Domain::Isolines { raw[1 - i] } else { raw[i] };
    let zero = kf(&mut b, 0.0);
    let one = kf(&mut b, 1.0);
    let clamp = |b: &mut Builder, v: Word| {
        let below = b.f_ord_less_than(t.bool_, None, v, min).unwrap();
        let v = b.select(t.f32, None, below, min, v).unwrap();
        let above = b.f_ord_greater_than(t.bool_, None, v, max).unwrap();
        b.select(t.f32, None, above, max, v).unwrap()
    };
    for i in 0..4 {
        let level = if i < outer_n {
            let r = outer_raw(i);
            // Not (r > 0) is true for a negative, a zero and a NaN level: the patch is culled.
            let culled = b.f_unord_less_than_equal(t.bool_, None, r, zero).unwrap();
            let c = clamp(&mut b, r);
            b.select(t.f32, None, culled, zero, c).unwrap()
        } else {
            one
        };
        let kk = k(&mut b, i as u32);
        let ptr = b.access_chain(p_out_f, None, outer, [kk]).unwrap();
        b.store(ptr, level, None, []).unwrap();
    }
    for i in 0..2 {
        let level = if i < inner_n { clamp(&mut b, raw[outer_n + i]) } else { one };
        let kk = k(&mut b, i as u32);
        let ptr = b.access_chain(p_out_f, None, inner, [kk]).unwrap();
        b.store(ptr, level, None, []).unwrap();
    }
    // The patch words of the domain program.
    let slot_oc = b.u_mod(t.u32, None, g, oc_slots).unwrap();
    let oc_base = b.i_mul(t.u32, None, slot_oc, oc_slot_bytes).unwrap();
    let global_patch = b.i_add(t.u32, None, first, p).unwrap();
    let patch_id = b.u_mod(t.u32, None, global_patch, per_instance).unwrap();
    let w0 = b.composite_construct(t.v4u, None, [sgpr_base, sgpr_lo, sgpr_hi, oc_base]).unwrap();
    let w1 = b.composite_construct(t.v4u, None, [rel, patch_id, k0, k0]).unwrap();
    b.store(patch_out[0], w0, None, []).unwrap();
    b.store(patch_out[1], w1, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::TessellationControl, func, "main", iface);
    b.execution_mode(func, ExecutionMode::OutputVertices, [1]);
    b.execution_mode(
        func,
        match modes.domain {
            Domain::Isolines => ExecutionMode::Isolines,
            Domain::Triangles => ExecutionMode::Triangles,
            Domain::Quads => ExecutionMode::Quads,
        },
        [],
    );
    b.execution_mode(
        func,
        match modes.spacing {
            Spacing::Equal => ExecutionMode::SpacingEqual,
            Spacing::FractionalOdd => ExecutionMode::SpacingFractionalOdd,
            Spacing::FractionalEven => ExecutionMode::SpacingFractionalEven,
        },
        [],
    );
    match modes.output {
        Output::Points => b.execution_mode(func, ExecutionMode::PointMode, []),
        Output::Lines => {}
        Output::TrianglesCw => b.execution_mode(func, ExecutionMode::VertexOrderCw, []),
        Output::TrianglesCcw => b.execution_mode(func, ExecutionMode::VertexOrderCcw, []),
    }
    b.module().assemble()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fields of a `VGT_TF_PARAM` word.
    fn word(ty: u32, part: u32, topo: u32) -> u32 {
        ty | part << 2 | topo << 5
    }

    #[test]
    fn tf_param_gives_every_type_partition_and_topology_its_mode_or_name() {
        for ty in 0..4 {
            for part in 0..8 {
                for topo in 0..8 {
                    let got = tf_modes(word(ty, part, topo));
                    let domain = [Some(Domain::Isolines), Some(Domain::Triangles), Some(Domain::Quads), None][ty as usize];
                    let want = match (domain, part) {
                        (None, _) => Err(TYPE_UNDEFINED),
                        (_, 1) => Err(PARTITION_POW2),
                        (_, 4..=7) => Err(PARTITION_UNDEFINED),
                        (Some(domain), _) => {
                            let spacing = [Spacing::Equal, Spacing::Equal, Spacing::FractionalOdd, Spacing::FractionalEven][part as usize];
                            match (topo, domain) {
                                (0, _) => Ok(TesModes { domain, spacing, output: Output::Points }),
                                (1, Domain::Isolines) => Ok(TesModes { domain, spacing, output: Output::Lines }),
                                (2, Domain::Triangles | Domain::Quads) => Ok(TesModes { domain, spacing, output: Output::TrianglesCw }),
                                (3, Domain::Triangles | Domain::Quads) => Ok(TesModes { domain, spacing, output: Output::TrianglesCcw }),
                                _ => Err(TOPOLOGY_MISMATCH),
                            }
                        }
                    };
                    assert_eq!(got, want, "TYPE {ty} PARTITIONING {part} TOPOLOGY {topo}");
                }
            }
        }
    }

    /// The word the game's hull program carries (hs_main: VGT_TF_PARAM 0x40069): a triangle domain, fractional odd spacing, counter-clockwise triangles,
    /// and DISTRIBUTION_MODE 2 which is taken without a read.
    #[test]
    fn the_games_tf_param_is_triangles_fractional_odd_ccw() {
        assert_eq!(tf_modes(0x40069), Ok(TesModes { domain: Domain::Triangles, spacing: Spacing::FractionalOdd, output: Output::TrianglesCcw }));
    }

    #[test]
    fn tf_param_pacing_fields_are_any_and_undefined_bits_are_zero_only() {
        let base = word(1, 2, 3);
        let want = tf_modes(base);
        assert!(want.is_ok());
        // NUM_DS_WAVES_PER_SIMD 13:10, DISABLE_DONUTS 14, RDREQ_POLICY 16:15, DISTRIBUTION_MODE 18:17, MTYPE 25:23: every value changes nothing.
        for (lo, width) in [(10, 4), (14, 1), (15, 2), (17, 2), (23, 3)] {
            for value in 0..1u32 << width {
                assert_eq!(tf_modes(base | value << lo), want, "field at {lo} = {value}");
            }
        }
        // RESERVED_REDUC_AXIS 8, DEPRECATED 9, DETECT_ONE 19, DETECT_ZERO 20, bits 21, 22 and 26 to 31.
        for bit in [8, 9, 19, 20, 21, 22, 26, 27, 28, 29, 30, 31] {
            assert_eq!(tf_modes(base | 1 << bit), Err(TF_PARAM_UNPROVEN), "bit {bit}");
        }
    }

    #[test]
    fn ls_hs_config_reads_its_three_fields_and_refuses_a_zero_one() {
        // The game's hull program: 85 patches, 3 input and 3 output control points.
        assert_eq!(ls_hs_config(0xC355), Ok(LsHsConfig { patches: 85, input_cp: 3, output_cp: 3 }));
        assert_eq!(ls_hs_config(0xFF | 32 << 8 | 32 << 14), Ok(LsHsConfig { patches: 255, input_cp: 32, output_cp: 32 }));
        for over in [0xFF | 33 << 8 | 3 << 14, 0xFF | 3 << 8 | 33 << 14, 0xFF | 63 << 8 | 63 << 14] {
            assert_eq!(ls_hs_config(over), Err(LS_HS_CP_OVER), "{over:#x}");
        }
        for bad in [0, 0xC300, 0xC055, 0x0355, 0xC355 | 1 << 20, 0xC355 | 1 << 31] {
            assert_eq!(ls_hs_config(bad), Err(LS_HS_UNPROVEN), "{bad:#x}");
        }
    }

    fn entry(words: &[u32]) -> (rspirv::dr::Module, ExecutionModel) {
        let m = rspirv::dr::load_words(words).expect("parses");
        let model = match m.entry_points[0].operands[0] {
            Operand::ExecutionModel(model) => model,
            _ => panic!("entry point model"),
        };
        (m, model)
    }

    fn modes_of(m: &rspirv::dr::Module) -> Vec<ExecutionMode> {
        m.execution_modes.iter().filter_map(|i| match i.operands[1] {
            Operand::ExecutionMode(mode) => Some(mode),
            _ => None,
        }).collect()
    }

    const MOV_S10_S11: u32 = 0xBE8A_030B;
    const MOV_S6_S11: u32 = 0xBE86_030B;
    const SETPC_S6: u32 = 0xBE80_2006;
    const SETPC_S8: u32 = 0xBE80_2008;
    const ENDPGM: u32 = 0xBF81_0000;

    #[test]
    fn hull_form_joins_an_ls_that_jumps_to_s6_and_refuses_any_other_exit() {
        let hs = [0xBE8C_030D, ENDPGM];
        // The one proven form: the jump to s[6:7] is the last instruction, and becomes the fall-through into the HS words.
        assert_eq!(join_ls_hs(&[MOV_S10_S11, SETPC_S6], &hs), Ok(vec![MOV_S10_S11, 0xBE8C_030D, ENDPGM]));
        assert_eq!(join_ls_hs(&[SETPC_S6], &hs), Ok(hs.to_vec()));
        // Any other exit, a jump to another pair, a write to s6 or s7, an empty first stage: named.
        for bad in [
            vec![MOV_S10_S11, ENDPGM],
            vec![MOV_S10_S11, SETPC_S8],
            vec![MOV_S10_S11],
            vec![MOV_S6_S11, SETPC_S6],
            vec![0xBE87_030B, SETPC_S6],
            vec![SETPC_S6, SETPC_S6],
            vec![ENDPGM, SETPC_S6],
            vec![],
        ] {
            assert_eq!(join_ls_hs(&bad, &hs), Err(LS_JOIN_UNPROVEN), "{bad:x?}");
        }
        // A first half that touches vector registers reads wave inputs no source defines (v_mov_b32 v0, v0 here).
        assert_eq!(join_ls_hs(&[0x7E00_0300, SETPC_S6], &hs), Err(LS_VGPR_UNPROVEN));
        // A branch inside the first stage that lands on the jump is the join; one past it is not.
        let branch_to_jump = 0xBF82_0001; // s_branch +1: over the next dword, onto the jump.
        assert!(join_ls_hs(&[branch_to_jump, MOV_S10_S11, SETPC_S6], &hs).is_ok());
        let branch_past = 0xBF82_0002;
        assert_eq!(join_ls_hs(&[branch_past, MOV_S10_S11, SETPC_S6], &hs), Err(LS_JOIN_UNPROVEN));
    }

    #[test]
    fn generated_tcs_declares_the_modes_and_has_the_tess_interface() {
        for domain in [Domain::Isolines, Domain::Triangles, Domain::Quads] {
            for spacing in [Spacing::Equal, Spacing::FractionalOdd, Spacing::FractionalEven] {
                for output in [Output::Points, Output::Lines, Output::TrianglesCw, Output::TrianglesCcw] {
                    let modes = TesModes { domain, spacing, output };
                    let words = tess_tcs(modes, 85);
                    assert_eq!(words[0], 0x0723_0203);
                    let (m, model) = entry(&words);
                    assert_eq!(model, ExecutionModel::TessellationControl);
                    let got = modes_of(&m);
                    assert!(got.contains(&ExecutionMode::OutputVertices));
                    let domain_mode = match domain {
                        Domain::Isolines => ExecutionMode::Isolines,
                        Domain::Triangles => ExecutionMode::Triangles,
                        Domain::Quads => ExecutionMode::Quads,
                    };
                    assert!(got.contains(&domain_mode));
                    let spacing_mode = match spacing {
                        Spacing::Equal => ExecutionMode::SpacingEqual,
                        Spacing::FractionalOdd => ExecutionMode::SpacingFractionalOdd,
                        Spacing::FractionalEven => ExecutionMode::SpacingFractionalEven,
                    };
                    assert!(got.contains(&spacing_mode));
                    assert_eq!(got.contains(&ExecutionMode::PointMode), output == Output::Points);
                    assert_eq!(got.contains(&ExecutionMode::VertexOrderCw), output == Output::TrianglesCw);
                    assert_eq!(got.contains(&ExecutionMode::VertexOrderCcw), output == Output::TrianglesCcw);
                    assert!(m.capabilities.iter().any(|c| matches!(c.operands[0], Operand::Capability(Capability::Tessellation))));
                    // Interface: 4 block inputs, the patch id, two level outputs, two patch-word outputs.
                    assert_eq!(m.entry_points[0].operands.len() - 3, 4 + 1 + 2 + 2, "interface of {modes:?}");
                }
            }
        }
        // The patches per group and the domain change the module (the stride and the group arithmetic are constants of it).
        let a = tess_tcs(TesModes { domain: Domain::Triangles, spacing: Spacing::Equal, output: Output::TrianglesCcw }, 85);
        let b = tess_tcs(TesModes { domain: Domain::Triangles, spacing: Spacing::Equal, output: Output::TrianglesCcw }, 84);
        let c = tess_tcs(TesModes { domain: Domain::Quads, spacing: Spacing::Equal, output: Output::TrianglesCcw }, 85);
        assert!(a != b && a != c);
    }

    #[test]
    fn generated_tcs_culls_before_it_clamps_and_reads_isolines_reversed() {
        let tri = tess_tcs(TesModes { domain: Domain::Triangles, spacing: Spacing::Equal, output: Output::TrianglesCcw }, 85);
        let (m, _) = entry(&tri);
        let ops = |m: &rspirv::dr::Module, op: spirv::Op| {
            m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == op).count()
        };
        // Three outer and one inner factor read; the cull test is made on each of the three outer ones; the clamp has two compares per level.
        assert_eq!(ops(&m, spirv::Op::FUnordLessThanEqual), 3);
        assert_eq!(ops(&m, spirv::Op::ConvertUToPtr), 4);
        assert_eq!(ops(&m, spirv::Op::FOrdLessThan), 4);
        let quad = entry(&tess_tcs(TesModes { domain: Domain::Quads, spacing: Spacing::Equal, output: Output::TrianglesCw }, 10)).0;
        assert_eq!((ops(&quad, spirv::Op::FUnordLessThanEqual), ops(&quad, spirv::Op::ConvertUToPtr)), (4, 6));
        let iso = entry(&tess_tcs(TesModes { domain: Domain::Isolines, spacing: Spacing::Equal, output: Output::Lines }, 10)).0;
        assert_eq!((ops(&iso, spirv::Op::FUnordLessThanEqual), ops(&iso, spirv::Op::ConvertUToPtr)), (2, 2));
    }

    /// The domain program as a tessellation evaluation stage: a made-up program exports v5 to v8 (the domain point, the patch's index in its
    /// group and the patch id) as POS0.
    #[test]
    fn tess_eval_form_seeds_domain_point_patch_and_offchip_base() {
        use super::super::{translate, Spec, Stage};
        // exp pos0 v5, v6, v7, v8 done; s_endpgm
        let words = [0xF800_0000 | (12 << 4) | 0xF | (1 << 11), 0x0807_0605, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let make = |bindless: bool, batched: bool| -> Spec {
            let mut spec = super::super::tests::cs_spec([1, 1, 1]);
            spec.stage = Stage::TessEval;
            spec.bindless = bindless;
            spec.batched = batched;
            spec.sgpr_pc = Some(0);
            spec
        };
        let out = translate(&code, &plan, &make(true, false)).expect("translates");
        let (m, model) = entry(&out.spirv);
        assert_eq!(model, ExecutionModel::TessellationEvaluation);
        assert!(m.capabilities.iter().any(|c| matches!(c.operands[0], Operand::Capability(Capability::Tessellation))));
        // The built-in domain point; the two patch-word inputs at Locations 0 and 1, each a Patch input; no push constant block and no
        // vertex or instance index; no execution mode (the control stage declares them).
        let decorated = |d: Decoration, f: &dyn Fn(&rspirv::dr::Instruction) -> bool| m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate && matches!(i.operands[1], Operand::Decoration(x) if x == d) && f(i)).count();
        assert_eq!(decorated(Decoration::BuiltIn, &|i| matches!(i.operands[2], Operand::BuiltIn(BuiltIn::TessCoord))), 1);
        assert_eq!(decorated(Decoration::BuiltIn, &|i| matches!(i.operands[2], Operand::BuiltIn(BuiltIn::VertexIndex | BuiltIn::InstanceIndex | BuiltIn::BaseInstance))), 0);
        assert_eq!(decorated(Decoration::Patch, &|_| true), PATCH_LOCATIONS as usize);
        for location in 0..PATCH_LOCATIONS {
            assert_eq!(decorated(Decoration::Location, &|i| matches!(i.operands[2], Operand::LiteralBit32(l) if l == location)), 1);
        }
        let globals = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable);
        assert!(globals.clone().all(|i| !matches!(i.operands[0], Operand::StorageClass(StorageClass::PushConstant))));
        assert!(m.execution_modes.is_empty());
        // The translation made with the same words is the same module (one stored form per program).
        assert_eq!(translate(&code, &plan, &make(true, false)).unwrap().spirv, out.spirv);
        // A stage outside the fixed layout is a named refusal; a batched one is refused by the fixed layout's own batch guard, before this stage.
        assert_eq!(translate(&code, &plan, &make(false, false)).err().as_deref(), Some(TESS_EVAL_LAYOUT));
        assert_eq!(translate(&code, &plan, &make(true, true)).err().as_deref(), Some("layout_fixed_unsupported:batched"));
        // The vertex form of the same program is as it was: no Patch input, no Tessellation capability.
        let mut vertex = make(true, false);
        vertex.stage = Stage::Vertex;
        let (vm, vmodel) = entry(&translate(&code, &plan, &vertex).unwrap().spirv);
        assert_eq!(vmodel, ExecutionModel::Vertex);
        assert!(!vm.capabilities.iter().any(|c| matches!(c.operands[0], Operand::Capability(Capability::Tessellation))));
        assert!(!vm.annotations.iter().any(|i| i.operands.iter().any(|o| matches!(o, Operand::Decoration(Decoration::Patch)))));
    }

    /// The hull pass: a made-up merged program (a store to LDS, a barrier, a read of it, then the end) translated as the front end's wave state.
    #[test]
    fn hull_form_seeds_the_front_end_wave_state_per_group_and_refuses_a_bad_layout() {
        use super::super::{translate, Spec, Stage};
        // s_endpgm: the program reads nothing, so the module shows only the seeding.
        let words = [0xBF81_0000u32];
        let code = crate::decode_program(&words).unwrap();
        let spec = |hull: bool, user: u16, wave64: bool| -> Spec {
            let mut spec = super::super::tests::cs_spec([255, 1, 1]);
            spec.stage = Stage::Compute;
            spec.user_base = 0;
            spec.user_sgprs = user;
            spec.wave64 = wave64;
            spec.bindless = true;
            spec.sgpr_pc = Some(0);
            spec.cs_rsrc2 = if hull { RSRC2_HULL } else { 0 };
            spec
        };
        let seeds = |n: u8| crate::lanes::Seeds { tid_max: [Some(254), None, None], hull_user: Some(n) };
        // 2 user words of the HS (the game's hs_main has 2): s0 s1, s2 to s7, s8 s9, then the block.
        let user = HULL_PREFIX_DWORDS as u16 + 2 + HULL_BLOCK_DWORDS as u16;
        let plan = crate::analysis::analyze_seeded(&code, user, 0, false, &seeds(2));
        let out = translate(&code, &plan, &spec(true, user, true)).expect("a hull pass translates");
        let (m, model) = entry(&out.spirv);
        assert_eq!(model, ExecutionModel::GLCompute);
        // The same program as a plain compute wave has none of the seeding: the hull form adds the modulo, division and select work
        // of s2, s3, s4 and the two VGPRs (the hull block is read from the SGPR data).
        let plain = translate(&code, &plan, &spec(false, user, true)).expect("a plain compute translates");
        assert!(out.spirv.len() > plain.spirv.len());
        let ops = |m: &rspirv::dr::Module, op: spirv::Op| m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == op).count();
        let (pm, _) = entry(&plain.spirv);
        assert!(ops(&m, spirv::Op::UMod) >= 4 && ops(&pm, spirv::Op::UMod) == 0, "slots and the hull thread's patch and control point");
        // Wave 32 (HS_W32_EN) and wave 64 give different modules (the wave counts shift by 5 and 6).
        let w32 = translate(&code, &plan, &spec(true, user, false)).expect("wave 32");
        assert_ne!(w32.spirv, out.spirv);
        // A layout that cannot hold the prefix and the block, or has user data from another base, is the named refusal.
        for (bad_user, base) in [(HULL_PREFIX_DWORDS as u16 + HULL_BLOCK_DWORDS as u16 - 1, 0), (33, 0), (user, 8)] {
            let mut s = spec(true, bad_user, true);
            s.user_base = base;
            assert_eq!(translate(&code, &plan, &s).err().as_deref(), Some(HULL_LAYOUT), "{bad_user} words at {base}");
        }
        // Every other compute spec is as it was: the marker is the only difference.
        assert_eq!(translate(&code, &plan, &spec(false, user, true)).unwrap().spirv, plain.spirv);
    }

    #[test]
    fn hull_resources_that_need_scratch_or_too_much_user_data_are_named() {
        assert_eq!(hull_rsrc2_refusal(0x20_0084), None, "hs_main: 2 user words, no scratch");
        assert_eq!(hull_rsrc2_refusal(0x20_0085), Some(HULL_SCRATCH));
        assert_eq!(hull_rsrc2_refusal(16 << 1), None);
        assert_eq!(hull_rsrc2_refusal(17 << 1), Some(HULL_USER_OVER));
        assert_eq!(hull_rsrc2_refusal(1 << 27), Some(HULL_USER_OVER));
    }

    /// The hull block and the geometry word are the fields `VGT_LS_HS_CONFIG` gives, in the order the translation reads them.
    #[test]
    fn hull_block_words_and_geometry_pack_the_games_config() {
        let c = ls_hs_config(0xC355).unwrap();
        assert_eq!(hull_geometry(c), 0xC355);
        assert_eq!(hull_geometry(LsHsConfig { patches: 255, input_cp: 32, output_cp: 32 }) >> 14, 32);
        let words = [H_OC_SLOTS, H_OC_SLOT_BYTES, H_TF_SLOTS, H_TF_GROUP_BYTES, H_TOTAL_PATCHES, H_GEOMETRY, H_FIRST_PATCH, H_PATCHES_PER_INSTANCE];
        assert_eq!(words, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(HULL_USER_MAX, 16);
    }

    #[test]
    fn generated_vs_reads_the_block_by_address_and_forwards_four_vectors() {
        let words = tess_vs(40);
        assert_eq!(words[0], 0x0723_0203);
        let (m, model) = entry(&words);
        assert_eq!(model, ExecutionModel::Vertex);
        assert_eq!(m.entry_points[0].operands.len() - 3, BLOCK_LOCATIONS as usize);
        let loads = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == spirv::Op::ConvertUToPtr).count();
        assert_eq!(loads, BLOCK_LOCATIONS as usize);
        assert_ne!(words, tess_vs(24));
        // `RDNA_GS_DUMP=<dir>`: the modules written there for spirv-val.
        if let Some(dir) = std::env::var_os("RDNA_GS_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            let tcs = tess_tcs(TesModes { domain: Domain::Triangles, spacing: Spacing::FractionalOdd, output: Output::TrianglesCcw }, 85);
            for (name, w) in [("tess_vs.spv", &words), ("tess_tcs.spv", &tcs)] {
                let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(dir.join(name), bytes).expect("written");
            }
        }
    }
}
