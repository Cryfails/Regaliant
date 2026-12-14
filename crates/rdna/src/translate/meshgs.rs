//! The mesh form of the geometry stage: an NGG ES+GS program (`VGT_SHADER_STAGES_EN.GS_EN`) run as one Vulkan mesh shader workgroup of one wave
//! (round covvgt3g, `Stage::MeshGs`).
//!
//! The merged NGG program does all of the work itself: the ES part for each ES thread, LDS writes, `s_barrier`, the GS part for each GS thread, the
//! emitted vertices compacted through LDS, the allocation request (`s_sendmsg 9`, RDNA2 ISA 12.5.1: "M0[9:0] = number of vertices, M0[22:12] =
//! number of primitives"; ISA 11.3: the shader "must request that space be allocated in the output buffer using the ALLOC_REQ message") and then
//! the position, parameter and primitive exports. The geometry engine only supplies the thread inputs (ISA 3.12.2 "Geometry Shader (ES+GS)":
//! SGPR 3 and the VGPRs; radeonsi `si_state_shaders.cpp`: "VGPR0 contains offsets 0, 1", "VGPR1 contains offsets 2, 3", "VGPR3 contains
//! InvocationID", "If offsets 4, 5 are used ... VGPR[0:4] are always loaded"). `VK_EXT_mesh_shader` is the same model: one workgroup of invocations
//! with workgroup memory and barriers, `OpSetMeshOutputsEXT` for the counts and explicit per-vertex and per-primitive output arrays. So each
//! invocation is one lane (the compute lane model of this translator, wave-mask lockstep for one wave), and:
//!
//! * the thread inputs are made from the group's number and the draw words (`WORDS`, read from the SGPR data after the stage's user words): ES
//!   thread t is corner `t % K` of input primitive `t / K` of the group (no vertex reuse), its vertex id the draw's index (or the first vertex plus
//!   its position in the draw); GS thread t reads the ES thread ids of its corners (`vgt_gs::offset_vgprs`);
//! * `s_sendmsg 9` is `OpSetMeshOutputsEXT(vertices, primitives)` with both clamped to the workgroup's lanes (the declared maxima);
//! * the position export of lane i writes vertex i, a parameter export writes the Location array of vertex i, and the primitive export (target 20)
//!   writes primitive i: Mesa `ac_nir_pack_ngg_prim_exp_arg` (gfx10): vertex index k in bits [10k+8:10k] (bit 9 + 10k the edge flag, inert here),
//!   bit 31 the null primitive, which is `CullPrimitiveEXT`;
//! * `Layer` and `ViewportIndex` are vertex outputs of the guest's position export (the misc vector) and per-primitive outputs in Vulkan: each lane
//!   keeps its vertex's value in workgroup memory, and at the end of the program each primitive takes the value of its provoking vertex (the first
//!   or the last vertex of the primitive, as the draw's provoking vertex mode says: best evidence, owner G391, a conformant driver's geometry
//!   stage takes the layer of the provoking vertex).
//!
//! Cost per invocation: the thread inputs are about forty integer operations and one index load; the epilogue is one barrier and two workgroup
//! loads. A program of any other stage never comes here.

use super::{e, ok, MeshOut, Stage, R, T};
use super::{BuiltIn, Decoration, EmissionHook};
use rspirv::dr::{Instruction, Operand};
use rspirv::spirv::{self, Op, StorageClass, Word};

/// Dwords of the draw's words, at `Spec::user_sgprs` in the stage's SGPR data (the user data of the stage ends there).
pub const WORDS: u32 = 10;

/// The refusals of an output primitive class with no mesh form: the two rectangle types (the rectangle's fourth corner is the hardware's, as in the
/// vertex path's `rect_list_unsupported`) and the values in no source.
pub const OUT_PRIM_RECT: &str = "ngg_gs_out_prim_unsupported:rect";
pub const OUT_PRIM_RESERVED: &str = "ngg_gs_out_prim_unsupported:reserved";
/// A geometry object whose header names no `VGT_GS_OUT_PRIM_TYPE`.
pub const OUT_PRIM_MISSING: &str = "ngg_gs_out_prim_missing";
/// The stage's user words and the draw's words (`WORDS`) must fit the 32 dwords of the SGPR data's user area (`SGPR_DATA_USER`).
pub const USER_WORDS_OVER_RECORD: &str = "ngg_gs_user_words_over_record";

/// The class of the primitive a geometry program emits (`VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE`, bits 5:0, stream 0: Mesa `gfx103.json` {0 POINTLIST,
/// 1 LINESTRIP, 2 TRISTRIP, 3 RECTLIST}, PAL `VGT_GS_OUTPRIM_TYPE` adds 4 RECT_2D): the mesh shader's output mode, or the refusal name.
pub const fn out_of(outprim: u32) -> Result<MeshOut, &'static str> {
    match outprim & 0x3F {
        0 => Ok(MeshOut::Points),
        1 => Ok(MeshOut::Lines),
        2 => Ok(MeshOut::Triangles),
        3 | 4 => Err(OUT_PRIM_RECT),
        _ => Err(OUT_PRIM_RESERVED),
    }
}

/// The bits of SPI_SHADER_PGM_RSRC2_GS a geometry stage's spec carries (`Spec::cs_rsrc2`, the compute layout): TRAP_PRESENT, OC_LDS_EN as the NGG vertex stage
/// carries it (`ngg_rsrc2_bits`: bit 31, a bit the compute layout holds nothing in; SGPR 4 reads are refused as for the vertex stage), and LDS_SIZE (bits 26:19, AMD
/// `gc_10_3_0_sh_mask.h` `SPI_SHADER_PGM_RSRC2_GS__LDS_SIZE`, units of 128 dwords as the compute stage's bits 23:15 are) moved to where the compute layout holds it.
/// One function for the draw's registers and the game file's object, so the two make one spec (one stored form per program).
pub const fn cs_rsrc2_of(gs_rsrc2: u32) -> u32 {
    super::ngg_rsrc2_bits(gs_rsrc2) | ((gs_rsrc2 >> 19) & 0xFF) << 15
}

/// The workgroup memory (dwords) a spec's `cs_rsrc2` declares (the compute layout: LDS_SIZE units of 128 dwords).
pub fn lds_dwords(cs_rsrc2: u32) -> u32 {
    super::mem::lds_dwords(cs_rsrc2)
}

/// Word indices.
pub mod word {
    /// Input primitives of the draw instance.
    pub const PRIMS: u32 = 0;
    /// P: input primitives of a full group.
    pub const PER_GROUP: u32 = 1;
    /// Bits 3:0 the vertex stride of a primitive (`MUL`), 5:4 the mode (`MODE`), 11:8 K (the corners of an input primitive), 12 provoking vertex is
    /// the last one, 17:16 the index kind (`KIND`).
    pub const SHAPE: u32 = 2;
    /// The index buffer's device address, low then high.
    pub const INDEX_LO: u32 = 3;
    pub const INDEX_HI: u32 = 4;
    /// First vertex (a draw with no index buffer) or first index (an indexed draw).
    pub const FIRST: u32 = 5;
    /// The value added to an index (the draw's base vertex), as a wrapped u32.
    pub const BASE_VERTEX: u32 = 6;
    /// Indices the draw's buffer holds after `FIRST` (an index past them reads 0, as the guest's fetch past its range does).
    pub const INDEX_COUNT: u32 = 7;
    /// The draw's first instance, as the vertex stage's base-instance user SGPR takes it.
    pub const FIRST_INSTANCE: u32 = 8;
    pub const RESERVED: u32 = 9;

    /// `MODE`: the draw vertex of corner c of primitive p is `MUL * p + c`.
    pub const MODE_PLAIN: u32 = 0;
    /// Triangle fan: `{p + 1, p + 2, 0}` (Vulkan, Primitive Topologies).
    pub const MODE_FAN: u32 = 1;
    /// Triangle strip: `{p, p + 1 + p % 2, p + 2 - p % 2}`.
    pub const MODE_STRIP: u32 = 2;
    /// `KIND`: no index buffer, 16-bit indices, 32-bit indices, 8-bit indices.
    pub const KIND_NONE: u32 = 0;
    pub const KIND_U16: u32 = 1;
    pub const KIND_U32: u32 = 2;
    pub const KIND_U8: u32 = 3;
}

/// The translator's state of the mesh form.
pub(super) struct State {
    /// Invocation index in the workgroup (the lane): defined in the entry block.
    pub lane: Word,
    /// Instructions placed in the entry block right after `lane_def` (output element pointers: they dominate every use).
    entry: Vec<Instruction>,
    width: u32,
    out: MeshOut,
    /// The per-vertex block array, its members' indices.
    verts: Word,
    psize: Option<u32>,
    clip: Option<(u32, u32)>,
    cull: Option<(u32, u32)>,
    /// The primitive indices array and the per-primitive block array (members: cull, layer, viewport index).
    indices: Word,
    prims: Word,
    prim_cull: u32,
    prim_layer: Option<u32>,
    prim_viewport: Option<u32>,
    /// Workgroup scratch: each vertex's layer and viewport index (`Layer`, `ViewportIndex` exports), each primitive's provoking vertex.
    scratch_layer: Option<Word>,
    scratch_viewport: Option<Word>,
    provoking: Word,
    /// The primitive count of the allocation request (Private, one copy per invocation), read by the epilogue.
    prim_count: Word,
    /// The provoking vertex of a primitive is its last one (draw word `SHAPE` bit 12).
    last: Word,
    /// Output Location variables made so far.
    locations: Vec<(u32, Word)>,
    /// The per-primitive output Location variables made so far (`output_primitive`).
    prim_locations: Vec<(u32, Word)>,
}

fn array_of<H: EmissionHook>(tr: &mut T<'_, H>, elem: Word, n: u32) -> Word {
    let k = tr.u(n);
    tr.b.type_array(elem, k)
}

fn var<H: EmissionHook>(tr: &mut T<'_, H>, sc: StorageClass, ty: Word) -> Word {
    let pt = tr.b.type_pointer(None, sc, ty);
    tr.global_var(pt, sc)
}

/// The workgroup's width: the guest wave.
fn width<H: EmissionHook>(tr: &T<'_, H>) -> u32 {
    if tr.spec.wave64 { 64 } else { 32 }
}

/// The number of clip distances and cull distances the stage declares: `clip_var` and the layout's counts (`posexport`).
fn distance_counts<H: EmissionHook>(tr: &T<'_, H>) -> (u32, u32) {
    let planes = if tr.spec.clip_planes { 2 } else { 0 };
    let (own_clip, cull) = tr.spec.vs_out.map_or((0, 0), |w| super::posexport::Layout::of(w).counts());
    (planes + own_clip, cull)
}

/// Stage inputs of the mesh form (`mem::stage_inputs`): the lane, the group's counts and the thread VGPRs.
pub(super) fn inputs<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    let Stage::MeshGs(out) = tr.spec.stage else { return Err("meshgs::inputs on another stage".into()) };
    let (u, bt, f) = (tr.t.u32, tr.t.bool_, tr.t.f32);
    let w = width(tr);
    tr.b.capability(spirv::Capability::MeshShadingEXT);
    tr.b.extension("SPV_EXT_mesh_shader");
    // The lane.
    let lidx = tr.input(u, Some(BuiltIn::LocalInvocationIndex), None);
    let lane = e(tr.b.load(u, None, lidx, None, []))?;
    let km = tr.u(w - 1);
    tr.local_index = Some(lane);
    tr.lane_id = Some(e(tr.b.bitwise_and(u, None, lane, km))?);
    let lds_dwords = super::mem::lds_dwords(tr.spec.cs_rsrc2);
    if lds_dwords > 0 {
        let n = lds_dwords.min(super::mem::LDS_MAX_DWORDS);
        if super::mem::lds_over_limit(lds_dwords) {
            tr.warn(format!("lds_size_over_limit: LDS of {lds_dwords} dwords clamped to {n}"));
        }
        let arr = array_of(tr, u, n);
        tr.lds = Some(var(tr, StorageClass::Workgroup, arr));
    }
    // The outputs. Per vertex: the position block (`gl_MeshVerticesEXT`).
    let v4 = tr.t.v4f;
    let mut members = vec![v4];
    let mut names = vec![BuiltIn::Position];
    let psize = (tr.spec.clip_planes || super::posexport::program_sets_point_size(tr.spec.vs_out)).then(|| {
        members.push(f);
        names.push(BuiltIn::PointSize);
        members.len() as u32 - 1
    });
    let (clip_len, cull_len) = distance_counts(tr);
    let clip = (clip_len > 0).then(|| {
        tr.b.capability(spirv::Capability::ClipDistance);
        let arr = array_of(tr, f, clip_len);
        members.push(arr);
        names.push(BuiltIn::ClipDistance);
        (members.len() as u32 - 1, clip_len)
    });
    let cull = (cull_len > 0).then(|| {
        tr.b.capability(spirv::Capability::CullDistance);
        let arr = array_of(tr, f, cull_len);
        members.push(arr);
        names.push(BuiltIn::CullDistance);
        (members.len() as u32 - 1, cull_len)
    });
    let block = tr.b.type_struct(members);
    tr.b.decorate(block, Decoration::Block, []);
    for (i, bi) in names.iter().enumerate() {
        tr.b.member_decorate(block, i as u32, Decoration::BuiltIn, [Operand::BuiltIn(*bi)]);
    }
    // Passes that test depth EQUAL against a prepass need bit-identical positions (`mem::export`, Position).
    tr.b.member_decorate(block, 0, Decoration::Invariant, []);
    let verts_ty = array_of(tr, block, w);
    let verts = var(tr, StorageClass::Output, verts_ty);
    tr.interface.push(verts);
    // Per primitive: the indices and the block (`gl_MeshPrimitivesEXT`: cull flag, layer, viewport index).
    let (index_ty, index_builtin) = match out {
        MeshOut::Points => (u, BuiltIn::PrimitivePointIndicesEXT),
        MeshOut::Lines => (tr.t.v2u, BuiltIn::PrimitiveLineIndicesEXT),
        MeshOut::Triangles => (tr.t.v3u, BuiltIn::PrimitiveTriangleIndicesEXT),
    };
    let index_arr = array_of(tr, index_ty, w);
    let indices = var(tr, StorageClass::Output, index_arr);
    tr.b.decorate(indices, Decoration::BuiltIn, [Operand::BuiltIn(index_builtin)]);
    tr.interface.push(indices);
    let layout = tr.spec.vs_out.map(super::posexport::Layout::of);
    let mut pmembers = vec![bt];
    let mut pnames = vec![BuiltIn::CullPrimitiveEXT];
    let prim_layer = layout.is_some_and(|l| l.layer()).then(|| {
        pmembers.push(u);
        pnames.push(BuiltIn::Layer);
        pmembers.len() as u32 - 1
    });
    let prim_viewport = layout.is_some_and(|l| l.viewport()).then(|| {
        pmembers.push(u);
        pnames.push(BuiltIn::ViewportIndex);
        pmembers.len() as u32 - 1
    });
    if prim_layer.is_some() || prim_viewport.is_some() {
        tr.b.capability(spirv::Capability::ShaderViewportIndexLayerEXT);
        tr.b.extension("SPV_EXT_shader_viewport_index_layer");
    }
    let pblock = tr.b.type_struct(pmembers);
    tr.b.decorate(pblock, Decoration::Block, []);
    for (i, bi) in pnames.iter().enumerate() {
        tr.b.member_decorate(pblock, i as u32, Decoration::BuiltIn, [Operand::BuiltIn(*bi)]);
        tr.b.member_decorate(pblock, i as u32, Decoration::PerPrimitiveEXT, []);
    }
    let prims_ty = array_of(tr, pblock, w);
    let prims = var(tr, StorageClass::Output, prims_ty);
    tr.interface.push(prims);
    // Scratch: the layer and viewport of each vertex, the provoking vertex of each primitive.
    let scratch = |tr: &mut T<'_, H>| {
        let arr = array_of(tr, u, w);
        var(tr, StorageClass::Workgroup, arr)
    };
    let scratch_layer = prim_layer.map(|_| scratch(tr));
    let scratch_viewport = prim_viewport.map(|_| scratch(tr));
    let provoking = scratch(tr);
    let prim_count = var(tr, StorageClass::Private, u);

    // The draw words. The SGPR data's user area holds, in order: the stage's user words, the draw's words, and (a program that reads SGPRs 0 and 1, the
    // wave's user data address, `analysis::USER_ADDR`) the address pair in its last two dwords: the draw's words must end before it.
    let at = tr.spec.user_sgprs as u32;
    if tr.plan.user_addr && at + WORDS > u32::from(crate::analysis::USER_ADDR) {
        return Err(USER_WORDS_OVER_RECORD.into());
    }
    let mut dw = [0 as Word; WORDS as usize];
    for (k, slot) in dw.iter_mut().enumerate() {
        *slot = tr.sgpr_data(at + k as u32)?;
    }
    let shape = dw[word::SHAPE as usize];
    let bits = |tr: &mut T<'_, H>, v: Word, lo: u32, n: u32| -> R<Word> {
        let (lo, n) = (tr.u(lo), tr.u(n));
        e(tr.b.bit_field_u_extract(u, None, v, lo, n))
    };
    let mul = bits(tr, shape, 0, 4)?;
    let mode = bits(tr, shape, 4, 2)?;
    let k = bits(tr, shape, 8, 4)?;
    let last_bit = bits(tr, shape, 12, 1)?;
    let kind = bits(tr, shape, 16, 2)?;
    let one = tr.u(1);
    let zero = tr.u(0);
    let last = e(tr.b.i_equal(bt, None, last_bit, one))?;
    // The group: workgroup x is the group, y the instance.
    let wid_var = tr.input(tr.t.v3u, Some(BuiltIn::WorkgroupId), None);
    let wid = e(tr.b.load(tr.t.v3u, None, wid_var, None, []))?;
    let group = e(tr.b.composite_extract(u, None, wid, [0]))?;
    let instance = e(tr.b.composite_extract(u, None, wid, [1]))?;
    let per = dw[word::PER_GROUP as usize];
    let first_prim = e(tr.b.i_mul(u, None, group, per))?;
    // The input primitives this group holds: min(P, prims - first), at least 0.
    let prims_total = dw[word::PRIMS as usize];
    let left_ok = e(tr.b.u_less_than(bt, None, first_prim, prims_total))?;
    let left = e(tr.b.i_sub(u, None, prims_total, first_prim))?;
    let left = e(tr.b.select(u, None, left_ok, left, zero))?;
    let lt = e(tr.b.u_less_than(bt, None, left, per))?;
    let in_group = e(tr.b.select(u, None, lt, left, per))?;
    let es_count = e(tr.b.i_mul(u, None, in_group, k))?;
    // SGPR 3 (ISA 3.12.2): ESVertCount [7:0], GSPrimCount [15:8], GSWaveID [23:16] = 0, WaveInSubgroup [27:24] = 0, TGsize [31:28] = 1 (one wave).
    let (m8, s8, t28) = (tr.u(0xFF), tr.u(8), tr.u(1 << 28));
    let es8 = e(tr.b.bitwise_and(u, None, es_count, m8))?;
    let gs8 = e(tr.b.bitwise_and(u, None, in_group, m8))?;
    let gs8 = e(tr.b.shift_left_logical(u, None, gs8, s8))?;
    let s3 = e(tr.b.bitwise_or(u, None, es8, gs8))?;
    let s3 = e(tr.b.bitwise_or(u, None, s3, t28))?;
    tr.set_sreg(3, s3)?;

    // ES thread = lane: corner c of input primitive j of the group (no vertex reuse).
    let j = e(tr.b.u_div(u, None, lane, k))?;
    let c = e(tr.b.u_mod(u, None, lane, k))?;
    let p = e(tr.b.i_add(u, None, first_prim, j))?;
    // The draw vertex of the corner (`vgt_gs::Input::vertex`).
    let plain = {
        let m = e(tr.b.i_mul(u, None, mul, p))?;
        e(tr.b.i_add(u, None, m, c))?
    };
    let odd = e(tr.b.bitwise_and(u, None, p, one))?;
    let fan = {
        let (c0, c1) = (e(tr.b.i_equal(bt, None, c, zero))?, e(tr.b.i_equal(bt, None, c, one))?);
        let p1 = e(tr.b.i_add(u, None, p, one))?;
        let two = tr.u(2);
        let p2 = e(tr.b.i_add(u, None, p, two))?;
        let t = e(tr.b.select(u, None, c1, p2, zero))?;
        e(tr.b.select(u, None, c0, p1, t))?
    };
    let strip = {
        let (c0, c1) = (e(tr.b.i_equal(bt, None, c, zero))?, e(tr.b.i_equal(bt, None, c, one))?);
        let two = tr.u(2);
        let p1 = e(tr.b.i_add(u, None, p, one))?;
        let p1o = e(tr.b.i_add(u, None, p1, odd))?;
        let p2 = e(tr.b.i_add(u, None, p, two))?;
        let p2o = e(tr.b.i_sub(u, None, p2, odd))?;
        let t = e(tr.b.select(u, None, c1, p1o, p2o))?;
        e(tr.b.select(u, None, c0, p, t))?
    };
    let (m_fan, m_strip) = (e(tr.b.i_equal(bt, None, mode, one))?, { let t = tr.u(2); e(tr.b.i_equal(bt, None, mode, t))? });
    let n = e(tr.b.select(u, None, m_strip, strip, plain))?;
    let n = e(tr.b.select(u, None, m_fan, fan, n))?;
    // The vertex id: the draw's first vertex plus the position, or the index at `first + n` plus the base vertex.
    let first = dw[word::FIRST as usize];
    let by_position = e(tr.b.i_add(u, None, first, n))?;
    let at_index = e(tr.b.i_add(u, None, first, n))?;
    let ix = index_load(tr, &dw, kind, n, at_index)?;
    let base_vertex = dw[word::BASE_VERTEX as usize];
    let by_index = e(tr.b.i_add(u, None, ix, base_vertex))?;
    let none = e(tr.b.i_equal(bt, None, kind, zero))?;
    let vid = e(tr.b.select(u, None, none, by_position, by_index))?;
    tr.set_vreg_raw(5, vid)?;
    // The instance: workgroup y; the base-instance user SGPR the stage names takes the draw's first instance (the vertex stage's rule).
    tr.set_vreg_raw(8, instance)?;
    if let Some(k) = tr.spec.base_instance_sgpr {
        tr.set_sreg(k as u32, dw[word::FIRST_INSTANCE as usize])?;
    }
    tr.vertex_ids = Some((vid, instance));
    // GS thread = lane: primitive j' = lane of the group; its corners are the ES threads j'*K + c (VGPRs 0, 1 and 4: two 16-bit ids each).
    let base = e(tr.b.i_mul(u, None, lane, k))?;
    let sixteen = tr.u(16);
    let mut packed = [zero; 3];
    for (w_i, pair) in packed.iter_mut().enumerate() {
        let mut parts = [zero; 2];
        for (h, part) in parts.iter_mut().enumerate() {
            let corner = tr.u(2 * w_i as u32 + h as u32);
            let inside = e(tr.b.u_less_than(bt, None, corner, k))?;
            let id = e(tr.b.i_add(u, None, base, corner))?;
            *part = e(tr.b.select(u, None, inside, id, zero))?;
        }
        let hi = e(tr.b.shift_left_logical(u, None, parts[1], sixteen))?;
        *pair = e(tr.b.bitwise_or(u, None, parts[0], hi))?;
    }
    tr.set_vreg_raw(0, packed[0])?;
    tr.set_vreg_raw(1, packed[1])?;
    tr.set_vreg_raw(4, packed[2])?;
    // VGPR 2 the primitive id (the primitive's index in the draw), VGPR 3 the invocation id (GS instancing is zero-only: always 0).
    let prim_id = e(tr.b.i_add(u, None, first_prim, lane))?;
    tr.set_vreg_raw(2, prim_id)?;
    tr.set_vreg_raw(3, zero)?;
    // The interface by semantic: a Location no exported semantic names is written zero (as the vertex stage does).
    let zero_locations: Vec<u32> = tr.spec.out_semantics.iter().filter(|&&(p, _)| p == super::semantic::ZERO_PARAM)
        .filter_map(|&(_, s)| super::semantic::semantic_location(s)).collect();
    tr.mesh = Some(State {
        lane, entry: Vec::new(), width: w, out, verts, psize, clip, cull,
        indices, prims, prim_cull: 0, prim_layer, prim_viewport, scratch_layer, scratch_viewport, provoking, prim_count, last, locations: Vec::new(), prim_locations: Vec::new(),
    });
    if !zero_locations.is_empty() {
        let z = tr.f(0.0);
        let zv = e(tr.b.composite_construct(tr.t.v4f, None, [z, z, z, z]))?;
        for location in zero_locations {
            let ptr = output(tr, tr.t.v4f, None, Some(location));
            ok(tr.b.store(ptr, zv, None, []))?;
        }
    }
    Ok(())
}

/// A per-primitive output of the stage (`semantic::PRIMITIVE_PARAM`): the pointer to the primitive `lane`'s element of the Location's `PerPrimitiveEXT` output
/// array (`gl_MeshPrimitivesEXT` has the built-ins; a custom per-primitive output is `perprimitiveEXT out` in GLSL_EXT_mesh_shader, SPV_EXT_mesh_shader's
/// `PerPrimitiveEXT` decoration on a Location variable). One lane is one primitive as well as one vertex: the lane that exports the primitive (target 20, `primitive_export`)
/// exports its attributes, so the element is the lane's own. The array has one element for each lane (the group's most primitives). Made on first use, with its
/// element pointer placed in the entry block as `output`'s are. Nothing is made for a program with no such parameter.
pub(super) fn output_primitive<H: EmissionHook>(tr: &mut T<'_, H>, ty: Word, location: u32) -> Word {
    let Some(st) = tr.mesh.as_ref() else { return 0 };
    let (lane, w) = (st.lane, st.width);
    let existing = st.prim_locations.iter().find(|&&(at, _)| at == location).map(|&(_, v)| v);
    let v = match existing {
        Some(v) => v,
        None => {
            let arr = array_of(tr, ty, w);
            let v = var(tr, StorageClass::Output, arr);
            tr.b.decorate(v, Decoration::Location, [Operand::LiteralBit32(location)]);
            tr.b.decorate(v, Decoration::PerPrimitiveEXT, []);
            tr.interface.push(v);
            tr.mesh.as_mut().unwrap().prim_locations.push((location, v));
            v
        }
    };
    let ptr_ty = tr.b.type_pointer(None, StorageClass::Output, ty);
    let id = tr.b.id();
    tr.mesh.as_mut().unwrap().entry.push(Instruction::new(Op::AccessChain, Some(ptr_ty), Some(id), vec![Operand::IdRef(v), Operand::IdRef(lane)]));
    id
}

/// The index at element `at` of the draw's index buffer, by its address (`word::INDEX_*`), 0 outside the buffer's `INDEX_COUNT` elements after
/// `FIRST` (`n` is the draw vertex, `at` the element). The word that holds it is read aligned (the byte address with its low two bits cleared) and
/// the element cut out of it.
fn index_load<H: EmissionHook>(tr: &mut T<'_, H>, dw: &[Word], kind: Word, n: Word, at: Word) -> R<Word> {
    let (u, bt, u64t) = (tr.t.u32, tr.t.bool_, tr.t.u64);
    let (zero, one, two, three) = (tr.u(0), tr.u(1), tr.u(2), tr.u(3));
    let none = e(tr.b.i_equal(bt, None, kind, zero))?;
    // Inside: n < INDEX_COUNT (the elements the draw's range holds past FIRST).
    let inside = e(tr.b.u_less_than(bt, None, n, dw[word::INDEX_COUNT as usize]))?;
    let live = {
        let nn = e(tr.b.logical_not(bt, None, none))?;
        e(tr.b.logical_and(bt, None, nn, inside))?
    };
    // Element size in bytes: 2 (kind 1), 4 (kind 2), 1 (kind 3).
    let k2 = e(tr.b.i_equal(bt, None, kind, two))?;
    let k1 = e(tr.b.i_equal(bt, None, kind, one))?;
    let size_shift = {
        let s1 = e(tr.b.select(u, None, k1, one, zero))?;
        e(tr.b.select(u, None, k2, two, s1))?
    };
    let off = e(tr.b.shift_left_logical(u, None, at, size_shift))?;
    let lo = dw[word::INDEX_LO as usize];
    let hi = dw[word::INDEX_HI as usize];
    let lo64 = e(tr.b.u_convert(u64t, None, lo))?;
    let hi64 = e(tr.b.u_convert(u64t, None, hi))?;
    let s32 = tr.u64c(32);
    let hi_sh = e(tr.b.shift_left_logical(u64t, None, hi64, s32))?;
    let base = e(tr.b.bitwise_or(u64t, None, lo64, hi_sh))?;
    let off64 = e(tr.b.u_convert(u64t, None, off))?;
    let byte = e(tr.b.i_add(u64t, None, base, off64))?;
    let m3 = tr.u64c(!3u64);
    let word_addr = e(tr.b.bitwise_and(u64t, None, byte, m3))?;
    // A lane outside the buffer's range reads nothing: the load is guarded and the cell holds 0.
    let v = {
        let pt = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
        let ptr = e(tr.b.convert_u_to_ptr(pt, None, word_addr))?;
        let cell = fn_cell(tr)?;
        ok(tr.b.store(cell, zero, None, []))?;
        tr.guarded(live, &mut |tr| {
            let w = e(tr.b.load(u, None, ptr, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]))?;
            ok(tr.b.store(cell, w, None, []))
        })?;
        e(tr.b.load(u, None, cell, None, []))?
    };
    // Cut the element out: bit shift (byte & 3) * 8, mask 0xFFFF (kind 1), 0xFF (kind 3), all (kind 2).
    let low2 = e(tr.b.u_convert(u, None, byte))?;
    let low2 = e(tr.b.bitwise_and(u, None, low2, three))?;
    let eight = tr.u(8);
    let sh = e(tr.b.i_mul(u, None, low2, eight))?;
    let moved = e(tr.b.shift_right_logical(u, None, v, sh))?;
    let (m16, m8) = (tr.u(0xFFFF), tr.u(0xFF));
    let k3 = e(tr.b.i_equal(bt, None, kind, three))?;
    let m = e(tr.b.select(u, None, k3, m8, m16))?;
    let cut = e(tr.b.bitwise_and(u, None, moved, m))?;
    e(tr.b.select(u, None, k2, v, cut))
}

/// A `Function` variable cell, placed in the entry block's variable run (the first block of the function): the compute lane model's own scratch.
fn fn_cell<H: EmissionHook>(tr: &mut T<'_, H>) -> R<Word> {
    let id = tr.b.id();
    let pt = tr.t.fn_u32;
    tr.mesh_cells.push(Instruction::new(Op::Variable, Some(pt), Some(id), vec![Operand::StorageClass(StorageClass::Function)]));
    Ok(id)
}

/// The output of the mesh form that `T::output` makes for a built-in or a Location: a pointer to this lane's element, made once in the entry
/// block (so it dominates every use). The stage's one `Position`, `PointSize`, `ClipDistance` and `CullDistance` are members of the per-vertex
/// block; `Layer` and `ViewportIndex` are the lane's slot of the workgroup scratch (the epilogue moves them to the primitives); a Location is an
/// array of the lanes' values.
pub(super) fn output<H: EmissionHook>(tr: &mut T<'_, H>, ty: Word, builtin: Option<BuiltIn>, location: Option<u32>) -> Word {
    let Some(st) = tr.mesh.as_ref() else { return 0 };
    let (lane, verts, w) = (st.lane, st.verts, st.width);
    let member = |m: u32| -> Option<u32> { Some(m) };
    let (var_id, member_idx, elem_ty, sc) = match (builtin, location) {
        (Some(BuiltIn::Position), _) => (verts, member(0), tr.t.v4f, StorageClass::Output),
        (Some(BuiltIn::PointSize), _) => (verts, st.psize, tr.t.f32, StorageClass::Output),
        (Some(BuiltIn::ClipDistance), _) => {
            let (m, len) = st.clip.expect("a ClipDistance export has its member");
            let k = tr.u(len);
            (verts, member(m), tr.b.type_array(tr.t.f32, k), StorageClass::Output)
        }
        (Some(BuiltIn::CullDistance), _) => {
            let (m, len) = st.cull.expect("a CullDistance export has its member");
            let k = tr.u(len);
            (verts, member(m), tr.b.type_array(tr.t.f32, k), StorageClass::Output)
        }
        (Some(BuiltIn::Layer), _) => (st.scratch_layer.expect("a Layer export has its scratch"), None, tr.t.u32, StorageClass::Workgroup),
        (Some(BuiltIn::ViewportIndex), _) => (st.scratch_viewport.expect("a ViewportIndex export has its scratch"), None, tr.t.u32, StorageClass::Workgroup),
        (None, Some(l)) => {
            let existing = st.locations.iter().find(|&&(at, _)| at == l).map(|&(_, v)| v);
            let v = match existing {
                Some(v) => v,
                None => {
                    let arr = array_of(tr, ty, w);
                    let v = var(tr, StorageClass::Output, arr);
                    tr.b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
                    tr.interface.push(v);
                    tr.mesh.as_mut().unwrap().locations.push((l, v));
                    v
                }
            };
            (v, None, ty, StorageClass::Output)
        }
        _ => (verts, member(0), tr.t.v4f, StorageClass::Output),
    };
    let ptr_ty = tr.b.type_pointer(None, sc, elem_ty);
    let id = tr.b.id();
    let mut ops = vec![Operand::IdRef(var_id), Operand::IdRef(lane)];
    if let Some(m) = member_idx {
        let k = tr.u(m);
        ops.push(Operand::IdRef(k));
    }
    tr.mesh.as_mut().unwrap().entry.push(Instruction::new(Op::AccessChain, Some(ptr_ty), Some(id), ops));
    id
}

/// `s_sendmsg 9` (GS_ALLOC_REQ): `OpSetMeshOutputsEXT(M0[9:0], M0[22:12])`, each clamped to the workgroup's lanes (the shader's declared maxima:
/// thread i is vertex i and primitive i). The primitive count is kept for the epilogue.
pub(super) fn alloc_request<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    let Some(st) = tr.mesh.as_ref() else { return Err("meshgs alloc request without the mesh state".into()) };
    let (w, prim_count) = (st.width, st.prim_count);
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let m0 = tr.sreg(crate::OP_M0 as u32)?;
    let (m10, m11, s12) = (tr.u(0x3FF), tr.u(0x7FF), tr.u(12));
    let v = e(tr.b.bitwise_and(u, None, m0, m10))?;
    let shifted = e(tr.b.shift_right_logical(u, None, m0, s12))?;
    let p = e(tr.b.bitwise_and(u, None, shifted, m11))?;
    let kw = tr.u(w);
    let (v_over, p_over) = (e(tr.b.u_greater_than(bt, None, v, kw))?, e(tr.b.u_greater_than(bt, None, p, kw))?);
    let v = e(tr.b.select(u, None, v_over, kw, v))?;
    let p = e(tr.b.select(u, None, p_over, kw, p))?;
    ok(tr.b.store(prim_count, p, None, []))?;
    ok(tr.b.set_mesh_outputs_ext(v, p))
}

/// The primitive export (target 20): primitive `lane` takes the indices of its vertices and the null flag (Mesa `ac_nir_pack_ngg_prim_exp_arg`).
pub(super) fn primitive_export<H: EmissionHook>(tr: &mut T<'_, H>, data: Word) -> R<()> {
    let Some(st) = tr.mesh.as_ref() else { return Err("meshgs primitive export without the mesh state".into()) };
    let (lane, out, indices, prims, prov, last) = (st.lane, st.out, st.indices, st.prims, st.provoking, st.last);
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let act = tr.active()?;
    let data = tr.to_u(data)?;
    let mut idx = Vec::new();
    for k in 0..out.indices() {
        let (lo, n) = (tr.u(10 * k), tr.u(9));
        idx.push(e(tr.b.bit_field_u_extract(u, None, data, lo, n))?);
    }
    let (b31, one) = (tr.u(31), tr.u(1));
    let null_bit = e(tr.b.bit_field_u_extract(u, None, data, b31, one))?;
    let null = e(tr.b.i_equal(bt, None, null_bit, one))?;
    let provoking = if idx.len() == 1 { idx[0] } else { e(tr.b.select(u, None, last, idx[idx.len() - 1], idx[0]))? };
    let ty = match out {
        MeshOut::Points => u,
        MeshOut::Lines => tr.t.v2u,
        MeshOut::Triangles => tr.t.v3u,
    };
    let value = if idx.len() == 1 { idx[0] } else { e(tr.b.composite_construct(ty, None, idx))? };
    let cull_member = tr.mesh.as_ref().unwrap().prim_cull;
    tr.guarded(act, &mut |tr| {
        let pi = tr.b.type_pointer(None, StorageClass::Output, ty);
        let p = e(tr.b.access_chain(pi, None, indices, [lane]))?;
        ok(tr.b.store(p, value, None, []))?;
        let pb = tr.b.type_pointer(None, StorageClass::Output, bt);
        let m = tr.u(cull_member);
        let c = e(tr.b.access_chain(pb, None, prims, [lane, m]))?;
        ok(tr.b.store(c, null, None, []))?;
        let pw = tr.b.type_pointer(None, StorageClass::Workgroup, u);
        let s = e(tr.b.access_chain(pw, None, prov, [lane]))?;
        ok(tr.b.store(s, provoking, None, []))
    })
}

/// The end of the program: each primitive takes the layer and the viewport index its provoking vertex exported (`gl_MeshPrimitivesEXT[i].Layer`).
/// One workgroup barrier (every invocation reaches the end of the program alike in lockstep mode, which a program with LDS runs in) and, for
/// each primitive the allocation request named, two workgroup loads and two stores.
pub(super) fn epilogue<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    let Some(st) = tr.mesh.as_ref() else { return Ok(()) };
    let (lane, prims, prov, prim_count) = (st.lane, st.prims, st.provoking, st.prim_count);
    let (layer, viewport) = (st.scratch_layer.zip(st.prim_layer), st.scratch_viewport.zip(st.prim_viewport));
    if layer.is_none() && viewport.is_none() {
        return Ok(());
    }
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    tr.workgroup_barrier()?;
    let count = e(tr.b.load(u, None, prim_count, None, []))?;
    let inside = e(tr.b.u_less_than(bt, None, lane, count))?;
    tr.guarded(inside, &mut |tr| {
        let pw = tr.b.type_pointer(None, StorageClass::Workgroup, u);
        let pv = e(tr.b.access_chain(pw, None, prov, [lane]))?;
        let vertex = e(tr.b.load(u, None, pv, None, []))?;
        let po = tr.b.type_pointer(None, StorageClass::Output, u);
        for (scratch, member) in layer.iter().chain(viewport.iter()).copied() {
            let ps = e(tr.b.access_chain(pw, None, scratch, [vertex]))?;
            let value = e(tr.b.load(u, None, ps, None, []))?;
            let m = tr.u(member);
            let dst = e(tr.b.access_chain(po, None, prims, [lane, m]))?;
            ok(tr.b.store(dst, value, None, []))?;
        }
        Ok(())
    })
}

/// The execution modes of the mesh entry point: the workgroup is the guest wave, every lane a vertex and a primitive.
pub(super) fn execution_modes<H: EmissionHook>(tr: &mut T<'_, H>, func: Word, out: MeshOut) {
    let w = width(tr);
    tr.b.execution_mode(func, spirv::ExecutionMode::LocalSize, [w, 1, 1]);
    tr.b.execution_mode(func, spirv::ExecutionMode::OutputVertices, [w]);
    tr.b.execution_mode(func, spirv::ExecutionMode::OutputPrimitivesEXT, [w]);
    let mode = match out {
        MeshOut::Points => spirv::ExecutionMode::OutputPoints,
        MeshOut::Lines => spirv::ExecutionMode::OutputLinesEXT,
        MeshOut::Triangles => spirv::ExecutionMode::OutputTrianglesEXT,
    };
    tr.b.execution_mode(func, mode, []);
}

/// SPIR-V 1.4 lists in the entry point's interface every global variable the entry point uses, of any storage class but `Function`.
pub(super) fn interface<H: EmissionHook>(tr: &T<'_, H>, mut iface: Vec<Word>) -> Vec<Word> {
    for inst in &tr.b.module_ref().types_global_values {
        if inst.class.opcode != Op::Variable {
            continue;
        }
        let Some(id) = inst.result_id else { continue };
        let function = matches!(inst.operands.first(), Some(Operand::StorageClass(StorageClass::Function)));
        if !function && !iface.contains(&id) {
            iface.push(id);
        }
    }
    iface
}

/// Puts what was queued for the entry block there: the output element pointers after the lane's definition, the `Function` cells with the other
/// variables at its start. Called once the function is complete.
pub(super) fn place_entry<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    let Some(lane) = tr.mesh.as_ref().map(|s| s.lane) else { return Ok(()) };
    let (entry, cells) = (tr.mesh.as_mut().map(|s| std::mem::take(&mut s.entry)).unwrap_or_default(), std::mem::take(&mut tr.mesh_cells));
    let Some(func) = tr.b.module_mut().functions.last_mut() else { return Err("meshgs: no function".into()) };
    let Some(block) = func.blocks.first_mut() else { return Err("meshgs: no entry block".into()) };
    let at = block.instructions.iter().position(|i| i.result_id == Some(lane)).ok_or("meshgs: the lane's definition is not in the entry block")?;
    block.instructions.splice(at + 1..at + 1, entry);
    // The cells join the variables at the top of the block (they are `OpVariable`s of the function's first block).
    block.instructions.splice(0..0, cells);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::tests::cs_spec;
    use super::super::{translate, Output, Spec, Stage, MeshOut};
    use super::{cs_rsrc2_of, lds_dwords, out_of, OUT_PRIM_RECT, OUT_PRIM_RESERVED};

    /// `s_sendmsg 9`, `exp pos0 v0..v3 done`, `exp prim v0`, `exp param0 v0..v3`, `s_endpgm`.
    const SENDMSG9: u32 = 0xBF90_0009;
    const EXP_POS0: [u32; 2] = [0xF800_08CF, 0x0302_0100];
    const EXP_PRIM: [u32; 2] = [0xF800_0141, 0x0000_0000];
    const EXP_PARAM0: [u32; 2] = [0xF800_020F, 0x0302_0100];
    const ENDPGM: u32 = 0xBF81_0000;

    fn mesh_spec(out: MeshOut, wave64: bool) -> Spec {
        let mut spec = cs_spec([if wave64 { 64 } else { 32 }, 1, 1]);
        spec.stage = Stage::MeshGs(out);
        spec.wave64 = wave64;
        spec.user_sgprs = 2;
        spec.user_base = 8;
        spec
    }

    fn make(words: &[u32], spec: &Spec) -> Result<Output, String> {
        let code = crate::decode_program(words).unwrap();
        let plan = crate::analysis::analyze(&code, spec.user_sgprs, spec.user_base);
        translate(&code, &plan, spec)
    }

    /// The opcodes of a module's instructions, with their words.
    fn ops(spirv: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let mut v = Vec::new();
        let mut at = 5;
        while at < spirv.len() {
            let n = (spirv[at] >> 16).max(1) as usize;
            v.push((spirv[at] & 0xFFFF, spirv[at..at + n].to_vec()));
            at += n;
        }
        v
    }

    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_SET_MESH_OUTPUTS: u32 = 5295;
    const EXECUTION_MODEL_MESH: u32 = 5365;
    const MODE_LOCAL_SIZE: u32 = 17;
    const MODE_OUTPUT_VERTICES: u32 = 26;
    const MODE_OUTPUT_PRIMITIVES: u32 = 5270;
    const MODE_OUTPUT_POINTS: u32 = 27;
    const MODE_OUTPUT_LINES: u32 = 5269;
    const MODE_OUTPUT_TRIANGLES: u32 = 5298;

    fn program() -> Vec<u32> {
        let mut w = vec![SENDMSG9];
        w.extend(EXP_POS0);
        w.extend(EXP_PRIM);
        w.extend(EXP_PARAM0);
        w.push(ENDPGM);
        w
    }

    /// The two functions the draw's registers and the game file's object both make the stage's spec by (one stored form per program): the output
    /// class from VGT_GS_OUT_PRIM_TYPE (bits 5:0; the rectangle classes and the reserved values are named), and RSRC2_GS's LDS_SIZE (bits 26:19, units of
    /// 128 dwords) moved to the compute layout (bits 23:15) with TRAP_PRESENT kept and every other bit dropped.
    #[test]
    fn the_output_class_and_the_exchange_memory_come_from_one_function_each() {
        assert_eq!(out_of(0), Ok(MeshOut::Points));
        assert_eq!(out_of(1), Ok(MeshOut::Lines));
        assert_eq!(out_of(2 | 1 << 6), Ok(MeshOut::Triangles), "only bits 5:0");
        assert_eq!((out_of(3), out_of(4)), (Err(OUT_PRIM_RECT), Err(OUT_PRIM_RECT)));
        assert_eq!((out_of(5), out_of(63)), (Err(OUT_PRIM_RESERVED), Err(OUT_PRIM_RESERVED)));
        let rsrc2 = 19 << 19 | 0x1F << 1 | 1 << 12 | super::super::RSRC2_TRAP_PRESENT;
        let cs = cs_rsrc2_of(rsrc2);
        assert_eq!(cs, 19 << 15 | super::super::RSRC2_TRAP_PRESENT, "the user SGPR count and the other bits are not the spec's");
        assert_eq!(lds_dwords(cs), 19 * 128);
        // OC_LDS_EN (register bit 18) is carried as the vertex stage carries it (bit 31), and does not move the LDS size.
        let oc = cs_rsrc2_of(rsrc2 | 1 << 18);
        assert_eq!(oc & super::super::RSRC2_NGG_OC_LDS_EN, super::super::RSRC2_NGG_OC_LDS_EN);
        assert_eq!(lds_dwords(oc), 19 * 128);
        assert_eq!(cs_rsrc2_of(0x9b_0000) & super::super::RSRC2_NGG_OC_LDS_EN, 0, "the game's two programs have bit 18 clear");
        assert_eq!(lds_dwords(cs_rsrc2_of(0)), 0);
        assert_eq!(cs_rsrc2_of(0xFF << 19), 0xFF << 15, "the field's eight bits");
    }

    /// OC_LDS_EN of the geometry stage's RSRC2 (the same rule as the NGG vertex stage, `spish_tests`): SGPR 4 holds the off-chip LDS base (RDNA 2 ISA 3.12.2,
    /// Geometry Shader table), which no stage of the engine writes, so a read of it is named `ngg_offchip_lds_base_read`; a program that reads another SGPR, and the
    /// same program with the bit clear, translate as they were.
    #[test]
    fn a_geometry_stage_with_oc_lds_en_refuses_a_read_of_sgpr_4_and_nothing_else() {
        // `s_mov_b32 s5, s<src>` in front of the program.
        let with_read = |src: u32| {
            let mov = crate::tables::SOP1.iter().find(|(_, x)| x.split('/').next() == Some("s_mov_b32")).expect("s_mov_b32").0 as u32;
            let mut w = vec![0xBE80_0000 | 5 << 16 | mov << 8 | src];
            w.extend(program());
            w
        };
        let spec_of = |gs_rsrc2: u32| {
            let mut spec = mesh_spec(MeshOut::Triangles, false);
            spec.cs_rsrc2 = cs_rsrc2_of(gs_rsrc2);
            spec
        };
        let oc = 1 << 18;
        let warned = |o: &Output| o.warnings.iter().any(|w| w.contains(super::super::NGG_OFFCHIP_LDS_BASE_READ));
        let refused = make(&with_read(4), &spec_of(oc)).expect("translates, warns");
        assert!(warned(&refused), "{:?}", refused.warnings);
        assert!(!warned(&make(&with_read(4), &spec_of(0)).unwrap()), "bit clear");
        let other = make(&with_read(6), &spec_of(oc)).unwrap();
        assert!(!warned(&other) && other.spirv == make(&with_read(6), &spec_of(0)).unwrap().spirv, "SGPR 6 is the same module");
    }

    /// N22-PS4: a parameter the pair's link marked per primitive (`semantic::PRIMITIVE_PARAM`) is an `Output` array at its Location decorated `PerPrimitiveEXT`
    /// (OpDecorate 71, decoration 5271), not a per-vertex one; the same program with the plain entry has no such decoration; a program with neither exports
    /// nothing at that Location.
    #[test]
    fn n22ps4_a_per_primitive_parameter_is_a_perprimitive_output_array() {
        use super::super::semantic::PRIMITIVE_PARAM;
        let decorated = |spirv: &[u32], decoration: u32| -> Vec<u32> {
            ops(spirv).into_iter().filter(|(op, w)| *op == 71 && w[2] == decoration).map(|(_, w)| w[1]).collect()
        };
        let location_of = |spirv: &[u32], var: u32| -> Option<u32> {
            ops(spirv).into_iter().find(|(op, w)| *op == 71 && w[1] == var && w[2] == 30).map(|(_, w)| w[3])
        };
        let mut spec = mesh_spec(MeshOut::Triangles, false);
        spec.out_semantics = vec![(0 | PRIMITIVE_PARAM, 3)];
        let marked = make(&program(), &spec).expect("translates");
        let vars = decorated(&marked.spirv, 5271);
        assert_eq!(vars.len(), 1, "one PerPrimitiveEXT variable");
        assert_eq!(location_of(&marked.spirv, vars[0]), Some(3));
        spec.out_semantics = vec![(0, 3)];
        let plain = make(&program(), &spec).expect("translates");
        assert!(decorated(&plain.spirv, 5271).is_empty(), "the per-vertex form has no PerPrimitiveEXT variable");
        assert!(ops(&plain.spirv).iter().any(|(op, w)| *op == 71 && w[2] == 30 && w[3] == 3), "the per-vertex form has its variable at Location 3");
        // A program with no entry for the parameter writes nothing at any Location.
        spec.out_semantics = vec![(5, 3)];
        let none = make(&program(), &spec).expect("translates");
        assert!(decorated(&none.spirv, 5271).is_empty());
    }

    #[test]
    fn the_geometry_program_becomes_a_mesh_shader_for_every_output_class_and_wave_size() {
        for (out, mode) in [(MeshOut::Points, MODE_OUTPUT_POINTS), (MeshOut::Lines, MODE_OUTPUT_LINES), (MeshOut::Triangles, MODE_OUTPUT_TRIANGLES)] {
            for wave64 in [false, true] {
                let w = if wave64 { 64 } else { 32 };
                let o = make(&program(), &mesh_spec(out, wave64)).unwrap_or_else(|why| panic!("{out:?} wave64 {wave64}: {why}"));
                assert!(o.warnings.is_empty(), "{:?}", o.warnings);
                assert_eq!(o.spirv[1] >> 8 & 0xFF, 4, "SPIR-V 1.4");
                let m = ops(&o.spirv);
                let entry = m.iter().find(|x| x.0 == OP_ENTRY_POINT).unwrap();
                assert_eq!(entry.1[1], EXECUTION_MODEL_MESH);
                assert_eq!(m.iter().filter(|x| x.0 == OP_SET_MESH_OUTPUTS).count(), 1, "one allocation request, one SetMeshOutputs");
                let modes: Vec<(u32, Vec<u32>)> = m.iter().filter(|x| x.0 == OP_EXECUTION_MODE).map(|x| (x.1[2], x.1[3..].to_vec())).collect();
                assert!(modes.contains(&(MODE_LOCAL_SIZE, vec![w, 1, 1])), "{modes:?}");
                assert!(modes.contains(&(MODE_OUTPUT_VERTICES, vec![w])));
                assert!(modes.contains(&(MODE_OUTPUT_PRIMITIVES, vec![w])));
                assert!(modes.contains(&(mode, vec![])), "{out:?}: {modes:?}");
            }
        }
    }

    #[test]
    fn a_vertex_stage_still_takes_the_allocation_request_and_the_primitive_export_as_nothing() {
        let mut spec = mesh_spec(MeshOut::Triangles, false);
        spec.stage = Stage::Vertex;
        spec.cs_local_size = [1, 1, 1];
        let with = make(&program(), &spec).unwrap();
        let mut bare = vec![0xBF80_0000u32];
        bare.extend(EXP_POS0);
        bare.extend(EXP_PRIM);
        bare.extend(EXP_PARAM0);
        bare.push(ENDPGM);
        let without = make(&bare, &spec).unwrap();
        assert_eq!(with.spirv, without.spirv, "message 9 emits nothing in the vertex stage");
        assert!(!ops(&with.spirv).iter().any(|x| x.0 == OP_SET_MESH_OUTPUTS));
    }

    #[test]
    fn the_mesh_form_keeps_lds_and_barriers_of_the_merged_program() {
        // ds_write_b32 v0, v1 ; s_barrier ; ds_read_b32 v2, v0 (a lane exchange through LDS) between the request and the exports.
        let mut w = vec![SENDMSG9, 0xD834_0000, 0x0000_0100, 0xBF8A_0000, 0xD8D8_0000, 0x0200_0000];
        w.extend(EXP_POS0);
        w.extend(EXP_PRIM);
        w.push(ENDPGM);
        let mut spec = mesh_spec(MeshOut::Triangles, false);
        spec.cs_rsrc2 = 19 << 15; // LDS_SIZE 19 units of 128 dwords: gs_main's
        let o = make(&w, &spec).unwrap_or_else(|why| panic!("{why}"));
        let m = ops(&o.spirv);
        assert!(m.iter().any(|x| x.0 == 224), "OpControlBarrier");
        assert!(o.lockstep, "a program with LDS runs in lockstep mode in the mesh form as in a one-wave compute group");
    }

    #[test]
    fn layer_and_viewport_of_the_misc_export_reach_the_primitives() {
        // PA_CL_VS_OUT_CNTL.USE_VTX_RENDER_TARGET_INDX (bit 20), VS_OUT_MISC_VEC_ENA (bit 24) as gsmainscenetocuberender carries (0x1240000 with
        // USE_VTX_VRS_RATE 18, bit 21 viewport): the position export to pos1 (target 13) then carries layer in z.
        let exp_pos1 = [0xF800_08DF_u32, 0x0302_0100];
        let mut w = vec![SENDMSG9];
        w.extend(EXP_POS0);
        w.extend(exp_pos1);
        w.extend(EXP_PRIM);
        w.push(ENDPGM);
        let mut spec = mesh_spec(MeshOut::Triangles, false);
        spec.vs_out = Some(0x0124_0000);
        let o = make(&w, &spec).unwrap_or_else(|why| panic!("{why}"));
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        let m = ops(&o.spirv);
        // OpCapability ShaderViewportIndexLayerEXT (5254) and the MeshShadingEXT capability (5283).
        let caps: Vec<u32> = m.iter().filter(|x| x.0 == 17).map(|x| x.1[1]).collect();
        assert!(caps.contains(&5283) && caps.contains(&5254), "{caps:?}");
    }

    /// A geometry program that loads its pointer table through `s[0:1]`, the merged wave's user data address (`analysis::USER_ADDR`): with the native plan it
    /// translates with no unresolved load, reading the pair from the last two dwords of the SGPR data's user area; the draw's words must end before them
    /// (`USER_WORDS_OVER_RECORD`); a program without the pair is the same module as before.
    #[test]
    fn a_geometry_program_reading_the_user_data_address_translates_with_the_pair() {
        let pair = [0xf404_0200u32, 0xfa00_0000, 0xf408_0300 | 4, 0xfa00_0010, 0xbf8c_c07f, 0xe030_1000, 0x8003_0100];
        let mut with_pair = pair.to_vec();
        with_pair.extend(program());
        let native = |words: &[u32], spec: &Spec| {
            let code = crate::decode_program(words).unwrap();
            let plan = crate::analysis::analyze_native(&code, spec.user_sgprs, spec.user_base, &Default::default());
            (plan.user_addr, translate(&code, &plan, spec))
        };
        let (user_addr, out) = native(&with_pair, &mesh_spec(MeshOut::Triangles, false));
        assert!(user_addr);
        let out = out.expect("translates");
        assert!(!out.warnings.iter().any(|w| w.contains("without resolved address")), "{:?}", out.warnings);
        // The user words and the draw's words end at dword 30 at the latest.
        let mut fits = mesh_spec(MeshOut::Triangles, false);
        fits.user_sgprs = 20;
        assert!(native(&with_pair, &fits).1.is_ok());
        let mut over = mesh_spec(MeshOut::Triangles, false);
        over.user_sgprs = 21;
        assert_eq!(native(&with_pair, &over).1.err().as_deref(), Some(super::USER_WORDS_OVER_RECORD));
        // Without the pair: 22 user words and the draw's words still translate (they end at 32), and the plan names no pair.
        let mut wide = mesh_spec(MeshOut::Triangles, false);
        wide.user_sgprs = 22;
        let (user_addr, out) = native(&program(), &wide);
        assert!(!user_addr && out.is_ok());
        let (user_addr, plain) = native(&program(), &mesh_spec(MeshOut::Triangles, false));
        assert!(!user_addr && plain.is_ok());
    }
}
