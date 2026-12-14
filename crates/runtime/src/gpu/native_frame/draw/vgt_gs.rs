//! The geometry set of a draw (`VGT_SHADER_STAGES_EN` GS_EN, `StageSet::Geometry`): what the hardware's geometry engine decides for an NGG
//! ES+GS program, as pure functions of the draw's registers (round covvgt3g, rows COVVGT-0010 and 0021 to 0023).
//!
//! The merged NGG program does the ES work, the GS work, the compaction through LDS and the export allocation itself (RDNA2 ISA 11.3: the
//! shader "must request that space be allocated in the output buffer using the ALLOC_REQ message"); the geometry engine only supplies its
//! thread inputs (ISA 3.12.2 "Geometry Shader (ES+GS)" SGPR 3 and the radeonsi VGPR order). The PC form is one Vulkan mesh shader workgroup
//! of one wave per group of input primitives (`VK_EXT_mesh_shader`: one workgroup, workgroup memory, `OpSetMeshOutputsEXT`, explicit
//! indices; AMD's own driver runs mesh shaders on this NGG path, radv `radv_cmd_buffer.c` GS_EN with GS_FAST_LAUNCH). This file decides, from
//! the registers alone, what that group is:
//!
//! * the output primitive class (`out_prim`, PAL `VGT_GS_OUTPRIM_TYPE`: POINTLIST 0, LINESTRIP 1, TRISTRIP 2, RECT_2D 3, RECTLIST 4);
//! * the input primitive's vertices in the order a Vulkan geometry stage receives them (`Input`, Vulkan "Primitive Topologies": triangle
//!   strip `p_i = {v_i, v_(i+(1+i%2)), v_(i+(2-i%2))}`, triangle fan `{v_(i+1), v_(i+2), v_0}`, adjacency lists and strips as listed there)
//!   and the provoking vertex of each (first or last, VK_EXT_provoking_vertex);
//! * the number of input primitives one wave takes (`prims_per_group`) from the four sizing registers of the program;
//! * the thread inputs: SGPR 3 and the offset VGPRs (`sgpr3`, `offset_vgprs`).
//!
//! Best evidence, named (owner G391, no console): the order of a conformant driver's geometry input on this hardware (radv) is Vulkan's, so it
//! is the order the geometry engine hands the program; `GSWaveID` is 0 because Mesa reads it only for legacy GS messages and stream-out,
//! both refused here.
//!
//! Cost per GS draw: about ten bit operations and six integer min or divide in `prims_per_group`, a handful of words in `sgpr3` and
//! `offset_vgprs` (per group on the GPU, the same formulas), no allocation. A draw with no geometry stage never calls anything here.

use super::super::regs::Regs;
use super::super::targets::ctx;

/// VGT_GS_MAX_VERT_OUT (context 0x28B38), MAX_VERT_OUT bits 10:0 (Mesa `gfx103.json`).
const VGT_GS_MAX_VERT_OUT: u32 = 0x28B38;
/// GE_NGG_SUBGRP_CNTL (0x28B4C): PRIM_AMP_FACTOR bits 8:0, THDS_PER_SUBGRP bits 17:9.
const GE_NGG_SUBGRP_CNTL: u32 = 0x28B4C;
/// VGT_GS_ONCHIP_CNTL (0x28A44): ES_VERTS_PER_SUBGRP bits 10:0, GS_PRIMS_PER_SUBGRP bits 21:11, GS_INST_PRIMS_IN_SUBGRP bits 31:22.
const VGT_GS_ONCHIP_CNTL: u32 = 0x28A44;
/// GE_MAX_OUTPUT_PER_SUBGROUP (0x287FC): MAX_VERTS_PER_SUBGROUP bits 9:0.
const GE_MAX_OUTPUT_PER_SUBGROUP: u32 = 0x287FC;

pub(in crate::gpu::native_frame) const OUT_PRIM_RECT: &str = rdna::translate::meshgs::OUT_PRIM_RECT;
pub(in crate::gpu::native_frame) const OUT_PRIM_RESERVED: &str = rdna::translate::meshgs::OUT_PRIM_RESERVED;
pub(in crate::gpu::native_frame) const INPUT_RESTART: &str = "ngg_gs_input_restart";
pub(in crate::gpu::native_frame) const INPUT_TRISTRIP_ADJ: &str = "ngg_gs_input_topology:tristrip_adj";
pub(in crate::gpu::native_frame) const MAX_VERT_OUT_ZERO: &str = "ngg_gs_max_vert_out_zero";
pub(in crate::gpu::native_frame) const SIZING_ZERO: &str = "ngg_gs_subgroup_sizing_zero";
pub(in crate::gpu::native_frame) const OVER_ONE_WAVE: &str = "ngg_gs_subgroup_over_one_wave";
pub(in crate::gpu::native_frame) const POLYGON_MODE: &str = "ngg_gs_polygon_mode";
pub(in crate::gpu::native_frame) const INDIRECT_DRAW: &str = "ngg_gs_indirect_draw";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct IndexPlan {
    pub width: u64,
    pub split_restart: bool,
}

/// Widen an unavailable 8-bit format without rebasing any vertex. Use runs
/// when native restart can't compare the value, including on widening: the old
/// all-ones sentinel is a valid value of the widened index type.
pub(in crate::gpu::native_frame) fn index_plan(
    width: u64, reset_enable: u32, reset_index: u32, index8: bool, native_restart: bool,
) -> Result<IndexPlan, &'static str> {
    use super::super::drawstate::{restart_mode, Restart};
    if !matches!(width, 1 | 2 | 4) || reset_enable & !3 != 0 {
        return Err("primitive_conversion_index_format");
    }
    let source_restart = restart_mode(reset_enable, reset_index, width);
    let widen = width == 1 && !index8;
    Ok(IndexPlan {
        width: if widen { 2 } else { width },
        split_restart: match source_restart {
            Restart::Off => false,
            Restart::Custom => true,
            Restart::AllOnes => widen || !native_restart,
        },
    })
}

/// Split a decoded index stream at the source restart value. Native draws of the
/// resulting runs disable restart, so a real all-ones vertex index survives.
/// Keep each run's original topology and vertex base. Primitive IDs span runs
/// and must be rebased by the caller if the shader observes them.
pub(in crate::gpu::native_frame) fn index_runs(
    indices: &[u32], width: u64, reset_enable: u32, reset_index: u32,
) -> Result<impl Iterator<Item = &[u32]>, &'static str> {
    use super::super::drawstate::{index_ones, restart_mode, Restart};
    index_plan(width, reset_enable, reset_index, true, false)?;
    let mask = index_ones(width);
    if indices.iter().any(|&i| i > mask) {
        return Err("primitive_conversion_index_out_of_range");
    }
    let restart = (restart_mode(reset_enable, reset_index, width) != Restart::Off)
        .then_some(reset_index & mask);
    Ok(indices.split(move |&i| Some(i) == restart).filter(|run| !run.is_empty()))
}

/// Triangle-strip adjacency for a single restart run, in geometry-stage input
/// order (Vulkan Drawing Commands, Triangle Strips With Adjacency). Keep all six
/// vertices, and carry the provoking index separately: on odd triangles the
/// last provoking vertex is in slot 2, not slot 4 of the adjacency list.
pub(in crate::gpu::native_frame) fn triangle_strip_adjacency(
    run: &[u32], last: bool,
) -> impl Iterator<Item = ([u32; 6], u32)> + '_ {
    let count = run.len().saturating_sub(4) / 2;
    (0..count).map(move |i| {
        let b = 2 * i;
        let a = if i == 0 { 1 } else { b - 2 };
        let c = if i + 1 == count { b + 5 } else { b + 6 };
        let corners = if i % 2 == 0 {
            [b, a, b + 2, c, b + 4, b + 3]
        } else {
            [b, b + 3, b + 4, c, b + 2, a]
        };
        (corners.map(|p| run[p]), run[if last { b + 4 } else { b }])
    })
}

/// Triangulate one source boundary in its winding order. The caller must have
/// established the original split, or proved that this fan preserves coverage,
/// interpolation and clipping for the source polygon. Quad-strip input must
/// first be put in boundary order. Primitive identity stays with the original
/// polygon, and the prepared stage supplies its flat inputs from `provoking`.
pub(in crate::gpu::native_frame) fn polygon_triangles(
    boundary: &[u32], anchor: usize, provoking: usize,
) -> Result<impl Iterator<Item = ([u32; 3], u32)> + '_, &'static str> {
    let n = boundary.len();
    if n < 3 || anchor >= n || provoking >= n {
        return Err("primitive_conversion_polygon_boundary");
    }
    let at = move |i| boundary[(anchor + i) % n];
    Ok((1..n - 1).map(move |i| ([at(0), at(i), at(i + 1)], boundary[provoking])))
}

/// Expand one rectangle in the same strip order as the prepared rectangle form
/// (shared corner first, then the two adjacent corners). Use the existing form's
/// interpolation convention for each position or smooth varying component.
/// Flat inputs still come from the source provoking vertex.
pub(in crate::gpu::native_frame) fn rectangle_strip<const N: usize>(corners: [[f32; N]; 3]) -> [[f32; N]; 4] {
    let [origin, side_a, side_b] = corners;
    let far = std::array::from_fn(|i| (side_a[i] + side_b[i]) - origin[i]);
    [origin, side_a, side_b, far]
}

#[cfg(test)]
mod n13r_primitive_tests {
    use super::*;

    #[test]
    fn n13r_index_widening_and_restart_keep_real_vertices() {
        assert_eq!(index_plan(1, 1, 255, false, true), Ok(IndexPlan { width: 2, split_restart: true }));
        assert_eq!(index_plan(1, 1, 255, true, true), Ok(IndexPlan { width: 1, split_restart: false }));
        assert_eq!(index_plan(2, 1, 65535, true, false), Ok(IndexPlan { width: 2, split_restart: true }));
        assert_eq!(index_plan(1, 3, 0x1FF, false, false), Ok(IndexPlan { width: 2, split_restart: false }));
        let indices = [7, u32::MAX, 1, 7, 7, 3, 4, 7];
        let runs: Vec<_> = index_runs(&indices, 4, 3, 7).unwrap().collect();
        assert_eq!(runs, [&indices[1..3], &indices[5..7]]);
        assert_eq!(index_runs(&[256], 1, 0, 0).err(), Some("primitive_conversion_index_out_of_range"));
        assert_eq!(index_runs(&indices, 3, 0, 0).err(), Some("primitive_conversion_index_format"));
    }

    #[test]
    fn n13r_adjacency_keeps_order_and_provoking_vertex_across_runs() {
        let indices = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 99, 30, 31, 32, 33, 34, 35];
        let assembled: Vec<_> = index_runs(&indices, 2, 1, 99).unwrap()
            .flat_map(|run| triangle_strip_adjacency(run, true)).collect();
        assert_eq!(assembled, [
            ([10, 11, 12, 16, 14, 13], 14),
            ([12, 15, 16, 18, 14, 10], 16),
            ([14, 12, 16, 20, 18, 17], 18),
            ([16, 19, 20, 21, 18, 14], 20),
            ([30, 31, 32, 35, 34, 33], 34),
        ]);
        assert_eq!(triangle_strip_adjacency(&indices[..5], false).next(), None);
        assert_eq!(triangle_strip_adjacency(&indices[..9], false).last(), Some(([12, 15, 16, 17, 14, 10], 12)));
    }

    #[test]
    fn n13r_polygon_keeps_winding_and_one_provoking_vertex() {
        let triangles: Vec<_> = polygon_triangles(&[7, 8, 11, 10, 9], 2, 4).unwrap().collect();
        assert_eq!(triangles, [([11, 10, 9], 9), ([11, 9, 7], 9), ([11, 7, 8], 9)]);
        let quad: Vec<_> = polygon_triangles(&[4, 5, 7, 6], 0, 3).unwrap().collect();
        assert_eq!(quad, [([4, 5, 7], 6), ([4, 7, 6], 6)]);
        assert_eq!(polygon_triangles(&[1, 2], 0, 0).err(), Some("primitive_conversion_polygon_boundary"));
        assert_eq!(rectangle_strip([[2.0, 3.0], [2.0, 5.0], [8.0, 3.0]]),
            [[2.0, 3.0], [2.0, 5.0], [8.0, 3.0], [8.0, 5.0]]);
    }
}

/// The class of the primitive the program emits (`VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE`), as the mesh shader declares it
/// (`OutputPoints`, `OutputLinesEXT`, `OutputTrianglesEXT`).
pub(in crate::gpu::native_frame) type GsOut = rdna::translate::MeshOut;

/// The output class of `OUTPRIM_TYPE` (stream 0, the only stream that reaches the rasterizer: `VGT_STRMOUT_CONFIG` must be 0). The two
/// rectangle types have no mesh output form (the rectangle's fourth corner is the hardware's, as in the vertex path's `rect_list_unsupported`);
/// 5 to 63 are in no source.
pub(in crate::gpu::native_frame) fn out_prim(outprim: u32) -> Result<GsOut, &'static str> {
    rdna::translate::meshgs::out_of(outprim)
}

/// The input topology of a GS draw (`VGT_PRIMITIVE_TYPE`, enum `VGT_DI_PRIM_TYPE` of Mesa `gfx103.json`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) enum Topology {
    PointList,
    LineList,
    LineStrip,
    TriList,
    TriFan,
    TriStrip,
    LineListAdj,
    LineStripAdj,
    TriListAdj,
}

/// The vertices of one input primitive and where they sit in the draw (Vulkan "Primitive Topologies").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct Input {
    pub topology: Topology,
    /// K: the vertices one primitive has (1, 2, 3, 4 or 6).
    pub corners: u32,
}

/// The input of a draw's primitive type; the refusal name of a type or state the closed forms below do not cover. Restart is refused on every
/// topology: the mesh route reads vertex indices itself (no input assembler), so a restart index would be read as a vertex.
pub(in crate::gpu::native_frame) fn input(prim_type: u32, restart: bool) -> Result<Input, &'static str> {
    use Topology::*;
    if restart {
        return Err(INPUT_RESTART);
    }
    let (topology, corners) = match prim_type {
        1 => (PointList, 1),
        2 => (LineList, 2),
        3 => (LineStrip, 2),
        4 => (TriList, 3),
        5 => (TriFan, 3),
        6 => (TriStrip, 3),
        0x0A => (LineListAdj, 4),
        0x0B => (LineStripAdj, 4),
        0x0C => (TriListAdj, 6),
        0x0D => return Err(INPUT_TRISTRIP_ADJ),
        other => return Err(topology_name(other)),
    };
    Ok(Input { topology, corners })
}

/// `ngg_gs_input_topology:<value>`: one fixed name per value of the 6-bit field (a static table: no allocation).
#[cold]
fn topology_name(v: u32) -> &'static str {
    const NAMES: [&str; 64] = {
        const fn digit(n: u32) -> &'static str {
            // Each name is spelled out once: the table is the only place that has them.
            match n {
                0 => "ngg_gs_input_topology:0", 1 => "ngg_gs_input_topology:1", 2 => "ngg_gs_input_topology:2", 3 => "ngg_gs_input_topology:3",
                4 => "ngg_gs_input_topology:4", 5 => "ngg_gs_input_topology:5", 6 => "ngg_gs_input_topology:6", 7 => "ngg_gs_input_topology:7",
                8 => "ngg_gs_input_topology:8", 9 => "ngg_gs_input_topology:9", 10 => "ngg_gs_input_topology:10", 11 => "ngg_gs_input_topology:11",
                12 => "ngg_gs_input_topology:12", 13 => "ngg_gs_input_topology:13", 14 => "ngg_gs_input_topology:14", 15 => "ngg_gs_input_topology:15",
                16 => "ngg_gs_input_topology:16", 17 => "ngg_gs_input_topology:17", 18 => "ngg_gs_input_topology:18", 19 => "ngg_gs_input_topology:19",
                20 => "ngg_gs_input_topology:20", 21 => "ngg_gs_input_topology:21", _ => "ngg_gs_input_topology:other",
            }
        }
        let mut t = [""; 64];
        let mut i = 0;
        while i < 64 {
            t[i] = digit(i as u32);
            i += 1;
        }
        t
    };
    NAMES[(v & 0x3F) as usize]
}

impl Input {
    /// The draw vertex (its position in the draw's vertex order: the n-th index or the n-th auto index) at corner `corner` of input
    /// primitive `prim`, in the order a Vulkan geometry stage receives it.
    pub(in crate::gpu::native_frame) const fn vertex(self, prim: u32, corner: u32) -> u32 {
        use Topology::*;
        match self.topology {
            PointList => prim,
            LineList => 2 * prim + corner,
            LineStrip => prim + corner,
            TriList => 3 * prim + corner,
            // Vulkan: p_i = {v_(i+1), v_(i+2), v_0}.
            TriFan => match corner {
                0 => prim + 1,
                1 => prim + 2,
                _ => 0,
            },
            // Vulkan: p_i = {v_i, v_(i+(1+i%2)), v_(i+(2-i%2))}.
            TriStrip => match corner {
                0 => prim,
                1 => prim + 1 + prim % 2,
                _ => prim + 2 - prim % 2,
            },
            LineListAdj => 4 * prim + corner,
            LineStripAdj => prim + corner,
            TriListAdj => 6 * prim + corner,
        }
    }

    /// The draw vertex that is the primitive's provoking vertex (Vulkan: `VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT` or `LAST_VERTEX_EXT`).
    pub(in crate::gpu::native_frame) const fn provoking(self, prim: u32, last: bool) -> u32 {
        use Topology::*;
        match (self.topology, last) {
            (PointList, _) => prim,
            (LineList, false) => 2 * prim,
            (LineList, true) => 2 * prim + 1,
            (LineStrip, false) => prim,
            (LineStrip, true) => prim + 1,
            (TriList, false) => 3 * prim,
            (TriList, true) => 3 * prim + 2,
            (TriFan, false) => prim + 1,
            (TriFan, true) => prim + 2,
            (TriStrip, false) => prim,
            (TriStrip, true) => prim + 2,
            (LineListAdj, false) => 4 * prim + 1,
            (LineListAdj, true) => 4 * prim + 2,
            (LineStripAdj, false) => prim + 1,
            (LineStripAdj, true) => prim + 2,
            (TriListAdj, false) => 6 * prim,
            (TriListAdj, true) => 6 * prim + 4,
        }
    }

    /// How many draw vertices `prims` input primitives span at most (the vertex count a draw needs for them); the inverse of the draw's own
    /// count: the primitives a draw of `vertices` vertices makes (Vulkan: lists divide, strips and fans drop their lead-in).
    pub(in crate::gpu::native_frame) const fn primitives(self, vertices: u32) -> u32 {
        use Topology::*;
        match self.topology {
            PointList => vertices,
            LineList => vertices / 2,
            LineStrip => vertices.saturating_sub(1),
            TriList => vertices / 3,
            TriFan | TriStrip => vertices.saturating_sub(2),
            LineListAdj => vertices / 4,
            LineStripAdj => vertices.saturating_sub(3),
            TriListAdj => vertices / 6,
        }
    }
}

/// The sizing registers of the program (its own context pair) as the draw carries them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct Sizing {
    pub max_vert_out: u32,
    pub prim_amp_factor: u32,
    pub es_verts_per_subgroup: u32,
    pub gs_prims_per_subgroup: u32,
    pub max_verts_per_subgroup: u32,
}

impl Sizing {
    /// The five fields from the draw's registers.
    pub(in crate::gpu::native_frame) fn of(regs: &Regs) -> Self {
        let onchip = ctx(regs, VGT_GS_ONCHIP_CNTL);
        Self {
            max_vert_out: ctx(regs, VGT_GS_MAX_VERT_OUT) & 0x7FF,
            prim_amp_factor: ctx(regs, GE_NGG_SUBGRP_CNTL) & 0x1FF,
            es_verts_per_subgroup: onchip & 0x7FF,
            gs_prims_per_subgroup: onchip >> 11 & 0x7FF,
            max_verts_per_subgroup: ctx(regs, GE_MAX_OUTPUT_PER_SUBGROUP) & 0x3FF,
        }
    }
}

/// P: the input primitives one wave of `lanes` lanes (32 or 64: `VGT_SHADER_STAGES_EN.GS_W32_EN`) takes, with no vertex reuse inside the group
/// (primitive j uses the ES threads j*K to j*K+K-1). Every limit is one the hardware's own subgroup keeps, so any group within them is one the
/// program accepts: the primitives of the group (GS_PRIMS_PER_SUBGRP), its vertices (ES_VERTS_PER_SUBGRP, K per primitive), one lane for each ES
/// vertex and each GS thread (`lanes / K`), the vertices a primitive emits against the lanes that hold them (`lanes / MAX_VERT_OUT`), the output
/// primitives of its amplification (`lanes / PRIM_AMP_FACTOR`) and the output vertices of the subgroup (`MAX_VERTS_PER_SUBGROUP / MAX_VERT_OUT`).
/// A P of 0 is a primitive that emits more vertices than one wave has lanes: a named refusal (multi-wave subgroups are not built).
pub(in crate::gpu::native_frame) fn prims_per_group(lanes: u32, corners: u32, s: Sizing) -> Result<u32, &'static str> {
    if s.max_vert_out == 0 {
        return Err(MAX_VERT_OUT_ZERO);
    }
    if s.prim_amp_factor == 0 || s.es_verts_per_subgroup == 0 || s.gs_prims_per_subgroup == 0 || s.max_verts_per_subgroup == 0 {
        return Err(SIZING_ZERO);
    }
    let p = s.gs_prims_per_subgroup
        .min(s.es_verts_per_subgroup / corners)
        .min(lanes / corners)
        .min(lanes / s.max_vert_out)
        .min(lanes / s.prim_amp_factor)
        .min(s.max_verts_per_subgroup / s.max_vert_out);
    if p == 0 { Err(OVER_ONE_WAVE) } else { Ok(p) }
}

/// The workgroups a draw of `prims` input primitives launches at `p` per group.
pub(in crate::gpu::native_frame) const fn groups(prims: u32, p: u32) -> u32 {
    prims.div_ceil(p)
}

/// The input primitives group `group` holds and so its ES thread count: the last group may be short.
pub(in crate::gpu::native_frame) const fn group_counts(prims: u32, p: u32, group: u32, corners: u32) -> (u32, u32) {
    let left = prims.saturating_sub(group * p);
    let n = if left < p { left } else { p };
    (n * corners, n)
}

/// SGPR 3 of the GS wave (RDNA2 ISA 3.12.2: `{TGsize[3:0], WaveInSubgroup[3:0], GSWaveID[7:0], GSPrimCount[7:0], ESVertCount[7:0]}`): the
/// vertex and primitive counts of the group, `GSWaveID` 0 and `WaveInSubgroup` 0 (one wave), `TGsize` 1 (one wave in the threadgroup).
pub(in crate::gpu::native_frame) const fn sgpr3(es_verts: u32, gs_prims: u32) -> u32 {
    (es_verts & 0xFF) | (gs_prims & 0xFF) << 8 | 1 << 28
}

/// VGPR 0, 1 and 4 of GS thread `j` (the primitive's index in the group): the ES thread ids of the primitive's corners packed two to a dword,
/// `v0 = off0 | off1 << 16`, `v1 = off2 | off3 << 16`, `v4 = off4 | off5 << 16` (radeonsi `si_state_shaders.cpp`: "VGPR0 contains offsets 0, 1",
/// "VGPR1 contains offsets 2, 3", "If offsets 4, 5 are used ... VGPR[0:4] are always loaded"; Mesa `ac_nir_lower_intrinsics_to_args.c`). Corner c
/// of primitive j is ES thread `j*K + c`; offsets past the primitive's corners are 0.
pub(in crate::gpu::native_frame) fn offset_vgprs(corners: u32, j: u32) -> [u32; 3] {
    let off = |c: u32| if c < corners { j * corners + c } else { 0 };
    [off(0) | off(1) << 16, off(2) | off(3) << 16, off(4) | off(5) << 16]
}

/// How the shader reads the draw vertex of corner `c` of input primitive `p` (`rdna::translate::meshgs::word`): `MODE_PLAIN` is `mul * p + c`, the
/// fan and the strip have their own closed forms (`Input::vertex`).
pub(in crate::gpu::native_frame) const fn mode_and_stride(topology: Topology) -> (u32, u32) {
    use rdna::translate::meshgs::word::{MODE_FAN, MODE_PLAIN, MODE_STRIP};
    use Topology::*;
    match topology {
        PointList => (MODE_PLAIN, 1),
        LineList => (MODE_PLAIN, 2),
        LineStrip => (MODE_PLAIN, 1),
        TriList => (MODE_PLAIN, 3),
        TriFan => (MODE_FAN, 1),
        TriStrip => (MODE_STRIP, 1),
        LineListAdj => (MODE_PLAIN, 4),
        LineStripAdj => (MODE_PLAIN, 1),
        TriListAdj => (MODE_PLAIN, 6),
    }
}

/// The index buffer of a draw as the mesh shader reads it: the device address of the bound range, its kind and the elements it holds after the
/// first one the draw reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct IndexSource {
    pub address: u64,
    /// `meshgs::word::KIND_*`.
    pub kind: u32,
    /// The draw's first index (in elements) and the base vertex added to each index (a wrapped u32).
    pub first: u32,
    pub base_vertex: u32,
    /// Elements from `first` to the end of the bound range.
    pub count: u32,
}

/// The draw words (`meshgs::WORDS` dwords) one draw instance gives the shader, in the order of `meshgs::word`: the input primitives of the draw,
/// P, the shape word (vertex stride, mode, K, provoking vertex, index kind), the index address and its range, the first vertex or index, the base
/// vertex and the first instance. `vertices` is the draw's vertex count (an auto draw) or the index count (an indexed draw).
pub(in crate::gpu::native_frame) fn draw_words(input: Input, per_group: u32, last_provoking: bool, vertices: u32, auto_first_vertex: u32, index: Option<IndexSource>, first_instance: u32) -> [u32; 10] {
    use rdna::translate::meshgs::word;
    let (mode, stride) = mode_and_stride(input.topology);
    let kind = index.map_or(word::KIND_NONE, |i| i.kind);
    let shape = stride | mode << 4 | input.corners << 8 | u32::from(last_provoking) << 12 | kind << 16;
    let (lo, hi) = index.map_or((0, 0), |i| (i.address as u32, (i.address >> 32) as u32));
    let mut w = [0u32; 10];
    w[word::PRIMS as usize] = input.primitives(vertices);
    w[word::PER_GROUP as usize] = per_group;
    w[word::SHAPE as usize] = shape;
    w[word::INDEX_LO as usize] = lo;
    w[word::INDEX_HI as usize] = hi;
    w[word::FIRST as usize] = index.map_or(auto_first_vertex, |i| i.first);
    w[word::BASE_VERTEX as usize] = index.map_or(0, |i| i.base_vertex);
    w[word::INDEX_COUNT as usize] = index.map_or(0, |i| i.count);
    w[word::FIRST_INSTANCE as usize] = first_instance;
    w
}

/// A GS draw's launch: `(groups, instances)` of one `vkCmdDrawMeshTasksEXT(groups, instances, 1)` (group x, instance y), and the refusal name where
/// the draw does not fit the shader's own 8-bit counts of SGPR 3 (ES vertices and GS primitives of a group).
pub(in crate::gpu::native_frame) fn launch(input: Input, per_group: u32, vertices: u32, instances: u32) -> Result<(u32, u32), &'static str> {
    if per_group * input.corners > 0xFF || per_group > 0xFF {
        return Err(SGPR3_OVERFLOW);
    }
    Ok((groups(input.primitives(vertices), per_group), instances))
}

/// The VGT_PRIMITIVE_TYPE value (`VGT_DI_PRIM_TYPE`) of the primitive class a geometry draw rasterizes: the geometry shader's output class
/// (`VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE`, stream 0: 0 POINTLIST, 1 LINESTRIP, 2 TRISTRIP) as the point list (1), line strip (3) and triangle strip (6),
/// so the draw state decodes the rasterized topology (point size, line width and mode) from what is rasterized, not from the input primitive.
/// Any other value is returned as `input` (the gate has refused it by name already).
pub(in crate::gpu::native_frame) const fn raster_prim(outprim: u32, input: u32) -> u32 {
    match outprim & 0x3F {
        0 => 1,
        1 => 3,
        2 => 6,
        _ => input,
    }
}

/// An instanced draw with an ids table (one draw call each, `Issue::Indexed::ids`) has no mesh form: the instance index is the launch's.
pub(in crate::gpu::native_frame) const INSTANCE_IDS: &str = "ngg_gs_instance_id_table";
/// The index range a mesh draw reads must be a device address (the placed buffer has none).
pub(in crate::gpu::native_frame) const INDEX_ADDRESS: &str = "ngg_gs_index_address_unavailable";
/// An index range the engine rewrites before the draw (a line loop made indexed, a custom reset index: `indexform`) is not the game's own range: the mesh
/// shader reads the game's indices, so the rewrite is named a stop. (Restart and the line loop are already refused by `input`; this names the rest, so nothing is silent.)
pub(in crate::gpu::native_frame) const INDEX_REWRITE: &str = "ngg_gs_index_rewrite";

pub(in crate::gpu::native_frame) const SGPR3_OVERFLOW: &str = "ngg_gs_subgroup_counts_over_field";

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::regs::Space;

    fn game(max_vert_out: u32, amp: u32, es: u32, prims: u32, max_verts: u32) -> Sizing {
        Sizing { max_vert_out, prim_amp_factor: amp, es_verts_per_subgroup: es, gs_prims_per_subgroup: prims, max_verts_per_subgroup: max_verts }
    }

    #[test]
    fn out_prim_takes_the_three_classes_and_names_the_rest() {
        for v in 0..64u32 {
            let want = match v {
                0 => Ok(GsOut::Points),
                1 => Ok(GsOut::Lines),
                2 => Ok(GsOut::Triangles),
                3 | 4 => Err(OUT_PRIM_RECT),
                _ => Err(OUT_PRIM_RESERVED),
            };
            assert_eq!(out_prim(v), want, "OUTPRIM_TYPE {v}");
        }
        // Only the six field bits count (the other streams' types are not read).
        assert_eq!(out_prim(2 | 3 << 8 | 1 << 31), Ok(GsOut::Triangles));
        assert_eq!([GsOut::Points.indices(), GsOut::Lines.indices(), GsOut::Triangles.indices()], [1, 2, 3]);
    }

    #[test]
    fn gs_input_order_for_every_topology() {
        // Every value of VGT_PRIMITIVE_TYPE (6 bits): the nine forms and a named refusal for each other value.
        let kinds = [(1, 1), (2, 2), (3, 2), (4, 3), (5, 3), (6, 3), (0x0A, 4), (0x0B, 4), (0x0C, 6)];
        for t in 0..64u32 {
            match kinds.iter().find(|k| k.0 == t) {
                Some(&(_, k)) => assert_eq!(input(t, false).unwrap().corners, k, "type {t}"),
                None if t == 0x0D => assert_eq!(input(t, false), Err(INPUT_TRISTRIP_ADJ)),
                None => assert!(input(t, false).unwrap_err().starts_with("ngg_gs_input_topology:"), "type {t}"),
            }
            // Restart refuses every type, the closed forms assume none.
            assert_eq!(input(t, true), Err(INPUT_RESTART));
        }
        assert_eq!(input(0x16, false), Err("ngg_gs_input_topology:other"));
        assert_eq!(input(0, false), Err("ngg_gs_input_topology:0"));
        assert_eq!(input(7, false), Err("ngg_gs_input_topology:7"));
        assert_eq!(input(17, false), Err("ngg_gs_input_topology:17"));
        let order = |t, n, c| input(t, false).unwrap().vertex(n, c);
        // Lists and strips, corners in the order of Vulkan's lists.
        assert_eq!([order(1, 5, 0)], [5]);
        assert_eq!([order(2, 3, 0), order(2, 3, 1)], [6, 7]);
        assert_eq!([order(3, 3, 0), order(3, 3, 1)], [3, 4]);
        assert_eq!([order(4, 2, 0), order(4, 2, 1), order(4, 2, 2)], [6, 7, 8]);
        // Fan: {v(i+1), v(i+2), v0}.
        assert_eq!([order(5, 0, 0), order(5, 0, 1), order(5, 0, 2)], [1, 2, 0]);
        assert_eq!([order(5, 4, 0), order(5, 4, 1), order(5, 4, 2)], [5, 6, 0]);
        // Strip: even i {i, i+1, i+2}, odd i {i, i+2, i+1}.
        assert_eq!([order(6, 0, 0), order(6, 0, 1), order(6, 0, 2)], [0, 1, 2]);
        assert_eq!([order(6, 1, 0), order(6, 1, 1), order(6, 1, 2)], [1, 3, 2]);
        assert_eq!([order(6, 2, 0), order(6, 2, 1), order(6, 2, 2)], [2, 3, 4]);
        assert_eq!([order(6, 3, 0), order(6, 3, 1), order(6, 3, 2)], [3, 5, 4]);
        // Adjacency.
        assert_eq!((0..4).map(|c| order(0x0A, 2, c)).collect::<Vec<_>>(), [8, 9, 10, 11]);
        assert_eq!((0..4).map(|c| order(0x0B, 2, c)).collect::<Vec<_>>(), [2, 3, 4, 5]);
        assert_eq!((0..6).map(|c| order(0x0C, 1, c)).collect::<Vec<_>>(), [6, 7, 8, 9, 10, 11]);
        // Provoking vertex, first and last, against Vulkan's list (draw vertex numbers).
        let prov = |t, n, last| input(t, false).unwrap().provoking(n, last);
        for (t, n, first, last) in [
            (1, 4, 4, 4), (2, 3, 6, 7), (3, 3, 3, 4), (4, 2, 6, 8), (5, 3, 4, 5), (6, 3, 3, 5), (6, 2, 2, 4),
            (0x0A, 2, 9, 10), (0x0B, 2, 3, 4), (0x0C, 1, 6, 10),
        ] {
            assert_eq!((prov(t, n, false), prov(t, n, true)), (first, last), "type {t} prim {n}");
        }
        // The provoking vertex is always one of the primitive's own corners.
        for t in [1, 2, 3, 4, 5, 6, 0x0A, 0x0B, 0x0C] {
            let i = input(t, false).unwrap();
            for n in 0..9 {
                for last in [false, true] {
                    assert!((0..i.corners).any(|c| i.vertex(n, c) == i.provoking(n, last)), "type {t} prim {n} last {last}");
                }
            }
        }
        // Primitive counts of a draw.
        for (t, v, want) in [(1, 7, 7), (2, 7, 3), (3, 7, 6), (3, 1, 0), (4, 7, 2), (5, 7, 5), (6, 2, 0), (6, 7, 5), (0x0A, 9, 2), (0x0B, 9, 6), (0x0B, 2, 0), (0x0C, 13, 2)] {
            assert_eq!(input(t, false).unwrap().primitives(v), want, "type {t} vertices {v}");
        }
    }

    #[test]
    fn prims_per_group_from_the_registers() {
        // The two game programs (their own context pairs): gs_main (MAX_VERT_OUT 12, amp 10, ES 24, prims 21, max verts 252) and the cube-render
        // program (18, 16, 24, 11, 198), a triangle list (K 3), at both wave sizes.
        assert_eq!(prims_per_group(32, 3, game(12, 10, 24, 21, 252)), Ok(2));
        assert_eq!(prims_per_group(64, 3, game(12, 10, 24, 21, 252)), Ok(5));
        assert_eq!(prims_per_group(32, 3, game(18, 16, 24, 11, 198)), Ok(1));
        assert_eq!(prims_per_group(64, 3, game(18, 16, 24, 11, 198)), Ok(3));
        // Each limit alone is the binding one.
        let big = game(1, 1, 1000, 1000, 1000);
        assert_eq!(prims_per_group(32, 3, big), Ok(10)); // lanes / K
        assert_eq!(prims_per_group(64, 3, big), Ok(21));
        assert_eq!(prims_per_group(32, 1, game(1, 1, 1000, 7, 1000)), Ok(7)); // GS_PRIMS
        assert_eq!(prims_per_group(32, 3, game(1, 1, 9, 1000, 1000)), Ok(3)); // ES_VERTS / K
        assert_eq!(prims_per_group(64, 1, game(8, 1, 1000, 1000, 1000)), Ok(8)); // lanes / MAX_VERT_OUT
        assert_eq!(prims_per_group(64, 1, game(1, 5, 1000, 1000, 1000)), Ok(12)); // lanes / amp
        assert_eq!(prims_per_group(64, 1, game(4, 1, 1000, 1000, 20)), Ok(5)); // MAX_VERTS / MAX_VERT_OUT
        // Every MAX_VERT_OUT around the wave: a primitive that emits more than a wave has lanes names the one-wave cap.
        for lanes in [32, 64] {
            for mvo in [1, 12, 18, 32, 33, 64, 65, 1023] {
                let r = prims_per_group(lanes, 3, game(mvo, 1, 1000, 1000, 1023));
                if mvo > lanes { assert_eq!(r, Err(OVER_ONE_WAVE), "{lanes} {mvo}"); } else { assert!(r.unwrap() >= 1, "{lanes} {mvo}"); }
            }
        }
        // Zero fields.
        assert_eq!(prims_per_group(32, 3, game(0, 1, 9, 9, 9)), Err(MAX_VERT_OUT_ZERO));
        for s in [game(1, 0, 9, 9, 9), game(1, 1, 0, 9, 9), game(1, 1, 9, 0, 9), game(1, 1, 9, 9, 0)] {
            assert_eq!(prims_per_group(32, 3, s), Err(SIZING_ZERO));
        }
        // Five ES vertices cannot hold one K=6 primitive.
        assert_eq!(prims_per_group(64, 6, game(1, 1, 5, 9, 9)), Err(OVER_ONE_WAVE));
    }

    #[test]
    fn sizing_reads_the_fields_at_their_bits() {
        let mut r = Regs::new();
        r.set(Space::Ctx, (VGT_GS_MAX_VERT_OUT - 0x28000) / 4, 0xFFFF_F800 | 12);
        r.set(Space::Ctx, (GE_NGG_SUBGRP_CNTL - 0x28000) / 4, 3 << 9 | 10);
        r.set(Space::Ctx, (VGT_GS_ONCHIP_CNTL - 0x28000) / 4, 3 << 22 | 21 << 11 | 24);
        r.set(Space::Ctx, (GE_MAX_OUTPUT_PER_SUBGROUP - 0x28000) / 4, 0xFC00 | 252);
        assert_eq!(Sizing::of(&r), game(12, 10, 24, 21, 252));
    }

    #[test]
    fn thread_inputs_for_a_made_up_group() {
        // SGPR 3: ESVertCount [7:0], GSPrimCount [15:8], GSWaveID [23:16] = 0, WaveInSubgroup [27:24] = 0, TGsize [31:28] = 1.
        assert_eq!(sgpr3(6, 2), 6 | 2 << 8 | 1 << 28);
        assert_eq!(sgpr3(0x1FF, 0x1FF), 0xFF | 0xFF << 8 | 1 << 28);
        // Triangle (K 3), thread 2: ES threads 6, 7, 8; the rest of the offsets are 0.
        assert_eq!(offset_vgprs(3, 2), [6 | 7 << 16, 8, 0]);
        // Point and line.
        assert_eq!(offset_vgprs(1, 5), [5, 0, 0]);
        assert_eq!(offset_vgprs(2, 5), [10 | 11 << 16, 0, 0]);
        // Triangle with adjacency (K 6) uses all three words.
        assert_eq!(offset_vgprs(6, 1), [6 | 7 << 16, 8 | 9 << 16, 10 | 11 << 16]);
        // The group counts: 100 triangles at P 2 make 50 groups; 101 make 51 and the last holds one.
        assert_eq!((groups(100, 2), groups(101, 2), groups(0, 2)), (50, 51, 0));
        assert_eq!(group_counts(101, 2, 0, 3), (6, 2));
        assert_eq!(group_counts(101, 2, 50, 3), (3, 1));
        // Every thread of every group reads only ES threads the group has.
        for k in [1, 2, 3, 4, 6] {
            for p in 1..=5 {
                let (es, prims) = group_counts(13, p, 0, k);
                for j in 0..prims {
                    let v = offset_vgprs(k, j);
                    for c in 0..k {
                        let off = (v[(c / 2) as usize] >> (16 * (c % 2))) & 0xFFFF;
                        assert!(off < es, "k {k} p {p} thread {j} corner {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn draw_words_carry_the_shape_the_shader_decodes() {
        use rdna::translate::meshgs::word::*;
        let tri = input(4, false).unwrap();
        let w = draw_words(tri, 2, false, 99, 7, None, 3);
        assert_eq!(w[PRIMS as usize], 33);
        assert_eq!(w[PER_GROUP as usize], 2);
        assert_eq!(w[SHAPE as usize] & 0xF, 3, "stride of a triangle list");
        assert_eq!(w[SHAPE as usize] >> 4 & 3, MODE_PLAIN);
        assert_eq!(w[SHAPE as usize] >> 8 & 0xF, 3, "K");
        assert_eq!(w[SHAPE as usize] >> 12 & 1, 0);
        assert_eq!(w[SHAPE as usize] >> 16 & 3, KIND_NONE);
        assert_eq!((w[FIRST as usize], w[BASE_VERTEX as usize], w[INDEX_COUNT as usize], w[FIRST_INSTANCE as usize]), (7, 0, 0, 3));
        // Every topology: the mode and the stride the shader uses give the closed form of `Input::vertex` for every primitive and corner.
        for t in [1, 2, 3, 4, 5, 6, 0x0A, 0x0B, 0x0C] {
            let i = input(t, false).unwrap();
            let (mode, mul) = mode_and_stride(i.topology);
            for p in 0..9u32 {
                for c in 0..i.corners {
                    let odd = p & 1;
                    let n = match mode {
                        MODE_FAN => [p + 1, p + 2, 0][c as usize],
                        MODE_STRIP => [p, p + 1 + odd, p + 2 - odd][c as usize],
                        _ => mul * p + c,
                    };
                    assert_eq!(n, i.vertex(p, c), "type {t} prim {p} corner {c}");
                }
            }
        }
        // An indexed draw: the buffer, its kind, first index, base vertex and range.
        let idx = IndexSource { address: 0x0000_0123_4567_89AC, kind: KIND_U16, first: 5, base_vertex: u32::MAX, count: 40 };
        let w = draw_words(input(6, false).unwrap(), 5, true, 30, 0, Some(idx), 0);
        assert_eq!((w[INDEX_LO as usize], w[INDEX_HI as usize]), (0x4567_89AC, 0x123));
        assert_eq!((w[FIRST as usize], w[BASE_VERTEX as usize], w[INDEX_COUNT as usize]), (5, u32::MAX, 40));
        assert_eq!(w[SHAPE as usize] >> 16 & 3, KIND_U16);
        assert_eq!(w[SHAPE as usize] >> 12 & 1, 1);
        assert_eq!(w[PRIMS as usize], 28);
        // The launch: 100 vertices of a triangle list at P 2 are 17 groups; the instances are the y dimension.
        assert_eq!(launch(tri, 2, 100, 3), Ok((17, 3)));
        assert_eq!(launch(tri, 2, 0, 3), Ok((0, 3)));
        assert_eq!(launch(tri, 100, 100, 1), Err(SGPR3_OVERFLOW));
    }
}
