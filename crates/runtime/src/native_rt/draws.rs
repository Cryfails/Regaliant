//! The verify executor's draws, stage 3's first slice (docs/NATIVE-DESIGN.md
//! 7a, 7f; `DS_NATIVE_EXEC_DRAWS=1`). On the title's thread a draw's plan is
//! read from its registers as main's draw path reads them
//! (`gpu::exec::draw`: the baked state of `gfx_key_ahead`, the dynamic state
//! of `draw_inner`, the targets of `color_surface` and `depth_surface`, the
//! pixel stage's interpolants and exports of `shaders::ps_spec`); the
//! executor makes the pipeline of the pair of native modules with that state
//! and records the draw over its own images. Left out (and their targets
//! counted as left-out writes): rect lists (main draws them through a
//! geometry stage), multisampling, depth and stencil clears through
//! DB_RENDER_CONTROL, colour modes other than normal, indirect draws whose
//! vertex stage takes the base vertex or the draw's index in a user SGPR,
//! 8-bit indices. Indirect and multi-draws read their arguments and counts
//! on the GPU from the mirror; the start instance reaches the vertex stage
//! through gl_BaseInstance (`Spec::base_instance_sgpr`), as main's GPU-read
//! draws take it.

use crate::gpu::images::{cb_format, ImageKey};
use ::native::exec::{DrawArgs, DynState, GfxDesc};
use ::native::pm4::{op, Command, DrawState, Regs, Space};
use ash::vk;
use rdna::translate::{MrtSpec, PsInput};
use std::sync::{Arc, OnceLock};

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_DRAWS").ok().as_deref() == Some("1"))
}

/// A target: its image's key (as main's cache keys it), the level and layer
/// drawn to and the attachment view's format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Surface {
    pub key: ImageKey,
    pub mip: u32,
    pub slice: u32,
    /// Its fast-clear metadata (DCC of colour, HTILE of depth; 0: none) and
    /// clear values (CB_COLORn_CLEAR_WORD0/1; DB_DEPTH_CLEAR, DB_STENCIL_CLEAR).
    pub meta: u64,
    pub clear: [u32; 2],
    /// A depth target's stencil plane (DB_STENCIL_READ_BASE; 0: none): the
    /// title samples it as an R8_UINT texture.
    pub stencil: u64,
}

/// The pixel stage's state-dependent spec (the translation's inputs).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PsState {
    pub inputs: Vec<(u8, bool, Option<u8>)>,
    pub input_addr: u32,
    pub mrt: [(u8, u8); 8],
    pub early: bool,
    /// The draw's state lets the tests run before a program that writes no memory
    /// (`Spec::early_ok`, `early_ok`).
    pub early_ok: bool,
    pub wave64: bool,
}

/// Whether the draw's state lets the depth and stencil tests run before a pixel program that
/// writes no memory (`Spec::early_ok`, main's rule in `gpu::shaders`): it exports no depth,
/// stencil or coverage, and it cannot kill (DB_SHADER_CONTROL.KILL_ENABLE clear, no alpha to
/// coverage) or the draw writes neither depth nor stencil. Such programs keep their early tests
/// with the LOD statistics' atomics.
fn early_ok(r: &dyn Fn(u32) -> u32) -> bool {
    let dsc = r(0x2880C);
    let dctl = r(0x28800);
    let z_write = dctl & 6 == 6;
    let s_write = dctl & 1 != 0 && (r(0x28430) | r(0x28434)) & 0x00FF_0000 != 0 && r(0x2842C) & 0xFF_FFFF != 0;
    let exports = dsc & (0x7 | 0x3 << 7) != 0;
    let may_kill = dsc & (1 << 6) != 0 || r(0x28B70) & 1 != 0;
    !exports && (!may_kill || !(z_write || s_write))
}

impl PsState {
    pub fn apply(&self, s: &mut rdna::translate::Spec) {
        s.ps_inputs = self.inputs.iter().map(|&(param, flat, default)| PsInput { param, flat, default }).collect();
        s.ps_input_addr = self.input_addr;
        for (m, &(export_format, class)) in self.mrt.iter().enumerate() {
            s.mrt[m] = MrtSpec { export_format, class };
        }
        s.early_tests = self.early;
        s.early_ok = self.early_ok;
        s.wave64 = self.wave64;
        // (The stages share set 0: the pixel stage's bindings after the vertex stage's.)
        s.binding_base = 32;
    }
}

/// A draw's state: what its context registers, its primitive type, its pixel stage's exports, a
/// stage's memory writes and whether it reads indices decide (`plan_state`). The draws that follow
/// share it while those stay the same (the pre-walk's `plan_keep`).
pub struct PlanState {
    pub desc: GfxDesc,
    pub dynamic: DynState,
    pub colors: [Option<Surface>; 8],
    pub depth: Option<(Surface, bool)>,
    pub extent: (u32, u32),
    pub ps: PsState,
    pub vs_wave64: bool,
    /// A DB_RENDER_CONTROL clear: (depth, stencil, their values).
    pub ds_clear: Option<(bool, bool, f32, u32)>,
}

/// Two draws' states alike bit for bit (the dynamic state's floats by their bits).
pub fn state_same(a: &PlanState, b: &PlanState) -> bool {
    let (x, y) = (&a.dynamic, &b.dynamic);
    let vp = |v: &vk::Viewport| [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits);
    let sc = |r: &vk::Rect2D| (r.offset.x, r.offset.y, r.extent.width, r.extent.height);
    let bias = |v: Option<(f32, f32, f32)>| v.map(|b| (b.0.to_bits(), b.1.to_bits(), b.2.to_bits()));
    let clear = |v: Option<(bool, bool, f32, u32)>| v.map(|c| (c.0, c.1, c.2.to_bits(), c.3));
    a.desc == b.desc
        && a.colors == b.colors
        && a.depth == b.depth
        && a.extent == b.extent
        && a.ps == b.ps
        && a.vs_wave64 == b.vs_wave64
        && clear(a.ds_clear) == clear(b.ds_clear)
        && vp(&x.viewport) == vp(&y.viewport)
        && sc(&x.scissor) == sc(&y.scissor)
        && x.cull == y.cull
        && x.front == y.front
        && x.topology == y.topology
        && x.restart == y.restart
        && x.z_test == y.z_test
        && x.z_write == y.z_write
        && x.z_op == y.z_op
        && x.s_test == y.s_test
        && x.stencil == y.stencil
        && bias(x.bias) == bias(y.bias)
        && x.blend_constants.map(f32::to_bits) == y.blend_constants.map(f32::to_bits)
}

/// A draw's plan: its state (shared, read through `Deref`) and its own arguments.
pub struct Plan {
    pub st: Arc<PlanState>,
    pub args: DrawArgs,
    /// The index bytes the draw reads (guest address, bytes).
    pub indices: Option<(u64, u64)>,
    /// Indirect arguments and counts it reads (guest address, bytes).
    pub reads: Vec<(u64, u64)>,
    /// The vertex stage's user SGPR that takes the start instance (an
    /// indirect draw's: from gl_BaseInstance).
    pub base_instance: Option<u16>,
}

impl std::ops::Deref for Plan {
    type Target = PlanState;
    fn deref(&self) -> &PlanState {
        &self.st
    }
}

fn f32r(v: u32) -> f32 {
    f32::from_bits(v)
}

fn compare_op(f: u32) -> vk::CompareOp {
    match f & 7 {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::LESS,
        2 => vk::CompareOp::EQUAL,
        3 => vk::CompareOp::LESS_OR_EQUAL,
        4 => vk::CompareOp::GREATER,
        5 => vk::CompareOp::NOT_EQUAL,
        6 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

fn stencil_op(op: u32) -> vk::StencilOp {
    match op & 0xF {
        1 => vk::StencilOp::ZERO,
        3 | 4 => vk::StencilOp::REPLACE,
        5 => vk::StencilOp::INCREMENT_AND_CLAMP,
        6 => vk::StencilOp::DECREMENT_AND_CLAMP,
        7 => vk::StencilOp::INVERT,
        8 => vk::StencilOp::INCREMENT_AND_WRAP,
        9 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

/// The colour targets a pixel program exports (MRT 0-7).
pub fn mrt_mask(insts: &[rdna::Inst]) -> u32 {
    insts.iter().filter(|i| i.enc == rdna::Enc::Exp && i.exp_target() < 8).fold(0, |m, i| m | 1 << i.exp_target())
}

/// A draw's plan, or why the first slice leaves it out.
/// `writes_memory`: a stage writes buffers or storage images (a draw without
/// targets then still runs, as main's attachless draws do).
pub fn plan(regs: &Regs, ds: &DrawState, cmd: &Command, ps_exports: Option<u32>, writes_memory: bool) -> Result<Plan, &'static str> {
    let indexed = draw_indexed(cmd).ok_or("other commands")?;
    let st = plan_state(regs, ps_exports, writes_memory, indexed)?;
    plan_args(regs, ds, cmd, Arc::new(st))
}

/// Whether a draw reads indices (None: not a draw).
pub fn draw_indexed(cmd: &Command) -> Option<bool> {
    match cmd {
        Command::Draw { kind, .. } | Command::DrawIndirect { kind, .. } => Some(!matches!(*kind, op::DRAW_INDEX_AUTO | op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI)),
        _ => None,
    }
}

/// `plan`'s state part: from the context registers, the primitive type (VGT_PRIMITIVE_TYPE), the
/// pixel stage's exports, a stage's memory writes and whether the draw reads indices alone.
pub fn plan_state(regs: &Regs, ps_exports: Option<u32>, writes_memory: bool, indexed: bool) -> Result<PlanState, &'static str> {
    let r = |byte: u32| regs.get(Space::Context, (byte - 0x28000) / 4);
    let cb_color_control = r(0x28808);
    let cb_mode = (cb_color_control >> 4) & 7;
    let clip = r(0x28810);
    if clip & (1 << 22) != 0 {
        return Err("rasterization killed");
    }
    if cb_mode > 1 {
        return Err("colour modes other than normal");
    }
    let prim = regs.get(Space::Uconfig, 0x242) & 0x3F;
    let (topology, class, rect) = match prim {
        1 => (vk::PrimitiveTopology::POINT_LIST, 0u8, false),
        2 => (vk::PrimitiveTopology::LINE_LIST, 1, false),
        3 => (vk::PrimitiveTopology::LINE_STRIP, 1, false),
        4 => (vk::PrimitiveTopology::TRIANGLE_LIST, 2, false),
        5 => (vk::PrimitiveTopology::TRIANGLE_FAN, 2, false),
        6 => (vk::PrimitiveTopology::TRIANGLE_STRIP, 2, false),
        // (The Agc rect list and the hardware RECTLIST: a geometry stage makes the rectangles.)
        7 | 0x11 => (vk::PrimitiveTopology::TRIANGLE_LIST, 2, true),
        _ => return Err("other primitive types"),
    };
    if r(0x28BE0) & 7 != 0 {
        return Err("multisampling");
    }
    let db_render = r(0x28000);
    // Targets.
    let target_mask = r(0x28238) & r(0x2823C);
    let col_format = r(0x28714);
    let mrt = ps_exports.unwrap_or(0);
    let mut desc = GfxDesc { colors: [vk::Format::UNDEFINED; 8], depth: vk::Format::UNDEFINED, blend: [0; 8], masks: [0; 8], topology_class: class, depth_clamp: clip & (3 << 26) != 0, rect };
    let mut colors: [Option<Surface>; 8] = [None; 8];
    let mut extent = (u32::MAX, u32::MAX);
    if cb_mode == 1 {
        for n in 0..8u32 {
            let m = (target_mask >> (4 * n)) & 0xF;
            if m == 0 || mrt & (1 << n) == 0 || (col_format >> (4 * n)) & 0xF == 0 {
                continue;
            }
            let reg = |o: u32| r(0x28C60 + 0x3C * n + o);
            let info = reg(0x10);
            let fmt = (info >> 2) & 0x1F;
            if fmt == 0 {
                continue;
            }
            let format = cb_format(fmt, (info >> 8) & 7, (info >> 11) & 3).ok_or("colour target formats")?;
            let base = ((reg(0) as u64) << 8) | ((r(0x28E40 + 4 * n) as u64 & 0xFF) << 40);
            let (a2, a3, view) = (r(0x28EC0 + 4 * n), r(0x28EE0 + 4 * n), reg(0xC));
            let key = ImageKey { base, format, width: ((a2 >> 14) & 0x3FFF) + 1, height: (a2 & 0x3FFF) + 1, layers: (a3 & 0x1FFF) + 1, levels: (a2 >> 28) + 1, ty3d: (a3 >> 24) & 3 == 2, cube: false };
            let mip = (view >> 26) & 0xF;
            extent = (extent.0.min((key.width >> mip).max(1)), extent.1.min((key.height >> mip).max(1)));
            // (DCC: INFO.DCC_ENABLE, as main's `color_surface`.)
            let meta = if info & (1 << 28) != 0 { ((reg(0x34) as u64) << 8) | ((r(0x28EA0 + 4 * n) as u64 & 0xFF) << 40) } else { 0 };
            colors[n as usize] = Some(Surface { key, mip, slice: view & 0x1FFF, meta, clear: [reg(0x2C), reg(0x30)], stencil: 0 });
            desc.colors[n as usize] = format;
            desc.blend[n as usize] = r(0x28780 + 4 * n);
            desc.masks[n as usize] = m as u8;
        }
    }
    let (zinfo, sinfo) = (r(0x28040), r(0x28044));
    let dformat = match (zinfo & 3, sinfo & 1) {
        (0, 0) => None,
        (1, 0) => Some(vk::Format::D16_UNORM),
        (3, 0) => Some(vk::Format::D32_SFLOAT),
        (_, 1) => Some(vk::Format::D32_SFLOAT_S8_UINT),
        _ => None,
    };
    let has_z = dformat.is_some() && zinfo & 3 != 0;
    let has_s = dformat == Some(vk::Format::D32_SFLOAT_S8_UINT);
    let dctl = r(0x28800);
    let z_test = has_z && dctl & 2 != 0;
    let z_write = z_test && dctl & 4 != 0;
    let s_test = has_s && dctl & 1 != 0;
    // (DB_RENDER_CONTROL's clears: the depth and stencil cleared over the draw's scissor, as main
    // does.)
    let (clear_z, clear_s) = (has_z && db_render & 1 != 0, has_s && db_render & 2 != 0);
    let ds_clear = (clear_z || clear_s).then(|| (clear_z, clear_s, f32r(r(0x2802C)), r(0x28028) & 0xFF));
    let mut depth = None;
    if z_test || s_test || clear_z || clear_s {
        let f = dformat.unwrap();
        let stencil_base = ((r(0x2804C) as u64) << 8) | ((r(0x2806C) as u64 & 0xFF) << 40);
        let base = if zinfo & 3 != 0 { ((r(0x28048) as u64) << 8) | ((r(0x28068) as u64 & 0xFF) << 40) } else { stencil_base };
        let size = r(0x2801C);
        let view = r(0x28008);
        let slice = (view & 0x7FF) | (((view >> 11) & 3) << 11);
        let slice_max = ((view >> 13) & 0x7FF) | (((view >> 30) & 3) << 11);
        let key = ImageKey { base, format: f, width: (size & 0x3FFF) + 1, height: ((size >> 16) & 0x3FFF) + 1, layers: slice_max.max(slice) + 1, levels: ((zinfo >> 16) & 0xF) + 1, ty3d: false, cube: false };
        let mip = (view >> 26) & 0xF;
        extent = (extent.0.min((key.width >> mip).max(1)), extent.1.min((key.height >> mip).max(1)));
        // (HTILE: Z_INFO.TILE_SURFACE_ENABLE.)
        let meta = if zinfo & (1 << 29) != 0 { ((r(0x28014) as u64) << 8) | ((r(0x28078) as u64 & 0xFF) << 40) } else { 0 };
        depth = Some((Surface { key, mip, slice, meta, clear: [r(0x2802C), r(0x28028)], stencil: if has_s { stencil_base } else { 0 } }, has_s));
        desc.depth = f;
    }
    if colors.iter().all(Option::is_none) && depth.is_none() {
        if !writes_memory {
            return Err("no targets and no memory writes");
        }
        // (Attachless: the render area of the screen scissor, else the viewport's.)
        let br = r(0x28034);
        let (w, h) = (br & 0xFFFF, (br >> 16) & 0xFFFF);
        extent = if w > 0 && h > 0 { (w, h) } else { ((2.0 * f32r(r(0x2843C))).abs().max(1.0) as u32, (2.0 * f32r(r(0x28444))).abs().max(1.0) as u32) };
    }
    if ps_exports.is_none() && colors.iter().any(Option::is_some) {
        return Err("no pixel stage");
    }
    // Dynamic state.
    let area = extent;
    let vte = r(0x28818);
    let (xs, xo, ys, yo, zs, zo) = (f32r(r(0x2843C)), f32r(r(0x28440)), f32r(r(0x28444)), f32r(r(0x28448)), f32r(r(0x2844C)), f32r(r(0x28450)));
    let viewport = if vte & 0x3F == 0x3F && xs != 0.0 && ys != 0.0 {
        vk::Viewport { x: xo - xs, y: yo - ys, width: 2.0 * xs, height: 2.0 * ys, min_depth: zo.clamp(0.0, 1.0), max_depth: (zo + zs).clamp(0.0, 1.0) }
    } else {
        vk::Viewport { x: 0.0, y: 0.0, width: area.0 as f32, height: area.1 as f32, min_depth: 0.0, max_depth: 1.0 }
    };
    let mut sc = (0i32, 0i32, area.0 as i32, area.1 as i32);
    let vport = r(0x28A48) & 2 != 0;
    for (tl, br, bits) in [(0x28030u32, 0x28034u32, 0xFFFFu32), (0x28204, 0x28208, 0x7FFF), (0x28240, 0x28244, 0x7FFF), (0x28250, 0x28254, 0x7FFF)] {
        if tl == 0x28250 && !vport {
            continue;
        }
        let (a, b) = (r(tl), r(br));
        let (x0, y0, x1, y1) = ((a & bits) as i32, ((a >> 16) & bits) as i32, (b & bits) as i32, ((b >> 16) & bits) as i32);
        if x1 > x0 && y1 > y0 {
            sc = (sc.0.max(x0), sc.1.max(y0), sc.2.min(x1), sc.3.min(y1));
        }
    }
    let scissor = vk::Rect2D { offset: vk::Offset2D { x: sc.0, y: sc.1 }, extent: vk::Extent2D { width: (sc.2 - sc.0).max(0) as u32, height: (sc.3 - sc.1).max(0) as u32 } };
    let mode = r(0x28814);
    let mut cull = vk::CullModeFlags::NONE;
    if mode & 1 != 0 && !rect {
        cull |= vk::CullModeFlags::FRONT;
    }
    if mode & 2 != 0 && !rect {
        cull |= vk::CullModeFlags::BACK;
    }
    let front = if mode & 4 != 0 { vk::FrontFace::CLOCKWISE } else { vk::FrontFace::COUNTER_CLOCKWISE };
    let restart = r(0x28A94) & 1 != 0 && matches!(prim, 3 | 5 | 6) && indexed;
    let sctl = r(0x2842C);
    let (refm, refm_bf) = (r(0x28430), r(0x28434));
    let back = dctl & (1 << 7) != 0;
    let ffunc = compare_op(dctl >> 8);
    let bfunc = if back { compare_op(dctl >> 20) } else { ffunc };
    let bs = if back { sctl >> 12 } else { sctl };
    let rb = if back { refm_bf } else { refm };
    let stencil = [
        (stencil_op(sctl), stencil_op(sctl >> 4), stencil_op(sctl >> 8), ffunc, refm & 0xFF, (refm >> 8) & 0xFF, (refm >> 16) & 0xFF),
        (stencil_op(bs), stencil_op(bs >> 4), stencil_op(bs >> 8), bfunc, rb & 0xFF, (rb >> 8) & 0xFF, (rb >> 16) & 0xFF),
    ];
    let poly_offset = mode & (3 << 11) != 0;
    let bias = if poly_offset {
        let (sr, or) = if mode & (1 << 11) != 0 { (0x28B80, 0x28B84) } else { (0x28B88, 0x28B8C) };
        Some((f32r(r(or)), f32r(r(0x28B7C)), f32r(r(sr)) / 16.0))
    } else {
        None
    };
    let blend_constants = [f32r(r(0x28414)), f32r(r(0x28418)), f32r(r(0x2841C)), f32r(r(0x28420))];
    let dynamic = DynState { viewport, scissor, cull, front, topology, restart, z_test, z_write, z_op: compare_op(dctl >> 4), s_test, stencil, bias, blend_constants };
    // The pixel stage's spec from the registers (main's `ps_spec`).
    let in_control = r(0x286D8);
    let inputs = (0..(in_control & 0x3F).min(32))
        .map(|n| {
            let c = r(0x28644 + 4 * n);
            let off = c & 0x3F;
            ((off & 0x1F) as u8, (c >> 10) & 1 != 0, (off & 0x20 != 0).then_some(((c >> 8) & 3) as u8))
        })
        .collect();
    let mut mrt_spec = [(0u8, 0u8); 8];
    for (m, slot) in mrt_spec.iter_mut().enumerate() {
        let info = r(0x28C70 + 0x3C * m as u32);
        let cls = match (info >> 8) & 7 {
            4 => 2,
            5 => 1,
            _ => 0,
        };
        // (A target the shader exports nothing to keeps no class: nothing is written there.)
        let f = ((col_format >> (4 * m)) & 0xF) as u8;
        *slot = (f, if f == 0 { 0 } else { cls });
    }
    let ps = PsState { inputs, input_addr: r(0x286D0), mrt: mrt_spec, early: r(0x2880C) & (1 << 12) != 0, early_ok: early_ok(&r), wave64: (in_control >> 15) & 1 == 0 };
    let vs_wave64 = (r(0x28B54) >> 22) & 1 == 0;
    Ok(PlanState { desc, dynamic, colors, depth, extent: (extent.0.max(1), extent.1.max(1)), ps, vs_wave64, ds_clear })
}

/// `plan`'s part of the draw's own over its state: its arguments and the bytes they read.
pub fn plan_args(regs: &Regs, ds: &DrawState, cmd: &Command, st: Arc<PlanState>) -> Result<Plan, &'static str> {
    let r = |byte: u32| regs.get(Space::Context, (byte - 0x28000) / 4);
    let (kind, count, offset, payload): (u32, u32, u32, &[u32]) = match cmd {
        Command::Draw { kind, count, offset, .. } => (*kind, *count, *offset, &[]),
        Command::DrawIndirect { kind, payload, .. } => (*kind, 0, 0, &payload[..]),
        _ => return Err("other commands"),
    };
    let indexed = !matches!(kind, op::DRAW_INDEX_AUTO | op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI);
    let instances = ds.instances.max(1);
    let base_vertex = r(0x28408) as i32;
    if matches!(kind, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI) {
        // (`DS_NATIVE_EXEC_INDIRECT=0`: left out, as before; `single`: the multi-draws left out.)
        static IND: OnceLock<String> = OnceLock::new();
        let ind = IND.get_or_init(|| std::env::var("DS_NATIVE_EXEC_INDIRECT").unwrap_or_default());
        if ind == "0" {
            return Err("indirect draws (switched off)");
        }
        if ind == "single" && matches!(kind, op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI) {
            return Err("multi-draws (switched off)");
        }
        let p = |i: usize| payload.get(i).copied().unwrap_or(0);
        let multi = matches!(kind, op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI);
        let (vtx_loc, inst_loc, id_on) = if multi { (p(1) & 0xFFFF, p(2) & 0xFFFF, p(3) & (1 << 31) != 0 && p(3) & 0xFFFF != 0) } else { (p(1) & 0xFFFF, p(1) >> 16, false) };
        if vtx_loc != 0 {
            return Err("indirect draws with a base vertex slot");
        }
        if id_on {
            return Err("indirect draws with a draw index slot");
        }
        let es = ((regs.get(Space::Sh, 0xC8) as u64) | ((regs.get(Space::Sh, 0xC9) as u64 & 0xFF) << 32)) << 8;
        let inst_loc = if inst_loc != 0 { inst_loc } else { crate::hle::libs::agc::instance_offset_slot(es).map_or(0, |s| 0x8C + s) };
        let base_instance = (inst_loc >= 0x8C).then(|| (inst_loc - 0x8C) as u16);
        let rec = if indexed { 20u32 } else { 16 };
        let (max, stride, count_at) = if multi {
            let stride = if p(7) != 0 { p(7) } else { rec };
            let count_at = (p(3) & (1 << 30) != 0).then(|| p(5) as u64 | (p(6) as u64) << 32);
            (p(4).min(1 << 16), stride, count_at)
        } else {
            (1, rec, None)
        };
        if max == 0 {
            return Err("no indirect records");
        }
        if stride < rec || stride % 4 != 0 {
            return Err("indirect strides");
        }
        let args_at = ds.bases[1] + p(0) as u64;
        let mut reads = vec![(args_at, max as u64 * stride as u64)];
        if let Some(c) = count_at {
            reads.push((c, 4));
        }
        let (index, indices) = if indexed {
            let (ty, bytes) = match ds.index_type & 3 {
                0 => (vk::IndexType::UINT16, 2u64),
                1 => (vk::IndexType::UINT32, 4),
                _ => return Err("8-bit indices"),
            };
            if ds.index_base == 0 {
                return Err("no indices");
            }
            // (The index buffer's bytes, INDEX_BUFFER_SIZE: past them the title's GPU reads index
            // 0, the sized bind's reads too, `native::exec::gfx::bind_index`; 0 where never set.)
            (Some((ds.index_base, ty, ds.index_size as u64 * bytes)), Some((ds.index_base, (ds.index_size as u64 * bytes).max(bytes))))
        } else {
            (None, None)
        };
        let args = DrawArgs::Indirect { args: args_at, max, stride, count: count_at, index };
        return Ok(Plan { st, args, indices, reads, base_instance });
    }
    let (args, indices) = if kind == op::DRAW_INDEX_AUTO {
        (DrawArgs::Direct { count, instances, first_vertex: base_vertex as u32, first_instance: 0 }, None)
    } else {
        let (ty, bytes) = match ds.index_type & 3 {
            0 => (vk::IndexType::UINT16, 2u64),
            1 => (vk::IndexType::UINT32, 4),
            _ => return Err("8-bit indices"),
        };
        let index = if kind == op::DRAW_INDEX_OFFSET_2 { ds.index_base + offset as u64 * bytes } else { ds.index_base };
        if index == 0 || count == 0 {
            return Err("no indices");
        }
        // (The index buffer's bytes from `index` on, INDEX_BUFFER_SIZE's from the base: 0 where
        // never set, and at least the draw's own.)
        let index_bytes = if ds.index_size == 0 { 0 } else { (ds.index_size as u64 * bytes).saturating_sub(index - ds.index_base) };
        (DrawArgs::Indexed { count, instances, index, ty, base_vertex, first_instance: 0, index_bytes }, Some((index, count as u64 * bytes)))
    };
    Ok(Plan { st, args, indices, reads: Vec::new(), base_instance: None })
}
