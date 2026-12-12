//! The rectangle-list geometry stage's second form (`covvgt3a`): the stage of `rdna::translate::gs::rect_list_gs` and `bary_gs` that also passes the
//! vertex stage's `Layer` and `ViewportIndex`, and that is one stage when the pixel stage reads per vertex values on a device without fragment
//! barycentrics (the rectangle's fourth corner and the barycentrics made by the same stage). It lives here, not in `rdna/src`, so the translator's source
//! hash (`rdna/build.rs`, the key of every stored translation) does not change: the geometry stage is made at the first use of a rect form, never stored.

use rdna::translate::BATCH_VARYING;
use rdna::translate::gs::BaryIo;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Decoration, ExecutionMode, ExecutionModel, StorageClass};

/// What a geometry stage that completes rectangles passes on besides the position, the parameters and the clip distances: the vertex stage's `Layer`
/// and `ViewportIndex`. A geometry stage cannot read a vertex stage's `Layer` or `ViewportIndex` built-in (Vulkan, Built-In Variables: VUID-Layer-04274
/// and the viewport index's: in the vertex, tessellation evaluation and geometry stages they are `Output` variables, `Input` in the fragment stage only),
/// so the values travel to the geometry stage another way, and the geometry stage writes the built-in of the primitive it emits from them:
/// * by a flat varying at a free location ([`builtins_to_varyings`]: the vertex module writes each built-in as a flat varying at the location named in
///   `layer` and `viewport`), the way while a location of the 32 is free;
/// * else, with all 32 locations taken by parameters, packed into the vertex stage's `PointSize` ([`builtins_to_point_size`]; `packed` says which values):
///   a geometry stage reads the vertex stage's `PointSize` as an input (Vulkan, Built-In Variables, PointSize: an output of the vertex stage and an input
///   of the geometry stage, with the feature `shaderTessellationAndGeometryPointSize`). One 32-bit float holds `layer | viewport << 11` as an exact
///   integer (PA_CL_VS_OUT_CNTL: the layer is 11 bits of the misc vector's z, the viewport index 4 bits, so the value is below 2^15, and a 32-bit float
///   holds every integer below 2^24 exactly). The rectangle's rasterization never uses the vertex stage's point size (the geometry stage emits triangle strips).
/// `last`: the value comes from the last vertex of the three (PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST: Vulkan, Primitive Order, "the provoking vertex ...
/// the first or the last vertex of the primitive"), else from the first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RectPass {
    pub layer: Option<u32>,
    pub viewport: Option<u32>,
    pub last: bool,
    /// The values (layer, viewport index) carried by the vertex stage's `PointSize` instead of a varying location.
    pub packed: [bool; 2],
}

/// The bit of the packed value the viewport index starts at (the layer is 11 bits: PA_CL_VS_OUT_CNTL.USE_VTX_RENDER_TARGET_INDX, `posexport`).
pub const PACKED_VIEWPORT_SHIFT: u32 = 11;
/// The bits of the layer and of the viewport index in the packed value (PA_CL_VS_OUT_CNTL: 11 and 4 bits).
pub const PACKED_LAYER_MASK: u32 = 0x7FF;
pub const PACKED_VIEWPORT_MASK: u32 = 0xF;

impl RectPass {
    /// The locations the vertex stage's `Layer` and `ViewportIndex` varyings take: the lowest locations its parameters (`param_mask`) do not use. `None`
    /// when 32 locations are not enough for them.
    pub fn at_free_locations(param_mask: u32, layer: bool, viewport: bool, last: bool) -> Option<RectPass> {
        let mut used = param_mask;
        let mut take = |wanted: bool| -> Option<Option<u32>> {
            if !wanted {
                return Some(None);
            }
            let free = (!used).trailing_zeros();
            if free >= 32 {
                return None;
            }
            used |= 1 << free;
            Some(Some(free))
        };
        Some(RectPass { layer: take(layer)?, viewport: take(viewport)?, last, packed: [false; 2] })
    }

    /// The way the values travel: free locations while they are enough, else the vertex stage's `PointSize` where the device offers it
    /// (`point_size`: `shaderTessellationAndGeometryPointSize`, the device's own report). `None` only when neither fits (the draw stops by name).
    pub fn choose(param_mask: u32, layer: bool, viewport: bool, last: bool, point_size: bool) -> Option<RectPass> {
        match RectPass::at_free_locations(param_mask, layer, viewport, last) {
            Some(p) => Some(p),
            None if point_size => Some(RectPass { layer: None, viewport: None, last, packed: [layer, viewport] }),
            None => None,
        }
    }

    /// Whether anything is passed.
    pub fn any(&self) -> bool {
        self.layer.is_some() || self.viewport.is_some() || self.packed[0] || self.packed[1]
    }

    /// Whether the values are packed into the `PointSize` (the geometry stage then declares it as an input).
    pub fn is_packed(&self) -> bool {
        self.packed[0] || self.packed[1]
    }
}

/// The vertex module with its `Layer` and `ViewportIndex` outputs turned into flat user varyings at the locations of `pass` (the same variables, the same
/// stores: only the decoration changes). The capability the built-ins needed stays declared (a capability nothing uses is valid and the device offers it:
/// the stage could not have been made without it). Returns the module and the pass of what it really wrote (a location of `pass` whose built-in the
/// module does not write is left out: that value is the default 0 on the stage's own pipeline too). `Err` when the module does not parse.
pub fn builtins_to_varyings(words: &[u32], pass: &RectPass) -> Result<(Vec<u32>, RectPass), &'static str> {
    use rspirv::dr::Instruction;
    let mut m = rspirv::dr::load_words(words).map_err(|_| "spirv_unparsable")?;
    let mut found = RectPass { layer: None, viewport: None, last: pass.last, packed: [false; 2] };
    let mut flat = Vec::new();
    for inst in &mut m.annotations {
        if inst.class.opcode != spirv::Op::Decorate {
            continue;
        }
        let (target, which) = match inst.operands.as_slice() {
            [Operand::IdRef(target), Operand::Decoration(Decoration::BuiltIn), Operand::BuiltIn(which)] => (*target, *which),
            _ => continue,
        };
        let loc = match which {
            BuiltIn::Layer => pass.layer,
            BuiltIn::ViewportIndex => pass.viewport,
            _ => None,
        };
        let Some(loc) = loc else { continue };
        match which {
            BuiltIn::Layer => found.layer = Some(loc),
            _ => found.viewport = Some(loc),
        }
        inst.operands = vec![Operand::IdRef(target), Operand::Decoration(Decoration::Location), Operand::LiteralBit32(loc)];
        flat.push(Instruction::new(spirv::Op::Decorate, None, None, vec![Operand::IdRef(target), Operand::Decoration(Decoration::Flat)]));
    }
    m.annotations.extend(flat);
    Ok((m.assemble(), found))
}

/// The vertex module with its `PointSize` carrying the packed layer and viewport index (`pass.packed`, [`RectPass`]): before every return of the entry
/// function the module's `Layer` and `ViewportIndex` values (the outputs it wrote, read back: an output variable may be read by the invocation that wrote
/// it) become `PointSize = float(layer | viewport << 11)`, a store that comes after every store the module made to its own `PointSize` (the geometry stage
/// that follows drops that one: it emits triangle strips). The `Layer` and `ViewportIndex` outputs stay as they are (the stage after the vertex stage does
/// not read them). A `PointSize` output is made where the module has none. Returns the module and the pass of what it really carries (a built-in the module
/// does not write is left out: that value is the default 0 on the stage's own pipeline too). `Err` when the module does not parse or has no entry
/// function to rewrite. Cost: a few instructions per vertex.
pub fn builtins_to_point_size(words: &[u32], pass: &RectPass) -> Result<(Vec<u32>, RectPass), &'static str> {
    use rspirv::dr::Instruction;
    let mut m = rspirv::dr::load_words(words).map_err(|_| "spirv_unparsable")?;
    let mut found = RectPass { layer: None, viewport: None, last: pass.last, packed: [false; 2] };
    // The variables that carry the built-ins, and the module's own `PointSize`.
    let (mut layer_var, mut viewport_var, mut size_var) = (None, None, None);
    for inst in &m.annotations {
        if inst.class.opcode != spirv::Op::Decorate {
            continue;
        }
        if let [Operand::IdRef(target), Operand::Decoration(Decoration::BuiltIn), Operand::BuiltIn(which)] = inst.operands.as_slice() {
            match which {
                BuiltIn::Layer if pass.packed[0] => layer_var = Some(*target),
                BuiltIn::ViewportIndex if pass.packed[1] => viewport_var = Some(*target),
                BuiltIn::PointSize => size_var = Some(*target),
                _ => {}
            }
        }
    }
    found.packed = [layer_var.is_some(), viewport_var.is_some()];
    if !found.any() {
        return Ok((words.to_vec(), found));
    }
    let entry = m.entry_points.iter().position(|e| e.operands.get(0) == Some(&Operand::ExecutionModel(ExecutionModel::Vertex))).ok_or("no_vertex_entry")?;
    let Some(Operand::IdRef(function)) = m.entry_points[entry].operands.get(1).cloned() else { return Err("no_vertex_entry") };
    let mut bound = m.header.as_ref().map_or(1, |h| h.bound);
    let take = |bound: &mut u32| {
        *bound += 1;
        *bound - 1
    };
    // The types and constants the stores need: the module's own where it has them (a non-aggregate type is declared once).
    let find_type = |m: &rspirv::dr::Module, op: spirv::Op, operands: &[Operand]| {
        m.types_global_values.iter().find(|i| i.class.opcode == op && i.operands.as_slice() == operands).and_then(|i| i.result_id)
    };
    let mut new_types: Vec<Instruction> = Vec::new();
    let u32t = match find_type(&m, spirv::Op::TypeInt, &[Operand::LiteralBit32(32), Operand::LiteralBit32(0)]) {
        Some(t) => t,
        None => {
            let t = take(&mut bound);
            new_types.push(Instruction::new(spirv::Op::TypeInt, None, Some(t), vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)]));
            t
        }
    };
    let f32t = match find_type(&m, spirv::Op::TypeFloat, &[Operand::LiteralBit32(32)]) {
        Some(t) => t,
        None => {
            let t = take(&mut bound);
            new_types.push(Instruction::new(spirv::Op::TypeFloat, None, Some(t), vec![Operand::LiteralBit32(32)]));
            t
        }
    };
    let shift = take(&mut bound);
    new_types.push(Instruction::new(spirv::Op::Constant, Some(u32t), Some(shift), vec![Operand::LiteralBit32(PACKED_VIEWPORT_SHIFT)]));
    let zero = take(&mut bound);
    new_types.push(Instruction::new(spirv::Op::Constant, Some(u32t), Some(zero), vec![Operand::LiteralBit32(0)]));
    let mut added_var = None;
    let size = match size_var {
        Some(v) => v,
        None => {
            let ptr = match find_type(&m, spirv::Op::TypePointer, &[Operand::StorageClass(StorageClass::Output), Operand::IdRef(f32t)]) {
                Some(t) => t,
                None => {
                    let t = take(&mut bound);
                    new_types.push(Instruction::new(spirv::Op::TypePointer, None, Some(t), vec![Operand::StorageClass(StorageClass::Output), Operand::IdRef(f32t)]));
                    t
                }
            };
            let v = take(&mut bound);
            new_types.push(Instruction::new(spirv::Op::Variable, Some(ptr), Some(v), vec![Operand::StorageClass(StorageClass::Output)]));
            m.annotations.push(Instruction::new(spirv::Op::Decorate, None, None, vec![Operand::IdRef(v), Operand::Decoration(Decoration::BuiltIn), Operand::BuiltIn(BuiltIn::PointSize)]));
            added_var = Some(v);
            v
        }
    };
    m.types_global_values.extend(new_types);
    if let Some(v) = added_var {
        m.entry_points[entry].operands.push(Operand::IdRef(v));
    }
    let function = m.functions.iter_mut().find(|f| f.def.as_ref().and_then(|d| d.result_id) == Some(function)).ok_or("no_vertex_entry")?;
    let mut returns = 0;
    for block in &mut function.blocks {
        let Some(at) = block.instructions.iter().position(|i| i.class.opcode == spirv::Op::Return) else { continue };
        let mut code: Vec<Instruction> = Vec::new();
        let mut ids = [zero, zero];
        for (k, var) in [layer_var, viewport_var].into_iter().enumerate() {
            if let Some(var) = var {
                let id = take(&mut bound);
                code.push(Instruction::new(spirv::Op::Load, Some(u32t), Some(id), vec![Operand::IdRef(var)]));
                ids[k] = id;
            }
        }
        let [l, v] = ids;
        let moved = take(&mut bound);
        code.push(Instruction::new(spirv::Op::ShiftLeftLogical, Some(u32t), Some(moved), vec![Operand::IdRef(v), Operand::IdRef(shift)]));
        let both = take(&mut bound);
        code.push(Instruction::new(spirv::Op::BitwiseOr, Some(u32t), Some(both), vec![Operand::IdRef(l), Operand::IdRef(moved)]));
        let as_float = take(&mut bound);
        code.push(Instruction::new(spirv::Op::ConvertUToF, Some(f32t), Some(as_float), vec![Operand::IdRef(both)]));
        code.push(Instruction::new(spirv::Op::Store, None, None, vec![Operand::IdRef(size), Operand::IdRef(as_float)]));
        block.instructions.splice(at..at, code);
        returns += 1;
    }
    if returns == 0 {
        return Err("no_vertex_return");
    }
    if let Some(h) = m.header.as_mut() {
        h.bound = bound;
    }
    Ok((m.assemble(), found))
}

/// [`rect_list_gs`] that also passes the vertex stage's layer and viewport index (`pass`).
pub fn rect_list_gs_with(param_mask: u32, out_mask: u32, clip: bool, pass: &RectPass) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Geometry);
    b.capability(spirv::Capability::Shader);
    if pass.viewport.is_some() || pass.packed[1] {
        // BuiltIn ViewportIndex needs MultiViewport (SPIR-V, BuiltIn table); the device's `multiViewport` was checked when the vertex stage was made.
        b.capability(spirv::Capability::MultiViewport);
    }
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let f32t = b.type_float(32, None);
    let u32t = b.type_int(32, 0);
    let v4 = b.type_vector(f32t, 4);
    let three = b.constant_bit32(u32t, 3);
    let (per_vertex_in, clip_arr, per_vertex) = per_vertex_block(&mut b, f32t, v4, u32t, clip, pass.is_packed());
    let arr_pv = b.type_array(per_vertex_in, three);
    let p_in_pv = b.type_pointer(None, StorageClass::Input, arr_pv);
    let gl_in = global(&mut b, p_in_pv, StorageClass::Input);
    // The output block has the same (deduplicated) type as gl_in's elements, unless the input block also has the vertex stage's `PointSize`.
    let p_out_block = b.type_pointer(None, StorageClass::Output, per_vertex);
    let gl_out = global(&mut b, p_out_block, StorageClass::Output);
    let p_out_v4 = b.type_pointer(None, StorageClass::Output, v4);
    let arr_v4 = b.type_array(v4, three);
    let p_in_arr = b.type_pointer(None, StorageClass::Input, arr_v4);
    let p_in_v4 = b.type_pointer(None, StorageClass::Input, v4);
    let ids = id_io(&mut b, u32t, three, pass);
    let packed = packed_io(&mut b, u32t, pass, 1 + u32::from(clip));
    let mut ins = Vec::new();
    let mut outs = Vec::new();
    let mut zeros = Vec::new();
    for i in 0..32 {
        if param_mask & (1 << i) == 0 {
            if out_mask & (1 << i) != 0 {
                let ov = global(&mut b, p_out_v4, StorageClass::Output);
                b.decorate(ov, Decoration::Location, [Operand::LiteralBit32(i)]);
                zeros.push(ov);
            }
            continue;
        }
        let iv = global(&mut b, p_in_arr, StorageClass::Input);
        b.decorate(iv, Decoration::Location, [Operand::LiteralBit32(i)]);
        let ov = global(&mut b, p_out_v4, StorageClass::Output);
        b.decorate(ov, Decoration::Location, [Operand::LiteralBit32(i)]);
        ins.push(iv);
        outs.push(ov);
    }
    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let k0 = b.constant_bit32(u32t, 0);
    let idx = [b.constant_bit32(u32t, 0), b.constant_bit32(u32t, 1), b.constant_bit32(u32t, 2)];
    let pos: Vec<u32> = (0..3)
        .map(|v| {
            let p = b.access_chain(p_in_v4, None, gl_in, [idx[v], k0]).unwrap();
            b.load(v4, None, p, None, []).unwrap()
        })
        .collect();
    let id_vals = load_ids(&mut b, &ids, u32t, idx, pass.last);
    let packed_vals = load_packed(&mut b, &packed, gl_in, f32t, u32t, idx, pass.last);
    let mut params: Vec<Vec<u32>> = Vec::new();
    for iv in &ins {
        let mut vs = Vec::new();
        for i in idx {
            let p = b.access_chain(p_in_v4, None, *iv, [i]).unwrap();
            vs.push(b.load(v4, None, p, None, []).unwrap());
        }
        params.push(vs);
    }
    let fourth = |b: &mut Builder, v: &[u32]| {
        let s = b.f_add(v4, None, v[1], v[2]).unwrap();
        b.f_sub(v4, None, s, v[0]).unwrap()
    };
    let pos3 = fourth(&mut b, &pos);
    // The clip distances of each vertex, and the fourth corner's (the same combination, per element).
    let clips: Option<(Vec<u32>, u32)> = clip_arr.map(|arr| {
        let p_in_arr_f = b.type_pointer(None, StorageClass::Input, arr);
        let k1 = b.constant_bit32(u32t, 1);
        let vs: Vec<u32> = (0..3)
            .map(|v| {
                let p = b.access_chain(p_in_arr_f, None, gl_in, [idx[v], k1]).unwrap();
                b.load(arr, None, p, None, []).unwrap()
            })
            .collect();
        let f32_of = |b: &mut Builder, v: u32, e: u32| b.composite_extract(f32t, None, v, [e]).unwrap();
        let parts: Vec<u32> = (0..2)
            .map(|e| {
                let (a, c, d) = (f32_of(&mut b, vs[0], e), f32_of(&mut b, vs[1], e), f32_of(&mut b, vs[2], e));
                let s = b.f_add(f32t, None, c, d).unwrap();
                b.f_sub(f32t, None, s, a).unwrap()
            })
            .collect();
        let fourth = b.composite_construct(arr, None, parts).unwrap();
        (vs, fourth)
    });
    let f0 = b.constant_bit32(f32t, 0);
    let zero4 = b.constant_composite(v4, [f0, f0, f0, f0]);
    let p3: Vec<u32> = params.iter().map(|vs| fourth(&mut b, vs)).collect();
    let out_pos = b.access_chain(p_out_v4, None, gl_out, [k0]).unwrap();
    let out_clip = clip_arr.map(|arr| {
        let k1 = b.constant_bit32(u32t, 1);
        let p = b.type_pointer(None, StorageClass::Output, arr);
        b.access_chain(p, None, gl_out, [k1]).unwrap()
    });
    for v in 0..4 {
        let pv = if v < 3 { pos[v] } else { pos3 };
        b.store(out_pos, pv, None, []).unwrap();
        if let (Some(out), Some((vs, fourth))) = (out_clip, &clips) {
            b.store(out, if v < 3 { vs[v] } else { *fourth }, None, []).unwrap();
        }
        for (k, o) in outs.iter().enumerate() {
            let val = if v < 3 { params[k][v] } else { p3[k] };
            b.store(*o, val, None, []).unwrap();
        }
        for o in &zeros {
            b.store(*o, zero4, None, []).unwrap();
        }
        store_ids(&mut b, &ids, &id_vals);
        store_packed(&mut b, &packed, &packed_vals);
        b.emit_vertex().unwrap();
    }
    b.end_primitive().unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    let mut iface = vec![gl_in, gl_out];
    iface.extend(packed.iter().flat_map(|p| p.outs.iter().map(|(o, _, _)| *o)));
    iface.extend(&ins);
    iface.extend(&outs);
    iface.extend(&zeros);
    iface.extend(ids.iter().flat_map(|(i, o)| [*i, *o]));
    b.entry_point(ExecutionModel::Geometry, func, "main", iface);
    b.execution_mode(func, ExecutionMode::Triangles, []);
    b.execution_mode(func, ExecutionMode::OutputTriangleStrip, []);
    b.execution_mode(func, ExecutionMode::OutputVertices, [4]);
    b.execution_mode(func, ExecutionMode::Invocations, [1]);
    b.module().assemble()
}

/// [`bary_gs`] of a rectangle list (`rect`: what the rectangle geometry stage passes, see [`RectPass`]): the primitive is the strip of the rectangle's four
/// corners v0, v1, v2 and v3 = v1 + v2 - v0 (as `rect_list_gs` makes it), and a pixel stage that reads per vertex values reads the same three of them
/// (v0, v1, v2) at every corner, as the hardware's parameter plane of a rectangle is the plane of its first three. The barycentrics of the corners are the
/// plane's own coordinates: (1, 0, 0), (0, 1, 0), (0, 0, 1) and (-1, 1, 1) for the fourth (the same combination as the position, so the interpolated pair
/// is linear in the rectangle). Nothing else of the pass changes.
pub fn bary_gs_with(param_mask: u32, ps_in_mask: u32, io: &BaryIo, batch: bool, clip: bool, rect: Option<&RectPass>) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Geometry);
    b.capability(spirv::Capability::Shader);
    let none = RectPass::default();
    let rpass = rect.unwrap_or(&none);
    if rpass.viewport.is_some() || rpass.packed[1] {
        b.capability(spirv::Capability::MultiViewport);
    }
    let nv: usize = if rect.is_some() { 4 } else { 3 };
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let f32t = b.type_float(32, None);
    let u32t = b.type_int(32, 0);
    let v4 = b.type_vector(f32t, 4);
    let three = b.constant_bit32(u32t, 3);
    let (per_vertex_in, clip_arr, per_vertex) = per_vertex_block(&mut b, f32t, v4, u32t, clip, rpass.is_packed());
    let arr_pv = b.type_array(per_vertex_in, three);
    let p_in_pv = b.type_pointer(None, StorageClass::Input, arr_pv);
    let gl_in = global(&mut b, p_in_pv, StorageClass::Input);
    let p_out_block = b.type_pointer(None, StorageClass::Output, per_vertex);
    let gl_out = global(&mut b, p_out_block, StorageClass::Output);
    let p_out_v4 = b.type_pointer(None, StorageClass::Output, v4);
    let arr_v4 = b.type_array(v4, three);
    let p_in_arr = b.type_pointer(None, StorageClass::Input, arr_v4);
    let p_in_v4 = b.type_pointer(None, StorageClass::Input, v4);
    let ids = id_io(&mut b, u32t, three, rpass);
    let packed = packed_io(&mut b, u32t, rpass, 1 + u32::from(clip));
    let mut iface = vec![gl_in, gl_out];
    iface.extend(ids.iter().flat_map(|(i, o)| [*i, *o]));
    iface.extend(packed.iter().flat_map(|p| p.outs.iter().map(|(o, _, _)| *o)));
    let location = |b: &mut Builder, v: u32, l: u32| b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
    // The vertex stage's parameters this reads (per location; a batched
    // draw's varying apart).
    let added = io.added();
    let bases: u32 = io.per_vertex.iter().fold(0, |m, (l, _)| m | 1u32.checked_shl(*l).unwrap_or(0));
    let b31 = if batch { 1u32 << BATCH_VARYING } else { 0 };
    let wanted = (ps_in_mask & !added & !b31) | bases;
    let mut ins: Vec<(u32, u32)> = Vec::new();
    for l in 0..32 {
        if wanted & param_mask & (1 << l) != 0 {
            let iv = global(&mut b, p_in_arr, StorageClass::Input);
            location(&mut b, iv, l);
            iface.push(iv);
            ins.push((l, iv));
        }
    }
    // Outputs: (variable, location, source: Some((input, vertex)) for a
    // fixed vertex's value, None for the emitted vertex's own).
    let mut pass: Vec<(u32, Option<u32>)> = Vec::new();
    for l in 0..32u32 {
        if ps_in_mask & !added & !bases & !b31 & (1 << l) == 0 {
            continue;
        }
        let ov = global(&mut b, p_out_v4, StorageClass::Output);
        location(&mut b, ov, l);
        iface.push(ov);
        pass.push((ov, ins.iter().find(|(x, _)| *x == l).map(|(_, v)| *v)));
    }
    let mut flat: Vec<(u32, Option<u32>, u32)> = Vec::new();
    for (l, more) in &io.per_vertex {
        let src = ins.iter().find(|(x, _)| x == l).map(|(_, v)| *v);
        for (k, at) in [*l, more[0], more[1]].into_iter().enumerate() {
            let ov = global(&mut b, p_out_v4, StorageClass::Output);
            location(&mut b, ov, at);
            b.decorate(ov, Decoration::Flat, []);
            iface.push(ov);
            flat.push((ov, src, k as u32));
        }
    }
    let bary_p = global(&mut b, p_out_v4, StorageClass::Output);
    location(&mut b, bary_p, io.bary[0]);
    let bary_l = global(&mut b, p_out_v4, StorageClass::Output);
    location(&mut b, bary_l, io.bary[1]);
    b.decorate(bary_l, Decoration::NoPerspective, []);
    iface.push(bary_p);
    iface.push(bary_l);
    let batch_io = if batch {
        let arr_u = b.type_array(u32t, three);
        let p_in_arr_u = b.type_pointer(None, StorageClass::Input, arr_u);
        let iv = global(&mut b, p_in_arr_u, StorageClass::Input);
        location(&mut b, iv, BATCH_VARYING);
        let p_out_u = b.type_pointer(None, StorageClass::Output, u32t);
        let ov = global(&mut b, p_out_u, StorageClass::Output);
        location(&mut b, ov, BATCH_VARYING);
        b.decorate(ov, Decoration::Flat, []);
        iface.push(iv);
        iface.push(ov);
        Some((iv, ov))
    } else {
        None
    };
    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let k0 = b.constant_bit32(u32t, 0);
    let idx = [b.constant_bit32(u32t, 0), b.constant_bit32(u32t, 1), b.constant_bit32(u32t, 2)];
    let f0 = b.constant_bit32(f32t, 0);
    let f1 = b.constant_bit32(f32t, 1.0f32.to_bits());
    let zero4 = b.constant_composite(v4, [f0, f0, f0, f0]);
    let fm1 = b.constant_bit32(f32t, (-1.0f32).to_bits());
    let mut corners = vec![b.constant_composite(v4, [f1, f0, f0, f0]), b.constant_composite(v4, [f0, f1, f0, f0]), b.constant_composite(v4, [f0, f0, f1, f0])];
    if nv == 4 {
        corners.push(b.constant_composite(v4, [fm1, f1, f1, f0]));
    }
    let p_in_u = b.type_pointer(None, StorageClass::Input, u32t);
    // Every input loaded once per vertex.
    let pos: Vec<u32> = (0..3)
        .map(|v| {
            let p = b.access_chain(p_in_v4, None, gl_in, [idx[v], k0]).unwrap();
            b.load(v4, None, p, None, []).unwrap()
        })
        .collect();
    let id_vals = load_ids(&mut b, &ids, u32t, idx, rpass.last);
    let packed_vals = load_packed(&mut b, &packed, gl_in, f32t, u32t, idx, rpass.last);
    // The rectangle's fourth corner: v1 + v2 - v0 of each value (the position, the parameters, the clip distances).
    let corner4 = |b: &mut Builder, v: &[u32]| {
        let s = b.f_add(v4, None, v[1], v[2]).unwrap();
        b.f_sub(v4, None, s, v[0]).unwrap()
    };
    let pos4 = (nv == 4).then(|| corner4(&mut b, &pos));
    let mut vals: std::collections::HashMap<u32, [u32; 3]> = std::collections::HashMap::new();
    let mut vals4: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for (_, iv) in &ins {
        let mut vs = [0u32; 3];
        for (v, i) in idx.iter().enumerate() {
            let p = b.access_chain(p_in_v4, None, *iv, [*i]).unwrap();
            vs[v] = b.load(v4, None, p, None, []).unwrap();
        }
        if nv == 4 {
            vals4.insert(*iv, corner4(&mut b, &vs));
        }
        vals.insert(*iv, vs);
    }
    let batch_vals: Option<[u32; 3]> = batch_io.map(|(iv, _)| {
        let mut vs = [0u32; 3];
        for (v, i) in idx.iter().enumerate() {
            let p = b.access_chain(p_in_u, None, iv, [*i]).unwrap();
            vs[v] = b.load(u32t, None, p, None, []).unwrap();
        }
        vs
    });
    let out_pos = b.access_chain(p_out_v4, None, gl_out, [k0]).unwrap();
    let clip_io = clip_arr.map(|arr| {
        let k1 = b.constant_bit32(u32t, 1);
        let p_in = b.type_pointer(None, StorageClass::Input, arr);
        let p_out = b.type_pointer(None, StorageClass::Output, arr);
        let loaded: Vec<u32> = (0..3)
            .map(|v| {
                let p = b.access_chain(p_in, None, gl_in, [idx[v], k1]).unwrap();
                b.load(arr, None, p, None, []).unwrap()
            })
            .collect();
        (b.access_chain(p_out, None, gl_out, [k1]).unwrap(), loaded)
    });
    // The fourth corner's clip distances: each element v1 + v2 - v0 (a clip distance is linear in the position).
    let clip4 = match (&clip_io, clip_arr) {
        (Some((_, loaded)), Some(arr)) if nv == 4 => {
            let parts: Vec<u32> = (0..2)
                .map(|e| {
                    let x: Vec<u32> = loaded.iter().map(|l| b.composite_extract(f32t, None, *l, [e]).unwrap()).collect();
                    let s = b.f_add(f32t, None, x[1], x[2]).unwrap();
                    b.f_sub(f32t, None, s, x[0]).unwrap()
                })
                .collect();
            Some(b.composite_construct(arr, None, parts).unwrap())
        }
        _ => None,
    };
    for v in 0..nv {
        b.store(out_pos, if v < 3 { pos[v] } else { pos4.expect("the fourth corner") }, None, []).unwrap();
        if let Some((out, loaded)) = &clip_io {
            b.store(*out, if v < 3 { loaded[v] } else { clip4.expect("the fourth corner's clip distances") }, None, []).unwrap();
        }
        for (ov, src) in &pass {
            let val = src.map_or(zero4, |iv| if v < 3 { vals[&iv][v] } else { vals4[&iv] });
            b.store(*ov, val, None, []).unwrap();
        }
        for (ov, src, k) in &flat {
            let val = src.map_or(zero4, |iv| vals[&iv][*k as usize]);
            b.store(*ov, val, None, []).unwrap();
        }
        b.store(bary_p, corners[v], None, []).unwrap();
        b.store(bary_l, corners[v], None, []).unwrap();
        if let (Some((_, ov)), Some(bv)) = (batch_io, batch_vals) {
            b.store(ov, bv[v.min(2)], None, []).unwrap();
        }
        store_ids(&mut b, &ids, &id_vals);
        store_packed(&mut b, &packed, &packed_vals);
        b.emit_vertex().unwrap();
    }
    b.end_primitive().unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Geometry, func, "main", iface);
    b.execution_mode(func, ExecutionMode::Triangles, []);
    b.execution_mode(func, ExecutionMode::OutputTriangleStrip, []);
    b.execution_mode(func, ExecutionMode::OutputVertices, [nv as u32]);
    b.execution_mode(func, ExecutionMode::Invocations, [1]);
    b.module().assemble()
}

/// The variables that carry the layer and the viewport index through a geometry stage: for each one `pass` names, the flat varying the vertex stage
/// writes (an input array of the three vertices' values) and the geometry stage's `Layer` or `ViewportIndex` output.
fn id_io(b: &mut Builder, u32t: u32, three: u32, pass: &RectPass) -> Vec<(u32, u32)> {
    if !pass.any() {
        return Vec::new();
    }
    let arr = b.type_array(u32t, three);
    let p_in_arr = b.type_pointer(None, StorageClass::Input, arr);
    let p_out = b.type_pointer(None, StorageClass::Output, u32t);
    let mut out = Vec::new();
    for (loc, builtin) in [(pass.layer, BuiltIn::Layer), (pass.viewport, BuiltIn::ViewportIndex)] {
        let Some(loc) = loc else { continue };
        let iv = global(b, p_in_arr, StorageClass::Input);
        b.decorate(iv, Decoration::Location, [Operand::LiteralBit32(loc)]);
        b.decorate(iv, Decoration::Flat, []);
        let ov = global(b, p_out, StorageClass::Output);
        b.decorate(ov, Decoration::BuiltIn, [Operand::BuiltIn(builtin)]);
        out.push((iv, ov));
    }
    out
}

/// The values of the layer and viewport index the primitive takes (`last`: from its last vertex, else its first).
fn load_ids(b: &mut Builder, ids: &[(u32, u32)], u32t: u32, idx: [u32; 3], last: bool) -> Vec<u32> {
    if ids.is_empty() {
        return Vec::new();
    }
    let p_in_u = b.type_pointer(None, StorageClass::Input, u32t);
    ids.iter()
        .map(|(iv, _)| {
            let p = b.access_chain(p_in_u, None, *iv, [idx[if last { 2 } else { 0 }]]).unwrap();
            b.load(u32t, None, p, None, []).unwrap()
        })
        .collect()
}

/// Writes the loaded layer and viewport index to the geometry stage's outputs, before an emitted vertex.
fn store_ids(b: &mut Builder, ids: &[(u32, u32)], vals: &[u32]) {
    for ((_, ov), val) in ids.iter().zip(vals) {
        b.store(*ov, *val, None, []).unwrap();
    }
}

/// The per-vertex blocks both geometry shaders read and write: `gl_Position`, and with `clip` also `gl_ClipDistance[2]` (the block's second member, the
/// array type returned). Vulkan: the `ClipDistance` built-in is a float array in the block. With `point_size` the input block (the first type returned)
/// has `PointSize` as its last member (the carrier of the layer and viewport index, [`RectPass`]), so the output block (the third) is a different type.
fn per_vertex_block(b: &mut Builder, f32t: u32, v4: u32, u32t: u32, clip: bool, point_size: bool) -> (u32, Option<u32>, u32) {
    let (mut members, arr) = if clip {
        b.capability(spirv::Capability::ClipDistance);
        let two = b.constant_bit32(u32t, 2);
        let arr = b.type_array(f32t, two);
        (vec![v4, arr], Some(arr))
    } else {
        (vec![v4], None)
    };
    let decorate = |b: &mut Builder, per_vertex: u32, n: usize| {
        b.decorate(per_vertex, Decoration::Block, []);
        b.member_decorate(per_vertex, 0, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        b.member_decorate(per_vertex, 0, Decoration::Invariant, []);
        if clip {
            b.member_decorate(per_vertex, 1, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::ClipDistance)]);
        }
        if n > 1 + usize::from(clip) {
            b.member_decorate(per_vertex, n as u32 - 1, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::PointSize)]);
        }
    };
    let out_block = b.type_struct(members.clone());
    decorate(b, out_block, members.len());
    if !point_size {
        return (out_block, arr, out_block);
    }
    b.capability(spirv::Capability::GeometryPointSize);
    members.push(f32t);
    let in_block = b.type_struct(members.clone());
    decorate(b, in_block, members.len());
    (in_block, arr, out_block)
}

/// The geometry stage's way to the vertex stage's `PointSize`: the member of the input block, and for each packed value its output built-in and the
/// bits it is in the packed integer.
struct PackedIo {
    member: u32,
    outs: Vec<(u32, u32, u32)>,
}

fn packed_io(b: &mut Builder, u32t: u32, pass: &RectPass, member: u32) -> Option<PackedIo> {
    if !pass.is_packed() {
        return None;
    }
    let p_out = b.type_pointer(None, StorageClass::Output, u32t);
    let mut outs = Vec::new();
    for (wanted, builtin, shift, mask) in [
        (pass.packed[0], BuiltIn::Layer, 0, PACKED_LAYER_MASK),
        (pass.packed[1], BuiltIn::ViewportIndex, PACKED_VIEWPORT_SHIFT, PACKED_VIEWPORT_MASK),
    ] {
        if !wanted {
            continue;
        }
        let ov = global(b, p_out, StorageClass::Output);
        b.decorate(ov, Decoration::BuiltIn, [Operand::BuiltIn(builtin)]);
        outs.push((ov, shift, mask));
    }
    Some(PackedIo { member, outs })
}

/// The packed values of the primitive (`last`: from its last vertex, else its first): the vertex stage's `PointSize` of that vertex converted back to the
/// integer (exact: the packed value is below 2^24), then each value's bits.
#[allow(clippy::too_many_arguments)]
fn load_packed(b: &mut Builder, io: &Option<PackedIo>, gl_in: u32, f32t: u32, u32t: u32, idx: [u32; 3], last: bool) -> Vec<u32> {
    let Some(io) = io else { return Vec::new() };
    let p_in_f = b.type_pointer(None, StorageClass::Input, f32t);
    let member = b.constant_bit32(u32t, io.member);
    let p = b.access_chain(p_in_f, None, gl_in, [idx[if last { 2 } else { 0 }], member]).unwrap();
    let size = b.load(f32t, None, p, None, []).unwrap();
    let bits = b.convert_f_to_u(u32t, None, size).unwrap();
    io.outs
        .iter()
        .map(|(_, shift, mask)| {
            let (sh, mk) = (b.constant_bit32(u32t, *shift), b.constant_bit32(u32t, *mask));
            let moved = b.shift_right_logical(u32t, None, bits, sh).unwrap();
            b.bitwise_and(u32t, None, moved, mk).unwrap()
        })
        .collect()
}

fn store_packed(b: &mut Builder, io: &Option<PackedIo>, vals: &[u32]) {
    let Some(io) = io else { return };
    for ((ov, _, _), val) in io.outs.iter().zip(vals) {
        b.store(*ov, *val, None, []).unwrap();
    }
}

fn global(b: &mut Builder, ptr: u32, sc: StorageClass) -> u32 {
    let id = b.id();
    let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(ptr), Some(id), vec![Operand::StorageClass(sc)]);
    b.module_mut().types_global_values.push(inst);
    id
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::translate::gs::{bary_gs, rect_list_gs};

fn decorations(words: &[u32]) -> Vec<(Decoration, Vec<Operand>)> {
    let m = rspirv::dr::load_words(words).expect("parses");
    m.annotations
        .iter()
        .filter_map(|i| match i.operands.as_slice() {
            [Operand::IdRef(_), Operand::Decoration(d), rest @ ..] => Some((*d, rest.to_vec())),
            _ => None,
        })
        .collect()
}

/// The layer and viewport index pass: free locations after the parameters, the geometry stage with each one reads a flat varying and writes the
/// built-in, and a vertex module's `Layer` and `ViewportIndex` outputs become those varyings (only the decoration changes).
#[test]
fn the_rect_geometry_stage_passes_the_layer_and_the_viewport_index() {
    // The lowest locations the parameters (0, 1 and 3) do not use.
    let p = RectPass::at_free_locations(0b1011, true, true, false).expect("free");
    assert_eq!((p.layer, p.viewport), (Some(2), Some(4)));
    assert_eq!(RectPass::at_free_locations(0b1011, false, true, true).map(|p| (p.layer, p.viewport, p.last)), Some((None, Some(2), true)));
    assert_eq!(RectPass::at_free_locations(u32::MAX, true, false, false), None);
    assert_eq!(RectPass::at_free_locations(u32::MAX, false, false, false).map(|p| p.any()), Some(false));
    // Nothing to pass: the module is the one `rect_list_gs` makes.
    assert_eq!(rect_list_gs_with(0b1011, 0b1011, true, &RectPass::default()), rect_list_gs(0b1011, 0b1011, true));
    let base = rect_list_gs(0b1011, 0b1011, false);
    let entry_operands = |w: &[u32]| rspirv::dr::load_words(w).unwrap().entry_points[0].operands.len();
    for (last, layer, viewport) in [(false, true, false), (true, true, true), (false, false, true)] {
        let pass = RectPass::at_free_locations(0b1011, layer, viewport, last).unwrap();
        let w = rect_list_gs_with(0b1011, 0b1011, false, &pass);
        let m = rspirv::dr::load_words(&w).expect("parses");
        let has = |c: spirv::Capability| m.capabilities.iter().any(|x| x.operands.iter().any(|o| matches!(o, Operand::Capability(k) if *k == c)));
        assert_eq!(has(spirv::Capability::MultiViewport), viewport);
        let d = decorations(&w);
        let built = |which: BuiltIn| d.iter().any(|(k, r)| *k == Decoration::BuiltIn && r == &[Operand::BuiltIn(which)]);
        assert_eq!(built(BuiltIn::Layer), layer, "layer written");
        assert_eq!(built(BuiltIn::ViewportIndex), viewport, "viewport index written");
        // One flat input varying per value at its free location; the entry point lists it and the built-in output.
        let at = |l: u32| d.iter().any(|(k, r)| *k == Decoration::Location && r == &[Operand::LiteralBit32(l)]);
        assert!(pass.layer.is_none_or(at) && pass.viewport.is_none_or(at));
        assert_eq!(entry_operands(&w), entry_operands(&base) + 2 * (usize::from(layer) + usize::from(viewport)));
    }
    // The vertex module: a module with `Layer` and `ViewportIndex` outputs written as built-ins.
    let mut b = rspirv::dr::Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::ShaderViewportIndexLayerEXT);
    b.extension("SPV_EXT_shader_viewport_index_layer");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let u32t = b.type_int(32, 0);
    let p_out = b.type_pointer(None, StorageClass::Output, u32t);
    let l = b.variable(p_out, None, StorageClass::Output, None);
    let v = b.variable(p_out, None, StorageClass::Output, None);
    b.decorate(l, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Layer)]);
    b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::ViewportIndex)]);
    let fn_ty = b.type_function(void, []);
    let f = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let one = b.constant_bit32(u32t, 1);
    b.store(l, one, None, []).unwrap();
    b.store(v, one, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Vertex, f, "main", [l, v]);
    let words = b.module().assemble();
    let pass = RectPass { layer: Some(5), viewport: Some(6), last: false, packed: [false; 2] };
    let (out, found) = builtins_to_varyings(&words, &pass).expect("rewritten");
    assert_eq!(found, pass);
    let d = decorations(&out);
    assert!(!d.iter().any(|(k, r)| *k == Decoration::BuiltIn && (r == &[Operand::BuiltIn(BuiltIn::Layer)] || r == &[Operand::BuiltIn(BuiltIn::ViewportIndex)])));
    assert!(d.contains(&(Decoration::Location, vec![Operand::LiteralBit32(5)])) && d.contains(&(Decoration::Location, vec![Operand::LiteralBit32(6)])));
    assert_eq!(d.iter().filter(|(k, _)| *k == Decoration::Flat).count(), 2);
    // Only the layer: the viewport index stays a built-in.
    let (only, found) = builtins_to_varyings(&words, &RectPass { layer: Some(5), viewport: None, last: false, packed: [false; 2] }).unwrap();
    assert_eq!(found, RectPass { layer: Some(5), viewport: None, last: false, packed: [false; 2] });
    assert!(decorations(&only).iter().any(|(k, r)| *k == Decoration::BuiltIn && r == &[Operand::BuiltIn(BuiltIn::ViewportIndex)]));
    assert_eq!(builtins_to_varyings(&words, &RectPass::default()).unwrap(), (words.clone(), RectPass::default()));
    assert!(builtins_to_varyings(&[1, 2, 3], &pass).is_err());
}

/// The rectangle with the barycentric geometry stage: four corners, one more emitted vertex, and the same module as `bary_gs` where it is not a rectangle.
#[test]
fn the_rect_barycentric_geometry_stage_emits_four_corners() {
    let io = BaryIo { per_vertex: vec![(1, [4, 5])], bary: [6, 7] };
    let plain = bary_gs(0b0011, 0b1111_1011, &io, false, true);
    let rect = bary_gs_with(0b0011, 0b1111_1011, &io, false, true, Some(&RectPass::default()));
    assert_ne!(plain, rect);
    let m = rspirv::dr::load_words(&rect).expect("parses");
    let verts = m.execution_modes.iter().find_map(|i| match i.operands.as_slice() {
        [_, Operand::ExecutionMode(ExecutionMode::OutputVertices), Operand::LiteralBit32(n)] => Some(*n),
        _ => None,
    });
    assert_eq!(verts, Some(4));
    let emits = |w: &[u32]| {
        rspirv::dr::load_words(w).unwrap().functions[0].blocks.iter().flat_map(|b| &b.instructions).filter(|i| i.class.opcode == spirv::Op::EmitVertex).count()
    };
    assert_eq!((emits(&plain), emits(&rect)), (3, 4));
    // With the layer and viewport index passed too, with and without the clip distances.
    let pass = RectPass::at_free_locations(0b0011 | 1 << 4 | 1 << 5 | 1 << 6 | 1 << 7, true, true, true).unwrap();
    for clip in [false, true] {
        assert!(rspirv::dr::load_words(&bary_gs_with(0b0011, 0b1111_1011, &io, false, clip, Some(&pass))).is_ok());
    }
    // Without the rectangle it is the triangle stage of `bary_gs`: three emitted vertices, three output vertices (the ids differ, the module is the same stage).
    let triangle = bary_gs_with(0b0011, 0b1111_1011, &io, false, true, None);
    let m = rspirv::dr::load_words(&triangle).expect("parses");
    let verts = m.execution_modes.iter().find_map(|i| match i.operands.as_slice() {
        [_, Operand::ExecutionMode(ExecutionMode::OutputVertices), Operand::LiteralBit32(n)] => Some(*n),
        _ => None,
    });
    assert_eq!((verts, emits(&triangle)), (Some(3), 3));
}

/// With all 32 locations taken by parameters the layer and the viewport index travel in the vertex stage's `PointSize`: the choice (free locations first, the
/// point size only where the device offers it, else the named stop), the vertex module (a store of `float(layer | viewport << 11)` before its return, after
/// the module's own point size, built from the same two output variables), and the geometry stages (the input block's last member is `PointSize`, the
/// `GeometryPointSize` capability, the built-ins written from it; nothing changes without the packing).
#[test]
fn the_rect_geometry_stage_takes_the_layer_and_viewport_index_from_the_point_size_when_no_location_is_free() {
    // The choice.
    assert_eq!(RectPass::choose(0b1011, true, true, false, false), RectPass::at_free_locations(0b1011, true, true, false));
    assert_eq!(RectPass::choose(0b1011, true, true, false, true), RectPass::at_free_locations(0b1011, true, true, false), "a free location comes first");
    assert_eq!(RectPass::choose(u32::MAX, true, true, true, false), None, "no location and no point size: the named stop");
    assert_eq!(RectPass::choose(u32::MAX - 1, true, true, false, false), None, "one location free is not enough for two values");
    let both = RectPass::choose(u32::MAX, true, true, true, true).unwrap();
    assert_eq!((both.layer, both.viewport, both.packed, both.last, both.is_packed(), both.any()), (None, None, [true, true], true, true, true));
    let layer_only = RectPass::choose(u32::MAX, true, false, false, true).unwrap();
    assert_eq!(layer_only.packed, [true, false]);
    assert_eq!(RectPass::choose(u32::MAX, false, false, false, false).map(|p| p.any()), Some(false), "nothing to pass: nothing refused");
    assert_eq!(RectPass::choose(u32::MAX, false, false, false, true).map(|p| p.is_packed()), Some(false));
    // The geometry stages.
    for (layer, viewport) in [(true, true), (true, false), (false, true)] {
        let pass = RectPass { layer: None, viewport: None, last: true, packed: [layer, viewport] };
        for clip in [false, true] {
            let w = rect_list_gs_with(0b1011, 0b1011, clip, &pass);
            let m = rspirv::dr::load_words(&w).expect("parses");
            let has = |c: spirv::Capability| m.capabilities.iter().any(|x| x.operands.iter().any(|o| matches!(o, Operand::Capability(k) if *k == c)));
            assert!(has(spirv::Capability::GeometryPointSize));
            assert_eq!(has(spirv::Capability::MultiViewport), viewport);
            let d = decorations(&w);
            let built = |which: BuiltIn| d.iter().any(|(k, r)| *k == Decoration::BuiltIn && r == &[Operand::BuiltIn(which)]);
            assert_eq!((built(BuiltIn::Layer), built(BuiltIn::ViewportIndex)), (layer, viewport));
            // The input block has the point size as its member after Position (and ClipDistance): a member decoration on it.
            let member_size = m.annotations.iter().any(|i| {
                i.class.opcode == spirv::Op::MemberDecorate && matches!(i.operands.as_slice(), [_, Operand::LiteralBit32(at), Operand::Decoration(Decoration::BuiltIn), Operand::BuiltIn(BuiltIn::PointSize)] if *at == 1 + u32::from(clip))
            });
            assert!(member_size, "clip {clip}");
            // No varying at all for the values: the interface is the same locations as the plain stage's.
            let plain = rect_list_gs_with(0b1011, 0b1011, clip, &RectPass::default());
            let locs = |w: &[u32]| decorations(w).iter().filter(|(k, _)| *k == Decoration::Location).count();
            assert_eq!(locs(&w), locs(&plain));
            let bary = bary_gs_with(0b0011, 0b1111_1011, &BaryIo { per_vertex: vec![(1, [4, 5])], bary: [6, 7] }, false, clip, Some(&pass));
            assert!(rspirv::dr::load_words(&bary).is_ok());
        }
    }
    // The vertex module: layer and viewport index outputs, a point size of its own, two returns.
    let mut b = rspirv::dr::Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::ShaderViewportIndexLayerEXT);
    b.extension("SPV_EXT_shader_viewport_index_layer");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let u32t = b.type_int(32, 0);
    let f32t = b.type_float(32, None);
    let bool_t = b.type_bool();
    let p_out = b.type_pointer(None, StorageClass::Output, u32t);
    let p_out_f = b.type_pointer(None, StorageClass::Output, f32t);
    let l = b.variable(p_out, None, StorageClass::Output, None);
    let v = b.variable(p_out, None, StorageClass::Output, None);
    let own = b.variable(p_out_f, None, StorageClass::Output, None);
    b.decorate(l, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Layer)]);
    b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::ViewportIndex)]);
    b.decorate(own, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::PointSize)]);
    let fn_ty = b.type_function(void, []);
    let f = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    let (entry, early, late) = (b.id(), b.id(), b.id());
    b.begin_block(Some(entry)).unwrap();
    let (three, seven) = (b.constant_bit32(u32t, 3), b.constant_bit32(u32t, 7));
    b.store(l, three, None, []).unwrap();
    b.store(v, seven, None, []).unwrap();
    let one_f = b.constant_bit32(f32t, 1.0f32.to_bits());
    b.store(own, one_f, None, []).unwrap();
    let cond = b.constant_true(bool_t);
    b.selection_merge(late, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(cond, early, late, []).unwrap();
    b.begin_block(Some(early)).unwrap();
    b.branch(late).unwrap();
    b.begin_block(Some(late)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Vertex, f, "main", [l, v, own]);
    let words = b.module().assemble();
    let pass = RectPass { layer: None, viewport: None, last: false, packed: [true, true] };
    let (out, found) = builtins_to_point_size(&words, &pass).expect("rewritten");
    assert_eq!(found.packed, [true, true]);
    let m = rspirv::dr::load_words(&out).expect("the rewritten module parses");
    let ops: Vec<spirv::Op> = m.functions[0].blocks.iter().flat_map(|b| b.instructions.iter().map(|i| i.class.opcode)).collect();
    let at = ops.iter().position(|o| *o == spirv::Op::Return).unwrap();
    // load layer, load viewport, shift, or, convert, store, then the return (and the stores before it are the module's own).
    assert_eq!(&ops[at - 6..=at], &[spirv::Op::Load, spirv::Op::Load, spirv::Op::ShiftLeftLogical, spirv::Op::BitwiseOr, spirv::Op::ConvertUToF, spirv::Op::Store, spirv::Op::Return]);
    // The module's own point size variable is the one written (no second PointSize), and the entry point's interface is unchanged.
    assert_eq!(decorations(&out).iter().filter(|(k, r)| *k == Decoration::BuiltIn && r == &[Operand::BuiltIn(BuiltIn::PointSize)]).count(), 1);
    assert_eq!(m.entry_points[0].operands.len(), 3 + 3 + 0 + 0 + 0);
    // A module with no point size gets one, in its interface; only the layer packed leaves the viewport index out.
    let mut b = rspirv::dr::Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let u32t = b.type_int(32, 0);
    let p_out = b.type_pointer(None, StorageClass::Output, u32t);
    let l = b.variable(p_out, None, StorageClass::Output, None);
    b.decorate(l, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Layer)]);
    let fn_ty = b.type_function(void, []);
    let f = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let two = b.constant_bit32(u32t, 2);
    b.store(l, two, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Vertex, f, "main", [l]);
    let words = b.module().assemble();
    let (out, found) = builtins_to_point_size(&words, &RectPass { layer: None, viewport: None, last: false, packed: [true, true] }).unwrap();
    assert_eq!(found.packed, [true, false], "a viewport index the module never writes is not carried");
    let m = rspirv::dr::load_words(&out).expect("parses");
    assert_eq!(m.entry_points[0].operands.len(), 3 + 2, "the entry point lists the made point size");
    assert_eq!(decorations(&out).iter().filter(|(k, r)| *k == Decoration::BuiltIn && r == &[Operand::BuiltIn(BuiltIn::PointSize)]).count(), 1);
    // Nothing packed: the module comes back as it was.
    assert_eq!(builtins_to_point_size(&words, &RectPass::default()).unwrap().0, words);
    assert!(builtins_to_point_size(&[1, 2, 3], &pass).is_err());
}
}
