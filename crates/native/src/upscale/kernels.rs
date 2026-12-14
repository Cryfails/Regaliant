//! Native's own kernels around the upscalers (NATIVE-UPSCALERS.md "The build"), built with
//! rspirv as the executor's guard kernel is.
//!
//! The merge: the upscaler's colour, times the exposure the title's TAA applies to its input (the
//! first float of its constants, read by device address on the GPU: it may be computed there),
//! with the alpha of the title's TAA output (the per-pixel data its composite reads), into the
//! image the title's work reads next. Bindings (set 0): 0 the upscaler's colour, 1 the image the
//! alpha comes from, 2 the destination, each a storage image read or written without a format.
//! Push constants (dwords): 0-1 the exposure's device address (0: an exposure of 1), 2-3 the
//! destination's size, 4-5 the alpha's coordinates per destination pixel (floats: 1 at the same
//! size; the TAA output's alpha taken at the nearest pixel when the destination is larger).

//!
//! The mask: the title's own mask of what its TAA takes mostly from the current frame (an RGBA8
//! image at the render size, `native_rt::upscale::TAA_MASK`) made the upscalers' reactive mask:
//! `min(cap, max(r kr, g kg, b kb, a ka))` into a one-channel image. Bindings (set 0): 0 the
//! title's mask, 1 the reactive mask (2 unused, the merge's layout). Push constants (dwords): 0-1
//! the size, 2-5 the channels' weights, 6 the cap (floats).

use ash::vk;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, Dim, ExecutionMode, ExecutionModel, FunctionControl, ImageFormat, MemoryAccess, SelectionControl, StorageClass, Word};

/// The merge's workgroup (8 x 8 pixels).
pub const MERGE_LOCAL: u32 = 8;
/// The merge's push-constant dwords.
pub const MERGE_PC_DWORDS: u32 = 6;
/// The mask kernel's push-constant dwords.
pub const MASK_PC_DWORDS: u32 = 7;
/// The longest motion vector component the upscalers are given: the title's vectors are in the
/// picture's units (1 its whole width or height a frame, the SDKs told the render size as their
/// scale); past it a vector is garbage, made 0.
pub const MOTION_LIMIT: f32 = 1.0;

fn global(b: &mut Builder, ptr_ty: Word, sc: StorageClass) -> Word {
    let id = b.id();
    b.module_mut().types_global_values.push(Instruction::new(spirv::Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(sc)]));
    id
}

/// The merge kernel's SPIR-V.
pub fn merge_spirv() -> Vec<u32> {
    build_merge().expect("the upscalers' merge kernel")
}

fn build_merge() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::StorageImageReadWithoutFormat);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let u64t = b.type_int(64, 0);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Unknown, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let members: Vec<Word> = (0..MERGE_PC_DWORDS).map(|_| u32t).collect();
    let pc = b.type_struct(members);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..MERGE_PC_DWORDS {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let p_devf = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, f32t);
    let p_fnf = b.type_pointer(None, StorageClass::Function, f32t);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let mut imgs = Vec::new();
    for binding in 0..3u32 {
        let v = global(&mut b, p_img, StorageClass::UniformConstant);
        b.decorate(v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(v, Decoration::Binding, [lit(binding)]);
        imgs.push(v);
    }
    let c: Vec<Word> = (0..MERGE_PC_DWORDS).map(|v| b.constant_bit32(u32t, v)).collect();
    let c32 = b.constant_bit64(u64t, 32);
    let zero64 = b.constant_bit64(u64t, 0);
    let one = b.constant_bit32(f32t, 1.0f32.to_bits());
    let half = b.constant_bit32(f32t, 0.5f32.to_bits());
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let ev = b.variable(p_fnf, None, StorageClass::Function, None);
    b.store(ev, one, None, [])?;
    let mut pcw = Vec::new();
    for i in 0..MERGE_PC_DWORDS as usize {
        let p = b.access_chain(p_pcu, None, pcv, [c[i]])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let g = b.load(v3u, None, gid, None, [])?;
    let x = b.composite_extract(u32t, None, g, [0])?;
    let y = b.composite_extract(u32t, None, g, [1])?;
    let in_x = b.u_less_than(bool_, None, x, pcw[2])?;
    let in_y = b.u_less_than(bool_, None, y, pcw[3])?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    // (The exposure, where its address is given.)
    let lo = b.u_convert(u64t, None, pcw[0])?;
    let hi0 = b.u_convert(u64t, None, pcw[1])?;
    let hi = b.shift_left_logical(u64t, None, hi0, c32)?;
    let addr = b.bitwise_or(u64t, None, lo, hi)?;
    let has = b.i_not_equal(bool_, None, addr, zero64)?;
    let (l_e, l_ed) = (b.id(), b.id());
    b.selection_merge(l_ed, SelectionControl::NONE)?;
    b.branch_conditional(has, l_e, l_ed, [])?;
    b.begin_block(Some(l_e))?;
    let pe = b.convert_u_to_ptr(p_devf, None, addr)?;
    let e = b.load(f32t, None, pe, Some(MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)])?;
    b.store(ev, e, None, [])?;
    b.branch(l_ed)?;
    b.begin_block(Some(l_ed))?;
    let e = b.load(f32t, None, ev, None, [])?;
    let xi = b.bitcast(i32t, None, x)?;
    let yi = b.bitcast(i32t, None, y)?;
    let at = b.composite_construct(v2i, None, [xi, yi])?;
    let src = b.load(img, None, imgs[0], None, [])?;
    let col = b.image_read(v4f, None, src, at, None, [])?;
    // (The alpha's pixel: the destination pixel's centre scaled, truncated.)
    let sx = b.bitcast(f32t, None, pcw[4])?;
    let sy = b.bitcast(f32t, None, pcw[5])?;
    let fx0 = b.convert_u_to_f(f32t, None, x)?;
    let fy0 = b.convert_u_to_f(f32t, None, y)?;
    let fx1 = b.f_add(f32t, None, fx0, half)?;
    let fy1 = b.f_add(f32t, None, fy0, half)?;
    let fx = b.f_mul(f32t, None, fx1, sx)?;
    let fy = b.f_mul(f32t, None, fy1, sy)?;
    let ax = b.convert_f_to_s(i32t, None, fx)?;
    let ay = b.convert_f_to_s(i32t, None, fy)?;
    let aat = b.composite_construct(v2i, None, [ax, ay])?;
    let asrc = b.load(img, None, imgs[1], None, [])?;
    let acol = b.image_read(v4f, None, asrc, aat, None, [])?;
    let alpha = b.composite_extract(f32t, None, acol, [3])?;
    let mut rgb = Vec::new();
    for k in 0..3u32 {
        let v = b.composite_extract(f32t, None, col, [k])?;
        rgb.push(b.f_mul(f32t, None, v, e)?);
    }
    let out = b.composite_construct(v4f, None, [rgb[0], rgb[1], rgb[2], alpha])?;
    let dst = b.load(img, None, imgs[2], None, [])?;
    b.image_write(dst, at, out, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [MERGE_LOCAL, MERGE_LOCAL, 1]);
    Ok(b.module().assemble())
}

/// The mask kernel's SPIR-V.
pub fn mask_spirv() -> Vec<u32> {
    build_mask().expect("the upscalers' mask kernel")
}

fn build_mask() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::StorageImageReadWithoutFormat);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Unknown, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let members: Vec<Word> = (0..MASK_PC_DWORDS).map(|_| u32t).collect();
    let pc = b.type_struct(members);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..MASK_PC_DWORDS {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let mut imgs = Vec::new();
    for binding in 0..2u32 {
        let v = global(&mut b, p_img, StorageClass::UniformConstant);
        b.decorate(v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(v, Decoration::Binding, [lit(binding)]);
        imgs.push(v);
    }
    let c: Vec<Word> = (0..MASK_PC_DWORDS).map(|v| b.constant_bit32(u32t, v)).collect();
    let zero = b.constant_bit32(f32t, 0.0f32.to_bits());
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcw = Vec::new();
    for i in 0..MASK_PC_DWORDS as usize {
        let p = b.access_chain(p_pcu, None, pcv, [c[i]])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let g = b.load(v3u, None, gid, None, [])?;
    let x = b.composite_extract(u32t, None, g, [0])?;
    let y = b.composite_extract(u32t, None, g, [1])?;
    let in_x = b.u_less_than(bool_, None, x, pcw[0])?;
    let in_y = b.u_less_than(bool_, None, y, pcw[1])?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let xi = b.bitcast(i32t, None, x)?;
    let yi = b.bitcast(i32t, None, y)?;
    let at = b.composite_construct(v2i, None, [xi, yi])?;
    let src = b.load(img, None, imgs[0], None, [])?;
    let m = b.image_read(v4f, None, src, at, None, [])?;
    // (The largest of the weighted channels, at most the cap: max and min by compare and select.)
    let mut v = zero;
    for k in 0..4u32 {
        let ch = b.composite_extract(f32t, None, m, [k])?;
        let w = b.bitcast(f32t, None, pcw[2 + k as usize])?;
        let t = b.f_mul(f32t, None, ch, w)?;
        let gt = b.f_ord_greater_than(bool_, None, t, v)?;
        v = b.select(f32t, None, gt, t, v)?;
    }
    let cap = b.bitcast(f32t, None, pcw[6])?;
    let over = b.f_ord_greater_than(bool_, None, v, cap)?;
    let v = b.select(f32t, None, over, cap, v)?;
    let out = b.composite_construct(v4f, None, [v, zero, zero, zero])?;
    let dst = b.load(img, None, imgs[1], None, [])?;
    b.image_write(dst, at, out, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [MERGE_LOCAL, MERGE_LOCAL, 1]);
    Ok(b.module().assemble())
}

/// The motion kernel's SPIR-V: the title's motion vectors (binding 0) copied to the upscalers'
/// (binding 1) with each vector that has a component not finite or longer than `MOTION_LIMIT`
/// made 0 (the title's vectors hold a few NaN texels in many frames; the SDKs are owed finite
/// ones in their range, NATIVE-FINDINGS.md 2026-12-11 and 2026-12-14). Push constants (the mask
/// kernel's count): the size, then 1 to check, 0 not to, then unused.
pub fn motion_spirv() -> Vec<u32> {
    build_motion().expect("the upscalers' motion kernel")
}

fn build_motion() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::StorageImageReadWithoutFormat);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Unknown, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let members: Vec<Word> = (0..MASK_PC_DWORDS).map(|_| u32t).collect();
    let pc = b.type_struct(members);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..MASK_PC_DWORDS {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let mut imgs = Vec::new();
    for binding in 0..2u32 {
        let v = global(&mut b, p_img, StorageClass::UniformConstant);
        b.decorate(v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(v, Decoration::Binding, [lit(binding)]);
        imgs.push(v);
    }
    let c: Vec<Word> = (0..MASK_PC_DWORDS).map(|v| b.constant_bit32(u32t, v)).collect();
    let zero = b.constant_bit32(f32t, 0.0f32.to_bits());
    let zero_u = b.constant_bit32(u32t, 0);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcw = Vec::new();
    for i in 0..MASK_PC_DWORDS as usize {
        let p = b.access_chain(p_pcu, None, pcv, [c[i]])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let g = b.load(v3u, None, gid, None, [])?;
    let x = b.composite_extract(u32t, None, g, [0])?;
    let y = b.composite_extract(u32t, None, g, [1])?;
    let in_x = b.u_less_than(bool_, None, x, pcw[0])?;
    let in_y = b.u_less_than(bool_, None, y, pcw[1])?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let xi = b.bitcast(i32t, None, x)?;
    let yi = b.bitcast(i32t, None, y)?;
    let at = b.composite_construct(v2i, None, [xi, yi])?;
    let src = b.load(img, None, imgs[0], None, [])?;
    let m = b.image_read(v4f, None, src, at, None, [])?;
    let check = b.i_not_equal(bool_, None, pcw[2], zero_u)?;
    // (A vector with a component not finite or past a whole picture a frame, MOTION_LIMIT, made
    // 0 whole: GitHub issue 61's character, white and black in blocks with DLSS, is how a
    // network takes inputs far out of its range.)
    let lim = b.constant_bit32(f32t, MOTION_LIMIT.to_bits());
    let nlim = b.constant_bit32(f32t, (-MOTION_LIMIT).to_bits());
    let mut comps = Vec::new();
    let mut bad = None;
    for k in 0..2u32 {
        let v = b.composite_extract(f32t, None, m, [k])?;
        let n = b.is_nan(bool_, None, v)?;
        let i = b.is_inf(bool_, None, v)?;
        let hi = b.f_ord_greater_than(bool_, None, v, lim)?;
        let lo = b.f_ord_less_than(bool_, None, v, nlim)?;
        let a = b.logical_or(bool_, None, n, i)?;
        let o = b.logical_or(bool_, None, hi, lo)?;
        let this = b.logical_or(bool_, None, a, o)?;
        bad = Some(match bad {
            None => this,
            Some(p) => b.logical_or(bool_, None, p, this)?,
        });
        comps.push(v);
    }
    let bad = b.logical_and(bool_, None, bad.expect("two components"), check)?;
    let mut out = Vec::new();
    for v in comps {
        out.push(b.select(f32t, None, bad, zero, v)?);
    }
    let o = b.composite_construct(v4f, None, [out[0], out[1], zero, zero])?;
    let dst = b.load(img, None, imgs[1], None, [])?;
    b.image_write(dst, at, o, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [MERGE_LOCAL, MERGE_LOCAL, 1]);
    Ok(b.module().assemble())
}

/// The sharpening kernel's SPIR-V (the PC setting Sharpening, the native presenter's pass over
/// the window's picture): each pixel of binding 0 moved away from the mean of its eight
/// neighbours by the amount, kept within the range of its 3x3 block (no halos), into binding 1
/// with an alpha of 1; at the edges the edge's pixels stand for those beyond. Push constants (the
/// mask kernel's count): the size, then the amount (a float), then unused.
pub fn sharpen_spirv() -> Vec<u32> {
    build_sharpen().expect("the presenter's sharpening kernel")
}

fn build_sharpen() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::GlslStd450Op as GLOp;
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::StorageImageReadWithoutFormat);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v3f = b.type_vector(f32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Unknown, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let members: Vec<Word> = (0..MASK_PC_DWORDS).map(|_| u32t).collect();
    let pc = b.type_struct(members);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..MASK_PC_DWORDS {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let mut imgs = Vec::new();
    for binding in 0..2u32 {
        let v = global(&mut b, p_img, StorageClass::UniformConstant);
        b.decorate(v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(v, Decoration::Binding, [lit(binding)]);
        imgs.push(v);
    }
    let c: Vec<Word> = (0..3).map(|v| b.constant_bit32(u32t, v)).collect();
    let zero_u = b.constant_bit32(u32t, 0);
    let one_u = b.constant_bit32(u32t, 1);
    let one = b.constant_bit32(f32t, 1.0f32.to_bits());
    let eighth = b.constant_bit32(f32t, 0.125f32.to_bits());
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcw = Vec::new();
    for &ci in &c {
        let p = b.access_chain(p_pcu, None, pcv, [ci])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let g = b.load(v3u, None, gid, None, [])?;
    let x = b.composite_extract(u32t, None, g, [0])?;
    let y = b.composite_extract(u32t, None, g, [1])?;
    let in_x = b.u_less_than(bool_, None, x, pcw[0])?;
    let in_y = b.u_less_than(bool_, None, y, pcw[1])?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    // (The neighbours' coordinates, an edge's own beyond it.)
    let mut sides = Vec::new();
    for (v, n) in [(x, pcw[0]), (y, pcw[1])] {
        let at0 = b.i_equal(bool_, None, v, zero_u)?;
        let less = b.i_sub(u32t, None, v, one_u)?;
        let lo = b.select(u32t, None, at0, v, less)?;
        let more = b.i_add(u32t, None, v, one_u)?;
        let fits = b.u_less_than(bool_, None, more, n)?;
        let hi = b.select(u32t, None, fits, more, v)?;
        let mut three = Vec::new();
        for w in [lo, v, hi] {
            three.push(b.bitcast(i32t, None, w)?);
        }
        sides.push(three);
    }
    let src = b.load(img, None, imgs[0], None, [])?;
    let (mut centre, mut sum, mut lo, mut hi) = (None, None, None, None);
    let mut centre_at = None;
    for dy in 0..3 {
        for dx in 0..3 {
            let at = b.composite_construct(v2i, None, [sides[0][dx], sides[1][dy]])?;
            let px = b.image_read(v4f, None, src, at, None, [])?;
            let v = b.vector_shuffle(v3f, None, px, px, [0, 1, 2])?;
            if (dx, dy) == (1, 1) {
                centre = Some(v);
                centre_at = Some(at);
            } else {
                sum = Some(match sum {
                    Some(s) => b.f_add(v3f, None, s, v)?,
                    None => v,
                });
            }
            lo = Some(match lo {
                Some(m) => b.ext_inst(v3f, None, glsl, GLOp::FMin as u32, [Operand::IdRef(m), Operand::IdRef(v)])?,
                None => v,
            });
            hi = Some(match hi {
                Some(m) => b.ext_inst(v3f, None, glsl, GLOp::FMax as u32, [Operand::IdRef(m), Operand::IdRef(v)])?,
                None => v,
            });
        }
    }
    let (centre, sum, lo, hi, at) = (centre.expect("the centre"), sum.expect("the neighbours"), lo.expect("a pixel"), hi.expect("a pixel"), centre_at.expect("the centre"));
    let mean = b.vector_times_scalar(v3f, None, sum, eighth)?;
    let away = b.f_sub(v3f, None, centre, mean)?;
    let amount = b.bitcast(f32t, None, pcw[2])?;
    let push = b.vector_times_scalar(v3f, None, away, amount)?;
    let moved = b.f_add(v3f, None, centre, push)?;
    let kept = b.ext_inst(v3f, None, glsl, GLOp::FClamp as u32, [Operand::IdRef(moved), Operand::IdRef(lo), Operand::IdRef(hi)])?;
    let mut rgb = Vec::new();
    for k in 0..3u32 {
        rgb.push(b.composite_extract(f32t, None, kept, [k])?);
    }
    let out = b.composite_construct(v4f, None, [rgb[0], rgb[1], rgb[2], one])?;
    let dst = b.load(img, None, imgs[1], None, [])?;
    b.image_write(dst, at, out, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [MERGE_LOCAL, MERGE_LOCAL, 1]);
    Ok(b.module().assemble())
}

/// The UI scale kernel's SPIR-V (the PC setting Menu & HUD Size): the title's HUD layer (binding
/// 0, premultiplied colour) drawn smaller about the picture's centre into binding 1, each pixel
/// read bilinearly at its place scaled up by the inverse factor, a place beyond the layer taken
/// at its nearest edge (so full-screen dims and full-width bars still reach the picture's edges).
/// Push constants (the mask kernel's count): the size, then the inverse factor (a float), then
/// unused.
pub fn uiscale_spirv() -> Vec<u32> {
    build_uiscale().expect("the UI scale kernel")
}

fn build_uiscale() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::GlslStd450Op as GLOp;
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::StorageImageReadWithoutFormat);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Unknown, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let members: Vec<Word> = (0..MASK_PC_DWORDS).map(|_| u32t).collect();
    let pc = b.type_struct(members);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..MASK_PC_DWORDS {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let mut imgs = Vec::new();
    for binding in 0..2u32 {
        let v = global(&mut b, p_img, StorageClass::UniformConstant);
        b.decorate(v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(v, Decoration::Binding, [lit(binding)]);
        imgs.push(v);
    }
    let c: Vec<Word> = (0..3).map(|v| b.constant_bit32(u32t, v)).collect();
    let one_i = b.constant_bit32(i32t, 1);
    let zero = b.constant_bit32(f32t, 0.0f32.to_bits());
    let half = b.constant_bit32(f32t, 0.5f32.to_bits());
    let one = b.constant_bit32(f32t, 1.0f32.to_bits());
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcw = Vec::new();
    for &ci in &c {
        let p = b.access_chain(p_pcu, None, pcv, [ci])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let g = b.load(v3u, None, gid, None, [])?;
    let x = b.composite_extract(u32t, None, g, [0])?;
    let y = b.composite_extract(u32t, None, g, [1])?;
    let in_x = b.u_less_than(bool_, None, x, pcw[0])?;
    let in_y = b.u_less_than(bool_, None, y, pcw[1])?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let inv = b.bitcast(f32t, None, pcw[2])?;
    // (Per axis: the place read, clamped into the layer, its two texels and the weight between.)
    let mut axes = Vec::new();
    for (v, n) in [(x, pcw[0]), (y, pcw[1])] {
        let nf = b.convert_u_to_f(f32t, None, n)?;
        let mid = b.f_mul(f32t, None, nf, half)?;
        let vf = b.convert_u_to_f(f32t, None, v)?;
        let centre = b.f_add(f32t, None, vf, half)?;
        let off = b.f_sub(f32t, None, centre, mid)?;
        let scaled = b.f_mul(f32t, None, off, inv)?;
        let back = b.f_add(f32t, None, scaled, mid)?;
        let at = b.f_sub(f32t, None, back, half)?;
        let last = b.f_sub(f32t, None, nf, one)?;
        let kept = b.ext_inst(f32t, None, glsl, GLOp::FClamp as u32, [Operand::IdRef(at), Operand::IdRef(zero), Operand::IdRef(last)])?;
        let fl = b.ext_inst(f32t, None, glsl, GLOp::Floor as u32, [Operand::IdRef(kept)])?;
        let t = b.f_sub(f32t, None, kept, fl)?;
        let i0 = b.convert_f_to_s(i32t, None, fl)?;
        let ni = b.bitcast(i32t, None, n)?;
        let last_i = b.i_sub(i32t, None, ni, one_i)?;
        let next = b.i_add(i32t, None, i0, one_i)?;
        let i1 = b.ext_inst(i32t, None, glsl, GLOp::SMin as u32, [Operand::IdRef(next), Operand::IdRef(last_i)])?;
        axes.push((i0, i1, t));
    }
    let src = b.load(img, None, imgs[0], None, [])?;
    let mut texel = |b: &mut Builder, xi: Word, yi: Word| -> Result<Word, rspirv::dr::Error> {
        let at = b.composite_construct(v2i, None, [xi, yi])?;
        b.image_read(v4f, None, src, at, None, [])
    };
    let t00 = texel(&mut b, axes[0].0, axes[1].0)?;
    let t10 = texel(&mut b, axes[0].1, axes[1].0)?;
    let t01 = texel(&mut b, axes[0].0, axes[1].1)?;
    let t11 = texel(&mut b, axes[0].1, axes[1].1)?;
    let tx = b.composite_construct(v4f, None, [axes[0].2, axes[0].2, axes[0].2, axes[0].2])?;
    let ty = b.composite_construct(v4f, None, [axes[1].2, axes[1].2, axes[1].2, axes[1].2])?;
    let top = b.ext_inst(v4f, None, glsl, GLOp::FMix as u32, [Operand::IdRef(t00), Operand::IdRef(t10), Operand::IdRef(tx)])?;
    let bottom = b.ext_inst(v4f, None, glsl, GLOp::FMix as u32, [Operand::IdRef(t01), Operand::IdRef(t11), Operand::IdRef(tx)])?;
    let out = b.ext_inst(v4f, None, glsl, GLOp::FMix as u32, [Operand::IdRef(top), Operand::IdRef(bottom), Operand::IdRef(ty)])?;
    let xi = b.bitcast(i32t, None, x)?;
    let yi = b.bitcast(i32t, None, y)?;
    let at = b.composite_construct(v2i, None, [xi, yi])?;
    let dst = b.load(img, None, imgs[1], None, [])?;
    b.image_write(dst, at, out, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [MERGE_LOCAL, MERGE_LOCAL, 1]);
    Ok(b.module().assemble())
}

/// The merge's pipeline, its layouts and its descriptor sets: one set per three views, written
/// once and never changed (a set the GPU may still read is never written again); the sets of
/// views that go are freed with them (`forget`).
pub struct Merge {
    device: ash::Device,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    sets: Vec<([vk::ImageView; 3], vk::DescriptorSet)>,
}

/// Sets the merge's pool holds.
const MERGE_SETS: u32 = 64;

impl Merge {
    /// The pipeline made by `make` (the executor's `compute_pipeline`) for the merge's layout.
    pub fn new(device: &ash::Device, make: impl FnOnce(&[u32], vk::PipelineLayout) -> Result<vk::Pipeline, String>) -> Result<Merge, String> {
        Self::kernel(device, &merge_spirv(), MERGE_PC_DWORDS, make)
    }

    /// The mask kernel in the merge's kind of layout (three storage images, its own push
    /// constants).
    pub fn mask(device: &ash::Device, make: impl FnOnce(&[u32], vk::PipelineLayout) -> Result<vk::Pipeline, String>) -> Result<Merge, String> {
        Self::kernel(device, &mask_spirv(), MASK_PC_DWORDS, make)
    }

    /// The sharpening kernel in the merge's kind of layout (the mask kernel's push constants).
    pub fn sharpen(device: &ash::Device, make: impl FnOnce(&[u32], vk::PipelineLayout) -> Result<vk::Pipeline, String>) -> Result<Merge, String> {
        Self::kernel(device, &sharpen_spirv(), MASK_PC_DWORDS, make)
    }

    /// The UI scale kernel in the merge's kind of layout (the mask kernel's push constants).
    pub fn uiscale(device: &ash::Device, make: impl FnOnce(&[u32], vk::PipelineLayout) -> Result<vk::Pipeline, String>) -> Result<Merge, String> {
        Self::kernel(device, &uiscale_spirv(), MASK_PC_DWORDS, make)
    }

    /// The motion kernel in the merge's kind of layout (the mask kernel's push constants).
    pub fn motion(device: &ash::Device, make: impl FnOnce(&[u32], vk::PipelineLayout) -> Result<vk::Pipeline, String>) -> Result<Merge, String> {
        Self::kernel(device, &motion_spirv(), MASK_PC_DWORDS, make)
    }

    fn kernel(device: &ash::Device, spirv: &[u32], pc_dwords: u32, make: impl FnOnce(&[u32], vk::PipelineLayout) -> Result<vk::Pipeline, String>) -> Result<Merge, String> {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..3).map(|i| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
        let set_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }.map_err(|e| format!("the merge's set layout: {e}"))?;
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(4 * pc_dwords)];
        let sls = [set_layout];
        let layout = match unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&range), None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe { device.destroy_descriptor_set_layout(set_layout, None) };
                return Err(format!("the merge's pipeline layout: {e}"));
            }
        };
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(3 * MERGE_SETS)];
        let pool = unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET).max_sets(MERGE_SETS).pool_sizes(&sizes), None) };
        let pool = match pool {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    device.destroy_pipeline_layout(layout, None);
                    device.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(format!("the merge's descriptor pool: {e}"));
            }
        };
        let pipeline = match make(spirv, layout) {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    device.destroy_descriptor_pool(pool, None);
                    device.destroy_pipeline_layout(layout, None);
                    device.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(format!("the merge's pipeline: {e}"));
            }
        };
        Ok(Merge { device: device.clone(), pipeline, layout, set_layout, pool, sets: Vec::new() })
    }

    /// The set of `views` (the colour, the alpha's image, the destination), written at its first
    /// use.
    pub fn set_for(&mut self, views: [vk::ImageView; 3]) -> Result<vk::DescriptorSet, String> {
        if let Some((_, s)) = self.sets.iter().find(|(v, _)| *v == views) {
            return Ok(*s);
        }
        let sls = [self.set_layout];
        let set = unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&sls)) }.map_err(|e| format!("the merge's descriptor set ({} kept): {e}", self.sets.len()))?[0];
        let infos: Vec<[vk::DescriptorImageInfo; 1]> = views.iter().map(|&v| [vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL)]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = (0..3).map(|i| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&infos[i])).collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        self.sets.push((views, set));
        Ok(set)
    }

    /// A set of `views` for one use (freed by the caller once the GPU is done with it,
    /// `free_sets`): views made for one evaluation.
    pub fn set_once(&mut self, views: [vk::ImageView; 3]) -> Result<vk::DescriptorSet, String> {
        let sls = [self.set_layout];
        let set = unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&sls)) }.map_err(|e| format!("the merge's descriptor set: {e}"))?[0];
        let infos: Vec<[vk::DescriptorImageInfo; 1]> = views.iter().map(|&v| [vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL)]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = (0..3).map(|i| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&infos[i])).collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    /// The sets that use `view` (going away): taken out, to be freed once the GPU is done with
    /// them (`free_sets`, after the executor's retirement).
    pub fn forget(&mut self, view: vk::ImageView) -> Vec<vk::DescriptorSet> {
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.sets).into_iter().partition(|(v, _)| v.contains(&view));
        self.sets = kept;
        gone.into_iter().map(|(_, s)| s).collect()
    }

    /// Frees sets `forget` gave (the GPU done with them).
    pub fn free_sets(device: &ash::Device, pool: vk::DescriptorPool, sets: &[vk::DescriptorSet]) {
        if !sets.is_empty() {
            let _ = unsafe { device.free_descriptor_sets(pool, sets) };
        }
    }

    pub fn pool(&self) -> vk::DescriptorPool {
        self.pool
    }

    /// Records the merge into `cb` (between the hook's barriers).
    ///
    /// # Safety
    /// `cb` is being recorded; `set`'s views and the pipeline are alive until it is done.
    pub unsafe fn record(device: &ash::Device, cb: vk::CommandBuffer, pipeline: vk::Pipeline, layout: vk::PipelineLayout, set: vk::DescriptorSet, pc: [u32; MERGE_PC_DWORDS as usize]) {
        let bytes: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            device.cmd_dispatch(cb, pc[2].div_ceil(MERGE_LOCAL), pc[3].div_ceil(MERGE_LOCAL), 1);
        }
    }
}

impl Merge {
    /// Records the mask kernel into `cb` over `size` (between the hook's barriers).
    ///
    /// # Safety
    /// As `record`'s.
    pub unsafe fn record_mask(device: &ash::Device, cb: vk::CommandBuffer, pipeline: vk::Pipeline, layout: vk::PipelineLayout, set: vk::DescriptorSet, pc: [u32; MASK_PC_DWORDS as usize]) {
        let bytes: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            device.cmd_dispatch(cb, pc[0].div_ceil(MERGE_LOCAL), pc[1].div_ceil(MERGE_LOCAL), 1);
        }
    }
}

impl Drop for Merge {
    fn drop(&mut self) {
        // (Dropped at the executor's end, its device idle.)
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_merge_kernel_assembles() {
        let w = super::merge_spirv();
        assert_eq!(w[0], 0x0723_0203);
    }

    #[test]
    fn the_mask_kernel_validates() {
        use spirv_tools::val::Validator;
        let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
        if let Err(e) = val.validate(super::mask_spirv(), None) {
            panic!("the mask kernel does not validate: {e}");
        }
    }

    #[test]
    fn the_motion_kernel_validates() {
        use spirv_tools::val::Validator;
        let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
        if let Err(e) = val.validate(super::motion_spirv(), None) {
            panic!("the motion kernel does not validate: {e}");
        }
    }

    #[test]
    fn the_sharpen_kernel_validates() {
        use spirv_tools::val::Validator;
        let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
        if let Err(e) = val.validate(super::sharpen_spirv(), None) {
            panic!("the sharpening kernel does not validate: {e}");
        }
    }

    #[test]
    fn the_uiscale_kernel_validates() {
        use spirv_tools::val::Validator;
        let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
        if let Err(e) = val.validate(super::uiscale_spirv(), None) {
            panic!("the UI scale kernel does not validate: {e}");
        }
    }

    #[test]
    fn the_merge_kernel_validates() {
        use spirv_tools::val::Validator;
        let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
        if let Err(e) = val.validate(super::merge_spirv(), None) {
            panic!("the merge kernel does not validate: {e}");
        }
    }
}
