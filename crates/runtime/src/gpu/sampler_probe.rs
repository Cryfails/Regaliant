//! M1 sampler probe (test only, no product code): what do S# bits do on this machine's AMD iGPU when a compute
//! shader samples? Own Vulkan device on vendor 0x1002 / device 0x164E with VK_EXT_descriptor_buffer. The driver's own
//! sampler descriptors (vkGetDescriptorEXT) are read back, and raw S# words are written next to them into the
//! sampler descriptor buffer; the same image descriptor and the same coordinates are sampled through every sampler and
//! the outputs are compared bit for bit. Nothing here is used by the port.
//! Run: `cargo test --release -p dsport sampler_probe -- --ignored --nocapture`.
//! Layout and helpers follow `rl_probe.rs` of branch rperf-m1-rlprobe (Regaliant-s2rep, 2730f4c6).
#![allow(clippy::all)]

use ash::vk;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv;

const NS_MAX: usize = 64; // samplers in the descriptor array
const NL: usize = 7; // explicit LOD values
const NG: usize = 12; // gradient cases (the first 8 are the original set, kept first)
const GRID: usize = 4096; // 64 x 64 coordinates
const LODS: [f32; NL] = [-1.0, 0.0, 0.37, 1.0, 1.5, 3.0, 10.0];
// gradient cases in texel units: dPdx.x, dPdx.y, dPdy.x, dPdy.y
const GRADS: [[f32; 4]; NG] = [
    [1.0, 0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0, 0.25],
    [1.0, 0.0, 0.0, 0.125],
    [0.25, 0.0, 0.0, 1.0],
    [3.0, 0.0, 0.0, 0.75],
    [0.7071, 0.7071, -0.1768, 0.1768],
    [2.0, 0.0, 0.0, 0.1],
    [0.5, 0.0, 0.0, 0.5],
    // minification cases: Vulkan isotropic rho of 2^0.37 and 2^1.5 texels, then two anisotropic ones (5.17 / 1.2924 and 11.31 / 2.8284)
    [1.2924, 0.0, 0.0, 1.2924],
    [2.8284, 0.0, 0.0, 2.8284],
    [5.17, 0.0, 0.0, 1.2924],
    [11.31, 0.0, 0.0, 2.8284],
];
const SECT: [&str; 3] = ["sample-lod", "sample-grad", "gather"];


#[derive(Clone, Copy, PartialEq)]
enum Kind {
    D2,
    Arr,
    D3,
}
#[derive(Clone, Copy, PartialEq)]
enum Cls {
    F16x4,
    U8x4,
    U32,
    D32,
    Bc1,
    Bc7,
}
#[derive(Clone, Copy)]
struct Tex {
    id: u64,
    name: &'static str,
    fmt: vk::Format,
    w: u32,
    h: u32,
    d: u32, // depth (3D) or layers (array), else 1
    kind: Kind,
    mips: u32,
    cls: Cls,
    color_attach: bool,
}


fn mip_dims(s: &Tex, m: u32) -> (u32, u32, u32) {
    ((s.w >> m).max(1), (s.h >> m).max(1), if s.kind == Kind::D3 { (s.d >> m).max(1) } else { s.d })
}


/// The upload bytes for texture `s` and its copy regions: every mip, every layer or slice, a unique hash per texel.
fn fill(s: &Tex) -> (Vec<u8>, Vec<vk::BufferImageCopy>) {
    let mut buf: Vec<u8> = Vec::new();
    let mut regs = Vec::new();
    for m in 0..s.mips {
        let (w, h, d) = mip_dims(s, m);
        while buf.len() % 16 != 0 {
            buf.push(0);
        }
        let off = buf.len() as u64;
        for z in 0..d {
            match s.cls {
                Cls::Bc1 | Cls::Bc7 => {
                    let bs = if s.cls == Cls::Bc1 { 8 } else { 16 };
                    for by in 0..(h + 3) / 4 {
                        for bx in 0..(w + 3) / 4 {
                            for i in 0..bs {
                                buf.push(thash(s.id, m, z, by, bx, i) as u8);
                            }
                        }
                    }
                }
                _ => {
                    for y in 0..h {
                        for x in 0..w {
                            match s.cls {
                                Cls::F16x4 => {
                                    for c in 0..4 {
                                        buf.extend_from_slice(&half_bits(thash(s.id, m, z, y, x, c)).to_le_bytes());
                                    }
                                }
                                Cls::U8x4 => buf.extend_from_slice(&(thash(s.id, m, z, y, x, 0) as u32).to_le_bytes()),
                                Cls::U32 => buf.extend_from_slice(&(thash(s.id, m, z, y, x, 0) as u32).to_le_bytes()),
                                Cls::D32 => buf.extend_from_slice(&d32_val(thash(s.id, m, z, y, x, 0)).to_le_bytes()),
                                _ => unreachable!(),
                            }
                        }
                    }
                }
            }
        }
        let aspect = if s.cls == Cls::D32 { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        let (layers, depth) = if s.kind == Kind::Arr { (s.d, 1) } else { (1, d) };
        regs.push(
            vk::BufferImageCopy::default()
                .buffer_offset(off)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: m, base_array_layer: 0, layer_count: layers })
                .image_extent(vk::Extent3D { width: w, height: h, depth }),
        );
    }
    (buf, regs)
}


fn texes() -> Vec<Tex> {
    use Cls::*;
    use Kind::*;
    let t = |id, name, fmt, w, h, d, kind, mips, cls, ca| Tex { id, name, fmt, w, h, d, kind, mips, cls, color_attach: ca };
    vec![
        t(11, "rgba8_srgb_1024", vk::Format::R8G8B8A8_SRGB, 1024, 1024, 1, D2, 11, U8x4, false),
        t(12, "bc7_srgb_512", vk::Format::BC7_SRGB_BLOCK, 512, 512, 1, D2, 10, Bc7, false),
        t(13, "rgba16f_1024", vk::Format::R16G16B16A16_SFLOAT, 1024, 1024, 1, D2, 11, F16x4, true),
    ]
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
fn thash(id: u64, m: u32, z: u32, y: u32, x: u32, c: u32) -> u64 {
    mix(mix(mix(id * 1_000_003 + m as u64) ^ ((z as u64) << 32 | y as u64)) ^ ((x as u64) << 8 | c as u64))
}
fn half_bits(h: u64) -> u16 {
    ((((8 + (h >> 10) % 7) as u16) << 10) | (h as u16 & 0x3ff)) as u16
}
fn d32_val(h: u64) -> f32 {
    (h & 0xff_ffff) as f32 / 16_777_216.0
}

fn nz(ns: usize) -> usize {
    ns * NL + ns * NG + ns
}

/// (section, sampler, case) of a z slot.
fn sec_of(ns: usize, z: usize) -> (usize, usize, usize) {
    let (a, b) = (ns * NL, ns * NG);
    if z < a {
        (0, z / NL, z % NL)
    } else if z < a + b {
        (1, (z - a) / NG, (z - a) % NG)
    } else {
        (2, z - a - b, 0)
    }
}

/// `snap`: the shader floors the coordinate to a grid of 2^-k (k from the third push constant, as the f32 2^k) before it
/// samples. Gradients stay the unsnapped ones.
fn build_shader(ns: usize, snap: bool) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::ImageGatherBiasLodAMD);
    b.extension("SPV_AMD_texture_gather_bias_lod");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let t_void = b.type_void();
    let t_fn = b.type_function(t_void, []);
    let t_bool = b.type_bool();
    let t_u32 = b.type_int(32, 0);
    let t_f32 = b.type_float(32, None);
    let t_v2f = b.type_vector(t_f32, 2);
    let t_v4f = b.type_vector(t_f32, 4);
    let t_v3u = b.type_vector(t_u32, 3);
    let t_img = b.type_image(t_f32, spirv::Dim::Dim2D, 2, 0, 0, 1, spirv::ImageFormat::Unknown, None);
    let t_smp = b.type_sampler();
    let t_simg = b.type_sampled_image(t_img);
    let cu = |b: &mut Builder, v: u32| b.constant_bit32(t_u32, v);
    let cf = |b: &mut Builder, v: f32| b.constant_bit32(t_f32, v.to_bits());
    let c_one = cu(&mut b, 1);
    let c_ns = cu(&mut b, ns as u32);
    let t_arr_img = b.type_array(t_img, c_one);
    let t_arr_smp = b.type_array(t_smp, c_ns);
    let t_p_arr_img = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_arr_img);
    let t_p_arr_smp = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_arr_smp);
    let t_p_img = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_img);
    let t_p_smp = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_smp);
    let v_imgs = b.variable(t_p_arr_img, None, spirv::StorageClass::UniformConstant, None);
    let v_smps = b.variable(t_p_arr_smp, None, spirv::StorageClass::UniformConstant, None);
    let lit = |v: u32| [Operand::LiteralBit32(v)];
    b.decorate(v_imgs, spirv::Decoration::DescriptorSet, lit(0));
    b.decorate(v_imgs, spirv::Decoration::Binding, lit(0));
    b.decorate(v_smps, spirv::Decoration::DescriptorSet, lit(1));
    b.decorate(v_smps, spirv::Decoration::Binding, lit(0));
    let t_rt = b.type_runtime_array(t_u32);
    b.decorate(t_rt, spirv::Decoration::ArrayStride, lit(4));
    let t_out = b.type_struct([t_rt]);
    b.decorate(t_out, spirv::Decoration::Block, []);
    b.member_decorate(t_out, 0, spirv::Decoration::Offset, lit(0));
    let t_p_out = b.type_pointer(None, spirv::StorageClass::StorageBuffer, t_out);
    let t_p_sb_u32 = b.type_pointer(None, spirv::StorageClass::StorageBuffer, t_u32);
    let v_out = b.variable(t_p_out, None, spirv::StorageClass::StorageBuffer, None);
    b.decorate(v_out, spirv::Decoration::DescriptorSet, lit(0));
    b.decorate(v_out, spirv::Decoration::Binding, lit(1));
    // push constants: width, height
    let t_pc = b.type_struct(if snap { vec![t_u32; 3] } else { vec![t_u32; 2] });
    b.decorate(t_pc, spirv::Decoration::Block, []);
    for i in 0..(if snap { 3u32 } else { 2 }) {
        b.member_decorate(t_pc, i, spirv::Decoration::Offset, lit(i * 4));
    }
    let t_p_pc = b.type_pointer(None, spirv::StorageClass::PushConstant, t_pc);
    let t_p_pc_u32 = b.type_pointer(None, spirv::StorageClass::PushConstant, t_u32);
    let v_pc = b.variable(t_p_pc, None, spirv::StorageClass::PushConstant, None);
    let t_p_in_v3u = b.type_pointer(None, spirv::StorageClass::Input, t_v3u);
    let v_lid = b.variable(t_p_in_v3u, None, spirv::StorageClass::Input, None);
    let v_wid = b.variable(t_p_in_v3u, None, spirv::StorageClass::Input, None);
    b.decorate(v_lid, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::LocalInvocationId)]);
    b.decorate(v_wid, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::WorkgroupId)]);
    // LOD table and gradient table (private)
    let c_nl = cu(&mut b, NL as u32);
    let t_arr_lod = b.type_array(t_f32, c_nl);
    let lod_ids: Vec<u32> = LODS.iter().map(|&l| cf(&mut b, l)).collect();
    let c_lods = b.constant_composite(t_arr_lod, lod_ids);
    let t_p_priv_arr = b.type_pointer(None, spirv::StorageClass::Private, t_arr_lod);
    let t_p_priv_f = b.type_pointer(None, spirv::StorageClass::Private, t_f32);
    let v_lods = b.variable(t_p_priv_arr, None, spirv::StorageClass::Private, Some(c_lods));
    let c_ng = cu(&mut b, NG as u32);
    let t_arr_g = b.type_array(t_v4f, c_ng);
    let g_ids: Vec<u32> = GRADS
        .iter()
        .map(|g| {
            let comps: Vec<u32> = g.iter().map(|&x| cf(&mut b, x)).collect();
            b.constant_composite(t_v4f, comps)
        })
        .collect();
    let c_grads = b.constant_composite(t_arr_g, g_ids);
    let t_p_priv_g = b.type_pointer(None, spirv::StorageClass::Private, t_arr_g);
    let t_p_priv_v4 = b.type_pointer(None, spirv::StorageClass::Private, t_v4f);
    let v_grads = b.variable(t_p_priv_g, None, spirv::StorageClass::Private, Some(c_grads));
    // constants
    let cs: Vec<u32> = (0..4u32).map(|i| cu(&mut b, i)).collect();
    let k: [u32; 4] = [cs[0], cs[1], cs[2], cs[3]];
    let c_u4 = cu(&mut b, 4);
    let c_u64 = cu(&mut b, 64);
    let c_u1023 = cu(&mut b, 1023);
    let c_u10 = cu(&mut b, 10);
    let c_grid = cu(&mut b, GRID as u32);
    let c_a = cu(&mut b, (ns * NL) as u32);
    let c_b = cu(&mut b, (ns * NL + ns * NG) as u32);
    let c_nl_u = cu(&mut b, NL as u32);
    let c_ng_u = cu(&mut b, NG as u32);
    let c_h1 = cu(&mut b, 73856093);
    let c_h2 = cu(&mut b, 19349663);
    let c_f0 = cf(&mut b, 0.0);
    let c_inv = cf(&mut b, 1.0 / 1024.0);
    let c_step = cf(&mut b, 1.5 / 64.0);
    let c_off = cf(&mut b, -0.25);

    let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
    b.begin_block(None).unwrap();
    let lid = b.load(t_v3u, None, v_lid, None, []).unwrap();
    let wid = b.load(t_v3u, None, v_wid, None, []).unwrap();
    let gx = b.composite_extract(t_u32, None, lid, [0]).unwrap();
    let gy = b.composite_extract(t_u32, None, wid, [0]).unwrap();
    let zz = b.composite_extract(t_u32, None, wid, [1]).unwrap();
    let p0 = b.access_chain(t_p_pc_u32, None, v_pc, [cs[0]]).unwrap();
    let pw = b.load(t_u32, None, p0, None, []).unwrap();
    let p1 = b.access_chain(t_p_pc_u32, None, v_pc, [cs[1]]).unwrap();
    let ph = b.load(t_u32, None, p1, None, []).unwrap();
    let wf = b.convert_u_to_f(t_f32, None, pw).unwrap();
    let hf = b.convert_u_to_f(t_f32, None, ph).unwrap();
    let m1 = b.i_mul(t_u32, None, gx, c_h1).unwrap();
    let m2 = b.i_mul(t_u32, None, gy, c_h2).unwrap();
    let h = b.bitwise_xor(t_u32, None, m1, m2).unwrap();
    let frac = |b: &mut Builder, sh: Option<u32>| -> u32 {
        let v = match sh {
            Some(s) => b.shift_right_logical(t_u32, None, h, s).unwrap(),
            None => h,
        };
        let a = b.bitwise_and(t_u32, None, v, c_u1023).unwrap();
        let f = b.convert_u_to_f(t_f32, None, a).unwrap();
        b.f_mul(t_f32, None, f, c_inv).unwrap()
    };
    let fx = frac(&mut b, None);
    let fy = frac(&mut b, Some(c_u10));
    let gxf = b.convert_u_to_f(t_f32, None, gx).unwrap();
    let gyf = b.convert_u_to_f(t_f32, None, gy).unwrap();
    let ux = b.f_add(t_f32, None, gxf, fx).unwrap();
    let ux = b.f_mul(t_f32, None, ux, c_step).unwrap();
    let u = b.f_add(t_f32, None, ux, c_off).unwrap();
    let vy = b.f_add(t_f32, None, gyf, fy).unwrap();
    let vy = b.f_mul(t_f32, None, vy, c_step).unwrap();
    let v = b.f_add(t_f32, None, vy, c_off).unwrap();
    let (u, v) = if snap {
        let p2 = b.access_chain(t_p_pc_u32, None, v_pc, [cs[2]]).unwrap();
        let pk = b.load(t_u32, None, p2, None, []).unwrap();
        let sc = b.bitcast(t_f32, None, pk).unwrap();
        let glsl = b.ext_inst_import("GLSL.std.450");
        let snap1 = |b: &mut Builder, x: u32| -> u32 {
            let m = b.f_mul(t_f32, None, x, sc).unwrap();
            let fl = b.ext_inst(t_f32, None, glsl, 8, [Operand::IdRef(m)]).unwrap(); // Floor
            b.f_div(t_f32, None, fl, sc).unwrap()
        };
        (snap1(&mut b, u), snap1(&mut b, v))
    } else {
        (u, v)
    };
    let coord = b.composite_construct(t_v2f, None, [u, v]).unwrap();
    let zg = b.i_mul(t_u32, None, zz, c_grid).unwrap();
    let ry = b.i_mul(t_u32, None, gy, c_u64).unwrap();
    let cell = b.i_add(t_u32, None, zg, ry).unwrap();
    let cell = b.i_add(t_u32, None, cell, gx).unwrap();
    let base_idx = b.i_mul(t_u32, None, cell, c_u4).unwrap();
    let in_lod = b.u_less_than(t_bool, None, zz, c_a).unwrap();
    let in_grad = b.u_less_than(t_bool, None, zz, c_b).unwrap();

    let store4 = |b: &mut Builder, res: u32| {
        for c in 0..4u32 {
            let e = b.composite_extract(t_f32, None, res, [c]).unwrap();
            let e = b.bitcast(t_u32, None, e).unwrap();
            let idx = b.i_add(t_u32, None, base_idx, k[c as usize]).unwrap();
            let p = b.access_chain(t_p_sb_u32, None, v_out, [k[0], idx]).unwrap();
            b.store(p, e, None, []).unwrap();
        }
    };
    let l_a = b.id();
    let l_else = b.id();
    let l_b = b.id();
    let l_c = b.id();
    let l_minner = b.id();
    let l_mouter = b.id();
    b.selection_merge(l_mouter, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(in_lod, l_a, l_else, []).unwrap();
    // A: explicit LOD
    b.begin_block(Some(l_a)).unwrap();
    {
        let s = b.u_div(t_u32, None, zz, c_nl_u).unwrap();
        let l = b.u_mod(t_u32, None, zz, c_nl_u).unwrap();
        let pl = b.access_chain(t_p_priv_f, None, v_lods, [l]).unwrap();
        let lod = b.load(t_f32, None, pl, None, []).unwrap();
        let pi = b.access_chain(t_p_img, None, v_imgs, [k[0]]).unwrap();
        let im = b.load(t_img, None, pi, None, []).unwrap();
        let ps = b.access_chain(t_p_smp, None, v_smps, [s]).unwrap();
        let sm = b.load(t_smp, None, ps, None, []).unwrap();
        let si = b.sampled_image(t_simg, None, im, sm).unwrap();
        let res = b.image_sample_explicit_lod(t_v4f, None, si, coord, spirv::ImageOperands::LOD, [Operand::IdRef(lod)]).unwrap();
        store4(&mut b, res);
        b.branch(l_mouter).unwrap();
    }
    b.begin_block(Some(l_else)).unwrap();
    b.selection_merge(l_minner, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(in_grad, l_b, l_c, []).unwrap();
    // B: explicit gradients
    b.begin_block(Some(l_b)).unwrap();
    {
        let zr = b.i_sub(t_u32, None, zz, c_a).unwrap();
        let s = b.u_div(t_u32, None, zr, c_ng_u).unwrap();
        let g = b.u_mod(t_u32, None, zr, c_ng_u).unwrap();
        let pg = b.access_chain(t_p_priv_v4, None, v_grads, [g]).unwrap();
        let gv = b.load(t_v4f, None, pg, None, []).unwrap();
        let g0 = b.composite_extract(t_f32, None, gv, [0]).unwrap();
        let g1 = b.composite_extract(t_f32, None, gv, [1]).unwrap();
        let g2 = b.composite_extract(t_f32, None, gv, [2]).unwrap();
        let g3 = b.composite_extract(t_f32, None, gv, [3]).unwrap();
        let dxx = b.f_div(t_f32, None, g0, wf).unwrap();
        let dxy = b.f_div(t_f32, None, g1, hf).unwrap();
        let dyx = b.f_div(t_f32, None, g2, wf).unwrap();
        let dyy = b.f_div(t_f32, None, g3, hf).unwrap();
        let dx = b.composite_construct(t_v2f, None, [dxx, dxy]).unwrap();
        let dy = b.composite_construct(t_v2f, None, [dyx, dyy]).unwrap();
        let pi = b.access_chain(t_p_img, None, v_imgs, [k[0]]).unwrap();
        let im = b.load(t_img, None, pi, None, []).unwrap();
        let ps = b.access_chain(t_p_smp, None, v_smps, [s]).unwrap();
        let sm = b.load(t_smp, None, ps, None, []).unwrap();
        let si = b.sampled_image(t_simg, None, im, sm).unwrap();
        let res = b.image_sample_explicit_lod(t_v4f, None, si, coord, spirv::ImageOperands::GRAD, [Operand::IdRef(dx), Operand::IdRef(dy)]).unwrap();
        store4(&mut b, res);
        b.branch(l_minner).unwrap();
    }
    // C: gather component 0 at LOD 0
    b.begin_block(Some(l_c)).unwrap();
    {
        let s = b.i_sub(t_u32, None, zz, c_b).unwrap();
        let pi = b.access_chain(t_p_img, None, v_imgs, [k[0]]).unwrap();
        let im = b.load(t_img, None, pi, None, []).unwrap();
        let ps = b.access_chain(t_p_smp, None, v_smps, [s]).unwrap();
        let sm = b.load(t_smp, None, ps, None, []).unwrap();
        let si = b.sampled_image(t_simg, None, im, sm).unwrap();
        let res = b.image_gather(t_v4f, None, si, coord, k[0], Some(spirv::ImageOperands::LOD), [Operand::IdRef(c_f0)]).unwrap();
        store4(&mut b, res);
        b.branch(l_minner).unwrap();
    }
    b.begin_block(Some(l_minner)).unwrap();
    b.branch(l_mouter).unwrap();
    b.begin_block(Some(l_mouter)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::GLCompute, f, "main", [v_lid, v_wid, v_imgs, v_smps, v_out, v_pc, v_lods, v_grads]);
    b.execution_mode(f, spirv::ExecutionMode::LocalSize, [64, 1, 1]);
    b.module().assemble()
}

fn words_bytes(a: &[u32]) -> Vec<u8> {
    a.iter().flat_map(|w| w.to_le_bytes()).collect()
}
fn hex4(w: &[u32; 4]) -> String {
    format!("{:08x} {:08x} {:08x} {:08x}", w[0], w[1], w[2], w[3])
}

struct Diff {
    texels: [u64; 3],
    differ: [u64; 3],
    maxd: [f32; 3],
    first: Option<String>,
}

/// Compares the slots of sampler `sa` against those of sampler `sb`, section by section.
fn diff(ns: usize, o: &[u32], sa: usize, sb: usize) -> Diff {
    diff2(ns, o, sa, o, sb)
}

/// Same, with sampler `sa` read from `oa` and sampler `sb` from `ob`.
fn diff2(ns: usize, oa_buf: &[u32], sa: usize, ob_buf: &[u32], sb: usize) -> Diff {
    let mut d = Diff { texels: [0; 3], differ: [0; 3], maxd: [0.0; 3], first: None };
    for za in 0..nz(ns) {
        let (sec, sub, case) = sec_of(ns, za);
        if sub != sa {
            continue;
        }
        // the slot of sampler sb with the same section and case
        let zb = match sec {
            0 => sb * NL + case,
            1 => ns * NL + sb * NG + case,
            _ => ns * NL + ns * NG + sb,
        };
        for cell in 0..GRID {
            let (oa, ob) = ((za * GRID + cell) * 4, (zb * GRID + cell) * 4);
            d.texels[sec] += 1;
            if oa_buf[oa..oa + 4] != ob_buf[ob..ob + 4] {
                d.differ[sec] += 1;
                for c in 0..4 {
                    let m = (f32::from_bits(oa_buf[oa + c]) - f32::from_bits(ob_buf[ob + c])).abs();
                    if m.is_nan() || m > d.maxd[sec] {
                        d.maxd[sec] = m;
                    }
                }
                if d.first.is_none() {
                    let fl = |s: &[u32]| s.iter().map(|w| f32::from_bits(*w)).collect::<Vec<_>>();
                    d.first = Some(format!("{} case {} cell (gx {}, gy {}): {:?} vs {:?}", SECT[sec], case, cell % 64, cell / 64, fl(&oa_buf[oa..oa + 4]), fl(&ob_buf[ob..ob + 4])));
                }
            }
        }
    }
    d
}

/// The raw S# words under test: (name, words). The driver's own samplers are put first at run time.
fn raw_samplers() -> Vec<(&'static str, [u32; 4])> {
    let w1 = 0x00ff_f000;
    vec![
        // title / 4-2 / 1-1 refused draws: 4:1 aniso-linear, z linear, mip linear, trunc_coord 1, border opaque black
        ("G0 game 08007492", [0x0800_7492, w1, 0x0af0_0000, 0x4000_0000]),
        ("G1 G0 trunc_coord 0", [0x0000_7492, w1, 0x0af0_0000, 0x4000_0000]),
        ("G2 G0 z_filter 0", [0x0800_7492, w1, 0x09f0_0000, 0x4000_0000]),
        ("G3 game 08007400 (wrap)", [0x0800_7400, w1, 0x0af0_0000, 0x4000_0000]),
        ("G4 G3 trunc_coord 0", [0x0000_7400, w1, 0x0af0_0000, 0x4000_0000]),
        ("G5 G0 ratio 0 (1:1)", [0x0800_7092, w1, 0x0af0_0000, 0x4000_0000]),
        ("G6 G0 ratio 1 (2:1)", [0x0800_7292, w1, 0x0af0_0000, 0x4000_0000]),
        ("G7 G0 ratio 3 (8:1)", [0x0800_7692, w1, 0x0af0_0000, 0x4000_0000]),
        ("G8 G0 ratio 4 (16:1)", [0x0800_7892, w1, 0x0af0_0000, 0x4000_0000]),
        ("G9 G3 z_filter 0", [0x0800_7400, w1, 0x09f0_0000, 0x4000_0000]),
        // title point samplers
        ("P0 point 08007000", [0x0800_7000, w1, 0x0500_0000, 0x4000_0000]),
        ("P1 P0 trunc_coord 0", [0x0000_7000, w1, 0x0500_0000, 0x4000_0000]),
        ("P2 point clamp 08007092", [0x0800_7092, w1, 0x0500_0000, 0x4000_0000]),
        ("P3 P2 trunc_coord 0", [0x0000_7092, w1, 0x0500_0000, 0x4000_0000]),
        // title bilinear sampler (aniso threshold 6, ratio 0)
        ("B0 bilinear 08060000", [0x0806_0000, w1, 0x0650_0000, 0x4000_0000]),
        ("B1 B0 trunc_coord 0", [0x0006_0000, w1, 0x0650_0000, 0x4000_0000]),
        ("B2 B1 aniso_threshold 0", [0x0000_0000, w1, 0x0650_0000, 0x4000_0000]),
        ("B3 B0 aniso_threshold 0", [0x0800_0000, w1, 0x0650_0000, 0x4000_0000]),
        ("B4 bilinear clamp trunc 0 cmp 7 z 2 mip-point", [0x0000_7092, w1, 0x0650_0000, 0x4000_0000]),
        // G1 (game 4:1 words, trunc_coord 0) with one driver field patched in at a time (field names from the decode table)
        ("G10 G1 + perf_mip_z 8", [0x0000_7492, w1 | 0x0800_0000, 0x0af0_0000, 0x4000_0000]),
        ("G11 G1 + aniso_threshold 1", [0x0001_7492, w1, 0x0af0_0000, 0x4000_0000]),
        ("G12 G1 + aniso_bias 2", [0x0040_7492, w1, 0x0af0_0000, 0x4000_0000]),
        ("G13 G1 z_filter 0", [0x0000_7492, w1, 0x08f0_0000, 0x4000_0000]),
        ("G14 G1 + all four (equals D2 apart from compare_func)", [0x0041_7492, w1 | 0x0800_0000, 0x08f0_0000, 0x4000_0000]),
    ]
}

fn find(names: &[String], p: &str) -> usize {
    names.iter().position(|n| n.split(' ').next() == Some(p)).unwrap_or_else(|| panic!("no sampler {p}"))
}

unsafe fn run() -> R<()> {
    let cx = Ctx::new()?;
    println!("{}", cx.info);
    let dev = &cx.dev;
    let mk2 = |mag: vk::Filter, mip: vk::SamplerMipmapMode, aniso: f32, mode: vk::SamplerAddressMode, bias: f32, min_lod: f32| -> R<vk::Sampler> {
        ve(
            dev.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(mag)
                    .min_filter(mag)
                    .mipmap_mode(mip)
                    .address_mode_u(mode)
                    .address_mode_v(mode)
                    .address_mode_w(mode)
                    .anisotropy_enable(aniso > 1.0)
                    .max_anisotropy(aniso)
                    .mip_lod_bias(bias)
                    .min_lod(min_lod)
                    .max_lod(16.0)
                    .border_color(vk::BorderColor::FLOAT_OPAQUE_BLACK),
                None,
            ),
            "sampler",
        )
    };
    let mk = |mag: vk::Filter, mip: vk::SamplerMipmapMode, aniso: f32, mode: vk::SamplerAddressMode| mk2(mag, mip, aniso, mode, 0.0, 0.0);
    use vk::Filter as F;
    use vk::SamplerAddressMode as A;
    use vk::SamplerMipmapMode as M;
    let drv: Vec<(&str, vk::Sampler)> = vec![
        ("D0 driver linear mip-linear clamp", mk(F::LINEAR, M::LINEAR, 1.0, A::CLAMP_TO_EDGE)?),
        ("D1 driver aniso 2", mk(F::LINEAR, M::LINEAR, 2.0, A::CLAMP_TO_EDGE)?),
        ("D2 driver aniso 4", mk(F::LINEAR, M::LINEAR, 4.0, A::CLAMP_TO_EDGE)?),
        ("D3 driver aniso 8", mk(F::LINEAR, M::LINEAR, 8.0, A::CLAMP_TO_EDGE)?),
        ("D4 driver aniso 16", mk(F::LINEAR, M::LINEAR, 16.0, A::CLAMP_TO_EDGE)?),
        ("D5 driver nearest mip-nearest clamp", mk(F::NEAREST, M::NEAREST, 1.0, A::CLAMP_TO_EDGE)?),
        ("D6 driver aniso 4 repeat", mk(F::LINEAR, M::LINEAR, 4.0, A::REPEAT)?),
        ("D7 driver linear mip-nearest clamp", mk(F::LINEAR, M::NEAREST, 1.0, A::CLAMP_TO_EDGE)?),
    ];
    let mut drv: Vec<(String, vk::Sampler)> = drv.into_iter().map(|(n, s)| (n.to_string(), s)).collect();
    // Q1: more driver samplers (clamp), each with a repeat twin (R<n>) for the wrap checks of Q2
    let q1: [(&str, f32, f32, f32); 8] = [
        ("D8 driver aniso 2.5", 2.5, 0.0, 0.0),
        ("D9 driver aniso 3.0", 3.0, 0.0, 0.0),
        ("D10 driver aniso 3.5", 3.5, 0.0, 0.0),
        ("D11 driver aniso 3.99", 3.99, 0.0, 0.0),
        ("D12 driver aniso 4.5", 4.5, 0.0, 0.0),
        ("D13 driver aniso 7.99", 7.99, 0.0, 0.0),
        ("D14 driver aniso 4 mipLodBias -0.001", 4.0, -0.001, 0.0),
        ("D15 driver aniso 4 minLod 0.001", 4.0, 0.0, 0.001),
    ];
    for (n, a, bias, ml) in q1 {
        drv.push((n.to_string(), mk2(F::LINEAR, M::LINEAR, a, A::CLAMP_TO_EDGE, bias, ml)?));
    }
    for (n, a, bias, ml) in q1 {
        let tok = n.split(' ').next().unwrap();
        drv.push((format!("R{} repeat twin of {tok}", &tok[1..]), mk2(F::LINEAR, M::LINEAR, a, A::REPEAT, bias, ml)?));
    }
    let mut names: Vec<String> = Vec::new();
    let mut sdesc: Vec<[u32; 4]> = Vec::new();
    for (n, s) in &drv {
        names.push(n.clone());
        sdesc.push(cx.sampler_desc(*s)?);
    }
    for (n, w) in raw_samplers() {
        names.push(n.to_string());
        sdesc.push(w);
    }
    let ns = sdesc.len();
    assert!(ns <= NS_MAX);
    for (n, w) in names.iter().zip(sdesc.iter()) {
        println!("sampler {n}: {}", hex4(w));
    }
    let stages = vk::ShaderStageFlags::COMPUTE;
    let l0 = [
        vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stages),
    ];
    let l1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(ns as u32).stage_flags(stages)];
    let sl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l0), None), "dsl0")?;
    let sl1 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l1), None), "dsl1")?;
    let pcr = [vk::PushConstantRange::default().stage_flags(stages).offset(0).size(12)];
    let sls = [sl0, sl1];
    let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None), "pipeline layout")?;
    let mkpipe = |snap: bool| -> R<vk::Pipeline> {
        let code = build_shader(ns, snap);
        let sm = ve(dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None), "shader module")?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(stages).module(sm).name(c"main");
        let ci = [vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(stage).layout(pl)];
        let p = dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None).map_err(|(_, e)| format!("create_compute_pipelines: {e:?}"))?[0];
        dev.destroy_shader_module(sm, None);
        Ok(p)
    };
    let pipe = mkpipe(false)?;
    let pipe_snap = mkpipe(true)?;
    let size0 = align_up(cx.db.get_descriptor_set_layout_size(sl0), cx.desc_align);
    let off_img = cx.db.get_descriptor_set_layout_binding_offset(sl0, 0);
    let off_sbuf = cx.db.get_descriptor_set_layout_binding_offset(sl0, 1);
    let size1 = align_up(cx.db.get_descriptor_set_layout_size(sl1), cx.desc_align);
    let off_samp = cx.db.get_descriptor_set_layout_binding_offset(sl1, 0);
    let res_buf = cx.buf(size0.max(4096), vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?;
    let samp_buf = cx.buf(size1.max(4096), vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT, true)?;
    let out_buf = cx.buf((nz(ns) * GRID * 16) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
    for (i, w) in sdesc.iter().enumerate() {
        for j in 0..4 {
            std::ptr::copy_nonoverlapping(w[j].to_le_bytes().as_ptr(), samp_buf.ptr.add(off_samp as usize + i * 16 + j * 4), 4);
        }
    }
    let ai = vk::DescriptorAddressInfoEXT::default().address(out_buf.addr).range(out_buf.size).format(vk::Format::UNDEFINED);
    let gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER).data(vk::DescriptorDataEXT { p_storage_buffer: &ai });
    let mut sb = vec![0u8; cx.sz_sbuf];
    cx.db.get_descriptor(&gi, &mut sb);
    std::ptr::copy_nonoverlapping(sb.as_ptr(), res_buf.ptr.add(off_sbuf as usize), sb.len());
    let samp_snapshot: Vec<u8> = std::slice::from_raw_parts(samp_buf.ptr, size1 as usize).to_vec();

    // pairs to compare: (a, b, what it answers)
    let pairs: Vec<(&str, &str, &str)> = vec![
        ("G0", "G1", "trunc_coord 1 vs 0, 4:1 aniso-linear"),
        ("G3", "G4", "trunc_coord 1 vs 0, 4:1 aniso-linear wrap"),
        ("G0", "G2", "z_filter 2 vs 0, 4:1 aniso-linear"),
        ("G0", "D2", "game 4:1 S# vs driver aniso 4 sampler"),
        ("G1", "D2", "game 4:1 S# (trunc 0) vs driver aniso 4"),
        ("G3", "D6", "game 4:1 wrap S# vs driver aniso 4 repeat"),
        ("G5", "D0", "game aniso-linear ratio 1:1 vs driver linear"),
        ("G6", "D1", "game 2:1 vs driver aniso 2"),
        ("G7", "D3", "game 8:1 vs driver aniso 8"),
        ("G8", "D4", "game 16:1 vs driver aniso 16"),
        ("G3", "G9", "z_filter 2 vs 0, 4:1 aniso-linear wrap"),
        ("P2", "D5", "game point clamp (trunc 1, compare func 7) vs driver nearest"),
        ("B4", "D7", "game bilinear clamp mip-point (trunc 0, compare func 7, z_filter 2) vs driver linear mip-nearest"),
        // Q1: which patched field closes the G1 vs D2 explicit-LOD difference
        ("G10", "G1", "G1 + perf_mip_z 8 vs G1"),
        ("G11", "G1", "G1 + aniso_threshold 1 vs G1"),
        ("G12", "G1", "G1 + aniso_bias 2 vs G1"),
        ("G13", "G1", "G1 z_filter 0 vs G1"),
        ("G14", "G1", "G1 + all four vs G1"),
        ("G10", "D2", "G1 + perf_mip_z 8 vs driver aniso 4"),
        ("G11", "D2", "G1 + aniso_threshold 1 vs driver aniso 4"),
        ("G12", "D2", "G1 + aniso_bias 2 vs driver aniso 4"),
        ("G13", "D2", "G1 z_filter 0 vs driver aniso 4"),
        ("G14", "D2", "G1 + all four vs driver aniso 4"),
        ("G1", "D8", "G1 vs driver aniso 2.5"),
        ("G1", "D9", "G1 vs driver aniso 3.0"),
        ("G1", "D10", "G1 vs driver aniso 3.5"),
        ("G1", "D11", "G1 vs driver aniso 3.99"),
        ("G1", "D12", "G1 vs driver aniso 4.5"),
        ("G1", "D13", "G1 vs driver aniso 7.99"),
        ("G1", "D14", "G1 vs driver aniso 4 mipLodBias -0.001"),
        ("G1", "D15", "G1 vs driver aniso 4 minLod 0.001"),
        ("D2", "D14", "driver aniso 4 bias 0 vs -0.001"),
        ("D2", "D15", "driver aniso 4 minLod 0 vs 0.001"),
        ("G4", "D6", "G3 trunc 0 (wrap) vs driver aniso 4 repeat"),
        ("G4", "R8", "G4 vs repeat twin aniso 2.5"),
        ("G4", "R9", "G4 vs repeat twin aniso 3.0"),
        ("G4", "R10", "G4 vs repeat twin aniso 3.5"),
        ("G4", "R11", "G4 vs repeat twin aniso 3.99"),
        ("G4", "R12", "G4 vs repeat twin aniso 4.5"),
        ("G4", "R13", "G4 vs repeat twin aniso 7.99"),
        ("G4", "R14", "G4 vs repeat twin aniso 4 bias -0.001"),
        ("G4", "R15", "G4 vs repeat twin aniso 4 minLod 0.001"),
        ("P0", "P1", "trunc_coord 1 vs 0, point"),
        ("P2", "P3", "trunc_coord 1 vs 0, point clamp"),
        ("B0", "B1", "trunc_coord 1 vs 0, bilinear mip point"),
        ("B0", "B3", "aniso_threshold 6 vs 0 with trunc 1, bilinear ratio 0"),
        ("B1", "B2", "aniso_threshold 6 vs 0 with trunc 0, bilinear ratio 0"),
    ];

    let g1 = find(&names, "G1");
    let g0i = find(&names, "G0");
    let g3i = find(&names, "G3");
    let mut q1tot: Vec<[u64; 3]> = vec![[0; 3]; ns]; // per sampler: differing vs G1, summed over all formats
    // Q2 state: candidate sampler -> (wrap twin, per k: [clamp lod, clamp grad, clamp gather, wrap lod, wrap grad, wrap gather])
    let mut cands: Vec<(usize, Option<usize>)> = Vec::new();
    let mut q2tot: Vec<Vec<[u64; 6]>> = Vec::new();
    for pass in 0..2 {
        if pass == 1 {
            for c in 0..ns {
                let tok = names[c].split(' ').next().unwrap().to_string();
                if !tok.starts_with('D') || tok == "D6" {
                    continue;
                }
                println!("Q1 {}: differing vs G1 over all formats: sample-lod {}, sample-grad {}, gather {}", names[c], q1tot[c][0], q1tot[c][1], q1tot[c][2]);
                if q1tot[c] == [0; 3] {
                    let twin = if tok == "D2" { Some(find(&names, "D6")) } else { names.iter().position(|n| n.split(' ').next() == Some(&format!("R{}", &tok[1..]))) };
                    cands.push((c, twin));
                    q2tot.push(vec![[0; 6]; 17]);
                }
            }
            if cands.is_empty() {
                println!("Q1 result: no driver sampler equals G1 on all sections and all formats; Q2 not run (the 4:1 aniso-linear refusal is final for the Vulkan path)");
                break;
            }
            println!("Q1 result: driver samplers equal to G1 on all sections: {:?}; Q2 runs", cands.iter().map(|c| names[c.0].clone()).collect::<Vec<_>>());
        }
    for tx in texes() {
        let extent = vk::Extent3D { width: tx.w, height: tx.h, depth: 1 };
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        if tx.color_attach {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        let img = ve(
            dev.create_image(
                &vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(tx.fmt).extent(extent).mip_levels(tx.mips).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            ),
            &format!("create_image {}", tx.name),
        )?;
        let rq = dev.get_image_memory_requirements(img);
        let mt = cx.mem_type(rq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
        let imem = ve(dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(mt), None), "alloc image")?;
        ve(dev.bind_image_memory(img, imem, 0), "bind image")?;
        let view = ve(
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(tx.fmt).subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: tx.mips, base_array_layer: 0, layer_count: 1 }),
                None,
            ),
            "view",
        )?;
        let (bytes, regs) = fill(&tx);
        let stg = cx.buf(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, false)?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), stg.ptr, bytes.len());
        let full_range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: tx.mips, base_array_layer: 0, layer_count: 1 };
        cx.submit(|cb| {
            let b1 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(full_range).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &b1);
            dev.cmd_copy_buffer_to_image(cb, stg.buf, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regs);
            let b2 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(full_range).old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &b2);
        })?;
        cx.free_buf(stg);
        let dimg = cx.image_desc(view)?;
        println!("{}: driver T# {}", tx.name, dimg.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" "));
        for j in 0..8 {
            std::ptr::copy_nonoverlapping(dimg[j].to_le_bytes().as_ptr(), res_buf.ptr.add(off_img as usize + j * 4), 4);
        }
        let disp = |pp: vk::Pipeline, kk: u32| -> R<()> {
        std::ptr::write_bytes(out_buf.ptr, 0xA5, out_buf.size as usize);
        cx.submit(|cb| {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pp);
            let bi = [
                vk::DescriptorBufferBindingInfoEXT::default().address(res_buf.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                vk::DescriptorBufferBindingInfoEXT::default().address(samp_buf.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
            ];
            cx.db.cmd_bind_descriptor_buffers(cb, &bi);
            cx.db.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[0, 1], &[0, 0]);
            let pc: [u32; 3] = [tx.w, tx.h, if kk == 0 { 0 } else { 2f32.powi(kk as i32).to_bits() }];
            dev.cmd_push_constants(cb, pl, stages, 0, &words_bytes(&pc));
            dev.cmd_dispatch(cb, 64, nz(ns) as u32, 1);
        })
        };
        disp(pipe, 0)?;
        let readback_ok = std::slice::from_raw_parts(samp_buf.ptr, size1 as usize) == &samp_snapshot[..];
        let o: &[u32] = std::slice::from_raw_parts(out_buf.ptr as *const u32, nz(ns) * GRID * 4);
        if pass == 1 {
            let ref_o: Vec<u32> = o.to_vec();
            for k in 8..=24u32 {
                disp(pipe_snap, k)?;
                let os: &[u32] = std::slice::from_raw_parts(out_buf.ptr as *const u32, nz(ns) * GRID * 4);
                for (ci, (c, twin)) in cands.iter().enumerate() {
                    let dc = diff2(ns, os, *c, &ref_o, g0i);
                    let dw = twin.map(|w| diff2(ns, os, w, &ref_o, g3i));
                    let t = &mut q2tot[ci][(k - 8) as usize];
                    for j in 0..3 {
                        t[j] += dc.differ[j];
                        if let Some(dw) = &dw {
                            t[3 + j] += dw.differ[j];
                        }
                    }
                    println!(
                        "  Q2 {} k={k}: snapped {} vs G0 differing sample-lod {}/{}, sample-grad {}/{}, gather {}/{}{}",
                        tx.name, names[*c], dc.differ[0], dc.texels[0], dc.differ[1], dc.texels[1], dc.differ[2], dc.texels[2],
                        dw.map(|d| format!("; snapped wrap twin vs G3 sample-lod {}/{}, sample-grad {}/{}, gather {}/{}", d.differ[0], d.texels[0], d.differ[1], d.texels[1], d.differ[2], d.texels[2])).unwrap_or_else(|| "; no wrap twin".to_string())
                    );
                }
            }
            println!("{} (sampler descriptor buffer unchanged after the Q2 dispatches: {})", tx.name, std::slice::from_raw_parts(samp_buf.ptr, size1 as usize) == &samp_snapshot[..]);
        } else {
        println!("{} (sampler descriptor buffer unchanged after the dispatch: {})", tx.name, readback_ok);
        for c in 0..ns {
            let d = diff(ns, o, g1, c);
            for j in 0..3 {
                q1tot[c][j] += d.differ[j];
            }
        }
        for (a, b, what) in &pairs {
            let (ia, ib) = (find(&names, a), find(&names, b));
            let d = diff(ns, o, ia, ib);
            let per = |sec: usize| -> u64 { [NL, NG, 1][sec] as u64 * GRID as u64 };
            println!(
                "  {a} vs {b} [{what}]: differing results sample-lod {}/{} (max |d| {:e}), sample-grad {}/{} (max |d| {:e}), gather {}/{} (max |d| {:e}){}",
                d.differ[0], per(0), d.maxd[0], d.differ[1], per(1), d.maxd[1], d.differ[2], per(2), d.maxd[2],
                d.first.as_ref().map(|f| format!(" first: {f}")).unwrap_or_default()
            );
        }
        }
        dev.destroy_image_view(view, None);
        dev.destroy_image(img, None);
        dev.free_memory(imem, None);
    }
    }
    for (ci, (c, twin)) in cands.iter().enumerate() {
        for k in 8..=24u32 {
            let t = q2tot[ci][(k - 8) as usize];
            // a k counts only if lod and grad are 0 on clamp (G0) and on wrap (G3), over all formats
            let counts = twin.is_some() && t[0] == 0 && t[1] == 0 && t[3] == 0 && t[4] == 0;
            println!("Q2 total {} k={k}: clamp lod {} grad {} gather {}; wrap lod {} grad {} gather {}; counts: {counts}", names[*c], t[0], t[1], t[2], t[3], t[4], t[5]);
        }
    }
    for (_, s) in drv {
        dev.destroy_sampler(s, None);
    }
    dev.destroy_pipeline(pipe, None);
    dev.destroy_pipeline(pipe_snap, None);
    dev.destroy_pipeline_layout(pl, None);
    dev.destroy_descriptor_set_layout(sl0, None);
    dev.destroy_descriptor_set_layout(sl1, None);
    cx.free_buf(res_buf);
    cx.free_buf(samp_buf);
    cx.free_buf(out_buf);
    dev.destroy_command_pool(cx.pool, None);
    dev.destroy_device(None);
    cx.inst.destroy_instance(None);
    Ok(())
}

#[test]
#[ignore]
fn sampler_probe() {
    if let Err(e) = unsafe { run() } {
        panic!("sampler probe failed: {e}");
    }
}

struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
    addr: u64,
}

struct Ctx {
    _entry: ash::Entry,
    inst: ash::Instance,
    dev: ash::Device,
    q: vk::Queue,
    db: ash::ext::descriptor_buffer::Device,
    mp: vk::PhysicalDeviceMemoryProperties,
    desc_align: u64,
    sz_img: usize,
    sz_samp: usize,
    sz_sbuf: usize,
    info: String,
    pool: vk::CommandPool,
}

type R<T> = Result<T, String>;
fn ve<T>(r: ash::prelude::VkResult<T>, what: &str) -> R<T> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

impl Ctx {
    unsafe fn new() -> R<Ctx> {
        Self::new_for(0, false, false)
    }
    /// `which` 0: the AMD chip 1002:164E with VK_EXT_descriptor_buffer (default); 1: the NVIDIA RTX 4090 10de:2684 (no extension,
    /// classic descriptor sets only). `aniso` enables samplerAnisotropy, `dynr` enables dynamicRendering (both only when the job needs them).
    unsafe fn new_for(which: u8, aniso: bool, dynr: bool) -> R<Ctx> {
        let (want_v, want_d) = if which == 1 { (0x10DE, 0x2684) } else { (0x1002, 0x164E) };
        let entry = ve(ash::Entry::load().map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED), "load")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let inst = ve(entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None), "create_instance")?;
        let pds = ve(inst.enumerate_physical_devices(), "enumerate")?;
        let mut pick = None;
        for &pd in &pds {
            let p = inst.get_physical_device_properties(pd);
            if p.vendor_id == want_v && p.device_id == want_d {
                pick = Some((pd, p));
            }
        }
        let (pd, props) = pick.ok_or(format!("no device {want_v:04x}:{want_d:04x}"))?;
        let mut dbp = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
        if which == 0 {
            p2 = p2.push_next(&mut dbp);
        }
        inst.get_physical_device_properties2(pd, &mut p2);
        let mut dbf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
        if which == 0 {
            f2 = f2.push_next(&mut dbf);
        }
        inst.get_physical_device_features2(pd, &mut f2);
        if which == 0 && (dbf.descriptor_buffer == 0 || f12.buffer_device_address == 0) {
            return Err("descriptorBuffer or bufferDeviceAddress missing".into());
        }
        if which == 1 && f12.buffer_device_address == 0 {
            return Err("bufferDeviceAddress missing".into());
        }
        let exts = ve(inst.enumerate_device_extension_properties(pd), "dev exts")?;
        let has = |n: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str().map(|x| x == n).unwrap_or(false));
        if which == 0 && (!has(ash::ext::descriptor_buffer::NAME) || !has(c"VK_AMD_texture_gather_bias_lod")) {
            return Err("extension missing".into());
        }
        let qf = inst.get_physical_device_queue_family_properties(pd).iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER)).ok_or("no queue")? as u32;
        let pri = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&pri)];
        let mut en_db = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        let mut en12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut en13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let feats = vk::PhysicalDeviceFeatures::default().texture_compression_bc(true).shader_sampled_image_array_dynamic_indexing(true).sampler_anisotropy(aniso);
        let mut en2 = vk::PhysicalDeviceFeatures2::default().features(feats).push_next(&mut en12);
        if which == 0 {
            en2 = en2.push_next(&mut en_db);
        }
        if dynr {
            en2 = en2.push_next(&mut en13);
        }
        let names: Vec<*const std::ffi::c_char> = if which == 0 { vec![ash::ext::descriptor_buffer::NAME.as_ptr(), c"VK_AMD_texture_gather_bias_lod".as_ptr()] } else { vec![] };
        let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&names).push_next(&mut en2);
        let dev = ve(inst.create_device(pd, &dci, None), "create_device")?;
        let q = dev.get_device_queue(qf, 0);
        let db = ash::ext::descriptor_buffer::Device::new(&inst, &dev);
        let mp = inst.get_physical_device_memory_properties(pd);
        let pool = ve(dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None), "pool")?;
        let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        let dname = std::ffi::CStr::from_ptr(drv.driver_info.as_ptr()).to_string_lossy().into_owned();
        let info = if which == 1 {
            format!("device {name} {:04x}:{:04x}, Vulkan {}.{}.{}, driver {} ({}), classic descriptor sets (no descriptor buffer)", props.vendor_id, props.device_id, vk::api_version_major(props.api_version), vk::api_version_minor(props.api_version), vk::api_version_patch(props.api_version), props.driver_version, dname)
        } else { format!(
            "device {name} {:04x}:{:04x}, Vulkan {}.{}.{}, driver {} ({}), VK_EXT_descriptor_buffer: descriptorBuffer=1 sampledImage={} sampler={} storageBuffer={} offsetAlign={} captureReplay={}",
            props.vendor_id,
            props.device_id,
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version),
            props.driver_version,
            dname,
            dbp.sampled_image_descriptor_size,
            dbp.sampler_descriptor_size,
            dbp.storage_buffer_descriptor_size,
            dbp.descriptor_buffer_offset_alignment,
            dbf.descriptor_buffer_capture_replay
        ) };
        Ok(Ctx {
            _entry: entry,
            inst,
            dev,
            q,
            db,
            mp,
            desc_align: dbp.descriptor_buffer_offset_alignment.max(1),
            sz_img: dbp.sampled_image_descriptor_size,
            sz_samp: dbp.sampler_descriptor_size,
            sz_sbuf: dbp.storage_buffer_descriptor_size,
            info,
            pool,
        })
    }

    fn mem_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mp.memory_type_count).find(|&i| bits & (1 << i) != 0 && self.mp.memory_types[i as usize].property_flags.contains(want))
    }
    fn host_type(&self, bits: u32) -> R<u32> {
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        self.mem_type(bits, hv | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| self.mem_type(bits, hv)).ok_or_else(|| "no host memory type".to_string())
    }

    unsafe fn buf(&self, size: u64, usage: vk::BufferUsageFlags, bda: bool) -> R<Buf> {
        let usage = if bda { usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS } else { usage };
        let buf = ve(self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None), "create_buffer")?;
        let rq = self.dev.get_buffer_memory_requirements(buf);
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut ai = vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(self.host_type(rq.memory_type_bits)?);
        if bda {
            ai = ai.push_next(&mut fl);
        }
        let mem = ve(self.dev.allocate_memory(&ai, None), "allocate_memory")?;
        ve(self.dev.bind_buffer_memory(buf, mem, 0), "bind")?;
        let ptr = ve(self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()), "map")? as *mut u8;
        std::ptr::write_bytes(ptr, 0, size as usize);
        let addr = if bda { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } else { 0 };
        Ok(Buf { buf, mem, ptr, size, addr })
    }
    unsafe fn free_buf(&self, b: Buf) {
        self.dev.destroy_buffer(b.buf, None);
        self.dev.free_memory(b.mem, None);
    }

    unsafe fn submit(&self, f: impl FnOnce(vk::CommandBuffer)) -> R<()> {
        let cb = ve(self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)), "alloc cb")?[0];
        ve(self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)), "begin")?;
        f(cb);
        ve(self.dev.end_command_buffer(cb), "end")?;
        let cbs = [cb];
        ve(self.dev.queue_submit(self.q, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()), "queue_submit")?;
        ve(self.dev.queue_wait_idle(self.q), "queue_wait_idle")?;
        self.dev.free_command_buffers(self.pool, &cbs);
        Ok(())
    }

    unsafe fn image_desc(&self, view: vk::ImageView) -> R<[u32; 8]> {
        if self.sz_img != 32 {
            return Err(format!("sampled image descriptor is {} bytes, not 32", self.sz_img));
        }
        let ii = vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLED_IMAGE).data(vk::DescriptorDataEXT { p_sampled_image: &ii });
        let mut o = [0u8; 32];
        self.db.get_descriptor(&gi, &mut o);
        let mut w = [0u32; 8];
        for i in 0..8 {
            w[i] = u32::from_le_bytes(o[i * 4..i * 4 + 4].try_into().unwrap());
        }
        Ok(w)
    }
    unsafe fn sampler_desc(&self, s: vk::Sampler) -> R<[u32; 4]> {
        if self.sz_samp != 16 {
            return Err(format!("sampler descriptor is {} bytes, not 16", self.sz_samp));
        }
        let gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER).data(vk::DescriptorDataEXT { p_sampler: &s });
        let mut o = [0u8; 16];
        self.db.get_descriptor(&gi, &mut o);
        let mut w = [0u32; 4];
        for i in 0..4 {
            w[i] = u32::from_le_bytes(o[i * 4..i * 4 + 4].try_into().unwrap());
        }
        Ok(w)
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) / a * a
}

// ------------------------------------------------------------------------------------------------------------
// Exact-emulation job runner (test only). `SPE_JOB=<dir> [SPE_DEV=amd|nv] cargo test --release -p dsport sampler_exact_job -- --ignored --nocapture`
// reads `<dir>/job.txt`. SPE_DEV picks the card: amd (default) = the AMD chip 1002:164E with the raw S# words in the descriptor buffer;
// nv = the NVIDIA RTX 4090 10de:2684, which only runs the `*m` lines (an ordinary VkSampler made from the S# words, `map_sampler`).
//   tex <id> <fmt> <w> <h> <layers> <mips> <datafile>      fmt: r32f | rgba8srgb | rgba8unorm | rgba16f | rg8unorm | b10g11r11 | bc5; the data file holds
//                                                           every mip (mip-major, layer-major, row-major) as raw texel (bc5: block) bytes
//   dispatch  <tex id> <s0> <s1> <s2> <s3> <qfile> <ofile>  raw S# words in hex (AMD only); <qfile> holds records of 12 u32:
//                                                           [u, v, layer, mode, lod, dxx, dxy, dyx, dyy, level, 0, 0] (f32 bits; mode 0 sample
//                                                           with explicit lod, 1 sample with gradients, 2 fetch with the raw bits of u, v, layer as
//                                                           integers and `level` as the mip); <ofile> is created (never overwritten) with 4 u32
//                                                           per record: the f32 bits of the result.
//   dispatchm <tex id> <s0..s3> <qfile> <ofile>             the same queries through the mapped VkSampler (either card)
//   fragr / fragm <tex id> <s0..s3> <qfile> <ofile>         fragment-shader path, implicit LOD: one record = one 64x64 tile; pixel (x, y) samples
//                                                           u = (u0 + x*dxx + y*dyx)/w, v = (v0 + x*dxy + y*dyy)/h (texel units of the base level,
//                                                           records [u0, v0, layer, 0, 0, dxx, dxy, dyx, dyy, 0, 0, 0]); output 64*64*4 f32 per tile.
//                                                           fragr = raw words (AMD), fragm = mapped VkSampler
//   cmp <label> <srgb|lin> <w> <h> <q|f> <qfile> <oA> <oB>  bit-exact comparison of two result files, with counts
// In the raw lines every sampler is the raw words in the sampler descriptor buffer; the image descriptor is the driver's own (vkGetDescriptorEXT).
mod exact {
    use super::*;

    const GROUP: u32 = 64;
    const CHUNK: usize = 1 << 21;

    fn build(sample_only: bool) -> Vec<u32> {
        let _ = sample_only;
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(spirv::Capability::Shader);
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let t_void = b.type_void();
        let t_fn = b.type_function(t_void, []);
        let t_bool = b.type_bool();
        let t_u32 = b.type_int(32, 0);
        let t_i32 = b.type_int(32, 1);
        let t_f32 = b.type_float(32, None);
        let t_v2f = b.type_vector(t_f32, 2);
        let t_v3f = b.type_vector(t_f32, 3);
        let t_v4f = b.type_vector(t_f32, 4);
        let t_v3i = b.type_vector(t_i32, 3);
        let t_v3u = b.type_vector(t_u32, 3);
        let t_img = b.type_image(t_f32, spirv::Dim::Dim2D, 2, 1, 0, 1, spirv::ImageFormat::Unknown, None);
        let t_smp = b.type_sampler();
        let t_simg = b.type_sampled_image(t_img);
        let cu = |b: &mut Builder, v: u32| b.constant_bit32(t_u32, v);
        let c_one = cu(&mut b, 1);
        let t_p_img = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_img);
        let t_p_smp = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_smp);
        let _ = c_one;
        let v_img = b.variable(t_p_img, None, spirv::StorageClass::UniformConstant, None);
        let v_smp = b.variable(t_p_smp, None, spirv::StorageClass::UniformConstant, None);
        let lit = |v: u32| [Operand::LiteralBit32(v)];
        b.decorate(v_img, spirv::Decoration::DescriptorSet, lit(0));
        b.decorate(v_img, spirv::Decoration::Binding, lit(0));
        b.decorate(v_smp, spirv::Decoration::DescriptorSet, lit(1));
        b.decorate(v_smp, spirv::Decoration::Binding, lit(0));
        let t_rt = b.type_runtime_array(t_u32);
        b.decorate(t_rt, spirv::Decoration::ArrayStride, lit(4));
        let t_buf = b.type_struct([t_rt]);
        b.decorate(t_buf, spirv::Decoration::Block, []);
        b.member_decorate(t_buf, 0, spirv::Decoration::Offset, lit(0));
        let t_p_buf = b.type_pointer(None, spirv::StorageClass::StorageBuffer, t_buf);
        let t_p_sb_u32 = b.type_pointer(None, spirv::StorageClass::StorageBuffer, t_u32);
        let v_in = b.variable(t_p_buf, None, spirv::StorageClass::StorageBuffer, None);
        b.decorate(v_in, spirv::Decoration::DescriptorSet, lit(0));
        b.decorate(v_in, spirv::Decoration::Binding, lit(1));
        let v_out = b.variable(t_p_buf, None, spirv::StorageClass::StorageBuffer, None);
        b.decorate(v_out, spirv::Decoration::DescriptorSet, lit(0));
        b.decorate(v_out, spirv::Decoration::Binding, lit(2));
        let t_pc = b.type_struct([t_u32, t_u32]);
        b.decorate(t_pc, spirv::Decoration::Block, []);
        b.member_decorate(t_pc, 0, spirv::Decoration::Offset, lit(0));
        b.member_decorate(t_pc, 1, spirv::Decoration::Offset, lit(4));
        let t_p_pc = b.type_pointer(None, spirv::StorageClass::PushConstant, t_pc);
        let t_p_pc_u32 = b.type_pointer(None, spirv::StorageClass::PushConstant, t_u32);
        let v_pc = b.variable(t_p_pc, None, spirv::StorageClass::PushConstant, None);
        let t_p_in_v3u = b.type_pointer(None, spirv::StorageClass::Input, t_v3u);
        let v_lid = b.variable(t_p_in_v3u, None, spirv::StorageClass::Input, None);
        let v_wid = b.variable(t_p_in_v3u, None, spirv::StorageClass::Input, None);
        b.decorate(v_lid, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::LocalInvocationId)]);
        b.decorate(v_wid, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::WorkgroupId)]);
        let k: Vec<u32> = (0..13u32).map(|i| cu(&mut b, i)).collect();
        let c_group = cu(&mut b, GROUP);

        let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
        b.begin_block(None).unwrap();
        let lid = b.load(t_v3u, None, v_lid, None, []).unwrap();
        let wid = b.load(t_v3u, None, v_wid, None, []).unwrap();
        let lx = b.composite_extract(t_u32, None, lid, [0]).unwrap();
        let wx = b.composite_extract(t_u32, None, wid, [0]).unwrap();
        let p0 = b.access_chain(t_p_pc_u32, None, v_pc, [k[0]]).unwrap();
        let base = b.load(t_u32, None, p0, None, []).unwrap();
        let p1 = b.access_chain(t_p_pc_u32, None, v_pc, [k[1]]).unwrap();
        let count = b.load(t_u32, None, p1, None, []).unwrap();
        let g = b.i_mul(t_u32, None, wx, c_group).unwrap();
        let g = b.i_add(t_u32, None, g, lx).unwrap();
        let live = b.u_less_than(t_bool, None, g, count).unwrap();
        let l_body = b.id();
        let l_end = b.id();
        b.selection_merge(l_end, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(live, l_body, l_end, []).unwrap();
        b.begin_block(Some(l_body)).unwrap();
        let q = b.i_add(t_u32, None, g, base).unwrap();
        let c12 = cu(&mut b, 12);
        let c4 = cu(&mut b, 4);
        let rec = b.i_mul(t_u32, None, q, c12).unwrap();
        let rd = |b: &mut Builder, i: usize| -> u32 {
            let ci = cu(b, i as u32);
            let ix = b.i_add(t_u32, None, rec, ci).unwrap();
            let p = b.access_chain(t_p_sb_u32, None, v_in, [k[0], ix]).unwrap();
            b.load(t_u32, None, p, None, []).unwrap()
        };
        let rf = |b: &mut Builder, i: usize| -> u32 {
            let w = rd(b, i);
            b.bitcast(t_f32, None, w).unwrap()
        };
        let u = rf(&mut b, 0);
        let v = rf(&mut b, 1);
        let ly = rf(&mut b, 2);
        let mode = rd(&mut b, 3);
        let lod = rf(&mut b, 4);
        let dxx = rf(&mut b, 5);
        let dxy = rf(&mut b, 6);
        let dyx = rf(&mut b, 7);
        let dyy = rf(&mut b, 8);
        let lvl = rd(&mut b, 9);
        let ui = rd(&mut b, 0);
        let vi = rd(&mut b, 1);
        let li = rd(&mut b, 2);
        let coord = b.composite_construct(t_v3f, None, [u, v, ly]).unwrap();
        let icoord = {
            let a = b.bitcast(t_i32, None, ui).unwrap();
            let bb = b.bitcast(t_i32, None, vi).unwrap();
            let c = b.bitcast(t_i32, None, li).unwrap();
            b.composite_construct(t_v3i, None, [a, bb, c]).unwrap()
        };
        let lvl_i = b.bitcast(t_i32, None, lvl).unwrap();
        let dx = b.composite_construct(t_v2f, None, [dxx, dxy]).unwrap();
        let dy = b.composite_construct(t_v2f, None, [dyx, dyy]).unwrap();
        let obase = b.i_mul(t_u32, None, q, c4).unwrap();
        let store4 = |b: &mut Builder, res: u32| {
            for c in 0..4u32 {
                let e = b.composite_extract(t_f32, None, res, [c]).unwrap();
                let e = b.bitcast(t_u32, None, e).unwrap();
                let idx = b.i_add(t_u32, None, obase, k[c as usize]).unwrap();
                let p = b.access_chain(t_p_sb_u32, None, v_out, [k[0], idx]).unwrap();
                b.store(p, e, None, []).unwrap();
            }
        };
        let is0 = b.i_equal(t_bool, None, mode, k[0]).unwrap();
        let is1 = b.i_equal(t_bool, None, mode, k[1]).unwrap();
        let (l_a, l_else, l_b, l_c, l_minner, l_mouter) = (b.id(), b.id(), b.id(), b.id(), b.id(), b.id());
        b.selection_merge(l_mouter, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(is0, l_a, l_else, []).unwrap();
        b.begin_block(Some(l_a)).unwrap();
        {
            let im = b.load(t_img, None, v_img, None, []).unwrap();
            let sm = b.load(t_smp, None, v_smp, None, []).unwrap();
            let si = b.sampled_image(t_simg, None, im, sm).unwrap();
            let res = b.image_sample_explicit_lod(t_v4f, None, si, coord, spirv::ImageOperands::LOD, [Operand::IdRef(lod)]).unwrap();
            store4(&mut b, res);
            b.branch(l_mouter).unwrap();
        }
        b.begin_block(Some(l_else)).unwrap();
        b.selection_merge(l_minner, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(is1, l_b, l_c, []).unwrap();
        b.begin_block(Some(l_b)).unwrap();
        {
            let im = b.load(t_img, None, v_img, None, []).unwrap();
            let sm = b.load(t_smp, None, v_smp, None, []).unwrap();
            let si = b.sampled_image(t_simg, None, im, sm).unwrap();
            let res = b.image_sample_explicit_lod(t_v4f, None, si, coord, spirv::ImageOperands::GRAD, [Operand::IdRef(dx), Operand::IdRef(dy)]).unwrap();
            store4(&mut b, res);
            b.branch(l_minner).unwrap();
        }
        b.begin_block(Some(l_c)).unwrap();
        {
            let im = b.load(t_img, None, v_img, None, []).unwrap();
            let res = b.image_fetch(t_v4f, None, im, icoord, Some(spirv::ImageOperands::LOD), [Operand::IdRef(lvl_i)]).unwrap();
            store4(&mut b, res);
            b.branch(l_minner).unwrap();
        }
        b.begin_block(Some(l_minner)).unwrap();
        b.branch(l_mouter).unwrap();
        b.begin_block(Some(l_mouter)).unwrap();
        b.branch(l_end).unwrap();
        b.begin_block(Some(l_end)).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(spirv::ExecutionModel::GLCompute, f, "main", [v_lid, v_wid, v_img, v_smp, v_in, v_out, v_pc]);
        b.execution_mode(f, spirv::ExecutionMode::LocalSize, [GROUP, 1, 1]);
        b.module().assemble()
    }

    struct TexDef {
        w: u32,
        h: u32,
        layers: u32,
        mips: u32,
    }

    /// (vk format, bytes per texel or block, block edge in texels)
    fn tex_fmt(name: &str) -> R<(vk::Format, usize, u32)> {
        Ok(match name {
            "r32f" => (vk::Format::R32_SFLOAT, 4, 1),
            "rgba8srgb" => (vk::Format::R8G8B8A8_SRGB, 4, 1),
            "rgba8unorm" => (vk::Format::R8G8B8A8_UNORM, 4, 1),
            "rgba16f" => (vk::Format::R16G16B16A16_SFLOAT, 8, 1),
            "rg8unorm" => (vk::Format::R8G8_UNORM, 2, 1),
            "b10g11r11" => (vk::Format::B10G11R11_UFLOAT_PACK32, 4, 1),
            "bc5" => (vk::Format::BC5_UNORM_BLOCK, 16, 4),
            o => return Err(format!("format {o}")),
        })
    }

    // ------------------------------------------------------------------------------------------------------------
    // Raw S# words -> an ordinary VkSampler, using only what Vulkan can express. Field names and bit positions are the
    // Mesa/radv gfx10 SQ_IMG_SAMP_WORD0..3 tables (the same ones `rres_sampler.rs` cites):
    //   word0: CLAMP_X[0:2] CLAMP_Y[3:5] CLAMP_Z[6:8] MAX_ANISO_RATIO[9:11] DEPTH_COMPARE_FUNC[12:14] FORCE_UNNORMALIZED[15]
    //          ANISO_THRESHOLD[16:18] MC_COORD_TRUNC[19] FORCE_DEGAMMA[20] ANISO_BIAS[21:26] TRUNC_COORD[27]
    //          DISABLE_CUBE_WRAP[28] FILTER_MODE[29:30] bit31
    //   word1: MIN_LOD[0:11] MAX_LOD[12:23] PERF_MIP[24:27] PERF_Z[28:31]
    //   word2: LOD_BIAS[0:13] LOD_BIAS_SEC[14:19] XY_MAG_FILTER[20:21] XY_MIN_FILTER[22:23] Z_FILTER[24:25] MIP_FILTER[26:27]
    //          MIP_POINT_PRECLAMP[28] BLEND_ZERO_PRT[29] FILTER_PREC_FIX[30] ANISO_OVERRIDE[31]
    //   word3: BORDER_COLOR_PTR[0:11] BORDER_COLOR_TYPE[30:31]
    // Mapped (Vulkan setting <- S# field):
    //   addressModeU/V/W <- CLAMP_X/Y/Z: 0 REPEAT, 1 MIRRORED_REPEAT, 2 CLAMP_TO_EDGE, 3 MIRROR_CLAMP_TO_EDGE, 6 CLAMP_TO_BORDER
    //   magFilter/minFilter <- XY_MAG/MIN_FILTER bit 0 (0 NEAREST, 1 LINEAR; values 2 and 3 are the aniso classes)
    //   anisotropyEnable, maxAnisotropy <- an aniso-class xy filter, MAX_ANISO_RATIO (0..4 -> 1,2,4,8,16)
    //   mipmapMode <- MIP_FILTER (1 NEAREST, 2 LINEAR; 0 none: maxLod = minLod + 0.25, the Vulkan way)
    //   mipLodBias <- LOD_BIAS (signed, 1/256), minLod/maxLod <- MIN_LOD/MAX_LOD (1/256), borderColor <- BORDER_COLOR_TYPE
    // No Vulkan setting exists for: TRUNC_COORD, PERF_MIP, PERF_Z, ANISO_THRESHOLD, ANISO_BIAS, Z_FILTER (2D images), MC_COORD_TRUNC,
    // FORCE_DEGAMMA, FILTER_MODE (reduction needs an extension), LOD_BIAS_SEC, MIP_POINT_PRECLAMP, BLEND_ZERO_PRT,
    // FILTER_PREC_FIX, ANISO_OVERRIDE. DEPTH_COMPARE_FUNC only acts for depth-compare samples (not used here).
    fn map_sampler(s: [u32; 4]) -> R<(vk::SamplerCreateInfo<'static>, String)> {
        let f = |v: u32, lo: u32, n: u32| (v >> lo) & ((1 << n) - 1);
        let addr = |c: u32| -> R<vk::SamplerAddressMode> {
            Ok(match c {
                0 => vk::SamplerAddressMode::REPEAT,
                1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
                2 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
                3 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
                6 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
                o => return Err(format!("clamp mode {o} has no Vulkan address mode")),
            })
        };
        let (cx_, cy_, cz_) = (f(s[0], 0, 3), f(s[0], 3, 3), f(s[0], 6, 3));
        let ratio = f(s[0], 9, 3);
        let (mag, min) = (f(s[2], 20, 2), f(s[2], 22, 2));
        let mipf = f(s[2], 26, 2);
        let aniso = mag >= 2 || min >= 2;
        let maxa = match ratio {
            0 => 1.0,
            1 => 2.0,
            2 => 4.0,
            3 => 8.0,
            4 => 16.0,
            o => return Err(format!("aniso ratio {o}")),
        };
        let bias = ((f(s[2], 0, 14) << 18) as i32) >> 18;
        let (min_lod, max_lod) = (f(s[1], 0, 12) as f32 / 256.0, f(s[1], 12, 12) as f32 / 256.0);
        let max_lod_v = if mipf == 0 { min_lod + 0.25 } else { max_lod };
        let border = match f(s[3], 30, 2) {
            0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            o => return Err(format!("border type {o}")),
        };
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(if mag & 1 != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST })
            .min_filter(if min & 1 != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST })
            .mipmap_mode(if mipf == 2 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .address_mode_u(addr(cx_)?)
            .address_mode_v(addr(cy_)?)
            .address_mode_w(addr(cz_)?)
            .mip_lod_bias(bias as f32 / 256.0)
            .anisotropy_enable(aniso && ratio > 0)
            .max_anisotropy(maxa)
            .compare_enable(false)
            .min_lod(min_lod)
            .max_lod(max_lod_v)
            .border_color(border)
            .unnormalized_coordinates(false);
        let unmapped = format!(
            "trunc_coord={} perf_mip={} perf_z={} aniso_threshold={} aniso_bias={} z_filter={} mc_coord_trunc={} force_degamma={} filter_mode={} lod_bias_sec={} mip_point_preclamp={} blend_zero_prt={} filter_prec_fix={} aniso_override={} (depth_compare_func={} unused)",
            f(s[0], 27, 1), f(s[1], 24, 4), f(s[1], 28, 4), f(s[0], 16, 3), f(s[0], 21, 6), f(s[2], 24, 2), f(s[0], 19, 1), f(s[0], 20, 1), f(s[0], 29, 2), f(s[2], 14, 6), f(s[2], 28, 1), f(s[2], 29, 1), f(s[2], 30, 1), f(s[2], 31, 1), f(s[0], 12, 3)
        );
        let desc = format!(
            "mag {:?} min {:?} mip {:?} addr {:?}/{:?}/{:?} aniso {} max {} lod [{min_lod},{max_lod_v}] bias {} border {:?}; NOT SET IN VULKAN: {unmapped}",
            info.mag_filter, info.min_filter, info.mipmap_mode, info.address_mode_u, info.address_mode_v, info.address_mode_w, info.anisotropy_enable != 0, maxa, bias as f32 / 256.0, border
        );
        Ok((info, desc))
    }

    // ------------------------------------------------------------------------------------------------------------
    // Fragment path: a full-screen triangle per 64x64 tile. The coordinate of pixel (x, y) of the tile is computed in the
    // shader from the record, in texel units of the base level: u = (u0 + x*dxx + y*dyx) * invW, v likewise, with NoContraction
    // so every card does the same IEEE multiplies and adds; invW and invH are exact powers of two. The sample is an implicit-LOD
    // `ImageSampleImplicitLod`, so the derivatives come from the card's own quad differences.
    const TILE: u32 = 64;
    const TILES_X: u32 = 32;

    fn build_vs() -> Vec<u32> {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(spirv::Capability::Shader);
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let t_void = b.type_void();
        let t_fn = b.type_function(t_void, []);
        let t_i32 = b.type_int(32, 1);
        let t_f32 = b.type_float(32, None);
        let t_v4f = b.type_vector(t_f32, 4);
        let t_p_i = b.type_pointer(None, spirv::StorageClass::Input, t_i32);
        let t_p_o = b.type_pointer(None, spirv::StorageClass::Output, t_v4f);
        let v_idx = b.variable(t_p_i, None, spirv::StorageClass::Input, None);
        let v_pos = b.variable(t_p_o, None, spirv::StorageClass::Output, None);
        b.decorate(v_idx, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::VertexIndex)]);
        b.decorate(v_pos, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::Position)]);
        let c1 = b.constant_bit32(t_i32, 1);
        let c2 = b.constant_bit32(t_i32, 2);
        let f0 = b.constant_bit32(t_f32, 0f32.to_bits());
        let f1 = b.constant_bit32(t_f32, 1f32.to_bits());
        let f2 = b.constant_bit32(t_f32, 2f32.to_bits());
        let fm1 = b.constant_bit32(t_f32, (-1f32).to_bits());
        let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
        b.begin_block(None).unwrap();
        let idx = b.load(t_i32, None, v_idx, None, []).unwrap();
        let sh = b.shift_left_logical(t_i32, None, idx, c1).unwrap();
        let xi = b.bitwise_and(t_i32, None, sh, c2).unwrap();
        let yi = b.bitwise_and(t_i32, None, idx, c2).unwrap();
        let xf = b.convert_s_to_f(t_f32, None, xi).unwrap();
        let yf = b.convert_s_to_f(t_f32, None, yi).unwrap();
        let x2 = b.f_mul(t_f32, None, xf, f2).unwrap();
        let y2 = b.f_mul(t_f32, None, yf, f2).unwrap();
        let x = b.f_add(t_f32, None, x2, fm1).unwrap();
        let y = b.f_add(t_f32, None, y2, fm1).unwrap();
        let pos = b.composite_construct(t_v4f, None, [x, y, f0, f1]).unwrap();
        b.store(v_pos, pos, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(spirv::ExecutionModel::Vertex, f, "main", [v_idx, v_pos]);
        b.module().assemble()
    }

    fn build_fs() -> Vec<u32> {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(spirv::Capability::Shader);
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let t_void = b.type_void();
        let t_fn = b.type_function(t_void, []);
        let t_u32 = b.type_int(32, 0);
        let t_f32 = b.type_float(32, None);
        let t_v3f = b.type_vector(t_f32, 3);
        let t_v4f = b.type_vector(t_f32, 4);
        let t_img = b.type_image(t_f32, spirv::Dim::Dim2D, 0, 1, 0, 1, spirv::ImageFormat::Unknown, None);
        let t_smp = b.type_sampler();
        let t_simg = b.type_sampled_image(t_img);
        let t_p_img = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_img);
        let t_p_smp = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_smp);
        let v_img = b.variable(t_p_img, None, spirv::StorageClass::UniformConstant, None);
        let v_smp = b.variable(t_p_smp, None, spirv::StorageClass::UniformConstant, None);
        let lit = |v: u32| [Operand::LiteralBit32(v)];
        b.decorate(v_img, spirv::Decoration::DescriptorSet, lit(0));
        b.decorate(v_img, spirv::Decoration::Binding, lit(0));
        b.decorate(v_smp, spirv::Decoration::DescriptorSet, lit(1));
        b.decorate(v_smp, spirv::Decoration::Binding, lit(0));
        let t_pc = b.type_struct([t_f32; 12]);
        b.decorate(t_pc, spirv::Decoration::Block, []);
        for i in 0..12u32 {
            b.member_decorate(t_pc, i, spirv::Decoration::Offset, lit(i * 4));
        }
        let t_p_pc = b.type_pointer(None, spirv::StorageClass::PushConstant, t_pc);
        let t_p_pc_f = b.type_pointer(None, spirv::StorageClass::PushConstant, t_f32);
        let v_pc = b.variable(t_p_pc, None, spirv::StorageClass::PushConstant, None);
        let t_p_in_v4 = b.type_pointer(None, spirv::StorageClass::Input, t_v4f);
        let t_p_out_v4 = b.type_pointer(None, spirv::StorageClass::Output, t_v4f);
        let v_fc = b.variable(t_p_in_v4, None, spirv::StorageClass::Input, None);
        let v_out = b.variable(t_p_out_v4, None, spirv::StorageClass::Output, None);
        b.decorate(v_fc, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::FragCoord)]);
        b.decorate(v_out, spirv::Decoration::Location, lit(0));
        let k: Vec<u32> = (0..12u32).map(|i| b.constant_bit32(t_u32, i)).collect();
        let half = b.constant_bit32(t_f32, 0.5f32.to_bits());
        let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
        b.begin_block(None).unwrap();
        let pc = |b: &mut Builder, i: usize| -> u32 {
            let p = b.access_chain(t_p_pc_f, None, v_pc, [k[i]]).unwrap();
            b.load(t_f32, None, p, None, []).unwrap()
        };
        let (ox, oy, u0, v0, layer) = (pc(&mut b, 0), pc(&mut b, 1), pc(&mut b, 2), pc(&mut b, 3), pc(&mut b, 4));
        let (dxx, dxy, dyx, dyy, iw, ih) = (pc(&mut b, 5), pc(&mut b, 6), pc(&mut b, 7), pc(&mut b, 8), pc(&mut b, 9), pc(&mut b, 10));
        let fc = b.load(t_v4f, None, v_fc, None, []).unwrap();
        let fcx = b.composite_extract(t_f32, None, fc, [0]).unwrap();
        let fcy = b.composite_extract(t_f32, None, fc, [1]).unwrap();
        let nc = |b: &mut Builder, id: u32| b.decorate(id, spirv::Decoration::NoContraction, []);
        let a1 = b.f_sub(t_f32, None, fcx, ox).unwrap();
        let px = b.f_sub(t_f32, None, a1, half).unwrap();
        let a2 = b.f_sub(t_f32, None, fcy, oy).unwrap();
        let py = b.f_sub(t_f32, None, a2, half).unwrap();
        let m1 = b.f_mul(t_f32, None, px, dxx).unwrap();
        nc(&mut b, m1);
        let m2 = b.f_mul(t_f32, None, py, dyx).unwrap();
        nc(&mut b, m2);
        let s1 = b.f_add(t_f32, None, m1, m2).unwrap();
        nc(&mut b, s1);
        let ut = b.f_add(t_f32, None, s1, u0).unwrap();
        nc(&mut b, ut);
        let m3 = b.f_mul(t_f32, None, px, dxy).unwrap();
        nc(&mut b, m3);
        let m4 = b.f_mul(t_f32, None, py, dyy).unwrap();
        nc(&mut b, m4);
        let s2 = b.f_add(t_f32, None, m3, m4).unwrap();
        nc(&mut b, s2);
        let vt = b.f_add(t_f32, None, s2, v0).unwrap();
        nc(&mut b, vt);
        let u = b.f_mul(t_f32, None, ut, iw).unwrap();
        nc(&mut b, u);
        let v = b.f_mul(t_f32, None, vt, ih).unwrap();
        nc(&mut b, v);
        let coord = b.composite_construct(t_v3f, None, [u, v, layer]).unwrap();
        let im = b.load(t_img, None, v_img, None, []).unwrap();
        let sm = b.load(t_smp, None, v_smp, None, []).unwrap();
        let si = b.sampled_image(t_simg, None, im, sm).unwrap();
        let res = b.image_sample_implicit_lod(t_v4f, None, si, coord, None, []).unwrap();
        b.store(v_out, res, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(spirv::ExecutionModel::Fragment, f, "main", [v_fc, v_out]);
        b.execution_mode(f, spirv::ExecutionMode::OriginUpperLeft, []);
        b.module().assemble()
    }

    struct RawComp {
        sl0: vk::DescriptorSetLayout,
        sl1: vk::DescriptorSetLayout,
        pl: vk::PipelineLayout,
        pipe: vk::Pipeline,
        res_buf: Buf,
        samp_buf: Buf,
        size1: u64,
        off_img: usize,
        off_in: usize,
        off_out: usize,
        off_samp: usize,
    }

    unsafe fn raw_comp(cx: &Ctx, code: &[u32]) -> R<RawComp> {
        let dev = &cx.dev;
        let stages = vk::ShaderStageFlags::COMPUTE;
        let l0 = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(stages),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stages),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stages),
        ];
        let l1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(1).stage_flags(stages)];
        let sl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l0), None), "dsl0")?;
        let sl1 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l1), None), "dsl1")?;
        let pcr = [vk::PushConstantRange::default().stage_flags(stages).offset(0).size(8)];
        let sls = [sl0, sl1];
        let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None), "pipeline layout")?;
        let sm = ve(dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None), "shader module")?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(stages).module(sm).name(c"main");
        let ci = [vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(stage).layout(pl)];
        let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None).map_err(|(_, e)| format!("create_compute_pipelines: {e:?}"))?[0];
        let size0 = align_up(cx.db.get_descriptor_set_layout_size(sl0), cx.desc_align);
        let size1 = align_up(cx.db.get_descriptor_set_layout_size(sl1), cx.desc_align);
        Ok(RawComp {
            sl0,
            sl1,
            pl,
            pipe,
            res_buf: cx.buf(size0.max(4096), vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?,
            samp_buf: cx.buf(size1.max(4096), vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT, true)?,
            size1,
            off_img: cx.db.get_descriptor_set_layout_binding_offset(sl0, 0) as usize,
            off_in: cx.db.get_descriptor_set_layout_binding_offset(sl0, 1) as usize,
            off_out: cx.db.get_descriptor_set_layout_binding_offset(sl0, 2) as usize,
            off_samp: cx.db.get_descriptor_set_layout_binding_offset(sl1, 0) as usize,
        })
    }

    struct ClsComp {
        dsl0: vk::DescriptorSetLayout,
        dsl1: vk::DescriptorSetLayout,
        pl: vk::PipelineLayout,
        pipe: vk::Pipeline,
        pool: vk::DescriptorPool,
    }

    unsafe fn cls_comp(cx: &Ctx, code: &[u32]) -> R<ClsComp> {
        let dev = &cx.dev;
        let stages = vk::ShaderStageFlags::COMPUTE;
        let l0 = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(stages),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stages),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stages),
        ];
        let l1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(1).stage_flags(stages)];
        let dsl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&l0), None), "dsl0")?;
        let dsl1 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&l1), None), "dsl1")?;
        let pcr = [vk::PushConstantRange::default().stage_flags(stages).offset(0).size(8)];
        let sls = [dsl0, dsl1];
        let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None), "pipeline layout")?;
        let sm = ve(dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None), "shader module")?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(stages).module(sm).name(c"main");
        let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl)];
        let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None).map_err(|(_, e)| format!("create_compute_pipelines: {e:?}"))?[0];
        let sizes = [
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(4),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(8),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLER).descriptor_count(4),
        ];
        let pool = ve(dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(8).pool_sizes(&sizes), None), "pool")?;
        Ok(ClsComp { dsl0, dsl1, pl, pipe, pool })
    }

    struct FragKit {
        raw: bool,
        dsl0: vk::DescriptorSetLayout,
        dsl1: vk::DescriptorSetLayout,
        pl: vk::PipelineLayout,
        pipe: vk::Pipeline,
        pool: vk::DescriptorPool,
        // raw only
        res_buf: Option<Buf>,
        samp_buf: Option<Buf>,
        off_img: usize,
        off_samp: usize,
    }

    unsafe fn frag_kit(cx: &Ctx, raw: bool) -> R<FragKit> {
        let dev = &cx.dev;
        let st = vk::ShaderStageFlags::FRAGMENT;
        let l0 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(st)];
        let l1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(1).stage_flags(st)];
        let fl = if raw { vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT } else { vk::DescriptorSetLayoutCreateFlags::empty() };
        let dsl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(fl).bindings(&l0), None), "fdsl0")?;
        let dsl1 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(fl).bindings(&l1), None), "fdsl1")?;
        let pcr = [vk::PushConstantRange::default().stage_flags(st).offset(0).size(48)];
        let sls = [dsl0, dsl1];
        let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None), "fpipeline layout")?;
        let vs = ve(dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&build_vs()), None), "vs")?;
        let fs = ve(dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&build_fs()), None), "fs")?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let fmts = [vk::Format::R32G32B32A32_SFLOAT];
        let mut pr = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
        let flags = if raw { vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT } else { vk::PipelineCreateFlags::empty() };
        let ci = [vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(pl)
            .push_next(&mut pr)];
        let pipe = dev.create_graphics_pipelines(vk::PipelineCache::null(), &ci, None).map_err(|(_, e)| format!("create_graphics_pipelines: {e:?}"))?[0];
        let sizes = [
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(4),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLER).descriptor_count(4),
        ];
        let pool = ve(dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(8).pool_sizes(&sizes), None), "fpool")?;
        let (mut res_buf, mut samp_buf, mut off_img, mut off_samp) = (None, None, 0usize, 0usize);
        if raw {
            let s0 = align_up(cx.db.get_descriptor_set_layout_size(dsl0), cx.desc_align);
            let s1 = align_up(cx.db.get_descriptor_set_layout_size(dsl1), cx.desc_align);
            res_buf = Some(cx.buf(s0.max(4096), vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?);
            samp_buf = Some(cx.buf(s1.max(4096), vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT, true)?);
            off_img = cx.db.get_descriptor_set_layout_binding_offset(dsl0, 0) as usize;
            off_samp = cx.db.get_descriptor_set_layout_binding_offset(dsl1, 0) as usize;
        }
        Ok(FragKit { raw, dsl0, dsl1, pl, pipe, pool, res_buf, samp_buf, off_img, off_samp })
    }

    /// Renders every record of `qraw` as one 64x64 tile and writes the tiles, record by record, row-major, 4 f32 per pixel.
    /// `mapped`: Some(sampler) = classic descriptor sets; None = raw words (descriptor buffer, `kit.raw`).
    unsafe fn frag_run(cx: &Ctx, kit: &FragKit, view: vk::ImageView, dimg: &[u32; 8], words: &[u32], mapped: Option<vk::Sampler>, td: &TexDef, qraw: &[u8], outf: &mut std::fs::File) -> R<()> {
        use std::io::Write;
        let dev = &cx.dev;
        let nq = qraw.len() / 48;
        let chunk = (TILES_X * 8) as usize;
        let mut done = 0usize;
        while done < nq {
            let n = (nq - done).min(chunk);
            let rows = (n as u32).div_ceil(TILES_X);
            let (iw, ih) = (TILES_X * TILE, rows * TILE);
            let img = ve(
                dev.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(vk::Format::R32G32B32A32_SFLOAT)
                        .extent(vk::Extent3D { width: iw, height: ih, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                ),
                "rt image",
            )?;
            let rq = dev.get_image_memory_requirements(img);
            let mt = cx.mem_type(rq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
            let imem = ve(dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(mt), None), "alloc rt")?;
            ve(dev.bind_image_memory(img, imem, 0), "bind rt")?;
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            let rview = ve(dev.create_image_view(&vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R32G32B32A32_SFLOAT).subresource_range(range), None), "rt view")?;
            let rb = cx.buf(iw as u64 * ih as u64 * 16, vk::BufferUsageFlags::TRANSFER_DST, false)?;
            // descriptors
            let mut sets = Vec::new();
            if kit.raw {
                let (rbuf, sbuf) = (kit.res_buf.as_ref().unwrap(), kit.samp_buf.as_ref().unwrap());
                std::ptr::copy_nonoverlapping(dimg.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>().as_ptr(), rbuf.ptr.add(kit.off_img), 32);
                for j in 0..4 {
                    std::ptr::copy_nonoverlapping(words[j].to_le_bytes().as_ptr(), sbuf.ptr.add(kit.off_samp + j * 4), 4);
                }
            } else {
                let sls = [kit.dsl0, kit.dsl1];
                sets = ve(dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(kit.pool).set_layouts(&sls)), "alloc sets")?;
                let ii = [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                let si = [vk::DescriptorImageInfo::default().sampler(mapped.ok_or("no sampler")?)];
                let w = [
                    vk::WriteDescriptorSet::default().dst_set(sets[0]).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&ii),
                    vk::WriteDescriptorSet::default().dst_set(sets[1]).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&si),
                ];
                dev.update_descriptor_sets(&w, &[]);
            }
            cx.submit(|cb| {
                let b1 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(range).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
                dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::DependencyFlags::empty(), &[], &[], &b1);
                let att = [vk::RenderingAttachmentInfo::default()
                    .image_view(rview)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [-7.0, -7.0, -7.0, -7.0] } })];
                let ri = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: iw, height: ih } }).layer_count(1).color_attachments(&att);
                dev.cmd_begin_rendering(cb, &ri);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, kit.pipe);
                if kit.raw {
                    let bi = [
                        vk::DescriptorBufferBindingInfoEXT::default().address(kit.res_buf.as_ref().unwrap().addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                        vk::DescriptorBufferBindingInfoEXT::default().address(kit.samp_buf.as_ref().unwrap().addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
                    ];
                    cx.db.cmd_bind_descriptor_buffers(cb, &bi);
                    cx.db.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::GRAPHICS, kit.pl, 0, &[0, 1], &[0, 0]);
                } else {
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, kit.pl, 0, &sets, &[]);
                }
                for r in 0..n {
                    let rec = &qraw[(done + r) * 48..(done + r + 1) * 48];
                    let w = |i: usize| f32::from_le_bytes(rec[i * 4..i * 4 + 4].try_into().unwrap());
                    let (tx, ty) = ((r as u32 % TILES_X) * TILE, (r as u32 / TILES_X) * TILE);
                    let pc = [tx as f32, ty as f32, w(0), w(1), w(2), w(5), w(6), w(7), w(8), 1.0 / td.w as f32, 1.0 / td.h as f32, 0.0];
                    let vpt = [vk::Viewport { x: tx as f32, y: ty as f32, width: TILE as f32, height: TILE as f32, min_depth: 0.0, max_depth: 1.0 }];
                    dev.cmd_set_viewport(cb, 0, &vpt);
                    dev.cmd_set_scissor(cb, 0, &[vk::Rect2D { offset: vk::Offset2D { x: tx as i32, y: ty as i32 }, extent: vk::Extent2D { width: TILE, height: TILE } }]);
                    let bytes: Vec<u8> = pc.iter().flat_map(|x| x.to_le_bytes()).collect();
                    dev.cmd_push_constants(cb, kit.pl, vk::ShaderStageFlags::FRAGMENT, 0, &bytes);
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                }
                dev.cmd_end_rendering(cb);
                let b2 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(range).old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL).src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
                dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &b2);
                let rg = [vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 }).image_extent(vk::Extent3D { width: iw, height: ih, depth: 1 })];
                dev.cmd_copy_image_to_buffer(cb, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buf, &rg);
            })?;
            let all = std::slice::from_raw_parts(rb.ptr, (iw * ih) as usize * 16);
            for r in 0..n {
                let (tx, ty) = ((r as u32 % TILES_X) * TILE, (r as u32 / TILES_X) * TILE);
                for y in 0..TILE {
                    let o = (((ty + y) * iw + tx) as usize) * 16;
                    outf.write_all(&all[o..o + TILE as usize * 16]).map_err(|e| e.to_string())?;
                }
            }
            cx.free_buf(rb);
            dev.destroy_image_view(rview, None);
            dev.destroy_image(img, None);
            dev.free_memory(imem, None);
            if !kit.raw {
                ve(dev.reset_descriptor_pool(kit.pool, vk::DescriptorPoolResetFlags::empty()), "reset fpool")?;
            }
            done += n;
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------------------
    // Output comparison: `cmp <label> <srgb|lin> <w> <h> <q|f> <qfile> <oA> <oB>`: bit-exact compare of two result files of the same
    // queries; reports the samples compared, the ones whose bits differ, the worst difference in 8-bit steps (sRGB-encoded for
    // `srgb` rgb channels, x255 otherwise) and where the differing samples sit.
    fn oetf8(x: f64, srgb: bool) -> f64 {
        if !srgb {
            return x * 255.0;
        }
        let c = x.clamp(0.0, 1.0);
        (if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }) * 255.0
    }

    fn compare(f: &[&str], dir: &std::path::Path) -> R<()> {
        let rd = |n: &str| std::fs::read(dir.join(n)).map_err(|e| format!("{n}: {e}"));
        let label = f[1];
        let srgb = f[2] == "srgb";
        let (w, h): (f64, f64) = (f[3].parse().map_err(|e| format!("{e}"))?, f[4].parse().map_err(|e| format!("{e}"))?);
        let frag = f[5] == "f";
        let q = rd(f[6])?;
        let (a, b) = (rd(f[7])?, rd(f[8])?);
        if a.len() != b.len() {
            return Err(format!("{label}: result sizes {} vs {}", a.len(), b.len()));
        }
        let nrec = q.len() / 48;
        let per = if frag { (TILE * TILE) as usize } else { 1 };
        if a.len() != nrec * per * 16 {
            return Err(format!("{label}: {} result bytes for {nrec} records x {per}", a.len()));
        }
        let rf = |rec: &[u8], i: usize| f32::from_le_bytes(rec[i * 4..i * 4 + 4].try_into().unwrap()) as f64;
        let ru = |rec: &[u8], i: usize| u32::from_le_bytes(rec[i * 4..i * 4 + 4].try_into().unwrap());
        let (mut n, mut nd, mut ngt, mut nnf, mut ncl) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let mut worst = 0f64;
        let mut cat = [0u64; 4]; // aniso, lod/mip blend, texel edge, interior
        let mut worst_at = (0usize, 0usize);
        for r in 0..nrec {
            let rec = &q[r * 48..r * 48 + 48];
            for s in 0..per {
                let idx = r * per + s;
                let (oa, ob) = (&a[idx * 16..idx * 16 + 16], &b[idx * 16..idx * 16 + 16]);
                n += 1;
                for c in 0..4 {
                    if f32::from_bits(ru(oa, c)) == -7.0 || f32::from_bits(ru(ob, c)) == -7.0 {
                        ncl += 1;
                        break;
                    }
                }
                if oa == ob {
                    continue;
                }
                nd += 1;
                let mut mx = 0f64;
                for c in 0..4 {
                    let (x, y) = (f32::from_bits(ru(oa, c)) as f64, f32::from_bits(ru(ob, c)) as f64);
                    if !x.is_finite() || !y.is_finite() {
                        nnf += 1;
                        mx = f64::INFINITY;
                        continue;
                    }
                    let (ex, ey) = if c < 3 { (oetf8(x, srgb), oetf8(y, srgb)) } else { (x * 255.0, y * 255.0) };
                    mx = mx.max((ex - ey).abs());
                }
                if mx > worst {
                    worst = mx;
                    worst_at = (r, s);
                }
                if mx > 0.5 {
                    ngt += 1;
                }
                // where: texel-unit gradient ratio, lod fraction, distance to a texel boundary
                let (u, v, mode, lod, dxx, dxy, dyx, dyy);
                if frag {
                    let (px, py) = ((s as u32 % TILE) as f64, (s as u32 / TILE) as f64);
                    u = rf(rec, 0) + px * rf(rec, 5) + py * rf(rec, 7);
                    v = rf(rec, 1) + px * rf(rec, 6) + py * rf(rec, 8);
                    mode = 1;
                    lod = 0.0;
                    (dxx, dxy, dyx, dyy) = (rf(rec, 5), rf(rec, 6), rf(rec, 7), rf(rec, 8));
                } else {
                    u = rf(rec, 0) * w;
                    v = rf(rec, 1) * h;
                    mode = ru(rec, 3);
                    lod = rf(rec, 4);
                    (dxx, dxy, dyx, dyy) = (rf(rec, 5) * w, rf(rec, 6) * h, rf(rec, 7) * w, rf(rec, 8) * h);
                }
                let (lx, ly) = ((dxx * dxx + dxy * dxy).sqrt(), (dyx * dyx + dyy * dyy).sqrt());
                let ratio = if mode == 1 { lx.max(ly) / lx.min(ly).max(1e-30) } else { 1.0 };
                let near = |t: f64| (t - t.round()).abs() < 1.0 / 128.0;
                let k = if mode == 1 && ratio > 1.0001 {
                    0
                } else if (mode == 0 && lod.fract() != 0.0) || (mode == 1 && !frag) || (mode == 1 && frag) {
                    if near(u) || near(v) { 2 } else { 1 }
                } else if near(u) || near(v) {
                    2
                } else {
                    3
                };
                cat[k] += 1;
            }
        }
        println!(
            "cmp {label}: compared {n} differ {nd} worst_step {worst:.4} (record {} sample {}) over_half_step {ngt} nonfinite_comps {nnf} unwritten(-7) {ncl} where: aniso {} lod_or_mip {} texel_edge {} interior {}",
            worst_at.0, worst_at.1, cat[0], cat[1], cat[2], cat[3]
        );
        Ok(())
    }

    pub(super) unsafe fn job(dir: &std::path::Path) -> R<()> {
        let text = std::fs::read_to_string(dir.join("job.txt")).map_err(|e| format!("job.txt: {e}"))?;
        // device choice: SPE_DEV=amd (default, 1002:164E, raw S# words through the descriptor buffer) or nv (10de:2684, ordinary VkSamplers only)
        let which: u8 = match std::env::var("SPE_DEV").as_deref() {
            Err(_) | Ok("amd") => 0,
            Ok("nv") => 1,
            Ok(o) => return Err(format!("SPE_DEV={o}: amd or nv")),
        };
        let starts = |p: &str| text.lines().any(|l| l.split_whitespace().next() == Some(p));
        if text.lines().all(|l| matches!(l.split_whitespace().next(), None | Some("cmp")) || l.starts_with('#')) {
            // comparison-only job: no device
            for line in text.lines() {
                let f: Vec<&str> = line.split_whitespace().collect();
                if f.first() == Some(&"cmp") {
                    compare(&f, dir)?;
                }
            }
            return Ok(());
        }
        let need_aniso = starts("dispatchm") || starts("fragm");
        let need_dynr = starts("fragr") || starts("fragm");
        let need_dispatch = starts("dispatch");
        let need_dispatchm = starts("dispatchm");
        let need_fragr = starts("fragr");
        let need_fragm = starts("fragm");
        if which == 1 && (need_dispatch || need_fragr) {
            return Err("raw S# words (dispatch, fragr) need the AMD device".into());
        }
        let cx = Ctx::new_for(which, need_aniso, need_dynr)?;
        println!("{}", cx.info);
        let dev = &cx.dev;
        let code = build(false);
        let raw = if need_dispatch { Some(raw_comp(&cx, &code)?) } else { None };
        let cls = if need_dispatchm { Some(cls_comp(&cx, &code)?) } else { None };
        let fragr = if need_fragr { Some(frag_kit(&cx, true)?) } else { None };
        let fragm = if need_fragm { Some(frag_kit(&cx, false)?) } else { None };

        let mut texs: std::collections::HashMap<String, (TexDef, vk::Image, vk::DeviceMemory, vk::ImageView, [u32; 8])> = Default::default();
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.is_empty() || f[0].starts_with('#') {
                continue;
            }
            match f[0] {
                "tex" => {
                    let (fmt, bpb, blk) = tex_fmt(f[2])?;
                    let n = |i: usize| -> R<u32> { f[i].parse::<u32>().map_err(|e| format!("{line}: {e}")) };
                    let (w, h, layers, mips) = (n(3)?, n(4)?, n(5)?, n(6)?);
                    let lvl_bytes = |m: u32| -> usize {
                        let (mw, mh) = ((w >> m).max(1), (h >> m).max(1));
                        (mw.div_ceil(blk) * mh.div_ceil(blk) * layers) as usize * bpb
                    };
                    let mut want = 0usize;
                    for m in 0..mips {
                        want += lvl_bytes(m);
                    }
                    let data = std::fs::read(dir.join(f[7])).map_err(|e| format!("{}: {e}", f[7]))?;
                    if want != data.len() {
                        return Err(format!("{}: {} bytes, expected {want}", f[7], data.len()));
                    }
                    let img = ve(
                        dev.create_image(
                            &vk::ImageCreateInfo::default()
                                .image_type(vk::ImageType::TYPE_2D)
                                .format(fmt)
                                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                                .mip_levels(mips)
                                .array_layers(layers)
                                .samples(vk::SampleCountFlags::TYPE_1)
                                .tiling(vk::ImageTiling::OPTIMAL)
                                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                                .initial_layout(vk::ImageLayout::UNDEFINED),
                            None,
                        ),
                        "create_image",
                    )?;
                    let rq = dev.get_image_memory_requirements(img);
                    let mt = cx.mem_type(rq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
                    let imem = ve(dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(mt), None), "alloc image")?;
                    ve(dev.bind_image_memory(img, imem, 0), "bind image")?;
                    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: mips, base_array_layer: 0, layer_count: layers };
                    let view = ve(dev.create_image_view(&vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(fmt).subresource_range(range), None), "view")?;
                    let stg = cx.buf(data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, false)?;
                    std::ptr::copy_nonoverlapping(data.as_ptr(), stg.ptr, data.len());
                    let mut regs = Vec::new();
                    let mut off = 0u64;
                    for m in 0..mips {
                        let (mw, mh) = ((w >> m).max(1), (h >> m).max(1));
                        regs.push(
                            vk::BufferImageCopy::default()
                                .buffer_offset(off)
                                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: m, base_array_layer: 0, layer_count: layers })
                                .image_extent(vk::Extent3D { width: mw, height: mh, depth: 1 }),
                        );
                        off += lvl_bytes(m) as u64;
                    }
                    cx.submit(|cb| {
                        let b1 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(range).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
                        dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &b1);
                        dev.cmd_copy_buffer_to_image(cb, stg.buf, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regs);
                        let b2 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(range).old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
                        dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER, vk::DependencyFlags::empty(), &[], &[], &b2);
                    })?;
                    cx.free_buf(stg);
                    let dimg = if which == 0 { cx.image_desc(view)? } else { [0u32; 8] };
                    println!("tex {} {}: {w}x{h} layers {layers} mips {mips}, driver T# {}", f[1], f[2], dimg.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" "));
                    texs.insert(f[1].to_string(), (TexDef { w, h, layers, mips }, img, imem, view, dimg));
                }
                "dispatch" => {
                    let raw = raw.as_ref().ok_or("no raw kit")?;
                    let (_td, _img, _mem, _view, dimg) = texs.get(f[1]).ok_or_else(|| format!("no tex {}", f[1]))?;
                    let words: Vec<u32> = (0..4).map(|i| u32::from_str_radix(f[2 + i].trim_start_matches("0x"), 16).map_err(|e| format!("{line}: {e}"))).collect::<R<_>>()?;
                    let qraw = std::fs::read(dir.join(f[6])).map_err(|e| format!("{}: {e}", f[6]))?;
                    if qraw.len() % 48 != 0 {
                        return Err(format!("{}: not a whole number of 48-byte records", f[6]));
                    }
                    let nq = qraw.len() / 48;
                    let outp = dir.join(f[7]);
                    let mut outf = std::fs::OpenOptions::new().write(true).create_new(true).open(&outp).map_err(|e| format!("{}: {e}", f[7]))?;
                    for j in 0..4 {
                        std::ptr::copy_nonoverlapping(words[j].to_le_bytes().as_ptr(), raw.samp_buf.ptr.add(raw.off_samp + j * 4), 4);
                    }
                    std::ptr::copy_nonoverlapping(dimg.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>().as_ptr(), raw.res_buf.ptr.add(raw.off_img), 32);
                    let snap: Vec<u8> = std::slice::from_raw_parts(raw.samp_buf.ptr, raw.size1 as usize).to_vec();
                    let mut done = 0usize;
                    while done < nq {
                        let n = (nq - done).min(CHUNK);
                        let inb = cx.buf((n * 48) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
                        let outb = cx.buf((n * 16) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
                        std::ptr::copy_nonoverlapping(qraw.as_ptr().add(done * 48), inb.ptr, n * 48);
                        std::ptr::write_bytes(outb.ptr, 0xA5, n * 16);
                        for (bufr, off) in [(&inb, raw.off_in), (&outb, raw.off_out)] {
                            let ai = vk::DescriptorAddressInfoEXT::default().address(bufr.addr).range(bufr.size).format(vk::Format::UNDEFINED);
                            let gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER).data(vk::DescriptorDataEXT { p_storage_buffer: &ai });
                            let mut sb = vec![0u8; cx.sz_sbuf];
                            cx.db.get_descriptor(&gi, &mut sb);
                            std::ptr::copy_nonoverlapping(sb.as_ptr(), raw.res_buf.ptr.add(off), sb.len());
                        }
                        cx.submit(|cb| {
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, raw.pipe);
                            let bi = [
                                vk::DescriptorBufferBindingInfoEXT::default().address(raw.res_buf.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                                vk::DescriptorBufferBindingInfoEXT::default().address(raw.samp_buf.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
                            ];
                            cx.db.cmd_bind_descriptor_buffers(cb, &bi);
                            cx.db.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, raw.pl, 0, &[0, 1], &[0, 0]);
                            dev.cmd_push_constants(cb, raw.pl, vk::ShaderStageFlags::COMPUTE, 0, &words_bytes(&[0, n as u32]));
                            dev.cmd_dispatch(cb, (n as u32).div_ceil(GROUP), 1, 1);
                        })?;
                        use std::io::Write;
                        outf.write_all(std::slice::from_raw_parts(outb.ptr, n * 16)).map_err(|e| e.to_string())?;
                        cx.free_buf(inb);
                        cx.free_buf(outb);
                        done += n;
                    }
                    let same = std::slice::from_raw_parts(raw.samp_buf.ptr, raw.size1 as usize) == &snap[..];
                    println!("dispatch tex {} S# {:08x} {:08x} {:08x} {:08x}: {nq} queries -> {} (sampler descriptor buffer unchanged: {same})", f[1], words[0], words[1], words[2], words[3], f[7]);
                }
                "dispatchm" => {
                    // the same queries, but the sampler is an ordinary VkSampler made from the S# words by `map_sampler`
                    let cls = cls.as_ref().ok_or("no classic kit")?;
                    let (_td, _img, _mem, view, _dimg) = texs.get(f[1]).ok_or_else(|| format!("no tex {}", f[1]))?;
                    let words: Vec<u32> = (0..4).map(|i| u32::from_str_radix(f[2 + i].trim_start_matches("0x"), 16).map_err(|e| format!("{line}: {e}"))).collect::<R<_>>()?;
                    let (sci, desc) = map_sampler([words[0], words[1], words[2], words[3]])?;
                    println!("mapped S# {:08x} {:08x} {:08x} {:08x}: {desc}", words[0], words[1], words[2], words[3]);
                    let smp = ve(dev.create_sampler(&sci, None), "create_sampler")?;
                    let qraw = std::fs::read(dir.join(f[6])).map_err(|e| format!("{}: {e}", f[6]))?;
                    if qraw.len() % 48 != 0 {
                        return Err(format!("{}: not a whole number of 48-byte records", f[6]));
                    }
                    let nq = qraw.len() / 48;
                    let mut outf = std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(f[7])).map_err(|e| format!("{}: {e}", f[7]))?;
                    let mut done = 0usize;
                    while done < nq {
                        let n = (nq - done).min(CHUNK);
                        let inb = cx.buf((n * 48) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
                        let outb = cx.buf((n * 16) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
                        std::ptr::copy_nonoverlapping(qraw.as_ptr().add(done * 48), inb.ptr, n * 48);
                        std::ptr::write_bytes(outb.ptr, 0xA5, n * 16);
                        let sls = [cls.dsl0, cls.dsl1];
                        let sets = ve(dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(cls.pool).set_layouts(&sls)), "alloc sets")?;
                        let ii = [vk::DescriptorImageInfo::default().image_view(*view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                        let si = [vk::DescriptorImageInfo::default().sampler(smp)];
                        let bi_in = [vk::DescriptorBufferInfo::default().buffer(inb.buf).offset(0).range(vk::WHOLE_SIZE)];
                        let bi_out = [vk::DescriptorBufferInfo::default().buffer(outb.buf).offset(0).range(vk::WHOLE_SIZE)];
                        let w = [
                            vk::WriteDescriptorSet::default().dst_set(sets[0]).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&ii),
                            vk::WriteDescriptorSet::default().dst_set(sets[0]).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_in),
                            vk::WriteDescriptorSet::default().dst_set(sets[0]).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_out),
                            vk::WriteDescriptorSet::default().dst_set(sets[1]).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&si),
                        ];
                        dev.update_descriptor_sets(&w, &[]);
                        cx.submit(|cb| {
                            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, cls.pipe);
                            dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, cls.pl, 0, &sets, &[]);
                            dev.cmd_push_constants(cb, cls.pl, vk::ShaderStageFlags::COMPUTE, 0, &words_bytes(&[0, n as u32]));
                            dev.cmd_dispatch(cb, (n as u32).div_ceil(GROUP), 1, 1);
                        })?;
                        use std::io::Write;
                        outf.write_all(std::slice::from_raw_parts(outb.ptr, n * 16)).map_err(|e| e.to_string())?;
                        ve(dev.reset_descriptor_pool(cls.pool, vk::DescriptorPoolResetFlags::empty()), "reset pool")?;
                        cx.free_buf(inb);
                        cx.free_buf(outb);
                        done += n;
                    }
                    dev.destroy_sampler(smp, None);
                    println!("dispatchm tex {} S# {:08x} {:08x} {:08x} {:08x}: {nq} queries -> {}", f[1], words[0], words[1], words[2], words[3], f[7]);
                }
                "fragr" | "fragm" => {
                    let (td, _img, _mem, view, dimg) = texs.get(f[1]).ok_or_else(|| format!("no tex {}", f[1]))?;
                    let words: Vec<u32> = (0..4).map(|i| u32::from_str_radix(f[2 + i].trim_start_matches("0x"), 16).map_err(|e| format!("{line}: {e}"))).collect::<R<_>>()?;
                    let qraw = std::fs::read(dir.join(f[6])).map_err(|e| format!("{}: {e}", f[6]))?;
                    if qraw.len() % 48 != 0 {
                        return Err(format!("{}: not a whole number of 48-byte records", f[6]));
                    }
                    let mut outf = std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(f[7])).map_err(|e| format!("{}: {e}", f[7]))?;
                    if f[0] == "fragr" {
                        let kit = fragr.as_ref().ok_or("no raw frag kit")?;
                        frag_run(&cx, kit, *view, dimg, &words, None, td, &qraw, &mut outf)?;
                        let want: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
                        let same = std::slice::from_raw_parts(kit.samp_buf.as_ref().unwrap().ptr.add(kit.off_samp), 16) == &want[..];
                        println!("fragr tex {} S# {:08x} {:08x} {:08x} {:08x}: {} tiles -> {} (sampler descriptor still the raw words: {same})", f[1], words[0], words[1], words[2], words[3], qraw.len() / 48, f[7]);
                    } else {
                        let kit = fragm.as_ref().ok_or("no mapped frag kit")?;
                        let (sci, desc) = map_sampler([words[0], words[1], words[2], words[3]])?;
                        println!("mapped S# {:08x} {:08x} {:08x} {:08x}: {desc}", words[0], words[1], words[2], words[3]);
                        let smp = ve(dev.create_sampler(&sci, None), "create_sampler")?;
                        frag_run(&cx, kit, *view, dimg, &words, Some(smp), td, &qraw, &mut outf)?;
                        dev.destroy_sampler(smp, None);
                        println!("fragm tex {} S# {:08x} {:08x} {:08x} {:08x}: {} tiles -> {}", f[1], words[0], words[1], words[2], words[3], qraw.len() / 48, f[7]);
                    }
                }
                "cmp" => compare(&f, dir)?,
                o => return Err(format!("unknown job line {o}")),
            }
        }
        let _ = texs.values().map(|t| (t.0.layers, t.0.mips)).count();
        ve(dev.device_wait_idle(), "wait idle")?;
        Ok(())
    }
}

#[test]
#[ignore]
fn sampler_exact_job() {
    let dir = std::env::var("SPE_JOB").expect("SPE_JOB=<job folder>");
    if let Err(e) = unsafe { exact::job(std::path::Path::new(&dir)) } {
        panic!("sampler exact job failed: {e}");
    }
}
