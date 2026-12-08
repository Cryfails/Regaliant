//! M1 H-rlprobe (test only, no product code): does T# word 2 bit 31 ("resource level"), 0 versus 1,
//! change what this machine's AMD iGPU returns when a compute shader samples, gathers and fetches?
//!
//! Own Vulkan device on vendor 0x1002 / device 0x164E with VK_EXT_descriptor_buffer. The driver's own
//! image descriptors (vkGetDescriptorEXT) are written, patched in their words, into a descriptor
//! buffer; one dispatch per variant reads every texture through them. Nothing here is used by the
//! port. Run: `cargo test --release -p dsport rl_probe -- --ignored --nocapture`.
#![allow(clippy::all)]

use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use ash::vk;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv;
use std::path::{Path, PathBuf};

const NV: usize = 20; // descriptor slots per dispatch set (the first NVO are the round-1 variants)
const NVO: usize = 20; // every slot is dispatched
const NS: usize = 6; // samplers: 4 from the driver, 2 raw title S#
const NL: usize = 7; // explicit LOD values
const NF: usize = 9; // fetch mips
const NZ: usize = NS * NL + NS + NF; // ops per variant: sample, gather, fetch
const GRID: usize = 4096; // 64 x 64 coordinates
const VAR_WORDS: usize = NZ * GRID * 4;
const LODS: [f32; NL] = [-1.0, 0.0, 0.37, 1.0, 1.5, 3.0, 10.0];
const TITLE_S: [[u32; 4]; 2] = [[0x08007000, 0x00fff000, 0x05000000, 0x40000000], [0x08060000, 0x00fff000, 0x06500000, 0x40000000]];
const BIT31: u32 = 0x8000_0000;
const VNAMES: [&str; 1] = ["V0"];
// (bit31 = 0 variant, bit31 = 1 variant)
const PAIRS: [(usize, usize); 6] = [(1, 0), (3, 2), (5, 4), (7, 6), (9, 8), (11, 10)];
const SECT: [&str; 3] = ["sample", "gather", "fetch"];
// The pixel-shader pass (implicit LOD from screen-space derivatives): one draw per (variant, sampler), a 192 x 32 pixel strip each.
const NSP: usize = 7; // samplers: 4 from the driver, 2 raw title S#, 1 anisotropic (driver, max anisotropy 16)
const NSC: usize = 6; // screen-space scales: the footprint is 2^k texels per pixel in x, k = 0..5
const PCELL: u32 = 32; // pixels per cell edge
const PW: u32 = NSC as u32 * PCELL; // 192 pixels per strip row
const PVH: u32 = NSP as u32 * PCELL; // 224 rows per variant
const PH: u32 = NV as u32 * PVH; // render target rows
const PIX_VAR_WORDS: usize = (PW * PVH * 4) as usize;
const PIX_SENTINEL: u32 = 0xA5A5_A5A5;
const ANISO_IDX: usize = 6;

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
    /// A render target the probe draws into: id 100 = clear colour then the pattern draw, id 101 = clear only.
    Rt,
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

fn texes() -> Vec<Tex> {
    use Cls::*;
    use Kind::*;
    let t = |id, name, fmt, w, h, d, kind, mips, cls, ca| Tex { id, name, fmt, w, h, d, kind, mips, cls, color_attach: ca };
    vec![
        t(1, "rgba16f_1920x1080", vk::Format::R16G16B16A16_SFLOAT, 1920, 1080, 1, D2, 4, F16x4, true),
        t(2, "rgba8_256", vk::Format::R8G8B8A8_UNORM, 256, 256, 1, D2, 9, U8x4, false),
        t(3, "r32u_256", vk::Format::R32_UINT, 256, 256, 1, D2, 9, U32, false),
        t(4, "bc1_256", vk::Format::BC1_RGBA_UNORM_BLOCK, 256, 256, 1, D2, 9, Bc1, false),
        t(5, "bc7_256", vk::Format::BC7_UNORM_BLOCK, 256, 256, 1, D2, 9, Bc7, false),
        t(6, "d32_512", vk::Format::D32_SFLOAT, 512, 512, 1, D2, 6, D32, false),
        t(7, "arr_128x6", vk::Format::R8G8B8A8_UNORM, 128, 128, 6, Arr, 8, U8x4, false),
        t(8, "vol_64x8", vk::Format::R8G8B8A8_UNORM, 64, 64, 8, D3, 4, U8x4, false),
    ]
}

fn mip_dims(s: &Tex, m: u32) -> (u32, u32, u32) {
    ((s.w >> m).max(1), (s.h >> m).max(1), if s.kind == Kind::D3 { (s.d >> m).max(1) } else { s.d })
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
    // exponent field 8..14 (about 0.008 to 1), never zero, NaN or infinite
    ((((8 + (h >> 10) % 7) as u16) << 10) | (h as u16 & 0x3ff)) as u16
}
fn half_to_f32(b: u16) -> f32 {
    let e = ((b >> 10) & 31) as u32;
    let m = (b & 0x3ff) as u32;
    f32::from_bits(((e + 112) << 23) | (m << 13))
}
fn d32_val(h: u64) -> f32 {
    (h & 0xff_ffff) as f32 / 16_777_216.0
}

// The render-target pattern (what the draw writes). Exact in RGBA16F: every value is k/1024 (k < 1024), k/16, 0 or 1.
// The scissor keeps the draw to x < RT_SCISSOR_X; the rest of the image keeps the clear colour. 16x16 tiles pick one of
// four kinds: per-tile constant colour, black or white, a small gradient, or a per-pixel hash.
const RT_W: u32 = 3840;
const RT_H: u32 = 2160;
const RT_SCISSOR_X: u32 = 2560;
const RT_CLEAR: [f32; 4] = [0.25, 0.5, 0.75, 1.0];

fn rt_hashc(a: u32, b: u32, c: u32) -> u32 {
    let mut h = a.wrapping_mul(73856093) ^ b.wrapping_mul(19349663) ^ c.wrapping_mul(0x9E37_79B1);
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h
}

/// The f32 bit pattern of the value channel `c` of pixel (ix, iy) must hold. `id` 101 is the clear-only image.
fn rt_pixel(id: u64, ix: u32, iy: u32, c: u32) -> u32 {
    if id == 101 || ix >= RT_SCISSOR_X {
        return RT_CLEAR[c as usize].to_bits();
    }
    let (tx, ty) = (ix >> 4, iy >> 4);
    let kind = (rt_hashc(tx, ty, 7) >> 20) & 3;
    let v: f32 = match kind {
        0 => (rt_hashc(tx, ty, c) & 1023) as f32 * (1.0 / 1024.0),
        1 => {
            if (tx + ty) & 1 == 1 {
                1.0
            } else {
                0.0
            }
        }
        2 => match c {
            0 => (ix & 15) as f32 * (1.0 / 16.0),
            1 => (iy & 15) as f32 * (1.0 / 16.0),
            2 => ((ix + iy) & 15) as f32 * (1.0 / 16.0),
            _ => 1.0,
        },
        _ => (rt_hashc(ix, iy, c) & 1023) as f32 * (1.0 / 1024.0),
    };
    v.to_bits()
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

/// What the fetch of mip `m` at (x, y, z) must return for the uploaded data (non-BC formats only), as the four result words.
fn expect_fetch(s: &Tex, m: u32, z: u32, y: u32, x: u32) -> Option<[Option<u32>; 4]> {
    Some(match s.cls {
        Cls::F16x4 => {
            let mut o = [None; 4];
            for c in 0..4 {
                o[c as usize] = Some(half_to_f32(half_bits(thash(s.id, m, z, y, x, c))).to_bits());
            }
            o
        }
        Cls::U8x4 => {
            let v = thash(s.id, m, z, y, x, 0) as u32;
            let mut o = [None; 4];
            for c in 0..4 {
                o[c] = Some(((((v >> (8 * c)) & 255) as f32) / 255.0).to_bits());
            }
            o
        }
        Cls::U32 => [Some(thash(s.id, m, z, y, x, 0) as u32), None, None, None],
        Cls::D32 => [Some(d32_val(thash(s.id, m, z, y, x, 0)).to_bits()), None, None, None],
        Cls::Rt => {
            if m != 0 {
                return None;
            }
            let mut o = [None; 4];
            for c in 0..4 {
                o[c as usize] = Some(rt_pixel(s.id, x, y, c));
            }
            o
        }
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------
// The compute shader (rspirv): sample at explicit LODs, gather component 0 (AMD gather-with-LOD), fetch per mip.
// One workgroup = 64 invocations along x of one row; workgroup id x = row, y = op slot.
// ---------------------------------------------------------------------------------------------

fn store4(b: &mut Builder, t_u32: u32, t_elem: u32, uint: bool, ptr_sb: u32, outv: u32, c0: u32, res: u32, base_idx: u32, k: &[u32; 4]) {
    for c in 0..4u32 {
        let e = b.composite_extract(t_elem, None, res, [c]).unwrap();
        let e = if uint { e } else { b.bitcast(t_u32, None, e).unwrap() };
        let idx = b.i_add(t_u32, None, base_idx, k[c as usize]).unwrap();
        let p = b.access_chain(ptr_sb, None, outv, [c0, idx]).unwrap();
        b.store(p, e, None, []).unwrap();
    }
}

fn build_shader(kind: Kind, uint: bool) -> Vec<u32> {
    let gather = kind != Kind::D3;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    if gather {
        b.capability(spirv::Capability::ImageGatherBiasLodAMD);
        b.extension("SPV_AMD_texture_gather_bias_lod");
    }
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
    let t_v4u = b.type_vector(t_u32, 4);
    let t_v2i = b.type_vector(t_i32, 2);
    let t_v3i = b.type_vector(t_i32, 3);
    let t_v3u = b.type_vector(t_u32, 3);
    let t_elem = if uint { t_u32 } else { t_f32 };
    let t_v4e = if uint { t_v4u } else { t_v4f };
    let (dim, arrayed) = match kind {
        Kind::D2 => (spirv::Dim::Dim2D, 0),
        Kind::Arr => (spirv::Dim::Dim2D, 1),
        Kind::D3 => (spirv::Dim::Dim3D, 0),
    };
    let t_img = b.type_image(t_elem, dim, 2, arrayed, 0, 1, spirv::ImageFormat::Unknown, None);
    let t_smp = b.type_sampler();
    let t_simg = b.type_sampled_image(t_img);
    let cu = |b: &mut Builder, v: u32| b.constant_bit32(t_u32, v);
    let cf = |b: &mut Builder, v: f32| b.constant_bit32(t_f32, v.to_bits());
    let ci = |b: &mut Builder, v: i32| b.constant_bit32(t_i32, v as u32);
    let c_nv = cu(&mut b, NV as u32);
    let c_ns = cu(&mut b, NS as u32);
    let t_arr_img = b.type_array(t_img, c_nv);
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
    // output storage buffer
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
    // push constants: 8 words
    let t_pc = b.type_struct([t_u32; 8]);
    b.decorate(t_pc, spirv::Decoration::Block, []);
    for i in 0..8u32 {
        b.member_decorate(t_pc, i, spirv::Decoration::Offset, lit(i * 4));
    }
    let t_p_pc = b.type_pointer(None, spirv::StorageClass::PushConstant, t_pc);
    let t_p_pc_u32 = b.type_pointer(None, spirv::StorageClass::PushConstant, t_u32);
    let v_pc = b.variable(t_p_pc, None, spirv::StorageClass::PushConstant, None);
    // built-ins
    let t_p_in_v3u = b.type_pointer(None, spirv::StorageClass::Input, t_v3u);
    let v_lid = b.variable(t_p_in_v3u, None, spirv::StorageClass::Input, None);
    let v_wid = b.variable(t_p_in_v3u, None, spirv::StorageClass::Input, None);
    b.decorate(v_lid, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::LocalInvocationId)]);
    b.decorate(v_wid, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::WorkgroupId)]);
    // LOD table
    let c_nl = cu(&mut b, NL as u32);
    let t_arr_lod = b.type_array(t_f32, c_nl);
    let lod_ids: Vec<u32> = LODS.iter().map(|&l| cf(&mut b, l)).collect();
    let c_lods = b.constant_composite(t_arr_lod, lod_ids);
    let t_p_priv_arr = b.type_pointer(None, spirv::StorageClass::Private, t_arr_lod);
    let t_p_priv_f = b.type_pointer(None, spirv::StorageClass::Private, t_f32);
    let v_lods = b.variable(t_p_priv_arr, None, spirv::StorageClass::Private, Some(c_lods));
    // constants
    let cs: Vec<u32> = (0..8u32).map(|i| cu(&mut b, i)).collect();
    let k: [u32; 4] = [cs[0], cs[1], cs[2], cs[3]];
    let c_u4 = cu(&mut b, 4);
    let c_u64 = cu(&mut b, 64);
    let c_u1023 = cu(&mut b, 1023);
    let c_u10 = cu(&mut b, 10);
    let c_u20 = cu(&mut b, 20);
    let c_u7 = cu(&mut b, 7);
    let c_u63 = cu(&mut b, 63);
    let c_grid = cu(&mut b, GRID as u32);
    let c_sample_end = cu(&mut b, (NS * NL) as u32);
    let c_gather_end = cu(&mut b, (NS * NL + NS) as u32);
    let c_nl_u = cu(&mut b, NL as u32);
    let c_h1 = cu(&mut b, 73856093);
    let c_h2 = cu(&mut b, 19349663);
    let c_f0 = cf(&mut b, 0.0);
    let c_inv = cf(&mut b, 1.0 / 1024.0);
    let c_step = cf(&mut b, 1.5 / 64.0);
    let c_off = cf(&mut b, -0.25);
    let c_i1 = ci(&mut b, 1);
    let c_i0 = ci(&mut b, 0);
    let c_u1 = k[1];
    let c_u0 = k[0];
    let c_lyr = cu(&mut b, 7);

    let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
    b.begin_block(None).unwrap();
    let lid = b.load(t_v3u, None, v_lid, None, []).unwrap();
    let wid = b.load(t_v3u, None, v_wid, None, []).unwrap();
    let gx = b.composite_extract(t_u32, None, lid, [0]).unwrap();
    let gy = b.composite_extract(t_u32, None, wid, [0]).unwrap();
    let zz = b.composite_extract(t_u32, None, wid, [1]).unwrap();
    let mut pcw = Vec::new();
    for i in 0..8usize {
        let p = b.access_chain(t_p_pc_u32, None, v_pc, [cs[i]]).unwrap();
        pcw.push(b.load(t_u32, None, p, None, []).unwrap());
    }
    let (img_idx, out_base, pw, ph) = (pcw[0], pcw[1], pcw[2], pcw[3]);
    // hash fractions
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
    let fz = frac(&mut b, Some(c_u20));
    let gxf = b.convert_u_to_f(t_f32, None, gx).unwrap();
    let gyf = b.convert_u_to_f(t_f32, None, gy).unwrap();
    let ux = b.f_add(t_f32, None, gxf, fx).unwrap();
    let ux = b.f_mul(t_f32, None, ux, c_step).unwrap();
    let u = b.f_add(t_f32, None, ux, c_off).unwrap();
    let vy = b.f_add(t_f32, None, gyf, fy).unwrap();
    let vy = b.f_mul(t_f32, None, vy, c_step).unwrap();
    let v = b.f_add(t_f32, None, vy, c_off).unwrap();
    let coord = match kind {
        Kind::D2 => b.composite_construct(t_v2f, None, [u, v]).unwrap(),
        Kind::Arr => {
            let l = b.bitwise_and(t_u32, None, gx, c_u7).unwrap();
            let lf = b.convert_u_to_f(t_f32, None, l).unwrap();
            b.composite_construct(t_v3f, None, [u, v, lf]).unwrap()
        }
        Kind::D3 => {
            let xr = b.bitwise_xor(t_u32, None, gx, gy).unwrap();
            let xr = b.bitwise_and(t_u32, None, xr, c_u63).unwrap();
            let xf = b.convert_u_to_f(t_f32, None, xr).unwrap();
            let wz = b.f_add(t_f32, None, xf, fz).unwrap();
            let wz = b.f_mul(t_f32, None, wz, c_step).unwrap();
            let w = b.f_add(t_f32, None, wz, c_off).unwrap();
            b.composite_construct(t_v3f, None, [u, v, w]).unwrap()
        }
    };
    // output index base: out_base + ((z * 4096 + gy * 64 + gx) * 4)
    let zg = b.i_mul(t_u32, None, zz, c_grid).unwrap();
    let ry = b.i_mul(t_u32, None, gy, c_u64).unwrap();
    let cell = b.i_add(t_u32, None, zg, ry).unwrap();
    let cell = b.i_add(t_u32, None, cell, gx).unwrap();
    let cell4 = b.i_mul(t_u32, None, cell, c_u4).unwrap();
    let base_idx = b.i_add(t_u32, None, out_base, cell4).unwrap();
    let in_sample = b.u_less_than(t_bool, None, zz, c_sample_end).unwrap();
    let in_gather = b.u_less_than(t_bool, None, zz, c_gather_end).unwrap();

    let l_a = b.id();
    let l_else = b.id();
    let l_b = b.id();
    let l_c = b.id();
    let l_minner = b.id();
    let l_mouter = b.id();
    b.selection_merge(l_mouter, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(in_sample, l_a, l_else, []).unwrap();

    // A: sample
    b.begin_block(Some(l_a)).unwrap();
    {
        let s = b.u_div(t_u32, None, zz, c_nl_u).unwrap();
        let l = b.u_mod(t_u32, None, zz, c_nl_u).unwrap();
        let pl = b.access_chain(t_p_priv_f, None, v_lods, [l]).unwrap();
        let lod = b.load(t_f32, None, pl, None, []).unwrap();
        let pi = b.access_chain(t_p_img, None, v_imgs, [img_idx]).unwrap();
        let im = b.load(t_img, None, pi, None, []).unwrap();
        let ps = b.access_chain(t_p_smp, None, v_smps, [s]).unwrap();
        let sm = b.load(t_smp, None, ps, None, []).unwrap();
        let si = b.sampled_image(t_simg, None, im, sm).unwrap();
        let res = b.image_sample_explicit_lod(t_v4e, None, si, coord, spirv::ImageOperands::LOD, [Operand::IdRef(lod)]).unwrap();
        store4(&mut b, t_u32, t_elem, uint, t_p_sb_u32, v_out, k[0], res, base_idx, &k);
        b.branch(l_mouter).unwrap();
    }
    b.begin_block(Some(l_else)).unwrap();
    b.selection_merge(l_minner, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(in_gather, l_b, l_c, []).unwrap();
    // B: gather component 0 at LOD 0
    b.begin_block(Some(l_b)).unwrap();
    {
        let s = b.i_sub(t_u32, None, zz, c_sample_end).unwrap();
        let pi = b.access_chain(t_p_img, None, v_imgs, [img_idx]).unwrap();
        let im = b.load(t_img, None, pi, None, []).unwrap();
        let ps = b.access_chain(t_p_smp, None, v_smps, [s]).unwrap();
        let sm = b.load(t_smp, None, ps, None, []).unwrap();
        let si = b.sampled_image(t_simg, None, im, sm).unwrap();
        let res = if gather {
            b.image_gather(t_v4e, None, si, coord, c_u0, Some(spirv::ImageOperands::LOD), [Operand::IdRef(c_f0)]).unwrap()
        } else if uint {
            b.composite_construct(t_v4u, None, [c_u0, c_u0, c_u0, c_u0]).unwrap()
        } else {
            b.composite_construct(t_v4f, None, [c_f0, c_f0, c_f0, c_f0]).unwrap()
        };
        store4(&mut b, t_u32, t_elem, uint, t_p_sb_u32, v_out, k[0], res, base_idx, &k);
        b.branch(l_minner).unwrap();
    }
    // C: fetch mip z - 48; x = gx * max(w >> m, 1) / 64; layer 1 (array) or slice 0 (3D)
    b.begin_block(Some(l_c)).unwrap();
    {
        let m = b.i_sub(t_u32, None, zz, c_gather_end).unwrap();
        let wm = b.shift_right_logical(t_u32, None, pw, m).unwrap();
        let hm = b.shift_right_logical(t_u32, None, ph, m).unwrap();
        let wl = b.u_less_than(t_bool, None, wm, c_u1).unwrap();
        let hl = b.u_less_than(t_bool, None, hm, c_u1).unwrap();
        let wm = b.select(t_u32, None, wl, c_u1, wm).unwrap();
        let hm = b.select(t_u32, None, hl, c_u1, hm).unwrap();
        let x = b.i_mul(t_u32, None, gx, wm).unwrap();
        let x = b.u_div(t_u32, None, x, c_u64).unwrap();
        let y = b.i_mul(t_u32, None, gy, hm).unwrap();
        let y = b.u_div(t_u32, None, y, c_u64).unwrap();
        let xi = b.bitcast(t_i32, None, x).unwrap();
        let yi = b.bitcast(t_i32, None, y).unwrap();
        let fc = match kind {
            Kind::D2 => b.composite_construct(t_v2i, None, [xi, yi]).unwrap(),
            Kind::Arr => b.composite_construct(t_v3i, None, [xi, yi, c_i1]).unwrap(),
            Kind::D3 => b.composite_construct(t_v3i, None, [xi, yi, c_i0]).unwrap(),
        };
        let mi = b.bitcast(t_i32, None, m).unwrap();
        let pi = b.access_chain(t_p_img, None, v_imgs, [img_idx]).unwrap();
        let im = b.load(t_img, None, pi, None, []).unwrap();
        let res = b.image_fetch(t_v4e, None, im, fc, Some(spirv::ImageOperands::LOD), [Operand::IdRef(mi)]).unwrap();
        store4(&mut b, t_u32, t_elem, uint, t_p_sb_u32, v_out, k[0], res, base_idx, &k);
        b.branch(l_minner).unwrap();
    }
    b.begin_block(Some(l_minner)).unwrap();
    b.branch(l_mouter).unwrap();
    b.begin_block(Some(l_mouter)).unwrap();
    let _ = c_lyr;
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::GLCompute, f, "main", [v_lid, v_wid, v_imgs, v_smps, v_out, v_pc, v_lods]);
    b.execution_mode(f, spirv::ExecutionMode::LocalSize, [64, 1, 1]);
    b.module().assemble()
}

// ---------------------------------------------------------------------------------------------
// The render-target draw (rspirv): a full-screen triangle and the pattern of `rt_pixel` (id 100).
// ---------------------------------------------------------------------------------------------

fn build_rt_vs() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let t_void = b.type_void();
    let t_fn = b.type_function(t_void, []);
    let t_u32 = b.type_int(32, 0);
    let t_f32 = b.type_float(32, None);
    let t_v4f = b.type_vector(t_f32, 4);
    let t_p_in_u = b.type_pointer(None, spirv::StorageClass::Input, t_u32);
    let t_p_out_v4 = b.type_pointer(None, spirv::StorageClass::Output, t_v4f);
    let v_vi = b.variable(t_p_in_u, None, spirv::StorageClass::Input, None);
    let v_pos = b.variable(t_p_out_v4, None, spirv::StorageClass::Output, None);
    b.decorate(v_vi, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::VertexIndex)]);
    b.decorate(v_pos, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::Position)]);
    let c1 = b.constant_bit32(t_u32, 1);
    let c2 = b.constant_bit32(t_u32, 2);
    let f2 = b.constant_bit32(t_f32, 2.0f32.to_bits());
    let fm1 = b.constant_bit32(t_f32, (-1.0f32).to_bits());
    let f0 = b.constant_bit32(t_f32, 0.0f32.to_bits());
    let f1 = b.constant_bit32(t_f32, 1.0f32.to_bits());
    let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
    b.begin_block(None).unwrap();
    let vi = b.load(t_u32, None, v_vi, None, []).unwrap();
    let sh = b.shift_left_logical(t_u32, None, vi, c1).unwrap();
    let xb = b.bitwise_and(t_u32, None, sh, c2).unwrap();
    let yb = b.bitwise_and(t_u32, None, vi, c2).unwrap();
    let xf = b.convert_u_to_f(t_f32, None, xb).unwrap();
    let yf = b.convert_u_to_f(t_f32, None, yb).unwrap();
    let x = b.f_mul(t_f32, None, xf, f2).unwrap();
    let x = b.f_add(t_f32, None, x, fm1).unwrap();
    let y = b.f_mul(t_f32, None, yf, f2).unwrap();
    let y = b.f_add(t_f32, None, y, fm1).unwrap();
    let pos = b.composite_construct(t_v4f, None, [x, y, f0, f1]).unwrap();
    b.store(v_pos, pos, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::Vertex, f, "main", [v_vi, v_pos]);
    b.module().assemble()
}

fn build_rt_fs() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let t_void = b.type_void();
    let t_fn = b.type_function(t_void, []);
    let t_bool = b.type_bool();
    let t_u32 = b.type_int(32, 0);
    let t_f32 = b.type_float(32, None);
    let t_v4f = b.type_vector(t_f32, 4);
    let t_p_in_v4 = b.type_pointer(None, spirv::StorageClass::Input, t_v4f);
    let t_p_out_v4 = b.type_pointer(None, spirv::StorageClass::Output, t_v4f);
    let v_frag = b.variable(t_p_in_v4, None, spirv::StorageClass::Input, None);
    let v_out = b.variable(t_p_out_v4, None, spirv::StorageClass::Output, None);
    b.decorate(v_frag, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::FragCoord)]);
    b.decorate(v_out, spirv::Decoration::Location, [Operand::LiteralBit32(0)]);
    let cu = |b: &mut Builder, v: u32| b.constant_bit32(t_u32, v);
    let cf = |b: &mut Builder, v: f32| b.constant_bit32(t_f32, v.to_bits());
    let (m1, m2, m3) = (cu(&mut b, 73856093), cu(&mut b, 19349663), cu(&mut b, 0x9E37_79B1));
    let (m4, m5) = (cu(&mut b, 0x85EB_CA6B), cu(&mut b, 0xC2B2_AE35));
    let (s13, s16, s20) = (cu(&mut b, 13), cu(&mut b, 16), cu(&mut b, 20));
    let (k0, k1, k2, k3, k4, k7, k15, k1023) = (cu(&mut b, 0), cu(&mut b, 1), cu(&mut b, 2), cu(&mut b, 3), cu(&mut b, 4), cu(&mut b, 7), cu(&mut b, 15), cu(&mut b, 1023));
    let (f0, f1, inv1024, inv16) = (cf(&mut b, 0.0), cf(&mut b, 1.0), cf(&mut b, 1.0 / 1024.0), cf(&mut b, 1.0 / 16.0));
    let (c_clear0, c_clear1, c_clear2, c_clear3) = (cf(&mut b, RT_CLEAR[0]), cf(&mut b, RT_CLEAR[1]), cf(&mut b, RT_CLEAR[2]), cf(&mut b, RT_CLEAR[3]));
    let cch = [k0, k1, k2, k3];
    let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
    b.begin_block(None).unwrap();
    let fc = b.load(t_v4f, None, v_frag, None, []).unwrap();
    let fx = b.composite_extract(t_f32, None, fc, [0]).unwrap();
    let fy = b.composite_extract(t_f32, None, fc, [1]).unwrap();
    let ix = b.convert_f_to_u(t_u32, None, fx).unwrap();
    let iy = b.convert_f_to_u(t_u32, None, fy).unwrap();
    let tx = b.shift_right_logical(t_u32, None, ix, k4).unwrap();
    let ty = b.shift_right_logical(t_u32, None, iy, k4).unwrap();
    let hashc = |b: &mut Builder, a: u32, bb: u32, c: u32| -> u32 {
        let x1 = b.i_mul(t_u32, None, a, m1).unwrap();
        let x2 = b.i_mul(t_u32, None, bb, m2).unwrap();
        let x3 = b.i_mul(t_u32, None, c, m3).unwrap();
        let h = b.bitwise_xor(t_u32, None, x1, x2).unwrap();
        let h = b.bitwise_xor(t_u32, None, h, x3).unwrap();
        let h = b.i_mul(t_u32, None, h, m4).unwrap();
        let sh = b.shift_right_logical(t_u32, None, h, s13).unwrap();
        let h = b.bitwise_xor(t_u32, None, h, sh).unwrap();
        let h = b.i_mul(t_u32, None, h, m5).unwrap();
        let sh = b.shift_right_logical(t_u32, None, h, s16).unwrap();
        b.bitwise_xor(t_u32, None, h, sh).unwrap()
    };
    let unit = |b: &mut Builder, h: u32| -> u32 {
        let m = b.bitwise_and(t_u32, None, h, k1023).unwrap();
        let f = b.convert_u_to_f(t_f32, None, m).unwrap();
        b.f_mul(t_f32, None, f, inv1024).unwrap()
    };
    let hk = hashc(&mut b, tx, ty, k7);
    let hk = b.shift_right_logical(t_u32, None, hk, s20).unwrap();
    let kind = b.bitwise_and(t_u32, None, hk, k3).unwrap();
    let is0 = b.i_equal(t_bool, None, kind, k0).unwrap();
    let is1 = b.i_equal(t_bool, None, kind, k1).unwrap();
    let is2 = b.i_equal(t_bool, None, kind, k2).unwrap();
    let tsum = b.i_add(t_u32, None, tx, ty).unwrap();
    let tpar = b.bitwise_and(t_u32, None, tsum, k1).unwrap();
    let odd = b.i_equal(t_bool, None, tpar, k1).unwrap();
    let v_bw = b.select(t_f32, None, odd, f1, f0).unwrap();
    let ix15 = b.bitwise_and(t_u32, None, ix, k15).unwrap();
    let iy15 = b.bitwise_and(t_u32, None, iy, k15).unwrap();
    let isum = b.i_add(t_u32, None, ix, iy).unwrap();
    let is15 = b.bitwise_and(t_u32, None, isum, k15).unwrap();
    let g0 = b.convert_u_to_f(t_f32, None, ix15).unwrap();
    let g0 = b.f_mul(t_f32, None, g0, inv16).unwrap();
    let g1 = b.convert_u_to_f(t_f32, None, iy15).unwrap();
    let g1 = b.f_mul(t_f32, None, g1, inv16).unwrap();
    let g2 = b.convert_u_to_f(t_f32, None, is15).unwrap();
    let g2 = b.f_mul(t_f32, None, g2, inv16).unwrap();
    let grad = [g0, g1, g2, f1];
    let mut ch = [0u32; 4];
    for c in 0..4 {
        let v0 = hashc(&mut b, tx, ty, cch[c]);
        let v0 = unit(&mut b, v0);
        let v3 = hashc(&mut b, ix, iy, cch[c]);
        let v3 = unit(&mut b, v3);
        let r = b.select(t_f32, None, is2, grad[c], v3).unwrap();
        let r = b.select(t_f32, None, is1, v_bw, r).unwrap();
        ch[c] = b.select(t_f32, None, is0, v0, r).unwrap();
    }
    let _ = (c_clear0, c_clear1, c_clear2, c_clear3);
    let col = b.composite_construct(t_v4f, None, ch).unwrap();
    b.store(v_out, col, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::Fragment, f, "main", [v_frag, v_out]);
    b.execution_mode(f, spirv::ExecutionMode::OriginUpperLeft, []);
    b.module().assemble()
}

// ---------------------------------------------------------------------------------------------
// The pixel-shader pass: OpImageSampleImplicitLod, the LOD comes from the derivatives of the coordinate over the 2 x 2 quad.
// Push constants: [image slot, sampler index, w, h, d, anisotropic (0/1), 0, 0]. FragCoord x / 32 is the scale index k: the
// footprint is 2^k texels per pixel (the anisotropic sampler is drawn 8:1 stretched in x). The result words go to an RGBA32UI
// render target unchanged.
// ---------------------------------------------------------------------------------------------

fn build_pix_fs(kind: Kind, uint: bool) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let t_void = b.type_void();
    let t_fn = b.type_function(t_void, []);
    let t_u32 = b.type_int(32, 0);
    let t_f32 = b.type_float(32, None);
    let t_v2f = b.type_vector(t_f32, 2);
    let t_v3f = b.type_vector(t_f32, 3);
    let t_v4f = b.type_vector(t_f32, 4);
    let t_v4u = b.type_vector(t_u32, 4);
    let t_bool = b.type_bool();
    let t_elem = if uint { t_u32 } else { t_f32 };
    let t_v4e = if uint { t_v4u } else { t_v4f };
    let (dim, arrayed) = match kind {
        Kind::D2 => (spirv::Dim::Dim2D, 0),
        Kind::Arr => (spirv::Dim::Dim2D, 1),
        Kind::D3 => (spirv::Dim::Dim3D, 0),
    };
    let t_img = b.type_image(t_elem, dim, 2, arrayed, 0, 1, spirv::ImageFormat::Unknown, None);
    let t_smp = b.type_sampler();
    let t_simg = b.type_sampled_image(t_img);
    let cu = |b: &mut Builder, v: u32| b.constant_bit32(t_u32, v);
    let cf = |b: &mut Builder, v: f32| b.constant_bit32(t_f32, v.to_bits());
    let c_nv = cu(&mut b, NV as u32);
    let c_nsp = cu(&mut b, NSP as u32);
    let t_arr_img = b.type_array(t_img, c_nv);
    let t_arr_smp = b.type_array(t_smp, c_nsp);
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
    let t_pc = b.type_struct([t_u32; 8]);
    b.decorate(t_pc, spirv::Decoration::Block, []);
    for i in 0..8u32 {
        b.member_decorate(t_pc, i, spirv::Decoration::Offset, lit(i * 4));
    }
    let t_p_pc = b.type_pointer(None, spirv::StorageClass::PushConstant, t_pc);
    let t_p_pc_u32 = b.type_pointer(None, spirv::StorageClass::PushConstant, t_u32);
    let v_pc = b.variable(t_p_pc, None, spirv::StorageClass::PushConstant, None);
    let t_p_in_v4 = b.type_pointer(None, spirv::StorageClass::Input, t_v4f);
    let t_p_out_v4u = b.type_pointer(None, spirv::StorageClass::Output, t_v4u);
    let v_frag = b.variable(t_p_in_v4, None, spirv::StorageClass::Input, None);
    let v_out = b.variable(t_p_out_v4u, None, spirv::StorageClass::Output, None);
    b.decorate(v_frag, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::FragCoord)]);
    b.decorate(v_out, spirv::Decoration::Location, lit(0));
    let (c0, c1, c5, c7, c31) = (cu(&mut b, 0), cu(&mut b, 1), cu(&mut b, 5), cu(&mut b, 7), cu(&mut b, 31));
    let cs: Vec<u32> = (0..8u32).map(|i| cu(&mut b, i)).collect();
    let (f_half, f_eighth) = (cf(&mut b, 0.5), cf(&mut b, 0.125));
    let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
    b.begin_block(None).unwrap();
    let mut pcw = Vec::new();
    for i in 0..8usize {
        let p = b.access_chain(t_p_pc_u32, None, v_pc, [cs[i]]).unwrap();
        pcw.push(b.load(t_u32, None, p, None, []).unwrap());
    }
    let (img_idx, smp_idx, pw, ph, pd, an) = (pcw[0], pcw[1], pcw[2], pcw[3], pcw[4], pcw[5]);
    let fc = b.load(t_v4f, None, v_frag, None, []).unwrap();
    let fx = b.composite_extract(t_f32, None, fc, [0]).unwrap();
    let fy = b.composite_extract(t_f32, None, fc, [1]).unwrap();
    let ix = b.convert_f_to_u(t_u32, None, fx).unwrap();
    let iy = b.convert_f_to_u(t_u32, None, fy).unwrap();
    let k = b.shift_right_logical(t_u32, None, ix, c5).unwrap();
    let cx = b.bitwise_and(t_u32, None, ix, c31).unwrap();
    let cy = b.bitwise_and(t_u32, None, iy, c31).unwrap();
    let one_k = b.shift_left_logical(t_u32, None, c1, k).unwrap();
    let fxk = b.convert_u_to_f(t_f32, None, one_k).unwrap();
    let wf = b.convert_u_to_f(t_f32, None, pw).unwrap();
    let hf = b.convert_u_to_f(t_f32, None, ph).unwrap();
    let df = b.convert_u_to_f(t_f32, None, pd).unwrap();
    let cxf = b.convert_u_to_f(t_f32, None, cx).unwrap();
    let cxf = b.f_add(t_f32, None, cxf, f_half).unwrap();
    let cyf = b.convert_u_to_f(t_f32, None, cy).unwrap();
    let cyf = b.f_add(t_f32, None, cyf, f_half).unwrap();
    let is_an = b.i_equal(t_bool, None, an, c1).unwrap();
    let fxk8 = b.f_mul(t_f32, None, fxk, f_eighth).unwrap();
    let fyk = b.select(t_f32, None, is_an, fxk8, fxk).unwrap();
    let un = b.f_mul(t_f32, None, cxf, fxk).unwrap();
    let u = b.f_div(t_f32, None, un, wf).unwrap();
    let vn = b.f_mul(t_f32, None, cyf, fyk).unwrap();
    let v = b.f_div(t_f32, None, vn, hf).unwrap();
    let coord = match kind {
        Kind::D2 => b.composite_construct(t_v2f, None, [u, v]).unwrap(),
        Kind::Arr => {
            let l = b.bitwise_and(t_u32, None, cx, c7).unwrap();
            let lf = b.convert_u_to_f(t_f32, None, l).unwrap();
            b.composite_construct(t_v3f, None, [u, v, lf]).unwrap()
        }
        Kind::D3 => {
            let wn = b.f_mul(t_f32, None, cyf, fxk).unwrap();
            let w = b.f_div(t_f32, None, wn, df).unwrap();
            b.composite_construct(t_v3f, None, [u, v, w]).unwrap()
        }
    };
    let pi = b.access_chain(t_p_img, None, v_imgs, [img_idx]).unwrap();
    let im = b.load(t_img, None, pi, None, []).unwrap();
    let ps = b.access_chain(t_p_smp, None, v_smps, [smp_idx]).unwrap();
    let sm = b.load(t_smp, None, ps, None, []).unwrap();
    let si = b.sampled_image(t_simg, None, im, sm).unwrap();
    let res = b.image_sample_implicit_lod(t_v4e, None, si, coord, None, []).unwrap();
    let out = if uint { res } else { b.bitcast(t_v4u, None, res).unwrap() };
    b.store(v_out, out, None, []).unwrap();
    let _ = c0;
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::Fragment, f, "main", [v_frag, v_out]);
    b.execution_mode(f, spirv::ExecutionMode::OriginUpperLeft, []);
    b.module().assemble()
}

// ---------------------------------------------------------------------------------------------
// Vulkan plumbing
// ---------------------------------------------------------------------------------------------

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
    icc: bool, // VK_EXT_image_compression_control enabled
}

type R<T> = Result<T, String>;
fn ve<T>(r: ash::prelude::VkResult<T>, what: &str) -> R<T> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

impl Ctx {
    unsafe fn new() -> R<Ctx> {
        let entry = ve(ash::Entry::load().map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED), "load")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let inst = ve(entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None), "create_instance")?;
        let pds = ve(inst.enumerate_physical_devices(), "enumerate")?;
        let mut pick = None;
        for &pd in &pds {
            let p = inst.get_physical_device_properties(pd);
            if p.vendor_id == 0x1002 && p.device_id == 0x164E {
                pick = Some((pd, p));
            }
        }
        let (pd, props) = pick.ok_or("no device 0x1002:0x164E")?;
        let mut dbp = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut dbp).push_next(&mut drv);
        inst.get_physical_device_properties2(pd, &mut p2);
        let mut dbf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut dbf).push_next(&mut f12);
        inst.get_physical_device_features2(pd, &mut f2);
        if dbf.descriptor_buffer == 0 || f12.buffer_device_address == 0 {
            return Err("descriptorBuffer or bufferDeviceAddress missing".into());
        }
        let exts = ve(inst.enumerate_device_extension_properties(pd), "dev exts")?;
        let has = |n: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str().map(|x| x == n).unwrap_or(false));
        if !has(ash::ext::descriptor_buffer::NAME) || !has(c"VK_AMD_texture_gather_bias_lod") {
            return Err("extension missing".into());
        }
        let qf = inst.get_physical_device_queue_family_properties(pd).iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER)).ok_or("no queue")? as u32;
        let pri = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&pri)];
        let mut en_db = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        let mut en12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let feats = vk::PhysicalDeviceFeatures::default().texture_compression_bc(true).shader_sampled_image_array_dynamic_indexing(true).sampler_anisotropy(true);
        let mut icf = vk::PhysicalDeviceImageCompressionControlFeaturesEXT::default();
        let mut f2b = vk::PhysicalDeviceFeatures2::default().push_next(&mut icf);
        inst.get_physical_device_features2(pd, &mut f2b);
        if f2b.features.sampler_anisotropy == 0 {
            return Err("samplerAnisotropy missing".into());
        }
        let icc = has(ash::ext::image_compression_control::NAME) && icf.image_compression_control != 0;
        let mut en_icc = vk::PhysicalDeviceImageCompressionControlFeaturesEXT::default().image_compression_control(true);
        let mut en13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let mut en2 = vk::PhysicalDeviceFeatures2::default().features(feats).push_next(&mut en12).push_next(&mut en_db).push_next(&mut en13);
        let mut names = vec![ash::ext::descriptor_buffer::NAME.as_ptr(), c"VK_AMD_texture_gather_bias_lod".as_ptr()];
        if icc {
            names.push(ash::ext::image_compression_control::NAME.as_ptr());
            en2 = en2.push_next(&mut en_icc);
        }
        let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&names).push_next(&mut en2);
        let dev = ve(inst.create_device(pd, &dci, None), "create_device")?;
        let q = dev.get_device_queue(qf, 0);
        let db = ash::ext::descriptor_buffer::Device::new(&inst, &dev);
        let mp = inst.get_physical_device_memory_properties(pd);
        let pool = ve(dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None), "pool")?;
        let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        let dname = std::ffi::CStr::from_ptr(drv.driver_info.as_ptr()).to_string_lossy().into_owned();
        let info = format!(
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
        ) + &format!("; image_compression_control extension+feature: {}; device extensions with compress/external in the name: {:?}", icc, exts.iter().filter_map(|e| e.extension_name_as_c_str().ok()).map(|c| c.to_string_lossy().into_owned()).filter(|n| n.contains("ompress") || n.contains("external")).collect::<Vec<_>>());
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
            icc,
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
        self.image_desc_l(view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
    }
    unsafe fn image_desc_l(&self, view: vk::ImageView, layout: vk::ImageLayout) -> R<[u32; 8]> {
        if self.sz_img != 32 {
            return Err(format!("sampled image descriptor is {} bytes, not 32", self.sz_img));
        }
        let ii = vk::DescriptorImageInfo::default().image_view(view).image_layout(layout);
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

// ---------------------------------------------------------------------------------------------
// Analysis
// ---------------------------------------------------------------------------------------------

fn sec_of(z: usize) -> (usize, usize, usize) {
    // (section, sampler/mip, lod)
    if z < NS * NL {
        (0, z / NL, z % NL)
    } else if z < NS * NL + NS {
        (1, z - NS * NL, 0)
    } else {
        (2, z - NS * NL - NS, 0)
    }
}

struct Diff {
    texels: [u64; 3],  // texels compared per section
    differ: [u64; 3],  // texels differing per section
    first: Option<String>,
}
impl Diff {
    fn total(&self) -> u64 {
        self.differ.iter().sum()
    }
    fn short(&self) -> String {
        format!("sample {}/{} gather {}/{} fetch {}/{}", self.differ[0], self.texels[0], self.differ[1], self.texels[1], self.differ[2], self.texels[2])
    }
}

fn diff(a: &[u32], b: &[u32]) -> Diff {
    let mut d = Diff { texels: [0; 3], differ: [0; 3], first: None };
    for z in 0..NZ {
        let (sec, sub, lod) = sec_of(z);
        for cell in 0..GRID {
            let o = (z * GRID + cell) * 4;
            d.texels[sec] += 1;
            if a[o..o + 4] != b[o..o + 4] {
                d.differ[sec] += 1;
                if d.first.is_none() {
                    d.first = Some(format!("{} sub {} lod {} cell (gx {}, gy {}): {:08x?} vs {:08x?}", SECT[sec], sub, lod, cell % 64, cell / 64, &a[o..o + 4], &b[o..o + 4]));
                }
            }
        }
    }
    d
}

fn fnv(a: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in a {
        for b in w.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn words_bytes(a: &[u32]) -> Vec<u8> {
    a.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn hex8(w: &[u32]) -> String {
    w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ")
}

// ---------------------------------------------------------------------------------------------
// CPU expectations: gather (4 texels per lookup, per component), nearest sample, fetch
// ---------------------------------------------------------------------------------------------

#[derive(Default, Clone)]
struct Res {
    n: u64,   // lookups compared
    amb: u64, // lookups left out: the footprint is within 1/64 texel of a texel edge (hardware fixed-point rounding)
    bad: u64,
    first: Option<String>,
}
impl Res {
    fn s(&self) -> String {
        format!("{}/{} wrong (+{} edge lookups left out){}", self.bad, self.n, self.amb, self.first.as_ref().map(|f| format!(" first: {f}")).unwrap_or_default())
    }
    fn add(&mut self, o: &Res) {
        self.n += o.n;
        self.amb += o.amb;
        self.bad += o.bad;
        if self.first.is_none() {
            self.first = o.first.clone();
        }
    }
}

/// The coordinates the shader builds for grid cell (gx, gy): the same f32 operations in the same order.
fn coords(gx: u32, gy: u32) -> (f32, f32) {
    let h = gx.wrapping_mul(73856093) ^ gy.wrapping_mul(19349663);
    let fx = (h & 1023) as f32 * (1.0 / 1024.0);
    let fy = ((h >> 10) & 1023) as f32 * (1.0 / 1024.0);
    let u = ((gx as f32 + fx) * (1.5 / 64.0)) + (-0.25);
    let v = ((gy as f32 + fy) * (1.5 / 64.0)) + (-0.25);
    (u, v)
}
fn addr_i(i: i64, n: u32, repeat: bool) -> u32 {
    if repeat {
        i.rem_euclid(n as i64) as u32
    } else {
        i.clamp(0, n as i64 - 1) as u32
    }
}
/// Samplers 0, 1 clamp; 2, 3 repeat; 4, 5 are the title S# (clamp fields 0 = wrap).
fn repeat_of(s: usize) -> bool {
    s == 2 || s == 3 || s >= 4
}
fn layer_of(t: &Tex, gx: u32) -> u32 {
    if t.kind == Kind::Arr {
        (gx & 7).min(t.d - 1)
    } else {
        0
    }
}
fn oi(z: usize, gx: u32, gy: u32) -> usize {
    (z * GRID + gy as usize * 64 + gx as usize) * 4
}
fn texel_words(t: &Tex, layer: u32, i: i64, j: i64, repeat: bool) -> Option<[Option<u32>; 4]> {
    expect_fetch(t, 0, layer, addr_i(j, t.h, repeat), addr_i(i, t.w, repeat))
}
/// Component `c` of an expected texel; the missing channels of a one-channel format read 0 (G, B) here.
fn comp_of(t: &Tex, e: &[Option<u32>; 4], c: usize) -> Option<u32> {
    if c >= 1 && (t.cls == Cls::U32 || t.cls == Cls::D32) {
        Some(0)
    } else {
        e[c]
    }
}
fn edge(x: f64) -> (i64, bool) {
    let f = x.floor();
    let fr = x - f;
    (f as i64, fr < 1.0 / 64.0 || fr > 63.0 / 64.0)
}

/// Gather of component `comp`: the 4 words of each lookup must be the texels (i0,j1) (i1,j1) (i1,j0) (i0,j0) (Vulkan
/// gather order) of mip 0. Not for BC or 3D.
fn chk_gather(t: &Tex, o: &[u32], comp: usize, samplers: std::ops::Range<usize>) -> Res {
    let mut r = Res::default();
    if t.kind == Kind::D3 || matches!(t.cls, Cls::Bc1 | Cls::Bc7) {
        return r;
    }
    for s in samplers {
        for gy in 0..64u32 {
            for gx in 0..64u32 {
                let (u, v) = coords(gx, gy);
                let (i0, ax) = edge(u as f64 * t.w as f64 - 0.5);
                let (j0, ay) = edge(v as f64 * t.h as f64 - 0.5);
                if ax || ay {
                    r.amb += 1;
                    continue;
                }
                let layer = layer_of(t, gx);
                let rp = repeat_of(s);
                let order = [(i0, j0 + 1), (i0 + 1, j0 + 1), (i0 + 1, j0), (i0, j0)];
                let base = oi(NS * NL + s, gx, gy);
                r.n += 1;
                let mut bad = false;
                for (k, &(i, j)) in order.iter().enumerate() {
                    let e = texel_words(t, layer, i, j, rp).unwrap();
                    if let Some(w) = comp_of(t, &e, comp) {
                        if o[base + k] != w {
                            bad = true;
                        }
                    }
                }
                if bad {
                    r.bad += 1;
                    if r.first.is_none() {
                        r.first = Some(format!("sampler {s} cell ({gx},{gy}) layer {layer} coord ({u},{v}): got {:08x?}", &o[base..base + 4]));
                    }
                }
            }
        }
    }
    r
}

/// Nearest-filter sample at the given sampler indexes and LOD indexes that select mip 0: the texel floor(u*w), floor(v*h).
fn chk_sample(t: &Tex, o: &[u32], samplers: &[usize], lods: std::ops::Range<usize>) -> Res {
    let mut r = Res::default();
    if t.kind == Kind::D3 || matches!(t.cls, Cls::Bc1 | Cls::Bc7) {
        return r;
    }
    for &s in samplers {
        for li in lods.clone() {
            for gy in 0..64u32 {
                for gx in 0..64u32 {
                    let (u, v) = coords(gx, gy);
                    let (i, ax) = edge(u as f64 * t.w as f64);
                    let (j, ay) = edge(v as f64 * t.h as f64);
                    if ax || ay {
                        r.amb += 1;
                        continue;
                    }
                    let layer = layer_of(t, gx);
                    let e = texel_words(t, layer, i, j, repeat_of(s)).unwrap();
                    let base = oi(s * NL + li, gx, gy);
                    r.n += 1;
                    if (0..4).any(|c| e[c].map(|w| o[base + c] != w).unwrap_or(false)) {
                        r.bad += 1;
                        if r.first.is_none() {
                            r.first = Some(format!("sampler {s} lod {} cell ({gx},{gy}) texel ({},{}): got {:08x?} want {:08x?}", LODS[li], addr_i(i, t.w, repeat_of(s)), addr_i(j, t.h, repeat_of(s)), &o[base..base + 4], e));
                        }
                    }
                }
            }
        }
    }
    r
}

/// Fetch of mips 0..`mips` at the grid positions the shader uses, against the uploaded or drawn data.
fn chk_fetch(t: &Tex, o: &[u32], mips: usize) -> Res {
    let mut r = Res::default();
    for m in 0..mips.min(NF) {
        let (w, h, _) = mip_dims(t, m as u32);
        for gy in 0..64usize {
            for gx in 0..64usize {
                let x = (gx as u32 * w) / 64;
                let y = (gy as u32 * h) / 64;
                let z = if t.kind == Kind::Arr { 1 } else { 0 };
                let Some(e) = expect_fetch(t, m as u32, z, y, x) else { continue };
                let b = ((NS * NL + NS + m) * GRID + gy * 64 + gx) * 4;
                r.n += 1;
                if (0..4).any(|c| e[c].map(|ev| ev != o[b + c]).unwrap_or(false)) {
                    r.bad += 1;
                    if r.first.is_none() {
                        r.first = Some(format!("mip {m} ({x},{y}): got {:08x?} want {:08x?}", &o[b..b + 4], e));
                    }
                }
            }
        }
    }
    r
}

/// Lookups of the gather section whose 4 words differ between two outputs.
fn gather_diff(a: &[u32], b: &[u32]) -> (u64, u64) {
    let (mut n, mut d) = (0u64, 0u64);
    for s in 0..NS {
        for c in 0..GRID {
            let o = ((NS * NL + s) * GRID + c) * 4;
            n += 1;
            if a[o..o + 4] != b[o..o + 4] {
                d += 1;
            }
        }
    }
    (n, d)
}

#[derive(Default, Clone)]
struct Verdict {
    driver_clear: bool,
    readback_bad: u64,
    variants: u64,
    differing_variants: u64,
    differing_texels: u64,
    first: Option<String>,
    x_min: Option<u64>,
    b_min: Option<u64>,
    fetch_note: String,
    run_hash: u64,
    // the pixel pass (implicit LOD)
    pix_variants: u64,
    pix_differing_variants: u64,
    pix_differing_px: u64,
    pix_first: Option<String>,
    px_x_min: Option<u64>,
    px_b_min: Option<u64>,
    pix_unwritten: u64,
    mip_note: String,
    mips_seen: Vec<u32>,
    w6_bit21: [u32; 2],
    pix_hash: u64,
    /// One tab-separated row per descriptor variant run: pass, texture, view, round, slot, bit25, bank, hash, differing.
    rows: Vec<String>,
    /// What the probe requires of itself (live controls, DCC bit, more than one mip chosen); reported, asserted by the test.
    problems: Vec<String>,
}

struct TexOut {
    hashes: [u64; NV],
}

// ---------------------------------------------------------------------------------------------
// The pixel pass: pipelines, descriptor buffers, the render target and its readback buffer
// ---------------------------------------------------------------------------------------------

struct Pix {
    sl0: vk::DescriptorSetLayout,
    sl1: vk::DescriptorSetLayout,
    pl: vk::PipelineLayout,
    pipes: Vec<vk::Pipeline>,
    res: Buf,
    samp: Buf,
    off_img: u64,
    rt: vk::Image,
    rtmem: vk::DeviceMemory,
    rtv: vk::ImageView,
    rbuf: Buf,
}

impl Pix {
    unsafe fn new(cx: &Ctx, sdesc: &[[u32; 4]]) -> R<Pix> {
        let dev = &cx.dev;
        let fs = vk::ShaderStageFlags::FRAGMENT;
        let l0 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(NV as u32).stage_flags(fs)];
        let l1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(NSP as u32).stage_flags(fs)];
        let sl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l0), None), "pix dsl0")?;
        let sl1 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l1), None), "pix dsl1")?;
        let pcr = [vk::PushConstantRange::default().stage_flags(fs).offset(0).size(32)];
        let sls = [sl0, sl1];
        let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None), "pix pipeline layout")?;
        let vs_code = build_rt_vs();
        let vs = ve(dev.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_code), None, Site::Test), "pix vs")?;
        let mut pipes = Vec::new();
        for &(kd, ui) in &[(Kind::D2, false), (Kind::D2, true), (Kind::Arr, false), (Kind::D3, false)] {
            let code = build_pix_fs(kd, ui);
            let fsm = ve(dev.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Test), "pix fs")?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(fs).module(fsm).name(c"main"),
            ];
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let cba = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cba);
            let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
            let fmts = [vk::Format::R32G32B32A32_UINT];
            let mut pr = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
            let gci = [vk::GraphicsPipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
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
            let p = dev.work_graphics_pipelines(vk::PipelineCache::null(), &gci, None, Site::Test).map_err(|(_, e)| format!("create_graphics_pipelines: {e:?}"))?;
            pipes.push(p[0]);
            dev.destroy_shader_module(fsm, None);
        }
        dev.destroy_shader_module(vs, None);
        let size0 = align_up(cx.db.get_descriptor_set_layout_size(sl0), cx.desc_align);
        let off_img = cx.db.get_descriptor_set_layout_binding_offset(sl0, 0);
        let size1 = align_up(cx.db.get_descriptor_set_layout_size(sl1), cx.desc_align);
        let off_samp = cx.db.get_descriptor_set_layout_binding_offset(sl1, 0);
        let res = cx.buf(size0.max(4096), vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?;
        let samp = cx.buf(size1.max(4096), vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT, true)?;
        assert_eq!(sdesc.len(), NSP);
        for (i, w) in sdesc.iter().enumerate() {
            for j in 0..4 {
                std::ptr::copy_nonoverlapping(w[j].to_le_bytes().as_ptr(), samp.ptr.add(off_samp as usize + i * 16 + j * 4), 4);
            }
        }
        // render target
        let rt = ve(
            dev.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R32G32B32A32_UINT)
                    .extent(vk::Extent3D { width: PW, height: PH, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            ),
            "pix rt",
        )?;
        let rq = dev.get_image_memory_requirements(rt);
        let mt = cx.mem_type(rq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
        let rtmem = ve(dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(mt), None), "pix rt mem")?;
        ve(dev.bind_image_memory(rt, rtmem, 0), "pix rt bind")?;
        let rtv = ve(
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default().image(rt).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R32G32B32A32_UINT).subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }),
                None,
            ),
            "pix rt view",
        )?;
        let rbuf = cx.buf(PW as u64 * PH as u64 * 16, vk::BufferUsageFlags::TRANSFER_DST, false)?;
        Ok(Pix { sl0, sl1, pl, pipes, res, samp, off_img, rt, rtmem, rtv, rbuf })
    }

    /// One round: the NV image descriptors `var`, every (slot, sampler) drawn as one strip. Returns the readback words (valid until the next round).
    unsafe fn round<'a>(&'a self, cx: &Ctx, kind_idx: usize, tx: &Tex, var: &[[u32; 8]; NV]) -> R<&'a [u32]> {
        let dev = &cx.dev;
        for i in 0..NV {
            for j in 0..8 {
                let o = self.off_img as usize + i * 32 + j * 4;
                std::ptr::copy_nonoverlapping(var[i][j].to_le_bytes().as_ptr(), self.res.ptr.add(o), 4);
            }
        }
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        cx.submit(|cb| {
            let b1 = [vk::ImageMemoryBarrier::default().image(self.rt).subresource_range(range).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::DependencyFlags::empty(), &[], &[], &b1);
            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(self.rtv)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { color: vk::ClearColorValue { uint32: [PIX_SENTINEL; 4] } })];
            let ri = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: PW, height: PH } }).layer_count(1).color_attachments(&att);
            dev.cmd_begin_rendering(cb, &ri);
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.pipes[kind_idx]);
            let bi = [
                vk::DescriptorBufferBindingInfoEXT::default().address(self.res.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                vk::DescriptorBufferBindingInfoEXT::default().address(self.samp.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
            ];
            cx.db.cmd_bind_descriptor_buffers(cb, &bi);
            cx.db.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::GRAPHICS, self.pl, 0, &[0, 1], &[0, 0]);
            for v in 0..NV {
                for s in 0..NSP {
                    let pc: [u32; 8] = [v as u32, s as u32, tx.w, tx.h, tx.d, (s == ANISO_IDX) as u32, 0, 0];
                    let bytes: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
                    dev.cmd_push_constants(cb, self.pl, vk::ShaderStageFlags::FRAGMENT, 0, &bytes);
                    let y = ((v * NSP + s) as u32 * PCELL) as i32;
                    dev.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: y as f32, width: PW as f32, height: PCELL as f32, min_depth: 0.0, max_depth: 1.0 }]);
                    dev.cmd_set_scissor(cb, 0, &[vk::Rect2D { offset: vk::Offset2D { x: 0, y }, extent: vk::Extent2D { width: PW, height: PCELL } }]);
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                }
            }
            dev.cmd_end_rendering(cb);
            let b2 = [vk::ImageMemoryBarrier::default().image(self.rt).subresource_range(range).old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL).src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &b2);
            let reg = [vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 }).image_extent(vk::Extent3D { width: PW, height: PH, depth: 1 })];
            dev.cmd_copy_image_to_buffer(cb, self.rt, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, self.rbuf.buf, &reg);
            let b3 = [vk::BufferMemoryBarrier::default().buffer(self.rbuf.buf).size(vk::WHOLE_SIZE).src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[], &b3, &[]);
        })?;
        Ok(std::slice::from_raw_parts(self.rbuf.ptr as *const u32, (PW * PH * 4) as usize))
    }

    unsafe fn free(self, cx: &Ctx) {
        let dev = &cx.dev;
        for p in self.pipes {
            dev.destroy_pipeline(p, None);
        }
        dev.destroy_pipeline_layout(self.pl, None);
        dev.destroy_descriptor_set_layout(self.sl0, None);
        dev.destroy_descriptor_set_layout(self.sl1, None);
        dev.destroy_image_view(self.rtv, None);
        dev.destroy_image(self.rt, None);
        dev.free_memory(self.rtmem, None);
        cx.free_buf(self.res);
        cx.free_buf(self.samp);
        cx.free_buf(self.rbuf);
    }
}

/// Pixels (of 4 words) that differ between two variant regions, and the first of them as (sampler, scale k, x, y).
fn pix_diff(a: &[u32], b: &[u32]) -> (u64, Option<String>) {
    let mut n = 0u64;
    let mut first = None;
    for px in 0..(PW * PVH) as usize {
        let o = px * 4;
        if a[o..o + 4] != b[o..o + 4] {
            n += 1;
            if first.is_none() {
                let (x, y) = (px as u32 % PW, px as u32 / PW);
                first = Some(format!("sampler {} scale k={} cell px ({},{}): {:08x?} vs {:08x?}", y / PCELL, x / PCELL, x % PCELL, y % PCELL, &a[o..o + 4], &b[o..o + 4]));
            }
        }
    }
    (n, first)
}

/// Pixels of a variant region that kept the clear sentinel in all four words (not written by the draw).
fn pix_unwritten(a: &[u32]) -> u64 {
    a.chunks_exact(4).filter(|c| c.iter().all(|&w| w == PIX_SENTINEL)).count() as u64
}

/// For the nearest-filter, nearest-mip, clamp sampler (index 0): which mip level of the texture each pixel's result equals, per
/// scale k. Only for 2D and array textures of a format this file decodes. `slot0` is variant slot 0's region of the readback.
/// Returns (text, set of mips that matched anywhere).
fn pix_mip_hist(t: &Tex, slot0: &[u32]) -> (String, Vec<u32>) {
    if t.kind == Kind::D3 || matches!(t.cls, Cls::Bc1 | Cls::Bc7) {
        return ("mip identification: not decoded for this format".to_string(), vec![]);
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut txt = String::new();
    for k in 0..NSC as u32 {
        let mut hist = vec![0u64; t.mips as usize];
        let (mut none, mut amb, mut multi) = (0u64, 0u64, 0u64);
        for cy in 0..PCELL {
            for cx in 0..PCELL {
                let fxk = (1u32 << k) as f64;
                let u = (cx as f64 + 0.5) * fxk / t.w as f64;
                let v = (cy as f64 + 0.5) * fxk / t.h as f64;
                let layer = if t.kind == Kind::Arr { (cx & 7).min(t.d - 1) } else { 0 };
                let o = ((cy * PW + k * PCELL + cx) * 4) as usize; // sampler 0 is the first strip of the variant region
                let got = &slot0[o..o + 4];
                let mut matched = Vec::new();
                let mut ambiguous = false;
                for m in 0..t.mips {
                    let (wm, hm, _) = mip_dims(t, m);
                    let (i, ax) = edge(u * wm as f64);
                    let (j, ay) = edge(v * hm as f64);
                    if ax || ay {
                        ambiguous = true;
                        continue;
                    }
                    let e = expect_fetch(t, m, layer, addr_i(j, hm, false), addr_i(i, wm, false)).unwrap();
                    if (0..4).all(|c| e[c].map(|w| w == got[c]).unwrap_or(true)) {
                        matched.push(m);
                    }
                }
                match matched.len() {
                    1 => {
                        hist[matched[0] as usize] += 1;
                        seen.insert(matched[0]);
                    }
                    0 if ambiguous => amb += 1,
                    0 => none += 1,
                    _ => multi += 1,
                }
            }
        }
        let cells: Vec<String> = hist.iter().enumerate().filter(|&(_, &n)| n > 0).map(|(m, n)| format!("mip{m}:{n}")).collect();
        txt += &format!(" k{k}[{} none {none} edge {amb} multi {multi}]", cells.join(" "));
    }
    (format!("sampler 0 (nearest, mip nearest) result equals mip:{txt}"), seen.into_iter().collect())
}

// ---------------------------------------------------------------------------------------------
// One run: a fresh device, every texture
// ---------------------------------------------------------------------------------------------

unsafe fn run_once(run: usize, outdir: &Path, v: &mut Vec<(String, Verdict)>) -> R<Vec<(String, TexOut)>> {
    let cx = Ctx::new()?;
    println!("run {run}: {}", cx.info);
    let dev = &cx.dev;
    // shaders and pipelines
    let kinds: [(Kind, bool); 4] = [(Kind::D2, false), (Kind::D2, true), (Kind::Arr, false), (Kind::D3, false)];
    let stages = vk::ShaderStageFlags::COMPUTE;
    let l0 = [
        vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(NV as u32).stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stages),
    ];
    let l1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(NS as u32).stage_flags(stages)];
    let sl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l0), None), "dsl0")?;
    let sl1 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l1), None), "dsl1")?;
    let pcr = [vk::PushConstantRange::default().stage_flags(stages).offset(0).size(32)];
    let sls = [sl0, sl1];
    let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None), "pipeline layout")?;
    let mut pipes = Vec::new();
    for (i, &(kd, ui)) in kinds.iter().enumerate() {
        let code = build_shader(kd, ui);
        if run == 0 {
            if let Ok(val) = std::env::var("RL_SPIRV_VAL") {
                let p = std::env::temp_dir().join(format!("rlprobe-{i}-{}.spv", std::process::id()));
                std::fs::write(&p, words_bytes(&code)).ok();
                let o = std::process::Command::new(&val).args(["--target-env", "vulkan1.3"]).arg(&p).output();
                let _ = std::fs::remove_file(&p);
                println!("spirv-val shader {i}: {:?}", o.map(|o| (o.status.code(), String::from_utf8_lossy(&o.stderr).to_string())));
            }
        }
        let sm = ve(dev.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Test), "shader module")?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(stages).module(sm).name(c"main");
        let ci = [vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(stage).layout(pl)];
        let p = dev.work_compute_pipelines(vk::PipelineCache::null(), &ci, None, Site::Test).map_err(|(_, e)| format!("create_compute_pipelines {i}: {e:?}"))?;
        pipes.push(p[0]);
        dev.destroy_shader_module(sm, None);
    }
    // layout sizes and offsets
    let size0 = align_up(cx.db.get_descriptor_set_layout_size(sl0), cx.desc_align);
    let off_img = cx.db.get_descriptor_set_layout_binding_offset(sl0, 0);
    let off_sbuf = cx.db.get_descriptor_set_layout_binding_offset(sl0, 1);
    let size1 = align_up(cx.db.get_descriptor_set_layout_size(sl1), cx.desc_align);
    let off_samp = cx.db.get_descriptor_set_layout_binding_offset(sl1, 0);
    println!("  layout: set0 size {size0} images@{off_img} storage@{off_sbuf}; set1 size {size1} samplers@{off_samp}");
    let res_buf = cx.buf(size0.max(4096), vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?;
    let samp_buf = cx.buf(size1.max(4096), vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT, true)?;
    let out_buf = cx.buf((NV * VAR_WORDS * 4) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
    // samplers
    let mk = |mag: vk::Filter, mode: vk::SamplerAddressMode| -> R<vk::Sampler> {
        ve(
            dev.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(mag)
                    .min_filter(mag)
                    .mipmap_mode(if mag == vk::Filter::LINEAR { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
                    .address_mode_u(mode)
                    .address_mode_v(mode)
                    .address_mode_w(mode)
                    .min_lod(0.0)
                    .max_lod(16.0)
                    .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
                None,
            ),
            "sampler",
        )
    };
    let smps = [mk(vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE)?, mk(vk::Filter::LINEAR, vk::SamplerAddressMode::CLAMP_TO_EDGE)?, mk(vk::Filter::NEAREST, vk::SamplerAddressMode::REPEAT)?, mk(vk::Filter::LINEAR, vk::SamplerAddressMode::REPEAT)?];
    let mut sdesc: Vec<[u32; 4]> = Vec::new();
    for s in smps {
        sdesc.push(cx.sampler_desc(s)?);
    }
    for t in TITLE_S {
        sdesc.push(t);
    }
    println!("  samplers (words): {}", sdesc.iter().map(|w| hex8(w)).collect::<Vec<_>>().join(" | "));
    // the anisotropic sampler of the pixel pass: the driver's own words (linear, mip linear, clamp, max anisotropy 16)
    let aniso = ve(
        dev.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .anisotropy_enable(true)
                .max_anisotropy(16.0)
                .min_lod(0.0)
                .max_lod(16.0)
                .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
            None,
        ),
        "aniso sampler",
    )?;
    let mut sdesc_p = sdesc.clone();
    sdesc_p.insert(ANISO_IDX, cx.sampler_desc(aniso)?);
    println!("  pixel pass samplers (words): {}", sdesc_p.iter().map(|w| hex8(w)).collect::<Vec<_>>().join(" | "));
    let aniso_differs = sdesc_p[ANISO_IDX] != sdesc_p[1];
    println!("  anisotropic sampler words differ from the linear clamp sampler's: {aniso_differs}");
    let pix = Pix::new(&cx, &sdesc_p)?;
    for (i, w) in sdesc.iter().enumerate() {
        for j in 0..4 {
            std::ptr::copy_nonoverlapping(w[j].to_le_bytes().as_ptr(), samp_buf.ptr.add(off_samp as usize + i * 16 + j * 4), 4);
        }
    }
    // storage buffer descriptor
    let ai = vk::DescriptorAddressInfoEXT::default().address(out_buf.addr).range(out_buf.size).format(vk::Format::UNDEFINED);
    let gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER).data(vk::DescriptorDataEXT { p_storage_buffer: &ai });
    let mut sb = vec![0u8; cx.sz_sbuf];
    cx.db.get_descriptor(&gi, &mut sb);
    std::ptr::copy_nonoverlapping(sb.as_ptr(), res_buf.ptr.add(off_sbuf as usize), sb.len());
    let samp_snapshot: Vec<u8> = std::slice::from_raw_parts(samp_buf.ptr, size1 as usize).to_vec();
    let sbuf_snapshot = sb.clone();

    let mut outs = Vec::new();
    for tx in texes() {
        let kind_idx = match (tx.kind, tx.cls == Cls::U32) {
            (Kind::D2, false) => 0,
            (Kind::D2, true) => 1,
            (Kind::Arr, _) => 2,
            (Kind::D3, _) => 3,
        };
        // image
        let (it, extent, layers) = match tx.kind {
            Kind::D3 => (vk::ImageType::TYPE_3D, vk::Extent3D { width: tx.w, height: tx.h, depth: tx.d }, 1),
            Kind::Arr => (vk::ImageType::TYPE_2D, vk::Extent3D { width: tx.w, height: tx.h, depth: 1 }, tx.d),
            Kind::D2 => (vk::ImageType::TYPE_2D, vk::Extent3D { width: tx.w, height: tx.h, depth: 1 }, 1),
        };
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        if tx.color_attach {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        let img = ve(
            dev.create_image(
                &vk::ImageCreateInfo::default().image_type(it).format(tx.fmt).extent(extent).mip_levels(tx.mips).array_layers(layers).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            ),
            &format!("create_image {}", tx.name),
        )?;
        let rq = dev.get_image_memory_requirements(img);
        let mt = cx.mem_type(rq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
        let imem = ve(dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(mt), None), "alloc image")?;
        ve(dev.bind_image_memory(img, imem, 0), "bind image")?;
        let aspect = if tx.cls == Cls::D32 { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        let vt = match tx.kind {
            Kind::D3 => vk::ImageViewType::TYPE_3D,
            Kind::Arr => vk::ImageViewType::TYPE_2D_ARRAY,
            Kind::D2 => vk::ImageViewType::TYPE_2D,
        };
        let mkview = |base: u32, cnt: u32| -> R<vk::ImageView> {
            ve(
                dev.create_image_view(
                    &vk::ImageViewCreateInfo::default().image(img).view_type(vt).format(tx.fmt).subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: base, level_count: cnt, base_array_layer: 0, layer_count: layers }),
                    None,
                ),
                "view",
            )
        };
        let full = mkview(0, tx.mips)?;
        let sub = mkview(1, 2)?;
        // upload
        let (bytes, regs) = fill(&tx);
        let stg = cx.buf(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, false)?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), stg.ptr, bytes.len());
        let full_range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: tx.mips, base_array_layer: 0, layer_count: layers };
        cx.submit(|cb| {
            let b1 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(full_range).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &b1);
            dev.cmd_copy_buffer_to_image(cb, stg.buf, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regs);
            let b2 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(full_range).old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &b2);
        })?;
        cx.free_buf(stg);
        // descriptors
        let dfull = cx.image_desc(full)?;
        let dsub = cx.image_desc(sub)?;
        // Variants: slot 0 the driver's own words; slots 1..=17 the same with T# word 5 bit 25 (LOD_HDW_CNT_EN) and word 6
        // bits 7:0 (COUNTER_BANK_ID) patched; slot 18 control X (dst_sel x/y swapped), slot 19 control B (base level + 1).
        // Every (bit25, bank) pair of 2 x 256 is run, over the full view and a sub-range view.
        let mut list: Vec<(u32, u32)> = Vec::new();
        for b25 in 0..2u32 {
            for bank in 0..256u32 {
                if (b25, bank) != (0, 0) {
                    list.push((b25, bank));
                }
            }
        }
        let patch = |mut w: [u32; 8], b25: u32, bank: u32| {
            w[5] = (w[5] & !(1 << 25)) | (b25 << 25);
            w[6] = (w[6] & !0xFF) | bank;
            w
        };
        println!("{}: driver T# full {}", tx.name, hex8(&dfull));
        println!("{}: driver T# view(base 1, 2 levels) {}", tx.name, hex8(&dsub));
        let mut vd = Verdict::default();
        vd.pix_hash = 0xcbf2_9ce4_8422_2325;
        // w6 bit 21 is COMPRESSION_EN (Mesa gfx10-rsrc.json, SQ_IMG_RSRC_WORD6)
        vd.w6_bit21 = [(dfull[6] >> 21) & 1, (dsub[6] >> 21) & 1];
        println!("{}: w6 bit 21 (COMPRESSION_EN) full view {} sub view {}; w6 {:08x} / {:08x}", tx.name, vd.w6_bit21[0], vd.w6_bit21[1], dfull[6], dsub[6]);
        if tx.id == 1 && vd.w6_bit21[0] != 1 {
            vd.problems.push(format!("{}: w6 bit 21 (COMPRESSION_EN) of the full view is {}, not 1: no DCC claim can be made", tx.name, vd.w6_bit21[0]));
        }
        if !aniso_differs {
            vd.problems.push("the anisotropic sampler's words equal the linear sampler's: the anisotropy field is not live".to_string());
        }
        vd.driver_clear = (dfull[5] & (1 << 25)) == 0 && (dfull[6] & 0xFF) == 0 && (dsub[5] & (1 << 25)) == 0 && (dsub[6] & 0xFF) == 0;
        let mut run_hash = 0xcbf2_9ce4_8422_2325u64;
        let mut first_round_v0: Option<Vec<u32>> = None;
        for (vi, base) in [dfull, dsub].iter().enumerate() {
            for (ri, chunk) in list.chunks(NV - 3).enumerate() {
                let mut var = [[0u32; 8]; NV];
                var[0] = *base;
                for k in 1..NV - 2 {
                    var[k] = *base;
                }
                for (k, &(b25, bank)) in chunk.iter().enumerate() {
                    var[1 + k] = patch(*base, b25, bank);
                }
                var[NV - 2] = {
                    let mut w = *base;
                    let (x, y) = (w[3] & 7, (w[3] >> 3) & 7);
                    w[3] = (w[3] & !0x3F) | y | (x << 3);
                    w
                };
                var[NV - 1] = {
                    let mut w = *base;
                    let bl = (w[3] >> 12) & 0xF;
                    w[3] = (w[3] & !(0xF << 12)) | (((bl + 1) & 0xF) << 12);
                    w
                };
                let mut written = vec![0u8; size0 as usize];
                std::ptr::copy_nonoverlapping(res_buf.ptr, written.as_mut_ptr(), size0 as usize);
                for i in 0..NV {
                    for j in 0..8 {
                        let o = off_img as usize + i * 32 + j * 4;
                        written[o..o + 4].copy_from_slice(&var[i][j].to_le_bytes());
                    }
                }
                std::ptr::copy_nonoverlapping(written.as_ptr(), res_buf.ptr, size0 as usize);
                std::ptr::write_bytes(out_buf.ptr, 0xA5, out_buf.size as usize);
                cx.submit(|cb| {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipes[kind_idx]);
                    let bi = [
                        vk::DescriptorBufferBindingInfoEXT::default().address(res_buf.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                        vk::DescriptorBufferBindingInfoEXT::default().address(samp_buf.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
                    ];
                    cx.db.cmd_bind_descriptor_buffers(cb, &bi);
                    cx.db.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[0, 1], &[0, 0]);
                    for v in 0..NVO {
                        let pc: [u32; 8] = [v as u32, (v * VAR_WORDS) as u32, tx.w, tx.h, tx.d, 0, 0, 0];
                        let bytes: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
                        dev.cmd_push_constants(cb, pl, stages, 0, &bytes);
                        dev.cmd_dispatch(cb, 64, NZ as u32, 1);
                    }
                })?;
                let now = std::slice::from_raw_parts(res_buf.ptr, size0 as usize);
                vd.readback_bad += (now != &written[..] || std::slice::from_raw_parts(samp_buf.ptr, size1 as usize) != &samp_snapshot[..] || std::slice::from_raw_parts(res_buf.ptr.add(off_sbuf as usize), sbuf_snapshot.len()) != &sbuf_snapshot[..]) as u64;
                let o: &[u32] = std::slice::from_raw_parts(out_buf.ptr as *const u32, NV * VAR_WORDS);
                let vo = |i: usize| &o[i * VAR_WORDS..(i + 1) * VAR_WORDS];
                let h0 = fnv(vo(0));
                run_hash = (run_hash ^ h0).wrapping_mul(0x100_0000_01b3);
                vd.rows.push(format!("compute\t{}\tview{vi}\tround{ri}\tslot0\t-\t-\t{h0:016x}\t0", tx.name));
                for (k, &(b25, bank)) in chunk.iter().enumerate() {
                    vd.variants += 1;
                    let hk = fnv(vo(1 + k));
                    let dt = if hk != h0 { diff(vo(0), vo(1 + k)).total() } else { 0 };
                    vd.rows.push(format!("compute\t{}\tview{vi}\tround{ri}\tvariant\t{b25}\t{bank}\t{hk:016x}\t{dt}", tx.name));
                    if hk != h0 {
                        let d = diff(vo(0), vo(1 + k));
                        vd.differing_variants += 1;
                        vd.differing_texels += d.total();
                        if vd.first.is_none() {
                            vd.first = Some(format!("view {vi} bit25 {b25} bank {bank:#x}: {} first: {}", d.short(), d.first.clone().unwrap_or_default()));
                        }
                    }
                }
                // the sampling must be live: controls X and B have to differ from slot 0
                let (dx, db) = (diff(vo(0), vo(NV - 2)).total(), diff(vo(0), vo(NV - 1)).total());
                vd.x_min = vd.x_min.map_or(Some(dx), |m| Some(m.min(dx)));
                vd.b_min = vd.b_min.map_or(Some(db), |m| Some(m.min(db)));
                vd.rows.push(format!("compute\t{}\tview{vi}\tround{ri}\tcontrol_dst_sel_swap\t-\t-\t{:016x}\t{dx}", tx.name, fnv(vo(NV - 2))));
                vd.rows.push(format!("compute\t{}\tview{vi}\tround{ri}\tcontrol_base_level_plus1\t-\t-\t{:016x}\t{db}", tx.name, fnv(vo(NV - 1))));
                // ---- the pixel pass over the same descriptors: implicit LOD, several scales, an anisotropic sampler ----
                {
                    let po = pix.round(&cx, kind_idx, &tx, &var)?;
                    let pv = |i: usize| &po[i * PIX_VAR_WORDS..(i + 1) * PIX_VAR_WORDS];
                    vd.pix_unwritten += pix_unwritten(po);
                    let ph0 = fnv(pv(0));
                    vd.pix_hash = (vd.pix_hash ^ ph0).wrapping_mul(0x100_0000_01b3);
                    vd.rows.push(format!("pixel\t{}\tview{vi}\tround{ri}\tslot0\t-\t-\t{ph0:016x}\t0", tx.name));
                    for (k, &(b25, bank)) in chunk.iter().enumerate() {
                        vd.pix_variants += 1;
                        let hk = fnv(pv(1 + k));
                        let n = if hk != ph0 {
                            let (n, first) = pix_diff(pv(0), pv(1 + k));
                            vd.pix_differing_variants += 1;
                            vd.pix_differing_px += n;
                            if vd.pix_first.is_none() {
                                vd.pix_first = Some(format!("view {vi} bit25 {b25} bank {bank:#x}: {} pixels, first {}", n, first.unwrap_or_default()));
                            }
                            n
                        } else {
                            0
                        };
                        vd.rows.push(format!("pixel\t{}\tview{vi}\tround{ri}\tvariant\t{b25}\t{bank}\t{hk:016x}\t{n}", tx.name));
                    }
                    let (px, _) = pix_diff(pv(0), pv(NV - 2));
                    let (pb, _) = pix_diff(pv(0), pv(NV - 1));
                    vd.px_x_min = vd.px_x_min.map_or(Some(px), |m| Some(m.min(px)));
                    vd.px_b_min = vd.px_b_min.map_or(Some(pb), |m| Some(m.min(pb)));
                    vd.rows.push(format!("pixel\t{}\tview{vi}\tround{ri}\tcontrol_dst_sel_swap\t-\t-\t{:016x}\t{px}", tx.name, fnv(pv(NV - 2))));
                    vd.rows.push(format!("pixel\t{}\tview{vi}\tround{ri}\tcontrol_base_level_plus1\t-\t-\t{:016x}\t{pb}", tx.name, fnv(pv(NV - 1))));
                    if ri == 0 {
                        let (txt, seen) = pix_mip_hist(&tx, pv(0));
                        vd.mip_note += &format!("view {vi}: {txt}; ");
                        let decodable = !(tx.kind == Kind::D3 || matches!(tx.cls, Cls::Bc1 | Cls::Bc7));
                        if decodable && seen.len() < 2 {
                            vd.problems.push(format!("{} view {vi}: the pixel pass picked {} mip(s) {:?} for sampler 0 over the 6 scales", tx.name, seen.len(), seen));
                        }
                        for m in seen {
                            if !vd.mips_seen.contains(&m) {
                                vd.mips_seen.push(m);
                            }
                        }
                    }
                }
                // slot 0 itself against the uploaded data (fetch section), non-BC formats
                if first_round_v0.is_none() {
                    first_round_v0 = Some(vo(0).to_vec());
                }
                if vi == 0 && vd.fetch_note.is_empty() {
                    let v1 = vo(0);
                    let (mut n, mut bad) = (0u64, 0u64);
                    for m in 0..(tx.mips as usize).min(NF) {
                        let (w, h, _) = mip_dims(&tx, m as u32);
                        for gy in 0..64usize {
                            for gx in 0..64usize {
                                let x = (gx as u32 * w) / 64;
                                let y = (gy as u32 * h) / 64;
                                let z = if tx.kind == Kind::Arr { 1 } else { 0 };
                                let Some(e) = expect_fetch(&tx, m as u32, z, y, x) else { continue };
                                let oo = ((NS * NL + NS + m) * GRID + gy * 64 + gx) * 4;
                                n += 1;
                                if (0..4).any(|c| e[c].map(|ev| ev != v1[oo + c]).unwrap_or(false)) {
                                    bad += 1;
                                }
                            }
                        }
                    }
                    vd.fetch_note = if n == 0 { "fetch vs uploaded data: BC format, not decoded here".to_string() } else { format!("slot 0 fetch vs uploaded data: {bad} mismatches of {n}") };
                }
            }
        }
        vd.run_hash = run_hash;
        for (what, v) in [("compute control dst_sel swap", vd.x_min), ("compute control base level + 1", vd.b_min), ("pixel control dst_sel swap", vd.px_x_min), ("pixel control base level + 1", vd.px_b_min)] {
            if v.unwrap_or(0) == 0 {
                vd.problems.push(format!("{}: {what} did not differ from slot 0 in some round: the sampling is not live", tx.name));
            }
        }
        if vd.pix_unwritten != 0 {
            vd.problems.push(format!("{}: {} pixels of the pixel pass kept the clear sentinel", tx.name, vd.pix_unwritten));
        }
        println!(
            "  {} variants (bit25 x bank, two views): differing from slot 0: {} variants, {} texels{}; descriptor-buffer readback mismatches {}; controls differ from slot 0 by at least X {:?} B {:?} texels; driver words clear {}; {}",
            vd.variants,
            vd.differing_variants,
            vd.differing_texels,
            vd.first.as_ref().map(|f| format!(" (first {f})")).unwrap_or_default(),
            vd.readback_bad,
            vd.x_min,
            vd.b_min,
            vd.driver_clear,
            vd.fetch_note
        );
        println!(
            "  pixel pass (implicit LOD, 7 samplers incl. anisotropic, 6 scales): {} variants, differing from slot 0: {} variants, {} pixels{}; controls differ from slot 0 by at least X {:?} B {:?} pixels; unwritten pixels {}; {}",
            vd.pix_variants,
            vd.pix_differing_variants,
            vd.pix_differing_px,
            vd.pix_first.as_ref().map(|f| format!(" (first {f})")).unwrap_or_default(),
            vd.px_x_min,
            vd.px_b_min,
            vd.pix_unwritten,
            vd.mip_note
        );
        let hashes = [run_hash; NV];
        v.push((tx.name.to_string(), vd));
        outs.push((tx.name.to_string(), TexOut { hashes }));
        dev.destroy_image_view(full, None);
        dev.destroy_image_view(sub, None);
        dev.destroy_image(img, None);
        dev.free_memory(imem, None);
    }
    std::fs::write(outdir.join("samplers.bin"), sdesc_p.iter().flat_map(|w| words_bytes(w)).collect::<Vec<u8>>()).ok();
    let mut tsv = String::from("pass\ttexture\tview\tround\tslot\tbit25\tbank\thash_fnv64\tdiffering_vs_slot0\n");
    for (_, vd) in v.iter() {
        for r in &vd.rows {
            tsv += r;
            tsv.push('\n');
        }
    }
    std::fs::write(outdir.join("variants.tsv"), tsv).map_err(|e| format!("write variants.tsv: {e}"))?;
    pix.free(&cx);
    dev.destroy_sampler(aniso, None);
    for s in smps {
        dev.destroy_sampler(s, None);
    }
    for p in pipes {
        dev.destroy_pipeline(p, None);
    }
    dev.destroy_pipeline_layout(pl, None);
    dev.destroy_descriptor_set_layout(sl0, None);
    dev.destroy_descriptor_set_layout(sl1, None);
    cx.free_buf(res_buf);
    cx.free_buf(samp_buf);
    cx.free_buf(out_buf);
    dev.destroy_command_pool(cx.pool, None);
    dev.destroy_device(None);
    cx.inst.destroy_instance(None);
    Ok(outs)
}

#[test]
#[ignore]
fn lodcnt_probe() {
    let root = PathBuf::from(std::env::var_os("LODCNT_PROBE_OUT").expect("set LODCNT_PROBE_OUT to a new output folder: the probe refuses to run without it"));
    assert!(!root.exists(), "LODCNT_PROBE_OUT must be a new folder: evidence is never overwritten");
    std::fs::create_dir_all(&root).unwrap();
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let mut runs: Vec<Vec<(String, TexOut)>> = Vec::new();
    let mut verdicts: Vec<Vec<(String, Verdict)>> = Vec::new();
    let mut failed: Option<String> = None;
    for run in 0..2usize {
        let dir = root.join(format!("run{run}-{stamp}"));
        std::fs::create_dir(&dir).unwrap();
        let mut v = Vec::new();
        match unsafe { run_once(run, &dir, &mut v) } {
            Ok(o) => {
                runs.push(o);
                verdicts.push(v);
            }
            Err(e) => {
                println!("RUN {run} FAILED: {e}");
                failed = Some(e);
                verdicts.push(v);
                break;
            }
        }
    }
    let mut sum: Vec<String> = Vec::new();
    sum.push("--- summary ---".to_string());
    if let Some(f) = &failed {
        sum.push(format!("UNKNOWN: a run failed ({f}); a device loss would be an effect that cannot be interpreted"));
    }
    let mut problems: Vec<String> = Vec::new();
    for (r, vs) in verdicts.iter().enumerate() {
        for (n, v) in vs {
            sum.push(format!(
                "run {r} {n}: compute: variants {} differing {} (texels {}) | readback mismatches {} | controls X>={:?} B>={:?} | driver clear {} | {}",
                v.variants, v.differing_variants, v.differing_texels, v.readback_bad, v.x_min, v.b_min, v.driver_clear, v.fetch_note
            ));
            sum.push(format!(
                "run {r} {n}: pixel (implicit LOD): variants {} differing {} (pixels {}) | controls X>={:?} B>={:?} pixels | unwritten {} | mips seen {:?} | w6 bit21 (COMPRESSION_EN) full {} sub {}",
                v.pix_variants, v.pix_differing_variants, v.pix_differing_px, v.px_x_min, v.px_b_min, v.pix_unwritten, v.mips_seen, v.w6_bit21[0], v.w6_bit21[1]
            ));
            for p in &v.problems {
                problems.push(format!("run {r} {p}"));
            }
        }
    }
    if runs.len() == 2 {
        let same = runs[0].iter().zip(runs[1].iter()).all(|((_, a), (_, b))| a.hashes[0] == b.hashes[0]);
        sum.push(format!("run0 vs run1 compute hash identical for every texture: {same}"));
        let psame = verdicts[0].iter().zip(verdicts[1].iter()).all(|((_, a), (_, b))| a.pix_hash == b.pix_hash);
        sum.push(format!("run0 vs run1 pixel hash identical for every texture: {psame}"));
    }
    for p in &problems {
        sum.push(format!("PROBLEM: {p}"));
    }
    for l in &sum {
        println!("{l}");
    }
    std::fs::write(root.join(format!("summary-{stamp}.txt")), sum.join("
") + "
").unwrap();
    assert!(failed.is_none(), "a run failed");
    assert!(problems.is_empty(), "the probe's own requirements failed: {problems:#?}");
}
