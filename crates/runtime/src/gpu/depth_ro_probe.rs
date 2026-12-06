//! M2 bkind depth read-only probe (test only, no product code): a D32_SFLOAT 3840x2160 image that is the pass's
//! read-only depth attachment (depth test on, depth write off, the game's ZFUNC) and is sampled by the pixel stage of the
//! same pass, through the T# words of the game's W053 (title/4-2/1-1: sample_l/lz, gather4_lz, load).
//!
//! Own Vulkan device on vendor 0x1002 / device 0x164E with VK_EXT_descriptor_buffer (as `sampler_probe.rs` of branch
//! rperf-m1-rres-sampler and `rl_probe3.rs` of branch rperf-m1-rlprobe). One image, usage DEPTH_STENCIL_ATTACHMENT |
//! SAMPLED | TRANSFER_DST, known float depth values copied into the depth aspect. The pass is a full-screen triangle at
//! z 0.5 with `EarlyFragmentTests`, so a fragment that fails the depth test never runs the pixel stage and never stores;
//! the render area is a window of the image (four windows, among them the bottom right corner), the scissor is the window.
//! Per fragment the pixel stage stores 9 records of 4 words to a storage buffer: sample_l (LOD from a push constant) and
//! sample_lz (literal LOD 0) with a nearest and a linear sampler, gather4_lz with both, load at a hashed texel and at the
//! fragment's own texel, and a marker. The view is the DEPTH aspect with swizzle RRRR (the game's dst_sel 0x924 is XXXX).
//!
//! Descriptor variants of that view (each run once per window):
//!   D   the driver's own descriptor of the view (vkGetDescriptorEXT with layout DEPTH_STENCIL_READ_ONLY_OPTIMAL);
//!   G0  the game's words `[_, c1600000, 021bc3bf, 91800924, 0, 00700000, 0, 0]` with the base (w0, w1[7:0]) from the
//!       driver, sw_mode (w3[24:20]) from the driver if it differs from the game's 24 (printed as forced), bit 31 = 0;
//!   G1  G0 with bit 31 = 1;
//!   R   the same image in SHADER_READ_ONLY_OPTIMAL with no attachment bound (driver descriptor for that layout).
//! Controls: the depth test rejects about half of the fragments (the CPU predicts which ones); X (the driver words with
//! the channel x select forced to constant 0); the base level + 1 control of round 3 needs two levels and the game's T#
//! has one, so it is not run (round 3 printed it as 0/0 for this T# as well).
//!
//! PASS LINE (set before the first run). PASS needs all of:
//!   1. in every window the set of fragments that wrote (marker present) is the same in D, G0 and G1, and equals the
//!      CPU prediction (z 0.5 against the stored depth under ZFUNC; fragments within 1e-5 of 0.5 are not predicted, they
//!      only have to agree between D, G0 and G1), and the rejected fraction is between 0.35 and 0.65 (the half control;
//!      under ZFUNC 7 ALWAYS no fragment may be rejected);
//!   2. R wrote every fragment of the window;
//!   3. on every fragment D wrote, the 36 words of G0, G1 and R are byte-identical to D's;
//!   4. every nearest-sampler record, load record and gather record of D equals the CPU prediction bit for bit, and the
//!      linear-sampler sample records equal the stored texel bit for bit (a centre sample);
//!   5. control X: on every D fragment the X run has lane x = 0 and lanes y, z, w as D for sample and load records and
//!      all four lanes 0 for gather records, and it differs from D in at least one word per fragment.
//! Any single violation is FAIL and the report says which variant and record differed. The probe runs three configs:
//! A the plan's D32_SFLOAT image with the DB_DEPTH_CONTROL of the 1085 draws (ZFUNC 3), B and C the game's real depth
//! target D32_SFLOAT_S8_UINT (stencil aspect read-only, stencil test on) with ZFUNC 7 (the draw the form admits) and 3
//! (control). The pass line applies to each; the read-only depth form is admitted only if A and B pass. Nothing here is used
//! by the port.
//! Run: `cargo test --release -p dsport depth_ro_probe -- --ignored --nocapture`.
#![allow(clippy::all)]

use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use ash::vk;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv;

const W: u32 = 3840;
const H: u32 = 2160;
/// One run: the depth image's format and the depth/stencil control the pass is made with.
#[derive(Clone, Copy)]
struct Cfg {
    name: &'static str,
    /// D32_SFLOAT_S8_UINT with the stencil test on (ALWAYS, all operations KEEP), as the game's depth target.
    stencil: bool,
    /// DB_DEPTH_CONTROL: bit 1 depth test, bit 2 depth write (off in every config), bits 6:4 ZFUNC.
    dctl: u32,
}
/// A: the plan's image (D32_SFLOAT) with the DB_DEPTH_CONTROL of the 1085 draws per 1-1 screen that sample their own depth
/// target (offline replay registers, `0x6007b3`: stencil test + write, depth test, no depth write, ZFUNC 3 LEQUAL).
/// B: the game's depth target is D32_SFLOAT_S8_UINT (DB_Z_INFO 0xa0000183, DB_STENCIL_INFO 0x20000181) and the one draw per
/// screen that writes neither depth nor stencil has DB_DEPTH_CONTROL `0x7007f3` (depth test ZFUNC 7 ALWAYS, stencil test
/// with both faces ALWAYS) and DB_STENCIL_CONTROL 0 (all operations KEEP): the image, its stencil aspect read-only too,
/// the stencil test on (offline replay registers of 1-1 frame 3, 4-2 frame 2 and the title frame 3, all three the same).
/// C: B with ZFUNC 3, the control that a D32S8 read-only depth attachment is really tested.
const CFGS: [Cfg; 3] = [
    Cfg { name: "A D32_SFLOAT, DB_DEPTH_CONTROL 0x6007b3 (ZFUNC 3)", stencil: false, dctl: 0x0060_07b3 },
    Cfg { name: "B D32_SFLOAT_S8_UINT, DB_DEPTH_CONTROL 0x7007f3 (ZFUNC 7, stencil test)", stencil: true, dctl: 0x0070_07f3 },
    Cfg { name: "C D32_SFLOAT_S8_UINT, ZFUNC 3 with the stencil test (control)", stencil: true, dctl: 0x0070_07b3 },
];
/// The game's T# words w1..w7 (w0, the base, is the driver's): W053.
const GAME_W: [u32; 8] = [0, 0xc160_0000, 0x021b_c3bf, 0x9180_0924, 0, 0x0070_0000, 0, 0];
const BIT31: u32 = 0x8000_0000;
const WIN_W: u32 = 256;
const WIN_H: u32 = 128;
const WINDOWS: [(u32, u32); 4] = [(0, 0), (W - WIN_W, H - WIN_H), (1856, 1048), (1001, 537)];
const SLOTS: usize = 9;
const SLOTW: usize = SLOTS * 4;
const MARK: u32 = 0x600D_F00D;
const SENTINEL: u32 = 0xA5A5_A5A5;
const NFRAG: usize = (WIN_W * WIN_H) as usize;

fn mix32(h: u32) -> u32 {
    let mut a = h ^ (h >> 16);
    a = a.wrapping_mul(0x7feb_352d);
    a ^= a >> 15;
    a = a.wrapping_mul(0x846c_a68b);
    a ^ (a >> 16)
}

/// The stored depth of texel (x, y): a hash into [0, 1) with 24 bits.
fn depth_at(x: u32, y: u32) -> f32 {
    let h = mix32(y.wrapping_mul(4096).wrapping_add(x) ^ 0x5bd1_e995);
    (h & 0xff_ffff) as f32 / 16_777_216.0
}

/// The hashed coordinates of the fragment at (px, py): fetch/sample texel, gather origin, second fetch texel.
struct Hc {
    hx: u32,
    hy: u32,
    gx: u32,
    gy: u32,
    fx: u32,
    fy: u32,
}
fn hc(px: u32, py: u32) -> Hc {
    let h1 = mix32(py.wrapping_mul(4096).wrapping_add(px) ^ 0x0123_4567);
    Hc {
        hx: 1 + mix32(h1.wrapping_add(1)) % (W - 2),
        hy: 1 + mix32(h1.wrapping_add(2)) % (H - 2),
        gx: 1 + mix32(h1.wrapping_add(3)) % (W - 2),
        gy: mix32(h1.wrapping_add(4)) % (H - 1),
        fx: mix32(h1.wrapping_add(5)) % W,
        fy: mix32(h1.wrapping_add(6)) % H,
    }
}

/// The 36 words the pixel stage stores for the fragment at (px, py) with RRRR swizzle and the nominal results.
fn predict(dep: &[f32], px: u32, py: u32) -> [u32; SLOTW] {
    let d = |x: u32, y: u32| dep[(y * W + x) as usize].to_bits();
    let h = hc(px, py);
    let mut o = [0u32; SLOTW];
    let put4 = |o: &mut [u32; SLOTW], slot: usize, v: [u32; 4]| o[slot * 4..slot * 4 + 4].copy_from_slice(&v);
    put4(&mut o, 0, [d(px, py); 4]);
    put4(&mut o, 1, [d(px, py); 4]);
    put4(&mut o, 2, [d(h.hx, h.hy); 4]);
    put4(&mut o, 3, [d(h.hx, h.hy); 4]);
    // gather: footprint origin (gx - 1, gy); lanes (i, j+1), (i+1, j+1), (i+1, j), (i, j)
    let (i, j) = (h.gx - 1, h.gy);
    let g = [d(i, j + 1), d(i + 1, j + 1), d(i + 1, j), d(i, j)];
    put4(&mut o, 4, g);
    put4(&mut o, 5, g);
    put4(&mut o, 6, [d(h.fx, h.fy); 4]);
    put4(&mut o, 7, [d(px, py); 4]);
    put4(&mut o, 8, [MARK, px, py, 0xABCD_0000]);
    o
}

/// z 0.5 against the stored depth under the 3-bit ZFUNC of DB_DEPTH_CONTROL: does the fragment pass?
fn zfunc_pass(zfunc: u32, d: f32) -> bool {
    let z = 0.5f32;
    match zfunc {
        0 => false,
        1 => z < d,
        2 => z == d,
        3 => z <= d,
        4 => z > d,
        5 => z != d,
        6 => z >= d,
        _ => true,
    }
}
fn zfunc_vk(zfunc: u32) -> vk::CompareOp {
    match zfunc {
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

// ---------------------------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------------------------

fn build_vertex() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let t_void = b.type_void();
    let t_fn = b.type_function(t_void, []);
    let t_u32 = b.type_int(32, 0);
    let t_f32 = b.type_float(32, None);
    let t_v4f = b.type_vector(t_f32, 4);
    let t_pv = b.type_struct([t_v4f]);
    b.decorate(t_pv, spirv::Decoration::Block, []);
    b.member_decorate(t_pv, 0, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::Position)]);
    let t_p_out = b.type_pointer(None, spirv::StorageClass::Output, t_pv);
    let t_p_out_v4 = b.type_pointer(None, spirv::StorageClass::Output, t_v4f);
    let t_p_in_u32 = b.type_pointer(None, spirv::StorageClass::Input, t_u32);
    let v_out = b.variable(t_p_out, None, spirv::StorageClass::Output, None);
    let v_idx = b.variable(t_p_in_u32, None, spirv::StorageClass::Input, None);
    b.decorate(v_idx, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::VertexIndex)]);
    let c0 = b.constant_bit32(t_u32, 0);
    let c1 = b.constant_bit32(t_u32, 1);
    let c2 = b.constant_bit32(t_u32, 2);
    let f_two = b.constant_bit32(t_f32, 2.0f32.to_bits());
    let f_one = b.constant_bit32(t_f32, 1.0f32.to_bits());
    let f_half = b.constant_bit32(t_f32, 0.5f32.to_bits());
    let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
    b.begin_block(None).unwrap();
    let idx = b.load(t_u32, None, v_idx, None, []).unwrap();
    let sh = b.shift_left_logical(t_u32, None, idx, c1).unwrap();
    let x = b.bitwise_and(t_u32, None, sh, c2).unwrap();
    let y = b.bitwise_and(t_u32, None, idx, c2).unwrap();
    let xf = b.convert_u_to_f(t_f32, None, x).unwrap();
    let yf = b.convert_u_to_f(t_f32, None, y).unwrap();
    // (0, 0) -> (-1, -1); (2, 0) -> (3, -1); (0, 2) -> (-1, 3)
    let px = b.f_mul(t_f32, None, xf, f_two).unwrap();
    let px = b.f_sub(t_f32, None, px, f_one).unwrap();
    let py = b.f_mul(t_f32, None, yf, f_two).unwrap();
    let py = b.f_sub(t_f32, None, py, f_one).unwrap();
    let pos = b.composite_construct(t_v4f, None, [px, py, f_half, f_one]).unwrap();
    let p = b.access_chain(t_p_out_v4, None, v_out, [c0]).unwrap();
    b.store(p, pos, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::Vertex, f, "main", [v_out, v_idx]);
    b.module().assemble()
}

fn build_fragment() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::ImageGatherBiasLodAMD);
    b.extension("SPV_AMD_texture_gather_bias_lod");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let t_void = b.type_void();
    let t_fn = b.type_function(t_void, []);
    let t_u32 = b.type_int(32, 0);
    let t_f32 = b.type_float(32, None);
    let t_v2f = b.type_vector(t_f32, 2);
    let t_v4f = b.type_vector(t_f32, 4);
    let t_v2u = b.type_vector(t_u32, 2);
    let t_v4u = b.type_vector(t_u32, 4);
    let t_img = b.type_image(t_f32, spirv::Dim::Dim2D, 2, 0, 0, 1, spirv::ImageFormat::Unknown, None);
    let t_smp = b.type_sampler();
    let t_simg = b.type_sampled_image(t_img);
    let cu = |b: &mut Builder, v: u32| b.constant_bit32(t_u32, v);
    let cf = |b: &mut Builder, v: f32| b.constant_bit32(t_f32, v.to_bits());
    let c_two = cu(&mut b, 2);
    let t_arr_smp = b.type_array(t_smp, c_two);
    let t_p_img = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_img);
    let t_p_arr_smp = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_arr_smp);
    let t_p_smp = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_smp);
    let v_img = b.variable(t_p_img, None, spirv::StorageClass::UniformConstant, None);
    let v_smps = b.variable(t_p_arr_smp, None, spirv::StorageClass::UniformConstant, None);
    let lit = |v: u32| [Operand::LiteralBit32(v)];
    b.decorate(v_img, spirv::Decoration::DescriptorSet, lit(0));
    b.decorate(v_img, spirv::Decoration::Binding, lit(0));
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
    // push constants: window x, window y, window width, LOD (float)
    let t_pc = b.type_struct([t_u32, t_u32, t_u32, t_f32]);
    b.decorate(t_pc, spirv::Decoration::Block, []);
    for i in 0..4u32 {
        b.member_decorate(t_pc, i, spirv::Decoration::Offset, lit(i * 4));
    }
    let t_p_pc = b.type_pointer(None, spirv::StorageClass::PushConstant, t_pc);
    let t_p_pc_u32 = b.type_pointer(None, spirv::StorageClass::PushConstant, t_u32);
    let t_p_pc_f32 = b.type_pointer(None, spirv::StorageClass::PushConstant, t_f32);
    let v_pc = b.variable(t_p_pc, None, spirv::StorageClass::PushConstant, None);
    let t_p_in_v4 = b.type_pointer(None, spirv::StorageClass::Input, t_v4f);
    let v_fc = b.variable(t_p_in_v4, None, spirv::StorageClass::Input, None);
    b.decorate(v_fc, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::FragCoord)]);
    let k: Vec<u32> = (0..4u32).map(|i| cu(&mut b, i)).collect();
    let c_slotw = cu(&mut b, SLOTW as u32);
    let c_w = cu(&mut b, W);
    let c_h = cu(&mut b, H);
    let c_wm2 = cu(&mut b, W - 2);
    let c_hm2 = cu(&mut b, H - 2);
    let c_hm1 = cu(&mut b, H - 1);
    let c_4096 = cu(&mut b, 4096);
    let c_16 = cu(&mut b, 16);
    let c_15 = cu(&mut b, 15);
    let c_m1 = cu(&mut b, 0x7feb_352d);
    let c_m2 = cu(&mut b, 0x846c_a68b);
    let c_seed = cu(&mut b, 0x0123_4567);
    let c_mark = cu(&mut b, MARK);
    let c_tag = cu(&mut b, 0xABCD_0000);
    let c_one = cu(&mut b, 1);
    let c_fw = cf(&mut b, W as f32);
    let c_fh = cf(&mut b, H as f32);
    let c_q = cf(&mut b, 0.25);
    let c_t = cf(&mut b, 0.75);
    let c_hf = cf(&mut b, 0.5);
    let c_f0 = cf(&mut b, 0.0);
    let uconst: Vec<u32> = (1..=6u32).map(|i| cu(&mut b, i)).collect();

    let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
    b.begin_block(None).unwrap();
    let fc = b.load(t_v4f, None, v_fc, None, []).unwrap();
    let fx = b.composite_extract(t_f32, None, fc, [0]).unwrap();
    let fy = b.composite_extract(t_f32, None, fc, [1]).unwrap();
    let px = b.convert_f_to_u(t_u32, None, fx).unwrap();
    let py = b.convert_f_to_u(t_u32, None, fy).unwrap();
    let pc_u = |b: &mut Builder, i: usize| {
        let p = b.access_chain(t_p_pc_u32, None, v_pc, [k[i]]).unwrap();
        b.load(t_u32, None, p, None, []).unwrap()
    };
    let (ox, oy, ww) = (pc_u(&mut b, 0), pc_u(&mut b, 1), pc_u(&mut b, 2));
    let plod = b.access_chain(t_p_pc_f32, None, v_pc, [k[3]]).unwrap();
    let lod_pc = b.load(t_f32, None, plod, None, []).unwrap();
    let lx = b.i_sub(t_u32, None, px, ox).unwrap();
    let ly = b.i_sub(t_u32, None, py, oy).unwrap();
    let cell = b.i_mul(t_u32, None, ly, ww).unwrap();
    let cell = b.i_add(t_u32, None, cell, lx).unwrap();
    let base = b.i_mul(t_u32, None, cell, c_slotw).unwrap();
    // mix32 as in `mix32` above
    let mix = |b: &mut Builder, h: u32| -> u32 {
        let s = b.shift_right_logical(t_u32, None, h, c_16).unwrap();
        let a = b.bitwise_xor(t_u32, None, h, s).unwrap();
        let a = b.i_mul(t_u32, None, a, c_m1).unwrap();
        let s = b.shift_right_logical(t_u32, None, a, c_15).unwrap();
        let a = b.bitwise_xor(t_u32, None, a, s).unwrap();
        let a = b.i_mul(t_u32, None, a, c_m2).unwrap();
        let s = b.shift_right_logical(t_u32, None, a, c_16).unwrap();
        b.bitwise_xor(t_u32, None, a, s).unwrap()
    };
    let key = b.i_mul(t_u32, None, py, c_4096).unwrap();
    let key = b.i_add(t_u32, None, key, px).unwrap();
    let key = b.bitwise_xor(t_u32, None, key, c_seed).unwrap();
    let h1 = mix(&mut b, key);
    let mut hv = Vec::new();
    for i in 0..6 {
        let a = b.i_add(t_u32, None, h1, uconst[i]).unwrap();
        hv.push(mix(&mut b, a));
    }
    let hx = b.u_mod(t_u32, None, hv[0], c_wm2).unwrap();
    let hx = b.i_add(t_u32, None, hx, c_one).unwrap();
    let hy = b.u_mod(t_u32, None, hv[1], c_hm2).unwrap();
    let hy = b.i_add(t_u32, None, hy, c_one).unwrap();
    let gx = b.u_mod(t_u32, None, hv[2], c_wm2).unwrap();
    let gx = b.i_add(t_u32, None, gx, c_one).unwrap();
    let gy = b.u_mod(t_u32, None, hv[3], c_hm1).unwrap();
    let fxx = b.u_mod(t_u32, None, hv[4], c_w).unwrap();
    let fyy = b.u_mod(t_u32, None, hv[5], c_h).unwrap();
    let uv = |b: &mut Builder, x: u32, y: u32, ax: u32, ay: u32| -> u32 {
        let xf = b.convert_u_to_f(t_f32, None, x).unwrap();
        let yf = b.convert_u_to_f(t_f32, None, y).unwrap();
        let xf = b.f_add(t_f32, None, xf, ax).unwrap();
        let yf = b.f_add(t_f32, None, yf, ay).unwrap();
        let xf = b.f_div(t_f32, None, xf, c_fw).unwrap();
        let yf = b.f_div(t_f32, None, yf, c_fh).unwrap();
        b.composite_construct(t_v2f, None, [xf, yf]).unwrap()
    };
    let uv_own_n = uv(&mut b, px, py, c_q, c_t);
    let uv_own_c = uv(&mut b, px, py, c_hf, c_hf);
    let uv_h_n = uv(&mut b, hx, hy, c_q, c_t);
    let uv_h_c = uv(&mut b, hx, hy, c_hf, c_hf);
    let uv_g = uv(&mut b, gx, gy, c_q, c_t);
    let im = b.load(t_img, None, v_img, None, []).unwrap();
    let smp = |b: &mut Builder, i: usize| -> u32 {
        let p = b.access_chain(t_p_smp, None, v_smps, [k[i]]).unwrap();
        b.load(t_smp, None, p, None, []).unwrap()
    };
    let (s0, s1) = (smp(&mut b, 0), smp(&mut b, 1));
    let si0 = b.sampled_image(t_simg, None, im, s0).unwrap();
    let si1 = b.sampled_image(t_simg, None, im, s1).unwrap();
    let store4 = |b: &mut Builder, slot: u32, res: u32, is_f: bool| {
        for c in 0..4u32 {
            let e = b.composite_extract(if is_f { t_f32 } else { t_u32 }, None, res, [c]).unwrap();
            let e = if is_f { b.bitcast(t_u32, None, e).unwrap() } else { e };
            let off = cu(b, slot * 4 + c);
            let idx = b.i_add(t_u32, None, base, off).unwrap();
            let p = b.access_chain(t_p_sb_u32, None, v_out, [k[0], idx]).unwrap();
            b.store(p, e, None, []).unwrap();
        }
    };
    let lod_op = |b: &mut Builder, si: u32, uv: u32, lod: u32| b.image_sample_explicit_lod(t_v4f, None, si, uv, spirv::ImageOperands::LOD, [Operand::IdRef(lod)]).unwrap();
    // 0, 1: sample_l with the LOD from the push constant
    let r = lod_op(&mut b, si0, uv_own_n, lod_pc);
    store4(&mut b, 0, r, true);
    let r = lod_op(&mut b, si1, uv_own_c, lod_pc);
    store4(&mut b, 1, r, true);
    // 2, 3: sample_lz with the literal LOD 0
    let r = lod_op(&mut b, si0, uv_h_n, c_f0);
    store4(&mut b, 2, r, true);
    let r = lod_op(&mut b, si1, uv_h_c, c_f0);
    store4(&mut b, 3, r, true);
    // 4, 5: gather4_lz, component 0
    let r = b.image_gather(t_v4f, None, si0, uv_g, k[0], Some(spirv::ImageOperands::LOD), [Operand::IdRef(c_f0)]).unwrap();
    store4(&mut b, 4, r, true);
    let r = b.image_gather(t_v4f, None, si1, uv_g, k[0], Some(spirv::ImageOperands::LOD), [Operand::IdRef(c_f0)]).unwrap();
    store4(&mut b, 5, r, true);
    // 6, 7: load (fetch) at a hashed texel and at the fragment's own texel, LOD 0
    let c6 = b.composite_construct(t_v2u, None, [fxx, fyy]).unwrap();
    let r = b.image_fetch(t_v4f, None, im, c6, Some(spirv::ImageOperands::LOD), [Operand::IdRef(k[0])]).unwrap();
    store4(&mut b, 6, r, true);
    let c7 = b.composite_construct(t_v2u, None, [px, py]).unwrap();
    let r = b.image_fetch(t_v4f, None, im, c7, Some(spirv::ImageOperands::LOD), [Operand::IdRef(k[0])]).unwrap();
    store4(&mut b, 7, r, true);
    // 8: marker
    let mk = b.composite_construct(t_v4u, None, [c_mark, px, py, c_tag]).unwrap();
    store4(&mut b, 8, mk, false);
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::Fragment, f, "main", [v_fc]);
    b.execution_mode(f, spirv::ExecutionMode::OriginUpperLeft, []);
    b.execution_mode(f, spirv::ExecutionMode::EarlyFragmentTests, []);
    b.module().assemble()
}

fn words_bytes(a: &[u32]) -> Vec<u8> {
    a.iter().flat_map(|w| w.to_le_bytes()).collect()
}
fn hex8(w: &[u32; 8]) -> String {
    w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ")
}
fn fld(w: u32, s: u32, n: u32) -> u32 {
    (w >> s) & ((1u32 << n) - 1)
}

// ---------------------------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------------------------

struct Variant {
    name: &'static str,
    words: [u32; 8],
    layout: vk::ImageLayout,
    attach: bool,
}

#[derive(Default)]
struct WinOut {
    out: Vec<u32>,
}

unsafe fn run() -> R<()> {
    let cx = Ctx::new()?;
    println!("{}", cx.info);
    // CPU depth values
    let mut dep = vec![0f32; (W * H) as usize];
    for y in 0..H {
        for x in 0..W {
            dep[(y * W + x) as usize] = depth_at(x, y);
        }
    }
    let mut all = Vec::new();
    for cfg in &CFGS {
        let ok = run_cfg(&cx, cfg, &dep)?;
        all.push((cfg.name, ok));
    }
    for (n, ok) in &all {
        println!("config {n}: {}", if *ok { "PASS" } else { "FAIL" });
    }
    let ok = all.iter().all(|(_, ok)| *ok);
    println!("DEPTH_RO_PROBE {}", if ok { "PASS" } else { "FAIL" });
    cx.dev.destroy_command_pool(cx.pool, None);
    cx.dev.destroy_device(None);
    cx.inst.destroy_instance(None);
    if ok { Ok(()) } else { Err("pass line violated".into()) }
}

unsafe fn run_cfg(cx: &Ctx, cfg: &Cfg, dep: &[f32]) -> R<bool> {
    let dev = &cx.dev;
    let dctl = cfg.dctl;
    let zfunc = (dctl >> 4) & 7;
    let fmt = if cfg.stencil { vk::Format::D32_SFLOAT_S8_UINT } else { vk::Format::D32_SFLOAT };
    let all_aspects = if cfg.stencil { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH };
    println!("==== config {}", cfg.name);
    println!(
        "DB_DEPTH_CONTROL {dctl:#010x}: stencil_enable {} z_enable {} z_write {} zfunc {} ({:?}), depth_bounds {}; probe: depth test on, depth write off, zfunc {zfunc}, z 0.5{}",
        fld(dctl, 0, 1),
        fld(dctl, 1, 1),
        fld(dctl, 2, 1),
        zfunc,
        zfunc_vk(zfunc),
        fld(dctl, 3, 1),
        if cfg.stencil { ", stencil test ALWAYS with KEEP operations (DB_STENCIL_CONTROL 0, DB_STENCILREFMASK 0x01ffffff) on both faces" } else { "" }
    );
    // image
    let img = ve(
        dev.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(fmt)
                .extent(vk::Extent3D { width: W, height: H, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        ),
        "create_image",
    )?;
    let rq = dev.get_image_memory_requirements(img);
    let mt = cx.mem_type(rq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
    let imem = ve(dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(mt), None), "alloc image")?;
    ve(dev.bind_image_memory(img, imem, 0), "bind image")?;
    println!("image {fmt:?} {W}x{H} 1 level, usage DEPTH_STENCIL_ATTACHMENT|SAMPLED|TRANSFER_DST, {} bytes of device memory", rq.size);
    let rng = vk::ImageSubresourceRange { aspect_mask: all_aspects, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let drng = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let sview = ve(
        dev.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(fmt)
                .components(vk::ComponentMapping { r: vk::ComponentSwizzle::R, g: vk::ComponentSwizzle::R, b: vk::ComponentSwizzle::R, a: vk::ComponentSwizzle::R })
                .subresource_range(drng),
            None,
        ),
        "sampled view",
    )?;
    let aview = ve(
        dev.create_image_view(&vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(fmt).subresource_range(rng), None),
        "attachment view",
    )?;
    // upload the known values
    let mut bytes: Vec<u8> = dep.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
    let depth_bytes = bytes.len();
    if cfg.stencil {
        bytes.extend((0..W * H).map(|i| (mix32(i ^ 0x77) & 0xff) as u8));
    }
    let stg = cx.buf(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, false)?;
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), stg.ptr, bytes.len());
    let mut cur = vk::ImageLayout::UNDEFINED;
    let to = |cb: vk::CommandBuffer, old: vk::ImageLayout, new: vk::ImageLayout| {
        let b = [vk::ImageMemoryBarrier::default()
            .image(img)
            .subresource_range(rng)
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
        dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &b);
    };
    cx.submit(|cb| {
        to(cb, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let mut reg = vec![vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::DEPTH, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: W, height: H, depth: 1 })];
        if cfg.stencil {
            reg.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(depth_bytes as u64)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::STENCIL, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: W, height: H, depth: 1 }),
            );
        }
        dev.cmd_copy_buffer_to_image(cb, stg.buf, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &reg);
        to(cb, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    })?;
    cx.free_buf(stg);
    cur = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    // the driver's T# of the view in both layouts, and the variants
    let d_ro = cx.image_desc(sview, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)?;
    let d_sr = cx.image_desc(sview, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
    let game_sw = fld(GAME_W[3], 20, 5);
    println!("driver T# (view D32 DEPTH aspect swizzle RRRR, layout DEPTH_STENCIL_READ_ONLY_OPTIMAL): {}", hex8(&d_ro));
    println!("driver T# (same view, layout SHADER_READ_ONLY_OPTIMAL):                                   {} | identical to the read-only layout's: {}", hex8(&d_sr), d_ro == d_sr);
    println!("game T# (W053, base zeroed): {}", hex8(&GAME_W));
    println!("sw_mode (w3[24:20]): driver {} game {} -> {}", fld(d_ro[3], 20, 5), game_sw, if fld(d_ro[3], 20, 5) == game_sw { "equal, not forced" } else { "differs, FORCED in G0 and G1 like TA of round 3" });
    let mut g = GAME_W;
    g[0] = d_ro[0];
    g[1] = (g[1] & !0xff) | (d_ro[1] & 0xff);
    let mut forced = vec!["base address (w0, w1[7:0])".to_string()];
    if fld(g[3], 20, 5) != fld(d_ro[3], 20, 5) {
        forced.push(format!("sw_mode game {} driver {} (w3[24:20])", game_sw, fld(d_ro[3], 20, 5)));
        g[3] = (g[3] & !(31 << 20)) | (d_ro[3] & (31 << 20));
    }
    println!("forced in G0/G1: {}", forced.join(", "));
    let mut diffs = String::new();
    for i in 0..8 {
        let x = if i == 2 { (g[i] ^ d_ro[i]) & !BIT31 } else { g[i] ^ d_ro[i] };
        if x != 0 {
            diffs += &format!(" w{i}: game {:08x} driver {:08x} xor {:08x};", g[i], d_ro[i], x);
        }
    }
    println!("words that still differ between G and D (bit 31 aside):{}", if diffs.is_empty() { " none".to_string() } else { diffs });
    let mut g0 = g;
    g0[2] &= !BIT31;
    let mut g1 = g;
    g1[2] |= BIT31;
    let mut xw = d_ro;
    xw[3] &= !7;
    let variants = [
        Variant { name: "D", words: d_ro, layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, attach: true },
        Variant { name: "G0", words: g0, layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, attach: true },
        Variant { name: "G1", words: g1, layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, attach: true },
        Variant { name: "R", words: d_sr, layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, attach: false },
        Variant { name: "X", words: xw, layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, attach: true },
    ];
    for v in &variants {
        println!("variant {:<2} T#: {}", v.name, hex8(&v.words));
    }
    // samplers: nearest and linear, from the driver
    let mk = |f: vk::Filter, m: vk::SamplerMipmapMode| -> R<vk::Sampler> {
        ve(
            dev.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(f)
                    .min_filter(f)
                    .mipmap_mode(m)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(0.0)
                    .border_color(vk::BorderColor::FLOAT_OPAQUE_BLACK),
                None,
            ),
            "sampler",
        )
    };
    let smp_n = mk(vk::Filter::NEAREST, vk::SamplerMipmapMode::NEAREST)?;
    let smp_l = mk(vk::Filter::LINEAR, vk::SamplerMipmapMode::LINEAR)?;
    let sdesc = [cx.sampler_desc(smp_n)?, cx.sampler_desc(smp_l)?];
    // layouts, pipelines
    let stages = vk::ShaderStageFlags::FRAGMENT;
    let l0 = [
        vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stages),
    ];
    let l1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(2).stage_flags(stages)];
    let sl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l0), None), "dsl0")?;
    let sl1 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l1), None), "dsl1")?;
    let pcr = [vk::PushConstantRange::default().stage_flags(stages).offset(0).size(16)];
    let sls = [sl0, sl1];
    let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None), "pipeline layout")?;
    let vcode = build_vertex();
    let fcode = build_fragment();
    let vm = ve(dev.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vcode), None, Site::Test), "vertex module")?;
    let fm = ve(dev.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fcode), None, Site::Test), "fragment module")?;
    let pipe_for = |depth: bool| -> R<vk::Pipeline> {
        let st = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fm).name(c"main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        // The stencil test (D32S8) as the game's draw sets it: ALWAYS on both faces, every operation KEEP (DB_STENCIL_CONTROL 0),
        // reference, compare mask and write mask 0xff (DB_STENCILREFMASK 0x01ffffff).
        let sf = vk::StencilOpState { fail_op: vk::StencilOp::KEEP, pass_op: vk::StencilOp::KEEP, depth_fail_op: vk::StencilOp::KEEP, compare_op: vk::CompareOp::ALWAYS, compare_mask: 0xff, write_mask: 0xff, reference: 0xff };
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth)
            .depth_write_enable(false)
            .depth_compare_op(zfunc_vk(zfunc))
            .stencil_test_enable(depth && cfg.stencil)
            .front(sf)
            .back(sf);
        let cb = vk::PipelineColorBlendStateCreateInfo::default();
        let dynst = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynst);
        let mut ri = vk::PipelineRenderingCreateInfo::default();
        if depth {
            ri = ri.depth_attachment_format(fmt);
            if cfg.stencil {
                ri = ri.stencil_attachment_format(fmt);
            }
        }
        let ci = [vk::GraphicsPipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stages(&st)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(pl)
            .push_next(&mut ri)];
        Ok(dev.work_graphics_pipelines(vk::PipelineCache::null(), &ci, None, Site::Test).map_err(|(_, e)| format!("create_graphics_pipelines: {e:?}"))?[0])
    };
    let pipe_d = pipe_for(true)?;
    let pipe_r = pipe_for(false)?;
    dev.destroy_shader_module(vm, None);
    dev.destroy_shader_module(fm, None);
    // descriptor buffers
    let size0 = align_up(cx.db.get_descriptor_set_layout_size(sl0), cx.desc_align);
    let off_img = cx.db.get_descriptor_set_layout_binding_offset(sl0, 0);
    let off_sbuf = cx.db.get_descriptor_set_layout_binding_offset(sl0, 1);
    let size1 = align_up(cx.db.get_descriptor_set_layout_size(sl1), cx.desc_align);
    let off_samp = cx.db.get_descriptor_set_layout_binding_offset(sl1, 0);
    let res_buf = cx.buf(size0.max(4096), vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?;
    let samp_buf = cx.buf(size1.max(4096), vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT, true)?;
    let out_bytes = (NFRAG * SLOTW * 4) as u64;
    let out_buf = cx.buf(out_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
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

    // run every variant on every window
    let mut res: Vec<Vec<Vec<u32>>> = Vec::new(); // [window][variant] -> words
    for (wi, &(wx, wy)) in WINDOWS.iter().enumerate() {
        let mut per_var = Vec::new();
        for v in &variants {
            for j in 0..8 {
                std::ptr::copy_nonoverlapping(v.words[j].to_le_bytes().as_ptr(), res_buf.ptr.add(off_img as usize + j * 4), 4);
            }
            std::ptr::write_bytes(out_buf.ptr, 0xA5, out_bytes as usize);
            let need = v.layout;
            let old = cur;
            cx.submit(|cb| {
                if old != need {
                    to(cb, old, need);
                }
                let bi = [
                    vk::DescriptorBufferBindingInfoEXT::default().address(res_buf.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                    vk::DescriptorBufferBindingInfoEXT::default().address(samp_buf.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
                ];
                let area = vk::Rect2D { offset: vk::Offset2D { x: wx as i32, y: wy as i32 }, extent: vk::Extent2D { width: WIN_W, height: WIN_H } };
                let att = vk::RenderingAttachmentInfo::default().image_view(aview).image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
                let mut ri = vk::RenderingInfo::default().render_area(area).layer_count(1);
                if v.attach {
                    ri = ri.depth_attachment(&att);
                    if cfg.stencil {
                        ri = ri.stencil_attachment(&att);
                    }
                }
                dev.cmd_begin_rendering(cb, &ri);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, if v.attach { pipe_d } else { pipe_r });
                cx.db.cmd_bind_descriptor_buffers(cb, &bi);
                cx.db.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::GRAPHICS, pl, 0, &[0, 1], &[0, 0]);
                dev.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0 }]);
                dev.cmd_set_scissor(cb, 0, &[area]);
                let mut pcw = words_bytes(&[wx, wy, WIN_W]);
                pcw.extend_from_slice(&0f32.to_le_bytes());
                dev.cmd_push_constants(cb, pl, stages, 0, &pcw);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;
            cur = need;
            let o: &[u32] = std::slice::from_raw_parts(out_buf.ptr as *const u32, NFRAG * SLOTW);
            per_var.push(o.to_vec());
        }
        res.push(per_var);
        let _ = wi;
    }

    // ------------------------------------------------------------------ evaluation
    let name_of_slot = ["sample_l smp0(nearest)", "sample_l smp1(linear centre)", "sample_lz smp0", "sample_lz smp1", "gather4_lz smp0", "gather4_lz smp1", "load hashed", "load own", "marker"];
    let mut ok = true;
    let mut total = [0u64; 5]; // fragments per variant that wrote
    let mut first: Vec<String> = Vec::new();
    let (mut rej, mut tot_frag, mut ambig) = (0u64, 0u64, 0u64);
    let mut mism_pred = [0u64; 5]; // words differing from the CPU prediction (D, G0, G1, R, X handled separately)
    let mut mism_d = [0u64; 5]; // words differing from D on D's fragments
    let mut set_diff = [0u64; 5]; // fragments whose written state differs from D's
    let mut set_pred_bad = [0u64; 3]; // D, G0, G1 written state differs from the prediction (non-ambiguous)
    let mut x_bad = 0u64;
    let mut x_same = 0u64;
    let mut r_missing = 0u64;
    let mut bysl = [[0u64; SLOTS]; 4];
    for (wi, &(wx, wy)) in WINDOWS.iter().enumerate() {
        for fi in 0..NFRAG {
            let (lx, ly) = ((fi as u32) % WIN_W, (fi as u32) / WIN_W);
            let (px, py) = (wx + lx, wy + ly);
            let rec = |v: usize| &res[wi][v][fi * SLOTW..(fi + 1) * SLOTW];
            let wrote = |v: usize| rec(v)[32] == MARK;
            let d = dep[(py * W + px) as usize];
            let amb = (d - 0.5).abs() < 1e-5;
            let pass = zfunc_pass(zfunc, d);
            tot_frag += 1;
            if !pass {
                rej += 1;
            }
            if amb {
                ambig += 1;
            }
            for v in 0..5 {
                if wrote(v) {
                    total[v] += 1;
                }
            }
            // R has no depth test: every fragment runs
            if !wrote(3) {
                r_missing += 1;
            }
            // written sets of D, G0, G1 against D and the prediction
            for v in [1usize, 2, 4] {
                if wrote(v) != wrote(0) {
                    set_diff[v] += 1;
                }
            }
            if !amb {
                for (i, v) in [0usize, 1, 2].iter().enumerate() {
                    if wrote(*v) != pass {
                        set_pred_bad[i] += 1;
                        if first.len() < 8 {
                            first.push(format!("window {wi} fragment ({px},{py}): variant {} wrote={} but the CPU predicts {} (depth {d})", variants[*v].name, wrote(*v), pass));
                        }
                    }
                }
            }
            if !wrote(0) {
                continue;
            }
            let pr = predict(&dep, px, py);
            for v in 0..5 {
                if v == 4 {
                    continue;
                }
                if !wrote(v) {
                    continue;
                }
                let r = rec(v);
                for s in 0..SLOTS {
                    let (a, b) = (&r[s * 4..s * 4 + 4], &pr[s * 4..s * 4 + 4]);
                    if a != b {
                        mism_pred[v] += 1;
                        bysl[v.min(3)][s] += 1;
                        if first.len() < 8 {
                            first.push(format!("window {wi} fragment ({px},{py}) variant {} record {}: got {:08x?} predicted {:08x?}", variants[v].name, name_of_slot[s], a, b));
                        }
                    }
                }
                if v != 0 {
                    let dr = rec(0);
                    for w in 0..SLOTW {
                        if r[w] != dr[w] {
                            mism_d[v] += 1;
                        }
                    }
                }
            }
            // control X: lane x = 0 (sample, load), all lanes 0 (gather), lanes y z w as D
            if wrote(4) {
                let (r, dr) = (rec(4), rec(0));
                let mut frag_bad = false;
                let mut differs = false;
                for s in 0..8 {
                    let gather = s == 4 || s == 5;
                    for c in 0..4 {
                        let want = if gather || c == 0 { 0 } else { dr[s * 4 + c] };
                        if r[s * 4 + c] != want {
                            frag_bad = true;
                        }
                        if r[s * 4 + c] != dr[s * 4 + c] {
                            differs = true;
                        }
                    }
                }
                if r[32..36] != dr[32..36] {
                    frag_bad = true;
                }
                if frag_bad {
                    x_bad += 1;
                }
                if !differs {
                    x_same += 1;
                }
            }
        }
    }
    let nf = tot_frag;
    println!("fragments: {nf} in {} windows of {WIN_W}x{WIN_H} (corner windows at {:?}); stored depth within 1e-5 of 0.5 (not predicted): {ambig}", WINDOWS.len(), WINDOWS);
    println!("depth test (zfunc {zfunc}): CPU predicts {rej} of {nf} rejected ({:.1}%)", 100.0 * rej as f64 / nf as f64);
    for (i, v) in variants.iter().enumerate() {
        println!(
            "variant {:<2}: fragments that wrote {total_i} of {nf}; written state differs from D in {sd}; words differing from the CPU prediction {mp}; words differing from D {md}",
            v.name,
            total_i = total[i],
            sd = set_diff[i],
            mp = if i == 4 { 0 } else { mism_pred[i] },
            md = mism_d[i]
        );
    }
    println!("written state differs from the CPU prediction (D, G0, G1; non-ambiguous fragments): {} {} {}", set_pred_bad[0], set_pred_bad[1], set_pred_bad[2]);
    println!("R (no attachment) fragments that did not run: {r_missing}");
    println!("control X: fragments not as predicted {x_bad}, fragments identical to D {x_same} (of {})", total[4]);
    println!("record mismatches against the prediction by variant (D G0 G1 R) and record: {:?}", (0..4).map(|v| (variants[v].name, bysl[v].iter().enumerate().filter(|(_, c)| **c > 0).map(|(s, c)| format!("{}={c}", name_of_slot[s])).collect::<Vec<_>>())).collect::<Vec<_>>());
    for f in &first {
        println!("  first mismatches: {f}");
    }
    let frac = rej as f64 / nf as f64;
    let half_ok = if zfunc == 7 { rej == 0 } else { (0.35..=0.65).contains(&frac) };
    let c1 = set_diff[1] == 0 && set_diff[2] == 0 && set_pred_bad.iter().all(|&c| c == 0) && half_ok;
    let c2 = r_missing == 0;
    let c3 = mism_d[1] == 0 && mism_d[2] == 0 && mism_d[3] == 0;
    let c4 = mism_pred[0] == 0 && mism_pred[1] == 0 && mism_pred[2] == 0 && mism_pred[3] == 0;
    let c5 = x_bad == 0 && x_same == 0 && total[4] == total[0];
    println!("pass line: 1 written sets and half control {c1} | 2 R ran every fragment {c2} | 3 G0, G1, R byte-identical to D {c3} | 4 D, G0, G1, R equal the CPU prediction {c4} | 5 control X {c5}");
    ok = c1 && c2 && c3 && c4 && c5;
    println!("config {}: {}", cfg.name, if ok { "PASS" } else { "FAIL" });

    dev.destroy_pipeline(pipe_d, None);
    dev.destroy_pipeline(pipe_r, None);
    dev.destroy_pipeline_layout(pl, None);
    dev.destroy_descriptor_set_layout(sl0, None);
    dev.destroy_descriptor_set_layout(sl1, None);
    dev.destroy_sampler(smp_n, None);
    dev.destroy_sampler(smp_l, None);
    dev.destroy_image_view(sview, None);
    dev.destroy_image_view(aview, None);
    dev.destroy_image(img, None);
    dev.free_memory(imem, None);
    cx.free_buf(res_buf);
    cx.free_buf(samp_buf);
    cx.free_buf(out_buf);
    Ok(ok)
}

#[test]
#[ignore]
fn depth_ro_probe() {
    if let Err(e) = unsafe { run() } {
        panic!("depth ro probe failed: {e}");
    }
}

// ---------------------------------------------------------------------------------------------
// Device (as sampler_probe.rs, with dynamic rendering and fragment stores)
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
}

type R<T> = Result<T, String>;
fn ve<T>(r: ash::prelude::VkResult<T>, what: &str) -> R<T> {
    r.map_err(|e| format!("{what}: {e:?}"))
}
fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) / a * a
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
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut dbf).push_next(&mut f12).push_next(&mut f13);
        inst.get_physical_device_features2(pd, &mut f2);
        let hw = f2.features;
        if dbf.descriptor_buffer == 0 || f12.buffer_device_address == 0 || f13.dynamic_rendering == 0 || hw.fragment_stores_and_atomics == 0 {
            return Err("descriptorBuffer, bufferDeviceAddress, dynamicRendering or fragmentStoresAndAtomics missing".into());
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
        let mut en13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let feats = vk::PhysicalDeviceFeatures::default().fragment_stores_and_atomics(true);
        let mut en2 = vk::PhysicalDeviceFeatures2::default().features(feats).push_next(&mut en12).push_next(&mut en13).push_next(&mut en_db);
        let names = [ash::ext::descriptor_buffer::NAME.as_ptr(), c"VK_AMD_texture_gather_bias_lod".as_ptr()];
        let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&names).push_next(&mut en2);
        let dev = ve(inst.create_device(pd, &dci, None), "create_device")?;
        let q = dev.get_device_queue(qf, 0);
        let db = ash::ext::descriptor_buffer::Device::new(&inst, &dev);
        let mp = inst.get_physical_device_memory_properties(pd);
        let pool = ve(dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None), "pool")?;
        let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        let dname = std::ffi::CStr::from_ptr(drv.driver_info.as_ptr()).to_string_lossy().into_owned();
        let info = format!(
            "device {name} {:04x}:{:04x}, Vulkan {}.{}.{}, driver {} ({}), VK_EXT_descriptor_buffer: sampledImage={} sampler={} storageBuffer={} offsetAlign={}",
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
            dbp.descriptor_buffer_offset_alignment
        );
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

    unsafe fn image_desc(&self, view: vk::ImageView, layout: vk::ImageLayout) -> R<[u32; 8]> {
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
