//! The engine's word-map kernel (covdbz4): one invocation maps one output dword from dwords of a buffer, read and written by buffer device
//! address, in three modes. Nothing here is keyed to a card; it is plain integer arithmetic.
//!
//! - [`MODE_HTILE_RATE`] reads four dwords of tightly packed HTILE words (the Z + stencil + VRS dword of Mesa `ac_descriptors.c`
//!   `zs_vrs`: `vrs_x` bits 7:6, `vrs_y` bits 11:10, 0-based) and writes the four bytes of Vulkan's fragment shading rate attachment
//!   texels, `(log2 width << 2) | log2 height` (VK_KHR_fragment_shading_rate, "Attachment Shading Rate": an `R8_UINT` texel holds log2 of the
//!   fragment width in bits 3:2 and of the height in bits 1:0), with a console rate of 8 held as 4 (the attachment has no 8). A word beyond
//!   `aux` (the tile count) is a texel of 0, 1x1. The source is read in whole groups of four dwords: the caller keeps its slot a multiple
//!   of 16 bytes.
//! - [`MODE_F32_TO_D24`] writes the 24-bit unorm of a float depth: the nearest of the 2^24 values, a half rounds up, clamped to [0, 1], NaN 0,
//!   the top byte 0 (`depth_formats::f32_to_unorm`, the CPU reference, step for step: Vulkan, Fundamentals, "Fixed-Point Data Conversions").
//! - [`MODE_D24_TO_F32`] writes the float of the 24-bit unorm in the low bits of a word, `c / (2^24 - 1)` correctly rounded
//!   (`depth_formats::unorm_to_f32`, step for step).
//! - [`MODE_U16_TO_F32`] (covdbz5) writes the float of each 16-bit word (two to a source dword, the low one first), `c / (2^16 - 1)`: output dword `o` from
//!   source halfword `o`. [`MODE_F32_TO_U16`] packs two floats (source dwords `2o` and `2o + 1`) into the two 16-bit words of output dword `o` by
//!   `f32_to_unorm(f, 16)`; `aux` is the float count, and a second float past it is not loaded and its half is 0.
//! - [`MODE_U16_TO_D24`] writes the 24-bit unorm nearest to each 16-bit word and [`MODE_D24_TO_U16`] packs two 24-bit words into two 16-bit words,
//!   both by `depth_formats::rescale` (integer arithmetic, `(2 c nt + nf) / (2 nf)`).
//!
//! Push constants: {src (low, high): byte 0 of the source, dst (low, high): byte 0 of the output, count: output dwords, mode, aux, unused}.
//! A dispatch of `groups_x` of at most 65535 groups of [`LOCAL_SIZE`], then `groups_y` rows of [`ROW`] dwords (as `detile_native`).

use super::{finish, global, Builder, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, Operand, SelectionControl, StorageClass, Word, spirv};
use rspirv::spirv::GlslStd450Op as G;

pub const LOCAL_SIZE: u32 = 64;
pub const PC_WORDS: usize = 8;
/// Output dwords one row of the dispatch covers.
pub const ROW: u32 = 65535 * 64;
pub const MODE_HTILE_RATE: u32 = 0;
pub const MODE_F32_TO_D24: u32 = 1;
pub const MODE_D24_TO_F32: u32 = 2;
pub const MODE_U16_TO_F32: u32 = 3;
pub const MODE_F32_TO_U16: u32 = 4;
pub const MODE_U16_TO_D24: u32 = 5;
pub const MODE_D24_TO_U16: u32 = 6;
/// covdbz6: the same as [`MODE_HTILE_RATE`] for an HTILE with the 2 bit VRS encoding (DB_HTILE_SURFACE.VRS_HTILE_ENCODING 1): the x rate is bit 10 and the y rate bit 11.
pub const MODE_HTILE_RATE_2BIT: u32 = 7;

/// The module of the kernel.
pub fn word_map() -> Vec<u32> {
    build().expect("word map kernel")
}

/// The attachment texel of one HTILE dword (the CPU model of mode 0): `vrs_x` and `vrs_y`, each at most 2.
pub fn htile_rate_texel(word: u32) -> u8 {
    let x = ((word >> 6) & 3).min(2);
    let y = ((word >> 10) & 3).min(2);
    ((x << 2) | y) as u8
}

/// The attachment texel of one HTILE dword with the 2 bit VRS encoding (the CPU model of mode 7). Source: PAL `gfx9MaskRam.cpp` `Gfx9Htile::GetInitialValue`: for
/// Z + stencil with 2 bit VRS the dword has "VRS Y-rate 0" at bit 11 and "VRS X-rate 0" at bit 10, "unused bits used to encode the LSB of the VRS X and Y
/// rates"; the rates are 0 based (Mesa `ac_descriptors.h`: "(0, 0) means VRS 1x1"), so each is 0 (1 pixel) or 1 (2 pixels) and the texel is `(x << 2) | y`.
pub fn htile_rate_texel_2bit(word: u32) -> u8 {
    let x = (word >> 10) & 1;
    let y = (word >> 11) & 1;
    ((x << 2) | y) as u8
}

/// The CPU model of the depth modes (3 to 6, covdbz5c): what one dispatch of `count` output dwords writes for the source dwords `src`, mode `mode` and
/// `aux` texels, by the reference semantic (Vulkan, Fundamentals, "Fixed-Point Data Conversions": a unorm of `b` bits is `c / (2^b - 1)`, and a float
/// to unorm "should round to nearest", a half rounding up, clamped to [0, 1], NaN 0) and the packing the kernel's header names. It is the oracle of the
/// packing (which source dword, which half, the second float past `aux` not loaded and its half 0), not of the SPIR-V arithmetic, which runs only on a
/// device. A source dword the dispatch would not load (past the slice) reads as 0.
pub fn depth_model(mode: u32, src: &[u32], count: u32, aux: u32) -> Vec<u32> {
    let at = |i: usize| src.get(i).copied().unwrap_or(0);
    let to_f32 = |c: u32, n: u32| (f64::from(c) / f64::from(n)) as f32;
    let to_unorm = |bits: u32, n: u32| {
        let f = f32::from_bits(bits);
        if f.is_nan() || f <= 0.0 { 0 } else if f >= 1.0 { n } else { (f64::from(f) * f64::from(n) + 0.5).floor() as u32 }
    };
    let rescale = |c: u32, nf: u64, nt: u64| ((2 * u64::from(c) * nt + nf) / (2 * nf)) as u32;
    (0..count as usize)
        .map(|o| match mode {
            MODE_U16_TO_F32 => to_f32((at(o / 2) >> (16 * (o % 2))) & 0xFFFF, 0xFFFF).to_bits(),
            MODE_U16_TO_D24 => rescale((at(o / 2) >> (16 * (o % 2))) & 0xFFFF, 0xFFFF, 0xFF_FFFF),
            MODE_F32_TO_U16 | MODE_D24_TO_U16 => {
                let second = (2 * o + 1) < aux as usize;
                let one = |i: usize| if mode == MODE_F32_TO_U16 { to_unorm(at(i), 0xFFFF) } else { rescale(at(i) & 0xFF_FFFF, 0xFF_FFFF, 0xFFFF) };
                one(2 * o) | if second { one(2 * o + 1) << 16 } else { 0 }
            }
            _ => 0,
        })
        .collect()
}

fn build() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let f32t = b.type_float(32, None);
    let v3 = b.type_vector(u32t, 3);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let p_fn = b.type_pointer(None, StorageClass::Function, u32t);
    let pc = b.type_struct(vec![u32t; PC_WORDS]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..PC_WORDS as u32 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let k: Vec<Word> = (0..=32).map(|i| b.constant_bit32(u32t, i)).collect();
    let k_row = b.constant_bit32(u32t, ROW);
    let k_n24 = b.constant_bit32(u32t, 0xFF_FFFF);
    let k_m23 = b.constant_bit32(u32t, 0x7F_FFFF);
    let k_hidden = b.constant_bit32(u32t, 0x80_0000);
    let k_ff = b.constant_bit32(u32t, 0xFF);
    let k_150 = b.constant_bit32(u32t, 150);
    let k_62 = b.constant_bit32(u32t, 62);
    let k_127 = b.constant_bit32(u32t, 127);
    let k_63 = b.constant_bit32(u32t, 63);
    let k_1 = k[1];
    let k_2 = k[2];
    let k_3 = k[3];
    let k_c = b.constant_bit32(u32t, 0x3);
    let f_zero = b.constant_bit32(f32t, 0.0f32.to_bits());
    let f_one = b.constant_bit32(f32t, 1.0f32.to_bits());
    let u64c = |b: &mut Builder, v: u64| b.constant_bit64(u64t, v);
    let k32_64 = u64c(&mut b, 32);
    let k2_64 = u64c(&mut b, 2);
    let k4_64 = u64c(&mut b, 4);
    let k_n64 = u64c(&mut b, 0xFF_FFFF);
    let k_n16_64 = u64c(&mut b, 0xFFFF);
    let k_2n16_64 = u64c(&mut b, 0x1_FFFE);
    let k_2n24_64 = u64c(&mut b, 0x1FF_FFFE);
    let k_2p24_64 = u64c(&mut b, 1 << 24);
    let k_ffff = b.constant_bit32(u32t, 0xFFFF);
    let k1_64 = u64c(&mut b, 1);
    let k0_64 = u64c(&mut b, 0);
    let k_ffffffff_64 = u64c(&mut b, 0xFFFF_FFFF);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcw = Vec::with_capacity(PC_WORDS);
    for i in 0..PC_WORDS {
        let p = b.access_chain(p_pcu, None, pcv, [k[i]])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let addr64 = |b: &mut Builder, lo: Word, hi: Word| -> Result<Word, rspirv::dr::Error> {
        let l = b.u_convert(u64t, None, lo)?;
        let h = b.u_convert(u64t, None, hi)?;
        let h = b.shift_left_logical(u64t, None, h, k32_64)?;
        b.bitwise_or(u64t, None, l, h)
    };
    let src = addr64(&mut b, pcw[0], pcw[1])?;
    let dst = addr64(&mut b, pcw[2], pcw[3])?;
    let (count, mode, aux) = (pcw[4], pcw[5], pcw[6]);
    let g = b.load(v3, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let row = b.i_mul(u32t, None, gy, k_row)?;
    let o = b.i_add(u32t, None, row, gx)?;
    let inside = b.u_less_than(bool_, None, o, count)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    // The dword `idx` of the source.
    let load_at = |b: &mut Builder, idx: Word| -> Result<Word, rspirv::dr::Error> {
        let i64_ = b.u_convert(u64t, None, idx)?;
        let off = b.shift_left_logical(u64t, None, i64_, k2_64)?;
        let at = b.i_add(u64t, None, src, off)?;
        let p = b.convert_u_to_ptr(p_dev, None, at)?;
        b.load(u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])
    };
    let out = b.variable(p_fn, None, StorageClass::Function, None);
    b.store(out, k[0], None, [])?;
    let is_rate4 = b.i_equal(bool_, None, mode, k[0])?;
    let is_rate2 = b.i_equal(bool_, None, mode, k[7])?;
    let is0 = b.logical_or(bool_, None, is_rate4, is_rate2)?;
    let (l_rate, l_depth, l_join) = (b.id(), b.id(), b.id());
    b.selection_merge(l_join, SelectionControl::NONE)?;
    b.branch_conditional(is0, l_rate, l_depth, [])?;
    // Mode 0: four HTILE dwords to four attachment texels.
    b.begin_block(Some(l_rate))?;
    {
        let base = b.shift_left_logical(u32t, None, o, k_2)?;
        let mut packed = k[0];
        for j in 0..4u32 {
            let t = b.i_add(u32t, None, base, k[j as usize])?;
            let w = load_at(&mut b, t)?;
            let s6 = b.shift_right_logical(u32t, None, w, k[6])?;
            let vx = b.bitwise_and(u32t, None, s6, k_3)?;
            let s10 = b.shift_right_logical(u32t, None, w, k[10])?;
            let vy = b.bitwise_and(u32t, None, s10, k_3)?;
            let vx = b.ext_inst(u32t, None, glsl, G::UMin as u32, [Operand::IdRef(vx), Operand::IdRef(k_2)])?;
            let vy = b.ext_inst(u32t, None, glsl, G::UMin as u32, [Operand::IdRef(vy), Operand::IdRef(k_2)])?;
            // Mode 7 (the 2 bit encoding): one bit of each rate, x at bit 10 and y at bit 11.
            let s10b = b.shift_right_logical(u32t, None, w, k[10])?;
            let x2 = b.bitwise_and(u32t, None, s10b, k_1)?;
            let s11 = b.shift_right_logical(u32t, None, w, k[11])?;
            let y2 = b.bitwise_and(u32t, None, s11, k_1)?;
            let vx = b.select(u32t, None, is_rate2, x2, vx)?;
            let vy = b.select(u32t, None, is_rate2, y2, vy)?;
            let sx = b.shift_left_logical(u32t, None, vx, k_2)?;
            let code = b.bitwise_or(u32t, None, sx, vy)?;
            let ok = b.u_less_than(bool_, None, t, aux)?;
            let code = b.select(u32t, None, ok, code, k[0])?;
            let at = b.shift_left_logical(u32t, None, code, k[8 * j as usize])?;
            packed = b.bitwise_or(u32t, None, packed, at)?;
        }
        b.store(out, packed, None, [])?;
    }
    b.branch(l_join)?;
    // Modes 1 to 6: depth words. Every value is computed straight line from the loaded dwords and the mode picks one.
    b.begin_block(Some(l_depth))?;
    {
        let is = |b: &mut Builder, m: u32| b.i_equal(bool_, None, mode, k[m as usize]);
        let (is1, is2, is3, is4, is5) = (is(&mut b, 1)?, is(&mut b, 2)?, is(&mut b, 3)?, is(&mut b, 4)?, is(&mut b, 5)?);
        let is6 = is(&mut b, 6)?;
        let is_pair = b.logical_or(bool_, None, is4, is6)?;
        let is_half = b.logical_or(bool_, None, is3, is5)?;
        // Which source dwords: a dword a word (1, 2), the dword of a pair of 16-bit words (3, 5: dword o / 2), or two dwords (4, 6: 2o and 2o + 1,
        // the second only when it is inside `aux` texels, so no load is past the source).
        let o2 = b.shift_left_logical(u32t, None, o, k_1)?;
        let o2p1 = b.i_add(u32t, None, o2, k_1)?;
        let oh = b.shift_right_logical(u32t, None, o, k_1)?;
        let idx_half = b.select(u32t, None, is_half, oh, o)?;
        let idx0 = b.select(u32t, None, is_pair, o2, idx_half)?;
        let second_in = b.u_less_than(bool_, None, o2p1, aux)?;
        let second = b.logical_and(bool_, None, is_pair, second_in)?;
        let idx1 = b.select(u32t, None, second, o2p1, idx0)?;
        let w = load_at(&mut b, idx0)?;
        let w1 = load_at(&mut b, idx1)?;
        // The 16-bit word `o & 1` of the dword (modes 3 and 5).
        let odd = b.bitwise_and(u32t, None, o, k_1)?;
        let sh16 = b.shift_left_logical(u32t, None, odd, k[4])?;
        let half_sh = b.shift_right_logical(u32t, None, w, sh16)?;
        let c16 = b.bitwise_and(u32t, None, half_sh, k_ffff)?;
        // `f32_to_unorm(f, bits)` of the float bits `w`, for the unorm maximum `n32` (u32) and `n64` (u64).
        let to_unorm = |b: &mut Builder, w: Word, n32: Word, n64: Word| -> Result<Word, rspirv::dr::Error> {
            let fl = b.bitcast(f32t, None, w)?;
            let pos = b.f_ord_greater_than(bool_, None, fl, f_zero)?;
            let big = b.f_ord_greater_than_equal(bool_, None, fl, f_one)?;
            let sh23 = b.shift_right_logical(u32t, None, w, k[23])?;
            let e = b.bitwise_and(u32t, None, sh23, k_ff)?;
            let mant = b.bitwise_and(u32t, None, w, k_m23)?;
            let m32 = b.bitwise_or(u32t, None, mant, k_hidden)?;
            let m = b.u_convert(u64t, None, m32)?;
            let s = b.i_sub(u32t, None, k_150, e)?;
            let p = b.i_mul(u64t, None, m, n64)?;
            let s_m1 = b.i_sub(u32t, None, s, k_1)?;
            let s_m1_64 = b.u_convert(u64t, None, s_m1)?;
            let half = b.shift_left_logical(u64t, None, k1_64, s_m1_64)?;
            let sum = b.i_add(u64t, None, p, half)?;
            let s64 = b.u_convert(u64t, None, s)?;
            let r = b.shift_right_logical(u64t, None, sum, s64)?;
            let r32 = b.u_convert(u32t, None, r)?;
            let e0 = b.i_equal(bool_, None, e, k[0])?;
            let tiny = b.u_greater_than(bool_, None, s, k_62)?;
            let zero_case = b.logical_or(bool_, None, e0, tiny)?;
            let mid = b.select(u32t, None, zero_case, k[0], r32)?;
            let v_big = b.select(u32t, None, big, n32, mid)?;
            b.select(u32t, None, pos, v_big, k[0])
        };
        // `unorm_to_f32(c, bits)`: the float bits of `c / n`, `n64` the unorm maximum as a u64.
        let to_float = |b: &mut Builder, c: Word, n64: Word| -> Result<Word, rspirv::dr::Error> {
            let c_zero = b.i_equal(bool_, None, c, k[0])?;
            let msb_c = b.ext_inst(u32t, None, glsl, G::FindUMsb as u32, [Operand::IdRef(c)])?;
            let kk = b.i_sub(u32t, None, k_63, msb_c)?;
            let c64 = b.u_convert(u64t, None, c)?;
            let kk64 = b.u_convert(u64t, None, kk)?;
            let num = b.shift_left_logical(u64t, None, c64, kk64)?;
            let q = b.u_div(u64t, None, num, n64)?;
            let rr = b.u_mod(u64t, None, num, n64)?;
            let q_hi64 = b.shift_right_logical(u64t, None, q, k32_64)?;
            let q_hi = b.u_convert(u32t, None, q_hi64)?;
            let q_lo64 = b.bitwise_and(u64t, None, q, k_ffffffff_64)?;
            let q_lo = b.u_convert(u32t, None, q_lo64)?;
            let hi_nz = b.i_not_equal(bool_, None, q_hi, k[0])?;
            let msb_hi = b.ext_inst(u32t, None, glsl, G::FindUMsb as u32, [Operand::IdRef(q_hi)])?;
            let msb_hi = b.i_add(u32t, None, msb_hi, k[32])?;
            let msb_lo = b.ext_inst(u32t, None, glsl, G::FindUMsb as u32, [Operand::IdRef(q_lo)])?;
            let msb_q = b.select(u32t, None, hi_nz, msb_hi, msb_lo)?;
            let len = b.i_add(u32t, None, msb_q, k_1)?;
            let shift = b.i_sub(u32t, None, len, k[24])?;
            let shift64 = b.u_convert(u64t, None, shift)?;
            let mut mm = b.shift_right_logical(u64t, None, q, shift64)?;
            let one_sh = b.shift_left_logical(u64t, None, k1_64, shift64)?;
            let mask = b.i_sub(u64t, None, one_sh, k1_64)?;
            let rem = b.bitwise_and(u64t, None, q, mask)?;
            let sh_m1 = b.i_sub(u32t, None, shift, k_1)?;
            let sh_m1_64 = b.u_convert(u64t, None, sh_m1)?;
            let half2 = b.shift_left_logical(u64t, None, k1_64, sh_m1_64)?;
            let gt = b.u_greater_than(bool_, None, rem, half2)?;
            let eq = b.i_equal(bool_, None, rem, half2)?;
            let r_nz = b.i_not_equal(bool_, None, rr, k0_64)?;
            let m_odd64 = b.bitwise_and(u64t, None, mm, k1_64)?;
            let m_odd = b.i_equal(bool_, None, m_odd64, k1_64)?;
            let tie_up = b.logical_or(bool_, None, r_nz, m_odd)?;
            let eq_up = b.logical_and(bool_, None, eq, tie_up)?;
            let up = b.logical_or(bool_, None, gt, eq_up)?;
            let inc = b.select(u64t, None, up, k1_64, k0_64)?;
            mm = b.i_add(u64t, None, mm, inc)?;
            let carry = b.i_equal(bool_, None, mm, k_2p24_64)?;
            let mm_half = b.shift_right_logical(u64t, None, mm, k1_64)?;
            let mm = b.select(u64t, None, carry, mm_half, mm)?;
            let shift_c = b.i_add(u32t, None, shift, k_1)?;
            let shift = b.select(u32t, None, carry, shift_c, shift)?;
            // exp2 = 23 + shift - k, the biased exponent exp2 + 127.
            let t = b.i_add(u32t, None, shift, k[23])?;
            let t = b.i_add(u32t, None, t, k_127)?;
            let biased = b.i_sub(u32t, None, t, kk)?;
            let e_bits = b.shift_left_logical(u32t, None, biased, k[23])?;
            let mm32 = b.u_convert(u32t, None, mm)?;
            let frac = b.bitwise_and(u32t, None, mm32, k_m23)?;
            let f_bits = b.bitwise_or(u32t, None, e_bits, frac)?;
            b.select(u32t, None, c_zero, k[0], f_bits)
        };
        // `rescale(c, from, to)`: (2 c nt + nf) / (2 nf), the unorm maxima as u64 (`nf`, `nt`) and twice `nf` (`nf2`).
        let rescale = |b: &mut Builder, c: Word, nf: Word, nf2: Word, nt: Word| -> Result<Word, rspirv::dr::Error> {
            let c64 = b.u_convert(u64t, None, c)?;
            let p = b.i_mul(u64t, None, c64, nt)?;
            let p2 = b.shift_left_logical(u64t, None, p, k1_64)?;
            let sum = b.i_add(u64t, None, p2, nf)?;
            let q = b.u_div(u64t, None, sum, nf2)?;
            b.u_convert(u32t, None, q)
        };
        let c24 = b.bitwise_and(u32t, None, w, k_n24)?;
        let c24b = b.bitwise_and(u32t, None, w1, k_n24)?;
        // Mode 1: float to the 24-bit word. Mode 2: the 24-bit word to the float. Mode 3: a 16-bit word to the float.
        let m1 = to_unorm(&mut b, w, k_n24, k_n64)?;
        let m2 = to_float(&mut b, c24, k_n64)?;
        let m3 = to_float(&mut b, c16, k_n16_64)?;
        // Mode 4: two floats to two 16-bit words (the second 0 past `aux`).
        let lo4 = to_unorm(&mut b, w, k_ffff, k_n16_64)?;
        let hi4 = to_unorm(&mut b, w1, k_ffff, k_n16_64)?;
        let hi4 = b.select(u32t, None, second, hi4, k[0])?;
        let hi4s = b.shift_left_logical(u32t, None, hi4, k[16])?;
        let m4 = b.bitwise_or(u32t, None, lo4, hi4s)?;
        // Mode 5: a 16-bit word to the 24-bit word. Mode 6: two 24-bit words to two 16-bit words.
        let m5 = rescale(&mut b, c16, k_n16_64, k_2n16_64, k_n64)?;
        let lo6 = rescale(&mut b, c24, k_n64, k_2n24_64, k_n16_64)?;
        let hi6 = rescale(&mut b, c24b, k_n64, k_2n24_64, k_n16_64)?;
        let hi6 = b.select(u32t, None, second, hi6, k[0])?;
        let hi6s = b.shift_left_logical(u32t, None, hi6, k[16])?;
        let m6 = b.bitwise_or(u32t, None, lo6, hi6s)?;
        let v = b.select(u32t, None, is5, m5, m6)?;
        let v = b.select(u32t, None, is4, m4, v)?;
        let v = b.select(u32t, None, is3, m3, v)?;
        let v = b.select(u32t, None, is2, m2, v)?;
        let v = b.select(u32t, None, is1, m1, v)?;
        b.store(out, v, None, [])?;
    }
    b.branch(l_join)?;
    b.begin_block(Some(l_join))?;
    let v = b.load(u32t, None, out, None, [])?;
    let o64 = b.u_convert(u64t, None, o)?;
    let o4 = b.shift_left_logical(u64t, None, o64, k2_64)?;
    let at = b.i_add(u64t, None, dst, o4)?;
    let p = b.convert_u_to_ptr(p_dev, None, at)?;
    b.store(p, v, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [LOCAL_SIZE, 1, 1]);
    let _ = (k4_64, k_c, k_n24);
    Ok(finish(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The module is well formed enough to load back: the magic word, a compute entry named `main` with the 64-wide local size, the three
    /// capabilities it needs, and the push-constant block of eight dwords.
    #[test]
    fn covdbz4_the_word_map_module_loads_back_with_its_entry_and_capabilities() {
        let words = word_map();
        assert_eq!(words[0], 0x0723_0203);
        let module = rspirv::dr::load_words(&words).expect("a loadable module");
        assert_eq!(module.entry_points.len(), 1);
        let caps: Vec<_> = module.capabilities.iter().filter_map(|i| match i.operands[0] {
            rspirv::dr::Operand::Capability(c) => Some(c),
            _ => None,
        }).collect();
        for need in [Capability::Shader, Capability::Int64, Capability::PhysicalStorageBufferAddresses] {
            assert!(caps.contains(&need), "{need:?}");
        }
        assert!(module.execution_modes.iter().any(|i| i.operands.contains(&rspirv::dr::Operand::LiteralBit32(LOCAL_SIZE))));
    }

    /// The 2 bit HTILE dword model of mode 7 (covdbz6): bit 10 is the x rate and bit 11 the y rate, every pair, other bits of the word not read.
    #[test]
    fn covdbz6_htile_rate_texel_2bit_every_field_pair() {
        for x in 0..2u32 {
            for y in 0..2u32 {
                for junk in [0u32, !0xC00 & 0xFFFF_FFFF] {
                    let w = (junk & !((1 << 10) | (1 << 11))) | (x << 10) | (y << 11);
                    assert_eq!(htile_rate_texel_2bit(w), ((x << 2) | y) as u8, "{x} {y}");
                }
            }
        }
    }

    /// The HTILE dword model of mode 0: every pair of the two 2-bit fields, other bits of the word not read, 8 held as 4.
    #[test]
    fn covdbz4_htile_rate_texel_every_field_pair() {
        for x in 0..4u32 {
            for y in 0..4u32 {
                for junk in [0u32, !0xCC0 & 0xFFFF_FFFF] {
                    let w = (junk & !((3 << 6) | (3 << 10))) | (x << 6) | (y << 10);
                    assert_eq!(htile_rate_texel(w), ((x.min(2) << 2) | y.min(2)) as u8, "{x} {y}");
                }
            }
        }
    }
}
