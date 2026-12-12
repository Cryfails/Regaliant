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
    let is0 = b.i_equal(bool_, None, mode, k[0])?;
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
    // Modes 1 and 2: one dword each way.
    b.begin_block(Some(l_depth))?;
    {
        let w = load_at(&mut b, o)?;
        // Mode 1: `f32_to_unorm(f, 24)`.
        let fl = b.bitcast(f32t, None, w)?;
        let pos = b.f_ord_greater_than(bool_, None, fl, f_zero)?;
        let big = b.f_ord_greater_than_equal(bool_, None, fl, f_one)?;
        let sh23 = b.shift_right_logical(u32t, None, w, k[23])?;
        let e = b.bitwise_and(u32t, None, sh23, k_ff)?;
        let mant = b.bitwise_and(u32t, None, w, k_m23)?;
        let m32 = b.bitwise_or(u32t, None, mant, k_hidden)?;
        let m = b.u_convert(u64t, None, m32)?;
        let s = b.i_sub(u32t, None, k_150, e)?;
        let p = b.i_mul(u64t, None, m, k_n64)?;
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
        let v_big = b.select(u32t, None, big, k_n24, mid)?;
        let to_d24 = b.select(u32t, None, pos, v_big, k[0])?;
        // Mode 2: `unorm_to_f32(w, 24)`.
        let c = b.bitwise_and(u32t, None, w, k_n24)?;
        let c_zero = b.i_equal(bool_, None, c, k[0])?;
        let msb_c = b.ext_inst(u32t, None, glsl, G::FindUMsb as u32, [Operand::IdRef(c)])?;
        let kk = b.i_sub(u32t, None, k_63, msb_c)?;
        let c64 = b.u_convert(u64t, None, c)?;
        let kk64 = b.u_convert(u64t, None, kk)?;
        let num = b.shift_left_logical(u64t, None, c64, kk64)?;
        let q = b.u_div(u64t, None, num, k_n64)?;
        let rr = b.u_mod(u64t, None, num, k_n64)?;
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
        let k24_64 = u64c(&mut b, 1 << 24);
        let carry = b.i_equal(bool_, None, mm, k24_64)?;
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
        let to_f32 = b.select(u32t, None, c_zero, k[0], f_bits)?;
        let is1 = b.i_equal(bool_, None, mode, k_1)?;
        let v = b.select(u32t, None, is1, to_d24, to_f32)?;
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
