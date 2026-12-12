//! A proof, once per pixel program, of the constant words a colour export of it leaves in a target (the pixel twin of `fillproof.rs`).
//!
//! A pixel program whose colour exports are literals, inline constants or user SGPRs (through `v_mov_b32`) writes the same value to every
//! pixel it shades. When the draw covers its whole target and the target's colour block stores those values without conversion, every texel
//! of the target holds one pattern, and so every dword of the target's bytes holds one word. That is how a game clears depth metadata through
//! a colour draw (the target's memory is a depth image's HTILE words), `images/alias/htile.rs`.
//!
//! The proof is a straight-line walk over the decoded program (no program is named by its address, hash or instruction list): every instruction
//! has a rule below, any other is a named refusal. Sources, all primary:
//! - the AMD RDNA2 ISA, 11.1 "Microcode Encoding", Table 56 (EXP): TARGET 0..7 is MRT0..7, EN is VSRC0..3 enables for COMPR 0 and, for
//!   COMPR 1, 0x3 (VSRC0: R and G, R in the low bits), 0xC (VSRC1: B and A), 0xF both; VSRC0..3 are R, G, B, A for an MRT;
//! - the ISA's scalar operand table (5.2): codes 128..192 are the integers 0..64, 193..208 are -1..-16, 240..247 are 0.5, -0.5, 1.0, -1.0, 2.0,
//!   -2.0, 4.0, -4.0, 255 is the 32-bit literal that follows the instruction;
//! - V_MOV_B32; V_CVT_PKRTZ_F16_F32 ("convert two single-precision floats into a packed FP16 result and round to zero ... intended for use with
//!   16-bit compressed exports"); V_CVT_PK_U16_U32 and V_CVT_PK_I16_I32 (D.u16_lo = S0, D.u16_hi = S1, saturating): a value inside the 16-bit range
//!   is copied;
//! - the register database (Mesa `gfx103.json`): SPI_SHADER_COL_FORMAT's EXPORT_FORMAT per MRT (`SPI_SHADER_EX_FORMAT`: 1 32_R, 2 32_GR, 3 32_AR,
//!   4 FP16_ABGR, 5 UNORM16_ABGR, 6 SNORM16_ABGR, 7 UINT16_ABGR, 8 SINT16_ABGR, 9 32_ABGR), CB_COLORn_INFO FORMAT (`ColorFormat`), NUMBER_TYPE
//!   (`SurfaceNumber`) and COMP_SWAP (`SurfaceSwap`).
//!
//! What the colour block makes of an exported value is exact only where it is a bit copy (a 32-bit FLOAT, UINT or SINT channel of a 32-bit
//! export, a 16-bit FLOAT channel of an FP16 export, a 16-bit UINT or SINT channel of a UINT16 or SINT16 export, a wider channel of the
//! same kind by zero or sign extension, a value inside a narrower integer channel) or a normalized endpoint (0.0 and 1.0 of an UNORM, SNORM or
//! SRGB channel, -1.0 of an SNORM one; Vulkan, "Conversion from Floating-Point to Normalized Fixed-Point": the endpoints are exact). Any other
//! value is `ps_fill_format_inexact`.
//!
//! Cost: once per prepared pixel stage, one pass over its instructions; per draw (only for a slot whose target has a depth partner with HTILE)
//! a few comparisons. Nothing on the GPU.

use rdna::{Enc, Ext, Inst};
use std::sync::Arc;

pub mod why {
    pub const BRANCH: &str = "ps_fill_branch_or_exec";
    pub const UNLISTED: &str = "ps_fill_instruction_without_rule";
    pub const MODIFIERS: &str = "ps_fill_instruction_modifiers";
    pub const NO_EXPORT: &str = "ps_fill_no_color_export";
    pub const DEPTH_EXPORT: &str = "ps_fill_depth_or_mask_export";
    pub const NOT_CONSTANT: &str = "ps_fill_export_not_constant";
    pub const FORMAT_INEXACT: &str = "ps_fill_format_inexact";
    pub const NOT_UNIFORM: &str = "ps_fill_word_not_uniform";
    pub const EXPORT_FORMAT: &str = "ps_fill_export_format";
}

/// A value of the program that is known without running it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// The bits of the constant.
    Const(u32),
    /// The word user SGPR `n` holds when the draw runs.
    User(u16),
}

/// What one export to an MRT slot leaves: its enable mask, whether it is the 16-bit packed form, and the word of each VSRC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotExport {
    pub compr: bool,
    pub en: u8,
    pub srcs: [Option<Word>; 4],
}

/// The constant exports of a pixel program, per MRT slot (the last export to a slot is the one that stands).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PsExports {
    pub slots: [Option<SlotExport>; 8],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sym {
    Unknown,
    Word(Word),
}

/// The proof for a decoded pixel program run with `user_sgprs` words of user data.
pub fn prove(insts: &[Inst], user_sgprs: u16) -> Result<PsExports, &'static str> {
    let mut sgpr = vec![Sym::Unknown; 128];
    for (n, s) in sgpr.iter_mut().enumerate().take(106) {
        if (n as u16) < user_sgprs {
            *s = Sym::Word(Word::User(n as u16));
        }
    }
    let mut vgpr = vec![Sym::Unknown; 256];
    let mut out = PsExports::default();
    let mut ended = false;
    let mut exported = false;
    let value = |code: u16, i: &Inst, sgpr: &[Sym], vgpr: &[Sym]| -> Sym {
        match code {
            0..=105 => sgpr[code as usize],
            128..=192 => Sym::Word(Word::Const(u32::from(code - 128))),
            193..=208 => Sym::Word(Word::Const((-(i32::from(code) - 192)) as u32)),
            // 240..247: 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0 (ISA 5.2).
            240 => Sym::Word(Word::Const(0.5f32.to_bits())),
            241 => Sym::Word(Word::Const((-0.5f32).to_bits())),
            242 => Sym::Word(Word::Const(1.0f32.to_bits())),
            243 => Sym::Word(Word::Const((-1.0f32).to_bits())),
            244 => Sym::Word(Word::Const(2.0f32.to_bits())),
            245 => Sym::Word(Word::Const((-2.0f32).to_bits())),
            246 => Sym::Word(Word::Const(4.0f32.to_bits())),
            247 => Sym::Word(Word::Const((-4.0f32).to_bits())),
            rdna::OP_LITERAL => i.lit.map_or(Sym::Unknown, |l| Sym::Word(Word::Const(l))),
            c if c >= rdna::OP_VGPR0 => vgpr[(c - rdna::OP_VGPR0) as usize % 256],
            _ => Sym::Unknown,
        }
    };
    for i in insts {
        if ended {
            // After the program's end only padding.
            if i.enc != Enc::Sopp || i.branch_target().is_some() {
                return Err(why::BRANCH);
            }
            continue;
        }
        let name = i.name().ok_or(why::UNLISTED)?;
        match (i.enc, name) {
            (Enc::Sopp, "s_endpgm") => ended = true,
            (Enc::Sopp, "s_nop" | "s_waitcnt") | (Enc::Sopk, "s_waitcnt_vscnt" | "s_waitcnt_vmcnt") => {}
            (Enc::Sopp, _) => return Err(why::BRANCH),
            (Enc::Vop1, "v_mov_b32") => {
                if i.ext != Ext::None {
                    return Err(why::MODIFIERS);
                }
                vgpr[i.vdst() as usize % 256] = value(i.src(0), i, &sgpr, &vgpr);
            }
            (Enc::Vop2 | Enc::Vop3, "v_cvt_pkrtz_f16_f32" | "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32") => {
                if i.enc == Enc::Vop3 && (i.vop3_abs() != 0 || i.vop3_neg() != 0 || i.vop3_clamp() || i.vop3_omod() != 0 || i.vop3_opsel() != 0) {
                    return Err(why::MODIFIERS);
                }
                let (a, b) = (value(i.src(0), i, &sgpr, &vgpr), value(i.src(1), i, &sgpr, &vgpr));
                vgpr[i.vdst() as usize % 256] = match (a, b) {
                    (Sym::Word(Word::Const(a)), Sym::Word(Word::Const(b))) => pack16(name, a, b).map_or(Sym::Unknown, |w| Sym::Word(Word::Const(w))),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Exp, _) => {
                let target = i.exp_target();
                if target >= 8 {
                    // MRTZ (8) writes the depth, the null target (9) nothing, the others are not pixel exports: a depth or a mask export is
                    // not a colour constant; an export with no channel enabled to MRTZ or null stores nothing.
                    if i.exp_en() == 0 && target <= 9 {
                        continue;
                    }
                    return Err(why::DEPTH_EXPORT);
                }
                if rdna::translate::export_writes_nothing(i) {
                    continue;
                }
                let (en, compr) = (i.exp_en() as u8, i.exp_compr());
                let mut srcs = [None; 4];
                for k in 0..4 {
                    let enabled = if compr { en & (3 << (2 * k)) != 0 && k < 2 } else { en & (1 << k) != 0 };
                    if !enabled {
                        continue;
                    }
                    // A packed half-enable names both halves of one VGPR: 0x3 or 0xC (a lone bit is not a valid value, Table 56).
                    if compr && en & (3 << (2 * k)) != 3 << (2 * k) {
                        return Err(why::NOT_CONSTANT);
                    }
                    match vgpr[i.exp_src(k) as usize % 256] {
                        Sym::Word(w) => srcs[k] = Some(w),
                        Sym::Unknown => return Err(why::NOT_CONSTANT),
                    }
                }
                out.slots[target as usize] = Some(SlotExport { compr, en, srcs });
                exported = true;
            }
            // A scalar instruction writes at most the pair at its destination; a saved copy of EXEC or a wave-quad mask changes no value
            // the exports use. The destination is forgotten (never a user SGPR the exports read, unless the program overwrote it).
            (Enc::Sop1 | Enc::Sop2 | Enc::Sopk, _) => {
                let d = usize::from(i.sdst());
                if d < 106 {
                    sgpr[d] = Sym::Unknown;
                    if name.ends_with("_b64") && d + 1 < 106 {
                        sgpr[d + 1] = Sym::Unknown;
                    }
                }
            }
            _ => return Err(why::UNLISTED),
        }
    }
    if !ended {
        return Err(why::BRANCH);
    }
    if !exported {
        return Err(why::NO_EXPORT);
    }
    Ok(out)
}

/// The packed 16-bit pair of two constant words, None when the form is not exact: FP16 needs two values exact in f16 (then rounding toward zero is
/// exact), the integer forms need a value inside the 16-bit range (the instruction saturates, a value in range is copied).
fn pack16(name: &str, a: u32, b: u32) -> Option<u32> {
    match name {
        "v_cvt_pkrtz_f16_f32" => Some(u32::from(f16_exact(a)?) | u32::from(f16_exact(b)?) << 16),
        "v_cvt_pk_u16_u32" => (a <= 0xFFFF && b <= 0xFFFF).then_some(a | b << 16),
        "v_cvt_pk_i16_i32" => {
            let ok = |v: u32| (-0x8000..=0x7FFF).contains(&(v as i32));
            (ok(a) && ok(b)).then_some((a & 0xFFFF) | (b & 0xFFFF) << 16)
        }
        _ => None,
    }
}

/// The f16 bits of the f32 `bits` when the value is exactly representable (no rounding, no NaN, no infinity).
pub fn f16_exact(bits: u32) -> Option<u16> {
    let (sign, exp, frac) = ((bits >> 31) as u16, ((bits >> 23) & 0xFF) as i32, bits & 0x7F_FFFF);
    if exp == 0xFF {
        return None;
    }
    if exp == 0 {
        // Zero is exact; a nonzero f32 subnormal is below f16's range.
        return (frac == 0).then_some(sign << 15);
    }
    let e = exp - 127;
    if (-14..=15).contains(&e) {
        // A normal f16 has 10 fraction bits.
        return (frac & 0x1FFF == 0).then(|| sign << 15 | ((e + 15) as u16) << 10 | (frac >> 13) as u16);
    }
    if (-24..-14).contains(&e) {
        // A subnormal f16: the value is frac_h * 2^-24 for a 10-bit frac_h.
        // The value is `full * 2^(e - 23)`; an f16 subnormal is `m * 2^-24`, so m is `full >> (-e - 1)` when no bit is lost.
        let full = frac | 0x80_0000;
        let drop = (-e - 1) as u32;
        return (full & ((1u32 << drop) - 1) == 0).then(|| sign << 15 | (full >> drop) as u16);
    }
    None
}

impl PsExports {
    /// The words of slot `slot`'s export for a draw with user data `user`: (packed, enable mask, VSRC0..3). None: no export to the slot, or a
    /// word no user SGPR of the draw holds.
    pub fn words(&self, slot: usize, user: &[u32]) -> Option<(bool, u8, [u32; 4])> {
        let e = self.slots.get(slot).copied().flatten()?;
        let mut w = [0u32; 4];
        for k in 0..4 {
            w[k] = match e.srcs[k] {
                None => 0,
                Some(Word::Const(c)) => c,
                Some(Word::User(n)) => *user.get(usize::from(n))?,
            };
        }
        Some((e.compr, e.en, w))
    }
}

/// What the colour block stores of one slot: the registers' fields.
#[derive(Clone, Copy, Debug)]
pub struct CbSlot {
    /// SPI_SHADER_COL_FORMAT.COLn_EXPORT_FORMAT (`SPI_SHADER_EX_FORMAT`).
    pub ex_format: u32,
    /// CB_COLORn_INFO.FORMAT (`ColorFormat`), NUMBER_TYPE (`SurfaceNumber`) and COMP_SWAP (`SurfaceSwap`).
    pub format: u32,
    pub number: u32,
    pub comp_swap: u32,
}

const UNORM: u32 = 0;
const SNORM: u32 = 1;
const UINT: u32 = 4;
const SINT: u32 = 5;
const SRGB: u32 = 6;
const FLOAT: u32 = 7;

/// The channels and bits of a stored `ColorFormat`: only those of whole-byte channels.
fn stored(format: u32) -> Option<(usize, u32)> {
    Some(match format {
        1 => (1, 8),
        2 => (1, 16),
        3 => (2, 8),
        4 => (1, 32),
        5 => (2, 16),
        10 => (4, 8),
        11 => (2, 32),
        12 => (4, 16),
        14 => (4, 32),
        _ => return None,
    })
}

/// The stored channel count of a `ColorFormat` this module reads (whole-byte channels only), None for any other.
pub fn stored_channels(format: u32) -> Option<usize> {
    stored(format).map(|s| s.0)
}

/// The bytes of one texel the colour block stores for the export `(compr, en, words)` of a slot with registers `cb`, and its length (1, 2, 4, 8 or
/// 16 bytes). See the module text for what is exact.
pub fn texel(compr: bool, en: u8, words: [u32; 4], cb: CbSlot) -> Result<([u8; 16], usize), &'static str> {
    // The export format must be the form of the exports: 32-bit exports are 1 (R), 2 (GR) and 9 (ABGR), packed ones 4, 7 and 8 (ISA Table 56
    // and the register database); 3 (32_AR), 5 and 6 (the normalized 16-bit forms) and 0 (ZERO, no export) give no constant here.
    let packed = match (cb.ex_format, compr) {
        (1 | 2 | 9, false) => false,
        (4 | 7 | 8, true) => true,
        _ => return Err(why::EXPORT_FORMAT),
    };
    if cb.comp_swap != 0 {
        return Err(why::FORMAT_INEXACT);
    }
    let (n, bits) = stored(cb.format).ok_or(why::FORMAT_INEXACT)?;
    let mut out = [0u8; 16];
    for ch in 0..n {
        // The component of this stored channel (SWAP_STD: channel i is R, G, B, A in turn), and its enable.
        let comp = if packed { words[ch / 2] >> (16 * (ch % 2)) & 0xFFFF } else { words[ch] };
        let enabled = if packed { en & (3 << (2 * (ch / 2))) == 3 << (2 * (ch / 2)) } else { en & (1 << ch) != 0 };
        if !enabled {
            return Err(why::FORMAT_INEXACT);
        }
        let v = channel(comp, packed, cb.ex_format, cb.number, bits).ok_or(why::FORMAT_INEXACT)?;
        let at = ch * bits as usize / 8;
        out[at..at + bits as usize / 8].copy_from_slice(&v.to_le_bytes()[..bits as usize / 8]);
    }
    Ok((out, n * bits as usize / 8))
}

/// One stored channel of `bits` bits from the exported component `comp` (16 bits of a packed pair or the 32-bit word), None when not exact.
fn channel(comp: u32, packed: bool, ex_format: u32, number: u32, bits: u32) -> Option<u32> {
    let max = |b: u32| if b >= 32 { u32::MAX } else { (1u32 << b) - 1 };
    match (packed, ex_format, number) {
        // 32-bit export, float target: a 32-bit channel copies the bits, a 16-bit one needs an exact f16.
        (false, _, FLOAT) => match bits {
            32 => Some(comp),
            16 => f16_exact(comp).map(u32::from),
            _ => None,
        },
        (false, _, UINT) => (u64::from(comp) <= u64::from(max(bits))).then_some(comp),
        (false, _, SINT) => {
            let v = comp as i32;
            let (lo, hi) = if bits >= 32 { (i64::from(i32::MIN), i64::from(i32::MAX)) } else { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) };
            (lo..=hi).contains(&i64::from(v)).then_some((v as u32) & max(bits))
        }
        (false, _, UNORM | SRGB) => unorm_endpoint(comp, bits, false),
        (false, _, SNORM) => unorm_endpoint(comp, bits, true),
        // FP16 export (4): a 16-bit float channel copies, a 32-bit one converts exactly; the normalized ones take 0.0 and 1.0.
        (true, 4, FLOAT) => match bits {
            16 => Some(comp),
            32 => Some(f16_to_f32(comp as u16)),
            _ => None,
        },
        (true, 4, UNORM | SRGB | SNORM) => {
            let h = comp as u16;
            let one = if number == SNORM { max(bits - 1) } else { max(bits) };
            match h {
                0x0000 | 0x8000 => Some(0),
                0x3C00 => Some(one),
                0xBC00 if number == SNORM => Some((1u32 << (bits - 1)) + 1),
                _ => None,
            }
        }
        // UINT16 and SINT16 exports (7, 8): a copy into a 16-bit channel, an extension into a 32-bit one, a value in range into 8.
        (true, 7, UINT) => (u64::from(comp) <= u64::from(max(bits))).then_some(comp),
        (true, 8, SINT) => {
            let v = i64::from(comp as u16 as i16);
            let (lo, hi) = if bits >= 32 { (i64::from(i32::MIN), i64::from(i32::MAX)) } else { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) };
            (lo..=hi).contains(&v).then_some((v as u32) & max(bits))
        }
        _ => None,
    }
}

/// The normalized value of a 32-bit float export that is an endpoint: 0.0 is 0, 1.0 is the largest code, -1.0 (SNORM) the negative of it.
fn unorm_endpoint(comp: u32, bits: u32, signed: bool) -> Option<u32> {
    let f = f32::from_bits(comp);
    let one = if signed { (1u32 << (bits - 1)) - 1 } else if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
    if comp == 0 || comp == 0x8000_0000 {
        Some(0)
    } else if f == 1.0 {
        Some(one)
    } else if signed && f == -1.0 {
        Some((one.wrapping_neg()) & if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 })
    } else {
        None
    }
}

fn f16_to_f32(h: u16) -> u32 {
    let (sign, exp, frac) = (u32::from(h >> 15), u32::from((h >> 10) & 0x1F), u32::from(h & 0x3FF));
    match exp {
        0 if frac == 0 => sign << 31,
        0 => {
            // A subnormal: normalize.
            let shift = frac.leading_zeros() - 21;
            let frac = (frac << shift) & 0x3FF;
            sign << 31 | (127 - 15 + 1 - shift) << 23 | frac << 13
        }
        0x1F => sign << 31 | 0xFF << 23 | frac << 13,
        _ => sign << 31 | (exp + 127 - 15) << 23 | frac << 13,
    }
}

/// The one dword every dword of a target's bytes holds when each texel is `texel[..len]`: elements of 1, 2 or 4 bytes repeat into a dword, one
/// of 8 or 16 bytes needs all its dwords equal (else `ps_fill_word_not_uniform`: no one word names the bytes).
pub fn uniform_dword(texel: &[u8; 16], len: usize) -> Result<u32, &'static str> {
    let word = |at: usize| u32::from_le_bytes([texel[at], texel[at + 1], texel[at + 2], texel[at + 3]]);
    match len {
        1 => Ok(u32::from(texel[0]) * 0x0101_0101),
        2 => Ok(u32::from(texel[0]) | u32::from(texel[1]) << 8 | u32::from(texel[0]) << 16 | u32::from(texel[1]) << 24),
        4 => Ok(word(0)),
        8 | 16 => {
            let first = word(0);
            (4..len).step_by(4).all(|at| word(at) == first).then_some(first).ok_or(why::NOT_UNIFORM)
        }
        _ => Err(why::NOT_UNIFORM),
    }
}

/// A pixel stage's proof, shared by every draw of the stage (`StageIo::ps_exports`).
pub type Shared = Result<Arc<PsExports>, &'static str>;

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::tables::{VOP1, VOP2, VOP3};

    const ENDPGM: u32 = 0xBF81_0000;

    fn op(t: &[(u16, &str)], n: &str) -> u32 {
        t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32
    }

    /// v_mov_b32 vdst, src (a literal: src 255 and the literal after it).
    fn mov(vdst: u32, src: u32, lit: Option<u32>) -> Vec<u32> {
        let mut w = vec![0x7E00_0000 | (vdst << 17) | (op(VOP1, "v_mov_b32") << 9) | src];
        w.extend(lit);
        w
    }

    /// exp target, VSRC0..3 = v0..v3, with `en` and `compr`.
    fn exp(target: u32, en: u32, compr: bool, v: [u32; 4]) -> Vec<u32> {
        vec![0xF800_0000 | en | (target << 4) | (u32::from(compr) << 10) | (1 << 11), v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24)]
    }

    fn pkrtz(vdst: u32, a: u32, b: u32) -> Vec<u32> {
        // (VOP2: op, vdst, vsrc1 (a VGPR), src0.)
        vec![(op(VOP2, "v_cvt_pkrtz_f16_f32") << 25) | (vdst << 17) | (b << 9) | a]
    }

    fn decode(w: &[u32]) -> Vec<Inst> {
        rdna::decode_program(w).unwrap()
    }

    fn four_literals(vals: [u32; 4], target: u32) -> Vec<u32> {
        let mut w = Vec::new();
        for (k, v) in vals.iter().enumerate() {
            w.extend(mov(k as u32, 255, Some(*v)));
        }
        w.extend(exp(target, 0xF, false, [0, 1, 2, 3]));
        w.push(ENDPGM);
        w
    }

    #[test]
    fn a_straight_line_program_of_literals_proves_every_word() {
        let w = four_literals([1, 2, 3, 4], 0);
        let insts = decode(&w);
        assert!(insts.iter().any(|i| i.enc == Enc::Exp), "the export decodes");
        let p = prove(&insts, 0).unwrap();
        let e = p.slots[0].unwrap();
        assert_eq!((e.compr, e.en), (false, 0xF));
        assert_eq!(e.srcs, [Some(Word::Const(1)), Some(Word::Const(2)), Some(Word::Const(3)), Some(Word::Const(4))]);
        assert!(p.slots[1..].iter().all(Option::is_none));
        assert_eq!(p.words(0, &[]), Some((false, 0xF, [1, 2, 3, 4])));
        assert_eq!(p.words(1, &[]), None, "no export to slot 1");
    }

    #[test]
    fn an_inline_constant_and_a_user_sgpr_are_words() {
        let mut w = Vec::new();
        w.extend(mov(0, 128 + 7, None)); // the integer 7
        w.extend(mov(1, 242, None)); // 1.0
        w.extend(mov(2, 0, None)); // s0
        w.extend(mov(3, 193, None)); // -1
        w.extend(exp(3, 0xF, false, [0, 1, 2, 3]));
        w.push(ENDPGM);
        let p = prove(&decode(&w), 1).unwrap();
        let e = p.slots[3].unwrap();
        assert_eq!(e.srcs, [Some(Word::Const(7)), Some(Word::Const(1.0f32.to_bits())), Some(Word::User(0)), Some(Word::Const(-1i32 as u32))]);
        assert_eq!(p.words(3, &[0xAABB_CCDD]), Some((false, 0xF, [7, 0x3F80_0000, 0xAABB_CCDD, 0xFFFF_FFFF])));
        assert_eq!(p.words(3, &[]), None, "the draw's user data does not hold s0");
        // The same program with no user SGPR declared: s0 is not a known value.
        assert_eq!(prove(&decode(&w), 0), Err(why::NOT_CONSTANT));
    }

    #[test]
    fn a_branch_a_second_stream_or_a_missing_end_is_refused() {
        let mut w = four_literals([1, 2, 3, 4], 0);
        w.insert(0, 0xBF82_0001); // s_branch +1
        assert_eq!(prove(&decode(&w), 0), Err(why::BRANCH));
        let mut w = four_literals([1, 2, 3, 4], 0);
        w.pop();
        assert_eq!(prove(&decode(&w), 0), Err(why::BRANCH), "no s_endpgm");
    }

    #[test]
    fn an_instruction_without_a_rule_a_depth_export_and_no_export_are_refused() {
        // v_add_f32 v0, v0, v0 has no rule.
        let add = (op(VOP2, "v_add_f32") << 25) | (0 << 17) | (0 << 9) | 256;
        let mut w = vec![add];
        w.extend(four_literals([1, 2, 3, 4], 0));
        assert_eq!(prove(&decode(&w), 0), Err(why::UNLISTED));
        // An export to MRTZ (8) with channels enabled is a depth export.
        let mut w = Vec::new();
        w.extend(mov(0, 255, Some(0x3F80_0000)));
        w.extend(exp(8, 0x1, false, [0, 0, 0, 0]));
        w.push(ENDPGM);
        assert_eq!(prove(&decode(&w), 0), Err(why::DEPTH_EXPORT));
        // No export.
        assert_eq!(prove(&decode(&[ENDPGM]), 0), Err(why::NO_EXPORT));
        // An export whose source is not a known value (a VGPR no instruction wrote).
        let mut w = exp(0, 0x1, false, [5, 0, 0, 0]);
        w.push(ENDPGM);
        assert_eq!(prove(&decode(&w), 0), Err(why::NOT_CONSTANT));
    }

    #[test]
    fn a_packed_export_of_two_exact_halves_is_a_word_and_an_inexact_half_is_not() {
        // FP16 pair (1.0, 0.5): exact; (0.1, 1.0): 0.1 is not an f16 value.
        for (a, b, want) in [(1.0f32, 0.5f32, Some(0x3800_3C00u32)), (0.1, 1.0, None)] {
            let mut w = Vec::new();
            w.extend(mov(0, 255, Some(a.to_bits())));
            w.extend(mov(1, 255, Some(b.to_bits())));
            w.extend(pkrtz(2, 256, 1));
            w.extend(exp(0, 0x3, true, [2, 0, 0, 0]));
            w.push(ENDPGM);
            match want {
                Some(word) => assert_eq!(prove(&decode(&w), 0).unwrap().words(0, &[]), Some((true, 0x3, [word, 0, 0, 0]))),
                None => assert_eq!(prove(&decode(&w), 0), Err(why::NOT_CONSTANT)),
            }
        }
        assert_eq!(pack16("v_cvt_pk_u16_u32", 0x1_0000, 0), None);
        assert_eq!(pack16("v_cvt_pk_u16_u32", 7, 9), Some(7 | 9 << 16));
        assert_eq!(pack16("v_cvt_pk_i16_i32", (-3i32) as u32, 4), Some(0xFFFD | 4 << 16));
        assert_eq!(pack16("v_cvt_pk_i16_i32", 0x8000, 0), None);
        let _ = VOP3;
    }

    #[test]
    fn f16_exactness_follows_the_format() {
        for (v, h) in [(0.0f32, 0x0000u16), (-0.0, 0x8000), (1.0, 0x3C00), (0.5, 0x3800), (-2.0, 0xC000), (65504.0, 0x7BFF), (6.103_515_6e-5, 0x0400), (5.960_464_5e-8, 0x0001)] {
            assert_eq!(f16_exact(v.to_bits()), Some(h), "{v}");
            assert_eq!(f16_to_f32(h), v.to_bits(), "{v} back");
        }
        for v in [0.1f32, 65520.0, 1.0e-9, f32::NAN, f32::INFINITY, 1.000_000_1] {
            assert_eq!(f16_exact(v.to_bits()), None, "{v}");
        }
    }

    fn cb(ex_format: u32, format: u32, number: u32) -> CbSlot {
        CbSlot { ex_format, format, number, comp_swap: 0 }
    }

    #[test]
    fn every_export_format_is_the_form_of_its_exports() {
        // 32-bit exports are 1, 2 and 9; packed ones 4, 7 and 8; every other code (0 ZERO, 3 32_AR, 5, 6 and 10..15) gives no constant.
        for ex in 0..16u32 {
            for compr in [false, true] {
                let r = texel(compr, 0xF, [1, 2, 3, 4], cb(ex, 10, 4));
                let form = matches!((ex, compr), (1 | 2 | 9, false) | (4 | 7 | 8, true));
                assert_eq!(r.is_err() && r == Err(why::EXPORT_FORMAT), !form, "ex {ex} compr {compr}");
            }
        }
    }

    #[test]
    fn a_32_bit_export_into_each_stored_form_is_a_bit_copy_or_refused() {
        // RGBA8 UINT (format 10): values inside 8 bits copy, a wider one is refused.
        assert_eq!(texel(false, 0xF, [1, 2, 3, 4], cb(9, 10, 4)).map(|(t, n)| (t[..n].to_vec(), n)), Ok((vec![1, 2, 3, 4], 4)));
        assert_eq!(texel(false, 0xF, [1, 2, 3, 256], cb(9, 10, 4)), Err(why::FORMAT_INEXACT));
        // RGBA8 SINT: -1 copies as 0xFF, 128 is out of range.
        assert_eq!(texel(false, 0xF, [(-1i32) as u32, 0, 0, 127], cb(9, 10, 5)).map(|(t, n)| t[..n].to_vec()), Ok(vec![0xFF, 0, 0, 127]));
        assert_eq!(texel(false, 0xF, [128, 0, 0, 0], cb(9, 10, 5)), Err(why::FORMAT_INEXACT));
        // RGBA8 UNORM: 0.0 and 1.0 are the endpoints, 0.5 is not exact.
        assert_eq!(texel(false, 0xF, [0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()], cb(9, 10, 0)).map(|(t, n)| t[..n].to_vec()), Ok(vec![0, 255, 0, 255]));
        assert_eq!(texel(false, 0xF, [0.5f32.to_bits(), 0, 0, 0], cb(9, 10, 0)), Err(why::FORMAT_INEXACT));
        // SNORM: -1.0 is -127 (0x81), 1.0 is 127.
        assert_eq!(texel(false, 0xF, [(-1.0f32).to_bits(), 1.0f32.to_bits(), 0, 0], cb(9, 10, 1)).map(|(t, n)| t[..n].to_vec()), Ok(vec![0x81, 0x7F, 0, 0]));
        // R32 FLOAT: the bits copy (even a NaN pattern); R16 FLOAT needs an f16-exact value.
        assert_eq!(texel(false, 0x1, [0x7FC0_1234, 0, 0, 0], cb(1, 4, FLOAT)).map(|(t, n)| (u32::from_le_bytes(t[..4].try_into().unwrap()), n)), Ok((0x7FC0_1234, 4)));
        assert_eq!(texel(false, 0x1, [1.0f32.to_bits(), 0, 0, 0], cb(1, 2, FLOAT)).map(|(t, n)| (t[..n].to_vec(), n)), Ok((vec![0x00, 0x3C], 2)));
        assert_eq!(texel(false, 0x1, [0.1f32.to_bits(), 0, 0, 0], cb(1, 2, FLOAT)), Err(why::FORMAT_INEXACT));
        // A channel the export does not enable is not a constant.
        assert_eq!(texel(false, 0x7, [1, 2, 3, 4], cb(9, 10, 4)), Err(why::FORMAT_INEXACT));
        // A swap other than the standard one, an unlisted format and a sub-byte format are refused.
        assert_eq!(texel(false, 0xF, [1, 2, 3, 4], CbSlot { comp_swap: 1, ..cb(9, 10, 4) }), Err(why::FORMAT_INEXACT));
        assert_eq!(texel(false, 0xF, [1, 2, 3, 4], cb(9, 6, 4)), Err(why::FORMAT_INEXACT));
        assert_eq!(texel(false, 0xF, [1, 2, 3, 4], cb(9, 16, 0)), Err(why::FORMAT_INEXACT));
    }

    #[test]
    fn a_packed_export_into_each_stored_form() {
        // FP16 export (4) into RG16 FLOAT: a copy of the halves; into R32 FLOAT: converted (1.0 is 0x3F800000); into UNORM8: only 0 and 1.0.
        let pair = 0x3800_3C00u32;
        assert_eq!(texel(true, 0x3, [pair, 0, 0, 0], cb(4, 5, FLOAT)).map(|(t, n)| (t[..n].to_vec(), n)), Ok((vec![0x00, 0x3C, 0x00, 0x38], 4)));
        assert_eq!(texel(true, 0x3, [0x3C00, 0, 0, 0], cb(4, 4, FLOAT)).map(|(t, n)| (u32::from_le_bytes(t[..n].try_into().unwrap()), n)), Ok((0x3F80_0000, 4)));
        assert_eq!(texel(true, 0x3, [0x3C00_0000, 0, 0, 0], cb(4, 3, 0)).map(|(t, n)| (t[..n].to_vec(), n)), Ok((vec![0, 255], 2)));
        assert_eq!(texel(true, 0x3, [0x3800_0000, 0, 0, 0], cb(4, 3, 0)), Err(why::FORMAT_INEXACT));
        // UINT16 export (7) into RG16 UINT is a copy; SINT16 (8) into RG16 SINT too; a mixed number type is refused.
        assert_eq!(texel(true, 0x3, [0x0002_0001, 0, 0, 0], cb(7, 5, UINT)).map(|(t, n)| (t[..n].to_vec(), n)), Ok((vec![1, 0, 2, 0], 4)));
        assert_eq!(texel(true, 0x3, [0xFFFF_0001, 0, 0, 0], cb(8, 5, SINT)).map(|(t, n)| (t[..n].to_vec(), n)), Ok((vec![1, 0, 0xFF, 0xFF], 4)));
        assert_eq!(texel(true, 0x3, [0x0002_0001, 0, 0, 0], cb(7, 5, SINT)), Err(why::FORMAT_INEXACT));
    }

    #[test]
    fn the_uniform_dword_of_each_element_size() {
        let mut t = [0u8; 16];
        t[0] = 0xAB;
        assert_eq!(uniform_dword(&t, 1), Ok(0xABAB_ABAB));
        t[1] = 0xCD;
        assert_eq!(uniform_dword(&t, 2), Ok(0xCDAB_CDAB));
        t[2] = 0x12;
        t[3] = 0x34;
        assert_eq!(uniform_dword(&t, 4), Ok(0x3412_CDAB));
        // 8 and 16 bytes: only when every dword is equal.
        assert_eq!(uniform_dword(&t, 8), Err(why::NOT_UNIFORM));
        let same: [u8; 16] = std::array::from_fn(|i| [0x78, 0x56, 0x34, 0x12][i % 4]);
        assert_eq!((uniform_dword(&same, 8), uniform_dword(&same, 16)), (Ok(0x1234_5678), Ok(0x1234_5678)));
        assert_eq!(uniform_dword(&same, 3), Err(why::NOT_UNIFORM));
    }

    #[test]
    fn the_stored_channel_counts_are_the_whole_byte_formats() {
        for (f, n) in [(1u32, 1usize), (2, 1), (3, 2), (4, 1), (5, 2), (10, 4), (11, 2), (12, 4), (14, 4)] {
            assert_eq!(stored_channels(f), Some(n), "format {f}");
        }
        for f in [0u32, 6, 7, 8, 9, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24] {
            assert_eq!(stored_channels(f), None, "format {f}");
        }
    }
}
