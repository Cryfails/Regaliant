//! The CB's number conversion and packing, for a colour target whose bytes no Vulkan format has (covcb2t2r2b).
//!
//! The PS5's CB turns the pixel stage's exported components into the bits of the target's element (CB_COLORn_INFO FORMAT, NUMBER_TYPE,
//! COMP_SWAP, ENDIAN). Where a Vulkan format has those bits the engine uses it (`format_table::color_plan`). Where none does, the engine
//! stores the same bits in the unsigned integer format of the element's size and the pixel stage's second form (`forms`) writes the
//! element's bytes itself: this module is that conversion. The image then holds exactly the bytes the console's CB writes to memory, so
//! guest sync, the tile kernel and a texture read of the target see the console's bytes with no conversion of their own.
//!
//! What the sources give (all read, none a primary description of the CB's arithmetic, so the rules below are the best evidence, G391):
//! * the field order and widths: the format names list the fields from the most significant (Mesa `ColorFormat` COLOR_2_10_10_10 is the
//!   2 bit field on top), the first field here is the least significant, and COMP_SWAP routes components to those fields by Mesa
//!   `ac_translate_colorswap` (`mrt_order`: field `j` stores component `order[j]`);
//! * the rounding: PAL `gfx9ColorTargetView.cpp` and Mesa `ac_descriptors.c` (`ac_init_cb_surface`, `round_mode`) set ROUND_MODE to
//!   ROUND_BY_HALF for UNORM, SNORM and SRGB and to ROUND_TRUNCATE for every other number type (the scaled, integer and float ones), so
//!   a float to scaled or float conversion truncates toward zero and a float to normalized one rounds to nearest;
//! * the normalized conversions are the Vulkan ones (Vulkan, Fundamentals, "Conversion from Floating-Point to Normalized Fixed-Point":
//!   clamp to the range, scale by 2^b-1 (unsigned) or 2^(b-1)-1 (signed), round to nearest);
//! * a scaled value is the float's integer value (the number type's name: USCALED and SSCALED read back as the integer converted to a float),
//!   clamped to the field's range; an integer value is clamped to the field's range (Vulkan, fragment output to a narrower integer format);
//! * a float field of 11 or 10 bits is the half float's exponent and top mantissa bits with no sign (Vulkan, Fundamentals, "Unsigned 11-Bit
//!   Floating-Point Numbers", "Unsigned 10-Bit Floating-Point Numbers": 5 bit exponent, 6 or 5 bit mantissa), a negative value is 0;
//! * NaN: a normalized or scaled field takes 0 (as `v_cvt_pknorm`, `alu.rs`), a float field keeps the NaN.
//!
//! Cost: nothing at all on a draw; at translation, once per form, about ten SPIR-V instructions for each field of the element.

use super::{e, mrt_order, EmissionHook, R, T};
use rspirv::spirv::{GlslStd450Op as GLOp, Word};

/// The bit the pack code starts at in `MrtSpec::swz`.
pub const CODE_SHIFT: u32 = 16;

/// The number type of the target's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Num {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// One component's field of the element: the exported component it stores (0 R .. 3 A), its number type (the plan's, except the stencil
/// field of X24_8_32_FLOAT, an unsigned integer), the 32 bit word of the element it lies in, its shift in that word and its width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    pub comp: u8,
    pub num: Num,
    pub word: u8,
    pub shift: u8,
    pub width: u8,
}

/// The CB's element for one (FORMAT, NUMBER_TYPE, COMP_SWAP, ENDIAN).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The element's size in bytes: 1, 2, 4, 8 or 16.
    pub bytes: u8,
    pub num: Num,
    pub count: u8,
    pub fields: [Field; 4],
    /// The ENDIAN unit in bytes (0 none, 2 8IN16, 4 8IN32, 8 8IN64): each unit's bytes are reversed.
    pub unit: u8,
}

impl Plan {
    /// The 32 bit words (output channels) of the element: 1 for 1, 2 and 4 bytes, 2 for 8 and 4 for 16.
    pub fn words(&self) -> u8 {
        self.bytes.div_ceil(4)
    }

    /// The exported components (bit 0 R .. bit 3 A) stored in word `w`.
    pub fn word_comps(&self, w: u8) -> u8 {
        self.fields[..usize::from(self.count)].iter().filter(|f| f.word == w).fold(0, |m, f| m | 1 << f.comp)
    }

    /// The exported components the element stores.
    pub fn stored(&self) -> u8 {
        (0..self.words()).fold(0, |m, w| m | self.word_comps(w))
    }
}

/// The widths of a CB colour format's fields, least significant first (Mesa `ColorFormat` names list them from the most significant).
fn widths(layout: u32) -> Option<&'static [u8]> {
    Some(match layout {
        1 => &[8],
        2 => &[16],
        3 => &[8, 8],
        4 => &[32],
        5 => &[16, 16],
        6 => &[11, 11, 10],
        7 => &[10, 11, 11],
        8 => &[2, 10, 10, 10],
        9 => &[10, 10, 10, 2],
        10 => &[8, 8, 8, 8],
        11 => &[32, 32],
        12 => &[16, 16, 16, 16],
        14 => &[32, 32, 32, 32],
        16 => &[5, 6, 5],
        17 => &[5, 5, 5, 1],
        18 => &[1, 5, 5, 5],
        19 => &[4, 4, 4, 4],
        // The depth-like formats (Mesa ColorFormat names list from the most significant): 8_24 holds the 8 bit field on top of the 24 bit one,
        // 24_8 the 24 bit field on top of the 8 bit one, X24_8_32_FLOAT 24 unused bits and the 8 bit field on top of a 32 bit float (8 bytes).
        20 => &[24, 8],
        21 => &[8, 24],
        22 => &[32, 8],
        _ => return None,
    })
}

/// The number type of a NUMBER_TYPE value (gfx103.json SurfaceNumber), None for SRGB (6), which Vulkan encodes and no field packs here.
fn num_of(ntype: u32) -> Option<Num> {
    Some(match ntype {
        0 => Num::Unorm,
        1 => Num::Snorm,
        2 => Num::Uscaled,
        3 => Num::Sscaled,
        4 => Num::Uint,
        5 => Num::Sint,
        7 => Num::Float,
        _ => return None,
    })
}

/// `MrtSpec::swz` of a pack: the 12 bit code (FORMAT 0 to 4, NUMBER_TYPE 5 to 7, COMP_SWAP 8 to 9, ENDIAN 10 to 11) at [`CODE_SHIFT`].
pub fn code_of(layout: u32, ntype: u32, swap: u32, endian: u32) -> u32 {
    (layout | ntype << 5 | swap << 8 | endian << 10) << CODE_SHIFT
}

/// The plan a `MrtSpec::swz` names, None where it names none or an unadmitted one.
pub fn plan_of(swz: u32) -> Option<Plan> {
    let c = swz >> CODE_SHIFT;
    if c == 0 {
        return None;
    }
    plan(c & 31, c >> 5 & 7, c >> 8 & 3, c >> 10 & 3).ok()
}

/// The element the CB makes of (FORMAT, NUMBER_TYPE, COMP_SWAP, ENDIAN), or why no rule of the sources defines one.
pub fn plan(layout: u32, ntype: u32, swap: u32, endian: u32) -> Result<Plan, &'static str> {
    let w = widths(layout).ok_or("color format has no field layout in the sources")?;
    let num = num_of(ntype).ok_or("number type is sRGB or past its field: no field packs it")?;
    // The depth-like formats: 8_24 and 24_8 take the normalized and the unsigned type, X24_8_32_FLOAT the float type (its name), as nothing in
    // the sources gives them another (G391: the best evidence is the format's name, and `ac_init_cb_surface` rounding them to nearest, truncating X24_8_32_FLOAT).
    let depth_like = matches!(layout, 20..=22);
    if depth_like && (if layout == 22 { num != Num::Float } else { !matches!(num, Num::Unorm | Num::Uint) }) {
        return Err("depth-like color format: no number type the sources give it");
    }
    let count = w.len() as u8;
    let bits: u32 = w.iter().map(|&x| u32::from(x)).sum();
    let bytes = (bits.div_ceil(8) as u8).next_power_of_two();
    // Which number types a field width has a conversion for.
    let fits = |f: u8| match num {
        Num::Unorm | Num::Uscaled | Num::Uint => f <= 16 || (depth_like && f <= 24) || (num == Num::Uint && f <= 32),
        Num::Snorm | Num::Sscaled => (2..=16).contains(&f),
        Num::Sint => (2..=32).contains(&f),
        Num::Float => matches!(f, 10 | 11 | 16 | 32),
    };
    // X24_8_32_FLOAT: the 32 bit field is the float, its 8 bit field an unsigned integer.
    let fits = |f: u8| if layout == 22 { f == 32 || f == 8 } else { fits(f) };
    if !w.iter().all(|&f| fits(f)) {
        return Err("number type has no conversion for a field of this width");
    }
    // The 11 and 10 bit fields are float fields only.
    if matches!(layout, 6 | 7) && num != Num::Float {
        return Err("10 and 11 bit fields are float fields only");
    }
    let order = mrt_order(count, swap as u8).ok_or("component swap order is not defined for this channel count")?;
    let unit = match endian {
        0 => 0,
        1 => 2,
        2 => 4,
        3 => 8,
        _ => return Err("endian is wider than its field"),
    };
    if unit > bytes {
        return Err("endian unit spans more than one element");
    }
    let mut fields = [Field { comp: 0, num, word: 0, shift: 0, width: 0 }; 4];
    let mut at = 0u32;
    for (j, &width) in w.iter().enumerate() {
        let num = if layout == 22 && j == 1 { Num::Uint } else { num };
        fields[j] = Field { comp: order[j], num, word: (at / 32) as u8, shift: (at % 32) as u8, width };
        at += u32::from(width);
    }
    Ok(Plan { bytes, num, count, fields, unit })
}

/// The values a field's conversion works on: float words (the exported components) and unsigned words (the element's bits). An
/// implementation is the SPIR-V emission (`mem::export`) or the exact reference the tests run (`Cpu`).
pub trait Ops {
    type V: Copy;
    fn cf(&mut self, x: f32) -> Self::V;
    fn cu(&mut self, x: u32) -> Self::V;
    /// 0 for a NaN, else `x`.
    fn nan_to_zero(&mut self, x: Self::V) -> R<Self::V>;
    /// 0 for a value below 0 (a NaN stays).
    fn neg_to_zero(&mut self, x: Self::V) -> R<Self::V>;
    fn fclamp(&mut self, x: Self::V, lo: f32, hi: f32) -> R<Self::V>;
    fn fmul(&mut self, x: Self::V, k: f32) -> R<Self::V>;
    /// Round to nearest (a half away from zero).
    fn round(&mut self, x: Self::V) -> R<Self::V>;
    /// The unsigned integer part of a value in range (truncation toward zero).
    fn to_u(&mut self, x: Self::V) -> R<Self::V>;
    /// The two's complement bits of the signed integer part of a value in range.
    fn to_s(&mut self, x: Self::V) -> R<Self::V>;
    /// The bits of a float word, or an unsigned word as it is.
    fn bits(&mut self, x: Self::V) -> R<Self::V>;
    /// The half float of `x` rounded toward zero, in the low 16 bits.
    fn half(&mut self, x: Self::V) -> R<Self::V>;
    fn and(&mut self, a: Self::V, k: u32) -> R<Self::V>;
    fn or(&mut self, a: Self::V, b: Self::V) -> R<Self::V>;
    fn shl(&mut self, a: Self::V, n: u32) -> R<Self::V>;
    fn shr(&mut self, a: Self::V, n: u32) -> R<Self::V>;
    fn umin(&mut self, a: Self::V, k: u32) -> R<Self::V>;
    /// The two's complement bits of the signed value `a` clamped to `lo..=hi`.
    fn sclamp(&mut self, a: Self::V, lo: i32, hi: i32) -> R<Self::V>;
}

fn mask(width: u8) -> u32 {
    if width >= 32 { u32::MAX } else { (1u32 << width) - 1 }
}

/// One component's field value (in the low `width` bits) from the exported component `x`: a float word for the normalized, scaled and
/// float types, the integer's bits for the integer types.
fn field<O: Ops>(o: &mut O, x: O::V, num: Num, width: u8) -> R<O::V> {
    let max = mask(width);
    match num {
        Num::Unorm => {
            let x = o.nan_to_zero(x)?;
            let x = o.fclamp(x, 0.0, 1.0)?;
            let t = o.fmul(x, max as f32)?;
            let r = o.round(t)?;
            o.to_u(r)
        }
        Num::Snorm => {
            let hi = (max >> 1) as f32;
            let x = o.nan_to_zero(x)?;
            let x = o.fclamp(x, -1.0, 1.0)?;
            let t = o.fmul(x, hi)?;
            let r = o.round(t)?;
            let s = o.to_s(r)?;
            o.and(s, max)
        }
        Num::Uscaled => {
            let x = o.nan_to_zero(x)?;
            let x = o.fclamp(x, 0.0, max as f32)?;
            o.to_u(x)
        }
        Num::Sscaled => {
            let x = o.nan_to_zero(x)?;
            let x = o.fclamp(x, -((max >> 1) as f32) - 1.0, (max >> 1) as f32)?;
            let s = o.to_s(x)?;
            o.and(s, max)
        }
        Num::Uint => {
            let b = o.bits(x)?;
            if width >= 32 { Ok(b) } else { o.umin(b, max) }
        }
        Num::Sint => {
            let b = o.bits(x)?;
            if width >= 32 {
                Ok(b)
            } else {
                let c = o.sclamp(b, -((max >> 1) as i32) - 1, (max >> 1) as i32)?;
                o.and(c, max)
            }
        }
        Num::Float => match width {
            32 => o.bits(x),
            16 => o.half(x),
            // 11 and 10 bit unsigned floats: the half's exponent and top mantissa bits, a negative value 0.
            _ => {
                let x = o.neg_to_zero(x)?;
                let h = o.half(x)?;
                let h = o.and(h, 0x7FFF)?;
                o.shr(h, if width == 11 { 4 } else { 5 })
            }
        },
    }
}

/// The reversal of the bytes of each 16 bit unit of `w` (the low halves of a 16 bit element have the high half zero).
fn bswap16<O: Ops>(o: &mut O, w: O::V) -> R<O::V> {
    let a = o.and(w, 0x00FF_00FF)?;
    let a = o.shl(a, 8)?;
    let b = o.shr(w, 8)?;
    let b = o.and(b, 0x00FF_00FF)?;
    o.or(a, b)
}

/// The reversal of the four bytes of `w`.
fn bswap32<O: Ops>(o: &mut O, w: O::V) -> R<O::V> {
    let a = o.shl(w, 24)?;
    let m = o.and(w, 0xFF00)?;
    let m = o.shl(m, 8)?;
    let n = o.shr(w, 8)?;
    let n = o.and(n, 0xFF00)?;
    let d = o.shr(w, 24)?;
    let r = o.or(a, m)?;
    let r = o.or(r, n)?;
    o.or(r, d)
}

/// The element's words (output channels 0 to `plan.words()`, the rest 0) for the exported components `comps` (R G B A): each field's
/// conversion placed at its offset, then the ENDIAN reversal of each unit.
pub fn pack<O: Ops>(o: &mut O, plan: &Plan, comps: [O::V; 4]) -> R<[O::V; 4]> {
    let zero = o.cu(0);
    let mut words = [zero; 4];
    let mut started = [false; 4];
    for f in &plan.fields[..usize::from(plan.count)] {
        let v = field(o, comps[usize::from(f.comp)], f.num, f.width)?;
        let v = if f.shift == 0 { v } else { o.shl(v, u32::from(f.shift))? };
        let w = usize::from(f.word);
        words[w] = if started[w] { o.or(words[w], v)? } else { v };
        started[w] = true;
    }
    let n = usize::from(plan.words());
    match plan.unit {
        0 => {}
        2 => {
            for w in words.iter_mut().take(n) {
                *w = bswap16(o, *w)?;
            }
        }
        4 => {
            for w in words.iter_mut().take(n) {
                *w = bswap32(o, *w)?;
            }
        }
        _ => {
            // 8IN64: the two words of each 8 bytes exchange places, each reversed.
            for p in (0..n).step_by(2) {
                let (a, b) = (bswap32(o, words[p])?, bswap32(o, words[p + 1])?);
                words[p] = b;
                words[p + 1] = a;
            }
        }
    }
    Ok(words)
}

/// The SPIR-V emission of [`Ops`] inside the pixel stage's translation (`mem::export`).
pub(crate) struct Emit<'a, 'b, H: EmissionHook>(pub &'a mut T<'b, H>);

impl<H: EmissionHook> Ops for Emit<'_, '_, H> {
    type V = Word;
    fn cf(&mut self, x: f32) -> Word {
        self.0.f(x)
    }
    fn cu(&mut self, x: u32) -> Word {
        self.0.u(x)
    }
    fn nan_to_zero(&mut self, x: Word) -> R<Word> {
        let tr = &mut *self.0;
        let nan = super::alu::nan_bits(tr, x)?;
        let z = tr.f(0.0);
        e(tr.b.select(tr.t.f32, None, nan, z, x))
    }
    fn neg_to_zero(&mut self, x: Word) -> R<Word> {
        let tr = &mut *self.0;
        let z = tr.f(0.0);
        let neg = e(tr.b.f_ord_less_than(tr.t.bool_, None, x, z))?;
        e(tr.b.select(tr.t.f32, None, neg, z, x))
    }
    fn fclamp(&mut self, x: Word, lo: f32, hi: f32) -> R<Word> {
        let tr = &mut *self.0;
        let (lo, hi) = (tr.f(lo), tr.f(hi));
        tr.glsl3(tr.t.f32, GLOp::FClamp, x, lo, hi)
    }
    fn fmul(&mut self, x: Word, k: f32) -> R<Word> {
        let tr = &mut *self.0;
        let k = tr.f(k);
        e(tr.b.f_mul(tr.t.f32, None, x, k))
    }
    fn round(&mut self, x: Word) -> R<Word> {
        self.0.glsl1(self.0.t.f32, GLOp::Round, x)
    }
    fn to_u(&mut self, x: Word) -> R<Word> {
        e(self.0.b.convert_f_to_u(self.0.t.u32, None, x))
    }
    fn to_s(&mut self, x: Word) -> R<Word> {
        let s = e(self.0.b.convert_f_to_s(self.0.t.i32, None, x))?;
        self.0.to_u(s)
    }
    fn bits(&mut self, x: Word) -> R<Word> {
        self.0.to_u(x)
    }
    fn half(&mut self, x: Word) -> R<Word> {
        // The half rounds toward zero (ROUND_TRUNCATE, PAL and Mesa): GLSL's rounds to nearest, so a half that moved away from `x` steps back.
        let h = super::alu::f_to_half(self.0, x)?;
        let z = self.0.f(0.0);
        super::alu::pkrtz_toward_zero(self.0, x, z, h)
    }
    fn and(&mut self, a: Word, k: u32) -> R<Word> {
        let k = self.0.u(k);
        e(self.0.b.bitwise_and(self.0.t.u32, None, a, k))
    }
    fn or(&mut self, a: Word, b: Word) -> R<Word> {
        e(self.0.b.bitwise_or(self.0.t.u32, None, a, b))
    }
    fn shl(&mut self, a: Word, n: u32) -> R<Word> {
        let n = self.0.u(n);
        e(self.0.b.shift_left_logical(self.0.t.u32, None, a, n))
    }
    fn shr(&mut self, a: Word, n: u32) -> R<Word> {
        let n = self.0.u(n);
        e(self.0.b.shift_right_logical(self.0.t.u32, None, a, n))
    }
    fn umin(&mut self, a: Word, k: u32) -> R<Word> {
        let k = self.0.u(k);
        self.0.glsl2(self.0.t.u32, GLOp::UMin, a, k)
    }
    fn sclamp(&mut self, a: Word, lo: i32, hi: i32) -> R<Word> {
        let tr = &mut *self.0;
        let ai = tr.to_i(a)?;
        let (lo, hi) = (tr.i(lo), tr.i(hi));
        let c = tr.glsl3(tr.t.i32, GLOp::SClamp, ai, lo, hi)?;
        tr.to_u(c)
    }
}

/// The exact reference (Rust) the conversion is tested against: the same `pack` on `u32` words, floats as their bits.
#[cfg(test)]
pub(crate) struct Cpu;

#[cfg(test)]
pub(crate) fn half_rtz(x: f32) -> u32 {
    let b = x.to_bits();
    let sign = (b >> 16) & 0x8000;
    let e = ((b >> 23) & 0xFF) as i32;
    let m = b & 0x7F_FFFF;
    if e == 0xFF {
        return sign | if m == 0 { 0x7C00 } else { 0x7E00 };
    }
    let e = e - 127 + 15;
    if e >= 31 {
        return sign | 0x7BFF;
    }
    if e <= 0 {
        // A subnormal half (or zero): the value is m(24 bit with the hidden one) >> (14 - e) toward zero.
        if e < -10 {
            return sign;
        }
        let full = m | 0x80_0000;
        return sign | (full >> (14 - e)) as u32;
    }
    sign | ((e as u32) << 10) | (m >> 13)
}

#[cfg(test)]
impl Ops for Cpu {
    type V = u32;
    fn cf(&mut self, x: f32) -> u32 {
        x.to_bits()
    }
    fn cu(&mut self, x: u32) -> u32 {
        x
    }
    fn nan_to_zero(&mut self, x: u32) -> R<u32> {
        Ok(if f32::from_bits(x).is_nan() { 0 } else { x })
    }
    fn neg_to_zero(&mut self, x: u32) -> R<u32> {
        Ok(if f32::from_bits(x) < 0.0 { 0 } else { x })
    }
    fn fclamp(&mut self, x: u32, lo: f32, hi: f32) -> R<u32> {
        Ok(f32::from_bits(x).clamp(lo, hi).to_bits())
    }
    fn fmul(&mut self, x: u32, k: f32) -> R<u32> {
        Ok((f32::from_bits(x) * k).to_bits())
    }
    fn round(&mut self, x: u32) -> R<u32> {
        Ok(f32::from_bits(x).round().to_bits())
    }
    fn to_u(&mut self, x: u32) -> R<u32> {
        Ok(f32::from_bits(x) as u32)
    }
    fn to_s(&mut self, x: u32) -> R<u32> {
        Ok(f32::from_bits(x) as i32 as u32)
    }
    fn bits(&mut self, x: u32) -> R<u32> {
        Ok(x)
    }
    fn half(&mut self, x: u32) -> R<u32> {
        Ok(half_rtz(f32::from_bits(x)))
    }
    fn and(&mut self, a: u32, k: u32) -> R<u32> {
        Ok(a & k)
    }
    fn or(&mut self, a: u32, b: u32) -> R<u32> {
        Ok(a | b)
    }
    fn shl(&mut self, a: u32, n: u32) -> R<u32> {
        Ok(a << n)
    }
    fn shr(&mut self, a: u32, n: u32) -> R<u32> {
        Ok(a >> n)
    }
    fn umin(&mut self, a: u32, k: u32) -> R<u32> {
        Ok(a.min(k))
    }
    fn sclamp(&mut self, a: u32, lo: i32, hi: i32) -> R<u32> {
        Ok((a as i32).clamp(lo, hi) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(x: f32) -> u32 {
        x.to_bits()
    }

    /// The element the plan stores for the exported components `c` (float values or integer bits), as the four words `pack` gives.
    fn run(layout: u32, ntype: u32, swap: u32, endian: u32, c: [u32; 4]) -> [u32; 4] {
        let p = plan(layout, ntype, swap, endian).unwrap();
        pack(&mut Cpu, &p, c).unwrap()
    }

    /// The element's bytes (little-endian words) of a pack result.
    fn bytes(w: [u32; 4], n: usize) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).take(n).collect()
    }

    /// covcb2t2r2b step 1: every (FORMAT, NUMBER_TYPE, COMP_SWAP, ENDIAN) the CB has is either a plan whose fields tile the element and store
    /// the components its swap order names, or a named refusal; sRGB and the layouts no source gives fields for are refused.
    #[test]
    fn every_triple_is_a_tiling_plan_or_a_named_refusal() {
        let mut admitted = 0;
        for layout in 0..32u32 {
            for ntype in 0..8u32 {
                for swap in 0..4u32 {
                    for endian in 0..4u32 {
                        let Ok(p) = plan(layout, ntype, swap, endian) else { continue };
                        admitted += 1;
                        assert!(widths(layout).is_some() && ntype != 6, "{layout} {ntype}");
                        let order = mrt_order(p.count, swap as u8).unwrap();
                        let mut seen = 0u128;
                        for (j, fl) in p.fields[..usize::from(p.count)].iter().enumerate() {
                            assert_eq!(fl.comp, order[j], "{layout} {ntype} {swap}: field {j} stores the component the order names");
                            let at = u32::from(fl.word) * 32 + u32::from(fl.shift);
                            let m = ((1u128 << fl.width) - 1) << at;
                            assert_eq!(seen & m, 0, "fields overlap");
                            seen |= m;
                            assert!(u32::from(fl.shift) + u32::from(fl.width) <= 32, "a field stays in its word");
                        }
                        let bits: u32 = p.fields[..usize::from(p.count)].iter().map(|x| u32::from(x.width)).sum();
                        assert!(bits <= u32::from(p.bytes) * 8 && p.bytes.is_power_of_two() && p.words() as u32 * 4 >= u32::from(p.bytes).min(4));
                        assert_eq!(p.stored(), order[..usize::from(p.count)].iter().fold(0u8, |m, &c| m | 1 << c));
                        assert!(p.unit <= p.bytes);
                        // The code a `MrtSpec::swz` carries names the same plan.
                        assert_eq!(plan_of(code_of(layout, ntype, swap, endian)), Some(p));
                    }
                }
            }
        }
        assert!(admitted > 100, "{admitted}");
        // sRGB, the 24 bit layouts and the shared exponent layout, and a width the number type has no conversion for.
        assert!(plan(10, 6, 0, 0).is_err() && plan(24, 7, 0, 0).is_err());
        // The depth-like formats take only the types their names and the texture formats give them (UNORM and UINT; FLOAT for X24_8_32_FLOAT).
        assert!(plan(20, 0, 0, 0).is_ok() && plan(20, 4, 0, 0).is_ok() && plan(21, 0, 0, 0).is_ok() && plan(22, 7, 0, 0).is_ok());
        assert!(plan(20, 1, 0, 0).is_err() && plan(20, 7, 0, 0).is_err() && plan(21, 2, 0, 0).is_err() && plan(22, 0, 0, 0).is_err() && plan(22, 4, 0, 0).is_err());
        assert!(plan(4, 0, 0, 0).is_err(), "no 32 bit normalized conversion");
        assert!(plan(7, 0, 0, 0).is_err() && plan(6, 4, 0, 0).is_err(), "10 and 11 bit fields are float");
        assert!(plan(18, 1, 0, 0).is_err() && plan(18, 5, 0, 0).is_err(), "a one bit field has no signed type");
        // An endian unit larger than the element spans pixels.
        assert!(plan(1, 4, 0, 1).is_err() && plan(2, 4, 0, 2).is_err() && plan(10, 4, 0, 3).is_err());
        // A swap order no source defines for the field count.
        assert!(plan(16, 0, 1, 0).is_err() && plan(16, 0, 3, 0).is_err() && plan(7, 7, 1, 0).is_err() && plan(4, 4, 1, 0).is_err());
    }

    /// covcb2t2r2b step 2: the orders a Vulkan format has are the bits the plan makes (the formats `format_table::swapped_color_pair` maps):
    /// the plan's element is the format's packing, so a form that writes it stores the console's bits.
    #[test]
    fn a_plan_makes_the_bits_of_each_vulkan_packed_format() {
        let (r, g, b, a) = (0x155u32, 0x2AAu32, 0x0F0u32, 3u32);
        let c = [r, g, b, a];
        // A2B10G10R10: A top, then B, G, R at the bottom (COLOR_2_10_10_10 STD); A2R10G10B10 is ALT.
        assert_eq!(run(9, 4, 0, 0, c)[0], a << 30 | b << 20 | g << 10 | r);
        assert_eq!(run(9, 4, 1, 0, c)[0], a << 30 | r << 20 | g << 10 | b);
        // B10G11R11 (COLOR_10_11_11 STD): R 11 bits low, G 11, B 10 on top, all unsigned floats: 1.0 is 0x3C0 and 0x1E0.
        let one = f(1.0);
        assert_eq!(run(6, 7, 0, 0, [one, one, one, 0])[0], 0x1E0 << 22 | 0x3C0 << 11 | 0x3C0);
        // R5G6B5 and B5G6R5.
        let (r5, g6, b5) = (31u32, 63u32, 0u32);
        let w = run(16, 4, 0, 0, [r5, g6, b5, 0])[0];
        assert_eq!(w, b5 << 11 | g6 << 5 | r5);
        assert_eq!(run(16, 4, 2, 0, [r5, g6, b5, 0])[0], r5 << 11 | g6 << 5 | b5);
        // A1B5G5R5 / A1R5G5B5 (1_5_5_5 STD, ALT), R5G5B5A1 / B5G5R5A1 (5_5_5_1 STD_REV, ALT_REV).
        let (r5, g5, b5, a1) = (17u32, 9u32, 30u32, 1u32);
        let c = [r5, g5, b5, a1];
        assert_eq!(run(17, 4, 0, 0, c)[0], a1 << 15 | b5 << 10 | g5 << 5 | r5);
        assert_eq!(run(17, 4, 1, 0, c)[0], a1 << 15 | r5 << 10 | g5 << 5 | b5);
        assert_eq!(run(18, 4, 2, 0, c)[0], r5 << 11 | g5 << 6 | b5 << 1 | a1);
        assert_eq!(run(18, 4, 3, 0, c)[0], b5 << 11 | g5 << 6 | r5 << 1 | a1);
        // The four 4 bit orders: A4B4G4R4, A4R4G4B4, R4G4B4A4, B4G4R4A4.
        let c = [1u32, 2, 3, 4];
        assert_eq!(run(19, 4, 0, 0, c)[0], 4 << 12 | 3 << 8 | 2 << 4 | 1);
        assert_eq!(run(19, 4, 1, 0, c)[0], 4 << 12 | 1 << 8 | 2 << 4 | 3);
        assert_eq!(run(19, 4, 2, 0, c)[0], 1 << 12 | 2 << 8 | 3 << 4 | 4);
        assert_eq!(run(19, 4, 3, 0, c)[0], 3 << 12 | 2 << 8 | 1 << 4 | 4);
        // 8_8_8_8 ALT is B8G8R8A8 (array order: B in byte 0).
        assert_eq!(run(10, 4, 1, 0, [1, 2, 3, 4])[0], 4 << 24 | 1 << 16 | 2 << 8 | 3);
    }

    /// covcb2t2r2b step 3: the reversed packed orders: the same bits of the field layout with the components routed by the order (no
    /// Vulkan format has them): 10_10_10_2 holds the 2 bit field at the bottom (Mesa `COLOR_10_10_10_2`, channels 2,10,10,10 from the least
    /// significant), 11_11_10 holds the 10 bit field at the bottom.
    #[test]
    fn reversed_packed_orders_route_components_to_their_fields() {
        let c = [0x155u32, 0x2AA, 0x0F0, 3];
        // 10_10_10_2 STD_REV (WZYX: A in the 2 bit field at the bottom, then B, G, R): the memory of Mesa's pipe A2B10G10R10.
        assert_eq!(run(8, 4, 2, 0, c)[0], c[0] << 22 | c[1] << 12 | c[2] << 2 | 3);
        // STD (XYZW) puts R into the 2 bit field (clamped to 3) and A into the top 10 bit field.
        assert_eq!(run(8, 4, 0, 0, c)[0], c[3] << 22 | c[2] << 12 | c[1] << 2 | c[0].min(3));
    }

    /// The conversion of each number type: the rule of the module comment, at the edges.
    #[test]
    fn each_number_type_converts_as_the_rules_say() {
        let nan = f32::NAN;
        // UNORM 10 (2_10_10_10): clamp, scale by 1023, nearest; a NaN is 0.
        let w = |x: f32| run(9, 0, 0, 0, [f(x), 0, 0, 0])[0] & 0x3FF;
        assert_eq!([w(1.0), w(0.5), w(-3.0), w(7.0), w(nan), w(0.001)], [1023, 512, 0, 1023, 0, 1]);
        // SNORM 10: -1 is -511 (0x201), 1 is 511, nothing is below -511.
        let w = |x: f32| run(9, 1, 0, 0, [f(x), 0, 0, 0])[0] & 0x3FF;
        assert_eq!([w(1.0), w(-1.0), w(-5.0), w(nan), w(0.0)], [511, 0x201, 0x201, 0, 0]);
        // USCALED 8: the integer part (truncation), clamped to 0..255.
        let w = |x: f32| run(1, 2, 0, 0, [f(x), 0, 0, 0])[0];
        assert_eq!([w(3.9), w(300.7), w(-4.0), w(nan), w(255.0)], [3, 255, 0, 0, 255]);
        // SSCALED 8: -128..127, two's complement.
        let w = |x: f32| run(1, 3, 0, 0, [f(x), 0, 0, 0])[0];
        assert_eq!([w(-200.5), w(127.9), w(-1.9), w(-128.0), w(nan)], [0x80, 127, 0xFF, 0x80, 0]);
        // UINT 2 bit field: clamped to 3. SINT 10: -512..511.
        assert_eq!(run(9, 4, 0, 0, [0, 0, 0, 7])[0] >> 30, 3);
        let w = |x: i32| run(9, 5, 0, 0, [x as u32, 0, 0, 0])[0] & 0x3FF;
        assert_eq!([w(-600), w(600), w(-1), w(5)], [0x200, 511, 0x3FF, 5]);
        // FLOAT 16: the half rounded toward zero; 32: the bits.
        assert_eq!(run(2, 7, 0, 0, [f(1.0), 0, 0, 0])[0], 0x3C00);
        assert_eq!(run(2, 7, 0, 0, [f(1.0 + 3.0 / 2048.0), 0, 0, 0])[0], 0x3C01, "toward zero, not to nearest (0x3C02)");
        assert_eq!(run(2, 7, 0, 0, [f(70000.0), 0, 0, 0])[0], 0x7BFF, "past the half range: the largest finite");
        assert_eq!(run(2, 7, 0, 0, [f(-2.0), 0, 0, 0])[0], 0xC000);
        assert_eq!(run(4, 7, 0, 0, [0x1234_5678, 0, 0, 0])[0], 0x1234_5678);
        // FLOAT 11 and 10 (11_11_10 STD: R in the 10 bit field at the bottom): a negative value and -0 are 0, 1.0 is 0x3C0 / 0x1E0, infinity stays.
        let w = run(7, 7, 0, 0, [f(1.0), f(-1.0), f(f32::INFINITY), 0])[0];
        assert_eq!(w, 0x7C0 << 21 | 0 << 10 | 0x1E0, "{w:#x}");
        assert_eq!(run(7, 7, 0, 0, [f(-0.0), 0, 0, 0])[0] & 0x3FF, 0);
        // A NaN stays a NaN in a float field.
        assert_eq!(run(6, 7, 0, 0, [f(nan), 0, 0, 0])[0] & 0x7FF, 0x7E0);
    }

    /// covcb2t2r2b step 4: ENDIAN reverses the bytes of each unit of the element as the CB stores it, after the components are placed: for
    /// every admitted plan, the endian element is the plain element's bytes reversed per unit.
    #[test]
    fn endian_reverses_each_unit_of_the_element() {
        let c = [0x0102_0304u32, 0x0A0B_0C0D, 0x1112_1314, 0x2122_2324];
        let mut checked = 0;
        for layout in 0..32u32 {
            for ntype in [4u32, 7] {
                for endian in 1..4u32 {
                    let (Ok(p), Ok(base)) = (plan(layout, ntype, 0, endian), plan(layout, ntype, 0, 0)) else { continue };
                    // Floats that are not bit patterns of the right type are fine: both sides convert the same inputs.
                    let (a, b) = (pack(&mut Cpu, &p, c).unwrap(), pack(&mut Cpu, &base, c).unwrap());
                    let n = usize::from(p.bytes);
                    let mut want = bytes(b, n);
                    for unit in want.chunks_mut(usize::from(p.unit)) {
                        unit.reverse();
                    }
                    assert_eq!(bytes(a, n), want, "layout {layout} number {ntype} endian {endian}");
                    checked += 1;
                }
            }
        }
        // 16_16_16_16 under 8IN64: all eight bytes reversed; 32 under 8IN32; 16 under 8IN16.
        assert!(checked >= 12, "{checked}");
        let w = run(12, 4, 0, 3, [0x1122, 0x3344, 0x5566, 0x7788]);
        // The element's bytes are 22 11 44 33 66 55 88 77 (little endian words 0x33441122 and 0x77885566); reversed whole: 77 88 55 66 33 44 11 22.
        assert_eq!(bytes(w, 8), [0x77, 0x88, 0x55, 0x66, 0x33, 0x44, 0x11, 0x22]);
        assert_eq!(run(4, 7, 0, 2, [0x0102_0304, 0, 0, 0])[0], 0x0403_0201);
        assert_eq!(run(2, 4, 0, 1, [0x0102, 0, 0, 0])[0], 0x0201);
        // 32_32_32_32 under 8IN64: each pair of words exchanges and reverses.
        let w = run(14, 4, 0, 3, [0x0102_0304, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10]);
        assert_eq!(w, [0x0807_0605, 0x0403_0201, 0x100F_0E0D, 0x0C0B_0A09]);
    }

    /// covcb2t2r2b step 5: the depth-like formats. 8_24 is the 8 bit field on top of the 24 bit one (R in the 24 bit field, G in the 8 bit field),
    /// 24_8 the reverse; X24_8_32_FLOAT is the float bits in the low word and the unsigned 8 bit field in the second word, 24 bits unused.
    #[test]
    fn the_depth_like_formats_pack_their_two_fields() {
        // 8_24 UNORM: 1.0 and 0.5 are 0xFFFFFF and round(127.5)=128 (nearest, half away from zero); a value past 1 clamps, a NaN is 0.
        assert_eq!(run(20, 0, 0, 0, [f(1.0), f(0.5), 0, 0])[0], 0x80_FFFFFF);
        assert_eq!(run(20, 0, 0, 0, [f(7.0), f(-1.0), 0, 0])[0], 0x00_FFFFFF);
        assert_eq!(run(20, 0, 0, 0, [f(f32::NAN), f(1.0), 0, 0])[0], 0xFF_000000);
        assert_eq!(run(20, 0, 0, 0, [f(0.5), 0, 0, 0])[0] & 0xFFFFFF, 0x800000, "round(8388607.5) is 8388608");
        // 24_8 UINT: the 8 bit field at the bottom takes R, the 24 bit field on top takes G; both clamp to their range.
        assert_eq!(run(21, 4, 0, 0, [0x12, 0x345678, 0, 0])[0], 0x345678 << 8 | 0x12);
        assert_eq!(run(21, 4, 0, 0, [0x1FF, 0xFFFF_FFFF, 0, 0])[0], 0xFFFF_FFFF);
        // 8_24 UINT with the swapped order: G in the 24 bit field, R in the 8 bit field.
        assert_eq!(run(20, 4, 2, 0, [0xAB, 0x123456, 0, 0])[0], 0xAB << 24 | 0x123456);
        // X24_8_32_FLOAT: the float bits unchanged, the stencil as an unsigned byte (clamped), nothing above it.
        let w = run(22, 7, 0, 0, [f(0.25), 0x7F, 0, 0]);
        assert_eq!([w[0], w[1]], [f(0.25), 0x7F]);
        assert_eq!(run(22, 7, 0, 0, [f(-3.5), 0x1234, 0, 0])[1], 0xFF);
        // 8IN32 reverses each word, 8IN64 the whole element.
        assert_eq!(run(20, 4, 0, 2, [0x020304, 0x01, 0, 0])[0], 0x0403_0201);
        let w = run(22, 7, 0, 3, [0x0102_0304, 0x05, 0, 0]);
        assert_eq!([w[0], w[1]], [0x0500_0000, 0x0403_0201]);
    }

    /// The half float reference: rounds toward zero, saturates at the largest finite value, keeps a NaN and an infinity.
    #[test]
    fn the_half_reference_rounds_toward_zero() {
        assert_eq!([half_rtz(1.0), half_rtz(-1.0), half_rtz(65504.0), half_rtz(1.0e9), half_rtz(f32::INFINITY), half_rtz(0.0)], [0x3C00, 0xBC00, 0x7BFF, 0x7BFF, 0x7C00, 0]);
        assert_eq!(half_rtz(1.0 + 3.0 / 2048.0), 0x3C01);
        assert_eq!(half_rtz(6.0e-8), 0x0001);
        assert_eq!(half_rtz(1.0e-9), 0);
        assert_eq!(half_rtz(f32::NAN) & 0x7C00, 0x7C00);
    }
}
