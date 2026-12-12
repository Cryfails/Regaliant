//! The pixel stage's output forms of the part `covpa2r2`: three things Vulkan fixes inside the fragment shader and so cannot take as
//! draw state (`Spec::ps_out`, default off; a stage that holds the default translates to the bytes it always did).
//!
//! * per-pixel AA masks (PA_SC_AA_MASK_X0Y0_X1Y0 and PA_SC_AA_MASK_X0Y1_X1Y1: one 16-bit mask for each pixel of a 2x2 quad): Vulkan's sample
//!   mask (`pSampleMask`) is one mask for every pixel, while a fragment shader may write `SampleMask` (chapters/interfaces, built-in
//!   `SampleMask`: "Values written to the SampleMask built-in in the Output storage class will be used by the multisample coverage
//!   operation") and read `FragCoord`. The form writes the mask of the pixel's quad position: `masks[(x & 1) | (y & 1) << 1]` (the
//!   registers' order X0Y0, X1Y0, X0Y1, X1Y1), ANDed into every mask the program exports itself. `cover` also gives the program that reads the
//!   covered-samples input (the SAMPLE_COVERAGE VGPR) the AND of the input and the same mask (PA_SC_CONSERVATIVE_RASTERIZATION_CNTL.
//!   COVERAGE_AA_MASK_ENABLE: AMD's PAL writes it for the overestimate mode: the AA mask applies to the coverage the pixel stage sees, which in Vulkan
//!   is "the coverage mask for the current fragment as calculated by fragment operations that executed prior to fragment shading", before the sample
//!   mask test, so it does not hold the mask).
//! * the depth offset of line and point primitives (PA_SU_SC_MODE_CNTL.POLY_OFFSET_PARA_ENABLE with the PA_SU_POLY_OFFSET words): Vulkan's depth
//!   bias is a polygon's (primsrast, Depth Bias), so the form writes `FragDepth = FragCoord.z + bias` with
//!   `bias = offset * r + scale * m`, clamped by the clamp word like Vulkan's `depthBiasClamp`. `r` is the unit of PA_SU_POLY_OFFSET_DB_FMT_CNTL (2^NEG_NUM_DB_BITS
//!   for a fixed-point format; for a float format 2^(e + NEG_NUM_DB_BITS), `e` the exponent of the fragment's own depth: the hardware's `e` is the
//!   exponent of the primitive's largest depth, which a fragment does not see: best evidence, named in the report) and `m` the depth slope
//!   max(|dz/dx|, |dz/dy|) (Vulkan, Depth Bias: "m is computed as described in Basic Polygon Rasterization"; best evidence: the slope of the depth
//!   across the pixel quad, `dFdx` and `dFdy` of `FragCoord.z`, which is zero for a point).

use super::{e, ok, EmissionHook, R, T};
use rspirv::spirv::{BuiltIn, GlslStd450Op as GLOp, StorageClass, Word};

/// The output forms of a pixel stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PsOut {
    pub aa: Option<AaMasks>,
    pub bias: Option<LineBias>,
}

impl PsOut {
    pub fn is_default(&self) -> bool {
        self.aa.is_none() && self.bias.is_none()
    }
}

/// The four AA masks of a 2x2 quad, indexed `(x & 1) | (y & 1) << 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AaMasks {
    pub masks: [u16; 4],
    /// Write the mask as the stage's `SampleMask` output (masks that differ between the pixels of a quad).
    pub out: bool,
    /// AND the mask into the covered-samples input (COVERAGE_AA_MASK_ENABLE).
    pub cover: bool,
}

/// The depth offset of a line or point primitive: the offset, the clamp and the slope factor as f32 bits (`scale` already the factor, not the
/// register's 16 times it) and PA_SU_POLY_OFFSET_DB_FMT_CNTL's unit (`neg` NEG_NUM_DB_BITS, `float_fmt` DB_IS_FLOAT_FMT).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LineBias {
    pub offset: u32,
    pub scale: u32,
    pub clamp: u32,
    pub neg: i8,
    pub float_fmt: bool,
}

impl PsOut {
    /// The words of the form (`Spec::to_words`): `qa<masks hex>.<flags>` and `qb<offset>.<scale>.<clamp>.<neg>.<float>`, each only when set.
    pub(super) fn words(&self) -> Vec<String> {
        let mut w = Vec::new();
        if let Some(a) = self.aa {
            w.push(format!("qa{:04x}{:04x}{:04x}{:04x}.{}", a.masks[0], a.masks[1], a.masks[2], a.masks[3], a.out as u8 | (a.cover as u8) << 1));
        }
        if let Some(b) = self.bias {
            w.push(format!("qb{:x}.{:x}.{:x}.{:x}.{}", b.offset, b.scale, b.clamp, b.neg as u8, b.float_fmt as u8));
        }
        w
    }

    /// The token `t` when it is a word of `words`: Some(Ok) read into `self`, Some(Err) a malformed word, None another token.
    pub(super) fn read(&mut self, t: &str) -> Option<Result<(), ()>> {
        if let Some(w) = t.strip_prefix("qa") {
            return Some((|| {
                let (m, f) = w.split_once('.').ok_or(())?;
                if m.len() != 16 || !m.is_ascii() {
                    return Err(());
                }
                let mut masks = [0u16; 4];
                for (i, mask) in masks.iter_mut().enumerate() {
                    *mask = u16::from_str_radix(&m[4 * i..4 * i + 4], 16).map_err(|_| ())?;
                }
                let f: u8 = f.parse().map_err(|_| ())?;
                if f > 3 || self.aa.is_some() {
                    return Err(());
                }
                self.aa = Some(AaMasks { masks, out: f & 1 != 0, cover: f & 2 != 0 });
                Ok(())
            })());
        }
        if let Some(w) = t.strip_prefix("qb") {
            return Some((|| {
                let p: Vec<&str> = w.split('.').collect();
                if p.len() != 5 || self.bias.is_some() {
                    return Err(());
                }
                let h = |s: &str| u32::from_str_radix(s, 16).map_err(|_| ());
                self.bias = Some(LineBias { offset: h(p[0])?, scale: h(p[1])?, clamp: h(p[2])?, neg: h(p[3])? as u8 as i8, float_fmt: p[4] == "1" });
                Ok(())
            })());
        }
        None
    }
}

/// The mask of the pixel's quad position (the AA mask table of the form), from `FragCoord` (`fcv`): `masks[(x & 1) | (y & 1) << 1]`.
/// Cost on the GPU: a dozen integer operations once per fragment shader invocation.
pub(super) fn aa_value<H: EmissionHook>(tr: &mut T<'_, H>, a: &AaMasks, fcv: Word) -> R<Word> {
    let (u, f) = (tr.t.u32, tr.t.f32);
    let fx = e(tr.b.composite_extract(f, None, fcv, [0]))?;
    let fy = e(tr.b.composite_extract(f, None, fcv, [1]))?;
    let x = e(tr.b.convert_f_to_u(u, None, fx))?;
    let y = e(tr.b.convert_f_to_u(u, None, fy))?;
    let one = tr.u(1);
    let bx = e(tr.b.bitwise_and(u, None, x, one))?;
    let by = e(tr.b.bitwise_and(u, None, y, one))?;
    let by2 = e(tr.b.shift_left_logical(u, None, by, one))?;
    let idx = e(tr.b.bitwise_or(u, None, bx, by2))?;
    let row = e(tr.b.shift_right_logical(u, None, idx, one))?;
    let zero = tr.u(0);
    let is_hi = e(tr.b.i_not_equal(tr.t.bool_, None, row, zero))?;
    let lo = tr.u(u32::from(a.masks[0]) | u32::from(a.masks[1]) << 16);
    let hi = tr.u(u32::from(a.masks[2]) | u32::from(a.masks[3]) << 16);
    let w = e(tr.b.select(u, None, is_hi, hi, lo))?;
    let sixteen = tr.u(16);
    let col = e(tr.b.i_mul(u, None, bx, sixteen))?;
    let v = e(tr.b.shift_right_logical(u, None, w, col))?;
    let k = tr.u(0xFFFF);
    e(tr.b.bitwise_and(u, None, v, k))
}

/// The `SampleMask` output variable of the stage (made when no export has made it).
pub(super) fn mask_var<H: EmissionHook>(tr: &mut T<'_, H>) -> Word {
    match tr.out_smask {
        Some(v) => v,
        None => {
            let one = tr.u(1);
            let arr = tr.b.type_array(tr.t.u32, one);
            let v = tr.output(arr, Some(BuiltIn::SampleMask), None);
            tr.out_smask = Some(v);
            v
        }
    }
}

/// The entry block's part of the forms: the mask output holds the pixel's mask until an export of the program narrows it, and the depth output
/// holds the biased depth (the program of a bias form exports no depth: the runtime checks `Z_EXPORT_ENABLE`).
pub(super) fn entry<H: EmissionHook>(tr: &mut T<'_, H>, fcv: Word) -> R<()> {
    let spec = tr.spec;
    if let (Some(a), Some(val)) = (spec.ps_out.aa, tr.aa_val) {
        if a.out {
            let var = mask_var(tr);
            let p = tr.b.type_pointer(None, StorageClass::Output, tr.t.u32);
            let z = tr.u(0);
            let elem = e(tr.b.access_chain(p, None, var, [z]))?;
            ok(tr.b.store(elem, val, None, []))?;
        }
    }
    if let Some(b) = spec.ps_out.bias {
        let f = tr.t.f32;
        let z = e(tr.b.composite_extract(f, None, fcv, [2]))?;
        let dx = e(tr.b.d_pdx(f, None, z))?;
        let dy = e(tr.b.d_pdy(f, None, z))?;
        let ax = tr.glsl1(f, GLOp::FAbs, dx)?;
        let ay = tr.glsl1(f, GLOp::FAbs, dy)?;
        let m = tr.glsl2(f, GLOp::FMax, ax, ay)?;
        let r = if b.float_fmt {
            // 2^(exponent of z + NEG_NUM_DB_BITS) as the float whose biased exponent field is that sum (kept in the normal range).
            let zu = e(tr.b.bitcast(tr.t.u32, None, z))?;
            let k23 = tr.u(23);
            let kff = tr.u(0xFF);
            let ex = e(tr.b.shift_right_logical(tr.t.u32, None, zu, k23))?;
            let ex = e(tr.b.bitwise_and(tr.t.u32, None, ex, kff))?;
            let exi = e(tr.b.bitcast(tr.t.i32, None, ex))?;
            let neg = tr.b.constant_bit32(tr.t.i32, i32::from(b.neg) as u32);
            let field = e(tr.b.i_add(tr.t.i32, None, exi, neg))?;
            let lo = tr.b.constant_bit32(tr.t.i32, 1);
            let hi = tr.b.constant_bit32(tr.t.i32, 254);
            let field = tr.glsl2(tr.t.i32, GLOp::SMax, field, lo)?;
            let field = tr.glsl2(tr.t.i32, GLOp::SMin, field, hi)?;
            let fu = e(tr.b.bitcast(tr.t.u32, None, field))?;
            let bits = e(tr.b.shift_left_logical(tr.t.u32, None, fu, k23))?;
            e(tr.b.bitcast(f, None, bits))?
        } else {
            tr.f(2f32.powi(i32::from(b.neg)))
        };
        let offset = tr.f(f32::from_bits(b.offset));
        let scale = tr.f(f32::from_bits(b.scale));
        let co = e(tr.b.f_mul(f, None, offset, r))?;
        let cs = e(tr.b.f_mul(f, None, scale, m))?;
        let mut bias = e(tr.b.f_add(f, None, co, cs))?;
        // Vulkan's depthBiasClamp: a positive clamp is the largest bias, a negative one the smallest; zero is no clamp.
        let clamp = f32::from_bits(b.clamp);
        if clamp > 0.0 {
            let c = tr.f(clamp);
            bias = tr.glsl2(f, GLOp::FMin, bias, c)?;
        } else if clamp < 0.0 {
            let c = tr.f(clamp);
            bias = tr.glsl2(f, GLOp::FMax, bias, c)?;
        }
        let depth = e(tr.b.f_add(f, None, z, bias))?;
        let var = tr.output(f, Some(BuiltIn::FragDepth), None);
        tr.out_depth = Some(var);
        ok(tr.b.store(var, depth, None, []))?;
    }
    Ok(())
}
