//! Native mapping tables: console register values to Vulkan values.
//!
//! These tables are the native path's own. They never call or copy the old
//! core's mapping functions. Every function is pure. An encoding that the
//! hardware defines but Vulkan cannot express, and an encoding outside the
//! field, both return `Err(Unsupported)` with the reason. Nothing falls to a
//! default value.
//!
//! Public source for every table: the AMD RDNA graphics register database
//! published with the open-source Mesa driver (`src/amd/registers`, the gfx10
//! register and enum definitions). Field and enum names are given per table.
//! `old_core_fault` only names where the old core differs. It never feeds a
//! table.
#![allow(dead_code)]

use ash::vk;
use std::fmt;

/// An encoding that has no native mapping, with the reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Unsupported(pub &'static str);

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

pub(crate) type Mapped<T> = Result<T, Unsupported>;

fn no<T>(reason: &'static str) -> Mapped<T> {
    Err(Unsupported(reason))
}

// ---------------------------------------------------------------- blend

/// Blend factor selector.
/// Source: Mesa register database, enum `BlendOp` (names BLEND_*), used by the
/// fields COLOR_SRCBLEND, COLOR_DESTBLEND, ALPHA_SRCBLEND and ALPHA_DESTBLEND
/// of CB_BLEND0_CONTROL..CB_BLEND7_CONTROL. Each field is 5 bits wide.
/// Selectors 11 and 12 (BLEND_BOTH_SRC_ALPHA, BLEND_BOTH_INV_SRC_ALPHA) set a factor PAIR from the source field (`blend_factor_pair`), so
/// this single-factor map refuses them. Selectors 21 to 31 and combine functions 5 to 7 are no name in Mesa gfx103.json (BlendOp ends at 20,
/// CombFunc at 4) nor in PAL gfx9_plus_merged_enum.h, and no AMD driver writes them: no meaning exists, so no PC way (named refusal).
pub(crate) fn blend_factor(sel: u32) -> Mapped<vk::BlendFactor> {
    use vk::BlendFactor as B;
    Ok(match sel {
        0 => B::ZERO,
        1 => B::ONE,
        2 => B::SRC_COLOR,
        3 => B::ONE_MINUS_SRC_COLOR,
        4 => B::SRC_ALPHA,
        5 => B::ONE_MINUS_SRC_ALPHA,
        6 => B::DST_ALPHA,
        7 => B::ONE_MINUS_DST_ALPHA,
        8 => B::DST_COLOR,
        9 => B::ONE_MINUS_DST_COLOR,
        10 => B::SRC_ALPHA_SATURATE,
        11 | 12 => return no("blend factor BOTH_SRC_ALPHA / BOTH_INV_SRC_ALPHA is a factor pair, set from the source field only"),
        13 => B::CONSTANT_COLOR,
        14 => B::ONE_MINUS_CONSTANT_COLOR,
        15 => B::SRC1_COLOR,
        16 => B::ONE_MINUS_SRC1_COLOR,
        17 => B::SRC1_ALPHA,
        18 => B::ONE_MINUS_SRC1_ALPHA,
        19 => B::CONSTANT_ALPHA,
        20 => B::ONE_MINUS_CONSTANT_ALPHA,
        21..=31 => return no("blend factor selector is not defined by the hardware"),
        _ => return no("blend factor selector is wider than its 5 bit field"),
    })
}

/// Blend combine function selector.
/// Source: Mesa register database, enum `CombFunc`, used by the fields
/// COLOR_COMB_FCN and ALPHA_COMB_FCN of CB_BLENDn_CONTROL (3 bits wide).
/// COMB_SRC_MINUS_DST is src - dst (Vulkan SUBTRACT), COMB_DST_MINUS_SRC is
/// dst - src (Vulkan REVERSE_SUBTRACT).
pub(crate) fn blend_op(sel: u32) -> Mapped<vk::BlendOp> {
    Ok(match sel {
        0 => vk::BlendOp::ADD,
        1 => vk::BlendOp::SUBTRACT,
        2 => vk::BlendOp::MIN,
        3 => vk::BlendOp::MAX,
        4 => vk::BlendOp::REVERSE_SUBTRACT,
        5..=7 => return no("blend combine function selector is not defined by the hardware"),
        _ => return no("blend combine function selector is wider than its 3 bit field"),
    })
}

/// Color and alpha blend equations of one slot, mapped separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlendEquation {
    pub src_color: vk::BlendFactor,
    pub dst_color: vk::BlendFactor,
    pub color_op: vk::BlendOp,
    pub src_alpha: vk::BlendFactor,
    pub dst_alpha: vk::BlendFactor,
    pub alpha_op: vk::BlendOp,
}

/// One source/destination factor field pair of CB_BLENDn_CONTROL (the colour pair or the alpha pair).
/// Selectors 11 and 12 (BLEND_BOTH_SRC_ALPHA, BLEND_BOTH_INV_SRC_ALPHA) in the SOURCE field are the D3D9 factor pair: Microsoft Direct3D 9
/// D3DBLEND_BOTHSRCALPHA / D3DBLEND_BOTHINVSRCALPHA: "Source blend factor is (1 - As, 1 - As, 1 - As, 1 - As), and destination blend
/// factor is (As, As, As, As); the destination blend selection is overridden. This blend mode is supported only for the D3DRS_SRCBLEND
/// render state" (BOTHSRCALPHA: the same with As for the source and 1 - As for the destination). AMD keeps these D3D9 names and values in
/// the enum next to the others (Mesa gfx103.json enum BlendOp 11 and 12; PAL gfx9_plus_merged_enum.h BLEND_BOTH_*__GFX10, gone in
/// __GFX11: a legacy D3D9 mode). Best evidence (owner G391), named: no AMD text states the pair. Both factors are Vulkan factors (Vulkan,
/// Framebuffer, Blend factors: SRC_ALPHA and ONE_MINUS_SRC_ALPHA), so the pair is exact. The destination field is then not read, whatever it
/// holds. 11 or 12 in a destination field whose source field is not 11 or 12 has no source ("supported only for" the source state) and stays
/// refused by `blend_factor`. Cost: two compares per pair at state decode.
fn blend_factor_pair(src_sel: u32, dst_sel: u32) -> Mapped<(vk::BlendFactor, vk::BlendFactor)> {
    use vk::BlendFactor as B;
    match src_sel {
        11 => Ok((B::SRC_ALPHA, B::ONE_MINUS_SRC_ALPHA)),
        12 => Ok((B::ONE_MINUS_SRC_ALPHA, B::SRC_ALPHA)),
        _ => {
            if dst_sel == 11 || dst_sel == 12 {
                return no("BOTH_* blend factor in a destination field");
            }
            Ok((blend_factor(src_sel)?, blend_factor(dst_sel)?))
        }
    }
}

/// Maps one CB_BLENDn_CONTROL value. Bit 29 (SEPARATE_ALPHA_BLEND) clear means
/// the hardware uses the color fields for alpha as well. The alpha fields are
/// then not read, so an undefined value in them is not an error. A BOTH_*
/// selector in a source field sets the pair (`blend_factor_pair`).
pub(crate) fn blend_equation(control: u32) -> Mapped<BlendEquation> {
    let (src_color, dst_color) = blend_factor_pair(control & 0x1F, (control >> 8) & 0x1F)?;
    let color_op = blend_op((control >> 5) & 7)?;
    if control & (1 << 29) == 0 {
        return Ok(BlendEquation { src_color, dst_color, color_op, src_alpha: src_color, dst_alpha: dst_color, alpha_op: color_op });
    }
    let (src_alpha, dst_alpha) = blend_factor_pair((control >> 16) & 0x1F, (control >> 24) & 0x1F)?;
    Ok(BlendEquation { src_color, dst_color, color_op, src_alpha, dst_alpha, alpha_op: blend_op((control >> 21) & 7)? })
}

/// CB_COLORn_INFO.BLEND_OPT_DONT_RD_DST (bits 22:20) and BLEND_OPT_DISCARD_PIXEL (bits 25:23), enum BlendOpt (Mesa `gfx103.json`, PAL the same):
/// 0 FORCE_OPT_AUTO, 1 FORCE_OPT_DISABLE, 2 to 7 FORCE_OPT_ENABLE_IF_SRC_{A_0, RGB_0, ARGB_0, A_1, RGB_1, ARGB_1}. The values 2 to 7 are
/// speed hints: the colour block skips the destination read (DONT_RD_DST) or the pixel write (DISCARD_PIXEL) when the exported source meets the
/// condition (Mesa and PAL never write them: the AMD driver leaves the choice to the block). A hint changes no result when it is consistent with
/// the blend equation the draw uses, and then the draw is the fixed-function blend of that equation (Vulkan, Framebuffer, Blending). So the hint is
/// inert when, for every written channel, under the condition C the full blend's result `op(S * fs, D * fd)` (Vulkan, blend operations):
/// * DONT_RD_DST (`discard` false): does not read the destination: ADD, SUBTRACT or REVERSE_SUBTRACT whose destination factor is ZERO and whose
///   source term is not a function of the destination (a source factor that reads a destination component is zero when the source value is 0);
/// * DISCARD_PIXEL (`discard` true): is the destination: ADD or REVERSE_SUBTRACT whose source term is ZERO (the source value is 0 under C, or the
///   source factor is ZERO) and whose destination factor is ONE.
/// A factor is judged only where it is exact: ZERO, ONE, a source term C fixes, and a blend constant (CB_BLEND_RED..ALPHA, f32 bits: +-0.0 and
/// 1.0 only); anything else (a destination factor, the second source, other constants) is unknown. MIN and MAX read the destination, blending off
/// gives the source, and an active logic op is `logic`: none of them is judged, so a hint beside one is not consistent (conservative, never a
/// wrong picture); `eq` is None for a slot that does not blend. A value 0 or 1 always holds. A hint that does not hold has no source for the value
/// used in its place (DONT_RD_DST) or would skip one slot's write, for which Vulkan has no per-attachment discard (DISCARD_PIXEL): it stays
/// refused (`target_blend_opt_forced`). About fifty compares for a slot with a field of 2 to 7, nothing for the others.
pub(crate) fn blend_opt_holds(discard: bool, opt: u32, eq: Option<BlendEquation>, logic: bool, constants: [u32; 4], channels: u8) -> bool {
    use vk::BlendFactor as B;
    if opt < 2 {
        return true;
    }
    if opt > 7 {
        return false;
    }
    let Some(eq) = eq else { return false };
    if logic {
        return false;
    }
    // The source value under C: (RGB, A), each Some(0 or 1) or unknown.
    let (rgb, a): (Option<bool>, Option<bool>) = match opt {
        2 => (None, Some(false)),
        3 => (Some(false), None),
        4 => (Some(false), Some(false)),
        5 => (None, Some(true)),
        6 => (Some(true), None),
        _ => (Some(true), Some(true)),
    };
    // A value: ZERO, ONE, or another one that does or does not read the destination.
    #[derive(Clone, Copy, PartialEq)]
    enum V { Zero, One, Other { reads_dst: bool } }
    let known = |v: Option<bool>| match v { Some(false) => V::Zero, Some(true) => V::One, None => V::Other { reads_dst: false } };
    let one_minus = |v: V| match v { V::Zero => V::One, V::One => V::Zero, V::Other { reads_dst } => V::Other { reads_dst } };
    let constant = |bits: u32| if bits << 1 == 0 { V::Zero } else if bits == 1f32.to_bits() { V::One } else { V::Other { reads_dst: false } };
    let dst = V::Other { reads_dst: true };
    let channel = |chan: usize, f: B| -> V {
        let comp = known(if chan == 3 { a } else { rgb });
        match f {
            B::ZERO => V::Zero,
            B::ONE => V::One,
            B::SRC_COLOR => comp,
            B::ONE_MINUS_SRC_COLOR => one_minus(comp),
            B::SRC_ALPHA => known(a),
            B::ONE_MINUS_SRC_ALPHA => one_minus(known(a)),
            B::DST_COLOR | B::ONE_MINUS_DST_COLOR | B::DST_ALPHA | B::ONE_MINUS_DST_ALPHA => dst,
            // Vulkan: the colour factor is min(A_s0, 1 - A_d), the alpha factor is 1.
            B::SRC_ALPHA_SATURATE if chan == 3 => V::One,
            B::SRC_ALPHA_SATURATE => dst,
            B::CONSTANT_COLOR => constant(constants[chan]),
            B::ONE_MINUS_CONSTANT_COLOR => one_minus(constant(constants[chan])),
            B::CONSTANT_ALPHA => constant(constants[3]),
            B::ONE_MINUS_CONSTANT_ALPHA => one_minus(constant(constants[3])),
            _ => V::Other { reads_dst: false },
        }
    };
    (0..4usize).filter(|c| channels >> c & 1 != 0).all(|chan| {
        let (fs, fd, op) = if chan == 3 { (eq.src_alpha, eq.dst_alpha, eq.alpha_op) } else { (eq.src_color, eq.dst_color, eq.color_op) };
        let (fs, fd) = (channel(chan, fs), channel(chan, fd));
        let src_value = known(if chan == 3 { a } else { rgb });
        let src_zero = src_value == V::Zero || fs == V::Zero;
        let src_reads_dst = !src_zero && fs == dst;
        match (discard, op) {
            (false, vk::BlendOp::ADD | vk::BlendOp::SUBTRACT | vk::BlendOp::REVERSE_SUBTRACT) => fd == V::Zero && !src_reads_dst,
            (true, vk::BlendOp::ADD | vk::BlendOp::REVERSE_SUBTRACT) => src_zero && fd == V::One,
            _ => false,
        }
    })
}

/// CB_COLORn_ATTRIB.FORCE_DST_ALPHA_1 (bit 17): the blender reads the destination alpha as 1 (AMD: Mesa `ac_init_cb_surface` sets it when the
/// format's alpha swizzle is 1, PAL `gfx9ColorTargetView.cpp` sets it from `Formats::HasUnusedAlpha`). The Vulkan form of "the destination
/// has no alpha" is a framebuffer attachment without the A component: "If any components are missing in the framebuffer attachment, they are
/// replaced as described in images-component-substitution" (Vulkan, Framebuffer, Blending), so a format with no A component already blends
/// with A_d = 1 and the equation is the draw's own. For a format that has an A component, Vulkan reads the stored alpha, and the equation is
/// rewritten with A_d = 1 where that is exact (the blend factor table and blend operation table of the same chapter):
/// * every factor that reads A_d: DST_ALPHA is ONE and ONE_MINUS_DST_ALPHA is ZERO (RGB and alpha factors), and as an ALPHA factor DST_COLOR
///   (A_d) is ONE and ONE_MINUS_DST_COLOR (1 - A_d) is ZERO (as an RGB factor they read R_d, G_d, B_d and stay);
/// * SRC_ALPHA_SATURATE as an RGB factor is f = min(A_s0, 1 - A_d) = min(A_s0, 0): ZERO when the source alpha is clamped to [0,1] (an UNORM
///   or sRGB attachment: "the components of the source and destination values and blend factors are each clamped to [0,1] or [-1,1] ...
///   for an unsigned normalized or signed normalized color attachment"), otherwise not expressible; as an alpha factor it is 1 whatever A_d is;
/// * the colour operation never reads A_d. The alpha operation does: only when the alpha channel is written (`alpha_written`: the slot's write
///   mask has A; an alpha that is not written cannot be seen). ADD, SUBTRACT and REVERSE_SUBTRACT read A_d * D_a, and the stored alpha is not
///   1, so the destination alpha factor must be ZERO (after the substitution above) for the result to be the PS5's; MIN is min(A_s0, 1) = A_s0
///   for a source clamped to [0,1], which is ADD with factors (ONE, ZERO); MAX would be the constant 1, which no Vulkan factor pair makes.
/// A case that is not exact is `Err` with the reason (the draw is refused by name), never a near equation.
pub(crate) fn force_dst_alpha_one(e: BlendEquation, format: vk::Format, alpha_written: bool) -> Mapped<BlendEquation> {
    use rdna::format::Num;
    use vk::BlendFactor as B;
    let Some(color) = crate::gpu::native_frame::images::format_table::color(format) else {
        return no("FORCE_DST_ALPHA_1 on a format the table does not know");
    };
    if color.channels < 4 {
        return Ok(e);
    }
    let clamped_unit = matches!(color.kind, Num::Unorm | Num::Srgb);
    let rgb = |f: B| -> Mapped<B> {
        Ok(match f {
            B::DST_ALPHA => B::ONE,
            B::ONE_MINUS_DST_ALPHA => B::ZERO,
            B::SRC_ALPHA_SATURATE if clamped_unit => B::ZERO,
            B::SRC_ALPHA_SATURATE => return no("FORCE_DST_ALPHA_1 with SRC_ALPHA_SATURATE on an attachment whose source alpha is not clamped to [0,1]"),
            other => other,
        })
    };
    let alpha = |f: B| match f {
        B::DST_ALPHA | B::DST_COLOR => B::ONE,
        B::ONE_MINUS_DST_ALPHA | B::ONE_MINUS_DST_COLOR => B::ZERO,
        other => other,
    };
    let mut out = e;
    // MIN and MAX read no blend factor (the blend operation table), so the colour factors are left as they are for them.
    if !matches!(e.color_op, vk::BlendOp::MIN | vk::BlendOp::MAX) {
        out.src_color = rgb(e.src_color)?;
        out.dst_color = rgb(e.dst_color)?;
    }
    if !alpha_written {
        return Ok(out);
    }
    out.src_alpha = alpha(e.src_alpha);
    out.dst_alpha = alpha(e.dst_alpha);
    match e.alpha_op {
        vk::BlendOp::ADD | vk::BlendOp::SUBTRACT | vk::BlendOp::REVERSE_SUBTRACT if out.dst_alpha == B::ZERO => {}
        vk::BlendOp::ADD | vk::BlendOp::SUBTRACT | vk::BlendOp::REVERSE_SUBTRACT => {
            return no("FORCE_DST_ALPHA_1 with an alpha equation that adds the stored destination alpha (a Vulkan attachment with an A component holds the stored alpha, not 1)");
        }
        vk::BlendOp::MIN if clamped_unit => {
            out.alpha_op = vk::BlendOp::ADD;
            out.src_alpha = B::ONE;
            out.dst_alpha = B::ZERO;
        }
        vk::BlendOp::MIN => return no("FORCE_DST_ALPHA_1 with the MIN alpha operation on an attachment whose source alpha is not clamped to [0,1]"),
        _ => return no("FORCE_DST_ALPHA_1 with the MAX alpha operation (the constant 1 is no Vulkan factor pair)"),
    }
    Ok(out)
}

/// The blend of a slot with CB_COLORn_ATTRIB.FORCE_DST_ALPHA_1 set, as a Vulkan equation and, where no equation alone gives the console's result,
/// the fold of the pixel stage's colour export that does (`rdna::translate::AlphaFold`; covcb2b2, covcb2b3). `(equation, None)` is
/// [`force_dst_alpha_one`] (the exact equations); the cases it refuses are served by the fold form. With the destination alpha read as 1 the
/// console's alpha result is op(A_s0 * fs, 1 * fd) for ADD, SUBTRACT and REVERSE_SUBTRACT (fs and fd the factors evaluated with A_d = 1:
/// DST_ALPHA and DST_COLOR are ONE, their one-minus ZERO, SRC_ALPHA_SATURATE as an alpha factor ONE, SRC_COLOR and SRC_ALPHA the source alpha,
/// SRC1_COLOR and SRC1_ALPHA the alpha of the second source, a blend constant its alpha), min(A_s0, 1) for MIN and max(A_s0, 1) for MAX (Vulkan,
/// Framebuffer, Blending: the blend operations and the blend factor tables). A is a function of the source alpha, the second source's alpha, the
/// blend constant and the number format only, so the pixel stage can write the result as its exported alpha, which the draw's alpha equation
/// (ONE, ZERO, ADD) stores unchanged. A_s0 is the exported alpha clamped to [0,1] for an UNORM or sRGB attachment and to [-1,1] for an SNORM one,
/// unclamped for a floating-point one (the same chapter). An alpha fold that is the source alpha itself (an affine function with slope 1 and
/// offset 0, on an attachment that clamps) is no fold: the equation (ONE, ZERO, ADD) stores it.
/// The colour factors that read what the fold changes are taken over (covcb2b3; Vulkan, Framebuffer, Blending: a blend factor multiplies the
/// clamped source or destination colour, so a factor of the source colour is the same product made in the pixel stage first):
/// * the SOURCE colour factor that reads the source alpha (SRC_ALPHA, ONE_MINUS_SRC_ALPHA) beside a changed alpha multiplies the exported colour
///   instead (`AlphaFold::rgb_mul`) and is ONE in the draw; so does SRC_ALPHA_SATURATE, min(A_s0, 1 - A_d) = min(A_s0, 0), on an attachment that
///   does not clamp it to ZERO (`rgb_saturate`); so does a source colour factor of the program's own second source when the carry needs the second
///   source (`rgb_mul` of the second export, which the form reads in the pixel stage: only one second source exists);
/// * the DESTINATION colour factor multiplies the stored colour, which no pixel stage product can reach: where it reads the source alpha (beside a
///   changed alpha) or the source colour (beside a changed colour) it reads the second source, which the form fills with the colour and alpha
///   before the fold (`carry`; SRC1_COLOR, SRC1_ALPHA and their one-minus; Vulkan, Framebuffer, Blending and interfaces, Fragment Output
///   Interface: Index 1 of Location 0 is the second input of the blending unit of attachment 0).
/// Not served (`Err`, named by the caller `force_dst_alpha_unexpressible`): a number format that is not UNORM, sRGB, SNORM or floating point;
/// SRC_ALPHA_SATURATE as the destination colour factor on an attachment that does not clamp it (min(A_s0, 0) multiplying the stored colour: the
/// carry would hold a scalar no source gives the blender; no draw of the saves). Whether the draw can carry (slot 0 only, no other written
/// colour output, the device's dual-source blending) is the draw's (`draw::second_form`). `constants`: CB_BLEND_RED, GREEN, BLUE, ALPHA as f32
/// bits. Cost: a few compares at state decode of a draw with the bit set and a blending slot.
pub(crate) fn force_dst_alpha_fold(
    e: BlendEquation, format: vk::Format, alpha_written: bool, constants: [u32; 4],
) -> Mapped<(BlendEquation, Option<rdna::translate::AlphaFold>)> {
    use rdna::format::Num;
    use rdna::translate::{AlphaFold, FoldFactor, FoldOp, FoldRgb};
    use vk::BlendFactor as B;
    if let Ok(exact) = force_dst_alpha_one(e, format, alpha_written) {
        return Ok((exact, None));
    }
    let Some(color) = crate::gpu::native_frame::images::format_table::color(format) else {
        return no("FORCE_DST_ALPHA_1 on a format the table does not know");
    };
    // 0 no clamp, 1 [0,1], 2 [-1,1].
    let clamp: u8 = match color.kind {
        Num::Unorm | Num::Srgb => 1,
        Num::Snorm => 2,
        Num::Float => 0,
        _ => return no("FORCE_DST_ALPHA_1 fold on a number format that does not blend"),
    };
    let reads_second = |f: B| matches!(f, B::SRC1_COLOR | B::ONE_MINUS_SRC1_COLOR | B::SRC1_ALPHA | B::ONE_MINUS_SRC1_ALPHA);
    let reads_source_alpha = |f: B| matches!(f, B::SRC_ALPHA | B::ONE_MINUS_SRC_ALPHA);
    let reads_source_colour = |f: B| matches!(f, B::SRC_COLOR | B::ONE_MINUS_SRC_COLOR);
    let zero_factor = FoldFactor { constant: 0, slope: 0, second: 0 };
    let mut out = e;
    let mut fold = AlphaFold {
        slot: 0, clamp, op: FoldOp::Pass, src: zero_factor, dst: zero_factor, rgb_saturate: false, srgb: 0, carry: false, rgb_mul: FoldRgb::None,
    };
    // ---- The alpha channel.
    if alpha_written {
        // The alpha channel's factor value with A_d = 1, as constant + slope * A_s0 + second * A_s1 (`FoldFactor`).
        let c = f32::from_bits(constants[3]);
        let c = match clamp { 1 => c.clamp(0.0, 1.0), 2 => c.clamp(-1.0, 1.0), _ => c };
        let value = |f: B| -> FoldFactor {
            let (k, m, n) = match f {
                B::ZERO | B::ONE_MINUS_DST_ALPHA | B::ONE_MINUS_DST_COLOR => (0.0, 0.0, 0.0),
                B::ONE | B::DST_ALPHA | B::DST_COLOR | B::SRC_ALPHA_SATURATE => (1.0, 0.0, 0.0),
                B::SRC_COLOR | B::SRC_ALPHA => (0.0, 1.0, 0.0),
                B::ONE_MINUS_SRC_COLOR | B::ONE_MINUS_SRC_ALPHA => (1.0, -1.0, 0.0),
                B::SRC1_COLOR | B::SRC1_ALPHA => (0.0, 0.0, 1.0),
                B::ONE_MINUS_SRC1_COLOR | B::ONE_MINUS_SRC1_ALPHA => (1.0, 0.0, -1.0),
                B::CONSTANT_COLOR | B::CONSTANT_ALPHA => (c, 0.0, 0.0),
                B::ONE_MINUS_CONSTANT_COLOR | B::ONE_MINUS_CONSTANT_ALPHA => (1.0 - c, 0.0, 0.0),
                _ => (0.0, 0.0, 0.0),
            };
            FoldFactor { constant: f32::to_bits(k), slope: f32::to_bits(m), second: f32::to_bits(n) }
        };
        fold.op = match e.alpha_op {
            vk::BlendOp::ADD => FoldOp::Add,
            vk::BlendOp::SUBTRACT => FoldOp::Subtract,
            vk::BlendOp::REVERSE_SUBTRACT => FoldOp::ReverseSubtract,
            vk::BlendOp::MIN => FoldOp::Min,
            vk::BlendOp::MAX => FoldOp::Max,
            _ => return no("FORCE_DST_ALPHA_1 fold of a blend operation the table does not name"),
        };
        if !matches!(fold.op, FoldOp::Min | FoldOp::Max) {
            fold.src = value(e.src_alpha);
            fold.dst = value(e.dst_alpha);
            // The source alpha itself: A * ks + (kd + md * A) with ks = 0, md = 1, kd = 0 and the like, exactly A (ADD: (ks + md) A + kd, SUBTRACT:
            // (ks - md) A - kd, REVERSE_SUBTRACT: (md - ks) A + kd), where A is finite (an attachment that clamps) and no term reads A or the second
            // source twice.
            let k = |bits: u32| f64::from(f32::from_bits(bits));
            let linear = k(fold.src.slope) == 0.0 && k(fold.src.second) == 0.0 && k(fold.dst.second) == 0.0;
            let (ks, kd, md) = (k(fold.src.constant), k(fold.dst.constant), k(fold.dst.slope));
            let (slope, offset) = match fold.op {
                FoldOp::Add => (ks + md, kd),
                FoldOp::Subtract => (ks - md, -kd),
                _ => (md - ks, kd),
            };
            if clamp != 0 && linear && slope == 1.0 && offset == 0.0 {
                fold.op = FoldOp::Pass;
                (fold.src, fold.dst) = (zero_factor, zero_factor);
            }
        } else if clamp == 1 && fold.op == FoldOp::Min {
            // min(A, 1) = A for a source clamped to [0, 1].
            fold.op = FoldOp::Pass;
        }
        out.src_alpha = B::ONE;
        out.dst_alpha = B::ZERO;
        out.alpha_op = vk::BlendOp::ADD;
    } else {
        // An alpha that is not written cannot be seen: its equation is the neutral one, so that no second source is read for it.
        out.src_alpha = B::ONE;
        out.dst_alpha = B::ZERO;
        out.alpha_op = vk::BlendOp::ADD;
    }
    let alpha_changed = fold.op != FoldOp::Pass;
    // ---- The colour channels (the combine functions MIN and MAX read no factor).
    if !matches!(e.color_op, vk::BlendOp::MIN | vk::BlendOp::MAX) {
        let sub = |f: B| match f {
            B::DST_ALPHA => B::ONE,
            B::ONE_MINUS_DST_ALPHA => B::ZERO,
            other => other,
        };
        out.src_color = sub(e.src_color);
        out.dst_color = sub(e.dst_color);
        // SRC_ALPHA_SATURATE as a colour factor: min(A_s0, 1 - A_d) = min(A_s0, 0): ZERO where the clamped source alpha is not below 0
        // (UNORM, sRGB), else the colour times min(A_s0, 0).
        if out.dst_color == B::SRC_ALPHA_SATURATE && clamp != 1 {
            return no("FORCE_DST_ALPHA_1 with SRC_ALPHA_SATURATE as the destination colour factor on an attachment whose source alpha is not clamped to [0,1]");
        }
        for f in [&mut out.src_color, &mut out.dst_color] {
            if *f == B::SRC_ALPHA_SATURATE && clamp == 1 {
                *f = B::ZERO;
            }
        }
        let mut colour_changed = false;
        if out.src_color == B::SRC_ALPHA_SATURATE {
            fold.rgb_saturate = true;
            colour_changed = true;
            out.src_color = B::ONE;
        }
        // The destination factor that needs the source as it was reads the carry: the source alpha beside a changed alpha, the source colour beside a
        // changed colour. (The source factor is never a carry: it is made in the pixel stage.)
        let dst_reads_alpha = reads_source_alpha(out.dst_color);
        if alpha_changed && reads_source_alpha(out.src_color) {
            fold.rgb_mul = if out.src_color == B::SRC_ALPHA { FoldRgb::SrcAlpha } else { FoldRgb::OneMinusSrcAlpha };
            out.src_color = B::ONE;
            colour_changed = true;
        } else if alpha_changed && dst_reads_alpha && reads_second(out.src_color) {
            // The carry takes the one second source: the program's own colour factor on the source side is made in the pixel stage too.
            fold.rgb_mul = match out.src_color {
                B::SRC1_COLOR => FoldRgb::Src1Color,
                B::ONE_MINUS_SRC1_COLOR => FoldRgb::OneMinusSrc1Color,
                B::SRC1_ALPHA => FoldRgb::Src1Alpha,
                _ => FoldRgb::OneMinusSrc1Alpha,
            };
            out.src_color = B::ONE;
            colour_changed = true;
        }
        let carry = (alpha_changed && dst_reads_alpha) || (colour_changed && reads_source_colour(out.dst_color));
        if carry {
            if reads_second(out.dst_color) || reads_second(out.src_color) {
                return no("FORCE_DST_ALPHA_1 fold whose carry and the program's own second source are both read by the destination factor");
            }
            out.dst_color = match out.dst_color {
                B::SRC_COLOR => B::SRC1_COLOR,
                B::ONE_MINUS_SRC_COLOR => B::ONE_MINUS_SRC1_COLOR,
                B::SRC_ALPHA => B::SRC1_ALPHA,
                _ => B::ONE_MINUS_SRC1_ALPHA,
            };
            fold.carry = true;
        }
    }
    if fold.op == FoldOp::Pass && !fold.rgb_saturate && fold.rgb_mul == FoldRgb::None && !fold.carry {
        return Ok((out, None));
    }
    Ok((out, Some(fold)))
}

// ---------------------------------------------------- depth and stencil

/// Depth and stencil compare function.
/// Source: Mesa register database, enum `CompareFrag` (FRAG_NEVER..FRAG_ALWAYS),
/// used by the fields ZFUNC, STENCILFUNC and STENCILFUNC_BF of
/// DB_DEPTH_CONTROL (3 bits each).
pub(crate) fn compare_op(sel: u32) -> Mapped<vk::CompareOp> {
    Ok(match sel {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::LESS,
        2 => vk::CompareOp::EQUAL,
        3 => vk::CompareOp::LESS_OR_EQUAL,
        4 => vk::CompareOp::GREATER,
        5 => vk::CompareOp::NOT_EQUAL,
        6 => vk::CompareOp::GREATER_OR_EQUAL,
        7 => vk::CompareOp::ALWAYS,
        _ => return no("compare function selector is wider than its 3 bit field"),
    })
}

/// Which reference value a stencil operation writes.
/// Source: Mesa register database, register DB_STENCILREFMASK (and
/// DB_STENCILREFMASK_BF): STENCILTESTVAL is the test reference, STENCILOPVAL is
/// the replace reference. The hardware has two. Vulkan has one reference per
/// face, used for both the test and REPLACE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplaceRef {
    /// The operation writes no reference.
    None,
    /// STENCILTESTVAL (STENCIL_REPLACE_TEST).
    Test,
    /// STENCILOPVAL (STENCIL_REPLACE_OP).
    Op,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StencilOpMap {
    pub op: vk::StencilOp,
    pub reference: ReplaceRef,
}

/// Stencil operation selector.
/// Source: Mesa register database, enum `StencilOp` (STENCIL_KEEP..STENCIL_XNOR),
/// used by the fields STENCILFAIL, STENCILZPASS, STENCILZFAIL and their _BF
/// forms in DB_STENCIL_CONTROL (4 bits each). ONES and the bitwise logic
/// operations have no Vulkan stencil operation.
pub(crate) fn stencil_op(sel: u32) -> Mapped<StencilOpMap> {
    use vk::StencilOp as S;
    let (op, reference) = match sel {
        0 => (S::KEEP, ReplaceRef::None),
        1 => (S::ZERO, ReplaceRef::None),
        2 => return no("stencil op ONES has no Vulkan equivalent"),
        3 => (S::REPLACE, ReplaceRef::Test),
        4 => (S::REPLACE, ReplaceRef::Op),
        5 => (S::INCREMENT_AND_CLAMP, ReplaceRef::None),
        6 => (S::DECREMENT_AND_CLAMP, ReplaceRef::None),
        7 => (S::INVERT, ReplaceRef::None),
        8 => (S::INCREMENT_AND_WRAP, ReplaceRef::None),
        9 => (S::DECREMENT_AND_WRAP, ReplaceRef::None),
        10 => return no("stencil op AND has no Vulkan equivalent"),
        11 => return no("stencil op OR has no Vulkan equivalent"),
        12 => return no("stencil op XOR has no Vulkan equivalent"),
        13 => return no("stencil op NAND has no Vulkan equivalent"),
        14 => return no("stencil op NOR has no Vulkan equivalent"),
        15 => return no("stencil op XNOR has no Vulkan equivalent"),
        _ => return no("stencil op selector is wider than its 4 bit field"),
    };
    Ok(StencilOpMap { op, reference })
}

/// The one Vulkan reference for a face. `uses` lists what the face needs from
/// it: `Test` when a compare function reads the test reference, and the
/// `reference` of each mapped operation that replaces. If the needed values
/// differ, Vulkan cannot express the face.
pub(crate) fn stencil_reference(test_val: u8, op_val: u8, uses: &[ReplaceRef]) -> Mapped<u8> {
    let mut found: Option<u8> = None;
    for u in uses {
        let v = match u {
            ReplaceRef::None => continue,
            ReplaceRef::Test => test_val,
            ReplaceRef::Op => op_val,
        };
        match found {
            Some(prev) if prev != v => return no("stencil test reference and replace reference differ; Vulkan has one reference"),
            _ => found = Some(v),
        }
    }
    Ok(found.unwrap_or(test_val))
}

// ------------------------------------------------------------ primitive

/// Primitive type to topology.
/// Source: Mesa register database, enum `VGT_DI_PRIM_TYPE` (DI_PT_*), the
/// 6 bit primitive type of VGT_PRIMITIVE_TYPE. Vulkan has no topology for the
/// rectangle list (DI_PT_2D_RECTANGLE 7, DI_PT_RECTLIST 17), the quad and
/// polygon types, line loop, or the triangle list with w flags. Adjacency and
/// patch types are not admitted by the native path.
pub(crate) fn primitive_topology(sel: u32) -> Mapped<vk::PrimitiveTopology> {
    use vk::PrimitiveTopology as P;
    Ok(match sel {
        0 => return no("primitive type NONE"),
        1 => P::POINT_LIST,
        2 => P::LINE_LIST,
        3 => P::LINE_STRIP,
        4 => P::TRIANGLE_LIST,
        5 => P::TRIANGLE_FAN,
        6 => P::TRIANGLE_STRIP,
        7 | 17 => return no("rectangle list has no Vulkan topology; needs rectangle expansion"),
        9 => return no("patch list is not admitted (needs tessellation state)"),
        10..=13 => return no("adjacency topologies are not admitted by the native path"),
        16 => return no("triangle list with w flags has no Vulkan topology"),
        18 => return no("line loop has no Vulkan topology"),
        19 | 20 => return no("quad list and quad strip have no Vulkan topology"),
        21 => return no("polygon has no Vulkan topology"),
        8 | 14 | 15 | 22..=63 => return no("primitive type is not defined by the hardware"),
        _ => return no("primitive type is wider than its 6 bit field"),
    })
}

// -------------------------------------------------------------- formats

pub(crate) fn color_format(fmt: u32, ntype: u32, swap: u32) -> Mapped<vk::Format> {
    crate::gpu::native_frame::images::format_table::color_target(fmt, ntype, swap).map_err(Unsupported)
}

pub(crate) fn depth_format(zfmt: u32, stencil: bool) -> Mapped<vk::Format> {
    crate::gpu::native_frame::images::format_table::depth_target(zfmt, stencil).map_err(Unsupported)
}

// ----------------------------------------------------- old-core faults

pub(crate) const T_BLEND_FACTOR: &str = "blend_factor";
pub(crate) const T_BLEND_OP: &str = "blend_op";
pub(crate) const T_COMPARE_OP: &str = "compare_op";
pub(crate) const T_STENCIL_OP: &str = "stencil_op";
pub(crate) const T_PRIMITIVE: &str = "primitive_topology";
pub(crate) const T_COLOR_FORMAT: &str = "color_format";
pub(crate) const T_DEPTH_FORMAT: &str = "depth_format";

/// Selector of a color format triple, for `old_core_fault`.
pub(crate) const fn color_selector(fmt: u32, ntype: u32, swap: u32) -> u32 {
    fmt | ntype << 8 | swap << 16
}

/// Selector of a depth format pair, for `old_core_fault`.
pub(crate) const fn depth_selector(zfmt: u32, stencil: bool) -> u32 {
    zfmt | (stencil as u32) << 2
}

/// How the old core's mapping of this selector is known to differ from the
/// native table, read from the old core's blend, compare, stencil, primitive
/// and format functions. `None` means it agrees, or the selector is outside
/// the table's domain. This text is for a witness_fault outcome only. It must
/// not feed any table.
pub(crate) fn old_core_fault(table: &str, sel: u32) -> Option<&'static str> {
    match table {
        T_BLEND_FACTOR => match sel {
            11 | 12 => Some("old core maps the BOTH_SRC_ALPHA selectors to ONE"),
            21..=31 => Some("old core maps an undefined factor selector to ONE"),
            _ => None,
        },
        T_BLEND_OP => match sel {
            5..=7 => Some("old core maps an undefined combine function to ADD"),
            _ => None,
        },
        // The old core masks the selector to 3 bits, which a 3 bit field
        // already is. No difference inside the domain.
        T_COMPARE_OP => None,
        T_STENCIL_OP => match sel {
            2 => Some("old core maps stencil op ONES to KEEP"),
            4 => Some("old core maps REPLACE_OP to REPLACE with the test reference, losing the separate replace reference"),
            10..=15 => Some("old core maps a stencil logic op to KEEP"),
            _ => None,
        },
        T_PRIMITIVE => match sel {
            7 | 17 => Some("old core maps the rectangle list to a triangle list and expands it elsewhere"),
            _ => None,
        },
        // Every admitted triple matches the old color table. Pairs the old
        // table lacks are also absent here.
        T_COLOR_FORMAT => None,
        T_DEPTH_FORMAT if sel < 8 => match (sel & 3, sel & 4 != 0) {
            (0, true) => Some("old core maps stencil only to D32_SFLOAT_S8_UINT"),
            (1, true) => Some("old core collapses 16 bit depth with stencil to D32_SFLOAT_S8_UINT"),
            (2, true) => Some("old core maps Z_24 with stencil to D32_SFLOAT_S8_UINT"),
            _ => None,
        },
        _ => None,
    }
}

// ------------------------------------------------------------ table sizes

/// One table's size, for the line `NPASS TABLES ...`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TableSize {
    pub name: &'static str,
    pub domain: u32,
    pub supported: u32,
    pub old_core_faults: u32,
}

impl TableSize {
    /// `NPASS TABLES table=<name> domain=<n> supported=<n> old_core_faults=<n>`
    pub(crate) fn line(&self) -> String {
        format!("NPASS TABLES table={} domain={} supported={} old_core_faults={}", self.name, self.domain, self.supported, self.old_core_faults)
    }
}

fn size_of(name: &'static str, domain: u32, ok: impl Fn(u32) -> bool) -> TableSize {
    let mut supported = 0;
    let mut faults = 0;
    for sel in 0..domain {
        supported += ok(sel) as u32;
        faults += old_core_fault(name, sel).is_some() as u32;
    }
    TableSize { name, domain, supported, old_core_faults: faults }

}

/// Domain size, supported count and old-core fault count of every table.
/// Domains: factor 32, op 8, compare 8, stencil op 16, primitive 64, color
/// format 32 formats x 8 number types x 4 swaps, depth 4 Z formats x 2 stencil
/// states.
pub(crate) fn table_sizes() -> [TableSize; 7] {
    let mut color = TableSize { name: T_COLOR_FORMAT, domain: 32 * 8 * 4, supported: 0, old_core_faults: 0 };
    for fmt in 0..32 {
        for ntype in 0..8 {
            for swap in 0..4 {
                color.supported += color_format(fmt, ntype, swap).is_ok() as u32;
                color.old_core_faults += old_core_fault(T_COLOR_FORMAT, color_selector(fmt, ntype, swap)).is_some() as u32;
            }
        }
    }
    [
        size_of(T_BLEND_FACTOR, 32, |s| blend_factor(s).is_ok()),
        size_of(T_BLEND_OP, 8, |s| blend_op(s).is_ok()),
        size_of(T_COMPARE_OP, 8, |s| compare_op(s).is_ok()),
        size_of(T_STENCIL_OP, 16, |s| stencil_op(s).is_ok()),
        size_of(T_PRIMITIVE, 64, |s| primitive_topology(s).is_ok()),
        color,
        size_of(T_DEPTH_FORMAT, 8, |s| depth_format(s & 3, s & 4 != 0).is_ok()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::Format as F;

    #[test]
    fn blend_factors_follow_the_public_enum() {
        let want = [
            (0, vk::BlendFactor::ZERO),
            (1, vk::BlendFactor::ONE),
            (2, vk::BlendFactor::SRC_COLOR),
            (3, vk::BlendFactor::ONE_MINUS_SRC_COLOR),
            (4, vk::BlendFactor::SRC_ALPHA),
            (5, vk::BlendFactor::ONE_MINUS_SRC_ALPHA),
            (6, vk::BlendFactor::DST_ALPHA),
            (7, vk::BlendFactor::ONE_MINUS_DST_ALPHA),
            (8, vk::BlendFactor::DST_COLOR),
            (9, vk::BlendFactor::ONE_MINUS_DST_COLOR),
            (10, vk::BlendFactor::SRC_ALPHA_SATURATE),
            (13, vk::BlendFactor::CONSTANT_COLOR),
            (14, vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR),
            (15, vk::BlendFactor::SRC1_COLOR),
            (16, vk::BlendFactor::ONE_MINUS_SRC1_COLOR),
            (17, vk::BlendFactor::SRC1_ALPHA),
            (18, vk::BlendFactor::ONE_MINUS_SRC1_ALPHA),
            (19, vk::BlendFactor::CONSTANT_ALPHA),
            (20, vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA),
        ];
        for (sel, f) in want {
            assert_eq!(blend_factor(sel), Ok(f), "selector {sel}");
        }
        for sel in [11, 12, 21, 31, 32, 1000] {
            assert!(blend_factor(sel).is_err(), "selector {sel}");
        }
    }

    #[test]
    fn blend_ops_follow_the_public_enum() {
        assert_eq!(blend_op(0), Ok(vk::BlendOp::ADD));
        assert_eq!(blend_op(1), Ok(vk::BlendOp::SUBTRACT));
        assert_eq!(blend_op(2), Ok(vk::BlendOp::MIN));
        assert_eq!(blend_op(3), Ok(vk::BlendOp::MAX));
        assert_eq!(blend_op(4), Ok(vk::BlendOp::REVERSE_SUBTRACT));
        for sel in 5..16 {
            assert!(blend_op(sel).is_err());
        }
    }

    #[test]
    fn blend_equation_separates_color_and_alpha() {
        // color: SRC_ALPHA, ADD, ONE_MINUS_SRC_ALPHA; alpha: ONE, MAX, ZERO; separate bit set.
        let c = 4 | 0 << 5 | 5 << 8 | 1 << 16 | 3 << 21 | 0 << 24 | 1 << 29;
        let e = blend_equation(c).unwrap();
        assert_eq!(e.src_color, vk::BlendFactor::SRC_ALPHA);
        assert_eq!(e.dst_color, vk::BlendFactor::ONE_MINUS_SRC_ALPHA);
        assert_eq!(e.color_op, vk::BlendOp::ADD);
        assert_eq!(e.src_alpha, vk::BlendFactor::ONE);
        assert_eq!(e.dst_alpha, vk::BlendFactor::ZERO);
        assert_eq!(e.alpha_op, vk::BlendOp::MAX);
        // Separate bit clear: alpha copies color, and junk alpha fields are not read.
        let c = 4 | 1 << 5 | 5 << 8 | 31 << 16 | 7 << 21;
        let e = blend_equation(c).unwrap();
        assert_eq!((e.src_alpha, e.dst_alpha, e.alpha_op), (e.src_color, e.dst_color, vk::BlendOp::SUBTRACT));
        // An undefined color factor is an error.
        assert!(blend_equation(21).is_err());
        assert!(blend_equation(11 << 8).is_err(), "BOTH_* in a destination field alone");
        // An undefined alpha factor is an error only when separate alpha is on.
        assert!(blend_equation(1 << 29 | 22 << 16).is_err());
        assert!(blend_equation(22 << 16).is_ok());
        // BOTH_* in a source field is a pair (covcb2b).
        assert!(blend_equation(11).is_ok());
        assert!(blend_equation(1 << 29 | 12 << 16).is_ok());
    }

    #[test]
    fn compare_ops_follow_the_public_enum() {
        use vk::CompareOp as C;
        let want = [C::NEVER, C::LESS, C::EQUAL, C::LESS_OR_EQUAL, C::GREATER, C::NOT_EQUAL, C::GREATER_OR_EQUAL, C::ALWAYS];
        for (sel, c) in want.iter().enumerate() {
            assert_eq!(compare_op(sel as u32), Ok(*c));
        }
        assert!(compare_op(8).is_err());
    }

    #[test]
    fn stencil_ops_follow_the_public_enum() {
        use vk::StencilOp as S;
        let ok = [
            (0, S::KEEP, ReplaceRef::None),
            (1, S::ZERO, ReplaceRef::None),
            (3, S::REPLACE, ReplaceRef::Test),
            (4, S::REPLACE, ReplaceRef::Op),
            (5, S::INCREMENT_AND_CLAMP, ReplaceRef::None),
            (6, S::DECREMENT_AND_CLAMP, ReplaceRef::None),
            (7, S::INVERT, ReplaceRef::None),
            (8, S::INCREMENT_AND_WRAP, ReplaceRef::None),
            (9, S::DECREMENT_AND_WRAP, ReplaceRef::None),
        ];
        for (sel, op, reference) in ok {
            assert_eq!(stencil_op(sel), Ok(StencilOpMap { op, reference }));
        }
        for sel in [2, 10, 11, 12, 13, 14, 15, 16] {
            assert!(stencil_op(sel).is_err(), "selector {sel}");
        }
        assert!(stencil_op(2).unwrap_err().0.contains("ONES"));
    }

    #[test]
    fn stencil_references_stay_distinct() {
        // Only the test reference needed.
        assert_eq!(stencil_reference(7, 9, &[ReplaceRef::Test, ReplaceRef::None]), Ok(7));
        // Only the replace reference needed.
        assert_eq!(stencil_reference(7, 9, &[ReplaceRef::Op]), Ok(9));
        // Both needed and equal.
        assert_eq!(stencil_reference(5, 5, &[ReplaceRef::Test, ReplaceRef::Op]), Ok(5));
        // Both needed and different: Vulkan cannot express it.
        assert!(stencil_reference(5, 6, &[ReplaceRef::Test, ReplaceRef::Op]).is_err());
        // Nothing needed: the test reference.
        assert_eq!(stencil_reference(3, 4, &[]), Ok(3));
    }

    #[test]
    fn primitive_topologies() {
        use vk::PrimitiveTopology as P;
        assert_eq!(primitive_topology(1), Ok(P::POINT_LIST));
        assert_eq!(primitive_topology(2), Ok(P::LINE_LIST));
        assert_eq!(primitive_topology(3), Ok(P::LINE_STRIP));
        assert_eq!(primitive_topology(4), Ok(P::TRIANGLE_LIST));
        assert_eq!(primitive_topology(5), Ok(P::TRIANGLE_FAN));
        assert_eq!(primitive_topology(6), Ok(P::TRIANGLE_STRIP));
        assert!(primitive_topology(7).unwrap_err().0.contains("rectangle"));
        assert!(primitive_topology(17).unwrap_err().0.contains("rectangle"));
        for sel in [0, 8, 9, 10, 13, 14, 16, 18, 19, 20, 21, 22, 63, 64] {
            assert!(primitive_topology(sel).is_err(), "selector {sel}");
        }
    }

    #[test]
    fn color_formats() {
        assert_eq!(color_format(10, 0, 0), Ok(F::R8G8B8A8_UNORM));
        assert_eq!(color_format(10, 6, 0), Ok(F::R8G8B8A8_SRGB));
        assert_eq!(color_format(10, 0, 1), Ok(F::B8G8R8A8_UNORM));
        assert_eq!(color_format(10, 6, 1), Ok(F::B8G8R8A8_SRGB));
        assert_eq!(color_format(9, 0, 1), Ok(F::A2R10G10B10_UNORM_PACK32));
        assert_eq!(color_format(6, 7, 0), Ok(F::B10G11R11_UFLOAT_PACK32));
        assert_eq!(color_format(12, 7, 0), Ok(F::R16G16B16A16_SFLOAT));
        assert_eq!(color_format(16, 0, 0), Ok(F::B5G6R5_UNORM_PACK16));
        // Unknown pairs, unadmitted swaps, and values outside the fields.
        assert!(color_format(10, 7, 0).is_err());
        assert!(color_format(8, 0, 0).is_err());
        assert!(color_format(0, 0, 0).is_err());
        // covcb2t: the swapped SNORM form of 8_8_8_8 is B8G8R8A8_SNORM; covcb2t2r: the reversed byte orders have no Vulkan format, so they are the
        // plain format of the bytes (the pixel stage's second form permutes its channels, `ColorPlan::swz`).
        assert_eq!(color_format(10, 1, 1), Ok(F::B8G8R8A8_SNORM));
        assert_eq!(color_format(10, 0, 2), Ok(F::R8G8B8A8_UNORM));
        assert_eq!(color_format(10, 0, 3), Ok(F::R8G8B8A8_UNORM));
        assert!(color_format(1, 0, 1).is_err());
        assert!(color_format(32, 0, 0).is_err());
        assert!(color_format(10, 8, 0).is_err());
        assert!(color_format(10, 0, 4).is_err());
    }

    #[test]
    fn depth_formats_keep_stencil_distinct() {
        assert!(depth_format(0, false).is_err());
        assert_eq!(depth_format(0, true), Ok(F::S8_UINT));
        assert_eq!(depth_format(1, false), Ok(F::D16_UNORM));
        assert_eq!(depth_format(1, true), Ok(F::D16_UNORM_S8_UINT));
        assert!(depth_format(2, false).is_err());
        assert!(depth_format(2, true).is_err());
        assert_eq!(depth_format(3, false), Ok(F::D32_SFLOAT));
        assert_eq!(depth_format(3, true), Ok(F::D32_SFLOAT_S8_UINT));
        assert!(depth_format(4, false).is_err());
    }

    #[test]
    fn old_core_faults_are_named_and_agreeing_entries_are_none() {
        assert!(old_core_fault(T_BLEND_FACTOR, 11).unwrap().contains("ONE"));
        assert!(old_core_fault(T_BLEND_FACTOR, 25).unwrap().contains("ONE"));
        assert_eq!(old_core_fault(T_BLEND_FACTOR, 4), None);
        assert_eq!(old_core_fault(T_BLEND_FACTOR, 20), None);
        assert!(old_core_fault(T_BLEND_OP, 6).unwrap().contains("ADD"));
        assert_eq!(old_core_fault(T_BLEND_OP, 4), None);
        assert_eq!(old_core_fault(T_COMPARE_OP, 3), None);
        assert!(old_core_fault(T_STENCIL_OP, 2).unwrap().contains("KEEP"));
        assert!(old_core_fault(T_STENCIL_OP, 4).unwrap().contains("REPLACE"));
        assert!(old_core_fault(T_STENCIL_OP, 12).unwrap().contains("KEEP"));
        assert_eq!(old_core_fault(T_STENCIL_OP, 3), None);
        assert_eq!(old_core_fault(T_STENCIL_OP, 7), None);
        assert!(old_core_fault(T_PRIMITIVE, 17).is_some());
        assert!(old_core_fault(T_PRIMITIVE, 7).is_some());
        assert_eq!(old_core_fault(T_PRIMITIVE, 4), None);
        assert_eq!(old_core_fault(T_COLOR_FORMAT, color_selector(10, 0, 0)), None);
        assert!(old_core_fault(T_DEPTH_FORMAT, depth_selector(1, true)).unwrap().contains("D32_SFLOAT_S8_UINT"));
        assert!(old_core_fault(T_DEPTH_FORMAT, depth_selector(0, true)).is_some());
        assert!(old_core_fault(T_DEPTH_FORMAT, depth_selector(3, true)).is_none());
        assert_eq!(old_core_fault(T_DEPTH_FORMAT, depth_selector(1, false)), None);
        assert_eq!(old_core_fault("no_such_table", 0), None);
    }

    #[test]
    fn table_size_numbers() {
        let t = table_sizes();
        let row = |n: &str| *t.iter().find(|r| r.name == n).unwrap();
        let want = [
            (T_BLEND_FACTOR, 32, 19, 13),
            (T_BLEND_OP, 8, 5, 3),
            (T_COMPARE_OP, 8, 8, 0),
            (T_STENCIL_OP, 16, 9, 8),
            (T_PRIMITIVE, 64, 6, 2),
            (T_COLOR_FORMAT, 1024, 145, 0),
            (T_DEPTH_FORMAT, 8, 5, 3),
        ];
        for (name, domain, supported, faults) in want {
            let r = row(name);
            assert_eq!((r.domain, r.supported, r.old_core_faults), (domain, supported, faults), "{name}");
        }
        assert_eq!(row(T_STENCIL_OP).line(), "NPASS TABLES table=stencil_op domain=16 supported=9 old_core_faults=8");
    }

    // ---- covcb: colour targets and blend state (CB_BLENDn_CONTROL, CB_COLORn_ATTRIB.FORCE_DST_ALPHA_1) ----

    /// Every selector of the four 5-bit blend factor fields (0 to 31 and beyond the field) and of both 3-bit combine fields (0 to 7 and beyond):
    /// Mesa `gfx103.json` enum BlendOp names 0 to 20 and CombFunc names 0 to 4. 11 and 12 (BLEND_BOTH_SRC_ALPHA, BLEND_BOTH_INV_SRC_ALPHA) in a
    /// SOURCE field are the D3D9 factor pair and the destination field is then not read (covcb2b, `blend_factor_pair`); in a destination field
    /// alone they stay refused; 21 to 31 and 5 to 7 are no name. The eight blend words the saves write all map, field for field.
    #[test]
    fn covcb_blend_every_selector() {
        use vk::BlendFactor as B;
        let named = |sel: u32| match sel {
            0..=10 | 13..=20 => true,
            _ => false,
        };
        for sel in 0..64u32 {
            assert_eq!(blend_factor(sel).is_ok(), named(sel), "factor selector {sel}");
        }
        for sel in 0..16u32 {
            assert_eq!(blend_op(sel).is_ok(), sel <= 4, "combine selector {sel}");
        }
        // Each field is read through its own bit range: a refused selector in any of the four factor fields and both combine fields refuses
        // the whole word (alpha fields only with SEPARATE_ALPHA_BLEND, bit 29).
        for sel in 0..32u32 {
            for (shift, alpha) in [(0, false), (8, false), (16, true), (24, true)] {
                for sep in [0u32, 1] {
                    let control = (sel << shift) | (sep << 29);
                    let read = !alpha || sep == 1;
                    // The other factor fields hold ZERO (selector 0), the combine fields ADD. 11 and 12 are a pair in a source field only.
                    let src_field = shift == 0 || shift == 16;
                    let ok = named(sel) || (src_field && (sel == 11 || sel == 12));
                    assert_eq!(blend_equation(control).is_ok(), !read || ok, "selector {sel} at bit {shift}, separate alpha {sep}");
                }
            }
        }
        for sel in 0..8u32 {
            for (shift, alpha) in [(5, false), (21, true)] {
                for sep in [0u32, 1] {
                    let control = (sel << shift) | (sep << 29);
                    let read = !alpha || sep == 1;
                    assert_eq!(blend_equation(control).is_ok(), !read || sel <= 4, "combine {sel} at bit {shift}, separate alpha {sep}");
                }
            }
        }
        // The game's words (coverage regvals): COLOR/ALPHA SRC {1,4}, DST {0,1,4,5}, COMB {0,3}, SEPARATE_ALPHA 1.
        let factor = |sel: u32| match sel { 0 => B::ZERO, 1 => B::ONE, 4 => B::SRC_ALPHA, 5 => B::ONE_MINUS_SRC_ALPHA, _ => unreachable!() };
        let op = |sel: u32| if sel == 0 { vk::BlendOp::ADD } else { vk::BlendOp::MAX };
        let mut words = 0;
        for cs in [1u32, 4] { for cd in [0u32, 1, 4, 5] { for cc in [0u32, 3] {
            for a_s in [1u32, 4] { for ad in [0u32, 1, 4, 5] { for ac in [0u32, 3] {
                let control = cs | (cc << 5) | (cd << 8) | (a_s << 16) | (ac << 21) | (ad << 24) | (1 << 29) | (1 << 30);
                let e = blend_equation(control).unwrap();
                assert_eq!(e, BlendEquation { src_color: factor(cs), dst_color: factor(cd), color_op: op(cc), src_alpha: factor(a_s), dst_alpha: factor(ad), alpha_op: op(ac) }, "{control:#x}");
                words += 1;
            } } }
        } } }
        assert_eq!(words, 2 * 4 * 2 * 2 * 4 * 2);
        // covcb2b: BOTH_* in a SOURCE field gives the pair for every value of the destination field (0 to 31, read or not); the old table
        // (no 11 or 12 in any field) is unchanged for every word without 11 or 12 in the fields it reads.
        for dst in 0..32u32 {
            for (sel, pair) in [(11u32, (B::SRC_ALPHA, B::ONE_MINUS_SRC_ALPHA)), (12, (B::ONE_MINUS_SRC_ALPHA, B::SRC_ALPHA))] {
                let e = blend_equation(sel | (dst << 8)).unwrap();
                assert_eq!((e.src_color, e.dst_color, e.src_alpha, e.dst_alpha), (pair.0, pair.1, pair.0, pair.1), "{sel} dst {dst}");
                let e = blend_equation(1 | (3 << 8) | (1 << 29) | (sel << 16) | (dst << 24)).unwrap();
                assert_eq!((e.src_color, e.dst_color, e.src_alpha, e.dst_alpha), (B::ONE, B::ONE_MINUS_SRC_COLOR, pair.0, pair.1), "alpha {sel} dst {dst}");
            }
        }
        // BOTH_* only in a destination field, and BOTH_* with a source field that is not BOTH_*, refuse by name.
        for sel in [11u32, 12] {
            assert!(blend_equation(4 | (sel << 8)).is_err());
            assert!(blend_equation(4 | (1 << 29) | (sel << 24)).is_err());
            assert!(blend_equation(11 | (sel << 8)).is_ok());
        }
        // SEPARATE_ALPHA_BLEND clear: the alpha equation is the colour one, whatever the alpha fields hold.
        let e = blend_equation(4 | (3 << 5) | (5 << 8) | (31 << 16) | (7 << 21) | (31 << 24)).unwrap();
        assert_eq!((e.src_alpha, e.dst_alpha, e.alpha_op), (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::MAX));
    }

    /// One channel of the Vulkan blend equation (Vulkan, Framebuffer, "Blend Factors" and "Blend Operations" tables, the oracle of the forced
    /// destination alpha): `s` the first source, `d` the destination as the blender sees it, `s1` the second source, `c` the constants, all
    /// R, G, B, A; `channel` 0 to 2 an RGB component, 3 alpha.
    fn eval_channel(f: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp), channel: usize, s: [f64; 4], d: [f64; 4], s1: [f64; 4], c: [f64; 4]) -> f64 {
        use vk::BlendFactor as B;
        let factor = |f: B| -> f64 {
            let rgb = channel < 3;
            match f {
                B::ZERO => 0.0,
                B::ONE => 1.0,
                B::SRC_COLOR => s[channel],
                B::ONE_MINUS_SRC_COLOR => 1.0 - s[channel],
                B::DST_COLOR => d[channel],
                B::ONE_MINUS_DST_COLOR => 1.0 - d[channel],
                B::SRC_ALPHA => s[3],
                B::ONE_MINUS_SRC_ALPHA => 1.0 - s[3],
                B::DST_ALPHA => d[3],
                B::ONE_MINUS_DST_ALPHA => 1.0 - d[3],
                B::CONSTANT_COLOR => c[channel],
                B::ONE_MINUS_CONSTANT_COLOR => 1.0 - c[channel],
                B::CONSTANT_ALPHA => c[3],
                B::ONE_MINUS_CONSTANT_ALPHA => 1.0 - c[3],
                B::SRC_ALPHA_SATURATE => if rgb { s[3].min(1.0 - d[3]) } else { 1.0 },
                B::SRC1_COLOR => s1[channel],
                B::ONE_MINUS_SRC1_COLOR => 1.0 - s1[channel],
                B::SRC1_ALPHA => s1[3],
                B::ONE_MINUS_SRC1_ALPHA => 1.0 - s1[3],
                other => panic!("{other:?}"),
            }
        };
        let (sf, df) = (factor(f.0), factor(f.1));
        match f.2 {
            vk::BlendOp::ADD => s[channel] * sf + d[channel] * df,
            vk::BlendOp::SUBTRACT => s[channel] * sf - d[channel] * df,
            vk::BlendOp::REVERSE_SUBTRACT => d[channel] * df - s[channel] * sf,
            vk::BlendOp::MIN => s[channel].min(d[channel]),
            vk::BlendOp::MAX => s[channel].max(d[channel]),
            other => panic!("{other:?}"),
        }
    }

    /// covcb2b: BLEND_OPT_DONT_RD_DST and BLEND_OPT_DISCARD_PIXEL 0 to 7 (`blend_opt_holds`), every field value, every factor pair (the 19 named
    /// factors each side), every combine function, blend on and off, a logic op, the write masks RGB, A and RGBA and three blend constant sets. The
    /// rule never holds where a numeric oracle (the Vulkan blend equations with clamping to [0,1]; sources that meet the condition, destinations over
    /// a grid, the second source over a grid) finds a result the hint would change, and holds on the hand cases that a game would use.
    #[test]
    fn covcb2b_blend_opt_every_value() {
        use vk::BlendFactor as B;
        use vk::BlendOp as O;
        let factors = [B::ZERO, B::ONE, B::SRC_COLOR, B::ONE_MINUS_SRC_COLOR, B::SRC_ALPHA, B::ONE_MINUS_SRC_ALPHA, B::DST_ALPHA, B::ONE_MINUS_DST_ALPHA,
            B::DST_COLOR, B::ONE_MINUS_DST_COLOR, B::SRC_ALPHA_SATURATE, B::CONSTANT_COLOR, B::ONE_MINUS_CONSTANT_COLOR, B::SRC1_COLOR,
            B::ONE_MINUS_SRC1_COLOR, B::SRC1_ALPHA, B::ONE_MINUS_SRC1_ALPHA, B::CONSTANT_ALPHA, B::ONE_MINUS_CONSTANT_ALPHA];
        assert_eq!(factors.len(), 19);
        let ops = [O::ADD, O::SUBTRACT, O::REVERSE_SUBTRACT, O::MIN, O::MAX];
        let grid = [0.0f32, 0.25, 0.75, 1.0];
        let third = [0.0f32, 0.5, 1.0];
        let const_sets: [[u32; 4]; 3] = [[0; 4], [1f32.to_bits(); 4], [0.3f32.to_bits(), (-0.0f32).to_bits(), 2f32.to_bits(), 1f32.to_bits()]];
        let clamp = |x: f32| x.clamp(0.0, 1.0);
        // The result of channel `chan` (0 to 2 colour, 3 alpha) of equation `e` for one source, second source, destination and constants.
        let result = |e: BlendEquation, chan: usize, s: [f32; 4], s1: [f32; 4], d: [f32; 4], k: [f32; 4]| -> f32 {
            let (fs, fd, op) = if chan == 3 { (e.src_alpha, e.dst_alpha, e.alpha_op) } else { (e.src_color, e.dst_color, e.color_op) };
            let factor = |f: B| -> f32 {
                clamp(match f {
                    B::ZERO => 0.0, B::ONE => 1.0,
                    B::SRC_COLOR => s[chan], B::ONE_MINUS_SRC_COLOR => 1.0 - s[chan],
                    B::SRC_ALPHA => s[3], B::ONE_MINUS_SRC_ALPHA => 1.0 - s[3],
                    B::DST_COLOR => d[chan], B::ONE_MINUS_DST_COLOR => 1.0 - d[chan],
                    B::DST_ALPHA => d[3], B::ONE_MINUS_DST_ALPHA => 1.0 - d[3],
                    B::SRC_ALPHA_SATURATE => if chan == 3 { 1.0 } else { s[3].min(1.0 - d[3]) },
                    B::CONSTANT_COLOR => k[chan], B::ONE_MINUS_CONSTANT_COLOR => 1.0 - k[chan],
                    B::CONSTANT_ALPHA => k[3], B::ONE_MINUS_CONSTANT_ALPHA => 1.0 - k[3],
                    B::SRC1_COLOR => s1[chan], B::ONE_MINUS_SRC1_COLOR => 1.0 - s1[chan],
                    B::SRC1_ALPHA => s1[3], B::ONE_MINUS_SRC1_ALPHA => 1.0 - s1[3],
                    _ => unreachable!(),
                })
            };
            let (sv, dv) = (clamp(s[chan]), clamp(d[chan]));
            clamp(match op {
                O::ADD => sv * factor(fs) + dv * factor(fd),
                O::SUBTRACT => sv * factor(fs) - dv * factor(fd),
                O::REVERSE_SUBTRACT => dv * factor(fd) - sv * factor(fs),
                O::MIN => sv.min(dv),
                _ => sv.max(dv),
            })
        };
        // Whether the hint is consistent by the oracle: for every source meeting `opt`, every written channel's result under the hint is the full blend's.
        let oracle = |discard: bool, opt: u32, e: BlendEquation, constants: [u32; 4], mask: u8| -> bool {
            let k = constants.map(|b| f32::from_bits(b));
            let mut srcs = Vec::new();
            for &x in &third { for &y in &third {
                let (rgb, a) = match opt {
                    2 => (x, 0.0), 3 => (0.0, y), 4 => (0.0, 0.0), 5 => (x, 1.0), 6 => (1.0, y), _ => (1.0, 1.0),
                };
                srcs.push([rgb, rgb, rgb, a]);
            } }
            for s in srcs { for &s1c in &third { for &s1a in &third {
                let s1 = [s1c, s1c, s1c, s1a];
                for &dc in &grid { for &da in &grid {
                    let d = [dc, dc, dc, da];
                    for chan in (0..4).filter(|c| mask >> c & 1 != 0) {
                        let r = result(e, chan, s, s1, d, k);
                        if discard {
                            if r != d[chan] { return false; }
                        } else {
                            // Not reading the destination: the result does not move with it.
                            for &dc2 in &grid { for &da2 in &grid {
                                if result(e, chan, s, s1, [dc2, dc2, dc2, da2], k) != r { return false; }
                            } }
                        }
                    }
                } }
            } } }
            true
        };
        let (mut holds, mut cases) = (0usize, 0usize);
        for &fs in &factors { for &fd in &factors { for &op in &ops {
            let e = BlendEquation { src_color: fs, dst_color: fd, color_op: op, src_alpha: fs, dst_alpha: fd, alpha_op: op };
            for mask in [7u8, 8, 15] { for constants in const_sets {
                for discard in [false, true] { for opt in 0..8u32 {
                    cases += 1;
                    let got = blend_opt_holds(discard, opt, Some(e), false, constants, mask);
                    if opt < 2 {
                        assert!(got, "value {opt} must change nothing");
                        // Blend off and a logic op change nothing for these values either.
                        assert!(blend_opt_holds(discard, opt, None, true, constants, mask));
                        continue;
                    }
                    // Blend off (the result is the source) and an active logic op never hold.
                    assert!(!blend_opt_holds(discard, opt, None, false, constants, mask));
                    assert!(!blend_opt_holds(discard, opt, Some(e), true, constants, mask));
                    if got {
                        holds += 1;
                        assert!(oracle(discard, opt, e, constants, mask), "discard {discard} opt {opt} {fs:?} {fd:?} {op:?} mask {mask:#x} constants {constants:x?}");
                    }
                } }
            } }
        } } }
        // The rule holds somewhere (it is no blanket refusal) and was judged on every case (19 x 19 x 5 x 3 x 3 x 2 x 8).
        assert_eq!(cases, 19 * 19 * 5 * 3 * 3 * 2 * 8);
        assert!(holds > 1000, "{holds}");
        // The hand cases: source over destination (SRC_ALPHA, ONE_MINUS_SRC_ALPHA, ADD) beside both alpha conditions.
        let over = BlendEquation { src_color: B::SRC_ALPHA, dst_color: B::ONE_MINUS_SRC_ALPHA, color_op: O::ADD, src_alpha: B::SRC_ALPHA, dst_alpha: B::ONE_MINUS_SRC_ALPHA, alpha_op: O::ADD };
        let z = [0u32; 4];
        assert!(blend_opt_holds(true, 2, Some(over), false, z, 15), "DISCARD_PIXEL if A is 0: nothing is written");
        assert!(blend_opt_holds(false, 5, Some(over), false, z, 15), "DONT_RD_DST if A is 1: the destination weighs 0");
        assert!(!blend_opt_holds(false, 2, Some(over), false, z, 15), "DONT_RD_DST if A is 0 would drop a destination that weighs 1");
        assert!(!blend_opt_holds(true, 5, Some(over), false, z, 15), "DISCARD_PIXEL if A is 1 would drop a pixel that is written");
        // Values above the field's 3 bits are no value.
        assert!(!blend_opt_holds(false, 8, Some(over), false, z, 15));
    }

    /// FORCE_DST_ALPHA_1 (CB_COLORn_ATTRIB bit 17), every blend factor the table maps x every combine function x each attachment kind x the alpha
    /// channel written or not. A result the function returns is the PS5's blend with the destination alpha read as 1 (the oracle evaluates the
    /// Vulkan equation of the original with A_d = 1 and of the result with the attachment's stored alpha at several values, and the two
    /// agree in every written channel); a format with no A component is returned as it came (Vulkan reads A_d = 1 there already); every refusal is
    /// one of the three named forms. Must-change-nothing: the original equation comes back unchanged for a format without alpha, for the
    /// colour equation when only the alpha equation is affected, and for the alpha equation when alpha is not written.
    #[test]
    fn covcb_force_dst_alpha_every_factor_op_format() {
        use vk::BlendFactor as B;
        use vk::BlendOp as O;
        let factors: Vec<B> = (0..32).filter_map(|sel| blend_factor(sel).ok()).collect();
        assert_eq!(factors.len(), 19);
        let ops: Vec<O> = (0..8).filter_map(|sel| blend_op(sel).ok()).collect();
        assert_eq!(ops.len(), 5);
        // (format, clamp to [lo, hi] or none).
        let alpha_formats = [
            (F::R8G8B8A8_UNORM, Some((0.0, 1.0))), (F::R8G8B8A8_SRGB, Some((0.0, 1.0))), (F::R16G16B16A16_UNORM, Some((0.0, 1.0))),
            (F::A2B10G10R10_UNORM_PACK32, Some((0.0, 1.0))), (F::R8G8B8A8_SNORM, Some((-1.0, 1.0))),
            (F::R16G16B16A16_SFLOAT, None), (F::R32G32B32A32_SFLOAT, None),
        ];
        let plain_formats = [F::R8_UNORM, F::R8G8_UNORM, F::R16G16_SFLOAT, F::B10G11R11_UFLOAT_PACK32, F::E5B9G9R9_UFLOAT_PACK32, F::B5G6R5_UNORM_PACK16, F::R32_SFLOAT];
        // The equations: the colour channel under test with a benign alpha equation, and the alpha channel under test with a benign colour one.
        let mut equations = Vec::new();
        for &sf in &factors { for &df in &factors { for &op in &ops {
            equations.push(BlendEquation { src_color: sf, dst_color: df, color_op: op, src_alpha: B::ZERO, dst_alpha: B::ZERO, alpha_op: O::ADD });
            equations.push(BlendEquation { src_color: B::ZERO, dst_color: B::ZERO, color_op: O::ADD, src_alpha: sf, dst_alpha: df, alpha_op: op });
        } } }
        assert_eq!(equations.len(), 19 * 19 * 5 * 2);
        // A format with no alpha: the equation is Vulkan's own, whatever it holds.
        for format in plain_formats {
            for &e in &equations {
                for written in [false, true] {
                    assert_eq!(force_dst_alpha_one(e, format, written), Ok(e), "{format:?}");
                }
            }
        }
        let src = [0.0, 0.75];
        let dst = [0.5, 1.0];
        let stored = [0.0, 0.3, 1.0];
        let (mut ok, mut refused) = (0u32, 0u32);
        for (format, clamp) in alpha_formats {
            for &e in &equations {
                for written in [false, true] {
                    let float = clamp.is_none();
                    let unit = clamp == Some((0.0, 1.0));
                    let got = force_dst_alpha_one(e, format, written);
                    let Ok(out) = got else {
                        refused += 1;
                        // The refusal is one of the forms no Vulkan equation reproduces: SRC_ALPHA_SATURATE as a colour factor beside a source that is
                        // not clamped to [0,1]; an alpha equation (alpha written) that adds the stored destination alpha; MIN on such an attachment;
                        // MAX on any.
                        let sat = |f: B| f == B::SRC_ALPHA_SATURATE;
                        let colour_cause = !matches!(e.color_op, O::MIN | O::MAX) && (sat(e.src_color) || sat(e.dst_color)) && !unit;
                        let alpha_cause = written && match e.alpha_op {
                            O::MAX => true,
                            O::MIN => !unit,
                            _ => {
                                let forced_dst = match e.dst_alpha { B::DST_ALPHA | B::DST_COLOR => B::ONE, B::ONE_MINUS_DST_ALPHA | B::ONE_MINUS_DST_COLOR => B::ZERO, f => f };
                                forced_dst != B::ZERO
                            }
                        };
                        assert!(colour_cause || alpha_cause, "{format:?} {e:?} written {written}: refused with no cause");
                        continue;
                    };
                    ok += 1;
                    for &s_a in &src { for &d_rgb in &dst { for &stored_a in &stored { for &cc in &[0.0, 0.6] {
                        let s = [s_a, 1.0 - s_a, 0.5, s_a];
                        let s1 = [0.3, 0.9, s_a, 0.2];
                        let c = [cc, 1.0 - cc, 0.25, cc];
                        // Floating-point attachments carry values outside [0,1]; a signed one [-1,1].
                        let (s, d_scale) = if float { ([s[0] * 1.5, s[1], -0.5 * s[2], s[3] * 1.5], 1.5) } else if clamp == Some((-1.0, 1.0)) { ([-s[0], s[1], -s[2], -s[3]], 1.0) } else { (s, 1.0) };
                        let d_true = [d_rgb * d_scale, 1.0 - d_rgb, 0.5 * d_rgb, stored_a];
                        let d_seen = [d_true[0], d_true[1], d_true[2], 1.0];
                        let clampit = |v: f64| clamp.map_or(v, |(lo, hi)| v.clamp(lo, hi));
                        // RGB channels are always checked; alpha only where it is written.
                        for channel in 0..4 {
                            if channel == 3 && !written { continue; }
                            let want = clampit(eval_channel(
                                if channel < 3 { (e.src_color, e.dst_color, e.color_op) } else { (e.src_alpha, e.dst_alpha, e.alpha_op) },
                                channel, s, d_seen, s1, c));
                            let have = clampit(eval_channel(
                                if channel < 3 { (out.src_color, out.dst_color, out.color_op) } else { (out.src_alpha, out.dst_alpha, out.alpha_op) },
                                channel, s, d_true, s1, c));
                            assert!((want - have).abs() < 1e-9, "{format:?} {e:?} -> {out:?} channel {channel} written {written}: {want} vs {have}");
                        }
                    } } } }
                    // The equation the draw does not read comes back as it was.
                    if !written {
                        assert_eq!((out.src_alpha, out.dst_alpha, out.alpha_op), (e.src_alpha, e.dst_alpha, e.alpha_op));
                    }
                }
            }
        }
        assert!(ok > 0 && refused > 0);
        // The forms that are plain: the usual premultiplied-alpha and additive blends keep their meaning on an attachment with alpha.
        let over = BlendEquation { src_color: B::ONE, dst_color: B::ONE_MINUS_SRC_ALPHA, color_op: O::ADD, src_alpha: B::ONE, dst_alpha: B::ONE_MINUS_SRC_ALPHA, alpha_op: O::ADD };
        assert_eq!(force_dst_alpha_one(over, F::R8G8B8A8_UNORM, false), Ok(over));
        assert!(force_dst_alpha_one(over, F::R8G8B8A8_UNORM, true).is_err(), "the stored alpha is read by the alpha term");
        let dst_alpha = BlendEquation { src_color: B::DST_ALPHA, dst_color: B::ONE_MINUS_DST_ALPHA, color_op: O::ADD, src_alpha: B::ZERO, dst_alpha: B::ZERO, alpha_op: O::ADD };
        let forced = force_dst_alpha_one(dst_alpha, F::R8G8B8A8_UNORM, true).unwrap();
        assert_eq!((forced.src_color, forced.dst_color), (B::ONE, B::ZERO));
    }

    /// The exported colour of a fold (`rdna::translate::AlphaFold`) as the translator writes it (`mem::fold_alpha`), over f64: the reference of what the
    /// fold form emits, in the same order of operations, and the carry (the second source it makes: the clamped colour and alpha before the fold) if the
    /// fold has one. `sec` is the program's second export.
    fn fold_export(fold: &rdna::translate::AlphaFold, s: [f64; 4], sec: [f64; 4]) -> ([f64; 4], Option<[f64; 4]>) {
        use rdna::translate::{FoldOp, FoldRgb};
        let range = match fold.clamp { 0 => (f64::MIN, f64::MAX), 1 => (0.0, 1.0), _ => (-1.0, 1.0) };
        let clampit = |v: f64| if fold.clamp == 0 { v } else if v.is_nan() { 0.0 } else { v.clamp(range.0, range.1) };
        let a = clampit(s[3]);
        let a1 = clampit(sec[3]);
        let pre = [clampit(s[0]), clampit(s[1]), clampit(s[2])];
        let mut out = s;
        let mul: Option<[f64; 3]> = if fold.rgb_saturate {
            Some([a.min(0.0); 3])
        } else {
            match fold.rgb_mul {
                FoldRgb::None => None,
                FoldRgb::SrcAlpha => Some([a; 3]),
                FoldRgb::OneMinusSrcAlpha => Some([1.0 - a; 3]),
                FoldRgb::Src1Color => Some([clampit(sec[0]), clampit(sec[1]), clampit(sec[2])]),
                FoldRgb::OneMinusSrc1Color => Some([1.0 - clampit(sec[0]), 1.0 - clampit(sec[1]), 1.0 - clampit(sec[2])]),
                FoldRgb::Src1Alpha => Some([a1; 3]),
                FoldRgb::OneMinusSrc1Alpha => Some([1.0 - a1; 3]),
            }
        };
        if let Some(m) = mul {
            for k in 0..3 { out[k] = pre[k] * m[k]; }
        }
        let factor = |k: rdna::translate::FoldFactor| f64::from(f32::from_bits(k.constant)) + f64::from(f32::from_bits(k.slope)) * a + f64::from(f32::from_bits(k.second)) * a1;
        out[3] = match fold.op {
            FoldOp::Pass => s[3],
            FoldOp::Min => a.min(1.0),
            FoldOp::Max => a.max(1.0),
            FoldOp::Add => a * factor(fold.src) + factor(fold.dst),
            FoldOp::Subtract => a * factor(fold.src) - factor(fold.dst),
            FoldOp::ReverseSubtract => factor(fold.dst) - a * factor(fold.src),
        };
        (out, fold.carry.then_some([pre[0], pre[1], pre[2], a]))
    }

    /// covcb2b2: FORCE_DST_ALPHA_1 where an equation alone is not the console's result (`force_dst_alpha_fold`), every blend factor x every combine
    /// function x UNORM, sRGB, SNORM and floating-point attachments with an A component x the alpha channel written or not x blend constants
    /// (including ones outside [0,1]). A result with no fold is `force_dst_alpha_one`'s. A result with a fold is checked numerically: the Vulkan
    /// equation it returns, run on the colour the fold form exports (`fold_export`) against a stored destination alpha of 0, 0.3 and 1, gives in
    /// every written channel the console's result, the original equation with the destination alpha read as 1. A refusal has one of the named
    /// causes, and a case with none of them is not refused. Must-change-nothing: a case `force_dst_alpha_one` serves comes back with no fold.
    #[test]
    fn covcb2b2_force_dst_alpha_fold_every_equation() {
        use rdna::translate::FoldOp;
        use vk::BlendFactor as B;
        use vk::BlendOp as O;
        let factors: Vec<B> = (0..32).filter_map(|sel| blend_factor(sel).ok()).collect();
        let ops: Vec<O> = (0..8).filter_map(|sel| blend_op(sel).ok()).collect();
        assert_eq!((factors.len(), ops.len()), (19, 5));
        let alpha_formats = [
            (F::R8G8B8A8_UNORM, Some((0.0, 1.0))), (F::R8G8B8A8_SRGB, Some((0.0, 1.0))), (F::R16G16B16A16_UNORM, Some((0.0, 1.0))),
            (F::R8G8B8A8_SNORM, Some((-1.0, 1.0))), (F::R16G16B16A16_SFLOAT, None), (F::R32G32B32A32_SFLOAT, None),
        ];
        let mut equations = Vec::new();
        for &sf in &factors { for &df in &factors { for &op in &ops {
            equations.push(BlendEquation { src_color: sf, dst_color: df, color_op: op, src_alpha: B::ZERO, dst_alpha: B::ZERO, alpha_op: O::ADD });
            equations.push(BlendEquation { src_color: B::ZERO, dst_color: B::ZERO, color_op: O::ADD, src_alpha: sf, dst_alpha: df, alpha_op: op });
        } } }
        let second = |f: B| matches!(f, B::SRC1_COLOR | B::ONE_MINUS_SRC1_COLOR | B::SRC1_ALPHA | B::ONE_MINUS_SRC1_ALPHA);
        let const_sets: [[u32; 4]; 3] = [[0; 4], [0.6f32.to_bits(); 4], [1.7f32.to_bits(); 4]];
        let (mut folded, mut refused, mut served) = (0u32, 0u32, 0u32);
        let (mut no_fold, mut carried, mut premultiplied, mut second_read, mut checked) = (0u32, 0u32, 0u32, 0u32, 0u32);
        // The numeric oracle: the Vulkan equation `out`, run on the colour the fold form exports (`fold_export`) against a stored destination alpha of 0,
        // 0.3 and 1, gives in every written channel the console's result, the original equation `e` with the destination alpha read as 1 (and the
        // program's own second export `sec`, the carry where the fold makes one).
        let check = |e: &BlendEquation, out: &BlendEquation, fold: Option<&rdna::translate::AlphaFold>, written: bool, constants: [u32; 4],
                     clamp: Option<(f64, f64)>, checked: &mut u32| {
            let k = |bits: u32| f64::from(f32::from_bits(bits));
            let clampit = |v: f64| clamp.map_or(v, |(lo, hi)| if v.is_nan() { 0.0 } else { v.clamp(lo, hi) });
            for s_a in [0.0, 0.75, -0.5, 1.5, f64::NAN] {
                for cc in [0.0, 0.6, 1.7] {
                    if k(constants[3]) != cc { continue; }
                    for stored_a in [0.0, 0.3, 1.0] {
                        for sec in [[0.3, 0.9, 0.1, 0.2], [0.7, 0.2, 1.4, 0.9]] {
                            let s = [s_a, 0.8 - s_a * 0.5, 0.5, s_a];
                            let c = [cc, 1.0 - cc, 0.25, cc];
                            // Vulkan clamps the source, the destination and the blend factors' inputs, and the result, for a normalized attachment.
                            let (s_c, c_c, sec_c) = (s.map(clampit), c.map(clampit), sec.map(clampit));
                            let d_true = [0.4, 0.2, 0.7, stored_a];
                            let d_seen = [0.4, 0.2, 0.7, 1.0];
                            let (exported, carry) = match fold {
                                Some(f) => fold_export(f, s, sec),
                                None => (s, None),
                            };
                            // The second source of the draw: the carry the form makes, else the program's own.
                            let s1 = carry.unwrap_or(sec_c);
                            let exported_c = exported.map(clampit);
                            for channel in 0..4 {
                                if channel == 3 && !written { continue; }
                                let want = clampit(eval_channel(
                                    if channel < 3 { (e.src_color, e.dst_color, e.color_op) } else { (e.src_alpha, e.dst_alpha, e.alpha_op) },
                                    channel, s_c, d_seen, sec_c, c_c));
                                let have = clampit(eval_channel(
                                    if channel < 3 { (out.src_color, out.dst_color, out.color_op) } else { (out.src_alpha, out.dst_alpha, out.alpha_op) },
                                    channel, exported_c, d_true, s1, c_c));
                                if s_a.is_nan() && clamp.is_none() { continue; }
                                assert!((want - have).abs() < 1e-5 || (want.is_nan() && have.is_nan()), "{e:?} -> {out:?} {fold:?} channel {channel} s_a {s_a} c {cc} stored {stored_a} sec {sec:?}: {want} vs {have}");
                                *checked += 1;
                            }
                        }
                    }
                }
            }
        };
        let mut ops_seen = std::collections::HashSet::new();
        for (format, clamp) in alpha_formats {
            let (float, unit) = (clamp.is_none(), clamp == Some((0.0, 1.0)));
            for &e in &equations {
                for written in [false, true] {
                    for constants in const_sets {
                        let got = force_dst_alpha_fold(e, format, written, constants);
                        let one = force_dst_alpha_one(e, format, written);
                        if let Ok(exact) = one {
                            // Must change nothing: the exact equation, no fold.
                            assert_eq!(got.map(|(out, fold)| (out, fold.is_some())), Ok((exact, false)), "{format:?} {e:?} written {written}");
                            served += 1;
                            continue;
                        }
                        // The cause of a refusal, from the equation: SRC_ALPHA_SATURATE as the destination colour factor on an attachment that does not clamp it
                        // (ZERO on one that clamps the source alpha to [0,1]); every other case has an exact route.
                        let colour_blend = !matches!(e.color_op, O::MIN | O::MAX);
                        let sub = |f: B| match f { B::DST_ALPHA => B::ONE, B::ONE_MINUS_DST_ALPHA => B::ZERO, o => o };
                        let dc = sub(e.dst_color);
                        let cause = colour_blend && dc == B::SRC_ALPHA_SATURATE && !unit;
                        let Ok((out, fold)) = got else {
                            assert!(cause, "{format:?} {e:?} written {written}: refused with no cause");
                            refused += 1;
                            continue;
                        };
                        assert!(!cause, "{format:?} {e:?} written {written}: served though it has a cause");
                        let Some(fold) = fold else {
                            // No fold: an equation alone serves it (an alpha that is the source alpha itself, or a colour the pixel stage need not change).
                            no_fold += 1;
                            check(&e, &out, None, written, constants, clamp, &mut checked);
                            continue;
                        };
                        folded += 1;
                        assert_eq!(fold.clamp, if unit { 1 } else if float { 0 } else { 2 }, "{format:?} {e:?}");
                        assert!(fold.op != FoldOp::Pass || fold.rgb_saturate || fold.carry || fold.rgb_mul != rdna::translate::FoldRgb::None, "a fold that changes nothing is none");
                        if fold.carry {
                            assert!(second(out.dst_color) && !second(out.src_color) && out.alpha_op == O::ADD, "{out:?}");
                            carried += 1;
                        }
                        if fold.rgb_mul != rdna::translate::FoldRgb::None || fold.rgb_saturate {
                            assert_eq!(out.src_color, B::ONE, "a colour factor the form applies is ONE in the draw");
                            premultiplied += 1;
                        }
                        if fold.second_used() { second_read += 1; }
                        ops_seen.insert(format!("{:?}", fold.op));
                        if written {
                            assert_eq!((out.src_alpha, out.dst_alpha, out.alpha_op), (B::ONE, B::ZERO, O::ADD), "the folded alpha is stored unchanged");
                        } else {
                            assert_eq!((out.src_alpha, out.dst_alpha, out.alpha_op), (B::ONE, B::ZERO, O::ADD), "an alpha that is not written has the neutral equation, which reads no second source");
                        }
                        check(&e, &out, Some(&fold), written, constants, clamp, &mut checked);
                    }
                }
            }
        }
        assert!(folded > 1000 && refused > 10 && served > 1000 && no_fold > 10 && carried > 100 && premultiplied > 100 && second_read > 100 && checked > 100_000, "{folded} {refused} {served} {no_fold} {carried} {premultiplied} {second_read} {checked}");
        for op in ["Pass", "Add", "Subtract", "ReverseSubtract", "Min", "Max"] {
            assert!(ops_seen.contains(op), "{op} never folded");
        }
        // The hand cases: a format with no A component and the bit clear are the caller's (`force_dst_alpha_one`); "over" alpha (ONE, ONE_MINUS_SRC_ALPHA)
        // folds to the constant 1 beside a colour equation that reads no source alpha, and beside one that reads it (the common "over") the colour
        // factor is made in the pixel stage and the destination factor reads the second source, which carries the source colour and alpha.
        let over_alpha = BlendEquation { src_color: B::ONE, dst_color: B::ONE, color_op: O::ADD, src_alpha: B::ONE, dst_alpha: B::ONE_MINUS_SRC_ALPHA, alpha_op: O::ADD };
        let (out, fold) = force_dst_alpha_fold(over_alpha, F::R8G8B8A8_UNORM, true, [0; 4]).unwrap();
        assert_eq!((out.src_alpha, out.dst_alpha, out.alpha_op), (B::ONE, B::ZERO, O::ADD));
        let fold = fold.unwrap();
        assert_eq!(fold_export(&fold, [0.1, 0.2, 0.3, 0.4], [0.0; 4]).0[3], 0.4 * 1.0 + (1.0 - 0.4));
        let over = BlendEquation { src_color: B::SRC_ALPHA, dst_color: B::ONE_MINUS_SRC_ALPHA, ..over_alpha };
        let (out, fold) = force_dst_alpha_fold(over, F::R8G8B8A8_UNORM, true, [0; 4]).unwrap();
        // The source factor is made in the pixel stage (SRC_ALPHA times the colour), the destination factor reads the carry.
        assert_eq!((out.src_color, out.dst_color), (B::ONE, B::ONE_MINUS_SRC1_ALPHA));
        let fold = fold.unwrap();
        assert!(fold.carry && fold.rgb_mul == rdna::translate::FoldRgb::SrcAlpha);
        let (out, fold) = force_dst_alpha_fold(over, F::R8G8B8A8_UNORM, false, [0; 4]).unwrap();
        assert_eq!((out.src_color, out.dst_color, fold), (B::SRC_ALPHA, B::ONE_MINUS_SRC_ALPHA, None), "an alpha that is not written is the exact rule's");
    }
}
