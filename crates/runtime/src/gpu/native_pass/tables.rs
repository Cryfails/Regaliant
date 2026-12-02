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
/// Selectors 11 and 12 (BLEND_BOTH_SRC_ALPHA, BLEND_BOTH_INV_SRC_ALPHA) are
/// named by the hardware but Vulkan has no such factor.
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
        11 | 12 => return no("blend factor BOTH_SRC_ALPHA / BOTH_INV_SRC_ALPHA has no Vulkan equivalent"),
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

/// Maps one CB_BLENDn_CONTROL value. Bit 29 (SEPARATE_ALPHA_BLEND) clear means
/// the hardware uses the color fields for alpha as well. The alpha fields are
/// then not read, so an undefined value in them is not an error.
pub(crate) fn blend_equation(control: u32) -> Mapped<BlendEquation> {
    let src_color = blend_factor(control & 0x1F)?;
    let color_op = blend_op((control >> 5) & 7)?;
    let dst_color = blend_factor((control >> 8) & 0x1F)?;
    if control & (1 << 29) == 0 {
        return Ok(BlendEquation { src_color, dst_color, color_op, src_alpha: src_color, dst_alpha: dst_color, alpha_op: color_op });
    }
    Ok(BlendEquation {
        src_color,
        dst_color,
        color_op,
        src_alpha: blend_factor((control >> 16) & 0x1F)?,
        dst_alpha: blend_factor((control >> 24) & 0x1F)?,
        alpha_op: blend_op((control >> 21) & 7)?,
    })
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

/// Color buffer format pairs (FORMAT, NUMBER_TYPE) with a Vulkan format, for
/// COMP_SWAP STD (0).
/// Source: Mesa register database, enums `ColorFormat` (COLOR_*, field FORMAT,
/// 5 bits) and `SurfaceNumber` (NUMBER_*, field NUMBER_TYPE, 3 bits), both in
/// CB_COLOR0_INFO..CB_COLOR7_INFO. The first name part is the most significant
/// component: COLOR_2_10_10_10 has alpha in the top 2 bits (Vulkan A2B10G10R10
/// pack), COLOR_10_11_11 is Vulkan B10G11R11. COLOR_10_10_10_2, the 1-5-5-5
/// family, 8_24 and the reserved values are not admitted. Number types
/// USCALED (2) and SSCALED (3) are not admitted for color buffers.
const COLOR_STD: [(u32, u32, vk::Format); 43] = {
    use vk::Format as F;
    [
        (1, 0, F::R8_UNORM),
        (1, 1, F::R8_SNORM),
        (1, 4, F::R8_UINT),
        (1, 5, F::R8_SINT),
        (1, 6, F::R8_SRGB),
        (2, 0, F::R16_UNORM),
        (2, 1, F::R16_SNORM),
        (2, 4, F::R16_UINT),
        (2, 5, F::R16_SINT),
        (2, 7, F::R16_SFLOAT),
        (3, 0, F::R8G8_UNORM),
        (3, 1, F::R8G8_SNORM),
        (3, 4, F::R8G8_UINT),
        (3, 5, F::R8G8_SINT),
        (3, 6, F::R8G8_SRGB),
        (4, 4, F::R32_UINT),
        (4, 5, F::R32_SINT),
        (4, 7, F::R32_SFLOAT),
        (5, 0, F::R16G16_UNORM),
        (5, 1, F::R16G16_SNORM),
        (5, 4, F::R16G16_UINT),
        (5, 5, F::R16G16_SINT),
        (5, 7, F::R16G16_SFLOAT),
        (6, 7, F::B10G11R11_UFLOAT_PACK32),
        (9, 0, F::A2B10G10R10_UNORM_PACK32),
        (9, 4, F::A2B10G10R10_UINT_PACK32),
        (10, 0, F::R8G8B8A8_UNORM),
        (10, 1, F::R8G8B8A8_SNORM),
        (10, 4, F::R8G8B8A8_UINT),
        (10, 5, F::R8G8B8A8_SINT),
        (10, 6, F::R8G8B8A8_SRGB),
        (11, 4, F::R32G32_UINT),
        (11, 5, F::R32G32_SINT),
        (11, 7, F::R32G32_SFLOAT),
        (12, 0, F::R16G16B16A16_UNORM),
        (12, 1, F::R16G16B16A16_SNORM),
        (12, 4, F::R16G16B16A16_UINT),
        (12, 5, F::R16G16B16A16_SINT),
        (12, 7, F::R16G16B16A16_SFLOAT),
        (14, 4, F::R32G32B32A32_UINT),
        (14, 5, F::R32G32B32A32_SINT),
        (14, 7, F::R32G32B32A32_SFLOAT),
        (16, 0, F::B5G6R5_UNORM_PACK16),
    ]
};

/// Color buffer format, number type and component swap to a Vulkan format.
/// Source: as `COLOR_STD`, plus enum `SurfaceSwap` (SWAP_STD, SWAP_ALT,
/// SWAP_STD_REV, SWAP_ALT_REV; field COMP_SWAP, 2 bits). SWAP_ALT swaps red
/// and blue of a four component format, which Vulkan expresses as the BGRA
/// format. The three admitted ALT cases are 8888 unorm, 8888 srgb and
/// 2_10_10_10 unorm. The reversed swaps and ALT on other formats are not
/// admitted.
pub(crate) fn color_format(fmt: u32, ntype: u32, swap: u32) -> Mapped<vk::Format> {
    use vk::Format as F;
    if fmt > 31 || ntype > 7 || swap > 3 {
        return no("color format, number type or swap is wider than its field");
    }
    let base = match COLOR_STD.iter().find(|e| e.0 == fmt && e.1 == ntype) {
        Some(e) => e.2,
        None => return no("color format and number type pair is not admitted"),
    };
    match (swap, base) {
        (0, f) => Ok(f),
        (1, F::R8G8B8A8_UNORM) => Ok(F::B8G8R8A8_UNORM),
        (1, F::R8G8B8A8_SRGB) => Ok(F::B8G8R8A8_SRGB),
        (1, F::A2B10G10R10_UNORM_PACK32) => Ok(F::A2R10G10B10_UNORM_PACK32),
        _ => no("component swap is not admitted for this color format"),
    }
}

/// Depth surface format from the depth Z format and the stencil presence.
/// Source: Mesa register database, enum `ZFormat` (Z_INVALID 0, Z_16 1, Z_24 2,
/// Z_32_FLOAT 3; field FORMAT of DB_Z_INFO, 2 bits) and enum `StencilFormat`
/// (STENCIL_INVALID 0, STENCIL_8 1; field FORMAT of DB_STENCIL_INFO). Stencil
/// formats stay distinct per depth width, and a stencil only surface stays
/// stencil only. Z_24 is not admitted: the Vulkan 24 bit depth format is not
/// available on every device.
pub(crate) fn depth_format(zfmt: u32, stencil: bool) -> Mapped<vk::Format> {
    use vk::Format as F;
    match (zfmt, stencil) {
        (0, false) => no("no depth or stencil surface"),
        (0, true) => Ok(F::S8_UINT),
        (1, false) => Ok(F::D16_UNORM),
        (1, true) => Ok(F::D16_UNORM_S8_UINT),
        (2, _) => no("Z_24 depth format is not admitted"),
        (3, false) => Ok(F::D32_SFLOAT),
        (3, true) => Ok(F::D32_SFLOAT_S8_UINT),
        _ => no("depth Z format is wider than its 2 bit field"),
    }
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
        assert!(blend_equation(11).is_err());
        // An undefined alpha factor is an error only when separate alpha is on.
        assert!(blend_equation(1 << 29 | 12 << 16).is_err());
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
        assert!(color_format(10, 1, 1).is_err());
        assert!(color_format(10, 0, 2).is_err());
        assert!(color_format(10, 0, 3).is_err());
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
            (T_COLOR_FORMAT, 1024, 46, 0),
            (T_DEPTH_FORMAT, 8, 5, 3),
        ];
        for (name, domain, supported, faults) in want {
            let r = row(name);
            assert_eq!((r.domain, r.supported, r.old_core_faults), (domain, supported, faults), "{name}");
        }
        assert_eq!(row(T_STENCIL_OP).line(), "NPASS TABLES table=stencil_op domain=16 supported=9 old_core_faults=8");
    }
}
