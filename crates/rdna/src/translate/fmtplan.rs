//! How a program's formatted buffer accesses reach the card's own units (`ResSpec::Buffer { format: FORMAT_NATIVE }`).
//!
//! A formatted buffer instruction (`buffer_load_format_*`, `buffer_store_format_*`, `tbuffer_*`) converts between memory and
//! registers by the buffer's format. A native engine does not decode a format in the shader: Vulkan's vertex input and texel
//! buffer units do it, from a format the engine gives them (Vulkan specification, "Fetching Vertex Input Attribute", "Buffer
//! Views"). This file decides, from the program's own code only, which unit each resource's accesses use:
//!
//! * `Form::Attribute`: a load in the vertex stage whose index is the hardware vertex id or instance id unchanged
//!   (RDNA 2 ISA, NGG vertex stage VGPR initialization: VGPR 5 vertex id, VGPR 8 instance id; `export_class::fetch_accesses`),
//!   with no VGPR byte offset and a constant byte offset, is a vertex input attribute: the draw binds the V#'s range as a vertex
//!   buffer (`vkCmdBindVertexBuffers2`) and gives the attribute its format (`vkCmdSetVertexInputEXT`), so one shader serves
//!   every format.
//! * `Form::Unpacked`: an MTBUF load whose instruction names its own format, when SPIR-V has a standard unpack for that format
//!   (`unpack_of`: GLSL.std.450 `UnpackUnorm4x8`, `UnpackSnorm4x8`, `UnpackUnorm2x16`, `UnpackSnorm2x16`, `UnpackHalf2x16`, and the
//!   32-bit components as they are). The format is known when the program is translated, so the shader loads the element's dwords
//!   by device address (the translator's own bounds rule) and applies that one unpack; no format table is in the shader and the
//!   V#'s format word is not read. The V#'s DST_SEL swizzle is not applied either: the draw refuses one that is not the identity
//!   for the components the instruction takes (`buffer_swizzle_unsupported`), as for the other forms.
//! * `Form::Texel`: every other formatted access is a texel buffer image element in the bindless table, a view of the V#'s range
//!   with the V#'s format (`VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER`; `STORAGE_TEXEL_BUFFER` when the resource is stored through).
//!
//! The number class of the value (float, signed, unsigned) is the Vulkan shader variable's type, so it comes from the game's own
//! code (`export_class`: what its consumers or producers use the value as), never from the V#; the draw compares it with the V#
//! format's class and refuses a mismatch by name. Everything here is a function of the code and the plan, so the translator and the
//! runtime agree without a spec word that depends on a descriptor.

use super::export_class::{self, Access, ALL, F, IX_INSTANCE, IX_VERTEX, S, U};
use super::NumClass;
use crate::analysis::{Plan, ResKind};
use crate::Inst;

/// The refusal names this file raises.
pub mod refusal {
    /// A formatted access with the LDS or TFE bit (not translated).
    pub const LDS_TFE: &str = "buffer_format_lds_tfe_unsupported";
    /// A 16-bit-data formatted access (`buffer_load_format_d16_*`): the data layout of D16 is not translated.
    pub const D16: &str = "buffer_format_d16_unsupported";
    /// A texel buffer access with a VGPR byte offset, an SGPR byte offset or a stored-through resource whose accesses cannot be
    /// proven whole elements.
    pub const TEXEL_OFFSET_NOT_ELEMENT: &str = "texel_offset_not_element";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Attribute,
    Texel,
    Unpacked,
}

/// The standard SPIR-V unpack of one MTBUF format (the unified format ids are the RDNA 2 ISA's, `rdna::format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unpack {
    /// `UnpackUnorm4x8` of the dword (8_8_8_8 UNORM).
    Unorm8x4,
    /// `UnpackSnorm4x8` (8_8_8_8 SNORM).
    Snorm8x4,
    /// `UnpackUnorm2x16` of each dword (16_16 and 16_16_16_16 UNORM): `dwords` of them.
    Unorm16 { dwords: u8 },
    Snorm16 { dwords: u8 },
    /// `UnpackHalf2x16` (16_16 and 16_16_16_16 FLOAT).
    Half16 { dwords: u8 },
    /// 32-bit components moved as they are: `comps` dwords, `float` for the number type that takes 1.0 for a missing W.
    Raw32 { comps: u8, float: bool },
}

impl Unpack {
    /// Dwords one element takes.
    pub fn dwords(self) -> u32 {
        match self {
            Unpack::Unorm8x4 | Unpack::Snorm8x4 => 1,
            Unpack::Unorm16 { dwords } | Unpack::Snorm16 { dwords } | Unpack::Half16 { dwords } => u32::from(dwords),
            Unpack::Raw32 { comps, .. } => u32::from(comps),
        }
    }

    /// Components the format has.
    pub fn comps(self) -> u32 {
        match self {
            Unpack::Unorm8x4 | Unpack::Snorm8x4 => 4,
            Unpack::Unorm16 { dwords } | Unpack::Snorm16 { dwords } | Unpack::Half16 { dwords } => 2 * u32::from(dwords),
            Unpack::Raw32 { comps, .. } => u32::from(comps),
        }
    }

    /// Whether a missing component W is 1.0 (else the integer 1).
    pub fn float(self) -> bool {
        !matches!(self, Unpack::Raw32 { float: false, .. })
    }
}

/// The standard unpack of a unified format id, for the formats SPIR-V has one for (the ids and their layouts: RDNA 2 ISA, unified
/// buffer format table; Mesa's `gfx10-rsrc.json`, `rdna::format`, X in the least significant bits): 8_8_8_8 UNORM and SNORM (56, 57),
/// 16_16 UNORM, SNORM and FLOAT (23, 24, 29), 16_16_16_16 (65, 66, 71), and 32, 32_32, 32_32_32 and 32_32_32_32 as floats (22, 64, 74,
/// 77), unsigned (20, 62, 72, 75) and signed (21, 63, 73, 76) integers. Any other format has no such instruction.
pub fn unpack_of(id: u16) -> Option<Unpack> {
    Some(match id {
        56 => Unpack::Unorm8x4,
        57 => Unpack::Snorm8x4,
        23 => Unpack::Unorm16 { dwords: 1 },
        24 => Unpack::Snorm16 { dwords: 1 },
        29 => Unpack::Half16 { dwords: 1 },
        65 => Unpack::Unorm16 { dwords: 2 },
        66 => Unpack::Snorm16 { dwords: 2 },
        71 => Unpack::Half16 { dwords: 2 },
        22 => Unpack::Raw32 { comps: 1, float: true },
        64 => Unpack::Raw32 { comps: 2, float: true },
        74 => Unpack::Raw32 { comps: 3, float: true },
        77 => Unpack::Raw32 { comps: 4, float: true },
        20 => Unpack::Raw32 { comps: 1, float: false },
        62 => Unpack::Raw32 { comps: 2, float: false },
        72 => Unpack::Raw32 { comps: 3, float: false },
        75 => Unpack::Raw32 { comps: 4, float: false },
        21 => Unpack::Raw32 { comps: 1, float: false },
        63 => Unpack::Raw32 { comps: 2, float: false },
        73 => Unpack::Raw32 { comps: 3, float: false },
        76 => Unpack::Raw32 { comps: 4, float: false },
        _ => return None,
    })
}

/// The number format of the components of a raw texel buffer element (`raw_word`): how a component's bits and its register value
/// convert (RDNA 2 ISA, buffer format table: NUM_FORMAT; Vulkan, "Conversion from Normalized Fixed-Point to Floating-Point" and
/// "Conversion from Floating-Point to Normalized Fixed-Point", "Conversion from Integer to Floating-Point").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawKind {
    /// Unsigned normalized: `c / (2^w - 1)`.
    Unorm = 0,
    /// Signed normalized: `max(c / (2^(w-1) - 1), -1)`.
    Snorm = 1,
    /// Unsigned integer converted to a float.
    Uscaled = 2,
    /// Signed integer converted to a float.
    Sscaled = 3,
    Uint = 4,
    Sint = 5,
    /// 16-bit half (`UnpackHalf2x16`) or 32-bit single float.
    Float = 6,
}

impl RawKind {
    pub fn from_code(c: u32) -> Option<RawKind> {
        Some(match c {
            0 => RawKind::Unorm,
            1 => RawKind::Snorm,
            2 => RawKind::Uscaled,
            3 => RawKind::Sscaled,
            4 => RawKind::Uint,
            5 => RawKind::Sint,
            6 => RawKind::Float,
            _ => return None,
        })
    }
}

/// The layout of a raw texel buffer element as the field of the bind block's dword 1 (`FMT_RAW_SHIFT` and up): bits 0 to 1 the
/// components less one, bits 2 to 3 the log2 of a component's bytes (0, 1, 2: 8, 16 or 32 bits), bits 4 to 6 the `RawKind`. Equal
/// components of one size only: the formats whose components are all 8, 16 or 32 bits (a packed format has no such layout).
pub fn raw_word(comps: u32, comp_bytes: u32, kind: RawKind) -> Option<u32> {
    if !(1..=4).contains(&comps) {
        return None;
    }
    let log2 = match comp_bytes {
        1 => 0,
        2 => 1,
        4 => 2,
        _ => return None,
    };
    Some((comps - 1) | log2 << 2 | (kind as u32) << 4)
}

/// The raw layout of a unified format id (`rdna::format`): every component 8, 16 or 32 bits and the same size, the number format one
/// `RawKind` (a float component is 16 or 32 bits). None for any other (packed, sRGB, block compressed, a component size mix).
pub fn raw_layout_of(id: u16) -> Option<(u32, u32, RawKind)> {
    use crate::format::Num;
    let f = crate::format::gfx10(id).filter(|f| !f.block)?;
    let comps = f.components() as u32;
    let w = u32::from(f.bits[0]);
    if comps == 0 || f.bits.iter().take(comps as usize).any(|&b| u32::from(b) != w) || !matches!(w, 8 | 16 | 32) {
        return None;
    }
    let kind = match f.num {
        Num::Unorm => RawKind::Unorm,
        Num::Snorm => RawKind::Snorm,
        Num::Uscaled => RawKind::Uscaled,
        Num::Sscaled => RawKind::Sscaled,
        Num::Uint => RawKind::Uint,
        Num::Sint => RawKind::Sint,
        Num::Float if w == 16 || w == 32 => RawKind::Float,
        _ => return None,
    };
    // (32-bit components are integers or floats: no format has a normalized or scaled 32-bit component.)
    if w == 32 && !matches!(kind, RawKind::Uint | RawKind::Sint | RawKind::Float) {
        return None;
    }
    Some((comps, w / 8, kind))
}

/// One MTBUF load taken as raw dwords and a standard unpack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnpackFetch {
    pub pc: u32,
    pub res: usize,
    pub unpack: Unpack,
    /// Components the instruction takes (1 to 4).
    pub comps: u8,
}

/// One vertex attribute: a formatted load that is a vertex input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttrFetch {
    pub pc: u32,
    /// The V# resource.
    pub res: usize,
    /// The vertex input Location, in program order of the attribute loads.
    pub location: u32,
    /// The class the code uses the value as, or `NumClass::Any` for none (`span`).
    pub class: NumClass,
    /// Components the instruction takes (1 to 4).
    pub comps: u8,
    /// The index is the instance id (instance rate), else the vertex id.
    pub instance: bool,
    /// The index is the id plus this user SGPR (`export_class::Access::base`): the stage's user data word is the element the first
    /// vertex or instance reads (a base the game adds itself); the draw starts the binding that many records on.
    pub base: Option<u16>,
    /// The instruction's byte offset: the attribute's offset in the binding.
    pub offset: u32,
    /// MTBUF: the instruction's own unified format.
    pub own_format: Option<u16>,
}

impl AttrFetch {
    /// The Locations the access takes: one, or (`NumClass::Any`) one of each class, float, sint, uint in that order (`NumClass::code`).
    pub fn span(&self) -> u32 {
        if self.class == NumClass::Any { 3 } else { 1 }
    }
}

/// One texel buffer access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelAccess {
    pub pc: u32,
    pub res: usize,
    pub store: bool,
    pub class: NumClass,
    pub comps: u8,
    pub idxen: bool,
    pub offset: u32,
    pub own_format: Option<u16>,
}

/// What a program's formatted resources do.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FormatPlan {
    /// The form of each formatted resource, by resource index.
    pub forms: Vec<(usize, Form)>,
    pub attrs: Vec<AttrFetch>,
    pub texels: Vec<TexelAccess>,
    pub unpacked: Vec<UnpackFetch>,
}

impl FormatPlan {
    /// Whether a resource has accesses in this form (a V# can have both: its vertex fetches and its other accesses).
    pub fn has_form(&self, res: usize, form: Form) -> bool {
        self.forms.iter().any(|&(r, f)| r == res && f == form)
    }

    /// The number class the texel accesses of a resource share and whether any of them stores.
    pub fn texel_of(&self, res: usize) -> Option<(NumClass, bool)> {
        let mut it = self.texels.iter().filter(|t| t.res == res);
        let first = it.next()?;
        Some((first.class, first.store || it.any(|t| t.store)))
    }
}

/// The class of a unified format's number type (RDNA 2 ISA, buffer format table: NUM_FORMAT): integers by their kind, every
/// other one a float register value.
fn format_class(id: u16) -> Option<u8> {
    use crate::format::Num;
    Some(match crate::format::gfx10(id)?.num {
        Num::Uint => U,
        Num::Sint => S,
        _ => F,
    })
}

fn class_of(set: u8) -> Option<NumClass> {
    match set {
        F => Some(NumClass::Float),
        S => Some(NumClass::Sint),
        U => Some(NumClass::Uint),
        _ => None,
    }
}

/// The class of an access from its code, or (an MTBUF instruction, whose format is its own) from that format.
fn access_class(a: &Access) -> Option<NumClass> {
    class_of(a.class).or_else(|| a.own_format.and_then(format_class).and_then(class_of))
}

/// An attribute-form load: an index that is the vertex or instance id as it started (or plus a user SGPR the program did not write), no
/// byte offset in a register.
fn attribute_like(a: &Access) -> bool {
    !a.store && a.idxen && !a.offen && a.soffset == 128 && (a.index == IX_VERTEX || a.index == IX_INSTANCE)
}

/// The form of each formatted resource of a program and its accesses. `vertex`: the vertex stage.
///
/// Cost: compile time (one data flow over the program, `export_class::fetch_accesses`), once per program.
pub fn format_plan(code: &[Inst], plan: &Plan, vertex: bool) -> Result<FormatPlan, &'static str> {
    if !plan.resources.iter().any(|r| r.kind == ResKind::Buffer && r.formatted) {
        return Ok(FormatPlan::default());
    }
    let accesses = export_class::fetch_accesses(code, vertex);
    let formatted: Vec<usize> = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::Buffer && r.formatted).map(|(i, _)| i).collect();
    decide(&accesses, &formatted, &|pc| plan.inst_res.get(&pc).map(|&(r, _)| r), vertex)
}

/// The form of each formatted resource from its accesses (`res_of`: the resource an instruction at a pc reads).
fn decide(accesses: &[Access], formatted: &[usize], res_of: &dyn Fn(u32) -> Option<usize>, vertex: bool) -> Result<FormatPlan, &'static str> {
    let mut out = FormatPlan::default();
    for a in accesses {
        if a.lds || a.tfe {
            return Err(refusal::LDS_TFE);
        }
        if a.d16 {
            return Err(refusal::D16);
        }
    }
    for &i in formatted {
        let mine: Vec<&Access> = accesses.iter().filter(|a| res_of(a.pc) == Some(i)).collect();
        if mine.is_empty() {
            continue;
        }
        // Each access takes its own unit: a vertex stage's load by the hardware vertex or instance id is a vertex input attribute,
        // every other access (a computed index, a store, another stage) a texel buffer element. One V# may have both.
        let unpacked_by = |a: &Access| if a.store { None } else { a.own_format.and_then(unpack_of) };
        let (raw, rest): (Vec<&Access>, Vec<&Access>) = mine.iter().partition(|a| unpacked_by(a).is_some());
        if !raw.is_empty() {
            out.forms.push((i, Form::Unpacked));
            for a in raw {
                out.unpacked.push(UnpackFetch { pc: a.pc, res: i, unpack: unpacked_by(a).unwrap(), comps: a.comps });
            }
        }
        let (attr, texel): (Vec<&Access>, Vec<&Access>) = rest.into_iter().partition(|a| vertex && attribute_like(a));
        if !attr.is_empty() {
            out.forms.push((i, Form::Attribute));
            for a in attr {
                // A value the code uses as no one class (or as two: only moved on, to an export) is `NumClass::Any`: the shader has an input
                // of each class on consecutive Locations (`AttrFetch::span`) and reads the one of the V#'s own format's class (a word of
                // the resource's bind block says which); the draw gives the unit's attribute that Location and the V#'s format, and the
                // other Locations a one-component attribute of their own class's (`vtxin`). The bits are the unit's, never a conversion of
                // them (integer data is not read as the float format of the same bits: Vulkan does not say a float vertex attribute keeps
                // every NaN or denormal bit pattern).
                let class = access_class(a).unwrap_or(NumClass::Any);
                out.attrs.push(AttrFetch { pc: a.pc, res: i, location: 0, class, comps: a.comps, instance: a.index == IX_INSTANCE, base: a.base, offset: a.offset, own_format: a.own_format });
            }
        }
        if !texel.is_empty() {
            out.forms.push((i, Form::Texel));
            // The class is the V#'s own format's, decided at the draw (`NumClass::Any`): the card's unit gives that class's bits, and the
            // code reads them as it does whatever class it uses them as (a texel buffer array is of one class, so one variable of each).
            for a in &texel {
                if a.offen || a.soffset != 128 {
                    return Err(refusal::TEXEL_OFFSET_NOT_ELEMENT);
                }
            }
            for a in texel {
                out.texels.push(TexelAccess { pc: a.pc, res: i, store: a.store, class: NumClass::Any, comps: a.comps, idxen: a.idxen, offset: a.offset, own_format: a.own_format });
            }
        }
    }
    out.attrs.sort_by_key(|a| a.pc);
    let mut at = 0;
    for a in out.attrs.iter_mut() {
        a.location = at;
        at += a.span();
    }
    out.texels.sort_by_key(|t| t.pc);
    out.unpacked.sort_by_key(|u| u.pc);
    Ok(out)
}

/// The classes a mixed set of uses can name, for the dry run's count of what the code leaves unknown.
pub fn unknown_why(a: &Access) -> &'static str {
    match a.class {
        ALL => "no_typed_use",
        c if c == S | U => "signed_and_unsigned",
        _ => "float_and_integer",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use export_class::{IX_OTHER, I};

    fn access(pc: u32, class: u8, index: u8) -> Access {
        Access { pc, store: false, own_format: None, d16: false, comps: 4, idxen: true, offen: false, offset: 0, soffset: 128, lds: false, tfe: false, srsrc: 0, index, base: None, class }
    }

    fn plan_of(accesses: &[Access], vertex: bool) -> Result<FormatPlan, &'static str> {
        // Every access reads resource `srsrc / 4`.
        decide(accesses, &[0, 1, 2], &|pc| accesses.iter().find(|a| a.pc == pc).map(|a| usize::from(a.srsrc / 4)), vertex)
    }

    #[test]
    fn a_vertex_load_by_the_hardware_id_is_an_attribute_in_program_order() {
        let mut b = access(8, U, IX_INSTANCE);
        b.srsrc = 4;
        let a = access(2, F, IX_VERTEX);
        let p = plan_of(&[b, a], true).unwrap();
        assert_eq!(p.forms, vec![(0, Form::Attribute), (1, Form::Attribute)]);
        assert_eq!(p.attrs.iter().map(|x| (x.pc, x.location, x.class, x.instance)).collect::<Vec<_>>(), vec![(2, 0, NumClass::Float, false), (8, 1, NumClass::Uint, true)]);
        assert!(p.texels.is_empty());
    }

    #[test]
    fn any_other_formatted_access_is_a_texel_buffer_element() {
        // Not the vertex stage; a computed index; a store; a byte offset in a register.
        let a = access(2, F, IX_VERTEX);
        assert_eq!(plan_of(&[a.clone()], false).unwrap().forms, vec![(0, Form::Texel)]);
        let b = access(2, F, IX_OTHER);
        assert_eq!(plan_of(&[b], true).unwrap().forms, vec![(0, Form::Texel)]);
        let mut c = access(2, U, IX_VERTEX);
        c.store = true;
        let p = plan_of(&[c], true).unwrap();
        assert_eq!((p.forms.clone(), p.texel_of(0)), (vec![(0, Form::Texel)], Some((NumClass::Any, true))));
        let mut d = access(2, F, IX_VERTEX);
        d.offen = true;
        assert_eq!(plan_of(&[d], true), Err(refusal::TEXEL_OFFSET_NOT_ELEMENT));
        // One resource with an attribute load and a computed one has both: each access takes its own unit.
        let p = plan_of(&[a, access(4, F, IX_OTHER)], true).unwrap();
        assert_eq!(p.forms, vec![(0, Form::Attribute), (0, Form::Texel)]);
        assert_eq!((p.attrs.iter().map(|x| x.pc).collect::<Vec<_>>(), p.texels.iter().map(|x| x.pc).collect::<Vec<_>>()), (vec![2], vec![4]));
    }

    #[test]
    fn a_vertex_attribute_class_the_code_does_not_name_is_refused_and_a_texel_buffers_is_the_v_sharps() {
        // A vertex attribute the code types as no one class (or as two) takes an input of each class, on three Locations.
        for class in [ALL, I] {
            let p = plan_of(&[access(2, class, IX_VERTEX), access(6, F, IX_VERTEX)], true).unwrap();
            assert_eq!(p.attrs.iter().map(|a| (a.class, a.location, a.span())).collect::<Vec<_>>(), vec![(NumClass::Any, 0, 3), (NumClass::Float, 3, 1)]);
        }
        // A texel buffer's unknown class is the V#'s own (`NumClass::Any`).
        assert_eq!(plan_of(&[access(2, ALL, IX_OTHER)], true).unwrap().texel_of(0), Some((NumClass::Any, false)));
        let mut m = access(2, ALL, IX_VERTEX);
        // An MTBUF instruction's own format says the class (a format whose number type is unsigned integer).
        let uint = (0..128u16).find(|&id| crate::format::gfx10(id).is_some_and(|f| f.num == crate::format::Num::Uint)).unwrap();
        m.own_format = Some(uint);
        assert_eq!(plan_of(&[m], true).unwrap().attrs[0].class, NumClass::Uint);
        // Two classes on one texel resource.
        let mut x = access(2, F, IX_OTHER);
        x.srsrc = 8;
        let mut y = access(4, U, IX_OTHER);
        y.srsrc = 8;
        assert_eq!(plan_of(&[x, y], true).unwrap().texel_of(2), Some((NumClass::Any, false)));
    }

    /// Every unified format with a standard unpack has exactly the layout and number format the unpack reads, and every other format
    /// has none.
    #[test]
    fn a_standard_unpack_matches_the_unified_formats_layout_and_number_format() {
        use crate::format::Num;
        let mut n = 0;
        for id in 0..128u16 {
            let Some(u) = unpack_of(id) else { continue };
            n += 1;
            let f = crate::format::gfx10(id).unwrap();
            assert_eq!(f.bytes(), 4 * u.dwords(), "format {id}");
            assert_eq!(f.components() as u32, u.comps(), "format {id}");
            let widths: Vec<u8> = f.bits.iter().copied().filter(|&b| b != 0).collect();
            match u {
                Unpack::Unorm8x4 => assert!(f.num == Num::Unorm && widths == [8, 8, 8, 8], "{id}"),
                Unpack::Snorm8x4 => assert!(f.num == Num::Snorm && widths == [8, 8, 8, 8], "{id}"),
                Unpack::Unorm16 { .. } => assert!(f.num == Num::Unorm && widths.iter().all(|&b| b == 16), "{id}"),
                Unpack::Snorm16 { .. } => assert!(f.num == Num::Snorm && widths.iter().all(|&b| b == 16), "{id}"),
                Unpack::Half16 { .. } => assert!(f.num == Num::Float && widths.iter().all(|&b| b == 16), "{id}"),
                Unpack::Raw32 { float, .. } => {
                    assert!(widths.iter().all(|&b| b == 32), "{id}");
                    assert_eq!(f.num == Num::Float, float, "{id}");
                    assert!(float || matches!(f.num, Num::Uint | Num::Sint), "{id}");
                }
            }
        }
        assert_eq!(n, 20);
        // The formats without one: 8-bit and 16-bit single and pair formats, the 2_10_10_10 and 10_11_11 packings, sRGB.
        for id in [1, 5, 7, 13, 14, 27, 36, 50, 60, 69] {
            assert_eq!(unpack_of(id), None, "format {id}");
        }
    }

    #[test]
    fn an_mtbuf_load_with_a_standard_unpack_is_a_raw_unpacked_fetch_and_the_others_keep_their_unit() {
        let mut a = access(2, F, IX_VERTEX);
        a.own_format = Some(56);
        let p = plan_of(&[a.clone()], true).unwrap();
        assert_eq!((p.forms.clone(), p.attrs.len(), p.texels.len()), (vec![(0, Form::Unpacked)], 0, 0));
        assert_eq!((p.unpacked[0].pc, p.unpacked[0].unpack, p.unpacked[0].comps), (2, Unpack::Unorm8x4, 4));
        // A format with no standard unpack (8_8 UNORM) stays a vertex attribute under its own format; a store stays a texel access.
        let mut b = access(2, F, IX_VERTEX);
        b.own_format = Some(14);
        assert_eq!(plan_of(&[b], true).unwrap().forms, vec![(0, Form::Attribute)]);
        let mut c = access(2, F, IX_VERTEX);
        c.own_format = Some(56);
        c.store = true;
        assert_eq!(plan_of(&[c], true).unwrap().forms, vec![(0, Form::Texel)]);
        // Not the vertex stage: raw all the same (its index and offsets are the instruction's own).
        let mut d = access(2, F, IX_OTHER);
        d.own_format = Some(56);
        d.offen = true;
        assert_eq!(plan_of(&[d], false).unwrap().forms, vec![(0, Form::Unpacked)]);
    }

    #[test]
    fn lds_tfe_and_d16_accesses_are_refused_by_name() {
        let mut a = access(2, F, IX_VERTEX);
        a.lds = true;
        assert_eq!(plan_of(&[a], true), Err(refusal::LDS_TFE));
        let mut a = access(2, F, IX_VERTEX);
        a.tfe = true;
        assert_eq!(plan_of(&[a], true), Err(refusal::LDS_TFE));
        let mut a = access(2, F, IX_VERTEX);
        a.d16 = true;
        assert_eq!(plan_of(&[a], true), Err(refusal::D16));
    }
}
