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

use crate::seal::{Evaluation, EvaluationPolicy};
use super::{EmissionHook, what_if::emit_checks::NoEmissionVisits};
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
    /// A vertex attribute past the vertex input Locations the device has (`Spec::vertex_input_limit`) in a stage that cannot read it by device
    /// address (a translation with no bind block or no address block): Vulkan gives a vertex shader input a Location below
    /// `maxVertexInputAttributes` only ("Shader Input and Output Locations"), and the raw route is the only other way to read it.
    pub const VERTEX_INPUT_OVER_LIMIT: &str = "vertex_input_over_limit";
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

/// The packed formats of a raw texel buffer element (`raw_word_of`): the whole element is one dword and its components are bit fields
/// of it, X from the least significant bit (`rdna::format`: `bits`, X first). The four layouts are the four bit orders RDNA 2 ISA Table 47
/// names (the name lists the components from the most significant bits down): `10_11_11` (X 11 bits), `2_10_10_10` (X 10 bits, W 2),
/// `11_11_10` (X 10 bits) and `10_10_10_2` (X 2 bits, W 10). Each is served with every number format its ids list (covdesc2v2, COVDESC-0039
/// and 0040: the raw route does the conversion in the translated program, `mem::raw_decode`, as Vulkan defines each, because Vulkan has a
/// texel format for `10_11_11` FLOAT and `2_10_10_10` only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawPacked {
    /// X 11 bits, Y 11 bits, Z 10 bits: unsigned floats for ISA 36 (Khronos Data Format Specification, "Unsigned 11-bit floating-point
    /// numbers" and "Unsigned 10-bit floating-point numbers"; Vulkan `B10G11R11_UFLOAT_PACK32`), or any other number format (ids 30 to 35).
    F10_11_11 = 1,
    /// X, Y, Z 10 bits, W the top 2 bits, one `RawKind` number format; Vulkan `A2B10G10R10_*_PACK32`.
    A2_10_10_10 = 2,
    /// X 10 bits, Y 11 bits, Z 11 bits (ids 37 to 43; the float one has an unsigned 10-bit float X and 11-bit floats Y and Z).
    P11_11_10 = 3,
    /// X 2 bits, Y, Z, W 10 bits (ids 44 to 49).
    P10_10_10_2 = 4,
}

impl RawPacked {
    pub fn from_code(c: u32) -> Option<RawPacked> {
        match c {
            1 => Some(RawPacked::F10_11_11),
            2 => Some(RawPacked::A2_10_10_10),
            3 => Some(RawPacked::P11_11_10),
            4 => Some(RawPacked::P10_10_10_2),
            _ => None,
        }
    }

    /// The `(bit offset, width)` of component `k` (X, Y, Z, W) in the dword, none for a component the layout lacks.
    pub fn field(self, k: usize) -> Option<(u32, u32)> {
        match (self, k) {
            (RawPacked::F10_11_11, 0) => Some((0, 11)),
            (RawPacked::F10_11_11, 1) => Some((11, 11)),
            (RawPacked::F10_11_11, 2) => Some((22, 10)),
            (RawPacked::A2_10_10_10, 0) => Some((0, 10)),
            (RawPacked::A2_10_10_10, 1) => Some((10, 10)),
            (RawPacked::A2_10_10_10, 2) => Some((20, 10)),
            (RawPacked::A2_10_10_10, 3) => Some((30, 2)),
            (RawPacked::P11_11_10, 0) => Some((0, 10)),
            (RawPacked::P11_11_10, 1) => Some((10, 11)),
            (RawPacked::P11_11_10, 2) => Some((21, 11)),
            (RawPacked::P10_10_10_2, 0) => Some((0, 2)),
            (RawPacked::P10_10_10_2, 1) => Some((2, 10)),
            (RawPacked::P10_10_10_2, 2) => Some((12, 10)),
            (RawPacked::P10_10_10_2, 3) => Some((22, 10)),
            _ => None,
        }
    }

    pub fn comps(self) -> u32 {
        match self {
            RawPacked::F10_11_11 | RawPacked::P11_11_10 => 3,
            RawPacked::A2_10_10_10 | RawPacked::P10_10_10_2 => 4,
        }
    }
}

/// The value of the log2 field of the raw word (`raw_word`) that says the layout is a packed one (bits 7 and 8 name which).
pub const RAW_PACKED_LOG2: u32 = 3;
/// Where the packed layout code (`RawPacked`) sits in the raw word, and its width mask (three bits: codes 1 to 4).
pub const RAW_PACKED_SHIFT: u32 = 7;
pub const RAW_PACKED_MASK: u32 = 7;

/// The raw word of a packed layout (`raw_word_of`): bits 0 to 1 the components less one, bits 2 to 3 `RAW_PACKED_LOG2`, bits 4 to 6
/// the `RawKind`, bits 7 to 9 the `RawPacked` code.
pub fn raw_word_packed(p: RawPacked, kind: RawKind) -> u32 {
    (p.comps() - 1) | RAW_PACKED_LOG2 << 2 | (kind as u32) << 4 | (p as u32) << RAW_PACKED_SHIFT
}

/// The packed layout of a unified format id: every format whose bit widths are 11, 11, 10 (ids 30 to 36), 10, 11, 11 (37 to 43), 10, 10, 10, 2
/// (50 to 55) or 2, 10, 10, 10 (44 to 49), with its number format as a `RawKind` (a float one is the unsigned 10 and 11-bit floats). None for
/// any other.
pub fn raw_packed_of(id: u16) -> Option<(RawPacked, RawKind)> {
    use crate::format::Num;
    let f = crate::format::gfx10(id).filter(|f| !f.block)?;
    let layout = match f.bits {
        [11, 11, 10, 0] => RawPacked::F10_11_11,
        [10, 11, 11, 0] => RawPacked::P11_11_10,
        [10, 10, 10, 2] => RawPacked::A2_10_10_10,
        [2, 10, 10, 10] => RawPacked::P10_10_10_2,
        _ => return None,
    };
    let kind = match f.num {
        Num::Unorm => RawKind::Unorm,
        Num::Snorm => RawKind::Snorm,
        Num::Uscaled => RawKind::Uscaled,
        Num::Sscaled => RawKind::Sscaled,
        Num::Uint => RawKind::Uint,
        Num::Sint => RawKind::Sint,
        // (An unsigned small float: only the two layouts that have 10 and 11-bit components.)
        Num::Float if matches!(layout, RawPacked::F10_11_11 | RawPacked::P11_11_10) => RawKind::Float,
        _ => return None,
    };
    Some((layout, kind))
}

/// The raw word of any unified format id the raw route covers, and its number format: the plain layouts (`raw_layout_of`) and the
/// packed ones (`raw_packed_of`). None: a format with no layout the shader unpacks (a refusal by name for the caller).
pub fn raw_word_of(id: u16) -> Option<(u32, RawKind)> {
    if let Some((comps, comp_bytes, kind)) = raw_layout_of(id) {
        return raw_word(comps, comp_bytes, kind).map(|w| (w, kind));
    }
    raw_packed_of(id).map(|(p, kind)| (raw_word_packed(p, kind), kind))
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

    /// Whether the access has no input variable under a device with `limit` vertex input Locations (`Spec::vertex_input_limit`): one of its
    /// Locations is `limit` or more (Vulkan, "Shader Input and Output Locations": "Each effective Location must have a value less than the
    /// number of Location slots available for the given interface"; the vertex input's are `maxVertexInputAttributes`). It is read as a raw
    /// buffer by device address only (a resource's attributes are not split between the routes, so the draw reads the whole resource so).
    pub fn past(&self, limit: u32) -> bool {
        self.location + self.span() > limit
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
    /// The access's byte offset has a register part: a VGPR offset (OFFEN) or an SGPR offset other than the inline constant 0. The ISA's
    /// address is `stride * index + (OFFEN ? vgpr offset : 0) + instruction offset`, plus the SGPR offset (RDNA 2 ISA 8.1, Tables 34 and 37):
    /// only the raw route by byte position serves it (a view's elements cannot show a byte nothing proves a multiple of the element).
    pub dynamic: bool,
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
    /// Highest instruction byte offset for each resource that can use a device-resolved, aligned dword unpack.
    pub device_unpack_offsets: Vec<(usize, u32)>,
}

impl FormatPlan {
    /// Whether a resource has accesses in this form (a V# can have both: its vertex fetches and its other accesses).
    pub fn has_form(&self, res: usize, form: Form) -> bool {
        self.forms.iter().any(|&(r, f)| r == res && f == form)
    }

    /// Whether a vertex attribute has no input variable under a device with `limit` vertex input Locations (`AttrFetch::past`).
    pub fn any_past(&self, limit: u32) -> bool {
        self.attrs.iter().any(|a| a.past(limit))
    }

    pub fn device_unpack_offset(&self, res: usize) -> Option<u32> {
        self.device_unpack_offsets.iter().find_map(|&(r, offset)| (r == res).then_some(offset))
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
    format_plan_native(code, plan, vertex, &mut NoEmissionVisits)
}

pub(super) fn format_plan_native(
    code: &[Inst], plan: &Plan, vertex: bool, emission: &mut impl EmissionHook,
) -> Result<FormatPlan, &'static str> {
    if !plan.resources.iter().any(|r| r.kind == ResKind::Buffer && r.formatted) {
        return Ok(FormatPlan::default());
    }
    let accesses = export_class::fetch_accesses(code, vertex);
    let formatted: Vec<usize> = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::Buffer && r.formatted).map(|(i, _)| i).collect();
    decide(&accesses, &formatted, &|pc| plan.inst_res.get(&pc).map(|&(r, _)| r), vertex, emission)
}

pub(super) fn formatted_flags_bad(access: &Access) -> bool {
    access.lds || access.tfe
}

pub(super) fn formatted_d16_bad(access: &Access) -> bool {
    access.d16
}

#[inline(always)]
fn formatted_flags<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, access: &Access) -> Result<(), &'static str> {
    if formatted_flags_bad(access) {
        crate::decide!(P, evaluation, "format.flags.fail", Err(refusal::LDS_TFE))
    } else {
        crate::decide!(P, evaluation, "format.flags.pass", Ok(()))
    }
}

#[inline(always)]
fn formatted_width<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, access: &Access) -> Result<(), &'static str> {
    if formatted_d16_bad(access) {
        crate::decide!(P, evaluation, "format.width.fail", Err(refusal::D16))
    } else {
        crate::decide!(P, evaluation, "format.width.pass", Ok(()))
    }
}

/// The form of each formatted resource from its accesses (`res_of`: the resource an instruction at a pc reads).
fn decide(
    accesses: &[Access], formatted: &[usize], res_of: &dyn Fn(u32) -> Option<usize>,
    vertex: bool, emission: &mut impl EmissionHook,
) -> Result<FormatPlan, &'static str> {
    let mut out = FormatPlan::default();
    for a in accesses {
        emission.evaluate("site.d554ee53d352.1", u64::from(a.pc),
            |evaluation| formatted_flags(evaluation, a))?;
        emission.evaluate("site.8ed4ffe3f79b.1", u64::from(a.pc),
            |evaluation| formatted_width(evaluation, a))?;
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
            if rest.is_empty() {
                // The addressed unpack reads dwords. One aligned dword makes the formatted access all-or-nothing,
                // and an out-of-range result has no implicit, potentially nonzero, component.
                let highest_offset = raw.iter().try_fold(0, |highest, a| {
                    let unpack = unpacked_by(a)?;
                    (unpack.dwords() == 1 && u32::from(a.comps) <= unpack.comps()
                        && !a.offen && a.soffset == 128 && a.offset % 4 == 0)
                        .then_some(u32::max(highest, a.offset))
                });
                if let Some(offset) = highest_offset {
                    out.device_unpack_offsets.push((i, offset));
                }
            }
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
            for a in texel {
                out.texels.push(TexelAccess { pc: a.pc, res: i, store: a.store, class: NumClass::Any, comps: a.comps, idxen: a.idxen, offset: a.offset, dynamic: a.offen || a.soffset != 128, own_format: a.own_format });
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
        decide(accesses, &[0, 1, 2], &|pc| accesses.iter().find(|a| a.pc == pc).map(|a| usize::from(a.srsrc / 4)), vertex, &mut NoEmissionVisits)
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
        // A byte offset in a register is a texel access with a dynamic offset (the raw route by byte position serves it, never a view).
        let mut d = access(2, F, IX_VERTEX);
        d.offen = true;
        let p = plan_of(&[d], true).unwrap();
        assert_eq!((p.forms.clone(), p.texels.iter().map(|t| t.dynamic).collect::<Vec<_>>()), (vec![(0, Form::Texel)], vec![true]));
        let mut d = access(2, F, IX_VERTEX);
        d.soffset = 8;
        assert_eq!(plan_of(&[d], true).unwrap().texels.iter().map(|t| t.dynamic).collect::<Vec<_>>(), vec![true]);
        assert_eq!(plan_of(&[access(2, F, IX_OTHER)], true).unwrap().texels.iter().map(|t| t.dynamic).collect::<Vec<_>>(), vec![false]);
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
    fn device_unpack_requires_aligned_complete_dwords_and_no_other_form() {
        let mut a = access(2, F, IX_VERTEX);
        a.own_format = Some(56);
        a.offset = 4;
        let mut b = a.clone();
        b.pc = 4;
        b.offset = 12;
        assert_eq!(plan_of(&[a.clone(), b.clone()], true).unwrap().device_unpack_offset(0), Some(12));
        assert_eq!(plan_of(&[a.clone()], false).unwrap().device_unpack_offset(0), Some(4));
        for bad in [
            Access { offset: 5, ..b.clone() },
            Access { offen: true, ..b.clone() },
            Access { soffset: 0, ..b.clone() },
            Access { own_format: Some(77), ..b.clone() },
            Access { own_format: Some(22), ..b.clone() },
            Access { own_format: None, ..b.clone() },
            Access { store: true, ..b.clone() },
        ] {
            assert_eq!(plan_of(&[a.clone(), bad], true).unwrap().device_unpack_offset(0), None);
        }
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

    // --- the raw texel buffer's pack and unpack, as a model of what `mem::raw_texel_access` emits (each function follows the shader's
    // operations, in its order) checked against the specifications' own formulas ---

    mod raw {
        use super::super::*;

        /// `r_low_bits`.
        fn low_bits(n: u32) -> u32 {
            (1u32 << n) - 1
        }

        // The conversions are the shader's own bodies (`mem::raw_decode`, `raw_encode`, `small_float_decode`, `small_float_encode`)
        // evaluated on Rust values (`mem::eval`).
        pub use crate::translate::mem::eval::{decode, encode, half_decode_ref as half_decode, ops, small_decode, small_encode};

        /// The `(offset, width)` of component `k` (`mem::raw_field`) of the layout word `lw` (the bind word's field).
        pub fn field(lw: u32, k: u32) -> (u32, u32) {
            let l2 = lw >> 2 & 3;
            let plain = 8 << (if l2 == 3 { 0 } else { l2 });
            if l2 == 3 {
                let p = RawPacked::from_code(lw >> RAW_PACKED_SHIFT & RAW_PACKED_MASK).unwrap();
                p.field(k as usize).unwrap_or(RawPacked::A2_10_10_10.field(k as usize).unwrap())
            } else {
                (k * plain, plain)
            }
        }

        /// The load of the element at byte `ea` of `buf` (dwords), as the shader reads it: the five dwords from the one the element starts in,
        /// each component's bits taken from the 64-bit word of the two dwords it lies in.
        pub fn load(lw: u32, ea: u32, buf: &[u32], dflt_w_float: bool) -> [u32; 4] {
            let comps = (lw & 3) + 1;
            let kind = lw >> 4 & 7;
            let dw = ea >> 2;
            let v5: Vec<u32> = (0..5).map(|j| buf.get((dw + j) as usize).copied().unwrap_or(0)).collect();
            let low_bits = (ea & 3) * 8;
            let mut out = [0u32; 4];
            for k in 0..4u32 {
                let (off, width) = field(lw, k);
                let pos = low_bits + off;
                let j = pos >> 5;
                let lo = v5[j.min(3) as usize];
                let hi = if j + 1 == 4 { v5[4] } else { v5[(j + 1).min(3) as usize] };
                let wide = u64::from(hi) << 32 | u64::from(lo);
                let raw = ((wide >> (pos & 31)) as u32) & (u32::MAX >> (32 - width));
                let v = decode(raw, width, kind);
                let integer = kind == 4 || kind == 5;
                let dflt = if k == 3 { if integer || !dflt_w_float { 1 } else { 1.0f32.to_bits() } } else { 0 };
                out[k as usize] = if k < comps { v } else { dflt };
            }
            out
        }

        /// The store of `vals` (the registers' 32 bits) as the element at byte `ea` of `buf`, as the shader writes it: the element's bits and
        /// the mask of them placed at its byte over up to five dwords; a dword it fills is stored, one it shares is an AND and an OR.
        pub fn store(lw: u32, ea: u32, vals: [u32; 4], buf: &mut [u32]) {
            let comps = (lw & 3) + 1;
            let kind = lw >> 4 & 7;
            let l2 = lw >> 2 & 3;
            let packed = l2 == 3;
            let plain_bits = 8u32 << if packed { 0 } else { l2 };
            let mut d = [0u32; 4];
            for k in 0..4u32 {
                let has = k < comps;
                let (off, width) = field(lw, k);
                let f = encode(vals[k as usize], width, kind);
                let (j, s) = (off >> 5, off & 31);
                let placed = f << s;
                for jj in 0..=k {
                    if has && j == jj {
                        d[jj as usize] |= placed;
                    }
                }
            }
            let elem_bits = if packed { 32 } else { comps * plain_bits };
            let sh = (ea & 3) * 8;
            let (mut pd, mut pm) = ([0u32; 5], [0u32; 5]);
            let (mut cd, mut cm) = (0u32, 0u32);
            for j in 0..4u32 {
                let n = elem_bits.saturating_sub(32 * j).min(32);
                let mj = if n == 32 { u32::MAX } else { low_bits(n) };
                for (v, p, c) in [(d[j as usize], &mut pd, &mut cd), (mj, &mut pm, &mut cm)] {
                    let moved = u64::from(v) << sh;
                    p[j as usize] = moved as u32 | *c;
                    *c = (moved >> 32) as u32;
                }
            }
            pd[4] = cd;
            pm[4] = cm;
            let dw = (ea >> 2) as usize;
            for j in 0..5 {
                if pm[j] == u32::MAX {
                    buf[dw + j] = pd[j];
                } else if pm[j] != 0 {
                    // The atomic AND then OR of `store_masked`.
                    buf[dw + j] &= !pm[j];
                    buf[dw + j] |= pd[j] & pm[j];
                }
            }
        }
    }

    /// The ISA's own conversion of a float to an integer (RDNA 2 ISA, V_CVT_U32_F32 and V_CVT_I32_F32: `D = (unsigned)S0.f`, truncation toward zero,
    /// out of range saturates, a NaN is 0), which Rust's `as` is, then the component's range.
    fn scaled_reference(v: f32, width: u32, signed: bool) -> u32 {
        let mask = u32::MAX >> (32 - width);
        if signed {
            let smax = (mask >> 1) as i32;
            ((v as i32).clamp(-smax - 1, smax) as u32) & mask
        } else {
            (v as u32).min(mask)
        }
    }

    /// A store of a scaled format (USCALED kind 2, SSCALED kind 3) of every component width: the ISA's float to integer conversion, saturated
    /// to the component, over a sweep of values that holds every edge (zero, signs, fractions, the width's range and one past it, 2^31 and 2^32 and
    /// their neighbours, infinities, NaN), against the reference; and the spec's own values for an 8-bit component.
    #[test]
    fn a_scaled_store_is_the_isas_float_to_integer_conversion_saturated_to_the_component() {
        let mut vals: Vec<f32> = vec![
            0.0, -0.0, 0.25, 0.5, 0.75, 0.999_999, 1.0, 1.5, 2.7, -0.25, -0.5, -1.0, -1.5, -2.7, 126.9, 127.0, 127.5, 128.0, 129.0, -127.5, -128.0, -128.5, -129.0, 253.9, 254.0, 255.0,
            255.9, 256.0, 257.0, 511.0, 512.0, 1023.0, 1023.9, 1024.0, 32767.0, 32767.9, 32768.0, 32769.0, -32768.0, -32769.0, 65534.0, 65535.0, 65535.9, 65536.0, 1.0e9,
            2147483520.0, 2147483648.0, -2147483648.0, -2147483904.0, 4294967040.0, 4294967296.0, 1.0e10, -1.0e10, 3.4e38, -3.4e38, f32::MAX, f32::MIN, 1.0e-30, -1.0e-30,
            f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN, f32::from_bits(0x7FC0_0001), f32::from_bits(0xFFA0_0000),
        ];
        for w in [2u32, 8, 10, 16] {
            let m = (1u32 << w) as f32;
            vals.extend([m - 2.0, m - 1.0, m, m + 1.0, -m, -m / 2.0, -m / 2.0 + 1.0, -m / 2.0 - 1.0, m / 2.0 - 1.0, m / 2.0]);
        }
        for w in [2u32, 8, 10, 16] {
            for &v in &vals {
                assert_eq!(raw::encode(v.to_bits(), w, 2), scaled_reference(v, w, false), "USCALED width {w} value {v:e}");
                assert_eq!(raw::encode(v.to_bits(), w, 3), scaled_reference(v, w, true), "SSCALED width {w} value {v:e}");
            }
        }
        // The values the owner's list names, for an 8-bit component (R8_USCALED, R8_SSCALED).
        let ins = [0.0f32, 1.0, 254.0, 255.0, 256.0, -1.0, 2.7, f32::NAN, f32::INFINITY];
        let (want_u, want_s) = ([0u32, 1, 254, 255, 255, 0, 2, 0, 255], [0u32, 1, 127, 127, 127, 0xFF, 2, 0, 127]);
        for (k, v) in ins.iter().enumerate() {
            assert_eq!(raw::encode(v.to_bits(), 8, 2), want_u[k], "R8_USCALED {v}");
            assert_eq!(raw::encode(v.to_bits(), 8, 3), want_s[k], "R8_SSCALED {v}");
            // Through the element glue of a whole R8 element in a buffer: the stored byte, and a load of it as the integer converted to a float.
            for (id, want, signed) in [(3u16, want_u[k], false), (4, want_s[k], true)] {
                let (lw, _) = raw_word_of(id).unwrap();
                let mut buf = vec![0xA5A5_A5A5u32; 2];
                raw::store(lw, 1, [v.to_bits(), 0, 0, 0], &mut buf);
                assert_eq!(buf[0], 0xA5A5_A5A5 & !0xFF00 | want << 8, "format {id} value {v}: only the element's byte changes");
                assert_eq!(buf[1], 0xA5A5_A5A5);
                let got = raw::load(lw, 1, &buf, true)[0];
                let int = if signed { want as u8 as i8 as f32 } else { want as f32 };
                assert_eq!(f32::from_bits(got), int, "format {id} value {v}: a load gives the stored integer as a float");
            }
        }
        // The signed twin is the SINT twin's bits: a SSCALED store packs as SINT does (the low `b` bits of the two's complement integer).
        for w in [2u32, 8, 10, 16] {
            for i in -(1i32 << (w - 1))..(1 << (w - 1)).min(1 << 10) {
                assert_eq!(raw::encode((i as f32).to_bits(), w, 3), raw::encode(i as u32, w, 5), "width {w} value {i}");
            }
            for i in 0..(1u32 << w).min(1 << 10) {
                assert_eq!(raw::encode((i as f32).to_bits(), w, 2), raw::encode(i, w, 4), "width {w} value {i}");
            }
        }
    }

    /// The scaled conversion is in a branch on the bind word's number format (`mem::raw_encode`, `a_when`): a store of a kind that is not scaled
    /// (UNORM 0, SNORM 1, UINT 4, SINT 5, FLOAT 6) skips it. Over every component width and a sweep of values, the non-scaled kinds give the bytes
    /// of the specifications' own formulas (Vulkan, "Conversion from Floating-Point to Normalized Fixed-Point": clamp, scale, round to nearest even;
    /// an integer keeps its low bits; the half float and the single), as they did before the branch; and the instructions a store runs (counted by
    /// `mem::eval`, one for each operation of the shader, four for a branch) are fewer on the non-scaled path by the conversion's own.
    #[test]
    fn a_store_of_a_kind_that_is_not_scaled_skips_the_scaled_conversion() {
        let mut vals: Vec<f32> = vec![
            0.0, -0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.7, -0.25, -0.5, -1.0, -1.5, 126.9, 127.5, 255.0, 255.9, 256.0, 1023.0, 1.0e9, -1.0e9, f32::MAX, f32::MIN,
            f32::INFINITY, f32::NEG_INFINITY, 1.0e-30, 0.123_456_7, 0.999_999, 0.333_333_34, 0.5e-3, 0.5 / 255.0, 1.5 / 255.0,
        ];
        vals.extend((0..64).map(|i| i as f32 / 63.0 * 2.0 - 1.0));
        for w in [2u32, 8, 10, 16] {
            let mask = u32::MAX >> (32 - w);
            let smax = (mask >> 1) as f32;
            for &v in &vals {
                let want_unorm = (v.clamp(0.0, 1.0) * mask as f32).round_ties_even() as u32;
                assert_eq!(raw::encode(v.to_bits(), w, 0), want_unorm, "UNORM width {w} value {v:e}");
                let want_snorm = ((v.clamp(-1.0, 1.0) * smax).round_ties_even() as i32 as u32) & mask;
                assert_eq!(raw::encode(v.to_bits(), w, 1), want_snorm, "SNORM width {w} value {v:e}");
            }
            for bits in [0u32, 1, 2, 3, mask, mask >> 1, (mask >> 1) + 1, 0x8000_0000, 0xFFFF_FFFF, 0x1234_5678, 0xDEAD_BEEF] {
                assert_eq!(raw::encode(bits, w, 4), bits & mask, "UINT width {w} bits {bits:#x}");
                assert_eq!(raw::encode(bits, w, 5), bits & mask, "SINT width {w} bits {bits:#x}");
            }
        }
        for &v in &vals {
            assert_eq!(raw::encode(v.to_bits(), 32, 6), v.to_bits(), "FLOAT width 32 value {v:e}");
        }
        for (v, half) in [(1.0f32, 0x3C00u32), (0.5, 0x3800), (-2.0, 0xC000), (0.0, 0)] {
            assert_eq!(raw::encode(v.to_bits(), 16, 6), half, "FLOAT width 16 value {v}");
        }
        // The instructions of one component's conversion on each path, for every width. The scaled kinds run the test, the branch and the
        // conversion; the others the test and the branch only. Before the branch every kind ran the conversion (the scaled path's count less
        // the test and the branch's six, and less the two of choosing the sign, which the one conversion body lacked): `before = scaled - 8`.
        for w in [2u32, 8, 10, 16, 32] {
            let count = |v: u32, kind: u32| {
                let start = raw::ops();
                raw::encode(v, w, kind);
                raw::ops() - start
            };
            let skipped: Vec<u64> = [0u32, 1, 4, 5, 6, 7].iter().map(|&k| count(0x3F80_0000, k)).collect();
            let taken = [count(0x3F80_0000, 2), count(0x3F80_0000, 3)];
            assert!(skipped.iter().all(|&n| n == skipped[0]), "width {w}: the skipped path costs the same for every kind: {skipped:?}");
            assert_eq!(taken[0], taken[1], "width {w}: the two scaled kinds run the same instructions");
            let before = taken[0] - 8;
            assert!(taken[0] - skipped[0] >= 20, "width {w}: the conversion is the branch's: skipped {} taken {}", skipped[0], taken[0]);
            assert!(skipped[0] + 15 <= before, "width {w}: a store that is not scaled runs {} instructions against {} before", skipped[0], before);
            eprintln!("raw_encode width {w}: before {before} instructions for every kind; now {} not scaled, {} scaled", skipped[0], taken[0]);
        }
    }

    fn word_of(id: u16) -> u32 {
        raw_word_of(id).unwrap().0
    }

    #[test]
    fn every_mapped_format_has_a_raw_word_and_a_packed_one_names_its_fields() {
        // Every format with fields of its own: 1 to 77 (30 to 35, 37 to 49 are the packed ones Vulkan has no texel format of, served by the raw
        // route alone, covdesc2v2).
        for id in 1..=77u16 {
            let (w, kind) = raw_word_of(id).unwrap_or_else(|| panic!("format {id}"));
            assert_eq!(w >> 4 & 7, kind as u32, "format {id}");
            let f = crate::format::gfx10(id).unwrap();
            assert_eq!((w & 3) + 1, f.components() as u32, "format {id}");
            let packed = w >> 2 & 3 == RAW_PACKED_LOG2;
            assert_eq!(packed, matches!(id, 30..=55), "format {id}");
            // The fields of every component the format has are the table's, in order from bit 0, without a gap.
            let mut at = 0;
            for k in 0..f.components() {
                let (off, width) = raw::field(w, k as u32);
                assert_eq!((off, width), (at, u32::from(f.bits[k])), "format {id} component {k}");
                at += width;
            }
        }
        // No other format has one: the ids no source names and the sRGB, block and depth ones.
        for id in [0u16, 78, 127, 128, 130, 131, 132, 133, 169] {
            assert_eq!(raw_word_of(id), None, "format {id}");
        }
        assert_eq!(raw_packed_of(36), Some((RawPacked::F10_11_11, RawKind::Float)));
        assert_eq!(raw_packed_of(54), Some((RawPacked::A2_10_10_10, RawKind::Uint)));
        // (The four layouts and every number format of the ids Vulkan has no texel format of, ISA Table 47.)
        for (id, p, k) in [(30u16, RawPacked::F10_11_11, RawKind::Unorm), (31, RawPacked::F10_11_11, RawKind::Snorm), (32, RawPacked::F10_11_11, RawKind::Uscaled),
            (33, RawPacked::F10_11_11, RawKind::Sscaled), (34, RawPacked::F10_11_11, RawKind::Uint), (35, RawPacked::F10_11_11, RawKind::Sint),
            (37, RawPacked::P11_11_10, RawKind::Unorm), (38, RawPacked::P11_11_10, RawKind::Snorm), (39, RawPacked::P11_11_10, RawKind::Uscaled),
            (40, RawPacked::P11_11_10, RawKind::Sscaled), (41, RawPacked::P11_11_10, RawKind::Uint), (42, RawPacked::P11_11_10, RawKind::Sint),
            (43, RawPacked::P11_11_10, RawKind::Float), (44, RawPacked::P10_10_10_2, RawKind::Unorm), (45, RawPacked::P10_10_10_2, RawKind::Snorm),
            (46, RawPacked::P10_10_10_2, RawKind::Uscaled), (47, RawPacked::P10_10_10_2, RawKind::Sscaled), (48, RawPacked::P10_10_10_2, RawKind::Uint),
            (49, RawPacked::P10_10_10_2, RawKind::Sint)] {
            assert_eq!(raw_packed_of(id), Some((p, k)), "format {id}");
            assert_eq!(RawPacked::from_code(p as u32), Some(p));
        }
    }

    #[test]
    fn the_unsigned_small_floats_are_the_data_format_specifications() {
        // Data Format Specification, 10.2 and 10.3: V = 0, 2^-14 * M / 2^mb, 2^(E - 15) * (1 + M / 2^mb), Inf, NaN.
        for mb in [6u32, 5] {
            for n in 0..(1u32 << (mb + 5)) {
                let (ex, m) = (n >> mb, n & ((1 << mb) - 1));
                let d = raw::small_decode(n, mb);
                let want = match ex {
                    0 => 2f64.powi(-14) * f64::from(m) / f64::from(1 << mb),
                    31 if m == 0 => f64::INFINITY,
                    31 => f64::NAN,
                    _ => 2f64.powi(ex as i32 - 15) * (1.0 + f64::from(m) / f64::from(1 << mb)),
                };
                assert!(if want.is_nan() { d.is_nan() } else { f64::from(d) == want }, "mb {mb} n {n}: {d} vs {want}");
                // Every representable value comes back as itself (a NaN as a NaN).
                let back = raw::small_encode(d.to_bits(), mb);
                if want.is_nan() {
                    assert!(back >> mb == 31 && back & ((1 << mb) - 1) != 0, "NaN {n}");
                } else {
                    assert_eq!(back, n, "mb {mb} n {n}");
                }
            }
            // Vulkan, "Floating-Point Format Conversions": a negative value, and negative infinity, is converted to zero in an unsigned
            // format; positive infinity stays; a NaN stays a NaN; a value larger than any representable one is the largest finite one.
            for v in [-0.0f32, -1.0, -1e-30, f32::NEG_INFINITY, -65504.0] {
                assert_eq!(raw::small_encode(v.to_bits(), mb), 0, "{v}");
            }
            assert_eq!(raw::small_encode(f32::INFINITY.to_bits(), mb), 31 << mb);
            let nan = raw::small_encode(f32::NAN.to_bits(), mb);
            assert!(nan >> mb == 31 && nan & ((1 << mb) - 1) != 0);
            let maxfin = 30 << mb | ((1 << mb) - 1);
            assert_eq!(raw::small_encode(1e30f32.to_bits(), mb), maxfin);
            assert_eq!(raw::small_encode(f32::MAX.to_bits(), mb), maxfin);
            // Between two representable values: the nearer; a tie to the even one. 1 + 0.5 ulp (M = 0 and 1): even is M = 0.
            let ulp = 2f32.powi(-(mb as i32));
            assert_eq!(raw::small_encode((1.0 + ulp * 0.5).to_bits(), mb), 15 << mb);
            assert_eq!(raw::small_encode((1.0 + ulp * 0.5001).to_bits(), mb), 15 << mb | 1);
            assert_eq!(raw::small_encode((1.0 + ulp * 1.5).to_bits(), mb), 15 << mb | 2);
            // The denormal range: the smallest step is 2^-14 / 2^mb; half of it is a tie to 0; a bit more is 1; 2^-14 is the smallest normal.
            let step = 2f32.powi(-14 - mb as i32);
            assert_eq!(raw::small_encode((step * 0.5).to_bits(), mb), 0);
            assert_eq!(raw::small_encode((step * 0.51).to_bits(), mb), 1);
            assert_eq!(raw::small_encode((step * 1.5).to_bits(), mb), 2);
            assert_eq!(raw::small_encode(2f32.powi(-14).to_bits(), mb), 1 << mb);
            assert_eq!(raw::small_encode((2f32.powi(-14) - step * 0.4).to_bits(), mb), 1 << mb);
            assert_eq!(raw::small_encode(1e-40f32.to_bits(), mb), 0);
        }
    }

    #[test]
    fn the_normalized_integer_and_half_conversions_are_vulkans() {
        // Vulkan, "Conversion from Normalized Fixed-Point to Floating-Point" and back, for every code of every width the layouts have.
        for w in [2u32, 8, 10, 16] {
            let max = (1u64 << w) - 1;
            let codes: Vec<u32> = if w == 16 { (0..=max as u32).step_by(7).chain([0, 1, 32767, 32768, 65535]).collect() } else { (0..=max as u32).collect() };
            for c in codes {
                let un = f32::from_bits(raw::decode(c, w, 0));
                assert_eq!(un, c as f32 / max as f32, "unorm {w} {c}");
                assert_eq!(raw::encode(un.to_bits(), w, 0), c, "unorm {w} {c}");
                let sx = (c << (32 - w)) as i32 >> (32 - w);
                let sn = f32::from_bits(raw::decode(c, w, 1));
                let smax = (1i64 << (w - 1)) - 1;
                assert_eq!(sn, (sx as f32 / smax as f32).max(-1.0), "snorm {w} {c}");
                // The one code outside the range (-2^(w-1)) is -1.0, and stores back as -(2^(w-1) - 1).
                let back = raw::encode(sn.to_bits(), w, 1);
                let want = if sx as i64 == -(smax + 1) { (-smax) as i32 } else { sx };
                assert_eq!(back, want as u32 & (u32::MAX >> (32 - w)), "snorm {w} {c}");
                assert_eq!(raw::decode(c, w, 2), (c as f32).to_bits());
                assert_eq!(raw::decode(c, w, 3), (sx as f32).to_bits());
                assert_eq!(raw::decode(c, w, 4), c);
                assert_eq!(raw::decode(c, w, 5), sx as u32);
                // An integer stores as its low bits.
                assert_eq!(raw::encode(c, w, 4), c);
                assert_eq!(raw::encode(sx as u32, w, 5), c);
            }
            // Out of range: clamped, a NaN is 0.
            assert_eq!(raw::encode(2.0f32.to_bits(), w, 0), max as u32);
            assert_eq!(raw::encode((-1.0f32).to_bits(), w, 0), 0);
            assert_eq!(raw::encode(f32::NAN.to_bits(), w, 0), 0);
            assert_eq!(raw::encode(5.0f32.to_bits(), w, 1), (max >> 1) as u32);
            assert_eq!(raw::encode((-5.0f32).to_bits(), w, 1), (1u32 << (w - 1)) + 1);
            // Rounded to nearest, a tie to even.
            if w == 8 {
                assert_eq!(raw::encode((0.5f32 / 255.0).to_bits(), w, 0), 0);
                assert_eq!(raw::encode((1.5f32 / 255.0).to_bits(), w, 0), 2);
                assert_eq!(raw::encode((0.51f32 / 255.0).to_bits(), w, 0), 1);
            }
        }
        // Half (Data Format Specification, 10.1): every pattern decodes to the formula and the finite ones store back as themselves.
        for n in 0..=0xFFFFu32 {
            let (s, e, m) = (n >> 15, n >> 10 & 31, n & 1023);
            let d = raw::half_decode(n);
            let mag = match e {
                0 => 2f64.powi(-14) * f64::from(m) / 1024.0,
                31 => f64::NAN,
                _ => 2f64.powi(e as i32 - 15) * (1.0 + f64::from(m) / 1024.0),
            };
            let want = if s == 1 { -mag } else { mag };
            if e == 31 && m != 0 {
                assert!(d.is_nan());
                continue;
            }
            if e == 31 {
                assert!(d.is_infinite() && d.is_sign_negative() == (s == 1));
            } else {
                assert_eq!(f64::from(d), want, "half {n:#x}");
            }
            assert_eq!(raw::encode(d.to_bits(), 16, 6), n, "half {n:#x}");
            assert_eq!(raw::decode(n, 16, 6), d.to_bits());
        }
        // A single is its own bits.
        for v in [0.0f32, -0.0, 1.5, -3.25e20, f32::INFINITY] {
            assert_eq!(raw::decode(v.to_bits(), 32, 6), v.to_bits());
            assert_eq!(raw::encode(v.to_bits(), 32, 6), v.to_bits());
        }
        // Integers of 32 bits are as they are.
        assert_eq!(raw::decode(0x8000_0000, 32, 5), 0x8000_0000);
        assert_eq!(raw::encode(0xDEAD_BEEF, 32, 4), 0xDEAD_BEEF);
    }

    /// A load and a store per format family, through the element glue of the shader (position, fields, defaults, the dword or masked write)
    /// over a buffer whose other bytes must stay as they are.
    #[test]
    fn a_load_and_a_store_of_each_format_family_round_trip_and_leave_the_neighbours_alone() {
        let f = |x: f32| x.to_bits();
        let cases: Vec<(u16, [u32; 4], [u32; 4])> = vec![
            // 8-bit: R8 UNORM (1), R8G8 SNORM (15), R8G8B8A8 UNORM (56), SNORM (57), UINT (60), SINT (61).
            (1, [f(1.0), 0, 0, 0], [f(1.0), 0, 0, f(1.0)]),
            (15, [f(-1.0), f(1.0), 0, 0], [f(-1.0), f(1.0), 0, f(1.0)]),
            (56, [f(0.0), f(1.0), f(0.5019608), f(1.0)], [f(0.0), f(1.0), f(0.5019608), f(1.0)]),
            (57, [f(-1.0), f(0.0), f(1.0), f(-1.0)], [f(-1.0), f(0.0), f(1.0), f(-1.0)]),
            (60, [0, 7, 200, 255], [0, 7, 200, 255]),
            (61, [(-128i32) as u32, 5, (-1i32) as u32, 127], [(-128i32) as u32, 5, (-1i32) as u32, 127]),
            // 16-bit: R16 SINT (12), R16 FLOAT (13), R16G16 UNORM (23), R16G16B16A16 FLOAT (71), UINT (69).
            (12, [(-300i32) as u32, 0, 0, 0], [(-300i32) as u32, 0, 0, 1]),
            (13, [f(-2.5), 0, 0, 0], [f(-2.5), 0, 0, f(1.0)]),
            (23, [f(1.0), f(0.0), 0, 0], [f(1.0), f(0.0), 0, f(1.0)]),
            (71, [f(1.0), f(-0.5), f(65504.0), f(0.25)], [f(1.0), f(-0.5), f(65504.0), f(0.25)]),
            (69, [1, 65535, 300, 0], [1, 65535, 300, 0]),
            // 32-bit: R32_FLOAT (22), R32G32B32_FLOAT (74), R32G32_UINT (62), R32G32B32A32_SINT (76).
            (22, [f(3.5), 0, 0, 0], [f(3.5), 0, 0, f(1.0)]),
            (74, [f(1.0), f(2.0), f(3.0), 0], [f(1.0), f(2.0), f(3.0), f(1.0)]),
            (62, [u32::MAX, 4, 0, 0], [u32::MAX, 4, 0, 1]),
            (76, [(-5i32) as u32, 6, (-7i32) as u32, 8], [(-5i32) as u32, 6, (-7i32) as u32, 8]),
            // Packed: 10_11_11_FLOAT (36); 2_10_10_10 UNORM (50), SNORM (51), UINT (54), SINT (55).
            (36, [f(1.0), f(0.5), f(2.0), 0], [f(1.0), f(0.5), f(2.0), f(1.0)]),
            (50, [f(1.0), f(0.0), f(1.0), f(1.0)], [f(1.0), f(0.0), f(1.0), f(1.0)]),
            (51, [f(-1.0), f(1.0), f(0.0), f(-1.0)], [f(-1.0), f(1.0), f(0.0), f(-1.0)]),
            (54, [1023, 0, 512, 3], [1023, 0, 512, 3]),
            (55, [(-512i32) as u32, 511, (-1i32) as u32, (-2i32) as u32], [(-512i32) as u32, 511, (-1i32) as u32, (-2i32) as u32]),
            // Scaled (a store converts a float as V_CVT_U32_F32 / V_CVT_I32_F32 do, then saturates; integral values in range come back): 8-bit
            // R8 (3, 4), R8G8 (16, 17), R8G8B8A8 (58, 59); 16-bit R16 (9, 10), R16G16 (25, 26), R16G16B16A16 (67, 68); packed 2_10_10_10 (52, 53).
            (3, [f(255.0), 0, 0, 0], [f(255.0), 0, 0, f(1.0)]),
            (4, [f(-128.0), 0, 0, 0], [f(-128.0), 0, 0, f(1.0)]),
            (16, [f(7.0), f(200.0), 0, 0], [f(7.0), f(200.0), 0, f(1.0)]),
            (17, [f(-1.0), f(127.0), 0, 0], [f(-1.0), f(127.0), 0, f(1.0)]),
            (58, [f(0.0), f(1.0), f(254.0), f(255.0)], [f(0.0), f(1.0), f(254.0), f(255.0)]),
            (59, [f(-128.0), f(-1.0), f(0.0), f(127.0)], [f(-128.0), f(-1.0), f(0.0), f(127.0)]),
            (9, [f(65535.0), 0, 0, 0], [f(65535.0), 0, 0, f(1.0)]),
            (10, [f(-32768.0), 0, 0, 0], [f(-32768.0), 0, 0, f(1.0)]),
            (25, [f(300.0), f(65535.0), 0, 0], [f(300.0), f(65535.0), 0, f(1.0)]),
            (26, [f(-300.0), f(32767.0), 0, 0], [f(-300.0), f(32767.0), 0, f(1.0)]),
            (67, [f(1.0), f(2.0), f(65535.0), f(0.0)], [f(1.0), f(2.0), f(65535.0), f(0.0)]),
            (68, [f(-1.0), f(-32768.0), f(32767.0), f(5.0)], [f(-1.0), f(-32768.0), f(32767.0), f(5.0)]),
            (52, [f(1023.0), f(0.0), f(512.0), f(3.0)], [f(1023.0), f(0.0), f(512.0), f(3.0)]),
            (53, [f(-512.0), f(511.0), f(-1.0), f(-2.0)], [f(-512.0), f(511.0), f(-1.0), f(-2.0)]),
        ];
        for (id, put, want) in cases {
            let (lw, kind) = raw_word_of(id).unwrap();
            let fm = crate::format::gfx10(id).unwrap();
            let bytes = fm.bytes();
            let float_valued = !matches!(kind, RawKind::Uint | RawKind::Sint);
            // Three elements in a row; the middle one is written; the others keep the marker bytes.
            for slot in 0..3u32 {
                let ea = slot * bytes;
                let mut buf = vec![0xA5A5_A5A5u32; 16];
                let before = buf.clone();
                raw::store(lw, ea, put, &mut buf);
                // Only the element's own bytes changed.
                let bytes_of = |b: &[u32]| b.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
                let (a, b) = (bytes_of(&before), bytes_of(&buf));
                for i in 0..a.len() {
                    if (i as u32) < ea || (i as u32) >= ea + bytes {
                        assert_eq!(a[i], b[i], "format {id} slot {slot}: byte {i} outside the element changed");
                    }
                }
                let got = raw::load(lw, ea, &buf, float_valued);
                for k in 0..4 {
                    // (A float value that is not exactly representable is compared as the format rounds it: the cases are exact ones.)
                    assert_eq!(got[k], want[k], "format {id} slot {slot} component {k}: {:#x} vs {:#x}", got[k], want[k]);
                }
            }
        }
    }

    /// An element at any byte position (a stride or a constant offset that is not a whole number of elements puts it off a dword boundary,
    /// across dwords): a store changes only its own bytes and a load gives it back, for every format with a raw layout, at every byte of a
    /// dword (and a stride of three bytes, so that neighbours share dwords).
    #[test]
    fn an_element_at_any_byte_position_is_stored_and_loaded_whole() {
        let f = |x: f32| x.to_bits();
        for id in 0..=255u16 {
            let Some((lw, kind)) = raw_word_of(id) else { continue };
            let fm = crate::format::gfx10(id).unwrap();
            let bytes = fm.bytes();
            // Integer values that fit every width; floats and normalized values of exact ones.
            let put: [u32; 4] = match kind {
                RawKind::Uint => [1, 2, 3, 1],
                RawKind::Sint => [(-1i32) as u32, 1, (-2i32) as u32, 0],
                _ => [f(0.0), f(1.0), f(0.0), f(1.0)],
            };
            for ea in 0..=11u32 {
                let mut buf = vec![0xA5A5_A5A5u32; 12];
                let before = buf.clone();
                raw::store(lw, ea, put, &mut buf);
                let bytes_of = |b: &[u32]| b.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
                let (a, b) = (bytes_of(&before), bytes_of(&buf));
                for i in 0..a.len() {
                    if (i as u32) < ea || (i as u32) >= ea + bytes {
                        assert_eq!(a[i], b[i], "format {id} at byte {ea}: byte {i} outside the element changed");
                    }
                }
                let got = raw::load(lw, ea, &buf, !matches!(kind, RawKind::Uint | RawKind::Sint));
                let comps = (lw & 3) + 1;
                for k in 0..comps.min(fm.components() as u32) as usize {
                    assert_eq!(got[k], put[k], "format {id} at byte {ea} component {k}");
                }
            }
        }
    }

    /// Two invocations writing the two halves of one dword (R8, R16, R8G8 elements) in either order never tear each other.
    #[test]
    fn elements_that_share_a_dword_are_written_without_tearing_each_other() {
        for (id, put_a, put_b) in [(5u16, 0x11u32, 0x22u32), (6, 0x81, 0xEE), (12, 0x1234, 0x5678), (11, 0x8001, 0xFFEE), (19, 0x77, 0x99), (18, 0x03, 0xF0)] {
            let (lw, _) = raw_word_of(id).unwrap();
            let bytes = crate::format::gfx10(id).unwrap().bytes();
            let per_dword = 4 / bytes;
            // (Integer formats: the registers are the integer's bits.) Each element of the dword gets its own value.
            let vals = |e: u32| [put_a.wrapping_add(e * (put_b - put_a)) & if bytes == 1 { 0xFF } else { 0xFFFF }, put_b & 0x7F, 0, 0];
            let comps = (lw & 3) + 1;
            let mask = if bytes == 1 { 0xFF } else { 0xFFFF };
            for order in [(0..per_dword).collect::<Vec<_>>(), (0..per_dword).rev().collect()] {
                let mut buf = vec![0u32; 2];
                for &e in &order {
                    raw::store(lw, e * bytes, vals(e), &mut buf);
                }
                for e in 0..per_dword {
                    let got = raw::load(lw, e * bytes, &buf, true);
                    let want = vals(e);
                    for k in 0..comps as usize {
                        let w = crate::format::gfx10(id).unwrap().bits[k] as u32;
                        let m = u32::MAX >> (32 - w);
                        let sext = |x: u32| ((x << (32 - w)) as i32 >> (32 - w)) as u32;
                        let kind = lw >> 4 & 7;
                        assert_eq!(got[k], if kind == 5 { sext(want[k] & m) } else { want[k] & m & mask }, "format {id} element {e} component {k}");
                    }
                }
                assert_eq!(buf[1], 0, "the next dword is not touched");
            }
        }
    }
}
