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
    /// A vertex attribute fetch whose value the code uses as no one class or as two.
    pub const ATTR_CLASS_UNKNOWN: &str = "vertex_attr_class_unknown";
    /// A texel buffer access whose value the code uses as no one class or as two.
    pub const TEXEL_CLASS_UNKNOWN: &str = "texel_class_unknown";
    /// The accesses of one V# need two classes.
    pub const TEXEL_CLASS_MIXED: &str = "texel_class_mixed";
    /// A texel buffer access with a VGPR byte offset, an SGPR byte offset or a stored-through resource whose accesses cannot be
    /// proven whole elements.
    pub const TEXEL_OFFSET_NOT_ELEMENT: &str = "texel_offset_not_element";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Attribute,
    Texel,
}

/// One vertex attribute: a formatted load that is a vertex input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttrFetch {
    pub pc: u32,
    /// The V# resource.
    pub res: usize,
    /// The vertex input Location, in program order of the attribute loads.
    pub location: u32,
    pub class: NumClass,
    /// Components the instruction takes (1 to 4).
    pub comps: u8,
    /// The index is the instance id (instance rate), else the vertex id.
    pub instance: bool,
    /// The instruction's byte offset: the attribute's offset in the binding.
    pub offset: u32,
    /// MTBUF: the instruction's own unified format.
    pub own_format: Option<u16>,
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
}

impl FormatPlan {
    pub fn form_of(&self, res: usize) -> Option<Form> {
        self.forms.iter().find(|(r, _)| *r == res).map(|(_, f)| *f)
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

/// An attribute-form load: an index that is the vertex or instance id as it started, no byte offset in a register.
fn attribute_like(a: &Access) -> bool {
    !a.store && a.idxen && !a.offen && a.soffset == 128 && (a.index == IX_VERTEX || a.index == IX_INSTANCE)
}

/// The form of each formatted resource of a program and its accesses. `vertex`: the vertex stage.
///
/// Cost: compile time (one data flow over the program, `export_class::fetch_accesses`), once per program.
pub fn format_plan(code: &[Inst], plan: &Plan, vertex: bool) -> Result<FormatPlan, &'static str> {
    let mut out = FormatPlan::default();
    if !plan.resources.iter().any(|r| r.kind == ResKind::Buffer && r.formatted) {
        return Ok(out);
    }
    let accesses = export_class::fetch_accesses(code, vertex);
    let res_of = |a: &Access| plan.inst_res.get(&a.pc).map(|&(r, _)| r);
    for a in &accesses {
        if a.lds || a.tfe {
            return Err(refusal::LDS_TFE);
        }
        if a.d16 {
            return Err(refusal::D16);
        }
    }
    for (i, r) in plan.resources.iter().enumerate() {
        if r.kind != ResKind::Buffer || !r.formatted {
            continue;
        }
        let mine: Vec<&Access> = accesses.iter().filter(|a| res_of(a) == Some(i)).collect();
        if mine.is_empty() {
            continue;
        }
        if vertex && mine.iter().all(|a| attribute_like(a)) {
            out.forms.push((i, Form::Attribute));
            for a in mine {
                let class = access_class(a).ok_or(refusal::ATTR_CLASS_UNKNOWN)?;
                out.attrs.push(AttrFetch { pc: a.pc, res: i, location: 0, class, comps: a.comps, instance: a.index == IX_INSTANCE, offset: a.offset, own_format: a.own_format });
            }
        } else {
            out.forms.push((i, Form::Texel));
            let mut first: Option<NumClass> = None;
            for a in mine {
                if a.offen || a.soffset != 128 {
                    return Err(refusal::TEXEL_OFFSET_NOT_ELEMENT);
                }
                let class = access_class(a).ok_or(refusal::TEXEL_CLASS_UNKNOWN)?;
                if *first.get_or_insert(class) != class {
                    return Err(refusal::TEXEL_CLASS_MIXED);
                }
                out.texels.push(TexelAccess { pc: a.pc, res: i, store: a.store, class, comps: a.comps, idxen: a.idxen, offset: a.offset, own_format: a.own_format });
            }
        }
    }
    out.attrs.sort_by_key(|a| a.pc);
    for (n, a) in out.attrs.iter_mut().enumerate() {
        a.location = n as u32;
    }
    out.texels.sort_by_key(|t| t.pc);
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
