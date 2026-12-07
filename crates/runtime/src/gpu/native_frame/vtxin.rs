//! The vertex input state of a draw: the vertex stage's formatted loads that are vertex attributes (`rdna::translate::fmtplan`),
//! given to the card's own vertex input unit.
//!
//! The translated vertex stage reads each such load as an `Input` variable at the attribute's Location. The draw sets the
//! attribute formats and offsets from the V#s the stage's formatted loads go through (`vkCmdSetVertexInputEXT`, dynamic state of
//! shader objects: "Fetching Vertex Input Attribute", VK_EXT_vertex_input_dynamic_state) and binds each V#'s range as a vertex
//! buffer of its size (`vkCmdBindVertexBuffers2`, sizes without strides), so one shader serves every format and the card
//! converts. A fetch outside a binding's size reads zero (Vulkan robust buffer access, `robustBufferAccess`), as an index past
//! the V#'s NUM_RECORDS does (RDNA 2 ISA, Table 35).
//!
//! Cost per draw: one pass over the stage's attributes (a few) and a comparison with the last draw's input; the two commands are
//! recorded only when the input or its buffers change.

use super::draw::{refusal, StageIo};
use super::fmtbuf::{self, Limits};
use super::issue::seam::BufRef;
use crate::gpu::desc::Resolved;
use ash::vk;
use rdna::translate::fmtplan::Form;

/// One vertex input binding (a V#'s range).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub binding: u32,
    pub stride: u32,
    pub instance: bool,
}

/// One vertex attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attr {
    pub location: u32,
    pub binding: u32,
    pub format: vk::Format,
    pub offset: u32,
}

/// A draw's vertex input: the bindings, the attributes and each binding's buffer, offset and size.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VertexInput {
    pub bindings: Vec<Binding>,
    pub attrs: Vec<Attr>,
    pub buffers: Vec<(vk::Buffer, u64, u64)>,
}

impl VertexInput {
    pub fn is_empty(&self) -> bool {
        self.attrs.is_empty()
    }
}

/// The vertex input of a vertex stage: one binding per attribute V# (a resource in the `Form::Attribute` form), one attribute per
/// attribute load. `placed` finds the device buffer of a guest range; `supports` the buffer features of a format. Refused by name:
/// a V# whose layout is AMD's swizzled one, a format or swizzle with no Vulkan form, a class the code does not use the value as,
/// a stride, offset or alignment past what the device takes, an instance-rate attribute under a draw with a first instance (the
/// shader's instance id counts from 0, Vulkan's attribute fetch from the first instance), more attributes than the device takes.
pub fn of_stage(io: &StageIo, limits: &Limits, first_instance: u32, placed: &dyn Fn(u64, u64) -> Option<BufRef>, supports: &dyn Fn(vk::Format) -> bool) -> Result<VertexInput, &'static str> {
    let mut out = VertexInput::default();
    for &(res, form) in &io.fmt.forms {
        if form != Form::Attribute {
            continue;
        }
        let Some(Resolved::Buffer(v)) = io.resources.get(res) else { return Err(refusal::BINDING_MISMATCH) };
        if fmtbuf::swizzled(v) {
            return Err(fmtbuf::refusal::SWIZZLED_ADDRESSING);
        }
        let (range, stride, _) = io.buffer(res)?;
        let at = placed(range.base, range.len).ok_or(refusal::BINDING_MISMATCH)?;
        let binding = out.bindings.len() as u32;
        let mut instance = None;
        for a in io.fmt.attrs.iter().filter(|a| a.res == res) {
            if instance.is_some_and(|i| i != a.instance) {
                return Err(fmtbuf::refusal::VERTEX_INPUT_OVER_LIMIT);
            }
            instance = Some(a.instance);
            if a.instance && first_instance != 0 {
                return Err(fmtbuf::refusal::VERTEX_FIRST_INSTANCE);
            }
            let mut m = fmtbuf::map_used(a.own_format.unwrap_or(u16::from(v.format)), v.dst_sel, a.comps)?;
            // A value the code types as no one class is raw bits: a float input, and an integer format with 32-bit components is read
            // as the float format of the same bits (the unit moves them unchanged); a narrower integer format has no such twin.
            if a.raw && m.class != rdna::translate::NumClass::Float {
                m.format = fmtbuf::float_twin(m.format).ok_or(fmtbuf::refusal::VERTEX_ATTR_CLASS_MISMATCH)?;
                m.class = rdna::translate::NumClass::Float;
            }
            if !supports(m.format) {
                return Err(fmtbuf::refusal::FORMAT_UNSUPPORTED);
            }
            fmtbuf::attribute(limits, &m, a.class, stride, a.offset, at.offset + u64::from(a.offset))?;
            out.attrs.push(Attr { location: a.location, binding, format: m.format, offset: a.offset });
        }
        out.bindings.push(Binding { binding, stride, instance: instance.unwrap_or(false) });
        out.buffers.push((at.buffer, at.offset, range.len));
    }
    if out.attrs.len() as u32 > limits.max_attributes || out.bindings.len() as u32 > limits.max_bindings {
        return Err(fmtbuf::refusal::VERTEX_INPUT_OVER_LIMIT);
    }
    out.attrs.sort_by_key(|a| a.location);
    Ok(out)
}
