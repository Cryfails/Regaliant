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
use rdna::translate::NumClass;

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
/// a stride or alignment past what the device takes, an instance-rate attribute under a draw with a first instance the buffer has
/// no elements before for, more attributes than the device takes.
pub fn of_stage(io: &StageIo, limits: &Limits, first_instance: Option<u32>, placed: &dyn Fn(u64, u64) -> Option<BufRef>, supports: &dyn Fn(vk::Format) -> bool) -> Result<VertexInput, &'static str> {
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
        // The components the loads that take the V#'s DST_SEL take, at most: the swizzle is one word for the resource (`attribute_swizzle`).
        let (_, used, _) = fmtbuf::attribute_swizzle(v, &io.fmt.attrs.iter().filter(|a| a.res == res).collect::<Vec<_>>())?;
        // One binding has one input rate and its attributes' offsets are within `maxVertexInputAttributeOffset` of its start: the
        // V#'s loads are grouped by rate (vertex, instance), each group's by offset, and a group is a binding of the same range
        // started at the group's first attribute (Vulkan, `vkCmdBindVertexBuffers2` offset; the attribute offsets count from it).
        // The user SGPRs added to the ids (`AttrFetch::base`): each distinct one is a start of the binding.
        let mut bases: Vec<Option<u16>> = io.fmt.attrs.iter().filter(|a| a.res == res).map(|a| a.base).collect();
        bases.sort();
        bases.dedup();
        for instance in [false, true] {
            for &base in &bases {
                let mut mine: Vec<_> = io.fmt.attrs.iter().filter(|a| a.res == res && a.instance == instance && a.base == base).collect();
                mine.sort_by_key(|a| a.offset);
                // The element the first vertex or instance reads: the user word added to the id (a count of records; one that is
                // negative as an `i32` reaches before the V#'s range, which the console reads as zero and Vulkan as other memory).
                let first_element = match base {
                    Some(s) => {
                        let word = io.sgpr_data.get(usize::from(s - rdna::translate::export_class::IX_USER_BASE)).copied().ok_or(refusal::BINDING_MISMATCH)?;
                        if word > i32::MAX as u32 {
                            return Err(fmtbuf::refusal::VERTEX_BASE_NEGATIVE);
                        }
                        i64::from(word)
                    }
                    None => 0,
                };
                let mut k = 0;
                while k < mine.len() {
                    let start = mine[k].offset;
                    let n = mine[k..].iter().take_while(|a| a.offset - start <= limits.max_attr_offset).count();
                    let group = &mine[k..k + n];
                    k += n;
                    // An instance-rate fetch of a draw with a first instance reads element `first + instance` (Vulkan, "Fetching Vertex Input
                    // Attribute": the instance index counts from the draw's first instance); the console's instance id counts from 0, so
                    // the binding starts `first` strides earlier (where the buffer has them), and the fetch of instance `i` is the element `i`.
                    // The same for the user word added to the id: the fetch of id `i` is the element `base + i`.
                    let first = if instance { i64::from(first_instance.ok_or(fmtbuf::refusal::VERTEX_FIRST_INSTANCE)?) } else { 0 };
                    let delta = first_element - first;
                    let begin = i64::try_from(at.offset + u64::from(start)).ok().and_then(|b| b.checked_add(delta.checked_mul(i64::from(stride))?)).filter(|b| *b >= 0).ok_or(if instance { fmtbuf::refusal::VERTEX_FIRST_INSTANCE } else { fmtbuf::refusal::VERTEX_BASE_NEGATIVE })? as u64;
                    // The binding ends where the V#'s range does (a fetch past it reads zero, as an index past NUM_RECORDS does).
                    let end = at.offset + range.len;
                    let (begin, size) = if begin < end { (begin, end - begin) } else { (at.offset, 0) };
                    let binding = out.bindings.len() as u32;
                    for a in group {
                        // (An MTBUF load has the identity DST_SEL, RDNA 2 ISA Table 31.)
                        let m = match a.own_format {
                            Some(f) => fmtbuf::map_used(f, fmtbuf::IDENTITY, a.comps)?,
                            None => fmtbuf::map_used(u16::from(v.format), v.dst_sel, used)?,
                        };
                        // An sRGB V#: the vertex unit reads its UNORM sibling and the load decodes (`fmtbuf::srgb_unorm`); an sRGB format of an
                        // access's own is not one the draw can tell the load of.
                        let mut m = m;
                        if let Some(unorm) = fmtbuf::srgb_unorm(m.format) {
                            if a.own_format.is_some() {
                                return Err(fmtbuf::refusal::FORMAT_UNSUPPORTED);
                            }
                            m.format = unorm;
                        }
                        if !supports(m.format) {
                            return Err(fmtbuf::refusal::FORMAT_UNSUPPORTED);
                        }
                        fmtbuf::attribute(limits, &m, a.class, stride, a.offset - start, begin + u64::from(a.offset - start))?;
                        if a.class == NumClass::Any {
                            // The input of the V#'s class gets the V#'s format; each other class's input a one-byte attribute of that class (the
                            // shader reads only the one the bind block's class word names, but Vulkan wants every input location described, with a
                            // format of the input's numeric type).
                            for (k, fake) in [vk::Format::R8_UNORM, vk::Format::R8_SINT, vk::Format::R8_UINT].into_iter().enumerate() {
                                let format = if k as u32 == m.class.code() { m.format } else { fake };
                                out.attrs.push(Attr { location: a.location + k as u32, binding, format, offset: a.offset - start });
                            }
                        } else {
                            out.attrs.push(Attr { location: a.location, binding, format: m.format, offset: a.offset - start });
                        }
                    }
                    out.bindings.push(Binding { binding, stride, instance });
                    out.buffers.push((at.buffer, begin, size));
                }
            }
        }
    }
    if out.attrs.len() as u32 > limits.max_attributes || out.bindings.len() as u32 > limits.max_bindings {
        return Err(fmtbuf::refusal::VERTEX_INPUT_OVER_LIMIT);
    }
    out.attrs.sort_by_key(|a| a.location);
    Ok(out)
}
