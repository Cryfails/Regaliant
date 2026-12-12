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
//! Vertex pulling: a vertex fetch the vertex input unit cannot serve is not refused; the resource is read as a raw buffer by device
//! address, as a native engine pulls vertices (`of_stage`, `raw_resource`; the shader's attribute load takes the raw side when the
//! resource's bind word has `FMT_RAW`, `rdna::translate::mem::native_formatted`). The raw side reads the element the instruction's own
//! index register names (the console's id plus the user word the game adds, in 32 bits) at the instruction's byte offset, by byte
//! position (`mem::raw_texel_position`), so none of Vulkan's vertex input limits applies to it.
//!
//! Cost per draw: one pass over the stage's attributes (a few) and a comparison with the last draw's input; the two commands are
//! recorded only when the input or its buffers change. A resource that goes raw costs the raw side's work in the shader (about five dword
//! loads and 70 arithmetic instructions per component per vertex) in place of the unit's fetch, and one shared stride-0 binding of no
//! bytes that describes the Locations of the inputs it does not read.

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

/// A draw's vertex input: the bindings, the attributes and each binding's buffer, offset and size, and the resources read as raw buffers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VertexInput {
    pub bindings: Vec<Binding>,
    pub attrs: Vec<Attr>,
    pub buffers: Vec<(vk::Buffer, u64, u64)>,
    /// The attribute resources the vertex input unit does not serve: each is pulled by device address (`FMT_RAW` in its bind word).
    pub raw: Vec<RawAttr>,
}

/// An attribute resource pulled by device address: the layout field of its format and its raw info block (`fmtbuf::raw_texel_info`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawAttr {
    pub res: usize,
    pub layout: u32,
    pub info: fmtbuf::TexelInfo,
}

impl VertexInput {
    pub fn is_empty(&self) -> bool {
        self.attrs.is_empty()
    }
}

/// The refusals of the vertex input unit that the raw route serves (each is a limit or a rule of Vulkan's vertex input that the raw route
/// has no part of): see `fmtbuf::refusal`.
fn raw_serves(why: &str) -> bool {
    use fmtbuf::refusal as r;
    matches!(
        why,
        r::SWIZZLED_ADDRESSING | r::VERTEX_OFFSET_OVER_LIMIT | r::VERTEX_STRIDE_OVER_LIMIT | r::VERTEX_FETCH_MISALIGNED | r::VERTEX_FIRST_INSTANCE | r::VERTEX_BASE_NEGATIVE | r::VERTEX_ATTR_CLASS_MISMATCH | r::FORMAT_UNSUPPORTED
    )
}

/// The fake attribute of a Location the shader declares an input at but the draw gives no data (Vulkan wants every input described, with a
/// format of the input's numeric type): one byte of the class.
fn fake_format(class: u32) -> vk::Format {
    [vk::Format::R8_UNORM, vk::Format::R8_SINT, vk::Format::R8_UINT][class as usize % 3]
}

/// The vertex input of a vertex stage: one binding per attribute V# (a resource in the `Form::Attribute` form), one attribute per
/// attribute load. `placed` finds the device buffer of a guest range; `supports` the buffer features of a format. A resource the unit
/// cannot serve is read as a raw buffer by device address instead (`raw_ok`: the stage reads buffers by address and has a bind block) when
/// its format has a raw layout: an attribute offset or a stride past the device's limit, an address that is not a multiple of the
/// component size, a format with no vertex buffer feature, a class the code does not use the value as, an instance-rate attribute under a
/// draw with a first instance or an id plus user word that starts before the V#'s range, and more attributes or bindings than the device
/// takes (the resources with the highest numbers go raw until the rest fit). Refused by name: a V# whose layout is AMD's swizzled one, a
/// format or swizzle with no form, and any of the above where the raw route cannot serve it (`raw_ok` false, no raw layout, loads of one
/// V# of different layouts, a base that is not a multiple of 4, an empty range).
pub fn of_stage(
    io: &StageIo, limits: &Limits, first_instance: Option<u32>, placed: &dyn Fn(u64, u64) -> Option<BufRef>, supports: &dyn Fn(vk::Format) -> bool, raw_ok: bool,
) -> Result<VertexInput, &'static str> {
    enum Piece {
        Unit(VertexInput),
        Raw(RawAttr, BufRef),
    }
    let mut pieces: Vec<(usize, Piece)> = Vec::new();
    // The Locations the translation declares an input variable at: below `StageIo::input_limit` (`Spec::vertex_input_limit`), all of them for
    // a stage translated without one. The device has `limits.max_attributes` of them (Vulkan, "Shader Input and Output Locations": "Each
    // effective Location must have a value less than the number of Location slots available for the given interface", and the vertex
    // input's are `maxVertexInputAttributes`), so a stage with an attribute past them that the translation did not take out of the inputs (it
    // was made for no device limit, or for a larger one) is refused by name.
    if io.fmt.any_past(limits.max_attributes) && io.input_limit.is_none_or(|declared| declared > limits.max_attributes) {
        return Err(fmtbuf::refusal::VERTEX_INPUT_OVER_LIMIT);
    }
    let declared = io.input_limit.unwrap_or(u32::MAX);
    for &(res, form) in &io.fmt.forms {
        if form != Form::Attribute {
            continue;
        }
        // A resource with an attribute past the declared Locations has no input variable for it: the whole resource is read by device
        // address (its attributes are not split between the routes), or the draw is refused (`raw_ok` false: a stage that does not read
        // buffers by address; a resource the raw route has no layout for is refused by the name the raw route gives).
        if io.fmt.attrs.iter().any(|a| a.res == res && a.past(declared)) {
            if !raw_ok {
                return Err(fmtbuf::refusal::VERTEX_INPUT_OVER_LIMIT);
            }
            let (raw, at) = raw_resource(io, limits, placed, res)?;
            pieces.push((res, Piece::Raw(raw, at)));
            continue;
        }
        match unit_resource(io, limits, first_instance, placed, supports, res) {
            Ok(p) => pieces.push((res, Piece::Unit(p))),
            Err(why) if raw_ok && raw_serves(why) => {
                // (What stops the raw route is not the name given: the stage's refusal is what the unit could not serve.)
                let (raw, at) = raw_resource(io, limits, placed, res).map_err(|_| why)?;
                pieces.push((res, Piece::Raw(raw, at)));
            }
            Err(why) => return Err(why),
        }
    }
    // The device's counts: the attributes and bindings of the resources the unit serves, and (when a resource is raw) the fake attributes
    // of its Locations and the one binding they share.
    // (A raw resource's attributes past the declared Locations have no input to describe.)
    let counts = |pieces: &[(usize, Piece)]| {
        let (mut attrs, mut bindings, mut any_raw) = (0u32, 0u32, false);
        for (res, p) in pieces {
            match p {
                Piece::Unit(v) => {
                    attrs += v.attrs.len() as u32;
                    bindings += v.bindings.len() as u32;
                }
                Piece::Raw(..) => {
                    let described = io.fmt.attrs.iter().filter(|a| a.res == *res && !a.past(declared)).map(|a| a.span()).sum::<u32>();
                    any_raw |= described != 0;
                    attrs += described;
                }
            }
        }
        (attrs, bindings + u32::from(any_raw))
    };
    loop {
        let (attrs, bindings) = counts(&pieces);
        if attrs <= limits.max_attributes && bindings <= limits.max_bindings {
            break;
        }
        // The resource with the highest number that has a raw layout goes raw (a resource's attributes are not split between the routes).
        let Some(k) = (0..pieces.len()).rev().find(|&k| matches!(pieces[k].1, Piece::Unit(_)) && raw_ok && raw_resource(io, limits, placed, pieces[k].0).is_ok()) else {
            return Err(fmtbuf::refusal::VERTEX_INPUT_OVER_LIMIT);
        };
        let (raw, at) = raw_resource(io, limits, placed, pieces[k].0)?;
        pieces[k].1 = Piece::Raw(raw, at);
    }
    let mut out = VertexInput::default();
    let mut first_raw: Option<BufRef> = None;
    for (_, p) in &pieces {
        match p {
            Piece::Unit(v) => {
                let at = out.bindings.len() as u32;
                out.bindings.extend(v.bindings.iter().map(|b| Binding { binding: b.binding + at, ..*b }));
                out.attrs.extend(v.attrs.iter().map(|a| Attr { binding: a.binding + at, ..*a }));
                out.buffers.extend(v.buffers.iter().copied());
            }
            Piece::Raw(raw, at) => {
                first_raw.get_or_insert(*at);
                out.raw.push(*raw);
            }
        }
    }
    if let Some(at) = first_raw {
        // The raw resources' Locations: a one-byte attribute of the input's class on one binding of no bytes and stride 0 (the shader's
        // raw side never reads them). An attribute past the declared Locations has no input and so no description.
        let binding = out.bindings.len() as u32;
        let before = out.attrs.len();
        for r in &out.raw {
            for a in io.fmt.attrs.iter().filter(|a| a.res == r.res && !a.past(declared)) {
                if a.class == NumClass::Any {
                    for k in 0..3 {
                        out.attrs.push(Attr { location: a.location + k, binding, format: fake_format(k), offset: 0 });
                    }
                } else {
                    out.attrs.push(Attr { location: a.location, binding, format: fake_format(a.class.code()), offset: 0 });
                }
            }
        }
        if out.attrs.len() > before {
            out.bindings.push(Binding { binding, stride: 0, instance: false });
            out.buffers.push((at.buffer, at.offset, 0));
        }
    }
    out.attrs.sort_by_key(|a| a.location);
    Ok(out)
}

/// An attribute resource as a raw buffer (`fmtbuf::raw_attribute`) and the device buffer holding its range.
fn raw_resource(io: &StageIo, limits: &Limits, placed: &dyn Fn(u64, u64) -> Option<BufRef>, res: usize) -> Result<(RawAttr, BufRef), &'static str> {
    let Some(Resolved::Buffer(v)) = io.resources.get(res) else { return Err(refusal::BINDING_MISMATCH) };
    let (range, stride, _) = io.buffer(res)?;
    let at = placed(range.base, range.len).ok_or(refusal::BINDING_MISMATCH)?;
    let mine: Vec<_> = io.fmt.attrs.iter().filter(|a| a.res == res).collect();
    let (layout, info) = fmtbuf::raw_attribute(limits, v, &mine, stride, range.len, at.offset)?;
    Ok((RawAttr { res, layout, info }, at))
}

/// The bindings and attributes of attribute resource `res` for the vertex input unit, numbered from binding 0.
fn unit_resource(
    io: &StageIo, limits: &Limits, first_instance: Option<u32>, placed: &dyn Fn(u64, u64) -> Option<BufRef>, supports: &dyn Fn(vk::Format) -> bool, res: usize,
) -> Result<VertexInput, &'static str> {
    let mut out = VertexInput::default();
    {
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
                    let outside = if instance { fmtbuf::refusal::VERTEX_FIRST_INSTANCE } else { fmtbuf::refusal::VERTEX_BASE_NEGATIVE };
                    let first_byte = at.offset.checked_add(u64::from(start)).ok_or(outside)?;
                    let shift = delta.checked_mul(i64::from(stride)).ok_or(outside)?;
                    let begin = first_byte.checked_add_signed(shift).filter(|&b| b >= at.offset).ok_or(outside)?;
                    // Vulkan vkCmdBindVertexBuffers2 pSizes carries the bounded
                    // suffix after rebasing. A rebase below the view needs raw fetch.
                    let end = at.offset.checked_add(range.len).ok_or(outside)?;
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
                        // (A format with no Vulkan vertex format, `fmtbuf::native_format`: the raw attribute is the route.)
                        if m.format == vk::Format::UNDEFINED || !supports(m.format) {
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
    out.attrs.sort_by_key(|a| a.location);
    Ok(out)
}
