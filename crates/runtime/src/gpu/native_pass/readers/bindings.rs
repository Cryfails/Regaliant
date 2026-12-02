use super::super::game::TraceId;
use super::sites::{Abi, Fingerprint, HookArgs};
use super::types::{Capture, CaptureFailure, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value};
use super::Loss;

const ROOT_SITE: u64 = 0x9819d0;
const ROOT_RETURN: u64 = 0xad8e38;
const STATIC_MASK: u32 = 0x14b;
const OPTIONAL_MASK: u32 = 0x290;

const ROOT_FRAME: TraceId = trace("bindings_material_run", 0xad8dd3);
const ROOT_MASK: TraceId = trace("bindings_static_root_mask", 0xa839b2);
const ROOT_ZERO: TraceId = trace("bindings_g8_root_identity", 0xa23059);
const SUBMITTED_ORDER: TraceId = trace("bindings_g1_submitted_order", 0xa08ae0);
const VERTEX_STREAM: TraceId = trace("bindings_g6_vertex_stream", 0xa23318);

const fn trace(reason: &'static str, next_rva: u32) -> TraceId {
    TraceId { reason, next_rva }
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct State {
    root: Option<Root>,
}

#[derive(Clone, Copy, PartialEq)]
struct Root {
    section: u64,
    sequence: u64,
    layout: FieldState<u32>,
}

pub(super) const SITES: &[ReaderSite<State>] = &[ReaderSite {
    code: Fingerprint { rva: ROOT_SITE, len: 6, hash: 0x82d75a35aabe38aa },
    abi: Abi { xmm: 0, prologue_stack_bytes: 0 },
    handler: capture_root,
}];

pub(super) const CALLERS: &[Fingerprint] = &[
    // The walk prologue, run selection and root call establish the live
    // section, material ordinal, metadata and root arguments.
    Fingerprint { rva: 0xad8bc0, len: 0x278, hash: 0x849424f828990224 },
];

pub(super) const FIELDS: &[Field] = &[
    leaf("slot.layout", Source::Title, ROOT_MASK, "no_binding_layout_receipt"),
    leaf("stream.selection", Source::CardData, VERTEX_STREAM, "no_vertex_stream_receipt"),
    leaf("slot.sampler_constants", Source::CardData, SUBMITTED_ORDER, "no_sampler_constants_receipt"),
    leaf("slot.generation", Source::CardData, SUBMITTED_ORDER, "no_material_generation_receipt"),
];

const fn leaf(name: &'static str, source: Source, next: TraceId, lower: &'static str) -> Field {
    Field {
        name,
        source,
        slot: None,
        face: None,
        next_rva: next.next_rva,
        lower: LowerLeaf::Missing(lower),
        resolve: None,
    }
}

pub(super) fn capture(
    site: &ReaderSite<State>,
    args: &HookArgs<'_>,
    capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, capture)
}

fn return_rva(args: &HookArgs<'_>, capture: &Capture<State>, from_entry: u64) -> Option<u64> {
    let base = crate::jobidle::image_base();
    if base == 0 {
        return None;
    }
    let stack = args.entry_rsp()?.checked_add(from_entry)?;
    u64::from_le_bytes(capture.read(stack)?).checked_sub(base)
}

fn capture_root(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    if return_rva(args, capture, 0).ok_or(Loss::Mapping)? != ROOT_RETURN {
        return Ok(());
    }
    let section = args.gpr(13);
    let layout = match read_layout(args, capture) {
        Ok(mask) => FieldState::Read(mask),
        Err(why) => FieldState::Unreadable(why),
    };
    capture.apply(args.gpr(7), |state, sequence| {
        state.root = Some(Root { section, sequence, layout });
    })
}

fn read_layout(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<u32, TraceId> {
    // RBP is still the walk frame. R10 holds the section metadata table.
    let ordinal = args.gpr(5).checked_sub(0x5c)
        .and_then(|at| capture.read(at)).map(u32::from_le_bytes)
        .and_then(|ordinal| ordinal.checked_sub(1))
        .filter(|&ordinal| ordinal < u32::from(u16::MAX))
        .ok_or(ROOT_FRAME)?;
    let material = (|| {
        let at = args.gpr(10).checked_add(0x10)?;
        let table = u64::from_le_bytes(capture.read(at)?);
        (table != 0).then_some(())?;
        let material = u64::from_le_bytes(capture.read(table.checked_add(u64::from(ordinal) * 8)?)?);
        (material != 0).then_some(material)
    })().ok_or(ROOT_FRAME)?;
    let mask = material.checked_add(0x3f4).and_then(|at| capture.read(at))
        .map(u32::from_le_bytes).ok_or(ROOT_MASK)?;
    let root = args.gpr(6);
    validate_layout(mask, |offset| {
        if root == 0 {
            return None;
        }
        capture.read(root.checked_add(offset)?).map(u64::from_le_bytes)
    })
}

fn validate_layout(mask: u32, read_word: impl FnOnce(u64) -> Option<u64>) -> Result<u32, TraceId> {
    if mask & !OPTIONAL_MASK != STATIC_MASK {
        return Err(ROOT_MASK);
    }
    if slot_offset(mask, 0).and_then(read_word) != Some(0) {
        return Err(ROOT_ZERO);
    }
    Ok(mask)
}

fn slot_offset(mask: u32, bit: u8) -> Option<u64> {
    let flag = 1u32.checked_shl(u32::from(bit))?;
    (mask & flag != 0).then(|| 8 * u64::from((mask & (flag - 1)).count_ones()))
}

pub(super) fn project(field: &Field, state: Option<&State>, member: &FrozenMember<'_>) -> FieldState<Value> {
    match field.name {
        "slot.layout" => {
            // A material change forces a root call. Reject a root carried
            // from an earlier walk even if it belonged to the same section.
            let Some(root) = state.and_then(|state| state.root).filter(|root| {
                root.section == member.walk.section && root.sequence > member.entry.sequence
            }) else {
                return FieldState::Unseen;
            };
            match root.layout {
                FieldState::Read(mask) => FieldState::Read(Value::U32(mask)),
                FieldState::Unreadable(why) => FieldState::Unreadable(why),
                FieldState::Unseen | FieldState::AtSubmission => FieldState::Unseen,
            }
        }
        "stream.selection" => FieldState::Unreadable(VERTEX_STREAM),
        // The current seal has no submitted copy position or ordered writer
        // set. CPU call order cannot select the reaching bytes.
        _ => FieldState::Unreadable(SUBMITTED_ORDER),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usual_and_extended_slot_offsets() {
        assert_eq!(slot_offset(0x15b, 0), Some(0));
        assert_eq!(slot_offset(0x15b, 2), None);
        assert_eq!(slot_offset(0x15b, 6), Some(0x20));
        assert_eq!(slot_offset(0x15b, 8), Some(0x28));
        assert_eq!(slot_offset(0x1db, 8), Some(0x30));
        assert_eq!(slot_offset(0x14b, 4), None);
        assert_eq!(slot_offset(0x14b, 8), Some(0x20));
    }

    #[test]
    fn root_layout_requires_the_static_shape_and_zero_word() {
        assert_eq!(validate_layout(0x15b, |offset| (offset == 0).then_some(0)), Ok(0x15b));
        assert_eq!(validate_layout(0x15b, |_| Some(1)), Err(ROOT_ZERO));
        assert_eq!(validate_layout(0x15b, |_| None), Err(ROOT_ZERO));
        assert_eq!(validate_layout(0x15f, |_| panic!("neighboring layout")), Err(ROOT_MASK));
    }
}
