use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use super::super::game::TraceId;
use super::sites::{Abi, Fingerprint, HookArgs};
use super::types::{Capture, CaptureFailure, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value};
use super::Loss;

const ROOT_SITE: u64 = 0x9819d0;
const ROOT_RETURN: u64 = 0xad8e38;
const COPY_WRAPPER: u64 = 0x9131c0;
const COPY_BODY: u64 = 0x912e60;
const MATERIAL_COPY: u64 = 0x914e10;
const FORWARD_RETURN: u64 = 0x9131ce;
const FORWARD_OUTER_RETURN: u64 = 0x20;
const STATIC_MASK: u32 = 0x14b;
const OPTIONAL_MASK: u32 = 0x290;

const ROOT_FRAME: TraceId = trace("bindings_material_run", 0xad8dd3);
const ROOT_MASK: TraceId = trace("bindings_static_root_mask", 0xa839b2);
const ROOT_ZERO: TraceId = trace("bindings_g8_root_identity", 0xa23059);
const SUBMITTED_ORDER: TraceId = trace("bindings_g1_submitted_order", 0xa08ae0);
const RESOURCE_COPY_GAP: TraceId = trace("bindings_g2_resource_copy_receipt", 0xa00d6b);
const MATERIAL_COPY_GAP: TraceId = trace("bindings_g3_material_copy_receipt", 0xaac8dd);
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
    epoch: u64,
    section: u64,
    sequence: u64,
    layout: FieldState<u32>,
}

pub(super) const SITES: &[ReaderSite<State>] = &[
    site(ROOT_SITE, 6, 0x82d75a35aabe38aa, capture_root),
    site(COPY_WRAPPER, 5, 0x0c3a1f7669bc43c3, observe_copy_wrapper),
    site(MATERIAL_COPY, 6, 0x82d75a35aabe38aa, capture_copy),
    site(COPY_BODY, 6, 0x82d75a35aabe38aa, capture_copy),
];

const fn site(
    rva: u64,
    len: usize,
    hash: u64,
    handler: fn(&HookArgs<'_>, &Capture<State>) -> Result<(), CaptureFailure>,
) -> ReaderSite<State> {
    ReaderSite {
        code: Fingerprint { rva, len, hash },
        abi: Abi { xmm: 0, prologue_stack_bytes: 0 },
        handler,
    }
}

pub(super) const CALLERS: &[Fingerprint] = &[
    // The walk prologue, run selection and root call establish the live
    // section, material ordinal, metadata and root arguments.
    Fingerprint { rva: 0xad8bc0, len: 0x278, hash: 0x849424f828990224 },
    // Argument setup and calls. The wrapper also proves the nested stack
    // offset and the unchanged arguments at its call into the copy body.
    Fingerprint { rva: 0xa00d24, len: 0x4c, hash: 0xfb6cd11741ca5bce },
    Fingerprint { rva: 0xa04788, len: 0x5b, hash: 0xb4a7281a28fd8252 },
    Fingerprint { rva: 0xaac8b8, len: 0x2a, hash: 0x18c6a95970d3b08c },
    Fingerprint { rva: 0xaad298, len: 0x2a, hash: 0xdca23f8c7d6b8b0a },
    Fingerprint { rva: COPY_WRAPPER, len: 0x0e, hash: 0xa3a7e67ae841ebd9 },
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

fn return_rva(
    args: &HookArgs<'_>, capture: &Capture<State>, from_entry: u64,
) -> Result<u64, Loss> {
    let stack = args.entry_rsp().and_then(|sp| sp.checked_add(from_entry)).ok_or(Loss::Mapping)?;
    let address = u64::from_le_bytes(capture.read(stack).ok_or(Loss::Mapping)?);
    Ok(address.checked_sub(crate::jobidle::image_base()).unwrap_or(u64::MAX))
}

fn capture_root(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    if return_rva(args, capture, 0)? != ROOT_RETURN {
        return Ok(());
    }
    let section = args.gpr(13);
    let layout = match read_layout(args, capture) {
        Ok(mask) => FieldState::Read(mask),
        Err(why) => FieldState::Unreadable(why),
    };
    capture.apply(args.gpr(7), |state, sequence| {
        state.root = Some(Root { epoch: args.epoch, section, sequence, layout });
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyKind {
    Resource,
    Constants,
    Material,
}

fn forwarded_kind(outer_return: u64) -> Option<CopyKind> {
    match outer_return {
        0xa00d70 => Some(CopyKind::Resource),
        0xa047e3 => Some(CopyKind::Constants),
        _ => None,
    }
}

fn copy_kind(site: u64, caller: u64, outer: u64) -> Option<CopyKind> {
    match (site, caller) {
        (COPY_BODY, FORWARD_RETURN) => forwarded_kind(outer),
        (MATERIAL_COPY, 0xaac8e2) | (COPY_BODY, 0xaad2c2) => Some(CopyKind::Material),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyCall {
    encoder: u64,
    staging: u64,
    destination: u64,
    bytes: u64,
}

impl CopyCall {
    fn from_args(args: &HookArgs<'_>) -> Option<Self> {
        Self::new(args.gpr(7), args.gpr(1), args.gpr(6), args.gpr(8) as u32)
    }

    fn new(encoder: u64, staging: u64, destination: u64, dwords: u32) -> Option<Self> {
        if encoder == 0 || staging == 0 || destination == 0 || dwords == 0 {
            return None;
        }
        let bytes = u64::from(dwords) * 4;
        staging.checked_add(bytes)?;
        destination.checked_add(bytes)?;
        Some(Self { encoder, staging, destination, bytes })
    }
}

fn observe_copy_wrapper(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    if forwarded_kind(return_rva(args, capture, 0)?).is_some() {
        CopyCall::from_args(args).ok_or(Loss::Encoder)?;
    }
    // The verified wrapper forwards these arguments unchanged. Retain the
    // event at the body, where it is observed once.
    Ok(())
}

fn capture_copy(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let caller = return_rva(args, capture, 0)?;
    let outer = if args.site == COPY_BODY && caller == FORWARD_RETURN {
        return_rva(args, capture, FORWARD_OUTER_RETURN)?
    } else {
        0
    };
    let Some(kind) = copy_kind(args.site, caller, outer) else { return Ok(()) };
    let receipt = CopyCall::from_args(args).ok_or(Loss::Encoder)?;
    if let Err(loss) = COPIES[kind as usize].record(args.epoch, receipt) {
        // A missing copy receipt affects bindings. It does not invalidate
        // the independent encoder setter state.
        super::metrics::note_loss(args.epoch, loss, args.site);
    }
    Ok(())
}

const COPY_CAPACITY: usize = 4096;
const WRITING: u64 = 1 << 63;

// Ticket order is only a storage identity. Submission must supply the queue,
// submission and position before any two tickets can be ordered for a draw.
struct CopyLog<const N: usize> {
    reserved: AtomicU64,
    slots: [CopySlot; N],
}

struct CopySlot {
    ticket: AtomicU64,
    words: [AtomicU64; 4],
}

impl<const N: usize> CopyLog<N> {
    const fn new() -> Self {
        Self {
            reserved: AtomicU64::new(0),
            slots: [const { CopySlot {
                ticket: AtomicU64::new(0),
                words: [const { AtomicU64::new(0) }; 4],
            } }; N],
        }
    }

    fn record(&self, epoch: u64, receipt: CopyCall) -> Result<(), Loss> {
        let previous = self.reserved.load(Relaxed);
        let previous_epoch = previous >> 32;
        if previous_epoch > epoch {
            return Err(Loss::Generation);
        }
        let index = if previous_epoch == epoch { previous as u32 as usize } else { 0 };
        let slot = self.slots.get(index).ok_or(Loss::Full)?;
        let ticket = (epoch << 32) | (index as u64 + 1);
        self.reserved.compare_exchange(previous, ticket, Relaxed, Relaxed).map_err(|_| Loss::Busy)?;

        let old = slot.ticket.load(Relaxed);
        if old & WRITING != 0 || old >= ticket {
            return Err(Loss::Busy);
        }
        slot.ticket.compare_exchange(old, ticket | WRITING, Acquire, Relaxed).map_err(|_| Loss::Busy)?;
        for (word, value) in slot.words.iter().zip([
            receipt.encoder, receipt.staging, receipt.destination, receipt.bytes,
        ]) {
            word.store(value, Release);
        }
        slot.ticket.store(ticket, Release);
        Ok(())
    }

    fn receipt(&self, ticket: u64) -> Option<CopyCall> {
        let index = (ticket as u32).checked_sub(1)? as usize;
        let slot = self.slots.get(index)?;
        if slot.ticket.load(Acquire) != ticket {
            return None;
        }
        let [encoder, staging, destination, bytes] = slot.words.each_ref().map(|word| word.load(Acquire));
        // A new epoch can reuse the slot while it is read.
        (slot.ticket.load(Acquire) == ticket).then_some(CopyCall { encoder, staging, destination, bytes })
    }

    fn observed(&self, epoch: u64) -> bool {
        let ticket = self.reserved.load(Relaxed);
        ticket >> 32 == epoch && self.receipt(ticket).is_some()
    }
}

static COPIES: [CopyLog<COPY_CAPACITY>; 3] = [const { CopyLog::new() }; 3];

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
        "slot.sampler_constants" => copy_gap(state, CopyKind::Resource, RESOURCE_COPY_GAP),
        _ => copy_gap(state, CopyKind::Material, MATERIAL_COPY_GAP),
    }
}

fn copy_gap(state: Option<&State>, kind: CopyKind, missing: TraceId) -> FieldState<Value> {
    // Only diagnose missing evidence here. The latest observed call cannot
    // choose the reaching value, even when its destination is unchanged.
    let reason = if state.and_then(|state| state.root).is_some_and(|root| {
        COPIES[kind as usize].observed(root.epoch)
    }) {
        SUBMITTED_ORDER
    } else {
        missing
    };
    FieldState::Unreadable(reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forwards_resource_and_constant_calls_once() {
        let targets = [(0xa00d70, CopyKind::Resource), (0xa047e3, CopyKind::Constants)];
        for (ret, kind) in targets {
            assert_eq!(copy_kind(COPY_WRAPPER, ret, 0), None);
            assert_eq!(copy_kind(COPY_BODY, FORWARD_RETURN, ret), Some(kind));
        }
        assert_eq!(copy_kind(COPY_BODY, FORWARD_RETURN, 0xa00d75), None);
        assert_eq!(copy_kind(MATERIAL_COPY, 0xaac8e2, 0), Some(CopyKind::Material));
        assert_eq!(copy_kind(COPY_BODY, 0xaad2c2, 0), Some(CopyKind::Material));
        assert_eq!(copy_kind(MATERIAL_COPY, 0xaad2c2, 0), None);
    }

    #[test]
    fn two_copies_to_the_same_destination_keep_separate_receipts() {
        let log = CopyLog::<2>::new();
        let first = CopyCall::new(7, 0x1000, 0x4000, 0xb4).unwrap();
        let second = CopyCall::new(7, 0x2000, 0x4000, 0xb4).unwrap();
        assert_eq!(first.bytes, 0x2d0);
        assert_eq!(log.record(1, first), Ok(()));
        assert_eq!(log.record(1, second), Ok(()));
        assert_eq!(log.receipt((1 << 32) | 1), Some(first));
        assert_eq!(log.receipt((1 << 32) | 2), Some(second));
        assert_eq!(log.record(1, first), Err(Loss::Full));
        assert!(log.observed(1));
        assert!(!log.observed(2));
    }

    #[test]
    fn receipt_capacity_restarts_next_epoch_without_aliasing() {
        let log = CopyLog::<1>::new();
        let receipt = CopyCall::new(7, 0x1000, 0x4000, 0xb4).unwrap();
        assert!(log.record(1, receipt).is_ok());
        assert!(log.record(2, receipt).is_ok());
        assert_eq!(log.record(1, receipt), Err(Loss::Generation));
        assert_eq!(log.receipt((1 << 32) | 1), None);
        assert_eq!(log.receipt((2 << 32) | 1), Some(receipt));
    }

    #[test]
    fn rejects_invalid_copy_extents() {
        assert!(CopyCall::new(7, 0x1000, 0x4000, 0).is_none());
        assert!(CopyCall::new(7, 0x1000, u64::MAX - 3, 1).is_none());
        assert!(CopyCall::new(7, u64::MAX - 3, 0x4000, 1).is_none());
    }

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
