//! Evidence owned by the executing CP and by the real Vulkan batch.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

use parking_lot::Mutex;

use super::cost::{Group, TickPair};
use super::members::Stage;
use super::span::{self, Invocation, Submitted, WalkId};

pub(super) const MAX_MEMBERS: u64 = 32_768;
const MAX_PACKETS: usize = 32_768;
static LIVE_EXECUTIONS: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
pub(in crate::gpu) fn executions_active() -> bool {
    LIVE_EXECUTIONS.load(Relaxed) != 0
}

#[inline(always)]
pub(super) fn recording_packets() -> bool {
    span::witnesses_active() && executions_active()
}

pub(super) static PENDING: AtomicU64 = AtomicU64::new(0);
pub(super) static DROPS: AtomicU64 = AtomicU64::new(0);
pub(super) static DISCARDS: AtomicU64 = AtomicU64::new(0);
pub(super) static FAILED: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WitnessGap {
    NoMember,
    NoCpuArgumentRead,
    SelectionNotCarried,
    IncompleteState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum WitnessField<T> {
    Resolved(T),
    Missing(WitnessGap),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Occurrence {
    pub(super) queue: u32,
    pub(super) submit: u64,
    pub(super) original_ordinal: u32,
    pub(super) accepted_ordinal: u32,
    pub(super) invocation: u64,
    pub(super) replay: u64,
    pub(super) packet_offset: u64,
    pub(super) expanded_ordinal: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct IndirectOperands {
    pub(in crate::gpu) base: u64,
    pub(in crate::gpu) offset: u32,
    pub(in crate::gpu) index_base: u64,
    pub(in crate::gpu) index_count: u32,
    pub(in crate::gpu) index_width: Option<u32>,
    pub(in crate::gpu) instance_location: Option<u32>,
    pub(in crate::gpu) words: Option<[u32; 5]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct DrawEvidence {
    pub(in crate::gpu) index: Option<(u64, u32)>,
    pub(in crate::gpu) vertex: Option<u64>,
    // None means the cached selection was not carried. Some(None) is an
    // observed absent fragment shader.
    pub(in crate::gpu) pixel: Option<Option<u64>>,
    pub(in crate::gpu) vertex_translation: Option<u64>,
    pub(in crate::gpu) pixel_translation: Option<u64>,
    pub(in crate::gpu) target0: Option<u64>,
    pub(in crate::gpu) clear_substitution: bool,
}

impl DrawEvidence {
    pub(in crate::gpu) fn cached(index: Option<(u64, u32)>) -> Self {
        Self {
            index,
            vertex: None,
            pixel: None,
            vertex_translation: None,
            pixel_translation: None,
            target0: None,
            clear_substitution: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Member {
    pub(super) occurrence: Occurrence,
    pub(super) operands: IndirectOperands,
    pub(super) draw: DrawEvidence,
}

impl Member {
    pub(super) fn raw_words(&self) -> WitnessField<[u32; 5]> {
        self.operands.words.map_or(
            WitnessField::Missing(WitnessGap::NoCpuArgumentRead),
            WitnessField::Resolved,
        )
    }
}

#[derive(Clone, Copy)]
struct PacketFootprint {
    start: u64,
    end: u64,
    span: usize,
    indexed: bool,
    other_draw: bool,
    shader_values: bool,
    zero_record: bool,
    not_recorded: bool,
}

pub(super) struct SettledWalk {
    id: WalkId,
    covered: bool,
    issued: u64,
    zero_records: u64,
    members: Vec<Member>,
    positions: Option<Vec<usize>>,
}

impl SettledWalk {
    #[cfg(test)]
    pub(super) fn fixture(covered: bool, members: Vec<Member>) -> Self {
        Self {
            id: WalkId {
                epoch: 1,
                producer: 2,
                activation: 3,
            },
            covered,
            issued: members.len() as u64,
            zero_records: 0,
            positions: covered.then(|| (0..members.len()).collect()),
            members,
        }
    }

    pub(super) fn id(&self) -> WalkId {
        self.id
    }
    pub(super) fn covered(&self) -> bool {
        self.covered
    }
    pub(super) fn issued(&self) -> u64 {
        self.issued
    }
    pub(super) fn zero_records(&self) -> u64 {
        self.zero_records
    }
    pub(super) fn members(&self) -> &[Member] {
        &self.members
    }

    pub(super) fn positions(&self) -> Option<&[usize]> {
        self.positions.as_deref()
    }
}

// Join committed receipts to lower packet positions before examining any
// argument or index value. A validated zero record retains its position.
fn receipt_positions(
    base: u64, packets: &[PacketFootprint], members: &[Member],
) -> Option<Vec<usize>> {
    let mut positions = Vec::with_capacity(members.len());
    for (position, packet) in packets.iter().filter(|packet| packet.indexed).enumerate() {
        let offset = packet.start.checked_sub(base)?;
        let current = members.get(positions.len());
        if packet.zero_record {
            if current.is_some_and(|member| member.occurrence.packet_offset <= offset) {
                return None;
            }
            continue;
        }
        let member = current?;
        if packet.not_recorded || member.occurrence.packet_offset != offset
            || member.occurrence.expanded_ordinal != 0 || member.draw.clear_substitution
        {
            return None;
        }
        positions.push(position);
    }
    (positions.len() == members.len()).then_some(positions)
}

#[derive(Default)]
struct ExecutionReceipts {
    packets: Vec<PacketFootprint>,
    members: Vec<(usize, Member)>,
}

pub(in crate::gpu) struct Execution {
    submitted: Arc<Submitted>,
    ordinal: u32,
    start: u64,
    receipts: Mutex<ExecutionReceipts>,
    incomplete: AtomicBool,
}

impl Execution {
    pub(in crate::gpu) fn new(submitted: Arc<Submitted>, ordinal: u32, start: u64) -> Self {
        LIVE_EXECUTIONS.fetch_add(1, Relaxed);
        Self {
            submitted,
            ordinal,
            start,
            receipts: Mutex::new(ExecutionReceipts::default()),
            incomplete: AtomicBool::new(false),
        }
    }

    fn packet(&self, packet: PacketFootprint) {
        if let Some(mut receipts) = self.receipts.try_lock() {
            if receipts.packets.len() < MAX_PACKETS {
                receipts.packets.push(packet);
                return;
            }
        }
        self.drop_receipt();
    }

    fn member(&self, span: usize, member: Member) {
        if let Some(mut receipts) = self.receipts.try_lock() {
            if receipts.members.len() < MAX_MEMBERS as usize {
                receipts.members.push((span, member));
                return;
            }
        }
        self.drop_receipt();
    }

    fn drop_receipt(&self) {
        self.incomplete.store(true, Relaxed);
        DROPS.fetch_add(1, Relaxed);
    }
}

impl Drop for Execution {
    fn drop(&mut self) {
        LIVE_EXECUTIONS.fetch_sub(1, Relaxed);
        if !span::witnesses_active() {
            return;
        }
        let _cost = TickPair::start(Group::Comparison);
        let receipts = self.receipts.get_mut();
        receipts.packets.sort_unstable_by_key(|p| (p.span, p.start));
        receipts
            .members
            .sort_unstable_by_key(|(span, member)| (*span, member.occurrence));
        for (index, span) in self.submitted.spans.iter().enumerate() {
            if span.accepted_ordinal != self.ordinal || span.walk.id.epoch == 0
                || self.start > span.walk.bytes.start
            {
                continue;
            }
            let Some(predicted) = &span.walk.predicted else { continue };
            let lo = receipts.packets.partition_point(|p| p.span < index);
            let hi = receipts.packets.partition_point(|p| p.span <= index);
            let packets = &receipts.packets[lo..hi];
            let saw_packet = !packets.is_empty();
            let mut cursor = span.walk.bytes.start;
            let mut covered =
                !self.incomplete.load(Relaxed) && span::writer_still_known(span);
            // A mutable SH-values receipt cannot provide attachment, stage,
            // binding or exit proof. The legacy CP must independently confirm
            // the exact SH packet footprint for the current index/args check.
            for range in &span.shader_values {
                let i = receipts.packets[lo..hi].partition_point(|packet| packet.start < range.start);
                covered &= i.checked_sub(1).is_some_and(|i| {
                    let packet = &receipts.packets[lo + i];
                    packet.shader_values && packet.start.checked_add(8) == Some(range.start)
                        && packet.end == range.end
                });
            }
            let mut issued = 0;
            let mut zero_records = 0;
            for packet in &receipts.packets[lo..hi] {
                covered &= packet.start == cursor && !packet.other_draw;
                cursor = packet.end;
                issued += u64::from(packet.indexed);
                zero_records += u64::from(packet.zero_record);
            }
            covered &= cursor == span.walk.bytes.end;
            let lo = receipts.members.partition_point(|(i, _)| *i < index);
            let hi = receipts.members.partition_point(|(i, _)| *i <= index);
            let members: Vec<Member> = receipts.members[lo..hi]
                .iter()
                .map(|(_, member)| *member)
                .collect();
            // A recorded member must match a unique executing packet. Multiple
            // committed records for one occurrence leave the walk unproved.
            covered &= members
                .windows(2)
                .all(|m| m[0].occurrence != m[1].occurrence);
            covered &= issued == members.len() as u64 + zero_records;
            if let Some(sample) = span.walk.sample {
                sample.mark(if !members.is_empty() {
                    Stage::WithMembers
                } else if self.incomplete.load(Relaxed) {
                    Stage::ReceiptDrop
                } else if !saw_packet {
                    Stage::NoPacketReceipt
                } else if issued == 0 {
                    Stage::NoIndexedPacket
                } else if issued == zero_records {
                    Stage::ZeroRecord
                } else {
                    Stage::NoCommittedMember
                });
            }
            let positions = covered.then(|| receipt_positions(span.accepted.start, packets, &members)).flatten();
            let settled = SettledWalk {
                id: span.walk.id,
                covered: covered && positions.is_some(),
                issued,
                zero_records,
                members,
                positions,
            };
            if let Some(sample) = span.walk.sample {
                sample.record_counts(issued, super::compare::matched(predicted, &settled));
            }
            super::compare::fold(predicted, &settled);
        }
    }
}

struct Packet {
    invocation: Invocation,
    span: usize,
    start: u64,
    end: u64,
    opcode: u32,
    unmodeled_order: bool,
    operands: Option<IndirectOperands>,
    emitted: u32,
    zero_record: bool,
}

thread_local! {
    static PACKET: RefCell<Option<Packet>> = const { RefCell::new(None) };
}

pub(in crate::gpu) struct Scope(Option<Packet>);

pub(in crate::gpu) fn begin_packet(opcode: u32, at: u64, words: u64) -> Option<Scope> {
    let (invocation, span) = span::packet_origin(at, words)?;
    let _cost = TickPair::start(Group::PacketReceipt);
    let end = at.checked_add(words.checked_mul(4)?)?;
    let packet = Packet {
        invocation,
        span,
        start: at,
        end,
        opcode,
        unmodeled_order: matches!(opcode, crate::hle::libs::agc_cmd::op::COND_EXEC | crate::hle::libs::agc_cmd::op::INDIRECT_BUFFER),
        operands: None,
        emitted: 0,
        zero_record: false,
    };
    Some(Scope(PACKET.with(|slot| slot.replace(Some(packet)))))
}

/// Existing decoder cuts for known padding and successfully handled kept
/// state. Their footprints close byte gaps without supplying member values.
#[inline]
pub(in crate::gpu) fn footprint_only(opcode: u32, at: u64, words: u64) {
    if recording_packets() {
        record_footprint(opcode, at, words);
    }
}

#[cold]
fn record_footprint(opcode: u32, at: u64, words: u64) {
    let _ = begin_packet(opcode, at, words);
}

#[inline]
pub(in crate::gpu) fn unmodeled_packet_order() {
    if recording_packets() {
        PACKET.with(|slot| {
            if let Some(packet) = slot.borrow_mut().as_mut() {
                packet.unmodeled_order = true;
            }
        });
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some(packet) = PACKET.with(|slot| slot.replace(self.0.take())) else {
            return;
        };
        if !span::witnesses_active() {
            return;
        }
        let _cost = TickPair::start(Group::PacketReceipt);
        let indexed = packet.opcode == crate::hle::libs::agc_cmd::op::DRAW_INDEX_INDIRECT;
        let Some(execution) = packet.invocation.evidence.as_ref() else { return };
        execution.packet(PacketFootprint {
            start: packet.start,
            end: packet.end,
            span: packet.span,
            indexed,
            other_draw: packet.unmodeled_order
                || (!indexed && crate::gpu::core2::rcsc::is_draw(packet.opcode)),
            shader_values: packet.opcode == crate::hle::libs::agc_cmd::op::SET_SH_REG,
            zero_record: indexed && packet.zero_record && packet.emitted == 0,
            not_recorded: indexed && packet.emitted == 0,
        });
    }
}

#[inline(always)]
pub(in crate::gpu) fn wants_operands() -> bool {
    recording_packets()
        && PACKET.with(|p| {
            p.borrow()
                .as_ref()
                .is_some_and(|p| p.opcode == crate::hle::libs::agc_cmd::op::DRAW_INDEX_INDIRECT)
        })
}

pub(in crate::gpu) fn operands(value: IndirectOperands) {
    PACKET.with(|slot| {
        if let Some(packet) = slot.borrow_mut().as_mut() {
            packet.operands = Some(value);
        }
    });
}

pub(in crate::gpu) fn raw_words(words: [u32; 5], instance: u32) {
    PACKET.with(|slot| {
        if let Some(operands) = slot.borrow_mut().as_mut().and_then(|p| p.operands.as_mut()) {
            operands.words = Some(words);
            operands.instance_location = Some(instance);
        }
    });
}

pub(in crate::gpu) fn zero_validated() {
    PACKET.with(|slot| {
        if let Some(packet) = slot.borrow_mut().as_mut() {
            packet.zero_record = true;
        }
    });
}

struct PendingMember {
    execution: Arc<Execution>,
    span: usize,
    value: Member,
}

impl Drop for PendingMember {
    fn drop(&mut self) {
        PENDING.fetch_sub(1, Relaxed);
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum BatchDisposition {
    Submitted,
    Failed,
    Discarded,
}

pub(in crate::gpu) struct Batch {
    members: Vec<PendingMember>,
    terminal: AtomicBool,
}

impl Batch {
    pub(in crate::gpu) fn record(slot: &mut Option<Self>, value: impl FnOnce() -> DrawEvidence) {
        if !recording_packets() {
            return;
        }
        PACKET.with(|current| {
            let mut current = current.borrow_mut();
            let Some(p) = current.as_mut().filter(|p| p.operands.is_some()) else {
                return;
            };
            let _cost = TickPair::start(Group::BindingReceipt);
            let Some(execution) = p.invocation.evidence.as_ref() else { return };
            let pending = PENDING.load(Relaxed);
            if pending >= MAX_MEMBERS
                || PENDING
                    .compare_exchange(pending, pending + 1, Relaxed, Relaxed)
                    .is_err()
            {
                execution.drop_receipt();
                return;
            }
            let submitted = &p.invocation.submitted;
            let span = &submitted.spans[p.span];
            let occurrence = Occurrence {
                queue: submitted.queue,
                submit: submitted.sequence,
                original_ordinal: span.original_ordinal,
                accepted_ordinal: span.accepted_ordinal,
                invocation: p.invocation.number,
                replay: p.invocation.replay,
                packet_offset: p.start - span.accepted.start,
                expanded_ordinal: p.emitted,
            };
            p.emitted += 1;
            let value = Member {
                occurrence,
                operands: p.operands.unwrap(),
                draw: value(),
            };
            slot.get_or_insert_with(|| Self {
                members: Vec::new(),
                terminal: AtomicBool::new(false),
            })
            .members
            .push(PendingMember {
                execution: execution.clone(),
                span: p.span,
                value,
            });
        });
    }

    pub(in crate::gpu) fn settle(&self, result: BatchDisposition) {
        if self.terminal.swap(true, AcqRel) {
            return;
        }
        let _cost = TickPair::start(Group::BatchReceipt);
        match result {
            BatchDisposition::Submitted if span::witnesses_active() => {
                for pending in &self.members {
                    pending.execution.member(pending.span, pending.value);
                }
            }
            BatchDisposition::Failed => {
                FAILED.fetch_add(self.members.len() as u64, Relaxed);
            }
            BatchDisposition::Submitted | BatchDisposition::Discarded => {
                DISCARDS.fetch_add(self.members.len() as u64, Relaxed);
            }
        }
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.settle(BatchDisposition::Discarded);
    }
}
