//! Evidence owned by the executing CP and by the real Vulkan batch.

use std::cell::{RefCell, UnsafeCell};
use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};


pub(in crate::gpu) mod lower_draw;

use super::cost::{Group, TickPair};
use super::members::Stage;
use super::span::{self, Invocation, Issue, Submitted, WalkId};

// Room for 256 sampled member receipts per flip of the longest window.
pub(super) const MAX_MEMBERS: u64 = 256 * super::report::LONG_INTERVALS as u64;
const SLOT_BUDGET: usize = MAX_MEMBERS as usize;
static LIVE_SLOTS: AtomicUsize = AtomicUsize::new(0);
static LIVE_EXECUTIONS: AtomicU64 = AtomicU64::new(0);
// A recorded batch can outlive the window that produced its receipts.
static UNSETTLED_BATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
pub(in crate::gpu) fn submit_batches_active() -> bool {
    UNSETTLED_BATCHES.load(Relaxed) != 0 && span::lifetimes_active()
}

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
pub(super) static PACKET_FULL: AtomicU64 = AtomicU64::new(0);
pub(super) static MEMBER_FULL: AtomicU64 = AtomicU64::new(0);
pub(super) static PENDING_FULL: AtomicU64 = AtomicU64::new(0);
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
pub(in crate::gpu) enum PixelFallback {
    None,
    Fired,
    Inherited,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct InputAssemblyEvidence {
    pub(in crate::gpu) topology: Option<ash::vk::PrimitiveTopology>,
    pub(in crate::gpu) restart: Option<bool>,
    pub(in crate::gpu) discard: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct PipelineEvidence {
    pub(in crate::gpu) key: crate::gpu::gfx_key::GfxKey,
    pub(in crate::gpu) blend: [u32; 8],
    pub(in crate::gpu) write_masks: u32,
    pub(in crate::gpu) fallback: PixelFallback,
    pub(in crate::gpu) assembly: InputAssemblyEvidence,
    pub(in crate::gpu) blend_constants: Option<[u32; 4]>,
}

impl PipelineEvidence {
    // Effectively bound blend state, including write masks and inactive slots.
    pub(in crate::gpu) fn blend_slot(&self, slot: usize) -> Option<ash::vk::PipelineColorBlendAttachmentState> {
        (slot < crate::gpu::gfx_key::MAX_RT).then(|| crate::gpu::exec::draw::resolved_blend(&self.key, slot))
    }

    pub(in crate::gpu) fn inherited(mut self) -> Self {
        if self.fallback == PixelFallback::Fired {
            self.fallback = PixelFallback::Inherited;
        }
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct RenderingEvidence {
    pub(in crate::gpu) colors: [Option<i32>; 8],
    pub(in crate::gpu) depth_stencil: Option<i32>,
    pub(in crate::gpu) area: (u32, u32),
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
    pub(in crate::gpu) lower_draw: Option<lower_draw::Stamp>,
    pub(in crate::gpu) pipeline: Option<PipelineEvidence>,
    pub(in crate::gpu) rendering: Option<RenderingEvidence>,
    pub(in crate::gpu) rank: super::rank::State,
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
            lower_draw: None,
            pipeline: None,
            rendering: None,
            rank: super::rank::State::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ShaderOrigin {
    pub(super) header: u64,
    pub(super) at: u64,
}

const SHADER_ORIGIN_SLOTS: usize = 1 << 15;
type OriginSlot = span::Mailbox<Option<(u64, u64, ShaderOrigin)>>;
static SHADER_ORIGINS: OnceLock<Box<[OriginSlot]>> = OnceLock::new();
static SHADER_ORIGINS_LIVE: AtomicUsize = AtomicUsize::new(0);
static RECEIPT_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static RECEIPT_BYTES: AtomicUsize = AtomicUsize::new(0);

pub(super) fn memory_usage() -> super::memory::Usage {
    let bytes = SHADER_ORIGINS.get().map_or(0, |slots| size_of_val(&**slots));
    super::memory::Usage::new(
        SHADER_ORIGINS_LIVE.load(Relaxed) + RECEIPT_ENTRIES.load(Relaxed),
        bytes + RECEIPT_BYTES.load(Relaxed),
    )
}

pub(super) fn install_shader_origins() {
    SHADER_ORIGINS.get_or_init(|| (0..SHADER_ORIGIN_SLOTS)
        .map(|_| {
            let slot = span::Mailbox::new();
            let _ = slot.put(None);
            slot
        }).collect());
}

fn origin_slot(program: u64) -> Option<&'static OriginSlot> {
    let key = (program >> 8).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    SHADER_ORIGINS.get()?.get((key >> (64 - SHADER_ORIGIN_SLOTS.ilog2())) as usize)
}

#[inline]
pub(crate) fn record_shader_origin(program: u64, header: u64) {
    let epoch = super::readers::capture_epoch();
    if epoch != 0 {
        record_shader_origin_active(program, header, epoch);
    }
}

#[cold]
fn record_shader_origin_active(program: u64, header: u64, epoch: u64) {
    let Some(slot) = origin_slot(program) else { return; };
    let origin = ShaderOrigin { header, at: crate::gpu::flightrec::now() };
    if slot.try_update(|slot| {
        if slot.is_none() { SHADER_ORIGINS_LIVE.fetch_add(1, Relaxed); }
        *slot = Some((program, epoch, origin));
    }).is_none() {
        super::cost::reader::note_loss(epoch, super::readers::Loss::Busy, 0xb8ee04);
    }
}

fn shader_origin(program: u64, epoch: u64) -> Option<ShaderOrigin> {
    origin_slot(program)?.try_update(|slot| {
        slot.filter(|&(pc, tag, _)| pc == program && tag == epoch).map(|(_, _, origin)| origin)
    }).flatten()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Member {
    pub(super) occurrence: Occurrence,
    pub(super) operands: IndirectOperands,
    pub(super) draw: DrawEvidence,
    pub(super) shader_origins: [Option<ShaderOrigin>; 2],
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
    span: usize,
    zero_record: bool,
    record: Option<super::runs::Record>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum JoinGap {
    NoTitleIssue,
    NoLowerPacket,
    NoCommittedDraw,
    ZeroRecord,
    AmbiguousPosition,
    WriterHistory,
    ReceiptFull,
    RepeatedInvocation,
    ReportMemberFull,
}

impl JoinGap {
    pub(super) const NAMES: [&'static str; 9] = [
        "no_title_issue", "no_lower_packet", "no_committed_draw", "zero_record",
        "ambiguous_position", "writer_history", "receipt_full", "repeated_invocation", "report_member_full",
    ];
}

pub(super) struct Join {
    pub(super) pairs: Vec<(usize, usize)>,
    pub(super) gaps: [u64; JoinGap::NAMES.len()],
}

impl Join {
    fn new() -> Self {
        Self { pairs: Vec::new(), gaps: [0; JoinGap::NAMES.len()] }
    }
}

pub(super) struct SettledWalk {
    id: WalkId,
    issued: u64,
    zero_records: u64,
    executed: u64,
    members: Vec<Member>,
    prices: Vec<Option<Arc<super::price::Attempt>>>,
    pub(super) runs: super::runs::Runs,
    join: Join,
}

impl SettledWalk {
    #[cfg(test)]
    pub(super) fn fixture(covered: bool, members: Vec<Member>) -> Self {
        let mut join = Join::new();
        if covered && members.windows(2).all(|pair| pair[0].occurrence < pair[1].occurrence)
            && members.iter().all(|member| member.occurrence.expanded_ordinal == 0 && !member.draw.clear_substitution)
        {
            join.pairs.extend((0..members.len()).map(|i| (i, i)));
        }
        Self {
            id: WalkId { epoch: 1, producer: 2, activation: 3 },
            issued: members.len() as u64,
            zero_records: 0,
            executed: members.len() as u64,
            members,
            prices: Vec::new(),
            runs: super::runs::Runs::default(),
            join,
        }
    }

    pub(super) fn id(&self) -> WalkId {
        self.id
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

    pub(super) fn join(&self) -> &Join {
        &self.join
    }

    pub(super) fn executed(&self) -> u64 {
        self.executed
    }

    pub(super) fn withhold_pairs(&mut self, reason: JoinGap) {
        self.join.gaps[reason as usize] += self.join.pairs.len() as u64;
        self.join.pairs = Vec::new();
    }

    pub(super) fn release_report_members(&mut self) {
        self.withhold_pairs(JoinGap::ReportMemberFull);
        self.members = Vec::new();
        self.prices = Vec::new();
    }

    pub(super) fn price_matched(&self) {
        for &(_, lower) in &self.join.pairs {
            if let Some(Some(price)) = self.prices.get(lower) {
                price.settle(true);
            }
        }
    }
}

// All inputs are ordered by this invocation's packet positions. Each HLE
// issue must identify one title bit and one unique packet before it can pair.
fn join_positions(
    bits: impl Iterator<Item = u16>,
    issues: &[Issue],
    packets: &[PacketFootprint],
    members: &[Member],
    accepted_base: u64,
    failure: Option<JoinGap>,
) -> Join {
    let mut joined = Join::new();
    let mut at = 0usize;
    let ordered = issues.windows(2).all(|p| p[0].bit < p[1].bit && p[0].packet < p[1].packet);
    for (upper, bit) in bits.enumerate() {
        let result = (|| {
            if let Some(reason) = failure {
                return Err(reason);
            }
            if !ordered {
                return Err(JoinGap::AmbiguousPosition);
            }
            while issues.get(at).is_some_and(|issue| issue.bit < bit) {
                at += 1;
            }
            let issue = issues.get(at).filter(|issue| issue.bit == bit).ok_or(JoinGap::NoTitleIssue)?;
            let offset = issue.packet.checked_sub(accepted_base).ok_or(JoinGap::AmbiguousPosition)?;
            let lower = members.partition_point(|m| m.occurrence.packet_offset < offset);
            if let Some(member) = members.get(lower).filter(|m| m.occurrence.packet_offset == offset) {
                if member.occurrence.expanded_ordinal != 0 || member.draw.clear_substitution
                    || members.get(lower + 1).is_some_and(|m| m.occurrence.packet_offset == offset)
                {
                    return Err(JoinGap::AmbiguousPosition);
                }
                // This receipt proves that the exact indexed packet executed
                // and committed. Speculative footprints cannot disqualify it.
                return Ok(lower);
            }
            let packet = packets.partition_point(|receipt| receipt.start < issue.packet);
            let tail = &packets[packet..];
            let count = tail.partition_point(|p| p.start == issue.packet);
            return Err(if count == 0 {
                JoinGap::NoLowerPacket
            } else if tail[..count].iter().all(|receipt| receipt.zero_record) {
                JoinGap::ZeroRecord
            } else {
                JoinGap::NoCommittedDraw
            });
        })();
        match result {
            Ok(lower) => joined.pairs.push((upper, lower)),
            Err(reason) => joined.gaps[reason as usize] += 1,
        }
    }
    joined
}

// Every producer holds an Arc<Execution>. The final owner can read the
// initialized prefix only after all producers have released their Arcs.
struct Receipts<T> {
    next: AtomicUsize,
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

unsafe impl<T: Send> Sync for Receipts<T> {}

impl<T> Receipts<T> {
    fn new(capacity: usize) -> Self {
        let slots: Box<[_]> = (0..capacity).map(|_| UnsafeCell::new(MaybeUninit::uninit())).collect();
        RECEIPT_BYTES.fetch_add(size_of_val(&*slots), Relaxed);
        Self { next: AtomicUsize::new(0), slots }
    }

    fn push(&self, value: T) -> bool {
        let index = self.next.fetch_add(1, Relaxed);
        let Some(slot) = self.slots.get(index) else { return false };
        // A producer owns only its reserved slot. No reader has access yet.
        unsafe { (*slot.get()).write(value) };
        RECEIPT_ENTRIES.fetch_add(1, Relaxed);
        true
    }

    fn finish(&mut self) -> Vec<T> {
        let len = std::mem::take(self.next.get_mut()).min(self.slots.len());
        RECEIPT_ENTRIES.fetch_sub(len, Relaxed);
        self.slots[..len].iter_mut().map(|slot| unsafe { slot.get_mut().assume_init_read() }).collect()
    }
}

impl<T> Drop for Receipts<T> {
    fn drop(&mut self) {
        let len = (*self.next.get_mut()).min(self.slots.len());
        RECEIPT_ENTRIES.fetch_sub(len, Relaxed);
        RECEIPT_BYTES.fetch_sub(size_of_val(&*self.slots), Relaxed);
        for slot in &mut self.slots[..len] {
            // The final owner sees exactly the initialized prefix.
            unsafe { slot.get_mut().assume_init_drop() };
        }
    }
}

type MemberReceipt = (usize, Member, Option<Arc<super::price::Attempt>>);

pub(in crate::gpu) struct Execution {
    submitted: Arc<Submitted>,
    ordinal: u32,
    start: u64,
    order: Option<super::order::Accepted>,
    capacity: usize,
    lower_epoch: u64,
    packets: Receipts<PacketFootprint>,
    members: Receipts<MemberReceipt>,
    incomplete: AtomicBool,
}

impl Execution {
    pub(in crate::gpu) fn new(submitted: Arc<Submitted>, ordinal: u32, start: u64, issues: usize, replay: bool) -> Self {
        let capacity = issues.min(SLOT_BUDGET);
        let reserved = LIVE_SLOTS.fetch_update(Relaxed, Relaxed, |current| {
            current.checked_add(capacity).filter(|&sum| sum <= SLOT_BUDGET)
        }).is_ok();
        let capacity = if reserved { capacity } else { 0 };
        LIVE_EXECUTIONS.fetch_add(1, Relaxed);
        let order = submitted.order.and_then(|order| order.occurrence(ordinal, start, replay));
        Self {
            submitted, ordinal, start, order, capacity,
            lower_epoch: lower_draw::epoch(),
            packets: Receipts::new(capacity),
            members: Receipts::new(capacity),
            incomplete: AtomicBool::new(!reserved),
        }
    }

    fn bind_lower_positions(
        &self, span: &span::Sealed, bits: impl Iterator<Item = u16>, join: &Join, members: &mut [Member],
        accepted: impl Fn(&Issue) -> Option<super::order::Receipt>,
    ) {
        // The old walk join identifies the title issue. Lane 1 supplies
        // Accepted::receipt(issue token) here for final position credit.
        let mut entries = self.submitted.entries.iter().filter(|entry| entry.accepted == Some(self.ordinal));
        let base = entries.next().filter(|entry| entry.original == span.original_ordinal
            && entry.address == span.accepted.start
            && u64::from(entry.words) * 4 == span.accepted.end - span.accepted.start
            && entries.next().is_none()).map(|entry| entry.address);
        let mut pairs = join.pairs.iter().peekable();
        let mut issues = span.walk.issues.iter().peekable();
        for (upper, bit) in bits.enumerate() {
            let Some(&(_, lower)) = pairs.next_if(|&&(index, _)| index == upper) else { continue };
            let member = &mut members[lower];
            let Some(stamp) = &mut member.draw.lower_draw else { continue };
            if stamp.epoch != self.lower_epoch || member.occurrence.original_ordinal != span.original_ordinal {
                stamp.position = lower_draw::PositionStatus::Wrong;
                continue;
            }
            while issues.next_if(|issue| issue.bit < bit).is_some() {}
            let issue = issues.next_if(|issue| issue.bit == bit);
            let joined = issue.zip(base).and_then(|(issue, base)| {
                span.accepted.contains(&issue.packet).then(|| lower_draw::PortPosition {
                    queue: self.submitted.queue, sequence: self.submitted.sequence,
                    ordinal: self.ordinal, offset: issue.packet - base,
                })
            });
            stamp.position = lower_draw::check_position(member.occurrence, joined, issue.and_then(&accepted).map(lower_draw::PortPosition::from_receipt));
        }
    }

    fn packet(&self, packet: PacketFootprint) {
        if !self.packets.push(packet) {
            PACKET_FULL.fetch_add(1, Relaxed);
            DROPS.fetch_add(1, Relaxed);
        }
    }

    fn member(&self, span: usize, member: Member, price: Option<Arc<super::price::Attempt>>) {
        if !self.members.push((span, member, price)) {
            MEMBER_FULL.fetch_add(1, Relaxed);
            self.drop_receipt();
        }
    }

    fn drop_receipt(&self) {
        self.incomplete.store(true, Relaxed);
        DROPS.fetch_add(1, Relaxed);
    }
}

// Both slices are ordered within this span. A committed draw proves its
// packet issued even when speculative footprints filled the packet arena.
fn issued_counts(packets: &[PacketFootprint], members: &[Member], base: u64) -> (u64, u64) {
    let mut committed = members.chunk_by(|a, b| a.occurrence.packet_offset == b.occurrence.packet_offset)
        .map(|group| group[0].occurrence.packet_offset).peekable();
    let mut issued = 0;
    let mut zero_records = 0;
    for group in packets.chunk_by(|a, b| a.start == b.start) {
        let offset = group[0].start - base;
        while committed.next_if(|&at| at < offset).is_some() {
            issued += 1;
        }
        issued += 1;
        if committed.next_if(|&at| at == offset).is_none() && group.iter().all(|p| p.zero_record) {
            zero_records += 1;
        }
    }
    (issued + committed.count() as u64, zero_records)
}

fn record_at(packet: u64, accepted_base: u64, packets: &[PacketFootprint], members: &[Member]) -> Option<super::runs::Record> {
    let offset = packet.checked_sub(accepted_base)?;
    let lower = members.partition_point(|member| member.occurrence.packet_offset < offset);
    if let Some(member) = members.get(lower).filter(|member| member.occurrence.packet_offset == offset) {
        if member.occurrence.expanded_ordinal != 0
            || members.get(lower + 1).is_some_and(|next| next.occurrence.packet_offset == offset)
        {
            return None;
        }
        return Some(member.operands.into());
    }
    let first = packets.partition_point(|receipt| receipt.start < packet);
    let receipt = packets.get(first).filter(|receipt| receipt.start == packet)?;
    let record = receipt.record?;
    packets[first + 1..].iter().take_while(|receipt| receipt.start == packet)
        .all(|receipt| receipt.record == Some(record)).then_some(record)
}

impl Drop for Execution {
    fn drop(&mut self) {
        LIVE_EXECUTIONS.fetch_sub(1, Relaxed);
        LIVE_SLOTS.fetch_sub(self.capacity, Relaxed);
        if !span::witnesses_active() {
            return;
        }
        let _cost = TickPair::start(Group::Comparison);
        let mut packets = self.packets.finish();
        packets.sort_unstable_by_key(|p| (p.span, p.start));
        let mut members = self.members.finish();
        members.sort_unstable_by_key(|(span, member, _)| (*span, member.occurrence.packet_offset));
        let mut cull_writers = super::readers::cull::Writers::default();
        for (index, span) in self.submitted.spans.iter().enumerate() {
            if span.accepted_ordinal != self.ordinal || span.walk.id.epoch == 0
                || self.start > span.walk.bytes.start
            {
                continue;
            }
            let Some(predicted) = &span.walk.predicted else { continue };
            let lo = packets.partition_point(|p| p.span < index);
            let hi = packets.partition_point(|p| p.span <= index);
            let packets = &packets[lo..hi];
            let lo = members.partition_point(|(i, _, _)| *i < index);
            let hi = members.partition_point(|(i, _, _)| *i <= index);
            let receipts = &mut members[lo..hi];
            let prices = if receipts.iter().any(|(_, _, price)| price.is_some()) {
                receipts.iter_mut().map(|(_, _, price)| price.take()).collect()
            } else { Vec::new() };
            let mut members: Vec<_> = receipts.iter().map(|(_, receipt, _)| *receipt).collect();
            let (issued, zero_records) = issued_counts(packets, &members, span.accepted.start);
            let failure = if let Err(reason) = span::check_settled_writers(span) {
                if let Some(sample) = span.walk.sample {
                    sample.reject(reason);
                }
                Some(JoinGap::WriterHistory)
            } else if span.walk.issues_full || self.incomplete.load(Relaxed) {
                Some(JoinGap::ReceiptFull)
            } else {
                None
            };
            let bits = predicted.members().get().into_iter().flatten().map(|member| member.bit());
            let join = join_positions(bits, &span.walk.issues, packets, &members, span.accepted.start, failure);
            let cull_epoch = span.walk.id.epoch;
            let cull = super::readers::cull::armed(cull_epoch);
            if self.order.is_some() || cull {
                for &(upper, lower) in &join.pairs {
                    let offset = members[lower].occurrence.packet_offset;
                    let Some(packet) = span.accepted.start.checked_add(offset) else { continue; };
                    let index = span.walk.issues.partition_point(|issue| issue.packet < packet);
                    let token = span.walk.issues.get(index)
                        .filter(|issue| issue.packet == packet).and_then(|issue| issue.order);
                    let accepted = self.order.and_then(|order| order.receipt(token?));
                    if let Some(receipt) = accepted {
                        super::order::note_joined(receipt.token());
                    }
                    if cull && let Some(expected) = predicted.members().get().ok().and_then(|rows| rows.get(upper)) {
                        cull_writers.compare(cull_epoch, expected.bit(), expected.reader.as_ref(), accepted, &members[lower]);
                    }
                }
            }
            if cull && join.pairs.is_empty() {
                let _ = super::readers::cull::seal(cull_epoch, None);
            }
            if self.lower_epoch == span.walk.id.epoch && !join.pairs.is_empty() {
                let _cost = TickPair::start(Group::WitnessPipelinePosition);
                let expected = predicted.members().get().into_iter().flatten();
                let bits = expected.map(|member| member.bit());
                self.bind_lower_positions(span, bits, &join, &mut members, |issue| {
                    self.order?.receipt(issue.order?)
                });
            }
            if let Some(sample) = span.walk.sample {
                if failure != Some(JoinGap::WriterHistory) {
                    sample.mark(if !members.is_empty() {
                        Stage::WithMembers
                    } else if failure == Some(JoinGap::ReceiptFull) {
                        Stage::ReceiptDrop
                    } else if packets.is_empty() {
                        Stage::NoPacketReceipt
                    } else if issued == zero_records {
                        Stage::ZeroRecord
                    } else {
                        Stage::NoCommittedMember
                    });
                }
            }
            let runs = predicted.run_members.as_deref().map_or_else(super::runs::Runs::default, |title| {
                // Issue positions link title material identity to the actual
                // indirect operands, including CPU-read records skipped for no work.
                let mut issues = span.walk.issues.iter().peekable();
                let ordered = failure.is_none() && span.walk.issues.windows(2)
                    .all(|p| p[0].bit < p[1].bit && p[0].packet < p[1].packet);
                super::runs::Runs::walk(title.iter().map(|&(bit, material)| {
                    let record = ordered.then(|| {
                        while issues.next_if(|issue| issue.bit < bit).is_some() {}
                        let issue = issues.next_if(|issue| issue.bit == bit)?;
                        record_at(issue.packet, span.accepted.start, packets, &members)
                    }).flatten();
                    (material, record)
                }))
            });
            let settled = SettledWalk {
                id: span.walk.id, issued, zero_records, executed: members.len() as u64, members, prices, runs, join,
            };
            super::compare::publish(self.submitted.clone(), index, settled);
        }
    }
}

struct Packet {
    invocation: Invocation,
    span: usize,
    start: u64,
    operands: Option<IndirectOperands>,
    emitted: u32,
    zero_record: bool,
}

thread_local! {
    static PACKET: RefCell<Option<Packet>> = const { RefCell::new(None) };
}

pub(in crate::gpu) struct Scope(Option<Packet>);

pub(in crate::gpu) fn begin_packet(gate: u32, opcode: u32, at: u64, words: u64) -> Option<Scope> {
    if !span::witnesses_enabled(gate) || !executions_active() {
        return None;
    }
    if opcode != crate::hle::libs::agc_cmd::op::DRAW_INDEX_INDIRECT || words != 5 {
        return None;
    }
    let (invocation, span) = span::packet_origin(at, words)?;
    let _cost = TickPair::start(Group::PacketReceipt);
    let packet = Packet { invocation, span, start: at, operands: None, emitted: 0, zero_record: false };
    Some(Scope(PACKET.with(|slot| slot.replace(Some(packet)))))
}

impl Drop for Scope {
    fn drop(&mut self) {
        let Some(packet) = PACKET.with(|slot| slot.replace(self.0.take())) else {
            return;
        };
        let _cost = TickPair::start(Group::PacketReceipt);
        let Some(execution) = packet.invocation.evidence.as_ref() else { return };
        execution.packet(PacketFootprint {
            start: packet.start,
            span: packet.span,
            zero_record: packet.zero_record && packet.emitted == 0,
            record: packet.operands.map(Into::into),
        });
    }
}

#[inline(always)]
pub(in crate::gpu) fn wants_operands() -> bool {
    recording_packets()
        && PACKET.with(|p| {
            p.borrow().is_some()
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
    price: Option<Arc<super::price::Attempt>>,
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

enum C3Settlement {
    Receipt(super::packet::c3::Receipt),
    Retry(super::packet::c3::Retry),
    /// The whole Spot pass's settlement (the key map's records and 7B's credit), run at the batch's disposition.
    Issue(Box<dyn super::packet::keymap::Settlement>),
}

pub(in crate::gpu) struct Batch {
    members: Vec<PendingMember>,
    terminal: AtomicBool,
    oldcore: super::oldcore::Batch,
    c3: Vec<C3Settlement>,
}

impl Batch {
    fn empty() -> Self {
        UNSETTLED_BATCHES.fetch_add(1, Relaxed);
        Self { members: Vec::new(), terminal: AtomicBool::new(false), oldcore: super::oldcore::Batch::default(), c3: Vec::new() }
    }

    #[cfg(test)]
    pub(in crate::gpu) fn fixture_empty() -> Self { Self::empty() }

    #[cfg(test)]
    pub(in crate::gpu) fn fixture_terminal(&self) -> bool { self.terminal.load(Acquire) }

    pub(in crate::gpu) fn record_old(slot: &mut Option<Self>, path: super::oldcore::Path) {
        super::oldcore::recorded(path, |receipt| receipt.attach(&mut slot.get_or_insert_with(Self::empty).oldcore));
    }

    pub(super) fn attach_c3(slot: &mut Option<Self>, receipt: super::packet::c3::Receipt) {
        slot.get_or_insert_with(Self::empty).c3.push(C3Settlement::Receipt(receipt));
    }

    /// The whole pass's settlement goes on the batch its draws were recorded in.
    pub(in crate::gpu) fn attach_issue(slot: &mut Option<Self>, issue: Box<dyn super::packet::keymap::Settlement>) {
        slot.get_or_insert_with(Self::empty).c3.push(C3Settlement::Issue(issue));
    }

    pub(in crate::gpu) fn record(slot: &mut Option<Self>, value: impl FnOnce() -> DrawEvidence) {
        use super::packet::DrawRecord;
        let mut value = Some(value);
        let packet_draw = match super::packet::draw_record() {
            DrawRecord::None => None,
            DrawRecord::Compare => {
                let draw = value.take().unwrap()();
                if let Some(receipt) = super::packet::compare_draw(draw) { Self::attach_c3(slot, receipt); }
                Some(draw)
            }
            DrawRecord::Retry(retry) => {
                let draw = value.take().unwrap()();
                slot.get_or_insert_with(Self::empty).c3.push(C3Settlement::Retry(retry.with_clear(draw.clear_substitution)));
                Some(draw)
            }
        };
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
            if PENDING.fetch_update(Relaxed, Relaxed, |pending| {
                (pending < MAX_MEMBERS).then_some(pending + 1)
            }).is_err() {
                PENDING_FULL.fetch_add(1, Relaxed);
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
            let draw = packet_draw.unwrap_or_else(|| value.take().unwrap()());
            let epoch = span.walk.id.epoch;
            let shader_origins = if span.walk.reader_capture {
                [draw.vertex, draw.pixel.flatten()].map(|program| program.and_then(|pc| shader_origin(pc, epoch)))
            } else {
                [None; 2]
            };
            let value = Member { occurrence, operands: p.operands.unwrap(), draw, shader_origins };
            slot.get_or_insert_with(Self::empty)
            .members
            .push(PendingMember {
                execution: execution.clone(),
                span: p.span,
                price: if occurrence.expanded_ordinal == 0 && !value.draw.clear_substitution {
                    super::price::attempt()
                } else { None },
                value,
            });
        });
    }

    pub(in crate::gpu) fn settle(&self, result: BatchDisposition) {
        if self.terminal.swap(true, AcqRel) {
            return;
        }
        UNSETTLED_BATCHES.fetch_sub(1, Relaxed);
        for entry in &self.c3 {
            match entry {
                C3Settlement::Receipt(receipt) => receipt.settle(result),
                C3Settlement::Retry(retry) => retry.settle(result),
                C3Settlement::Issue(issue) => issue.settle(result),
            }
        }
        self.oldcore.settle(matches!(result, BatchDisposition::Submitted));
        let _cost = TickPair::start(Group::BatchReceipt);
        for pending in &self.members {
            if let Some(price) = &pending.price {
                if !matches!(result, BatchDisposition::Submitted) || !span::witnesses_active() {
                    price.settle(false);
                }
            }
        }
        match result {
            BatchDisposition::Submitted if span::witnesses_active() => {
                for pending in &self.members {
                    pending.execution.member(pending.span, pending.value, pending.price.clone());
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

#[cfg(test)]
mod tests {
    use super::*;

    fn member(offset: u64) -> Member {
        Member {
            occurrence: Occurrence {
                queue: u32::MAX, submit: 7, original_ordinal: 2, accepted_ordinal: 1,
                invocation: 3, replay: 0, packet_offset: offset, expanded_ordinal: 0,
            },
            operands: IndirectOperands {
                base: 0, offset: 999, index_base: 0, index_count: 0,
                index_width: None, instance_location: None, words: None,
            },
            draw: DrawEvidence::cached(None),
            shader_origins: [None; 2],
        }
    }

    #[test]
    fn position_join_retains_neighbors_around_missing_and_duplicate_receipts() {
        let issues = [
            Issue { bit: 0, packet: 100, order: None },
            Issue { bit: 2, packet: 120, order: None },
            Issue { bit: 3, packet: 140, order: None },
            Issue { bit: 4, packet: 160, order: None },
            Issue { bit: 5, packet: 180, order: None },
        ];
        let packets = [
            PacketFootprint { span: 0, start: 100, zero_record: false, record: None },
            PacketFootprint { span: 0, start: 140, zero_record: true, record: None },
            PacketFootprint { span: 0, start: 160, zero_record: false, record: None },
            PacketFootprint { span: 0, start: 180, zero_record: false, record: None },
        ];
        let lower = [member(0), member(60), member(60), member(80)];
        let join = join_positions(0..=5, &issues, &packets, &lower, 100, None);
        assert_eq!(join.pairs, [(0, 0), (5, 3)]);
        assert_eq!(join.gaps[JoinGap::NoTitleIssue as usize], 1);
        assert_eq!(join.gaps[JoinGap::NoLowerPacket as usize], 1);
        assert_eq!(join.gaps[JoinGap::ZeroRecord as usize], 1);
        assert_eq!(join.gaps[JoinGap::AmbiguousPosition as usize], 1);

        let blocked = join_positions(0..=5, &issues, &packets, &lower, 100, Some(JoinGap::WriterHistory));
        assert!(blocked.pairs.is_empty());
        assert_eq!(blocked.gaps[JoinGap::WriterHistory as usize], 6);

        let alias = [issues[0], issues[1], Issue { bit: 3, packet: 80, order: None }, Issue { bit: 4, packet: 100, order: None }];
        let blocked = join_positions(0..=5, &alias, &packets, &lower, 100, None);
        assert!(blocked.pairs.is_empty());
        assert_eq!(blocked.gaps[JoinGap::AmbiguousPosition as usize], 6);
    }

    #[test]
    fn speculative_packet_receipts_do_not_hide_one_submitted_draw() {
        let issues = [Issue { bit: 0, packet: 100, order: None }];
        let packets = [
            PacketFootprint { span: 0, start: 100, zero_record: true, record: None },
            PacketFootprint { span: 0, start: 100, zero_record: false, record: None },
        ];
        let join = join_positions(0..=0, &issues, &packets, &[member(0)], 100, None);
        assert_eq!(join.pairs, [(0, 0)]);
        assert_eq!(join.gaps, [0; JoinGap::NAMES.len()]);
    }

    #[test]
    fn committed_draws_count_when_packet_footprints_fill() {
        let zero = PacketFootprint { span: 0, start: 100, zero_record: true, record: None };
        assert_eq!(issued_counts(&[zero, zero], &[member(0), member(20)], 100), (2, 0));
        assert_eq!(issued_counts(&[zero], &[], 100), (1, 1));
    }

    #[test]
    fn distinct_receipt_writers_can_fill_slots_without_drops() {
        let mut receipts = Receipts::new(128);
        std::thread::scope(|scope| {
            let shared = &receipts;
            for producer in 0..4 {
                scope.spawn(move || {
                    for value in 0..32 {
                        assert!(shared.push(producer * 32 + value));
                    }
                });
            }
        });
        assert!(!receipts.push(128));
        let mut results = receipts.finish();
        results.sort_unstable();
        assert!(results.into_iter().eq(0..128));
    }
}
