//! Live member draw input for the shadow walk family (`record::Family::fits`).
//!
//! Each `NativeMember` joins three reads of one indexed-indirect issue: the title's own
//! `sceAgcDcbDrawIndexIndirect` arguments (argument offset and modifier), the instance location the
//! title bound at that call (read from game memory, never derived from the modifier), and A10's
//! frozen argument record with its publication. The receipt is the reader's reaching snapshot of
//! the same issue, so a member whose encoder or generation was not proved stays `Unreadable`.
//!
//! Each `StateRun` comes from the issue rows of its members: the title's root call that reached
//! them (root array, state run record `S` and the inline index V# at `S+8`, read at the call), the
//! index the encoder held at each issue, and that root call's kept stream table. The members are
//! then checked against their run's real index bounds.
//!
//! Each run also carries what the title held at its root call: the bytes of the root slots the
//! array pointed at (read at the call, read again at walk close and refused if they differ) and
//! the material it selected. `prepare` attaches them and hands the walk to the caller's sink.
//!
//! `typed_walk` then builds the `NativeWalk` from the prepared walk and the members' reader
//! projections at close: the walk's identity and technique, the constructor words of the default
//! rows, each material index's header-pair stage inputs and its cull and front face (from the raster
//! constructor's own arguments), each with its proof. A reader value with no typed form stays
//! unread by name.
//!
//! native: nothing here owns a packet. `observe` and `typed_walk` check the walk as `derive` will
//! and count the result. The walk's packets keep their existing owner until a live program store
//! and resolver take the typed walk.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::derive::{DerivedMember, DerivedRun};
use super::record::{
    Class, DefaultWord, DrawWords, Family, Field, MaterialRun, MemberDraw, NativeMember, NativeWalk, NotOwned, RootSlot,
    StateRun, Version, VertexStream, WalkState, COLOR_SLOTS, DEFAULTS, MAX_MEMBERS, ROOT_SLOTS, SHADOW_WALK,
};
use super::super::game::{GameField, TraceId};
use super::super::readers::{
    HeaderInput, IndirectPublication, RootRecord, ShaderStage, StreamTable, TableRefusal, Value, WalkTitle,
};

const ISSUE: u32 = 0xad8f11;
const CALL_UNSEEN: TraceId = TraceId { reason: "issue_call_unseen", next_rva: ISSUE };
const CALL_JOIN: TraceId = TraceId { reason: "issue_call_bit_changed", next_rva: ISSUE };
const LOCATION_UNSEEN: TraceId = TraceId { reason: "instance_location_unseen", next_rva: ISSUE };

/// The title's arguments at one indexed-indirect issue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct IssueCall {
    pub(in crate::gpu::native_pass) bit: u16,
    pub(in crate::gpu::native_pass) offset: u32,
    pub(in crate::gpu::native_pass) modifier: u64,
}

/// What the readers froze for the same issue.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_pass) struct IssueReading {
    pub(in crate::gpu::native_pass) bit: u16,
    /// The reaching snapshot's sequence, scoped to the walk's encoder generation and mapping.
    pub(in crate::gpu::native_pass) receipt: Result<u64, TraceId>,
    /// A10's copy: the record base, the five argument words and their publication.
    pub(in crate::gpu::native_pass) draw: Result<(u64, [u32; 5], IndirectPublication), TraceId>,
}

fn title<T>(field: &'static str, receipt: Result<u64, TraceId>, value: Result<T, TraceId>) -> Field<T> {
    match (value, receipt) {
        (Ok(value), Ok(serial)) => Field::Read { value, class: Class::Title, version: Version::Receipt(serial) },
        (Err(trace), _) | (_, Err(trace)) => Field::Unreadable { field, trace },
    }
}

/// Where in a walk the issue receipts were lost, read from the rows' own receipts in issue order.
/// A receipt is the reaching snapshot of the walk's encoder generation, so this places the loss of
/// that generation against the walk's issues without naming a cause the rows do not carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReceiptLoss {
    /// No row proved a receipt: the generation was lost at or before the walk's first issue.
    AllRows,
    /// Rows proved first and a later row refused: the generation was lost during the walk.
    AfterProved,
    /// A row proved after an earlier row refused: the refusals were not one lost generation.
    Recovered,
}

impl ReceiptLoss {
    fn name(self) -> &'static str {
        match self {
            Self::AllRows => "all_rows",
            Self::AfterProved => "after_proved",
            Self::Recovered => "recovered",
        }
    }
}

/// The first refused receipt of a walk: its issue bit, its trace and whether rows proved before it.
#[derive(Default)]
struct ReceiptScan {
    first: Option<(u16, TraceId, bool)>,
    proved: bool,
    recovered: bool,
}

impl ReceiptScan {
    fn see(&mut self, bit: u16, receipt: Result<u64, TraceId>) {
        match receipt {
            Ok(_) => {
                self.recovered |= self.first.is_some();
                self.proved = true;
            }
            Err(trace) if self.first.is_none() => self.first = Some((bit, trace, self.proved)),
            Err(_) => {}
        }
    }

    fn finish(self) -> Option<(u16, TraceId, ReceiptLoss)> {
        let (bit, trace, proved_before) = self.first?;
        let loss = if self.recovered {
            ReceiptLoss::Recovered
        } else if proved_before {
            ReceiptLoss::AfterProved
        } else {
            ReceiptLoss::AllRows
        };
        Some((bit, trace, loss))
    }
}

const RECEIPT_LOSS_ROWS: usize = 8;
/// Walks with a refused receipt, by first trace and placement, with the first walk's first bit.
static RECEIPT_LOSSES: Mutex<Vec<(ReceiptLoss, TraceId, u16, u64)>> = Mutex::new(Vec::new());
static RECEIPT_LOSS_UNNAMED: AtomicU64 = AtomicU64::new(0);

/// Counts one walk's lost receipt. The walk's own refusal is unchanged and still names its field.
fn note_receipt_loss(lost: (u16, TraceId, ReceiptLoss)) {
    let (bit, trace, loss) = lost;
    let Ok(mut rows) = RECEIPT_LOSSES.lock() else {
        RECEIPT_LOSS_UNNAMED.fetch_add(1, Relaxed);
        return;
    };
    if let Some(row) = rows.iter_mut().find(|row| row.0 == loss && row.1 == trace) {
        row.3 += 1;
    } else if rows.len() < RECEIPT_LOSS_ROWS {
        rows.push((loss, trace, bit, 1));
    } else {
        RECEIPT_LOSS_UNNAMED.fetch_add(1, Relaxed);
    }
}

fn take_receipt_losses() -> (Vec<(ReceiptLoss, TraceId, u16, u64)>, u64) {
    let rows = RECEIPT_LOSSES.lock().map(|mut rows| std::mem::take(&mut *rows)).unwrap_or_default();
    (rows, RECEIPT_LOSS_UNNAMED.swap(0, Relaxed))
}

/// One member, in the run the walk's own state list assigned to its bit.
pub(in crate::gpu::native_pass) fn member(
    walk: WalkTitle, run: u16, reading: IssueReading, call: Result<IssueCall, TraceId>, location: Result<u32, TraceId>,
) -> NativeMember {
    let receipt = reading.receipt;
    let call = call.and_then(|call| if call.bit == reading.bit { Ok(call) } else { Err(CALL_JOIN) });
    NativeMember {
        walk,
        bit: reading.bit,
        run,
        offset: title("argument.offset", receipt, call.map(|call| call.offset)),
        draw: match reading.draw {
            Ok((base, words, publication)) => Field::Read {
                value: MemberDraw { base, words: DrawWords(words) },
                class: Class::CardData,
                version: Version::A10(publication),
            },
            Err(trace) => Field::Unreadable { field: "argument.words", trace },
        },
        modifier: title("argument.modifier", receipt, call.map(|call| call.modifier)),
        instance_location: title("argument.instance_location", receipt, location),
    }
}

/// The walk's members, in issue order. The three issue lists are pushed by the same call, so they
/// join by position and must agree on each bit; a walk whose lists differ refuses by name.
pub(in crate::gpu::native_pass) fn members(
    walk: WalkTitle,
    readings: impl Iterator<Item = IssueReading>,
    calls: &[IssueCall],
    locations: &[(u16, GameField<u32>)],
    run_of: impl Fn(u16) -> Option<usize>,
    out: &mut Vec<NativeMember>,
) -> Result<(), NotOwned> {
    out.clear();
    let mut receipts = ReceiptScan::default();
    for (i, reading) in readings.enumerate() {
        if i >= MAX_MEMBERS {
            return Err(NotOwned::reason("record_capacity"));
        }
        receipts.see(reading.bit, reading.receipt);
        let run = run_of(reading.bit).and_then(|run| u16::try_from(run).ok())
            .ok_or(NotOwned::at("member.run", "member_bit_not_in_walk", ISSUE))?;
        let call = calls.get(i).copied().ok_or(CALL_UNSEEN);
        let location = match locations.get(i) {
            Some((bit, location)) if *bit == reading.bit => location.get().copied(),
            Some(_) => Err(CALL_JOIN),
            None => Err(LOCATION_UNSEEN),
        };
        out.push(member(walk, run, reading, call, location));
    }
    if let Some(lost) = receipts.finish() {
        note_receipt_loss(lost);
    }
    if out.len() != calls.len() || out.len() != locations.len() {
        return Err(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE));
    }
    Ok(())
}

/// Checks the members as `derive` does, short of each run's index bounds: one walk identity, the
/// title's offset for each bit, one A10 publication, rising bits and one instance location a run.
pub(in crate::gpu::native_pass) fn check(walk: WalkTitle, members: &[NativeMember]) -> Result<usize, NotOwned> {
    if members.is_empty() {
        return Err(NotOwned::reason("walk_empty"));
    }
    let mut last: Option<(u16, u16, u32)> = None;
    let mut a10 = None;
    for m in members {
        if m.walk != walk {
            return Err(NotOwned::reason("member.walk_identity"));
        }
        let (derived, location, proof) = super::derive::member_input(m)?;
        if last.is_some_and(|(run, bit, _)| m.run < run || bit >= derived.bit) || a10.is_some_and(|old| old != proof) {
            return Err(NotOwned::reason("argument.order_or_version"));
        }
        if last.is_some_and(|(run, _, prior)| run == m.run && prior != location) {
            return Err(NotOwned::reason("argument.instance_location"));
        }
        last = Some((m.run, derived.bit, location));
        a10 = Some(proof);
    }
    Ok(members.len())
}

const ROOT_CALL: u32 = 0xad8e38;
const STREAM_CHECK: u32 = 0xa23318;
const ROOT_DIFFERS: TraceId = TraceId { reason: "run_root_call_differs", next_rva: ROOT_CALL };
const INDEX_DIFFERS: TraceId = TraceId { reason: "index_reaching_differs", next_rva: ROOT_CALL };
const SLOT0_UNREAD: TraceId = TraceId { reason: "stream_slot0_unread", next_rva: STREAM_CHECK };
const SLOT_SNAPSHOT: TraceId = TraceId { reason: "root_slot_snapshot_unproduced", next_rva: 0x9819d0 };

/// The title's root call that reached one issue, as the bindings reader kept it at the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct RootCall {
    /// The reader's sequence of the call on its encoder.
    pub(in crate::gpu::native_pass) sequence: u64,
    pub(in crate::gpu::native_pass) root: u64,
    /// The state run record `S`.
    pub(in crate::gpu::native_pass) run: u64,
    /// The inline index V# at `S+8`.
    pub(in crate::gpu::native_pass) inline: [u32; 4],
    /// The stream receipt's comparison of the table's slot 0 with `S+8`, when the receipt is armed.
    pub(in crate::gpu::native_pass) slot0: Option<bool>,
}

/// The index the encoder held at an issue: base, count and element width in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ReachingIndex {
    pub(in crate::gpu::native_pass) base: u64,
    pub(in crate::gpu::native_pass) count: u32,
    pub(in crate::gpu::native_pass) width: u32,
}

/// What the readers froze about one issue's run.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct IssueRun {
    pub(in crate::gpu::native_pass) bit: u16,
    pub(in crate::gpu::native_pass) receipt: Result<u64, TraceId>,
    pub(in crate::gpu::native_pass) call: Result<RootCall, TraceId>,
    pub(in crate::gpu::native_pass) index: Result<ReachingIndex, TraceId>,
    /// The root call's kept 11 V# and table address, with the table's birth stamp.
    pub(in crate::gpu::native_pass) stream: Result<(VertexStream, u64), TraceId>,
}

impl IssueRun {
    pub(in crate::gpu::native_pass) fn unread(bit: u16, trace: TraceId) -> Self {
        Self { bit, receipt: Err(trace), call: Err(trace), index: Err(trace), stream: Err(trace) }
    }
}

/// A kept stream table as the run's stream, or the table's refusal by its own name. A table with
/// no birth stamp has no identity to version the field by.
pub(in crate::gpu::native_pass) fn kept_stream(
    table: Result<StreamTable, TableRefusal>,
) -> Result<(VertexStream, u64), TraceId> {
    let refused = |why: TableRefusal| TraceId { reason: why.name(), next_rva: STREAM_CHECK };
    let table = table.map_err(refused)?;
    if table.generation() == 0 {
        return Err(refused(TableRefusal::BindingUnproven));
    }
    Ok((VertexStream { vsharp: table.words(), pointer: table.source() }, table.generation()))
}

/// The root call's inline V#, kept only while the encoder holds the same base, count and width at
/// the issue. A count the title's send rule skipped leaves the earlier count in force, so it differs.
fn inline_index(call: RootCall, reaching: Result<ReachingIndex, TraceId>) -> Result<[u32; 4], TraceId> {
    let reaching = reaching?;
    let index = super::derive::index(call.inline);
    if (index.base, index.count, u32::from(index.width)) == (reaching.base, reaching.count, reaching.width) {
        Ok(call.inline)
    } else {
        Err(INDEX_DIFFERS)
    }
}

fn state_run(row: IssueRun, mapping: u64, material: u16) -> StateRun<'static> {
    let (receipt, call) = (row.receipt, row.call);
    StateRun {
        material,
        state_address: title("state.address", receipt, call.map(|call| call.run)),
        root: title("bindings.root", receipt, call.map(|call| call.root)),
        stream: match row.stream {
            Ok((value, generation)) => {
                Field::Read { value, class: Class::CardData, version: Version::Reaching { mapping, generation } }
            }
            Err(trace) => Field::Unreadable { field: "stream.selection", trace },
        },
        index_descriptor: title("index.descriptor", receipt, call.and_then(|call| inline_index(call, row.index))),
        ordinary: title("stream.ordinary", receipt, call.and_then(|call| call.slot0.ok_or(SLOT0_UNREAD))),
        slots: [Field::Unreadable { field: "root.slots", trace: SLOT_SNAPSHOT }; ROOT_SLOTS.len()],
    }
}

fn join(rows: &mut impl Iterator<Item = IssueRun>, m: &NativeMember) -> Result<IssueRun, NotOwned> {
    rows.next().filter(|row| row.bit == m.bit).ok_or(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE))
}

/// The walk's runs in run order, from the issue rows of their members, joined by position and
/// bit. Every member of a run must reach the same root call and index. `material_of` gives the
/// game's material run of a state run; consecutive runs of one material share a material index.
pub(in crate::gpu::native_pass) fn runs(
    members: &[NativeMember],
    mut rows: impl Iterator<Item = IssueRun>,
    mapping: u64,
    material_of: impl Fn(u16) -> Option<u16>,
    out: &mut Vec<StateRun<'static>>,
) -> Result<(), NotOwned> {
    out.clear();
    let mut material: Option<(u16, u16)> = None;
    let mut sequence = None;
    let mut i = 0;
    while let Some(first) = members.get(i) {
        if usize::from(first.run) != out.len() {
            return Err(NotOwned::at("run.order", "state_run_order", ROOT_CALL));
        }
        let game = material_of(first.run).ok_or(NotOwned::at("run.material", "material_run_unread", ROOT_CALL))?;
        let index = match material {
            Some((prior, index)) if prior == game => index,
            Some((_, index)) => index + 1,
            None => 0,
        };
        material = Some((game, index));
        let mut row = join(&mut rows, first)?;
        i += 1;
        while let Some(m) = members.get(i).filter(|m| m.run == first.run) {
            let next = join(&mut rows, m)?;
            if next.call != row.call {
                row.call = Err(ROOT_DIFFERS);
            }
            if next.index != row.index {
                row.index = Err(INDEX_DIFFERS);
            }
            i += 1;
        }
        if let Ok(call) = row.call {
            if sequence.is_some_and(|prior| prior > call.sequence) {
                return Err(NotOwned::at("run.root_call", "root_call_order", ROOT_CALL));
            }
            sequence = Some(call.sequence);
        }
        out.push(state_run(row, mapping, index));
    }
    if rows.next().is_some() {
        return Err(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE));
    }
    Ok(())
}

/// Checks each run as `derive` does and every member against its run's index bounds.
pub(in crate::gpu::native_pass) fn check_runs(runs: &[StateRun<'_>], members: &[NativeMember]) -> Result<usize, NotOwned> {
    let mut start = 0;
    for (i, run) in runs.iter().enumerate() {
        let len = members[start..].iter().take_while(|m| usize::from(m.run) == i).count();
        if len == 0 {
            return Err(NotOwned::reason("state_run_order"));
        }
        super::derive::run_input(run, &members[start..start + len])?;
        start += len;
    }
    if runs.is_empty() || start != members.len() {
        return Err(NotOwned::reason("state_run_order"));
    }
    Ok(runs.len())
}

const SLOT_CALL: u32 = 0x9819d0;
const SLOT_CHANGED: TraceId = TraceId { reason: "root_slot_changed_after_call", next_rva: SLOT_CALL };
const SLOT_REREAD: TraceId = TraceId { reason: "root_slot_reread_unread", next_rva: SLOT_CALL };
const SLOT_NAMES: [&str; ROOT_SLOTS.len()] = ["slot.constants", "slot.material", "slot.mesh", "slot.resources", "slot.instances"];
/// The most bytes of one slot the root call record keeps.
const MAX_SLOT: usize = 0x1000;

/// What the readers froze about one issue's root call record: the ticket of the slot bytes and
/// material the title held at the call that reached the issue (`readers` `slots`).
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct IssueRecord {
    pub(in crate::gpu::native_pass) bit: u16,
    pub(in crate::gpu::native_pass) receipt: Result<u64, TraceId>,
    pub(in crate::gpu::native_pass) ticket: Result<u64, TraceId>,
}

/// One slot's bytes in the walk's arena, as read at the root call and verified at the walk's close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SlotBytes {
    address: u64,
    start: usize,
    len: usize,
}

/// One run's root call record, owned at walk close. Its slot bytes sit in the walk's arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct RunRecord {
    ticket: u64,
    receipt: Result<u64, TraceId>,
    /// The material pointer the walk frame selected and its slot mask.
    material: Result<(u64, u32), TraceId>,
    slots: [Result<SlotBytes, TraceId>; ROOT_SLOTS.len()],
}

impl RunRecord {
    fn unread(trace: TraceId) -> Self {
        Self { ticket: 0, receipt: Err(trace), material: Err(trace), slots: [Err(trace); ROOT_SLOTS.len()] }
    }
}

/// The material the title selected at a run's root call, as the program shape's inputs.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct RunMaterial {
    pub(in crate::gpu::native_pass) identity: Field<u64>,
    pub(in crate::gpu::native_pass) mask: Field<u32>,
}

/// A walk whose members and runs held, with each run's slot snapshots and material from the
/// title's own root call. Fields that could not be read stay `Unreadable` with their trace.
#[allow(dead_code)]
pub(in crate::gpu::native_pass) struct Prepared<'a> {
    pub(in crate::gpu::native_pass) members: &'a [NativeMember],
    pub(in crate::gpu::native_pass) runs: &'a [StateRun<'a>],
    /// One a run, in run order.
    pub(in crate::gpu::native_pass) materials: &'a [RunMaterial],
    /// The run records joined and every run's material held (`check_materials`).
    pub(in crate::gpu::native_pass) checked: bool,
}

fn join_record(rows: &mut impl Iterator<Item = IssueRecord>, m: &NativeMember) -> Result<IssueRecord, NotOwned> {
    rows.next().filter(|row| row.bit == m.bit).ok_or(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE))
}

/// A run's record from its root call's ticket. Each slot's bytes are appended to `arena` as read
/// at the call, then read again now: bytes that differ were rewritten after the call and the title's
/// consumption of them is not proved, so the slot refuses rather than keep either version.
fn one_record(
    ticket: Result<u64, TraceId>,
    receipt: Result<u64, TraceId>,
    take: &mut impl FnMut(u64, &mut Vec<u8>) -> Result<(RootRecord, [usize; ROOT_SLOTS.len()]), TraceId>,
    reread: &dyn Fn(u64, &mut [u8]) -> Option<()>,
    arena: &mut Vec<u8>,
) -> RunRecord {
    let ticket = match ticket {
        Ok(ticket) => ticket,
        Err(trace) => return RunRecord::unread(trace),
    };
    let mark = arena.len();
    let (record, starts) = match take(ticket, arena) {
        Ok(taken) => taken,
        Err(trace) => {
            arena.truncate(mark);
            return RunRecord::unread(trace);
        }
    };
    let slots = std::array::from_fn(|i| -> Result<SlotBytes, TraceId> {
        let at = record.slots[i]?;
        let (start, len) = (starts[i], at.len as usize);
        let mut now = [0u8; MAX_SLOT];
        let live = now.get_mut(..len).ok_or(SLOT_REREAD)?;
        reread(at.address, live).ok_or(SLOT_REREAD)?;
        if arena.get(start..start + len) != Some(&*live) {
            return Err(SLOT_CHANGED);
        }
        Ok(SlotBytes { address: at.address, start, len })
    });
    RunRecord { ticket, receipt, material: Ok((record.material, record.mask)), slots }
}

/// The walk's run records in run order, from the issue rows of their members, joined by position
/// and bit. Every member of a run must have reached the same root call: members that did not leave
/// that run's record unread by name, never the first member's.
pub(in crate::gpu::native_pass) fn run_records(
    members: &[NativeMember],
    mut rows: impl Iterator<Item = IssueRecord>,
    mut take: impl FnMut(u64, &mut Vec<u8>) -> Result<(RootRecord, [usize; ROOT_SLOTS.len()]), TraceId>,
    reread: &dyn Fn(u64, &mut [u8]) -> Option<()>,
    arena: &mut Vec<u8>,
    out: &mut Vec<RunRecord>,
) -> Result<(), NotOwned> {
    out.clear();
    let mut i = 0;
    while let Some(first) = members.get(i) {
        let row = join_record(&mut rows, first)?;
        let mut ticket = row.ticket;
        i += 1;
        while let Some(m) = members.get(i).filter(|m| m.run == first.run) {
            if join_record(&mut rows, m)?.ticket != row.ticket {
                ticket = Err(ROOT_DIFFERS);
            }
            i += 1;
        }
        out.push(one_record(ticket, row.receipt, &mut take, reread, arena));
    }
    if rows.next().is_some() {
        return Err(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE));
    }
    Ok(())
}

/// A run with its slot snapshots and material attached. The slots are title data read at the root
/// call: `CardData`, versioned by the call's ticket within the walk's mapping.
fn bound_run<'a>(run: StateRun<'static>, record: &RunRecord, arena: &'a [u8], mapping: u64) -> (StateRun<'a>, RunMaterial) {
    let slots = std::array::from_fn(|i| match record.slots[i] {
        Ok(SlotBytes { address, start, len }) => match arena.get(start..start + len) {
            Some(bytes) => Field::Read {
                value: RootSlot { address, bytes },
                class: Class::CardData,
                version: Version::Reaching { mapping, generation: record.ticket },
            },
            None => Field::Unreadable { field: SLOT_NAMES[i], trace: SLOT_REREAD },
        },
        Err(trace) => Field::Unreadable { field: SLOT_NAMES[i], trace },
    });
    let material = RunMaterial {
        identity: title("material.identity", record.receipt, record.material.map(|(pointer, _)| pointer)),
        mask: title("material.mask", record.receipt, record.material.map(|(_, mask)| mask)),
    };
    let run = StateRun {
        material: run.material,
        state_address: run.state_address,
        root: run.root,
        stream: run.stream,
        index_descriptor: run.index_descriptor,
        ordinary: run.ordinary,
        slots,
    };
    (run, material)
}

/// The material the title selected must be one object for the runs the game groups under one
/// material index, and must be read at all.
pub(in crate::gpu::native_pass) fn check_materials(runs: &[StateRun<'_>], records: &[RunRecord]) -> Result<usize, NotOwned> {
    if runs.len() != records.len() {
        return Err(NotOwned::reason("material_run_records_differ"));
    }
    let mut prior: Option<(u16, u64)> = None;
    for (run, record) in runs.iter().zip(records) {
        let (pointer, _) = record.material.map_err(|trace| NotOwned::at("material.identity", trace.reason, trace.next_rva))?;
        if pointer == 0 {
            return Err(NotOwned::reason("material.identity"));
        }
        if prior.is_some_and(|(index, was)| index == run.material && was != pointer) {
            return Err(NotOwned::at("material.identity", "material_identity_differs", ROOT_CALL));
        }
        prior = Some((run.material, pointer));
    }
    Ok(runs.len())
}

const VALUE_UNCONVERTED: TraceId = TraceId { reason: "reader_value_unconverted", next_rva: SHADOW_WALK };
const FIELD_ABSENT: TraceId = TraceId { reason: "reader_field_absent", next_rva: SHADOW_WALK };
const VALUE_DIFFERS: TraceId = TraceId { reason: "reader_value_differs_in_walk", next_rva: SHADOW_WALK };
const NO_MEMBERS: TraceId = TraceId { reason: "walk_empty", next_rva: SHADOW_WALK };
const MATERIAL_DIFFERS: TraceId = TraceId { reason: "material_identity_differs", next_rva: ROOT_CALL };

/// The walk's reader projections at its close, by member bit.
pub(in crate::gpu::native_pass) trait Readers {
    /// The reader field of `name` that has no slot or face, if the readers have one.
    fn field(&self, name: &'static str) -> Option<usize>;
    /// That field's projected value for the member of `bit`.
    fn value(&self, bit: u16, field: usize) -> GameField<Value>;
}

/// What the walk's close read beside its members and runs.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct WalkClose {
    family: Family,
    walk: WalkTitle,
    /// The walk's entry snapshot sequence, the receipt of its walk-level title values.
    receipt: Result<u64, TraceId>,
    technique: Result<u32, TraceId>,
    /// The clip word the walk's issue calls read. Without it the depth clip row has no input.
    clip: Option<ClipEvidence>,
    /// The walk's own primitive restart state. Without it the restart row has no walk source.
    restart: Option<RestartEvidence>,
}

impl WalkClose {
    /// A walk of the shadow family: the walk scope proved it kind 0 through the single-mask entry
    /// before its close (`GameScope::single_mask_kind_zero`). `technique` is the context's material
    /// selector (`C+0x138`), read at close under the walk's mapping.
    pub(in crate::gpu::native_pass) fn shadow(
        walk: WalkTitle, mask: u64, draw_index: i32, receipt: Result<u64, TraceId>, technique: Result<u32, TraceId>,
    ) -> Self {
        let family = Family { rva: SHADOW_WALK, kind: 0, mask, single_mask: true, draw_index };
        Self { family, walk, receipt, technique, clip: None, restart: None }
    }

    /// The walk with the clip word its issue calls read, which types the depth clip row.
    pub(in crate::gpu::native_pass) fn with_clip(self, clip: ClipEvidence) -> Self {
        Self { clip: Some(clip), ..self }
    }

    /// The walk with its own primitive restart state, which answers the restart row in place of the
    /// console reset census.
    pub(in crate::gpu::native_pass) fn with_restart(self, restart: RestartEvidence) -> Self {
        Self { restart: Some(restart), ..self }
    }
}

/// PA_CL_CLIP_CNTL (context 0x204) as the title's encoder holds it at `[encoder+0xfc]`. The three
/// title writers (`clip::SITES`: +0x903871, +0x994b22, +0x994f35) store the word there and then
/// append the register, so the word read at an issue call is the one the title last appended.
const CLIP_WORD: &str = "raster.depth_clip";
pub(in crate::gpu::native_pass) const CLIP_WORD_OFFSET: u64 = 0xfc;
pub(in crate::gpu::native_pass) const CLIP_WORD_UNREAD: TraceId = TraceId { reason: "depth_clip_word_unread", next_rva: ISSUE };
/// The title's writer hooks keep the encoder's clip window (`packet.rs` `ClipSlot`); the direct
/// walk has no route to that proof yet, so its issue words stay unproved.
pub(in crate::gpu::native_pass) const CLIP_WINDOW_UNROUTED: TraceId =
    TraceId { reason: "depth_clip_window_unrouted", next_rva: 0x903871 };
const CLIP_IMAGE_UNCHECKED: TraceId = TraceId { reason: "depth_clip_image_unchecked", next_rva: 0x903857 };
const CLIP_IMAGE_MISMATCH: TraceId = TraceId { reason: "depth_clip_image_mismatch", next_rva: 0x903857 };
const CLIP_NO_ISSUE: TraceId = TraceId { reason: "depth_clip_no_issue_word", next_rva: ISSUE };
const CLIP_DISCARD: TraceId = TraceId { reason: "depth_clip_word_discard_set", next_rva: 0x903857 };
/// One plane disabled: Vulkan's one `depthClipEnable` has no such state, so the word stays unconverted.
const CLIP_NEAR_ONLY: TraceId = TraceId { reason: "depth_clip_near_disabled_only", next_rva: 0x903857 };
const CLIP_FAR_ONLY: TraceId = TraceId { reason: "depth_clip_far_disabled_only", next_rva: 0x903857 };
const CLIP_REASONS: [TraceId; 9] = [
    CLIP_WORD_UNREAD, CLIP_WINDOW_UNROUTED, CLIP_IMAGE_UNCHECKED, CLIP_IMAGE_MISMATCH, CLIP_NO_ISSUE,
    CLIP_DISCARD, CLIP_NEAR_ONLY, CLIP_FAR_ONLY, VALUE_DIFFERS,
];

/// The one clip word every issue call of a walk read, or why there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ClipEvidence {
    word: Result<u32, TraceId>,
}

impl ClipEvidence {
    /// `words`: the word read at each issue call, in issue order. `image`: whether the title's clip
    /// writers are the verified code (`None`: not checked). `window`: the writer hooks saw this
    /// encoder's clip window before the walk and no writer ran inside it, so the words are the
    /// appended state and not only the encoder's copy.
    pub(in crate::gpu::native_pass) fn from_issues(
        words: &[Result<u32, TraceId>], image: Option<bool>, window: Result<(), TraceId>,
    ) -> Self {
        let read = words.iter().filter(|word| word.is_ok()).count() as u64;
        CLIP_COUNTS[0].fetch_add(read, Relaxed);
        CLIP_COUNTS[1].fetch_add(words.len() as u64 - read, Relaxed);
        let word = issue_word(words, image, window, [CLIP_IMAGE_UNCHECKED, CLIP_IMAGE_MISMATCH, CLIP_NO_ISSUE]);
        Self { word }
    }
}

/// The one word every issue call of a walk read, under the writers' image check and their hooks'
/// window proof, or why there is none: `refusals` names no image check, a mismatched image and no issue.
fn issue_word(
    words: &[Result<u32, TraceId>], image: Option<bool>, window: Result<(), TraceId>, refusals: [TraceId; 3],
) -> Result<u32, TraceId> {
    let [unchecked, mismatch, no_issue] = refusals;
    match image {
        None => Err(unchecked),
        Some(false) => Err(mismatch),
        Some(true) => window.and_then(|()| {
            let mut seen = None;
            for &word in words {
                let word = word?;
                if seen.is_some_and(|prior| prior != word) {
                    return Err(VALUE_DIFFERS);
                }
                seen = Some(word);
            }
            seen.ok_or(no_issue)
        }),
    }
}

/// GE_MULTI_PRIM_IB_RESET_EN (uconfig 0x24b; `drawstate::restart_mode`) as the title held it for
/// one walk. The title has no restart call of its own: it states the word only through its
/// register writers, and the word persists on the queue. So a word proves the walk only under the
/// writers' image check and a hooks' window that covers the walk; nothing else here is evidence.
pub(in crate::gpu::native_pass) const RESTART_WORD_UNREAD: TraceId =
    TraceId { reason: "primitive_restart_word_unread", next_rva: ISSUE };
/// No restart writer hook reaches the direct walk yet, so a production walk has no window.
pub(in crate::gpu::native_pass) const RESTART_WINDOW_UNROUTED: TraceId =
    TraceId { reason: "primitive_restart_window_unrouted", next_rva: ISSUE };
const RESTART_IMAGE_UNCHECKED: TraceId = TraceId { reason: "primitive_restart_image_unchecked", next_rva: ISSUE };
const RESTART_IMAGE_MISMATCH: TraceId = TraceId { reason: "primitive_restart_image_mismatch", next_rva: ISSUE };
const RESTART_NO_ISSUE: TraceId = TraceId { reason: "primitive_restart_no_issue_word", next_rva: ISSUE };
/// The walk's primitive restart word, or why there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct RestartEvidence {
    word: Result<u32, TraceId>,
}

impl RestartEvidence {
    /// `words`: the reset word the title held at each issue call, in issue order. `image`: whether
    /// the title's restart writers are the verified code (`None`: not checked). `window`: their hooks
    /// saw the queue's word before the walk and no writer ran inside it.
    pub(in crate::gpu::native_pass) fn from_issues(
        words: &[Result<u32, TraceId>], image: Option<bool>, window: Result<(), TraceId>,
    ) -> Self {
        Self { word: issue_word(words, image, window, [RESTART_IMAGE_UNCHECKED, RESTART_IMAGE_MISMATCH, RESTART_NO_ISSUE]) }
    }

    /// Even full coverage without a write cannot establish the initial value. An observed
    /// queue setup or a real issue word must establish it before restart can be used.
    pub(in crate::gpu::native_pass) fn unwritten(image: Option<bool>, window: Result<(), TraceId>) -> Self {
        let word = match image {
            None => Err(RESTART_IMAGE_UNCHECKED),
            Some(false) => Err(RESTART_IMAGE_MISMATCH),
            Some(true) => window.and(Err(RESTART_NO_ISSUE)),
        };
        Self { word }
    }
}

/// Vulkan `depthClipEnable` from the word's ZCLIP_NEAR_DISABLE (bit 26) and ZCLIP_FAR_DISABLE
/// (bit 27): both clear clips, both set does not. A word with DX_RASTERIZATION_KILL (bit 22) set
/// contradicts the walk's discard row and is not typed.
fn depth_clip(word: u32) -> Result<u64, TraceId> {
    if word & (1 << 22) != 0 {
        return Err(CLIP_DISCARD);
    }
    match (word >> 26) & 3 {
        0 => Ok(1),
        3 => Ok(0),
        1 => Err(CLIP_NEAR_ONLY),
        _ => Err(CLIP_FAR_ONLY),
    }
}

/// Issue words read, issue words unread, then depth clip rows by `CLIP_REASONS` and one for others.
static CLIP_COUNTS: [AtomicU64; 2 + CLIP_REASONS.len() + 1] = [const { AtomicU64::new(0) }; 2 + CLIP_REASONS.len() + 1];

/// The one value every member's reader holds for `name`, or the first refusal by its own trace.
fn agreed(members: &[NativeMember], name: &'static str, readers: &dyn Readers) -> Result<Value, TraceId> {
    let field = readers.field(name).ok_or(FIELD_ABSENT)?;
    let mut seen: Option<Value> = None;
    for m in members {
        let value = *readers.value(m.bit, field).get()?;
        if seen.is_some_and(|prior| prior != value) {
            return Err(VALUE_DIFFERS);
        }
        seen = Some(value);
    }
    seen.ok_or(NO_MEMBERS)
}

/// A typed field from a reader value. `convert` gives the value with its proof; a value it cannot
/// type stays unread as unconverted, never a default.
fn typed<T>(
    field: &'static str, value: Result<Value, TraceId>, convert: impl FnOnce(Value) -> Option<(T, Class, Version)>,
) -> Field<T> {
    match value.and_then(|value| convert(value).ok_or(VALUE_UNCONVERTED)) {
        Ok((value, class, version)) => Field::Read { value, class, version },
        Err(trace) => Field::Unreadable { field, trace },
    }
}

mod state;
use self::state::pass_state;

/// The constructor words of the `GameWord` default rows the readers hold. `raster.depth_clip` has
/// no reader: it comes from the walk's issue calls, and without them its row refuses by name.
const DEFAULT_WORDS: [&str; 2] = ["raster.polygon_mode", "raster.depth_bounds_test"];

/// The walk's `GameWord` defaults and how many of them it has.
fn default_words(members: &[NativeMember], close: &WalkClose, readers: &dyn Readers) -> ([DefaultWord; 3], usize) {
    let receipt = close.receipt;
    let [polygon, bounds] = DEFAULT_WORDS.map(|field| DefaultWord {
        field,
        value: typed(field, receipt.and_then(|_| agreed(members, field, readers)), |value| match (value, receipt) {
            (Value::U32(word), Ok(serial)) => Some((u64::from(word), Class::Title, Version::Receipt(serial))),
            _ => None,
        }),
    });
    let clip = close.clip.map(|clip| clip.word.and_then(depth_clip));
    let words = if clip.is_some() { 3 } else { 2 };
    let clip = DefaultWord { field: CLIP_WORD, value: title(CLIP_WORD, receipt, clip.unwrap_or(Err(CLIP_NO_ISSUE))) };
    ([polygon, bounds, clip], words)
}

/// What the walk proved of its own setter state: the discard bit of its proved clip word and, when
/// routed, its restart word, each under the walk's receipt. A walk without the word, its proof or
/// its receipt proves nothing; routed restart evidence answers the restart row even then, by name.
fn walk_facts(close: &WalkClose) -> super::super::setters::WalkFacts {
    let word = close.receipt.and(close.clip.map_or(Err(CLIP_NO_ISSUE), |clip| clip.word));
    let facts = super::super::setters::WalkFacts::clip_word(word.map_err(|trace| trace.reason));
    match close.restart {
        Some(restart) => facts.with_restart(close.receipt.and(restart.word).map_err(|trace| trace.reason)),
        None => facts,
    }
}

mod material;
use self::material::material_runs;

thread_local! {
    static TYPED: RefCell<(Vec<MaterialRun>, Vec<DerivedRun>, Vec<DerivedMember>)> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Builds the typed walk of a checked prepared walk and hands it to `f`. Every field is the title's
/// value with its proof or unread by name; the walk's runs and members are the prepared ones.
fn with_walk<R>(
    prepared: &Prepared<'_>, close: WalkClose, readers: &dyn Readers, materials: &mut Vec<MaterialRun>,
    f: impl FnOnce(&NativeWalk<'_>) -> R,
) -> R {
    material_runs(prepared, close.receipt, readers, materials);
    let (defaults, words) = default_words(prepared.members, &close, readers);
    f(&NativeWalk {
        family: close.family,
        identity: title("walk.identity", close.receipt, Ok(close.walk)),
        technique: title("walk.technique", close.receipt, close.technique),
        state: pass_state(prepared.members, readers),
        defaults: &defaults[..words],
        // The console reset census counts the old command processor's register writes
        // (`cp.rs` `setter_packet`) in its own order and completes only at the window's close. It
        // is no evidence for a title walk and stays off. The walk adds only what its own issue
        // calls and restart evidence proved; every reset row without such a fact refuses by name.
        setter_census: super::super::setters::Summary::default().with_walk(walk_facts(&close)),
        materials: &materials[..],
        runs: prepared.runs,
        members: prepared.members,
    })
}

/// Walks typed, typed walks `derive` refused, typed walks it accepted.
static TYPED_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Typed inputs read: walks with each walk-level value, then material runs with each stage input.
const TYPED_READ: [&str; 9] = [
    "walk.identity", "walk.technique", "raster.polygon_mode", "raster.depth_bounds_test",
    "stage.pixel", "spec.vertex.wave_size", "spec.pixel.wave_size", "spec.pixel.color_export_formats",
    CLIP_WORD,
];
static TYPED_READS: [AtomicU64; TYPED_READ.len()] = [const { AtomicU64::new(0) }; TYPED_READ.len()];

fn count_reads(walk: &NativeWalk<'_>) {
    let read = |i: usize, yes: bool| if yes { TYPED_READS[i].fetch_add(1, Relaxed); };
    read(0, matches!(walk.identity, Field::Read { .. }));
    read(1, matches!(walk.technique, Field::Read { .. }));
    // By name: each default row has its own count whatever rows the walk has.
    for word in walk.defaults {
        if let Some(i) = TYPED_READ.iter().position(|name| *name == word.field) {
            read(i, matches!(word.value, Field::Read { .. }));
        }
        if let Field::Unreadable { field: CLIP_WORD, trace } = word.value {
            let row = CLIP_REASONS.iter().position(|reason| *reason == trace).unwrap_or(CLIP_REASONS.len());
            CLIP_COUNTS[2 + row].fetch_add(1, Relaxed);
        }
    }
    for m in walk.materials {
        read(4, matches!(m.pixel, Field::Read { .. }));
        read(5, matches!(m.vs_wave_size, Field::Read { .. }));
        read(6, matches!(m.ps_wave_size, Field::Read { .. }));
        read(7, matches!(m.ps_color_exports, Field::Read { .. }));
    }
}

/// Builds the typed walk of a checked prepared walk and checks it as the recorder's `derive` will.
/// Nothing is recorded, submitted or presented: the outcome is counted and a refusal keeps its name.
pub(in crate::gpu::native_pass) fn typed_walk(
    prepared: &Prepared<'_>, close: WalkClose, readers: &dyn Readers,
) -> Result<usize, NotOwned> {
    typed_walk_with(prepared, close, readers, |_| {})
}

/// Pass a checked walk to the queue observer while its title reads still have the lifetime of the close.
/// Ownership of a byte span alone does not make the draw state valid. Keep both results separate.
pub(in crate::gpu::native_pass) fn typed_walk_with(
    prepared: &Prepared<'_>, close: WalkClose, readers: &dyn Readers,
    observe: impl FnOnce(&NativeWalk<'_>),
) -> Result<usize, NotOwned> {
    if !prepared.checked {
        return Err(NotOwned::reason("walk_unchecked"));
    }
    let result = TYPED.with_borrow_mut(|(materials, runs, members)| {
        with_walk(prepared, close, readers, materials, |walk| {
            count_reads(walk);
            observe(walk);
            runs.clear();
            runs.resize(walk.runs.len(), DerivedRun::default());
            members.clear();
            members.resize(walk.members.len(), DerivedMember::default());
            super::derive::derive(walk, &DEFAULTS, runs, members).map(|_| walk.members.len())
        })
    });
    TYPED_COUNTS[0].fetch_add(1, Relaxed);
    match result {
        Ok(_) => { TYPED_COUNTS[2].fetch_add(1, Relaxed); }
        Err(reason) => {
            TYPED_COUNTS[1].fetch_add(1, Relaxed);
            named(reason);
        }
    }
    result
}

/// Proven walks, refused walks, proven members, refusals past the named rows, then walks whose
/// runs were proven, walks whose runs refused and proven runs.
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Walks whose runs' material was proven, walks refused, proven material runs.
static MATERIAL_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Runs whose slot snapshot was kept and verified, in `ROOT_SLOTS` order.
static SLOT_COUNTS: [AtomicU64; ROOT_SLOTS.len()] = [const { AtomicU64::new(0) }; ROOT_SLOTS.len()];
const REFUSAL_ROWS: usize = 32;
static REFUSALS: Mutex<Vec<(NotOwned, u64)>> = Mutex::new(Vec::new());

thread_local! {
    static SCRATCH: RefCell<Vec<NativeMember>> = const { RefCell::new(Vec::new()) };
    static RUN_SCRATCH: RefCell<Vec<StateRun<'static>>> = const { RefCell::new(Vec::new()) };
    static ARENA: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static RECORDS: RefCell<Vec<RunRecord>> = const { RefCell::new(Vec::new()) };
}

/// Attaches each run's root call record, checks the material, counts the outcome and hands the
/// prepared walk to `sink`. A walk whose records could not be joined hands over its runs with
/// every slot unread by name. The run and member checks above it do not depend on this.
#[allow(clippy::too_many_arguments)]
fn prepare(
    members: &[NativeMember],
    runs: &mut Vec<StateRun<'static>>,
    mapping: u64,
    records: impl Iterator<Item = IssueRecord>,
    take: impl FnMut(u64, &mut Vec<u8>) -> Result<(RootRecord, [usize; ROOT_SLOTS.len()]), TraceId>,
    reread: &dyn Fn(u64, &mut [u8]) -> Option<()>,
    sink: impl FnOnce(&Prepared<'_>),
) {
    ARENA.with_borrow_mut(|arena| RECORDS.with_borrow_mut(|kept| {
        arena.clear();
        let joined = run_records(members, records, take, reread, arena, kept);
        if joined.is_err() {
            kept.clear();
        }
        let arena: &[u8] = arena;
        let missing = RunRecord::unread(SLOT_SNAPSHOT);
        let (mut bound, mut materials) = (Vec::with_capacity(runs.len()), Vec::with_capacity(runs.len()));
        for (i, run) in runs.drain(..).enumerate() {
            let (run, material) = bound_run(run, kept.get(i).unwrap_or(&missing), arena, mapping);
            bound.push(run);
            materials.push(material);
        }
        let verdict = joined.and_then(|()| {
            for record in kept.iter() {
                for (i, slot) in record.slots.iter().enumerate() {
                    match slot {
                        Ok(_) => { SLOT_COUNTS[i].fetch_add(1, Relaxed); }
                        Err(trace) => named(NotOwned::at(SLOT_NAMES[i], trace.reason, trace.next_rva)),
                    }
                }
            }
            check_materials(&bound, kept)
        });
        let checked = verdict.is_ok();
        match verdict {
            Ok(count) => {
                MATERIAL_COUNTS[0].fetch_add(1, Relaxed);
                MATERIAL_COUNTS[2].fetch_add(count as u64, Relaxed);
            }
            Err(reason) => {
                MATERIAL_COUNTS[1].fetch_add(1, Relaxed);
                named(reason);
            }
        }
        sink(&Prepared { members, runs: &bound, materials: &materials, checked });
    }));
}

/// Builds and checks one closed walk's members, then, when they hold, its runs with each member's
/// index bounds, and counts the outcome. The checked runs carry the title's root slot snapshots
/// and material (`records`, from the root calls' tickets, with `take` giving each ticket's bytes
/// and `reread` the walk's memory now) and go to `sink`, which owns whatever is made from them.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_pass) fn observe(
    walk: WalkTitle,
    readings: impl Iterator<Item = IssueReading>,
    rows_dropped: bool,
    issues_full: bool,
    calls: &[IssueCall],
    locations: &[(u16, GameField<u32>)],
    run_of: impl Fn(u16) -> Option<usize>,
    run_rows: impl Iterator<Item = IssueRun>,
    mapping: u64,
    material_of: impl Fn(u16) -> Option<u16>,
    records: impl Iterator<Item = IssueRecord>,
    take: impl FnMut(u64, &mut Vec<u8>) -> Result<(RootRecord, [usize; ROOT_SLOTS.len()]), TraceId>,
    reread: &dyn Fn(u64, &mut [u8]) -> Option<()>,
    sink: impl FnOnce(&Prepared<'_>),
) -> Result<usize, NotOwned> {
    let result = if rows_dropped || issues_full {
        Err(NotOwned::at("member.issue_rows", "issue_rows_full", ISSUE))
    } else {
        SCRATCH.with_borrow_mut(|out| {
            members(walk, readings, calls, locations, run_of, out)?;
            check(walk, out)
        })
    };
    note(result, 0);
    if result.is_ok() {
        let checked = SCRATCH.with_borrow(|built| RUN_SCRATCH.with_borrow_mut(|out| {
            runs(built, run_rows, mapping, material_of, out)?;
            let count = check_runs(out, built)?;
            prepare(built, out, mapping, records, take, reread, sink);
            Ok(count)
        }));
        note(checked, 4);
    }
    result
}

/// `base` 0 counts members, 4 counts runs.
fn note(result: Result<usize, NotOwned>, base: usize) {
    match result {
        Ok(count) => {
            COUNTS[base].fetch_add(1, Relaxed);
            COUNTS[base + 2].fetch_add(count as u64, Relaxed);
        }
        Err(reason) => {
            COUNTS[base + 1].fetch_add(1, Relaxed);
            named(reason);
        }
    }
}

/// Counts one refusal under its own field and trace.
fn named(reason: NotOwned) {
    let Ok(mut rows) = REFUSALS.lock() else { return };
    if let Some(row) = rows.iter_mut().find(|(seen, _)| *seen == reason) {
        row.1 += 1;
    } else if rows.len() < REFUSAL_ROWS {
        rows.push((reason, 1));
    } else {
        COUNTS[3].fetch_add(1, Relaxed);
    }
}

/// The counts and named refusals since the last take.
pub(in crate::gpu::native_pass) fn take() -> ([u64; 7], Vec<(NotOwned, u64)>) {
    let (counts, _, rows) = take_all();
    (counts, rows)
}

/// `take`, with the material counts and the runs whose slot snapshot was kept, by slot.
fn take_all() -> ([u64; 7], ([u64; 3], [u64; ROOT_SLOTS.len()]), Vec<(NotOwned, u64)>) {
    let counts = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let material = std::array::from_fn(|i| MATERIAL_COUNTS[i].swap(0, Relaxed));
    let slots = std::array::from_fn(|i| SLOT_COUNTS[i].swap(0, Relaxed));
    let rows = REFUSALS.lock().map(|mut rows| std::mem::take(&mut *rows)).unwrap_or_default();
    // A discarding `take` also ends the window's receipt losses; `render` reads them first.
    drop(take_receipt_losses());
    (counts, (material, slots), rows)
}

/// One report row of the window's member and run inputs. These are reads checked at walk close:
/// nothing was recorded, submitted or presented through them.
pub(in crate::gpu::native_pass) fn render(out: &mut String, label: &str) {
    use std::fmt::Write;
    let (receipt_losses, receipt_unnamed) = take_receipt_losses();
    let ([walks, refused, members, unnamed, run_walks, run_refused, runs], ([material_walks, material_refused, material_runs], slots), rows) =
        take_all();
    let _ = write!(
        out,
        "NPASS DIRECT_INPUT label={label} unit=closed_walk scope=checked_only walks={walks} walks_refused={refused} \
         members={members} run_walks={run_walks} run_walks_refused={run_refused} runs={runs} \
         material_walks={material_walks} material_walks_refused={material_refused} material_runs={material_runs} \
         slot_runs_kept=constants:{},material:{},mesh:{},resources:{},instances:{} refusals_unnamed={unnamed}",
        slots[0], slots[1], slots[2], slots[3], slots[4],
    );
    let [typed, typed_refused, typed_derived]: [u64; 3] = std::array::from_fn(|i| TYPED_COUNTS[i].swap(0, Relaxed));
    let _ = write!(out, " typed_walks={typed} typed_walks_refused={typed_refused} typed_walks_derived={typed_derived} typed_read=");
    for (i, name) in TYPED_READ.iter().enumerate() {
        let _ = write!(out, "{}{name}:{}", if i == 0 { "" } else { "," }, TYPED_READS[i].swap(0, Relaxed));
    }
    let clip: [u64; CLIP_COUNTS.len()] = std::array::from_fn(|i| CLIP_COUNTS[i].swap(0, Relaxed));
    let _ = write!(out, " clip_issue_words=read:{},unread:{} depth_clip_unread=", clip[0], clip[1]);
    for (i, reason) in CLIP_REASONS.iter().map(|trace| trace.reason).chain(["other"]).enumerate() {
        let _ = write!(out, "{}{reason}:{}", if i == 0 { "" } else { "," }, clip[2 + i]);
    }
    // Walks whose issue receipts were refused: where in the walk, the first trace and the first issue bit.
    for (loss, trace, bit, count) in receipt_losses {
        let _ = write!(out, " receipt_loss.{}.{}.{:#x}={count}@bit{bit}", loss.name(), trace.reason, trace.next_rva);
    }
    if receipt_unnamed != 0 {
        let _ = write!(out, " receipt_loss_unnamed={receipt_unnamed}");
    }
    for (reason, count) in rows {
        let _ = write!(out, " refused.{}.{}={count}", reason.field, reason.trace);
    }
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::readers::IndirectRecordCopy;

    const WALK: WalkTitle = WalkTitle { section: 0x10, descriptor: 0x20, context: 0x30, encoder: 0x40, cb: 0x50 };
    // Instance location 0x8e: modifier bit 2 set, bit 4 clear, location field 2.
    const MODIFIER: u64 = 4 | (2 << 19);

    fn reading(bit: u16) -> IssueReading {
        let words = [6, 1, u32::from(bit) * 6, 0, 0];
        IssueReading { bit, receipt: Ok(7), draw: Ok((0x2000, words, IndirectRecordCopy::test_publication())) }
    }

    fn call(bit: u16) -> IssueCall { IssueCall { bit, offset: u32::from(bit) * 20, modifier: MODIFIER } }

    fn location(bit: u16, value: u32) -> (u16, GameField<u32>) { (bit, GameField::Read(value)) }

    fn run_of(bit: u16) -> Option<usize> { (bit < 3).then_some(usize::from(bit / 2)) }

    fn built(readings: &[IssueReading], calls: &[IssueCall], locations: &[(u16, GameField<u32>)])
        -> (Result<(), NotOwned>, Vec<NativeMember>)
    {
        let mut out = Vec::new();
        let result = members(WALK, readings.iter().copied(), calls, locations, run_of, &mut out);
        (result, out)
    }

    #[test]
    fn proven_issue_rows_build_members_derive_accepts() {
        let bits = [0, 1, 2];
        let (result, out) = built(&bits.map(reading), &bits.map(call), &bits.map(|bit| location(bit, 0x8e)));
        assert_eq!(result, Ok(()));
        assert_eq!(check(WALK, &out), Ok(3));
        assert_eq!(out.iter().map(|m| (m.bit, m.run)).collect::<Vec<_>>(), [(0, 0), (1, 0), (2, 1)]);
        let m = &out[2];
        assert!(matches!(m.offset, Field::Read { value: 40, class: Class::Title, version: Version::Receipt(7) }));
        assert!(matches!(m.modifier, Field::Read { value: MODIFIER, class: Class::Title, .. }));
        assert!(matches!(m.instance_location, Field::Read { value: 0x8e, class: Class::Title, .. }));
        let Field::Read { value, class: Class::CardData, version: Version::A10(_) } = m.draw else { panic!("A10 words") };
        assert_eq!(value, MemberDraw { base: 0x2000, words: DrawWords([6, 1, 12, 0, 0]) });
    }

    #[test]
    fn unproved_receipt_keeps_its_trace_and_refuses() {
        let bits = [0, 1];
        let mut readings = bits.map(reading);
        let lost = TraceId { reason: "generation_changed", next_rva: 0x910f7e };
        readings[1].receipt = Err(lost);
        let (result, out) = built(&readings, &bits.map(call), &bits.map(|bit| location(bit, 0x8e)));
        assert_eq!(result, Ok(()));
        assert!(matches!(out[1].offset, Field::Unreadable { field: "argument.offset", trace } if trace == lost));
        assert_eq!(check(WALK, &out), Err(NotOwned::at("argument.offset", "generation_changed", 0x910f7e)));
    }

    const WRITER: TraceId = TraceId { reason: "ambiguous_writer_order", next_rva: 0x910f7e };

    fn scanned(receipts: &[Result<u64, TraceId>]) -> Option<(u16, TraceId, ReceiptLoss)> {
        let mut scan = ReceiptScan::default();
        for (bit, receipt) in receipts.iter().enumerate() {
            scan.see(bit as u16, *receipt);
        }
        scan.finish()
    }

    #[test]
    fn a_walk_with_no_proved_receipt_places_the_loss_at_or_before_its_first_issue() {
        // The pm11wi flip 508 walk: two issues, every receipt refused with the same writer trace.
        let bits = [0, 1];
        let mut readings = bits.map(reading);
        readings.iter_mut().for_each(|row| row.receipt = Err(WRITER));
        let (result, out) = built(&readings, &bits.map(call), &bits.map(|bit| location(bit, 0x8e)));
        assert_eq!(result, Ok(()));
        assert_eq!(scanned(&[Err(WRITER), Err(WRITER)]), Some((0, WRITER, ReceiptLoss::AllRows)));
        // The refusal is unchanged: the walk still names argument.offset and the writer trace.
        assert_eq!(check(WALK, &out), Err(NotOwned::at("argument.offset", "ambiguous_writer_order", 0x910f7e)));
    }

    #[test]
    fn a_loss_after_proved_rows_names_the_first_refused_bit() {
        let lost = TraceId { reason: "encoder_generation_changed", next_rva: 0x910f7e };
        assert_eq!(scanned(&[Ok(3), Ok(4), Err(WRITER), Err(lost)]), Some((2, WRITER, ReceiptLoss::AfterProved)));
    }

    #[test]
    fn a_row_proved_after_a_refusal_is_not_one_lost_generation() {
        assert_eq!(scanned(&[Err(WRITER), Ok(5)]), Some((0, WRITER, ReceiptLoss::Recovered)));
        assert_eq!(scanned(&[Ok(3), Err(WRITER), Ok(5)]), Some((1, WRITER, ReceiptLoss::Recovered)));
    }

    #[test]
    fn proved_receipts_place_no_loss_and_keep_the_walk_accepted() {
        assert_eq!(scanned(&[Ok(3), Ok(4)]), None);
        assert_eq!(scanned(&[]), None);
        let bits = [0, 1, 2];
        let (result, out) = built(&bits.map(reading), &bits.map(call), &bits.map(|bit| location(bit, 0x8e)));
        assert_eq!(result, Ok(()));
        assert_eq!(check(WALK, &out), Ok(3));
    }

    #[test]
    fn location_read_apart_from_the_modifier_must_agree() {
        let bits = [0, 1];
        let (result, out) = built(&bits.map(reading), &bits.map(call), &[location(0, 0x8e), location(1, 0x8c)]);
        assert_eq!(result, Ok(()));
        assert_eq!(check(WALK, &out), Err(NotOwned::reason("argument.instance_location")));
    }

    #[test]
    fn title_offset_and_a10_refusal_are_not_replaced() {
        let bits = [0, 1];
        let mut calls = bits.map(call);
        calls[1].offset = 0;
        let locations = bits.map(|bit| location(bit, 0x8e));
        let (_, out) = built(&bits.map(reading), &calls, &locations);
        assert_eq!(check(WALK, &out), Err(NotOwned::reason("argument.offset")));
        let mut readings = bits.map(reading);
        let retired = TraceId { reason: "a10_retired", next_rva: 0xa23f00 };
        readings[0].draw = Err(retired);
        let (_, out) = built(&readings, &bits.map(call), &locations);
        assert_eq!(check(WALK, &out), Err(NotOwned::at("argument.words", "a10_retired", 0xa23f00)));
    }

    #[test]
    fn unjoined_issue_lists_refuse_the_walk() {
        let bits = [0, 1];
        let locations = bits.map(|bit| location(bit, 0x8e));
        let (result, out) = built(&bits.map(reading), &[call(0)], &locations);
        assert_eq!(result, Err(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE)));
        assert!(matches!(out[1].offset, Field::Unreadable { trace, .. } if trace == CALL_UNSEEN));
        let (result, _) = built(&[reading(3)], &[call(3)], &[location(3, 0x8e)]);
        assert_eq!(result, Err(NotOwned::at("member.run", "member_bit_not_in_walk", ISSUE)));
        let (result, out) = built(&[reading(0)], &[call(1)], &[location(0, 0x8e)]);
        assert_eq!(result, Ok(()));
        assert!(matches!(out[0].modifier, Field::Unreadable { trace, .. } if trace == CALL_JOIN));
        assert_eq!(check(WALK, &[]), Err(NotOwned::reason("walk_empty")));
    }

    // Four-byte indices at 0x2000, 18 of them: the members' draws end at 6, 12 and 18.
    const INLINE: [u32; 4] = [0x2000, 0x4_0000, 18, 0];
    const REACHING: ReachingIndex = ReachingIndex { base: 0x2000, count: 18, width: 4 };

    fn root_call(run: u16, inline: [u32; 4]) -> RootCall {
        let run = u64::from(run);
        RootCall { sequence: 10 + run, root: 0x3000 + run * 8, run: 0x1000 + run * 32, inline, slot0: Some(true) }
    }

    fn table(inline: [u32; 4]) -> (VertexStream, u64) {
        let mut vsharp = [[0; 4]; 11];
        vsharp[0] = inline;
        vsharp[1] = [1, 2, 3, 4];
        vsharp[9] = [1, 2, 3, 4];
        (VertexStream { vsharp, pointer: 0x6000 }, 5)
    }

    /// Bits 0 and 1 are run 0, bit 2 is run 1, each from its own root call.
    fn issue_run(bit: u16) -> IssueRun {
        IssueRun { bit, receipt: Ok(7), call: Ok(root_call(u16::from(bit >= 2), INLINE)), index: Ok(REACHING), stream: Ok(table(INLINE)) }
    }

    fn walk_runs(rows: &[IssueRun]) -> (Vec<NativeMember>, Result<(), NotOwned>, Vec<StateRun<'static>>) {
        let bits = [0, 1, 2];
        let (result, members) = built(&bits.map(reading), &bits.map(call), &bits.map(|bit| location(bit, 0x8e)));
        assert_eq!(result, Ok(()));
        let mut out = Vec::new();
        let result = runs(&members, rows.iter().copied(), 3, Some, &mut out);
        (members, result, out)
    }

    #[test]
    fn root_calls_and_reaching_index_build_runs_with_member_bounds() {
        let (members, result, out) = walk_runs(&[0, 1, 2].map(issue_run));
        assert_eq!(result, Ok(()));
        assert_eq!(check_runs(&out, &members), Ok(2));
        assert_eq!(out.iter().map(|run| run.material).collect::<Vec<_>>(), [0, 1]);
        let run = &out[1];
        assert!(matches!(run.state_address, Field::Read { value: 0x1020, class: Class::Title, version: Version::Receipt(7) }));
        assert!(matches!(run.root, Field::Read { value: 0x3008, class: Class::Title, .. }));
        assert!(matches!(run.index_descriptor, Field::Read { value: INLINE, class: Class::Title, .. }));
        assert!(matches!(run.ordinary, Field::Read { value: true, class: Class::Title, .. }));
        let Field::Read { value, class: Class::CardData, version: Version::Reaching { mapping: 3, generation: 5 } } = run.stream
            else { panic!("kept table") };
        assert_eq!(value, table(INLINE).0);
        // No native snapshot of the root slots exists yet: they stay unreadable by name.
        assert!(run.slots.iter().all(|slot| matches!(slot,
            Field::Unreadable { field: "root.slots", trace } if *trace == SLOT_SNAPSHOT)));
    }

    #[test]
    fn a_member_past_its_runs_index_count_refuses_bounds() {
        let short = [0x2000, 0x4_0000, 17, 0];
        let mut rows = [0, 1, 2].map(issue_run);
        rows[2].call = Ok(root_call(1, short));
        rows[2].index = Ok(ReachingIndex { count: 17, ..REACHING });
        rows[2].stream = Ok(table(short));
        let (members, result, out) = walk_runs(&rows);
        assert_eq!(result, Ok(()));
        assert_eq!(check_runs(&out, &members), Err(NotOwned::reason("bounds")));
    }

    #[test]
    fn a_count_the_encoder_did_not_take_is_not_the_runs_index() {
        let mut rows = [0, 1, 2].map(issue_run);
        rows[2].index = Ok(ReachingIndex { count: 12, ..REACHING });
        let (members, _, out) = walk_runs(&rows);
        assert!(matches!(out[1].index_descriptor, Field::Unreadable { trace, .. } if trace == INDEX_DIFFERS));
        assert_eq!(check_runs(&out, &members), Err(NotOwned::at("index.descriptor", "index_reaching_differs", ROOT_CALL)));
    }

    #[test]
    fn members_of_one_run_must_reach_one_root_call() {
        let mut rows = [0, 1, 2].map(issue_run);
        rows[1].call = Ok(root_call(1, INLINE));
        let (members, _, out) = walk_runs(&rows);
        assert_eq!(check_runs(&out, &members), Err(NotOwned::at("state.address", "run_root_call_differs", ROOT_CALL)));
        let mut rows = [0, 1, 2].map(issue_run);
        rows[2].call = Ok(RootCall { sequence: 9, ..root_call(1, INLINE) });
        let (_, result, _) = walk_runs(&rows);
        assert_eq!(result, Err(NotOwned::at("run.root_call", "root_call_order", ROOT_CALL)));
    }

    #[test]
    fn stream_refusals_and_a_foreign_slot0_keep_their_names() {
        let mut rows = [0, 1, 2].map(issue_run);
        rows[0].stream = kept_stream(Err(TableRefusal::AwaitingProof));
        let (members, _, out) = walk_runs(&rows);
        assert_eq!(check_runs(&out, &members),
            Err(NotOwned::at("stream.selection", TableRefusal::AwaitingProof.name(), STREAM_CHECK)));
        let mut rows = [0, 1, 2].map(issue_run);
        rows[0].stream = Ok(table([0x4000, 0x4_0000, 18, 0]));
        let (members, _, out) = walk_runs(&rows);
        assert_eq!(check_runs(&out, &members), Err(NotOwned::at("stream.selection", "stream_inline_index", STREAM_CHECK)));
        let mut rows = [0, 1, 2].map(issue_run);
        rows[0].call = Ok(RootCall { slot0: None, ..root_call(0, INLINE) });
        rows[1].call = rows[0].call;
        let (members, _, out) = walk_runs(&rows);
        assert_eq!(check_runs(&out, &members), Err(NotOwned::at("stream.ordinary", "stream_slot0_unread", STREAM_CHECK)));
    }

    #[test]
    fn unjoined_or_unread_run_rows_refuse_by_name() {
        let rows = [0, 1, 2].map(issue_run);
        let (_, result, _) = walk_runs(&rows[..2]);
        assert_eq!(result, Err(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE)));
        let (_, result, _) = walk_runs(&[0, 1, 2, 3].map(issue_run));
        assert_eq!(result, Err(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE)));
        let lost = TraceId { reason: "generation_changed", next_rva: 0x910f7e };
        let mut rows = [0, 1, 2].map(issue_run);
        rows[0] = IssueRun::unread(0, lost);
        rows[1] = IssueRun::unread(1, lost);
        let (members, _, out) = walk_runs(&rows);
        assert_eq!(check_runs(&out, &members), Err(NotOwned::at("state.address", "generation_changed", 0x910f7e)));
        let bits = [0, 1, 2];
        let (_, members) = built(&bits.map(reading), &bits.map(call), &bits.map(|bit| location(bit, 0x8e)));
        let mut out = Vec::new();
        assert_eq!(runs(&members, rows.iter().copied(), 3, |run| (run == 0).then_some(0), &mut out),
            Err(NotOwned::at("run.material", "material_run_unread", ROOT_CALL)));
    }

    use crate::gpu::native_pass::readers::SlotRef;

    const UNWITNESSED: TraceId = TraceId { reason: "root_slot_extent_unwitnessed", next_rva: SLOT_CALL };
    const NOT_IN_MASK: TraceId = TraceId { reason: "root_slot_not_in_mask", next_rva: SLOT_CALL };
    const SUPERSEDED: TraceId = TraceId { reason: "root_slot_record_superseded", next_rva: SLOT_CALL };

    fn game_byte(address: u64, n: usize) -> u8 { (address as u8).wrapping_add(n as u8) }

    /// The title's memory as it is now: each byte a function of its address.
    fn live(address: u64, out: &mut [u8]) -> Option<()> {
        out.iter_mut().enumerate().for_each(|(n, byte)| *byte = game_byte(address, n));
        Some(())
    }

    fn slot_address(ticket: u64, slot: u64) -> u64 { 0x9000 + ticket * 0x100 + slot * 0x10 }

    /// What the root call of `ticket` kept: constants and resources readable, the material slot not
    /// in the mask and the mesh and instances slots without a witnessed extent.
    fn root_record(ticket: u64) -> RootRecord {
        let slot = |n| Ok(SlotRef { address: slot_address(ticket, n), len: 8 });
        RootRecord { material: 0x500 + ticket, mask: 0x14b, slots: [slot(0), Err(NOT_IN_MASK), Err(UNWITNESSED), slot(3), Err(UNWITNESSED)] }
    }

    fn taking() -> impl FnMut(u64, &mut Vec<u8>) -> Result<(RootRecord, [usize; ROOT_SLOTS.len()]), TraceId> {
        |ticket, arena| {
            let record = root_record(ticket);
            let mut starts = [0; ROOT_SLOTS.len()];
            for (i, slot) in record.slots.iter().enumerate() {
                starts[i] = arena.len();
                if let Ok(at) = slot {
                    arena.extend((0..at.len as usize).map(|n| game_byte(at.address, n)));
                }
            }
            Ok((record, starts))
        }
    }

    fn record_row(bit: u16, ticket: u64) -> IssueRecord { IssueRecord { bit, receipt: Ok(7), ticket: Ok(ticket) } }

    /// Bits 0 and 1 reach the root call of ticket 5 (run 0), bit 2 that of ticket 6 (run 1).
    fn record_rows() -> [IssueRecord; 3] { [record_row(0, 5), record_row(1, 5), record_row(2, 6)] }

    fn kept_records(rows: [IssueRecord; 3], reread: &dyn Fn(u64, &mut [u8]) -> Option<()>)
        -> (Vec<NativeMember>, Vec<StateRun<'static>>, Vec<u8>, Vec<RunRecord>, Result<(), NotOwned>)
    {
        let (members, result, out) = walk_runs(&[0, 1, 2].map(issue_run));
        assert_eq!(result, Ok(()));
        let (mut arena, mut kept) = (Vec::new(), Vec::new());
        let joined = run_records(&members, rows.into_iter(), taking(), reread, &mut arena, &mut kept);
        (members, out, arena, kept, joined)
    }

    #[test]
    fn root_call_records_bind_slot_bytes_and_material_to_their_runs() {
        let (_, mut out, arena, kept, joined) = kept_records(record_rows(), &live);
        assert_eq!(joined, Ok(()));
        assert_eq!(kept.len(), 2);
        let (run0, material0) = bound_run(out.remove(0), &kept[0], &arena, 3);
        let (run1, material1) = bound_run(out.remove(0), &kept[1], &arena, 3);
        let constants = super::super::derive::card(run1.slots[0], "slot.constants").unwrap();
        assert_eq!(constants.address, slot_address(6, 0));
        assert_eq!(constants.bytes, (0..8).map(|n| game_byte(slot_address(6, 0), n)).collect::<Vec<_>>());
        let resources = super::super::derive::card(run0.slots[3], "slot.resources").unwrap();
        assert_eq!((resources.address, resources.bytes[1]), (slot_address(5, 3), game_byte(slot_address(5, 3), 1)));
        assert!(matches!(run0.slots[0], Field::Read { class: Class::CardData, version: Version::Reaching { mapping: 3, generation: 5 }, .. }));
        assert!(matches!(material1.identity, Field::Read { value: 0x506, class: Class::Title, version: Version::Receipt(7) }));
        assert!(matches!(material0.mask, Field::Read { value: 0x14b, class: Class::Title, .. }));
        // A slot the record could not keep stays unreadable by its own name and cannot be taken as data.
        assert_eq!(super::super::derive::card(run1.slots[1], "slot.material").err(), Some(NotOwned::at("slot.material", "root_slot_not_in_mask", SLOT_CALL)));
        assert_eq!(super::super::derive::card(run1.slots[2], "slot.mesh").err(), Some(NotOwned::at("slot.mesh", "root_slot_extent_unwitnessed", SLOT_CALL)));
        assert_eq!(check_materials(&[run0, run1], &kept), Ok(2));
    }

    #[test]
    fn slot_bytes_rewritten_after_the_call_or_unreadable_now_refuse() {
        let changed = |address: u64, out: &mut [u8]| {
            live(address, out)?;
            if address == slot_address(5, 0) { out[3] ^= 1; }
            Some(())
        };
        let (_, _, arena, kept, joined) = kept_records(record_rows(), &changed);
        assert_eq!(joined, Ok(()));
        assert_eq!(kept[0].slots[0], Err(SLOT_CHANGED));
        assert!(kept[0].slots[3].is_ok() && kept[1].slots[0].is_ok());
        // The arena holds what each call's ticket gave, whether or not the slot later held.
        assert_eq!(arena.len(), 8 * 4);
        let gone = |address: u64, out: &mut [u8]| if address == slot_address(6, 3) { None } else { live(address, out) };
        let (_, _, _, kept, _) = kept_records(record_rows(), &gone);
        assert_eq!(kept[1].slots[3], Err(SLOT_REREAD));
        assert!(kept[1].slots[0].is_ok());
    }

    #[test]
    fn members_of_one_run_at_different_root_calls_keep_no_record() {
        let mut rows = record_rows();
        rows[1] = record_row(1, 6);
        let (_, out, arena, kept, joined) = kept_records(rows, &live);
        assert_eq!(joined, Ok(()));
        assert_eq!(kept[0], RunRecord::unread(ROOT_DIFFERS));
        assert!(kept[1].slots[0].is_ok());
        assert_eq!(arena.len(), 8 * 2);
        let (run0, material0) = bound_run(out.into_iter().next().unwrap(), &kept[0], &arena, 3);
        assert_eq!(super::super::derive::card(run0.slots[0], "slot.constants").err(), Some(NotOwned::at("slot.constants", "run_root_call_differs", ROOT_CALL)));
        assert_eq!(material0.identity, Field::Unreadable { field: "material.identity", trace: ROOT_DIFFERS });
        assert_eq!(check_materials(&[run0], &kept[..1]), Err(NotOwned::at("material.identity", "run_root_call_differs", ROOT_CALL)));
    }

    #[test]
    fn an_unarmed_or_superseded_call_record_is_unread_by_name_and_keeps_no_bytes() {
        let unarmed = TraceId { reason: "root_slots_unarmed", next_rva: SLOT_CALL };
        let mut rows = record_rows();
        rows[0].ticket = Err(unarmed);
        rows[1].ticket = Err(unarmed);
        let (_, _, arena, kept, joined) = kept_records(rows, &live);
        assert_eq!((joined, kept[0]), (Ok(()), RunRecord::unread(unarmed)));
        assert_eq!(arena.len(), 8 * 2);
        let (members, _, _) = walk_runs(&[0, 1, 2].map(issue_run));
        let (mut arena, mut kept) = (Vec::new(), Vec::new());
        let lost = |_: u64, _: &mut Vec<u8>| Err(SUPERSEDED);
        assert_eq!(run_records(&members, record_rows().into_iter(), lost, &live, &mut arena, &mut kept), Ok(()));
        assert!(arena.is_empty());
        assert!(kept.iter().all(|record| *record == RunRecord::unread(SUPERSEDED)));
    }

    #[test]
    fn one_material_index_needs_one_material_and_unjoined_record_rows_refuse() {
        let bits = [0, 1, 2];
        let (_, members) = built(&bits.map(reading), &bits.map(call), &bits.map(|bit| location(bit, 0x8e)));
        let mut out = Vec::new();
        assert_eq!(runs(&members, [0, 1, 2].map(issue_run).into_iter(), 3, |_| Some(0), &mut out), Ok(()));
        let (_, _, _, mut kept, _) = kept_records(record_rows(), &live);
        assert!(matches!(check_materials(&out, &kept), Err(NotOwned { field: "material.identity", trace: "material_identity_differs", .. })));
        kept[1] = kept[0];
        assert_eq!(check_materials(&out, &kept), Ok(2));
        kept[1].material = Ok((0, 0x14b));
        assert_eq!(check_materials(&out, &kept), Err(NotOwned::reason("material.identity")));
        assert_eq!(check_materials(&out, &kept[..1]), Err(NotOwned::reason("material_run_records_differ")));
        let (mut arena, mut kept) = (Vec::new(), Vec::new());
        assert_eq!(run_records(&members, record_rows()[..2].iter().copied(), taking(), &live, &mut arena, &mut kept),
            Err(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE)));
        let extra = [record_row(0, 5), record_row(1, 5), record_row(2, 6), record_row(3, 6)];
        assert_eq!(run_records(&members, extra.into_iter(), taking(), &live, &mut arena, &mut kept),
            Err(NotOwned::at("member.issue_join", "issue_rows_differ", ISSUE)));
    }

    #[test]
    fn a_checked_walk_hands_its_runs_with_slots_and_material_to_the_sink() {
        let bits = [0u16, 1, 2];
        let mut seen = None;
        let result = observe(
            WALK, bits.map(reading).into_iter(), false, false, &bits.map(call), &bits.map(|bit| location(bit, 0x8e)), run_of,
            bits.map(issue_run).into_iter(), 3, Some, record_rows().into_iter(), taking(), &live,
            |prepared| {
                let kept = |run: &StateRun<'_>| run.slots.iter().filter(|slot| matches!(slot, Field::Read { .. })).count();
                seen = Some((prepared.members.len(), prepared.runs.iter().map(kept).collect::<Vec<_>>(), prepared.materials.len()));
            },
        );
        assert_eq!(result, Ok(3));
        assert_eq!(seen, Some((3, vec![2, 2], 2)));
        let (counts, (material, slots), rows) = take_all();
        assert_eq!((counts[0], counts[4], counts[6]), (1, 1, 2));
        assert_eq!((material, slots), ([1, 0, 2], [2, 0, 0, 2, 0]));
        assert!(rows.iter().any(|(reason, count)| *reason == NotOwned::at("slot.mesh", "root_slot_extent_unwitnessed", SLOT_CALL) && *count == 2));
    }

    use crate::gpu::native_pass::readers::ProgramOrigin;

    /// Reader projections the same for every member, but for one member's field when `differ` is set.
    struct Held {
        fields: Vec<(&'static str, GameField<Value>)>,
        differ: Option<(u16, &'static str, GameField<Value>)>,
    }

    impl Readers for Held {
        fn field(&self, name: &'static str) -> Option<usize> { self.fields.iter().position(|(held, _)| *held == name) }

        fn value(&self, bit: u16, field: usize) -> GameField<Value> {
            let (name, value) = self.fields[field];
            match self.differ {
                Some((at, differ, other)) if at == bit && differ == name => other,
                _ => value,
            }
        }
    }

    const ORIGIN: ProgramOrigin = ProgramOrigin { header: 0x70, from: 1, through: 2 };
    const RECEIPT: u64 = 9;

    fn pair(stage: ShaderStage, input: HeaderInput) -> GameField<Value> {
        GameField::Read(Value::HeaderPair { stage, origin: ORIGIN, input })
    }

    fn held() -> Held {
        Held {
            fields: vec![
                ("raster.polygon_mode", GameField::Read(Value::U32(0x40))),
                ("raster.depth_bounds_test", GameField::Read(Value::U32(0))),
                ("stage.pixel", GameField::Read(Value::ShaderStage { stage: ShaderStage::Pixel, header: 0x70, entry: 0x71 })),
                ("spec.vertex.wave_size", pair(ShaderStage::Vertex, HeaderInput::WaveSize(32))),
                ("spec.pixel.wave_size", pair(ShaderStage::Pixel, HeaderInput::WaveSize(64))),
                ("spec.pixel.color_export_formats", pair(ShaderStage::Pixel, HeaderInput::ColorExportFormats([4, 0, 0, 0, 0, 0, 0, 0]))),
                // A vertex pair under a pixel input is not that input.
                ("spec.pixel.input_address", pair(ShaderStage::Vertex, HeaderInput::InputAddress(3))),
                ("pipeline.topology", GameField::Read(Value::U32(4))),
                ("pass.attachments.area", GameField::Unreadable(TraceId { reason: "required_site_disabled", next_rva: 0x10 })),
            ],
            differ: None,
        }
    }

    fn close(receipt: Result<u64, TraceId>) -> WalkClose { WalkClose::shadow(WALK, 1, 0, receipt, Ok(0)) }

    /// Runs 0 (bits 0 and 1) and 1 (bit 2) at material indices 0 and 1, materials 0x505 and 0x506.
    fn with_prepared<R>(checked: bool, f: impl FnOnce(&Prepared<'_>) -> R) -> R {
        let (members, out, arena, kept, joined) = kept_records(record_rows(), &live);
        assert_eq!(joined, Ok(()));
        let (runs, materials): (Vec<_>, Vec<_>) =
            out.into_iter().zip(&kept).map(|(run, record)| bound_run(run, record, &arena, 3)).unzip();
        f(&Prepared { members: &members, runs: &runs, materials: &materials, checked })
    }

    #[test]
    fn a_checked_walk_types_its_title_words_and_stage_inputs_with_their_proofs() {
        with_prepared(true, |prepared| {
            let mut materials = Vec::new();
            with_walk(prepared, close(Ok(RECEIPT)), &held(), &mut materials, |walk| {
                assert!(walk.family.fits());
                assert!(matches!(walk.identity, Field::Read { value, class: Class::Title, version: Version::Receipt(RECEIPT) } if value == WALK));
                assert!(matches!(walk.technique, Field::Read { value: 0, class: Class::Title, version: Version::Receipt(RECEIPT) }));
                assert_eq!(walk.defaults.len(), 2);
                assert!(matches!(walk.defaults[0], DefaultWord {
                    field: "raster.polygon_mode", value: Field::Read { value: 0x40, class: Class::Title, version: Version::Receipt(RECEIPT) },
                }));
                assert!(matches!(walk.defaults[1].value, Field::Read { value: 0, .. }));
                assert_eq!(walk.materials.len(), 2);
                let m = &walk.materials[1];
                assert!(matches!(m.material, Field::Read { value: 0x506, class: Class::Title, .. }));
                assert!(matches!(m.vs_wave_size, Field::Read { value: 32, class: Class::HeaderPair, version: Version::HeaderPair(origin) } if origin == ORIGIN));
                assert!(matches!(m.ps_wave_size, Field::Read { value: 64, class: Class::HeaderPair, .. }));
                assert!(matches!(m.ps_color_exports, Field::Read { value: [4, 0, 0, 0, 0, 0, 0, 0], class: Class::HeaderPair, .. }));
                // The runs with their slot bytes and the members are the prepared ones.
                assert!(std::ptr::eq(walk.runs, prepared.runs) && std::ptr::eq(walk.members, prepared.members));
            });
        });
    }

    #[test]
    fn derive_takes_the_typed_constructor_words_and_names_the_first_missing_input() {
        use crate::gpu::native_pass::setters::Summary;
        with_prepared(true, |prepared| {
            let mut materials = Vec::new();
            let mut first_refusal = |readers: &Held| with_walk(prepared, close(Ok(RECEIPT)), readers, &mut materials, |walk| {
                let census = NativeWalk {
                    family: walk.family, identity: walk.identity, technique: walk.technique, state: walk.state,
                    defaults: walk.defaults, setter_census: Summary::fixture(None), materials: walk.materials,
                    runs: walk.runs, members: walk.members,
                };
                let (mut runs, mut members) = ([DerivedRun::default(); 2], [DerivedMember::default(); 3]);
                super::super::derive::derive(&census, &DEFAULTS, &mut runs, &mut members).err()
            });
            // The depth bounds and polygon words are the title's; depth clip has no reader.
            assert_eq!(first_refusal(&held()), Some(NotOwned::at("raster.depth_clip", "constructor_word_unavailable", 0)));
            let mut lost = held();
            lost.fields[1].1 = GameField::Unreadable(TraceId { reason: "constructor_word_unavailable", next_rva: 0x902450 });
            assert_eq!(first_refusal(&lost), Some(NotOwned::at("raster.depth_bounds_test", "constructor_word_unavailable", 0x902450)));
        });
        // Inside the window the console reset census is not complete, so the walk refuses there.
        with_prepared(true, |prepared| {
            assert_eq!(typed_walk(prepared, close(Ok(RECEIPT)), &held()),
                Err(NotOwned::at("pipeline.primitive_restart", "console_reset_census_off", 0)));
        });
    }

    fn clip_close(words: &[Result<u32, TraceId>], image: Option<bool>, window: Result<(), TraceId>) -> WalkClose {
        close(Ok(RECEIPT)).with_clip(ClipEvidence::from_issues(words, image, window))
    }

    #[test]
    fn issue_clip_words_type_depth_clip_only_when_proved_and_exact() {
        use crate::gpu::native_pass::setters::Summary;
        // PA_CL_CLIP_CNTL as the title writes it: both planes clip, neither, near disabled only.
        const BOTH: u32 = 0x0008_0000;
        const NEITHER: u32 = 0x0c08_0000;
        const NEAR_OFF: u32 = 0x0408_0000;
        with_prepared(true, |prepared| {
            let mut materials = Vec::new();
            let mut depth_clip = |close: WalkClose| with_walk(prepared, close, &held(), &mut materials, |walk| {
                assert_eq!((walk.defaults.len(), walk.defaults[2].field), (3, "raster.depth_clip"));
                let census = NativeWalk {
                    family: walk.family, identity: walk.identity, technique: walk.technique, state: walk.state,
                    defaults: walk.defaults, setter_census: Summary::fixture(None), materials: walk.materials,
                    runs: walk.runs, members: walk.members,
                };
                let (mut runs, mut members) = ([DerivedRun::default(); 2], [DerivedMember::default(); 3]);
                let refusal = super::super::derive::derive(&census, &DEFAULTS, &mut runs, &mut members).err();
                let value = if let Field::Read { value, class: Class::Title, version: Version::Receipt(RECEIPT) } = walk.defaults[2].value {
                    Ok(value)
                } else if let Field::Unreadable { field: "raster.depth_clip", trace } = walk.defaults[2].value {
                    Err(trace)
                } else {
                    panic!("depth clip row without the walk's receipt");
                };
                (value, refusal)
            });
            let proved = |words: &[Result<u32, TraceId>]| clip_close(words, Some(true), Ok(()));
            // Every issue read the same exact word: derive takes the row and refuses later, if at all.
            for (word, clips) in [(BOTH, 1), (NEITHER, 0)] {
                let (value, refusal) = depth_clip(proved(&[Ok(word); 3]));
                assert_eq!(value, Ok(clips));
                assert!(refusal.as_ref().is_none_or(|refusal| refusal.field != "raster.depth_clip"), "{refusal:?}");
            }
            // The title's closed window disables the near plane only: unconverted by name, never a bool.
            assert_eq!(depth_clip(proved(&[Ok(NEAR_OFF); 3])),
                (Err(CLIP_NEAR_ONLY), Some(NotOwned::at("raster.depth_clip", "depth_clip_near_disabled_only", 0x903857))));
            assert_eq!(depth_clip(proved(&[Ok(0x0808_0000)])).0, Err(CLIP_FAR_ONLY));
            assert_eq!(depth_clip(proved(&[Ok(BOTH | 1 << 22)])).0, Err(CLIP_DISCARD));
            assert_eq!(depth_clip(proved(&[Ok(BOTH), Ok(NEITHER), Ok(BOTH)])).0, Err(VALUE_DIFFERS));
            assert_eq!(depth_clip(proved(&[Ok(BOTH), Err(CLIP_WORD_UNREAD), Ok(BOTH)])).0, Err(CLIP_WORD_UNREAD));
            assert_eq!(depth_clip(proved(&[])).0, Err(CLIP_NO_ISSUE));
            // The word alone is the encoder's copy: no image check or no window proof leaves it unread.
            assert_eq!(depth_clip(clip_close(&[Ok(BOTH); 3], None, Ok(()))).0, Err(CLIP_IMAGE_UNCHECKED));
            assert_eq!(depth_clip(clip_close(&[Ok(BOTH); 3], Some(false), Ok(()))).0, Err(CLIP_IMAGE_MISMATCH));
            assert_eq!(depth_clip(clip_close(&[Ok(BOTH); 3], Some(true), Err(CLIP_WINDOW_UNROUTED))).0,
                Err(CLIP_WINDOW_UNROUTED));
            // A walk whose receipt was lost keeps the receipt's trace, not the word.
            let lost = TraceId { reason: "generation_changed", next_rva: 0x910f7e };
            let clip = ClipEvidence::from_issues(&[Ok(BOTH)], Some(true), Ok(()));
            with_walk(prepared, close(Err(lost)).with_clip(clip), &held(), &mut materials, |walk| {
                assert!(matches!(walk.defaults[2].value, Field::Unreadable { field: "raster.depth_clip", trace } if trace == lost));
            });
        });
        // The production close has no window proof: the walk still refuses first at the census.
        with_prepared(true, |prepared| {
            let close = clip_close(&[Ok(BOTH); 3], Some(true), Err(CLIP_WINDOW_UNROUTED));
            assert_eq!(typed_walk(prepared, close, &held()),
                Err(NotOwned::at("pipeline.primitive_restart", "console_reset_census_off", 0)));
        });
    }

    #[test]
    fn the_walks_proved_clip_word_types_its_discard_row_and_nothing_else() {
        use crate::gpu::native_pass::setters::Field as Reset;
        // The title's closed-window PA_CL_CLIP_CNTL, DX_RASTERIZATION_KILL clear.
        const CLOSED: u32 = 0x0408_0000;
        with_prepared(true, |prepared| {
            let mut materials = Vec::new();
            let mut discard = |close: WalkClose| with_walk(prepared, close, &held(), &mut materials, |walk| {
                // No other reset row gains an answer from the walk, and the census stays off.
                for field in [Reset::Restart, Reset::SampleMask, Reset::AlphaToCoverage, Reset::DepthClamp, Reset::LogicOp] {
                    assert_eq!(walk.setter_census.allow(field), Err("console_reset_census_off"), "{field:?}");
                }
                walk.setter_census.allow(Reset::Discard)
            });
            let proved = |words: &[Result<u32, TraceId>]| clip_close(words, Some(true), Ok(()));
            // Positive: every issue call read the title's word under the image and window proof.
            assert_eq!(discard(proved(&[Ok(CLOSED); 3])), Ok(()));
            // Negative: a set kill bit refuses; differing words, no image check, the production
            // unrouted window and a close without words prove nothing, so the census answers.
            assert_eq!(discard(proved(&[Ok(CLOSED | 1 << 22); 2])), Err("console_reset_title_differs"));
            assert_eq!(discard(proved(&[Ok(CLOSED), Ok(0x0008_0000)])), Err("console_reset_census_off"));
            assert_eq!(discard(clip_close(&[Ok(CLOSED); 3], None, Ok(()))), Err("console_reset_census_off"));
            assert_eq!(discard(clip_close(&[Ok(CLOSED); 3], Some(true), Err(CLIP_WINDOW_UNROUTED))),
                Err("console_reset_census_off"));
            assert_eq!(discard(close(Ok(RECEIPT))), Err("console_reset_census_off"));
            // A lost receipt proves nothing even beside a proved word.
            let lost = TraceId { reason: "generation_changed", next_rva: 0x910f7e };
            let clip = ClipEvidence::from_issues(&[Ok(CLOSED)], Some(true), Ok(()));
            assert_eq!(discard(close(Err(lost)).with_clip(clip)), Err("console_reset_census_off"));
        });
        // Primitive restart has no walk source, so even a proved word leaves the walk refused there.
        with_prepared(true, |prepared| {
            let close = clip_close(&[Ok(CLOSED); 3], Some(true), Ok(()));
            assert_eq!(typed_walk(prepared, close, &held()),
                Err(NotOwned::at("pipeline.primitive_restart", "console_reset_census_off", 0)));
        });
    }

    #[test]
    fn the_walks_own_restart_state_answers_the_restart_row_and_nothing_proves_it_by_default() {
        use crate::gpu::native_pass::setters::Field as Reset;
        // PA_CL_CLIP_CNTL with both planes clipping and DX_RASTERIZATION_KILL clear.
        const BOTH: u32 = 0x0008_0000;
        let refusal = |close: WalkClose| with_prepared(true, |prepared| typed_walk(prepared, close, &held()));
        let restart = |evidence: RestartEvidence| close(Ok(RECEIPT)).with_restart(evidence);
        let at = |field: &'static str, reason: &'static str| Err(NotOwned::at(field, reason, 0));
        // A proven disabled word passes restart and still cannot supply discard.
        for evidence in [
            RestartEvidence::from_issues(&[Ok(0); 3], Some(true), Ok(())),
            RestartEvidence::from_issues(&[Ok(2)], Some(true), Ok(())),
        ] {
            assert_eq!(refusal(restart(evidence)), at("pipeline.rasterizer_discard", "console_reset_census_off"), "{evidence:?}");
            // With the walk's proved clip word as well, both rows hold and depth clamp is next.
            let both = restart(evidence).with_clip(ClipEvidence::from_issues(&[Ok(BOTH); 3], Some(true), Ok(())));
            assert_eq!(refusal(both), at("raster.depth_clamp", "console_reset_census_off"));
        }
        // Only the restart row gains the walk's answer.
        with_prepared(true, |prepared| {
            let evidence = RestartEvidence::from_issues(&[Ok(0)], Some(true), Ok(()));
            with_walk(prepared, restart(evidence), &held(), &mut Vec::new(), |walk| {
                assert_eq!(walk.setter_census.allow(Reset::Restart), Ok(()));
                for field in [Reset::Discard, Reset::SampleMask, Reset::AlphaToCoverage, Reset::DepthClamp, Reset::LogicOp] {
                    assert_eq!(walk.setter_census.allow(field), Err("console_reset_census_off"), "{field:?}");
                }
            });
        });
        // Negative: every unproved or contrary restart state refuses at the restart row by its own
        // name, never by the census and never as restart off.
        let row = |reason| at("pipeline.primitive_restart", reason);
        let proved = |words: &[Result<u32, TraceId>]| RestartEvidence::from_issues(words, Some(true), Ok(()));
        assert_eq!(refusal(restart(proved(&[Ok(1); 2]))), row("console_reset_title_differs"));
        assert_eq!(refusal(restart(proved(&[Ok(3)]))), row("console_reset_title_differs"));
        assert_eq!(refusal(restart(proved(&[Ok(4)]))), row("primitive_restart_word_unconverted"));
        assert_eq!(refusal(restart(proved(&[Ok(0), Ok(1)]))), row("reader_value_differs_in_walk"));
        assert_eq!(refusal(restart(proved(&[Ok(0), Err(RESTART_WORD_UNREAD)]))), row("primitive_restart_word_unread"));
        assert_eq!(refusal(restart(proved(&[]))), row("primitive_restart_no_issue_word"));
        assert_eq!(refusal(restart(RestartEvidence::from_issues(&[Ok(0)], None, Ok(())))), row("primitive_restart_image_unchecked"));
        assert_eq!(refusal(restart(RestartEvidence::from_issues(&[Ok(0)], Some(false), Ok(())))), row("primitive_restart_image_mismatch"));
        assert_eq!(refusal(restart(RestartEvidence::from_issues(&[Ok(0)], Some(true), Err(RESTART_WINDOW_UNROUTED)))),
            row("primitive_restart_window_unrouted"));
        // Full coverage without a write does not prove a starting value.
        assert_eq!(refusal(restart(RestartEvidence::unwritten(Some(true), Ok(())))), row("primitive_restart_no_issue_word"));
        assert_eq!(refusal(restart(RestartEvidence::unwritten(Some(true), Err(RESTART_WINDOW_UNROUTED)))),
            row("primitive_restart_window_unrouted"));
        assert_eq!(refusal(restart(RestartEvidence::unwritten(None, Ok(())))), row("primitive_restart_image_unchecked"));
        assert_eq!(refusal(restart(RestartEvidence::unwritten(Some(false), Ok(())))), row("primitive_restart_image_mismatch"));
        // A lost receipt keeps its own trace even beside a proved word.
        let lost = TraceId { reason: "generation_changed", next_rva: 0x910f7e };
        assert_eq!(refusal(close(Err(lost)).with_restart(proved(&[Ok(0)]))), row("generation_changed"));
        // Control: a close without restart evidence, the production close, refuses at the census as before.
        assert_eq!(refusal(close(Ok(RECEIPT))), row("console_reset_census_off"));
    }

    #[test]
    fn each_typed_default_row_has_its_own_read_count() {
        for (i, name) in TYPED_READ.iter().enumerate() {
            assert_eq!(TYPED_READ.iter().position(|other| other == name), Some(i), "{name} counted twice");
        }
        for field in DEFAULT_WORDS.into_iter().chain([CLIP_WORD]) {
            assert!(TYPED_READ.contains(&field), "{field} has no count");
        }
        assert_eq!(CLIP_COUNTS.len(), 2 + CLIP_REASONS.len() + 1);
    }

    #[test]
    fn unconverted_absent_differing_or_unproved_reader_values_stay_unread_by_name() {
        with_prepared(true, |prepared| {
            let mut materials = Vec::new();
            // The original reader value 4 is a Vulkan triangle strip.
            // Its inverse in the title topology table is selector 6.
            with_walk(prepared, close(Ok(RECEIPT)), &held(), &mut materials, |walk| {
                assert!(matches!(walk.state.topology, Field::Read { value: 6, class: Class::Title, version: Version::Receipt(_) }),
                    "triangle strip mapping: {:?}", walk.state.topology);
            });
            let mut unsupported = held();
            let raw = ash::vk::PrimitiveTopology::PATCH_LIST.as_raw() as u32;
            unsupported.fields.iter_mut().find(|(name, _)| *name == "pipeline.topology").unwrap().1 = GameField::Read(Value::U32(raw));
            with_walk(prepared, close(Ok(RECEIPT)), &unsupported, &mut materials, |walk| {
                // An unsupported topology must still be refused by name.
                assert!(matches!(walk.state.topology, Field::Unreadable { field: "pipeline.topology", trace } if trace == VALUE_UNCONVERTED));
                assert!(matches!(walk.state.area, Field::Unreadable { field: "pass.attachments.area", trace } if trace.reason == "required_site_disabled"));
                assert!(matches!(walk.state.viewport, Field::Unreadable { trace, .. } if trace == FIELD_ABSENT));
                let m = &walk.materials[0];
                assert!(matches!(m.ps_input_address, Field::Unreadable { trace, .. } if trace == VALUE_UNCONVERTED));
                assert!(matches!(m.pixel, Field::Unreadable { field: "stage.pixel", trace } if trace == VALUE_UNCONVERTED));
                assert!(matches!(m.vertex, Field::Unreadable { trace, .. } if trace == FIELD_ABSENT));
            });
            let mut differs = held();
            differs.differ = Some((1, "raster.polygon_mode", GameField::Read(Value::U32(0x20))));
            with_walk(prepared, close(Ok(RECEIPT)), &differs, &mut materials, |walk| {
                assert!(matches!(walk.defaults[0].value, Field::Unreadable { trace, .. } if trace == VALUE_DIFFERS));
                assert!(matches!(walk.defaults[1].value, Field::Read { .. }));
            });
            // Bit 2 is run 1's only member: its own wave size is its material's, run 0's keeps 64.
            differs.differ = Some((2, "spec.pixel.wave_size", pair(ShaderStage::Pixel, HeaderInput::WaveSize(32))));
            with_walk(prepared, close(Ok(RECEIPT)), &differs, &mut materials, |walk| {
                assert!(matches!(walk.materials[0].ps_wave_size, Field::Read { value: 64, .. }));
                assert!(matches!(walk.materials[1].ps_wave_size, Field::Read { value: 32, .. }));
            });
            let lost = TraceId { reason: "generation_changed", next_rva: 0x910f7e };
            with_walk(prepared, close(Err(lost)), &held(), &mut materials, |walk| {
                assert!(matches!(walk.identity, Field::Unreadable { field: "walk.identity", trace } if trace == lost));
                assert!(matches!(walk.technique, Field::Unreadable { trace, .. } if trace == lost));
                assert!(walk.defaults.iter().all(|word| matches!(word.value, Field::Unreadable { trace, .. } if trace == lost)));
            });
        });
    }

    #[test]
    fn the_queue_observer_sees_only_checked_walks_and_cannot_override_derivation() {
        for checked in [false, true] {
            with_prepared(checked, |prepared| {
                let mut visits = 0;
                let actual = typed_walk_with(prepared, close(Ok(RECEIPT)), &held(), |walk| {
                    visits += 1;
                    assert_eq!(walk.members.len(), prepared.members.len());
                    assert_eq!(walk.runs.len(), prepared.runs.len());
                });
                assert_eq!(visits, usize::from(checked));
                assert_eq!(actual, typed_walk(prepared, close(Ok(RECEIPT)), &held()));
                assert!(actual.is_err());
            });
        }
    }

    #[test]
    fn an_unchecked_walk_types_nothing_and_one_index_of_two_materials_stays_unread() {
        with_prepared(false, |prepared| {
            assert_eq!(typed_walk(prepared, close(Ok(RECEIPT)), &held()), Err(NotOwned::reason("walk_unchecked")));
        });
        let (members, mut out, arena, kept, _) = kept_records(record_rows(), &live);
        out[1].material = 0;
        let (runs, materials): (Vec<_>, Vec<_>) =
            out.into_iter().zip(&kept).map(|(run, record)| bound_run(run, record, &arena, 3)).unzip();
        let prepared = Prepared { members: &members, runs: &runs, materials: &materials, checked: true };
        let mut typed = Vec::new();
        material_runs(&prepared, Ok(RECEIPT), &held(), &mut typed);
        assert_eq!(typed.len(), 1);
        assert!(matches!(typed[0].material, Field::Unreadable { field: "material.identity", trace } if trace == MATERIAL_DIFFERS));
    }
}
