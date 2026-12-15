//! B owns receipt creation. Implement resource::WriteClaims here for
//! SpineRecorder. Mint a Claim only for a tracked declaration. Compare the
//! command buffer, recording, batch, view, backing and actual operation
//! before converting an active reservation into a RecordedWrite. Invalidate
//! old tickets on cancellation or split. Other packages can inspect a record
//! but cannot construct, edit or clone one to publish an unissued command.

use super::super::resource::{Backing, Store, WriteDeclaration};

/// Opaque reservation key. B assigns unique keys across queues and batches.
/// Holding a key conveys no read authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Claim(pub(super) u64);

/// One actual piece of an issued operation. Preserve both stamps for
/// Arena::ordered_cell_clip. A partial result cannot stand for the whole
/// declaration. A drains each transaction exactly once on publication.
#[derive(Debug)]
pub(crate) struct RecordedWrite {
    lookup: Option<Arc<DynamicOutputs>>,
    pub(super) claim: Claim,
    pub(super) declaration: WriteDeclaration,
    pub(super) backing: Backing,
    pub(super) store: Store,
    pub(super) home_stamp: u64,
    pub(super) layer_stamp: Option<u64>,
    pieces: usize,
    host_destination: Option<GuestRange>,
    side_successor: Option<u64>,
    pub(super) cell_ticket: Option<super::ClipTicket>,
    pub(super) replacement: Option<super::super::wordbook::FreshWrite>,
}

impl RecordedWrite {
    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn fixture(declaration: WriteDeclaration, backing: Backing, store: Store) -> Self {
        Self { lookup: None, claim: Claim(declaration.op.at.seq), declaration, backing, store,
            home_stamp: 0, layer_stamp: None, pieces: 1, host_destination: None,
            side_successor: None, cell_ticket: None, replacement: None }
    }

    /// Dynamic tickets survive the end of command buffer recording.
    pub(crate) fn lookup(&self) -> Option<&super::super::resource::LookupTicket> {
        self.lookup.as_ref().map(|outputs| &outputs.ticket)
    }

    /// The output's original ticket. Multiple pieces can share one ticket.
    pub(crate) fn claim(&self) -> Claim {
        self.claim
    }
    /// The recording, output identity, required loads and possible reach.
    pub(crate) fn declaration(&self) -> &WriteDeclaration {
        &self.declaration
    }
    /// Physical piece and CPU evidence checked at recording.
    pub(crate) fn backing(&self) -> Backing {
        self.backing
    }
    /// Actual effect, including coverage and any source version.
    pub(crate) fn store(&self) -> &Store {
        &self.store
    }
    pub(super) fn host_destination(&self) -> Option<GuestRange> {
        self.host_destination
    }
    pub(crate) fn side_successor(&self) -> Option<u64> {
        self.side_successor
    }
    fn replaced_bytes(&self) -> Option<GuestRange> {
        if !matches!(self.store.content, super::super::resource::Content::Plain
            | super::super::resource::Content::Clear(super::super::resource::ClearValue::Fill(_)))
        {
            return None;
        }
        match self.store.overwrite {
            Coverage::Whole => Some(self.store.region.bytes),
            Coverage::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }
    /// Home stamp and optional image-layer stamp, never queue order.
    pub(crate) fn stamps(&self) -> (u64, Option<u64>) {
        (self.home_stamp, self.layer_stamp)
    }
}

use super::super::{
    compute::{At, GuestRange},
    issue::seam::Use,
    resource::{
        Batch, BindingProof, Coverage, LookupTicket, NoDraw, Operation, Region, Resource, Storage,
        Timeline, WriteClaims, checked_end,
    },
};
use super::SpineRecorder;
use ash::vk;
use std::sync::{
    Arc,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

// Bound live output storage. Normal one-output work never allocates spill.
const OUTPUT_LIMIT: usize = 256;

pub(super) struct OutputList<T> {
    one: Option<T>,
    spill: Vec<T>,
}

impl<T> Default for OutputList<T> {
    fn default() -> Self {
        Self {
            one: None,
            spill: Vec::new(),
        }
    }
}

impl<T> OutputList<T> {
    pub(super) fn is_empty(&self) -> bool {
        self.one.is_none()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &T> {
        self.one.iter().chain(&self.spill)
    }

    pub(super) fn push(&mut self, value: T) -> Result<(), &'static str> {
        if self.spill.len() >= OUTPUT_LIMIT - 1 {
            return Err("write_output_limit");
        }
        self.push_piece(value)
    }

    pub(super) fn push_piece(&mut self, value: T) -> Result<(), &'static str> {
        if self.one.is_none() {
            self.one = Some(value);
        } else {
            self.spill
                .try_reserve(1)
                .map_err(|_| "write_output_memory")?;
            self.spill.push(value);
        }
        Ok(())
    }

    /// Every value of `other`, in its order, after this list's own (unit N22-KC2: the pieces of one read inspected run by run over a hole).
    pub(super) fn append(&mut self, other: OutputList<T>) -> Result<(), &'static str> {
        for value in other.one.into_iter().chain(other.spill) {
            self.push_piece(value)?;
        }
        Ok(())
    }

    pub(super) fn clear(&mut self) {
        self.one = None;
        self.spill.clear();
    }

    pub(super) fn remove_where(&mut self, mut matches: impl FnMut(&T) -> bool) -> Option<T> {
        if self.one.as_ref().is_some_and(&mut matches) {
            return std::mem::replace(&mut self.one, self.spill.pop());
        }
        self.spill
            .iter()
            .position(matches)
            .map(|i| self.spill.swap_remove(i))
    }

    fn find_mut(&mut self, mut matches: impl FnMut(&T) -> bool) -> Option<&mut T> {
        self.one
            .iter_mut()
            .chain(&mut self.spill)
            .find(|entry| matches(entry))
    }
}

#[derive(Default)]
pub(super) struct ReservationBook {
    live: OutputList<Reservation>,
    consumed: OutputList<IssuedOutput>,
    outcome: Option<(At, NoDraw)>,
}

struct IssuedOutput {
    claim: Claim,
    intent: WriteDeclaration,
    pins: OutputList<Backing>,
    lookup: Option<Arc<DynamicOutputs>>,
    protected: bool,
    published: bool,
}

#[derive(Debug)]
struct DynamicOutputs {
    ticket: LookupTicket,
    // Count declarations, including a reservation abandoned after any output
    // was recorded. A late validation must still account for those siblings.
    declared: AtomicUsize,
}

struct Reservation {
    claim: Claim,
    intent: WriteDeclaration,
    lookup: Option<Arc<DynamicOutputs>>,
    cb: vk::CommandBuffer,
    pins: OutputList<Backing>,
    stamps: Option<(u64, u64)>,
    cell_ticket: Option<super::ClipTicket>,
    protected: std::cell::Cell<bool>,
    cancelled: bool,
}

fn encloses(outer: GuestRange, inner: GuestRange) -> Result<bool, &'static str> {
    Ok(inner.base >= outer.base && checked_end(inner)? <= checked_end(outer)?)
}

pub(super) fn backing_bytes(backing: Backing) -> GuestRange {
    match backing.storage {
        Storage::Direct(run) => GuestRange {
            base: run.guest,
            len: run.backing.len,
        },
        Storage::Owned { bytes, .. } => bytes,
    }
}

pub(super) fn covered_backing(range: GuestRange, runs: &[Backing]) -> Result<(), &'static str> {
    let end = checked_end(range)?;
    let mut next = range.base;
    let generation = runs.first().ok_or("resource_missing_backing")?.mark.map;
    for &run in runs {
        let bytes = backing_bytes(run);
        if bytes.base != next || run.allocation == 0 || run.mark.map != generation {
            return Err("resource_missing_backing");
        }
        next = checked_end(bytes)?;
        run.clip(bytes)?;
    }
    if next != end {
        return Err("resource_missing_backing");
    }
    Ok(())
}

/// `covered_backing` where a gap between the runs may be the device's value. A write over blocks of a sparse image with no memory bound is discarded by
/// the device (Vulkan `residencyNonResidentStrict`), so a draw's declared reach may hold a gap its stores and pins do not cover. A gap is accepted only
/// where `device` (the image store's own record: `AliasInvalidation::device_value`) says that gap alone is the device's value; every other gap, a run
/// outside the reach, runs going backwards, no run at all and a run of another map still refuse `resource_missing_backing`. A reach with no gap asks
/// nothing and is `covered_backing` exactly. An error from `device` (a map change to retake) is passed on, never taken as no.
pub(super) fn covered_backing_over(
    range: GuestRange, runs: &[Backing], device: &mut dyn FnMut(GuestRange) -> Result<bool, &'static str>,
) -> Result<(), &'static str> {
    let mut miss = Miss::default();
    let answer = walk_backing_over(range, runs, device, &mut miss);
    if answer == Err("resource_missing_backing") {
        // The refusal path only: one capped line says which reach, which gap and which runs, so a draw's refused reservation is not invisible.
        note_uncovered(range, runs, &miss);
    }
    answer
}

/// Why `walk_backing_over` refused: the first span of the reach no run covers that the device did not take as its value (`None` when the refusal
/// is not a gap: runs out of order, a run past the reach), and the check that failed.
#[derive(Default, Debug, PartialEq, Eq)]
struct Miss {
    gap: Option<GuestRange>,
    cause: &'static str,
}

/// Asks the device about one gap. A no is the refusal, with the gap named in `miss`; an error from the device (a map change to retake) is passed on.
fn ask_gap(
    device: &mut dyn FnMut(GuestRange) -> Result<bool, &'static str>, from: u64, to: u64, miss: &mut Miss,
) -> Result<(), &'static str> {
    let gap = GuestRange { base: from, len: to - from };
    if device(gap)? {
        Ok(())
    } else {
        *miss = Miss { gap: Some(gap), cause: "gap_not_the_devices_value" };
        Err("resource_missing_backing")
    }
}

fn walk_backing_over(
    range: GuestRange, runs: &[Backing], device: &mut dyn FnMut(GuestRange) -> Result<bool, &'static str>, miss: &mut Miss,
) -> Result<(), &'static str> {
    let end = checked_end(range)?;
    let mut next = range.base;
    let Some(first) = runs.first() else {
        *miss = Miss { gap: Some(range), cause: "no_runs" };
        return Err("resource_missing_backing");
    };
    let generation = first.mark.map;
    for &run in runs {
        let bytes = backing_bytes(run);
        if bytes.base < next || run.allocation == 0 || run.mark.map != generation {
            let cause = if bytes.base < next { "run_out_of_order" } else if run.allocation == 0 { "run_without_allocation" } else { "run_of_another_map" };
            *miss = Miss { gap: None, cause };
            return Err("resource_missing_backing");
        }
        if bytes.base > next {
            if bytes.base >= end {
                *miss = Miss { gap: Some(GuestRange { base: next, len: end.saturating_sub(next) }), cause: "run_past_the_reach" };
                return Err("resource_missing_backing");
            }
            ask_gap(device, next, bytes.base, miss)?;
        }
        next = checked_end(bytes)?;
        if let Err(why) = run.clip(bytes) {
            *miss = Miss { gap: None, cause: "run_does_not_clip" };
            return Err(why);
        }
    }
    if next < end {
        ask_gap(device, next, end, miss)?;
        next = end;
    }
    if next != end {
        *miss = Miss { gap: None, cause: "run_overruns_the_reach" };
        return Err("resource_missing_backing");
    }
    Ok(())
}

/// The kinds of the first runs, for the line of a refused reservation: where each is and whether it points at the game's memory (`direct`) or at
/// bytes the engine owns (`owned`).
fn run_kinds(runs: &[Backing]) -> String {
    const SHOWN: usize = 6;
    let mut out = String::new();
    for run in runs.iter().take(SHOWN) {
        let (kind, bytes) = match run.storage {
            Storage::Direct(_) => ("direct", backing_bytes(*run)),
            Storage::Owned { .. } => ("owned", backing_bytes(*run)),
        };
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str(&format!("{kind}@{:#x}+{:#x}", bytes.base, bytes.len));
    }
    if runs.len() > SHOWN {
        out.push_str(&format!(",+{} more", runs.len() - SHOWN));
    }
    out
}

fn uncovered_line(range: GuestRange, runs: &[Backing], miss: &Miss) -> String {
    let gap = miss.gap.map_or_else(|| "none".to_string(), |gap| format!("{:#x}+{:#x}", gap.base, gap.len));
    format!("NFRAME LIVE write_reservation_uncovered reach={:#x}+{:#x} first_gap={gap} cause={} runs={} kinds=[{}]",
        range.base, range.len, miss.cause, runs.len(), run_kinds(runs))
}

/// One capped line for a write reservation the pins did not cover.
fn note_uncovered(range: GuestRange, runs: &[Backing], miss: &Miss) {
    static LINES: AtomicUsize = AtomicUsize::new(0);
    if LINES.fetch_add(1, Ordering::Relaxed) < 16 {
        crate::info!("{}", uncovered_line(range, runs, miss));
    }
}

/// The parts of `reach` a claim's pins hold: the reach itself when the pins cover it (`covered_backing`), else the bytes of each pin inside it, in order
/// (a buffer's offset moves with its bytes, as `protect_output` does). The bytes of a device-value gap are in no part.
fn pin_regions(reach: Region, pins: &[Backing]) -> Result<Vec<Region>, &'static str> {
    if covered_backing(reach.bytes, pins).is_ok() {
        return Ok(vec![reach]);
    }
    let end = checked_end(reach.bytes)?;
    let mut parts = Vec::new();
    for &pin in pins {
        let run = backing_bytes(pin);
        let base = reach.bytes.base.max(run.base);
        let len = end.min(checked_end(run)?).saturating_sub(base);
        if len == 0 {
            continue;
        }
        let mut region = Region { bytes: GuestRange { base, len }, ..reach };
        if let Resource::Buffer(buffer) | Resource::Metadata(buffer) = &mut region.resource {
            buffer.offset = buffer.offset.checked_add(base - reach.bytes.base).ok_or("resource_physical_overflow")?;
            buffer.len = len;
        }
        parts.push(region);
    }
    Ok(parts)
}

fn distinct_image_planes(left: Region, right: Region) -> bool {
    if let (
        Resource::Image {
            surface: a,
            span: x,
            ..
        },
        Resource::Image {
            surface: b,
            span: y,
            ..
        },
    ) = (left.resource, right.resource)
    {
        return a.image == b.image && (!a.aspect.intersects(b.aspect) || !x.intersects(&y));
    }
    false
}

fn contains_clip(outer: Region, inner: Region) -> Result<bool, &'static str> {
    let same_resource = match (outer.resource, inner.resource) {
        (
            Resource::Image { id, surface, span },
            Resource::Image {
                id: b,
                surface: v,
                span: p,
            },
        ) => id == b && surface == v && span.covers(&p),
        (Resource::Buffer(a), Resource::Buffer(b))
        | (Resource::Metadata(a), Resource::Metadata(b)) => {
            a.buffer == b.buffer
                && inner
                    .bytes
                    .base
                    .checked_sub(outer.bytes.base)
                    .and_then(|delta| a.offset.checked_add(delta))
                    == Some(b.offset)
        }
        _ => false,
    };
    Ok(same_resource
        && encloses(outer.bytes, inner.bytes)?
        && outer.rect.is_none_or(|a| {
            inner
                .rect
                .is_some_and(|b| a.0 <= b.0 && a.1 <= b.1 && b.2 <= a.2 && b.3 <= a.3)
        })
        && outer
            .z
            .is_none_or(|(lo, hi)| inner.z.is_some_and(|(a, b)| lo <= a && b <= hi))
        && outer
            .samples
            .is_none_or(|a| inner.samples.is_some_and(|b| a & b == b)))
}

fn same_output(left: WriteDeclaration, right: WriteDeclaration) -> bool {
    if left.op != right.op || left.output != right.output {
        return false;
    }
    if let (
        Resource::Image {
            id: a,
            surface: x,
            span: xs,
        },
        Resource::Image {
            id: b,
            surface: y,
            span: ys,
        },
    ) = (left.reach.resource, right.reach.resource)
    {
        // G declares each layer of one attachment under its real slot.
        // Keep independent layers, but reject another resource for the slot.
        if a == b && x.image == y.image && x.aspect == y.aspect {
            return xs.intersects(&ys);
        }
    }
    true
}

fn overwrite_proven(intent: WriteDeclaration, store: Store) -> Result<bool, &'static str> {
    match (intent.overwrite, store.overwrite) {
        (_, Coverage::None) => Ok(true),
        (Coverage::Whole, _) => Ok(true),
        (Coverage::Bytes(allowed), Coverage::Bytes(bytes)) => encloses(allowed, bytes),
        (Coverage::Bytes(allowed), Coverage::Whole) => encloses(allowed, store.region.bytes),
        (Coverage::Texels { rect, extent }, actual) => {
            let covered = match actual {
                Coverage::Texels {
                    rect: written,
                    extent: used,
                } if extent == used => Some(written),
                Coverage::Whole => Some(store.region.rect.unwrap_or((0, 0, extent.0, extent.1))),
                _ => None,
            };
            Ok(covered
                .is_some_and(|r| rect.0 <= r.0 && rect.1 <= r.1 && r.2 <= rect.2 && r.3 <= rect.3))
        }
        _ => Ok(false),
    }
}

impl ReservationBook {
    pub(super) fn clear_call(&mut self) {
        self.live.clear();
        self.consumed.clear();
        self.outcome = None;
    }

    pub(super) fn take_no_draw(&mut self, at: At) -> Option<NoDraw> {
        self.outcome
            .take()
            .filter(|(cmd, _)| *cmd == at)
            .map(|(_, proof)| proof)
    }

    fn declare(
        &mut self,
        intent: WriteDeclaration,
        bindings: &BindingProof,
    ) -> Result<Claim, &'static str> {
        intent.validate()?;
        let ticket = match bindings {
            BindingProof::Prepared(op) if *op == intent.op => None,
            BindingProof::Dynamic(ticket)
                if ticket.consumer == intent.op
                    && ticket.generation != 0
                    && ticket.required != 0 =>
            {
                Some(ticket)
            }
            _ => return Err("lookup_wrong_consumer"),
        };
        if self
            .consumed
            .iter()
            .any(|previous| same_output(previous.intent, intent))
        {
            return Err("write_claim_consumed");
        }
        if let Some(held) = self
            .live
            .iter()
            .find(|held| same_output(held.intent, intent))
        {
            if !held.cancelled && !held.protected.get() && held.intent == intent
                && held.lookup.as_ref().map(|group| &group.ticket) == ticket {
                return Ok(held.claim);
            }
            return Err("write_declaration_conflict");
        }
        let same_operation = self.live.iter().map(|held| (held.intent.op, &held.lookup))
            .chain(self.consumed.iter().map(|issued| (issued.intent.op, &issued.lookup)))
            .find(|(op, _)| *op == intent.op);
        let lookup = match same_operation {
            Some((_, lookup)) if lookup.as_ref().map(|group| &group.ticket) == ticket => (*lookup).clone(),
            Some(_) => return Err("lookup_operation_conflict"),
            None => ticket.map(|ticket| Arc::new(DynamicOutputs {
                ticket: ticket.clone(),
                declared: AtomicUsize::new(0),
            })),
        };
        // The list of dynamic outputs must be fixed before any receipt escapes.
        if lookup.is_some() && self.consumed.iter().any(|issued| issued.intent.op == intent.op) {
            return Err("lookup_outputs_already_issued");
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let key = NEXT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| "write_claim_exhausted")?;
        let claim = Claim(key);
        self.live.push(Reservation {
            claim,
            intent,
            lookup: lookup.clone(),
            cb: vk::CommandBuffer::null(),
            pins: OutputList::default(),
            stamps: None,
            cell_ticket: None,
            protected: std::cell::Cell::new(false),
            cancelled: false,
        })?;
        if let Some(group) = lookup {
            group.declared.fetch_add(1, Ordering::Relaxed);
        }
        Ok(claim)
    }

    fn get(&self, claim: Claim) -> Result<&Reservation, &'static str> {
        self.live
            .iter()
            .find(|held| held.claim == claim && !held.cancelled && !held.protected.get())
            .ok_or("write_claim_missing")
    }

    fn get_mut(&mut self, claim: Claim) -> Result<&mut Reservation, &'static str> {
        self.live
            .find_mut(|held| held.claim == claim && !held.cancelled && !held.protected.get())
            .ok_or("write_claim_missing")
    }

    fn reserve(
        &mut self,
        claim: Claim,
        cb: vk::CommandBuffer,
        pieces: &[Backing],
        device: &mut dyn FnMut(GuestRange) -> Result<bool, &'static str>,
    ) -> Result<(), &'static str> {
        let held = self.get(claim)?;
        if cb == vk::CommandBuffer::null() {
            return Err("write_reservation_not_open");
        }
        if held.cb != vk::CommandBuffer::null() {
            if held.cb == cb && held.pins.iter().eq(pieces) {
                return Ok(());
            }
            return Err("write_reservation_conflict");
        }
        covered_backing_over(held.intent.reach.bytes, pieces, device)?;
        for sibling in self
            .live
            .iter()
            .filter(|s| s.claim != claim && !s.cancelled && !s.protected.get() && !s.pins.is_empty())
        {
            if distinct_image_planes(held.intent.reach, sibling.intent.reach) {
                continue;
            }
            // An attachment load clear and the draw which follows it have
            // independent receipts in the same command buffer.
            if held.intent.op.at == sibling.intent.op.at
                && held.intent.op.batch == sibling.intent.op.batch
                && held.intent.op.recording == sibling.intent.op.recording
                && held.intent.op.ordinal != sibling.intent.op.ordinal
            {
                continue;
            }
            for a in pieces {
                for b in sibling.pins.iter() {
                    if a.overlaps(*b)? {
                        return Err("write_unordered_overlap");
                    }
                }
            }
        }
        let held = self.get_mut(claim)?;
        for &piece in pieces {
            if let Err(why) = held.pins.push_piece(piece) {
                held.pins.clear();
                return Err(why);
            }
        }
        held.cb = cb;
        Ok(())
    }

    pub(super) fn image_stamps(
        &mut self,
        claim: Claim,
        home: u64,
        layer: u64,
    ) -> Result<(), &'static str> {
        let held = self.get_mut(claim)?;
        if home == 0
            || layer == 0
            || !matches!(held.intent.reach.resource, Resource::Image { .. })
            || held.cb == vk::CommandBuffer::null()
        {
            return Err("write_image_stamp_unproven");
        }
        // One cell is named by the dispatch's update proof (`recorded_cell`) and again by the dispatch's own receipt. The same
        // stamps twice are one proof. Two different pairs for one cell are two answers to one question: refuse.
        match held.stamps {
            Some(known) if known == (home, layer) => return Ok(()),
            Some(_) => return Err("write_image_stamp_ambiguous"),
            None => {}
        }
        held.stamps = Some((home, layer));
        Ok(())
    }

    pub(super) fn recorded_cell(
        &mut self, cb: vk::CommandBuffer, recording: u64, surface: super::Surface, index: u32,
        bytes: GuestRange, home: u64, layer: u64, ticket: Option<super::ClipTicket>,
    ) -> Result<bool, &'static str> {
        let mut matches = self.live.iter().filter(|held| {
            !held.cancelled && !held.protected.get()
                && held.cb == cb && held.intent.op.recording == recording && held.intent.reach.bytes == bytes
                && matches!(held.intent.reach.resource, Resource::Image { surface: view, span, .. }
                    if view == surface && span.lo == 0 && span.hi == 0 && span.first == index && span.count == 1)
        });
        let Some(first) = matches.next() else { return Ok(false) };
        if matches.next().is_some() {
            return Err("write_image_stamp_ambiguous");
        }
        let claim = first.claim;
        let ticket = ticket.filter(|ticket| {
            first.pins.iter().any(|pin| {
                pin.mark.map == ticket.binding.map
                    && matches!(pin.storage, Storage::Direct(run)
                        if run.guest == bytes.base && run.backing == ticket.binding.backing)
            })
        });
        drop(matches);
        self.image_stamps(claim, home, layer)?;
        self.get_mut(claim)?.cell_ticket = ticket;
        Ok(true)
    }

    fn record(
        &mut self,
        held: Reservation,
        cb: vk::CommandBuffer,
        stores: &[Store],
        out: &mut Vec<RecordedWrite>,
        issue_error: Option<&'static str>,
    ) -> Result<(), &'static str> {
        let result = match issue_error {
            Some(why) => Err(why),
            None => held.record(cb, stores, out),
        };
        self.consumed.push(IssuedOutput {
            claim: held.claim,
            intent: held.intent,
            pins: held.pins,
            protected: held.lookup.is_some() || result.is_err(),
            lookup: held.lookup,
            published: false,
        })?;
        result
    }

    fn cancel(&mut self, claim: Claim) -> Result<(), &'static str> {
        let op = self.get(claim)?.intent.op;
        if self.consumed.iter().any(|issued| issued.intent.op == op) {
            // Once issue has started, cancellation releases the ticket but
            // cannot erase the original destination of the missing write.
            self.get_mut(claim)?.cancelled = true;
            return Ok(());
        }
        let held = self.live
            .remove_where(|held| held.claim == claim)
            .ok_or("write_claim_missing")?;
        if let Some(group) = held.lookup {
            group.declared.fetch_sub(1, Ordering::Relaxed);
        }
        Ok(())
    }
}

impl Reservation {
    fn record(&self, cb: vk::CommandBuffer, stores: &[Store], out: &mut Vec<RecordedWrite>) -> Result<(), &'static str> {
        if self.cb != cb || cb == vk::CommandBuffer::null() || stores.is_empty() {
            return Err("write_unissued_reservation");
        }
        let at = out.len();
        out.try_reserve(stores.len())
            .map_err(|_| "write_output_memory")?;
        for store in stores {
            let result = self.receipt(*store, stores.len(), &out[at..]);
            match result {
                Ok(receipt) => out.push(receipt),
                Err(why) => {
                    out.truncate(at);
                    return Err(why);
                }
            }
        }
        Ok(())
    }

    fn receipt(
        &self,
        store: Store,
        pieces: usize,
        earlier: &[RecordedWrite],
    ) -> Result<RecordedWrite, &'static str> {
        let region = store.region;
        WriteDeclaration {
            reach: region,
            overwrite: store.overwrite,
            load: Coverage::None,
            ..self.intent
        }
        .validate()?;
        if !contains_clip(self.intent.reach, region)? {
            return Err("write_store_outside_reach");
        }
        if !overwrite_proven(self.intent, store)? {
            return Err("write_store_coverage_unproven");
        }
        let backing = self
            .pins
            .iter()
            .find_map(|pin| pin.clip(region.bytes).ok())
            .ok_or("resource_missing_backing")?;
        for prior in earlier {
            let old = prior.store.region;
            let rects_disjoint = region
                .rect
                .zip(old.rect)
                .is_some_and(|(a, b)| a.2 <= b.0 || b.2 <= a.0 || a.3 <= b.1 || b.3 <= a.1);
            let slices_disjoint = region
                .z
                .zip(old.z)
                .is_some_and(|(a, b)| a.1 <= b.0 || b.1 <= a.0);
            let samples_disjoint = region
                .samples
                .zip(old.samples)
                .is_some_and(|(a, b)| a & b == 0);
            if backing.overlaps(prior.backing)?
                && !distinct_image_planes(region, old)
                && !rects_disjoint
                && !slices_disjoint
                && !samples_disjoint
            {
                return Err("write_store_overlap");
            }
        }
        let (home_stamp, layer_stamp) = if matches!(region.resource, Resource::Image { .. }) {
            // A assigns the real VersionId at publication. A receipt with no
            // legacy cell stamps cannot be used in the legacy clip index.
            self.stamps
                .map_or((0, None), |(home, layer)| (home, Some(layer)))
        } else {
            (backing.mark.touched, None)
        };
        Ok(RecordedWrite {
            lookup: self.lookup.clone(),
            claim: self.claim,
            declaration: self.intent,
            backing,
            store,
            home_stamp,
            layer_stamp,
            pieces,
            host_destination: None,
            side_successor: None,
            cell_ticket: self.cell_ticket.filter(|ticket| pieces == 1 && ticket.binding.range == region.bytes),
            replacement: None,
        })
    }
}

/// Validate the receipt set before it can reach history. The producer appends
/// all pieces of one claim together. Dynamic work also needs every declared
/// output, even if validation returns after the recorder has begun a new call.
pub(super) fn publication_operation(writes: &[RecordedWrite]) -> Result<Operation, &'static str> {
    let first = writes.first().ok_or("publication_empty")?;
    let op = first.declaration.op;
    let mut outputs = 0;
    for pieces in writes.chunk_by(|a, b| a.claim == b.claim) {
        let write = &pieces[0];
        if write.declaration.op != op {
            return Err("publication_mixed_operations");
        }
        if pieces.len() != write.pieces {
            return Err("publication_missing_store_pieces");
        }
        match (&first.lookup, &write.lookup) {
            (Some(a), Some(b)) if Arc::ptr_eq(a, b) => {}
            (None, None) => {}
            _ => return Err("lookup_operation_conflict"),
        }
        outputs += 1;
    }
    if let Some(group) = &first.lookup
        && outputs != group.declared.load(Ordering::Acquire)
    {
        return Err("lookup_missing_outputs");
    }
    Ok(op)
}

impl SpineRecorder {
    pub(super) fn begin_lifetime_recording(&mut self, at: At) -> Result<u32, &'static str> {
        self.begin().ok_or_else(|| self.failed.get().unwrap_or("write_operation_not_open"))?;
        let work = self.lifetime.get_or_insert(super::TextureLifetimeRecording { at, next: 0, active: false });
        if work.at != at || work.active {
            return Err("resource_lifetime_order_changed");
        }
        if work.next >= super::TEXTURE_LIFETIME_ORDINALS {
            return Err("resource_lifetime_order_limit");
        }
        work.active = true;
        Ok(work.next)
    }

    pub(super) fn finish_lifetime_recording(&mut self, bound: bool) -> Result<(), &'static str> {
        let work = self.lifetime.as_mut().ok_or("resource_lifetime_order_unavailable")?;
        work.active = false;
        let Some(op) = self.claims.consumed.iter().find_map(|issued| {
            let op = issued.intent.op;
            (op.at == work.at && op.ordinal == work.next && issued.intent.usage == Use::TransferDst).then_some(op)
        }) else { return Ok(()) };
        work.next += 1;
        if bound {
            self.resolve_published(op)?;
            for issued in self.claims.consumed.one.iter_mut().chain(&mut self.claims.consumed.spill) {
                if issued.intent.op == op {
                    issued.published = true;
                }
            }
        }
        Ok(())
    }

    pub(super) fn protect_missing_siblings(
        &self,
        at: At,
        mut fallback: impl FnMut(Region),
    ) -> Result<(), &'static str> {
        if self.claims.consumed.is_empty() {
            return Ok(());
        }
        for sibling in self.claims.live.iter().filter(|held| {
            !held.protected.get() && held.intent.op.at == at
                && self.claims.consumed.iter().any(|issued| issued.intent.op == held.intent.op)
        }) {
            if self.arena.resource_providers.get().is_some() {
                self.protect_output(sibling.intent, &sibling.pins, "write_sibling_unrecorded")?;
            } else {
                fallback(sibling.intent.reach);
            }
            sibling.protected.set(true);
        }
        Ok(())
    }

    pub(super) fn protect_unrecorded(&self, at: At, fallback: impl FnMut(Region)) -> Result<(), &'static str> {
        self.protect_missing_siblings(at, fallback)?;
        // A caller may abandon a receipt set after a later sibling fails.
        // Those earlier issued writes must also displace the previous proof.
        if self.arena.resource_providers.get().is_some() {
            for issued in self.claims.consumed.iter().filter(|issued| {
                issued.intent.op.at == at && !issued.published && !issued.protected
            }) {
                self.protect_output(issued.intent, &issued.pins, "write_receipt_unpublished")?;
            }
        }
        Ok(())
    }

    pub(super) fn mark_published(&mut self, op: Operation, claims: &OutputList<Claim>) {
        for claim in claims.iter() {
            if let Some(issued) = self.claims.consumed.find_mut(|issued| issued.claim == *claim && issued.intent.op == op) {
                issued.published = true;
            }
        }
    }

    fn resolve_published(&self, op: Operation) -> Result<(), &'static str> {
        use super::super::resource::{Access, Evidence, Producer};
        if self.claims.live.iter().any(|pending| pending.intent.op == op) {
            return Err("draw_resolve_unpublished");
        }
        let store = self.arena.resource_providers()?.store()?;
        // Read only the receipt evidence immediately after the recorded
        // operation. This query issues no command and does not read pixels.
        let ordinal = op
            .ordinal
            .checked_add(1)
            .ok_or("draw_resolve_unpublished")?;
        let access = Access::Gpu {
            op: Operation { ordinal, ..op },
            usage: Use::Read,
        };
        store.live_history(&mut |history| {
            let mut any = false;
            for issued in self
                .claims
                .consumed
                .iter()
                .filter(|issued| issued.intent.op == op)
            {
                let backing: Vec<_> = issued.pins.iter().copied().collect();
                let mut covered = false;
                let mut visit = |_: Region, evidence: Evidence<'_>| {
                    if let Evidence::Version(version) = evidence
                        && let Producer::Gpu { write, .. } = &version.producer
                        && write.claim() == issued.claim
                        && write.declaration().op == op
                    {
                        covered = true;
                        return Ok(());
                    }
                    Err("draw_resolve_unpublished")
                };
                // A reach the pins cover is inspected whole, as it always was; one with a device-value gap (`covered_backing_over`) is inspected
                // over the bytes each pin holds, since the gap has no run and no version.
                for part in pin_regions(issued.intent.reach, &backing)? {
                    history.inspect(part, &backing, access, &mut visit)?;
                }
                if !covered {
                    return Err("draw_resolve_unpublished");
                }
                any = true;
            }
            any.then_some(()).ok_or("draw_resolve_unpublished")
        })
    }

    fn protect_output(
        &self,
        intent: WriteDeclaration,
        pins: &OutputList<Backing>,
        why: &'static str,
    ) -> Result<(), &'static str> {
        let Some(providers) = self.arena.resource_providers.get() else {
            return Ok(());
        };
        let result = providers.store().and_then(|store| {
            store.live_history(&mut |history| {
                use super::super::resource::Blocker;
                if pins.is_empty() {
                    return history.block(Blocker::Skipped {
                        at: intent.op.at, region: intent.reach, backing: None, why,
                    });
                }
                let reach = intent.reach.bytes;
                let end = checked_end(reach)?;
                for &pin in pins.iter() {
                    let run = backing_bytes(pin);
                    let base = reach.base.max(run.base);
                    let len = end.min(checked_end(run)?).saturating_sub(base);
                    if len == 0 { continue; }
                    let bytes = GuestRange { base, len };
                    let mut region = Region { bytes, ..intent.reach };
                    let buffer = match &mut region.resource {
                        Resource::Buffer(buffer) | Resource::Metadata(buffer) => Some(buffer),
                        _ => None,
                    };
                    if let Some(buffer) = buffer {
                        buffer.offset = buffer.offset.checked_add(base - reach.base).ok_or("resource_physical_overflow")?;
                        buffer.len = len;
                    }
                    history.block(Blocker::Skipped {
                        at: intent.op.at, region, backing: Some(pin.clip(bytes)?), why,
                    })?;
                }
                Ok(())
            })
        });
        if let Err(protection) = result {
            self.spine.stop_session(protection);
        }
        result
    }
}

/// Whether the bytes `gap` of the declared `reach` are the device's value, from the live image store's record (`AliasInvalidation::device_value`:
/// blocks of a sparse image with no memory bound). The images are locked for this one question, as every other store call does. A caller that
/// already holds the store's lock (the image store's own recorders, which reserve one whole backing run) never meets a gap; if one did, the wait is
/// bounded and the answer is no (`resource_missing_backing`, what a gap always was), not a deadlock. A map change the store has not applied yet is a
/// retake (`cpu_write_mapping_changed`), never a no. One capped line says how often a draw writes such blocks.
fn device_gap(arena: &super::LiveArena, reach: Region, gap: GuestRange) -> Result<bool, &'static str> {
    static LINES: AtomicUsize = AtomicUsize::new(0);
    let store = arena.resource_providers()?.store()?;
    let Some(images) = store.images.try_lock_for(std::time::Duration::from_secs(1)) else {
        return Ok(false);
    };
    if store.maps_waiting() {
        return Err("cpu_write_mapping_changed");
    }
    let mut value = false;
    images.0.with_aliases(&mut |aliases| {
        value = aliases.device_value(arena, Region { bytes: gap, ..reach })?;
        Ok(())
    })?;
    if value && LINES.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::info!("NFRAME LIVE write_partly_device_value reach={:#x}+{:#x} gap={:#x}+{:#x} (blocks of a sparse image with no memory bound: stored over the bound runs only)",
            reach.bytes.base, reach.bytes.len, gap.base, gap.len);
    }
    let carries = matches!(&images.0, super::StoredImages::Native(native) if native.carries_gaps());
    Ok(gap_taken(value, carries, gap))
}

/// Whether a reservation goes on over `gap`, a part of its reach no run covers: the gap is the device's value (`value`: blocks of a sparse image with no
/// memory bound), or the store runs live with carry (G487, unit N22-KC2, was `resource_missing_backing`). Under carry a hole in the game's memory (bytes no
/// mapping holds) is no reason to drop the write: the pins are the runs that exist, the stores are the texels over them, the hole is counted unproven
/// (`note_range_gap_carried`, site `write_claims.reserve`) and nothing is stored over it (no memory is there to hold it, as for the device's value).
/// Without carry (strict, replay, a store that does not carry) a gap that is not the device's value stays the refusal. Pure but for the count.
fn gap_taken(value: bool, carry: bool, gap: GuestRange) -> bool {
    if !value && carry {
        super::super::images::sparse::host::note_range_gap_carried("write_claims.reserve", "reach_gap", gap);
    }
    value || carry
}

impl WriteClaims for SpineRecorder {
    fn operation(&self, at: At, ordinal: u32) -> Result<Operation, &'static str> {
        if let Some(why) = self.failed.get() {
            return Err(why);
        }
        let batch = if let Some(side) = &self.side {
            self.spine.active_side_recording(side.batch, side.pool, side.after).map_err(|stop| stop.0)?;
            side.batch
        } else if self.cb == vk::CommandBuffer::null()
            || self.batch == 0
            || self.spine.open_value(self.slot) != self.batch
        {
            return Err("write_operation_not_open");
        } else {
            Batch { timeline: Timeline::Queue(self.slot), value: self.batch }
        };
        let ordinal = match &self.lifetime {
            Some(work) if work.at == at && !work.active && work.next != 0 && ordinal < super::TEXTURE_LIFETIME_ORDINALS =>
                ordinal + super::TEXTURE_LIFETIME_ORDINALS,
            _ => ordinal,
        };
        Ok(Operation {
            at,
            batch,
            recording: self.recording,
            ordinal,
        })
    }

    fn declare(
        &mut self,
        declaration: WriteDeclaration,
        bindings: &BindingProof,
    ) -> Result<Claim, &'static str> {
        if self.operation(declaration.op.at, declaration.op.ordinal)? != declaration.op {
            return Err("write_stale_operation");
        }
        self.claims.declare(declaration, bindings)
    }

    fn reserve(
        &mut self,
        claim: Claim,
        cb: vk::CommandBuffer,
        pieces: &[Backing],
    ) -> Result<(), &'static str> {
        let (op, reach) = {
            let held = self.claims.get(claim)?;
            (held.intent.op, held.intent.reach)
        };
        if self.operation(op.at, op.ordinal)? != op || cb != self.current_cb() {
            return Err("write_stale_operation");
        }
        if pieces
            .iter()
            .any(|backing| backing.mark.map != crate::mem::MAP_GEN.load(Ordering::Acquire))
        {
            return Err("cpu_write_mapping_changed");
        }
        // A gap in the pieces is asked of the image store's own record, only when there is one (`covered_backing_over`).
        let arena = &self.arena;
        self.claims.reserve(claim, cb, pieces, &mut |gap| device_gap(arena, reach, gap))
    }

    fn carry(
        &mut self,
        old: Claim,
        next: Operation,
        bindings: &BindingProof,
    ) -> Result<Claim, &'static str> {
        let previous = self.claims.get(old)?.intent;
        if previous.op.at != next.at || previous.op.ordinal != next.ordinal || previous.op == next {
            return Err("write_carry_mismatch");
        }
        self.claims.cancel(old)?;
        self.declare(
            WriteDeclaration {
                op: next,
                ..previous
            },
            bindings,
        )
    }

    fn recorded(
        &mut self,
        claim: Claim,
        cb: vk::CommandBuffer,
        stores: &[Store],
        out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str> {
        let held = self.claims.get(claim)?;
        let intent = held.intent;
        let dynamic = held.lookup.is_some();
        let stale = self.operation(intent.op.at, intent.op.ordinal) != Ok(intent.op) || cb != self.current_cb();
        let generation = crate::mem::MAP_GEN.load(Ordering::Acquire);
        let remapped = held.pins.iter().any(|pin| pin.mark.map != generation);
        let issue_error = if stale { Some("write_stale_operation") }
            else if remapped { Some("cpu_write_mapping_changed") } else { None };
        // Guarded writes cannot be trusted until W reports a positive result.
        if let Some(why) = issue_error {
            self.protect_output(intent, &held.pins, why)?;
        } else if let Some(group) = &held.lookup
            && let Some(providers) = self.arena.resource_providers.get()
        {
            let pieces: Vec<_> = held.pins.iter().copied().collect();
            if let Err(why) = providers.store()?.live_history(&mut |history| {
                history.block_lookup(intent, &group.ticket, &pieces)
            }) {
                self.protect_output(intent, &held.pins, why)?;
                return Err(why);
            }
        }
        let at = out.len();
        let held = self.claims.live.remove_where(|held| held.claim == claim).ok_or("write_claim_missing")?;
        let result = self.claims.record(held, cb, stores, out, issue_error);
        if let Err(why) = result {
            out.truncate(at);
            if !dynamic && issue_error.is_none()
                && let Some(issued) = self.claims.consumed.iter().find(|issued| issued.claim == claim)
            {
                self.protect_output(intent, &issued.pins, why)?;
            }
        } else {
            for write in &mut out[at..] {
                let region = write.store.region;
                // Direct and owned backing both: the imported window and the
                // recorded backing identify the destination, not the kind.
                if let Resource::Buffer(buffer) | Resource::Metadata(buffer) = region.resource
                    && self.arena.is_cpu_destination(region.bytes, buffer)
                {
                    write.host_destination = Some(region.bytes);
                    // Legacy buffer ownership is guarded by the first game
                    // batch that waits this side signal. CPU readback still
                    // waits for the actual side operation.
                    write.side_successor = self.side.as_ref().and_then(|side| side.after.checked_add(1));
                    if self.arena.words.has_notes() && let Some(bytes) = write.replaced_bytes() {
                        write.replacement = Some(super::super::wordbook::FreshWrite {
                            lo: bytes.base, hi: checked_end(bytes)?, slot: self.slot,
                            recorded: self.spine.next_rseq(), map: generation,
                        });
                    }
                }
            }
        }
        result
    }

    fn cancel(&mut self, claim: Claim) -> Result<(), &'static str> {
        self.claims.cancel(claim)
    }

    fn no_draw(&mut self, at: At, proof: NoDraw) -> Result<(), &'static str> {
        proof.validate(at)?;
        if let NoDraw::Resolve { op } = proof {
            self.resolve_published(op)?;
        }
        if self.claims.outcome.is_some() {
            return Err("draw_outcome_already_reported");
        }
        self.claims.outcome = Some((at, proof));
        Ok(())
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn fixture_guarded_siblings() {
    use crate::gpu::native_frame::{
        compute::{At, GuestRange},
        issue::seam::{BufRef, RangeMark, Use},
        resource::*,
    };
    use ash::vk::{self, Handle};
    use std::sync::Arc;

    let op = Operation {
        at: At {
            queue: 0,
            submit: 3,
            packet: 4,
            seq: 5,
        },
        batch: Batch {
            timeline: Timeline::Queue(0),
            value: 1,
        },
        recording: 1,
        ordinal: 2,
    };
    let old = TableVersion { table: 3, generation: 12, owner: Operation { ordinal: 0, ..op } };
    let ticket = LookupTicket {
        consumer: op,
        resolver: Operation { ordinal: 1, ..op },
        generation: 1,
        required: 1,
        tables: Arc::from([old]),
    };
    let group = Arc::new(DynamicOutputs { ticket: ticket.clone(), declared: AtomicUsize::new(2) });
    let record = |id: u32| {
        let bytes = GuestRange {
            base: 64 + 4 * u64::from(id),
            len: 4,
        };
        let region = Region {
            resource: Resource::Buffer(BufRef {
                buffer: vk::Buffer::from_raw(1),
                offset: bytes.base,
                len: 4,
            }),
            bytes,
            rect: None,
            z: None,
            samples: None,
        };
        RecordedWrite {
            claim: Claim(u64::from(id)),
            lookup: Some(group.clone()),
            declaration: WriteDeclaration {
                op,
                output: id,
                usage: Use::Write,
                reach: region,
                load: Coverage::None,
                overwrite: Coverage::Whole,
            },
            backing: Backing {
                allocation: 1,
                storage: Storage::Owned {
                    bytes,
                    offset: bytes.base,
                    lifetime: 1,
                },
                mark: RangeMark {
                    touched: 1,
                    image: 1,
                    cp: 1,
                    map: 1,
                    copies: 1,
                },
                watch: 1,
            },
            store: Store {
                region,
                overwrite: Coverage::Whole,
                content: Content::Plain,
                origin: None,
            },
            home_stamp: 1,
            layer_stamp: None,
            pieces: 1,
            host_destination: None,
            side_successor: None,
            cell_ticket: None,
            replacement: None,
        }
    };
    let mut writes = vec![record(1)];
    assert_eq!(publication_operation(&writes), Err("lookup_missing_outputs"));
    writes.push(record(2));
    assert_eq!(publication_operation(&writes), Ok(op));
    let mut result = LookupResult {
        ticket,
        validity: LookupValidity::Pending,
    };
    assert_eq!(
        VerifiedWrites::check(&mut writes, |_| Ok(&result)).err(),
        Some("lookup_pending")
    );
    assert_eq!(writes.len(), 2);
    result.validity = LookupValidity::Failed {
        binding: 2,
        dependency: Input {
            producer: op.at,
            bytes: GuestRange { base: 64, len: 4 },
            op: None,
            version: None,
        },
        why: "desc_gpu_image_unregistered",
    };
    assert_eq!(
        VerifiedWrites::check(&mut writes, |_| Ok(&result)).err(),
        Some("desc_gpu_image_unregistered")
    );
    assert_eq!(writes.len(), 2);
    result.validity = LookupValidity::Valid { resolved: 0 };
    assert_eq!(
        VerifiedWrites::check(&mut writes, |_| Ok(&result)).err(),
        Some("lookup_incomplete")
    );
    assert_eq!(writes.len(), 2);
    result.validity = LookupValidity::Valid { resolved: 1 };
    let replacement = LookupResult {
        ticket: LookupTicket {
            tables: Arc::from([TableVersion { generation: old.generation + 1, ..old }]),
            ..result.ticket.clone()
        },
        validity: LookupValidity::Valid { resolved: 1 },
    };
    assert_eq!(VerifiedWrites::check(&mut writes, |_| Ok(&replacement)).err(), Some("lookup_stale_or_invalid"));
    assert_eq!(writes.len(), 2);
    let checked = VerifiedWrites::check(&mut writes, |_| Ok(&result)).unwrap();
    assert_eq!(checked.pieces().len(), 2);
    assert_eq!(checked.drain().count(), 2);
    assert!(writes.is_empty());
}

#[cfg(test)]
mod stamp_tests {
    use super::*;
    use crate::gpu::native_frame::{
        issue::seam::{BufRef, RangeMark, Span, Surface},
        resource::{ImageId, Timeline},
    };
    use ash::vk::Handle;

    fn operation() -> Operation {
        Operation {
            at: At { queue: 0, submit: 3, packet: 4, seq: 5 },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 },
            recording: 1,
            ordinal: 2,
        }
    }

    fn surface(base: u64) -> Surface {
        Surface {
            base, image: vk::Image::from_raw(9), view: vk::ImageView::from_raw(11), format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D { width: 8, height: 4, depth: 1 },
        }
    }

    fn cell(output: u32, base: u64, lo: u32, first: u32) -> WriteDeclaration {
        let bytes = GuestRange { base: base + 0x1000 * u64::from(first + 4 * lo), len: 0x1000 };
        let reach = Region {
            resource: Resource::Image {
                id: ImageId { logical: 8, incarnation: 1 },
                surface: surface(base),
                span: Span { base, lo, hi: lo, first, count: 1 },
            },
            bytes, rect: None, z: None, samples: None,
        };
        WriteDeclaration { op: operation(), output, usage: Use::Write, reach, load: Coverage::None, overwrite: Coverage::Whole }
    }

    fn open(book: &mut ReservationBook, intent: WriteDeclaration) -> Claim {
        let claim = book.declare(intent, &BindingProof::Prepared(intent.op)).unwrap();
        book.get_mut(claim).unwrap().cb = vk::CommandBuffer::from_raw(5);
        claim
    }

    /// Every cell a dispatch writes (a 2D image, a slice of a 2D array, a 3D slice, a mip level) takes the stamps the dispatch
    /// names for it, and the dispatch's own receipt may name them a second time.
    #[test]
    fn a_storage_cell_of_any_view_type_carries_its_stamps_once_or_again() {
        let mut book = ReservationBook::default();
        // (base, mip, layer): a plain 2D image, slices of an array, the one slice of a volume, and a mip level.
        for (output, (base, lo, first)) in [(0x10000, 0, 0), (0x20000, 0, 0), (0x20000, 0, 2), (0x30000, 0, 0), (0x40000, 1, 0)]
            .into_iter().enumerate()
        {
            let claim = open(&mut book, cell(output as u32, base, lo, first));
            let stamps = (100 + output as u64, 200 + output as u64);
            assert_eq!(book.image_stamps(claim, stamps.0, stamps.1), Ok(()));
            assert_eq!(book.get(claim).unwrap().stamps, Some(stamps));
            assert_eq!(book.image_stamps(claim, stamps.0, stamps.1), Ok(()), "the same proof named twice is one proof");
            assert_eq!(book.get(claim).unwrap().stamps, Some(stamps));
            assert_eq!(book.image_stamps(claim, stamps.0, stamps.1 + 1), Err("write_image_stamp_ambiguous"));
            assert_eq!(book.get(claim).unwrap().stamps, Some(stamps), "a refused second answer changes nothing");
        }
    }

    /// Changes nothing: a stamp that proves nothing, a buffer claim and a claim with no open command buffer still refuse.
    #[test]
    fn an_unproven_stamp_or_a_buffer_claim_still_refuses() {
        let mut book = ReservationBook::default();
        let claim = open(&mut book, cell(0, 0x10000, 0, 0));
        assert_eq!(book.image_stamps(claim, 0, 7), Err("write_image_stamp_unproven"));
        assert_eq!(book.image_stamps(claim, 7, 0), Err("write_image_stamp_unproven"));
        assert_eq!(book.get(claim).unwrap().stamps, None);
        let closed = book.declare(cell(1, 0x20000, 0, 0), &BindingProof::Prepared(operation())).unwrap();
        assert_eq!(book.image_stamps(closed, 7, 8), Err("write_image_stamp_unproven"));
        let bytes = GuestRange { base: 0x90000, len: 64 };
        let buffer = Region {
            resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(1), offset: bytes.base, len: bytes.len }),
            bytes, rect: None, z: None, samples: None,
        };
        let intent = WriteDeclaration { op: operation(), output: 2, usage: Use::Write, reach: buffer, load: Coverage::None,
            overwrite: Coverage::Whole };
        let claim = open(&mut book, intent);
        assert_eq!(book.image_stamps(claim, 7, 8), Err("write_image_stamp_unproven"));
        assert_eq!(book.image_stamps(Claim(u64::MAX), 7, 8), Err("write_claim_missing"));
    }

    fn owned(map: u64, base: u64, len: u64) -> Backing {
        let mark = RangeMark { map, touched: 0, image: 0, cp: 0, copies: 0 };
        Backing { allocation: 1, storage: Storage::Owned { bytes: GuestRange { base, len }, offset: 0, lifetime: 1 }, mark, watch: 0 }
    }

    /// Asks `covered_backing_over` over the reach 0x1000..0x5000 (four blocks of 0x1000), with the blocks in `device` being the device's value;
    /// returns the answer and every gap that was asked.
    fn over(runs: &[Backing], device: &[u64]) -> (Result<(), &'static str>, Vec<GuestRange>) {
        let mut asked = Vec::new();
        let answer = covered_backing_over(GuestRange { base: 0x1000, len: 0x4000 }, runs, &mut |gap| {
            asked.push(gap);
            Ok((gap.base / 0x1000 - 1..(gap.base + gap.len) / 0x1000 - 1).all(|block| device.contains(&block)))
        });
        (answer, asked)
    }

    /// A reach every byte of which has a run asks the device nothing and is `covered_backing` exactly (must change nothing); an empty list, a run
    /// outside the reach, runs going backwards, a run with no allocation and a run of another map refuse as before.
    #[test]
    fn n20lz_a_reach_with_a_run_over_every_byte_asks_nothing_and_every_other_refusal_stays() {
        let all = [owned(1, 0x1000, 0x2000), owned(1, 0x3000, 0x2000)];
        assert_eq!(over(&all, &[0, 1, 2, 3]), (Ok(()), Vec::new()));
        assert_eq!(covered_backing(GuestRange { base: 0x1000, len: 0x4000 }, &all), Ok(()));
        let short = [owned(1, 0x1000, 0x2000)];
        assert_eq!(covered_backing(GuestRange { base: 0x1000, len: 0x4000 }, &short), Err("resource_missing_backing"));
        assert_eq!(over(&[], &[0, 1, 2, 3]), (Err("resource_missing_backing"), Vec::new()));
        // A run past the end of the reach and one wholly outside it: no gap is made of them.
        assert_eq!(over(&[owned(1, 0x1000, 0x5000)], &[0, 1, 2, 3]).0, Err("resource_missing_backing"));
        assert_eq!(over(&[owned(1, 0x1000, 0x1000), owned(1, 0x6000, 0x1000)], &[0, 1, 2, 3]).0, Err("resource_missing_backing"));
        // Backwards, overlapping, no allocation, another map.
        assert_eq!(over(&[owned(1, 0x3000, 0x2000), owned(1, 0x1000, 0x2000)], &[0, 1, 2, 3]).0, Err("resource_missing_backing"));
        assert_eq!(over(&[owned(1, 0x1000, 0x2000), owned(1, 0x2000, 0x3000)], &[0, 1, 2, 3]).0, Err("resource_missing_backing"));
        let mut none = owned(1, 0x1000, 0x4000);
        none.allocation = 0;
        assert_eq!(over(&[none], &[]).0, Err("resource_missing_backing"));
        assert_eq!(over(&[owned(1, 0x1000, 0x2000), owned(2, 0x3000, 0x2000)], &[]).0, Err("resource_missing_backing"));
    }

    /// A gap at the start, at the end and between two runs is accepted when the device's value, each gap asked alone; a gap that is not (one
    /// block short, or none) still refuses, and an error from the device (a map change) is passed on, not turned into a no.
    #[test]
    fn n20lz_a_gap_is_accepted_only_where_the_device_says_it_is_the_device_value() {
        let gap = |block: u64, blocks: u64| GuestRange { base: 0x1000 * (block + 1), len: 0x1000 * blocks };
        // At the start, at the end, between runs.
        assert_eq!(over(&[owned(1, 0x3000, 0x2000)], &[0, 1]), (Ok(()), vec![gap(0, 2)]));
        assert_eq!(over(&[owned(1, 0x1000, 0x2000)], &[2, 3]), (Ok(()), vec![gap(2, 2)]));
        assert_eq!(over(&[owned(1, 0x1000, 0x1000), owned(1, 0x4000, 0x1000)], &[1, 2]), (Ok(()), vec![gap(1, 2)]));
        // Two gaps are two questions.
        assert_eq!(over(&[owned(1, 0x2000, 0x1000), owned(1, 0x4000, 0x1000)], &[0, 2]), (Ok(()), vec![gap(0, 1), gap(2, 1)]));
        // One block short of being the device's value, and not at all.
        assert_eq!(over(&[owned(1, 0x3000, 0x2000)], &[0]), (Err("resource_missing_backing"), vec![gap(0, 2)]));
        assert_eq!(over(&[owned(1, 0x3000, 0x2000)], &[]), (Err("resource_missing_backing"), vec![gap(0, 2)]));
        // The first gap that is not the device's value stops the walk: the later one is not asked.
        assert_eq!(over(&[owned(1, 0x2000, 0x1000), owned(1, 0x4000, 0x1000)], &[2]), (Err("resource_missing_backing"), vec![gap(0, 1)]));
        // A map change to retake is the device's answer, passed on.
        let retake = covered_backing_over(GuestRange { base: 0x1000, len: 0x4000 }, &[owned(1, 0x3000, 0x2000)], &mut |_| Err("cpu_write_mapping_changed"));
        assert_eq!(retake, Err("cpu_write_mapping_changed"));
    }

    /// The refused walk of `covered_backing_over`, as `walk_backing_over` reports it: the first gap (or none) and the check that failed.
    fn walked(runs: &[Backing], device: bool) -> (Result<(), &'static str>, Miss) {
        let mut miss = Miss::default();
        let answer = walk_backing_over(GuestRange { base: 0x1000, len: 0x4000 }, runs, &mut |_| Ok(device), &mut miss);
        (answer, miss)
    }

    /// N22-K6: every refusal names its cause, and the first gap where it is a gap. A covered reach reports nothing. The answers are the old ones.
    #[test]
    fn n22k6_a_refused_reservation_names_the_first_gap_and_the_failed_check() {
        let reach = GuestRange { base: 0x1000, len: 0x4000 };
        let refused = Err("resource_missing_backing");
        let miss = |gap: Option<GuestRange>, cause| Miss { gap, cause };
        assert_eq!(walked(&[owned(1, 0x1000, 0x4000)], false), (Ok(()), Miss::default()));
        assert_eq!(walked(&[], false), (refused, miss(Some(reach), "no_runs")));
        // A gap at the start, between runs and at the end: the first one is named.
        assert_eq!(walked(&[owned(1, 0x3000, 0x2000)], false), (refused, miss(Some(GuestRange { base: 0x1000, len: 0x2000 }), "gap_not_the_devices_value")));
        assert_eq!(walked(&[owned(1, 0x1000, 0x1000), owned(1, 0x3000, 0x2000)], false),
            (refused, miss(Some(GuestRange { base: 0x2000, len: 0x1000 }), "gap_not_the_devices_value")));
        assert_eq!(walked(&[owned(1, 0x1000, 0x2000)], false), (refused, miss(Some(GuestRange { base: 0x3000, len: 0x2000 }), "gap_not_the_devices_value")));
        // The device's value is no refusal and no line.
        assert_eq!(walked(&[owned(1, 0x1000, 0x2000)], true), (Ok(()), Miss::default()));
        // Not gaps.
        assert_eq!(walked(&[owned(1, 0x6000, 0x1000)], true), (refused, miss(Some(reach), "run_past_the_reach")));
        assert_eq!(walked(&[owned(1, 0x1000, 0x5000)], true), (refused, miss(None, "run_overruns_the_reach")));
        assert_eq!(walked(&[owned(1, 0x3000, 0x2000), owned(1, 0x1000, 0x2000)], true), (refused, miss(None, "run_out_of_order")));
        let mut none = owned(1, 0x1000, 0x4000);
        none.allocation = 0;
        assert_eq!(walked(&[none], true), (refused, miss(None, "run_without_allocation")));
        assert_eq!(walked(&[owned(1, 0x1000, 0x2000), owned(2, 0x3000, 0x2000)], true), (refused, miss(None, "run_of_another_map")));
        // A retake is passed on and is no refusal of this name.
        let mut taken = Miss::default();
        assert_eq!(walk_backing_over(reach, &[owned(1, 0x3000, 0x2000)], &mut |_| Err("cpu_write_mapping_changed"), &mut taken), Err("cpu_write_mapping_changed"));
        assert_eq!(taken, Miss::default());
    }

    /// N22-K6: the line carries the reach, the first gap and the run kinds (the first six, then a count), on the refusal path only.
    #[test]
    fn n22k6_the_line_for_a_refused_reservation_has_the_reach_the_gap_and_the_run_kinds() {
        let reach = GuestRange { base: 0x1000, len: 0x4000 };
        let runs = [owned(1, 0x1000, 0x1000), owned(1, 0x3000, 0x1000)];
        let (_, miss) = walked(&runs, false);
        assert_eq!(uncovered_line(reach, &runs, &miss),
            "NFRAME LIVE write_reservation_uncovered reach=0x1000+0x4000 first_gap=0x2000+0x1000 cause=gap_not_the_devices_value runs=2 \
             kinds=[owned@0x1000+0x1000,owned@0x3000+0x1000]");
        let many: Vec<_> = (0..8).map(|i| owned(1, 0x1000 + 0x100 * i, 0x100)).collect();
        assert_eq!(run_kinds(&many), "owned@0x1000+0x100,owned@0x1100+0x100,owned@0x1200+0x100,owned@0x1300+0x100,owned@0x1400+0x100,owned@0x1500+0x100,+2 more");
        assert_eq!(run_kinds(&[]), "");
        assert!(uncovered_line(reach, &[], &Miss { gap: None, cause: "run_out_of_order" }).contains("first_gap=none cause=run_out_of_order runs=0 kinds=[]"));
    }

    /// N22-K3 at the claim: the pins of a colour write over a cell with allocation padding are the whole cell, so the reserve is covered (no
    /// gap asked); the texel runs alone (what the pins were) leave the padding as a gap that is not the device's value and refuse, naming it.
    #[test]
    fn n22k3_full_cell_pins_cover_a_reach_that_texel_only_pins_leave_a_gap_in() {
        let cell = [owned(1, 0x1000, 0x4000)];
        assert_eq!(over(&cell, &[]), (Ok(()), Vec::new()));
        let texels = [owned(1, 0x1000, 0x1000), owned(1, 0x3000, 0x1000)];
        let (answer, asked) = over(&texels, &[]);
        assert_eq!(answer, Err("resource_missing_backing"));
        assert_eq!(asked, vec![GuestRange { base: 0x2000, len: 0x1000 }]);
    }

    /// The claim book: a reserve over a partly unbound reach pins the bound run when the gap is the device's value and publishes nothing for the
    /// gap; when it is not, the reserve refuses and the claim stays open for a retry; a reach with no gap asks nothing.
    #[test]
    fn n20lz_a_draw_write_over_a_partly_unbound_reach_reserves_its_bound_runs_only() {
        let mut book = ReservationBook::default();
        let intent = cell(0, 0x10000, 0, 0);
        let (base, len) = (intent.reach.bytes.base, intent.reach.bytes.len);
        let claim = book.declare(intent, &BindingProof::Prepared(intent.op)).unwrap();
        let cb = vk::CommandBuffer::from_raw(5);
        let half = [owned(1, base, len / 2)];
        let mut asked = Vec::new();
        assert_eq!(book.reserve(claim, cb, &half, &mut |gap| { asked.push(gap); Ok(false) }), Err("resource_missing_backing"));
        assert_eq!(asked, vec![GuestRange { base: base + len / 2, len: len / 2 }]);
        assert!(book.get(claim).unwrap().pins.is_empty() && book.get(claim).unwrap().cb == vk::CommandBuffer::null(), "a refused reserve pins nothing");
        assert_eq!(book.reserve(claim, cb, &half, &mut |_| Ok(true)), Ok(()));
        assert_eq!(book.get(claim).unwrap().pins.iter().copied().collect::<Vec<_>>(), half.to_vec());
        // The same pins again are the same reservation and ask nothing more.
        assert_eq!(book.reserve(claim, cb, &half, &mut |_| unreachable!("the reservation is made")), Ok(()));
        // Must change nothing: the whole reach reserves with no question.
        let whole = book.declare(cell(1, 0x20000, 0, 0), &BindingProof::Prepared(operation())).unwrap();
        let reach = book.get(whole).unwrap().intent.reach.bytes;
        assert_eq!(book.reserve(whole, cb, &[owned(1, reach.base, reach.len)], &mut |_| unreachable!("no gap")), Ok(()));
    }

    /// N22-KC2 (was `resource_missing_backing` for a hole): a reservation over a gap that is not the device's value goes on under carry, pinning the runs that
    /// exist, and counts the gap; without carry it is the refusal as before. Must change nothing: a gap that is the device's value goes on in both modes, a
    /// reach with no gap asks nothing, and the faults of the runs (out of order, another map, no allocation, no run at all) stay refusals under carry.
    #[test]
    fn n22kc2_a_reservation_over_a_hole_goes_on_under_carry_and_refuses_without_it() {
        let hole = GuestRange { base: 0x2000, len: 0x1000 };
        // The truth table of the answer.
        let before = crate::gpu::native_frame::images::sparse::host::arena_gap_carried();
        assert!(!gap_taken(false, false, hole), "strict: a hole is the refusal");
        assert!(gap_taken(true, false, hole), "the device's value goes on");
        assert!(gap_taken(true, true, hole), "the device's value goes on under carry");
        assert!(gap_taken(false, true, hole), "carry: the hole is taken");
        assert!(crate::gpu::native_frame::images::sparse::host::arena_gap_carried() > before, "and counted");
        // In the claim book.
        let mut book = ReservationBook::default();
        let intent = cell(0, 0x10000, 0, 0);
        let (base, len) = (intent.reach.bytes.base, intent.reach.bytes.len);
        let claim = book.declare(intent, &BindingProof::Prepared(intent.op)).unwrap();
        let cb = vk::CommandBuffer::from_raw(5);
        let ends = [owned(1, base, len / 4), owned(1, base + len / 2, len / 2)];
        assert_eq!(book.reserve(claim, cb, &ends, &mut |gap| Ok(gap_taken(false, false, gap))), Err("resource_missing_backing"));
        assert!(book.get(claim).unwrap().pins.is_empty(), "a refused reserve pins nothing");
        assert_eq!(book.reserve(claim, cb, &ends, &mut |gap| Ok(gap_taken(false, true, gap))), Ok(()));
        assert_eq!(book.get(claim).unwrap().pins.iter().copied().collect::<Vec<_>>(), ends.to_vec(), "the runs that exist are pinned");
        // The pinned parts of that reach are the runs' own bytes, never the hole.
        let parts = pin_regions(intent.reach, &ends).unwrap();
        assert_eq!(parts.iter().map(|part| part.bytes).collect::<Vec<_>>(),
            [GuestRange { base, len: len / 4 }, GuestRange { base: base + len / 2, len: len / 2 }]);
        // A hole at the end of the reach, the same way.
        let tail = book.declare(cell(1, 0x20000, 0, 0), &BindingProof::Prepared(operation())).unwrap();
        let reach = book.get(tail).unwrap().intent.reach.bytes;
        let head = [owned(1, reach.base, reach.len / 2)];
        assert_eq!(book.reserve(tail, cb, &head, &mut |gap| Ok(gap_taken(false, true, gap))), Ok(()));
        // The faults of the runs stay refusals under carry: the question is asked of gaps only.
        let faults = book.declare(cell(2, 0x30000, 0, 0), &BindingProof::Prepared(operation())).unwrap();
        let reach = book.get(faults).unwrap().intent.reach.bytes;
        let mut carry = |gap: GuestRange| -> Result<bool, &'static str> { Ok(gap_taken(false, true, gap)) };
        assert_eq!(book.reserve(faults, cb, &[], &mut carry), Err("resource_missing_backing"), "no run at all");
        let (low, high) = (owned(1, reach.base, reach.len / 4), owned(1, reach.base + reach.len / 2, reach.len / 4));
        assert_eq!(book.reserve(faults, cb, &[high, low], &mut carry), Err("resource_missing_backing"), "out of order");
        assert_eq!(book.reserve(faults, cb, &[low, owned(2, reach.base + reach.len / 2, reach.len / 4)], &mut carry), Err("resource_missing_backing"), "another map");
        let mut unowned = high;
        unowned.allocation = 0;
        assert_eq!(book.reserve(faults, cb, &[low, unowned], &mut carry), Err("resource_missing_backing"), "no allocation");
        // No gap: nothing is asked, in either mode.
        let whole = book.declare(cell(3, 0x40000, 0, 0), &BindingProof::Prepared(operation())).unwrap();
        let all = book.get(whole).unwrap().intent.reach.bytes;
        assert_eq!(book.reserve(whole, cb, &[owned(1, all.base, all.len)], &mut |_| unreachable!("no gap")), Ok(()));
    }

    /// The parts a claim's pins hold: the reach itself when covered; the bytes of each pin otherwise, a buffer's offset moving with them.
    #[test]
    fn n20lz_the_pinned_parts_of_a_gapped_reach_are_the_runs_inside_it() {
        let reach = cell(0, 0x10000, 0, 0).reach;
        let (base, len) = (reach.bytes.base, reach.bytes.len);
        assert_eq!(pin_regions(reach, &[owned(1, base, len)]).unwrap(), vec![reach]);
        let first = Region { bytes: GuestRange { base, len: len / 4 }, ..reach };
        let last = Region { bytes: GuestRange { base: base + len / 2, len: len / 2 }, ..reach };
        assert_eq!(pin_regions(reach, &[owned(1, base, len / 4), owned(1, base + len / 2, len / 2)]).unwrap(), vec![first, last]);
        // A pin that reaches past the reach is cut to it.
        assert_eq!(pin_regions(reach, &[owned(1, base - 0x100, 0x100 + len / 4), owned(1, base + len / 2, len)]).unwrap(), vec![first, last]);
        // A buffer reach: the offset and the length follow the bytes.
        let bytes = GuestRange { base: 0x9000, len: 0x40 };
        let buffer = Region { resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(1), offset: 0x500, len: 0x40 }), bytes, rect: None, z: None, samples: None };
        let parts = pin_regions(buffer, &[owned(1, 0x9020, 0x20)]).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].bytes, GuestRange { base: 0x9020, len: 0x20 });
        assert!(matches!(parts[0].resource, Resource::Buffer(BufRef { offset: 0x520, len: 0x20, .. })));
        assert!(pin_regions(buffer, &[]).unwrap().is_empty());
    }
}
