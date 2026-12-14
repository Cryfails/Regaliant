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
    /// None only for prepared inputs. Share a dynamic ticket across pieces.
    pub(super) lookup: Option<std::sync::Arc<super::super::resource::LookupTicket>>,
    pub(super) claim: Claim,
    pub(super) declaration: WriteDeclaration,
    pub(super) backing: Backing,
    pub(super) store: Store,
    pub(super) home_stamp: u64,
    pub(super) layer_stamp: Option<u64>,
}

impl RecordedWrite {
    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn fixture(declaration: WriteDeclaration, backing: Backing, store: Store) -> Self {
        Self { lookup: None, claim: Claim(declaration.op.at.seq), declaration, backing, store, home_stamp: 0, layer_stamp: None }
    }

    /// Dynamic tickets survive the end of command buffer recording.
    pub(crate) fn lookup(&self) -> Option<&super::super::resource::LookupTicket> {
        self.lookup.as_deref()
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
    atomic::{AtomicU64, Ordering},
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
    published: Option<Operation>,
}

struct IssuedOutput {
    claim: Claim,
    intent: WriteDeclaration,
    backing: Option<Backing>,
}

struct Reservation {
    claim: Claim,
    intent: WriteDeclaration,
    lookup: Option<Arc<LookupTicket>>,
    cb: vk::CommandBuffer,
    pins: OutputList<Backing>,
    stamps: Option<(u64, u64)>,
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
        self.published = None;
    }

    pub(super) fn take_no_draw(&mut self, at: At) -> Option<NoDraw> {
        self.outcome
            .take()
            .filter(|(cmd, _)| *cmd == at)
            .map(|(_, proof)| proof)
    }

    pub(super) fn published(&mut self, op: Operation) {
        self.published = Some(op);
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
            if held.intent == intent && held.lookup.as_deref() == ticket {
                return Ok(held.claim);
            }
            return Err("write_declaration_conflict");
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let key = NEXT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| "write_claim_exhausted")?;
        let claim = Claim(key);
        self.live.push(Reservation {
            claim,
            intent,
            lookup: ticket.map(|ticket| Arc::new(ticket.clone())),
            cb: vk::CommandBuffer::null(),
            pins: OutputList::default(),
            stamps: None,
        })?;
        Ok(claim)
    }

    fn get(&self, claim: Claim) -> Result<&Reservation, &'static str> {
        self.live
            .iter()
            .find(|held| held.claim == claim)
            .ok_or("write_claim_missing")
    }

    fn get_mut(&mut self, claim: Claim) -> Result<&mut Reservation, &'static str> {
        self.live
            .find_mut(|held| held.claim == claim)
            .ok_or("write_claim_missing")
    }

    fn reserve(
        &mut self,
        claim: Claim,
        cb: vk::CommandBuffer,
        pieces: &[Backing],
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
        covered_backing(held.intent.reach.bytes, pieces)?;
        for sibling in self
            .live
            .iter()
            .filter(|s| s.claim != claim && !s.pins.is_empty())
        {
            if distinct_image_planes(held.intent.reach, sibling.intent.reach) {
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
            || held.stamps.is_some()
        {
            return Err("write_image_stamp_unproven");
        }
        held.stamps = Some((home, layer));
        Ok(())
    }

    fn record(
        &mut self,
        claim: Claim,
        cb: vk::CommandBuffer,
        stores: &[Store],
        out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str> {
        let held = self
            .live
            .remove_where(|held| held.claim == claim)
            .ok_or("write_claim_missing")?;
        if held.cb != cb || cb == vk::CommandBuffer::null() || stores.is_empty() {
            return Err("write_unissued_reservation");
        }
        self.consumed.push(IssuedOutput {
            claim,
            intent: held.intent,
            backing: held
                .pins
                .iter()
                .find_map(|pin| pin.clip(held.intent.reach.bytes).ok()),
        })?;
        let at = out.len();
        out.try_reserve(stores.len())
            .map_err(|_| "write_output_memory")?;
        for store in stores {
            let result = held.receipt(*store, &out[at..]);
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

    fn cancel(&mut self, claim: Claim) -> Result<(), &'static str> {
        self.live
            .remove_where(|held| held.claim == claim)
            .map(|_| ())
            .ok_or("write_claim_missing")
    }
}

impl Reservation {
    fn receipt(
        &self,
        store: Store,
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
        })
    }
}

impl SpineRecorder {
    fn resolve_published(&self, op: Operation) -> Result<(), &'static str> {
        use super::super::resource::{Access, Evidence, Producer};
        if self.claims.published == Some(op) {
            return Ok(());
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
                let backing = issued.backing.ok_or("draw_resolve_unpublished")?;
                let mut covered = false;
                history.inspect(
                    issued.intent.reach,
                    &[backing],
                    access,
                    &mut |_, evidence| {
                        if let Evidence::Version(version) = evidence
                            && let Producer::Gpu { write, .. } = &version.producer
                            && write.claim() == issued.claim
                            && write.declaration().op == op
                        {
                            covered = true;
                            return Ok(());
                        }
                        Err("draw_resolve_unpublished")
                    },
                )?;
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
        backing: Option<Backing>,
        why: &'static str,
    ) -> Result<(), &'static str> {
        let Some(providers) = self.arena.resource_providers.get() else {
            return Ok(());
        };
        let result = providers.store().and_then(|store| {
            store.live_history(&mut |history| {
                history.block(super::super::resource::Blocker::Skipped {
                    at: intent.op.at,
                    region: intent.reach,
                    backing,
                    why,
                })
            })
        });
        if let Err(protection) = result {
            self.spine.stop_session(protection);
        }
        result
    }
}

impl WriteClaims for SpineRecorder {
    fn operation(&self, at: At, ordinal: u32) -> Result<Operation, &'static str> {
        if let Some(why) = self.failed.get() {
            return Err(why);
        }
        if self.side.is_some() {
            return Err("write_side_order_unavailable");
        }
        if self.cb == vk::CommandBuffer::null()
            || self.batch == 0
            || self.spine.open_value(self.slot) != self.batch
        {
            return Err("write_operation_not_open");
        }
        Ok(Operation {
            at,
            batch: Batch {
                timeline: Timeline::Queue(self.slot),
                value: self.batch,
            },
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
        let op = self.claims.get(claim)?.intent.op;
        if self.operation(op.at, op.ordinal)? != op || cb != self.cb {
            return Err("write_stale_operation");
        }
        if pieces
            .iter()
            .any(|backing| backing.mark.map != crate::mem::MAP_GEN.load(Ordering::Acquire))
        {
            return Err("cpu_write_mapping_changed");
        }
        self.claims.reserve(claim, cb, pieces)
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
        let backing = held
            .pins
            .iter()
            .find_map(|pin| pin.clip(intent.reach.bytes).ok());
        let dynamic = held.lookup.is_some();
        let at = out.len();
        let result =
            if self.operation(intent.op.at, intent.op.ordinal) != Ok(intent.op) || cb != self.cb {
                self.claims.cancel(claim)?;
                Err("write_stale_operation")
            } else if held
                .pins
                .iter()
                .any(|pin| pin.mark.map != crate::mem::MAP_GEN.load(Ordering::Acquire))
            {
                self.claims.cancel(claim)?;
                Err("cpu_write_mapping_changed")
            } else {
                self.claims.record(claim, cb, stores, out)
            };
        if dynamic || result.is_err() {
            if let Err(protection) =
                self.protect_output(intent, backing, result.err().unwrap_or("lookup_pending"))
            {
                out.truncate(at);
                return Err(protection);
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
#[test]
fn stage1b_pending_lookup_holds_all_sibling_receipts() {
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
    let ticket = LookupTicket {
        consumer: op,
        resolver: Operation { ordinal: 1, ..op },
        generation: 1,
        required: 1,
        tables: Arc::from([]),
    };
    let record = |id: u32, lookup| {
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
            lookup,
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
        }
    };
    let mut writes = vec![record(1, None), record(2, Some(Arc::new(ticket.clone())))];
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
    let checked = VerifiedWrites::check(&mut writes, |_| Ok(&result)).unwrap();
    assert_eq!(checked.pieces().len(), 2);
    assert_eq!(checked.drain().count(), 2);
    assert!(writes.is_empty());
}
