//! Live reads use A's physical history and J's queue dependencies. Only
//! evidence collection runs under the image store lock.

use super::super::{
    compute::{At, GuestRange, refusal},
    issue::seam::{Arena, BufRef, Use},
    resource::{
        Access, Backing, Blocker, ClearValue, Content, CpuWriteHistory, Dependency, Destination, Evidence,
        LookupValidation, Operation, Producer, QueueOrder, RecordedWrite, Region, Resource,
        ResourceHistory, UnresolvedDestination, VerifiedWrites, VersionId, Visibility,
        WriteCursor, checked_end,
    },
};
use super::{LiveArena, LiveShared, QueueArena};
use std::sync::{Arc, Weak};

pub(crate) struct Providers {
    pub order: Weak<dyn QueueOrder + Send + Sync>,
    pub cpu: Arc<dyn CpuWriteHistory + Send + Sync>,
    pub store: Weak<LiveShared>,
}

enum CpuRuns {
    One(Backing),
    Many(Vec<Backing>),
}

impl CpuRuns {
    fn pieces(&self) -> &[Backing] {
        match self {
            Self::One(run) => std::slice::from_ref(run),
            Self::Many(runs) => runs,
        }
    }
}

impl Providers {
    pub(super) fn order(&self) -> Result<Arc<dyn QueueOrder + Send + Sync>, &'static str> {
        self.order
            .upgrade()
            .ok_or("resource_queue_order_unavailable")
    }

    pub(super) fn store(&self) -> Result<Arc<LiveShared>, &'static str> {
        self.store.upgrade().ok_or("resource_history_unavailable")
    }

    fn check_mapping(&self, pieces: &[Backing]) -> Result<(), &'static str> {
        let generation = self.cpu.generation();
        for &piece in pieces {
            if piece.mapping() != generation {
                return Err("cpu_write_mapping_changed");
            }
        }
        Ok(())
    }

    fn cpu_runs(&self, arena: &LiveArena, request: Region) -> Result<CpuRuns, &'static str> {
        let bytes = request.bytes;
        if arena.non_resident(bytes) {
            return Err("arena_gap");
        }
        let copies = super::super::copyfresh::global().latest();
        match self.cpu.capture(bytes) {
            Ok(mut cursor) => {
                cursor.run.mark.copies = copies;
                Ok(CpuRuns::One(cursor.run))
            }
            Err(why) => {
                let generation = self.cpu.generation().0;
                let mut runs = crate::mem::resource_backing_runs(generation, bytes).ok_or("cpu_write_mapping_changed")?;
                super::write_claims::covered_backing(bytes, &runs).map_err(|_| why)?;
                for run in &mut runs {
                    run.mark.copies = copies;
                    *run = super::super::cpu_writes::capture_cpu_clip(&*self.cpu, *run)?.run;
                }
                Ok(CpuRuns::Many(runs))
            }
        }
    }

    pub(super) fn cpu_read(
        &self,
        arena: &LiveArena,
        bytes: GuestRange,
        deadline: std::time::Instant,
        pending: &[(usize, u64)],
    ) -> Result<(), &'static str> {
        let order = self.order()?;
        let access = Access::CpuRead { slot: None };
        let request = Region {
            resource: Resource::Host,
            bytes,
            rect: None,
            z: None,
            samples: None,
        };
        let store = self.store()?;
        let runs = self.cpu_runs(arena, request)?;
        self.check_mapping(runs.pieces())?;
        let mut proof = None;
        store.live_history(&mut |history| {
            proof = Some(inspect(history, access, request, runs.pieces())?);
            Ok(())
        })?;
        let proof = proof.ok_or("resource_missing_contents")?;
        for &(slot, value) in pending {
            if !proof.iter().any(|piece| piece.cpu_destination.is_some_and(|source| source.covers_pending(slot, value))) {
                return Err("cpu_readback_writer_unproven");
            }
        }
        // Verify every piece before starting a wait. A disjoint alias or
        // an unbound output cannot be read through a different host view.
        for piece in proof.iter().filter(|piece| piece.writer.is_some()) {
            let source = piece.cpu_destination.ok_or("cpu_readback_unpublished")?.backing();
            if source.allocation != piece.backing.allocation || source.storage != piece.backing.storage {
                return Err("cpu_readback_source_changed");
            }
        }
        // Select once. Completing a batch cannot replace the source of this read.
        for piece in proof.iter() {
            if let Some(writer) = piece.writer {
                let bytes = piece.region.bytes;
                let source = piece.cpu_destination.ok_or("cpu_readback_unpublished")?;
                let target = super::super::cpu_writes::ReadbackTarget::capture(&*self.cpu, writer, source.backing())?;
                super::wait_cpu_output(&*order, writer, deadline)?;
                target.before_publish(&*self.cpu, writer, order.phase(writer.batch).map_err(|stop| stop.0)?, bytes)?;
                if !arena.host.mapped(bytes.base, bytes.len) {
                    return Err("cpu_readback_unpublished");
                }
            }
        }
        store.live_history(&mut |history| revalidate_read(history, access, &proof))?;
        self.check_mapping(runs.pieces())?;
        #[cfg(test)]
        {
            use super::super::resource::fixtures::joined::proof::{Event, collecting, observe};
            if bytes.len <= 4096 && collecting() {
                let mut data = vec![0; bytes.len as usize];
                if arena.read(bytes, &mut data).is_ok() {
                    observe(|| Event::Readback {
                        region: request, bytes: data,
                        versions: proof.iter().map(|piece| piece.version).collect(),
                        backing: proof.iter().map(|piece| piece.backing).collect(),
                    });
                }
            }
        }
        Ok(())
    }

    fn check(
        &self,
        order: &dyn QueueOrder,
        access: Access,
        request: Region,
        runs: &[Backing],
    ) -> Result<Dependency, &'static str> {
        let store = self.store()?;
        self.check_mapping(runs)?;
        let mut proof = None;
        store.live_history(&mut |history| {
            let read = inspect(history, access, request, runs)?;
            if read.iter().any(|piece| piece.writer.is_some()) {
                proof = Some(read);
            } else {
                revalidate_read(history, access, &read)?;
            }
            Ok(())
        })?;
        if let Some(proof) = proof {
            // Queue state can acquire submit locks. Check it after dropping
            // the history lock, then revalidate before using the receipts.
            for piece in proof.iter() {
                let Some(writer) = piece.writer else { continue };
                let dependency = order.dependency(writer, access).map_err(|stop| stop.0)?;
                if dependency != Dependency::Ready {
                    self.check_mapping(runs)?;
                    return Ok(dependency);
                }
            }
            store.live_history(&mut |history| revalidate_read(history, access, &proof))?;
        }
        self.check_mapping(runs)?;
        Ok(Dependency::Ready)
    }
}

fn blocker_reason(blocked: &Blocker) -> &'static str {
    match blocked {
        Blocker::Skipped { why, .. } => why,
        Blocker::Possible(write) => write.why,
    }
}

/// The command a blocker was booked for: its queue, packet number and packet.
fn blocker_at(blocked: &Blocker) -> At {
    match blocked {
        Blocker::Skipped { at, .. } => *at,
        Blocker::Possible(write) => write.at,
    }
}

/// Why a piece of a read cannot be used. A GPU read of bytes that an earlier refused or unrun writer
/// still blocks is the reader's own refusal (`unrun_writer_read`), not the writer's verdict: the writer's
/// verdict stays on the writer, and the reader names the writer through `blocker`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Unread {
    why: &'static str,
    blocker: Option<At>,
}

impl From<&'static str> for Unread {
    fn from(why: &'static str) -> Self {
        Self { why, blocker: None }
    }
}

struct ReadPiece {
    version: VersionId,
    region: Region,
    backing: Backing,
    writer: Option<Operation>,
    cpu_destination: Option<super::super::submit::pending::CpuReadbackSource>,
}

fn revalidate_read(
    history: &mut dyn ResourceHistory,
    access: Access,
    proof: &super::write_claims::OutputList<ReadPiece>,
) -> Result<(), &'static str> {
    for piece in proof.iter() {
        let current = history.revalidate(piece.version, piece.region, piece.backing, access)?;
        if let Some(source) = piece.cpu_destination
            && super::super::submit::pending::CpuReadbackSource::capture(current, piece.region.bytes).ok() != Some(source)
        {
            return Err("cpu_readback_source_changed");
        }
        #[cfg(test)]
        if let Access::Gpu { op, usage } = access {
            use super::super::resource::fixtures::joined::proof::{Event, observe};
            observe(|| Event::Pinned { reader: op, usage, region: piece.region,
                version: piece.version, backing: piece.backing });
        }
    }
    if let Access::Gpu { op, .. } = access {
        for piece in proof.iter() {
            history.retain(piece.version, op.batch)?;
        }
    }
    Ok(())
}

fn inspect(
    history: &dyn ResourceHistory,
    access: Access,
    request: Region,
    runs: &[Backing],
) -> Result<super::write_claims::OutputList<ReadPiece>, &'static str> {
    super::write_claims::covered_backing(request.bytes, runs)?;
    let mut result = super::write_claims::OutputList::default();
    let is_bytes = matches!(
        request.resource,
        Resource::Host | Resource::Buffer(_) | Resource::Metadata(_)
    );
    let end = checked_end(request.bytes)?;
    let mut next = request.bytes.base;
    // Only a GPU read of bytes is named after its blocker. A CPU read keeps the writer's own verdict.
    let gpu_bytes_read = is_bytes && matches!(access, Access::Gpu { usage: Use::Read, .. });
    let mut blocker = None;
    let walked = history.inspect(request, runs, access, &mut |clip, evidence| {
        if is_bytes {
            let clip_end = checked_end(clip.bytes)?;
            if clip.bytes.base != next || clip_end > end {
                return Err("resource_incomplete_contents");
            }
            next = clip_end;
        }
        let piece = read_piece(is_bytes, clip, evidence, runs, matches!(access, Access::CpuRead { .. }), gpu_bytes_read)
            .map_err(|unread| {
                blocker = unread.blocker;
                unread.why
            })?;
        result.push_piece(piece)
    });
    if walked.is_err() {
        note_blocked(access, request, blocker);
    }
    walked?;
    if result.is_empty() {
        return Err("resource_missing_contents");
    }
    if is_bytes && next != end {
        return Err("resource_incomplete_contents");
    }
    Ok(result)
}

/// Tell the refusal census which writer blocks this GPU read, so the census books the writer as the root
/// and the reader as derived. Nothing is recorded unless the census runs.
fn note_blocked(access: Access, request: Region, blocker: Option<At>) {
    if let (Some(by), Access::Gpu { op, .. }) = (blocker, access) {
        super::refusal_census::note_blocked_read(op.at, request.bytes.base, by);
    }
}

fn read_piece(
    is_bytes: bool,
    clip: Region,
    evidence: Evidence<'_>,
    runs: &[Backing],
    cpu_read: bool,
    named_by_reader: bool,
) -> Result<ReadPiece, Unread> {
    let version = match evidence {
        Evidence::Version(version) => version,
        Evidence::Blocked(blocker) if named_by_reader => {
            return Err(Unread { why: refusal::UNRUN_WRITER_READ, blocker: Some(blocker_at(blocker)) });
        }
        Evidence::Blocked(blocker) => return Err(blocker_reason(blocker).into()),
        Evidence::Missing(why) => return Err(why.into()),
    };
    let backing = runs
        .iter()
        .find_map(|run| run.clip(clip.bytes).ok())
        .ok_or("resource_missing_backing")?;
    if let Content::Unknown(why) = version.content {
        return Err(why.into());
    }
    if matches!(version.content, Content::Pending { .. }) {
        return Err("resource_contents_pending".into());
    }
    if is_bytes && !matches!(version.content, Content::Plain | Content::Clear(ClearValue::Fill(_))) {
        return Err("resource_bytes_unavailable".into());
    }
    let (writer, cpu_destination) = match &version.producer {
        Producer::Gpu { write, .. } => {
            // The receipt holds the command-time buffer and byte placement.
            // A newly looked-up descriptor cannot stand for this destination.
            let direct = cpu_read && write.host_destination().is_some_and(|dst| {
                dst.base <= clip.bytes.base && checked_end(dst).ok().zip(checked_end(clip.bytes).ok())
                    .is_some_and(|(end, clip_end)| clip_end <= end)
            });
            let source = direct.then(|| super::super::submit::pending::CpuReadbackSource::capture(version, clip.bytes))
                .transpose().map_err(|stop| stop.0)?;
            (Some(write.declaration().op), source)
        }
        Producer::Host { .. } => (None, None),
    };
    Ok(ReadPiece {
        version: version.id,
        region: clip,
        backing,
        writer,
        cpu_destination,
    })
}

/// Check the resolver's witness before asking A to replace a blocker.
/// A owns the occurrence comparison and indexes the resulting physical reach.
fn validate_resolution(
    previous: &UnresolvedDestination,
    resolved: &Destination,
    generation: u64,
) -> Result<(), &'static str> {
    let descriptor = previous
        .descriptor
        .as_ref()
        .ok_or("resource_descriptor_unproven")?;
    if descriptor.generation == 0 || descriptor.mark.map != generation {
        return Err("resource_stale_descriptor");
    }
    let (bounds, runs, aliases) = match resolved {
        Destination::Allocation {
            bounds,
            runs,
            aliases,
        } => (*bounds, &**runs, &**aliases),
        Destination::Exact {
            region,
            runs,
            aliases,
        } => (region.bytes, &**runs, &**aliases),
        Destination::Unbounded => return Err("resource_destination_unbounded"),
    };
    super::write_claims::covered_backing(bounds, runs)?;
    if runs
        .iter()
        .chain(aliases)
        .any(|run| run.mark.map != generation)
    {
        return Err("cpu_write_mapping_changed");
    }
    for alias in aliases {
        let mut proven = false;
        for run in runs {
            proven |= run.overlaps(*alias)?;
        }
        if !proven {
            return Err("resource_alias_unproven");
        }
    }
    Ok(())
}

impl Visibility for QueueArena<'_> {
    fn check(
        &self,
        access: Access,
        request: Region,
        runs: &[Backing],
    ) -> Result<Dependency, &'static str> {
        let providers = self.inner.resource_providers()?;
        let order = providers.order()?;
        providers.check(&*order, access, request, runs)
    }

    fn narrow(
        &self,
        previous: &UnresolvedDestination,
        resolved: Destination,
    ) -> Result<(), &'static str> {
        let providers = self.inner.resource_providers()?;
        let store = providers.store()?;
        // A compares the original descriptor generation, inputs and current
        // blocker under the store lock before replacing that one occurrence.
        let (runs, aliases) = match &resolved {
            Destination::Allocation { runs, aliases, .. } | Destination::Exact { runs, aliases, .. } => (runs, aliases),
            Destination::Unbounded => return Err("resource_destination_unbounded"),
        };
        let map = providers.cpu.generation().0;
        validate_resolution(previous, &resolved, map)?;
        let current = crate::mem::resource_backing_aliases(map, runs)?;
        if current.len() != aliases.len()
            || current.iter().any(|run| !aliases.iter().any(|alias| {
                run.allocation == alias.allocation && run.storage == alias.storage
            }))
        {
            return Err("resource_alias_unproven");
        }
        store.live_history(&mut |history| {
            if providers.cpu.generation().0 != map { return Err("cpu_write_mapping_changed"); }
            history.narrow(previous, resolved.clone())
        })?;
        store.refresh_destinations(|at| at == previous.at);
        Ok(())
    }

    fn indirect(
        &self,
        reader: Operation,
        request: GuestRange,
        runs: &[Backing],
    ) -> Result<BufRef, &'static str> {
        checked_end(request)?;
        let b = self.locate_dispatch_buffer(request)?;
        let region = Region {
            resource: Resource::Buffer(b),
            bytes: request,
            rect: None,
            z: None,
            samples: None,
        };
        (self.check(
            Access::Gpu {
                op: reader,
                usage: Use::Indirect,
            },
            region,
            runs,
        )? == Dependency::Ready)
            .then_some(b)
            .ok_or("indirect_args_dependency_pending")
    }
}

impl LiveArena {
    pub(super) fn resource_providers(&self) -> Result<&Providers, &'static str> {
        self.resource_providers
            .get()
            .ok_or("resource_visibility_unavailable")
    }
}

impl LiveShared {
    /// Apply the exact completed writes and old map incarnations reported by
    /// the kernel. A dirty page remains freshness evidence only.
    pub(super) fn sync_cpu_resource_events(&self) -> Result<(), &'static str> {
        use super::super::resource::CpuChange;
        let Ok(providers) = self.arena.resource_providers() else { return Ok(()) };
        let mut cursor = self.resource_cpu_cursor.lock();
        if *cursor == super::super::cpu_writes::windows::stamp() {
            return Ok(());
        }
        let (next, events, _) = match super::super::cpu_writes::windows::changes_since(*cursor, &[]) {
            Err("cpu_write_history_expired") => {
                *cursor = super::super::cpu_writes::windows::stamp();
                return Err("cpu_write_history_expired");
            }
            result => result?,
        };
        let generation = providers.cpu.generation();
        for change in events {
            match change {
                CpuChange::Written { event, run } if run.mapping() == generation => {
                    let bytes = super::super::resolve::backing_bytes(run);
                    if super::super::cpu_writes::revalidate_cpu_clip(&*providers.cpu, WriteCursor { run }, bytes).is_err() {
                        continue;
                    }
                    let change = CpuChange::Written { event, run };
                    let mut images = self.lock_images();
                    if let super::StoredImages::Native(native) = &mut images.0 {
                        // A port write supplies exact bytes, but the watch
                        // does not prove it ordered after an overlapping GPU
                        // producer. History rejects that case independently.
                        if let Err(why) = native.record_initial_host_contents(change, &[])
                            && why != "resource_unordered_writers"
                        {
                            return Err(why);
                        }
                    }
                }
                CpuChange::Remapped { old, .. } => {
                    let bytes = super::super::resolve::backing_bytes(old);
                    let mark = super::super::issue::seam::RangeMark { map: generation.0, ..old.mark };
                    let after = crate::mem::resource_backing_runs(mark.map, bytes)
                        .ok_or("cpu_write_mapping_changed")?;
                    let mut images = self.lock_images();
                    if let super::StoredImages::Native(native) = &mut images.0 {
                        native.remap_resource_backing(bytes, &[old], &after)?;
                    }
                }
                _ => {}
            }
        }
        *cursor = next;
        Ok(())
    }

    /// Install once after A, J and O have supplied the live providers.
    pub(crate) fn bind_resource_visibility(
        self: &Arc<Self>,
        order: &Arc<dyn QueueOrder + Send + Sync>,
        cpu: Arc<dyn CpuWriteHistory + Send + Sync>,
    ) -> Result<(), &'static str> {
        self.arena
            .resource_providers
            .set(Providers {
                order: Arc::downgrade(order),
                cpu,
                store: Arc::downgrade(self),
            })
            .map_err(|_| "resource_visibility_already_bound")
    }

    pub(super) fn live_history(
        &self,
        visit: &mut dyn FnMut(&mut dyn ResourceHistory) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.lock_images().0.with_history(visit)
    }

    /// Booking an actual identified destination must happen before
    /// returning from its producer, so no consumer can read a stale version.
    pub(crate) fn block_destination(
        &self,
        cause: UnresolvedDestination,
    ) -> Result<(), &'static str> {
        self.live_history(&mut |history| history.block(Blocker::Possible(cause.clone())))
    }

    /// Re-read the remaining possible stores of booked destinations from the
    /// resource history, then install them in the book. The two locks are
    /// never held together. The refresh guard keeps a slower, older read from
    /// replacing a newer one.
    pub(super) fn refresh_destinations(&self, affected: impl Fn(super::At) -> bool) {
        if !self.book.has_destination_writers() { return; }
        let _serial = self.book.refresh_guard();
        let ats = self.book.destination_ats(affected);
        if ats.is_empty() { return; }
        let mut fresh = Vec::with_capacity(ats.len());
        let _ = self.live_history(&mut |history| {
            fresh.clear();
            fresh.extend(ats.iter().map(|&at| (at, history.destination_runs(at, None))));
            Ok(())
        });
        self.book.install_destinations(fresh);
    }

    pub(crate) fn publish_claims(
        &self,
        writes: &mut Vec<RecordedWrite>,
        validation: Option<&dyn LookupValidation>,
        ids: &mut Vec<VersionId>,
    ) -> Result<Operation, &'static str> {
        let first_id = ids.len();
        let count = writes.len();
        let mut replacements = super::write_claims::OutputList::default();
        if self.words.has_notes() {
            for fresh in writes.iter().filter_map(|write| write.replacement) {
                replacements.push_piece(fresh)?;
            }
        }
        let checked = match super::write_claims::publication_operation(writes) {
            Ok(op) => {
                // All dynamic pieces have the same ticket. Fetch the positive
                // result once, even for a dispatch with many output pieces.
                let result = writes[0].lookup().map(|ticket| {
                    validation.ok_or("gpu_lookup_validation_unavailable")?.result(ticket)
                }).transpose();
                match result {
                    Ok(result) => VerifiedWrites::check(writes, |_| result.ok_or("lookup_pending")).map(|writes| (op, writes)),
                    Err(why) => Err(why),
                }
            }
            Err(why) => Err(why),
        };
        let error = match checked {
            Ok((op, verified)) => {
                let result = (|| {
                    let providers = self.arena.resource_providers()?;
                    let order = providers.order()?;
                    order.phase(op.batch).map_err(|stop| stop.0)?;
                    let mut cuts = Vec::new();
                    let mut edges = Vec::new();
                    {
                        let images = self.lock_images();
                        if self.maps_waiting() { return Err("resource_maps_pending"); }
                        images.0.with_aliases(&mut |aliases| {
                            for write in verified.pieces() {
                                let first = cuts.len();
                                aliases.cuts(write.store().region, &[write.backing()], &mut cuts)?;
                                aliases.cut_producers(&cuts[first..], &mut |writer| {
                                    let edge = (writer, write.declaration().usage);
                                    if !edges.contains(&edge) {
                                        edges.push(edge);
                                    }
                                    Ok(())
                                })?;
                            }
                            Ok(())
                        })?;
                    }
                    for (writer, usage) in edges {
                        if order.dependency(writer, Access::Gpu { op, usage }).map_err(|stop| stop.0)? != Dependency::Ready {
                            return Err("resource_cut_dependency_pending");
                        }
                    }
                    let mut images = self.lock_images();
                    if self.maps_waiting() { return Err("resource_maps_pending"); }
                    let mut current = Vec::new();
                    let generation = providers.cpu.generation();
                    images.0.with_aliases(&mut |aliases| {
                        for write in verified.pieces() {
                            let region = write.store().region;
                            let backing = write.backing();
                            if backing.mapping() != generation {
                                return Err("cpu_write_mapping_changed");
                            }
                            super::super::cpu_writes::revalidate_cpu_clip(
                                &*providers.cpu, WriteCursor { run: backing }, region.bytes,
                            )?;
                            aliases.cuts(region, &[backing], &mut current)?;
                        }
                        Ok(())
                    })?;
                    if current != cuts {
                        return Err("resource_version_changed");
                    }
                    let color = verified.pieces().iter().any(|write| write.declaration().usage == Use::Color);
                    if color && let super::StoredImages::Native(native) = &images.0 {
                        native.validate_recorded_color_replacements(op, verified.pieces())?;
                    }
                    let mut verified = Some(verified);
                    images.0.with_history(&mut |history| {
                        if self.maps_waiting() || providers.cpu.generation() != generation {
                            return Err("cpu_write_mapping_changed");
                        }
                        history.publish(verified.take().ok_or("publication_reentered")?, &cuts, ids)
                    })?;
                    if color && let super::StoredImages::Native(native) = &mut images.0 {
                        native.finish_recorded_color_replacements(op.at, Some((op, &ids[first_id..])))?;
                    }
                    Ok(())
                })();
                match result {
                    Ok(())
                        if writes.is_empty() && ids.len().checked_sub(first_id) == Some(count) =>
                    {
                        self.refresh_destinations(|at| {
                            at.queue == op.at.queue && at.seq < op.at.seq && at.submit <= op.at.submit
                        });
                        self.words.replace_recorded(replacements.iter().copied(), || {
                            crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire)
                        });
                        return Ok(op);
                    }
                    Ok(()) => "publication_incomplete",
                    Err(why) => why,
                }
            }
            Err(why) => why,
        };
        // Dynamic reservations installed protection at issue. Polling for a
        // result must not add another blocker on every pending read.
        if writes.iter().all(|write| write.lookup().is_some()) {
            return Err(error);
        }
        self.live_history(&mut |history| {
            for write in writes.iter().filter(|write| write.lookup().is_none()) {
                let intent = write.declaration();
                history.block(Blocker::Skipped {
                    at: intent.op.at,
                    region: intent.reach,
                    backing: write.backing().clip(intent.reach.bytes).ok(),
                    why: error,
                })?;
            }
            Ok(())
        })?;
        Err(error)
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn fixture_destination_proof() {
    use super::super::{
        compute::At,
        issue::seam::RangeMark,
        resource::{Descriptor, Storage},
    };
    use crate::mem::{BackingRun, DirectBacking};
    use rdna::analysis::{ResKind, Resource as ShaderResource};

    let mark = RangeMark {
        touched: 1,
        image: 1,
        cp: 1,
        map: 5,
        copies: 1,
    };
    let at = At {
        queue: 4,
        submit: 2,
        packet: 0x80,
        seq: 3,
    };
    let shader = ShaderResource {
        kind: ResKind::Global,
        dwords: Vec::new(),
        written: true,
        read: false,
        formatted: false,
        atomic: false,
        table: None,
        extent: None,
        proven_extent: Some(4),
        proven_index: 0,
        proven_voffset: 0,
        proven_soffset: 0,
        scalar: false,
    };
    let write = UnresolvedDestination {
        at,
        output: 1,
        descriptor: Some(Descriptor {
            program: 1,
            binding: 1,
            source: Arc::new(shader),
            words: Some(GuestRange {
                base: 0x1000,
                len: 8,
            }),
            captured: Arc::from([]),
            generation: 2,
            mark,
        }),
        reach: Destination::Unbounded,
        inputs: Arc::from([]),
        why: "unknown_writer",
    };
    let direct = |guest, physical| Backing {
        allocation: 3,
        mark,
        watch: 5,
        storage: Storage::Direct(BackingRun {
            guest,
            backing: DirectBacking {
                physical,
                len: 4,
                lifetime: 2,
                exposure: 1,
            },
            writer_protected: true,
        }),
    };
    let bytes = GuestRange {
        base: 0x2000,
        len: 4,
    };
    let store = direct(bytes.base, 0x4000);
    let alias = direct(0x3000, 0x4000);
    let disjoint = direct(0x5000, 0x6000);
    let resolved = |aliases: Arc<[Backing]>| Destination::Allocation {
        bounds: bytes,
        runs: Arc::from([store]),
        aliases,
    };
    assert_eq!(
        validate_resolution(&write, &resolved(Arc::from([alias])), 5),
        Ok(())
    );
    assert!(store.overlaps(alias).unwrap());
    assert!(!store.overlaps(disjoint).unwrap());
    assert_eq!(
        validate_resolution(&write, &resolved(Arc::from([disjoint])), 5),
        Err("resource_alias_unproven")
    );
    assert_eq!(
        validate_resolution(&write, &resolved(Arc::from([alias])), 6),
        Err("resource_stale_descriptor")
    );
    assert_eq!(
        validate_resolution(&write, &Destination::Unbounded, 5),
        Err("resource_destination_unbounded")
    );

    // The lane fixture supplies the same evidence shapes A exposes.
    // The production read decision must propagate possible destinations
    // and require a real byte version in both consumers.
    use super::super::resource::ResourceVersion;
    use ash::vk::{self, Handle};
    let access = |resource, backing| Region {
        resource,
        bytes: super::write_claims::backing_bytes(backing),
        rect: None,
        z: None,
        samples: None,
    };
    for resource in [
        Resource::Host,
        Resource::Buffer(BufRef {
            buffer: vk::Buffer::from_raw(1),
            offset: 0,
            len: 4,
        }),
    ] {
        let allow = access(resource, disjoint);
        let version = ResourceVersion {
            id: VersionId(1),
            region: allow,
            backing: disjoint,
            producer: Producer::Host { event: 1 },
            content: Content::Plain,
            origin: None,
        };
        let narrowed = Blocker::Possible(UnresolvedDestination {
            reach: resolved(Arc::from([alias])),
            ..write.clone()
        });
        let unresolved = Blocker::Possible(write.clone());
        assert!(read_piece(true, allow, Evidence::Version(&version), &[disjoint], true, false).is_ok());
        let overlap = access(resource, alias);
        assert_eq!(
            read_piece(true, overlap, Evidence::Blocked(&narrowed), &[alias], true, false).err().map(|e| e.why),
            Some("unknown_writer")
        );
        assert_eq!(
            read_piece(true, allow, Evidence::Blocked(&unresolved), &[disjoint], true, false).err().map(|e| e.why),
            Some("unknown_writer")
        );
        assert_eq!(
            read_piece(
                true,
                allow,
                Evidence::Missing("resource_missing_contents"),
                &[disjoint],
                true,
                false,
            )
            .err()
            .map(|e| e.why),
            Some("resource_missing_contents")
        );
    }
}

#[cfg(test)]
mod blocked_read_tests {
    use super::super::super::{
        compute::At,
        issue::seam::RangeMark,
        resource::{Batch, Descriptor, Storage, Timeline},
    };
    use super::*;
    use crate::mem::{BackingRun, DirectBacking};

    const MARK: RangeMark = RangeMark { touched: 1, image: 1, cp: 1, map: 5, copies: 1 };

    fn at(queue: u32, seq: u64) -> At {
        At { queue, submit: 1, packet: 0x1000 + seq, seq }
    }

    fn operation(at: At) -> Operation {
        Operation { at, batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0 }
    }

    fn backing(guest: u64) -> Backing {
        Backing {
            allocation: 3,
            mark: MARK,
            watch: 5,
            storage: Storage::Direct(BackingRun {
                guest,
                backing: DirectBacking { physical: guest + 0x10_0000, len: 16, lifetime: 2, exposure: 1 },
                writer_protected: true,
            }),
        }
    }

    fn host(base: u64) -> Region {
        Region { resource: Resource::Host, bytes: GuestRange { base, len: 4 }, rect: None, z: None, samples: None }
    }

    fn skipped(writer: At, region: Region, run: Backing, why: &'static str) -> Blocker {
        Blocker::Skipped { at: writer, region, backing: run.clip(region.bytes).ok(), why }
    }

    fn possible(writer: At) -> Blocker {
        Blocker::Possible(UnresolvedDestination {
            at: writer,
            output: 1,
            descriptor: None::<Descriptor>,
            reach: Destination::Unbounded,
            inputs: Arc::from([]),
            why: "unknown_writer",
        })
    }

    #[test]
    fn a_blocked_gpu_read_is_the_readers_refusal_and_names_the_blocking_writer() {
        let region = host(0x2000);
        let run = backing(0x2000);
        let writer = at(32, 7);
        let skipped_writer = skipped(writer, region, run, "image_unresolved");
        let unrun = |blocker: &Blocker, named| read_piece(true, region, Evidence::Blocked(blocker), &[run], false, named).err();
        // A GPU read of bytes: the reader's name, the writer's command. The writer's own verdict is not the reader's.
        assert_eq!(unrun(&skipped_writer, true), Some(Unread { why: "unrun_writer_read", blocker: Some(writer) }));
        assert_eq!(unrun(&possible(writer), true), Some(Unread { why: "unrun_writer_read", blocker: Some(writer) }));
        // Anything else keeps the writer's verdict and names nobody.
        assert_eq!(unrun(&skipped_writer, false), Some(Unread { why: "image_unresolved", blocker: None }));
        assert_eq!(unrun(&possible(writer), false), Some(Unread { why: "unknown_writer", blocker: None }));
        // No blocker and no version: the read is still before any write.
        let before = read_piece(true, region, Evidence::Missing("read_before_write"), &[run], false, true).err();
        assert_eq!(before, Some(Unread { why: "read_before_write", blocker: None }));
    }

    #[test]
    fn the_blocked_reader_is_noted_for_the_census_and_other_reads_are_not() {
        let blocked = host(0x2000);
        let (writer, reader) = (at(32, 7), at(32, 9));
        let run = backing(0x2000);
        let gpu = Access::Gpu { op: operation(reader), usage: Use::Read };
        let cpu = Access::CpuRead { slot: None };
        let blocker = skipped(writer, blocked, run, "image_unresolved");
        let noted = || super::super::refusal_census::take_noted_blocked_read();
        let _ = noted();

        // The walk of a GPU read stops at the blocked clip: its own refusal, then the note names the writer.
        let unread = read_piece(true, blocked, Evidence::Blocked(&blocker), &[run], false, true).err().expect("blocked");
        assert_eq!(unread.why, "unrun_writer_read");
        note_blocked(gpu, blocked, unread.blocker);
        assert_eq!(noted(), Some(((32, 9, 0x1009), 0x2000, (32, 7, 0x1007))));
        // The CPU read of the same bytes stops with the writer's own verdict, as before, and notes nobody.
        let unread = read_piece(true, blocked, Evidence::Blocked(&blocker), &[run], true, false).err().expect("blocked");
        assert_eq!(unread, Unread { why: "image_unresolved", blocker: None });
        note_blocked(cpu, blocked, unread.blocker);
        assert_eq!(noted(), None);
        // A read no writer blocks and no version covers: read_before_write for both, and no note.
        for access in [gpu, cpu] {
            let before = read_piece(true, host(0x2100), Evidence::Missing("read_before_write"), &[run], false, true).err().expect("before");
            assert_eq!(before.why, "read_before_write");
            note_blocked(access, host(0x2100), before.blocker);
            assert_eq!(noted(), None);
        }
    }
}
