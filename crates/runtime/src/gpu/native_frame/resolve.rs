//! The GPU descriptor resolver (GPU-data plan, step 7). A descriptor a shader of the frame wrote is never read by the CPU: the
//! command records a [`Job`] that names the descriptor words by the chain of pointers the program followed to reach them
//! (`Guest::chain`), and one engine kernel (`rdna::kernels::desc_resolve`, never in the store) follows the chain on the device,
//! before the command:
//! * through a copy of the arena's run table (`GpuArena::device_runs`, sent here with `vkCmdUpdateBuffer` when it changed),
//!   the twin of `RunTable::find`: a gap or a range that straddles two runs is `desc_gpu_unmapped`;
//! * a V# is decoded as `desc.rs` `Vsharp::decode` does, the range by ISA Table 35 per OOB_SELECT ([`buffer_record`] is the same
//!   rule on the CPU), and written to the command's resource info block and address entry;
//! * a T# or S# is looked up in the key table (C4, `bindless.rs`) by its exact words and purpose; the slot is taken only if the
//!   entry's binding is the stored program's (`desc_gpu_spec_differs` otherwise), a miss is `desc_gpu_image_unregistered` (a T#) or `desc_gpu_sampler_unregistered` (an S#), and an entry
//!   whose image is out of its descriptor's layout is `desc_gpu_layout`;
//! * a scalar load's data words are copied on the device into the command's SGPR block.
//! One dispatch resolves a batch: the jobs of every command whose descriptors no command recorded since the batch began can have
//! changed (see [`Resolver::joins`]). The job records are written by the CPU into a host-visible area, the dispatch is
//! indirect and reads its job count from the batch header, so a command recorded later joins the open batch by appending its
//! jobs: no dispatch, no barrier and no upload for it. A command's block is in host-visible memory too (the CPU wrote its
//! own words before the submit, the kernel writes the resolved ones at the batch's dispatch, so neither overwrites the other).
//! Every failure writes the null outcome (bindless slot 0, size 0) and appends one HOLE entry to the refusal ring. In a
//! replay a success appends a USE entry, which the walk checks after the frame's fence (`World::holes_after_fence`).
//!
//! Vulkan rules this relies on, from the Vulkan specification: a dispatch is recorded outside a rendering instance (the draw
//! lane ends its group first, as `close` does for dispatches); `vkCmdUpdateBuffer` needs `TRANSFER_DST` usage, a 4-byte aligned
//! offset and size, and at most 65536 bytes; a write is visible to a later read only through a memory dependency (the global
//! barriers below, `src` the writer's stage and access, `dst` the reader's); a buffer address is used only while the buffer
//! lives, so a run table buffer replaced by a larger one is kept until the frame is complete; "Host Write Ordering Guarantees":
//! a host write to coherent memory before `vkQueueSubmit` is visible to the device operations of that submit, so jobs and blocks
//! written while the command buffer is still being recorded are seen by a dispatch recorded earlier in it; `vkCmdDispatchIndirect`
//! reads its group counts from the buffer when the dispatch executes (the buffer needs `INDIRECT_BUFFER` usage).

use crate::gpu::native_frame::hostlife::vk_lost;
use super::issue::arena::{DevRun, DeviceRuns};
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk::ctx;
use ash::vk;
use rdna::translate::ring as rc;
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff, RowKey};
use std::sync::OnceLock;
use std::sync::Arc;
use super::compute::{At, GuestRange};
use super::issue::seam::{Arena, ImageStore};
use super::resource::{
    Access, Backing, BindingProof, Content, Dependency, Descriptor, DescriptorTables, Destination,
    DestinationResolver, Evidence, GeneratedInputs, IndirectRecord, Input, LookupValidation,
    Operation, Phase, Producer, QueueOrder, RecordedWrite, Region, Resource, Storage, TableVersion,
    UnresolvedDestination, VersionId, checked_end,
};
use super::issue::seam::{BufRef, Recorder, Use};

/// A proved resource use in an opt-in temporal observation. Keep the exact
/// version set even when the ledger splits an image across several pieces.
#[derive(Debug)]
pub(crate) struct TemporalResource {
    request: Region,
    reader: Operation,
    producer: Option<(Operation, u32)>,
    versions: Vec<VersionId>,
}

impl TemporalResource {
    /// The caller supplies the actual selected access, including the resolved
    /// descriptor's region and backing. A permit alone cannot name a view.
    #[allow(dead_code)] // Opt-in temporal observer wiring follows phase A.
    pub(crate) fn resolve(
        history: &dyn super::resource::ResourceHistory,
        order: &dyn QueueOrder,
        request: Region,
        runs: &[Backing],
        access: Access,
        permit: super::resource::PublicationPermit,
    ) -> Result<Self, &'static str> {
        let Access::Gpu { op: reader, .. } = access else {
            return Err("temporal_resource_requires_gpu_reader");
        };
        permit.check(reader)?;
        checked_end(request.bytes)?;
        let mut versions = Vec::new();
        let mut producer = None;
        history.inspect(request, runs, access, &mut |_, evidence| {
            let version = match evidence {
                Evidence::Version(version) => version,
                Evidence::Missing(why) => return Err(why),
                Evidence::Blocked(_) => return Err("temporal_resource_blocked"),
            };
            match version.content {
                Content::Pending { .. } => return Err("temporal_resource_pending"),
                Content::Unknown(why) => return Err(why),
                Content::Clear(_) | Content::Plain | Content::Native => {}
            }
            let writer = match &version.producer {
                Producer::Gpu { write, .. } => {
                    let declaration = write.declaration();
                    Some((declaration.op, declaration.output))
                }
                Producer::Host { .. } => None,
            };
            if let Some((writer, _)) = writer {
                match order.dependency(writer, access) {
                    Ok(Dependency::Ready) => {}
                    Ok(_) => return Err("temporal_resource_order_pending"),
                    Err(_) => return Err("temporal_resource_order_unproved"),
                }
            }
            if versions.is_empty() {
                producer = writer;
            } else if producer != writer {
                producer = None;
            }
            versions.push(version.id);
            Ok(())
        })?;
        if versions.is_empty() {
            return Err("temporal_resource_version_missing");
        }
        versions.sort_unstable_by_key(|id| id.0);
        versions.dedup();
        Ok(Self { request, reader, producer, versions })
    }

    pub(crate) fn region(&self) -> Region { self.request }

    pub(crate) fn reader(&self) -> Operation { self.reader }

    pub(crate) fn producer(&self) -> Option<(Operation, u32)> { self.producer }

    pub(crate) fn versions(&self) -> &[VersionId] { &self.versions }

    /// View handles may differ between storage and sampled bindings. Match
    /// the same incarnation, subresource, coverage and producer versions.
    pub(crate) fn same_image_contents(&self, other: &Self) -> bool {
        let Resource::Image { id, span, surface } = self.request.resource else { return false; };
        let Resource::Image { id: rhs, span: rhs_span, surface: rhs_surface } = other.request.resource else {
            return false;
        };
        id == rhs && span == rhs_span && surface.aspect == rhs_surface.aspect
            && surface.format == rhs_surface.format && surface.extent == rhs_surface.extent
            && self.request.rect == other.request.rect && self.request.z == other.request.z
            && self.request.samples == other.request.samples && self.versions == other.versions
    }

    #[cfg(test)]
    pub(super) fn fixture(request: Region, reader: Operation, producer: Option<(Operation, u32)>, versions: Vec<VersionId>) -> Self {
        Self { request, reader, producer, versions }
    }
}

/// The lookup callback supplies the completed result for this exact
/// occurrence. It must not reread the current value of a reused descriptor.
pub(super) struct ComputeDestinations<'a> {
    pub arena: &'a dyn Arena,
    pub images: &'a dyn ImageStore,
    /// Revalidate this input's exact producer, version, extent and backing
    /// against the authoritative history before using a completed result.
    pub verify_input: Option<&'a dyn Fn(&Input, Access) -> Result<(), &'static str>>,
    pub completed: Option<&'a dyn Fn(&UnresolvedDestination) -> Result<Descriptor, &'static str>>,
}

impl DestinationResolver for ComputeDestinations<'_> {
    fn classify(&self, _at: At, descriptor: &Descriptor) -> Result<Destination, &'static str> {
        use rdna::analysis::ResKind;
        if !descriptor.source.written || descriptor.generation == 0 {
            return Err("destination_descriptor_unproven");
        }
        let mark = self.arena.range_mark().ok_or("destination_mapping_unproven")?;
        if mark.map != descriptor.mark.map
            || descriptor.words.is_some_and(|r| self.arena.range_unchanged(r, descriptor.mark) != Some(true))
        {
            return Err("destination_descriptor_stale");
        }
        let (base, size) = match (descriptor.source.kind, descriptor.captured.as_ref()) {
            (ResKind::Buffer, words) if words.len() == 4 => {
                let (base, span) = super::ranges::store_buffer_span(&descriptor.source, words);
                (base, span?.map(|span| span.len))
            }
            (ResKind::Global, [lo, hi]) => {
                // Global pointer bias and alignment have already been resolved.
                (u64::from(*lo) | u64::from(*hi) << 32, super::compute::global_extent(&descriptor.source))
            }
            (ResKind::Image, words) if words.len() == 8 => {
                let words: &[u32; 8] = words.try_into().map_err(|_| "destination_descriptor_unproven")?;
                let bytes = super::images::texture_write_span(self.images, words)?;
                return self.buffer_or_allocation(bytes, false);
            }
            _ => return Ok(Destination::Unbounded),
        };
        let len = match size {
            Some(len) => len,
            None => match self.arena.pointer_extent(base, true) {
                Ok(len) => len,
                Err(_) => return Ok(Destination::Unbounded),
            },
        };
        self.buffer_or_allocation(GuestRange { base, len }, size.is_some())
    }

    fn resolve(&mut self, store: &UnresolvedDestination, reader: Access) -> Result<Destination, &'static str> {
        let original = store.descriptor.as_ref().ok_or(store.why)?;
        if store.inputs.is_empty() {
            return self.classify(store.at, original);
        }
        let order = self.arena.queue_order()?;
        let verify_input = self.verify_input.ok_or(store.why)?;
        for input in store.inputs.iter() {
            checked_end(input.bytes)?;
            let op = input.op.filter(|op| op.at == input.producer).ok_or(store.why)?;
            if !input.version.is_some_and(|id| id.0 > 0)
                || order.dependency(op, reader).map_err(|_| store.why)? != Dependency::Ready
                || order.phase(op.batch).map_err(|_| store.why)? != Phase::Completed
            {
                return Err(store.why);
            }
            verify_input(input, reader)?;
        }
        let descriptor = self.completed.ok_or(store.why)?(store)?;
        if descriptor.generation != original.generation || descriptor.mark != original.mark
            || descriptor.program != original.program || descriptor.binding != original.binding
            || descriptor.words != original.words || !Arc::ptr_eq(&descriptor.source, &original.source)
        {
            return Err("destination_descriptor_stale");
        }
        for input in store.inputs.iter() {
            verify_input(input, reader)?;
        }
        self.classify(store.at, &descriptor)
    }
}

impl ComputeDestinations<'_> {
    /// Range derivation can prove the bytes of a store without proving that
    /// the shader would overwrite them. Preserve both the original mapping
    /// and every virtual alias discovered in the same map generation.
    ///
    /// A failed snapshot is answered by `resident_answer`, name by name (n20rq item 2): a moved map is a retake, bytes of a partially
    /// resident texture's aperture that hold no memory are the device's value (the reach is the bound part), and every other name keeps
    /// `Unbounded` with the reason no PC way exists. A snapshot that fails while the game's map generation moves says nothing about the
    /// store (a PC engine re-reads a table that changed under it), so it is a retake whatever its name.
    pub(super) fn buffer_or_allocation(&self, bytes: GuestRange, exact: bool) -> Result<Destination, &'static str> {
        self.reach_with(bytes, exact, &direct_aliases)
    }

    /// `buffer_or_allocation` over `aliases_of`, the alias walk of the live map (`direct_aliases`; a test gives its own map). A store whose reach
    /// is several bound parts is `Unbounded` here, as `classify` (one destination) has always answered it: `reach_set` is the answer that keeps
    /// every part.
    fn reach_with(&self, bytes: GuestRange, exact: bool, aliases_of: &AliasWalk) -> Result<Destination, &'static str> {
        let mut set = self.reach_set_with(bytes, exact, aliases_of)?;
        Ok(if set.len() == 1 { set.remove(0) } else { Destination::Unbounded })
    }

    /// The destinations a store of `bytes` can reach, in address order (n20xq item 2). One destination is `buffer_or_allocation`'s own answer.
    /// A store into a partially resident texture's aperture whose resident bytes are several parts is one destination for each part
    /// (`Destination::Allocation` with that part's own runs and aliases), so the history blocks exactly those parts and not the device's
    /// value between them (`compute::store_blockers` makes one blocker of each). `Unbounded` stays a one-element set; every error is
    /// `buffer_or_allocation`'s (a retake, or `DEVICE_VALUE_STORE`: the store reaches nothing). Same cost as `buffer_or_allocation` plus one
    /// snapshot for each further part, on the refusal path only.
    pub(super) fn reach_set(&self, bytes: GuestRange, exact: bool) -> Result<Vec<Destination>, &'static str> {
        self.reach_set_with(bytes, exact, &direct_aliases)
    }

    /// `reach_set` over `aliases_of`, the alias walk of the live map (a test gives its own map).
    fn reach_set_with(&self, bytes: GuestRange, exact: bool, aliases_of: &AliasWalk) -> Result<Vec<Destination>, &'static str> {
        let first = map_clock();
        let buffer = if exact {
            self.arena.locate(bytes).ok().map(Resource::Buffer)
        } else {
            None
        };
        let reach = Region { resource: buffer.unwrap_or(Resource::Host), bytes, rect: None, z: None, samples: None };
        let runs = match resident_runs(self.arena, self.images, reach) {
            Ok(runs) => runs,
            Err(why) => return self.unresolved_set(bytes, why, map_clock() != first, aliases_of),
        };
        let Some(aliases) = aliases_of(self.arena, &runs) else {
            // The alias walk also says no when the live map is not the one the runs were captured under: the same moved map.
            if map_clock() != first || map_moved_under(self.arena, &runs) {
                return Err("cpu_write_mapping_changed");
            }
            return Ok(vec![Destination::Unbounded]);
        };
        Ok(vec![if buffer.is_some() {
            Destination::Exact { region: reach, runs: runs.into(), aliases: aliases.into() }
        } else {
            Destination::Allocation { bounds: bytes, runs: runs.into(), aliases: aliases.into() }
        }])
    }

    /// What a failed snapshot of `bytes` is: see `resident_answer`. `map_moved`: the map generation is not the one the attempt began with.
    /// Refusal path only.
    fn unresolved_set(
        &self, bytes: GuestRange, why: &'static str, map_moved: bool, aliases_of: &AliasWalk,
    ) -> Result<Vec<Destination>, &'static str> {
        if map_moved && !map_work_owed(why) {
            return Err("cpu_write_mapping_changed");
        }
        match resident_answer(why) {
            // The two names the retake takes as they are; a snapshot whose runs sit on two maps is a moved map by its own words.
            ResidentAnswer::Retake => Err(if why == "resource_map_changed" { "cpu_write_mapping_changed" } else { why }),
            ResidentAnswer::Bound => self.bound_destinations(bytes, aliases_of),
            // G487 carry (unit N22-KC2): bytes no mapping covers bound the store to the runs that exist (`carried_destinations`; strict and replay stores
            // keep `Unbounded`, the reason `resident_answer` gives).
            ResidentAnswer::Keep(_) if why == "arena_gap" => self.carried_destinations(bytes, aliases_of),
            ResidentAnswer::Keep(_) => Ok(vec![Destination::Unbounded]),
        }
    }

    /// The reach of a store whose bytes have a gap in the snapshot. Only bytes of a partially-resident-texture aperture that the image's own
    /// record says hold no memory (`AliasInvalidation::device_value`, the rule `AliasPlan::resident` itself applies: the arena's span alone
    /// is not enough) are the device's value: a read there gives a fixed value and a write is dropped, so the store reaches the bound parts
    /// only. Any other gap is memory the game never mapped: a GPU page fault on the PS5, which has no result to reproduce (`Unbounded`).
    /// Each bound part is its own destination with its own runs (`Destination` is one range whose runs cover every byte of it: a hole is not
    /// inside any part, so the history never meets an incomplete destination); no bound part is a store the device drops:
    /// `DEVICE_VALUE_STORE`, which the caller books no blocker for. More than `MAX_REACH_PARTS` parts stay `Unbounded` (a cost guard: each part
    /// is a snapshot and a blocker; `Unbounded` blocks every read, so it is never less safe).
    ///
    /// A store that carries (G487, unit N22-KC2: `ImageStore::color_load_carry`) is given the same parts for every hole of the snapshot, whether the image's
    /// record calls it the device's value or it is memory nothing maps: `carried_destinations`.
    fn bound_destinations(&self, bytes: GuestRange, aliases_of: &AliasWalk) -> Result<Vec<Destination>, &'static str> {
        if checked_end(bytes).is_err() {
            return Ok(vec![Destination::Unbounded]);
        }
        // G487 carry (unit N22-KC2): one rule for every hole of the snapshot, the device's value and the memory nothing maps alike (`carried_destinations`).
        if self.images.color_load_carry() {
            return self.carried_destinations(bytes, aliases_of);
        }
        if !self.arena.non_resident(bytes) {
            return Ok(vec![Destination::Unbounded]);
        }
        let spans = self.arena.non_resident_spans(bytes);
        let mut all_device = !spans.is_empty();
        for &(lo, hi) in &spans {
            let span = Region { resource: Resource::Host, bytes: GuestRange { base: lo, len: hi.saturating_sub(lo) }, rect: None, z: None, samples: None };
            let mut device = false;
            let asked = self.images.with_aliases(&mut |aliases| {
                device = aliases.device_value(self.arena, span)?;
                Ok(())
            });
            match asked {
                Ok(()) if device => {}
                Err(why) if map_work_owed(why) => return Err(why),
                _ => {
                    all_device = false;
                    break;
                }
            }
        }
        if !all_device {
            return Ok(vec![Destination::Unbounded]);
        }
        let parts = bound_parts(bytes, &spans);
        if parts.is_empty() {
            return Err(DEVICE_VALUE_STORE);
        }
        self.destinations_of_parts(&parts, aliases_of)
    }

    /// One destination for each of `parts` (each a range whose every byte has a run), with its own runs and aliases; more than `MAX_REACH_PARTS` of them stay
    /// `Unbounded` (a cost guard). Err: a retake, or `Unbounded` where a part's snapshot fails for another reason.
    fn destinations_of_parts(&self, parts: &[GuestRange], aliases_of: &AliasWalk) -> Result<Vec<Destination>, &'static str> {
        if parts.len() > MAX_REACH_PARTS {
            return Ok(vec![Destination::Unbounded]);
        }
        let mut set = Vec::with_capacity(parts.len());
        for part in parts {
            let reach = Region { resource: Resource::Host, bytes: *part, rect: None, z: None, samples: None };
            let runs = match resident_runs(self.arena, self.images, reach) {
                Ok(runs) => runs,
                Err(why) if map_work_owed(why) => return Err(why),
                Err(_) => return Ok(vec![Destination::Unbounded]),
            };
            let Some(aliases) = aliases_of(self.arena, &runs) else {
                return if map_moved_under(self.arena, &runs) { Err("cpu_write_mapping_changed") } else { Ok(vec![Destination::Unbounded]) };
            };
            set.push(Destination::Allocation { bounds: *part, runs: runs.into(), aliases: aliases.into() });
        }
        Ok(set)
    }

    /// The reach of a store over bytes no mapping holds and no image record calls the device's value, under G487 carry (unit N22-KC2; was `Unbounded`, and
    /// before it `arena_gap`: a PS5 page fault, which has no result to reproduce). On a PC the write lands in the memory that exists and nowhere else, so the
    /// store reaches the runs of the snapshot, one destination for each part (as for the device's value), and the history blocks exactly those parts. The hole
    /// itself is counted unproven where the snapshot took it (`AliasPlan::resident`: `note_gap_carried`, one count for the one snapshot). A store with
    /// no run at all reaches nothing (`DEVICE_VALUE_STORE`: dropped, no blocker, as a store of the device's value). A store that does not carry (a strict
    /// or replay store: `ImageStore::color_load_carry` false, the one carry fact of the store), a snapshot that fails again, a range with no hole in it
    /// and more than `MAX_REACH_PARTS` parts stay `Unbounded`, as before. Refusal path only: one more snapshot.
    fn carried_destinations(&self, bytes: GuestRange, aliases_of: &AliasWalk) -> Result<Vec<Destination>, &'static str> {
        if !self.images.color_load_carry() {
            return Ok(vec![Destination::Unbounded]);
        }
        let Ok(end) = checked_end(bytes) else { return Ok(vec![Destination::Unbounded]) };
        let reach = Region { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
        let mut pieces: Vec<(u64, u64)> = Vec::new();
        let asked = self.images.with_aliases(&mut |aliases| {
            pieces.clear();
            aliases.resident(self.arena, reach, &mut |piece, _| {
                pieces.push((piece.bytes.base, checked_end(piece.bytes)?));
                Ok(())
            })
        });
        match asked {
            Ok(()) => {}
            Err(why) if map_work_owed(why) => return Err(why),
            Err(_) => return Ok(vec![Destination::Unbounded]),
        }
        pieces.sort_unstable();
        let holes = hole_spans(bytes.base, end, &pieces);
        if holes.is_empty() {
            return Ok(vec![Destination::Unbounded]);
        }
        let parts = bound_parts(bytes, &holes);
        if parts.is_empty() {
            return Err(DEVICE_VALUE_STORE);
        }
        self.destinations_of_parts(&parts, aliases_of)
    }

    /// The destinations of a store that can reach any of `spans` (the memory of each image an image table names, sorted by base and
    /// joined where they touch: `merged_spans`), in span order, one `reach_set` for each span (n20xq item 3). A span that is the device's
    /// value reaches nothing and adds nothing. A span that cannot be bounded (a destination `Unbounded`, a gap no record calls the device's
    /// value) leaves the whole store unbounded: a store that may reach it cannot be bounded either. A retake is handed up as it is.
    pub(super) fn reach_spans(&self, spans: &[GuestRange]) -> Result<Vec<Destination>, &'static str> {
        self.reach_spans_with(spans, &direct_aliases)
    }

    /// `reach_spans` over `aliases_of`, the alias walk of the live map (a test gives its own map).
    fn reach_spans_with(&self, spans: &[GuestRange], aliases_of: &AliasWalk) -> Result<Vec<Destination>, &'static str> {
        if spans.len() > MAX_REACH_PARTS {
            return Ok(vec![Destination::Unbounded]);
        }
        let mut set = Vec::with_capacity(spans.len());
        for &span in spans {
            match self.reach_set_with(span, false, aliases_of) {
                Ok(parts) if parts.iter().any(|part| matches!(part, Destination::Unbounded)) => return Ok(vec![Destination::Unbounded]),
                Ok(parts) => set.extend(parts),
                Err(DEVICE_VALUE_STORE) => {}
                Err(why) => return Err(why),
            }
            if set.len() > MAX_REACH_PARTS {
                return Ok(vec![Destination::Unbounded]);
            }
        }
        Ok(set)
    }
}

/// `spans` sorted by base, empty ones dropped, and joined where one touches or overlaps the next (n20xq item 3): the memory a set of images
/// covers, as the fewest ranges. A wrapped extent is kept as the range it names so the reach refuses it by its own name. Pure.
pub(super) fn merged_spans(spans: &[GuestRange]) -> Vec<GuestRange> {
    let mut sorted: Vec<GuestRange> = spans.iter().copied().filter(|span| span.len != 0).collect();
    sorted.sort_unstable_by_key(|span| span.base);
    let mut merged: Vec<GuestRange> = Vec::with_capacity(sorted.len());
    for span in sorted {
        match merged.last_mut() {
            Some(last) if span.base <= last.base.saturating_add(last.len) => {
                let end = span.base.saturating_add(span.len).max(last.base.saturating_add(last.len));
                last.len = end - last.base;
            }
            _ => merged.push(span),
        }
    }
    merged
}

/// Most bound parts one store's reach is kept as (a cost guard: each part is a snapshot of the map and a blocker of the history). A store
/// of more parts is `Unbounded`, which blocks every read and is never less safe.
pub(super) const MAX_REACH_PARTS: usize = 256;

/// The alias walk of a snapshot's runs: `direct_aliases` over the live map.
type AliasWalk = dyn Fn(&dyn Arena, &[Backing]) -> Option<Vec<Backing>>;

/// `buffer_or_allocation` answers this (as the refusal) for a store whose whole reach is non-resident bytes of a partially resident
/// texture: the device drops it, so it reaches nothing and has no blocker (`compute::note_writes`). A constant, not a literal at an `Err`.
pub(super) const DEVICE_VALUE_STORE: &str = "store_device_value";

/// The spans of `[base, end)` that none of `pieces` (sorted `(start, end)` runs of one snapshot) covers, in address order: the holes of the snapshot. A piece
/// that reaches outside the range is cut to it. Pure.
pub(super) fn hole_spans(base: u64, end: u64, pieces: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut holes = Vec::new();
    let mut at = base;
    for &(lo, hi) in pieces {
        let (lo, hi) = (lo.max(base), hi.min(end));
        if lo >= hi {
            continue;
        }
        if lo > at {
            holes.push((at, lo));
        }
        at = at.max(hi);
    }
    if at < end {
        holes.push((at, end));
    }
    holes
}

/// The parts of `bytes` that lie in none of `spans` (sorted, disjoint byte spans, each cut to `bytes` or not), in address order.
pub(super) fn bound_parts(bytes: GuestRange, spans: &[(u64, u64)]) -> Vec<GuestRange> {
    let Ok(end) = checked_end(bytes) else { return Vec::new() };
    let mut parts = Vec::new();
    let mut at = bytes.base;
    for &(lo, hi) in spans {
        let (lo, hi) = (lo.max(bytes.base), hi.min(end));
        if lo >= hi {
            continue;
        }
        if lo > at {
            parts.push(GuestRange { base: at, len: lo - at });
        }
        at = at.max(hi);
    }
    if at < end {
        parts.push(GuestRange { base: at, len: end - at });
    }
    parts
}

/// What a failed `resident_runs` of a store's reach means (n20rq item 2). Every name the snapshot can fail with (`RESIDENT_ERRORS`, listed
/// from `resident_runs`, `AliasPlan::resident`, `history_resource_backing`, `cpu_writes::direct_cpu_clips` and `mem::cpu_write_views`) is
/// answered here; a name this table does not know is kept with its own reason, never a retake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // `Keep` carries the reason a name stays unbounded: read by the tests and by anyone asking why.
pub(super) enum ResidentAnswer {
    /// The map (or the map work) moved: apply the work and take the snapshot again (`compute::retake_until_stable`).
    Retake,
    /// A hole in the snapshot the image records call the device's value (blocks of a partially resident texture with no memory): the reach is
    /// the bound part (`bound_reach`).
    Bound,
    /// No PC way gives a bound for this: `Unbounded`, for this reason.
    Keep(&'static str),
}

/// Every name `resident_runs` can fail with for a byte or host reach (the reaches `buffer_or_allocation` asks about).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const RESIDENT_ERRORS: &[&str] = &[
    "cpu_write_mapping_changed", "resource_maps_pending", "resource_map_changed",
    "arena_gap", "resource_missing_backing",
    "resource_invalid_range", "resource_physical_overflow", "resource_alias_unproven",
    "resource_backing_mark_unavailable",
    "cpu_write_backing_unavailable", "cpu_write_multiple_runs", "cpu_writes_windows_unavailable",
];

pub(super) fn resident_answer(why: &str) -> ResidentAnswer {
    match why {
        // The game's map moved under the snapshot, the image store owes the map work of a change, or the runs of one snapshot sit on two
        // maps (the map moved between two of its runs).
        "cpu_write_mapping_changed" | "resource_maps_pending" | "resource_map_changed" => ResidentAnswer::Retake,
        // A byte with no run that `AliasPlan::resident` accepted as the device's value (a block of a partially resident texture holding no
        // memory) leaves a hole in the snapshot: `resource_missing_backing`. `bound_reach` checks it block by block.
        "resource_missing_backing" => ResidentAnswer::Bound,
        // A byte nothing maps, and no image record calls the device's value: a GPU page fault on the PS5, which has no result to reproduce.
        // Strict and replay stores only: they keep the name (a PS5 page fault has no result to reproduce there). A live store (carry) gets its gaps as
        // `resource_missing_backing` from the snapshot and, for this name too, bounds the store to the runs that exist (`carried_destinations`).
        "arena_gap" =>
            ResidentAnswer::Keep("bytes no mapping covers and no image record calls the device's value are a PS5 page fault: no result to reproduce (a live store carries them, bounding the store to the runs that exist)"),
        "resource_invalid_range" =>
            ResidentAnswer::Keep("a wrapped or empty extent is no address range; an empty store is dropped before a destination is asked"),
        "resource_physical_overflow" =>
            ResidentAnswer::Keep("a run whose physical end overflows contradicts the kernel's own map; no game value gives it"),
        "resource_alias_unproven" =>
            ResidentAnswer::Keep("runs of one snapshot overlap, which the kernel's disjoint map never gives; the engine's record is inconsistent"),
        "resource_backing_mark_unavailable" =>
            ResidentAnswer::Keep("the arena keeps no range mark (replay and test arenas); the live arena always has one"),
        "cpu_write_backing_unavailable" | "cpu_write_multiple_runs" | "cpu_writes_windows_unavailable" =>
            ResidentAnswer::Keep("the map did not move yet the capture of a run its own snapshot found failed; a moved map is a retake before this"),
        _ => ResidentAnswer::Keep("a name the table does not know: kept until its PC way is named"),
    }
}

/// The game's map as a count of map events: `mem::MAP_GEN` is bumped once for each event the kernel logs, which the change feed hands
/// to the image store (`images/sparse/feed.rs`, `host.rs` `PendingMaps`). Two readings of it differ by the events that happened between
/// them. In a test the clock is the thread's own (`clock_override`), 0 when none is set, so no test depends on another thread's map.
pub(super) fn map_clock() -> u64 {
    #[cfg(test)]
    {
        clock_override::now()
    }
    #[cfg(not(test))]
    {
        crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// The test clock of `map_clock`: set for one closure with `with`, 0 outside it.
#[cfg(test)]
pub(super) mod clock_override {
    use std::cell::RefCell;

    thread_local! {
        static CLOCK: RefCell<Option<Box<dyn FnMut() -> u64>>> = RefCell::new(None);
    }

    pub(in crate::gpu::native_frame) fn now() -> u64 {
        CLOCK.with(|clock| clock.borrow_mut().as_mut().map_or(0, |f| f()))
    }

    /// Runs `run` with `clock` as this thread's map clock; the previous clock comes back afterwards.
    pub(in crate::gpu::native_frame) fn with<R>(clock: impl FnMut() -> u64 + 'static, run: impl FnOnce() -> R) -> R {
        let before = CLOCK.with(|c| c.borrow_mut().replace(Box::new(clock)));
        let result = run();
        CLOCK.with(|c| *c.borrow_mut() = before);
        result
    }
}

/// The two answers that mean "the map work is not applied yet", not "this cannot be bounded": the game's map moved under the snapshot
/// (`cpu_write_mapping_changed`), and the image store holds map changes it has not taken (`resource_maps_pending`,
/// `LockedImages::with_aliases`). A caller that can apply the work (`ImageStore::map_work`) applies it and asks once more.
pub(super) fn map_work_owed(why: &str) -> bool {
    matches!(why, "cpu_write_mapping_changed" | "resource_maps_pending")
}

pub(super) fn resident_runs(arena: &dyn Arena, images: &dyn ImageStore, reach: Region) -> Result<Vec<Backing>, &'static str> {
    let end = checked_end(reach.bytes)?;
    let mut next = reach.bytes.base;
    let mut runs = Vec::new();
    let mut mapping = None;
    images.with_aliases(&mut |aliases| aliases.resident(arena, reach, &mut |piece, backing| {
        let end_piece = checked_end(piece.bytes)?;
        if piece.bytes.base != next || end_piece > end {
            return Err("resource_missing_backing");
        }
        if mapping.is_some_and(|map| map != backing.mark.map) {
            return Err("resource_map_changed");
        }
        mapping = Some(backing.mark.map);
        next = end_piece;
        runs.push(backing.clip(piece.bytes)?);
        Ok(())
    }))?;
    if next != end {
        return Err("resource_missing_backing");
    }
    Ok(runs)
}

/// Select the current image incarnation through A for every mip and layer
/// reached by the actual native view. Keep each selected receipt until
/// the dispatch retires, including receipts produced on earlier flips.
pub(super) fn pin_image_inputs(
    arena: &dyn Arena, images: &mut dyn ImageStore, consumer: Operation,
    inputs: &[(super::issue::seam::Surface, super::issue::seam::Span)],
) -> Result<bool, &'static str> {
    pin_selected_images(arena, images, consumer, inputs.iter().map(|&(surface, span)| {
        ImageInput { surface, span, depth_compare: false, expected: None }
    })).map(|pin| pin.zero)
}

pub(super) struct ImageInput<'a> {
    pub surface: super::issue::seam::Surface,
    pub span: super::issue::seam::Span,
    pub depth_compare: bool,
    pub expected: Option<&'a [VersionId]>,
}

pub(super) struct ImagePin {
    pub zero: bool,
    pub versions: Vec<VersionId>,
}

/// Pin the exact image views selected by binding. A consumer of frame
/// history supplies the receipts of its selected previous-frame output.
pub(super) fn pin_selected_images<'a>(
    arena: &dyn Arena, images: &mut dyn ImageStore, consumer: Operation,
    inputs: impl Iterator<Item = ImageInput<'a>>,
) -> Result<ImagePin, &'static str> {
    pin_selected_images_applying(arena, images, consumer, inputs, None)
}

/// `pin_selected_images` where the game's map can move under the pin. The map is read on other threads while a dispatch is recorded: a
/// region whose snapshot, check or revalidation finds the map moved is taken once more, and refused only if it moves again. A caller
/// with a recorder passes `map_work` (`|images| images.map_work(io)`), which first applies the map changes the feed left, so the second
/// snapshot meets images that follow the new map.
pub(super) fn pin_selected_images_applying<'a>(
    arena: &dyn Arena, images: &mut dyn ImageStore, consumer: Operation,
    inputs: impl Iterator<Item = ImageInput<'a>>,
    map_work: Option<&mut dyn FnMut(&mut dyn ImageStore)>,
) -> Result<ImagePin, &'static str> {
    pin_selected_images_inner(arena, images, consumer, inputs, map_work, false, &mut |_: Region, _: &'static str| {})
}

/// G487 carry mode: [`pin_selected_images_applying`] where a region whose pin fails by a carried name ([`carries`]: the history has no
/// proof for it) calls `on_unproven(region, why)` and goes on: no version is retained for it and no edge is made, and the pin's `zero`
/// is false. The command then reads the image as the engine holds it, in queue order. A cell the image's recorded layout cannot name
/// (`ranges::image_cell` answers `dispatch_image_cell_layout`: a layer or level past the image's own, a multisampled image, a thick
/// chain) is the same case: the read still binds the engine's image, only the history has no cell for it, so `on_unproven` gets the
/// whole plane of the image once for that input with the reason `dispatch_image_cell_layout`. An input the history has no image for at all
/// (`images::version::is_lookup_miss`: `resource_image_unknown`, `resource_view_changed`, `resource_image_layout_unknown`, answered by
/// `retained_identity` and `layout` before any image id exists) is reported once with a region-less note, `Region::bare(surface.base)`
/// (base and name; its `resource` names no image), pins nothing and makes `zero` false. Any other name returns `Err` as before,
/// and so does a span the caller built wrong (see [`span_malformed`]). With no error the answer equals `pin_selected_images_applying`'s.
#[cfg_attr(not(test), allow(dead_code))] // called by the draw and dispatch units (G487) when they merge
pub(super) fn pin_selected_images_carrying<'a>(
    arena: &dyn Arena, images: &mut dyn ImageStore, consumer: Operation,
    inputs: impl Iterator<Item = ImageInput<'a>>,
    map_work: Option<&mut dyn FnMut(&mut dyn ImageStore)>,
    on_unproven: &mut dyn FnMut(Region, &'static str),
) -> Result<ImagePin, &'static str> {
    pin_selected_images_inner(arena, images, consumer, inputs, map_work, true, on_unproven)
}

/// A span a pin cannot be made for because the caller built it wrong: it names another base than its surface, its levels run backwards, or
/// it names no layer. Every caller builds its span from the surface's own base, the T# view's level range (`images::view_range`, whose last
/// level is never below its first: `effective_mips` takes `last.max(first)`; `LevelReach::levels` returns `hi.max(lo)`) and its layer
/// range (`images::texture_layers`, whose count is at least 1), or from the target's registers (`color_pass`, `draw/reads.rs`): no value
/// the game sends reaches this answer. It stays an error in carry mode.
fn span_malformed(surface_base: u64, span: &super::issue::seam::Span) -> bool {
    span.base != surface_base || span.lo > span.hi || span.count == 0
}

/// One cell of a span in carry mode. `Ok(Some(region))`: pin it. `Ok(None)`: the image's recorded layout has no cell for it
/// (`dispatch_image_cell_layout`) and `carry` is on, so the read goes on unpinned and is reported. Any other answer is the error, as before.
fn carried_cell(cell: Result<Region, &'static str>, carry: bool) -> Result<Option<Region>, &'static str> {
    match cell {
        Ok(region) => Ok(Some(region)),
        Err("dispatch_image_cell_layout") if carry => Ok(None),
        Err(why) => Err(why),
    }
}

/// One region's pin answer in carry mode. `Ok(Some(pin))`: pinned. `Ok(None)`: it failed by a carried name and `note` (the caller's
/// `on_unproven`) took it. Any other failure, or any failure with `carry` off, is the error.
///
/// A region whose writer the engine did not run (a refused or skipped command, or an unbounded blocker) fails here by the reader's own
/// name, never the writer's verdict (G487 unit N21-VB, `live/visibility.rs` `read_piece`): `read_before_write` for an image,
/// `unrun_writer_read` for bytes. Both are in [`carries`], so the read goes on, tainted. The writer stays the blocker the census books. A
/// writer's own verdict (`image_unresolved`, `unknown_writer` ...) is not a carried name and is never needed here.
fn carried_pin(
    pinned: Result<ImagePin, &'static str>, region: Region, carry: bool, note: &mut dyn FnMut(Region, &'static str),
) -> Result<Option<ImagePin>, &'static str> {
    match pinned {
        Ok(pin) => Ok(Some(pin)),
        Err(why) if carry && carries(why) => {
            note(region, why);
            Ok(None)
        }
        Err(why) => Err(why),
    }
}

/// Pin every region, one after the other (`pin_one`), joining their versions. A region that is carried (`carried_pin`) adds no version and
/// makes `zero` false. `zero` starts as the caller's.
fn pin_each<'a>(
    regions: Vec<(Region, bool, Option<&'a [VersionId]>)>, mut zero: bool,
    mut pin_one: impl FnMut(Region, bool, Option<&'a [VersionId]>) -> Result<ImagePin, &'static str>,
    carry: bool, note: &mut dyn FnMut(Region, &'static str),
) -> Result<ImagePin, &'static str> {
    let mut ids = Vec::new();
    for (region, depth_compare, expected) in regions {
        match carried_pin(pin_one(region, depth_compare, expected), region, carry, &mut *note)? {
            Some(pinned) => {
                zero &= pinned.zero;
                ids.extend(pinned.versions);
            }
            None => zero = false,
        }
    }
    ids.sort_unstable_by_key(|id| id.0);
    ids.dedup();
    Ok(ImagePin { zero, versions: ids })
}

/// The names of 2.1 of the proof-rule plan (G487): a proof the history, the visibility check or the image store could not give. A command
/// whose input fails by one of these runs on the inputs as they stand in queue order, and the name is counted as unproven. Every
/// other name keeps today's answer (a refusal is a B name: nothing to build the command from, or a device limit). A name that meets a
/// site and is not here is a skip: the lane that meets it reports it so it can be added. The wrappers `image_unresolved` and
/// `buffer_unresolved` are not here (their class is the inner name's), nor the waits (`wait_*`, which already carry on), nor
/// the CPU-read names (`cpu_read_of_unrun_output`, `readback_*`, the live wrapper's). A GPU read that an unrun writer blocks is named by the
/// reader (`unrun_writer_read` for bytes, `read_before_write` for an image: `live/visibility.rs` `read_piece`), so the wrappers never reach
/// this list from a blocked read; the writer keeps its own verdict and stays the blocker.
#[cfg_attr(not(test), allow(dead_code))] // called by the draw and dispatch units (G487) when they merge
pub(super) fn carries(why: &str) -> bool {
    matches!(why,
        // The writer was skipped: the bytes are what memory holds.
        "unrun_writer_read" | "indirect_args_unrun_writer" | "index_unrun_writer"
        // No version or no proof of the contents.
        | "read_before_write" | "image_contents_unproven" | "color_attachment_load_unproven" | "texture_view_unfilled"
        | "image_guest_read_before_registered" | "desc_not_proven"
        // Map bookkeeping behind or moved (the retake rule ran first).
        | "resource_maps_pending" | "cpu_write_mapping_changed" | "resource_map_changed" | "resource_image_identity_changed"
        // Aliasing and backing at a history pin (a binding site keeps `resource_missing_backing` as B, in its own file).
        | "resource_alias_unproven" | "resource_missing_backing"
        // History answers about versions.
        | "resource_writer_after_reader" | "resource_resolve_pending" | "resource_contents_pending" | "resource_bytes_unavailable"
        | "resource_incomplete_contents" | "resource_missing_contents" | "resource_image_contents_unproven"
        | "resource_history_version_changed" | "resource_history_version_missing"
        // No version, or a writer the game did not order before the read.
        | "dispatch_image_input_missing" | "dispatch_image_input_pending" | "dispatch_resource_input_pending"
        // The colour-load pin: the load's writer is not ordered before it (the same class as `dispatch_image_input_pending`).
        | "draw_attachment_input_pending"
        // The CPU wrote since; a CP label not ordered before the read; an append read.
        | "cpu_write_clip_changed" | "cpu_write_history_expired" | "gpu_read_of_pending_cp_effect" | "dispatch_append_read_unproven"
        // Narrowing of a blocker's reach.
        | "resource_stale_descriptor" | "resource_descriptor_unproven" | "resource_destination_unbounded"
        // A copy that ran: the destination holds the source's bytes.
        | "cp_copy_source_dependency_pending" | "cp_copy_of_unrun_source"
        // The command ran; its readers run as is. Sequencing inside one call.
        | "resource_cut_dependency_pending" | "resource_version_changed" | "publication_incomplete"
        | "compute_comparison_input_changed" | "write_recording_changed"
        // Frame-start metadata not taken, and the proof that a fill still holds ended: the keys are taken again from memory.
        | "texture_dcc" | "target_dcc" | "target_htile" | "target_stencil"
        | "texture_dcc_meta_device_written" | "texture_dcc_meta_writer_unknown" | "texture_dcc_clear_unproven" | "texture_dcc_fill_partial"
        | "dcc_carried_fill_stale" | "dcc_carried_fill_cpu_writable" | "dcc_carried_fill_backing_unknown"
        | "resource_clear_fill_changed" | "resource_metadata_coverage_unproven" | "target_dcc_comp_to_single"
        // A parked tail: take the bytes again.
        | "parked_tail_unproven" | "parked_tail_event" | "parked_tail_import_alias" | "parked_tail_cpu_writable"
        | "parked_tail_backing_unknown"
        // Bytes a skipped writer owes.
        | "depth_restore_source_owed" | "remap_source_owed" | "pre_draw_copy_owed"
        // The draw was accepted and recorded nothing, or it runs as a device-ranged writer.
        | "draw_no_call_unproven" | "draw_lookup_outputs_unproven"
        // The PS5 scans out what the display memory holds.
        | "present_display_unproven" | "present_not_written"
        // The history has no image, view or layout to pin (G487, unit NA): the report names no image (`Region::bare`), the command runs
        // on the view the descriptor states and the bytes the game's memory holds.
        | "resource_image_unknown" | "resource_view_changed" | "resource_image_layout_unknown"
    )
}

/// What the history says of one input's surface (G487, unit NA): the image and its layout, or, in carry mode, the name of the lookup that
/// failed before an image id existed.
enum Looked<'h> {
    Found(super::resource::ImageId, &'h super::resource::ImageLayout),
    /// `ResourceHistory::retained_identity` or `layout` failed by a name of `is_lookup_miss` and `carry` is on: the history has no image
    /// (or not this view, or no layout of the aspect) to pin, so there is no id to build a `Region` from. The command still binds the
    /// view the descriptor states (the `Surface`), as the image store made it; only the history's proof is missing.
    Bare(&'static str),
}

/// The history's image and layout for `surface`. With `carry` off, or for any other answer, the error is the history's, as it was
/// before this unit. With `carry` on, a miss of `is_lookup_miss` is `Looked::Bare(name)`, not an error.
fn look_up<'h>(
    history: &'h dyn super::resource::ResourceHistory, surface: super::issue::seam::Surface, carry: bool,
) -> Result<Looked<'h>, &'static str> {
    let id = match history.retained_identity(surface) {
        Ok(id) => id,
        Err(why) if carry && super::resource::is_lookup_miss(why) => return Ok(Looked::Bare(why)),
        Err(why) => return Err(why),
    };
    match history.layout(id, surface.aspect) {
        Ok(layout) => Ok(Looked::Found(id, layout)),
        Err(why) if carry && super::resource::is_lookup_miss(why) => Ok(Looked::Bare(why)),
        Err(why) => Err(why),
    }
}

/// The cells every input reads, from the history's layouts: each cell with the input's `depth_compare` and `expected` goes to `regions`.
/// In carry mode an input the history cannot name (`Looked::Bare`) and an input whose layout has no cell for the view (`carried_cell`)
/// go to `unfit` with their reason, and the walk goes on with the next input. Not in carry mode every such input is the error.
fn select_regions<'a>(
    history: &dyn super::resource::ResourceHistory, inputs: &[ImageInput<'a>], carry: bool,
    regions: &mut Vec<(Region, bool, Option<&'a [VersionId]>)>, unfit: &mut Vec<(Region, &'static str)>,
) -> Result<(), &'static str> {
    for input in inputs {
        let ImageInput { surface, span, depth_compare, expected } = *input;
        if span_malformed(surface.base, &span) {
            return Err("dispatch_image_cell_layout");
        }
        let (id, layout) = match look_up(history, surface, carry)? {
            Looked::Found(id, layout) => (id, layout),
            Looked::Bare(why) => {
                unfit.push((Region::bare(surface.base), why));
                continue;
            }
        };
        let mut reported = false;
        for mip in span.lo..=span.hi {
            for layer in span.first..span.first.checked_add(span.count).ok_or("dispatch_image_cell_layout")? {
                match carried_cell(super::ranges::image_cell(id, layout, surface, mip, layer), carry)? {
                    Some(region) => regions.push((region, depth_compare, expected)),
                    None if !reported => {
                        reported = true;
                        unfit.push((
                            Region { resource: Resource::Image { id, surface, span }, bytes: layout.plane, rect: None, z: None, samples: None },
                            "dispatch_image_cell_layout",
                        ));
                    }
                    None => {}
                }
            }
        }
    }
    Ok(())
}

/// The shared body of the pins. `carry` false is `pin_selected_images_applying` exactly (`on_unproven` is never called); true is carry mode
/// ([`pin_selected_images_carrying`]).
fn pin_selected_images_inner<'a>(
    arena: &dyn Arena, images: &mut dyn ImageStore, consumer: Operation,
    inputs: impl Iterator<Item = ImageInput<'a>>,
    mut map_work: Option<&mut dyn FnMut(&mut dyn ImageStore)>,
    carry: bool, on_unproven: &mut dyn FnMut(Region, &'static str),
) -> Result<ImagePin, &'static str> {
    let mut regions = Vec::new();
    // Inputs a carrying pin has no cell for (see `carried_cell`), and inputs the history has no image for (see `Looked::Bare`): reported
    // once each, in input order, the first with the whole plane of the image, the second with the surface's base and no image.
    let mut unfit: Vec<(Region, &'static str)> = Vec::new();
    // The store callback can only be called after collecting the iterator.
    let inputs: Vec<_> = inputs.collect();
    images.with_history(&mut |history| select_regions(&*history, &inputs, carry, &mut regions, &mut unfit))?;
    arena.queue_order()?;
    let zero = !regions.is_empty() && unfit.is_empty();
    for (region, why) in unfit {
        on_unproven(region, why);
    }
    let has_apply = map_work.is_some();
    pin_each(regions, zero, |region, depth_compare, expected| {
        // A region whose snapshot, check or revalidation meets a moved map is taken again after the map work, until the map holds still
        // for one whole attempt (`compute::retake_until_stable`: each retake past the first is owed to a new map event). Map work
        // the store still owes (`resource_maps_pending`) is the same retake, but only where there is a recorder to apply it.
        let mut state = (&mut *images, map_work.as_deref_mut());
        let (pinned, _) = super::compute::retake_until_stable(
            "pin_image_region", &mut state,
            |state| pin_image_region(arena, &mut *state.0, consumer, region, depth_compare, expected),
            |state| {
                if let Some(apply) = state.1.as_deref_mut() {
                    apply(&mut *state.0);
                }
            },
            |why| why == "cpu_write_mapping_changed" || (has_apply && why == "resource_maps_pending"),
            map_clock,
        );
        pinned
    }, carry, on_unproven)
}

/// One image cell: its backing, the visibility check, the versions that are its newest contents, their order against the consumer,
/// and their retention on the consumer's batch.
fn pin_image_region(
    arena: &dyn Arena, images: &mut dyn ImageStore, consumer: Operation,
    region: Region, depth_compare: bool, expected: Option<&[VersionId]>,
) -> Result<ImagePin, &'static str> {
    let order = arena.queue_order()?;
    let access = Access::Gpu { op: consumer, usage: Use::Read };
    let mut zero = true;
    let mut ids = Vec::new();
    let runs = resident_runs(arena, images, region)?;
    check_dispatch_input(arena, consumer, region, &runs).map_err(|why| {
        if why == "dispatch_resource_input_pending" { "dispatch_image_input_pending" } else { why }
    })?;
    let mut versions = Vec::new();
    let mut collect = |piece, version: &super::resource::ResourceVersion| {
        if expected.is_some_and(|ids| !ids.contains(&version.id)) {
            return Err("resource_history_version_changed");
        }
        use super::resource::ClearValue;
        zero &= match (version.content, region.resource) {
            (Content::Clear(ClearValue::Depth(bits)), Resource::Image { surface, .. }) =>
                surface.aspect == vk::ImageAspectFlags::DEPTH && f32::from_bits(bits) == 0.0,
            (Content::Clear(ClearValue::Color { format, words }), Resource::Image { surface, .. }) =>
                format == vk::Format::R32_SFLOAT && surface.format == format
                    && f32::from_bits(words[0]) == 0.0,
            _ => false,
        };
        let producer = match &version.producer {
            Producer::Gpu { write, .. } => Some(write.declaration().op),
            Producer::Host { .. } => None,
        };
        versions.push((piece, version.id, producer));
        Ok(())
    };
    images.with_history(&mut |history| {
        if depth_compare {
            super::compute::compare::require_depth_contents(history, region, &runs, consumer, &mut collect)
        } else {
            history.inspect_image(region, &runs, access, expected, &mut collect)
        }
    })?;
    if versions.is_empty() {
        return Err("dispatch_image_input_missing");
    }
    for &(_, _, producer) in &versions {
        if let Some(writer) = producer
            && order.dependency(writer, access).map_err(|stop| stop.0)? != Dependency::Ready
        {
            return Err("dispatch_image_input_pending");
        }
    }
    images.with_history(&mut |history| {
        for &(piece, id, _) in &versions {
            for backing in argument_backings(piece.bytes, &runs)? {
                let bytes = backing_bytes(backing);
                history.revalidate(id, Region { bytes, ..piece }, backing, access)?;
                #[cfg(test)]
                super::resource::fixtures::joined::proof::observe(|| {
                    super::resource::fixtures::joined::proof::Event::Pinned {
                        reader: consumer, usage: Use::Read, region: Region { bytes, ..piece }, version: id, backing,
                    }
                });
            }
            history.retain(id, consumer.batch)?;
            ids.push(id);
        }
        Ok(())
    })?;
    Ok(ImagePin { zero, versions: ids })
}

/// Visibility uses the captured physical runs for the read, checks the
/// queue edge, revalidates the chosen receipts and retains them on this batch.
pub(super) fn check_dispatch_input(
    arena: &dyn Arena, consumer: Operation, region: Region, runs: &[Backing],
) -> Result<(), &'static str> {
    let access = Access::Gpu { op: consumer, usage: Use::Read };
    if arena.visibility()?.check(access, region, runs)? != Dependency::Ready {
        return Err("dispatch_resource_input_pending");
    }
    Ok(())
}

pub(super) fn pin_buffer_input(
    arena: &dyn Arena, images: &dyn ImageStore, consumer: Operation,
    bytes: GuestRange, buffer: BufRef,
) -> Result<(), &'static str> {
    if buffer.len < bytes.len || buffer.offset.checked_add(bytes.len).is_none() {
        return Err("resource_missing_backing");
    }
    let region = Region { resource: Resource::Buffer(buffer), bytes, rect: None, z: None, samples: None };
    let attempt = || {
        let runs = resident_runs(arena, images, region)?;
        check_dispatch_input(arena, consumer, region, &runs)
    };
    // The check meets a map that moved since the snapshot: take the snapshot again, once for each new map event (there is no recorder here
    // to apply map work, so the retake only follows the map).
    super::compute::retake_until_stable(
        "pin_buffer_input", &mut (), |_| attempt(), |_| {}, |why| why == "cpu_write_mapping_changed", map_clock,
    ).0
}

/// The recorder side of an owned-run upload (the PC way to give a GPU read the bytes the CPU wrote into memory the device does not read in
/// place). A caller that holds the command being recorded builds one and passes it to `pin_buffer_input_with` / `pin_copy_source_with`;
/// a caller with none uses `pin_buffer_input` / `pin_copy_source`, which keep their refusal.
pub(super) trait RunUploader {
    /// A CP effect (a RELEASE_MEM label, a stamp, a deferred word) of any queue is still to be written over `start..end` and this
    /// read is not ordered after it (`Spine::gpu_read_hits_cp_effect` for the recording slot). Such bytes stay a dependency: the
    /// value does not exist yet, so memory cannot speak for it.
    fn cp_pending(&self, start: u64, end: u64) -> bool;
    /// Whether the memory holds what `write` wrote (the device wrote the game's own window in place), so a completed write of it gives
    /// way to the CPU's later bytes (`live/visibility.rs` `in_place`). Only asked for a clip the device reads in place; an owned run
    /// never gives way a GPU version (the device's copy holds bytes memory does not). The default says no.
    fn in_place(&self, _write: &RecordedWrite) -> bool {
        false
    }
    /// Stage `bytes` (kept until the batch that reads them is done) and record vkCmdCopyBuffer of them into `dst` on the command being
    /// recorded, after declaring the transfer write (`Recorder::buffer_use`, which records any barrier the earlier uses need).
    fn copy_into(&mut self, rec: &mut dyn Recorder, dst: BufRef, bytes: &[u8]) -> Result<(), &'static str>;
}

/// The Vulkan `RunUploader`: the bytes go into the lane's staging ring (`StagingRing`, a host-visible buffer made once and reused by
/// every frame of the lane), then one vkCmdCopyBuffer into the destination buffer on `cb`. A copy the ring cannot take (larger
/// than the ring, or the ring is full for this frame) gets a one-off buffer that the ring frees when the frame is complete. Vulkan,
/// vkCmdCopyBuffer: the destination needs `TRANSFER_DST` usage and the region must lie inside both buffers; the copy is ordered
/// against other uses by the barrier `Recorder::buffer_use(.., TransferDst)` records. The CPU writes the staging bytes before the
/// submit that reads them (host writes made before vkQueueSubmit are visible to it, and the memory is coherent), and the ring starts
/// over only when the frame that read them is complete (`Resolver::reset`).
#[allow(dead_code)] // Built by the dispatch and draw recorders in part B (compute.rs, draw/color_pass.rs).
pub(super) struct StagedCopy<'a> {
    /// The command buffer the read being pinned is recorded into.
    pub cb: vk::CommandBuffer,
    pub cp_pending: &'a dyn Fn(u64, u64) -> bool,
    pub in_place: &'a dyn Fn(&RecordedWrite) -> bool,
    /// The lane's ring (`Resolver::staging`): one for each frame slot, because each slot has its own resolver.
    pub ring: &'a mut StagingRing,
}

impl RunUploader for StagedCopy<'_> {
    fn cp_pending(&self, start: u64, end: u64) -> bool {
        (self.cp_pending)(start, end)
    }

    fn in_place(&self, write: &RecordedWrite) -> bool {
        (self.in_place)(write)
    }

    fn copy_into(&mut self, rec: &mut dyn Recorder, dst: BufRef, bytes: &[u8]) -> Result<(), &'static str> {
        let size = bytes.len() as u64;
        if size == 0 {
            return Ok(());
        }
        if dst.len < size || dst.offset.checked_add(size).is_none() {
            return Err("resource_missing_backing");
        }
        rec.buffer_use(dst, Use::TransferDst);
        if let Some(why) = rec.failed() {
            return Err(why);
        }
        if rec.cmd() != self.cb {
            return Err("cp_recording_changed");
        }
        let (staging, at, ptr) = self.ring.place(size)?;
        // SAFETY: `place` returned a mapping of at least `size` bytes that nothing else uses until the frame is complete, and `bytes`
        // does not overlap it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        let copy = [vk::BufferCopy { src_offset: at, dst_offset: dst.offset, size }];
        // SAFETY: `cb` is the open command buffer of the recorder (checked above); both buffers live until the frame is complete.
        unsafe { ctx().device.cmd_copy_buffer(self.cb, staging, dst.buffer, &copy) };
        Ok(())
    }
}

/// Bytes a staging ring aims at: 8 MiB, the size of the lane's ring of indirect arguments (`ARGS_RING_BYTES`).
const STAGING_RING_TARGET: u64 = 8 << 20;
/// A ring smaller than this is not made: every copy then takes a one-off buffer (a device that offers so little host memory).
const STAGING_RING_MIN: u64 = 256 << 10;
/// The ring takes at most one in this many bytes of the smallest host-visible heap.
const STAGING_RING_HEAP_SHARE: u64 = 64;

/// The size of a staging ring for a device, from what the device reports (`mem_props`, `limits`) and nothing else: the target, at
/// most `1/STAGING_RING_HEAP_SHARE` of the smallest heap a host-visible, coherent memory type lives in, cut down to a multiple of the
/// device's optimal copy offset alignment (and 16). Zero when the result is under `STAGING_RING_MIN` or the device has no such
/// memory type: the lane then has no ring and every copy takes a one-off buffer.
pub(super) fn staging_ring_bytes(mem: &vk::PhysicalDeviceMemoryProperties, limits: &vk::PhysicalDeviceLimits) -> u64 {
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let heap = mem.memory_types[..(mem.memory_type_count as usize).min(mem.memory_types.len())]
        .iter()
        .filter(|t| t.property_flags.contains(want) && t.heap_index < mem.memory_heap_count)
        .map(|t| mem.memory_heaps[t.heap_index as usize].size)
        .min();
    let Some(heap) = heap else { return 0 };
    let align = limits.optimal_buffer_copy_offset_alignment.max(16).next_power_of_two();
    let bytes = STAGING_RING_TARGET.min(heap / STAGING_RING_HEAP_SHARE) / align * align;
    if bytes < STAGING_RING_MIN { 0 } else { bytes }
}

/// The ring's bookkeeping, with no device: a circular allocator over `capacity` bytes. Offsets grow without bound (`head` is where the
/// next allocation starts, `tail` is the oldest byte still in use) and the place of an allocation is its offset modulo the capacity;
/// an allocation never straddles the end (the bytes up to the end are skipped, and count as used until reclaimed). Every allocation
/// carries the serial of the batch that reads it, and `retire_through(serial)` gives back what batches up to that serial used, in
/// order. With nothing in use the ring starts over at zero.
#[derive(Default, Debug)]
pub(super) struct RingState {
    capacity: u64,
    head: u64,
    tail: u64,
    /// Per serial, where its first allocation starts and the offset just past its last one, oldest first.
    live: std::collections::VecDeque<(u64, u64, u64)>,
}

impl RingState {
    pub(super) fn new(capacity: u64) -> RingState {
        RingState { capacity, ..RingState::default() }
    }

    /// A place of `size` bytes, starting at a multiple of `align` (a power of two) inside the ring, for `serial`, or None when `size`
    /// is zero or over the capacity, or the ring has no room left until something is retired. A serial lower than the last one given
    /// counts as the last. Returns the place's byte offset in the ring.
    pub(super) fn alloc(&mut self, size: u64, align: u64, serial: u64) -> Option<u64> {
        if size == 0 || size > self.capacity || !align.is_power_of_two() {
            return None;
        }
        let lap = self.head - self.head % self.capacity;
        let aligned = (self.head % self.capacity).checked_next_multiple_of(align)?;
        // A place that would straddle the end starts the next lap.
        let (base, at) = if aligned.checked_add(size)? > self.capacity { (lap.checked_add(self.capacity)?, 0) } else { (lap, aligned) };
        let start = base.checked_add(at)?;
        let end = start.checked_add(size)?;
        if end - self.tail > self.capacity {
            return None;
        }
        self.head = end;
        match self.live.back_mut() {
            Some((s, _, e)) if *s >= serial => *e = end,
            _ => self.live.push_back((serial, start, end)),
        }
        Some(at)
    }

    /// Gives back everything used by batches up to and including `serial`.
    pub(super) fn retire_through(&mut self, serial: u64) {
        while self.live.front().is_some_and(|l| l.0 <= serial) {
            self.live.pop_front();
        }
        if let Some(&(_, start, _)) = self.live.front() {
            self.tail = start;
        } else {
            self.head = 0;
            self.tail = 0;
        }
    }

    #[cfg(test)]
    pub(super) fn used(&self) -> u64 {
        self.head - self.tail
    }
}

/// One lane's staging ring for uploads of bytes the CPU wrote (`StagedCopy`): one host-visible, coherent `TRANSFER_SRC` buffer made at
/// the first copy, sized from the device (`staging_ring_bytes`) and kept for the life of the lane. A resolver exists for each frame slot
/// of a lane, so there is one ring for each slot. The slot's frame is complete before `reset`, and only then are its places reused.
/// A copy larger than the ring, or one that finds the ring full for this frame, takes a one-off buffer, freed at the next `reset`. So a
/// buffer the CPU rewrites each frame costs a ring write and a copy, and no allocation.
#[derive(Default)]
pub(super) struct StagingRing {
    buffer: Option<(Buf, Mapped)>,
    state: RingState,
    /// Tried once: a lane whose ring could not be made (or whose device offers too little) does not try again.
    tried: bool,
    /// The frame's serial; every place of one frame carries it.
    serial: u64,
    one_off: Vec<Buf>,
}

impl StagingRing {
    /// A host-visible place of `size` bytes: (buffer, byte offset, mapped address of the place).
    fn place(&mut self, size: u64) -> Result<(vk::Buffer, u64, *mut u8), &'static str> {
        if !self.tried {
            self.tried = true;
            let c = ctx();
            let bytes = staging_ring_bytes(&c.mem_props, &c.limits);
            if bytes != 0 {
                match c.host_buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC) {
                    Ok((b, m, p)) => {
                        self.buffer = Some(((b, m, 0), Mapped(p)));
                        self.state = RingState::new(bytes);
                    }
                    Err(e) => crate::warn!("native resolve: staging ring {bytes} bytes: {e}"),
                }
            }
        }
        if let Some(((buffer, _, _), mapped)) = &self.buffer {
            if let Some(at) = self.state.alloc(size, 16, self.serial) {
                // SAFETY: `at + size` lies inside the mapping (`alloc` keeps a place inside the capacity).
                return Ok((*buffer, at, unsafe { mapped.0.add(at as usize) }));
            }
        }
        let (b, m, p) = ctx().host_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
            crate::warn!("native resolve: owned upload staging {size} bytes: {e}");
            super::images::name::IMAGE_UPLOAD
        })?;
        self.one_off.push((b, m, 0));
        Ok((b, 0, p))
    }

    /// The frame that read the places is complete: they are free again, and the one-off buffers are freed.
    pub(super) fn reset(&mut self) {
        self.state.retire_through(self.serial);
        self.serial += 1;
        for b in self.one_off.drain(..) {
            free(b);
        }
    }
}

impl Drop for StagingRing {
    fn drop(&mut self) {
        for b in self.one_off.drain(..) {
            free(b);
        }
        if let Some((b, _)) = self.buffer.take() {
            free(b);
        }
    }
}

/// The refusals of a clip that memory can answer: nothing wrote it, or the CPU wrote since the version's own capture, or the write
/// watch lost the history of that capture (the same three names `live/visibility.rs` `host_answerable` takes).
pub(super) fn cpu_bytes_answer(why: &str) -> bool {
    matches!(why, "read_before_write" | "cpu_write_clip_changed" | "cpu_write_history_expired")
}

/// The owned-run upload. For each clip of `region` the history answers with a reason memory can answer (`cpu_bytes_answer`), where the
/// bytes are the CPU's alone: no recorded GPU write of the arena covers them (`Arena::gpu_written`), no CP effect of any queue is
/// pending over them (`RunUploader::cp_pending`), and the history accepts a Host version there (`History::host_write_fits`, asked
/// before anything is recorded, so the device is never written for a version the history would refuse). An owned run's clip (the
/// device reads the engine's allocation, not memory) is then read from the arena, staged and copied into its place of the region's
/// buffer, in queue order, on the command being recorded; a clip the device reads in place (Direct, in a read that also has an owned
/// run) needs no copy. Every adopted clip becomes a Host version numbered by its run's own capture (`History::host_write_over`), so a
/// later CPU write of it is a change the history sees and the next read uploads again. Returns how many clips were taken.
///
/// An owned clip never takes a GPU version's place: `replaces` says no for it, because the device's copy holds bytes memory does not,
/// and memory written by the CPU in part cannot say which. Those clips keep their refusal.
///
/// Cost: nothing unless a read was refused for one of the three reasons. Then per candidate clip one history query, the guards, one
/// read of its bytes from the arena, one staging buffer of that size and one copy, paid once per CPU write of the bytes.
fn upload_cpu_bytes(
    arena: &dyn Arena, images: &mut dyn ImageStore, rec: &mut dyn Recorder, up: &mut dyn RunUploader,
    consumer: Operation, region: Region, runs: &[Backing],
) -> Result<usize, &'static str> {
    let Resource::Buffer(buffer) = region.resource else { return Ok(0) };
    if !runs.iter().any(|run| matches!(run.storage, Storage::Owned { .. })) {
        // Every run is the game's own memory: the device reads it in place, and `Providers::check` takes the CPU's bytes itself.
        return Ok(0);
    }
    let access = Access::Gpu { op: consumer, usage: Use::Read };
    let mut found: Vec<(GuestRange, Backing)> = Vec::new();
    images.with_history(&mut |history| {
        found.clear();
        history.inspect(region, runs, access, &mut |clip, evidence| {
            if let Evidence::Missing(why) = evidence
                && cpu_bytes_answer(why)
            {
                let run = runs.iter().find_map(|run| run.clip(clip.bytes).ok()).ok_or("resource_missing_backing")?;
                found.push((clip.bytes, run));
            }
            Ok(())
        })
    })?;
    found.retain(|&(bytes, _)| !arena.gpu_written(bytes) && !up.cp_pending(bytes.base, bytes.base.saturating_add(bytes.len)));
    let host = |bytes| Region { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
    let owned = |run: &Backing| matches!(run.storage, Storage::Owned { .. });
    let mut fits = Vec::new();
    {
        let up = &*up;
        images.with_history(&mut |history| {
            fits.clear();
            for &(bytes, run) in &found {
                let said = if owned(&run) {
                    history.host_write_fits(host(bytes), run, run.watch, &[], &|_| false)
                } else {
                    history.host_write_fits(host(bytes), run, run.watch, &[], &|write| up.in_place(write))
                };
                if said.is_ok() {
                    fits.push((bytes, run));
                }
            }
            Ok(())
        })?;
    }
    let mut taken = Vec::new();
    for (bytes, run) in fits {
        if owned(&run) {
            let (Some(skip), Ok(len)) = (bytes.base.checked_sub(region.bytes.base), usize::try_from(bytes.len)) else { continue };
            let Some(offset) = buffer.offset.checked_add(skip) else { continue };
            let mut data = Vec::new();
            if data.try_reserve_exact(len).is_err() {
                continue;
            }
            data.resize(len, 0);
            // The run was captured before this read: a CPU write after the capture is newer than the version's event and is seen later.
            if arena.read(bytes, &mut data).is_err() {
                continue;
            }
            up.copy_into(rec, BufRef { buffer: buffer.buffer, offset, len: bytes.len }, &data)?;
        }
        taken.push((bytes, run));
    }
    if taken.is_empty() {
        return Ok(0);
    }
    let mut adopted = 0;
    {
        let up = &*up;
        images.with_history(&mut |history| {
            adopted = 0;
            for &(bytes, run) in &taken {
                let done = if owned(&run) {
                    history.host_write_over(host(bytes), run, run.watch, &[], &|_| false)
                } else {
                    history.host_write_over(host(bytes), run, run.watch, &[], &|write| up.in_place(write))
                };
                if done.is_ok() {
                    adopted += 1;
                }
            }
            Ok(())
        })?;
    }
    Ok(adopted)
}

/// `pin_buffer_input` for a caller that holds the command being recorded: where the pin is refused only because the CPU's bytes have no
/// version and the device reads an engine-owned copy of them, the bytes are staged and copied into that copy (`upload_cpu_bytes`), and the
/// pin is taken once more. With nothing to upload, or any other refusal, the answer is the refusal `pin_buffer_input` gave.
#[allow(dead_code)] // Called by the dispatch recorder in part B (compute.rs).
pub(super) fn pin_buffer_input_with(
    arena: &dyn Arena, images: &mut dyn ImageStore, rec: &mut dyn Recorder, up: &mut dyn RunUploader,
    consumer: Operation, bytes: GuestRange, buffer: BufRef,
) -> Result<(), &'static str> {
    let why = match pin_buffer_input(arena, &*images, consumer, bytes, buffer) {
        Err(why) if cpu_bytes_answer(why) => why,
        done => return done,
    };
    let region = Region { resource: Resource::Buffer(buffer), bytes, rect: None, z: None, samples: None };
    let Ok(runs) = resident_runs(arena, &*images, region) else { return Err(why) };
    if upload_cpu_bytes(arena, images, rec, up, consumer, region, &runs)? == 0 {
        return Err(why);
    }
    pin_buffer_input(arena, &*images, consumer, bytes, buffer)
}

/// The compute scalar route keeps its existing admission rule.
pub(super) fn guarded_scalar_input(
    cx: &mut Ctx<'_>, job: &Job, reader: Operation,
) -> Result<Input, &'static str> {
    if job.kind != Kind::Load {
        return Err("lookup_input_unproven");
    }
    pin_guard_source(cx, guard_source(job)?, reader)
}

/// Only read fixed clips whose complete contents can be ordered and retained
/// before the GPU runs. When a GPU word determines the next address, the
/// address cannot be proved by the CPU's current contents of that word.
pub(super) fn guard_source(job: &Job) -> Result<GuestRange, &'static str> {
    match (job.kind, job.words.as_slice()) {
        (Kind::Load, [Src::Chain(chain)]) if chain.ops.is_empty() => {
            let bytes = GuestRange {
                base: chain.base.checked_add(u64::from(job.load_off)).ok_or("lookup_input_unproven")?,
                len: u64::from(job.out2) * 4,
            };
            checked_end(bytes)?;
            if !bytes.base.is_multiple_of(4) {
                return Err("lookup_input_unproven");
            }
            Ok(bytes)
        }
        (Kind::Image | Kind::Sampler, words) => {
            let mut addresses = [0; 8];
            let mut count = 0;
            if words.len() != if job.kind == Kind::Image { 8 } else { 4 } {
                return Err("lookup_input_unproven");
            }
            for word in words {
                let Src::Chain(chain) = word else { continue };
                let [op] = chain.ops.as_slice() else { return Err("lookup_input_unproven") };
                let (offset, aligned) = match *op {
                    Op::Deref32(offset) => (offset, false),
                    Op::AlignedDeref32(offset) => (offset, true),
                    _ => return Err("lookup_input_unproven"),
                };
                let mut address = chain.base.checked_add(u64::from(offset)).ok_or("lookup_input_unproven")?;
                if aligned { address &= !3; }
                if !address.is_multiple_of(4) { return Err("lookup_input_unproven"); }
                addresses[count] = address;
                count += 1;
            }
            let addresses = &mut addresses[..count];
            addresses.sort_unstable();
            let &base = addresses.first().ok_or("lookup_input_unproven")?;
            let mut end = base;
            for &address in addresses.iter() {
                if address > end { return Err("lookup_input_unproven"); }
                end = address.checked_add(4).ok_or("lookup_input_unproven")?;
            }
            Ok(GuestRange { base, len: end - base })
        }
        _ => Err("lookup_input_unproven"),
    }
}

pub(super) fn pin_guard_source(
    cx: &mut Ctx<'_>, bytes: GuestRange, reader: Operation,
) -> Result<Input, &'static str> {
    let buffer = cx.io.arena.locate(bytes)?;
    let region = Region { resource: Resource::Buffer(buffer), bytes, rect: None, z: None, samples: None };
    let runs = resident_runs(cx.io.arena, cx.images, region)?;
    check_dispatch_input(cx.io.arena, reader, region, &runs)?;
    let access = Access::Gpu { op: reader, usage: Use::Read };
    let mut input = None;
    let mut next = bytes.base;
    cx.images.with_history(&mut |history| history.inspect(region, &runs, access,
        &mut |piece, evidence| {
            let Evidence::Version(version) = evidence else { return Err("lookup_input_unproven") };
            let Producer::Gpu { write, .. } = &version.producer else { return Err("lookup_input_unproven") };
            let end = checked_end(piece.bytes)?;
            let origin = (write.declaration().op, version.id);
            if piece.bytes.base != next || end > checked_end(bytes)?
                || !matches!(version.content, Content::Plain | Content::Clear(super::resource::ClearValue::Fill(_)))
                || input.is_some_and(|old| old != origin)
            {
                return Err("lookup_input_unproven");
            }
            next = end;
            input = Some(origin);
            Ok(())
        }))?;
    if next != checked_end(bytes)? { return Err("lookup_input_unproven"); }
    let (producer, version) = input.ok_or("lookup_input_unproven")?;
    if cx.io.arena.queue_order()?.dependency(producer, access).map_err(|stop| stop.0)? != Dependency::Ready {
        return Err("lookup_dependency_pending");
    }
    cx.images.with_history(&mut |history| {
        for &run in &runs {
            let bytes = backing_bytes(run);
            history.revalidate(version, Region { bytes, ..region }, run, access)?;
        }
        history.retain(version, reader.batch)
    })?;
    Ok(Input { producer: producer.at, bytes, op: Some(producer), version: Some(version) })
}

#[test]
fn w3_reduction_buffer_versions_and_missing_initializer() {
    use super::issue::seam::RangeMark;
    use super::resource::{Batch, Coverage, RecordedWrite, Store, Timeline, VerifiedWrites, WriteDeclaration};
    use ash::vk::Handle;
    use crate::mem::{BackingRun, DirectBacking};

    let mut images = super::images::NativeImages::<super::images::NoDiag>::new();
    let op = |seq| Operation {
        at: At { queue: 0, submit: 1, packet: seq * 4, seq },
        batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0,
    };
    let region = |index: u64| Region {
        resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(1), offset: 4 * index, len: 4 }),
        bytes: GuestRange { base: 0x1000 + 4 * index, len: 4 }, rect: None, z: None, samples: None,
    };
    let backing = |region: Region| Backing {
        allocation: 1,
        storage: Storage::Direct(BackingRun {
            guest: region.bytes.base,
            backing: DirectBacking { physical: region.bytes.base + 0x1000, len: 4, lifetime: 1, exposure: 0 },
            writer_protected: true,
        }),
        mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 1 },
        watch: 1,
    };
    let history = images.resource_history();
    let publish = |history: &mut dyn super::resource::ResourceHistory, seq, region, initializes| {
        let (load, overwrite) = if initializes { (Coverage::None, Coverage::Whole) } else { (Coverage::Whole, Coverage::None) };
        let declaration = WriteDeclaration { op: op(seq), output: 0, usage: Use::Write, reach: region, load, overwrite };
        let store = Store { region, overwrite, content: Content::Plain, origin: None };
        let mut pieces = vec![RecordedWrite::fixture(declaration, backing(region), store)];
        let mut ids = Vec::new();
        history.publish(VerifiedWrites::check(&mut pieces, |_| Err("unexpected_lookup"))?, &[], &mut ids)?;
        ids.first().copied().ok_or("missing_reduction_result")
    };
    let (first, second) = (region(0), region(1));
    assert_eq!(publish(history, 1, first, false), Err("publication_previous_contents_unproven"));
    let first_id = publish(history, 2, first, true).unwrap();
    let second_id = publish(history, 3, second, true).unwrap();
    let old_read = Access::Gpu { op: op(4), usage: Use::Read };
    assert_eq!(history.revalidate(first_id, first, backing(first), old_read).unwrap().id, first_id);
    history.retain(first_id, op(4).batch).unwrap();
    let updated = publish(history, 5, first, false).unwrap();
    let next_read = Access::Gpu { op: op(6), usage: Use::Read };
    assert_eq!(history.revalidate(updated, first, backing(first), next_read).unwrap().id, updated);
    assert_eq!(history.revalidate(second_id, second, backing(second), next_read).unwrap().id, second_id);
    assert_eq!(history.revalidate(first_id, first, backing(first), next_read).err(), Some("resource_version_changed"));
}

/// A map that moves between the snapshot and the visibility check is taken once more; a second move refuses, and so does every other
/// refusal at once (nothing else is retried).
#[test]
fn n18u5_a_buffer_pin_takes_one_more_snapshot_when_the_map_moved() {
    use std::cell::Cell;
    use super::issue::seam::RangeMark;
    use super::resource::{Batch, Destination, Timeline, UnresolvedDestination, Visibility};
    use ash::vk::Handle;

    struct Gate { fail: Cell<u32>, why: &'static str, checks: Cell<u32> }
    impl Visibility for Gate {
        fn check(&self, _: Access, _: Region, _: &[Backing]) -> Result<Dependency, &'static str> {
            self.checks.set(self.checks.get() + 1);
            match self.fail.get() {
                0 => Ok(Dependency::Ready),
                n => { self.fail.set(n - 1); Err(self.why) }
            }
        }
        fn narrow(&self, _: &UnresolvedDestination, _: Destination) -> Result<(), &'static str> { Err("resource_visibility_unavailable") }
        fn indirect(&self, _: Operation, _: GuestRange, _: &[Backing]) -> Result<BufRef, &'static str> { Err("resource_visibility_unavailable") }
    }
    struct Gated(Gate);
    impl Arena for Gated {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("resource_visibility_unavailable") }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err("resource_visibility_unavailable") }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn visibility(&self) -> Result<&dyn Visibility, &'static str> { Ok(&self.0) }
    }
    struct Snapshots(Cell<u32>);
    impl ImageStore for Snapshots {
        fn texture(&mut self, _: &mut super::issue::seam::Io<'_>, _: &[u32; 8], _: bool) -> Result<super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn color_target(&mut self, _: &mut super::issue::seam::Io<'_>, _: &super::regs::Regs, _: u32) -> Result<super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn depth_target(&mut self, _: &mut super::issue::seam::Io<'_>, _: &super::regs::Regs) -> Result<super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn sampler(&mut self, _: &[u32; 4]) -> Result<vk::Sampler, &'static str> { Err("resource_visibility_unavailable") }
        fn written(&self, _: u64) -> Option<super::issue::seam::Surface> { None }
        fn with_aliases(&self, visit: &mut dyn FnMut(&dyn super::resource::AliasInvalidation) -> Result<(), &'static str>) -> Result<(), &'static str> {
            self.0.set(self.0.get() + 1);
            let bytes = GuestRange { base: 0x1000, len: 16 };
            let run = Backing {
                allocation: 1, storage: Storage::Owned { bytes, offset: 0, lifetime: 1 },
                mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 }, watch: 0,
            };
            let backing = |_: &dyn Arena, _: Region| Ok(vec![run]);
            let versions = |_, _: &mut dyn FnMut(&super::resource::ResourceVersion) -> Result<(), &'static str>| Ok(());
            let plan = super::images::NativeImages::<super::images::NoDiag>::alias_plan(&backing, &versions);
            visit(&plan)
        }
    }
    let consumer = Operation {
        at: At { queue: 0, submit: 1, packet: 4, seq: 1 },
        batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0,
    };
    let bytes = GuestRange { base: 0x1000, len: 16 };
    let buffer = BufRef { buffer: vk::Buffer::from_raw(1), offset: 0, len: 16 };
    let run = |fail, why| {
        let arena = Gated(Gate { fail: Cell::new(fail), why, checks: Cell::new(0) });
        let images = Snapshots(Cell::new(0));
        let result = pin_buffer_input(&arena, &images, consumer, bytes, buffer);
        (result, arena.0.checks.get(), images.0.get())
    };
    // Control: a map that did not move takes one snapshot and one check.
    assert_eq!(run(0, "cpu_write_mapping_changed"), (Ok(()), 1, 1));
    // The map moved once: the second snapshot and check pass.
    assert_eq!(run(1, "cpu_write_mapping_changed"), (Ok(()), 2, 2));
    // The map moved again: refused after exactly one more snapshot.
    assert_eq!(run(2, "cpu_write_mapping_changed"), (Err("cpu_write_mapping_changed"), 2, 2));
    // Any other refusal is not retried.
    assert_eq!(run(1, "dispatch_resource_input_pending"), (Err("dispatch_resource_input_pending"), 1, 1));
}

/// Capture a copy source before issuing the copy. The compact receipt
/// requires one source version for the full range.
pub(super) fn pin_copy_source(
    cx: &mut Ctx<'_>, consumer: Operation, bytes: GuestRange, buffer: BufRef,
) -> Result<VersionId, &'static str> {
    pin_copy_source_with(cx, None, consumer, bytes, buffer)
}

/// `pin_copy_source` for a caller that may hold the command being recorded: with `up` a copy source the CPU wrote into memory the device
/// reads as an engine-owned copy is uploaded first (`upload_cpu_bytes`), as `pin_buffer_input_with` does; with None the old refusal stays.
pub(super) fn pin_copy_source_with(
    cx: &mut Ctx<'_>, mut up: Option<&mut dyn RunUploader>, consumer: Operation, bytes: GuestRange, buffer: BufRef,
) -> Result<VersionId, &'static str> {
    let region = Region { resource: Resource::Buffer(buffer), bytes, rect: None, z: None, samples: None };
    let access = Access::Gpu { op: consumer, usage: Use::Read };
    let arena = cx.io.arena;
    let mut runs = resident_runs(arena, &*cx.images, region)?;
    let mut checked = arena.visibility()?.check(access, region, &runs);
    if let (Err(why), Some(up)) = (checked, up.as_deref_mut())
        && cpu_bytes_answer(why)
        && upload_cpu_bytes(arena, &mut *cx.images, &mut *cx.io.rec, up, consumer, region, &runs)? > 0
    {
        runs = resident_runs(arena, &*cx.images, region)?;
        checked = arena.visibility()?.check(access, region, &runs);
    }
    if checked? != Dependency::Ready {
        return Err("descriptor_copy_unordered");
    }
    let mut source = None;
    cx.images.with_history(&mut |history| {
        history.inspect(region, &runs, access, &mut |_, evidence| {
            let Evidence::Version(v) = evidence else { return Err("descriptor_copy_receipt_missing"); };
            if !matches!(v.content, Content::Plain | Content::Clear(super::resource::ClearValue::Fill(_)))
                || source.is_some_and(|id| id != v.id) {
                return Err("descriptor_copy_receipt_missing");
            }
            source = Some(v.id);
            Ok(())
        })?;
        let id = source.ok_or("descriptor_copy_receipt_missing")?;
        for &backing in &runs {
            history.revalidate(id, Region { bytes: backing_bytes(backing), ..region }, backing, access)?;
        }
        history.retain(id, consumer.batch)
    })?;
    source.ok_or("descriptor_copy_receipt_missing")
}

/// Whether the live game map is no longer the one `runs` were captured under (a run's map mark, or the arena's own mark, differs from a
/// fresh snapshot). Asked only after `direct_aliases` said no; a store whose aliases do not line up is not this.
fn map_moved_under(arena: &dyn Arena, runs: &[Backing]) -> bool {
    if runs.is_empty() {
        return false;
    }
    let (map, _) = super::ptrext::live_map_snapshot();
    runs.iter().any(|run| run.mark.map != map) || arena.range_mark().is_some_and(|mark| mark.map != map)
}

/// Why `direct_aliases` said no for these runs, by name (refusal path only: the probe of an unbounded store names it).
#[cold]
pub(super) fn alias_walk_case(arena: &dyn Arena, runs: &[Backing]) -> &'static str {
    if map_moved_under(arena, runs) {
        return "map_moved";
    }
    let direct = runs.iter().any(|run| matches!(run.storage, Storage::Direct(_)));
    let owned = runs.iter().any(|run| matches!(run.storage, Storage::Owned { .. }));
    match (direct, owned) {
        (true, true) => "alias_walk_mixed",
        (true, false) => "alias_walk_direct",
        (false, true) => "alias_walk_owned",
        (false, false) => "alias_walk_empty",
    }
}

fn direct_aliases(arena: &dyn Arena, runs: &[Backing]) -> Option<Vec<Backing>> {
    let (map, maps) = super::ptrext::live_map_snapshot();
    aliases_in_map(arena, runs, map, &maps)
}

/// `direct_aliases` for the map snapshot `(map, maps)`. A Direct run is walked against every other Direct mapping of its physical
/// bytes, and every run of those mappings is an alias of it, whatever its lifetime or exposure (n20rq item 4): a view that differs in
/// lifetime or exposure can still meet the bytes, and a PC engine tracks aliased memory conservatively (a write through any view
/// invalidates every view that can meet the bytes; a read waits on every writer of any such view), it never gives up on the store. The
/// history already orders by physical bytes, so the alias runs only widen what the destination blocks. An Owned run is the engine's own
/// allocation, which has exactly one view (`mem::resource_backing_aliases`): it has no alias, and its reach is its run. Both are held
/// to the map they were captured under, so a moved map is a retake (`map_moved_under`) for either kind. None only for a moved map, an
/// address that overflows, or an arena with no mark.
fn aliases_in_map(arena: &dyn Arena, runs: &[Backing], map: u64, maps: &[crate::mem::MapRec]) -> Option<Vec<Backing>> {
    use crate::mem::{BackingRun, VmaKind, direct_backing_runs};
    let mut aliases = Vec::new();
    for &source in runs {
        if source.mark.map != map {
            return None;
        }
        let Storage::Direct(BackingRun { guest, backing, .. }) = source.storage else { continue };
        let end = backing.physical.checked_add(backing.len)?;
        for row in maps.iter().filter(|row| row.kind == VmaKind::Direct.code()) {
            let lo = backing.physical.max(row.phys);
            let hi = end.min(row.phys.checked_add(row.size)?);
            if lo >= hi {
                continue;
            }
            let base = row.start.checked_add(lo - row.phys)?;
            if base == guest.checked_add(lo - backing.physical)? {
                continue;
            }
            let limit = base.checked_add(hi - lo)?;
            aliases.extend(view_aliases(source, &direct_backing_runs(map, &[(base, limit)])?));
        }
    }
    (arena.range_mark()?.map == map).then_some(aliases)
}

/// The aliases one other mapping of a Direct run's physical bytes gives: every run `found` in it, carried with the source's own mark and
/// watch. A run whose lifetime or exposure differs from the source's is kept: it shares the physical bytes, so a write through one
/// reaches the other (the history cuts and blocks by physical bytes, and a changed lifetime on shared bytes invalidates the old claim).
pub(super) fn view_aliases(source: Backing, found: &[crate::mem::BackingRun]) -> Vec<Backing> {
    found.iter().map(|&run| Backing { storage: Storage::Direct(run), ..source }).collect()
}

/// Small snapshots from one A inspection. J can check queue dependencies
/// after the history guard is released.
#[derive(Clone, Copy)]
pub(super) struct GeneratedPiece {
    pub bytes: GuestRange,
    pub version: VersionId,
    pub producer: Option<Operation>,
    pub copied_from: Option<VersionId>,
}

pub(super) struct ComputeGeneratedInputs<'a> {
    pub order: &'a dyn QueueOrder,
    pub pieces: &'a [GeneratedPiece],
}

/// Called with the exact versions selected for the consuming recording.
/// Progress or a split invalidates the selection and requires reacquiring
/// the bindings. A pending change list is never a publication proof.
pub(super) fn guard_bindings(
    consumer: Operation,
    inputs: &[Input],
    bindings: &[(super::bindless::Key, TableVersion)],
    order: &dyn QueueOrder,
    tables: &mut dyn DescriptorTables,
    validation: &mut dyn LookupValidation,
) -> Result<BindingProof, &'static str> {
    let access = Access::Gpu { op: consumer, usage: Use::Read };
    if consumer.batch.value == 0 {
        return Err("lookup_invalid_consumer");
    }
    for input in inputs {
        let op = input.op.filter(|op| op.at == input.producer && op.batch.value != 0)
            .ok_or("lookup_input_unproven")?;
        if input.version.is_none() {
            return Err("lookup_input_unproven");
        }
        if order.dependency(op, access).map_err(|stop| stop.0)? != Dependency::Ready {
            return Err("lookup_dependency_pending");
        }
    }
    for &(_, version) in bindings {
        if version.generation == 0 || version.owner.batch.value == 0
            || version.dependency(access, order).map_err(|stop| stop.0)? != Dependency::Ready
        {
            return Err("lookup_table_dependency_pending");
        }
    }
    let mut versions = Vec::with_capacity(bindings.len());
    for &(key, version) in bindings {
        tables.pin(key, version, consumer.batch)?;
        versions.push(version);
    }
    let ticket = validation.guard(consumer, inputs, &versions)?;
    if ticket.consumer != consumer || ticket.tables.as_ref() != versions.as_slice()
        || ticket.generation == 0 || ticket.required == 0 || ticket.resolver.batch.value == 0
    {
        return Err("lookup_stale_or_invalid");
    }
    if order.dependency(ticket.resolver, access).map_err(|stop| stop.0)? != Dependency::Ready {
        return Err("lookup_dependency_pending");
    }
    Ok(BindingProof::Dynamic(ticket))
}

/// A validated dynamic compare sample uses the form published for the
/// selected depth image. A prepared shader form must have the same key as
/// the program about to run.
pub(super) fn comparison_binding(
    proof: &BindingProof,
    result: &super::resource::LookupResult,
    pair: &super::resource::SamplerPair,
    selected: super::bindless::Key,
    image: super::resource::ImageId,
    view: super::issue::seam::Surface,
    mapping: [vk::ComponentSwizzle; 4],
    shader: u64,
) -> Result<super::bindless::Value, &'static str> {
    proof.permit(Some(result))?.check(result.ticket.consumer)?;
    pair.keys()?;
    if pair.key != selected || pair.image != image || pair.view != view || pair.mapping != mapping
    {
        return Err("compare_sampler_view_unresolved");
    }
    match pair.comparison {
        super::resource::Comparison::Native(value) => Ok(value),
        super::resource::Comparison::Prepared { shader_key, sampler } if shader_key == shader => Ok(sampler),
        super::resource::Comparison::Prepared { .. } => Err("compare_sampler_gpu_resolved"),
    }
}

/// Update the selected resource-info pair using W's completed lookup
/// result and the image and sampler versions actually used by that pair.
pub(super) fn apply_lookup_feedback(
    validation: &dyn LookupValidation, ticket: &super::resource::LookupTicket,
    image: (TableVersion, &crate::gpu::desc::Tsharp), sampler: (TableVersion, &super::resource::SamplerState),
    form: &super::lodfeed::ResForm, max_bias: f32, block: &mut [u32], slots: (usize, usize),
) -> Result<(), &'static str> {
    let result = validation.result(ticket)?;
    let info = super::lodfeed::selected_feedback(ticket, result, image, sampler, form, max_bias)?;
    super::lodfeed::write_selected_feedback(block, slots.0, slots.1, info)
}

impl GeneratedInputs for ComputeGeneratedInputs<'_> {
    fn descriptor_copy(&self, version: VersionId, bytes: GuestRange, reader: Operation) -> Result<Dependency, &'static str> {
        let end = checked_end(bytes)?;
        let piece = self.pieces.iter().find(|piece| {
            piece.version == version && piece.copied_from.is_some()
                && piece.bytes.base <= bytes.base && checked_end(piece.bytes).is_ok_and(|hi| hi >= end)
        }).ok_or("descriptor_copy_receipt_missing")?;
        let producer = piece.producer.ok_or("descriptor_copy_receipt_missing")?;
        self.order.dependency(producer, Access::Gpu { op: reader, usage: Use::Read })
            .map_err(|_| "descriptor_copy_unordered")
    }

    fn arguments(&self, record: &IndirectRecord) -> Result<Dependency, &'static str> {
        let end = checked_end(record.record)?;
        let mut next = record.record.base;
        if record.launch.len != 12 || record.launch.base & 3 != 0
            || std::iter::once(&record.launch).chain(record.shader_reads.iter())
                .any(|&read| read.base < next || !checked_end(read).is_ok_and(|hi| hi <= end))
        {
            return Err("indirect_args_record_invalid");
        }
        if self.pieces.len() != record.pieces.len() {
            return Err("indirect_args_version_changed");
        }
        for (piece, &(bytes, version)) in self.pieces.iter().zip(record.pieces.iter()) {
            if (piece.bytes, piece.version) != (bytes, version) {
                return Err("indirect_args_version_changed");
            }
            let hi = checked_end(bytes)?;
            if bytes.base != next || hi > end {
                return Err("indirect_args_incomplete_record");
            }
            next = hi;
        }
        if next != end {
            return Err("indirect_args_incomplete_record");
        }
        let overlaps = |a: GuestRange, b: GuestRange| {
            a.base < b.base + b.len && b.base < a.base + a.len
        };
        for piece in self.pieces {
            let Some(producer) = piece.producer else { continue };
            let launch = overlaps(piece.bytes, record.launch);
            for (used, usage) in [
                (launch, Use::Indirect),
                (!launch || record.shader_reads.iter().any(|&read| overlaps(piece.bytes, read)), Use::Read),
            ] {
                if !used {
                    continue;
                }
                let access = Access::Gpu { op: record.consumer, usage };
                let dependency = self.order.dependency(producer, access).map_err(|stop| stop.0)?;
                if dependency != Dependency::Ready {
                    return Ok(dependency);
                }
            }
        }
        Ok(Dependency::Ready)
    }
}

/// The visibility check of a GPU read of bytes, with the owned-run upload (n20rq item 3): where the check refuses only because the CPU's
/// bytes have no version (`cpu_bytes_answer`) and a run is an engine-owned copy the device reads instead of memory, the bytes are staged and
/// copied into the copy in queue order on the command being recorded (`upload_cpu_bytes`: the guards of `pin_buffer_input_with` apply), the
/// snapshot `runs` is taken again (the upload gave the clips Host versions numbered by this read's own capture) and the check is asked once
/// more. With no uploader, nothing to upload, or any other refusal, the answer is the check's own. Cost: nothing when the check passes.
fn check_staged(
    arena: &dyn Arena, images: &mut dyn ImageStore, rec: &mut dyn Recorder, up: Option<&mut dyn RunUploader>,
    consumer: Operation, access: Access, region: Region, runs: &mut Vec<Backing>,
) -> Result<Dependency, &'static str> {
    let visibility = arena.visibility()?;
    let mut checked = visibility.check(access, region, runs.as_slice());
    if let (Some(why), Some(up)) = (checked.as_ref().err().copied(), up)
        && cpu_bytes_answer(why)
        && upload_cpu_bytes(arena, images, rec, up, consumer, region, runs.as_slice())? > 0
    {
        *runs = resident_runs(arena, &*images, region)?;
        checked = visibility.check(access, region, runs.as_slice());
    }
    checked
}

/// Verify one current version set after all binding preparation. No bytes
/// are read on the host. A split or unresolved edge invalidates this plan.
pub(super) fn ordered_indirect(
    cx: &mut Ctx<'_>, at: At, launch: GuestRange, args: BufRef, shader_bindings: &[(GuestRange, BufRef)],
) -> Result<BufRef, &'static str> {
    ordered_indirect_with(cx, at, launch, args, shader_bindings, None)
}

/// `ordered_indirect` for a caller that holds the command being recorded (n20rq item 3): the record the resolver kernel reads (the launch
/// words and the shader's own reads of it) is a GPU read of bytes, so where the check refuses only because the CPU's bytes have no
/// version and the device reads an engine-owned copy of them, the bytes are staged and copied into the copy in queue order
/// (`upload_cpu_bytes`, as `pin_buffer_input_with` does) and the check is taken once more. With None, or for any other refusal, the
/// answer is the one `ordered_indirect` always gave.
///
/// The GPU reads of bytes (n20rq item 3), and what each does for the CPU's bytes in an engine-owned run: the dispatch buffer binding
/// (`pin_buffer_input_with`) and the exact copy source (`pin_copy_source_with`) stage and copy, as does this record check. Not applicable:
/// `inspect_dispatch_buffer` (the append counter and its list are written by the device, never by the CPU), `pin_guard_source`
/// and `pin_image_region` (images have no owned run), and `preserve_dispatch_stores` (a store's old contents, not a read: a missing version
/// is `Content::Unknown`). Kept refusals, each with its reason: a CP effect pending over the bytes (the value does not exist yet), a GPU
/// version of the bytes (the owned copy holds bytes memory does not, so memory cannot replace them), bytes the arena will not read, and a
/// lane with no uploader (a replay lane has no staging ring).
pub(super) fn ordered_indirect_with(
    cx: &mut Ctx<'_>, at: At, launch: GuestRange, args: BufRef, shader_bindings: &[(GuestRange, BufRef)],
    up: Option<&mut dyn RunUploader>,
) -> Result<BufRef, &'static str> {
    let arena = cx.io.arena;
    let visibility = arena.visibility()?;
    let order = arena.queue_order()?;
    let consumer = cx.io.rec.write_claims()?.operation(at, 0)?;
    let mut lo = launch.base;
    let mut hi = checked_end(launch)?;
    for &(read, _) in shader_bindings {
        lo = lo.min(read.base);
        hi = hi.max(checked_end(read)?);
    }
    let record = GuestRange { base: lo, len: hi - lo };
    let placed = arena.locate(record)?;
    let access = Access::Gpu { op: consumer, usage: Use::Indirect };
    let region_of = |bytes: GuestRange| {
        let offset = placed.offset.checked_add(bytes.base - record.base).ok_or("indirect_args_backing_changed")?;
        Ok(Region { resource: Resource::Buffer(BufRef { offset, len: bytes.len, ..placed }),
            bytes, rect: None, z: None, samples: None })
    };
    let region = region_of(record)?;
    let mut runs = resident_runs(arena, &*cx.images, region)?;
    if check_staged(arena, &mut *cx.images, &mut *cx.io.rec, up, consumer, access, region, &mut runs)? != Dependency::Ready {
        return Err("indirect_args_dependency_pending");
    }
    let launch_runs = argument_backings(launch, &runs)?;
    let proven = visibility.indirect(consumer, launch, &launch_runs)?;
    if proven != args {
        return Err("indirect_args_backing_changed");
    }
    for &(read, bound) in shader_bindings {
        let region = region_of(read)?;
        if region.resource != Resource::Buffer(bound) {
            return Err("indirect_args_backing_changed");
        }
        let access = Access::Gpu { op: consumer, usage: Use::Read };
        if visibility.check(access, region, &argument_backings(read, &runs)?)? != Dependency::Ready {
            return Err("indirect_args_dependency_pending");
        }
    }
    let mut pieces = Vec::new();
    cx.images.with_history(&mut |history| history.inspect(region, &runs, access, &mut |piece, evidence| {
        let Evidence::Version(version) = evidence else { return Err("indirect_args_unrun_writer") };
        if !matches!(version.content, Content::Plain | Content::Clear(super::resource::ClearValue::Fill(_))) {
            return Err("indirect_args_contents_unproven");
        }
        let (producer, copied_from) = match &version.producer {
            Producer::Gpu { write, .. } => (
                Some(write.declaration().op),
                write.store().origin,
            ),
            Producer::Host { .. } => (None, None),
        };
        pieces.push(GeneratedPiece { bytes: piece.bytes, version: version.id, producer, copied_from });
        Ok(())
    }))?;
    let record = IndirectRecord {
        consumer, record, launch, shader_reads: shader_bindings.iter().map(|&(read, _)| read).collect(),
        pieces: pieces.iter().map(|piece| (piece.bytes, piece.version)).collect(),
    };
    let inputs = ComputeGeneratedInputs { order, pieces: &pieces };
    if inputs.arguments(&record)? != Dependency::Ready {
        return Err("indirect_args_dependency_pending");
    }
    cx.images.with_history(&mut |history| {
        let mut run_index = 0;
        for piece in &pieces {
            let mut next = piece.bytes.base;
            let end = checked_end(piece.bytes)?;
            while next < end {
                let &run = runs.get(run_index).ok_or("indirect_args_backing_changed")?;
                let span = backing_bytes(run);
                let edge = checked_end(span)?;
                if span.base > next || edge <= next {
                    return Err("indirect_args_backing_changed");
                }
                let hi = edge.min(end);
                let bytes = GuestRange { base: next, len: hi - next };
                history.revalidate(piece.version, region_of(bytes)?, run.clip(bytes)?, access)?;
                next = hi;
                run_index += usize::from(hi == edge);
            }
        }
        for piece in &pieces {
            history.retain(piece.version, consumer.batch)?;
        }
        Ok(())
    })?;
    #[cfg(test)]
    super::resource::fixtures::joined::proof::observe(|| super::resource::fixtures::joined::proof::Event::Indirect(record));
    Ok(proven)
}

pub(super) fn backing_bytes(run: Backing) -> GuestRange {
    match run.storage {
        Storage::Direct(r) => GuestRange { base: r.guest, len: r.backing.len },
        Storage::Owned { bytes, .. } => bytes,
    }
}

fn argument_backings(read: GuestRange, runs: &[Backing]) -> Result<Vec<Backing>, &'static str> {
    let end = checked_end(read)?;
    let mut next = read.base;
    let mut clips = Vec::new();
    for &run in runs {
        let bytes = backing_bytes(run);
        let base = bytes.base.max(read.base);
        let hi = checked_end(bytes)?.min(end);
        if base < hi {
            if base != next { return Err("resource_missing_backing"); }
            if clips.first().is_some_and(|first: &Backing| first.mark.map != run.mark.map) {
                return Err("resource_map_changed");
            }
            clips.push(run.clip(GuestRange { base, len: hi - base })?);
            next = hi;
        }
    }
    if next != end { return Err("resource_missing_backing"); }
    Ok(clips)
}

#[test]
fn n16g_resource_backing_clips_cover_every_byte_of_one_mapping_snapshot() {
    use super::issue::seam::RangeMark;

    let run = |base, len, allocation, map| Backing {
        allocation,
        storage: Storage::Owned { bytes: GuestRange { base, len }, offset: 8, lifetime: 1 },
        mark: RangeMark { touched: 0, image: 0, cp: 0, map, copies: 0 },
        watch: 0,
    };
    let read = GuestRange { base: 0x1004, len: 8 };
    let left = run(0x1000, 8, 1, 20);
    let right = run(0x1008, 8, 2, 20);
    let clips = argument_backings(read, &[left, right]).unwrap();
    assert_eq!(clips, [left.clip(GuestRange { base: 0x1004, len: 4 }).unwrap(),
        right.clip(GuestRange { base: 0x1008, len: 4 }).unwrap()]);
    assert_eq!(argument_backings(read, &[left]), Err("resource_missing_backing"));
    assert_eq!(argument_backings(read, &[left, run(0x1009, 8, 2, 20)]), Err("resource_missing_backing"));
    assert_eq!(argument_backings(read, &[left, run(0x1008, 8, 2, 21)]), Err("resource_map_changed"));
    assert_eq!(argument_backings(backing_bytes(left), &[left, right]).unwrap(), [left]);
}

#[test]
fn n16g_guard_sources_require_exact_descriptor_bytes() {
    let src = |offset| Src::Chain(Chain { base: 0x1000, ops: vec![Op::Deref32(offset)] });
    let mut job = Job::image((0..8).rev().map(|word| src(word * 4)).collect(), 0, 0);
    assert_eq!(guard_source(&job), Ok(GuestRange { base: 0x1000, len: 32 }));
    job.words[0] = Src::Known(5);
    assert_eq!(guard_source(&job), Ok(GuestRange { base: 0x1000, len: 28 }));
    job.words[3] = Src::Known(3);
    assert_eq!(guard_source(&job), Err("lookup_input_unproven"));
    let chain = Src::Chain(Chain { base: 0x1000, ops: vec![Op::Deref64(0), Op::Deref32(4)] });
    let sampler = Job::sampler(vec![chain, src(4), src(8), src(12)], 0, 0);
    assert_eq!(guard_source(&sampler), Err("lookup_input_unproven"));
    let scalar = Job::load(Src::Chain(Chain { base: 0x1000, ops: vec![] }), 12, 0, 2);
    assert_eq!(guard_source(&scalar), Ok(GuestRange { base: 0x100c, len: 8 }));
}

pub mod refusal {
    /// The resolver kernel's pipeline could not be made, or the device has no buffer addresses.
    pub const RESOLVER_UNAVAILABLE: &str = "desc_gpu_resolver_unavailable";
    /// The frame's jobs outgrew the lane's buffer.
    pub const RESOLVER_FULL: &str = "desc_gpu_resolver_full";
    /// The command has no refusal ring or no run table to resolve through.
    pub const NO_RING: &str = "desc_gpu_resolver_no_ring";
    /// A chain the job record cannot hold (too many ops, an offset past 30 bits), or a resource the resolver does not take
    /// (a written image table through GPU-written words is `desc_gpu_written_table_store`, a Global pointer
    /// `desc_gpu_global_pointer`, before this).
    pub const REFUSED: &str = "desc_gpu_refused";
    /// More jobs in one command than the lane records.
    pub const TOO_MANY: &str = "desc_gpu_written_too_many_words";
    /// An SGPR load cannot be proved to read a mapped and aligned device address before the draw executes.
    pub const LOAD_ADDRESS_UNPROVEN: &str = "desc_gpu_load_address_unproven";
    /// A descriptor a shader wrote, for a stored program that is not in the bindless form (its images and samplers are
    /// descriptors of its own set, which the CPU would have to write).
    pub const NOT_BINDLESS: &str = "desc_gpu_not_bindless";
    /// A buffer a shader wrote the V# of, for a stored program that does not read its buffers by address (the fixed layout
    /// reads every buffer so: a stored program that does not is made for another layout).
    pub const NOT_ADDRESSED: &str = "desc_gpu_not_addressed";
    /// The frame's indirect arguments outgrew the lane's ring of them (`Resolver::args_alloc`).
    pub const ARGS_RING_FULL: &str = "indirect_args_ring_full";
}

/// Bytes of a lane's job area (host-visible): a frame's batches are written into it in order.
const BUFFER_BYTES: u64 = 128 << 20;
/// The most jobs of one command (every resource, and the scalar loads). The record format limits nothing here (a job is one work item
/// of the kernel, the count a 32-bit push constant); what bounds a command is the job buffer: its records go to the buffer with
/// `vkCmdUpdateBuffer` (65536 bytes a call, chunked) and must fit it with the rest of the frame's (`desc_gpu_resolver_full`), so the
/// cap keeps one command from using up a frame's share of the buffer: 4096 jobs of 320 bytes are 1.25 MiB of the 128 MiB. A frame whose
/// indirect draws all run (one args job each beside their descriptor jobs) sends about 55 MiB; the area is host-visible and its pages
/// are touched only as the frame's batches fill it.
/// A batch holds as many jobs as the area does (its group count is a 32-bit field; the job count of the header too).
pub const MAX_JOBS: usize = 4096;

const PICTURE_WAIT_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "resolve.rs::record_picture_batches", check: "image.fence.picture_wait",
    part: "0", prerequisite: "resolver advertised device picture reads",
};
const PICTURE_JOBS_ROW: RowKey<'static> = RowKey {
    check: "image.fence.picture_jobs", prerequisite: "resolver selected picture route", ..PICTURE_WAIT_ROW
};

pub(super) const PICTURE_BEGIN_ROW: RowKey<'static> = RowKey {
    check: "image.fence.picture_batch_begin", part: "0|1",
    prerequisite: "picture ring and next job layout after previous batch fence", ..PICTURE_WAIT_ROW
};
const PICTURE_RECORD_ROW: RowKey<'static> = RowKey {
    check: "image.fence.picture_batch_record", part: "0|1",
    prerequisite: "actual job record", ..PICTURE_WAIT_ROW
};
pub(super) const PICTURE_INTERMEDIATE_ROW: RowKey<'static> = RowKey {
    check: "image.fence.picture_intermediate_wait", part: "0|1",
    prerequisite: "nonfinal batch and next job layout", ..PICTURE_WAIT_ROW
};

#[cfg(test)]
#[path = "resolve/fiximgc_witnesses.rs"]
pub(crate) mod fiximgc_witnesses;

#[inline(always)]
fn decide_picture_jobs<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, chunks: &mut impl Iterator<Item = &'a [Job]>,
) -> Option<&'a [Job]> {
    match chunks.next() {
        Some(chunk) => rdna::decide!(P, evaluation, "image.resolver.jobs.present", Some(chunk)),
        None => rdna::decide!(P, evaluation, "image.resolver.jobs.empty", None),
    }
}

#[inline(always)]
fn take_first_picture_job_batch<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, chunks: &mut impl Iterator<Item = &'a [Job]>,
) -> Option<&'a [Job]> {
    let batch = decide_picture_jobs(evaluation, chunks);
    rdna::consume_decision!(P, evaluation, "image.resolver.jobs.consume", batch)
}

#[inline(always)]
fn decide_picture_wait<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, rec: &mut dyn super::issue::seam::Recorder,
    visits: Option<&mut super::issue::allwhy::what_if::wifimg::Visits>,
) -> Result<(), &'static str> {
    let waited = match visits {
        Some(visits) => {
            visits.set_intermediate_picture_wait(true);
            let waited = rec.wait_picture_resolve_sealed(visits);
            visits.set_intermediate_picture_wait(false);
            waited
        }
        None => rec.wait_picture_resolve(),
    };
    match waited {
        Ok(()) => rdna::decide!(P, evaluation, "image.resolver.wait.fenced", Ok(())),
        Err(why) => rdna::decide!(P, evaluation, "image.resolver.wait.failed", Err(why)),
    }
}

#[inline(always)]
fn take_picture_wait<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, rec: &mut dyn super::issue::seam::Recorder,
    visits: Option<&mut super::issue::allwhy::what_if::wifimg::Visits>,
) -> Result<(), &'static str> {
    let waited = decide_picture_wait(evaluation, rec, visits);
    rdna::consume_decision!(P, evaluation, "image.resolver.wait.consume", waited)
}

pub(super) struct PictureJobEvidence<'a> {
    visits: &'a mut super::issue::allwhy::what_if::wifimg::Visits,
    after_wait: bool,
}

impl PictureJobEvidence<'_> {
    fn encode(&mut self, job: &Job, address: u64, seq: u32, queue: u32) -> Result<Vec<u32>, &'static str> {
        let (row, class) = if self.after_wait {
            (PICTURE_INTERMEDIATE_ROW, "next_job_layout")
        } else {
            (PICTURE_BEGIN_ROW, "first_job_layout")
        };
        let Some(mut input) = self.visits.image_input(row, row.prerequisite) else {
            return encode(job, address, seq, queue);
        };
        input.class = class;
        let mut batch = rdna::seal::WitnessBatch::default();
        let encoded = take_job_encoding(
            &mut Evaluation::<rdna::seal::On>::begin(&mut batch, || input), job, address, seq, queue,
        );
        self.visits.push_image_batch(batch);
        encoded
    }
}

/// Flagged replay runs the same jobs in order, with exclusive space for all
/// their records. Only an intermediate chunk needs an extra submit. The last
/// one is drained by the command's existing picture fence (or the frame fence).
pub(super) fn record_picture_batches<W: super::issue::allwhy::what_if::Policy>(
    rec: &mut dyn super::issue::seam::Recorder,
    limit: usize,
    jobs: &[Job],
    epoch: u64,
    images: &mut dyn super::issue::seam::ImageStore,
    mut record: impl FnMut(vk::CommandBuffer, &[Job], Stamp, u64, Option<PictureJobEvidence<'_>>) -> Result<bool, &'static str>,
) -> Result<(), &'static str> {
    use super::issue::allwhy::what_if::wifimg::fence as wf;
    let mut visits = if W::ENABLED { images.picture_what_if_visits() } else { None };
    let mut chunks = jobs.chunks(limit).peekable();
    let mut next = match visits.as_deref_mut().and_then(|v| v.image_evaluation(PICTURE_JOBS_ROW, PICTURE_JOBS_ROW.prerequisite)) {
        Some(mut evaluation) => take_first_picture_job_batch(&mut evaluation, &mut chunks),
        None => take_first_picture_job_batch(&mut Evaluation::<SealOff>::off(), &mut chunks),
    };
    let mut after_wait = false;
    while let Some(chunk) = next {
        let ring = match visits.as_deref_mut() {
            Some(v) => rec.begin_picture_resolve_sealed(v),
            None => rec.begin_picture_resolve(),
        }?;
        let cb = rec.cmd();
        let stamp = Stamp { recording: rec.recording(), start: epoch, now: rec.write_epoch() };
        let evidence = if W::ENABLED {
            visits.as_deref_mut().map(|visits| PictureJobEvidence { visits, after_wait })
        } else {
            None
        };
        record(cb, chunk, stamp, ring, evidence)?;
        if chunks.peek().is_some() {
            // Vulkan vkWaitForFences: "If the condition is satisfied when
            // vkWaitForFences is called, then it returns immediately."
            let waited = match visits.as_deref_mut() {
                Some(v) => match v.image_input(PICTURE_WAIT_ROW, PICTURE_WAIT_ROW.prerequisite) {
                    Some(input) => {
                        let mut batch = rdna::seal::WitnessBatch::default();
                        let mut evaluation = Evaluation::<rdna::seal::On>::begin(&mut batch, || input);
                        let waited = take_picture_wait(&mut evaluation, rec, Some(v));
                        drop(evaluation);
                        v.push_image_batch(batch);
                        waited
                    }
                    None => take_picture_wait(&mut Evaluation::<SealOff>::off(), rec, Some(v)),
                },
                None => take_picture_wait(&mut Evaluation::<SealOff>::off(), rec, None),
            };
            if W::ENABLED && waited.is_err() && let Some(v) = visits.as_deref_mut() {
                wf::residual(v, wf::PICTURE_ENTRIES, "successful_intermediate_picture_fence", None);
            }
            waited?;
            if W::ENABLED { after_wait = true; }
        }
        next = chunks.next();
    }
    Ok(())
}

/// What the frame's resolves cost on the device and in the command stream (`take_stats`, printed by the replay): commands that
/// recorded a resolve, their jobs, the bytes of job records sent with `vkCmdUpdateBuffer`, kernel dispatches and global barriers
/// (the pair around each dispatch, and the write-after-read barrier before an update of the run table or the key table).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub commands: u64,
    pub jobs: u64,
    pub bytes: u64,
    pub dispatches: u64,
    pub barriers: u64,
}

static STATS: Mutex<Stats> = Mutex::new(Stats { commands: 0, jobs: 0, bytes: 0, dispatches: 0, barriers: 0 });

/// The cost so far; counting starts over.
pub fn take_stats() -> Stats {
    std::mem::take(&mut *STATS.lock())
}

/// One step of a chain, from the first GPU-written word on. The accumulator starts as the chain's known base address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// The accumulator becomes the 64-bit value at guest address `acc + off` (a pointer loaded from memory).
    Deref64(u32),
    /// The accumulator becomes the 32-bit word at guest address `acc + off`.
    Deref32(u32),
    AlignedDeref32(u32),
    /// The accumulator becomes the low dword of `acc + bias` (`Prov::PtrLo`).
    Lo(u32),
    /// The accumulator becomes the high dword of `acc + bias` (`Prov::PtrHi`).
    Hi(u32),
}

/// A value the CPU knows only up to the first word a shader of the frame wrote: the known address, then the ops that follow it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Chain {
    pub base: u64,
    pub ops: Vec<Op>,
}

/// One dword (or, for a scalar load, one 64-bit pointer) of a job: known, or a chain the device follows.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Src {
    Known(u32),
    Chain(Chain),
}

/// What a job is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Buffer,
    Image,
    Sampler,
    /// A scalar load: the device copies the data words into the command's SGPR block.
    Load,
    /// The argument records of an indirect draw or dispatch: copied into the engine's indirect ring and checked on the device
    /// ([`ArgsJob`]).
    Args,
}

impl Kind {
    fn code(self) -> u32 {
        match self {
            Kind::Buffer => rdna::kernels::JOB_BUFFER,
            Kind::Image => rdna::kernels::JOB_IMAGE,
            Kind::Sampler => rdna::kernels::JOB_SAMPLER,
            Kind::Load => rdna::kernels::JOB_LOAD,
            Kind::Args => rdna::kernels::JOB_ARGS,
        }
    }
}

/// The key purposes a T# lookup tries, in order (`bindless::Purpose` values; 0 ends the list): a read-only sampled view in
/// `SHADER_READ_ONLY_OPTIMAL`, then one in `GENERAL`, then a depth read.
pub const IMAGE_PURPOSES: [u8; 3] = [super::bindless::Purpose::SampledReadOnly as u8, super::bindless::Purpose::Sampled as u8, super::bindless::Purpose::DepthRead as u8];
/// An ordinary sample needs the ordinary key. Comparison selection must
/// first validate the paired view and the exact comparison operation.
pub const SAMPLER_PURPOSES: [u8; 3] = [super::bindless::Purpose::Sampler as u8, 0, 0];

/// A resource of a draw's stage whose descriptor words a shader of the frame wrote: the words as chains, resolved on the device
/// into the stage's bind block (the draw knows where it is, and the stored program's binding of the resource).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuRes {
    /// The plan's resource index.
    pub res: usize,
    /// Image or Sampler (a buffer through GPU-written words needs the by-address form: `desc_gpu_not_addressed`).
    pub kind: Kind,
    /// The words: 8 for a T#, 4 for an S#; for a table, the eight words of each entry in order.
    pub words: Vec<Src>,
    /// The resource is an image table (`kind` Image): its entries are resolved into the table block (`Job::table_entry`).
    pub table: bool,
    /// The stage stores to it (`Resource::written`): a buffer is written by address, an image is a storage view
    /// (`Job::storage_image`). The command writes memory the CPU cannot bound (`Recorder::write_unbounded`).
    pub written: bool,
}

/// One resource (or scalar load) of a command whose words a shader of the frame wrote, and where its outcome goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub kind: Kind,
    /// The words: 4 (V# or S#), 8 (T#), or one 64-bit pointer (a load).
    pub words: Vec<Src>,
    /// Buffer: the dword of the command's SGPR block where the resource info block starts ({bias, stride, bytes, limit}).
    /// Image or sampler: the dword of the bind block. Load: the first dword the data goes to.
    pub out: u32,
    /// Buffer: the dword where the address entry starts ({address low, high, size, marks}). Load: the dword count.
    pub out2: u32,
    /// Image or sampler: the bindless binding of the stored program's resource. Buffer: the stored spec, `format | dst_sel << 8`.
    pub expect: u32,
    pub purposes: [u8; 3],
    /// Buffer: bit 0 the program reads the V#'s format (`Resource::formatted`).
    pub flags: u32,
    /// Load: byte offset added to the pointer. Unpacked buffer: highest dword offset in the instructions.
    pub load_off: u32,
    pub buffer_proof: BufferProof,
    /// The command's SGPR block (buffer, byte offset), once it has a place. An args job: where its records go (the engine's
    /// indirect ring).
    pub block: (vk::Buffer, u64),
    /// An args job's parameters.
    pub args: Option<ArgsJob>,
    /// The scanning index form's words of an args job (`rdna::kernels::ARGS_SCAN`, `ARGS_SCAN_WORDS` of them from dword `ARGS_SCAN` of the job record);
    /// empty for every other job.
    pub scan: Vec<u32>,
}

/// Static facts about a V# whose words are resolved by the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferProof {
    pub scalar: bool,
    /// End of the byte terms, and the highest index scaled by the resolved stride.
    pub access: Option<(u32, u32)>,
}

/// What an args job copies and checks (the kernel is `rdna::kernels::desc_resolve`, `JOB_ARGS`): `count` records of `form` from
/// the device address `src`, `src_stride` bytes apart, into the job's block (the ring) `dst_stride` apart. The Vulkan structs
/// they are (VkDrawIndirectCommand 16 bytes, VkDrawIndexedIndirectCommand 20, VkDispatchIndirectCommand 12) are the layouts of
/// the game's argument records (PAL `DrawIndirectArgs`, `DrawIndexedIndirectArgs`, `DispatchIndirectArgs`, `palCmdBuffer.h`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArgsJob {
    pub src: u64,
    /// The guest address of the arguments (the ring entry's address).
    pub guest: u64,
    pub form: u32,
    pub count: u32,
    pub flags: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
    /// Elements of the index buffer the draw binds (indexed form).
    pub index_elems: u32,
    /// The device address of the count word (flag `ARGS_COUNT_WORD`), and where the job writes the count it uses.
    pub count_src: u64,
    pub count_dst: u64,
    /// A dispatch with thread dimensions (flag `ARGS_TAIL_WORD`, covcomp3): the device address of the dword the job writes the last group's thread
    /// counts to (the SGPR data block's `ring::CS_TAIL_DWORD` of the dispatch; the CPU never reads it).
    pub tail_dst: u64,
    /// A dispatch (covcomp4): the axes (bit `k`, X first) whose last group has no threads (PARTIAL_TG_EN with a count of 0, `PartialTail::empty_last`): the
    /// job writes one group less on each (`ARGS_EMPTY_LAST`). 0 for every other record.
    pub empty_last: u32,
    /// `maxComputeWorkGroupCount` and the program's local size (dispatch).
    pub limits: [u32; 3],
    pub local: [u32; 3],
}

impl Job {
    fn with(kind: Kind, words: Vec<Src>) -> Job {
        Job { kind, words, out: 0, out2: 0, expect: 0, purposes: [0; 3], flags: 0, load_off: 0, buffer_proof: BufferProof::default(), block: (vk::Buffer::null(), 0), args: None, scan: Vec::new() }
    }

    /// The arguments of an indirect command, copied to `dst` (a place in the engine's indirect ring).
    pub fn args(a: ArgsJob, dst: (vk::Buffer, u64)) -> Job {
        Job { block: dst, args: Some(a), ..Job::with(Kind::Args, Vec::new()) }
    }

    /// An args job of the scanning index form (`rdna::kernels::ARGS_FORM_SCAN`): `scan` are its words (`ARGS_SCAN_WORDS`).
    pub fn args_scan(a: ArgsJob, scan: &[u32], dst: (vk::Buffer, u64)) -> Job {
        debug_assert_eq!(scan.len(), rdna::kernels::ARGS_SCAN_WORDS as usize);
        Job { scan: scan.to_vec(), ..Job::args(a, dst) }
    }

    /// A V# (4 words) of a resource: its resource info block starts at dword `out` of the command's SGPR block, its address
    /// entry at `out2`; `expect` is the stored program's `ResSpec::Buffer` (format, destination select) and `formatted` whether
    /// the program reads the V#'s format.
    pub fn buffer(words: Vec<Src>, out: u32, out2: u32, expect: (u8, u16), formatted: bool) -> Job {
        Job { out, out2, expect: u32::from(expect.0) | u32::from(expect.1) << 8, flags: u32::from(formatted), ..Job::with(Kind::Buffer, words) }
    }

    /// A device-selected V# can supply the range for an MTBUF load with a proven dword unpack.
    /// Its stored program already owns the format, so the resolver does not compare descriptor FORMAT or DST_SEL.
    pub fn addressed_buffer(
        words: Vec<Src>, out: u32, out2: u32, expect: (u8, u16), formatted: bool, unpacked_offset: Option<u32>,
    ) -> Result<Job, &'static str> {
        if !formatted {
            return Ok(Self::buffer(words, out, out2, expect, false));
        }
        let Some(load_off) = unpacked_offset.filter(|offset| offset % 4 == 0 && expect == (rdna::translate::FORMAT_NATIVE, 0)) else {
            return Err(super::compute::refusal::DESC_GPU_FORMATTED_BUFFER_WRITTEN);
        };
        Ok(Job {
            flags: rdna::kernels::JOB_BUFFER_UNPACKED,
            load_off,
            ..Self::buffer(words, out, out2, (0, 0), false)
        })
    }

    pub fn with_buffer_proof(mut self, proof: BufferProof) -> Job {
        self.buffer_proof = proof;
        self
    }

    /// A T# (8 words); the slot goes to dword `out` of the block; `binding` is the bindless array of the stored program's view.
    pub fn image(words: Vec<Src>, out: u32, binding: u32) -> Job {
        Job { out, expect: binding, purposes: IMAGE_PURPOSES, ..Job::with(Kind::Image, words) }
    }

    /// One exact sampled colour key, with no depth or table fallback. The
    /// shader's D3 and D2 bind words are adjacent, in that order.
    pub(super) fn runtime_image(words: Vec<Src>, out: u32, main: u32, alternate: u32) -> Job {
        Job {
            out2: alternate, flags: rdna::kernels::JOB_FLAG_RUNTIME_PAIR,
            purposes: [IMAGE_PURPOSES[0], IMAGE_PURPOSES[1], 0],
            ..Job::image(words, out, main)
        }
    }

    pub(super) fn runtime_sampler(&mut self) {
        debug_assert_eq!(self.kind, Kind::Sampler);
        self.purposes = SAMPLER_PURPOSES;
        self.flags = rdna::kernels::JOB_FLAG_RUNTIME_PAIR;
    }

    /// A T# (8 words) a program stores to: as `image`, but the key table is asked for a storage view (`Purpose::Storage`, the
    /// descriptor of a storage image array) and for no sampled one.
    pub fn storage_image(words: Vec<Src>, out: u32, binding: u32) -> Job {
        Job { purposes: [super::bindless::Purpose::Storage as u8, 0, 0], ..Job::image(words, out, binding) }
    }

    /// Whether the job resolves a T# a program stores to (`storage_image`): its descriptor names `GENERAL`.
    pub fn is_storage_image(&self) -> bool {
        self.kind == Kind::Image && self.purposes[0] == super::bindless::Purpose::Storage as u8
    }

    /// A T# (8 words) that is one entry of an image table: as `image`, and a T# the device cannot have (no key, or not the stored
    /// program's kind of view) is the null slot with no ring entry. The table has entries no lane picks; the shader's own refusal
    /// names the entry when a lane selects it. The slot index goes to `out`, an entry of the command's table block.
    pub fn table_entry(words: Vec<Src>, out: u32, binding: u32) -> Job {
        Job { flags: rdna::kernels::JOB_FLAG_TABLE_ENTRY, ..Job::image(words, out, binding) }
    }

    /// An entry of a table of no one class (`translate::TABLE_CLASS_SHIFT`): the device takes the view of the T# in whichever array of
    /// the program's dimension its class puts it in (`binding` is the program's array of the float class, whose dimension the job
    /// names in `out2`), and writes the view's index with its class above the class shift.
    pub fn table_entry_classed(words: Vec<Src>, out: u32, binding: u32) -> Job {
        let dim = super::bindless::array_dim_class(binding).map_or(u32::MAX, |(d, _)| d);
        Job { flags: rdna::kernels::JOB_FLAG_TABLE_ENTRY | rdna::kernels::JOB_FLAG_TABLE_CLASSED, out2: dim, ..Job::image(words, out, binding) }
    }

    /// An S# (4 words).
    pub fn sampler(words: Vec<Src>, out: u32, binding: u32) -> Job {
        Job { out, expect: binding, purposes: SAMPLER_PURPOSES, ..Job::with(Kind::Sampler, words) }
    }

    /// An S# the device reads, used with the image whose T# is `t` (None: no image, or none the CPU knows of): the kernel looks the S# up under the
    /// mapped key `images::border_map` gives for it (`JOB_FLAG_BORDER_MAP`: the component mapping, for an S# whose border colour type is opaque
    /// black; `JOB_FLAG_BORDER_INT`: the integer class, for an S# that addresses with its border, whose colour type is not the custom one), and
    /// under the plain key when the S# needs neither. A miss is `desc_gpu_sampler_unregistered`.
    pub fn sampler_mapped(words: Vec<Src>, out: u32, binding: u32, t: Option<&[u32; 8]>) -> Job {
        let mut j = Job::sampler(words, out, binding);
        let Some(t) = t else { return j };
        // The component mapping of an opaque black border (the probe has no border addressing, so no integer class in it).
        if let Some(m) = super::images::border_map(&[0, 0, 0, 1 << 30], t) {
            j.out2 = super::bindless::border_word(m);
            j.flags |= rdna::kernels::JOB_FLAG_BORDER_MAP;
        }
        if super::images::view_format_is_int(t) {
            j.flags |= rdna::kernels::JOB_FLAG_BORDER_INT;
        }
        j
    }

    /// A scalar load of `dwords` words from `ptr` + `offset`, copied to dword `out` of the block.
    pub fn load(ptr: Src, offset: u32, out: u32, dwords: u32) -> Job {
        Job { out, out2: dwords, load_off: offset, ..Job::with(Kind::Load, vec![ptr]) }
    }

    /// The guest address the job's first chain starts at (the ring entry's address), 0 for none.
    pub fn first_addr(&self) -> u64 {
        if let Some(a) = &self.args {
            return a.guest;
        }
        match self.words.first() {
            Some(Src::Chain(c)) => c.base,
            _ => 0,
        }
    }
}

/// The jobs of a device-read S# used with the entries of an image table: one for each (row dword, the entry's T# or None for an entry
/// the CPU holds no T# of), each under the mapping its own view needs (`Job::sampler_mapped`).
pub fn sampler_table_jobs<'a>(words: &[Src], binding: u32, rows: impl IntoIterator<Item = (u32, Option<&'a [u32; 8]>)>) -> Vec<Job> {
    rows.into_iter().map(|(out, t)| Job::sampler_mapped(words.to_vec(), out, binding, t)).collect()
}

/// The one view a device-read S# with its own bind row is used with: the T# of the image resources (`imgs`, repeats allowed) that sample it.
/// None: it samples no image. An image whose T# `t_of` cannot give (the device reads it) is `sampler_border_map_gpu_resolved`, and more than
/// one image is `sampler_border_fixed_layout` (one sampler object cannot carry two mappings).
pub fn sampler_view(mut imgs: Vec<usize>, t_of: impl Fn(usize) -> Option<[u32; 8]>) -> Result<Option<[u32; 8]>, &'static str> {
    imgs.sort_unstable();
    imgs.dedup();
    match imgs.as_slice() {
        [] => Ok(None),
        [img] => t_of(*img).map(Some).ok_or(super::draw::refusal::SAMPLER_BORDER_MAP_GPU_RESOLVED),
        _ => Err(super::draw::refusal::SAMPLER_BORDER_FIXED_LAYOUT),
    }
}

/// The words of `job` as the kernel reads them, for the command `seq` of `queue` (the ring entries name it). Err: a chain the
/// record cannot hold.
pub fn encode(job: &Job, block_addr: u64, seq: u32, queue: u32) -> Result<Vec<u32>, &'static str> {
    take_job_encoding(&mut Evaluation::<SealOff>::off(), job, block_addr, seq, queue)
}

#[inline]
fn take_job_encoding<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, job: &Job, block_addr: u64, seq: u32, queue: u32,
) -> Result<Vec<u32>, &'static str> {
    let encoded = decide_job_encoding(evaluation, job, block_addr, seq, queue);
    rdna::consume_decision!(P, evaluation, "image.picture.encoding.consume", encoded)
}

fn decide_job_encoding<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, job: &Job, block_addr: u64, seq: u32, queue: u32,
) -> Result<Vec<u32>, &'static str> {
    let mut r = vec![0u32; rdna::kernels::RESOLVE_JOB_DWORDS as usize];
    if !word_count_fits(job) {
        return rdna::decide!(P, evaluation, "image.picture.encoding.word_count", Err(refusal::REFUSED));
    }
    let p = job.purposes;
    r[0] = job.kind.code();
    r[1] = job.words.len() as u32;
    r[2] = block_addr as u32;
    r[3] = (block_addr >> 32) as u32;
    r[4] = job.out;
    r[5] = job.out2;
    r[6] = job.expect;
    r[7] = u32::from(p[0]) | u32::from(p[1]) << 8 | u32::from(p[2]) << 16;
    r[8] = job.flags;
    r[9] = job.load_off;
    r[10] = seq;
    r[11] = queue;
    if job.kind == Kind::Buffer {
        if job.buffer_proof.scalar {
            r[8] |= rdna::kernels::JOB_BUFFER_SCALAR;
        }
        if let Some((end, index)) = job.buffer_proof.access {
            r[8] |= rdna::kernels::JOB_BUFFER_ACCESS;
            r[12] = end;
            r[13] = index;
        }
    }
    if let Some(a) = &job.args {
        let k = |name: u32| name as usize;
        r[k(rdna::kernels::ARGS_SRC)] = a.src as u32;
        r[k(rdna::kernels::ARGS_SRC) + 1] = (a.src >> 32) as u32;
        r[k(rdna::kernels::ARGS_FORM)] = a.form;
        r[k(rdna::kernels::ARGS_COUNT)] = a.count;
        r[k(rdna::kernels::ARGS_FLAGS)] = a.flags;
        r[k(rdna::kernels::ARGS_SRC_STRIDE)] = a.src_stride;
        r[k(rdna::kernels::ARGS_DST_STRIDE)] = a.dst_stride;
        r[k(rdna::kernels::ARGS_INDEX_ELEMS)] = a.index_elems;
        r[k(rdna::kernels::ARGS_COUNT_SRC)] = a.count_src as u32;
        r[k(rdna::kernels::ARGS_COUNT_SRC) + 1] = (a.count_src >> 32) as u32;
        r[k(rdna::kernels::ARGS_GUEST)] = a.guest as u32;
        r[k(rdna::kernels::ARGS_GUEST) + 1] = (a.guest >> 32) as u32;
        for j in 0..3 {
            r[k(rdna::kernels::ARGS_LIMITS) + j] = a.limits[j];
            // The local size of a dispatch divides, so it is at least 1; the closing lines of a line loop (`ARGS_CLOSE_LOOP`) carry their index range's
            // address and width there as they are.
            r[k(rdna::kernels::ARGS_LOCAL) + j] = if a.flags & rdna::kernels::ARGS_CLOSE_LOOP != 0 { a.local[j] } else { a.local[j].max(1) };
        }
        r[k(rdna::kernels::ARGS_COUNT_DST)] = a.count_dst as u32;
        r[k(rdna::kernels::ARGS_COUNT_DST) + 1] = (a.count_dst >> 32) as u32;
        r[k(rdna::kernels::ARGS_TAIL_DST)] = a.tail_dst as u32;
        r[k(rdna::kernels::ARGS_TAIL_DST) + 1] = (a.tail_dst >> 32) as u32;
        r[k(rdna::kernels::ARGS_EMPTY_LAST)] = a.empty_last;
        for (i, w) in job.scan.iter().enumerate() {
            r[k(rdna::kernels::ARGS_SCAN) + i] = *w;
        }
        return rdna::decide!(P, evaluation, "image.picture.encoding.indirect", Ok(r));
    }
    for (k, w) in job.words.iter().enumerate() {
        let at = rdna::kernels::RESOLVE_WORDS_AT as usize + k * rdna::kernels::RESOLVE_WORD_DWORDS as usize;
        match w {
            Src::Known(v) => {
                r[at] = 0;
                r[at + 1] = *v;
            }
            Src::Chain(c) => {
                if !op_count_fits(c) {
                    return rdna::decide!(P, evaluation, "image.picture.encoding.chain_length", Err(refusal::REFUSED));
                }
                r[at] = 1 | (c.ops.len() as u32) << 8;
                r[at + 1] = c.base as u32;
                r[at + 2] = (c.base >> 32) as u32;
                for (i, op) in c.ops.iter().enumerate() {
                    let (code, v) = match *op {
                        Op::Deref64(v) => (rdna::kernels::OP_DEREF64, v),
                        Op::Deref32(v) => (rdna::kernels::OP_DEREF32, v),
                        Op::AlignedDeref32(v) => {
                            r[at] |= 1 << (16 + i);
                            (rdna::kernels::OP_DEREF32, v)
                        },
                        Op::Lo(v) => (rdna::kernels::OP_LO, v),
                        Op::Hi(v) => (rdna::kernels::OP_HI, v),
                    };
                    if !op_value_fits(v) {
                        return rdna::decide!(P, evaluation, "image.picture.encoding.op_width", Err(refusal::REFUSED));
                    }
                    r[at + 3 + i] = code << 30 | v;
                }
            }
        }
    }
    rdna::decide!(P, evaluation, "image.picture.encoding.words", Ok(r))
}

fn word_count_fits(job: &Job) -> bool { job.words.len() <= 8 }
fn op_count_fits(chain: &Chain) -> bool { chain.ops.len() <= rdna::kernels::RESOLVE_MAX_OPS }
fn op_value_fits(value: u32) -> bool { value < 1 << 30 }

/// The kernel's run table records: `{start, end, device address}` of each run, 8 dwords each.
pub fn run_records(runs: &[DevRun]) -> Vec<u32> {
    let mut v = Vec::with_capacity(runs.len() * rdna::kernels::RESOLVE_RUN_DWORDS as usize);
    for r in runs {
        v.extend_from_slice(&[r.start as u32, (r.start >> 32) as u32, r.end as u32, (r.end >> 32) as u32, r.dev as u32, (r.dev >> 32) as u32, 0, 0]);
    }
    v
}

/// The run of a sorted table that holds `[g, g + len)`: its device address for `g` and the run's guest end (the twin of
/// the kernel's search, and of `RunTable::find`).
pub fn find_run(runs: &[DevRun], g: u64, len: u64) -> Option<(u64, u64)> {
    let after = runs.partition_point(|r| r.start <= g);
    let r = runs.get(after.checked_sub(1)?)?;
    let end = g.checked_add(len)?;
    let dev = r.dev.checked_add(g - r.start)?;
    (end <= r.end && end <= super::ranges::GUEST_END && dev.checked_add(len).is_some()).then_some((dev, r.end))
}

/// What the kernel writes for a V#: the resource info block's dwords 1 to 3 (dword 0, the bias, is 0: a range is addressed
/// from its own base) and the address entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufRec {
    pub addr: u64,
    pub size: u32,
    pub stride: u32,
    /// Records an index may address (`u32::MAX`: not checked).
    pub limit: u32,
    /// The address entry's kind word (`rdna::translate::ADDR_RANGE_UNCHECKED` and the swizzle bits, `fmtbuf::swizzle_kind`).
    pub kind: u32,
}

/// CPU reference for the device V# resolver.
pub fn buffer_record(w: &[u32; 4], formatted: bool, expect: (u8, u16), runs: &[DevRun]) -> Result<BufRec, u32> {
    buffer_record_with(w, formatted, expect, runs, BufferProof::default())
}

fn buffer_record_with(w: &[u32; 4], formatted: bool, expect: (u8, u16), runs: &[DevRun], proof: BufferProof) -> Result<BufRec, u32> {
    buffer_record_for_unpack(w, formatted, expect, runs, proof, None)
}

fn buffer_record_for_unpack(
    w: &[u32; 4], formatted: bool, expect: (u8, u16), runs: &[DevRun], proof: BufferProof, unpacked_offset: Option<u32>,
) -> Result<BufRec, u32> {
    let base = u64::from(w[0]) | u64::from(w[1] & 0xffff) << 32;
    let stride = (w[1] >> 16) & 0x3fff;
    let dsel = (w[3] & 0xfff) as u16;
    let fmt = ((w[3] >> 12) & 0x7f) as u8;
    // TYPE (word 3 bits 31:30) not 0 is no buffer, and a bit among word 3 bits 20:19 and 25 has no meaning in any source (RDNA2 ISA 8.1.8, Table 37;
    // Mesa `gfx10-rsrc.json`): the kernel's own first tests, `Vsharp::unmapped_field` (the CPU's rule). Cost: two mask tests per V# the resolver reads.
    // A scalar memory read reads base, stride and NUM_RECORDS only ("Other fields are ignored", ISA 7.2.1), so it refuses nothing here, and a swizzled
    // or ADD_TID V# is read as the linear bytes it states. A vector access to a V# whose TYPE or unlisted bits no source gives a result is an unbound
    // resource (no records, like FORMAT 0 below) whose kind word says why (covdesc2v2, COVDESC-0045): the lane that runs an access through it names
    // the refusal (`rdna::translate::mem::name_undecided`), so a V# no executed instruction reads decides nothing. TYPE first, as `unmapped_field`.
    let undecided_type = !proof.scalar && w[3] >> 30 != 0;
    let undecided_words = !proof.scalar && !undecided_type && w[3] & rdna::kernels::RESOLVE_V_UNLISTED_WORD3 != 0;
    let not_decided = u32::from(undecided_type) * rdna::translate::ADDR_NOT_DECIDED_TYPE | u32::from(undecided_words) * rdna::translate::ADDR_NOT_DECIDED_WORDS;
    // FORMAT 0 (INVALID) is an unbound resource for the vector memory accesses: no records (every access out of range), whatever spec the
    // stored program was made for (RDNA2 ISA 8.1.4, under Table 31, and 8.1.8; `Vsharp::decode_bound`). A scalar read does not read the format.
    // The kernel's own rule (`desc_resolve`): NUM_RECORDS reads as 0 and the spec test is skipped.
    let unbound = (fmt == 0 || undecided_type || undecided_words) && !proof.scalar;
    let words = if unbound { [w[0], w[1], 0, w[3]] } else { *w };
    let w = &words;
    let got = if formatted { (fmt, dsel) } else { (0, 0) };
    if got != expect && !unbound {
        return Err(rc::CODE_DESC_GPU_SPEC_DIFFERS);
    }
    if formatted && (0..4).any(|j| (dsel >> (3 * j)) & 7 == 1) {
        return Err(rc::CODE_DESC_GPU_DST_SEL_ONE);
    }
    let v = crate::gpu::desc::Vsharp::decode(w);
    if let Some(offset) = unpacked_offset {
        if proof.scalar {
            return Err(rc::CODE_DESC_GPU_REFUSED);
        }
        if undecided_type {
            return Err(rdna::kernels::CODE_DESC_GPU_TYPE_NOT_BUFFER);
        }
        if undecided_words {
            return Err(rdna::kernels::CODE_DESC_GPU_WORDS_UNMAPPED);
        }
        if v.num_records != 0 && (v.oob_select != 0 || super::fmtbuf::swizzled(&v)
            || base % 4 != 0 || stride % 4 != 0 || offset >= stride)
        {
            return Err(rc::CODE_DESC_GPU_REFUSED);
        }
    }
    let (base, stride, extent, limit, kind) = if proof.scalar {
        let span = super::ranges::scalar_span(&v);
        (span.base, 0, span.len, u32::MAX, 0)
    } else if super::fmtbuf::swizzled(&v) {
        // The bytes a swizzled or ADD_TID V# is read in (`fmtbuf::swizzled_bytes`, RDNA2 ISA 8.1.5): the job's reach is the highest index and the highest
        // offset plus SGPR offset, the wave is the widest (64 lanes: the resolver does not know the stage's), and a V# whose range the shader's reach
        // must give (select 1, 2 and 3) with no reach is unbounded as for a linear one. The kernel's own arithmetic (`desc_resolve`, the swizzled record).
        let reach = proof.access.map(|(end, index)| super::fmtbuf::SwzReach { index, voffset: end, soffset: 0 });
        // (An unbound V# holds no records, whatever else its words say: nothing to bound, and a TYPE or unlisted bit it carries is no refusal here.)
        let extent = if unbound { 0 } else {
            match super::fmtbuf::swizzled_bytes(&v, reach, 64) {
                Ok(Some(bytes)) => bytes,
                Ok(None) | Err(_) => return Err(rdna::kernels::CODE_DESC_GPU_BUFFER_UNBOUNDED),
            }
        };
        (base, stride, extent, v.index_limit(), u32::from(v.unchecked()) | super::fmtbuf::swizzle_kind(&v))
    } else {
        // RDNA2 ISA §8.1.5 Table 35: selects 1 and 2 have no byte limit.
        let extent = super::ranges::linear_bytes(&v, proof.access).ok_or(rdna::kernels::CODE_DESC_GPU_BUFFER_UNBOUNDED)?;
        (base, stride, extent, v.index_limit(), u32::from(v.unchecked()))
    };
    let kind = kind | not_decided;
    let max = if unpacked_offset.is_some() { rdna::kernels::UNPACKED_BUFFER_MAX_BYTES } else { u32::MAX };
    if extent > u64::from(max) {
        return Err(rc::CODE_DESC_GPU_REFUSED);
    }
    if extent == 0 {
        return Ok(BufRec { addr: 0, size: 0, stride, limit, kind });
    }
    let (dev, _) = find_run(runs, base, extent).ok_or(rc::CODE_DESC_GPU_UNMAPPED)?;
    if unpacked_offset.is_some() && dev % 4 != 0 {
        return Err(rc::CODE_DESC_GPU_REFUSED);
    }
    Ok(BufRec { addr: dev, size: extent as u32, stride, limit, kind })
}

pub(super) struct TexturePublication {
    pub seal: rdna::seal::TableProbeSeal,
    pub version: u64,
    pub views: HashMap<(u32, u32), super::bindless::PublishedView>,
}

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    texture_probe: Option<rdna::seal::TableProbeSeal>,
}

fn pipe<const PICTURES: bool, const TABLE_PROBE: bool>() -> Result<&'static Pipe, &'static str> {
    static PIPE: OnceLock<Result<Pipe, String>> = OnceLock::new();
    static PICTURE_PIPE: OnceLock<Result<Pipe, String>> = OnceLock::new();
    static PROBE_PIPE: OnceLock<Result<Pipe, String>> = OnceLock::new();
    static PICTURE_PROBE_PIPE: OnceLock<Result<Pipe, String>> = OnceLock::new();
    let pipe = match (PICTURES, TABLE_PROBE) {
        (false, false) => &PIPE,
        (true, false) => &PICTURE_PIPE,
        (false, true) => &PROBE_PIPE,
        (true, true) => &PICTURE_PROBE_PIPE,
    };
    pipe.get_or_init(|| {
        let c = ctx();
        if !c.device_addresses {
            return Err("no buffer device addresses".to_string());
        }
        unsafe {
            let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * rdna::kernels::RESOLVE_PC_DWORDS }];
            let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("desc resolve layout: {e}"))?;
            let (code, texture_probe) = if TABLE_PROBE {
                let (code, seal) = rdna::kernels::desc_resolve_table_probe::<PICTURES>();
                (code, Some(seal))
            } else if PICTURES {
                (rdna::kernels::desc_resolve_pictures(), None)
            } else {
                (rdna::kernels::desc_resolve(), None)
            };
            let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec).map_err(|e| format!("desc resolve module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            // The resolver makes and owns its pipeline, once, as a native engine makes its fixed pipelines at start: no pipeline
            // cache file of the old front end (a cache is a start-up saving, never a thing the resolver's correctness leans on).
            let pipeline = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Exec).map_err(|(_, e)| format!("desc resolve pipeline: {e}"));
            c.device.destroy_shader_module(module, None);
            Ok(Pipe { pipeline: pipeline?[0], layout, texture_probe })
        }
    })
    .as_ref()
    .map_err(|e| {
        crate::warn!("native_frame: the descriptor resolver kernel is unavailable: {e}");
        refusal::RESOLVER_UNAVAILABLE
    })
}

fn picture_push_fits(limit: u32) -> bool {
    // VUID-VkPushConstantRange-size-00298: size must be less than or equal to maxPushConstantsSize minus offset.
    limit >= 4 * rdna::kernels::RESOLVE_PC_DWORDS
}

pub(super) fn picture_pipeline() -> Result<(), &'static str> {
    if !picture_push_fits(ctx().limits.max_push_constants_size) {
        return Err("prt_picture_descriptor_push_limit");
    }
    pipe::<true, false>().map(|_| ()).map_err(|_| "prt_picture_descriptor_pipeline_unavailable")
}

#[test]
fn picture_resolver_uses_the_ordinary_push_range() {
    let bytes = 4 * rdna::kernels::RESOLVE_PC_DWORDS;
    assert!(picture_push_fits(bytes));
    assert!(!picture_push_fits(bytes - 1));
}

/// Whether the resolver kernel can run on this device (buffer addresses and its pipeline).
pub fn available() -> bool {
    pipe::<false, false>().is_ok()
}

type Buf = (vk::Buffer, vk::DeviceMemory, u64);

/// A pointer to mapped memory the resolver's lane owns (written by the one thread that records).
struct Mapped(*mut u8);
// SAFETY: the pointer is to a mapping this resolver made and frees; only the recording thread writes through it.
unsafe impl Send for Mapped {}

/// What the recorder says about the command being recorded, for batching: the command buffer's recording number (another one
/// after each submit) and the recorder's write epoch (the number of writes to buffers it was asked to order so far: any
/// command that writes memory, a CP write, fill or copy) when the command began (`start`, before it declared its uses) and
/// now (`now`, after).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stamp {
    pub recording: u64,
    pub start: u64,
    pub now: u64,
}

/// The batch the last dispatch of a lane resolves: while it is open (nothing it depends on changed), later commands add their
/// jobs to it.
struct Batch {
    cb: vk::CommandBuffer,
    recording: u64,
    /// The write epoch after the last command of the batch was recorded.
    epoch: u64,
    /// No command of the batch wrote memory (a command that does may have written a word a later command's chain follows, after
    /// the dispatch: nothing joins after it).
    clean: bool,
    ring: u64,
    uses: bool,
    runs_version: u64,
    keys: (u64, u32),
    keys_version: u64,
    /// Byte offset of the batch header in the job area.
    header: u64,
    jobs: u32,
}

fn free(b: Buf) {
    let c = ctx();
    unsafe {
        c.device.destroy_buffer(b.0, None);
        c.device.free_memory(b.1, None);
    }
}

/// One lane's recorder of descriptor resolves: its job area (made at the first use, a position that starts over with each
/// frame), its copy of the run table and the batch that is open.
#[derive(Default)]
pub struct Resolver {
    /// The job area: host-visible, device-addressable, indirect-argument usage; with its mapping.
    area: Option<(Buf, Mapped)>,
    at: u64,
    batch: Option<Batch>,
    /// The run table's device buffer (with its capacity in bytes) and the version of the arena's table it holds.
    runs: Option<(Buf, u64)>,
    runs_version: u64,
    runs_len: u32,
    /// Run table buffers replaced by larger ones, freed when the frame is complete.
    retired: Vec<Buf>,
    /// The ring of indirect arguments the args jobs write and the draws and dispatches read (`vkCmdDraw*Indirect*`,
    /// `vkCmdDispatchIndirect`): device-local, made at the first use; `args_at` is the next free byte, starting over each frame.
    args: Option<Buf>,
    args_at: u64,
    /// The ring that carries the CPU's bytes into a buffer a GPU read depends on (`StagedCopy`).
    staging: StagingRing,
}

/// Bytes of a lane's ring of indirect arguments: 8 MiB hold 400,000 indexed records; a frame past it is refused by name
/// (`indirect_args_ring_full`).
const ARGS_RING_BYTES: u64 = 8 << 20;

impl Resolver {
    pub fn new() -> Resolver {
        Resolver::default()
    }

    /// A new frame: the earlier one is complete, the job area starts over and replaced run tables are freed. The run table
    /// the device holds is sent again for the next frame's first resolve (the arena's table changes at a frame load).
    pub fn reset(&mut self) {
        self.at = 0;
        self.args_at = 0;
        self.batch = None;
        self.runs_version = 0;
        self.staging.reset();
        for b in self.retired.drain(..) {
            free(b);
        }
    }

    /// This lane's staging ring, for a `StagedCopy`.
    #[allow(dead_code)] // Used by the dispatch and draw recorders in part B.
    pub(super) fn staging(&mut self) -> &mut StagingRing {
        &mut self.staging
    }

    /// Whether more than half of a ring this lane fills is used (a live engine wraps its rings together, once every batch that
    /// reads them is done: `live::LiveGpu::reserve`). Two compares.
    pub fn pressed(&self) -> bool {
        self.args_at > ARGS_RING_BYTES / 2 || self.at > BUFFER_BYTES / 2
    }

    /// A place for `bytes` of indirect arguments in the frame's ring: (buffer, byte offset, device address of the place). A place
    /// is used once in a frame, so no earlier command reads what a later job writes. The offset is a multiple of 16 (Vulkan
    /// needs 4 for an indirect offset and a count offset).
    pub fn args_alloc(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.args_alloc_for::<false>(bytes)
    }

    /// A replay recorder selects this form for its whole lifetime. The
    /// frame-owned argument ranges are immutable after the resolver writes.
    pub(super) fn args_alloc_for<const READBACK: bool>(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        // A range of more than half the ring (an index rewrite of a very long draw, `draw::indexform`) is not put in it: it gets a buffer of its own, sized to
        // it, freed with the frame like a replaced run table (`reset`). No cap on the draw's length except what the device can allocate
        // (`indirect_args_ring_full` names a refused allocation).
        if bytes > ARGS_RING_BYTES / 2 {
            let c = ctx();
            let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
            if READBACK {
                usage |= vk::BufferUsageFlags::TRANSFER_SRC;
            }
            let (b, m, a) = c.device_buffer_addressed(bytes, usage).map_err(|_| refusal::ARGS_RING_FULL)?;
            if a == 0 {
                free((b, m, 0));
                return Err(refusal::RESOLVER_UNAVAILABLE);
            }
            self.retired.push((b, m, a));
            return Ok((b, 0, a));
        }
        if self.args.is_none() {
            let c = ctx();
            // INDEX_BUFFER: the ranges the index forms write (`draw::indexform`) are bound as index buffers (Vulkan, vkCmdBindIndexBuffer:
            // "buffer must have been created with the VK_BUFFER_USAGE_INDEX_BUFFER_BIT flag").
            let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
            // Vulkan VUID-vkCmdCopyBuffer-srcBuffer-00118: srcBuffer "must
            // have been created with VK_BUFFER_USAGE_TRANSFER_SRC_BIT".
            if READBACK {
                usage |= vk::BufferUsageFlags::TRANSFER_SRC;
            }
            let (b, m, a) = c.device_buffer_addressed(ARGS_RING_BYTES, usage).map_err(|_| refusal::ARGS_RING_FULL)?;
            if a == 0 {
                free((b, m, 0));
                return Err(refusal::RESOLVER_UNAVAILABLE);
            }
            self.args = Some((b, m, a));
        }
        let (b, _, a) = self.args.expect("made above");
        let at = self.args_at.next_multiple_of(16);
        let end = at.checked_add(bytes).ok_or(refusal::ARGS_RING_FULL)?;
        if end > ARGS_RING_BYTES {
            return Err(refusal::ARGS_RING_FULL);
        }
        self.args_at = end;
        Ok((b, at, a + at))
    }

    fn job_area(&mut self) -> Result<(vk::Buffer, u64, *mut u8), &'static str> {
        if let Some(((b, _, a), p)) = &self.area {
            return Ok((*b, *a, p.0));
        }
        let c = ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER;
        let (b, m, p) = c.host_buffer(BUFFER_BYTES, usage).map_err(|_| refusal::RESOLVER_FULL)?;
        let a = c.buffer_address(b);
        if a == 0 {
            free((b, m, 0));
            return Err(refusal::RESOLVER_UNAVAILABLE);
        }
        self.area = Some(((b, m, a), Mapped(p)));
        Ok((b, a, p))
    }

    /// Sends the run table to the device if the arena's changed since the last send (inside `record`, in stream order).
    /// Returns the table's address.
    fn upload_runs(&mut self, cb: vk::CommandBuffer, table: &DeviceRuns) -> Result<u64, &'static str> {
        let c = ctx();
        let need = (table.runs.len() as u64 * 4 * u64::from(rdna::kernels::RESOLVE_RUN_DWORDS)).max(64).next_power_of_two();
        if self.runs.as_ref().is_none_or(|r| r.1 < need) {
            let (b, m, a) = c.device_buffer_addressed(need, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST).map_err(|_| refusal::RESOLVER_FULL)?;
            if a == 0 {
                free((b, m, 0));
                return Err(refusal::RESOLVER_UNAVAILABLE);
            }
            if let Some((old, _)) = self.runs.replace(((b, m, a), need)) {
                // Earlier commands of the frame may still read it.
                self.retired.push(old);
            }
            self.runs_version = 0;
        }
        let ((buffer, _, addr), _) = self.runs.as_ref().expect("made above");
        if self.runs_version != table.version {
            // The earlier resolves of the stream read the old table: the update waits for them.
            let war = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::empty())
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            let bytes: Vec<u8> = run_records(&table.runs).iter().flat_map(|w| w.to_le_bytes()).collect();
            {
                let mut s = STATS.lock();
                s.barriers += 1;
                s.bytes += bytes.len() as u64;
            }
            unsafe {
                c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&war));
                for (k, chunk) in bytes.chunks(65536).enumerate() {
                    c.device.cmd_update_buffer(cb, *buffer, 65536 * k as u64, chunk);
                }
            }
            self.runs_version = table.version;
            self.runs_len = table.runs.len() as u32;
        }
        Ok(*addr)
    }

    /// Whether a command with `jobs` more jobs, recorded now, would join the open batch (no dispatch of its own, so it may be
    /// recorded inside a rendering instance). The batch's dispatch resolves every job at the point of the stream where it was
    /// recorded, so a job can join only if everything its chains read is what it would read at its own command:
    /// * the same command buffer and recording (no submit between), the same refusal ring, USE flag, run table (its version, as
    ///   uploaded) and key table (address, size and its CPU-side version: no entry or layout change since the batch's flush, and
    ///   none queued);
    /// * no memory was written since the batch's last command was recorded (the recorder's write epoch now is the epoch then:
    ///   this command declared no write either, neither its own nor a CP write it needed first), and no command of the batch
    ///   writes memory (its epoch moved while it was recorded, `Stamp::start` to `Stamp::now`): a chain follows pointers through
    ///   guest memory, and any write may have made one;
    /// * the job area has room.
    /// Ends the open batch: the next record begins a batch (and so a dispatch, with its barriers) of its own, which runs after every dispatch
    /// recorded so far. A job that reads what an earlier job of the same command wrote (the second phase of the scanning index form) is recorded so.
    pub fn close_batch(&mut self) {
        self.batch = None;
    }

    pub fn joins(&self, cb: vk::CommandBuffer, stamp: Stamp, jobs: usize, ring: u64, runs: &DeviceRuns, uses: bool) -> bool {
        let Some(b) = &self.batch else { return false };
        let Ok(t) = super::bindless::table() else { return false };
        let room = self.at + (jobs as u64) * 4 * u64::from(rdna::kernels::RESOLVE_JOB_DWORDS) <= BUFFER_BYTES;
        b.cb == cb
            && b.recording == stamp.recording
            && b.clean
            && b.epoch == stamp.now
            && b.ring == ring
            && b.uses == uses
            && b.runs_version == runs.version
            && self.runs_version == runs.version
            && b.keys == t.key_table()
            && b.keys_version == t.key_version()
            && !t.keys_pending()
            && room
    }

    /// Records the resolve of `jobs` before the command at `seq` on `queue`, as part of a batch: it joins the open batch if
    /// [`Resolver::joins`] (Ok(false): nothing recorded, the batch's dispatch does it), else it begins a new one (Ok(true)): the
    /// run table and the key table brought up to date in the stream, the header and job records written, the kernel dispatched
    /// indirectly, the writes made visible to the commands that follow. A new batch is recorded outside a rendering instance.
    /// `ring` is the refusal ring's device address; `uses`: the kernel appends USE entries (replay and test builds).
    #[allow(clippy::too_many_arguments)]
    pub fn record(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: Stamp, seq: u32, queue: u32, ring: u64, runs: &DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        self.record_variant::<false, false, false>(cb, jobs, stamp, seq, queue, ring, runs, uses, 0, &[], None, 0, None)
    }

    pub(super) fn record_pictures(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: Stamp, seq: u32, queue: u32, ring: u64, runs: &DeviceRuns, picture_ring: u64) -> Result<bool, &'static str> {
        self.record_variant::<true, false, false>(cb, jobs, stamp, seq, queue, ring, runs, true, picture_ring, &[], None, 0, None)
    }

    #[inline(always)]
    pub(super) fn record_pictures_with(
        &mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: Stamp, seq: u32, queue: u32,
        ring: u64, runs: &DeviceRuns, picture_ring: u64, evidence: Option<PictureJobEvidence<'_>>,
    ) -> Result<bool, &'static str> {
        self.record_picture_variant::<false>(cb, jobs, stamp, seq, queue, ring, runs,
            picture_ring, &[], 0, None, evidence)
    }

    fn record_picture_variant<const PROBE: bool>(
        &mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: Stamp, seq: u32, queue: u32,
        ring: u64, runs: &DeviceRuns, picture_ring: u64, probe: &[(usize, u64)], dispatch_marker: u64,
        publication: Option<&mut Option<TexturePublication>>, evidence: Option<PictureJobEvidence<'_>>,
    ) -> Result<bool, &'static str> {
        let Some((mut evidence, mut input)) = evidence.and_then(|evidence| {
            let input = evidence.visits.image_input(PICTURE_RECORD_ROW, PICTURE_RECORD_ROW.prerequisite)?;
            Some((evidence, input))
        }) else {
            return self.record_variant::<true, PROBE, false>(cb, jobs, stamp, seq, queue, ring,
                runs, true, picture_ring, probe, None, dispatch_marker, publication);
        };
        input.class = "native_record";
        let run = input.run;
        let mut batch = rdna::seal::WitnessBatch::default();
        let recorded = self.take_picture_record(
            &mut Evaluation::<rdna::seal::On>::begin(&mut batch, || input),
            |resolver| resolver.record_variant::<true, PROBE, true>(cb, jobs, stamp, seq, queue, ring,
                runs, true, picture_ring, probe, Some(&mut evidence), dispatch_marker, publication),
        );
        evidence.visits.push_image_batch(batch);
        if recorded == Ok(true) {
            evidence.visits.set_picture_writer(super::prtpics::descriptor::PictureWriter {
                run, queue, seq, address: picture_ring, recording: stamp.recording,
            });
        }
        recorded
    }

    fn decide_picture_record<P: EvaluationPolicy>(
        &mut self, evaluation: &mut Evaluation<'_, P>,
        record: impl FnOnce(&mut Self) -> Result<bool, &'static str>,
    ) -> Result<bool, &'static str> {
        match record(self) {
            // The picture loop never passes an empty chunk and picture
            // dispatches never take Resolver::joins.
            Ok(true) => rdna::decide!(P, evaluation, "image.picture.record.dispatched", Ok(true)),
            Ok(false) => Ok(false),
            Err(why) => rdna::decide!(P, evaluation, "image.picture.record.refused", Err(why)),
        }
    }

    fn take_picture_record<P: EvaluationPolicy>(
        &mut self, evaluation: &mut Evaluation<'_, P>,
        record: impl FnOnce(&mut Self) -> Result<bool, &'static str>,
    ) -> Result<bool, &'static str> {
        let result = self.decide_picture_record(evaluation, record);
        rdna::consume_decision!(P, evaluation, "image.picture.record.consume", result)
    }

    /// A probed batch always records its own dispatch when nonempty.
    /// Its output addresses belong to individual jobs in this batch.
    pub(super) fn record_table_probe(
        &mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: Stamp, seq: u32, queue: u32,
        ring: u64, runs: &DeviceRuns, uses: bool, picture_ring: Option<u64>, probe: &[(usize, u64)], dispatch_marker: u64,
        evidence: Option<PictureJobEvidence<'_>>,
    ) -> Result<(bool, Option<TexturePublication>), &'static str> {
        let mut publication = None;
        let recorded = if let Some(pictures) = picture_ring {
            if pipe::<true, true>().is_ok() {
                self.record_picture_variant::<true>(cb, jobs, stamp, seq, queue, ring, runs,
                    pictures, probe, dispatch_marker, Some(&mut publication), evidence)
            } else {
                // An unavailable diagnostic shader leaves the native picture route.
                self.record_pictures_with(cb, jobs, stamp, seq, queue, ring, runs, pictures, evidence)
            }
        } else if pipe::<false, true>().is_ok() {
            self.record_variant::<false, true, false>(cb, jobs, stamp, seq, queue, ring, runs, uses,
                0, probe, None, dispatch_marker, Some(&mut publication))
        } else {
            self.record(cb, jobs, stamp, seq, queue, ring, runs, uses)
        }?;
        Ok((recorded, publication))
    }

    fn record_variant<const PICTURES: bool, const TABLE_PROBE: bool, const OBSERVE: bool>(
        &mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: Stamp, seq: u32, queue: u32,
        ring: u64, runs: &DeviceRuns, uses: bool, picture_ring: u64, probe: &[(usize, u64)],
        mut evidence: Option<&mut PictureJobEvidence<'_>>,
        dispatch_marker: u64, publication: Option<&mut Option<TexturePublication>>,
    ) -> Result<bool, &'static str> {
        if jobs.is_empty() {
            return Ok(false);
        }
        if ring == 0 {
            return Err(refusal::NO_RING);
        }
        let pipe = pipe::<PICTURES, TABLE_PROBE>()?;
        let c = ctx();
        let mut words: Vec<u32> = Vec::with_capacity(jobs.len() * rdna::kernels::RESOLVE_JOB_DWORDS as usize);
        for j in jobs {
            let block_addr = c.buffer_address(j.block.0) + j.block.1;
            let encoded = if OBSERVE {
                evidence.as_deref_mut().expect("picture job evidence").encode(j, block_addr, seq, queue)
            } else {
                encode(j, block_addr, seq, queue)
            };
            words.extend(encoded?);
        }
        if TABLE_PROBE {
            for &(index, address) in probe {
                let job = jobs.get(index).ok_or(refusal::REFUSED)?;
                if job.kind != Kind::Image && !job.args.as_ref().is_some_and(|args| {
                    args.form == rdna::kernels::ARGS_FORM_DISPATCH && args.count == 1
                }) {
                    return Err(refusal::REFUSED);
                }
                let offset = index * rdna::kernels::RESOLVE_JOB_DWORDS as usize;
                words[offset + 14] = address as u32;
                words[offset + 15] = (address >> 32) as u32;
            }
        }
        let bytes = words.len() as u64 * 4;
        let (buffer, base, ptr) = self.job_area()?;
        let joined = !PICTURES && !TABLE_PROBE && self.joins(cb, stamp, jobs.len(), ring, runs, uses);
        let header_words = if PICTURES { rdna::kernels::RESOLVE_PICTURE_HEADER_DWORDS } else { rdna::kernels::RESOLVE_HEADER_DWORDS };
        let probe_words = if TABLE_PROBE { rdna::kernels::RESOLVE_PROBE_HEADER_DWORDS } else { 0 };
        let header_bytes = 4 * u64::from(header_words + probe_words);
        if joined {
            let b = self.batch.as_mut().expect("joins says there is one");
            let at = self.at;
            if at + bytes > BUFFER_BYTES {
                return Err(refusal::RESOLVER_FULL);
            }
            // SAFETY: `[at, at + bytes)` lies in the mapped area (checked above), after the records the open batch holds.
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr.add(at as usize), bytes as usize) };
            b.jobs += jobs.len() as u32;
            b.epoch = stamp.now;
            b.clean &= stamp.now == stamp.start;
            self.at = at + bytes;
            let n = b.jobs;
            let hp = unsafe { ptr.add(b.header as usize) }.cast::<u32>();
            // SAFETY: the header is inside the area; the group count first, then the job count the kernel checks against.
            unsafe {
                hp.write(n.div_ceil(rdna::kernels::RESOLVE_LOCAL_SIZE));
                hp.add(3).write(n);
            }
            let mut s = STATS.lock();
            s.commands += 1;
            s.jobs += jobs.len() as u64;
            s.bytes += bytes;
            return Ok(false);
        }
        let header = self.at.next_multiple_of(16);
        if header + header_bytes + bytes > BUFFER_BYTES {
            return Err(refusal::RESOLVER_FULL);
        }
        let runs_addr = self.upload_runs(cb, runs)?;
        // The key table (C4): the entry writes the CPU queued, in stream order, before the lookup reads them.
        let (keys, key_cap, keys_version) = {
            let mut t = super::bindless::table().map_err(|_| refusal::RESOLVER_UNAVAILABLE)?;
            if t.keys_pending() {
                let war = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::empty())
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                unsafe { c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&war)) };
                STATS.lock().barriers += 1;
                t.flush_keys(cb);
            }
            let (k, cap) = t.key_table();
            if TABLE_PROBE && !probe.is_empty() && let Some(publication) = publication && let Some(seal) = pipe.texture_probe {
                // Captured under the same lock as the exact publication
                // this resolver dispatch reads. Rebinds later in the
                // command stream cannot replace these view identities.
                *publication = Some(TexturePublication {
                    seal, version: t.key_version(),
                    views: if probe.iter().any(|&(index, _)| jobs[index].kind == Kind::Image) {
                        t.published_views()
                    } else {
                        Default::default()
                    },
                });
            }
            (k, cap, t.key_version())
        };
        if keys == 0 {
            return Err(refusal::RESOLVER_UNAVAILABLE);
        }
        // The header `{groups, 1, 1, jobs}`, then the records: written before the submit, read when the dispatch executes.
        // SAFETY: `[header, header + header_bytes + bytes)` lies in the mapped area (checked above) and in no other batch.
        unsafe {
            let hp = ptr.add(header as usize).cast::<u32>();
            hp.write(jobs.len().div_ceil(rdna::kernels::RESOLVE_LOCAL_SIZE as usize) as u32);
            hp.add(1).write(1);
            hp.add(2).write(1);
            hp.add(3).write(jobs.len() as u32);
            if PICTURES {
                hp.add(4).write(picture_ring as u32);
                hp.add(5).write((picture_ring >> 32) as u32);
            }
            if TABLE_PROBE {
                hp.add(header_words as usize).write(dispatch_marker as u32);
                hp.add(header_words as usize + 1).write((dispatch_marker >> 32) as u32);
            }
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr.add((header + header_bytes) as usize), bytes as usize);
        }
        let header_addr = base + header;
        let pc_words: [u32; rdna::kernels::RESOLVE_PC_DWORDS as usize] = [
            header_addr as u32,
            (header_addr >> 32) as u32,
            0,
            ring as u32,
            (ring >> 32) as u32,
            0,
            0,
            runs_addr as u32,
            (runs_addr >> 32) as u32,
            self.runs_len,
            keys as u32,
            (keys >> 32) as u32,
            key_cap,
            u32::from(uses),
        ];
        let pc: Vec<u8> = pc_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        // Before: every earlier write (shader, copy, the table updates above) is visible to the kernel. After: the kernel's
        // writes (the commands' blocks, the ring) and everything before it are visible to the commands that follow.
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe {
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            c.device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            c.device.cmd_dispatch_indirect(cb, buffer, header);
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
        }
        self.at = header + header_bytes + bytes;
        // Marker-only batches may still take additional ordinary jobs.
        // Their job records use zero observation addresses and extending
        // the count leaves the dispatch's own marker address untouched.
        self.batch = (!PICTURES && (!TABLE_PROBE || probe.is_empty())).then_some(Batch {
            cb,
            recording: stamp.recording,
            epoch: stamp.now,
            clean: stamp.now == stamp.start,
            ring,
            uses,
            runs_version: runs.version,
            keys: (keys, key_cap),
            keys_version,
            header,
            jobs: jobs.len() as u32,
        });
        let mut s = STATS.lock();
        s.commands += 1;
        s.jobs += jobs.len() as u64;
        s.bytes += bytes + header_bytes + pc.len() as u64;
        s.dispatches += 1;
        s.barriers += 2;
        Ok(true)
    }
}

impl Drop for Resolver {
    fn drop(&mut self) {
        for b in self.retired.drain(..) {
            free(b);
        }
        if let Some((b, _)) = self.area.take() {
            free(b);
        }
        if let Some((b, _)) = self.runs.take() {
            free(b);
        }
        if let Some(b) = self.args.take() {
            free(b);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The replay's want rows and the strict check after the fence
// ---------------------------------------------------------------------------------------------

use super::issue::seam::{Ctx, Hole, Unrun};
use super::ring::{FencedResolverUses, RING_TAINTS_AFTER, UseEntry};
use parking_lot::Mutex;
use std::collections::{BTreeSet, HashMap};

/// What the CPU's own books held at one resolve (a command that records jobs in a replay): the strict check after the fence
/// asks them about what the device resolved, as they were then, not as they are at the end of the frame.
struct Mark {
    /// How many notes the unrun log held (`Unrun::log`): a note made later is not before this command.
    log_len: usize,
    /// The skipped commands of unknown writes so far (`Unrun::unknown`).
    unknown: u64,
    /// The image slots (binding, index) whose surface's contents the image store did not prove, with the hole name, the
    /// surface base and the first level that fails.
    images: HashMap<(u32, u32), (&'static str, u64, u32)>,
}

static MARKS: Mutex<Option<HashMap<(u32, u64), Mark>>> = Mutex::new(None);

type ImageEvidence = HashMap<(u32, u32), std::sync::Arc<super::issue::allwhy::Evidence>>;
static OBSERVED_USES: Mutex<Option<HashMap<(u32, u64), ImageEvidence>>> = Mutex::new(None);

/// Hold the replay-only writer cutoff beside the original deferred resolver mark.
/// Selected by the caller's static WhatIf policy before constructing any evidence.
pub(super) fn note_writer_prefix(cx: &Ctx<'_>, at: &At, opcode: u32, command: Option<&super::issue::allwhy::Evidence>) {
    if let Some(command) = command {
        use super::issue::allwhy::writer_log::WriterOwner;
        command.mark_resolver_writer_read(cx.unrun.what_if_replay_book(), WriterOwner { at: *at, opcode });
    }
}

/// A command with `jobs` was recorded in a replay: what the CPU's books say now, for the strict check after the fence. Only an
/// image job needs the image store's proof of every live slot's surface (the device picks the slot); a buffer or a load needs the
/// unrun log's length.
pub fn note_proofs<const ALL_WHY: bool>(cx: &mut Ctx<'_>, at: &At, jobs: &[Job], command: Option<&super::issue::allwhy::Evidence>) {
    let Some(book) = cx.unrun.book() else { return };
    let (log_len, unknown) = (book.log_len(), book.unknown());
    let mut images = HashMap::new();
    let mut observed = ALL_WHY.then(ImageEvidence::new);
    if jobs.iter().any(|j| j.kind == Kind::Image) {
        if let Some(t) = super::bindless::existing() {
            // One answer for each distinct view of a surface (many slots look at the same levels).
            let mut seen: HashMap<(u64, (u32, u32), (u32, u32)), Option<(&'static str, u32)>> = HashMap::new();
            let mut evidence_cache = ALL_WHY.then(HashMap::new);
            for (slot, v) in t.slot_views() {
                if ALL_WHY {
                    let evidence = evidence_cache.as_mut().expect("run-all evidence").entry((v.base, v.levels, v.layers)).or_insert_with(|| {
                        let mut evidence = command.expect("run-all evidence").related();
                        let hi = v.levels.0.saturating_add(v.levels.1.max(1) - 1);
                        cx.images.observe_image_reads(v.base, v.levels.0, hi, v.layers, &mut evidence);
                        if cx.images.replay_map_order_unproven(v.base, None) {
                            evidence.replay_map_order_taint();
                        }
                        std::sync::Arc::new(evidence)
                    });
                    observed.as_mut().expect("run-all evidence").insert((slot.binding, slot.index), std::sync::Arc::clone(evidence));
                }
                let p = *seen.entry((v.base, v.levels, v.layers)).or_insert_with(|| {
                    let hi = v.levels.0.saturating_add(v.levels.1.max(1) - 1);
                    cx.images.unproven_contents(v.base, v.levels.0, hi, v.layers)
                });
                if let Some((name, level)) = p {
                    images.insert((slot.binding, slot.index), (name, v.base, level));
                }
            }
        }
    }
    MARKS.lock().get_or_insert_with(Default::default).insert((at.queue, at.seq), Mark { log_len, unknown, images });
    if ALL_WHY {
        let observed = observed.expect("run-all evidence");
        if !observed.is_empty() {
            OBSERVED_USES.lock().get_or_insert_with(Default::default).insert((at.queue, at.seq), observed);
        }
    }
}

const USE_PROOF_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "resolve.rs::strict_check_observed", check: "image.fence.use_proof",
    part: "0", prerequisite: "fenced USE entry and command-time mark",
};
const PREFIX_ROW: RowKey<'static> = RowKey {
    check: "image.fence.writer_prefix", prerequisite: "buffer/load USE and command-time prefix", ..USE_PROOF_ROW
};
const SELECTED_SLOT_ROW: RowKey<'static> = RowKey {
    check: "image.fence.observed_stencil_or_colour_slot", prerequisite: "image USE refers to a selected slot", ..USE_PROOF_ROW
};

const GLOBAL_TAINT_ROW: RowKey<'static> = RowKey {
    check: "image.fence.global_taint", prerequisite: "first actual resolver failure", ..USE_PROOF_ROW
};

struct UseSeal<'a> {
    capture: &'a FencedResolverUses,
    run: rdna::seal::Run,
    class: fn(RowKey<'static>, &UseEntry) -> &'static str,
    proof: rdna::seal::WitnessBatch,
    prefix: rdna::seal::WitnessBatch,
    slot: rdna::seal::WitnessBatch,
    taint: rdna::seal::WitnessBatch,
    complete: bool,
}

impl<'a> UseSeal<'a> {
    fn replay(capture: &'a FencedResolverUses) -> Self {
        Self {
            capture, run: rdna::seal::Run::Replay { capture: capture.capture },
            class: |_, _| "captured_fenced_use", proof: Default::default(), prefix: Default::default(), slot: Default::default(),
            taint: Default::default(), complete: false,
        }
    }

    fn input(&self, row: RowKey<'static>, entry: &UseEntry, index: usize) -> Option<rdna::seal::Input> {
        use rdna::seal::{Input, Occurrence, Provenance, Run, WriterInput};
        let (writer_entry, bytes) = self.capture.entries.get(index)?;
        if writer_entry != entry {
            return None;
        }
        let writer = At { queue: entry.queue, submit: 0, packet: 0, seq: u64::from(entry.seq) }.cmd();
        let fence_epoch = self.capture.fence_epoch;
        // The reserved consumer command is the host fence, after all guest
        // commands. The canonical slot also orders writes by the same command.
        let fenced = Occurrence { command: u64::MAX, version: bytes.start, generation: self.capture.capture };
        Some(Input {
            row, run: self.run, occurrence: fenced,
            scenario: if self.run == Run::Fixture { "resolver_fixture" } else { "resolver_fenced" },
            class: (self.class)(row, entry),
            provenance: Provenance::Tainted(WriterInput {
                writer: Occurrence { command: writer, ..fenced }, bytes: bytes.clone(), fence_epoch, run: self.run,
            }),
            device_offer: 0, specialization: "canonical resolver USE",
        })
    }
}

#[inline(always)]
fn decide_writer_prefix<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, u: &UseEntry, mark: &Mark, unrun: &Unrun,
) -> Option<Hole> {
    let end = u.addr.saturating_add(u.extra);
    let writer = unrun.log[..mark.log_len.min(unrun.log.len())].iter()
        .filter(|&&(s, e, _, _)| s < end && u.addr < e).map(|&(_, _, c, _)| c).min();
    match writer {
        Some(c) => {
            let mut h = Hole::new(super::compute::refusal::UNRUN_WRITER_READ, u.addr);
            h.detail = Some(super::compute::cmd_seq(c).min(u64::from(u32::MAX - 1)) as u32);
            rdna::decide!(P, evaluation, "image.resolver.prefix.writer", Some(h))
        }
        None if mark.unknown > 0 => {
            let mut h = Hole::new(super::compute::refusal::UNRUN_WRITER_READ, u.addr);
            h.detail = Some(mark.unknown.min(u64::from(u32::MAX)) as u32);
            rdna::decide!(P, evaluation, "image.resolver.prefix.unknown", Some(h))
        }
        None => rdna::decide!(P, evaluation, "image.resolver.prefix.clear", None),
    }
}

#[inline(always)]
fn take_writer_prefix<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, u: &UseEntry, mark: &Mark, unrun: &Unrun,
) -> Option<Hole> {
    let hole = decide_writer_prefix(evaluation, u, mark, unrun);
    rdna::consume_decision!(P, evaluation, "image.resolver.prefix.consume", hole)
}

#[inline(always)]
fn decide_selected_slot<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, u: &UseEntry, mark: &Mark,
) -> Option<Hole> {
    match mark.images.get(&(u.addr as u32, u.extra as u32)) {
        Some(&(name, base, level)) => {
            let mut h = Hole::new(name, base);
            h.detail = Some(level);
            rdna::decide!(P, evaluation, "image.resolver.slot.unproven", Some(h))
        }
        None => rdna::decide!(P, evaluation, "image.resolver.slot.proven", None),
    }
}

#[inline(always)]
fn take_selected_slot<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, u: &UseEntry, mark: &Mark,
) -> Option<Hole> {
    let hole = decide_selected_slot(evaluation, u, mark);
    rdna::consume_decision!(P, evaluation, "image.resolver.slot.consume", hole)
}

#[inline(always)]
fn decide_marked_use<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, u: &UseEntry, mark: &Mark,
    buffer: impl FnOnce(&UseEntry, &Mark) -> Option<Hole>,
    image: impl FnOnce(&UseEntry, &Mark) -> Option<Hole>,
) -> Option<Hole> {
    let checked = match u.code {
        rc::USE_BUFFER | rc::USE_LOAD => buffer(u, mark),
        rc::USE_IMAGE => image(u, mark),
        // This census USE code supplies no resource read to prove.
        c if c == rdna::kernels::USE_POINTER_CANONICAL => return None,
        _ => return Some(Hole::new("ring_use_unknown", u.addr)),
    };
    match checked {
        Some(hole) => rdna::decide!(P, evaluation, "image.resolver.use.refused", Some(hole)),
        None => rdna::decide!(P, evaluation, "image.resolver.use.proven", None),
    }
}

#[inline(always)]
fn take_marked_use<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, u: &UseEntry, mark: &Mark,
    buffer: impl FnOnce(&UseEntry, &Mark) -> Option<Hole>,
    image: impl FnOnce(&UseEntry, &Mark) -> Option<Hole>,
) -> Option<Hole> {
    let hole = decide_marked_use(evaluation, u, mark, buffer, image);
    rdna::consume_decision!(P, evaluation, "image.resolver.use.consume", hole)
}

fn captured_use(evidence: &mut UseSeal<'_>, index: usize, u: &UseEntry, mark: &Mark, unrun: &Unrun) -> Option<Hole> {
    use rdna::seal::On;
    let use_input = evidence.input(USE_PROOF_ROW, u, index);
    let prefix_input = matches!(u.code, rc::USE_BUFFER | rc::USE_LOAD)
        .then(|| evidence.input(PREFIX_ROW, u, index)).flatten();
    let slot_input = (u.code == rc::USE_IMAGE)
        .then(|| evidence.input(SELECTED_SLOT_ROW, u, index)).flatten();
    let prefix = &mut evidence.prefix;
    let slot = &mut evidence.slot;
    let buffer = |u: &UseEntry, mark: &Mark| match prefix_input {
        Some(input) => take_writer_prefix(&mut Evaluation::<On>::begin(prefix, || input), u, mark, unrun),
        None => take_writer_prefix(&mut Evaluation::<SealOff>::off(), u, mark, unrun),
    };
    let image = |u: &UseEntry, mark: &Mark| match slot_input {
        Some(input) => take_selected_slot(&mut Evaluation::<On>::begin(slot, || input), u, mark),
        None => take_selected_slot(&mut Evaluation::<SealOff>::off(), u, mark),
    };
    match use_input {
        Some(input) => take_marked_use(&mut Evaluation::<On>::begin(&mut evidence.proof, || input), u, mark, buffer, image),
        None => take_marked_use(&mut Evaluation::<SealOff>::off(), u, mark, buffer, image),
    }
}

#[inline(always)]
fn decide_global_taint<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, first: Option<u32>,
) -> Option<Hole> {
    match first {
        Some(seq) => rdna::decide!(P, evaluation, "image.resolver.taint.first_failure",
            Some(Hole::new(format!("{RING_TAINTS_AFTER}:{seq}"), 0))),
        None => rdna::decide!(P, evaluation, "image.resolver.taint.clean", None),
    }
}

#[inline(always)]
fn take_global_taint<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, first: Option<u32>,
) -> Option<Hole> {
    let hole = decide_global_taint(evaluation, first);
    rdna::consume_decision!(P, evaluation, "image.resolver.taint.consume", hole)
}

/// Diagnostic prefix only. The caller waited for the ring and rejected its
/// errors and overflow. Keep marks and notes intact for the final strict check.
pub(super) fn strict_prefix_clean(uses: &[UseEntry], unrun: &Unrun) -> bool {
    let marks = MARKS.lock();
    uses.iter().all(|u| {
        let Some(mark) = marks.as_ref().and_then(|m| m.get(&(u.queue, u64::from(u.seq)))) else {
            return false;
        };
        take_marked_use(&mut Evaluation::<SealOff>::off(), u, mark,
            |u, mark| take_writer_prefix(&mut Evaluation::<SealOff>::off(), u, mark, unrun),
            |u, mark| take_selected_slot(&mut Evaluation::<SealOff>::off(), u, mark)).is_none()
    })
}

/// The strict check of a replay after the frame's fence: each USE entry (what a GPU-resolved read bound) against the CPU's own
/// books as they were at its command. A read the CPU would have refused is named by the CPU's own hole (`unrun_writer_read`
/// for a buffer or a load, the image store's name for a surface), and the first such command gives `ring_taints_after:<seq>`
/// (every picture from it on rests on a read the books do not prove). The marks are consumed.
pub fn strict_check(uses: &[UseEntry], unrun: &Unrun) -> Vec<Hole> {
    strict_check_into::<false, false>(uses, unrun, None, None)
}

pub(super) fn strict_check_observed(uses: &[UseEntry], unrun: &Unrun, frame: &mut super::issue::allwhy::Frame) -> Vec<Hole> {
    strict_check_into::<true, false>(uses, unrun, Some(frame), None)
}

pub(super) fn strict_check_what_if(
    uses: &[UseEntry], unrun: &Unrun, frame: &mut super::issue::allwhy::Frame, complete_uses: bool,
    capture: Option<&FencedResolverUses>,
) -> (Vec<Hole>, super::issue::allwhy::what_if::wifimg::Visits, Option<[rdna::seal::WitnessBatch; 4]>) {
    use super::issue::allwhy::what_if::wifimg as w;
    let mut visits = w::Visits::default();
    let mut seal = capture.map(|capture| UseSeal { complete: complete_uses, ..UseSeal::replay(capture) });
    let checked = strict_check_into::<true, true>(uses, unrun, Some(frame), seal.as_mut());
    if !complete_uses {
        w::fence::residual(&mut visits, w::fence::GLOBAL_TAINT, "canonical_ring_dropped_resolver_entries", None);
    }
    (checked, visits, seal.map(|seal| [seal.proof, seal.prefix, seal.slot, seal.taint]))
}

fn strict_check_into<const ALL_WHY: bool, const OBSERVE: bool>(
    uses: &[UseEntry], unrun: &Unrun, mut frame: Option<&mut super::issue::allwhy::Frame>,
    mut seal: Option<&mut UseSeal<'_>>,
) -> Vec<Hole> {
    let marks = MARKS.lock().take().unwrap_or_default();
    let observed = ALL_WHY.then(|| OBSERVED_USES.lock().take().unwrap_or_default());
    let mut out = Vec::new();
    let mut first: Option<u32> = None;
    let mut first_use = None;
    for (index, u) in uses.iter().enumerate() {
        if ALL_WHY && u.code == rc::USE_IMAGE {
            if let Some(evidence) = observed.as_ref()
                .and_then(|marks| marks.get(&(u.queue, u64::from(u.seq))))
                .and_then(|slots| slots.get(&(u.addr as u32, u.extra as u32)))
            {
                frame.as_mut().expect("run-all frame").fenced_evidence(u.queue, u64::from(u.seq), evidence);
            }
        }
        let mark = marks.get(&(u.queue, u64::from(u.seq)));
        let hole = match mark {
            // A GPU-resolved read the walk made no note for: nothing proves it.
            None => Some(Hole::new("ring_use_unmarked", u.addr)),
            Some(mark) => match if OBSERVE { seal.as_deref_mut() } else { None } {
                Some(seal) => captured_use(seal, index, u, mark, unrun),
                None => take_marked_use(&mut Evaluation::<SealOff>::off(), u, mark,
                    |u, mark| take_writer_prefix(&mut Evaluation::<SealOff>::off(), u, mark, unrun),
                    |u, mark| take_selected_slot(&mut Evaluation::<SealOff>::off(), u, mark)),
            },
        };
        if let Some(mut h) = hole {
            h.at = Some(At { queue: u.queue, submit: 0, packet: u.addr, seq: u64::from(u.seq) });
            if ALL_WHY {
                let writers = marks.get(&(u.queue, u64::from(u.seq))).and_then(|m| {
                    matches!(u.code, rc::USE_BUFFER | rc::USE_LOAD)
                        .then(|| frame.as_ref().expect("run-all frame").prefix_writers(m.log_len, u.addr, u.addr.saturating_add(u.extra)))
                });
                frame.as_mut().expect("run-all frame").fenced(&h, writers);
            }
            if OBSERVE && first.is_none_or(|seq| u.seq < seq) {
                first_use = Some(index);
            }
            first = Some(first.map_or(u.seq, |f| f.min(u.seq)));
            out.push(h);
        }
    }
    // On a complete canonical ring, the first failing entry is the
    // decisive writer. A clean result consumes the final checked entry and
    // the accumulated absence of any preceding failed check in this fence.
    let taint = match if OBSERVE { seal } else { None } {
        Some(seal) if seal.complete => {
            let input = first_use.or_else(|| uses.len().checked_sub(1))
                .and_then(|index| seal.input(GLOBAL_TAINT_ROW, &uses[index], index));
            match input {
                Some(input) => take_global_taint(&mut Evaluation::<rdna::seal::On>::begin(&mut seal.taint, || input), first),
                None => take_global_taint(&mut Evaluation::<SealOff>::off(), first),
            }
        }
        _ => take_global_taint(&mut Evaluation::<SealOff>::off(), first),
    };
    if let Some(hole) = taint {
        if ALL_WHY {
            frame.as_mut().expect("run-all frame").fenced(&hole, None);
        }
        out.push(hole);
    }
    out
}

pub(crate) mod validation;

#[cfg(test)]
pub(super) mod tests {
    #[test]
    fn picture_resolver_preserves_saturated_canonical_ring_and_native_binding() {
        use super::*;
        use super::super::{
            bindless::{self, Key, Purpose, Value},
            issue::{arena::Written, barrier::VkRecorder, seam::Recorder},
            prtpics::policy::Record,
            ring::RING_OVERFLOW,
        };
        use std::sync::Arc;

        let _device = crate::mem::test_state::DEVICE.lock();
        let _stream = bindless::one_stream();
        if let Err(reason) = crate::gpu::vk::init() {
            eprintln!("picture resolver fixture lacks Vulkan: {reason}");
            return;
        }
        let mut rec = VkRecorder::<Record>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
        rec.reset_picture_descriptors();
        let Ok(mut table) = bindless::table() else {
            eprintln!("picture resolver fixture lacks bindless arrays");
            return;
        };
        if rec.picture_resolve_jobs().is_none() {
            eprintln!("picture resolver fixture lacks its device output");
            return;
        }
        let descriptor = [0x7afe1, 0x25345, 0x31, 0x8f000004, 0x51, 0x67, 0x71, 0x89];
        table.test_key(Key::tsharp(&descriptor, Purpose::SampledReadOnly), Value {
            index: 13, dim: 0, class: 0, binding: 1, layout_ok: 1,
        });
        drop(table);
        let c = ctx();
        let (buffer, memory, mapped) = c.host_buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
        let job = Job {
            block: (buffer, 0),
            ..Job::image(descriptor.into_iter().map(Src::Known).collect(), 0, 1)
        };
        let runs = DeviceRuns { version: 1, runs: Arc::new(Vec::new()) };
        let base_slot = [17, rc::USE_IMAGE, 6, 0, 3, rc::KIND_USE, 42, 0];
        let seed = [1u32, 1, 0, 0].into_iter().chain(base_slot).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let mut resolver = Resolver::new();
        rec.submit_wait().unwrap();
        let mut before = None;
        for pictures in [false, true] {
            rec.ring().seed(&seed);
            unsafe { mapped.cast::<u32>().write(0) };
            let stamp = Stamp { recording: rec.recording(), start: 0, now: 0 };
            let canonical = rec.ring().address();
            if pictures {
                let output = rec.begin_picture_resolve().unwrap();
                assert!(resolver.record_pictures(rec.cmd(), std::slice::from_ref(&job), stamp, 18, 4, canonical, &runs, output).unwrap());
            } else {
                assert!(resolver.record(rec.cmd(), std::slice::from_ref(&job), stamp, 18, 4, canonical, &runs, true).unwrap());
            }
            rec.submit_wait().unwrap();
            assert_eq!(unsafe { mapped.cast::<u32>().read() }, 13);
            let (holes, uses) = rec.ring().after_fence();
            assert_eq!(holes[0].name, RING_OVERFLOW);
            assert_eq!(holes[0].addr, 2);
            assert_eq!(uses.len(), 1);
            assert_eq!(uses[0].extra, 42);
            let after = rec.ring().bytes();
            if let Some(before) = &before {
                assert_eq!(&after, before);
            } else {
                before = Some(after);
            }
        }
        let (uses, overflow) = rec.picture_descriptors().unwrap().uses_after_fence(&mut 0);
        assert!(!overflow);
        assert_eq!(uses.len(), 1);
        assert_eq!((uses[0].queue, uses[0].seq, uses[0].addr, uses[0].extra), (4, 18, 1, 13));
        unsafe {
            c.device.unmap_memory(memory);
            c.device.destroy_buffer(buffer, None);
            c.device.free_memory(memory, None);
        }
    }

    use super::*;

    fn runs() -> Vec<DevRun> {
        vec![DevRun { start: 0x1000, end: 0x2000, dev: 0xA000 }, DevRun { start: 0x2000, end: 0x2800, dev: 0xC000 }, DevRun { start: 0x9000, end: 0xA000, dev: 0xE000 }]
    }

    /// A sampler job of a device-read S# carries what its view needs (`Job::sampler_mapped`): the component mapping word for an opaque black
    /// border, the integer class flag for an integer view, nothing for an identity float view or no image.
    #[test]
    fn a_device_read_sampler_job_carries_its_views_mapping() {
        use super::super::bindless::{Key, border_word};
        let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
        let words = || vec![Src::Known(1), Src::Known(2), Src::Known(3), Src::Known(4)];
        let plain = Job::sampler(words(), 5, 2);
        assert_eq!(Job::sampler_mapped(words(), 5, 2, None), plain);
        assert_eq!(Job::sampler_mapped(words(), 5, 2, Some(&t(0xfac, 1))), plain, "an identity float view needs nothing");
        let swz = Job::sampler_mapped(words(), 5, 2, Some(&t(0x1a4, 1)));
        assert_eq!((swz.out2, swz.flags), (border_word((0x1a4, false)), rdna::kernels::JOB_FLAG_BORDER_MAP));
        let int = Job::sampler_mapped(words(), 5, 2, Some(&t(0xfac, 5)));
        assert_eq!((int.out2, int.flags), (0, rdna::kernels::JOB_FLAG_BORDER_INT));
        let both = Job::sampler_mapped(words(), 5, 2, Some(&t(0x1a4, 5)));
        assert_eq!(both.flags, rdna::kernels::JOB_FLAG_BORDER_MAP | rdna::kernels::JOB_FLAG_BORDER_INT);
        // The record the kernel reads: flags in dword 8, the mapping word in dword 5.
        let r = encode(&both, 0, 0, 0).unwrap();
        assert_eq!((r[5], r[8]), (both.out2, both.flags));
        assert_eq!(Key::ssharp(&[1, 2, 3, 4], false, Some((0x1a4, false))).words[4], both.out2);
    }

    /// The three places a device-read S# job is made carry the view's mapping the same way: a draw's or a dispatch's own bind row (`sampler_view`:
    /// the one image the S# samples), a pair row for an image (`Job::sampler_mapped`) and the entries of an image table
    /// (`sampler_table_jobs`: each entry its own T#, an entry with none the plain job). The integer class flag reaches the job (and so the key,
    /// `a_device_read_sampler_job_carries_its_views_mapping`) for an S# of every border-reading clamp mode.
    #[test]
    fn a_device_read_sampler_job_carries_its_views_mapping_in_a_draw_a_dispatch_and_a_table() {
        use rdna::kernels::{JOB_FLAG_BORDER_INT, JOB_FLAG_BORDER_MAP};
        let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
        let words = || vec![Src::Known(1), Src::Known(2), Src::Known(3), Src::Known(4)];
        let (id_f, swz_f, id_i, swz_i) = (t(0xfac, 1), t(0x1a4, 1), t(0xfac, 5), t(0x1a4, 5));
        // An image table: entries 0 (identity float), 1 (swizzled integer), 2 (none), 3 (identity integer); one job per row, each its own view's.
        let entries = [Some(id_f), Some(swz_i), None, Some(id_i)];
        let rows = entries.iter().enumerate().map(|(k, e)| (10 + k as u32, e.as_ref()));
        let jobs = sampler_table_jobs(&words(), 7, rows);
        assert_eq!(jobs.len(), 4);
        for (k, e) in entries.iter().enumerate() {
            assert_eq!(jobs[k], Job::sampler_mapped(words(), 10 + k as u32, 7, e.as_ref()), "entry {k}");
        }
        assert_eq!(jobs[0].flags, 0, "an identity float view needs nothing");
        assert_eq!(jobs[1].flags, JOB_FLAG_BORDER_MAP | JOB_FLAG_BORDER_INT);
        assert_eq!(jobs[2].flags, 0, "no T#: the plain job");
        assert_eq!(jobs[3].flags, JOB_FLAG_BORDER_INT);
        assert!(sampler_table_jobs(&words(), 7, std::iter::empty()).is_empty());
        // The bind row of a sampler: the one image it samples (listed twice is one), none, the device's own T# (not known), two images.
        let view = |imgs: Vec<usize>| sampler_view(imgs, |i| [None, Some(swz_f), Some(id_i)].get(i).copied().flatten());
        assert_eq!(view(vec![]), Ok(None));
        assert_eq!(view(vec![1, 1]), Ok(Some(swz_f)));
        assert_eq!(view(vec![2]), Ok(Some(id_i)));
        assert_eq!(view(vec![0]), Err("sampler_border_map_gpu_resolved"));
        assert_eq!(view(vec![1, 2]), Err("sampler_border_fixed_layout"));
        let one = view(vec![2]).unwrap();
        assert_eq!(Job::sampler_mapped(words(), 3, 1, one.as_ref()).flags, JOB_FLAG_BORDER_INT);
        assert_eq!(Job::sampler_mapped(words(), 3, 1, view(vec![]).unwrap().as_ref()), Job::sampler(words(), 3, 1));
    }

    #[test]
    fn a_range_is_found_in_one_run_only() {
        let r = runs();
        assert_eq!(find_run(&r, 0x1010, 8), Some((0xA010, 0x2000)));
        assert_eq!(find_run(&r, 0x2000, 4), Some((0xC000, 0x2800)));
        assert_eq!(find_run(&r, 0x1ffc, 8), None, "straddles two runs");
        assert_eq!(find_run(&r, 0x3000, 4), None, "a gap");
        assert_eq!(find_run(&r, 0x0ff0, 4), None, "before the first run");
        assert_eq!(find_run(&r, u64::MAX - 2, 8), None, "wraps");
    }

    /// covdesc R1 (COVDESC-0038, 0047): a V# whose FORMAT is 0 (INVALID) is an unbound resource for the vector memory accesses (RDNA2 ISA 8.1.4, under
    /// Table 31: "that format has specific meaning (unbound resource)"; 8.1.8: "A resource set to all zeros acts as an unbound texture or buffer"):
    /// no records, so the record is the empty one for every select, stride and spec, a formatted program's spec is not tested, and the same words
    /// read by a scalar load keep their range (the SMEM chapter has no format). The kernel is the same rule (`desc_resolve`).
    #[test]
    fn an_unbound_v_sharp_resolves_to_no_records_and_a_scalar_read_keeps_its_range() {
        let r = runs();
        // FORMAT 0, a range that would resolve (8 records of 16 bytes at 0x1100), and every select.
        for oob in 0..4u32 {
            let w = [0x1100, 16 << 16, 8, 0xFAC | oob << 28];
            let got = buffer_record(&w, false, (0, 0), &r).unwrap();
            assert_eq!((got.addr, got.size), (0, 0), "OOB_SELECT {oob}");
            // A formatted program of any spec: no spec test for an unbound V# (the loads read 0).
            for expect in [(75u8, 0xFACu16), (0, 0xFAC)] {
                let got = buffer_record(&w, true, expect, &r).unwrap();
                assert_eq!((got.addr, got.size), (0, 0), "OOB_SELECT {oob} spec {expect:?}");
            }
            // The range is not looked up: a base in no run is no refusal.
            let gap = [0x5000, 16 << 16, 8, 0xFAC | oob << 28];
            assert_eq!(buffer_record(&gap, false, (0, 0), &r).map(|b| b.size), Ok(0), "OOB_SELECT {oob}");
            // A select with no byte limit needs no proof for it.
            assert!(buffer_record(&[0x1100, 4 << 16, 3, 0xFAC | 1 << 28], false, (0, 0), &r).is_ok());
        }
        // Scalar read: the V# range as before.
        let scalar = BufferProof { scalar: true, access: None };
        assert_eq!(buffer_record_with(&[0x1100, 0, 12, 0xFAC], false, (0, 0), &r, scalar).unwrap(),
            BufRec { addr: 0xA100, size: 12, stride: 0, limit: u32::MAX, kind: 0 });
        // TYPE on an unbound V# is no refusal for a vector access either (it holds no records and names why in its kind word, covdesc2v2), and
        // ADD_TID on one holds no records. A scalar read ignores both fields (ISA 7.2.1: other fields are ignored) and reads the linear bytes.
        let type_kind = rdna::translate::ADDR_NOT_DECIDED_TYPE;
        assert_eq!(buffer_record(&[0x1100, 0, 8, 1 << 30], false, (0, 0), &r).map(|b| (b.size, b.kind)), Ok((0, type_kind)));
        assert_eq!(buffer_record(&[0x1100, 0, 8, 1 << 23], false, (0, 0), &r).map(|b| b.size), Ok(0));
        assert_eq!(buffer_record_with(&[0x1100, 0, 8, 1 << 30], false, (0, 0), &r, scalar).map(|b| (b.size, b.kind)), Ok((8, 0)));
        assert_eq!(buffer_record_with(&[0x1100, 0, 8, 1 << 23], false, (0, 0), &r, scalar).map(|b| (b.size, b.kind)), Ok((8, 0)));
        // Must change nothing: FORMAT 1 with the same words keeps its range, and a spec that differs is still refused.
        let bound = [0x1100, 16 << 16, 8, 0xFAC | 1 << 12];
        assert_eq!(buffer_record(&bound, false, (0, 0), &r).unwrap().size, 128);
        assert_eq!(buffer_record(&bound, true, (2, 0xFAC), &r), Err(rc::CODE_DESC_GPU_SPEC_DIFFERS));
    }

    /// covdesc2v2 (COVDESC-0036): a V# a shader wrote with SWIZZLE_ENABLE or ADD_TID is served by the resolver as the CPU serves it (`fmtbuf::swizzled_bytes`
    /// and `swizzle_kind`, with the job's reach as the highest index, the highest offset plus SGPR offset and 64 lanes): the record is the swizzled
    /// bytes, the limit is `Vsharp::index_limit` and the kind word is the swizzle bits. The kernel is the same arithmetic (`desc_resolve`).
    #[test]
    fn resolver_serves_swizzled_and_add_tid_as_the_cpu_twin() {
        use rdna::translate as tr;
        let r = runs();
        let word = |stride: u32, nrec: u32, oob: u32, sw: bool, tid: bool, code: u32| -> [u32; 4] {
            [0x1100, (stride << 16) | (u32::from(sw) << 31), nrec, 0xFAC | 3 << 12 | oob << 28 | u32::from(tid) << 23 | code << 21]
        };
        let proof = BufferProof { scalar: false, access: Some((12, 5)) };
        for code in 0..4u32 {
            let is = 8u64 << code;
            for oob in 0..4u32 {
                for (sw, tid) in [(true, false), (true, true), (false, true)] {
                    let w = word(16, 64, oob, sw, tid, code);
                    let v = crate::gpu::desc::Vsharp::decode(&w);
                    let got = buffer_record_with(&w, false, (0, 0), &r, proof);
                    let reach = super::super::fmtbuf::SwzReach { index: 5, voffset: 12, soffset: 0 };
                    let want = super::super::fmtbuf::swizzled_bytes(&v, Some(reach), 64).unwrap().unwrap();
                    let rec = got.unwrap_or_else(|e| panic!("select {oob} sw {sw} tid {tid} is {is}: code {e}"));
                    assert_eq!(u64::from(rec.size), want, "select {oob} sw {sw} tid {tid} is {is}");
                    assert_eq!(rec.limit, v.index_limit(), "select {oob} sw {sw} tid {tid} is {is}: the limit word");
                    assert_eq!(rec.kind, u32::from(v.unchecked()) | super::super::fmtbuf::swizzle_kind(&v), "select {oob} sw {sw} tid {tid} is {is}: the kind word");
                    assert_ne!(rec.kind & (tr::ADDR_SWIZZLED | tr::ADDR_ADD_TID), 0);
                    assert_eq!(rec.kind & tr::ADDR_OFFSET_END_CHECKED != 0, oob == 3, "select {oob}: the end check");
                }
            }
        }
        // The swizzled bytes of the documented case: stride 16, index stride 8, highest index 5 plus no thread id, offset end 12:
        // `(0 * 16 + 8) * 8 + 5 * 4 + 4 = 88`.
        let w = word(16, 64, 0, true, false, 0);
        assert_eq!(buffer_record_with(&w, false, (0, 0), &r, proof).unwrap().size, 88);
        // No reach: select 0 binds its records' swizzled bytes, a select that has no bound of its own is named.
        let none = BufferProof::default();
        assert!(buffer_record_with(&word(16, 4, 0, true, false, 0), false, (0, 0), &r, none).is_ok());
        for oob in 1..4u32 {
            assert_eq!(buffer_record_with(&word(16, 4, oob, true, false, 0), false, (0, 0), &r, none), Err(rdna::kernels::CODE_DESC_GPU_BUFFER_UNBOUNDED), "select {oob}");
        }
        // No records: nothing bound. A V# that is neither swizzled nor ADD_TID is the linear record it was (must change nothing).
        assert_eq!(buffer_record_with(&word(16, 0, 0, true, false, 0), false, (0, 0), &r, proof).map(|b| b.size), Ok(0));
        let plain = word(16, 8, 0, false, false, 0);
        assert_eq!(buffer_record_with(&plain, false, (0, 0), &r, proof), Ok(BufRec { addr: 0xA100, size: 128, stride: 16, limit: 8, kind: 0 }));
    }

    #[test]
    fn device_unpack_keeps_the_instruction_format_and_requires_a_proved_dword_range() {
        use rdna::kernels::{CODE_DESC_GPU_TYPE_NOT_BUFFER, CODE_DESC_GPU_WORDS_UNMAPPED, JOB_BUFFER_UNPACKED};
        let native = (rdna::translate::FORMAT_NATIVE, 0);
        let w = [0x1100, 16 << 16, 8, 75 << 12 | 0xFA9];
        let job = Job::addressed_buffer(w.into_iter().map(Src::Known).collect(), 0, 8, native, true, Some(12)).unwrap();
        let encoded = encode(&job, 0, 0, 0).unwrap();
        assert_eq!((encoded[6], encoded[8], encoded[9]), (0, JOB_BUFFER_UNPACKED, 12));
        assert!(Job::addressed_buffer(job.words.clone(), 0, 8, native, true, None).is_err());
        assert!(Job::addressed_buffer(job.words.clone(), 0, 8, native, true, Some(13)).is_err());
        assert!(Job::addressed_buffer(job.words.clone(), 0, 8, (75, 0xFA9), true, Some(12)).is_err());
        let r = runs();
        let rec = |words, offset| buffer_record_for_unpack(&words, false, (0, 0), &r, BufferProof::default(), Some(offset));
        let want = BufRec { addr: 0xA100, size: 128, stride: 16, limit: 8, kind: 0 };
        assert_eq!(rec(w, 12), Ok(want));
        assert_eq!(buffer_record(&w, false, (0, 0), &r), Ok(want));
        assert_eq!(rec([w[0], w[1], w[2], 0xFA9], 12).unwrap().size, 0);
        assert_eq!(rec([w[0], w[1], w[2], w[3] | 1 << 30], 12), Err(CODE_DESC_GPU_TYPE_NOT_BUFFER));
        assert_eq!(rec([w[0], w[1], w[2], w[3] | 1 << 25], 12), Err(CODE_DESC_GPU_WORDS_UNMAPPED));
        assert_eq!(rec([0x1fc0, w[1], w[2], w[3]], 12), Err(rc::CODE_DESC_GPU_UNMAPPED));
        for (words, offset) in [
            (w, 16),
            ([w[0] + 1, w[1], w[2], w[3]], 12),
            ([w[0], 15 << 16, w[2], w[3]], 12),
            ([w[0], w[1] | 1 << 31, w[2], w[3]], 12),
            ([w[0], w[1], w[2], w[3] | 1 << 23], 12),
            ([w[0], w[1], w[2], w[3] | 1 << 28], 12),
            ([w[0], w[1], w[2], w[3] | 2 << 28], 12),
            ([w[0], w[1], w[2], w[3] | 3 << 28], 12),
            ([w[0], 4 << 16, 0x3fff_fffd, w[3]], 0),
        ] {
            assert_eq!(rec(words, offset), Err(rc::CODE_DESC_GPU_REFUSED), "{words:x?} at {offset}");
        }
        assert_eq!(
            buffer_record_for_unpack(&w, false, (0, 0), &[DevRun { start: 0x1000, end: 0x2000, dev: 0xA001 }],
                BufferProof::default(), Some(12)),
            Err(rc::CODE_DESC_GPU_REFUSED),
        );
    }

    #[test]
    fn a_buffer_is_decoded_by_table_35() {
        let r = runs();
        let v = |w1_stride: u32, nrec: u32, oob: u32, extra3: u32| [0x1100, 0x0000 | w1_stride << 16, nrec, 0xFAC | 3 << 12 | oob << 28 | extra3];
        // Structured (OOB_SELECT 0): num_records x stride.
        let b = buffer_record(&v(16, 8, 0, 0), false, (0, 0), &r).unwrap();
        assert_eq!(b, BufRec { addr: 0xA100, size: 128, stride: 16, limit: 8, kind: 0 });
        // Raw with no stride (3): num_records bytes, no index limit.
        assert_eq!(buffer_record(&v(0, 0x40, 3, 0), false, (0, 0), &r).unwrap(), BufRec { addr: 0xA100, size: 0x40, stride: 0, limit: u32::MAX, kind: 0 });
        // No bounds (2): the rest of the run.
        let proof = BufferProof { scalar: false, access: Some((4, 3)) };
        for select in [1, 2] {
            let w = v(4, 3, select, 0);
            assert_eq!(buffer_record(&w, false, (0, 0), &r), Err(rdna::kernels::CODE_DESC_GPU_BUFFER_UNBOUNDED));
            let got = buffer_record_with(&w, false, (0, 0), &r, proof).unwrap();
            assert_eq!(got, BufRec { addr: 0xA100, size: 16, stride: 4, limit: if select == 1 { 3 } else { u32::MAX }, kind: 1 });
            let extended = [DevRun { end: 0x18000, ..r[0] }];
            assert_eq!(buffer_record_with(&w, false, (0, 0), &extended, proof), Ok(got));
            let truncated = [DevRun { end: 0x110F, ..r[0] }];
            assert_eq!(buffer_record_with(&w, false, (0, 0), &truncated, proof), Err(rc::CODE_DESC_GPU_UNMAPPED));
        }
        for select in 0..4 {
            let mut w = v(4, 3, select, 0);
            w[0] |= 3;
            let scalar = BufferProof { scalar: true, access: None };
            assert_eq!(buffer_record_with(&w, false, (0, 0), &r, scalar).unwrap(),
                BufRec { addr: 0xA100, size: 12, stride: 0, limit: u32::MAX, kind: 0 });
        }
        assert_eq!(buffer_record(&v(0, 0, 3, 0), false, (0, 0), &r).unwrap().size, 0);
        for oob in 0..4 {
            let b = buffer_record(&v(0, 0, oob, 0), false, (0, 0), &r).unwrap();
            assert_eq!((b.addr, b.size), (0, 0), "OOB_SELECT {oob}");
        }
        // A range past its run, and a base in a gap.
        assert_eq!(buffer_record(&v(0, 0x2000, 3, 0), false, (0, 0), &r), Err(rc::CODE_DESC_GPU_UNMAPPED));
        let mut gap = v(0, 4, 3, 0);
        gap[0] = 0x5000;
        assert_eq!(buffer_record(&gap, false, (0, 0), &r), Err(rc::CODE_DESC_GPU_UNMAPPED));
        // Rows desc-0155 and desc-0157 (RDNA2 ISA 8.1.8, Table 37): TYPE (word 3 bits 31:30) other than 0 is no buffer's V#, and a bit among word 3
        // bits 20:19 and 25 has no meaning in any source: a vector access to it binds an unbound resource (no records) whose kind word names the field,
        // TYPE first, whatever the rest of the V# holds, and the same as the CPU's `Vsharp::unmapped_field`; the lane that runs an access names the
        // refusal (covdesc2v2, COVDESC-0045: decide only what an executed instruction reads). A scalar read ignores both. The fields that are listed
        // and change nothing (RESOURCE_LEVEL bit 24, LLC_NOALLOC 27:26, word 1 bit 30) leave the record as it was.
        let (type_code, words_code) = (rdna::kernels::CODE_DESC_GPU_TYPE_NOT_BUFFER, rdna::kernels::CODE_DESC_GPU_WORDS_UNMAPPED);
        let (type_kind, words_kind) = (rdna::translate::ADDR_NOT_DECIDED_TYPE, rdna::translate::ADDR_NOT_DECIDED_WORDS);
        let scalar_read = BufferProof { scalar: true, access: None };
        let named = |w: &[u32; 4]| buffer_record(w, false, (0, 0), &r).map(|b| (b.size, b.kind & (type_kind | words_kind)));
        for ty in 1..4u32 {
            let w = v(16, 8, 0, ty << 30);
            assert_eq!(named(&w), Ok((0, type_kind)), "TYPE {ty}");
            assert_eq!(crate::gpu::desc::Vsharp::decode(&w).unmapped_field(), Some(crate::gpu::desc::V_TYPE_NOT_BUFFER));
            // TYPE wins over an unlisted bit and over the fields below it.
            assert_eq!(named(&v(16, 8, 0, ty << 30 | 1 << 25 | 1 << 23)), Ok((0, type_kind)));
            assert_eq!(buffer_record_with(&w, false, (0, 0), &r, scalar_read).map(|b| (b.size > 0, b.kind)), Ok((true, 0)), "a scalar read ignores TYPE");
        }
        for bit in [19u32, 20, 25] {
            let w = v(16, 8, 0, 1 << bit);
            assert_eq!(named(&w), Ok((0, words_kind)), "bit {bit}");
            assert_eq!(crate::gpu::desc::Vsharp::decode(&w).unmapped_field(), Some(crate::gpu::desc::V_WORDS_UNMAPPED));
            assert_eq!(named(&v(16, 8, 0, 1 << bit | 1 << 23)), Ok((0, words_kind)), "an unlisted bit is named before ADD_TID");
            assert_eq!(buffer_record_with(&w, false, (0, 0), &r, scalar_read).map(|b| (b.size > 0, b.kind)), Ok((true, 0)), "a scalar read ignores bit {bit}");
        }
        assert_eq!(super::super::ring::code_name(type_code), Some("buffer_type_not_buffer"));
        assert_eq!(super::super::ring::code_name(words_code), Some("buffer_words_unmapped"));
        assert_eq!(rdna::kernels::RESOLVE_V_UNLISTED_WORD3, crate::gpu::desc::V_UNMAPPED_WORD3, "the kernel's mask is the CPU rule's");
        let plain = buffer_record(&v(16, 8, 0, 0), false, (0, 0), &r).unwrap();
        for ok in [1u32 << 24, 3 << 26, 1 << 24 | 3 << 26] {
            assert_eq!(buffer_record(&v(16, 8, 0, ok), false, (0, 0), &r), Ok(plain), "word 3 bits {ok:#x} change nothing");
        }
        // ADD_TID_ENABLE and a swizzled V# (covdesc2v2, COVDESC-0036, `resolver_serves_swizzled_and_add_tid_as_the_cpu_twin`): a vector access reads
        // them; with select 3 and no proven reach there is no byte bound (named), and a scalar read has no swizzled form: it reads the linear bytes the
        // V# states (ISA 7.2.1, "Other fields are ignored"), as the CPU's scalar bound does.
        assert_eq!(buffer_record(&v(0, 4, 3, 1 << 23), false, (0, 0), &r), Err(rdna::kernels::CODE_DESC_GPU_BUFFER_UNBOUNDED));
        let mut sw = v(0, 4, 3, 0);
        sw[1] |= 1 << 31;
        assert_eq!(buffer_record(&sw, false, (0, 0), &r), Err(rdna::kernels::CODE_DESC_GPU_BUFFER_UNBOUNDED));
        let scalar = BufferProof { scalar: true, access: None };
        assert_eq!(buffer_record_with(&sw, false, (0, 0), &r, scalar).map(|b| (b.size, b.kind)), Ok((4, 0)));
        // Row desc-0154: a raw buffer (OOB_SELECT 3) with a stride that is not swizzled is checked in bytes (Table 35: swizzle_en decides;
        // Table 33: NumRecords is bytes when not swizzled): the range is NumRecords bytes whatever the stride, and no index limit
        // (`Vsharp::isa_bytes` and `index_limit`, the same record as the V# the CPU reads).
        for stride in [1u32, 4, 16, 0x3fff] {
            let b = buffer_record(&v(stride, 0x40, 3, 0), false, (0, 0), &r).unwrap();
            assert_eq!(b, BufRec { addr: 0xA100, size: 0x40, stride, limit: u32::MAX, kind: 0 }, "stride {stride}");
            let cpu = crate::gpu::desc::Vsharp::decode(&v(stride, 0x40, 3, 0));
            assert_eq!((u64::from(b.size), b.limit), (cpu.isa_bytes().unwrap(), cpu.index_limit()), "stride {stride}: the CPU's V# rule");
        }
        // The range is still found in its run: 0x20 records of 16 bytes would not be (0x200 bytes from 0xA100 is), 0xF01 bytes are not.
        assert_eq!(buffer_record(&v(16, 0xF01, 3, 0), false, (0, 0), &r), Err(rc::CODE_DESC_GPU_UNMAPPED));
        assert_eq!(buffer_record(&v(16, 0xF00, 3, 0), false, (0, 0), &r).unwrap().size, 0xF00);
        // Row desc-0129: CACHE_SWIZZLE (word 1 bit 30; ISA Table 37 bit 62, "Optionally, swizzle texture cache TC L0 cache banks") is a cache
        // choice that changes no address and no data: the record is the one without it, for every select and stride.
        for oob in 0..4u32 {
            for stride in [0u32, 4, 16] {
                let plain = v(stride, 8, oob, 0);
                let mut cached = plain;
                cached[1] |= 1 << 30;
                assert_eq!(buffer_record(&cached, false, (0, 0), &r), buffer_record(&plain, false, (0, 0), &r), "OOB_SELECT {oob} stride {stride}");
                assert_eq!(buffer_record(&cached, false, (0, 0), &r).is_ok(), oob == 0 || oob == 3, "OOB_SELECT {oob} stride {stride}");
            }
        }
        // Cache swizzle with swizzle enable is the swizzled record, the same as without the cache bit.
        let mut sw_only = v(4, 4, 0, 0);
        sw_only[1] |= 1 << 31;
        let mut both = sw_only;
        both[1] |= 1 << 30;
        assert!(buffer_record(&sw_only, false, (0, 0), &r).is_ok());
        assert_eq!(buffer_record(&both, false, (0, 0), &r), buffer_record(&sw_only, false, (0, 0), &r));
        // The stored program's spec: a formatted program wants the V#'s own format and swizzle; a SEL_1 component is refused.
        let f = v(0, 4, 3, 75 << 12);
        assert_eq!(buffer_record(&f, true, (75, 0xFAC), &r).unwrap().size, 4);
        assert_eq!(buffer_record(&f, true, (74, 0xFAC), &r), Err(rc::CODE_DESC_GPU_SPEC_DIFFERS));
        let mut one = f;
        one[3] = one[3] & !7 | 1;
        assert_eq!(buffer_record(&one, true, (75, (one[3] & 0xFFF) as u16), &r), Err(rc::CODE_DESC_GPU_DST_SEL_ONE));
        // A program that does not read the V#'s format never reads its destination select (ISA Table 31): SEL_1 is no refusal.
        assert_eq!(buffer_record(&one, false, (0, 0), &r).unwrap().size, 4);
    }

    #[test]
    fn a_job_record_holds_its_chains_and_refuses_one_it_cannot() {
        let chain = |ops: Vec<Op>| Src::Chain(Chain { base: 0x1_2345_6780, ops });
        let job = Job {
            kind: Kind::Image,
            words: vec![chain(vec![Op::Deref64(8), Op::Deref32(0x20)]), Src::Known(0xdead)],
            out: 5,
            out2: 0,
            expect: 7,
            purposes: IMAGE_PURPOSES,
            flags: 0,
            load_off: 0,
            buffer_proof: BufferProof::default(),
            block: (vk::Buffer::null(), 0),
            args: None,
            scan: Vec::new(),
        };
        let r = encode(&job, 0x3_0000_1000, 5, 6).unwrap();
        assert_eq!(r.len(), 80);
        assert_eq!(&r[10..12], &[5, 6], "the command the ring entries name");
        assert_eq!(&r[0..10], &[1, 2, 0x1000, 3, 5, 0, 7, u32::from(IMAGE_PURPOSES[0]) | u32::from(IMAGE_PURPOSES[1]) << 8 | u32::from(IMAGE_PURPOSES[2]) << 16, 0, 0]);
        assert_eq!(&r[16..24], &[1 | 2 << 8, 0x2345_6780, 1, 8, 1 << 30 | 0x20, 0, 0, 0]);
        assert_eq!(&r[24..26], &[0, 0xdead]);
        let mut long = job.clone();
        long.words = vec![chain(vec![Op::Deref64(0); 6])];
        assert_eq!(encode(&long, 0, 0, 0), Err(refusal::REFUSED));
        let mut far = job.clone();
        far.words = vec![chain(vec![Op::Deref32(1 << 30)])];
        assert_eq!(encode(&far, 0, 0, 0), Err(refusal::REFUSED));
    }

    #[test]
    pub(in crate::gpu::native_frame) fn wifimg_fiximgc_strict_check_names_the_first_failure() {
        use super::super::compute::GuestRange;
        let mut unrun = Unrun::default();
        unrun.cmd = 5;
        unrun.note(GuestRange { base: 0x1000, len: 0x100 });
        let mut images = HashMap::new();
        images.insert((1, 3), ("read_before_write", 0x9000u64, 2u32));
        let marks = || [
            // After the skipped command's note: the range is the unrun writer's.
            ((777, 10), Mark { log_len: 1, unknown: 0, images: images.clone() }),
            // Before the note (the book held nothing yet): the same range is fine.
            ((777, 4), Mark { log_len: 0, unknown: 0, images: HashMap::new() }),
            // A skipped command of unknown writes came first.
            ((777, 12), Mark { log_len: 1, unknown: 2, images: HashMap::new() }),
        ]
        .into_iter()
        .collect();
        *MARKS.lock() = Some(marks());
        let use_ = |seq, code, addr, extra| UseEntry { seq, queue: 777, code, addr, extra };
        let uses = [
            use_(4, rc::USE_BUFFER, 0x1080, 8),
            use_(10, rc::USE_BUFFER, 0x1080, 8),
            use_(10, rc::USE_BUFFER, 0x2000, 8),
            use_(10, rc::USE_IMAGE, 1, 3),
            use_(10, rc::USE_IMAGE, 1, 4),
            use_(12, rc::USE_LOAD, 0x5000, 8),
        ];
        let h = strict_check(&uses, &unrun);
        let names: Vec<(&str, Option<u32>)> = h.iter().map(|h| (h.name.as_str(), h.detail)).collect();
        assert_eq!(names, [("unrun_writer_read", Some(5)), ("read_before_write", Some(2)), ("unrun_writer_read", Some(2)), ("ring_taints_after:10", None)]);
        use super::super::issue::allwhy::{CollectWithWhatIf, ReplayDiagnostics, what_if::{Outcome, wifimg::fence as wf}};
        let mut frame = CollectWithWhatIf::start(&Default::default(), 2);
        *MARKS.lock() = Some(marks());
        let (observed, _, _) = strict_check_what_if(&uses, &unrun, CollectWithWhatIf::collecting(&mut frame), true, None);
        assert_eq!(observed, h);
        // Nothing wrong: no hole and no taint.
        *MARKS.lock() = Some([((777, 4), Mark { log_len: 0, unknown: 0, images: HashMap::new() })].into_iter().collect());
        let clean = [use_(4, rc::USE_BUFFER, 0x1080, 8)];
        let (holes, _, _) = strict_check_what_if(&clean, &unrun, CollectWithWhatIf::collecting(&mut frame), true, None);
        assert!(holes.is_empty());
        *MARKS.lock() = Some(marks());
        let (holes, incomplete, _) = strict_check_what_if(&clean, &unrun, CollectWithWhatIf::collecting(&mut frame), false, None);
        assert!(holes.is_empty());
        assert_eq!(incomplete.fence_outcomes(wf::GLOBAL_TAINT), [Outcome::Unresolved("canonical_ring_dropped_resolver_entries")]);
        // The kernel's canonical pointer count (`USE_POINTER_CANONICAL`) is a census row, never a read the CPU's books must prove: it names nothing.
        *MARKS.lock() = Some([((777, 4), Mark { log_len: 0, unknown: 0, images: HashMap::new() })].into_iter().collect());
        assert!(strict_check(&[use_(4, rdna::kernels::USE_POINTER_CANONICAL, 0xFFFF_8000_0000_1000, 0)], &unrun).is_empty());
        // A USE code nobody defines is still named.
        *MARKS.lock() = Some([((777, 4), Mark { log_len: 0, unknown: 0, images: HashMap::new() })].into_iter().collect());
        assert_eq!(strict_check(&[use_(4, 77, 0, 0)], &unrun).iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["ring_use_unknown", "ring_taints_after:4"]);
    }

    #[test]
    fn run_records_are_start_end_device_in_eight_dwords() {
        let v = run_records(&runs());
        assert_eq!(v.len(), 24);
        assert_eq!(&v[8..16], &[0x2000, 0, 0x2800, 0, 0xC000, 0, 0, 0]);
    }

    #[test]
    #[ignore]
    fn device_resolver_validates_unpacked_buffer_layout() {
        use super::super::issue::seam::Recorder;

        let _device = crate::mem::test_state::DEVICE.lock();
        let _one_stream = super::super::bindless::one_stream();
        crate::gpu::vk::init().unwrap();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let (source_buffer, _, src) = ctx().host_buffer(4096, usage).unwrap();
        let (block, _, dst) = ctx().host_buffer(4096, usage).unwrap();
        let source = ctx().buffer_address(source_buffer);
        let guest = 0x2_0000_0000u64;
        let runs = DeviceRuns { version: 1, runs: std::sync::Arc::new(vec![DevRun { start: guest, end: guest + 4096, dev: source }]) };
        let w = [0x200, 2 | 16 << 16, 8, 75 << 12 | 0xFA9];
        let cases = [
            (w, true, None),
            ([0x201, w[1], w[2], w[3]], true, Some("desc_gpu_refused")),
            ([w[0], w[1], w[2], w[3] | 1 << 23], true, Some("desc_gpu_refused")),
            ([w[0], w[1], w[2], w[3] | 1 << 25], true, Some(crate::gpu::desc::V_WORDS_UNMAPPED)),
            (w, false, None),
        ];
        let mut jobs = Vec::new();
        for (i, (words, formatted, _)) in cases.into_iter().enumerate() {
            let at = guest + 16 * i as u64;
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), src.cast::<u32>().add(4 * i), 4) };
            let words = (0..4).map(|j| Src::Chain(Chain { base: at, ops: vec![Op::Deref32(4 * j)] })).collect();
            let expect = if formatted { (rdna::translate::FORMAT_NATIVE, 0) } else { (0, 0) };
            let mut job = Job::addressed_buffer(words, 16 * i as u32, 16 * i as u32 + 8, expect, formatted, Some(12)).unwrap();
            job.block = (block, 0);
            jobs.push(job);
        }
        unsafe { std::ptr::write_bytes(dst, 0, 4096) };
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        let mut resolver = Resolver::new();
        resolver.record(rec.cmd(), &jobs, Stamp::default(), 7, 0, rec.ring().address(), &runs, false).unwrap();
        rec.submit_wait().unwrap();
        let holes = rec.ring().holes_after_fence();
        for (i, (_, _, want)) in cases.into_iter().enumerate() {
            let hole = holes.iter().find(|h| h.addr == guest + 16 * i as u64).map(|h| h.name.as_str());
            assert_eq!(hole, want);
            let row = unsafe { std::slice::from_raw_parts(dst.cast::<u32>().add(16 * i), 13) };
            if want.is_none() {
                let addr = source + 0x200;
                assert_eq!(&row[..4], &[0, 16, 128, 8]);
                assert_eq!(&row[8..13], &[addr as u32, (addr >> 32) as u32, 128, u32::MAX, 0]);
            } else {
                assert_eq!((row[2], row[10]), (0, 0));
            }
        }
    }

    /// Needs a device: `cargo test ... the_resolve_on_the_device -- --ignored`. A two-run table, a V# reached through a chain equal
    /// to the CPU arm, a T# hit, a miss, a spec that differs, an unmapped chain, an entry whose layout is not ok, an S#, and a
    /// scalar load copied from a GPU-reached pointer.
    #[test]
    #[ignore]
    fn the_resolve_on_the_device() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use super::super::bindless::{Key, Purpose, Value};
        use super::super::issue::seam::Recorder;
        let _one_stream = super::super::bindless::one_stream();
        crate::gpu::vk::init().unwrap();
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        let c = ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let mem = |bytes: u64| {
            let (b, _, p) = c.host_buffer(bytes, usage).unwrap();
            unsafe { std::ptr::write_bytes(p, 0, bytes as usize) };
            (b, p.cast::<u32>(), c.buffer_address(b))
        };
        let (_ab, ap, aa) = mem(4096);
        let (_bb, bp, ba) = mem(4096);
        let (block, kp, _) = mem(4096);
        let (ga, gb) = (0x1_0000_0000u64, 0x2_0000_0000u64);
        let table = DeviceRuns { version: 1, runs: std::sync::Arc::new(vec![DevRun { start: ga, end: ga + 4096, dev: aa }, DevRun { start: gb, end: gb + 4096, dev: ba }]) };
        let put = |p: *mut u32, at: usize, w: &[u32]| unsafe { w.iter().enumerate().for_each(|(i, v)| p.add(at + i).write(*v)) };
        // A: at +0x100 a pointer to B+0x40. B+0x40: a V# of 8 records of 16 bytes at B+0x200; B+0x80: a T#; B+0xC0: an S#;
        // B+0x100: a T# no key knows; B+0x140: a T# whose entry is out of layout. B+0x300: the data of a load.
        put(ap, 0x40, &[0x40, 2]);
        put(bp, 0x10, &[0x200, 0x0002 | 16 << 16, 8, 0x3FAC]);
        let t = |n: u32| [n, n ^ 7, 3, 4, 5, 6, 7, 8];
        put(bp, 0x20, &t(1));
        put(bp, 0x30, &[9, 8, 7, 6]);
        put(bp, 0x40, &t(2));
        put(bp, 0x50, &t(3));
        // B+0x180: a T# with two entries, the read-only one out of layout and the `GENERAL` one in it: the second is taken.
        put(bp, 0x60, &t(4));
        put(bp, 0xC0, &[0x11, 0x22, 0x33]);
        {
            let mut tb = super::super::bindless::table().unwrap();
            tb.test_key(Key::tsharp(&t(1), Purpose::SampledReadOnly), Value { index: 7, dim: 0, class: 0, binding: 1, layout_ok: 1 });
            tb.test_key(Key::tsharp(&t(3), Purpose::SampledReadOnly), Value { index: 9, dim: 0, class: 0, binding: 1, layout_ok: 0 });
            tb.test_key(Key::ssharp(&[9, 8, 7, 6], false, None), Value { index: 4, dim: 0, class: 0, binding: 0, layout_ok: 1 });
            tb.test_key(Key::tsharp(&t(4), Purpose::SampledReadOnly), Value { index: 11, dim: 0, class: 0, binding: 1, layout_ok: 0 });
            tb.test_key(Key::tsharp(&t(4), Purpose::Sampled), Value { index: 12, dim: 0, class: 0, binding: 1, layout_ok: 1 });
        }
        // Exercise both typed words, an exact-key hit of an inadmissible
        // type, an absent key, a mapped plain S# and a disallowed sampler.
        let pair_t = |ty: u32| [0x1000, 56 << 20, 0, ty << 28 | 0xfac, 0, 0, 0, 0];
        let pair_s = [0x08007492, 0x00fff000, 0x0af00000, 0x40000000];
        let mut border_s = pair_s;
        border_s[0] |= 4;
        {
            let mut tb = super::super::bindless::table().unwrap();
            for (k, ty, binding, dim) in [(0, 9, 1, 0), (1, 10, 7, 2), (2, 8, 1, 0)] {
                put(bp, 0x100 + k * 8, &pair_t(ty));
                tb.test_key(Key::tsharp(&pair_t(ty), Purpose::Sampled), Value {
                    index: 20 + k as u32, dim, class: 0, binding, layout_ok: 1,
                });
            }
            for (k, s) in [pair_s, border_s].into_iter().enumerate() {
                put(bp, 0x120 + k * 4, &s);
                tb.test_key(Key::ssharp(&s, false, None), Value {
                    index: 23 + k as u32, dim: 0, class: 0, binding: 0, layout_ok: 1,
                });
            }
        }
        put(kp, 40, &[u32::MAX; 10]);
        let ptr = Chain { base: ga + 0x100, ops: vec![Op::Deref64(0)] };
        let word = |off: u32, k: u32| Src::Chain(Chain { base: ptr.base, ops: vec![Op::Deref64(0), Op::Deref32(off + 4 * k)] });
        let job = |kind, words: Vec<Src>, out, out2, expect, purposes| Job { kind, words, out, out2, expect, purposes, flags: 0, load_off: 0, buffer_proof: BufferProof::default(), block: (block, 0), args: None, scan: Vec::new() };
        let paired = |off, out| Job {
            block: (block, 0),
            ..Job::runtime_image((0..8).map(|k| word(off, k)).collect(), out, 7, 1)
        };
        let sampler = |off, out| {
            let mut j = Job::sampler((0..4).map(|k| word(off, k)).collect(), out, 0);
            j.block = (block, 0);
            j.runtime_sampler();
            j
        };
        let jobs = vec![
            job(Kind::Buffer, (0..4).map(|k| word(0, k)).collect(), 0, 8, 0, [0; 3]),
            // A hit; a key no entry holds; a hit whose binding is not the program's; an unmapped chain; a key out of layout.
            job(Kind::Image, (0..8).map(|k| word(0x40, k)).collect(), 20, 0, 1, IMAGE_PURPOSES),
            job(Kind::Image, (0..8).map(|k| word(0xC0, k)).collect(), 21, 0, 1, IMAGE_PURPOSES),
            job(Kind::Image, (0..8).map(|k| word(0x40, k)).collect(), 22, 0, 2, IMAGE_PURPOSES),
            job(Kind::Image, (0..8).map(|k| Src::Chain(Chain { base: ga + 0x5000, ops: vec![Op::Deref32(4 * k)] })).collect(), 23, 0, 1, IMAGE_PURPOSES),
            job(Kind::Image, (0..8).map(|k| word(0x100, k)).collect(), 24, 0, 1, IMAGE_PURPOSES),
            job(Kind::Sampler, (0..4).map(|k| word(0x80, k)).collect(), 25, 0, 0, SAMPLER_PURPOSES),
            Job { kind: Kind::Load, words: vec![Src::Chain(ptr.clone())], out: 30, out2: 3, expect: 0, purposes: [0; 3], flags: 0, load_off: 0x2C0, buffer_proof: BufferProof::default(), block: (block, 0), args: None, scan: Vec::new() },
            // The entries of an image table (`Job::table_entry`): a hit takes its slot; a key no entry holds and an unmapped chain are the
            // null slot with no hole (the table has entries no lane picks).
            Job { flags: rdna::kernels::JOB_FLAG_TABLE_ENTRY, ..job(Kind::Image, (0..8).map(|k| word(0x40, k)).collect(), 26, 0, 1, IMAGE_PURPOSES) },
            job(Kind::Image, (0..8).map(|k| word(0x140, k)).collect(), 29, 0, 1, IMAGE_PURPOSES),
            Job { flags: rdna::kernels::JOB_FLAG_TABLE_ENTRY, ..job(Kind::Image, (0..8).map(|k| word(0xC0, k)).collect(), 27, 0, 1, IMAGE_PURPOSES) },
            Job { flags: rdna::kernels::JOB_FLAG_TABLE_ENTRY, ..job(Kind::Image, (0..8).map(|k| Src::Chain(Chain { base: ga + 0x5000, ops: vec![Op::Deref32(4 * k)] })).collect(), 28, 0, 1, IMAGE_PURPOSES) },
            paired(0x3c0, 40), paired(0x3e0, 42), paired(0x400, 44), paired(0xc0, 46),
            sampler(0x440, 48), sampler(0x450, 49),
        ];
        let cb = rec.cmd();
        let mut resolver = Resolver::new();
        // Two commands, one batch: the second joins the first's dispatch (nothing recorded for it), and its jobs are resolved by it.
        let stamp = Stamp { recording: 0, start: 0, now: 0 };
        assert!(resolver.record(cb, &jobs[..4], stamp, 41, 3, rec.ring().address(), &table, true).unwrap(), "the first command dispatches");
        assert!(resolver.joins(cb, stamp, jobs.len() - 4, rec.ring().address(), &table, true));
        assert!(!resolver.joins(cb, Stamp { now: 1, ..stamp }, 1, rec.ring().address(), &table, true), "a write since the last command closes the batch");
        assert!(!resolver.record(cb, &jobs[4..], stamp, 42, 3, rec.ring().address(), &table, true).unwrap(), "the second joins");
        assert_eq!(resolver.batch.as_ref().map(|b| b.jobs), Some(jobs.len() as u32));
        rec.submit_wait().unwrap();
        let d: Vec<u32> = (0..50).map(|i| unsafe { kp.add(i).read() }).collect();
        assert_eq!(&d[40..50], &[0, 20, 21, 0, 0, 0, 0, 0, 23, 0]);
        // The V#: the same record as the CPU arm's (bias 0, stride 16, 128 bytes, limit 8) and the address entry.
        let cpu = buffer_record(&[0x200, 0x0002 | 16 << 16, 8, 0x3FAC], false, (0, 0), &table.runs).unwrap();
        assert_eq!(&d[0..4], &[0, cpu.stride, cpu.size, cpu.limit]);
        assert_eq!(&d[8..12], &[cpu.addr as u32, (cpu.addr >> 32) as u32, cpu.size, u32::MAX]);
        assert_eq!(cpu.addr, ba + 0x200, "the V# base 0x2_0000_0200 is B+0x200");
        // A T# hit takes its slot; a miss, a differing binding, an unmapped chain and a key out of layout take the null slot; the
        // S# hit takes its slot.
        assert_eq!((d[20], d[21], d[22], d[23], d[24], d[25]), (7, 0, 0, 0, 0, 4));
        assert_eq!(d[29], 12, "of two entries of one T# the one in its layout is taken, not the first found");
        assert_eq!(&d[30..33], &[0x11, 0x22, 0x33], "the load's words are copied from B+0x300");
        assert_eq!((d[26], d[27], d[28]), (7, 0, 0), "a table entry: a hit takes its slot, a miss and an unmapped chain the null slot");
        let mut h: Vec<String> = rec.ring().holes_after_fence().iter().map(|h| h.name.clone()).collect();
        h.sort();
        assert_eq!(h, ["desc_gpu_image_unregistered", "desc_gpu_image_unregistered", "desc_gpu_layout",
            "desc_gpu_spec_differs", "desc_gpu_spec_differs", "desc_gpu_spec_differs", "desc_gpu_unmapped"]);
        assert!(!rec.ring().after_fence().1.is_empty(), "successes leave USE entries");
        sweep_against_the_cpu_rule();
    }

    /// Needs a device: `cargo test ... a_device_read_sampler_is_looked_up_under_its_views_mapping -- --ignored`. S#s the device reads, each looked up in the key
    /// table under what `Job::sampler_mapped` says its view needs: the component mapping for an opaque black border (and only that), the integer
    /// class for an S# that addresses with its border (and only that), the plain key otherwise.
    #[test]
    #[ignore]
    fn a_device_read_sampler_is_looked_up_under_its_views_mapping() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use super::super::bindless::{Key, Value, border_word};
        use super::super::images::BORDER_INT;
        use super::super::issue::seam::Recorder;
        let _one_stream = super::super::bindless::one_stream();
        crate::gpu::vk::init().unwrap();
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        let c = ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let mem = |bytes: u64| {
            let (b, _, p) = c.host_buffer(bytes, usage).unwrap();
            unsafe { std::ptr::write_bytes(p, 0, bytes as usize) };
            (b, p.cast::<u32>(), c.buffer_address(b))
        };
        let (_ab, ap, aa) = mem(4096);
        let (_bb, bp, ba) = mem(4096);
        let (block, kp, _) = mem(4096);
        let (ga, gb) = (0x1_0000_0000u64, 0x2_0000_0000u64);
        let table = DeviceRuns { version: 1, runs: std::sync::Arc::new(vec![DevRun { start: ga, end: ga + 4096, dev: aa }, DevRun { start: gb, end: gb + 4096, dev: ba }]) };
        let put = |p: *mut u32, at: usize, w: &[u32]| unsafe { w.iter().enumerate().for_each(|(i, v)| p.add(at + i).write(*v)) };
        put(ap, 0x40, &[0x40, 2]);
        // The S#s (B + 0x40 + 0x10 * j): opaque black without border addressing, opaque black with it, transparent black with it, transparent
        // black without it, a custom border with it.
        let clamp = 6 | 6 << 3 | 6 << 6;
        // Then the S#s whose clamp modes the card cannot serve (4 ClampHalfBorder, 5 MirrorOnceHalfBorder, 7 MirrorOnceBorder: no sampler object of them
        // is ever made, so none is registered under any key): they read the border, so an integer view looks under the INT key and misses.
        // (Each S# is told apart by its word 1, the lods: word 0 holds the clamp modes, which a lookup reads.)
        let ss: [[u32; 4]; 8] = [[0, 0x11, 0, 1 << 30], [clamp, 0x22, 0, 1 << 30], [clamp, 0x33, 0, 0], [0, 0x44, 0, 0], [clamp, 0x55, 0, 3 << 30], [4, 0x66, 0, 0], [5 << 3, 0x77, 0, 0], [7 << 6, 0x88, 0, 0]];
        for (j, s) in ss.iter().enumerate() {
            put(bp, 0x10 + 4 * j, s);
        }
        let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
        let (swz_f, swz_i, id_f, id_i) = (t(0x1a4, 1), t(0x1a4, 5), t(0xfac, 1), t(0xfac, 5));
        let reg = |s: &[u32; 4], m: Option<(u16, bool)>, index: u32| Key::ssharp(s, false, m);
        {
            let mut tb = super::super::bindless::table().unwrap();
            let v = |index| Value { index, dim: 0, class: 0, binding: 0, layout_ok: 1 };
            tb.test_key(reg(&ss[0], None, 0), v(20));
            tb.test_key(reg(&ss[0], Some((0x1a4, false)), 0), v(21));
            tb.test_key(reg(&ss[1], Some((0x1a4, false)), 0), v(22));
            tb.test_key(reg(&ss[1], Some((0x1a4 | BORDER_INT, false)), 0), v(23));
            tb.test_key(reg(&ss[2], Some((0xfac | BORDER_INT, false)), 0), v(24));
            tb.test_key(reg(&ss[2], None, 0), v(25));
            tb.test_key(reg(&ss[3], None, 0), v(26));
            tb.test_key(reg(&ss[4], None, 0), v(27));
            // (The unservable ones are registered under nothing: only their lookups under the INT key are asked.)
        }
        assert_eq!(Key::ssharp(&ss[1], false, Some((0x1a4 | BORDER_INT, false))).words[4], border_word((0x1a4 | BORDER_INT, false)));
        let ptr = Chain { base: ga + 0x100, ops: vec![Op::Deref64(0)] };
        let word = |j: u32, k: u32| Src::Chain(Chain { base: ptr.base, ops: vec![Op::Deref64(0), Op::Deref32(0x10 * j + 4 * k)] });
        let job = |j: u32, out: u32, t: Option<&[u32; 8]>| Job { block: (block, 0), ..Job::sampler_mapped((0..4).map(|k| word(j, k)).collect(), out, 0, t) };
        // (S#, view, the slot the lookup must take).
        let cases: [(u32, Option<&[u32; 8]>, u32); 18] = [
            (0, None, 20),
            (0, Some(&id_f), 20),
            (0, Some(&swz_f), 21),
            (1, Some(&swz_f), 22),
            (1, Some(&swz_i), 23),
            (2, Some(&id_i), 24),
            (2, Some(&id_f), 25),
            (2, Some(&swz_f), 25),
            (3, Some(&id_i), 26),
            (3, Some(&swz_i), 26),
            (4, Some(&id_i), 27),
            (0, Some(&swz_i), 21),
            (5, Some(&id_i), 0),
            (6, Some(&id_i), 0),
            (7, Some(&id_i), 0),
            (5, Some(&id_f), 0),
            (6, None, 0),
            (7, Some(&swz_f), 0),
        ];
        let jobs: Vec<Job> = cases.iter().enumerate().map(|(i, (j, t, _))| job(*j, i as u32, *t)).collect();
        let cb = rec.cmd();
        let mut resolver = Resolver::new();
        let stamp = Stamp { recording: 0, start: 0, now: 0 };
        resolver.record(cb, &jobs, stamp, 41, 3, rec.ring().address(), &table, true).unwrap();
        rec.submit_wait().unwrap();
        let d: Vec<u32> = (0..cases.len()).map(|i| unsafe { kp.add(i).read() }).collect();
        let want: Vec<u32> = cases.iter().map(|c| c.2).collect();
        assert_eq!(d, want, "the slot each (S#, view) takes");
    }

    /// Needs a device: `cargo test ... a_chain_through_a_pointer_on_the_device -- --ignored`. The resolver kernel's chain applies the host walk's one
    /// address rule (`rdna::kernels::pointer_decode`) to each pointer it reads from memory: a canonical pointer (bits 63:48 all 1, bit 47 set) lands on
    /// its low 48 bits (here in a run above 2^47, through one level and through two), a plain pointer (bits 63:48 zero) is unchanged, and bits 63:48 of
    /// any other value (and 0xFFFF with bit 47 clear) are the named refusal `pointer_bits_63_48_undefined` with the load's words left at 0.
    #[test]
    #[ignore]
    fn a_chain_through_a_pointer_on_the_device() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use super::super::issue::seam::Recorder;
        let _one_stream = super::super::bindless::one_stream();
        crate::gpu::vk::init().unwrap();
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        let c = ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let mem = |bytes: u64| {
            let (b, _, p) = c.host_buffer(bytes, usage).unwrap();
            unsafe { std::ptr::write_bytes(p, 0, bytes as usize) };
            (b, p.cast::<u32>(), c.buffer_address(b))
        };
        let (_ab, ap, aa) = mem(4096);
        let (_bb, bp, ba) = mem(4096);
        let (_cb, cp, ca) = mem(4096);
        let (block, kp, _) = mem(4096);
        // A (below 2^47) holds the pointers; B (below 2^47) and C (a run with bit 47 set, 0x8000_2000_0000) hold the data.
        let (ga, gb, gc) = (0x1_0000_0000u64, 0x2_0000_0000u64, 0x8000_2000_0000u64);
        let table = DeviceRuns {
            version: 1,
            runs: std::sync::Arc::new(vec![DevRun { start: ga, end: ga + 4096, dev: aa }, DevRun { start: gb, end: gb + 4096, dev: ba }, DevRun { start: gc, end: gc + 4096, dev: ca }]),
        };
        let put64 = |p: *mut u32, at: usize, v: u64| unsafe {
            p.add(at).write(v as u32);
            p.add(at + 1).write((v >> 32) as u32);
        };
        let put = |p: *mut u32, at: usize, w: &[u32]| unsafe { w.iter().enumerate().for_each(|(i, v)| p.add(at + i).write(*v)) };
        let canon = |a: u64| 0xFFFF_0000_0000_0000 | a;
        // The data of the loads: B+0x300 and C+0x300, three words each.
        put(bp, 0x300 / 4, &[0xB0, 0xB1, 0xB2]);
        put(cp, 0x300 / 4, &[0xC0, 0xC1, 0xC2]);
        // A+0x200: a canonical pointer to C+0; +0x208: a plain pointer to B+0; +0x210: bits 63:48 = 0x0010; +0x218: 0xFFFF with bit 47 clear;
        // +0x220: a canonical pointer to C+0x10, where C+0x10 holds a canonical pointer to C+0 (two levels); +0x228: a plain pointer to B+0x10,
        // where B+0x10 holds a canonical pointer to C+0 (a plain one first, then a canonical one).
        put64(ap, 0x200 / 4, canon(gc));
        put64(ap, 0x208 / 4, gb);
        put64(ap, 0x210 / 4, 0x0010_0000_0000_0000 | gc);
        put64(ap, 0x218 / 4, 0xFFFF_0000_0000_0000 | gb);
        put64(ap, 0x220 / 4, canon(gc + 0x10));
        put64(cp, 0x10 / 4, canon(gc));
        put64(ap, 0x228 / 4, gb + 0x10);
        put64(bp, 0x10 / 4, canon(gc));
        let load = |at: u64, ops: Vec<Op>, out: u32| Job {
            kind: Kind::Load,
            words: vec![Src::Chain(Chain { base: ga + at, ops })],
            out,
            out2: 3,
            expect: 0,
            purposes: [0; 3],
            flags: 0,
            load_off: 0x300,
            buffer_proof: BufferProof::default(),
            block: (block, 0),
            args: None,
            scan: Vec::new(),
        };
        // Each job's three words go to block dwords out..out+3 (0xEE is the sentinel the failed ones must overwrite with 0).
        let jobs = vec![
            load(0x200, vec![Op::Deref64(0)], 0),
            load(0x208, vec![Op::Deref64(0)], 4),
            load(0x210, vec![Op::Deref64(0)], 8),
            load(0x218, vec![Op::Deref64(0)], 12),
            load(0x220, vec![Op::Deref64(0), Op::Deref64(0)], 16),
            load(0x228, vec![Op::Deref64(0), Op::Deref64(0)], 20),
        ];
        put(kp, 0, &[0xEE; 24]);
        let cb = rec.cmd();
        let mut resolver = Resolver::new();
        let stamp = Stamp { recording: 0, start: 0, now: 0 };
        assert!(resolver.record(cb, &jobs, stamp, 51, 3, rec.ring().address(), &table, true).unwrap());
        rec.submit_wait().unwrap();
        let d: Vec<u32> = (0..24).map(|i| unsafe { kp.add(i).read() }).collect();
        assert_eq!(&d[0..3], &[0xC0, 0xC1, 0xC2], "a canonical pointer lands on its low 48 bits");
        assert_eq!(&d[4..7], &[0xB0, 0xB1, 0xB2], "a plain pointer is unchanged");
        assert_eq!(&d[8..11], &[0, 0, 0], "bits 63:48 of 0x0010 are refused: the null outcome");
        assert_eq!(&d[12..15], &[0, 0, 0], "0xFFFF with bit 47 clear is refused: the null outcome");
        assert_eq!(&d[16..19], &[0xC0, 0xC1, 0xC2], "a canonical pointer read from memory a canonical pointer names");
        assert_eq!(&d[20..23], &[0xC0, 0xC1, 0xC2], "a plain pointer to a canonical pointer");
        let mut h: Vec<String> = rec.ring().holes_after_fence().iter().map(|h| h.name.clone()).collect();
        h.sort();
        assert_eq!(h, ["pointer_bits_63_48_undefined", "pointer_bits_63_48_undefined"]);
        let canonical = rec.ring().after_fence().1.iter().filter(|u| u.code == rdna::kernels::USE_POINTER_CANONICAL).count();
        // Job 0: one canonical pointer; job 4: two; job 5: one (the first pointer is plain).
        assert_eq!(canonical, 1 + 2 + 1, "the canonical pointers the kernel took at their low 48 bits");
    }

    /// Needs a device: `cargo test ... the_args_job_on_the_device -- --ignored`. The args job (`rdna::kernels::JOB_ARGS`): indexed
    /// records with a vertex word, a start instance and a range past the index buffer; a counted draw whose count word is below
    /// its count; a dispatch of thread dimensions, and one past `maxComputeWorkGroupCount`.
    #[test]
    #[ignore]
    fn the_args_job_on_the_device() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use super::super::issue::seam::Recorder;
        use rdna::kernels as k;
        let _one_stream = super::super::bindless::one_stream();
        crate::gpu::vk::init().unwrap();
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        let c = ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::INDIRECT_BUFFER;
        let mem = |bytes: u64| {
            let (b, _, p) = c.host_buffer(bytes, usage).unwrap();
            unsafe { std::ptr::write_bytes(p, 0xEE, bytes as usize) };
            (b, p.cast::<u32>(), c.buffer_address(b))
        };
        let (_sb, sp, sa) = mem(4096);
        let (db, dp, da) = mem(4096);
        let put = |p: *mut u32, at: usize, w: &[u32]| unsafe { w.iter().enumerate().for_each(|(i, v)| p.add(at + i).write(*v)) };
        // Source: four indexed records 28 bytes apart (dwords 0, 7, 14, 21), a counted draw's two 16-byte records and the count word
        // 2 (dwords 40..), a thread-dimension dispatch (dword 60) and one of 70000 groups (dword 64).
        put(sp, 0, &[10, 2, 5, 0, 0]);
        put(sp, 7, &[10, 1, 0, 3, 0]);
        put(sp, 14, &[100, 1, 50, 0, 0]);
        put(sp, 21, &[6, 1, 58, 0, 9]);
        put(sp, 40, &[3, 4, 0, 0, 3, 4, 0, 7]);
        put(sp, 50, &[2]);
        put(sp, 60, &[1000, 3, 1]);
        put(sp, 64, &[70000, 1, 1]);
        // Thread dimensions with the last group's counts written to the module's dword (covcomp3): 1000 threads of a group of 64 leave 40, a whole
        // number of groups leaves 0, and a registers' count that differs from the remainder launches nothing.
        put(sp, 68, &[128, 3, 1]);
                let base = ArgsJob { src: sa, guest: 0xA000, form: k::ARGS_FORM_INDEXED, count: 4, flags: k::ARGS_ZERO_VERTEX | k::ARGS_ZERO_INSTANCE, src_stride: 28, dst_stride: 20, index_elems: 64, count_src: 0, count_dst: 0, tail_dst: 0, empty_last: 0, limits: [65535; 3], local: [1; 3] };
        let jobs = vec![
            Job::args(base.clone(), (db, 0)),
            Job::args(ArgsJob { src: sa + 160, guest: 0xB000, form: k::ARGS_FORM_DRAW, count: 5, flags: k::ARGS_ZERO_VERTEX | k::ARGS_ZERO_INSTANCE | k::ARGS_COUNT_WORD, src_stride: 16, dst_stride: 16, index_elems: 0, count_src: sa + 200, count_dst: da + 256, tail_dst: 0, empty_last: 0, ..base.clone() }, (db, 272)),
            Job::args(ArgsJob { src: sa + 240, guest: 0xC000, form: k::ARGS_FORM_DISPATCH, count: 1, flags: k::ARGS_THREAD_DIMS, src_stride: 12, dst_stride: 12, local: [64, 1, 1], ..base.clone() }, (db, 512)),
            Job::args(ArgsJob { src: sa + 256, guest: 0xD000, form: k::ARGS_FORM_DISPATCH, count: 1, flags: 0, src_stride: 12, dst_stride: 12, ..base.clone() }, (db, 528)),
            Job::args(ArgsJob { src: sa + 240, guest: 0xE000, form: k::ARGS_FORM_DISPATCH, count: 1, flags: k::ARGS_THREAD_DIMS | k::ARGS_TAIL_WORD, src_stride: 12, dst_stride: 12, local: [64, 1, 1], tail_dst: da + 1024, ..base.clone() }, (db, 544)),
            Job::args(ArgsJob { src: sa + 272, guest: 0xE100, form: k::ARGS_FORM_DISPATCH, count: 1, flags: k::ARGS_THREAD_DIMS | k::ARGS_TAIL_WORD, src_stride: 12, dst_stride: 12, local: [64, 1, 1], tail_dst: da + 1028, empty_last: 0, ..base.clone() }, (db, 560)),
            Job::args(ArgsJob { src: sa + 240, guest: 0xE200, form: k::ARGS_FORM_DISPATCH, count: 1, flags: k::ARGS_THREAD_DIMS | k::ARGS_TAIL_WORD, src_stride: 12, dst_stride: 12, local: [64, 1, 1], tail_dst: da + 1032, empty_last: 0, ..base.clone() }, (db, 576)),
            Job::args(ArgsJob { src: sa + 240, guest: 0xE300, form: k::ARGS_FORM_DISPATCH, count: 1, flags: k::ARGS_THREAD_DIMS | k::ARGS_TAIL_WORD, src_stride: 12, dst_stride: 12, local: [64, 1, 1], tail_dst: da + 1036, empty_last: 0, ..base.clone() }, (db, 592)),
            // Groups of (1000, 3, 1) with the last group empty on X and Z (PARTIAL_TG_EN with those counts 0, covcomp4): one group less on each, Z never below 0.
            Job::args(ArgsJob { src: sa + 240, guest: 0xE400, form: k::ARGS_FORM_DISPATCH, count: 1, flags: 0, src_stride: 12, dst_stride: 12, local: [64, 1, 1], empty_last: 0b101, ..base.clone() }, (db, 608)),
        ];
        let table = DeviceRuns { version: 1, runs: std::sync::Arc::new(Vec::new()) };
        drop(super::super::bindless::table().unwrap());
        let cb = rec.cmd();
        let mut resolver = Resolver::new();
        assert!(resolver.record(cb, &jobs, Stamp::default(), 9, 0, rec.ring().address(), &table, false).unwrap());
        rec.submit_wait().unwrap();
        let d: Vec<u32> = (0..272).map(|i| unsafe { dp.add(i).read() }).collect();
        // The four records: a record the packet or Vulkan does not allow keeps its words and draws no instance.
        assert_eq!(&d[0..5], &[10, 2, 5, 0, 0]);
        assert_eq!(&d[5..10], &[10, 0, 0, 3, 0], "a vertex word where the packet has no location");
        assert_eq!(&d[10..15], &[100, 0, 50, 0, 0], "firstIndex + indexCount 150 past 64 elements");
        assert_eq!(&d[15..20], &[6, 0, 58, 0, 9], "a start instance where the stage has no slot");
        // The counted draw: min(2, 5) written to the ring and two records copied (the second refused); the rest untouched.
        assert_eq!(d[64], 2);
        assert_eq!(&d[68..72], &[3, 4, 0, 0]);
        assert_eq!(&d[72..76], &[3, 0, 0, 7]);
        assert_eq!(d[76], 0xEEEE_EEEE);
        // The dispatches: ceil(1000 / 64) = 16 groups of 3 x 1; and 70000 over the limit launches none.
        assert_eq!(&d[128..131], &[16, 3, 1]);
        assert_eq!(&d[132..135], &[0, 0, 0]);
        // The tail dwords: 1000 mod 64 = 40 (alone, and with a registers' count beside it: the dimension in threads decides, covcomp4); a whole number of
        // groups writes 0.
        assert_eq!(&d[136..139], &[16, 3, 1]);
        assert_eq!(d[256], 40);
        assert_eq!(&d[140..143], &[2, 3, 1]);
        assert_eq!(d[257], 0);
        assert_eq!(&d[144..147], &[16, 3, 1], "a registers' count that is not the remainder is not read");
        assert_eq!(d[258], 40);
        assert_eq!(&d[148..151], &[16, 3, 1]);
        assert_eq!(d[259], 40);
        assert_eq!(&d[152..155], &[999, 3, 0], "the last group of X and Z is empty: one group less on each");
        assert_eq!(d[260], 0xEEEE_EEEE, "no job writes past its own dword");
        let mut h: Vec<(u64, String)> = rec.ring().holes_after_fence().iter().map(|h| (h.addr, h.name.clone())).collect();
        h.sort();
        assert_eq!(h, [(0xA000, "indirect_base_vertex".to_string()), (0xB000, "indirect_start_instance".to_string()), (0xD000, "indirect_groups_over_limit".to_string())]);
    }

    /// The kernel against the CPU's rule over descriptor words swept through their fields (every combination of base, record
    /// count, stride, OOB_SELECT, ADD_TID, destination select and format expectation of a V#; T# and S# words that hit, miss, differ
    /// in binding and are out of layout): the records, the slots and the holes the kernel gives equal the CPU's.
    fn sweep_against_the_cpu_rule() {
        use super::super::bindless::{Key, Purpose, Value};
        use super::super::issue::seam::Recorder;
        use super::super::ring;
        let c = ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let mem = |bytes: u64| {
            let (b, _, p) = c.host_buffer(bytes, usage).unwrap();
            unsafe { std::ptr::write_bytes(p, 0, bytes as usize) };
            (b, p.cast::<u32>(), c.buffer_address(b))
        };
        let (_b, bp, ba) = mem(65536);
        let (block, kp, _) = mem(4096);
        let gb = 0x2_0000_0000u64;
        let runs = vec![DevRun { start: gb, end: gb + 65536, dev: ba }];
        let table = DeviceRuns { version: 1, runs: std::sync::Arc::new(runs.clone()) };
        let put = |at: usize, w: &[u32]| unsafe { w.iter().enumerate().for_each(|(i, v)| bp.add(at + i).write(*v)) };
        // The keys of the T# and S# words: n % 4 is 0 absent, 1 a hit, 2 a hit of another binding, 3 out of layout.
        let t = |n: u32| [n, n ^ 7, 3, 4, 5, 6, 7, 8];
        let s_ = |n: u32| [n, n ^ 5, 3, 4];
        {
            let mut tb = super::super::bindless::table().unwrap();
            for n in 0..32u32 {
                let (binding, ok) = match n % 4 {
                    1 => (1, 1),
                    2 => (2, 1),
                    3 => (1, 0),
                    _ => continue,
                };
                tb.test_key(Key::tsharp(&t(0x100 + n), Purpose::SampledReadOnly), Value { index: 100 + n, dim: 0, class: 0, binding, layout_ok: ok });
                tb.test_key(Key::ssharp(&s_(0x200 + n), false, None), Value { index: 200 + n, dim: 0, class: 0, binding: if n % 4 == 2 { 3 } else { 0 }, layout_ok: if n % 4 == 3 { 0 } else { 1 } });
            }
        }
        // The V# cases.
        let mut cases: Vec<([u32; 4], bool, (u8, u16))> = Vec::new();
        for base in [gb + 0x200, gb + 0x20000, gb + 0xFFF0] {
            for stride in [0u32, 4, 16, 0x3fff] {
                for n in [0u32, 8, 0x20000] {
                    for oob in 0..4u32 {
                        for tid in [0u32, 1] {
                            for dsel in [0xFACu32, 0xFA9] {
                                for mode in 0..3u32 {
                                    // Word 1 bits 31:30: SWIZZLE_ENABLE and CACHE_SWIZZLE (only the first run of fields has them all).
                                    for hi in [0u32, 1 << 30, 1 << 31, 3 << 30] {
                                        if hi != 0 && (base != gb + 0x200 || dsel != 0xFAC || mode != 1) {
                                            continue;
                                        }
                                        // Word 3 bits 31:30 (TYPE, 0 for a buffer) and bits 20:19 and 25 (no source lists them): refused by name
                                        // (`buffer_type_not_buffer`, `buffer_words_unmapped`), the first of them whatever the other fields hold; also
                                        // RESOURCE_LEVEL (24) and LLC_NOALLOC (27:26), which change nothing.
                                        for top in [0u32, 1 << 30, 2 << 30, 3 << 30, 1 << 19, 1 << 20, 1 << 25, 3 << 19, 3 << 30 | 1 << 25, 1 << 24, 3 << 26] {
                                            if top != 0 && (hi != 0 || base != gb + 0x200 || dsel != 0xFAC || stride > 4 || n == 0x20000) {
                                                continue;
                                            }
                                            let w = [base as u32, (base >> 32) as u32 | stride << 16 | hi, n, dsel | (0x2A << 12) | tid << 23 | oob << 28 | top];
                                            let own = (((w[3] >> 12) & 0x7f) as u8, (w[3] & 0xfff) as u16);
                                            let (formatted, expect) = match mode {
                                                0 => (false, (0, 0)),
                                                1 => (true, own),
                                                _ => (true, (own.0 ^ 1, own.1)),
                                            };
                                            cases.push((w, formatted, expect));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // FORMAT 0 (INVALID): an unbound resource for the vector accesses, no records whatever the spec (covdesc R1; the scalar jobs among these keep the range).
        for base in [gb + 0x200, 0x5000u64] {
            for stride in [0u32, 4, 16] {
                for n in [0u32, 8, 0x20000] {
                    for oob in 0..4u32 {
                        for dsel in [0xFACu32, 0xFA9] {
                            for (formatted, expect) in [(false, (0u8, 0u16)), (true, (0, dsel as u16)), (true, (75, dsel as u16))] {
                                cases.push(([base as u32, (base >> 32) as u32 | stride << 16, n, dsel | oob << 28], formatted, expect));
                            }
                        }
                    }
                }
            }
        }
        let mut checked = 0usize;
        let mut failures = Vec::new();
        let mut run = |batch: &str, jobs: Vec<Job>, expect: &dyn Fn(usize, &[u32], Option<&str>) -> Option<String>, first_addr: &dyn Fn(usize) -> u64| {
            const SEQ: u32 = 7;
            const QUEUE: u32 = 0;
            let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
            let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
            unsafe { std::ptr::write_bytes(kp, 0, 1024) };
            let cb = rec.cmd();
            let mut resolver = Resolver::new();
            assert!(resolver.record(cb, &jobs, Stamp::default(), SEQ, QUEUE, rec.ring().address(), &table, false).unwrap());
            rec.submit_wait().unwrap();
            let d: Vec<u32> = (0..1024).map(|i| unsafe { kp.add(i).read() }).collect();
            let mut by_addr = std::collections::BTreeMap::new();
            for k in 0..jobs.len() {
                assert!(by_addr.insert(first_addr(k), Vec::new()).is_none());
            }
            match ring::raw_test_entries(&rec.ring().bytes()) {
                Ok(entries) => for entry in entries {
                    if (entry.queue, entry.seq) == (QUEUE, SEQ)
                        && let Some(slot) = by_addr.get_mut(&entry.addr)
                    {
                        slot.push(entry);
                    } else {
                        failures.push(format!("{batch} unexpected ring entry {entry:x?}"));
                    }
                },
                Err(reason) => failures.push(format!("{batch} {reason}")),
            }
            for (k, _) in jobs.iter().enumerate() {
                let slot = &by_addr[&first_addr(k)];
                let (valid, name) = match slot.as_slice() {
                    [] => (true, None),
                    [entry] if entry.kind == ring::KIND_HOLE && entry.extra == 0 => {
                        let name = ring::code_name(entry.code);
                        (name.is_some(), name)
                    }
                    _ => (false, None),
                };
                let difference = expect(k, &d, name);
                if !valid || difference.is_some() {
                    let batch_header = resolver.batch.as_ref().unwrap().header as usize;
                    let ptr = resolver.area.as_ref().unwrap().1.0;
                    let header_bytes = rdna::kernels::RESOLVE_HEADER_DWORDS as usize * 4;
                    let record_bytes = rdna::kernels::RESOLVE_JOB_DWORDS as usize * 4;
                    let offset = batch_header + header_bytes + k * record_bytes;
                    // The fresh resolver recorded this job and the dispatch is fenced.
                    let record = unsafe { std::slice::from_raw_parts(ptr.add(offset).cast::<u32>(), 14) };
                    failures.push(format!(
                        "{batch} case {k} guest={:x} uploaded job header={record:x?} ring={slot:x?} {}",
                        first_addr(k), difference.as_deref().unwrap_or("invalid ring entry"),
                    ));
                }
                checked += 1;
            }
        };
        let case_proof = |n| match n % 3 {
            0 => BufferProof::default(),
            1 => BufferProof { scalar: false, access: Some((16, 3)) },
            _ => BufferProof { scalar: true, access: None },
        };
        for (b0, chunk) in cases.chunks(64).enumerate() {
            let mut jobs = Vec::new();
            for (k, (w, formatted, expect)) in chunk.iter().enumerate() {
                put(0x800 + 4 * k, w);
                let at = gb + 0x2000 + 16 * k as u64;
                let words = (0..4).map(|j| Src::Chain(Chain { base: at, ops: vec![Op::Deref32(4 * j)] })).collect();
                let proof = case_proof(b0 * 64 + k);
                jobs.push(Job { block: (block, 0), ..Job::buffer(words, 16 * k as u32, 16 * k as u32 + 8, *expect, *formatted).with_buffer_proof(proof) });
            }
            let cases = chunk.to_vec();
            run(&format!("V# batch {b0}"), jobs, &|k, d, name| {
                let (w, formatted, expect) = &cases[k];
                let proof = case_proof(b0 * 64 + k);
                let info = &d[16 * k..16 * k + 4];
                let address = &d[16 * k + 8..16 * k + 13];
                match buffer_record_with(w, *formatted, *expect, &runs, proof) {
                    Ok(r) => {
                        let expected_info = [0, r.stride, r.size, r.limit];
                        let expected_address = [r.addr as u32, (r.addr >> 32) as u32, r.size, u32::MAX, r.kind];
                        (name.is_some() || info != expected_info.as_slice() || address != expected_address.as_slice()).then(|| format!(
                            "words={w:x?} formatted={formatted} proof={proof:?} GPU reason={name:?} info={info:x?} address={address:x?}; CPU info={expected_info:x?} address={expected_address:x?}"
                        ))
                    }
                    Err(code) => {
                        let reason = ring::code_name(code).expect("named CPU refusal");
                        (name != Some(reason) || info[2] != 0 || address[2] != 0).then(|| format!(
                            "words={w:x?} formatted={formatted} proof={proof:?} GPU reason={name:?} info={info:x?} address={address:x?}; CPU reason={reason} code={code} expects zero sizes"
                        ))
                    }
                }
            }, &|k| gb + 0x2000 + 16 * k as u64);
        }
        // T# and S# words: slot of a hit, the null slot with the named hole otherwise.
        let mut jobs = Vec::new();
        for n in 0..32u32 {
            put(0x1000 + 8 * n as usize, &t(0x100 + n));
            let at = gb + 0x4000 + 32 * u64::from(n);
            let words = (0..8).map(|j| Src::Chain(Chain { base: at, ops: vec![Op::Deref32(4 * j)] })).collect();
            jobs.push(Job { block: (block, 0), ..Job::image(words, n, 1) });
        }
        for n in 0..16u32 {
            let at = gb + 0x5400 + 16 * u64::from(n);
            let words = (0..4).map(|j| Src::Chain(Chain { base: at, ops: vec![Op::Deref32(4 * j)] })).collect();
            jobs.push(Job { block: (block, 0), ..Job::sampler(words, 32 + n, 0) });
        }
        // (The words' own places: T# n at gb + 0x4000 + 32 n = dword 0x1000 + 8 n; S# n at gb + 0x5400 + 16 n = dword 0x1500 + 4 n.)
        for n in 0..16u32 {
            put(0x1500 + 4 * n as usize, &s_(0x200 + n));
        }
        run("T# and S#", jobs, &|k, d, name| {
            let (n, image) = if k < 32 { (k as u32, true) } else { (k as u32 - 32, false) };
            let (want_slot, want) = match (n % 4, image) {
                (1, true) => (100 + n, None),
                (2, true) => (0, Some("desc_gpu_spec_differs")),
                (3, true) => (0, Some("desc_gpu_layout")),
                (0, true) => (0, Some("desc_gpu_image_unregistered")),
                (1, false) => (200 + n, None),
                (2, false) => (0, Some("desc_gpu_spec_differs")),
                (3, false) => (0, Some("desc_gpu_layout")),
                _ => (0, Some("desc_gpu_sampler_unregistered")),
            };
            ((d[k], name) != (want_slot, want)).then(|| format!(
                "GPU slot={} reason={name:?}; CPU slot={want_slot} reason={want:?}", d[k],
            ))
        }, &|k| if k < 32 { gb + 0x4000 + 32 * k as u64 } else { gb + 0x5400 + 16 * (k as u64 - 32) });
        assert!(checked >= 1700, "{checked}");
        assert!(failures.is_empty(), "{} sweep differences across {checked} cases:\n{}", failures.len(), failures.join("\n"));
    }
}

/// IA items 1 and 2: a moved map is a retake, not an unbounded store; the CPU's bytes of an engine-owned run are staged and copied
/// into place before the read, and then are a Host version.
#[cfg(test)]
mod n20ia_tests {
    use super::*;
    use super::super::issue::seam::{RangeMark, fakes::NoteRecorder};
    use super::super::resource::{Batch, Destination, Timeline, UnresolvedDestination, Visibility};
    use crate::mem::{BackingRun, DirectBacking};
    use ash::vk::Handle;
    use std::cell::{Cell, RefCell};

    const GUEST: u64 = 0x10_0000;
    const LEN: u64 = 0x100;

    fn consumer() -> Operation {
        Operation {
            at: At { queue: 0, submit: 1, packet: 8, seq: 2 },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0,
        }
    }

    fn bytes(base: u64, len: u64) -> GuestRange { GuestRange { base, len } }

    fn mark() -> RangeMark { RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 } }

    fn owned_run() -> Backing {
        Backing { allocation: 1, storage: Storage::Owned { bytes: bytes(GUEST, LEN), offset: 0, lifetime: 1 }, mark: mark(), watch: 3 }
    }

    fn direct_run(guest: u64, len: u64) -> Backing {
        Backing {
            allocation: 2,
            storage: Storage::Direct(BackingRun {
                guest, backing: DirectBacking { physical: guest + 0x1000, len, lifetime: 1, exposure: 0 }, writer_protected: true,
            }),
            mark: mark(), watch: 3,
        }
    }

    /// The buffer the read goes to: 0x40 bytes into a buffer.
    fn buffer() -> BufRef { BufRef { buffer: vk::Buffer::from_raw(7), offset: 0x40, len: LEN } }

    fn region() -> Region {
        Region { resource: Resource::Buffer(buffer()), bytes: bytes(GUEST, LEN), rect: None, z: None, samples: None }
    }

    fn host(bytes: GuestRange) -> Region { Region { resource: Resource::Host, bytes, rect: None, z: None, samples: None } }

    /// The game's memory as the CPU walk sees it: each byte is the low byte of its address. `gpu` says a recorded GPU write covers it.
    struct Memory {
        gpu: Cell<bool>,
        unreadable: Cell<bool>,
        gate: Gate,
    }

    /// The visibility check: refused with `why` until the uploader has copied something (a made-up stand-in for the history's answer).
    struct Gate { copied: Cell<u32>, why: Cell<&'static str> }

    impl Visibility for Gate {
        fn check(&self, _: Access, _: Region, _: &[Backing]) -> Result<Dependency, &'static str> {
            if self.copied.get() > 0 { Ok(Dependency::Ready) } else { Err(self.why.get()) }
        }
        fn narrow(&self, _: &UnresolvedDestination, _: Destination) -> Result<(), &'static str> { Err("resource_visibility_unavailable") }
        fn indirect(&self, _: Operation, _: GuestRange, _: &[Backing]) -> Result<BufRef, &'static str> { Err("resource_visibility_unavailable") }
    }

    impl Arena for Memory {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("resource_visibility_unavailable") }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            if self.unreadable.get() {
                return Err("desc_block_gpu_written");
            }
            for (i, byte) in out.iter_mut().enumerate() { *byte = (r.base + i as u64) as u8; }
            Ok(())
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn gpu_written(&self, _: GuestRange) -> bool { self.gpu.get() }
        fn visibility(&self) -> Result<&dyn Visibility, &'static str> { Ok(&self.gate) }
    }

    fn memory() -> Memory {
        Memory { gpu: Cell::new(false), unreadable: Cell::new(false), gate: Gate { copied: Cell::new(0), why: Cell::new("read_before_write") } }
    }

    /// A store with the real history, and the one owned run the aliases name.
    struct Store {
        images: super::super::images::NativeImages<super::super::images::NoDiag>,
        runs: Vec<Backing>,
    }

    impl ImageStore for Store {
        fn texture(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &[u32; 8], _: bool) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn color_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs, _: u32) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn depth_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn sampler(&mut self, _: &[u32; 4]) -> Result<vk::Sampler, &'static str> { Err("resource_visibility_unavailable") }
        fn written(&self, _: u64) -> Option<super::super::issue::seam::Surface> { None }
        fn with_history(&mut self, visit: &mut dyn FnMut(&mut dyn super::super::resource::ResourceHistory) -> Result<(), &'static str>) -> Result<(), &'static str> {
            self.images.with_history(visit)
        }
        fn with_aliases(&self, visit: &mut dyn FnMut(&dyn super::super::resource::AliasInvalidation) -> Result<(), &'static str>) -> Result<(), &'static str> {
            let runs = self.runs.clone();
            let backing = move |_: &dyn Arena, region: Region| {
                let mut found = Vec::new();
                for run in &runs {
                    let held = run.guest_range();
                    let lo = held.base.max(region.bytes.base);
                    let hi = (held.base + held.len).min(region.bytes.base + region.bytes.len);
                    if lo < hi { found.push(run.clip(bytes(lo, hi - lo))?); }
                }
                Ok(found)
            };
            let versions = |_, _: &mut dyn FnMut(&super::super::resource::ResourceVersion) -> Result<(), &'static str>| Ok(());
            let plan = super::super::images::NativeImages::<super::super::images::NoDiag>::alias_plan(&backing, &versions);
            visit(&plan)
        }
    }

    fn store(runs: Vec<Backing>) -> Store {
        Store { images: super::super::images::NativeImages::new(), runs }
    }

    /// The bytes the read finds in the history, per clip: "host", "gpu", or the reason nothing is there.
    fn found(store: &mut Store, runs: &[Backing]) -> Vec<String> {
        let access = Access::Gpu { op: consumer(), usage: Use::Read };
        let mut out = Vec::new();
        store.with_history(&mut |history| {
            history.inspect(region(), runs, access, &mut |clip, evidence| {
                out.push(format!("{:#x}+{:#x} {}", clip.bytes.base, clip.bytes.len, match evidence {
                    Evidence::Version(v) => match &v.producer { Producer::Host { .. } => "host".to_string(), Producer::Gpu { .. } => "gpu".to_string() },
                    Evidence::Missing(why) => why.to_string(),
                    Evidence::Blocked(_) => "blocked".to_string(),
                }));
                Ok(())
            })
        }).unwrap();
        out
    }

    /// Records each copy; `pending` says a CP effect is pending over the bytes.
    struct Copies<'a> {
        copies: RefCell<Vec<(BufRef, Vec<u8>)>>,
        pending: Cell<bool>,
        gate: Option<&'a Gate>,
    }

    impl RunUploader for Copies<'_> {
        fn cp_pending(&self, _: u64, _: u64) -> bool { self.pending.get() }
        fn copy_into(&mut self, rec: &mut dyn Recorder, dst: BufRef, data: &[u8]) -> Result<(), &'static str> {
            rec.buffer_use(dst, Use::TransferDst);
            self.copies.borrow_mut().push((dst, data.to_vec()));
            if let Some(gate) = self.gate { gate.copied.set(gate.copied.get() + 1); }
            Ok(())
        }
    }

    fn copies() -> Copies<'static> { Copies { copies: RefCell::new(Vec::new()), pending: Cell::new(false), gate: None } }

    /// Item 2: the CPU's bytes of an owned run, nothing else covering them, are copied into the read's buffer at their place, on the
    /// recorder, after the transfer write is declared, and the history then holds them as Host bytes. Taken again, nothing is copied.
    #[test]
    fn n20ia_the_cpu_bytes_of_an_owned_run_are_staged_copied_and_become_a_host_version() {
        let arena = memory();
        let runs = vec![owned_run()];
        let mut images = store(runs.clone());
        let mut rec = NoteRecorder::default();
        let mut up = copies();
        assert_eq!(found(&mut images, &runs), [format!("{GUEST:#x}+{LEN:#x} read_before_write")]);
        assert_eq!(upload_cpu_bytes(&arena, &mut images, &mut rec, &mut up, consumer(), region(), &runs), Ok(1));
        let copied = up.copies.borrow();
        assert_eq!(copied.len(), 1);
        assert_eq!(copied[0].0, BufRef { buffer: vk::Buffer::from_raw(7), offset: 0x40, len: LEN });
        assert_eq!(copied[0].1.len(), LEN as usize);
        assert_eq!(copied[0].1[5], (GUEST + 5) as u8, "the arena's bytes, at their own addresses");
        assert_eq!(rec.0, [format!("buffer 0x40+{LEN:#x} TransferDst")]);
        assert_eq!(found(&mut images, &runs), [format!("{GUEST:#x}+{LEN:#x} host")]);
        // Must change nothing: bytes that now have a version are not uploaded again.
        drop(copied);
        assert_eq!(upload_cpu_bytes(&arena, &mut images, &mut rec, &mut up, consumer(), region(), &runs), Ok(0));
        assert_eq!(up.copies.borrow().len(), 1);
    }

    /// Item 2: a clip that already has a version is not copied again, and the missing clip is copied at its own place of the buffer.
    #[test]
    fn n20ia_only_the_clip_without_a_version_is_copied_at_its_own_offset() {
        let arena = memory();
        let runs = vec![owned_run()];
        let mut images = store(runs.clone());
        let first = bytes(GUEST, 0x80);
        images.images.resource_history().host_write(host(first), owned_run().clip(first).unwrap(), 2, &[]).unwrap();
        let mut rec = NoteRecorder::default();
        let mut up = copies();
        assert_eq!(upload_cpu_bytes(&arena, &mut images, &mut rec, &mut up, consumer(), region(), &runs), Ok(1));
        let copied = up.copies.borrow();
        assert_eq!(copied.len(), 1);
        assert_eq!(copied[0].0, BufRef { buffer: vk::Buffer::from_raw(7), offset: 0x40 + 0x80, len: 0x80 });
        assert_eq!(copied[0].1[0], (GUEST + 0x80) as u8);
    }

    /// Item 2 guards: a recorded GPU write over the bytes, a CP effect pending over them, an arena that will not give them, a read whose
    /// every run is the game's own memory (the read path's, not this one's), and a GPU version in the history all keep the refusal
    /// and record nothing.
    #[test]
    fn n20ia_a_guard_keeps_the_refusal_and_records_nothing() {
        let runs = vec![owned_run()];
        let run = |arena: &Memory, up: &mut Copies<'_>, images: &mut Store, runs: &[Backing]| {
            let mut rec = NoteRecorder::default();
            let said = upload_cpu_bytes(arena, images, &mut rec, up, consumer(), region(), runs);
            (said, rec.0.len())
        };
        // A recorded GPU write of the arena covers the bytes.
        let arena = memory();
        arena.gpu.set(true);
        let (mut images, mut up) = (store(runs.clone()), copies());
        assert_eq!(run(&arena, &mut up, &mut images, &runs), (Ok(0), 0));
        assert_eq!(found(&mut images, &runs), [format!("{GUEST:#x}+{LEN:#x} read_before_write")]);
        // A CP effect is pending over them.
        let arena = memory();
        let (mut images, mut up) = (store(runs.clone()), copies());
        up.pending.set(true);
        assert_eq!(run(&arena, &mut up, &mut images, &runs), (Ok(0), 0));
        // The arena refuses its bytes.
        arena.unreadable.set(true);
        up.pending.set(false);
        assert_eq!(run(&arena, &mut up, &mut images, &runs), (Ok(0), 0));
        assert_eq!(found(&mut images, &runs), [format!("{GUEST:#x}+{LEN:#x} read_before_write")]);
        // Every run is the game's own memory: the device reads it in place, so this path does nothing.
        let arena = memory();
        let direct = vec![direct_run(GUEST, LEN)];
        let (mut images, mut up) = (store(direct.clone()), copies());
        assert_eq!(run(&arena, &mut up, &mut images, &direct), (Ok(0), 0));
        // A GPU version of the clip, complete: the owned copy holds bytes memory does not, so memory does not replace them. Nothing is
        // recorded for it (the history is asked first).
        let (mut images, mut up) = (store(runs.clone()), copies());
        let reach = region();
        let writer = Operation { at: At { queue: 0, submit: 1, packet: 4, seq: 1 }, ..consumer() };
        let declaration = super::super::resource::WriteDeclaration {
            op: writer, output: 0, usage: Use::Write, reach, load: super::super::resource::Coverage::None,
            overwrite: super::super::resource::Coverage::Whole,
        };
        let mut writes = vec![RecordedWrite::fixture(declaration, owned_run(), super::super::resource::Store {
            region: reach, overwrite: super::super::resource::Coverage::Whole, content: Content::Plain, origin: None,
        })];
        images.images.resource_history().publish(
            super::super::resource::VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), &[], &mut Vec::new()).unwrap();
        images.images.resource_history().progress(writer.batch, Phase::Completed).unwrap();
        assert_eq!(found(&mut images, &runs), [format!("{GUEST:#x}+{LEN:#x} gpu")]);
        assert_eq!(run(&memory(), &mut up, &mut images, &runs), (Ok(0), 0));
        assert_eq!(found(&mut images, &runs), [format!("{GUEST:#x}+{LEN:#x} gpu")]);
        // The three names memory can answer, and no other.
        for why in ["read_before_write", "cpu_write_clip_changed", "cpu_write_history_expired"] { assert!(cpu_bytes_answer(why)); }
        for why in ["unrun_writer_read", "resource_unordered_writers", "cpu_write_mapping_changed", "dispatch_resource_input_pending"] {
            assert!(!cpu_bytes_answer(why));
        }
    }

    /// Item 2, the pin: refused for the CPU's bytes, the uploader copies and the pin is taken again and passes. With no uploader the
    /// refusal is as it was. Another refusal is not retried, and a guard that holds leaves the original name.
    #[test]
    fn n20ia_pin_buffer_input_with_uploads_once_and_the_old_pin_keeps_its_refusal() {
        let runs = vec![owned_run()];
        // No recorder handle: the old function, the old refusal.
        let arena = memory();
        let images = store(runs.clone());
        assert_eq!(pin_buffer_input(&arena, &images, consumer(), bytes(GUEST, LEN), buffer()), Err("read_before_write"));
        // With one: copied, then passed.
        let mut images = store(runs.clone());
        let mut rec = NoteRecorder::default();
        let mut up = Copies { copies: RefCell::new(Vec::new()), pending: Cell::new(false), gate: Some(&arena.gate) };
        assert_eq!(pin_buffer_input_with(&arena, &mut images, &mut rec, &mut up, consumer(), bytes(GUEST, LEN), buffer()), Ok(()));
        assert_eq!(up.copies.borrow().len(), 1);
        // A guard holds: the original name, nothing copied.
        let arena = memory();
        let mut images = store(runs.clone());
        let mut up = Copies { copies: RefCell::new(Vec::new()), pending: Cell::new(true), gate: Some(&arena.gate) };
        assert_eq!(pin_buffer_input_with(&arena, &mut images, &mut rec, &mut up, consumer(), bytes(GUEST, LEN), buffer()), Err("read_before_write"));
        assert!(up.copies.borrow().is_empty());
        // Any other refusal is not retried.
        let arena = memory();
        arena.gate.why.set("dispatch_resource_input_pending");
        let mut images = store(runs.clone());
        let mut up = Copies { copies: RefCell::new(Vec::new()), pending: Cell::new(false), gate: Some(&arena.gate) };
        assert_eq!(pin_buffer_input_with(&arena, &mut images, &mut rec, &mut up, consumer(), bytes(GUEST, LEN), buffer()),
            Err("dispatch_resource_input_pending"));
        assert!(up.copies.borrow().is_empty());
        // The pin that passes with no refusal makes no upload.
        let arena = memory();
        arena.gate.copied.set(1);
        let mut images = store(runs);
        let mut up = copies();
        assert_eq!(pin_buffer_input_with(&arena, &mut images, &mut rec, &mut up, consumer(), bytes(GUEST, LEN), buffer()), Ok(()));
        assert!(up.copies.borrow().is_empty());
    }

    /// Item 1: a map that moved under the snapshot is the refusal (so the retake takes it, and a second change refuses again), never an
    /// unbounded store. Any other failure of the snapshot keeps the unbounded answer (must change nothing).
    #[test]
    fn n20ia_a_moved_map_under_the_snapshot_is_the_refusal_not_an_unbounded_store() {
        struct Snapshots(&'static str);
        impl ImageStore for Snapshots {
            fn texture(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &[u32; 8], _: bool) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
            fn color_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs, _: u32) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
            fn depth_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
            fn sampler(&mut self, _: &[u32; 4]) -> Result<vk::Sampler, &'static str> { Err("resource_visibility_unavailable") }
            fn written(&self, _: u64) -> Option<super::super::issue::seam::Surface> { None }
            fn with_aliases(&self, _: &mut dyn FnMut(&dyn super::super::resource::AliasInvalidation) -> Result<(), &'static str>) -> Result<(), &'static str> {
                Err(self.0)
            }
        }
        let arena = memory();
        for (why, answer) in [
            ("cpu_write_mapping_changed", Err("cpu_write_mapping_changed")),
            // n20cq item 1: map work the image store still owes is the same retake.
            ("resource_maps_pending", Err("resource_maps_pending")),
            ("resource_missing_backing", Ok(true)),
            // n20rq: two runs on two maps is a moved map, whatever name the snapshot gave it: the retake, never an unbounded store.
            ("resource_map_changed", Err("cpu_write_mapping_changed")),
            ("resource_alias_unproven", Ok(true)),
        ] {
            let images = Snapshots(why);
            let resolver = ComputeDestinations { arena: &arena, images: &images, verify_input: None, completed: None };
            // Asked twice (the retake): the same answer each time, so a second change refuses.
            for _ in 0..2 {
                assert_eq!(resolver.buffer_or_allocation(bytes(GUEST, LEN), true).map(|d| matches!(d, Destination::Unbounded)), answer, "{why}");
            }
        }
    }

    /// Item 1 (n20cq): the snapshot answers `resource_maps_pending`; `buffer_or_allocation` hands it up (it is not an unbounded store), the
    /// caller applies the map work and asks once more, and the second answer is the store's. Any other failure of the snapshot still answers
    /// unbounded at once.
    #[test]
    fn n20cq_a_pending_map_work_answer_is_one_retake_after_the_apply() {
        use super::super::compute::retake_on_map_change;
        struct Snapshots(Cell<&'static str>);
        impl ImageStore for Snapshots {
            fn texture(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &[u32; 8], _: bool) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
            fn color_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs, _: u32) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
            fn depth_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
            fn sampler(&mut self, _: &[u32; 4]) -> Result<vk::Sampler, &'static str> { Err("resource_visibility_unavailable") }
            fn written(&self, _: u64) -> Option<super::super::issue::seam::Surface> { None }
            fn with_aliases(&self, _: &mut dyn FnMut(&dyn super::super::resource::AliasInvalidation) -> Result<(), &'static str>) -> Result<(), &'static str> {
                Err(self.0.get())
            }
        }
        let arena = memory();
        // The map work lands (the apply), and the second snapshot fails for another reason: unbounded, and the apply ran once.
        for (first, after, answer) in [
            ("resource_maps_pending", "resource_missing_backing", Ok(true)),
            ("cpu_write_mapping_changed", "resource_missing_backing", Ok(true)),
            // The work is still owed after the apply: the second answer refuses with its own name.
            ("resource_maps_pending", "resource_maps_pending", Err("resource_maps_pending")),
            // Another failure is final at once: no apply, no second try.
            ("resource_missing_backing", "resource_maps_pending", Ok(true)),
        ] {
            let images = Snapshots(Cell::new(first));
            let resolver = ComputeDestinations { arena: &arena, images: &images, verify_input: None, completed: None };
            let mut applied = 0u32;
            let result = retake_on_map_change(&mut applied, |_| {
                resolver.buffer_or_allocation(bytes(GUEST, LEN), true).map(|d| matches!(d, Destination::Unbounded))
            }, |applied| { *applied += 1; images.0.set(after); });
            let retaken = first == "resource_maps_pending" || first == "cpu_write_mapping_changed";
            assert_eq!((result, applied), (answer, u32::from(retaken)), "{first} then {after}");
        }
        assert!(map_work_owed("resource_maps_pending") && map_work_owed("cpu_write_mapping_changed"));
        for other in ["resource_missing_backing", "resource_map_changed", "resource_alias_unproven", "read_before_write", ""] {
            assert!(!map_work_owed(other), "{other}");
        }
    }

    fn marked(map: u64) -> super::super::issue::seam::RangeMark {
        super::super::issue::seam::RangeMark { touched: 0, image: 0, cp: 0, map, copies: 0 }
    }

    /// An arena that keeps the one mark the alias walk compares with the map.
    struct Marked(super::super::issue::seam::RangeMark);

    impl Arena for Marked {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("resource_visibility_unavailable") }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err("desc_block_gpu_written") }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn range_mark(&self) -> Option<super::super::issue::seam::RangeMark> { Some(self.0) }
    }

    /// Item 3 (n20cq): an Owned run has exactly one view (`mem::resource_backing_aliases`), so the alias walk answers its run with no alias
    /// instead of None (which made the store unbounded). Both kinds are held to the map they were captured under, so a moved map is a
    /// retake. Must change nothing: a Direct run under a moved map is still None, and so is a mix with one.
    #[test]
    fn n20cq_an_owned_run_has_no_alias_and_the_walk_still_holds_every_run_to_the_map() {
        let direct = Backing { mark: marked(7), ..direct_run(GUEST, LEN) };
        let owned = Backing { mark: marked(7), ..owned_run() };
        let arena = Marked(marked(7));
        // Owned: bounded, no alias, with no map row read at all.
        assert_eq!(aliases_in_map(&arena, &[owned], 7, &[]), Some(Vec::new()));
        assert_eq!(aliases_in_map(&arena, &[owned, owned], 7, &[]), Some(Vec::new()));
        // A map that moved since the capture is not an answer for either kind (the caller retakes: `map_moved_under`).
        assert_eq!(aliases_in_map(&arena, &[owned], 8, &[]), None, "owned run, newer map");
        assert_eq!(aliases_in_map(&arena, &[direct], 8, &[]), None, "direct run, newer map");
        assert_eq!(aliases_in_map(&arena, &[owned, direct], 8, &[]), None);
        assert_eq!(aliases_in_map(&Marked(marked(6)), &[owned], 7, &[]), None, "the arena's own mark is older than the map");
        assert_eq!(aliases_in_map(&Marked(marked(6)), &[direct], 7, &[]), None);
        let stale = Backing { mark: marked(6), ..owned };
        assert_eq!(aliases_in_map(&arena, &[owned, stale], 7, &[]), None, "one run of an older map");
        // A Direct run with no other Direct mapping of its physical bytes has no alias either, as before.
        assert_eq!(aliases_in_map(&arena, &[direct], 7, &[]), Some(Vec::new()));
        // The probe names the case, by the kinds of the runs the walk could not prove.
        assert_eq!(alias_walk_case(&arena, &[]), "alias_walk_empty");
        let moved = |run: Backing| Backing { mark: marked(u64::MAX), ..run };
        for runs in [vec![moved(owned)], vec![moved(direct)], vec![moved(owned), moved(direct)]] {
            assert_eq!(alias_walk_case(&arena, &runs), "map_moved");
        }
    }

    /// Item 3 (n20rq): the GPU read check of the indirect record stages the CPU's bytes of an engine-owned run once and asks again; with
    /// no uploader, a guard that holds (a pending CP effect) or any other refusal, the answer is the check's own and nothing is copied.
    #[test]
    fn n20rq_a_gpu_read_check_stages_the_cpu_bytes_once_and_every_other_refusal_stays() {
        let access = Access::Gpu { op: consumer(), usage: Use::Read };
        let runs = vec![owned_run()];
        // No uploader: the refusal as it was.
        let arena = memory();
        let mut images = store(runs.clone());
        let mut rec = NoteRecorder::default();
        let mut snapshot = runs.clone();
        assert_eq!(check_staged(&arena, &mut images, &mut rec, None, consumer(), access, region(), &mut snapshot), Err("read_before_write"));
        // With one: copied once, the snapshot taken again, the check passes.
        let mut up = Copies { copies: RefCell::new(Vec::new()), pending: Cell::new(false), gate: Some(&arena.gate) };
        assert_eq!(check_staged(&arena, &mut images, &mut rec, Some(&mut up), consumer(), access, region(), &mut snapshot), Ok(Dependency::Ready));
        assert_eq!(up.copies.borrow().len(), 1);
        assert_eq!(snapshot.len(), 1);
        // Must change nothing: a check that passes with no refusal makes no upload.
        assert_eq!(check_staged(&arena, &mut images, &mut rec, Some(&mut up), consumer(), access, region(), &mut snapshot), Ok(Dependency::Ready));
        assert_eq!(up.copies.borrow().len(), 1);
        // A guard holds: the original name, nothing copied.
        let arena = memory();
        let mut images = store(runs.clone());
        let mut up = Copies { copies: RefCell::new(Vec::new()), pending: Cell::new(true), gate: Some(&arena.gate) };
        assert_eq!(check_staged(&arena, &mut images, &mut rec, Some(&mut up), consumer(), access, region(), &mut snapshot), Err("read_before_write"));
        assert!(up.copies.borrow().is_empty());
        // Any other refusal is not staged for.
        let arena = memory();
        arena.gate.why.set("dispatch_resource_input_pending");
        let mut images = store(runs.clone());
        let mut up = Copies { copies: RefCell::new(Vec::new()), pending: Cell::new(false), gate: Some(&arena.gate) };
        assert_eq!(check_staged(&arena, &mut images, &mut rec, Some(&mut up), consumer(), access, region(), &mut snapshot),
            Err("dispatch_resource_input_pending"));
        assert!(up.copies.borrow().is_empty());
        // A run that is the game's own memory is read in place: nothing to stage.
        let arena = memory();
        let direct = vec![direct_run(GUEST, LEN)];
        let mut images = store(direct.clone());
        let mut up = Copies { copies: RefCell::new(Vec::new()), pending: Cell::new(false), gate: Some(&arena.gate) };
        let mut snapshot = direct.clone();
        assert_eq!(check_staged(&arena, &mut images, &mut rec, Some(&mut up), consumer(), access, region(), &mut snapshot), Err("read_before_write"));
        assert!(up.copies.borrow().is_empty());
    }

    /// Item 4 (n20rq): every run of another mapping of the same physical bytes is an alias of a Direct run, whatever its lifetime or
    /// exposure, and it carries the source's own mark and watch. Must change nothing: no run found is no alias.
    #[test]
    fn n20rq_every_view_of_the_same_bytes_is_an_alias_whatever_its_lifetime_or_exposure() {
        let source = Backing { mark: marked(7), watch: 9, ..direct_run(GUEST, LEN) };
        let view = |guest: u64, len: u64, lifetime: u64, exposure: u64| BackingRun {
            guest,
            backing: DirectBacking { physical: GUEST + 0x1000, len, lifetime, exposure },
            writer_protected: false,
        };
        let found = [view(0x20_0000, 0x80, 1, 0), view(0x20_0080, 0x80, 2, 0), view(0x30_0000, LEN, 1, 5)];
        let aliases = view_aliases(source, &found);
        assert_eq!(aliases.len(), 3, "different lifetime and different exposure are kept, not refused");
        for (alias, run) in aliases.iter().zip(found) {
            assert_eq!(alias.storage, Storage::Direct(run));
            assert_eq!((alias.mark, alias.watch, alias.allocation), (source.mark, source.watch, source.allocation));
        }
        assert!(view_aliases(source, &[]).is_empty());
    }

    /// Item 4 (n20rq): a write through one view orders a later read through another view of the same physical bytes (the history
    /// orders by physical bytes), and a read through a view of other bytes sees no such writer.
    #[test]
    fn n20rq_a_write_through_one_view_orders_a_read_through_another() {
        use super::super::issue::seam::RangeMark;
        use super::super::resource::{Coverage, RecordedWrite, Store, VerifiedWrites, WriteDeclaration};
        let mut images = super::super::images::NativeImages::<super::super::images::NoDiag>::new();
        let op = |seq: u64| Operation {
            at: At { queue: 0, submit: 1, packet: seq * 4, seq },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0,
        };
        let view = |guest: u64, physical: u64, buffer: u64| {
            let region = Region {
                resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(buffer), offset: 0, len: 4 }),
                bytes: bytes(guest, 4), rect: None, z: None, samples: None,
            };
            let backing = Backing {
                allocation: 1,
                storage: Storage::Direct(BackingRun {
                    guest, backing: DirectBacking { physical, len: 4, lifetime: 1, exposure: 0 }, writer_protected: true,
                }),
                mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 1 },
                watch: 1,
            };
            (region, backing)
        };
        let (written, written_backing) = view(0x1000, 0x2000, 1);
        let history = images.resource_history();
        let declaration = WriteDeclaration {
            op: op(2), output: 0, usage: Use::Write, reach: written, load: Coverage::None, overwrite: Coverage::Whole,
        };
        let store = Store { region: written, overwrite: Coverage::Whole, content: Content::Plain, origin: None };
        let mut pieces = vec![RecordedWrite::fixture(declaration, written_backing, store)];
        let mut ids = Vec::new();
        history.publish(VerifiedWrites::check(&mut pieces, |_| Err("unexpected_lookup")).unwrap(), &[], &mut ids).unwrap();
        let id = ids[0];
        let read = Access::Gpu { op: op(4), usage: Use::Read };
        let mut seen = |region: Region, backing: Backing| {
            let mut found = Vec::new();
            history.inspect(region, &[backing], read, &mut |_, evidence| {
                found.push(match evidence {
                    Evidence::Version(version) => Some(version.id),
                    _ => None,
                });
                Ok(())
            }).unwrap();
            found
        };
        // The same guest bytes, the same physical bytes: the writer.
        let (same, same_backing) = view(0x1000, 0x2000, 1);
        assert_eq!(seen(same, same_backing), [Some(id)]);
        // Another view of the same physical bytes, at another guest address and through another buffer: the same writer.
        let (other, other_backing) = view(0x9000, 0x2000, 2);
        assert_eq!(seen(other, other_backing), [Some(id)], "the read through the other view is ordered after the write");
        // Must change nothing: a view of other physical bytes meets no writer.
        let (apart, apart_backing) = view(0x1000, 0x8000, 1);
        assert_eq!(seen(apart, apart_backing), [None]);
    }
}

/// Unit BC item 1: the staging ring's bookkeeping and sizing, with no device.
#[cfg(test)]
mod n20bc_tests {
    use super::*;

    fn report(types: &[(vk::MemoryPropertyFlags, u32)], heaps: &[u64]) -> vk::PhysicalDeviceMemoryProperties {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_type_count = types.len() as u32;
        for (i, (flags, heap)) in types.iter().enumerate() {
            m.memory_types[i] = vk::MemoryType { property_flags: *flags, heap_index: *heap };
        }
        m.memory_heap_count = heaps.len() as u32;
        for (i, size) in heaps.iter().enumerate() {
            m.memory_heaps[i] = vk::MemoryHeap { size: *size, flags: vk::MemoryHeapFlags::empty() };
        }
        m
    }

    const HV: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw() | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw());

    #[test]
    fn a_place_follows_the_last_and_keeps_its_alignment() {
        let mut ring = RingState::new(1024);
        assert_eq!(ring.alloc(40, 16, 1), Some(0));
        assert_eq!(ring.alloc(8, 16, 1), Some(48));
        assert_eq!(ring.alloc(16, 16, 1), Some(64));
        assert_eq!(ring.used(), 80);
        // Must change nothing: a zero or oversize request, or an align that is not a power of two, takes nothing.
        assert_eq!(ring.alloc(0, 16, 1), None);
        assert_eq!(ring.alloc(1025, 16, 1), None);
        assert_eq!(ring.alloc(8, 12, 1), None);
        assert_eq!(ring.used(), 80);
    }

    #[test]
    fn a_full_ring_refuses_until_a_serial_is_retired_then_wraps() {
        let mut ring = RingState::new(100);
        assert_eq!(ring.alloc(40, 16, 1), Some(0));
        assert_eq!(ring.alloc(40, 16, 2), Some(48));
        // 88 used, the next 20 would straddle the end: it wraps to 0, which serial 1 still holds.
        assert_eq!(ring.alloc(20, 16, 3), None);
        // Serial 1 is done: its 40 bytes are free, the tail of the ring is skipped, and the place is at the start.
        ring.retire_through(1);
        assert_eq!(ring.alloc(20, 16, 3), Some(0));
        // Serial 2 still holds 48..88, so the next place (after 20 at 0, aligned to 32) fits before it only if it is small.
        assert_eq!(ring.alloc(16, 16, 3), Some(32));
        assert_eq!(ring.alloc(16, 16, 3), None);
        // Everything retired: the ring starts over.
        ring.retire_through(3);
        assert_eq!(ring.used(), 0);
        assert_eq!(ring.alloc(100, 16, 4), Some(0));
        assert_eq!(ring.alloc(1, 16, 4), None);
    }

    #[test]
    fn retiring_an_earlier_serial_changes_nothing_and_a_lower_serial_counts_as_the_last() {
        let mut ring = RingState::new(256);
        ring.alloc(32, 16, 5).unwrap();
        ring.alloc(32, 16, 3).unwrap(); // counts as serial 5
        ring.retire_through(4);
        assert_eq!(ring.used(), 64);
        ring.retire_through(5);
        assert_eq!(ring.used(), 0);
    }

    /// Live places never overlap, over many wraps, with a mix of sizes (a made-up but fixed sequence).
    #[test]
    fn live_places_never_overlap_over_many_wraps() {
        const CAP: u64 = 1000;
        let mut ring = RingState::new(CAP);
        let mut live: Vec<(u64, u64, u64)> = Vec::new(); // serial, at, size
        let mut x = 12345u64;
        let (mut serial, mut done) = (1u64, 0u64);
        let mut wraps = 0;
        for _ in 0..4000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            match (x >> 33) % 7 {
                0 => {
                    // The oldest unfinished serial completes.
                    done += 1;
                    ring.retire_through(done);
                    live.retain(|l| l.0 > done);
                }
                1 => serial += 1,
                _ => {
                    let size = 1 + (x >> 40) % 300;
                    if let Some(at) = ring.alloc(size, 16, serial.max(done + 1)) {
                        assert!(at % 16 == 0 && at + size <= CAP);
                        for &(_, a, n) in &live {
                            assert!(at + size <= a || a + n <= at, "{at}+{size} overlaps {a}+{n}");
                        }
                        if live.last().is_some_and(|l| l.1 > at) { wraps += 1; }
                        live.push((serial.max(done + 1), at, size));
                    }
                }
            }
            assert!(ring.used() <= CAP);
        }
        assert!(wraps > 20, "the sequence must wrap ({wraps})");
    }

    #[test]
    fn the_ring_is_sized_from_the_devices_own_report() {
        let limits = vk::PhysicalDeviceLimits { optimal_buffer_copy_offset_alignment: 256, ..Default::default() };
        // A big host heap: the target.
        let big = report(&[(HV, 0)], &[16 << 30]);
        assert_eq!(staging_ring_bytes(&big, &limits), STAGING_RING_TARGET);
        // A small heap: a 64th of it, cut to the copy alignment.
        let small = report(&[(HV, 0)], &[100 << 20]);
        assert_eq!(staging_ring_bytes(&small, &limits), (100 << 20) / 64 / 256 * 256);
        // The smallest heap of the host-visible, coherent types decides (a BAR window is no place for more).
        let two = report(&[(HV, 0), (HV | vk::MemoryPropertyFlags::DEVICE_LOCAL, 1)], &[16 << 30, 256 << 20]);
        assert_eq!(staging_ring_bytes(&two, &limits), (256 << 20) / 64);
        // Types that are not coherent, or not visible, do not count; with no type at all the lane has no ring.
        let none = report(&[(vk::MemoryPropertyFlags::HOST_VISIBLE, 0), (vk::MemoryPropertyFlags::DEVICE_LOCAL, 1)], &[16 << 30, 8 << 30]);
        assert_eq!(staging_ring_bytes(&none, &limits), 0);
        assert_eq!(staging_ring_bytes(&report(&[], &[]), &limits), 0);
        // A device that offers too little host memory: no ring, every copy takes a one-off buffer.
        let tiny = report(&[(HV, 0)], &[8 << 20]);
        assert_eq!(staging_ring_bytes(&tiny, &limits), 0);
        // A heap index the report does not hold is ignored, not indexed.
        let bad = report(&[(HV, 3)], &[16 << 30]);
        assert_eq!(staging_ring_bytes(&bad, &limits), 0);
        // The alignment is rounded up to a power of two and is at least 16.
        let odd = vk::PhysicalDeviceLimits { optimal_buffer_copy_offset_alignment: 0, ..Default::default() };
        assert_eq!(staging_ring_bytes(&big, &odd) % 16, 0);
        let huge = vk::PhysicalDeviceLimits { optimal_buffer_copy_offset_alignment: 4 << 20, ..Default::default() };
        assert_eq!(staging_ring_bytes(&big, &huge), STAGING_RING_TARGET);
    }
}

/// Unit R (n20rq) items 1 and 2: how a failed snapshot of a store's reach is answered, with made-up arenas and image stores.
#[cfg(test)]
mod n20rq_tests {
    use super::*;
    use super::super::resource::{AliasInvalidation, Destination, Invalidation};
    use crate::mem::{BackingRun, DirectBacking};
    use ash::vk::Handle;
    use std::cell::Cell;

    const GUEST: u64 = 0x40_0000;
    const LEN: u64 = 0x100;

    fn bytes(base: u64, len: u64) -> GuestRange { GuestRange { base, len } }

    fn mark() -> super::super::issue::seam::RangeMark {
        super::super::issue::seam::RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 }
    }

    fn run(base: u64, len: u64) -> Backing {
        Backing {
            allocation: 2,
            storage: Storage::Direct(BackingRun {
                guest: base, backing: DirectBacking { physical: base + 0x1000, len, lifetime: 1, exposure: 0 }, writer_protected: true,
            }),
            mark: mark(), watch: 3,
        }
    }

    /// An arena that names `spans` as the non-resident bytes of a partially resident texture's aperture.
    struct Aperture(Vec<(u64, u64)>);

    impl Arena for Aperture {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("resource_visibility_unavailable") }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err("desc_block_gpu_written") }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn non_resident(&self, r: GuestRange) -> bool {
            self.0.iter().any(|&(lo, hi)| lo < r.base + r.len && r.base < hi)
        }
        fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
            self.0.iter().filter(|&&(lo, hi)| lo < r.base + r.len && r.base < hi)
                .map(|&(lo, hi)| (lo.max(r.base), hi.min(r.base + r.len))).collect()
        }
    }

    /// The image store's alias plan: it answers `resident` with `runs` cut to the reach (with no run for a hole, as `AliasPlan::resident`
    /// does for a block the image's record calls the device's value) or fails with `error`, and calls `device` the device's value.
    struct Plan { runs: Vec<Backing>, device: Vec<(u64, u64)>, error: Option<&'static str> }

    impl AliasInvalidation for Plan {
        fn resident(&self, _: &dyn Arena, reach: Region, visit: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>) -> Result<(), &'static str> {
            if let Some(why) = self.error {
                return Err(why);
            }
            for run in &self.runs {
                let held = run.guest_range();
                let lo = held.base.max(reach.bytes.base);
                let hi = (held.base + held.len).min(reach.bytes.base + reach.bytes.len);
                if lo < hi {
                    visit(Region { bytes: bytes(lo, hi - lo), ..reach }, run.clip(bytes(lo, hi - lo))?)?;
                }
            }
            Ok(())
        }
        fn device_value(&self, _: &dyn Arena, reach: Region) -> Result<bool, &'static str> {
            let end = reach.bytes.base + reach.bytes.len;
            Ok(self.device.iter().any(|&(lo, hi)| lo <= reach.bytes.base && end <= hi))
        }
        fn cuts(&self, _: Region, _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { Ok(()) }
        fn remap(&self, _: GuestRange, _: &[Backing], _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { Ok(()) }
    }

    struct Images(Plan);

    impl ImageStore for Images {
        fn texture(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &[u32; 8], _: bool) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn color_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs, _: u32) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn depth_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn sampler(&mut self, _: &[u32; 4]) -> Result<vk::Sampler, &'static str> { Err("resource_visibility_unavailable") }
        fn written(&self, _: u64) -> Option<super::super::issue::seam::Surface> { None }
        fn with_aliases(&self, visit: &mut dyn FnMut(&dyn AliasInvalidation) -> Result<(), &'static str>) -> Result<(), &'static str> {
            visit(&self.0)
        }
    }

    /// The alias walk of a made-up map: every run is its own and has no alias.
    fn no_aliases(_: &dyn Arena, runs: &[Backing]) -> Option<Vec<Backing>> {
        let _ = runs;
        Some(Vec::new())
    }

    fn ask(arena: &dyn Arena, images: &Images, reach: GuestRange, exact: bool) -> Result<Destination, &'static str> {
        let resolver = ComputeDestinations { arena, images, verify_input: None, completed: None };
        resolver.reach_with(reach, exact, &no_aliases)
    }

    /// Item 2: every name `resident_runs` can fail with has an answer, and the retakes and the bound are the only ones that are not
    /// `Keep`; a name the table does not know is kept, never retaken.
    #[test]
    fn n20rq_every_resident_error_has_its_answer() {
        let answers: Vec<_> = RESIDENT_ERRORS.iter().map(|&why| (why, resident_answer(why))).collect();
        for (why, answer) in &answers {
            match *why {
                "cpu_write_mapping_changed" | "resource_maps_pending" | "resource_map_changed" => assert_eq!(*answer, ResidentAnswer::Retake, "{why}"),
                "resource_missing_backing" => assert_eq!(*answer, ResidentAnswer::Bound, "{why}"),
                _ => assert!(matches!(answer, ResidentAnswer::Keep(reason) if !reason.is_empty()), "{why}"),
            }
        }
        assert_eq!(answers.len(), 12);
        assert!(matches!(resident_answer("arena_gap"), ResidentAnswer::Keep(_)));
        assert!(matches!(resident_answer("a_name_nobody_listed"), ResidentAnswer::Keep(_)));
        assert!(matches!(resident_answer(""), ResidentAnswer::Keep(_)));
        // The retake names are the ones the loops take (`map_work_owed`), plus the two-maps name, which `buffer_or_allocation` turns into the first.
        for why in ["cpu_write_mapping_changed", "resource_maps_pending"] { assert!(map_work_owed(why)); }
        assert!(!map_work_owed("resource_map_changed"));
    }

    #[test]
    fn n20rq_bound_parts_are_the_bytes_outside_the_spans_in_address_order() {
        let reach = bytes(GUEST, LEN);
        assert_eq!(bound_parts(reach, &[]), [reach]);
        assert_eq!(bound_parts(reach, &[(GUEST + 0x80, GUEST + LEN)]), [bytes(GUEST, 0x80)]);
        assert_eq!(bound_parts(reach, &[(GUEST, GUEST + 0x40)]), [bytes(GUEST + 0x40, 0xc0)]);
        assert_eq!(bound_parts(reach, &[(GUEST + 0x40, GUEST + 0xc0)]), [bytes(GUEST, 0x40), bytes(GUEST + 0xc0, 0x40)]);
        assert_eq!(bound_parts(reach, &[(GUEST, GUEST + LEN)]), []);
        // Spans that run past the reach are cut to it, and spans wholly outside it change nothing.
        assert_eq!(bound_parts(reach, &[(GUEST - 0x80, GUEST + 0x20), (GUEST + 0x80, GUEST + 0x400)]), [bytes(GUEST + 0x20, 0x60)]);
        assert_eq!(bound_parts(reach, &[(GUEST + 0x1000, GUEST + 0x2000)]), [reach]);
        // Spans that touch or overlap each other leave no part between them.
        assert_eq!(bound_parts(reach, &[(GUEST + 0x40, GUEST + 0x80), (GUEST + 0x80, GUEST + 0xc0)]), [bytes(GUEST, 0x40), bytes(GUEST + 0xc0, 0x40)]);
        // A wrapped or empty extent has no part.
        assert_eq!(bound_parts(bytes(u64::MAX - 1, 8), &[]), []);
        assert_eq!(bound_parts(bytes(GUEST, 0), &[]), []);
    }

    /// Item 2: the gap an image record calls the device's value. One bound part is the destination (the part, with its own runs); the whole
    /// reach is a store the device drops; several parts and spans the record does not call the device's value stay unbounded.
    #[test]
    fn n20rq_a_hole_of_a_partially_resident_texture_bounds_the_store_to_its_resident_part() {
        let reach = bytes(GUEST, LEN);
        let tail = (GUEST + 0x80, GUEST + LEN);
        let images = Images(Plan { runs: vec![run(GUEST, 0x80)], device: vec![tail], error: None });
        let got = ask(&Aperture(vec![tail]), &images, reach, false).unwrap();
        let Destination::Allocation { bounds, runs, aliases } = got else { panic!("{got:?}") };
        assert_eq!((bounds, runs.len(), aliases.len()), (bytes(GUEST, 0x80), 1, 0));
        assert_eq!(runs[0].guest_range(), bytes(GUEST, 0x80));
        // The whole reach is the device's value: the device drops the store.
        let all = (GUEST, GUEST + LEN);
        let images = Images(Plan { runs: Vec::new(), device: vec![all], error: None });
        assert_eq!(ask(&Aperture(vec![all]), &images, reach, false).map(|_| ()), Err(DEVICE_VALUE_STORE));
        // Two resident parts around a hole: one destination cannot hold a gap yet, so it stays unbounded.
        let middle = (GUEST + 0x40, GUEST + 0xc0);
        let images = Images(Plan { runs: vec![run(GUEST, 0x40), run(GUEST + 0xc0, 0x40)], device: vec![middle], error: None });
        assert!(matches!(ask(&Aperture(vec![middle]), &images, reach, false), Ok(Destination::Unbounded)));
        // Must change nothing: a hole the image record does not call the device's value is memory never mapped (a PS5 page fault).
        let images = Images(Plan { runs: vec![run(GUEST, 0x80)], device: Vec::new(), error: None });
        assert!(matches!(ask(&Aperture(vec![tail]), &images, reach, false), Ok(Destination::Unbounded)));
        // ... and so is a hole of no aperture at all.
        let images = Images(Plan { runs: vec![run(GUEST, 0x80)], device: vec![tail], error: None });
        assert!(matches!(ask(&Aperture(Vec::new()), &images, reach, false), Ok(Destination::Unbounded)));
        // A snapshot with no hole is the whole reach, as before (the exact form too).
        let images = Images(Plan { runs: vec![run(GUEST, LEN)], device: Vec::new(), error: None });
        assert!(matches!(ask(&Aperture(Vec::new()), &images, reach, false), Ok(Destination::Allocation { bounds, .. }) if bounds == reach));
    }

    /// Item 2: each failed-snapshot name, by its answer. Retakes are handed up, the kept names are unbounded, and none is dropped or retaken
    /// by mistake.
    #[test]
    fn n20rq_each_failed_snapshot_is_answered_by_its_name() {
        let reach = bytes(GUEST, LEN);
        for &why in RESIDENT_ERRORS {
            let images = Images(Plan { runs: Vec::new(), device: Vec::new(), error: Some(why) });
            let got = ask(&Aperture(Vec::new()), &images, reach, false);
            match resident_answer(why) {
                ResidentAnswer::Retake => {
                    let name = if why == "resource_map_changed" { "cpu_write_mapping_changed" } else { why };
                    assert_eq!(got.map(|_| ()), Err(name), "{why}");
                }
                _ => assert!(matches!(got, Ok(Destination::Unbounded)), "{why}: {got:?}"),
            }
        }
    }

    /// Item 1: the game's map generation moved while the snapshot was taken (the clock rose): the answer is the retake, whatever name the
    /// snapshot failed with. Must change nothing: with the clock still, the same names are answered as above.
    #[test]
    fn n20rq_a_moving_map_makes_any_failed_snapshot_a_retake() {
        use super::clock_override;
        let reach = bytes(GUEST, LEN);
        let ticks = std::rc::Rc::new(Cell::new(0u64));
        for &why in RESIDENT_ERRORS {
            let images = Images(Plan { runs: Vec::new(), device: Vec::new(), error: Some(why) });
            let clock = std::rc::Rc::clone(&ticks);
            let moving = clock_override::with(move || { clock.set(clock.get() + 1); clock.get() }, || ask(&Aperture(Vec::new()), &images, reach, false));
            let name = if matches!(why, "cpu_write_mapping_changed" | "resource_maps_pending") { why } else { "cpu_write_mapping_changed" };
            assert_eq!(moving.map(|_| ()), Err(name), "{why}");
        }
        // A snapshot that passes while the map moves is still the destination when its alias walk passes ...
        let images = Images(Plan { runs: vec![run(GUEST, LEN)], device: Vec::new(), error: None });
        let clock = std::rc::Rc::clone(&ticks);
        let passed = clock_override::with(move || { clock.set(clock.get() + 1); clock.get() }, || ask(&Aperture(Vec::new()), &images, reach, false));
        assert!(matches!(passed, Ok(Destination::Allocation { .. })), "{passed:?}");
        // ... and a retake when the alias walk fails (the map is not the one the runs were captured under) while the clock rose.
        let resolver = ComputeDestinations { arena: &Aperture(Vec::new()), images: &images, verify_input: None, completed: None };
        let clock = std::rc::Rc::clone(&ticks);
        let failed = clock_override::with(move || { clock.set(clock.get() + 1); clock.get() }, || resolver.reach_with(reach, false, &|_, _| None));
        assert_eq!(failed.map(|_| ()), Err("cpu_write_mapping_changed"));
    }

    fn ask_set(arena: &dyn Arena, images: &Images, reach: GuestRange, exact: bool) -> Result<Vec<Destination>, &'static str> {
        let resolver = ComputeDestinations { arena, images, verify_input: None, completed: None };
        resolver.reach_set_with(reach, exact, &no_aliases)
    }

    /// n20xq item 2: a store bounded to several parts keeps each part as its own destination, with its own runs, in address order (the
    /// single-destination answer is still `Unbounded`, as `classify` has always given it). Must change nothing: one part, a whole reach
    /// that is the device's value, a hole the record does not call the device's value, a snapshot with no hole and a store of more parts
    /// than the engine keeps give what they gave.
    #[test]
    fn n20xq_a_store_bounded_to_several_parts_keeps_each_part_with_its_own_runs() {
        let reach = bytes(GUEST, LEN);
        let middle = (GUEST + 0x40, GUEST + 0xc0);
        let images = Images(Plan { runs: vec![run(GUEST, 0x40), run(GUEST + 0xc0, 0x40)], device: vec![middle], error: None });
        let set = ask_set(&Aperture(vec![middle]), &images, reach, false).unwrap();
        let parts: Vec<_> = set.iter().map(|d| match d {
            Destination::Allocation { bounds, runs, aliases } => (*bounds, runs.iter().map(|r| r.guest_range()).collect::<Vec<_>>(), aliases.len()),
            other => panic!("{other:?}"),
        }).collect();
        assert_eq!(parts, [
            (bytes(GUEST, 0x40), vec![bytes(GUEST, 0x40)], 0),
            (bytes(GUEST + 0xc0, 0x40), vec![bytes(GUEST + 0xc0, 0x40)], 0),
        ]);
        // The one-destination answer is unchanged.
        assert!(matches!(ask(&Aperture(vec![middle]), &images, reach, false), Ok(Destination::Unbounded)));
        // One part is one destination (the answer it always was).
        let tail = (GUEST + 0x80, GUEST + LEN);
        let images = Images(Plan { runs: vec![run(GUEST, 0x80)], device: vec![tail], error: None });
        let set = ask_set(&Aperture(vec![tail]), &images, reach, false).unwrap();
        assert!(matches!(set.as_slice(), [Destination::Allocation { bounds, .. }] if *bounds == bytes(GUEST, 0x80)), "{set:?}");
        // The whole reach is the device's value: the store reaches nothing.
        let all = (GUEST, GUEST + LEN);
        let images = Images(Plan { runs: Vec::new(), device: vec![all], error: None });
        assert_eq!(ask_set(&Aperture(vec![all]), &images, reach, false).map(|_| ()), Err(DEVICE_VALUE_STORE));
        // A hole the record does not call the device's value is memory never mapped: one unbounded destination.
        let images = Images(Plan { runs: vec![run(GUEST, 0x40), run(GUEST + 0xc0, 0x40)], device: Vec::new(), error: None });
        assert!(matches!(ask_set(&Aperture(vec![middle]), &images, reach, false).unwrap().as_slice(), [Destination::Unbounded]));
        // A snapshot with no hole is the whole reach in one destination, as before.
        let images = Images(Plan { runs: vec![run(GUEST, LEN)], device: Vec::new(), error: None });
        assert!(matches!(ask_set(&Aperture(Vec::new()), &images, reach, false).unwrap().as_slice(), [Destination::Allocation { bounds, .. }] if *bounds == reach));
        // A retake is handed up by its name.
        let images = Images(Plan { runs: Vec::new(), device: Vec::new(), error: Some("cpu_write_mapping_changed") });
        assert_eq!(ask_set(&Aperture(Vec::new()), &images, reach, false).map(|_| ()), Err("cpu_write_mapping_changed"));
    }

    /// An image store that carries (`color_load_carry`: the one carry fact of a store that runs live with its proofs counted), over the same plan.
    struct CarryImages(Plan);

    impl ImageStore for CarryImages {
        fn texture(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &[u32; 8], _: bool) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn color_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs, _: u32) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn depth_target(&mut self, _: &mut super::super::issue::seam::Io<'_>, _: &super::super::regs::Regs) -> Result<super::super::issue::seam::Surface, &'static str> { Err("resource_visibility_unavailable") }
        fn sampler(&mut self, _: &[u32; 4]) -> Result<vk::Sampler, &'static str> { Err("resource_visibility_unavailable") }
        fn written(&self, _: u64) -> Option<super::super::issue::seam::Surface> { None }
        fn with_aliases(&self, visit: &mut dyn FnMut(&dyn AliasInvalidation) -> Result<(), &'static str>) -> Result<(), &'static str> {
            visit(&self.0)
        }
        fn color_load_carry(&self) -> bool { true }
    }

    fn ask_set_on(arena: &dyn Arena, images: &dyn ImageStore, reach: GuestRange) -> Result<Vec<Destination>, &'static str> {
        let resolver = ComputeDestinations { arena, images, verify_input: None, completed: None };
        resolver.reach_set_with(reach, false, &no_aliases)
    }

    fn bounds_of(set: &[Destination]) -> Vec<GuestRange> {
        set.iter().map(|d| match d { Destination::Allocation { bounds, .. } => *bounds, other => panic!("{other:?}") }).collect()
    }

    /// N22-KC2 (was `Unbounded`): a store whose reach has bytes no mapping holds, and no image record calls the device's value, reaches the runs that exist
    /// under carry: one destination for each part, in address order, in an aperture or outside every aperture, in the middle, at the start and at the end of
    /// the reach. A store with no run at all reaches nothing. Must change nothing: a store that does not carry keeps `Unbounded` for every one of them, and a
    /// retake, a snapshot that fails again, a range with no hole and a store of more parts than the engine keeps answer as before.
    #[test]
    fn n22kc2_a_store_over_a_hole_reaches_the_runs_that_exist_under_carry_and_is_unbounded_without_it() {
        let reach = bytes(GUEST, LEN);
        let middle = (GUEST + 0x40, GUEST + 0xc0);
        let two = vec![run(GUEST, 0x40), run(GUEST + 0xc0, 0x40)];
        let cases: [(&str, Vec<Backing>, Vec<GuestRange>); 4] = [
            ("a hole in the middle", two.clone(), vec![bytes(GUEST, 0x40), bytes(GUEST + 0xc0, 0x40)]),
            ("a hole at the end", vec![run(GUEST, 0x80)], vec![bytes(GUEST, 0x80)]),
            ("a hole at the start", vec![run(GUEST + 0x80, 0x80)], vec![bytes(GUEST + 0x80, 0x80)]),
            ("two holes", vec![run(GUEST + 0x20, 0x20), run(GUEST + 0x80, 0x20)], vec![bytes(GUEST + 0x20, 0x20), bytes(GUEST + 0x80, 0x20)]),
        ];
        for (name, runs, want) in cases {
            // Outside every aperture (the arena names nothing non-resident) and inside one the records do not call the device's value.
            for aperture in [Vec::new(), vec![(GUEST, GUEST + LEN)]] {
                let carry = CarryImages(Plan { runs: runs.clone(), device: Vec::new(), error: None });
                let set = ask_set_on(&Aperture(aperture.clone()), &carry, reach).unwrap_or_else(|why| panic!("{name}: {why}"));
                assert_eq!(bounds_of(&set), want, "{name} (aperture {aperture:x?})");
                // The same plan on a store that does not carry: one unbounded destination.
                let strict = Images(Plan { runs: runs.clone(), device: Vec::new(), error: None });
                assert!(matches!(ask_set_on(&Aperture(aperture.clone()), &strict, reach).unwrap().as_slice(), [Destination::Unbounded]), "{name}: strict");
            }
        }
        // No run at all: the store reaches nothing (carry); unbounded without it.
        let none = CarryImages(Plan { runs: Vec::new(), device: Vec::new(), error: None });
        assert_eq!(ask_set_on(&Aperture(Vec::new()), &none, reach).map(|_| ()), Err(DEVICE_VALUE_STORE));
        let none = Images(Plan { runs: Vec::new(), device: Vec::new(), error: None });
        assert!(matches!(ask_set_on(&Aperture(Vec::new()), &none, reach).unwrap().as_slice(), [Destination::Unbounded]));
        // A hole that is the device's value and a hole that is not, in one reach: each part has its own runs and no hole is in any part.
        let mixed = CarryImages(Plan { runs: vec![run(GUEST, 0x40), run(GUEST + 0x80, 0x40)], device: vec![(GUEST + 0x40, GUEST + 0x80)], error: None });
        let set = ask_set_on(&Aperture(vec![(GUEST + 0x40, GUEST + 0x80)]), &mixed, reach).unwrap();
        assert_eq!(bounds_of(&set), [bytes(GUEST, 0x40), bytes(GUEST + 0x80, 0x40)]);
        // Must change nothing: the device's value alone is the bound answer a store that does not carry gets, and carry gets the same.
        let device = Plan { runs: vec![run(GUEST, 0x40), run(GUEST + 0xc0, 0x40)], device: vec![middle], error: None };
        let (carrying, strict) = (CarryImages(Plan { runs: device.runs.clone(), device: device.device.clone(), error: None }), Images(device));
        assert_eq!(bounds_of(&ask_set_on(&Aperture(vec![middle]), &carrying, reach).unwrap()), bounds_of(&ask_set_on(&Aperture(vec![middle]), &strict, reach).unwrap()));
        // A retake is handed up under carry, and a range with no hole is the whole reach in one destination.
        let moved = CarryImages(Plan { runs: Vec::new(), device: Vec::new(), error: Some("cpu_write_mapping_changed") });
        assert_eq!(ask_set_on(&Aperture(Vec::new()), &moved, reach).map(|_| ()), Err("cpu_write_mapping_changed"));
        let whole = CarryImages(Plan { runs: vec![run(GUEST, LEN)], device: Vec::new(), error: None });
        assert_eq!(bounds_of(&ask_set_on(&Aperture(Vec::new()), &whole, reach).unwrap()), [reach]);
        // The name `arena_gap` itself: a carrying store takes the snapshot again; one that fails again is unbounded, never refused. A store that does
        // not carry is unbounded at once.
        let again = CarryImages(Plan { runs: vec![run(GUEST, 0x40)], device: Vec::new(), error: Some("arena_gap") });
        assert!(matches!(ask_set_on(&Aperture(Vec::new()), &again, reach).unwrap().as_slice(), [Destination::Unbounded]));
        let strict = Images(Plan { runs: vec![run(GUEST, 0x40)], device: Vec::new(), error: Some("arena_gap") });
        assert!(matches!(ask_set_on(&Aperture(Vec::new()), &strict, reach).unwrap().as_slice(), [Destination::Unbounded]));
        // More parts than the engine keeps: unbounded, whatever the holes are.
        let many: Vec<_> = (0..=MAX_REACH_PARTS as u64).map(|i| run(GUEST + 0x40 * i, 0x20)).collect();
        let wide = bytes(GUEST, 0x40 * (MAX_REACH_PARTS as u64 + 1));
        let crowded = CarryImages(Plan { runs: many, device: Vec::new(), error: None });
        assert!(matches!(ask_set_on(&Aperture(Vec::new()), &crowded, wide).unwrap().as_slice(), [Destination::Unbounded]));
    }

    /// `hole_spans`: the part of a range no piece covers, for every shape of a piece against the range.
    #[test]
    fn n22kc2_the_holes_of_a_snapshot_are_what_no_piece_covers() {
        let h = |pieces: &[(u64, u64)]| hole_spans(100, 200, pieces);
        assert_eq!(h(&[]), [(100, 200)], "no piece: the whole range");
        assert_eq!(h(&[(100, 200)]), [], "one piece covers it");
        assert_eq!(h(&[(100, 150), (150, 200)]), [], "touching pieces");
        assert_eq!(h(&[(100, 120), (140, 160)]), [(120, 140), (160, 200)], "between and after");
        assert_eq!(h(&[(120, 200)]), [(100, 120)], "before");
        assert_eq!(h(&[(50, 120), (180, 300)]), [(120, 180)], "pieces reaching outside the range are cut to it");
        assert_eq!(h(&[(0, 50), (250, 300)]), [(100, 200)], "pieces outside the range cover none of it");
        assert_eq!(h(&[(100, 160), (120, 140)]), [(160, 200)], "a piece inside another");
        assert_eq!(hole_spans(100, 100, &[]), [], "an empty range has no hole");
    }

    /// n20xq item 3: the memory of the images a table names. Spans join where they touch, a span that is the device's value adds no
    /// destination, one that cannot be bounded leaves the store unbounded, and the engine keeps at most `MAX_REACH_PARTS` of them.
    #[test]
    fn n20xq_a_set_of_spans_is_one_destination_for_each_and_the_set_is_unbounded_only_when_a_span_is() {
        // Merging: sorted, empty dropped, touching and overlapping joined, a gap kept.
        let (a, b, c) = (bytes(GUEST, 0x40), bytes(GUEST + 0x40, 0x40), bytes(GUEST + 0x100, 0x40));
        assert_eq!(merged_spans(&[c, a, bytes(GUEST + 0x500, 0), b]), [bytes(GUEST, 0x80), c]);
        assert_eq!(merged_spans(&[bytes(GUEST, 0x80), bytes(GUEST + 0x20, 0x20)]), [bytes(GUEST, 0x80)], "one inside another");
        assert_eq!(merged_spans(&[bytes(GUEST, 0x80), bytes(GUEST + 0x20, 0x100)]), [bytes(GUEST, 0x120)], "overlapping");
        assert_eq!(merged_spans(&[]), Vec::<GuestRange>::new());
        // Two resident images with the device's value between them: one destination for each.
        let images = Images(Plan { runs: vec![run(GUEST, 0x40), run(GUEST + 0x100, 0x40)], device: Vec::new(), error: None });
        let resolver = ComputeDestinations { arena: &Aperture(Vec::new()), images: &images, verify_input: None, completed: None };
        let set = resolver.reach_spans_with(&[bytes(GUEST, 0x40), bytes(GUEST + 0x100, 0x40)], &no_aliases).unwrap();
        let bounds: Vec<_> = set.iter().map(|d| match d { Destination::Allocation { bounds, .. } => *bounds, other => panic!("{other:?}") }).collect();
        assert_eq!(bounds, [bytes(GUEST, 0x40), bytes(GUEST + 0x100, 0x40)]);
        // A span no run covers and no record calls the device's value: the whole set is one unbounded destination.
        let set = resolver.reach_spans_with(&[bytes(GUEST, 0x40), bytes(GUEST + 0x800, 0x40)], &no_aliases).unwrap();
        assert!(matches!(set.as_slice(), [Destination::Unbounded]), "{set:?}");
        // A span that is the device's value adds nothing; a set of such spans reaches nothing.
        let hole = (GUEST + 0x100, GUEST + 0x140);
        let images = Images(Plan { runs: vec![run(GUEST, 0x40)], device: vec![hole], error: None });
        let resolver = ComputeDestinations { arena: &Aperture(vec![hole]), images: &images, verify_input: None, completed: None };
        let set = resolver.reach_spans_with(&[bytes(GUEST, 0x40), bytes(GUEST + 0x100, 0x40)], &no_aliases).unwrap();
        assert_eq!(set.len(), 1, "{set:?}");
        assert!(resolver.reach_spans_with(&[bytes(GUEST + 0x100, 0x40)], &no_aliases).unwrap().is_empty());
        assert!(resolver.reach_spans_with(&[], &no_aliases).unwrap().is_empty());
        // More spans than the engine keeps are one unbounded destination, whatever they are.
        let many: Vec<_> = (0..=MAX_REACH_PARTS as u64).map(|i| bytes(GUEST + 0x1000 * i, 0x40)).collect();
        assert!(matches!(resolver.reach_spans_with(&many, &no_aliases).unwrap().as_slice(), [Destination::Unbounded]));
        // A retake is handed up as it is.
        let images = Images(Plan { runs: Vec::new(), device: Vec::new(), error: Some("resource_maps_pending") });
        let resolver = ComputeDestinations { arena: &Aperture(Vec::new()), images: &images, verify_input: None, completed: None };
        assert_eq!(resolver.reach_spans_with(&[bytes(GUEST, 0x40)], &no_aliases).map(|_| ()), Err("resource_maps_pending"));
    }
}

/// G487 (unit U1): the carrying pin, its P list and the helpers it is made of. The history itself is not built here: the driver and the
/// per-region answers are plain functions, so each rule is tested on its own with made-up answers.
#[cfg(test)]
mod n20u1_tests {
    use super::*;
    use super::super::issue::seam::Span;

    fn bytes(base: u64, len: u64) -> GuestRange { GuestRange { base, len } }

    fn host(base: u64) -> Region { Region { resource: Resource::Host, bytes: bytes(base, 0x100), rect: None, z: None, samples: None } }

    fn pin(zero: bool, ids: &[u64]) -> ImagePin { ImagePin { zero, versions: ids.iter().map(|&i| VersionId(i)).collect() } }

    fn three() -> Vec<(Region, bool, Option<&'static [VersionId]>)> {
        vec![(host(0x1000), false, None), (host(0x2000), false, None), (host(0x3000), false, None)]
    }

    #[test]
    fn carries_holds_the_p_names_of_the_history_and_none_of_the_b_names() {
        for why in [
            "unrun_writer_read", "indirect_args_unrun_writer", "index_unrun_writer", "read_before_write", "image_contents_unproven",
            "color_attachment_load_unproven", "texture_view_unfilled", "image_guest_read_before_registered", "desc_not_proven",
            "resource_maps_pending", "cpu_write_mapping_changed", "resource_map_changed", "resource_image_identity_changed",
            "resource_alias_unproven", "resource_missing_backing", "resource_writer_after_reader", "resource_resolve_pending",
            "resource_contents_pending", "resource_bytes_unavailable", "resource_incomplete_contents", "resource_missing_contents",
            "resource_image_contents_unproven", "resource_history_version_changed", "resource_history_version_missing",
            "dispatch_image_input_missing", "dispatch_image_input_pending", "dispatch_resource_input_pending",
            "draw_attachment_input_pending",
            "cpu_write_clip_changed", "cpu_write_history_expired", "gpu_read_of_pending_cp_effect", "dispatch_append_read_unproven",
            "resource_stale_descriptor", "resource_descriptor_unproven", "resource_destination_unbounded",
            "cp_copy_source_dependency_pending", "cp_copy_of_unrun_source", "resource_cut_dependency_pending",
            "resource_version_changed", "publication_incomplete", "compute_comparison_input_changed", "write_recording_changed",
            "texture_dcc", "target_dcc", "target_htile", "target_stencil", "texture_dcc_meta_device_written",
            "texture_dcc_meta_writer_unknown", "texture_dcc_clear_unproven", "texture_dcc_fill_partial",
            "dcc_carried_fill_stale", "dcc_carried_fill_cpu_writable", "dcc_carried_fill_backing_unknown",
            "resource_clear_fill_changed", "resource_metadata_coverage_unproven", "target_dcc_comp_to_single",
            "parked_tail_unproven", "parked_tail_event", "parked_tail_import_alias", "parked_tail_cpu_writable",
            "parked_tail_backing_unknown", "depth_restore_source_owed", "remap_source_owed", "pre_draw_copy_owed",
            "draw_no_call_unproven", "draw_lookup_outputs_unproven", "present_display_unproven", "present_not_written",
            // G487 unit NA: the history lookups that fail before an image id exists.
            "resource_image_unknown", "resource_view_changed", "resource_image_layout_unknown",
        ] {
            assert!(carries(why), "{why} is a missing proof: carried");
        }
        for why in [
            // B: nothing to build, or a device limit.
            "dispatch_image_cell_layout", "arena_gap", "cp_not_recorded", "store_miss", "pgm_unregistered", "texture_format_unmapped",
            "target_format_unmapped", "buffer_unbounded:x", "buffer_empty", "binding_unfilled", "image_create_failed",
            "texture_dcc_block_encoded", "texture_dcc_keys_mixed", "texture_dcc_keys_compose_unoffered", "texture_dcc_register_clear_unread",
            "image_format_usage_not_offered", "present_flip_blank", "live_draw_lane_unavailable", "stand_in:x",
            // Wrappers, waits and the CPU-read names are not this list's.
            "image_unresolved", "buffer_unresolved", "wait_word_unproven", "wait_writer_refused", "cpu_read_of_unrun_output",
            "readback_wait_timeout", "",
        ] {
            assert!(!carries(why), "{why} keeps today's answer");
        }
    }

    /// N22-KA (K5): `carries()` names the refusal the colour pass really raises (`draw::refusal::COLOR_LOAD_UNPROVEN`). The older spelling
    /// `color_load_unproven` is raised by no code, so it is not a name of the list. With carry on, a pin that fails by the real name is noted and goes on;
    /// with carry off it is the error (must change nothing for a strict replay).
    #[test]
    fn n22ka_carries_names_the_real_colour_load_refusal() {
        let real = crate::gpu::native_frame::draw::refusal::COLOR_LOAD_UNPROVEN;
        assert_eq!(real, "color_attachment_load_unproven");
        assert!(carries(real), "the name the colour pass raises is carried");
        assert!(!carries("color_load_unproven"), "a name nothing raises is not in the list");
        let region = host(0x1000);
        let mut noted = Vec::new();
        let on = carried_pin(Err(real), region, true, &mut |r: Region, why: &'static str| noted.push((r.bytes.base, why)));
        assert!(matches!(on, Ok(None)));
        assert_eq!(noted, vec![(0x1000, real)]);
        let off = carried_pin(Err(real), region, false, &mut |_: Region, _: &'static str| panic!("carry off reports nothing"));
        assert_eq!(off.err(), Some(real));
    }

    #[test]
    fn a_span_is_malformed_only_by_a_callers_fault() {
        let ok = Span { base: 0x1000, lo: 0, hi: 3, first: 2, count: 1 };
        assert!(!span_malformed(0x1000, &ok));
        assert!(!span_malformed(0x1000, &Span { lo: 2, hi: 2, ..ok }), "one level");
        assert!(span_malformed(0x2000, &ok), "another base than its surface");
        assert!(span_malformed(0x1000, &Span { lo: 3, hi: 2, ..ok }), "levels run backwards");
        assert!(span_malformed(0x1000, &Span { count: 0, ..ok }), "no layer");
    }

    #[test]
    fn carrying_a_cell_the_layout_cannot_name_goes_on_unpinned_only_in_carry_mode() {
        let cell = host(0x1000);
        assert_eq!(carried_cell(Ok(cell), true), Ok(Some(cell)));
        assert_eq!(carried_cell(Ok(cell), false), Ok(Some(cell)));
        assert_eq!(carried_cell(Err("dispatch_image_cell_layout"), true), Ok(None));
        assert_eq!(carried_cell(Err("dispatch_image_cell_layout"), false), Err("dispatch_image_cell_layout"));
        assert_eq!(carried_cell(Err("resource_invalid_range"), true), Err("resource_invalid_range"), "any other answer is the error");
    }

    #[test]
    fn pin_selected_images_carrying_a_region_blocked_by_a_skipped_writer_is_noted_and_the_next_region_pins() {
        let (mut seen, mut noted) = (Vec::new(), Vec::new());
        let out = pin_each(three(), true, |region, _, _| {
            seen.push(region.bytes.base);
            if region.bytes.base == 0x1000 { Err("unrun_writer_read") } else { Ok(pin(true, &[region.bytes.base])) }
        }, true, &mut |region: Region, why: &'static str| noted.push((region.bytes.base, why))).unwrap();
        assert_eq!(seen, vec![0x1000, 0x2000, 0x3000], "the blocked region does not stop the walk");
        assert_eq!(noted, vec![(0x1000, "unrun_writer_read")], "the blocked region is reported with its name");
        assert_eq!(out.versions, vec![VersionId(0x2000), VersionId(0x3000)], "the others pin; the carried one retains no version");
        assert!(!out.zero, "a carried region is not proven zero");
    }

    #[test]
    fn pin_selected_images_carrying_a_missing_backing_at_a_pin_is_carried() {
        let mut noted = Vec::new();
        let out = pin_each(three(), true, |region, _, _| {
            if region.bytes.base == 0x2000 { Err("resource_missing_backing") } else { Ok(pin(true, &[region.bytes.base])) }
        }, true, &mut |region: Region, why: &'static str| noted.push((region.bytes.base, why))).unwrap();
        assert_eq!(noted, vec![(0x2000, "resource_missing_backing")]);
        assert_eq!(out.versions, vec![VersionId(0x1000), VersionId(0x3000)]);
    }

    #[test]
    fn pin_selected_images_carrying_any_other_name_returns_err_and_stops() {
        for why in ["dispatch_image_cell_layout", "texture_format_unmapped", "arena_gap", "resource_invalid_range"] {
            let (mut seen, mut noted) = (Vec::new(), Vec::new());
            let out = pin_each(three(), true, |region, _, _| {
                seen.push(region.bytes.base);
                if region.bytes.base == 0x2000 { Err(why) } else { Ok(pin(true, &[region.bytes.base])) }
            }, true, &mut |region: Region, why: &'static str| noted.push((region.bytes.base, why)));
            assert_eq!(out.err(), Some(why));
            assert_eq!(seen, vec![0x1000, 0x2000], "{why}: the walk stops at the error, as the applying pin does");
            assert!(noted.is_empty(), "{why}: nothing is reported");
        }
    }

    #[test]
    fn pin_selected_images_carrying_off_refuses_a_carried_name_as_the_applying_pin_does() {
        let mut noted = Vec::new();
        let out = pin_each(three(), true, |region, _, _| {
            if region.bytes.base == 0x1000 { Err("unrun_writer_read") } else { Ok(pin(true, &[region.bytes.base])) }
        }, false, &mut |region: Region, why: &'static str| noted.push((region.bytes.base, why)));
        assert_eq!(out.err(), Some("unrun_writer_read"));
        assert!(noted.is_empty());
    }

    /// Must change nothing: with no error the carrying walk answers what the applying walk answers.
    #[test]
    fn pin_selected_images_carrying_with_no_error_equals_the_applying_answer() {
        let one = |region: Region, _: bool, _: Option<&[VersionId]>| Ok(pin(region.bytes.base != 0x2000, &[region.bytes.base, 0x1000]));
        let (a, b) = (
            pin_each(three(), true, one, false, &mut |_: Region, _: &'static str| panic!("no error: nothing is reported")).unwrap(),
            pin_each(three(), true, one, true, &mut |_: Region, _: &'static str| panic!("no error: nothing is reported")).unwrap(),
        );
        assert_eq!((a.zero, a.versions.clone()), (b.zero, b.versions.clone()));
        assert!(!a.zero, "one region was not zero");
        assert_eq!(a.versions, vec![VersionId(0x1000), VersionId(0x2000), VersionId(0x3000)], "sorted and without repeats");
        let empty = pin_each(Vec::new(), false, one, true, &mut |_: Region, _: &'static str| panic!("no region")).unwrap();
        assert!(!empty.zero && empty.versions.is_empty());
    }

    #[test]
    fn pin_selected_images_carrying_one_carried_region_leaves_only_that_one_out_of_zero() {
        let all_zero = |region: Region, _: bool, _: Option<&[VersionId]>| Ok(pin(true, &[region.bytes.base]));
        assert!(pin_each(three(), true, all_zero, true, &mut |_: Region, _: &'static str| panic!("none carried")).unwrap().zero, "all zero stays zero");
        let mut noted = 0;
        let out = pin_each(three(), true, |region, _, _| {
            if region.bytes.base == 0x3000 { Err("dispatch_image_input_pending") } else { Ok(pin(true, &[region.bytes.base])) }
        }, true, &mut |_: Region, _: &'static str| noted += 1).unwrap();
        assert_eq!((out.zero, noted), (false, 1));
    }
}

/// G487 (unit NA): the history lookups that fail before an image id exists are carried with a region-less note. The history is a made-up
/// one whose answers are set per test, so each name, and the answers that must stay errors, are asked directly.
#[cfg(test)]
mod n20na_tests {
    use super::*;
    use super::super::issue::seam::{Span, Surface};
    use super::super::resource::{
        Batch, Blocker, ImageId, ImageLayout, Invalidation, ResourceHistory, ResourceVersion, VerifiedWrites,
    };
    use crate::gpu::native_frame::detile::{NativeLayout, SurfaceDesc};
    use ash::vk::Handle;

    // The names are held in constants: a literal `Err("..")` of a history name is inventoried per file (`native_boundary_tests`), and
    // this file holds none of them.
    const UNKNOWN: &str = "resource_image_unknown";
    const VIEW_CHANGED: &str = "resource_view_changed";
    const LAYOUT_UNKNOWN: &str = "resource_image_layout_unknown";
    const INACTIVE: &str = "resource_image_inactive";

    const BASE: u64 = 0x10000;

    fn layout() -> ImageLayout {
        let desc = SurfaceDesc { sw_mode: 24, format: 22, width: 64, height: 64, levels: 1, slices: 4, linear_pitch: None };
        let native = Arc::new(NativeLayout::for_game(&desc).unwrap());
        ImageLayout {
            format: vk::Format::D32_SFLOAT,
            aspect: vk::ImageAspectFlags::DEPTH,
            extent: vk::Extent3D { width: 64, height: 64, depth: 1 },
            layers: 4,
            samples: 1,
            stride: native.slice_size,
            plane: GuestRange { base: BASE, len: native.slice_size * 4 },
            layout: native,
            metadata: Arc::from([]),
        }
    }

    fn surface(base: u64) -> Surface {
        Surface {
            base, image: vk::Image::from_raw(7), view: vk::ImageView::from_raw(7), format: vk::Format::D32_SFLOAT,
            extent: vk::Extent3D { width: 64, height: 64, depth: 1 },
            aspect: vk::ImageAspectFlags::DEPTH, image_aspect: vk::ImageAspectFlags::DEPTH,
        }
    }

    fn input(surface: Surface, first: u32, count: u32) -> ImageInput<'static> {
        ImageInput { surface, span: Span { base: surface.base, lo: 0, hi: 0, first, count }, depth_compare: false, expected: None }
    }

    /// A history that answers the two lookups the walk makes, as the test sets them, and nothing else.
    struct Fake {
        identity: Result<ImageId, &'static str>,
        layout: Result<ImageLayout, &'static str>,
    }

    const ID: ImageId = ImageId { logical: 1, incarnation: 1 };

    fn found() -> Fake { Fake { identity: Ok(ID), layout: Ok(layout()) } }

    impl ResourceHistory for Fake {
        fn identity(&self, _: Surface) -> Result<ImageId, &'static str> { self.identity }
        fn layout(&self, _: ImageId, _: vk::ImageAspectFlags) -> Result<&ImageLayout, &'static str> {
            self.layout.as_ref().map_err(|why| *why)
        }
        fn inspect(&self, _: Region, _: &[Backing], _: Access,
            _: &mut dyn FnMut(Region, Evidence<'_>) -> Result<(), &'static str>,
        ) -> Result<(), &'static str> { unreachable!() }
        fn register(&mut self, _: vk::Image, _: Option<ImageId>, _: Arc<ImageLayout>) -> Result<ImageId, &'static str> { unreachable!() }
        fn revalidate(&self, _: VersionId, _: Region, _: Backing, _: Access) -> Result<&ResourceVersion, &'static str> { unreachable!() }
        fn publish(&mut self, _: VerifiedWrites<'_>, _: &[Invalidation], _: &mut Vec<VersionId>) -> Result<(), &'static str> { unreachable!() }
        fn host_write(&mut self, _: Region, _: Backing, _: u64, _: &[Invalidation]) -> Result<VersionId, &'static str> { unreachable!() }
        fn block(&mut self, _: Blocker) -> Result<(), &'static str> { unreachable!() }
        fn narrow(&mut self, _: &UnresolvedDestination, _: Destination) -> Result<(), &'static str> { unreachable!() }
        fn invalidate(&mut self, _: &[Invalidation]) -> Result<(), &'static str> { unreachable!() }
        fn retain(&mut self, _: VersionId, _: Batch) -> Result<(), &'static str> { unreachable!() }
        fn progress(&mut self, _: Batch, _: Phase) -> Result<(), &'static str> { unreachable!() }
    }

    type Selected = (Vec<(Region, bool, Option<&'static [VersionId]>)>, Vec<(Region, &'static str)>);

    fn select(history: &Fake, inputs: &[ImageInput<'static>], carry: bool) -> Result<Selected, &'static str> {
        let (mut regions, mut unfit) = (Vec::new(), Vec::new());
        select_regions(history, inputs, carry, &mut regions, &mut unfit)?;
        Ok((regions, unfit))
    }

    /// Item 1: each of the three names, from each of the two lookups, is a region-less note in carry mode and the same error when off.
    #[test]
    fn a_history_lookup_miss_is_carried_with_a_region_less_note_and_is_the_error_when_carry_is_off() {
        let s = surface(BASE);
        let cases = [
            ("image unknown at the identity", Fake { identity: Err(UNKNOWN), layout: Ok(layout()) }, UNKNOWN),
            ("view changed at the identity", Fake { identity: Err(VIEW_CHANGED), layout: Ok(layout()) }, VIEW_CHANGED),
            ("image unknown at the layout", Fake { identity: Ok(ID), layout: Err(UNKNOWN) }, UNKNOWN),
            ("layout unknown at the layout", Fake { identity: Ok(ID), layout: Err(LAYOUT_UNKNOWN) }, LAYOUT_UNKNOWN),
        ];
        for (what, history, name) in cases {
            let (regions, unfit) = select(&history, &[input(s, 0, 1)], true).unwrap();
            assert!(regions.is_empty(), "{what}: nothing is pinned");
            assert_eq!(unfit, vec![(Region::bare(BASE), name)], "{what}: one note, the surface's base and the name");
            assert_eq!(unfit[0].0.bytes, GuestRange { base: BASE, len: 1 });
            assert!(matches!(unfit[0].0.resource, Resource::Host), "{what}: the note names no image");
            assert_eq!(select(&history, &[input(s, 0, 1)], false).err(), Some(name), "{what}: carry off refuses the name as before");
        }
    }

    /// The note is made once for each input (not for each cell), and it does not stop the next input: both go on in input order.
    #[test]
    fn a_missed_input_is_noted_once_and_the_next_input_still_selects_its_cells() {
        let miss = Fake { identity: Err(UNKNOWN), layout: Ok(layout()) };
        let (regions, unfit) = select(&miss, &[input(surface(BASE), 0, 3), input(surface(BASE + 0x10000), 0, 2)], true).unwrap();
        assert!(regions.is_empty());
        assert_eq!(unfit, vec![(Region::bare(BASE), UNKNOWN), (Region::bare(BASE + 0x10000), UNKNOWN)], "one note for each input, in order");
    }

    /// Must change nothing: an image the history knows selects the same cells with carry on and off, and notes nothing.
    #[test]
    fn a_known_image_selects_the_same_cells_with_carry_on_and_off() {
        let s = surface(BASE);
        let ask = [input(s, 1, 2)];
        let (on, on_unfit) = select(&found(), &ask, true).unwrap();
        let (off, off_unfit) = select(&found(), &ask, false).unwrap();
        assert_eq!(on.len(), 2, "layers 1 and 2");
        assert_eq!(on, off);
        assert!(on_unfit.is_empty() && off_unfit.is_empty());
        let Resource::Image { id, span, .. } = on[0].0.resource else { panic!("an image cell") };
        assert_eq!((id, span.first, span.count), (ID, 1, 1));
    }

    /// Must change nothing: any other answer of the two lookups is the error in carry mode too (an inactive image is a B name), and so is
    /// a span the caller built wrong, which is checked before the history is asked.
    #[test]
    fn any_other_lookup_answer_and_a_malformed_span_stay_errors_in_carry_mode() {
        let s = surface(BASE);
        let other_identity = Fake { identity: Err(INACTIVE), layout: Ok(layout()) };
        let other_layout = Fake { identity: Ok(ID), layout: Err(INACTIVE) };
        for history in [&other_identity, &other_layout] {
            assert_eq!(select(history, &[input(s, 0, 1)], true).err(), Some(INACTIVE));
            assert_eq!(select(history, &[input(s, 0, 1)], false).err(), Some(INACTIVE));
        }
        let wrong_base = ImageInput { span: Span { base: BASE + 1, ..input(s, 0, 1).span }, ..input(s, 0, 1) };
        let miss = Fake { identity: Err(UNKNOWN), layout: Ok(layout()) };
        assert_eq!(select(&miss, &[wrong_base], true).err(), Some("dispatch_image_cell_layout"));
    }

    /// A known image whose layout has no cell for the view keeps its own note (`dispatch_image_cell_layout`, the whole plane), and a
    /// missed input before it keeps its place: the two notes differ in their region.
    #[test]
    fn a_cell_the_layout_cannot_name_and_a_missed_image_are_two_different_notes() {
        let past_layers = input(surface(BASE), 9, 1);
        let (regions, unfit) = select(&found(), &[past_layers], true).unwrap();
        assert!(regions.is_empty());
        assert_eq!(unfit.len(), 1);
        assert_eq!(unfit[0].1, "dispatch_image_cell_layout");
        assert!(matches!(unfit[0].0.resource, Resource::Image { .. }), "this note names the image");
        assert_eq!(unfit[0].0.bytes, layout().plane);
    }

    /// The pin walk takes a lookup name as carried in its other places too (a region whose pin meets a retired image): noted, with carry
    /// off an error.
    #[test]
    fn the_pin_walk_carries_the_three_lookup_names_only_in_carry_mode() {
        for name in [UNKNOWN, VIEW_CHANGED, LAYOUT_UNKNOWN] {
            let region = Region::bare(BASE);
            let mut noted = Vec::new();
            let on = carried_pin(Err(name), region, true, &mut |r: Region, why: &'static str| noted.push((r.bytes.base, why)));
            assert!(matches!(on, Ok(None)));
            assert_eq!(noted, vec![(BASE, name)]);
            let off = carried_pin(Err(name), region, false, &mut |_: Region, _: &'static str| panic!("carry off reports nothing"));
            assert_eq!(off.err(), Some(name));
        }
    }

    /// N21-VB (G487): a region whose writer is blocked fails by the reader's own name (`live/visibility.rs`), and both names are carried:
    /// noted once with the region's base, the pin walk goes on, with carry off they are the error. The writer's own verdict is not a
    /// carried name (must change nothing: a read that keeps the writer's name still refuses, in carry mode too).
    #[test]
    fn a_blocked_read_under_the_readers_own_name_is_carried_and_a_writers_verdict_is_not() {
        for name in ["read_before_write", "unrun_writer_read"] {
            assert!(carries(name), "{name}");
            let region = Region::bare(BASE);
            let mut noted = Vec::new();
            let on = carried_pin(Err(name), region, true, &mut |r: Region, why: &'static str| noted.push((r.bytes.base, why)));
            assert!(matches!(on, Ok(None)), "{name}");
            assert_eq!(noted, vec![(BASE, name)]);
            let off = carried_pin(Err(name), region, false, &mut |_: Region, _: &'static str| panic!("carry off reports nothing"));
            assert_eq!(off.err(), Some(name));
        }
        for verdict in ["image_unresolved", "buffer_unresolved", "unknown_writer", "dispatch_unproven"] {
            assert!(!carries(verdict), "{verdict}: a writer's verdict is the writer's");
            let on = carried_pin(Err(verdict), Region::bare(BASE), true, &mut |_: Region, _: &'static str| panic!("not carried"));
            assert_eq!(on.err(), Some(verdict));
        }
    }

    /// N21-VB: a pin walk over several regions, one of which is blocked by an unrun writer, pins the others and goes on (the blocked one
    /// adds no version and makes `zero` false), in carry mode, and stops at it with carry off.
    #[test]
    fn a_pin_walk_goes_past_a_blocked_region_in_carry_mode_only() {
        let regions = || vec![
            (Region::bare(BASE), false, None), (Region::bare(BASE + 0x1000), false, None), (Region::bare(BASE + 0x2000), false, None),
        ];
        let pin_one = |at: Region, _: bool, _: Option<&[VersionId]>| {
            if at.bytes.base == BASE + 0x1000 { Err("read_before_write") } else { Ok(ImagePin { zero: true, versions: Vec::new() }) }
        };
        let mut noted = Vec::new();
        let walked = pin_each(regions(), true, pin_one, true, &mut |r: Region, why: &'static str| noted.push((r.bytes.base, why)));
        assert!(walked.as_ref().is_ok_and(|pin| !pin.zero), "a carried region makes zero false");
        assert_eq!(noted, vec![(BASE + 0x1000, "read_before_write")]);
        let strict = pin_each(regions(), true, pin_one, false, &mut |_: Region, _: &'static str| panic!("carry off reports nothing"));
        assert_eq!(strict.err(), Some("read_before_write"));
    }
}
