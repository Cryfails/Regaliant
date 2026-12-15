//! Memory seen through several images, per image subresource.
//!
//! Vulkan, "Memory Aliasing": a write through one alias leaves the contents of another alias undefined where the two share
//! bytes. The store holds one `VkImage` per guest surface, so two surfaces whose guest ranges overlap at different bases are
//! the aliases of this rule, and what a write of one did to the other is a question of bytes: which bytes of the writer the
//! write reached, and which (level, layer) subresources of the other lie on those bytes.
//!
//! The bytes of a subresource are the layout's: array slice `y` starts `slice` bytes after slice `y - 1`, and a level lies
//! between its own offset in the slice and the next larger offset of the chain (`NativeLayout::mips`, AMD's address library
//! as `detile.rs` lays it out; the mip tail's levels share the tail block at offset 0). An extent the layout does not
//! give (no layout, no layer stride, a level or layer past the image, a write that names no level, a stencil plane) is
//! unknown, and an unknown extent keeps the whole image unproven, as the rule did before it was per subresource. A subresource
//! is taken to meet a write when the byte spans meet at all (a superset: never less than what the write reached).
//!
//! Cost. A write whose surface has partners and whose (surface, extent) differs from the last one reported: one span per layer
//! written, then per partner one test per (level, layer) of the partner inside the written spans' reach (a binary search each;
//! one test for a target). A repeat of the same write, and any write of a surface with no partner, costs a comparison and a
//! hash lookup. A recorded row an alias write takes from a partner is kept as one `WriteLedger::dropped` entry (one set insert per row dropped, none per draw; taken and put back with the rows of its base) so that a creation still knows where the writer reached. A read pays one set lookup per (level, layer) asked, and only while the image has subresource marks. GPU: none.
//!
//! Homes (R18 step 1). Each distinct write also puts the bytes it reached into the frame's homes table (`ledger/homes.rs`: which
//! image cell, or the arena, holds the newest bytes of each guest span, by the write clock), one map cut and insert per cell, and
//! shadows the parked images of other bases over those bytes (a parked image over written memory cannot come back by `Restore`).
//! A repeat of the frame's last write, with nothing put since, costs the comparison it did before. A buffer, CP, DMA or fill write
//! (`ImageStore::memory_written`) puts the arena as the newest home of its bytes, and a skipped writer (`ImageStore::skipped_wrote`)
//! puts `Home::Unknown`, which an image made over those bytes is unproven by (mem-0127): one map cut and insert per write. A write
//! through a surface whose layout gives no bytes has no span to put; it reached bytes of unknown place, so every other surface is
//! unproven whole (`unplaced_write`, mem-0014): one pass over the surfaces per distinct such write, and nothing otherwise.

use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::{self as wf, Predicate};
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::resource::{
    Access, AliasInvalidation, Backing, ClearValue, Content, Invalidation, Region as ResourceRegion,
    Operation, Producer, Resource, ResourceVersion, Storage, VersionId, checked_end,
};
use rdna::seal::{Evaluation, EvaluationPolicy, Off, RowKey};
use std::cell::RefCell;

type ReadBacking<'a> = dyn Fn(&dyn Arena, ResourceRegion) -> Result<Vec<Backing>, &'static str> + 'a;
type VisitVersion<'a> = dyn FnMut(&ResourceVersion) -> Result<(), &'static str> + 'a;
type ReadVersions<'a> = dyn for<'visit> Fn(Backing, &'visit mut VisitVersion<'visit>) -> Result<(), &'static str> + 'a;
/// The guest bytes of a reach that lie in blocks of a sparse image no memory is bound to (sorted, disjoint): the device's value, no run.
type ReadDevice<'a> = dyn Fn(ResourceRegion) -> Result<Vec<crate::gpu::native_frame::compute::GuestRange>, &'static str> + 'a;
/// Why the device provider named no device value (or too little of it) for a reach: one name for the line of a refused or carried gap
/// (`NativeImages::history_device_case`). Asked on that path only.
type ReadWhy<'a> = dyn Fn(ResourceRegion) -> &'static str + 'a;
type ReadLayout<'a> = dyn Fn(super::version::ImageId, ash::vk::ImageAspectFlags) -> Result<&'a super::version::ImageLayout, &'static str> + 'a;

/// Borrow the map snapshot and the authoritative physical interval index.
/// Both providers must hold a consistent read view for the duration of a plan.
pub(in crate::gpu::native_frame) struct AliasPlan<'a> {
    backing: &'a ReadBacking<'a>,
    versions: &'a ReadVersions<'a>,
    /// The registered layout of an image, from the same history: what `resident_stores` needs to tell texel bytes from padding.
    layouts: Option<&'a ReadLayout<'a>>,
    /// Which bytes of a reach are the device's value (a non-resident block of a sparse image). None: every byte of a reach needs a run.
    device: Option<&'a ReadDevice<'a>>,
    /// The name of the case when the device provider found a reach's unmapped bytes no device value: only for the line of a refusal or a carried gap.
    why: Option<&'a ReadWhy<'a>>,
    /// G487 carry: bytes of a reach that have no run and are no device value (memory no mapping holds, or a record that cannot place them) do not stop
    /// the command. The runs that exist are visited, the gap is counted (`note_gap_carried`) and the game's bytes stand as the map holds them. False
    /// (strict, replay, every plan not made by the live store) keeps `arena_gap`.
    carry: bool,
    /// How many gaps this plan carried (read by the tests; the process-wide count is [`arena_gap_carried`]).
    carried: std::cell::Cell<u32>,
    // A version has one immutable producer over all its fragments. The
    // guarded plan can hand it to the caller at the first cut discovery.
    cut_writers: RefCell<BTreeMap<VersionId, Option<Operation>>>,
    cut_gaps: Option<&'a RefCell<Vec<ResourceRegion>>>,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Entry point for the image-store provider. The version callback visits
    /// each current receipt that overlaps the physical run, including parked
    /// receipts. The backing callback returns the ordered runs of this region
    /// from O and verifies the actual image binding through the sparse feed.
    pub(in crate::gpu::native_frame) fn alias_plan<'a>(
        backing: &'a ReadBacking<'a>, versions: &'a ReadVersions<'a>,
    ) -> AliasPlan<'a> {
        AliasPlan { backing, versions, layouts: None, device: None, why: None, carry: false, carried: std::cell::Cell::new(0), cut_writers: RefCell::new(BTreeMap::new()), cut_gaps: None }
    }

    /// G487 carry, for the files outside `images` that hold a gap of their own (unit N22-KC2: `live/write_claims.rs`): whether this store runs live with the
    /// proofs of a command's inputs counted, not required, so a reach over bytes no mapping holds is carried with the runs that exist
    /// (`AliasPlan::carry`, the same fact). Two field reads.
    pub(in crate::gpu::native_frame) fn carries_gaps(&self) -> bool {
        self.carrying()
    }

    /// The live provider shares the physical index for reads, remaps,
    /// publication and replacement planning.
    pub(in crate::gpu::native_frame) fn with_resource_alias_plan<T>(
        &self, visit: impl FnOnce(&AliasPlan<'_>) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        self.with_alias_plan(None, visit)
    }

    pub(in crate::gpu::native_frame) fn with_publication_alias_plan<T>(
        &self, gaps: &mut Vec<ResourceRegion>,
        visit: impl FnOnce(&AliasPlan<'_>) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let staged = RefCell::new(Vec::new());
        let result = self.with_alias_plan(Some(&staged), visit)?;
        *gaps = staged.into_inner();
        Ok(result)
    }

    fn with_alias_plan<T>(
        &self, cut_gaps: Option<&RefCell<Vec<ResourceRegion>>>,
        visit: impl FnOnce(&AliasPlan<'_>) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let backing = |arena: &dyn Arena, reach| self.history_resource_backing(arena, reach);
        let versions = |run, visit: &mut dyn FnMut(&ResourceVersion) -> Result<(), &'static str>| {
            self.contents.ledger.history.visit_backed(run, visit)
        };
        let layouts = |id, aspect| self.image_content_history().layout(id, aspect);
        let device = |reach| self.history_device_ranges(reach);
        let why = |reach| self.history_device_case(reach);
        let mut plan = Self::alias_plan(&backing, &versions);
        plan.layouts = Some(&layouts);
        plan.device = Some(&device);
        plan.why = Some(&why);
        plan.carry = self.carrying();
        plan.cut_gaps = cut_gaps;
        // The command the plan runs for, so an `alias_unproven` line names it. For a buffer reader the ledger's command can be another
        // queue's last (`with_sync_reader` holds the reader's own and is private to the ledger).
        crate::mem::with_alias_command(crate::mem::alias_command_of_key(self.contents.ledger.cmd), || visit(&plan))
    }

    /// Stage exact source clips from the same history used for publication.
    /// The caller checks each producer edge outside the image lock, then
    /// revalidates the clips before retaining or recording the sources.
    pub(in crate::gpu::native_frame) fn retained_image_sources(
        &self, arena: &dyn Arena, request: ResourceRegion, access: Access,
        expected: Option<&[VersionId]>,
    ) -> Result<Vec<super::version::ImageSource>, &'static str> {
        let mark = arena.range_mark().ok_or("resource_backing_mark_unavailable")?;
        let sources = self.retained_image_sources_with(arena, request, access, expected, &|_, cell| {
            crate::gpu::native_frame::cpu_writes::direct_cpu_clips(cell.bytes, mark)
        })?;
        if arena.range_mark().is_none_or(|current| current.map != mark.map) {
            return Err(crate::gpu::native_frame::cpu_writes::map_changed("alias.retained_image_sources", request.bytes));
        }
        Ok(sources)
    }

    /// A saved-command provider can supply its own physical runs without
    /// substituting the active image at the requested virtual address.
    pub(in crate::gpu::native_frame) fn retained_image_sources_with(
        &self, arena: &dyn Arena, request: ResourceRegion, access: Access,
        expected: Option<&[VersionId]>, backing: &ReadBacking<'_>,
    ) -> Result<Vec<super::version::ImageSource>, &'static str> {
        use super::version::{CellPart, ImageSource, Producer, split_by_device, visit_image_cells};
        let Resource::Image { id, surface, .. } = request.resource else {
            return Err("resource_image_binding_required");
        };
        let history = self.image_content_history();
        let layout = history.layout(id, surface.aspect)?;
        let versions = |run, visit: &mut VisitVersion<'_>| self.contents.ledger.history.visit_backed(run, visit);
        let mut aliases = Self::alias_plan(backing, &versions);
        aliases.carry = self.carrying();
        let mut pieces = Vec::new();
        let mut runs = Vec::new();
        let mut device_pieces = Vec::new();
        visit_image_cells(layout, request, |cell| {
            let entry = self.retained_resource_entry(cell)?;
            // The bytes of a block no memory is bound to are the device's value: read from the sparse image itself, with no run and no version.
            let device = if entry.sparse.is_some() || entry.dense.is_some() {
                match self.sparse_reach_now(entry, cell)? {
                    resident_reach::SparseReach::Bound => Vec::new(),
                    resident_reach::SparseReach::Device(ranges) => ranges,
                    resident_reach::SparseReach::Refused(case) => {
                        note_gap_case("sparse_source_unbound", case, cell);
                        // G487 carry: the record cannot name the device's bytes, so none is called so; the mapped bytes are the game's own.
                        if !self.carrying() {
                            return Err(hole::ARENA_GAP);
                        }
                        note_gap_carried("sparse_source_unbound", case, cell);
                        Vec::new()
                    }
                }
            } else {
                Vec::new()
            };
            runs.clear();
            // The provider is asked for the bound bytes only: the guest holds no memory under a non-resident block.
            for part in split_by_device(cell.bytes, &device)? {
                if let CellPart::Bound(bytes) = part {
                    aliases.resident(arena, ResourceRegion { bytes, ..cell }, &mut |_, run| {
                        runs.push(run);
                        Ok(())
                    })?;
                }
            }
            device_pieces.clear();
            let cell_start = pieces.len();
            history.inspect_image_device(cell, &runs, &device, access, expected, &mut |region, proof| {
                let index = runs.partition_point(|&run| run_bytes(run).base <= region.bytes.base);
                let backing = index.checked_sub(1).and_then(|i| runs[i].clip(region.bytes).ok())
                    .ok_or("resource_missing_backing")?;
                let writer = match &proof.producer {
                    Producer::Gpu { write, .. } => Some(write.declaration().op),
                    Producer::Host { .. } => None,
                };
                pieces.push(ImageSource::of_version(region, backing, proof.id, writer));
                Ok(())
            }, &mut |region| {
                device_pieces.push(ImageSource::device_value(region));
                Ok(())
            })?;
            // Each cell's pieces stay in address order, device parts among the versions (a consumer walks them in order).
            if !device_pieces.is_empty() {
                pieces.append(&mut device_pieces);
                pieces[cell_start..].sort_by_key(|piece| piece.region.bytes.base);
            }
            Ok(())
        })?;
        Ok(pieces)
    }
}

/// Interpret a run in both guest and physical coordinates. Backing::clip
/// checks both ends, including the physical end before address arithmetic.
pub(in crate::gpu::native_frame::images) fn run_bytes(run: Backing) -> GuestRange {
    match run.storage {
        Storage::Direct(r) => GuestRange { base: r.guest, len: r.backing.len },
        Storage::Owned { bytes, .. } => bytes,
    }
}

fn run_offset(run: Backing) -> u64 {
    match run.storage {
        Storage::Direct(r) => r.backing.physical,
        Storage::Owned { offset, .. } => offset,
    }
}

fn intersection(a: GuestRange, b: GuestRange) -> Result<Option<GuestRange>, &'static str> {
    let lo = a.base.max(b.base);
    let hi = checked_end(a)?.min(checked_end(b)?);
    Ok((lo < hi).then(|| GuestRange { base: lo, len: hi - lo }))
}

/// Return the physical intersection in the version's guest coordinates.
fn physical_clip(held: Backing, incoming: Backing) -> Result<Option<GuestRange>, &'static str> {
    if !held.overlaps(incoming)? {
        return Ok(None);
    }
    let (old, new) = (run_offset(held), run_offset(incoming));
    let start = old.max(new);
    let end = (old + run_bytes(held).len).min(new + run_bytes(incoming).len);
    Ok(Some(GuestRange { base: run_bytes(held).base + (start - old), len: end - start }))
}

/// Same-plane writes can narrow coverage in texel coordinates. Different
/// images (including incompatible views) share only the proven backing reach.
fn clip_write(old: ResourceRegion, write: ResourceRegion, bytes: GuestRange) -> Option<ResourceRegion> {
    let mut affected = ResourceRegion { bytes, ..old };
    if let (Resource::Image { id: a, surface: old_surface, span: old_span },
            Resource::Image { id: b, surface: new_surface, span: new_span }) = (old.resource, write.resource)
        && a == b && old_surface.image == new_surface.image && old_surface.aspect == new_surface.aspect
        && old_span.lo == new_span.lo && old_span.hi == new_span.hi
    {
        let first = old_span.first.max(new_span.first);
        let last = old_span.first.checked_add(old_span.count)?.min(new_span.first.checked_add(new_span.count)?);
        if first >= last {
            return None;
        }
        affected.resource = Resource::Image {
            id: a,
            surface: old_surface,
            span: Span { first, count: last - first, ..old_span },
        };
        affected.rect = match (old.rect, write.rect) {
            (Some((x, y, r, b)), Some((a, top, c, d))) => {
                let (lo_x, lo_y) = (x.max(a), y.max(top));
                let (hi_x, hi_y) = (r.min(c), b.min(d));
                if lo_x >= hi_x || lo_y >= hi_y { return None; }
                Some((lo_x, lo_y, hi_x, hi_y))
            }
            (a, b) => a.or(b),
        };
        affected.z = match (old.z, write.z) {
            (Some((a, b)), Some((c, d))) => {
                let lo = a.max(c);
                let hi = b.min(d);
                if lo >= hi { return None; }
                Some((lo, hi))
            }
            (a, b) => a.or(b),
        };
        affected.samples = match (old.samples, write.samples) {
            (Some(a), Some(b)) if a & b == 0 => return None,
            (Some(a), Some(b)) => Some(a & b),
            (a, b) => a.or(b),
        };
    }
    Some(affected)
}

/// The storage kinds of some runs for an `alias_unproven` line: `direct`, `owned`, `direct,owned`, or `none`.
fn storage_kinds(runs: &[Backing]) -> String {
    let direct = runs.iter().any(|run| run.kind() == "direct");
    let owned = runs.iter().any(|run| run.kind() == "owned");
    match (direct, owned) {
        (true, true) => "direct,owned",
        (true, false) => "direct",
        (false, true) => "owned",
        (false, false) => "none",
    }.to_string()
}

/// Validate the complete snapshot before exposing a cut or residency piece.
pub(in crate::gpu::native_frame::images) fn validate_runs(runs: &[Backing]) -> Result<(), &'static str> {
    let mut end = 0;
    for &run in runs {
        let bytes = run_bytes(run);
        if bytes.base < end {
            return Err(crate::mem::alias_unproven(
                "alias.validate_runs.overlap", None,
                || storage_kinds(runs),
                || format!("{:#x}+{:#x} starts before the previous run's end {end:#x}", bytes.base, bytes.len),
            ));
        }
        if run.mapping() != runs[0].mapping() {
            return Err(crate::gpu::native_frame::cpu_writes::map_changed("alias.validate_runs", bytes));
        }
        run.clip(bytes)?;
        end = checked_end(bytes)?;
    }
    Ok(())
}

/// The part of `validate_runs` that every consumer of a snapshot needs: one map generation, and every run a valid clip of itself (no
/// overflow). Order and overlap are not judged here.
fn check_runs(runs: &[Backing]) -> Result<(), &'static str> {
    for &run in runs {
        let bytes = run_bytes(run);
        if run.mapping() != runs[0].mapping() {
            return Err(crate::gpu::native_frame::cpu_writes::map_changed("alias.check_runs", bytes));
        }
        run.clip(bytes)?;
    }
    Ok(())
}

/// Whether `runs` are in address order (by guest base).
fn is_by_base(runs: &[Backing]) -> bool {
    runs.windows(2).all(|pair| run_bytes(pair[0]).base <= run_bytes(pair[1]).base)
}

/// `runs` in address order: the slice itself when it already is (the one comparison per run a snapshot costs), else a sorted copy.
fn by_base(runs: &[Backing]) -> std::borrow::Cow<'_, [Backing]> {
    if is_by_base(runs) {
        return std::borrow::Cow::Borrowed(runs);
    }
    let mut sorted = runs.to_vec();
    sorted.sort_by_key(|run| run_bytes(*run).base);
    std::borrow::Cow::Owned(sorted)
}

/// Whether any two of `ordered` (in address order) share a guest byte.
fn runs_overlap(ordered: &[Backing]) -> bool {
    let mut end = 0;
    ordered.iter().any(|&run| {
        let bytes = run_bytes(run);
        let clash = bytes.base < end;
        end = end.max(bytes.base.saturating_add(bytes.len));
        clash
    })
}

/// One plain log line for a resource reach that has a gap: where it was refused, the reach, and the first byte no backing run covers
/// with the mapping state behind it (`mem::backing_gap_report`). The first few only: a gap is a refusal, not a frame cost.
pub(in crate::gpu::native_frame::images) fn note_gap(site: &str, reach: ResourceRegion) {
    static LINES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    note_gap_line(&LINES, site, "", reach);
}

/// [`note_gap`] for a site that has more than one way to refuse: `case` names the one that fired (`sparse_unbound`: which test of the record).
/// Its own cap, so the cases of one site do not use up the lines of the others.
pub(in crate::gpu::native_frame::images) fn note_gap_case(site: &str, case: &str, reach: ResourceRegion) {
    use std::sync::atomic::AtomicUsize;
    // One cap for each site that names a case, so the lines of `sparse_unbound` cannot use up the lines of `non_resident`.
    static LINES: [AtomicUsize; 4] = [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)];
    let at = match site {
        "non_resident" => 0,
        "sparse_unbound" => 1,
        "sparse_source_unbound" => 2,
        _ => 3,
    };
    note_gap_line(&LINES[at], site, case, reach);
}

fn note_gap_line(lines: &std::sync::atomic::AtomicUsize, site: &str, case: &str, reach: ResourceRegion) {
    if lines.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 24 { return; }
    let case = if case.is_empty() { String::new() } else { format!(" case={case}") };
    crate::info!("NFRAME LIVE arena_gap_reach site={site}{case} reach={:#x}+{:#x} {}: {}",
        reach.bytes.base, reach.bytes.len, gap_what(reach), crate::mem::backing_gap_report(reach.bytes));
}

/// What a reach is, for the line of a gap: the image's base, format, levels and layers, or the resource's kind.
fn gap_what(reach: ResourceRegion) -> String {
    match reach.resource {
        Resource::Image { surface, span, .. } => format!("image base {:#x} {:?} levels {}..={} layers {}+{}",
            surface.base, surface.format, span.lo, span.hi, span.first, span.count),
        Resource::Buffer(_) => "buffer".to_string(),
        Resource::Metadata(_) => "metadata".to_string(),
        Resource::Host => "host".to_string(),
    }
}

/// Gaps carried under G487 since the process began: bytes of a reach with no run that were no device value, where the command went on with the
/// runs that exist (the game's own bytes, counted unproven) instead of being refused `arena_gap`. One relaxed add each; nothing without a gap.
static GAPS_CARRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The count of carried gaps (see [`note_gap_carried`]), for the census.
#[allow(dead_code)] // read by the census wiring and the tests
pub(in crate::gpu::native_frame) fn arena_gap_carried() -> u64 {
    GAPS_CARRIED.load(std::sync::atomic::Ordering::Relaxed)
}

/// One gap carried (G487): counted, and one plain log line for the first few, with the site, the case and the mapping state behind the first
/// missing byte. `case` is empty where no case is known. A gap is a refusal turned into a counted run, not a frame cost.
pub(in crate::gpu::native_frame::images) fn note_gap_carried(site: &str, case: &str, reach: ResourceRegion) {
    static LINES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    GAPS_CARRIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 24 { return; }
    let case = if case.is_empty() { String::new() } else { format!(" case={case}") };
    crate::info!("NFRAME LIVE arena_gap_carried unproven site={site}{case} reach={:#x}+{:#x} {}: {}",
        reach.bytes.base, reach.bytes.len, gap_what(reach), crate::mem::backing_gap_report(reach.bytes));
}

pub(in crate::gpu::native_frame) fn publish_cut_gaps(op: Operation, gaps: Vec<ResourceRegion>) {
    if !gaps.is_empty() {
        crate::mem::with_alias_command(Some((op.at.queue, op.at.seq)), || {
            for region in gaps {
                note_gap_carried("cuts_gap", "", region);
            }
        });
    }
}

/// [`note_gap_carried`] for a site that holds bytes and no resource reach (unit N22-KC2): the word of a descriptor no mapping holds, the tail of a
/// window past the run that exists, the range of a CPU read or a write reservation that has a hole. Same count ([`arena_gap_carried`]), one capped
/// line for each site (its own cap, so one site cannot use up the lines of another), naming the case and the mapping state behind the first missing byte.
/// Nothing is read or imported for these bytes: the kernel's map holds no page there, so the game has no byte to give. One relaxed add each.
pub(in crate::gpu::native_frame) fn note_range_gap_carried(site: &str, case: &str, bytes: GuestRange) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static LINES: [AtomicUsize; 8] = [
        AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
        AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0),
    ];
    GAPS_CARRIED.fetch_add(1, Relaxed);
    let at = match site {
        "guest.word" => 0,
        "visibility.cpu_runs" => 1,
        "importrule.serve" => 2,
        "write_claims.reserve" => 3,
        "resolve.reach" => 4,
        _ => 5,
    };
    if LINES[at].fetch_add(1, Relaxed) >= 24 { return; }
    let case = if case.is_empty() { String::new() } else { format!(" case={case}") };
    crate::info!("NFRAME LIVE arena_gap_carried unproven site={site}{case} range={:#x}+{:#x}: {}",
        bytes.base, bytes.len, crate::mem::backing_gap_report(bytes));
}

impl AliasPlan<'_> {
    /// The guest bytes of `reach` that are the device's value (blocks of a sparse image no memory is bound to), sorted and disjoint. Empty
    /// where the plan has no provider, the resource is no sparse image, or the image holds no unbound block under the reach. Only a retake
    /// (`cpu_write_mapping_changed`) is an error.
    fn device_ranges(&self, reach: ResourceRegion) -> Result<Vec<GuestRange>, &'static str> {
        match self.device {
            Some(device) => device(reach),
            None => Ok(Vec::new()),
        }
    }

    /// One snapshot of the reach's backing, checked whole: one map generation, no overlap, every byte covered by a run, or by the device's
    /// value (a block of a sparse image no memory is bound to has no run and needs none).
    ///
    /// The second answer says a gap was carried (G487, `carry`): some bytes had no run and were no device value, and the plan went on with the runs
    /// that exist. Strict (`carry` false) refuses that gap `arena_gap` as before.
    fn resident_snapshot(&self, arena: &dyn Arena, reach: ResourceRegion, end: u64) -> Result<(Vec<Backing>, bool), &'static str> {
        let runs = (self.backing)(arena, reach)?;
        validate_runs(&runs)?;
        let mut device: Option<Vec<GuestRange>> = None;
        let mut gap = false;
        let mut at = reach.bytes.base;
        for run in &runs {
            let Some(bytes) = intersection(reach.bytes, run_bytes(*run))? else { continue };
            if bytes.base != at {
                if !self.device_covers(&mut device, reach, GuestRange { base: at, len: bytes.base - at })? {
                    if !self.carry {
                        note_gap("run_gap", reach);
                        return Err(hole::ARENA_GAP);
                    }
                    gap = true;
                }
            }
            at = checked_end(bytes)?;
        }
        if at != end && !self.device_covers(&mut device, reach, GuestRange { base: at, len: end - at })? {
            if !self.carry {
                note_gap("run_end", reach);
                return Err(hole::ARENA_GAP);
            }
            gap = true;
        }
        if let Some(mark) = arena.range_mark()
            && runs.first().is_some_and(|run| run.mark.map != mark.map)
        {
            return Err(crate::gpu::native_frame::cpu_writes::map_changed("alias.resident_snapshot", reach.bytes));
        }
        Ok((runs, gap))
    }

    /// One gap carried by this plan (G487): counted in the plan and in the process, and named by the first few lines (`note_gap_carried`).
    fn carry_gap(&self, site: &str, case: &str, reach: ResourceRegion) {
        self.carried.set(self.carried.get().saturating_add(1));
        note_gap_carried(site, case, reach);
    }

    /// Whether `gap` lies inside one device range of `reach`, asking the provider once per plan call (`cache`).
    fn device_covers(&self, cache: &mut Option<Vec<GuestRange>>, reach: ResourceRegion, gap: GuestRange) -> Result<bool, &'static str> {
        if self.device.is_none() {
            return Ok(false);
        }
        if cache.is_none() {
            *cache = Some(self.device_ranges(reach)?);
        }
        Ok(cache.as_deref().is_some_and(|ranges| lies_in_device(ranges, gap)))
    }
}

/// Whether `bytes` lie wholly inside one of the sorted, disjoint, joined `device` ranges.
pub(in crate::gpu::native_frame::images) fn lies_in_device(device: &[GuestRange], bytes: GuestRange) -> bool {
    let Ok(end) = checked_end(bytes) else { return false };
    let at = device.partition_point(|range| range.base.saturating_add(range.len) <= bytes.base);
    device.get(at).is_some_and(|range| range.base <= bytes.base && end <= range.base.saturating_add(range.len))
}

impl AliasInvalidation for AliasPlan<'_> {
    /// The game maps memory on other threads while a dispatch is recorded, so the map can move between the backing snapshot and its
    /// check. A moved map takes the snapshot once more (the provider reads the generation afresh) and refuses only if it moves again.
    /// A byte no mapping covers is still `arena_gap`, except under carry (G487, `AliasPlan::carry`): the runs that exist are visited, the gap is
    /// counted unproven (`note_gap_carried`) and the command runs on the game's bytes as the map holds them. There are no bytes under an unmapped
    /// page to import or copy (the kernel's map holds no page there), so the carry visits no run for it; where a buffer or an image must be formed
    /// over the gap, that is the binder's question (the lines of the report name it).
    fn resident(
        &self, arena: &dyn Arena, reach: ResourceRegion,
        visit: &mut dyn FnMut(ResourceRegion, Backing) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let end = checked_end(reach.bytes)?;
        let mut counted = false;
        if arena.non_resident(reach.bytes) {
            // Unmapped bytes inside a partially-resident-texture aperture are the device's value only where the image's own record says the
            // block holds no memory (route B: an unbound block; route C: a span the dense image holds zero bytes under); any other unmapped byte
            // is a gap, as before.
            let spans = arena.non_resident_spans(reach.bytes);
            let device = if self.device.is_some() { self.device_ranges(reach)? } else { Vec::new() };
            if device.is_empty() || !spans.iter().all(|&(lo, hi)| lies_in_device(&device, GuestRange { base: lo, len: hi - lo })) {
                // The refusal path only: the line names which test of the record said no (`NativeImages::history_device_case`).
                let case = match (self.device, self.why) {
                    (None, _) => "no_device_provider",
                    (Some(_), Some(why)) => why(reach),
                    (Some(_), None) => "no_case_provider",
                };
                note_gap_case("non_resident", case, reach);
                if !self.carry {
                    return Err(hole::ARENA_GAP);
                }
                self.carry_gap("non_resident", case, reach);
                counted = true;
            }
        }
        let (runs, gap) = match self.resident_snapshot(arena, reach, end) {
            Err("cpu_write_mapping_changed") => self.resident_snapshot(arena, reach, end)?,
            done => done?,
        };
        if gap && !counted {
            self.carry_gap("run_gap", "", reach);
        }
        for run in runs {
            if let Some(bytes) = intersection(reach.bytes, run_bytes(run))? {
                visit(ResourceRegion { bytes, ..reach }, run.clip(bytes)?)?;
            }
        }
        Ok(())
    }

    fn resident_stores(
        &self, arena: &dyn Arena, reach: ResourceRegion,
        visit: &mut dyn FnMut(ResourceRegion, Backing) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let mut pieces = Vec::new();
        self.resident(arena, reach, &mut |region, run| { pieces.push((region, run)); Ok(()) })?;
        match self.texel_runs(reach, &pieces)? {
            None => {
                for (region, run) in pieces { visit(region, run)?; }
            }
            Some(texels) => {
                for (region, run) in pieces {
                    for &texel in &texels {
                        if let Some(bytes) = intersection(region.bytes, texel)? {
                            visit(ResourceRegion { bytes, ..region }, run.clip(bytes)?)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Wholly the device's value: the image's record names every byte of the reach as a block with no memory. A plan with no provider
    /// (every plan that is not the live one) and a reach with no bytes say no. One provider call, no allocation beyond its own list.
    fn device_value(&self, _arena: &dyn Arena, reach: ResourceRegion) -> Result<bool, &'static str> {
        if self.device.is_none() || reach.bytes.len == 0 {
            return Ok(false);
        }
        Ok(lies_in_device(&self.device_ranges(reach)?, reach.bytes))
    }

    /// The versions a write through `runs` cuts: every version that shares a physical byte with any run, whatever its lifetime, exposure,
    /// offset or contiguity (`Backing::overlaps` is by physical interval). The runs may come in any order, and runs that share a guest
    /// byte (views of one another in one list) are each cut by the same rule, the cut of a version that two runs meet taken once
    /// (n20xq item 1: ordered conservatively, never refused for being views). Bytes of the reach that no run covers and that are not the
    /// device's value are memory no mapping holds: the write faults on the PS5 and has no result to reproduce, so that gap is still the
    /// refusal (`alias.cuts.gap`).
    fn cuts(&self, reach: ResourceRegion, runs: &[Backing], out: &mut Vec<Invalidation>) -> Result<(), &'static str> {
        let end = checked_end(reach.bytes)?;
        check_runs(runs)?;
        let ordered = by_base(runs);
        let overlapping = runs_overlap(&ordered);
        let mut at = reach.bytes.base;
        let mut staged = Vec::new();
        let mut duplicates = BTreeMap::<_, Vec<usize>>::new();
        let mut writers = self.cut_writers.borrow_mut();
        // A gap between runs is no cut when it lies in the device's value: a write there is discarded, so it changes no version. Under carry
        // (G487) any other gap is no cut either: no version lies over bytes with no run, so there is nothing to cut, and it is counted.
        let mut device: Option<Vec<GuestRange>> = None;
        let mut gap = false;
        for &run in ordered.iter() {
            let Some(bytes) = intersection(reach.bytes, run_bytes(run))? else { continue; };
            if bytes.base > at
                && !self.device_covers(&mut device, reach, GuestRange { base: at, len: bytes.base - at })?
            {
                if !self.carry {
                    return Err(crate::mem::alias_unproven(
                        "alias.cuts.gap", None,
                        || storage_kinds(runs),
                        || format!("reach {:#x}+{:#x} gap {at:#x}+{:#x}", reach.bytes.base, reach.bytes.len, bytes.base - at),
                    ));
                }
                gap = true;
            }
            at = at.max(checked_end(bytes)?);
            let incoming = run.clip(bytes)?;
            (self.versions)(incoming, &mut |version| {
                let held = version.backing.clip(version.region.bytes)?;
                if let Some(bytes) = physical_clip(held, incoming)?
                    && let Some(affected) = clip_write(version.region, reach, bytes)
                {
                    let old = held.clip(bytes)?;
                    let cut = Invalidation { previous: version.id, affected, old, new: Some(old) };
                    if overlapping {
                        let layers = match affected.resource {
                            Resource::Image { span, .. } => Some((span.first, span.count, span.lo, span.hi)),
                            _ => None,
                        };
                        let key = (version.id, affected.bytes.base, affected.bytes.len, layers, affected.rect, affected.z, affected.samples);
                        let same_clip = duplicates.entry(key).or_default();
                        if same_clip.iter().any(|&index| staged[index] == cut) {
                            return Ok(());
                        }
                        same_clip.push(staged.len());
                    }
                    writers.entry(version.id).or_insert_with(|| match &version.producer {
                        Producer::Gpu { write, .. } => Some(write.declaration().op),
                        Producer::Host { .. } => None,
                    });
                    staged.push(cut);
                }
                Ok(())
            })?;
        }
        if at < end && !self.device_covers(&mut device, reach, GuestRange { base: at, len: end - at })? {
            if !self.carry {
                return Err(crate::mem::alias_unproven(
                    "alias.cuts.tail_gap", None,
                    || storage_kinds(runs),
                    || format!("reach {:#x}+{:#x} tail gap {at:#x}+{:#x}", reach.bytes.base, reach.bytes.len, end - at),
                ));
            }
            gap = true;
        }
        if gap {
            if let Some(gaps) = self.cut_gaps {
                gaps.borrow_mut().push(reach);
            } else {
                self.carry_gap("cuts_gap", "", reach);
            }
        }
        out.extend(staged);
        Ok(())
    }

    fn cut_producers(
        &self, cuts: &[Invalidation],
        visit: &mut dyn FnMut(crate::gpu::native_frame::resource::Operation) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        for cut in cuts {
            let known = self.cut_writers.borrow().get(&cut.previous).copied();
            if let Some(producer) = known {
                if let Some(producer) = producer {
                    visit(producer)?;
                }
                continue;
            }
            // Legacy clients may pass a cut made by a different plan.
            (self.versions)(cut.old, &mut |version| {
                if version.id == cut.previous && let Producer::Gpu { write, .. } = &version.producer {
                    visit(write.declaration().op)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn remap(&self, changed: GuestRange, before: &[Backing], after: &[Backing], out: &mut Vec<Invalidation>) -> Result<(), &'static str> {
        checked_end(changed)?;
        validate_runs(before)?;
        validate_runs(after)?;
        let mut staged = Vec::new();
        for &prior in before {
            let Some(bytes) = intersection(changed, run_bytes(prior))? else { continue; };
            let mut at = bytes.base;
            let end = checked_end(bytes)?;
            let first = after.partition_point(|run| {
                let bytes = run_bytes(*run);
                bytes.base + bytes.len <= at
            });
            for &next in after[first..].iter().take_while(|run| run_bytes(**run).base < end) {
                let next_bytes = run_bytes(next);
                if at < next_bytes.base {
                    let gap = GuestRange { base: at, len: next_bytes.base - at };
                    self.remap_piece(prior.clip(gap)?, None, &mut staged)?;
                    at = next_bytes.base;
                }
                let end_piece = end.min(checked_end(next_bytes)?);
                let piece = GuestRange { base: at, len: end_piece - at };
                let (old, new) = (prior.clip(piece)?, next.clip(piece)?);
                if new.mark.map < old.mark.map {
                    return Err(crate::mem::alias_unproven(
                        "alias.remap.map_went_back", None,
                        || format!("{}+{}", old.kind(), new.kind()),
                        || format!("{:#x}+{:#x} map {}->{}", piece.base, piece.len, old.mark.map, new.mark.map),
                    ));
                }
                if !same_mapping(old, new) {
                    self.remap_piece(old, Some(new), &mut staged)?;
                }
                at = end_piece;
            }
            if at < end {
                self.remap_piece(prior.clip(GuestRange { base: at, len: end - at })?, None, &mut staged)?;
            }
        }
        out.extend(staged);
        Ok(())
    }
}

pub(in crate::gpu::native_frame::images) fn same_mapping(old: Backing, new: Backing) -> bool {
    old.allocation == new.allocation && old.storage == new.storage
}

impl AliasPlan<'_> {
    /// The guest byte runs the texels of a color store occupy, when a live version of another plane lies over its backing (that
    /// version may hold valid contents in the allocation padding, which no store of this image reaches). None: no layout
    /// provider, not a color image this can prove, or no other plane over the backing: the whole cell is the store, as before.
    /// An image alone over its backing never pays the layout walk: one visit of the index per run.
    fn texel_runs(&self, reach: ResourceRegion, pieces: &[(ResourceRegion, Backing)]) -> Result<Option<Vec<GuestRange>>, &'static str> {
        let (Some(layouts), Resource::Image { id, surface, .. }) = (self.layouts, reach.resource) else { return Ok(None) };
        let mut other = false;
        for (_, run) in pieces {
            (self.versions)(*run, &mut |version| {
                other |= !super::version::same_plane(reach.resource, version.region.resource);
                Ok(())
            })?;
            if other { break; }
        }
        if !other { return Ok(None); }
        crate::gpu::native_frame::draw::color_pass::attachment_store_bytes(layouts(id, surface.aspect)?, reach)
    }

    /// Use after the caller proved a complete initialization of a new image.
    /// `footprint` includes its layout padding and separate metadata ranges.
    /// A commits these ownership cuts with the real producer receipts. Earlier
    /// readers keep their pinned versions, and the cuts supply no texels.
    pub(in crate::gpu::native_frame) fn lifetime_cuts(
        &self, arena: &dyn Arena, footprint: &[ResourceRegion], out: &mut Vec<Invalidation>,
    ) -> Result<(), &'static str> {
        if footprint.is_empty() {
            return Err(crate::mem::alias_unproven("alias.lifetime_cuts.empty_footprint", None, || "none".to_string(), || "empty".to_string()));
        }
        let mut staged = Vec::new();
        let mut runs = Vec::new();
        for &region in footprint {
            if region.rect.is_some() || region.z.is_some() || region.samples.is_some() {
                return Err(crate::mem::alias_unproven(
                    "alias.lifetime_cuts.partial_region", None,
                    || "none".to_string(),
                    || format!("{:#x}+{:#x} rect={} z={} samples={}", region.bytes.base, region.bytes.len,
                        region.rect.is_some(), region.z.is_some(), region.samples.is_some()),
                ));
            }
            runs.clear();
            self.resident(arena, region, &mut |_, run| { runs.push(run); Ok(()) })?;
            self.cuts(region, &runs, &mut staged)?;
        }
        out.extend(staged);
        Ok(())
    }

    /// Require complete current backing for each requested cell of an exact
    /// depth incarnation. The provider looks up A's current ordered receipts
    /// and checks O's freshness evidence. A color alias or previous image at
    /// the same address cannot fill a gap. Return IDs for pinning/revalidation.
    pub(in crate::gpu::native_frame) fn depth_alias_sources(
        &self, arena: &dyn Arena, cells: &[ResourceRegion], out: &mut Vec<VersionId>,
    ) -> Result<(), &'static str> {
        let missing = hole::IMAGE_CONTENTS_UNPROVEN;
        if cells.is_empty() { return Err(missing); }
        let mut staged = Vec::new();
        let mut pieces = Vec::new();
        for &cell in cells {
            let Resource::Image { id, surface, span } = cell.resource else { return Err(missing) };
            if surface.aspect != vk::ImageAspectFlags::DEPTH || span.count != 1 || span.lo != span.hi
                || cell.rect.is_some() || cell.z.is_some() || cell.samples.is_some()
            {
                return Err(missing);
            }
            self.resident(arena, cell, &mut |reach, current| {
                pieces.clear();
                (self.versions)(current, &mut |version| {
                    let Resource::Image { id: held, surface: source, span: subresource } = version.region.resource
                        else { return Ok(()) };
                    if held != id || source.image != surface.image || source.format != surface.format
                        || source.aspect != surface.aspect || source.extent != surface.extent || subresource != span
                        || version.region.rect.is_some() || version.region.z.is_some() || version.region.samples.is_some()
                        || !matches!(version.content, Content::Native | Content::Plain | Content::Clear(ClearValue::Depth(_)))
                    {
                        return Ok(());
                    }
                    let Some(bytes) = intersection(version.region.bytes, reach.bytes)? else { return Ok(()) };
                    let old = version.backing.clip(bytes)?;
                    let now = current.clip(bytes)?;
                    if same_mapping(old, now) && old.mark.map <= now.mark.map && old.watch <= now.watch {
                        pieces.push((bytes, version.id));
                    }
                    Ok(())
                })?;
                pieces.sort_unstable_by_key(|(r, _)| r.base);
                let mut at = reach.bytes.base;
                for &(bytes, version) in &pieces {
                    if bytes.base != at { return Err(missing); }
                    at = checked_end(bytes)?;
                    staged.push(version);
                }
                if at != checked_end(reach.bytes)? { return Err(missing); }
                Ok(())
            })?;
        }
        out.extend(staged);
        Ok(())
    }

    fn remap_piece(&self, old: Backing, new: Option<Backing>, out: &mut Vec<Invalidation>) -> Result<(), &'static str> {
        (self.versions)(old, &mut |version| {
            // A map change affects the virtual exposure being changed. An
            // independent, unchanged virtual view can still use its receipt.
            let Some(bytes) = intersection(run_bytes(old), version.region.bytes)? else { return Ok(()); };
            let held = version.backing.clip(bytes)?;
            if same_mapping(held, old.clip(bytes)?) {
                out.push(Invalidation {
                    previous: version.id,
                    affected: ResourceRegion { bytes, ..version.region },
                    old: held,
                    new: new.map(|run| run.clip(bytes)).transpose()?,
                });
            }
            Ok(())
        })
    }
}

#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct Overlaps {
    /// The surfaces whose guest memory overlaps another surface's at a different base (a transient resource pool puts
    /// several shapes over one block): each base to the bases it shares bytes with, made when an image is made.
    pub(in crate::gpu::native_frame::images) overlap: HashMap<u64, Vec<u64>>,
    /// The surface and extent a write was last reported for (consecutive writes of one extent of one surface report once).
    pub(in crate::gpu::native_frame::images) alias_last: (u64, Extent),
    /// The DCC range each colour target's recorded draws write (target base to `[lo, hi)`), by `target_meta_written` (`alias/meta.rs`, ALIAS-08):
    /// the bytes of a colour target's compression words are no backing of its Entry (they change every frame), so they are kept here.
    pub(in crate::gpu::native_frame::images) color_meta: HashMap<u64, (u64, u64)>,
    /// Per colour slot, the (target, lo, hi, surface epoch) of the DCC write last put, so a repeat of it is one comparison.
    pub(in crate::gpu::native_frame::images) color_meta_last: [Option<(u64, u64, u64, u64)>; 8],
    /// The layers of a depth partner (by its base) marked by nothing but the HTILE words a write put over them, while the image held proven contents
    /// and no command had written it (`alias/htile.rs`, ALIAS-07b): an uncompressed word over them leaves the plane bytes standing. Any other
    /// mark of the partner forgets the entry (`apply_marks`).
    pub(in crate::gpu::native_frame::images) htile_owed: HashMap<u64, BTreeSet<u32>>,
    /// The colour targets (by base) a draw being recorded writes one constant word into every dword of (`alias/psword.rs`, ALIAS-07c), armed by
    /// `arm_color_word` and gone when the draw's writes are reported.
    pub(in crate::gpu::native_frame::images) write_words: Vec<(u64, u32)>,
    /// The coverproof name of why the draw being recorded has no cover proof (`ImageStore::color_cover_why`), taken by the `cover_unproven` count
    /// and gone with `disarm_color_words`.
    pub(in crate::gpu::native_frame::images) cover_why: Option<&'static str>,
    /// The layers of a depth image (by base) whose stencil plane has HTILE and is known expanded (smem 3 read at a bind, no write since), `alias/stencil_meta.rs`.
    pub(in crate::gpu::native_frame::images) stencil_expanded: HashMap<u64, BTreeSet<u32>>,
    /// Where the newest bytes of each stencil layer of the depth images are, the aspect's or the arena's (`alias/stencil_home.rs`, fixdwb1).
    pub(in crate::gpu::native_frame::images) stencil_marks: stencil_home::StencilMarks,
}

/// Guest byte spans `[start, end)`, sorted and disjoint.
pub(in crate::gpu::native_frame::images) type Spans = Vec<(u64, u64)>;

/// What one write puts in the homes table (`home_plan`): each piece with its home, the spans it reached (sorted, may touch), whether
/// those are the bytes of the cells its extent names, one span per cell, and whether a cell keeps the arena pieces under its padding.
#[derive(Default)]
struct HomePlan {
    pieces: Vec<(u64, u64, Home)>,
    spans: Spans,
    exact: bool,
    keep_padding: bool,
}

/// What another surface's write took from this image: the (level, layer) subresources whose bytes it reached. Reads of
/// those, not of the others, are of unproven contents until a recorded write of their own. The whole image is
/// `Entry::created_holes`.
#[derive(Clone, Debug, Default)]
pub(in crate::gpu::native_frame::images) struct AliasHoles {
    cells: BTreeSet<(u32, u32)>,
}

impl AliasHoles {
    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    pub(in crate::gpu::native_frame::images) fn clear(&mut self) {
        self.cells.clear();
    }

    /// Test only: marks on these (level, layer) subresources.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn of(cells: impl IntoIterator<Item = (u32, u32)>) -> Self {
        AliasHoles { cells: cells.into_iter().collect() }
    }

    /// The number of marked subresources.
    pub(in crate::gpu::native_frame::images) fn len(&self) -> usize {
        self.cells.len()
    }

    /// Whether a mark lies on a (level, layer) of `layer`.
    pub(in crate::gpu::native_frame::images) fn has_layer(&self, layer: u32) -> bool {
        self.cells.iter().any(|c| c.1 == layer)
    }

    /// A write that overwrote every byte of `layers` took their marks away.
    pub(in crate::gpu::native_frame::images) fn retain_layers(&mut self, layers: std::ops::Range<u32>) {
        self.cells.retain(|c| !layers.contains(&c.1));
    }
}

/// Which (level, layer) subresources of an image hold contents the image was made or left with unproven: all of them
/// (`created_holes`), or the ones an alias write reached; except the layers it holds as the device's value for a non-resident region
/// (`Layer::DeviceValue`, `Entry::device_value`): their value is the device's, not the hole pattern or what a write through an alias left,
/// so a read of one is proven (and counted, `prt_nonresident_device_value`).
#[derive(Clone, Copy, Default)]
pub(in crate::gpu::native_frame::images) struct CreatedHoles<'a> {
    whole: bool,
    alias: Option<&'a AliasHoles>,
    device: &'a [(u32, u32)],
}

/// Whether `layer` lies in the sorted disjoint runs `[first, end)` of `Entry::device_value`.
/// The parts of the owed spans `owed` (`Record::alias`: lo, hi, source image) that meet `spans`, clipped to them.
fn debts_meeting(owed: &[(u64, u64, u64)], spans: &[(u64, u64)]) -> Vec<(u64, u64)> {
    owed.iter().flat_map(|&(a, z, _)| spans.iter().filter_map(move |&(u, v)| {
        let (lo, hi) = (a.max(u), z.min(v));
        (lo < hi).then_some((lo, hi))
    })).collect()
}

pub(in crate::gpu::native_frame::images) fn in_device_runs(runs: &[(u32, u32)], layer: u32) -> bool {
    runs.iter().any(|&(a, b)| a <= layer && layer < b)
}

impl<'a> CreatedHoles<'a> {
    /// Test only: the created holes of an image with `whole` set and `alias` marks.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn of(whole: bool, alias: Option<&'a AliasHoles>) -> Self {
        CreatedHoles { whole, alias, device: &[] }
    }

    /// Test only: the same with `device` runs of `Layer::DeviceValue` layers.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn with_device(whole: bool, alias: Option<&'a AliasHoles>, device: &'a [(u32, u32)]) -> Self {
        CreatedHoles { whole, alias, device }
    }

    pub(in crate::gpu::native_frame::images) fn at(&self, level: u32, layer: u32) -> bool {
        (self.whole || self.alias.is_some_and(|a| a.cells.contains(&(level, layer)))) && !in_device_runs(self.device, layer)
    }
}

impl From<bool> for CreatedHoles<'_> {
    fn from(whole: bool) -> Self {
        CreatedHoles { whole, alias: None, device: &[] }
    }
}

/// What a write reached of its surface's guest bytes.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Reach {
    /// Not known: every byte of the surface.
    Unknown,
    Spans(Spans),
}

/// What an alias write or a creation over written bytes takes from an image.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Marks {
    Whole,
    Cells(BTreeSet<(u32, u32)>),
}

/// The level and layer extent of a write: levels `lo..=hi` and layers (first, count). None: the levels are not known.
pub(in crate::gpu::native_frame::images) type Extent = Option<(u32, u32, (u32, u32))>;

impl Entry {
    /// Whether the image as a whole, or any subresource of it, holds contents made or left unproven.
    pub(in crate::gpu::native_frame::images) fn any_created_holes(&self) -> bool {
        self.created_holes || !self.alias_holes.is_empty()
    }

    /// The image's created holes for a read of (level, layer).
    pub(in crate::gpu::native_frame::images) fn holes(&self) -> CreatedHoles<'_> {
        CreatedHoles { whole: self.created_holes, alias: (!self.alias_holes.is_empty()).then_some(&self.alias_holes), device: &self.device_value }
    }

    pub(in crate::gpu::native_frame::images) fn holes_for_plane(&self, plane: DsPlane, layers: (u32, u32)) -> CreatedHoles<'_> {
        let mut holes = self.holes();
        if let Some(contents) = &self.depth_contents {
            if self.samples > 1 || (!self.pending.is_empty() && self.pending.iter().all(|n| {
                matches!(n.as_str(), name::TARGET_HTILE | "target_depth" | name::TARGET_STENCIL)
                    || (contents.restore_gap_only && n == hole::ARENA_GAP)
            })) {
                holes.whole = contents.missing(plane, layers);
            }
        }
        holes
    }

    /// The bytes of `level` inside one array slice, as offsets from the slice's start: from the level's own offset to the next
    /// larger offset of the chain (the tail's levels: the tail block). The whole slice where the layout does not say.
    fn level_span(&self, level: u32) -> (u64, u64) {
        let Some(slice) = self.slice else { return (0, 0) };
        if let Ok(l) = &self.layout {
            if l.slice_size == slice && l.mips.len() as u32 == self.levels {
                if let Some(m) = l.mips.get(level as usize) {
                    let end = l.mips.iter().map(|x| x.offset).filter(|o| *o > m.offset).min().unwrap_or(slice).min(slice);
                    if m.offset < end {
                        return (m.offset, end);
                    }
                }
            }
        }
        (0, slice)
    }

    /// The guest bytes of (level, layer): a span of the image's range. None when the image has no range or layer stride.
    pub(in crate::gpu::native_frame::images) fn cell_span(&self, level: u32, layer: u32) -> Option<(u64, u64)> {
        let ((lo, _), slice) = (self.range?, self.slice?);
        let (a, b) = self.level_span(level);
        let start = lo.checked_add(u64::from(layer).checked_mul(slice)?)?.checked_add(a)?;
        Some((start, start.checked_add(b - a)?))
    }

    /// The bytes a write of levels `lo..=hi` and layers (first, count) of this surface reached: per layer the span from the
    /// first of those levels' bytes to the last (a superset where levels between them lie elsewhere). A level or layer past the image,
    /// or no range, layer stride or level: unknown.
    pub(in crate::gpu::native_frame::images) fn reach(&self, extent: Extent) -> Reach {
        let Some((lo, hi, (first, count))) = extent else { return Reach::Unknown };
        let (Some((start, _)), Some(slice)) = (self.range, self.slice) else { return Reach::Unknown };
        let hi = hi.max(lo);
        let layers_end = first.saturating_add(count.max(1));
        if slice == 0 || hi >= self.levels || layers_end > self.layers {
            return Reach::Unknown;
        }
        let (mut a, mut b) = (u64::MAX, 0u64);
        for l in lo..=hi {
            let (s, e) = self.level_span(l);
            a = a.min(s);
            b = b.max(e);
        }
        let mut spans: Spans = Vec::new();
        for y in first..layers_end {
            let Some(at) = u64::from(y).checked_mul(slice).and_then(|o| start.checked_add(o)) else { return Reach::Unknown };
            let (Some(s), Some(e)) = (at.checked_add(a), at.checked_add(b)) else { return Reach::Unknown };
            match spans.last_mut() {
                Some(last) if last.1 >= s => last.1 = last.1.max(e),
                _ => spans.push((s, e)),
            }
        }
        Reach::Spans(spans)
    }

    /// The (level, layer) subresources of this image whose bytes meet `spans`; None when the image's subresources' bytes are not
    /// known (then the whole image is the answer).
    pub(in crate::gpu::native_frame::images) fn cells_meeting(&self, spans: &[(u64, u64)]) -> Option<BTreeSet<(u32, u32)>> {
        let ((lo, len), slice) = (self.range?, self.slice?);
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else { return Some(BTreeSet::new()) };
        if slice == 0 {
            return None;
        }
        let end = lo.saturating_add(len);
        let mut cells = BTreeSet::new();
        if let Some(proof) = self.depth_layout {
            for &(start, stop) in spans {
                let r = GuestRange { base: start, len: stop.saturating_sub(start) };
                for (first, end) in [proof.stencil.and_then(|p| p.layers_meeting(r)), proof.metadata_layers_meeting(r)].into_iter().flatten() {
                    cells.extend((first..end).map(|y| (0, y)));
                }
            }
        }
        if last.1 <= lo || first.0 >= end {
            return Some(cells);
        }
        let y0 = first.0.saturating_sub(lo) / slice;
        let y1 = ((last.1 - 1).saturating_sub(lo) / slice).min(u64::from(self.layers.saturating_sub(1)));
        for y in y0..=y1 {
            for l in 0..self.levels {
                let (s, e) = self.cell_span(l, y as u32)?;
                // The first span that ends after the cell starts: it meets the cell when it starts before the cell ends.
                let i = spans.partition_point(|sp| sp.1 <= s);
                if spans.get(i).is_some_and(|sp| sp.0 < e) {
                    cells.insert((l, y as u32));
                }
            }
        }
        Some(cells)
    }
}

pub(super) fn alias_needs_pending(e: &Entry) -> bool {
    decide_alias_pending(&mut Evaluation::<Off>::off(), e)
}

const ALIAS_RESIDENT_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "images/alias.rs::take_from_partner", check: "image.alias.mark", part: "0",
    prerequisite: "alias cell and retained device-value runs",
};
const ALIAS_WHOLE_ROW: RowKey<'static> = RowKey {
    part: "1", prerequisite: "whole mark rather than cell-list", ..ALIAS_RESIDENT_ROW
};
const ALIAS_CELLS_ROW: RowKey<'static> = RowKey {
    owner: "images/alias.rs::apply_marks", part: "2",
    prerequisite: "nonempty alias-cell mark and held surface", ..ALIAS_WHOLE_ROW
};
const ALIAS_PENDING_ROW: RowKey<'static> = RowKey {
    owner: "images/alias.rs::apply_marks", check: "image.alias.nontexture_pending",
    prerequisite: "held non-texture alias and no existing reason", ..ALIAS_RESIDENT_ROW
};

#[inline(always)]
fn decide_alias_pending<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, e: &Entry) -> bool {
    if e.made == Made::Texture {
        return rdna::decide!(P, evaluation, "image.alias.pending.texture", false);
    }
    if e.pending.iter().any(|n| n == hole::IMAGE_CONTENTS_UNPROVEN) {
        return rdna::decide!(P, evaluation, "image.alias.pending.already_present", false);
    }
    rdna::decide!(P, evaluation, "image.alias.pending.add", true)
}

#[inline(always)]
fn apply_alias_pending<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, e: &mut Entry) -> bool {
    let add = decide_alias_pending(evaluation, e);
    if add {
        e.pending.push(hole::IMAGE_CONTENTS_UNPROVEN.to_string());
    }
    rdna::consume_decision!(P, evaluation, "image.alias.pending.consume", add)
}

#[inline(always)]
pub(super) fn mark_alias_pending<D: ImageDiagnostics>(diagnostics: &D, e: &mut Entry) -> bool {
    if D::WHAT_IF {
        let mut added = None;
        diagnostics.what_if(|v| {
            if let Some(mut evaluation) = v.image_evaluation(ALIAS_PENDING_ROW, ALIAS_PENDING_ROW.prerequisite) {
                added = Some(apply_alias_pending(&mut evaluation, e));
            }
        });
        if let Some(added) = added {
            return added;
        }
    }
    apply_alias_pending(&mut Evaluation::<Off>::off(), e)
}

#[path = "alias/creation.rs"]
mod creation;
#[path = "alias/reshape_colour.rs"]
mod reshape_colour;
#[path = "alias/mixed_start.rs"]
mod mixed_start;
pub(in crate::gpu::native_frame::images) use mixed_start::OrderedAliasTransfer;
#[path = "alias/handoff.rs"]
pub(in crate::gpu::native_frame::images) mod handoff;
#[path = "alias/partial.rs"]
mod partial;
#[path = "alias/meta.rs"]
mod meta;
#[path = "alias/htile.rs"]
mod htile;
#[path = "alias/stencil.rs"]
pub(in crate::gpu::native_frame::images) mod stencil;
#[path = "alias/psword.rs"]
mod psword;
#[path = "alias/stencil_meta.rs"]
mod stencil_meta;
#[path = "alias/htile_part.rs"]
mod htile_part;
#[path = "alias/prt_fill.rs"]
pub(in crate::gpu::native_frame::images) mod prt_fill;
#[path = "alias/resident_reach.rs"]
mod resident_reach;
pub(in crate::gpu::native_frame::images) use resident_reach::SparseReach;

/// The names `alias_htile_partial_<why>` counts (`alias/htile_part.rs`).
pub(in crate::gpu::native_frame::images) fn htile_partial_refusals() -> &'static [&'static str; 8] {
    &htile_part::REFUSALS
}

/// The names `alias_htile_word_not_proven_<name>` counts (`alias/psword.rs`).
pub(in crate::gpu::native_frame::images) fn ps_word_refusals() -> &'static [&'static str; 8] {
    &psword::REFUSALS
}
#[path = "alias/stencil_msaa.rs"]
pub(in crate::gpu::native_frame::images) mod stencil_msaa;
#[path = "alias/stencil_home.rs"]
pub(in crate::gpu::native_frame::images) mod stencil_home;

#[cfg(test)]
#[path = "alias/fiximgc_witnesses.rs"]
pub(crate) mod fiximgc_witnesses;

#[inline(always)]
fn decide_alias_resident<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, device_value: &[(u32, u32)], layer: u32,
) -> bool {
    if in_device_runs(device_value, layer) {
        return rdna::decide!(P, evaluation, "image.alias.resident.unmapped", false);
    }
    rdna::decide!(P, evaluation, "image.alias.resident.mapped", true)
}

#[inline(always)]
fn take_alias_resident<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, device_value: &[(u32, u32)], layer: u32,
) -> bool {
    let result = decide_alias_resident(evaluation, device_value, layer);
    rdna::consume_decision!(P, evaluation, "image.alias.resident.consume", result)
}

#[inline(always)]
fn decide_alias_extent<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, marks: &'a Marks,
) -> Option<&'a BTreeSet<(u32, u32)>> {
    match marks {
        Marks::Cells(cells) => Some(cells),
        Marks::Whole => rdna::decide!(P, evaluation, "image.alias.whole.selected", None),
    }
}

#[inline(always)]
fn take_alias_extent<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, marks: &'a Marks,
) -> Option<&'a BTreeSet<(u32, u32)>> {
    let result = decide_alias_extent(evaluation, marks);
    rdna::consume_decision!(P, evaluation, "image.alias.whole.consume", result)
}

type AliasCells<'a> = (&'a mut Entry, BTreeSet<(u32, u32)>);

#[inline(always)]
fn decide_alias_cells<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, cells: BTreeSet<(u32, u32)>,
    held: impl FnOnce() -> Option<&'a mut Entry>,
) -> Option<AliasCells<'a>> {
    if cells.is_empty() {
        return None;
    }
    match held() {
        Some(e) => rdna::decide!(P, evaluation, "image.alias.cells.applied", Some((e, cells))),
        None => None,
    }
}

#[inline(always)]
fn take_alias_cells<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, cells: BTreeSet<(u32, u32)>,
    held: impl FnOnce() -> Option<&'a mut Entry>,
) -> Option<AliasCells<'a>> {
    let result = decide_alias_cells(evaluation, cells, held);
    rdna::consume_decision!(P, evaluation, "image.alias.cells.consume", result)
}

/// Two independent guest allocations. The retained image can be from a different use of the same pool.
#[derive(Clone, Copy, Debug)]
struct StorageBounds {
    held_end: u64,
    data: (u64, u64),
    meta: Option<(u64, u64)>,
}

impl StorageBounds {
    fn clear_of(self, (lo, hi): (u64, u64)) -> bool {
        let away = |(a, b)| b <= lo || hi <= a;
        lo != 0 && lo < hi && hi != u64::MAX && away(self.data) && self.meta.is_none_or(away)
    }
}

/// Valid only during this skipped write under the live image lock.
struct SparseExclusions {
    generation: u64,
    partners: Vec<u64>,
}

type StorageRange = (u64, u64);
type StorageFailure = (&'static str, Option<StorageRange>);

/// Direct offsets answer only whether this writer can touch the other image.
/// writer_protected concerns attribution of prior CPU/alias writes. We neither
/// import bytes nor certify any writer. Compare physical offsets even across
/// different lifetimes, and reject any missing or non-direct byte.
fn storage_separate(
    writer: [Option<StorageRange>; 4], partner: [Option<StorageRange>; 3],
    generation: u64, log: &dyn sparse::feed::MapLog,
) -> Result<(), StorageFailure> {
    // The descriptor DCC may be a subrange of the held target's DCC.
    // Coalesce same-side overlaps before asking for one map snapshot.
    let mut spans: Vec<_> = writer.into_iter().flatten().map(|r| (r, 0usize))
        .chain(partner.into_iter().flatten().map(|r| (r, 1usize))).collect();
    spans.sort_unstable();
    let mut ranges = Spans::new();
    let mut sides = Vec::new();
    for ((lo, hi), side) in spans {
        if lo == 0 || hi <= lo || hi == u64::MAX || hi - lo > 256 << 20 { return Err(("invalid_guest_range", Some((lo, hi)))); }
        if let Some((_, end)) = ranges.last_mut() && lo < *end {
            if sides.last() != Some(&side) { return Err(("guest_overlap", Some((lo, hi.min(*end))))); }
            *end = (*end).max(hi);
        } else {
            ranges.push((lo, hi));
            sides.push(side);
        }
    }
    if !sides.contains(&0) || !sides.contains(&1) { return Err(("missing_range", None)); }
    let runs = log.direct_runs(generation, &ranges).ok_or(("direct_snapshot_missing", None))?;
    if runs.len() > 1024 { return Err(("direct_run_limit", None)); }
    let mut physical = Vec::with_capacity(runs.len());
    let mut runs = runs.into_iter();
    for ((mut next, end), side) in ranges.into_iter().zip(sides) {
        while next < end {
            let gap = if side == 0 { "writer_direct_gap" } else { "partner_direct_gap" };
            let run = runs.next().ok_or((gap, Some((next, end))))?;
            if run.guest > next { return Err((gap, Some((next, end.min(run.guest))))); }
            let b = run.backing;
            if run.guest != next || b.lifetime == 0 || b.len == 0 || b.len > end - next {
                return Err(("invalid_direct_run", Some((next, end))));
            }
            let hi = b.physical.checked_add(b.len).ok_or(("physical_overflow", Some((next, end))))?;
            physical.push((b.physical, hi, side));
            next += b.len;
        }
    }
    if runs.next().is_some() { return Err(("unexpected_direct_run", None)); }
    physical.sort_unstable();
    let mut high = [0; 2];
    for (lo, hi, side) in physical {
        if lo < high[1 - side] { return Err(("physical_overlap", Some((lo, hi.min(high[1 - side]))))); }
        high[side] = high[side].max(hi);
    }
    if log.generation() != generation { return Err(("map_changed", None)); }
    Ok(())
}

type OutputSpans = [Option<StorageRange>; 4];
type GroupOutput = (usize, u64, OutputSpans);

/// Match the register-only writer census, which conservatively includes every
/// enabled slot even when the pixel shader's export mask omits one.
fn skipped_draw_color_output(regs: &Regs) -> Result<Option<GroupOutput>, &'static str> {
    if [0x28808, 0x28BE0, 0x28238, 0x2823C, 0x28714, 0x28800, 0x2800C]
        .into_iter().any(|addr| !regs.proven_addr(addr))
    { return Err("unproven_color_selector"); }
    if targets::cb_mode(regs) != 1 || targets::ctx(regs, 0x28BE0) & 7 != 0 {
        return Err("color_mode_or_msaa");
    }
    let selected = targets::ColorSelect::of(regs, 0xff);
    let mut slots = (0..8).filter(|&slot| selected.mask(slot) != 0);
    let slot = slots.next().ok_or("missing_color_output")?;
    if slots.next().is_some() { return Err("multiple_color_outputs"); }
    skipped_slot_color_output(regs, slot)
}

/// The census of one selected slot of a skipped draw, whatever its other slots: what the colour route (`alias_refused_color_target`)
/// books for that slot. A draw with several outputs books each slot alone, so its census is this, not `multiple_color_outputs`.
fn skipped_slot_color_output(regs: &Regs, slot: usize) -> Result<Option<GroupOutput>, &'static str> {
    if [0x28808, 0x28BE0, 0x28238, 0x2823C, 0x28714, 0x28800, 0x2800C]
        .into_iter().any(|addr| !regs.proven_addr(addr))
    { return Err("unproven_color_selector"); }
    if targets::cb_mode(regs) != 1 || targets::ctx(regs, 0x28BE0) & 7 != 0 {
        return Err("color_mode_or_msaa");
    }
    if slot >= 8 || targets::ColorSelect::of(regs, 0xff).mask(slot) == 0 { return Err("missing_color_output"); }
    let i = slot as u32;
    skipped_color_plane_registers(regs, i)?;
    // Selection alone does not bind a target. Match draw's skipped-write
    // census only after the selector and the selected plane registers are
    // proven. A bad or unavailable descriptor is still an unknown write.
    let spec = match color_target_spec(regs, i) {
        Ok(spec) => spec,
        Err(name::TARGET_UNBOUND) => return Ok(None),
        Err(why) => return Err(why),
    };
    Ok(Some((slot, spec.base, skipped_color_planes(regs, i, &spec)?)))
}

fn skipped_color_plane_registers(regs: &Regs, i: u32) -> Result<(), &'static str> {
    let info_addr = color_info_addr(i);
    let info = targets::ctx(regs, info_addr);
    if color_view_inputs(i).into_iter().chain([info_addr, 0x28C74 + 0x3C * i, 0x28EC0 + 4 * i])
        .any(|addr| !regs.proven_addr(addr))
        || info & (1 << 28) != 0 && color_dcc_inputs(i).into_iter().any(|addr| !regs.proven_addr(addr))
        || info & (3 << 13) != 0 && [0x28C7C + 0x3C * i, 0x28E60 + 4 * i].into_iter().any(|addr| !regs.proven_addr(addr))
        || info & (1 << 14) != 0 && [0x28C84 + 0x3C * i, 0x28E80 + 4 * i].into_iter().any(|addr| !regs.proven_addr(addr))
    { return Err("unproven_color_plane_register"); }
    Ok(())
}

fn skipped_color_planes(regs: &Regs, i: u32, spec: &TargetSpec) -> Result<OutputSpans, &'static str> {
    if spec.samples != 1 || spec.form != ColorForm::Plain { return Err("color_target_shape"); }
    let bytes = target_bytes(spec, false)?;
    let end = bytes.base.checked_add(bytes.len).ok_or("color_target_extent")?;
    let [cmask, fmask] = color_aux_write_void(regs, i);
    let spans = [Some((bytes.base, end)), color_meta_write_void(regs, i), cmask, fmask];
    if spans.iter().flatten().any(|&(lo, hi)| lo == 0 || lo >= hi || hi == u64::MAX) {
        return Err("unbounded_color_plane");
    }
    Ok(spans)
}

fn draw_color_separate(
    target: OutputSpans, extra: OutputSpans, partner: [Option<StorageRange>; 3],
    generation: u64, log: &dyn sparse::feed::MapLog,
) -> bool {
    storage_separate(target, partner, generation, log).is_ok()
        && (extra[1..].iter().flatten().all(|span| target.contains(&Some(*span)))
            || storage_separate(extra, partner, generation, log).is_ok())
}

#[derive(Default)]
struct StorageGroupProbe {
    slot: Option<usize>,
    failure: Option<StorageFailure>,
    writer_spans: Option<OutputSpans>,
    partner_spans: [Option<StorageRange>; 3],
}

impl StorageGroupProbe {
    fn note(&mut self, slot: usize, failure: StorageFailure, writer: OutputSpans, partner: [Option<StorageRange>; 3]) {
        *self = Self { slot: Some(slot), failure: Some(failure), writer_spans: Some(writer), partner_spans: partner };
    }
}

/// A strict, single-slice storage view. Use the full padded mip chain and DCC
/// allocation as bounds even when the view selects just one of its levels.
fn group_descriptor(t: &Tsharp) -> Result<(StorageRange, Option<StorageRange>), &'static str> {
    if t.ty != 9 || t.base_level > t.last_level || t.last_level > t.max_mip
        || t.base_array != 0 || t.depth != 1 || t.sw_mode == 0
        || is_unbound(&t.raw) || is_unbound_base(t.base) || is_null_stand_in(t.base)
    { return Err("descriptor_shape"); }
    let spec = texture_spec_view(&t.raw, false, ImageUses::default(), true)?;
    let layout = spec.layout.as_ref().map_err(|_| "layout")?;
    let block = 1u64.checked_shl(layout.block_log2).ok_or("block")?;
    let bytes = texture_write_bytes(&t.raw)?;
    // The normal view decode can clamp a malformed mip range. Excluding a
    // partner requires the declared chain itself to have a proven extent.
    // The storage decoder binds BASE_LEVEL even when the original descriptor
    // names a range. Check the decoded view without shrinking either allocation.
    let storage = Tsharp { last_level: t.base_level, ..*t };
    if spec.t != storage || spec.levels != t.max_mip + 1 || (spec.view_levels, spec.layers, spec.samples) != (1, 1, 1)
        || layout.mips.len() != spec.levels as usize
        || t.base == 0 || t.base % block != 0 || bytes.base != t.base || bytes.len != layout.slice_size || bytes.len == 0
    { return Err("descriptor_span"); }
    let data = (t.base, t.base.checked_add(bytes.len).ok_or("data_overflow")?);
    let dcc = if spec.dcc {
        let (base, size) = texture_dcc_meta(&spec)?;
        let end = base.checked_add(size).ok_or("dcc_overflow")?;
        if base == 0 || size == 0 || base % 4096 != 0 || (base < data.1 && data.0 < end) { return Err("dcc_span"); }
        Some((base, end))
    } else { None };
    Ok((data, dcc))
}

fn group_separate(outputs: &[GroupOutput], partner: [Option<StorageRange>; 3],
    generation: u64, log: &dyn sparse::feed::MapLog, probe: Option<&mut StorageGroupProbe>,
) -> Result<(), &'static str> {
    if !(2..=4).contains(&outputs.len()) || partner[0].is_none() { return Err("incomplete"); }
    for &(slot, _, spans) in outputs {
        let result = if spans[0].is_some() {
            storage_separate(spans, partner, generation, log)
        } else {
            Err(("missing_output_data", None))
        };
        if let Err(error) = result {
            if let Some(probe) = probe { probe.note(slot, error, spans, partner); }
            return Err("overlap_or_unmapped");
        }
    }
    Ok(())
}

/// A mask bit alone means at least one tile. Require the entire published
/// binding, including tails and opaque metadata. Bound work on skipped writes.
fn storage_bound(e: &Entry, base: u64, rec: &sparse::make::SparseRecord) -> bool {
    storage_bound_chain(e, base, rec, 1).is_some()
}

fn storage_bound_chain(e: &Entry, base: u64, rec: &sparse::make::SparseRecord, levels: u32) -> Option<StorageRange> {
    let layout = e.layout.as_ref().ok()?;
    let held_end = base.checked_add(layout.slice_size)?;
    if !(1..=16).contains(&levels) || (e.levels, e.layers, e.samples) != (levels, 1, 1)
        || e.image == vk::Image::null() || (rec.image, rec.layers, rec.levels) != (e.image, 1, levels)
        || rec.compressed || rec.stencil.is_some() || rec.extra.stencil.is_some()
        || e.stencil.is_some() || e.depth_layout.is_some() || layout.mips.len() != levels as usize
        || layout.thick.is_some() || layout.msaa.is_some() || layout.repack
        || rec.geom.len() != levels as usize || (rec.geom[0].texel_w, rec.geom[0].texel_h, rec.geom[0].depth) != (e.width, e.height, 1)
        || rec.block_mode != sparse::units::block_mode(layout, &rec.fs)
        || rec.units.is_empty() || rec.units.len() > 4096 || !rec.mask.resident(0, 0)
        || layout.slice_size == 0 || layout.slice_size > 256 << 20 || e.slice != Some(layout.slice_size)
        || e.range != Some((base, layout.slice_size))
    { return None; }
    if levels > 1 {
        storage_chain_cells(e, base, layout, rec)?;
    }
    let expected = sparse::units::units_of_planes(layout, base, 1, levels, &[], &rec.fs, None, rec.extra.meta.as_ref()).ok()?;
    (expected == rec.units && rec.units.iter().all(|&(part, _)| rec.place(part).is_some_and(|p| p.bytes() > 0)))
        .then_some((base, held_end))
}

/// Use the held image's padded mip bytes and device extents. Guest tail mips
/// may share the first block, but no other overlap or gap proves a whole slice.
fn storage_chain_cells(e: &Entry, base: u64, layout: &NativeLayout, rec: &sparse::make::SparseRecord) -> Option<()> {
    let block = 1u64.checked_shl(layout.block_log2)?;
    if layout.linear || layout.sw != e.sw_mode || base % block != 0 || e.width == 0 || e.height == 0 || e.depth != 1 {
        return None;
    }
    let mut next = layout.slice_size;
    for (level, (mip, geom)) in layout.mips.iter().zip(&rec.geom).enumerate() {
        let level = level as u32;
        let [w, h, d] = sparse::bindcheck::level_extent([e.width, e.height, 1], level);
        if (geom.texel_w, geom.texel_h, geom.depth, geom.width, geom.height) != (w, h, d, w, h)
            || (mip.texel_w, mip.texel_h, mip.width, mip.height) != (w, h, w, h)
            || !rec.mask.resident(0, level)
        { return None; }
        let (offset, bytes) = sparse::units::level_range(layout, level)?;
        let end = offset.checked_add(bytes)?;
        if bytes == 0 || end > layout.slice_size
            || (end != next && !(mip.tail.is_some() && offset == 0 && next == 0))
            || e.cell_span(level, 0) != Some((base.checked_add(offset)?, base.checked_add(end)?))
        { return None; }
        next = offset;
    }
    (next == 0).then_some(())
}

impl<D: ImageDiagnostics> NativeImages<D> {
    fn smaller_storage(&self, t: &Tsharp) -> Option<(StorageBounds, Option<SparseExclusions>)> {
        let held = self.active.surfaces.get(&t.base)?;
        if t.ty != 9 || t.base_level | t.last_level | t.max_mip | t.base_array != 0 || t.depth != 1
            || self.canon(t.base) != t.base || !self.aliases.overlap.contains_key(&t.base)
            || held.aspect != vk::ImageAspectFlags::COLOR || held.volume || held.dense.is_some()
            || !held.device_value.is_empty() || (held.levels, held.layers, held.samples) != (1, 1, 1)
            || held.sw_mode != t.sw_mode || t.sw_mode == 0 || t.width > held.width || t.height > held.height
            || (held.width, held.height) == (t.width, t.height) {
            return None;
        }
        let partners = self.aliases.overlap.get(&t.base)?;
        if held.sparse.is_some() {
            let ledger = &self.contents.ledger;
            if !self.retirement.live_retire || !self.sparse.attached() || !partners.iter().any(|&b| {
                let key = (b, 0, 0);
                ledger.recorded.contains(&key) && !ledger.refused.contains(&key) && ledger.cover_full(&key)
            }) { return None; }
        }
        // The strict storage decode and the same one-slice tiled extent used by texture_write_span.
        let spec = texture_spec_view(&t.raw, false, ImageUses::default(), true).ok()?;
        let layout = spec.layout.as_ref().ok()?;
        let block = 1u64.checked_shl(layout.block_log2)?;
        let len = layout.slice_size;
        let old = held.layout.as_ref().ok()?.slice_size;
        if spec.t != *t || spec.format != held.format || (spec.levels, spec.layers, spec.samples) != (1, 1, 1)
            || t.base % block != 0 || len == 0 || len >= old || held.range != Some((t.base, old))
            || held.cell_span(0, 0) != Some((t.base, t.base.checked_add(old)?)) {
            return None;
        }
        let data = (t.base, t.base.checked_add(len)?);
        let meta = if spec.dcc {
            let (base, size) = texture_dcc_meta(&spec).ok()?;
            let end = base.checked_add(size)?;
            if size == 0 || base % 4096 != 0 || (base < data.1 && data.0 < end) { return None; }
            Some((base, end))
        } else { None };
        let bound = StorageBounds { held_end: t.base.checked_add(old)?, data, meta };
        let Some(id) = held.sparse else {
            return partners.iter().any(|&b| self.storage_misses(bound, b, false)).then_some((bound, None));
        };
        let owner_meta = self.meta_span(t.base, held);
        if held.compressed() && owner_meta.is_none() { return None; }
        let writer = [Some(data), meta, owner_meta, self.aliases.color_meta.get(&t.base).copied()];
        let proof = self.sparse_exclusions(t.base, held, id, bound, |p, generation, log| {
            storage_separate(writer, p, generation, log).is_ok()
        })?;
        Some((bound, Some(proof)))
    }

    fn sparse_exclusions(
        &self, base: u64, held: &Entry, id: sparse::SparseId, bound: StorageBounds,
        separate: impl Fn([Option<StorageRange>; 3], u64, &dyn sparse::feed::MapLog) -> bool,
    ) -> Option<SparseExclusions> {
        // Poll and pending-work publication both take the image lock before the feed lock.
        let partners = self.aliases.overlap.get(&base)?;
        if !partners.iter().any(|&b| self.storage_misses(bound, b, true)) { return None; }
        let pending = self.sparse.pending.as_ref()?;
        let lane = self.sparse.lane.as_ref()?;
        let log = &sparse::feed::KernelLog;
        let generation = sparse::feed::MapLog::generation(log);
        if pending.waiting() || lane.with(|feed, binder| binder.is_none() || feed.image_count() < 2 || feed.gate().moved(log))
            || !storage_bound(held, base, self.sparse.record(id)?) { return None; }
        let kept = self.separate_sparse_partners(partners, held, bound, generation, log, separate);
        if kept.is_empty() || pending.waiting() || sparse::feed::MapLog::generation(log) != generation { return None; }
        Some(SparseExclusions { generation, partners: kept })
    }

    fn separate_sparse_partners(
        &self, partners: &[u64], held: &Entry, bound: StorageBounds, generation: u64, log: &dyn sparse::feed::MapLog,
        separate: impl Fn([Option<StorageRange>; 3], u64, &dyn sparse::feed::MapLog) -> bool,
    ) -> Vec<u64> {
        let mut kept = Vec::new();
        for &b in partners.iter().filter(|&&b| self.storage_misses(bound, b, true)).take(8) {
            let p = &self.active.surfaces[&b];
            if p.image == held.image || self.canon(b) != b
                || !p.sparse.and_then(|id| self.sparse.record(id)).is_some_and(|r| storage_bound(p, b, r))
            { continue; }
            let partner = [p.cell_span(0, 0), self.meta_span(b, p), self.aliases.color_meta.get(&b).copied()];
            if partner[0].is_some() && separate(partner, generation, log) {
                kept.push(b);
            }
        }
        kept
    }

    fn storage_misses(&self, bounds: StorageBounds, b: u64, sparse: bool) -> bool {
        let Some(p) = self.active.surfaces.get(&b) else { return false };
        let key = (b, 0, 0);
        let ledger = &self.contents.ledger;
        if !ledger.recorded.contains(&key) || ledger.refused.contains(&key) || !ledger.cover_full(&key) { return false; }
        // No partial cell exceptions. Keep the old marks for complex backing or uncertain compression state.
        if p.aspect != vk::ImageAspectFlags::COLOR || p.volume || (p.levels, p.layers, p.samples) != (1, 1, 1) || p.sparse.is_some() != sparse
            || p.dense.is_some() || p.stencil.is_some() || p.depth_layout.is_some() || p.layout.is_err()
            || p.slice.is_none_or(|n| n == 0) || !p.device_value.is_empty() {
            return false;
        }
        let Some((lo, len)) = p.range else { return false };
        if lo != b || p.slice != Some(len) || !lo.checked_add(len).is_some_and(|hi| bounds.clear_of((lo, hi))) { return false; }
        let meta = self.meta_span(b, p);
        (!p.compressed() || meta.is_some()) && meta.is_none_or(|m| bounds.clear_of(m))
            && self.aliases.color_meta.get(&b).is_none_or(|&m| bounds.clear_of(m))
    }

    /// Rebuild every output under this call's image lock. Do not reuse any
    /// Entry or exclusions from a previous owner's refusal.
    fn group_ranges(&self, owner: &Tsharp, group: &issue::seam::SkippedStorageGroup)
        -> Result<Vec<GroupOutput>, (&'static str, Option<usize>)>
    {
        if let Some(why) = group.veto { return Err((why, None)); }
        if !(2..=4).contains(&group.outputs.len()) || !group.outputs.iter().any(|(_, raw)| raw.as_ref() == Some(&owner.raw)) {
            return Err(("incomplete", None));
        }
        let color = self.active.surfaces.get(&owner.base).ok_or(("owner_absent", None))?;
        if color.aspect != vk::ImageAspectFlags::COLOR { return Err(("owner_aspect", None)); }
        let mut outputs = Vec::with_capacity(group.outputs.len());
        for &(slot, raw) in &group.outputs {
            let at_slot = |why| (why, Some(slot));
            let t = Tsharp::decode(&raw.ok_or_else(|| at_slot("missing_descriptor"))?);
            let (mut data, dcc) = group_descriptor(&t).map_err(at_slot)?;
            if self.canon(t.base) != t.base || outputs.iter().any(|&(_, base, _)| base == t.base) {
                return Err(at_slot("ambiguous_owner"));
            }
            // meta_span for COLOR looks up the last bound DCC by base. Keep
            // this lookup even for an unheld output, just like alias metadata.
            let held_meta = self.meta_span(t.base, color);
            let held = self.active.surfaces.get(&t.base);
            // A parked sibling may have a different layout and no current
            // binding proof. Its presence vetoes the group's exclusion.
            if t.base != owner.base && self.contents.parked.get(&t.base).is_some_and(|v| !v.is_empty()) {
                return Err(at_slot("parked_output"));
            }
            if let Some(e) = held {
                if e.aspect != vk::ImageAspectFlags::COLOR || e.volume || e.dense.is_some() || !e.device_value.is_empty()
                { return Err(at_slot("output_backing_shape")); }
                if !(1..=16).contains(&e.levels) || (e.layers, e.samples) != (1, 1) {
                    return Err(at_slot("output_backing_subresources"));
                }
                if e.compressed() && held_meta.is_none() {
                    return Err(at_slot("output_missing_bound_dcc"));
                }
                let rec = e.sparse.and_then(|id| self.sparse.record(id)).ok_or_else(|| at_slot("output_missing_sparse_record"))?;
                let actual = storage_bound_chain(e, t.base, rec, e.levels)
                    .ok_or_else(|| at_slot("output_inexact_sparse_binding"))?;
                if e.levels > 1 {
                    // The last metadata span is keyed by base. An unrelated
                    // shape's span cannot certify this held compressed chain.
                    if e.compressed() && (actual != data || held_meta != dcc
                        || (e.width, e.height, e.levels, e.sw_mode) != (t.width, t.height, t.max_mip + 1, t.sw_mode)
                        || !vkformat::resolve(t.format).is_ok_and(|f| f.format == e.format))
                    { return Err(at_slot("output_inexact_bound_dcc")); }
                    // Both allocations start at t.base. Include any bytes the
                    // complete held chain adds to the descriptor's allocation.
                    data.1 = data.1.max(actual.1);
                }
            }
            outputs.push((slot, t.base, [Some(data), dcc, held_meta, self.aliases.color_meta.get(&t.base).copied()]));
        }
        Ok(outputs)
    }

    fn group_bounds(&self, t: &Tsharp, group: &issue::seam::SkippedStorageGroup,
        probe_partner: Option<u64>, probe: &mut StorageGroupProbe,
    ) -> Result<(StorageBounds, SparseExclusions), &'static str>
    {
        if let Some(why) = group.veto { return Err(why); }
        let log = &sparse::feed::KernelLog;
        if !self.retirement.live_retire || sparse::feed::MapLog::generation(log) != group.generation { return Err("map_changed"); }
        let pending = self.sparse.pending.as_ref().ok_or("no_feed")?;
        if pending.waiting() { return Err("pending"); }
        // The owner's normal sparse proof already requires complete binding,
        // current feed, a smaller view and recorded, full, unrefused partners.
        let Some((bound, Some(mut proof))) = self.smaller_storage(t) else { return Err("owner_or_partner"); };
        if proof.generation != group.generation { return Err("map_changed"); }
        let outputs = self.group_ranges(t, group).map_err(|(why, slot)| {
            probe.slot = slot;
            why
        })?;
        proof.partners.retain(|&b| {
            let p = &self.active.surfaces[&b];
            let partner = [p.cell_span(0, 0), self.meta_span(b, p), self.aliases.color_meta.get(&b).copied()];
            let selected = probe_partner == Some(b);
            if let Some(&(slot, _, spans)) = outputs.iter().find(|&&(_, base, _)| {
                base == b || self.active.surfaces.get(&base).is_some_and(|e| e.image == p.image)
            }) {
                if selected { probe.note(slot, ("shared_output_image", None), spans, partner); }
                return false;
            }
            group_separate(&outputs, partner, group.generation, log, selected.then_some(&mut *probe)).is_ok()
        });
        if proof.partners.is_empty() { return Err("group_overlap_or_unmapped"); }
        if pending.waiting() || sparse::feed::MapLog::generation(log) != group.generation { return Err("map_changed"); }
        Ok((bound, proof))
    }

    pub(in crate::gpu::native_frame::images) fn alias_refused_group(
        &mut self, t: &Tsharp, extent: Extent, group: &issue::seam::SkippedStorageGroup,
    ) {
        static REPORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let probe_partner = if self.retirement.live_retire {
            self.aliases.overlap.get(&t.base).and_then(|partners| {
                partners.iter().copied().find(|&b| crate::gpu::native_frame::draw::attachment_probe(b, &REPORTS))
            })
        } else { None };
        let mut probe = StorageGroupProbe::default();
        let result = self.group_bounds(t, group, probe_partner, &mut probe);
        if let Some(b) = probe_partner {
            let reason = match &result {
                Ok((_, proof)) if proof.partners.contains(&b) => "candidate",
                Ok(_) => "partner_excluded",
                Err(why) => *why,
            };
            crate::info!("NFRAME LIVE attachment_probe storage_group cmd={} writer={:#x} partner={b:#x} decision={reason} generation={}->{} slots_raw={:x?} failed_slot={:?} backing_failure={:x?} writer_data_dcc_bound_alias={:x?} partner_data_bound_alias={:x?}",
                compute::cmd_name(self.contents.ledger.cmd), t.base, group.generation,
                crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire), group.outputs,
                probe.slot, probe.failure, probe.writer_spans, probe.partner_spans);
        }
        let bounds = result.ok().map(|(bound, proof)| (bound, Some(proof)));
        let path = if bounds.is_some() { "direct_storage" } else { "direct" };
        self.alias_write_unrun(t.base, extent, path, bounds);
    }

    pub(in crate::gpu::native_frame::images) fn alias_refused_storage(&mut self, t: &Tsharp, extent: Extent) {
        let bounds = self.smaller_storage(t);
        self.alias_write_unrun(t.base, extent, "direct_storage", bounds);
    }

    /// A skipped or refused command would have written `extent` of the surface at `base`: its partners are marked as by any write,
    /// and the bytes it reached are nobody's the engine proves (`Home::Unknown`, homes.rs). The writer's image never received them,
    /// so the homes table never names its cell for them (a refill would otherwise copy the image's older texels over the skipped bytes).
    pub(in crate::gpu::native_frame::images) fn alias_refused_extent(&mut self, base: u64, extent: Extent) {
        self.alias_write_unrun(base, extent, "direct", None);
    }

    fn alias_write_unrun(&mut self, base: u64, extent: Extent, path: &'static str,
        bounds: Option<(StorageBounds, Option<SparseExclusions>)>,
    ) {
        self.alias_write_by(base, extent, false, false, path, bounds, true);
    }

    /// Keep a sparse partner only with independent proof it misses every plane
    /// of the skipped color write. The caller still refuses the target itself.
    pub(in crate::gpu::native_frame::images) fn alias_refused_color_target(
        &mut self, spec: &TargetSpec, regs: &Regs, slot: u32,
    ) {
        let extent = Some((spec.mip, spec.mip, spec.store_layers()));
        let bounds = self.skipped_color_bounds(spec, regs, slot).map(|(bound, proof)| (bound, Some(proof)));
        if bounds.is_none() { self.trace_refused_outputs(spec.base, regs, "color", "no_color_exclusion", Some(slot)); }
        let path = if bounds.is_some() { "direct_color" } else { "direct" };
        self.alias_write_unrun(spec.base, extent, path, bounds);
    }

    fn skipped_color_bounds(&self, spec: &TargetSpec, regs: &Regs, slot: u32) -> Option<(StorageBounds, SparseExclusions)> {
        let base = spec.base;
        if !self.retirement.live_retire || !self.sparse.attached() || self.canon(base) != base
            || !self.aliases.overlap.contains_key(&base)
        { return None; }
        let held = self.active.surfaces.get(&base)?;
        let id = held.sparse?;
        let (bound, target, extra) = self.skipped_color_spans(spec, regs, slot, held)?;
        let proof = self.sparse_exclusions(base, held, id, bound, |p, generation, log| {
            draw_color_separate(target, extra, p, generation, log)
        })?;
        Some((bound, proof))
    }

    fn skipped_color_spans(
        &self, spec: &TargetSpec, regs: &Regs, slot: u32, held: &Entry,
    ) -> Option<(StorageBounds, OutputSpans, OutputSpans)> {
        if held.aspect != vk::ImageAspectFlags::COLOR || held.volume || held.dense.is_some()
            || !held.device_value.is_empty() || (held.levels, held.layers, held.samples) != (1, 1, 1)
            || (spec.levels, spec.layers, spec.samples, spec.mip, spec.slice, spec.slice_count) != (1, 1, 1, 0, 0, 1)
            || spec.format != held.format || spec.sw_mode != held.sw_mode || spec.sw_mode == 0
            || spec.width > held.width || spec.height > held.height
            || (spec.width, spec.height) == (held.width, held.height)
            || !regs.proven_addr(0x28808) || !regs.proven_addr(0x28BE0)
            || targets::cb_mode(regs) != 1 || targets::ctx(regs, 0x28BE0) & 7 != 0
        { return None; }
        let layout = held.layout.as_ref().ok()?;
        let held_end = spec.base.checked_add(layout.slice_size)?;
        if held.range != Some((spec.base, layout.slice_size))
            || held.cell_span(0, 0) != Some((spec.base, held_end))
        { return None; }
        skipped_color_plane_registers(regs, slot).ok()?;
        let target = skipped_color_planes(regs, slot, spec).ok()?;
        let data = target[0]?;
        if data.0 != spec.base || data.1 >= held_end { return None; }
        let owner_meta = self.meta_span(spec.base, held);
        if held.compressed() && owner_meta.is_none() { return None; }
        let bound = StorageBounds { held_end, data, meta: target[1] };
        let extra = [Some(data), owner_meta, self.aliases.color_meta.get(&spec.base).copied(), None];
        Some((bound, target, extra))
    }

    /// Prove all outputs of the skipped draw against each retained partner at
    /// the same sparse map generation. Color writes are still booked normally.
    pub(in crate::gpu::native_frame::images) fn alias_refused_storage_with_colors(
        &mut self, t: &Tsharp, extent: Extent, regs: &Regs,
    ) {
        let result = self.draw_storage_color_bounds(t, regs);
        if let Err(why) = result.as_ref() {
            self.trace_refused_outputs(t.base, regs, "storage_color", why, None);
        }
        if let Ok((bound, proof)) = result {
            self.alias_write_unrun(t.base, extent, "direct_storage", Some((bound, Some(proof))));
        } else {
            self.alias_refused_extent(t.base, extent);
        }
    }

    /// `slot`: the colour route books that slot alone (its census), the storage route every colour output of the draw.
    fn trace_refused_outputs(&self, base: u64, regs: &Regs, route: &'static str, why: &'static str, slot: Option<u32>) {
        if !self.retirement.live_retire { return; }
        static REPORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let Some(partner) = self.aliases.overlap.get(&base).and_then(|list| list.iter().copied().find(|&p|
            self.contents.ledger.cover_full(&(p, 0, 0)) && crate::gpu::native_frame::draw::attachment_probe(p, &REPORTS)))
        else { return };
        let target = match slot {
            Some(slot) => skipped_slot_color_output(regs, slot as usize),
            None => skipped_draw_color_output(regs),
        };
        let shape = target.as_ref().ok().and_then(Option::as_ref).map(|(_, addr, _)| {
            let held = self.active.surfaces.get(addr).map(|e|
                (e.width, e.height, e.levels, e.layers, e.samples, e.aspect.as_raw(), e.range, e.sparse, e.dense.is_some(), e.device_value.len()));
            (self.canon(*addr), self.contents.parked.get(addr).map_or(0, |p| p.len()), held)
        });
        crate::info!("NFRAME LIVE attachment_probe skipped_outputs cmd={} route={route} writer={base:#x} partner={partner:#x} reason={why} slot={slot:?} color={target:x?} held={shape:x?} pending={:?} generation={}",
            compute::cmd_name(self.contents.ledger.cmd), self.sparse.pending.as_ref().map(|p| p.waiting()),
            crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire));
    }

    // A skipped mixed draw and a skipped colour-only draw must describe the same
    // traffic for the same small view. Retain both chains of metadata even when
    // the registered data view is strictly shorter than the held allocation.
    fn draw_color_footprint(&self, target: u64, slot: u32, regs: &Regs, mut planes: OutputSpans,
        held: &Entry, held_end: u64) -> Result<(OutputSpans, OutputSpans), &'static str>
    {
        let (lo, descriptor_end) = planes[0].ok_or("color_data_missing")?;
        if lo != target { return Err("color_base_changed"); }
        if descriptor_end < held_end && self.aliases.overlap.contains_key(&target) {
            let spec = color_target_spec(regs, slot)?;
            if spec.base == target && let Some((bound, actual, extra)) = self.skipped_color_spans(&spec, regs, slot, held)
                && bound.held_end == held_end && actual == planes
            {
                return Ok((actual, extra));
            }
        }
        let meta = self.meta_span(target, held);
        if held.compressed() && meta.is_none() { return Err("color_meta_unknown"); }
        planes[0] = Some((lo, descriptor_end.max(held_end)));
        let extra = [planes[0], meta, self.aliases.color_meta.get(&target).copied(), None];
        Ok((planes, extra))
    }

    fn draw_storage_color_bounds(&self, t: &Tsharp, regs: &Regs) -> Result<(StorageBounds, SparseExclusions), &'static str> {
        let (bound, Some(mut proof)) = self.smaller_storage(t).ok_or("storage_bound")? else { return Err("storage_not_sparse") };
        let Some((slot, target, planes)) = skipped_draw_color_output(regs)? else {
            // No colour writer. The verified storage view, its metadata and
            // every retained partner already passed smaller_storage above.
            return Ok((bound, proof));
        };
        if self.canon(target) != target { return Err("color_canonical_alias"); }
        if self.contents.parked.get(&target).is_some_and(|rows| !rows.is_empty()) { return Err("color_parked"); }
        let color = self.active.surfaces.get(&target);
        let (target_spans, extra) = if let Some(e) = color {
            if e.aspect != vk::ImageAspectFlags::COLOR || e.volume || e.dense.is_some()
                || !e.device_value.is_empty() { return Err("color_held_shape"); }
            let rec = self.sparse.record(e.sparse.ok_or("color_not_sparse")?).ok_or("color_missing_record")?;
            let (_, end) = storage_bound_chain(e, target, rec, e.levels).ok_or("color_binding")?;
            self.draw_color_footprint(target, slot as u32, regs, planes, e, end)?
        } else {
            let owner = &self.active.surfaces[&t.base];
            (planes, [planes[0], self.meta_span(target, owner), self.aliases.color_meta.get(&target).copied(), None])
        };
        let pending = self.sparse.pending.as_ref().ok_or("pending_missing")?;
        let log = &sparse::feed::KernelLog;
        let generation = proof.generation;
        let mut failure = "target_alias";
        proof.partners.retain(|&b| {
            let p = &self.active.surfaces[&b];
            if b == target || color.is_some_and(|e| e.image == p.image) { return false; }
            let partner = [p.cell_span(0, 0), self.meta_span(b, p), self.aliases.color_meta.get(&b).copied()];
            failure = "color_plane_overlap_or_missing";
            draw_color_separate(target_spans, extra, partner, generation, log)
        });
        if proof.partners.is_empty() { return Err(failure); }
        if pending.waiting() || sparse::feed::MapLog::generation(log) != generation { return Err("color_map_changed"); }
        Ok((bound, proof))
    }

    /// A write (recorded, or one a refused or skipped command would have made) of the surface at `base`, of `extent`: the bytes it
    /// reached are no longer those of the surfaces that share them at another base. Those subresources' contents are unproven
    /// until a write of their own is recorded, and what was recorded to them before no longer proves them. The one native rule
    /// for memory seen through several images (Vulkan, Memory Aliasing: a write through one alias leaves the other's
    /// contents undefined unless both are the identical image), applied to the subresources the write reached. The extent
    /// of a stencil plane's write, of a write that names no level and of any surface whose layout does not give its
    /// bytes is unknown: the whole partner image, as before. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn alias_write_extent(&mut self, base: u64, extent: Extent) {
        self.alias_write(base, extent, false, false, None);
    }

    /// A write of the surface at `base` that was recorded (a draw, clear, copy or dispatch that ran): the bytes it reached are in the
    /// surface's image, so a partner over them is owed them (`alias_handoff`, `images/alias/handoff.rs`) where the PC way gives them, and
    /// keeps today's mark where it does not. Cost: see the module text; per partner of a distinct write a few comparisons and one
    /// record insert.
    pub(in crate::gpu::native_frame::images) fn alias_wrote(&mut self, base: u64, extent: Extent) {
        self.alias_write(base, extent, true, true, None);
    }

    /// A write of the surface at `base` that ran and wrote only part of the cells it names (a rectangle, a store of unproven extent, a
    /// surface-wide write whose cells are not told apart): ALIAS-11. A partner is owed the cells whole when each of those cells held the
    /// memory's newest bytes just before the write (`writer_cells_hold_memory`, `images/alias/partial.rs`), because then the cell of the
    /// writer's image equals the memory after the write; any other cell keeps today's mark. Cost: `alias_wrote`'s, plus one ledger lookup
    /// and one owed lookup per cell named, only while the surface has partners.
    pub(in crate::gpu::native_frame::images) fn alias_wrote_part(&mut self, base: u64, extent: Extent) {
        self.alias_write(base, extent, true, false, None);
    }

    fn alias_write(&mut self, base: u64, extent: Extent, ran: bool, whole: bool, storage: Option<&Tsharp>) {
        let bounds = storage.and_then(|t| self.smaller_storage(t));
        let path = if storage.is_some() { "direct_storage" } else { "direct" };
        self.alias_write_bound(base, extent, ran, whole, path, bounds);
    }

    fn alias_write_bound(&mut self, base: u64, extent: Extent, ran: bool, whole: bool, path: &'static str,
        bounds: Option<(StorageBounds, Option<SparseExclusions>)>,
    ) {
        self.alias_write_by(base, extent, ran, whole, path, bounds, false);
    }

    /// `unrun`: the command was skipped or refused, so the spans it reached go to `Home::Unknown` (`put_homes`) and it is never
    /// a repeat: a skip after a recorded write of the same extent still loses those bytes, and the next recorded write puts them back.
    #[allow(clippy::too_many_arguments)]
    fn alias_write_by(&mut self, base: u64, extent: Extent, ran: bool, whole: bool, path: &'static str,
        bounds: Option<(StorageBounds, Option<SparseExclusions>)>, unrun: bool,
    ) {
        let canon = self.canon(base);
        // A write of the surface (or its refusal) ends what the engine knew of its metadata: the console may compress it again (ALIAS-12).
        self.meta_reset_image(canon);
        // A write through the depth image's stencil plane (the plane's own T# base, `canon != base`) names the plane's layers, not the depth
        // image's cells: ALIAS-09, a partner is marked by the plane's bytes of those layers (`put_homes`), not the whole image.
        let plane_layers = if canon == base { None } else { extent.map(|(_, _, layers)| layers) };
        let extent = if canon == base { extent } else { None };
        let key = (canon, if canon == base { extent } else { plane_layers.map(|l| (u32::MAX, u32::MAX, l)) });
        // A repeat is skipped only when the homes table says it is a repeat of this frame's last write with nothing put since:
        // `alias_last` outlives the frame, and the first write of a frame by the surface that wrote last in the one before
        // was skipped though the partners made since hold the save's bytes (COVERAGE mem-0016).
        // The table must still name this write over every byte it reaches (`repeat_holds`): a key alone does not see a write that put
        // nothing (its surface not held) or a new image made at the base since, and a skip then leaves the ledger's stamp without a home.
        if std::mem::replace(&mut self.aliases.alias_last, key) == key && bounds.is_none() && !unrun && self.contents.ledger.homes.is_repeat(key)
            && self.repeat_holds(canon, extent, canon != base, plane_layers)
        {
            return;
        }
        let (spans, exact) = if let Some((bound, _)) = &bounds {
            // No ownership or repeat credit for the held cell. put clears the repeat key, which lacks the
            // descriptor shape. Keep conservative parked-image, DCC and owner-debt handling below.
            let (a, b) = bound.data;
            self.contents.ledger.homes.put(a, b, Home::Unknown(hole::READ_BEFORE_WRITE), issue::arena::write_stamp());
            (vec![(a, bound.held_end)], false)
        } else {
            let result = self.put_homes(canon, extent, canon != base, plane_layers, unrun);
            // Only a write that put its spans can be repeated: one whose surface is not held put none and left no home to keep. A surface
            // whose layout gives no bytes stays a repeat (`unplaced_write` already unproved every other surface; a new image ends it).
            if unrun || result.as_ref().is_some_and(|(spans, _)| spans.is_empty()) {
                self.contents.ledger.homes.forget_last();
            } else {
                self.contents.ledger.homes.set_last(key);
            }
            let Some(placed) = result else {
                // The surface's layout gives no bytes: the write reached bytes nobody can place (COVERAGE mem-0014).
                self.unplaced_write(canon);
                return;
            };
            placed
        };
        // The bytes a writer that did not run left nobody's (`Home::Unknown` above): the held bound's data where one bounds it, else the spans put.
        let unknown: Vec<(u64, u64)> = match (&bounds, unrun) {
            (_, false) => Vec::new(),
            (Some((bound, _)), true) => vec![bound.data],
            (None, true) => spans.clone(),
        };
        self.shadow_parked_by(canon, &spans);
        self.dcc_overwritten(canon, &spans);
        // A write through the plane's own T# changes the stencil aspect by a route that proves nothing about the memory: the layers it names are `Lost`
        // (`alias/stencil_home.rs`), as the plane's reader was always refused.
        if canon != base {
            let layers = self.active.surfaces.get(&canon).map_or(0, |e| e.layers);
            self.stencil_lose_layers(canon, plane_layers.map_or(0..layers, |(first, count)| first..first.saturating_add(count.max(1))));
        }
        let Some(partners) = self.aliases.overlap.get(&canon).cloned() else { return };
        // The bytes the write reached, cell by cell, when the extent names them (a handoff gives a partner these and no others).
        let placed = ran && exact && canon == base;
        let exact = placed.then(|| spans.clone());
        let reach = self.active.surfaces.get(&canon).map_or(Reach::Unknown, |e| {
            if e.depth_layout.is_some() {
                Reach::Spans(spans)
            } else {
                e.reach(extent)
            }
        });
        // A write of this surface that reaches bytes it is owed (the refill before the write did not run): those cells keep today's mark.
        if self.refills.refill.stale.get(&canon).is_some_and(|r| !r.alias.is_empty()) {
            // A recorded write of whole cells (`exact`) overwrites every byte of them: the debts over them are simply paid.
            self.alias_own_debt(canon, &reach, exact.is_some() && whole);
        }
        // A write of part of its cells hands them over only when each held the memory's newest bytes before it (Vulkan, Memory Aliasing: the
        // writer's image is the one whose bytes the memory then holds, whole cell by whole cell).
        let exact = exact.filter(|_| whole || self.writer_cells_hold_memory(canon, extent));
        for b in partners {
            if let Some((bound, sparse)) = &bounds && self.storage_misses(*bound, b, sparse.is_some())
                && sparse.as_ref().is_none_or(|proof| proof.partners.contains(&b)
                    && crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire) == proof.generation)
            {
                static KEPT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                if self.retirement.live_retire && crate::gpu::native_frame::draw::attachment_probe(b, &KEPT) {
                    let ledger = &self.contents.ledger;
                    let p = &self.active.surfaces[&b];
                    let probe = if path == "direct_color" { "color_disjoint" } else { "storage_disjoint" };
                    crate::info!("NFRAME LIVE attachment_probe {probe} cmd={} writer={canon:#x} bounds={bound:x?} partner={b:#x} range={:x?} meta={:x?} full={} sparse_generation={:?}",
                        crate::gpu::native_frame::compute::cmd_name(ledger.cmd), p.range, self.meta_span(b, p), ledger.cover_full(&(b, 0, 0)),
                        sparse.as_ref().map(|proof| proof.generation));
                }
                continue;
            }
            let reached = exact.as_deref().or(match &reach { Reach::Spans(s) => Some(s.as_slice()), Reach::Unknown => None });
            let mut htile_only = BTreeSet::new();
            if let Some(spans) = reached {
                self.count_htile_varying(b, spans);
                self.htile_word_owed(canon, b, spans);
                htile_only = self.htile_only_layers(b, spans);
            }
            if let Some(spans) = &exact && let Some(rest) = self.alias_handoff(canon, b, spans) {
                if !rest.is_empty() {
                    let marks = Marks::Cells(rest);
                    alias_probe::watch(self, b, &marks, canon, extent, ran, whole, "handoff_remainder");
                    self.take_from_partner(b, marks);
                }
                self.htile_owed_add(b, htile_only);
                // The stencil layers the write met keep their mark only where the aspect is owed the write's bytes (`alias/stencil_home.rs`).
                self.stencil_foreign_write(b, canon, Some(spans.as_slice()));
                continue;
            }
            // Today's mark of everything the write met, the stencil plane too: counted.
            if let Some(spans) = reached {
                self.count_stencil_kept(b, spans);
            }
            let Some(p) = self.active.surfaces.get(&b) else { continue };
            // A sparse partner keeps the cells whose resident blocks the write does not reach (`alias/resident_reach.rs`); every other
            // partner, and every cell the record cannot account for, is marked as it was.
            let marks = match &reach {
                Reach::Unknown => Marks::Whole,
                Reach::Spans(spans) => match p.cells_meeting(spans) {
                    Some(cells) => Marks::Cells(self.resident_reached(b, p, spans, cells)),
                    None => Marks::Whole,
                },
            };
            alias_probe::watch(self, b, &marks, canon, extent, ran, whole, path);
            self.invalidate_partner(b, marks, placed.then_some(canon));
            // No image holds what the unrun writer left: a debt of the partner over those bytes would refill them from older texels.
            self.forfeit_unrun_debts(Some(b), &unknown);
            self.htile_owed_add(b, htile_only);
            self.stencil_foreign_write(b, canon, reached);
        }
    }

    pub(in crate::gpu::native_frame::images) fn alias_depth_dependencies(&mut self, base: u64, layers: (u32, u32), aspects: vk::ImageAspectFlags) {
        self.alias_depth_dependencies_with(base, layers, aspects, false);
    }

    /// The DB wrote `aspects` of `layers` of the depth image at `base`. `whole`: a clear of the stencil aspect over them (every byte of the layers is the clear's).
    pub(in crate::gpu::native_frame::images) fn alias_depth_dependencies_with(&mut self, base: u64, layers: (u32, u32), aspects: vk::ImageAspectFlags, whole: bool) {
        let Some(layout) = self.active.surfaces.get(&base).and_then(|e| e.depth_layout) else { return };
        // `written_dependencies` is [the stencil plane, the HTILE words]: ALIAS-13 counts the HTILE words (index 1) a partner is met by.
        for (index, r) in layout.written_dependencies(layers, aspects).into_iter().enumerate().filter_map(|(i, r)| r.map(|r| (i, r))) {
            let end = r.base + r.len;
            // The stencil plane's newest bytes: the aspect's from now (`alias/stencil_home.rs`), a layer whose aspect is not proven to hold the memory stays refused.
            if index == 0 {
                self.stencil_db_written(base, layers, whole);
            } else {
                self.contents.ledger.homes.put(r.base, end, Home::Unknown(name::IMAGE_GUEST_DEPTH_UNSERVED), crate::gpu::native_frame::images::issue::arena::write_stamp());
            }
            self.shadow_parked(r.base, end);
            self.fills_subtract(r.base, end);
            self.refills.meta.subtract(r.base, end);
            self.refills.meta_writes.probe_note(r.base, end, "depth-dependency", None);
            self.meta_writes_note(r.base, end);
            // The DB's words (the stencil plane's bytes or the HTILE words) over a colour target's DCC words (ALIAS-08b).
            self.dcc_overwritten(base, &[(r.base, end)]);
            if let Some(partners) = self.aliases.overlap.get(&base).cloned() {
                for partner in partners {
                    if let Some(e) = self.active.surfaces.get(&partner) {
                        let marks = e.cells_meeting(&[(r.base, end)]).map_or(Marks::Whole, Marks::Cells);
                        // ALIAS-13: the bytes are the DB's compression words (a native engine does not make them, and a colour or other depth image
                        // over them is unproven by them): the mark is today's, counted. The native answer for the target is the cover proof (fixm6a1).
                        if index == 1 && !matches!(&marks, Marks::Cells(c) if c.is_empty()) {
                            self.refills.refill.alias3.htile_by_db += 1;
                        }
                        // ALIAS-09a: the stencil plane's bytes over a colour partner are owed it by the stencil aspect copy (`alias/stencil.rs`).
                        if index == 0 && self.stencil_owe(base, partner, r.base, end) {
                            continue;
                        }
                        self.take_from_partner(partner, marks);
                    }
                }
            }
        }
    }

    /// What a write that reached `marks` of the surface at `b` takes from it: the recorded rows and covers of those subresources (the whole
    /// image: of every one) no longer prove them, and a read of one is `image_contents_unproven` until a write of its own is recorded.
    pub(in crate::gpu::native_frame::images) fn take_from_partner(&mut self, b: u64, marks: Marks) {
        self.invalidate_partner(b, marks, None);
    }

    fn trace_attachment_cut(&self, key: (u64, u32, u32), placed: Option<u64>, whole: bool) {
        static REPORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if !self.retirement.live_retire || !crate::gpu::native_frame::draw::attachment_probe(key.0, &REPORTS) { return; }
        let ledger = &self.contents.ledger;
        let prior = ledger.last_color_store(key).and_then(super::ColorStore::at);
        let span = self.active.surfaces.get(&key.0).and_then(|e| e.cell_span(key.1, key.2));
        let pieces = span.map(|(a, b)| ledger.homes.pieces(a, b)).unwrap_or_default();
        crate::info!("NFRAME LIVE attachment_probe alias cmd={} cell={key:x?} whole_mark={whole} placed={placed:x?} last_alias={:x?} prior={prior:x?} recorded={} refused={} cover={:?} span={span:x?} pieces={} first={:x?}",
            crate::gpu::native_frame::compute::cmd_name(ledger.cmd), self.aliases.alias_last,
            ledger.recorded.contains(&key), ledger.refused.contains(&key), ledger.cover.get(&key), pieces.len(), &pieces[..pieces.len().min(4)]);
    }

    fn invalidate_partner(&mut self, b: u64, marks: Marks, placed_writer: Option<u64>) {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg as w;
        // A write through another alias cannot change what a non-resident layer of the partner gives: the memory is not mapped (Vulkan, a sparse
        // image's non-resident region reads "as if the resource was populated with 0"; the write is discarded), so those cells keep the device's value.
        let marks = match marks {
            Marks::Cells(cells) => match self.active.surfaces.get(&b) {
                Some(e) if !e.device_value.is_empty() => Marks::Cells(cells.into_iter().filter(|c| {
                    w::with_image_evaluation(&self.contents.ledger.diagnostics, ALIAS_RESIDENT_ROW,
                        ALIAS_RESIDENT_ROW.prerequisite, |evaluation| take_alias_resident(evaluation, &e.device_value, c.1),
                        || take_alias_resident(&mut Evaluation::<Off>::off(), &e.device_value, c.1))
                }).collect()),
                _ => Marks::Cells(cells),
            },
            whole => whole,
        };
        let cells = w::with_image_evaluation(&self.contents.ledger.diagnostics, ALIAS_WHOLE_ROW,
            ALIAS_WHOLE_ROW.prerequisite, |evaluation| take_alias_extent(evaluation, &marks),
            || take_alias_extent(&mut Evaluation::<Off>::off(), &marks));
        if let Some(cells) = cells {
            for k in cells {
                let key = (b, k.0, k.1);
                let split = placed_writer.and_then(|writer| self.split_owner_before_cut(key, writer));
                self.trace_attachment_cut(key, placed_writer, false);
                self.contents.ledger.unprove_cell(&key);
                if let Some(owner) = split {
                    self.contents.ledger.split_owners.insert(key, owner);
                    if self.contents.ledger.log_on {
                        self.contents.ledger.log_removal(b, format!("alias cut by {placed_writer:x?} level {} layer {} retained stamp {:#x} windows only", k.0, k.1, owner.1));
                    }
                }
            }
        } else {
            let rows: Vec<(u64, u32, u32)> = self.contents.ledger.recorded.range((b, 0, 0)..=(b, u32::MAX, u32::MAX)).copied().collect();
            for k in rows {
                self.trace_attachment_cut(k, placed_writer, true);
                self.contents.ledger.unprove_cell(&k);
            }
            self.contents.ledger.discard_cover(b);
        }
        self.apply_marks(b, marks);
    }

    /// A write through the surface at `canon`, whose layout gives no bytes (no range or no layer stride): it reached bytes of unknown
    /// place, so no other surface can be said to be unreached (Vulkan, "Memory Aliasing": a write through one alias leaves the contents of
    /// another undefined where they share memory). Every other surface is unproven whole, as a write of unknown extent unproves its
    /// partners. The homes table cannot place the write (counted, `WriteHomes::unplaced`); a read of one of those surfaces is then
    /// refused by the name of its own unproven contents. Cost: one pass over the store's surfaces and their rows, once per distinct
    /// write of such a surface (a repeat with nothing put since is skipped); none while no surface lacks a layout.
    fn unplaced_write(&mut self, canon: u64) {
        self.contents.ledger.homes.unplaced += 1;
        self.stencil_lose_all();
        self.contents.ledger.log_removal(canon, "homes: a write through a surface whose layout gives no bytes reached bytes of unknown place: every other surface is unproven whole (COVERAGE mem-0014; the dump counts them)".to_string());
        let others: Vec<u64> = self.active.surfaces.keys().copied().filter(|b| *b != canon).collect();
        for b in others {
            self.take_from_partner(b, Marks::Whole);
        }
    }

    /// Puts the guest bytes a write of `canon` reached into the homes table (`ledger/homes.rs`), at the next stamp of the one write
    /// clock: per (level, layer) cell where the write names its levels and layers (at most [`CELL_LIMIT`] cells), else the surface's
    /// whole range as one piece. None: the surface's layout gives no bytes (no range or layer stride), so the write has no span to
    /// put (`unplaced_write`). Returns the spans put (sorted, may touch). Cost: one map cut and insert per cell, one per write of a
    /// surface not written just before.
    fn put_homes(&mut self, canon: u64, extent: Extent, plane: bool, plane_layers: Option<(u32, u32)>, unrun: bool) -> Option<(Spans, bool)> {
        let stamp = crate::gpu::native_frame::images::issue::arena::write_stamp();
        let plan = self.home_plan(canon, extent, plane, plane_layers, unrun)?;
        let homes = &mut self.contents.ledger.homes;
        for &(a, b, home) in &plan.pieces {
            if plan.keep_padding {
                homes.put_cell(a, b, home, stamp);
            } else {
                homes.put(a, b, home, stamp);
            }
        }
        Some((plan.spans, plan.exact))
    }

    /// Whether the homes table still names the write of `canon` of `extent` the one home of every byte it would put (`home_plan`): only
    /// then does a repeat of it change no home. A write that would put nothing (its surface not held), a new image made at the base
    /// since (`link_overlaps`), or any other home over part of those bytes is no repeat, whatever the table's last key says. A surface
    /// whose layout gives no bytes has nothing to hold (`unplaced_write`). Cost: one table walk per piece, only for a candidate repeat.
    fn repeat_holds(&self, canon: u64, extent: Extent, plane: bool, plane_layers: Option<(u32, u32)>) -> bool {
        let Some(plan) = self.home_plan(canon, extent, plane, plane_layers, false) else { return true };
        let homes = &self.contents.ledger.homes;
        !plan.pieces.is_empty() && plan.pieces.iter().all(|&(a, b, home)| homes.all_of(a, b, |h| *h == home))
    }

    /// The pieces a write of `canon` of `extent` puts (`put_homes`, `repeat_holds`). Empty: the surface is not held. None: its layout
    /// gives no bytes (no range or layer stride).
    fn home_plan(&self, canon: u64, extent: Extent, plane: bool, plane_layers: Option<(u32, u32)>, unrun: bool) -> Option<HomePlan> {
        let Some(e) = self.active.surfaces.get(&canon) else { return Some(HomePlan::default()) };
        let (Some((lo, len)), Some(slice)) = (e.range, e.slice) else { return None };
        // A skipped or refused writer's bytes never reached its image: nobody the engine proves holds them (`homes_skipped_wrote`'s name).
        let home_of = |home: Home| if unrun { Home::Unknown(hole::READ_BEFORE_WRITE) } else { home };
        let mut plan = HomePlan::default();
        match extent {
            Some((l0, l1, (first, count))) if slice > 0 && l1.max(l0) < e.levels && first.saturating_add(count.max(1)) <= e.layers => {
                let (l1, last) = (l1.max(l0), first + count.max(1));
                if ((l1 - l0 + 1) as usize).saturating_mul((last - first) as usize) <= CELL_LIMIT {
                    // Ordered alias scatter can preserve padding in one-level color images.
                    // No extra history for full tiles, replay, depth, or MSAA.
                    plan.keep_padding = !unrun && self.retirement.live_retire && !plane && e.levels == 1 && e.samples == 1
                        && e.aspect == vk::ImageAspectFlags::COLOR && e.layout.as_ref().is_ok_and(|layout| {
                            !layout.linear && layout.mips.first().is_some_and(|m| m.width < m.pitch || m.height < m.padded_height
                                || layout.thick.as_ref().is_some_and(|t| t.depth < t.padded_depth))
                        });
                    plan.exact = true;
                    for y in first..last {
                        for l in l0..=l1 {
                            if let Some((a, b)) = e.cell_span(l, y) {
                                plan.pieces.push((a, b, home_of(Home::Cell { base: canon, level: l, layer: y })));
                                plan.spans.push((a, b));
                            } else {
                                plan.exact = false;
                            }
                        }
                    }
                } else {
                    // Past the cell limit the homes table gets the merged spans, not one piece a cell; the handoff still gets every cell's
                    // span (one pass over the cells, the order `cells_meeting` already pays), so a big write is exact too (ALIAS-11).
                    plan.exact = true;
                    let mut cells: Vec<(u64, u64)> = Vec::new();
                    for y in first..last {
                        for l in l0..=l1 {
                            match e.cell_span(l, y) {
                                Some(c) => cells.push(c),
                                None => plan.exact = false,
                            }
                        }
                    }
                    cells.sort_unstable();
                    for (a, b) in cells {
                        match plan.spans.last_mut() {
                            Some(last) if last.1 >= a => last.1 = last.1.max(b),
                            _ => plan.spans.push((a, b)),
                        }
                    }
                    plan.pieces = plan.spans.iter().map(|&(a, b)| (a, b, home_of(Home::Surface { base: canon }))).collect();
                }
            }
            _ => {
                // A stencil plane's write (the canon is the depth image) lies in the plane's memory; any other write that names no
                // level reached the surface's range.
                // With the layers it names, a plain or tiled stencil plane's write reaches those layers' bytes only (`PlaneLayout::layers_range`); a
                // write that names none, or layers the plane does not have, reaches the whole plane as before.
                let (a, b) = if plane {
                    let layers = plane_layers.and_then(|(first, count)| e.depth_layout?.stencil?.layers_range(first, count.max(1)));
                    layers.map(|r| (r.base, r.base + r.len)).unwrap_or_else(|| e.stencil.map_or((lo, lo + len), |(sb, sl)| (sb, sb + sl)))
                } else {
                    (lo, lo + len)
                };
                plan.pieces.push((a, b, home_of(Home::Surface { base: canon })));
                plan.spans.push((a, b));
            }
        }
        Some(plan)
    }

    /// A recorded buffer, CP, DMA or fill write of `r`: the arena is the newest home of those bytes. The hook is
    /// `ImageStore::memory_written` (images.rs; one call after R5 has merged). Cost: one map cut and insert per write.
    pub(in crate::gpu::native_frame::images) fn homes_memory_written(&mut self, r: GuestRange) {
        let stamp = crate::gpu::native_frame::images::issue::arena::write_stamp();
        self.contents.ledger.homes.put(r.base, r.base.saturating_add(r.len), Home::Arena, stamp);
        if self.refills.meta_writes.probing_dcc() && self.contents.ledger.home_trace_active() {
            self.refills.meta_writes.probe_arena_declaration(stamp, r);
        }
    }

    /// A skipped command would have written `r` (through an image's own binding or as a buffer store): nobody the engine can prove
    /// holds those bytes, and an image made over them is named by the writer that did not run (`read_before_write`). The hook is
    /// `ImageStore::skipped_wrote` (images.rs; one call after R5 has merged). Cost: as `homes_memory_written`.
    pub(in crate::gpu::native_frame::images) fn homes_skipped_wrote(&mut self, r: GuestRange) {
        // A stencil plane the skipped command would have written holds bytes nobody proves (`alias/stencil_home.rs`).
        self.stencil_lose_range(r);
        let stamp = crate::gpu::native_frame::images::issue::arena::write_stamp();
        self.contents.ledger.homes.put(r.base, r.base.saturating_add(r.len), Home::Unknown(hole::READ_BEFORE_WRITE), stamp);
        self.forfeit_unrun_debts(None, &[(r.base, r.base.saturating_add(r.len))]);
    }

    /// A writer that did not run left `unknown` nobody's (`Home::Unknown`): no image holds those bytes, so a debt over them owed from any image
    /// (`Record::alias`, which a refill pays from that image's older texels) is given up (`alias_forfeit`: the cells keep today's mark and a
    /// read is refused by their unproven contents). `only`: the one partner to look at, else every record. Debts outside `unknown` stay.
    /// Cost: one pass over the spans of the records looked at; none while nothing is owed.
    fn forfeit_unrun_debts(&mut self, only: Option<u64>, unknown: &[(u64, u64)]) {
        if unknown.is_empty() || self.refills.refill.stale.is_empty() {
            return;
        }
        let bases: Vec<u64> = match only {
            Some(b) => vec![b],
            None => self.refills.refill.stale.keys().copied().collect(),
        };
        for b in bases {
            let met = self.alias_record(b).map(|rec| debts_meeting(&rec.alias, unknown)).unwrap_or_default();
            if !met.is_empty() {
                self.alias_forfeit(b, &met);
            }
        }
    }

    /// Revoke parked ownership for the bytes a different image wrote, also at
    /// the writer's own base. A later shape switch must not be required to log
    /// the overwrite. Keep exact shadow spans for requests outside the write.
    fn shadow_parked_by(&mut self, _canon: u64, spans: &[(u64, u64)]) {
        if self.contents.parked.is_empty() || spans.is_empty() {
            return;
        }
        use ash::vk::Handle as _;
        let ledger::Contents { parked, parked_shadow, .. } = &mut self.contents;
        let mut cuts = Vec::new();
        for (b, list) in parked.iter_mut() {
            for p in list.iter_mut() {
                cuts.clear();
                for (base, len) in p.e.backing_ranges() {
                    let end = base.saturating_add(len);
                    cuts.extend(spans.iter().filter_map(|&(lo, hi)| {
                        let (lo, hi) = (lo.max(base), hi.min(end));
                        (lo < hi).then_some((lo, hi))
                    }));
                }
                if !cuts.is_empty() {
                    p.shadowed = true;
                    ledger::note_shadow(parked_shadow, (*b, p.e.image.as_raw()), &cuts);
                }
            }
        }
    }

    /// The image at `base` shares bytes another surface's write changed: the subresources of `marks` (the whole image: its
    /// contents) are unproven (a read of one is `image_contents_unproven`) until a write of their own is recorded. It is not a
    /// same-base shape change, so its own base's reshape rule still sees the image as it was.
    pub(in crate::gpu::native_frame::images) fn apply_marks(&mut self, base: u64, marks: Marks) {
        // Any mark of the partner: the HTILE words are no longer the only reason a layer is unproven (`alias/htile.rs`).
        self.aliases.htile_owed.remove(&base);
        // The layers a mark names are no longer known expanded (ALIAS-09-tiled): another surface's write reached their bytes and kept today's mark.
        match &marks {
            Marks::Whole => {
                self.stencil_meta_forget(Some(base));
                // A write of an extent nobody names reached the plane too.
                let layers = self.active.surfaces.get(&base).map_or(0, |e| e.layers);
                self.stencil_lose_layers(base, 0..layers);
            }
            Marks::Cells(cells) => self.stencil_meta_forget_layers(base, cells.iter().map(|c| c.1)),
        }
        match marks {
            Marks::Whole => self.unprove_shared(base),
            Marks::Cells(cells) => {
                if cells.is_empty() {
                    return;
                }
                let mut operands = Some((cells, &mut self.active.surfaces));
                let mut marked = None;
                if D::WHAT_IF {
                    self.contents.ledger.diagnostics.what_if(|v| {
                        if let Some(mut evaluation) = v.image_evaluation(ALIAS_CELLS_ROW, ALIAS_CELLS_ROW.prerequisite) {
                            let (cells, surfaces) = operands.take().expect("one marks consumption");
                            marked = Some(take_alias_cells(&mut evaluation, cells, || surfaces.get_mut(&base)));
                        }
                    });
                }
                let marked = marked.unwrap_or_else(|| {
                    let (cells, surfaces) = operands.expect("unobserved marks");
                    take_alias_cells(&mut Evaluation::<Off>::off(), cells, || surfaces.get_mut(&base))
                });
                if let Some((e, cells)) = marked {
                    e.alias_holes.cells.extend(cells);
                    mark_alias_pending(&self.contents.ledger.diagnostics, e);
                }
            }
        }
    }

    /// What the writers of the surface at `b` have reached so far, from its ledger rows: the spans of every (level, layer) a
    /// writer recorded or was refused, or recorded before an alias write took the row away. Unknown when an earlier frame wrote it, an earlier shape wrote its bytes, a writer
    /// is known only by its attempt (no level, no layer) or there are no rows.
    fn reached_by_rows(&self, b: u64, e: &Entry) -> Reach {
        if e.native_made || e.prior_shape_wrote {
            return Reach::Unknown;
        }
        let key = |k: &(u64, u32, u32)| (k.1, k.2);
        // The rows an alias write took away (`WriteLedger::dropped`) still say where the writer reached.
        let cells: BTreeSet<(u32, u32)> = self.contents.ledger.recorded.range((b, 0, 0)..=(b, u32::MAX, u32::MAX)).chain(self.contents.ledger.refused.range((b, 0, 0)..=(b, u32::MAX, u32::MAX))).chain(self.contents.ledger.dropped.range((b, 0, 0)..=(b, u32::MAX, u32::MAX))).map(key).collect();
        let attempted_only = self.contents.ledger.attempted.range((b, 0)..=(b, u32::MAX)).any(|(_, l)| !cells.iter().any(|c| c.0 == *l));
        if cells.is_empty() || attempted_only {
            return Reach::Unknown;
        }
        let mut spans: Vec<(u64, u64)> = Vec::with_capacity(cells.len());
        for (l, y) in cells {
            match e.cell_span(l, y) {
                Some(s) => spans.push(s),
                None => return Reach::Unknown,
            }
        }
        spans.sort_unstable();
        let mut merged: Spans = Vec::with_capacity(spans.len());
        for (s, e) in spans {
            match merged.last_mut() {
                Some(last) if last.1 >= s => last.1 = last.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        Reach::Spans(merged)
    }

    /// What the image just made at `base` (from the save, over bytes) takes from the surfaces that share its bytes and were written
    /// (`wrote`): the subresources their writers' rows reach, or the whole image where a writer's extent is not known. None:
    /// no partner was written, nothing is taken.
    pub(in crate::gpu::native_frame::images) fn marks_at_creation(&self, base: u64) -> Option<Marks> {
        let me = self.active.surfaces.get(&base)?;
        let mut cells: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut any = false;
        for b in self.aliases.overlap.get(&base).map(Vec::as_slice).unwrap_or_default() {
            let Some(p) = self.active.surfaces.get(b).filter(|p| self.wrote(*b, p)) else { continue };
            any = true;
            match self.reached_by_rows(*b, p) {
                Reach::Unknown => return Some(Marks::Whole),
                Reach::Spans(spans) => match me.cells_meeting(&spans) {
                    Some(c) => cells.extend(c),
                    None => return Some(Marks::Whole),
                },
            }
        }
        // Bytes a skipped command would have written through an image of its own that the store never made (mem-0127): the homes table
        // holds them as `Unknown`; an image made over them cannot say what they hold. Only what the table holds this frame.
        if let Some((rb, rl)) = me.range {
            for (a, b, h, _) in self.contents.ledger.homes.pieces(rb, rb.saturating_add(rl)) {
                if !matches!(h, Home::Unknown(_) | Home::Stencil { .. }) {
                    continue;
                }
                any = true;
                match me.cells_meeting(&[(a, b)]) {
                    Some(c) => cells.extend(c),
                    None => return Some(Marks::Whole),
                }
            }
        }
        any.then_some(Marks::Cells(cells))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gpu::native_frame::detile::{GAME_PIPES, SurfaceDesc};

    /// The write of the old rule: a recorded whole write that only unproves what it reached (`mark_written_cover_with` without the handoff;
    /// these tests are of that rule, which a write that did not run, a part of a cell and a partner the PC way cannot give still take).
    trait OldRule {
        fn old_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32));
    }

    impl<D: ImageDiagnostics> OldRule for NativeImages<D> {
        fn old_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
            self.mark_written_cover_with(base, lo, hi, layers, Must::Whole, false);
        }
    }

    fn layout_of(sw_mode: u32, width: u32, height: u32, levels: u32, slices: u32) -> NativeLayout {
        NativeLayout::new_evidence(&SurfaceDesc { sw_mode, format: 56, width, height, levels, slices, linear_pitch: (sw_mode == 0).then(|| width.next_multiple_of(64)) }, GAME_PIPES).expect("layout")
    }

    /// A surface at `base` of the layout and `layers` layers with no device image (null handles).
    pub(in crate::gpu::native_frame::images) fn entry(base: u64, layout: NativeLayout, levels: u32, layers: u32, made: Made) -> Entry {
        let ss = layout.slice_size;
        Entry {
            cube_ok: false,
            view2d_ok: false,
            device_value: Vec::new(),
            sparse: None,
            srgb_pair: None,
            dense: None,
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            format: vk::Format::R8G8B8A8_UNORM,
            width: 512,
            height: 512,
            levels,
            layers,
            sw_mode: layout.sw,
            depth: 1,
            volume: false,
            aspect: vk::ImageAspectFlags::COLOR,
            made,
            views: HashMap::new(),
            last: None,
            bound_writer: None,
            pending: Vec::new(),
            deferred: Vec::new(),
            filled: (0, levels - 1),
            metadata: false,
            dcc: false,
            touched: 0,
            native_made: false,
            created_holes: false,
            prior_shape_wrote: false,
            stale: false,
            incomplete: false,
            saved_gpu: false,
            range: Some((base, ss * u64::from(layers))),
            slice: Some(ss),
            slice_extent: None,
            stencil: None,
            layout: Ok(layout),
            stencil_hole: false,
            stencil_fill: None,
            stencil_absorbed: false,
            carried: Vec::new(),
            stencil_served: None,
            stencil_tiled: false,
            stencil_sw_mode: 0,
            depth_layout: None,
            depth_contents: None,
            samples: 1,
            msaa_storage: false,
            msaa_attach: false,
            feedback: Feedback::No,
            locations: false,
            alias_holes: AliasHoles::default(),
        }
    }

    const A: u64 = 0x1000_0000;

    fn colorload_fixture() -> (std::mem::ManuallyDrop<NativeImages>, Surface, FrameStart) {
        let mut images = NativeImages::new();
        let mut e = entry(A, layout_of(27, 512, 512, 1, 4), 1, 4, Made::Color);
        e.created_holes = true;
        images.surf_insert(A, e);
        let frame = FrameStart { frame: 1, changed: Arc::default(), prev: PrevWrites::default(), memory: Arc::default() };
        let surface = covpairs_binding(&images, A);
        (std::mem::ManuallyDrop::new(images), surface, frame)
    }

    #[test]
    fn what_if_read_view_and_carried_color_check_each_cell() {
        use super::super::super::{
            compute::At,
            issue::allwhy::what_if::{Outcome, Scope, wifdraw::{Visit, test_checks}},
        };
        let (mut images, _, clean) = colorload_fixture();
        images.old_levels(A, 0, 0, (0, 2));
        images.refused_write_levels(A, 0, 0, (1, 1));
        let at = At { queue: 2, submit: 1, seq: 4, packet: 0 };
        let mut scope = Scope::default();
        let mut visit = Visit { at, scope: &mut scope };
        images.visit_read_view(A, 0, 0, (0, 2), &mut visit);
        let rows = test_checks(&scope, at, "draw.attachment.non_attachment_views");
        assert_eq!(rows, [(0, Outcome::Exact(true), Some(0)), (0, Outcome::Exact(false), Some(1))]);
        assert!(images.unproven_view(A, A, 0, 0, (0, 1)).is_none());
        assert!(images.unproven_view(A, A, 0, 0, (1, 1)).is_some());
        images.old_levels(A, 0, 0, (1, 1));
        images.visit_carried_cover(&clean, None, &mut scope);
        assert_eq!(scope.draw_carry.len(), 2);
        assert!(scope.draw_carry.iter().all(|c| c.verdict.is_ok()));
        let mut changed = clean;
        let (base, end) = images.active.surfaces[&A].cell_span(0, 1).expect("second layer span");
        Arc::make_mut(&mut changed.prev.ranges).add(base, end);
        let mut scope = Scope::default();
        images.visit_carried_cover(&changed, None, &mut scope);
        let probed: BTreeMap<_, _> = scope.draw_carry.iter().map(|c| (c.key, c.verdict.is_ok())).collect();
        assert_eq!(probed[&(A, 0, 0)], true);
        assert_eq!(probed[&(A, 0, 1)], false);
        images.begin_write_frame(&changed);
        for (cell, kept) in probed {
            assert_eq!(images.contents.ledger.cover_full(&cell), kept);
        }
    }

    #[test]
    fn colorload_carries_clear_and_scissor_cover_per_layer() {
        let (mut images, surface, frame) = colorload_fixture();
        let full = (0, 0, 512, 512);
        let left = (0, 0, 256, 512);
        let right = (256, 0, 512, 512);
        let rect = |rect| Must::Rect { rect, extent: (512, 512) };
        let check = |images: &NativeImages, layer, rect| images.color_attachment_holes(&surface, layer, rect);

        assert_eq!(check(&images, 1, full)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        images.old_levels(A, 0, 0, (0, 2)); // Proved clear of the first two layers.
        images.mark_written_cover(A, 0, 0, (2, 1), rect(left));
        images.refused_write_levels(A, 0, 0, (0, 1));
        assert_eq!(check(&images, 0, full)[0].name, hole::READ_BEFORE_WRITE);
        assert!(check(&images, 1, full).is_empty());

        images.begin_write_frame(&frame);
        assert!(!images.contents.ledger.is_recorded(A), "previous contents are not current-frame writes");
        assert!(!check(&images, 0, full).is_empty());
        assert!(check(&images, 1, full).is_empty());
        assert!(check(&images, 2, left).is_empty());
        assert!(!check(&images, 2, full).is_empty());
        assert!(!check(&images, 3, full).is_empty());
        images.mark_written_cover(A, 0, 0, (2, 1), rect(right));
        assert!(check(&images, 2, full).is_empty(), "disjoint writes to the same layer complete the render area");
        images.refused_write_levels(A, 0, 0, (2, 1));
        images.mark_written_cover(A, 0, 0, (2, 1), rect(right));
        assert_eq!(check(&images, 2, full)[0].name, hole::READ_BEFORE_WRITE);
        assert!(check(&images, 2, right).is_empty());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn colorload_loses_the_cover_on_changed_bytes_alias_or_replacement() {
        let (mut images, surface, mut frame) = colorload_fixture();
        let full = (0, 0, 512, 512);
        let check = |images: &NativeImages, layer| images.color_attachment_holes(&surface, layer, full);
        images.old_levels(A, 0, 0, (0, 4));
        let slice = images.active.surfaces[&A].slice.unwrap();
        Arc::make_mut(&mut frame.changed).insert(A + slice);
        Arc::make_mut(&mut frame.prev.ranges).add(A + 2 * slice, A + 2 * slice + 8);
        images.begin_write_frame(&frame);
        assert!(check(&images, 0).is_empty());
        assert!(!check(&images, 1).is_empty());
        assert!(!check(&images, 2).is_empty());
        assert!(check(&images, 3).is_empty());

        images.take_from_partner(A, Marks::Cells([(0, 0)].into_iter().collect()));
        assert!(!check(&images, 0).is_empty());
        assert!(check(&images, 3).is_empty());
        images.retire(A);
        let mut replacement = entry(A, layout_of(27, 512, 512, 1, 4), 1, 4, Made::Color);
        replacement.created_holes = true;
        images.surf_insert(A, replacement);
        assert!(!check(&images, 3).is_empty());
        images.retirement.graveyard.clear();
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn colorload_saved_contents_require_initialization_and_keep_the_same_read_rules() {
        let (mut images, surface, _) = colorload_fixture();
        let full = (0, 0, 512, 512);
        let e = images.active.surfaces.get_mut(&A).unwrap();
        e.created_holes = false;
        assert_eq!(images.color_attachment_holes(&surface, 0, full)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        images.contents.ledger.initialize_cell((A, 0, 0));
        assert!(images.color_attachment_holes(&surface, 0, full).is_empty());
        assert!(!images.contents.ledger.is_recorded(A));
        let e = images.active.surfaces.get_mut(&A).unwrap();
        e.levels = 2;
        e.filled = (1, 1);
        assert_eq!(images.color_attachment_holes(&surface, 1, full)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        assert!(images.color_attachment_holes(&surface, 0, (16, 16, 16, 16)).is_empty());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn colorload_store_publication_and_all_color_readers_use_the_same_cells() {
        let (mut images, surface, frame) = colorload_fixture();
        let base = surface.base;
        let first = compute::At { queue: 3, submit: 5, packet: 0, seq: 7 };
        let last = compute::At { seq: 8, ..first };
        let end = Arc::new(crate::gpu::native_frame::draw::color_pass::End::new(first, 19));
        let target = crate::gpu::native_frame::draw::color_pass::Read { surface, level: 0, layers: (0, 1), samples: 1 };
        let full = (0, 0, 512, 512);
        let left = (0, 0, 256, 512);
        let right = (256, 0, 512, 512);
        images.active.surfaces.get_mut(&base).unwrap().last = Some(surface);
        images.contents.ledger.initialize_cell((base, 0, 0));
        assert_eq!(images.display_source(base), Ok(None));
        images.record_color_stores(&[Some(target)], &end, last);
        let pending = "color_attachment_store_pending";
        assert_eq!(images.color_attachment_holes(&surface, 0, full)[0].name, pending);
        assert_eq!(images.unproven_contents(base, 0, 0, (0, 1)), Some((pending, 0)));
        assert_eq!(images.dump_facts(base, 0, 0).unwrap().unproven, Some((pending, false)));
        assert_eq!(images.display_source(base), Err(crate::gpu::native_frame::draw::refusal::COLOR_LOAD_UNPROVEN));
        let store = images.contents.ledger.last_color_store((base, 0, 0)).unwrap();
        assert!(matches!(store, ColorStore::Raster { last: a, end } if *a == last && (end.first, end.recording) == (first, 19)));

        end.finish();
        end.finish();
        assert!(images.color_attachment_holes(&surface, 0, full).is_empty());
        assert_eq!(images.unproven_contents(base, 0, 0, (0, 1)), None);
        assert_eq!(images.display_source(base), Ok(Some(surface)));
        assert!(images.unproven_contents(base, 0, 0, (1, 1)).is_some());

        images.refuse_color_area(base, 0, (0, 1), left);
        assert!(images.color_attachment_holes(&surface, 0, right).is_empty());
        assert!(images.color_attachment_holes(&surface, 0, full).iter().any(|h| h.name == hole::READ_BEFORE_WRITE));
        assert!(images.unproven_contents(base, 0, 0, (0, 1)).is_some());
        images.mark_written_cover(base, 0, 0, (0, 1), Must::Rect { rect: left, extent: (512, 512) });
        assert!(images.color_attachment_holes(&surface, 0, full).is_empty());
        images.begin_write_frame(&frame);
        assert_eq!(images.display_source(base), Ok(None));
        assert!(images.color_attachment_holes(&surface, 0, full).is_empty());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn colorload_dcc_slice_clear_is_validated_without_consuming_other_slots() {
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};
        let (mut images, surface, _) = colorload_fixture();
        let lo = A + 0x1000_0000;
        let target = TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 4,
            slice: 1, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
        let meta = MetaBind { base: lo, size: Ok(0x400), pipe_aligned: true,
            kind: MetaKind::Dcc { comp_swap: 0, words: [0x0403_0201, 0], shared: false } };
        let mut regs = Regs::unwritten();
        let check = |images: &NativeImages, regs: &Regs| images.color_clear_job(regs, 0, target, surface.image, meta);
        assert!(check(&images, &regs).unwrap().is_none());
        images.refills.meta.add(lo + 0x100, lo + 0x200, 0x2020_2020);
        assert_eq!(check(&images, &regs).err(), Some(metaclear::name::CLEAR_WORD_UNPROVEN));
        assert!(regs.write_by_addr(0x28C8C, 0x0403_0201));
        let clear = check(&images, &regs).unwrap().unwrap();
        assert_eq!(clear.bits(), [1, 2, 3, 4]);
        assert_eq!(images.validate_color_clears(&[clear]), Ok(()));
        assert!(images.validate_color_clears(&[clear, clear]).is_err());
        assert_eq!(images.validate_color_clears(&[clear]), Ok(()), "a rejected plan consumed nothing");
        images.take_color_clear(&clear);
        assert!(check(&images, &regs).unwrap().is_none());
        images.complete_color_clear(clear, None);
        assert!(matches!(images.contents.ledger.last_color_store((A, 0, 1)), Some(ColorStore::Dcc { index: 0, end: None })));
        let area = (0, 0, 512, 512);
        assert!(images.color_attachment_holes(&surface, 1, area).is_empty());
        assert!(!images.color_attachment_holes(&surface, 0, area).is_empty());
        assert!(!images.color_attachment_holes(&surface, 2, area).is_empty());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    /// covcb2t2m R5: the DCC fill of a chain target is one fill of the chain's whole metadata (`dcc_size_chain`, every level of every layer): taken
    /// whole it is a clear job; a fill of a part of it (one level's blocks) is `fill_partial` by name, never a clear of some of the levels.
    #[test]
    fn covcb2t2m_dcc_chain_fill_is_whole_or_named_partial() {
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};
        let (mut images, surface, _) = colorload_fixture();
        let lo = A + 0x1000_0000;
        let target = TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 4,
            slice: 0, slice_count: 4, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 1, levels: 3, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
        let meta = MetaBind { base: lo, size: Ok(0x400), pipe_aligned: true,
            kind: MetaKind::Dcc { comp_swap: 0, words: [0x0403_0201, 0], shared: false } };
        let regs = Regs::unwritten();
        images.refills.meta.add(lo, lo + 0x200, 0x0000_0000);
        assert_eq!(images.color_clear_job(&regs, 0, target, surface.image, meta).err(), Some(metaclear::name::FILL_PARTIAL));
        images.refills.meta.add(lo, lo + 0x400, 0x0000_0000);
        assert!(images.color_clear_job(&regs, 0, target, surface.image, meta).unwrap().is_some());
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    /// covcb (CB_COLOR_CONTROL.MODE 2 and 6): the words a register clear (DCC code 0x20) was applied with are recorded when the clear is completed,
    /// and a fast-clear eliminate or DCC decompress pass over that target with other CB_COLORn_CLEAR_WORD0/1 is told apart from one with the same
    /// words, another target, an unbound slot, and a clear that was not a register clear (a record is dropped by the next clear of the target).
    #[test]
    fn covcb_register_clear_words_are_recorded_and_a_changed_word_is_told() {
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};
        let (mut images, surface, _) = colorload_fixture();
        let lo = A + 0x1000_0000;
        let target = TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 4,
            slice: 1, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
        let meta = MetaBind { base: lo, size: Ok(0x400), pipe_aligned: true,
            kind: MetaKind::Dcc { comp_swap: 0, words: [0x0403_0201, 0], shared: false } };
        let mut regs = Regs::unwritten();
        // Slot 0 binds the target, slot 1 another surface, slot 2 is unbound (FORMAT 0).
        for (slot, base, format) in [(0u32, A, 10u32), (1, A + 0x4000_0000, 10), (2, A, 0)] {
            assert!(regs.write_by_addr(0x28C60 + 0x3C * slot, (base >> 8) as u32));
            assert!(regs.write_by_addr(0x28E40 + 4 * slot, ((base >> 40) & 0xFF) as u32));
            assert!(regs.write_by_addr(0x28C70 + 0x3C * slot, format << 2));
            assert!(regs.write_by_addr(0x28C8C + 0x3C * slot, 0x0403_0201));
            assert!(regs.write_by_addr(0x28C90 + 0x3C * slot, 0));
        }
        // No clear applied yet: nothing to differ from.
        assert!(!images.register_clear_words_changed(&regs));
        images.refills.meta.add(lo + 0x100, lo + 0x200, 0x2020_2020);
        let clear = images.color_clear_job(&regs, 0, target, surface.image, meta).unwrap().unwrap();
        images.take_color_clear(&clear);
        images.complete_color_clear(clear, None);
        // The words in force at the fill: the pass expands the same colour.
        assert!(!images.register_clear_words_changed(&regs));
        // Another word0 or word1 on the slot that holds the target, either one: the card would expand it with the new colour.
        for (addr, word) in [(0x28C8Cu32, 0x0403_0202u32), (0x28C90, 1), (0x28C8C, 0)] {
            let mut changed = regs.clone();
            assert!(changed.write_by_addr(addr, word));
            assert!(images.register_clear_words_changed(&changed), "{addr:#x} {word:#x}");
        }
        // The words of a slot that does not hold the target (another surface, or no format) do not matter.
        for slot in [1u32, 2] {
            let mut other = regs.clone();
            assert!(other.write_by_addr(0x28C8C + 0x3C * slot, 0x1111_1111));
            assert!(!images.register_clear_words_changed(&other), "slot {slot}");
        }
        // A clear that is no register clear drops the record of its target: nothing to differ from afterwards.
        images.refills.meta.add(lo + 0x100, lo + 0x200, 0x4040_4040);
        let alpha_clear = images.color_clear_job(&regs, 0, target, surface.image, meta).unwrap().unwrap();
        images.take_color_clear(&alpha_clear);
        images.complete_color_clear(alpha_clear, None);
        let mut changed = regs.clone();
        assert!(changed.write_by_addr(0x28C8C, 0x7777_7777));
        assert!(!images.register_clear_words_changed(&changed));
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    /// covcb2m2, covcb2m3 (fast clears through CMASK): the CMASK plane of a colour target with no DCC is the clearing metadata. The all zero word
    /// (`CMASK_MSAA_FMASK_CLEAR_0_COLOR_CLEAR_REG`, and the one sample `CMASK_NOAA_COLOR_CLEAR_REG`) over the bound slice's bytes is a clear to the colour in
    /// CB_COLORn_CLEAR_WORD0/1 (the words are recorded like DCC code 0x20's, so an eliminate pass over other words is told). The expanded and uncompressed
    /// codes are no clear and no hole (no job; the bind takes the fill); FMASK-cleared-to-0 with no clear beside it and every code no source names are the named
    /// holes, with nothing taken by a rejected plan; a fill that holds part of the slice is partial.
    #[test]
    fn covcb2m2_cmask_fast_clear_is_a_register_clear() {
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};
        let (mut images, surface, _) = colorload_fixture();
        let lo = A + 0x1000_0000;
        let target = |samples| TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 4,
            slice: 1, slice_count: 1, sw_mode: 24, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
        let meta = |samples| MetaBind { base: lo, size: Ok(0x400), pipe_aligned: true,
            kind: MetaKind::Cmask { comp_swap: 0, words: [0x0403_0201, 0], samples } };
        let mut regs = Regs::unwritten();
        for (slot, format) in [(0u32, 10u32)] {
            assert!(regs.write_by_addr(0x28C60 + 0x3C * slot, (A >> 8) as u32));
            assert!(regs.write_by_addr(0x28E40 + 4 * slot, ((A >> 40) & 0xFF) as u32));
            assert!(regs.write_by_addr(0x28C70 + 0x3C * slot, format << 2));
            assert!(regs.write_by_addr(0x28C8C + 0x3C * slot, 0x0403_0201));
            assert!(regs.write_by_addr(0x28C90 + 0x3C * slot, 0));
        }
        let job = |images: &NativeImages, regs: &Regs, samples: u32| images.color_clear_job(regs, 0, target(samples), surface.image, meta(samples));
        assert!(job(&images, &regs, 4).unwrap().is_none(), "no pending fill");
        // The states that leave the colours as they are are no job: the fill is not a clear (the bind takes it).
        for (word, samples) in [(0xDDDD_DDDDu32, 2u32), (0xEEEE_EEEE, 4), (0xFFFF_FFFF, 8), (0xFFFF_FFFF, 1), (0xCCCC_CCCC, 4), (0xCCCC_CCCC, 8)] {
            images.refills.meta.add(lo + 0x100, lo + 0x200, word);
            assert!(job(&images, &regs, samples).unwrap().is_none(), "{word:#x} {samples}x");
        }
        // FMASK cleared to 0 with no clear beside it is no clear (the bind gathers the samples from sample 0, `meta_cmask_unchanged`); every code no source gives a
        // meaning for: named, whatever the count. Tiles in different states are placed tile by tile (covcb2m4, `partclear.rs`): the whole clear job leaves them as a fill of tiles.
        for (word, samples, why) in [(0xDDDD_DDDDu32, 4u32, metaclear::name::CMASK_CODE_UNNAMED),
            (0xEEEE_EEEE, 2, metaclear::name::CMASK_CODE_UNNAMED), (0xFFFF_FFFF, 4, metaclear::name::CMASK_CODE_UNNAMED), (0x1111_1111, 4, metaclear::name::CMASK_CODE_UNNAMED),
            (0xCCCC_CCCC, 1, metaclear::name::CMASK_CODE_UNNAMED), (0x0000_0001, 4, metaclear::name::FILL_PARTIAL)] {
            images.refills.meta.add(lo + 0x100, lo + 0x200, word);
            assert_eq!(job(&images, &regs, samples).err(), Some(why), "{word:#x} {samples}x");
        }
        // The all zero word over slice 1's CMASK bytes: a register clear of that slice (one sample too).
        images.refills.meta.add(lo + 0x100, lo + 0x200, 0);
        assert_eq!(job(&images, &regs, 1).unwrap().unwrap().bits(), [1, 2, 3, 4]);
        let clear = job(&images, &regs, 4).unwrap().unwrap();
        assert_eq!(clear.bits(), [1, 2, 3, 4]);
        assert_eq!(images.validate_color_clears(&[clear]), Ok(()));
        // The words in force at the fill are recorded; an eliminate pass over other words is told.
        images.take_color_clear(&clear);
        images.complete_color_clear(clear, None);
        assert!(!images.register_clear_words_changed(&regs));
        let mut changed = regs.clone();
        assert!(changed.write_by_addr(0x28C8C, 0x0403_0202));
        assert!(images.register_clear_words_changed(&changed));
        // A fill that holds part of the slice: partial.
        images.refills.meta.add(lo + 0x100, lo + 0x180, 0);
        assert_eq!(job(&images, &regs, 4).err(), Some(metaclear::name::FILL_PARTIAL));
        done(std::mem::ManuallyDrop::into_inner(images));
    }

    #[test]
    fn allwhy_clear_claim_reports_both_failed_jobs_without_taking_other_fills() {
        use crate::gpu::native_frame::issue::allwhy::{ImageResult, ImageStage};
        use crate::gpu::native_frame::images::target_spec::{MetaBind, MetaKind};

        let mut images = NativeImages::<ImageDiagnosticsOn>::with_diagnostics();
        let mut held = entry(A, chain(), 4, 2, Made::Color);
        held.image = vk::Image::null();
        images.active.surfaces.insert(A, held);
        let target = TargetSpec { base: A, format: vk::Format::R8G8B8A8_UINT, width: 512, height: 512, layers: 2,
            slice: 0, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0,
            stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
        let meta = |base| MetaBind { base, size: Ok(0x200), pipe_aligned: true,
            kind: MetaKind::Dcc { comp_swap: 0, words: [0, 0], shared: false } };
        let mut clear = |base| {
            images.refills.meta.add(base, base + 0x200, 0x0000_0000);
            images.color_clear_job(&Regs::unwritten(), 0, target, vk::Image::null(), meta(base)).unwrap().unwrap()
        };
        let first = clear(A + 0x1000_0000);
        let unaffected = clear(A + 0x2000_0000);
        assert!(images.validate_color_clears(&[first, unaffected]).is_ok());
        images.refills.meta.take(A + 0x1000_0000, A + 0x1000_0200);
        assert!(images.claim_attachment_clears(&[first, first, unaffected], None).is_err());
        let observations = &images.contents.ledger.diagnostics.image_boundary_findings;
        assert_eq!(observations.iter().filter(|entry| entry.stage == ImageStage::ColorClearFill).count(), 2);
        assert!(observations.iter().any(|entry| entry.stage == ImageStage::ColorClearOverlap && matches!(entry.result, ImageResult::Failed(_))));
        assert!(images.validate_color_clears(&[unaffected]).is_ok());
        images.active.surfaces.clear();
    }

    /// 512x512 RGBA8 (64 KiB R_X), 4 levels: levels 0 to 2 lie in blocks of their own, level 3 is in the tail block.
    fn chain() -> NativeLayout {
        layout_of(27, 512, 512, 4, 1)
    }

    /// The writer: three layers of `chain` at `A`. The partner: two layers of `chain` over the writer's layers 1 and 2. All
    /// four levels of the partner have a recorded write.
    fn pair() -> (NativeImages, u64, u64) {
        let ss = chain().slice_size;
        let b = A + ss;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.surf_insert(b, entry(b, chain(), 4, 2, Made::Texture));
        s.link_overlaps(A);
        s.link_overlaps(b);
        s.contents.ledger.record_levels(b, 0, 3, (0, 2));
        (s, A, b)
    }

    fn unproven(s: &NativeImages, b: u64, level: u32, layer: u32) -> Option<(&'static str, u32)> {
        s.unproven_contents(b, level, level, (layer, 1))
    }

    fn done(mut s: NativeImages) {
        s.active.surfaces.clear();
    }

    fn owed(s: &NativeImages, b: u64) -> Vec<(u64, u64)> {
        s.alias_record(b).map(|r| r.alias.iter().map(|x| (x.0, x.1)).collect()).unwrap_or_default()
    }

    /// The partner owes level 0 of both its layers from the writer's image. A writer that did not run over the writer's layer 1 (the
    /// partner's layer 0) left those bytes in no image: that debt is given up and the cell is unproven; the debt of layer 1 stays.
    #[test]
    fn an_unrun_write_gives_up_the_partner_debt_over_its_bytes_only() {
        let (mut s, a, b) = pair();
        let (on0, on1) = (s.active.surfaces[&b].cell_span(0, 0).unwrap(), s.active.surfaces[&b].cell_span(0, 1).unwrap());
        assert_eq!(s.active.surfaces[&a].cell_span(0, 1), Some(on0), "the writer's layer 1 is the partner's layer 0");
        s.alias_owe(a, b, &[on0, on1], BTreeSet::from([(0, 0), (0, 1)]));
        assert_eq!(owed(&s, b), vec![on0, on1]);
        s.alias_refused_extent(a, Some((0, 0, (1, 1))));
        assert_eq!(owed(&s, b), vec![on1], "only the bytes the unrun writer reached are given up");
        assert!(unproven(&s, b, 0, 0).is_some());
        // A skipped buffer store over the other cell gives that debt up too.
        s.homes_skipped_wrote(GuestRange { base: on1.0, len: on1.1 - on1.0 });
        assert!(owed(&s, b).is_empty());
        done(s);
    }

    /// Negative controls: an unrun write of bytes the partner does not own, and a skipped store beside the debt, keep every debt; a write
    /// that ran is not an unrun write (its handoff decides the partner, as before).
    #[test]
    fn an_unrun_write_elsewhere_keeps_the_partner_debts() {
        let (mut s, a, b) = pair();
        let (on0, on1) = (s.active.surfaces[&b].cell_span(0, 0).unwrap(), s.active.surfaces[&b].cell_span(0, 1).unwrap());
        s.alias_owe(a, b, &[on0, on1], BTreeSet::from([(0, 0), (0, 1)]));
        // The writer's layer 0 lies before the partner.
        s.alias_refused_extent(a, Some((0, 0, (0, 1))));
        assert_eq!(owed(&s, b), vec![on0, on1]);
        // The partner's level 1 of layer 0 lies outside both debts.
        let l1 = s.active.surfaces[&b].cell_span(1, 0).unwrap();
        s.homes_skipped_wrote(GuestRange { base: l1.0, len: l1.1 - l1.0 });
        assert_eq!(owed(&s, b), vec![on0, on1]);
        assert_eq!(unproven(&s, b, 0, 1), None);
        assert!(debts_meeting(&[(0x10, 0x20, a)], &[(0x20, 0x30), (0, 0x10)]).is_empty(), "touching spans do not meet");
        assert_eq!(debts_meeting(&[(0x10, 0x20, a)], &[(0x18, 0x30)]), vec![(0x18, 0x20)]);
        done(s);
    }

    #[test]
    fn the_levels_of_the_chain_have_bytes_of_their_own_and_the_tail_shares_one_block() {
        let e = entry(A, chain(), 4, 1, Made::Texture);
        let ss = e.slice.unwrap();
        let spans: Vec<(u64, u64)> = (0..4).map(|l| e.level_span(l)).collect();
        assert_eq!(spans[0].1, ss, "level 0 ends the slice");
        assert_eq!(spans[1].1, spans[0].0, "level 1 ends where level 0 starts");
        assert_eq!(spans[2].1, spans[1].0);
        assert_eq!(spans[3], (0, spans[2].0), "the tail level is the tail block");
        assert!(spans.iter().all(|s| s.0 < s.1));
    }

    /// A write through another alias that reaches only a layer the partner holds as the device's value for a non-resident region unproves nothing
    /// there (the memory is not mapped; Vulkan: the write is discarded, the read gives the value of a region populated with 0); the partner's other
    /// layers are unproven as before (the test above: with no device-value layer a write marks every layer it reaches).
    #[test]
    fn a_write_reaching_only_a_device_value_layer_of_a_partner_unproves_nothing_there() {
        let (mut s, a, b) = pair();
        s.active.surfaces.get_mut(&b).unwrap().device_value = vec![(0, 1)];
        // The writer's layer 1 lies on the partner's layer 0, a device-value layer.
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 0, 0), None);
        assert!(s.active.surfaces[&b].alias_holes.is_empty() && !s.active.surfaces[&b].created_holes);
        // The writer's layer 2 lies on the partner's layer 1: marked.
        s.old_levels(a, 0, 0, (2, 1));
        assert_eq!(unproven(&s, b, 0, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert_eq!(unproven(&s, b, 0, 0), None, "the device-value layer still reads its value");
        done(s);
    }

    #[test]
    fn a_write_of_level_0_does_not_unprove_the_level_1_of_a_partner() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (1, 1));
        // The partner's layer 0 lies on the writer's layer 1: level 0 meets the write, levels 1 to 3 do not.
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert_eq!(unproven(&s, b, 1, 0), None);
        assert_eq!(unproven(&s, b, 2, 0), None);
        assert_eq!(unproven(&s, b, 3, 0), None);
        // The partner's layer 1 is on the writer's layer 2: not reached.
        assert_eq!(unproven(&s, b, 0, 1), None);
        assert!(!s.active.surfaces[&b].created_holes);
        done(s);
    }

    #[test]
    fn an_overlapping_read_is_named_and_a_write_of_the_levels_between_reaches_what_it_spans() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 1, 2, (2, 1));
        assert_eq!(unproven(&s, b, 1, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 1)));
        assert_eq!(unproven(&s, b, 2, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 2)));
        assert_eq!(unproven(&s, b, 0, 1), None);
        assert_eq!(unproven(&s, b, 3, 1), None);
        // A read over several levels names the first that meets.
        assert_eq!(s.unproven_contents(b, 0, 3, (1, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 1)));
        assert_eq!(s.unproven_contents(b, 0, 3, (0, 1)), None);
        done(s);
    }

    #[test]
    fn retained_dispatch_needs_every_prior_cell_and_an_unchanged_image() {
        use ash::vk::Handle;
        let mut s = std::mem::ManuallyDrop::new(NativeImages::new());
        let img = vk::Image::from_raw(812);
        let mut e = entry(A, layout_of(27, 512, 512, 1, 4), 1, 4, Made::Texture);
        e.image = img;
        s.surf_insert(A, e);
        s.retirement.live_retire = true;
        // Match the live store at device publication, including the per-layer history.
        assert!(!s.contents.ledger.track);
        ImageStore::track_writers(&mut *s);
        assert!(!s.live_dispatch_prior(A, img, (0, 4)));
        s.old_levels(A, 0, 0, (1, 2));
        assert!(s.live_dispatch_prior(A, img, (1, 2)));
        assert!(!s.live_dispatch_prior(A, img, (0, 4)));
        assert!(!s.live_dispatch_prior(A, vk::Image::from_raw(813), (1, 2)));
        assert!(!s.live_dispatch_prior(A, img, (u32::MAX, 2)));
        s.mark_written_cover(A, 0, 0, (1, 2), Must::Nothing);
        assert!(s.live_dispatch_prior(A, img, (1, 2)), "an update preserves its inputs");
        s.contents.ledger.refused.insert((A, 0, 2));
        assert!(s.live_dispatch_prior(A, img, (1, 1)));
        assert!(!s.live_dispatch_prior(A, img, (1, 2)));
        s.active.surfaces.clear();
    }

    fn skipped_draw_color_regs() -> Regs {
        let mut regs = Regs::unwritten();
        for (addr, word) in [
            (0x28808, 1 << 4), (0x28BE0, 0), (0x28238, 0xf), (0x2823C, 0xf),
            (0x28714, 4), (0x28800, 0), (0x2800C, 0), (0x28C60, (A >> 8) as u32),
            (0x28E40, 0), (0x28C6C, 0), (0x28C70, (12 << 2) | (7 << 8) | (1 << 28)), (0x28C74, 0),
            (0x28EC0, (3839 << 14) | 2159), (0x28EE0, (27 << 14) | (1 << 24) | (1 << 30)),
            (0x28C94, ((A + 0x10000000) >> 8) as u32), (0x28EA0, 0),
        ] {
            regs.set(crate::gpu::native_frame::regs::Space::Ctx, (addr - 0x28000) / 4, word);
        }
        regs
    }

    #[test]
    fn skipped_draw_storage_color_output_requires_registers_and_every_backing_plane() {
        use crate::mem::{BackingRun, DirectBacking};
        struct Log { collide: Option<u64>, hole: Option<u64>, generation: u64, partner: u64 }
        impl sparse::feed::MapLog for Log {
            fn generation(&self) -> u64 { self.generation }
            fn changes_since(&self, _: u64) -> Option<(u64, Vec<sparse::MapEvent>)> { None }
            fn direct_runs(&self, _: u64, ranges: &[StorageRange]) -> Option<Vec<BackingRun>> {
                Some(ranges.iter().filter_map(|&(guest, end)| {
                    if Some(guest) == self.hole { return None; }
                    let physical = if Some(guest) == self.collide { self.partner } else { guest };
                    Some(BackingRun { guest, writer_protected: false,
                        backing: DirectBacking { physical, len: end - guest, lifetime: guest, exposure: 0 } })
                }).collect())
            }
        }
        let mut regs = skipped_draw_color_regs();
        let (slot, base, target) = skipped_draw_color_output(&regs).unwrap().unwrap();
        let meta = A + 0x10000000;
        let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 71, width: 3840, height: 2160,
            levels: 1, slices: 1, linear_pitch: None }).unwrap();
        let spec = color_target_spec(&regs, 0).unwrap();
        let dcc_len = target_spec::dcc_bind(&regs, 0, &spec).size.unwrap();
        assert_eq!((slot, base), (0, A));
        assert_eq!(target, [Some((A, A + layout.slice_size)), Some((meta, meta + dcc_len)), None, None]);
        let held_meta = A + 0x20000000;
        let alias_meta = A + 0x21000000;
        let partner_base = A + 0x22000000;
        let page = |base| Some((base, base + 0x1000));
        let extra = [target[0], page(held_meta), page(alias_meta), None];
        let partner = [page(partner_base), None, None];
        let log = Log { collide: None, hole: None, generation: 9, partner: partner_base };
        assert!(draw_color_separate(target, extra, partner, 9, &log));
        assert!(!draw_color_separate(target, extra, partner, 8, &log));
        for plane in [A, meta, held_meta, alias_meta] {
            assert!(!draw_color_separate(target, extra, partner, 9, &Log { collide: Some(plane), ..log }));
            assert!(!draw_color_separate(target, extra, partner, 9, &Log { hole: Some(plane), ..log }));
        }
        assert!(!draw_color_separate(target, extra, [page(meta), None, None], 9, &log));

        use crate::gpu::native_frame::regs::Space;
        regs.set(Space::Ctx, (0x28BE0 - 0x28000) / 4, 1);
        assert_eq!(skipped_draw_color_output(&regs), Err("color_mode_or_msaa"));
        regs.set(Space::Ctx, (0x28BE0 - 0x28000) / 4, 0);
        regs.set(Space::Ctx, (0x28C70 - 0x28000) / 4, (12 << 2) | (7 << 8) | (1 << 14));
        assert_eq!(skipped_draw_color_output(&regs), Err("unproven_color_plane_register"));
    }

    /// multicolor86 (L4313): a skipped draw with two colour outputs. The whole-draw census used by the storage route stays
    /// `multiple_color_outputs`; the colour route's census of each slot is that slot's own target, and an unselected slot is none.
    #[test]
    fn a_skipped_draw_with_two_color_outputs_has_a_census_per_slot() {
        let mut regs = skipped_draw_color_regs();
        let ctx = |regs: &Regs, addr: u32| targets::ctx(regs, addr);
        let put = |regs: &mut Regs, addr: u32, word: u32| regs.set(crate::gpu::native_frame::regs::Space::Ctx, (addr - 0x28000) / 4, word);
        // Slot 1: slot 0's registers at a base of its own (the `bind_slots` fixture of draw/tests.rs).
        for k in (0..0x3C).step_by(4) {
            let v = ctx(&regs, 0x28C60 + k) + if k == 0 { 0x1000 } else { 0 };
            put(&mut regs, 0x28C60 + 0x3C + k, v);
        }
        for ext in [0x28E40, 0x28E60, 0x28E80, 0x28EA0, 0x28EC0, 0x28EE0] {
            let v = ctx(&regs, ext);
            put(&mut regs, ext + 4, v);
        }
        for addr in [0x28238, 0x2823C, 0x28714] {
            let v = ctx(&regs, addr) & 0xF;
            put(&mut regs, addr, v | v << 4);
        }
        assert_eq!(skipped_draw_color_output(&regs), Err("multiple_color_outputs"));
        assert!(matches!(skipped_slot_color_output(&regs, 0), Ok(Some((0, A, _)))));
        let second = A + 0x100000;
        assert!(matches!(skipped_slot_color_output(&regs, 1), Ok(Some((1, b, _))) if b == second));
        assert_eq!(skipped_slot_color_output(&regs, 2), Err("missing_color_output"));
        assert_eq!(skipped_slot_color_output(&regs, 8), Err("missing_color_output"));
        assert_eq!(skipped_slot_color_output(&Regs::unwritten(), 0), Err("unproven_color_selector"));
        // Slot 1 deselected: one output again, and slot 1 has no census.
        for addr in [0x28238, 0x2823C, 0x28714] {
            let v = ctx(&regs, addr) & 0xF;
            put(&mut regs, addr, v);
        }
        assert!(matches!(skipped_draw_color_output(&regs), Ok(Some((0, A, _)))));
        assert_eq!(skipped_slot_color_output(&regs, 1), Err("missing_color_output"));
    }

    #[test]
    fn skipped_draw_storage_requires_a_proven_empty_color_slot() {
        use crate::gpu::native_frame::regs::Space;
        let mut regs = skipped_draw_color_regs();
        assert!(matches!(skipped_draw_color_output(&regs), Ok(Some((0, A, _)))));
        // Same nonzero masks and base, but CB_COLOR0_INFO.FORMAT is invalid.
        regs.set(Space::Ctx, (0x28C70 - 0x28000) / 4, 0);
        assert!(matches!(color_target_spec(&regs, 0), Err(name::TARGET_UNBOUND)));
        assert_eq!(skipped_draw_color_output(&regs), Ok(None));
        assert_eq!(skipped_draw_color_output(&Regs::unwritten()), Err("unproven_color_selector"));
        regs.set(Space::Ctx, (0x28BE0 - 0x28000) / 4, 1);
        assert_eq!(skipped_draw_color_output(&regs), Err("color_mode_or_msaa"));
    }

    #[test]
    fn skipped_color_target_keeps_only_a_proven_disjoint_partner() {
        use ash::vk::Handle;
        use crate::gpu::native_frame::regs::Space;
        use crate::mem::{BackingRun, DirectBacking, MAP_GEN};
        use sparse::{FormatSparse, Residency, bindcheck, make::SparseRecord, units};
        use std::sync::atomic::Ordering::Acquire;

        struct Direct { generation: u64, overlap: Option<u64>, gap: Option<u64> }
        impl sparse::feed::MapLog for Direct {
            fn generation(&self) -> u64 { self.generation }
            fn changes_since(&self, _: u64) -> Option<(u64, Vec<sparse::MapEvent>)> { None }
            fn direct_runs(&self, generation: u64, ranges: &[StorageRange]) -> Option<Vec<BackingRun>> {
                if generation != self.generation { return None; }
                Some(ranges.iter().filter_map(|&(guest, end)| {
                    if self.gap == Some(guest) { return None; }
                    let physical = if self.overlap == Some(guest) { B } else { guest };
                    Some(BackingRun { guest, writer_protected: false,
                        backing: DirectBacking { physical, len: end - guest, lifetime: guest, exposure: 0 } })
                }).collect())
            }
        }

        const B: u64 = A + 0x630000;
        const TARGET_DCC: u64 = A + 0x10000000;
        const HELD_DCC: u64 = A + 0x11000000;
        const ALIAS_DCC: u64 = A + 0x12000000;
        let mut regs = skipped_draw_color_regs();
        let dimensions = |regs: &mut Regs, w: u32, h: u32| regs.set(Space::Ctx, (0x28EC0 - 0x28000) / 4, ((w - 1) << 14) | (h - 1));
        dimensions(&mut regs, 1152, 648);
        let spec = color_target_spec(&regs, 0).unwrap();
        let make_entry = |base, w, h, image| {
            let layout = NativeLayout::for_game(&SurfaceDesc {
                sw_mode: 27, format: 71, width: w, height: h, levels: 1, slices: 1, linear_pitch: None,
            }).unwrap();
            let mut e = entry(base, layout, 1, 1, Made::Color);
            e.width = w;
            e.height = h;
            e.format = spec.format;
            e.image = vk::Image::from_raw(image);
            e
        };
        let mut images = std::mem::ManuallyDrop::new(NativeImages::new());
        let mut held = make_entry(A, 2560, 1440, 1);
        held.dcc = true;
        let mut partner = make_entry(B, 1920, 540, 2);
        let id = images.sparse.next_id();
        partner.sparse = Some(id);
        let layout = partner.layout.as_ref().unwrap();
        let fs = FormatSparse { granularity: [layout.block_w, layout.block_h, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        let parts = units::units_of_planes(layout, B, 1, 1, &[], &fs, None, None).unwrap();
        images.sparse.insert(id, SparseRecord { image: partner.image, fs,
            block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1,
            compressed: false, block_mode: units::block_mode(layout, &fs),
            geom: bindcheck::levels_of_image([partner.width, partner.height, 1], 1, false),
            mask: units::LevelMask::of(&parts, 1, 1, &fs), units: parts, extra: units::Aspects::default(),
            stencil: None, view: None,
        });
        images.surf_insert(A, held);
        images.surf_insert(B, partner);
        images.link_overlaps(A);
        images.old_levels(A, 0, 0, (0, 1));
        images.old_levels(B, 0, 0, (0, 1));
        let key = (B, 0, 0);
        assert!(images.contents.ledger.cover_full(&key));
        assert!(images.skipped_color_spans(&spec, &regs, 0, &images.active.surfaces[&A]).is_none());
        images.meta_note_dcc(A, HELD_DCC, 0x4000);
        images.aliases.color_meta.insert(A, (ALIAS_DCC, ALIAS_DCC + 0x8000));

        let prove = |images: &NativeImages, regs, log: &Direct| {
            let spec = color_target_spec(regs, 0).unwrap();
            let held = &images.active.surfaces[&A];
            let (bound, target, extra) = images.skipped_color_spans(&spec, regs, 0, held).unwrap();
            let generation = log.generation;
            let partners = images.separate_sparse_partners(&[B], held, bound, generation, log,
                |p, map_generation, map| draw_color_separate(target, extra, p, map_generation, map));
            (bound, partners)
        };
        let generation = MAP_GEN.load(Acquire);
        let log = Direct { generation, overlap: None, gap: None };
        let (bound, partners) = prove(&images, &regs, &log);
        assert_eq!(bound.data, (A, B));
        assert_eq!(bound.meta.unwrap().0, TARGET_DCC);
        assert_eq!(partners, [B]);
        // The same register view is also a colour output beside a storage image.
        // Its held 2560-wide chain reaches B, while this draw ends exactly at B.
        let (_, _, raw) = skipped_draw_color_output(&regs).unwrap().unwrap();
        let held = &images.active.surfaces[&A];
        let (target, extra) = images.draw_color_footprint(A, 0, &regs, raw, held, bound.held_end).unwrap();
        let attachment = [images.active.surfaces[&B].cell_span(0, 0), None, None];
        let mut oversized = target;
        oversized[0] = Some((A, bound.held_end));
        assert!(!draw_color_separate(oversized, extra, attachment, generation, &log));
        assert!(draw_color_separate(target, extra, attachment, generation, &log));
        assert!(!draw_color_separate(target, extra, attachment, generation, &Direct { overlap: Some(HELD_DCC), ..log }));
        assert!(!draw_color_separate(target, extra, attachment, generation, &Direct { gap: Some(TARGET_DCC), ..log }));
        assert!(!draw_color_separate(target, extra, attachment, generation, &Direct { overlap: Some(ALIAS_DCC), ..log }));

        for plane in [A, TARGET_DCC, HELD_DCC, ALIAS_DCC] {
            assert!(prove(&images, &regs, &Direct { overlap: Some(plane), ..log }).1.is_empty());
            assert!(prove(&images, &regs, &Direct { gap: Some(plane), ..log }).1.is_empty());
        }
        let mut wider = skipped_draw_color_regs();
        dimensions(&mut wider, 1280, 720);
        let (larger, partners_wider) = prove(&images, &wider, &log);
        assert!(larger.data.1 > B && partners_wider.is_empty());
        images.sparse.records.get_mut(&id).unwrap().units[0].1 = Residency::NonResident;
        assert!(prove(&images, &regs, &log).1.is_empty());
        images.sparse.records.get_mut(&id).unwrap().units[0].1 = Residency::Resident;

        let extent = Some((0, 0, (0, 1)));
        images.alias_write_bound(A, extent, false, false, "direct_color",
            Some((bound, Some(SparseExclusions { generation, partners }))));
        images.refuse_view(A, 0, 0, (0, 1));
        assert!(images.contents.ledger.cover_full(&key));
        assert!(images.contents.ledger.recorded.contains(&key));
        assert!(images.contents.ledger.refused.contains(&(A, 0, 0)));

        // Without a live current feed the same call uses the original large-cell refusal.
        images.refused_color_target(&spec, &regs, 0);
        assert!(!images.contents.ledger.cover_full(&key));
        assert!(!images.contents.ledger.recorded.contains(&key));
        images.active.surfaces.clear();
        images.sparse.take(id);
    }

    #[test]
    fn skipped_draw_storage_color_without_sparse_proof_keeps_conservative_refusal() {
        let words = [(A >> 8) as u32, 0xc4700000, 0x00a1c11f, 0x91b00fac, 0, 0x00700000,
            0x007b0000, ((A + 0x4000000) >> 16) as u32];
        let t = Tsharp::decode(&words);
        let b = A + 0x630000;
        let mut s = std::mem::ManuallyDrop::new(NativeImages::new());
        let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 71, width: 2560, height: 1440,
            levels: 1, slices: 1, linear_pitch: None }).unwrap();
        let mut owner = entry(A, layout, 1, 1, Made::Color);
        owner.width = 2560;
        owner.height = 1440;
        owner.format = vk::Format::R16G16B16A16_SFLOAT;
        s.surf_insert(A, owner);
        s.surf_insert(b, entry(b, layout_of(27, 512, 512, 1, 1), 1, 1, Made::Color));
        s.link_overlaps(A);
        s.old_levels(b, 0, 0, (0, 1));
        let key = (b, 0, 0);
        assert!(s.contents.ledger.cover_full(&key));
        assert!(matches!(s.smaller_storage(&t), Some((_, None))));
        s.alias_refused_storage_with_colors(&t, Some((0, 0, (0, 1))), &skipped_draw_color_regs());
        assert!(!s.contents.ledger.cover_full(&key));
        assert!(!s.contents.ledger.recorded.contains(&key));
        s.active.surfaces.clear();
    }

    #[test]
    fn skipped_storage_group_checks_each_sibling_against_every_partner_plane() {
        use crate::mem::{BackingRun, DirectBacking};
        struct Log { collide: Option<(u64, u64)>, hole: Option<u64>, generation: u64 }
        impl sparse::feed::MapLog for Log {
            fn generation(&self) -> u64 { self.generation }
            fn changes_since(&self, _: u64) -> Option<(u64, Vec<sparse::MapEvent>)> { None }
            fn direct_runs(&self, _: u64, ranges: &[StorageRange]) -> Option<Vec<BackingRun>> {
                Some(ranges.iter().filter_map(|&(guest, end)| {
                    if Some(guest) == self.hole { return None; }
                    let physical = self.collide.filter(|&(at, _)| at == guest).map_or(guest, |(_, p)| p);
                    Some(BackingRun { guest, writer_protected: false,
                        backing: DirectBacking { physical, len: end - guest, lifetime: guest, exposure: 0 } })
                }).collect())
            }
        }
        let span = |base| Some((base, base + 16));
        let writers = [(10, 16, [span(16), None, None, None]), (11, 64, [span(64), span(96), span(128), span(160)])];
        let partner = [span(200), span(240), span(280)];
        let log = Log { collide: None, hole: None, generation: 9 };
        assert!(group_separate(&writers, partner, 9, &log, None).is_ok());
        assert!(group_separate(&writers[..1], partner, 9, &log, None).is_err());
        assert!(group_separate(&writers, partner, 8, &log, None).is_err());
        let mut probe = StorageGroupProbe::default();
        assert!(group_separate(&writers, partner, 9, &log, Some(&mut probe)).is_ok());
        assert_eq!(probe.slot, None);
        for (index, start) in [64, 96, 128, 160].into_iter().enumerate() {
            let hole = Log { hole: Some(start), ..log };
            assert!(group_separate(&writers, partner, 9, &hole, Some(&mut probe)).is_err());
            assert_eq!(probe.slot, Some(11));
            assert_eq!(probe.failure, Some(("writer_direct_gap", span(start))));
            assert_eq!(probe.writer_spans, Some(writers[1].2));
            assert_eq!(probe.partner_spans, partner);
            for base in [200, 240, 280] {
                let mut overlap = writers;
                overlap[1].2[index] = span(base - 15);
                assert!(group_separate(&overlap, partner, 9, &log, Some(&mut probe)).is_err());
                assert_eq!(probe.failure, Some(("guest_overlap", Some((base, base + 1)))));
                let physical = Log { collide: Some((start, base - 15)), ..log };
                assert!(group_separate(&writers, partner, 9, &physical, Some(&mut probe)).is_err());
                assert_eq!(probe.failure, Some(("physical_overlap", Some((base, base + 1)))));
            }
        }
    }

    #[test]
    fn skipped_storage_group_mip_sibling_uses_whole_data_and_dcc() {
        let meta = A + 0x4000000;
        // One storage view at level 3 of a 576x324 RGBA16F resource.
        let words = [
            (A >> 8) as u32, 0xc4700000, 0x0050c08f, 0x91b33fac,
            0, 0x00700030, 0x007b0000, (meta >> 16) as u32,
        ];
        let t = Tsharp::decode(&words);
        assert_eq!((t.width, t.height, t.base_level, t.last_level, t.max_mip), (576, 324, 3, 3, 3));
        assert_eq!(group_descriptor(&t), Ok(((A, A + 0x2c0000), Some((meta, meta + 0x7000)))));

        let mut range = words;
        range[3] &= !(0xf << 12); // A level 0 store, original descriptor names levels 0 through 3.
        let first = Tsharp::decode(&range);
        assert_eq!(group_descriptor(&first), group_descriptor(&t));
        let mut invalid = words;
        invalid[3] -= 1 << 16; // Reversed interval.
        assert_eq!(group_descriptor(&Tsharp::decode(&invalid)), Err("descriptor_shape"));
        invalid = range;
        invalid[3] += 1 << 16; // Last level is beyond the declared chain.
        assert_eq!(group_descriptor(&Tsharp::decode(&invalid)), Err("descriptor_shape"));
        invalid = words;
        invalid[5] &= !0xf0; // A level above the declared mip chain.
        assert!(group_descriptor(&Tsharp::decode(&invalid)).is_err());
        invalid = words;
        invalid[2] = 0;
        invalid[1] &= !(3 << 30); // A clamped four-level chain on an actual 1x1 resource.
        assert!(group_descriptor(&Tsharp::decode(&invalid)).is_err());
        invalid = words;
        invalid[7] = (A >> 16) as u32; // DCC hits the resource's own data.
        assert_eq!(group_descriptor(&Tsharp::decode(&invalid)), Err("dcc_span"));
    }

    #[test]
    fn skipped_storage_group_bounds_a_storage_view_over_the_declared_chain() {
        let mut words = [0x10c4da00, 0xc4700000, 0x0050c08f, 0x91b30fac,
                         0, 0x00700030, 0x707b0000, 0x0010ea81];
        let want = Ok(((0x10c4da0000, 0x10c5060000), Some((0x10ea817000, 0x10ea81e000))));
        for base_level in 0..=3 {
            words[3] = 0x91b30fac | (base_level << 12);
            let t = Tsharp::decode(&words);
            let view = texture_spec_view(&words, false, ImageUses::default(), true).unwrap();
            assert_eq!((view.base_level, view.view_levels, view.levels), (base_level, 1, 4));
            assert_eq!(group_descriptor(&t), want);
        }
        // A known level never justifies losing metadata or accepting a data overlap.
        words[3] = 0x91b30fac;
        words[7] = words[0] >> 8;
        assert_eq!(group_descriptor(&Tsharp::decode(&words)), Err("dcc_span"));
    }

    #[test]
    fn skipped_storage_group_incomplete_or_unproven_keeps_original_refusals() {
        let mut words = [(A >> 8) as u32, 0xc4700000, 0x00a1c11f, 0x91b00fac, 0, 0x00700000,
            0x007b0000, ((A + 0x4000000) >> 16) as u32];
        let t = Tsharp::decode(&words);
        let (data, dcc) = group_descriptor(&t).unwrap();
        assert_eq!(data, (A, A + 0x630000));
        assert!(dcc.is_some());
        words[7] = 0;
        assert!(group_descriptor(&Tsharp::decode(&words)).is_err());
        let mut s = std::mem::ManuallyDrop::new(NativeImages::new());
        let b = A + 0x10000;
        for base in [A, b] {
            s.surf_insert(base, entry(base, layout_of(27, 512, 512, 1, 1), 1, 1, Made::Color));
        }
        s.link_overlaps(A);
        s.old_levels(b, 0, 0, (0, 1));
        assert!(s.contents.ledger.cover_full(&(b, 0, 0)));
        let group = issue::seam::SkippedStorageGroup { generation: 9, outputs: vec![(16, Some(t.raw)), (17, None)],
            veto: Some("missing_descriptor") };
        s.refused_storage_group(&t, &group);
        assert!(s.contents.ledger.refused.contains(&(A, 0, 0)));
        assert!(!s.contents.ledger.cover_full(&(b, 0, 0)));
        s.active.surfaces.clear();
    }

    #[test]
    fn skipped_storage_sparse_separation_needs_complete_stable_physical_runs() {
        use crate::mem::{BackingRun, DirectBacking};
        struct Log(u64, Option<Vec<BackingRun>>);
        impl sparse::feed::MapLog for Log {
            fn generation(&self) -> u64 { self.0 }
            fn changes_since(&self, _: u64) -> Option<(u64, Vec<sparse::MapEvent>)> { None }
            fn direct_runs(&self, generation: u64, ranges: &[StorageRange]) -> Option<Vec<BackingRun>> {
                assert_eq!(generation, 9);
                assert_eq!(ranges, &[(16, 48), (64, 80), (96, 128), (144, 160), (176, 192), (208, 224)]);
                self.1.clone()
            }
        }
        let run = |guest, physical| BackingRun {
            guest, writer_protected: false,
            backing: DirectBacking { physical, len: 16, lifetime: 1, exposure: 0 },
        };
        let writer = [Some((16, 48)), Some((112, 128)), Some((96, 128)), Some((176, 192))];
        let partner = [Some((64, 80)), Some((144, 160)), Some((208, 224))];
        let proof = |log: Log| storage_separate(writer, partner, 9, &log).is_ok();
        let runs = vec![run(16, 320), run(32, 112), run(64, 128), run(96, 256),
            run(112, 512), run(144, 640), run(176, 800), run(208, 912)];
        assert!(proof(Log(9, Some(runs.clone()))));
        assert!(!proof(Log(10, Some(runs.clone()))));
        assert!(!proof(Log(9, None)));
        for w in [0, 1, 3, 4, 6] {
            for p in [2, 5, 7] {
                let mut bad = runs.clone();
                bad[p].backing.physical = runs[w].backing.physical + 15;
                bad[p].backing.lifetime = 2;
                assert!(!proof(Log(9, Some(bad))));
            }
        }
        for bad in [run(33, 112), run(31, 112), run(32, u64::MAX)] {
            let mut broken = runs.clone();
            broken[1] = bad;
            assert!(!proof(Log(9, Some(broken))));
        }
        let mut gap = runs;
        gap.remove(3);
        assert!(!proof(Log(9, Some(gap))));
    }

    #[test]
    fn skipped_storage_sparse_checks_the_whole_bound_image() {
        use ash::vk::Handle;
        use sparse::{FormatSparse, Residency, bindcheck, make::SparseRecord, units};
        let mut e = entry(A, layout_of(27, 512, 512, 1, 1), 1, 1, Made::Color);
        e.image = vk::Image::from_raw(7);
        let l = e.layout.as_ref().ok().unwrap();
        let fs = FormatSparse { granularity: [l.block_w, l.block_h, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        let parts = units::units_of_planes(l, A, 1, 1, &[], &fs, None, None).unwrap();
        let mut rec = SparseRecord {
            image: e.image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1,
            compressed: false, block_mode: units::block_mode(l, &fs),
            geom: bindcheck::levels_of_image([512, 512, 1], 1, false),
            extra: units::Aspects::default(), stencil: None,
            mask: units::LevelMask::of(&parts, 1, 1, &fs), units: parts, view: None,
        };
        assert!(storage_bound(&e, A, &rec));
        rec.image = vk::Image::from_raw(8);
        assert!(!storage_bound(&e, A, &rec));
        rec.image = e.image;
        rec.units[0].1 = Residency::NonResident;
        assert!(!storage_bound(&e, A, &rec));
        rec.units.remove(0);
        assert!(!storage_bound(&e, A, &rec));
    }

    #[test]
    fn skipped_storage_group_proves_complete_held_mips_and_their_actual_extent() {
        use ash::vk::Handle;
        use crate::mem::{BackingRun, DirectBacking};
        use sparse::{FormatSparse, Residency, bindcheck, make::SparseRecord, units};

        struct DirectMap;
        impl sparse::feed::MapLog for DirectMap {
            fn generation(&self) -> u64 { 9 }
            fn changes_since(&self, _: u64) -> Option<(u64, Vec<sparse::MapEvent>)> { None }
            fn direct_runs(&self, _: u64, ranges: &[StorageRange]) -> Option<Vec<BackingRun>> {
                Some(ranges.iter().map(|&(guest, end)| BackingRun {
                    guest, writer_protected: false,
                    backing: DirectBacking { physical: guest, len: end - guest, lifetime: 1, exposure: 0 },
                }).collect())
            }
        }

        const B: u64 = A + 0x8000000;
        const DESCRIPTOR_DCC: u64 = B + 0x1000000;
        const HELD_DCC: u64 = B + 0x2000000;
        const ALIAS_META: u64 = B + 0x3000000;
        let owner = Tsharp::decode(&[(A >> 8) as u32, 0xc4700000, 0x00a1c11f, 0x91b00fac,
            0, 0x00700000, 0x007b0000, ((A + 0x4000000) >> 16) as u32]);
        let sibling = Tsharp::decode(&[(B >> 8) as u32, 0xc4700000, 0x0050c08f, 0x91b30fac,
            0, 0x00700030, 0x007b0000, (DESCRIPTOR_DCC >> 16) as u32]);
        let group = issue::seam::SkippedStorageGroup {
            generation: 9, outputs: vec![(10, Some(owner.raw)), (17, Some(sibling.raw))], veto: None,
        };
        let held = |base, width, height, levels, raw_image, id| {
            let layout = NativeLayout::for_game(&SurfaceDesc {
                sw_mode: 27, format: 71, width, height, levels, slices: 1, linear_pitch: None,
            }).unwrap();
            let mut e = entry(base, layout, levels, 1, Made::Texture);
            e.width = width;
            e.height = height;
            e.format = vk::Format::R16G16B16A16_SFLOAT;
            e.image = vk::Image::from_raw(raw_image);
            e.sparse = Some(id);
            let layout = e.layout.as_ref().unwrap();
            let fs = FormatSparse {
                granularity: [layout.block_w, layout.block_h, 1], flags: vk::SparseImageFormatFlags::empty(),
                first_tail_lod: if levels == 1 { 1 } else { 2 }, tail_size: if levels == 1 { 0 } else { 0x10000 },
                tail_offset: 0x1000000, tail_stride: 0,
            };
            let extra = units::Aspects { stencil: None, meta: (levels > 1).then_some(FormatSparse {
                tail_size: 0x10000, tail_offset: 0x2000000, ..fs
            }) };
            let parts = units::units_of_planes(layout, base, 1, levels, &[], &fs, None, extra.meta.as_ref()).unwrap();
            let rec = SparseRecord {
                image: e.image, fs, block_bytes: 65536, memory_type_bits: 1, levels, layers: 1,
                compressed: false, block_mode: units::block_mode(layout, &fs),
                geom: bindcheck::levels_of_image([width, height, 1], levels, false),
                mask: units::LevelMask::of(&parts, 1, levels, &fs), units: parts, extra, stencil: None, view: None,
            };
            (e, rec)
        };
        let mut s = std::mem::ManuallyDrop::new(NativeImages::new());
        let root_id = s.sparse.next_id();
        let (root, root_record) = held(A, 2560, 1440, 1, 1, root_id);
        s.sparse.insert(root_id, root_record);
        s.surf_insert(A, root);
        let unheld = s.group_ranges(&owner, &group).unwrap();
        let sibling_id = s.sparse.next_id();
        let (mut e, rec) = held(B, 768, 432, 4, 2, sibling_id);
        e.dcc = true;
        let end = B + e.slice.unwrap();
        s.sparse.insert(sibling_id, rec);
        s.surf_insert(B, e);
        assert_eq!(s.group_ranges(&owner, &group), Err(("output_missing_bound_dcc", Some(17))));
        s.meta_note_dcc(B, HELD_DCC, 0x3000);
        assert_eq!(s.group_ranges(&owner, &group), Err(("output_inexact_bound_dcc", Some(17))));
        s.active.surfaces.get_mut(&B).unwrap().dcc = false;
        s.aliases.color_meta.insert(B, (ALIAS_META, ALIAS_META + 0x4000));
        let outputs = s.group_ranges(&owner, &group).unwrap();
        assert_eq!(outputs[0], unheld[0]);
        assert_eq!(unheld[1].2[0], Some((B, B + 0x2c0000)));
        assert!(end > B + 0x2c0000);
        assert_eq!(outputs[1].2, [
            Some((B, end)), Some((DESCRIPTOR_DCC, DESCRIPTOR_DCC + 0x7000)),
            Some((HELD_DCC, HELD_DCC + 0x3000)), Some((ALIAS_META, ALIAS_META + 0x4000)),
        ]);

        let just_outside = [Some((end, end + 16)), None, None];
        assert!(group_separate(&outputs, just_outside, 9, &DirectMap, None).is_ok());
        let in_extension = [Some((end - 16, end)), None, None];
        assert!(group_separate(&unheld, in_extension, 9, &DirectMap, None).is_ok());
        assert_eq!(group_separate(&outputs, in_extension, 9, &DirectMap, None), Err("overlap_or_unmapped"));

        let incomplete = Err(("output_inexact_sparse_binding", Some(17)));
        let recorded = &s.sparse.records[&sibling_id];
        let tail = recorded.units.iter().position(|(part, _)| matches!(part, sparse::Part::Tail(_))).unwrap();
        let meta = recorded.units.iter().position(|(part, _)| matches!(part, sparse::Part::Meta(_))).unwrap();
        for index in [tail, meta] {
            s.sparse.records.get_mut(&sibling_id).unwrap().units[index].1 = Residency::NonResident;
            assert_eq!(s.group_ranges(&owner, &group), incomplete);
            s.sparse.records.get_mut(&sibling_id).unwrap().units[index].1 = Residency::Resident;
        }
        s.sparse.records.get_mut(&sibling_id).unwrap().geom[3].texel_h -= 1;
        assert_eq!(s.group_ranges(&owner, &group), incomplete);
        s.sparse.records.get_mut(&sibling_id).unwrap().geom[3].texel_h += 1;
        s.active.surfaces.get_mut(&B).unwrap().range = Some((B, end - B - 1));
        assert_eq!(s.group_ranges(&owner, &group), incomplete);
        s.active.surfaces.get_mut(&B).unwrap().range = Some((B, end - B));
        let parked = entry(B, layout_of(27, 512, 512, 1, 1), 1, 1, Made::Texture);
        s.contents.parked.entry(B).or_default().push(Parked { e: parked, rows: Rows::default(), shadowed: false });
        assert_eq!(s.group_ranges(&owner, &group), Err(("parked_output", Some(17))));
        s.contents.parked.clear();
        assert_eq!(s.group_ranges(&owner, &group), Ok(outputs));

        // A held compressed chain can be excluded with the matching shape
        // and bound DCC. The smaller descriptor alone cannot attest either.
        let (mut matching, rec) = held(B, 576, 324, 4, 3, sibling_id);
        matching.dcc = true;
        s.sparse.records.insert(sibling_id, rec);
        s.surf_insert(B, matching);
        assert_eq!(s.group_ranges(&owner, &group), Err(("output_inexact_bound_dcc", Some(17))));
        s.meta_note_dcc(B, DESCRIPTOR_DCC, 0x7000);
        let compressed = s.group_ranges(&owner, &group).unwrap();
        assert_eq!(compressed[1].2[..3], [
            Some((B, B + 0x2c0000)), Some((DESCRIPTOR_DCC, DESCRIPTOR_DCC + 0x7000)),
            Some((DESCRIPTOR_DCC, DESCRIPTOR_DCC + 0x7000)),
        ]);
    }

    #[test]
    fn skipped_storage_uses_tiled_data_and_dcc_but_still_refuses_the_owner() {
        // One dense RGBA16F slice. Only the descriptor's geometry and flags come from the capture.
        const META: u64 = A + 0x4000000;
        let words = [(A >> 8) as u32, 0xc4700000, 0x00a1c11f, 0x91b00fac, 0, 0x00700000,
            0x007b0000, (META >> 16) as u32];
        let t = Tsharp::decode(&words);
        assert_eq!(texture_write_bytes(&words).unwrap().len, 0x630000);
        let boundary = A + 0x630000;
        for (partner, compressed, meta, expected) in [
            (boundary, false, None, true),
            (boundary - 0x10000, false, None, false), // Last padded tile, beyond tight width * height.
            (boundary, true, Some(META + 0x9000), true),
            (boundary, true, Some(META + 0x8000), false),
            (boundary, true, Some(A + 0x620000), false),
            (boundary, true, None, false),
        ] {
            let mut s = std::mem::ManuallyDrop::new(NativeImages::new());
            let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 71, width: 2560, height: 1440,
                levels: 1, slices: 1, linear_pitch: None }).unwrap();
            let mut owner = entry(A, layout, 1, 1, Made::Color);
            owner.width = 2560;
            owner.height = 1440;
            owner.format = vk::Format::R16G16B16A16_SFLOAT;
            owner.dcc = true;
            s.surf_insert(A, owner);
            let mut p = entry(partner, layout_of(27, 512, 512, 1, 1), 1, 1, Made::Color);
            p.dcc = compressed;
            s.surf_insert(partner, p);
            s.link_overlaps(A);
            if let Some(m) = meta { s.meta_note_dcc(partner, m, 0x1000); }
            s.old_levels(partner, 0, 0, (0, 1));
            let key = (partner, 0, 0);
            let before = s.contents.ledger.homes.pieces(partner, partner + 0x10000);
            assert!(!before.is_empty() && s.contents.ledger.cover_full(&key));
            s.refused_storage_write(&t);
            assert!(s.contents.ledger.refused.contains(&(A, 0, 0)));
            assert_eq!(s.contents.ledger.cover_full(&key), expected, "{partner:x} {meta:x?}");
            assert_eq!(s.contents.ledger.recorded.contains(&key), expected);
            if expected {
                assert_eq!(s.contents.ledger.homes.pieces(partner, partner + 0x10000), before);
                assert!(s.contents.ledger.homes.all_of(A, boundary, |h| matches!(h, Home::Unknown(_))));
                s.refused_storage_write(&t);
                assert!(s.contents.ledger.cover_full(&key));
                // The level/layer key is identical. A descriptor with unproven DCC must take the original cut.
                let mut bad = words;
                bad[7] = 0;
                s.refused_storage_write(&Tsharp::decode(&bad));
                assert!(!s.contents.ledger.cover_full(&key));
            }
            s.active.surfaces.clear();
        }
    }

    #[test]
    fn a_refused_write_reaches_the_same_subresources() {
        let (mut s, a, b) = pair();
        s.refused_write_levels(a, 0, 0, (2, 1));
        assert_eq!(unproven(&s, b, 0, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert_eq!(unproven(&s, b, 1, 1), None);
        assert_eq!(unproven(&s, b, 0, 0), None);
        done(s);
    }

    #[test]
    fn an_unknown_extent_unproves_the_whole_partner() {
        let (mut s, a, b) = pair();
        // A write that names no level (the old rule: `mark_written` itself is a write of the whole surface's extent, `alias_wrote_part`).
        s.alias_write_extent(a, None);
        for (l, y) in [(0, 0), (1, 0), (3, 0), (0, 1), (2, 1)] {
            assert_eq!(unproven(&s, b, l, y), Some((hole::IMAGE_CONTENTS_UNPROVEN, l)), "level {l} layer {y}");
        }
        assert!(s.active.surfaces[&b].created_holes);
        done(s);
        // A written image whose layers are not all in the image.
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (2, 4));
        assert_eq!(unproven(&s, b, 3, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
        done(s);
        // A partner whose layers have no stride: no subresource has bytes, the whole image is the answer.
        let (mut s, a, b) = pair();
        s.active.surfaces.get_mut(&b).unwrap().slice = None;
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 3, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
        done(s);
        // A written image whose layout is not known (only its layer stride): every level of the layer is reached.
        let (mut s, a, b) = pair();
        s.active.surfaces.get_mut(&a).unwrap().layout = Err(Refusal::SliceXorUnmodeled);
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 3, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
        assert_eq!(unproven(&s, b, 3, 1), None);
        done(s);
    }

    #[test]
    fn a_write_that_reaches_no_byte_of_the_partner_changes_nothing() {
        let (mut s, a, b) = pair();
        // The writer's layer 0 is under no byte of the partner.
        s.old_levels(a, 0, 3, (0, 1));
        assert!(s.active.surfaces[&b].alias_holes.is_empty() && !s.active.surfaces[&b].created_holes && s.active.surfaces[&b].pending.is_empty());
        for l in 0..4 {
            for y in 0..2 {
                assert_eq!(unproven(&s, b, l, y), None);
                assert!(s.contents.ledger.recorded.contains(&(b, l, y)), "the recorded write of level {l} layer {y} still proves it");
            }
        }
        // A surface that shares no byte with another has no partner: nothing marked.
        let mut t = NativeImages::new();
        t.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        t.link_overlaps(A);
        t.old_levels(A, 0, 0, (0, 1));
        assert!(t.active.surfaces[&A].alias_holes.is_empty());
        done(t);
        done(s);
    }

    #[test]
    fn a_repeat_of_a_write_is_skipped_and_another_extent_is_not() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (1, 1));
        s.contents.ledger.record_levels(b, 0, 3, (0, 2));
        // The same extent again: nothing between, so nothing to do (the rows stay).
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 0, 0), None);
        // Another level of the same surface reaches another subresource.
        s.old_levels(a, 1, 1, (1, 1));
        assert_eq!(unproven(&s, b, 1, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 1)));
        assert_eq!(unproven(&s, b, 2, 0), None);
        done(s);
    }

    #[test]
    fn a_recorded_write_of_the_partner_proves_its_subresource_again() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (2, 1));
        assert_eq!(unproven(&s, b, 0, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        s.old_levels(b, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 0, 1), None);
        done(s);
    }

    #[test]
    fn a_target_is_named_when_the_write_reaches_it_and_not_when_it_misses() {
        let ss = chain().slice_size;
        let t = A + ss;
        let mk = || {
            let mut s = NativeImages::new();
            s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
            s.surf_insert(t, entry(t, layout_of(27, 256, 256, 1, 1), 1, 1, Made::Color));
            s.link_overlaps(A);
            s.link_overlaps(t);
            s
        };
        // The target is one level and one layer on the first 256 KiB of the writer's layer 1: the tail block and the small levels.
        // Level 0 of that layer lies after them.
        let mut s = mk();
        s.old_levels(A, 0, 0, (1, 1));
        assert!(s.start_holes(t).is_empty());
        s.old_levels(A, 1, 1, (1, 1));
        assert_eq!(s.start_holes(t).into_iter().map(|h| h.name).collect::<Vec<_>>(), vec![hole::IMAGE_CONTENTS_UNPROVEN.to_string()]);
        done(s);
        let mut s = mk();
        s.mark_written(A);
        assert_eq!(s.start_holes(t).len(), 1);
        done(s);
    }

    #[test]
    fn a_linear_surface_and_a_volume_are_one_level_of_their_whole_slice() {
        let lin = layout_of(0, 256, 64, 1, 1);
        let e = entry(A, lin, 1, 1, Made::Texture);
        assert_eq!(e.level_span(0), (0, e.slice.unwrap()));
        assert_eq!(e.reach(Some((0, 0, (0, 1)))), Reach::Spans(vec![(A, A + e.slice.unwrap())]));
        // Past the image: unknown.
        assert_eq!(e.reach(Some((0, 1, (0, 1)))), Reach::Unknown);
        assert_eq!(e.reach(Some((0, 0, (0, 2)))), Reach::Unknown);
        assert_eq!(e.reach(None), Reach::Unknown);
        let vol = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 64, height: 64, levels: 1, slices: 8, linear_pitch: None });
        if let Ok(v) = vol {
            let e = entry(A, v, 1, 1, Made::Texture);
            assert_eq!(e.reach(Some((0, 0, (0, 1)))), Reach::Spans(vec![(A, A + e.slice.unwrap())]));
        }
    }

    #[test]
    fn a_creation_over_written_bytes_takes_what_the_writers_reached() {
        let ss = chain().slice_size;
        let b = A + ss;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.link_overlaps(A);
        // No partner yet written: nothing is taken.
        s.surf_insert(b, entry(b, chain(), 4, 2, Made::Texture));
        s.link_overlaps(b);
        assert_eq!(s.marks_at_creation(b), None);
        // A recorded write of the writer's layer 1, level 1.
        s.contents.ledger.record_levels(A, 1, 1, (1, 1));
        assert_eq!(s.marks_at_creation(b), Some(Marks::Cells([(1, 0)].into_iter().collect())));
        // Plus a refused write of layer 2, level 0.
        s.contents.ledger.refuse_levels(A, 0, 0, (2, 1));
        assert_eq!(s.marks_at_creation(b), Some(Marks::Cells([(1, 0), (0, 1)].into_iter().collect())));
        // A writer known only by its attempt, or one an earlier frame made: the whole image.
        s.contents.ledger.attempt(A);
        s.contents.ledger.attempted.insert((A, 2));
        assert_eq!(s.marks_at_creation(b), Some(Marks::Whole));
        s.contents.ledger.attempted.remove(&(A, 2));
        s.active.surfaces.get_mut(&A).unwrap().native_made = true;
        assert_eq!(s.marks_at_creation(b), Some(Marks::Whole));
        done(s);
    }

    /// The writer W at `A` has two layers, both written at level 0, so its layer 0 and layer 1 each have a row of level 0. P (another
    /// base) lies over W's level 0 bytes of layer 0 and writes its tail level (`p_writes`), which meets only W's cell (0, 0). C is
    /// then made from the save over the next bytes of that same cell: not P's bytes, not layer 1. W wrote those bytes and the save
    /// does not hold them, so C's tail level is unproven whether or not P's write took W's row of (0, 0).
    /// Returns what a read of C's tail level names, and whether P's write took exactly W's row of (0, 0). (The images hold null
    /// handles: the state is dropped before anything is asserted.)
    fn l1_scenario(p_writes: bool) -> (Option<(&'static str, u32)>, bool) {
        let e0 = entry(A, chain(), 4, 2, Made::Texture);
        let (ss, l0, tail) = (e0.slice.unwrap(), e0.level_span(0).0, e0.level_span(3).1);
        let (p, c) = (A + l0, A + l0 + tail);
        assert!(l0 + 2 * tail <= ss, "the tail blocks of P and C lie inside W's layer 0 level 0 bytes");
        let mut rows_ok = true;
        let mut s = NativeImages::new();
        s.surf_insert(A, e0);
        s.link_overlaps(A);
        s.old_levels(A, 0, 0, (0, 2));
        s.surf_insert(p, entry(p, chain(), 4, 1, Made::Texture));
        s.link_overlaps(p);
        if p_writes {
            s.old_levels(p, 3, 3, (0, 1));
            rows_ok = !s.contents.ledger.recorded.contains(&(A, 0, 0)) && s.contents.ledger.recorded.contains(&(A, 0, 1));
        }
        s.surf_insert(c, entry(c, chain(), 4, 1, Made::Texture));
        s.link_overlaps(c);
        if let Some(marks) = s.marks_at_creation(c) {
            s.apply_marks(c, marks);
        }
        let read = unproven(&s, c, 3, 0);
        done(s);
        (read, rows_ok)
    }

    #[test]
    fn m18_control_a_creation_over_bytes_a_writer_reached_is_marked_when_no_alias_write_dropped_its_row() {
        let (read, _) = l1_scenario(false);
        assert_eq!(read, Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
    }

    #[test]
    fn m18_a_creation_over_bytes_a_writer_reached_is_marked_after_an_alias_write_dropped_its_row() {
        let (read, rows_ok) = l1_scenario(true);
        assert!(rows_ok, "P's write took W's row of (0, 0) only");
        assert_eq!(read, Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
    }

    #[test]
    fn m18_the_rows_an_alias_write_dropped_go_with_the_rows_of_their_base() {
        let ss = chain().slice_size;
        let b = A + ss;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.surf_insert(b, entry(b, chain(), 4, 2, Made::Texture));
        s.link_overlaps(A);
        s.link_overlaps(b);
        s.contents.ledger.record_levels(b, 0, 0, (0, 2));
        s.old_levels(A, 0, 0, (1, 1));
        let dropped: Vec<_> = s.contents.ledger.dropped.iter().copied().collect();
        let rows = s.contents.ledger.take_rows(b);
        let after_take: Vec<_> = s.contents.ledger.dropped.iter().copied().collect();
        s.contents.ledger.put_rows(b, rows);
        let after_put: Vec<_> = s.contents.ledger.dropped.iter().copied().collect();
        done(s);
        assert_eq!(dropped, vec![(b, 0, 0)], "only the row the write met was dropped");
        assert!(after_take.is_empty(), "taken with the rows of its base");
        assert_eq!(after_put, dropped, "put back with them");
    }

    /// A store-only view owns none of the holes of the old bytes it makes the image over: every one is deferred, but the refusal of
    /// a surface whose layout is not known (about where its bytes lie). A view that reads names every one now, as it did.
    #[test]
    fn a_store_only_maker_defers_every_hole_of_the_old_bytes() {
        let names = || vec![name::TEXTURE_DCC.to_string(), hole::READ_BEFORE_WRITE.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string(), "layout_refused".to_string()];
        assert_eq!(defer_start_holes(names(), false, Some("layout_refused")), (names(), Vec::new()));
        let (now, held) = defer_start_holes(names(), true, Some("layout_refused"));
        assert_eq!(now, vec!["layout_refused".to_string()]);
        assert_eq!(held, vec![name::TEXTURE_DCC.to_string(), hole::READ_BEFORE_WRITE.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()]);
        assert_eq!(defer_start_holes(names(), true, None), (Vec::new(), names()));
        assert_eq!(defer_start_holes(Vec::new(), true, None), (Vec::new(), Vec::new()));
    }

    /// The deferred holes are named by the first read that reaches a (level, layer) the ledger finds unproven, once; a read of
    /// what a recorded write covers names nothing, and an image that has none deferred is not asked.
    #[test]
    fn a_read_names_the_deferred_holes_only_where_the_ledger_finds_it_unproven() {
        let held = || vec![hole::READ_BEFORE_WRITE.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()];
        let make = || {
            let mut s = NativeImages::new();
            let mut e = entry(A, chain(), 4, 2, Made::Texture);
            e.created_holes = true;
            e.deferred = held();
            s.surf_insert(A, e);
            s.contents.ledger.named.insert(A);
            // The store-only view's command ran: level 0 of layer 0 is recorded.
            s.contents.ledger.record_levels(A, 0, 0, (0, 1));
            s
        };
        // A read of the level the store wrote: proven, nothing named, the holes stay deferred.
        let mut s = make();
        assert_eq!(s.take_deferred_holes(A, A, 0, 0, (0, 1)), None);
        assert_eq!(s.active.surfaces[&A].deferred, held());
        // A read of a level no write covered: named once, and the ledger's refusal is the named one, as it was.
        assert_eq!(s.unproven_contents(A, 1, 1, (0, 1)), Some((hole::READ_BEFORE_WRITE, 1)));
        let (names, w, h) = s.take_deferred_holes(A, A, 0, 1, (0, 1)).expect("level 1 is unproven");
        assert_eq!((names, w, h), (held(), 512, 512));
        assert_eq!(s.take_deferred_holes(A, A, 0, 1, (0, 1)), None);
        done(s);
        // A layer no write covered.
        let mut s = make();
        assert!(s.take_deferred_holes(A, A, 0, 0, (0, 2)).is_some());
        done(s);
        // A refused writer of the level the store reached: the read is unproven by it.
        let mut s = make();
        s.contents.ledger.refuse_levels(A, 0, 0, (0, 1));
        assert!(s.take_deferred_holes(A, A, 0, 0, (0, 1)).is_some());
        done(s);
        // An image made by a read (nothing deferred): the question is not asked.
        let mut s = make();
        s.active.surfaces.get_mut(&A).unwrap().deferred.clear();
        assert_eq!(s.take_deferred_holes(A, A, 1, 1, (0, 1)), None);
        done(s);
    }

    #[test]
    fn allwhy_delayed_uncovered_read_retains_the_original_initializer_across_frames() {
        use crate::gpu::native_frame::issue::allwhy::{Collect, ReplayDiagnostics};
        use crate::hle::libs::agc_cmd::op::DRAW_INDEX_AUTO;
        use ash::vk::Handle as _;

        let mut store = NativeImages::<ImageDiagnosticsOn>::with_diagnostics();
        let producer = At { queue: 0, submit: 5, packet: 0x2000, seq: 4 };
        let consumer = At { queue: 1, submit: 2, packet: 0x3000, seq: 4 };
        let mut held = entry(A, chain(), 4, 2, Made::Texture);
        held.image = vk::Image::from_raw(1);
        held.created_holes = true;
        held.deferred = vec![name::GPU_IMAGE_SAVED_SPEC_DIFFERS.into()];
        store.observe_image_frame(0);
        store.observe_image_command(producer);
        store.contents.ledger.diagnostics.record(|out| out.note_initial_contents(held.image, &held.deferred));
        store.surf_insert(A, held);
        store.contents.ledger.named.insert(A);
        store.contents.ledger.record_levels(A, 0, 0, (0, 1));
        let mut totals = <Collect as ReplayDiagnostics>::Totals::default();
        let mut frame = Collect::start(&totals, 0);
        let evidence = frame.start(producer, DRAW_INDEX_AUTO);
        store.observe_image_writes(producer.cmd(), true, evidence, None);
        frame.finish(producer, DRAW_INDEX_AUTO, compute::Verdict::Done, None, false, false);
        assert!(!Collect::finish(frame, &mut totals).unwrap().contains(name::GPU_IMAGE_SAVED_SPEC_DIFFERS));

        store.observe_image_frame(1);
        store.observe_image_command(consumer);
        assert!(store.take_deferred_holes(A, A, 0, 0, (0, 1)).is_none());
        assert!(store.take_deferred_holes(A, A, 1, 1, (0, 1)).is_some());
        assert!(store.take_deferred_holes(A, A, 1, 1, (0, 1)).is_none());
        let mut frame = Collect::start(&totals, 1);
        let evidence = frame.start(consumer, DRAW_INDEX_AUTO);
        store.observe_image_writes(consumer.cmd(), true, evidence, None);
        assert!(evidence.contains(name::GPU_IMAGE_SAVED_SPEC_DIFFERS));
        frame.finish(consumer, DRAW_INDEX_AUTO, compute::Verdict::Done, None, false, false);
        let report = Collect::finish(frame, &mut totals).unwrap();
        assert!(report.contains("initial contents frame=0 q0 submit=5 packet=0x2000 seq=4"), "{report}");
        assert!(store.contents.ledger.diagnostics.deferred_contents.is_empty());
        store.active.surfaces.clear();
    }

    /// The bytes of (level, layer) of the surface at `b` (its own layout's span).
    fn cell(s: &NativeImages, b: u64, level: u32, layer: u32) -> (u64, u64) {
        s.active.surfaces[&b].cell_span(level, layer).expect("span")
    }

    #[test]
    fn a_store_through_levels_ends_the_proof_of_a_fill_over_the_bytes_it_wrote_and_no_more() {
        let ss = chain().slice_size;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.fills_add(A, A + 3 * ss, 0);
        let (l0, l1) = (cell(&s, A, 0, 1), cell(&s, A, 1, 1));
        assert_eq!(s.fill_over(l0.0, l0.1), Some(0));
        // A store of level 0 of layer 1: no image made there later is a clear of those bytes.
        s.old_levels(A, 0, 0, (1, 1));
        assert_eq!(s.fill_over(l0.0, l0.1), None, "the bytes written");
        // The fill still stands over the rest: the other levels of that layer and the other layers.
        assert_eq!(s.fill_over(l1.0, l1.1), Some(0));
        assert_eq!(s.fill_over(A, A + ss), Some(0));
        assert_eq!(s.fill_over(A + 2 * ss, A + 3 * ss), Some(0));
        assert_eq!(s.fill_over(A, A + 3 * ss), None, "the whole is no longer one fill");
        // A store of the levels between 1 and 2 of layer 2 cuts those too.
        s.old_levels(A, 1, 2, (2, 1));
        let (a, b) = (cell(&s, A, 1, 2), cell(&s, A, 2, 2));
        assert_eq!((s.fill_over(a.0, a.1), s.fill_over(b.0, b.1)), (None, None));
        assert_eq!(s.fill_over(l1.0, l1.1), Some(0));
        done(s);
    }

    #[test]
    fn a_store_that_names_no_level_or_one_past_the_image_cuts_the_fill_over_the_whole_surface() {
        let ss = chain().slice_size;
        for write in [None, Some((0u32, 0u32, (2u32, 4u32)))] {
            let mut s = NativeImages::new();
            s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
            s.fills_add(A, A + 5 * ss, 0xFF);
            match write {
                None => s.mark_written(A),
                Some((lo, hi, layers)) => s.old_levels(A, lo, hi, layers),
            }
            assert_eq!(s.fill_over(A, A + ss), None);
            assert_eq!(s.fill_over(A + 2 * ss, A + 3 * ss), None);
            // Past the surface's own memory the fill stands.
            assert_eq!(s.fill_over(A + 3 * ss, A + 5 * ss), Some(0xFF));
            done(s);
        }
    }

    #[test]
    fn a_store_of_another_surface_or_with_no_fill_held_changes_nothing() {
        let ss = chain().slice_size;
        let far = A + 0x4000_0000;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        s.surf_insert(far, entry(far, chain(), 4, 1, Made::Texture));
        s.fills_add(A, A + 3 * ss, 0);
        let before = s.refills.fills.clone();
        s.old_levels(far, 0, 3, (0, 1));
        assert_eq!(s.refills.fills, before, "a store elsewhere leaves the fill");
        // A surface the store does not hold, and one with no range: nothing is cut.
        s.old_levels(far + 0x1000_0000, 0, 0, (0, 1));
        s.active.surfaces.get_mut(&A).unwrap().range = None;
        s.old_levels(A, 0, 0, (0, 1));
        assert_eq!(s.refills.fills, before);
        // No fill held: the held list stays empty.
        let mut e = NativeImages::new();
        e.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        e.old_levels(A, 0, 3, (0, 3));
        assert!(e.refills.fills.is_empty());
        done(e);
        done(s);
    }

    /// An image whose frame-start contents are named holes (`created_holes`), as one made by a store-only view is.
    fn holed(levels: u32, layers: u32) -> NativeImages {
        let mut s = NativeImages::new();
        let mut e = entry(A, chain(), levels, layers, Made::Texture);
        e.created_holes = true;
        s.surf_insert(A, e);
        s
    }

    #[test]
    fn a_store_over_part_of_a_level_proves_only_those_texels() {
        let mut s = holed(4, 1);
        let rect = |x0, x1| Must::Rect { rect: (x0, 0, x1, 1000), extent: (0, 0) };
        // The left half of level 0 (512 x 512): the level is touched, not proven.
        s.mark_written_cover(A, 0, 0, (0, 1), rect(0, 256));
        assert!(s.contents.ledger.recorded.contains(&(A, 0, 0)));
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        // The right half completes it.
        s.mark_written_cover(A, 0, 0, (0, 1), rect(256, 512));
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), None);
        // Level 1 is 256 x 256: the same left half of 256 texels is the whole level.
        s.mark_written_cover(A, 1, 1, (0, 1), rect(0, 256));
        assert_eq!(s.unproven_contents(A, 1, 1, (0, 1)), None);
        // A write that proves nothing touches the level and leaves it as it was.
        s.mark_written_cover(A, 2, 2, (0, 1), Must::Nothing);
        assert!(s.contents.ledger.recorded.contains(&(A, 2, 0)));
        assert_eq!(s.unproven_contents(A, 2, 2, (0, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 2)));
        // A write that proves the whole level does.
        s.old_levels(A, 3, 3, (0, 1));
        assert_eq!(s.unproven_contents(A, 3, 3, (0, 1)), None);
        done(s);
    }

    #[test]
    fn a_draw_of_a_three_layer_view_proves_its_first_layer_only() {
        // The view's first layer gets the rectangle, the others are touched and prove nothing (how `draw.rs` records it).
        let mut s = holed(1, 3);
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect: (0, 0, 512, 512), extent: (0, 0) });
        s.mark_written_cover(A, 0, 0, (1, 2), Must::Nothing);
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), None);
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 3)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert!(s.contents.ledger.recorded.contains(&(A, 0, 2)));
        done(s);
    }

    #[test]
    fn an_initialized_surface_reads_proven_with_no_writer_and_after_a_partial_one() {
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        assert_eq!(s.unproven_contents(A, 0, 3, (0, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        for level in 0..4 {
            s.contents.ledger.initialize_cell((A, level, 0));
        }
        assert_eq!(s.unproven_contents(A, 0, 3, (0, 1)), None);
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect: (0, 0, 8, 8), extent: (0, 0) });
        assert_eq!(s.unproven_contents(A, 0, 3, (0, 1)), None);
        done(s);
    }

    #[test]
    fn a_refused_writer_stays_until_a_write_proves_the_whole_level() {
        let mut s = holed(1, 1);
        s.old_levels(A, 0, 0, (0, 1));
        s.refused_write_levels(A, 0, 0, (0, 1));
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), Some((hole::READ_BEFORE_WRITE, 0)));
        // A store over a part of the level: what the refused writer would have written is not known to be that part.
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect: (0, 0, 512, 256), extent: (0, 0) });
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), Some((hole::READ_BEFORE_WRITE, 0)));
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect: (0, 256, 512, 512), extent: (0, 0) });
        assert_eq!(s.unproven_contents(A, 0, 0, (0, 1)), None);
        done(s);
    }

    #[test]
    fn an_alias_write_takes_the_cover_of_the_cells_it_reaches() {
        let (mut s, a, b) = pair();
        // The partner's cells were proven whole by `pair`; a store over its level 0 takes that proof.
        assert_eq!(unproven(&s, b, 0, 0), None);
        s.old_levels(a, 0, 0, (1, 1));
        assert!(!s.contents.ledger.cover.contains_key(&(b, 0, 0)));
        assert!(s.contents.ledger.cover.contains_key(&(b, 1, 0)), "a level the write did not reach keeps its cover");
        done(s);
    }

    fn covpairs_binding(s: &NativeImages, base: u64) -> Surface {
        let e = &s.active.surfaces[&base];
        Surface {
            base, image: e.image, view: vk::ImageView::null(), format: e.format,
            extent: vk::Extent3D { width: e.width, height: e.height, depth: 1 },
            aspect: e.aspect, image_aspect: e.aspect,
        }
    }

    #[test]
    fn covpairs_an_alias_write_takes_the_cover_and_each_cell_keeps_its_own_reason() {
        let (s, a, b) = pair();
        let mut s = std::mem::ManuallyDrop::new(s);
        s.active.surfaces.get_mut(&b).unwrap().made = Made::Color;
        let target = covpairs_binding(&s, b);
        let read = |s: &NativeImages, layer, r| s.color_attachment_holes(&target, layer, r).into_iter().map(|h| h.name).collect::<Vec<_>>();
        let (left, right, whole) = ((0, 0, 256, 512), (256, 0, 512, 512), (0, 0, 512, 512));
        let alias = [hole::IMAGE_CONTENTS_UNPROVEN];
        s.old_levels(a, 0, 0, (1, 2));
        assert_eq!(read(&s, 0, whole), alias);
        assert_eq!(read(&s, 1, whole), alias);
        s.mark_written_cover(b, 0, 0, (0, 1), Must::Rect { rect: left, extent: (0, 0) });
        assert!(read(&s, 0, left).is_empty());
        assert_eq!(read(&s, 0, whole), alias);
        s.mark_written_cover(b, 0, 0, (0, 1), Must::Rect { rect: right, extent: (0, 0) });
        assert!(read(&s, 0, whole).is_empty());
        assert_eq!(unproven(&s, b, 0, 0), None);
        assert_eq!(read(&s, 1, whole), alias);
        assert!(s.active.surfaces[&b].pending.iter().any(|n| n == hole::IMAGE_CONTENTS_UNPROVEN));
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(read(&s, 0, left), alias);

        s.refused_write_levels(b, 0, 0, (0, 1));
        assert_eq!(read(&s, 0, left), [hole::READ_BEFORE_WRITE, hole::IMAGE_CONTENTS_UNPROVEN]);
        s.mark_written_cover(b, 0, 0, (0, 1), Must::Rect { rect: left, extent: (0, 0) });
        assert!(read(&s, 0, left).is_empty());
        assert_eq!(read(&s, 0, whole).first().map(String::as_str), Some(hole::READ_BEFORE_WRITE));
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::READ_BEFORE_WRITE, 0)));
        s.active.surfaces.get_mut(&b).unwrap().device_value = vec![(1, 2)];
        s.contents.ledger.initialize_cell((b, 0, 1));
        s.old_levels(a, 0, 0, (2, 1));
        assert!(read(&s, 1, whole).is_empty(), "an alias write cannot change an initialized sparse device-value layer");
        assert!(read(&s, 0, (512, 0, 512, 100)).is_empty(), "an empty area reads nothing");
        assert_eq!(read(&s, 0, (512, 0, 600, 100)), alias, "a LOAD outside the attachment extent cannot be proved");
        done(std::mem::ManuallyDrop::into_inner(s));
    }

    #[test]
    fn covpairs_a_different_shape_cannot_use_the_parked_images_cover() {
        use crate::gpu::native_frame::images::ledger::{AskedShape, family_of};
        let mut s = std::mem::ManuallyDrop::new(NativeImages::new());
        let a = entry(A, layout_of(27, 512, 512, 1, 1), 1, 1, Made::Color);
        let mut b = entry(A, layout_of(27, 256, 512, 1, 1), 1, 1, Made::Color);
        b.width = 256;
        b.created_holes = true;
        let shape_a = AskedShape { family: family_of(&a), stencil: false, plane_of_held: false, write: true };
        let shape_b = AskedShape { family: family_of(&b), ..shape_a };
        s.surf_insert(A, a);
        let rect = (0, 0, 128, 512);
        let target_a = covpairs_binding(&s, A);
        s.apply_marks(A, Marks::Cells([(0, 0)].into_iter().collect()));
        s.mark_written_cover(A, 0, 0, (0, 1), Must::Rect { rect, extent: (0, 0) });
        assert!(s.color_attachment_holes(&target_a, 0, rect).is_empty());
        assert_eq!(s.reshape(A, &shape_b), Ok(Some(true)));
        assert_eq!(s.color_attachment_holes(&target_a, 0, rect)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        s.surf_insert(A, b);
        let target_b = covpairs_binding(&s, A);
        assert_eq!(s.color_attachment_holes(&target_b, 0, rect)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        assert_eq!(s.reshape(A, &shape_a), Ok(None));
        assert!(s.color_attachment_holes(&target_a, 0, rect).is_empty());
        assert_eq!(s.color_attachment_holes(&target_a, 0, (0, 0, 512, 512))[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        assert_eq!(s.color_attachment_holes(&target_b, 0, rect)[0].name, hole::IMAGE_CONTENTS_UNPROVEN);
        s.contents.parked.clear();
        done(std::mem::ManuallyDrop::into_inner(s));
    }

    /// The homes table after a write: the pieces over `[lo, hi)`.
    fn homes_over(s: &NativeImages, lo: u64, hi: u64) -> Vec<(u64, u64, Home, u64)> {
        s.contents.ledger.homes.pieces(lo, hi)
    }

    #[test]
    fn a_write_puts_the_cells_it_reached_in_the_homes_table_in_the_order_of_the_writes() {
        let (mut s, a, b) = pair();
        let ea = s.active.surfaces[&a].cell_span(0, 1).unwrap();
        s.old_levels(a, 0, 0, (1, 1));
        let first = homes_over(&s, ea.0, ea.1);
        assert_eq!(first.len(), 1);
        assert_eq!((first[0].0, first[0].1, first[0].2), (ea.0, ea.1, Home::Cell { base: a, level: 0, layer: 1 }));
        // The partner's layer 0 level 0 lies on the same bytes: its write is the newer home of them.
        s.old_levels(b, 0, 0, (0, 1));
        let second = homes_over(&s, ea.0, ea.1);
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].2, Home::Cell { base: b, level: 0, layer: 0 });
        assert!(second[0].3 > first[0].3, "later in the one write clock");
        // A level the writes did not reach has no home.
        let other = s.active.surfaces[&a].cell_span(1, 1).unwrap();
        assert!(homes_over(&s, other.0, other.1).is_empty());
        done(s);
    }

    #[test]
    fn public_refusals_never_let_a_skipped_surface_supply_a_later_read() {
        for kind in 0..4 {
            let (mut s, a, _) = pair();
            let (lo, hi) = s.active.surfaces[&a].cell_span(0, 2).unwrap();
            let own = Home::Cell { base: a, level: 0, layer: 2 };
            s.old_levels(a, 0, 0, (2, 1));
            let first = homes_over(&s, lo, hi);
            assert_eq!((first.len(), first[0].2), (1, own));
            match kind {
                0 => s.refused_write(a),
                1 => s.refused_write_levels(a, 0, 0, (2, 1)),
                2 => s.refuse_color_area(a, 0, (2, 1), (0, 0, 1, 1)),
                _ => s.refused_depth_levels(a, 0, 0, (2, 1), vk::ImageAspectFlags::DEPTH),
            }
            let lost = homes_over(&s, lo, hi);
            assert_eq!((lost.len(), lost[0].2), (1, Home::Unknown(hole::READ_BEFORE_WRITE)), "route {kind}");
            assert!(lost[0].3 > first[0].3);
            s.old_levels(a, 0, 0, (2, 1));
            let replacement = homes_over(&s, lo, hi);
            assert_eq!((replacement.len(), replacement[0].2), (1, own));
            assert!(replacement[0].3 > lost[0].3);
            done(s);
        }
    }

    #[test]
    fn a_skipped_write_never_names_its_own_cell_as_the_home_and_is_never_a_repeat() {
        let (mut s, a, b) = pair();
        let ea = s.active.surfaces[&a].cell_span(0, 2).unwrap();
        let own = Home::Cell { base: a, level: 0, layer: 2 };
        let extent = Some((0, 0, (2, 1)));
        // Negative: the skipped writer's bytes are nobody's, and the partner over them is unproven as by any write.
        s.alias_refused_extent(a, extent);
        let skipped = homes_over(&s, ea.0, ea.1);
        assert_eq!((skipped.len(), skipped[0].2), (1, Home::Unknown(hole::READ_BEFORE_WRITE)));
        assert!(homes_over(&s, 0, u64::MAX).iter().all(|p| p.2 != own));
        assert_eq!(unproven(&s, b, 0, 1), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        // Positive control: a write of the same extent through the non-skip path names the writer's cell, later in the clock.
        s.old_levels(a, 0, 0, (2, 1));
        let written = homes_over(&s, ea.0, ea.1);
        assert_eq!((written.len(), written[0].2), (1, own));
        assert!(written[0].3 > skipped[0].3);
        // A skip right after that write of the same extent is not a repeat: the bytes are lost again, at a newer stamp.
        s.alias_refused_extent(a, extent);
        let again = homes_over(&s, ea.0, ea.1);
        assert_eq!(again[0].2, Home::Unknown(hole::READ_BEFORE_WRITE));
        assert!(again[0].3 > written[0].3);
        // And the next write of it is not skipped as a repeat of the earlier one: its cell is the home again.
        s.old_levels(a, 0, 0, (2, 1));
        assert_eq!(homes_over(&s, ea.0, ea.1)[0].2, own);
        done(s);
    }

    #[test]
    fn a_write_that_names_no_level_puts_the_whole_range_and_a_long_chain_puts_spans() {
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 3, Made::Texture));
        let (lo, len) = s.active.surfaces[&A].range.unwrap();
        s.alias_write_extent(A, None);
        assert_eq!(homes_over(&s, 0, u64::MAX).iter().map(|p| (p.0, p.1, p.2)).collect::<Vec<_>>(), vec![(lo, lo + len, Home::Surface { base: A })]);
        done(s);
        // 4 levels of 100 layers is 400 cells, past the limit: one piece per layer span, not one per cell.
        let mut t = NativeImages::new();
        t.surf_insert(A, entry(A, chain(), 4, 100, Made::Texture));
        t.old_levels(A, 0, 3, (0, 100));
        let got = homes_over(&t, 0, u64::MAX);
        assert!(!got.is_empty() && got.len() <= 100, "{}", got.len());
        assert!(got.iter().all(|p| p.2 == Home::Surface { base: A }));
        done(t);
    }

    #[test]
    fn a_write_through_a_surface_with_no_layout_has_no_span_to_put_and_is_counted() {
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        s.active.surfaces.get_mut(&A).unwrap().range = None;
        s.old_levels(A, 0, 0, (0, 1));
        assert!(s.contents.ledger.homes.is_empty());
        assert_eq!(s.contents.ledger.homes.unplaced, 1);
        done(s);
    }

    /// Mem-0014: a write through a surface whose layout gives no bytes reached bytes of unknown place, so every other surface is
    /// unproven whole, wherever its own bytes lie; a write through a surface with a layout still touches only the partners it meets.
    #[test]
    fn a_write_through_a_surface_with_no_layout_unproves_every_other_surface() {
        let ss = chain().slice_size;
        let (near, far) = (A + ss, A + 64 * ss);
        let build = || {
            let mut s = NativeImages::new();
            s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
            s.surf_insert(near, entry(near, chain(), 4, 1, Made::Texture));
            s.surf_insert(far, entry(far, chain(), 4, 1, Made::Texture));
            for b in [A, near, far] {
                s.link_overlaps(b);
            }
            s.contents.ledger.record_levels(near, 0, 3, (0, 1));
            s.contents.ledger.record_levels(far, 0, 3, (0, 1));
            s
        };
        // The case that changes nothing: A has its layout, the writes of its level 0 reach none of the other two (they lie past its bytes).
        let mut s = build();
        s.old_levels(A, 0, 0, (0, 1));
        assert_eq!(s.contents.ledger.homes.unplaced, 0);
        for b in [near, far] {
            assert_eq!(unproven(&s, b, 0, 0), None, "{b:#x}");
        }
        done(s);
        // No layout: the write reached unknown bytes. Every other surface, near or far, is unproven at every level, its recorded rows
        // are taken (a recorded write of its own proves it again), and the surface itself is not marked by its own write.
        let mut s = build();
        s.active.surfaces.get_mut(&A).unwrap().range = None;
        s.old_levels(A, 0, 0, (0, 1));
        assert_eq!(s.contents.ledger.homes.unplaced, 1);
        for b in [near, far] {
            for l in 0..4 {
                assert_eq!(unproven(&s, b, l, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, l)), "{b:#x} level {l}");
            }
            assert!(s.contents.ledger.recorded.range((b, 0, 0)..=(b, u32::MAX, u32::MAX)).next().is_none());
        }
        assert!(!s.active.surfaces[&A].created_holes);
        // The same write again, nothing put since, is a repeat: it is not counted again. A recorded write of `far` proves it again.
        s.old_levels(A, 0, 0, (0, 1));
        assert_eq!(s.contents.ledger.homes.unplaced, 1);
        s.old_levels(far, 0, 3, (0, 1));
        assert_eq!(unproven(&s, far, 0, 0), None, "its own recorded write is proven again");
        // A store of one surface only has no one to take from.
        let mut one = NativeImages::new();
        one.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        one.active.surfaces.get_mut(&A).unwrap().range = None;
        one.old_levels(A, 0, 0, (0, 1));
        assert_eq!(one.contents.ledger.homes.unplaced, 1);
        done(one);
        done(s);
    }

    /// Mem-0018 and mem-0127 through the hooks the walk calls (`ImageStore::memory_written`, `ImageStore::skipped_wrote`).
    #[test]
    fn the_walks_buffer_and_skipped_writes_put_their_homes_and_a_repeat_after_them_is_not_one() {
        let (mut s, a, _b) = pair();
        let span = GuestRange { base: 0x7000_0000, len: 0x2000 };
        s.old_levels(a, 0, 0, (1, 1));
        let key = (s.canon(a), Some((0, 0, (1, 1))));
        assert!(s.contents.ledger.homes.is_repeat(key));
        ImageStore::memory_written(&mut s, span);
        assert_eq!(homes_over(&s, span.base, span.base + span.len).iter().map(|p| (p.0, p.1, p.2)).collect::<Vec<_>>(), vec![(span.base, span.base + span.len, Home::Arena)]);
        assert!(!s.contents.ledger.homes.is_repeat(key), "a buffer write between two writes of one surface: the second is not a repeat");
        let at = s.contents.ledger.homes.puts;
        s.old_levels(a, 0, 0, (1, 1));
        assert!(s.contents.ledger.homes.puts > at, "the write puts its cells again");
        // A skipped writer's span is nobody's the engine proves; a recorded buffer write after it is the arena's again.
        ImageStore::skipped_wrote(&mut s, span, false, &[]);
        assert_eq!(s.contents.ledger.homes.unknown_over(span.base, span.base + span.len), Some(hole::READ_BEFORE_WRITE));
        ImageStore::memory_written(&mut s, GuestRange { base: span.base, len: 0x1000 });
        assert_eq!(s.contents.ledger.homes.unknown_over(span.base, span.base + 0x1000), None);
        assert_eq!(s.contents.ledger.homes.unknown_over(span.base, span.base + span.len), Some(hole::READ_BEFORE_WRITE), "the part not written again is still nobody's");
        // A write of no bytes puts nothing.
        let puts = s.contents.ledger.homes.puts;
        ImageStore::memory_written(&mut s, GuestRange { base: span.base, len: 0 });
        assert_eq!(s.contents.ledger.homes.puts, puts);
        done(s);
    }

    /// Mem-0018: an image made over bytes a recorded buffer write put in the arena is not marked by it (the arena holds what the save
    /// and the buffer wrote; the refill of such a cell is step 2), while one made over a skipped writer's bytes is, at those cells.
    #[test]
    fn an_image_made_over_a_buffer_write_is_not_marked_and_one_made_over_a_skipped_write_is() {
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 2, Made::Texture));
        let c = s.active.surfaces[&A].cell_span(0, 1).unwrap();
        let r = GuestRange { base: c.0, len: c.1 - c.0 };
        ImageStore::memory_written(&mut s, r);
        assert_eq!(s.marks_at_creation(A), None);
        ImageStore::skipped_wrote(&mut s, r, true, &[]);
        assert_eq!(s.marks_at_creation(A), Some(Marks::Cells([(0, 1)].into_iter().collect())));
        done(s);
    }

    #[test]
    fn a_repeat_of_the_last_write_of_a_frame_puts_nothing_and_a_new_frame_reports_it_again() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (1, 1));
        let puts = s.contents.ledger.homes.puts;
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(s.contents.ledger.homes.puts, puts, "the same write again, nothing between: no new home");
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        // The frame ends (`begin_frame` makes the ledger new), the partner is made again from the save (nothing marked on it), and
        // the same surface is the first to write in the new frame: it is not a repeat, the partner is marked again (mem-0016).
        s.contents.ledger = WriteLedger::default();
        s.active.surfaces.get_mut(&b).unwrap().alias_holes.clear();
        s.contents.ledger.initialize_cell((b, 0, 0));
        assert_eq!(unproven(&s, b, 0, 0), None);
        s.old_levels(a, 0, 0, (1, 1));
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert!(s.contents.ledger.homes.puts > 0);
        done(s);
    }

    /// gfx#1395 (pm11si L1892-1893): the ledger stamped a recorded write of every layer while the table kept the fill's Arena home. A write
    /// of a surface not held puts nothing and is no key to repeat, and a new image made at the base is no repeat either: the next write of
    /// the same extent puts its own cells. Negative controls: the not-held write leaves the fill the home, a true repeat puts nothing.
    #[test]
    fn a_write_that_put_nothing_or_a_new_image_since_is_no_repeat_and_puts_its_cells() {
        let mut s = NativeImages::new();
        let ext = Some((0, 0, (0, 2)));
        let key = (A, ext);
        let held = entry(A, chain(), 4, 2, Made::Texture);
        let cells = [held.cell_span(0, 0).unwrap(), held.cell_span(0, 1).unwrap()];
        let span = GuestRange { base: cells[0].0, len: cells[1].1 - cells[0].0 };
        ImageStore::memory_written(&mut s, span);
        // Recorded while the surface is not held: no span the table can put.
        s.alias_wrote(A, ext);
        assert!(!s.contents.ledger.homes.is_repeat(key), "a write that put nothing is no key to repeat");
        assert!(homes_over(&s, span.base, span.base + span.len).iter().all(|p| p.2 == Home::Arena), "nothing put: the fill stays the home");
        // Held again with no home of its own put between: the same write puts its cells.
        s.surf_insert(A, held);
        s.alias_wrote(A, ext);
        for (y, &(a, b)) in cells.iter().enumerate() {
            assert_eq!(homes_over(&s, a, b).iter().map(|p| (p.0, p.1, p.2)).collect::<Vec<_>>(), vec![(a, b, Home::Cell { base: A, level: 0, layer: y as u32 })]);
        }
        let puts = s.contents.ledger.homes.puts;
        s.alias_wrote(A, ext);
        assert_eq!(s.contents.ledger.homes.puts, puts, "the same image, nothing between: a repeat puts nothing");
        // `link_overlaps` runs for every image made: the write after it is no repeat.
        s.link_overlaps(A);
        s.alias_wrote(A, ext);
        assert!(s.contents.ledger.homes.puts > puts, "a new image at the base: its write puts its cells again");
        done(s);
    }

    /// The last key names a surface, not its image: an entry replaced at the base by another shape (nothing put between, no link) is no
    /// repeat, since the table does not name the cells the write now reaches.
    #[test]
    fn a_repeat_needs_the_table_to_still_name_the_cells_the_write_reaches() {
        let mut s = NativeImages::new();
        let ext = Some((0, 0, (1, 1)));
        s.surf_insert(A, entry(A, chain(), 4, 2, Made::Texture));
        s.alias_wrote(A, ext);
        let old = s.active.surfaces[&A].cell_span(0, 1).unwrap();
        let wide = entry(A, layout_of(27, 1024, 1024, 4, 1), 4, 2, Made::Texture);
        let new = wide.cell_span(0, 1).unwrap();
        assert_ne!(old, new);
        s.surf_insert(A, wide);
        assert!(s.contents.ledger.homes.is_repeat((A, ext)), "the key alone still says repeat");
        s.alias_wrote(A, ext);
        assert_eq!(homes_over(&s, new.0, new.1).iter().map(|p| (p.0, p.1, p.2)).collect::<Vec<_>>(), vec![(new.0, new.1, Home::Cell { base: A, level: 0, layer: 1 })]);
        done(s);
    }

    #[test]
    fn a_write_through_another_surface_over_a_parked_image_stops_it_coming_back() {
        let ask = family_of(&entry(A, chain(), 4, 1, Made::Texture));
        let held = HeldShape { family: Family { width: 1024, ..ask }, stencil: false, wrote: false, recorded: false };
        let read = AskedShape { family: ask, stencil: false, plane_of_held: false, write: false };
        let (mut s, a, b) = pair();
        let ss = chain().slice_size;
        let far = A + 64 * ss;
        for base in [b, far] {
            s.contents.parked.entry(base).or_default().push(Parked { e: entry(base, chain(), 4, 1, Made::Texture), rows: Rows::default(), shadowed: false });
        }
        let facts = |s: &NativeImages, base: u64| s.contents.parked[&base].iter().map(|p| (family_of(&p.e), p.shadowed)).collect::<Vec<_>>();
        assert_eq!(reshape_of(&held, &read, &facts(&s, b)), Reshape::Restore(0), "before any write the parked image is the memory's");
        // The writer at A reaches the partner's bytes (its layer 1); the parked image at b lies on them. The one at `far` does not.
        s.old_levels(a, 0, 0, (1, 1));
        assert!(s.contents.parked[&b][0].shadowed);
        assert!(!s.contents.parked[&far][0].shadowed, "a write elsewhere changes nothing");
        assert_eq!(reshape_of(&held, &read, &facts(&s, b)), Reshape::Refuse);
        assert_eq!(reshape_of(&held, &AskedShape { write: true, ..read }, &facts(&s, b)), Reshape::Replace(0));
        assert_eq!(reshape_of(&held, &read, &facts(&s, far)), Reshape::Restore(0));
        s.contents.parked.clear();
        done(s);
    }

    #[test]
    fn wave4_h_same_base_write_shadows_parked_footprint() {
        use ash::vk::Handle as _;
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        let mut old = entry(A, chain(), 4, 2, Made::Texture);
        old.image = vk::Image::from_raw(42);
        let end = A + old.range.unwrap().1;
        s.contents.parked.entry(A).or_default().push(Parked { e: old, rows: Rows::default(), shadowed: false });
        s.shadow_parked_by(A, &[(end, end + 4)]);
        assert!(!s.contents.parked[&A][0].shadowed);
        s.shadow_parked_by(A, &[(A - 4, A + 4), (end, end + 4)]);
        assert!(s.contents.parked[&A][0].shadowed);
        assert_eq!(s.contents.parked_shadow[&(A, 42)], [(A, A + 4)]);
        s.contents.parked.clear();
        s.contents.parked_shadow.clear();
        done(s);
    }

    #[test]
    fn an_image_made_over_bytes_a_skipped_writer_would_have_written_is_unproven_there_only() {
        // The writer's image was never made in the store: only the skipped command's span is known (mem-0127).
        let mut s = NativeImages::new();
        s.surf_insert(A, entry(A, chain(), 4, 2, Made::Texture));
        assert_eq!(s.marks_at_creation(A), None, "nothing was skipped over it");
        let c = s.active.surfaces[&A].cell_span(1, 1).unwrap();
        ImageStore::skipped_wrote(&mut s, GuestRange { base: c.0, len: c.1 - c.0 }, false, &[]);
        assert_eq!(s.marks_at_creation(A), Some(Marks::Cells([(1, 1)].into_iter().collect())));
        // A recorded buffer write after it makes the bytes the arena's again: nothing is taken.
        ImageStore::memory_written(&mut s, GuestRange { base: c.0, len: c.1 - c.0 });
        assert_eq!(s.marks_at_creation(A), None);
        // A span beside the image names nothing of it.
        let end = s.active.surfaces[&A].range.map(|(b, l)| b + l).unwrap();
        ImageStore::skipped_wrote(&mut s, GuestRange { base: end, len: 0x1000 }, false, &[]);
        assert_eq!(s.marks_at_creation(A), None);
        done(s);
    }

    // The transfer decision of R18 step 3 (upload.rs, not called until the read path asks it); its tests sit here with the others of the round.

    fn fam(format: vk::Format, sw_mode: u32, w: u32) -> Family {
        Family { format, width: w, height: w, volume_depth: None, levels: 1, sw_mode, repack: false, samples: 1 }
    }

    #[test]
    fn size_compatible_formats_of_one_addressing_copy_directly_and_the_rest_go_through_the_arena() {
        let c = TransferCaps::default();
        let rgba = fam(vk::Format::R8G8B8A8_UNORM, 27, 256);
        // Same size, other format and numeric type: size-compatible (Vulkan, Size Compatibility).
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::R32_UINT, 27, 256), c), Transfer::Direct);
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::B8G8R8A8_SRGB, 27, 256), c), Transfer::Direct);
        // Another element size, another swizzle mode or another extent: the bytes are not in the same places.
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::R16_UINT, 27, 256), c), Transfer::ViaArena);
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::R8G8B8A8_UNORM, 24, 256), c), Transfer::ViaArena);
        assert_eq!(transfer_between(&rgba, &fam(vk::Format::R8G8B8A8_UNORM, 27, 128), c), Transfer::ViaArena);
        // Compressed and uncompressed formats of one block size differ in block extent: not a direct copy of this engine's.
        assert_eq!(transfer_between(&fam(vk::Format::BC1_RGBA_UNORM_BLOCK, 27, 256), &fam(vk::Format::R32G32_UINT, 27, 256), c), Transfer::ViaArena);
        assert_eq!(transfer_between(&fam(vk::Format::BC1_RGBA_UNORM_BLOCK, 27, 256), &fam(vk::Format::BC4_UNORM_BLOCK, 27, 256), c), Transfer::Direct);
    }

    #[test]
    fn depth_copies_directly_only_to_itself_or_with_maintenance8_to_the_listed_colour_formats() {
        let d32 = fam(vk::Format::D32_SFLOAT, 27, 256);
        let r32 = fam(vk::Format::R32_SFLOAT, 27, 256);
        let off = TransferCaps::default();
        let m8 = TransferCaps { maintenance8: true, ..off };
        assert_eq!(transfer_between(&d32, &d32, off), Transfer::Direct);
        assert!(!size_compatible(vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT, off), "depth formats are compatible only with themselves");
        assert_eq!(transfer_between(&fam(vk::Format::D32_SFLOAT_S8_UINT, 27, 256), &d32, off), Transfer::Refuse(IMAGE_REFILL_DEPTH_RANGE));
        assert_eq!(transfer_between(&d32, &r32, m8), Transfer::Direct);
        assert_eq!(transfer_between(&fam(vk::Format::D16_UNORM, 27, 256), &fam(vk::Format::R16_UNORM, 27, 256), m8), Transfer::Direct);
        assert!(!size_compatible(vk::Format::D32_SFLOAT, vk::Format::R32G32_SFLOAT, m8));
        assert!(!size_compatible(vk::Format::D16_UNORM, vk::Format::R32_SFLOAT, m8));
        assert!(!size_compatible(vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT, off), "without maintenance8 there is no such copy");
    }

    #[test]
    fn a_refill_of_float_depth_without_the_range_extension_is_refused_by_name_and_other_refills_are_not() {
        let off = TransferCaps::default();
        let on = TransferCaps { depth_range_unrestricted: true, ..off };
        let r32 = fam(vk::Format::R32_SFLOAT, 27, 256);
        let d32 = fam(vk::Format::D32_SFLOAT, 24, 256);
        assert_eq!(transfer_between(&r32, &d32, off), Transfer::Refuse(IMAGE_REFILL_DEPTH_RANGE));
        assert_eq!(transfer_between(&r32, &d32, on), Transfer::ViaArena);
        // 16-bit unorm depth lies in [0, 1] whatever the bits.
        assert_eq!(transfer_between(&fam(vk::Format::R16_UNORM, 27, 256), &fam(vk::Format::D16_UNORM, 24, 256), off), Transfer::ViaArena);
        // A 24-bit packing is not one the plane copy defines.
        assert_eq!(transfer_between(&r32, &fam(vk::Format::D24_UNORM_S8_UINT, 24, 256), on), Transfer::Refuse(IMAGE_REFILL_DEPTH_PACKING));
        // The case that must change nothing: a colour cell refilled from a colour cell of another addressing.
        assert_eq!(transfer_between(&r32, &fam(vk::Format::R32_SFLOAT, 24, 256), off), Transfer::ViaArena);
    }

    /// R18b item 2: the decision has a caller. A read of memory a command wrote through another shape is refused by the name of the
    /// transfer the engine would make (`reshape_refusal`, called from `NativeImages::reshape` and the survey), with the device's own
    /// report (a made-up one here): nothing keyed to a card.
    #[test]
    fn a_read_of_another_shape_is_refused_by_the_name_the_transfer_decision_gives() {
        let (without, with) = (TransferCaps::of_device(false), TransferCaps::of_device(true));
        assert!(!without.depth_range_unrestricted && with.depth_range_unrestricted && !with.maintenance8, "the report is the only input");
        let rgba = fam(vk::Format::R8G8B8A8_UNORM, 27, 256);
        let (r32, d32) = (fam(vk::Format::R32_SFLOAT, 27, 256), fam(vk::Format::D32_SFLOAT, 24, 256));
        // A transfer is decided (direct, or through the arena): the read stays `surface_alias_mismatch` until the transfer is made.
        assert_eq!(reshape_refusal(&rgba, &r32, without), name::SURFACE_ALIAS);
        assert_eq!(reshape_refusal(&r32, &d32, with), name::SURFACE_ALIAS);
        // A transfer Vulkan leaves undefined has its own name, and only on a device that does not report the extension.
        assert_eq!(reshape_refusal(&r32, &d32, without), IMAGE_REFILL_DEPTH_RANGE);
        assert_eq!(reshape_refusal(&r32, &fam(vk::Format::D24_UNORM_S8_UINT, 24, 256), with), IMAGE_REFILL_DEPTH_PACKING);
        // Through the store's reshape: the surface at A is a recorded RGBA image; a read of its memory as 32-bit float depth.
        for (caps, want) in [(without, IMAGE_REFILL_DEPTH_RANGE), (with, name::SURFACE_ALIAS)] {
            let mut s = NativeImages::new();
            s.refills.transfer_caps = Some(caps);
            s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
            s.contents.ledger.record_levels(A, 0, 3, (0, 1));
            let held = family_of(&s.active.surfaces[&A]);
            let ask = AskedShape { family: Family { format: vk::Format::D32_SFLOAT, ..held }, stencil: false, plane_of_held: false, write: false };
            assert_eq!(s.reshape(A, &ask), Err(want));
            // A write through the other shape is a new image, not a refusal (the case that changes nothing).
            assert_eq!(s.reshape(A, &AskedShape { write: true, ..ask }), Ok(Some(true)));
            s.contents.parked.clear();
            done(s);
        }
    }

    /// A read of a recorded colour image's memory through another shape is served by the arena transfer (`read_reshape_served`: the held image is
    /// written back by `reshape_sync`, parked by `reshape`, and the new image is made from the arena's bytes) only where the transfer exists. A
    /// refused transfer, a write, a depth-plane or stencil ask, the held shape itself, an image nothing wrote and an image made over an earlier
    /// shape's bytes keep the refusal they had.
    #[test]
    fn a_read_of_a_recorded_colour_image_through_another_shape_is_served_only_where_a_transfer_exists() {
        let (without, with) = (TransferCaps::of_device(false), TransferCaps::of_device(true));
        for (caps, served, refusal) in [(without, false, IMAGE_REFILL_DEPTH_RANGE), (with, true, name::SURFACE_ALIAS)] {
            let mut s = NativeImages::new();
            s.refills.transfer_caps = Some(caps);
            s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
            s.contents.ledger.record_levels(A, 0, 3, (0, 1));
            let held = family_of(&s.active.surfaces[&A]);
            let ask = AskedShape { family: Family { format: vk::Format::D32_SFLOAT, ..held }, stencil: false, plane_of_held: false, write: false };
            assert_eq!(s.read_reshape_served(A, &ask), served, "the device's transfer decides");
            assert!(!s.read_reshape_served(A, &AskedShape { write: true, ..ask }), "a write is not a read");
            assert!(!s.read_reshape_served(A, &AskedShape { plane_of_held: true, ..ask }));
            assert!(!s.read_reshape_served(A, &AskedShape { stencil: true, ..ask }));
            assert!(!s.read_reshape_served(A, &AskedShape { family: held, ..ask }), "the held shape needs no transfer");
            // Without the write-back (`reshape_synced`) the act refuses as before, whatever the survey says.
            assert_eq!(s.reshape(A, &ask), Err(refusal));
            if served {
                s.active.surfaces.get_mut(&A).unwrap().prior_shape_wrote = true;
                assert!(!s.read_reshape_served(A, &ask), "an image made over an earlier shape's bytes is not written back");
                s.active.surfaces.get_mut(&A).unwrap().prior_shape_wrote = false;
                s.refills.refill.reshape_synced = Some(A);
                assert_eq!(s.reshape(A, &ask), Ok(Some(true)));
                assert!(!s.active.surfaces.contains_key(&A), "the held image is parked for the new one");
                assert_eq!(s.contents.parked[&A].len(), 1);
            }
            s.contents.parked.clear();
            done(s);
        }
        // Nothing wrote the held image: the memory is the save's and the read is a new image, not a transfer.
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(with);
        s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        let held = family_of(&s.active.surfaces[&A]);
        let ask = AskedShape { family: Family { format: vk::Format::D32_SFLOAT, ..held }, stencil: false, plane_of_held: false, write: false };
        assert!(!s.read_reshape_served(A, &ask));
        done(s);
    }

    /// A depth-compared read of a recorded colour image's memory as a float T# (the title's 1024x1024 R32 read over a written scene target) is
    /// served as the depth twin made from the written-back bytes where the device can move them into a depth image, and as the colour image the
    /// shader compares where it cannot (`compare_twin_unfed`). A read without a comparison, a format with no depth twin, a write, a depth-plane or
    /// stencil ask, an image made over an earlier shape's bytes and an image nothing wrote keep the refusal they had.
    #[test]
    fn a_compared_read_of_a_recorded_colour_image_is_served_as_its_depth_twin_or_as_a_colour_the_shader_compares() {
        let (without, with) = (TransferCaps::of_device(false), TransferCaps::of_device(true));
        for (caps, twin_served) in [(without, false), (with, true)] {
            let mut s = NativeImages::new();
            s.refills.transfer_caps = Some(caps);
            s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
            s.contents.ledger.record_levels(A, 0, 3, (0, 1));
            let held = family_of(&s.active.surfaces[&A]);
            let r32 = Family { format: vk::Format::R32_SFLOAT, ..held };
            let ask = AskedShape { family: r32, stencil: false, plane_of_held: false, write: false };
            let (r32f, d32) = (vk::Format::R32_SFLOAT, vk::Format::D32_SFLOAT);
            // The read without a comparison is a colour read of another shape: the declared view checks decide it, not this transfer.
            assert!(!s.read_reshape_served(A, &ask));
            assert!(!s.read_reshape_served_for(A, &ask, r32f, false));
            // The comparison: the depth twin where the transfer into it is defined, the colour image the shader compares always.
            assert_eq!(s.read_reshape_served_for(A, &ask, d32, true), twin_served, "the device's transfer into the depth image decides");
            assert!(s.read_reshape_served_for(A, &ask, r32f, true));
            assert_eq!(s.compare_twin_unfed(A, &r32, d32), !twin_served);
            // A format with no depth twin is no compared read; a write, a depth-plane and a stencil ask are not reads of a transfer.
            let rg = AskedShape { family: Family { format: vk::Format::R16G16_SFLOAT, ..held }, ..ask };
            assert!(!s.read_reshape_served_for(A, &rg, rg.family.format, true));
            for other in [AskedShape { write: true, ..ask }, AskedShape { plane_of_held: true, ..ask }, AskedShape { stencil: true, ..ask }] {
                assert!(!s.read_reshape_served_for(A, &other, d32, true) && !s.read_reshape_served_for(A, &other, r32f, true));
            }
            assert!(!s.read_reshape_served_for(A, &AskedShape { family: held, ..ask }, d32, true), "the held shape needs no transfer");
            // Without the write-back the act refuses as before; with it, the held image is parked for the new one.
            assert_eq!(s.reshape(A, &ask), Err(name::SURFACE_ALIAS));
            s.active.surfaces.get_mut(&A).unwrap().prior_shape_wrote = true;
            assert!(!s.read_reshape_served_for(A, &ask, d32, true) && !s.read_reshape_served_for(A, &ask, r32f, true));
            s.active.surfaces.get_mut(&A).unwrap().prior_shape_wrote = false;
            s.refills.refill.reshape_synced = Some(A);
            assert_eq!(s.reshape(A, &ask), Ok(Some(true)));
            assert_eq!(s.contents.parked[&A].len(), 1);
            s.contents.parked.clear();
            done(s);
        }
        // Nothing wrote the held image: the memory is the save's and the read is a new image, not a transfer.
        let mut s = NativeImages::new();
        s.refills.transfer_caps = Some(with);
        s.surf_insert(A, entry(A, chain(), 4, 1, Made::Texture));
        let held = family_of(&s.active.surfaces[&A]);
        let ask = AskedShape { family: Family { format: vk::Format::R32_SFLOAT, ..held }, stencil: false, plane_of_held: false, write: false };
        assert!(!s.read_reshape_served_for(A, &ask, vk::Format::D32_SFLOAT, true) && !s.compare_twin_unfed(A, &ask.family, vk::Format::D32_SFLOAT));
        done(s);
    }

    /// R18b item 4: `keep_rows` and `restore_rows` (a plane image's creation, and the same two steps `grow` does inline) put back the
    /// rows of the cells below `layers`; they do not touch `WriteLedger::dropped`, so where an alias write found a writer is still known.
    #[test]
    fn keeping_and_restoring_rows_across_a_creation_leaves_where_an_alias_write_found_the_writer() {
        let (mut s, a, b) = pair();
        s.old_levels(a, 0, 0, (1, 1));
        assert!(s.contents.ledger.dropped.contains(&(b, 0, 0)) && !s.contents.ledger.recorded.contains(&(b, 0, 0)), "the alias write took the row of (level 0, layer 0)");
        let reach = s.reached_by_rows(b, &s.active.surfaces[&b]);
        assert!(matches!(reach, Reach::Spans(_)));
        let kept = s.keep_rows(b, 2);
        // The creation records every layer again (its clear); the kept rows then go back over what it recorded.
        s.contents.ledger.record_levels(b, 0, 3, (0, 2));
        s.restore_rows(b, kept);
        assert!(!s.contents.ledger.recorded.contains(&(b, 0, 0)), "the proof the alias write took does not come back");
        assert!(s.contents.ledger.recorded.contains(&(b, 1, 0)) && s.contents.ledger.recorded.contains(&(b, 0, 1)));
        assert!(s.contents.ledger.dropped.contains(&(b, 0, 0)), "where the writer reached is still known");
        assert_eq!(s.reached_by_rows(b, &s.active.surfaces[&b]), reach);
        assert_eq!(unproven(&s, b, 0, 0), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        done(s);
    }
}


#[cfg(test)]
mod n16bcd_tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::{RangeMark, fakes::OneRun};

    #[test]
    fn n16bcd_alias_plan_accepts_complete_runs_and_refuses_a_missing_byte() {
        let base = 0x2_0000;
        let bytes = GuestRange { base, len: 720 };
        let arena = OneRun { base, bytes: vec![0; bytes.len as usize], save_holes: Vec::new() };
        let mark = RangeMark { map: 1, touched: 0, image: 0, cp: 0, copies: 0 };
        let owned = |bytes, allocation, offset| Backing {
            allocation, storage: Storage::Owned { bytes, offset, lifetime: allocation }, mark, watch: 0,
        };
        let first = owned(GuestRange { base, len: 512 }, 1, 32);
        let tail = GuestRange { base: base + 512, len: 208 };
        let last = owned(tail, 2, 0);
        let reach = ResourceRegion { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
        let stored = ResourceVersion {
            id: VersionId(1), region: ResourceRegion { bytes: tail, ..reach }, backing: last,
            content: Content::Plain, producer: super::super::version::Producer::Host { event: 1 }, origin: None,
        };
        let versions = |run: Backing, visit: &mut VisitVersion<'_>| {
            if run.overlaps(last)? { visit(&stored)?; }
            Ok(())
        };
        let backing = |_: &dyn Arena, _: ResourceRegion| Ok(vec![first, last]);
        let plan = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        let mut found = Vec::new();
        plan.resident(&arena, reach, &mut |_, run| { found.push(run); Ok(()) }).unwrap();
        assert_eq!(found, [first, last]);
        let mut cuts = Vec::new();
        plan.cuts(reach, &found, &mut cuts).unwrap();
        assert_eq!(cuts.len(), 1);
        assert_eq!(cuts[0].affected.bytes, tail);
        let incomplete = |_: &dyn Arena, _: ResourceRegion| {
            Ok(vec![first, last.clip(GuestRange { base: tail.base + 1, len: tail.len - 1 })?])
        };
        let plan = NativeImages::<NoDiag>::alias_plan(&incomplete, &versions);
        assert_eq!(plan.resident(&arena, reach, &mut |_, _| panic!("partial backing escaped")), Err(hole::ARENA_GAP));
    }

    /// The game maps memory on other threads: a map that moved between the backing snapshot and its check takes one more snapshot,
    /// and a second move refuses. A byte no run covers is not retried and is still `arena_gap`.
    #[test]
    fn n18u5_resident_takes_one_more_snapshot_when_the_map_moved() {
        use std::cell::Cell;
        let base = 0x2_0000;
        let bytes = GuestRange { base, len: 64 };
        let arena = OneRun { base, bytes: vec![0; bytes.len as usize], save_holes: Vec::new() };
        let mark = |map| RangeMark { map, touched: 0, image: 0, cp: 0, copies: 0 };
        let whole = |map| Backing {
            allocation: 1, storage: Storage::Owned { bytes, offset: 0, lifetime: 1 }, mark: mark(map), watch: 0,
        };
        let reach = ResourceRegion { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
        let versions = |_: Backing, _: &mut VisitVersion<'_>| Ok(());
        // `script` lists what each snapshot returns, in order; the count says how many were taken.
        let run = |script: Vec<Result<Vec<Backing>, &'static str>>| {
            let taken = Cell::new(0usize);
            let backing = |_: &dyn Arena, _: ResourceRegion| {
                let at = taken.get();
                taken.set(at + 1);
                script.get(at).cloned().unwrap_or(Err("resource_missing_backing"))
            };
            let plan = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
            let mut seen = Vec::new();
            let result = plan.resident(&arena, reach, &mut |_, run| { seen.push(run); Ok(()) });
            (result, taken.get(), seen.len())
        };
        let moved = Err("cpu_write_mapping_changed");
        // Control: a map that did not move takes one snapshot.
        assert_eq!(run(vec![Ok(vec![whole(1)])]), (Ok(()), 1, 1));
        // Moved once: the second snapshot is used.
        assert_eq!(run(vec![moved.clone(), Ok(vec![whole(2)])]), (Ok(()), 2, 1));
        // A snapshot of runs from two map generations is a moved map too.
        let (lo, hi) = (GuestRange { base, len: 32 }, GuestRange { base: base + 32, len: 32 });
        let split = |map| Backing { storage: Storage::Owned { bytes: hi, offset: 32, lifetime: 1 }, ..whole(map) };
        let first = Backing { storage: Storage::Owned { bytes: lo, offset: 0, lifetime: 1 }, ..whole(1) };
        assert_eq!(run(vec![Ok(vec![first, split(2)]), Ok(vec![whole(2)])]), (Ok(()), 2, 1));
        // Moved again: refused after one more snapshot, nothing exposed.
        assert_eq!(run(vec![moved.clone(), moved.clone(), Ok(vec![whole(3)])]), (Err("cpu_write_mapping_changed"), 2, 0));
        // Not a moved map: a missing byte is `arena_gap` at once, one snapshot.
        let short = Backing { storage: Storage::Owned { bytes: lo, offset: 0, lifetime: 1 }, ..whole(1) };
        assert_eq!(run(vec![Ok(vec![short]), Ok(vec![whole(1)])]), (Err(hole::ARENA_GAP), 1, 0));
    }
}

/// Unit SR: a write or a read over the bytes of a non-resident block of a sparse image has no run (the device's value).
#[cfg(test)]
mod n20sr_tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::{BufRef, RangeMark, fakes::OneRun};

    /// An arena that names some bytes unmapped inside a partially-resident-texture aperture (`Arena::non_resident_spans`).
    struct Unmapped {
        inner: OneRun,
        spans: Vec<(u64, u64)>,
    }

    impl Arena for Unmapped {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> { self.inner.locate(r) }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> { self.inner.read(r, out) }
        fn save_hole(&self, r: GuestRange) -> Option<&str> { self.inner.save_hole(r) }
        fn non_resident(&self, r: GuestRange) -> bool { !self.non_resident_spans(r).is_empty() }
        fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
            crate::gpu::native_frame::issue::arena::non_resident_spans_of(&self.spans, r)
        }
    }

    const BASE: u64 = 0x2_0000;

    fn range(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    fn owned(bytes: GuestRange, allocation: u64) -> Backing {
        let mark = RangeMark { map: 1, touched: 0, image: 0, cp: 0, copies: 0 };
        Backing { allocation, storage: Storage::Owned { bytes, offset: 0, lifetime: allocation }, mark, watch: 0 }
    }

    #[test]
    fn n23sp1b_cut_gaps_are_staged_and_nonresident_gaps_are_silent() {
        let region = reach();
        let first = owned(range(BASE, 64), 1);
        let rest = range(BASE + 64, 128);
        let backing = |_: &dyn Arena, _: ResourceRegion| Ok(vec![first]);
        let versions = |_: Backing, _: &mut VisitVersion<'_>| Ok(());
        let nonresident = |_: ResourceRegion| Ok(vec![rest]);
        let gaps = RefCell::new(Vec::new());
        let mut plan = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        plan.carry = true;
        plan.cut_gaps = Some(&gaps);
        let mut cuts = Vec::new();
        plan.cuts(region, &[first], &mut cuts).unwrap();
        assert_eq!(&*gaps.borrow(), &[region]);
        assert_eq!(plan.carried.get(), 0, "discovery did not book the carry");
        assert!(cuts.is_empty());

        gaps.borrow_mut().clear();
        plan.device = Some(&nonresident);
        plan.cuts(region, &[first], &mut cuts).unwrap();
        assert!(gaps.borrow().is_empty());
    }

    fn arena(unmapped: &[GuestRange]) -> Unmapped {
        Unmapped {
            inner: OneRun { base: BASE, bytes: vec![0; 192], save_holes: Vec::new() },
            spans: unmapped.iter().map(|r| (r.base, r.base + r.len)).collect(),
        }
    }

    fn reach() -> ResourceRegion {
        ResourceRegion { resource: Resource::Host, bytes: range(BASE, 192), rect: None, z: None, samples: None }
    }

    #[test]
    fn the_bytes_inside_a_device_range_are_found_by_binary_search() {
        let device = [range(10, 10), range(40, 20)];
        assert!(lies_in_device(&device, range(10, 10)) && lies_in_device(&device, range(12, 3)) && lies_in_device(&device, range(40, 20)));
        assert!(!lies_in_device(&device, range(9, 2)), "starts before the range");
        assert!(!lies_in_device(&device, range(19, 2)), "ends after the range");
        assert!(!lies_in_device(&device, range(20, 20)), "the bytes between two ranges");
        assert!(!lies_in_device(&device, range(0, 5)) && !lies_in_device(&device, range(60, 5)));
        assert!(!lies_in_device(&[], range(10, 1)));
        assert!(!lies_in_device(&device, range(u64::MAX - 1, 8)), "a wrapping range is never inside");
    }

    #[test]
    fn a_block_with_no_memory_is_no_run_and_no_cut_and_every_other_gap_still_refuses() {
        let (first, middle, last) = (range(BASE, 64), range(BASE + 64, 64), range(BASE + 128, 64));
        let (a, b) = (owned(first, 1), owned(last, 2));
        let versions = |_: Backing, _: &mut VisitVersion<'_>| Ok(());
        let backing = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(vec![a, b]) };
        let device = |ranges: Vec<GuestRange>| move |_: ResourceRegion| -> Result<Vec<GuestRange>, &'static str> { Ok(ranges.clone()) };
        let found = |plan: &AliasPlan<'_>, arena: &dyn Arena| {
            let mut runs = Vec::new();
            let result = plan.resident(arena, reach(), &mut |_, run| { runs.push(run); Ok(()) });
            result.map(|()| runs)
        };

        // The block is unmapped and the device range says it holds no memory: the two runs around it, and a write cuts nothing in it.
        let covers = device(vec![middle]);
        let mut plan = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        plan.device = Some(&covers);
        assert_eq!(found(&plan, &arena(&[middle])), Ok(vec![a, b]));
        let mut cuts = Vec::new();
        assert_eq!(plan.cuts(reach(), &[a, b], &mut cuts), Ok(()));
        // The mapped guest bytes under a device range are the same: the record, not the map, says the block holds no memory.
        assert_eq!(found(&plan, &arena(&[])), Ok(vec![a, b]));

        // No provider (every plan that is not the live one): the same gap is `arena_gap`, and a write cut over it is unproven.
        let plain = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        assert_eq!(found(&plain, &arena(&[middle])), Err(hole::ARENA_GAP));
        assert_eq!(found(&plain, &arena(&[])), Err(hole::ARENA_GAP));
        assert_eq!(plain.cuts(reach(), &[a, b], &mut cuts), Err("resource_alias_unproven"));

        // A device range that is smaller than the gap leaves bytes with no run and no value: refused, mapped or not.
        let small = device(vec![range(middle.base, 32)]);
        let mut partial = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        partial.device = Some(&small);
        assert_eq!(found(&partial, &arena(&[middle])), Err(hole::ARENA_GAP));
        assert_eq!(found(&partial, &arena(&[])), Err(hole::ARENA_GAP));
        assert_eq!(partial.cuts(reach(), &[a, b], &mut cuts), Err("resource_alias_unproven"));

        // Bytes the arena says are unmapped that no device range names stay a gap, even where the device value covers another block.
        let elsewhere = device(vec![first]);
        let mut other = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        other.device = Some(&elsewhere);
        assert_eq!(found(&other, &arena(&[middle])), Err(hole::ARENA_GAP));

        // A reach that is wholly the device's value has no run at all, and nothing to cut.
        let nothing = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(Vec::new()) };
        let whole = device(vec![reach().bytes]);
        let mut all = NativeImages::<NoDiag>::alias_plan(&nothing, &versions);
        all.device = Some(&whole);
        assert_eq!(found(&all, &arena(&[reach().bytes])), Ok(Vec::new()));
        let mut none = Vec::new();
        assert_eq!(all.cuts(reach(), &[], &mut none), Ok(()));
        assert!(none.is_empty());
        // With no provider the same empty answer is a gap, as it always was.
        let dense = NativeImages::<NoDiag>::alias_plan(&nothing, &versions);
        assert_eq!(found(&dense, &arena(&[])), Err(hole::ARENA_GAP));

        // A retake from the provider is a retake, not a gap.
        let moved = |_: ResourceRegion| -> Result<Vec<GuestRange>, &'static str> { Err("cpu_write_mapping_changed") };
        let mut retake = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        retake.device = Some(&moved);
        assert_eq!(found(&retake, &arena(&[middle])), Err("cpu_write_mapping_changed"));
    }

    /// A write over a block with no memory drops: it publishes no version there, so a later read finds none and the device's value.
    #[test]
    fn a_cut_over_bytes_the_device_holds_cuts_only_the_versions_over_the_bound_runs() {
        let (first, middle, last) = (range(BASE, 64), range(BASE + 64, 64), range(BASE + 128, 64));
        let (a, b) = (owned(first, 1), owned(last, 2));
        let held = ResourceVersion {
            id: VersionId(1), region: ResourceRegion { bytes: first, ..reach() }, backing: a,
            content: Content::Plain, producer: super::super::version::Producer::Host { event: 1 }, origin: None,
        };
        let versions = |run: Backing, visit: &mut VisitVersion<'_>| {
            if run.overlaps(a)? { visit(&held)?; }
            Ok(())
        };
        let backing = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(vec![a, b]) };
        let covers = move |_: ResourceRegion| -> Result<Vec<GuestRange>, &'static str> { Ok(vec![middle]) };
        let mut plan = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        plan.device = Some(&covers);
        let mut cuts = Vec::new();
        plan.cuts(reach(), &[a, b], &mut cuts).unwrap();
        assert_eq!(cuts.len(), 1, "the version over the first block");
        assert_eq!(cuts[0].affected.bytes, first);
    }
}

#[cfg(test)]
mod n20vx_tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;

    const BASE: u64 = 0x2_0000;

    fn range(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    fn reach(bytes: GuestRange) -> ResourceRegion {
        ResourceRegion { resource: Resource::Host, bytes, rect: None, z: None, samples: None }
    }

    /// `AliasPlan::device_value`: the whole reach is the device's value only where the plan's provider says so for every byte of it.
    #[test]
    fn a_reach_is_the_devices_value_only_where_every_byte_of_it_is() {
        let arena = OneRun { base: BASE, bytes: vec![0; 192], save_holes: Vec::new() };
        let nothing = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(Vec::new()) };
        let versions = |_: Backing, _: &mut VisitVersion<'_>| Ok(());
        let whole = range(BASE, 192);
        let device = |ranges: Vec<GuestRange>| move |_: ResourceRegion| -> Result<Vec<GuestRange>, &'static str> { Ok(ranges.clone()) };
        let ask = |ranges: Vec<GuestRange>, bytes: GuestRange| {
            let provider = device(ranges);
            let mut plan = NativeImages::<NoDiag>::alias_plan(&nothing, &versions);
            plan.device = Some(&provider);
            plan.device_value(&arena, reach(bytes))
        };
        // The record names every byte of the reach: yes (an exact match, a bigger range, two joined blocks are one range).
        assert_eq!(ask(vec![whole], whole), Ok(true));
        assert_eq!(ask(vec![range(BASE - 64, 320)], whole), Ok(true));
        assert_eq!(ask(vec![range(BASE, 64), range(BASE + 128, 64)], range(BASE + 128, 64)), Ok(true), "one block of two");
        // A reach that sticks out of the range, one that lies between two ranges, and no range at all: no.
        assert_eq!(ask(vec![range(BASE, 64)], whole), Ok(false));
        assert_eq!(ask(vec![range(BASE, 64), range(BASE + 128, 64)], whole), Ok(false), "the middle block holds memory");
        assert_eq!(ask(vec![range(BASE, 64), range(BASE + 128, 64)], range(BASE + 32, 64)), Ok(false), "half in, half out");
        assert_eq!(ask(Vec::new(), whole), Ok(false));
        // An empty reach is never a value (a write of no bytes keeps its own refusal).
        assert_eq!(ask(vec![whole], range(BASE, 0)), Ok(false));
        // No provider (every plan that is not the live one) never says yes.
        let plain = NativeImages::<NoDiag>::alias_plan(&nothing, &versions);
        assert_eq!(plain.device_value(&arena, reach(whole)), Ok(false));
        // A retake from the provider is a retake, not an answer.
        let moved = |_: ResourceRegion| -> Result<Vec<GuestRange>, &'static str> { Err("cpu_write_mapping_changed") };
        let mut retake = NativeImages::<NoDiag>::alias_plan(&nothing, &versions);
        retake.device = Some(&moved);
        assert_eq!(retake.device_value(&arena, reach(whole)), Err("cpu_write_mapping_changed"));
    }
}

#[cfg(test)]
mod n20xq_tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::RangeMark;
    use crate::mem::{BackingRun, DirectBacking};

    fn range(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    fn reach(bytes: GuestRange) -> ResourceRegion {
        ResourceRegion { resource: Resource::Host, bytes, rect: None, z: None, samples: None }
    }

    /// A Direct run of `len` bytes at `guest` over physical `physical`, of an allocation with its own lifetime and exposure.
    fn direct(guest: u64, physical: u64, len: u64, lifetime: u64, exposure: u64) -> Backing {
        Backing {
            allocation: lifetime,
            storage: Storage::Direct(BackingRun { guest, backing: DirectBacking { physical, len, lifetime, exposure }, writer_protected: true }),
            mark: RangeMark { map: 1, touched: 0, image: 0, cp: 0, copies: 0 },
            watch: 0,
        }
    }

    fn version(id: u64, bytes: GuestRange, backing: Backing) -> ResourceVersion {
        ResourceVersion {
            id: VersionId(id), region: reach(bytes), backing, content: Content::Plain,
            producer: super::super::version::Producer::Host { event: id }, origin: None,
        }
    }

    /// n20xq item 1, across the alias plan: a write through one view cuts the version held through another view of the same physical
    /// bytes, whatever the views' lifetime and exposure, in pieces of any order and with runs that share a guest byte; and the cut of one
    /// version two runs both meet is staged once. Must change nothing: a version over other physical bytes is not cut, and bytes no
    /// run covers (and the device does not hold) still refuse.
    #[test]
    fn n20xq_a_write_through_one_view_cuts_the_version_held_through_another() {
        // The game's view and a second mapping of the same physical bytes under another lifetime and exposure, in two pieces.
        let held_view = direct(0x1_0000, 0x4000, 0x200, 1, 0);
        let held = version(1, range(0x1_0000, 0x100), held_view.clip(range(0x1_0000, 0x100)).unwrap());
        let other = version(2, range(0x1_0100, 0x100), held_view.clip(range(0x1_0100, 0x100)).unwrap());
        let elsewhere = version(3, range(0x9_0000, 0x100), direct(0x9_0000, 0x8000, 0x100, 1, 0));
        let versions = |run: Backing, visit: &mut VisitVersion<'_>| {
            for stored in [&held, &other, &elsewhere] {
                if run.overlaps(stored.backing)? { visit(stored)?; }
            }
            Ok(())
        };
        let nothing = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(Vec::new()) };
        let plan = NativeImages::<NoDiag>::alias_plan(&nothing, &versions);
        let (piece_lo, piece_hi) = (direct(0x5_0000, 0x4000, 0x100, 2, 5), direct(0x5_0100, 0x4100, 0x100, 2, 5));
        let write = reach(range(0x5_0000, 0x200));

        // In address order, two pieces: both versions held through the other view are cut, each once, and the one over other bytes is not.
        let mut cuts = Vec::new();
        plan.cuts(write, &[piece_lo, piece_hi], &mut cuts).unwrap();
        assert_eq!(cuts.iter().map(|cut| cut.previous).collect::<Vec<_>>(), [VersionId(1), VersionId(2)]);
        assert_eq!(cuts[0].affected.bytes, range(0x1_0000, 0x100));
        assert_eq!(cuts[1].affected.bytes, range(0x1_0100, 0x100));

        // The same pieces out of order give the same cuts (the order is the plan's to fix, not a refusal).
        let mut reversed = Vec::new();
        plan.cuts(write, &[piece_hi, piece_lo], &mut reversed).unwrap();
        assert_eq!(reversed, cuts);

        // Two runs of one list over the same guest bytes, one under another lifetime (views of one another): each cuts what it meets, and a
        // version both meet is cut once.
        let twin = direct(0x5_0000, 0x4000, 0x100, 3, 7);
        let mut doubled = Vec::new();
        plan.cuts(reach(range(0x5_0000, 0x100)), &[piece_lo, twin], &mut doubled).unwrap();
        assert_eq!(doubled.len(), 1);
        assert_eq!(doubled[0].previous, VersionId(1));

        // Must change nothing: a write over physical bytes no version holds cuts nothing ...
        let mut none = Vec::new();
        plan.cuts(reach(range(0x7_0000, 0x100)), &[direct(0x7_0000, 0x6000, 0x100, 4, 0)], &mut none).unwrap();
        assert!(none.is_empty());
        // ... and a reach with a byte no run covers is still the refusal.
        let mut refused = Vec::new();
        assert_eq!(plan.cuts(write, &[piece_lo], &mut refused), Err("resource_alias_unproven"));
        assert!(refused.is_empty(), "a refused cut leaves the plan as it was");
        // A run of another map generation is a retake, as before.
        let moved = Backing { mark: RangeMark { map: 2, ..piece_hi.mark }, ..piece_hi };
        assert_eq!(plan.cuts(write, &[piece_lo, moved], &mut refused), Err("cpu_write_mapping_changed"));
    }

    #[test]
    fn n23sp1_alias_cuts_keep_the_producer_from_the_first_visit() {
        use crate::gpu::native_frame::resource::{
            Batch, Coverage, Phase, RecordedWrite, Store, Timeline, WriteDeclaration,
        };
        use ash::vk::Handle;
        let bytes = range(0x1000, 16);
        let old = direct(bytes.base, 0x4000, bytes.len, 1, 0);
        let buffer = ResourceRegion {
            resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(19), offset: 0, len: bytes.len }),
            ..reach(bytes)
        };
        let op = Operation {
            at: compute::At { queue: 0, submit: 4, packet: 32, seq: 2 },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: 1, ordinal: 0,
        };
        let recorded = RecordedWrite::fixture(
            WriteDeclaration { op, output: 0, usage: Use::Write, reach: buffer, load: Coverage::None, overwrite: Coverage::Whole },
            old,
            Store { region: buffer, overwrite: Coverage::Whole, content: Content::Plain, origin: None },
        );
        let stored = ResourceVersion {
            region: buffer,
            producer: Producer::Gpu { phase: Phase::Recorded, write: Arc::new(recorded) },
            ..version(1, bytes, old)
        };
        let calls = std::cell::Cell::new(0);
        let versions = |run: Backing, visit: &mut VisitVersion<'_>| {
            calls.set(calls.get() + 1);
            if run.overlaps(stored.backing)? { visit(&stored)?; }
            Ok(())
        };
        let nothing = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(Vec::new()) };
        let plan = NativeImages::<NoDiag>::alias_plan(&nothing, &versions);
        let mut cuts = Vec::new();
        plan.cuts(buffer, &[old], &mut cuts).unwrap();
        let mut producers = Vec::new();
        plan.cut_producers(&cuts, &mut |writer| { producers.push(writer); Ok(()) }).unwrap();
        assert_eq!(producers, [op]);
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn n23sp1_same_plane_alias_clips_layers_rect_depth_and_samples() {
        use ash::vk::Handle;
        let bytes = range(0x1000, 16);
        let surface = Surface {
            base: bytes.base, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(1),
            format: vk::Format::R8G8B8A8_UNORM, extent: vk::Extent3D { width: 16, height: 16, depth: 4 },
            aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR,
        };
        let id = super::super::version::ImageId { logical: 1, incarnation: 1 };
        let plane = |first, count, rect, z, mask| ResourceRegion {
            resource: Resource::Image { id, surface, span: Span { base: bytes.base, lo: 0, hi: 0, first, count } },
            bytes, rect: Some(rect), z: Some(z), samples: Some(mask),
        };
        let old = plane(1, 4, (0, 0, 8, 8), (0, 3), 0b0110);
        let incoming = plane(3, 3, (4, 5, 10, 12), (2, 4), 0b1100);
        assert_eq!(clip_write(old, incoming, bytes), Some(plane(3, 2, (4, 5, 8, 8), (2, 3), 0b0100)));
        assert!(clip_write(old, plane(5, 1, (0, 0, 8, 8), (0, 3), 0b0110), bytes).is_none());
        assert_eq!(clip_write(old, reach(bytes), bytes), Some(old), "cross-plane writes share bytes");
    }

    #[test]
    fn n20xq_runs_are_put_in_address_order_and_overlap_is_found_in_that_order() {
        let (a, b, c) = (direct(0x1000, 0x10, 0x100, 1, 0), direct(0x1100, 0x110, 0x100, 1, 0), direct(0x1180, 0x300, 0x100, 2, 0));
        assert!(is_by_base(&[a, b, c]) && is_by_base(&[]) && is_by_base(&[a]));
        assert!(!is_by_base(&[b, a]));
        assert_eq!(by_base(&[c, a, b]).to_vec(), [a, b, c]);
        assert!(matches!(by_base(&[a, b]), std::borrow::Cow::Borrowed(_)), "a sorted list is not copied");
        assert!(!runs_overlap(&[a, b]));
        assert!(runs_overlap(&[a, b, c]), "c starts inside b");
        assert!(!runs_overlap(&[]));
    }
}

/// Unit N22-KC (K7, gate): bytes with no run that are no device value (memory no mapping holds, a PRT page no record calls the device's) no longer stop
/// the command under carry (G487). The runs that exist are visited, the gap is counted unproven and no cut is made over it. Strict keeps `arena_gap`.
#[cfg(test)]
mod n22kc_tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::{BufRef, RangeMark, fakes::OneRun};
    use std::cell::Cell;

    /// An arena that names some bytes unmapped inside a partially-resident-texture aperture (`Arena::non_resident_spans`).
    struct Unmapped {
        inner: OneRun,
        spans: Vec<(u64, u64)>,
    }

    impl Arena for Unmapped {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> { self.inner.locate(r) }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> { self.inner.read(r, out) }
        fn save_hole(&self, r: GuestRange) -> Option<&str> { self.inner.save_hole(r) }
        fn non_resident(&self, r: GuestRange) -> bool { !self.non_resident_spans(r).is_empty() }
        fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
            crate::gpu::native_frame::issue::arena::non_resident_spans_of(&self.spans, r)
        }
    }

    const BASE: u64 = 0x2_0000;

    fn range(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    fn owned(bytes: GuestRange, allocation: u64) -> Backing {
        let mark = RangeMark { map: 1, touched: 0, image: 0, cp: 0, copies: 0 };
        Backing { allocation, storage: Storage::Owned { bytes, offset: 0, lifetime: allocation }, mark, watch: 0 }
    }

    fn arena(unmapped: &[GuestRange]) -> Unmapped {
        Unmapped {
            inner: OneRun { base: BASE, bytes: vec![0; 192], save_holes: Vec::new() },
            spans: unmapped.iter().map(|r| (r.base, r.base + r.len)).collect(),
        }
    }

    fn reach() -> ResourceRegion {
        ResourceRegion { resource: Resource::Host, bytes: range(BASE, 192), rect: None, z: None, samples: None }
    }

    fn found(plan: &AliasPlan<'_>, arena: &dyn Arena) -> Result<Vec<Backing>, &'static str> {
        let mut runs = Vec::new();
        plan.resident(arena, reach(), &mut |_, run| { runs.push(run); Ok(()) }).map(|()| runs)
    }

    /// A PRT page no record calls the device's value (the case K7 names): strict refuses `arena_gap`, carry visits the two runs around it, counts it
    /// and asks the case provider once. Must change nothing: with the device range naming the page the case provider is not asked, nothing is counted,
    /// and a retake from the provider stays a retake under carry.
    #[test]
    fn k7_an_unmapped_page_no_record_names_is_carried_and_counted_and_a_named_one_is_not() {
        let (first, middle, last) = (range(BASE, 64), range(BASE + 64, 64), range(BASE + 128, 64));
        let (a, b) = (owned(first, 1), owned(last, 2));
        let versions = |_: Backing, _: &mut VisitVersion<'_>| Ok(());
        let backing = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(vec![a, b]) };
        let none = |_: ResourceRegion| -> Result<Vec<GuestRange>, &'static str> { Ok(Vec::new()) };
        let named = move |_: ResourceRegion| -> Result<Vec<GuestRange>, &'static str> { Ok(vec![middle]) };
        let asked = Cell::new(0u32);
        let why = |_: ResourceRegion| -> &'static str { asked.set(asked.get() + 1); "plain_image_no_record" };

        // Strict: the page is a gap, and the case provider is asked for the line.
        let mut plan = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        plan.device = Some(&none);
        plan.why = Some(&why);
        assert_eq!(found(&plan, &arena(&[middle])), Err(hole::ARENA_GAP));
        assert_eq!((asked.get(), plan.carried.get()), (1, 0), "named once, nothing carried");

        // Carry: the runs on both sides, the gap counted, no refusal.
        plan.carry = true;
        let before = arena_gap_carried();
        assert_eq!(found(&plan, &arena(&[middle])), Ok(vec![a, b]));
        assert_eq!((asked.get(), plan.carried.get()), (2, 1));
        assert!(arena_gap_carried() > before);

        // Must change nothing: the device range names the page. No case is asked, nothing is counted, the same runs come back.
        let mut covered = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        covered.device = Some(&named);
        covered.why = Some(&why);
        covered.carry = true;
        assert_eq!(found(&covered, &arena(&[middle])), Ok(vec![a, b]));
        assert_eq!((asked.get(), covered.carried.get()), (2, 0));

        // A retake from the provider is a retake under carry too, never a carried gap.
        let moved = |_: ResourceRegion| -> Result<Vec<GuestRange>, &'static str> { Err("cpu_write_mapping_changed") };
        let mut retake = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        retake.device = Some(&moved);
        retake.carry = true;
        assert_eq!(found(&retake, &arena(&[middle])), Err("cpu_write_mapping_changed"));
        assert_eq!(retake.carried.get(), 0);

        // No provider at all (every plan the live store did not make): the line says so, and under carry the gap is carried the same way.
        let mut bare = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        assert_eq!(found(&bare, &arena(&[middle])), Err(hole::ARENA_GAP));
        bare.carry = true;
        assert_eq!(found(&bare, &arena(&[middle])), Ok(vec![a, b]));
        assert_eq!(bare.carried.get(), 1);
    }

    /// Bytes outside every reservation (no mapping, and no PRT aperture, so the arena names nothing non-resident): strict refuses `arena_gap` at the
    /// snapshot, carry visits the runs that exist and counts one gap, in the middle and at the end of the reach alike. Every byte covered: no count.
    #[test]
    fn k7_bytes_outside_every_reservation_are_carried_with_the_runs_that_exist() {
        let (first, last) = (range(BASE, 64), range(BASE + 128, 64));
        let (a, b) = (owned(first, 1), owned(last, 2));
        let whole = [owned(range(BASE, 192), 3)];
        let versions = |_: Backing, _: &mut VisitVersion<'_>| Ok(());
        let middle_gap = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(vec![a, b]) };
        let end_gap = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(vec![a]) };
        let nothing = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(Vec::new()) };
        let covered = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(whole.to_vec()) };
        let plans = [
            ("a gap in the middle", NativeImages::<NoDiag>::alias_plan(&middle_gap, &versions), 2usize),
            ("a gap at the end", NativeImages::<NoDiag>::alias_plan(&end_gap, &versions), 1),
            ("no run at all", NativeImages::<NoDiag>::alias_plan(&nothing, &versions), 0),
        ];
        for (name, mut plan, carried_runs) in plans {
            assert_eq!(found(&plan, &arena(&[])), Err(hole::ARENA_GAP), "{name}: strict");
            assert_eq!(plan.carried.get(), 0, "{name}");
            plan.carry = true;
            let runs = found(&plan, &arena(&[])).unwrap_or_else(|why| panic!("{name}: carry refused {why}"));
            assert_eq!((runs.len(), plan.carried.get()), (carried_runs, 1), "{name}: the runs that exist, one gap counted");
        }
        // Must change nothing: every byte covered counts nothing with carry on.
        let mut whole_plan = NativeImages::<NoDiag>::alias_plan(&covered, &versions);
        whole_plan.carry = true;
        assert_eq!(found(&whole_plan, &arena(&[])).map(|runs| runs.len()), Ok(1));
        assert_eq!(whole_plan.carried.get(), 0);
    }

    /// A write over bytes with no run: strict is the unproven cut (`alias.cuts.gap`, `alias.cuts.tail_gap`); carry cuts what the runs that exist hold
    /// versions over and counts the gap. A gap that is the device's value is no cut and no count, in both modes.
    #[test]
    fn k7_a_write_over_a_gap_cuts_the_versions_over_the_runs_and_counts_the_gap_under_carry() {
        let (first, middle, last) = (range(BASE, 64), range(BASE + 64, 64), range(BASE + 128, 64));
        let (a, b) = (owned(first, 1), owned(last, 2));
        let held = ResourceVersion {
            id: VersionId(1), region: ResourceRegion { bytes: first, ..reach() }, backing: a,
            content: Content::Plain, producer: super::super::version::Producer::Host { event: 1 }, origin: None,
        };
        let versions = |run: Backing, visit: &mut VisitVersion<'_>| {
            if run.overlaps(a)? { visit(&held)?; }
            Ok(())
        };
        let backing = |_: &dyn Arena, _: ResourceRegion| -> Result<Vec<Backing>, &'static str> { Ok(vec![a, b]) };
        let mut plan = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        let mut cuts = Vec::new();
        // Strict: a gap between the runs, and a gap after the last run, are the unproven cut.
        assert_eq!(plan.cuts(reach(), &[a, b], &mut cuts), Err("resource_alias_unproven"));
        assert_eq!(plan.cuts(reach(), &[a], &mut cuts), Err("resource_alias_unproven"));
        assert!(cuts.is_empty(), "a refused cut leaves the plan as it was");
        plan.carry = true;
        plan.cuts(reach(), &[a, b], &mut cuts).unwrap();
        assert_eq!((cuts.len(), plan.carried.get()), (1, 1), "the version over the first run is cut, the gap counted");
        assert_eq!(cuts[0].affected.bytes, first);
        cuts.clear();
        plan.cuts(reach(), &[a], &mut cuts).unwrap();
        assert_eq!((cuts.len(), plan.carried.get()), (1, 2), "a gap after the last run too");
        // Must change nothing: a gap the device holds is no cut and no count in either mode.
        let named = move |_: ResourceRegion| -> Result<Vec<GuestRange>, &'static str> { Ok(vec![middle]) };
        let mut device = NativeImages::<NoDiag>::alias_plan(&backing, &versions);
        device.device = Some(&named);
        let mut again = Vec::new();
        for carry in [false, true] {
            device.carry = carry;
            again.clear();
            assert_eq!(device.cuts(reach(), &[a, b], &mut again), Ok(()));
            assert_eq!((again.len(), device.carried.get()), (1, 0));
        }
    }

    /// N22-KC2: the carry fact the files outside `images` ask (`carries_gaps`) is the store's own: set by `set_carry`, never with the run-all stand-ins
    /// on, and the count of a gap that holds bytes only (`note_range_gap_carried`) is the one `arena_gap_carried` reads.
    #[test]
    fn n22kc2_the_carry_fact_and_the_count_of_a_range_gap() {
        let mut images = NativeImages::new();
        assert!(!images.carries_gaps(), "a store that was not set to carry does not");
        images.stand.carry = true;
        assert!(images.carries_gaps());
        images.stand.on = true;
        assert!(!images.carries_gaps(), "run-all stand-ins are never carry");
        let before = arena_gap_carried();
        note_range_gap_carried("guest.word", "descriptor_word", range(BASE, 4));
        note_range_gap_carried("a_site_nobody_named", "", range(BASE, 4));
        assert!(arena_gap_carried() >= before + 2, "each gap is one count, at every site");
    }
}
