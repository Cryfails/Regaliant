//! ALIAS-15, an alias write that reaches no resident part of a sparse partner (pm12ai L4126..L4135: the write of 0x10c09d0000 over the first
//! 0x350000 bytes of the 1920x540 RGBA16F sparse image at 0x10c09e0000, whose recorded row and full cover the cut took whole; the blended load
//! that followed was then `color_attachment_load_unproven`).
//!
//! Vulkan, Sparse Resources: a write through another alias to a region of a sparse image that has no memory bound is discarded, and a read of
//! the region gives the device's value. So a write whose bytes lie only in blocks the partner holds no memory for changes no texel the
//! partner holds, and its rows and cover still stand. `Entry::device_value` says that for whole layers; this says it for the blocks of a
//! partly bound layer, from the image's own sparse record (`SparseRecord::units`), not from the level mask (ANY unit bound).
//!
//! A cell is dropped from the mark only when every part the record names for it is accounted for: the record is the image's (same image,
//! same levels and layers), the map feed has nothing waiting and has not moved, every block of the level has a unit, and each resident unit
//! with memory has a guest extent (`units::guest_extent`) that the write's spans do not meet. A resident part whose bytes the layout cannot
//! place, a shared mip tail, a stencil part, a hole in the units, a compressed image whose metadata is not placed or is met by the write,
//! all keep the cell marked as before. A bound block the write meets keeps the cell marked: the bytes are shared, the cut is real.
//! A part that becomes resident later is revoked by the map change itself (`sparse_remap` unproves its cells), and its texels come from the
//! guest bytes by the opening upload; nothing is made here.
//!
//! Cost: one pass over the image's units per partner per distinct write that reaches a sparse partner; nothing for any other partner.
//!
//! The bound check of a read (`resource_sparse_bound`, `sparse_bound_case`) asks the record of one image about the bytes of one cell and gives
//! three answers: bound; unbound (a current record shows a unit the cell meets that holds no memory, or bytes no unit names: `arena_gap`, with the
//! case printed); not current over this image (map work waits for it, or the kernel's map changed inside its own span since the feed polled:
//! `cpu_write_mapping_changed`, which every existing retake takes). A map change elsewhere in memory does not make the record not current.
//! Which bytes a part holds: `unit_extent` (a tile, a whole level or a tail by the layout's own rules and the unit's own level, layer, block and slab,
//! never by the record's flag), and for a stencil read `plane_of` (the stencil plane's layout of a shared entry, the stencil entry's own parts, or the
//! parts of a stencil-only format). A part the layout holds no bytes for is skipped when its own level and layer cannot meet the reach, else the
//! check refuses `sparse_unit_extent_unknown`.
//!
//! An unbound answer is still `arena_gap` at the callers. A read of a proven-unbound unit gives the device's value (`residencyNonResidentStrict`:
//! zeros) and needs no guest bytes, but every consumer of this check wants a guest `Backing` run for each byte of the reach (`AliasPlan::resident_snapshot`,
//! `ImageSource::backing`), and a non-resident block has no guest memory to run over; serving it needs a source that is the image's own value
//! (`images/version.rs` `ImageSource`, `images/parked_compare.rs`, `images.rs` `resource_backing`), outside this unit's files.
//!
//! Cost per check: one record lookup, one pass over the image's units, one atomic compare for the gate; only after a map change one read of the
//! log (shared by all checks of that generation, `Feed::map_current_over`).

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::resource::{Backing, Region, Resource, ResourceHistory, checked_end};
use sparse::{Part, Residency, Unit, make::SparseRecord, units};

/// Of `cells` (level, layer) of the sparse image `rec` describes at `base` with `layout`, the ones a write of `spans` can change: a cell is
/// kept when a resident part with memory meets the spans or has no known extent, or when the record does not account for every part of it.
/// Pure.
pub(super) fn reached_cells(
    rec: &SparseRecord, layout: &NativeLayout, base: u64, spans: &[(u64, u64)], cells: BTreeSet<(u32, u32)>,
) -> BTreeSet<(u32, u32)> {
    let meets = |(lo, hi): (u64, u64)| spans.iter().any(|&(s, e)| s < hi && lo < e);
    let [gx, gy, _] = rec.fs.granularity;
    let tail_first = units::tail_first(&rec.fs, rec.levels);
    let single = rec.fs.single_miptail();
    let mut blocks: HashMap<(u32, u32), u32> = HashMap::new();
    let mut tails: BTreeSet<u32> = BTreeSet::new();
    let mut reached: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &(part, state) in &rec.units {
        // A resident unit without a valid placement is uncertain. Keep its
        // cell in the cut instead of treating it as an unmapped hole.
        let bound = state == Residency::Resident;
        let placement_unproven = bound && !rec.place(part).is_some_and(|p| p.bytes() > 0);
        let extent = || units::guest_extent(layout, base, rec.levels, &rec.fs, rec.block_mode, part);
        match part {
            // The metadata aspect has no guest bytes: the device's own.
            Part::Meta(_) => {}
            // The stencil plane lies in a layout of its own: not placed here.
            Part::Stencil(_) | Part::StencilTail(_) => return cells,
            Part::Unit(u) => {
                *blocks.entry((u.layer, u.level)).or_default() += 1;
                let whole_unit = u.block.is_none() && rec.geom.get(u.level as usize)
                    .is_some_and(|g| g.texel_w <= gx && g.texel_h <= gy && g.depth == 1);
                if u.slab != 0 || (u.block.is_some() != rec.block_mode && !whole_unit)
                    || placement_unproven || (bound && extent().is_none_or(meets))
                {
                    reached.insert((u.level, u.layer));
                }
            }
            Part::Tail(t) => {
                tails.insert(t.layer);
                if bound && (single || extent().is_none_or(meets)) {
                    let layers = if single { 0..rec.layers } else { t.layer..t.layer.saturating_add(1) };
                    reached.extend(layers.flat_map(|y| (tail_first..rec.levels).map(move |l| (l, y))));
                }
            }
        }
    }
    cells.into_iter().filter(|&(level, layer)| {
        if reached.contains(&(level, layer)) {
            return true;
        }
        // Every part of the cell must be named by the record: a block no unit names is not known to be unbound.
        if level >= tail_first {
            return !tails.contains(&if single { 0 } else { layer });
        }
        let Some(g) = rec.geom.get(level as usize) else { return true };
        let want = if rec.block_mode {
            if gx == 0 || gy == 0 || g.depth != 1 { return true; }
            g.texel_w.div_ceil(gx).saturating_mul(g.texel_h.div_ceil(gy))
        } else {
            1
        };
        blocks.get(&(layer, level)).copied() != Some(want)
    }).collect()
}

/// The guest bytes of one unit or tail, by the layout's own rules (`units::guest_extent`, the rules the change feed meets a map range by) and
/// the unit's own level, layer, block and slab, with no record flag in between:
/// - a block unit (`block` named; `slab` is its block's z coordinate in a volume) is the 64 KiB tile the layout puts there (`units::tile_start`: the
///   tile's row-major place in its level, and for a volume the thick slab it lies in). Such a unit exists only where the layout is a 64 KiB tiled
///   swizzle, so the layout says it, not `SparseRecord::block_mode`: a record whose flag disagrees with its own units still holds tile units;
/// - a unit of a whole level (`block` none, `slab` 0) is the level's bytes;
/// - a tail is the hull of the levels from the tail's first (`units::tail_first`).
/// None where the layout does not hold that part: a level or tile it does not size, an address overflow, a layout that is not a 64 KiB tiled one
/// asked for a tile, and `block` none with `slab` above 0, a shape the engine never forms (`units::units_of_with`) and never places
/// (`units::place_of`: no memory for it).
pub(super) fn unit_extent(layout: &NativeLayout, base: u64, levels: u32, fs: &sparse::FormatSparse, part: Part) -> Option<(u64, u64)> {
    let Part::Unit(u) = part else { return units::guest_extent(layout, base, levels, fs, false, part) };
    match u.block {
        Some(_) if layout.linear || layout.block_log2 != 16 => None,
        Some(_) => units::guest_extent(layout, base, levels, fs, true, part),
        None => units::guest_extent(layout, base, levels, fs, false, part),
    }
}

/// The guest bytes of `part` of a sparse image in `layout` at `base`, pushed to `out` (one extent; one for each layer's tail when the image has one
/// shared tail, `SINGLE_MIPTAIL`, whose bytes lie in every layer's slice). False when the layout does not say them ([`unit_extent`]).
fn part_extents(
    record: &SparseRecord, layout: &NativeLayout, base: u64, fs: &sparse::FormatSparse, part: Part, out: &mut Vec<(u64, u64)>,
) -> bool {
    let extent = |part| unit_extent(layout, base, record.levels, fs, part);
    match part {
        Part::Tail(_) if fs.single_miptail() => (0..record.layers).all(|layer| {
            extent(Part::Tail(sparse::Tail { layer })).map(|range| out.push(range)).is_some()
        }),
        _ => extent(part).map(|range| out.push(range)).is_some(),
    }
}

/// Where the bytes of a part of the record lie for a read of one aspect.
enum Plane<'a> {
    /// The part is not of the aspect read (a depth part for a stencil read, a stencil part for a depth or colour read): not asked.
    Skip,
    /// The part's own entry and the entry's layout: colour, depth, or the one plane of a stencil-only format.
    Own,
    /// A stencil read of a depth and stencil image under ONE shared entry: the primary part's block holds the same level of the stencil plane, whose
    /// guest layout the record keeps (`StencilGuest`, made by `stencil_plane_of` from the depth target's stencil plane, the way depth and stencil
    /// layouts are made for this format). Its bytes are the whole stencil level of the unit's level (`ImagePlanes::second_extent`).
    Shared(&'a sparse::host::StencilGuest),
    /// A part of the stencil aspect's own entry, over the stencil plane's layout and the entry's own block.
    Split(&'a sparse::host::StencilGuest, &'a sparse::FormatSparse),
    /// A read the record cannot place at all (see [`plane_of`]).
    Unplaced,
}

/// Which plane the bytes of `part` are in for a read of `want_stencil`'s aspect. Cases, by what `aspects_sparse` lets through (every aspect of the
/// image in exactly one entry; a depth and stencil image is one shared entry or two) and `attempt.rs` registers (`StencilGuest` whenever the image
/// has a stencil beside its depth):
/// - colour or depth read: every primary part is `Own`; stencil parts are `Skip`;
/// - stencil read, record with a stencil plane and a stencil entry of its own: its `Stencil` parts are `Split`, the depth parts `Skip`;
/// - stencil read, record with a stencil plane under a shared entry: every primary part is `Shared`;
/// - stencil read, record with no stencil plane, image of the stencil aspect alone (a stencil-only format, one entry): the primary parts are the
///   stencil bytes, `Own`;
/// - stencil read, no stencil plane, an image that has depth too: not reachable (a depth and stencil image with no stencil plane is not made
///   sparse: `stencil_input` refuses it, `prt_sparse_format_unsupported`), so an `Unplaced` answer names a record that cannot exist.
fn plane_of<'a>(record: &'a SparseRecord, held_aspect: vk::ImageAspectFlags, part: Part, want_stencil: bool) -> Plane<'a> {
    let stencil_part = matches!(part, Part::Stencil(_) | Part::StencilTail(_));
    if matches!(part, Part::Meta(_)) {
        return Plane::Skip;
    }
    if !want_stencil {
        return if stencil_part { Plane::Skip } else { Plane::Own };
    }
    match (record.stencil.as_deref(), stencil_part) {
        (Some(guest), true) => match guest.split.as_ref() {
            Some(fs) => Plane::Split(guest, fs),
            None => Plane::Unplaced,
        },
        (Some(guest), false) => if guest.split.is_some() { Plane::Skip } else { Plane::Shared(guest) },
        (None, true) => Plane::Unplaced,
        (None, false) => if held_aspect == vk::ImageAspectFlags::STENCIL { Plane::Own } else { Plane::Unplaced },
    }
}

/// Whether `part` can hold bytes of the cell the image span `span` names, by the part's own level and layer (its extent is not known): a unit
/// lies on one level of one layer, a tail on every level from the first tail level, of its layer or of all of them with a shared tail.
fn unit_may_meet(record: &SparseRecord, fs: &sparse::FormatSparse, part: Part, span: crate::gpu::native_frame::issue::seam::Span) -> bool {
    let layers = span.first..span.first.saturating_add(span.count);
    match part {
        Part::Unit(u) | Part::Stencil(u) => (span.lo..=span.hi).contains(&u.level) && layers.contains(&u.layer),
        Part::Tail(t) | Part::StencilTail(t) => {
            span.hi >= units::tail_first(fs, record.levels) && (fs.single_miptail() || layers.contains(&t.layer))
        }
        Part::Meta(_) => false,
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Check the actual native object before consulting its game backing.
    /// The active image at this base may be a different interpretation.
    pub(in crate::gpu::native_frame::images) fn retained_resource_entry(
        &self, reach: Region,
    ) -> Result<&Entry, &'static str> {
        let Resource::Image { id, surface, span } = reach.resource else {
            return Err("resource_image_binding_required");
        };
        let history = &self.contents.ledger.history;
        if history.retained_identity(surface)? != id {
            return Err("resource_image_identity_changed");
        }
        let layout = history.layout(id, surface.aspect)?;
        let end = checked_end(reach.bytes)?;
        if reach.bytes.base < layout.plane.base || end > checked_end(layout.plane)?
            || span.base != surface.base || span.lo != span.hi || span.lo as usize >= layout.layout.mips.len()
            || span.count == 0 || span.first.checked_add(span.count).is_none_or(|last| last > layout.layers)
        {
            return Err("resource_invalid_subresource");
        }
        let base = self.canon(surface.base);
        let held = self.active.surfaces.get(&base).filter(|entry| entry.image == surface.image)
            .or_else(|| self.contents.parked.get(&base)?.iter()
                .find(|p| p.e.image == surface.image).map(|p| &p.e))
            .or_else(|| self.color_replacements.iter().find(|item| item.entry.image == surface.image)
                .map(|item| &item.entry))
            .ok_or("resource_image_inactive")?;
        if !held.aspect.contains(surface.aspect) {
            return Err("resource_image_layout_changed");
        }
        if let Some(dense) = &held.dense
            && meets_sorted(&dense.spans, reach.bytes.base, end)
        {
            super::note_gap("dense_non_resident", reach);
            return Err(hole::ARENA_GAP);
        }
        Ok(held)
    }

    /// Resolve active and retained images against their own residency evidence.
    /// Buffers and mapped image planes may span Direct and Owned allocations.
    pub(in crate::gpu::native_frame) fn history_resource_backing(
        &self, arena: &dyn Arena, reach: Region,
    ) -> Result<Vec<Backing>, &'static str> {
        if let Resource::Image { .. } = reach.resource {
            let entry = self.retained_resource_entry(reach)?;
            if entry.sparse.is_some()
                && let Some(case) = self.sparse_bound_case(entry, reach, &sparse::feed::KernelLog)?
            {
                super::note_gap_case("sparse_unbound", case, reach);
                return Err(hole::ARENA_GAP);
            }
        }
        let mark = arena.range_mark().ok_or("resource_backing_mark_unavailable")?;
        crate::gpu::native_frame::cpu_writes::direct_cpu_clips(reach.bytes, mark)
    }

    /// Verify that each sparse unit intersecting this resource claim is bound.
    /// Kernel mappings alone cannot prove that Vulkan accepted a sparse bind.
    ///
    /// Three answers (the same one [`NativeImages::sparse_bound_case`] gives, here without its case): `Ok(true)` bound; `Ok(false)` unbound (the
    /// caller refuses `arena_gap`); `Err("cpu_write_mapping_changed")` the record is not current over this image (every existing retake takes it).
    pub(in crate::gpu::native_frame::images) fn resource_sparse_bound(
        &self, held: &Entry, reach: crate::gpu::native_frame::resource::Region,
    ) -> Result<bool, &'static str> {
        self.sparse_bound_case(held, reach, &sparse::feed::KernelLog).map(|unbound| unbound.is_none())
    }

    /// [`NativeImages::resource_sparse_bound`] over a given map log, with the case of an unbound answer: `Ok(None)` bound; `Ok(Some(case))` unbound,
    /// the case naming which test of the record said so; `Err` not current over this image's span, or a refusal of the reach itself.
    ///
    /// A map change that leaves the image's own bytes alone does not make its record stale: a record is not current only when the feed has map
    /// work waiting for this image, or the kernel's map changed inside the image's span since the feed last polled (`Feed::map_current_over`).
    /// A record that is missing, another image's, or has no feed or binder behind it can never become current by a retake, so those stay unbound.
    pub(in crate::gpu::native_frame::images) fn sparse_bound_case(
        &self, held: &Entry, reach: crate::gpu::native_frame::resource::Region, log: &dyn sparse::feed::MapLog,
    ) -> Result<Option<&'static str>, &'static str> {
        let Resource::Image { surface, span, .. } = reach.resource else { return Ok(Some("not_an_image")) };
        let end = checked_end(reach.bytes)?;
        let Some(id) = held.sparse else { return Ok(Some("record_missing")) };
        let Some(record) = self.sparse.record(id) else { return Ok(Some("record_missing")) };
        if record.image != surface.image || (record.layers, record.levels) != (held.layers, held.levels) {
            return Ok(Some("record_other_image"));
        }
        let Some(pending) = self.sparse.pending.as_ref() else { return Ok(Some("no_feed")) };
        if pending.waiting_for(id) {
            return Err(crate::gpu::native_frame::cpu_writes::map_changed("resident_reach.map_work_waits", reach.bytes));
        }
        if let Some(lane) = self.sparse.lane.as_ref() {
            let own = held.range.map_or((reach.bytes.base, end), |(base, len)| (base, base.saturating_add(len)));
            // The lane's lock is held for the question only; the refusal and its line come after.
            match lane.with(|feed, binder| {
                if binder.is_none() { Some("no_binder") } else if feed.map_current_over(log, id, own) { None } else { Some("map_moved") }
            }) {
                None => {}
                Some("map_moved") => {
                    return Err(crate::gpu::native_frame::cpu_writes::map_changed("resident_reach.map_moved_over_image", reach.bytes));
                }
                Some(case) => return Ok(Some(case)),
            }
        }
        let want_stencil = surface.aspect == vk::ImageAspectFlags::STENCIL;
        let mut covered = Vec::new();
        let mut extents = Vec::new();
        for &(part, resident) in &record.units {
            extents.clear();
            let mut fs = &record.fs;
            let known = match plane_of(record, held.aspect, part, want_stencil) {
                Plane::Skip => continue,
                Plane::Unplaced => return Ok(Some("stencil_plane_unknown")),
                Plane::Own => {
                    let layout = held.layout.as_ref().map_err(|why| why.name())?;
                    let base = held.range.ok_or("resource_image_layout_unavailable")?.0;
                    part_extents(record, layout, base, &record.fs, part, &mut extents)
                }
                Plane::Shared(guest) => {
                    // The same level (or the same tail) of the stencil plane: a unit of any block names the plane's whole level.
                    let part = match part {
                        Part::Unit(unit) => Part::Unit(Unit { block: None, ..unit }),
                        tail => tail,
                    };
                    part_extents(record, &guest.layout, guest.base, &record.fs, part, &mut extents)
                }
                Plane::Split(guest, split) => {
                    fs = split;
                    let part = match part {
                        Part::Stencil(unit) => Part::Unit(unit),
                        Part::StencilTail(tail) => Part::Tail(tail),
                        other => other,
                    };
                    part_extents(record, &guest.layout, guest.base, split, part, &mut extents)
                }
            };
            if !known {
                // A part whose guest bytes the layout does not hold cannot be compared by bytes. Its own level and layer say whether it can hold the reach.
                if unit_may_meet(record, fs, part, span) {
                    return Err("sparse_unit_extent_unknown");
                }
                continue;
            }
            for &(lo, hi) in &extents {
                if lo < end && reach.bytes.base < hi {
                    if resident != Residency::Resident {
                        return Ok(Some("unit_not_resident"));
                    }
                    if record.place(part).is_none() {
                        return Ok(Some("unit_unplaced"));
                    }
                    covered.push((lo.max(reach.bytes.base), hi.min(end)));
                }
            }
        }
        covered.sort_unstable();
        let mut at = reach.bytes.base;
        for (lo, hi) in covered {
            if lo > at {
                return Ok(Some("uncovered_bytes"));
            }
            at = at.max(hi);
        }
        Ok((at != end).then_some("uncovered_bytes"))
    }

    /// The sparse record stands for the binds now: the feed has no map work waiting and, with a live lane, the kernel's map has not moved since
    /// the feed looked. No feed: no record is current (a record is never taken without one).
    fn sparse_map_current(&self) -> bool {
        let Some(pending) = self.sparse.pending.as_ref() else { return false };
        if pending.waiting() {
            return false;
        }
        match self.sparse.lane.as_ref() {
            Some(lane) => lane.with(|feed, binder| binder.is_some() && !feed.gate().moved(&sparse::feed::KernelLog)),
            None => true,
        }
    }

    /// `cells` of the partner `p` at `b`, as a write of `spans` reached them (`cells_meeting`), less those whose resident parts the write does not
    /// reach. Every cell is kept for an image that is not a plain sparse colour image with a current record, or whose compression words the
    /// write may have met.
    pub(super) fn resident_reached(&self, b: u64, p: &Entry, spans: &[(u64, u64)], cells: BTreeSet<(u32, u32)>) -> BTreeSet<(u32, u32)> {
        if cells.is_empty() || (p.dense.is_none() && p.sparse.is_none())
            || p.depth_layout.is_some() || p.stencil.is_some() || p.volume || p.samples != 1
            || p.aspect != vk::ImageAspectFlags::COLOR || p.image == vk::Image::null() || p.range.is_none_or(|(lo, _)| lo != b)
            || !self.sparse_map_current()
        {
            return cells;
        }
        // The compression words of the partner are guest bytes too: a write that may have met them, or an image whose words are not placed,
        // is not a write that reached no bound part.
        let meta = self.meta_span(b, p);
        let met = |(lo, hi): (u64, u64)| spans.iter().any(|&(s, e)| s < hi && lo < e);
        if (p.compressed() && meta.is_none()) || meta.is_some_and(met) || self.aliases.color_meta.get(&b).is_some_and(|&m| met(m)) {
            return cells;
        }
        if let Some(dense) = &p.dense {
            return cells.into_iter().filter(|&(level, layer)| {
                p.cell_span(level, layer).is_none_or(|cell| dense.reached_resident(cell, spans))
            }).collect();
        }
        let Some(rec) = p.sparse.and_then(|id| self.sparse.record(id)).filter(|r| {
            r.image == p.image && (r.layers, r.levels) == (p.layers, p.levels) && !r.compressed
                && r.stencil.is_none() && r.extra.stencil.is_none() && r.geom.len() == p.levels as usize
        }) else { return cells };
        let Ok(layout) = p.layout.as_ref() else { return cells };
        let before = cells.len();
        let kept = reached_cells(rec, layout, b, spans, cells);
        if kept.len() < before && self.retirement.live_retire {
            static LINES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                crate::info!("NFRAME LIVE alias_resident_reach partner={b:#x} cells_met={before} cells_marked={} spans={spans:x?} units={} resident={}",
                    kept.len(), rec.units.len(), rec.resident_count());
            }
        }
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::entry;
    use crate::gpu::native_frame::detile::SurfaceDesc;
    use ash::vk::Handle;
    use sparse::{FormatSparse, SparseId, bindcheck, host::PendingMaps};
    use std::sync::Arc;

    const V: u64 = 0x4000_0000;
    const TILE: u64 = 0x1_0000;

    fn game(width: u32, height: u32) -> NativeLayout {
        NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 71, width, height, levels: 1, slices: 1, linear_pitch: None }).unwrap()
    }

    fn block(bx: u32, by: u32) -> Part {
        Part::Unit(Unit { layer: 0, level: 0, block: Some((bx, by)), slab: 0 })
    }

    /// The guest bytes of every 64 KiB block of the victim, in the units' order, with the (bx, by) of each.
    fn tiles(victim: &NativeLayout) -> Vec<((u32, u32), (u64, u64))> {
        let fs = fs_of(victim);
        (0..540u32.div_ceil(victim.block_h)).flat_map(|by| (0..1920u32.div_ceil(victim.block_w)).map(move |bx| (bx, by)))
            .map(|(bx, by)| ((bx, by), units::guest_extent(victim, V, 1, &fs, true, block(bx, by)).expect("a tile has bytes")))
            .collect()
    }

    fn fs_of(l: &NativeLayout) -> FormatSparse {
        FormatSparse { granularity: [l.block_w, l.block_h, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 }
    }

    /// The victim: the 1920x540 RGBA16F sparse image at `V` with a recorded full-cover write; the writer: a 1152x648 image whose last byte
    /// is the first byte of the victim's block `(8, 3)`, so it reaches the blocks before that and no block from it on. `resident` says from
    /// a block's `[lo, hi)` and that cut whether the block is bound. `tweak` changes the store before the write; returns whether the victim's
    /// row and its full cover stand after the write.
    fn scenario(resident: impl Fn((u64, u64), u64) -> bool, tweak: impl FnOnce(&mut NativeImages, SparseId)) -> (bool, bool) {
        let victim_layout = game(1920, 540);
        let writer_layout = game(1152, 648);
        let all = tiles(&victim_layout);
        let cut = all.iter().find(|t| t.0 == (8, 3)).unwrap().1.0;
        let ws = writer_layout.slice_size;
        let w = cut - ws;
        let make = |base, layout: NativeLayout, width, height, image| {
            let mut e = entry(base, layout, 1, 1, Made::Color);
            e.width = width;
            e.height = height;
            e.format = vk::Format::R16G16B16A16_SFLOAT;
            e.image = vk::Image::from_raw(image);
            e
        };
        let mut images = std::mem::ManuallyDrop::new(NativeImages::new());
        let mut victim = make(V, victim_layout, 1920, 540, 2);
        let id = images.sparse.next_id();
        victim.sparse = Some(id);
        let layout = victim.layout.as_ref().unwrap();
        let fs = fs_of(layout);
        let mut parts = units::units_of_planes(layout, V, 1, 1, &[], &fs, None, None).unwrap();
        for (part, state) in parts.iter_mut() {
            let Part::Unit(Unit { block: Some(at), .. }) = *part else { panic!("a unit a block: {part:?}") };
            let extent = all.iter().find(|t| t.0 == at).unwrap().1;
            *state = if resident(extent, cut) { Residency::Resident } else { Residency::NonResident };
        }
        images.sparse.insert(id, SparseRecord {
            image: victim.image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1, compressed: false,
            block_mode: units::block_mode(layout, &fs), geom: bindcheck::levels_of_image([1920, 540, 1], 1, false),
            mask: units::LevelMask::of(&parts, 1, 1, &fs), units: parts, extra: units::Aspects::default(), stencil: None, view: None,
        });
        images.sparse.pending = Some(Arc::new(PendingMaps::default()));
        images.surf_insert(w, make(w, writer_layout, 1152, 648, 1));
        images.surf_insert(V, victim);
        images.link_overlaps(w);
        images.mark_written_cover_with(V, 0, 0, (0, 1), Must::Whole, false);
        let key = (V, 0, 0);
        assert!(images.contents.ledger.recorded.contains(&key) && images.contents.ledger.cover_full(&key), "the victim starts proven");
        assert_eq!(images.active.surfaces[&w].cell_span(0, 0), Some((w, cut)), "the writer ends where block (8, 3) starts");
        tweak(&mut images, id);
        images.alias_write(w, Some((0, 0, (0, 1))), false, false, None);
        let kept = (images.contents.ledger.recorded.contains(&key), images.contents.ledger.cover_full(&key));
        images.active.surfaces.clear();
        images.sparse.take(id);
        kept
    }

    fn none(_: &mut NativeImages, _: SparseId) {}

    /// The live shape: the writer reaches the first blocks of the victim, which holds memory for later blocks only.
    #[test]
    fn a_write_over_unbound_blocks_only_keeps_the_recorded_row_and_cover() {
        assert_eq!(scenario(|(lo, _), cut| lo >= cut, none), (true, true));
        assert_eq!(scenario(|_, _| false, none), (true, true), "nothing bound at all: no texel the write could change");
    }

    #[test]
    fn a_write_that_meets_one_bound_block_cuts_the_cell_as_before() {
        // The last block before the cut ends exactly at it: its bytes are shared.
        assert_eq!(scenario(|(_, hi), cut| hi == cut, none), (false, false));
        assert_eq!(scenario(|(lo, _), _| lo == V, none), (false, false), "the first block");
        assert_eq!(scenario(|_, _| true, none), (false, false), "an image bound everywhere");
    }

    #[test]
    fn a_block_that_only_touches_the_write_end_is_not_met() {
        assert_eq!(scenario(|(lo, _), cut| lo == cut, none), (true, true));
    }

    #[test]
    fn the_record_must_be_the_images_and_the_map_current() {
        let bound_late = |(lo, _): (u64, u64), cut: u64| lo >= cut;
        let waiting = |images: &mut NativeImages, _| {
            images.sparse.pending.as_ref().unwrap().push(vec![sparse::MapEvent { map_gen: 1, start: 0, end: 1 }], Vec::new());
        };
        assert_eq!(scenario(bound_late, waiting), (false, false), "map work waits for the store");
        assert_eq!(scenario(bound_late, |images, _| images.sparse.pending = None), (false, false), "no feed");
        assert_eq!(scenario(bound_late, |images, id| images.sparse.records.get_mut(&id).unwrap().image = vk::Image::from_raw(9)), (false, false),
            "another image's record");
    }

    #[test]
    fn a_block_no_unit_names_is_not_known_unbound() {
        let hole = |images: &mut NativeImages, id: SparseId| {
            images.sparse.records.get_mut(&id).unwrap().units.remove(0);
        };
        assert_eq!(scenario(|(lo, _), cut| lo >= cut, hole), (false, false));
    }

    #[test]
    fn a_stencil_part_or_a_compressed_image_without_placed_metadata_keeps_the_cut() {
        let compressed = |images: &mut NativeImages, _| {
            images.active.surfaces.get_mut(&V).unwrap().dcc = true;
        };
        assert_eq!(scenario(|(lo, _), cut| lo >= cut, compressed), (false, false));
        let stencil = |images: &mut NativeImages, id: SparseId| {
            images.sparse.records.get_mut(&id).unwrap().units.push((Part::Stencil(Unit { layer: 0, level: 0, block: None, slab: 0 }), Residency::Resident));
        };
        assert_eq!(scenario(|(lo, _), cut| lo >= cut, stencil), (false, false));
    }

    #[test]
    fn the_pure_rule_keeps_cells_with_a_resident_tail_or_unplaced_parts() {
        let layout = game(1920, 540);
        let fs = fs_of(&layout);
        let all = tiles(&layout);
        let parts: Vec<(Part, Residency)> = all.iter().map(|t| (block(t.0.0, t.0.1), Residency::NonResident)).collect();
        let rec = SparseRecord {
            image: vk::Image::from_raw(2), fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1, compressed: false,
            block_mode: units::block_mode(&layout, &fs), geom: bindcheck::levels_of_image([1920, 540, 1], 1, false),
            mask: units::LevelMask::of(&parts, 1, 1, &fs), units: parts, extra: units::Aspects::default(), stencil: None, view: None,
        };
        let cell = BTreeSet::from([(0, 0)]);
        assert!(reached_cells(&rec, &layout, V, &[(V, V + TILE)], cell.clone()).is_empty(), "nothing bound");
        assert_eq!(reached_cells(&rec, &layout, V, &[(V, V + TILE)], BTreeSet::new()), BTreeSet::new());
        // A slab or a non-block unit in a block-mode record is not a block the extent can place.
        let mut odd = rec_clone(&rec);
        odd.units[0] = (Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 }), Residency::NonResident);
        assert_eq!(reached_cells(&odd, &layout, V, &[(V, V + TILE)], cell.clone()), cell);
    }

    use crate::gpu::native_frame::images::version::ImageId;
    use crate::gpu::native_frame::issue::seam::{Span, Surface};
    use sparse::feed::{MapLog, Pages, SparseLane};
    use sparse::host::ImageUnits;
    use sparse::{BindList, MapEvent, PageRef, SparseBinds};
    use std::cell::{Cell, RefCell};

    /// The kernel log of a test: the generation now, the changes made, and whether the ring has lost its history.
    struct Log {
        now: Cell<u64>,
        events: RefCell<Vec<MapEvent>>,
        lost: Cell<bool>,
        reads: Cell<u32>,
    }
    impl Log {
        fn change(&self, start: u64, end: u64) {
            self.now.set(self.now.get() + 1);
            self.events.borrow_mut().push(MapEvent { map_gen: self.now.get(), start, end });
        }
    }
    impl MapLog for Log {
        fn generation(&self) -> u64 {
            self.now.get()
        }
        fn changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
            self.reads.set(self.reads.get() + 1);
            (!self.lost.get()).then(|| (self.now.get(), self.events.borrow().iter().filter(|e| e.map_gen > generation).copied().collect()))
        }
    }

    /// A pool that places every part and a bind queue that takes every list.
    struct Pool;
    impl Pages for Pool {
        fn place(&mut self, _: SparseId, _: Part) -> Result<PageRef, &'static str> {
            Ok(PageRef { chunk: 0, offset: 0 })
        }
    }
    impl SparseBinds for Pool {
        fn queue(&mut self, _: vk::Image, _: BindList) -> u64 {
            0
        }
    }

    struct Fix {
        images: std::mem::ManuallyDrop<NativeImages>,
        id: SparseId,
        log: Log,
        lane: Arc<SparseLane>,
        tiles: Vec<((u32, u32), (u64, u64))>,
    }

    impl Fix {
        /// The victim of the module's other tests (1920x540 RGBA16F at `V`, one unit per 64 KiB block, `resident` says which are bound), a lane
        /// whose feed follows it with a binder, an empty pending list, and a log at generation 1 that the feed has seen.
        fn new(resident: impl Fn((u64, u64)) -> bool) -> Fix {
            let layout = game(1920, 540);
            let all = tiles(&layout);
            let mut images = std::mem::ManuallyDrop::new(NativeImages::new());
            let mut victim = entry(V, layout.clone(), 1, 1, Made::Color);
            victim.width = 1920;
            victim.height = 540;
            victim.format = vk::Format::R16G16B16A16_SFLOAT;
            victim.image = vk::Image::from_raw(2);
            let id = images.sparse.next_id();
            victim.sparse = Some(id);
            let fs = fs_of(&layout);
            let mut parts = units::units_of_planes(&layout, V, 1, 1, &[], &fs, None, None).unwrap();
            for (part, state) in parts.iter_mut() {
                let Part::Unit(Unit { block: Some(at), .. }) = *part else { panic!("a unit a block: {part:?}") };
                let extent = all.iter().find(|t| t.0 == at).unwrap().1;
                *state = if resident(extent) { Residency::Resident } else { Residency::NonResident };
            }
            images.sparse.insert(id, SparseRecord {
                image: victim.image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1, compressed: false,
                block_mode: units::block_mode(&layout, &fs), geom: bindcheck::levels_of_image([1920, 540, 1], 1, false),
                mask: units::LevelMask::of(&parts, 1, 1, &fs), units: parts.clone(), extra: units::Aspects::default(), stencil: None, view: None,
            });
            images.sparse.pending = Some(Arc::new(PendingMaps::default()));
            let lane = Arc::new(SparseLane::new());
            lane.set_binder(Box::new(Pool));
            let map = Box::new(ImageUnits { layout: layout.clone(), base: V, layers: 1, levels: 1, fs });
            lane.with(|feed, _| feed.register(id, victim.image, V, V + layout.slice_size, map, parts, 1));
            images.sparse.lane = Some(lane.clone());
            images.surf_insert(V, victim);
            let log = Log { now: Cell::new(1), events: RefCell::new(Vec::new()), lost: Cell::new(false), reads: Cell::new(0) };
            Fix { images, id, log, lane, tiles: all }
        }

        /// The cell of the victim over the bytes of its block `at`, as a read reaches it.
        fn reach(&self, at: (u32, u32)) -> Region {
            let (lo, hi) = self.tiles.iter().find(|t| t.0 == at).unwrap().1;
            let image = self.images.active.surfaces[&V].image;
            Region {
                resource: Resource::Image {
                    id: ImageId { logical: 1, incarnation: 1 },
                    surface: Surface {
                        base: V, image, view: vk::ImageView::null(), format: vk::Format::R16G16B16A16_SFLOAT,
                        extent: vk::Extent3D { width: 1920, height: 540, depth: 1 }, aspect: vk::ImageAspectFlags::COLOR,
                        image_aspect: vk::ImageAspectFlags::COLOR,
                    },
                    span: Span { base: V, lo: 0, hi: 0, first: 0, count: 1 },
                },
                bytes: GuestRange { base: lo, len: hi - lo },
                rect: None, z: None, samples: None,
            }
        }

        fn ask(&self, at: (u32, u32)) -> Result<Option<&'static str>, &'static str> {
            self.images.sparse_bound_case(&self.images.active.surfaces[&V], self.reach(at), &self.log)
        }

        /// The submission poll: the feed takes the changes in (`nonres` is what the arena says is unmapped), the work goes to the store's list.
        fn poll(&self, nonres: Vec<(u64, u64)>) {
            let out = self.lane.with(|feed, _| feed.poll(&self.log, &move |_| nonres.clone(), &mut Pool));
            self.images.sparse.pending.as_ref().unwrap().push(out.events, out.changes);
        }
    }

    #[test]
    fn a_map_change_outside_the_image_does_not_unbind_a_bound_read() {
        let fix = Fix::new(|_| true);
        assert_eq!(fix.ask((0, 0)), Ok(None), "nothing moved");
        fix.log.change(0x1000, 0x2000);
        assert!(fix.lane.with(|feed, _| feed.gate().moved(&fix.log)), "the gate moved: the old test would have said unbound");
        assert_eq!(fix.ask((0, 0)), Ok(None));
        assert_eq!(fix.ask((5, 2)), Ok(None));
    }

    #[test]
    fn a_map_change_inside_the_image_is_not_current_until_the_feed_has_polled() {
        let fix = Fix::new(|_| true);
        let (lo, _) = fix.tiles.iter().find(|t| t.0 == (3, 1)).unwrap().1;
        fix.log.change(lo + 0x100, lo + 0x200);
        assert_eq!(fix.ask((0, 0)), Err("cpu_write_mapping_changed"), "a retake is asked for, not an unbound answer");
        // The retake after the map work: the poll has taken the change in, the record stands.
        fix.poll(Vec::new());
        assert_eq!(fix.ask((0, 0)), Ok(None));
        // The ring that no longer reaches back is not a current record either.
        fix.log.change(lo, lo + 8);
        fix.log.lost.set(true);
        assert_eq!(fix.ask((0, 0)), Err("cpu_write_mapping_changed"));
    }

    #[test]
    fn map_work_waiting_for_this_image_is_not_current() {
        let fix = Fix::new(|_| true);
        let (lo, hi) = fix.tiles.iter().find(|t| t.0 == (0, 0)).unwrap().1;
        fix.log.change(lo, hi);
        fix.poll(vec![(lo, hi)]);
        assert!(fix.images.sparse.pending.as_ref().unwrap().waiting_for(fix.id));
        assert_eq!(fix.ask((1, 0)), Err("cpu_write_mapping_changed"), "the store has not taken the unmap of block (0, 0)");
        fix.images.sparse.pending.as_ref().unwrap().take();
        assert_eq!(fix.ask((1, 0)), Ok(None), "taken");
    }

    #[test]
    fn a_unit_the_record_shows_unbound_under_the_reach_is_still_unbound() {
        let fix = Fix::new(|(lo, _)| lo != V);
        assert_eq!(fix.ask((0, 0)), Ok(Some("unit_not_resident")));
        assert_eq!(fix.ask((1, 0)), Ok(None), "a bound block next to it");
        // A change of memory elsewhere does not turn the answer into a retake or into bound.
        fix.log.change(0x1000, 0x2000);
        assert_eq!(fix.ask((0, 0)), Ok(Some("unit_not_resident")));
        assert_eq!(fix.ask((1, 0)), Ok(None));
    }

    #[test]
    fn the_cases_of_a_record_that_no_retake_can_make_current_stay_unbound() {
        let mut fix = Fix::new(|_| true);
        let id = fix.id;
        fix.images.sparse.records.get_mut(&id).unwrap().image = vk::Image::from_raw(9);
        assert_eq!(fix.ask((0, 0)), Ok(Some("record_other_image")));
        fix.images.sparse.records.get_mut(&id).unwrap().image = vk::Image::from_raw(2);
        assert_eq!(fix.ask((0, 0)), Ok(None));
        fix.images.sparse.pending = None;
        assert_eq!(fix.ask((0, 0)), Ok(Some("no_feed")));
        let mut fix = Fix::new(|_| true);
        fix.images.sparse.lane = Some(Arc::new(SparseLane::new()));
        assert_eq!(fix.ask((0, 0)), Ok(Some("no_binder")), "a lane with no binder binds nothing");
    }

    #[test]
    fn a_unit_with_no_known_extent_is_skipped_when_it_cannot_meet_the_reach_and_refused_when_it_may() {
        let mut fix = Fix::new(|_| true);
        let id = fix.id;
        // A slab unit of a layout that is not a volume has no bytes. Layer 5 is not a layer of the reach.
        let slab = |layer| (Part::Unit(Unit { layer, level: 0, block: None, slab: 1 }), Residency::Resident);
        fix.images.sparse.records.get_mut(&id).unwrap().units.push(slab(5));
        assert_eq!(fix.ask((0, 0)), Ok(None), "another layer: skipped");
        fix.images.sparse.records.get_mut(&id).unwrap().units.push(slab(0));
        assert_eq!(fix.ask((0, 0)), Err("sparse_unit_extent_unknown"), "its own layer and level: it may hold the reach");
    }

    #[test]
    fn a_block_no_unit_names_leaves_its_bytes_unbound() {
        let mut fix = Fix::new(|_| true);
        let id = fix.id;
        let units = &mut fix.images.sparse.records.get_mut(&id).unwrap().units;
        let hole = units.iter().position(|u| matches!(u.0, Part::Unit(Unit { block: Some((2, 0)), .. }))).unwrap();
        units.remove(hole);
        assert_eq!(fix.ask((2, 0)), Ok(Some("uncovered_bytes")));
        assert_eq!(fix.ask((3, 0)), Ok(None));
    }

    #[test]
    fn the_checks_of_one_generation_read_the_log_once() {
        let fix = Fix::new(|_| true);
        fix.log.change(0x1000, 0x2000);
        for at in [(0, 0), (1, 0), (2, 0), (3, 0)] {
            assert_eq!(fix.ask(at), Ok(None));
        }
        assert_eq!(fix.log.reads.get(), 1);
    }

    fn rec_of(fs: FormatSparse, layers: u32, levels: u32) -> SparseRecord {
        SparseRecord {
            image: vk::Image::from_raw(2), fs, block_bytes: 65536, memory_type_bits: 1, levels, layers, compressed: false, block_mode: true,
            geom: Vec::new(), units: Vec::new(), mask: units::LevelMask::of(&[], layers, levels, &fs), extra: units::Aspects::default(),
            stencil: None, view: None,
        }
    }

    #[test]
    fn a_shared_tail_lies_in_every_layer_and_a_layer_tail_in_its_own() {
        let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 71, width: 256, height: 256, levels: 4, slices: 2, linear_pitch: None }).unwrap();
        let tail = |flags| FormatSparse { granularity: [layout.block_w, layout.block_h, 1], flags, first_tail_lod: 2, tail_size: 0x1000, tail_offset: 0, tail_stride: 0 };
        let (own, shared) = (tail(vk::SparseImageFormatFlags::empty()), tail(vk::SparseImageFormatFlags::SINGLE_MIPTAIL));
        let mut out = Vec::new();
        assert!(part_extents(&rec_of(shared, 2, 4), &layout, V, &shared, Part::Tail(sparse::Tail { layer: 0 }), &mut out));
        assert_eq!(out.len(), 2, "one extent for each layer's slice");
        assert_eq!(out[1].0, out[0].0 + layout.slice_size);
        assert_eq!(out[1].1 - out[1].0, out[0].1 - out[0].0);
        out.clear();
        assert!(part_extents(&rec_of(own, 2, 4), &layout, V, &own, Part::Tail(sparse::Tail { layer: 1 }), &mut out));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, units::guest_extent(&layout, V, 4, &own, true, Part::Tail(sparse::Tail { layer: 1 })).unwrap().0);
        // A layout that has fewer levels than the record names gives no tail extent.
        out.clear();
        let short = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 71, width: 256, height: 256, levels: 1, slices: 1, linear_pitch: None }).unwrap();
        assert!(!part_extents(&rec_of(own, 1, 4), &short, V, &own, Part::Tail(sparse::Tail { layer: 0 }), &mut out));
        assert!(out.is_empty());
    }

    #[test]
    fn a_part_may_meet_a_cell_by_its_own_level_and_layer() {
        let layout = game(256, 256);
        let fs = FormatSparse { first_tail_lod: 2, tail_size: 0x1000, ..fs_of(&layout) };
        let shared = FormatSparse { flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL, ..fs };
        let rec = rec_of(fs, 4, 4);
        let cell = |lo, hi, first, count| Span { base: V, lo, hi, first, count };
        let unit = |layer, level| Part::Unit(Unit { layer, level, block: None, slab: 1 });
        assert!(unit_may_meet(&rec, &fs, unit(1, 0), cell(0, 0, 1, 1)));
        assert!(!unit_may_meet(&rec, &fs, unit(1, 0), cell(0, 0, 2, 1)), "another layer");
        assert!(!unit_may_meet(&rec, &fs, unit(1, 1), cell(0, 0, 1, 1)), "another level");
        assert!(unit_may_meet(&rec, &fs, unit(3, 1), cell(0, 2, 2, 2)), "a span of levels and layers");
        let tail = Part::Tail(sparse::Tail { layer: 2 });
        assert!(unit_may_meet(&rec, &fs, tail, cell(2, 2, 2, 1)));
        assert!(!unit_may_meet(&rec, &fs, tail, cell(1, 1, 2, 1)), "a level before the tail");
        assert!(!unit_may_meet(&rec, &fs, tail, cell(2, 2, 0, 1)), "another layer's own tail");
        assert!(unit_may_meet(&rec, &shared, tail, cell(2, 2, 0, 1)), "a shared tail holds every layer");
        assert!(!unit_may_meet(&rec, &fs, Part::Meta(sparse::Tail { layer: 0 }), cell(0, 3, 0, 4)));
    }

    #[test]
    fn a_block_unit_has_its_tile_whatever_the_records_flag_says() {
        let mut fix = Fix::new(|(lo, _)| lo != V);
        let id = fix.id;
        fix.images.sparse.records.get_mut(&id).unwrap().block_mode = false;
        assert_eq!(fix.ask((0, 0)), Ok(Some("unit_not_resident")), "an unbound tile is the answer, not an unknown extent");
        // The record's own place for a tile is the block bind it never made with this flag: the memory is not there, so the answer is unbound too.
        assert_eq!(fix.ask((1, 0)), Ok(Some("unit_unplaced")));
        fix.images.sparse.records.get_mut(&id).unwrap().block_mode = true;
        assert_eq!(fix.ask((1, 0)), Ok(None), "the flag the layout gives: bound");
    }

    /// A block unit of a layout that is not a 64 KiB tiled one has no tile; a unit with no block and a slab is a shape nothing forms or places.
    #[test]
    fn a_unit_the_layout_holds_no_bytes_for_has_no_extent() {
        let layout = game(1920, 540);
        let fs = fs_of(&layout);
        let tile = block(1, 0);
        assert!(unit_extent(&layout, V, 1, &fs, tile).is_some());
        let mut linear = layout.clone();
        linear.linear = true;
        assert_eq!(unit_extent(&linear, V, 1, &fs, tile), None);
        let mut small = layout.clone();
        small.block_log2 = 12;
        assert_eq!(unit_extent(&small, V, 1, &fs, tile), None);
        assert_eq!(unit_extent(&layout, V, 1, &fs, Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 2 })), None);
        assert_eq!(unit_extent(&layout, V, 1, &fs, block(99, 0)), None, "a tile past the level");
        assert!(unit_extent(&layout, V, 1, &fs, Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 })).is_some(), "a whole level");
    }

    fn lone_region(image: vk::Image, aspect: vk::ImageAspectFlags, bytes: (u64, u64)) -> Region {
        Region {
            resource: Resource::Image {
                id: ImageId { logical: 1, incarnation: 1 },
                surface: Surface {
                    base: V, image, view: vk::ImageView::null(), format: vk::Format::R16G16B16A16_SFLOAT,
                    extent: vk::Extent3D { width: 64, height: 64, depth: 1 }, aspect, image_aspect: aspect,
                },
                span: Span { base: V, lo: 0, hi: 0, first: 0, count: 1 },
            },
            bytes: GuestRange { base: bytes.0, len: bytes.1 - bytes.0 },
            rect: None, z: None, samples: None,
        }
    }

    /// One sparse image at `V` with a record of `parts`, no lane (a record with no feed behind it is read as it stands) and an empty pending list.
    fn lone(
        layout: &NativeLayout, aspect: vk::ImageAspectFlags, fs: FormatSparse, dims: [u32; 3], parts: Vec<(Part, Residency)>,
        stencil: Option<sparse::host::StencilGuest>, extra: units::Aspects, record_block_mode: bool,
    ) -> (std::mem::ManuallyDrop<NativeImages>, SparseId) {
        let mut images = std::mem::ManuallyDrop::new(NativeImages::new());
        let mut e = entry(V, layout.clone(), 1, 1, Made::Color);
        e.width = dims[0];
        e.height = dims[1];
        e.aspect = aspect;
        e.image = vk::Image::from_raw(2);
        let id = images.sparse.next_id();
        e.sparse = Some(id);
        let mask = units::LevelMask::of_planes(&parts, 1, 1, &fs, &extra);
        images.sparse.insert(id, SparseRecord {
            image: e.image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1, compressed: false, block_mode: record_block_mode,
            geom: bindcheck::levels_of_image(dims, 1, false), mask, units: parts, extra,
            stencil: stencil.map(Box::new), view: None,
        });
        images.sparse.pending = Some(Arc::new(PendingMaps::default()));
        images.surf_insert(V, e);
        (images, id)
    }

    fn no_log() -> Log {
        Log { now: Cell::new(1), events: RefCell::new(Vec::new()), lost: Cell::new(false), reads: Cell::new(0) }
    }

    /// A volume of 2 x 2 x 2 thick blocks: its block units carry their z coordinate, and a tile of z block 1 lies after every tile of z block 0.
    #[test]
    fn the_tiles_of_a_volume_are_placed_by_their_own_slab() {
        let layout = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 14, width: 64, height: 64, levels: 1, slices: 64, linear_pitch: None }).unwrap();
        let fs = FormatSparse { granularity: [32, 32, 32], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        assert!(units::block_mode(&layout, &fs));
        let parts = units::units_of(&layout, V, 1, 1, &[], &fs).unwrap();
        assert_eq!(parts.len(), 8);
        let bytes = |part| unit_extent(&layout, V, 1, &fs, part).unwrap();
        let tile = |bx, by, slab| Part::Unit(Unit { layer: 0, level: 0, block: Some((bx, by)), slab });
        assert_eq!(bytes(tile(0, 0, 0)).0, V);
        assert!(bytes(tile(1, 1, 0)).1 <= bytes(tile(0, 0, 1)).0, "slab 0 ends before slab 1 starts");
        // Each tile has its bytes whatever the record's flag says: with the layout's flag every bound tile is bound and a non-resident one is unbound;
        // with the other flag the record places no tile, so a resident one is unbound (`unit_unplaced`) and a non-resident one is the same answer as before.
        for flag in [true, false] {
            let mut parts = parts.clone();
            let (images, id) = lone(&layout, vk::ImageAspectFlags::COLOR, fs, [64, 64, 64], parts.clone(), None, units::Aspects::default(), flag);
            let held = &images.active.surfaces[&V];
            let log = no_log();
            for (part, _) in &parts {
                let (lo, hi) = bytes(*part);
                let want = if flag { Ok(None) } else { Ok(Some("unit_unplaced")) };
                assert_eq!(images.sparse_bound_case(held, lone_region(held.image, vk::ImageAspectFlags::COLOR, (lo, hi)), &log), want, "flag {flag} {part:?}");
            }
            parts[5].1 = Residency::NonResident;
            let want = bytes(parts[5].0);
            let (images, _) = lone(&layout, vk::ImageAspectFlags::COLOR, fs, [64, 64, 64], parts, None, units::Aspects::default(), flag);
            let held = &images.active.surfaces[&V];
            assert_eq!(images.sparse_bound_case(held, lone_region(held.image, vk::ImageAspectFlags::COLOR, want), &log), Ok(Some("unit_not_resident")));
            let _ = id;
        }
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Shape {
        Shared,
        Split,
        StencilOnly,
        NoPlane,
    }

    const S: u64 = V + 0x100_0000;

    fn stencil_plane() -> NativeLayout {
        NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, format: 1, width: 256, height: 256, levels: 1, slices: 1, linear_pitch: None }).unwrap()
    }

    /// A 256x256 depth and stencil image of each shape the device and the engine can give it: a shared entry (one block holds both planes), two
    /// entries, the stencil aspect alone, and the made-up record with no stencil plane.
    fn depth_stencil(shape: Shape, tweak: impl Fn(&Part) -> Residency) -> (std::mem::ManuallyDrop<NativeImages>, NativeLayout, NativeLayout, vk::ImageAspectFlags) {
        use sparse::host::StencilGuest;
        let depth = game(256, 256);
        let st = stencil_plane();
        let (fs, fs_s) = (fs_of(&depth), fs_of(&st));
        let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let plane_geom = units::PlaneGeom {
            aspect: vk::ImageAspectFlags::STENCIL.as_raw(), fs: fs_s, levels: bindcheck::levels_of_image([256, 256, 1], 1, false),
            block_mode: units::block_mode(&st, &fs_s),
        };
        let stencil_in = |split| Some(units::StencilIn { layout: &st, base: S, split });
        let (layout, aspect, fs_rec, mut parts, guest, extra) = match shape {
            Shape::Shared => (depth.clone(), both, fs, units::units_of_planes(&depth, V, 1, 1, &[], &fs, stencil_in(None), None).unwrap(),
                Some(StencilGuest { layout: st.clone(), base: S, split: None }), units::Aspects::default()),
            Shape::Split => (depth.clone(), both, fs, units::units_of_planes(&depth, V, 1, 1, &[], &fs, stencil_in(Some(&fs_s)), None).unwrap(),
                Some(StencilGuest { layout: st.clone(), base: S, split: Some(fs_s) }), units::Aspects { stencil: Some(plane_geom), meta: None }),
            Shape::StencilOnly => (st.clone(), vk::ImageAspectFlags::STENCIL, fs_s, units::units_of_planes(&st, V, 1, 1, &[], &fs_s, None, None).unwrap(),
                None, units::Aspects::default()),
            Shape::NoPlane => (depth.clone(), both, fs, units::units_of_planes(&depth, V, 1, 1, &[], &fs, None, None).unwrap(),
                None, units::Aspects::default()),
        };
        for (part, state) in parts.iter_mut() {
            *state = tweak(part);
        }
        let block_mode = units::block_mode(&layout, &fs_rec);
        let (images, _) = lone(&layout, aspect, fs_rec, [256, 256, 1], parts, guest, extra, block_mode);
        (images, depth, st, aspect)
    }

    fn ask_aspect(images: &NativeImages, aspect: vk::ImageAspectFlags, bytes: (u64, u64)) -> Result<Option<&'static str>, &'static str> {
        let held = &images.active.surfaces[&V];
        images.sparse_bound_case(held, lone_region(held.image, aspect, bytes), &no_log())
    }

    const STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;
    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;

    /// A stencil read of a depth and stencil image under one shared entry is asked of the blocks of that entry over the stencil plane's own bytes.
    #[test]
    fn a_stencil_read_under_a_shared_entry_is_checked_over_the_stencil_plane() {
        let stencil_all = (S, S + stencil_plane().slice_size);
        let (images, depth, _, _) = depth_stencil(Shape::Shared, |_| Residency::Resident);
        assert_eq!(ask_aspect(&images, STENCIL, stencil_all), Ok(None), "every block bound: the stencil plane is bound");
        let first = units::guest_extent(&depth, V, 1, &fs_of(&depth), true, block(0, 0)).unwrap();
        assert_eq!(ask_aspect(&images, DEPTH, first), Ok(None));
        let unbound_block = |p: &Part| if *p == block(1, 0) { Residency::NonResident } else { Residency::Resident };
        let (images, _, _, _) = depth_stencil(Shape::Shared, unbound_block);
        assert_eq!(ask_aspect(&images, STENCIL, stencil_all), Ok(Some("unit_not_resident")), "a block of the shared entry holds stencil bytes too");
        assert_eq!(ask_aspect(&images, DEPTH, first), Ok(None), "a depth read of a bound block is unchanged");
    }

    #[test]
    fn a_stencil_read_under_an_entry_of_its_own_is_asked_of_the_stencil_parts_only() {
        let stencil_all = (S, S + stencil_plane().slice_size);
        let (images, depth, _, _) = depth_stencil(Shape::Split, |_| Residency::Resident);
        assert_eq!(ask_aspect(&images, STENCIL, stencil_all), Ok(None));
        let first = units::guest_extent(&depth, V, 1, &fs_of(&depth), true, block(0, 0)).unwrap();
        // A depth part that is not bound does not make a stencil read unbound, and a stencil part that is not bound does not make a depth read so.
        let (images, _, _, _) = depth_stencil(Shape::Split, |p| if matches!(p, Part::Unit(_)) { Residency::NonResident } else { Residency::Resident });
        assert_eq!(ask_aspect(&images, STENCIL, stencil_all), Ok(None), "the depth blocks are not the stencil plane's");
        assert_eq!(ask_aspect(&images, DEPTH, first), Ok(Some("unit_not_resident")));
        let (images, _, _, _) = depth_stencil(Shape::Split, |p| if matches!(p, Part::Stencil(_)) { Residency::NonResident } else { Residency::Resident });
        assert_eq!(ask_aspect(&images, STENCIL, stencil_all), Ok(Some("unit_not_resident")));
        assert_eq!(ask_aspect(&images, DEPTH, first), Ok(None));
    }

    /// A stencil-only format has one entry, which is the stencil plane itself: its parts are the stencil bytes.
    #[test]
    fn a_stencil_only_image_is_read_over_its_own_parts() {
        let all = (V, V + stencil_plane().slice_size);
        let (images, _, _, _) = depth_stencil(Shape::StencilOnly, |_| Residency::Resident);
        assert_eq!(ask_aspect(&images, STENCIL, all), Ok(None));
        let (images, _, _, _) = depth_stencil(Shape::StencilOnly, |_| Residency::NonResident);
        assert_eq!(ask_aspect(&images, STENCIL, all), Ok(Some("unit_not_resident")));
    }

    /// A depth and stencil record with no stencil plane is not one the engine makes (`stencil_input` refuses the image); the name stays for a record that
    /// says so. A depth read of it is as for any image.
    #[test]
    fn a_depth_and_stencil_record_with_no_stencil_plane_names_the_stencil_read_only() {
        let (images, depth, _, _) = depth_stencil(Shape::NoPlane, |_| Residency::Resident);
        assert_eq!(ask_aspect(&images, STENCIL, (S, S + 0x100)), Ok(Some("stencil_plane_unknown")));
        let first = units::guest_extent(&depth, V, 1, &fs_of(&depth), true, block(0, 0)).unwrap();
        assert_eq!(ask_aspect(&images, DEPTH, first), Ok(None));
    }

    /// Every value of what `unit_may_meet` reads of a part and of the cell: level, layer, tail, slab, and the cell's own span.
    #[test]
    fn what_a_part_may_meet_is_its_level_layer_tail_and_never_its_slab() {
        let layout = game(256, 256);
        let fs = FormatSparse { first_tail_lod: 2, tail_size: 0x1000, ..fs_of(&layout) };
        let shared = FormatSparse { flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL, ..fs };
        let none = FormatSparse { tail_size: 0, ..fs };
        let rec = rec_of(fs, 4, 4);
        let cell = |lo, hi, first, count| Span { base: V, lo, hi, first, count };
        // slab: any value of a unit of the cell's level and layer may meet it, and none of another level or layer does.
        for slab in [0, 1, 7, u32::MAX] {
            for stencil in [false, true] {
                let u = Unit { layer: 1, level: 1, block: None, slab };
                let part = if stencil { Part::Stencil(u) } else { Part::Unit(u) };
                assert!(unit_may_meet(&rec, &fs, part, cell(1, 1, 1, 1)), "slab {slab} stencil {stencil}");
                assert!(!unit_may_meet(&rec, &fs, part, cell(0, 0, 1, 1)));
                assert!(!unit_may_meet(&rec, &fs, part, cell(1, 1, 0, 1)));
            }
        }
        // layer: the first, the last and past the last of the cell's layers; a count whose end overflows saturates and does not wrap.
        let unit = |layer| Part::Unit(Unit { layer, level: 0, block: None, slab: 0 });
        assert!(unit_may_meet(&rec, &fs, unit(2), cell(0, 0, 2, 3)));
        assert!(unit_may_meet(&rec, &fs, unit(4), cell(0, 0, 2, 3)));
        assert!(!unit_may_meet(&rec, &fs, unit(5), cell(0, 0, 2, 3)));
        assert!(!unit_may_meet(&rec, &fs, unit(1), cell(0, 0, 2, 3)));
        assert!(unit_may_meet(&rec, &fs, unit(u32::MAX - 1), cell(0, 0, u32::MAX - 3, u32::MAX)));
        // level: a level span of the cell, its edges both ways.
        let at = |level| Part::Unit(Unit { layer: 0, level, block: None, slab: 0 });
        assert!(unit_may_meet(&rec, &fs, at(1), cell(1, 3, 0, 1)) && unit_may_meet(&rec, &fs, at(3), cell(1, 3, 0, 1)));
        assert!(!unit_may_meet(&rec, &fs, at(0), cell(1, 3, 0, 1)) && !unit_may_meet(&rec, &fs, at(4), cell(1, 3, 0, 1)));
        // tail: the tail's levels from `first_tail_lod`, own layer or every layer; no tail when the device reports none; stencil tail like a tail.
        let tail = |layer| Part::Tail(sparse::Tail { layer });
        assert!(unit_may_meet(&rec, &fs, tail(0), cell(0, 2, 0, 1)) && unit_may_meet(&rec, &fs, tail(0), cell(3, 3, 0, 1)));
        assert!(!unit_may_meet(&rec, &fs, tail(0), cell(0, 1, 0, 1)));
        assert!(!unit_may_meet(&rec, &fs, tail(1), cell(2, 2, 0, 1)) && unit_may_meet(&rec, &shared, tail(1), cell(2, 2, 0, 1)));
        assert!(!unit_may_meet(&rec, &none, tail(0), cell(0, 3, 0, 4)), "no tail: levels hold everything");
        assert!(unit_may_meet(&rec, &fs, Part::StencilTail(sparse::Tail { layer: 0 }), cell(2, 3, 0, 1)));
        assert!(!unit_may_meet(&rec, &fs, Part::Meta(sparse::Tail { layer: 0 }), cell(0, 3, 0, 4)));
    }

    fn rec_clone(r: &SparseRecord) -> SparseRecord {
        SparseRecord {
            image: r.image, fs: r.fs, block_bytes: r.block_bytes, memory_type_bits: r.memory_type_bits, levels: r.levels, layers: r.layers,
            compressed: r.compressed, block_mode: r.block_mode, geom: r.geom.clone(), extra: units::Aspects::default(), stencil: None,
            units: r.units.clone(), mask: r.mask.clone(), view: r.view,
        }
    }
}
