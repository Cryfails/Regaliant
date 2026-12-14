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

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::resource::{Backing, Region, Resource, ResourceHistory, checked_end};
use sparse::{Part, Residency, make::SparseRecord, units};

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
            if entry.sparse.is_some() && !self.resource_sparse_bound(entry, reach)? {
                super::note_gap("sparse_unbound", reach);
                return Err(hole::ARENA_GAP);
            }
        }
        let mark = arena.range_mark().ok_or("resource_backing_mark_unavailable")?;
        crate::gpu::native_frame::cpu_writes::direct_cpu_clips(reach.bytes, mark)
    }

    /// Verify that each sparse unit intersecting this resource claim is bound.
    /// Kernel mappings alone cannot prove that Vulkan accepted a sparse bind.
    pub(in crate::gpu::native_frame::images) fn resource_sparse_bound(
        &self, held: &Entry, reach: crate::gpu::native_frame::resource::Region,
    ) -> Result<bool, &'static str> {
        let Resource::Image { surface, .. } = reach.resource else { return Ok(false) };
        let end = checked_end(reach.bytes)?;
        let Some(record) = held.sparse.and_then(|id| self.sparse.record(id))
            .filter(|record| record.image == surface.image
                && (record.layers, record.levels) == (held.layers, held.levels)
                && self.sparse_map_current())
        else { return Ok(false) };
        let layout = held.layout.as_ref().map_err(|why| why.name())?;
        let mut covered = Vec::new();
        for &(part, resident) in &record.units {
            if matches!(part, Part::Meta(_)) { continue; }
            let stencil = matches!(part, Part::Stencil(_) | Part::StencilTail(_));
            if stencil != (surface.aspect == vk::ImageAspectFlags::STENCIL) {
                if !stencil && surface.aspect == vk::ImageAspectFlags::STENCIL && record.stencil.is_none() {
                    return Ok(false);
                }
                continue;
            }
            let range = if stencil {
                record.stencil.as_ref().and_then(|guest| {
                    let fs = guest.split.as_ref()?;
                    let part = match part {
                        Part::Stencil(unit) => Part::Unit(unit),
                        Part::StencilTail(tail) => Part::Tail(tail),
                        _ => return None,
                    };
                    units::guest_extent(&guest.layout, guest.base, record.levels, fs, units::block_mode(&guest.layout, fs), part)
                })
            } else {
                units::guest_extent(layout, held.range.ok_or("resource_image_layout_unavailable")?.0, record.levels,
                    &record.fs, record.block_mode, part)
            };
            let Some((lo, hi)) = range else { return Ok(false) };
            if lo < end && reach.bytes.base < hi {
                if resident != Residency::Resident || record.place(part).is_none() {
                    return Ok(false);
                }
                covered.push((lo.max(reach.bytes.base), hi.min(end)));
            }
        }
        covered.sort_unstable();
        let mut at = reach.bytes.base;
        for (lo, hi) in covered {
            if lo > at {
                return Ok(false);
            }
            at = at.max(hi);
        }
        Ok(at == end)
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
    use sparse::{FormatSparse, SparseId, Unit, bindcheck, host::PendingMaps};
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

    fn rec_clone(r: &SparseRecord) -> SparseRecord {
        SparseRecord {
            image: r.image, fs: r.fs, block_bytes: r.block_bytes, memory_type_bits: r.memory_type_bits, levels: r.levels, layers: r.layers,
            compressed: r.compressed, block_mode: r.block_mode, geom: r.geom.clone(), extra: units::Aspects::default(), stencil: None,
            units: r.units.clone(), mask: r.mask.clone(), view: r.view,
        }
    }
}
