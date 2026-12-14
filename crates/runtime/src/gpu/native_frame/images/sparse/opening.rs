//! Whether a recorded colour attachment write of a sparse image (`Entry::sparse`) reached memory, so the rectangle it overwrote may be kept as the
//! cell's cover (`NativeImages::record_color_stores`), and whether a kept cover is still the image's when a later load reads it.
//!
//! Vulkan, Sparse Resources: a write to a non-resident region is discarded and a read of one gives the device's value. So a written rectangle is
//! proven only where every sparse image block it touches is bound. `LevelMask::resident` says that ANY unit of a level is bound; this proof asks for
//! EVERY device block under the rectangle, in the record of the image's own incarnation and in the binder's own binds (the queued bind that later work
//! on the image waits). A partial rectangle stays a partial cover: a whole-level load over it is still refused by the ledger (`Cover::covers`). A map
//! change of the image revokes the cover (`sparse_remap`); one not yet applied by the store refuses both the proof and the load.
//!
//! Recording only: this proves the bind state the recorded write is ordered after, never that the GPU ran the write.
//!
//! Per-frame cost: per colour store of a sparse image, one scan of the image's units and one binder lock; per load of a sparse cell, one relaxed atomic
//! load (a lock only while map work waits). Nothing for any other image.

use super::make::SparseRecord;
use super::units::{self, Place};
use super::{Part, Residency, Tail};
use crate::gpu::native_frame::images::{CoverRect, Entry, ImageDiagnostics, NativeImages};

/// The rectangle is empty or leaves the level.
pub(in crate::gpu::native_frame::images) const RECT: &str = "sparse_opening_rect";
/// The record's level shape is not the attachment's, or a unit's bind region is not a 2D block of its level.
pub(in crate::gpu::native_frame::images) const GEOMETRY: &str = "sparse_opening_geometry";
/// A block-compressed or depth/stencil record: not a colour attachment's.
pub(in crate::gpu::native_frame::images) const ASPECT: &str = "sparse_opening_aspect";
/// A unit under the rectangle is not resident, or the binder holds no pages for it.
pub(in crate::gpu::native_frame::images) const UNBOUND: &str = "sparse_opening_unbound";
/// A device block under the rectangle is named by no unit.
pub(in crate::gpu::native_frame::images) const HOLE: &str = "sparse_opening_hole";
/// The metadata aspect's tail the image needs is not bound.
pub(in crate::gpu::native_frame::images) const METADATA: &str = "sparse_opening_metadata";
/// The record, the binder's registration or the entry name another image.
pub(in crate::gpu::native_frame::images) const INCARNATION: &str = "sparse_opening_incarnation";
/// No binder, or no map feed.
pub(in crate::gpu::native_frame::images) const BINDER: &str = "sparse_opening_binder";
/// A map change of the image waits for the store: the record may not be the binds.
pub(in crate::gpu::native_frame::images) const MAP_PENDING: &str = "sparse_map_change_pending";

/// Why the texels `rect` (left, top, right, bottom) of level `level` (of `extent`) of layer `layer` are not proven backed in `rec`; None when every
/// device block the rectangle touches is a resident unit with memory that `held` says the binder holds. Cost: one pass over the units.
pub(in crate::gpu::native_frame::images) fn rect_unbacked(
    rec: &SparseRecord, held: &dyn Fn(Part) -> bool, level: u32, layer: u32, rect: CoverRect, extent: (u32, u32),
) -> Option<&'static str> {
    if rect.0 >= rect.2 || rect.1 >= rect.3 || rect.2 > extent.0 || rect.3 > extent.1 {
        return Some(RECT);
    }
    if level >= rec.levels || layer >= rec.layers {
        return Some(GEOMETRY);
    }
    if rec.compressed || rec.extra.stencil.is_some() || rec.stencil.is_some() {
        return Some(ASPECT);
    }
    let bound = |part: Part, state: Residency| state == Residency::Resident && rec.place(part).is_some_and(|p| p.bytes() > 0) && held(part);
    if let Some(meta) = rec.extra.meta.as_ref().filter(|m| m.tail_size != 0) {
        let want = Part::Meta(Tail { layer: if meta.single_miptail() { 0 } else { layer } });
        if !rec.units.iter().any(|&(p, s)| p == want && bound(p, s)) {
            return Some(METADATA);
        }
    }
    let Some(g) = rec.geom.get(level as usize) else { return Some(GEOMETRY) };
    if (g.texel_w, g.texel_h) != extent || g.depth != 1 {
        return Some(GEOMETRY);
    }
    if level >= units::tail_first(&rec.fs, rec.levels) {
        let want = Part::Tail(Tail { layer: if rec.fs.single_miptail() { 0 } else { layer } });
        return match rec.units.iter().find(|u| u.0 == want) {
            Some(&(p, s)) if bound(p, s) => None,
            Some(_) => Some(UNBOUND),
            None => Some(HOLE),
        };
    }
    let [gx, gy, _] = rec.fs.granularity;
    if gx == 0 || gy == 0 {
        return Some(GEOMETRY);
    }
    // The device blocks the rectangle touches, row-major; each must be marked by a bound unit.
    let (x0, y0, x1, y1) = (rect.0 / gx, rect.1 / gy, (rect.2 - 1) / gx, (rect.3 - 1) / gy);
    let nx = (x1 - x0 + 1) as usize;
    let mut seen = vec![false; nx * (y1 - y0 + 1) as usize];
    for &(part, state) in &rec.units {
        let Part::Unit(u) = part else { continue };
        if u.layer != layer || u.level != level {
            continue;
        }
        // A unit with no place (a guest padding tile past the level) holds no texel of it and is never bound.
        let Some(place) = rec.place(part) else { continue };
        let Place::Blocks { mip_level, array_layer, offset, extent: size, .. } = place else { return Some(GEOMETRY) };
        if (mip_level, array_layer) != (level, layer) || offset[2] != 0 || size[2] != 1 || size[0] == 0 || size[1] == 0
            || offset[0] % gx != 0 || offset[1] % gy != 0
        {
            return Some(GEOMETRY);
        }
        let (ux1, uy1) = (offset[0].saturating_add(size[0]), offset[1].saturating_add(size[1]));
        if ux1 > g.texel_w || uy1 > g.texel_h {
            return Some(GEOMETRY);
        }
        // A unit outside the rectangle neither proves nor refuses it.
        if ux1 <= rect.0 || uy1 <= rect.1 || offset[0] >= rect.2 || offset[1] >= rect.3 {
            continue;
        }
        if !bound(part, state) {
            return Some(UNBOUND);
        }
        for by in (offset[1] / gy).max(y0)..=((uy1 - 1) / gy).min(y1) {
            for bx in (offset[0] / gx).max(x0)..=((ux1 - 1) / gx).min(x1) {
                seen[(by - y0) as usize * nx + (bx - x0) as usize] = true;
            }
        }
    }
    if seen.iter().all(|&s| s) { None } else { Some(HOLE) }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A map change of `e`'s own sparse record waits for the store (`PendingMaps`): its record and covers may be older than the binds. One relaxed
    /// atomic load; a lock only while work waits.
    pub(in crate::gpu::native_frame::images) fn sparse_map_pending(&self, e: &Entry) -> bool {
        let Some(id) = e.sparse else { return false };
        self.sparse.pending.as_ref().is_some_and(|p| p.waiting() && p.touches(id))
    }

    /// Why the rectangle `rect` of level `level` (of `extent`) of layer `layer` of the sparse entry `e` is not proven backed ([`rect_unbacked`]),
    /// against the record of `e`'s own incarnation and the binder's binds of that image. A dense or dense-fallback entry is not this proof's.
    pub(in crate::gpu::native_frame::images) fn sparse_opening_unbacked(
        &self, e: &Entry, level: u32, layer: u32, rect: CoverRect, extent: (u32, u32),
    ) -> Option<&'static str> {
        let Some(id) = e.sparse else { return Some(INCARNATION) };
        if e.dense.is_some() || e.volume || e.samples != 1 || layer >= e.layers || level >= e.levels {
            return Some(GEOMETRY);
        }
        let Some(pending) = self.sparse.pending.as_ref() else { return Some(BINDER) };
        if pending.waiting() && pending.touches(id) {
            return Some(MAP_PENDING);
        }
        let Some(rec) = self.sparse.record(id) else { return Some(INCARNATION) };
        if rec.image != e.image || (rec.layers, rec.levels) != (e.layers, e.levels) {
            return Some(INCARNATION);
        }
        let Some(host) = self.sparse.host.as_ref() else { return Some(BINDER) };
        let binder = host.lock();
        rect_unbacked(rec, &|part| binder.holds(id, rec.image, part), level, layer, rect, extent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{FormatSparse, Unit, units::{Aspects, LevelGeom, LevelMask}};
    use crate::gpu::native_frame::images::{Must, NoDiag, ledger::Ledger};
    use ash::vk::{self, Handle};

    const W: u32 = 1920;
    const H: u32 = 540;

    fn fs() -> FormatSparse {
        // RGBA16F: 8 bytes a texel, a 64 KiB block of 128 x 64 texels; no tail in a one-level image.
        FormatSparse { granularity: [128, 64, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 }
    }

    fn block(bx: u32, by: u32) -> Part {
        Part::Unit(Unit { layer: 0, level: 0, block: Some((bx, by)), slab: 0 })
    }

    /// The 1920x540 image of the live L4338 chain: 15 x 9 blocks, those `resident` says resident.
    fn record(resident: &dyn Fn(u32, u32) -> bool) -> SparseRecord {
        let fs = fs();
        let mut parts = Vec::new();
        for by in 0..H.div_ceil(64) {
            for bx in 0..W.div_ceil(128) {
                parts.push((block(bx, by), if resident(bx, by) { Residency::Resident } else { Residency::NonResident }));
            }
        }
        SparseRecord {
            image: vk::Image::from_raw(0x51), fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1, compressed: false, block_mode: true,
            geom: vec![LevelGeom { texel_w: W, texel_h: H, width: W, height: H, depth: 1 }], extra: Aspects::default(), stencil: None,
            mask: LevelMask::of(&parts, 1, 1, &fs), units: parts, view: None,
        }
    }

    fn all(_: Part) -> bool { true }

    #[test]
    fn every_block_bound_proves_the_whole_level_and_any_part_of_it() {
        let rec = record(&|_, _| true);
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, W, H), (W, H)), None);
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), None);
        // The edge blocks end at the level's edge (540 is not a multiple of 64).
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (1900, 530, W, H), (W, H)), None);
    }

    #[test]
    fn a_partial_rectangle_needs_exactly_its_blocks_and_any_resident_level_is_not_enough() {
        // (0,0,515,73) touches blocks x 0..=4, y 0..=1. Only those are bound.
        let rec = record(&|bx, by| bx <= 4 && by <= 1);
        assert!(rec.mask.resident(0, 0), "the level mask says ANY unit is bound");
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), None);
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, W, H), (W, H)), Some(UNBOUND), "the whole level is not backed");
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 641, 73), (W, H)), Some(UNBOUND), "one texel into an unbound block");
        // One block under the rectangle unbound.
        let rec = record(&|bx, by| !(bx == 2 && by == 1));
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), Some(UNBOUND));
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 64), (W, H)), None, "the unbound block is outside");
    }

    #[test]
    fn a_block_no_unit_names_is_a_hole_and_the_binder_must_hold_every_part() {
        let mut rec = record(&|_, _| true);
        let at = rec.units.iter().position(|u| u.0 == block(3, 0)).unwrap();
        let missing = rec.units.remove(at);
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), Some(HOLE));
        rec.units.insert(at, missing);
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), None);
        // The record says resident; the binder holds no pages for one part (a refused or not yet queued bind).
        let held = |p: Part| p != block(1, 1);
        assert_eq!(rect_unbacked(&rec, &held, 0, 0, (0, 0, 515, 73), (W, H)), Some(UNBOUND));
        assert_eq!(rect_unbacked(&rec, &|_| false, 0, 0, (0, 0, 515, 73), (W, H)), Some(UNBOUND));
    }

    #[test]
    fn the_attachment_geometry_and_metadata_must_be_the_records() {
        let mut rec = record(&|_, _| true);
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, H + 1), (W, H)), Some(RECT), "rectangle leaves the level");
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W / 2, H)), Some(GEOMETRY), "another level shape");
        assert_eq!(rect_unbacked(&rec, &all, 0, 1, (0, 0, 515, 73), (W, H)), Some(GEOMETRY), "a layer past the record");
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (5, 5, 5, 9), (W, H)), Some(RECT), "empty");
        let meta = FormatSparse { tail_size: 65536, tail_stride: 65536, ..fs() };
        rec.extra.meta = Some(meta);
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), Some(METADATA));
        rec.units.push((Part::Meta(Tail { layer: 0 }), Residency::NonResident));
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), Some(METADATA));
        rec.units.last_mut().unwrap().1 = Residency::Resident;
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), None);
    }

    #[test]
    fn a_whole_level_unit_proves_only_when_bound() {
        let fs = FormatSparse { flags: vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE, ..fs() };
        let part = Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 });
        let mut rec = record(&|_, _| true);
        rec.fs = fs;
        rec.block_mode = false;
        rec.units = vec![(part, Residency::Resident)];
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, W, H), (W, H)), None);
        rec.units[0].1 = Residency::NonResident;
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), Some(UNBOUND));
    }

    #[test]
    fn only_the_images_own_waiting_map_change_holds_back_its_proof() {
        use super::super::{SparseId, feed::ImageChange, host::PendingMaps};
        let pending = PendingMaps::default();
        let change = |id| ImageChange {
            id: SparseId(id), image: vk::Image::from_raw(0x51), mapped: vec![], unmapped: vec![block(1, 0)], tails: vec![], bind_value: 7,
            depth: vec![], generation: 1, depth_tracked: false, refusal: None,
        };
        assert!(!pending.waiting());
        pending.push(vec![], vec![change(4)]);
        assert!(pending.waiting() && pending.touches(SparseId(4)));
        assert!(!pending.touches(SparseId(5)), "another image's change");
        pending.take();
        assert!(!pending.waiting() && !pending.touches(SparseId(4)));
    }

    #[test]
    fn a_kept_partial_opening_still_refuses_a_whole_level_load() {
        // What record_color_stores keeps for the backed 515x73 opening: the exact rectangle, never the level.
        let rec = record(&|bx, by| bx <= 4 && by <= 1);
        assert_eq!(rect_unbacked(&rec, &all, 0, 0, (0, 0, 515, 73), (W, H)), None);
        let mut ledger = Ledger::<NoDiag>::default();
        let cell = (0x10c0_9e0000u64, 0, 0);
        ledger.record_command_write(cell.0, 0, 0, (0, 1), Must::Rect { rect: (0, 0, 515, 73), extent: (W, H) });
        assert_eq!(ledger.unproven_attachment(cell, (0, 0, 515, 73), (W, H), false, false), None);
        assert!(ledger.unproven_attachment(cell, (0, 0, W, H), (W, H), false, false).is_some(), "full load over a partial cover");
        // A map change of the image takes the cover before the next read (sparse_remap).
        ledger.unprove_cell(&cell);
        assert!(ledger.unproven_attachment(cell, (0, 0, 515, 73), (W, H), false, false).is_some());
    }
}
