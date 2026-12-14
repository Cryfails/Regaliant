//! Keep the sparse bind, guest map and writer proofs separate. A sparse mask
//! says whether ANY block is present. A packed copy needs EVERY block in the
//! selected mip and layer, including texels outside a scattered byte clip.
use super::*;
use sparse::{Part, Residency, SparseId, make::SparseRecord, units};

#[derive(Debug)]
pub(super) struct CellPin {
    pub(super) base: u64,
    image: vk::Image,
    owner: Option<SparseId>,
    level: u32,
    layer: u32,
    map: MapPin,
}

impl CellPin {
    pub(super) fn current(&self, arena: &dyn Arena, generation: u64) -> bool {
        self.map.current(arena, generation)
            && !arena.unordered_sparse_map(self.map.whole, false)
            && arena.save_hole(self.map.whole).is_none()
    }

    pub(super) fn held<D: ImageDiagnostics>(&self, images: &NativeImages<D>) -> bool {
        images.active.surfaces.get(&self.base).is_some_and(|e| {
            e.image == self.image && e.sparse == self.owner
                && images.ordered_bound_cell(e, self.base, self.level, self.layer, self.map.whole)
        })
    }
}

// The store builds primary units in layer/level order with blocks in raster
// order. A remap replaces residency in place. Require an exact contiguous
// cover rather than trusting the number of entries or the level mask.
fn resident(rec: &SparseRecord, layout: &NativeLayout, base: u64, level: u32, layer: u32, range: GuestRange) -> bool {
    let Some(end) = range.base.checked_add(range.len) else { return false };
    if range.len == 0 || range.base < base || level >= rec.levels || layer >= rec.layers
        || !rec.mask.resident(layer, level) || rec.compressed || rec.extra.stencil.is_some() || rec.stencil.is_some()
        || rec.geom.len() != layout.mips.len() || rec.levels as usize != layout.mips.len()
        || rec.block_mode != units::block_mode(layout, &rec.fs)
    {
        return false;
    }
    let mip = &layout.mips[level as usize];
    let geom = &rec.geom[level as usize];
    if geom.depth != layout.thick.as_ref().map_or(1, |t| t.depth) || (geom.texel_w, geom.texel_h, geom.width, geom.height)
        != (mip.texel_w, mip.texel_h, mip.width, mip.height)
    {
        return false;
    }
    let Some(layer_base) = u64::from(layer).checked_mul(layout.slice_size).and_then(|v| base.checked_add(v)) else { return false };
    if range.base < layer_base || end - layer_base > layout.slice_size
        || rec.view.is_some_and(|v| level < v.base_level || level > v.last_level
            || range.base - layer_base < v.lo || end - layer_base > v.hi)
    {
        return false;
    }
    let tail = level >= units::tail_first(&rec.fs, rec.levels);
    let mut cursor = range.base;
    let mut metadata = 0;
    for &(part, state) in &rec.units {
        match part {
            Part::Meta(t) => {
                if t.layer != metadata { return false; }
                metadata += 1;
            }
            Part::Unit(u) if u.level == level && u.layer == layer => {
                if tail || (u.slab != 0 && layout.thick.is_none()) { return false; }
                let Some((lo, hi)) = units::guest_extent(layout, base, rec.levels, &rec.fs, rec.block_mode, part) else { return false };
                if lo != cursor || hi <= lo || hi > end { return false; }
                cursor = hi;
            }
            Part::Tail(t) if tail && t.layer == (if rec.fs.single_miptail() { 0 } else { layer }) => {
                if cursor != range.base { return false; }
                cursor = end;
            }
            Part::Stencil(_) | Part::StencilTail(_) => return false,
            _ => continue,
        }
        if state != Residency::Resident || rec.place(part).is_none_or(|p| p.bytes() == 0) {
            return false;
        }
    }
    let count = rec.extra.meta.as_ref().map_or(0, |m| {
        if m.tail_size == 0 { 0 } else if m.single_miptail() { 1 } else { rec.layers }
    });
    cursor == end && metadata == count
}

impl<D: ImageDiagnostics> NativeImages<D> {
    // Checked at reservation and publication, and again at planning and
    // record time. No map lookup is needed here for ordinary images.
    pub(in crate::gpu::native_frame::images) fn ordered_bound_cell(
        &self, e: &Entry, base: u64, level: u32, layer: u32, range: GuestRange,
    ) -> bool {
        if e.sparse.is_none() && e.dense.is_none() { return true; }
        let Ok(layout) = plain_layout(e) else { return false };
        let Some(end) = range.base.checked_add(range.len) else { return false };
        let Some(total) = layout.slice_size.checked_mul(u64::from(e.layers)) else { return false };
        if range.len == 0 || layer >= e.layers || level >= e.levels || in_device_runs(&e.device_value, layer)
            || e.range != Some((base, total)) || base.checked_add(total).is_none_or(|hi| end > hi)
            || e.cell_span(level, layer) != Some((range.base, end)) || e.depth_layout.is_some()
            || self.sparse.pending.as_ref().is_none_or(|p| p.waiting())
        {
            return false;
        }
        match (e.sparse, &e.dense) {
            (Some(id), None) => self.sparse.host.is_some() && self.sparse.record(id).is_some_and(|rec| {
                rec.image == e.image && (rec.layers, rec.levels) == (e.layers, e.levels)
                    && resident(rec, layout, base, level, layer, range)
            }),
            (None, Some(d)) => d.base == base && d.layers == e.layers && d.slice == layout.slice_size
                && d.depth_runs.is_none() && d.mips.contains(&(level as usize))
                && { let (lo, hi) = d.interval(layer); lo <= range.base && end <= hi }
                && !d.spans.iter().any(|&(lo, hi)| lo < end && range.base < hi),
            _ => false,
        }
    }

    /// Whether one whole one-layer cell (`range`, the cell's exact span) of a sparse or dense owner is bound and mapped now, for a proof that
    /// the arena's bytes stand for the cell (`guestsync` mirrors). Ok(None): the owner is neither, so there is no mapping to prove (and none
    /// may be claimed: `held` Some is then refused). Ok(Some(generation)): the cell is bound by `ordered_bound_cell` (a sparse cell resident
    /// in every block and its metadata, a dense cell with no missing byte; no device-valued layer), the arena maps all of it, nothing is
    /// waiting in the pending map feed, and the map generation (`Arena::clip_epoch`) is `held` when a proof made earlier is being accepted.
    /// A new generation, a pending map or a changed bind needs a new proof, so call it again at acceptance. No residency alone admits
    /// anything: the writer, order and metadata proofs stay with the caller. Cost: one cell's lookups; no GPU work.
    pub(in crate::gpu::native_frame::images) fn mapped_cell_epoch(
        &self, arena: &dyn Arena, e: &Entry, base: u64, layer: u32, range: GuestRange, held: Option<u64>,
    ) -> Result<Option<u64>, &'static str> {
        if e.sparse.is_none() && e.dense.is_none() {
            return if held.is_some() { Err("cell_unbound") } else { Ok(None) };
        }
        let epoch = arena.clip_epoch().ok_or("cell_epoch")?;
        if held.is_some_and(|g| g != epoch.1) { return Err("cell_epoch"); }
        if e.sparse.is_some() {
            self.pin_ordered_cell(arena, e, base, (0, layer), range, epoch.1).map(drop)?;
        } else {
            if !self.ordered_bound_cell(e, base, 0, layer, range) { return Err("cell_unbound"); }
            let map = MapPin { whole: range, generation: epoch.1, pending: self.sparse.pending.clone().ok_or("cell_feed_missing")? };
            if !map.current(arena, epoch.1) || arena.unordered_sparse_map(range, false) || arena.save_hole(range).is_some() {
                return Err("cell_mapping");
            }
        }
        if arena.clip_epoch() != Some(epoch) { return Err("cell_epoch"); }
        Ok(Some(epoch.1))
    }

    pub(super) fn pin_ordered_cell(
        &self, arena: &dyn Arena, e: &Entry, base: u64, key: (u32, u32), range: GuestRange, generation: u64,
    ) -> Result<CellPin, &'static str> {
        let (level, layer) = key;
        if !self.ordered_bound_cell(e, base, level, layer, range) { return Err("cell_unbound"); }
        let pin = CellPin {
            base, image: e.image, owner: e.sparse, level, layer,
            map: MapPin { whole: range, generation, pending: self.sparse.pending.clone().ok_or("cell_feed_missing")? },
        };
        if !pin.current(arena, generation) { return Err("cell_mapping"); }
        let (_, len) = e.range.ok_or("cell_owner")?;
        let end = base.checked_add(len).ok_or("cell_owner")?;
        let lane = self.sparse.lane.as_ref().ok_or("cell_feed_missing")?;
        let log = arena.saved_sparse_log().unwrap_or(&sparse::feed::KernelLog);
        if log.generation() != generation { return Err("cell_epoch"); }
        lane.with(|feed, binder| {
            if e.sparse.is_some() && binder.is_none() { return Err("cell_binder"); }
            // No old bytes are inherited here. A source's own write
            // generation is checked separately by ordered_cell_clip.
            feed.snapshot_map_ready(log, (base, end), e.sparse.map(|id| (id, e.image)), Some(generation))
        })?;
        Ok(pin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn ordered_sparse_array_requires_all_selected_blocks_and_metadata() {
        let layout = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 64, width: 256, height: 128, levels: 1, slices: 2, linear_pitch: None,
        }).unwrap();
        let base = 0x1000_0000;
        let size = layout.slice_size;
        let fs = sparse::FormatSparse {
            granularity: [layout.block_w, layout.block_h, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0,
        };
        let meta = sparse::FormatSparse { tail_size: 65536, tail_stride: 65536, ..fs };
        let extra = units::Aspects { stencil: None, meta: Some(meta) };
        let image = vk::Image::from_raw(33);
        let range = GuestRange { base: base + size, len: size };
        let parts = units::units_of_planes(&layout, base, 2, 1, &[(base, base+size)], &fs, None, Some(&meta)).unwrap();
        let mut rec = SparseRecord {
            image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 2,
            compressed: false, block_mode: units::block_mode(&layout, &fs),
            geom: units::LevelGeom::of(&layout), extra, stencil: None,
            mask: units::LevelMask::of(&parts, 2, 1, &fs), units: parts, view: None,
        };
        assert!(rec.block_mode && !rec.mask.resident(0, 0));
        let ok = |r: &SparseRecord| resident(r, &layout, base, 0, 1, range);
        assert!(ok(&rec), "unselected layer may be unbound");
        let at = rec.units.iter().position(|(p,_)| matches!(p, Part::Unit(u) if u.layer == 1)).unwrap();
        rec.units[at].1 = Residency::NonResident;
        rec.mask = units::LevelMask::of(&rec.units, 2, 1, &fs);
        assert!(rec.mask.resident(1, 0) && !ok(&rec), "one resident block cannot prove a whole layer");
        rec.units[at].1 = Residency::Resident;
        let missing = rec.units.remove(at);
        assert!(!ok(&rec), "a missing resident block is a hole");
        rec.units.insert(at, missing);
        assert!(ok(&rec));
        let last = rec.units.last_mut().unwrap();
        assert!(matches!(last.0, Part::Meta(_)));
        last.1 = Residency::NonResident;
        assert!(!ok(&rec), "metadata must be bound");
        rec.units.pop();
        assert!(!ok(&rec), "missing metadata");
    }

    #[test]
    fn ordered_sparse_single_tail_requires_the_actual_bind() {
        let layout = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 9, format: 64, width: 128, height: 64, levels: 1, slices: 1, linear_pitch: None,
        }).unwrap();
        let base = 0x1000_0000;
        let range = GuestRange { base, len: layout.slice_size };
        let fs = sparse::FormatSparse {
            granularity: [128,64,1], flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL,
            first_tail_lod: 0, tail_size: 65536, tail_offset: 0, tail_stride: u64::MAX,
        };
        let parts = units::units_of(&layout, base, 1, 1, &[], &fs).unwrap();
        let mut rec = SparseRecord {
            image: vk::Image::from_raw(34), fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1,
            compressed: false, block_mode: units::block_mode(&layout, &fs),
            geom: units::LevelGeom::of(&layout), extra: units::Aspects::default(), stencil: None,
            mask: units::LevelMask::of(&parts, 1, 1, &fs), units: parts, view: None,
        };
        assert!(resident(&rec, &layout, base, 0, 0, range));
        rec.units[0].1 = Residency::NonResident;
        assert!(!resident(&rec, &layout, base, 0, 0, range));
    }
}
