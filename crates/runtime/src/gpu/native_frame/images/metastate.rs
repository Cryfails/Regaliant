//! ALIAS-12: what the engine itself knows of a compressed surface's metadata, and what that says of the data bytes a buffer, CP, DMA or fill
//! write left in guest memory.
//!
//! A surface with DCC (colour) or HTILE (depth) keeps its data bytes in the console's compressed form unless its metadata says otherwise, and
//! a refill of a cell from the arena (`refill.rs`) reads those bytes as texels, so it was refused by name (`image_guest_bytes_compressed`) for
//! every cell a buffer, CP, DMA or fill write also owed. What the PS5 shows of such a cell is decided by its metadata (the cells the engine
//! never saw the metadata of stay refused):
//!
//! * Uncompressed metadata ([`MetaState::Plain`]): every metadata block says "uncompressed", so the data bytes are plain texels and the refill
//!   is exact. Sources: Mesa `ac_descriptors.h` (r6c/mesa-htile-words.txt): "Z/S decompression ... zmask (for Z) and smem (for stencil) are
//!   cleared to ~0 in HTILE, meaning "uncompressed"" and `HTILE_Z_UNCOMPRESSED` (zmask 0xF), `HTILE_ZS_UNCOMPRESSED` (zmask 0xF and smem 0x3);
//!   Mesa `si_pipe.h` `DCC_UNCOMPRESSED` 0xFF in every byte (`metaclear.rs`, PAL `Gfx9DccClearColor` 0xFF "invalid", the value of a DCC that is
//!   not compressed). The word must meet the surface's own layout: with stencil in the HTILE (`TILE_STENCIL_DISABLE` clear) the smem bits must
//!   say uncompressed too, so a zmask 0xF word with smem 0 is still compressed stencil and stays refused.
//! * Cleared metadata ([`MetaState::Cleared`]): a fast clear the engine applied to its own image (`metaclear.rs`, `after_meta_clear`). A
//!   reader of the PS5 sees the clear value of a cleared block whatever its data bytes hold (Mesa `si_clear.c`, PAL `gfx9MaskRam.cpp`: the
//!   clear code or word is the contents; the data is not read), so the engine's image, which holds the clear, is already the answer: a later
//!   buffer write over the data is not owed to the image (`refill_mark`), and the debts that existed when the clear was applied are paid by it.
//!
//! The state is the engine's own bookkeeping of its own proven fills and clears (nothing reads GPU memory): [`NativeImages::meta_fill_state`]
//! (a dispatch the dataflow proved fills the metadata with one word: `meta_filled`), the target bind that consumes such a fill
//! (`planes.rs::meta_clear`) and the clear it applies (`after_meta_clear`). It ends at the first write of the image itself (a recorded or refused
//! draw, dispatch, copy or clear: the console may compress again, `alias_write`), at any buffer write or fill over the metadata bytes
//! (`void_memory`), at a write of unknown extent (`memory_write_unknown`) and with the image (the entry holds the image's handle). A word the
//! rules above do not classify, a fill that covers only part of the metadata and a metadata nobody filled leave no state: the cell stays
//! refused as before.
//!
//! Cost: one hash lookup per compressed refill decision and per image write; per proven fill one pass over the surfaces' compression flags
//! (a fill dispatch is a few a frame); per buffer write one pass over the (few) states held. Nothing per draw, nothing on the GPU.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::resource::{
    Invalidation, RecordedWrite, Resource, ResourceHistory, VerifiedWrites, VersionId,
};
use ash::vk::Handle;

/// What the engine knows of a compressed surface's metadata (module text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum MetaState {
    /// Every metadata block says uncompressed: the data bytes are plain texels.
    Plain,
    /// The engine applied the fast clear the metadata asked for: the image holds what a reader of the PS5 sees.
    Cleared,
}

/// The states held, and the DCC spans of the colour targets that were bound (the surface does not keep its DCC's place).
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct MetaStates {
    /// The parent refill state has no diagnostics parameter. T# binding owns
    /// the paired typed install and access to this provider.
    pub(in crate::gpu::native_frame::images) lifetime: Option<Box<dyn std::any::Any + Send + Sync>>,
    /// Colour surfaces: base to the DCC bytes `[lo, hi)` of its last target bind.
    colour_meta: HashMap<u64, (u64, u64)>,
    /// Surface base to (image handle, metadata bytes `[lo, hi)`, state).
    state: HashMap<u64, (u64, u64, u64, MetaState)>,
}

impl MetaStates {
    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.colour_meta.is_empty() && self.state.is_empty()
    }

    fn end_over(&mut self, lo: u64, hi: u64) {
        if lo < hi {
            self.state.retain(|_, v| !(v.1 < hi && lo < v.2));
        }
    }
}

/// Whether a DCC fill word is "uncompressed": Mesa `DCC_UNCOMPRESSED`, 0xFF in all four bytes (`metaclear::dcc_code` names it
/// `DCC_UNCOMPRESSED`).
pub(in crate::gpu::native_frame::images) fn dcc_uncompressed(word: u32) -> bool {
    word == u32::MAX
}

/// Whether an HTILE fill word is "uncompressed" for a surface whose HTILE holds stencil (`stencil_in_htile`: `TILE_STENCIL_DISABLE` clear) or not
/// (module text): zmask (bits 3:0) is 0xF, and with stencil in the HTILE smem (bits 9:8 of the ZS layout) is 0x3 as well.
pub(in crate::gpu::native_frame::images) fn htile_uncompressed(word: u32, stencil_in_htile: bool) -> bool {
    word & 0xF == 0xF && (!stencil_in_htile || (word >> 8) & 3 == 3)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame::images) fn install_cleared_lifetime(&mut self, entry: Entry, request: metaclear::TextureClearRequest) {
        let base = request.plane.base;
        let last = entry.levels - 1;
        let layers = (0, entry.layers);
        self.note_initialized_color(entry, base);
        self.mark_written_cover_with(base, 0, last, layers, Must::Whole, true);
        let meta = request.metadata_bytes;
        self.meta_note_dcc(base, meta.base, meta.len);
        self.refills.meta.take(meta.base, meta.base + meta.len);
        self.note_compression(base, true);
        self.meta_set_cleared(base);
    }

    pub(in crate::gpu::native_frame::images) fn note_initialized_color(&mut self, mut entry: Entry, base: u64) {
        self.retire(base);
        self.refill_dropped(base);
        entry.created_holes = false;
        entry.deferred.clear();
        entry.filled = (0, entry.levels - 1);
        entry.native_made = true;
        self.surf_insert(base, entry);
    }

    /// Validate the metadata subset of a mixed transaction before B publishes
    /// all outputs together. A texture bind or a clear of a VkImage does not
    /// create readable metadata bytes.
    pub(crate) fn check_recorded_metadata(write: &RecordedWrite) -> Result<(), &'static str> {
        let store = write.store();
        if !matches!(store.region.resource, Resource::Metadata(_)) {
            return Err("resource_metadata_producer_missing");
        }
        metaclear::ByteResult::store_binding(*write.declaration(), store, store.region.bytes)?;
        write.backing().clip(store.region.bytes)?;
        Ok(())
    }

    /// Publish an independently issued metadata-only transaction into A.
    /// Callers supply H's cuts, including all aliases. Local summaries never
    /// supply receipts, and a failed check leaves the transaction intact.
    pub(crate) fn publish_recorded_metadata(
        history: &mut dyn ResourceHistory,
        writes: VerifiedWrites<'_>,
        cuts: &[Invalidation],
        ids: &mut Vec<VersionId>,
    ) -> Result<(), &'static str> {
        for write in writes.pieces() {
            Self::check_recorded_metadata(write)?;
        }
        history.publish(writes, cuts, ids)
    }

    /// A colour target bound with DCC at `[lo, lo + size)`: kept so a later fill, buffer write or clear knows whose metadata it meets.
    pub(in crate::gpu::native_frame::images) fn meta_note_dcc(&mut self, base: u64, lo: u64, size: u64) {
        let Ok(hi) = super::super::super::resource::checked_end(GuestRange { base: lo, len: size }) else { return };
        let states = &mut self.refills.meta_states;
        if states.colour_meta.insert(base, (lo, hi)) != Some((lo, hi))
            && states.state.get(&base).is_some_and(|v| {
                (v.1, v.2) != (lo, hi) && self.active.surfaces.get(&base).is_some_and(|e| e.image.as_raw() == v.0)
            })
        {
            states.state.remove(&base);
        }
    }

    /// The metadata bytes of the compressed surface `e` at `base`: its HTILE, or its DCC as the last bind of the target gave it.
    pub(in crate::gpu::native_frame::images) fn meta_span(&self, base: u64, e: &Entry) -> Option<(u64, u64)> {
        if e.aspect.contains(vk::ImageAspectFlags::COLOR) {
            self.refills.meta_states.colour_meta.get(&base).copied()
        } else {
            e.metadata_range().map(|(b, l)| (b, b.saturating_add(l)))
        }
    }

    /// Metadata in use by active or parked images, even after taking a fill.
    pub(in crate::gpu::native_frame::images) fn meta_held_ranges(&self) -> RangeSet {
        let mut ranges = RangeSet::default();
        let parked = self.contents.parked.iter().flat_map(|(&base, images)| images.iter().map(move |image| (base, &image.e)));
        for (base, image) in self.active.surfaces.iter().map(|(&base, image)| (base, image)).chain(parked) {
            if let Some((lo, hi)) = self.meta_span(base, image) {
                ranges.add(lo, hi);
            }
            if let Some(&(_, lo, hi, _)) = self.refills.meta_states.state.get(&base).filter(|v| v.0 == image.image.as_raw()) {
                ranges.add(lo, hi);
            }
        }
        ranges
    }

    pub(in crate::gpu::native_frame) fn registered_metadata_fill(&self, bytes: GuestRange) -> bool {
        let end = bytes.base.checked_add(bytes.len);
        end.is_some_and(|end| self.meta_held_ranges().covers(bytes.base, end))
    }

    #[track_caller]
    pub(in crate::gpu::native_frame::images) fn stale_held_meta(&self, base: u64) -> Result<(), &'static str> {
        let span = self.active.surfaces.get(&base).and_then(|e| self.meta_span(base, e));
        match span {
            Some((lo, hi)) => self.stale_carried_meta(lo, hi),
            None => Ok(()),
        }
    }

    /// The receipt of a raw read (texture compression off: `Entry::native_only_depth_read`, or a raw depth copy source) of the native
    /// depth cells `levels` (first, last) x `layers` (first, count) of the image at `base` when only its HTILE was written since the
    /// image wrote them (depth73, dsport L4184). Every byte of each cell's data span is homed to that cell (no recorded buffer, CP,
    /// DMA, fill, CPU-page or skipped writer met it since), the cell's write is recorded with no store pending, and no write of unknown
    /// extent, alias or stencil debt marks the image. A raw read does not consult HTILE, so a mark made through the metadata owes it
    /// no bytes. The mark stays for a DB load or a compression-on read, which do consult it. Cost: per cell one home walk and two set lookups.
    pub(in crate::gpu::native_frame::images) fn raw_depth_meta_only(&self, base: u64, levels: (u32, u32), layers: (u32, u32)) -> bool {
        use crate::gpu::native_frame::images::ledger::homes::Home;
        let Some(e) = self.active.surfaces.get(&base) else { return false };
        if !self.retirement.live_retire || D::SAVED_REPLAY || !self.contents.ledger.track
            || !e.aspect.contains(vk::ImageAspectFlags::DEPTH) || !e.compressed() || e.volume
            || e.touched != self.contents.frame_no || e.stale || e.incomplete || e.prior_shape_wrote
            || layers.1 == 0
            || !e.depth_layout.is_some_and(|d| d.depth.is_some_and(|p| !p.is_plain()))
        {
            return false;
        }
        let (Some((data, len)), Some((meta_lo, meta_hi))) = (e.range, self.meta_span(base, e)) else { return false };
        let Some(data_hi) = data.checked_add(len) else { return false };
        if meta_lo >= meta_hi || (meta_lo < data_hi && data < meta_hi)
            || self.refills.meta.find(meta_lo, meta_hi) != metaclear::Found::None {
            return false;
        }
        if let Some(rec) = self.refills.refill.stale.get(&base)
            && (rec.all || !rec.alias.is_empty() || !rec.alias_only.is_empty() || !rec.stencil.is_empty())
        {
            return false;
        }
        let (first, count) = (layers.0, layers.1.max(1));
        if levels.0 > levels.1 || levels.1 >= e.levels.max(1) || first.checked_add(count).is_none_or(|end| end > e.layers.max(1)) {
            return false;
        }
        let ledger = &self.contents.ledger;
        (first..first + count).all(|layer| (levels.0..=levels.1).all(|level| {
            let key = (base, level, layer);
            e.cell_span(level, layer).is_some_and(|(lo, hi)| data <= lo && hi <= data_hi && lo < hi
                && ledger.recorded.contains(&key) && ledger.cover_full(&key)
                && !ledger.refused.contains(&key) && !ledger.dropped.contains(&key)
                && !ledger.pending_color_store(key)
                && ledger.homes.all_of(lo, hi, |h| *h == (Home::Cell { base, level, layer })))
        }))
    }

    /// A proven fill of `r` with `word` (a dispatch the dataflow proved: `meta_filled`): a surface whose whole metadata it covers with an
    /// uncompressed word is [`MetaState::Plain`]; any other fill over a surface's metadata ends the state it had. Cost: module text.
    pub(in crate::gpu::native_frame::images) fn meta_fill_state(&mut self, r: GuestRange, word: u32) {
        let Ok(end) = super::super::super::resource::checked_end(r) else { return };
        // The whole-image summary can also belong to a parked image or a
        // texture no current target bind names. A does the regional cuts.
        self.refills.meta_states.end_over(r.base, end);
        let mut set: Vec<(u64, u64, u64, u64)> = Vec::new();
        for (&base, e) in &self.active.surfaces {
            if !e.compressed() {
                continue;
            }
            let Some((lo, hi)) = self.meta_span(base, e) else { continue };
            if lo >= hi || r.base > lo || hi > end {
                continue;
            }
            let color = e.aspect.contains(vk::ImageAspectFlags::COLOR);
            let uncompressed = if color { dcc_uncompressed(word) } else { htile_uncompressed(word, e.stencil_tiled) };
            if uncompressed {
                set.push((base, e.image.as_raw(), lo, hi));
            }
        }
        for (base, image, lo, hi) in set {
            self.refills.meta_states.state.insert(base, (image, lo, hi, MetaState::Plain));
        }
    }

    /// The target bind at `base` consumed a whole fill of its metadata `[lo, hi)` whose word is uncompressed (`planes.rs::meta_clear`): the image
    /// holds plain data bytes. Only for a surface the store holds that is compressed.
    pub(in crate::gpu::native_frame::images) fn meta_set_plain(&mut self, base: u64, lo: u64, hi: u64) {
        if let Some(e) = self.active.surfaces.get(&base).filter(|e| e.compressed()) {
            self.refills.meta_states.state.insert(base, (e.image.as_raw(), lo, hi, MetaState::Plain));
        }
    }

    /// The state of the compressed surface at `base` over the metadata `[lo, hi)`, from the keys its image was made from (`dcckeys.rs`). Only for a
    /// surface the store holds that is compressed.
    pub(in crate::gpu::native_frame::images) fn meta_set_state(&mut self, base: u64, lo: u64, hi: u64, state: MetaState) {
        if let Some(e) = self.active.surfaces.get(&base).filter(|e| e.compressed()) {
            self.refills.meta_states.state.insert(base, (e.image.as_raw(), lo, hi, state));
        }
    }

    /// The fast clear the metadata asked for was applied to the whole of the image at `base` (`after_meta_clear`). The span is the one the
    /// surface's metadata has; one nobody saw leaves no state.
    pub(in crate::gpu::native_frame::images) fn meta_set_cleared(&mut self, base: u64) {
        let Some(e) = self.active.surfaces.get(&base).filter(|e| e.compressed()) else { return };
        let Some((lo, hi)) = self.meta_span(base, e) else { return };
        let image = e.image.as_raw();
        self.refills.meta_states.state.insert(base, (image, lo, hi, MetaState::Cleared));
    }

    /// A buffer, CP, DMA or fill write reached `[lo, hi)`: the states of the metadata it meets end (`void_memory`).
    pub(in crate::gpu::native_frame::images) fn meta_reset_over(&mut self, lo: u64, hi: u64) {
        self.refills.meta_states.end_over(lo, hi);
    }

    /// The surface at `base` was written (or its write refused or skipped): the console may compress it again, the state ends.
    pub(in crate::gpu::native_frame::images) fn meta_reset_image(&mut self, base: u64) {
        if !self.refills.meta_states.state.is_empty() {
            self.refills.meta_states.state.remove(&base);
        }
    }

    /// A write of unknown extent: every state ends.
    pub(in crate::gpu::native_frame::images) fn meta_reset_all(&mut self) {
        self.refills.meta_states.state.clear();
    }

    /// The state of the image `e` at `base`, if the state is of this image.
    fn meta_state_of(&self, base: u64, e: &Entry) -> Option<MetaState> {
        self.refills.meta_states.state.get(&base).filter(|v| v.0 == e.image.as_raw()).map(|v| v.3)
    }

    /// Whether the compressed surface `e` at `base` has uncompressed metadata (its data bytes are plain texels).
    pub(in crate::gpu::native_frame::images) fn meta_plain_of(&self, base: u64, e: &Entry) -> bool {
        self.meta_state_of(base, e) == Some(MetaState::Plain)
    }

    /// Whether the compressed surface at `base` was fast-cleared and not written since (a buffer write over its data is not owed to it).
    pub(in crate::gpu::native_frame::images) fn meta_cleared(&self, base: u64) -> bool {
        self.active.surfaces.get(&base).is_some_and(|e| self.meta_state_of(base, e) == Some(MetaState::Cleared))
    }

    /// Whether the compressed surface at `base` has uncompressed metadata.
    pub(in crate::gpu::native_frame::images) fn meta_plain(&self, base: u64) -> bool {
        self.active.surfaces.get(&base).is_some_and(|e| self.meta_plain_of(base, e))
    }
}

#[cfg(test)]
mod package_e_tests {
    use super::*;

    #[test]
    fn fill_invalidates_only_overlapping_orphaned_summaries() {
        let mut store = NativeImages::<NoDiag>::new();
        for (base, lo, hi, state) in [(1, 64, 80, MetaState::Cleared), (2, 80, 96, MetaState::Plain)] {
            store.refills.meta_states.state.insert(base, (base, lo, hi, state));
        }
        store.meta_fill_state(GuestRange { base: 72, len: 8 }, 0x1010_1010);
        assert!(!store.refills.meta_states.state.contains_key(&1));
        assert_eq!(store.refills.meta_states.state.get(&2).map(|v| v.3), Some(MetaState::Plain));
        store.meta_note_dcc(2, 96, 8);
        store.meta_reset_over(86, 86);
        assert!(store.refills.meta_states.state.contains_key(&2));
    }
}
