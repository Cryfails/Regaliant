//! ALIAS-09-tiled: what the PS5's DB reads of a stencil plane that has HTILE (DB_STENCIL_INFO.TILE_STENCIL_DISABLE 0), kept per depth image and layer.
//!
//! A stencil plane with HTILE keeps its stencil in the plane's bytes only where the tile's `smem` field says "uncompressed" (Mesa `ac_descriptors.h`:
//! "zmask (for Z) and smem (for stencil) are cleared to ~0 in HTILE, meaning uncompressed"; PAL `Gfx9Htile::GetInitialValue`: smem 3 "no stencil
//! compression"); with smem 0 the DB reads `DB_STENCIL_CLEAR` and the plane's bytes are stale, with smem 1 or 2 they are an AMD compression no held source
//! defines (decoding it would imitate the card: not native). So a plane takes part in the stencil aspect handoff (`stencil.rs`) only for the layers this store
//! knows are EXPANDED: the tile words said smem 3 at a bind (`htile_by_parts`: a pending fill the depth's bind read), and no write since changed them:
//! - a DB stencil write or clear leaves the layers unknown (`stencil_meta_db_write`): the DB may write the tile compressed, and no held source defines when
//!   it does not (DB_RENDER_CONTROL.STENCIL_COMPRESS_DISABLE is a name only in the held register tables, so it is not relied on);
//! - a write of another surface that marks the depth partner (`apply_marks`), a write of memory over the HTILE words of the layers (`memory_written`) and a
//!   write of unknown extent forget them.
//! A layer not known expanded is "unknown" (absent here): a stencil write or colour write meeting its plane keeps today's mark, counted
//! `alias_stencil_htile_state`. An image with no tiled stencil plane has no entry, and a bind that read no word of one changes nothing.
//!
//! Cost. One set insert per layer of a bind that read a stencil word; per DB stencil write one map lookup (nothing while the map is empty).

use crate::gpu::native_frame::images::*;

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The layers of the depth image at `base` known expanded (`BTreeSet` of layers).
    pub(in crate::gpu::native_frame::images) fn stencil_expanded(&self, base: u64, layers: std::ops::Range<u32>) -> bool {
        !layers.is_empty() && self.aliases.stencil_expanded.get(&base).is_some_and(|set| layers.into_iter().all(|y| set.contains(&y)))
    }

    /// The bind of the depth image at `base` read a stencil word for `layers`: `expanded` (smem 3) or not (a clear word: the DB reads
    /// DB_STENCIL_CLEAR; the layers are no longer expanded). Only an image whose stencil plane has HTILE is tracked.
    pub(in crate::gpu::native_frame::images) fn stencil_meta_read(&mut self, base: u64, layers: (u32, u32), expanded: bool) {
        let tiled = self.active.surfaces.get(&base).and_then(|e| e.depth_layout).and_then(|d| d.stencil).is_some_and(|s| !s.is_plain());
        if !tiled {
            return;
        }
        let run = layers.0..layers.0.saturating_add(layers.1);
        if expanded {
            self.aliases.stencil_expanded.entry(base).or_default().extend(run);
        } else {
            self.stencil_meta_unserve(base);
            if let Some(set) = self.aliases.stencil_expanded.get_mut(&base) {
                for y in run {
                    set.remove(&y);
                }
            }
        }
    }

    /// The copy that gave a tiled stencil plane's bytes to the image (`heldstencil.rs`, `Entry::stencil_served`) held them as the tile words said
    /// they were; once those words may have changed the copy no longer says what a read of the plane gives, so the stamp is voided. One lookup.
    fn stencil_meta_unserve(&mut self, base: u64) {
        // A different image can keep the expansion map nonempty during a plain plane's DB write.
        if let Some(e) = self.active.surfaces.get_mut(&base)
            && e.depth_layout.and_then(|d| d.stencil).is_some_and(|s| !s.is_plain())
        {
            e.forget_stencil_copy_proof();
        }
    }

    /// A DB stencil write (or clear) of `layers` of the depth image at `base` was reported: the layers are no longer known expanded (the DB may write the
    /// tile compressed, and no held source defines when it does not). Cost: one map lookup, nothing while no image is tracked.
    pub(in crate::gpu::native_frame::images) fn stencil_meta_db_write(&mut self, base: u64, layers: (u32, u32)) {
        if self.aliases.stencil_expanded.is_empty() {
            return;
        }
        self.stencil_meta_forget_layers(base, layers.0..layers.0.saturating_add(layers.1));
    }

    /// [`Self::stencil_meta_db_write`] for a write the DB made with DB_RENDER_CONTROL.STENCIL_COMPRESS_DISABLE `compress_disabled`: such a write puts the
    /// stencil tiles in uncompressed (Mesa `radv_cmd_buffer.c`: a layout that is not stencil-compressed sets `S_028000_STENCIL_COMPRESS_DISABLE(1)`;
    /// `gfx103.json` DB_RENDER_CONTROL bit 5), so the layers stay expanded and the plane's bytes are the stencil (best evidence, G391: no held text
    /// says more than the field's name and that use). Any other write leaves them unknown. Cost: one map lookup while a layer is tracked.
    pub(in crate::gpu::native_frame::images) fn stencil_meta_db_write_with(&mut self, base: u64, layers: (u32, u32), compress_disabled: bool) {
        if !compress_disabled {
            self.stencil_meta_db_write(base, layers);
        }
    }

    /// The depth target `regs` binds is an image with a stencil plane that has HTILE, while some surface overlaps another (ALIAS-09-tiled).
    pub(in crate::gpu::native_frame::images) fn stencil_meta_decompress_wanted(&self, regs: &Regs) -> bool {
        if self.aliases.overlap.is_empty() {
            return false;
        }
        let Ok(t) = depth_target_spec(regs) else { return false };
        self.active.surfaces.get(&self.canon(t.base)).and_then(|e| e.depth_layout).and_then(|d| d.stencil).is_some_and(|s| !s.is_plain())
    }

    /// An in-place decompress draw proved to cover the first layer of the depth target `regs` binds whole: that layer's stencil is uncompressed
    /// (Mesa `ac_descriptors.h`: "Z/S decompression: Read compressed tiles and write them uncompressed ... smem (for stencil) ... cleared to ~0").
    /// The plane then holds the logical stencil the engine's depth image holds. Only a one-level image is tracked (`stencil_meta_read`'s rule).
    pub(in crate::gpu::native_frame::images) fn stencil_meta_decompressed(&mut self, regs: &Regs) {
        let Ok(t) = depth_target_spec(regs) else { return };
        let base = self.canon(t.base);
        if t.mip == 0 && self.active.surfaces.get(&base).is_some_and(|e| e.levels == 1) {
            self.stencil_meta_read(base, (t.slice, 1), true);
        }
    }

    /// A write of memory `[lo, hi)` (a buffer, CP or DMA write) met the HTILE words of tracked depth images: those layers are no longer known expanded.
    pub(in crate::gpu::native_frame::images) fn stencil_meta_memory_written(&mut self, lo: u64, hi: u64) {
        if self.aliases.stencil_expanded.is_empty() {
            return;
        }
        let met: Vec<(u64, BTreeSet<u32>)> = self.aliases.stencil_expanded.keys().filter_map(|&b| {
            let proof = self.active.surfaces.get(&b)?.depth_layout?;
            let (first, end) = proof.metadata_layers_meeting(GuestRange { base: lo, len: hi.saturating_sub(lo) })?;
            Some((b, (first..end).collect()))
        }).collect();
        for (b, layers) in met {
            self.stencil_meta_unserve(b);
            if let Some(set) = self.aliases.stencil_expanded.get_mut(&b) {
                for y in layers {
                    set.remove(&y);
                }
            }
        }
    }

    /// The layers `layers` of the depth image at `base` are no longer known expanded (a mark of their cells).
    pub(in crate::gpu::native_frame::images) fn stencil_meta_forget_layers(&mut self, base: u64, layers: impl Iterator<Item = u32>) {
        self.stencil_meta_unserve(base);
        if let Some(set) = self.aliases.stencil_expanded.get_mut(&base) {
            for y in layers {
                set.remove(&y);
            }
        }
    }

    /// Forget everything known (a write of unknown extent, or a mark of the whole partner).
    pub(in crate::gpu::native_frame::images) fn stencil_meta_forget(&mut self, base: Option<u64>) {
        match base {
            Some(b) => {
                self.stencil_meta_unserve(b);
                self.aliases.stencil_expanded.remove(&b);
            }
            None => {
                let tracked: Vec<u64> = self.aliases.stencil_expanded.keys().copied().collect();
                for b in tracked {
                    self.stencil_meta_unserve(b);
                }
                self.aliases.stencil_expanded.clear();
            }
        }
    }
}
