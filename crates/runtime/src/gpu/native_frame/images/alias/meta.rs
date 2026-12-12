//! ALIAS-08: the compression words a colour target's recorded draws write, over the bytes of other surfaces.
//!
//! A colour target with DCC on (CB_COLORn_INFO bit 28, AMD's gfx10.3 register database `CB_COLOR0_INFO`; the range is `dcc_bind`'s, from
//! addrlib `Gfx10Lib::HwlComputeDccInfo`) has its compression words written by the console's colour block as it draws, over the range its
//! registers name. Vulkan, "Memory Aliasing": a write through one alias leaves the contents of another undefined where they share bytes. So a
//! surface whose bytes lie under those words is no longer what its writers left (the bytes are the colour compressor's words, which no image
//! holds as texels), and the bytes are `Home::Unknown("image_guest_dcc_unserved")` for an image made over them. A native engine never makes
//! those words (the Vulkan driver compresses the image its own way), so there is nothing to give a partner: the cells they reach are
//! unproven by them, by a name.
//!
//! The DCC range is not a backing range of the target's `Entry` (`Entry::backing_ranges` feeds the ledger's stale test and the overlap links: a
//! target's DCC changes every frame, so that would remake colour targets each frame). `Overlaps::color_meta` keeps it beside, by target base.
//!
//! - `target_meta_written` (the `ImageStore` hook; draw.rs, one call per colour slot a recorded draw wrote) puts the range;
//! - an image write of another surface over a target's DCC words takes that target whole (its next read decodes the new words:
//!   `dcc_overwritten`, `alias_metadata_written`);
//! - a buffer, CP, DMA or fill write over them takes that target whole and is counted (`alias_dcc_buffer_write`; a skipped writer
//!   `alias_dcc_skipped_write`, a write of unknown extent `alias_dcc_unknown_write`): a compute DCC fast clear is one, and `metaclear` clears the
//!   target to the value its code names at the next bind, which lifts the mark;
//! - an unproven extent (the spec the registers name is refused) has no range to put: counted `alias_dcc_extent_unproven`, no mark;
//! - CMASK and FMASK: a multisampled target with them is refused at its bind (`target_msaa_metadata`), so its draws never run and write nothing.
//!
//! Cost. Per recorded draw, per colour slot written: the four register reads of `color_meta_write_void` (none while the slot has no DCC),
//! and a comparison with the slot's last write. Only when the write changed (or another write was put over the bytes since): one map cut and
//! insert, one binary search of the registry's index (`refill_over`) and the marks of the surfaces met. Per distinct image write: one pass over
//! `color_meta` (one entry per DCC target, a few). Nothing on the GPU.

use crate::gpu::native_frame::images::*;
use super::Marks;

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A recorded draw wrote colour slot `slot` (the `ImageStore::target_meta_written` hook). Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn color_meta_written(&mut self, regs: &Regs, slot: u32) {
        if slot >= 8 {
            return;
        }
        let base = color_image_base(regs, slot);
        // A recorded draw's target is a held surface; a base the store does not hold has no contents to protect.
        if !self.active.surfaces.contains_key(&base) {
            return;
        }
        match color_meta_write_void(regs, slot) {
            Some((lo, hi)) => {
                if hi == u64::MAX && let Some(field) = dcc_unproven_field(regs, slot) {
                    self.refills.refill.alias3.dcc_extent_by_field[field as usize] += 1;
                }
                self.alias_color_meta_written(slot, base, (lo, hi))
            }
            None => {
                self.aliases.color_meta.remove(&base);
                self.aliases.color_meta_last[slot as usize] = None;
            }
        }
    }

    /// The colour target at `base` writes its DCC words over `[lo, hi)` (`hi == u64::MAX`: the registers' spec is not proven, so the
    /// range has no end). Partners met are unproven by them. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn alias_color_meta_written(&mut self, slot: u32, base: u64, (lo, hi): (u64, u64)) {
        if hi == u64::MAX || hi <= lo {
            self.refills.refill.alias3.dcc_extent_unproven += 1;
            return;
        }
        let key = (base, lo, hi, self.guest_reads.surf_epoch.wrapping_add(self.contents.grown.wrapping_mul(1 << 32)));
        // A repeat: the same target, range and surfaces, and nothing wrote over the bytes since (the homes still hold them as the
        // compression words): the surfaces met were taken then and nothing has proven them since.
        if self.aliases.color_meta_last[slot as usize] == Some(key)
            && self.contents.ledger.homes.all_of(lo, hi, |h| *h == Home::Unknown(name::IMAGE_GUEST_DCC_UNSERVED))
        {
            return;
        }
        self.aliases.color_meta_last[slot as usize] = Some(key);
        self.aliases.color_meta.insert(base, (lo, hi));
        self.contents.ledger.homes.put(lo, hi, Home::Unknown(name::IMAGE_GUEST_DCC_UNSERVED), crate::gpu::native_frame::images::issue::arena::write_stamp());
        self.shadow_parked(lo, hi);
        self.fills_subtract(lo, hi);
        // Another colour target's DCC words under these (the two ranges meet): its next read decodes the new words (ALIAS-08b).
        self.dcc_overwritten(base, &[(lo, hi)]);
        // The bind's `meta_clear` already took this target's own fill: `refills.meta` is not touched.
        let own = self.canon(base);
        for b in self.refill_over(lo, hi) {
            if b == base || b == own {
                continue;
            }
            let Some(p) = self.active.surfaces.get(&b) else { continue };
            let marks = p.cells_meeting(&[(lo, hi)]).map_or(Marks::Whole, Marks::Cells);
            if matches!(&marks, Marks::Cells(c) if c.is_empty()) {
                continue;
            }
            self.refills.refill.alias3.dcc_over_partner += 1;
            self.take_from_partner(b, marks);
        }
    }

    /// An image write of the surface at `canon` reached `spans`: the colour targets whose DCC words lie there (other than `canon`) decode
    /// the new bytes at their next read, so their contents are unproven (the whole target; Vulkan, "Memory Aliasing"). Cost: one pass over
    /// `color_meta`.
    pub(in crate::gpu::native_frame::images) fn dcc_overwritten(&mut self, canon: u64, spans: &[(u64, u64)]) {
        if self.aliases.color_meta.is_empty() || spans.is_empty() {
            return;
        }
        let hit: Vec<u64> = self.aliases.color_meta.iter()
            .filter(|&(w, &(lo, hi))| *w != canon && self.active.surfaces.contains_key(w) && spans.iter().any(|&(a, z)| a < hi && lo < z))
            .map(|(w, _)| *w).collect();
        for w in hit {
            self.refills.refill.alias3.metadata_written += 1;
            self.take_from_partner(w, Marks::Whole);
        }
    }

    /// A buffer, CP, DMA or fill write of `r` reached colour targets' DCC words (ALIAS-08b, fourth pass): each target whose DCC range it meets
    /// is unproven whole (`take_from_partner`, Vulkan "Memory Aliasing": a write through one alias leaves the contents of another undefined
    /// where they share bytes; the words are the colour compressor's, so the target's next read would decode the new ones), and the write is
    /// counted. A compute DCC fast clear is such a write: the fill is a pending one (`refills.meta`) and the target's next bind clears it to the
    /// value its code names (`meta_clear`, `after_meta_clear` lifts the marks), so a proven fill still ends proven. `skipped`: the writer did
    /// not run (`ImageStore::skipped_wrote`), counted `alias_dcc_skipped_write`. Cost: one pass over `color_meta` (one entry per DCC target,
    /// a few) and one mark per hit.
    pub(in crate::gpu::native_frame::images) fn count_dcc_buffer_write(&mut self, r: GuestRange, skipped: bool) {
        let end = r.base.saturating_add(r.len);
        if self.aliases.color_meta.is_empty() || r.len == 0 {
            return;
        }
        let hit: Vec<u64> = self.aliases.color_meta.iter()
            .filter(|&(w, &(lo, hi))| r.base < hi && lo < end && self.active.surfaces.contains_key(w))
            .map(|(w, _)| *w).collect();
        for w in hit {
            if skipped {
                self.refills.refill.alias3.dcc_skipped_write += 1;
            } else {
                self.refills.refill.alias3.dcc_buffer_write += 1;
            }
            self.take_from_partner(w, Marks::Whole);
        }
    }

    /// A write of unknown extent (`ImageStore::memory_write_unknown`) may have reached any DCC words: every colour target that holds a DCC
    /// range is unproven whole and counted `alias_dcc_unknown_write`. Cost: one mark per DCC target.
    pub(in crate::gpu::native_frame::images) fn dcc_unknown_write(&mut self) {
        let all: Vec<u64> = self.aliases.color_meta.keys().copied().filter(|w| self.active.surfaces.contains_key(w)).collect();
        for w in all {
            self.refills.refill.alias3.dcc_unknown_write += 1;
            self.take_from_partner(w, Marks::Whole);
        }
    }
}
