//! ALIAS-07b: the HTILE words a colour, compute, CP or DMA write leaves over a depth image, taken the PC way.
//!
//! Mesa (`ac_descriptors.h`, Mesa 26.3.2): a word is a code. `HTILE_Z_CLEAR_REG` and `HTILE_ZS_CLEAR_REG` ("This only clears HiZ and sets the Z/S
//! state to cleared. The DB register contain the full clear values.") are the fast-clear words of a depth clear; `HTILE_Z_UNCOMPRESSED` and
//! `HTILE_ZS_UNCOMPRESSED` ("Z/S decompression ... zmask (for Z) and smem (for stencil) are cleared to ~0 in HTILE, meaning uncompressed")
//! say the depth bytes beside the word are the data. So where a write leaves such a word over a depth target's HTILE, the PS5's result is
//! known and the PC way gives it:
//! - a word that is the clear word of DB_DEPTH_CLEAR (and DB_STENCIL_CLEAR) is a depth (stencil) clear: Vulkan `vkCmdClearDepthStencilImage` of
//!   that aspect (`metaclear::htile_parts`, the shared bind route `planes.rs::meta_clear`), the fill pending until the depth binds it;
//! - a word that is the uncompressed word means the plane bytes stand: a layer only the words reached (`Overlaps::htile_owed`) whose image was
//!   never written by a command (`wrote`) holds its own bytes, so its mark is lifted (`lift_htile_marks`);
//! - any other word keeps the refusal, counted by value (`alias_htile_word_other`).
//!
//! The words come from: a proven dispatch fill (`compute.rs`, already), a CP fill and a live DMA fill (`meta_filled` from `sched.rs` and
//! `live.rs`), and a colour draw whose pixel program exports a proven constant over the words (`psfillproof.rs`, `draw.rs`).
//!
//! Cost. Nothing per draw or dispatch while no HTILE word is owed. A write that meets HTILE words: one set lookup and insert per partner and
//! layer. At the depth's bind: one comparison of the word, and one clear per aspect or one mark lift.

use crate::gpu::native_frame::images::*;
use std::collections::BTreeSet;

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The layers of the depth partner `b` whose HTILE words (and no other byte: not the plane, not the stencil) the write's `spans` reach, when
    /// the partner held proven contents before it (no mark, no hole, never written by a command): its plane bytes are then exactly its contents,
    /// so an uncompressed word over its words (`lift_htile_marks`) leaves them standing. Called before the write's mark is made.
    pub(in crate::gpu::native_frame::images) fn htile_only_layers(&self, b: u64, spans: &[(u64, u64)]) -> BTreeSet<u32> {
        let Some(p) = self.active.surfaces.get(&b).filter(|p| p.depth_layout.is_some()) else { return BTreeSet::new() };
        if p.any_created_holes() || !p.pending.is_empty() || self.wrote(b, p) {
            return BTreeSet::new();
        }
        let Some(proof) = p.depth_layout else { return BTreeSet::new() };
        let mut met = BTreeSet::new();
        for &(a, z) in spans {
            if let Some((first, end)) = proof.metadata_layers_meeting(GuestRange { base: a, len: z.saturating_sub(a) }) {
                met.extend(first..end);
            }
        }
        if met.is_empty() {
            return met;
        }
        // The layers the write also reaches through the plane or the stencil are not word-only.
        let Some((lo, len)) = p.range else { return BTreeSet::new() };
        let on_plane: Vec<(u64, u64)> = spans.iter().filter_map(|&(a, z)| {
            let (a, z) = (a.max(lo), z.min(lo.saturating_add(len)));
            (a < z).then_some((a, z))
        }).collect();
        let Some(plane) = p.cells_meeting(&on_plane) else { return BTreeSet::new() };
        let mut also: BTreeSet<u32> = plane.iter().map(|c| c.1).collect();
        if let Some(s) = proof.stencil {
            for &(a, z) in spans {
                if let Some((first, end)) = s.layers_meeting(GuestRange { base: a, len: z.saturating_sub(a) }) {
                    also.extend(first..end);
                }
            }
        }
        // `cells_meeting` includes the layers the words reach; the plane's own cells are those of the plane spans only (`on_plane`), which
        // does not reach the words (they lie outside the plane's range), so `also` is the plane and stencil layers.
        met.retain(|y| !also.contains(y));
        met
    }

    /// The write made its marks: the layers in `layers` hold exactly the mark the HTILE words gave them (`htile_only_layers`), remembered
    /// until another mark of the partner (`apply_marks` forgets).
    pub(in crate::gpu::native_frame::images) fn htile_owed_add(&mut self, b: u64, layers: BTreeSet<u32>) {
        if layers.is_empty() {
            return;
        }
        let Some(p) = self.active.surfaces.get(&b) else { return };
        if p.created_holes {
            return;
        }
        let kept: BTreeSet<u32> = layers.into_iter().filter(|&y| p.alias_holes.has_layer(y)).collect();
        if !kept.is_empty() {
            self.aliases.htile_owed.entry(b).or_default().extend(kept);
        }
    }

    /// Whether `lift_htile_marks` would lift the layers `layers` of the image at `base`: each was marked only by the words that were written and no
    /// command wrote the image (the same rule, read only).
    pub(in crate::gpu::native_frame::images) fn htile_lift_ready(&self, base: u64, layers: (u32, u32)) -> bool {
        let Some(e) = self.active.surfaces.get(&base) else { return false };
        !e.created_holes && !self.wrote(base, e)
            && self.aliases.htile_owed.get(&base).is_some_and(|o| layer_run(layers).all(|y| o.contains(&y)))
    }

    /// An uncompressed HTILE word over the layers `layers` of the image at `base`: the plane bytes stand, so the layers' marks are lifted, when
    /// each layer was marked only by the words that were written (`htile_owed`) and the image was never written by a command. Err: the name of
    /// the refusal that stays (`HTILE_WORD`: the contents of the layers are still unproven).
    pub(in crate::gpu::native_frame::images) fn lift_htile_marks(&mut self, base: u64, layers: (u32, u32)) -> Result<(), &'static str> {
        let owed = self.aliases.htile_owed.get(&base).filter(|o| layer_run(layers).all(|y| o.contains(&y)));
        let Some(e) = self.active.surfaces.get(&base) else { return Err(metaclear::name::HTILE_WORD) };
        if owed.is_none() || e.created_holes || self.wrote(base, e) {
            return Err(metaclear::name::HTILE_WORD);
        }
        let Some(e) = self.active.surfaces.get_mut(&base) else { return Err(metaclear::name::HTILE_WORD) };
        e.alias_holes.retain_layers(layer_run(layers));
        if e.alias_holes.is_empty() {
            e.pending.retain(|n| n != hole::IMAGE_CONTENTS_UNPROVEN);
        }
        if let Some(o) = self.aliases.htile_owed.get_mut(&base) {
            for y in layer_run(layers) {
                o.remove(&y);
            }
        }
        self.refills.refill.alias3.htile_plain_lifted += 1;
        Ok(())
    }

    /// A word no rule reads: counted by its value (at most 8 values are named, the rest one line).
    pub(in crate::gpu::native_frame::images) fn count_htile_word_other(&mut self, word: u32, stencil_layout: bool) {
        self.refills.refill.alias3.note_other_word(word);
        // A compressed word (zmask 1 to 0xE, smem 1 or 2): the planes it holds are an AMD encoding no held source defines (ALIAS-07b-expanded).
        if metaclear::htile_word_compressed(word, stencil_layout) {
            self.refills.refill.alias3.htile_word_compressed += 1;
        }
    }

    /// The pending fill `f` of the HTILE words of the depth target `t` is not the whole fast-clear word (`htile_clear` said `HTILE_WORD`): read it
    /// aspect by aspect (`metaclear::htile_parts`). The clear parts are Vulkan clears of those aspects, an uncompressed depth part leaves the
    /// plane standing (`lift_htile_marks`), any other word is the refusal it was, counted by value. Cost: see the module text.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu::native_frame::images) fn htile_by_parts(&mut self, io: &mut Io<'_>, t: &TargetSpec, m: MetaBind, f: metaclear::MetaFill, slices: Option<(u32, u32)>, head: &str) {
        let stencil_layout = matches!(m.kind, MetaKind::Htile { tile_stencil_disabled: false, .. });
        let refuse = |this: &mut Self, why: &'static str| {
            if why == metaclear::name::HTILE_WORD {
                this.count_htile_word_other(f.word, stencil_layout);
            }
            // A word no rule reads: what the DB reads of the stencil plane there is not known (`alias/stencil_meta.rs`).
            this.stencil_meta_read(t.base, slices.unwrap_or((0, t.layers)), false);
            this.fill_line(format!("{head} not cleared ({why})"));
            this.meta_unresolved(t.base, why);
        };
        let MetaKind::Htile { depth_bits, stencil_clear, tile_stencil_disabled } = m.kind else { return };
        let parts = match metaclear::htile_parts(f.word, depth_bits, stencil_clear, tile_stencil_disabled, t.format) {
            Ok(parts) => parts,
            Err(why) => return refuse(self, why),
        };
        // ALIAS-07b-expanded: the Z range and the stencil pretest bits of an uncompressed word steer only the card's early tests (Mesa
        // `ac_descriptors.h`: "No change to image data. It only affects subsequent Z tests"); the plane's bytes are the data, and a range or
        // pretest that is not the neutral one is counted.
        if parts.depth == metaclear::Part::Plain && parts.z_range_narrow {
            self.refills.refill.alias3.htile_zrange_narrow += 1;
        }
        if parts.stencil == Some(metaclear::Part::Plain) && parts.pretest_set {
            self.refills.refill.alias3.htile_pretest_set += 1;
        }
        let clear_layers = slices.unwrap_or((0, t.layers));
        let stencil_clear = (parts.stencil == Some(metaclear::Part::Clear)).then_some(parts.stencil_value);
        match (parts.depth, parts.stencil) {
            (metaclear::Part::Clear, None | Some(metaclear::Part::Clear)) => {
                // The whole fast-clear word (`htile_clear` read it as the refusal only through its format rules).
                let c2 = metaclear::DepthClear { depth: parts.depth_value, stencil: stencil_clear };
                self.htile_record_clear(io, t, m, f, c2, slices, head);
                // The stencil is cleared (smem 0): the DB reads DB_STENCIL_CLEAR, the plane's bytes are not what it reads.
                self.stencil_meta_read(t.base, clear_layers, false);
            }
            (metaclear::Part::Clear, Some(metaclear::Part::Plain)) => {
                // The depth is cleared, the stencil plane's bytes stand (its own proof, `after_htile_clear`).
                let c2 = metaclear::DepthClear { depth: parts.depth_value, stencil: None };
                self.refills.refill.alias3.htile_part_cleared += 1;
                self.htile_record_clear(io, t, m, f, c2, slices, head);
                // smem 3: the stencil plane's bytes are what the DB reads (ALIAS-09-tiled).
                self.stencil_meta_read(t.base, clear_layers, true);
            }
            (metaclear::Part::Plain, stencil) => {
                // The plane bytes stand; a stencil clear part is the stencil plane's own clear of the whole image.
                if stencil == Some(metaclear::Part::Clear) && slices.is_some() {
                    return refuse(self, metaclear::name::HTILE_WORD);
                }
                let Some(e) = self.active.surfaces.get(&t.base) else { return };
                let c2 = metaclear::DepthClear { depth: parts.depth_value, stencil: stencil_clear };
                if let Err(why) = e.check_htile_clear(m, t, clear_layers, c2) {
                    self.meta_unresolved(t.base, why);
                    return;
                }
                if let Err(why) = self.lift_htile_marks(t.base, clear_layers) {
                    return refuse(self, why);
                }
                if let Some(byte) = stencil_clear {
                    self.clear_stencil_plane(io, t.base, byte as u8);
                    self.refills.refill.alias3.htile_part_cleared += 1;
                }
                match stencil {
                    Some(metaclear::Part::Plain) => self.stencil_meta_read(t.base, clear_layers, true),
                    Some(metaclear::Part::Clear) => self.stencil_meta_read(t.base, clear_layers, false),
                    None => {}
                }
                let (lo, hi) = m.void_range();
                self.refills.meta.take(lo, hi);
                self.stand.epoch += 1;
                self.fill_line(format!("{head} depth plane bytes stand (the uncompressed word){}",
                    stencil_clear.map_or(String::new(), |s| format!(", stencil cleared to {s}"))));
            }
        }
    }
}

fn layer_run(layers: (u32, u32)) -> std::ops::Range<u32> {
    layers.0..layers.0.saturating_add(layers.1)
}
