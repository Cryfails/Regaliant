//! ALIAS-07c: a colour draw whose pixel program exports a proven constant over the HTILE words of a depth image.
//!
//! The proof is `psfillproof.rs` (once per pixel program). The draw (`draw.rs`) arms the one word per slot (`arm_color_word`) before it reports
//! its colour writes (`record_color_stores`); the write path of `alias_write` then finds the word beside each depth partner whose HTILE words
//! the write meets (`htile_word_owed`), and the words are pending fills (`refills.meta`, the route of a proven dispatch fill) that the depth's
//! next bind reads (`htile_by_parts`, `alias/htile.rs`): a clear word clears (Vulkan `vkCmdClearDepthStencilImage`), an uncompressed word
//! leaves the plane standing. Until the bind the layer keeps today's mark (a read before the bind is unproven, by name).
//!
//! When the word is not armed: the draw's registers or cover do not say every texel of the target holds the constant. Each is a named line
//! (`alias_htile_word_not_proven`): DCC on (the plane bytes are compression blocks, not texels), blending, a raster operation other than COPY
//! (ROP3 0xCC), a CB mode other than NORMAL, a colour mask or shader mask that leaves a stored channel out, a down-convert, more than one
//! sample, a depth or stencil target bound (its tests may drop pixels), the format of the colour block not exact for the constant
//! (`psfillproof::texel`), a cover the draw's geometry proof does not give (the proof is `coverproof::must_rect` from the draw's own recorded
//! state, in the live path and the strict replay alike, from the vertex bytes the game's CPU wrote and nothing a device wrote; a draw it cannot prove
//! is counted `cover_unproven`, with the coverproof refusal's name beside it: `Alias3::ps_cover_why`), a word not one value for every dword.
//!
//! Cost: per draw, only for a colour slot whose target has a depth partner with HTILE (one map lookup, no allocation otherwise): a few register
//! reads and `texel`. Nothing on the GPU.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::psfillproof as ps;

/// The names of the refusals `arm_color_word` counts (`Alias3::ps_word_refused`).
pub(in crate::gpu::native_frame::images) const REFUSALS: [&str; 8] = [
    "dcc_on", "blend_or_rop", "mask_or_downconvert", "samples", "cover_unproven", "format_inexact", "not_uniform", "layout_padding",
];

impl<D: ImageDiagnostics> NativeImages<D> {
    fn ps_word_refused(&mut self, why: usize) {
        self.refills.refill.alias3.ps_word_refused[why] += 1;
    }

    /// Whether the colour image at `base` overlaps a depth image whose HTILE words the plane has (a partner `htile_word_owed` can reach).
    pub(in crate::gpu::native_frame::images) fn has_htile_partner(&self, base: u64) -> bool {
        self.aliases.overlap.get(&base).is_some_and(|partners| {
            partners.iter().any(|b| self.active.surfaces.get(b).is_some_and(|p| p.depth_layout.is_some_and(|d| d.htile_range().is_some())))
        })
    }

    /// `ImageStore::color_word_partner`: whether any colour slot the draw writes (CB_COLORn_INFO.FORMAT nonzero, a nonzero CB_TARGET_MASK nibble)
    /// has an HTILE partner, so the live draw is asked for its cover proof (`draw.rs`, `coverproof.rs`). Cost: one `is_empty` check of the overlap map
    /// when no surface overlaps another; otherwise at most 8 register reads and 8 map lookups.
    pub(in crate::gpu::native_frame::images) fn color_word_partner(&self, regs: &Regs) -> bool {
        if self.aliases.overlap.is_empty() {
            return false;
        }
        let target = ctx_reg(regs, 0x28238);
        (0..8u32).any(|slot| {
            (ctx_reg(regs, 0x28C70 + 0x3C * slot) >> 2) & 0x1F != 0 && (target >> (4 * slot)) & 0xF != 0 && self.has_htile_partner(color_image_base(regs, slot))
        })
    }

    /// `ImageStore::arm_image_word` (ALIAS-07c-image): a compute dispatch proved to store `word` in every dword of the image at `base`
    /// (`fillproof_image.rs`: the launch is exactly the image, the T# a plain 2D level 0 view, the format 32 bit components), armed like a colour
    /// draw's constant word. The image is the one `htile_word_owed` then reads (`layout_padding` and the extent rule apply). Cost: one `retain`
    /// and one push of a one entry vector.
    pub(in crate::gpu::native_frame::images) fn image_word_arm(&mut self, base: u64, word: u32) {
        let base = self.canon(base);
        if !self.has_htile_partner(base) {
            return;
        }
        self.aliases.write_words.retain(|w| w.0 != base);
        self.aliases.write_words.push((base, word));
    }

    /// `ImageStore::arm_color_word`. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn color_word_arm(&mut self, regs: &Regs, slot: u32, export: (bool, u8, [u32; 4]), cover: Option<bool>) {
        if slot >= 8 {
            return;
        }
        let base = color_image_base(regs, slot);
        let Some(e) = self.active.surfaces.get(&base) else { return };
        if !self.has_htile_partner(base) {
            return;
        }
        let info = ctx_reg(regs, 0x28C70 + 0x3C * slot);
        // CB_COLORn_INFO bit 28 DCC_ENABLE (gfx103.json); the plane bytes of a compressed target are blocks.
        if info & (1 << 28) != 0 || e.compressed() {
            return self.ps_word_refused(0);
        }
        // CB_BLENDn_CONTROL.ENABLE (bit 30); CB_COLOR_CONTROL MODE bits 6:4 (CB_NORMAL 1), ROP3 bits 23:16 (0xCC is COPY), DEGAMMA_ENABLE bit 3;
        // CB_COLORn_INFO.FAST_CLEAR (bit 13) and ENDIAN (bits 1:0: a byte swap).
        let (blend, control) = (ctx_reg(regs, 0x28780 + 4 * slot), ctx_reg(regs, 0x28808));
        if blend & (1 << 30) != 0 || (control >> 4) & 7 != 1 || (control >> 16) & 0xFF != 0xCC || control & (1 << 3) != 0 || info & (1 << 13) != 0 || info & 3 != 0 {
            return self.ps_word_refused(1);
        }
        let Some(channels) = ps::stored_channels((info >> 2) & 0x1F) else { return self.ps_word_refused(5) };
        let want = (1u32 << channels) - 1;
        // CB_TARGET_MASK and CB_SHADER_MASK nibbles, SX_PS_DOWNCONVERT (0x28754: 0 is no down-convert).
        let nibble = |v: u32| (v >> (4 * slot)) & 0xF;
        if nibble(ctx_reg(regs, 0x28238)) & want != want || nibble(ctx_reg(regs, 0x2823C)) & want != want || ctx_reg(regs, 0x28754) != 0 {
            return self.ps_word_refused(2);
        }
        if e.samples != 1 {
            return self.ps_word_refused(3);
        }
        if cover != Some(true) {
            if let Some(why) = self.aliases.cover_why.take() {
                self.refills.refill.alias3.ps_cover_why.note(why);
            }
            return self.ps_word_refused(4);
        }
        let cb = ps::CbSlot { ex_format: (ctx_reg(regs, 0x28714) >> (4 * slot)) & 0xF, format: (info >> 2) & 0x1F, number: (info >> 8) & 7, comp_swap: (info >> 11) & 3 };
        let word = match ps::texel(export.0, export.1, export.2, cb).and_then(|(t, len)| ps::uniform_dword(&t, len)) {
            Ok(word) => word,
            Err(ps::why::NOT_UNIFORM) => return self.ps_word_refused(6),
            Err(_) => return self.ps_word_refused(5),
        };
        self.aliases.write_words.retain(|w| w.0 != base);
        self.aliases.write_words.push((base, word));
    }

    /// The write of the surface at `canon` that reached `spans` of the depth partner `b`'s bytes leaves its armed word in the HTILE words it meets:
    /// they are pending fills the partner's bind reads. Only when the colour target's layout has no padding (every dword of its bytes is a texel's
    /// bytes, `layout_padding` counted otherwise). Cost: nothing unless a word is armed for `canon`; then one lookup per layer met.
    pub(in crate::gpu::native_frame::images) fn htile_word_owed(&mut self, canon: u64, b: u64, spans: &[(u64, u64)]) {
        let Some(&(_, word)) = self.aliases.write_words.iter().find(|w| w.0 == canon) else { return };
        let (Some(w), Some(p)) = (self.active.surfaces.get(&canon), self.active.surfaces.get(&b)) else { return };
        let Some(proof) = p.depth_layout else { return };
        let texel_bytes = u64::from(format_table::aspect_bytes(w.format, vk::ImageAspectFlags::COLOR).unwrap_or(0));
        let exact = w.levels == 1 && !w.volume && w.layout.as_ref().is_ok_and(|l| texel_bytes != 0 && l.slice_size == u64::from(w.width) * u64::from(w.height) * texel_bytes);
        if !exact {
            return self.ps_word_refused(7);
        }
        let mut adds: Vec<(u64, u64)> = Vec::new();
        for &(a, z) in spans {
            let Some((first, end)) = proof.metadata_layers_meeting(GuestRange { base: a, len: z.saturating_sub(a) }) else { continue };
            for y in first..end {
                let Some(h) = proof.written_dependencies((y, 1), vk::ImageAspectFlags::DEPTH)[1] else { continue };
                let (lo, hi) = (a.max(h.base).next_multiple_of(4), z.min(h.base + h.len) & !3);
                if lo < hi {
                    adds.push((lo, hi));
                }
            }
        }
        for (lo, hi) in adds {
            self.refills.meta.add(lo, hi, word);
            self.refills.refill.alias3.htile_word_owed += 1;
        }
    }
}
