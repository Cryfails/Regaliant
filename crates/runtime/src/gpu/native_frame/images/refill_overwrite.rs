//! Cells a dispatch overwrites whole need no bytes of the arena (rule P1 of the fex7 root trace), and the compression flag of a surface.
//!
//! A cell owed a refill (`refill.rs`) is owed because the arena holds newer bytes of it than the image. A dispatch that stores every texel of
//! the cell, and does not read the image, makes those bytes dead: Vulkan gives an image that is fully overwritten no need of its old contents
//! (Vulkan, "Image Layouts", VK_IMAGE_LAYOUT_UNDEFINED: "When transitioning out of this layout, the contents of the memory are not guaranteed to
//! be preserved": the API itself treats contents that are overwritten before they are read as dead), so nothing is copied and, for a surface whose
//! bytes are the console's compressed ones (DCC, HTILE: not texels, never decoded), nothing is refused either. What the dispatch stores is
//! what the store proof (`storeproof.rs`, `dispatch_rects`) says it stores: the rectangles of each layer and level, from the program's own
//! coordinates and bounds and the launch. A cell counts only when the rectangles that name it cover the whole level (`Cover`, the ledger's
//! own rule); every other cell of the view is served or refused as before, and a read of the cell in the same dispatch (another resource of the
//! dispatch naming the surface) is served or refused by its own bind, because the marks stay until the dispatch is recorded.
//!
//! Two calls, both by the dispatch lane (`compute.rs`), for a storage resource its code only stores to (`Resource::written`, not `read`, not
//! `atomic`: an image atomic is a read-modify-write of the old bytes, and a resource that loads reads them): `refill_overwrite` before the
//! resource is bound arms the cells for that one bind (`Refill::armed`, taken by `refill_for_texture`), `refill_overwritten` after the dispatch is
//! recorded drops their marks. A dispatch refused between the two leaves the marks owed. A volume mip is one refill cell. A 3D proof
//! names absolute Z slices and must cover every slice. Not covered, left to the ordinary path (served or refused by name):
//! a depth or stencil image, a level past the image's, a view the T# decode refuses, a cell a rectangle covers in
//! part, a dispatch the store proof proves nothing of (an indirect launch, a start offset, a store it has no rule for).
//!
//! Cost. Per dispatch image bind: one emptiness test while nothing is marked; else one T# decode and one lookup of the image's record, and only
//! when a cell of the view is owed one `dispatch_rects` pass and one cover walk over at most the rectangles of that level (`cover::CAP`). Per
//! recorded dispatch: one emptiness test, or one lookup. No GPU work: the copy that would have been recorded is not.
//!
//! The compression flag (`Entry::dcc`): a T# with `Compression Enable` (T# word 6 bit 21, RDNA2 ISA Table 45; `tsharp::DCC_ENABLE`) or a colour or
//! depth target with DCC or HTILE on (`TargetSpec::compressed`) marks the corresponding colour or depth surface for its whole life.
//! A mapped stencil plane takes its compression state from the target bind. `Entry::metadata` is the frame-start hole and
//! a surface whose start is proven or saved has none: its owed cells were uploaded as plain texels with no check that the keys say plain. With the
//! flag they are refused by `image_guest_bytes_compressed` unless P1 drops them (rule P2: bytes of a compressed surface are never taken for its
//! texels without a proof that its keys are plain, and none is made here).

use super::TextureUse;
use crate::gpu::native_frame::images::*;

/// The layers of `rects` (layer, rectangle in texels of one level of `extent`) that cover their whole level, in order of layer.
pub fn covered_layers(extent: (u32, u32), rects: &[(u32, CoverRect)]) -> Vec<u32> {
    covered_layers_with::<false>(extent, rects, &mut |_, _| {})
}

pub(in crate::gpu::native_frame::images) fn covered_layers_with<const OBSERVE: bool>(
    extent: (u32, u32), rects: &[(u32, CoverRect)], decide: &mut impl FnMut(&'static str, bool),
) -> Vec<u32> {
    if OBSERVE && rects.is_empty() {
        decide("refill_cover_no_rectangles", false);
    }
    let mut layers: Vec<u32> = rects.iter().map(|r| r.0).collect();
    layers.sort_unstable();
    layers.dedup();
    layers
        .into_iter()
        .filter(|&y| {
            let mut cover = None;
            for (_, rect) in rects.iter().filter(|r| r.0 == y) {
                cover = Cover::with(cover, &Must::Rect { rect: *rect, extent });
            }
            let full = cover.as_ref().is_some_and(Cover::is_full);
            if OBSERVE {
                let route = match cover {
                    Some(Cover::Full) => "refill_cover_full",
                    Some(Cover::Rects { .. }) => "refill_cover_partial",
                    None => "refill_cover_no_intersection",
                };
                decide(route, full);
            }
            full
        })
        .collect()
}

type OverwriteShape = ((u32, u32), Option<u32>);

fn covers_volume(extent: (u32, u32), depth: u32, mut rects: Vec<(u32, CoverRect)>) -> bool {
    if rects.len() < depth as usize {
        return false;
    }
    rects.sort_unstable_by_key(|&(z, _)| z);
    let mut slices = rects.chunk_by(|a, b| a.0 == b.0);
    for z in 0..depth {
        let Some(slice) = slices.next().filter(|slice| slice[0].0 == z) else { return false };
        let cover = slice.iter().fold(None, |cover, &(_, rect)| Cover::with(cover, &Must::Rect { rect, extent }));
        if !cover.as_ref().is_some_and(Cover::is_full) {
            return false;
        }
    }
    depth != 0 && slices.next().is_none()
}

fn volume_depth(entry: &Entry, level: u32) -> Option<u32> {
    (entry.volume && level < entry.levels).then(|| (entry.depth >> level).max(1))
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The level extent of the cells of the image at `base` a dispatch can overwrite whole: None for a volume, a depth or stencil image or a level the
    /// image does not have (their cells are served or refused as before).
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn refill_overwrite_extent(&self, base: u64, level: u32) -> Option<(u32, u32)> {
        self.refill_overwrite_extent_with::<false>(base, level, &mut |_, _| {})
    }

    pub(in crate::gpu::native_frame::images) fn refill_overwrite_extent_with<const OBSERVE: bool>(
        &self, base: u64, level: u32, decide: &mut impl FnMut(&'static str, bool),
    ) -> Option<(u32, u32)> {
        let (extent, depth) = self.refill_overwrite_shape::<OBSERVE>(base, level, decide)?;
        if depth.is_some() {
            if OBSERVE { decide("refill_extent_volume", false); }
            return None;
        }
        Some(extent)
    }

    fn refill_overwrite_shape<const OBSERVE: bool>(
        &self, base: u64, level: u32, decide: &mut impl FnMut(&'static str, bool),
    ) -> Option<OverwriteShape> {
        let Some(e) = self.active.surfaces.get(&base) else {
            if OBSERVE { decide("refill_extent_image_absent", false); }
            return None;
        };
        if vkformat::is_depth_stencil(e.format) {
            if OBSERVE { decide("refill_extent_depth_stencil", false); }
            return None;
        }
        if level >= e.levels {
            if OBSERVE { decide("refill_extent_mip_outside_chain", false); }
            return None;
        }
        if OBSERVE && !e.volume { decide("refill_extent_mip_in_chain", true); }
        Some((((e.width >> level).max(1), (e.height >> level).max(1)), volume_depth(e, level)))
    }

    /// Before binding a write-only image, arm only the owed cells it overwrites whole.
    pub(in crate::gpu::native_frame::images) fn refill_overwrite(&mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, CoverRect)>) {
        self.refill_overwrite_with::<false>(tsharp, rects, &mut |_, _| {});
    }

    pub(in crate::gpu::native_frame::images) fn refill_overwrite_with<const OBSERVE: bool>(
        &mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, CoverRect)>,
        decide: &mut impl FnMut(&'static str, bool),
    ) {
        self.refill_overwrite_evaluated::<OBSERVE, _>(tsharp, rects, decide, &mut rdna::seal::Evaluation::off());
    }

    fn decide_arm_request<const OBSERVE: bool, P: rdna::seal::EvaluationPolicy>(
        &mut self, tsharp: &[u32; 8], decide: &mut impl FnMut(&'static str, bool),
        evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<(u64, u32, (u32, u32), (u32, u32))> {
        self.refills.refill.armed.clear();
        if self.refills.refill.is_idle() {
            if OBSERVE { decide("refill_arm_idle", false); }
            return rdna::decide!(P, evaluation, "wifcomp.overwrite.request.arm_idle", None);
        }
        let Some(TextureUse::Cells(base, (lo, hi), layers)) = self.refill_texture_view(tsharp, true, ImageUses::default()) else {
            if OBSERVE { decide("refill_arm_view_without_cells", false); }
            return rdna::decide!(P, evaluation, "wifcomp.overwrite.request.arm_no_cells", None);
        };
        // The write view always supplies (base_level, base_level).
        if lo != hi {
            return None;
        }
        if !self.refill_view_owed(base, (lo, hi), layers) {
            if OBSERVE { decide("refill_arm_view_not_owed", false); }
            return rdna::decide!(P, evaluation, "wifcomp.overwrite.request.arm_current", None);
        }
        let shape = self.refill_overwrite_shape::<OBSERVE>(base, lo, decide)
            .filter(|&(_, depth)| depth.is_none());
        let Some((extent, _)) = shape else {
            return rdna::decide!(P, evaluation, "wifcomp.overwrite.request.arm_no_extent", None);
        };
        if OBSERVE { decide("refill_arm_request", true); }
        rdna::decide!(P, evaluation, "wifcomp.overwrite.request.arm_needed", Some((base, lo, layers, extent)))
    }

    #[inline]
    fn arm_request<const OBSERVE: bool, P: rdna::seal::EvaluationPolicy>(
        &mut self, tsharp: &[u32; 8],
        decide: &mut impl FnMut(&'static str, bool), evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<(u64, u32, (u32, u32), (u32, u32))> {
        let request = self.decide_arm_request::<OBSERVE, P>(tsharp, decide, evaluation);
        rdna::consume_decision!(P, evaluation, "wifcomp.overwrite.request.arm_use", request)
    }

    pub(in crate::gpu::native_frame::images) fn refill_overwrite_evaluated<const OBSERVE: bool, P: rdna::seal::EvaluationPolicy>(
        &mut self, tsharp: &[u32; 8], rects: &dyn Fn() -> Vec<(u32, CoverRect)>,
        decide: &mut impl FnMut(&'static str, bool), evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) {
        self.refills.refill.armed_volume = None;
        if tsharp[3] >> 28 == 10 {
            self.refills.refill.armed.clear();
            let uses = ImageUses { store: true, ..ImageUses::default() };
            if let Ok(spec) = texture_spec_view(tsharp, self.texture_decode.lax_unread, uses, true)
                && spec.dim == Dim::D3 && spec.base_level == 0 && spec.slices == (0, 0)
                && spec.view_levels == 1
                && covers_volume((spec.t.width, spec.t.height), spec.depth, rects())
            {
                self.refills.refill.armed_volume = Some(*tsharp);
            }
            return;
        }
        let Some((base, lo, layers, extent)) = self.arm_request::<OBSERVE, P>(tsharp, decide, evaluation) else { return };
        let (first, count) = (layers.0, layers.1.max(1));
        let cells = covered_layers_with::<OBSERVE>(extent, &rects(), decide).into_iter().filter_map(|y| {
            let in_view = y >= first && y - first < count;
            if OBSERVE {
                decide(if in_view { "refill_arm_layer_in_view" } else { "refill_arm_layer_outside_view" }, in_view);
            }
            in_view.then_some((base, lo, y))
        }).collect();
        self.refills.refill.armed = cells;
    }

    pub(in crate::gpu::native_frame::images) fn volume_overwrite_armed(&self, tsharp: &[u32; 8], write: bool, uses: ImageUses) -> bool {
        write && uses.store && !(uses.sample || uses.gather || uses.fetch || uses.other)
            && self.refills.refill.armed_volume.as_ref() == Some(tsharp)
    }

    /// Once the dispatch is recorded, clear the marks for the cells it overwrites whole.
    pub(in crate::gpu::native_frame::images) fn refill_overwritten(&mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, CoverRect)>) {
        self.refill_overwritten_with::<false>(base, level, rects, &mut |_, _| {});
    }

    pub(in crate::gpu::native_frame::images) fn refill_overwritten_with<const OBSERVE: bool>(
        &mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, CoverRect)>,
        decide: &mut impl FnMut(&'static str, bool),
    ) {
        self.refill_overwritten_evaluated::<OBSERVE, _>(base, level, rects, decide, &mut rdna::seal::Evaluation::off());
    }

    fn decide_done_request<const OBSERVE: bool, P: rdna::seal::EvaluationPolicy>(
        &self, base: u64, level: u32, decide: &mut impl FnMut(&'static str, bool),
        evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<(u32, u32)> {
        if self.refills.refill.stale.is_empty() {
            if OBSERVE { decide("refill_done_idle", false); }
            return rdna::decide!(P, evaluation, "wifcomp.overwrite.request.done_idle", None);
        }
        if !self.refills.refill.stale.contains_key(&base) {
            if OBSERVE { decide("refill_done_image_not_owed", false); }
            return rdna::decide!(P, evaluation, "wifcomp.overwrite.request.done_current", None);
        }
        let Some((extent, _)) = self.refill_overwrite_shape::<OBSERVE>(base, level, decide) else {
            return rdna::decide!(P, evaluation, "wifcomp.overwrite.request.done_no_extent", None);
        };
        if OBSERVE { decide("refill_done_request", true); }
        rdna::decide!(P, evaluation, "wifcomp.overwrite.request.done_needed", Some(extent))
    }

    #[inline]
    fn done_request<const OBSERVE: bool, P: rdna::seal::EvaluationPolicy>(
        &mut self, base: u64, level: u32,
        decide: &mut impl FnMut(&'static str, bool), evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<(u32, u32)> {
        let request = self.decide_done_request::<OBSERVE, P>(base, level, decide, evaluation);
        rdna::consume_decision!(P, evaluation, "wifcomp.overwrite.request.done_use", request)
    }

    pub(in crate::gpu::native_frame::images) fn refill_overwritten_evaluated<const OBSERVE: bool, P: rdna::seal::EvaluationPolicy>(
        &mut self, base: u64, level: u32, rects: &dyn Fn() -> Vec<(u32, CoverRect)>,
        decide: &mut impl FnMut(&'static str, bool), evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) {
        let Some(extent) = self.done_request::<OBSERVE, P>(base, level, decide, evaluation) else { return };
        if let Some(depth) = self.active.surfaces.get(&base).and_then(|entry| volume_depth(entry, level)) {
            if covers_volume(extent, depth, rects()) {
                self.refill_cleared(base, level, level, (0, 1));
            }
            return;
        }
        for y in covered_layers_with::<OBSERVE>(extent, &rects(), decide) {
            self.refill_cleared(base, level, level, (y, 1));
        }
    }

    /// A use of the surface at `base` with its compression on (or not: a flag already set stays) is noted for the surface's life
    /// (`Entry::dcc`). Cost: one lookup per image bind.
    pub(in crate::gpu::native_frame::images) fn note_compression(&mut self, base: u64, on: bool) {
        if !on {
            return;
        }
        if let Some(e) = self.active.surfaces.get_mut(&base) {
            e.dcc = true;
        }
    }

    /// Validate a stencil-plane T# and note compression of other held textures before their first refill check.
    /// Mesa gfx10-rsrc.json, SQ_IMG_RSRC_WORD6_gfx103, names bit 21 "COMPRESSION_EN". The target bind already tracks which
    /// aspects HTILE carries. A stencil descriptor cannot set the colour or depth entry's compression flag.
    pub(in crate::gpu::native_frame::images) fn note_texture_compression(&mut self, tsharp: &[u32; 8]) -> Result<(), &'static str> {
        if tsharp[6] & DCC_ENABLE == 0 {
            return Ok(());
        }
        let base = Tsharp::decode(tsharp).base;
        if let Some(e) = self.depth_bindings.stencil_of.get(&base).and_then(|depth| self.active.surfaces.get(depth)) {
            return if e.stencil_tiled { Ok(()) } else { Err(name::TEXTURE_STENCIL_COMPRESSION_ON_PLAIN_PLANE) };
        }
        self.note_compression(base, true);
        Ok(())
    }
}
