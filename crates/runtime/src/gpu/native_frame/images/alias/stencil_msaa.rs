//! The stencil plane of a multisampled depth-stencil image as the partner of a handoff (fixm6alias5m, the stencil remainder of ALIAS-12D).
//!
//! The stencil plane of a depth image is memory of its own (`Entry::stencil`: its base, its swizzle mode, one byte an element), and another surface's
//! write can lie over it. Vulkan, "Memory Aliasing": a write through one alias leaves the contents of another alias undefined where the two share bytes;
//! the PS5's result is that the memory holds the bytes the writer wrote. The PC way is the one the depth plane has: the writer's layers are written back to
//! the arena (`sync_to_arena_of`) and the stencil aspect is made those bytes. A multisampled image takes no `vkCmdCopyBufferToImage` (the image must have one
//! sample), so the bytes go through an `R8_UINT` scratch image of the image's extent and sample count, written by the fused guest-order kernels
//! (`msaamove::msaa_store_stencil_layers`), and `vkCmdCopyImage` between the scratch's colour aspect and the stencil aspect (VK_KHR_maintenance8:
//! "individual aspects of depth-stencil formats are size-compatible with certain single-component color formats when performing bit-wise copy operations",
//! the 8-bit stencil aspect with `R8_UINT`; the sample counts of the two images must match).
//!
//! Which layers: only a layer of the stencil plane that the writer's bytes cover WHOLE. The engine records no write of the stencil aspect (`WriteLedger`
//! has no planes: a draw's stencil writes are the depth image's own), so for a layer covered in part nothing proves that the rest of the layer's bytes in the
//! image are the memory's, and it keeps today's mark (`image_msaa_depth_contents_unserved`'s neighbour `image_guest_depth_unserved`: the newest bytes of the
//! stencil plane are not proven). A whole layer needs no such proof: every byte of it is the writer's. The debt is the partner's `Record::stencil`, with the
//! writer's spans in `Record::alias` (so a writer that changes or leaves, an own write, a recorded buffer write and a new image all forfeit it the way
//! they forfeit a cell: `alias_forfeit`).
//!
//! Cost. At the write: a few comparisons per partner with a stencil plane that the write's spans meet (none for any other). At the next use of the
//! partner as a draw target: per owed layer one write back of the writer's layer (as for a depth cell), one `R8_UINT` scratch fill (one dispatch per sample, or one
//! draw), one aspect copy; one scratch image per call. Nothing per draw while no layer is owed (one emptiness test of the refill ledger).

use crate::gpu::native_frame::images::*;
use super::super::msaaroute;
use super::super::upload::TransferCaps;
use super::Spans;

/// What a write's spans give the stencil plane of a partner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct StencilPart {
    /// The layers of the stencil plane the spans cover whole, and those covered in part that `stencil_split_with`'s `part_ok` accepted.
    pub layers: Vec<u32>,
    /// The spans of those layers (the writer's bytes, as the debt's alias spans: a layer covered in part has the write's own bytes only).
    pub spans: Vec<(u64, u64)>,
    /// The spans minus the whole stencil plane's memory: what the depth plane's rules decide.
    pub rest: Vec<(u64, u64)>,
}

/// The part of the write `spans` that lies on the stencil plane of the partner `p`, or None when it meets none (or `p` has no stencil plane). Err: it meets the
/// plane and the engine cannot give the plane its bytes (a plane of one sample, HTILE on the plane, no route for the device's report, a layout addrlib has no
/// multisample form of, a layer covered in part): the caller keeps today's mark. Pure; a few comparisons.
pub(in crate::gpu::native_frame::images) fn stencil_split(p: &Entry, spans: &[(u64, u64)], caps: TransferCaps) -> Result<Option<StencilPart>, &'static str> {
    stencil_split_with(p, spans, caps, &|_| false)
}

/// [`stencil_split`] where `part_ok(y)` says a layer `y` the write covers in part can be served in three steps as a one-sample plane's (ALIAS-09-part, `refill_stencil_owed`):
/// the aspect's own bytes beside the part are written back to the arena first, so the arena holds the memory's newest bytes of the whole layer when the layer is stored
/// from it. Such a layer is in `layers` with only the write's own bytes in `spans`; any other layer covered in part is the refusal it always was. A partner with
/// HTILE on the depth plane only (its stencil plane plain: the plane's bytes are texels) is served as an uncompressed one (the plane's own `is_plain`, not the image's).
pub(in crate::gpu::native_frame::images) fn stencil_split_with(p: &Entry, spans: &[(u64, u64)], caps: TransferCaps, part_ok: &dyn Fn(u32) -> bool) -> Result<Option<StencilPart>, &'static str> {
    let Some(plane) = p.depth_layout.and_then(|d| d.stencil) else { return Ok(None) };
    let r = plane.range();
    let (lo, hi) = (r.base, r.base.saturating_add(r.len));
    let mut inside: Spans = spans.iter().filter_map(|&(a, z)| {
        let (a, z) = (a.max(lo), z.min(hi));
        (a < z).then_some((a, z))
    }).collect();
    if inside.is_empty() {
        return Ok(None);
    }
    if p.samples <= 1 || !plane.is_plain() {
        return Err(name::IMAGE_GUEST_DEPTH_UNSERVED);
    }
    msaaroute::stencil_route_for(p, caps)?;
    plane.msaa_layout().ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?;
    inside.sort_unstable();
    let mut merged: Spans = Vec::with_capacity(inside.len());
    for (a, z) in inside {
        match merged.last_mut() {
            Some(last) if last.1 >= a => last.1 = last.1.max(z),
            _ => merged.push((a, z)),
        }
    }
    let stride = plane.slice_stride();
    let (first, end) = plane.layers_meeting(GuestRange { base: merged[0].0, len: merged[merged.len() - 1].1 - merged[0].0 }).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?;
    let (mut layers, mut layer_spans) = (Vec::new(), Vec::new());
    for y in first..end {
        let (a, z) = (lo + u64::from(y) * stride, lo + (u64::from(y) + 1) * stride);
        let at = merged.partition_point(|s| s.1 <= a);
        match merged.get(at) {
            // No byte of this layer is written.
            Some(s) if s.0 >= z => {}
            None => {}
            // The whole layer is the writer's.
            Some(s) if s.0 <= a && s.1 >= z => {
                layers.push(y);
                layer_spans.push((a, z));
            }
            // A layer covered in part: served in three steps when the rest of its bytes are proven the memory's (`part_ok`), else not proven.
            Some(_) if part_ok(y) => {
                layers.push(y);
                let mut on = merged[at..].iter().take_while(|s| s.0 < z).map(|s| (s.0.max(a), s.1.min(z))).filter(|s| s.0 < s.1).collect::<Vec<_>>();
                layer_spans.append(&mut on);
            }
            Some(_) => return Err(name::IMAGE_GUEST_DEPTH_UNSERVED),
        }
    }
    let mut rest: Spans = Vec::with_capacity(spans.len() + 1);
    for &(a, z) in spans {
        if a < lo.min(z) {
            rest.push((a, z.min(lo)));
        }
        if z > hi.max(a) {
            rest.push((a.max(hi), z));
        }
    }
    Ok(Some(StencilPart { layers, spans: layer_spans, rest }))
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The surface at `writer` wrote the stencil layers of `part` over the partner at `b`: those layers are owed the writer's bytes (marked now, served at the
    /// next use of the partner as a draw target, `refill_stencil_owed`). An open draw group that holds the partner ends at its next joining draw (`refill_owed`).
    pub(in crate::gpu::native_frame::images) fn alias_owe_stencil(&mut self, writer: u64, b: u64, part: &StencilPart) {
        if part.layers.is_empty() {
            return;
        }
        self.alias_owe(writer, b, &part.spans, BTreeSet::new());
        if let Some(rec) = self.refills.refill.stale.get_mut(&b) {
            rec.stencil.extend(part.layers.iter().copied());
        }
        self.refills.refill.alias_counts[0] += part.layers.len() as u64;
    }

    /// Whether the partner at `base` owes stencil layers (a current record of its image). Cost: one emptiness test and one lookup.
    pub(in crate::gpu::native_frame::images) fn stencil_owed(&self, base: u64) -> bool {
        !self.refills.refill.stale.is_empty() && self.stencil_owed_layers(base).next().is_some()
    }

    fn stencil_owed_layers(&self, base: u64) -> impl Iterator<Item = u32> + '_ {
        let rec = self.alias_record(base);
        rec.into_iter().flat_map(|r| r.stencil.iter().copied())
    }

    /// The layers of `base`'s stencil plane that are owed and whose bytes meet `spans`.
    pub(in crate::gpu::native_frame::images) fn stencil_owed_meeting(&self, base: u64, spans: &[(u64, u64)]) -> Vec<u32> {
        let Some(plane) = self.active.surfaces.get(&base).and_then(|e| e.depth_layout).and_then(|d| d.stencil) else { return Vec::new() };
        self.stencil_owed_layers(base).filter(|&y| {
            plane.layer_range(y).is_some_and(|r| spans.iter().any(|&(a, z)| a < r.base.saturating_add(r.len) && r.base < z))
        }).collect()
    }

    /// The memory of the owed layers of `base`'s stencil plane that meets `spans`: the layers' whole spans.
    pub(in crate::gpu::native_frame::images) fn stencil_owed_spans_meeting(&self, base: u64, spans: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let Some(plane) = self.active.surfaces.get(&base).and_then(|e| e.depth_layout).and_then(|d| d.stencil) else { return Vec::new() };
        self.stencil_owed_meeting(base, spans).into_iter().filter_map(|y| plane.layer_range(y)).map(|r| (r.base, r.base.saturating_add(r.len))).collect()
    }

    /// Serves the owed stencil layers of the partner at `base` before it is used as a draw target: per layer the writer's bytes are written back to the arena
    /// (`sync_to_arena_of`, over the layer only the writer's own spans the partner is owed, `alias_spans_into`), the layer's arena bytes are the source of the fused store
    /// into the `R8_UINT` scratch (`msaa_store_stencil_layers`), and the scratch is copied into the stencil aspect. A refusal is the name of what failed (the
    /// writer's sync, a source that is not resident), the debt kept. Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn refill_stencil_owed(&mut self, io: &mut Io<'_>, base: u64) -> Result<(), &'static str> {
        if !self.stencil_owed(base) {
            return Ok(());
        }
        let layers: Vec<u32> = self.stencil_owed_layers(base).collect();
        let (plane, ms) = {
            let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_CREATE)?;
            let plane = e.depth_layout.and_then(|d| d.stencil).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?;
            (plane, plane.msaa_layout().ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?)
        };
        let whole = plane.range();
        let own = self.stencil_refill_sync_plan(io.arena, base, layers.iter().copied())?;
        self.stencil_sync_run(io, &[own])?;
        // Nothing is recorded before every layer's source is known to be readable: the syncs first, then the sources, then the one store.
        let mut fills: Vec<msaaimg::Fill> = Vec::with_capacity(layers.len());
        let c = ctx();
        for &y in &layers {
            let range = plane.layer_range(y).ok_or(name::TARGET_STENCIL_LAYOUT_CHANGED)?;
            // The stencil plane's memory is an auxiliary range of this very image for the buffer readers (`image_guest_depth_unserved`): it is exempt while the layers
            // that cover it are written back, because the bytes the sync writes there are the bytes the stencil aspect is about to be given.
            self.refills.refill.sync_for = Some(base);
            self.refills.refill.aux_exempt = Some((whole.base, whole.base.saturating_add(whole.len)));
            let synced = self.sync_to_arena_of(io, range);
            self.refills.refill.sync_for = None;
            self.refills.refill.aux_exempt = None;
            synced?;
            if io.arena.non_resident(range) {
                return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
            }
            // The words of the layer's kernels exist, and the layer's byte 0 is 4-byte aligned in its buffer (the kernels load dwords).
            if !io.arena.gpu_written(range) || ms.plane_words_all(y, 0, ms.slice_size).is_none() {
                return Err(name::IMAGE_GPU_WRITTEN_RANGE);
            }
            let src = io.arena.locate(range).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
            if src.offset % 4 != 0 {
                return Err(name::IMAGE_GPU_WRITTEN_RANGE);
            }
            io.rec.buffer_use(src, Use::Read);
            fills.push(msaaimg::Fill::guest(y, c.buffer_address(src.buffer).wrapping_add(src.offset), 0, ms.slice_size));
        }
        self.msaa_store_stencil_layers(io, base, &fills)?;
        // The layers are the writer's bytes now: nothing is owed them, the writer's spans over them are paid.
        let spans: Vec<(u64, u64)> = layers.iter().filter_map(|&y| plane.layer_range(y)).map(|r| (r.base, r.base.saturating_add(r.len))).collect();
        if let Some(rec) = self.refills.refill.stale.get_mut(&base) {
            for y in &layers {
                rec.stencil.remove(y);
            }
            for &(a, z) in &spans {
                rec.alias_subtract(a, z);
            }
            if rec.cells.is_empty() && !rec.all && rec.stencil.is_empty() {
                self.refills.refill.stale.remove(&base);
            }
        }
        // The aspect holds the arena's bytes of these layers now (a fill from the arena heals a mark that was `Lost`).
        for &y in &layers {
            self.stencil_mark_equal(base, y, true);
        }
        self.refills.refill.alias_counts[1] += layers.len() as u64;
        self.refills.refill.counts[1] += layers.len() as u64;
        self.refills.refill.epoch += 1;
        self.stand.epoch += 1;
        self.contents.ledger.homes.forget_last();
        Ok(())
    }
}
