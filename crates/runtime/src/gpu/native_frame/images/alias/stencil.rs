//! ALIAS-09a and ALIAS-09b: the stencil ASPECT handoff, the PC way.
//!
//! Vulkan, "Copying Data Between Buffers and Images" (Depth/Stencil Aspect Copies): the stencil aspect of a depth/stencil image has its own
//! copy, `VK_IMAGE_ASPECT_STENCIL_BIT`, and it is read and written as `S8_UINT` (one byte a texel, tightly packed rows). Vulkan, "Memory Aliasing": a
//! write through one alias leaves the contents of another alias undefined where they share bytes. The PS5's result is that the memory holds
//! exactly the bytes the writer wrote, so where the writer's bytes can be given a native engine copies them explicitly:
//!
//! - ALIAS-09a, a depth target's stencil write over a colour partner `Q` (`stencil_owe`, from `alias_depth_dependencies`): `Q`'s cells over the
//!   plane's layers are owed (`alias_owe`, the writer is the depth image) and, when `Q` is used, the stencil aspect of those layers is written to
//!   the arena (`stencil_write_back`: `vkCmdCopyImageToBuffer` with aspect STENCIL, then the tile kernel with the plane's layout, the exact
//!   inverse of the detile; `sync_to_arena_of`'s route for the depth aspect) before `Q`'s refill reads the arena (`refill_run`).
//! - ALIAS-09b, a colour or compute write over a depth image's plain stencil layers (`stencil_owe_layers`, from `alias_handoff`): the layers
//!   the write covers whole are owed (`alias_owe` with the writer and no cell) and, when the depth image is used (`stencil_refill`), the
//!   writer's layers are written to the arena (`sync_to_arena_of`) and the stencil aspect of those layers is filled from the arena
//!   (`vkCmdCopyBufferToImage` with aspect STENCIL after the detile kernel). The depth plane is never touched by a stencil debt.
//!
//! A stencil plane with one sample, one level and proven contents (no stencil hole) takes part: a plain one (`PlaneLayout::is_plain`: no HTILE) always;
//! a plane with HTILE only for the layers `stencil_meta.rs` knows expanded (ALIAS-09-tiled: the tile words said smem 3 at a bind and no write since changed
//! them; the others keep today's mark, counted `alias_stencil_htile_state`). A write that covers part of a layer (ALIAS-09-part) is served in three steps at
//! the depth image's use (`stencil_refill`): the bytes of the layer beside the part are written to the arena from the depth image's own stencil aspect
//! (`stencil_write_back_in`, the tile kernel's byte windows), then the writers' bytes (`sync_to_arena_of`), then the layer is filled from the arena. A layer
//! another writer's debt lies on, or one with no proven contents, keeps today's mark (`alias_stencil_part_layer`). The debt is the alias spans on the plane:
//! nothing but the `Record::alias` list names it, so every rule that drops a span (`alias_forfeit`, `alias_own_debt`, a writer that left) drops the debt.
//!
//! Cost. CPU: a few comparisons per partner of a stencil write; nothing per draw. GPU: per served layer the S8 bytes of the layer twice for the
//! write back (image to buffer, buffer to the arena) and three times for the fill (arena to staging, staging to image); 1080p is 2 MB a layer.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::images::depth_layout::PlaneLayout;
use super::handoff::{partner_takes_bytes, writer_gives_bytes};
use super::super::upload::{Transfer, device_layer, transfer_between};
use super::super::ledger::{family_of, Family};

/// The plain stencil plane of the depth image `e` and its guest layout, when this engine can give and take whole layers of it: no HTILE on the
/// plane, one sample, one level, one byte a texel, proven contents. None: the plane keeps today's mark.
pub(in crate::gpu::native_frame::images) fn plain_stencil(e: &Entry) -> Option<(PlaneLayout, NativeLayout)> {
    stencil_geometry(e, false)
}

/// The geometry rule of `plain_stencil`, for a plane with HTILE as well when `tiled` (ALIAS-09-tiled: the plane's own swizzle through the tile kernel, the
/// bytes of the layers `NativeImages::stencil_plane` knows expanded). A plane with HTILE of a layer not known expanded never takes part.
pub(super) fn stencil_geometry(e: &Entry, tiled: bool) -> Option<(PlaneLayout, NativeLayout)> {
    let s = e.depth_layout?.stencil?;
    if (!tiled && !s.is_plain()) || e.samples != 1 || e.stencil_hole || e.pending.iter().any(|n| n == name::TARGET_STENCIL) {
        return None;
    }
    let layout = s.remap_reference_layout().ok()?;
    let one_level = layout.mips.len() == 1 && layout.mips[0].tail.is_none();
    (layout.elem_log2 == 0 && !layout.repack && layout.msaa.is_none() && layout.thick.is_none() && one_level && layout.slice_size == s.slice_stride()).then_some((s, layout))
}

/// The first and last layers (exclusive) of the stencil plane `s` whose bytes lie in `[a, z)`, None when it does not meet them.
fn layers_of(s: PlaneLayout, a: u64, z: u64) -> Option<(u32, u32)> {
    s.layers_meeting(GuestRange { base: a, len: z.saturating_sub(a) })
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The stencil plane of the depth image `e` at `base` and its guest layout when it can give and take whole layers: `plain_stencil`, or a plane with
    /// HTILE (`stencil_meta.rs`) whose layers `layers` are all known expanded. None otherwise (today's mark).
    pub(in crate::gpu::native_frame::images) fn stencil_plane(&self, base: u64, e: &Entry, layers: std::ops::Range<u32>) -> Option<(PlaneLayout, NativeLayout)> {
        let (s, layout) = stencil_geometry(e, true)?;
        (s.is_plain() || self.stencil_expanded(base, layers)).then_some((s, layout))
    }

    /// Whether `[a, z)` lies in the stencil plane of the depth image at `writer` (an alias span whose bytes are that plane's, not the depth plane's).
    pub(in crate::gpu::native_frame::images) fn is_stencil_span(&self, writer: u64, a: u64, z: u64) -> bool {
        let Some(s) = self.active.surfaces.get(&writer).and_then(|e| e.depth_layout).and_then(|d| d.stencil) else { return false };
        let r = s.range();
        a >= r.base && z <= r.base + r.len
    }

    /// Whether the depth image at `base` is owed stencil layers by other surfaces' writes (ALIAS-09b).
    pub(in crate::gpu::native_frame::images) fn stencil_debt(&self, base: u64) -> bool {
        let plane = self.own_stencil_plane(base);
        self.refills.refill.stale.get(&base).is_some_and(|r| r.owes_stencil(plane))
    }

    /// ALIAS-09a: the write of the depth image at `base` through its stencil plane reached `[lo, hi)` (the plane's `layers`), where the colour
    /// partner at `partner` shares bytes. True when the partner's cells over them are owed the plane's bytes instead of being marked.
    /// Cost: a few comparisons and one `alias_owe`.
    pub(in crate::gpu::native_frame::images) fn stencil_owe(&mut self, base: u64, partner: u64, lo: u64, hi: u64) -> bool {
        let Some(cells) = self.active.surfaces.get(&partner).and_then(|q| q.cells_meeting(&[(lo, hi)])) else { return false };
        if let Err(why) = self.stencil_piece_can_owe(base, partner, (lo, hi), &cells) {
            if why == name::TARGET_HTILE {
                self.refills.refill.alias3.stencil_htile_state += 1;
            }
            return false;
        }
        self.alias_owe(base, partner, &[(lo, hi)], cells);
        self.refills.refill.alias3.stencil_owed += 1;
        true
    }

    /// The write-time and creation-time handoffs use the same plane and destination checks. The
    /// actual writeback rechecks the newest byte windows against the arena at the point of use.
    pub(in crate::gpu::native_frame::images) fn stencil_piece_can_owe(&self, base: u64, partner: u64, (lo, hi): (u64, u64), cells: &BTreeSet<(u32, u32)>) -> Result<(), &'static str> {
        let caps = self.transfer_caps();
        let denied = name::IMAGE_GUEST_DEPTH_UNSERVED;
        let (Some(p), Some(q)) = (self.active.surfaces.get(&base), self.active.surfaces.get(&partner)) else { return Err(denied) };
        if q.depth_layout.is_some() || q.range.is_none() || !q.device_value.is_empty() {
            return Err(denied);
        }
        // The plane of a depth writer of several samples (fixdwb1): the plane's multisample guest layout and the export route the aspect's bytes are written back by
        // (`stencil_export_refusal`: the same facts a reader's write back needs); one sample keeps the rules below.
        let s = p.depth_layout.and_then(|d| d.stencil).ok_or(denied)?;
        let (first, end) = layers_of(s, lo, hi).ok_or(denied)?;
        if self.stencil_serve_refusal(p).is_some() || !(first..end).all(|layer| self.stencil_owner_can_export(base, p, layer)) {
            return Err(denied);
        }
        if p.samples == 1 && !s.is_plain() && !self.stencil_expanded(base, first..end) {
            return Err(name::TARGET_HTILE);
        }
        if cells.is_empty() || !partner_takes_bytes(q, cells, caps) {
            return Err(denied);
        }
        let from = Family { format: vk::Format::S8_UINT, width: p.width, height: p.height, volume_depth: None, levels: 1, sw_mode: s.sw_mode(), repack: false, samples: p.samples };
        if matches!(transfer_between(&from, &family_of(q), caps), Transfer::Refuse(_)) {
            return Err(denied);
        }
        Ok(())
    }

    /// ALIAS-09b: the layers of the depth partner `p` whose plain stencil bytes the write of the surface at `canon` (the exact `spans`) covers
    /// whole, when the partner's plane takes part (`plain_stencil`) and the writer's bytes can be given (`writer_gives_bytes`, checked by the
    /// caller). Nothing is recorded. A layer the write only meets in part is not in the set: it keeps today's mark.
    pub(in crate::gpu::native_frame::images) fn stencil_cover_layers(&self, base: u64, p: &Entry, spans: &[(u64, u64)]) -> BTreeSet<u32> {
        let Some((s, _)) = stencil_geometry(p, true) else { return BTreeSet::new() };
        let mut met = BTreeSet::new();
        for &(a, z) in spans {
            if let Some((first, end)) = layers_of(s, a, z) {
                met.extend(first..end);
            }
        }
        // A plane with HTILE takes part only for the layers known expanded (`stencil_meta.rs`); the others keep today's mark.
        met.retain(|&y| s.is_plain() || self.stencil_expanded(base, y..y + 1));
        met.retain(|&y| {
            let Some(r) = s.layers_range(y, 1) else { return false };
            let (lo, hi) = (r.base, r.base + r.len);
            // The spans are sorted and may touch: the layer is covered when they run over it without a gap.
            let mut at = lo;
            for &(a, z) in spans {
                if a <= at && z > at {
                    at = z;
                }
            }
            at >= hi
        });
        met
    }

    /// ALIAS-09-part: the layers of the depth partner `p` at `base` the write of the surface at `canon` (the exact `spans`) meets in PART, each with
    /// the bytes of the write on the layer (merged, sorted). Only a layer that can be served in three steps (`stencil_refill`): the plane takes part
    /// (plain, or expanded), the layer holds proven contents beside the part (`stencil_geometry`: no hole) and no other writer's debt lies on it (the
    /// depth's own bytes beside the part are then the memory's newest). Nothing is recorded. Cost: one pass over the layers met.
    pub(in crate::gpu::native_frame::images) fn stencil_part_layers(&self, base: u64, p: &Entry, spans: &[(u64, u64)], whole: &BTreeSet<u32>) -> Vec<(u32, Vec<(u64, u64)>)> {
        let Some((s, _)) = stencil_geometry(p, true) else { return Vec::new() };
        let mut met = BTreeSet::new();
        for &(a, z) in spans {
            if let Some((first, end)) = layers_of(s, a, z) {
                met.extend(first..end);
            }
        }
        let owed: Vec<(u64, u64, u64)> = self.refills.refill.stale.get(&base).map(|r| r.alias.iter().copied().collect()).unwrap_or_default();
        let mut out = Vec::new();
        for y in met.into_iter().filter(|y| !whole.contains(y)) {
            let Some(r) = s.layers_range(y, 1) else { continue };
            let (lo, hi) = (r.base, r.base + r.len);
            // The depth's own bytes beside the part are written back to the arena: only a layer whose contents are proven (the image holds what the game
            // holds there) and no other writer's debt lies on.
            if !(s.is_plain() || self.stencil_expanded(base, y..y + 1)) || owed.iter().any(|&(a, z, _)| a < hi && lo < z) || self.unproven_contents(base, 0, 0, (y, 1)).is_some() {
                continue;
            }
            let mut on: Vec<(u64, u64)> = spans.iter().filter_map(|&(a, z)| (a.max(lo) < z.min(hi)).then_some((a.max(lo), z.min(hi)))).collect();
            on.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(on.len());
            for (a, z) in on {
                match merged.last_mut() {
                    Some(last) if last.1 >= a => last.1 = last.1.max(z),
                    _ => merged.push((a, z)),
                }
            }
            if !merged.is_empty() {
                out.push((y, merged));
            }
        }
        out
    }

    /// Records the debt of the part layers `parts` of the depth partner at `b` owed the bytes of the surface at `canon` (ALIAS-09-part): the exact
    /// bytes of the write on each layer. Cost: one `alias_owe`.
    pub(in crate::gpu::native_frame::images) fn stencil_owe_parts(&mut self, canon: u64, b: u64, parts: &[(u32, Vec<(u64, u64)>)]) {
        let spans: Vec<(u64, u64)> = parts.iter().flat_map(|p| p.1.iter().copied()).collect();
        if !spans.is_empty() {
            self.alias_owe(canon, b, &spans, BTreeSet::new());
            self.refills.refill.alias3.stencil_part_served += parts.len() as u64;
        }
    }

    /// Records the debt of `layers` of the depth partner at `b` owed the bytes of the surface at `canon` (ALIAS-09b). Cost: one `alias_put` a run of layers.
    pub(in crate::gpu::native_frame::images) fn stencil_owe_layers(&mut self, canon: u64, b: u64, layers: &BTreeSet<u32>) {
        let Some(s) = self.active.surfaces.get(&b).and_then(|e| e.depth_layout).and_then(|d| d.stencil) else { return };
        let mut run: Option<(u32, u32)> = None;
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for &y in layers.iter().chain(std::iter::once(&u32::MAX)) {
            match run {
                Some((first, end)) if y == end => run = Some((first, end + 1)),
                _ => {
                    if let Some((first, end)) = run && let Some(r) = s.layers_range(first, end - first) {
                        spans.push((r.base, r.base + r.len));
                    }
                    run = (y != u32::MAX).then(|| (y, y + 1));
                }
            }
        }
        if !spans.is_empty() {
            self.alias_owe(canon, b, &spans, BTreeSet::new());
            self.refills.refill.alias3.stencil_owed += layers.len() as u64;
        }
    }

    /// ALIAS-09a: before the refill of `base` is served, the stencil planes its alias spans name are written to the arena (`stencil_write_back`),
    /// for the layers that meet the cells of `plan`. Cost: one pass over the record's spans; nothing when none lies on a stencil plane.
    pub(in crate::gpu::native_frame::images) fn stencil_alias_sync_plan(&self, arena: &dyn Arena, base: u64, spans: &[(u64, u64)]) -> Result<Vec<super::stencil_home::StencilSync>, &'static str> {
        let Some(rec) = self.refills.refill.stale.get(&base) else { return Ok(Vec::new()) };
        let mut work: BTreeMap<u64, BTreeSet<u32>> = BTreeMap::new();
        for &(a, z, w) in rec.alias.iter() {
            if !spans.iter().any(|&(x, y)| x < z && a < y) || !self.is_stencil_span(w, a, z) {
                continue;
            }
            let Some(s) = self.active.surfaces.get(&w).and_then(|e| e.depth_layout).and_then(|d| d.stencil) else { continue };
            if let Some((first, end)) = layers_of(s, a, z) {
                work.entry(w).or_default().extend(first..end);
            }
        }
        let mut plan = Vec::new();
        for (writer, layers) in work {
            let source = self.stencil_sync_layers(arena, writer, layers)?;
            if !source.layers.is_empty() {
                plan.push(source);
            }
        }
        Ok(plan)
    }

    pub(in crate::gpu::native_frame::images) fn stencil_serve_sources(&mut self, io: &mut Io<'_>, base: u64, spans: &[(u64, u64)]) -> Result<(), &'static str> {
        let plan = self.stencil_alias_sync_plan(io.arena, base, spans)?;
        self.stencil_sync_run(io, &plan)
    }

    /// The stencil aspect of layers `first..end` of the depth image at `base` written to the arena in the guest's layout (Vulkan,
    /// `vkCmdCopyImageToBuffer` with `VK_IMAGE_ASPECT_STENCIL_BIT`: tightly packed rows of `S8_UINT`; then the tile kernel, as `sync_to_arena_of`).
    /// The arena's bytes there are the device's now (`buffer_use` Write) and the homes table says so (`homes_memory_written`). Cost: see the module text.
    #[cfg(test)]
    pub(in crate::gpu::native_frame::images) fn stencil_write_back(&mut self, io: &mut Io<'_>, base: u64, first: u32, end: u32) -> Result<(), &'static str> {
        self.stencil_write_back_with(io, base, first, end, None, false)
    }

    /// `stencil_write_back_in`, for a reader of the plane's memory (`any_state`: `alias/stencil_home.rs`) a plane with HTILE is written back in any state (the
    /// engine keeps no compression: the aspect is the plain stencil, the compressed-as-plain rule of the depth plane); the debts of ALIAS-09 ask `any_state` false
    /// (a plane with HTILE only where its layers are known expanded). A whole-layer write back makes the layers' marks `Equal` (the aspect holds the arena's bytes).
    pub(in crate::gpu::native_frame::images) fn stencil_write_back_with(&mut self, io: &mut Io<'_>, base: u64, first: u32, end: u32, windows: Option<&[(u64, u64)]>, any_state: bool) -> Result<(), &'static str> {
        let Some(e) = self.active.surfaces.get(&base) else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
        // Several samples: the export pass and the fused load (`stencil_home.rs`, `msaamove.rs`); the buffer copy takes one sample only.
        if e.samples > 1 {
            let layers: Vec<(u32, Option<Vec<(u64, u64)>>)> = (first..end).map(|y| (y, windows.map(<[(u64, u64)]>::to_vec))).collect();
            return self.stencil_write_back_msaa(io, base, &layers);
        }
        let plane = if any_state { stencil_geometry(e, true) } else { self.stencil_plane(base, e, first..end) };
        let Some((s, layout)) = plane else {
            self.trace_depth_failure("stencil_writeback", false, || format!("owner={base:#x} layers={first}..{end} any_state={any_state}"));
            return Err(name::IMAGE_GUEST_DEPTH_UNSERVED);
        };
        let (image, aspect) = (e.image, e.aspect);
        if !super::super::gpudetile::tile_available() {
            return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
        }
        let m = &layout.mips[0];
        let mut staged = 0u64;
        let mut layers: Vec<(GuestRange, BufRef, Region, Vec<[u32; 28]>)> = Vec::new();
        for l in first..end {
            let range = s.layers_range(l, 1).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
            if io.arena.non_resident(range) {
                return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
            }
            let buf = io.arena.locate(range).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
            // One set of kernel words for the whole layer, or one per window (the bytes of the layer outside a part another surface wrote).
            let mut all: Vec<[u32; 28]> = Vec::new();
            match windows {
                None => all.push(layout.device_words(0, l, 0, layout.slice_size).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?),
                Some(ws) => {
                    for &(a, z) in ws {
                        let (a, z) = (a.max(range.base), z.min(range.base + range.len));
                        if a < z {
                            all.push(layout.device_words(0, l, a - range.base, z - range.base).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?);
                        }
                    }
                }
            }
            let Some(first_words) = all.first() else { continue };
            let region = Region { mip: 0, layer: l, buffer_offset: staged, width: m.texel_w, height: m.texel_h, depth: 1 };
            staged += super::super::gpudetile::slot_bytes(first_words[7]);
            layers.push((range, buf, region, all));
        }
        if layers.is_empty() {
            return Ok(());
        }
        depthcopy::gate(&*io.rec)?;
        let c = ctx();
        let (staging, memory, addr) = c.device_buffer_addressed(staged, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST).map_err(|e| {
            crate::warn!("native images: stencil write back staging {staged} bytes: {e}");
            name::IMAGE_UPLOAD
        })?;
        self.hold(super::super::memstat::Kind::Upload, staging, memory, staged);
        depthcopy::scoped(io, |io| {
            depthcopy::open(&mut *io.rec)?;
            // The image's earlier writes are made visible to the copy; the arena ranges are declared written before the kernel writes them.
            io.rec.image_use(image, aspect, Use::TransferSrc);
            for (_, buf, _, words) in &layers {
                for w in words {
                    io.rec.buffer_use(BufRef {
                        offset: buf.offset + u64::from(w[9]),
                        len: u64::from(w[10] - w[9]),
                        ..*buf
                    }, Use::Write);
                }
            }
            let regions: Vec<vk::BufferImageCopy> = layers.iter().map(|(_, _, r, _)| {
                vk::BufferImageCopy::default()
                    .buffer_offset(r.buffer_offset)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::STENCIL, mip_level: 0, base_array_layer: r.layer, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: 1 })
            }).collect();
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)) {
                return Err(why);
            }
            unsafe { c.device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, staging, &regions) };
            let jobs: Vec<super::super::gpudetile::Job> = layers.iter().flat_map(|(_, buf, r, ws)| ws.iter().map(move |w| super::super::gpudetile::Job {
                src: addr + r.buffer_offset,
                dst: c.buffer_address(buf.buffer).wrapping_add(buf.offset),
                words: *w,
            })).collect();
            super::super::gpudetile::record_tile(io.rec.cmd(), &jobs)?;
            if D::WHAT_IF && io.rec.failed().is_none() && let Some(mut log) = io.rec.writer_log().and_then(|w| w.recorded(None)) {
                let source = log.prefix();
                for (range, _, region, all) in &layers {
                    for words in all {
                        if !log.active() {
                            break;
                        }
                        super::super::writer_spans::scatter(&mut log, image, vk::ImageAspectFlags::STENCIL, &layout, 0, region.layer, *range,
                            u64::from(words[9])..u64::from(words[10]), source);
                    }
                }
            }
            io.rec.failed().map_or(Ok(()), Err)
        })?;
        for (range, _, _, all) in &layers {
            for w in all {
                self.homes_memory_written(GuestRange { base: range.base + u64::from(w[9]), len: u64::from(w[10] - w[9]) });
            }
        }
        if first == 0 {
            io.arena.note_synced(s.range().base);
        }
        self.refills.refill.alias3.stencil_written_back += layers.len() as u64;
        self.stand.epoch += 1;
        if windows.is_none() {
            for l in first..end {
                self.stencil_mark_equal(base, l, false);
            }
        }
        Ok(())
    }

    /// ALIAS-09b: the stencil layers of the depth image at `base` that other surfaces' writes left (alias spans on its plane) are served: each
    /// writer's layers are written to the arena, then the layers are filled from it (`vkCmdCopyBufferToImage`, aspect STENCIL, through the detile
    /// kernel when the arena's bytes are the device's). The plane then holds the memory's bytes (`stencil_absorbed`). Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn stencil_refill(&mut self, io: &mut Io<'_>, base: u64) -> Result<(), &'static str> {
        // A multisampled plane's debt is served by its own route at every use, not at a draw target's only (`refill_stencil_owed`, `stencil_msaa.rs`: the same debt
        // record, the same scratch and copy), so a texture, storage or plane use of the image finds it paid (fixdwb1).
        if self.active.surfaces.get(&base).is_some_and(|e| e.samples > 1) {
            return self.refill_stencil_owed(io, base);
        }
        let Some(rec) = self.refills.refill.stale.get(&base) else { return Ok(()) };
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(()) };
        let Some(sr) = e.depth_layout.and_then(|d| d.stencil).map(|s| s.range()) else { return Ok(()) };
        let owed: Vec<(u64, u64, u64)> = rec.alias.iter().copied().filter(|&(a, z, _)| a >= sr.base && z <= sr.base + sr.len).collect();
        if owed.is_empty() {
            return Ok(());
        }
        let Some((s0, _)) = stencil_geometry(e, true) else {
            self.trace_depth_failure("stencil_refill_geometry", false, || format!("owner={base:#x} range={sr:x?}"));
            return Err(name::IMAGE_GUEST_DEPTH_UNSERVED);
        };
        let mut layers: BTreeSet<u32> = BTreeSet::new();
        for &(a, z, _) in &owed {
            if let Some((first, end)) = layers_of(s0, a, z) {
                layers.extend(first..end);
            }
        }
        // A plane with HTILE is filled only where every layer owed is still known expanded (`stencil_meta.rs`): the PS5's DB reads the plane's bytes there.
        let (lo_y, hi_y) = (layers.first().copied().unwrap_or(0), layers.last().map_or(0, |y| y + 1));
        let Some((s, layout)) = self.stencil_plane(base, e, lo_y..hi_y).filter(|_| (lo_y..hi_y).all(|y| s0.is_plain() || self.stencil_expanded(base, y..y + 1))) else {
            self.trace_depth_failure("stencil_refill_htile", false, || format!("owner={base:#x} range={sr:x?} layers={lo_y}..{hi_y}"));
            self.refills.refill.alias3.stencil_htile_state += 1;
            return Err(name::IMAGE_GUEST_DEPTH_UNSERVED);
        };
        let (image, aspect) = (e.image, e.aspect);
        // ALIAS-09-part: a layer the owed spans cover in part only gets the depth's own bytes beside them first (the tile kernel's byte windows of the layer less
        // the spans), so the arena holds the memory's newest bytes of the whole layer when the layer is filled from it.
        let own = self.stencil_refill_sync_plan(io.arena, base, layers.iter().copied())?;
        let partial_count = own.layers.iter().filter(|(_, windows)| windows.is_some()).count();
        depthcopy::gate(&*io.rec)?;
        self.stencil_sync_run(io, &[own])?;
        // 1. The writers' bytes to the arena, layer by layer (the refill's own order: `sync_to_arena_of`, the plan of `Refill::sync_for`).
        for &y in &layers {
            let r = s.layers_range(y, 1).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
            self.refills.refill.sync_for = Some(base);
            let synced = self.sync_to_arena_of(io, r);
            self.refills.refill.sync_for = None;
            synced?;
            self.refills.refill.counts[3] += 1;
        }
        // 2. The arena's bytes of the layers into the plane's aspect.
        let sbase = sr.base;
        let (mut device, mut staging, mut cpu_regions) = (Vec::new(), Vec::new(), Vec::new());
        for &y in &layers {
            let abs = s.layers_range(y, 1).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
            if io.arena.gpu_written(abs) {
                if !super::super::gpudetile::available() {
                    return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
                }
                device.push(device_layer(io.arena, sbase, &layout, None, y)?);
            } else {
                let mut names = BTreeSet::new();
                let done = upload_layers_from(y, sbase, y + 1, &layout, None, io.arena, &mut names, &mut staging, &mut cpu_regions);
                if !done.contains(&y) {
                    for n in names {
                        io.holes.hole(Hole { name: n, addr: sbase, at: None, area: None, detail: None, span: None });
                    }
                    return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
                }
            }
        }
        let c = ctx();
        let mut device_stage = None;
        if !device.is_empty() {
            let mut at = 0u64;
            for l in &mut device {
                for (r, w) in &mut l.mips {
                    r.buffer_offset = at;
                    at += super::super::gpudetile::slot_bytes(w[7]);
                }
            }
            let (buffer, memory, addr) = c.device_buffer_addressed(at, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
                crate::warn!("native images: stencil refill staging {at} bytes: {e}");
                name::IMAGE_UPLOAD
            })?;
            self.hold(super::super::memstat::Kind::Upload, buffer, memory, at);
            let (mut jobs, mut regions) = (Vec::new(), Vec::new());
            for l in &device {
                io.rec.buffer_use(l.src, Use::Read);
                let src = c.buffer_address(l.src.buffer).wrapping_add(l.src.offset).wrapping_sub(l.lo);
                for (r, w) in &l.mips {
                    jobs.push(super::super::gpudetile::Job { src, dst: addr + r.buffer_offset, words: *w });
                    regions.push(*r);
                }
            }
            super::super::gpudetile::record(io.rec.cmd(), &jobs)?;
            device_stage = Some((buffer, regions));
        }
        let mut host_stage = None;
        if !cpu_regions.is_empty() {
            let (buffer, memory, ptr) = c.host_buffer(staging.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|e| {
                crate::warn!("native images: stencil refill staging {} bytes: {e}", staging.len());
                name::IMAGE_UPLOAD
            })?;
            unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), ptr, staging.len()) };
            self.hold(super::super::memstat::Kind::Upload, buffer, memory, staging.len() as u64);
            host_stage = Some((buffer, cpu_regions));
        }
        depthcopy::scoped(io, |io| {
            depthcopy::open(&mut *io.rec)?;
            io.rec.image_use(image, aspect, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)) {
                return Err(why);
            }
            for (buffer, regions) in device_stage.into_iter().chain(host_stage) {
                let copies: Vec<vk::BufferImageCopy> = regions.iter().map(|r| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(r.buffer_offset)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::STENCIL, mip_level: 0, base_array_layer: r.layer, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: 1 })
                }).collect();
                unsafe { c.device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
            }
            io.rec.failed().map_or(Ok(()), Err)
        })?;
        // The layers are the memory's now: the debts over them are paid, and the plane holds the arena's bytes.
        for &y in &layers {
            if let Some(r) = s.layers_range(y, 1) {
                if let Some(rec) = self.refills.refill.stale.get_mut(&base) {
                    rec.alias_subtract(r.base, r.base + r.len);
                }
            }
        }
        self.prune_record(base);
        if let Some(e) = self.active.surfaces.get_mut(&base) {
            e.stencil_absorbed = true;
        }
        // The aspect holds the arena's bytes of these layers now (a fill from the arena heals a mark that was `Lost`).
        for &y in &layers {
            self.stencil_mark_equal(base, y, true);
        }
        self.refills.refill.alias_counts[1] += layers.len() as u64;
        self.refills.refill.alias3.stencil_filled += layers.len() as u64;
        self.refills.refill.alias3.stencil_part_filled += partial_count as u64;
        self.contents.ledger.homes.forget_last();
        self.refills.refill.epoch += 1;
        self.stand.epoch += 1;
        Ok(())
    }
}
