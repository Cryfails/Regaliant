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
//! Only a plain stencil plane (`PlaneLayout::is_plain`: no HTILE), one sample, with proven contents (no stencil hole) takes part; any other
//! plane keeps today's mark (`alias_stencil_plane_kept`). A write that covers part of a layer keeps today's mark too (the bytes beside the part
//! are the image's own, which the arena does not hold; `alias_stencil_part_layer`). The debt is the alias spans on the plane: nothing but the
//! `Record::alias` list names it, so every rule that drops a span (`alias_forfeit`, `alias_own_debt`, a writer that left) drops the debt.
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
    let s = e.depth_layout?.stencil?;
    if !s.is_plain() || e.samples != 1 || e.stencil_hole || e.pending.iter().any(|n| n == name::TARGET_STENCIL) {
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
        let caps = self.transfer_caps();
        let (Some(p), Some(q)) = (self.active.surfaces.get(&base), self.active.surfaces.get(&partner)) else { return false };
        if q.depth_layout.is_some() || q.range.is_none() || !q.device_value.is_empty() {
            return false;
        }
        let Some((s, layout)) = plain_stencil(p) else { return false };
        let Some(cells) = q.cells_meeting(&[(lo, hi)]).filter(|c| !c.is_empty()) else { return false };
        if !partner_takes_bytes(q, &cells, caps) {
            return false;
        }
        let from = Family { format: vk::Format::S8_UINT, width: p.width, height: p.height, volume_depth: None, levels: 1, sw_mode: s.sw_mode(), repack: false, samples: 1 };
        if matches!(transfer_between(&from, &family_of(q), caps), Transfer::Refuse(_)) || layout.slice_size == 0 {
            return false;
        }
        self.alias_owe(base, partner, &[(lo, hi)], cells);
        self.refills.refill.alias3.stencil_owed += 1;
        true
    }

    /// ALIAS-09b: the layers of the depth partner `p` whose plain stencil bytes the write of the surface at `canon` (the exact `spans`) covers
    /// whole, when the partner's plane takes part (`plain_stencil`) and the writer's bytes can be given (`writer_gives_bytes`, checked by the
    /// caller). Nothing is recorded. A layer the write only meets in part is not in the set: it keeps today's mark.
    pub(in crate::gpu::native_frame::images) fn stencil_cover_layers(&self, p: &Entry, spans: &[(u64, u64)]) -> BTreeSet<u32> {
        let Some((s, _)) = plain_stencil(p) else { return BTreeSet::new() };
        let mut met = BTreeSet::new();
        for &(a, z) in spans {
            if let Some((first, end)) = layers_of(s, a, z) {
                met.extend(first..end);
            }
        }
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
    pub(in crate::gpu::native_frame::images) fn stencil_serve_sources(&mut self, io: &mut Io<'_>, base: u64, spans: &[(u64, u64)]) -> Result<(), &'static str> {
        let Some(rec) = self.refills.refill.stale.get(&base) else { return Ok(()) };
        let mut work: Vec<(u64, u32, u32)> = Vec::new();
        for &(a, z, w) in rec.alias.iter() {
            if !spans.iter().any(|&(x, y)| x < z && a < y) || !self.is_stencil_span(w, a, z) {
                continue;
            }
            let Some(s) = self.active.surfaces.get(&w).and_then(|e| e.depth_layout).and_then(|d| d.stencil) else { continue };
            if let Some((first, end)) = layers_of(s, a, z) {
                work.push((w, first, end));
            }
        }
        for (w, first, end) in work {
            self.stencil_write_back(io, w, first, end)?;
        }
        Ok(())
    }

    /// The stencil aspect of layers `first..end` of the depth image at `base` written to the arena in the guest's layout (Vulkan,
    /// `vkCmdCopyImageToBuffer` with `VK_IMAGE_ASPECT_STENCIL_BIT`: tightly packed rows of `S8_UINT`; then the tile kernel, as `sync_to_arena_of`).
    /// The arena's bytes there are the device's now (`buffer_use` Write) and the homes table says so (`homes_memory_written`). Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn stencil_write_back(&mut self, io: &mut Io<'_>, base: u64, first: u32, end: u32) -> Result<(), &'static str> {
        let Some(e) = self.active.surfaces.get(&base) else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
        let Some((s, layout)) = plain_stencil(e) else { return Err(name::IMAGE_GUEST_DEPTH_UNSERVED) };
        let (image, aspect) = (e.image, e.aspect);
        if !super::super::gpudetile::tile_available() {
            return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
        }
        let m = &layout.mips[0];
        let mut staged = 0u64;
        let mut layers: Vec<(GuestRange, BufRef, Region, [u32; 28])> = Vec::new();
        for l in first..end {
            let range = s.layers_range(l, 1).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
            if io.arena.non_resident(range) {
                return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
            }
            let buf = io.arena.locate(range).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
            let words = layout.device_words(0, l, 0, layout.slice_size).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
            let region = Region { mip: 0, layer: l, buffer_offset: staged, width: m.texel_w, height: m.texel_h, depth: 1 };
            staged += super::super::gpudetile::slot_bytes(words[7]);
            layers.push((range, buf, region, words));
        }
        if layers.is_empty() {
            return Ok(());
        }
        let c = ctx();
        let (staging, memory, addr) = c.device_buffer_addressed(staged, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST).map_err(|e| {
            crate::warn!("native images: stencil write back staging {staged} bytes: {e}");
            name::IMAGE_UPLOAD
        })?;
        self.hold(super::super::memstat::Kind::Upload, staging, memory, staged);
        // The image's earlier writes are made visible to the copy; the arena ranges are declared written before the kernel writes them.
        io.rec.image_use(image, aspect, Use::TransferSrc);
        for (_, buf, ..) in &layers {
            io.rec.buffer_use(*buf, Use::Write);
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
        let jobs: Vec<super::super::gpudetile::Job> = layers.iter().map(|(_, buf, r, w)| super::super::gpudetile::Job {
            src: addr + r.buffer_offset,
            dst: c.buffer_address(buf.buffer).wrapping_add(buf.offset),
            words: *w,
        }).collect();
        super::super::gpudetile::record_tile(io.rec.cmd(), &jobs)?;
        if D::WHAT_IF && io.rec.failed().is_none() && let Some(mut log) = io.rec.writer_log().and_then(|w| w.recorded(None)) {
            let source = log.prefix();
            for (range, _, region, words) in &layers {
                if !log.active() {
                    break;
                }
                super::super::writer_spans::scatter(&mut log, image, vk::ImageAspectFlags::STENCIL, &layout, 0, region.layer, *range,
                    u64::from(words[9])..u64::from(words[10]), source);
            }
        }
        for (range, ..) in &layers {
            self.homes_memory_written(*range);
        }
        if first == 0 {
            io.arena.note_synced(s.range().base);
        }
        self.refills.refill.alias3.stencil_written_back += layers.len() as u64;
        self.stand.epoch += 1;
        Ok(())
    }

    /// ALIAS-09b: the stencil layers of the depth image at `base` that other surfaces' writes left (alias spans on its plane) are served: each
    /// writer's layers are written to the arena, then the layers are filled from it (`vkCmdCopyBufferToImage`, aspect STENCIL, through the detile
    /// kernel when the arena's bytes are the device's). The plane then holds the memory's bytes (`stencil_absorbed`). Cost: see the module text.
    pub(in crate::gpu::native_frame::images) fn stencil_refill(&mut self, io: &mut Io<'_>, base: u64) -> Result<(), &'static str> {
        let Some(rec) = self.refills.refill.stale.get(&base) else { return Ok(()) };
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(()) };
        let Some(sr) = e.depth_layout.and_then(|d| d.stencil).map(|s| s.range()) else { return Ok(()) };
        let owed: Vec<(u64, u64, u64)> = rec.alias.iter().copied().filter(|&(a, z, _)| a >= sr.base && z <= sr.base + sr.len).collect();
        if owed.is_empty() {
            return Ok(());
        }
        let Some((s, layout)) = plain_stencil(e) else { return Err(name::IMAGE_GUEST_DEPTH_UNSERVED) };
        let (image, aspect) = (e.image, e.aspect);
        let mut layers: BTreeSet<u32> = BTreeSet::new();
        for &(a, z, _) in &owed {
            if let Some((first, end)) = layers_of(s, a, z) {
                layers.extend(first..end);
            }
        }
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
        self.refills.refill.alias_counts[1] += layers.len() as u64;
        self.refills.refill.alias3.stencil_filled += layers.len() as u64;
        self.contents.ledger.homes.forget_last();
        self.refills.refill.epoch += 1;
        self.stand.epoch += 1;
        Ok(())
    }
}
